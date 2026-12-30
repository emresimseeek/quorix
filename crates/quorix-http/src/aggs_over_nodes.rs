//! Aggregations of a search over several nodes: every node sends the partial results of its own
//! documents with its query step, and the node that received the request reduces them to the
//! answer that one node with all documents gives.

use std::collections::{BTreeMap, HashMap};

use quorix_agg::{AggKind, AggMemoryTracker, AggTree, DeclaredFields, MetricAggSpec, PartialAggs};
use quorix_common::{QuorixError, QuorixResult, SecurityContext};
use quorix_index::ColumnKind;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::engine::{PartialAggsRun, SingleNodeEngine, enforce_returned_bucket_limit, internal};
use crate::search_dsl::{
    TopHitKey, TopHitsExtras, apply_typed_keys_to_aggregations, enrich_top_hits_in_aggregations,
    inject_top_hits_index_in_aggregations,
};

/// Most bytes of the partial results of one node. An answer between nodes has 256 MiB, which
/// the hits need too.
const MAX_PARTIAL_BYTES: usize = 192 * 1024 * 1024;

/// The aggregations of a request over several nodes.
#[derive(Debug, Clone)]
pub struct AggsPlan {
    pub(crate) tree: AggTree,
    /// The query has inner hits, which every top hit shows.
    pub(crate) inner_hits: bool,
    pub(crate) typed_keys: bool,
    /// No hits are asked for.
    pub(crate) no_hits: bool,
    pub(crate) batched_reduce_size: usize,
    /// The moment that `now` stands for.
    pub(crate) now: i64,
}

impl AggsPlan {
    /// Why these aggregations cannot be put together from the parts of several nodes.
    pub(crate) fn refusal(&self) -> Option<String> {
        quorix_agg::supports_partial(&self.tree).err()
    }

    /// Whether the answer says that the collection of hits stopped early.
    #[must_use]
    pub fn no_hits(&self) -> bool {
        self.no_hits
    }
}

/// The aggregations in the answer of a query step.
#[derive(Debug, Default, Serialize, Deserialize)]
pub struct AggsReply {
    /// The partial results; they follow the JSON of the answer as they are.
    #[serde(skip)]
    pub partial: Vec<u8>,
    /// The date and boolean fields of a node without documents.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    declared: Option<Vec<SentField>>,
    /// What only the node of a top hit can compute.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    top_hits: Vec<SentExtra>,
}

#[derive(Debug, Serialize, Deserialize)]
struct SentField {
    name: String,
    /// A date, else a boolean.
    date: bool,
    format: Option<String>,
}

#[derive(Debug, Serialize, Deserialize)]
struct SentExtra {
    /// The place of the aggregation, such as `by_tag>best`.
    path: String,
    index: String,
    id: String,
    nested: Option<String>,
    extra: Map<String, Value>,
}

/// The options of every `top_hits` of `tree` by its place.
fn top_hits_of<'a>(
    tree: &'a AggTree,
    path: &str,
    out: &mut BTreeMap<String, &'a quorix_agg::TopHitsSpec>,
) {
    for (name, spec) in tree.iter() {
        let here = if path.is_empty() {
            name.clone()
        } else {
            format!("{path}>{name}")
        };
        if let AggKind::Metric(MetricAggSpec::TopHits(top)) = &spec.kind {
            out.insert(here, top);
        } else {
            top_hits_of(&spec.sub_aggs, &here, out);
        }
    }
}

/// The answer of a node for what it `found`. `extras` computes the parts of top hits that the
/// search layer adds.
pub(crate) fn reply(
    found: PartialAggsRun,
    tree: &AggTree,
    inner_hits: bool,
    mut extras: impl FnMut(&quorix_agg::TopHitsSpec, &[TopHitKey]) -> QuorixResult<TopHitsExtras>,
) -> QuorixResult<AggsReply> {
    let mut specs = BTreeMap::new();
    top_hits_of(tree, "", &mut specs);
    specs.retain(|_, spec| inner_hits || spec.needs_search_layer());
    let mut wanted: BTreeMap<String, Vec<TopHitKey>> = BTreeMap::new();
    if !specs.is_empty() {
        found.aggs.visit_top_hits(tree, &mut |path, hit| {
            if specs.contains_key(path) {
                wanted.entry(path.to_owned()).or_default().push(TopHitKey {
                    index: hit.index.clone().unwrap_or_default(),
                    id: hit.id.clone(),
                    nested: hit.nested.as_ref().map(ToString::to_string),
                });
            }
        });
    }
    let mut top_hits = Vec::new();
    for (path, keys) in wanted {
        let Some(spec) = specs.get(&path) else {
            continue;
        };
        for (key, extra) in extras(spec, &keys)? {
            top_hits.push(SentExtra {
                path: path.clone(),
                index: key.index,
                id: key.id,
                nested: key.nested,
                extra,
            });
        }
    }
    let partial = found.aggs.to_bytes();
    if partial.len() > MAX_PARTIAL_BYTES {
        return Err(QuorixError::IllegalArgument {
            reason: format!(
                "the aggregations of one node take [{}] bytes, more than the [{MAX_PARTIAL_BYTES}] \
                 that it may send; ask for fewer buckets",
                partial.len()
            ),
        });
    }
    Ok(AggsReply {
        partial,
        declared: found.declared.map(|fields| {
            fields
                .into_iter()
                .map(|(name, (kind, format))| SentField {
                    name,
                    date: kind == ColumnKind::DateMillis,
                    format,
                })
                .collect()
        }),
        top_hits,
    })
}

/// Reduces the parts of all nodes and writes the `aggregations` of the answer. `indices` are
/// those of the search in the order of the request.
///
/// # Errors
///
/// A part is damaged, the result has too many buckets or takes too much memory, or a pipeline
/// aggregation refuses it. The error is the status and the body of the answer.
pub fn reduce(
    engine: &SingleNodeEngine,
    plan: &AggsPlan,
    indices: &[String],
    replies: Vec<AggsReply>,
    sec: &quorix_common::SecurityContext,
) -> Result<String, (u16, Value)> {
    quorix_query::moment::at(Some(plan.now), || {
        reduce_replies(engine, plan, indices, replies, sec)
    })
    .map_err(|err| {
        let envelope = crate::server::err_to_http_envelope(&err);
        let body = serde_json::to_value(&envelope).unwrap_or_default();
        (envelope.status, body)
    })
}

fn reduce_replies(
    engine: &SingleNodeEngine,
    plan: &AggsPlan,
    indices: &[String],
    replies: Vec<AggsReply>,
    sec: &quorix_common::SecurityContext,
) -> QuorixResult<String> {
    let tree = &plan.tree;
    let breakers = engine.breaker_registry();
    let (results, mut extras) = finalize_replies(
        tree,
        plan.batched_reduce_size,
        Some(&breakers),
        indices,
        replies,
    )?;
    enforce_returned_bucket_limit(&results, engine.max_buckets())?;
    let mut json = quorix_agg::format_aggregations_json_with_meta(&results, tree)
        .map_err(|err| internal(format!("failed to serialize aggregations response: {err}")))?;
    json = enrich_top_hits_in_aggregations(&json, tree, plan.inner_hits, &mut |path, _, _| {
        Ok(extras.remove(path).unwrap_or_default())
    })?;
    let first = indices.first().map_or("", String::as_str);
    json = inject_top_hits_index_in_aggregations(&json, tree, first)?;
    if plan.typed_keys {
        json = apply_typed_keys_to_aggregations(&json, tree, &|field| {
            engine.field_or_flat_leaf_type_for_targets_sec(indices, field, sec)
        })?;
    }
    Ok(json)
}

fn finalize_replies(
    tree: &AggTree,
    batched_reduce_size: usize,
    breakers: Option<&quorix_common::CircuitBreakerRegistry>,
    indices: &[String],
    replies: Vec<AggsReply>,
) -> QuorixResult<(
    BTreeMap<String, quorix_agg::AggResult>,
    HashMap<String, TopHitsExtras>,
)> {
    let mut tracker = AggMemoryTracker::new(breakers);
    let mut declared = DeclaredFields::new();
    let mut found = false;
    let mut extras: HashMap<String, TopHitsExtras> = HashMap::new();
    let mut waiting = Vec::new();
    for reply in replies {
        tracker.reserve(reply.partial.len() as u64)?;
        for SentExtra {
            path,
            index,
            id,
            nested,
            extra,
        } in reply.top_hits
        {
            let key = TopHitKey { index, id, nested };
            extras.entry(path).or_default().insert(key, extra);
        }
        match reply.declared {
            Some(fields) => {
                for field in fields {
                    let kind = if field.date {
                        ColumnKind::DateMillis
                    } else {
                        ColumnKind::Boolean
                    };
                    declared.entry(field.name).or_insert((kind, field.format));
                }
            }
            None => {
                found = true;
                waiting.push(reply.partial);
            }
        }
    }
    let results = if found {
        let batch = batched_reduce_size.max(2);
        let mut parts: Vec<PartialAggs> = Vec::new();
        for bytes in waiting {
            if parts.len() >= batch {
                let done = std::mem::take(&mut parts);
                parts.push(quorix_agg::reduce_in_order(done, tree, breakers, indices)?);
            }
            parts.push(PartialAggs::from_bytes(&bytes)?);
        }
        let merged = quorix_agg::reduce_in_order(parts, tree, breakers, indices)?;
        let declared = (!declared.is_empty()).then_some(&declared);
        quorix_agg::finalize(merged, tree, breakers, declared)?
    } else {
        // The nodes have applied the rules of the user to the fields.
        quorix_agg::execute_aggs_without_documents(
            tree,
            &SecurityContext::unrestricted(),
            breakers,
            indices,
            &declared,
        )?
    };
    Ok((results, extras))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn declared_fields_from_an_empty_node_survive_when_another_node_has_documents() {
        let tree = quorix_agg::parse_aggs(
            r#"{"by_day":{"date_histogram":{"field":"created","calendar_interval":"day","min_doc_count":0,"extended_bounds":{"min":0,"max":0}}}}"#,
        )
        .expect("agg");
        let empty_node = AggsReply {
            declared: Some(vec![SentField {
                name: "created".to_owned(),
                date: true,
                format: Some("yyyy/MM/dd".to_owned()),
            }]),
            ..AggsReply::default()
        };
        let other_node = AggsReply {
            partial: PartialAggs::default().to_bytes(),
            declared: None,
            top_hits: Vec::new(),
        };
        let indices = vec!["a".to_owned(), "b".to_owned()];
        let (results, _) =
            finalize_replies(&tree, 512, None, &indices, vec![empty_node, other_node])
                .expect("finalize");
        let json = quorix_agg::format_aggregations_json_with_meta(&results, &tree).expect("json");
        assert!(json.contains("1970/01/01"), "{json}");
    }
}
