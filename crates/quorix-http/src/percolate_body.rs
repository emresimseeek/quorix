//! The `percolate` query: the documents are run against the queries stored in the percolator
//! field, and the clause is replaced by a query that selects the stored queries that matched.

#![deny(unsafe_code)]

use std::collections::BTreeMap;

use quorix_common::{FieldType, QuorixError, QuorixResult, SecurityContext};
use quorix_query::{MatchAllQuery, Query};
use quorix_search::{
    PercolatedQuery, PercolatorDocument, PercolatorFieldType, PercolatorIndex, SearchRequest,
};
use serde_json::{Map, Value, json};

use crate::engine::SingleNodeEngine;

/// Deepest nesting the walk follows; the JSON parser stops deeper bodies before.
const MAX_DEPTH: usize = 128;
/// Stored queries one index may offer to a single percolation.
const MAX_STORED_QUERIES: usize = 10_000;
/// Documents one `percolate` clause may carry.
const MAX_DOCUMENTS: usize = 1_000;

fn illegal(reason: impl Into<String>) -> QuorixError {
    QuorixError::IllegalArgument {
        reason: reason.into(),
    }
}

fn percolator_kind(field_type: FieldType) -> Option<PercolatorFieldType> {
    Some(match field_type {
        FieldType::Text | FieldType::MatchOnlyText => PercolatorFieldType::Text,
        FieldType::Keyword | FieldType::ConstantKeyword | FieldType::Wildcard => {
            PercolatorFieldType::Keyword
        }
        FieldType::Byte | FieldType::Short | FieldType::Integer | FieldType::Long => {
            PercolatorFieldType::Long
        }
        FieldType::HalfFloat | FieldType::Float | FieldType::Double | FieldType::ScaledFloat => {
            PercolatorFieldType::Double
        }
        FieldType::Boolean => PercolatorFieldType::Bool,
        _ => return None,
    })
}

fn collect_types(
    prefix: &str,
    fields: &BTreeMap<String, quorix_common::FieldMapping>,
    out: &mut Vec<(String, PercolatorFieldType)>,
) {
    for (name, field) in fields {
        let path = if prefix.is_empty() {
            name.clone()
        } else {
            format!("{prefix}.{name}")
        };
        if let Some(kind) = percolator_kind(field.field_type) {
            out.push((path.clone(), kind));
        }
        collect_types(&path, &field.sub_fields, out);
    }
}

/// Value at a dotted `path` of a source, trying whole segments before splitting further.
fn at_path<'a>(source: &'a Value, path: &str) -> Option<&'a Value> {
    if let Some(found) = source.get(path) {
        return Some(found);
    }
    let mut start = 0;
    while let Some(dot) = path[start..].find('.') {
        let cut = start + dot;
        if let Some(inner) = source.get(&path[..cut])
            && let Some(found) = at_path(inner, &path[cut + 1..])
        {
            return Some(found);
        }
        start = cut + 1;
    }
    None
}

impl SingleNodeEngine {
    /// Replaces each `percolate` query of `body`. `None` when the body holds none.
    pub(crate) fn resolve_percolate_in_body(
        &self,
        targets: &[String],
        body: &[u8],
        sec: &SecurityContext,
    ) -> QuorixResult<Option<Vec<u8>>> {
        if !body.windows(11).any(|w| w == b"\"percolate\"") {
            return Ok(None);
        }
        let Ok(mut doc) = serde_json::from_slice::<Value>(body) else {
            return Ok(None);
        };
        if !self.walk_percolate(targets, &mut doc, sec, 0)? {
            return Ok(None);
        }
        Ok(serde_json::to_vec(&doc).ok())
    }

    fn walk_percolate(
        &self,
        targets: &[String],
        value: &mut Value,
        sec: &SecurityContext,
        depth: usize,
    ) -> QuorixResult<bool> {
        if depth > MAX_DEPTH {
            return Ok(false);
        }
        let mut changed = false;
        match value {
            Value::Array(items) => {
                for item in items {
                    changed |= self.walk_percolate(targets, item, sec, depth + 1)?;
                }
            }
            Value::Object(map) => {
                if let Some(Value::Object(spec)) = map.get("percolate")
                    && spec.get("field").is_some_and(Value::is_string)
                {
                    let replacement = self.percolate_clause(targets, spec, sec)?;
                    map.remove("percolate");
                    map.extend(replacement);
                    return Ok(true);
                }
                for child in map.values_mut() {
                    changed |= self.walk_percolate(targets, child, sec, depth + 1)?;
                }
            }
            _ => {}
        }
        Ok(changed)
    }

    fn percolate_documents(
        &self,
        spec: &Map<String, Value>,
        sec: &SecurityContext,
    ) -> QuorixResult<Vec<Vec<u8>>> {
        let mut documents: Vec<&Value> = Vec::new();
        if let Some(one) = spec.get("document") {
            documents.push(one);
        }
        if let Some(Value::Array(many)) = spec.get("documents") {
            documents.extend(many);
        }
        if documents.len() > MAX_DOCUMENTS {
            return Err(illegal(format!(
                "a percolate query may carry at most [{MAX_DOCUMENTS}] documents"
            )));
        }
        let mut out: Vec<Vec<u8>> = documents
            .iter()
            .map(|d| serde_json::to_vec(d).unwrap_or_default())
            .collect();
        if !out.is_empty() {
            return Ok(out);
        }
        let (Some(Value::String(index)), Some(Value::String(id))) =
            (spec.get("index"), spec.get("id"))
        else {
            return Err(QuorixError::Parsing {
                reason:
                    "[percolate] query requires a [document], [documents] or an [index] and [id]"
                        .to_owned(),
                line: None,
                col: None,
                caused_by: None,
            });
        };
        let fetched = self.get_doc_with_security(index, id, true, false, sec)?;
        let Some(fetched) = fetched else {
            return Err(QuorixError::ResourceNotFound {
                resource_type: "document".to_owned(),
                resource_id: id.clone(),
                reason: format!("indexed document [{index}/{id}] couldn't be found"),
            });
        };
        out.push(fetched.source.to_vec());
        Ok(out)
    }

    /// The query that stands in for one `percolate` clause.
    fn percolate_clause(
        &self,
        targets: &[String],
        spec: &Map<String, Value>,
        sec: &SecurityContext,
    ) -> QuorixResult<Map<String, Value>> {
        let field = spec
            .get("field")
            .and_then(Value::as_str)
            .unwrap_or_default();
        let documents = self.percolate_documents(spec, sec)?;
        let mut parsed = Vec::with_capacity(documents.len());
        for bytes in &documents {
            parsed.push(PercolatorDocument::from_json_bytes(bytes)?);
        }
        let mut clauses: Vec<Value> = Vec::new();
        let mut found_field = false;
        for index in targets {
            let Ok(shard) = self.shard(index) else {
                continue;
            };
            let mut types = Vec::new();
            {
                let mapping = shard.mapping_snapshot.load();
                match mapping.get_field_path(field) {
                    Some(f) if f.field_type == FieldType::Percolator => {}
                    Some(f) => {
                        return Err(QuorixError::QueryShard {
                            reason: format!(
                                "expected field [{field}] to be of type [percolator], but is of type [{}]",
                                f.field_type.as_str()
                            ),
                            cause: None,
                        });
                    }
                    None => continue,
                }
                found_field = true;
                collect_types("", &mapping.fields, &mut types);
            }
            let mut stored = PercolatorIndex::new();
            for (name, kind) in types {
                stored.register_field_type(name, kind);
            }
            let analyzers = self.analyzers_for_targets(std::slice::from_ref(index));
            let mut request =
                SearchRequest::new(index.clone(), Query::MatchAll(MatchAllQuery { boost: 1.0 }));
            request.size = MAX_STORED_QUERIES;
            request.track_total_hits =
                quorix_query::TrackTotalHits::Count(MAX_STORED_QUERIES as u64 + 1);
            let found = self.search_with_security(std::slice::from_ref(index), &request, sec)?;
            if found.response.total_hits.value > MAX_STORED_QUERIES as u64 {
                return Err(illegal(format!(
                    "index [{index}] holds more than [{MAX_STORED_QUERIES}] stored queries"
                )));
            }
            for hit in &found.response.hits {
                let Some(source) = hit
                    .source
                    .as_deref()
                    .and_then(|b| serde_json::from_slice::<Value>(b).ok())
                else {
                    continue;
                };
                let Some(query) = at_path(&source, field) else {
                    continue;
                };
                // A stored query that cannot be read matches nothing.
                if let Ok(query) = quorix_query::parse_query_dsl(&query.to_string()) {
                    stored.register(PercolatedQuery::new(hit.id.clone(), query), &analyzers)?;
                }
            }
            let mut best: BTreeMap<String, f32> = BTreeMap::new();
            for document in &parsed {
                for matched in stored.percolate(document, &analyzers, sec)? {
                    let score = best.entry(matched.id).or_insert(matched.score);
                    *score = score.max(matched.score);
                }
            }
            // Matches that share a score travel in one clause.
            let mut by_score: BTreeMap<u32, Vec<String>> = BTreeMap::new();
            for (id, score) in best {
                by_score.entry(score.to_bits()).or_default().push(id);
            }
            for (bits, ids) in by_score {
                clauses.push(json!({"constant_score": {
                    "filter": {"bool": {"filter": [
                        {"term": {"_index": index}},
                        {"ids": {"values": ids}},
                    ]}},
                    "boost": f32::from_bits(bits),
                }}));
            }
        }
        if !found_field && !targets.is_empty() {
            return Err(QuorixError::QueryShard {
                reason: format!("field [{field}] does not exist"),
                cause: None,
            });
        }
        let mut out = Map::new();
        if clauses.is_empty() {
            out.insert("match_none".to_owned(), json!({}));
        } else {
            out.insert(
                "bool".to_owned(),
                json!({"should": clauses, "minimum_should_match": 1}),
            );
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stored_query_is_found_under_dotted_and_nested_names() {
        let nested = json!({"a": {"query": {"match_all": {}}}});
        assert!(at_path(&nested, "a.query").is_some());
        let dotted = json!({"a.query": {"match_all": {}}});
        assert!(at_path(&dotted, "a.query").is_some());
        assert!(at_path(&nested, "a.other").is_none());
    }
}
