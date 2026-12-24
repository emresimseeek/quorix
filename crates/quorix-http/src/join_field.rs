//! The `join` field of an index: how a document with a join value is indexed and how the
//! joining queries find out what the mapping lets them ask for.
//!
//! A document is indexed the way the parent-join module does it: the join field holds the name
//! of the relation, and one hidden field `<join field>#<parent relation>` holds the id that links
//! the document to its relatives (its parent's id for a child, its own id for a parent).

use quorix_common::{
    CausedBy, FieldMapping, FieldType, IndexMapping, JoinConfig, QuorixError, QuorixResult,
};
use quorix_query::{
    BoolQuery, HasChildQuery, HasParentQuery, ParentIdQuery, Query, TermQuery, TermValue,
};
use serde_json::Value;

/// Hidden keyword field that holds the routing a document of a join index was written with.
pub(crate) const ROUTING_FIELD: &str = quorix_agg::ROUTING_COLUMN;

/// The routing the document `doc` of `segment` was written with.
pub(crate) fn routing_of(
    segment: &dyn quorix_index::SegmentReader,
    doc: u32,
    sec: &quorix_common::SecurityContext,
) -> Option<String> {
    let fid = segment.field_id_by_name(ROUTING_FIELD, sec)?;
    let terms = segment.doc_values(fid, sec)?.doc_terms(doc).ok()?;
    String::from_utf8(terms.into_iter().next()?).ok()
}

/// Name of the hidden field that links the documents of `parent` relation.
pub(crate) fn link_field(join_field: &str, parent: &str) -> String {
    format!("{join_field}#{parent}")
}

/// The join field of `mapping` (join fields live at the top level).
pub(crate) fn join_field(mapping: &IndexMapping) -> Option<(&str, &FieldMapping)> {
    mapping
        .fields
        .iter()
        .find(|(_, f)| f.field_type == FieldType::Join)
        .map(|(name, f)| (name.as_str(), f))
}

fn config_of(field: &FieldMapping) -> JoinConfig {
    field.join.clone().unwrap_or_default()
}

/// What a document adds to the index for its join value.
pub(crate) struct JoinValues {
    /// Name of the join field.
    pub field: String,
    /// Name of the relation of the document.
    pub relation: String,
    /// `(link field, value)` pairs.
    pub links: Vec<(String, String)>,
}

fn failed(error_type: &str, reason: impl Into<String>) -> QuorixError {
    QuorixError::MapperParsing {
        reason: "failed to parse".to_owned(),
        index: None,
        caused_by: Some(Box::new(CausedBy::new(error_type, reason))),
    }
}

fn token_name(value: &Value) -> &'static str {
    match value {
        Value::Null => "VALUE_NULL",
        Value::Bool(true) => "VALUE_BOOLEAN",
        Value::Bool(false) => "VALUE_BOOLEAN",
        Value::Number(_) => "VALUE_NUMBER",
        Value::String(_) => "VALUE_STRING",
        Value::Array(_) => "START_ARRAY",
        Value::Object(_) => "START_OBJECT",
    }
}

/// Reads the join value of `source` and the fields it adds; `None` when the document has no join
/// value or the index no join field.
pub(crate) fn join_values(
    mapping: &IndexMapping,
    source: &[u8],
    id: &str,
) -> QuorixResult<Option<JoinValues>> {
    let Some((name, field)) = join_field(mapping) else {
        return Ok(None);
    };
    let Ok(Value::Object(root)) = serde_json::from_slice::<Value>(source) else {
        return Ok(None);
    };
    let Some(value) = root.get(name) else {
        return Ok(None);
    };
    let single = match value {
        Value::Array(items) if items.len() > 1 => {
            let first = join_values_of(name, field, &items[0], id)?;
            let link = first
                .and_then(|j| j.links.into_iter().next())
                .map_or_else(|| name.to_owned(), |(l, _)| l);
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "DocValuesField \"{link}\" appears more than once in this document (only one value is allowed per field)"
                ),
            });
        }
        Value::Array(items) if items.len() == 1 => &items[0],
        other => other,
    };
    join_values_of(name, field, single, id)
}

fn join_values_of(
    name: &str,
    field: &FieldMapping,
    value: &Value,
    id: &str,
) -> QuorixResult<Option<JoinValues>> {
    let (relation, parent) = match value {
        Value::String(s) => (Some(s.clone()), None),
        Value::Object(entries) => {
            let mut relation = None;
            let mut parent = None;
            for (key, v) in entries {
                match v {
                    Value::String(s) if key == "name" => relation = Some(s.clone()),
                    Value::String(s) if key == "parent" => parent = Some(s.clone()),
                    Value::Number(n) if key == "parent" => parent = Some(n.to_string()),
                    Value::String(_) | Value::Number(_) => {
                        return Err(failed(
                            "illegal_argument_exception",
                            format!("unknown field name [{key}] in join field [{name}]"),
                        ));
                    }
                    _ => {}
                }
            }
            (relation, parent)
        }
        other => {
            return Err(failed(
                "illegal_state_exception",
                format!(
                    "[null] expected START_OBJECT or VALUE_STRING but was: {}",
                    token_name(other)
                ),
            ));
        }
    };
    let Some(relation) = relation else {
        return Err(failed(
            "null_pointer_exception",
            "Cannot invoke \"String.equals(Object)\" because \"name\" is null",
        ));
    };
    let config = config_of(field);
    let child_of = config.parent_of(&relation);
    let is_parent = config.children_of(&relation).is_some();
    if child_of.is_none() && !is_parent {
        return Err(failed(
            "illegal_argument_exception",
            format!("unknown join name [{relation}] for field [{name}]"),
        ));
    }
    let mut links = Vec::with_capacity(2);
    if let Some(parent_relation) = child_of {
        let Some(parent) = parent else {
            return Err(failed(
                "illegal_argument_exception",
                format!("[parent] is missing for join field [{name}]"),
            ));
        };
        links.push((link_field(name, parent_relation), parent));
    }
    if is_parent {
        links.push((link_field(name, &relation), id.to_owned()));
    }
    Ok(Some(JoinValues {
        field: name.to_owned(),
        relation,
        links,
    }))
}

/// Rejects a child document that comes without `_routing`.
pub(crate) fn check_routing(
    mapping: &IndexMapping,
    source: &[u8],
    routing: Option<&str>,
) -> QuorixResult<()> {
    if routing.is_some() {
        return Ok(());
    }
    let Some(values) = join_values(mapping, source, "")? else {
        return Ok(());
    };
    let config = join_field(mapping)
        .map(|(_, f)| config_of(f))
        .unwrap_or_default();
    if config.parent_of(&values.relation).is_some() {
        return Err(failed(
            "illegal_argument_exception",
            format!("[routing] is missing for join field [{}]", values.field),
        ));
    }
    Ok(())
}

fn query_shard(reason: String) -> QuorixError {
    QuorixError::QueryShard {
        reason,
        cause: None,
    }
}

/// Checks a `has_child` query against the join field of the mapping: the query stays as it is,
/// becomes `match_none` (`ignore_unmapped`) or is refused.
pub(crate) fn resolve_has_child(mapping: &IndexMapping, q: &HasChildQuery) -> QuorixResult<Query> {
    let Some((name, field)) = join_field(mapping) else {
        return if q.ignore_unmapped {
            Ok(Query::match_none())
        } else {
            Err(query_shard(
                "[has_child] no join field has been configured".to_owned(),
            ))
        };
    };
    if config_of(field).parent_of(&q.type_name).is_some() {
        return Ok(Query::HasChild(q.clone()));
    }
    if q.ignore_unmapped {
        return Ok(Query::match_none());
    }
    Err(query_shard(format!(
        "[has_child] join field [{name}] doesn't hold [{}] as a child",
        q.type_name
    )))
}

/// Same for `has_parent`.
pub(crate) fn resolve_has_parent(
    mapping: &IndexMapping,
    q: &HasParentQuery,
) -> QuorixResult<Query> {
    let Some((name, field)) = join_field(mapping) else {
        return if q.ignore_unmapped {
            Ok(Query::match_none())
        } else {
            Err(query_shard(
                "[has_parent] no join field has been configured".to_owned(),
            ))
        };
    };
    if config_of(field).children_of(&q.parent_type).is_some() {
        return Ok(Query::HasParent(q.clone()));
    }
    if q.ignore_unmapped {
        return Ok(Query::match_none());
    }
    Err(query_shard(format!(
        "[has_parent] join field [{name}] doesn't hold [{}] as a parent",
        q.parent_type
    )))
}

/// `parent_id` is a term on the link field of the parent relation, restricted to the child
/// relation.
pub(crate) fn resolve_parent_id(mapping: &IndexMapping, q: &ParentIdQuery) -> QuorixResult<Query> {
    let Some((name, field)) = join_field(mapping) else {
        return if q.ignore_unmapped {
            Ok(Query::match_none())
        } else {
            Err(query_shard(
                "[parent_id] no join field found for index [_na_]".to_owned(),
            ))
        };
    };
    let Some(parent) = config_of(field).parent_of(&q.type_name).map(str::to_owned) else {
        return if q.ignore_unmapped {
            Ok(Query::match_none())
        } else {
            Err(query_shard(format!(
                "[parent_id] no relation found for child [{}]",
                q.type_name
            )))
        };
    };
    let term = |field: String, value: &str, boost: f32| {
        Query::Term(TermQuery {
            field,
            value: TermValue::String(value.to_owned()),
            doc_freq: None,
            boost,
        })
    };
    Ok(Query::Bool(BoolQuery {
        must: vec![term(link_field(name, &parent), &q.id, q.boost)],
        filter: vec![term(name.to_owned(), &q.type_name, 1.0)],
        ..BoolQuery::default()
    }))
}

/// Adds `_routing` to the hits of a search over join indices.
pub(crate) fn populate_routing(
    scope: &crate::engine::SearchScope,
    result: &mut crate::engine::EngineSearchResult,
    sec: &quorix_common::SecurityContext,
) {
    for (pos, hit) in result.response.hits.iter().enumerate() {
        let Some(segment) = scope.snapshot.segments.get(hit.segment_index) else {
            continue;
        };
        let Some(routing) = routing_of(segment.as_ref(), hit.doc_id, sec) else {
            continue;
        };
        if result.hit_extras.len() <= pos {
            result.hit_extras.resize_with(pos + 1, || None);
        }
        result.hit_extras[pos]
            .get_or_insert_with(serde_json::Map::new)
            .insert("_routing".to_owned(), Value::String(routing));
    }
}
