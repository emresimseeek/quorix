//! `stored_fields` of a search: the values of the stored fields among the requested names, shown
//! as `fields` of each hit.

use std::collections::BTreeMap;

use quorix_common::QuorixResult;
use quorix_common::metadata::{FieldMapping, IndexMapping};
use quorix_search::FieldValue;
use serde_json::Value;

use crate::engine::{EngineSearchResult, SearchScope};
use crate::fetch_fields::simple_match;

fn is_value(name: &str) -> bool {
    !matches!(name, "_source" | "_routing" | "_none_" | "_id")
}

/// Whether `names` ask for stored fields of the documents.
pub(crate) fn wants_values(names: Option<&[String]>) -> bool {
    names.is_some_and(|names| names.iter().any(|name| is_value(name)))
}

/// Adds the stored fields named in `names` to the `fields` of every hit.
pub(crate) fn populate(
    scope: &SearchScope,
    names: &[String],
    result: &mut EngineSearchResult,
) -> QuorixResult<()> {
    let wanted: Vec<&str> = names
        .iter()
        .map(String::as_str)
        .filter(|name| is_value(name))
        .collect();
    if wanted.is_empty() {
        return Ok(());
    }
    let mut stored: BTreeMap<usize, Vec<String>> = BTreeMap::new();
    for hit in &mut result.response.hits {
        let Some(&index) = scope.snapshot.owners.get(hit.segment_index) else {
            continue;
        };
        let Some(shard) = scope.snapshot.shards.get(index) else {
            continue;
        };
        let fields = stored.entry(index).or_insert_with(|| {
            let mapping = shard.mapping_snapshot.load();
            stored_names(&mapping, &wanted)
        });
        if fields.is_empty() {
            continue;
        }
        let Some(source) = hit
            .full_source
            .as_deref()
            .or(hit.source.as_deref())
            .and_then(|bytes| serde_json::from_slice::<Value>(bytes).ok())
        else {
            continue;
        };
        for name in fields.iter() {
            let mut node = &source;
            let mut found = true;
            for part in name.split('.') {
                match node.get(part) {
                    Some(next) => node = next,
                    None => {
                        found = false;
                        break;
                    }
                }
            }
            if !found || node.is_null() {
                continue;
            }
            let values = match node {
                Value::Array(items) => items.iter().filter_map(value_of).collect(),
                single => value_of(single).into_iter().collect(),
            };
            // A field that is also a doc value field lists its stored values first.
            let mut values: Vec<FieldValue> = values;
            if let Some(existing) = hit.fields.remove(name) {
                values.extend(existing);
            }
            hit.fields.insert(name.clone(), values);
        }
    }
    Ok(())
}

/// The stored fields of `mapping` that `wanted`, names or patterns with `*`, ask for.
fn stored_names(mapping: &IndexMapping, wanted: &[&str]) -> Vec<String> {
    fn walk(
        prefix: &str,
        fields: &BTreeMap<String, FieldMapping>,
        wanted: &[&str],
        out: &mut Vec<String>,
    ) {
        for (name, field) in fields {
            let path = if prefix.is_empty() {
                name.clone()
            } else {
                format!("{prefix}.{name}")
            };
            if (field.stored || field.store == Some(true))
                && wanted.iter().any(|pattern| simple_match(pattern, &path))
            {
                out.push(path.clone());
            }
            walk(&path, &field.sub_fields, wanted, out);
        }
    }
    let mut out = Vec::new();
    walk("", &mapping.fields, wanted, &mut out);
    out
}

fn value_of(value: &Value) -> Option<FieldValue> {
    Some(match value {
        Value::Null => return None,
        Value::Bool(b) => FieldValue::Bool(*b),
        Value::Number(n) => match (n.as_i64(), n.as_u64()) {
            (Some(v), _) => FieldValue::I64(v),
            (None, Some(v)) => FieldValue::U64(v),
            _ => FieldValue::F64(n.as_f64().unwrap_or(0.0)),
        },
        Value::String(s) => FieldValue::Keyword(s.clone()),
        Value::Array(items) => FieldValue::Array(items.iter().filter_map(value_of).collect()),
        Value::Object(map) => FieldValue::Map(
            map.iter()
                .filter_map(|(k, v)| value_of(v).map(|v| (k.clone(), v)))
                .collect(),
        ),
    })
}
