//! The `indices` section of `_search_shards`: the aliases of each index that the request named,
//! and the filter that those aliases put on a search.

#![deny(unsafe_code)]

use quorix_common::metadata::wildcard_match;
use serde_json::{Map, Value, json};

use quorix_common::{AliasDefinition, ClusterState};

/// Aliases (sorted) and the combined filter of `index` for the index expression `requested`.
pub(crate) fn describe(
    state: &ClusterState,
    index: &str,
    requested: Option<&str>,
) -> Map<String, Value> {
    let mut out = Map::new();
    let aliases = state.aliases_for_index(index);
    let components: Vec<&str> = requested
        .map(|expr| {
            expr.split(',')
                .map(str::trim)
                .filter(|c| !c.is_empty())
                .collect()
        })
        .unwrap_or_default();
    let all = components.is_empty() || components.contains(&"_all");
    let names_index = all
        || components
            .iter()
            .any(|c| *c == index || (c.contains('*') && wildcard_match(c, index)));
    let matched: Vec<(&String, &AliasDefinition)> = aliases
        .iter()
        .filter(|(alias, _)| {
            all || components
                .iter()
                .any(|c| *c == alias.as_str() || (c.contains('*') && wildcard_match(c, alias)))
        })
        .collect();
    if matched.is_empty() {
        return out;
    }
    out.insert(
        "aliases".to_owned(),
        Value::Array(
            matched
                .iter()
                .map(|(alias, _)| Value::String((*alias).clone()))
                .collect(),
        ),
    );
    // The index itself, or an alias without a filter, lets every document through.
    if names_index || matched.iter().any(|(_, def)| def.filter.is_none()) {
        return out;
    }
    let mut filters: Vec<Value> = matched
        .iter()
        .filter_map(|(_, def)| def.filter.as_deref())
        .filter_map(|raw| serde_json::from_str::<Value>(raw).ok())
        .map(canonical)
        .collect();
    let filter = match filters.len() {
        0 => return out,
        1 => filters.remove(0),
        _ => json!({"bool": {"should": filters, "adjust_pure_negative": true, "boost": 1.0}}),
    };
    out.insert("filter".to_owned(), filter);
    out
}

/// A `term` query in the long form that OpenSearch prints; other queries stay as written.
fn canonical(query: Value) -> Value {
    let Some(Value::Object(term)) = query.get("term") else {
        return query;
    };
    let mut fields = Map::new();
    for (field, body) in term {
        let mut long = Map::new();
        match body {
            Value::Object(members) => {
                for (key, value) in members {
                    long.insert(key.clone(), value.clone());
                }
                long.entry("boost").or_insert(json!(1.0));
            }
            value => {
                long.insert("value".to_owned(), value.clone());
                long.insert("boost".to_owned(), json!(1.0));
            }
        }
        fields.insert(field.clone(), Value::Object(long));
    }
    json!({"term": fields})
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn term_filters_are_printed_in_the_long_form() {
        let short = canonical(json!({"term": {"field": "value1"}}));
        assert_eq!(
            short,
            json!({"term": {"field": {"value": "value1", "boost": 1.0}}})
        );
        let other = json!({"match_all": {}});
        assert_eq!(canonical(other.clone()), other);
    }
}
