//! Resolves the `terms` lookups of a whole search body, so that every part that holds a query
//! (aggregation filters, rescore, highlight, inner hits, ...) sees plain values.

use quorix_common::{QuorixResult, SecurityContext};
use quorix_query::{Query, TermValue};
use serde_json::{Map, Value};

use crate::engine::SingleNodeEngine;

/// Deepest nesting the walk follows; the JSON parser stops deeper bodies before.
const MAX_DEPTH: usize = 128;

fn is_lookup_spec(value: &Value) -> bool {
    value.as_object().is_some_and(|spec| {
        spec.get("index").is_some_and(Value::is_string)
            && spec.get("path").is_some_and(Value::is_string)
            && (spec.contains_key("id") || spec.contains_key("query"))
    })
}

fn term_json(value: TermValue) -> Value {
    match value {
        TermValue::String(s) => Value::String(s),
        TermValue::Bool(b) => Value::Bool(b),
        TermValue::Int(i) => Value::from(i),
        TermValue::Uint(u) => Value::from(u),
        TermValue::Float(f) => serde_json::Number::from_f64(f).map_or(Value::Null, Value::Number),
    }
}

impl SingleNodeEngine {
    /// Replaces each `terms` lookup of `body` with the values it fetches. `None` when the body
    /// holds no lookup.
    pub(crate) fn resolve_terms_lookups_in_body(
        &self,
        body: &[u8],
        sec: &SecurityContext,
    ) -> QuorixResult<Option<Vec<u8>>> {
        // Cheap test first: a lookup always names its `path`.
        if !body.windows(6).any(|w| w == b"\"path\"") {
            return Ok(None);
        }
        let Ok(mut doc) = serde_json::from_slice::<Value>(body) else {
            return Ok(None);
        };
        if !self.walk_lookups(&mut doc, sec, 0)? {
            return Ok(None);
        }
        Ok(serde_json::to_vec(&doc).ok())
    }

    fn walk_lookups(
        &self,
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
                    changed |= self.walk_lookups(item, sec, depth + 1)?;
                }
            }
            Value::Object(map) => {
                if let Some(Value::Object(terms)) = map.get_mut("terms")
                    && terms.values().any(is_lookup_spec)
                {
                    changed |= self.resolve_terms_object(terms, sec)?;
                }
                for child in map.values_mut() {
                    changed |= self.walk_lookups(child, sec, depth + 1)?;
                }
            }
            _ => {}
        }
        Ok(changed)
    }

    fn resolve_terms_object(
        &self,
        terms: &mut Map<String, Value>,
        sec: &SecurityContext,
    ) -> QuorixResult<bool> {
        let Some(field) = terms
            .iter()
            .find(|(_, v)| is_lookup_spec(v))
            .map(|(k, _)| k.clone())
        else {
            return Ok(false);
        };
        let mut one = Map::new();
        for (key, value) in terms.iter() {
            if *key == field || key == "value_type" || key == "boost" {
                one.insert(key.clone(), value.clone());
            }
        }
        let text =
            Value::Object(Map::from_iter([("terms".to_owned(), Value::Object(one))])).to_string();
        // A lookup that fails to parse is left for the regular parser to report.
        let Ok(Query::TermsLookup(lookup)) = quorix_query::parse_query_dsl(&text) else {
            return Ok(false);
        };
        let values = self.fetch_lookup_values(&lookup, sec)?;
        terms.remove("value_type");
        terms.insert(
            field,
            Value::Array(values.into_iter().map(term_json).collect()),
        );
        Ok(true)
    }
}
