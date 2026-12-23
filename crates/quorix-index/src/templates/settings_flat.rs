//! Index settings of templates and create requests in one shape: flat keys with the `index.`
//! prefix, whatever mix of nested and flat spelling the request used.

#![deny(unsafe_code)]

use std::collections::BTreeMap;

use serde_json::{Map, Value};

/// How deep nested settings may go; deeper input is not read.
const MAX_DEPTH: usize = 32;

fn flatten_into(prefix: &str, value: &Value, depth: usize, out: &mut BTreeMap<String, Value>) {
    match value {
        Value::Object(map) if !map.is_empty() && depth < MAX_DEPTH => {
            for (key, inner) in map {
                flatten_into(&format!("{prefix}.{key}"), inner, depth + 1, out);
            }
        }
        Value::Object(_) => {}
        other => {
            out.insert(prefix.to_owned(), other.clone());
        }
    }
}

/// Reads `settings` into flat `index.`-prefixed keys. Later keys win over earlier ones that
/// name the same setting.
#[must_use]
pub fn flatten_index_settings(settings: &Map<String, Value>) -> BTreeMap<String, Value> {
    let mut out = BTreeMap::new();
    for (key, value) in settings {
        let full = if key == "index" || key.starts_with("index.") {
            key.clone()
        } else {
            format!("index.{key}")
        };
        flatten_into(&full, value, 0, &mut out);
    }
    out
}

/// The settings as nested objects (`{"index": {"blocks": {"write": ..}}}`); `null` values are
/// left out.
#[must_use]
pub fn nest_settings(flat: &BTreeMap<String, Value>) -> Map<String, Value> {
    let mut root = Map::new();
    'keys: for (key, value) in flat {
        if value.is_null() {
            continue;
        }
        let mut node = &mut root;
        let mut parts = key.split('.').peekable();
        while let Some(part) = parts.next() {
            if parts.peek().is_none() {
                node.insert(part.to_owned(), value.clone());
                continue 'keys;
            }
            let entry = node
                .entry(part.to_owned())
                .or_insert_with(|| Value::Object(Map::new()));
            let Value::Object(next) = entry else {
                continue 'keys;
            };
            node = next;
        }
    }
    root
}

/// A setting value as text, the way `GET` prints it.
#[must_use]
pub fn setting_text(value: &Value) -> Value {
    match value {
        Value::String(_) | Value::Null => value.clone(),
        Value::Array(items) => Value::Array(items.iter().map(setting_text).collect()),
        other => Value::String(other.to_string()),
    }
}
