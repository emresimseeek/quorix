//! Rollover info of an index: when and under which conditions an alias or data stream rolled
//! away from it. It lives in the index settings under an internal key, so it is durable and part
//! of the index metadata.

use std::collections::BTreeMap;

use quorix_common::IndexMetadata;
use serde_json::{Map, Value};

/// Prefix of the internal setting keys; one key per alias or data stream.
const KEY_PREFIX: &str = "__quorix_rollover.";

/// Setting update (`key`, JSON text) that records a rollover done at `time_ms`.
pub(crate) fn entry(
    alias: &str,
    time_ms: i64,
    conditions: &BTreeMap<String, bool>,
) -> (String, String) {
    let met: Map<String, Value> = conditions
        .iter()
        .filter(|(_, met)| **met)
        .map(|(label, _)| split_condition(label))
        .collect();
    let value = serde_json::json!({ "time": time_ms, "met": met });
    (format!("{KEY_PREFIX}{alias}"), value.to_string())
}

/// `"[max_docs: 100]"` becomes (`"max_docs"`, 100).
fn split_condition(label: &str) -> (String, Value) {
    let inner = label.trim_start_matches('[').trim_end_matches(']');
    match inner.split_once(": ") {
        Some((name, raw)) => {
            let value = raw
                .parse::<u64>()
                .map_or_else(|_| Value::String(raw.to_owned()), Value::from);
            (name.to_owned(), value)
        }
        None => (inner.to_owned(), Value::Bool(true)),
    }
}

fn infos(meta: &IndexMetadata) -> impl Iterator<Item = (&str, Value)> {
    meta.settings.extra.iter().filter_map(|(key, raw)| {
        let alias = key.strip_prefix(KEY_PREFIX)?;
        Some((alias, serde_json::from_str::<Value>(raw).ok()?))
    })
}

/// Oldest rollover time of the index in epoch milliseconds, as the index management plugin
/// takes it for `min_rollover_age`.
pub(crate) fn oldest_rollover_ms(meta: &IndexMetadata) -> Option<u64> {
    infos(meta)
        .filter_map(|(_, info)| info.get("time")?.as_u64())
        .min()
}

/// Rollover time of the index away from `alias` in epoch milliseconds.
pub(crate) fn rolled_over_from_ms(meta: &IndexMetadata, alias: &str) -> Option<u64> {
    infos(meta)
        .find(|(name, _)| *name == alias)
        .and_then(|(_, info)| info.get("time")?.as_u64())
}

/// Appends `,"rollover_info":{...}` when the index has rolled over; nothing otherwise.
pub(crate) fn write_json(out: &mut Vec<u8>, meta: &IndexMetadata) {
    let mut map = Map::new();
    for (alias, info) in infos(meta) {
        let mut shown = Map::new();
        shown.insert(
            "met_conditions".to_owned(),
            info.get("met")
                .cloned()
                .unwrap_or(Value::Object(Map::new())),
        );
        shown.insert(
            "time".to_owned(),
            info.get("time").cloned().unwrap_or(Value::Null),
        );
        map.insert(alias.to_owned(), Value::Object(shown));
    }
    if map.is_empty() {
        return;
    }
    out.extend_from_slice(b",\"rollover_info\":");
    out.extend_from_slice(Value::Object(map).to_string().as_bytes());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn condition_labels_become_names_and_values() {
        assert_eq!(
            split_condition("[max_docs: 100]"),
            ("max_docs".into(), Value::from(100u64))
        );
        assert_eq!(
            split_condition("[max_age: 7d]"),
            ("max_age".into(), Value::from("7d"))
        );
    }

    #[test]
    fn only_met_conditions_are_kept() {
        let mut conditions = BTreeMap::new();
        conditions.insert("[max_docs: 5]".to_owned(), true);
        conditions.insert("[max_age: 1d]".to_owned(), false);
        let (key, value) = entry("logs", 42, &conditions);
        assert_eq!(key, "__quorix_rollover.logs");
        assert_eq!(value, r#"{"met":{"max_docs":5},"time":42}"#);
    }
}
