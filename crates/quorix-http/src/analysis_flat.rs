//! Dotted `index.analysis.*` settings of a create-index body, expanded into the nested form.

use serde_json::{Map, Value};

/// Collects the settings written as flat keys (`index.analysis.analyzer.x.type`, `analysis.…`),
/// at the top of the settings object or inside its `index` object, as one nested object.
pub(crate) fn expand_flat_analysis(settings: &Map<String, Value>) -> Option<Value> {
    let mut out = Map::new();
    let mut take = |map: &Map<String, Value>| {
        for (key, value) in map {
            let path = key
                .strip_prefix("index.analysis.")
                .or_else(|| key.strip_prefix("analysis."));
            if let Some(path) = path {
                insert_path(&mut out, path, value.clone());
            }
        }
    };
    take(settings);
    if let Some(Value::Object(index)) = settings.get("index") {
        take(index);
    }
    (!out.is_empty()).then_some(Value::Object(out))
}

fn insert_path(root: &mut Map<String, Value>, path: &str, value: Value) {
    let mut parts = path.split('.').peekable();
    let mut cur = root;
    while let Some(part) = parts.next() {
        if parts.peek().is_none() {
            cur.insert(part.to_owned(), value);
            return;
        }
        let entry = cur
            .entry(part.to_owned())
            .or_insert_with(|| Value::Object(Map::new()));
        if !entry.is_object() {
            *entry = Value::Object(Map::new());
        }
        let Value::Object(next) = entry else { return };
        cur = next;
    }
}

/// Merges `extra` into `base`, objects key by key, anything else replaced.
pub(crate) fn merge_json(base: &mut Value, extra: Value) {
    match (base, extra) {
        (Value::Object(a), Value::Object(b)) => {
            for (k, v) in b {
                match a.get_mut(&k) {
                    Some(slot) => merge_json(slot, v),
                    None => {
                        a.insert(k, v);
                    }
                }
            }
        }
        (slot, v) => *slot = v,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flat_keys_become_nested() {
        let settings: Value = serde_json::json!({
            "index.analysis.analyzer.default.type": "simple",
            "index": {"analysis.filter.f.type": "stop"},
            "number_of_shards": 1
        });
        let got = expand_flat_analysis(settings.as_object().unwrap()).unwrap();
        assert_eq!(
            got,
            serde_json::json!({
                "analyzer": {"default": {"type": "simple"}},
                "filter": {"f": {"type": "stop"}}
            })
        );
    }
}
