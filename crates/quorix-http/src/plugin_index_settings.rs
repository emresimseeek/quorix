//! Index settings that plugins own (`index.plugins.*`, `index.opendistro.*`): taken from the
//! body of a create-index request, in any of the forms OpenSearch accepts.

#![deny(unsafe_code)]

use std::collections::BTreeMap;

fn flatten(prefix: &str, value: &serde_json::Value, out: &mut Vec<(String, String)>) {
    match value {
        serde_json::Value::Object(map) => {
            for (key, inner) in map {
                let path = if prefix.is_empty() {
                    key.clone()
                } else {
                    format!("{prefix}.{key}")
                };
                flatten(&path, inner, out);
            }
        }
        serde_json::Value::String(text) => out.push((prefix.to_owned(), text.clone())),
        serde_json::Value::Number(number) => out.push((prefix.to_owned(), number.to_string())),
        serde_json::Value::Bool(flag) => out.push((prefix.to_owned(), flag.to_string())),
        _ => {}
    }
}

/// Copies the plugin settings of `body` into `extra`, under their full `index.` name.
pub(crate) fn extract_plugin_index_settings(body: &[u8], extra: &mut BTreeMap<String, String>) {
    let Ok(parsed) = serde_json::from_slice::<serde_json::Value>(body) else {
        return;
    };
    let Some(settings) = parsed.get("settings") else {
        return;
    };
    let mut flat = Vec::new();
    flatten("", settings, &mut flat);
    for (key, value) in flat {
        let name = key.strip_prefix("index.").unwrap_or(&key);
        if name.starts_with("plugins.") || name.starts_with("opendistro.") {
            extra.insert(format!("index.{name}"), value);
        }
    }
}
