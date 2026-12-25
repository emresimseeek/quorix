//! The parameters a field mapping reports with `include_defaults=true`.

use serde_json::{Map, Value, json};

fn numeric() -> Value {
    json!({
        "index": true,
        "doc_values": true,
        "store": false,
        "skip_list": false,
        "ignore_malformed": false,
        "coerce": true,
        "null_value": null,
        "meta": {},
    })
}

fn defaults_of(field_type: &str) -> Option<Value> {
    Some(match field_type {
        "text" => json!({
            "boost": 1.0,
            "index": true,
            "store": false,
            "meta": {},
            "index_options": "positions",
            "term_vector": "no",
            "norms": true,
            "analyzer": "default",
            "search_analyzer": "default",
            "search_quote_analyzer": "default",
            "similarity": null,
            "eager_global_ordinals": false,
            "position_increment_gap": -1,
            "fielddata": false,
            "fielddata_frequency_filter": {
                "min": 0.0,
                "max": 2.147_483_647E9,
                "min_segment_size": 0,
            },
            "index_prefixes": null,
            "index_phrases": false,
        }),
        "keyword" => json!({
            "index": true,
            "doc_values": true,
            "store": false,
            "null_value": null,
            "eager_global_ordinals": false,
            "ignore_above": 2_147_483_647,
            "index_options": "docs",
            "norms": false,
            "similarity": null,
            "use_similarity": false,
            "normalizer": "default",
            "split_queries_on_whitespace": false,
            "boost": 1.0,
            "meta": {},
        }),
        "long" | "integer" | "short" | "byte" | "double" | "float" | "half_float" => numeric(),
        "boolean" => json!({
            "meta": {},
            "boost": 1.0,
            "doc_values": true,
            "index": true,
            "null_value": null,
            "store": false,
        }),
        "date" => json!({
            "index": true,
            "doc_values": true,
            "store": false,
            "skip_list": false,
            "format": "strict_date_optional_time||epoch_millis",
            "print_format": "strict_date_optional_time",
            "locale": "",
            "null_value": null,
            "ignore_malformed": false,
            "boost": 1.0,
            "meta": {},
        }),
        "ip" => json!({
            "index": true,
            "doc_values": true,
            "store": false,
            "ignore_malformed": false,
            "null_value": null,
            "meta": {},
        }),
        "geo_point" => json!({
            "boost": 1.0,
            "index": true,
            "doc_values": true,
            "store": false,
            "meta": {},
            "ignore_malformed": false,
            "ignore_z_value": true,
            "null_value": null,
        }),
        _ => return None,
    })
}

/// `mapping` (one field as rendered by `GET _mapping`) with the defaults that it leaves out.
pub(crate) fn with_defaults(mapping: &mut Map<String, Value>) {
    let Some(field_type) = mapping
        .get("type")
        .and_then(Value::as_str)
        .map(str::to_owned)
    else {
        return;
    };
    let Some(Value::Object(defaults)) = defaults_of(&field_type) else {
        return;
    };
    for (key, value) in defaults {
        mapping.entry(key).or_insert(value);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn explicit_parameters_win_over_defaults() {
        let mut field = json!({"type": "keyword", "ignore_above": 20})
            .as_object()
            .cloned()
            .unwrap_or_default();
        with_defaults(&mut field);
        assert_eq!(field["ignore_above"], 20);
        assert_eq!(field["index"], true);
        assert_eq!(field["normalizer"], "default");
    }

    #[test]
    fn text_reports_the_default_analyzer() {
        let mut field = json!({"type": "text"})
            .as_object()
            .cloned()
            .unwrap_or_default();
        with_defaults(&mut field);
        assert_eq!(field["analyzer"], "default");
    }
}
