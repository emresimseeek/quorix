//! Helpers for the extra parts of `top_hits` hits that come from a second search.

use serde_json::Value;

/// For a request without a query on an index with nested fields, the root filter shows up as
/// `FieldExistsQuery [field=_primary_term]`; OpenSearch shows `*:*`.
pub(crate) fn explained_query(explanation: &Value, has_query: bool) -> Value {
    let described = !has_query
        && explanation
            .get("description")
            .and_then(Value::as_str)
            .is_some_and(|d| d.contains("FieldExistsQuery [field=_primary_term]"))
        && explanation.get("value").and_then(Value::as_f64) == Some(1.0);
    if described {
        return serde_json::json!({"value": 1.0, "description": "*:*", "details": []});
    }
    explanation.clone()
}

#[cfg(test)]
mod tests {
    use super::explained_query;
    use serde_json::json;

    #[test]
    fn root_filter_becomes_match_all_only_without_a_query() {
        let root_filter = json!({
            "value": 1.0,
            "description": "ConstantScore(FieldExistsQuery [field=_primary_term])",
            "details": []
        });
        assert_eq!(
            explained_query(&root_filter, false),
            json!({"value": 1.0, "description": "*:*", "details": []})
        );
        assert_eq!(explained_query(&root_filter, true), root_filter);

        let real_bool = json!({
            "value": 1.5,
            "description": "sum of:",
            "details": [
                {"value": 1.5, "description": "weight(t:a in 1)", "details": []},
                {"value": 0.0, "description": "match on required clause, product of:", "details": []}
            ]
        });
        assert_eq!(explained_query(&real_bool, true), real_bool);
    }
}
