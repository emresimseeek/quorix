//! Helpers for the extra parts of `top_hits` hits that come from a second search.

use serde_json::Value;

/// The explanation of the user's query alone: the second search wraps it in a `bool` whose
/// first clause is that query, so the wrapper's own line is dropped.
pub(crate) fn explained_query(explanation: &Value) -> Value {
    let described = |v: &Value| {
        v.get("description")
            .and_then(Value::as_str)
            .is_some_and(|d| d.contains("FieldExistsQuery [field=_primary_term]"))
    };
    // A request without a query matches everything; that query is shown as `*:*`.
    if described(explanation) {
        return serde_json::json!({"value": 1.0, "description": "*:*", "details": []});
    }
    let wrapper = explanation.get("description").and_then(Value::as_str) == Some("sum of:");
    if wrapper
        && let Some(first) = explanation
            .get("details")
            .and_then(Value::as_array)
            .and_then(|d| d.first())
    {
        if described(first) {
            return serde_json::json!({"value": 1.0, "description": "*:*", "details": []});
        }
        return first.clone();
    }
    explanation.clone()
}

#[cfg(test)]
mod tests {
    use super::explained_query;
    use serde_json::json;

    #[test]
    fn wrapper_line_is_dropped() {
        let inner = json!({"value": 1.5, "description": "weight(t:a in 1)", "details": []});
        let wrapped = json!({
            "value": 1.5,
            "description": "sum of:",
            "details": [inner.clone(), {"value": 0.0, "description": "ids", "details": []}]
        });
        assert_eq!(explained_query(&wrapped), inner);
        assert_eq!(explained_query(&inner), inner);
    }
}
