//! Index-time check of a stored percolator query: every field it names must be mapped.

use quorix_common::{CausedBy, QuorixError};
use serde_json::Value;

/// Query types whose body is `{ "<field>": ... }`.
const FIELD_KEYED: &[&str] = &[
    "match",
    "match_phrase",
    "match_phrase_prefix",
    "match_bool_prefix",
    "term",
    "terms",
    "range",
    "prefix",
    "wildcard",
    "regexp",
    "fuzzy",
];

/// Keys of a `terms` body that are not field names.
const NON_FIELD_KEYS: &[&str] = &["boost", "_name"];

/// Returns the first field named by the query `json` that `mapped` does not know.
pub(crate) fn first_unmapped_field(json: &str, mapped: impl Fn(&str) -> bool) -> Option<String> {
    let value: Value = serde_json::from_str(json).ok()?;
    let mut found = None;
    walk_query(&value, 0, &mut |name| {
        if found.is_none() && !is_known(name, &mapped) {
            found = Some(name.to_owned());
        }
    });
    found
}

/// The error of a stored query that names an unmapped field.
pub(crate) fn unmapped_error(index_name: &str, field: &str) -> QuorixError {
    let mut cause = CausedBy::new(
        "query_shard_exception",
        format!("No field mapping can be found for the field with name [{field}]"),
    );
    cause.index = Some(index_name.to_owned());
    QuorixError::MapperParsing {
        reason: "failed to parse".to_owned(),
        index: None,
        caused_by: Some(Box::new(cause)),
    }
}

fn is_known(name: &str, mapped: &impl Fn(&str) -> bool) -> bool {
    name.is_empty() || name.starts_with('_') || name.contains(['*', '?']) || mapped(name)
}

fn walk_query(query: &Value, depth: usize, report: &mut impl FnMut(&str)) {
    if depth > 32 {
        return;
    }
    let Some(object) = query.as_object() else {
        return;
    };
    for (kind, body) in object {
        walk_clause(kind, body, depth, report);
    }
}

fn walk_each(value: &Value, depth: usize, report: &mut impl FnMut(&str)) {
    match value {
        Value::Array(items) => items.iter().for_each(|v| walk_query(v, depth + 1, report)),
        other => walk_query(other, depth + 1, report),
    }
}

fn walk_clause(kind: &str, body: &Value, depth: usize, report: &mut impl FnMut(&str)) {
    match kind {
        "bool" => {
            for key in ["must", "filter", "should", "must_not"] {
                if let Some(inner) = body.get(key) {
                    walk_each(inner, depth, report);
                }
            }
        }
        "constant_score" => {
            if let Some(inner) = body.get("filter") {
                walk_query(inner, depth + 1, report);
            }
        }
        "boosting" => {
            for key in ["positive", "negative"] {
                if let Some(inner) = body.get(key) {
                    walk_query(inner, depth + 1, report);
                }
            }
        }
        "dis_max" => {
            if let Some(inner) = body.get("queries") {
                walk_each(inner, depth, report);
            }
        }
        "function_score" | "nested" => {
            if let Some(inner) = body.get("query") {
                walk_query(inner, depth + 1, report);
            }
        }
        "exists" => {
            if let Some(field) = body.get("field").and_then(Value::as_str) {
                report(field);
            }
        }
        "multi_match" | "simple_query_string" | "query_string" => {
            if let Some(fields) = body.get("fields").and_then(Value::as_array) {
                for field in fields.iter().filter_map(Value::as_str) {
                    report(field.split('^').next().unwrap_or(field));
                }
            }
            if let Some(field) = body.get("default_field").and_then(Value::as_str) {
                report(field);
            }
            if kind == "query_string"
                && let Some(text) = body.get("query").and_then(Value::as_str)
            {
                for field in query_string_fields(text) {
                    report(&field);
                }
            }
        }
        _ if FIELD_KEYED.contains(&kind) => {
            if let Some(object) = body.as_object() {
                for field in object.keys() {
                    if kind != "terms" || !NON_FIELD_KEYS.contains(&field.as_str()) {
                        report(field);
                    }
                }
            }
        }
        _ => {}
    }
}

/// The `field:` prefixes of a query string; quoted text and escaped colons are skipped.
fn query_string_fields(text: &str) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    let mut fields = Vec::new();
    let mut current = String::new();
    let mut in_quotes = false;
    let mut expect_exists_field = false;
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        match c {
            '\\' => {
                current.clear();
                i += 2;
                continue;
            }
            '"' => {
                in_quotes = !in_quotes;
                current.clear();
            }
            ':' if !in_quotes => {
                let name = current.trim_start_matches(['(', '+', '-', '!']);
                if name == "_exists_" {
                    expect_exists_field = true;
                } else if !name.is_empty() {
                    fields.push(name.to_owned());
                }
                current.clear();
            }
            _ if in_quotes => {}
            c if c.is_whitespace() || matches!(c, ')' | '[' | ']' | '{' | '}' | '^' | '~') => {
                if expect_exists_field && !current.is_empty() {
                    let name = current.trim_start_matches(['(', '+', '-', '!']);
                    if !name.is_empty() {
                        fields.push(name.to_owned());
                    }
                    expect_exists_field = false;
                }
                current.clear();
            }
            c => current.push(c),
        }
        i += 1;
    }
    if expect_exists_field && !current.is_empty() {
        let name = current.trim_start_matches(['(', '+', '-', '!']);
        if !name.is_empty() {
            fields.push(name.to_owned());
        }
    }
    fields
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unmapped(json: &str) -> Option<String> {
        first_unmapped_field(json, |name| matches!(name, "foo" | "t"))
    }

    #[test]
    fn names_the_first_unmapped_field() {
        assert_eq!(
            unmapped(r#"{"query_string":{"query":"unmapped: *"}}"#).as_deref(),
            Some("unmapped")
        );
        assert_eq!(
            unmapped(r#"{"bool":{"filter":[{"term":{"foo":"a"}},{"match":{"zz":"a"}}]}}"#)
                .as_deref(),
            Some("zz")
        );
        assert_eq!(
            unmapped(r#"{"multi_match":{"query":"x","fields":["t^2","other"]}}"#).as_deref(),
            Some("other")
        );
    }

    #[test]
    fn mapped_wildcard_and_meta_fields_pass() {
        assert_eq!(unmapped(r#"{"match_all":{}}"#), None);
        assert_eq!(
            unmapped(r#"{"query_string":{"query":"x AND \"a:b\""}}"#),
            None
        );
        assert_eq!(unmapped(r#"{"term":{"_id":"1"}}"#), None);
        assert_eq!(
            unmapped(r#"{"simple_query_string":{"query":"x","fields":["t*"]}}"#),
            None
        );
    }
}
