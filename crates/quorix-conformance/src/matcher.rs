//! Shared JSON dot-path traversal, variable substitution, and assertion matchers.
//!
//! Used by both classic REST YAML suites (`classic.rs`) and OpenAPI story suites (`story.rs`).

use std::collections::BTreeMap;

use regex::Regex;
use serde_json::Value;

/// Resolves a dot-separated JSON path (`hits.hits.0._id`, `version.lucene_version`, `""` for root).
#[must_use]
pub fn json_get_path<'a>(root: &'a Value, path: &str) -> Option<&'a Value> {
    let trimmed = path.trim();
    if trimmed.is_empty() || trimmed == "$" {
        return Some(root);
    }
    let trimmed = trimmed.strip_prefix("$.").unwrap_or(trimmed);
    let mut current = root;
    for segment in trimmed.split('.') {
        if segment.is_empty() {
            continue;
        }
        match current {
            Value::Object(map) => {
                current = map.get(segment)?;
            }
            Value::Array(items) => {
                let idx = segment.parse::<usize>().ok()?;
                current = items.get(idx)?;
            }
            _ => return None,
        }
    }
    Some(current)
}

/// Substitutes `$var` and `${var}` placeholders in `input` using `stash`.
#[must_use]
pub fn substitute_vars(input: &str, stash: &BTreeMap<String, Value>) -> String {
    if !input.contains('$') || stash.is_empty() {
        return input.to_owned();
    }

    let mut out = String::with_capacity(input.len());
    let bytes = input.as_bytes();
    let mut i = 0;

    while i < bytes.len() {
        if bytes[i] == b'$' {
            if bytes.get(i + 1) == Some(&b'{') {
                // `${var}` syntax.
                if let Some(rel_end) = input[i + 2..].find('}') {
                    let var_name = &input[i + 2..i + 2 + rel_end];
                    if let Some(val) = stash.get(var_name) {
                        out.push_str(&value_to_subst_string(val));
                        i += 3 + rel_end;
                        continue;
                    }
                }
            } else {
                // `$var` syntax (identifier chars: ASCII alphanumeric, `_`).
                let start = i + 1;
                let mut end = start;
                while end < bytes.len()
                    && (bytes[end].is_ascii_alphanumeric() || bytes[end] == b'_')
                {
                    end += 1;
                }
                if end > start {
                    let var_name = &input[start..end];
                    if let Some(val) = stash.get(var_name) {
                        out.push_str(&value_to_subst_string(val));
                        i = end;
                        continue;
                    }
                }
            }
        }
        let ch = input[i..].chars().next().unwrap_or(' ');
        out.push(ch);
        i += ch.len_utf8();
    }

    out
}

/// Recursively substitutes `$var` / `${var}` placeholders in a [`Value`].
/// If a string equals *exactly* `$var` or `${var}`, returns the typed stashed [`Value`].
#[must_use]
pub fn substitute_json(val: &Value, stash: &BTreeMap<String, Value>) -> Value {
    match val {
        Value::String(s) => {
            if let Some(name) = exact_var_ref(s)
                && let Some(found) = stash.get(name)
            {
                return found.clone();
            }
            Value::String(substitute_vars(s, stash))
        }
        Value::Array(items) => {
            Value::Array(items.iter().map(|v| substitute_json(v, stash)).collect())
        }
        Value::Object(map) => {
            let mut out = serde_json::Map::with_capacity(map.len());
            for (k, v) in map {
                let new_k = substitute_vars(k, stash);
                out.insert(new_k, substitute_json(v, stash));
            }
            Value::Object(out)
        }
        other => other.clone(),
    }
}

fn exact_var_ref(s: &str) -> Option<&str> {
    if let Some(inner) = s.strip_prefix("${").and_then(|r| r.strip_suffix('}'))
        && !inner.is_empty()
        && inner
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_')
    {
        return Some(inner);
    }
    if let Some(inner) = s.strip_prefix('$')
        && !inner.is_empty()
        && inner
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_')
    {
        return Some(inner);
    }
    None
}

/// Converts a stashed JSON value to a string suitable for path/query/text substitution.
#[must_use]
pub fn value_to_subst_string(val: &Value) -> String {
    match val {
        Value::Null => String::new(),
        Value::Bool(b) => b.to_string(),
        Value::Number(n) => n.to_string(),
        Value::String(s) => s.clone(),
        other => serde_json::to_string(other).unwrap_or_default(),
    }
}

/// Checks if a pattern string is a `/regex/` matcher and compiles it.
#[must_use]
pub fn parse_regex_literal(s: &str) -> Option<Result<Regex, regex::Error>> {
    if s.len() >= 2 && s.starts_with('/') {
        // Support trailing `/regex/` or `/regex/flags`.
        if let Some(last_slash) = s[1..].rfind('/') {
            let pattern = &s[1..=last_slash];
            let flags = &s[last_slash + 2..];
            if flags
                .bytes()
                .all(|b| matches!(b, b'i' | b'm' | b's' | b'x'))
            {
                let mut full = String::new();
                if !flags.is_empty() {
                    full.push_str("(?");
                    full.push_str(flags);
                    full.push(')');
                }
                full.push_str(pattern);
                return Some(Regex::new(&full));
            }
        }
    }
    None
}

/// Asserts that `actual` matches `expected` using OpenSearch YAML conformance semantics:
/// - `/regex/` string matches stringified `actual`
/// - Object `expected` matches as a subset of object `actual`
/// - Array `expected` matches element-by-element (exact length)
/// - Numbers compare numerically (`1 == 1.0`)
/// - Primitives compare for exact equality
pub fn assert_match(actual: &Value, expected: &Value, path: &str) -> Result<(), String> {
    if let Value::String(exp_s) = expected
        && let Some(re_res) = parse_regex_literal(exp_s)
    {
        let re = re_res.map_err(|e| format!("invalid regex `{exp_s}` at `{path}`: {e}"))?;
        let act_s = value_to_subst_string(actual);
        if re.is_match(&act_s) {
            return Ok(());
        }
        return Err(format!(
            "regex mismatch at `{path}`: expected /{}/ to match `{act_s}`",
            re.as_str()
        ));
    }

    match (actual, expected) {
        (Value::Null, Value::Null) => Ok(()),
        (Value::Bool(a), Value::Bool(e)) if a == e => Ok(()),
        (Value::Number(a), Value::Number(e)) => {
            if let (Some(ai), Some(ei)) = (a.as_i64(), e.as_i64()) {
                if ai == ei {
                    return Ok(());
                }
            } else if let (Some(au), Some(eu)) = (a.as_u64(), e.as_u64()) {
                if au == eu {
                    return Ok(());
                }
            } else if let (Some(af), Some(ef)) = (a.as_f64(), e.as_f64())
                && (af - ef).abs() <= 1e-9
            {
                return Ok(());
            }
            Err(format!(
                "numeric mismatch at `{path}`: actual={a}, expected={e}"
            ))
        }
        (Value::String(a), Value::String(e)) if a == e => Ok(()),
        (Value::Array(act_items), Value::Array(exp_items)) => {
            if act_items.len() != exp_items.len() {
                return Err(format!(
                    "array length mismatch at `{path}`: actual={}, expected={}",
                    act_items.len(),
                    exp_items.len()
                ));
            }
            for (idx, (a, e)) in act_items.iter().zip(exp_items.iter()).enumerate() {
                let child = if path.is_empty() {
                    idx.to_string()
                } else {
                    format!("{path}.{idx}")
                };
                assert_match(a, e, &child)?;
            }
            Ok(())
        }
        (Value::Object(act_map), Value::Object(exp_map)) => {
            for (k, exp_v) in exp_map {
                let child = if path.is_empty() {
                    k.clone()
                } else {
                    format!("{path}.{k}")
                };
                let act_v = act_map
                    .get(k)
                    .ok_or_else(|| format!("missing expected key `{child}`"))?;
                assert_match(act_v, exp_v, &child)?;
            }
            Ok(())
        }
        _ => Err(format!(
            "value mismatch at `{path}`: actual={actual}, expected={expected}"
        )),
    }
}

/// Evaluates `is_true` semantics (field exists and is truthy: non-null, non-false, non-zero, non-empty).
pub fn assert_is_true(root: &Value, path: &str) -> Result<(), String> {
    let val = json_get_path(root, path)
        .ok_or_else(|| format!("is_true failed: path `{path}` not found in response"))?;
    let truthy = match val {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().is_some_and(|f| f != 0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    };
    if truthy {
        Ok(())
    } else {
        Err(format!(
            "is_true failed at `{path}`: value {val} is not truthy"
        ))
    }
}

/// Evaluates `is_false` semantics (field missing or falsy).
pub fn assert_is_false(root: &Value, path: &str) -> Result<(), String> {
    let Some(val) = json_get_path(root, path) else {
        return Ok(());
    };
    let falsy = match val {
        Value::Null => true,
        Value::Bool(b) => !*b,
        Value::Number(n) => n.as_f64().is_some_and(|f| f == 0.0),
        Value::String(s) => s.is_empty(),
        Value::Array(a) => a.is_empty(),
        Value::Object(o) => o.is_empty(),
    };
    if falsy {
        Ok(())
    } else {
        Err(format!(
            "is_false failed at `{path}`: value {val} is not falsy"
        ))
    }
}

/// Evaluates a numeric comparison (`gt`, `gte`, `lt`, `lte`).
pub fn assert_cmp(root: &Value, path: &str, expected: &Value, op: &str) -> Result<(), String> {
    let actual = json_get_path(root, path)
        .ok_or_else(|| format!("{op} failed: path `{path}` not found in response"))?;
    let a = actual
        .as_f64()
        .ok_or_else(|| format!("{op} failed at `{path}`: actual `{actual}` is not numeric"))?;
    let e = expected
        .as_f64()
        .ok_or_else(|| format!("{op} failed at `{path}`: expected `{expected}` is not numeric"))?;

    let ok = match op {
        "gt" => a > e,
        "gte" => a >= e,
        "lt" => a < e,
        "lte" => a <= e,
        _ => return Err(format!("unsupported comparison operator `{op}`")),
    };
    if ok {
        Ok(())
    } else {
        Err(format!("{op} failed at `{path}`: actual {a} not {op} {e}"))
    }
}

/// Evaluates `length` assertion on arrays, objects, or strings.
pub fn assert_length(root: &Value, path: &str, expected: usize) -> Result<(), String> {
    let actual = json_get_path(root, path)
        .ok_or_else(|| format!("length failed: path `{path}` not found in response"))?;
    let len = match actual {
        Value::Array(a) => a.len(),
        Value::Object(o) => o.len(),
        Value::String(s) => s.chars().count(),
        other => {
            return Err(format!(
                "length failed at `{path}`: value `{other}` has no length"
            ));
        }
    };
    if len == expected {
        Ok(())
    } else {
        Err(format!(
            "length failed at `{path}`: actual={len}, expected={expected}"
        ))
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn traverses_dot_paths_and_array_indices() {
        let doc = json!({
            "version": { "lucene_version": "10.6.0" },
            "hits": { "hits": [{ "_id": "abc", "_source": { "title": "rust" } }] }
        });
        assert_eq!(
            json_get_path(&doc, "version.lucene_version"),
            Some(&json!("10.6.0"))
        );
        assert_eq!(json_get_path(&doc, "hits.hits.0._id"), Some(&json!("abc")));
        assert_eq!(
            json_get_path(&doc, "hits.hits.0._source.title"),
            Some(&json!("rust"))
        );
        assert_eq!(json_get_path(&doc, ""), Some(&doc));
        assert_eq!(json_get_path(&doc, "hits.hits.9._id"), None);
    }

    #[test]
    fn substitutes_dollar_and_braced_vars() {
        let mut stash = BTreeMap::new();
        stash.insert("idx".to_owned(), json!("books"));
        stash.insert("doc_id".to_owned(), json!("42"));
        stash.insert("count".to_owned(), json!(7));

        assert_eq!(
            substitute_vars("/$idx/_doc/${doc_id}", &stash),
            "/books/_doc/42"
        );
        assert_eq!(substitute_json(&json!("$count"), &stash), json!(7));
        assert_eq!(substitute_json(&json!("${count}"), &stash), json!(7));
        assert_eq!(
            substitute_json(&json!({ "id": "$doc_id", "n": "$count" }), &stash),
            json!({ "id": "42", "n": 7 })
        );
    }

    #[test]
    fn matches_subsets_regex_and_numeric_assertions() {
        let doc = json!({
            "acknowledged": true,
            "timed_out": false,
            "version": { "lucene_version": "10.6.0" },
            "hits": { "total": { "value": 3 }, "hits": [{ "_id": "1" }, { "_id": "2" }, { "_id": "3" }] }
        });
        assert!(assert_match(&doc, &json!({ "acknowledged": true }), "").is_ok());
        assert!(
            assert_match(
                json_get_path(&doc, "version.lucene_version").unwrap(),
                &json!("/^10\\.6\\./"),
                "version.lucene_version"
            )
            .is_ok()
        );
        assert!(assert_is_true(&doc, "acknowledged").is_ok());
        assert!(assert_is_false(&doc, "timed_out").is_ok());
        assert!(assert_is_false(&doc, "nonexistent").is_ok());
        assert!(assert_cmp(&doc, "hits.total.value", &json!(2), "gt").is_ok());
        assert!(assert_cmp(&doc, "hits.total.value", &json!(3), "gte").is_ok());
        assert!(assert_cmp(&doc, "hits.total.value", &json!(4), "lt").is_ok());
        assert!(assert_cmp(&doc, "hits.total.value", &json!(3), "lte").is_ok());
        assert!(assert_length(&doc, "hits.hits", 3).is_ok());
        assert!(assert_length(&doc, "hits.hits", 2).is_err());
    }
}
