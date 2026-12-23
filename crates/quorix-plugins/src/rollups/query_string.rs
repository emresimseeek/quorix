//! `query_string` queries on rollup indices: the fields the query reads, and the query with those
//! fields renamed to the layout of the rollup documents.

#![deny(unsafe_code)]

use serde_json::{Map, Value};

use super::rollup::{RollupDimension, RollupJob};

/// Characters that end a token of the query text outside quotes and ranges.
fn ends_token(ch: char) -> bool {
    ch.is_whitespace() || ch == '(' || ch == ')'
}

/// The parts of `text` that name a field: the text before an unescaped `:` at the start of a
/// token, or the value of `_exists_:`. Each span is a byte range.
fn field_spans(text: &str) -> Vec<(usize, usize)> {
    let mut spans = Vec::new();
    let mut quoted = false;
    let mut depth = 0u32;
    let mut escaped = false;
    // Start of the name of the token, and whether its name is settled.
    let mut name_start: Option<usize> = None;
    let mut settled = false;
    let mut exists_from: Option<usize> = None;
    let mut at_start = true;
    let finish = |spans: &mut Vec<(usize, usize)>, exists_from: &mut Option<usize>, end: usize| {
        if let Some(from) = exists_from.take()
            && from < end
        {
            spans.push((from, end));
        }
    };
    for (index, ch) in text.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        match ch {
            '\\' => {
                escaped = true;
                continue;
            }
            '"' if depth == 0 => {
                quoted = !quoted;
                continue;
            }
            _ => {}
        }
        if quoted {
            continue;
        }
        match ch {
            '[' | '{' => depth += 1,
            ']' | '}' => depth = depth.saturating_sub(1),
            _ => {}
        }
        if depth == 0 && ends_token(ch) {
            finish(&mut spans, &mut exists_from, index);
            name_start = None;
            settled = false;
            at_start = true;
            continue;
        }
        if settled || depth > 0 {
            continue;
        }
        if at_start && matches!(ch, '+' | '-' | '!') {
            continue;
        }
        if at_start {
            name_start = Some(index);
            at_start = false;
        }
        if ch == ':' {
            settled = true;
            if let Some(start) = name_start {
                if &text[start..index] == "_exists_" {
                    exists_from = Some(index + 1);
                } else if start < index {
                    spans.push((start, index));
                }
            }
        }
    }
    finish(&mut spans, &mut exists_from, text.len());
    spans
}

/// The names that `text` reads with a `name:` prefix.
fn names_in_text(text: &str) -> Vec<String> {
    field_spans(text)
        .into_iter()
        .map(|(from, to)| text[from..to].to_owned())
        .collect()
}

/// A field of the `fields` list without its boost.
fn bare(entry: &str) -> &str {
    entry.split_once('^').map_or(entry, |(name, _)| name)
}

fn glob(pattern: &str, name: &str) -> bool {
    let parts: Vec<&str> = pattern.split('*').collect();
    if parts.len() == 1 {
        return pattern == name;
    }
    let mut rest = name;
    for (position, part) in parts.iter().enumerate() {
        if position == 0 {
            let Some(next) = rest.strip_prefix(part) else {
                return false;
            };
            rest = next;
        } else if position == parts.len() - 1 {
            return rest.ends_with(part);
        } else {
            let Some(at) = rest.find(part) else {
                return false;
            };
            rest = &rest[at + part.len()..];
        }
    }
    true
}

/// The fields of the terms dimensions of the jobs that `pattern` names.
fn expand(pattern: &str, terms: &[String]) -> Vec<String> {
    if !pattern.contains('*') {
        return vec![pattern.to_owned()];
    }
    terms
        .iter()
        .filter(|name| glob(pattern, name))
        .cloned()
        .collect()
}

/// The fields a `query_string` query reads; empty when it names none (the query then has no
/// field to search in a rollup).
pub(super) fn used_fields(inner: &Value, terms: &[String]) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut add = |name: String| {
        if !out.contains(&name) {
            out.push(name);
        }
    };
    if let Some(fields) = inner.get("fields").and_then(Value::as_array) {
        for entry in fields.iter().filter_map(Value::as_str) {
            for name in expand(bare(entry), terms) {
                add(name);
            }
        }
    }
    if let Some(field) = inner.get("default_field").and_then(Value::as_str) {
        for name in expand(field, terms) {
            add(name);
        }
    }
    if let Some(text) = inner.get("query").and_then(Value::as_str) {
        for name in names_in_text(text) {
            for expanded in expand(&name, terms) {
                add(expanded);
            }
        }
    }
    out
}

fn terms_target(job: &RollupJob, field: &str) -> String {
    job.dimensions
        .iter()
        .find(|dimension| {
            matches!(dimension, RollupDimension::Terms { .. }) && dimension.source_field() == field
        })
        .map_or_else(|| format!("{field}.terms"), super::layout::dimension_field)
}

/// The query with its fields renamed to the layout of the rollup documents of `job`.
pub(super) fn rewrite(inner: &Value, job: &RollupJob, terms: &[String]) -> Value {
    let Some(map) = inner.as_object() else {
        return inner.clone();
    };
    let mut out: Map<String, Value> = map.clone();
    if let Some(fields) = map.get("fields").and_then(Value::as_array) {
        let mut renamed = Vec::new();
        for entry in fields.iter().filter_map(Value::as_str) {
            let boost = entry.split_once('^').map(|(_, boost)| boost);
            for name in expand(bare(entry), terms) {
                let target = terms_target(job, &name);
                renamed.push(Value::String(match boost {
                    Some(boost) => format!("{target}^{boost}"),
                    None => target,
                }));
            }
        }
        out.insert("fields".to_owned(), Value::Array(renamed));
    }
    if let Some(field) = map.get("default_field").and_then(Value::as_str) {
        let targets: Vec<String> = expand(field, terms)
            .iter()
            .map(|name| terms_target(job, name))
            .collect();
        if let [only] = targets.as_slice() {
            out.insert("default_field".to_owned(), Value::String(only.clone()));
        } else if !targets.is_empty() {
            out.remove("default_field");
            out.insert(
                "fields".to_owned(),
                Value::Array(targets.into_iter().map(Value::String).collect()),
            );
        }
    }
    if let Some(text) = map.get("query").and_then(Value::as_str) {
        let mut rewritten = String::with_capacity(text.len() + 16);
        let mut last = 0;
        for (from, to) in field_spans(text) {
            rewritten.push_str(&text[last..from]);
            let name = &text[from..to];
            let targets: Vec<String> = expand(name, terms)
                .iter()
                .map(|name| terms_target(job, name))
                .collect();
            rewritten.push_str(&targets.join(" "));
            last = to;
        }
        rewritten.push_str(&text[last..]);
        out.insert("query".to_owned(), Value::String(rewritten));
    }
    Value::Object(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_the_names_of_the_query_text() {
        let names = |text: &str| names_in_text(text);
        assert_eq!(names("k:a1 OR k2:z"), ["k", "k2"]);
        assert_eq!(names("NOT k:(a OR b)"), ["k"]);
        assert_eq!(names("-k:a +k2:[a TO b]"), ["k", "k2"]);
        assert_eq!(names("k:\"a b: c\" AND ts:2026-01-01T00:00"), ["k", "ts"]);
        assert_eq!(names("_exists_:k"), ["k"]);
        assert_eq!(names("plain words a\\:b"), Vec::<String>::new());
    }

    #[test]
    fn matches_wildcards_against_the_known_fields() {
        let known = ["k".to_owned(), "k2".to_owned(), "z".to_owned()];
        assert_eq!(expand("k*", &known), ["k", "k2"]);
        assert_eq!(expand("z", &known), ["z"]);
        assert!(expand("q*", &known).is_empty());
    }
}
