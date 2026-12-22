//! A small scanner over JSON text. It finds string values by their key path and can replace
//! them, without building a document tree.

use std::ops::Range;

/// Deepest nesting level whose strings are shown to the callback.
const MAX_PATH: usize = 4;

/// One string value found by [`scan_strings`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Found<'a> {
    /// Object keys leading to the value; an array level shows as `"[]"`.
    pub path: Vec<&'a str>,
    /// The raw text of the value between its quotes.
    pub value: &'a str,
    /// Byte range of that text in the input.
    pub range: Range<usize>,
}

#[derive(Clone, Copy)]
enum Frame {
    Object {
        key: Option<(usize, usize)>,
        want_key: bool,
    },
    Array,
}

/// Calls `visit` for every string value up to [`MAX_PATH`] levels deep. A string that holds an
/// escape sequence is passed on raw. Malformed text ends the scan; what was seen stays valid.
pub fn scan_strings<'a>(text: &'a str, mut visit: impl FnMut(Found<'a>)) {
    let bytes = text.as_bytes();
    let mut stack: Vec<Frame> = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() {
        match bytes[i] {
            b'{' => {
                stack.push(Frame::Object {
                    key: None,
                    want_key: true,
                });
                i += 1;
            }
            b'[' => {
                stack.push(Frame::Array);
                i += 1;
            }
            b'}' | b']' => {
                stack.pop();
                i += 1;
            }
            b':' => {
                if let Some(Frame::Object { want_key, .. }) = stack.last_mut() {
                    *want_key = false;
                }
                i += 1;
            }
            b',' => {
                if let Some(Frame::Object { want_key, key }) = stack.last_mut() {
                    *want_key = true;
                    *key = None;
                }
                i += 1;
            }
            b'"' => {
                let start = i + 1;
                let mut j = start;
                while j < bytes.len() && bytes[j] != b'"' {
                    j += if bytes[j] == b'\\' { 2 } else { 1 };
                }
                if j >= bytes.len() {
                    return;
                }
                let is_key = matches!(stack.last(), Some(Frame::Object { want_key: true, .. }));
                if is_key {
                    if let Some(Frame::Object { key, .. }) = stack.last_mut() {
                        *key = Some((start, j));
                    }
                } else if stack.len() <= MAX_PATH
                    && let Some(value) = text.get(start..j)
                {
                    let mut path = Vec::with_capacity(stack.len());
                    let mut ok = true;
                    for frame in &stack {
                        match frame {
                            Frame::Array => path.push("[]"),
                            Frame::Object {
                                key: Some((a, b)), ..
                            } => match text.get(*a..*b) {
                                Some(k) => path.push(k),
                                None => ok = false,
                            },
                            Frame::Object { key: None, .. } => ok = false,
                        }
                    }
                    if ok {
                        visit(Found {
                            path,
                            value,
                            range: start..j,
                        });
                    }
                }
                i = j + 1;
            }
            _ => i += 1,
        }
    }
}

/// Replaces string values: `replace` returns the new text for a value, or `None` to keep it.
/// Returns `None` when nothing changed.
#[must_use]
pub fn replace_strings(
    text: &str,
    mut replace: impl FnMut(&Found<'_>) -> Option<String>,
) -> Option<String> {
    let mut edits: Vec<(Range<usize>, String)> = Vec::new();
    scan_strings(text, |found| {
        if let Some(new) = replace(&found) {
            edits.push((found.range.clone(), new));
        }
    });
    if edits.is_empty() {
        return None;
    }
    let mut out = String::with_capacity(text.len() + 32 * edits.len());
    let mut at = 0usize;
    for (range, new) in edits {
        out.push_str(text.get(at..range.start)?);
        out.push_str(&new);
        at = range.end;
    }
    out.push_str(text.get(at..)?);
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_values_by_path_and_ignores_keys() {
        let text = r#"{"_scroll_id":"abc","hits":{"hits":[{"_id":"x"}]},"pit":{"id":"p1"},"ids":["a","b"]}"#;
        let mut seen: Vec<(String, String)> = Vec::new();
        scan_strings(text, |f| seen.push((f.path.join("."), f.value.to_owned())));
        assert!(seen.contains(&("_scroll_id".to_owned(), "abc".to_owned())));
        assert!(seen.contains(&("pit.id".to_owned(), "p1".to_owned())));
        assert!(seen.contains(&("ids.[]".to_owned(), "a".to_owned())));
        assert!(seen.contains(&("ids.[]".to_owned(), "b".to_owned())));
        assert!(!seen.iter().any(|(_, v)| v == "_scroll_id"));
    }

    #[test]
    fn replaces_only_what_the_callback_wants() {
        let text = r#"{"_scroll_id":"abc","note":"abc"}"#;
        let out = replace_strings(text, |f| {
            (f.path == ["_scroll_id"]).then(|| format!("n1~{}", f.value))
        });
        assert_eq!(
            out.as_deref(),
            Some(r#"{"_scroll_id":"n1~abc","note":"abc"}"#)
        );
        assert_eq!(replace_strings(text, |_| None), None);
    }

    #[test]
    fn escaped_quotes_do_not_end_a_string() {
        let text = r#"{"a":"x\"y","b":"z"}"#;
        let mut seen = Vec::new();
        scan_strings(text, |f| seen.push(f.value.to_owned()));
        assert_eq!(seen, vec![r#"x\"y"#.to_owned(), "z".to_owned()]);
    }

    #[test]
    fn truncated_text_ends_quietly() {
        let mut count = 0;
        scan_strings(r#"{"a":"ok","b":"cut"#, |_| count += 1);
        assert_eq!(count, 1);
    }
}
