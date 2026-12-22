//! Splitting a bulk request by the node of each action and merging the answers in order.

use std::ops::Range;

use super::json_scan::scan_strings;

/// One action of a bulk body with its source line.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Action {
    /// Bytes of the action and source lines, line breaks included.
    pub range: Range<usize>,
    /// Name of the operation: `index`, `create`, `update` or `delete`.
    pub op: &'static str,
    /// Target index from the action line or the path.
    pub index: Option<String>,
}

const OPS: [&str; 4] = ["index", "create", "update", "delete"];

fn first_key(line: &str) -> Option<&str> {
    let rest = line
        .trim_start()
        .strip_prefix('{')?
        .trim_start()
        .strip_prefix('"')?;
    let end = rest.find('"')?;
    rest.get(..end)
}

/// Splits `body` into actions. `None` when the body is not a well-formed bulk body; the engine
/// then reports the problem.
#[must_use]
pub fn parse_actions(body: &str, path_index: Option<&str>) -> Option<Vec<Action>> {
    let mut actions = Vec::new();
    let mut pos = 0usize;
    let mut lines = body.split_inclusive('\n').peekable();
    while let Some(line) = lines.next() {
        let start = pos;
        pos += line.len();
        if line.trim().is_empty() {
            continue;
        }
        let key = first_key(line)?;
        let op = OPS.iter().copied().find(|op| *op == key)?;
        let mut index: Option<String> = None;
        scan_strings(line, |found| {
            if index.is_none() && found.path.as_slice() == [op, "_index"] {
                index = Some(found.value.to_owned());
            }
        });
        if op != "delete" {
            // The source line; a missing one is a malformed body.
            let source = lines.next()?;
            pos += source.len();
        }
        actions.push(Action {
            range: start..pos,
            op,
            index: index.or_else(|| path_index.map(str::to_owned)),
        });
    }
    Some(actions)
}

/// Body made of the actions at `positions`, in that order. Every action ends with a line break.
#[must_use]
pub fn assemble(body: &str, actions: &[Action], positions: &[usize]) -> String {
    let mut out = String::new();
    for &p in positions {
        if let Some(text) = actions.get(p).and_then(|a| body.get(a.range.clone())) {
            out.push_str(text);
            if !text.ends_with('\n') {
                out.push('\n');
            }
        }
    }
    out
}

/// What a bulk answer holds.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct BulkAnswer<'a> {
    /// `took` in milliseconds.
    pub took: u64,
    /// Raw JSON of each item.
    pub items: Vec<&'a str>,
}

/// Reads `took` and the items of a bulk answer; `None` when the text is not one.
#[must_use]
pub fn parse_answer(text: &str) -> Option<BulkAnswer<'_>> {
    let key = text.find("\"items\"")?;
    let after = text.get(key + "\"items\"".len()..)?;
    let open = after.find('[')?;
    if !after.get(..open)?.trim().starts_with(':') {
        return None;
    }
    let array = after.get(open + 1..)?;
    let mut items = Vec::new();
    let (mut depth, mut start, mut in_string, mut escaped) = (0usize, 0usize, false, false);
    let mut closed = false;
    for (i, b) in array.bytes().enumerate() {
        if in_string {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_string = false;
            }
            continue;
        }
        match b {
            b'"' => in_string = true,
            b'{' | b'[' => depth += 1,
            b'}' => depth = depth.checked_sub(1)?,
            b']' if depth == 0 => {
                let last = array.get(start..i)?.trim();
                if !last.is_empty() {
                    items.push(last);
                }
                closed = true;
                break;
            }
            b']' => depth -= 1,
            b',' if depth == 0 => {
                items.push(array.get(start..i)?.trim());
                start = i + 1;
            }
            _ => {}
        }
    }
    if !closed {
        return None;
    }
    let head = text.get(..key)?;
    let took = head
        .find("\"took\"")
        .and_then(|at| head.get(at + 6..))
        .and_then(|rest| rest.trim_start().strip_prefix(':'))
        .map(|rest| {
            rest.trim_start()
                .chars()
                .take_while(char::is_ascii_digit)
                .collect::<String>()
        })
        .and_then(|digits| digits.parse().ok())
        .unwrap_or(0);
    Some(BulkAnswer { took, items })
}

/// An item for an action whose request failed as a whole.
#[must_use]
pub fn failed_item(action: &Action, status: u16, error_type: &str, reason: &str) -> String {
    let index = action.index.as_deref().unwrap_or("");
    format!(
        "{{\"{}\":{{\"_index\":{},\"status\":{status},\"error\":{{\"type\":{},\"reason\":{}}}}}}}",
        action.op,
        json_string(index),
        json_string(error_type),
        json_string(reason),
    )
}

fn json_string(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    out.push('"');
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if u32::from(c) < 0x20 => out.push_str(&format!("\\u{:04x}", u32::from(c))),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Builds the answer of the whole request from its items in the order of the actions.
#[must_use]
pub fn merge(took: u64, items: &[String]) -> String {
    let errors = items.iter().any(|item| item_failed(item));
    let mut out = String::with_capacity(32 + items.iter().map(|i| i.len() + 1).sum::<usize>());
    out.push_str(&format!(
        "{{\"took\":{took},\"errors\":{errors},\"items\":["
    ));
    for (i, item) in items.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(item);
    }
    out.push_str("]}");
    out
}

fn item_failed(item: &str) -> bool {
    // The status of an item is the number after its own `"status":`.
    item.find("\"status\"")
        .and_then(|at| item.get(at + 8..))
        .and_then(|rest| rest.trim_start().strip_prefix(':'))
        .map(|rest| {
            rest.trim_start()
                .chars()
                .take_while(char::is_ascii_digit)
                .collect::<String>()
        })
        .and_then(|digits| digits.parse::<u16>().ok())
        .is_some_and(|status| status >= 300)
}

#[cfg(test)]
mod tests {
    use super::*;

    const BODY: &str = "{\"index\":{\"_index\":\"a\",\"_id\":\"1\"}}\n{\"x\":1}\n{\"delete\":{\"_index\":\"b\",\"_id\":\"2\"}}\n{\"create\":{\"_id\":\"3\"}}\n{\"y\":2}\n";

    #[test]
    fn actions_know_their_index_and_lines() {
        let actions = parse_actions(BODY, Some("path")).expect("parsed");
        assert_eq!(actions.len(), 3);
        assert_eq!(actions[0].index.as_deref(), Some("a"));
        assert_eq!(actions[1].op, "delete");
        assert_eq!(actions[1].index.as_deref(), Some("b"));
        assert_eq!(actions[2].index.as_deref(), Some("path"));
        assert_eq!(
            assemble(BODY, &actions, &[0, 2]),
            "{\"index\":{\"_index\":\"a\",\"_id\":\"1\"}}\n{\"x\":1}\n{\"create\":{\"_id\":\"3\"}}\n{\"y\":2}\n"
        );
    }

    #[test]
    fn a_missing_source_line_is_not_a_bulk_body() {
        assert_eq!(parse_actions("{\"index\":{}}\n", None), None);
        assert_eq!(parse_actions("{\"nope\":{}}\n{}\n", None), None);
    }

    #[test]
    fn answers_split_into_items_and_merge_in_order() {
        let first = r#"{"took":5,"errors":false,"items":[{"index":{"_index":"a","status":201}},{"create":{"_index":"a","status":201}}]}"#;
        let second = r#"{"took":9,"errors":true,"items":[{"delete":{"_index":"b","status":404,"error":{"reason":"a, \"b\", ]"}}}]}"#;
        let one = parse_answer(first).expect("first");
        let two = parse_answer(second).expect("second");
        assert_eq!((one.took, one.items.len()), (5, 2));
        assert_eq!((two.took, two.items.len()), (9, 1));
        let items = vec![
            one.items[0].to_owned(),
            two.items[0].to_owned(),
            one.items[1].to_owned(),
        ];
        let merged = merge(9, &items);
        assert!(merged.starts_with("{\"took\":9,\"errors\":true,\"items\":[{\"index\""));
        let again = parse_answer(&merged).expect("merged");
        assert_eq!(again.items.len(), 3);
        assert!(again.items[1].starts_with("{\"delete\""));
    }

    #[test]
    fn a_failed_request_becomes_one_failed_item_per_action() {
        let actions = parse_actions(BODY, None).expect("parsed");
        let item = failed_item(
            &actions[0],
            503,
            "node_not_connected_exception",
            "gone \"x\"",
        );
        assert!(item.contains("\"status\":503"));
        assert!(item_failed(&item));
        assert!(merge(0, &[item]).contains("\"errors\":true"));
    }
}
