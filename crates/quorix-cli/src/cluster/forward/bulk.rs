//! Splitting a bulk request by the node of each action and merging the answers in order.

use std::collections::BTreeMap;
use std::ops::Range;

use super::json_scan::{replace_strings, scan_strings};
use super::repeat::update_repeats;

/// One action of a bulk body with its source line.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Action {
    /// Bytes of the action and source lines, line breaks included.
    pub range: Range<usize>,
    /// Name of the operation: `index`, `create`, `update` or `delete`.
    pub op: &'static str,
    /// Target index from the action line or the path.
    pub index: Option<String>,
    /// Bytes of the action line, line break included.
    pub line: Range<usize>,
    /// What the action line says of the document id.
    pub id: ActionId,
    /// `true` when running the action twice does the same as running it once.
    pub repeats: bool,
    /// Per-item `require_alias` flag when present on the action line.
    pub require_alias: Option<bool>,
}

/// What an action line says of the document id.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActionId {
    /// It names one.
    Given,
    /// It names none, and nothing speaks against choosing one here.
    Free,
    /// The primary has to decide.
    Primary,
}

fn action_id(line: &str) -> ActionId {
    if line.contains("\\u") {
        return ActionId::Primary;
    }
    if let Some((_, rest)) = line.split_once("\"_id\"") {
        let value = rest.trim_start().strip_prefix(':').map(str::trim_start);
        return match value {
            Some(value) if !value.starts_with("null") => ActionId::Given,
            _ => ActionId::Primary,
        };
    }
    let conditions = [
        "\"version\"",
        "\"version_type\"",
        "\"if_seq_no\"",
        "\"if_primary_term\"",
        "\"pipeline\"",
    ];
    if conditions.iter().any(|key| line.contains(key)) {
        ActionId::Primary
    } else {
        ActionId::Free
    }
}

/// The action line with `"key":"value"` as the first member of its object.
fn with_member(line: &str, key: &str, value: &str) -> Option<String> {
    let colon = line.find(':')?;
    let open = colon + 1 + line.get(colon + 1..)?.find(|c: char| !c.is_whitespace())?;
    let rest = line.get(open..)?.strip_prefix('{')?;
    let comma = if rest.trim_start().starts_with('}') {
        ""
    } else {
        ","
    };
    Some(format!(
        "{}{{\"{key}\":{}{comma}{rest}",
        line.get(..open)?,
        json_string(value)
    ))
}

/// The action line for the document `id`.
#[must_use]
pub fn line_with_id(line: &str, id: &str) -> Option<String> {
    with_member(line, "_id", id)
}

/// The action line of a `create` as an `index`, which may meet the document. `index` replaces
/// the name of the target.
#[must_use]
pub fn line_as_index(line: &str, index: Option<&str>) -> Option<String> {
    let mut named = false;
    let renamed = replace_strings(line, |found| match (found.path.as_slice(), index) {
        ([_, "_index"], Some(index)) => {
            named = true;
            Some(index.to_owned())
        }
        ([_, "op_type"], _) => Some("index".to_owned()),
        _ => None,
    });
    let line = renamed.as_deref().unwrap_or(line);
    let line = match index {
        Some(index) if !named => with_member(line, "_index", index)?,
        _ => line.to_owned(),
    };
    Some(line.replacen("\"create\"", "\"index\"", 1))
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

fn action_bool(line: &str, key: &str) -> Option<bool> {
    let needle = format!("\"{key}\"");
    let (_, rest) = line.split_once(&needle)?;
    let value = rest.trim_start().strip_prefix(':')?.trim_start();
    if let Some(after) = value.strip_prefix("true") {
        let end = after.as_bytes().first().copied();
        if end.is_none_or(|b| matches!(b, b',' | b'}' | b' ' | b'\t' | b'\r' | b'\n')) {
            return Some(true);
        }
    }
    if let Some(after) = value.strip_prefix("false") {
        let end = after.as_bytes().first().copied();
        if end.is_none_or(|b| matches!(b, b',' | b'}' | b' ' | b'\t' | b'\r' | b'\n')) {
            return Some(false);
        }
    }
    if let Some(after) = value.strip_prefix("\"true\"") {
        let end = after.as_bytes().first().copied();
        if end.is_none_or(|b| matches!(b, b',' | b'}' | b' ' | b'\t' | b'\r' | b'\n')) {
            return Some(true);
        }
    }
    if let Some(after) = value.strip_prefix("\"false\"") {
        let end = after.as_bytes().first().copied();
        if end.is_none_or(|b| matches!(b, b',' | b'}' | b' ' | b'\t' | b'\r' | b'\n')) {
            return Some(false);
        }
    }
    None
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
        let line_end = pos;
        let mut repeats = true;
        if op != "delete" {
            // The source line; a missing one is a malformed body.
            let source = lines.next()?;
            pos += source.len();
            repeats = op != "update" || update_repeats(source.as_bytes());
        }
        actions.push(Action {
            line: start..line_end,
            id: action_id(line),
            repeats,
            require_alias: action_bool(line, "require_alias"),
            range: start..pos,
            op,
            index: index.or_else(|| path_index.map(str::to_owned)),
        });
    }
    Some(actions)
}

/// Body made of the actions at `positions`, in that order. Every action ends with a line break.
/// `lines` holds, by position, the action lines that differ from those of `body`.
#[must_use]
pub fn assemble(
    body: &str,
    actions: &[Action],
    positions: impl IntoIterator<Item = usize>,
    lines: &BTreeMap<usize, String>,
) -> String {
    let mut out = String::new();
    for p in positions {
        let Some(action) = actions.get(p) else {
            continue;
        };
        let start = match lines.get(&p) {
            Some(line) => {
                out.push_str(line);
                action.line.end
            }
            None => action.range.start,
        };
        if let Some(text) = body.get(start..action.range.end) {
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
    item_status(item).is_some_and(|status| status >= 300)
}

/// `if_seq_no` precondition of a bulk action line, when present.
#[must_use]
pub fn if_seq_no_of(line: &str) -> Option<i64> {
    let rest = line.split_once("\"if_seq_no\"")?.1;
    let rest = rest.trim_start().strip_prefix(':')?.trim_start();
    let digits: String = rest
        .chars()
        .enumerate()
        .take_while(|&(i, c)| c.is_ascii_digit() || (i == 0 && c == '-'))
        .map(|(_, c)| c)
        .collect();
    digits.parse::<i64>().ok()
}

/// Returns `true` when a 409/404 reply to a retried `if_seq_no` write may have been caused by
/// the unclear first attempt succeeding (`current == sent_seq_no + 1`, or current seq_no absent).
#[must_use]
pub fn conflict_may_be_own_write(sent_seq_no: i64, item: &str) -> bool {
    const MARK: &str = "current document has seqNo [";
    let Some((_, rest)) = item.split_once(MARK) else {
        return true;
    };
    let Some((raw, _)) = rest.split_once(']') else {
        return true;
    };
    let Ok(current) = raw.trim().parse::<i64>() else {
        return true;
    };
    current == sent_seq_no.saturating_add(1)
}

/// Status of one item of a bulk answer.
#[must_use]
pub fn item_status(item: &str) -> Option<u16> {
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
            assemble(BODY, &actions, [0, 2], &BTreeMap::new()),
            "{\"index\":{\"_index\":\"a\",\"_id\":\"1\"}}\n{\"x\":1}\n{\"create\":{\"_id\":\"3\"}}\n{\"y\":2}\n"
        );
    }

    #[test]
    fn an_action_without_an_id_gets_one_in_its_line() {
        let body = "{\"index\":{}}\n{\"x\":1}\n{ \"create\" : { \"_index\":\"s\",\"routing\":\"r\"}}\n{}\n";
        let actions = parse_actions(body, Some("a")).expect("parsed");
        let mut lines = BTreeMap::new();
        for (p, action) in actions.iter().enumerate() {
            assert_eq!(action.id, ActionId::Free);
            let line = line_with_id(&body[action.line.clone()], &format!("id{p}"));
            lines.insert(p, line.expect("line"));
        }
        assert_eq!(
            assemble(body, &actions, [0, 1], &lines),
            "{\"index\":{\"_id\":\"id0\"}}\n{\"x\":1}\n{ \"create\" : {\"_id\":\"id1\", \"_index\":\"s\",\"routing\":\"r\"}}\n{}\n"
        );
        assert_eq!(
            line_as_index(&lines[&1], Some(".ds-s-1")).as_deref(),
            Some("{ \"index\" : {\"_id\":\"id1\", \"_index\":\".ds-s-1\",\"routing\":\"r\"}}\n")
        );
        assert_eq!(
            line_as_index("{\"create\":{\"_id\":\"1\"}}\n", Some("i")).as_deref(),
            Some("{\"index\":{\"_index\":\"i\",\"_id\":\"1\"}}\n")
        );
    }

    #[test]
    fn an_action_knows_whether_it_may_run_twice() {
        let id_of = |line: &str| action_id(line);
        assert_eq!(id_of("{\"index\":{\"_id\":7}}"), ActionId::Given);
        assert_eq!(id_of("{\"index\":{\"_id\":null}}"), ActionId::Primary);
        assert_eq!(id_of("{\"index\":{\"pipeline\":\"p\"}}"), ActionId::Primary);
        let body = "{\"update\":{\"_id\":\"1\"}}\n{\"script\":\"ctx._source.n++\"}\n{\"update\":{\"_id\":\"1\"}}\n{\"doc\":{}}\n";
        let actions = parse_actions(body, Some("a")).expect("parsed");
        assert!(!actions[0].repeats);
        assert!(actions[1].repeats);
    }

    #[test]
    fn a_missing_source_line_is_not_a_bulk_body() {
        assert_eq!(parse_actions("{\"index\":{}}\n", None), None);
        assert_eq!(parse_actions("{\"nope\":{}}\n{}\n", None), None);
    }

    #[test]
    fn parse_actions_reads_require_alias() {
        let body = concat!(
            r#"{"index":{"_index":"a","require_alias":true}}"#,
            "\n{}\n",
            r#"{"index":{"_index":"b","require_alias":"false"}}"#,
            "\n{}\n",
            r#"{"index":{"_index":"c"}}"#,
            "\n{}\n",
        );
        let actions = parse_actions(body, None).expect("parsed");
        assert_eq!(actions[0].require_alias, Some(true));
        assert_eq!(actions[1].require_alias, Some(false));
        assert_eq!(actions[2].require_alias, None);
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

    #[test]
    fn unclear_if_seq_no_conflict_checks_current_seq_no() {
        assert_eq!(
            if_seq_no_of(r#"{"index":{"_index":"a","_id":"1","if_seq_no":7,"if_primary_term":2}}"#),
            Some(7)
        );
        assert_eq!(if_seq_no_of(r#"{"index":{"_index":"a","_id":"1"}}"#), None);
        assert!(conflict_may_be_own_write(
            7,
            r#"{"index":{"status":409,"error":{"reason":"[1]: version conflict, required seqNo [7], primary term [2]. current document has seqNo [8] and primary term [2]"}}}"#
        ));
        assert!(!conflict_may_be_own_write(
            7,
            r#"{"index":{"status":409,"error":{"reason":"[1]: version conflict, required seqNo [7], primary term [2]. current document has seqNo [9] and primary term [2]"}}}"#
        ));
        assert!(conflict_may_be_own_write(
            7,
            r#"{"delete":{"status":404,"error":{"reason":"not found"}}}"#
        ));
    }
}
