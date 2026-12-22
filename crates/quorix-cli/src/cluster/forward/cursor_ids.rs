//! Cursor ids that name the node holding the cursor.

use quorix_common::NodeId;

use super::json_scan::{replace_strings, scan_strings};

/// Separates the node id from the id the node made.
const SEPARATOR: char = '~';

/// Kinds of ids that point at state held by one node.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IdKind {
    /// Scroll contexts: `_scroll_id`.
    Scroll,
    /// Point in time: `pit_id` in answers, `pit.id` in requests.
    Pit,
    /// Asynchronous search: `id`.
    Async,
    /// SQL cursor: `cursor`.
    Sql,
}

impl IdKind {
    /// Key of the id in answers.
    #[must_use]
    pub const fn answer_key(self) -> &'static str {
        match self {
            Self::Scroll => "_scroll_id",
            Self::Pit => "pit_id",
            Self::Async => "id",
            Self::Sql => "cursor",
        }
    }
}

/// Puts `node` in front of `id`.
#[must_use]
pub fn prefix(node: &NodeId, id: &str) -> String {
    format!("{node}{SEPARATOR}{id}")
}

/// Splits a prefixed id into the node and the id the node made. `None` for an id without a
/// prefix, which belongs to the node that reads it.
#[must_use]
pub fn split(id: &str) -> Option<(&str, &str)> {
    let (node, rest) = id.split_once(SEPARATOR)?;
    (!node.is_empty() && !rest.is_empty()).then_some((node, rest))
}

/// Node id of a task id (`node:number`), if it has that form.
#[must_use]
pub fn task_node(task_id: &str) -> Option<&str> {
    let (node, number) = task_id.split_once(':')?;
    (!node.is_empty() && !number.is_empty() && number.bytes().all(|b| b.is_ascii_digit()))
        .then_some(node)
}

/// Adds the node prefix to the id of `kind` in an answer body.
#[must_use]
pub fn prefix_answer(body: &str, kind: IdKind, node: &NodeId) -> Option<String> {
    replace_strings(body, |found| {
        (found.path.as_slice() == [kind.answer_key()] && split(found.value).is_none())
            .then(|| prefix(node, found.value))
    })
}

/// Removes the node prefix from the ids of `kind` in a request body; returns the new body and
/// the nodes found.
#[must_use]
pub fn strip_request(body: &str, kind: IdKind) -> (Option<String>, Vec<String>) {
    let mut nodes: Vec<String> = Vec::new();
    let new = replace_strings(body, |found| {
        if !is_request_id(&found.path, kind) {
            return None;
        }
        let (node, rest) = split(found.value)?;
        nodes.push(node.to_owned());
        Some(rest.to_owned())
    });
    (new, nodes)
}

/// The ids of `kind` that a request body carries, with or without prefix.
#[must_use]
pub fn request_ids(body: &str, kind: IdKind) -> Vec<String> {
    let mut ids = Vec::new();
    scan_strings(body, |found| {
        if is_request_id(&found.path, kind) {
            ids.push(found.value.to_owned());
        }
    });
    ids
}

fn is_request_id(path: &[&str], kind: IdKind) -> bool {
    match kind {
        IdKind::Scroll => path == ["scroll_id"] || path == ["scroll_id", "[]"],
        IdKind::Pit => path == ["pit", "id"] || path == ["pit_id"] || path == ["pit_id", "[]"],
        IdKind::Async => path == ["id"],
        IdKind::Sql => path == ["cursor"],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn node(name: &str) -> NodeId {
        NodeId::new(name).expect("node id")
    }

    #[test]
    fn prefix_and_split_round_trip() {
        let id = prefix(&node("n-1_x"), "DXF1/ZXJ5+==");
        assert_eq!(split(&id), Some(("n-1_x", "DXF1/ZXJ5+==")));
        assert_eq!(split("plain"), None);
        assert_eq!(split("~x"), None);
    }

    #[test]
    fn task_ids_name_their_node() {
        assert_eq!(task_node("abc-1:42"), Some("abc-1"));
        assert_eq!(task_node("abc-1:x"), None);
        assert_eq!(task_node("42"), None);
    }

    #[test]
    fn answer_gets_a_prefix_once() {
        let body = r#"{"_scroll_id":"abc","hits":{"total":1}}"#;
        let first = prefix_answer(body, IdKind::Scroll, &node("n1")).expect("rewritten");
        assert!(first.contains(r#""_scroll_id":"n1~abc""#));
        assert_eq!(prefix_answer(&first, IdKind::Scroll, &node("n1")), None);
    }

    #[test]
    fn request_loses_its_prefix_and_names_the_nodes() {
        let body = r#"{"scroll_id":["n1~a","n2~b"],"scroll":"1m"}"#;
        let (new, nodes) = strip_request(body, IdKind::Scroll);
        assert_eq!(
            new.as_deref(),
            Some(r#"{"scroll_id":["a","b"],"scroll":"1m"}"#)
        );
        assert_eq!(nodes, vec!["n1".to_owned(), "n2".to_owned()]);
        assert_eq!(
            request_ids(body, IdKind::Scroll),
            vec!["n1~a".to_owned(), "n2~b".to_owned()]
        );
    }

    #[test]
    fn pit_id_in_search_body_is_found() {
        let body = r#"{"query":{"match_all":{}},"pit":{"id":"n3~zzz","keep_alive":"1m"}}"#;
        assert_eq!(request_ids(body, IdKind::Pit), vec!["n3~zzz".to_owned()]);
    }
}
