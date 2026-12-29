//! Splitting a bulk request by the node of each action and merging the answers in order.

use std::collections::BTreeMap;
use std::ops::Range;

use quorix_common::{NodeId, ShardKey};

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

/// Rewrites an `index` action line as `create` so retrying a generated-id bulk write after an
/// unclear outcome never overwrites an existing document.
#[must_use]
pub fn line_as_create(line: &str) -> Option<String> {
    let mut value: serde_json::Value = serde_json::from_str(line).ok()?;
    let obj = value.as_object_mut()?;
    let mut meta = obj.remove("index")?;
    if let Some(m) = meta.as_object_mut() {
        m.remove("op_type");
    }
    obj.insert("create".to_owned(), meta);
    let mut encoded = serde_json::to_string(&value).ok()?;
    encoded.push('\n');
    Some(encoded)
}

/// Like [`line_as_index`], and adds `if_seq_no` / `if_primary_term` so a conditional repeat of a
/// generated-id write never overwrites a concurrent update.
#[must_use]
pub fn line_as_index_conditional(
    line: &str,
    index: Option<&str>,
    seq_no: i64,
    primary_term: u64,
) -> Option<String> {
    let base = line_as_index(line, index)?;
    let mut value: serde_json::Value = serde_json::from_str(&base).ok()?;
    let obj = value.get_mut("index")?.as_object_mut()?;
    obj.insert("if_seq_no".to_owned(), serde_json::json!(seq_no));
    obj.insert(
        "if_primary_term".to_owned(),
        serde_json::json!(primary_term),
    );
    let mut encoded = serde_json::to_string(&value).ok()?;
    encoded.push('\n');
    Some(encoded)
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

/// Reads a string or numeric metadata field (such as `_id`, `routing`, or `pipeline`) from one
/// bulk action line. Called only when a bulk request touches a split index so unsplit hot paths
/// pay zero extra parsing or allocation.
#[must_use]
pub fn action_meta_value(line: &str, op: &str, key: &str) -> Option<String> {
    let mut found_str: Option<String> = None;
    scan_strings(line, |found| {
        if found.path.as_slice() == [op, key] {
            found_str = Some(found.value.to_owned());
        }
    });
    if found_str.is_some() {
        return found_str;
    }
    if !line.contains(key) {
        return None;
    }
    let value: serde_json::Value = serde_json::from_str(line).ok()?;
    match value.get(op)?.get(key)? {
        serde_json::Value::String(s) => Some(s.clone()),
        serde_json::Value::Number(n) => Some(n.to_string()),
        _ => None,
    }
}

/// Like [`action_meta_value`], reading from `"create"` when an `index` line was rewritten with
/// [`line_as_create`] for a retry after an unclear outcome.
#[must_use]
pub fn line_meta_value(line: &str, op: &str, key: &str) -> Option<String> {
    let eff_op = if op == "index" && first_key(line) == Some("create") {
        "create"
    } else {
        op
    };
    action_meta_value(line, eff_op, key)
}

/// Returns a rewritten action line (with trailing newline) updating `_index`, `_id`, and
/// `routing` as requested, and optionally removing `pipeline`.
#[must_use]
pub fn rewrite_action_line(
    line: &str,
    op: &str,
    index: Option<&str>,
    id: Option<&str>,
    routing: Option<&str>,
    strip_pipeline: bool,
) -> Option<String> {
    let mut value: serde_json::Value = serde_json::from_str(line).ok()?;
    let obj = value.get_mut(op)?.as_object_mut()?;
    if let Some(index) = index {
        obj.insert(
            "_index".to_owned(),
            serde_json::Value::String(index.to_owned()),
        );
    }
    if let Some(id) = id {
        obj.insert("_id".to_owned(), serde_json::Value::String(id.to_owned()));
    }
    match routing {
        Some(routing) => {
            obj.insert(
                "routing".to_owned(),
                serde_json::Value::String(routing.to_owned()),
            );
        }
        None if strip_pipeline => {
            obj.remove("routing");
        }
        None => {}
    }
    if strip_pipeline {
        obj.remove("pipeline");
    }
    let mut encoded = serde_json::to_string(&value).ok()?;
    encoded.push('\n');
    Some(encoded)
}

/// `true` when a split-index action line without an `_id` allows generating one before routing.
#[must_use]
pub fn split_line_takes_id(line: &str, pipeline_ran: bool) -> bool {
    let blocked = [
        "\"version\"",
        "\"version_type\"",
        "\"if_seq_no\"",
        "\"if_primary_term\"",
    ];
    if blocked.iter().any(|key| line.contains(key)) {
        return false;
    }
    pipeline_ran || !line.contains("\"pipeline\"")
}

/// Reads a boolean metadata field (such as `require_alias`) from one bulk action line without
/// parsing JSON when the key is absent.
#[must_use]
pub fn action_bool_value(line: &str, op: &str, key: &str) -> Option<bool> {
    if !line.contains(key) {
        return None;
    }
    let value: serde_json::Value = serde_json::from_str(line).ok()?;
    match value.get(op)?.get(key)? {
        serde_json::Value::Bool(b) => Some(*b),
        serde_json::Value::String(s) => match s.as_str() {
            "true" => Some(true),
            "false" => Some(false),
            _ => None,
        },
        _ => None,
    }
}

/// Validates split-bulk actions up front, matching `doc_checks::validate_bulk_items`, so a
/// missing `_index`, missing `_id` on `update`/`delete`, or overlong `_id` rejects the whole
/// request before any pipeline or shard write runs.
pub fn validate_split_bulk_items(text: &str, actions: &[Action]) -> Result<(), String> {
    const MAX_ID_BYTES: usize = 512;
    let mut errors: Vec<String> = Vec::new();
    for action in actions {
        if action.index.is_none() {
            errors.push("index is missing".to_owned());
        }
        let line = text.get(action.line.clone()).unwrap_or("");
        let id = action_meta_value(line, action.op, "_id");
        match id.as_deref() {
            None if matches!(action.op, "update" | "delete") => {
                errors.push("id is missing".to_owned());
            }
            Some(id) if id.len() > MAX_ID_BYTES => {
                errors.push(format!(
                    "id [{id}] is too long, must be no longer than {MAX_ID_BYTES} bytes but was: {}",
                    id.len()
                ));
            }
            _ => {}
        }
    }
    if errors.is_empty() {
        return Ok(());
    }
    let mut reason = String::from("Validation Failed: ");
    for (n, error) in errors.iter().enumerate() {
        reason.push_str(&format!("{}: {error};", n + 1));
    }
    Err(reason)
}

/// Zero-allocation fast scanner for the common `_bulk` version/seq_no fields on an action line.
/// Returns `None` when the line needs full `serde_json` parsing (e.g. escaped keys or unexpected
/// value shapes).
fn scan_version_meta_fast<'a>(
    line: &'a str,
    op: &str,
) -> Option<(bool, Option<&'a str>, bool, bool, bool)> {
    // Require exact `{"<op>":{...}}` without backslash escapes.
    if line.as_bytes().contains(&b'\\') {
        return None;
    }
    let after_op = line
        .strip_prefix('{')?
        .trim_start()
        .strip_prefix('"')?
        .strip_prefix(op)?;
    let rest = after_op
        .strip_prefix('"')?
        .trim_start()
        .strip_prefix(':')?
        .trim_start();
    let inner = rest.strip_prefix('{')?;
    let mut has_version = false;
    let mut version_type: Option<&'a str> = None;
    let mut has_seq = false;
    let mut has_term = false;
    let mut is_create = op == "create";
    let mut seen: u8 = 0;
    let mut s = inner;
    loop {
        s = s.trim_start();
        if let Some(rest) = s.strip_prefix('}') {
            let after_close = rest.trim_start();
            return after_close.starts_with('}').then_some((
                has_version,
                version_type,
                has_seq,
                has_term,
                is_create,
            ));
        }
        if let Some(t) = s.strip_prefix(',') {
            s = t.trim_start();
        }
        let s_after_q = s.strip_prefix('"')?;
        let key_end = s_after_q.find('"')?;
        let key = &s_after_q[..key_end];
        // Repeated keys fall back to serde_json so last-value semantics always match.
        let bit = match key {
            "version" => 1,
            "version_type" => 2,
            "if_seq_no" => 4,
            "if_primary_term" => 8,
            "op_type" => 16,
            _ => 0,
        };
        if bit != 0 {
            if seen & bit != 0 {
                return None;
            }
            seen |= bit;
        }
        let val_part = s_after_q[key_end + 1..]
            .trim_start()
            .strip_prefix(':')?
            .trim_start();
        if let Some(after_vq) = val_part.strip_prefix('"') {
            let v_end = after_vq.find('"')?;
            let val = &after_vq[..v_end];
            match key {
                "version_type" => version_type = Some(val),
                "op_type" if op == "index" && val == "create" => is_create = true,
                "version" => has_version = true,
                "if_seq_no" => has_seq = true,
                "if_primary_term" => has_term = true,
                _ => {}
            }
            s = &after_vq[v_end + 1..];
        } else if let Some(after_null) = val_part.strip_prefix("null") {
            s = after_null;
        } else if let Some(after_bool) = val_part
            .strip_prefix("true")
            .or_else(|| val_part.strip_prefix("false"))
        {
            s = after_bool;
        } else {
            let num_end = val_part
                .find(|c: char| {
                    !c.is_ascii_digit() && c != '-' && c != '+' && c != '.' && c != 'e' && c != 'E'
                })
                .unwrap_or(val_part.len());
            if num_end == 0 {
                return None;
            }
            match key {
                "version" => has_version = true,
                "if_seq_no" => has_seq = true,
                "if_primary_term" => has_term = true,
                "version_type" => return None,
                _ => {}
            }
            s = &val_part[num_end..];
        }
    }
}

/// Validates whole-request `_bulk` invariants up front on the coordinating node before any split,
/// auto-create, pipeline, or shard write runs, matching `core_handler`'s validation rules and
/// OpenSearch 3.10.1 error types/messages.
pub fn validate_split_bulk_request(
    text: &str,
    actions: &[Action],
) -> Result<(), quorix_common::QuorixError> {
    use quorix_common::QuorixError;
    if let Err(reason) = validate_split_bulk_items(text, actions) {
        return Err(QuorixError::ActionRequestValidation { reason });
    }
    let needs_meta = |line: &str| {
        line.contains("\"version\"")
            || line.contains("\"version_type\"")
            || line.contains("\"if_seq_no\"")
            || line.contains("\"if_primary_term\"")
            || line.contains("\"op_type\"")
    };
    let mut errors: Vec<String> = Vec::new();
    let mut first_unknown_vt: Option<String> = None;
    let mut push_check = |op: &str,
                          has_version: bool,
                          version_type: Option<&str>,
                          has_seq: bool,
                          has_term: bool,
                          is_create: bool|
     -> Result<(), QuorixError> {
        if op == "update" {
            if has_version || version_type.is_some() {
                return Err(QuorixError::IllegalArgument {
                    reason: "Update requests do not support versioning. Please use `if_seq_no` and `if_primary_term` instead".to_owned(),
                });
            }
            return Ok(());
        }
        match version_type {
            None | Some("internal") => {
                if is_create && has_version {
                    errors.push(
                        "create operations do not support explicit versions. use index instead"
                            .to_owned(),
                    );
                } else if !is_create && has_version {
                    errors.push(
                        "internal versioning can not be used for optimistic concurrency control. Please use `if_seq_no` and `if_primary_term` instead".to_owned(),
                    );
                }
            }
            Some("external" | "external_gt" | "external_gte") => {
                if is_create {
                    errors.push(
                        "create operations only support internal versioning. use index instead"
                            .to_owned(),
                    );
                } else if !has_version {
                    let label = if version_type == Some("external_gte") {
                        "EXTERNAL_GTE"
                    } else {
                        "EXTERNAL"
                    };
                    errors.push(format!(
                        "illegal version value [-3] for version type [{label}]"
                    ));
                }
            }
            Some(other) => {
                first_unknown_vt.get_or_insert_with(|| other.to_owned());
            }
        }
        if has_seq != has_term {
            errors.push("ifSeqNo is set, but primary term is [0]".to_owned());
        }
        Ok(())
    };
    for action in actions {
        let line = text.get(action.line.clone()).unwrap_or("");
        let has_escape = line.as_bytes().contains(&b'\\');
        if !has_escape && !needs_meta(line) {
            continue;
        }
        if !has_escape
            && let Some((has_version, version_type, has_seq, has_term, is_create)) =
                scan_version_meta_fast(line, action.op)
        {
            push_check(
                action.op,
                has_version,
                version_type,
                has_seq,
                has_term,
                is_create,
            )?;
            continue;
        }
        let Ok(value) = serde_json::from_str::<serde_json::Value>(line) else {
            continue;
        };
        let Some(meta) = value.get(action.op) else {
            continue;
        };
        let is_create = action.op == "create"
            || (action.op == "index"
                && meta
                    .get("op_type")
                    .and_then(serde_json::Value::as_str)
                    .is_some_and(|v| v == "create"));
        let has_version = meta.get("version").is_some_and(|v| !v.is_null());
        let version_type = meta.get("version_type").and_then(serde_json::Value::as_str);
        let has_seq = meta.get("if_seq_no").is_some_and(|v| !v.is_null());
        let has_term = meta.get("if_primary_term").is_some_and(|v| !v.is_null());
        push_check(
            action.op,
            has_version,
            version_type,
            has_seq,
            has_term,
            is_create,
        )?;
    }
    if let Some(other) = first_unknown_vt {
        return Err(QuorixError::IllegalArgument {
            reason: format!("No version type match [{other}]"),
        });
    }
    if errors.is_empty() {
        return Ok(());
    }
    let mut reason = String::from("Validation Failed: ");
    for (n, error) in errors.iter().enumerate() {
        reason.push_str(&format!("{}: {error};", n + 1));
    }
    Err(QuorixError::ActionRequestValidation { reason })
}

/// Builds a bulk body from `positions`, substituting rewritten action lines and rewritten
/// `_source` lines (from pre-routing ingest pipelines).
#[must_use]
pub fn assemble_with_sources(
    body: &str,
    actions: &[Action],
    positions: impl IntoIterator<Item = usize>,
    lines: &BTreeMap<usize, String>,
    sources: &BTreeMap<usize, Vec<u8>>,
) -> Vec<u8> {
    let positions: Vec<usize> = positions.into_iter().collect();
    let capacity: usize = positions
        .iter()
        .filter_map(|p| actions.get(*p).map(|a| (*p, a)))
        .map(|(p, action)| {
            let line_len = lines.get(&p).map_or_else(|| action.line.len(), String::len);
            let src_len = if action.op == "delete" {
                0
            } else {
                sources.get(&p).map_or_else(
                    || action.range.end.saturating_sub(action.line.end),
                    Vec::len,
                )
            };
            line_len + src_len + 2
        })
        .sum();
    let mut out = Vec::with_capacity(capacity);
    for p in positions {
        let Some(action) = actions.get(p) else {
            continue;
        };
        match lines.get(&p) {
            Some(line) => {
                out.extend_from_slice(line.as_bytes());
                if !line.ends_with('\n') {
                    out.push(b'\n');
                }
            }
            None => {
                if let Some(line) = body.get(action.line.clone()) {
                    out.extend_from_slice(line.as_bytes());
                    if !line.ends_with('\n') {
                        out.push(b'\n');
                    }
                }
            }
        }
        if action.op == "delete" {
            continue;
        }
        match sources.get(&p) {
            Some(source) => {
                out.extend_from_slice(source);
                if !source.ends_with(b"\n") {
                    out.push(b'\n');
                }
            }
            None => {
                if let Some(text) = body.get(action.line.end..action.range.end) {
                    out.extend_from_slice(text.as_bytes());
                    if !text.ends_with('\n') {
                        out.push(b'\n');
                    }
                }
            }
        }
    }
    out
}

/// Bulk answer item for a document dropped by an ingest pipeline before routing.
#[must_use]
pub fn dropped_item(action: &Action, index: &str, id: &str) -> String {
    format!(
        "{{\"{}\":{{\"_index\":{},\"_id\":{},\"_version\":0,\"result\":\"noop\",\"_shards\":{{\"total\":1,\"successful\":1,\"failed\":0}},\"_seq_no\":-1,\"_primary_term\":0,\"status\":200}}}}",
        action.op,
        json_string(index),
        json_string(id),
    )
}

/// Key of one ordered sharded bulk queue: shard unit and primary node.
pub type ShardedQueueKey = (Option<ShardKey>, NodeId);

/// One contiguous sub-batch inside a shard queue sharing the same `pipeline_ran` header flag.
pub type ShardedBatch = (bool, Vec<(usize, Option<ShardKey>)>);

/// Groups routed bulk actions by `(shard_key, primary_node)` in ascending request order and splits
/// each queue into maximal contiguous runs of equal `pipeline_ran` so actions on the same shard
/// unit never execute concurrently across pipeline boundaries.
#[must_use]
pub fn group_sharded_actions(
    routed: &[(usize, Option<ShardKey>, NodeId, bool)],
) -> Vec<(ShardedQueueKey, Vec<ShardedBatch>)> {
    let mut queues: BTreeMap<ShardedQueueKey, Vec<ShardedBatch>> = BTreeMap::new();
    for &(pos, key, ref node, pipeline_ran) in routed {
        let waves = queues.entry((key, node.clone())).or_default();
        match waves.last_mut() {
            Some((last_ran, items)) if *last_ran == pipeline_ran => {
                items.push((pos, key));
            }
            _ => {
                waves.push((pipeline_ran, vec![(pos, key)]));
            }
        }
    }
    queues.into_iter().collect()
}

/// Returns which positions in `sent` may safely be retried after an unclear transport error.
///
/// An action is not retried if a later action in the same batch targets the same `(shard_key, id)`
/// and cannot repeat, so retrying the earlier action would revert the later one. When a pipeline
/// ran on an action, only its post-pipeline `eff_id` counts.
#[must_use]
pub fn unclear_retry_mask(
    actions: &[Action],
    eff_id: &[Option<String>],
    pipeline_ran: &std::collections::BTreeSet<usize>,
    sent: &[(usize, Option<ShardKey>)],
) -> Vec<bool> {
    let mut retry = vec![false; sent.len()];
    let mut blocked: std::collections::BTreeSet<(Option<ShardKey>, &str)> =
        std::collections::BTreeSet::new();
    for (i, &(p, target_key)) in sent.iter().enumerate().rev() {
        let action = &actions[p];
        let id_opt = eff_id[p].as_deref();
        let has_id = if pipeline_ran.contains(&p) {
            id_opt.is_some()
        } else {
            id_opt.is_some() || action.id == ActionId::Given
        };
        let can_repeat = action.repeats && has_id;
        let doc_key = id_opt.map(|id| (target_key, id));
        if can_repeat && doc_key.is_none_or(|k| !blocked.contains(&k)) {
            retry[i] = true;
        } else if let Some(k) = doc_key {
            blocked.insert(k);
        }
    }
    retry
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

/// `true` when a bulk `delete` action specifies an external version and therefore auto-creates a
/// missing index in OpenSearch.
#[must_use]
pub fn action_is_external_delete(line: &str, op: &str) -> bool {
    op == "delete"
        && action_meta_value(line, op, "version").is_some()
        && matches!(
            action_meta_value(line, op, "version_type").as_deref(),
            Some("external" | "external_gt" | "external_gte")
        )
}

/// An item for an action that failed before execution, preserving a raw JSON `error` object.
#[must_use]
pub fn failed_item_raw(action: &Action, id: Option<&str>, status: u16, error_json: &str) -> String {
    let index = action.index.as_deref().unwrap_or("");
    let id_json = match id {
        Some(id) => json_string(id),
        None => "null".to_owned(),
    };
    format!(
        "{{\"{}\":{{\"_index\":{},\"_id\":{id_json},\"status\":{status},\"error\":{error_json}}}}}",
        action.op,
        json_string(index),
    )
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
    // OpenSearch marks a bulk response as `errors: true` when any item carries an `error` object,
    // not for a `delete` returning `status: 404` with `result: "not_found"`.
    if let Ok(value) = serde_json::from_str::<serde_json::Value>(item)
        && let Some(op_obj) = value
            .as_object()
            .and_then(|map| map.values().next())
            .and_then(serde_json::Value::as_object)
    {
        return op_obj.contains_key("error");
    }
    item_status(item).is_some_and(|status| status >= 300)
}

/// Whether a bulk action line carries an `if_seq_no` precondition.
#[must_use]
pub fn has_if_seq_no(line: &str) -> bool {
    line.contains("\"if_seq_no\"")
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
    use quorix_common::IndexUuid;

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
    fn sharded_bulk_helpers_preserve_same_doc_order_and_rewrite_fields() {
        let body = "{\"index\":{\"_index\":\"s\",\"_id\":\"1\",\"routing\":\"r\",\"pipeline\":\"p\"}}\n{\"x\":1}\n{\"update\":{\"_index\":\"s\",\"_id\":\"1\",\"routing\":\"r\"}}\n{\"doc\":{\"x\":2}}\n{\"index\":{\"_index\":\"s\",\"_id\":7}}\n{\"x\":3}\n";
        let actions = parse_actions(body, None).expect("parsed");
        assert_eq!(
            action_meta_value(&body[actions[0].line.clone()], "index", "routing").as_deref(),
            Some("r")
        );
        assert_eq!(
            action_meta_value(&body[actions[0].line.clone()], "index", "pipeline").as_deref(),
            Some("p")
        );
        assert_eq!(
            action_meta_value(&body[actions[2].line.clone()], "index", "_id").as_deref(),
            Some("7")
        );
        let rewritten = rewrite_action_line(
            &body[actions[0].line.clone()],
            "index",
            Some("s2"),
            Some("id-9"),
            Some("r2"),
            true,
        )
        .expect("rewritten");
        assert!(!rewritten.contains("\"pipeline\""));
        assert!(rewritten.contains("\"_index\":\"s2\""));
        assert!(rewritten.contains("\"_id\":\"id-9\""));
        assert!(rewritten.contains("\"routing\":\"r2\""));
        assert!(!split_line_takes_id(
            "{\"index\":{\"pipeline\":\"p\"}}",
            false
        ));
        assert!(split_line_takes_id(
            "{\"index\":{\"pipeline\":\"p\"}}",
            true
        ));

        let mut lines = BTreeMap::new();
        lines.insert(0, rewritten);
        let mut sources = BTreeMap::new();
        sources.insert(0, b"{\"x\":99}".to_vec());
        let assembled = String::from_utf8(assemble_with_sources(
            body,
            &actions,
            [0, 1],
            &lines,
            &sources,
        ))
        .expect("utf8");
        assert!(assembled.contains("{\"x\":99}\n"));
        assert!(assembled.contains("{\"doc\":{\"x\":2}}\n"));

        let k0 = Some(ShardKey::new(IndexUuid::from_bytes([1; 16]), 0));
        let k1 = Some(ShardKey::new(IndexUuid::from_bytes([1; 16]), 1));
        let n1 = NodeId::new("n1").unwrap();
        let n2 = NodeId::new("n2").unwrap();
        let queues = group_sharded_actions(&[
            (0, k0, n1.clone(), true),
            (1, k1, n2.clone(), false),
            (2, k0, n1.clone(), true),
        ]);
        assert_eq!(queues.len(), 2);
        let q0 = &queues.iter().find(|((k, _), _)| *k == k0).unwrap().1;
        assert_eq!(q0.len(), 1);
        assert!(q0[0].0);
        let g0: Vec<usize> = q0[0].1.iter().map(|(p, _)| *p).collect();
        assert_eq!(g0, vec![0, 2]);
        assert!(dropped_item(&actions[0], "s", "1").contains("\"result\":\"noop\""));

        // Mixed pipeline_ran on one shard splits into sequential waves instead of parallel groups.
        let mixed = group_sharded_actions(&[
            (0, k0, n1.clone(), true),
            (1, k0, n1.clone(), false),
            (2, k0, n1.clone(), true),
        ]);
        assert_eq!(mixed.len(), 1);
        let waves = &mixed[0].1;
        assert_eq!(waves.len(), 3);
        assert_eq!(
            waves.iter().map(|(ran, _)| *ran).collect::<Vec<_>>(),
            vec![true, false, true]
        );
        // Duplicate key uses last-key-wins.
        assert_eq!(
            action_meta_value(
                "{\"index\":{\"routing\":\"first\",\"routing\":\"last\"}}",
                "index",
                "routing"
            )
            .as_deref(),
            Some("last")
        );
    }

    #[test]
    fn unclear_retry_mask_prevents_reverting_later_script_and_cleared_id() {
        let k0 = Some(ShardKey::new(IndexUuid::from_bytes([1; 16]), 0));
        let body = concat!(
            "{\"index\":{\"_index\":\"s\",\"_id\":\"1\"}}\n{\"x\":1}\n",
            "{\"update\":{\"_index\":\"s\",\"_id\":\"1\"}}\n{\"script\":\"ctx._source.x++\"}\n",
            "{\"index\":{\"_index\":\"s\",\"_id\":\"2\"}}\n{\"x\":2}\n",
            "{\"index\":{\"_index\":\"s\",\"_id\":\"3\"}}\n{\"x\":3}\n",
        );
        let actions = parse_actions(body, None).expect("parsed");
        let eff_id = vec![
            Some("1".to_owned()),
            Some("1".to_owned()),
            Some("2".to_owned()),
            None,
        ];
        let mut ran = std::collections::BTreeSet::new();
        ran.insert(3);
        let mask = unclear_retry_mask(
            &actions,
            &eff_id,
            &ran,
            &[(0, k0), (1, k0), (2, k0), (3, k0)],
        );
        assert_eq!(mask, vec![false, false, true, false]);
    }

    #[test]
    fn split_bulk_validation_and_bool_meta_reject_bad_items_up_front() {
        assert_eq!(
            action_bool_value(
                "{\"index\":{\"require_alias\":true}}",
                "index",
                "require_alias"
            ),
            Some(true)
        );
        assert_eq!(
            action_bool_value(
                "{\"index\":{\"require_alias\":\"false\"}}",
                "index",
                "require_alias"
            ),
            Some(false)
        );
        assert_eq!(
            action_bool_value("{\"index\":{}}", "index", "require_alias"),
            None
        );

        let body = concat!("{\"index\":{}}\n{}\n", "{\"delete\":{\"_index\":\"s\"}}\n",);
        let actions = parse_actions(body, None).expect("parsed");
        let err = validate_split_bulk_items(body, &actions).expect_err("must fail");
        assert_eq!(
            err,
            "Validation Failed: 1: index is missing;2: id is missing;"
        );

        let long_id = "x".repeat(513);
        let long_body = format!("{{\"index\":{{\"_index\":\"s\",\"_id\":\"{long_id}\"}}}}\n{{}}\n");
        let long_actions = parse_actions(&long_body, None).expect("parsed");
        assert!(
            validate_split_bulk_items(&long_body, &long_actions)
                .unwrap_err()
                .contains("is too long")
        );
    }

    #[test]
    fn bulk_action_line_detects_if_seq_no() {
        assert!(has_if_seq_no(
            r#"{"index":{"_index":"a","_id":"1","if_seq_no":7,"if_primary_term":2}}"#
        ));
        assert!(!has_if_seq_no(r#"{"index":{"_index":"a","_id":"1"}}"#));
    }

    #[test]
    fn validate_split_bulk_request_rejects_versions_and_partial_seq_no() {
        let check = |body: &str| {
            let actions = parse_actions(body, None).expect("parsed");
            validate_split_bulk_request(body, &actions)
        };
        assert!(
            check(concat!(
                r#"{"index":{"_index":"a","_id":"1"}}"#,
                "\n",
                r#"{"n":1}"#,
                "\n",
                r#"{"delete":{"_index":"b","_id":"2","version":7}}"#,
                "\n",
            ))
            .is_err()
        );
        let upd_err = check(concat!(
            r#"{"index":{"_index":"a","_id":"1","version":1}}"#,
            "\n",
            r#"{"n":1}"#,
            "\n",
            r#"{"update":{"_index":"b","_id":"2","version":1}}"#,
            "\n",
            r#"{"doc":{"n":2}}"#,
            "\n",
        ))
        .expect_err("update version");
        assert!(matches!(
            upd_err,
            quorix_common::QuorixError::IllegalArgument { ref reason }
                if reason.contains("Update requests do not support versioning")
        ));
        assert!(
            check(concat!(
                r#"{"index":{"_index":"a","_id":"1","if_seq_no":0}}"#,
                "\n",
                r#"{"n":1}"#,
                "\n",
            ))
            .is_err()
        );
        assert!(
            check(concat!(
                r#"{"create":{"_index":"a","_id":"1","version":1}}"#,
                "\n",
                r#"{"n":1}"#,
                "\n",
            ))
            .is_err()
        );
        assert!(
            check(concat!(
                r#"{"delete":{"_index":"a","_id":"1","version_type":"external"}}"#,
                "\n",
            ))
            .is_err()
        );
        assert!(
            check(concat!(
                r#"{"index":{"_index":"a","_id":"1","version":5,"version_type":"external"}}"#,
                "\n",
                r#"{"n":1}"#,
                "\n",
                r#"{"delete":{"_index":"b","_id":"2","if_seq_no":0,"if_primary_term":1}}"#,
                "\n",
            ))
            .is_ok()
        );
    }

    #[test]
    fn validate_split_bulk_request_repeated_and_escaped_keys() {
        let check = |body: &str| {
            let actions = parse_actions(body, None).expect("parsed");
            validate_split_bulk_request(body, &actions)
        };
        // Repeated key falls back to serde_json (last value `null` clears version 5).
        assert!(
            check(concat!(
                r#"{"index":{"_index":"a","_id":"1","version":5,"version":null}}"#,
                "\n",
                r#"{"n":1}"#,
                "\n",
            ))
            .is_ok()
        );
        // Repeated key with final numeric value must still be rejected.
        assert!(
            check(concat!(
                r#"{"index":{"_index":"a","_id":"1","version":null,"version":5}}"#,
                "\n",
                r#"{"n":1}"#,
                "\n",
            ))
            .is_err()
        );
        // Escaped key `\u0076ersion` must bypass fast scan and be refused before split.
        assert!(
            check(concat!(
                r#"{"index":{"_index":"a","_id":"1","\u0076ersion":5}}"#,
                "\n",
                r#"{"n":1}"#,
                "\n",
            ))
            .is_err()
        );
    }
}
