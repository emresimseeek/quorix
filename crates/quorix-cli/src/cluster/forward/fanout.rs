//! Adding up the answers of nodes that ran the same request on their own shards.

use quorix_common::NodeId;
use serde_json::{Map, Value, json};

use super::placement::BroadcastPlan;

const COUNTS: [&str; 4] = ["total", "successful", "skipped", "failed"];

/// One node's reply to a broadcast maintenance action (`_refresh`, `_flush`, `_forcemerge`,
/// `_cache/clear`).
pub enum BroadcastNodeOutcome {
    /// The node returned an HTTP response.
    Http {
        /// HTTP status code.
        status: u16,
        /// Raw response body bytes.
        body: Vec<u8>,
    },
    /// Calling the node failed before an HTTP response arrived.
    CallError {
        /// HTTP status code representing the call error.
        status: u16,
        /// OpenSearch error type string.
        error_type: String,
        /// Human-readable error reason.
        reason: String,
    },
}

/// Result of merging node outcomes for a broadcast maintenance action.
pub enum BroadcastMerge {
    /// Merged `_shards` response with its HTTP status (200 unless a real shard failure happened).
    Shards {
        /// HTTP status code.
        status: u16,
        /// Serialized JSON body.
        body: Vec<u8>,
    },
    /// Pass through the outcome at `index` unchanged (for index-level 400/403/404 errors, 200
    /// async task payloads, or when no shard-level response exists).
    PassThrough(usize),
}

/// Merges outcomes of a broadcast maintenance action according to OpenSearch's
/// `TransportBroadcastReplicationAction` / `BroadcastResponse` semantics:
/// - `total` counts all configured copies (including unassigned and recovering ones).
/// - `successful` counts started copies that ran the operation.
/// - `failed` counts real failures only, with entries in `_shards.failures`.
/// - Missing-copy 503 `no_shard_available_action_exception` responses from peers are skipped so
///   one missing copy never hides the results of other indices.
/// - HTTP status is 200 unless an index-level error (`400`/`403`/`404`) or a real shard failure
///   occurred.
#[must_use]
pub fn merge_broadcast_responses(
    plan: &BroadcastPlan,
    outcomes: &[(NodeId, BroadcastNodeOutcome)],
) -> BroadcastMerge {
    let mut summed_total = 0u64;
    let mut successful = 0u64;
    let mut failed = 0u64;
    let mut failures: Vec<Value> = Vec::new();
    let mut first_failure_status: Option<u16> = None;

    for (idx, (node, outcome)) in outcomes.iter().enumerate() {
        match outcome {
            BroadcastNodeOutcome::Http { status, body } => {
                let parsed = serde_json::from_slice::<Value>(body).ok();
                if let Some(Value::Object(map)) = parsed
                    && let Some(Value::Object(shards)) = map.get("_shards")
                {
                    summed_total = summed_total
                        .saturating_add(shards.get("total").and_then(Value::as_u64).unwrap_or(0));
                    successful = successful.saturating_add(
                        shards
                            .get("successful")
                            .and_then(Value::as_u64)
                            .unwrap_or(0),
                    );
                    let node_failed = shards.get("failed").and_then(Value::as_u64).unwrap_or(0);
                    failed = failed.saturating_add(node_failed);
                    if let Some(list) = shards.get("failures").and_then(Value::as_array) {
                        failures.extend(list.iter().cloned());
                    }
                    if node_failed > 0 && *status >= 400 {
                        first_failure_status.get_or_insert(*status);
                    }
                    continue;
                }
                // Pass through 2xx non-`_shards` bodies (for example `wait_for_completion=false`
                // task answers) and index-level client errors (missing, closed, blocked).
                if (200..300).contains(status) || matches!(status, 400 | 403 | 404) {
                    return BroadcastMerge::PassThrough(idx);
                }
                let text = String::from_utf8_lossy(body);
                let (error_type, reason) = super::error_of(&text);
                if *status == 503 && error_type == "no_shard_available_action_exception" {
                    continue;
                }
                record_node_failures(plan, node, &error_type, &reason, &mut failed, &mut failures);
                first_failure_status.get_or_insert(*status);
            }
            BroadcastNodeOutcome::CallError {
                status,
                error_type,
                reason,
            } => {
                record_node_failures(plan, node, error_type, reason, &mut failed, &mut failures);
                first_failure_status.get_or_insert(*status);
            }
        }
    }

    let mut shards = Map::new();
    shards.insert(
        "total".to_owned(),
        Value::from(summed_total.max(plan.configured_total)),
    );
    shards.insert("successful".to_owned(), Value::from(successful));
    shards.insert("failed".to_owned(), Value::from(failed));
    if !failures.is_empty() {
        shards.insert("failures".to_owned(), Value::Array(failures));
    }
    let body = serde_json::to_vec(&json!({ "_shards": Value::Object(shards) }))
        .unwrap_or_else(|_| br#"{"_shards":{"total":0,"successful":0,"failed":0}}"#.to_vec());
    let status = if failed > 0 {
        first_failure_status.unwrap_or(500)
    } else {
        200
    };
    BroadcastMerge::Shards { status, body }
}

/// Merges per-shard report answers and records shard failures for nodes that did not answer.
#[must_use]
pub fn merge_shards_with_failures(
    bodies: &[&[u8]],
    plan: &BroadcastPlan,
    failed_nodes: &[(NodeId, String, String)],
) -> Option<Vec<u8>> {
    let bytes = merge_shards(bodies)?;
    if failed_nodes.is_empty() {
        return Some(bytes);
    }
    let mut merged: Value = serde_json::from_slice(&bytes).ok()?;
    let root = merged.as_object_mut()?;
    let shards = root
        .entry("_shards".to_owned())
        .or_insert_with(|| Value::Object(Map::new()))
        .as_object_mut()?;
    let total = shards.get("total").and_then(Value::as_u64).unwrap_or(0);
    let successful = shards
        .get("successful")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let mut failed = shards.get("failed").and_then(Value::as_u64).unwrap_or(0);
    let mut failures = match shards.remove("failures") {
        Some(Value::Array(list)) => list,
        _ => Vec::new(),
    };
    for (node, error_type, reason) in failed_nodes {
        record_node_failures(plan, node, error_type, reason, &mut failed, &mut failures);
    }
    shards.insert(
        "total".to_owned(),
        Value::from(
            total
                .max(successful.saturating_add(failed))
                .max(plan.configured_total),
        ),
    );
    shards.insert("failed".to_owned(), Value::from(failed));
    if !failures.is_empty() {
        shards.insert("failures".to_owned(), Value::Array(failures));
    }
    serde_json::to_vec(&merged).ok()
}

fn record_node_failures(
    plan: &BroadcastPlan,
    node: &NodeId,
    error_type: &str,
    reason: &str,
    failed: &mut u64,
    failures: &mut Vec<Value>,
) {
    let entry = |index: &str, shard: u32| {
        json!({
            "shard": shard,
            "index": index,
            "node": node.as_str(),
            "reason": {
                "type": error_type,
                "reason": reason,
            }
        })
    };
    match plan.expected_by_node.get(node) {
        Some(copies) if !copies.is_empty() => {
            for (index, shard) in copies {
                *failed = failed.saturating_add(1);
                failures.push(entry(index, *shard));
            }
        }
        _ => {
            *failed = failed.saturating_add(1);
            failures.push(entry("", 0));
        }
    }
}

/// Merges answers that carry `_shards` and `indices`: shard counts are added, `_shards.failures`
/// entries are concatenated, per-index shard maps
/// (as in `_segments` and `_stats?level=shards`) and per-index recovery shard lists (as in
/// `_recovery`) are merged by shard/node so split indices across nodes keep every unit, and
/// everything else comes from the first answer. `None` when the first answer is not a JSON object.
#[must_use]
pub fn merge_shards(bodies: &[&[u8]]) -> Option<Vec<u8>> {
    let (first, rest) = bodies.split_first()?;
    let mut merged: Value = serde_json::from_slice(first).ok()?;
    let root = merged.as_object_mut()?;
    root.entry("_shards")
        .or_insert_with(|| Value::Object(serde_json::Map::new()))
        .as_object_mut()?;
    for body in rest {
        let Ok(Value::Object(other)) = serde_json::from_slice::<Value>(body) else {
            continue;
        };
        if let Some(Value::Object(counts)) = other.get("_shards")
            && let Some(Value::Object(shards)) = root.get_mut("_shards")
        {
            for key in COUNTS {
                let add = counts.get(key).and_then(Value::as_u64).unwrap_or(0);
                if add == 0 {
                    continue;
                }
                let have = shards.get(key).and_then(Value::as_u64).unwrap_or(0);
                shards.insert(key.to_owned(), Value::from(have.saturating_add(add)));
            }
            if let Some(Value::Array(their_failures)) = counts.get("failures")
                && !their_failures.is_empty()
                && let Value::Array(my_failures) = shards
                    .entry("failures".to_owned())
                    .or_insert_with(|| Value::Array(Vec::new()))
            {
                my_failures.extend(their_failures.iter().cloned());
            }
        }
        for (name, value) in &other {
            let Value::Object(theirs) = value else {
                continue;
            };
            match name.as_str() {
                "_shards" => {}
                // Objects that name the indices one level down.
                "indices" | "upgraded_indices" => {
                    if let Value::Object(mine) = root
                        .entry(name.clone())
                        .or_insert_with(|| Value::Object(serde_json::Map::new()))
                    {
                        for (index, entry) in theirs {
                            match mine.get_mut(index) {
                                Some(existing) => merge_index_entry(existing, entry),
                                None => {
                                    mine.insert(index.clone(), entry.clone());
                                }
                            }
                        }
                    }
                }
                // `_stats` top-level `_all` accumulates `primaries` and `total` across nodes.
                "_all" => match root.get_mut(name) {
                    Some(existing) => merge_stats_section(existing, value),
                    None => {
                        root.insert(name.clone(), value.clone());
                    }
                },
                // `_recovery` and `GET _upgrade` name the indices at the top level.
                _ => match root.get_mut(name) {
                    Some(existing) => merge_index_entry(existing, value),
                    None => {
                        root.insert(name.clone(), value.clone());
                    }
                },
            }
        }
    }
    if root
        .get("_shards")
        .and_then(Value::as_object)
        .is_some_and(serde_json::Map::is_empty)
    {
        root.remove("_shards");
    }
    serde_json::to_vec(&merged).ok()
}

fn merge_index_entry(mine: &mut Value, theirs: &Value) {
    let (Some(mine_obj), Some(theirs_obj)) = (mine.as_object_mut(), theirs.as_object()) else {
        return;
    };
    for key in ["primaries", "total"] {
        if let Some(their_part) = theirs_obj.get(key) {
            match mine_obj.get_mut(key) {
                Some(my_part) => merge_stats_value(my_part, their_part, key),
                None => {
                    mine_obj.insert(key.to_owned(), their_part.clone());
                }
            }
        }
    }
    let Some(their_shards) = theirs_obj.get("shards") else {
        return;
    };
    match (mine_obj.get_mut("shards"), their_shards) {
        // `_segments` and `_stats?level=shards`: `{ "<shard>": [ copy, ... ] }`.
        (Some(Value::Object(my_map)), Value::Object(their_map)) => {
            for (shard_id, their_copies) in their_map {
                match (my_map.get_mut(shard_id), their_copies) {
                    (Some(Value::Array(my_copies)), Value::Array(copies)) => {
                        for copy in copies {
                            let node_key = shard_copy_key(copy);
                            let exists = node_key.is_some()
                                && my_copies.iter().any(|m| shard_copy_key(m) == node_key);
                            if !exists {
                                my_copies.push(copy.clone());
                            }
                        }
                    }
                    (None, _) => {
                        my_map.insert(shard_id.clone(), their_copies.clone());
                    }
                    _ => {}
                }
            }
        }
        // `_recovery`: `{ "shards": [ { "id": 0, "target": { "id": "n1" }, ... } ] }`.
        (Some(Value::Array(my_list)), Value::Array(their_list)) => {
            for entry in their_list {
                let key = recovery_entry_key(entry);
                let exists = key.is_some() && my_list.iter().any(|m| recovery_entry_key(m) == key);
                if !exists {
                    my_list.push(entry.clone());
                }
            }
        }
        (None, _) => {
            mine_obj.insert("shards".to_owned(), their_shards.clone());
        }
        _ => {}
    }
}

fn merge_stats_section(mine: &mut Value, theirs: &Value) {
    let (Some(mine_obj), Some(theirs_obj)) = (mine.as_object_mut(), theirs.as_object()) else {
        return;
    };
    for key in ["primaries", "total"] {
        if let Some(their_part) = theirs_obj.get(key) {
            match mine_obj.get_mut(key) {
                Some(my_part) => merge_stats_value(my_part, their_part, key),
                None => {
                    mine_obj.insert(key.to_owned(), their_part.clone());
                }
            }
        }
    }
}

fn merge_stats_value(mine: &mut Value, theirs: &Value, key: &str) {
    match (mine, theirs) {
        (Value::Object(my_map), Value::Object(their_map)) => {
            for (k, v) in their_map {
                match my_map.get_mut(k) {
                    Some(existing) => merge_stats_value(existing, v, k),
                    None => {
                        my_map.insert(k.clone(), v.clone());
                    }
                }
            }
        }
        (Value::Number(my_num), Value::Number(their_num)) => {
            if let (Some(a), Some(b)) = (my_num.as_i64(), their_num.as_i64()) {
                let merged = match key {
                    "max_seq_no"
                    | "last_index_time_millis"
                    | "max_unsafe_auto_id_timestamp"
                    | "earliest_last_modified_age"
                    | "generation" => a.max(b),
                    "local_checkpoint" | "global_checkpoint" => {
                        if a < 0 {
                            b
                        } else if b < 0 {
                            a
                        } else {
                            a.min(b)
                        }
                    }
                    "oldest_start_time_in_millis" => {
                        if a <= 0 {
                            b
                        } else if b <= 0 {
                            a
                        } else {
                            a.min(b)
                        }
                    }
                    _ => a.saturating_add(b),
                };
                *my_num = serde_json::Number::from(merged);
            } else if let (Some(a), Some(b)) = (my_num.as_u64(), their_num.as_u64()) {
                let merged = match key {
                    "max_seq_no"
                    | "last_index_time_millis"
                    | "max_unsafe_auto_id_timestamp"
                    | "earliest_last_modified_age"
                    | "generation" => a.max(b),
                    _ => a.saturating_add(b),
                };
                *my_num = serde_json::Number::from(merged);
            } else if let (Some(a), Some(b)) = (my_num.as_f64(), their_num.as_f64())
                && let Some(n) = serde_json::Number::from_f64(a + b)
            {
                *my_num = n;
            }
        }
        _ => {}
    }
}

fn shard_copy_key(copy: &Value) -> Option<(&str, bool)> {
    let routing = copy.get("routing")?;
    Some((
        routing.get("node")?.as_str()?,
        routing
            .get("primary")
            .and_then(Value::as_bool)
            .unwrap_or(false),
    ))
}

fn recovery_entry_key(entry: &Value) -> Option<(u64, &str)> {
    Some((
        entry.get("id")?.as_u64()?,
        entry.get("target")?.get("id")?.as_str()?,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn indices_named_at_the_top_level_are_put_together() {
        let a = br#"{"one":{"shards":[]}}"#;
        let b = br#"{"two":{"shards":[]}}"#;
        let merged = merge_shards(&[a, b]).expect("merged");
        let value: Value = serde_json::from_slice(&merged).expect("json");
        assert_eq!(
            value,
            serde_json::json!({"one":{"shards":[]},"two":{"shards":[]}})
        );
    }

    #[test]
    fn upgraded_indices_are_put_together() {
        let a = br#"{"_shards":{"total":2},"upgraded_indices":{"x":{}}}"#;
        let b = br#"{"_shards":{"total":2},"upgraded_indices":{"y":{}}}"#;
        let merged = merge_shards(&[a, b]).expect("merged");
        let value: Value = serde_json::from_slice(&merged).expect("json");
        assert_eq!(
            value["upgraded_indices"],
            serde_json::json!({"x":{},"y":{}})
        );
        assert_eq!(value["_shards"]["total"], 4);
    }

    #[test]
    fn shard_counts_add_up() {
        let a = br#"{"_shards":{"total":2,"successful":2,"failed":0}}"#;
        let b = br#"{"_shards":{"total":4,"successful":3,"failed":1}}"#;
        let merged = merge_shards(&[a, b]).expect("merged");
        let value: Value = serde_json::from_slice(&merged).expect("json");
        assert_eq!(value["_shards"]["total"], 6);
        assert_eq!(value["_shards"]["successful"], 5);
        assert_eq!(value["_shards"]["failed"], 1);
    }

    #[test]
    fn the_indices_of_all_answers_are_put_together() {
        let a = br#"{"_shards":{"total":1},"indices":{"x":{"n":1}}}"#;
        let b = br#"{"_shards":{"total":1},"indices":{"x":{"n":2},"y":{"n":3}}}"#;
        let merged = merge_shards(&[a, b]).expect("merged");
        let value: Value = serde_json::from_slice(&merged).expect("json");
        assert_eq!(value["indices"]["x"]["n"], 1);
        assert_eq!(value["indices"]["y"]["n"], 3);
        assert_eq!(value["_shards"]["total"], 2);
    }

    #[test]
    fn an_answer_that_is_not_an_object_gives_none() {
        assert!(merge_shards(&[b"[1]"]).is_none());
        assert!(merge_shards(&[]).is_none());
    }
    #[test]
    fn merge_shards_combines_split_units_across_nodes_for_segments_and_recovery() {
        let seg_a = br#"{"_shards":{"total":1,"successful":1,"failed":0},"indices":{"s":{"shards":{"0":[{"routing":{"state":"STARTED","primary":true,"node":"n1"},"segments":{}}]}}}}"#;
        let seg_b = br#"{"_shards":{"total":1,"successful":1,"failed":0},"indices":{"s":{"shards":{"1":[{"routing":{"state":"STARTED","primary":true,"node":"n2"},"segments":{}}]}}}}"#;
        let seg_b_dup = br#"{"_shards":{"total":0,"successful":0,"failed":0},"indices":{"s":{"shards":{"1":[{"routing":{"state":"STARTED","primary":true,"node":"n2"},"segments":{}}]}}}}"#;
        let merged = merge_shards(&[seg_a, seg_b, seg_b_dup]).expect("merged");
        let value: Value = serde_json::from_slice(&merged).expect("json");
        assert_eq!(value["_shards"]["total"], 2);
        assert_eq!(value["_shards"]["successful"], 2);
        assert_eq!(
            value["indices"]["s"]["shards"]["0"]
                .as_array()
                .unwrap()
                .len(),
            1
        );
        assert_eq!(
            value["indices"]["s"]["shards"]["1"]
                .as_array()
                .unwrap()
                .len(),
            1
        );

        let rec_a = br#"{"s":{"shards":[{"id":0,"target":{"id":"n1"}}]}}"#;
        let rec_b =
            br#"{"s":{"shards":[{"id":0,"target":{"id":"n1"}},{"id":1,"target":{"id":"n2"}}]}}"#;
        let merged_rec = merge_shards(&[rec_a, rec_b]).expect("merged recovery");
        let rec: Value = serde_json::from_slice(&merged_rec).expect("json");
        assert_eq!(rec["s"]["shards"].as_array().unwrap().len(), 2);
    }

    #[test]
    fn merge_shards_concatenates_failures_without_dropping_them() {
        let a = br#"{"_shards":{"total":2,"successful":1,"failed":0}}"#;
        let b = br#"{"_shards":{"total":0,"successful":0,"failed":1,"failures":[{"shard":0,"index":"x","node":"n2","reason":{"type":"io_exception","reason":"disk full"}}]}}"#;
        let merged = merge_shards(&[a, b]).expect("merged");
        let value: Value = serde_json::from_slice(&merged).expect("json");
        assert_eq!(value["_shards"]["total"], 2);
        assert_eq!(value["_shards"]["successful"], 1);
        assert_eq!(value["_shards"]["failed"], 1);
        assert_eq!(value["_shards"]["failures"].as_array().unwrap().len(), 1);
        assert_eq!(value["_shards"]["failures"][0]["index"], "x");
    }

    #[test]
    fn merge_shards_with_failures_counts_unanswered_node_shards() {
        let mut plan = BroadcastPlan {
            configured_total: 2,
            ..BroadcastPlan::default()
        };
        plan.holders.insert(node("a"));
        plan.holders.insert(node("b"));
        plan.expected_by_node
            .insert(node("a"), vec![("s".to_owned(), 0)]);
        plan.expected_by_node
            .insert(node("b"), vec![("s".to_owned(), 1)]);
        let a = br#"{"_shards":{"total":1,"successful":1,"failed":0},"indices":{"s":{"shards":{"0":[]}}}}"#;
        let failed = vec![(
            node("b"),
            "node_not_connected_exception".to_owned(),
            "node down".to_owned(),
        )];
        let merged = merge_shards_with_failures(&[a], &plan, &failed).expect("merged");
        let value: Value = serde_json::from_slice(&merged).expect("json");
        assert_eq!(value["_shards"]["total"], 2);
        assert_eq!(value["_shards"]["successful"], 1);
        assert_eq!(value["_shards"]["failed"], 1);
        let entry = &value["_shards"]["failures"][0];
        assert_eq!(entry["index"], "s");
        assert_eq!(entry["shard"], 1);
        assert_eq!(entry["node"], "b");
        assert_eq!(entry["reason"]["type"], "node_not_connected_exception");
    }

    fn node(name: &str) -> NodeId {
        NodeId::new(name).expect("node id")
    }

    #[test]
    fn merge_broadcast_skips_missing_copy_keeps_configured_total_and_surfaces_real_failures() {
        let mut plan = BroadcastPlan {
            configured_total: 4,
            ..BroadcastPlan::default()
        };
        plan.holders.insert(node("a"));
        plan.holders.insert(node("b"));
        plan.expected_by_node
            .insert(node("a"), vec![("good".to_owned(), 0), ("s".to_owned(), 0)]);
        plan.expected_by_node
            .insert(node("b"), vec![("s".to_owned(), 1)]);

        // Old peer returning 503 no_shard_available_action_exception must not hide node a's ok.
        let outcomes = vec![
            (
                node("b"),
                BroadcastNodeOutcome::Http {
                    status: 503,
                    body: br#"{"error":{"type":"no_shard_available_action_exception","reason":"this node holds no copy of index [with_rep]"}}"#.to_vec(),
                },
            ),
            (
                node("a"),
                BroadcastNodeOutcome::Http {
                    status: 200,
                    body: br#"{"_shards":{"total":4,"successful":2,"failed":0}}"#.to_vec(),
                },
            ),
        ];
        let BroadcastMerge::Shards { status, body } = merge_broadcast_responses(&plan, &outcomes)
        else {
            panic!("expected merged shards");
        };
        assert_eq!(status, 200);
        let value: Value = serde_json::from_slice(&body).expect("json");
        assert_eq!(value["_shards"]["total"], 4);
        assert_eq!(value["_shards"]["successful"], 2);
        assert_eq!(value["_shards"]["failed"], 0);
        assert!(value["_shards"].get("failures").is_none());

        // Real call error on node b records failure for node b's split unit only.
        let with_failure = vec![
            (
                node("a"),
                BroadcastNodeOutcome::Http {
                    status: 200,
                    body: br#"{"_shards":{"total":2,"successful":2,"failed":0}}"#.to_vec(),
                },
            ),
            (
                node("b"),
                BroadcastNodeOutcome::CallError {
                    status: 503,
                    error_type: "service_unavailable_exception".to_owned(),
                    reason: "node b unreachable".to_owned(),
                },
            ),
        ];
        let BroadcastMerge::Shards { status, body } =
            merge_broadcast_responses(&plan, &with_failure)
        else {
            panic!("expected merged shards");
        };
        assert_eq!(status, 503);
        let value: Value = serde_json::from_slice(&body).expect("json");
        assert_eq!(value["_shards"]["total"], 4);
        assert_eq!(value["_shards"]["successful"], 2);
        assert_eq!(value["_shards"]["failed"], 1);
        assert_eq!(value["_shards"]["failures"][0]["index"], "s");
        assert_eq!(value["_shards"]["failures"][0]["shard"], 1);
        assert_eq!(value["_shards"]["failures"][0]["node"], "b");
    }

    #[test]
    fn merge_broadcast_counts_unassigned_primary_and_passes_through_index_and_task_answers() {
        let plan = BroadcastPlan {
            configured_total: 2,
            ..BroadcastPlan::default()
        };
        let empty_local = vec![(
            node("a"),
            BroadcastNodeOutcome::Http {
                status: 200,
                body: br#"{"_shards":{"total":0,"successful":0,"failed":0}}"#.to_vec(),
            },
        )];
        let BroadcastMerge::Shards { status, body } =
            merge_broadcast_responses(&plan, &empty_local)
        else {
            panic!("expected merged shards");
        };
        assert_eq!(status, 200);
        let value: Value = serde_json::from_slice(&body).expect("json");
        assert_eq!(
            value,
            serde_json::json!({"_shards":{"total":2,"successful":0,"failed":0}})
        );

        let missing = vec![(
            node("a"),
            BroadcastNodeOutcome::Http {
                status: 404,
                body: br#"{"error":{"type":"index_not_found_exception","reason":"no such index"}}"#
                    .to_vec(),
            },
        )];
        assert!(matches!(
            merge_broadcast_responses(&plan, &missing),
            BroadcastMerge::PassThrough(0)
        ));

        let closed = vec![(
            node("a"),
            BroadcastNodeOutcome::Http {
                status: 400,
                body: br#"{"error":{"type":"index_closed_exception","reason":"closed"}}"#.to_vec(),
            },
        )];
        assert!(matches!(
            merge_broadcast_responses(&plan, &closed),
            BroadcastMerge::PassThrough(0)
        ));

        let task = vec![(
            node("a"),
            BroadcastNodeOutcome::Http {
                status: 200,
                body: br#"{"task":"a:1"}"#.to_vec(),
            },
        )];
        assert!(matches!(
            merge_broadcast_responses(&plan, &task),
            BroadcastMerge::PassThrough(0)
        ));
    }
}
