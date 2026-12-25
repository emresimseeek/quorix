//! How background jobs reach the indices of the cluster. A job runs on the cluster manager,
//! which may hold no copy of the index it works on. An index with a copy on this node is read
//! and written in process; any other goes through the front handler of the node, which sends it
//! to the node that holds the data, with the identity of the node itself and the roles of the
//! user who created the job.
//!
//! Every function blocks the calling thread and must not be called from an async task.

#![deny(unsafe_code)]

use std::collections::BTreeMap;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use hyper::body::Bytes;
use quorix_common::{NodeId, QuorixError, QuorixResult, SecurityContext};
use serde_json::Value;

use crate::cluster_service::{NODE_USER_HEADER, NodeHttpRequest};
use crate::engine::SingleNodeEngine;

/// Longest a job waits for one request to the cluster.
const CALL_TIMEOUT: Duration = Duration::from_secs(30);

/// How long calls for a target fail at once after one of them got no answer, so that a stuck
/// node costs a round one wait per target and not one per call.
const STUCK_FOR: Duration = Duration::from_secs(30);

/// Most targets remembered as stuck.
const STUCK_MAX: usize = 256;

/// Targets (index expressions) whose last call got no answer, and when.
static STUCK: Mutex<BTreeMap<String, Instant>> = Mutex::new(BTreeMap::new());

/// What a job does with an index.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Access {
    Read,
    Write,
}

/// Whether this node can serve `expression` itself: it holds an in-sync copy of every index
/// (reads) or the primary of it (writes), or the node runs alone.
pub(crate) fn is_local(engine: &SingleNodeEngine, expression: &str, access: Access) -> bool {
    let cluster = engine.cluster();
    if !cluster.is_clustered() {
        return true;
    }
    let Ok(names) = engine.resolve_indices(Some(expression), true, true) else {
        return true;
    };
    let state = engine.metadata_store().current_state();
    let me = cluster.local_node_id();
    names.iter().all(|name| {
        let Some(meta) = state.index_by_name(name) else {
            return true;
        };
        meta.unit_allocations().all(|(_, copies)| {
            let unplaced = copies.primary.is_none()
                && copies.in_sync.is_empty()
                && copies.recovering.is_empty();
            let primary = copies.primary.as_ref() == Some(&me);
            unplaced || primary || (access == Access::Read && copies.in_sync.contains(&me))
        })
    })
}

/// The headers that make a request a request of a job: who it acts for. The node identity itself
/// is not a header here; it is the flag of the request.
pub(crate) fn job_headers(user: &SecurityContext) -> Vec<(String, String)> {
    let mut headers = vec![("content-type".to_owned(), "application/json".to_owned())];
    if !user.principal.username.is_empty() {
        let who = serde_json::json!({
            "u": user.principal.username,
            "r": user.principal.roles,
            "b": user.principal.backend_roles,
            "a": user.principal.attributes,
        });
        headers.push((
            NODE_USER_HEADER.to_owned(),
            quorix_security::base64_encode(who.to_string().as_bytes()),
        ));
    }
    headers
}

/// A request of a job, ready for [`quorix_http::cluster_service::ClusterService::job_http`].
pub(crate) fn job_request(
    method: &str,
    path: String,
    body: Vec<u8>,
    user: &SecurityContext,
) -> NodeHttpRequest {
    NodeHttpRequest {
        method: method.to_owned(),
        path,
        headers: job_headers(user),
        body: Bytes::from(body),
        timeout: CALL_TIMEOUT,
        node_identity: true,
    }
}

/// Percent-encodes an index expression for a path; commas and wildcards stay.
fn encode_expression(expression: &str) -> String {
    let mut out = String::with_capacity(expression.len());
    for byte in expression.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b'*' | b',' | b':') {
            out.push(char::from(byte));
        } else {
            out.push_str(&format!("%{byte:02X}"));
        }
    }
    out
}

fn reason_of(status: u16, body: &Value) -> String {
    body.pointer("/error/reason")
        .or_else(|| body.pointer("/error/root_cause/0/reason"))
        .and_then(Value::as_str)
        .map_or_else(|| format!("status {status}: {body}"), str::to_owned)
}

/// Sends `request` to the cluster through the front handler of this node, or to `node` alone,
/// and returns the answer as JSON.
fn send(
    engine: &SingleNodeEngine,
    target: &str,
    node: Option<&NodeId>,
    request: NodeHttpRequest,
) -> Result<Value, String> {
    if let Ok(mut stuck) = STUCK.lock() {
        match stuck.get(target) {
            Some(since) if since.elapsed() < STUCK_FOR => {
                return Err(format!("no answer from the node that holds [{target}]"));
            }
            Some(_) => {
                stuck.remove(target);
            }
            None => {}
        }
    }
    let answer = engine.cluster().job_http(node, request).map_err(|err| {
        if let Ok(mut stuck) = STUCK.lock() {
            if stuck.len() >= STUCK_MAX {
                stuck.clear();
            }
            stuck.insert(target.to_owned(), Instant::now());
        }
        err.to_string()
    })?;
    let body: Value = serde_json::from_slice(&answer.body).unwrap_or(Value::Null);
    if (200..300).contains(&answer.status) {
        Ok(body)
    } else {
        Err(reason_of(answer.status, &body))
    }
}

/// Runs a search with the rights of `sec` and returns the response.
pub(crate) fn search(
    engine: &SingleNodeEngine,
    expression: &str,
    body: &str,
    sec: &SecurityContext,
) -> Result<Value, String> {
    if is_local(engine, expression, Access::Read) {
        let mut out = Vec::with_capacity(4096);
        crate::core_handler::run_search(
            engine,
            Some(expression),
            body.as_bytes(),
            &std::collections::BTreeMap::new(),
            sec,
            &mut out,
            None,
        )
        .map_err(|err| err.to_string())?;
        return serde_json::from_slice(&out)
            .map_err(|err| format!("invalid search response: {err}"));
    }
    let path = format!("/{}/_search", encode_expression(expression));
    send(
        engine,
        expression,
        None,
        job_request("POST", path, body.as_bytes().to_vec(), sec),
    )
}

/// Makes the writes to `index` visible to searches.
pub(crate) fn refresh(engine: &SingleNodeEngine, index: &str) -> Result<(), String> {
    if is_local(engine, index, Access::Write) {
        return engine.refresh_index(index).map_err(|err| err.to_string());
    }
    let path = format!("/{}/_refresh", encode_expression(index));
    let unrestricted = SecurityContext::unrestricted();
    send(
        engine,
        index,
        None,
        job_request("POST", path, Vec::new(), &unrestricted),
    )
    .map(|_| ())
}

/// Merges the segments of `index` down to `max_segments`.
pub(crate) fn force_merge(
    engine: &SingleNodeEngine,
    index: &str,
    max_segments: u32,
) -> Result<(), String> {
    if is_local(engine, index, Access::Write) {
        return engine
            .forcemerge_indices(
                &[index.to_owned()],
                Some(u64::from(max_segments)),
                false,
                true,
            )
            .map(|_| ())
            .map_err(|err| err.to_string());
    }
    let path = format!(
        "/{}/_forcemerge?max_num_segments={max_segments}",
        encode_expression(index)
    );
    let unrestricted = SecurityContext::unrestricted();
    send(
        engine,
        index,
        None,
        job_request("POST", path, Vec::new(), &unrestricted),
    )
    .map(|_| ())
}

/// Shrinks `source` into `target` on the node that holds the primary of `source`. `body` is the
/// body of the shrink request.
pub(crate) fn shrink_remote(
    engine: &SingleNodeEngine,
    source: &str,
    target: &str,
    body: &str,
) -> Result<(), String> {
    let state = engine.metadata_store().current_state();
    let primary = state
        .index_by_name(source)
        .and_then(|meta| meta.allocation.primary.clone())
        .ok_or_else(|| format!("no primary shard of [{source}] is assigned"))?;
    let path = format!(
        "/{}/_shrink/{}",
        encode_expression(source),
        encode_expression(target)
    );
    let unrestricted = SecurityContext::unrestricted();
    send(
        engine,
        source,
        Some(&primary),
        job_request("POST", path, body.as_bytes().to_vec(), &unrestricted),
    )
    .map(|_| ())
}

/// Deletes at most `max_docs` documents of `expression` that match `body` (`{"query": ...}`).
pub(crate) fn delete_by_query(
    engine: &SingleNodeEngine,
    expression: &str,
    body: &str,
    max_docs: usize,
    sec: &SecurityContext,
) -> Result<Value, String> {
    let path = format!(
        "/{}/_delete_by_query?conflicts=proceed&refresh=true&max_docs={max_docs}",
        encode_expression(expression)
    );
    send(
        engine,
        expression,
        None,
        job_request("POST", path, body.as_bytes().to_vec(), sec),
    )
}

/// What index management needs to know about the data of an index.
pub(crate) struct DataStats {
    pub docs: u64,
    pub size_bytes: u64,
    pub segments: u64,
}

/// Document count, size and segments of `index`, read on the node that holds the primary.
pub(crate) fn data_stats(engine: &SingleNodeEngine, index: &str) -> Option<DataStats> {
    if is_local(engine, index, Access::Read) {
        let stats = engine.index_stats(index).ok()?;
        return Some(DataStats {
            docs: stats.docs_count.saturating_add(stats.pending_docs),
            size_bytes: stats.store_size_bytes,
            segments: stats.segments_count,
        });
    }
    let state = engine.metadata_store().current_state();
    let meta = state.index_by_name(index)?;
    let primary = if meta.is_split() {
        None
    } else {
        Some(meta.allocation.primary.clone()?)
    };
    let path = format!(
        "/{}/_stats/docs,store,segments?level=indices",
        encode_expression(index)
    );
    let unrestricted = SecurityContext::unrestricted();
    let answer = send(
        engine,
        index,
        primary.as_ref(),
        job_request("GET", path, Vec::new(), &unrestricted),
    )
    .ok()?;
    let at = |pointer: &str| {
        answer
            .pointer(&format!("/indices/{index}/primaries{pointer}"))
            .and_then(Value::as_u64)
            .unwrap_or(0)
    };
    Some(DataStats {
        docs: at("/docs/count"),
        size_bytes: at("/store/size_in_bytes"),
        segments: at("/segments/count"),
    })
}

/// Returns `(docs, total_primary_store_bytes, max_primary_shard_store_bytes)` summed across all
/// `expected_shards` primary shards of `index` via the cluster forwarder. Fails closed if any
/// shard failed or any primary shard is missing from the reply.
pub(crate) fn primary_shard_stats(
    engine: &SingleNodeEngine,
    index: &str,
    expected_shards: u32,
) -> QuorixResult<(u64, u64, u64)> {
    let path = format!(
        "/{}/_stats/docs,store?level=shards",
        encode_expression(index)
    );
    let unrestricted = SecurityContext::unrestricted();
    let answer = send(
        engine,
        index,
        None,
        job_request("GET", path, Vec::new(), &unrestricted),
    )
    .map_err(|reason| QuorixError::ServiceUnavailable {
        reason: format!("rollover stats for [{index}] failed: {reason}"),
    })?;
    parse_primary_shard_stats(&answer, index, expected_shards)
}

fn parse_primary_shard_stats(
    answer: &Value,
    index: &str,
    expected_shards: u32,
) -> QuorixResult<(u64, u64, u64)> {
    let incomplete = |reason: String| QuorixError::ServiceUnavailable {
        reason: format!("rollover stats for [{index}] are incomplete: {reason}"),
    };
    let failed = answer
        .pointer("/_shards/failed")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let has_failures = answer
        .pointer("/_shards/failures")
        .and_then(Value::as_array)
        .is_some_and(|list| !list.is_empty());
    if failed > 0 || has_failures {
        return Err(incomplete(format!("{failed} shard(s) failed")));
    }
    let shards = answer
        .pointer(&format!("/indices/{index}/shards"))
        .and_then(Value::as_object)
        .ok_or_else(|| incomplete("missing shard-level stats".to_owned()))?;
    let mut docs = 0u64;
    let mut store = 0u64;
    let mut max_shard = 0u64;
    for shard in 0..expected_shards {
        let key = shard.to_string();
        let copies = shards
            .get(&key)
            .and_then(Value::as_array)
            .ok_or_else(|| incomplete(format!("missing primary shard [{shard}]")))?;
        let primary = copies
            .iter()
            .find(|copy| copy.pointer("/routing/primary").and_then(Value::as_bool) == Some(true))
            .ok_or_else(|| incomplete(format!("missing primary shard [{shard}]")))?;
        let d = primary
            .pointer("/docs/count")
            .and_then(Value::as_u64)
            .ok_or_else(|| incomplete(format!("missing docs count for primary shard [{shard}]")))?;
        let s = primary
            .pointer("/store/size_in_bytes")
            .and_then(Value::as_u64)
            .ok_or_else(|| incomplete(format!("missing store size for primary shard [{shard}]")))?;
        docs = docs.saturating_add(d);
        store = store.saturating_add(s);
        max_shard = max_shard.max(s);
    }
    Ok((docs, store, max_shard))
}

/// When `index` was created, in milliseconds since the epoch, from its settings.
pub(crate) fn created_at_ms(engine: &SingleNodeEngine, index: &str) -> Option<u64> {
    let state = engine.metadata_store().current_state();
    state
        .index_by_name(index)?
        .settings
        .extra
        .get("index.creation_date")?
        .parse()
        .ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn parse_primary_shard_stats_rejects_failures_and_missing_primaries() {
        let complete = json!({
            "_shards": {"total": 2, "successful": 2, "failed": 0},
            "indices": {
                "orders": {
                    "shards": {
                        "0": [
                            {"routing": {"primary": false}, "docs": {"count": 10}, "store": {"size_in_bytes": 100}},
                            {"routing": {"primary": true}, "docs": {"count": 10}, "store": {"size_in_bytes": 120}}
                        ],
                        "1": [
                            {"routing": {"primary": true}, "docs": {"count": 5}, "store": {"size_in_bytes": 80}}
                        ]
                    }
                }
            }
        });
        assert_eq!(
            parse_primary_shard_stats(&complete, "orders", 2).expect("complete"),
            (15, 200, 120)
        );

        let failed = json!({
            "_shards": {"total": 2, "successful": 1, "failed": 1, "failures": [{"shard": 1}]},
            "indices": {
                "orders": {
                    "shards": {
                        "0": [{"routing": {"primary": true}, "docs": {"count": 10}, "store": {"size_in_bytes": 120}}]
                    }
                }
            }
        });
        let err = parse_primary_shard_stats(&failed, "orders", 2).expect_err("failed shard");
        assert!(err.to_string().contains("incomplete"), "{err}");

        let missing = json!({
            "_shards": {"total": 2, "successful": 2, "failed": 0},
            "indices": {
                "orders": {
                    "shards": {
                        "0": [{"routing": {"primary": true}, "docs": {"count": 10}, "store": {"size_in_bytes": 120}}],
                        "1": [{"routing": {"primary": false}, "docs": {"count": 5}, "store": {"size_in_bytes": 80}}]
                    }
                }
            }
        });
        let err = parse_primary_shard_stats(&missing, "orders", 2).expect_err("missing primary 1");
        assert!(err.to_string().contains("primary shard [1]"), "{err}");

        let fallback_only = json!({
            "_shards": {"total": 2, "successful": 2, "failed": 0},
            "indices": {"orders": {"primaries": {"docs": {"count": 15}, "store": {"size_in_bytes": 200}}}}
        });
        assert!(parse_primary_shard_stats(&fallback_only, "orders", 2).is_err());
    }
}
