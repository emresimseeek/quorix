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
use quorix_common::{NodeId, QuorixError, SecurityContext};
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

fn security_denied_json(username: &str) -> String {
    let reason = if username.is_empty() {
        "no permissions for job creator".to_owned()
    } else {
        format!("no permissions for user [{username}]")
    };
    serde_json::json!({
        "error": {
            "root_cause": [{"type": "security_exception", "reason": reason}],
            "type": "security_exception",
            "reason": reason,
        },
        "status": 403,
    })
    .to_string()
}

/// Runs a search with the rights of `sec` and returns the raw JSON response or `(status, body)`.
pub(crate) fn search_raw(
    engine: &SingleNodeEngine,
    expression: &str,
    body: &str,
    sec: &SecurityContext,
) -> Result<String, (u16, String)> {
    if sec.access.is_some() && sec.principal.roles.is_empty() {
        return Err((403, security_denied_json(&sec.principal.username)));
    }
    if is_local(engine, expression, Access::Read) {
        let mut out = Vec::with_capacity(4096);
        let outcome = crate::core_handler::run_search(
            engine,
            Some(expression),
            body.as_bytes(),
            &std::collections::BTreeMap::new(),
            sec,
            &mut out,
            None,
        );
        return match outcome {
            Ok(_) => String::from_utf8(out).map_err(|_| (500, "invalid response".to_owned())),
            Err(err) => {
                let response = crate::server::error_response(&err);
                Err((
                    response.status().as_u16(),
                    String::from_utf8_lossy(response.body().as_bytes()).into_owned(),
                ))
            }
        };
    }
    if let Ok(mut stuck) = STUCK.lock() {
        match stuck.get(expression) {
            Some(since) if since.elapsed() < STUCK_FOR => {
                return Err((
                    503,
                    format!("no answer from the node that holds [{expression}]"),
                ));
            }
            Some(_) => {
                stuck.remove(expression);
            }
            None => {}
        }
    }
    let path = format!("/{}/_search", encode_expression(expression));
    let answer = engine
        .cluster()
        .job_http(
            None,
            job_request("POST", path, body.as_bytes().to_vec(), sec),
        )
        .map_err(|err| {
            if let Ok(mut stuck) = STUCK.lock() {
                if stuck.len() >= STUCK_MAX {
                    stuck.clear();
                }
                stuck.insert(expression.to_owned(), Instant::now());
            }
            (503, err.to_string())
        })?;
    let text = String::from_utf8(answer.body.to_vec())
        .map_err(|_| (500, "invalid response".to_owned()))?;
    if (200..300).contains(&answer.status) {
        Ok(text)
    } else {
        Err((answer.status, text))
    }
}

/// Runs a search with the rights of `sec` and returns the response.
pub(crate) fn search(
    engine: &SingleNodeEngine,
    expression: &str,
    body: &str,
    sec: &SecurityContext,
) -> Result<Value, String> {
    if sec.access.is_some() && sec.principal.roles.is_empty() {
        let parsed: Value = serde_json::from_str(&security_denied_json(&sec.principal.username))
            .unwrap_or(Value::Null);
        return Err(reason_of(403, &parsed));
    }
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

/// Runs a `_bulk` request with `sec` (clustered via `job_http`, standalone via `core_handler::run_bulk`),
/// verifies `items.len() == expected_len`, and returns each item's inner result object.
pub(crate) fn bulk(
    engine: &SingleNodeEngine,
    ndjson: String,
    expected_len: usize,
    timeout: Option<Duration>,
    sec: &SecurityContext,
) -> Result<Vec<Value>, String> {
    if timeout.is_some_and(|t| t.is_zero()) {
        return Err("bulk deadline expired".to_owned());
    }
    let raw = if engine.cluster().is_clustered() {
        let mut req = job_request("POST", "/_bulk".to_owned(), ndjson.into_bytes(), sec);
        if let Some(t) = timeout {
            req.timeout = t;
        }
        let resp = engine
            .cluster()
            .job_http(None, req)
            .map_err(|e| e.to_string())?;
        if resp.status != 200 {
            return Err(format!("_bulk failed with HTTP {}", resp.status));
        }
        resp.body.to_vec()
    } else {
        crate::core_handler::run_bulk(engine, &Bytes::from(ndjson), timeout, sec)
            .map_err(|e| e.to_string())?
    };
    let val: Value = serde_json::from_slice(&raw).map_err(|e| e.to_string())?;
    let items = val
        .get("items")
        .and_then(Value::as_array)
        .ok_or("_bulk missing items")?;
    if items.len() != expected_len {
        return Err("_bulk items length mismatch".to_owned());
    }
    items
        .iter()
        .map(|item| {
            item.as_object()
                .and_then(|m| m.values().next())
                .cloned()
                .ok_or_else(|| "_bulk malformed item".to_owned())
        })
        .collect()
}

/// Reads `ids` from `index` in chunks of 100 (`_mget` via `job_http` when clustered,
/// `doc_reads::execute_mget` when standalone). Returns `None` for missing docs/indices;
/// any item error other than `index_not_found_exception` fails the call.
pub(crate) fn mget(
    engine: &SingleNodeEngine,
    index: &str,
    ids: &[String],
) -> Result<Vec<Option<Value>>, String> {
    const MGET_CHUNK: usize = 100;
    let sec = SecurityContext::unrestricted();
    let mut out = Vec::with_capacity(ids.len());
    let path = format!("/{}/_mget", encode_expression(index));
    for chunk in ids.chunks(MGET_CHUNK) {
        let body = serde_json::json!({"ids": chunk}).to_string().into_bytes();
        let raw = if engine.cluster().is_clustered() {
            let resp = engine
                .cluster()
                .job_http(None, job_request("POST", path.clone(), body, &sec))
                .map_err(|e| e.to_string())?;
            if resp.status == 404 {
                out.extend(std::iter::repeat_n(None, chunk.len()));
                continue;
            }
            if resp.status != 200 {
                return Err(format!("_mget failed with HTTP {}", resp.status));
            }
            resp.body.to_vec()
        } else {
            match crate::doc_reads::execute_mget(
                engine,
                &body,
                Some(index),
                &BTreeMap::new(),
                &sec,
                false,
            ) {
                Ok(bytes) => bytes,
                Err(QuorixError::IndexNotFound { .. }) => {
                    out.extend(std::iter::repeat_n(None, chunk.len()));
                    continue;
                }
                Err(err) => return Err(err.to_string()),
            }
        };
        let val: Value = serde_json::from_slice(&raw).map_err(|e| e.to_string())?;
        let docs = val
            .get("docs")
            .and_then(Value::as_array)
            .ok_or("_mget missing docs array")?;
        if docs.len() != chunk.len() {
            return Err("_mget docs length mismatch".to_owned());
        }
        for doc in docs {
            if let Some(err) = doc.get("error") {
                if err.get("type").and_then(Value::as_str) == Some("index_not_found_exception") {
                    out.push(None);
                    continue;
                }
                return Err(format!("_mget item error: {err}"));
            }
            match doc.get("found").and_then(Value::as_bool) {
                Some(true) => out.push(Some(doc.get("_source").cloned().unwrap_or(Value::Null))),
                Some(false) => out.push(None),
                None => return Err("_mget item missing found flag".to_owned()),
            }
        }
    }
    Ok(out)
}

/// Deletes at most `max_docs` documents of `expression` that match `body` (`{"query": ...}`).
pub(crate) fn delete_by_query(
    engine: &std::sync::Arc<SingleNodeEngine>,
    expression: &str,
    body: &str,
    max_docs: usize,
    sec: &SecurityContext,
) -> Result<Value, String> {
    if !engine.cluster().is_clustered() {
        return crate::by_query::run_delete(engine, expression, body, max_docs, sec);
    }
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
    pub max_primary_shard_size_bytes: u64,
    pub segments: u64,
}

/// Document count, sizes and segments of `index`, summed across primary shards via the cluster
/// forwarder when not held locally. Bypasses the `STUCK` cache and never pins a possibly stale
/// primary from cluster state.
pub(crate) fn data_stats(engine: &SingleNodeEngine, index: &str) -> Option<DataStats> {
    let state = engine.metadata_store().current_state();
    let meta = state.index_by_name(index)?;
    let expected_shards = if meta.is_split() {
        meta.unit_count()
    } else {
        meta.settings.number_of_shards.max(1)
    };
    if is_local(engine, index, Access::Read) {
        let stats = engine.index_stats(index).ok()?;
        let max_primary_shard_size_bytes = if meta.is_split() {
            engine
                .unit_copy_sizes(index)
                .ok()
                .and_then(|units| units.into_iter().map(|(_, _, _, store)| store).max())
                .unwrap_or(0)
        } else {
            stats.store_size_bytes / u64::from(expected_shards.max(1))
        };
        return Some(DataStats {
            docs: stats.docs_count.saturating_add(stats.pending_docs),
            size_bytes: stats.store_size_bytes,
            max_primary_shard_size_bytes,
            segments: stats.segments_count,
        });
    }
    let path = format!(
        "/{}/_stats/docs,store,segments?level=shards",
        encode_expression(index)
    );
    let unrestricted = SecurityContext::unrestricted();
    let answer = engine
        .cluster()
        .job_http(None, job_request("GET", path, Vec::new(), &unrestricted))
        .ok()?;
    if !(200..300).contains(&answer.status) {
        return None;
    }
    let body: Value = serde_json::from_slice(&answer.body).ok()?;
    parse_primary_data_stats(&body, index, expected_shards).ok()
}

/// Distinguishes a missing primary shard (which can resolve once a newer cluster state arrives)
/// from other failures when gathering rollover statistics.
pub(crate) use crate::engine_state::PrimaryStatsError;

/// Default [`crate::engine_hooks::PrimaryStatsHook`] delegating to cluster shard stats.
pub(crate) struct DefaultPrimaryStatsHook;

impl crate::engine_hooks::PrimaryStatsHook for DefaultPrimaryStatsHook {
    fn primary_shard_stats_with_timeout(
        &self,
        engine: &SingleNodeEngine,
        index: &str,
        expected_shards: u32,
        timeout: Duration,
    ) -> Result<(u64, u64, u64), PrimaryStatsError> {
        primary_shard_stats_with_timeout(engine, index, expected_shards, timeout)
    }
}

/// Returns `(docs, total_primary_store_bytes, max_primary_shard_store_bytes)` summed across all
/// `expected_shards` primary shards of `index` via the cluster forwarder, bounded by `timeout`.
/// Fails closed if any shard failed or any primary shard is missing from the reply, and bypasses
/// the background-job `STUCK` cache so a failover to a new primary can be queried immediately.
pub(crate) fn primary_shard_stats_with_timeout(
    engine: &SingleNodeEngine,
    index: &str,
    expected_shards: u32,
    timeout: Duration,
) -> Result<(u64, u64, u64), PrimaryStatsError> {
    let path = format!(
        "/{}/_stats/docs,store?level=shards",
        encode_expression(index)
    );
    let unrestricted = SecurityContext::unrestricted();
    let mut request = job_request("GET", path, Vec::new(), &unrestricted);
    request.timeout = timeout;
    let answer = engine.cluster().job_http(None, request).map_err(|err| {
        PrimaryStatsError::Other(QuorixError::ServiceUnavailable {
            reason: format!("rollover stats for [{index}] failed: {err}"),
        })
    })?;
    let body: Value = serde_json::from_slice(&answer.body).unwrap_or(Value::Null);
    if !(200..300).contains(&answer.status) {
        return Err(PrimaryStatsError::Other(QuorixError::ServiceUnavailable {
            reason: format!(
                "rollover stats for [{index}] failed: {}",
                reason_of(answer.status, &body)
            ),
        }));
    }
    parse_primary_shard_stats_typed(&body, index, expected_shards)
}

#[cfg(test)]
fn parse_primary_shard_stats(
    answer: &Value,
    index: &str,
    expected_shards: u32,
) -> quorix_common::QuorixResult<(u64, u64, u64)> {
    parse_primary_shard_stats_typed(answer, index, expected_shards)
        .map_err(PrimaryStatsError::into_error)
}

fn parse_primary_data_stats(
    answer: &Value,
    index: &str,
    expected_shards: u32,
) -> Result<DataStats, PrimaryStatsError> {
    let mut docs = 0u64;
    let mut size_bytes = 0u64;
    let mut max_primary_shard_size_bytes = 0u64;
    let mut segments = 0u64;
    visit_primary_shards(answer, index, expected_shards, |shard, primary| {
        let incomplete = |reason: String| QuorixError::ServiceUnavailable {
            reason: format!("stats for [{index}] are incomplete: {reason}"),
        };
        let d = primary
            .pointer("/docs/count")
            .and_then(Value::as_u64)
            .ok_or_else(|| {
                PrimaryStatsError::Other(incomplete(format!(
                    "missing docs count for primary shard [{shard}]"
                )))
            })?;
        let s = primary
            .pointer("/store/size_in_bytes")
            .and_then(Value::as_u64)
            .ok_or_else(|| {
                PrimaryStatsError::Other(incomplete(format!(
                    "missing store size for primary shard [{shard}]"
                )))
            })?;
        let segs = primary
            .pointer("/segments/count")
            .and_then(Value::as_u64)
            .ok_or_else(|| {
                PrimaryStatsError::Other(incomplete(format!(
                    "missing segments count for primary shard [{shard}]"
                )))
            })?;
        docs = docs.saturating_add(d);
        size_bytes = size_bytes.saturating_add(s);
        max_primary_shard_size_bytes = max_primary_shard_size_bytes.max(s);
        segments = segments.saturating_add(segs);
        Ok(())
    })?;
    Ok(DataStats {
        docs,
        size_bytes,
        max_primary_shard_size_bytes,
        segments,
    })
}

fn parse_primary_shard_stats_typed(
    answer: &Value,
    index: &str,
    expected_shards: u32,
) -> Result<(u64, u64, u64), PrimaryStatsError> {
    let mut docs = 0u64;
    let mut store = 0u64;
    let mut max_shard = 0u64;
    visit_primary_shards(answer, index, expected_shards, |shard, primary| {
        let incomplete = |reason: String| QuorixError::ServiceUnavailable {
            reason: format!("rollover stats for [{index}] are incomplete: {reason}"),
        };
        let d = primary
            .pointer("/docs/count")
            .and_then(Value::as_u64)
            .ok_or_else(|| {
                PrimaryStatsError::Other(incomplete(format!(
                    "missing docs count for primary shard [{shard}]"
                )))
            })?;
        let s = primary
            .pointer("/store/size_in_bytes")
            .and_then(Value::as_u64)
            .ok_or_else(|| {
                PrimaryStatsError::Other(incomplete(format!(
                    "missing store size for primary shard [{shard}]"
                )))
            })?;
        docs = docs.saturating_add(d);
        store = store.saturating_add(s);
        max_shard = max_shard.max(s);
        Ok(())
    })?;
    Ok((docs, store, max_shard))
}

fn visit_primary_shards(
    answer: &Value,
    index: &str,
    expected_shards: u32,
    mut on_primary: impl FnMut(u32, &Value) -> Result<(), PrimaryStatsError>,
) -> Result<(), PrimaryStatsError> {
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
        return Err(PrimaryStatsError::Other(incomplete(format!(
            "{failed} shard(s) failed"
        ))));
    }
    let shards = answer
        .pointer(&format!("/indices/{index}/shards"))
        .and_then(Value::as_object)
        .ok_or_else(|| {
            PrimaryStatsError::MissingPrimary(incomplete("missing shard-level stats".to_owned()))
        })?;
    for shard in 0..expected_shards {
        let key = shard.to_string();
        let copies = shards.get(&key).and_then(Value::as_array).ok_or_else(|| {
            PrimaryStatsError::MissingPrimary(incomplete(format!(
                "missing primary shard [{shard}]"
            )))
        })?;
        let primary = copies
            .iter()
            .find(|copy| copy.pointer("/routing/primary").and_then(Value::as_bool) == Some(true))
            .ok_or_else(|| {
                PrimaryStatsError::MissingPrimary(incomplete(format!(
                    "missing primary shard [{shard}]"
                )))
            })?;
        on_primary(shard, primary)?;
    }
    Ok(())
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

    #[test]
    fn parse_primary_data_stats_sums_primaries_and_picks_max_shard_size() {
        let complete = json!({
            "_shards": {"total": 2, "successful": 2, "failed": 0},
            "indices": {
                "orders": {
                    "shards": {
                        "0": [
                            {"routing": {"primary": false}, "docs": {"count": 99}, "store": {"size_in_bytes": 999}, "segments": {"count": 9}},
                            {"routing": {"primary": true}, "docs": {"count": 10}, "store": {"size_in_bytes": 120}, "segments": {"count": 2}}
                        ],
                        "1": [
                            {"routing": {"primary": true}, "docs": {"count": 5}, "store": {"size_in_bytes": 300}, "segments": {"count": 3}}
                        ]
                    }
                }
            }
        });
        let stats = parse_primary_data_stats(&complete, "orders", 2).expect("complete");
        assert_eq!(stats.docs, 15);
        assert_eq!(stats.size_bytes, 420);
        assert_eq!(stats.max_primary_shard_size_bytes, 300);
        assert_eq!(stats.segments, 5);
    }

    #[test]
    fn data_stats_routes_without_pinning_primary_or_caching_stuck_failures() {
        use crate::cluster_service::{ClusterService, NodeHttpResponse};
        use quorix_common::{
            BoxFuture, ClusterNode, ClusterStateDelta, IndexMapping, IndexSettings, IndexUuid,
        };
        use std::collections::VecDeque;
        use std::sync::Arc;

        struct ScriptedCluster {
            local_id: NodeId,
            targets: Mutex<Vec<Option<NodeId>>>,
            replies: Mutex<VecDeque<Result<NodeHttpResponse, QuorixError>>>,
        }

        impl ClusterService for ScriptedCluster {
            fn is_clustered(&self) -> bool {
                true
            }
            fn local_node_id(&self) -> NodeId {
                self.local_id.clone()
            }
            fn cluster_manager(&self) -> Option<NodeId> {
                Some(self.local_id.clone())
            }
            fn node_http(
                &self,
                _node: &NodeId,
                _request: NodeHttpRequest,
            ) -> BoxFuture<'_, Result<NodeHttpResponse, QuorixError>> {
                Box::pin(std::future::ready(Err(QuorixError::ServiceUnavailable {
                    reason: "unexpected node_http".to_owned(),
                })))
            }
            fn job_http(
                &self,
                node: Option<&NodeId>,
                _request: NodeHttpRequest,
            ) -> Result<NodeHttpResponse, QuorixError> {
                self.targets.lock().unwrap().push(node.cloned());
                self.replies
                    .lock()
                    .unwrap()
                    .pop_front()
                    .expect("scripted reply")
            }
        }

        let mgr: NodeId = "mgr".parse().unwrap();
        let n1: NodeId = "n1".parse().unwrap();
        let n2: NodeId = "n2".parse().unwrap();
        let cluster = Arc::new(ScriptedCluster {
            local_id: mgr.clone(),
            targets: Mutex::new(Vec::new()),
            replies: Mutex::new(VecDeque::new()),
        });
        let engine = SingleNodeEngine::new().expect("engine");
        let store = engine.metadata_store();
        for (id, raft_id, roles) in [
            (&mgr, 1u64, vec!["cluster_manager".to_owned()]),
            (&n1, 2u64, vec!["data".to_owned()]),
            (&n2, 3u64, vec!["data".to_owned()]),
        ] {
            store
                .apply_delta_sync(ClusterStateDelta::NodeJoined {
                    node: ClusterNode {
                        id: id.clone(),
                        raft_id,
                        name: id.as_str().to_owned(),
                        control_addr: "127.0.0.1:1".to_owned(),
                        data_addr: "127.0.0.1:9300".to_owned(),
                        http_addr: "127.0.0.1:9200".to_owned(),
                        roles,
                        attributes: BTreeMap::new(),
                        version: "3.10.1".to_owned(),
                        present: true,
                        placement_version: quorix_common::HISTORY_PLACEMENT_VERSION,
                        process_id: id.as_str().to_owned(),
                    },
                })
                .expect("join");
        }
        let target_idx = "ds-failover-stats";
        store
            .apply_delta_sync(ClusterStateDelta::CreateIndex {
                uuid: IndexUuid::from_bytes([7; 16]),
                name: target_idx.to_owned(),
                settings: IndexSettings {
                    number_of_shards: 1,
                    number_of_replicas: 1,
                    ..IndexSettings::default()
                },
                mapping: IndexMapping::default(),
                shards: Vec::new(),
                primary_terms: Vec::new(),
            })
            .expect("create");
        engine.set_cluster(Arc::clone(&cluster) as Arc<dyn ClusterService>);

        // First call fails as if the old primary just went down.
        cluster
            .replies
            .lock()
            .unwrap()
            .push_back(Err(QuorixError::ServiceUnavailable {
                reason: "primary moved".to_owned(),
            }));
        assert!(data_stats(&engine, target_idx).is_none());

        // Immediate retry must NOT be suppressed by the 30s STUCK cache and must still pass None.
        let body = serde_json::json!({
            "_shards": {"total": 1, "successful": 1, "failed": 0},
            "indices": {
                target_idx: {
                    "shards": {
                        "0": [
                            {"routing": {"primary": true}, "docs": {"count": 4}, "store": {"size_in_bytes": 512}, "segments": {"count": 2}}
                        ]
                    }
                }
            }
        });
        cluster
            .replies
            .lock()
            .unwrap()
            .push_back(Ok(NodeHttpResponse {
                status: 200,
                headers: Vec::new(),
                body: serde_json::to_vec(&body).unwrap().into(),
            }));
        let stats = data_stats(&engine, target_idx).expect("retry succeeds immediately");
        assert_eq!(stats.docs, 4);
        assert_eq!(stats.size_bytes, 512);
        assert_eq!(stats.max_primary_shard_size_bytes, 512);
        assert_eq!(stats.segments, 2);
        assert_eq!(*cluster.targets.lock().unwrap(), vec![None, None]);
    }
}
