//! Cross-cluster `scroll`, `point_in_time` (PIT), and `collapse` `inner_hits` execution over
//! HTTP(S), reusing [`crate::cross_cursor::CrossId`] and [`crate::remote_search::Contexts`].

use std::collections::{BTreeMap, VecDeque};
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::AtomicUsize;
use std::time::{Duration, Instant};

use quorix_cluster::RemoteClusterConfig;
use quorix_common::{QuorixError, QuorixResult, SecurityContext};
use serde_json::{Map, Value, json};
use tokio::sync::{Mutex, Semaphore};
use tokio::task::JoinSet;

use super::merge::{
    SortKey, TotalHits, compare_hits, merge_search_with_collapse, merge_shard_counts, merge_total,
    normalize_f64, prefix_search_response, prepare_aggs_for_merge, sort_keys,
    validate_aggs_mergeable, window_of,
};
use super::{
    RemoteTarget, STRIPPED_FORWARD_PARAMS, authorize_remote_targets, call_remote_json,
    call_remote_json_for_cursor, clusters_json, empty_search_response, encode_query_params,
    encode_remote_patterns, illegal, refuse_minimize_roundtrips_false, resolve_timeouts, typed,
};
use crate::core_handler::steps::{build_collapse_inner_body, inner_searches};
use crate::core_handler::validate_search_options;
use crate::cross_cursor::{CrossId, MIN_NODE_LIMIT, MIN_REMOTE_LIMIT, RemoteContext};
use crate::engine::SingleNodeEngine;
use crate::keep_alive_limit::{check_pit_keep_alive, check_scroll_keep_alive};
use crate::remote_search::ContextOwner;
use crate::search_dsl::{CollapseSpec, parse_search_request_with_limit};

/// Default concurrency limit for `collapse.inner_hits` group expansion when
/// `max_concurrent_group_searches` is omitted (matching OpenSearch `MultiSearchRequest`).
const DEFAULT_MAX_CONCURRENT_GROUP_SEARCHES: usize = 10;

/// Query parameters propagated to `collapse.inner_hits` group searches.
const GROUP_PARAMS: &[&str] = &[
    "ignore_unavailable",
    "allow_no_indices",
    "expand_wildcards",
    "routing",
    "preference",
    "allow_partial_search_results",
];

/// Query parameters propagated to `POST /{index}/_search/point_in_time`.
const CREATE_PIT_PARAMS: &[&str] = &[
    "keep_alive",
    "allow_partial_pit_creation",
    "ignore_unavailable",
    "allow_no_indices",
    "expand_wildcards",
    "routing",
    "preference",
];

/// Boxed future helper for reusable local closures.
pub type LocalFuture = Pin<Box<dyn Future<Output = QuorixResult<Vec<u8>>> + Send>>;

/// Boxed cleanup callback for releasing a local cursor ID on error or cancellation.
pub type LocalClearFn =
    Arc<dyn Fn(String) -> Pin<Box<dyn Future<Output = ()> + Send>> + Send + Sync>;

/// Largest integer represented exactly by IEEE 754 `f64` (`2^53`), so JSON clients in JavaScript
/// never round interleaved `_shard_doc` values.
const MAX_SAFE_JSON_INT: i64 = 1i64 << 53;

#[derive(Debug, Clone, Copy)]
struct ShardDocSortInfo {
    pos: usize,
    desc: bool,
}

fn shard_doc_sort_info(body: &Value) -> Option<ShardDocSortInfo> {
    let entries: Vec<&Value> = match body.get("sort") {
        Some(Value::Array(list)) => list.iter().collect(),
        Some(other) => vec![other],
        None => Vec::new(),
    };
    for (pos, entry) in entries.iter().enumerate() {
        let (name, options) = match entry {
            Value::String(name) => (name.as_str(), None),
            Value::Object(map) => match map.iter().next() {
                Some((name, options)) => (name.as_str(), Some(options)),
                None => continue,
            },
            _ => continue,
        };
        if name == "_shard_doc" {
            let order = match options {
                Some(Value::String(order)) => Some(order.as_str()),
                Some(Value::Object(inner)) => inner.get("order").and_then(Value::as_str),
                _ => None,
            };
            let desc = order.is_some_and(|o| o.eq_ignore_ascii_case("desc"));
            return Some(ShardDocSortInfo { pos, desc });
        }
    }
    None
}

/// Interleaves per-cluster `_shard_doc` values as `raw * total_clusters + slot`, keeping every
/// returned value unique and exact in IEEE 754 `f64` (`<= 2^53`).
fn pack_shard_doc(slot: usize, total_clusters: usize, raw: i64) -> QuorixResult<i64> {
    if total_clusters == 0 || slot >= total_clusters {
        return Err(illegal(format!(
            "invalid cluster slot [{slot}] for [{total_clusters}] clusters"
        )));
    }
    if raw < 0 {
        return Err(illegal(format!(
            "_shard_doc value [{raw}] cannot be negative"
        )));
    }
    let packed = i128::from(raw)
        .checked_mul(total_clusters as i128)
        .and_then(|v| v.checked_add(slot as i128))
        .ok_or_else(|| illegal("_shard_doc value overflows integer range"))?;
    if packed > i128::from(MAX_SAFE_JSON_INT) {
        return Err(illegal(format!(
            "_shard_doc value [{raw}] across [{total_clusters}] clusters exceeds the safe JSON integer limit (2^53)"
        )));
    }
    i64::try_from(packed).map_err(|_| illegal("_shard_doc value overflows i64"))
}

/// Computes the per-cluster `search_after` value for an interleaved cursor `c`:
/// - ASC (`raw_j * N + j > c`): `floor((c - j) / N)`
/// - DESC (`raw_j * N + j < c`): `ceil((c - j) / N)`
fn unpack_shard_doc_cursor(
    packed: i64,
    total_clusters: usize,
    slot: usize,
    desc: bool,
) -> QuorixResult<i64> {
    if !(0..=MAX_SAFE_JSON_INT).contains(&packed) {
        return Err(illegal(format!(
            "invalid _shard_doc search_after value [{packed}]"
        )));
    }
    let diff = i128::from(packed) - slot as i128;
    let n = total_clusters as i128;
    let raw = if desc {
        if diff >= 0 {
            (diff + n - 1) / n
        } else {
            diff / n
        }
    } else {
        diff.div_euclid(n)
    };
    i64::try_from(raw).map_err(|_| illegal("unpacked _shard_doc value overflows i64"))
}

/// Rewrites `search_after[sd.pos]` for cluster `slot` using interleaving. Every cluster is always
/// queried so `hits.total`, `_shards`, `_clusters`, and `skip_unavailable` recovery stay accurate.
fn rewrite_search_after_for_cluster(
    body: &mut Value,
    sd: ShardDocSortInfo,
    slot: usize,
    total_clusters: usize,
) -> QuorixResult<()> {
    let Some(packed) = body
        .get("search_after")
        .and_then(Value::as_array)
        .and_then(|arr| arr.get(sd.pos))
        .cloned()
    else {
        return Ok(());
    };
    let packed_i64 = packed
        .as_i64()
        .ok_or_else(|| illegal("search_after _shard_doc value must be an i64"))?;
    let raw = unpack_shard_doc_cursor(packed_i64, total_clusters, slot, sd.desc)?;
    if let Some(arr) = body.get_mut("search_after").and_then(Value::as_array_mut) {
        arr[sd.pos] = json!(raw);
    }
    Ok(())
}

fn rewrite_response_shard_doc(
    slot: usize,
    total_clusters: usize,
    sd: ShardDocSortInfo,
    val: &mut Value,
) -> QuorixResult<()> {
    let Some(hits) = val.pointer_mut("/hits/hits").and_then(Value::as_array_mut) else {
        return Ok(());
    };
    for hit in hits {
        let Some(sort_arr) = hit.get_mut("sort").and_then(Value::as_array_mut) else {
            continue;
        };
        if let Some(raw) = sort_arr.get(sd.pos).and_then(Value::as_i64) {
            sort_arr[sd.pos] = json!(pack_shard_doc(slot, total_clusters, raw)?);
        }
    }
    Ok(())
}

/// One stream participating in a multi-cluster HTTP scroll lookahead buffer or secured
/// single-remote passthrough scroll.
#[derive(Debug)]
pub struct ScrollStream {
    is_local: bool,
    alias: String,
    patterns: Vec<String>,
    scroll_id: Option<String>,
    skip_unavailable: bool,
    shards: u64,
    buffer: VecDeque<Value>,
    exhausted: bool,
    failed: bool,
}

/// Coordinator-held lookahead buffer for a multi-cluster scroll over HTTP(S), or owner-bound
/// state for a single-remote passthrough scroll when security is enforced.
#[derive(Debug)]
pub struct RemoteScrollState {
    passthrough: bool,
    parts: Vec<ScrollStream>,
    sort_keys: Vec<SortKey>,
    size: usize,
    total_hits: Value,
    max_score: Option<f64>,
    shards_total: u64,
    shards_skipped: u64,
    shards_failed: u64,
    failures: Vec<Value>,
    keep_alive: String,
    timeout: Duration,
}

/// Coordinator-held owner record for a cross-cluster or remote-only PIT when security is enforced,
/// or mixed-PIT tracking record when security is disabled.
#[derive(Debug, Clone)]
pub struct RemotePitState {
    client_id: String,
    remotes: Vec<RemoteContext>,
    local_id: Option<String>,
    local_expr: Option<String>,
    local_shards: u64,
    total_clusters: u64,
    skipped_clusters: u64,
    keep_alive: Duration,
}

impl RemotePitState {
    /// Returns the client-facing mixed/cross-cluster `pit_id`.
    #[must_use]
    pub fn client_id(&self) -> &str {
        &self.client_id
    }

    /// Returns the local PIT ID backing this record, if this PIT includes local indices.
    #[must_use]
    pub fn local_id(&self) -> Option<&str> {
        self.local_id.as_deref()
    }

    /// Returns all remote `(alias, pit_id)` pairs stored in this record.
    #[must_use]
    pub fn open_remote_ids(&self) -> Vec<(String, String)> {
        self.remotes
            .iter()
            .map(|r| (r.a.clone(), r.c.clone()))
            .collect()
    }
}

impl RemoteScrollState {
    /// Returns all currently open remote `(alias, scroll_id)` pairs held by this buffer.
    #[must_use]
    pub fn open_remote_ids(&self) -> Vec<(String, String)> {
        self.parts
            .iter()
            .filter(|p| !p.is_local)
            .filter_map(|p| Some((p.alias.clone(), p.scroll_id.clone()?)))
            .collect()
    }

    /// Returns the currently open local scroll ID held by this buffer, if any.
    #[must_use]
    pub fn open_local_id(&self) -> Option<String> {
        self.parts
            .iter()
            .find(|p| p.is_local)
            .and_then(|p| p.scroll_id.clone())
    }
}

#[derive(Debug, Clone, Copy)]
enum CursorKind {
    Scroll,
    Pit,
}

/// Drop guard that frees remote and local cursor contexts if a request fails or is cancelled
/// before ownership transfers to the caller or buffer registry.
struct CleanupGuard {
    engine: Arc<SingleNodeEngine>,
    kind: CursorKind,
    sec: SecurityContext,
    remotes: Arc<std::sync::Mutex<Vec<(String, String)>>>,
    local: Option<String>,
    local_clear: Option<LocalClearFn>,
    disarmed: bool,
}

impl CleanupGuard {
    fn new(
        engine: Arc<SingleNodeEngine>,
        kind: CursorKind,
        sec: SecurityContext,
        local_clear: Option<LocalClearFn>,
    ) -> Self {
        Self {
            engine,
            kind,
            sec,
            remotes: Arc::new(std::sync::Mutex::new(Vec::new())),
            local: None,
            local_clear,
            disarmed: false,
        }
    }

    fn remotes_handle(&self) -> Arc<std::sync::Mutex<Vec<(String, String)>>> {
        Arc::clone(&self.remotes)
    }

    fn record_local(&mut self, id: String) {
        self.local = Some(id);
    }

    fn disarm(&mut self) {
        self.disarmed = true;
    }

    fn take_remotes(&self) -> Vec<(String, String)> {
        self.remotes
            .lock()
            .map(|mut v| std::mem::take(&mut *v))
            .unwrap_or_default()
    }

    async fn cleanup_now(&mut self) {
        self.disarmed = true;
        let remotes = self.take_remotes();
        let local = self.local.take();
        let clear = self.local_clear.clone();
        cleanup_contexts(&self.engine, self.kind, &self.sec, remotes, local, clear).await;
    }
}

impl Drop for CleanupGuard {
    fn drop(&mut self) {
        if self.disarmed {
            return;
        }
        let remotes = self.take_remotes();
        let local = self.local.take();
        if remotes.is_empty() && local.is_none() {
            return;
        }
        let engine = Arc::clone(&self.engine);
        let kind = self.kind;
        let sec = self.sec.clone();
        let clear = self.local_clear.clone();
        if let Ok(handle) = tokio::runtime::Handle::try_current() {
            handle.spawn(async move {
                cleanup_contexts(&engine, kind, &sec, remotes, local, clear).await;
            });
        }
    }
}

async fn cleanup_contexts(
    engine: &Arc<SingleNodeEngine>,
    kind: CursorKind,
    sec: &SecurityContext,
    remotes: Vec<(String, String)>,
    local: Option<String>,
    local_clear: Option<LocalClearFn>,
) {
    let mut set = JoinSet::new();
    for (alias, id) in remotes {
        let eng = Arc::clone(engine);
        set.spawn(async move {
            let Some(cfg) = eng.remote_clusters().get(&alias) else {
                return;
            };
            let _ = delete_one_remote(&eng, &cfg, kind, &id).await;
        });
    }
    if let Some(local_id) = local {
        if let Some(clear) = local_clear {
            clear(local_id).await;
        } else {
            match kind {
                CursorKind::Scroll => {
                    let _ = engine.clear_scroll_ids(&[local_id], sec);
                }
                CursorKind::Pit => {
                    let _ = engine.delete_pit_ids(&[local_id], sec);
                }
            }
        }
    }
    while set.join_next().await.is_some() {}
}

async fn delete_one_remote(
    engine: &Arc<SingleNodeEngine>,
    cfg: &RemoteClusterConfig,
    kind: CursorKind,
    cursor_id: &str,
) -> Result<(bool, u64, bool), super::RemoteHttpError> {
    let (path, key) = match kind {
        CursorKind::Scroll => ("/_search/scroll", "scroll_id"),
        CursorKind::Pit => ("/_search/point_in_time", "pit_id"),
    };
    let payload = json!({ key: [cursor_id] });
    let bytes = serde_json::to_vec(&payload).unwrap_or_default();
    let (connect_timeout, socket_timeout) = resolve_timeouts(engine, &BTreeMap::new(), None, cfg);
    let budget = AtomicUsize::new(engine.remote_cluster_runtime().max_response_bytes());
    match call_remote_json_for_cursor(
        engine.remote_clusters(),
        engine.remote_cluster_runtime(),
        cfg,
        "DELETE",
        path,
        Some(&bytes),
        connect_timeout,
        socket_timeout,
        &budget,
    )
    .await
    {
        Ok(val) => match kind {
            CursorKind::Scroll => Ok((
                val.get("succeeded")
                    .and_then(Value::as_bool)
                    .unwrap_or(true),
                val.get("num_freed").and_then(Value::as_u64).unwrap_or(0),
                false,
            )),
            CursorKind::Pit => {
                let ok = val
                    .get("pits")
                    .and_then(Value::as_array)
                    .and_then(|list| list.first())
                    .and_then(|p| p.get("successful"))
                    .and_then(Value::as_bool)
                    .unwrap_or(true);
                Ok((ok, u64::from(ok), false))
            }
        },
        Err(err) if err.is_not_found() => Ok((true, 0, true)),
        Err(err) => Err(err),
    }
}

/// Closes all remote scroll IDs owned by drained `RemoteScrollState` entries (used by
/// `DELETE /_search/scroll/_all`).
pub async fn close_drained_scroll_states(
    engine: &Arc<SingleNodeEngine>,
    states: Vec<Arc<Mutex<RemoteScrollState>>>,
) -> (bool, u64) {
    let mut succeeded = true;
    let mut freed = 0u64;
    for state in states {
        let mut guard = state.lock().await;
        let remotes: Vec<(String, String)> = guard
            .parts
            .iter_mut()
            .filter(|p| !p.is_local)
            .filter_map(|p| Some((p.alias.clone(), p.scroll_id.take()?)))
            .collect();
        drop(guard);
        for (alias, id) in remotes {
            if let Some(cfg) = engine.remote_clusters().get(&alias) {
                match delete_one_remote(engine, &cfg, CursorKind::Scroll, &id).await {
                    Ok((ok, n, _)) => {
                        succeeded &= ok;
                        freed = freed.saturating_add(n);
                    }
                    Err(_) => succeeded = false,
                }
            } else {
                succeeded = false;
            }
        }
    }
    (succeeded, freed)
}

/// Closes all remote PIT IDs owned by drained `RemotePitState` entries (used by
/// `DELETE /_search/point_in_time/_all`).
pub async fn close_drained_pit_states(
    engine: &Arc<SingleNodeEngine>,
    states: Vec<RemotePitState>,
) -> Vec<Value> {
    let mut out = Vec::new();
    for state in states {
        let mut ok = true;
        for (alias, id) in state.open_remote_ids() {
            if let Some(cfg) = engine.remote_clusters().get(&alias) {
                match delete_one_remote(engine, &cfg, CursorKind::Pit, &id).await {
                    Ok((part_ok, _, _)) => ok &= part_ok,
                    Err(_) => ok = false,
                }
            } else {
                ok = false;
            }
        }
        if let Some(local_id) = state.local_id
            && !crate::cross_cursor::is_cross(&local_id)
            && !crate::cross_cursor::has_node_prefix(&local_id)
        {
            let sec = SecurityContext::unrestricted();
            ok &= engine
                .delete_pit_ids(&[local_id], &sec)
                .is_ok_and(|res| res.pits.iter().all(|p| p.successful));
        }
        out.push(json!({ "pit_id": state.client_id, "successful": ok }));
    }
    out
}

#[derive(Debug)]
struct ZeroRanker;

impl quorix_query::sltr::Ranker for ZeroRanker {
    fn score(&self, _features: &[f32]) -> f32 {
        0.0
    }
}

struct SyntaxOnlySltrResolver;

impl quorix_query::sltr::SltrResolver for SyntaxOnlySltrResolver {
    fn resolve(
        &self,
        _request: &quorix_query::sltr::SltrRequest,
    ) -> QuorixResult<quorix_query::sltr::SltrModel> {
        Ok(quorix_query::sltr::SltrModel {
            features: Vec::new(),
            ranker: Arc::new(ZeroRanker),
        })
    }
}

pub(super) struct ValidatedCollapse {
    pub(super) spec: CollapseSpec,
    pub(super) inner_defs: Vec<(String, Map<String, Value>)>,
}

/// Parses and validates a search request against OpenSearch scroll, PIT, collapse, and slice
/// constraints before contacting any remote cluster.
pub(super) fn validate_remote_search_body(
    engine: &SingleNodeEngine,
    expr: Option<&str>,
    body: &[u8],
    parsed_body: &Value,
    params: &BTreeMap<String, String>,
    _total_clusters: usize,
) -> QuorixResult<Option<ValidatedCollapse>> {
    let parsed = quorix_query::sltr::scoped(Some(Arc::new(SyntaxOnlySltrResolver)), || {
        parse_search_request_with_limit(body, params, engine.bool_max_clause_count())
    })?;
    validate_search_options(&parsed, expr, params)?;
    if let Some(ka) = params.get("scroll") {
        check_scroll_keep_alive(engine, ka)?;
    }
    if let Some(ka) = parsed
        .request
        .pit
        .as_ref()
        .and_then(|p| p.keep_alive.as_deref())
    {
        check_pit_keep_alive(engine, ka)?;
    }
    let collapse = if let Some(spec) = parsed.collapse {
        let raw_map = parsed_body
            .as_object()
            .ok_or_else(|| QuorixError::Parsing {
                reason: "search body must be a JSON object".to_owned(),
                line: None,
                col: None,
                caused_by: None,
            })?;
        let inner_defs = inner_searches(raw_map)
            .ok_or_else(|| QuorixError::Parsing {
                reason: "Failed to parse [inner_hits] for [collapse]: each entry must be an object with a [name]".to_owned(),
                line: None,
                col: None,
                caused_by: None,
            })?
            .into_iter()
            .map(|inner| (inner.name, inner.body))
            .collect();
        Some(ValidatedCollapse { spec, inner_defs })
    } else {
        None
    };
    Ok(collapse)
}

/// Checks `scroll` / `pit` context-id decoding bounds using the live remote registry size.
pub(super) fn decode_remote_cursor(engine: &SingleNodeEngine, id: &str) -> Option<CrossId> {
    let max_remotes = engine.remote_clusters().list().len().max(MIN_REMOTE_LIMIT);
    CrossId::decode_with_remotes(id, MIN_NODE_LIMIT, max_remotes)
}

fn context_missing(id: &str) -> QuorixError {
    QuorixError::ResourceNotFound {
        resource_type: "search_context".to_owned(),
        resource_id: id.to_owned(),
        reason: format!("No search context found for id [{id}]"),
    }
}

fn parse_keep_alive_duration(raw: &str) -> QuorixResult<Duration> {
    let value = crate::async_search::parse_time_value(raw, "scroll")?;
    let millis = u64::try_from(value.millis()).unwrap_or(u64::MAX);
    if millis == 0 {
        return Err(illegal(format!(
            "keep_alive [{raw}] must be a positive duration"
        )));
    }
    Ok(Duration::from_millis(millis))
}

fn owner_for(sec: &SecurityContext) -> ContextOwner<'_> {
    ContextOwner {
        user: &sec.principal.username,
        tenant: &sec.tenant,
        security_epoch: sec.security_epoch,
        node: "",
    }
}

fn check_remote_scroll_limit(engine: &SingleNodeEngine) -> QuorixResult<()> {
    remote_scroll_contexts(engine).sweep(Instant::now());
    let max_open = engine.search_contexts().max_open_scroll_contexts();
    let active = engine
        .search_contexts()
        .active_scroll_count()
        .saturating_add(remote_scroll_contexts(engine).len());
    if active >= max_open {
        return Err(QuorixError::RejectedExecution {
            reason: format!(
                "Trying to create too many scroll contexts. Must be less than or equal to: [{max_open}]. This limit can be set by changing the [search.max_open_scroll_context] setting."
            ),
        });
    }
    Ok(())
}

fn check_remote_pit_limit(engine: &SingleNodeEngine) -> QuorixResult<()> {
    remote_pit_contexts(engine).sweep(Instant::now());
    let max_open = engine.search_contexts().max_pit_contexts();
    let active = engine
        .search_contexts()
        .active_pit_count()
        .saturating_add(remote_pit_contexts(engine).len());
    if active >= max_open {
        return Err(QuorixError::RejectedExecution {
            reason: format!(
                "Trying to create too many point in time contexts. Must be less than or equal to: [{max_open}]."
            ),
        });
    }
    Ok(())
}

fn check_secure_cursor_shape(engine: &SingleNodeEngine, cursor: &CrossId) -> QuorixResult<()> {
    if engine.is_security_enforced() && (!cursor.r.is_empty() || cursor.cb.is_none()) {
        return Err(QuorixError::Forbidden {
            reason: "No user in reader context".to_owned(),
        });
    }
    Ok(())
}

fn remote_targets_from_streams(
    engine: &SingleNodeEngine,
    parts: &[ScrollStream],
) -> QuorixResult<Vec<RemoteTarget>> {
    let mut targets = Vec::with_capacity(parts.len());
    for part in parts {
        if part.is_local {
            continue;
        }
        let cfg = engine.remote_clusters().get(&part.alias).ok_or_else(|| {
            illegal(format!(
                "no remote cluster configured with alias [{}]",
                part.alias
            ))
        })?;
        let patterns = if part.patterns.is_empty() {
            vec!["*".to_owned()]
        } else {
            part.patterns.clone()
        };
        targets.push(RemoteTarget {
            config: cfg,
            patterns,
        });
    }
    Ok(targets)
}

/// Resolves remote targets for close/delete operations, separating still-configured aliases from
/// aliases removed after the cursor was opened so reachable contexts are still closed.
fn resolve_targets_for_close(
    engine: &SingleNodeEngine,
    entries: impl IntoIterator<Item = (String, Vec<String>)>,
) -> (Vec<RemoteTarget>, Vec<(String, Vec<String>)>) {
    let mut configured = Vec::new();
    let mut missing = Vec::new();
    for (alias, patterns) in entries {
        let patterns = if patterns.is_empty() {
            vec!["*".to_owned()]
        } else {
            patterns
        };
        match engine.remote_clusters().get(&alias) {
            Some(cfg) => configured.push(RemoteTarget {
                config: cfg,
                patterns,
            }),
            None => missing.push((alias, patterns)),
        }
    }
    (configured, missing)
}

fn authorize_missing_remote_targets(
    sec: &SecurityContext,
    action: &str,
    missing: &[(String, Vec<String>)],
) -> QuorixResult<()> {
    if sec.access.is_none() {
        return Ok(());
    }
    for (alias, patterns) in missing {
        for pattern in patterns {
            if pattern.starts_with('-') {
                continue;
            }
            let full = format!("{alias}:{pattern}");
            sec.check_index(action, &[full.as_str()])?;
        }
    }
    Ok(())
}

fn remote_targets_from_contexts(
    engine: &SingleNodeEngine,
    contexts: &[RemoteContext],
) -> QuorixResult<Vec<RemoteTarget>> {
    let mut targets = Vec::with_capacity(contexts.len());
    for rc in contexts {
        let cfg = engine.remote_clusters().get(&rc.a).ok_or_else(|| {
            illegal(format!(
                "no remote cluster configured with alias [{}]",
                rc.a
            ))
        })?;
        let patterns = if rc.i.is_empty() {
            vec!["*".to_owned()]
        } else {
            rc.i.clone()
        };
        targets.push(RemoteTarget {
            config: cfg,
            patterns,
        });
    }
    Ok(targets)
}

fn shard_failure_json(alias: &str, err: &QuorixError) -> Value {
    json!({
        "shard": 0,
        "index": format!("{alias}:*"),
        "node": alias,
        "reason": {
            "type": err.error_type(),
            "reason": err.to_string(),
        }
    })
}

fn hits_of(val: &Value) -> Vec<Value> {
    val.pointer("/hits/hits")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default()
}

fn count_shards_total(val: &Value) -> u64 {
    val.pointer("/_shards/total")
        .and_then(Value::as_u64)
        .unwrap_or(0)
}

fn parse_total_hits_value(answers: &[Value], track: TotalHits) -> Value {
    merge_total(answers, track).unwrap_or_else(|| json!({"value": 0, "relation": "eq"}))
}

/// Executes page 1 of a scroll search across local and/or remote clusters, storing a bounded
/// k-way merge buffer in `remote_scroll_contexts(engine)` when more than one cluster participates.
#[allow(clippy::too_many_arguments)]
pub(super) async fn execute_initial_scroll<F, Fut>(
    engine: &Arc<SingleNodeEngine>,
    split: &super::SplitTargets,
    parsed_body: Value,
    params: &BTreeMap<String, String>,
    sec: &SecurityContext,
    coordinator_node: Option<&str>,
    local_fn: F,
    local_clear: Option<LocalClearFn>,
) -> QuorixResult<Vec<u8>>
where
    F: FnOnce(Option<String>, Vec<u8>, BTreeMap<String, String>) -> Fut,
    Fut: Future<Output = QuorixResult<Vec<u8>>>,
{
    let keep_alive = params.get("scroll").cloned().unwrap_or_default();
    let keep_dur = parse_keep_alive_duration(&keep_alive)?;
    let total_clusters = split.remotes.len() + usize::from(split.has_local);
    let security_on = engine.is_security_enforced();
    if total_clusters > 1 || security_on {
        check_remote_scroll_limit(engine)?;
    }

    let original_query = encode_query_params(params, &[]);
    let window = window_of(&original_query, &parsed_body);
    let mut forward_body = parsed_body.clone();
    if total_clusters > 1
        && let Some(agg_spec) = parsed_body
            .get("aggs")
            .or_else(|| parsed_body.get("aggregations"))
    {
        validate_aggs_mergeable(agg_spec, "remote clusters").map_err(illegal)?;
        if let Some(obj) = forward_body.as_object_mut() {
            for key in ["aggs", "aggregations"] {
                if let Some(spec) = obj.get_mut(key) {
                    prepare_aggs_for_merge(spec);
                }
            }
        }
    }
    let mut forward_params = params.clone();
    for drop in STRIPPED_FORWARD_PARAMS {
        forward_params.remove(*drop);
    }
    let forward_bytes = serde_json::to_vec(&forward_body).map_err(|err| QuorixError::Internal {
        reason: format!("failed to serialize scroll request: {err}"),
        caused_by: None,
    })?;
    let forward_query = encode_query_params(&forward_params, &[]);

    let mut guard = CleanupGuard::new(
        Arc::clone(engine),
        CursorKind::Scroll,
        sec.clone(),
        local_clear,
    );

    let byte_budget = Arc::new(AtomicUsize::new(
        engine.remote_cluster_runtime().max_response_bytes(),
    ));
    let mut remote_set = JoinSet::new();
    for (pos, target) in split.remotes.iter().cloned().enumerate() {
        let eng = Arc::clone(engine);
        let req_bytes = forward_bytes.clone();
        let req_query = forward_query.clone();
        let req_params = forward_params.clone();
        let req_body = parsed_body.clone();
        let budget = Arc::clone(&byte_budget);
        let remotes_rec = guard.remotes_handle();
        remote_set.spawn(async move {
            let (connect_timeout, socket_timeout) =
                resolve_timeouts(&eng, &req_params, Some(&req_body), &target.config);
            let mut path = format!("/{}/_search", encode_remote_patterns(&target.patterns));
            if !req_query.is_empty() {
                path.push('?');
                path.push_str(&req_query);
            }
            let res = call_remote_json_for_cursor(
                eng.remote_clusters(),
                eng.remote_cluster_runtime(),
                &target.config,
                "POST",
                &path,
                Some(&req_bytes),
                connect_timeout,
                socket_timeout,
                &budget,
            )
            .await;
            if let Ok(ref val) = res
                && let Some(id) = val.get("_scroll_id").and_then(Value::as_str)
                && let Ok(mut list) = remotes_rec.lock()
            {
                list.push((target.config.alias.clone(), id.to_owned()));
            }
            (pos, target, res)
        });
    }

    let local_res = if split.has_local {
        let res = local_fn(
            split.local_expr.clone(),
            forward_bytes.clone(),
            forward_params.clone(),
        )
        .await;
        match res {
            Ok(bytes) => {
                let val: Value =
                    serde_json::from_slice(&bytes).map_err(|err| QuorixError::Internal {
                        reason: format!("failed to parse local scroll response: {err}"),
                        caused_by: None,
                    })?;
                if let Some(id) = val.get("_scroll_id").and_then(Value::as_str) {
                    guard.record_local(id.to_owned());
                }
                Some(Ok(val))
            }
            Err(err) => Some(Err(err)),
        }
    } else {
        None
    };

    let mut remote_results: Vec<Option<(RemoteTarget, Result<Value, super::RemoteHttpError>)>> =
        (0..split.remotes.len()).map(|_| None).collect();
    while let Some(joined) = remote_set.join_next().await {
        let (pos, target, res) = joined.map_err(|err| QuorixError::Internal {
            reason: format!("remote scroll task failed: {err}"),
            caused_by: None,
        })?;
        remote_results[pos] = Some((target, res));
    }

    let mut first_err: Option<QuorixError> = None;
    let mut local_val: Option<Value> = None;
    if let Some(res) = local_res {
        match res {
            Ok(val) => local_val = Some(val),
            Err(err) => first_err = Some(err),
        }
    }

    let mut remote_answers: Vec<(RemoteTarget, Value)> = Vec::new();
    let mut skipped_clusters = 0usize;
    if first_err.is_none() {
        for slot in remote_results.into_iter().flatten() {
            let (target, res) = slot;
            match res {
                Ok(mut val) => {
                    prefix_search_response(&target.config.alias, &mut val);
                    remote_answers.push((target, val));
                }
                Err(err) if target.config.skip_unavailable && err.is_unavailable() => {
                    skipped_clusters += 1;
                }
                Err(err) => {
                    first_err = Some(err.into_error());
                    break;
                }
            }
        }
    }
    if let Some(err) = first_err {
        guard.cleanup_now().await;
        return Err(err);
    }

    let clusters = clusters_json(
        total_clusters,
        total_clusters.saturating_sub(skipped_clusters),
        skipped_clusters,
    );

    if local_val.is_none() && remote_answers.is_empty() {
        guard.cleanup_now().await;
        let empty = empty_search_response(total_clusters, skipped_clusters, None);
        return serde_json::to_vec(&empty).map_err(|err| QuorixError::Internal {
            reason: format!("failed to serialize empty scroll response: {err}"),
            caused_by: None,
        });
    }

    // Single remote cluster passthrough (no local buffer required when security is off).
    if total_clusters == 1
        && local_val.is_none()
        && let Some((target, mut val)) = remote_answers.pop()
    {
        let remote_id = val
            .get("_scroll_id")
            .and_then(Value::as_str)
            .ok_or_else(|| {
                typed(
                    502,
                    "remote_cluster_exception",
                    format!(
                        "remote cluster [{}] did not return a _scroll_id",
                        target.config.alias
                    ),
                )
            })?
            .to_owned();
        let shards = count_shards_total(&val);
        let client_id = if security_on {
            let default_timeout = engine
                .default_search_timeout()
                .unwrap_or(super::DEFAULT_TIMEOUT);
            let state = Arc::new(Mutex::new(RemoteScrollState {
                passthrough: true,
                parts: vec![ScrollStream {
                    is_local: false,
                    alias: target.config.alias.clone(),
                    patterns: target.patterns,
                    scroll_id: Some(remote_id),
                    skip_unavailable: target.config.skip_unavailable,
                    shards,
                    buffer: VecDeque::new(),
                    exhausted: false,
                    failed: false,
                }],
                sort_keys: Vec::new(),
                size: 0,
                total_hits: Value::Null,
                max_score: None,
                shards_total: shards,
                shards_skipped: 0,
                shards_failed: 0,
                failures: Vec::new(),
                keep_alive: keep_alive.clone(),
                timeout: default_timeout,
            }));
            let max_open = engine.search_contexts().max_open_scroll_contexts();
            let already_open = engine.search_contexts().active_scroll_count();
            let cb = match remote_scroll_contexts(engine).open_with_limit(
                owner_for(sec),
                keep_dur,
                Instant::now(),
                already_open,
                max_open,
                |limit| {
                    format!(
                        "Trying to create too many scroll contexts. Must be less than or equal to: [{limit}]. This limit can be set by changing the [search.max_open_scroll_context] setting."
                    )
                },
                state,
            ) {
                Ok(id) => id,
                Err(err) => {
                    guard.cleanup_now().await;
                    return Err(err);
                }
            };
            CrossId {
                cn: coordinator_node.map(str::to_owned),
                cb: Some(cb),
                ..CrossId::default()
            }
            .encode()
        } else {
            CrossId {
                r: vec![RemoteContext {
                    a: target.config.alias.clone(),
                    c: remote_id,
                    i: target.patterns,
                    s: shards,
                }],
                tc: 1,
                sc: 0,
                ..CrossId::default()
            }
            .encode()
        };
        if let Some(obj) = val.as_object_mut() {
            obj.insert("_scroll_id".to_owned(), json!(client_id));
            obj.insert("_clusters".to_owned(), clusters);
        }
        guard.disarm();
        return serde_json::to_vec(&val).map_err(|err| QuorixError::Internal {
            reason: format!("failed to serialize remote scroll response: {err}"),
            caused_by: None,
        });
    }

    // Multi-cluster scroll (or mixed local+remote): build bounded k-way lookahead buffer.
    let mut parts = Vec::with_capacity(usize::from(local_val.is_some()) + remote_answers.len());
    let mut all_answers =
        Vec::with_capacity(usize::from(local_val.is_some()) + remote_answers.len());
    let mut remote_contexts = Vec::with_capacity(remote_answers.len());
    let mut local_ctx_id: Option<String> = None;
    let mut local_shards = 0u64;

    if let Some(val) = local_val {
        let sid = val
            .get("_scroll_id")
            .and_then(Value::as_str)
            .map(str::to_owned);
        local_ctx_id.clone_from(&sid);
        local_shards = count_shards_total(&val);
        let hits = hits_of(&val);
        let exhausted = hits.len() < window.size;
        parts.push(ScrollStream {
            is_local: true,
            alias: String::new(),
            patterns: Vec::new(),
            scroll_id: sid,
            skip_unavailable: false,
            shards: local_shards,
            buffer: hits.into(),
            exhausted,
            failed: false,
        });
        all_answers.push(val);
    }

    for (target, val) in remote_answers {
        let sid = val
            .get("_scroll_id")
            .and_then(Value::as_str)
            .ok_or_else(|| {
                typed(
                    502,
                    "remote_cluster_exception",
                    format!(
                        "remote cluster [{}] did not return a _scroll_id",
                        target.config.alias
                    ),
                )
            })?
            .to_owned();
        let shards = count_shards_total(&val);
        remote_contexts.push(RemoteContext {
            a: target.config.alias.clone(),
            c: sid.clone(),
            i: target.patterns.clone(),
            s: shards,
        });
        let hits = hits_of(&val);
        let exhausted = hits.len() < window.size;
        parts.push(ScrollStream {
            is_local: false,
            alias: target.config.alias,
            patterns: target.patterns,
            scroll_id: Some(sid),
            skip_unavailable: target.config.skip_unavailable,
            shards,
            buffer: hits.into(),
            exhausted,
            failed: false,
        });
        all_answers.push(val);
    }

    let keys = sort_keys(&parsed_body);
    let mut winners = Vec::with_capacity(window.size);
    while winners.len() < window.size {
        let Some(best_slot) = pick_best_head(&parts, &keys) else {
            break;
        };
        if let Some(hit) = parts[best_slot].buffer.pop_front() {
            winners.push(hit);
        }
    }

    let total_hits = parse_total_hits_value(&all_answers, TotalHits::Exact);
    let max_score = all_answers
        .iter()
        .filter_map(|a| a.pointer("/hits/max_score").and_then(Value::as_f64))
        .filter(|s| s.is_finite())
        .fold(None, |best: Option<f64>, s| {
            Some(best.map_or(s, |b| b.max(s)))
        });
    let merged_shards = merge_shard_counts(&all_answers, &[], 0);
    let shards_total = merged_shards["total"].as_u64().unwrap_or(0);
    let shards_skipped = merged_shards["skipped"].as_u64().unwrap_or(0);
    let shards_failed = merged_shards["failed"].as_u64().unwrap_or(0);
    let failures = merged_shards
        .get("failures")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let took = all_answers
        .iter()
        .map(|a| a.get("took").and_then(Value::as_u64).unwrap_or(0))
        .max()
        .unwrap_or(0);

    let default_timeout = engine
        .default_search_timeout()
        .unwrap_or(super::DEFAULT_TIMEOUT);

    // If page 1 needs extra hits because one cluster yielded all its buffered hits before `size`
    // was filled, refill from the stored state using the same k-way logic? We only do that on
    // subsequent pages or right here via `fill_scroll_page`! Wait: on page 1 every non-empty
    // cluster gave `size` hits unless exhausted, so a single pop loop can only stop early if one
    // cluster returned fewer than `size` (already `exhausted = true`) OR literally all `size`
    // winners came from one cluster (in which case its buffer is empty and it's NOT exhausted —
    // wait: all `size` winners means `winners.len() == window.size`, so we NEVER stop early on
    // page 1!). Double-check: yes! Every non-exhausted cluster returned `window.size` hits on page 1.

    let state = Arc::new(Mutex::new(RemoteScrollState {
        passthrough: false,
        parts,
        sort_keys: keys,
        size: window.size,
        total_hits: total_hits.clone(),
        max_score,
        shards_total,
        shards_skipped,
        shards_failed,
        failures: failures.clone(),
        keep_alive: keep_alive.clone(),
        timeout: default_timeout,
    }));

    let own_local_scroll = local_ctx_id.as_deref().is_some_and(|id| {
        !crate::cross_cursor::is_cross(id) && !crate::cross_cursor::has_node_prefix(id)
    });
    let max_open = engine.search_contexts().max_open_scroll_contexts();
    let already_open = engine
        .search_contexts()
        .active_scroll_count()
        .saturating_sub(usize::from(own_local_scroll));
    let cb = match remote_scroll_contexts(engine).open_with_limit(
        owner_for(sec),
        keep_dur,
        Instant::now(),
        already_open,
        max_open,
        |limit| {
            format!(
                "Trying to create too many scroll contexts. Must be less than or equal to: [{limit}]. This limit can be set by changing the [search.max_open_scroll_context] setting."
            )
        },
        state,
    ) {
        Ok(id) => id,
        Err(err) => {
            guard.cleanup_now().await;
            return Err(err);
        }
    };

    let client_id = if security_on {
        CrossId {
            cn: coordinator_node.map(str::to_owned),
            cb: Some(cb),
            ..CrossId::default()
        }
        .encode()
    } else {
        CrossId {
            r: remote_contexts,
            lc: local_ctx_id,
            le: split.local_expr.clone(),
            ls: local_shards,
            cn: coordinator_node.map(str::to_owned),
            cb: Some(cb),
            tc: total_clusters as u64,
            sc: skipped_clusters as u64,
            ..CrossId::default()
        }
        .encode()
    };

    let mut out = json!({
        "_scroll_id": client_id,
        "took": took,
        "timed_out": all_answers.iter().any(|a| a.get("timed_out").and_then(Value::as_bool) == Some(true)),
        "_shards": merged_shards,
        "_clusters": clusters,
        "hits": {
            "total": total_hits,
            "max_score": max_score.map_or(Value::Null, |s| json!(s)),
            "hits": winners,
        }
    });

    if let Some(agg_spec) = parsed_body
        .get("aggs")
        .or_else(|| parsed_body.get("aggregations"))
        && validate_aggs_mergeable(agg_spec, "remote clusters").is_ok()
    {
        let (merged, _order) =
            merge_search_with_collapse(&all_answers, &parsed_body, &original_query, &[], 0, None)
                .map_err(illegal)?;
        if let Some(aggs) = merged.get("aggregations")
            && let Some(obj) = out.as_object_mut()
        {
            obj.insert("aggregations".to_owned(), aggs.clone());
        }
    }

    guard.disarm();
    serde_json::to_vec(&out).map_err(|err| QuorixError::Internal {
        reason: format!("failed to serialize scroll response: {err}"),
        caused_by: None,
    })
}

fn pick_best_head(parts: &[ScrollStream], keys: &[SortKey]) -> Option<usize> {
    let mut best: Option<usize> = None;
    for (slot, part) in parts.iter().enumerate() {
        let Some(head) = part.buffer.front() else {
            continue;
        };
        best = match best {
            None => Some(slot),
            Some(prev) => {
                let prev_hit = parts[prev].buffer.front()?;
                if compare_hits(keys, slot, head, prev, prev_hit).is_lt() {
                    Some(slot)
                } else {
                    Some(prev)
                }
            }
        };
    }
    best
}

/// Continues a cross-cluster scroll encoded in a [`CrossId`] with remote entries or a lookahead
/// buffer.
pub async fn execute_scroll_page_with_local<F, Fut>(
    engine: &Arc<SingleNodeEngine>,
    id: &str,
    cursor: &CrossId,
    keep_alive: Option<&str>,
    sec: &SecurityContext,
    local_scroll_fn: F,
    local_clear: Option<LocalClearFn>,
) -> QuorixResult<Vec<u8>>
where
    F: Fn(String, Option<String>) -> Fut,
    Fut: Future<Output = QuorixResult<Vec<u8>>>,
{
    check_secure_cursor_shape(engine, cursor)?;
    let keep_dur = match keep_alive {
        Some(ka) => {
            check_scroll_keep_alive(engine, ka)?;
            Some(parse_keep_alive_duration(ka)?)
        }
        None => None,
    };

    // Case 1: stateless single remote cluster passthrough (only when security is disabled).
    if cursor.cb.is_none() {
        let targets = remote_targets_from_contexts(engine, &cursor.r)?;
        authorize_remote_targets(sec, crate::access::SEARCH, &targets)?;
        let rc = cursor.r.first().ok_or_else(|| context_missing(id))?;
        let cfg = engine
            .remote_clusters()
            .get(&rc.a)
            .ok_or_else(|| context_missing(id))?;
        let mut req_body = json!({ "scroll_id": rc.c });
        if let Some(ka) = keep_alive {
            req_body["scroll"] = json!(ka);
        }
        let body_bytes = serde_json::to_vec(&req_body).unwrap_or_default();
        let (connect_timeout, socket_timeout) =
            resolve_timeouts(engine, &BTreeMap::new(), None, &cfg);
        let budget = AtomicUsize::new(engine.remote_cluster_runtime().max_response_bytes());
        match call_remote_json_for_cursor(
            engine.remote_clusters(),
            engine.remote_cluster_runtime(),
            &cfg,
            "POST",
            "/_search/scroll",
            Some(&body_bytes),
            connect_timeout,
            socket_timeout,
            &budget,
        )
        .await
        {
            Ok(mut val) => {
                prefix_search_response(&rc.a, &mut val);
                if let Some(obj) = val.as_object_mut() {
                    obj.remove("_clusters");
                    if keep_alive.is_some() {
                        let next_id = obj
                            .get("_scroll_id")
                            .and_then(Value::as_str)
                            .unwrap_or(&rc.c)
                            .to_owned();
                        let mut updated = cursor.clone();
                        updated.r[0].c = next_id;
                        obj.insert("_scroll_id".to_owned(), json!(updated.encode()));
                    } else {
                        obj.remove("_scroll_id");
                    }
                }
                return serde_json::to_vec(&val).map_err(|err| QuorixError::Internal {
                    reason: format!("failed to serialize scroll page: {err}"),
                    caused_by: None,
                });
            }
            Err(err) if cfg.skip_unavailable && err.is_unavailable() => {
                let err_val = err.into_error();
                let mut out = json!({
                    "took": 0,
                    "timed_out": false,
                    "_shards": {
                        "total": rc.s,
                        "successful": 0,
                        "skipped": 0,
                        "failed": rc.s,
                        "failures": [shard_failure_json(&rc.a, &err_val)],
                    },
                    "hits": {
                        "total": {"value": 0, "relation": "eq"},
                        "max_score": null,
                        "hits": []
                    }
                });
                if keep_alive.is_some() {
                    out["_scroll_id"] = json!(id);
                }
                return serde_json::to_vec(&out).map_err(|err| QuorixError::Internal {
                    reason: format!("failed to serialize skipped scroll page: {err}"),
                    caused_by: None,
                });
            }
            Err(err) if err.is_not_found() => return Err(context_missing(id)),
            Err(err) => return Err(err.into_error()),
        }
    }

    // Case 2: owner-checked coordinator record (secured single-remote passthrough or multi-cluster).
    let cb = cursor.cb.as_deref().ok_or_else(|| context_missing(id))?;
    let owner = owner_for(sec);
    let now = Instant::now();
    let peek_arc =
        remote_scroll_contexts(engine).get_checked_auth(cb, owner, None, now, "scroll")?;
    {
        let state = peek_arc.lock().await;
        let targets = remote_targets_from_streams(engine, &state.parts)?;
        authorize_remote_targets(sec, crate::access::SEARCH, &targets)?;
    }
    let state_arc = match keep_dur {
        Some(dur) => {
            remote_scroll_contexts(engine).get_checked_auth(cb, owner, Some(dur), now, "scroll")?
        }
        None => remote_scroll_contexts(engine).take_checked_auth(cb, owner, now, "scroll")?,
    };

    let mut state = state_arc.lock().await;
    if state.passthrough {
        let Some(part) = state.parts.first_mut() else {
            return Err(context_missing(id));
        };
        let alias = part.alias.clone();
        let shards = part.shards;
        let skip_unavailable = part.skip_unavailable;
        let remote_id = part.scroll_id.clone().ok_or_else(|| context_missing(id))?;
        let cfg = engine
            .remote_clusters()
            .get(&alias)
            .ok_or_else(|| context_missing(id))?;
        let mut req_body = json!({ "scroll_id": remote_id });
        if let Some(ka) = keep_alive {
            req_body["scroll"] = json!(ka);
            state.keep_alive = ka.to_owned();
        }
        let body_bytes = serde_json::to_vec(&req_body).unwrap_or_default();
        let (connect_timeout, socket_timeout) =
            resolve_timeouts(engine, &BTreeMap::new(), None, &cfg);
        let budget = AtomicUsize::new(engine.remote_cluster_runtime().max_response_bytes());
        return match call_remote_json_for_cursor(
            engine.remote_clusters(),
            engine.remote_cluster_runtime(),
            &cfg,
            "POST",
            "/_search/scroll",
            Some(&body_bytes),
            connect_timeout,
            socket_timeout,
            &budget,
        )
        .await
        {
            Ok(mut val) => {
                prefix_search_response(&alias, &mut val);
                if let Some(obj) = val.as_object_mut() {
                    obj.remove("_clusters");
                    if keep_alive.is_some() {
                        let next_id = obj
                            .get("_scroll_id")
                            .and_then(Value::as_str)
                            .unwrap_or(&remote_id)
                            .to_owned();
                        state.parts[0].scroll_id = Some(next_id);
                        obj.insert("_scroll_id".to_owned(), json!(id));
                    } else {
                        state.parts[0].scroll_id = None;
                        obj.remove("_scroll_id");
                    }
                }
                serde_json::to_vec(&val).map_err(|err| QuorixError::Internal {
                    reason: format!("failed to serialize scroll page: {err}"),
                    caused_by: None,
                })
            }
            Err(err) if skip_unavailable && err.is_unavailable() => {
                let err_val = err.into_error();
                let mut out = json!({
                    "took": 0,
                    "timed_out": false,
                    "_shards": {
                        "total": shards,
                        "successful": 0,
                        "skipped": 0,
                        "failed": shards,
                        "failures": [shard_failure_json(&alias, &err_val)],
                    },
                    "hits": {
                        "total": {"value": 0, "relation": "eq"},
                        "max_score": null,
                        "hits": []
                    }
                });
                if keep_alive.is_some() {
                    out["_scroll_id"] = json!(id);
                }
                serde_json::to_vec(&out).map_err(|err| QuorixError::Internal {
                    reason: format!("failed to serialize skipped scroll page: {err}"),
                    caused_by: None,
                })
            }
            Err(err) if err.is_not_found() => {
                if keep_dur.is_some() {
                    let _ = remote_scroll_contexts(engine).take_checked_auth(
                        cb,
                        owner,
                        Instant::now(),
                        "scroll",
                    );
                }
                Err(context_missing(id))
            }
            Err(err) => {
                if keep_dur.is_some() {
                    let _ = remote_scroll_contexts(engine).take_checked_auth(
                        cb,
                        owner,
                        Instant::now(),
                        "scroll",
                    );
                }
                Err(err.into_error())
            }
        };
    }
    if let Some(ka) = keep_alive {
        state.keep_alive = ka.to_owned();
    }
    let refill_keep_alive = keep_alive.map(str::to_owned);
    let mut took = 0u64;
    let mut winners = Vec::with_capacity(state.size);

    while winners.len() < state.size {
        let to_refill: Vec<usize> = state
            .parts
            .iter()
            .enumerate()
            .filter(|(_, p)| {
                !p.exhausted && !p.failed && p.buffer.is_empty() && p.scroll_id.is_some()
            })
            .map(|(i, _)| i)
            .collect();

        if !to_refill.is_empty() {
            let mut remote_set = JoinSet::new();
            let mut local_slot: Option<(usize, String)> = None;
            let budget = Arc::new(AtomicUsize::new(
                engine.remote_cluster_runtime().max_response_bytes(),
            ));
            for slot in to_refill {
                let part = &state.parts[slot];
                let Some(sid) = part.scroll_id.clone() else {
                    continue;
                };
                if part.is_local {
                    local_slot = Some((slot, sid));
                } else {
                    let eng = Arc::clone(engine);
                    let alias = part.alias.clone();
                    let ka = refill_keep_alive.clone();
                    let budget = Arc::clone(&budget);
                    let fallback_timeout = state.timeout;
                    remote_set.spawn(async move {
                        let Some(cfg) = eng.remote_clusters().get(&alias) else {
                            return (
                                slot,
                                Err(super::RemoteHttpError::Unavailable(typed(
                                    503,
                                    "remote_cluster_exception",
                                    format!("remote cluster [{alias}] is unavailable"),
                                ))),
                            );
                        };
                        let mut req_body = json!({ "scroll_id": sid });
                        if let Some(ka) = ka {
                            req_body["scroll"] = json!(ka);
                        }
                        let bytes = serde_json::to_vec(&req_body).unwrap_or_default();
                        let (connect_timeout, socket_timeout) =
                            resolve_timeouts(&eng, &BTreeMap::new(), None, &cfg);
                        let res = call_remote_json_for_cursor(
                            eng.remote_clusters(),
                            eng.remote_cluster_runtime(),
                            &cfg,
                            "POST",
                            "/_search/scroll",
                            Some(&bytes),
                            connect_timeout.min(fallback_timeout),
                            socket_timeout.min(fallback_timeout),
                            &budget,
                        )
                        .await;
                        (slot, res)
                    });
                }
            }

            let local_outcome = if let Some((slot, sid)) = local_slot {
                Some((slot, local_scroll_fn(sid, refill_keep_alive.clone()).await))
            } else {
                None
            };

            let mut fatal_err: Option<QuorixError> = None;
            if let Some((slot, res)) = local_outcome {
                match res {
                    Ok(bytes) => match serde_json::from_slice::<Value>(&bytes) {
                        Ok(val) => {
                            took = took.max(val.get("took").and_then(Value::as_u64).unwrap_or(0));
                            let hits = hits_of(&val);
                            let page_size = state.size;
                            let part = &mut state.parts[slot];
                            if refill_keep_alive.is_none() {
                                part.scroll_id = None;
                            } else if let Some(next_id) =
                                val.get("_scroll_id").and_then(Value::as_str)
                            {
                                part.scroll_id = Some(next_id.to_owned());
                            }
                            part.exhausted = hits.len() < page_size;
                            part.buffer.extend(hits);
                        }
                        Err(err) => {
                            fatal_err = Some(QuorixError::Internal {
                                reason: format!("failed to parse local scroll page: {err}"),
                                caused_by: None,
                            });
                        }
                    },
                    Err(err) => fatal_err = Some(err),
                }
            }

            while let Some(joined) = remote_set.join_next().await {
                let (slot, res) = joined.map_err(|err| QuorixError::Internal {
                    reason: format!("remote scroll refill task failed: {err}"),
                    caused_by: None,
                })?;
                if fatal_err.is_some() {
                    if let Ok(val) = res
                        && let Some(next_id) = val.get("_scroll_id").and_then(Value::as_str)
                    {
                        state.parts[slot].scroll_id = Some(next_id.to_owned());
                    } else if refill_keep_alive.is_none() {
                        state.parts[slot].scroll_id = None;
                    }
                    continue;
                }
                match res {
                    Ok(mut val) => {
                        took = took.max(val.get("took").and_then(Value::as_u64).unwrap_or(0));
                        let alias = state.parts[slot].alias.clone();
                        prefix_search_response(&alias, &mut val);
                        let hits = hits_of(&val);
                        let page_size = state.size;
                        let part = &mut state.parts[slot];
                        if refill_keep_alive.is_none() {
                            part.scroll_id = None;
                        } else if let Some(next_id) = val.get("_scroll_id").and_then(Value::as_str)
                        {
                            part.scroll_id = Some(next_id.to_owned());
                        }
                        part.exhausted = hits.len() < page_size;
                        part.buffer.extend(hits);
                    }
                    Err(err)
                        if state.parts[slot].skip_unavailable
                            && (err.is_unavailable() || err.is_not_found()) =>
                    {
                        let qerr = err.into_error();
                        let alias = state.parts[slot].alias.clone();
                        let failed_shards = state.parts[slot].shards.max(1);
                        state.parts[slot].failed = true;
                        state.parts[slot].exhausted = true;
                        state.parts[slot].scroll_id = None;
                        state.shards_failed = state.shards_failed.saturating_add(failed_shards);
                        state.failures.push(shard_failure_json(&alias, &qerr));
                    }
                    Err(err) if err.is_not_found() => {
                        state.parts[slot].scroll_id = None;
                        fatal_err = Some(context_missing(id));
                    }
                    Err(err) => {
                        state.parts[slot].scroll_id = None;
                        fatal_err = Some(err.into_error());
                    }
                }
            }

            if let Some(err) = fatal_err {
                // Close all remaining open contexts and drop the buffer.
                if keep_dur.is_some() {
                    let _ = remote_scroll_contexts(engine).take(cb, owner, Instant::now());
                }
                let remotes = state.open_remote_ids();
                let local = state.open_local_id();
                for part in &mut state.parts {
                    part.scroll_id = None;
                }
                drop(state);
                cleanup_contexts(engine, CursorKind::Scroll, sec, remotes, local, local_clear)
                    .await;
                return Err(err);
            }
        }

        let Some(best_slot) = pick_best_head(&state.parts, &state.sort_keys) else {
            break;
        };
        if let Some(hit) = state.parts[best_slot].buffer.pop_front() {
            winners.push(hit);
        }
    }

    let shards_successful = state
        .shards_total
        .saturating_sub(state.shards_skipped)
        .saturating_sub(state.shards_failed);
    let mut shards_obj = json!({
        "total": state.shards_total,
        "successful": shards_successful,
        "skipped": state.shards_skipped,
        "failed": state.shards_failed,
    });
    if !state.failures.is_empty() {
        shards_obj["failures"] = Value::Array(state.failures.clone());
    }
    let total_hits = state.total_hits.clone();
    let max_score = state.max_score;

    let close_now = keep_alive.is_none();
    let (remotes_to_close, local_to_close) = if close_now {
        let r = state.open_remote_ids();
        let l = state.open_local_id();
        for part in &mut state.parts {
            part.scroll_id = None;
        }
        (r, l)
    } else {
        (Vec::new(), None)
    };
    drop(state);

    if close_now && (!remotes_to_close.is_empty() || local_to_close.is_some()) {
        cleanup_contexts(
            engine,
            CursorKind::Scroll,
            sec,
            remotes_to_close,
            local_to_close,
            local_clear,
        )
        .await;
    }

    let mut out = json!({
        "took": took,
        "timed_out": false,
        "_shards": shards_obj,
        "hits": {
            "total": total_hits,
            "max_score": max_score.map_or(Value::Null, |s| json!(normalize_f64(s))),
            "hits": winners,
        }
    });
    if keep_alive.is_some() {
        out["_scroll_id"] = json!(id);
    }
    serde_json::to_vec(&out).map_err(|err| QuorixError::Internal {
        reason: format!("failed to serialize scroll page: {err}"),
        caused_by: None,
    })
}

/// Clears a cross-cluster scroll ID on all remote clusters and the local cluster.
/// Returns `(succeeded, num_freed, saw_missing)`.
pub async fn clear_remote_scroll_with_local<F, Fut>(
    engine: &Arc<SingleNodeEngine>,
    id: &str,
    cursor: &CrossId,
    sec: &SecurityContext,
    local_clear_fn: F,
) -> QuorixResult<(bool, u64, bool)>
where
    F: FnOnce(String) -> Fut,
    Fut: Future<Output = (bool, u64, bool)>,
{
    check_secure_cursor_shape(engine, cursor)?;
    let (remotes, local_id): (Vec<(String, String)>, Option<String>) = if engine
        .is_security_enforced()
    {
        let cb = cursor.cb.as_deref().ok_or_else(|| context_missing(id))?;
        let owner = owner_for(sec);
        let now = Instant::now();
        let peek_arc =
            match remote_scroll_contexts(engine).get_checked_auth(cb, owner, None, now, "scroll") {
                Ok(arc) => arc,
                Err(QuorixError::ResourceNotFound { .. }) => return Ok((true, 0, true)),
                Err(err) => return Err(err),
            };
        {
            let state = peek_arc.lock().await;
            let (configured, missing) = resolve_targets_for_close(
                engine,
                state
                    .parts
                    .iter()
                    .filter(|p| !p.is_local)
                    .map(|p| (p.alias.clone(), p.patterns.clone())),
            );
            authorize_remote_targets(sec, crate::access::SEARCH, &configured)?;
            authorize_missing_remote_targets(sec, crate::access::SEARCH, &missing)?;
        }
        let state_arc =
            match remote_scroll_contexts(engine).take_checked_auth(cb, owner, now, "scroll") {
                Ok(arc) => arc,
                Err(QuorixError::ResourceNotFound { .. }) => return Ok((true, 0, true)),
                Err(err) => return Err(err),
            };
        let mut state = state_arc.lock().await;
        let remotes = state.open_remote_ids();
        let local = state.open_local_id();
        for part in &mut state.parts {
            part.scroll_id = None;
        }
        (remotes, local)
    } else {
        let (configured, missing) = resolve_targets_for_close(
            engine,
            cursor.r.iter().map(|rc| (rc.a.clone(), rc.i.clone())),
        );
        authorize_remote_targets(sec, crate::access::SEARCH, &configured)?;
        authorize_missing_remote_targets(sec, crate::access::SEARCH, &missing)?;

        if let Some(cb) = cursor.cb.as_deref() {
            match remote_scroll_contexts(engine).take(cb, owner_for(sec), Instant::now()) {
                Ok(state_arc) => {
                    let mut state = state_arc.lock().await;
                    let remotes = state.open_remote_ids();
                    let local = state.open_local_id();
                    for part in &mut state.parts {
                        part.scroll_id = None;
                    }
                    (remotes, local)
                }
                Err(_) => {
                    return Ok((true, 0, true));
                }
            }
        } else {
            (
                cursor
                    .r
                    .iter()
                    .map(|r| (r.a.clone(), r.c.clone()))
                    .collect(),
                cursor.lc.clone(),
            )
        }
    };

    let mut set = JoinSet::new();
    for (alias, sid) in remotes {
        let eng = Arc::clone(engine);
        set.spawn(async move {
            let Some(cfg) = eng.remote_clusters().get(&alias) else {
                return (false, 0, false);
            };
            delete_one_remote(&eng, &cfg, CursorKind::Scroll, &sid)
                .await
                .unwrap_or_default()
        });
    }

    let mut succeeded = true;
    let mut freed = 0u64;
    let mut missing = false;
    if let Some(lid) = local_id {
        let (ok, n, miss) = local_clear_fn(lid).await;
        succeeded &= ok;
        freed = freed.saturating_add(n);
        missing |= miss;
    }
    while let Some(joined) = set.join_next().await {
        if let Ok((ok, n, miss)) = joined {
            succeeded &= ok;
            freed = freed.saturating_add(n);
            missing |= miss;
        } else {
            succeeded = false;
        }
    }
    Ok((succeeded, freed, missing))
}

/// Opens a point in time across local and/or remote clusters, returning a [`CrossId`]-backed
/// `pit_id` response.
#[allow(clippy::too_many_arguments)]
pub async fn execute_create_pit_with_local<F, Fut>(
    engine: &Arc<SingleNodeEngine>,
    split: &super::SplitTargets,
    body: &[u8],
    params: &BTreeMap<String, String>,
    sec: &SecurityContext,
    local_fn: F,
    local_clear: Option<LocalClearFn>,
) -> QuorixResult<Vec<u8>>
where
    F: FnOnce(Option<String>, Vec<u8>, BTreeMap<String, String>) -> Fut,
    Fut: Future<Output = QuorixResult<Vec<u8>>>,
{
    execute_create_pit_with_options(
        engine,
        split,
        body,
        params,
        sec,
        None,
        local_fn,
        local_clear,
    )
    .await
}

/// Same as [`execute_create_pit_with_local`] with an explicit coordinating node ID (`cn`) for
/// multi-node owner record lookup when security is enforced.
#[allow(clippy::too_many_arguments)]
pub async fn execute_create_pit_with_options<F, Fut>(
    engine: &Arc<SingleNodeEngine>,
    split: &super::SplitTargets,
    body: &[u8],
    params: &BTreeMap<String, String>,
    sec: &SecurityContext,
    coordinator_node: Option<&str>,
    local_fn: F,
    local_clear: Option<LocalClearFn>,
) -> QuorixResult<Vec<u8>>
where
    F: FnOnce(Option<String>, Vec<u8>, BTreeMap<String, String>) -> Fut,
    Fut: Future<Output = QuorixResult<Vec<u8>>>,
{
    authorize_remote_targets(
        sec,
        "indices:data/read/point_in_time/create",
        &split.remotes,
    )?;
    let parsed_body: Value = if body.trim_ascii().is_empty() {
        json!({})
    } else {
        serde_json::from_slice(body).map_err(|err| QuorixError::Parsing {
            reason: format!("failed to parse create_pit body: {err}"),
            line: None,
            col: None,
            caused_by: None,
        })?
    };
    let keep_alive = params
        .get("keep_alive")
        .cloned()
        .or_else(|| {
            parsed_body
                .get("keep_alive")
                .and_then(Value::as_str)
                .map(str::to_owned)
        })
        .ok_or_else(|| QuorixError::ActionRequestValidation {
            reason: "Validation Failed: 1: keep alive not specified;".to_owned(),
        })?;
    check_pit_keep_alive(engine, &keep_alive)?;
    let keep_dur = parse_keep_alive_duration(&keep_alive)?;
    let security_on = engine.is_security_enforced();
    if security_on {
        check_remote_pit_limit(engine)?;
    }

    let allow_partial = params
        .get("allow_partial_pit_creation")
        .is_none_or(|v| v != "false");
    let mut forward_params: BTreeMap<String, String> = params
        .iter()
        .filter(|(k, _)| CREATE_PIT_PARAMS.contains(&k.as_str()))
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    forward_params
        .entry("keep_alive".to_owned())
        .or_insert(keep_alive);
    let forward_query = encode_query_params(&forward_params, &[]);

    let mut guard = CleanupGuard::new(
        Arc::clone(engine),
        CursorKind::Pit,
        sec.clone(),
        local_clear,
    );

    let byte_budget = Arc::new(AtomicUsize::new(
        engine.remote_cluster_runtime().max_response_bytes(),
    ));
    let mut remote_set = JoinSet::new();
    for (pos, target) in split.remotes.iter().cloned().enumerate() {
        let eng = Arc::clone(engine);
        let req_query = forward_query.clone();
        let req_params = forward_params.clone();
        let budget = Arc::clone(&byte_budget);
        let remotes_rec = guard.remotes_handle();
        remote_set.spawn(async move {
            let (connect_timeout, socket_timeout) =
                resolve_timeouts(&eng, &req_params, None, &target.config);
            let path = format!(
                "/{}/_search/point_in_time?{req_query}",
                encode_remote_patterns(&target.patterns)
            );
            let res = call_remote_json(
                eng.remote_clusters(),
                eng.remote_cluster_runtime(),
                &target.config,
                "POST",
                &path,
                None,
                connect_timeout,
                socket_timeout,
                &budget,
            )
            .await;
            if let Ok(ref val) = res
                && let Some(pid) = val.get("pit_id").and_then(Value::as_str)
                && let Ok(mut list) = remotes_rec.lock()
            {
                list.push((target.config.alias.clone(), pid.to_owned()));
            }
            (pos, target, res)
        });
    }

    let local_res = if split.has_local {
        match local_fn(split.local_expr.clone(), Vec::new(), forward_params.clone()).await {
            Ok(bytes) => {
                let val: Value =
                    serde_json::from_slice(&bytes).map_err(|err| QuorixError::Internal {
                        reason: format!("failed to parse local create_pit response: {err}"),
                        caused_by: None,
                    })?;
                if let Some(pid) = val.get("pit_id").and_then(Value::as_str) {
                    guard.record_local(pid.to_owned());
                }
                Some(Ok(val))
            }
            Err(err) => Some(Err(err)),
        }
    } else {
        None
    };

    let mut remote_results: Vec<Option<(RemoteTarget, Result<Value, super::RemoteHttpError>)>> =
        (0..split.remotes.len()).map(|_| None).collect();
    while let Some(joined) = remote_set.join_next().await {
        let (pos, target, res) = joined.map_err(|err| QuorixError::Internal {
            reason: format!("remote create_pit task failed: {err}"),
            caused_by: None,
        })?;
        remote_results[pos] = Some((target, res));
    }

    let mut total_shards = 0u64;
    let mut successful_shards = 0u64;
    let mut skipped_shards = 0u64;
    let mut failed_shards = 0u64;
    let mut creation_time = u64::MAX;
    let mut local_pit_id: Option<String> = None;
    let mut local_shards = 0u64;
    let mut remote_contexts = Vec::new();
    let mut skipped_clusters = 0usize;
    let mut first_err: Option<QuorixError> = None;

    if let Some(res) = local_res {
        match res {
            Ok(val) => {
                if let Some(pid) = val.get("pit_id").and_then(Value::as_str) {
                    local_pit_id = Some(pid.to_owned());
                    local_shards = count_shards_total(&val);
                    total_shards = total_shards.saturating_add(local_shards);
                    successful_shards = successful_shards.saturating_add(
                        val.pointer("/_shards/successful")
                            .and_then(Value::as_u64)
                            .unwrap_or(0),
                    );
                    skipped_shards = skipped_shards.saturating_add(
                        val.pointer("/_shards/skipped")
                            .and_then(Value::as_u64)
                            .unwrap_or(0),
                    );
                    failed_shards = failed_shards.saturating_add(
                        val.pointer("/_shards/failed")
                            .and_then(Value::as_u64)
                            .unwrap_or(0),
                    );
                    if let Some(ts) = val.get("creation_time").and_then(Value::as_u64) {
                        creation_time = creation_time.min(ts);
                    }
                }
            }
            Err(err) => first_err = Some(err),
        }
    }

    if first_err.is_none() {
        for slot in remote_results.into_iter().flatten() {
            let (target, res) = slot;
            match res {
                Ok(val) => {
                    let Some(pid) = val.get("pit_id").and_then(Value::as_str) else {
                        first_err = Some(typed(
                            502,
                            "remote_cluster_exception",
                            format!(
                                "remote cluster [{}] did not return a pit_id",
                                target.config.alias
                            ),
                        ));
                        break;
                    };
                    let shards = count_shards_total(&val);
                    total_shards = total_shards.saturating_add(shards);
                    successful_shards = successful_shards.saturating_add(
                        val.pointer("/_shards/successful")
                            .and_then(Value::as_u64)
                            .unwrap_or(0),
                    );
                    skipped_shards = skipped_shards.saturating_add(
                        val.pointer("/_shards/skipped")
                            .and_then(Value::as_u64)
                            .unwrap_or(0),
                    );
                    failed_shards = failed_shards.saturating_add(
                        val.pointer("/_shards/failed")
                            .and_then(Value::as_u64)
                            .unwrap_or(0),
                    );
                    if let Some(ts) = val.get("creation_time").and_then(Value::as_u64) {
                        creation_time = creation_time.min(ts);
                    }
                    remote_contexts.push(RemoteContext {
                        a: target.config.alias,
                        c: pid.to_owned(),
                        i: target.patterns,
                        s: shards,
                    });
                }
                Err(err) if target.config.skip_unavailable && err.is_unavailable() => {
                    skipped_clusters += 1;
                }
                Err(err) => {
                    first_err = Some(err.into_error());
                    break;
                }
            }
        }
    }

    if let Some(err) = first_err {
        guard.cleanup_now().await;
        return Err(err);
    }
    if failed_shards > 0 && !allow_partial {
        guard.cleanup_now().await;
        return Err(typed(
            503,
            "search_phase_execution_exception",
            "Partial shards failure",
        ));
    }
    if local_pit_id.is_none() && remote_contexts.is_empty() {
        guard.cleanup_now().await;
        return Err(typed(
            503,
            "search_phase_execution_exception",
            "all shards failed: no cluster available for point in time",
        ));
    }

    let total_clusters = split.remotes.len() + usize::from(split.has_local);
    let client_id = if security_on {
        let own_local_pit = local_pit_id.as_deref().is_some_and(|id| {
            !crate::cross_cursor::is_cross(id) && !crate::cross_cursor::has_node_prefix(id)
        });
        let mut state = RemotePitState {
            client_id: String::new(),
            remotes: remote_contexts,
            local_id: local_pit_id.clone(),
            local_expr: split.local_expr.clone(),
            local_shards,
            total_clusters: total_clusters as u64,
            skipped_clusters: skipped_clusters as u64,
            keep_alive: keep_dur,
        };
        let max_open = engine.search_contexts().max_pit_contexts();
        let already_open = engine
            .search_contexts()
            .active_pit_count()
            .saturating_sub(usize::from(own_local_pit));
        let cb = match remote_pit_contexts(engine).open_with_limit(
            owner_for(sec),
            keep_dur,
            Instant::now(),
            already_open,
            max_open,
            |limit| {
                format!(
                    "Trying to create too many point in time contexts. Must be less than or equal to: [{limit}]."
                )
            },
            state.clone(),
        ) {
            Ok(id) => id,
            Err(err) => {
                guard.cleanup_now().await;
                return Err(err);
            }
        };
        let encoded = CrossId {
            cn: coordinator_node.map(str::to_owned),
            cb: Some(cb.clone()),
            ..CrossId::default()
        }
        .encode();
        state.client_id.clone_from(&encoded);
        let _ = remote_pit_contexts(engine).update_checked_auth(
            &cb,
            owner_for(sec),
            Instant::now(),
            "pit",
            |stored| {
                stored.client_id.clone_from(&encoded);
                None
            },
        );
        if let Some(ref lid) = local_pit_id
            && !state.remotes.is_empty()
        {
            engine
                .search_contexts()
                .set_pit_mixed_state(lid, Arc::new(state));
        }
        encoded
    } else {
        let encoded = CrossId {
            r: remote_contexts.clone(),
            lc: local_pit_id.clone(),
            le: split.local_expr.clone(),
            ls: local_shards,
            tc: total_clusters as u64,
            sc: skipped_clusters as u64,
            ..CrossId::default()
        }
        .encode();
        if let Some(ref lid) = local_pit_id
            && !remote_contexts.is_empty()
        {
            engine.search_contexts().set_pit_mixed_state(
                lid,
                Arc::new(RemotePitState {
                    client_id: encoded.clone(),
                    remotes: remote_contexts,
                    local_id: Some(lid.clone()),
                    local_expr: split.local_expr.clone(),
                    local_shards,
                    total_clusters: total_clusters as u64,
                    skipped_clusters: skipped_clusters as u64,
                    keep_alive: keep_dur,
                }),
            );
        }
        encoded
    };

    if creation_time == u64::MAX {
        creation_time = super::now_unix_ms();
    }

    guard.disarm();
    serde_json::to_vec(&json!({
        "pit_id": client_id,
        "_shards": {
            "total": total_shards,
            "successful": successful_shards,
            "skipped": skipped_shards,
            "failed": failed_shards,
        },
        "creation_time": creation_time,
    }))
    .map_err(|err| QuorixError::Internal {
        reason: format!("failed to serialize create_pit response: {err}"),
        caused_by: None,
    })
}

/// Runs a `_search` with a cross-cluster `pit.id` (`CrossId` containing remote contexts).
#[allow(clippy::too_many_arguments)]
pub async fn execute_pit_search_with_local<F, Fut>(
    engine: &Arc<SingleNodeEngine>,
    id: &str,
    cursor: &CrossId,
    expr: Option<&str>,
    body: &[u8],
    params: &BTreeMap<String, String>,
    sec: &SecurityContext,
    status: Option<u16>,
    local_fn: F,
) -> QuorixResult<Vec<u8>>
where
    F: Fn(Vec<u8>, BTreeMap<String, String>) -> Fut + Clone + Send + Sync + 'static,
    Fut: Future<Output = QuorixResult<Vec<u8>>> + Send + 'static,
{
    check_secure_cursor_shape(engine, cursor)?;
    let stored_cursor;
    let effective_cursor = if engine.is_security_enforced() {
        let cb = cursor.cb.as_deref().ok_or_else(|| context_missing(id))?;
        let state = remote_pit_contexts(engine).get_checked_auth(
            cb,
            owner_for(sec),
            None,
            Instant::now(),
            "pit",
        )?;
        stored_cursor = CrossId {
            r: state.remotes,
            lc: state.local_id,
            le: state.local_expr,
            ls: state.local_shards,
            tc: state.total_clusters,
            sc: state.skipped_clusters,
            ..CrossId::default()
        };
        &stored_cursor
    } else {
        cursor
    };
    let targets = remote_targets_from_contexts(engine, &effective_cursor.r)?;
    authorize_remote_targets(sec, crate::access::SEARCH, &targets)?;
    let parsed_body: Value = if body.trim_ascii().is_empty() {
        json!({})
    } else {
        serde_json::from_slice(body).map_err(|err| QuorixError::Parsing {
            reason: format!("failed to parse search request body: {err}"),
            line: None,
            col: None,
            caused_by: None,
        })?
    };

    let has_local = effective_cursor.lc.is_some();
    let total_clusters = effective_cursor.r.len() + usize::from(has_local);
    let validated_collapse =
        validate_remote_search_body(engine, expr, body, &parsed_body, params, total_clusters)?;

    if engine.is_security_enforced()
        && let Some(cb) = cursor.cb.as_deref()
    {
        let override_dur = match parsed_body
            .pointer("/pit/keep_alive")
            .and_then(Value::as_str)
        {
            Some(ka) => Some(parse_keep_alive_duration(ka)?),
            None => None,
        };
        remote_pit_contexts(engine).update_checked_auth(
            cb,
            owner_for(sec),
            Instant::now(),
            "pit",
            |st| {
                if let Some(d) = override_dur {
                    st.keep_alive = st.keep_alive.max(d);
                }
                Some(st.keep_alive)
            },
        )?;
    }

    let pit_obj = parsed_body.get("pit").cloned().unwrap_or_else(|| json!({}));
    let original_query = encode_query_params(params, &[]);
    let merge_spec = parsed_body.clone();
    let mut forward_body = parsed_body;
    let mut forward_params = params.clone();
    for drop in STRIPPED_FORWARD_PARAMS {
        forward_params.remove(*drop);
    }

    let collapse_field = validated_collapse.as_ref().map(|c| c.spec.field.as_str());
    let should_expand = total_clusters > 1
        && validated_collapse
            .as_ref()
            .is_some_and(|c| !c.inner_defs.is_empty());

    if total_clusters > 1 {
        if let Some(spec) = merge_spec
            .get("aggs")
            .or_else(|| merge_spec.get("aggregations"))
        {
            validate_aggs_mergeable(spec, "remote clusters").map_err(illegal)?;
        }
        let window = window_of(&original_query, &merge_spec);
        forward_params.remove("from");
        forward_params.remove("size");
        if let Some(obj) = forward_body.as_object_mut() {
            obj.remove("from");
            obj.insert(
                "size".to_owned(),
                json!(window.from.saturating_add(window.size)),
            );
            for key in ["aggs", "aggregations"] {
                if let Some(spec) = obj.get_mut(key) {
                    prepare_aggs_for_merge(spec);
                }
            }
            if should_expand && let Some(Value::Object(c)) = obj.get_mut("collapse") {
                c.remove("inner_hits");
                c.remove("max_concurrent_group_searches");
            }
        }
    }

    let (mut val, skipped_clusters) = run_pit_round(
        engine,
        id,
        effective_cursor,
        &targets,
        &pit_obj,
        &merge_spec,
        &forward_body,
        &original_query,
        &forward_params,
        collapse_field,
        local_fn.clone(),
    )
    .await?;

    if should_expand
        && let Some(collapse) = validated_collapse.as_ref()
        && let Some(hits) = val.pointer_mut("/hits/hits").and_then(Value::as_array_mut)
        && !hits.is_empty()
    {
        let group_params: BTreeMap<String, String> = params
            .iter()
            .filter(|(k, _)| GROUP_PARAMS.contains(&k.as_str()))
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        let max_conc = collapse
            .spec
            .max_concurrent_group_searches
            .unwrap_or(DEFAULT_MAX_CONCURRENT_GROUP_SEARCHES);
        expand_pit_collapse_inner_hits(
            engine,
            id,
            effective_cursor,
            &targets,
            &pit_obj,
            &collapse.spec.field,
            merge_spec.get("query"),
            merge_spec.get("post_filter"),
            &collapse.inner_defs,
            max_conc,
            &group_params,
            hits,
            local_fn,
        )
        .await?;
    }

    let clusters = clusters_json(
        total_clusters,
        total_clusters.saturating_sub(skipped_clusters),
        skipped_clusters,
    );
    if let Some(obj) = val.as_object_mut() {
        obj.insert("pit_id".to_owned(), json!(id));
        obj.insert("_clusters".to_owned(), clusters);
        if let Some(code) = status {
            obj.insert("status".to_owned(), json!(code));
        }
    }
    serde_json::to_vec(&val).map_err(|err| QuorixError::Internal {
        reason: format!("failed to serialize pit search response: {err}"),
        caused_by: None,
    })
}

#[allow(clippy::too_many_arguments)]
async fn run_pit_round<F, Fut>(
    engine: &Arc<SingleNodeEngine>,
    id: &str,
    cursor: &CrossId,
    targets: &[RemoteTarget],
    pit_obj: &Value,
    merge_spec: &Value,
    forward_body: &Value,
    original_query: &str,
    forward_params: &BTreeMap<String, String>,
    collapse_field: Option<&str>,
    local_fn: F,
) -> QuorixResult<(Value, usize)>
where
    F: Fn(Vec<u8>, BTreeMap<String, String>) -> Fut,
    Fut: Future<Output = QuorixResult<Vec<u8>>>,
{
    let has_local = cursor.lc.is_some();
    let total_clusters = cursor.r.len() + usize::from(has_local);
    let sd_info = if total_clusters > 1 {
        shard_doc_sort_info(merge_spec)
    } else {
        None
    };
    let remote_slot_offset = usize::from(has_local);
    let forward_query = encode_query_params(forward_params, &[]);
    let byte_budget = Arc::new(AtomicUsize::new(
        engine.remote_cluster_runtime().max_response_bytes(),
    ));
    let mut remote_set = JoinSet::new();
    for (r_idx, (rc, target)) in cursor.r.iter().zip(targets.iter()).enumerate() {
        let slot = remote_slot_offset + r_idx;
        let mut own = forward_body.clone();
        let mut own_pit = pit_obj.clone();
        own_pit["id"] = json!(rc.c);
        own["pit"] = own_pit;
        if let Some(sd) = sd_info {
            rewrite_search_after_for_cluster(&mut own, sd, slot, total_clusters)?;
        }
        let eng = Arc::clone(engine);
        let cfg = target.config.clone();
        let req_bytes = serde_json::to_vec(&own).unwrap_or_default();
        let req_query = forward_query.clone();
        let req_params = forward_params.clone();
        let budget = Arc::clone(&byte_budget);
        remote_set.spawn(async move {
            let (connect_timeout, socket_timeout) =
                resolve_timeouts(&eng, &req_params, Some(&own), &cfg);
            let mut path = "/_search".to_owned();
            if !req_query.is_empty() {
                path.push('?');
                path.push_str(&req_query);
            }
            let res = call_remote_json_for_cursor(
                eng.remote_clusters(),
                eng.remote_cluster_runtime(),
                &cfg,
                "POST",
                &path,
                Some(&req_bytes),
                connect_timeout,
                socket_timeout,
                &budget,
            )
            .await;
            (r_idx, slot, cfg.alias, cfg.skip_unavailable, res)
        });
    }

    let local_res = if let Some(ref local_pit_id) = cursor.lc {
        let mut own = forward_body.clone();
        let mut own_pit = pit_obj.clone();
        own_pit["id"] = json!(local_pit_id);
        own["pit"] = own_pit;
        if let Some(sd) = sd_info {
            rewrite_search_after_for_cluster(&mut own, sd, 0, total_clusters)?;
        }
        let req_bytes = serde_json::to_vec(&own).unwrap_or_default();
        Some(local_fn(req_bytes, forward_params.clone()).await)
    } else {
        None
    };

    let mut answers = Vec::with_capacity(total_clusters);
    let mut skipped_clusters = 0usize;
    if let Some(res) = local_res {
        let bytes = res?;
        let mut val: Value =
            serde_json::from_slice(&bytes).map_err(|err| QuorixError::Internal {
                reason: format!("failed to parse local pit search response: {err}"),
                caused_by: None,
            })?;
        if let Some(sd) = sd_info {
            rewrite_response_shard_doc(0, total_clusters, sd, &mut val)?;
        }
        answers.push(val);
    }

    struct RemotePitOutcome {
        slot: usize,
        alias: String,
        skip_unavailable: bool,
        res: Result<Value, super::RemoteHttpError>,
    }
    let mut ordered_remotes: Vec<Option<RemotePitOutcome>> =
        (0..cursor.r.len()).map(|_| None).collect();
    while let Some(joined) = remote_set.join_next().await {
        let (r_idx, slot, alias, skip_unavailable, res) =
            joined.map_err(|err| QuorixError::Internal {
                reason: format!("remote pit search task failed: {err}"),
                caused_by: None,
            })?;
        ordered_remotes[r_idx] = Some(RemotePitOutcome {
            slot,
            alias,
            skip_unavailable,
            res,
        });
    }
    for entry in ordered_remotes.into_iter().flatten() {
        let RemotePitOutcome {
            slot,
            alias,
            skip_unavailable,
            res,
        } = entry;
        match res {
            Ok(mut val) => {
                prefix_search_response(&alias, &mut val);
                if let Some(sd) = sd_info {
                    rewrite_response_shard_doc(slot, total_clusters, sd, &mut val)?;
                }
                answers.push(val);
            }
            Err(err) if skip_unavailable && err.is_unavailable() => {
                skipped_clusters += 1;
            }
            Err(err) if err.is_not_found() => return Err(context_missing(id)),
            Err(err) => return Err(err.into_error()),
        }
    }

    if answers.is_empty() {
        return Ok((
            empty_search_response(total_clusters, skipped_clusters, None),
            skipped_clusters,
        ));
    }
    if total_clusters == 1 {
        return Ok((answers.swap_remove(0), skipped_clusters));
    }
    let (merged, _order) =
        merge_search_with_collapse(&answers, merge_spec, original_query, &[], 0, collapse_field)
            .map_err(illegal)?;
    Ok((merged, skipped_clusters))
}

/// Deletes a cross-cluster PIT across all remote clusters and the local cluster.
pub async fn delete_remote_pit_with_local<F, Fut>(
    engine: &Arc<SingleNodeEngine>,
    id: &str,
    cursor: &CrossId,
    sec: &SecurityContext,
    local_delete_fn: F,
) -> QuorixResult<bool>
where
    F: FnOnce(String) -> Fut,
    Fut: Future<Output = bool>,
{
    check_secure_cursor_shape(engine, cursor)?;
    let (remotes, local_id) = if engine.is_security_enforced() {
        let cb = cursor.cb.as_deref().ok_or_else(|| context_missing(id))?;
        let owner = owner_for(sec);
        let now = Instant::now();
        let state = match remote_pit_contexts(engine).get_checked_auth(cb, owner, None, now, "pit")
        {
            Ok(state) => state,
            Err(QuorixError::ResourceNotFound { .. }) => return Ok(false),
            Err(err) => return Err(err),
        };
        let (configured, missing) = resolve_targets_for_close(
            engine,
            state.remotes.iter().map(|rc| (rc.a.clone(), rc.i.clone())),
        );
        authorize_remote_targets(sec, "indices:data/read/point_in_time/delete", &configured)?;
        authorize_missing_remote_targets(sec, "indices:data/read/point_in_time/delete", &missing)?;
        let taken = match remote_pit_contexts(engine).take_checked_auth(cb, owner, now, "pit") {
            Ok(state) => state,
            Err(QuorixError::ResourceNotFound { .. }) => return Ok(false),
            Err(err) => return Err(err),
        };
        (taken.remotes, taken.local_id)
    } else {
        let (configured, missing) = resolve_targets_for_close(
            engine,
            cursor.r.iter().map(|rc| (rc.a.clone(), rc.i.clone())),
        );
        authorize_remote_targets(sec, "indices:data/read/point_in_time/delete", &configured)?;
        authorize_missing_remote_targets(sec, "indices:data/read/point_in_time/delete", &missing)?;
        (cursor.r.clone(), cursor.lc.clone())
    };

    let mut set = JoinSet::new();
    for rc in remotes {
        let eng = Arc::clone(engine);
        set.spawn(async move {
            let Some(cfg) = eng.remote_clusters().get(&rc.a) else {
                return false;
            };
            match delete_one_remote(&eng, &cfg, CursorKind::Pit, &rc.c).await {
                Ok((ok, _, _)) => ok,
                Err(_) => false,
            }
        });
    }

    let mut ok = true;
    if let Some(local_id) = local_id {
        ok &= local_delete_fn(local_id).await;
    }
    while let Some(joined) = set.join_next().await {
        match joined {
            Ok(part_ok) => ok &= part_ok,
            Err(_) => ok = false,
        }
    }
    Ok(ok)
}

/// Expands `collapse.inner_hits` for winning collapsed hits over multiple clusters (normal search).
#[allow(clippy::too_many_arguments)]
pub(super) async fn expand_collapse_inner_hits<F, Fut>(
    engine: &Arc<SingleNodeEngine>,
    split: &super::SplitTargets,
    field: &str,
    outer_query: Option<&Value>,
    post_filter: Option<&Value>,
    inner_defs: &[(String, Map<String, Value>)],
    max_concurrent: usize,
    group_params: &BTreeMap<String, String>,
    hits: &mut [Value],
    local_fn: F,
) -> QuorixResult<()>
where
    F: Fn(Option<String>, Vec<u8>, BTreeMap<String, String>) -> Fut + Clone + Send + Sync + 'static,
    Fut: Future<Output = QuorixResult<Vec<u8>>> + Send + 'static,
{
    let permits = Arc::new(Semaphore::new(max_concurrent.max(1)));
    let mut jobs: Vec<(usize, String, Value)> =
        Vec::with_capacity(hits.len().saturating_mul(inner_defs.len()));
    for (hit_idx, hit) in hits.iter().enumerate() {
        let value = super::merge::collapse_value_of(hit, field).clone();
        for (name, spec) in inner_defs {
            let body = build_collapse_inner_body(field, outer_query, post_filter, spec, &value);
            jobs.push((hit_idx, name.clone(), body));
        }
    }
    let mut set = JoinSet::new();
    for (hit_idx, name, body) in jobs {
        let eng = Arc::clone(engine);
        let split = split.clone();
        let params = group_params.clone();
        let permits = Arc::clone(&permits);
        let local_fn = local_fn.clone();
        set.spawn(async move {
            let _permit = permits
                .acquire_owned()
                .await
                .map_err(|_| QuorixError::Internal {
                    reason: "collapse group semaphore closed".to_owned(),
                    caused_by: None,
                })?;
            let inner_bytes = serde_json::to_vec(&body).unwrap_or_default();
            let raw =
                run_group_search(&eng, &split, &body, &inner_bytes, &params, local_fn).await?;
            let parsed: Value =
                serde_json::from_slice(&raw).map_err(|err| QuorixError::Internal {
                    reason: format!("failed to parse collapse inner_hits response: {err}"),
                    caused_by: None,
                })?;
            Ok::<_, QuorixError>((
                hit_idx,
                name,
                parsed.get("hits").cloned().unwrap_or(json!({})),
            ))
        });
    }
    while let Some(joined) = set.join_next().await {
        let (hit_idx, name, inner_hits_val) = joined.map_err(|err| QuorixError::Internal {
            reason: format!("collapse inner_hits task failed: {err}"),
            caused_by: None,
        })??;
        attach_inner_hit(&mut hits[hit_idx], &name, inner_hits_val);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
async fn run_group_search<F, Fut>(
    engine: &Arc<SingleNodeEngine>,
    split: &super::SplitTargets,
    parsed_body: &Value,
    raw_bytes: &[u8],
    params: &BTreeMap<String, String>,
    local_fn: F,
) -> QuorixResult<Vec<u8>>
where
    F: Fn(Option<String>, Vec<u8>, BTreeMap<String, String>) -> Fut,
    Fut: Future<Output = QuorixResult<Vec<u8>>>,
{
    let total_clusters = split.remotes.len() + usize::from(split.has_local);
    let original_query = encode_query_params(params, &[]);
    let window = window_of(&original_query, parsed_body);
    let mut forward_body = parsed_body.clone();
    let mut forward_params = params.clone();
    for drop in STRIPPED_FORWARD_PARAMS {
        forward_params.remove(*drop);
    }
    if total_clusters > 1 {
        forward_params.remove("from");
        forward_params.remove("size");
        if let Some(obj) = forward_body.as_object_mut() {
            obj.remove("from");
            obj.insert(
                "size".to_owned(),
                json!(window.from.saturating_add(window.size)),
            );
        }
    }
    let fwd_bytes = serde_json::to_vec(&forward_body).unwrap_or_else(|_| raw_bytes.to_vec());
    let fwd_query = encode_query_params(&forward_params, &[]);
    let byte_budget = Arc::new(AtomicUsize::new(
        engine.remote_cluster_runtime().max_response_bytes(),
    ));
    let mut remote_set = JoinSet::new();
    for target in split.remotes.clone() {
        let eng = Arc::clone(engine);
        let req_bytes = fwd_bytes.clone();
        let req_query = fwd_query.clone();
        let req_params = forward_params.clone();
        let req_body = forward_body.clone();
        let budget = Arc::clone(&byte_budget);
        remote_set.spawn(async move {
            let (connect_timeout, socket_timeout) =
                resolve_timeouts(&eng, &req_params, Some(&req_body), &target.config);
            let mut path = format!("/{}/_search", encode_remote_patterns(&target.patterns));
            if !req_query.is_empty() {
                path.push('?');
                path.push_str(&req_query);
            }
            let res = call_remote_json(
                eng.remote_clusters(),
                eng.remote_cluster_runtime(),
                &target.config,
                "POST",
                &path,
                Some(&req_bytes),
                connect_timeout,
                socket_timeout,
                &budget,
            )
            .await;
            (target.config.alias, target.config.skip_unavailable, res)
        });
    }
    let local_res = if split.has_local {
        Some(local_fn(split.local_expr.clone(), fwd_bytes, forward_params).await)
    } else {
        None
    };
    let mut answers = Vec::with_capacity(total_clusters);
    if let Some(res) = local_res {
        let bytes = res?;
        let val: Value = serde_json::from_slice(&bytes).map_err(|err| QuorixError::Internal {
            reason: format!("failed to parse local group search response: {err}"),
            caused_by: None,
        })?;
        answers.push(val);
    }
    while let Some(joined) = remote_set.join_next().await {
        let (alias, skip_unavailable, res) = joined.map_err(|err| QuorixError::Internal {
            reason: format!("remote group search task failed: {err}"),
            caused_by: None,
        })?;
        match res {
            Ok(mut val) => {
                prefix_search_response(&alias, &mut val);
                answers.push(val);
            }
            Err(err) if skip_unavailable && err.is_unavailable() => {}
            Err(err) => return Err(err.into_error()),
        }
    }
    if answers.is_empty() {
        return Ok(serde_json::to_vec(&empty_search_response(
            total_clusters,
            total_clusters,
            None,
        ))
        .unwrap_or_default());
    }
    if total_clusters == 1 {
        return serde_json::to_vec(&answers.swap_remove(0)).map_err(|err| QuorixError::Internal {
            reason: format!("failed to serialize group search response: {err}"),
            caused_by: None,
        });
    }
    let (merged, order) =
        merge_search_with_collapse(&answers, parsed_body, &original_query, &[], 0, None)
            .map_err(illegal)?;
    Ok(order.to_json_bytes(&merged))
}

/// Expands `collapse.inner_hits` for winning collapsed hits inside a cross-cluster PIT search.
#[allow(clippy::too_many_arguments)]
async fn expand_pit_collapse_inner_hits<F, Fut>(
    engine: &Arc<SingleNodeEngine>,
    id: &str,
    cursor: &CrossId,
    targets: &[RemoteTarget],
    pit_obj: &Value,
    field: &str,
    outer_query: Option<&Value>,
    post_filter: Option<&Value>,
    inner_defs: &[(String, Map<String, Value>)],
    max_concurrent: usize,
    group_params: &BTreeMap<String, String>,
    hits: &mut [Value],
    local_fn: F,
) -> QuorixResult<()>
where
    F: Fn(Vec<u8>, BTreeMap<String, String>) -> Fut + Clone + Send + Sync + 'static,
    Fut: Future<Output = QuorixResult<Vec<u8>>> + Send + 'static,
{
    let permits = Arc::new(Semaphore::new(max_concurrent.max(1)));
    let mut jobs: Vec<(usize, String, Value)> =
        Vec::with_capacity(hits.len().saturating_mul(inner_defs.len()));
    for (hit_idx, hit) in hits.iter().enumerate() {
        let value = super::merge::collapse_value_of(hit, field).clone();
        for (name, spec) in inner_defs {
            let body = build_collapse_inner_body(field, outer_query, post_filter, spec, &value);
            jobs.push((hit_idx, name.clone(), body));
        }
    }
    let original_query = encode_query_params(group_params, &[]);
    let mut set = JoinSet::new();
    for (hit_idx, name, body) in jobs {
        let eng = Arc::clone(engine);
        let id = id.to_owned();
        let cursor = cursor.clone();
        let targets = targets.to_vec();
        let pit_obj = pit_obj.clone();
        let params = group_params.clone();
        let orig_q = original_query.clone();
        let permits = Arc::clone(&permits);
        let local_fn = local_fn.clone();
        set.spawn(async move {
            let _permit = permits
                .acquire_owned()
                .await
                .map_err(|_| QuorixError::Internal {
                    reason: "collapse group semaphore closed".to_owned(),
                    caused_by: None,
                })?;
            let window = window_of(&orig_q, &body);
            let mut fwd_body = body.clone();
            let mut fwd_params = params.clone();
            fwd_params.remove("from");
            fwd_params.remove("size");
            if let Some(obj) = fwd_body.as_object_mut() {
                obj.remove("from");
                obj.insert(
                    "size".to_owned(),
                    json!(window.from.saturating_add(window.size)),
                );
            }
            let (val, _) = run_pit_round(
                &eng,
                &id,
                &cursor,
                &targets,
                &pit_obj,
                &body,
                &fwd_body,
                &orig_q,
                &fwd_params,
                None,
                local_fn,
            )
            .await?;
            Ok::<_, QuorixError>((hit_idx, name, val.get("hits").cloned().unwrap_or(json!({}))))
        });
    }
    while let Some(joined) = set.join_next().await {
        let (hit_idx, name, inner_hits_val) = joined.map_err(|err| QuorixError::Internal {
            reason: format!("collapse pit inner_hits task failed: {err}"),
            caused_by: None,
        })??;
        attach_inner_hit(&mut hits[hit_idx], &name, inner_hits_val);
    }
    Ok(())
}

fn attach_inner_hit(hit: &mut Value, name: &str, hits_val: Value) {
    let Some(obj) = hit.as_object_mut() else {
        return;
    };
    let inner_map = obj
        .entry("inner_hits".to_owned())
        .or_insert_with(|| json!({}));
    if let Some(map) = inner_map.as_object_mut() {
        map.insert(name.to_owned(), json!({ "hits": hits_val }));
    }
}

/// Checks whether a `search` body carries a cross-cluster `pit.id` referencing remote contexts.
#[must_use]
pub fn extract_cross_pit_id(body: &[u8]) -> Option<String> {
    if !body.windows(5).any(|w| w == b"\"pit\"") {
        return None;
    }
    let val: Value = serde_json::from_slice(body).ok()?;
    let id = val.get("pit")?.get("id")?.as_str()?;
    crate::cross_cursor::is_cross(id).then(|| id.to_owned())
}

/// Helper used by `access.rs` to extract remote `alias:pattern` targets from a `pit_id`.
#[must_use]
pub fn pit_remote_access_targets(engine: &SingleNodeEngine, pit_id: &str) -> Vec<String> {
    let Some(cursor) = decode_remote_cursor(engine, pit_id).filter(CrossId::has_remote) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for rc in cursor.r {
        if rc.i.is_empty() {
            out.push(format!("{}:*", rc.a));
        } else {
            for pat in rc.i {
                if !pat.starts_with('-') {
                    out.push(format!("{}:{pat}", rc.a));
                }
            }
        }
    }
    out
}

/// Executes a search across local and/or remote clusters with full support for `scroll`,
/// `collapse` (including `inner_hits`), and `ccs_minimize_roundtrips`.
#[allow(clippy::too_many_arguments)]
pub(super) async fn execute_search_body<F, Fut>(
    engine: &Arc<SingleNodeEngine>,
    split: &super::SplitTargets,
    expr: Option<&str>,
    body: &[u8],
    params: &BTreeMap<String, String>,
    sec: &SecurityContext,
    status: Option<u16>,
    coordinator_node: Option<&str>,
    local_fn: F,
    local_clear: Option<LocalClearFn>,
) -> QuorixResult<Vec<u8>>
where
    F: Fn(Option<String>, Vec<u8>, BTreeMap<String, String>) -> Fut + Clone + Send + Sync + 'static,
    Fut: Future<Output = QuorixResult<Vec<u8>>> + Send + 'static,
{
    authorize_remote_targets(sec, crate::access::SEARCH, &split.remotes)?;
    let parsed_body: Value = if body.trim_ascii().is_empty() {
        json!({})
    } else {
        serde_json::from_slice(body).map_err(|err| QuorixError::Parsing {
            reason: format!("failed to parse search request body: {err}"),
            line: None,
            col: None,
            caused_by: None,
        })?
    };

    let total_clusters = split.remotes.len() + usize::from(split.has_local);
    if total_clusters == 0 {
        refuse_minimize_roundtrips_false(params)?;
        return Ok(serde_json::to_vec(&empty_search_response(0, 0, status)).unwrap_or_default());
    }

    let validated_collapse =
        validate_remote_search_body(engine, expr, body, &parsed_body, params, total_clusters)?;
    let is_scroll = params.contains_key("scroll");
    let has_collapse_inner = validated_collapse
        .as_ref()
        .is_some_and(|c| !c.inner_defs.is_empty());
    let has_pit = parsed_body.get("pit").is_some_and(|v| !v.is_null());
    if !is_scroll && !has_pit && !has_collapse_inner {
        refuse_minimize_roundtrips_false(params)?;
    }

    if is_scroll {
        return execute_initial_scroll(
            engine,
            split,
            parsed_body,
            params,
            sec,
            coordinator_node,
            local_fn,
            local_clear,
        )
        .await;
    }

    let original_query = encode_query_params(params, &[]);
    let merge_spec = parsed_body.clone();
    let mut forward_body = parsed_body;
    let mut forward_params = params.clone();
    for drop in STRIPPED_FORWARD_PARAMS {
        forward_params.remove(*drop);
    }

    let collapse_field = validated_collapse.as_ref().map(|c| c.spec.field.as_str());
    let should_expand = total_clusters > 1 && has_collapse_inner;

    if total_clusters > 1 {
        if let Some(spec) = merge_spec
            .get("aggs")
            .or_else(|| merge_spec.get("aggregations"))
        {
            validate_aggs_mergeable(spec, "remote clusters").map_err(illegal)?;
        }
        let window = window_of(&original_query, &merge_spec);
        forward_params.remove("from");
        forward_params.remove("size");
        if let Some(obj) = forward_body.as_object_mut() {
            obj.remove("from");
            obj.insert(
                "size".to_owned(),
                json!(window.from.saturating_add(window.size)),
            );
            for key in ["aggs", "aggregations"] {
                if let Some(spec) = obj.get_mut(key) {
                    prepare_aggs_for_merge(spec);
                }
            }
            if should_expand && let Some(Value::Object(c)) = obj.get_mut("collapse") {
                c.remove("inner_hits");
                c.remove("max_concurrent_group_searches");
            }
        }
    }

    let forward_bytes = serde_json::to_vec(&forward_body).map_err(|err| QuorixError::Internal {
        reason: format!("failed to serialize search request: {err}"),
        caused_by: None,
    })?;
    let forward_query = encode_query_params(&forward_params, &[]);

    let byte_budget = Arc::new(AtomicUsize::new(
        engine.remote_cluster_runtime().max_response_bytes(),
    ));
    let mut remote_set = JoinSet::new();
    for target in split.remotes.clone() {
        let eng = Arc::clone(engine);
        let req_bytes = forward_bytes.clone();
        let req_query = forward_query.clone();
        let req_params = forward_params.clone();
        let req_body_ref = forward_body.clone();
        let budget = Arc::clone(&byte_budget);
        remote_set.spawn(async move {
            let (connect_timeout, socket_timeout) =
                resolve_timeouts(&eng, &req_params, Some(&req_body_ref), &target.config);
            let mut path = format!("/{}/_search", encode_remote_patterns(&target.patterns));
            if !req_query.is_empty() {
                path.push('?');
                path.push_str(&req_query);
            }
            let res = call_remote_json(
                eng.remote_clusters(),
                eng.remote_cluster_runtime(),
                &target.config,
                "POST",
                &path,
                Some(&req_bytes),
                connect_timeout,
                socket_timeout,
                &budget,
            )
            .await;
            (target.config.alias, target.config.skip_unavailable, res)
        });
    }

    let local_res = if split.has_local {
        Some(local_fn(split.local_expr.clone(), forward_bytes, forward_params).await)
    } else {
        None
    };

    let mut answers: Vec<Value> = Vec::with_capacity(total_clusters);
    let mut skipped_clusters = 0usize;

    if let Some(res) = local_res {
        let bytes = res?;
        let val: Value = serde_json::from_slice(&bytes).map_err(|err| QuorixError::Internal {
            reason: format!("failed to parse local search response: {err}"),
            caused_by: None,
        })?;
        answers.push(val);
    }

    while let Some(joined) = remote_set.join_next().await {
        let (alias, skip_unavailable, res) = joined.map_err(|err| QuorixError::Internal {
            reason: format!("remote search task failed: {err}"),
            caused_by: None,
        })?;
        match res {
            Ok(mut val) => {
                prefix_search_response(&alias, &mut val);
                answers.push(val);
            }
            Err(err) if skip_unavailable && err.is_unavailable() => {
                skipped_clusters += 1;
            }
            Err(err) => return Err(err.into_error()),
        }
    }

    if answers.is_empty() {
        return Ok(serde_json::to_vec(&empty_search_response(
            total_clusters,
            skipped_clusters,
            status,
        ))
        .unwrap_or_default());
    }

    let clusters = clusters_json(
        total_clusters,
        total_clusters.saturating_sub(skipped_clusters),
        skipped_clusters,
    );

    if total_clusters == 1 {
        let mut single = answers.swap_remove(0);
        if let Some(obj) = single.as_object_mut() {
            obj.insert("_clusters".to_owned(), clusters);
            if let Some(code) = status {
                obj.insert("status".to_owned(), json!(code));
            }
        }
        return serde_json::to_vec(&single).map_err(|err| QuorixError::Internal {
            reason: format!("failed to serialize remote search response: {err}"),
            caused_by: None,
        });
    }

    let (mut merged, order) = merge_search_with_collapse(
        &answers,
        &merge_spec,
        &original_query,
        &[],
        0,
        collapse_field,
    )
    .map_err(illegal)?;

    if should_expand
        && let Some(collapse) = validated_collapse.as_ref()
        && let Some(hits) = merged
            .pointer_mut("/hits/hits")
            .and_then(Value::as_array_mut)
        && !hits.is_empty()
    {
        let group_params: BTreeMap<String, String> = params
            .iter()
            .filter(|(k, _)| GROUP_PARAMS.contains(&k.as_str()))
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        let max_conc = collapse
            .spec
            .max_concurrent_group_searches
            .unwrap_or(DEFAULT_MAX_CONCURRENT_GROUP_SEARCHES);
        expand_collapse_inner_hits(
            engine,
            split,
            &collapse.spec.field,
            merge_spec.get("query"),
            merge_spec.get("post_filter"),
            &collapse.inner_defs,
            max_conc,
            &group_params,
            hits,
            local_fn,
        )
        .await?;
    }

    if let Some(obj) = merged.as_object_mut() {
        obj.insert("_clusters".to_owned(), clusters);
        if let Some(code) = status {
            obj.insert("status".to_owned(), json!(code));
        }
    }
    Ok(order.to_json_bytes(&merged))
}

/// Public entry for `DELETE` / `GET` checks used by `access.rs`.
#[must_use]
pub fn decode_cross_pit_for_access(engine: &SingleNodeEngine, pit_id: &str) -> Option<CrossId> {
    decode_remote_cursor(engine, pit_id).filter(CrossId::has_remote)
}

type RemoteScrollTable =
    Arc<crate::engine_state::Contexts<Arc<tokio::sync::Mutex<RemoteScrollState>>>>;
type RemotePitTable = Arc<crate::engine_state::Contexts<RemotePitState>>;

static REMOTE_SCROLL_CONTEXTS: std::sync::LazyLock<
    std::sync::Mutex<std::collections::HashMap<u64, RemoteScrollTable>>,
> = std::sync::LazyLock::new(|| std::sync::Mutex::new(std::collections::HashMap::new()));

static REMOTE_PIT_CONTEXTS: std::sync::LazyLock<
    std::sync::Mutex<std::collections::HashMap<u64, RemotePitTable>>,
> = std::sync::LazyLock::new(|| std::sync::Mutex::new(std::collections::HashMap::new()));

/// Returns the coordinator-held multi-cluster scroll context table for `engine`.
pub(crate) fn remote_scroll_contexts(engine: &SingleNodeEngine) -> RemoteScrollTable {
    REMOTE_SCROLL_CONTEXTS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .entry(engine.instance_id())
        .or_default()
        .clone()
}

/// Returns the coordinator-held remote PIT owner record table for `engine`.
pub(crate) fn remote_pit_contexts(engine: &SingleNodeEngine) -> RemotePitTable {
    REMOTE_PIT_CONTEXTS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .entry(engine.instance_id())
        .or_default()
        .clone()
}

pub(crate) fn sweep_remote_contexts(engine_id: u64, now: Instant) {
    let scroll = REMOTE_SCROLL_CONTEXTS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&engine_id)
        .cloned();
    if let Some(table) = scroll {
        table.sweep(now);
    }
    let pit = REMOTE_PIT_CONTEXTS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&engine_id)
        .cloned();
    if let Some(table) = pit {
        table.sweep(now);
    }
}

pub(crate) fn scroll_context_count(engine_id: u64) -> usize {
    REMOTE_SCROLL_CONTEXTS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&engine_id)
        .map_or(0, |t| t.len())
}

pub(crate) fn pit_context_count(engine_id: u64) -> usize {
    REMOTE_PIT_CONTEXTS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&engine_id)
        .map_or(0, |t| t.len())
}

pub(crate) fn release_remote_contexts(engine_id: u64) {
    REMOTE_SCROLL_CONTEXTS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&engine_id);
    REMOTE_PIT_CONTEXTS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&engine_id);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interleaved_shard_doc_matches_sorted_reference_and_rejects_above_js_safe_int() {
        // Reject values that JavaScript JSON clients would round (`> 2^53`).
        let over = (MAX_SAFE_JSON_INT / 3) + 1;
        assert!(pack_shard_doc(0, 3, over).is_err());
        assert_eq!(
            pack_shard_doc(2, 3, MAX_SAFE_JSON_INT / 3).expect("exact 2^53"),
            MAX_SAFE_JSON_INT
        );
        assert!(pack_shard_doc(0, 3, -1).is_err());
        assert!(pack_shard_doc(3, 3, 0).is_err());
        assert!(unpack_shard_doc_cursor(MAX_SAFE_JSON_INT + 1, 3, 0, false).is_err());
        assert!(unpack_shard_doc_cursor(-1, 3, 0, true).is_err());

        // Exact boundary at 2^53 is accepted and round-trips cleanly.
        assert_eq!(pack_shard_doc(0, 2, 1i64 << 52).expect("exact"), 1i64 << 53);

        // Deterministic PRNG checking raw 0, gaps, last doc, tie-breaker with equal & missing keys.
        let mut seed: u64 = 0x9e37_79b9_7f4a_7c15;
        let mut next = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            seed >> 33
        };

        for n in [2usize, 3, 5] {
            for desc in [false, true] {
                for &tie_breaker in &[false, true] {
                    let mut docs: Vec<(Option<i64>, usize, i64)> = Vec::new();
                    for slot in 0..n {
                        // Always include raw 0 so lower boundary is exercised.
                        let mut raw = 0i64;
                        let count = 4 + (next() as usize % 5);
                        for _ in 0..count {
                            let group = if tie_breaker {
                                match next() % 4 {
                                    0 => None,
                                    1 => Some(1),
                                    2 => Some(2),
                                    _ => Some(1),
                                }
                            } else {
                                Some(0)
                            };
                            docs.push((group, slot, raw));
                            raw += 1 + (next() as i64 % 3);
                        }
                    }

                    // Reference global order: (group ASC missing last, packed_shard_doc ASC/DESC).
                    let cmp_group = |a: &Option<i64>, b: &Option<i64>| match (a, b) {
                        (None, None) => std::cmp::Ordering::Equal,
                        (None, Some(_)) => std::cmp::Ordering::Greater,
                        (Some(_), None) => std::cmp::Ordering::Less,
                        (Some(x), Some(y)) => x.cmp(y),
                    };
                    let mut reference = docs.clone();
                    reference.sort_by(|a, b| {
                        let pa = pack_shard_doc(a.1, n, a.2).expect("pack a");
                        let pb = pack_shard_doc(b.1, n, b.2).expect("pack b");
                        cmp_group(&a.0, &b.0)
                            .then_with(|| if desc { pb.cmp(&pa) } else { pa.cmp(&pb) })
                    });

                    for page_size in [1usize, 2, 3] {
                        let mut seen = Vec::new();
                        let mut cursor: Option<(Option<i64>, i64)> = None;
                        for _ in 0..reference.len() + 2 {
                            let mut page_candidates = Vec::new();
                            for slot in 0..n {
                                let sa_raw = cursor.map(|(_, c)| {
                                    unpack_shard_doc_cursor(c, n, slot, desc).expect("unpack")
                                });
                                let mut hits: Vec<(Option<i64>, usize, i64)> = docs
                                    .iter()
                                    .copied()
                                    .filter(|d| d.1 == slot)
                                    .filter(|d| match (cursor, sa_raw) {
                                        (None, _) => true,
                                        (Some((cg, _)), Some(sr)) => match cmp_group(&d.0, &cg) {
                                            std::cmp::Ordering::Greater => true,
                                            std::cmp::Ordering::Less => false,
                                            std::cmp::Ordering::Equal => {
                                                if desc {
                                                    d.2 < sr
                                                } else {
                                                    d.2 > sr
                                                }
                                            }
                                        },
                                        _ => unreachable!(),
                                    })
                                    .collect();
                                hits.sort_by(|a, b| {
                                    cmp_group(&a.0, &b.0).then_with(|| {
                                        if desc { b.2.cmp(&a.2) } else { a.2.cmp(&b.2) }
                                    })
                                });
                                hits.truncate(page_size);
                                page_candidates.extend(hits);
                            }
                            page_candidates.sort_by(|a, b| {
                                let pa = pack_shard_doc(a.1, n, a.2).expect("pa");
                                let pb = pack_shard_doc(b.1, n, b.2).expect("pb");
                                cmp_group(&a.0, &b.0)
                                    .then_with(|| if desc { pb.cmp(&pa) } else { pa.cmp(&pb) })
                            });
                            page_candidates.truncate(page_size);
                            if page_candidates.is_empty() {
                                break;
                            }
                            let last = *page_candidates.last().expect("last");
                            cursor = Some((last.0, pack_shard_doc(last.1, n, last.2).expect("c")));
                            seen.extend(page_candidates);
                        }
                        assert_eq!(
                            seen, reference,
                            "n={n} desc={desc} tie={tie_breaker} page_size={page_size}"
                        );
                    }
                }
            }
        }
    }
}
