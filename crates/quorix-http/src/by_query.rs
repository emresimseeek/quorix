//! `_reindex`, `_update_by_query` and `_delete_by_query`.
//!
//! A request reads every matching document in batches from one fixed view of the source
//! segments and writes the batches to the destination. Slices run in parallel as child tasks.
//! Every request is a task of the node registry, so it can be listed, cancelled and rethrottled;
//! the result of a request with `wait_for_completion=false` is kept for `GET _tasks/<id>`.

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use hyper::StatusCode;
use quorix_common::{CancellationToken, QuorixError, QuorixResult, SecurityContext};
use quorix_query::{BoolQuery, CompiledSourceMutator, CtxOp, Query, ScriptSpec, SliceQuery};
use quorix_search::{
    ACTION_DELETE_BY_QUERY, ACTION_REINDEX, ACTION_UPDATE_BY_QUERY, SearchRequest, SortValue,
    SourceFilter, TASK_TYPE_TRANSPORT, TaskGuard, TaskOwner, TaskRegistry, TaskSpec, TaskStatus,
    ThrottleHandle,
};
use serde_json::{Map, Value, json};
use tokio::runtime::Handle;
use tokio::sync::watch;

use crate::engine::{
    RefreshPolicy, SearchScope, SingleNodeEngine, WriteBatch, WriteOptions, WriteResult,
};
use crate::server::HttpRequestContext;

/// Id of the node that runs the tasks of this process; it never changes once it is known.
static LOCAL_ID: OnceLock<String> = OnceLock::new();
/// The node that runs the tasks of this process, as the cluster state describes it now.
static LOCAL_NODE: std::sync::RwLock<Option<Arc<quorix_common::ClusterNode>>> =
    std::sync::RwLock::new(None);

/// Names the node that owns the tasks. The id of the first call stays; the description is
/// replaced when the cluster state tells more (name and address are known only after the join).
pub(crate) fn register_local_node(node: &Arc<quorix_common::ClusterNode>) {
    let _ = LOCAL_ID.set(node.id.as_str().to_owned());
    let mut held = LOCAL_NODE.write().unwrap_or_else(|p| p.into_inner());
    if !held.as_ref().is_some_and(|have| Arc::ptr_eq(have, node)) {
        *held = Some(Arc::clone(node));
    }
}

/// Default [`crate::engine_hooks::LocalNodeHook`] forwarding node descriptors to task state.
pub(crate) struct DefaultLocalNodeHook;

impl crate::engine_hooks::LocalNodeHook for DefaultLocalNodeHook {
    fn on_local_node(&self, node: &Arc<quorix_common::ClusterNode>) {
        register_local_node(node);
    }
}

fn local_node() -> Option<Arc<quorix_common::ClusterNode>> {
    LOCAL_NODE.read().unwrap_or_else(|p| p.into_inner()).clone()
}

/// Id of the node that runs every task of this process.
pub(crate) fn node_id() -> &'static str {
    LOCAL_ID.get().map_or("quorix-node-1", String::as_str)
}

/// Address, host and roles of the owner of the tasks, as `_tasks` prints them.
pub(crate) fn node_json() -> Value {
    match local_node() {
        Some(node) => json!({
            "name": node.name,
            "transport_address": node.data_addr,
            "host": crate::cluster_view::host_of(&node.data_addr),
            "ip": node.data_addr,
            "roles": node.roles,
        }),
        None => json!({
            "name": "quorix-node-1",
            "transport_address": "127.0.0.1:9300",
            "host": "127.0.0.1",
            "ip": "127.0.0.1:9300",
            "roles": ["cluster_manager", "data", "ingest"],
        }),
    }
}

/// Reason shown for a task that was stopped through `_cancel`.
const CANCEL_REASON: &str = "by user request";

/// Finished tasks that keep their result for `GET _tasks/<id>`.
const MAX_FINISHED_TASKS: usize = 1024;

/// Slices that `slices=auto` never exceeds.
const AUTO_SLICE_CEILING: usize = 20;

/// Batch size of the source reads when the request names none.
const DEFAULT_BATCH_SIZE: usize = 1000;
const MAX_BULK_RETRIES: usize = 10;
const BULK_RETRY_BASE_MS: u64 = 50;
// Match OpenSearch's multi-second backoff window so a temporary 429 block clears before giving up.
const BULK_RETRY_MAX_MS: u64 = 10_000;
/// Upper bound on one cross-node `_bulk` request body (always allows at least one document).
const MAX_CLUSTER_BULK_BYTES: usize = 10 * 1024 * 1024;

fn should_flush_cluster_batch(current_bytes: usize, next_bytes: usize, has_items: bool) -> bool {
    has_items && current_bytes.saturating_add(next_bytes) > MAX_CLUSTER_BULK_BYTES
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// `_reindex`.
    Reindex,
    /// `_update_by_query`.
    Update,
    /// `_delete_by_query`.
    Delete,
}

impl Kind {
    fn action(self) -> &'static str {
        match self {
            Self::Reindex => ACTION_REINDEX,
            Self::Update => ACTION_UPDATE_BY_QUERY,
            Self::Delete => ACTION_DELETE_BY_QUERY,
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Shared state: task registry, running tasks, kept results
// ---------------------------------------------------------------------------------------------

/// Registry of the tasks of this node.
pub(crate) fn registry() -> &'static Arc<TaskRegistry> {
    static REGISTRY: OnceLock<Arc<TaskRegistry>> = OnceLock::new();
    REGISTRY.get_or_init(|| {
        let node = local_node();
        let reg = match node.as_deref() {
            Some(node) => TaskRegistry::new(node_id(), node.name.as_str(), node.roles.clone()),
            None => registry_of(None),
        };
        Arc::new(reg)
    })
}

fn registry_of(node: Option<&quorix_common::ClusterNode>) -> TaskRegistry {
    match node {
        Some(node) => TaskRegistry::new(node.id.as_str(), node.name.as_str(), node.roles.clone()),
        None => TaskRegistry::new(
            node_id(),
            "quorix-node-1",
            ["cluster_manager", "data", "ingest"]
                .map(str::to_owned)
                .to_vec(),
        ),
    }
}

fn live_tasks() -> &'static Mutex<HashMap<String, Arc<LiveTask>>> {
    static LIVE: OnceLock<Mutex<HashMap<String, Arc<LiveTask>>>> = OnceLock::new();
    LIVE.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Result of a finished task that asked for its result to be kept.
#[derive(Debug, Clone)]
pub(crate) struct FinishedTask {
    pub owner: TaskOwner,
    pub task: Value,
    pub response: Option<Value>,
    pub error: Option<Value>,
}

#[derive(Default)]
struct FinishedStore {
    order: VecDeque<String>,
    tasks: HashMap<String, FinishedTask>,
}

fn finished_tasks() -> &'static Mutex<FinishedStore> {
    static FINISHED: OnceLock<Mutex<FinishedStore>> = OnceLock::new();
    FINISHED.get_or_init(|| Mutex::new(FinishedStore::default()))
}

/// Keeps the result of task `id`; returns the tasks that fell out of the bound.
pub(crate) fn store_finished(id: &str, task: FinishedTask) -> Vec<String> {
    let mut store = finished_tasks()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if store.tasks.insert(id.to_owned(), task).is_none() {
        store.order.push_back(id.to_owned());
    }
    let mut evicted = Vec::new();
    while store.order.len() > MAX_FINISHED_TASKS {
        if let Some(oldest) = store.order.pop_front() {
            store.tasks.remove(&oldest);
            evicted.push(oldest);
        }
    }
    evicted
}

/// Kept result of the finished task `id`.
pub(crate) fn finished_task(id: &str) -> Option<FinishedTask> {
    finished_tasks()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .tasks
        .get(id)
        .cloned()
}

/// Running by-query task `id`.
pub(crate) fn live_task(id: &str) -> Option<Arc<LiveTask>> {
    live_tasks()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .get(id)
        .cloned()
}

// ---------------------------------------------------------------------------------------------
// Progress of a running task
// ---------------------------------------------------------------------------------------------

#[derive(Default)]
struct Counters {
    total: AtomicU64,
    updated: AtomicU64,
    created: AtomicU64,
    deleted: AtomicU64,
    batches: AtomicU64,
    version_conflicts: AtomicU64,
    noops: AtomicU64,
    bulk_retries: AtomicU64,
}

/// Progress of one slice, or of the whole request when it is not sliced.
struct Worker {
    slice_id: AtomicU64,
    counters: Counters,
    throttle: ThrottleHandle,
    cancel: CancellationToken,
    done: AtomicBool,
    timed_out: AtomicBool,
}

const NO_SLICE: u64 = u64::MAX;

impl Worker {
    fn new(slice: Option<usize>, requests_per_second: f64, cancel: CancellationToken) -> Self {
        Self {
            slice_id: AtomicU64::new(slice.map_or(NO_SLICE, |s| s as u64)),
            counters: Counters::default(),
            throttle: ThrottleHandle::new(requests_per_second),
            cancel,
            done: AtomicBool::new(false),
            timed_out: AtomicBool::new(false),
        }
    }

    fn successfully_processed(&self) -> u64 {
        let c = &self.counters;
        c.updated.load(Ordering::Relaxed)
            + c.created.load(Ordering::Relaxed)
            + c.deleted.load(Ordering::Relaxed)
    }

    fn snapshot(&self) -> Snapshot {
        let c = &self.counters;
        let slice = self.slice_id.load(Ordering::Relaxed);
        Snapshot {
            slice_id: (slice != NO_SLICE).then_some(slice),
            total: c.total.load(Ordering::Relaxed),
            updated: c.updated.load(Ordering::Relaxed),
            created: c.created.load(Ordering::Relaxed),
            deleted: c.deleted.load(Ordering::Relaxed),
            batches: c.batches.load(Ordering::Relaxed),
            version_conflicts: c.version_conflicts.load(Ordering::Relaxed),
            noops: c.noops.load(Ordering::Relaxed),
            bulk_retries: c.bulk_retries.load(Ordering::Relaxed),
            throttled_millis: self.throttle.throttled_millis(),
            requests_per_second: self.throttle.requests_per_second(),
            throttled_until_millis: self.throttle.throttled_until_millis(),
        }
    }

    fn canceled(&self) -> Option<&'static str> {
        self.cancel.is_cancelled().then_some(CANCEL_REASON)
    }
}

#[derive(Debug, Clone, Copy)]
struct Snapshot {
    slice_id: Option<u64>,
    total: u64,
    updated: u64,
    created: u64,
    deleted: u64,
    batches: u64,
    version_conflicts: u64,
    noops: u64,
    bulk_retries: u64,
    throttled_millis: u64,
    requests_per_second: f64,
    throttled_until_millis: u64,
}

impl Snapshot {
    /// Sum of the slices, like the status of the request that coordinates them.
    fn merge(slices: &[Snapshot]) -> Snapshot {
        let mut merged = Snapshot {
            slice_id: None,
            total: 0,
            updated: 0,
            created: 0,
            deleted: 0,
            batches: 0,
            version_conflicts: 0,
            noops: 0,
            bulk_retries: 0,
            throttled_millis: 0,
            requests_per_second: 0.0,
            throttled_until_millis: u64::MAX,
        };
        let mut unlimited = false;
        for s in slices {
            merged.total += s.total;
            merged.updated += s.updated;
            merged.created += s.created;
            merged.deleted += s.deleted;
            merged.batches += s.batches;
            merged.version_conflicts += s.version_conflicts;
            merged.noops += s.noops;
            merged.bulk_retries += s.bulk_retries;
            merged.throttled_millis += s.throttled_millis;
            if s.requests_per_second <= 0.0 {
                unlimited = true;
            } else {
                merged.requests_per_second += s.requests_per_second;
            }
            merged.throttled_until_millis =
                merged.throttled_until_millis.min(s.throttled_until_millis);
        }
        if unlimited {
            merged.requests_per_second = -1.0;
        }
        if merged.throttled_until_millis == u64::MAX {
            merged.throttled_until_millis = 0;
        }
        merged
    }
}

/// `requests_per_second` as OpenSearch prints a float (`-1.0` when unlimited).
fn float_value(value: f64) -> Value {
    let rounded = format!("{}", value as f32).parse::<f64>().unwrap_or(value);
    serde_json::Number::from_f64(rounded).map_or(Value::Null, Value::Number)
}

fn status_map(
    snap: &Snapshot,
    canceled: Option<&str>,
    slices: Option<Vec<Value>>,
    include_updated: bool,
    include_created: bool,
) -> Map<String, Value> {
    let mut map = Map::new();
    if let Some(slice) = snap.slice_id {
        map.insert("slice_id".to_owned(), json!(slice));
    }
    map.insert("total".to_owned(), json!(snap.total));
    if include_updated {
        map.insert("updated".to_owned(), json!(snap.updated));
    }
    if include_created {
        map.insert("created".to_owned(), json!(snap.created));
    }
    map.insert("deleted".to_owned(), json!(snap.deleted));
    map.insert("batches".to_owned(), json!(snap.batches));
    map.insert(
        "version_conflicts".to_owned(),
        json!(snap.version_conflicts),
    );
    map.insert("noops".to_owned(), json!(snap.noops));
    map.insert(
        "retries".to_owned(),
        json!({ "bulk": snap.bulk_retries, "search": 0 }),
    );
    map.insert("throttled_millis".to_owned(), json!(snap.throttled_millis));
    map.insert(
        "requests_per_second".to_owned(),
        float_value(if canceled.is_some() || snap.requests_per_second <= 0.0 {
            -1.0
        } else {
            snap.requests_per_second
        }),
    );
    if let Some(reason) = canceled {
        map.insert("canceled".to_owned(), json!(reason));
    }
    map.insert(
        "throttled_until_millis".to_owned(),
        json!(if canceled.is_some() {
            0
        } else {
            snap.throttled_until_millis
        }),
    );
    if let Some(slices) = slices {
        map.insert("slices".to_owned(), Value::Array(slices));
    }
    map
}

fn slice_rate(requests_per_second: f64, slices: usize) -> f64 {
    if requests_per_second <= 0.0 || slices == 0 {
        -1.0
    } else {
        requests_per_second / slices as f64
    }
}

struct LiveState {
    requests_per_second: f64,
    children: Vec<(String, Arc<Worker>)>,
}

/// A by-query request that runs on this node.
pub(crate) struct LiveTask {
    kind: Kind,
    main: Worker,
    state: Mutex<LiveState>,
    done: watch::Sender<bool>,
}

impl LiveTask {
    fn child_workers(&self) -> Vec<(String, Arc<Worker>)> {
        self.state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .children
            .clone()
    }

    /// Creates and registers all slice workers atomically under the current task rate so a
    /// concurrent `_rethrottle` cannot leave later slices on the initial rate.
    fn register_children(
        &self,
        guards: Vec<(usize, TaskGuard)>,
    ) -> Vec<(usize, TaskGuard, Arc<Worker>)> {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let per_slice_rps = slice_rate(state.requests_per_second, guards.len());
        let mut registered = Vec::with_capacity(guards.len());
        for (slice, guard) in guards {
            let worker = Arc::new(Worker::new(
                Some(slice),
                per_slice_rps,
                guard.token().clone(),
            ));
            state
                .children
                .push((guard.task_id().to_owned(), Arc::clone(&worker)));
            registered.push((slice, guard, worker));
        }
        registered
    }

    /// Status of the task, with the statuses of its slices when it is sliced.
    pub(crate) fn status_json(&self, include_updated: bool, include_created: bool) -> Value {
        let children = self.child_workers();
        if children.is_empty() {
            return Value::Object(status_map(
                &self.main.snapshot(),
                self.main.canceled(),
                None,
                include_updated,
                include_created,
            ));
        }
        let snaps: Vec<Snapshot> = children.iter().map(|(_, w)| w.snapshot()).collect();
        let slices = children
            .iter()
            .zip(&snaps)
            .map(|((_, w), snap)| {
                Value::Object(status_map(
                    snap,
                    w.canceled(),
                    None,
                    include_updated,
                    include_created,
                ))
            })
            .collect();
        Value::Object(status_map(
            &Snapshot::merge(&snaps),
            self.main.canceled(),
            Some(slices),
            include_updated,
            include_created,
        ))
    }

    /// Changes the rate of the task, split over the slices that still run.
    ///
    /// Stores the new rate under the same lock that registers slice workers so a `_rethrottle`
    /// that arrives before slices are prepared applies to every slice.
    pub(crate) fn rethrottle(&self, requests_per_second: f64) {
        let rate = if requests_per_second <= 0.0 {
            -1.0
        } else {
            requests_per_second
        };
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        state.requests_per_second = rate;
        if state.children.is_empty() {
            self.main.throttle.rethrottle(rate);
            return;
        }
        let running: Vec<_> = state
            .children
            .iter()
            .filter(|(_, w)| !w.done.load(Ordering::Acquire))
            .collect();
        if running.is_empty() {
            return;
        }
        let share = slice_rate(rate, running.len());
        for (_, worker) in running {
            worker.throttle.rethrottle(share);
        }
    }

    /// Receiver that turns `true` when the task has finished.
    pub(crate) fn subscribe(&self) -> watch::Receiver<bool> {
        self.done.subscribe()
    }

    fn include_flags(&self) -> (bool, bool) {
        match self.kind {
            Kind::Reindex => (true, true),
            Kind::Update => (true, false),
            Kind::Delete => (false, false),
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Request parsing
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum VersionKind {
    Internal,
    External,
    ExternalGte,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum RoutingSpec {
    Unset,
    Keep,
    Discard,
    Set(String),
}

#[derive(Debug, Clone)]
struct Dest {
    index: String,
    create: bool,
    version_kind: VersionKind,
    routing: RoutingSpec,
    pipeline: Option<String>,
    /// `require_alias`: the index written to must be an alias.
    require_alias: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SlicesRequest {
    Count(usize),
    Auto,
}

struct Plan {
    kind: Kind,
    description: String,
    target_indices: Vec<String>,
    source_expr: String,
    ignore_unavailable: bool,
    allow_no_indices: bool,
    search_body: Vec<u8>,
    search_params: BTreeMap<String, String>,
    batch_size: usize,
    max_docs: Option<u64>,
    abort_on_conflict: bool,
    refresh: bool,
    slices: SlicesRequest,
    requests_per_second: f64,
    script: Option<ScriptSpec>,
    dest: Option<Dest>,
    pipeline: Option<String>,
    wait_for_completion: bool,
    wait_for_active_shards: Option<String>,
    /// `timeout` of the request: how long a write waits for the active copies.
    write_timeout: Option<Duration>,
    /// The cluster to read from, for `_reindex` from a remote.
    remote: Option<crate::reindex_remote::RemoteSpec>,
    /// `_source` of the remote search, as the request gave it.
    remote_source: Option<Value>,
}

fn x_content_parse(reason: impl Into<String>) -> QuorixError {
    QuorixError::Parsing {
        reason: format!(
            "{}{}",
            crate::sax::parser::XCONTENT_PARSE_PREFIX,
            reason.into()
        ),
        line: None,
        col: None,
        caused_by: None,
    }
}

fn illegal(reason: impl Into<String>) -> QuorixError {
    QuorixError::IllegalArgument {
        reason: reason.into(),
    }
}

fn internal(reason: impl Into<String>) -> QuorixError {
    QuorixError::Internal {
        reason: reason.into(),
        caused_by: None,
    }
}

fn validation(errors: &[String]) -> QuorixError {
    let list: String = errors
        .iter()
        .enumerate()
        .map(|(i, e)| format!("{}: {e};", i + 1))
        .collect();
    QuorixError::ActionRequestValidation {
        reason: format!("Validation Failed: {list}"),
    }
}

fn param_bool(params: &BTreeMap<String, String>, name: &str, default: bool) -> QuorixResult<bool> {
    match params.get(name).map(String::as_str) {
        None => Ok(default),
        Some("" | "true") => Ok(true),
        Some("false") => Ok(false),
        Some(other) => Err(illegal(format!(
            "Failed to parse value [{other}] as only [true] or [false] are allowed for parameter [{name}]"
        ))),
    }
}

fn param_int(params: &BTreeMap<String, String>, name: &str) -> QuorixResult<Option<i64>> {
    params
        .get(name)
        .map(|raw| {
            raw.trim().parse::<i64>().map_err(|_| {
                illegal(format!(
                    "Failed to parse int parameter [{name}] with value [{raw}]"
                ))
            })
        })
        .transpose()
}

fn parse_slices(params: &BTreeMap<String, String>) -> QuorixResult<Option<SlicesRequest>> {
    let Some(raw) = params.get("slices") else {
        return Ok(None);
    };
    if raw == "auto" {
        return Ok(Some(SlicesRequest::Auto));
    }
    match raw.trim().parse::<i64>() {
        Ok(n) if n >= 1 => Ok(Some(SlicesRequest::Count(n as usize))),
        _ => Err(illegal(format!(
            "[slices] must be a positive integer or the string \"auto\", but was [{raw}]"
        ))),
    }
}

/// `requests_per_second` of the request; `-1.0` means unlimited.
fn parse_requests_per_second(raw: &str) -> QuorixResult<f64> {
    let message =
        "[requests_per_second] must be a float greater than 0. Use -1 to disable throttling.";
    let value: f32 = raw.trim().parse().map_err(|_| illegal(message))?;
    if value == -1.0 {
        return Ok(-1.0);
    }
    if value.is_nan() || value <= 0.0 {
        return Err(illegal(message));
    }
    Ok(if value.is_infinite() {
        -1.0
    } else {
        f64::from(value)
    })
}

/// Parses a rate given by a client of `_rethrottle`.
pub(crate) fn rethrottle_rate(params: &BTreeMap<String, String>) -> QuorixResult<f64> {
    match params.get("requests_per_second") {
        Some(raw) => parse_requests_per_second(raw),
        None => Err(illegal("requests_per_second is a required parameter")),
    }
}

fn set_max_docs(current: &mut Option<i64>, value: i64) -> QuorixResult<()> {
    if let Some(existing) = *current
        && existing != value
    {
        return Err(illegal(format!(
            "[max_docs] set to two different values [{existing}] and [{value}]"
        )));
    }
    if value < 0 {
        return Err(x_content_parse(format!(
            "[max_docs] parameter cannot be negative, found [{value}]"
        )));
    }
    *current = Some(value);
    Ok(())
}

fn parse_conflicts(value: &Value) -> QuorixResult<bool> {
    let text = value
        .as_str()
        .ok_or_else(|| illegal("[conflicts] must be a string"))?;
    match text {
        "proceed" => Ok(false),
        "abort" => Ok(true),
        other => Err(illegal(format!(
            "conflicts may only be \"proceed\" or \"abort\" but was [{other}]"
        ))),
    }
}

/// Replaces a `{"id": ...}` script by the stored script it names, keeping the request params.
fn resolve_stored_script(engine: &SingleNodeEngine, value: Value) -> QuorixResult<Value> {
    let Value::Object(map) = &value else {
        return Ok(value);
    };
    let Some(id) = map.get("id").and_then(Value::as_str) else {
        return Ok(value);
    };
    let Some(record) = engine.try_get_stored_script(id)? else {
        return Err(QuorixError::ResourceNotFound {
            resource_type: "script".to_owned(),
            resource_id: id.to_owned(),
            reason: format!("unable to find script [{id}] in cluster state"),
        });
    };
    let mut resolved = Map::new();
    resolved.insert("lang".to_owned(), json!(record.lang));
    resolved.insert("source".to_owned(), json!(record.source));
    if let Some(params) = map.get("params") {
        resolved.insert("params".to_owned(), params.clone());
    }
    Ok(Value::Object(resolved))
}

fn body_object(ctx: &HttpRequestContext) -> QuorixResult<Option<Map<String, Value>>> {
    if ctx.effective_body.trim_ascii().is_empty() {
        return Ok(None);
    }
    match serde_json::from_slice::<Value>(&ctx.effective_body) {
        Ok(Value::Object(map)) => Ok(Some(map)),
        Ok(_) => Err(QuorixError::Parsing {
            reason: "Failed to parse request body: expected a JSON object".to_owned(),
            line: None,
            col: None,
            caused_by: None,
        }),
        Err(err) => Err(QuorixError::Parsing {
            reason: format!("Failed to parse request body: {err}"),
            line: None,
            col: None,
            caused_by: None,
        }),
    }
}

fn string_list(value: &Value, name: &str) -> QuorixResult<Vec<String>> {
    match value {
        Value::String(text) => Ok(text
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .collect()),
        Value::Array(items) => Ok(items
            .iter()
            .map(|item| item.as_str().map(str::to_owned))
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| {
                illegal(format!(
                    "Expected [{name}] to be a list or a string but was [{value}]"
                ))
            })?),
        other => Err(illegal(format!(
            "Expected [{name}] to be a list or a string but was [{other}]"
        ))),
    }
}

/// Search parameters of the URL that shape the query of the source read.
const SEARCH_PARAMS: [&str; 9] = [
    "routing",
    "preference",
    "q",
    "df",
    "default_operator",
    "analyzer",
    "lenient",
    "analyze_wildcard",
    "sort",
];

fn search_params(params: &BTreeMap<String, String>) -> BTreeMap<String, String> {
    SEARCH_PARAMS
        .iter()
        .filter_map(|name| params.get(*name).map(|v| ((*name).to_owned(), v.clone())))
        .collect()
}

fn describe_indices(indices: &[String]) -> String {
    if indices.is_empty() {
        "[all indices]".to_owned()
    } else {
        format!("[{}]", indices.join(", "))
    }
}

/// Fields of the request that are common to the three operations.
struct Common {
    refresh: bool,
    slices: Option<SlicesRequest>,
    requests_per_second: f64,
    url_max_docs: Option<i64>,
    wait_for_completion: bool,
    wait_for_active_shards: Option<String>,
    write_timeout: Option<Duration>,
}

fn parse_common(params: &BTreeMap<String, String>) -> QuorixResult<Common> {
    let slices = parse_slices(params)?;
    let url_max_docs = param_int(params, "max_docs")?;
    if let (Some(max_docs), Some(SlicesRequest::Count(n))) = (url_max_docs, slices)
        && max_docs >= 0
        && (max_docs as usize) < n
    {
        return Err(illegal("[max_docs] should be >= [slices]"));
    }
    if let Some(max_docs) = url_max_docs
        && max_docs < 0
    {
        return Err(illegal(format!(
            "[max_docs] parameter cannot be negative, found [{max_docs}]"
        )));
    }
    Ok(Common {
        refresh: param_bool(params, "refresh", false)?,
        slices,
        requests_per_second: match params.get("requests_per_second") {
            Some(raw) => parse_requests_per_second(raw)?,
            None => -1.0,
        },
        url_max_docs,
        wait_for_completion: param_bool(params, "wait_for_completion", true)?,
        wait_for_active_shards: params.get("wait_for_active_shards").cloned(),
        write_timeout: match params.get("timeout") {
            Some(raw) => crate::search_dsl::parse_timeout(raw)?,
            None => None,
        },
    })
}

/// `max_docs` must cover at least one document per slice when slicing is requested (or 1 when
/// unsliced).
fn check_max_docs_for_slices(
    max_docs: Option<i64>,
    slices: Option<SlicesRequest>,
) -> QuorixResult<()> {
    let Some(max) = max_docs else {
        return Ok(());
    };
    if max == -1 {
        return Ok(());
    }
    let slice_count = match slices {
        None => 1,
        Some(SlicesRequest::Count(n)) => i64::try_from(n).unwrap_or(i64::MAX),
        Some(SlicesRequest::Auto) => return Ok(()),
    };
    if max >= 0 && max < slice_count {
        return Err(illegal("[max_docs] should be >= [slices]"));
    }
    Ok(())
}

fn finish_validation(
    mut errors: Vec<String>,
    max_docs: Option<i64>,
    has_manual_slice: bool,
    slices: Option<SlicesRequest>,
    body: &Map<String, Value>,
) -> Vec<String> {
    if body.contains_key("from") {
        errors.push("from is not supported in this context".to_owned());
    }
    if body.contains_key("stored_fields") {
        errors.push("stored_fields is not supported in this context".to_owned());
    }
    if let Some(m) = max_docs
        && m != -1
        && m <= 0
    {
        errors.push(format!(
            "maxDocs should be greater than 0 if the request is limited to some number of documents or -1 if it isn't but it was [{m}]"
        ));
    }
    if has_manual_slice && !matches!(slices, None | Some(SlicesRequest::Count(1))) {
        errors.push("can't specify both manual and automatic slicing at the same time".to_owned());
    }
    errors
}

fn parse_by_query(
    engine: &SingleNodeEngine,
    kind: Kind,
    ctx: &HttpRequestContext,
) -> QuorixResult<Plan> {
    let params = &ctx.query.extra;
    let mut body = body_object(ctx)?.unwrap_or_default();
    let index_expr = ctx.matched.param("index").unwrap_or("_all").to_owned();
    let indices = string_list(&Value::String(index_expr.clone()), "index")?;

    let mut abort_on_conflict = true;
    if let Some(value) = body.remove("conflicts") {
        abort_on_conflict = parse_conflicts(&value)?;
    }
    let mut script = None;
    if kind == Kind::Update
        && let Some(value) = body.remove("script")
    {
        script = Some(crate::core_extra_handler::parse_script_value(
            &resolve_stored_script(engine, value)?,
        )?);
    }
    let mut max_docs: Option<i64> = None;
    if let Some(value) = body.remove("max_docs") {
        let n = value
            .as_f64()
            .ok_or_else(|| illegal("[max_docs] must be a number"))?;
        set_max_docs(&mut max_docs, n as i64)?;
    }
    if let Some(size) = param_int(params, "size")? {
        set_max_docs(&mut max_docs, size)?;
    }
    if let Some(value) = params.get("conflicts") {
        abort_on_conflict = parse_conflicts(&Value::String(value.clone()))?;
    }
    let common = parse_common(params)?;
    if let Some(n) = common.url_max_docs {
        set_max_docs(&mut max_docs, n)?;
    }

    let batch_size = match param_int(params, "scroll_size")? {
        Some(n) => n,
        None => body
            .get("size")
            .and_then(Value::as_i64)
            .unwrap_or(DEFAULT_BATCH_SIZE as i64),
    };
    let batch_size = usize::try_from(batch_size.max(1)).unwrap_or(DEFAULT_BATCH_SIZE);

    let mut errors = Vec::new();
    let has_query = body.contains_key("query") || params.contains_key("q");
    if kind == Kind::Delete && !has_query {
        errors.push("query is missing".to_owned());
    }
    check_max_docs_for_slices(max_docs, common.slices)?;
    let errors = finish_validation(
        errors,
        max_docs,
        body.contains_key("slice"),
        common.slices,
        &body,
    );
    if !errors.is_empty() {
        return Err(validation(&errors));
    }
    crate::remote_clusters::refuse_remote_write(&index_expr)?;
    let search_body = serde_json::to_vec(&Value::Object(body))
        .map_err(|e| internal(format!("failed to serialize the search body: {e}")))?;
    let label = if kind == Kind::Update {
        "update-by-query"
    } else {
        "delete-by-query"
    };
    Ok(Plan {
        kind,
        description: format!("{label} {}", describe_indices(&indices)),
        target_indices: indices,
        source_expr: index_expr,
        ignore_unavailable: param_bool(params, "ignore_unavailable", false)?,
        allow_no_indices: param_bool(params, "allow_no_indices", true)?,
        search_body,
        search_params: search_params(params),
        batch_size,
        max_docs: max_docs.filter(|m| *m > 0).map(|m| m as u64),
        abort_on_conflict,
        refresh: common.refresh,
        slices: common.slices.unwrap_or(SlicesRequest::Count(1)),
        requests_per_second: common.requests_per_second,
        script,
        dest: None,
        pipeline: params.get("pipeline").cloned(),
        wait_for_completion: common.wait_for_completion,
        wait_for_active_shards: common.wait_for_active_shards.clone(),
        write_timeout: common.write_timeout,
        remote: None,
        remote_source: None,
    })
}

/// Keys of the `source` object that are not part of a search body.
const REINDEX_SOURCE_KEYS: &[&str] = &["index", "remote", "type"];

/// Keys a search body knows.
const SEARCH_BODY_KEYS: &[&str] = &[
    "from",
    "size",
    "timeout",
    "terminate_after",
    "query",
    "post_filter",
    "min_score",
    "version",
    "seq_no_primary_term",
    "explain",
    "_source",
    "stored_fields",
    "docvalue_fields",
    "fields",
    "script_fields",
    "derived",
    "script",
    "ignore_failure",
    "sort",
    "track_scores",
    "include_named_queries_score",
    "track_total_hits",
    "indices_boost",
    "aggregations",
    "aggs",
    "highlight",
    "suggest",
    "rescore",
    "stats",
    "ext",
    "profile",
    "search_after",
    "collapse",
    "slice",
    "pit",
    "search_pipeline",
    "verbose_pipeline",
];

/// Fields of `dest`.
const REINDEX_DEST_KEYS: &[&str] = &[
    "index",
    "type",
    "routing",
    "op_type",
    "pipeline",
    "version_type",
];

/// The checks the object parsers of OpenSearch make on `source` and `dest` before anything else.
fn check_reindex_fields(
    source: &Map<String, Value>,
    dest: &Map<String, Value>,
) -> QuorixResult<()> {
    for (key, value) in source {
        if REINDEX_SOURCE_KEYS.contains(&key.as_str()) || SEARCH_BODY_KEYS.contains(&key.as_str()) {
            continue;
        }
        let token = match value {
            Value::Object(_) => "START_OBJECT",
            Value::Array(_) => "START_ARRAY",
            Value::String(_) => "VALUE_STRING",
            Value::Number(_) => "VALUE_NUMBER",
            Value::Bool(_) => "VALUE_BOOLEAN",
            Value::Null => "VALUE_NULL",
        };
        return Err(QuorixError::Parsing {
            reason: format!("Unknown key for a {token} in [{key}]."),
            line: None,
            col: None,
            caused_by: None,
        });
    }
    if let Some(Value::String(text)) = source.get("size")
        && text.trim().parse::<i64>().is_err()
    {
        return Err(QuorixError::Parsing {
            reason: "[size] failed to parse".to_owned(),
            line: None,
            col: None,
            caused_by: Some(Box::new(quorix_common::CausedBy::new(
                "number_format_exception",
                format!("For input string: \"{text}\""),
            ))),
        });
    }
    if let Some(key) = dest
        .keys()
        .find(|key| !REINDEX_DEST_KEYS.contains(&key.as_str()))
    {
        return Err(QuorixError::Parsing {
            reason: format!(
                "{}[reindex] failed to parse field [dest]",
                crate::sax::parser::XCONTENT_PARSE_PREFIX
            ),
            line: None,
            col: None,
            caused_by: Some(Box::new(quorix_common::CausedBy::new(
                "x_content_parse_exception",
                format!("[dest] unknown field [{key}]"),
            ))),
        });
    }
    Ok(())
}

fn parse_reindex(engine: &SingleNodeEngine, ctx: &HttpRequestContext) -> QuorixResult<Plan> {
    let params = &ctx.query.extra;
    if params.contains_key("pipeline") {
        return Err(illegal(
            "_reindex doesn't support [pipeline] as a query parameter. Specify it in the [dest] object instead.",
        ));
    }
    let mut root = body_object(ctx)?.ok_or_else(|| illegal("request body is required"))?;
    let mut abort_on_conflict = true;
    let mut max_docs: Option<i64> = None;
    let mut script = None;
    let mut source: Map<String, Value> = Map::new();
    let mut dest_body: Map<String, Value> = Map::new();
    if let Some(value) = root.remove("source") {
        source = value
            .as_object()
            .cloned()
            .ok_or_else(|| illegal("[source] must be an object"))?;
    }
    if let Some(value) = root.remove("dest") {
        dest_body = value
            .as_object()
            .cloned()
            .ok_or_else(|| illegal("[dest] must be an object"))?;
    }
    for body in [&mut source, &mut dest_body] {
        if let Some(index) = body.get_mut("index") {
            crate::index_date_math::resolve_json_names(index)?;
        }
    }
    for key in ["size", "max_docs"] {
        if let Some(value) = root.remove(key) {
            let n = value
                .as_f64()
                .ok_or_else(|| illegal(format!("[{key}] must be a number")))?;
            set_max_docs(&mut max_docs, n as i64)?;
        }
    }
    if let Some(value) = root.remove("script") {
        script = Some(crate::core_extra_handler::parse_script_value(
            &resolve_stored_script(engine, value)?,
        )?);
    }
    if let Some(value) = root.remove("conflicts") {
        abort_on_conflict = parse_conflicts(&value)?;
    }
    if let Some(unknown) = root.keys().next() {
        return Err(QuorixError::Parsing {
            reason: format!("[reindex] unknown field [{unknown}]"),
            line: None,
            col: None,
            caused_by: None,
        });
    }

    check_reindex_fields(&source, &dest_body)?;
    let indices = match source.remove("index") {
        Some(value) => string_list(&value, "index")?,
        None => Vec::new(),
    };
    let remote = match source.remove("remote") {
        Some(value) => Some(crate::reindex_remote::parse_remote(&value, &mut source)?),
        None => None,
    };
    let remote_source = source.get("_source").cloned();

    let mut dest = Dest {
        require_alias: false,
        index: String::new(),
        create: false,
        version_kind: VersionKind::Internal,
        routing: RoutingSpec::Unset,
        pipeline: None,
    };
    let mut dest_named = false;
    if let Some(value) = dest_body.get("index") {
        dest.index = value
            .as_str()
            .ok_or_else(|| illegal("[dest][index] must be a string"))?
            .to_owned();
        dest_named = true;
    }
    crate::remote_clusters::refuse_remote_write(&dest.index)?;
    let mut routing_text: Option<String> = None;
    if let Some(value) = dest_body.get("routing") {
        routing_text = Some(
            value
                .as_str()
                .ok_or_else(|| illegal("[dest][routing] must be a string"))?
                .to_owned(),
        );
    }
    if let Some(value) = dest_body.get("op_type") {
        let text = value
            .as_str()
            .ok_or_else(|| illegal("[dest][op_type] must be a string"))?;
        match text.to_lowercase().as_str() {
            "create" => dest.create = true,
            "index" => dest.create = false,
            _ => {
                return Err(illegal(format!(
                    "opType must be 'create' or 'index', found: [{text}]"
                )));
            }
        }
    }
    if let Some(value) = dest_body.get("pipeline") {
        dest.pipeline = Some(
            value
                .as_str()
                .ok_or_else(|| illegal("[dest][pipeline] must be a string"))?
                .to_owned(),
        );
    }
    if let Some(value) = dest_body.get("version_type") {
        let text = value
            .as_str()
            .ok_or_else(|| illegal("[dest][version_type] must be a string"))?;
        dest.version_kind = match text {
            "internal" => VersionKind::Internal,
            "external" | "external_gt" => VersionKind::External,
            "external_gte" => VersionKind::ExternalGte,
            other => {
                return Err(x_content_parse(format!(
                    "[dest] failed to parse field [version_type]: No version type match [{other}]"
                )));
            }
        };
    }
    let common = parse_common(params)?;
    if let Some(n) = common.url_max_docs {
        set_max_docs(&mut max_docs, n)?;
    }

    let has_manual_slice = source.contains_key("slice");
    let source_query = source.contains_key("query");
    let source_hides = source.get("_source") == Some(&Value::Bool(false));
    let batch = source.get("size").and_then(Value::as_i64);
    let sliced = !matches!(common.slices, None | Some(SlicesRequest::Count(1)));
    check_max_docs_for_slices(max_docs, common.slices)?;
    let mut errors = finish_validation(
        Vec::new(),
        max_docs,
        has_manual_slice,
        common.slices,
        &source,
    );
    if indices.is_empty() {
        errors.push("use _all if you really want to copy from all existing indexes".to_owned());
    }
    if batch == Some(0) {
        errors.push("[size] cannot be [0] in a scroll context".to_owned());
    }
    if source_hides {
        errors.push("_source:false is not supported in this context".to_owned());
    }
    if !dest_named {
        errors.push("index must be specified".to_owned());
    } else {
        match routing_text.as_deref() {
            None => {}
            Some("keep") => dest.routing = RoutingSpec::Keep,
            Some("discard") => dest.routing = RoutingSpec::Discard,
            Some(other) if other.starts_with('=') => {
                dest.routing = RoutingSpec::Set(other[1..].to_owned());
            }
            Some(_) => errors
                .push("routing must be unset, [keep], [discard] or [=<some new value>]".to_owned()),
        }
        if remote.is_some() {
            if source_query {
                errors.push(
                    "reindex from remote sources should use RemoteInfo's query instead of source's query"
                        .to_owned(),
                );
            }
            if sliced {
                errors.push(format!(
                    "reindex from remote sources doesn't support slices > 1 but was [{}]",
                    match common.slices {
                        Some(SlicesRequest::Count(n)) => n,
                        _ => 0,
                    }
                ));
            }
        }
    }
    if !errors.is_empty() {
        return Err(validation(&errors));
    }
    if let Some(remote) = &remote {
        remote.check_allowed()?;
    }

    dest.require_alias = param_bool(params, "require_alias", false)?;
    if dest.require_alias {
        engine.require_alias_refusal(&dest.index)?;
    }
    let batch_size = usize::try_from(batch.unwrap_or(DEFAULT_BATCH_SIZE as i64).max(1))
        .unwrap_or(DEFAULT_BATCH_SIZE);
    let search_body = serde_json::to_vec(&Value::Object(source))
        .map_err(|e| internal(format!("failed to serialize the search body: {e}")))?;
    Ok(Plan {
        kind: Kind::Reindex,
        description: format!(
            "reindex from {} to [{}]",
            describe_indices(&indices),
            dest.index
        ),
        target_indices: indices.clone(),
        source_expr: indices.join(","),
        ignore_unavailable: param_bool(params, "ignore_unavailable", false)?,
        allow_no_indices: param_bool(params, "allow_no_indices", true)?,
        search_body,
        search_params: BTreeMap::new(),
        batch_size,
        max_docs: max_docs.filter(|m| *m > 0).map(|m| m as u64),
        abort_on_conflict,
        refresh: common.refresh,
        slices: common.slices.unwrap_or(SlicesRequest::Count(1)),
        requests_per_second: common.requests_per_second,
        script,
        dest: Some(dest),
        pipeline: None,
        wait_for_completion: common.wait_for_completion,
        wait_for_active_shards: common.wait_for_active_shards.clone(),
        write_timeout: common.write_timeout,
        remote,
        remote_source,
    })
}

// ---------------------------------------------------------------------------------------------
// The fixed view of the source and the reads from it
// ---------------------------------------------------------------------------------------------

/// Segments of the source as they were when the request started, with the request that reads
/// them page by page.
struct View {
    scope: Arc<SearchScope>,
    sec: SecurityContext,
    request: SearchRequest,
    slices: usize,
    manual_slice: Option<usize>,
}

#[derive(Debug, Clone)]
pub struct SourceDoc {
    pub index: String,
    pub id: String,
    pub source: Option<Vec<u8>>,
    pub routing: Option<String>,
    pub version: Option<u64>,
    pub seq_no: Option<i64>,
    pub primary_term: Option<u64>,
}

/// One page read from a cluster-wide scroll during a cross-node by-query run.
#[derive(Debug, Clone)]
pub struct ClusterPage {
    /// Scroll context id returned by the search; `None` once exhausted or closed.
    pub scroll_id: Option<String>,
    /// Documents returned in this page.
    pub docs: Vec<SourceDoc>,
    /// Total matching documents (exact on the first page).
    pub total: u64,
    /// `true` when the scroll search reported `timed_out: true`.
    pub timed_out: bool,
}

/// Cluster operations supplied by the forwarding layer when source or destination indices live
/// on different nodes.
pub trait ClusterByQuery: Send + Sync {
    /// Returns `true` when this node is fresh enough and currently holds every shard unit of
    /// `targets`, allowing the task to open one immutable local segment snapshot instead of
    /// scrolling over HTTP/JSON.
    fn can_read_local(&self, _targets: &quorix_index::ResolvedTarget) -> bool {
        false
    }

    /// Opens a scroll search with `allow_partial_search_results=false`, `seq_no_primary_term=true`,
    /// and `version=true`. `targets` carries the resolved concrete indices and their alias/routing
    /// filters so no caller can drop them when routing across nodes.
    fn scroll_first(
        &self,
        expr: &str,
        targets: &quorix_index::ResolvedTarget,
        params: BTreeMap<String, String>,
        body: Vec<u8>,
    ) -> quorix_common::BoxFuture<'_, QuorixResult<ClusterPage>>;

    /// Reads the next page of `scroll_id`. Must return `Err` if any shard failed.
    fn scroll_next(
        &self,
        scroll_id: String,
        keep_alive: String,
    ) -> quorix_common::BoxFuture<'_, QuorixResult<ClusterPage>>;

    /// Closes `scroll_id` on every participating node (invoked on every exit path).
    fn scroll_clear(&self, scroll_id: String) -> quorix_common::BoxFuture<'_, ()>;

    /// Executes one NDJSON `_bulk` batch forwarded to the primaries of all target indices.
    fn bulk(
        &self,
        params: BTreeMap<String, String>,
        ndjson: Vec<u8>,
    ) -> quorix_common::BoxFuture<'_, QuorixResult<String>>;

    /// Returns `true` when this node is the active primary for every target index in `indices`
    /// (and none are missing, ambiguous, or split across other nodes).
    fn can_write_local(&self, _indices: &[&str]) -> bool {
        false
    }

    /// Waits briefly for newly promoted local primary shards to finish opening in the engine
    /// before executing a local bulk batch (matching `call_node_http` on the local node).
    fn wait_local_primaries(&self, _timeout: Duration) -> quorix_common::BoxFuture<'_, ()> {
        Box::pin(async {})
    }

    /// Refreshes all written destination indices across every node that holds a copy.
    fn refresh(&self, indices: Vec<String>) -> quorix_common::BoxFuture<'_, QuorixResult<()>>;
}

struct ClusterView {
    targets: quorix_index::ResolvedTarget,
    request: SearchRequest,
    search_body: Value,
    slices: usize,
    manual_slice: Option<usize>,
}

const CLUSTER_SCROLL_KEEP_ALIVE_MS: u64 = 5 * 60 * 1000;

fn scroll_keep_alive_for(base_ms: u64, extra: Duration) -> String {
    let extra_ms = u64::try_from(extra.as_millis()).unwrap_or(u64::MAX);
    format!("{}ms", base_ms.saturating_add(extra_ms))
}

fn resolve_write_target_name(state: &quorix_common::ClusterState, name: &str) -> String {
    if state.index_by_name(name).is_some() {
        return name.to_owned();
    }
    if let Some(stream) = state.data_stream(name)
        && let Some(active) = stream.current_write_index()
    {
        return active.to_owned();
    }
    if let Some(bindings) = state.alias(name) {
        if let Some(write) = state.write_index_for_alias(name) {
            return write.to_owned();
        }
        if bindings.len() == 1
            && let Some(only) = bindings.keys().next()
        {
            return only.to_owned();
        }
    }
    name.to_owned()
}

fn require_concurrency(doc: &SourceDoc) -> QuorixResult<(i64, u64)> {
    match (doc.seq_no, doc.primary_term) {
        (Some(seq_no), Some(primary_term)) => Ok((seq_no, primary_term)),
        _ => Err(internal(format!(
            "by-query search hit [{}][{}] is missing [_seq_no] or [_primary_term]",
            doc.index, doc.id
        ))),
    }
}

fn require_external_version(doc: &SourceDoc) -> QuorixResult<i64> {
    let version = doc.version.ok_or_else(|| {
        internal(format!(
            "by-query search hit [{}][{}] is missing [_version]",
            doc.index, doc.id
        ))
    })?;
    i64::try_from(version).map_err(|_| {
        illegal(format!(
            "invalid [_version] [{version}] for [{}][{}]",
            doc.index, doc.id
        ))
    })
}

fn check_self_reindex(
    state: &quorix_common::ClusterState,
    sources: &[String],
    dest_index: &str,
) -> QuorixResult<()> {
    let target = resolve_write_target_name(state, dest_index);
    if sources.contains(&target) {
        return Err(validation(&[format!(
            "reindex cannot write into an index its reading from [{target}]"
        )]));
    }
    Ok(())
}

fn prepare_cluster(
    engine: &SingleNodeEngine,
    sec: &SecurityContext,
    plan: &Plan,
) -> QuorixResult<ClusterView> {
    let resolved = engine.resolve_search_targets(
        Some(&plan.source_expr),
        plan.ignore_unavailable,
        plan.allow_no_indices,
    )?;
    let mut resolved = engine.searchable_targets(resolved, sec)?;
    engine.restrict_search_routing(&mut resolved, Some(&plan.source_expr), &plan.search_params)?;
    if let Some(dest) = &plan.dest {
        let state = engine.metadata_store().current_state();
        check_self_reindex(&state, &resolved.indices, &dest.index)?;
        if !engine.exists_index(&dest.index)
            && state.alias(&dest.index).is_none()
            && state.data_stream(&dest.index).is_none()
        {
            engine.check_auto_create(&dest.index)?;
        }
    }
    if plan.kind == Kind::Update {
        for index in &resolved.indices {
            let rules = crate::field_rules::FieldRules::for_index(engine, sec, index);
            if rules.has_fls() || rules.has_masking() {
                return Err(QuorixError::Forbidden {
                    reason:
                        "Update by query is not supported when FLS or Fieldmasking is activated"
                            .to_owned(),
                });
            }
        }
    }
    let rewritten = crate::search_dsl::rewrite_stored_scripts(engine, &plan.search_body)?;
    let parsed = crate::search_dsl::parse_search_request_with_limit(
        rewritten.as_deref().unwrap_or(&plan.search_body),
        &plan.search_params,
        engine.bool_max_clause_count(),
    )?;
    let mut request = crate::core_handler::hit_request(&parsed);
    request.size = plan.batch_size;
    request.from = 0;
    request.track_total_hits = quorix_query::TrackTotalHits::Accurate;
    request.index_name = resolved.indices.first().cloned().unwrap_or_default();
    if plan.kind == Kind::Delete {
        request.source_filter = SourceFilter::None;
    }
    crate::core_handler::apply_index_limits(
        engine,
        &resolved.indices,
        &parsed,
        true,
        &mut request,
        sec,
    )
    .and_then(|()| {
        crate::core_handler::validate_search_fields(
            engine,
            &resolved.indices,
            &parsed,
            &request,
            sec,
        )
    })
    .map_err(|err| crate::search_phase::as_shard_failure(engine, &resolved.indices, err))?;

    let slices = match plan.slices {
        SlicesRequest::Count(n) => n,
        SlicesRequest::Auto => {
            let mut least: Option<u32> = None;
            for index in &resolved.indices {
                let shards = engine
                    .get_index_metadata(index)
                    .map_or(1, |meta| meta.settings.number_of_shards.max(1));
                least = Some(least.map_or(shards, |l| l.min(shards)));
            }
            (least.unwrap_or(1) as usize).min(AUTO_SLICE_CEILING)
        }
    };
    if slices > 1 {
        let max_slices = engine.index_limit(&resolved.indices, "max_slices_per_scroll", 1024);
        if slices > max_slices {
            return Err(illegal(format!(
                "The number of slices [{slices}] is too large. It must be less than [{max_slices}]. This limit can be set by changing the [index.max_slices_per_scroll] index level setting."
            )));
        }
        if let Some(max_docs) = plan.max_docs
            && max_docs / (slices as u64) == 0
        {
            return Err(validation(&[
                "maxDocs should be greater than 0 if the request is limited to some number of documents or -1 if it isn't but it was [0]"
                    .to_owned(),
            ]));
        }
    }
    let mut search_body: Value =
        serde_json::from_slice(rewritten.as_deref().unwrap_or(&plan.search_body))
            .unwrap_or_else(|_| json!({}));
    if let Value::Object(map) = &mut search_body {
        map.insert("size".to_owned(), json!(plan.batch_size));
        map.insert("from".to_owned(), json!(0));
        map.insert("track_total_hits".to_owned(), json!(true));
        map.insert("seq_no_primary_term".to_owned(), json!(true));
        map.insert("version".to_owned(), json!(true));
        if plan.kind == Kind::Delete {
            map.insert("_source".to_owned(), json!(false));
        }
    }
    Ok(ClusterView {
        targets: resolved,
        request,
        search_body,
        slices,
        manual_slice: parsed.slice.as_ref().map(|s| s.id as usize),
    })
}

struct Page {
    docs: Vec<SourceDoc>,
    last_sort: Option<Vec<SortValue>>,
    total: u64,
    timed_out: bool,
}

fn prepare(engine: &SingleNodeEngine, sec: &SecurityContext, plan: &Plan) -> QuorixResult<View> {
    let resolved = engine.resolve_search_targets(
        Some(&plan.source_expr),
        plan.ignore_unavailable,
        plan.allow_no_indices,
    )?;
    let mut resolved = engine.searchable_targets(resolved, sec)?;
    engine.restrict_search_routing(&mut resolved, Some(&plan.source_expr), &plan.search_params)?;
    if let Some(dest) = &plan.dest {
        let state = engine.metadata_store().current_state();
        check_self_reindex(&state, &resolved.indices, &dest.index)?;
        if !engine.exists_index(&dest.index)
            && state.alias(&dest.index).is_none()
            && state.data_stream(&dest.index).is_none()
        {
            engine.check_auto_create(&dest.index)?;
        }
    }
    let scope = Arc::new(engine.open_search_scope(resolved)?);
    let (scope, limited) = engine.scope_for_user(scope, sec)?;
    if plan.kind == Kind::Update {
        for index in &scope.indices {
            let rules = crate::field_rules::FieldRules::for_index(engine, sec, index);
            if rules.has_fls() || rules.has_masking() {
                // The new version would lose the hidden fields and store the masked values.
                return Err(QuorixError::Forbidden {
                    reason:
                        "Update by query is not supported when FLS or Fieldmasking is activated"
                            .to_owned(),
                });
            }
        }
    }

    let rewritten = crate::search_dsl::rewrite_stored_scripts(engine, &plan.search_body)?;
    let parsed = crate::search_dsl::parse_search_request_with_limit(
        rewritten.as_deref().unwrap_or(&plan.search_body),
        &plan.search_params,
        engine.bool_max_clause_count(),
    )?;
    let mut request = crate::core_handler::hit_request(&parsed);
    request.size = plan.batch_size;
    request.from = 0;
    request.track_total_hits = quorix_query::TrackTotalHits::Accurate;
    request.index_name = scope.indices.first().cloned().unwrap_or_default();
    if plan.kind == Kind::Delete {
        request.source_filter = SourceFilter::None;
    }
    crate::core_handler::apply_index_limits(
        engine,
        &scope.indices,
        &parsed,
        true,
        &mut request,
        sec,
    )
    .and_then(|()| {
        crate::core_handler::validate_search_fields(engine, &scope.indices, &parsed, &request, sec)
    })
    .map_err(|err| crate::search_phase::as_shard_failure(engine, &scope.indices, err))?;

    let slices = match plan.slices {
        SlicesRequest::Count(n) => n,
        SlicesRequest::Auto => {
            let mut least: Option<u32> = None;
            for index in &scope.indices {
                let shards = engine
                    .get_index_metadata(index)
                    .map_or(1, |meta| meta.settings.number_of_shards.max(1));
                least = Some(least.map_or(shards, |l| l.min(shards)));
            }
            (least.unwrap_or(1) as usize).min(AUTO_SLICE_CEILING)
        }
    };
    if slices > 1 {
        let max_slices = engine.index_limit(&scope.indices, "max_slices_per_scroll", 1024);
        if slices > max_slices {
            return Err(illegal(format!(
                "The number of slices [{slices}] is too large. It must be less than [{max_slices}]. This limit can be set by changing the [index.max_slices_per_scroll] index level setting."
            )));
        }
        if let Some(max_docs) = plan.max_docs
            && max_docs / (slices as u64) == 0
        {
            return Err(validation(&[
                "maxDocs should be greater than 0 if the request is limited to some number of documents or -1 if it isn't but it was [0]"
                    .to_owned(),
            ]));
        }
    }
    Ok(View {
        scope,
        sec: limited,
        request,
        slices,
        manual_slice: parsed.slice.as_ref().map(|s| s.id as usize),
    })
}

/// Reads the next page of the view, after the sort values of the previous one.
fn fetch_page(
    engine: &SingleNodeEngine,
    view: &View,
    request: &SearchRequest,
    search_after: Option<Vec<SortValue>>,
) -> QuorixResult<Page> {
    fetch_page_from_scope(engine, &view.scope, &view.sec, request, search_after)
}

/// Reads the next page from an immutable pinned [`SearchScope`].
fn fetch_page_from_scope(
    engine: &SingleNodeEngine,
    scope: &SearchScope,
    sec: &SecurityContext,
    request: &SearchRequest,
    search_after: Option<Vec<SortValue>>,
) -> QuorixResult<Page> {
    let mut request = request.clone();
    request.search_after = search_after;
    let result = engine
        .search_scope(scope, &request, sec, true)
        .map_err(|err| {
            if !crate::engine::is_shard_error(&err) {
                return err;
            }
            failed_shards_for_scope(engine, scope, sec, &err)
        })?;
    let total = result.response.total_hits.value;
    let last_sort = result.response.hits.last().map(|h| h.sort.clone());
    let mut docs = Vec::with_capacity(result.response.hits.len());
    for hit in &result.response.hits {
        let entry = engine.hit_version(scope, hit, sec);
        let source_disabled = scope
            .snapshot
            .owners
            .get(hit.segment_index)
            .and_then(|&owner| scope.snapshot.shards.get(owner))
            .map_or_else(
                || crate::doc_reads::source_hidden(engine, &hit.index),
                |shard| !shard.unscoped_mapping.load().source_enabled,
            );
        docs.push(SourceDoc {
            index: hit.index.clone(),
            id: hit.id.clone(),
            source: if source_disabled {
                None
            } else {
                hit.source.as_ref().map(|b| b.to_vec())
            },
            routing: scope
                .snapshot
                .segments
                .get(hit.segment_index)
                .and_then(|seg| crate::join_field::routing_of(seg.as_ref(), hit.doc_id, sec)),
            version: entry.as_ref().map(|e| e.version),
            seq_no: entry.as_ref().map(|e| e.seq_no.as_i64()),
            primary_term: entry.as_ref().map(|e| e.primary_term.as_u64()),
        });
    }
    Ok(Page {
        docs,
        last_sort,
        total,
        timed_out: false,
    })
}

/// The failure of a search over the view: the shards of the indices that hold documents fail,
/// the empty ones do not, so a single document makes a partial failure on a sharded index.
fn failed_shards_for_scope(
    engine: &SingleNodeEngine,
    scope: &SearchScope,
    sec: &SecurityContext,
    err: &QuorixError,
) -> QuorixError {
    let mut total = 0usize;
    let mut failures = Vec::new();
    for index in &scope.indices {
        let shards = engine
            .get_index_metadata(index)
            .map_or(1, |meta| meta.settings.number_of_shards.max(1)) as usize;
        total += shards;
        let docs = engine
            .count_with_security(
                std::slice::from_ref(index),
                &quorix_search::CountRequest::new(Query::match_all()),
                sec,
            )
            .map_or(1, |counted| counted.response.count);
        let failing = usize::try_from(docs).unwrap_or(usize::MAX).clamp(1, shards);
        for shard in 0..failing {
            let mut failure = engine.shard_failure(index, err.clone());
            failure.shard = u32::try_from(shard).unwrap_or(0);
            failures.push(failure);
        }
    }
    crate::engine::failed_phase(total, failures)
}

fn slice_request(base: &SearchRequest, id: usize, max: usize) -> SearchRequest {
    let mut request = base.clone();
    let query = std::mem::replace(&mut request.query, Query::match_none());
    request.query = Query::Bool(BoolQuery {
        must: vec![query],
        filter: vec![Query::Slice(SliceQuery {
            field: "_id".to_owned(),
            id: id as u32,
            max: max as u32,
            shards: None,
            layout: None,
        })],
        should: Vec::new(),
        must_not: Vec::new(),
        minimum_should_match: None,
        boost: 1.0,
    });
    request
}

// ---------------------------------------------------------------------------------------------
// Writes
// ---------------------------------------------------------------------------------------------

#[derive(Default)]
struct BatchResult {
    failures: Vec<(Value, u16)>,
    dest_indices: BTreeSet<String>,
    requests: usize,
    /// WAL records and operations of the documents written so far (see [`run_worker`]).
    writes: WriteBatch,
}

fn failure(index: &str, id: Option<&str>, err: &QuorixError) -> (Value, u16) {
    let envelope = crate::server::err_to_http_envelope(err);
    let status = envelope.status;
    let mut cause = serde_json::to_value(&envelope.error).unwrap_or(Value::Null);
    if let Value::Object(map) = &mut cause {
        // A failure item names its cause only; the root cause list belongs to error responses.
        map.remove("root_cause");
    }
    if status == 409
        && let Value::Object(map) = &mut cause
    {
        map.entry("index").or_insert_with(|| json!(index));
        map.entry("shard").or_insert_with(|| json!("0"));
    }
    let mut item = Map::new();
    item.insert("index".to_owned(), json!(index));
    if let Some(id) = id {
        item.insert("id".to_owned(), json!(id));
    }
    item.insert("cause".to_owned(), cause);
    item.insert("status".to_owned(), json!(status));
    (Value::Object(item), status)
}

/// One typed write/delete queued by a clustered by-query worker.
///
/// Sent directly through `execute_bulk_structured` when every target primary is local; encoded
/// to NDJSON only when falling back to `ClusterByQuery::bulk`.
#[derive(Debug, Clone)]
struct TypedBulkAction {
    op: crate::sax::BulkOp,
    index: String,
    id: Option<String>,
    source: crate::Bytes,
    if_seq_no: Option<i64>,
    if_primary_term: Option<u64>,
    routing: Option<String>,
    pipeline: Option<String>,
    version: Option<u64>,
    version_type: Option<&'static str>,
    require_alias: bool,
}

impl TypedBulkAction {
    fn approx_bytes(&self) -> usize {
        self.index.len() + self.id.as_ref().map_or(0, String::len) + self.source.len() + 64
    }

    fn to_owned_bulk_item(&self) -> crate::core_handler::OwnedBulkItem<'_> {
        crate::core_handler::OwnedBulkItem {
            op: self.op,
            index: Some(std::borrow::Cow::Borrowed(&self.index)),
            id: self.id.as_deref().map(std::borrow::Cow::Borrowed),
            routing: self.routing.as_deref().map(std::borrow::Cow::Borrowed),
            if_seq_no: self.if_seq_no,
            if_primary_term: self.if_primary_term,
            version: self.version,
            version_negative: None,
            version_type: self.version_type.map(std::borrow::Cow::Borrowed),
            retry_on_conflict: None,
            pipeline: self.pipeline.as_deref().map(std::borrow::Cow::Borrowed),
            require_alias: self.require_alias.then_some(true),
            source_filter: None,
            source: crate::core_handler::BulkItemSource::Bytes(self.source.clone()),
            parse_error: None,
        }
    }

    fn push_to_cluster_batch(&self, batch: &mut ClusterBatch) {
        if self.op == crate::sax::BulkOp::Delete {
            if let Some(id) = self.id.as_deref() {
                batch.push_delete(
                    &self.index,
                    id,
                    self.if_seq_no,
                    self.if_primary_term,
                    self.routing.as_deref(),
                    self.version,
                    self.version_type,
                );
            }
        } else {
            let op_name = if self.op == crate::sax::BulkOp::Create {
                "create"
            } else {
                "index"
            };
            batch.push_write(
                op_name,
                &self.index,
                self.id.as_deref(),
                &self.source,
                self.if_seq_no,
                self.if_primary_term,
                self.routing.as_deref(),
                self.pipeline.as_deref(),
                self.version,
                self.version_type,
                self.require_alias,
            );
        }
    }
}

#[derive(Default)]
struct TypedBatch {
    actions: Vec<TypedBulkAction>,
    approx_bytes: usize,
}

impl TypedBatch {
    fn push(&mut self, action: TypedBulkAction) {
        self.approx_bytes += action.approx_bytes();
        self.actions.push(action);
    }

    fn to_cluster_batch(&self) -> ClusterBatch {
        let mut cb = ClusterBatch::default();
        for action in &self.actions {
            action.push_to_cluster_batch(&mut cb);
        }
        cb
    }

    fn subset_cluster_batch(&self, indices: &[usize]) -> ClusterBatch {
        let mut cb = ClusterBatch::default();
        for &idx in indices {
            self.actions[idx].push_to_cluster_batch(&mut cb);
        }
        cb
    }
}

fn with_may_have_executed(err: QuorixError) -> QuorixError {
    let status = err.status_code();
    let (error_type, reason) = match err {
        QuorixError::Typed {
            error_type, reason, ..
        } => (
            error_type,
            format!("{reason}; writes in this batch may have been executed"),
        ),
        other => (
            other.error_type().to_owned(),
            format!("{other}; writes in this batch may have been executed"),
        ),
    };
    QuorixError::Typed {
        status,
        error_type,
        reason,
        caused_by: None,
    }
}

struct AppliedStructured {
    retry_429: Vec<usize>,
    fallback_cluster: Vec<usize>,
}

/// Applies typed outcomes from `execute_bulk_structured`, splitting out only items that were
/// certainly NOT executed locally (429 retry or `NotPrimary`/`NoLocalCopy` cluster fallback).
fn apply_structured_outcomes(
    actions: &[TypedBulkAction],
    outcomes: Vec<crate::core_handler::StructuredBulkItem>,
    abort_on_conflict: bool,
    retry_429: bool,
    worker: &Worker,
    batch: &mut BatchResult,
) -> AppliedStructured {
    let mut out = AppliedStructured {
        retry_429: Vec::new(),
        fallback_cluster: Vec::new(),
    };
    if outcomes.len() != actions.len() {
        for a in actions {
            let err = internal(
                "the local bulk answer was incomplete; writes in this batch may have been executed",
            );
            batch
                .failures
                .push(failure(&a.index, a.id.as_deref(), &err));
        }
        return out;
    }
    let c = &worker.counters;
    for (idx, (action, item)) in actions.iter().zip(outcomes).enumerate() {
        let is_delete = action.op == crate::sax::BulkOp::Delete;
        let has_if_seq_no = action.if_seq_no.is_some();
        if let Some(err) = item.error {
            if !item.executed && crate::remote_write::not_executed(&err) {
                out.fallback_cluster.push(idx);
                continue;
            }
            if !item.executed && item.status == 429 && retry_429 {
                out.retry_429.push(idx);
                continue;
            }
            if item.status == 409 {
                c.version_conflicts.fetch_add(1, Ordering::Relaxed);
                if abort_on_conflict {
                    batch
                        .failures
                        .push(failure(&action.index, action.id.as_deref(), &err));
                }
                continue;
            }
            let reported = if item.executed {
                with_may_have_executed(err)
            } else {
                err
            };
            batch
                .failures
                .push(failure(&action.index, action.id.as_deref(), &reported));
            continue;
        }
        if item.status == 409 || (item.status == 404 && is_delete && has_if_seq_no) {
            c.version_conflicts.fetch_add(1, Ordering::Relaxed);
            if abort_on_conflict {
                let err = QuorixError::VersionConflict {
                    index: action.index.clone(),
                    index_uuid: None,
                    shard: None,
                    reason: "version conflict".to_owned(),
                };
                batch
                    .failures
                    .push(failure(&action.index, action.id.as_deref(), &err));
            }
            continue;
        }
        if item.status >= 300
            && !(item.status == 404 && is_delete && item.result == Some(WriteResult::NotFound))
        {
            let err = internal(format!("bulk item failed with status {}", item.status));
            batch
                .failures
                .push(failure(&action.index, action.id.as_deref(), &err));
            continue;
        }
        batch.dest_indices.insert(item.index);
        if is_delete {
            c.deleted.fetch_add(1, Ordering::Relaxed);
        } else if item.result == Some(WriteResult::Created) {
            c.created.fetch_add(1, Ordering::Relaxed);
        } else {
            c.updated.fetch_add(1, Ordering::Relaxed);
        }
    }
    out
}

fn queue_actions_to_typed(
    writer: &mut Writer<'_>,
    doc: SourceDoc,
    batch: &mut BatchResult,
    typed_batch: &mut TypedBatch,
) -> QuorixResult<()> {
    writer.queue_typed_doc(doc, batch, typed_batch)
}

#[allow(clippy::too_many_arguments)]
fn send_typed_batch(
    handle: &Handle,
    engine: &SingleNodeEngine,
    sec: &SecurityContext,
    ops: &Arc<dyn ClusterByQuery>,
    plan: &Plan,
    worker: &Worker,
    mut actions: Vec<TypedBulkAction>,
    batch: &mut BatchResult,
) {
    let mut attempt = 0usize;
    while !actions.is_empty() && !worker.cancel.is_cancelled() {
        let mut distinct: Vec<&str> = Vec::new();
        for a in &actions {
            if !distinct.contains(&a.index.as_str()) {
                distinct.push(a.index.as_str());
            }
        }
        if !ops.can_write_local(&distinct) {
            let tb = TypedBatch {
                actions,
                ..Default::default()
            };
            send_cluster_batch(handle, ops, plan, worker, tb.to_cluster_batch(), batch);
            return;
        }
        let wait_timeout = plan
            .write_timeout
            .unwrap_or(crate::active_shards::DEFAULT_WRITE_TIMEOUT);
        handle.block_on(ops.wait_local_primaries(wait_timeout));
        let retry_429 = attempt < MAX_BULK_RETRIES && !worker.cancel.is_cancelled();
        let outcomes = {
            let mut items: Vec<crate::core_handler::OwnedBulkItem<'_>> = actions
                .iter()
                .map(TypedBulkAction::to_owned_bulk_item)
                .collect();
            crate::core_handler::execute_bulk_structured(
                engine,
                &mut items,
                RefreshPolicy::None,
                plan.wait_for_active_shards.clone(),
                plan.write_timeout,
                sec,
            )
        };
        let outcomes = match outcomes {
            Ok(list) => list,
            Err(err) => {
                // Pre-execution errors (validation/remote refusal) leave every action untouched;
                // flush/internal errors may have executed earlier items.
                let fail_err = if crate::remote_write::not_executed(&err) {
                    let tb = TypedBatch {
                        actions,
                        ..Default::default()
                    };
                    send_cluster_batch(handle, ops, plan, worker, tb.to_cluster_batch(), batch);
                    return;
                } else {
                    with_may_have_executed(err)
                };
                for a in &actions {
                    batch
                        .failures
                        .push(failure(&a.index, a.id.as_deref(), &fail_err));
                }
                return;
            }
        };
        let applied = apply_structured_outcomes(
            &actions,
            outcomes,
            plan.abort_on_conflict,
            retry_429,
            worker,
            batch,
        );
        if !applied.fallback_cluster.is_empty() {
            let tb = TypedBatch {
                actions: actions.clone(),
                ..Default::default()
            };
            let fallback = tb.subset_cluster_batch(&applied.fallback_cluster);
            send_cluster_batch(handle, ops, plan, worker, fallback, batch);
        }
        if applied.retry_429.is_empty() || !retry_429 {
            return;
        }
        worker.counters.bulk_retries.fetch_add(1, Ordering::Relaxed);
        if wait_retry_backoff(handle, &worker.cancel, attempt) {
            return;
        }
        actions = applied
            .retry_429
            .into_iter()
            .map(|idx| actions[idx].clone())
            .collect();
        attempt += 1;
    }
}

struct ClusterActionMeta {
    index: String,
    id: Option<String>,
    op: &'static str,
    is_delete: bool,
    has_if_seq_no: bool,
    range: std::ops::Range<usize>,
}

#[derive(Default)]
struct ClusterBatch {
    ndjson: Vec<u8>,
    meta: Vec<ClusterActionMeta>,
}

impl ClusterBatch {
    fn subset(&self, indices: &[usize]) -> ClusterBatch {
        let mut next = ClusterBatch::default();
        for &idx in indices {
            let m = &self.meta[idx];
            let start = next.ndjson.len();
            next.ndjson.extend_from_slice(&self.ndjson[m.range.clone()]);
            let end = next.ndjson.len();
            next.meta.push(ClusterActionMeta {
                index: m.index.clone(),
                id: m.id.clone(),
                op: m.op,
                is_delete: m.is_delete,
                has_if_seq_no: m.has_if_seq_no,
                range: start..end,
            });
        }
        next
    }

    #[allow(clippy::too_many_arguments)]
    fn push_delete(
        &mut self,
        index: &str,
        id: &str,
        if_seq_no: Option<i64>,
        if_primary_term: Option<u64>,
        routing: Option<&str>,
        version: Option<u64>,
        version_type: Option<&str>,
    ) {
        let start = self.ndjson.len();
        let mut header = Map::new();
        header.insert("_index".to_owned(), json!(index));
        header.insert("_id".to_owned(), json!(id));
        if let Some(seq) = if_seq_no {
            header.insert("if_seq_no".to_owned(), json!(seq));
        }
        if let Some(term) = if_seq_no.and(if_primary_term) {
            header.insert("if_primary_term".to_owned(), json!(term));
        }
        if let Some(r) = routing {
            header.insert("routing".to_owned(), json!(r));
        }
        if let Some(v) = version {
            header.insert("version".to_owned(), json!(v));
        }
        if let Some(vt) = version_type {
            header.insert("version_type".to_owned(), json!(vt));
        }
        let line = json!({ "delete": Value::Object(header) });
        if let Ok(bytes) = serde_json::to_vec(&line) {
            self.ndjson.extend_from_slice(&bytes);
            self.ndjson.push(b'\n');
        }
        let end = self.ndjson.len();
        self.meta.push(ClusterActionMeta {
            index: index.to_owned(),
            id: Some(id.to_owned()),
            op: "delete",
            is_delete: true,
            has_if_seq_no: if_seq_no.is_some(),
            range: start..end,
        });
    }

    #[allow(clippy::too_many_arguments)]
    fn push_write(
        &mut self,
        op: &'static str,
        index: &str,
        id: Option<&str>,
        source: &[u8],
        if_seq_no: Option<i64>,
        if_primary_term: Option<u64>,
        routing: Option<&str>,
        pipeline: Option<&str>,
        version: Option<u64>,
        version_type: Option<&str>,
        require_alias: bool,
    ) {
        let start = self.ndjson.len();
        let mut header = Map::new();
        header.insert("_index".to_owned(), json!(index));
        if let Some(id) = id {
            header.insert("_id".to_owned(), json!(id));
        }
        if let Some(seq) = if_seq_no {
            header.insert("if_seq_no".to_owned(), json!(seq));
        }
        if let Some(term) = if_seq_no.and(if_primary_term) {
            header.insert("if_primary_term".to_owned(), json!(term));
        }
        if let Some(r) = routing {
            header.insert("routing".to_owned(), json!(r));
        }
        if let Some(p) = pipeline {
            header.insert("pipeline".to_owned(), json!(p));
        }
        if let Some(v) = version {
            header.insert("version".to_owned(), json!(v));
        }
        if let Some(vt) = version_type {
            header.insert("version_type".to_owned(), json!(vt));
        }
        if require_alias {
            header.insert("require_alias".to_owned(), json!(true));
        }
        let mut wrap = Map::new();
        wrap.insert(op.to_owned(), Value::Object(header));
        if let Ok(bytes) = serde_json::to_vec(&Value::Object(wrap)) {
            self.ndjson.extend_from_slice(&bytes);
            self.ndjson.push(b'\n');
        }
        self.ndjson.extend_from_slice(source);
        if !source.ends_with(b"\n") {
            self.ndjson.push(b'\n');
        }
        let end = self.ndjson.len();
        self.meta.push(ClusterActionMeta {
            index: index.to_owned(),
            id: id.map(str::to_owned),
            op,
            is_delete: false,
            has_if_seq_no: if_seq_no.is_some(),
            range: start..end,
        });
    }
}

/// Applies one bulk reply, returning the positions in `meta` that failed with HTTP 429 and can
/// be retried without re-sending or double-counting already settled items.
fn apply_bulk_answer(
    answer: &str,
    meta: &[ClusterActionMeta],
    abort_on_conflict: bool,
    retry_429: bool,
    worker: &Worker,
    batch: &mut BatchResult,
) -> Vec<usize> {
    let parsed: Option<Value> = serde_json::from_str(answer).ok();
    let items = parsed
        .as_ref()
        .and_then(|v| v.get("items"))
        .and_then(Value::as_array);
    let Some(items) = items.filter(|list| list.len() == meta.len()) else {
        for m in meta {
            let err = internal(
                "the bulk answer from the cluster was incomplete; writes in this batch may have been executed",
            );
            batch
                .failures
                .push(failure(&m.index, m.id.as_deref(), &err));
        }
        return Vec::new();
    };
    let c = &worker.counters;
    let mut retries = Vec::new();
    for (idx, (item, m)) in items.iter().zip(meta).enumerate() {
        let Some(entry) = item.get(m.op).and_then(Value::as_object) else {
            let err = internal("missing bulk item entry; this write may have been executed");
            batch
                .failures
                .push(failure(&m.index, m.id.as_deref(), &err));
            continue;
        };
        let status = entry
            .get("status")
            .and_then(Value::as_u64)
            .and_then(|s| u16::try_from(s).ok())
            .unwrap_or(500);
        if status == 429 && retry_429 {
            retries.push(idx);
            continue;
        }
        if status == 409 || (status == 404 && m.is_delete && m.has_if_seq_no) {
            c.version_conflicts.fetch_add(1, Ordering::Relaxed);
            if abort_on_conflict {
                let mut fail_obj = Map::new();
                fail_obj.insert("index".to_owned(), json!(m.index));
                if let Some(id) = &m.id {
                    fail_obj.insert("id".to_owned(), json!(id));
                }
                if let Some(cause) = entry.get("error") {
                    fail_obj.insert("cause".to_owned(), cause.clone());
                } else {
                    fail_obj.insert(
                        "cause".to_owned(),
                        json!({"type": "version_conflict_engine_exception", "reason": "version conflict"}),
                    );
                }
                fail_obj.insert("status".to_owned(), json!(409));
                batch.failures.push((Value::Object(fail_obj), 409));
            }
            continue;
        }
        let result = entry.get("result").and_then(Value::as_str).unwrap_or("");
        if status >= 300 && !(status == 404 && m.is_delete && result == "not_found") {
            let mut fail_obj = Map::new();
            fail_obj.insert("index".to_owned(), json!(m.index));
            if let Some(id) = &m.id {
                fail_obj.insert("id".to_owned(), json!(id));
            }
            if let Some(cause) = entry.get("error") {
                fail_obj.insert("cause".to_owned(), cause.clone());
            } else {
                fail_obj.insert(
                    "cause".to_owned(),
                    json!({"type": "exception", "reason": "bulk item failed"}),
                );
            }
            fail_obj.insert("status".to_owned(), json!(status));
            batch.failures.push((Value::Object(fail_obj), status));
            continue;
        }
        let target_index = entry
            .get("_index")
            .and_then(Value::as_str)
            .unwrap_or(&m.index);
        batch.dest_indices.insert(target_index.to_owned());
        if m.is_delete {
            c.deleted.fetch_add(1, Ordering::Relaxed);
        } else if result == "created" {
            c.created.fetch_add(1, Ordering::Relaxed);
        } else {
            c.updated.fetch_add(1, Ordering::Relaxed);
        }
    }
    retries
}

fn bulk_params_for(plan: &Plan) -> BTreeMap<String, String> {
    let mut params = BTreeMap::new();
    params.insert("refresh".to_owned(), "false".to_owned());
    if let Some(wait) = &plan.wait_for_active_shards {
        params.insert("wait_for_active_shards".to_owned(), wait.clone());
    }
    if let Some(timeout) = plan.write_timeout {
        params.insert("timeout".to_owned(), format!("{}ms", timeout.as_millis()));
    }
    params
}

fn update_delete_opts(doc: &SourceDoc, plan: &Plan, sec: &SecurityContext) -> WriteOptions {
    WriteOptions {
        if_seq_no: doc.seq_no,
        if_primary_term: doc.seq_no.and(doc.primary_term),
        routing: doc.routing.clone(),
        refresh: RefreshPolicy::None,
        wait_for_active_shards: plan.wait_for_active_shards.clone(),
        timeout: plan.write_timeout,
        user: Some(sec.clone()),
        ..Default::default()
    }
}

struct Writer<'a> {
    engine: &'a SingleNodeEngine,
    sec: &'a SecurityContext,
    plan: &'a Plan,
    worker: &'a Worker,
    mutator: Option<CompiledSourceMutator>,
}

impl Writer<'_> {
    fn queue_typed_doc(
        &mut self,
        doc: SourceDoc,
        batch: &mut BatchResult,
        typed_batch: &mut TypedBatch,
    ) -> QuorixResult<()> {
        let (seq_no, primary_term) = match self.plan.kind {
            Kind::Delete | Kind::Update => {
                let pair = require_concurrency(&doc)?;
                (Some(pair.0), Some(pair.1))
            }
            Kind::Reindex => (None, None),
        };
        let ext_version = if self.plan.kind == Kind::Reindex
            && self
                .plan
                .dest
                .as_ref()
                .is_some_and(|d| d.version_kind != VersionKind::Internal)
        {
            Some(require_external_version(&doc)?)
        } else {
            None
        };
        let source = match (doc.source, self.plan.kind) {
            (Some(bytes), _) => bytes,
            (None, Kind::Delete) => Vec::new(),
            (None, _) => {
                return Err(illegal(format!(
                    "[{}][{}] didn't store _source",
                    doc.index, doc.id
                )));
            }
        };
        match self.plan.kind {
            Kind::Delete => {
                batch.requests += 1;
                typed_batch.push(TypedBulkAction {
                    op: crate::sax::BulkOp::Delete,
                    index: doc.index,
                    id: Some(doc.id),
                    source: crate::Bytes::new(),
                    if_seq_no: seq_no,
                    if_primary_term: primary_term,
                    routing: doc.routing,
                    pipeline: None,
                    version: None,
                    version_type: None,
                    require_alias: false,
                });
                Ok(())
            }
            Kind::Update => {
                let mut source = source;
                let mut delete = false;
                if let Some(mutator) = self.mutator.as_mut() {
                    let mutation = mutator.apply_by_query(&quorix_query::ByQueryDoc {
                        index: &doc.index,
                        id: &doc.id,
                        version: doc
                            .version
                            .map_or(-1, |v| i64::try_from(v).unwrap_or(i64::MAX)),
                        routing: doc.routing.as_deref(),
                        source_json: &source,
                    })?;
                    if mutation.index.is_some() {
                        return Err(illegal("Modifying [_index] not allowed"));
                    }
                    if mutation.id.is_some() {
                        return Err(illegal("Modifying [_id] not allowed"));
                    }
                    if mutation.version.is_some() {
                        return Err(illegal("Modifying [_version] not allowed"));
                    }
                    if mutation.routing.is_some() {
                        return Err(illegal("Modifying [_routing] not allowed"));
                    }
                    match mutation.op {
                        CtxOp::Noop => {
                            self.worker.counters.noops.fetch_add(1, Ordering::Relaxed);
                            return Ok(());
                        }
                        CtxOp::Delete => delete = true,
                        CtxOp::Index | CtxOp::Create => source = mutation.source,
                    }
                }
                batch.requests += 1;
                if delete {
                    typed_batch.push(TypedBulkAction {
                        op: crate::sax::BulkOp::Delete,
                        index: doc.index,
                        id: Some(doc.id),
                        source: crate::Bytes::new(),
                        if_seq_no: seq_no,
                        if_primary_term: primary_term,
                        routing: doc.routing,
                        pipeline: None,
                        version: None,
                        version_type: None,
                        require_alias: false,
                    });
                } else {
                    typed_batch.push(TypedBulkAction {
                        op: crate::sax::BulkOp::Index,
                        index: doc.index,
                        id: Some(doc.id),
                        source: crate::Bytes::from(source),
                        if_seq_no: seq_no,
                        if_primary_term: primary_term,
                        routing: doc.routing,
                        pipeline: self.plan.pipeline.clone(),
                        version: None,
                        version_type: None,
                        require_alias: false,
                    });
                }
                Ok(())
            }
            Kind::Reindex => {
                let Some(dest) = self.plan.dest.as_ref() else {
                    return Err(internal("reindex without destination"));
                };
                let mut source = source;
                let mut external = dest.version_kind != VersionKind::Internal;
                let mut index = dest.index.clone();
                let mut id = Some(doc.id);
                let mut version = ext_version;
                let mut routing = match &dest.routing {
                    RoutingSpec::Set(value) => Some(value.clone()),
                    RoutingSpec::Discard => None,
                    RoutingSpec::Unset | RoutingSpec::Keep => doc.routing,
                };
                let mut delete = false;
                if let Some(mutator) = self.mutator.as_mut() {
                    let mutation = mutator.apply_by_query(&quorix_query::ByQueryDoc {
                        index: &doc.index,
                        id: id.as_deref().unwrap_or(""),
                        version: version.unwrap_or(-1),
                        routing: routing.as_deref(),
                        source_json: &source,
                    })?;
                    if let Some(new_index) = mutation.index {
                        index = new_index;
                    }
                    if let Some(new_id) = mutation.id {
                        id = new_id;
                    }
                    if let Some(new_version) = mutation.version {
                        external = external && new_version.is_some();
                        version = new_version;
                    }
                    if let Some(new_routing) = mutation.routing {
                        routing = new_routing;
                    }
                    match mutation.op {
                        CtxOp::Noop => {
                            self.worker.counters.noops.fetch_add(1, Ordering::Relaxed);
                            return Ok(());
                        }
                        CtxOp::Delete => delete = true,
                        CtxOp::Index | CtxOp::Create => source = mutation.source,
                    }
                }
                batch.requests += 1;
                if index != dest.index
                    && let Err(err) = self.check_destination(&index)
                {
                    batch.failures.push(failure(&index, id.as_deref(), &err));
                    return Ok(());
                }
                if delete {
                    let Some(del_id) = id else {
                        return Err(illegal("delete requires an id"));
                    };
                    if external && version.is_some() {
                        // OpenSearch 3.10.1 drops dest.version_type when ctx.op = 'delete' and
                        // rejects the resulting internal version delete with HTTP 400.
                        return Err(QuorixError::ActionRequestValidation {
                            reason: "Validation Failed: 1: internal versioning can not be used for optimistic concurrency control. Please use `if_seq_no` and `if_primary_term` instead;".to_owned(),
                        });
                    }
                    typed_batch.push(TypedBulkAction {
                        op: crate::sax::BulkOp::Delete,
                        index,
                        id: Some(del_id),
                        source: crate::Bytes::new(),
                        if_seq_no: None,
                        if_primary_term: None,
                        routing,
                        pipeline: None,
                        version: version.and_then(|v| u64::try_from(v).ok()),
                        version_type: None,
                        require_alias: false,
                    });
                } else {
                    let op = if dest.create {
                        crate::sax::BulkOp::Create
                    } else {
                        crate::sax::BulkOp::Index
                    };
                    let vt = external.then_some(match dest.version_kind {
                        VersionKind::ExternalGte => "external_gte",
                        _ => "external",
                    });
                    typed_batch.push(TypedBulkAction {
                        op,
                        index,
                        id,
                        source: crate::Bytes::from(source),
                        if_seq_no: None,
                        if_primary_term: None,
                        routing,
                        pipeline: dest.pipeline.clone(),
                        version: version.and_then(|v| u64::try_from(v).ok()),
                        version_type: vt,
                        require_alias: dest.require_alias,
                    });
                }
                Ok(())
            }
        }
    }

    fn record(
        &self,
        result: QuorixResult<crate::engine::WriteOutcome>,
        index: &str,
        id: Option<&str>,
        batch: &mut BatchResult,
        is_delete: bool,
        retry_429: bool,
    ) -> bool {
        let c = &self.worker.counters;
        match result {
            Ok(out) => {
                batch.dest_indices.insert(out.index.clone());
                if is_delete {
                    c.deleted.fetch_add(1, Ordering::Relaxed);
                } else if out.result == WriteResult::Created {
                    c.created.fetch_add(1, Ordering::Relaxed);
                } else {
                    c.updated.fetch_add(1, Ordering::Relaxed);
                }
                false
            }
            Err(err) => {
                let item = failure(index, id, &err);
                if item.1 == 429 && retry_429 {
                    return true;
                }
                if item.1 == 409 {
                    c.version_conflicts.fetch_add(1, Ordering::Relaxed);
                    if !self.plan.abort_on_conflict {
                        return false;
                    }
                }
                batch.failures.push(item);
                false
            }
        }
    }

    fn check_destination(&self, index: &str) -> QuorixResult<()> {
        crate::access::check_write_index(self.engine, self.sec, index)
    }

    /// Writes `doc` into `batch`. Returns `Ok(true)` when the write was refused with HTTP 429 and
    /// `retry_429` is enabled so the caller retries it after backoff.
    fn write_doc(
        &mut self,
        doc: &SourceDoc,
        batch: &mut BatchResult,
        retry_429: bool,
        count_request: bool,
    ) -> QuorixResult<bool> {
        let source = match (&doc.source, self.plan.kind) {
            (Some(bytes), _) => bytes.clone(),
            (None, Kind::Delete) => Vec::new(),
            (None, _) => {
                return Err(illegal(format!(
                    "[{}][{}] didn't store _source",
                    doc.index, doc.id
                )));
            }
        };
        match self.plan.kind {
            Kind::Delete => self.delete_doc(doc, batch, retry_429, count_request),
            Kind::Update => self.update_doc(doc, source, batch, retry_429, count_request),
            Kind::Reindex => self.reindex_doc(doc, source, batch, retry_429, count_request),
        }
    }

    fn delete_doc(
        &self,
        doc: &SourceDoc,
        batch: &mut BatchResult,
        retry_429: bool,
        count_request: bool,
    ) -> QuorixResult<bool> {
        if count_request {
            batch.requests += 1;
        }
        let opts = WriteOptions {
            if_seq_no: doc.seq_no,
            if_primary_term: doc.seq_no.and(doc.primary_term),
            routing: doc.routing.clone(),
            refresh: RefreshPolicy::None,
            wait_for_active_shards: self.plan.wait_for_active_shards.clone(),
            timeout: self.plan.write_timeout,
            user: Some(self.sec.clone()),
            ..Default::default()
        };
        let result = self
            .engine
            .delete_doc_in_batch(&doc.index, &doc.id, &opts, &mut batch.writes);
        Ok(self.record(result, &doc.index, Some(&doc.id), batch, true, retry_429))
    }

    fn update_doc(
        &mut self,
        doc: &SourceDoc,
        mut source: Vec<u8>,
        batch: &mut BatchResult,
        retry_429: bool,
        count_request: bool,
    ) -> QuorixResult<bool> {
        let mut delete = false;
        if let Some(mutator) = self.mutator.as_mut() {
            let mutation = mutator.apply_by_query(&quorix_query::ByQueryDoc {
                index: &doc.index,
                id: &doc.id,
                version: doc
                    .version
                    .map_or(-1, |v| i64::try_from(v).unwrap_or(i64::MAX)),
                routing: doc.routing.as_deref(),
                source_json: &source,
            })?;
            if mutation.index.is_some() {
                return Err(illegal("Modifying [_index] not allowed"));
            }
            if mutation.id.is_some() {
                return Err(illegal("Modifying [_id] not allowed"));
            }
            if mutation.version.is_some() {
                return Err(illegal("Modifying [_version] not allowed"));
            }
            if mutation.routing.is_some() {
                return Err(illegal("Modifying [_routing] not allowed"));
            }
            match mutation.op {
                CtxOp::Noop => {
                    self.worker.counters.noops.fetch_add(1, Ordering::Relaxed);
                    return Ok(false);
                }
                CtxOp::Delete => delete = true,
                CtxOp::Index | CtxOp::Create => source = mutation.source,
            }
        }
        if count_request {
            batch.requests += 1;
        }
        if delete {
            let opts = update_delete_opts(doc, self.plan, self.sec);
            let result =
                self.engine
                    .delete_doc_in_batch(&doc.index, &doc.id, &opts, &mut batch.writes);
            return Ok(self.record(result, &doc.index, Some(&doc.id), batch, true, retry_429));
        }
        let opts = WriteOptions {
            if_seq_no: doc.seq_no,
            if_primary_term: doc.seq_no.and(doc.primary_term),
            routing: doc.routing.clone(),
            pipeline: self.plan.pipeline.clone(),
            refresh: RefreshPolicy::None,
            wait_for_active_shards: self.plan.wait_for_active_shards.clone(),
            timeout: self.plan.write_timeout,
            user: Some(self.sec.clone()),
            ..Default::default()
        };
        let result = self.engine.index_doc_with_wal_batch(
            &doc.index,
            Some(&doc.id),
            &source,
            &opts,
            &mut batch.writes,
        );
        Ok(self.record(result, &doc.index, Some(&doc.id), batch, false, retry_429))
    }

    fn reindex_doc(
        &mut self,
        doc: &SourceDoc,
        mut source: Vec<u8>,
        batch: &mut BatchResult,
        retry_429: bool,
        count_request: bool,
    ) -> QuorixResult<bool> {
        let Some(dest) = self.plan.dest.as_ref() else {
            return Err(internal("reindex without destination"));
        };
        let mut external = dest.version_kind != VersionKind::Internal;
        let mut index = dest.index.clone();
        let mut id = Some(doc.id.clone());
        let mut version: Option<i64> = external.then(|| doc.version.unwrap_or(1) as i64);
        let mut routing = match &dest.routing {
            RoutingSpec::Set(value) => Some(value.clone()),
            RoutingSpec::Discard => None,
            RoutingSpec::Unset | RoutingSpec::Keep => doc.routing.clone(),
        };
        let mut delete = false;
        if let Some(mutator) = self.mutator.as_mut() {
            let mutation = mutator.apply_by_query(&quorix_query::ByQueryDoc {
                index: &doc.index,
                id: &doc.id,
                version: version.unwrap_or(-1),
                routing: routing.as_deref(),
                source_json: &source,
            })?;
            if let Some(new_index) = mutation.index {
                index = new_index;
            }
            if let Some(new_id) = mutation.id {
                id = new_id;
            }
            if let Some(new_version) = mutation.version {
                // A script that clears the version writes with internal versioning.
                external = external && new_version.is_some();
                version = new_version;
            }
            if let Some(new_routing) = mutation.routing {
                routing = new_routing;
            }
            match mutation.op {
                CtxOp::Noop => {
                    self.worker.counters.noops.fetch_add(1, Ordering::Relaxed);
                    return Ok(false);
                }
                CtxOp::Delete => delete = true,
                CtxOp::Index | CtxOp::Create => source = mutation.source,
            }
        }
        if count_request {
            batch.requests += 1;
        }
        if index != dest.index
            && let Err(err) = self.check_destination(&index)
        {
            let item = failure(&index, id.as_deref(), &err);
            batch.failures.push(item);
            return Ok(false);
        }
        if delete {
            if external && version.is_some() {
                // OpenSearch 3.10.1 drops dest.version_type when ctx.op = 'delete' and rejects the
                // resulting internal version delete with HTTP 400.
                return Err(QuorixError::ActionRequestValidation {
                    reason: "Validation Failed: 1: internal versioning can not be used for optimistic concurrency control. Please use `if_seq_no` and `if_primary_term` instead;".to_owned(),
                });
            }
            let opts = WriteOptions {
                version: version.and_then(|v| u64::try_from(v).ok()),
                routing,
                refresh: RefreshPolicy::None,
                wait_for_active_shards: self.plan.wait_for_active_shards.clone(),
                timeout: self.plan.write_timeout,
                user: Some(self.sec.clone()),
                ..Default::default()
            };
            let result = match id.as_deref() {
                Some(id) => self
                    .engine
                    .delete_doc_in_batch(&index, id, &opts, &mut batch.writes),
                None => Err(illegal("delete requires an id")),
            };
            return Ok(self.record(result, &index, id.as_deref(), batch, true, retry_429));
        }
        let mut opts = WriteOptions {
            create_only: dest.create,
            routing,
            pipeline: dest.pipeline.clone(),
            // A pipeline or a script can change the index: the engine checks the final one.
            require_alias: dest.require_alias,
            refresh: RefreshPolicy::None,
            wait_for_active_shards: self.plan.wait_for_active_shards.clone(),
            timeout: self.plan.write_timeout,
            user: Some(self.sec.clone()),
            ..Default::default()
        };
        if external {
            opts.version_type = Some(
                match dest.version_kind {
                    VersionKind::ExternalGte => "external_gte",
                    _ => "external",
                }
                .to_owned(),
            );
        }
        opts.version = version.and_then(|v| u64::try_from(v).ok());
        let result = self.engine.index_doc_with_wal_batch(
            &index,
            id.as_deref(),
            &source,
            &opts,
            &mut batch.writes,
        );
        Ok(self.record(result, &index, id.as_deref(), batch, false, retry_429))
    }
}

// ---------------------------------------------------------------------------------------------
// One slice, or the whole request when it is not sliced
// ---------------------------------------------------------------------------------------------

struct WorkerOutcome {
    failures: Vec<(Value, u16)>,
    dest_indices: BTreeSet<String>,
}

/// Where a worker reads its pages from.
trait Pager {
    /// The next page; `first` is set for the first call. `extra_keep_alive` is added to the
    /// base scroll keep-alive for throttled cross-node runs.
    fn next_page(&mut self, first: bool, extra_keep_alive: Duration) -> QuorixResult<Page>;
    /// Called once when the worker is done, also after an error.
    fn finish(&mut self) {}
}

/// Pages of the local indices, one search after the other.
struct LocalPager<'a> {
    engine: &'a SingleNodeEngine,
    view: &'a View,
    request: SearchRequest,
    search_after: Option<Vec<SortValue>>,
}

impl Pager for LocalPager<'_> {
    fn next_page(&mut self, first: bool, _extra_keep_alive: Duration) -> QuorixResult<Page> {
        let page = fetch_page(
            self.engine,
            self.view,
            &self.request,
            self.search_after.take(),
        )?;
        if first {
            // Only the first page needs the exact total; counting again per page would make the
            // whole run quadratic.
            self.request.track_total_hits = quorix_query::TrackTotalHits::Count(1);
        }
        self.search_after.clone_from(&page.last_sort);
        Ok(page)
    }
}

/// Pages through one immutable pinned local segment snapshot (same snapshot guarantee as scroll,
/// without HTTP loopback or JSON round-trips). Applies DLS, FLS and masking per page with the
/// caller's current roles, matching `run_scroll`, and releases the snapshot on `finish` or drop.
struct LocalSnapshotPager {
    engine: Arc<SingleNodeEngine>,
    raw_scope: Option<Arc<SearchScope>>,
    sec: SecurityContext,
    request: SearchRequest,
    search_after: Option<Vec<SortValue>>,
}

impl Pager for LocalSnapshotPager {
    fn next_page(&mut self, first: bool, _extra_keep_alive: Duration) -> QuorixResult<Page> {
        let Some(raw) = self.raw_scope.as_ref() else {
            return Err(internal("local by-query snapshot was already released"));
        };
        let (scope, sec) = self.engine.scope_for_user(Arc::clone(raw), &self.sec)?;
        let page = fetch_page_from_scope(
            &self.engine,
            &scope,
            &sec,
            &self.request,
            self.search_after.take(),
        )?;
        if first {
            self.request.track_total_hits = quorix_query::TrackTotalHits::Count(1);
        }
        self.search_after.clone_from(&page.last_sort);
        Ok(page)
    }

    fn finish(&mut self) {
        self.raw_scope = None;
    }
}

impl Drop for LocalSnapshotPager {
    fn drop(&mut self) {
        self.raw_scope = None;
    }
}

/// Pages of a remote cluster, read through a scroll.
struct RemotePager {
    reader: crate::reindex_remote::RemoteReader,
    handle: Handle,
}

impl Pager for RemotePager {
    fn next_page(&mut self, first: bool, _extra_keep_alive: Duration) -> QuorixResult<Page> {
        let page = if first {
            self.reader.first_page(&self.handle)?
        } else {
            self.reader.next_page(&self.handle)?
        };
        Ok(Page {
            docs: page.docs,
            last_sort: None,
            total: page.total,
            timed_out: false,
        })
    }

    fn finish(&mut self) {
        self.reader.finish(&self.handle);
    }
}

impl Drop for RemotePager {
    fn drop(&mut self) {
        self.reader.finish_detached(&self.handle);
    }
}

fn check_scroll_continuation(
    docs_len: usize,
    batch_size: usize,
    timed_out: bool,
    has_scroll_id: bool,
) -> QuorixResult<()> {
    if !timed_out && docs_len >= batch_size && !has_scroll_id {
        return Err(internal("by-query scroll response is missing [_scroll_id]"));
    }
    Ok(())
}

/// Pages of a cluster-wide scroll across indices on different nodes.
struct ClusterPager {
    ops: Arc<dyn ClusterByQuery>,
    handle: Handle,
    expr: String,
    targets: quorix_index::ResolvedTarget,
    params: BTreeMap<String, String>,
    body: Vec<u8>,
    batch_size: usize,
    base_keep_alive_ms: u64,
    scroll_id: Option<String>,
    cancel: CancellationToken,
}

impl Pager for ClusterPager {
    fn next_page(&mut self, first: bool, extra_keep_alive: Duration) -> QuorixResult<Page> {
        let keep_alive = scroll_keep_alive_for(self.base_keep_alive_ms, extra_keep_alive);
        let cancel = &self.cancel;
        let page = if first {
            let mut params = self.params.clone();
            params.insert("scroll".to_owned(), keep_alive);
            params.insert("seq_no_primary_term".to_owned(), "true".to_owned());
            params.insert("version".to_owned(), "true".to_owned());
            params.insert("track_total_hits".to_owned(), "true".to_owned());
            params.insert(
                "allow_partial_search_results".to_owned(),
                "false".to_owned(),
            );
            let fetched = self.handle.block_on(async {
                tokio::select! {
                    () = quorix_search::wait_cancelled(cancel) => None,
                    res = self.ops.scroll_first(&self.expr, &self.targets, params, self.body.clone()) => Some(res),
                }
            });
            match fetched {
                Some(res) => res?,
                None => {
                    return Err(QuorixError::TaskCancelled {
                        reason: CANCEL_REASON.to_owned(),
                    });
                }
            }
        } else {
            let Some(id) = self.scroll_id.clone() else {
                return Err(internal("by-query scroll context id was lost mid-scroll"));
            };
            let fetched = self.handle.block_on(async {
                tokio::select! {
                    () = quorix_search::wait_cancelled(cancel) => None,
                    res = self.ops.scroll_next(id, keep_alive) => Some(res),
                }
            });
            match fetched {
                Some(res) => res?,
                None => {
                    return Err(QuorixError::TaskCancelled {
                        reason: CANCEL_REASON.to_owned(),
                    });
                }
            }
        };
        if let Some(id) = page.scroll_id {
            self.scroll_id = Some(id);
        }
        check_scroll_continuation(
            page.docs.len(),
            self.batch_size,
            page.timed_out,
            self.scroll_id.is_some(),
        )?;
        Ok(Page {
            docs: page.docs,
            last_sort: None,
            total: page.total,
            timed_out: page.timed_out,
        })
    }

    fn finish(&mut self) {
        if let Some(id) = self.scroll_id.take() {
            self.handle.block_on(self.ops.scroll_clear(id));
        }
    }
}

impl Drop for ClusterPager {
    fn drop(&mut self) {
        if let Some(id) = self.scroll_id.take() {
            let ops = Arc::clone(&self.ops);
            // Spawn rather than block_on so dropping from an async context cannot panic.
            self.handle.spawn(async move {
                ops.scroll_clear(id).await;
            });
        }
    }
}

enum BulkErrAction {
    Retry,
    Fail(QuorixError),
}

fn classify_bulk_err(err: QuorixError, can_retry: bool) -> BulkErrAction {
    let status = err.status_code();
    if status == 429 && can_retry {
        return BulkErrAction::Retry;
    }
    if status >= 500 {
        let (error_type, reason) = match err {
            QuorixError::Typed {
                error_type, reason, ..
            } => (
                error_type,
                format!("{reason}; writes in this batch may have been executed"),
            ),
            other => (
                other.error_type().to_owned(),
                format!("{other}; writes in this batch may have been executed"),
            ),
        };
        return BulkErrAction::Fail(QuorixError::Typed {
            status,
            error_type,
            reason,
            caused_by: None,
        });
    }
    BulkErrAction::Fail(err)
}

fn wait_retry_backoff(handle: &Handle, cancel: &CancellationToken, attempt: usize) -> bool {
    let shift = u32::try_from(attempt).unwrap_or(10).min(10);
    let delay = Duration::from_millis((BULK_RETRY_BASE_MS << shift).min(BULK_RETRY_MAX_MS));
    handle.block_on(async {
        tokio::select! {
            () = quorix_search::wait_cancelled(cancel) => true,
            () = tokio::time::sleep(delay) => false,
        }
    })
}

fn send_cluster_batch(
    handle: &Handle,
    ops: &Arc<dyn ClusterByQuery>,
    plan: &Plan,
    worker: &Worker,
    mut cur: ClusterBatch,
    batch: &mut BatchResult,
) {
    let mut attempt = 0usize;
    loop {
        let retry_429 = attempt < MAX_BULK_RETRIES && !worker.cancel.is_cancelled();
        let reply = match handle.block_on(ops.bulk(bulk_params_for(plan), cur.ndjson.clone())) {
            Ok(reply) => reply,
            Err(err) => match classify_bulk_err(err, retry_429) {
                BulkErrAction::Retry => {
                    worker.counters.bulk_retries.fetch_add(1, Ordering::Relaxed);
                    if wait_retry_backoff(handle, &worker.cancel, attempt) {
                        break;
                    }
                    attempt += 1;
                    continue;
                }
                BulkErrAction::Fail(fail_err) => {
                    for m in &cur.meta {
                        batch
                            .failures
                            .push(failure(&m.index, m.id.as_deref(), &fail_err));
                    }
                    break;
                }
            },
        };
        let retries = apply_bulk_answer(
            &reply,
            &cur.meta,
            plan.abort_on_conflict,
            retry_429,
            worker,
            batch,
        );
        if retries.is_empty() || !retry_429 {
            break;
        }
        worker.counters.bulk_retries.fetch_add(1, Ordering::Relaxed);
        if wait_retry_backoff(handle, &worker.cancel, attempt) {
            break;
        }
        cur = cur.subset(&retries);
        attempt += 1;
    }
}

/// Writes at most `min(docs.len(), max_docs - succeeded)` documents from this page through the
/// typed bulk path, matching OpenSearch 3.10.1 `AbstractAsyncBulkByScrollAction`: any remaining
/// documents on the same page are dropped when `conflicts=proceed` or `noop` leaves fewer
/// successes than `max_docs`, while subsequent pages continue until `succeeded >= max_docs`.
#[allow(clippy::too_many_arguments)]
fn write_typed_page_docs(
    handle: &Handle,
    engine: &SingleNodeEngine,
    sec: &SecurityContext,
    ops: &Arc<dyn ClusterByQuery>,
    plan: &Plan,
    worker: &Worker,
    writer: &mut Writer<'_>,
    mut docs: Vec<SourceDoc>,
    max_docs: Option<u64>,
    batch: &mut BatchResult,
) -> QuorixResult<()> {
    let take = match max_docs {
        Some(limit) => {
            let remaining = limit.saturating_sub(worker.successfully_processed());
            usize::try_from(remaining)
                .unwrap_or(usize::MAX)
                .min(docs.len())
        }
        None => docs.len(),
    };
    docs.truncate(take);
    let mut typed_batch = TypedBatch::default();
    let mut written = Ok(());
    for doc in docs {
        if worker.cancel.is_cancelled() {
            break;
        }
        let next_bytes = doc.source.as_ref().map_or(0, Vec::len);
        if should_flush_cluster_batch(
            typed_batch.approx_bytes,
            next_bytes,
            !typed_batch.actions.is_empty(),
        ) {
            let actions = std::mem::take(&mut typed_batch).actions;
            send_typed_batch(handle, engine, sec, ops, plan, worker, actions, batch);
            if !batch.failures.is_empty() || worker.cancel.is_cancelled() {
                break;
            }
        }
        written = queue_actions_to_typed(writer, doc, batch, &mut typed_batch);
        if matches!(written, Err(QuorixError::TaskCancelled { .. })) {
            written = Ok(());
            break;
        }
        if written.is_err() {
            break;
        }
    }
    if written.is_ok()
        && !typed_batch.actions.is_empty()
        && batch.failures.is_empty()
        && !worker.cancel.is_cancelled()
    {
        send_typed_batch(
            handle,
            engine,
            sec,
            ops,
            plan,
            worker,
            typed_batch.actions,
            batch,
        );
    }
    written
}

#[allow(clippy::too_many_arguments)]
fn run_worker(
    handle: &Handle,
    engine: &SingleNodeEngine,
    sec: &SecurityContext,
    plan: &Plan,
    pager: &mut dyn Pager,
    worker: &Worker,
    max_docs: Option<u64>,
    cluster: Option<&Arc<dyn ClusterByQuery>>,
) -> QuorixResult<WorkerOutcome> {
    let result = drain_pages(handle, engine, sec, plan, pager, worker, max_docs, cluster);
    pager.finish();
    result
}

#[allow(clippy::too_many_arguments)]
fn drain_pages(
    handle: &Handle,
    engine: &SingleNodeEngine,
    sec: &SecurityContext,
    plan: &Plan,
    pager: &mut dyn Pager,
    worker: &Worker,
    max_docs: Option<u64>,
    cluster: Option<&Arc<dyn ClusterByQuery>>,
) -> QuorixResult<WorkerOutcome> {
    let mutator = match &plan.script {
        Some(spec) => {
            let mut m = CompiledSourceMutator::compile_update(spec)?;
            m.set_cancel(Some(&worker.cancel));
            Some(m)
        }
        None => None,
    };
    let mut writer = Writer {
        engine,
        sec,
        plan,
        worker,
        mutator,
    };
    let mut outcome = WorkerOutcome {
        failures: Vec::new(),
        dest_indices: BTreeSet::new(),
    };
    let mut first = true;
    let mut prefetched: Option<Page> = None;
    loop {
        if worker.cancel.is_cancelled() {
            break;
        }
        let page = if let Some(next) = prefetched.take() {
            next
        } else {
            match pager.next_page(first, Duration::ZERO) {
                Ok(page) => page,
                Err(QuorixError::TaskCancelled { .. }) => break,
                Err(err) => return Err(err),
            }
        };
        if page.timed_out {
            worker.timed_out.store(true, Ordering::Relaxed);
            break;
        }
        if first {
            first = false;
            let total = max_docs.map_or(page.total, |m| m.min(page.total));
            worker.counters.total.store(total, Ordering::Relaxed);
        }
        if page.docs.is_empty() {
            break;
        }
        worker.counters.batches.fetch_add(1, Ordering::Relaxed);
        let exhausted = page.docs.len() < plan.batch_size;
        let mut batch = BatchResult::default();
        if let Some(ops) = cluster {
            write_typed_page_docs(
                handle,
                engine,
                sec,
                ops,
                plan,
                worker,
                &mut writer,
                page.docs,
                max_docs,
                &mut batch,
            )?;
        } else {
            let take = match max_docs {
                Some(limit) => {
                    let remaining = limit.saturating_sub(worker.successfully_processed());
                    usize::try_from(remaining)
                        .unwrap_or(usize::MAX)
                        .min(page.docs.len())
                }
                None => page.docs.len(),
            };
            let mut written = Ok(());
            let mut todo: Vec<&SourceDoc> = page.docs[..take].iter().collect();
            let mut attempt = 0usize;
            loop {
                let retry_429 = attempt < MAX_BULK_RETRIES && !worker.cancel.is_cancelled();
                let mut next_retry: Vec<&SourceDoc> = Vec::new();
                let page_timeout = plan
                    .write_timeout
                    .unwrap_or(crate::active_shards::DEFAULT_WRITE_TIMEOUT);
                batch.writes.deadline = Some(std::time::Instant::now() + page_timeout);
                batch.writes.timeout = plan.write_timeout;
                for doc in todo {
                    if worker.cancel.is_cancelled() {
                        break;
                    }
                    match writer.write_doc(doc, &mut batch, retry_429, attempt == 0) {
                        Ok(true) => next_retry.push(doc),
                        Ok(false) => {}
                        Err(QuorixError::TaskCancelled { .. }) => break,
                        Err(err) => {
                            written = Err(err);
                            break;
                        }
                    }
                }
                // One write of the log per page attempt, as for `_bulk`. Also after an error:
                // the documents before it are written. Include any partial flushes made while
                // releasing permits to wait on another shard.
                let mut flushes = std::mem::take(&mut batch.writes.flushes);
                flushes.push(engine.flush_wal_batch(std::mem::take(&mut batch.writes))?);
                written?;
                written = Ok(());
                for flushed in flushes {
                    if let Some(err) = flushed.wal_errors.into_values().next() {
                        return Err(err);
                    }
                    for ack in flushed.acks.into_values() {
                        ack?;
                    }
                }
                if next_retry.is_empty() || !retry_429 || worker.cancel.is_cancelled() {
                    break;
                }
                worker.counters.bulk_retries.fetch_add(1, Ordering::Relaxed);
                if wait_retry_backoff(handle, &worker.cancel, attempt) {
                    break;
                }
                todo = next_retry;
                attempt += 1;
            }
        }
        outcome.dest_indices.append(&mut batch.dest_indices);
        let batch_requests = batch.requests as u64;
        if !batch.failures.is_empty() {
            outcome.failures = batch.failures;
            break;
        }
        let reached_limit = max_docs.is_some_and(|limit| worker.successfully_processed() >= limit);
        if exhausted || reached_limit {
            let _ = handle.block_on(
                worker
                    .throttle
                    .wait_after_batch(batch_requests, &worker.cancel),
            );
            break;
        }
        if cluster.is_some() && worker.throttle.requests_per_second() > 0.0 {
            if worker.cancel.is_cancelled() {
                break;
            }
            // Fetch page N+1 with extra keep-alive before sleeping so the scroll stays alive.
            let extra_keep_alive = worker.throttle.wait_time_for(batch_requests);
            let next = match pager.next_page(false, extra_keep_alive) {
                Ok(page) => page,
                Err(QuorixError::TaskCancelled { .. }) => break,
                Err(err) => return Err(err),
            };
            if next.timed_out {
                worker.timed_out.store(true, Ordering::Relaxed);
                break;
            }
            prefetched = Some(next);
        }
        if handle
            .block_on(
                worker
                    .throttle
                    .wait_after_batch(batch_requests, &worker.cancel),
            )
            .is_err()
        {
            break;
        }
    }
    Ok(outcome)
}

// ---------------------------------------------------------------------------------------------
// A running request
// ---------------------------------------------------------------------------------------------

/// Response of a finished request.
pub(crate) struct Outcome {
    pub status: StatusCode,
    pub body: Value,
}

struct Run {
    engine: Arc<SingleNodeEngine>,
    sec: SecurityContext,
    plan: Arc<Plan>,
    guard: TaskGuard,
    live: Arc<LiveTask>,
    cluster: Option<Arc<dyn ClusterByQuery>>,
}

fn script_aware_error(err: &QuorixError) -> Value {
    let mut envelope = crate::server::err_to_http_envelope(err);
    if let QuorixError::IllegalArgument { reason } = err
        && (reason.starts_with("painless compile error")
            || reason.starts_with("painless runtime error"))
    {
        envelope.error.error_type = "script_exception".to_owned();
    }
    let mut value = serde_json::to_value(&envelope.error).unwrap_or(Value::Null);
    if let Value::Object(map) = &mut value {
        map.remove("root_cause");
    }
    value
}

impl Run {
    fn register(
        engine: &Arc<SingleNodeEngine>,
        sec: &SecurityContext,
        plan: Plan,
        cluster: Option<Arc<dyn ClusterByQuery>>,
    ) -> Self {
        let spec = TaskSpec::new(plan.kind.action())
            .with_type(TASK_TYPE_TRANSPORT)
            .with_description(plan.description.clone())
            .with_target_indices(plan.target_indices.clone())
            .with_status(TaskStatus::default());
        let guard = registry().register(spec, sec);
        let (done, _) = watch::channel(false);
        let live = Arc::new(LiveTask {
            kind: plan.kind,
            main: Worker::new(None, plan.requests_per_second, guard.token().clone()),
            state: Mutex::new(LiveState {
                requests_per_second: if plan.requests_per_second <= 0.0 {
                    -1.0
                } else {
                    plan.requests_per_second
                },
                children: Vec::new(),
            }),
            done,
        });
        live_tasks()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .insert(guard.task_id().to_owned(), Arc::clone(&live));
        Self {
            engine: Arc::clone(engine),
            sec: sec.clone(),
            plan: Arc::new(plan),
            guard,
            live,
            cluster,
        }
    }

    async fn run_inner(&self, keep: bool) -> QuorixResult<Outcome> {
        let started = Instant::now();
        let handle = Handle::current();
        let engine = Arc::clone(&self.engine);
        let sec = self.sec.clone();
        let plan = Arc::clone(&self.plan);
        if plan.remote.is_some() {
            return self.run_remote(started, keep).await;
        }
        if let Some(ops) = &self.cluster {
            return self.run_cluster(started, keep, Arc::clone(ops)).await;
        }
        let view = tokio::task::spawn_blocking({
            let (engine, sec, plan) = (Arc::clone(&engine), sec.clone(), Arc::clone(&plan));
            move || prepare(&engine, &sec, &plan)
        })
        .await
        .map_err(|e| internal(format!("engine task failed: {e}")))??;
        let view = Arc::new(view);

        let mut failures: Vec<(Value, u16)> = Vec::new();
        let mut dest_indices: BTreeSet<String> = BTreeSet::new();
        if view.slices > 1 {
            let per_slice_docs = plan.max_docs.map(|m| m / view.slices as u64);
            let mut guards = Vec::with_capacity(view.slices);
            for slice in 0..view.slices {
                let spec = TaskSpec::new(plan.kind.action())
                    .with_type(TASK_TYPE_TRANSPORT)
                    .with_description(plan.description.clone())
                    .with_target_indices(plan.target_indices.clone())
                    .with_parent_task_id(Some(self.guard.task_id().to_owned()))
                    .with_status(TaskStatus::default());
                guards.push((slice, registry().register(spec, &sec)));
            }
            let registered = self.live.register_children(guards);
            let mut joins = Vec::with_capacity(registered.len());
            for (slice, guard, worker) in registered {
                let (engine, sec, plan, view, handle) = (
                    Arc::clone(&engine),
                    sec.clone(),
                    Arc::clone(&plan),
                    Arc::clone(&view),
                    handle.clone(),
                );
                joins.push(tokio::task::spawn_blocking(move || {
                    let mut pager = LocalPager {
                        engine: &engine,
                        view: &view,
                        request: slice_request(&view.request, slice, view.slices),
                        search_after: None,
                    };
                    let result = run_worker(
                        &handle,
                        &engine,
                        &sec,
                        &plan,
                        &mut pager,
                        &worker,
                        per_slice_docs,
                        None,
                    );
                    worker.done.store(true, Ordering::Release);
                    drop(guard);
                    result
                }));
            }
            let mut first_error: Option<QuorixError> = None;
            for join in joins {
                match join.await {
                    Ok(Ok(outcome)) => {
                        failures.extend(outcome.failures);
                        dest_indices.extend(outcome.dest_indices);
                    }
                    Ok(Err(err)) => {
                        first_error.get_or_insert(err);
                    }
                    Err(err) => {
                        first_error.get_or_insert(internal(format!("slice task failed: {err}")));
                    }
                }
            }
            if let Some(err) = first_error {
                return Err(err);
            }
        } else {
            if let Some(slice) = view.manual_slice {
                self.live
                    .main
                    .slice_id
                    .store(slice as u64, Ordering::Relaxed);
            }
            let live = Arc::clone(&self.live);
            let (engine, sec, plan, view, handle) = (
                Arc::clone(&engine),
                sec.clone(),
                Arc::clone(&plan),
                Arc::clone(&view),
                handle.clone(),
            );
            let outcome = tokio::task::spawn_blocking(move || {
                let mut pager = LocalPager {
                    engine: &engine,
                    view: &view,
                    request: view.request.clone(),
                    search_after: None,
                };
                run_worker(
                    &handle,
                    &engine,
                    &sec,
                    &plan,
                    &mut pager,
                    &live.main,
                    plan.max_docs,
                    None,
                )
            })
            .await
            .map_err(|e| internal(format!("engine task failed: {e}")))??;
            failures = outcome.failures;
            dest_indices = outcome.dest_indices;
        }

        self.finish_run(started, failures, dest_indices, keep).await
    }

    async fn run_cluster(
        &self,
        started: Instant,
        keep: bool,
        ops: Arc<dyn ClusterByQuery>,
    ) -> QuorixResult<Outcome> {
        let handle = Handle::current();
        let engine = Arc::clone(&self.engine);
        let sec = self.sec.clone();
        let plan = Arc::clone(&self.plan);
        let view = tokio::task::spawn_blocking({
            let (engine, sec, plan) = (Arc::clone(&engine), sec.clone(), Arc::clone(&plan));
            move || prepare_cluster(&engine, &sec, &plan)
        })
        .await
        .map_err(|e| internal(format!("engine task failed: {e}")))??;
        let expr = plan.source_expr.clone();
        let targets = view.targets.clone();
        let mut failures: Vec<(Value, u16)> = Vec::new();
        let mut dest_indices: BTreeSet<String> = BTreeSet::new();
        if targets.indices.is_empty() {
            return self.finish_run(started, failures, dest_indices, keep).await;
        }
        let local_scope: Option<Arc<SearchScope>> = if ops.can_read_local(&targets) {
            let opened = tokio::task::spawn_blocking({
                let (engine, sec, targets) = (Arc::clone(&engine), sec.clone(), targets.clone());
                move || {
                    let scope = Arc::new(engine.open_search_scope(targets)?);
                    // Validate user search/DLS/FLS access immediately before spawning workers.
                    let _ = engine.scope_for_user(Arc::clone(&scope), &sec)?;
                    Ok::<_, QuorixError>(scope)
                }
            })
            .await
            .map_err(|e| internal(format!("engine task failed: {e}")))?;
            match opened {
                Ok(scope) => Some(scope),
                Err(QuorixError::NoLocalCopy { .. }) => None,
                Err(err) => return Err(err),
            }
        } else {
            None
        };
        if view.slices > 1 {
            let per_slice_docs = plan.max_docs.map(|m| m / view.slices as u64);
            let mut guards = Vec::with_capacity(view.slices);
            for slice in 0..view.slices {
                let spec = TaskSpec::new(plan.kind.action())
                    .with_type(TASK_TYPE_TRANSPORT)
                    .with_description(plan.description.clone())
                    .with_target_indices(plan.target_indices.clone())
                    .with_parent_task_id(Some(self.guard.task_id().to_owned()))
                    .with_status(TaskStatus::default());
                guards.push((slice, registry().register(spec, &sec)));
            }
            let registered = self.live.register_children(guards);
            let mut joins = Vec::with_capacity(registered.len());
            for (slice, guard, worker) in registered {
                if let Some(scope) = local_scope.as_ref().map(Arc::clone) {
                    let request = slice_request(&view.request, slice, view.slices);
                    let (engine, sec, plan, ops, handle) = (
                        Arc::clone(&engine),
                        sec.clone(),
                        Arc::clone(&plan),
                        Arc::clone(&ops),
                        handle.clone(),
                    );
                    joins.push(tokio::task::spawn_blocking(move || {
                        let mut pager = LocalSnapshotPager {
                            engine: Arc::clone(&engine),
                            raw_scope: Some(scope),
                            sec: sec.clone(),
                            request,
                            search_after: None,
                        };
                        let result = run_worker(
                            &handle,
                            &engine,
                            &sec,
                            &plan,
                            &mut pager,
                            &worker,
                            per_slice_docs,
                            Some(&ops),
                        );
                        worker.done.store(true, Ordering::Release);
                        drop(guard);
                        result
                    }));
                } else {
                    let mut slice_body = view.search_body.clone();
                    if let Value::Object(map) = &mut slice_body {
                        map.insert(
                            "slice".to_owned(),
                            json!({"field": "_id", "id": slice, "max": view.slices}),
                        );
                    }
                    let body_bytes = serde_json::to_vec(&slice_body).unwrap_or_default();
                    let (engine, sec, plan, ops, expr, targets, params, handle) = (
                        Arc::clone(&engine),
                        sec.clone(),
                        Arc::clone(&plan),
                        Arc::clone(&ops),
                        expr.clone(),
                        targets.clone(),
                        plan.search_params.clone(),
                        handle.clone(),
                    );
                    joins.push(tokio::task::spawn_blocking(move || {
                        let mut pager = ClusterPager {
                            ops: Arc::clone(&ops),
                            handle: handle.clone(),
                            expr,
                            targets,
                            params,
                            body: body_bytes,
                            batch_size: plan.batch_size,
                            base_keep_alive_ms: CLUSTER_SCROLL_KEEP_ALIVE_MS,
                            scroll_id: None,
                            cancel: worker.cancel.clone(),
                        };
                        let result = run_worker(
                            &handle,
                            &engine,
                            &sec,
                            &plan,
                            &mut pager,
                            &worker,
                            per_slice_docs,
                            Some(&ops),
                        );
                        worker.done.store(true, Ordering::Release);
                        drop(guard);
                        result
                    }));
                }
            }
            drop(local_scope);
            let mut first_error: Option<QuorixError> = None;
            for join in joins {
                match join.await {
                    Ok(Ok(outcome)) => {
                        failures.extend(outcome.failures);
                        dest_indices.extend(outcome.dest_indices);
                    }
                    Ok(Err(err)) => {
                        first_error.get_or_insert(err);
                    }
                    Err(err) => {
                        first_error.get_or_insert(internal(format!("slice task failed: {err}")));
                    }
                }
            }
            if let Some(err) = first_error {
                return Err(err);
            }
        } else {
            if let Some(slice) = view.manual_slice {
                self.live
                    .main
                    .slice_id
                    .store(slice as u64, Ordering::Relaxed);
            }
            let live = Arc::clone(&self.live);
            let outcome = if let Some(scope) = local_scope {
                let request = view.request.clone();
                tokio::task::spawn_blocking(move || {
                    let mut pager = LocalSnapshotPager {
                        engine: Arc::clone(&engine),
                        raw_scope: Some(scope),
                        sec: sec.clone(),
                        request,
                        search_after: None,
                    };
                    run_worker(
                        &handle,
                        &engine,
                        &sec,
                        &plan,
                        &mut pager,
                        &live.main,
                        plan.max_docs,
                        Some(&ops),
                    )
                })
                .await
                .map_err(|e| internal(format!("engine task failed: {e}")))??
            } else {
                let body_bytes = serde_json::to_vec(&view.search_body).unwrap_or_default();
                let params = plan.search_params.clone();
                tokio::task::spawn_blocking(move || {
                    let mut pager = ClusterPager {
                        ops: Arc::clone(&ops),
                        handle: handle.clone(),
                        expr,
                        targets,
                        params,
                        body: body_bytes,
                        batch_size: plan.batch_size,
                        base_keep_alive_ms: CLUSTER_SCROLL_KEEP_ALIVE_MS,
                        scroll_id: None,
                        cancel: live.main.cancel.clone(),
                    };
                    run_worker(
                        &handle,
                        &engine,
                        &sec,
                        &plan,
                        &mut pager,
                        &live.main,
                        plan.max_docs,
                        Some(&ops),
                    )
                })
                .await
                .map_err(|e| internal(format!("engine task failed: {e}")))??
            };
            failures = outcome.failures;
            dest_indices = outcome.dest_indices;
        }
        self.finish_run(started, failures, dest_indices, keep).await
    }

    /// `_reindex` from a remote cluster: one worker, reading through a scroll.
    async fn run_remote(&self, started: Instant, keep: bool) -> QuorixResult<Outcome> {
        let handle = Handle::current();
        let engine = Arc::clone(&self.engine);
        let sec = self.sec.clone();
        let plan = Arc::clone(&self.plan);
        let live = Arc::clone(&self.live);
        let Some(spec) = plan.remote.clone() else {
            return Err(internal("reindex from a remote without a remote"));
        };
        let size = plan.max_docs.map_or(plan.batch_size, |m| {
            plan.batch_size
                .min(usize::try_from(m).unwrap_or(usize::MAX))
        });
        let reader = crate::reindex_remote::RemoteReader::new(
            spec,
            plan.target_indices.clone(),
            size,
            plan.remote_source.clone(),
        );
        let outcome = tokio::task::spawn_blocking(move || {
            let mut pager = RemotePager {
                reader,
                handle: handle.clone(),
            };
            run_worker(
                &handle,
                &engine,
                &sec,
                &plan,
                &mut pager,
                &live.main,
                plan.max_docs,
                None,
            )
        })
        .await
        .map_err(|e| internal(format!("engine task failed: {e}")))??;
        self.finish_run(started, outcome.failures, outcome.dest_indices, keep)
            .await
    }

    /// Refreshes what was written, when the request asks for it, and builds the answer.
    async fn finish_run(
        &self,
        started: Instant,
        failures: Vec<(Value, u16)>,
        dest_indices: BTreeSet<String>,
        keep: bool,
    ) -> QuorixResult<Outcome> {
        let plan = Arc::clone(&self.plan);
        let cancelled = self.live.main.cancel.is_cancelled();
        if plan.refresh && !cancelled {
            let targets: Vec<String> = if dest_indices.is_empty() {
                Vec::new()
            } else {
                dest_indices.into_iter().collect()
            };
            if let Some(ops) = &self.cluster {
                if !targets.is_empty() {
                    ops.refresh(targets).await?;
                }
            } else {
                let engine = Arc::clone(&self.engine);
                tokio::task::spawn_blocking(move || -> QuorixResult<()> {
                    for index in targets {
                        engine.refresh_index(&index)?;
                    }
                    Ok(())
                })
                .await
                .map_err(|e| internal(format!("engine task failed: {e}")))??;
            }
        }

        // A kept result has every counter and the times as text; only the direct answer is shorter.
        let (updated, created) = if keep {
            (true, true)
        } else {
            self.live.include_flags()
        };
        let status = match self.live.status_json(updated, created) {
            Value::Object(map) => map,
            _ => Map::new(),
        };
        let http = failures
            .iter()
            .map(|(_, code)| *code)
            .max()
            .unwrap_or(200)
            .max(200);
        let mut body = Map::new();
        body.insert(
            "took".to_owned(),
            json!(u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX)),
        );
        let timed_out = self.live.main.timed_out.load(Ordering::Relaxed)
            || self
                .live
                .child_workers()
                .iter()
                .any(|(_, w)| w.timed_out.load(Ordering::Relaxed));
        body.insert("timed_out".to_owned(), json!(timed_out));
        if keep {
            for (text, raw) in [
                ("throttled", "throttled_millis"),
                ("throttled_until", "throttled_until_millis"),
            ] {
                let millis = status.get(raw).and_then(Value::as_i64).unwrap_or(0);
                body.insert(
                    text.to_owned(),
                    json!(crate::async_search::TimeValue::from_millis(millis).display()),
                );
            }
        }
        body.extend(status);
        body.insert(
            "failures".to_owned(),
            Value::Array(failures.into_iter().map(|(item, _)| item).collect()),
        );
        Ok(Outcome {
            status: StatusCode::from_u16(http).unwrap_or(StatusCode::OK),
            body: Value::Object(body),
        })
    }

    /// Runs the request to its end and removes the task. Keeps the result when `keep` is set.
    async fn drive(self, keep: bool) -> QuorixResult<Outcome> {
        let result = self.run_inner(keep).await;
        let id = self.guard.task_id().to_owned();
        if keep {
            let (updated, created) = (true, true);
            let task = registry()
                .get_task(&id, true, &self.sec)
                .ok()
                .map(|info| {
                    let mut value = serde_json::to_value(&info.task).unwrap_or(Value::Null);
                    if let Value::Object(map) = &mut value {
                        map.insert("status".to_owned(), self.live.status_json(updated, created));
                    }
                    value
                })
                .unwrap_or(Value::Null);
            let (response, error) = match &result {
                Ok(outcome) => (Some(outcome.body.clone()), None),
                Err(err) => (None, Some(script_aware_error(err))),
            };
            let finished = FinishedTask {
                owner: TaskOwner::from_security(&self.sec, self.plan.target_indices.clone()),
                task,
                response,
                error,
            };
            let evicted = store_finished(&id, finished.clone());
            let engine = Arc::clone(&self.engine);
            let kept = id.clone();
            // Best effort: a failure to write the index does not change the result.
            let _ = tokio::task::spawn_blocking(move || {
                if let Err(err) = crate::tasks_index::store(&engine, &kept, &finished) {
                    eprintln!(
                        "quorix: warning: failed to store task result [{kept}] in [{}]: {err}",
                        crate::tasks_index::TASK_INDEX
                    );
                }
                for old in evicted {
                    crate::tasks_index::remove(&engine, &old);
                }
            })
            .await;
        }
        self.live.main.done.store(true, Ordering::Release);
        live_tasks()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .remove(&id);
        let done = self.live.done.clone();
        drop(self.guard);
        let _ = done.send(true);
        result
    }
}

/// Runs a local `_delete_by_query` synchronously through the existing by-query engine
/// (conditional version deletes, conflict counting, refresh, and failure reporting).
pub(crate) fn run_delete(
    engine: &Arc<SingleNodeEngine>,
    expression: &str,
    body: &str,
    max_docs: usize,
    sec: &SecurityContext,
) -> Result<Value, String> {
    let plan = Plan {
        kind: Kind::Delete,
        description: format!("delete-by-query [{expression}]"),
        target_indices: vec![expression.to_owned()],
        source_expr: expression.to_owned(),
        ignore_unavailable: false,
        allow_no_indices: true,
        search_body: body.as_bytes().to_vec(),
        search_params: BTreeMap::new(),
        batch_size: DEFAULT_BATCH_SIZE.min(max_docs.max(1)),
        max_docs: (max_docs > 0).then_some(max_docs as u64),
        abort_on_conflict: false,
        refresh: true,
        slices: SlicesRequest::Count(1),
        requests_per_second: -1.0,
        script: None,
        dest: None,
        pipeline: None,
        wait_for_completion: true,
        wait_for_active_shards: None,
        write_timeout: None,
        remote: None,
        remote_source: None,
    };
    let run = Run::register(engine, sec, plan, None);
    let outcome = match tokio::runtime::Handle::try_current() {
        Ok(h) if h.runtime_flavor() == tokio::runtime::RuntimeFlavor::MultiThread => {
            h.block_on(run.drive(false))
        }
        _ => std::thread::scope(|s| {
            s.spawn(|| {
                tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .map_err(|e| internal(e.to_string()))?
                    .block_on(run.drive(false))
            })
            .join()
            .unwrap_or_else(|_| Err(internal("delete_by_query thread panicked")))
        }),
    }
    .map_err(|e| e.to_string())?;
    if !outcome.status.is_success() {
        return Err(outcome.body.to_string());
    }
    let failures = outcome
        .body
        .get("failures")
        .and_then(Value::as_array)
        .map_or(0, Vec::len);
    if failures > 0 {
        return Err(format!(
            "delete_by_query had {failures} failure(s): {}",
            outcome.body
        ));
    }
    Ok(outcome.body)
}

/// Handles `_reindex`, `_update_by_query` and `_delete_by_query`.
pub(crate) async fn handle(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
    kind: Kind,
) -> QuorixResult<(StatusCode, Value)> {
    run_handle(engine, ctx, kind, None).await
}

/// Handles `_reindex`, `_update_by_query`, and `_delete_by_query` across multiple nodes using
/// `cluster` for scrolling, bulk writes, and refreshes.
pub async fn handle_with_cluster(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
    kind: Kind,
    cluster: Arc<dyn ClusterByQuery>,
) -> QuorixResult<(StatusCode, Value)> {
    run_handle(engine, ctx, kind, Some(cluster)).await
}

async fn run_handle(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
    kind: Kind,
    cluster: Option<Arc<dyn ClusterByQuery>>,
) -> QuorixResult<(StatusCode, Value)> {
    let plan = match kind {
        Kind::Reindex => parse_reindex(engine, ctx)?,
        Kind::Update | Kind::Delete => parse_by_query(engine, kind, ctx)?,
    };
    let wait = plan.wait_for_completion;
    let run = Run::register(engine, &ctx.security_context, plan, cluster);
    let task_id = run.guard.task_id().to_owned();
    let join = tokio::spawn(run.drive(!wait));
    if !wait {
        return Ok((StatusCode::OK, json!({ "task": task_id })));
    }
    let outcome = join
        .await
        .map_err(|e| internal(format!("request task failed: {e}")))??;
    Ok((outcome.status, outcome.body))
}

/// Task info of a by-query task as the tasks API shows it: with its live status.
pub(crate) fn task_info_json(info: &quorix_search::TaskInfo) -> Value {
    let mut value = serde_json::to_value(info).unwrap_or(Value::Null);
    if let (Value::Object(map), Some(live)) = (&mut value, live_task(&info.task_id())) {
        map.insert("status".to_owned(), live.status_json(true, true));
    }
    value
}

#[cfg(test)]
mod tests {
    use super::*;
    use quorix_common::{ClusterNode, NodeId};

    #[test]
    fn bulk_answer_counts_outcomes_and_conflicts_honoring_proceed_or_abort() {
        let mut cluster_batch = ClusterBatch::default();
        cluster_batch.push_write(
            "index",
            "a",
            Some("1"),
            br#"{"x":1.0}"#,
            Some(1),
            Some(1),
            None,
            None,
            None,
            None,
            false,
        );
        cluster_batch.push_delete("b", "2", Some(2), Some(1), None, None, None);
        cluster_batch.push_write(
            "create",
            "c",
            Some("3"),
            br#"{"y":1e400}"#,
            None,
            None,
            None,
            None,
            None,
            None,
            false,
        );
        let meta = &cluster_batch.meta;
        let answer = json!({
            "took": 5,
            "errors": true,
            "items": [
                {"index": {"_index": "a", "_id": "1", "status": 409, "error": {"type": "version_conflict_engine_exception", "reason": "conflict"}}},
                {"delete": {"_index": "b", "_id": "2", "result": "deleted", "status": 200}},
                {"create": {"_index": "c", "_id": "3", "result": "created", "status": 201}}
            ]
        })
        .to_string();

        let proceed_worker = Worker::new(None, -1.0, CancellationToken::new());
        let mut proceed_batch = BatchResult::default();
        assert!(
            apply_bulk_answer(
                &answer,
                meta,
                false,
                true,
                &proceed_worker,
                &mut proceed_batch
            )
            .is_empty()
        );
        assert_eq!(
            proceed_worker
                .counters
                .version_conflicts
                .load(Ordering::Relaxed),
            1
        );
        assert_eq!(proceed_worker.counters.deleted.load(Ordering::Relaxed), 1);
        assert_eq!(proceed_worker.counters.created.load(Ordering::Relaxed), 1);
        assert!(proceed_batch.failures.is_empty());

        let abort_worker = Worker::new(None, -1.0, CancellationToken::new());
        let mut abort_batch = BatchResult::default();
        assert!(
            apply_bulk_answer(&answer, meta, true, true, &abort_worker, &mut abort_batch)
                .is_empty()
        );
        assert_eq!(abort_batch.failures.len(), 1);
        assert_eq!(abort_batch.failures[0].1, 409);

        // Selective 429 retry returns only the rejected item and preserves its raw bytes.
        let answer_429 = json!({
            "took": 5,
            "errors": true,
            "items": [
                {"index": {"_index": "a", "_id": "1", "result": "updated", "status": 200}},
                {"delete": {"_index": "b", "_id": "2", "result": "deleted", "status": 200}},
                {"create": {"_index": "c", "_id": "3", "status": 429, "error": {"type": "es_rejected_execution_exception", "reason": "busy"}}}
            ]
        })
        .to_string();
        let retry_worker = Worker::new(None, -1.0, CancellationToken::new());
        let mut retry_batch = BatchResult::default();
        let retries = apply_bulk_answer(
            &answer_429,
            meta,
            false,
            true,
            &retry_worker,
            &mut retry_batch,
        );
        assert_eq!(retries, vec![2]);
        assert_eq!(retry_worker.counters.updated.load(Ordering::Relaxed), 1);
        assert_eq!(retry_worker.counters.deleted.load(Ordering::Relaxed), 1);
        assert_eq!(retry_worker.counters.created.load(Ordering::Relaxed), 0);
        let sub = cluster_batch.subset(&retries);
        assert_eq!(sub.meta.len(), 1);
        assert!(sub.ndjson.windows(b"1e400".len()).any(|w| w == b"1e400"));

        // Truncated bulk replies must record failures warning that writes may have executed.
        let mut short_batch = BatchResult::default();
        assert!(
            apply_bulk_answer(
                r#"{"items":[]}"#,
                meta,
                false,
                false,
                &abort_worker,
                &mut short_batch,
            )
            .is_empty()
        );
        assert_eq!(short_batch.failures.len(), 3);
        assert!(
            short_batch.failures[0].0["cause"]["reason"]
                .as_str()
                .is_some_and(|r| r.contains("may have been executed"))
        );
    }

    /// A task is looked up by the id of the node, never by its name.
    #[test]
    fn tasks_carry_the_id_of_the_node() {
        let id = NodeId::new("n-1f3a").expect("node id");
        let node = ClusterNode {
            raft_id: ClusterNode::raft_id_for(&id),
            id,
            name: "search-1".to_owned(),
            control_addr: String::new(),
            data_addr: String::new(),
            http_addr: String::new(),
            roles: vec!["data".to_owned()],
            version: String::new(),
            attributes: std::collections::BTreeMap::new(),
            present: true,
            placement_version: 0,
            process_id: String::new(),
        };
        let registry = registry_of(Some(&node));
        assert_eq!(registry.node_id(), "n-1f3a");
        assert_eq!(registry.node_name(), "search-1");
    }

    #[test]
    fn cluster_guards_require_concurrency_version_and_resolve_write_target() {
        let base = SourceDoc {
            index: "idx".to_owned(),
            id: "1".to_owned(),
            source: Some(br#"{}"#.to_vec()),
            routing: None,
            version: Some(3),
            seq_no: Some(7),
            primary_term: Some(2),
        };
        assert_eq!(require_concurrency(&base).unwrap(), (7, 2));
        for (seq, term) in [(None, Some(2)), (Some(7), None), (None, None)] {
            let mut d = base.clone();
            d.seq_no = seq;
            d.primary_term = term;
            assert!(require_concurrency(&d).is_err());
        }

        assert_eq!(require_external_version(&base).unwrap(), 3);
        let mut no_ver = base.clone();
        no_ver.version = None;
        assert!(require_external_version(&no_ver).is_err());
        let mut huge_ver = base;
        huge_ver.version = Some(u64::MAX);
        assert!(require_external_version(&huge_ver).is_err());

        let mut state = quorix_common::ClusterState::empty(quorix_common::IndexUuid::NIL, "test");
        let mut multi_alias = BTreeMap::new();
        multi_alias.insert(
            "idx-old".to_owned(),
            quorix_common::AliasDefinition::default(),
        );
        multi_alias.insert(
            "idx-write".to_owned(),
            quorix_common::AliasDefinition {
                is_write_index: Some(true),
                ..Default::default()
            },
        );
        Arc::make_mut(&mut state.aliases).insert("events-alias".to_owned(), Arc::new(multi_alias));
        let mut single_alias = BTreeMap::new();
        single_alias.insert(
            "idx-only".to_owned(),
            quorix_common::AliasDefinition::default(),
        );
        Arc::make_mut(&mut state.aliases).insert("only-alias".to_owned(), Arc::new(single_alias));
        Arc::make_mut(&mut state.data_streams).insert(
            "logs".to_owned(),
            Arc::new(quorix_common::DataStreamMetadata {
                name: "logs".to_owned(),
                timestamp_field: "@timestamp".to_owned(),
                generation: 2,
                backing_indices: vec![".ds-logs-000001".to_owned(), ".ds-logs-000002".to_owned()],
                template: "logs-tpl".to_owned(),
                hidden: false,
                allow_custom_routing: false,
                created_at_ms: 0,
            }),
        );
        assert_eq!(resolve_write_target_name(&state, "idx-a"), "idx-a");
        assert_eq!(
            resolve_write_target_name(&state, "events-alias"),
            "idx-write"
        );
        assert_eq!(resolve_write_target_name(&state, "only-alias"), "idx-only");
        assert_eq!(resolve_write_target_name(&state, "logs"), ".ds-logs-000002");
        assert!(check_self_reindex(&state, &["idx-write".to_owned()], "events-alias").is_err());
        assert!(check_self_reindex(&state, &[".ds-logs-000002".to_owned()], "logs").is_err());
        assert!(check_self_reindex(&state, &["idx-old".to_owned()], "events-alias").is_ok());

        let plan = Plan {
            kind: Kind::Update,
            description: String::new(),
            target_indices: Vec::new(),
            source_expr: "idx".to_owned(),
            ignore_unavailable: false,
            allow_no_indices: true,
            search_body: Vec::new(),
            search_params: BTreeMap::new(),
            batch_size: 10,
            max_docs: None,
            abort_on_conflict: true,
            refresh: false,
            slices: SlicesRequest::Count(1),
            requests_per_second: -1.0,
            script: None,
            dest: None,
            pipeline: None,
            wait_for_completion: true,
            wait_for_active_shards: None,
            write_timeout: None,
            remote: None,
            remote_source: None,
        };
        let opts = update_delete_opts(&no_ver, &plan, &SecurityContext::unrestricted());
        assert_eq!(opts.if_seq_no, Some(7));
        assert_eq!(opts.if_primary_term, Some(2));
    }

    #[test]
    fn check_scroll_continuation_rejects_missing_scroll_id_on_full_page() {
        assert!(check_scroll_continuation(10, 10, false, false).is_err());
        assert!(check_scroll_continuation(10, 10, false, true).is_ok());
        assert!(check_scroll_continuation(9, 10, false, false).is_ok());
        assert!(check_scroll_continuation(10, 10, true, false).is_ok());
    }

    #[test]
    fn scroll_keep_alive_adds_throttle_wait_time() {
        assert_eq!(
            scroll_keep_alive_for(CLUSTER_SCROLL_KEEP_ALIVE_MS, Duration::ZERO),
            "300000ms"
        );
        assert_eq!(
            scroll_keep_alive_for(CLUSTER_SCROLL_KEEP_ALIVE_MS, Duration::from_secs(1000)),
            "1300000ms"
        );
        assert_eq!(
            scroll_keep_alive_for(u64::MAX - 5, Duration::from_secs(10)),
            format!("{}ms", u64::MAX)
        );
    }

    #[test]
    fn should_flush_cluster_batch_bounds_memory_but_allows_single_large_doc() {
        assert!(!should_flush_cluster_batch(
            0,
            MAX_CLUSTER_BULK_BYTES + 1,
            false
        ));
        assert!(!should_flush_cluster_batch(1024, 1024, true));
        assert!(should_flush_cluster_batch(
            MAX_CLUSTER_BULK_BYTES - 10,
            11,
            true
        ));
    }

    #[test]
    fn classify_bulk_err_retries_429_and_preserves_4xx() {
        let too_many = QuorixError::Typed {
            status: 429,
            error_type: "es_rejected_execution_exception".to_owned(),
            reason: "busy".to_owned(),
            caused_by: None,
        };
        assert!(matches!(
            classify_bulk_err(too_many.clone(), true),
            BulkErrAction::Retry
        ));
        match classify_bulk_err(too_many, false) {
            BulkErrAction::Fail(err) => {
                assert_eq!(err.status_code(), 429);
                assert!(!err.to_string().contains("may have been executed"));
            }
            BulkErrAction::Retry => panic!("expected Fail"),
        }

        let forbidden = QuorixError::Forbidden {
            reason: "denied".to_owned(),
        };
        match classify_bulk_err(forbidden, true) {
            BulkErrAction::Fail(err) => {
                assert_eq!(err.status_code(), 403);
                assert!(!err.to_string().contains("may have been executed"));
            }
            BulkErrAction::Retry => panic!("expected Fail"),
        }

        let unavailable = QuorixError::Typed {
            status: 503,
            error_type: "unavailable_shards_exception".to_owned(),
            reason: "node down".to_owned(),
            caused_by: None,
        };
        match classify_bulk_err(unavailable, true) {
            BulkErrAction::Fail(err) => {
                assert_eq!(err.status_code(), 503);
                assert!(err.to_string().contains("may have been executed"));
            }
            BulkErrAction::Retry => panic!("expected Fail"),
        }
    }

    struct HangingScroll;

    impl ClusterByQuery for HangingScroll {
        fn scroll_first(
            &self,
            _expr: &str,
            _targets: &quorix_index::ResolvedTarget,
            _params: BTreeMap<String, String>,
            _body: Vec<u8>,
        ) -> quorix_common::BoxFuture<'_, QuorixResult<ClusterPage>> {
            Box::pin(std::future::pending())
        }

        fn scroll_next(
            &self,
            _scroll_id: String,
            _keep_alive: String,
        ) -> quorix_common::BoxFuture<'_, QuorixResult<ClusterPage>> {
            Box::pin(std::future::pending())
        }

        fn scroll_clear(&self, _scroll_id: String) -> quorix_common::BoxFuture<'_, ()> {
            Box::pin(async {})
        }

        fn bulk(
            &self,
            _params: BTreeMap<String, String>,
            _ndjson: Vec<u8>,
        ) -> quorix_common::BoxFuture<'_, QuorixResult<String>> {
            Box::pin(async { Ok(String::new()) })
        }

        fn refresh(&self, _indices: Vec<String>) -> quorix_common::BoxFuture<'_, QuorixResult<()>> {
            Box::pin(async { Ok(()) })
        }
    }

    #[test]
    fn cluster_pager_cancels_hanging_scroll_immediately() {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("rt");
        let handle = rt.handle().clone();
        let cancel = CancellationToken::new();
        cancel.cancel();
        let mut pager = ClusterPager {
            ops: Arc::new(HangingScroll),
            handle,
            expr: "idx".to_owned(),
            targets: quorix_index::ResolvedTarget::default(),
            params: BTreeMap::new(),
            body: Vec::new(),
            batch_size: 10,
            base_keep_alive_ms: CLUSTER_SCROLL_KEEP_ALIVE_MS,
            scroll_id: Some("m.s1".to_owned()),
            cancel,
        };
        let res = std::thread::spawn(move || pager.next_page(false, Duration::ZERO))
            .join()
            .expect("join");
        assert!(matches!(res, Err(QuorixError::TaskCancelled { .. })));
    }

    #[derive(Debug)]
    struct TestRulesPolicy(quorix_common::IndexRules);

    impl quorix_common::AccessPolicy for TestRulesPolicy {
        fn allows_cluster(&self, _action: &str) -> bool {
            false
        }
        fn allows_index(&self, _action: &str, _names: &[&str]) -> bool {
            true
        }
        fn index_rules(&self, _names: &[&str]) -> quorix_common::IndexRules {
            self.0.clone()
        }
        fn has_rules(&self) -> bool {
            true
        }
        fn has_rules_overlapping(&self, _pattern: &str) -> bool {
            true
        }
    }

    #[test]
    fn local_snapshot_pager_isolates_snapshot_applies_rules_and_releases() {
        let engine = crate::new_engine().expect("engine");
        engine.create_index("s", b"{}").expect("create");
        let docs = [
            (
                "1",
                br#"{"grp":"a","secret":"x1","mail":"a@b.c"}"#.as_slice(),
            ),
            (
                "2",
                br#"{"grp":"b","secret":"x2","mail":"b@b.c"}"#.as_slice(),
            ),
            (
                "3",
                br#"{"grp":"a","secret":"x3","mail":"c@b.c"}"#.as_slice(),
            ),
            (
                "4",
                br#"{"grp":"a","secret":"x4","mail":"d@b.c"}"#.as_slice(),
            ),
        ];
        for (id, body) in docs {
            engine
                .index_doc("s", Some(id), body, &WriteOptions::default())
                .expect("index");
        }
        engine.refresh_index("s").expect("refresh");

        let resolved = engine
            .resolve_search_targets(Some("s"), false, false)
            .expect("resolve");
        let raw_scope = Arc::new(engine.open_search_scope(resolved).expect("open scope"));
        let mut req = SearchRequest::new("s", Query::match_all());
        req.size = 2;

        // Snapshot isolation: mutate and refresh live index after page 1.
        let mut pager = LocalSnapshotPager {
            engine: Arc::clone(&engine),
            raw_scope: Some(Arc::clone(&raw_scope)),
            sec: SecurityContext::unrestricted(),
            request: req.clone(),
            search_after: None,
        };
        let p1 = pager.next_page(true, Duration::ZERO).expect("page 1");
        assert_eq!(p1.total, 4);
        assert_eq!(p1.docs.len(), 2);
        assert_eq!(Arc::strong_count(&raw_scope), 2);
        for d in &p1.docs {
            engine
                .delete_doc("s", &d.id, &WriteOptions::default())
                .expect("delete live");
        }
        engine
            .index_doc(
                "s",
                Some("99"),
                br#"{"grp":"a","secret":"new","mail":"n@b.c"}"#,
                &WriteOptions::default(),
            )
            .expect("insert new");
        engine.refresh_index("s").expect("refresh live");
        let p2 = pager.next_page(false, Duration::ZERO).expect("page 2");
        assert_eq!(p2.docs.len(), 2);
        let mut seen: BTreeSet<String> = p1.docs.into_iter().map(|d| d.id).collect();
        seen.extend(p2.docs.into_iter().map(|d| d.id));
        assert_eq!(
            seen,
            ["1", "2", "3", "4"]
                .into_iter()
                .map(str::to_owned)
                .collect()
        );
        // Snapshot is released immediately on finish().
        pager.finish();
        assert_eq!(Arc::strong_count(&raw_scope), 1);

        // DLS + FLS + masking apply identically on LocalSnapshotPager.
        let rules = quorix_common::IndexRules {
            dls: quorix_common::DlsFilter::Predicate {
                expr_hash: 1,
                raw_query_json: r#"{"term":{"grp":"a"}}"#.to_owned(),
                has_user_substitution: false,
            },
            fls: quorix_common::FlsPolicy::Exclude(vec!["secret".to_owned()]),
            masking: vec![quorix_common::FieldMaskingRule::new(
                "mail",
                quorix_common::MaskingAlgorithm::Blake2bHash,
            )],
        };
        let sec = SecurityContext::unrestricted().with_access(Arc::new(TestRulesPolicy(rules)));
        let mut sec_req = req;
        sec_req.size = 10;
        let mut sec_pager = LocalSnapshotPager {
            engine: Arc::clone(&engine),
            raw_scope: Some(Arc::clone(&raw_scope)),
            sec,
            request: sec_req,
            search_after: None,
        };
        let sp = sec_pager.next_page(true, Duration::ZERO).expect("sec page");
        assert_eq!(sp.docs.len(), 3);
        for d in &sp.docs {
            assert_ne!(d.id, "2", "DLS must hide grp=b");
            let v: Value = serde_json::from_slice(d.source.as_deref().expect("src")).expect("json");
            assert_eq!(v["grp"], "a");
            assert!(v.get("secret").is_none(), "FLS must hide secret: {v}");
            assert_ne!(
                v["mail"].as_str(),
                Some("a@b.c"),
                "masking must transform mail: {v}"
            );
            assert_ne!(v["mail"].as_str(), Some("c@b.c"));
            assert_ne!(v["mail"].as_str(), Some("d@b.c"));
        }
        // Snapshot is also released on drop without calling finish().
        drop(sec_pager);
        assert_eq!(Arc::strong_count(&raw_scope), 1);
    }

    #[test]
    fn apply_structured_outcomes_fallback_and_executed_guard() {
        let mk = |op, id: &str, if_seq_no| TypedBulkAction {
            op,
            index: "idx".to_owned(),
            id: Some(id.to_owned()),
            source: crate::Bytes::from_static(br#"{"x":1}"#),
            if_seq_no,
            if_primary_term: if_seq_no.map(|_| 1),
            routing: None,
            pipeline: None,
            version: None,
            version_type: None,
            require_alias: false,
        };
        let actions = vec![
            mk(crate::sax::BulkOp::Index, "1", None),
            mk(crate::sax::BulkOp::Delete, "2", Some(5)),
            mk(crate::sax::BulkOp::Index, "3", None),
            mk(crate::sax::BulkOp::Index, "4", None),
            mk(crate::sax::BulkOp::Delete, "5", Some(7)),
            mk(crate::sax::BulkOp::Delete, "6", None),
            mk(crate::sax::BulkOp::Create, "7", None),
        ];
        let outcomes = vec![
            // Not executed NotPrimary -> safe cluster fallback.
            crate::core_handler::StructuredBulkItem {
                index: "idx".to_owned(),
                status: 503,
                result: None,
                error: Some(QuorixError::Replication {
                    fault: quorix_common::ReplicationFault::NotPrimary,
                    reason: "moved".to_owned(),
                }),
                executed: false,
            },
            // Executed + NotPrimary (lost primary mid-replication) -> NEVER retry/fallback.
            crate::core_handler::StructuredBulkItem {
                index: "idx".to_owned(),
                status: 503,
                result: None,
                error: Some(QuorixError::Replication {
                    fault: quorix_common::ReplicationFault::NotPrimary,
                    reason: "demoted".to_owned(),
                }),
                executed: true,
            },
            // Not executed 429 -> retry_429.
            crate::core_handler::StructuredBulkItem {
                index: "idx".to_owned(),
                status: 429,
                result: None,
                error: Some(QuorixError::Typed {
                    status: 429,
                    error_type: "es_rejected_execution_exception".to_owned(),
                    reason: "busy".to_owned(),
                    caused_by: None,
                }),
                executed: false,
            },
            // Executed 429 -> fail with may-have-been-executed, NEVER retry.
            crate::core_handler::StructuredBulkItem {
                index: "idx".to_owned(),
                status: 429,
                result: None,
                error: Some(QuorixError::Typed {
                    status: 429,
                    error_type: "es_rejected_execution_exception".to_owned(),
                    reason: "busy".to_owned(),
                    caused_by: None,
                }),
                executed: true,
            },
            // 404 delete with if_seq_no -> version conflict.
            crate::core_handler::StructuredBulkItem {
                index: "idx".to_owned(),
                status: 404,
                result: Some(WriteResult::NotFound),
                error: None,
                executed: true,
            },
            // 404 delete without if_seq_no -> counted as deleted (matches OpenSearch 3.10.1), not conflict.
            crate::core_handler::StructuredBulkItem {
                index: "idx".to_owned(),
                status: 404,
                result: Some(WriteResult::NotFound),
                error: None,
                executed: true,
            },
            // Successful create -> counted as created.
            crate::core_handler::StructuredBulkItem {
                index: "idx".to_owned(),
                status: 201,
                result: Some(WriteResult::Created),
                error: None,
                executed: true,
            },
        ];
        let worker = Worker::new(None, -1.0, CancellationToken::new());
        let mut batch = BatchResult::default();
        let applied =
            apply_structured_outcomes(&actions, outcomes, false, true, &worker, &mut batch);
        assert_eq!(applied.fallback_cluster, vec![0]);
        assert_eq!(applied.retry_429, vec![2]);
        assert_eq!(worker.counters.created.load(Ordering::Relaxed), 1);
        assert_eq!(worker.counters.deleted.load(Ordering::Relaxed), 1);
        assert_eq!(worker.counters.version_conflicts.load(Ordering::Relaxed), 1);
        assert_eq!(batch.failures.len(), 2);
        assert!(batch.failures.iter().all(|(f, _)| {
            f["cause"]["reason"]
                .as_str()
                .is_some_and(|r| r.contains("may have been executed"))
        }));
    }

    struct CountingFallbackCluster {
        calls: AtomicU64,
        fail_if_called: bool,
    }

    impl ClusterByQuery for CountingFallbackCluster {
        fn can_write_local(&self, _indices: &[&str]) -> bool {
            true
        }
        fn scroll_first(
            &self,
            _expr: &str,
            _targets: &quorix_index::ResolvedTarget,
            _params: BTreeMap<String, String>,
            _body: Vec<u8>,
        ) -> quorix_common::BoxFuture<'_, QuorixResult<ClusterPage>> {
            Box::pin(async { unreachable!() })
        }
        fn scroll_next(
            &self,
            _scroll_id: String,
            _keep_alive: String,
        ) -> quorix_common::BoxFuture<'_, QuorixResult<ClusterPage>> {
            Box::pin(async { unreachable!() })
        }
        fn scroll_clear(&self, _scroll_id: String) -> quorix_common::BoxFuture<'_, ()> {
            Box::pin(async {})
        }
        fn bulk(
            &self,
            _params: BTreeMap<String, String>,
            _ndjson: Vec<u8>,
        ) -> quorix_common::BoxFuture<'_, QuorixResult<String>> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            if self.fail_if_called {
                return Box::pin(async { Err(internal("unexpected fallback")) });
            }
            Box::pin(async {
                Ok(json!({
                    "took": 1,
                    "errors": false,
                    "items": [{"index": {"_index": "dst", "_id": "d1", "result": "created", "status": 201}}]
                })
                .to_string())
            })
        }
        fn refresh(&self, _indices: Vec<String>) -> quorix_common::BoxFuture<'_, QuorixResult<()>> {
            Box::pin(async { Ok(()) })
        }
    }

    struct NotPrimaryHook;

    impl crate::replication::ReplicationHook for NotPrimaryHook {
        fn begin_write(
            &self,
            _uuid: &quorix_common::IndexUuid,
            index: &str,
            _wait: Option<&str>,
        ) -> QuorixResult<crate::replication::WritePermit> {
            Err(QuorixError::Replication {
                fault: quorix_common::ReplicationFault::NotPrimary,
                reason: format!("not primary for [{index}]"),
            })
        }
        fn replicate(
            &self,
            _batch: crate::replication::OpBatch,
        ) -> QuorixResult<crate::replication::ShardAck> {
            unreachable!()
        }
    }

    #[test]
    fn reindex_without_versions_falls_back_when_not_executed_locally() {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("rt");
        let engine = crate::new_engine().expect("engine");
        engine.create_index("dst", b"{}").expect("create");
        engine
            .set_replication_hook(Arc::new(NotPrimaryHook))
            .expect("hook");
        let ops_impl = Arc::new(CountingFallbackCluster {
            calls: AtomicU64::new(0),
            fail_if_called: false,
        });
        let ops: Arc<dyn ClusterByQuery> = ops_impl.clone();
        let plan = Plan {
            kind: Kind::Reindex,
            description: String::new(),
            target_indices: Vec::new(),
            source_expr: "src".to_owned(),
            ignore_unavailable: false,
            allow_no_indices: true,
            search_body: Vec::new(),
            search_params: BTreeMap::new(),
            batch_size: 10,
            max_docs: None,
            abort_on_conflict: false,
            refresh: false,
            slices: SlicesRequest::Count(1),
            requests_per_second: -1.0,
            script: None,
            dest: None,
            pipeline: None,
            wait_for_completion: true,
            wait_for_active_shards: None,
            write_timeout: None,
            remote: None,
            remote_source: None,
        };
        let worker = Worker::new(None, -1.0, CancellationToken::new());
        let mut batch = BatchResult::default();
        let action = TypedBulkAction {
            op: crate::sax::BulkOp::Index,
            index: "dst".to_owned(),
            id: Some("d1".to_owned()),
            source: crate::Bytes::from_static(br#"{"n":1}"#),
            if_seq_no: None,
            if_primary_term: None,
            routing: None,
            pipeline: None,
            version: None,
            version_type: None,
            require_alias: false,
        };
        send_typed_batch(
            rt.handle(),
            &engine,
            &SecurityContext::unrestricted(),
            &ops,
            &plan,
            &worker,
            vec![action],
            &mut batch,
        );
        assert_eq!(ops_impl.calls.load(Ordering::Relaxed), 1);
        assert_eq!(worker.counters.created.load(Ordering::Relaxed), 1);
        assert!(batch.failures.is_empty());
        let counted = engine
            .count(
                &["dst".to_owned()],
                &quorix_search::CountRequest::new(Query::match_all()),
            )
            .expect("count");
        assert_eq!(counted.response.count, 0);
    }

    struct ScriptedPager {
        pages: VecDeque<Page>,
        finished: Arc<AtomicBool>,
    }

    impl Pager for ScriptedPager {
        fn next_page(&mut self, _first: bool, _extra_keep_alive: Duration) -> QuorixResult<Page> {
            Ok(self.pages.pop_front().unwrap_or(Page {
                docs: Vec::new(),
                last_sort: None,
                total: 0,
                timed_out: false,
            }))
        }
        fn finish(&mut self) {
            self.finished.store(true, Ordering::Release);
        }
    }

    #[test]
    fn reindex_script_delete_with_external_version_type_returns_400() {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("rt");
        let engine = crate::new_engine().expect("engine");
        engine.create_index("rd_dst", b"{}").expect("create");
        let mk_plan = |vk: VersionKind| Plan {
            kind: Kind::Reindex,
            description: String::new(),
            target_indices: Vec::new(),
            source_expr: "rd_src".to_owned(),
            ignore_unavailable: false,
            allow_no_indices: true,
            search_body: Vec::new(),
            search_params: BTreeMap::new(),
            batch_size: 10,
            max_docs: None,
            abort_on_conflict: false,
            refresh: false,
            slices: SlicesRequest::Count(1),
            requests_per_second: -1.0,
            script: Some(ScriptSpec {
                lang: "painless".to_owned(),
                source: "if (ctx._source.op == 'delete') { ctx.op = 'delete'; }".to_owned(),
                params: BTreeMap::new(),
            }),
            dest: Some(Dest {
                require_alias: false,
                index: "rd_dst".to_owned(),
                create: false,
                version_kind: vk,
                routing: RoutingSpec::Unset,
                pipeline: None,
            }),
            pipeline: None,
            wait_for_completion: true,
            wait_for_active_shards: None,
            write_timeout: None,
            remote: None,
            remote_source: None,
        };
        let mk_doc = |id: &str, ver: u64, op: &str| SourceDoc {
            index: "rd_src".to_owned(),
            id: id.to_owned(),
            source: Some(format!(r#"{{"op":"{op}"}}"#).into_bytes()),
            routing: None,
            version: Some(ver),
            seq_no: Some(0),
            primary_term: Some(1),
        };
        let ops: Arc<dyn ClusterByQuery> = Arc::new(CountingFallbackCluster {
            calls: AtomicU64::new(0),
            fail_if_called: true,
        });

        // 1) Typed/cluster path: same page [index, delete] returns 400 and writes 0 docs.
        for vk in [VersionKind::External, VersionKind::ExternalGte] {
            let plan = mk_plan(vk);
            let worker = Worker::new(None, -1.0, CancellationToken::new());
            let mut writer = Writer {
                engine: &engine,
                sec: &SecurityContext::unrestricted(),
                plan: &plan,
                worker: &worker,
                mutator: Some(
                    CompiledSourceMutator::compile_update(plan.script.as_ref().unwrap())
                        .expect("compile"),
                ),
            };
            let mut batch = BatchResult::default();
            let err = write_typed_page_docs(
                rt.handle(),
                &engine,
                &SecurityContext::unrestricted(),
                &ops,
                &plan,
                &worker,
                &mut writer,
                vec![mk_doc("idx1", 5, "index"), mk_doc("del2", 5, "delete")],
                None,
                &mut batch,
            )
            .expect_err("must return 400");
            assert!(
                matches!(err, QuorixError::ActionRequestValidation { ref reason } if reason.contains("internal versioning can not be used")),
                "unexpected error: {err}"
            );
            engine.refresh_index("rd_dst").expect("refresh");
            let counted = engine
                .count(
                    &["rd_dst".to_owned()],
                    &quorix_search::CountRequest::new(Query::match_all()),
                )
                .expect("count");
            assert_eq!(counted.response.count, 0);
        }

        // 2) Local reindex_doc path also returns 400 for external and external_gte.
        for vk in [VersionKind::External, VersionKind::ExternalGte] {
            let plan = mk_plan(vk);
            let worker = Worker::new(None, -1.0, CancellationToken::new());
            let mut writer = Writer {
                engine: &engine,
                sec: &SecurityContext::unrestricted(),
                plan: &plan,
                worker: &worker,
                mutator: Some(
                    CompiledSourceMutator::compile_update(plan.script.as_ref().unwrap())
                        .expect("compile"),
                ),
            };
            let mut batch = BatchResult::default();
            let err = writer
                .write_doc(&mk_doc("d3", 5, "delete"), &mut batch, false, true)
                .expect_err("must return 400");
            assert!(
                matches!(err, QuorixError::ActionRequestValidation { ref reason } if reason.contains("internal versioning can not be used")),
                "unexpected error: {err}"
            );
        }
    }

    #[test]
    fn max_docs_matches_opensearch_310_cases() {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("rt");
        let ops: Arc<dyn ClusterByQuery> = Arc::new(CountingFallbackCluster {
            calls: AtomicU64::new(0),
            fail_if_called: true,
        });
        let mk_doc = |id: usize| SourceDoc {
            index: "md_src".to_owned(),
            id: id.to_string(),
            source: Some(format!(r#"{{"n":{id}}}"#).into_bytes()),
            routing: None,
            version: Some(1),
            seq_no: Some(0),
            primary_term: Some(1),
        };
        let run_case = |idx: &str,
                        seed_conflicts: usize,
                        batch_size: usize,
                        max_docs: u64,
                        script: Option<&str>,
                        expect: (u64, u64, u64, u64, u64)| {
            let engine = crate::new_engine().expect("engine");
            engine.create_index(idx, b"{}").expect("create");
            for i in 0..seed_conflicts {
                engine
                    .index_doc(
                        idx,
                        Some(&i.to_string()),
                        br#"{"n":99}"#,
                        &WriteOptions::default(),
                    )
                    .expect("seed");
            }
            engine.refresh_index(idx).expect("refresh");
            let all_docs: Vec<SourceDoc> = (0..10).map(mk_doc).collect();
            let make_pages = || -> VecDeque<Page> {
                all_docs
                    .chunks(batch_size)
                    .map(|chunk| Page {
                        docs: chunk.to_vec(),
                        last_sort: None,
                        total: 10,
                        timed_out: false,
                    })
                    .collect()
            };
            let plan = Plan {
                kind: Kind::Reindex,
                description: String::new(),
                target_indices: Vec::new(),
                source_expr: "md_src".to_owned(),
                ignore_unavailable: false,
                allow_no_indices: true,
                search_body: Vec::new(),
                search_params: BTreeMap::new(),
                batch_size,
                max_docs: Some(max_docs),
                abort_on_conflict: false,
                refresh: false,
                slices: SlicesRequest::Count(1),
                requests_per_second: -1.0,
                script: script.map(|s| ScriptSpec {
                    lang: "painless".to_owned(),
                    source: s.to_owned(),
                    params: BTreeMap::new(),
                }),
                dest: Some(Dest {
                    require_alias: false,
                    index: idx.to_owned(),
                    create: script.is_none(),
                    version_kind: VersionKind::Internal,
                    routing: RoutingSpec::Unset,
                    pipeline: None,
                }),
                pipeline: None,
                wait_for_completion: true,
                wait_for_active_shards: None,
                write_timeout: None,
                remote: None,
                remote_source: None,
            };
            // Verify both clustered (write_typed_page_docs) and non-cluster (drain_pages) paths.
            let mut pager = ScriptedPager {
                pages: make_pages(),
                finished: Arc::new(AtomicBool::new(false)),
            };
            let worker = Worker::new(None, -1.0, CancellationToken::new());
            let out = run_worker(
                rt.handle(),
                &engine,
                &SecurityContext::unrestricted(),
                &plan,
                &mut pager,
                &worker,
                Some(max_docs),
                Some(&ops),
            )
            .expect("cluster run");
            assert!(out.failures.is_empty());
            let got = (
                worker.counters.total.load(Ordering::Relaxed),
                worker.counters.created.load(Ordering::Relaxed),
                worker.counters.noops.load(Ordering::Relaxed),
                worker.counters.version_conflicts.load(Ordering::Relaxed),
                worker.counters.batches.load(Ordering::Relaxed),
            );
            assert_eq!(got, expect, "cluster case {idx}");

            let engine2 = crate::new_engine().expect("engine2");
            engine2.create_index(idx, b"{}").expect("create2");
            for i in 0..seed_conflicts {
                engine2
                    .index_doc(
                        idx,
                        Some(&i.to_string()),
                        br#"{"n":99}"#,
                        &WriteOptions::default(),
                    )
                    .expect("seed2");
            }
            engine2.refresh_index(idx).expect("refresh2");
            let mut pager2 = ScriptedPager {
                pages: make_pages(),
                finished: Arc::new(AtomicBool::new(false)),
            };
            let worker2 = Worker::new(None, -1.0, CancellationToken::new());
            let out2 = run_worker(
                rt.handle(),
                &engine2,
                &SecurityContext::unrestricted(),
                &plan,
                &mut pager2,
                &worker2,
                Some(max_docs),
                None,
            )
            .expect("local run");
            assert!(out2.failures.is_empty());
            let got2 = (
                worker2.counters.total.load(Ordering::Relaxed),
                worker2.counters.created.load(Ordering::Relaxed),
                worker2.counters.noops.load(Ordering::Relaxed),
                worker2.counters.version_conflicts.load(Ordering::Relaxed),
                worker2.counters.batches.load(Ordering::Relaxed),
            );
            assert_eq!(got2, expect, "local case {idx}");
        };

        // (total, created, noops, version_conflicts, batches) measured live on OpenSearch 3.10.1.
        run_case("c4_reindex", 2, 10, 2, None, (2, 0, 0, 2, 1));
        run_case("c4b_reindex", 4, 10, 2, None, (2, 0, 0, 2, 1));
        run_case(
            "c4_noop",
            0,
            10,
            2,
            Some("if (ctx._source.n < 2) { ctx.op = 'noop'; }"),
            (2, 0, 2, 0, 1),
        );
        run_case("c4_conf_2_of_10_max3", 2, 10, 3, None, (3, 1, 0, 2, 1));
        run_case("c4_conf_2_of_10_s2", 2, 2, 2, None, (2, 2, 0, 2, 2));
    }

    #[test]
    fn delete_not_found_with_external_version_matches_on_local_and_routed_paths() {
        let engine = crate::new_engine().expect("engine");
        engine.create_index("dn_dst", b"{}").expect("create");
        engine
            .index_doc(
                "dn_dst",
                Some("existing"),
                br#"{"n":1}"#,
                &WriteOptions {
                    version: Some(5),
                    version_type: Some("external".to_owned()),
                    ..Default::default()
                },
            )
            .expect("seed");
        engine.refresh_index("dn_dst").expect("refresh");

        let mk_action = |id: &str, vt: &'static str, ver: u64| TypedBulkAction {
            op: crate::sax::BulkOp::Delete,
            index: "dn_dst".to_owned(),
            id: Some(id.to_owned()),
            routing: None,
            pipeline: None,
            source: crate::Bytes::new(),
            if_seq_no: None,
            if_primary_term: None,
            version: Some(ver),
            version_type: Some(vt),
            require_alias: false,
        };
        let actions = vec![
            mk_action("miss_ext", "external", 8),
            mk_action("miss_gte", "external_gte", 8),
            mk_action("existing", "external", 8),
        ];

        // 1) Local typed bulk path.
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("rt");
        let ops: Arc<dyn ClusterByQuery> = Arc::new(CountingFallbackCluster {
            calls: AtomicU64::new(0),
            fail_if_called: true,
        });
        let plan = Plan {
            kind: Kind::Reindex,
            description: String::new(),
            target_indices: Vec::new(),
            source_expr: "dn_src".to_owned(),
            ignore_unavailable: false,
            allow_no_indices: true,
            search_body: Vec::new(),
            search_params: BTreeMap::new(),
            batch_size: 10,
            max_docs: None,
            abort_on_conflict: true,
            refresh: false,
            slices: SlicesRequest::Count(1),
            requests_per_second: -1.0,
            script: Some(ScriptSpec {
                lang: "painless".to_owned(),
                source: "ctx.op = 'delete'".to_owned(),
                params: BTreeMap::new(),
            }),
            dest: Some(Dest {
                require_alias: false,
                index: "dn_dst".to_owned(),
                create: false,
                version_kind: VersionKind::External,
                routing: RoutingSpec::Unset,
                pipeline: None,
            }),
            pipeline: None,
            wait_for_completion: true,
            wait_for_active_shards: None,
            write_timeout: None,
            remote: None,
            remote_source: None,
        };
        let local_worker = Worker::new(None, -1.0, CancellationToken::new());
        let mut local_batch = BatchResult::default();
        send_typed_batch(
            rt.handle(),
            &engine,
            &SecurityContext::unrestricted(),
            &ops,
            &plan,
            &local_worker,
            actions,
            &mut local_batch,
        );
        assert!(
            local_batch.failures.is_empty(),
            "{:?}",
            local_batch.failures
        );
        assert_eq!(local_worker.counters.deleted.load(Ordering::Relaxed), 3);
        assert_eq!(
            local_worker
                .counters
                .version_conflicts
                .load(Ordering::Relaxed),
            0
        );

        // 2) Routed HTTP bulk answer path with the same 404 not_found deletes followed by a hit.
        let routed_meta = vec![
            ClusterActionMeta {
                op: "delete",
                index: "dn_dst".to_owned(),
                id: Some("miss_ext".to_owned()),
                is_delete: true,
                has_if_seq_no: false,
                range: 0..0,
            },
            ClusterActionMeta {
                op: "delete",
                index: "dn_dst".to_owned(),
                id: Some("miss_gte".to_owned()),
                is_delete: true,
                has_if_seq_no: false,
                range: 0..0,
            },
            ClusterActionMeta {
                op: "delete",
                index: "dn_dst".to_owned(),
                id: Some("existing".to_owned()),
                is_delete: true,
                has_if_seq_no: false,
                range: 0..0,
            },
        ];
        let routed_reply = json!({
            "took": 1,
            "errors": false,
            "items": [
                {"delete": {"_index": "dn_dst", "_id": "miss_ext", "_version": 8, "result": "not_found", "status": 404}},
                {"delete": {"_index": "dn_dst", "_id": "miss_gte", "_version": 8, "result": "not_found", "status": 404}},
                {"delete": {"_index": "dn_dst", "_id": "existing", "_version": 8, "result": "deleted", "status": 200}}
            ]
        })
        .to_string();
        let routed_worker = Worker::new(None, -1.0, CancellationToken::new());
        let mut routed_batch = BatchResult::default();
        assert!(
            apply_bulk_answer(
                &routed_reply,
                &routed_meta,
                true,
                true,
                &routed_worker,
                &mut routed_batch
            )
            .is_empty()
        );
        assert!(
            routed_batch.failures.is_empty(),
            "{:?}",
            routed_batch.failures
        );
        assert_eq!(routed_worker.counters.deleted.load(Ordering::Relaxed), 3);
        assert_eq!(
            routed_worker
                .counters
                .version_conflicts
                .load(Ordering::Relaxed),
            0
        );

        // 3) A 404 delete without `result: "not_found"` (e.g. missing index) still fails on both paths.
        let missing_idx_meta = vec![ClusterActionMeta {
            op: "delete",
            index: "nope".to_owned(),
            id: Some("1".to_owned()),
            is_delete: true,
            has_if_seq_no: false,
            range: 0..0,
        }];
        let missing_idx_reply = json!({
            "took": 1,
            "errors": true,
            "items": [
                {"delete": {"_index": "nope", "_id": "1", "status": 404, "error": {"type": "index_not_found_exception", "reason": "no such index"}}}
            ]
        })
        .to_string();
        let fail_worker = Worker::new(None, -1.0, CancellationToken::new());
        let mut fail_batch = BatchResult::default();
        let _ = apply_bulk_answer(
            &missing_idx_reply,
            &missing_idx_meta,
            false,
            true,
            &fail_worker,
            &mut fail_batch,
        );
        assert_eq!(fail_batch.failures.len(), 1);
        assert_eq!(fail_batch.failures[0].1, 404);
    }

    #[test]
    fn cluster_pager_clears_scroll_on_drop_without_finish() {
        struct RecordingClearCluster {
            cleared: Mutex<Option<tokio::sync::oneshot::Sender<String>>>,
        }
        impl ClusterByQuery for RecordingClearCluster {
            fn scroll_first(
                &self,
                _expr: &str,
                _targets: &quorix_index::ResolvedTarget,
                _params: BTreeMap<String, String>,
                _body: Vec<u8>,
            ) -> quorix_common::BoxFuture<'_, QuorixResult<ClusterPage>> {
                Box::pin(async {
                    Ok(ClusterPage {
                        scroll_id: Some("sc-drop-1".to_owned()),
                        docs: Vec::new(),
                        total: 0,
                        timed_out: false,
                    })
                })
            }
            fn scroll_next(
                &self,
                _scroll_id: String,
                _keep_alive: String,
            ) -> quorix_common::BoxFuture<'_, QuorixResult<ClusterPage>> {
                unreachable!("scroll_next not expected")
            }
            fn scroll_clear(&self, scroll_id: String) -> quorix_common::BoxFuture<'_, ()> {
                if let Some(tx) = self
                    .cleared
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .take()
                {
                    let _ = tx.send(scroll_id);
                }
                Box::pin(async {})
            }
            fn bulk(
                &self,
                _params: BTreeMap<String, String>,
                _ndjson: Vec<u8>,
            ) -> quorix_common::BoxFuture<'_, QuorixResult<String>> {
                unreachable!("bulk not expected")
            }
            fn refresh(
                &self,
                _indices: Vec<String>,
            ) -> quorix_common::BoxFuture<'_, QuorixResult<()>> {
                Box::pin(async { Ok(()) })
            }
        }
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(1)
            .enable_all()
            .build()
            .expect("rt");
        let (tx, rx) = tokio::sync::oneshot::channel();
        let ops: Arc<dyn ClusterByQuery> = Arc::new(RecordingClearCluster {
            cleared: Mutex::new(Some(tx)),
        });
        let pager = ClusterPager {
            ops,
            handle: rt.handle().clone(),
            expr: "src".to_owned(),
            targets: quorix_index::ResolvedTarget {
                indices: vec!["src".to_owned()],
                ..Default::default()
            },
            params: BTreeMap::new(),
            body: Vec::new(),
            batch_size: 10,
            base_keep_alive_ms: 60_000,
            scroll_id: Some("sc-drop-1".to_owned()),
            cancel: CancellationToken::new(),
        };
        // Dropping without calling `finish()` must still trigger `scroll_clear`.
        drop(pager);
        let cleared_id = rt.block_on(rx).expect("scroll_clear must run on drop");
        assert_eq!(cleared_id, "sc-drop-1");
    }

    fn make_live_task(rps: f64) -> LiveTask {
        let (done, _) = watch::channel(false);
        LiveTask {
            kind: Kind::Update,
            main: Worker::new(None, rps, CancellationToken::new()),
            state: Mutex::new(LiveState {
                requests_per_second: if rps <= 0.0 { -1.0 } else { rps },
                children: Vec::new(),
            }),
            done,
        }
    }

    #[test]
    fn rethrottle_before_slice_registration_applies_to_all_slices() {
        let sec = SecurityContext::unrestricted();
        let make_guards = || {
            (0..2)
                .map(|slice| {
                    (
                        slice,
                        registry().register(TaskSpec::new(Kind::Update.action()), &sec),
                    )
                })
                .collect()
        };

        let unlimited = make_live_task(0.0001);
        unlimited.rethrottle(-1.0);
        let workers = unlimited.register_children(make_guards());
        assert_eq!(workers.len(), 2);
        for (_, _, worker) in workers {
            assert_eq!(worker.throttle.requests_per_second(), -1.0);
        }

        let sped_up = make_live_task(0.0001);
        sped_up.rethrottle(20.0);
        let workers = sped_up.register_children(make_guards());
        assert_eq!(workers.len(), 2);
        for (_, _, worker) in workers {
            assert_eq!(worker.throttle.requests_per_second(), 10.0);
        }
    }

    #[test]
    fn rethrottle_after_slice_registration_updates_only_running_slices() {
        let sec = SecurityContext::unrestricted();
        let live = make_live_task(0.0001);
        let guards = (0..2)
            .map(|slice| {
                (
                    slice,
                    registry().register(TaskSpec::new(Kind::Update.action()), &sec),
                )
            })
            .collect();
        let workers = live.register_children(guards);
        workers[0].2.done.store(true, Ordering::Release);

        live.rethrottle(20.0);
        assert_eq!(workers[0].2.throttle.requests_per_second(), 0.00005);
        assert_eq!(workers[1].2.throttle.requests_per_second(), 20.0);
    }

    #[test]
    fn clustered_reindex_forwards_require_alias() {
        let mk = |require_alias| TypedBulkAction {
            op: crate::sax::BulkOp::Index,
            index: "dst_alias".to_owned(),
            id: Some("1".to_owned()),
            source: crate::Bytes::from_static(br#"{"a":1}"#),
            if_seq_no: None,
            if_primary_term: None,
            routing: None,
            pipeline: None,
            version: None,
            version_type: None,
            require_alias,
        };
        let with_guard = mk(true);
        assert_eq!(with_guard.to_owned_bulk_item().require_alias, Some(true));
        let mut batch = ClusterBatch::default();
        with_guard.push_to_cluster_batch(&mut batch);
        let ndjson = String::from_utf8(batch.ndjson).expect("utf8");
        let first_line: Value =
            serde_json::from_str(ndjson.lines().next().expect("header")).expect("json");
        assert_eq!(first_line["index"]["require_alias"], json!(true));

        let without_guard = mk(false);
        assert_eq!(without_guard.to_owned_bulk_item().require_alias, None);
        let mut batch2 = ClusterBatch::default();
        without_guard.push_to_cluster_batch(&mut batch2);
        let ndjson2 = String::from_utf8(batch2.ndjson).expect("utf8");
        let first_line2: Value =
            serde_json::from_str(ndjson2.lines().next().expect("header")).expect("json");
        assert!(first_line2["index"].get("require_alias").is_none());
    }
}
