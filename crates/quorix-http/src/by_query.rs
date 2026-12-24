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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Kind {
    Reindex,
    Update,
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
    REGISTRY.get_or_init(|| Arc::new(registry_of(local_node().as_deref())))
}

fn registry_of(node: Option<&quorix_common::ClusterNode>) -> TaskRegistry {
    match node {
        Some(node) => TaskRegistry::new(node.id.as_str(), node.name.as_str(), node.roles.clone()),
        None => TaskRegistry::new(
            "quorix-node-1",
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
}

/// Progress of one slice, or of the whole request when it is not sliced.
struct Worker {
    slice_id: AtomicU64,
    counters: Counters,
    throttle: ThrottleHandle,
    cancel: CancellationToken,
    done: AtomicBool,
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
    map.insert("retries".to_owned(), json!({ "bulk": 0, "search": 0 }));
    map.insert("throttled_millis".to_owned(), json!(snap.throttled_millis));
    map.insert(
        "requests_per_second".to_owned(),
        float_value(if snap.requests_per_second <= 0.0 {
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
        json!(snap.throttled_until_millis),
    );
    if let Some(slices) = slices {
        map.insert("slices".to_owned(), Value::Array(slices));
    }
    map
}

/// A by-query request that runs on this node.
pub(crate) struct LiveTask {
    kind: Kind,
    main: Worker,
    children: Mutex<Vec<(String, Arc<Worker>)>>,
    done: watch::Sender<bool>,
}

impl LiveTask {
    fn child_workers(&self) -> Vec<(String, Arc<Worker>)> {
        self.children
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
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
    pub(crate) fn rethrottle(&self, requests_per_second: f64) {
        let children = self.child_workers();
        if children.is_empty() {
            self.main.throttle.rethrottle(requests_per_second);
            return;
        }
        let running: Vec<_> = children
            .iter()
            .filter(|(_, w)| !w.done.load(Ordering::Acquire))
            .collect();
        if running.is_empty() {
            return;
        }
        let share = if requests_per_second <= 0.0 {
            requests_per_second
        } else {
            requests_per_second / running.len() as f64
        };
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
            "[reindex] failed to parse field [max_docs]: cannot be negative, found [{value}]"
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
    let Some(record) = engine.get_stored_script(id) else {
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
            reason: format!("[dest] unknown field [{key}]"),
            line: None,
            col: None,
            caused_by: None,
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
    if params.contains_key("scroll_size") {
        return Err(illegal(
            "request [/_reindex] contains unrecognized parameter: [scroll_size]",
        ));
    }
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

pub(crate) struct SourceDoc {
    pub(crate) index: String,
    pub(crate) id: String,
    pub(crate) source: Option<Vec<u8>>,
    pub(crate) routing: Option<String>,
    pub(crate) version: Option<u64>,
    pub(crate) seq_no: Option<i64>,
    pub(crate) primary_term: Option<u64>,
}

struct Page {
    docs: Vec<SourceDoc>,
    last_sort: Option<Vec<SortValue>>,
    total: u64,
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
        let target = engine
            .resolve_search_targets(Some(&dest.index), true, true)
            .ok()
            .filter(|t| t.indices.len() == 1)
            .map_or_else(|| dest.index.clone(), |t| t.indices[0].clone());
        if resolved.indices.contains(&target) {
            return Err(validation(&[format!(
                "reindex cannot write into an index its reading from [{target}]"
            )]));
        }
        let state = engine.metadata_store().current_state();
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
            let rules = engine.index_security(sec, index);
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

    let rewritten = crate::search_dsl::rewrite_stored_scripts_in_body(&plan.search_body, &|id| {
        engine
            .get_stored_script(id)
            .map(|record| (record.lang, record.source))
    })?;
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
    crate::core_handler::apply_index_limits(engine, &scope.indices, &parsed, true, &mut request)
        .and_then(|()| {
            crate::core_handler::validate_search_fields(engine, &scope.indices, &parsed, &request)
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
    let mut request = request.clone();
    request.search_after = search_after;
    let result = engine
        .search_scope(&view.scope, &request, &view.sec, true)
        .map_err(|err| {
            if !crate::engine::is_shard_error(&err) {
                return err;
            }
            failed_shards(engine, view, &err)
        })?;
    let total = result.response.total_hits.value;
    let last_sort = result.response.hits.last().map(|h| h.sort.clone());
    let mut docs = Vec::with_capacity(result.response.hits.len());
    for hit in &result.response.hits {
        let entry = engine.hit_version(&view.scope, hit, &view.sec);
        docs.push(SourceDoc {
            index: hit.index.clone(),
            id: hit.id.clone(),
            source: if crate::doc_reads::source_hidden(engine, &hit.index) {
                None
            } else {
                hit.source.as_ref().map(|b| b.to_vec())
            },
            routing: view
                .scope
                .snapshot
                .segments
                .get(hit.segment_index)
                .and_then(|seg| crate::join_field::routing_of(seg.as_ref(), hit.doc_id, &view.sec)),
            version: entry.as_ref().map(|e| e.version),
            seq_no: entry.as_ref().map(|e| e.seq_no.as_i64()),
            primary_term: entry.as_ref().map(|e| e.primary_term.as_u64()),
        });
    }
    Ok(Page {
        docs,
        last_sort,
        total,
    })
}

/// The failure of a search over the view: the shards of the indices that hold documents fail,
/// the empty ones do not, so a single document makes a partial failure on a sharded index.
fn failed_shards(engine: &SingleNodeEngine, view: &View, err: &QuorixError) -> QuorixError {
    let mut total = 0usize;
    let mut failures = Vec::new();
    for index in &view.scope.indices {
        let shards = engine
            .get_index_metadata(index)
            .map_or(1, |meta| meta.settings.number_of_shards.max(1)) as usize;
        total += shards;
        let docs = engine
            .count_with_security(
                std::slice::from_ref(index),
                &quorix_search::CountRequest::new(Query::match_all()),
                &view.sec,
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

struct Writer<'a> {
    engine: &'a SingleNodeEngine,
    sec: &'a SecurityContext,
    plan: &'a Plan,
    worker: &'a Worker,
    mutator: Option<CompiledSourceMutator>,
}

impl Writer<'_> {
    fn record(
        &self,
        result: QuorixResult<crate::engine::WriteOutcome>,
        index: &str,
        id: Option<&str>,
        batch: &mut BatchResult,
        is_delete: bool,
    ) {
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
            }
            Err(err) => {
                let item = failure(index, id, &err);
                if item.1 == 409 {
                    c.version_conflicts.fetch_add(1, Ordering::Relaxed);
                    if !self.plan.abort_on_conflict {
                        return;
                    }
                }
                batch.failures.push(item);
            }
        }
    }

    fn check_destination(&self, index: &str) -> QuorixResult<()> {
        crate::access::check_write_index(self.engine, self.sec, index)
    }

    fn write_doc(&mut self, doc: &SourceDoc, batch: &mut BatchResult) -> QuorixResult<()> {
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
            Kind::Delete => self.delete_doc(doc, batch),
            Kind::Update => self.update_doc(doc, source, batch),
            Kind::Reindex => self.reindex_doc(doc, source, batch),
        }
    }

    fn delete_doc(&self, doc: &SourceDoc, batch: &mut BatchResult) -> QuorixResult<()> {
        batch.requests += 1;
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
        self.record(result, &doc.index, Some(&doc.id), batch, true);
        Ok(())
    }

    fn update_doc(
        &mut self,
        doc: &SourceDoc,
        mut source: Vec<u8>,
        batch: &mut BatchResult,
    ) -> QuorixResult<()> {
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
                CtxOp::Index => source = mutation.source,
            }
        }
        batch.requests += 1;
        if delete {
            let opts = WriteOptions {
                routing: doc.routing.clone(),
                refresh: RefreshPolicy::None,
                wait_for_active_shards: self.plan.wait_for_active_shards.clone(),
                timeout: self.plan.write_timeout,
                user: Some(self.sec.clone()),
                ..Default::default()
            };
            let result =
                self.engine
                    .delete_doc_in_batch(&doc.index, &doc.id, &opts, &mut batch.writes);
            self.record(result, &doc.index, Some(&doc.id), batch, true);
            return Ok(());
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
        self.record(result, &doc.index, Some(&doc.id), batch, false);
        Ok(())
    }

    fn reindex_doc(
        &mut self,
        doc: &SourceDoc,
        mut source: Vec<u8>,
        batch: &mut BatchResult,
    ) -> QuorixResult<()> {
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
                    return Ok(());
                }
                CtxOp::Delete => delete = true,
                CtxOp::Index => source = mutation.source,
            }
        }
        batch.requests += 1;
        if index != dest.index
            && let Err(err) = self.check_destination(&index)
        {
            let item = failure(&index, id.as_deref(), &err);
            batch.failures.push(item);
            return Ok(());
        }
        if delete {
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
            self.record(result, &index, id.as_deref(), batch, true);
            return Ok(());
        }
        let mut opts = WriteOptions {
            create_only: dest.create,
            routing,
            pipeline: dest.pipeline.clone(),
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
        self.record(result, &index, id.as_deref(), batch, false);
        Ok(())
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
    /// The next page; `first` is set for the first call.
    fn next_page(&mut self, first: bool) -> QuorixResult<Page>;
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
    fn next_page(&mut self, first: bool) -> QuorixResult<Page> {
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

/// Pages of a remote cluster, read through a scroll.
struct RemotePager {
    reader: crate::reindex_remote::RemoteReader,
    handle: Handle,
}

impl Pager for RemotePager {
    fn next_page(&mut self, first: bool) -> QuorixResult<Page> {
        let page = if first {
            self.reader.first_page(&self.handle)?
        } else {
            self.reader.next_page(&self.handle)?
        };
        Ok(Page {
            docs: page.docs,
            last_sort: None,
            total: page.total,
        })
    }

    fn finish(&mut self) {
        self.reader.finish(&self.handle);
    }
}

fn run_worker(
    handle: &Handle,
    engine: &SingleNodeEngine,
    sec: &SecurityContext,
    plan: &Plan,
    pager: &mut dyn Pager,
    worker: &Worker,
    max_docs: Option<u64>,
) -> QuorixResult<WorkerOutcome> {
    let result = drain_pages(handle, engine, sec, plan, pager, worker, max_docs);
    pager.finish();
    result
}

fn drain_pages(
    handle: &Handle,
    engine: &SingleNodeEngine,
    sec: &SecurityContext,
    plan: &Plan,
    pager: &mut dyn Pager,
    worker: &Worker,
    max_docs: Option<u64>,
) -> QuorixResult<WorkerOutcome> {
    let mutator = match &plan.script {
        Some(spec) => Some(CompiledSourceMutator::compile_update(spec)?),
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
    let mut last_requests = 0usize;
    let mut first = true;
    loop {
        if worker.cancel.is_cancelled() {
            break;
        }
        if handle
            .block_on(
                worker
                    .throttle
                    .acquire_batch(last_requests as u64, &worker.cancel),
            )
            .is_err()
        {
            break;
        }
        let page = pager.next_page(first)?;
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
        let take = match max_docs {
            Some(limit) => {
                let remaining = limit.saturating_sub(worker.successfully_processed());
                usize::try_from(remaining)
                    .unwrap_or(usize::MAX)
                    .min(page.docs.len())
            }
            None => page.docs.len(),
        };
        let mut batch = BatchResult::default();
        let mut written = Ok(());
        for doc in &page.docs[..take] {
            if worker.cancel.is_cancelled() {
                break;
            }
            written = writer.write_doc(doc, &mut batch);
            if written.is_err() {
                break;
            }
        }
        // One write of the log per page, as for `_bulk`. Also after an error: the documents
        // before it are written.
        let acks = engine.flush_wal_batch(std::mem::take(&mut batch.writes))?;
        written?;
        for ack in acks.into_values() {
            ack?;
        }
        outcome.dest_indices.append(&mut batch.dest_indices);
        last_requests = batch.requests;
        if !batch.failures.is_empty() {
            outcome.failures = batch.failures;
            break;
        }
        if let Some(limit) = max_docs
            && worker.successfully_processed() >= limit
        {
            break;
        }
        if exhausted {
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
    fn register(engine: &Arc<SingleNodeEngine>, sec: &SecurityContext, plan: Plan) -> Self {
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
            children: Mutex::new(Vec::new()),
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
            let per_slice_rps = if plan.requests_per_second <= 0.0 {
                -1.0
            } else {
                plan.requests_per_second / view.slices as f64
            };
            let per_slice_docs = plan.max_docs.map(|m| m / view.slices as u64);
            let mut joins = Vec::with_capacity(view.slices);
            for slice in 0..view.slices {
                let spec = TaskSpec::new(plan.kind.action())
                    .with_type(TASK_TYPE_TRANSPORT)
                    .with_description(plan.description.clone())
                    .with_target_indices(plan.target_indices.clone())
                    .with_parent_task_id(Some(self.guard.task_id().to_owned()))
                    .with_status(TaskStatus::default());
                let guard = registry().register(spec, &sec);
                let worker = Arc::new(Worker::new(
                    Some(slice),
                    per_slice_rps,
                    guard.token().clone(),
                ));
                self.live
                    .children
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .push((guard.task_id().to_owned(), Arc::clone(&worker)));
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
                )
            })
            .await
            .map_err(|e| internal(format!("engine task failed: {e}")))??;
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
        body.insert("timed_out".to_owned(), json!(false));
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
                let _ = crate::tasks_index::store(&engine, &kept, &finished);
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
        let _ = self.live.done.send(true);
        drop(self.guard);
        result
    }
}

/// Handles `_reindex`, `_update_by_query` and `_delete_by_query`.
pub(crate) async fn handle(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
    kind: Kind,
) -> QuorixResult<(StatusCode, Value)> {
    let plan = match kind {
        Kind::Reindex => parse_reindex(engine, ctx)?,
        Kind::Update | Kind::Delete => parse_by_query(engine, kind, ctx)?,
    };
    let wait = plan.wait_for_completion;
    let run = Run::register(engine, &ctx.security_context, plan);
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
    use super::registry_of;
    use quorix_common::{ClusterNode, NodeId};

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
        };
        let registry = registry_of(Some(&node));
        assert_eq!(registry.node_id(), "n-1f3a");
        assert_eq!(registry.node_name(), "search-1");
    }
}
