//! Asynchronous search (`/_plugins/_asynchronous_search`): a search that runs in the background
//! and whose result can be read, extended and deleted later.
//!
//! Results are kept in memory with a fixed ceiling on their total size; a result that does not
//! fit is dropped the way a response that fails to persist is.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use hyper::StatusCode;
use quorix_common::{OsRng, QuorixError, QuorixResult, QuorixRng, SecurityContext};
use serde_json::{Value, json};
use tokio::sync::watch;

use crate::engine::{ClusterSettings, SingleNodeEngine};
use crate::server::{FullBytesBody, HttpRequestContext, json_response};
use crate::xcontent::base64::encode_base64;

type Resp = hyper::Response<FullBytesBody>;

const SETTING_PREFIXES: [&str; 2] = [
    "plugins.asynchronous_search.",
    "opendistro.asynchronous_search.",
];
const MIN_KEEP_ALIVE_MS: i64 = 60_000;
/// Ceiling on the bytes of all stored results together.
const STORED_BYTES_LIMIT: usize = 128 * 1024 * 1024;

/// A time value as `TimeValue` of OpenSearch keeps it: a count of a unit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct TimeValue {
    duration: i64,
    unit_nanos: i128,
}

impl TimeValue {
    pub(crate) fn millis(self) -> i64 {
        let millis = i128::from(self.duration) * self.unit_nanos / 1_000_000;
        i64::try_from(millis).unwrap_or(if millis < 0 { i64::MIN } else { i64::MAX })
    }

    pub(crate) fn from_millis(millis: i64) -> Self {
        Self {
            duration: millis,
            unit_nanos: 1_000_000,
        }
    }

    /// `TimeValue#toString`: the largest unit that fits, one fraction digit.
    pub(crate) fn display(self) -> String {
        if self.duration < 0 {
            return self.duration.to_string();
        }
        let nanos = i128::from(self.duration) * self.unit_nanos;
        if nanos == 0 {
            return "0s".to_owned();
        }
        let (divisor, suffix) = if nanos >= 86_400_000_000_000 {
            (86_400_000_000_000, "d")
        } else if nanos >= 3_600_000_000_000 {
            (3_600_000_000_000, "h")
        } else if nanos >= 60_000_000_000 {
            (60_000_000_000, "m")
        } else if nanos >= 1_000_000_000 {
            (1_000_000_000, "s")
        } else if nanos >= 1_000_000 {
            (1_000_000, "ms")
        } else if nanos >= 1_000 {
            (1_000, "micros")
        } else {
            (1, "nanos")
        };
        let whole = nanos / divisor;
        let tenth = nanos % divisor * 10 / divisor;
        if tenth == 0 {
            format!("{whole}{suffix}")
        } else {
            format!("{whole}.{tenth}{suffix}")
        }
    }
}

fn illegal(reason: String) -> QuorixError {
    QuorixError::IllegalArgument { reason }
}

/// `TimeValue.parseTimeValue(value, setting)`.
pub(crate) fn parse_time_value(raw: &str, setting: &str) -> QuorixResult<TimeValue> {
    let normalized = raw.to_lowercase();
    let normalized = normalized.trim();
    let units: [(&str, i128, bool); 7] = [
        ("nanos", 1, false),
        ("micros", 1_000, false),
        ("ms", 1_000_000, false),
        ("s", 1_000_000_000, false),
        ("m", 60_000_000_000, true),
        ("h", 3_600_000_000_000, false),
        ("d", 86_400_000_000_000, false),
    ];
    for (suffix, unit_nanos, case_sensitive) in units {
        let matches = if case_sensitive {
            raw.ends_with(suffix)
        } else {
            normalized.ends_with(suffix)
        };
        if !matches {
            continue;
        }
        let number = normalized[..normalized.len() - suffix.len()].trim();
        return match number.parse::<i64>() {
            Ok(value) if value < -1 => Err(illegal(format!(
                "failed to parse setting [{setting}] with value [{raw}] as a time value: negative durations are not supported"
            ))),
            Ok(duration) => Ok(TimeValue {
                duration,
                unit_nanos,
            }),
            Err(_) if number.parse::<f64>().is_ok() => Err(illegal(format!(
                "failed to parse [{raw}], fractional time values are not supported"
            ))),
            Err(_) => Err(illegal(format!("failed to parse [{raw}]"))),
        };
    }
    if normalized
        .strip_prefix('-')
        .is_some_and(|rest| rest.trim_start_matches('0') == "1")
    {
        return Ok(TimeValue::from_millis(-1));
    }
    if !normalized.is_empty() && normalized.bytes().all(|b| b == b'0') {
        return Ok(TimeValue::from_millis(0));
    }
    Err(illegal(format!(
        "failed to parse setting [{setting}] with value [{raw}] as a time value: unit is missing or unrecognized"
    )))
}

/// `keep_on_completion` is read as a boxed `Boolean`, so an empty or blank value means the
/// default (`false`) and not `true` as for plain flags.
fn parse_bool(name: &str, raw: Option<&str>) -> QuorixResult<bool> {
    match raw {
        None | Some("false") => Ok(false),
        Some("true") => Ok(true),
        Some(blank) if blank.trim().is_empty() => Ok(false),
        Some(other) => Err(illegal(format!(
            "Failed to parse value [{other}] as only [true] or [false] are allowed for parameter [{name}]"
        ))),
    }
}

fn optional_time(params: &BTreeMap<String, String>, name: &str) -> QuorixResult<Option<TimeValue>> {
    params
        .get(name)
        .map(|raw| parse_time_value(raw, name))
        .transpose()
}

/// The limits of the plugin settings (`plugins.asynchronous_search.*`, with the deprecated
/// `opendistro.` names as fallback).
#[derive(Debug, Clone, Copy)]
pub(crate) struct Limits {
    max_keep_alive: TimeValue,
    max_wait: TimeValue,
    max_running_ms: i64,
    persist_failures: bool,
    concurrent: usize,
}

impl Limits {
    pub(crate) fn read(engine: &SingleNodeEngine) -> Self {
        let settings = engine.cluster_settings();
        let time = |name: &str, default_ms: i64| {
            setting(&settings, name)
                .and_then(|raw| parse_time_value(&raw, name).ok())
                .filter(|value| value.millis() > 0)
                .unwrap_or_else(|| TimeValue::from_millis(default_ms))
        };
        Self {
            max_keep_alive: time("max_keep_alive", 5 * 86_400_000),
            max_wait: time("max_wait_for_completion_timeout", 60_000),
            max_running_ms: time("max_search_running_time", 12 * 3_600_000).millis(),
            persist_failures: setting(&settings, "persist_search_failures")
                .is_some_and(|raw| raw == "true"),
            concurrent: setting(&settings, "node_concurrent_running_searches")
                .and_then(|raw| raw.parse::<usize>().ok())
                .unwrap_or(20),
        }
    }

    fn check_keep_alive(&self, keep_alive: TimeValue) -> QuorixResult<()> {
        if keep_alive.millis() > self.max_keep_alive.millis() {
            return Err(illegal(format!(
                "Keep alive for asynchronous search ({}) is too large. It must be less than ({}).This limit can be set by changing the [plugins.asynchronous_search.max_keep_alive] cluster level setting.",
                keep_alive.millis(),
                TimeValue::from_millis(self.max_keep_alive.millis()).display()
            )));
        }
        Ok(())
    }

    fn check_wait(&self, wait: TimeValue) -> QuorixResult<()> {
        if wait.millis() > self.max_wait.millis() {
            return Err(illegal(format!(
                "Wait for completion timeout for asynchronous search ({}) is too large. It must be less than ({}).This limit can be set by changing the [plugins.asynchronous_search.max_wait_for_completion_timeout] cluster level setting.",
                wait.millis(),
                TimeValue::from_millis(self.max_wait.millis()).display()
            )));
        }
        Ok(())
    }
}

fn setting(settings: &ClusterSettings, name: &str) -> Option<String> {
    SETTING_PREFIXES.iter().find_map(|prefix| {
        let key = format!("{prefix}{name}");
        settings
            .transient
            .get(&key)
            .or_else(|| settings.persistent.get(&key))
            .map(|raw| raw.trim().trim_matches('"').to_owned())
    })
}

fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| i64::try_from(d.as_millis()).unwrap_or(i64::MAX))
}

/// Identity and effective access captured when an async search is submitted.
#[derive(Debug, Clone)]
struct OwnerInfo {
    username: String,
    tenant: quorix_common::Tenant,
    backend_roles: Vec<String>,
    /// Concrete index names (or missing/remote target names) covered at submit time.
    targets: Vec<String>,
    /// Effective index rules for each target in `targets` at submit time.
    rules: Vec<quorix_common::IndexRules>,
    /// Whether the submitter's policy had any DLS/FLS/masking rules (used when `targets` is empty).
    has_any_rules: bool,
}

type Owner = Option<OwnerInfo>;

fn owner_of(engine: &SingleNodeEngine, sec: &SecurityContext, expr: Option<&str>) -> Owner {
    if sec.access.is_none() && sec.principal.username.is_empty() {
        return None;
    }
    let resolved = engine.access_targets(expr).unwrap_or_default();
    let mut targets = Vec::with_capacity(resolved.len());
    let mut rules = Vec::with_capacity(resolved.len());
    for names in resolved {
        let Some(concrete) = names.first().cloned() else {
            continue;
        };
        let refs: Vec<&str> = names.iter().map(String::as_str).collect();
        rules.push(crate::field_rules::effective_rules(sec, &refs));
        targets.push(concrete);
    }
    let has_any_rules = sec.access.is_some() && !crate::field_rules::is_unrestricted(sec);
    Some(OwnerInfo {
        username: sec.principal.username.clone(),
        tenant: sec.tenant.clone(),
        backend_roles: sec.principal.backend_roles.clone(),
        targets,
        rules,
        has_any_rules,
    })
}

/// Allows access when the caller is the original `(username, tenant)` or holds every backend role
/// of the starter, AND still has `SEARCH` permission and identical effective rules on every
/// target index (re-resolved against current cluster state).
fn is_user_valid(
    current_sec: &SecurityContext,
    original: &Owner,
    mut resolve_names: impl FnMut(&str) -> Vec<String>,
) -> bool {
    let Some(orig) = original else {
        return true;
    };
    if current_sec.access.is_none() && current_sec.principal.username.is_empty() {
        return true;
    }
    let same_user =
        current_sec.principal.username == orig.username && current_sec.tenant == orig.tenant;
    if !same_user
        && !orig
            .backend_roles
            .iter()
            .all(|role| current_sec.principal.backend_roles.contains(role))
    {
        return false;
    }
    if orig.targets.is_empty() {
        let cur_has_any_rules =
            current_sec.access.is_some() && !crate::field_rules::is_unrestricted(current_sec);
        return orig.has_any_rules == cur_has_any_rules
            && current_sec.allows_index(crate::access::SEARCH, &["*"]);
    }
    orig.targets
        .iter()
        .zip(&orig.rules)
        .all(|(concrete, orig_rules)| {
            let names = resolve_names(concrete);
            let refs: Vec<&str> = names.iter().map(String::as_str).collect();
            current_sec.allows_index(crate::access::SEARCH, &refs)
                && crate::field_rules::effective_rules(current_sec, &refs) == *orig_rules
        })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum State {
    Running,
    Failed,
    Persisting,
    StoreResident,
    Closed,
}

impl State {
    fn name(self) -> &'static str {
        match self {
            Self::Running => "RUNNING",
            Self::Failed => "FAILED",
            Self::Persisting => "PERSISTING",
            Self::StoreResident => "STORE_RESIDENT",
            Self::Closed => "CLOSED",
        }
    }
}

/// What a finished search left: the response body and the error as JSON.
#[derive(Debug, Default)]
struct Outcome {
    response: Option<Vec<u8>>,
    error: Option<Vec<u8>>,
}

impl Outcome {
    fn size(&self) -> usize {
        self.response.as_ref().map_or(0, Vec::len) + self.error.as_ref().map_or(0, Vec::len)
    }

    fn from_result(result: QuorixResult<Vec<u8>>) -> Self {
        match result {
            Ok(body) => Self {
                response: Some(body),
                error: None,
            },
            Err(err) => Self {
                response: None,
                error: Some(error_json(&err)),
            },
        }
    }
}

/// The error of `OpenSearchException#generateThrowableXContent`: the failure without `root_cause`.
fn error_json(err: &QuorixError) -> Vec<u8> {
    let mut envelope = crate::core_handler::search_failure_envelope(err)
        .unwrap_or_else(|| crate::server::err_to_http_envelope(err));
    crate::server::strip_envelope_markers(&mut envelope);
    let mut body = serde_json::to_value(envelope.error).unwrap_or(Value::Null);
    if let Some(members) = body.as_object_mut() {
        members.remove("root_cause");
    }
    serde_json::to_vec(&body).unwrap_or_default()
}

/// The final answer of a search for those who waited for it.
#[derive(Debug)]
struct Final {
    id: Option<String>,
    state: State,
    start_ms: i64,
    expiration_ms: i64,
    outcome: Arc<Outcome>,
}

impl Final {
    fn view(&self) -> View {
        View {
            id: self.id.clone(),
            state: self.state,
            start_ms: self.start_ms,
            expiration_ms: self.expiration_ms,
            outcome: Some(Arc::clone(&self.outcome)),
        }
    }
}

type Done = watch::Receiver<Option<Arc<Final>>>;

/// A response of the API before it is written.
#[derive(Debug)]
pub(crate) struct View {
    id: Option<String>,
    state: State,
    start_ms: i64,
    expiration_ms: i64,
    outcome: Option<Arc<Outcome>>,
}

impl View {
    fn render(&self) -> Resp {
        let mut out = Vec::with_capacity(256 + self.outcome.as_ref().map_or(0, |o| o.size()));
        out.push(b'{');
        if let Some(id) = &self.id {
            out.extend_from_slice(b"\"id\":");
            out.extend_from_slice(json_string(id).as_bytes());
            out.push(b',');
        }
        out.extend_from_slice(
            format!(
                "\"state\":\"{}\",\"start_time_in_millis\":{},\"expiration_time_in_millis\":{}",
                self.state.name(),
                self.start_ms,
                self.expiration_ms
            )
            .as_bytes(),
        );
        if let Some(outcome) = &self.outcome {
            if let Some(response) = &outcome.response {
                out.extend_from_slice(b",\"response\":");
                out.extend_from_slice(response);
            }
            if let Some(error) = &outcome.error {
                out.extend_from_slice(b",\"error\":");
                out.extend_from_slice(error);
            }
        }
        out.push(b'}');
        json_response(StatusCode::OK, out)
    }
}

fn json_string(text: &str) -> String {
    serde_json::to_string(text).unwrap_or_else(|_| "\"\"".to_owned())
}

#[derive(Debug)]
enum Phase {
    Running,
    Stored(Arc<Outcome>),
}

#[derive(Debug)]
struct Entry {
    owner: Owner,
    start_ms: i64,
    expiration_ms: i64,
    keep_on_completion: bool,
    phase: Phase,
    done: watch::Sender<Option<Arc<Final>>>,
}

#[derive(Debug, Default, Clone, Copy)]
struct Counters {
    submitted: u64,
    initialized: u64,
    running: u64,
    persisted: u64,
    failed: u64,
    completed: u64,
    rejected: u64,
    persist_failed: u64,
    cancelled: u64,
}

#[derive(Debug, Default)]
struct Inner {
    seq: u64,
    entries: BTreeMap<String, Entry>,
    stored_bytes: usize,
    executing: usize,
    counters: Counters,
}

/// The new search a caller starts.
pub(crate) struct NewSearch {
    owner: Owner,
    keep_alive: TimeValue,
    keep_on_completion: bool,
}

/// All asynchronous searches of a node.
#[derive(Debug, Default)]
pub(crate) struct AsyncSearchStore {
    inner: Mutex<Inner>,
}

/// Marker error; [`answer_missing`] turns it into the `404` of the plugin.
fn not_found(id: &str) -> QuorixError {
    QuorixError::ResourceNotFound {
        resource_type: "asynchronous_search".to_owned(),
        resource_id: id.to_owned(),
        reason: format!("Either the resource [{id}] does not exist or you do not have access"),
    }
}

fn write_vint(out: &mut Vec<u8>, mut value: usize) {
    while value >= 0x80 {
        out.push((value & 0x7F) as u8 | 0x80);
        value >>= 7;
    }
    out.push(value as u8);
}

fn write_string(out: &mut Vec<u8>, text: &str) {
    write_vint(out, text.len());
    out.extend_from_slice(text.as_bytes());
}

/// Id of the search in the layout of the plugin: node, task, context id and counter as strings,
/// URL-safe base64.
fn build_id(task: u64, context: &str) -> String {
    let mut raw = Vec::new();
    write_string(&mut raw, crate::by_query::node_id());
    write_string(&mut raw, &task.to_string());
    write_string(&mut raw, context);
    write_string(&mut raw, &task.to_string());
    encode_base64(&raw).replace('+', "-").replace('/', "_")
}

fn context_id() -> String {
    let mut bytes = [0u8; 16];
    OsRng::new().fill_bytes(&mut bytes);
    encode_base64(&bytes)
        .trim_end_matches('=')
        .replace('+', "-")
        .replace('/', "_")
}

impl AsyncSearchStore {
    fn lock(&self) -> MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// Registers a running search; fails when too many run.
    fn register(&self, new: NewSearch, limits: &Limits, now: i64) -> QuorixResult<(View, Done)> {
        let mut inner = self.lock();
        inner.sweep(now, limits);
        inner.counters.submitted += 1;
        if inner.executing >= limits.concurrent {
            inner.counters.rejected += 1;
            return Err(QuorixError::RejectedExecution {
                reason: format!(
                    "Trying to create too many concurrent searches. Must be less than or equal to: [{}]. This limit can be set by changing the [plugins.asynchronous_search.node_concurrent_running_searches] settings.",
                    limits.concurrent
                ),
            });
        }
        inner.seq += 1;
        let id = build_id(inner.seq, &context_id());
        let (done, receiver) = watch::channel(None);
        let expiration_ms = now.saturating_add(new.keep_alive.millis());
        inner.entries.insert(
            id.clone(),
            Entry {
                owner: new.owner,
                start_ms: now,
                expiration_ms,
                keep_on_completion: new.keep_on_completion,
                phase: Phase::Running,
                done,
            },
        );
        inner.executing += 1;
        inner.counters.initialized += 1;
        inner.counters.running += 1;
        let view = View {
            id: Some(id),
            state: State::Running,
            start_ms: now,
            expiration_ms,
            outcome: None,
        };
        Ok((view, receiver))
    }

    /// Records the result of a search that stopped running.
    fn complete(&self, id: &str, result: QuorixResult<Vec<u8>>, limits: &Limits, now: i64) {
        let mut inner = self.lock();
        inner.executing = inner.executing.saturating_sub(1);
        inner.sweep(now, limits);
        if !inner
            .entries
            .get(id)
            .is_some_and(|entry| matches!(entry.phase, Phase::Running))
        {
            return;
        }
        let Some(mut entry) = inner.entries.remove(id) else {
            return;
        };
        let failed = result.is_err();
        let outcome = Arc::new(Outcome::from_result(result));
        inner.counters.running = inner.counters.running.saturating_sub(1);
        if failed {
            inner.counters.failed += 1;
        } else {
            inner.counters.completed += 1;
        }
        let wants_store = entry.keep_on_completion
            && entry.expiration_ms >= now
            && (!failed || limits.persist_failures);
        let state = if wants_store {
            State::Persisting
        } else {
            State::Closed
        };
        entry.done.send_replace(Some(Arc::new(Final {
            id: Some(id.to_owned()),
            state,
            start_ms: entry.start_ms,
            expiration_ms: entry.expiration_ms,
            outcome: Arc::clone(&outcome),
        })));
        if !wants_store {
            return;
        }
        let size = outcome.size();
        if inner.stored_bytes + size <= STORED_BYTES_LIMIT {
            inner.stored_bytes += size;
            inner.counters.persisted += 1;
            entry.phase = Phase::Stored(outcome);
            inner.entries.insert(id.to_owned(), entry);
        } else {
            inner.counters.persist_failed += 1;
        }
    }

    /// Looks a search up for its owner and, with `keep_alive`, extends its life.
    fn lookup(
        &self,
        id: &str,
        caller: &SecurityContext,
        keep_alive: Option<TimeValue>,
        limits: &Limits,
        now: i64,
        resolve_names: impl FnMut(&str) -> Vec<String>,
    ) -> QuorixResult<(View, Option<Done>)> {
        let mut inner = self.lock();
        if let Some(keep_alive) = keep_alive {
            limits.check_keep_alive(keep_alive)?;
        }
        inner.sweep(now, limits);
        let entry = inner.entries.get_mut(id).ok_or_else(|| not_found(id))?;
        if !is_user_valid(caller, &entry.owner, resolve_names) {
            return Err(not_found(id));
        }
        if let Some(keep_alive) = keep_alive {
            entry.expiration_ms = now.saturating_add(keep_alive.millis());
        }
        let view = match &entry.phase {
            Phase::Running => (
                View {
                    id: Some(id.to_owned()),
                    state: State::Running,
                    start_ms: entry.start_ms,
                    expiration_ms: entry.expiration_ms,
                    outcome: None,
                },
                Some(entry.done.subscribe()),
            ),
            Phase::Stored(outcome) => (
                View {
                    id: Some(id.to_owned()),
                    state: State::StoreResident,
                    start_ms: entry.start_ms,
                    expiration_ms: entry.expiration_ms,
                    outcome: Some(Arc::clone(outcome)),
                },
                None,
            ),
        };
        Ok(view)
    }

    /// Deletes a search; a running one stops counting and its result is dropped.
    fn delete(
        &self,
        id: &str,
        caller: &SecurityContext,
        limits: &Limits,
        now: i64,
        resolve_names: impl FnMut(&str) -> Vec<String>,
    ) -> QuorixResult<()> {
        let mut inner = self.lock();
        inner.sweep(now, limits);
        let entry = inner.entries.get(id).ok_or_else(|| not_found(id))?;
        if !is_user_valid(caller, &entry.owner, resolve_names) {
            return Err(not_found(id));
        }
        inner.remove(id, true);
        Ok(())
    }

    fn counters(&self) -> Counters {
        self.lock().counters
    }
}

impl Inner {
    /// Removes what has expired or has run for too long.
    fn sweep(&mut self, now: i64, limits: &Limits) {
        let gone: Vec<String> = self
            .entries
            .iter()
            .filter(|(_, entry)| {
                entry.expiration_ms < now
                    || (matches!(entry.phase, Phase::Running)
                        && entry.start_ms.saturating_add(limits.max_running_ms) < now)
            })
            .map(|(id, _)| id.clone())
            .collect();
        for id in gone {
            self.remove(&id, true);
        }
    }

    fn remove(&mut self, id: &str, cancel: bool) {
        let Some(entry) = self.entries.remove(id) else {
            return;
        };
        match &entry.phase {
            Phase::Running => {
                self.counters.running = self.counters.running.saturating_sub(1);
                if cancel {
                    self.counters.cancelled += 1;
                }
                let error = json!({
                    "type": "task_cancelled_exception",
                    "reason": format!("Delete asynchronous search [{id}] has been triggered. Attempting to cancel in-progress search task")
                });
                entry.done.send_replace(Some(Arc::new(Final {
                    id: None,
                    state: State::Failed,
                    start_ms: -1,
                    expiration_ms: -1,
                    outcome: Arc::new(Outcome {
                        response: None,
                        error: serde_json::to_vec(&error).ok(),
                    }),
                })));
            }
            Phase::Stored(outcome) => {
                self.stored_bytes = self.stored_bytes.saturating_sub(outcome.size());
            }
        }
    }
}

async fn wait_for_final(done: &mut Done, wait: TimeValue) -> Option<Arc<Final>> {
    let limit = Duration::from_millis(u64::try_from(wait.millis()).unwrap_or(0));
    match tokio::time::timeout(limit, done.wait_for(Option::is_some)).await {
        Ok(Ok(value)) => (*value).clone(),
        _ => None,
    }
}

/// `POST /_plugins/_asynchronous_search`
pub(crate) async fn submit(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
) -> QuorixResult<Resp> {
    let worker = Arc::clone(engine);
    submit_with(engine, ctx, move |expr, body, params, sec| {
        Box::pin(async move {
            let joined = tokio::task::spawn_blocking(move || {
                let mut out = Vec::with_capacity(1024);
                crate::core_handler::run_search(
                    &worker,
                    expr.as_deref(),
                    &body,
                    &params,
                    &sec,
                    &mut out,
                    None,
                )?;
                Ok(out)
            })
            .await;
            joined.unwrap_or_else(|err| {
                Err(QuorixError::Internal {
                    reason: format!("engine task failed: {err}"),
                    caused_by: None,
                })
            })
        })
    })
    .await
}

/// Submits an asynchronous search whose execution is provided by `run`.
///
/// The caller keeps the same parameter validation, owner binding, limits, persistence and
/// `wait_for_completion_timeout` behavior as a single-node search.
///
/// # Errors
///
/// Returns an error if the request parameters or search body are invalid or the store rejects
/// the new search.
pub async fn submit_with<R>(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
    run: R,
) -> QuorixResult<Resp>
where
    R: FnOnce(
            Option<String>,
            hyper::body::Bytes,
            BTreeMap<String, String>,
            SecurityContext,
        ) -> quorix_common::BoxFuture<'static, QuorixResult<Vec<u8>>>
        + Send
        + 'static,
{
    let mut params = ctx.query.extra.clone();
    let expr = ctx
        .matched
        .param("index")
        .map(str::to_owned)
        .or_else(|| params.remove("index"));
    let wait_raw = params.remove("wait_for_completion_timeout");
    let keep_alive_raw = params.remove("keep_alive");
    let keep_raw = params.remove("keep_on_completion");
    params.remove("ccs_minimize_roundtrips");
    let scroll = params.contains_key("scroll");
    let body = ctx.effective_body.clone();

    let prechecked = {
        let engine = Arc::clone(engine);
        let (expr, body, params) = (expr.clone(), body.clone(), params.clone());
        tokio::task::spawn_blocking(move || {
            crate::core_handler::precheck_search(&engine, expr.as_deref(), &body, &params)
        })
        .await
        .map_err(|err| QuorixError::Internal {
            reason: format!("engine task failed: {err}"),
            caused_by: None,
        })?
    };
    let suggest_only = match prechecked {
        Ok(suggest_only) => suggest_only,
        Err(err) => {
            return match crate::core_handler::search_failure_envelope(&err) {
                Some(envelope) => Ok(crate::server::error_envelope_response(&envelope)),
                None => Err(err),
            };
        }
    };

    let wait = match &wait_raw {
        Some(raw) => parse_time_value(raw, "wait_for_completion_timeout")?,
        None => TimeValue::from_millis(1_000),
    };
    let keep_alive = match &keep_alive_raw {
        Some(raw) => parse_time_value(raw, "keep_alive")?,
        None => TimeValue::from_millis(86_400_000),
    };
    let keep_on_completion = parse_bool("keep_on_completion", keep_raw.as_deref())?;

    let mut errors = Vec::new();
    if suggest_only {
        errors.push("suggest-only queries are not supported".to_owned());
    }
    if scroll {
        errors.push("scrolls are not supported".to_owned());
    }
    if keep_alive.millis() < MIN_KEEP_ALIVE_MS {
        errors.push(format!(
            "[keep_alive] must be greater than 1 minute, got: {}",
            keep_alive.display()
        ));
    }
    if wait.millis() < 0 {
        errors.push(format!(
            "[wait_for_completion_timeout] must be greater than 0 milliseconds, got: {}",
            wait.display()
        ));
    }
    if !errors.is_empty() {
        let numbered: String = errors
            .iter()
            .enumerate()
            .map(|(i, error)| format!("{}: {error};", i + 1))
            .collect();
        return Err(QuorixError::ActionRequestValidation {
            reason: format!("Validation Failed: {numbered}"),
        });
    }

    let limits = Limits::read(engine);
    limits.check_keep_alive(keep_alive)?;
    limits.check_wait(wait)?;

    let owner = owner_of(engine, &ctx.security_context, expr.as_deref());
    let (running, mut done) = engine.async_searches.register(
        NewSearch {
            owner,
            keep_alive,
            keep_on_completion,
        },
        &limits,
        now_ms(),
    )?;
    let id = running.id.clone().unwrap_or_default();

    // The search keeps the context of the user who started it.
    let sec = ctx.security_context.clone();
    let worker = Arc::clone(engine);
    let key = id.clone();
    tokio::spawn(async move {
        let result = run(expr, body, params, sec).await;
        let limits = Limits::read(&worker);
        worker
            .async_searches
            .complete(&key, result, &limits, now_ms());
    });

    Ok(match wait_for_final(&mut done, wait).await {
        Some(finished) => finished.view().render(),
        None => running.render(),
    })
}

/// Answers `404` the way the plugin does when a search is unknown or belongs to somebody else.
fn answer_missing(err: QuorixError) -> QuorixResult<Resp> {
    match err {
        QuorixError::ResourceNotFound { resource_id, .. } => Ok(json_response(
            StatusCode::NOT_FOUND,
            serde_json::to_vec(&not_found_body(&resource_id)).unwrap_or_default(),
        )),
        other => Err(other),
    }
}

/// `GET /_plugins/_asynchronous_search/{id}`
pub(crate) async fn get(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
) -> QuorixResult<Resp> {
    let id = ctx.matched.param("id").unwrap_or_default().to_owned();
    let params = &ctx.query.extra;
    let wait = optional_time(params, "wait_for_completion_timeout")?;
    let keep_alive = optional_time(params, "keep_alive")?;
    let limits = Limits::read(engine);
    let (view, done) = match engine.async_searches.lookup(
        &id,
        &ctx.security_context,
        keep_alive,
        &limits,
        now_ms(),
        |index| engine.access_names(index),
    ) {
        Ok(found) => found,
        Err(err) => return answer_missing(err),
    };
    if let (Some(wait), Some(mut done)) = (wait, done)
        && let Some(finished) = wait_for_final(&mut done, wait).await
    {
        return Ok(finished.view().render());
    }
    Ok(view.render())
}

/// `DELETE /_plugins/_asynchronous_search/{id}`
pub(crate) fn delete(
    engine: &Arc<SingleNodeEngine>,
    ctx: &HttpRequestContext,
) -> QuorixResult<Resp> {
    let id = ctx.matched.param("id").unwrap_or_default();
    let limits = Limits::read(engine);
    if let Err(err) =
        engine
            .async_searches
            .delete(id, &ctx.security_context, &limits, now_ms(), |index| {
                engine.access_names(index)
            })
    {
        return answer_missing(err);
    }
    Ok(json_response(
        StatusCode::OK,
        serde_json::to_vec(&json!({ "acknowledged": true })).unwrap_or_default(),
    ))
}

/// `GET /_plugins/_asynchronous_search/stats`
pub(crate) fn stats(engine: &Arc<SingleNodeEngine>, cluster_name: &str) -> QuorixResult<Resp> {
    let c = engine.async_searches.counters();
    let node_id = crate::by_query::node_id();
    let body = json!({
        "_nodes": { "total": 1, "successful": 1, "failed": 0 },
        "cluster_name": cluster_name,
        "nodes": {
            node_id: {
                "asynchronous_search_stats": {
                    "submitted": c.submitted,
                    "initialized": c.initialized,
                    "running_current": c.running,
                    "persisted": c.persisted,
                    "search_failed": c.failed,
                    "search_completed": c.completed,
                    "rejected": c.rejected,
                    "persist_failed": c.persist_failed,
                    "cancelled": c.cancelled
                }
            }
        }
    });
    Ok(json_response(
        StatusCode::OK,
        serde_json::to_vec(&body).unwrap_or_default(),
    ))
}

/// Body of the `404` the plugin answers when a search is unknown or belongs to somebody else.
fn not_found_body(id: &str) -> Value {
    let reason = format!("Either the resource [{id}] does not exist or you do not have access");
    json!({
        "error": {
            "root_cause": [{ "type": "resource_not_found_exception", "reason": reason }],
            "type": "resource_not_found_exception",
            "reason": reason
        },
        "status": 404
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn limits() -> Limits {
        Limits {
            max_keep_alive: TimeValue::from_millis(5 * 86_400_000),
            max_wait: TimeValue::from_millis(60_000),
            max_running_ms: 12 * 3_600_000,
            persist_failures: false,
            concurrent: 2,
        }
    }

    fn new_search(owner: Owner, keep_on_completion: bool) -> NewSearch {
        NewSearch {
            owner,
            keep_alive: TimeValue::from_millis(86_400_000),
            keep_on_completion,
        }
    }

    #[test]
    fn time_values_parse_and_print_like_opensearch() {
        let parse = |raw: &str| parse_time_value(raw, "keep_alive").map(TimeValue::millis);
        assert_eq!(parse("1s").unwrap(), 1_000);
        assert_eq!(parse("5D").unwrap(), 5 * 86_400_000);
        assert_eq!(parse("2m").unwrap(), 120_000);
        assert_eq!(parse("0").unwrap(), 0);
        assert_eq!(parse("-1").unwrap(), -1);
        assert!(
            parse("1.5s")
                .unwrap_err()
                .to_string()
                .contains("failed to parse [1.5s], fractional time values are not supported")
        );
        assert!(
            parse("10")
                .unwrap_err()
                .to_string()
                .contains("failed to parse setting [keep_alive] with value [10] as a time value: unit is missing or unrecognized")
        );
        assert_eq!(TimeValue::from_millis(5 * 86_400_000).display(), "5d");
        assert_eq!(TimeValue::from_millis(90 * 60_000).display(), "1.5h");
        assert_eq!(TimeValue::from_millis(500).display(), "500ms");
        assert_eq!(TimeValue::from_millis(-1).display(), "-1");
    }

    #[test]
    fn keep_on_completion_reads_blank_as_the_default() {
        assert!(!parse_bool("keep_on_completion", None).unwrap());
        assert!(!parse_bool("keep_on_completion", Some("")).unwrap());
        assert!(!parse_bool("keep_on_completion", Some("  ")).unwrap());
        assert!(parse_bool("keep_on_completion", Some("true")).unwrap());
        assert!(parse_bool("keep_on_completion", Some("yes")).is_err());
    }

    #[test]
    fn stored_error_has_no_root_cause() {
        let err = QuorixError::IndexNotFound {
            index: "nope".to_owned(),
            index_uuid: None,
        };
        let error: Value = serde_json::from_slice(&error_json(&err)).unwrap();
        assert_eq!(error["type"], json!("index_not_found_exception"));
        assert!(error.get("root_cause").is_none());
    }

    #[test]
    fn too_large_keep_alive_names_the_setting() {
        let err = limits()
            .check_keep_alive(TimeValue::from_millis(6 * 86_400_000))
            .unwrap_err()
            .to_string();
        assert!(err.contains(
            "Keep alive for asynchronous search (518400000) is too large. It must be less than (5d).This limit can be set by changing the [plugins.asynchronous_search.max_keep_alive] cluster level setting."
        ));
    }

    #[test]
    fn only_a_user_with_the_roles_of_the_starter_may_read() {
        let user = |name: &str, roles: &[&str]| {
            SecurityContext::new(
                quorix_common::Principal::new(name)
                    .with_backend_roles(roles.iter().map(|r| (*r).to_owned()).collect()),
                quorix_common::Tenant::Global,
                1,
            )
        };
        let admin = user("admin", &["a", "b"]);
        let starter_ctx = user("starter", &["a"]);
        let starter = Some(OwnerInfo {
            username: "starter".to_owned(),
            tenant: quorix_common::Tenant::Global,
            backend_roles: vec!["a".to_owned()],
            targets: vec!["logs".to_owned()],
            rules: vec![quorix_common::IndexRules::default()],
            has_any_rules: false,
        });
        let admin_owner = Some(OwnerInfo {
            username: "admin".to_owned(),
            tenant: quorix_common::Tenant::Global,
            backend_roles: vec!["a".to_owned(), "b".to_owned()],
            targets: vec!["logs".to_owned()],
            rules: vec![quorix_common::IndexRules::default()],
            has_any_rules: false,
        });
        let resolve = |idx: &str| vec![idx.to_owned()];
        assert!(is_user_valid(&admin, &starter, resolve));
        assert!(!is_user_valid(&starter_ctx, &admin_owner, resolve));
        assert!(is_user_valid(
            &SecurityContext::unrestricted(),
            &admin_owner,
            resolve
        ));
        let mut tightened = user("starter", &["a"]);
        tightened.fls = quorix_common::FlsPolicy::Exclude(vec!["secret".to_owned()]);
        assert!(!is_user_valid(&tightened, &starter, resolve));
    }

    #[test]
    fn lifecycle_counts_and_hides_results_of_others() {
        let store = AsyncSearchStore::default();
        let limits = limits();
        let owner = Some(OwnerInfo {
            username: "alice".to_owned(),
            tenant: quorix_common::Tenant::Global,
            backend_roles: vec!["team".to_owned()],
            targets: vec!["logs".to_owned()],
            rules: vec![quorix_common::IndexRules::default()],
            has_any_rules: false,
        });
        let alice = SecurityContext::new(
            quorix_common::Principal::new("alice").with_backend_roles(vec!["team".to_owned()]),
            quorix_common::Tenant::Global,
            1,
        );
        let stranger = SecurityContext::new(
            quorix_common::Principal::new("bob").with_backend_roles(vec!["other".to_owned()]),
            quorix_common::Tenant::Global,
            1,
        );
        let resolve = |idx: &str| vec![idx.to_owned()];
        let (view, done) = store
            .register(new_search(owner, true), &limits, 1_000)
            .unwrap();
        let id = view.id.clone().unwrap();
        let (_, _second) = store
            .register(new_search(None, false), &limits, 1_000)
            .unwrap();
        let rejected = store
            .register(new_search(None, false), &limits, 1_000)
            .unwrap_err();
        assert!(matches!(rejected, QuorixError::RejectedExecution { .. }));
        assert_eq!(store.counters().running, 2);

        store.complete(&id, Ok(b"{\"took\":1}".to_vec()), &limits, 2_000);
        let finished = done.borrow().clone().unwrap();
        assert_eq!(finished.state, State::Persisting);

        let (stored, _) = store
            .lookup(&id, &alice, None, &limits, 3_000, resolve)
            .unwrap();
        assert_eq!(stored.state, State::StoreResident);
        assert!(matches!(
            store.lookup(&id, &stranger, None, &limits, 3_000, resolve),
            Err(QuorixError::ResourceNotFound { .. })
        ));
        assert!(
            store
                .delete(&id, &stranger, &limits, 3_000, resolve)
                .is_err()
        );
        store.delete(&id, &alice, &limits, 3_000, resolve).unwrap();
        assert!(
            store
                .lookup(&id, &alice, None, &limits, 3_000, resolve)
                .is_err()
        );

        let c = store.counters();
        assert_eq!(
            (c.submitted, c.completed, c.persisted, c.rejected),
            (3, 1, 1, 1)
        );
    }

    #[test]
    fn expired_results_are_released() {
        let store = AsyncSearchStore::default();
        let limits = limits();
        let anon = SecurityContext::unrestricted();
        let resolve = |idx: &str| vec![idx.to_owned()];
        let (view, _done) = store.register(new_search(None, true), &limits, 0).unwrap();
        let id = view.id.unwrap();
        store.complete(&id, Ok(vec![b'x'; 10]), &limits, 10);
        assert_eq!(store.lock().stored_bytes, 10);
        assert!(
            store
                .lookup(&id, &anon, None, &limits, 86_400_001, resolve)
                .is_err()
        );
        assert_eq!(store.lock().stored_bytes, 0);
    }
}
