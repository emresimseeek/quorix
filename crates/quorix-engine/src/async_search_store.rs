//! Plain data and state store for asynchronous search (`/_plugins/_asynchronous_search`).
//!
//! Kept free of HTTP handler dependencies so [`SingleNodeEngine`](crate::engine::SingleNodeEngine)
//! can hold [`AsyncSearchStore`] directly below the handler layer.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, MutexGuard};

use quorix_common::{OsRng, QuorixError, QuorixResult, QuorixRng, Tenant};
use quorix_http_codec::xcontent::base64::encode_base64;
use tokio::sync::watch;

/// A time value as `TimeValue` of OpenSearch keeps it: a count of a unit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TimeValue {
    duration: i64,
    unit_nanos: i128,
}

impl TimeValue {
    pub fn millis(self) -> i64 {
        let millis = i128::from(self.duration) * self.unit_nanos / 1_000_000;
        i64::try_from(millis).unwrap_or(if millis < 0 { i64::MIN } else { i64::MAX })
    }

    pub fn from_millis(millis: i64) -> Self {
        Self {
            duration: millis,
            unit_nanos: 1_000_000,
        }
    }

    /// `TimeValue#toString`: the largest unit that fits, one fraction digit.
    pub fn display(self) -> String {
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
pub fn parse_time_value(raw: &str, setting: &str) -> QuorixResult<TimeValue> {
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

/// Ceiling on the bytes of all stored results together.
const STORED_BYTES_LIMIT: usize = 128 * 1024 * 1024;

/// Identity and effective access captured when an async search is submitted.
#[derive(Debug, Clone)]
pub struct OwnerInfo {
    pub username: String,
    pub tenant: Tenant,
    pub backend_roles: Vec<String>,
    /// Concrete index names (or missing/remote target names) covered at submit time.
    pub targets: Vec<String>,
    /// Effective index rules for each target in `targets` at submit time.
    pub rules: Vec<quorix_common::IndexRules>,
    /// Whether the submitter's policy had any DLS/FLS/masking rules (used when `targets` is empty).
    pub has_any_rules: bool,
}

pub type Owner = Option<OwnerInfo>;

/// Lifecycle state of an asynchronous search.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum State {
    Running,
    Failed,
    Persisting,
    StoreResident,
    Closed,
}

impl State {
    pub fn name(self) -> &'static str {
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
pub struct Outcome {
    pub response: Option<Vec<u8>>,
    pub error: Option<Vec<u8>>,
}

impl Outcome {
    pub fn size(&self) -> usize {
        self.response.as_ref().map_or(0, Vec::len) + self.error.as_ref().map_or(0, Vec::len)
    }

    fn from_result(
        result: QuorixResult<Vec<u8>>,
        error_json: impl FnOnce(&QuorixError) -> Vec<u8>,
    ) -> Self {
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

/// The final answer of a search for those who waited for it.
#[derive(Debug)]
pub struct Final {
    pub id: Option<String>,
    pub state: State,
    pub start_ms: i64,
    pub expiration_ms: i64,
    pub outcome: Arc<Outcome>,
}

pub type Done = watch::Receiver<Option<Arc<Final>>>;

/// Snapshot of an asynchronous search entry before rendering.
#[derive(Debug)]
pub struct StoredView {
    pub id: Option<String>,
    pub state: State,
    pub start_ms: i64,
    pub expiration_ms: i64,
    pub outcome: Option<Arc<Outcome>>,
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

/// Counters exposed by `/_plugins/_asynchronous_search/stats`.
#[derive(Debug, Default, Clone, Copy)]
pub struct Counters {
    pub submitted: u64,
    pub initialized: u64,
    pub running: u64,
    pub persisted: u64,
    pub failed: u64,
    pub completed: u64,
    pub rejected: u64,
    pub persist_failed: u64,
    pub cancelled: u64,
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
pub struct NewSearch {
    pub owner: Owner,
    pub keep_alive: TimeValue,
    pub keep_on_completion: bool,
}

/// Store limits passed into [`AsyncSearchStore`] operations.
#[derive(Debug, Clone, Copy)]
pub struct StoreLimits {
    pub max_running_ms: i64,
    pub persist_failures: bool,
    pub concurrent: usize,
}

/// All asynchronous searches of a node.
#[derive(Debug, Default)]
pub struct AsyncSearchStore {
    inner: Mutex<Inner>,
}

/// Marker error; the HTTP layer turns it into the `404` of the plugin.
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
fn build_id(node_id: &str, task: u64, context: &str) -> String {
    let mut raw = Vec::new();
    write_string(&mut raw, node_id);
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
    pub fn register(
        &self,
        node_id: &str,
        new: NewSearch,
        limits: StoreLimits,
        now: i64,
    ) -> QuorixResult<(StoredView, Done)> {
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
        let id = build_id(node_id, inner.seq, &context_id());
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
        let view = StoredView {
            id: Some(id),
            state: State::Running,
            start_ms: now,
            expiration_ms,
            outcome: None,
        };
        Ok((view, receiver))
    }

    /// Records the result of a search that stopped running.
    pub fn complete(
        &self,
        id: &str,
        result: QuorixResult<Vec<u8>>,
        limits: StoreLimits,
        now: i64,
        error_json: impl FnOnce(&QuorixError) -> Vec<u8>,
    ) {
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
        let outcome = Arc::new(Outcome::from_result(result, error_json));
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
    pub fn lookup(
        &self,
        id: &str,
        keep_alive: Option<TimeValue>,
        limits: StoreLimits,
        now: i64,
        is_allowed: impl FnOnce(&Owner) -> bool,
    ) -> QuorixResult<(StoredView, Option<Done>)> {
        let mut inner = self.lock();
        inner.sweep(now, limits);
        let entry = inner.entries.get_mut(id).ok_or_else(|| not_found(id))?;
        if !is_allowed(&entry.owner) {
            return Err(not_found(id));
        }
        if let Some(keep_alive) = keep_alive {
            entry.expiration_ms = now.saturating_add(keep_alive.millis());
        }
        let view = match &entry.phase {
            Phase::Running => (
                StoredView {
                    id: Some(id.to_owned()),
                    state: State::Running,
                    start_ms: entry.start_ms,
                    expiration_ms: entry.expiration_ms,
                    outcome: None,
                },
                Some(entry.done.subscribe()),
            ),
            Phase::Stored(outcome) => (
                StoredView {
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
    pub fn delete(
        &self,
        id: &str,
        limits: StoreLimits,
        now: i64,
        is_allowed: impl FnOnce(&Owner) -> bool,
    ) -> QuorixResult<()> {
        let mut inner = self.lock();
        inner.sweep(now, limits);
        let entry = inner.entries.get(id).ok_or_else(|| not_found(id))?;
        if !is_allowed(&entry.owner) {
            return Err(not_found(id));
        }
        inner.remove(id, true);
        Ok(())
    }

    pub fn counters(&self) -> Counters {
        self.lock().counters
    }

    #[cfg(any(test, feature = "test-support"))]
    pub fn stored_bytes(&self) -> usize {
        self.lock().stored_bytes
    }
}

impl Inner {
    /// Removes what has expired or has run for too long.
    fn sweep(&mut self, now: i64, limits: StoreLimits) {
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
                let error = serde_json::json!({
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

/// Parses an OpenSearch duration string (`"500ms"`, `"5s"`, `"1m"`, `"2h"`, `"1d"`, `"-1"`).
///
/// Returns `Ok(None)` for `-1` (no timeout).
pub fn parse_timeout(raw: &str) -> QuorixResult<Option<std::time::Duration>> {
    let s = raw.trim();
    if s == "-1" {
        return Ok(None);
    }
    let split = s
        .find(|c: char| !c.is_ascii_digit() && c != '.')
        .unwrap_or(s.len());
    let (num, unit) = s.split_at(split);
    let value: f64 = num.parse().map_err(|_| {
        illegal(format!(
            "failed to parse setting [timeout] with value [{raw}]"
        ))
    })?;
    let secs = match unit {
        "nanos" => value / 1e9,
        "micros" => value / 1e6,
        "ms" => value / 1e3,
        "s" => value,
        "m" => value * 60.0,
        "h" => value * 3600.0,
        "d" => value * 86_400.0,
        "" if value == 0.0 => 0.0,
        _ => {
            return Err(illegal(format!(
                "failed to parse setting [timeout] with value [{raw}] as a time value: unit is missing or unrecognized"
            )));
        }
    };
    let secs = secs.max(0.0);
    let duration = std::time::Duration::try_from_secs_f64(secs).map_err(|_| {
        illegal(format!(
            "failed to parse setting [timeout] with value [{raw}] as a time value: value is out of range"
        ))
    })?;
    Ok(Some(duration))
}

/// Checks a time value that may also be `-1` (no limit).
pub fn check_time(raw: &str) -> QuorixResult<()> {
    if raw.trim() == "-1" {
        return Ok(());
    }
    parse_time(raw).map(drop)
}

/// A time value as the request parameters of OpenSearch write it.
pub fn parse_time(raw: &str) -> QuorixResult<std::time::Duration> {
    parse_timeout(raw)
        .ok()
        .flatten()
        .ok_or_else(|| illegal(format!("failed to parse [{raw}]")))
}

/// A duration the way `TimeValue` prints it: the largest unit with at most one decimal.
pub fn time_text(nanos: f64) -> String {
    if nanos <= 0.0 {
        return "0s".to_owned();
    }
    let (value, unit) = if nanos >= 86_400e9 {
        (nanos / 86_400e9, "d")
    } else if nanos >= 3_600e9 {
        (nanos / 3_600e9, "h")
    } else if nanos >= 60e9 {
        (nanos / 60e9, "m")
    } else if nanos >= 1e9 {
        (nanos / 1e9, "s")
    } else if nanos >= 1e6 {
        (nanos / 1e6, "ms")
    } else if nanos >= 1e3 {
        (nanos / 1e3, "micros")
    } else {
        (nanos, "nanos")
    };
    let text = format!("{value:.1}");
    format!("{}{unit}", text.strip_suffix(".0").unwrap_or(&text))
}
