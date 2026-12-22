//! Deterministic in-memory [`SimObjectStore`] simulator with CAS and seeded fault injection.
//!
//! Driven exclusively by [`QuorixClock`] and seeded [`SimRng`] (no `SystemTime::now()` or OS RNG)
//! so DST suites are 100% reproducible. Supports:
//! - Strict `CreateOnly` and `If-Match` CAS with deterministic XXH3-128 e_tags + monotonic versions.
//! - Seeded probabilistic `503 SlowDown`, `Timeout`, and `PartialRead` faults.
//! - Eventual `list_prefix` visibility lag (`eventual_list_lag_ops` / [`SimObjectStore::flush_eventual_list`])
//!   while `get_bytes` and `head` remain strongly consistent.
//! - One-shot deterministic forced faults via [`SimObjectStore::inject_next_fault`].
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`).

#![deny(unsafe_code)]

use std::collections::{BTreeMap, VecDeque};
use std::fmt;
use std::ops::Range;
use std::sync::{Arc, Mutex, MutexGuard};

use quorix_common::{BoxFuture, QuorixClock, QuorixRng, SimRng};
use xxhash_rust::xxh3::Xxh3;

use crate::object_store_client::{
    ObjectMeta, ObjectStoreError, PutCasMode, PutObjectResult, QuorixObjectStore,
};

/// Operation targeted by deterministic forced-fault injection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum SimObjectFaultOp {
    /// [`QuorixObjectStore::put_bytes`].
    Put,
    /// [`QuorixObjectStore::put_multipart`].
    PutMultipart,
    /// [`QuorixObjectStore::get_bytes`].
    Get,
    /// [`QuorixObjectStore::get_range`].
    GetRange,
    /// [`QuorixObjectStore::head`].
    Head,
    /// [`QuorixObjectStore::list_prefix`].
    List,
    /// [`QuorixObjectStore::delete`].
    Delete,
}

impl fmt::Display for SimObjectFaultOp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = match self {
            Self::Put => "put_bytes",
            Self::PutMultipart => "put_multipart",
            Self::Get => "get_bytes",
            Self::GetRange => "get_range",
            Self::Head => "head",
            Self::List => "list_prefix",
            Self::Delete => "delete",
        };
        f.write_str(name)
    }
}

/// Seeded fault-injection and eventual-consistency configuration for [`SimObjectStore`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SimObjectFaultConfig {
    /// Seed for the deterministic [`SimRng`] driving probabilistic fault rolls.
    pub seed: u64,
    /// Probability `[0.0, 1.0]` of returning [`ObjectStoreError::Throttled503`] per operation.
    pub slowdown_503_prob: f64,
    /// Probability `[0.0, 1.0]` of returning [`ObjectStoreError::Timeout`] per operation.
    pub timeout_prob: f64,
    /// Probability `[0.0, 1.0]` of returning [`ObjectStoreError::PartialRead`] on reads.
    pub partial_read_prob: f64,
    /// Number of subsequent operations a newly written key remains hidden from `list_prefix`.
    pub eventual_list_lag_ops: u64,
}

impl Default for SimObjectFaultConfig {
    fn default() -> Self {
        Self::disabled()
    }
}

impl SimObjectFaultConfig {
    /// Returns a disabled configuration seeded with `seed`.
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        Self {
            seed,
            slowdown_503_prob: 0.0,
            timeout_prob: 0.0,
            partial_read_prob: 0.0,
            eventual_list_lag_ops: 0,
        }
    }

    /// Returns a fully disabled configuration with seed `0`.
    #[must_use]
    pub const fn disabled() -> Self {
        Self::new(0)
    }

    /// Sets the `503 SlowDown` probability (clamped to `[0.0, 1.0]`).
    #[must_use]
    pub fn with_slowdown_503_prob(mut self, prob: f64) -> Self {
        self.slowdown_503_prob = prob.clamp(0.0, 1.0);
        self
    }

    /// Sets the `Timeout` probability (clamped to `[0.0, 1.0]`).
    #[must_use]
    pub fn with_timeout_prob(mut self, prob: f64) -> Self {
        self.timeout_prob = prob.clamp(0.0, 1.0);
        self
    }

    /// Sets the `PartialRead` probability on reads (clamped to `[0.0, 1.0]`).
    #[must_use]
    pub fn with_partial_read_prob(mut self, prob: f64) -> Self {
        self.partial_read_prob = prob.clamp(0.0, 1.0);
        self
    }

    /// Sets the number of operations before a newly written key appears in `list_prefix`.
    #[must_use]
    pub const fn with_eventual_list_lag_ops(mut self, ops: u64) -> Self {
        self.eventual_list_lag_ops = ops;
        self
    }
}

/// Telemetry counters reported by [`SimObjectStore::stats`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SimObjectStoreStats {
    /// Total `put_bytes` / `put_multipart` attempts.
    pub puts: u64,
    /// Total `put_multipart` attempts (subset of `puts`).
    pub multipart_puts: u64,
    /// Total `get_bytes` attempts.
    pub gets: u64,
    /// Total `get_range` attempts.
    pub range_gets: u64,
    /// Total `head` attempts.
    pub heads: u64,
    /// Total `list_prefix` attempts.
    pub lists: u64,
    /// Total `delete` attempts.
    pub deletes: u64,
    /// Total operations observed (drives eventual-list op ticks).
    pub ops: u64,
    /// Total CAS conflicts (`PreconditionFailed` / `AlreadyExists`).
    pub cas_conflicts: u64,
    /// Total `503 SlowDown` faults injected.
    pub throttled_503: u64,
    /// Total `Timeout` faults injected.
    pub timeouts: u64,
    /// Total `PartialRead` faults injected.
    pub partial_reads: u64,
    /// Total retryable faults injected (`throttled_503 + timeouts + partial_reads`).
    pub retries: u64,
}

#[derive(Debug, Clone)]
struct SimEntry {
    data: Vec<u8>,
    e_tag: String,
    version: u64,
    last_modified_unix_ms: u64,
    /// `0` means immediately visible; otherwise visible once `op_counter >= list_visible_at`.
    list_visible_at: u64,
}

#[derive(Debug)]
struct SimState {
    entries: BTreeMap<String, SimEntry>,
    next_version: u64,
    op_counter: u64,
    forced_faults: BTreeMap<SimObjectFaultOp, VecDeque<ObjectStoreError>>,
    stats: SimObjectStoreStats,
}

impl Default for SimState {
    fn default() -> Self {
        Self {
            entries: BTreeMap::new(),
            next_version: 1,
            op_counter: 0,
            forced_faults: BTreeMap::new(),
            stats: SimObjectStoreStats::default(),
        }
    }
}

impl SimState {
    fn record_fault(&mut self, err: &ObjectStoreError) {
        match err {
            ObjectStoreError::Throttled503 { .. } => {
                self.stats.throttled_503 = self.stats.throttled_503.saturating_add(1);
                self.stats.retries = self.stats.retries.saturating_add(1);
            }
            ObjectStoreError::Timeout { .. } => {
                self.stats.timeouts = self.stats.timeouts.saturating_add(1);
                self.stats.retries = self.stats.retries.saturating_add(1);
            }
            ObjectStoreError::PartialRead { .. } => {
                self.stats.partial_reads = self.stats.partial_reads.saturating_add(1);
                self.stats.retries = self.stats.retries.saturating_add(1);
            }
            _ => {}
        }
    }
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn unit_roll(rng: &mut SimRng) -> f64 {
    let bits = rng.next_u64() >> 11;
    (bits as f64) * (1.0 / ((1u64 << 53) as f64))
}

fn compute_etag(path: &str, data: &[u8], version: u64) -> String {
    let mut hasher = Xxh3::new();
    hasher.update(path.as_bytes());
    hasher.update(data);
    hasher.update(&version.to_le_bytes());
    format!("{:032x}-v{version}", hasher.digest128())
}

fn normalize_sim_path(path: &str) -> Result<String, ObjectStoreError> {
    let stripped = path.strip_prefix('/').unwrap_or(path);
    let stripped = stripped.strip_suffix('/').unwrap_or(stripped);
    if stripped.is_empty() {
        return Err(ObjectStoreError::InvalidPath {
            path: path.to_string(),
            reason: "object path must not be empty".to_string(),
        });
    }
    for segment in stripped.split('/') {
        if segment.is_empty() {
            return Err(ObjectStoreError::InvalidPath {
                path: path.to_string(),
                reason: "object path must not contain empty segments".to_string(),
            });
        }
        if segment.chars().any(char::is_control) {
            return Err(ObjectStoreError::InvalidPath {
                path: path.to_string(),
                reason: "object path must not contain control characters".to_string(),
            });
        }
    }
    Ok(stripped.to_string())
}

fn normalize_sim_prefix(prefix: &str) -> Result<Option<String>, ObjectStoreError> {
    let stripped = prefix.strip_prefix('/').unwrap_or(prefix);
    let stripped = stripped.strip_suffix('/').unwrap_or(stripped);
    if stripped.is_empty() {
        return Ok(None);
    }
    for segment in stripped.split('/') {
        if segment.is_empty() {
            return Err(ObjectStoreError::InvalidPath {
                path: prefix.to_string(),
                reason: "prefix must not contain empty segments".to_string(),
            });
        }
        if segment.chars().any(char::is_control) {
            return Err(ObjectStoreError::InvalidPath {
                path: prefix.to_string(),
                reason: "prefix must not contain control characters".to_string(),
            });
        }
    }
    Ok(Some(stripped.to_string()))
}

fn meta_for(key: &str, entry: &SimEntry) -> ObjectMeta {
    ObjectMeta {
        path: key.to_string(),
        size: entry.data.len() as u64,
        e_tag: Some(entry.e_tag.clone()),
        version: Some(entry.version.to_string()),
        last_modified_unix_ms: entry.last_modified_unix_ms,
    }
}

/// Deterministic in-memory object store simulator driven by [`QuorixClock`] + [`SimRng`].
pub struct SimObjectStore {
    clock: Arc<dyn QuorixClock>,
    config: Mutex<SimObjectFaultConfig>,
    rng: Mutex<SimRng>,
    state: Mutex<SimState>,
}

impl fmt::Debug for SimObjectStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let config = *lock(&self.config);
        let state = lock(&self.state);
        f.debug_struct("SimObjectStore")
            .field("config", &config)
            .field("entries", &state.entries.len())
            .field("stats", &state.stats)
            .finish_non_exhaustive()
    }
}

impl SimObjectStore {
    /// Creates a simulator with the injected clock and seeded fault configuration.
    #[must_use]
    pub fn new(clock: Arc<dyn QuorixClock>, config: SimObjectFaultConfig) -> Self {
        let rng = SimRng::from_seed(config.seed);
        Self {
            clock,
            config: Mutex::new(config),
            rng: Mutex::new(rng),
            state: Mutex::new(SimState::default()),
        }
    }

    /// Creates a simulator with `seed` and all probabilistic faults disabled.
    #[must_use]
    pub fn with_seed(clock: Arc<dyn QuorixClock>, seed: u64) -> Self {
        Self::new(clock, SimObjectFaultConfig::new(seed))
    }

    /// Replaces the fault configuration and reseeds the PRNG deterministically.
    pub fn set_fault_config(&self, config: SimObjectFaultConfig) {
        *lock(&self.config) = config;
        *lock(&self.rng) = SimRng::from_seed(config.seed);
    }

    /// Returns the active fault configuration.
    #[must_use]
    pub fn fault_config(&self) -> SimObjectFaultConfig {
        *lock(&self.config)
    }

    /// Queues a deterministic one-shot fault for the next matching operation.
    pub fn inject_next_fault(&self, op: SimObjectFaultOp, fault: ObjectStoreError) {
        let mut state = lock(&self.state);
        state.forced_faults.entry(op).or_default().push_back(fault);
    }

    /// Clears all queued forced faults.
    pub fn clear_forced_faults(&self) {
        lock(&self.state).forced_faults.clear();
    }

    /// Immediately makes all eventually-consistent keys visible to `list_prefix`.
    pub fn flush_eventual_list(&self) {
        let mut state = lock(&self.state);
        for entry in state.entries.values_mut() {
            entry.list_visible_at = 0;
        }
    }

    /// Returns a snapshot of simulator telemetry counters.
    #[must_use]
    pub fn stats(&self) -> SimObjectStoreStats {
        lock(&self.state).stats
    }

    /// Resets telemetry counters to zero without mutating stored objects.
    pub fn reset_stats(&self) {
        lock(&self.state).stats = SimObjectStoreStats::default();
    }

    fn begin_op(
        &self,
        op: SimObjectFaultOp,
        path: &str,
        is_read: bool,
    ) -> Result<u64, ObjectStoreError> {
        let (op_seq, forced) = {
            let mut state = lock(&self.state);
            state.op_counter = state.op_counter.saturating_add(1);
            state.stats.ops = state.stats.ops.saturating_add(1);
            match op {
                SimObjectFaultOp::Put => {
                    state.stats.puts = state.stats.puts.saturating_add(1);
                }
                SimObjectFaultOp::PutMultipart => {
                    state.stats.puts = state.stats.puts.saturating_add(1);
                    state.stats.multipart_puts = state.stats.multipart_puts.saturating_add(1);
                }
                SimObjectFaultOp::Get => {
                    state.stats.gets = state.stats.gets.saturating_add(1);
                }
                SimObjectFaultOp::GetRange => {
                    state.stats.range_gets = state.stats.range_gets.saturating_add(1);
                }
                SimObjectFaultOp::Head => {
                    state.stats.heads = state.stats.heads.saturating_add(1);
                }
                SimObjectFaultOp::List => {
                    state.stats.lists = state.stats.lists.saturating_add(1);
                }
                SimObjectFaultOp::Delete => {
                    state.stats.deletes = state.stats.deletes.saturating_add(1);
                }
            }

            let mut remove_queue = false;
            let forced = if let Some(queue) = state.forced_faults.get_mut(&op) {
                let fault = queue.pop_front();
                remove_queue = queue.is_empty();
                fault
            } else {
                None
            };
            if remove_queue {
                state.forced_faults.remove(&op);
            }
            if let Some(fault) = &forced {
                state.record_fault(fault);
            }
            (state.op_counter, forced)
        };

        if let Some(fault) = forced {
            return Err(fault);
        }

        let config = *lock(&self.config);
        let (roll_503, roll_timeout, roll_partial) = {
            let mut rng = lock(&self.rng);
            (
                unit_roll(&mut rng),
                unit_roll(&mut rng),
                unit_roll(&mut rng),
            )
        };

        let injected = if config.slowdown_503_prob > 0.0 && roll_503 < config.slowdown_503_prob {
            Some(ObjectStoreError::Throttled503 {
                path: path.to_string(),
            })
        } else if config.timeout_prob > 0.0 && roll_timeout < config.timeout_prob {
            Some(ObjectStoreError::Timeout {
                path: path.to_string(),
                elapsed_ms: 0,
            })
        } else if is_read
            && config.partial_read_prob > 0.0
            && roll_partial < config.partial_read_prob
        {
            Some(ObjectStoreError::PartialRead {
                path: path.to_string(),
                expected_len: 0,
                actual_len: 0,
            })
        } else {
            None
        };

        if let Some(fault) = injected {
            lock(&self.state).record_fault(&fault);
            return Err(fault);
        }

        Ok(op_seq)
    }

    fn apply_put(
        &self,
        op_seq: u64,
        path: String,
        data: Vec<u8>,
        mode: PutCasMode,
    ) -> Result<PutObjectResult, ObjectStoreError> {
        let lag = lock(&self.config).eventual_list_lag_ops;
        let mut state = lock(&self.state);
        match &mode {
            PutCasMode::Overwrite => {}
            PutCasMode::CreateOnly => {
                if state.entries.contains_key(&path) {
                    state.stats.cas_conflicts = state.stats.cas_conflicts.saturating_add(1);
                    return Err(ObjectStoreError::AlreadyExists { path });
                }
            }
            PutCasMode::IfMatch { e_tag } => {
                let matches = state
                    .entries
                    .get(&path)
                    .is_some_and(|entry| entry.e_tag == *e_tag);
                if !matches {
                    state.stats.cas_conflicts = state.stats.cas_conflicts.saturating_add(1);
                    return Err(ObjectStoreError::PreconditionFailed {
                        path,
                        expected_etag: e_tag.clone(),
                    });
                }
            }
        }

        let existing_visible_at = state.entries.get(&path).map(|entry| entry.list_visible_at);
        let version = state.next_version;
        state.next_version = state.next_version.saturating_add(1);
        let e_tag = compute_etag(&path, &data, version);
        let list_visible_at = match existing_visible_at {
            Some(visible_at) => visible_at,
            None if lag == 0 => 0,
            None => op_seq.saturating_add(lag),
        };
        let last_modified_unix_ms = self.clock.now_unix_ms();
        state.entries.insert(
            path,
            SimEntry {
                data,
                e_tag: e_tag.clone(),
                version,
                last_modified_unix_ms,
                list_visible_at,
            },
        );
        Ok(PutObjectResult {
            e_tag,
            version: Some(version.to_string()),
        })
    }
}

impl QuorixObjectStore for SimObjectStore {
    fn put_bytes<'a>(
        &'a self,
        path: &str,
        data: Vec<u8>,
        mode: PutCasMode,
    ) -> BoxFuture<'a, Result<PutObjectResult, ObjectStoreError>> {
        let path = path.to_string();
        Box::pin(async move {
            let key = normalize_sim_path(&path)?;
            let op_seq = self.begin_op(SimObjectFaultOp::Put, &path, false)?;
            self.apply_put(op_seq, key, data, mode)
        })
    }

    fn put_multipart<'a>(
        &'a self,
        path: &str,
        chunks: Vec<Vec<u8>>,
        mode: PutCasMode,
    ) -> BoxFuture<'a, Result<PutObjectResult, ObjectStoreError>> {
        let path = path.to_string();
        Box::pin(async move {
            let key = normalize_sim_path(&path)?;
            let op_seq = self.begin_op(SimObjectFaultOp::PutMultipart, &path, false)?;
            let total_len: usize = chunks.iter().map(Vec::len).sum();
            let mut combined = Vec::with_capacity(total_len);
            for chunk in chunks {
                combined.extend_from_slice(&chunk);
            }
            self.apply_put(op_seq, key, combined, mode)
        })
    }

    fn get_bytes<'a>(
        &'a self,
        path: &str,
    ) -> BoxFuture<'a, Result<(Vec<u8>, ObjectMeta), ObjectStoreError>> {
        let path = path.to_string();
        Box::pin(async move {
            let key = normalize_sim_path(&path)?;
            let _op_seq = self.begin_op(SimObjectFaultOp::Get, &path, true)?;
            let state = lock(&self.state);
            let entry = state
                .entries
                .get(&key)
                .ok_or_else(|| ObjectStoreError::NotFound { path: path.clone() })?;
            Ok((entry.data.clone(), meta_for(&key, entry)))
        })
    }

    fn get_range<'a>(
        &'a self,
        path: &str,
        range: Range<u64>,
    ) -> BoxFuture<'a, Result<Vec<u8>, ObjectStoreError>> {
        let path = path.to_string();
        Box::pin(async move {
            let key = normalize_sim_path(&path)?;
            let _op_seq = self.begin_op(SimObjectFaultOp::GetRange, &path, true)?;
            let state = lock(&self.state);
            let entry = state
                .entries
                .get(&key)
                .ok_or_else(|| ObjectStoreError::NotFound { path: path.clone() })?;
            let len = entry.data.len() as u64;
            if range.start >= range.end || range.start >= len {
                return Err(ObjectStoreError::InvalidRange {
                    path,
                    start: range.start,
                    end: range.end,
                    len,
                });
            }
            let end = range.end.min(len) as usize;
            let start = range.start as usize;
            Ok(entry.data[start..end].to_vec())
        })
    }

    fn head<'a>(&'a self, path: &str) -> BoxFuture<'a, Result<ObjectMeta, ObjectStoreError>> {
        let path = path.to_string();
        Box::pin(async move {
            let key = normalize_sim_path(&path)?;
            let _op_seq = self.begin_op(SimObjectFaultOp::Head, &path, false)?;
            let state = lock(&self.state);
            let entry = state
                .entries
                .get(&key)
                .ok_or_else(|| ObjectStoreError::NotFound { path: path.clone() })?;
            Ok(meta_for(&key, entry))
        })
    }

    fn list_prefix<'a>(
        &'a self,
        prefix: &str,
    ) -> BoxFuture<'a, Result<Vec<ObjectMeta>, ObjectStoreError>> {
        let prefix = prefix.to_string();
        Box::pin(async move {
            let normalized = normalize_sim_prefix(&prefix)?;
            let op_seq = self.begin_op(SimObjectFaultOp::List, &prefix, false)?;
            let state = lock(&self.state);
            let mut items = Vec::new();
            for (key, entry) in &state.entries {
                if entry.list_visible_at != 0 && entry.list_visible_at > op_seq {
                    continue;
                }
                if let Some(prefix_key) = &normalized {
                    let descendant = key
                        .strip_prefix(prefix_key.as_str())
                        .is_some_and(|rest| rest.starts_with('/'));
                    if !descendant {
                        continue;
                    }
                }
                items.push(meta_for(key, entry));
            }
            Ok(items)
        })
    }

    fn delete<'a>(&'a self, path: &str) -> BoxFuture<'a, Result<(), ObjectStoreError>> {
        let path = path.to_string();
        Box::pin(async move {
            let key = normalize_sim_path(&path)?;
            let _op_seq = self.begin_op(SimObjectFaultOp::Delete, &path, false)?;
            lock(&self.state).entries.remove(&key);
            Ok(())
        })
    }
}
