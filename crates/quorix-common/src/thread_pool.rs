//! Named, bounded CPU thread pools isolated from Tokio I/O workers.
//!
//! Quorix isolates CPU-heavy work into six OpenSearch-compatible pools (`search`, `write`, `merge`,
//! `get`, `auth`, `wasm`). Each pool uses a bounded `crossbeam_queue::ArrayQueue` with `Mutex`/`Condvar`
//! idle parking (0% CPU when idle), rejects excess tasks immediately without blocking the caller
//! with HTTP `429 rejected_execution_exception`, and exposes `_cat/thread_pool` telemetry.
//!
//! This module is 100% safe Rust (zero `unsafe`).

use std::fmt;
use std::num::NonZeroUsize;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::str::FromStr;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use crossbeam_queue::ArrayQueue;
use serde::{Deserialize, Serialize};

use crate::error::{QuorixError, QuorixResult};

/// Stack size for threads that parse or run requests, scripts, SQL, or aggregations.
/// Debug frames are several times larger than release frames; untouched stack pages
/// consume no physical memory on demand-paged operating systems.
pub const WORKER_THREAD_STACK_SIZE: usize = 32 * 1024 * 1024;

/// Upper bound on queue capacity to prevent absurd allocations or `ArrayQueue::new` lap overflow.
const MAX_QUEUE_CAPACITY: usize = 1 << 24;

type BoxedTask = Box<dyn FnOnce() + Send + 'static>;

/// OpenSearch-compatible isolated CPU thread pool identifiers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PoolKind {
    /// Query and aggregation execution pool (`search`).
    Search,
    /// Document indexing, analysis, and bulk write pool (`write`).
    Write,
    /// Background segment merge / compaction pool (`merge`).
    Merge,
    /// Single-document `GET` / `mget` execution pool (`get`).
    Get,
    /// Isolated authentication / token verification pool (`auth`).
    Auth,
    /// Sandboxed `wasmtime` plugin execution pool (`wasm`).
    Wasm,
}

impl PoolKind {
    /// All six pools in canonical `_cat/thread_pool` display order.
    pub const ALL: [Self; 6] = [
        Self::Search,
        Self::Write,
        Self::Merge,
        Self::Get,
        Self::Auth,
        Self::Wasm,
    ];

    /// Returns the canonical OpenSearch pool name (`"search"`, `"write"`, `"merge"`, `"get"`,
    /// `"auth"`, or `"wasm"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Search => "search",
            Self::Write => "write",
            Self::Merge => "merge",
            Self::Get => "get",
            Self::Auth => "auth",
            Self::Wasm => "wasm",
        }
    }
}

impl fmt::Display for PoolKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for PoolKind {
    type Err = QuorixError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "search" => Ok(Self::Search),
            "write" => Ok(Self::Write),
            "merge" => Ok(Self::Merge),
            "get" => Ok(Self::Get),
            "auth" => Ok(Self::Auth),
            "wasm" => Ok(Self::Wasm),
            other => Err(QuorixError::IllegalArgument {
                reason: format!(
                    "unknown thread pool kind [{other}]; expected one of [search, write, merge, get, auth, wasm]"
                ),
            }),
        }
    }
}

/// Sizing and bounded queue configuration for a single [`BoundedCpuPool`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PoolConfig {
    /// Number of dedicated OS worker threads (`>= 1`).
    pub threads: usize,
    /// Maximum number of queued tasks waiting for a worker (`1..=16_777_216`).
    pub queue_capacity: usize,
}

impl PoolConfig {
    /// Validates and constructs a [`PoolConfig`].
    pub fn new(threads: usize, queue_capacity: usize) -> QuorixResult<Self> {
        let cfg = Self {
            threads,
            queue_capacity,
        };
        cfg.validate("pool")?;
        Ok(cfg)
    }

    fn validate(self, pool_name: &str) -> QuorixResult<()> {
        if self.threads == 0 {
            return Err(QuorixError::IllegalArgument {
                reason: format!("thread pool [{pool_name}] must have at least 1 worker thread"),
            });
        }
        if self.queue_capacity == 0 {
            return Err(QuorixError::IllegalArgument {
                reason: format!("thread pool [{pool_name}] queue_capacity must be >= 1"),
            });
        }
        if self.queue_capacity > MAX_QUEUE_CAPACITY {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "thread pool [{pool_name}] queue_capacity {} exceeds maximum {MAX_QUEUE_CAPACITY}",
                    self.queue_capacity
                ),
            });
        }
        Ok(())
    }
}

/// Sizing configuration for all six pools managed by [`ThreadPoolRegistry`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ThreadPoolRegistryConfig {
    /// `search` pool sizing.
    pub search: PoolConfig,
    /// `write` pool sizing.
    pub write: PoolConfig,
    /// `merge` pool sizing.
    pub merge: PoolConfig,
    /// `get` pool sizing.
    pub get: PoolConfig,
    /// `auth` pool sizing.
    pub auth: PoolConfig,
    /// `wasm` pool sizing.
    pub wasm: PoolConfig,
}

impl ThreadPoolRegistryConfig {
    /// Computes OpenSearch-aligned default pool sizes for `cores` logical CPU cores.
    #[must_use]
    pub const fn default_for_cores(cores: usize) -> Self {
        let cores = if cores == 0 { 1 } else { cores };
        let merge_threads = clamp_usize(cores / 4, 1, 4);
        let auth_threads = clamp_usize(cores / 2, 1, 8);
        let wasm_threads = clamp_usize(cores / 2, 1, 8);

        Self {
            search: PoolConfig {
                threads: ((cores * 3) / 2) + 1,
                queue_capacity: 1_000,
            },
            write: PoolConfig {
                threads: cores,
                queue_capacity: 10_000,
            },
            merge: PoolConfig {
                threads: merge_threads,
                queue_capacity: 256,
            },
            get: PoolConfig {
                threads: cores,
                queue_capacity: 1_000,
            },
            auth: PoolConfig {
                threads: auth_threads,
                queue_capacity: 1_000,
            },
            wasm: PoolConfig {
                threads: wasm_threads,
                queue_capacity: 256,
            },
        }
    }

    /// Returns the configured [`PoolConfig`] for `kind`.
    #[must_use]
    pub const fn config_for(&self, kind: PoolKind) -> PoolConfig {
        match kind {
            PoolKind::Search => self.search,
            PoolKind::Write => self.write,
            PoolKind::Merge => self.merge,
            PoolKind::Get => self.get,
            PoolKind::Auth => self.auth,
            PoolKind::Wasm => self.wasm,
        }
    }

    /// Overrides the `search` pool configuration.
    #[must_use]
    pub const fn with_search(mut self, config: PoolConfig) -> Self {
        self.search = config;
        self
    }

    /// Overrides the `write` pool configuration.
    #[must_use]
    pub const fn with_write(mut self, config: PoolConfig) -> Self {
        self.write = config;
        self
    }

    /// Overrides the `merge` pool configuration.
    #[must_use]
    pub const fn with_merge(mut self, config: PoolConfig) -> Self {
        self.merge = config;
        self
    }

    /// Overrides the `get` pool configuration.
    #[must_use]
    pub const fn with_get(mut self, config: PoolConfig) -> Self {
        self.get = config;
        self
    }

    /// Overrides the `auth` pool configuration.
    #[must_use]
    pub const fn with_auth(mut self, config: PoolConfig) -> Self {
        self.auth = config;
        self
    }

    /// Overrides the `wasm` pool configuration.
    #[must_use]
    pub const fn with_wasm(mut self, config: PoolConfig) -> Self {
        self.wasm = config;
        self
    }
}

impl Default for ThreadPoolRegistryConfig {
    fn default() -> Self {
        let cores = thread::available_parallelism()
            .map(NonZeroUsize::get)
            .unwrap_or(1);
        Self::default_for_cores(cores)
    }
}

#[inline]
const fn clamp_usize(value: usize, min: usize, max: usize) -> usize {
    if value < min {
        min
    } else if value > max {
        max
    } else {
        value
    }
}

/// Point-in-time telemetry snapshot for a single pool, formatted for `_cat/thread_pool`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PoolStats {
    /// Canonical pool name (`"search"`, `"write"`, `"merge"`, `"get"`, `"auth"`, `"wasm"`).
    pub name: String,
    /// Configured worker thread count.
    pub threads: usize,
    /// Number of tasks currently executing on worker threads.
    pub active: usize,
    /// Number of tasks currently waiting in the bounded queue.
    pub queue: usize,
    /// Maximum bounded queue capacity.
    pub queue_capacity: usize,
    /// Cumulative number of tasks rejected with `429 rejected_execution_exception`.
    pub rejected: u64,
    /// Cumulative number of tasks that finished executing (including panicked tasks).
    pub completed: u64,
}

impl PoolStats {
    /// Formats this snapshot as a single aligned `_cat/thread_pool` table row.
    #[must_use]
    pub fn format_cat_row(&self) -> String {
        format!(
            "{:<10} {:>7} {:>6} {:>6} {:>10} {:>9} {:>10}",
            self.name,
            self.threads,
            self.active,
            self.queue,
            self.queue_capacity,
            self.rejected,
            self.completed,
        )
    }
}

impl fmt::Display for PoolStats {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.format_cat_row())
    }
}

struct TaskState<T> {
    slot: Mutex<Option<QuorixResult<T>>>,
    ready: Condvar,
}

/// Completion handle returned by [`BoundedCpuPool::try_execute`].
pub struct TaskHandle<T> {
    state: Arc<TaskState<T>>,
}

impl<T> fmt::Debug for TaskHandle<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TaskHandle")
            .field("finished", &self.is_finished())
            .finish()
    }
}

impl<T> TaskHandle<T> {
    /// Returns `true` if the worker has completed the task and stored its result.
    #[must_use]
    pub fn is_finished(&self) -> bool {
        self.state
            .slot
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .is_some()
    }

    /// Takes the task result without blocking if it has already completed.
    pub fn try_take(&mut self) -> Option<QuorixResult<T>> {
        self.state
            .slot
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take()
    }

    /// Blocks until the task finishes and returns its result (or panic-isolation error).
    pub fn wait(self) -> QuorixResult<T> {
        let mut guard = self
            .state
            .slot
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        loop {
            if let Some(result) = guard.take() {
                return result;
            }
            guard = self
                .state
                .ready
                .wait(guard)
                .unwrap_or_else(PoisonError::into_inner);
        }
    }

    /// Waits up to `timeout` for the task to finish, returning `Err(self)` on timeout.
    pub fn wait_timeout(self, timeout: Duration) -> Result<QuorixResult<T>, Self> {
        let deadline = Instant::now() + timeout;
        let mut guard = self
            .state
            .slot
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        loop {
            if let Some(result) = guard.take() {
                return Ok(result);
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                drop(guard);
                return Err(self);
            }
            let (next_guard, _) = self
                .state
                .ready
                .wait_timeout(guard, remaining)
                .unwrap_or_else(PoisonError::into_inner);
            guard = next_guard;
        }
    }
}

struct WakeState {
    shutdown: bool,
    pending_signals: u64,
}

struct PoolShared {
    kind: PoolKind,
    threads: usize,
    queue: ArrayQueue<BoxedTask>,
    wake_lock: Mutex<WakeState>,
    wake_cv: Condvar,
    active: AtomicUsize,
    rejected: AtomicU64,
    completed: AtomicU64,
}

struct ActiveGuard<'a> {
    shared: &'a PoolShared,
}

impl Drop for ActiveGuard<'_> {
    fn drop(&mut self) {
        self.shared.completed.fetch_add(1, Ordering::Release);
        self.shared.active.fetch_sub(1, Ordering::AcqRel);
    }
}

fn run_task(shared: &PoolShared, task: BoxedTask) {
    shared.active.fetch_add(1, Ordering::AcqRel);
    let _guard = ActiveGuard { shared };
    let _ = catch_unwind(AssertUnwindSafe(task));
}

fn worker_loop(shared: &PoolShared) {
    loop {
        if let Some(task) = shared.queue.pop() {
            run_task(shared, task);
            // Under continuous ingest workers rarely park, so serve a rate-limited trim request
            // between tasks before thread-local allocator heaps accumulate dead pages.
            if crate::memory_trim::pressure_active() && crate::memory_trim::collect_requested() {
                crate::memory_trim::run_requested_collect();
            }
            continue;
        }

        let mut state = shared
            .wake_lock
            .lock()
            .unwrap_or_else(PoisonError::into_inner);

        if let Some(task) = shared.queue.pop() {
            drop(state);
            run_task(shared, task);
            continue;
        }

        if state.shutdown {
            break;
        }

        // Idle with an empty queue: serve a pending allocator trim request on this thread before
        // parking. The epoch is read under `wake_lock`, which `BoundedCpuPool::wake_for_trim`
        // also holds while signalling, so a request cannot slip between this check and the wait.
        if crate::memory_trim::collect_requested() {
            drop(state);
            crate::memory_trim::run_requested_collect();
            continue;
        }

        let seen = state.pending_signals;
        while state.pending_signals == seen && !state.shutdown {
            state = shared
                .wake_cv
                .wait(state)
                .unwrap_or_else(PoisonError::into_inner);
        }
    }
}

/// Fixed-size named OS thread pool backed by a bounded lock-free [`ArrayQueue`].
///
/// Workers park on a `Condvar` when idle (0% CPU) and drain all accepted tasks before exiting on
/// `Drop`. Calling [`Self::try_spawn`] or [`Self::try_execute`] when the queue is full never
/// blocks the caller and immediately returns `429` [`QuorixError::RejectedExecution`].
///
/// # Examples
/// ```
/// use quorix_common::{BoundedCpuPool, PoolConfig, PoolKind};
///
/// let pool = BoundedCpuPool::new(PoolKind::Search, PoolConfig::new(1, 4).expect("valid config"))
///     .expect("spawn pool");
/// let handle = pool.try_execute(|| 6 * 7).expect("enqueue task");
/// assert_eq!(handle.wait().expect("task ok"), 42);
/// assert_eq!(pool.stats().completed, 1);
/// ```
pub struct BoundedCpuPool {
    shared: Arc<PoolShared>,
    config: PoolConfig,
    workers: Vec<JoinHandle<()>>,
}

impl fmt::Debug for BoundedCpuPool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BoundedCpuPool")
            .field("kind", &self.shared.kind)
            .field("stats", &self.stats())
            .finish()
    }
}

impl BoundedCpuPool {
    /// Spawns a new [`BoundedCpuPool`] with worker threads named `quorix-<kind>-<idx>`.
    pub fn new(kind: PoolKind, config: PoolConfig) -> QuorixResult<Self> {
        config.validate(kind.as_str())?;

        let shared = Arc::new(PoolShared {
            kind,
            threads: config.threads,
            queue: ArrayQueue::new(config.queue_capacity),
            wake_lock: Mutex::new(WakeState {
                shutdown: false,
                pending_signals: 0,
            }),
            wake_cv: Condvar::new(),
            active: AtomicUsize::new(0),
            rejected: AtomicU64::new(0),
            completed: AtomicU64::new(0),
        });

        let mut workers = Vec::with_capacity(config.threads);
        for idx in 0..config.threads {
            let thread_name = format!("quorix-{}-{idx}", kind.as_str());
            let worker_shared = Arc::clone(&shared);
            let spawned = thread::Builder::new()
                .name(thread_name.clone())
                .stack_size(WORKER_THREAD_STACK_SIZE)
                .spawn(move || worker_loop(&worker_shared));

            match spawned {
                Ok(handle) => workers.push(handle),
                Err(io_err) => {
                    shutdown_and_join(&shared, &mut workers);
                    return Err(QuorixError::Internal {
                        reason: format!("failed to spawn worker thread [{thread_name}]: {io_err}"),
                        caused_by: None,
                    });
                }
            }
        }

        Ok(Self {
            shared,
            config,
            workers,
        })
    }

    /// Returns this pool's [`PoolKind`].
    #[must_use]
    pub fn kind(&self) -> PoolKind {
        self.shared.kind
    }

    /// Returns this pool's canonical OpenSearch name.
    #[must_use]
    pub fn name(&self) -> &'static str {
        self.shared.kind.as_str()
    }

    /// Returns this pool's sizing configuration.
    #[must_use]
    pub const fn config(&self) -> PoolConfig {
        self.config
    }

    /// Returns a point-in-time [`PoolStats`] snapshot suitable for `_cat/thread_pool`.
    #[must_use]
    pub fn stats(&self) -> PoolStats {
        PoolStats {
            name: self.shared.kind.as_str().to_owned(),
            threads: self.shared.threads,
            active: self.shared.active.load(Ordering::Acquire),
            queue: self.shared.queue.len(),
            queue_capacity: self.shared.queue.capacity(),
            rejected: self.shared.rejected.load(Ordering::Relaxed),
            completed: self.shared.completed.load(Ordering::Acquire),
        }
    }

    /// Counts a task that ran on the thread of its caller instead of a worker of the pool.
    pub fn note_inline(&self) {
        self.shared.completed.fetch_add(1, Ordering::Relaxed);
    }

    /// Attempts to enqueue a fire-and-forget task without blocking the caller.
    ///
    /// Immediately rejects with HTTP `429 rejected_execution_exception` if the bounded queue
    /// is full.
    pub fn try_spawn<F>(&self, task: F) -> QuorixResult<()>
    where
        F: FnOnce() + Send + 'static,
    {
        self.enqueue(Box::new(task))
    }

    /// Attempts to enqueue a task returning a [`TaskHandle<T>`] without blocking the caller.
    ///
    /// If the task panics on a worker thread, [`TaskHandle::wait`] returns
    /// `Err(QuorixError::Internal { .. })` instead of hanging and the worker remains healthy.
    pub fn try_execute<T, F>(&self, task: F) -> QuorixResult<TaskHandle<T>>
    where
        T: Send + 'static,
        F: FnOnce() -> T + Send + 'static,
    {
        let pool_name = self.shared.kind.as_str();
        let state = Arc::new(TaskState {
            slot: Mutex::new(None),
            ready: Condvar::new(),
        });
        let worker_state = Arc::clone(&state);

        self.enqueue(Box::new(move || {
            let outcome = match catch_unwind(AssertUnwindSafe(task)) {
                Ok(value) => Ok(value),
                Err(_) => Err(QuorixError::Internal {
                    reason: format!("task panicked on CPU pool [{pool_name}]"),
                    caused_by: None,
                }),
            };
            let mut guard = worker_state
                .slot
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            *guard = Some(outcome);
            worker_state.ready.notify_all();
        }))?;

        Ok(TaskHandle { state })
    }

    /// Wakes every parked worker once so it can serve a pending
    /// [`crate::memory_trim::request_collect`] on its own thread. Workers with queued tasks keep
    /// running them first; the wake is a no-op for workers that already collected.
    pub fn wake_for_trim(&self) {
        let mut state = self
            .shared
            .wake_lock
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        state.pending_signals = state.pending_signals.wrapping_add(1);
        self.shared.wake_cv.notify_all();
    }

    fn enqueue(&self, task: BoxedTask) -> QuorixResult<()> {
        if self.shared.queue.push(task).is_err() {
            let rejected = self.shared.rejected.fetch_add(1, Ordering::Relaxed) + 1;
            let active = self.shared.active.load(Ordering::Acquire);
            let queue_len = self.shared.queue.len();
            let queue_capacity = self.shared.queue.capacity();
            let pool_name = self.shared.kind.as_str();
            return Err(QuorixError::RejectedExecution {
                reason: format!(
                    "rejected execution of {pool_name} operation on [quorix-{pool_name}] \
                     [active tasks = {active}, queue capacity = {queue_capacity}, queue = {queue_len}, \
                     threads = {}, rejected = {rejected}]",
                    self.shared.threads
                ),
            });
        }

        // Hold `wake_lock` while notifying so back-to-back pushes reliably wake distinct waiters.
        let mut state = self
            .shared
            .wake_lock
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        state.pending_signals = state.pending_signals.wrapping_add(1);
        self.shared.wake_cv.notify_one();
        drop(state);

        Ok(())
    }
}

impl Drop for BoundedCpuPool {
    fn drop(&mut self) {
        shutdown_and_join(&self.shared, &mut self.workers);
    }
}

fn shutdown_and_join(shared: &PoolShared, workers: &mut Vec<JoinHandle<()>>) {
    let mut state = shared
        .wake_lock
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    state.shutdown = true;
    shared.wake_cv.notify_all();
    drop(state);

    for handle in workers.drain(..) {
        let _ = handle.join();
    }
}

/// Registry owning all six isolated OpenSearch-compatible CPU thread pools.
#[derive(Debug)]
pub struct ThreadPoolRegistry {
    search: BoundedCpuPool,
    write: BoundedCpuPool,
    merge: BoundedCpuPool,
    get: BoundedCpuPool,
    auth: BoundedCpuPool,
    wasm: BoundedCpuPool,
}

impl ThreadPoolRegistry {
    /// Spawns all six bounded pools according to `config`.
    pub fn new(config: ThreadPoolRegistryConfig) -> QuorixResult<Self> {
        Ok(Self {
            search: BoundedCpuPool::new(PoolKind::Search, config.search)?,
            write: BoundedCpuPool::new(PoolKind::Write, config.write)?,
            merge: BoundedCpuPool::new(PoolKind::Merge, config.merge)?,
            get: BoundedCpuPool::new(PoolKind::Get, config.get)?,
            auth: BoundedCpuPool::new(PoolKind::Auth, config.auth)?,
            wasm: BoundedCpuPool::new(PoolKind::Wasm, config.wasm)?,
        })
    }

    /// Spawns all six pools using [`ThreadPoolRegistryConfig::default_for_cores`].
    pub fn with_default_for_cores(cores: usize) -> QuorixResult<Self> {
        Self::new(ThreadPoolRegistryConfig::default_for_cores(cores))
    }

    /// Returns a reference to the bounded pool for `kind`.
    #[must_use]
    pub const fn pool(&self, kind: PoolKind) -> &BoundedCpuPool {
        match kind {
            PoolKind::Search => &self.search,
            PoolKind::Write => &self.write,
            PoolKind::Merge => &self.merge,
            PoolKind::Get => &self.get,
            PoolKind::Auth => &self.auth,
            PoolKind::Wasm => &self.wasm,
        }
    }

    /// Wakes the parked workers of every pool so each serves a pending allocator trim request.
    pub fn wake_for_trim(&self) {
        for kind in PoolKind::ALL {
            self.pool(kind).wake_for_trim();
        }
    }

    /// Returns telemetry snapshots for all six pools in canonical [`PoolKind::ALL`] order.
    #[must_use]
    pub fn stats(&self) -> Vec<PoolStats> {
        PoolKind::ALL
            .into_iter()
            .map(|kind| self.pool(kind).stats())
            .collect()
    }

    /// Formats all six pool snapshots as an aligned `_cat/thread_pool` text table.
    #[must_use]
    pub fn format_cat_table(&self) -> String {
        let mut lines = Vec::with_capacity(PoolKind::ALL.len() + 1);
        lines.push("name       threads active  queue queue_size  rejected  completed".to_owned());
        for stat in self.stats() {
            lines.push(stat.format_cat_row());
        }
        lines.join("\n")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Statistics after `completed` tasks: a worker counts a task after it hands out the result.
    fn settled(pool: &BoundedCpuPool, completed: u64) -> PoolStats {
        loop {
            let stats = pool.stats();
            if stats.active == 0 && stats.completed >= completed {
                return stats;
            }
            thread::yield_now();
        }
    }

    #[test]
    fn pool_kind_and_config_validation() {
        let expected = [
            (PoolKind::Search, "search"),
            (PoolKind::Write, "write"),
            (PoolKind::Merge, "merge"),
            (PoolKind::Get, "get"),
            (PoolKind::Auth, "auth"),
            (PoolKind::Wasm, "wasm"),
        ];
        for (kind, name) in expected {
            assert_eq!(kind.as_str(), name);
            assert_eq!(kind.to_string(), name);
            assert_eq!(PoolKind::from_str(name).expect("parse kind"), kind);
            let encoded = serde_json::to_string(&kind).expect("serialize kind");
            assert_eq!(encoded, format!("\"{name}\""));
            let decoded: PoolKind = serde_json::from_str(&encoded).expect("deserialize kind");
            assert_eq!(decoded, kind);
        }
        assert!(matches!(
            PoolKind::from_str("invalid_pool"),
            Err(QuorixError::IllegalArgument { .. })
        ));

        assert!(matches!(
            PoolConfig::new(0, 8),
            Err(QuorixError::IllegalArgument { .. })
        ));
        assert!(matches!(
            PoolConfig::new(1, 0),
            Err(QuorixError::IllegalArgument { .. })
        ));
        assert!(matches!(
            PoolConfig::new(1, MAX_QUEUE_CAPACITY + 1),
            Err(QuorixError::IllegalArgument { .. })
        ));

        let c0 = ThreadPoolRegistryConfig::default_for_cores(0);
        assert_eq!(c0.search.threads, 2);
        assert_eq!(c0.write.threads, 1);
        assert_eq!(c0.merge.threads, 1);
        assert_eq!(c0.get.threads, 1);
        assert_eq!(c0.auth.threads, 1);
        assert_eq!(c0.wasm.threads, 1);

        let c64 = ThreadPoolRegistryConfig::default_for_cores(64);
        assert_eq!(c64.search.threads, 97);
        assert_eq!(c64.write.threads, 64);
        assert_eq!(c64.merge.threads, 4);
        assert_eq!(c64.get.threads, 64);
        assert_eq!(c64.auth.threads, 8);
        assert_eq!(c64.wasm.threads, 8);

        let custom = PoolConfig::new(2, 16).expect("valid custom");
        let overridden = ThreadPoolRegistryConfig::default_for_cores(4)
            .with_search(custom)
            .with_write(custom)
            .with_merge(custom)
            .with_get(custom)
            .with_auth(custom)
            .with_wasm(custom);
        for kind in PoolKind::ALL {
            assert_eq!(overridden.config_for(kind), custom);
        }
    }

    #[test]
    fn miri_safe_single_worker_naming_execution_and_shutdown() {
        let pool = BoundedCpuPool::new(PoolKind::Search, PoolConfig::new(1, 2).expect("config"))
            .expect("spawn search pool");
        assert_eq!(pool.kind(), PoolKind::Search);
        assert_eq!(pool.name(), "search");

        let handle = pool
            .try_execute(|| {
                let name = thread::current().name().unwrap_or_default().to_owned();
                (name, 21usize * 2)
            })
            .expect("enqueue");
        let (worker_name, value) = handle.wait().expect("result");
        assert_eq!(worker_name, "quorix-search-0");
        assert_eq!(value, 42);

        let stats = settled(&pool, 1);
        assert_eq!(stats.name, "search");
        assert_eq!(stats.threads, 1);
        assert_eq!(stats.active, 0);
        assert_eq!(stats.queue, 0);
        assert_eq!(stats.queue_capacity, 2);
        assert_eq!(stats.rejected, 0);
        assert_eq!(stats.completed, 1);
        assert!(!stats.to_string().is_empty());
        assert!(!format!("{pool:?}").is_empty());
    }

    #[test]
    fn inline_tasks_count_as_completed() {
        let pool = BoundedCpuPool::new(PoolKind::Get, PoolConfig::new(1, 2).expect("config"))
            .expect("spawn get pool");
        pool.note_inline();
        pool.note_inline();
        assert_eq!(pool.stats().completed, 2);
    }

    #[cfg(not(miri))]
    #[test]
    fn write_pool_saturation_immediately_rejects_with_429() {
        use std::sync::Barrier;

        let pool = BoundedCpuPool::new(PoolKind::Write, PoolConfig::new(2, 2).expect("config"))
            .expect("spawn write pool");
        let started = Arc::new(Barrier::new(3));
        let release = Arc::new(Barrier::new(3));

        let mut blocker_handles = Vec::new();
        for _ in 0..2 {
            let s = Arc::clone(&started);
            let r = Arc::clone(&release);
            blocker_handles.push(
                pool.try_execute(move || {
                    s.wait();
                    r.wait();
                })
                .expect("enqueue blocker"),
            );
        }

        // Wait deterministically until both workers are executing inside the barrier.
        started.wait();
        let active_stats = pool.stats();
        assert_eq!(active_stats.active, 2);

        // Fill both bounded queue slots while workers remain blocked.
        let mut queued_handles = Vec::new();
        for i in 0..2usize {
            queued_handles.push(pool.try_execute(move || i + 100).expect("enqueue queued"));
        }
        assert_eq!(pool.stats().queue, 2);

        // Excess try_spawn and try_execute must immediately fail with HTTP 429.
        let err_spawn = pool
            .try_spawn(|| {})
            .expect_err("saturated write try_spawn must reject");
        assert_eq!(err_spawn.status_code(), 429);
        assert_eq!(err_spawn.error_type(), "rejected_execution_exception");
        let spawn_msg = err_spawn.to_string();
        assert!(
            spawn_msg.contains("write"),
            "missing pool name: {spawn_msg}"
        );
        assert!(
            spawn_msg.contains("queue capacity = 2"),
            "missing capacity: {spawn_msg}"
        );
        assert!(
            spawn_msg.contains("active tasks = 2"),
            "missing active count: {spawn_msg}"
        );
        assert!(
            spawn_msg.contains("rejected = 1"),
            "missing rejected count: {spawn_msg}"
        );

        let err_exec = pool
            .try_execute(|| 999usize)
            .expect_err("saturated write try_execute must reject");
        assert_eq!(err_exec.status_code(), 429);
        assert_eq!(err_exec.error_type(), "rejected_execution_exception");
        assert!(err_exec.to_string().contains("rejected = 2"));

        release.wait();
        for h in blocker_handles {
            h.wait().expect("blocker completed");
        }
        let queued_results: Vec<usize> = queued_handles
            .into_iter()
            .map(|h| h.wait().expect("queued completed"))
            .collect();
        assert_eq!(queued_results, vec![100, 101]);

        let final_stats = settled(&pool, 4);
        assert_eq!(final_stats.active, 0);
        assert_eq!(final_stats.queue, 0);
        assert_eq!(final_stats.rejected, 2);
        assert_eq!(final_stats.completed, 4);
    }

    #[cfg(not(miri))]
    #[test]
    fn registry_search_saturation_isolates_other_pools_and_formats_cat_table() {
        use std::sync::Barrier;

        let tiny = PoolConfig::new(1, 1).expect("tiny");
        let config = ThreadPoolRegistryConfig::default_for_cores(1)
            .with_search(tiny)
            .with_write(tiny)
            .with_merge(tiny)
            .with_get(tiny)
            .with_auth(tiny)
            .with_wasm(tiny);
        let registry = ThreadPoolRegistry::new(config).expect("spawn registry");

        let started = Arc::new(Barrier::new(2));
        let release = Arc::new(Barrier::new(2));
        let s = Arc::clone(&started);
        let r = Arc::clone(&release);

        let blocker = registry
            .pool(PoolKind::Search)
            .try_execute(move || {
                s.wait();
                r.wait();
            })
            .expect("enqueue search blocker");
        started.wait();

        let queued = registry
            .pool(PoolKind::Search)
            .try_execute(|| 7usize)
            .expect("fill search queue");
        let rejected = registry
            .pool(PoolKind::Search)
            .try_execute(|| 8usize)
            .expect_err("reject excess search");
        assert_eq!(rejected.status_code(), 429);
        assert_eq!(rejected.error_type(), "rejected_execution_exception");
        assert!(rejected.to_string().contains("search"));

        // `write` and `get` pools remain completely unaffected by `search` saturation.
        let write_res = registry
            .pool(PoolKind::Write)
            .try_execute(|| "ok-write")
            .expect("enqueue write")
            .wait()
            .expect("write task ok");
        let get_res = registry
            .pool(PoolKind::Get)
            .try_execute(|| "ok-get")
            .expect("enqueue get")
            .wait()
            .expect("get task ok");
        assert_eq!(write_res, "ok-write");
        assert_eq!(get_res, "ok-get");

        release.wait();
        blocker.wait().expect("search blocker finished");
        assert_eq!(queued.wait().expect("queued finished"), 7);

        settled(registry.pool(PoolKind::Search), 2);
        settled(registry.pool(PoolKind::Write), 1);
        settled(registry.pool(PoolKind::Get), 1);
        let stats = registry.stats();
        assert_eq!(stats.len(), 6);
        assert_eq!(stats[0].name, "search");
        assert_eq!(stats[0].rejected, 1);
        assert_eq!(stats[0].completed, 2);
        assert_eq!(stats[1].name, "write");
        assert_eq!(stats[1].completed, 1);
        assert_eq!(stats[3].name, "get");
        assert_eq!(stats[3].completed, 1);

        let cat_table = registry.format_cat_table();
        let lines: Vec<&str> = cat_table.lines().collect();
        assert_eq!(lines.len(), 7);
        assert!(lines[0].contains("queue_size"));
        assert!(lines[1].starts_with("search"));
        assert!(lines[2].starts_with("write"));
        assert!(lines[3].starts_with("merge"));
        assert!(lines[4].starts_with("get"));
        assert!(lines[5].starts_with("auth"));
        assert!(lines[6].starts_with("wasm"));
    }

    #[cfg(not(miri))]
    #[test]
    fn worker_panic_is_isolated_and_wait_timeout_works() {
        use std::sync::Barrier;

        let pool = BoundedCpuPool::new(PoolKind::Auth, PoolConfig::new(1, 2).expect("config"))
            .expect("spawn auth pool");

        let panic_handle = pool
            .try_execute(|| -> usize {
                panic!("boom in auth task");
            })
            .expect("enqueue panicking task");
        let panic_err = panic_handle.wait().expect_err("panic converted to error");
        assert_eq!(panic_err.status_code(), 500);
        assert!(panic_err.to_string().contains("auth"));

        // Worker thread must stay alive and complete subsequent tasks.
        let recovered = pool
            .try_execute(|| 123u32)
            .expect("enqueue recovery task")
            .wait()
            .expect("recovery ok");
        assert_eq!(recovered, 123);

        // Exercise `wait_timeout` returning Err(self) before completion, then succeeding.
        let release = Arc::new(Barrier::new(2));
        let r = Arc::clone(&release);
        let delayed = pool
            .try_execute(move || {
                r.wait();
                55u32
            })
            .expect("enqueue delayed");
        let delayed = delayed
            .wait_timeout(Duration::from_millis(2))
            .expect_err("should time out while barrier held");
        assert!(!delayed.is_finished());
        release.wait();
        let delayed = delayed
            .wait_timeout(Duration::from_secs(60))
            .expect("should finish after barrier release");
        assert_eq!(delayed, Ok(55));

        let mut take_handle = pool.try_execute(|| 88u32).expect("enqueue take task");
        let took = loop {
            if let Some(res) = take_handle.try_take() {
                break res;
            }
            thread::yield_now();
        };
        assert_eq!(took, Ok(88));
        assert!(take_handle.try_take().is_none());

        let stats = settled(&pool, 4);
        assert_eq!(stats.active, 0);
        assert_eq!(stats.queue, 0);
        assert_eq!(stats.completed, 4);
    }

    #[cfg(not(miri))]
    #[test]
    fn concurrent_producers_conserve_completed_plus_rejected() {
        let pool = Arc::new(
            BoundedCpuPool::new(PoolKind::Merge, PoolConfig::new(2, 8).expect("config"))
                .expect("spawn merge pool"),
        );

        let producers = 4usize;
        let per_producer = 200usize;
        let local_rejected = Arc::new(AtomicU64::new(0));
        let local_accepted = Arc::new(AtomicU64::new(0));

        let mut joiners = Vec::new();
        for _ in 0..producers {
            let p = Arc::clone(&pool);
            let rej = Arc::clone(&local_rejected);
            let acc = Arc::clone(&local_accepted);
            joiners.push(thread::spawn(move || {
                for i in 0..per_producer {
                    match p.try_spawn(move || {
                        let _ = std::hint::black_box(i.wrapping_mul(31));
                    }) {
                        Ok(()) => {
                            acc.fetch_add(1, Ordering::Relaxed);
                        }
                        Err(QuorixError::RejectedExecution { .. }) => {
                            rej.fetch_add(1, Ordering::Relaxed);
                        }
                        Err(other) => panic!("unexpected error: {other}"),
                    }
                }
            }));
        }

        for j in joiners {
            j.join().expect("producer finished");
        }

        let accepted = local_accepted.load(Ordering::Relaxed);
        let rejected = local_rejected.load(Ordering::Relaxed);
        let total = (producers * per_producer) as u64;
        assert_eq!(accepted + rejected, total);

        let before_drop_rejected = pool.stats().rejected;
        assert_eq!(before_drop_rejected, rejected);

        let shared = Arc::clone(&pool.shared);
        drop(pool);
        assert_eq!(shared.active.load(Ordering::Acquire), 0);
        assert_eq!(shared.queue.len(), 0);
        assert_eq!(shared.completed.load(Ordering::Relaxed), accepted);
        assert_eq!(
            shared.completed.load(Ordering::Relaxed) + shared.rejected.load(Ordering::Relaxed),
            total
        );
    }

    #[test]
    fn idle_workers_serve_a_trim_request_once_each() {
        use std::collections::HashMap;
        use std::thread::ThreadId;

        // Other tests share the process: count only the threads of this pool.
        static SERVED: Mutex<Option<HashMap<ThreadId, usize>>> = Mutex::new(None);
        static SERVED_CV: Condvar = Condvar::new();
        fn count_collect() {
            let mut served = SERVED.lock().unwrap_or_else(PoisonError::into_inner);
            *served
                .get_or_insert_with(HashMap::new)
                .entry(thread::current().id())
                .or_insert(0) += 1;
            SERVED_CV.notify_all();
        }
        if !crate::memory_trim::install_collector(count_collect) {
            // Another test in this binary owns the process-wide collector.
            return;
        }
        let pool = BoundedCpuPool::new(PoolKind::Write, PoolConfig::new(3, 8).expect("config"))
            .expect("pool");
        // A thread serves only requests made after its first look at the epoch: let all three look.
        let all_running = Arc::new(std::sync::Barrier::new(3));
        let looks: Vec<_> = (0..3)
            .map(|_| {
                let all_running = Arc::clone(&all_running);
                pool.try_execute(move || {
                    all_running.wait();
                    (
                        thread::current().id(),
                        crate::memory_trim::collect_requested(),
                    )
                })
                .expect("enqueue")
            })
            .collect();
        let mut workers = Vec::new();
        for look in looks {
            let (id, requested) = look.wait().expect("look task");
            assert!(!requested);
            workers.push(id);
        }
        crate::memory_trim::request_collect().expect("collector installed");
        pool.wake_for_trim();

        // The guard only protects against a hang.
        let served = SERVED.lock().unwrap_or_else(PoisonError::into_inner);
        let (served, wait) = SERVED_CV
            .wait_timeout_while(served, Duration::from_secs(60), |served| {
                let served = served.as_ref();
                !workers
                    .iter()
                    .all(|id| served.is_some_and(|m| m.contains_key(id)))
            })
            .unwrap_or_else(PoisonError::into_inner);
        assert!(!wait.timed_out());
        let served = served.as_ref().expect("recorded");
        for id in &workers {
            assert_eq!(served[id], 1);
        }
    }
}
