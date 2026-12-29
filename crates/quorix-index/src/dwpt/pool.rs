//! `DwptPool`, per-thread buffer checkout/checkin, 80% auto-flush controller, and NRT `refresh()`.

/// Longest `_id` OpenSearch accepts, in UTF-8 bytes.
const MAX_DOC_ID_BYTES: usize = 512;

use std::cell::Cell;
use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, Weak};

use quorix_analysis::{Analyzer, AnalyzerRegistry};
use quorix_common::{
    FieldId, MemoryBudget, OsRng, PrimaryTerm, QuorixClock, QuorixError, QuorixResult, QuorixRng,
    SegmentUlid, SeqNo, ShardId, SystemClock,
};
use quorix_storage::{AlignedBufPool, StorageIo};

use crate::dwpt::buffer::{DwptBuffer, DwptDocument, TextFieldOptions};
use crate::dwpt::flush::{DwptFlushSink, FlushedSegmentInfo, QsegFlushSink};
use crate::dwpt::version_map::{
    ConcurrencyCheck, DEFAULT_VERSION_MAP_SHARDS, DeleteOpResult, DocOpType, IndexResultKind,
    LiveVersionEntry, LiveVersionMap, Presence,
};
use crate::id_index::{DEFAULT_DOC_LOCK_STRIPES, DocIdLockTable, FlakeId, FlakeIdGenerator};
use crate::qseg::MAX_QSEG_DOC_COUNT;

/// Default auto-flush threshold ratio (`80%` of `indexing_buffer_bytes`).
pub const DEFAULT_FLUSH_THRESHOLD_RATIO: f64 = 0.80;

/// Default upper bound on active per-thread DWPT buffers when not overridden.
pub const DEFAULT_MAX_ACTIVE_DWPTS: usize = 8;

/// Smallest DWPT buffer a soft node-budget flush (`>= flush_threshold`) may seal (`256 KiB`).
const NODE_FLUSH_MIN_BYTES: usize = 256 * 1024;

/// Smallest DWPT buffer a hard node-budget flush (`>= limit`) may seal (`64 KiB`), so many small
/// indices written together still flush instead of exceeding the node limit while avoiding
/// one-document segments.
const NODE_HARD_FLUSH_MIN_BYTES: usize = 64 * 1024;

/// Minimum `write_gen` gap before a quiet pool stops raising the node-wide largest-pool target,
/// preventing an idle large pool from blocking active small pools from draining the budget.
const IDLE_POOL_GEN_WINDOW: u64 = 4_096;

/// Maximum documents indexed during one DWPT checkout inside [`DwptBatch`].
const BATCH_MAX_DOCS: usize = 64;

/// Maximum buffered byte growth during one DWPT checkout inside [`DwptBatch`].
const BATCH_MAX_DELTA_BYTES: usize = 4 * 1024 * 1024;

/// Local byte growth threshold before flushing accounting to shared atomics inside [`DwptBatch`].
const BATCH_COMMIT_DELTA_BYTES: usize = 1024 * 1024;

/// Default timeout a writer waits when the shared node write budget is at its hard limit before
/// rejecting with `429 rejected_execution_exception`.
const DEFAULT_NODE_WAIT_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(30);

/// Maximum concurrent cooperative node-budget flushes when not overridden.
const DEFAULT_MAX_NODE_FLUSHES: usize = 2;

static NEXT_POOL_ID: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NodeFlushDecision {
    None,
    Flush,
    FlushLargest,
    WaitForRoom,
}

#[derive(Debug, Default)]
struct NodeBudgetPools {
    /// Per-pool `(active_bytes, last_write_gen)` used to pick the largest active pools first.
    active: HashMap<u64, (usize, u64)>,
    /// Weak handles to registered pools so a small or new pool can flush the globally largest
    /// idle pool itself when the node is over its hard limit with no flush in flight.
    flushers: HashMap<u64, Weak<DwptPool>>,
}

/// RAII permit bounding concurrent cooperative and memory-pressure flushes across a node.
#[must_use]
pub struct NodeFlushPermit<'a> {
    budget: &'a NodeWriteBudget,
}

impl Drop for NodeFlushPermit<'_> {
    fn drop(&mut self) {
        self.budget.in_flight_flushes.fetch_sub(1, Ordering::AcqRel);
        self.budget.notify_waiters();
    }
}

/// Write-buffer memory shared by all [`DwptPool`]s of a node.
///
/// Every pool applies its own `indexing_buffer_bytes` ceiling; with many indices written at once
/// those ceilings add up. A pool that carries a node budget also reports its buffered bytes
/// (active plus flushing) here, and flushes its largest buffer while the node total is above the
/// flush threshold, so the buffers of all indices together stay near `limit`. Cooperative flushes
/// are capped to avoid flushing hundreds of small indices simultaneously, and writers pause (or
/// return `RejectedExecution` after `wait_timeout`) when `active + flushing` reaches `limit`.
#[derive(Debug)]
pub struct NodeWriteBudget {
    limit: usize,
    flush_threshold: usize,
    buffered: AtomicUsize,
    active: AtomicUsize,
    in_flight_flushes: AtomicUsize,
    max_concurrent_flushes: usize,
    waiters: AtomicUsize,
    wait_lock: Mutex<()>,
    wait_cv: Condvar,
    wait_timeout: std::time::Duration,
    last_trim_ms: AtomicU64,
    write_gen: AtomicU64,
    /// Per-pool active byte counts, write generations, and weak pool handles.
    pools: Mutex<NodeBudgetPools>,
}

impl NodeWriteBudget {
    /// Creates a budget of `limit` bytes that asks writers to flush at
    /// [`DEFAULT_FLUSH_THRESHOLD_RATIO`] of it.
    #[must_use]
    pub fn new(limit: usize) -> Arc<Self> {
        let max_concurrent_flushes = std::thread::available_parallelism()
            .map(|n| (n.get() / 2).clamp(1, DEFAULT_MAX_NODE_FLUSHES))
            .unwrap_or(DEFAULT_MAX_NODE_FLUSHES);
        Arc::new(Self {
            limit,
            flush_threshold: ((limit as f64) * DEFAULT_FLUSH_THRESHOLD_RATIO) as usize,
            buffered: AtomicUsize::new(0),
            active: AtomicUsize::new(0),
            in_flight_flushes: AtomicUsize::new(0),
            max_concurrent_flushes,
            waiters: AtomicUsize::new(0),
            wait_lock: Mutex::new(()),
            wait_cv: Condvar::new(),
            wait_timeout: DEFAULT_NODE_WAIT_TIMEOUT,
            last_trim_ms: AtomicU64::new(0),
            write_gen: AtomicU64::new(0),
            pools: Mutex::new(NodeBudgetPools::default()),
        })
    }

    #[cfg(test)]
    fn with_limits_for_test(
        limit: usize,
        max_concurrent_flushes: usize,
        wait_timeout: std::time::Duration,
    ) -> Arc<Self> {
        Arc::new(Self {
            limit,
            flush_threshold: ((limit as f64) * DEFAULT_FLUSH_THRESHOLD_RATIO) as usize,
            buffered: AtomicUsize::new(0),
            active: AtomicUsize::new(0),
            in_flight_flushes: AtomicUsize::new(0),
            max_concurrent_flushes: max_concurrent_flushes.max(1),
            waiters: AtomicUsize::new(0),
            wait_lock: Mutex::new(()),
            wait_cv: Condvar::new(),
            wait_timeout,
            last_trim_ms: AtomicU64::new(0),
            write_gen: AtomicU64::new(0),
            pools: Mutex::new(NodeBudgetPools::default()),
        })
    }

    /// Returns the total budget in bytes.
    #[must_use]
    pub const fn limit(&self) -> usize {
        self.limit
    }

    /// Returns the bytes currently buffered (active plus flushing) by all pools sharing this budget.
    #[must_use]
    pub fn buffered(&self) -> usize {
        self.buffered.load(Ordering::Acquire)
    }

    /// Returns only active (non-flushing) bytes across all pools sharing this budget.
    #[must_use]
    pub fn active(&self) -> usize {
        self.active.load(Ordering::Acquire)
    }

    /// Returns `true` when any pool still holds buffered bytes or a cooperative flush is running,
    /// so real-memory pressure checks know something can still be freed.
    #[must_use]
    pub fn has_freeable_memory(&self) -> bool {
        self.buffered() > 0 || self.in_flight_flushes.load(Ordering::Acquire) > 0
    }

    /// Returns the number of cooperative / pressure flushes currently holding a node permit.
    #[must_use]
    pub fn in_flight_flushes(&self) -> usize {
        self.in_flight_flushes.load(Ordering::Acquire)
    }

    /// Returns the maximum number of concurrent cooperative / pressure flushes allowed.
    #[must_use]
    pub const fn max_concurrent_flushes(&self) -> usize {
        self.max_concurrent_flushes
    }

    fn register_flusher(&self, pool_id: u64, pool: Weak<DwptPool>) {
        let mut state = self.pools.lock().unwrap_or_else(|p| p.into_inner());
        state.flushers.insert(pool_id, pool);
    }

    fn unregister_pool(&self, pool_id: u64) {
        let mut state = self.pools.lock().unwrap_or_else(|p| p.into_inner());
        state.active.remove(&pool_id);
        state.flushers.remove(&pool_id);
    }

    fn flush_largest_other(
        &self,
        exclude_pool_id: u64,
    ) -> QuorixResult<Option<FlushedSegmentInfo>> {
        let candidates: Vec<Arc<DwptPool>> = {
            let state = self.pools.lock().unwrap_or_else(|p| p.into_inner());
            let mut ranked: Vec<(u64, usize)> = state
                .active
                .iter()
                .filter_map(|(&id, &(bytes, _))| {
                    (id != exclude_pool_id && bytes > 0 && state.flushers.contains_key(&id))
                        .then_some((id, bytes))
                })
                .collect();
            ranked.sort_unstable_by_key(|a| std::cmp::Reverse(a.1));
            ranked
                .into_iter()
                .filter_map(|(id, _)| state.flushers.get(&id).and_then(Weak::upgrade))
                .collect()
        };
        for pool in candidates {
            match pool.flush_largest_for_node_budget() {
                Ok(Some(info)) => return Ok(Some(info)),
                Ok(None) => continue,
                Err(err) => {
                    eprintln!(
                        "component=node_write_budget event=flush_largest_failed index={} shard={} err={err}",
                        pool.config.index_name,
                        pool.config.shard_id.as_u32(),
                    );
                }
            }
        }
        Ok(None)
    }

    #[cfg(test)]
    fn over_flush_threshold(&self) -> bool {
        self.buffered() >= self.flush_threshold
    }

    /// Returns up to `limit` non-empty pools ordered by descending active buffered byte count.
    #[must_use]
    pub fn largest_active_pool_ids(&self, limit: usize) -> Vec<(u64, usize)> {
        if limit == 0 {
            return Vec::new();
        }
        let state = self.pools.lock().unwrap_or_else(|p| p.into_inner());
        let mut active: Vec<(u64, usize)> = state
            .active
            .iter()
            .filter_map(|(&id, &(bytes, _))| (bytes > 0).then_some((id, bytes)))
            .collect();
        if active.len() > limit {
            active.select_nth_unstable_by(limit, |a, b| b.1.cmp(&a.1));
            active.truncate(limit);
        }
        active.sort_unstable_by_key(|a| std::cmp::Reverse(a.1));
        active
    }

    fn should_request_trim(&self) -> bool {
        static ANCHOR: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
        let now_ms = u64::try_from(
            ANCHOR
                .get_or_init(std::time::Instant::now)
                .elapsed()
                .as_millis(),
        )
        .unwrap_or(u64::MAX);
        let prev = self.last_trim_ms.load(Ordering::Relaxed);
        if prev != 0 && now_ms.saturating_sub(prev) < 250 {
            return false;
        }
        self.last_trim_ms
            .compare_exchange(prev, now_ms.max(1), Ordering::AcqRel, Ordering::Relaxed)
            .is_ok()
    }

    fn notify_waiters(&self) {
        if self.waiters.load(Ordering::Acquire) > 0 {
            let _guard = self.wait_lock.lock().unwrap_or_else(|p| p.into_inner());
            self.wait_cv.notify_all();
        }
    }

    /// Acquires one node-wide flush permit if below `max_concurrent_flushes`, keeping it until
    /// dropped so pressure flushes that outlive an HTTP timeout cannot pile up on slow storage.
    pub fn try_acquire_flush_permit(&self) -> Option<NodeFlushPermit<'_>> {
        let mut cur = self.in_flight_flushes.load(Ordering::Acquire);
        loop {
            if cur >= self.max_concurrent_flushes {
                return None;
            }
            match self.in_flight_flushes.compare_exchange_weak(
                cur,
                cur + 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return Some(NodeFlushPermit { budget: self }),
                Err(observed) => cur = observed,
            }
        }
    }

    fn wait_for_room_or_permit(
        &self,
        deadline: std::time::Instant,
        wait_for_permit: bool,
    ) -> QuorixResult<()> {
        struct WaiterGuard<'a>(&'a AtomicUsize);
        impl Drop for WaiterGuard<'_> {
            fn drop(&mut self) {
                self.0.fetch_sub(1, Ordering::AcqRel);
            }
        }
        let ready = || {
            if self.buffered() < self.limit {
                return true;
            }
            let in_flight = self.in_flight_flushes.load(Ordering::Acquire);
            if wait_for_permit {
                in_flight < self.max_concurrent_flushes
            } else {
                // Caller is waiting for active flush(es) to free room rather than for a flush
                // permit; waking on `in_flight < max_concurrent_flushes` busy-spins whenever
                // fewer than `max_concurrent_flushes` pools are eligible to flush.
                in_flight == 0
            }
        };
        let now = std::time::Instant::now();
        if now >= deadline {
            return Err(QuorixError::RejectedExecution {
                reason: format!(
                    "node write buffer limit ({} bytes) exceeded while waiting for flushes",
                    self.limit
                ),
            });
        }
        self.waiters.fetch_add(1, Ordering::AcqRel);
        let _waiter = WaiterGuard(&self.waiters);
        let guard = self.wait_lock.lock().unwrap_or_else(|p| p.into_inner());
        // Re-check after registering as waiter and locking `wait_lock` to avoid missed wakeups.
        if ready() {
            return Ok(());
        }
        let wait = (deadline - now).min(std::time::Duration::from_millis(25));
        let _ = self
            .wait_cv
            .wait_timeout(guard, wait)
            .unwrap_or_else(|p| p.into_inner());
        if ready() || std::time::Instant::now() < deadline {
            Ok(())
        } else {
            Err(QuorixError::RejectedExecution {
                reason: format!(
                    "node write buffer limit ({} bytes) exceeded while waiting for flushes",
                    self.limit
                ),
            })
        }
    }

    fn min_flush_floor(&self, over_hard_limit: bool) -> usize {
        let base = if over_hard_limit {
            NODE_HARD_FLUSH_MIN_BYTES
        } else {
            NODE_FLUSH_MIN_BYTES
        };
        base.min((self.limit / 16).max(1))
    }

    fn adjust(&self, previous: usize, current: usize) {
        if current >= previous {
            self.buffered
                .fetch_add(current - previous, Ordering::AcqRel);
        } else {
            let new_buffered = self
                .buffered
                .fetch_sub(previous - current, Ordering::AcqRel)
                .saturating_sub(previous - current);
            if new_buffered < self.limit {
                self.notify_waiters();
            }
        }
    }

    fn adjust_active(&self, pool_id: u64, previous: usize, current: usize) {
        let new_total = if current >= previous {
            self.active
                .fetch_add(current - previous, Ordering::AcqRel)
                .saturating_add(current - previous)
        } else {
            self.active
                .fetch_sub(previous - current, Ordering::AcqRel)
                .saturating_sub(previous - current)
        };
        let bucket = (self.limit / 64).clamp(1, NODE_HARD_FLUSH_MIN_BYTES);
        let crossed_bucket = current / bucket != previous / bucket;
        if (current == 0 && previous != 0)
            || (previous == 0 && current != 0)
            || crossed_bucket
            || new_total >= self.flush_threshold
        {
            let mut state = self.pools.lock().unwrap_or_else(|p| p.into_inner());
            if current == 0 {
                state.active.remove(&pool_id);
            } else {
                let write_gen = if current > previous {
                    self.write_gen.fetch_add(1, Ordering::Relaxed) + 1
                } else {
                    self.write_gen.load(Ordering::Relaxed)
                };
                state.active.insert(pool_id, (current, write_gen));
            }
        }
    }

    fn flush_decision(
        &self,
        pool_id: u64,
        pool_active: usize,
        extra_active: usize,
    ) -> NodeFlushDecision {
        let node_active = self.active().saturating_add(extra_active);
        let node_buffered = self.buffered().saturating_add(extra_active);
        let over_hard_limit = node_buffered >= self.limit;
        let in_flight = self.in_flight_flushes.load(Ordering::Acquire);
        if node_active < self.flush_threshold {
            // Do not emit tiny cooperative flushes while in-flight flushes already hold the
            // buffer above the threshold; pause only if real node-budget flushes are running.
            if over_hard_limit && in_flight > 0 {
                return NodeFlushDecision::WaitForRoom;
            }
            return NodeFlushDecision::None;
        }
        let allow_tiny_for_progress = over_hard_limit && in_flight == 0;
        if allow_tiny_for_progress {
            // Over the hard limit with no flush in flight: let even a small or new pool flush
            // the globally largest pool (idle or not) instead of returning `None`.
            let (other_best, has_other_flusher) = {
                let state = self.pools.lock().unwrap_or_else(|p| p.into_inner());
                let mut best = 0usize;
                let mut has_flusher = false;
                for (&pid, &(active, _)) in &state.active {
                    if pid == pool_id || active == 0 {
                        continue;
                    }
                    if active > best {
                        best = active;
                    }
                    if state
                        .flushers
                        .get(&pid)
                        .is_some_and(|w| w.strong_count() > 0)
                    {
                        has_flusher = true;
                    }
                }
                (best, has_flusher)
            };
            if has_other_flusher && (pool_active == 0 || other_best > pool_active) {
                return NodeFlushDecision::FlushLargest;
            }
            if other_best > pool_active {
                return NodeFlushDecision::None;
            }
            if pool_active > 0 {
                return NodeFlushDecision::Flush;
            }
            return NodeFlushDecision::None;
        }
        if pool_active == 0 {
            if over_hard_limit && in_flight > 0 {
                return NodeFlushDecision::WaitForRoom;
            }
            return NodeFlushDecision::None;
        }
        let floor = self.min_flush_floor(over_hard_limit);
        if pool_active < floor {
            if over_hard_limit && in_flight > 0 {
                return NodeFlushDecision::WaitForRoom;
            }
            return NodeFlushDecision::None;
        }
        let now_gen = self.write_gen.load(Ordering::Relaxed);
        let largest = {
            let state = self.pools.lock().unwrap_or_else(|p| p.into_inner());
            let window = (state.active.len() as u64)
                .saturating_mul(16)
                .max(IDLE_POOL_GEN_WINDOW);
            let mut best = pool_active;
            for (&pid, &(active, last_gen)) in &state.active {
                if pid == pool_id {
                    continue;
                }
                // Ignore pools that stopped receiving writes so active small pools still drain
                // the node total instead of stalling behind an idle large pool.
                if now_gen.saturating_sub(last_gen) <= window && active > best {
                    best = active;
                }
            }
            best
        };
        let target = (largest.saturating_mul(3) / 4).max(floor);
        // Flush only the largest active pools first until node usage falls back below threshold.
        if pool_active >= target {
            if over_hard_limit && in_flight >= self.max_concurrent_flushes {
                NodeFlushDecision::WaitForRoom
            } else {
                NodeFlushDecision::Flush
            }
        } else if over_hard_limit && in_flight > 0 {
            NodeFlushDecision::WaitForRoom
        } else {
            NodeFlushDecision::None
        }
    }
}

thread_local! {
    /// Cached `(pool_id, preferred_slot)` hint giving each writer thread lock-affinity to one DWPT.
    static THREAD_SLOT_HINT: Cell<(u64, usize)> = const { Cell::new((0, 0)) };
}

struct DynClock(Arc<dyn QuorixClock>);

impl QuorixClock for DynClock {
    fn now_unix_ms(&self) -> u64 {
        self.0.now_unix_ms()
    }

    fn now_unix_nanos(&self) -> u128 {
        self.0.now_unix_nanos()
    }

    fn monotonic_nanos(&self) -> u64 {
        self.0.monotonic_nanos()
    }
}

struct DynRng(Box<dyn QuorixRng + Send>);

impl QuorixRng for DynRng {
    fn next_u64(&mut self) -> u64 {
        self.0.next_u64()
    }

    fn next_u32(&mut self) -> u32 {
        self.0.next_u32()
    }

    fn fill_bytes(&mut self, dest: &mut [u8]) {
        self.0.fill_bytes(dest);
    }
}

/// Configuration parameters for a shard-local [`DwptPool`].
#[derive(Debug, Clone)]
pub struct DwptPoolConfig {
    /// Target index name included in OpenSearch error envelopes.
    pub index_name: String,
    /// Optional OpenSearch index UUID included in `409` error envelopes.
    pub index_uuid: Option<String>,
    /// Target shard identifier.
    pub shard_id: ShardId,
    /// Hard indexing buffer byte ceiling (typically wired from [`MemoryBudget::indexing_buffer_bytes`]).
    pub indexing_buffer_bytes: usize,
    /// Fraction of `indexing_buffer_bytes` triggering automatic flush of the largest DWPT (`0.80`).
    pub flush_threshold_ratio: f64,
    /// Maximum number of concurrent per-thread DWPT buffer slots.
    pub max_active_dwpts: usize,
    /// Maximum document count buffered in a single DWPT before forced flush (`<= i32::MAX`).
    pub max_docs_per_dwpt: u32,
    /// Number of cache-line-isolated `docIdLock` stripes (power of two in `1..=4096`).
    pub doc_lock_stripes: usize,
    /// Optional shared node-wide [`DocIdLockTable`] avoiding a `128 KiB` lock table per shard.
    pub shared_doc_locks: Option<Arc<DocIdLockTable>>,
    /// Number of cache-line-isolated shards in [`LiveVersionMap`] (power of two in `1..=1024`).
    pub version_map_shards: usize,
    /// Whether analyzed `Text` fields buffer term positions and UTF-16 offsets.
    pub store_positions_offsets: bool,
    /// Schema version stamped into flushed `FIELD_INFOS` sections.
    pub schema_version: u32,
    /// Write-buffer budget shared with the other pools of the node, if any.
    pub node_budget: Option<Arc<NodeWriteBudget>>,
}

impl DwptPoolConfig {
    /// Creates a configuration with default settings (`80%` flush threshold, `2048` lock stripes).
    #[must_use]
    pub fn new(
        index_name: impl Into<String>,
        shard_id: ShardId,
        indexing_buffer_bytes: usize,
    ) -> Self {
        let max_active_dwpts = std::thread::available_parallelism()
            .map_or(DEFAULT_MAX_ACTIVE_DWPTS, |n| {
                n.get().clamp(1, DEFAULT_MAX_ACTIVE_DWPTS)
            });
        Self {
            index_name: index_name.into(),
            index_uuid: None,
            shard_id,
            indexing_buffer_bytes,
            flush_threshold_ratio: DEFAULT_FLUSH_THRESHOLD_RATIO,
            max_active_dwpts,
            max_docs_per_dwpt: MAX_QSEG_DOC_COUNT,
            doc_lock_stripes: DEFAULT_DOC_LOCK_STRIPES,
            shared_doc_locks: None,
            version_map_shards: DEFAULT_VERSION_MAP_SHARDS,
            store_positions_offsets: true,
            schema_version: 1,
            node_budget: None,
        }
    }

    /// Derives `indexing_buffer_bytes` directly from a node [`MemoryBudget`].
    #[must_use]
    pub fn from_memory_budget(
        index_name: impl Into<String>,
        shard_id: ShardId,
        budget: &MemoryBudget,
    ) -> Self {
        let bytes = usize::try_from(budget.indexing_buffer_bytes).unwrap_or(usize::MAX);
        Self::new(index_name, shard_id, bytes)
    }

    /// Attaches an optional OpenSearch `index_uuid`.
    #[must_use]
    pub fn with_index_uuid(mut self, index_uuid: impl Into<String>) -> Self {
        self.index_uuid = Some(index_uuid.into());
        self
    }

    /// Overrides `flush_threshold_ratio` (must be finite and in `(0.0, 1.0]`).
    #[must_use]
    pub const fn with_flush_threshold_ratio(mut self, ratio: f64) -> Self {
        self.flush_threshold_ratio = ratio;
        self
    }

    /// Overrides `max_active_dwpts` (must be `>= 1`).
    #[must_use]
    pub const fn with_max_active_dwpts(mut self, max_active_dwpts: usize) -> Self {
        self.max_active_dwpts = max_active_dwpts;
        self
    }

    /// Overrides `max_docs_per_dwpt` (must be in `1..=i32::MAX`).
    #[must_use]
    pub const fn with_max_docs_per_dwpt(mut self, max_docs_per_dwpt: u32) -> Self {
        self.max_docs_per_dwpt = max_docs_per_dwpt;
        self
    }

    /// Overrides `doc_lock_stripes`.
    #[must_use]
    pub const fn with_doc_lock_stripes(mut self, doc_lock_stripes: usize) -> Self {
        self.doc_lock_stripes = doc_lock_stripes;
        self
    }

    /// Overrides `version_map_shards`.
    #[must_use]
    pub const fn with_version_map_shards(mut self, version_map_shards: usize) -> Self {
        self.version_map_shards = version_map_shards;
        self
    }

    /// Overrides whether analyzed `Text` fields retain term positions and UTF-16 offsets.
    #[must_use]
    pub const fn with_positions_offsets(mut self, enabled: bool) -> Self {
        self.store_positions_offsets = enabled;
        self
    }

    /// Shares a node-wide [`DocIdLockTable`] across pools instead of allocating one per shard.
    #[must_use]
    pub fn with_shared_doc_locks(mut self, doc_locks: Arc<DocIdLockTable>) -> Self {
        self.shared_doc_locks = Some(doc_locks);
        self
    }

    /// Makes the pool report its buffered bytes to `budget` and flush while the node total is
    /// above the budget's flush threshold.
    #[must_use]
    pub fn with_node_budget(mut self, budget: Arc<NodeWriteBudget>) -> Self {
        self.node_budget = Some(budget);
        self
    }

    /// Overrides the schema version stamped into `FIELD_INFOS`.
    #[must_use]
    pub const fn with_schema_version(mut self, schema_version: u32) -> Self {
        self.schema_version = schema_version;
        self
    }

    /// Computes the byte threshold triggering automatic flush of the largest DWPT.
    #[inline]
    #[must_use]
    pub fn flush_threshold_bytes(&self) -> usize {
        ((self.indexing_buffer_bytes as f64) * self.flush_threshold_ratio) as usize
    }

    /// Validates all configuration bounds before constructing a [`DwptPool`].
    pub fn validate(&self) -> QuorixResult<()> {
        if self.index_name.is_empty() {
            return Err(QuorixError::IllegalArgument {
                reason: "DwptPoolConfig index_name must not be empty".to_owned(),
            });
        }
        if self.indexing_buffer_bytes == 0 {
            return Err(QuorixError::IllegalArgument {
                reason: "DwptPoolConfig indexing_buffer_bytes must be > 0".to_owned(),
            });
        }
        if !self.flush_threshold_ratio.is_finite()
            || self.flush_threshold_ratio <= 0.0
            || self.flush_threshold_ratio > 1.0
        {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "DwptPoolConfig flush_threshold_ratio ({}) must be finite in (0.0, 1.0]",
                    self.flush_threshold_ratio
                ),
            });
        }
        if self.max_active_dwpts == 0 {
            return Err(QuorixError::IllegalArgument {
                reason: "DwptPoolConfig max_active_dwpts must be >= 1".to_owned(),
            });
        }
        if self.max_docs_per_dwpt == 0 || self.max_docs_per_dwpt > MAX_QSEG_DOC_COUNT {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "DwptPoolConfig max_docs_per_dwpt ({}) must be in 1..={MAX_QSEG_DOC_COUNT}",
                    self.max_docs_per_dwpt
                ),
            });
        }
        Ok(())
    }
}

/// Result returned by [`DwptPool::index_document`].
#[derive(Debug, Clone, PartialEq)]
pub struct IndexOpResult {
    /// Canonical string representation of the indexed document `_id`.
    pub id: String,
    /// Assigned shard sequence number.
    pub seq_no: SeqNo,
    /// Primary term active for the write.
    pub primary_term: PrimaryTerm,
    /// Resulting document version.
    pub version: u64,
    /// Whether the document was newly created or updated an existing live document.
    pub result: IndexResultKind,
    /// Metadata for the `.qseg` segment automatically flushed by this write, if triggered.
    pub auto_flushed: Option<FlushedSegmentInfo>,
    /// Total `.qseg` bytes of every segment flushed by this write; `auto_flushed` carries only
    /// the last of them when one write flushed several buffers.
    pub auto_flushed_bytes: u64,
    /// `true` when the operation came from another copy or the WAL and the document already
    /// had a newer sequence number: nothing was changed.
    pub stale: bool,
}

/// Sequence number and version that an operation of another copy or of the WAL brings along.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReplicatedStamp {
    /// Sequence number assigned by the primary.
    pub seq_no: SeqNo,
    /// Version assigned by the primary; `None` when the log did not keep it.
    pub version: Option<u64>,
}

/// Authoritative outcome of [`DwptPool::resolve_realtime_read`].
#[derive(Debug, Clone)]
pub enum ResolvedRealtimeRead<T> {
    /// Document is absent or deleted under its stripe lock.
    Missing,
    /// Document is live and located in a flushed or published segment.
    Located(LiveVersionEntry),
    /// Document is live and unflushed, served from the caller's pending overlay.
    Pending(LiveVersionEntry, T),
    /// Document is live and unflushed, read directly from an idle DWPT buffer.
    Inline(LiveVersionEntry, Vec<u8>),
}

/// Snapshot telemetry for a [`DwptPool`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DwptPoolStats {
    /// Total documents successfully indexed into DWPT buffers.
    pub docs_indexed: u64,
    /// Total deletes applied to `LiveVersionMap`.
    pub docs_deleted: u64,
    /// Writes that bypassed `docIdLock` and OCC lookups via `DocumentId::AutoGenerated`.
    pub auto_id_fast_path_ops: u64,
    /// Writes/deletes that acquired a striped `docIdLock` guard.
    pub doc_lock_acquisitions: u64,
    /// Automatic flushes triggered by the 80% threshold or `max_docs_per_dwpt`.
    pub auto_flushes: u64,
    /// Post-write auto-flushes that failed and left their buffer retained for retry.
    pub auto_flush_failures: u64,
    /// Manual flushes triggered by `refresh()` or `refresh_to_storage()`.
    pub manual_refreshes: u64,
    /// Current tracked buffered bytes across active DWPTs and in-flight flushes.
    pub total_buffered_bytes: usize,
    /// Peak tracked buffered bytes observed since pool creation.
    pub peak_buffered_bytes: usize,
}

#[derive(Debug)]
enum DwptSlot {
    Empty,
    Idle(Box<DwptBuffer>),
    CheckedOut,
}

#[derive(Debug)]
struct PoolState {
    slots: Vec<DwptSlot>,
    next_slot_hint: usize,
    in_flight_flushes: usize,
    /// Per slot, while it is checked out: the highest sequence number below everything the
    /// holder can still put into the buffer (see [`DwptPool::unflushed_floor`]).
    checked_out_floors: Vec<i64>,
    /// Sequence number floors of the sealed buffers that are being flushed and of the deletes
    /// that are in progress.
    inflight_floors: Vec<i64>,
    /// Lowest floor of any sealed buffer that was lost without being kept in `failed_sealed`
    /// (`i64::MAX` when none was lost).
    lost_flush_floor: i64,
    /// Sealed buffers whose flush failed. They stay in memory for realtime reads,
    /// `unflushed_floor`, and memory accounting, and are retried before new buffers are sealed.
    failed_sealed: Vec<DwptBuffer>,
    /// Error message from the most recent failed flush currently retained in `failed_sealed`.
    last_failed_flush_error: Option<String>,
    /// Set while a refresh establishes its cut: new checkouts and deletes wait on `pool_cv`
    /// until it is cleared (see [`DwptPool::refresh_with_cut`]).
    barrier: bool,
    /// Deletes between the start of their registration and the recording of their tombstone.
    running_ops: usize,
    /// Segments of the sealed buffers whose flush has not finished yet.
    in_flight_segments: Vec<SegmentUlid>,
    /// Buffers sealed since the last cut, as `(segment, seq_no floor)`. A refresh does not
    /// register these segments (see [`DwptPool::sealed_since_cut`]).
    sealed_since_cut: Vec<(SegmentUlid, i64)>,
}

impl PoolState {
    /// Forgets one in-flight floor equal to `floor`.
    fn release_floor(&mut self, floor: i64) {
        if let Some(pos) = self.inflight_floors.iter().position(|f| *f == floor) {
            self.inflight_floors.swap_remove(pos);
        }
    }

    /// Registers an in-flight buffer without adding it to `sealed_since_cut` (used when retrying
    /// an already-failed buffer whose operations predate the last cut).
    fn note_inflight(&mut self, segment: SegmentUlid, floor: i64) {
        self.inflight_floors.push(floor);
        self.in_flight_segments.push(segment);
    }

    /// Registers a buffer that was just sealed, under the lock that sealed it, so no observer
    /// sees its documents neither in a slot nor in flight.
    fn note_sealed(&mut self, segment: SegmentUlid, floor: i64) {
        self.note_inflight(segment, floor);
        self.sealed_since_cut.push((segment, floor));
    }

    /// Ends the in-flight registration made by [`Self::note_sealed`].
    fn release_sealed(&mut self, segment: SegmentUlid, floor: i64) {
        self.release_floor(floor);
        if let Some(pos) = self.in_flight_segments.iter().position(|u| *u == segment) {
            self.in_flight_segments.swap_remove(pos);
        }
    }
}

/// Shard-level coordinator owning `docIdLock`, `FlakeIdGenerator`, `LiveVersionMap`, per-thread
/// [`DwptBuffer`] slots, and the 80% auto-flush controller.
pub struct DwptPool {
    pool_id: u64,
    config: DwptPoolConfig,
    flush_threshold_bytes: usize,
    clock: Arc<dyn QuorixClock>,
    ulid_rng: Mutex<DynRng>,
    flake_gen: FlakeIdGenerator<DynClock, DynRng>,
    doc_locks: Arc<DocIdLockTable>,
    live_version_map: Arc<LiveVersionMap>,
    flush_sink: Arc<dyn DwptFlushSink>,
    default_analyzer_name: String,
    default_analyzer: Arc<Analyzer>,
    field_analyzers: Vec<(FieldId, String, Arc<Analyzer>)>,
    disabled_doc_values: Mutex<Vec<FieldId>>,
    disabled_indexed: Mutex<Vec<FieldId>>,
    skip_term_dict_fields: Mutex<Vec<FieldId>>,
    text_options: Mutex<Vec<(FieldId, TextFieldOptions)>>,
    pool_state: Mutex<PoolState>,
    pool_cv: Condvar,
    /// Number of refreshes waiting for or holding the cut barrier; lets [`DwptBatch`] yield
    /// between documents without polling `pool_state`.
    barrier_waiters: AtomicUsize,
    active_buffered_bytes: AtomicUsize,
    flushing_bytes: AtomicUsize,
    /// `active + flushing` bytes this pool last reported to the node budget.
    node_reported_bytes: AtomicUsize,
    /// `active` (non-flushing) bytes this pool last reported to the node budget.
    node_reported_active: AtomicUsize,
    /// Write requests that are running (see [`DwptPool::begin_write`]).
    active_writes: AtomicUsize,
    peak_buffered_bytes: AtomicUsize,
    docs_indexed: AtomicU64,
    docs_deleted: AtomicU64,
    auto_id_fast_path_ops: AtomicU64,
    doc_lock_acquisitions: AtomicU64,
    /// Sequence numbers consumed by failed writes, waiting to be recorded as no-ops.
    burned_seq_nos: Mutex<Vec<SeqNo>>,
    auto_flushes: AtomicU64,
    auto_flush_failures: AtomicU64,
    manual_refreshes: AtomicU64,
}

impl std::fmt::Debug for DwptPool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DwptPool")
            .field("index_name", &self.config.index_name)
            .field("shard_id", &self.config.shard_id)
            .field("indexing_buffer_bytes", &self.config.indexing_buffer_bytes)
            .field("flush_threshold_bytes", &self.flush_threshold_bytes)
            .field("stats", &self.stats())
            .finish_non_exhaustive()
    }
}

impl DwptPool {
    /// Creates a production [`DwptPool`] backed by [`SystemClock`], [`OsRng`], and `flush_sink`.
    pub fn new(config: DwptPoolConfig, flush_sink: Arc<dyn DwptFlushSink>) -> QuorixResult<Self> {
        let clock: Arc<dyn QuorixClock> = Arc::new(SystemClock::new());
        let flake_rng: Box<dyn QuorixRng + Send> = Box::new(OsRng::new());
        let ulid_rng: Box<dyn QuorixRng + Send> = Box::new(OsRng::new());
        Self::with_clock_and_rng(config, flush_sink, clock, flake_rng, ulid_rng)
    }

    /// Creates a [`DwptPool`] with injected deterministic clock and RNG implementations (DST/Miri).
    pub fn with_clock_and_rng(
        config: DwptPoolConfig,
        flush_sink: Arc<dyn DwptFlushSink>,
        clock: Arc<dyn QuorixClock>,
        flake_rng: Box<dyn QuorixRng + Send>,
        ulid_rng: Box<dyn QuorixRng + Send>,
    ) -> QuorixResult<Self> {
        config.validate()?;

        let doc_locks = match config.shared_doc_locks.clone() {
            Some(shared) => shared,
            None => Arc::new(DocIdLockTable::with_stripes(config.doc_lock_stripes)?),
        };
        let mut live_map = LiveVersionMap::with_shards(
            config.index_name.clone(),
            config.shard_id,
            config.version_map_shards,
        )?;
        if let Some(uuid) = &config.index_uuid {
            live_map = live_map.with_index_uuid(uuid.clone());
        }
        let live_version_map = Arc::new(live_map);

        let default_analyzer = AnalyzerRegistry::default_standard_analyzer();
        let default_analyzer_name = "standard".to_owned();

        let ulid_rng_adapter = DynRng(ulid_rng);
        let slots: Vec<DwptSlot> = (0..config.max_active_dwpts)
            .map(|_| DwptSlot::Empty)
            .collect();

        let flush_threshold_bytes = config.flush_threshold_bytes();
        let flake_gen = FlakeIdGenerator::new(DynClock(Arc::clone(&clock)), DynRng(flake_rng));

        Ok(Self {
            pool_id: NEXT_POOL_ID.fetch_add(1, Ordering::Relaxed),
            config,
            flush_threshold_bytes,
            clock,
            ulid_rng: Mutex::new(ulid_rng_adapter),
            flake_gen,
            doc_locks,
            live_version_map,
            flush_sink,
            default_analyzer_name,
            default_analyzer,
            field_analyzers: Vec::new(),
            disabled_doc_values: Mutex::new(Vec::new()),
            disabled_indexed: Mutex::new(Vec::new()),
            skip_term_dict_fields: Mutex::new(Vec::new()),
            text_options: Mutex::new(Vec::new()),
            pool_state: Mutex::new(PoolState {
                checked_out_floors: vec![i64::MAX; slots.len()],
                slots,
                next_slot_hint: 0,
                in_flight_flushes: 0,
                inflight_floors: Vec::new(),
                lost_flush_floor: i64::MAX,
                failed_sealed: Vec::new(),
                last_failed_flush_error: None,
                barrier: false,
                running_ops: 0,
                in_flight_segments: Vec::new(),
                sealed_since_cut: Vec::new(),
            }),
            pool_cv: Condvar::new(),
            barrier_waiters: AtomicUsize::new(0),
            active_buffered_bytes: AtomicUsize::new(0),
            flushing_bytes: AtomicUsize::new(0),
            node_reported_bytes: AtomicUsize::new(0),
            node_reported_active: AtomicUsize::new(0),
            active_writes: AtomicUsize::new(0),
            peak_buffered_bytes: AtomicUsize::new(0),
            docs_indexed: AtomicU64::new(0),
            docs_deleted: AtomicU64::new(0),
            auto_id_fast_path_ops: AtomicU64::new(0),
            doc_lock_acquisitions: AtomicU64::new(0),
            burned_seq_nos: Mutex::new(Vec::new()),
            auto_flushes: AtomicU64::new(0),
            auto_flush_failures: AtomicU64::new(0),
            manual_refreshes: AtomicU64::new(0),
        })
    }

    /// Registers a default field analyzer override applied to newly created [`DwptBuffer`]s and
    /// all currently idle buffers.
    pub fn register_field_analyzer(
        &mut self,
        field_id: FieldId,
        analyzer_name: impl Into<String>,
        analyzer: Arc<Analyzer>,
    ) {
        let name = analyzer_name.into();
        if let Some(entry) = self
            .field_analyzers
            .iter_mut()
            .find(|(id, _, _)| *id == field_id)
        {
            entry.1.clone_from(&name);
            entry.2 = Arc::clone(&analyzer);
        } else {
            self.field_analyzers
                .push((field_id, name.clone(), Arc::clone(&analyzer)));
        }
        let mut state = self
            .pool_state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        for slot in &mut state.slots {
            if let DwptSlot::Idle(buf) = slot {
                buf.set_field_analyzer(field_id, name.clone(), Arc::clone(&analyzer));
            }
        }
    }

    /// Configures whether columnar doc values are built for `field_id` on newly created and
    /// currently idle [`DwptBuffer`]s.
    pub fn set_field_doc_values(&self, field_id: FieldId, enabled: bool) {
        {
            let mut disabled = self
                .disabled_doc_values
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if enabled {
                disabled.retain(|id| *id != field_id);
            } else if !disabled.contains(&field_id) {
                disabled.push(field_id);
            }
        }
        let mut state = self
            .pool_state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        for slot in &mut state.slots {
            if let DwptSlot::Idle(buf) = slot {
                buf.set_field_doc_values(field_id, enabled);
            }
        }
    }

    /// Configures whether `field_id` is indexed on newly created and currently idle
    /// [`DwptBuffer`]s.
    pub fn set_field_indexed(&self, field_id: FieldId, enabled: bool) {
        {
            let mut disabled = self
                .disabled_indexed
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if enabled {
                disabled.retain(|id| *id != field_id);
            } else if !disabled.contains(&field_id) {
                disabled.push(field_id);
            }
        }
        let mut state = self
            .pool_state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        for slot in &mut state.slots {
            if let DwptSlot::Idle(buf) = slot {
                buf.set_field_indexed(field_id, enabled);
            }
        }
    }

    /// Configures whether keyword-backed `field_id` skips `TermDictArena` when doc values are
    /// enabled on newly created and currently idle [`DwptBuffer`]s.
    pub fn set_field_skip_term_dict(&self, field_id: FieldId, skip: bool) {
        {
            let mut skipped = self
                .skip_term_dict_fields
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if skip {
                if !skipped.contains(&field_id) {
                    skipped.push(field_id);
                }
            } else {
                skipped.retain(|id| *id != field_id);
            }
        }
        let mut state = self
            .pool_state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        for slot in &mut state.slots {
            if let DwptSlot::Idle(buf) = slot {
                buf.set_field_skip_term_dict(field_id, skip);
            }
        }
    }

    /// Configures the indexing options of the text field `field_id` on newly created and
    /// currently idle [`DwptBuffer`]s.
    pub fn set_field_text_options(&self, field_id: FieldId, options: &TextFieldOptions) {
        {
            let mut all = self
                .text_options
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            all.retain(|(id, _)| *id != field_id);
            if *options != TextFieldOptions::default() {
                all.push((field_id, options.clone()));
            }
        }
        let mut state = self
            .pool_state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        for slot in &mut state.slots {
            if let DwptSlot::Idle(buf) = slot {
                buf.set_field_text_options(field_id, options.clone());
            }
        }
    }

    /// Opens a reusable DWPT checkout for indexing a sequence of documents from one worker.
    ///
    /// Reduces `pool_state` lock acquisitions and `Condvar::notify_all()` calls while yielding
    /// between documents whenever a refresh barrier, contention on `doc_locks`, or a flush limit
    /// arises.
    #[must_use]
    pub fn begin_batch(&self) -> DwptBatch<'_> {
        DwptBatch {
            pool: self,
            checkout: None,
            docs_in_checkout: 0,
            delta_in_checkout: 0,
            uncommitted_delta: 0,
        }
    }

    fn record_buffered_delta(&self, delta: usize) {
        if delta == 0 {
            return;
        }
        let new_active = self
            .active_buffered_bytes
            .fetch_add(delta, Ordering::AcqRel)
            + delta;
        let new_total = new_active.saturating_add(self.flushing_bytes.load(Ordering::Acquire));
        self.peak_buffered_bytes
            .fetch_max(new_total, Ordering::AcqRel);
        self.report_to_node_budget(new_active, new_total);
    }

    /// Generates a unique [`FlakeId`] eligible for the lock-free Auto-ID fast-path.
    #[inline]
    pub fn next_auto_id(&self) -> FlakeId {
        self.flake_gen.next_id()
    }

    /// Borrows the pool configuration.
    #[inline]
    #[must_use]
    pub const fn config(&self) -> &DwptPoolConfig {
        &self.config
    }

    /// Returns the active auto-flush byte threshold (`indexing_buffer_bytes * flush_threshold_ratio`).
    #[inline]
    #[must_use]
    pub const fn flush_threshold_bytes(&self) -> usize {
        self.flush_threshold_bytes
    }

    /// Returns a shared handle to the shard's [`LiveVersionMap`].
    #[inline]
    #[must_use]
    pub fn live_version_map(&self) -> Arc<LiveVersionMap> {
        Arc::clone(&self.live_version_map)
    }

    /// Returns total currently tracked buffered bytes (active DWPTs + in-flight flushes).
    #[inline]
    #[must_use]
    pub fn total_buffered_bytes(&self) -> usize {
        self.active_buffered_bytes
            .load(Ordering::Acquire)
            .saturating_add(self.flushing_bytes.load(Ordering::Acquire))
    }

    /// Returns bytes currently held in active (non-flushing) DWPT buffers.
    #[inline]
    #[must_use]
    pub fn active_buffered_bytes(&self) -> usize {
        self.active_buffered_bytes.load(Ordering::Acquire)
    }

    /// Returns bytes currently belonging to sealed DWPTs whose flushes are in flight.
    #[inline]
    #[must_use]
    pub fn flushing_bytes(&self) -> usize {
        self.flushing_bytes.load(Ordering::Acquire)
    }

    #[inline]
    /// Smallest buffer a threshold flush may take. A flush that only the node budget asked for
    /// (this pool is below its own threshold) accepts smaller buffers, otherwise many lightly
    /// written indices could hold their buffers below the per-pool minimum and exceed the node
    /// budget together.
    fn flush_min_bytes(&self, active: usize) -> usize {
        let own = self.min_threshold_flush_bytes();
        if active >= self.flush_threshold_bytes {
            own
        } else if let Some(budget) = &self.config.node_budget {
            let over_hard = budget.active() >= budget.limit();
            own.min(budget.min_flush_floor(over_hard))
        } else {
            own.min(NODE_FLUSH_MIN_BYTES)
        }
    }

    fn min_threshold_flush_bytes(&self) -> usize {
        self.flush_threshold_bytes / (2 * self.config.max_active_dwpts.max(1))
    }

    /// Returns a point-in-time [`DwptPoolStats`] snapshot.
    #[must_use]
    pub fn stats(&self) -> DwptPoolStats {
        DwptPoolStats {
            docs_indexed: self.docs_indexed.load(Ordering::Acquire),
            docs_deleted: self.docs_deleted.load(Ordering::Acquire),
            auto_id_fast_path_ops: self.auto_id_fast_path_ops.load(Ordering::Acquire),
            doc_lock_acquisitions: self.doc_lock_acquisitions.load(Ordering::Acquire),
            auto_flushes: self.auto_flushes.load(Ordering::Acquire),
            auto_flush_failures: self.auto_flush_failures.load(Ordering::Acquire),
            manual_refreshes: self.manual_refreshes.load(Ordering::Acquire),
            total_buffered_bytes: self.total_buffered_bytes(),
            peak_buffered_bytes: self.peak_buffered_bytes.load(Ordering::Acquire),
        }
    }

    /// Returns the current `estimated_bytes()` of every idle DWPT slot (`0` for checked-out slots).
    #[must_use]
    pub fn active_dwpt_bytes(&self) -> Vec<usize> {
        let state = self
            .pool_state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        state
            .slots
            .iter()
            .map(|slot| match slot {
                DwptSlot::Idle(buf) => buf.estimated_bytes(),
                DwptSlot::Empty | DwptSlot::CheckedOut => 0,
            })
            .collect()
    }

    /// Returns `(doc_count, estimated_bytes)` summed across all currently idle DWPT buffers and
    /// any sealed buffers retained after a failed flush.
    #[must_use]
    pub fn unflushed_docs_and_bytes(&self) -> (usize, usize) {
        let state = self
            .pool_state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let mut docs = 0usize;
        let mut bytes = 0usize;
        for slot in &state.slots {
            if let DwptSlot::Idle(buf) = slot {
                docs = docs.saturating_add(buf.doc_count() as usize);
                bytes = bytes.saturating_add(buf.estimated_bytes());
            }
        }
        for buf in &state.failed_sealed {
            docs = docs.saturating_add(buf.doc_count() as usize);
            bytes = bytes.saturating_add(buf.estimated_bytes());
        }
        (docs, bytes)
    }

    /// Reads the raw `_source` bytes of `(id, seq_no)` directly from an active DWPT buffer or a
    /// sealed buffer retained after a failed flush, waiting briefly if a writer holds a buffer
    /// checked out or a flush is in flight.
    ///
    /// Returns `None` once the entry is no longer an unflushed live write at `seq_no` or when
    /// `deadline` passes.
    #[must_use]
    pub fn read_unflushed_source(&self, id: &str, seq_no: SeqNo) -> Option<Vec<u8>> {
        self.read_unflushed_source_until(
            id,
            seq_no,
            std::time::Instant::now() + std::time::Duration::from_secs(30),
        )
    }

    /// Like [`Self::read_unflushed_source`], bounded by caller-supplied `deadline`.
    #[must_use]
    pub fn read_unflushed_source_until(
        &self,
        id: &str,
        seq_no: SeqNo,
        deadline: std::time::Instant,
    ) -> Option<Vec<u8>> {
        let mut state = self
            .pool_state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        loop {
            let mut any_busy = state.in_flight_flushes > 0;
            for slot in &state.slots {
                match slot {
                    DwptSlot::Idle(buf) => {
                        for (doc_id_str, entry) in buf.primary_ids().iter().rev() {
                            if entry.seq_no == seq_no && doc_id_str == id {
                                return buf
                                    .stored_sources()
                                    .raw_source(entry.doc_id)
                                    .map(<[u8]>::to_vec);
                            }
                        }
                    }
                    DwptSlot::CheckedOut => {
                        any_busy = true;
                    }
                    DwptSlot::Empty => {}
                }
            }
            for buf in state.failed_sealed.iter().rev() {
                for (doc_id_str, entry) in buf.primary_ids().iter().rev() {
                    if entry.seq_no == seq_no && doc_id_str == id {
                        return buf
                            .stored_sources()
                            .raw_source(entry.doc_id)
                            .map(<[u8]>::to_vec);
                    }
                }
            }
            let still_unflushed = self.live_version_map.is_unflushed_at(id, seq_no);
            if !still_unflushed || !any_busy {
                return None;
            }
            let now = std::time::Instant::now();
            if now >= deadline {
                return None;
            }
            let wait = (deadline - now).min(std::time::Duration::from_millis(5));
            let (next, _) = self
                .pool_cv
                .wait_timeout(state, wait)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            state = next;
        }
    }

    /// Resolves a realtime read for `id` under the exclusion of `pool_state` and the id's
    /// `LiveVersionMap` stripe read lock, bounded by `deadline`. Never returns a false `Missing`
    /// while a flush, retirement, or overwrite races: timeouts and vanished buffers return `Err`.
    pub fn resolve_realtime_read<T>(
        &self,
        id: &str,
        deadline: std::time::Instant,
        pending_lookup: impl Fn(SeqNo) -> Option<T>,
    ) -> QuorixResult<ResolvedRealtimeRead<T>> {
        let mut state = self
            .pool_state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        loop {
            let mut any_busy = state.in_flight_flushes > 0;
            for slot in &state.slots {
                if matches!(slot, DwptSlot::CheckedOut) {
                    any_busy = true;
                    break;
                }
            }
            let resolved = self.live_version_map.with_entry_locked(id, |opt_entry| {
                let Some(entry) = opt_entry else {
                    return Some(ResolvedRealtimeRead::Missing);
                };
                if entry.deleted {
                    return Some(ResolvedRealtimeRead::Missing);
                }
                if entry.segment_ulid.is_some() {
                    return Some(ResolvedRealtimeRead::Located(entry));
                }
                if let Some(pending) = pending_lookup(entry.seq_no) {
                    return Some(ResolvedRealtimeRead::Pending(entry, pending));
                }
                for slot in &state.slots {
                    if let DwptSlot::Idle(buf) = slot {
                        for (doc_id_str, buf_entry) in buf.primary_ids().iter().rev() {
                            if buf_entry.seq_no == entry.seq_no
                                && doc_id_str == id
                                && let Some(raw) = buf.stored_sources().raw_source(buf_entry.doc_id)
                            {
                                return Some(ResolvedRealtimeRead::Inline(entry, raw.to_vec()));
                            }
                        }
                    }
                }
                for buf in state.failed_sealed.iter().rev() {
                    for (doc_id_str, buf_entry) in buf.primary_ids().iter().rev() {
                        if buf_entry.seq_no == entry.seq_no
                            && doc_id_str == id
                            && let Some(raw) = buf.stored_sources().raw_source(buf_entry.doc_id)
                        {
                            return Some(ResolvedRealtimeRead::Inline(entry, raw.to_vec()));
                        }
                    }
                }
                None
            });
            if let Some(done) = resolved {
                return Ok(done);
            }
            if !any_busy {
                return Err(QuorixError::ServiceUnavailable {
                    reason: format!("unflushed source for [{id}] is unavailable"),
                });
            }
            let now = std::time::Instant::now();
            if now >= deadline {
                return Err(QuorixError::ServiceUnavailable {
                    reason: format!("timed out waiting for realtime read of [{id}]"),
                });
            }
            let wait = (deadline - now).min(std::time::Duration::from_millis(5));
            let (next, _) = self
                .pool_cv
                .wait_timeout(state, wait)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            state = next;
        }
    }

    /// Invokes `f(id, seq_no, raw_source)` for every document stored in idle DWPT buffers and
    /// sealed buffers retained after a failed flush.
    pub fn collect_unflushed_sources(&self, mut f: impl FnMut(String, i64, Vec<u8>)) {
        let state = self
            .pool_state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        for buf in &state.failed_sealed {
            let stored = buf.stored_sources();
            for (id, entry) in buf.primary_ids() {
                if let Some(raw) = stored.raw_source(entry.doc_id) {
                    f(id.clone(), entry.seq_no.as_i64(), raw.to_vec());
                }
            }
        }
        for slot in &state.slots {
            if let DwptSlot::Idle(buf) = slot {
                let stored = buf.stored_sources();
                for (id, entry) in buf.primary_ids() {
                    if let Some(raw) = stored.raw_source(entry.doc_id) {
                        f(id.clone(), entry.seq_no.as_i64(), raw.to_vec());
                    }
                }
            }
        }
    }

    /// Indexes `doc` through the lock-free per-thread DWPT write path, triggering automatic flush
    /// of the largest DWPT whenever `total_buffered_bytes >= flush_threshold_bytes`.
    pub fn index_document(&self, doc: &DwptDocument<'_>) -> QuorixResult<IndexOpResult> {
        self.index_document_internal::<fn(SeqNo, PrimaryTerm, u64) -> QuorixResult<()>>(
            doc,
            &[],
            None,
            None,
        )
    }

    /// Indexes contiguous nested child documents immediately followed by their parent `doc`.
    #[allow(clippy::type_complexity)]
    pub fn index_document_with_nested_children(
        &self,
        doc: &DwptDocument<'_>,
        nested_children: &[crate::dwpt::NestedChild<'_>],
    ) -> QuorixResult<IndexOpResult> {
        self.index_document_internal::<fn(SeqNo, PrimaryTerm, u64) -> QuorixResult<()>>(
            doc,
            nested_children,
            None,
            None,
        )
    }

    /// Indexes `doc` (and optional contiguous nested children) after invoking `pre_wal`.
    #[allow(clippy::type_complexity)]
    pub fn index_document_with_nested_children_and_pre_wal<F>(
        &self,
        doc: &DwptDocument<'_>,
        nested_children: &[crate::dwpt::NestedChild<'_>],
        pre_wal: F,
    ) -> QuorixResult<IndexOpResult>
    where
        F: FnOnce(SeqNo, PrimaryTerm, u64) -> QuorixResult<()>,
    {
        self.index_document_internal(doc, nested_children, None, Some(pre_wal))
    }

    /// Indexes `doc` after invoking `pre_wal(seq_no, primary_term, version)` **before** mutating
    /// the in-memory `LiveVersionMap` or DWPT buffer. The version is the one the write gets: it
    /// was validated under the `docIdLock` that stays held until the commit. A failed pre-commit
    /// hook leaves memory untouched.
    pub fn index_document_with_pre_wal<F>(
        &self,
        doc: &DwptDocument<'_>,
        pre_wal: F,
    ) -> QuorixResult<IndexOpResult>
    where
        F: FnOnce(SeqNo, PrimaryTerm, u64) -> QuorixResult<()>,
    {
        self.index_document_internal(doc, &[], None, Some(pre_wal))
    }

    /// Applies a document of another copy or of the WAL with exactly its sequence number (and
    /// version when known), without validating preconditions and without a new sequence number.
    pub fn apply_replicated_document(
        &self,
        doc: &DwptDocument<'_>,
        stamp: ReplicatedStamp,
    ) -> QuorixResult<IndexOpResult> {
        self.index_document_internal::<fn(SeqNo, PrimaryTerm, u64) -> QuorixResult<()>>(
            doc,
            &[],
            Some(stamp),
            None,
        )
    }

    /// [`Self::apply_replicated_document`] with contiguous nested child documents.
    #[allow(clippy::type_complexity)]
    pub fn apply_replicated_document_with_nested_children(
        &self,
        doc: &DwptDocument<'_>,
        nested_children: &[crate::dwpt::NestedChild<'_>],
        stamp: ReplicatedStamp,
    ) -> QuorixResult<IndexOpResult> {
        self.index_document_internal::<fn(SeqNo, PrimaryTerm, u64) -> QuorixResult<()>>(
            doc,
            nested_children,
            Some(stamp),
            None,
        )
    }

    /// Applies a delete of another copy or of the WAL under the `docIdLock` of the id.
    pub fn apply_replicated_delete(
        &self,
        id: &str,
        primary_term: PrimaryTerm,
        stamp: ReplicatedStamp,
        previous_version: u64,
        segment_location: Option<(SegmentUlid, u32)>,
    ) -> QuorixResult<Option<DeleteOpResult>> {
        let _lock = self.doc_locks.lock_salted(self.pool_id, id);
        self.doc_lock_acquisitions.fetch_add(1, Ordering::Relaxed);
        let _in_flight = self.begin_op();
        let applied = self.live_version_map.apply_replicated_delete(
            id,
            primary_term,
            stamp.seq_no,
            stamp.version,
            previous_version,
            segment_location,
        )?;
        if applied.is_some() {
            self.docs_deleted.fetch_add(1, Ordering::Relaxed);
        }
        Ok(applied)
    }

    /// Takes the sequence numbers that writes consumed without an operation (a failed WAL
    /// append or commit after the number was allocated). The caller records them as no-ops.
    pub fn take_burned_seq_nos(&self) -> Vec<SeqNo> {
        std::mem::take(
            &mut *self
                .burned_seq_nos
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner()),
        )
    }

    fn burn_seq_no(&self, seq_no: SeqNo) {
        self.burned_seq_nos
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .push(seq_no);
        self.live_version_map.mark_seq_no_completed(seq_no);
    }

    #[allow(clippy::type_complexity)]
    fn index_document_internal<F>(
        &self,
        doc: &DwptDocument<'_>,
        nested_children: &[crate::dwpt::NestedChild<'_>],
        forced: Option<ReplicatedStamp>,
        pre_wal: Option<F>,
    ) -> QuorixResult<IndexOpResult>
    where
        F: FnOnce(SeqNo, PrimaryTerm, u64) -> QuorixResult<()>,
    {
        if doc.op_type == DocOpType::Delete {
            return Err(QuorixError::IllegalArgument {
                reason: "DocOpType::Delete must be executed via DwptPool::delete_document"
                    .to_owned(),
            });
        }
        if doc.id.with_str(str::is_empty) {
            return Err(QuorixError::IllegalArgument {
                reason: "if _id is specified it must not be empty".to_owned(),
            });
        }
        let id_len = doc.id.with_str(str::len);
        if id_len > MAX_DOC_ID_BYTES {
            let id = doc.id.to_id_string();
            return Err(QuorixError::ActionRequestValidation {
                reason: format!(
                    "Validation Failed: 1: id [{id}] is too long, must be no longer than {MAX_DOC_ID_BYTES} bytes but was: {id_len};"
                ),
            });
        }

        let is_auto_fast_path = doc.id.is_auto_generated() && !doc.concurrency.has_precondition();
        let id_string = doc.id.to_id_string();

        // Under the `docIdLock` of an explicit id nobody else can introduce the id between this
        // validation and the commit below, so an id that was unknown now stays unknown and the
        // commit skips the lookup in the published segments.
        let mut presence = Presence::Unknown;
        let mut probed_version = 1;
        let _doc_lock = if is_auto_fast_path {
            None
        } else {
            let guard = self.doc_locks.lock_salted(self.pool_id, &id_string);
            self.doc_lock_acquisitions.fetch_add(1, Ordering::Relaxed);
            if forced.is_none() {
                let (version, _, probed) = self.live_version_map.validate_write_probe(
                    &id_string,
                    doc.op_type,
                    doc.concurrency,
                )?;
                presence = probed;
                probed_version = version;
            }
            Some(guard)
        };

        // Ensure backpressure bounds peak RAM strictly under `indexing_buffer_bytes`.
        // Replicated / WAL-replay writes (`forced.is_some()`) are already durable in the WAL and
        // must never fail with `RejectedExecution`.
        let (mut pre_flushed, mut auto_flushed_bytes) =
            self.apply_backpressure_if_needed(forced.is_none())?;

        let mut checkout = self.checkout_dwpt();
        let extra_src = doc.raw_source.len().saturating_add(1).saturating_add(
            nested_children
                .iter()
                .map(|(s, _, _)| s.len().saturating_add(1))
                .sum::<usize>(),
        );
        if checkout
            .buffer_mut()
            .would_overflow_source_growth(extra_src, self.flush_threshold_bytes)
        {
            let full_slot = checkout.slot_idx();
            drop(checkout);
            if let Some(info) = self.flush_slot_if_non_empty(full_slot)? {
                self.auto_flushes.fetch_add(1, Ordering::Relaxed);
                auto_flushed_bytes = auto_flushed_bytes.saturating_add(info.qseg_bytes_len);
                pre_flushed = Some(info);
            }
            checkout = self.checkout_dwpt();
        }
        let dwpt = checkout.buffer_mut();
        dwpt.validate_document(doc)?;

        let committed = if let Some(stamp) = forced {
            let committed = self.live_version_map.commit_replicated_write(
                &id_string,
                doc.primary_term,
                stamp.seq_no,
                stamp.version,
                presence,
            )?;
            let Some(committed) = committed else {
                self.live_version_map.mark_seq_no_completed(stamp.seq_no);
                return Ok(IndexOpResult {
                    id: id_string,
                    seq_no: stamp.seq_no,
                    primary_term: doc.primary_term,
                    version: stamp.version.unwrap_or(0),
                    result: IndexResultKind::Updated,
                    auto_flushed: pre_flushed,
                    auto_flushed_bytes,
                    stale: true,
                });
            };
            committed
        } else if let Some(pre_wal) = pre_wal {
            let seq_no = self.live_version_map.allocate_seq_no()?;
            let committed = pre_wal(seq_no, doc.primary_term, probed_version).and_then(|()| {
                if is_auto_fast_path {
                    self.live_version_map.commit_auto_generated_with_seq_no(
                        id_string.clone(),
                        doc.primary_term,
                        seq_no,
                    )
                } else {
                    self.live_version_map.commit_write_with_seq_no(
                        &id_string,
                        doc.op_type,
                        doc.concurrency,
                        doc.primary_term,
                        seq_no,
                        presence,
                    )
                }
            });
            match committed {
                Ok(committed) => {
                    debug_assert_eq!(committed.version, probed_version);
                    committed
                }
                Err(err) => {
                    // The number is consumed without an operation; completing it keeps the
                    // checkpoint from stalling behind a hole.
                    self.burn_seq_no(seq_no);
                    return Err(err);
                }
            }
        } else if is_auto_fast_path {
            self.auto_id_fast_path_ops.fetch_add(1, Ordering::Relaxed);
            self.live_version_map
                .commit_auto_generated(id_string.clone(), doc.primary_term)?
        } else {
            self.live_version_map.commit_write_hinted(
                &id_string,
                doc.op_type,
                doc.concurrency,
                doc.primary_term,
                presence,
            )?
        };

        let before_bytes = dwpt.estimated_bytes();
        let doc_res = if nested_children.is_empty() {
            dwpt.index_document_validated_owned_id(
                doc,
                id_string.clone(),
                committed.seq_no,
                committed.version,
            )
        } else {
            dwpt.index_document_with_nested_children(
                doc,
                nested_children,
                committed.seq_no,
                committed.version,
            )
        };
        match doc_res {
            Ok(_doc_id) => {
                let after_bytes = dwpt.estimated_bytes();
                let delta = after_bytes.saturating_sub(before_bytes);
                self.record_buffered_delta(delta);
                self.docs_indexed.fetch_add(1, Ordering::Relaxed);
                self.live_version_map
                    .mark_seq_no_completed(committed.seq_no);
            }
            Err(err) => {
                // The number is consumed without an operation: completing it keeps the
                // checkpoint from stalling, and the caller records it as a no-op.
                if forced.is_some() {
                    self.live_version_map
                        .mark_seq_no_completed(committed.seq_no);
                } else {
                    self.burn_seq_no(committed.seq_no);
                }
                drop(checkout);
                drop(_doc_lock);
                return Err(err);
            }
        }

        let hit_doc_limit = dwpt.doc_count() >= self.config.max_docs_per_dwpt;
        let slot_idx = checkout.slot_idx();
        drop(checkout);
        drop(_doc_lock);

        let mut auto_flushed = pre_flushed;
        let mut flush_failed = false;
        if hit_doc_limit {
            match self.flush_slot_if_non_empty(slot_idx) {
                Ok(Some(info)) => {
                    self.auto_flushes.fetch_add(1, Ordering::Relaxed);
                    auto_flushed_bytes = auto_flushed_bytes.saturating_add(info.qseg_bytes_len);
                    auto_flushed = Some(info);
                }
                Ok(None) => {}
                Err(err) => {
                    self.record_post_write_flush_error(&err);
                    flush_failed = true;
                }
            }
        }

        if !flush_failed {
            while self.active_buffered_bytes.load(Ordering::Acquire) >= self.flush_threshold_bytes {
                match self.flush_largest_internal(true) {
                    Ok(Some(info)) => {
                        auto_flushed_bytes = auto_flushed_bytes.saturating_add(info.qseg_bytes_len);
                        auto_flushed = Some(info);
                    }
                    Ok(None) => break,
                    Err(err) => {
                        self.record_post_write_flush_error(&err);
                        break;
                    }
                }
            }
        }

        Ok(IndexOpResult {
            id: id_string,
            seq_no: committed.seq_no,
            primary_term: committed.primary_term,
            version: committed.version,
            result: committed.result,
            auto_flushed,
            auto_flushed_bytes,
            stale: false,
        })
    }

    /// Executes a delete against `LiveVersionMap` under striped `docIdLock`.
    pub fn delete_document(
        &self,
        id: &str,
        primary_term: PrimaryTerm,
        concurrency: ConcurrencyCheck,
    ) -> QuorixResult<DeleteOpResult> {
        self.delete_document_internal::<fn(SeqNo, PrimaryTerm, u64) -> QuorixResult<()>>(
            id,
            primary_term,
            concurrency,
            None,
        )
        .map(|(res, _)| res)
    }

    /// Executes a delete after invoking `pre_wal(seq_no, primary_term, version)` before any
    /// in-memory version-map mutation when the delete allocates a sequence number.
    pub fn delete_document_with_pre_wal<F>(
        &self,
        id: &str,
        primary_term: PrimaryTerm,
        concurrency: ConcurrencyCheck,
        pre_wal: F,
    ) -> QuorixResult<DeleteOpResult>
    where
        F: FnOnce(SeqNo, PrimaryTerm, u64) -> QuorixResult<()>,
    {
        self.delete_document_internal(id, primary_term, concurrency, Some(pre_wal))
            .map(|(res, _)| res)
    }

    fn delete_document_internal<F>(
        &self,
        id: &str,
        primary_term: PrimaryTerm,
        concurrency: ConcurrencyCheck,
        pre_wal: Option<F>,
    ) -> QuorixResult<(DeleteOpResult, bool)>
    where
        F: FnOnce(SeqNo, PrimaryTerm, u64) -> QuorixResult<()>,
    {
        // Registered before the sequence number is allocated and kept until the tombstone is
        // recorded, so a commit cannot claim the delete as covered in between.
        //
        // The `docIdLock` comes first: a writer that holds it may wait at the refresh barrier,
        // which in turn waits for the deletes that are registered, so registering while
        // waiting for the lock could deadlock.
        let _lock = self.doc_locks.lock_salted(self.pool_id, id);
        self.doc_lock_acquisitions.fetch_add(1, Ordering::Relaxed);
        let _in_flight = self.begin_op();
        let res = if let Some(pre_wal) = pre_wal {
            if let Some(version) = self
                .live_version_map
                .delete_version_if_sequenced(id, concurrency)?
            {
                let seq_no = self.live_version_map.allocate_seq_no()?;
                let deleted = pre_wal(seq_no, primary_term, version).and_then(|()| {
                    self.live_version_map.delete_with_reserved_seq(
                        id,
                        primary_term,
                        concurrency,
                        Some(seq_no),
                    )
                });
                match deleted {
                    Ok(deleted) => deleted,
                    Err(err) => {
                        self.burn_seq_no(seq_no);
                        return Err(err);
                    }
                }
            } else {
                self.live_version_map.delete_with_reserved_seq(
                    id,
                    primary_term,
                    concurrency,
                    None,
                )?
            }
        } else {
            self.live_version_map
                .delete_with_reserved_seq(id, primary_term, concurrency, None)?
        };
        self.docs_deleted.fetch_add(1, Ordering::Relaxed);
        Ok((res, true))
    }

    /// Returns the highest sequence number `n` such that every operation up to `n` has left the
    /// write buffers: its document is in a segment that was flushed (the flush registers the
    /// segment before it stops counting as in flight), and no write or delete of it is still
    /// running. Operations above `n` may sit in a checked-out buffer, in an idle buffer or in a
    /// flush that has not finished, so a commit must not claim them as covered. `-1` means none.
    ///
    /// Read this before looking at which segments were flushed, never after: a flush that ends
    /// in between then still counts as in flight and merely lowers the result.
    pub fn unflushed_floor(&self) -> i64 {
        // Read first: a sequence number allocated later is above it and never claimed. A number
        // that is not completed (an operation of another copy that has not arrived yet) holds
        // the floor, because its operation will be logged and applied later.
        let mut floor = self
            .live_version_map
            .max_seq_no()
            .as_i64()
            .min(self.live_version_map.local_checkpoint().as_i64());
        let state = self
            .pool_state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        for (idx, slot) in state.slots.iter().enumerate() {
            match slot {
                DwptSlot::CheckedOut => floor = floor.min(state.checked_out_floors[idx]),
                DwptSlot::Idle(buf) => floor = floor.min(buf.seq_no_floor()),
                DwptSlot::Empty => {}
            }
        }
        for in_flight in &state.inflight_floors {
            floor = floor.min(*in_flight);
        }
        for buf in &state.failed_sealed {
            floor = floor.min(buf.seq_no_floor());
        }
        floor.min(state.lost_flush_floor)
    }

    /// Returns the floor below any sealed buffer that was lost without being retained for retry
    /// (see [`PoolState::lost_flush_floor`]), or `None` when none was lost. Failed flushes keep
    /// their buffers in memory and hold [`Self::unflushed_floor`] / [`Self::settled_seq_no`] down
    /// until a later flush succeeds.
    pub fn lost_flush_floor(&self) -> Option<i64> {
        let state = self
            .pool_state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        (state.lost_flush_floor != i64::MAX).then_some(state.lost_flush_floor)
    }

    /// [`Self::unflushed_floor`] that also stops below the oldest segment tombstone that no
    /// refresh applied yet. Everything up to the result is in flushed segments and its deletes
    /// and overwrites are registered, so only the live docs of published segments still have to
    /// absorb the pending tombstones.
    pub fn settled_seq_no(&self) -> i64 {
        // The pool is scanned first: a delete that finishes after the scan has recorded its
        // tombstone by the time the log is read, and one that is still running holds the floor.
        let unflushed = self.unflushed_floor();
        let pending = self.live_version_map.pending_tombstone_floor();
        unflushed.min(pending.saturating_sub(1))
    }

    /// Forgets the delete tombstones older than `gc_deletes_ms` that no unflushed document
    /// can still depend on. Safe to call while writes are buffered.
    pub fn prune_deleted(&self, gc_deletes_ms: u64) -> usize {
        let settled = self.unflushed_floor();
        self.live_version_map
            .prune_deleted_through(gc_deletes_ms, settled)
    }

    /// Returns the unique identifier assigned to this pool instance.
    #[inline]
    #[must_use]
    pub const fn pool_id(&self) -> u64 {
        self.pool_id
    }

    /// Registers this pool with its [`NodeWriteBudget`] so other pools can flush its largest
    /// idle buffer directly when the node hits its hard limit with no flush in flight.
    pub fn register_with_node_budget(self: &Arc<Self>) {
        if let Some(budget) = &self.config.node_budget {
            budget.register_flusher(self.pool_id, Arc::downgrade(self));
        }
    }

    /// Deterministically seals and flushes the largest idle non-empty DWPT buffer.
    pub fn flush_largest(&self) -> QuorixResult<Option<FlushedSegmentInfo>> {
        self.flush_largest_internal(false)
    }

    fn flush_largest_for_node_budget(&self) -> QuorixResult<Option<FlushedSegmentInfo>> {
        let sealed = {
            let mut state = self
                .pool_state
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if let Some(buf) = self.take_failed_sealed_one(&mut state) {
                buf
            } else {
                match self.take_largest_idle_non_empty(&mut state, None) {
                    Some((_idx, buf)) => {
                        state.in_flight_flushes += 1;
                        buf
                    }
                    None => return Ok(None),
                }
            }
        };
        let info = self.execute_sealed_flush(sealed)?;
        self.auto_flushes.fetch_add(1, Ordering::Relaxed);
        Ok(Some(info))
    }

    /// Flushes all idle non-empty DWPT buffers through the configured [`DwptFlushSink`] to make
    /// buffered writes visible for NRT readers.
    pub fn refresh(&self) -> QuorixResult<Vec<FlushedSegmentInfo>> {
        self.refresh_with_cut().map(|(flushed, _)| flushed)
    }

    /// Segments sealed since the last cut, as `(segment, seq_no floor)`. Their documents
    /// belong to operations after that cut, so a refresh must not register them even when they
    /// are flushed already: they are registered by the next refresh. Read this after listing
    /// the flushed segments; a commit must not claim a sequence number above the lowest floor
    /// as covered while one of them is unregistered.
    #[must_use]
    pub fn sealed_since_cut(&self) -> Vec<(SegmentUlid, i64)> {
        self.pool_state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .sealed_since_cut
            .clone()
    }

    /// ULIDs of the segments currently recorded in [`Self::sealed_since_cut`].
    #[must_use]
    pub fn sealed_since_cut_ulids(&self) -> std::collections::HashSet<SegmentUlid> {
        self.pool_state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .sealed_since_cut
            .iter()
            .map(|&(ulid, _)| ulid)
            .collect()
    }

    /// Returns `true` when `segments` mixes entries sealed after the last cut with entries
    /// from before it, so an unregistered merge cannot combine them across a refresh cut.
    #[must_use]
    pub fn mixes_sealed_since_cut(&self, segments: &[SegmentUlid]) -> bool {
        let state = self
            .pool_state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if state.sealed_since_cut.is_empty() {
            return false;
        }
        let mut saw_post = false;
        let mut saw_pre = false;
        for ulid in segments {
            if state.sealed_since_cut.iter().any(|&(u, _)| u == *ulid) {
                saw_post = true;
            } else {
                saw_pre = true;
            }
            if saw_post && saw_pre {
                return true;
            }
        }
        false
    }

    /// Transfers post-cut holdback and the lowest sequence-number floor from `retired` onto the
    /// merged segment `replacement` when an unregistered merge replaces post-cut segments.
    pub fn replace_sealed_since_cut(&self, retired: &[SegmentUlid], replacement: SegmentUlid) {
        let mut state = self
            .pool_state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let mut min_floor: Option<i64> = None;
        state.sealed_since_cut.retain(|&(ulid, floor)| {
            if retired.contains(&ulid) {
                min_floor = Some(min_floor.map_or(floor, |cur| cur.min(floor)));
                false
            } else {
                true
            }
        });
        if let Some(floor) = min_floor {
            state.sealed_since_cut.push((replacement, floor));
        }
    }

    /// Whether any buffer holds a document, or a buffer is checked out, retained after a failed
    /// flush, or being flushed.
    #[must_use]
    pub fn has_unflushed_documents(&self) -> bool {
        let state = self
            .pool_state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        !state.in_flight_segments.is_empty()
            || !state.failed_sealed.is_empty()
            || state.slots.iter().any(|slot| match slot {
                DwptSlot::Idle(buf) => !buf.is_empty(),
                DwptSlot::CheckedOut => true,
                DwptSlot::Empty => false,
            })
    }

    /// Establishes a point-in-time cut and flushes everything before it.
    ///
    /// The cut is a moment at which no write and no delete is running: every operation is
    /// either entirely before it or entirely after it. Returns the segments the refresh
    /// flushed and the NRT generation of the cut: tombstones of operations before the cut have
    /// a generation at or below it, later ones above it. When this returns, every operation
    /// before the cut is in a flushed segment whose documents are attached to the version map,
    /// including the buffers other threads sealed (auto flushes) before the cut.
    ///
    /// Buffers sealed after the cut are not part of this refresh (see
    /// [`Self::sealed_since_cut`]).
    pub fn refresh_with_cut(&self) -> QuorixResult<(Vec<FlushedSegmentInfo>, u64)> {
        let (failed_to_retry, to_flush, awaiting, generation) = self.cut();

        let mut flushed = Vec::with_capacity(failed_to_retry.len() + to_flush.len());
        // Retry retained failed buffers sequentially first so a still-broken disk fails once
        // without spawning parallel flush workers for newly sealed buffers.
        let mut failed_iter = failed_to_retry.into_iter();
        while let Some(sealed) = failed_iter.next() {
            match self.execute_sealed_flush(sealed) {
                Ok(info) => flushed.push(info),
                Err(err) => {
                    for remaining in failed_iter.chain(to_flush) {
                        self.restore_failed_sealed(remaining, None);
                    }
                    return Err(err);
                }
            }
        }

        if to_flush.len() > 1 && !cfg!(miri) {
            let results: Vec<QuorixResult<FlushedSegmentInfo>> = std::thread::scope(|scope| {
                let handles: Vec<_> = to_flush
                    .into_iter()
                    .map(|sealed| scope.spawn(move || self.execute_sealed_flush(sealed)))
                    .collect();
                handles
                    .into_iter()
                    .map(|h| {
                        h.join().unwrap_or_else(|_| {
                            Err(QuorixError::Internal {
                                reason: "parallel DWPT flush worker panicked".to_owned(),
                                caused_by: None,
                            })
                        })
                    })
                    .collect()
            });
            let mut first_err: Option<QuorixError> = None;
            for res in results {
                match res {
                    Ok(info) => flushed.push(info),
                    Err(err) => {
                        if first_err.is_none() {
                            first_err = Some(err);
                        }
                    }
                }
            }
            if let Some(err) = first_err {
                return Err(err);
            }
        } else {
            let mut iter = to_flush.into_iter();
            while let Some(sealed) = iter.next() {
                match self.execute_sealed_flush(sealed) {
                    Ok(info) => flushed.push(info),
                    Err(err) => {
                        for remaining in iter {
                            self.restore_failed_sealed(remaining, None);
                        }
                        return Err(err);
                    }
                }
            }
        }

        // The flushes other threads had in flight at the cut hold operations before it too.
        {
            let mut state = self
                .pool_state
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            while awaiting
                .iter()
                .any(|segment| state.in_flight_segments.contains(segment))
            {
                state = self
                    .pool_cv
                    .wait(state)
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
            }
            // If an in-flight flush from before the cut failed and returned to `failed_sealed`,
            // fail the refresh before purging superseded-version records that it still needs.
            let awaiting_failed = awaiting.iter().any(|segment| {
                state
                    .failed_sealed
                    .iter()
                    .any(|buf| buf.segment_ulid() == *segment)
            });
            if awaiting_failed {
                let reason = state
                    .last_failed_flush_error
                    .clone()
                    .unwrap_or_else(|| "an in-flight flush before the cut failed".to_owned());
                return Err(QuorixError::Io {
                    reason,
                    caused_by: None,
                });
            }
        }
        // Every flush that started before the cut has attached its documents: a superseded
        // version of an operation up to the cut that is still recorded belongs to a buffer
        // that was dropped.
        self.live_version_map.purge_superseded_through(generation);

        self.manual_refreshes.fetch_add(1, Ordering::Relaxed);
        self.live_version_map.bump_nrt_generation();
        Ok((flushed, generation))
    }

    /// Waits for the writers to leave the buffers, drains retained failed buffers, seals every
    /// non-empty buffer, and captures the NRT generation, all while new checkouts and deletes wait.
    /// Returns the failed buffers to retry, the newly sealed buffers, the segments whose flush was
    /// in flight already, and the generation of the cut.
    ///
    /// The barrier lasts for the indexing time of one document: a checkout covers a single
    /// document and a running delete a single version-map update. It is released on every path.
    /// Callers must not hold a checkout, and the writers must not wait for anything the caller
    /// holds while they hold one.
    fn cut(&self) -> (Vec<DwptBuffer>, Vec<DwptBuffer>, Vec<SegmentUlid>, u64) {
        self.barrier_waiters.fetch_add(1, Ordering::AcqRel);
        let _waiter = BarrierWaiterGuard { pool: self };
        {
            let mut state = self
                .pool_state
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            while state.barrier {
                state = self
                    .pool_cv
                    .wait(state)
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
            }
            state.barrier = true;
        }
        let _release = BarrierGuard { pool: self };
        let mut state = self
            .pool_state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        while state.running_ops > 0
            || state
                .slots
                .iter()
                .any(|slot| matches!(slot, DwptSlot::CheckedOut))
        {
            state = self
                .pool_cv
                .wait(state)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
        }
        let awaiting = state.in_flight_segments.clone();
        let failed = self.take_all_failed_sealed(&mut state);
        let mut sealed = Vec::new();
        while let Some((_idx, buf)) = self.take_largest_idle_non_empty(&mut state, None) {
            state.in_flight_flushes += 1;
            sealed.push(buf);
        }
        let generation = self.live_version_map.bump_nrt_generation();
        state.sealed_since_cut.clear();
        drop(state);
        (failed, sealed, awaiting, generation)
    }

    /// Async NRT refresh writing every retained failed buffer and idle non-empty DWPT directly to
    /// disk via [`StorageIo`] and pooled 4KB-aligned [`AlignedBuf`](quorix_storage::AlignedBuf)
    /// chunks.
    pub async fn refresh_to_storage<S: StorageIo>(
        &self,
        io: &S,
        buf_pool: &Arc<AlignedBufPool>,
        dir: &Path,
    ) -> QuorixResult<Vec<FlushedSegmentInfo>> {
        let sink = QsegFlushSink::in_memory();
        // Wrap every drained buffer in its own guard immediately so dropping this future mid-await
        // restores every remaining buffer instead of stranding its in-flight registration.
        let guards: Vec<InFlightFlushGuard<'_>> = {
            let mut state = self
                .pool_state
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let mut out = self.take_all_failed_sealed(&mut state);
            while let Some((_idx, buf)) = self.take_largest_idle_non_empty(&mut state, None) {
                state.in_flight_flushes += 1;
                out.push(buf);
            }
            out.into_iter()
                .map(|sealed| InFlightFlushGuard {
                    pool: self,
                    sealed_bytes: sealed.estimated_bytes(),
                    floor: sealed.seq_no_floor(),
                    segment: sealed.segment_ulid(),
                    sealed: Some(sealed),
                    last_error: None,
                    completed: false,
                })
                .collect()
        };
        let mut flushed = Vec::with_capacity(guards.len());
        for mut guard in guards {
            let info = match sink
                .flush_dwpt_to_storage(guard.buffer(), io, buf_pool, dir)
                .await
            {
                Ok(info) => info,
                Err(err) => {
                    guard.record_error(&err);
                    return Err(err);
                }
            };
            let primary_ids = guard.buffer().primary_ids();
            let cap = primary_ids
                .len()
                .min(crate::dwpt::version_map::FLUSH_DOC_BATCH);
            let mut batch_docs = Vec::with_capacity(cap);
            let mut batch_hashes = Vec::with_capacity(cap);
            for chunk in primary_ids.chunks(crate::dwpt::version_map::FLUSH_DOC_BATCH) {
                batch_docs.clear();
                batch_hashes.clear();
                for (id, entry) in chunk {
                    batch_docs.push((id.as_str(), entry.seq_no, entry.doc_id));
                    batch_hashes.push(crate::id_index::hash_doc_id(id));
                }
                self.live_version_map.attach_flushed_refs_with_hashes(
                    info.segment_ulid,
                    &batch_docs,
                    &batch_hashes,
                    false,
                );
            }
            guard.finish();
            flushed.push(info);
        }
        self.manual_refreshes.fetch_add(1, Ordering::Relaxed);
        self.live_version_map.bump_nrt_generation();
        Ok(flushed)
    }

    /// Flushes buffers while the pool is over its limits. Returns the last flushed segment and the
    /// total `.qseg` bytes of all segments flushed here. When `allow_reject` is `false` (already
    /// durable replica/WAL-replay ops), this may start a flush but never rejects with `429`.
    fn apply_backpressure_if_needed(
        &self,
        allow_reject: bool,
    ) -> QuorixResult<(Option<FlushedSegmentInfo>, u64)> {
        let mut last_flushed = None;
        let mut flushed_bytes = 0u64;
        let mut node_wait_deadline: Option<std::time::Instant> = None;
        loop {
            let active = self.active_buffered_bytes.load(Ordering::Acquire);
            let total = active.saturating_add(self.flushing_bytes.load(Ordering::Acquire));
            let own_over_threshold = active >= self.flush_threshold_bytes;
            let own_over_hard = total >= self.config.indexing_buffer_bytes;
            let node_decision = if own_over_threshold || own_over_hard {
                NodeFlushDecision::None
            } else {
                self.node_flush_decision(0)
            };
            if !own_over_threshold && !own_over_hard && node_decision == NodeFlushDecision::None {
                break;
            }
            if node_decision == NodeFlushDecision::WaitForRoom {
                if !allow_reject {
                    break;
                }
                let budget = self.config.node_budget.as_ref().expect("node budget set");
                let deadline = *node_wait_deadline
                    .get_or_insert_with(|| std::time::Instant::now() + budget.wait_timeout);
                budget.wait_for_room_or_permit(deadline, false)?;
                continue;
            }
            let node_permit = if matches!(
                node_decision,
                NodeFlushDecision::Flush | NodeFlushDecision::FlushLargest
            ) {
                let budget = self.config.node_budget.as_ref().expect("node budget set");
                match budget.try_acquire_flush_permit() {
                    Some(permit) => Some(permit),
                    None => {
                        if allow_reject && budget.buffered() >= budget.limit() {
                            let deadline = *node_wait_deadline.get_or_insert_with(|| {
                                std::time::Instant::now() + budget.wait_timeout
                            });
                            budget.wait_for_room_or_permit(deadline, true)?;
                            continue;
                        }
                        break;
                    }
                }
            } else {
                None
            };
            if node_decision == NodeFlushDecision::FlushLargest {
                let budget = self.config.node_budget.as_ref().expect("node budget set");
                let flushed = budget.flush_largest_other(self.pool_id)?;
                drop(node_permit);
                if let Some(info) = flushed {
                    if quorix_common::memory_trim::pressure_active() && budget.should_request_trim()
                    {
                        quorix_common::memory_trim::request_collect();
                        quorix_common::memory_trim::run_requested_collect();
                    }
                    flushed_bytes = flushed_bytes.saturating_add(info.qseg_bytes_len);
                    last_flushed = Some(info);
                    continue;
                }
                if !own_over_threshold && !own_over_hard {
                    break;
                }
                continue;
            }
            let is_node_flush = node_permit.is_some();
            let sealed = {
                let mut state = self
                    .pool_state
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                let active = self.active_buffered_bytes.load(Ordering::Acquire);
                let total = active.saturating_add(self.flushing_bytes.load(Ordering::Acquire));
                let over_threshold = active >= self.flush_threshold_bytes || is_node_flush;
                let over_hard_limit = total >= self.config.indexing_buffer_bytes;
                if !over_threshold && !over_hard_limit {
                    break;
                }
                let allow_tiny_node_flush = is_node_flush
                    && self
                        .config
                        .node_budget
                        .as_ref()
                        .is_some_and(|b| b.buffered() >= b.limit());
                let min_bytes = if allow_tiny_node_flush {
                    None
                } else {
                    Some(self.flush_min_bytes(active))
                };
                if let Some(buf) = self.take_failed_sealed_one(&mut state) {
                    Some(buf)
                } else if over_threshold
                    && let Some((_idx, buf)) =
                        self.take_largest_idle_non_empty(&mut state, min_bytes)
                {
                    state.in_flight_flushes += 1;
                    Some(buf)
                } else if over_hard_limit && state.in_flight_flushes > 0 {
                    // Stall only when active + flushing reaches the hard indexing buffer limit.
                    drop(node_permit);
                    let _state = self
                        .pool_cv
                        .wait(state)
                        .unwrap_or_else(|poisoned| poisoned.into_inner());
                    continue;
                } else if over_hard_limit
                    && let Some((_idx, buf)) = self.take_largest_idle_non_empty(&mut state, None)
                {
                    state.in_flight_flushes += 1;
                    Some(buf)
                } else {
                    None
                }
            };
            match sealed {
                Some(buf) => {
                    let info = self.execute_sealed_flush(buf)?;
                    drop(node_permit);
                    if is_node_flush
                        && quorix_common::memory_trim::pressure_active()
                        && self
                            .config
                            .node_budget
                            .as_ref()
                            .is_some_and(|b| b.should_request_trim())
                    {
                        quorix_common::memory_trim::request_collect();
                        quorix_common::memory_trim::run_requested_collect();
                    }
                    self.auto_flushes.fetch_add(1, Ordering::Relaxed);
                    flushed_bytes = flushed_bytes.saturating_add(info.qseg_bytes_len);
                    last_flushed = Some(info);
                }
                None => break,
            }
        }
        Ok((last_flushed, flushed_bytes))
    }

    fn flush_largest_internal(
        &self,
        count_as_auto: bool,
    ) -> QuorixResult<Option<FlushedSegmentInfo>> {
        let min_bytes = count_as_auto.then(|| self.min_threshold_flush_bytes());
        let sealed = {
            let mut state = self
                .pool_state
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            // Re-check under the pool lock so concurrent writers crossing the threshold do not
            // cascade and flush buffers after another writer already lowered active bytes.
            if count_as_auto
                && self.active_buffered_bytes.load(Ordering::Acquire) < self.flush_threshold_bytes
            {
                return Ok(None);
            }
            if let Some(buf) = self.take_failed_sealed_one(&mut state) {
                buf
            } else {
                match self.take_largest_idle_non_empty(&mut state, min_bytes) {
                    Some((_idx, buf)) => {
                        state.in_flight_flushes += 1;
                        buf
                    }
                    None => return Ok(None),
                }
            }
        };
        let info = self.execute_sealed_flush(sealed)?;
        if count_as_auto {
            self.auto_flushes.fetch_add(1, Ordering::Relaxed);
        }
        Ok(Some(info))
    }

    fn flush_slot_if_non_empty(&self, slot_idx: usize) -> QuorixResult<Option<FlushedSegmentInfo>> {
        let sealed = {
            let mut state = self
                .pool_state
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let should_take = matches!(
                state.slots.get(slot_idx),
                Some(DwptSlot::Idle(buf)) if !buf.is_empty()
            );
            if !should_take {
                return Ok(None);
            }
            let prev = std::mem::replace(&mut state.slots[slot_idx], DwptSlot::Empty);
            let DwptSlot::Idle(buf) = prev else {
                return Ok(None);
            };
            self.move_active_to_flushing(buf.estimated_bytes());
            state.in_flight_flushes += 1;
            state.note_sealed(buf.segment_ulid(), buf.seq_no_floor());
            *buf
        };
        self.execute_sealed_flush(sealed).map(Some)
    }

    fn execute_sealed_flush(&self, sealed: DwptBuffer) -> QuorixResult<FlushedSegmentInfo> {
        let mut guard = InFlightFlushGuard {
            pool: self,
            sealed_bytes: sealed.estimated_bytes(),
            floor: sealed.seq_no_floor(),
            segment: sealed.segment_ulid(),
            sealed: Some(sealed),
            last_error: None,
            completed: false,
        };
        let info = match self.flush_sink.flush_dwpt(guard.buffer()) {
            Ok(info) => info,
            Err(err) => {
                guard.record_error(&err);
                return Err(err);
            }
        };
        let primary_ids = guard.buffer().primary_ids();
        let remap = info.doc_remap.as_deref();
        let batch_size = crate::dwpt::version_map::FLUSH_DOC_BATCH;
        let cap = primary_ids.len().min(batch_size);
        let mut batch_docs: Vec<(&str, SeqNo, u32)> = Vec::with_capacity(cap);
        let mut batch_hashes: Vec<u64> = Vec::with_capacity(cap);
        if primary_ids.len() <= batch_size {
            for (id, entry) in primary_ids {
                let doc_id = match remap {
                    Some(map) => map
                        .get(entry.doc_id as usize)
                        .copied()
                        .unwrap_or(entry.doc_id),
                    None => entry.doc_id,
                };
                if doc_id != crate::merge::DELETED_DOC_ID {
                    batch_docs.push((id.as_str(), entry.seq_no, doc_id));
                    batch_hashes.push(crate::id_index::hash_doc_id(id));
                }
            }
            self.live_version_map.attach_flushed_refs_with_hashes(
                info.segment_ulid,
                &batch_docs,
                &batch_hashes,
                true,
            );
            self.flush_sink.segment_attached_streaming(
                info.segment_ulid,
                &mut |emit| emit(&batch_docs, &batch_hashes),
                Some(&batch_hashes),
            );
        } else {
            for chunk in primary_ids.chunks(batch_size) {
                batch_docs.clear();
                batch_hashes.clear();
                for (id, entry) in chunk {
                    let doc_id = match remap {
                        Some(map) => map
                            .get(entry.doc_id as usize)
                            .copied()
                            .unwrap_or(entry.doc_id),
                        None => entry.doc_id,
                    };
                    if doc_id != crate::merge::DELETED_DOC_ID {
                        batch_docs.push((id.as_str(), entry.seq_no, doc_id));
                        batch_hashes.push(crate::id_index::hash_doc_id(id));
                    }
                }
                self.live_version_map.attach_flushed_refs_with_hashes(
                    info.segment_ulid,
                    &batch_docs,
                    &batch_hashes,
                    false,
                );
            }
            self.live_version_map.bump_nrt_generation();
            self.flush_sink.segment_attached_streaming(
                info.segment_ulid,
                &mut |emit| {
                    for chunk in primary_ids.chunks(batch_size) {
                        batch_docs.clear();
                        batch_hashes.clear();
                        for (id, entry) in chunk {
                            let doc_id = match remap {
                                Some(map) => map
                                    .get(entry.doc_id as usize)
                                    .copied()
                                    .unwrap_or(entry.doc_id),
                                None => entry.doc_id,
                            };
                            if doc_id != crate::merge::DELETED_DOC_ID {
                                batch_docs.push((id.as_str(), entry.seq_no, doc_id));
                                batch_hashes.push(crate::id_index::hash_doc_id(id));
                            }
                        }
                        emit(&batch_docs, &batch_hashes);
                    }
                },
                None,
            );
        }
        guard.finish();
        Ok(info)
    }

    fn take_all_failed_sealed(&self, state: &mut PoolState) -> Vec<DwptBuffer> {
        if state.failed_sealed.is_empty() {
            return Vec::new();
        }
        let bufs = std::mem::take(&mut state.failed_sealed);
        state.last_failed_flush_error = None;
        for buf in &bufs {
            self.move_active_to_flushing(buf.estimated_bytes());
            state.in_flight_flushes += 1;
            state.note_inflight(buf.segment_ulid(), buf.seq_no_floor());
        }
        bufs
    }

    fn take_failed_sealed_one(&self, state: &mut PoolState) -> Option<DwptBuffer> {
        if state.failed_sealed.is_empty() {
            return None;
        }
        let buf = state.failed_sealed.remove(0);
        if state.failed_sealed.is_empty() {
            state.last_failed_flush_error = None;
        }
        self.move_active_to_flushing(buf.estimated_bytes());
        state.in_flight_flushes += 1;
        state.note_inflight(buf.segment_ulid(), buf.seq_no_floor());
        Some(buf)
    }

    fn take_largest_idle_non_empty(
        &self,
        state: &mut PoolState,
        min_bytes_if_multiple: Option<usize>,
    ) -> Option<(usize, DwptBuffer)> {
        let mut best: Option<(usize, usize)> = None;
        let mut idle_non_empty_count = 0usize;
        let mut checked_out_count = 0usize;
        for (idx, slot) in state.slots.iter().enumerate() {
            match slot {
                DwptSlot::Idle(buf) if !buf.is_empty() => {
                    idle_non_empty_count += 1;
                    let bytes = buf.estimated_bytes();
                    let is_better = match best {
                        None => true,
                        Some((_, best_bytes)) => bytes > best_bytes,
                    };
                    if is_better {
                        best = Some((idx, bytes));
                    }
                }
                DwptSlot::CheckedOut => {
                    checked_out_count += 1;
                }
                DwptSlot::Empty | DwptSlot::Idle(_) => {}
            }
        }
        let (target_idx, best_bytes) = best?;
        if let Some(min_bytes) = min_bytes_if_multiple
            && best_bytes < min_bytes
            && (idle_non_empty_count > 1 || checked_out_count > 0)
        {
            return None;
        }
        let prev = std::mem::replace(&mut state.slots[target_idx], DwptSlot::Empty);
        match prev {
            DwptSlot::Idle(buf) => {
                self.move_active_to_flushing(buf.estimated_bytes());
                // Registered under the same lock that sealed the buffer, so no observer sees
                // its documents neither in a slot nor in flight.
                state.note_sealed(buf.segment_ulid(), buf.seq_no_floor());
                Some((target_idx, *buf))
            }
            DwptSlot::Empty | DwptSlot::CheckedOut => None,
        }
    }

    fn move_active_to_flushing(&self, sealed_bytes: usize) {
        // Add to flushing first so `active + flushing` never transiently under-counts.
        let new_flushing = self
            .flushing_bytes
            .fetch_add(sealed_bytes, Ordering::AcqRel)
            .saturating_add(sealed_bytes);
        let mut prev = self.active_buffered_bytes.load(Ordering::Acquire);
        let new_active = loop {
            let next = prev.saturating_sub(sealed_bytes);
            match self.active_buffered_bytes.compare_exchange_weak(
                prev,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break next,
                Err(observed) => prev = observed,
            }
        };
        self.report_to_node_budget(new_active, new_active.saturating_add(new_flushing));
    }

    fn move_flushing_to_active(&self, sealed_bytes: usize) {
        // Add to active first so `active + flushing` never transiently under-counts.
        let new_active = self
            .active_buffered_bytes
            .fetch_add(sealed_bytes, Ordering::AcqRel)
            .saturating_add(sealed_bytes);
        let mut prev = self.flushing_bytes.load(Ordering::Acquire);
        let new_flushing = loop {
            let next = prev.saturating_sub(sealed_bytes);
            match self.flushing_bytes.compare_exchange_weak(
                prev,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break next,
                Err(observed) => prev = observed,
            }
        };
        self.report_to_node_budget(new_active, new_active.saturating_add(new_flushing));
    }

    fn new_empty_dwpt(&self) -> DwptBuffer {
        let ulid = {
            let mut rng = self
                .ulid_rng
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            SegmentUlid::generate(&DynClock(Arc::clone(&self.clock)), &mut *rng)
        };
        let mut dwpt = DwptBuffer::with_analyzer(
            ulid,
            self.default_analyzer_name.clone(),
            Arc::clone(&self.default_analyzer),
        )
        .with_schema_version(self.config.schema_version)
        .with_positions_offsets(self.config.store_positions_offsets);
        for (field_id, name, analyzer) in &self.field_analyzers {
            dwpt.set_field_analyzer(*field_id, name.clone(), Arc::clone(analyzer));
        }
        {
            let disabled = self
                .disabled_doc_values
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            for &field_id in disabled.iter() {
                dwpt.set_field_doc_values(field_id, false);
            }
        }
        {
            let disabled = self
                .disabled_indexed
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            for &field_id in disabled.iter() {
                dwpt.set_field_indexed(field_id, false);
            }
        }
        {
            let skipped = self
                .skip_term_dict_fields
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            for &field_id in skipped.iter() {
                dwpt.set_field_skip_term_dict(field_id, true);
            }
        }
        {
            let options = self
                .text_options
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            for (field_id, opts) in options.iter() {
                dwpt.set_field_text_options(*field_id, opts.clone());
            }
        }
        dwpt
    }

    /// Marks the start of a write request on this thread. A request that runs alone continues in
    /// the buffer that holds the most data, whichever thread serves it, so the documents of a
    /// client that writes one request after the other stay in order and in one segment.
    pub fn begin_write(&self) -> WriteScope<'_> {
        if self.active_writes.fetch_add(1, Ordering::AcqRel) == 0 {
            let state = self
                .pool_state
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let fullest = state
                .slots
                .iter()
                .enumerate()
                .filter_map(|(idx, slot)| match slot {
                    DwptSlot::Idle(buf) if !buf.is_empty() => Some((buf.estimated_bytes(), idx)),
                    _ => None,
                })
                .max_by_key(|&(bytes, idx)| (bytes, std::cmp::Reverse(idx)));
            drop(state);
            if let Some((_, idx)) = fullest {
                THREAD_SLOT_HINT.with(|cell| cell.set((self.pool_id, idx)));
            }
        }
        WriteScope { pool: self }
    }

    fn preferred_slot(&self, slot_count: usize) -> usize {
        let cached = THREAD_SLOT_HINT.with(|cell| cell.get());
        if cached.0 == self.pool_id {
            return cached.1 % slot_count;
        }
        let mut state = self
            .pool_state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let assigned = state.next_slot_hint % slot_count;
        state.next_slot_hint = state.next_slot_hint.wrapping_add(1);
        drop(state);
        THREAD_SLOT_HINT.with(|cell| cell.set((self.pool_id, assigned)));
        assigned
    }

    /// Floor of a buffer that was just checked out: its holder allocates every further sequence
    /// number after this point, so each is above the highest one allocated so far.
    ///
    /// Waits while a refresh establishes its cut, so a delete is either complete before the cut
    /// or starts after it. Call it only after the `docIdLock` of the id is held and before the
    /// sequence number is allocated.
    fn begin_op(&self) -> OpFloorGuard<'_> {
        let mut state = self
            .pool_state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        while state.barrier {
            state = self
                .pool_cv
                .wait(state)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
        }
        let floor = self.live_version_map.max_seq_no().as_i64();
        state.inflight_floors.push(floor);
        state.running_ops += 1;
        OpFloorGuard { pool: self, floor }
    }

    fn checkout_floor(&self, buf: &DwptBuffer) -> i64 {
        buf.seq_no_floor()
            .min(self.live_version_map.max_seq_no().as_i64())
    }

    fn checkout_dwpt(&self) -> CheckoutGuard<'_> {
        let preferred = self.preferred_slot(self.config.max_active_dwpts);
        let mut state = self
            .pool_state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());

        loop {
            if state.barrier {
                state = self
                    .pool_cv
                    .wait(state)
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                continue;
            }
            let len = state.slots.len();
            match state.slots[preferred] {
                DwptSlot::Idle(_) => {
                    let DwptSlot::Idle(buf) =
                        std::mem::replace(&mut state.slots[preferred], DwptSlot::CheckedOut)
                    else {
                        unreachable!();
                    };
                    state.checked_out_floors[preferred] = self.checkout_floor(&buf);
                    return CheckoutGuard {
                        pool: self,
                        slot_idx: preferred,
                        buffer: Some(*buf),
                    };
                }
                DwptSlot::Empty => {
                    state.slots[preferred] = DwptSlot::CheckedOut;
                    state.checked_out_floors[preferred] =
                        self.live_version_map.max_seq_no().as_i64();
                    drop(state);
                    // Allocate outside `pool_state` to keep lock ordering consistent with
                    // `set_field_*` (which lock field settings before `pool_state`).
                    let buf = self.new_empty_dwpt();
                    return CheckoutGuard {
                        pool: self,
                        slot_idx: preferred,
                        buffer: Some(buf),
                    };
                }
                DwptSlot::CheckedOut => {}
            }

            // Prefer reusing an existing idle slot before allocating a fresh DWPT buffer.
            let mut first_empty = None;
            for offset in 1..len {
                let idx = (preferred + offset) % len;
                match state.slots[idx] {
                    DwptSlot::Idle(_) => {
                        let DwptSlot::Idle(buf) =
                            std::mem::replace(&mut state.slots[idx], DwptSlot::CheckedOut)
                        else {
                            unreachable!();
                        };
                        state.checked_out_floors[idx] = self.checkout_floor(&buf);
                        // The thread keeps the slot it had to take: two writers that wanted the
                        // same slot stop alternating documents in one buffer, which would
                        // interleave unrelated documents inside a segment and lose the locality
                        // of the ingest order.
                        THREAD_SLOT_HINT.with(|cell| cell.set((self.pool_id, idx)));
                        return CheckoutGuard {
                            pool: self,
                            slot_idx: idx,
                            buffer: Some(*buf),
                        };
                    }
                    DwptSlot::Empty if first_empty.is_none() => {
                        first_empty = Some(idx);
                    }
                    DwptSlot::Empty | DwptSlot::CheckedOut => {}
                }
            }

            if let Some(idx) = first_empty {
                state.slots[idx] = DwptSlot::CheckedOut;
                state.checked_out_floors[idx] = self.live_version_map.max_seq_no().as_i64();
                drop(state);
                let buf = self.new_empty_dwpt();
                THREAD_SLOT_HINT.with(|cell| cell.set((self.pool_id, idx)));
                return CheckoutGuard {
                    pool: self,
                    slot_idx: idx,
                    buffer: Some(buf),
                };
            }

            state = self
                .pool_cv
                .wait(state)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
        }
    }

    /// Returns a failed sealed buffer to `failed_sealed`, moving its bytes back to
    /// `active_buffered_bytes` so memory accounting, `node_budget`, and `unflushed_floor` stay
    /// accurate until a later flush succeeds.
    fn restore_failed_sealed(&self, sealed: DwptBuffer, error: Option<String>) {
        let sealed_bytes = sealed.estimated_bytes();
        let floor = sealed.seq_no_floor();
        let segment = sealed.segment_ulid();
        self.move_flushing_to_active(sealed_bytes);
        let mut state = self
            .pool_state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        state.in_flight_flushes = state.in_flight_flushes.saturating_sub(1);
        state.release_sealed(segment, floor);
        state.failed_sealed.push(sealed);
        if let Some(reason) = error {
            state.last_failed_flush_error = Some(reason);
        }
        self.pool_cv.notify_all();
    }

    /// Records a post-write auto-flush error without failing the already-buffered document.
    fn record_post_write_flush_error(&self, err: &QuorixError) {
        self.auto_flush_failures.fetch_add(1, Ordering::Relaxed);
        eprintln!(
            "component=dwpt_pool event=post_write_auto_flush_failed index={} shard={} error={err}",
            self.config.index_name,
            self.config.shard_id.as_u32()
        );
    }

    /// Ends the accounting of one sealed buffer. `lost` is `true` when the buffer was dropped
    /// without a flushed segment: its floor then stays in the pool (see
    /// [`PoolState::lost_flush_floor`]).
    fn release_flush_accounting(
        &self,
        sealed_bytes: usize,
        floor: i64,
        segment: SegmentUlid,
        lost: bool,
    ) {
        let mut prev = self.flushing_bytes.load(Ordering::Acquire);
        let next = loop {
            let next = prev.saturating_sub(sealed_bytes);
            match self.flushing_bytes.compare_exchange_weak(
                prev,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break next,
                Err(observed) => prev = observed,
            }
        };
        let active = self.active_buffered_bytes.load(Ordering::Acquire);
        self.report_to_node_budget(active, active.saturating_add(next));
        let mut state = self
            .pool_state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        state.in_flight_flushes = state.in_flight_flushes.saturating_sub(1);
        state.release_sealed(segment, floor);
        if lost {
            state.lost_flush_floor = state.lost_flush_floor.min(floor);
        }
        self.pool_cv.notify_all();
    }

    /// Tells the node budget (if any) how many active and total bytes this pool buffers now.
    /// Each pool keeps what it reported last, so concurrent reports add up to the current total.
    fn report_to_node_budget(&self, active: usize, total: usize) {
        if let Some(budget) = &self.config.node_budget {
            let prev_active = self.node_reported_active.swap(active, Ordering::AcqRel);
            budget.adjust_active(self.pool_id, prev_active, active);
            let previous = self.node_reported_bytes.swap(total, Ordering::AcqRel);
            budget.adjust(previous, total);
        }
    }

    fn node_flush_decision(&self, extra_active: usize) -> NodeFlushDecision {
        let Some(budget) = self.config.node_budget.as_ref() else {
            return NodeFlushDecision::None;
        };
        let active = self
            .active_buffered_bytes
            .load(Ordering::Acquire)
            .saturating_add(extra_active);
        budget.flush_decision(self.pool_id, active, extra_active)
    }

    fn node_wants_flush_with(&self, extra_active: usize) -> bool {
        self.node_flush_decision(extra_active) != NodeFlushDecision::None
    }
}

/// Holds one checked-out [`DwptBuffer`] across a short batch of documents on a single worker.
///
/// The lock order matches single-document indexing: `doc_locks` is never blocked on while a
/// checkout is held. If `try_lock` sees contention on a stripe, the checkout is released first.
pub struct DwptBatch<'a> {
    pool: &'a DwptPool,
    checkout: Option<CheckoutGuard<'a>>,
    docs_in_checkout: usize,
    delta_in_checkout: usize,
    uncommitted_delta: usize,
}

impl DwptBatch<'_> {
    fn commit_uncommitted(&mut self) {
        let delta = std::mem::take(&mut self.uncommitted_delta);
        self.pool.record_buffered_delta(delta);
    }

    fn release_checkout(&mut self) {
        self.commit_uncommitted();
        self.checkout = None;
        self.docs_in_checkout = 0;
        self.delta_in_checkout = 0;
    }

    /// Indexes one document through this batch's reusable DWPT checkout.
    pub fn index_document(&mut self, doc: &DwptDocument<'_>) -> QuorixResult<IndexOpResult> {
        let id_len = doc.id.with_str(str::len);
        if id_len > MAX_DOC_ID_BYTES {
            let id = doc.id.to_id_string();
            return Err(QuorixError::ActionRequestValidation {
                reason: format!(
                    "Validation Failed: 1: id [{id}] is too long, must be no longer than {MAX_DOC_ID_BYTES} bytes but was: {id_len};"
                ),
            });
        }

        let is_auto_fast_path = doc.id.is_auto_generated() && !doc.concurrency.has_precondition();
        let id_string = doc.id.to_id_string();

        let mut pre_flushed = None;
        let mut auto_flushed_bytes = 0u64;
        if self.checkout.is_some() {
            let barrier = self.pool.barrier_waiters.load(Ordering::Acquire) > 0;
            let active_est = self
                .pool
                .active_buffered_bytes
                .load(Ordering::Acquire)
                .saturating_add(self.uncommitted_delta);
            let total_est =
                active_est.saturating_add(self.pool.flushing_bytes.load(Ordering::Acquire));
            let need_backpressure = active_est >= self.pool.flush_threshold_bytes
                || total_est >= self.pool.config.indexing_buffer_bytes
                || self.pool.node_wants_flush_with(self.uncommitted_delta);
            if barrier || need_backpressure {
                self.release_checkout();
                if need_backpressure {
                    let (pf, afb) = self.pool.apply_backpressure_if_needed(true)?;
                    pre_flushed = pf;
                    auto_flushed_bytes = afb;
                }
            }
        }

        let mut presence = Presence::Unknown;
        let _doc_lock = if is_auto_fast_path {
            None
        } else {
            let guard = if self.checkout.is_some() {
                if let Some(guard) = self
                    .pool
                    .doc_locks
                    .try_lock_salted(self.pool.pool_id, &id_string)
                {
                    guard
                } else {
                    self.release_checkout();
                    self.pool
                        .doc_locks
                        .lock_salted(self.pool.pool_id, &id_string)
                }
            } else {
                self.pool
                    .doc_locks
                    .lock_salted(self.pool.pool_id, &id_string)
            };
            self.pool
                .doc_lock_acquisitions
                .fetch_add(1, Ordering::Relaxed);
            let (_, _, probed) = self.pool.live_version_map.validate_write_probe(
                &id_string,
                doc.op_type,
                doc.concurrency,
            )?;
            presence = probed;
            Some(guard)
        };

        if self.checkout.is_none() {
            let (pf, afb) = self.pool.apply_backpressure_if_needed(true)?;
            if pf.is_some() {
                pre_flushed = pf;
            }
            auto_flushed_bytes = auto_flushed_bytes.saturating_add(afb);
            self.checkout = Some(self.pool.checkout_dwpt());
        }

        let extra_src = doc.raw_source.len().saturating_add(1);
        let overflow_slot = self.checkout.as_mut().and_then(|c| {
            c.buffer_mut()
                .would_overflow_source_growth(extra_src, self.pool.flush_threshold_bytes)
                .then(|| c.slot_idx())
        });
        if let Some(full_slot) = overflow_slot {
            self.release_checkout();
            if let Some(info) = self.pool.flush_slot_if_non_empty(full_slot)? {
                self.pool.auto_flushes.fetch_add(1, Ordering::Relaxed);
                auto_flushed_bytes = auto_flushed_bytes.saturating_add(info.qseg_bytes_len);
                pre_flushed = Some(info);
            }
            self.checkout = Some(self.pool.checkout_dwpt());
        }

        let (slot_idx, doc_res, delta, hit_doc_limit, committed) = {
            let checkout = self.checkout.as_mut().expect("checkout initialized above");
            let slot_idx = checkout.slot_idx();
            let dwpt = checkout.buffer_mut();
            dwpt.validate_document(doc)?;

            let committed = if is_auto_fast_path {
                self.pool
                    .auto_id_fast_path_ops
                    .fetch_add(1, Ordering::Relaxed);
                self.pool
                    .live_version_map
                    .commit_auto_generated(id_string.clone(), doc.primary_term)?
            } else {
                self.pool.live_version_map.commit_write_hinted(
                    &id_string,
                    doc.op_type,
                    doc.concurrency,
                    doc.primary_term,
                    presence,
                )?
            };

            let before_bytes = dwpt.estimated_bytes();
            let res = dwpt.index_document_validated_owned_id(
                doc,
                id_string.clone(),
                committed.seq_no,
                committed.version,
            );
            let delta = dwpt.estimated_bytes().saturating_sub(before_bytes);
            let hit_doc_limit = dwpt.doc_count() >= self.pool.config.max_docs_per_dwpt;
            (slot_idx, res, delta, hit_doc_limit, committed)
        };

        match doc_res {
            Ok(_doc_id) => {
                self.uncommitted_delta = self.uncommitted_delta.saturating_add(delta);
                self.delta_in_checkout = self.delta_in_checkout.saturating_add(delta);
                self.docs_in_checkout += 1;
                self.pool.docs_indexed.fetch_add(1, Ordering::Relaxed);
                self.pool
                    .live_version_map
                    .mark_seq_no_completed(committed.seq_no);
                if self.uncommitted_delta >= BATCH_COMMIT_DELTA_BYTES {
                    self.commit_uncommitted();
                }
            }
            Err(err) => {
                self.pool.burn_seq_no(committed.seq_no);
                self.release_checkout();
                drop(_doc_lock);
                return Err(err);
            }
        }

        let barrier = self.pool.barrier_waiters.load(Ordering::Acquire) > 0;
        let over_batch = self.docs_in_checkout >= BATCH_MAX_DOCS
            || self.delta_in_checkout >= BATCH_MAX_DELTA_BYTES;
        let active_est = self
            .pool
            .active_buffered_bytes
            .load(Ordering::Acquire)
            .saturating_add(self.uncommitted_delta);
        let need_flush = hit_doc_limit || active_est >= self.pool.flush_threshold_bytes;
        let mut auto_flushed = pre_flushed;

        if barrier || over_batch || need_flush {
            self.release_checkout();
            drop(_doc_lock);
            let mut flush_failed = false;
            if hit_doc_limit {
                match self.pool.flush_slot_if_non_empty(slot_idx) {
                    Ok(Some(info)) => {
                        self.pool.auto_flushes.fetch_add(1, Ordering::Relaxed);
                        auto_flushed_bytes = auto_flushed_bytes.saturating_add(info.qseg_bytes_len);
                        auto_flushed = Some(info);
                    }
                    Ok(None) => {}
                    Err(err) => {
                        self.pool.record_post_write_flush_error(&err);
                        flush_failed = true;
                    }
                }
            }
            if !flush_failed {
                while self.pool.active_buffered_bytes.load(Ordering::Acquire)
                    >= self.pool.flush_threshold_bytes
                {
                    match self.pool.flush_largest_internal(true) {
                        Ok(Some(info)) => {
                            auto_flushed_bytes =
                                auto_flushed_bytes.saturating_add(info.qseg_bytes_len);
                            auto_flushed = Some(info);
                        }
                        Ok(None) => break,
                        Err(err) => {
                            self.pool.record_post_write_flush_error(&err);
                            break;
                        }
                    }
                }
            }
        }

        Ok(IndexOpResult {
            id: id_string,
            seq_no: committed.seq_no,
            primary_term: committed.primary_term,
            version: committed.version,
            result: committed.result,
            auto_flushed,
            auto_flushed_bytes,
            stale: false,
        })
    }
}

impl Drop for DwptBatch<'_> {
    fn drop(&mut self) {
        self.release_checkout();
    }
}

impl Drop for DwptPool {
    fn drop(&mut self) {
        self.report_to_node_budget(0, 0);
        if let Some(budget) = &self.config.node_budget {
            budget.unregister_pool(self.pool_id);
        }
    }
}

/// Lasts for one write request (see [`DwptPool::begin_write`]).
#[derive(Debug)]
pub struct WriteScope<'a> {
    pool: &'a DwptPool,
}

impl Drop for WriteScope<'_> {
    fn drop(&mut self) {
        self.pool.active_writes.fetch_sub(1, Ordering::AcqRel);
    }
}

struct CheckoutGuard<'a> {
    pool: &'a DwptPool,
    slot_idx: usize,
    buffer: Option<DwptBuffer>,
}

impl CheckoutGuard<'_> {
    #[inline]
    fn slot_idx(&self) -> usize {
        self.slot_idx
    }

    #[inline]
    fn buffer_mut(&mut self) -> &mut DwptBuffer {
        self.buffer.as_mut().expect("checked-out buffer present")
    }
}

impl Drop for CheckoutGuard<'_> {
    fn drop(&mut self) {
        if let Some(buf) = self.buffer.take() {
            let mut state = self
                .pool
                .pool_state
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            state.slots[self.slot_idx] = DwptSlot::Idle(Box::new(buf));
            self.pool.pool_cv.notify_all();
        }
    }
}

/// Keeps the floor of a running delete in the pool state (see [`DwptPool::unflushed_floor`]).
struct OpFloorGuard<'a> {
    pool: &'a DwptPool,
    floor: i64,
}

impl Drop for OpFloorGuard<'_> {
    fn drop(&mut self) {
        let mut state = self
            .pool
            .pool_state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        state.release_floor(self.floor);
        state.running_ops = state.running_ops.saturating_sub(1);
        self.pool.pool_cv.notify_all();
    }
}

/// Decrements `barrier_waiters` on every path out of [`DwptPool::cut`].
struct BarrierWaiterGuard<'a> {
    pool: &'a DwptPool,
}

impl Drop for BarrierWaiterGuard<'_> {
    fn drop(&mut self) {
        self.pool.barrier_waiters.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Clears the refresh barrier when dropped, on every path out of [`DwptPool::cut`].
struct BarrierGuard<'a> {
    pool: &'a DwptPool,
}

impl Drop for BarrierGuard<'_> {
    fn drop(&mut self) {
        let mut state = self
            .pool
            .pool_state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        state.barrier = false;
        self.pool.pool_cv.notify_all();
    }
}

struct InFlightFlushGuard<'a> {
    pool: &'a DwptPool,
    sealed_bytes: usize,
    floor: i64,
    segment: SegmentUlid,
    sealed: Option<DwptBuffer>,
    last_error: Option<String>,
    completed: bool,
}

impl InFlightFlushGuard<'_> {
    #[inline]
    fn buffer(&self) -> &DwptBuffer {
        self.sealed
            .as_ref()
            .expect("in-flight sealed buffer present")
    }

    fn record_error(&mut self, err: &QuorixError) {
        self.last_error = Some(err.to_string());
    }

    fn finish(mut self) {
        self.completed = true;
        drop(self.sealed.take());
        self.pool
            .release_flush_accounting(self.sealed_bytes, self.floor, self.segment, false);
    }
}

impl Drop for InFlightFlushGuard<'_> {
    fn drop(&mut self) {
        if !self.completed {
            if let Some(sealed) = self.sealed.take() {
                self.pool
                    .restore_failed_sealed(sealed, self.last_error.take());
            } else {
                // Defensive fallback if the buffer was somehow taken without completing.
                self.pool.release_flush_accounting(
                    self.sealed_bytes,
                    self.floor,
                    self.segment,
                    true,
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dwpt::buffer::DwptFieldValue;
    use crate::id_index::DocumentId;
    use quorix_common::{MemoryProfile, SimClock, SimRng};

    fn test_pool(buffer_bytes: usize, max_dwpts: usize) -> (DwptPool, Arc<QsegFlushSink>) {
        let cfg = DwptPoolConfig::new("logs", ShardId::new(0), buffer_bytes)
            .with_max_active_dwpts(max_dwpts)
            .with_doc_lock_stripes(64)
            .with_version_map_shards(16);
        let sink = Arc::new(QsegFlushSink::in_memory());
        let clock: Arc<dyn QuorixClock> = Arc::new(SimClock::new(1_700_000_000_000));
        let pool = DwptPool::with_clock_and_rng(
            cfg,
            Arc::clone(&sink) as Arc<dyn DwptFlushSink>,
            clock,
            Box::new(SimRng::from_seed(11)),
            Box::new(SimRng::from_seed(22)),
        )
        .expect("pool");
        (pool, sink)
    }

    fn pool_with_budget(
        name: &str,
        budget: &Arc<NodeWriteBudget>,
        pool_bytes: usize,
    ) -> (DwptPool, Arc<QsegFlushSink>) {
        let cfg = DwptPoolConfig::new(name, ShardId::new(0), pool_bytes)
            .with_max_active_dwpts(1)
            .with_doc_lock_stripes(64)
            .with_version_map_shards(16)
            .with_node_budget(Arc::clone(budget));
        let sink = Arc::new(QsegFlushSink::in_memory());
        let clock: Arc<dyn QuorixClock> = Arc::new(SimClock::new(1_700_000_000_000));
        let pool = DwptPool::with_clock_and_rng(
            cfg,
            Arc::clone(&sink) as Arc<dyn DwptFlushSink>,
            clock,
            Box::new(SimRng::from_seed(11)),
            Box::new(SimRng::from_seed(22)),
        )
        .expect("pool");
        (pool, sink)
    }

    fn index_filler(pool: &DwptPool, id: &str, len: usize) {
        let payload = vec![b'a'; len];
        pool.index_document(&DwptDocument {
            id: DocumentId::user_provided(id.to_owned()).expect("id"),
            op_type: DocOpType::Index,
            concurrency: ConcurrencyCheck::None,
            primary_term: PrimaryTerm::INITIAL,
            fields: &[],
            raw_source: &payload,
        })
        .expect("index");
    }

    #[test]
    fn node_budget_sums_the_buffers_of_all_pools_and_releases_them_on_drop() {
        let budget = NodeWriteBudget::new(64 * 1024 * 1024);
        let (first, _sink_a) = pool_with_budget("a", &budget, 32 * 1024 * 1024);
        let (second, _sink_b) = pool_with_budget("b", &budget, 32 * 1024 * 1024);
        index_filler(&first, "a-1", 4096);
        index_filler(&second, "b-1", 8192);
        let expected = first.active_buffered_bytes()
            + first.flushing_bytes()
            + second.active_buffered_bytes()
            + second.flushing_bytes();
        assert!(expected > 0);
        assert_eq!(budget.buffered(), expected);

        let first_total = first.active_buffered_bytes() + first.flushing_bytes();
        drop(first);
        assert_eq!(budget.buffered(), expected - first_total);
        drop(second);
        assert_eq!(budget.buffered(), 0);
    }

    #[test]
    fn node_budget_over_threshold_flushes_the_writing_pool() {
        // Pool ceilings are far above the node budget, so only the node total can trigger a flush.
        let budget = NodeWriteBudget::new(64 * 1024);
        let (pool, _sink) = pool_with_budget("busy", &budget, 64 * 1024 * 1024);
        for i in 0..200 {
            index_filler(&pool, &format!("d-{i}"), 4096);
        }
        assert!(
            pool.stats().auto_flushes > 0,
            "the node budget must make the pool flush"
        );
        assert!(budget.buffered() < 4 * budget.limit());
    }

    #[test]
    fn node_budget_flushes_largest_pools_first_then_small_pools() {
        let budget = NodeWriteBudget::new(10 * 1024 * 1024);
        let (large, _sink_l) = pool_with_budget("large", &budget, 64 * 1024 * 1024);
        while large.active_buffered_bytes() < 4 * 1024 * 1024 {
            index_filler(&large, "l-grow", 128 * 1024);
        }
        assert!(
            large.active_buffered_bytes() < 8 * 1024 * 1024,
            "large pool ({}) must stay below 80% node flush threshold before smalls arrive",
            large.active_buffered_bytes()
        );
        assert_eq!(large.stats().auto_flushes, 0);
        let mut smalls = Vec::new();
        for p in 0..64 {
            if budget.active() > budget.limit() {
                break;
            }
            let (small, sink) = pool_with_budget(&format!("s-{p}"), &budget, 64 * 1024 * 1024);
            index_filler(&small, "d-0", 128 * 1024);
            smalls.push((small, sink));
        }
        assert!(budget.active() > budget.limit(), "budget must be exceeded");
        for (small, _) in &smalls {
            assert_eq!(
                small.stats().auto_flushes,
                0,
                "small pools must not flush while a much larger pool exists"
            );
        }
        // Writing to the large pool triggers its flush first.
        index_filler(&large, "l-trigger", 128 * 1024);
        assert!(
            large.stats().auto_flushes > 0,
            "largest pool must flush when node budget is exceeded"
        );
        drop(large);

        // With only small pools left (all below old `limit / 16 = 640 KiB`), pushing past the
        // node limit must flush small pools down to the floor so active bytes stay bounded.
        for round in 0..3 {
            for p in 0..40 {
                if smalls.len() <= p {
                    let (small, sink) =
                        pool_with_budget(&format!("s-{p}"), &budget, 64 * 1024 * 1024);
                    smalls.push((small, sink));
                }
                index_filler(&smalls[p].0, &format!("r{round}-d"), 150 * 1024);
            }
        }
        let small_flushes: u64 = smalls.iter().map(|(p, _)| p.stats().auto_flushes).sum();
        assert!(
            small_flushes > 0,
            "small pools must flush once only small pools remain and node budget is exceeded"
        );
        assert!(
            budget.active() < budget.limit() * 2,
            "active bytes ({}) must stay bounded near limit ({})",
            budget.active(),
            budget.limit()
        );
    }

    #[test]
    fn config_wires_memory_budget_and_validates_bounds() {
        let budget = MemoryBudget::from_total_bytes(64 * 1024 * 1024, MemoryProfile::LogsIngest);
        let cfg = DwptPoolConfig::from_memory_budget("metrics", ShardId::new(2), &budget);
        assert_eq!(
            cfg.indexing_buffer_bytes as u64,
            budget.indexing_buffer_bytes
        );
        assert_eq!(
            cfg.flush_threshold_bytes(),
            ((budget.indexing_buffer_bytes as f64) * 0.80) as usize
        );
        cfg.validate().expect("valid config");

        assert!(
            DwptPoolConfig::new("", ShardId::new(0), 4096)
                .validate()
                .is_err()
        );
        assert!(
            DwptPoolConfig::new("x", ShardId::new(0), 0)
                .validate()
                .is_err()
        );
        assert!(
            DwptPoolConfig::new("x", ShardId::new(0), 4096)
                .with_flush_threshold_ratio(0.0)
                .validate()
                .is_err()
        );
        assert!(
            DwptPoolConfig::new("x", ShardId::new(0), 4096)
                .with_flush_threshold_ratio(1.01)
                .validate()
                .is_err()
        );
        assert!(
            DwptPoolConfig::new("x", ShardId::new(0), 4096)
                .with_max_active_dwpts(0)
                .validate()
                .is_err()
        );
        assert!(
            DwptPoolConfig::new("x", ShardId::new(0), 4096)
                .with_max_docs_per_dwpt(0)
                .validate()
                .is_err()
        );
    }

    #[test]
    fn auto_id_fast_path_skips_doc_lock_and_largest_dwpt_flushes_first() {
        let (pool, sink) = test_pool(1024 * 1024, 3);
        let auto_id = pool.next_auto_id();
        let doc_id = DocumentId::auto_generated(auto_id);
        let auto_str = doc_id.to_id_string();
        // Hold the exact stripe lock belonging to `auto_id` to prove zero lock acquisition.
        let held = pool.doc_locks.lock_salted(pool.pool_id, &auto_str);
        let fields = [(FieldId::new(0), "msg", DwptFieldValue::Text("hello world"))];
        let res = pool
            .index_document(&DwptDocument {
                id: doc_id,
                op_type: DocOpType::Index,
                concurrency: ConcurrencyCheck::None,
                primary_term: PrimaryTerm::INITIAL,
                fields: &fields,
                raw_source: br#"{"msg":"hello world"}"#,
            })
            .expect("auto-id index succeeds without docIdLock");
        drop(held);

        assert_eq!(res.seq_no.as_i64(), 0);
        assert_eq!(res.result, IndexResultKind::Created);
        assert_eq!(pool.stats().auto_id_fast_path_ops, 1);
        assert_eq!(pool.stats().doc_lock_acquisitions, 0);

        // Manually populate slots 0, 1, 2 with distinct sizes and confirm slot 1 (largest) flushes first.
        let (largest_ulid, largest_bytes) = {
            let mut created = [None, None, None];
            for item in &mut created {
                *item = Some(pool.new_empty_dwpt());
            }
            let mut state = pool.pool_state.lock().expect("state");
            let sizes = [(0usize, 128usize), (1usize, 4096usize), (2usize, 512usize)];
            let mut added = 0usize;
            let mut target_ulid = SegmentUlid::from_bytes([0; 16]);
            let mut target_bytes = 0usize;
            for (slot_idx, payload_len) in sizes {
                if matches!(state.slots[slot_idx], DwptSlot::Empty) {
                    state.slots[slot_idx] =
                        DwptSlot::Idle(Box::new(created[slot_idx].take().expect("buf")));
                }
                let DwptSlot::Idle(buf) = &mut state.slots[slot_idx] else {
                    panic!("expected idle slot {slot_idx}");
                };
                let before = buf.estimated_bytes();
                let payload = vec![b'a'; payload_len];
                let d = DwptDocument {
                    id: DocumentId::user_provided(format!("slot-{slot_idx}")).expect("id"),
                    op_type: DocOpType::Index,
                    concurrency: ConcurrencyCheck::None,
                    primary_term: PrimaryTerm::INITIAL,
                    fields: &[],
                    raw_source: &payload,
                };
                buf.index_document(&d, SeqNo::new(10 + slot_idx as u64).expect("seq"), 1)
                    .expect("index into slot");
                let after = buf.estimated_bytes();
                added += after - before;
                if slot_idx == 1 {
                    target_ulid = buf.segment_ulid();
                    target_bytes = after;
                }
            }
            pool.active_buffered_bytes
                .fetch_add(added, Ordering::AcqRel);
            (target_ulid, target_bytes)
        };

        let flushed = pool
            .flush_largest()
            .expect("flush largest")
            .expect("non-empty");
        assert_eq!(flushed.segment_ulid, largest_ulid);
        assert_eq!(flushed.bytes_flushed, largest_bytes);
        assert_eq!(sink.flushed_count(), 1);

        let rest = pool.refresh().expect("refresh remaining");
        assert_eq!(rest.len(), 2);
        assert_eq!(pool.total_buffered_bytes(), 0);
        assert_eq!(pool.active_buffered_bytes(), 0);
        assert_eq!(pool.flushing_bytes(), 0);
        assert_eq!(sink.flushed_count(), 3);
    }

    #[test]
    fn auto_flush_largest_skips_when_active_drops_below_threshold() {
        let (pool, sink) = test_pool(64 * 1024, 2);
        let threshold = pool.flush_threshold_bytes();
        // Fill two slots: below threshold together, each above min_threshold_flush_bytes.
        let add_to_slot = |slot_idx: usize, id: &str, len: usize| {
            let maybe_fresh = pool.new_empty_dwpt();
            let mut state = pool.pool_state.lock().expect("state");
            if matches!(state.slots[slot_idx], DwptSlot::Empty) {
                state.slots[slot_idx] = DwptSlot::Idle(Box::new(maybe_fresh));
            }
            let DwptSlot::Idle(buf) = &mut state.slots[slot_idx] else {
                panic!("expected idle slot {slot_idx}");
            };
            let before = buf.estimated_bytes();
            let payload = vec![b'x'; len];
            buf.index_document(
                &user_doc(id, &payload),
                SeqNo::new(slot_idx as u64).expect("seq"),
                1,
            )
            .expect("index into slot");
            let delta = buf.estimated_bytes() - before;
            pool.active_buffered_bytes
                .fetch_add(delta, Ordering::AcqRel);
        };

        add_to_slot(0, "a", 20 * 1024);
        add_to_slot(1, "b", 12 * 1024);
        assert!(pool.active_buffered_bytes() < threshold);
        assert!(
            pool.flush_largest_internal(true)
                .expect("auto flush below threshold")
                .is_none()
        );
        assert_eq!(sink.flushed_count(), 0);

        add_to_slot(0, "a2", 24 * 1024);
        assert!(pool.active_buffered_bytes() >= threshold);
        assert!(
            pool.flush_largest_internal(true)
                .expect("first auto flush above threshold")
                .is_some()
        );
        assert_eq!(sink.flushed_count(), 1);
        assert!(pool.active_buffered_bytes() < threshold);

        // Simulates a second writer that observed active >= threshold before the first flush.
        assert!(
            pool.flush_largest_internal(true)
                .expect("second auto flush after threshold cleared")
                .is_none()
        );
        assert_eq!(sink.flushed_count(), 1);
    }

    #[test]
    fn concurrent_writers_past_threshold_produce_bounded_segments() {
        let buffer_bytes = 64 * 1024;
        let max_dwpts = 4;
        let writers = 8usize;
        let docs_per_writer = 64usize;
        let payload_len = 1024usize;
        let (pool, sink) = test_pool(buffer_bytes, max_dwpts);
        let threshold = pool.flush_threshold_bytes();

        std::thread::scope(|scope| {
            for wid in 0..writers {
                let pool_ref = &pool;
                scope.spawn(move || {
                    let payload = vec![b'x'; payload_len];
                    for i in 0..docs_per_writer {
                        let doc_id = DocumentId::user_provided(format!("w-{wid}-{i}")).expect("id");
                        pool_ref
                            .index_document(&DwptDocument {
                                id: doc_id,
                                op_type: DocOpType::Index,
                                concurrency: ConcurrencyCheck::None,
                                primary_term: PrimaryTerm::INITIAL,
                                fields: &[],
                                raw_source: &payload,
                            })
                            .expect("index document");
                    }
                });
            }
        });

        let _ = pool.refresh().expect("final refresh");
        let total_docs_bytes = writers * docs_per_writer * payload_len;
        let max_expected_segments = 4 * (total_docs_bytes / threshold) + 8;
        let actual_segments = sink.flushed_count();

        assert_eq!(pool.active_buffered_bytes(), 0);
        assert_eq!(pool.flushing_bytes(), 0);
        assert_eq!(pool.total_buffered_bytes(), 0);
        assert!(
            actual_segments >= 1,
            "expected at least one flushed segment"
        );
        assert!(
            actual_segments <= max_expected_segments,
            "flush cascade detected: produced {actual_segments} segments (limit {max_expected_segments})"
        );
    }
    fn user_doc<'a>(id: &str, payload: &'a [u8]) -> DwptDocument<'a> {
        DwptDocument {
            id: DocumentId::user_provided(id.to_owned()).expect("id"),
            op_type: DocOpType::Index,
            concurrency: ConcurrencyCheck::None,
            primary_term: PrimaryTerm::INITIAL,
            fields: &[],
            raw_source: payload,
        }
    }

    #[test]
    fn settled_seq_no_stays_below_a_checked_out_buffer() {
        let (pool, sink) = test_pool(32 * 1024 * 1024, 2);
        index_filler(&pool, "a", 64);
        assert_eq!(
            pool.settled_seq_no(),
            -1,
            "an idle buffer is not flushed yet"
        );
        let mut observed = None;
        pool.index_document_with_pre_wal(&user_doc("b", b"{}"), |seq_no, _, _| {
            assert_eq!(seq_no.as_i64(), 1);
            // The buffer holding seq 0 is checked out by this very write, so nothing may be
            // claimed as flushed. A refresh cannot run here: its cut waits for every checkout.
            observed = Some(pool.settled_seq_no());
            Ok(())
        })
        .expect("index with pre-wal");
        assert_eq!(observed, Some(-1));
        assert_eq!(sink.flushed_count(), 0);

        assert_eq!(pool.refresh().expect("refresh").len(), 1);
        assert_eq!(pool.settled_seq_no(), 1);
    }

    #[test]
    fn settled_seq_no_holds_while_a_delete_is_running() {
        let (pool, _sink) = test_pool(32 * 1024 * 1024, 1);
        index_filler(&pool, "a", 64);
        pool.refresh().expect("refresh");
        let mut observed = None;
        pool.delete_document_with_pre_wal(
            "a",
            PrimaryTerm::INITIAL,
            ConcurrencyCheck::None,
            |seq_no, _, _| {
                assert_eq!(seq_no.as_i64(), 1);
                observed = Some(pool.settled_seq_no());
                Ok(())
            },
        )
        .expect("delete");
        assert_eq!(
            observed,
            Some(0),
            "the running delete (seq 1) is not settled"
        );
        // The delete hides a flushed document: its tombstone stays pending for the refresh.
        assert_eq!(pool.settled_seq_no(), 0);
    }

    #[test]
    fn a_lone_writer_fills_one_buffer_from_any_thread() {
        let (pool, _sink) = test_pool(32 * 1024 * 1024, 4);
        let write = |id: &str| {
            std::thread::scope(|scope| {
                scope
                    .spawn(|| {
                        let _scope = pool.begin_write();
                        index_filler(&pool, id, 16);
                        THREAD_SLOT_HINT.with(Cell::get).1
                    })
                    .join()
                    .expect("writer")
            })
        };
        let first = write("a");
        assert_eq!([write("b"), write("c")], [first, first]);
        // Next to another request a thread gets a buffer of its own.
        let _other = pool.begin_write();
        assert_ne!(write("d"), first);
    }

    #[test]
    fn a_writer_that_cannot_get_its_slot_keeps_the_one_it_took() {
        let (pool, _sink) = test_pool(32 * 1024 * 1024, 4);
        let held = pool.checkout_dwpt();
        let taken = held.slot_idx();
        let pool_id = pool.pool_id;
        // A second writer that prefers the held slot falls back to another one and keeps it,
        // so the two stop alternating documents in one buffer.
        let (first, second, hint) = std::thread::scope(|scope| {
            scope
                .spawn(|| {
                    THREAD_SLOT_HINT.with(|cell| cell.set((pool_id, taken)));
                    let first = pool.checkout_dwpt().slot_idx();
                    let second = pool.checkout_dwpt().slot_idx();
                    (first, second, THREAD_SLOT_HINT.with(Cell::get))
                })
                .join()
                .expect("writer")
        });
        assert_ne!(first, taken, "the held slot is not handed out twice");
        assert_eq!(second, first, "the writer keeps its fallback slot");
        assert_eq!(hint, (pool_id, first));
        drop(held);
    }

    struct FailingSink;

    impl DwptFlushSink for FailingSink {
        fn flush_dwpt(&self, _dwpt: &DwptBuffer) -> QuorixResult<FlushedSegmentInfo> {
            Err(QuorixError::Internal {
                reason: "simulated flush failure".to_owned(),
                caused_by: None,
            })
        }
    }

    #[test]
    fn settled_seq_no_stays_below_documents_of_a_failed_flush() {
        let cfg = DwptPoolConfig::new("logs", ShardId::new(0), 32 * 1024 * 1024)
            .with_max_active_dwpts(1)
            .with_doc_lock_stripes(64)
            .with_version_map_shards(16);
        let clock: Arc<dyn QuorixClock> = Arc::new(SimClock::new(1_700_000_000_000));
        let pool = DwptPool::with_clock_and_rng(
            cfg,
            Arc::new(FailingSink) as Arc<dyn DwptFlushSink>,
            clock,
            Box::new(SimRng::from_seed(11)),
            Box::new(SimRng::from_seed(22)),
        )
        .expect("pool");
        index_filler(&pool, "a", 64);
        index_filler(&pool, "b", 64);
        assert_eq!(pool.lost_flush_floor(), None);
        assert!(pool.refresh().is_err(), "the sink fails");
        // The buffer with seq 0 and 1 is retained in memory, not lost, and still pins the floor.
        assert_eq!(pool.lost_flush_floor(), None);
        assert_eq!(pool.settled_seq_no(), -1);
        assert!(pool.active_buffered_bytes() > 0);
        assert_eq!(pool.flushing_bytes(), 0);
        index_filler(&pool, "c", 64);
        assert!(pool.refresh().is_err(), "the sink still fails");
        assert_eq!(
            pool.settled_seq_no(),
            -1,
            "later flushes do not lift the floor of the retained failed buffer"
        );
    }

    type FlushHook = Arc<dyn Fn(SegmentUlid) + Send + Sync>;

    struct ToggleFailSink {
        inner: QsegFlushSink,
        fail: std::sync::atomic::AtomicBool,
        fail_ulid: Mutex<Option<SegmentUlid>>,
        on_flush: Mutex<Option<FlushHook>>,
    }

    impl ToggleFailSink {
        fn new(fail: bool) -> Arc<Self> {
            Arc::new(Self {
                inner: QsegFlushSink::in_memory(),
                fail: std::sync::atomic::AtomicBool::new(fail),
                fail_ulid: Mutex::new(None),
                on_flush: Mutex::new(None),
            })
        }

        fn set_fail(&self, fail: bool) {
            self.fail.store(fail, Ordering::Release);
        }

        fn set_fail_ulid(&self, ulid: Option<SegmentUlid>) {
            *self.fail_ulid.lock().unwrap_or_else(|p| p.into_inner()) = ulid;
        }

        fn set_on_flush(&self, hook: impl Fn(SegmentUlid) + Send + Sync + 'static) {
            *self.on_flush.lock().unwrap_or_else(|p| p.into_inner()) = Some(Arc::new(hook));
        }

        fn clear_on_flush(&self) {
            *self.on_flush.lock().unwrap_or_else(|p| p.into_inner()) = None;
        }
    }

    impl DwptFlushSink for ToggleFailSink {
        fn flush_dwpt(&self, dwpt: &DwptBuffer) -> QuorixResult<FlushedSegmentInfo> {
            let ulid = dwpt.segment_ulid();
            let hook = self
                .on_flush
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .clone();
            if let Some(f) = hook {
                f(ulid);
            }
            let targeted = self
                .fail_ulid
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .is_some_and(|target| target == ulid);
            if self.fail.load(Ordering::Acquire) || targeted {
                return Err(QuorixError::Io {
                    reason: "injected flush failure".to_owned(),
                    caused_by: None,
                });
            }
            self.inner.flush_dwpt(dwpt)
        }
    }

    #[test]
    fn failed_flush_retains_buffer_for_reads_and_retries_on_next_refresh() {
        let cfg = DwptPoolConfig::new("logs", ShardId::new(0), 32 * 1024 * 1024)
            .with_max_active_dwpts(2)
            .with_doc_lock_stripes(64)
            .with_version_map_shards(16);
        let sink = ToggleFailSink::new(true);
        let clock: Arc<dyn QuorixClock> = Arc::new(SimClock::new(1_700_000_000_000));
        let pool = DwptPool::with_clock_and_rng(
            cfg,
            Arc::clone(&sink) as Arc<dyn DwptFlushSink>,
            clock,
            Box::new(SimRng::from_seed(11)),
            Box::new(SimRng::from_seed(22)),
        )
        .expect("pool");

        let a = pool
            .index_document(&user_doc("a", br#"{"n":1}"#))
            .expect("index a");
        let b = pool
            .index_document(&user_doc("b", br#"{"n":2}"#))
            .expect("index b");

        // Fail twice in a row.
        assert!(pool.refresh_with_cut().is_err());
        assert!(pool.refresh_with_cut().is_err());
        assert!(pool.has_unflushed_documents());
        assert_eq!(pool.unflushed_docs_and_bytes().0, 2);
        assert!(pool.active_buffered_bytes() > 0);
        assert_eq!(pool.flushing_bytes(), 0);
        assert_eq!(pool.settled_seq_no(), -1);
        assert_eq!(
            pool.read_unflushed_source("a", a.seq_no).as_deref(),
            Some(br#"{"n":1}"#.as_slice())
        );
        assert_eq!(
            pool.read_unflushed_source("b", b.seq_no).as_deref(),
            Some(br#"{"n":2}"#.as_slice())
        );
        let mut collected = Vec::new();
        pool.collect_unflushed_sources(|id, seq, _| collected.push((id, seq)));
        collected.sort();
        assert_eq!(
            collected,
            vec![
                ("a".to_owned(), a.seq_no.as_i64()),
                ("b".to_owned(), b.seq_no.as_i64()),
            ]
        );

        sink.set_fail(false);
        let (flushed, _) = pool.refresh_with_cut().expect("recovery refresh");
        assert_eq!(flushed.len(), 1);
        assert!(!pool.has_unflushed_documents());
        assert_eq!(pool.unflushed_docs_and_bytes(), (0, 0));
        assert_eq!(pool.active_buffered_bytes(), 0);
        assert_eq!(pool.flushing_bytes(), 0);
        assert_eq!(pool.settled_seq_no(), b.seq_no.as_i64());
        assert_eq!(sink.inner.flushed_count(), 1);
    }

    #[test]
    fn delete_and_update_of_doc_in_kept_buffer_converge_without_resurrection() {
        let cfg = DwptPoolConfig::new("logs", ShardId::new(0), 32 * 1024 * 1024)
            .with_max_active_dwpts(1)
            .with_doc_lock_stripes(64)
            .with_version_map_shards(16);
        let sink = ToggleFailSink::new(true);
        let clock: Arc<dyn QuorixClock> = Arc::new(SimClock::new(1_700_000_000_000));
        let pool = DwptPool::with_clock_and_rng(
            cfg,
            Arc::clone(&sink) as Arc<dyn DwptFlushSink>,
            clock,
            Box::new(SimRng::from_seed(31)),
            Box::new(SimRng::from_seed(32)),
        )
        .expect("pool");

        pool.index_document(&user_doc("keep", br#"{"v":1}"#))
            .expect("keep");
        let upd_v1 = pool
            .index_document(&user_doc("upd", br#"{"v":1}"#))
            .expect("upd v1");
        pool.index_document(&user_doc("del", br#"{"v":1}"#))
            .expect("del v1");
        assert!(pool.refresh_with_cut().is_err());

        let upd_v2 = pool
            .index_document(&user_doc("upd", br#"{"v":2}"#))
            .expect("upd v2");
        let del_res = pool
            .delete_document("del", PrimaryTerm::INITIAL, ConcurrencyCheck::None)
            .expect("delete del");
        let vmap = pool.live_version_map();
        assert!(vmap.get("del").expect("del entry").deleted);
        assert_eq!(vmap.get("upd").expect("upd entry").seq_no, upd_v2.seq_no);
        assert_eq!(
            pool.read_unflushed_source("upd", upd_v2.seq_no).as_deref(),
            Some(br#"{"v":2}"#.as_slice())
        );
        assert_eq!(
            pool.prune_deleted(0),
            0,
            "retained failed buffer pins unflushed_floor so delete tombstones are not pruned"
        );

        sink.set_fail(false);
        let (flushed, generation) = pool.refresh_with_cut().expect("recovery refresh");
        assert_eq!(flushed.len(), 2);
        let tombstones = vmap.drain_tombstones_through(generation);
        assert_eq!(
            tombstones.len(),
            2,
            "both superseded upd v1 and deleted del v1 must emit tombstones"
        );
        assert_eq!(vmap.superseded_len(), 0);
        assert_eq!(vmap.get("upd").expect("upd live").seq_no, upd_v2.seq_no);
        assert_ne!(upd_v1.seq_no, upd_v2.seq_no);
        assert!(vmap.get("del").expect("del dead").deleted);
        assert_eq!(pool.settled_seq_no(), del_res.seq_no.as_i64());
    }

    #[test]
    fn backpressure_and_node_budget_count_kept_buffer_and_fail_without_hanging() {
        let budget = NodeWriteBudget::new(64 * 1024);
        let cfg = DwptPoolConfig::new("logs", ShardId::new(0), 64 * 1024)
            .with_max_active_dwpts(1)
            .with_doc_lock_stripes(64)
            .with_version_map_shards(16)
            .with_node_budget(Arc::clone(&budget));
        let sink = ToggleFailSink::new(true);
        let clock: Arc<dyn QuorixClock> = Arc::new(SimClock::new(1_700_000_000_000));
        let pool = DwptPool::with_clock_and_rng(
            cfg,
            Arc::clone(&sink) as Arc<dyn DwptFlushSink>,
            clock,
            Box::new(SimRng::from_seed(41)),
            Box::new(SimRng::from_seed(42)),
        )
        .expect("pool");

        let filler = vec![b'a'; 24 * 1024];
        let src = format!(r#"{{"p":"{}"}}"#, std::str::from_utf8(&filler).unwrap());
        pool.index_document(&user_doc("d1", src.as_bytes()))
            .expect("d1 fits below threshold");
        assert!(pool.refresh_with_cut().is_err());
        let kept = pool.active_buffered_bytes();
        assert!(kept > 0);
        assert_eq!(pool.flushing_bytes(), 0);
        assert_eq!(budget.buffered(), kept);
        assert_eq!(budget.active(), kept);

        // Next writes push past threshold and must error immediately instead of hanging or
        // letting buffers grow unboundedly.
        let mut saw_err = false;
        for i in 2..10 {
            if pool
                .index_document(&user_doc(&format!("d{i}"), src.as_bytes()))
                .is_err()
            {
                saw_err = true;
                break;
            }
        }
        assert!(
            saw_err,
            "writer must receive an error when kept buffer exceeds budget"
        );
        assert_eq!(pool.flushing_bytes(), 0);
        assert_eq!(budget.buffered(), pool.active_buffered_bytes());

        sink.set_fail(false);
        pool.index_document(&user_doc("after", b"{}"))
            .expect("writer succeeds once sink recovers");
        pool.refresh_with_cut().expect("final refresh");
        assert_eq!(budget.buffered(), 0);
        assert_eq!(pool.active_buffered_bytes(), 0);
    }

    #[test]
    fn awaiting_failed_flush_fails_refresh_without_purging_superseded() {
        let cfg = DwptPoolConfig::new("logs", ShardId::new(0), 32 * 1024 * 1024)
            .with_max_active_dwpts(2)
            .with_doc_lock_stripes(64)
            .with_version_map_shards(16);
        let sink = ToggleFailSink::new(false);
        let clock: Arc<dyn QuorixClock> = Arc::new(SimClock::new(1_700_000_000_000));
        let pool = Arc::new(
            DwptPool::with_clock_and_rng(
                cfg,
                Arc::clone(&sink) as Arc<dyn DwptFlushSink>,
                clock,
                Box::new(SimRng::from_seed(51)),
                Box::new(SimRng::from_seed(52)),
            )
            .expect("pool"),
        );

        pool.index_document(&user_doc("x", br#"{"v":1}"#))
            .expect("v1");
        let v1_ulid = pool
            .pool_state
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .slots
            .iter()
            .find_map(|s| match s {
                DwptSlot::Idle(buf) if !buf.is_empty() => Some(buf.segment_ulid()),
                _ => None,
            })
            .expect("v1 buffer");
        sink.set_fail_ulid(Some(v1_ulid));

        let (v1_started_tx, v1_started_rx) = std::sync::mpsc::channel();
        let (v2_flushing_tx, v2_flushing_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let release_rx = Arc::new(Mutex::new(release_rx));
        let rel = Arc::clone(&release_rx);
        sink.set_on_flush(move |ulid| {
            if ulid == v1_ulid {
                v1_started_tx.send(()).ok();
                rel.lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .recv_timeout(std::time::Duration::from_secs(30))
                    .expect("release");
            } else {
                v2_flushing_tx.send(()).ok();
            }
        });

        let flusher_pool = Arc::clone(&pool);
        let flusher = std::thread::spawn(move || flusher_pool.flush_largest());
        v1_started_rx
            .recv_timeout(std::time::Duration::from_secs(30))
            .expect("v1 flush started");

        // Overwrite x while v1's flush is in flight, then start refresh_with_cut so v2 flushes
        // successfully and the refresher waits for v1.
        let v2 = pool
            .index_document(&user_doc("x", br#"{"v":2}"#))
            .expect("v2");
        assert_eq!(pool.live_version_map().superseded_len(), 1);
        let refresh_pool = Arc::clone(&pool);
        let refresher = std::thread::spawn(move || refresh_pool.refresh_with_cut());
        v2_flushing_rx
            .recv_timeout(std::time::Duration::from_secs(30))
            .expect("v2 flush ran inside refresh_with_cut");

        // Let v1 fail while refresher awaits it (or immediately afterwards; either way v1 is in
        // `awaiting` and fails).
        release_tx.send(()).ok();
        assert!(flusher.join().expect("flusher").is_err());
        assert!(
            refresher.join().expect("refresher").is_err(),
            "refresh must fail when an awaiting flush failed"
        );
        assert_eq!(
            pool.live_version_map().superseded_len(),
            1,
            "superseded record for v1 must stay until v1 actually flushes"
        );

        sink.clear_on_flush();
        sink.set_fail_ulid(None);
        let (_, generation) = pool.refresh_with_cut().expect("recovery refresh");
        let tombstones = pool.live_version_map().drain_tombstones_through(generation);
        assert_eq!(tombstones.len(), 1);
        assert_eq!(pool.live_version_map().superseded_len(), 0);
        assert_eq!(
            pool.live_version_map().get("x").expect("x").seq_no,
            v2.seq_no
        );
    }

    #[test]
    fn failed_pre_wal_does_not_leave_a_hole_in_the_checkpoint() {
        let (pool, _sink) = test_pool(32 * 1024 * 1024, 1);
        let failed = pool.index_document_with_pre_wal(&user_doc("x", b"{}"), |_, _, _| {
            Err(QuorixError::Io {
                reason: "simulated WAL failure".to_owned(),
                caused_by: None,
            })
        });
        assert!(failed.is_err());
        assert_eq!(
            pool.take_burned_seq_nos(),
            vec![SeqNo::from_raw(0).unwrap()]
        );
        index_filler(&pool, "y", 16);
        assert_eq!(pool.live_version_map().local_checkpoint().as_i64(), 1);
    }

    #[test]
    fn node_budget_does_not_flush_a_tiny_buffer_while_other_pools_hold_the_budget() {
        let budget = NodeWriteBudget::new(16 * 1024 * 1024);
        let (big, _sink_big) = pool_with_budget("big", &budget, 64 * 1024 * 1024);
        let (small, _sink_small) = pool_with_budget("small", &budget, 64 * 1024 * 1024);
        index_filler(&big, "b-1", 14 * 1024 * 1024);
        assert!(budget.over_flush_threshold());
        for i in 0..8 {
            index_filler(&small, &format!("s-{i}"), 1024);
        }
        assert_eq!(
            small.stats().auto_flushes,
            0,
            "a flush of the small buffer cannot relieve the node budget"
        );
    }

    #[test]
    fn node_budget_ignores_flushing_bytes_for_cooperative_auto_flush() {
        let budget = NodeWriteBudget::new(16 * 1024 * 1024);
        let (pool, _sink) = pool_with_budget("texts", &budget, 64 * 1024 * 1024);
        // Simulate an in-flight flush that alone exceeds the node's 80% flush threshold.
        let flushing = 14 * 1024 * 1024;
        pool.flushing_bytes.store(flushing, Ordering::Release);
        pool.report_to_node_budget(0, flushing);
        assert!(budget.over_flush_threshold());
        assert_eq!(budget.active(), 0);

        // Even writes well above the old 256 KiB floor and 1 MiB (limit/16) floor must not
        // emit small segments while active bytes stay below the flush threshold.
        for i in 0..4 {
            index_filler(&pool, &format!("t-{i}"), 512 * 1024);
        }
        assert_eq!(
            pool.stats().auto_flushes,
            0,
            "in-flight flushing bytes must not trigger one-doc cooperative flushes"
        );
        pool.flushing_bytes.store(0, Ordering::Release);
        pool.report_to_node_budget(pool.active_buffered_bytes(), pool.active_buffered_bytes());
    }

    #[test]
    fn node_budget_rejects_when_hard_limit_waits_time_out() {
        let budget = NodeWriteBudget::with_limits_for_test(
            1024 * 1024,
            1,
            std::time::Duration::from_millis(40),
        );
        let (big, _sink_big) = pool_with_budget("big-wait", &budget, 16 * 1024 * 1024);
        let (small, _sink_small) = pool_with_budget("small-wait", &budget, 16 * 1024 * 1024);
        index_filler(&big, "b-1", 1100 * 1024);
        assert!(budget.buffered() >= budget.limit());
        let _held = budget
            .try_acquire_flush_permit()
            .expect("hold sole flush permit");
        let err = small
            .index_document(&user_doc("s-1", b"hello"))
            .expect_err("must reject when hard limit is held past timeout");
        assert!(
            matches!(err, QuorixError::RejectedExecution { .. }),
            "expected RejectedExecution, got {err:?}"
        );
        assert_eq!(small.live_version_map().live_len(), 0);
        // A forced (already WAL-durable) replica/replay write must proceed instead of rejecting.
        let stamp = ReplicatedStamp {
            seq_no: SeqNo::new(0).expect("seq_no"),
            version: Some(1),
        };
        let doc = user_doc("s-wal", b"hello");
        let applied = small
            .apply_replicated_document(&doc, stamp)
            .expect("forced replicated write must never return RejectedExecution");
        assert!(!applied.stale);
        assert_eq!(small.live_version_map().live_len(), 1);
    }

    #[test]
    fn node_budget_small_pools_flush_idle_large_pool() {
        let budget = NodeWriteBudget::with_limits_for_test(
            2 * 1024 * 1024,
            1,
            std::time::Duration::from_secs(5),
        );
        let (big, big_sink) = pool_with_budget("big-idle", &budget, 16 * 1024 * 1024);
        let big = Arc::new(big);
        big.register_with_node_budget();
        while big.active_buffered_bytes() < 1_500 * 1024 {
            index_filler(&big, "big-doc", 128 * 1024);
        }
        assert_eq!(big.stats().auto_flushes, 0);

        let mut smalls = Vec::new();
        for i in 0..16 {
            let (small, sink) = pool_with_budget(&format!("small-{i}"), &budget, 16 * 1024 * 1024);
            let small = Arc::new(small);
            small.register_with_node_budget();
            smalls.push((small, sink));
        }
        for round in 0..4 {
            for (small, _) in &smalls {
                index_filler(small, &format!("s-{round}"), 32 * 1024);
            }
        }
        assert!(
            big.stats().auto_flushes > 0 && !big_sink.flushed_ulids().is_empty(),
            "small pools must flush the idle large pool when over the hard limit"
        );
        assert!(
            budget.active() < budget.limit() * 2,
            "node active bytes ({}) must stay bounded near limit ({})",
            budget.active(),
            budget.limit()
        );
    }

    #[test]
    fn node_budget_many_small_pools_never_lose_docs_under_wait() {
        let budget =
            NodeWriteBudget::with_limits_for_test(512 * 1024, 2, std::time::Duration::from_secs(5));
        let pools_and_sinks: Vec<_> = (0..16)
            .map(|i| {
                let (p, s) = pool_with_budget(&format!("p-{i}"), &budget, 16 * 1024 * 1024);
                (Arc::new(p), s)
            })
            .collect();
        let pools: Vec<Arc<DwptPool>> =
            pools_and_sinks.iter().map(|(p, _)| Arc::clone(p)).collect();
        let docs_per_pool = 40usize;
        let payload = vec![b'x'; 2048];
        std::thread::scope(|s| {
            for t in 0..4usize {
                let pools = &pools;
                let payload = &payload;
                s.spawn(move || {
                    for d in 0..docs_per_pool {
                        for (i, pool) in pools.iter().enumerate() {
                            if i % 4 != t {
                                continue;
                            }
                            let id = format!("d-{d}");
                            let res = pool
                                .index_document(&user_doc(&id, payload))
                                .expect("write must succeed without losing docs");
                            assert_eq!(res.result, IndexResultKind::Created);
                        }
                    }
                });
            }
        });
        for (pool, sink) in &pools_and_sinks {
            let _ = pool.refresh().expect("refresh");
            let total_docs: u64 = sink
                .flushed_ulids()
                .into_iter()
                .map(|ulid| {
                    sink.open_reader(ulid)
                        .expect("open")
                        .expect("reader")
                        .doc_count() as u64
                })
                .sum();
            assert_eq!(total_docs, docs_per_pool as u64);
        }
        assert_eq!(budget.buffered(), 0);
    }

    #[test]
    fn post_write_auto_flush_failure_does_not_fail_buffered_writes() {
        let cfg = DwptPoolConfig::new("logs", ShardId::new(0), 32 * 1024 * 1024)
            .with_max_active_dwpts(1)
            .with_max_docs_per_dwpt(1)
            .with_doc_lock_stripes(64)
            .with_version_map_shards(16);
        let sink = ToggleFailSink::new(true);
        let clock: Arc<dyn QuorixClock> = Arc::new(SimClock::new(1_700_000_000_000));
        let pool = DwptPool::with_clock_and_rng(
            cfg,
            Arc::clone(&sink) as Arc<dyn DwptFlushSink>,
            clock,
            Box::new(SimRng::from_seed(71)),
            Box::new(SimRng::from_seed(72)),
        )
        .expect("pool");

        // Single-doc write triggers max_docs_per_dwpt auto-flush after buffering.
        let single = pool
            .index_document(&user_doc("s1", br#"{"n":1}"#))
            .expect("single write succeeds despite post-write auto-flush error");
        assert_eq!(pool.stats().auto_flush_failures, 1);

        // Batch write triggers post-write auto-flush too and must still return Ok.
        let batched = {
            let mut batch = pool.begin_batch();
            batch
                .index_document(&user_doc("b1", br#"{"n":2}"#))
                .expect("batch write succeeds despite post-write auto-flush error")
        };
        assert_eq!(pool.stats().auto_flush_failures, 2);

        // Both documents stay readable and flush cleanly once the sink recovers.
        assert_eq!(
            pool.read_unflushed_source("s1", single.seq_no).as_deref(),
            Some(br#"{"n":1}"#.as_slice())
        );
        assert_eq!(
            pool.read_unflushed_source("b1", batched.seq_no).as_deref(),
            Some(br#"{"n":2}"#.as_slice())
        );
        sink.set_fail(false);
        let (flushed, _) = pool.refresh_with_cut().expect("recovery refresh");
        assert_eq!(flushed.len(), 2);
        assert!(!pool.has_unflushed_documents());
    }

    #[test]
    fn resolve_realtime_read_serves_failed_sealed_and_errors_on_timeout() {
        let cfg = DwptPoolConfig::new("logs", ShardId::new(0), 32 * 1024 * 1024)
            .with_max_active_dwpts(1)
            .with_doc_lock_stripes(64)
            .with_version_map_shards(16);
        let sink = ToggleFailSink::new(true);
        let clock: Arc<dyn QuorixClock> = Arc::new(SimClock::new(1_700_000_000_000));
        let pool = DwptPool::with_clock_and_rng(
            cfg,
            Arc::clone(&sink) as Arc<dyn DwptFlushSink>,
            clock,
            Box::new(SimRng::from_seed(73)),
            Box::new(SimRng::from_seed(74)),
        )
        .expect("pool");
        let doc = pool
            .index_document(&user_doc("kept", br#"{"n":42}"#))
            .expect("index");
        assert!(pool.flush_largest().is_err());

        // Document sits only in `failed_sealed`; locked read must return Inline, not Missing.
        match pool
            .resolve_realtime_read::<()>(
                "kept",
                std::time::Instant::now() + std::time::Duration::from_secs(5),
                |_| None,
            )
            .expect("resolve from failed_sealed")
        {
            ResolvedRealtimeRead::Inline(entry, raw) => {
                assert_eq!(entry.seq_no, doc.seq_no);
                assert_eq!(raw, br#"{"n":42}"#);
            }
            other => panic!("expected Inline from failed_sealed, got {other:?}"),
        }

        // With an already-expired deadline and an in-flight flush while source is absent from
        // idle/`failed_sealed` buffers, locked read must return Err rather than false Missing.
        {
            let mut st = pool.pool_state.lock().unwrap_or_else(|p| p.into_inner());
            st.failed_sealed.clear();
            st.in_flight_flushes = 1;
        }
        let err = pool
            .resolve_realtime_read::<()>("kept", std::time::Instant::now(), |_| None)
            .expect_err("expired deadline must error, not return Missing");
        assert!(matches!(err, QuorixError::ServiceUnavailable { .. }));
        {
            let mut st = pool.pool_state.lock().unwrap_or_else(|p| p.into_inner());
            st.in_flight_flushes = 0;
        }
    }
}
