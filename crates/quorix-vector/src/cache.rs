//! S3-FIFO resident k-NN graph cache and memory circuit breaker.
//!
//! Tracks resident HNSW graphs, RaBitQ / FastScan code tables, and SoA quantization factors per
//! `(index, segment, field)` entry with active-pin refcounting so in-flight queries are never
//! evicted mid-search.
//!
//! When admitting a new entry would push resident memory past `knn.memory.circuit_breaker.limit`:
//! 1. Unpinned entries are evicted via S3-FIFO (Small FIFO -> Main second-chance FIFO + bounded
//!    Ghost ring).
//! 2. If all resident entries are actively pinned (or the entry alone exceeds the configured
//!    limit), admission fails fast with [`QuorixError::CircuitBreaking`] (`429
//!    circuit_breaking_exception`) instead of risking OOM.

#![deny(unsafe_code)]

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use quorix_common::{MemoryBudget, MemoryProfile, QuorixError, QuorixResult};

/// Default S3-FIFO small queue share (10% of cache byte capacity).
const SMALL_QUEUE_PCT: u64 = 10;

/// Maximum frequency counter per entry (matches S3-FIFO 2-bit counter `0..=3`).
const MAX_ENTRY_FREQ: u8 = 3;

/// Maximum number of evicted keys retained in the ghost queue.
const MAX_GHOST_ENTRIES: usize = 4096;

/// Composite cache key identifying a single vector field graph inside a segment.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct KnnCacheKey {
    /// Target index name.
    pub index: String,
    /// Segment identifier (e.g. ULID string).
    pub segment: String,
    /// Mapped vector field name.
    pub field: String,
}

impl KnnCacheKey {
    /// Creates a new cache key for `(index, segment, field)`.
    #[must_use]
    pub fn new(
        index: impl Into<String>,
        segment: impl Into<String>,
        field: impl Into<String>,
    ) -> Self {
        Self {
            index: index.into(),
            segment: segment.into(),
            field: field.into(),
        }
    }
}

/// Memory footprint breakdown for a single cached vector field entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct KnnEntryBreakdown {
    /// Resident HNSW / graph adjacency list bytes.
    pub graph_bytes: u64,
    /// Resident RaBitQ / FastScan / binary quantized code table bytes.
    pub rabitq_code_bytes: u64,
    /// Resident SoA quantization factors / norm / centroid metadata bytes.
    pub soa_factor_bytes: u64,
}

impl KnnEntryBreakdown {
    /// Returns the total resident byte footprint (saturating sum).
    #[must_use]
    pub const fn total_bytes(&self) -> u64 {
        self.graph_bytes
            .saturating_add(self.rabitq_code_bytes)
            .saturating_add(self.soa_factor_bytes)
    }
}

/// Dynamic configuration for the k-NN resident graph cache & circuit breaker.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KnnCircuitBreakerConfig {
    /// `knn.memory.circuit_breaker.enabled` (default `true`).
    pub enabled: bool,
    /// `knn.memory.circuit_breaker.limit` resolved in bytes.
    pub limit_bytes: u64,
    /// `knn.cache.item.expiry.enabled` (default `false`).
    pub item_expiry_enabled: bool,
    /// `knn.algo_param.index_thread_qty` (default `1`).
    pub index_thread_qty: u32,
}

/// OpenSearch k-NN 3.10.1.0 `KNNSettings.INDEX_THREAD_QTY_MAX`.
pub const MAX_KNN_INDEX_THREAD_QTY: u32 = 32;

/// Default HNSW build thread count: half of available processors (cgroup-aware via
/// `std::thread::available_parallelism`), clamped to `1..=4`.
#[must_use]
pub fn default_knn_index_thread_qty() -> u32 {
    let cpus = std::thread::available_parallelism().map_or(1, std::num::NonZero::get);
    (cpus / 2).clamp(1, 4) as u32
}

impl KnnCircuitBreakerConfig {
    /// Derives default k-NN circuit breaker config from a [`MemoryBudget`].
    ///
    /// - `Balanced`: 25% of total memory ceiling
    /// - `VectorHeavy`: 45% of total memory ceiling
    /// - `LogsIngest`: 5% of total memory ceiling
    #[must_use]
    pub fn from_budget(budget: &MemoryBudget) -> Self {
        Self {
            enabled: true,
            limit_bytes: budget.knn_bytes,
            item_expiry_enabled: false,
            index_thread_qty: default_knn_index_thread_qty(),
        }
    }

    /// Detects the host/container memory ceiling and derives config for `profile`.
    #[must_use]
    pub fn from_profile(profile: MemoryProfile) -> Self {
        let budget = MemoryBudget::detect(profile);
        Self::from_budget(&budget)
    }

    /// Creates a config with an explicit byte limit and default flags.
    #[must_use]
    pub fn with_limit_bytes(limit_bytes: u64) -> Self {
        Self {
            enabled: true,
            limit_bytes,
            item_expiry_enabled: false,
            index_thread_qty: default_knn_index_thread_qty(),
        }
    }
}

/// Parses an OpenSearch `knn.memory.circuit_breaker.limit` setting value into bytes.
///
/// Accepts:
/// - Percentages such as `"25%"`, `"45%"`, `"50%"` (resolved against `total_memory_bytes`)
/// - Byte-size suffixes such as `"512mb"`, `"1gb"`, `"64kb"`, `"1024b"` (case-insensitive)
/// - Raw integer byte strings such as `"1048576"`
pub fn parse_knn_memory_limit(raw: &str, total_memory_bytes: u64) -> QuorixResult<u64> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(QuorixError::IllegalArgument {
            reason: "knn.memory.circuit_breaker.limit must not be empty".to_owned(),
        });
    }
    if let Some(pct_str) = trimmed.strip_suffix('%') {
        let pct = pct_str
            .trim()
            .parse::<f64>()
            .map_err(|_| QuorixError::IllegalArgument {
                reason: format!("invalid percentage [{raw}] for knn.memory.circuit_breaker.limit"),
            })?;
        if !pct.is_finite() || pct <= 0.0 || pct > 100.0 {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "knn.memory.circuit_breaker.limit percentage [{raw}] must be in (0%, 100%]"
                ),
            });
        }
        let bytes = ((total_memory_bytes as f64) * (pct / 100.0)).floor() as u64;
        return Ok(bytes.max(1));
    }

    let lower = trimmed.to_ascii_lowercase();
    let (num_part, multiplier): (&str, u64) = if let Some(s) = lower.strip_suffix("gb") {
        (s, 1024 * 1024 * 1024)
    } else if let Some(s) = lower.strip_suffix("mb") {
        (s, 1024 * 1024)
    } else if let Some(s) = lower.strip_suffix("kb") {
        (s, 1024)
    } else if let Some(s) = lower.strip_suffix("tb") {
        (s, 1024 * 1024 * 1024 * 1024)
    } else if let Some(s) = lower.strip_suffix('b') {
        (s, 1)
    } else {
        (lower.as_str(), 1)
    };

    let n = num_part
        .trim()
        .parse::<u64>()
        .map_err(|_| QuorixError::IllegalArgument {
            reason: format!("invalid byte size [{raw}] for knn.memory.circuit_breaker.limit"),
        })?;
    if n == 0 {
        return Err(QuorixError::IllegalArgument {
            reason: "knn.memory.circuit_breaker.limit must be greater than 0".to_owned(),
        });
    }
    n.checked_mul(multiplier)
        .ok_or_else(|| QuorixError::IllegalArgument {
            reason: format!("knn.memory.circuit_breaker.limit [{raw}] overflows u64"),
        })
}

/// Per-index summary inside [`KnnCacheStats::indices_in_cache`].
#[derive(Debug, Clone, PartialEq)]
pub struct KnnIndexCacheStats {
    /// Total resident bytes for this index.
    pub graph_memory_usage_bytes: u64,
    /// Resident bytes expressed as percentage of the configured cache limit.
    pub graph_memory_usage_percentage: f64,
    /// Number of cached `(segment, field)` graphs for this index.
    pub graph_count: u64,
}

/// Point-in-time telemetry snapshot exposed by `_plugins/_knn/stats`.
#[derive(Debug, Clone, PartialEq)]
pub struct KnnCacheStats {
    /// Total resident bytes across all cached graphs (HNSW + RaBitQ codes + SoA factors).
    pub graph_memory_usage_bytes: u64,
    /// HNSW / graph structure bytes.
    pub hnsw_graph_bytes: u64,
    /// RaBitQ / FastScan / binary quantized code bytes.
    pub rabitq_code_bytes: u64,
    /// SoA factor / centroid metadata bytes.
    pub soa_factor_bytes: u64,
    /// Configured circuit breaker byte limit.
    pub graph_memory_limit_bytes: u64,
    /// Resident percentage of `graph_memory_limit_bytes` (`0.0..=100.0`).
    pub graph_memory_usage_percentage: f64,
    /// Whether the cache has reached its configured capacity.
    pub cache_capacity_reached: bool,
    /// Whether the circuit breaker is enabled.
    pub circuit_breaker_enabled: bool,
    /// Whether the circuit breaker has been triggered at least once.
    pub circuit_breaker_triggered: bool,
    /// Total number of times the circuit breaker rejected an admission.
    pub circuit_breaker_triggered_count: u64,
    /// Total evicted entries.
    pub eviction_count: u64,
    /// Total cache hits.
    pub hit_count: u64,
    /// Total cache misses.
    pub miss_count: u64,
    /// Total successful graph loads into the cache.
    pub load_success_count: u64,
    /// Total failed graph loads (including circuit-breaker rejections).
    pub load_exception_count: u64,
    /// Cumulative graph load time in nanoseconds.
    pub total_load_time_ns: u64,
    /// Cumulative graph index requests.
    pub graph_index_requests: u64,
    /// Cumulative graph query requests.
    pub graph_query_requests: u64,
    /// Cumulative k-NN query requests.
    pub knn_query_requests: u64,
    /// Current number of cached entries.
    pub entry_count: u64,
    /// Current number of actively pinned entries.
    pub pinned_entry_count: u64,
    /// Current ghost queue size.
    pub ghost_count: u64,
    /// Per-index resident graph cache stats.
    pub indices_in_cache: BTreeMap<String, KnnIndexCacheStats>,
}

impl KnnCacheStats {
    /// Resident graph memory rounded down to kibibytes (matches OpenSearch `graph_memory_usage`).
    #[must_use]
    pub const fn graph_memory_usage_kb(&self) -> u64 {
        self.graph_memory_usage_bytes / 1024
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum QueueKind {
    Small,
    Main,
}

#[derive(Debug)]
struct CacheEntry {
    breakdown: KnnEntryBreakdown,
    freq: u8,
    pin_count: u64,
    queue: QueueKind,
    #[allow(dead_code)]
    load_time_ns: u64,
}

#[derive(Debug)]
struct CacheState {
    config: KnnCircuitBreakerConfig,
    entries: HashMap<KnnCacheKey, CacheEntry>,
    small: VecDeque<KnnCacheKey>,
    main: VecDeque<KnnCacheKey>,
    ghost: VecDeque<KnnCacheKey>,
    ghost_set: HashSet<KnnCacheKey>,
    resident_bytes: u64,
    small_bytes: u64,
    main_bytes: u64,
    hnsw_graph_bytes: u64,
    rabitq_code_bytes: u64,
    soa_factor_bytes: u64,
    capacity_reached: bool,
}

impl CacheState {
    fn new(config: KnnCircuitBreakerConfig) -> Self {
        Self {
            config,
            entries: HashMap::new(),
            small: VecDeque::new(),
            main: VecDeque::new(),
            ghost: VecDeque::new(),
            ghost_set: HashSet::new(),
            resident_bytes: 0,
            small_bytes: 0,
            main_bytes: 0,
            hnsw_graph_bytes: 0,
            rabitq_code_bytes: 0,
            soa_factor_bytes: 0,
            capacity_reached: false,
        }
    }

    fn small_target_bytes(&self) -> u64 {
        let raw = (u128::from(self.config.limit_bytes) * u128::from(SMALL_QUEUE_PCT)) / 100;
        raw.min(u128::from(u64::MAX)) as u64
    }

    fn add_breakdown(&mut self, b: KnnEntryBreakdown, queue: QueueKind) {
        let total = b.total_bytes();
        self.resident_bytes = self.resident_bytes.saturating_add(total);
        self.hnsw_graph_bytes = self.hnsw_graph_bytes.saturating_add(b.graph_bytes);
        self.rabitq_code_bytes = self.rabitq_code_bytes.saturating_add(b.rabitq_code_bytes);
        self.soa_factor_bytes = self.soa_factor_bytes.saturating_add(b.soa_factor_bytes);
        match queue {
            QueueKind::Small => self.small_bytes = self.small_bytes.saturating_add(total),
            QueueKind::Main => self.main_bytes = self.main_bytes.saturating_add(total),
        }
    }

    fn sub_breakdown(&mut self, b: KnnEntryBreakdown, queue: QueueKind) {
        let total = b.total_bytes();
        self.resident_bytes = self.resident_bytes.saturating_sub(total);
        self.hnsw_graph_bytes = self.hnsw_graph_bytes.saturating_sub(b.graph_bytes);
        self.rabitq_code_bytes = self.rabitq_code_bytes.saturating_sub(b.rabitq_code_bytes);
        self.soa_factor_bytes = self.soa_factor_bytes.saturating_sub(b.soa_factor_bytes);
        match queue {
            QueueKind::Small => self.small_bytes = self.small_bytes.saturating_sub(total),
            QueueKind::Main => self.main_bytes = self.main_bytes.saturating_sub(total),
        }
    }

    fn push_ghost(&mut self, key: KnnCacheKey) {
        if self.ghost_set.contains(&key) {
            return;
        }
        while self.ghost.len() >= MAX_GHOST_ENTRIES {
            if let Some(old) = self.ghost.pop_front() {
                self.ghost_set.remove(&old);
            }
        }
        self.ghost_set.insert(key.clone());
        self.ghost.push_back(key);
    }

    /// Attempts to evict exactly one unpinned entry using S3-FIFO.
    ///
    /// Returns `Some(evicted_bytes)` when an entry was evicted, or `None` when every resident
    /// entry is currently pinned (or the cache is empty).
    fn evict_one(&mut self) -> Option<u64> {
        let total_entries = self.small.len() + self.main.len();
        if total_entries == 0 {
            return None;
        }

        let small_target = self.small_target_bytes();
        let mut small_budget = self.small.len();
        let mut main_budget = self.main.len().saturating_mul(MAX_ENTRY_FREQ as usize + 2);

        // Two passes ensure we drain promotable small entries and second-chance main entries.
        for _ in 0..total_entries.saturating_mul(MAX_ENTRY_FREQ as usize + 3) {
            let pick_small = if self.small.is_empty() {
                false
            } else if self.main.is_empty() {
                true
            } else {
                self.small_bytes > small_target
            };

            if pick_small && small_budget > 0 {
                small_budget -= 1;
                if let Some(key) = self.small.pop_front() {
                    let Some(entry) = self.entries.get_mut(&key) else {
                        continue;
                    };
                    if entry.queue != QueueKind::Small {
                        continue;
                    }
                    if entry.pin_count > 0 {
                        self.small.push_back(key);
                        continue;
                    }
                    if entry.freq >= 1 {
                        let bytes = entry.breakdown.total_bytes();
                        entry.freq = 0;
                        entry.queue = QueueKind::Main;
                        self.small_bytes = self.small_bytes.saturating_sub(bytes);
                        self.main_bytes = self.main_bytes.saturating_add(bytes);
                        self.main.push_back(key);
                        main_budget = main_budget.saturating_add(1);
                    } else if let Some(removed) = self.entries.remove(&key) {
                        let bytes = removed.breakdown.total_bytes();
                        self.sub_breakdown(removed.breakdown, QueueKind::Small);
                        self.push_ghost(key);
                        return Some(bytes);
                    }
                }
            } else if !self.main.is_empty() && main_budget > 0 {
                main_budget -= 1;
                if let Some(key) = self.main.pop_front() {
                    let Some(entry) = self.entries.get_mut(&key) else {
                        continue;
                    };
                    if entry.queue != QueueKind::Main {
                        continue;
                    }
                    if entry.pin_count > 0 {
                        self.main.push_back(key);
                        continue;
                    }
                    if entry.freq >= 1 {
                        entry.freq -= 1;
                        self.main.push_back(key);
                    } else if let Some(removed) = self.entries.remove(&key) {
                        let bytes = removed.breakdown.total_bytes();
                        self.sub_breakdown(removed.breakdown, QueueKind::Main);
                        return Some(bytes);
                    }
                }
            } else if !self.small.is_empty() {
                // Fall back to scanning remaining small entries when main is all pinned.
                let mut found = false;
                for _ in 0..self.small.len() {
                    if let Some(key) = self.small.pop_front() {
                        let Some(entry) = self.entries.get_mut(&key) else {
                            continue;
                        };
                        if entry.pin_count > 0 {
                            self.small.push_back(key);
                            continue;
                        }
                        if let Some(removed) = self.entries.remove(&key) {
                            let bytes = removed.breakdown.total_bytes();
                            self.sub_breakdown(removed.breakdown, QueueKind::Small);
                            self.push_ghost(key);
                            return Some(bytes);
                        }
                    }
                    found = true;
                }
                if !found {
                    break;
                }
            } else {
                break;
            }
        }
        None
    }

    fn ensure_capacity(&mut self, needed_bytes: u64) -> (u64, bool) {
        if !self.config.enabled || self.config.limit_bytes == 0 {
            return (0, true);
        }
        let mut evicted = 0u64;
        while self.resident_bytes.saturating_add(needed_bytes) > self.config.limit_bytes {
            self.capacity_reached = true;
            if self.evict_one().is_some() {
                evicted = evicted.saturating_add(1);
            } else {
                return (evicted, false);
            }
        }
        if self.resident_bytes.saturating_add(needed_bytes) <= self.config.limit_bytes {
            (evicted, true)
        } else {
            (evicted, false)
        }
    }

    fn remove_key_from_queues(&mut self, key: &KnnCacheKey, queue: QueueKind) {
        match queue {
            QueueKind::Small => self.small.retain(|k| k != key),
            QueueKind::Main => self.main.retain(|k| k != key),
        }
    }
}

#[derive(Debug)]
struct Inner {
    state: Mutex<CacheState>,
    eviction_count: AtomicU64,
    hit_count: AtomicU64,
    miss_count: AtomicU64,
    load_success_count: AtomicU64,
    load_exception_count: AtomicU64,
    total_load_time_ns: AtomicU64,
    graph_index_requests: AtomicU64,
    graph_query_requests: AtomicU64,
    knn_query_requests: AtomicU64,
    circuit_breaker_triggered: AtomicBool,
    circuit_breaker_triggered_count: AtomicU64,
}

/// RAII pin guard preventing eviction of an in-flight k-NN graph entry.
///
/// Releasing (dropping) the guard decrements the entry's active pin counter so subsequent
/// memory pressure may evict it via S3-FIFO.
#[derive(Debug)]
pub struct KnnGraphPin {
    inner: Arc<Inner>,
    key: KnnCacheKey,
}

impl KnnGraphPin {
    /// Returns the pinned cache key.
    #[must_use]
    pub fn key(&self) -> &KnnCacheKey {
        &self.key
    }
}

impl Drop for KnnGraphPin {
    fn drop(&mut self) {
        let mut state = self.inner.state.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(entry) = state.entries.get_mut(&self.key) {
            entry.pin_count = entry.pin_count.saturating_sub(1);
        }
    }
}

/// Thread-safe S3-FIFO resident k-NN graph cache and memory circuit breaker.
#[derive(Debug, Clone)]
pub struct KnnGraphCache {
    inner: Arc<Inner>,
}

impl KnnGraphCache {
    /// Creates a new k-NN graph cache from `config`.
    #[must_use]
    pub fn new(config: KnnCircuitBreakerConfig) -> Self {
        Self {
            inner: Arc::new(Inner {
                state: Mutex::new(CacheState::new(config)),
                eviction_count: AtomicU64::new(0),
                hit_count: AtomicU64::new(0),
                miss_count: AtomicU64::new(0),
                load_success_count: AtomicU64::new(0),
                load_exception_count: AtomicU64::new(0),
                total_load_time_ns: AtomicU64::new(0),
                graph_index_requests: AtomicU64::new(0),
                graph_query_requests: AtomicU64::new(0),
                knn_query_requests: AtomicU64::new(0),
                circuit_breaker_triggered: AtomicBool::new(false),
                circuit_breaker_triggered_count: AtomicU64::new(0),
            }),
        }
    }

    /// Creates a cache configured with default limits for `profile`.
    #[must_use]
    pub fn from_profile(profile: MemoryProfile) -> Self {
        Self::new(KnnCircuitBreakerConfig::from_profile(profile))
    }

    /// Creates a cache configured with default limits derived from `budget`.
    #[must_use]
    pub fn from_budget(budget: &MemoryBudget) -> Self {
        Self::new(KnnCircuitBreakerConfig::from_budget(budget))
    }

    /// Returns a snapshot of the current circuit breaker configuration.
    #[must_use]
    pub fn config(&self) -> KnnCircuitBreakerConfig {
        self.inner
            .state
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .config
    }

    /// Dynamically updates circuit breaker enabled/limit/expiry/thread settings.
    ///
    /// If the new limit is lower than current resident bytes and the breaker is enabled,
    /// unpinned entries are evicted via S3-FIFO to conform immediately.
    pub fn update_config(
        &self,
        enabled: Option<bool>,
        limit_bytes: Option<u64>,
        item_expiry_enabled: Option<bool>,
        index_thread_qty: Option<u32>,
    ) {
        let mut state = self.inner.state.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(v) = enabled {
            state.config.enabled = v;
        }
        if let Some(v) = limit_bytes {
            state.config.limit_bytes = v;
        }
        if let Some(v) = item_expiry_enabled {
            state.config.item_expiry_enabled = v;
        }
        if let Some(v) = index_thread_qty {
            state.config.index_thread_qty = v.clamp(1, MAX_KNN_INDEX_THREAD_QTY);
        }
        let (evicted, _) = state.ensure_capacity(0);
        if evicted > 0 {
            self.inner
                .eviction_count
                .fetch_add(evicted, Ordering::Relaxed);
        }
        state.capacity_reached =
            state.config.limit_bytes > 0 && state.resident_bytes >= state.config.limit_bytes;
    }

    /// Inserts (or hits) a graph entry without keeping an active pin guard.
    ///
    /// Returns `Ok(true)` on newly loaded entry, `Ok(false)` on cache hit.
    pub fn insert_or_touch(
        &self,
        key: KnnCacheKey,
        breakdown: KnnEntryBreakdown,
        load_time_ns: u64,
    ) -> QuorixResult<bool> {
        let (loaded, _pin) = self.load_internal(key, breakdown, load_time_ns, false)?;
        Ok(loaded)
    }

    /// Inserts (or hits) a graph entry and returns an active [`KnnGraphPin`] guard preventing
    /// eviction until dropped.
    pub fn insert_and_pin(
        &self,
        key: KnnCacheKey,
        breakdown: KnnEntryBreakdown,
        load_time_ns: u64,
    ) -> QuorixResult<KnnGraphPin> {
        let (_loaded, pin) = self.load_internal(key, breakdown, load_time_ns, true)?;
        Ok(pin.expect("pin requested"))
    }

    /// Attempts to pin an already-resident graph entry, recording a cache hit or miss.
    #[must_use]
    pub fn get_and_pin(&self, key: &KnnCacheKey) -> Option<KnnGraphPin> {
        let mut state = self.inner.state.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(entry) = state.entries.get_mut(key) {
            entry.freq = entry.freq.saturating_add(1).min(MAX_ENTRY_FREQ);
            entry.pin_count = entry.pin_count.saturating_add(1);
            self.inner.hit_count.fetch_add(1, Ordering::Relaxed);
            Some(KnnGraphPin {
                inner: Arc::clone(&self.inner),
                key: key.clone(),
            })
        } else {
            self.inner.miss_count.fetch_add(1, Ordering::Relaxed);
            None
        }
    }

    fn load_internal(
        &self,
        key: KnnCacheKey,
        breakdown: KnnEntryBreakdown,
        load_time_ns: u64,
        pin: bool,
    ) -> QuorixResult<(bool, Option<KnnGraphPin>)> {
        let mut state = self.inner.state.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(entry) = state.entries.get_mut(&key) {
            entry.freq = entry.freq.saturating_add(1).min(MAX_ENTRY_FREQ);
            if pin {
                entry.pin_count = entry.pin_count.saturating_add(1);
            }
            self.inner.hit_count.fetch_add(1, Ordering::Relaxed);
            let guard = pin.then(|| KnnGraphPin {
                inner: Arc::clone(&self.inner),
                key,
            });
            return Ok((false, guard));
        }

        self.inner.miss_count.fetch_add(1, Ordering::Relaxed);
        let needed_bytes = breakdown.total_bytes();
        let (evicted, ok) = state.ensure_capacity(needed_bytes);
        if evicted > 0 {
            self.inner
                .eviction_count
                .fetch_add(evicted, Ordering::Relaxed);
        }
        if !ok {
            let limit_bytes = state.config.limit_bytes;
            let resident = state.resident_bytes;
            self.inner
                .circuit_breaker_triggered
                .store(true, Ordering::Relaxed);
            self.inner
                .circuit_breaker_triggered_count
                .fetch_add(1, Ordering::Relaxed);
            self.inner
                .load_exception_count
                .fetch_add(1, Ordering::Relaxed);
            return Err(QuorixError::CircuitBreaking {
                reason: format!(
                    "[knn] Data too large, data for [{}:{}:{}] would be [{needed_bytes}], resident [{resident}], which is larger than the limit of [{limit_bytes}]",
                    key.index, key.segment, key.field
                ),
                bytes_wanted: needed_bytes,
                bytes_limit: limit_bytes,
                durability: Some("TRANSIENT".to_owned()),
            });
        }

        let promoted_from_ghost = state.ghost_set.remove(&key);
        let target_queue = if promoted_from_ghost {
            state.ghost.retain(|k| k != &key);
            QueueKind::Main
        } else {
            QueueKind::Small
        };

        state.add_breakdown(breakdown, target_queue);
        state.entries.insert(
            key.clone(),
            CacheEntry {
                breakdown,
                freq: 0,
                pin_count: u64::from(pin),
                queue: target_queue,
                load_time_ns,
            },
        );
        match target_queue {
            QueueKind::Small => state.small.push_back(key.clone()),
            QueueKind::Main => state.main.push_back(key.clone()),
        }
        if state.config.limit_bytes > 0 && state.resident_bytes >= state.config.limit_bytes {
            state.capacity_reached = true;
        }

        self.inner
            .load_success_count
            .fetch_add(1, Ordering::Relaxed);
        self.inner
            .total_load_time_ns
            .fetch_add(load_time_ns, Ordering::Relaxed);
        let guard = pin.then(|| KnnGraphPin {
            inner: Arc::clone(&self.inner),
            key,
        });
        Ok((true, guard))
    }

    /// Evicts all unpinned cached entries belonging to `index`.
    ///
    /// Returns `(evicted_entries, evicted_bytes)`.
    pub fn clear_index(&self, index: &str) -> (u64, u64) {
        let mut state = self.inner.state.lock().unwrap_or_else(|p| p.into_inner());
        let victims: Vec<(KnnCacheKey, QueueKind)> = state
            .entries
            .iter()
            .filter(|(k, e)| k.index == index && e.pin_count == 0)
            .map(|(k, e)| (k.clone(), e.queue))
            .collect();

        let mut evicted_entries = 0u64;
        let mut evicted_bytes = 0u64;
        for (key, queue) in victims {
            state.remove_key_from_queues(&key, queue);
            if let Some(removed) = state.entries.remove(&key) {
                evicted_bytes = evicted_bytes.saturating_add(removed.breakdown.total_bytes());
                state.sub_breakdown(removed.breakdown, queue);
                evicted_entries = evicted_entries.saturating_add(1);
            }
        }
        if evicted_entries > 0 {
            self.inner
                .eviction_count
                .fetch_add(evicted_entries, Ordering::Relaxed);
        }
        if state.resident_bytes < state.config.limit_bytes {
            state.capacity_reached = false;
        }
        (evicted_entries, evicted_bytes)
    }

    /// Returns `true` if at least one cached graph entry exists for `index`.
    #[must_use]
    pub fn has_index_entries(&self, index: &str) -> bool {
        let state = self.inner.state.lock().unwrap_or_else(|p| p.into_inner());
        state.entries.keys().any(|k| k.index == index)
    }

    /// Increments the cumulative `graph_index_requests` counter.
    pub fn record_graph_index_request(&self) {
        self.inner
            .graph_index_requests
            .fetch_add(1, Ordering::Relaxed);
    }

    /// Increments the cumulative `graph_query_requests` and `knn_query_requests` counters.
    pub fn record_graph_query_request(&self) {
        self.inner
            .graph_query_requests
            .fetch_add(1, Ordering::Relaxed);
        self.inner
            .knn_query_requests
            .fetch_add(1, Ordering::Relaxed);
    }

    /// Returns a point-in-time [`KnnCacheStats`] snapshot.
    #[must_use]
    pub fn stats(&self) -> KnnCacheStats {
        let state = self.inner.state.lock().unwrap_or_else(|p| p.into_inner());
        let limit = state.config.limit_bytes;
        let pct = if limit == 0 {
            0.0
        } else {
            ((state.resident_bytes as f64) / (limit as f64) * 100.0).min(999.99)
        };

        let mut per_index: BTreeMap<String, (u64, u64)> = BTreeMap::new();
        let mut pinned_entry_count = 0u64;
        for (key, entry) in &state.entries {
            if entry.pin_count > 0 {
                pinned_entry_count += 1;
            }
            let agg = per_index.entry(key.index.clone()).or_insert((0, 0));
            agg.0 = agg.0.saturating_add(entry.breakdown.total_bytes());
            agg.1 = agg.1.saturating_add(1);
        }
        let indices_in_cache = per_index
            .into_iter()
            .map(|(index, (bytes, count))| {
                let ipct = if limit == 0 {
                    0.0
                } else {
                    (bytes as f64) / (limit as f64) * 100.0
                };
                (
                    index,
                    KnnIndexCacheStats {
                        graph_memory_usage_bytes: bytes,
                        graph_memory_usage_percentage: ipct,
                        graph_count: count,
                    },
                )
            })
            .collect();

        KnnCacheStats {
            graph_memory_usage_bytes: state.resident_bytes,
            hnsw_graph_bytes: state.hnsw_graph_bytes,
            rabitq_code_bytes: state.rabitq_code_bytes,
            soa_factor_bytes: state.soa_factor_bytes,
            graph_memory_limit_bytes: limit,
            graph_memory_usage_percentage: pct,
            cache_capacity_reached: state.capacity_reached,
            circuit_breaker_enabled: state.config.enabled,
            circuit_breaker_triggered: self.inner.circuit_breaker_triggered.load(Ordering::Relaxed),
            circuit_breaker_triggered_count: self
                .inner
                .circuit_breaker_triggered_count
                .load(Ordering::Relaxed),
            eviction_count: self.inner.eviction_count.load(Ordering::Relaxed),
            hit_count: self.inner.hit_count.load(Ordering::Relaxed),
            miss_count: self.inner.miss_count.load(Ordering::Relaxed),
            load_success_count: self.inner.load_success_count.load(Ordering::Relaxed),
            load_exception_count: self.inner.load_exception_count.load(Ordering::Relaxed),
            total_load_time_ns: self.inner.total_load_time_ns.load(Ordering::Relaxed),
            graph_index_requests: self.inner.graph_index_requests.load(Ordering::Relaxed),
            graph_query_requests: self.inner.graph_query_requests.load(Ordering::Relaxed),
            knn_query_requests: self.inner.knn_query_requests.load(Ordering::Relaxed),
            entry_count: state.entries.len() as u64,
            pinned_entry_count,
            ghost_count: state.ghost.len() as u64,
            indices_in_cache,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn breakdown(bytes: u64) -> KnnEntryBreakdown {
        KnnEntryBreakdown {
            graph_bytes: bytes,
            rabitq_code_bytes: 0,
            soa_factor_bytes: 0,
        }
    }

    #[test]
    fn budget_profile_percentages_match_spec() {
        let total = 1024 * 1024 * 1024;
        let balanced = MemoryBudget::from_total_bytes(total, MemoryProfile::Balanced);
        assert_eq!(
            KnnCircuitBreakerConfig::from_budget(&balanced).limit_bytes,
            total / 4
        );
        let vec_heavy = MemoryBudget::from_total_bytes(total, MemoryProfile::VectorHeavy);
        assert_eq!(
            KnnCircuitBreakerConfig::from_budget(&vec_heavy).limit_bytes,
            total * 45 / 100
        );
    }

    #[test]
    fn parse_memory_limit_supports_pct_units_and_raw() {
        let total = 1000;
        assert_eq!(parse_knn_memory_limit("25%", total).unwrap(), 250);
        assert_eq!(parse_knn_memory_limit("45%", total).unwrap(), 450);
        assert_eq!(
            parse_knn_memory_limit("2mb", total).unwrap(),
            2 * 1024 * 1024
        );
        assert_eq!(parse_knn_memory_limit("1kb", total).unwrap(), 1024);
        assert_eq!(parse_knn_memory_limit("512", total).unwrap(), 512);
        assert!(parse_knn_memory_limit("0%", total).is_err());
        assert!(parse_knn_memory_limit("120%", total).is_err());
        assert!(parse_knn_memory_limit("0mb", total).is_err());
    }

    #[test]
    fn s3_fifo_evicts_unpinned_entries_under_pressure() {
        let cache = KnnGraphCache::new(KnnCircuitBreakerConfig::with_limit_bytes(300));
        assert!(
            cache
                .insert_or_touch(KnnCacheKey::new("idx", "s1", "v"), breakdown(100), 10)
                .unwrap()
        );
        assert!(
            cache
                .insert_or_touch(KnnCacheKey::new("idx", "s2", "v"), breakdown(100), 20)
                .unwrap()
        );
        assert!(
            cache
                .insert_or_touch(KnnCacheKey::new("idx", "s3", "v"), breakdown(100), 30)
                .unwrap()
        );
        // Touch s1 so S3-FIFO promotes it to Main on eviction scan.
        assert!(
            cache
                .get_and_pin(&KnnCacheKey::new("idx", "s1", "v"))
                .is_some()
        );

        // Inserting s4 (100B) pushes past 300B; s2 should be evicted while s1 stays resident.
        assert!(
            cache
                .insert_or_touch(KnnCacheKey::new("idx", "s4", "v"), breakdown(100), 40)
                .unwrap()
        );

        let st = cache.stats();
        assert!(st.graph_memory_usage_bytes <= 300);
        assert_eq!(st.eviction_count, 1);
        assert_eq!(st.hit_count, 1);
        assert_eq!(st.miss_count, 4);
        assert_eq!(st.load_success_count, 4);
        assert_eq!(st.total_load_time_ns, 100);
        assert!(st.cache_capacity_reached);
        assert!(
            cache
                .get_and_pin(&KnnCacheKey::new("idx", "s1", "v"))
                .is_some()
        );
        assert!(
            cache
                .get_and_pin(&KnnCacheKey::new("idx", "s2", "v"))
                .is_none()
        );
    }

    #[test]
    fn pinned_entries_trip_circuit_breaker_instead_of_evicting() {
        let cache = KnnGraphCache::new(KnnCircuitBreakerConfig::with_limit_bytes(200));
        let p1 = cache
            .insert_and_pin(KnnCacheKey::new("idx", "s1", "v"), breakdown(100), 5)
            .unwrap();
        let p2 = cache
            .insert_and_pin(KnnCacheKey::new("idx", "s2", "v"), breakdown(100), 5)
            .unwrap();

        let err = cache
            .insert_and_pin(KnnCacheKey::new("idx", "s3", "v"), breakdown(100), 5)
            .expect_err("all entries pinned over limit must trip breaker");
        assert!(matches!(err, QuorixError::CircuitBreaking { .. }));
        assert_eq!(err.status_code(), 429);

        let st = cache.stats();
        assert!(st.circuit_breaker_triggered);
        assert_eq!(st.circuit_breaker_triggered_count, 1);
        assert_eq!(st.load_exception_count, 1);
        assert_eq!(st.pinned_entry_count, 2);

        // Once one pin drops, s3 can evict it and succeed.
        drop(p1);
        let _p3 = cache
            .insert_and_pin(KnnCacheKey::new("idx", "s3", "v"), breakdown(100), 5)
            .expect("unpinned entry can now be evicted");
        drop(p2);
        assert!(cache.stats().eviction_count >= 1);
    }

    #[test]
    fn clear_index_evicts_only_matching_unpinned_entries() {
        let cache = KnnGraphCache::new(KnnCircuitBreakerConfig::with_limit_bytes(1024));
        cache
            .insert_or_touch(
                KnnCacheKey::new("a", "s1", "vec"),
                KnnEntryBreakdown {
                    graph_bytes: 100,
                    rabitq_code_bytes: 40,
                    soa_factor_bytes: 10,
                },
                1,
            )
            .unwrap();
        let _pinned = cache
            .insert_and_pin(KnnCacheKey::new("a", "s2", "vec"), breakdown(50), 1)
            .unwrap();
        cache
            .insert_or_touch(KnnCacheKey::new("b", "s1", "vec"), breakdown(80), 1)
            .unwrap();

        let (evicted, bytes) = cache.clear_index("a");
        assert_eq!(evicted, 1);
        assert_eq!(bytes, 150);
        assert!(cache.has_index_entries("a")); // pinned entry still present
        assert!(cache.has_index_entries("b"));
    }

    #[test]
    fn dynamic_config_shrink_evicts_excess() {
        let cache = KnnGraphCache::new(KnnCircuitBreakerConfig::with_limit_bytes(400));
        for i in 0..4 {
            cache
                .insert_or_touch(
                    KnnCacheKey::new("idx", format!("s{i}"), "v"),
                    breakdown(100),
                    1,
                )
                .unwrap();
        }
        assert_eq!(cache.stats().graph_memory_usage_bytes, 400);
        cache.update_config(None, Some(200), Some(true), Some(4));
        let st = cache.stats();
        assert_eq!(st.graph_memory_usage_bytes, 200);
        assert_eq!(st.eviction_count, 2);
        assert!(cache.config().item_expiry_enabled);
        assert_eq!(cache.config().index_thread_qty, 4);
    }
}
