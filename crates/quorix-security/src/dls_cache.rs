//! `foyer`-backed Document-Level Security (DLS) bitset cache with high-cardinality `${user.name}`
//! bypass.
//!
//! Entries are keyed by `(post_substitution_union_dls_hash, security_epoch, segment_ulid)`.
//! Predicates flagged with `bypass_cache == true` (i.e., templates referencing `${user.name}`) are
//! evaluated directly without touching `foyer::Cache`, preventing cache thrashing and keeping hot
//! role-based bitsets resident.

use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use foyer::{Cache, CacheBuilder, Event, EventListener, S3FifoConfig};
use roaring::RoaringBitmap;

use crate::dls::EffectiveDls;

/// Default maximum entry capacity for [`DlsBitsetCache`].
pub const DEFAULT_DLS_CACHE_CAPACITY: usize = 4_096;

/// Default shard count for [`DlsBitsetCache`].
pub const DEFAULT_DLS_CACHE_SHARDS: usize = 4;

/// Composite cache key isolating DLS bitsets by predicate hash, `security_epoch`, and segment.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct DlsCacheKey {
    /// Order-independent XXH3-64 hash of the post-substitution union DLS clauses.
    pub post_substitution_union_dls_hash: u64,
    /// Cluster-wide monotonically increasing security configuration epoch.
    pub security_epoch: u64,
    /// Unique 128-bit ULID identifying the immutable segment.
    pub segment_ulid: [u8; 16],
}

impl DlsCacheKey {
    /// Constructs a new [`DlsCacheKey`].
    #[must_use]
    pub const fn new(
        post_substitution_union_dls_hash: u64,
        security_epoch: u64,
        segment_ulid: [u8; 16],
    ) -> Self {
        Self {
            post_substitution_union_dls_hash,
            security_epoch,
            segment_ulid,
        }
    }
}

/// Configuration for [`DlsBitsetCache`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DlsCacheConfig {
    /// Maximum number of cached DLS bitset entries.
    pub capacity: usize,
    /// Number of internal `foyer` cache shards.
    pub shards: usize,
}

impl Default for DlsCacheConfig {
    fn default() -> Self {
        Self {
            capacity: DEFAULT_DLS_CACHE_CAPACITY,
            shards: DEFAULT_DLS_CACHE_SHARDS,
        }
    }
}

/// Point-in-time telemetry snapshot for [`DlsBitsetCache`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DlsCacheStats {
    /// Cache hits served from `foyer::Cache`.
    pub hits: u64,
    /// Cache misses that triggered computation and insertion into `foyer::Cache`.
    pub misses: u64,
    /// Total entries inserted into `foyer::Cache`.
    pub inserts: u64,
    /// Direct evaluations performed with `bypass_cache == true` (`${user.name}` templates).
    pub bypass_evaluations: u64,
    /// Total eviction events observed via `foyer::EventListener`.
    pub evictions_observed: u64,
    /// Current entry count reported by `foyer::Cache::usage()`.
    pub entry_count: u64,
}

#[derive(Debug, Default)]
struct DlsCacheCounters {
    hits: AtomicU64,
    misses: AtomicU64,
    inserts: AtomicU64,
    bypass_evaluations: AtomicU64,
    evictions_observed: AtomicU64,
}

struct DlsEvictionListener {
    counters: Arc<DlsCacheCounters>,
}

impl EventListener for DlsEvictionListener {
    type Key = DlsCacheKey;
    type Value = Arc<RoaringBitmap>;

    fn on_leave(&self, reason: Event, _key: &Self::Key, _value: &Self::Value) {
        if matches!(reason, Event::Evict) {
            self.counters
                .evictions_observed
                .fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// Shared `foyer`-backed DLS bitset cache with automatic `${user.name}` bypass.
#[derive(Clone)]
pub struct DlsBitsetCache {
    cache: Cache<DlsCacheKey, Arc<RoaringBitmap>>,
    counters: Arc<DlsCacheCounters>,
}

impl fmt::Debug for DlsBitsetCache {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DlsBitsetCache")
            .field("capacity", &self.cache.capacity())
            .field("stats", &self.stats())
            .finish()
    }
}

impl Default for DlsBitsetCache {
    fn default() -> Self {
        Self::new(DlsCacheConfig::default())
    }
}

impl DlsBitsetCache {
    /// Creates a new [`DlsBitsetCache`] using `foyer`'s S3-FIFO eviction policy.
    #[must_use]
    pub fn new(config: DlsCacheConfig) -> Self {
        let counters = Arc::new(DlsCacheCounters::default());
        let listener: Arc<dyn EventListener<Key = DlsCacheKey, Value = Arc<RoaringBitmap>>> =
            Arc::new(DlsEvictionListener {
                counters: Arc::clone(&counters),
            });

        let cache = CacheBuilder::new(config.capacity.max(1))
            .with_shards(config.shards.max(1))
            .with_eviction_config(S3FifoConfig::default())
            .with_event_listener(listener)
            .build();

        Self { cache, counters }
    }

    /// Looks up or computes the DLS doc-ID bitset for `effective_dls`.
    ///
    /// - Returns `Ok(None)` for [`EffectiveDls::Unrestricted`] without touching the cache.
    /// - When `effective_dls.bypass_cache()` is `true` (`${user.name}` templates), computes the
    ///   bitmap directly, increments `bypass_evaluations`, and performs **zero** `foyer` lookups or
    ///   insertions.
    /// - Otherwise checks `foyer::Cache` using `(canonical_hash, security_epoch, segment_ulid)`.
    pub fn get_or_compute<F, E>(
        &self,
        effective_dls: &EffectiveDls,
        security_epoch: u64,
        segment_ulid: [u8; 16],
        compute: F,
    ) -> Result<Option<Arc<RoaringBitmap>>, E>
    where
        F: FnOnce(&EffectiveDls) -> Result<RoaringBitmap, E>,
    {
        match effective_dls {
            EffectiveDls::Unrestricted => Ok(None),
            EffectiveDls::UnionQueries {
                canonical_hash,
                bypass_cache,
                ..
            } => {
                if *bypass_cache {
                    self.counters
                        .bypass_evaluations
                        .fetch_add(1, Ordering::Relaxed);
                    let bitmap = compute(effective_dls)?;
                    return Ok(Some(Arc::new(bitmap)));
                }

                let key = DlsCacheKey::new(*canonical_hash, security_epoch, segment_ulid);
                if let Some(entry) = self.cache.get(&key) {
                    self.counters.hits.fetch_add(1, Ordering::Relaxed);
                    return Ok(Some(Arc::clone(entry.value())));
                }

                self.counters.misses.fetch_add(1, Ordering::Relaxed);
                let bitmap = Arc::new(compute(effective_dls)?);
                self.cache.insert(key, Arc::clone(&bitmap));
                self.counters.inserts.fetch_add(1, Ordering::Relaxed);
                Ok(Some(bitmap))
            }
        }
    }

    /// Returns a point-in-time [`DlsCacheStats`] snapshot.
    #[must_use]
    pub fn stats(&self) -> DlsCacheStats {
        DlsCacheStats {
            hits: self.counters.hits.load(Ordering::Relaxed),
            misses: self.counters.misses.load(Ordering::Relaxed),
            inserts: self.counters.inserts.load(Ordering::Relaxed),
            bypass_evaluations: self.counters.bypass_evaluations.load(Ordering::Relaxed),
            evictions_observed: self.counters.evictions_observed.load(Ordering::Relaxed),
            entry_count: self.cache.usage() as u64,
        }
    }

    /// Removes all entries from the cache.
    pub fn invalidate_all(&self) {
        self.cache.clear();
    }
}
