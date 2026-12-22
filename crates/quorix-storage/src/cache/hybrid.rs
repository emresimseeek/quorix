//! `foyer` S3-FIFO hybrid RAM + optional NVMe disk-spill cache wrapper.
//!
//! Sized strictly to the `foyer` cache budget pool from [`quorix_common::MemoryBudget`] (`10%` in
//! `balanced` profile) with byte-weighted S3-FIFO eviction and explicit telemetry via
//! [`CacheStats`].

use std::fmt::Debug;
use std::marker::PhantomData;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use foyer::{
    BlockEngineConfig, Compression, DeviceBuilder, Event, EventListener, EvictionConfig,
    FsDeviceBuilder, HybridCache, HybridCacheBuilder, HybridCachePolicy, PsyncIoEngineConfig,
    RecoverMode, S3FifoConfig, StorageKey, StorageValue,
};
use quorix_common::{MemoryBudget, QuorixError, QuorixResult};

/// Default shard count for in-memory `foyer` S3-FIFO cache partitioning.
pub const DEFAULT_CACHE_SHARDS: usize = 16;

/// Default minimum disk-spill capacity (`64 MiB`) when a `disk_dir` is provided without an
/// explicit `disk_bytes` limit.
pub const DEFAULT_DISK_CACHE_BYTES: usize = 64 * 1024 * 1024;

/// Maximum `foyer` block-engine block size (`16 MiB`).
const MAX_BLOCK_SIZE_BYTES: usize = 16 * 1024 * 1024;

/// Minimum `foyer` block-engine block size (`64 KiB`, 4K-aligned).
const MIN_BLOCK_SIZE_BYTES: usize = 64 * 1024;

/// Configuration for [`QuorixHybridCache`].
#[derive(Debug, Clone)]
pub struct QuorixHybridCacheConfig {
    /// Human-readable cache instance name used for diagnostics and metrics.
    pub name: String,
    /// Hard RAM byte ceiling (sized from `MemoryBudget::foyer_cache_bytes` in production).
    pub memory_bytes: usize,
    /// Optional NVMe / filesystem disk-spill capacity in bytes. Ignored when `disk_dir` is `None`.
    pub disk_bytes: usize,
    /// Optional directory enabling hybrid RAM + NVMe disk-spill mode (`None` = RAM-only).
    pub disk_dir: Option<PathBuf>,
    /// In-memory S3-FIFO eviction configuration.
    pub s3fifo: S3FifoConfig,
    /// Number of internal memory cache shards for concurrent access.
    pub shards: usize,
    /// Optional compression applied to entries spilled to disk.
    pub compression: Compression,
    /// Whether to flush in-memory entries to disk when closing the cache.
    pub flush_on_close: bool,
}

impl QuorixHybridCacheConfig {
    /// Creates a RAM-only cache configuration with the given byte budget.
    #[must_use]
    pub fn ram_only(name: impl Into<String>, memory_bytes: usize) -> Self {
        Self {
            name: name.into(),
            memory_bytes: memory_bytes.max(1024),
            disk_bytes: 0,
            disk_dir: None,
            s3fifo: S3FifoConfig::default(),
            shards: DEFAULT_CACHE_SHARDS,
            compression: Compression::None,
            flush_on_close: false,
        }
    }

    /// Creates a cache configuration sized strictly to `budget.foyer_cache_bytes`.
    #[must_use]
    pub fn from_memory_budget(
        name: impl Into<String>,
        budget: &MemoryBudget,
        disk_dir: Option<PathBuf>,
        disk_bytes: usize,
    ) -> Self {
        let memory_bytes = usize::try_from(budget.foyer_cache_bytes)
            .unwrap_or(usize::MAX)
            .max(1024);
        Self {
            name: name.into(),
            memory_bytes,
            disk_bytes,
            disk_dir,
            s3fifo: S3FifoConfig::default(),
            shards: DEFAULT_CACHE_SHARDS,
            compression: Compression::None,
            flush_on_close: false,
        }
    }

    /// Enables hybrid RAM + NVMe disk-spill mode using `dir` and `disk_bytes` capacity.
    #[must_use]
    pub fn with_disk_spill(mut self, dir: PathBuf, disk_bytes: usize) -> Self {
        self.disk_dir = Some(dir);
        self.disk_bytes = disk_bytes;
        self
    }

    /// Overrides the S3-FIFO eviction parameters.
    #[must_use]
    pub fn with_s3fifo(mut self, s3fifo: S3FifoConfig) -> Self {
        self.s3fifo = s3fifo;
        self
    }

    /// Sets the shard count for the in-memory S3-FIFO cache.
    #[must_use]
    pub fn with_shards(mut self, shards: usize) -> Self {
        self.shards = shards.max(1);
        self
    }

    /// Sets disk-spill compression mode.
    #[must_use]
    pub fn with_compression(mut self, compression: Compression) -> Self {
        self.compression = compression;
        self
    }

    /// Controls whether in-memory entries are flushed to disk on cache close.
    #[must_use]
    pub fn with_flush_on_close(mut self, flush_on_close: bool) -> Self {
        self.flush_on_close = flush_on_close;
        self
    }
}

/// Point-in-time telemetry snapshot for a [`QuorixHybridCache`], [`super::SegmentFilterCache`],
/// or [`super::ShardRequestCache`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CacheStats {
    /// Total cache hits (served from RAM or reloaded from NVMe disk spill).
    pub hits: u64,
    /// Total cache misses (not present in RAM or disk spill).
    pub misses: u64,
    /// Total entries admitted/inserted into the cache.
    pub admissions: u64,
    /// Total entries evicted from RAM due to S3-FIFO capacity pressure.
    pub evictions: u64,
    /// Total entries invalidated via explicit remove/invalidate/clear calls.
    pub invalidations: u64,
    /// Current estimated in-memory footprint in bytes reported by `foyer`.
    pub estimated_memory_bytes: u64,
    /// Whether NVMe / filesystem disk spill is enabled on this cache instance.
    pub disk_spill_enabled: bool,
}

/// Lock-free atomic counters backing [`CacheStats`].
#[derive(Debug, Default)]
pub(crate) struct CacheStatsTracker {
    hits: AtomicU64,
    misses: AtomicU64,
    admissions: AtomicU64,
    evictions: AtomicU64,
    invalidations: AtomicU64,
}

impl CacheStatsTracker {
    pub(crate) fn record_hit(&self) {
        self.hits.fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn record_miss(&self) {
        self.misses.fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn record_admission(&self) {
        self.admissions.fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn record_eviction(&self) {
        self.evictions.fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn record_invalidation(&self, count: u64) {
        self.invalidations.fetch_add(count, Ordering::Relaxed);
    }

    pub(crate) fn snapshot(
        &self,
        estimated_memory_bytes: u64,
        disk_spill_enabled: bool,
    ) -> CacheStats {
        CacheStats {
            hits: self.hits.load(Ordering::Relaxed),
            misses: self.misses.load(Ordering::Relaxed),
            admissions: self.admissions.load(Ordering::Relaxed),
            evictions: self.evictions.load(Ordering::Relaxed),
            invalidations: self.invalidations.load(Ordering::Relaxed),
            estimated_memory_bytes,
            disk_spill_enabled,
        }
    }
}

struct StatsEventListener<K, V> {
    stats: Arc<CacheStatsTracker>,
    _marker: PhantomData<fn() -> (K, V)>,
}

impl<K, V> EventListener for StatsEventListener<K, V>
where
    K: StorageKey,
    V: StorageValue,
{
    type Key = K;
    type Value = V;

    fn on_leave(&self, reason: Event, _key: &Self::Key, _value: &Self::Value)
    where
        Self::Key: foyer::Key,
        Self::Value: foyer::Value,
    {
        if matches!(reason, Event::Evict) {
            self.stats.record_eviction();
        }
    }
}

#[inline]
pub(crate) fn internal_err(reason: String) -> QuorixError {
    QuorixError::Internal {
        reason,
        caused_by: None,
    }
}

/// Thin Quorix wrapper over `foyer::HybridCache` using S3-FIFO RAM eviction and optional NVMe
/// disk spill (`WriteOnEviction`).
pub struct QuorixHybridCache<K, V>
where
    K: StorageKey,
    V: StorageValue,
{
    inner: HybridCache<K, V>,
    stats: Arc<CacheStatsTracker>,
    memory_budget_bytes: usize,
    disk_budget_bytes: usize,
    disk_spill_enabled: bool,
}

impl<K, V> Debug for QuorixHybridCache<K, V>
where
    K: StorageKey,
    V: StorageValue,
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("QuorixHybridCache")
            .field("name", &self.inner.name())
            .field("memory_budget_bytes", &self.memory_budget_bytes)
            .field("disk_budget_bytes", &self.disk_budget_bytes)
            .field("disk_spill_enabled", &self.disk_spill_enabled)
            .finish()
    }
}

impl<K, V> Clone for QuorixHybridCache<K, V>
where
    K: StorageKey,
    V: StorageValue,
{
    fn clone(&self) -> Self {
        Self {
            inner: self.inner.clone(),
            stats: Arc::clone(&self.stats),
            memory_budget_bytes: self.memory_budget_bytes,
            disk_budget_bytes: self.disk_budget_bytes,
            disk_spill_enabled: self.disk_spill_enabled,
        }
    }
}

impl<K, V> QuorixHybridCache<K, V>
where
    K: StorageKey + Clone + Debug,
    V: StorageValue + Clone + Debug,
{
    /// Opens a [`QuorixHybridCache`] backed by `foyer`'s S3-FIFO memory cache and optional
    /// block-engine NVMe disk spill.
    ///
    /// Note: in hybrid mode (`disk_dir: Some(_)`), `foyer` requires an active Tokio runtime.
    pub async fn open(config: QuorixHybridCacheConfig) -> QuorixResult<Self> {
        let stats = Arc::new(CacheStatsTracker::default());
        let listener: Arc<dyn EventListener<Key = K, Value = V>> = Arc::new(StatsEventListener {
            stats: Arc::clone(&stats),
            _marker: PhantomData,
        });

        let memory_budget_bytes = config.memory_bytes.max(1024);
        let shards = config.shards.max(1);

        let memory_builder = HybridCacheBuilder::new()
            .with_name(config.name)
            .with_policy(HybridCachePolicy::WriteOnEviction)
            .with_flush_on_close(config.flush_on_close)
            .with_event_listener(listener)
            .memory(memory_budget_bytes)
            .with_shards(shards)
            .with_eviction_config(EvictionConfig::S3Fifo(config.s3fifo))
            .with_weighter(|k: &K, v: &V| {
                k.estimated_size().saturating_add(v.estimated_size()).max(1)
            });

        let (inner, disk_budget_bytes, disk_spill_enabled) = match config.disk_dir {
            Some(dir) => {
                std::fs::create_dir_all(&dir).map_err(|err| {
                    internal_err(format!(
                        "failed to create foyer disk cache directory [{}]: {err}",
                        dir.display()
                    ))
                })?;

                let requested_disk = if config.disk_bytes == 0 {
                    DEFAULT_DISK_CACHE_BYTES
                } else {
                    config.disk_bytes
                };
                let block_size = select_block_size(requested_disk);
                let aligned_disk = align_down_4k(requested_disk.max(block_size.saturating_mul(2)));
                let buffer_pool_size = block_size.min(MAX_BLOCK_SIZE_BYTES);
                let submit_queue_size = block_size.saturating_mul(2).max(256 * 1024);

                let device = FsDeviceBuilder::new(&dir)
                    .with_capacity(aligned_disk)
                    .build()
                    .map_err(|err| {
                        internal_err(format!("failed to build foyer FsDevice: {err}"))
                    })?;

                let engine_cfg = BlockEngineConfig::new(device)
                    .with_block_size(block_size)
                    .with_buffer_pool_size(buffer_pool_size)
                    .with_submit_queue_size_threshold(submit_queue_size)
                    .with_flushers(1)
                    .with_reclaimers(1)
                    .with_clean_block_threshold(1);

                let cache = memory_builder
                    .storage()
                    .with_compression(config.compression)
                    .with_io_engine_config(PsyncIoEngineConfig::new())
                    .with_engine_config(engine_cfg)
                    .with_recover_mode(RecoverMode::Quiet)
                    .build()
                    .await
                    .map_err(|err| {
                        internal_err(format!("failed to open foyer hybrid cache: {err}"))
                    })?;

                (cache, aligned_disk, true)
            }
            None => {
                let cache = memory_builder.storage().build().await.map_err(|err| {
                    internal_err(format!("failed to open foyer RAM-only cache: {err}"))
                })?;
                (cache, 0, false)
            }
        };

        Ok(Self {
            inner,
            stats,
            memory_budget_bytes,
            disk_budget_bytes,
            disk_spill_enabled,
        })
    }

    /// Returns the configured hard RAM byte budget.
    #[must_use]
    pub const fn memory_budget_bytes(&self) -> usize {
        self.memory_budget_bytes
    }

    /// Returns the configured disk-spill capacity in bytes (`0` in RAM-only mode).
    #[must_use]
    pub const fn disk_budget_bytes(&self) -> usize {
        self.disk_budget_bytes
    }

    /// Returns `true` when NVMe / filesystem disk spill is active.
    #[must_use]
    pub const fn is_disk_spill_enabled(&self) -> bool {
        self.disk_spill_enabled
    }

    /// Returns current estimated RAM usage in bytes from `foyer`.
    #[must_use]
    pub fn estimated_memory_bytes(&self) -> u64 {
        self.inner.memory().usage() as u64
    }

    /// Inserts or replaces an entry in the cache.
    pub fn insert(&self, key: K, value: V) {
        self.inner.insert(key, value);
        self.stats.record_admission();
    }

    /// Retrieves a cached entry by key from RAM, transparently reloading from NVMe disk spill on
    /// RAM eviction.
    pub async fn get(&self, key: &K) -> QuorixResult<Option<V>> {
        match self.inner.get(key).await {
            Ok(Some(entry)) => {
                self.stats.record_hit();
                Ok(Some(entry.value().clone()))
            }
            Ok(None) => {
                self.stats.record_miss();
                Ok(None)
            }
            Err(err) => Err(internal_err(format!(
                "foyer hybrid cache get failed: {err}"
            ))),
        }
    }

    /// Checks whether `key` is currently resident in the in-memory S3-FIFO tier.
    #[must_use]
    pub fn contains_in_memory(&self, key: &K) -> bool {
        self.inner.memory().contains(key)
    }

    /// Removes `key` from both RAM and disk spill tiers and records an invalidation.
    pub fn remove(&self, key: &K) {
        self.inner.remove(key);
        self.stats.record_invalidation(1);
    }

    /// Waits for pending background disk-spill flushes and reclaims to settle.
    pub async fn wait_storage(&self) {
        self.inner.storage().wait().await;
    }

    /// Clears all entries from both RAM and disk spill tiers.
    pub async fn clear(&self) -> QuorixResult<()> {
        self.inner
            .clear()
            .await
            .map_err(|err| internal_err(format!("foyer hybrid cache clear failed: {err}")))?;
        self.stats.record_invalidation(1);
        Ok(())
    }

    /// Gracefully closes the underlying `foyer` cache.
    pub async fn close(&self) -> QuorixResult<()> {
        self.inner
            .close()
            .await
            .map_err(|err| internal_err(format!("foyer hybrid cache close failed: {err}")))
    }

    /// Returns a point-in-time [`CacheStats`] snapshot.
    #[must_use]
    pub fn stats(&self) -> CacheStats {
        self.stats
            .snapshot(self.estimated_memory_bytes(), self.disk_spill_enabled)
    }
}

#[inline]
const fn align_down_4k(bytes: usize) -> usize {
    bytes & !4095
}

#[inline]
fn select_block_size(disk_bytes: usize) -> usize {
    if disk_bytes >= 64 * 1024 * 1024 {
        MAX_BLOCK_SIZE_BYTES
    } else {
        let quarter = align_down_4k(disk_bytes / 4);
        quarter.clamp(MIN_BLOCK_SIZE_BYTES, MAX_BLOCK_SIZE_BYTES)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn config_derives_from_memory_budget() {
        let total = 32u64 * 1024 * 1024 * 1024;
        let budget = MemoryBudget::from_total_bytes(total, quorix_common::MemoryProfile::Balanced);
        let cfg = QuorixHybridCacheConfig::from_memory_budget("test", &budget, None, 0);
        assert_eq!(cfg.memory_bytes as u64, budget.foyer_cache_bytes);
        assert!(cfg.disk_dir.is_none());
    }

    #[test]
    fn block_size_selection_respects_4k_alignment_and_bounds() {
        assert_eq!(select_block_size(128 * 1024 * 1024), MAX_BLOCK_SIZE_BYTES);
        assert_eq!(select_block_size(4 * 1024 * 1024), 1024 * 1024);
        assert_eq!(select_block_size(128 * 1024), MIN_BLOCK_SIZE_BYTES);
        assert!(select_block_size(4 * 1024 * 1024).is_multiple_of(4096));
    }
}
