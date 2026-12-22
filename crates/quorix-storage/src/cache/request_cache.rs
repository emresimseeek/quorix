//! Shard-level `size=0` request cache (`index.requests.cache.enable`, `?request_cache=true`)
//! backed by [`QuorixHybridCache`].
//!
//! Guarantees 100% stale-read immunity after `_refresh` via:
//! - Embedding `commit_gen` directly inside [`RequestCacheKey`].
//! - Per-index epoch bumps on [`ShardRequestCache::invalidate_index`] and global/index epoch
//!   bumps on [`ShardRequestCache::clear`] (`POST /{index}/_cache/clear`).
//! - Security isolation via `security_key_hash`.

use std::io::{Read, Write};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{PoisonError, RwLock};

use foyer::{Code, Error as FoyerError};
use hashbrown::{HashMap, HashSet};
use quorix_common::QuorixResult;
use serde::{Deserialize, Serialize};
use xxhash_rust::xxh3::xxh3_64;

use super::hybrid::{CacheStats, QuorixHybridCache, QuorixHybridCacheConfig};

/// Serialized byte size of [`RequestCacheKey`] (`8 + 4 + 8 + 8 + 8`).
pub const REQUEST_CACHE_KEY_ENCODED_LEN: usize = 36;

/// Serialized byte size of [`VersionedRequestKey`] (`36 + 8 + 8`).
const VERSIONED_REQUEST_KEY_ENCODED_LEN: usize = REQUEST_CACHE_KEY_ENCODED_LEN + 16;

/// Target flags matching OpenSearch `POST /{index}/_cache/clear` semantics.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct CacheClearTarget {
    /// Clear the query/filter bitset cache (`?query=true`).
    pub query: bool,
    /// Clear the shard request cache (`?request=true`).
    pub request: bool,
    /// Clear fielddata / global ordinals cache (`?fielddata=true`).
    pub fielddata: bool,
    /// Optional index name hash scoping the clear to a single index (`None` = all indices).
    pub index: Option<u64>,
}

impl CacheClearTarget {
    /// Creates a target that clears all cache types across all indices.
    #[must_use]
    pub const fn all() -> Self {
        Self {
            query: true,
            request: true,
            fielddata: true,
            index: None,
        }
    }

    /// Creates a target that clears only the shard request cache (optionally scoped to an index).
    #[must_use]
    pub const fn request_only(index: Option<u64>) -> Self {
        Self {
            query: false,
            request: true,
            fielddata: false,
            index,
        }
    }

    /// Creates a target that clears only the query/filter cache (optionally scoped to an index).
    #[must_use]
    pub const fn query_only(index: Option<u64>) -> Self {
        Self {
            query: true,
            request: false,
            fielddata: false,
            index,
        }
    }
}

/// Computes a deterministic 64-bit hash for an index name suitable for [`RequestCacheKey`] and
/// [`CacheClearTarget`].
#[must_use]
pub fn hash_index_name(index_name: &str) -> u64 {
    xxh3_64(index_name.as_bytes())
}

/// Cache key identifying a `size=0` aggregation/count response for a specific shard commit
/// generation and security principal.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct RequestCacheKey {
    /// Hash of the target index name (`hash_index_name`).
    pub index_name_hash: u64,
    /// Zero-based shard identifier.
    pub shard_id: u32,
    /// Shard commit generation (`commit_<gen>.qmeta`), bumped on every `_refresh`.
    pub commit_gen: u64,
    /// Security context hash isolating cached responses across principals/roles/DLS.
    pub security_key_hash: u64,
    /// Canonical hash of the normalized `size=0` request body/parameters.
    pub canonical_request_hash: u64,
}

impl RequestCacheKey {
    /// Constructs a new [`RequestCacheKey`].
    #[must_use]
    pub const fn new(
        index_name_hash: u64,
        shard_id: u32,
        commit_gen: u64,
        security_key_hash: u64,
        canonical_request_hash: u64,
    ) -> Self {
        Self {
            index_name_hash,
            shard_id,
            commit_gen,
            security_key_hash,
            canonical_request_hash,
        }
    }

    /// Encodes this key into a fixed 36-byte little-endian buffer.
    #[must_use]
    pub fn to_bytes(&self) -> [u8; REQUEST_CACHE_KEY_ENCODED_LEN] {
        let mut out = [0u8; REQUEST_CACHE_KEY_ENCODED_LEN];
        out[0..8].copy_from_slice(&self.index_name_hash.to_le_bytes());
        out[8..12].copy_from_slice(&self.shard_id.to_le_bytes());
        out[12..20].copy_from_slice(&self.commit_gen.to_le_bytes());
        out[20..28].copy_from_slice(&self.security_key_hash.to_le_bytes());
        out[28..36].copy_from_slice(&self.canonical_request_hash.to_le_bytes());
        out
    }

    /// Decodes a [`RequestCacheKey`] from a fixed 36-byte little-endian buffer.
    #[must_use]
    pub fn from_bytes(bytes: &[u8; REQUEST_CACHE_KEY_ENCODED_LEN]) -> Self {
        let mut idx = [0u8; 8];
        let mut shard = [0u8; 4];
        let mut commit_gen = [0u8; 8];
        let mut sec = [0u8; 8];
        let mut req = [0u8; 8];
        idx.copy_from_slice(&bytes[0..8]);
        shard.copy_from_slice(&bytes[8..12]);
        commit_gen.copy_from_slice(&bytes[12..20]);
        sec.copy_from_slice(&bytes[20..28]);
        req.copy_from_slice(&bytes[28..36]);
        Self {
            index_name_hash: u64::from_le_bytes(idx),
            shard_id: u32::from_le_bytes(shard),
            commit_gen: u64::from_le_bytes(commit_gen),
            security_key_hash: u64::from_le_bytes(sec),
            canonical_request_hash: u64::from_le_bytes(req),
        }
    }
}

impl Code for RequestCacheKey {
    fn encode(&self, writer: &mut impl Write) -> foyer::Result<()> {
        writer
            .write_all(&self.to_bytes())
            .map_err(FoyerError::io_error)
    }

    fn decode(reader: &mut impl Read) -> foyer::Result<Self> {
        let mut buf = [0u8; REQUEST_CACHE_KEY_ENCODED_LEN];
        reader.read_exact(&mut buf).map_err(FoyerError::io_error)?;
        Ok(Self::from_bytes(&buf))
    }

    fn estimated_size(&self) -> usize {
        REQUEST_CACHE_KEY_ENCODED_LEN
    }
}

/// Internal `foyer` key embedding both per-index and global invalidation epochs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct VersionedRequestKey {
    key: RequestCacheKey,
    index_epoch: u64,
    global_epoch: u64,
}

impl Code for VersionedRequestKey {
    fn encode(&self, writer: &mut impl Write) -> foyer::Result<()> {
        writer
            .write_all(&self.key.to_bytes())
            .map_err(FoyerError::io_error)?;
        writer
            .write_all(&self.index_epoch.to_le_bytes())
            .map_err(FoyerError::io_error)?;
        writer
            .write_all(&self.global_epoch.to_le_bytes())
            .map_err(FoyerError::io_error)
    }

    fn decode(reader: &mut impl Read) -> foyer::Result<Self> {
        let mut key_buf = [0u8; REQUEST_CACHE_KEY_ENCODED_LEN];
        let mut idx_epoch_buf = [0u8; 8];
        let mut glb_epoch_buf = [0u8; 8];
        reader
            .read_exact(&mut key_buf)
            .map_err(FoyerError::io_error)?;
        reader
            .read_exact(&mut idx_epoch_buf)
            .map_err(FoyerError::io_error)?;
        reader
            .read_exact(&mut glb_epoch_buf)
            .map_err(FoyerError::io_error)?;
        Ok(Self {
            key: RequestCacheKey::from_bytes(&key_buf),
            index_epoch: u64::from_le_bytes(idx_epoch_buf),
            global_epoch: u64::from_le_bytes(glb_epoch_buf),
        })
    }

    fn estimated_size(&self) -> usize {
        VERSIONED_REQUEST_KEY_ENCODED_LEN
    }
}

/// Configuration for [`ShardRequestCache`].
#[derive(Debug, Clone)]
pub struct RequestCacheConfig {
    /// Underlying `foyer` hybrid cache configuration.
    pub hybrid: QuorixHybridCacheConfig,
    /// Whether the shard request cache is enabled (`index.requests.cache.enable`).
    pub enabled: bool,
}

impl RequestCacheConfig {
    /// Builds an enabled RAM-only request cache configuration.
    #[must_use]
    pub fn ram_only(name: impl Into<String>, memory_bytes: usize) -> Self {
        Self {
            hybrid: QuorixHybridCacheConfig::ram_only(name, memory_bytes),
            enabled: true,
        }
    }

    /// Sets whether request caching is enabled.
    #[must_use]
    pub fn with_enabled(mut self, enabled: bool) -> Self {
        self.enabled = enabled;
        self
    }

    /// Overrides the underlying `foyer` hybrid cache config.
    #[must_use]
    pub fn with_hybrid(mut self, hybrid: QuorixHybridCacheConfig) -> Self {
        self.hybrid = hybrid;
        self
    }
}

/// Pure epoch registry ensuring O(1) stale-read immunity across RAM and disk-spill tiers.
#[derive(Debug, Default)]
struct EpochRegistry {
    global_epoch: AtomicU64,
    state: RwLock<EpochState>,
}

#[derive(Debug, Default)]
struct EpochState {
    index_epochs: HashMap<u64, u64>,
    keys_by_index: HashMap<u64, HashSet<VersionedRequestKey>>,
}

impl EpochRegistry {
    fn versioned_key(&self, key: RequestCacheKey) -> VersionedRequestKey {
        let global_epoch = self.global_epoch.load(Ordering::Acquire);
        let state = self.state.read().unwrap_or_else(PoisonError::into_inner);
        let index_epoch = state
            .index_epochs
            .get(&key.index_name_hash)
            .copied()
            .unwrap_or(0);
        VersionedRequestKey {
            key,
            index_epoch,
            global_epoch,
        }
    }

    fn track(&self, key: RequestCacheKey) -> VersionedRequestKey {
        let global_epoch = self.global_epoch.load(Ordering::Acquire);
        let mut state = self.state.write().unwrap_or_else(PoisonError::into_inner);
        let index_epoch = state
            .index_epochs
            .get(&key.index_name_hash)
            .copied()
            .unwrap_or(0);
        let vkey = VersionedRequestKey {
            key,
            index_epoch,
            global_epoch,
        };
        state
            .keys_by_index
            .entry(key.index_name_hash)
            .or_default()
            .insert(vkey);
        vkey
    }

    fn invalidate_index(&self, index_name_hash: u64) -> Vec<VersionedRequestKey> {
        let mut state = self.state.write().unwrap_or_else(PoisonError::into_inner);
        let epoch = state.index_epochs.entry(index_name_hash).or_insert(0);
        *epoch = epoch.wrapping_add(1);
        state
            .keys_by_index
            .remove(&index_name_hash)
            .map(|keys| keys.into_iter().collect())
            .unwrap_or_default()
    }

    fn invalidate_all(&self) -> Vec<VersionedRequestKey> {
        self.global_epoch.fetch_add(1, Ordering::AcqRel);
        let mut state = self.state.write().unwrap_or_else(PoisonError::into_inner);
        let mut removed = Vec::new();
        for (_idx, keys) in state.keys_by_index.drain() {
            removed.extend(keys);
        }
        removed
    }

    #[cfg(test)]
    fn index_epoch(&self, index_name_hash: u64) -> u64 {
        let state = self.state.read().unwrap_or_else(PoisonError::into_inner);
        state
            .index_epochs
            .get(&index_name_hash)
            .copied()
            .unwrap_or(0)
    }

    #[cfg(test)]
    fn current_global_epoch(&self) -> u64 {
        self.global_epoch.load(Ordering::Acquire)
    }
}

/// Shard-level request cache for `size=0` aggregation/count payloads.
pub struct ShardRequestCache {
    cache: QuorixHybridCache<VersionedRequestKey, Vec<u8>>,
    epochs: EpochRegistry,
    enabled: bool,
}

impl ShardRequestCache {
    /// Opens a new [`ShardRequestCache`].
    pub async fn open(config: RequestCacheConfig) -> QuorixResult<Self> {
        let cache = QuorixHybridCache::open(config.hybrid).await?;
        Ok(Self {
            cache,
            epochs: EpochRegistry::default(),
            enabled: config.enabled,
        })
    }

    /// Returns `true` if request caching is enabled (`index.requests.cache.enable`).
    #[must_use]
    pub const fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// Looks up a cached serialized `size=0` response payload for `key`.
    pub async fn get(&self, key: &RequestCacheKey) -> QuorixResult<Option<Vec<u8>>> {
        if !self.enabled {
            return Ok(None);
        }
        let vkey = self.epochs.versioned_key(*key);
        self.cache.get(&vkey).await
    }

    /// Inserts a serialized `size=0` response payload for `key`.
    pub fn insert(&self, key: RequestCacheKey, payload: Vec<u8>) {
        if !self.enabled {
            return;
        }
        let vkey = self.epochs.track(key);
        self.cache.insert(vkey, payload);
    }

    /// Returns the cached payload on hit, or computes and caches it via `compute` on miss.
    pub async fn get_or_compute<F>(&self, key: RequestCacheKey, compute: F) -> QuorixResult<Vec<u8>>
    where
        F: FnOnce() -> QuorixResult<Vec<u8>>,
    {
        if !self.enabled {
            return compute();
        }
        if let Some(hit) = self.get(&key).await? {
            return Ok(hit);
        }
        let payload = compute()?;
        self.insert(key, payload.clone());
        Ok(payload)
    }

    /// Immediately invalidates all cached requests belonging to `index_name_hash` by bumping its
    /// per-index epoch and removing tracked keys from RAM and disk spill.
    pub fn invalidate_index(&self, index_name_hash: u64) -> usize {
        let keys = self.epochs.invalidate_index(index_name_hash);
        let count = keys.len();
        for vkey in keys {
            self.cache.remove(&vkey);
        }
        count
    }

    /// Clears cached request payloads according to `target` (`POST /{index}/_cache/clear`).
    ///
    /// When `target.request` is `false`, this is a no-op returning `Ok(0)`.
    /// When `target.request` is `true` and `target.index` is `Some(idx)`, only that index's epoch
    /// is bumped and its entries removed. When `target.index` is `None`, the global epoch is
    /// bumped and the backing hybrid cache is cleared.
    pub async fn clear(&self, target: &CacheClearTarget) -> QuorixResult<usize> {
        if !target.request {
            return Ok(0);
        }
        match target.index {
            Some(index_hash) => Ok(self.invalidate_index(index_hash)),
            None => {
                let keys = self.epochs.invalidate_all();
                let count = keys.len();
                for vkey in keys {
                    self.cache.remove(&vkey);
                }
                self.cache.clear().await?;
                Ok(count)
            }
        }
    }

    /// Checks whether `key` is currently resident in the RAM S3-FIFO tier.
    #[must_use]
    pub fn contains_in_memory(&self, key: &RequestCacheKey) -> bool {
        if !self.enabled {
            return false;
        }
        let vkey = self.epochs.versioned_key(*key);
        self.cache.contains_in_memory(&vkey)
    }

    /// Returns a point-in-time [`CacheStats`] snapshot.
    #[must_use]
    pub fn stats(&self) -> CacheStats {
        self.cache.stats()
    }

    /// Returns the configured RAM byte ceiling.
    #[must_use]
    pub const fn memory_budget_bytes(&self) -> usize {
        self.cache.memory_budget_bytes()
    }

    /// Returns the current estimated in-memory footprint in bytes.
    #[must_use]
    pub fn estimated_memory_bytes(&self) -> u64 {
        self.cache.estimated_memory_bytes()
    }

    /// Waits for background disk-spill flushes and reclaims to settle.
    pub async fn wait_storage(&self) {
        self.cache.wait_storage().await;
    }

    /// Gracefully closes the underlying `foyer` cache.
    pub async fn close(&self) -> QuorixResult<()> {
        self.cache.close().await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn request_cache_key_round_trips_bytes() {
        let idx = hash_index_name("logs-2026");
        let key = RequestCacheKey::new(idx, 3, 42, 0xABCD_EF01_2345_6789, 0x1122_3344_5566_7788);
        let bytes = key.to_bytes();
        assert_eq!(bytes.len(), REQUEST_CACHE_KEY_ENCODED_LEN);
        let decoded = RequestCacheKey::from_bytes(&bytes);
        assert_eq!(decoded, key);
    }

    #[test]
    fn epoch_registry_isolates_index_and_global_invalidations() {
        let epochs = EpochRegistry::default();
        let idx_a = hash_index_name("idx-a");
        let idx_b = hash_index_name("idx-b");
        let key_a = RequestCacheKey::new(idx_a, 0, 1, 10, 100);
        let key_b = RequestCacheKey::new(idx_b, 0, 1, 10, 100);

        let va0 = epochs.track(key_a);
        let vb0 = epochs.track(key_b);
        assert_eq!(va0.index_epoch, 0);
        assert_eq!(vb0.index_epoch, 0);
        assert_eq!(epochs.current_global_epoch(), 0);

        let dropped_a = epochs.invalidate_index(idx_a);
        assert_eq!(dropped_a, vec![va0]);
        assert_eq!(epochs.index_epoch(idx_a), 1);
        assert_eq!(epochs.index_epoch(idx_b), 0);
        assert_ne!(epochs.versioned_key(key_a), va0);
        assert_eq!(epochs.versioned_key(key_b), vb0);

        let dropped_all = epochs.invalidate_all();
        assert_eq!(dropped_all, vec![vb0]);
        assert_eq!(epochs.current_global_epoch(), 1);
        assert_ne!(epochs.versioned_key(key_b), vb0);
    }

    #[test]
    fn commit_gen_distinguishes_refreshed_keys() {
        let idx = hash_index_name("metrics");
        let gen1 = RequestCacheKey::new(idx, 0, 1, 99, 777);
        let gen2 = RequestCacheKey::new(idx, 0, 2, 99, 777);
        assert_ne!(gen1, gen2);
        assert_ne!(gen1.to_bytes(), gen2.to_bytes());
    }
}
