//! Segment-scoped Roaring bitmap filter cache backed by [`QuorixHybridCache`].
//!
//! Features:
//! - Automatic bounded Count-Min Sketch frequency admission (`min_hits_to_admit`, default `2`)
//!   so one-off scan filters never pollute S3-FIFO.
//! - Exact `roaring::RoaringBitmap` round-trip serialization.
//! - Immediate `invalidate_segment(segment_ulid)` unreferencing dropped/merged segments with zero
//!   stale reads.

use std::io::{Cursor, Read, Write};
use std::sync::{PoisonError, RwLock};

use foyer::{Code, Error as FoyerError};
use hashbrown::{HashMap, HashSet};
use quorix_common::{QuorixResult, SegmentUlid};
use roaring::RoaringBitmap;
use serde::{Deserialize, Serialize};
use xxhash_rust::xxh3::xxh3_64;

use super::admission::{AdmissionConfig, FrequencyAdmission};
use super::hybrid::{CacheStats, QuorixHybridCache, QuorixHybridCacheConfig, internal_err};

/// Serialized byte size of [`FilterCacheKey`] (`16 + 8 + 8`).
pub const FILTER_CACHE_KEY_ENCODED_LEN: usize = 32;

/// Serialized byte size of [`VersionedFilterKey`] (`32 + 8`).
const VERSIONED_FILTER_KEY_ENCODED_LEN: usize = FILTER_CACHE_KEY_ENCODED_LEN + 8;

/// Cache key identifying a canonical filter bitset evaluated against an immutable segment and
/// security scope.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct FilterCacheKey {
    /// Immutable segment identifier (`seg_<ulid>.qseg`).
    pub segment_ulid: SegmentUlid,
    /// Canonical hash of the normalized filter query AST.
    pub query_canonical_hash: u64,
    /// Security scope hash (DLS/principal/tenant isolation).
    pub security_scope_hash: u64,
}

impl FilterCacheKey {
    /// Constructs a new [`FilterCacheKey`].
    #[must_use]
    pub const fn new(
        segment_ulid: SegmentUlid,
        query_canonical_hash: u64,
        security_scope_hash: u64,
    ) -> Self {
        Self {
            segment_ulid,
            query_canonical_hash,
            security_scope_hash,
        }
    }

    /// Computes a deterministic 64-bit hash suitable for [`FrequencyAdmission`].
    #[must_use]
    pub fn admission_hash(&self) -> u64 {
        let bytes = self.to_bytes();
        xxh3_64(&bytes)
    }

    /// Encodes this key into a fixed 32-byte little-endian buffer.
    #[must_use]
    pub fn to_bytes(&self) -> [u8; FILTER_CACHE_KEY_ENCODED_LEN] {
        let mut out = [0u8; FILTER_CACHE_KEY_ENCODED_LEN];
        out[0..16].copy_from_slice(self.segment_ulid.as_bytes());
        out[16..24].copy_from_slice(&self.query_canonical_hash.to_le_bytes());
        out[24..32].copy_from_slice(&self.security_scope_hash.to_le_bytes());
        out
    }

    /// Decodes a [`FilterCacheKey`] from a fixed 32-byte little-endian buffer.
    #[must_use]
    pub fn from_bytes(bytes: &[u8; FILTER_CACHE_KEY_ENCODED_LEN]) -> Self {
        let mut ulid = [0u8; 16];
        let mut query = [0u8; 8];
        let mut scope = [0u8; 8];
        ulid.copy_from_slice(&bytes[0..16]);
        query.copy_from_slice(&bytes[16..24]);
        scope.copy_from_slice(&bytes[24..32]);
        Self {
            segment_ulid: SegmentUlid::from_bytes(ulid),
            query_canonical_hash: u64::from_le_bytes(query),
            security_scope_hash: u64::from_le_bytes(scope),
        }
    }
}

impl Code for FilterCacheKey {
    fn encode(&self, writer: &mut impl Write) -> foyer::Result<()> {
        writer
            .write_all(&self.to_bytes())
            .map_err(FoyerError::io_error)
    }

    fn decode(reader: &mut impl Read) -> foyer::Result<Self> {
        let mut buf = [0u8; FILTER_CACHE_KEY_ENCODED_LEN];
        reader.read_exact(&mut buf).map_err(FoyerError::io_error)?;
        Ok(Self::from_bytes(&buf))
    }

    fn estimated_size(&self) -> usize {
        FILTER_CACHE_KEY_ENCODED_LEN
    }
}

/// Internal `foyer` key embedding a per-segment epoch so dropped/merged segments cannot serve
/// stale disk-spilled entries even under concurrent invalidation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct VersionedFilterKey {
    key: FilterCacheKey,
    segment_epoch: u64,
}

impl Code for VersionedFilterKey {
    fn encode(&self, writer: &mut impl Write) -> foyer::Result<()> {
        writer
            .write_all(&self.key.to_bytes())
            .map_err(FoyerError::io_error)?;
        writer
            .write_all(&self.segment_epoch.to_le_bytes())
            .map_err(FoyerError::io_error)
    }

    fn decode(reader: &mut impl Read) -> foyer::Result<Self> {
        let mut key_buf = [0u8; FILTER_CACHE_KEY_ENCODED_LEN];
        let mut epoch_buf = [0u8; 8];
        reader
            .read_exact(&mut key_buf)
            .map_err(FoyerError::io_error)?;
        reader
            .read_exact(&mut epoch_buf)
            .map_err(FoyerError::io_error)?;
        Ok(Self {
            key: FilterCacheKey::from_bytes(&key_buf),
            segment_epoch: u64::from_le_bytes(epoch_buf),
        })
    }

    fn estimated_size(&self) -> usize {
        VERSIONED_FILTER_KEY_ENCODED_LEN
    }
}

/// Serializes a [`RoaringBitmap`] into an exact portable byte representation.
pub fn encode_roaring_bitmap(bitmap: &RoaringBitmap) -> QuorixResult<Vec<u8>> {
    let mut buf = Vec::with_capacity(bitmap.serialized_size());
    bitmap.serialize_into(&mut buf).map_err(|err| {
        internal_err(format!(
            "failed to serialize RoaringBitmap for filter cache: {err}"
        ))
    })?;
    Ok(buf)
}

/// Deserializes a [`RoaringBitmap`] from bytes produced by [`encode_roaring_bitmap`].
pub fn decode_roaring_bitmap(bytes: &[u8]) -> QuorixResult<RoaringBitmap> {
    let mut cursor = Cursor::new(bytes);
    RoaringBitmap::deserialize_from(&mut cursor).map_err(|err| {
        internal_err(format!(
            "failed to deserialize RoaringBitmap from filter cache: {err}"
        ))
    })
}

/// Configuration for [`SegmentFilterCache`].
#[derive(Debug, Clone)]
pub struct FilterCacheConfig {
    /// Underlying `foyer` hybrid cache configuration.
    pub hybrid: QuorixHybridCacheConfig,
    /// Bounded Count-Min Sketch frequency admission configuration.
    pub admission: AdmissionConfig,
}

impl FilterCacheConfig {
    /// Builds a RAM-only filter cache configuration with default frequency admission (`min_hits = 2`).
    #[must_use]
    pub fn ram_only(name: impl Into<String>, memory_bytes: usize) -> Self {
        Self {
            hybrid: QuorixHybridCacheConfig::ram_only(name, memory_bytes),
            admission: AdmissionConfig::default(),
        }
    }

    /// Overrides the frequency admission config.
    #[must_use]
    pub fn with_admission(mut self, admission: AdmissionConfig) -> Self {
        self.admission = admission;
        self
    }

    /// Overrides the underlying `foyer` hybrid cache config.
    #[must_use]
    pub fn with_hybrid(mut self, hybrid: QuorixHybridCacheConfig) -> Self {
        self.hybrid = hybrid;
        self
    }
}

#[derive(Debug, Default)]
struct SegmentRegistry {
    epochs: HashMap<SegmentUlid, u64>,
    keys_by_segment: HashMap<SegmentUlid, HashSet<VersionedFilterKey>>,
}

impl SegmentRegistry {
    fn current_epoch(&self, segment_ulid: SegmentUlid) -> u64 {
        self.epochs.get(&segment_ulid).copied().unwrap_or(0)
    }

    fn versioned_key(&self, key: FilterCacheKey) -> VersionedFilterKey {
        VersionedFilterKey {
            key,
            segment_epoch: self.current_epoch(key.segment_ulid),
        }
    }

    fn track(&mut self, vkey: VersionedFilterKey) {
        self.keys_by_segment
            .entry(vkey.key.segment_ulid)
            .or_default()
            .insert(vkey);
    }

    fn invalidate_segment(&mut self, segment_ulid: SegmentUlid) -> Vec<VersionedFilterKey> {
        let entry = self.epochs.entry(segment_ulid).or_insert(0);
        *entry = entry.wrapping_add(1);
        self.keys_by_segment
            .remove(&segment_ulid)
            .map(|keys| keys.into_iter().collect())
            .unwrap_or_default()
    }

    fn invalidate_all(&mut self) -> Vec<VersionedFilterKey> {
        for epoch in self.epochs.values_mut() {
            *epoch = epoch.wrapping_add(1);
        }
        let mut removed = Vec::new();
        for (_seg, keys) in self.keys_by_segment.drain() {
            removed.extend(keys);
        }
        removed
    }
}

/// Segment-scoped Roaring bitmap filter cache with automatic frequency admission and immediate
/// segment-drop invalidation.
pub struct SegmentFilterCache {
    cache: QuorixHybridCache<VersionedFilterKey, Vec<u8>>,
    admission: FrequencyAdmission,
    registry: RwLock<SegmentRegistry>,
}

impl SegmentFilterCache {
    /// Opens a new [`SegmentFilterCache`].
    pub async fn open(config: FilterCacheConfig) -> QuorixResult<Self> {
        let cache = QuorixHybridCache::open(config.hybrid).await?;
        let admission = FrequencyAdmission::new(config.admission);
        Ok(Self {
            cache,
            admission,
            registry: RwLock::new(SegmentRegistry::default()),
        })
    }

    /// Looks up a cached [`RoaringBitmap`] for `key`.
    pub async fn get(&self, key: &FilterCacheKey) -> QuorixResult<Option<RoaringBitmap>> {
        let vkey = self.versioned_key(*key);
        let Some(bytes) = self.cache.get(&vkey).await? else {
            return Ok(None);
        };
        let bitmap = decode_roaring_bitmap(&bytes)?;
        Ok(Some(bitmap))
    }

    /// Records an access for `key` through the frequency admission gate and inserts `bitmap` only
    /// if the key has reached `min_hits_to_admit`.
    ///
    /// Returns `true` if the bitmap was admitted to S3-FIFO, or `false` if rejected as a one-off
    /// scan.
    pub fn record_and_insert(
        &self,
        key: FilterCacheKey,
        bitmap: &RoaringBitmap,
    ) -> QuorixResult<bool> {
        if !self.admission.record_and_should_admit(key.admission_hash()) {
            return Ok(false);
        }
        self.insert_unconditional(key, bitmap)?;
        Ok(true)
    }

    /// Unconditionally inserts `bitmap` for `key`, bypassing frequency admission.
    pub fn insert_unconditional(
        &self,
        key: FilterCacheKey,
        bitmap: &RoaringBitmap,
    ) -> QuorixResult<()> {
        let bytes = encode_roaring_bitmap(bitmap)?;
        let mut reg = self
            .registry
            .write()
            .unwrap_or_else(PoisonError::into_inner);
        let vkey = reg.versioned_key(key);
        reg.track(vkey);
        self.cache.insert(vkey, bytes);
        Ok(())
    }

    /// Returns a cached bitmap on hit, or computes it via `compute` on miss and feeds the key
    /// through the frequency admission gate before caching.
    pub async fn get_or_compute<F>(
        &self,
        key: FilterCacheKey,
        compute: F,
    ) -> QuorixResult<RoaringBitmap>
    where
        F: FnOnce() -> QuorixResult<RoaringBitmap>,
    {
        if let Some(hit) = self.get(&key).await? {
            return Ok(hit);
        }

        let bitmap = compute()?;
        let _ = self.record_and_insert(key, &bitmap)?;
        Ok(bitmap)
    }

    /// Immediately unreferences and invalidates every cached filter belonging to `segment_ulid`.
    ///
    /// Bumps the segment epoch so even in-flight or disk-spilled entries can never produce stale
    /// reads, and explicitly removes all tracked keys from RAM and disk spill.
    pub fn invalidate_segment(&self, segment_ulid: SegmentUlid) -> usize {
        let keys = {
            let mut reg = self
                .registry
                .write()
                .unwrap_or_else(PoisonError::into_inner);
            reg.invalidate_segment(segment_ulid)
        };
        let count = keys.len();
        for vkey in keys {
            self.cache.remove(&vkey);
        }
        count
    }

    /// Clears all cached filter bitsets from RAM and disk spill and advances tracked segment
    /// epochs.
    pub async fn clear(&self) -> QuorixResult<()> {
        let keys = {
            let mut reg = self
                .registry
                .write()
                .unwrap_or_else(PoisonError::into_inner);
            reg.invalidate_all()
        };
        for vkey in keys {
            self.cache.remove(&vkey);
        }
        self.admission.reset();
        self.cache.clear().await
    }

    /// Checks whether `key` is currently resident in the RAM S3-FIFO tier.
    #[must_use]
    pub fn contains_in_memory(&self, key: &FilterCacheKey) -> bool {
        let vkey = self.versioned_key(*key);
        self.cache.contains_in_memory(&vkey)
    }

    /// Returns a point-in-time [`CacheStats`] snapshot.
    #[must_use]
    pub fn stats(&self) -> CacheStats {
        self.cache.stats()
    }

    /// Returns the number of keys rejected by the frequency admission gate so far.
    #[must_use]
    pub fn admission_rejections(&self) -> u64 {
        self.admission.rejections()
    }

    /// Returns the number of keys admitted by the frequency admission gate so far.
    #[must_use]
    pub fn admission_acceptances(&self) -> u64 {
        self.admission.admissions()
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

    /// Waits for background disk-spill flushes and reclaims to complete.
    pub async fn wait_storage(&self) {
        self.cache.wait_storage().await;
    }

    /// Gracefully closes the underlying `foyer` cache.
    pub async fn close(&self) -> QuorixResult<()> {
        self.cache.close().await
    }

    fn versioned_key(&self, key: FilterCacheKey) -> VersionedFilterKey {
        let reg = self.registry.read().unwrap_or_else(PoisonError::into_inner);
        reg.versioned_key(key)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filter_cache_key_round_trips_bytes() {
        let ulid = SegmentUlid::from_bytes([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]);
        let key = FilterCacheKey::new(ulid, 0xDEAD_BEEF_CAFE_BABE, 0x0123_4567_89AB_CDEF);
        let bytes = key.to_bytes();
        assert_eq!(bytes.len(), FILTER_CACHE_KEY_ENCODED_LEN);
        let decoded = FilterCacheKey::from_bytes(&bytes);
        assert_eq!(decoded, key);
    }

    #[test]
    fn roaring_bitmap_codec_round_trips_exact_contents() {
        let mut bitmap = RoaringBitmap::new();
        for doc_id in [0u32, 1, 7, 63, 64, 1024, 65_535, 65_536, 1_000_003] {
            bitmap.insert(doc_id);
        }
        let encoded = encode_roaring_bitmap(&bitmap).expect("encode roaring bitmap");
        let decoded = decode_roaring_bitmap(&encoded).expect("decode roaring bitmap");
        assert_eq!(decoded, bitmap);
    }

    #[test]
    fn segment_registry_invalidation_bumps_epoch_and_drains_keys() {
        let seg_a = SegmentUlid::from_bytes([0xAA; 16]);
        let seg_b = SegmentUlid::from_bytes([0xBB; 16]);
        let key_a = FilterCacheKey::new(seg_a, 10, 20);
        let key_b = FilterCacheKey::new(seg_b, 10, 20);

        let mut reg = SegmentRegistry::default();
        let va0 = reg.versioned_key(key_a);
        let vb0 = reg.versioned_key(key_b);
        reg.track(va0);
        reg.track(vb0);
        assert_eq!(va0.segment_epoch, 0);
        assert_eq!(vb0.segment_epoch, 0);

        let removed = reg.invalidate_segment(seg_a);
        assert_eq!(removed, vec![va0]);
        assert_eq!(reg.current_epoch(seg_a), 1);
        assert_eq!(reg.current_epoch(seg_b), 0);
        assert_ne!(reg.versioned_key(key_a), va0);
        assert_eq!(reg.versioned_key(key_b), vb0);
    }
}
