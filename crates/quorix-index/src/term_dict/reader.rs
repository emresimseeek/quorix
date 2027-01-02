//! Zero-copy Section 1 (`TERM_DICT_FST`) reader with allocation-free FST predecessor search,
//! `seek_exact`, `seek_ceil`, `prefix_iter`, `iter_all`, and full integrity verification
//!.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`).

use std::cell::RefCell;
use std::cmp::Ordering;
use std::collections::HashMap;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
#[cfg(test)]
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError, RwLock};

use fst::Map;
use quorix_common::{BreakerKind, CircuitBreakerRegistry, MemoryReservation};

use crate::postings::decode_varint_u32;
use crate::qseg::{FieldBm25Stats, QsegReader, SectionKind};
use crate::term_dict::format::{
    FieldTermStats, TERM_DICT_BLOCK_ALIGN, TERM_DICT_DIR_ENTRY_LEN,
    TERM_DICT_V2_CHUNK_DIR_ENTRY_LEN, TERM_DICT_V2_MAGIC, TermDictError, TermDictFieldDirEntry,
    TermDictHeader, TermMeta, decode_term_meta, skip_term_meta, validate_directory,
};
use crate::term_dict::writer::lcp_len;

/// Required `fst` crate format version containing a trailing CRC32C checksum.
const FST_FORMAT_VERSION: u64 = 3;
/// Minimum serialized `fst` byte size (8B version + 8B type + 8B len + 8B root + 4B checksum).
const FST_MIN_BYTES: usize = 36;
/// Byte offset delta between a non-empty root node's final byte address and total FST length.
const FST_NON_EMPTY_ROOT_DELTA: usize = 21;
/// Number of trailing metadata/checksum bytes after the last node byte in a v3 FST.
const FST_TRAILER_BYTES: usize = 20;
/// Default byte budget for a `QTD2` decoded chunk cache (8 MiB).
pub const DEFAULT_QTD2_CHUNK_CACHE_BYTES: usize = 8 * 1024 * 1024;
/// Upper bound for the per-engine `QTD2` decoded chunk cache (`32 MiB`).
const ENGINE_QTD2_CHUNK_CACHE_MAX_BYTES: usize = 4 * DEFAULT_QTD2_CHUNK_CACHE_BYTES;
/// Lower bound for the per-engine `QTD2` decoded chunk cache (`4 MiB`).
const ENGINE_QTD2_CHUNK_CACHE_MIN_BYTES: usize = DEFAULT_QTD2_CHUNK_CACHE_BYTES / 2;
/// Upper bound for the per-engine `QTD2` resolved `TermMeta` cache (`8 MiB`).
const ENGINE_QTD2_TERM_META_CACHE_BYTES: usize = 8 * 1024 * 1024;
/// Conservative byte weight charged per cached `TermMeta` entry (struct + hash slot + key).
const TERM_META_CACHE_ENTRY_OVERHEAD: usize = 160;
/// Number of shards in the default `QTD2` decoded chunk cache.
const QTD2_CACHE_SHARDS: usize = 16;
/// Minimum per-shard byte budget before falling back to a single shard.
const QTD2_CACHE_MIN_SHARD_BYTES: usize = 64 * 1024;

struct DecodedQtd2Chunk {
    bpc: usize,
    chunk_raw_start: u64,
    raw: Box<[u8]>,
}

thread_local! {
    static QTD2_ZSTD_DECOMPRESSOR: RefCell<Option<zstd::bulk::Decompressor<'static>>> =
        const { RefCell::new(None) };
}

fn decompress_qtd2_zstd(comp: &[u8], raw_len: usize) -> Result<Vec<u8>, TermDictError> {
    // Keep the thread-local bulk decompressor for normal chunks up to 64 MiB; stream above that
    // so a forged or corrupted chunk header cannot pre-allocate multi-GB buffers.
    if raw_len > crate::sidecar::ZSTD_BULK_LIMIT_BYTES {
        return crate::sidecar::decompress_zstd_exact(comp, raw_len).map_err(|_| {
            TermDictError::CorruptBlock {
                reason: "QTD2 Zstd chunk decompression failed",
            }
        });
    }
    QTD2_ZSTD_DECOMPRESSOR.with(|cell| {
        let mut slot = cell.borrow_mut();
        if slot.is_none() {
            let decompressor =
                zstd::bulk::Decompressor::new().map_err(|_| TermDictError::CorruptBlock {
                    reason: "failed to initialize QTD2 Zstd decompressor",
                })?;
            *slot = Some(decompressor);
        }
        let raw = slot
            .as_mut()
            .expect("decompressor initialized")
            .decompress(comp, raw_len)
            .map_err(|_| TermDictError::CorruptBlock {
                reason: "QTD2 Zstd chunk decompression failed",
            })?;
        if raw.len() != raw_len {
            return Err(TermDictError::CorruptBlock {
                reason: "QTD2 Zstd chunk decompressed length mismatch",
            });
        }
        Ok(raw)
    })
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
struct ChunkCacheKey {
    segment_cache_id: u64,
    section_ptr: usize,
    section_len: usize,
    blocks_offset: u64,
    field_id: u32,
    field_xxh3_64: u64,
    chunk_idx: usize,
}

impl ChunkCacheKey {
    fn shard_index(&self, shard_count: usize) -> usize {
        if shard_count <= 1 {
            return 0;
        }
        let mut hasher = DefaultHasher::new();
        self.hash(&mut hasher);
        (hasher.finish() as usize) % shard_count
    }
}

struct ClockEntry {
    key: ChunkCacheKey,
    value: Arc<DecodedQtd2Chunk>,
    weight: usize,
    referenced: AtomicBool,
    _reservation: Option<MemoryReservation>,
}

struct ClockShard {
    entries: Vec<ClockEntry>,
    index: HashMap<ChunkCacheKey, usize>,
    hand: usize,
    used_bytes: usize,
    max_bytes: usize,
}

impl ClockShard {
    fn new(max_bytes: usize) -> Self {
        Self {
            entries: Vec::new(),
            index: HashMap::new(),
            hand: 0,
            used_bytes: 0,
            max_bytes,
        }
    }

    fn get(&self, key: &ChunkCacheKey) -> Option<Arc<DecodedQtd2Chunk>> {
        let &idx = self.index.get(key)?;
        let entry = &self.entries[idx];
        entry.referenced.store(true, AtomicOrdering::Relaxed);
        Some(Arc::clone(&entry.value))
    }

    fn evict_one_clock(&mut self) -> usize {
        if self.entries.is_empty() {
            return 0;
        }
        loop {
            if self.hand >= self.entries.len() {
                self.hand = 0;
            }
            if self.entries[self.hand]
                .referenced
                .swap(false, AtomicOrdering::Relaxed)
            {
                self.hand += 1;
                if self.hand >= self.entries.len() {
                    self.hand = 0;
                }
            } else {
                let evicted = self.entries.swap_remove(self.hand);
                self.index.remove(&evicted.key);
                self.used_bytes = self.used_bytes.saturating_sub(evicted.weight);
                if self.hand < self.entries.len() {
                    let moved_key = self.entries[self.hand].key;
                    self.index.insert(moved_key, self.hand);
                } else {
                    self.hand = 0;
                }
                return evicted.weight;
            }
        }
    }

    fn evict_bytes(&mut self, target: u64) -> u64 {
        let mut freed = 0u64;
        while freed < target && !self.entries.is_empty() {
            freed = freed.saturating_add(self.evict_one_clock() as u64);
        }
        freed
    }

    fn evict_segment(&mut self, segment_cache_id: u64) {
        if segment_cache_id == 0 {
            return;
        }
        let mut i = 0;
        while i < self.entries.len() {
            if self.entries[i].key.segment_cache_id == segment_cache_id {
                let evicted = self.entries.swap_remove(i);
                self.index.remove(&evicted.key);
                self.used_bytes = self.used_bytes.saturating_sub(evicted.weight);
                if i < self.entries.len() {
                    let moved_key = self.entries[i].key;
                    self.index.insert(moved_key, i);
                }
            } else {
                i += 1;
            }
        }
        if self.entries.is_empty() || self.hand >= self.entries.len() {
            self.hand = 0;
        }
    }

    fn clear(&mut self) {
        self.entries.clear();
        self.index.clear();
        self.hand = 0;
        self.used_bytes = 0;
    }

    fn insert(
        &mut self,
        key: ChunkCacheKey,
        value: Arc<DecodedQtd2Chunk>,
        breakers: Option<&CircuitBreakerRegistry>,
    ) -> Arc<DecodedQtd2Chunk> {
        let weight = value.raw.len();
        if self.max_bytes == 0 || weight > self.max_bytes {
            return value;
        }
        if let Some(&idx) = self.index.get(&key) {
            let entry = &self.entries[idx];
            entry.referenced.store(true, AtomicOrdering::Relaxed);
            return Arc::clone(&entry.value);
        }

        while self.used_bytes.saturating_add(weight) > self.max_bytes && !self.entries.is_empty() {
            let _ = self.evict_one_clock();
        }

        // Reserve without invoking reclaimers so cache inserts never recurse under the shard lock.
        let reservation = match breakers {
            Some(reg) => {
                let mut res = None;
                let max_evictions = self.entries.len() + 1;
                for _ in 0..max_evictions {
                    match reg.try_reserve_no_reclaim(BreakerKind::Fielddata, weight as u64) {
                        Ok(r) => {
                            res = Some(r);
                            break;
                        }
                        Err(_) if !self.entries.is_empty() => {
                            let _ = self.evict_one_clock();
                        }
                        Err(_) => return value,
                    }
                }
                match res {
                    Some(r) => Some(r),
                    None => return value,
                }
            }
            None => None,
        };

        let idx = self.entries.len();
        self.entries.push(ClockEntry {
            key,
            value: Arc::clone(&value),
            weight,
            referenced: AtomicBool::new(true),
            _reservation: reservation,
        });
        self.index.insert(key, idx);
        self.used_bytes = self.used_bytes.saturating_add(weight);
        value
    }
}

struct Qtd2ChunkCache {
    shards: Vec<RwLock<ClockShard>>,
    breakers: OnceLock<CircuitBreakerRegistry>,
    #[cfg(test)]
    max_bytes: usize,
    #[cfg(test)]
    hits: AtomicUsize,
    #[cfg(test)]
    misses: AtomicUsize,
}

impl Qtd2ChunkCache {
    fn new(max_bytes: usize) -> Self {
        let shard_count = if max_bytes >= QTD2_CACHE_SHARDS * QTD2_CACHE_MIN_SHARD_BYTES {
            QTD2_CACHE_SHARDS
        } else {
            1
        };
        let base_shard_bytes = max_bytes / shard_count;
        let remainder = max_bytes % shard_count;
        let shards = (0..shard_count)
            .map(|i| {
                let cap = base_shard_bytes + usize::from(i < remainder);
                RwLock::new(ClockShard::new(cap))
            })
            .collect();
        Self {
            shards,
            breakers: OnceLock::new(),
            #[cfg(test)]
            max_bytes,
            #[cfg(test)]
            hits: AtomicUsize::new(0),
            #[cfg(test)]
            misses: AtomicUsize::new(0),
        }
    }

    fn bind_breakers(self: &Arc<Self>, breakers: &CircuitBreakerRegistry) {
        if self.breakers.set(breakers.clone()).is_ok() {
            let weak = Arc::downgrade(self);
            breakers.register_reclaimer(
                BreakerKind::Fielddata,
                Arc::new(move |needed| weak.upgrade().map_or(0, |c| c.evict_bytes(needed))),
            );
        }
    }

    fn evict_bytes(&self, target: u64) -> u64 {
        let mut freed = 0u64;
        for shard in &self.shards {
            if freed >= target {
                break;
            }
            let remaining = target.saturating_sub(freed);
            freed = freed.saturating_add(
                shard
                    .write()
                    .unwrap_or_else(|e| e.into_inner())
                    .evict_bytes(remaining),
            );
        }
        freed
    }

    fn evict_segment(&self, segment_cache_id: u64) {
        if segment_cache_id == 0 {
            return;
        }
        for shard in &self.shards {
            shard
                .write()
                .unwrap_or_else(|e| e.into_inner())
                .evict_segment(segment_cache_id);
        }
    }

    fn clear(&self) {
        for shard in &self.shards {
            shard.write().unwrap_or_else(|e| e.into_inner()).clear();
        }
    }

    fn get(&self, key: &ChunkCacheKey) -> Option<Arc<DecodedQtd2Chunk>> {
        let shard_idx = key.shard_index(self.shards.len());
        let hit = self.shards[shard_idx]
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(key);
        #[cfg(test)]
        if hit.is_some() {
            self.hits.fetch_add(1, AtomicOrdering::Relaxed);
        } else {
            self.misses.fetch_add(1, AtomicOrdering::Relaxed);
        }
        hit
    }

    fn insert(&self, key: ChunkCacheKey, value: Arc<DecodedQtd2Chunk>) -> Arc<DecodedQtd2Chunk> {
        let shard_idx = key.shard_index(self.shards.len());
        self.shards[shard_idx]
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .insert(key, value, self.breakers.get())
    }

    #[cfg(test)]
    fn used_bytes(&self) -> usize {
        self.shards
            .iter()
            .map(|s| s.read().unwrap_or_else(|e| e.into_inner()).used_bytes)
            .sum()
    }

    #[cfg(test)]
    fn max_bytes(&self) -> usize {
        self.max_bytes
    }

    #[cfg(test)]
    fn hits(&self) -> usize {
        self.hits.load(AtomicOrdering::Relaxed)
    }

    #[cfg(test)]
    fn misses(&self) -> usize {
        self.misses.load(AtomicOrdering::Relaxed)
    }

    #[cfg(test)]
    fn entry_count(&self) -> usize {
        self.shards
            .iter()
            .map(|s| s.read().unwrap_or_else(|e| e.into_inner()).entries.len())
            .sum()
    }
}

/// Index and contents of the chunk that a reader without a cache read last.
type LastChunk = Option<(usize, Arc<DecodedQtd2Chunk>)>;

/// Per-engine container for bounded `QTD2` decoded chunk and term-metadata caches.
///
/// Keeping one instance per engine isolates circuit-breaker accounting when multiple engines live
/// in the same process, and entries are evicted by `segment_cache_id` when the owning segment
/// reader drops.
pub struct TermDictCaches {
    chunks: Arc<Qtd2ChunkCache>,
    term_meta: Arc<Qtd2TermMetaCache>,
}

impl std::fmt::Debug for TermDictCaches {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TermDictCaches").finish()
    }
}

impl TermDictCaches {
    /// Creates caches sized from the detected memory limit.
    #[must_use]
    pub fn with_default_budget() -> Self {
        let budget = (quorix_common::detect_memory_limit_bytes() / 64).clamp(
            ENGINE_QTD2_CHUNK_CACHE_MIN_BYTES as u64,
            ENGINE_QTD2_CHUNK_CACHE_MAX_BYTES as u64,
        ) as usize;
        Self::new(budget, ENGINE_QTD2_TERM_META_CACHE_BYTES)
    }

    /// Creates caches with explicit byte caps.
    #[must_use]
    pub fn new(chunk_budget: usize, term_meta_budget: usize) -> Self {
        Self {
            chunks: Arc::new(Qtd2ChunkCache::new(chunk_budget)),
            term_meta: Arc::new(Qtd2TermMetaCache::new(term_meta_budget)),
        }
    }

    /// Accounts decoded `QTD2` chunks against `breakers` (`fielddata`) with a weak reclaimer.
    pub fn bind_breakers(&self, breakers: &CircuitBreakerRegistry) {
        self.chunks.bind_breakers(breakers);
    }

    /// Removes all entries owned by `segment_cache_id`, releasing memory and breaker bytes.
    pub fn evict_segment(&self, segment_cache_id: u64) {
        if segment_cache_id == 0 {
            return;
        }
        self.chunks.evict_segment(segment_cache_id);
        self.term_meta.evict_segment(segment_cache_id);
    }

    /// Clears all entries and releases memory and breaker bytes.
    pub fn clear(&self) {
        self.chunks.clear();
        self.term_meta.clear();
    }
}

#[derive(Clone, Debug, Eq, PartialEq, Hash)]
struct TermMetaCacheKey {
    segment_cache_id: u64,
    section_ptr: usize,
    section_len: usize,
    blocks_offset: u64,
    field_id: u32,
    field_xxh3_64: u64,
    term: Box<[u8]>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
struct TermMetaCacheKeyRef<'a> {
    segment_cache_id: u64,
    section_ptr: usize,
    section_len: usize,
    blocks_offset: u64,
    field_id: u32,
    field_xxh3_64: u64,
    term: &'a [u8],
}

impl hashbrown::Equivalent<TermMetaCacheKey> for TermMetaCacheKeyRef<'_> {
    #[inline]
    fn equivalent(&self, key: &TermMetaCacheKey) -> bool {
        self.segment_cache_id == key.segment_cache_id
            && self.section_ptr == key.section_ptr
            && self.section_len == key.section_len
            && self.blocks_offset == key.blocks_offset
            && self.field_id == key.field_id
            && self.field_xxh3_64 == key.field_xxh3_64
            && self.term == key.term.as_ref()
    }
}

struct TermMetaClockEntry {
    key: TermMetaCacheKey,
    value: Option<TermMeta>,
    weight: usize,
    referenced: AtomicBool,
}

struct TermMetaClockShard {
    entries: Vec<TermMetaClockEntry>,
    index: hashbrown::HashMap<TermMetaCacheKey, usize>,
    hand: usize,
    used_bytes: usize,
    max_bytes: usize,
}

impl TermMetaClockShard {
    fn new(max_bytes: usize) -> Self {
        Self {
            entries: Vec::new(),
            index: hashbrown::HashMap::new(),
            hand: 0,
            used_bytes: 0,
            max_bytes,
        }
    }

    fn get(&self, key: &TermMetaCacheKeyRef<'_>) -> Option<Option<TermMeta>> {
        let &idx = self.index.get(key)?;
        let entry = &self.entries[idx];
        entry.referenced.store(true, AtomicOrdering::Relaxed);
        Some(entry.value)
    }

    fn insert(&mut self, key: TermMetaCacheKey, value: Option<TermMeta>) {
        let weight = TERM_META_CACHE_ENTRY_OVERHEAD.saturating_add(key.term.len());
        if self.max_bytes == 0 || weight > self.max_bytes {
            return;
        }
        if let Some(&idx) = self.index.get(&key) {
            self.entries[idx]
                .referenced
                .store(true, AtomicOrdering::Relaxed);
            return;
        }
        while self.used_bytes.saturating_add(weight) > self.max_bytes && !self.entries.is_empty() {
            if self.hand >= self.entries.len() {
                self.hand = 0;
            }
            if self.entries[self.hand]
                .referenced
                .swap(false, AtomicOrdering::Relaxed)
            {
                self.hand += 1;
                if self.hand >= self.entries.len() {
                    self.hand = 0;
                }
            } else {
                let evicted = self.entries.swap_remove(self.hand);
                self.index.remove(&evicted.key);
                self.used_bytes = self.used_bytes.saturating_sub(evicted.weight);
                if self.hand < self.entries.len() {
                    let moved_key = self.entries[self.hand].key.clone();
                    self.index.insert(moved_key, self.hand);
                } else {
                    self.hand = 0;
                }
            }
        }
        let idx = self.entries.len();
        self.index.insert(key.clone(), idx);
        self.entries.push(TermMetaClockEntry {
            key,
            value,
            weight,
            referenced: AtomicBool::new(true),
        });
        self.used_bytes = self.used_bytes.saturating_add(weight);
    }

    fn evict_segment(&mut self, segment_cache_id: u64) {
        if segment_cache_id == 0 {
            return;
        }
        let mut i = 0;
        while i < self.entries.len() {
            if self.entries[i].key.segment_cache_id == segment_cache_id {
                let evicted = self.entries.swap_remove(i);
                self.index.remove(&evicted.key);
                self.used_bytes = self.used_bytes.saturating_sub(evicted.weight);
                if i < self.entries.len() {
                    let moved_key = self.entries[i].key.clone();
                    self.index.insert(moved_key, i);
                }
            } else {
                i += 1;
            }
        }
        if self.entries.is_empty() || self.hand >= self.entries.len() {
            self.hand = 0;
        }
    }

    fn clear(&mut self) {
        self.entries.clear();
        self.index.clear();
        self.hand = 0;
        self.used_bytes = 0;
    }
}

struct Qtd2TermMetaCache {
    shards: Vec<RwLock<TermMetaClockShard>>,
}

impl Qtd2TermMetaCache {
    fn new(max_bytes: usize) -> Self {
        let base = max_bytes / QTD2_CACHE_SHARDS;
        let rem = max_bytes % QTD2_CACHE_SHARDS;
        let shards = (0..QTD2_CACHE_SHARDS)
            .map(|i| RwLock::new(TermMetaClockShard::new(base + usize::from(i < rem))))
            .collect();
        Self { shards }
    }

    #[inline]
    fn shard_index(&self, key: &TermMetaCacheKeyRef<'_>) -> usize {
        let mut h = key.field_xxh3_64
            ^ key.segment_cache_id.rotate_left(23)
            ^ (key.section_ptr as u64).rotate_left(17);
        h ^= (key.field_id as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        for &b in key.term {
            h = h.rotate_left(5) ^ u64::from(b);
            h = h.wrapping_mul(0x517C_C1B7_2722_0A95);
        }
        (h as usize) % self.shards.len()
    }

    fn get(&self, key: &TermMetaCacheKeyRef<'_>) -> Option<Option<TermMeta>> {
        let shard = self.shard_index(key);
        self.shards[shard]
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(key)
    }

    fn insert(&self, key_ref: &TermMetaCacheKeyRef<'_>, value: Option<TermMeta>) {
        let shard = self.shard_index(key_ref);
        let key = TermMetaCacheKey {
            segment_cache_id: key_ref.segment_cache_id,
            section_ptr: key_ref.section_ptr,
            section_len: key_ref.section_len,
            blocks_offset: key_ref.blocks_offset,
            field_id: key_ref.field_id,
            field_xxh3_64: key_ref.field_xxh3_64,
            term: key_ref.term.into(),
        };
        self.shards[shard]
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .insert(key, value);
    }

    fn evict_segment(&self, segment_cache_id: u64) {
        if segment_cache_id == 0 {
            return;
        }
        for shard in &self.shards {
            shard
                .write()
                .unwrap_or_else(|e| e.into_inner())
                .evict_segment(segment_cache_id);
        }
    }

    fn clear(&self) {
        for shard in &self.shards {
            shard.write().unwrap_or_else(|e| e.into_inner()).clear();
        }
    }
}

/// Zero-copy reader for the `QTD1` Section 1 (`TERM_DICT_FST`) container.
#[derive(Debug, Clone)]
pub struct TermDictSectionReader<'a> {
    bytes: &'a [u8],
    header: TermDictHeader,
    directory: Vec<TermDictFieldDirEntry>,
}

impl<'a> TermDictSectionReader<'a> {
    /// Opens and validates the `QTD1` header and field directory in O(field_count) time without
    /// hashing field payloads or parsing FSTs.
    pub fn open(bytes: &'a [u8]) -> Result<Self, TermDictError> {
        let header = TermDictHeader::decode_slice(bytes)?;
        let dir_start = header.dir_offset as usize;
        let field_count = header.field_count as usize;
        let dir_bytes = field_count.checked_mul(TERM_DICT_DIR_ENTRY_LEN).ok_or(
            TermDictError::InvalidDirectory {
                reason: "directory byte size overflowed usize",
            },
        )?;
        let dir_end = dir_start
            .checked_add(dir_bytes)
            .ok_or(TermDictError::InvalidDirectory {
                reason: "directory end offset overflowed usize",
            })?;
        if dir_end > bytes.len() {
            return Err(TermDictError::SectionTooShort {
                actual_len: bytes.len(),
                min_len: dir_end,
            });
        }

        let mut directory = Vec::with_capacity(field_count);
        for idx in 0..field_count {
            let start = dir_start + idx * TERM_DICT_DIR_ENTRY_LEN;
            let raw: &[u8; TERM_DICT_DIR_ENTRY_LEN] = bytes[start..start + TERM_DICT_DIR_ENTRY_LEN]
                .try_into()
                .expect("validated directory slice");
            directory.push(TermDictFieldDirEntry::decode(raw));
        }

        validate_directory(&header, &directory, bytes.len())?;
        Ok(Self {
            bytes,
            header,
            directory,
        })
    }

    /// Borrows Section 1 (`TERM_DICT_FST`) directly from an open [`QsegReader`] without copying.
    pub fn open_from_qseg(qseg: &'a QsegReader) -> Result<Self, TermDictError> {
        let bytes = qseg
            .section_bytes(SectionKind::TermDictFst)
            .ok_or(TermDictError::MissingTermDictSection)?;
        Self::open(bytes)
    }

    /// Returns the validated 32-byte [`TermDictHeader`].
    #[must_use]
    pub const fn header(&self) -> &TermDictHeader {
        &self.header
    }

    /// Returns the number of fields indexed in this section.
    #[must_use]
    pub fn field_count(&self) -> usize {
        self.directory.len()
    }

    /// Returns the sorted field directory slice.
    #[must_use]
    pub fn directory(&self) -> &[TermDictFieldDirEntry] {
        &self.directory
    }

    /// Looks up the directory entry for `field_id` via binary search.
    #[must_use]
    pub fn field_entry(&self, field_id: u32) -> Option<&TermDictFieldDirEntry> {
        let idx = self
            .directory
            .binary_search_by_key(&field_id, |e| e.field_id)
            .ok()?;
        Some(&self.directory[idx])
    }

    /// Opens a zero-copy [`FieldTermDictReader`] for `field_id`, returning `Ok(None)` if absent.
    pub fn field(&self, field_id: u32) -> Result<Option<FieldTermDictReader<'a>>, TermDictError> {
        let Some(&entry) = self.field_entry(field_id) else {
            return Ok(None);
        };
        let reader = FieldTermDictReader::from_entry(self.bytes, entry)?;
        Ok(Some(reader))
    }

    /// Returns segment-level BM25 statistics for every field in ascending `field_id` order.
    #[must_use]
    pub fn field_bm25_stats(&self) -> Vec<FieldBm25Stats> {
        self.directory
            .iter()
            .map(|e| e.stats().to_field_bm25_stats())
            .collect()
    }

    /// Verifies checksums, FST CRCs, block alignments, floor invariants, and term ordering for
    /// every field in this section.
    pub fn verify_integrity(&self) -> Result<(), TermDictError> {
        for &entry in &self.directory {
            entry.verify_checksum(self.bytes)?;
            let field_reader = FieldTermDictReader::from_entry(self.bytes, entry)?;
            field_reader.verify_integrity()?;
        }
        Ok(())
    }
}

/// Zero-copy term dictionary reader for a single field inside Section 1 (`TERM_DICT_FST`).
#[derive(Clone)]
pub struct FieldTermDictReader<'a> {
    section_bytes: &'a [u8],
    entry: TermDictFieldDirEntry,
    fst: Option<Map<&'a [u8]>>,
    is_v2: bool,
    segment_cache_id: u64,
    /// Cache of the engine; `None` for a reader without an owner, such as the inputs of a merge.
    chunk_cache: Option<Arc<Qtd2ChunkCache>>,
    /// Chunk read last by a reader without a cache. A walk over all terms reads the blocks of a
    /// chunk one after the other, so one chunk is enough, and it is freed with the reader.
    last_chunk: Arc<Mutex<LastChunk>>,
    term_meta_cache: Option<Arc<Qtd2TermMetaCache>>,
}

impl<'a> FieldTermDictReader<'a> {
    pub(crate) fn from_entry(
        section_bytes: &'a [u8],
        entry: TermDictFieldDirEntry,
    ) -> Result<Self, TermDictError> {
        Self::from_entry_with_caches(section_bytes, entry, 0, None)
    }

    pub(crate) fn from_entry_with_caches(
        section_bytes: &'a [u8],
        entry: TermDictFieldDirEntry,
        segment_cache_id: u64,
        caches: Option<&Arc<TermDictCaches>>,
    ) -> Result<Self, TermDictError> {
        let is_v2 = section_bytes
            .get(..4)
            .is_some_and(|m| m == TERM_DICT_V2_MAGIC);
        let chunk_cache = caches.map(|c| Arc::clone(&c.chunks));
        let term_meta_cache = caches.map(|c| Arc::clone(&c.term_meta));
        let last_chunk = Arc::default();
        if entry.block_count == 0 {
            return Ok(Self {
                section_bytes,
                entry,
                fst: None,
                is_v2,
                segment_cache_id,
                chunk_cache,
                last_chunk,
                term_meta_cache,
            });
        }

        let fst_start = entry.fst_offset as usize;
        let fst_end = (entry.fst_offset + entry.fst_len) as usize;
        let fst_slice = &section_bytes[fst_start..fst_end];
        let fst = open_fst_slice(fst_slice)?;
        Ok(Self {
            section_bytes,
            entry,
            fst: Some(fst),
            is_v2,
            segment_cache_id,
            chunk_cache,
            last_chunk,
            term_meta_cache,
        })
    }

    #[cfg(test)]
    fn with_chunk_cache(mut self, chunk_cache: Arc<Qtd2ChunkCache>) -> Self {
        self.chunk_cache = Some(chunk_cache);
        self.term_meta_cache = None;
        self
    }

    #[cfg(test)]
    fn chunk_cache_hits(&self) -> usize {
        self.chunk_cache.as_ref().map_or(0, |c| c.hits())
    }

    #[cfg(test)]
    fn chunk_cache_misses(&self) -> usize {
        self.chunk_cache.as_ref().map_or(0, |c| c.misses())
    }

    /// Returns the raw directory entry for this field.
    #[must_use]
    pub const fn entry(&self) -> &TermDictFieldDirEntry {
        &self.entry
    }

    /// Returns corpus statistics for this field.
    #[must_use]
    pub const fn stats(&self) -> FieldTermStats {
        self.entry.stats()
    }

    /// Returns the number of 64B-aligned suffix blocks in this field.
    #[must_use]
    pub const fn block_count(&self) -> usize {
        self.entry.block_count as usize
    }

    /// Returns the byte length of the resident prefix FST (`0` for empty fields).
    #[must_use]
    pub const fn fst_bytes_len(&self) -> usize {
        self.entry.fst_len as usize
    }

    /// Returns the Section 1-relative byte offset of suffix block `block_idx`, if in range.
    #[must_use]
    pub fn block_section_offset(&self, block_idx: usize) -> Option<u64> {
        if block_idx >= self.block_count() {
            return None;
        }
        let rel = self.read_block_offset(block_idx).ok()?;
        self.entry.blocks_offset.checked_add(rel)
    }

    /// Performs an exact zero-allocation lookup for `term` (in `QTD1`; cached chunk & term-meta
    /// lookup in `QTD2`).
    pub fn seek_exact(&self, term: &[u8]) -> Result<Option<TermMeta>, TermDictError> {
        // Bound cached key length so pathological giant terms cannot evict hot entries.
        let (section_ptr, section_len) = if self.segment_cache_id != 0 {
            (0, 0)
        } else {
            (
                self.section_bytes.as_ptr() as usize,
                self.section_bytes.len(),
            )
        };
        let cache_key = (self.is_v2 && term.len() <= 256)
            .then_some(self.term_meta_cache.as_ref())
            .flatten()
            .map(|cache| {
                (
                    cache,
                    TermMetaCacheKeyRef {
                        segment_cache_id: self.segment_cache_id,
                        section_ptr,
                        section_len,
                        blocks_offset: self.entry.blocks_offset,
                        field_id: self.entry.field_id,
                        field_xxh3_64: self.entry.field_xxh3_64,
                        term,
                    },
                )
            });
        if let Some((cache, ref key)) = cache_key
            && let Some(hit) = cache.get(key)
        {
            return Ok(hit);
        }
        let result = self.seek_exact_uncached(term)?;
        if let Some((cache, ref key)) = cache_key {
            cache.insert(key, result);
        }
        Ok(result)
    }

    fn seek_exact_uncached(&self, term: &[u8]) -> Result<Option<TermMeta>, TermDictError> {
        let Some(block_idx) = self.fst_predecessor_block(term)? else {
            return Ok(None);
        };
        self.with_block(block_idx, |block| {
            let header = parse_block_header(block)?;
            if !term.starts_with(header.common_prefix) {
                return Ok(None);
            }

            let target_rem = &term[header.common_prefix.len()..];
            let mut pos = header.entries_start;
            let mut matched_len = 0usize;
            let mut prev_rem_len = 0usize;

            for idx in 0..header.term_count {
                let (shared, u1) = decode_varint_u32(&block[pos..])?;
                pos += u1;
                let (suffix_len, u2) = decode_varint_u32(&block[pos..])?;
                pos += u2;

                let shared = shared as usize;
                let suffix_len = suffix_len as usize;
                if (idx == 0 && shared != 0) || shared > prev_rem_len {
                    return Err(TermDictError::CorruptBlock {
                        reason: "invalid shared prefix length in suffix block",
                    });
                }
                if idx > 0 && suffix_len == 0 {
                    return Err(TermDictError::CorruptBlock {
                        reason: "non-monotonic empty suffix in suffix block",
                    });
                }

                let suffix_end =
                    pos.checked_add(suffix_len)
                        .ok_or(TermDictError::TruncatedBlock {
                            reason: "suffix length overflowed usize",
                        })?;
                let Some(suffix) = block.get(pos..suffix_end) else {
                    return Err(TermDictError::TruncatedBlock {
                        reason: "suffix bytes extend past block boundary",
                    });
                };
                pos = suffix_end;

                match shared.cmp(&matched_len) {
                    Ordering::Less => return Ok(None),
                    Ordering::Greater => {
                        pos += skip_term_meta(&block[pos..])?;
                    }
                    Ordering::Equal => {
                        let target_rest = &target_rem[matched_len..];
                        match suffix.cmp(target_rest) {
                            Ordering::Equal => {
                                let (meta, _) = decode_term_meta(&block[pos..])?;
                                return Ok(Some(meta));
                            }
                            Ordering::Greater => return Ok(None),
                            Ordering::Less => {
                                matched_len += lcp_len(suffix, target_rest);
                                pos += skip_term_meta(&block[pos..])?;
                            }
                        }
                    }
                }

                prev_rem_len =
                    shared
                        .checked_add(suffix_len)
                        .ok_or(TermDictError::CorruptBlock {
                            reason: "reconstructed term length overflowed usize",
                        })?;
            }

            Ok(None)
        })
    }

    /// Returns the smallest `(term, meta)` pair lexicographically `>= term`, or `None` if all
    /// terms in this field are strictly smaller than `term`.
    pub fn seek_ceil(&self, term: &[u8]) -> Result<Option<(Vec<u8>, TermMeta)>, TermDictError> {
        let Some(block_idx) = self.fst_predecessor_block(term)? else {
            return Ok(None);
        };
        self.with_block(block_idx, |block| {
            let header = parse_block_header(block)?;

            if term <= header.common_prefix {
                return self.first_term_of_block(block_idx);
            }
            if !term.starts_with(header.common_prefix) {
                return self.first_term_of_block(block_idx + 1);
            }

            let mut cur_term = Vec::with_capacity(header.common_prefix.len() + 32);
            cur_term.extend_from_slice(header.common_prefix);
            let common_len = header.common_prefix.len();
            let mut pos = header.entries_start;

            for idx in 0..header.term_count {
                let (shared, u1) = decode_varint_u32(&block[pos..])?;
                pos += u1;
                let (suffix_len, u2) = decode_varint_u32(&block[pos..])?;
                pos += u2;

                let shared = shared as usize;
                let suffix_len = suffix_len as usize;
                let prev_rem_len = cur_term.len() - common_len;
                if (idx == 0 && shared != 0) || shared > prev_rem_len {
                    return Err(TermDictError::CorruptBlock {
                        reason: "invalid shared prefix length in suffix block",
                    });
                }
                if idx > 0 && suffix_len == 0 {
                    return Err(TermDictError::CorruptBlock {
                        reason: "non-monotonic empty suffix in suffix block",
                    });
                }

                let suffix_end =
                    pos.checked_add(suffix_len)
                        .ok_or(TermDictError::TruncatedBlock {
                            reason: "suffix length overflowed usize",
                        })?;
                let Some(suffix) = block.get(pos..suffix_end) else {
                    return Err(TermDictError::TruncatedBlock {
                        reason: "suffix bytes extend past block boundary",
                    });
                };
                pos = suffix_end;

                cur_term.truncate(common_len + shared);
                cur_term.extend_from_slice(suffix);

                if cur_term.as_slice() >= term {
                    let (meta, _) = decode_term_meta(&block[pos..])?;
                    return Ok(Some((cur_term, meta)));
                }
                pos += skip_term_meta(&block[pos..])?;
            }

            self.first_term_of_block(block_idx + 1)
        })
    }

    /// Returns a lazy streaming iterator over every `(term, meta)` pair in ascending byte order.
    #[must_use]
    pub fn iter_all(&self) -> TermDictIter<'a> {
        TermDictIter::new(self.clone(), None)
    }

    /// Returns a lazy streaming iterator over all `(term, meta)` pairs starting with `prefix`.
    #[must_use]
    pub fn prefix_iter(&self, prefix: &[u8]) -> TermDictIter<'a> {
        if prefix.is_empty() {
            self.iter_all()
        } else {
            TermDictIter::new(self.clone(), Some(prefix.to_vec()))
        }
    }

    /// Returns a forward iterator positioned at the first term `>= start` without stopping at a
    /// prefix boundary.
    pub fn seek_iter(&self, start: &[u8]) -> TermDictIter<'a> {
        if start.is_empty() {
            self.iter_all()
        } else {
            TermDictIter::new_seek(self.clone(), start.to_vec())
        }
    }

    /// Fully verifies this field's `XXH3-64`, FST CRC32C, `block_offsets` monotonicity and 64B
    /// alignment, suffix-block padding, global term ordering, FST floor-key mapping for every
    /// block boundary, and corpus statistics agreement.
    pub fn verify_integrity(&self) -> Result<(), TermDictError> {
        self.entry.verify_checksum(self.section_bytes)?;
        if self.entry.block_count == 0 {
            return Ok(());
        }

        let fst = self.fst.as_ref().expect("non-empty field has FST");
        fst.as_fst()
            .verify()
            .map_err(|_| TermDictError::CorruptFst {
                reason: "embedded FST CRC32C verification failed",
            })?;

        let block_count = self.block_count();
        let align = TERM_DICT_BLOCK_ALIGN as u64;
        let mut prev_offset = self.read_block_offset(0)?;
        if prev_offset != 0 {
            return Err(TermDictError::CorruptBlockOffsets {
                reason: "first block offset must be 0",
            });
        }
        let max_rel_offset = if self.is_v2 {
            u64::MAX
        } else {
            self.entry.blocks_len
        };
        for idx in 1..=block_count {
            let next_offset = self.read_block_offset(idx)?;
            if next_offset <= prev_offset || next_offset > max_rel_offset {
                return Err(TermDictError::CorruptBlockOffsets {
                    reason: "block offsets must be strictly ascending within blocks_len",
                });
            }
            if !self.is_v2 && idx < block_count && !next_offset.is_multiple_of(align) {
                return Err(TermDictError::CorruptBlockOffsets {
                    reason: "non-final block start offset is not 64B-aligned",
                });
            }
            prev_offset = next_offset;
        }
        if !self.is_v2 && prev_offset != self.entry.blocks_len {
            return Err(TermDictError::CorruptBlockOffsets {
                reason: "final sentinel block offset must equal blocks_len",
            });
        }

        let mut prev_global_term: Option<Vec<u8>> = None;
        let mut cur_term = Vec::new();
        let mut total_terms = 0u64;
        let mut total_df = 0u64;
        let mut total_ttf = 0u64;

        for block_idx in 0..block_count {
            self.with_block(block_idx, |block| {
                let header = parse_block_header(block)?;
                let common_len = header.common_prefix.len();
                let mut pos = header.entries_start;

                cur_term.clear();
                cur_term.extend_from_slice(header.common_prefix);
                let mut first_term = Vec::new();

                for idx in 0..header.term_count {
                    let (shared, u1) = decode_varint_u32(&block[pos..])?;
                    pos += u1;
                    let (suffix_len, u2) = decode_varint_u32(&block[pos..])?;
                    pos += u2;

                    let shared = shared as usize;
                    let suffix_len = suffix_len as usize;
                    let prev_rem_len = cur_term.len() - common_len;
                    if (idx == 0 && shared != 0) || shared > prev_rem_len {
                        return Err(TermDictError::CorruptBlock {
                            reason: "invalid shared prefix length during verification",
                        });
                    }
                    let suffix_end =
                        pos.checked_add(suffix_len)
                            .ok_or(TermDictError::TruncatedBlock {
                                reason: "suffix length overflowed usize",
                            })?;
                    let Some(suffix) = block.get(pos..suffix_end) else {
                        return Err(TermDictError::TruncatedBlock {
                            reason: "suffix bytes extend past block boundary",
                        });
                    };
                    pos = suffix_end;

                    cur_term.truncate(common_len + shared);
                    cur_term.extend_from_slice(suffix);

                    if let Some(prev) = prev_global_term.as_deref()
                        && cur_term.as_slice() <= prev
                    {
                        return Err(TermDictError::CorruptBlock {
                            reason: "terms are not strictly ascending across field",
                        });
                    }
                    if idx == 0 {
                        first_term.clear();
                        first_term.extend_from_slice(&cur_term);
                    }

                    let (meta, used) = decode_term_meta(&block[pos..])?;
                    pos += used;

                    total_terms =
                        total_terms
                            .checked_add(1)
                            .ok_or(TermDictError::CorruptBlock {
                                reason: "term_count overflowed u64 during verification",
                            })?;
                    total_df = total_df.checked_add(u64::from(meta.doc_freq)).ok_or(
                        TermDictError::CorruptBlock {
                            reason: "sum_doc_freq overflowed u64 during verification",
                        },
                    )?;
                    total_ttf = total_ttf.checked_add(meta.total_term_freq).ok_or(
                        TermDictError::CorruptBlock {
                            reason: "sum_total_term_freq overflowed u64 during verification",
                        },
                    )?;

                    prev_global_term.get_or_insert_with(Vec::new).clear();
                    prev_global_term
                        .as_mut()
                        .expect("initialized")
                        .extend_from_slice(&cur_term);
                }

                let trailing = &block[pos..];
                if !self.is_v2 && block_idx + 1 < block_count {
                    if trailing.len() >= TERM_DICT_BLOCK_ALIGN
                        || trailing.iter().any(|&byte| byte != 0)
                    {
                        return Err(TermDictError::CorruptBlock {
                            reason: "invalid inter-block alignment padding bytes",
                        });
                    }
                } else if !trailing.is_empty() {
                    return Err(TermDictError::CorruptBlock {
                        reason: "unexpected trailing bytes in suffix block",
                    });
                }

                if self.fst_predecessor_block(&first_term)? != Some(block_idx)
                    || self.fst_predecessor_block(&cur_term)? != Some(block_idx)
                {
                    return Err(TermDictError::CorruptFst {
                        reason: "FST predecessor floor invariant violated for suffix block",
                    });
                }
                Ok(())
            })?;
        }

        if total_terms != self.entry.term_count
            || total_df != self.entry.sum_doc_freq
            || total_ttf != self.entry.sum_total_term_freq
        {
            return Err(TermDictError::CorruptBlock {
                reason: "field directory corpus statistics disagree with decoded suffix blocks",
            });
        }

        Ok(())
    }

    /// Zero-allocation root-to-leaf FST predecessor search returning the block index associated
    /// with the greatest floor key `<= query`.
    fn fst_predecessor_block(&self, query: &[u8]) -> Result<Option<usize>, TermDictError> {
        let Some(fst_map) = self.fst.as_ref() else {
            return Ok(None);
        };
        let fst = fst_map.as_fst();
        let max_node_addr = fst.as_bytes().len().saturating_sub(FST_TRAILER_BYTES);

        #[derive(Clone, Copy)]
        enum PredecessorCandidate {
            ExactFinal(u64),
            LowerBranch { addr: usize, out: u64 },
        }

        let mut node = fst.root();
        let mut out = 0_u64;
        let mut best: Option<PredecessorCandidate> = None;

        for &byte in query {
            if node.is_final() {
                let exact_out = out.checked_add(node.final_output().value()).ok_or(
                    TermDictError::CorruptFst {
                        reason: "FST output sum overflowed u64",
                    },
                )?;
                best = Some(PredecessorCandidate::ExactFinal(exact_out));
            }

            match node.find_input(byte) {
                Some(idx) => {
                    if idx > 0 {
                        let prev = node.transition(idx - 1);
                        let branch_out =
                            out.checked_add(prev.out.value())
                                .ok_or(TermDictError::CorruptFst {
                                    reason: "FST branch output overflowed u64",
                                })?;
                        best = Some(PredecessorCandidate::LowerBranch {
                            addr: prev.addr,
                            out: branch_out,
                        });
                    }
                    let t = node.transition(idx);
                    if t.addr != 0 && (t.addr >= node.addr() || t.addr >= max_node_addr) {
                        return Err(TermDictError::CorruptFst {
                            reason: "FST transition address out of bounds or non-decreasing",
                        });
                    }
                    out = out
                        .checked_add(t.out.value())
                        .ok_or(TermDictError::CorruptFst {
                            reason: "FST output sum overflowed u64",
                        })?;
                    node = fst.node(t.addr);
                }
                None => {
                    let mut lo = 0usize;
                    let mut hi = node.len();
                    while lo < hi {
                        let mid = lo + (hi - lo) / 2;
                        if node.transition(mid).inp < byte {
                            lo = mid + 1;
                        } else {
                            hi = mid;
                        }
                    }
                    if lo > 0 {
                        let prev = node.transition(lo - 1);
                        let branch_out =
                            out.checked_add(prev.out.value())
                                .ok_or(TermDictError::CorruptFst {
                                    reason: "FST branch output overflowed u64",
                                })?;
                        best = Some(PredecessorCandidate::LowerBranch {
                            addr: prev.addr,
                            out: branch_out,
                        });
                    }
                    // Signal loop ended early before consuming all bytes of `query`.
                    let block_u64 = match best {
                        None => return Ok(None),
                        Some(PredecessorCandidate::ExactFinal(val)) => val,
                        Some(PredecessorCandidate::LowerBranch { addr, out }) => {
                            descend_rightmost_final(fst, addr, out, max_node_addr)?
                        }
                    };
                    return self.validate_block_index(block_u64).map(Some);
                }
            }
        }

        if node.is_final() {
            let exact_out =
                out.checked_add(node.final_output().value())
                    .ok_or(TermDictError::CorruptFst {
                        reason: "FST output sum overflowed u64",
                    })?;
            best = Some(PredecessorCandidate::ExactFinal(exact_out));
        }

        let block_u64 = match best {
            None => return Ok(None),
            Some(PredecessorCandidate::ExactFinal(val)) => val,
            Some(PredecessorCandidate::LowerBranch { addr, out }) => {
                descend_rightmost_final(fst, addr, out, max_node_addr)?
            }
        };
        self.validate_block_index(block_u64).map(Some)
    }

    fn validate_block_index(&self, block_u64: u64) -> Result<usize, TermDictError> {
        let idx = usize::try_from(block_u64).map_err(|_| TermDictError::CorruptFst {
            reason: "FST block index exceeds usize",
        })?;
        if idx >= self.block_count() {
            return Err(TermDictError::CorruptFst {
                reason: "FST block index exceeds field block_count",
            });
        }
        Ok(idx)
    }

    fn read_block_offset(&self, index: usize) -> Result<u64, TermDictError> {
        if index > self.block_count() {
            return Err(TermDictError::CorruptBlockOffsets {
                reason: "block_offsets index out of range",
            });
        }
        let start = (self.entry.block_offsets_offset as usize) + index * 8;
        let raw: [u8; 8] = self.section_bytes[start..start + 8]
            .try_into()
            .expect("validated block_offsets bounds");
        Ok(u64::from_le_bytes(raw))
    }

    fn block_slice(&self, block_idx: usize) -> Result<&'a [u8], TermDictError> {
        if block_idx >= self.block_count() {
            return Err(TermDictError::CorruptBlockOffsets {
                reason: "block index out of range",
            });
        }
        let rel_start = self.read_block_offset(block_idx)?;
        let rel_end = self.read_block_offset(block_idx + 1)?;
        if rel_start >= rel_end
            || rel_end > self.entry.blocks_len
            || !rel_start.is_multiple_of(TERM_DICT_BLOCK_ALIGN as u64)
        {
            return Err(TermDictError::CorruptBlockOffsets {
                reason: "invalid or misaligned suffix block span",
            });
        }
        let base = self.entry.blocks_offset as usize;
        Ok(&self.section_bytes[base + (rel_start as usize)..base + (rel_end as usize)])
    }

    fn qtd2_chunk_header(&self) -> Result<Qtd2ChunkHeader<'a>, TermDictError> {
        let base = self.entry.blocks_offset as usize;
        let len = self.entry.blocks_len as usize;
        let payload =
            self.section_bytes
                .get(base..base + len)
                .ok_or(TermDictError::TruncatedBlock {
                    reason: "QTD2 blocks payload out of bounds",
                })?;
        if payload.len() < 8 {
            return Err(TermDictError::TruncatedBlock {
                reason: "QTD2 chunk header shorter than 8 bytes",
            });
        }
        let chunk_count =
            u32::from_le_bytes([payload[0], payload[1], payload[2], payload[3]]) as usize;
        let bpc = u32::from_le_bytes([payload[4], payload[5], payload[6], payload[7]]) as usize;
        if chunk_count == 0 || bpc == 0 {
            return Err(TermDictError::CorruptBlock {
                reason: "QTD2 chunk_count and blocks_per_chunk must be >= 1",
            });
        }
        let dir_bytes = chunk_count
            .checked_mul(TERM_DICT_V2_CHUNK_DIR_ENTRY_LEN)
            .ok_or(TermDictError::CorruptBlock {
                reason: "QTD2 chunk directory overflow",
            })?;
        let data_start = 8usize
            .checked_add(dir_bytes)
            .ok_or(TermDictError::CorruptBlock {
                reason: "QTD2 chunk data offset overflow",
            })?;
        if data_start > payload.len() {
            return Err(TermDictError::TruncatedBlock {
                reason: "QTD2 chunk directory exceeds blocks payload",
            });
        }
        Ok((
            chunk_count,
            bpc,
            &payload[8..data_start],
            &payload[data_start..],
        ))
    }

    fn qtd2_chunk_key(&self, chunk_idx: usize) -> ChunkCacheKey {
        let (section_ptr, section_len) = if self.segment_cache_id != 0 {
            (0, 0)
        } else {
            (
                self.section_bytes.as_ptr() as usize,
                self.section_bytes.len(),
            )
        };
        ChunkCacheKey {
            segment_cache_id: self.segment_cache_id,
            section_ptr,
            section_len,
            blocks_offset: self.entry.blocks_offset,
            field_id: self.entry.field_id,
            field_xxh3_64: self.entry.field_xxh3_64,
            chunk_idx,
        }
    }

    fn decode_qtd2_chunk(&self, chunk_idx: usize) -> Result<Arc<DecodedQtd2Chunk>, TermDictError> {
        let key = self.qtd2_chunk_key(chunk_idx);
        if let Some(cache) = &self.chunk_cache {
            if let Some(cached) = cache.get(&key) {
                return Ok(cached);
            }
        } else if let Some((idx, chunk)) = &*self.last_chunk()
            && *idx == chunk_idx
        {
            return Ok(Arc::clone(chunk));
        }

        let (chunk_count, bpc, dir, data) = self.qtd2_chunk_header()?;
        if chunk_idx >= chunk_count {
            return Err(TermDictError::CorruptBlockOffsets {
                reason: "QTD2 chunk index out of range",
            });
        }
        let d_off = chunk_idx * TERM_DICT_V2_CHUNK_DIR_ENTRY_LEN;
        let comp_off =
            u32::from_le_bytes([dir[d_off], dir[d_off + 1], dir[d_off + 2], dir[d_off + 3]])
                as usize;
        let comp_len = u32::from_le_bytes([
            dir[d_off + 4],
            dir[d_off + 5],
            dir[d_off + 6],
            dir[d_off + 7],
        ]) as usize;
        let raw_len = u32::from_le_bytes([
            dir[d_off + 8],
            dir[d_off + 9],
            dir[d_off + 10],
            dir[d_off + 11],
        ]) as usize;
        let c_end = comp_off
            .checked_add(comp_len)
            .ok_or(TermDictError::CorruptBlock {
                reason: "QTD2 compressed chunk offset overflow",
            })?;
        let comp = data
            .get(comp_off..c_end)
            .ok_or(TermDictError::TruncatedBlock {
                reason: "QTD2 compressed chunk out of bounds",
            })?;
        let raw = decompress_qtd2_zstd(comp, raw_len)?;
        let chunk_raw_start = self.read_block_offset(chunk_idx * bpc)?;
        let decoded = Arc::new(DecodedQtd2Chunk {
            bpc,
            chunk_raw_start,
            raw: raw.into_boxed_slice(),
        });
        Ok(match &self.chunk_cache {
            Some(cache) => cache.insert(key, decoded),
            None => {
                *self.last_chunk() = Some((chunk_idx, Arc::clone(&decoded)));
                decoded
            }
        })
    }

    fn last_chunk(&self) -> MutexGuard<'_, LastChunk> {
        self.last_chunk
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    fn with_block<R>(
        &self,
        block_idx: usize,
        f: impl FnOnce(&[u8]) -> Result<R, TermDictError>,
    ) -> Result<R, TermDictError> {
        if !self.is_v2 {
            return f(self.block_slice(block_idx)?);
        }
        if block_idx >= self.block_count() {
            return Err(TermDictError::CorruptBlockOffsets {
                reason: "block index out of range",
            });
        }
        let (_chunk_count, bpc, _, _) = self.qtd2_chunk_header()?;
        let chunk_idx = block_idx / bpc;
        let chunk = self.decode_qtd2_chunk(chunk_idx)?;
        let rel_start = self.read_block_offset(block_idx)?;
        let rel_end = self.read_block_offset(block_idx + 1)?;
        let local_start = (rel_start.checked_sub(chunk.chunk_raw_start).ok_or(
            TermDictError::CorruptBlockOffsets {
                reason: "QTD2 block offset precedes chunk start",
            },
        )?) as usize;
        let local_end = (rel_end.checked_sub(chunk.chunk_raw_start).ok_or(
            TermDictError::CorruptBlockOffsets {
                reason: "QTD2 block end precedes chunk start",
            },
        )?) as usize;
        let slice =
            chunk
                .raw
                .get(local_start..local_end)
                .ok_or(TermDictError::CorruptBlockOffsets {
                    reason: "QTD2 block slice out of decompressed chunk bounds",
                })?;
        f(slice)
    }

    fn first_term_of_block(
        &self,
        block_idx: usize,
    ) -> Result<Option<(Vec<u8>, TermMeta)>, TermDictError> {
        if block_idx >= self.block_count() {
            return Ok(None);
        }
        self.with_block(block_idx, |block| {
            let header = parse_block_header(block)?;
            let mut pos = header.entries_start;

            let (shared, u1) = decode_varint_u32(&block[pos..])?;
            pos += u1;
            if shared != 0 {
                return Err(TermDictError::CorruptBlock {
                    reason: "first entry in suffix block must have shared_with_prev == 0",
                });
            }
            let (suffix_len, u2) = decode_varint_u32(&block[pos..])?;
            pos += u2;
            let suffix_len = suffix_len as usize;
            let suffix_end = pos
                .checked_add(suffix_len)
                .ok_or(TermDictError::TruncatedBlock {
                    reason: "suffix length overflowed usize",
                })?;
            let Some(suffix) = block.get(pos..suffix_end) else {
                return Err(TermDictError::TruncatedBlock {
                    reason: "first entry suffix extends past block boundary",
                });
            };
            pos = suffix_end;

            let mut term = Vec::with_capacity(header.common_prefix.len() + suffix.len());
            term.extend_from_slice(header.common_prefix);
            term.extend_from_slice(suffix);
            let (meta, _) = decode_term_meta(&block[pos..])?;
            Ok(Some((term, meta)))
        })
    }
}

impl std::fmt::Debug for FieldTermDictReader<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FieldTermDictReader")
            .field("entry", &self.entry)
            .field("has_fst", &self.fst.is_some())
            .finish()
    }
}

/// Validates the v3 FST envelope before passing bytes to [`fst::Map::new`] so malformed headers
/// cannot trigger panics during traversal.
fn open_fst_slice(bytes: &[u8]) -> Result<Map<&[u8]>, TermDictError> {
    if bytes.len() < FST_MIN_BYTES {
        return Err(TermDictError::CorruptFst {
            reason: "serialized FST shorter than 36-byte minimum",
        });
    }
    let version = u64::from_le_bytes(bytes[0..8].try_into().expect("8B version"));
    if version != FST_FORMAT_VERSION {
        return Err(TermDictError::CorruptFst {
            reason: "unsupported embedded FST version (expected v3)",
        });
    }

    let end = bytes.len() - 4;
    let key_count = u64::from_le_bytes(bytes[end - 16..end - 8].try_into().expect("8B len"));
    let root_addr_u64 = u64::from_le_bytes(bytes[end - 8..end].try_into().expect("8B root"));
    let root_addr = usize::try_from(root_addr_u64).map_err(|_| TermDictError::CorruptFst {
        reason: "FST root_addr exceeds usize",
    })?;
    let valid_root = (root_addr == 0 && bytes.len() == FST_MIN_BYTES)
        || root_addr.checked_add(FST_NON_EMPTY_ROOT_DELTA) == Some(bytes.len());
    if key_count == 0 || !valid_root {
        return Err(TermDictError::CorruptFst {
            reason: "FST root address or key count inconsistent with slice length",
        });
    }

    Map::new(bytes).map_err(|_| TermDictError::CorruptFst {
        reason: "fst::Map::new rejected FST bytes",
    })
}

fn descend_rightmost_final(
    fst: &fst::raw::Fst<&[u8]>,
    start_addr: usize,
    mut out: u64,
    max_node_addr: usize,
) -> Result<u64, TermDictError> {
    if start_addr != 0 && start_addr >= max_node_addr {
        return Err(TermDictError::CorruptFst {
            reason: "FST branch start address out of bounds",
        });
    }
    let mut node = fst.node(start_addr);
    while !node.is_empty() {
        let t = node.transition(node.len() - 1);
        if t.addr != 0 && (t.addr >= node.addr() || t.addr >= max_node_addr) {
            return Err(TermDictError::CorruptFst {
                reason: "FST transition address out of bounds or non-decreasing",
            });
        }
        out = out
            .checked_add(t.out.value())
            .ok_or(TermDictError::CorruptFst {
                reason: "FST output sum overflowed u64",
            })?;
        node = fst.node(t.addr);
    }
    if !node.is_final() {
        return Err(TermDictError::CorruptFst {
            reason: "FST leaf node is not accepting",
        });
    }
    out.checked_add(node.final_output().value())
        .ok_or(TermDictError::CorruptFst {
            reason: "FST leaf output sum overflowed u64",
        })
}

type Qtd2ChunkHeader<'a> = (usize, usize, &'a [u8], &'a [u8]);

struct BlockHeader<'a> {
    term_count: usize,
    common_prefix: &'a [u8],
    entries_start: usize,
}

fn parse_block_header(block: &[u8]) -> Result<BlockHeader<'_>, TermDictError> {
    if block.len() < 3 {
        return Err(TermDictError::TruncatedBlock {
            reason: "suffix block shorter than minimum 3-byte header",
        });
    }
    let term_count = usize::from(u16::from_le_bytes([block[0], block[1]]));
    if term_count == 0 {
        return Err(TermDictError::CorruptBlock {
            reason: "suffix block term_count must be >= 1",
        });
    }
    let (common_len, used) = decode_varint_u32(&block[2..])?;
    let prefix_start = 2 + used;
    let prefix_end =
        prefix_start
            .checked_add(common_len as usize)
            .ok_or(TermDictError::TruncatedBlock {
                reason: "common prefix length overflowed usize",
            })?;
    let Some(common_prefix) = block.get(prefix_start..prefix_end) else {
        return Err(TermDictError::TruncatedBlock {
            reason: "common prefix extends past block boundary",
        });
    };
    Ok(BlockHeader {
        term_count,
        common_prefix,
        entries_start: prefix_end,
    })
}

/// Lazy streaming iterator advancing across suffix blocks in O(1) via `block_offsets`
/// without re-querying the prefix FST (caches decompressed chunk in `QTD2`).
pub struct TermDictIter<'a> {
    reader: FieldTermDictReader<'a>,
    prefix: Option<Vec<u8>>,
    stop_on_prefix: bool,
    initialized: bool,
    done: bool,
    block_idx: usize,
    block_borrowed: &'a [u8],
    cached_chunk: Option<(usize, Arc<DecodedQtd2Chunk>)>, // (chunk_idx, decoded)
    block_owned_range: (usize, usize),
    common_len: usize,
    remaining_in_block: usize,
    entries_in_block_read: usize,
    pos: usize,
    cur_term: Vec<u8>,
    /// Terms below this are passed over; set by [`Self::seek`].
    skip_below: Vec<u8>,
}

impl<'a> TermDictIter<'a> {
    fn new(reader: FieldTermDictReader<'a>, prefix: Option<Vec<u8>>) -> Self {
        Self {
            reader,
            prefix,
            stop_on_prefix: true,
            initialized: false,
            done: false,
            block_idx: 0,
            block_borrowed: &[],
            cached_chunk: None,
            block_owned_range: (0, 0),
            common_len: 0,
            remaining_in_block: 0,
            entries_in_block_read: 0,
            pos: 0,
            cur_term: Vec::new(),
            skip_below: Vec::new(),
        }
    }

    fn new_seek(reader: FieldTermDictReader<'a>, start: Vec<u8>) -> Self {
        Self {
            stop_on_prefix: false,
            ..Self::new(reader, Some(start))
        }
    }

    /// Moves forward so that the next pair is the first one at or after `target`, jumping over
    /// the blocks in between. A `target` behind the iterator changes nothing.
    pub fn seek(&mut self, target: &[u8]) -> Result<(), TermDictError> {
        if self.done || target <= self.skip_below.as_slice() {
            return Ok(());
        }
        self.skip_below.clear();
        self.skip_below.extend_from_slice(target);
        if self.initialized
            && let Some(block_idx) = self.reader.fst_predecessor_block(target)?
            && block_idx > self.block_idx
        {
            self.load_block(block_idx)?;
        }
        Ok(())
    }

    /// Advances to the next `(term, meta)` pair, borrowing the term bytes from the internal buffer
    /// for zero per-term heap allocation.
    pub fn next_ref(&mut self) -> Result<Option<(&[u8], TermMeta)>, TermDictError> {
        if self.done {
            return Ok(None);
        }

        if !self.initialized {
            self.initialized = true;
            if self.reader.block_count() == 0 {
                self.done = true;
                return Ok(None);
            }
            if self.prefix.is_some() {
                let start_block = match self
                    .reader
                    .fst_predecessor_block(self.prefix.as_deref().expect("checked Some"))
                {
                    Ok(Some(idx)) => idx,
                    Ok(None) => {
                        self.done = true;
                        return Ok(None);
                    }
                    Err(err) => {
                        self.done = true;
                        return Err(err);
                    }
                };
                if let Err(err) = self.load_block(start_block) {
                    self.done = true;
                    return Err(err);
                }

                // If prefix > common_prefix and does not start with common_prefix, skip to next block.
                let skip_first_block = {
                    let prefix = self.prefix.as_deref().expect("checked Some");
                    self.cur_term.as_slice() < prefix
                        && !prefix.starts_with(self.cur_term.as_slice())
                };
                if skip_first_block {
                    if let Err(err) = self.load_block(start_block + 1) {
                        self.done = true;
                        return Err(err);
                    }
                    if self.done {
                        return Ok(None);
                    }
                }

                // Seek forward inside the starting block until cur_term >= prefix.
                loop {
                    let meta = match self.step_entry() {
                        Ok(Some(m)) => m,
                        Ok(None) => {
                            if let Err(err) = self.load_block(self.block_idx + 1) {
                                self.done = true;
                                return Err(err);
                            }
                            if self.done {
                                return Ok(None);
                            }
                            continue;
                        }
                        Err(err) => {
                            self.done = true;
                            return Err(err);
                        }
                    };

                    let prefix = self.prefix.as_deref().expect("checked Some");
                    if self.cur_term.as_slice() < prefix
                        || self.cur_term.as_slice() < self.skip_below.as_slice()
                    {
                        continue;
                    }
                    if self.stop_on_prefix && !self.cur_term.starts_with(prefix) {
                        self.done = true;
                        return Ok(None);
                    }
                    return Ok(Some((self.cur_term.as_slice(), meta)));
                }
            }

            if let Err(err) = self.load_block(0) {
                self.done = true;
                return Err(err);
            }
        }

        loop {
            if self.done {
                return Ok(None);
            }
            if self.remaining_in_block == 0 {
                if let Err(err) = self.load_block(self.block_idx + 1) {
                    self.done = true;
                    return Err(err);
                }
                continue;
            }

            let meta = match self.step_entry() {
                Ok(Some(m)) => m,
                Ok(None) => continue,
                Err(err) => {
                    self.done = true;
                    return Err(err);
                }
            };
            if self.stop_on_prefix
                && let Some(prefix) = self.prefix.as_deref()
                && !self.cur_term.starts_with(prefix)
            {
                self.done = true;
                return Ok(None);
            }
            if self.cur_term.as_slice() < self.skip_below.as_slice() {
                continue;
            }
            return Ok(Some((self.cur_term.as_slice(), meta)));
        }
    }

    fn load_block(&mut self, block_idx: usize) -> Result<(), TermDictError> {
        if block_idx >= self.reader.block_count() {
            self.done = true;
            return Ok(());
        }
        if self.reader.is_v2 {
            let bpc = if let Some((_, ref chunk)) = self.cached_chunk {
                chunk.bpc
            } else {
                self.reader.qtd2_chunk_header()?.1
            };
            let chunk_idx = block_idx / bpc;
            let needs_load = self
                .cached_chunk
                .as_ref()
                .is_none_or(|(ci, _)| *ci != chunk_idx);
            if needs_load {
                let chunk = self.reader.decode_qtd2_chunk(chunk_idx)?;
                self.cached_chunk = Some((chunk_idx, chunk));
            }
            let chunk_raw_start = self
                .cached_chunk
                .as_ref()
                .expect("loaded")
                .1
                .chunk_raw_start;
            let rel_start = self.reader.read_block_offset(block_idx)?;
            let rel_end = self.reader.read_block_offset(block_idx + 1)?;
            let local_start = (rel_start.checked_sub(chunk_raw_start).ok_or(
                TermDictError::CorruptBlockOffsets {
                    reason: "QTD2 block offset precedes chunk start",
                },
            )?) as usize;
            let local_end = (rel_end.checked_sub(chunk_raw_start).ok_or(
                TermDictError::CorruptBlockOffsets {
                    reason: "QTD2 block end precedes chunk start",
                },
            )?) as usize;
            self.block_owned_range = (local_start, local_end);
        } else {
            self.block_borrowed = self.reader.block_slice(block_idx)?;
        }
        let block: &[u8] = if self.reader.is_v2 {
            let raw = &self.cached_chunk.as_ref().expect("chunk loaded").1.raw;
            &raw[self.block_owned_range.0..self.block_owned_range.1]
        } else {
            self.block_borrowed
        };
        let header = parse_block_header(block)?;
        self.cur_term.clear();
        self.cur_term.extend_from_slice(header.common_prefix);
        self.common_len = header.common_prefix.len();
        self.remaining_in_block = header.term_count;
        self.entries_in_block_read = 0;
        self.pos = header.entries_start;
        self.block_idx = block_idx;
        Ok(())
    }

    fn step_entry(&mut self) -> Result<Option<TermMeta>, TermDictError> {
        if self.remaining_in_block == 0 {
            return Ok(None);
        }
        let block = if self.reader.is_v2 {
            let raw = &self.cached_chunk.as_ref().expect("chunk loaded").1.raw;
            &raw[self.block_owned_range.0..self.block_owned_range.1]
        } else {
            self.block_borrowed
        };
        let (shared, u1) = decode_varint_u32(&block[self.pos..])?;
        self.pos += u1;
        let (suffix_len, u2) = decode_varint_u32(&block[self.pos..])?;
        self.pos += u2;

        let shared = shared as usize;
        let suffix_len = suffix_len as usize;
        let prev_rem_len = self.cur_term.len() - self.common_len;
        if (self.entries_in_block_read == 0 && shared != 0) || shared > prev_rem_len {
            return Err(TermDictError::CorruptBlock {
                reason: "invalid shared prefix length during iteration",
            });
        }
        if self.entries_in_block_read > 0 && suffix_len == 0 {
            return Err(TermDictError::CorruptBlock {
                reason: "non-monotonic empty suffix during iteration",
            });
        }

        let suffix_end = self
            .pos
            .checked_add(suffix_len)
            .ok_or(TermDictError::TruncatedBlock {
                reason: "suffix length overflowed usize",
            })?;
        let Some(suffix) = block.get(self.pos..suffix_end) else {
            return Err(TermDictError::TruncatedBlock {
                reason: "suffix bytes extend past block boundary",
            });
        };
        self.pos = suffix_end;

        self.cur_term.truncate(self.common_len + shared);
        self.cur_term.extend_from_slice(suffix);

        let (meta, used) = decode_term_meta(&block[self.pos..])?;
        self.pos += used;
        self.remaining_in_block -= 1;
        self.entries_in_block_read += 1;
        Ok(Some(meta))
    }
}

impl Iterator for TermDictIter<'_> {
    type Item = Result<(Vec<u8>, TermMeta), TermDictError>;

    fn next(&mut self) -> Option<Self::Item> {
        match self.next_ref() {
            Ok(Some((term, meta))) => Some(Ok((term.to_vec(), meta))),
            Ok(None) => None,
            Err(err) => Some(Err(err)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::postings::CONTAINER_MODE_POSTINGS;
    use crate::term_dict::format::{TERM_DICT_HEADER_LEN, TERM_FLAG_HAS_FREQS};
    use crate::term_dict::writer::TermDictSectionWriter;

    fn sample_meta(idx: u32) -> TermMeta {
        TermMeta {
            doc_freq: idx + 1,
            total_term_freq: u64::from(idx + 1) * 2,
            postings_offset: u64::from(idx) * 128,
            skip_offset: if idx >= 128 {
                u64::from(idx) * 128 + 64
            } else {
                0
            },
            postings_len: 0,
            block_count: (idx + 1).div_ceil(128),
            container_mode: CONTAINER_MODE_POSTINGS,
            flags: TERM_FLAG_HAS_FREQS,
            pos_offset: 0,
            pos_len: 0,
            start_offsets_offset: 0,
            start_offsets_len: 0,
            len_offsets_offset: 0,
            len_offsets_len: 0,
        }
    }

    #[test]
    fn predecessor_search_and_header_size_sanity() {
        assert_eq!(TERM_DICT_HEADER_LEN, 32);
        let mut writer = TermDictSectionWriter::new();
        let mut fw = writer.begin_field(3, 500).expect("begin field");
        let terms: Vec<Vec<u8>> = (0..180u32)
            .map(|i| format!("alpha/{:02}/beta_{i:04}", i / 7).into_bytes())
            .collect();
        for (i, t) in terms.iter().enumerate() {
            fw.add_term(t, sample_meta(i as u32)).expect("add term");
        }
        fw.finish().expect("finish field");
        let (bytes, _) = writer.finish().expect("finish section");

        let section = TermDictSectionReader::open(&bytes).expect("open section");
        section.verify_integrity().expect("verify integrity");
        let field = section.field(3).expect("open field").expect("field exists");
        assert!(field.block_count() >= 4);

        for (i, t) in terms.iter().enumerate() {
            assert_eq!(
                field.seek_exact(t).expect("seek_exact"),
                Some(sample_meta(i as u32))
            );
            let ceil = field
                .seek_ceil(t)
                .expect("seek_ceil")
                .expect("ceil present");
            assert_eq!(ceil, (t.clone(), sample_meta(i as u32)));
        }
        assert_eq!(field.seek_exact(b"").expect("empty"), None);
        assert_eq!(
            field
                .seek_exact(b"alpha/00/beta_0000\x00")
                .expect("absent suffix"),
            None
        );
        assert_eq!(
            field
                .seek_ceil(b"alpha/00/beta_0000\x00")
                .expect("ceil gap"),
            Some((terms[1].clone(), sample_meta(1)))
        );
        assert_eq!(field.seek_ceil(b"zzzz").expect("past max"), None);

        let all: Vec<_> = field
            .iter_all()
            .map(|res| res.expect("iter_all item").0)
            .collect();
        assert_eq!(all, terms);

        let prefixed: Vec<_> = field
            .prefix_iter(b"alpha/05/")
            .map(|res| res.expect("prefix item").0)
            .collect();
        let expected_prefixed: Vec<_> = terms
            .iter()
            .filter(|t| t.starts_with(b"alpha/05/"))
            .cloned()
            .collect();
        assert_eq!(prefixed, expected_prefixed);
    }

    fn build_qtd2_section(term_count: u32) -> (Vec<u8>, Vec<Vec<u8>>) {
        let mut writer = TermDictSectionWriter::new();
        let mut fw = writer
            .begin_field(7, term_count as u64)
            .expect("begin field");
        let terms: Vec<Vec<u8>> = (0..term_count)
            .map(|i| format!("term_{i:06}_payload").into_bytes())
            .collect();
        for (i, t) in terms.iter().enumerate() {
            fw.add_term(t, sample_meta(i as u32)).expect("add term");
        }
        fw.finish().expect("finish field");
        let (bytes, _) = writer.finish().expect("finish section");
        (bytes, terms)
    }

    #[test]
    fn qtd2_chunk_cache_hits_on_repeated_seek() {
        let (bytes, terms) = build_qtd2_section(200);
        let section = TermDictSectionReader::open(&bytes).expect("open section");
        let entry = *section.field_entry(7).expect("field entry");
        let cache = Arc::new(Qtd2ChunkCache::new(DEFAULT_QTD2_CHUNK_CACHE_BYTES));
        let field = FieldTermDictReader::from_entry(&bytes, entry)
            .expect("open field")
            .with_chunk_cache(Arc::clone(&cache));
        assert!(field.is_v2);

        assert_eq!(
            field.seek_exact(&terms[0]).expect("seek 0"),
            Some(sample_meta(0))
        );
        assert_eq!(field.chunk_cache_misses(), 1);
        assert_eq!(field.chunk_cache_hits(), 0);

        assert_eq!(
            field.seek_exact(&terms[0]).expect("repeat seek 0"),
            Some(sample_meta(0))
        );
        assert_eq!(field.chunk_cache_misses(), 1);
        assert_eq!(field.chunk_cache_hits(), 1);

        assert_eq!(
            field.seek_exact(&terms[1]).expect("same chunk seek 1"),
            Some(sample_meta(1))
        );
        assert_eq!(field.chunk_cache_misses(), 1);
        assert_eq!(field.chunk_cache_hits(), 2);
    }

    #[test]
    fn qtd2_chunk_cache_respects_byte_bound() {
        let (bytes, terms) = build_qtd2_section(5000);
        let section = TermDictSectionReader::open(&bytes).expect("open section");
        let entry = *section.field_entry(7).expect("field entry");

        let probe_cache = Arc::new(Qtd2ChunkCache::new(DEFAULT_QTD2_CHUNK_CACHE_BYTES));
        let probe = FieldTermDictReader::from_entry(&bytes, entry)
            .expect("open probe")
            .with_chunk_cache(Arc::clone(&probe_cache));
        let (chunk_count, _, _, _) = probe.qtd2_chunk_header().expect("chunk header");
        assert!(chunk_count >= 3, "expected >= 3 chunks, got {chunk_count}");

        let first_chunk = probe.decode_qtd2_chunk(0).expect("decode chunk 0");
        let chunk_bytes = first_chunk.raw.len();
        assert!(chunk_bytes > 0);

        // Budget allows strictly fewer than all chunks while fitting at least one chunk.
        let budget = chunk_bytes.saturating_add(chunk_bytes / 2);
        let bounded_cache = Arc::new(Qtd2ChunkCache::new(budget));
        let field = FieldTermDictReader::from_entry(&bytes, entry)
            .expect("open bounded field")
            .with_chunk_cache(Arc::clone(&bounded_cache));

        for chunk_idx in 0..chunk_count {
            let term_idx = (chunk_idx * (terms.len() / chunk_count)).min(terms.len() - 1);
            assert_eq!(
                field
                    .seek_exact(&terms[term_idx])
                    .expect("seek across chunks"),
                Some(sample_meta(term_idx as u32))
            );
            assert!(
                bounded_cache.used_bytes() <= bounded_cache.max_bytes(),
                "cache exceeded byte bound: {} > {}",
                bounded_cache.used_bytes(),
                bounded_cache.max_bytes()
            );
        }
        assert!(bounded_cache.entry_count() < chunk_count);
    }

    #[test]
    fn qtd2_chunk_cache_concurrent_seeks_identical() {
        let (bytes, terms) = build_qtd2_section(5000);
        let section = TermDictSectionReader::open(&bytes).expect("open section");
        let entry = *section.field_entry(7).expect("field entry");
        let cache = Arc::new(Qtd2ChunkCache::new(DEFAULT_QTD2_CHUNK_CACHE_BYTES));
        let field = FieldTermDictReader::from_entry(&bytes, entry)
            .expect("open field")
            .with_chunk_cache(Arc::clone(&cache));

        let sample_indices: Vec<usize> = (0..terms.len()).step_by(97).collect();
        std::thread::scope(|s| {
            let handles: Vec<_> = (0..6)
                .map(|tid| {
                    let reader = field.clone();
                    let terms = &terms;
                    let indices = &sample_indices;
                    s.spawn(move || {
                        for round in 0..3 {
                            for (pos, &idx) in indices.iter().enumerate() {
                                let pick = (pos + tid + round) % indices.len();
                                let term_idx = indices[pick];
                                let expected = sample_meta(term_idx as u32);
                                assert_eq!(
                                    reader
                                        .seek_exact(&terms[term_idx])
                                        .expect("concurrent seek_exact"),
                                    Some(expected)
                                );
                                if idx % 3 == 0 {
                                    assert_eq!(
                                        reader
                                            .seek_ceil(&terms[term_idx])
                                            .expect("concurrent seek_ceil"),
                                        Some((terms[term_idx].clone(), expected))
                                    );
                                }
                            }
                        }
                    })
                })
                .collect();
            for h in handles {
                h.join().expect("thread finished");
            }
        });
        assert!(field.chunk_cache_hits() > 0);
    }

    #[test]
    fn qtd2_corrupt_chunk_fails_closed_without_caching() {
        let (mut bytes, terms) = build_qtd2_section(200);
        let section = TermDictSectionReader::open(&bytes).expect("open section");
        let entry = *section.field_entry(7).expect("field entry");
        let blocks_offset = entry.blocks_offset as usize;
        let blocks_len = entry.blocks_len as usize;
        // Corrupt the last byte of the compressed chunk payload.
        let corrupt_pos = blocks_offset + blocks_len - 1;
        bytes[corrupt_pos] ^= 0xFF;

        let cache = Arc::new(Qtd2ChunkCache::new(DEFAULT_QTD2_CHUNK_CACHE_BYTES));
        let field = FieldTermDictReader::from_entry(&bytes, entry)
            .expect("open corrupt field")
            .with_chunk_cache(Arc::clone(&cache));
        assert!(field.seek_exact(&terms[0]).is_err());
        assert_eq!(cache.entry_count(), 0);
        assert!(field.seek_exact(&terms[0]).is_err());
        assert_eq!(cache.entry_count(), 0);
    }

    #[test]
    fn qtd2_chunk_cache_counts_and_reclaims_under_breaker_pressure() {
        use quorix_common::BreakerLimits;

        let cap = 2048u64;
        let limits = BreakerLimits {
            parent: cap,
            request: cap,
            in_flight_requests: cap,
            fielddata: cap,
            knn: cap,
            script: cap,
        };
        let reg = CircuitBreakerRegistry::with_batch_size(limits, 0);
        let cache = Arc::new(Qtd2ChunkCache::new(cap as usize));
        cache.bind_breakers(&reg);

        let chunk = |id: usize| {
            (
                ChunkCacheKey {
                    segment_cache_id: 0,
                    section_ptr: id,
                    section_len: 1024,
                    blocks_offset: 0,
                    field_id: 1,
                    field_xxh3_64: id as u64,
                    chunk_idx: id,
                },
                Arc::new(DecodedQtd2Chunk {
                    bpc: 1,
                    chunk_raw_start: 0,
                    raw: vec![0u8; 1024].into_boxed_slice(),
                }),
            )
        };
        let (k1, v1) = chunk(1);
        let (k2, v2) = chunk(2);
        cache.insert(k1, v1);
        cache.insert(k2, v2);
        assert_eq!(reg.estimated_bytes(BreakerKind::Fielddata), 2048);

        let req = reg
            .reserve(BreakerKind::Request, 1500)
            .expect("parent pressure must evict cached qtd2 chunks");
        assert!(cache.used_bytes() < 2048);
        assert!(reg.estimated_bytes(BreakerKind::Parent) <= cap);
        drop(req);
    }

    #[test]
    fn qtd2_term_meta_cache_returns_exact_hit_and_miss() {
        let (bytes, terms) = build_qtd2_section(200);
        let section = TermDictSectionReader::open(&bytes).expect("open section");
        let entry = *section.field_entry(7).expect("field entry");
        let caches = Arc::new(TermDictCaches::with_default_budget());
        let field = FieldTermDictReader::from_entry_with_caches(&bytes, entry, 1, Some(&caches))
            .expect("open field");
        assert!(field.is_v2 && field.term_meta_cache.is_some());

        // First lookup populates the cache; repeated lookup must match for both hits and misses.
        assert_eq!(
            field.seek_exact(&terms[0]).expect("hit 1"),
            Some(sample_meta(0))
        );
        assert_eq!(
            field.seek_exact(&terms[0]).expect("hit 2"),
            Some(sample_meta(0))
        );
        assert_eq!(
            field.seek_exact(&terms[199]).expect("last hit 1"),
            Some(sample_meta(199))
        );
        assert_eq!(
            field.seek_exact(&terms[199]).expect("last hit 2"),
            Some(sample_meta(199))
        );
        assert_eq!(field.seek_exact(b"__missing_term__").expect("miss 1"), None);
        assert_eq!(field.seek_exact(b"__missing_term__").expect("miss 2"), None);
        let long_term = vec![b'z'; 300];
        assert_eq!(field.seek_exact(&long_term).expect("oversized miss"), None);
    }
}
