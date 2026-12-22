//! Zstd dictionary shared by the flush-time `QSTF` sections of one shard.
//!
//! Training a dictionary is the most expensive step of a flush. A shard keeps one
//! [`StoredDictCache`]: the first eligible flush trains the dictionary, every later flush
//! compresses with the same digested dictionary and embeds its bytes in its own segment, so
//! segments stay self-contained while merges see byte-identical dictionaries and can copy
//! fully live blocks without recompressing them.
//!
//! The ratio reached by the segment the dictionary was trained on is recorded; a flush that
//! reaches a ratio worse than [`DRIFT_FACTOR`] times that reference asks for a new dictionary,
//! which the next flush trains.
//!
//! Strictly safe Rust.

use std::io;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use zstd::dict::EncoderDictionary;

use crate::stored_fields::format::{
    BLOCK_INDEX_ENTRY_LEN, BlockIndexEntry, STORED_FIELDS_HEADER_LEN, StoredCompressionCodec,
    StoredFieldsHeader, validate_zstd_dict_blob,
};
use crate::stored_fields::writer::StoredFieldsConfig;

/// A flush whose compressed/raw ratio exceeds the reference ratio of its dictionary by more
/// than this factor asks for a new dictionary.
pub const DRIFT_FACTOR: f64 = 1.3;

/// Longest a flush waits for a concurrent flush that is training the first dictionary before
/// it trains a private one for its own segment.
const TRAINING_WAIT: Duration = Duration::from_secs(5);

/// Raw bytes a segment needs before its ratio says anything about the dictionary.
const MIN_RATIO_RAW_BYTES: u64 = 256 * 1024;

/// A trained dictionary with its digested compression form, shared by every flush of a shard.
pub struct SharedStoredDict {
    bytes: Arc<[u8]>,
    cdict: EncoderDictionary<'static>,
    level: i32,
    /// Bits of the reference ratio (`f64`), `0` while unknown.
    reference_ratio_bits: AtomicU64,
}

impl SharedStoredDict {
    /// Digests `bytes` for compression at `level`.
    pub fn new(bytes: Vec<u8>, level: i32) -> io::Result<Self> {
        if bytes.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "empty zstd dictionary",
            ));
        }
        let cdict = EncoderDictionary::try_copy(&bytes, level)?;
        Ok(Self {
            bytes: Arc::from(bytes),
            cdict,
            level,
            reference_ratio_bits: AtomicU64::new(0),
        })
    }

    /// Raw dictionary bytes as embedded in segments.
    #[must_use]
    pub fn bytes(&self) -> &Arc<[u8]> {
        &self.bytes
    }

    /// Compression level the dictionary was digested for.
    #[must_use]
    pub const fn level(&self) -> i32 {
        self.level
    }

    /// Ratio (compressed / raw) reached by the first segment compressed with this dictionary.
    #[must_use]
    pub fn reference_ratio(&self) -> Option<f64> {
        match self.reference_ratio_bits.load(Ordering::Acquire) {
            0 => None,
            bits => Some(f64::from_bits(bits)),
        }
    }

    /// Creates a compressor that references the digested dictionary (no re-digest).
    pub fn compressor(&self) -> io::Result<zstd::bulk::Compressor<'static>> {
        zstd::bulk::Compressor::with_prepared_dictionary(&self.cdict)
    }

    /// Records `ratio` as the reference when none is known yet; returns whether `ratio`
    /// exceeds [`DRIFT_FACTOR`] times the reference.
    fn observe(&self, ratio: f64) -> bool {
        if !ratio.is_finite() || ratio <= 0.0 {
            return false;
        }
        let _ = self.reference_ratio_bits.compare_exchange(
            0,
            ratio.to_bits(),
            Ordering::AcqRel,
            Ordering::Acquire,
        );
        self.reference_ratio()
            .is_some_and(|reference| ratio > reference * DRIFT_FACTOR)
    }
}

impl std::fmt::Debug for SharedStoredDict {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SharedStoredDict")
            .field("bytes", &self.bytes.len())
            .field("level", &self.level)
            .field("reference_ratio", &self.reference_ratio())
            .finish()
    }
}

#[derive(Default)]
struct CacheState {
    current: Option<Arc<SharedStoredDict>>,
    training: bool,
    retrain: bool,
}

/// What a flush does about the stored-field dictionary.
pub enum DictLease<'a> {
    /// Compress with this dictionary.
    Shared(Arc<SharedStoredDict>),
    /// The caller trains the dictionary and publishes it through the ticket.
    Train(TrainTicket<'a>),
    /// Train a dictionary private to the segment (another flush is taking too long).
    Private,
}

/// Right to train the shard dictionary; dropping it unpublished lets another flush train.
pub struct TrainTicket<'a> {
    cache: &'a StoredDictCache,
}

impl TrainTicket<'_> {
    /// Installs `dict` as the shard dictionary and wakes waiting flushes.
    pub fn publish(self, dict: Arc<SharedStoredDict>) {
        let mut state = self.cache.lock();
        state.current = Some(dict);
        state.retrain = false;
        state.training = false;
        drop(state);
        self.cache.changed.notify_all();
        std::mem::forget(self);
    }
}

impl Drop for TrainTicket<'_> {
    fn drop(&mut self) {
        self.cache.lock().training = false;
        self.cache.changed.notify_all();
    }
}

/// The stored-field dictionary of one shard, created once and replaced on drift.
#[derive(Default)]
pub struct StoredDictCache {
    state: Mutex<CacheState>,
    changed: Condvar,
}

impl StoredDictCache {
    /// Creates an empty cache.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn lock(&self) -> MutexGuard<'_, CacheState> {
        self.state.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// Returns the current dictionary, or the right to train one.
    ///
    /// While no dictionary exists and another flush trains, waits up to five seconds and
    /// then returns [`DictLease::Private`]. While a replacement is being trained the previous
    /// dictionary keeps being used.
    pub fn acquire(&self) -> DictLease<'_> {
        let deadline = Instant::now() + TRAINING_WAIT;
        let mut state = self.lock();
        loop {
            if let Some(current) = &state.current {
                if state.retrain && !state.training {
                    state.training = true;
                    return DictLease::Train(TrainTicket { cache: self });
                }
                return DictLease::Shared(Arc::clone(current));
            }
            if !state.training {
                state.training = true;
                return DictLease::Train(TrainTicket { cache: self });
            }
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return DictLease::Private;
            }
            state = self
                .changed
                .wait_timeout(state, left)
                .unwrap_or_else(|p| p.into_inner())
                .0;
        }
    }

    /// Reports the outcome of a flush that compressed `raw_bytes` into `compressed_bytes`
    /// blocks with `dict`; a ratio clearly worse than the reference makes the next flush train
    /// a new dictionary.
    pub fn report(&self, dict: &Arc<SharedStoredDict>, raw_bytes: u64, compressed_bytes: u64) {
        if raw_bytes < MIN_RATIO_RAW_BYTES {
            return;
        }
        let ratio = compressed_bytes as f64 / raw_bytes as f64;
        if dict.observe(ratio) {
            let mut state = self.lock();
            if state
                .current
                .as_ref()
                .is_some_and(|current| Arc::ptr_eq(current, dict))
            {
                state.retrain = true;
            }
        }
    }

    /// Installs the dictionary of an existing segment's `STORED_FIELDS` section when the
    /// cache has none (after a restart); sections without a Zstd dictionary are ignored.
    pub fn seed_from_section(&self, section: &[u8]) {
        if self.lock().current.is_some() {
            return;
        }
        let Some(bytes) = section_zstd_dictionary(section) else {
            return;
        };
        let Ok(dict) = SharedStoredDict::new(
            bytes.to_vec(),
            StoredFieldsConfig::zstd_dict_flush().zstd_level,
        ) else {
            return;
        };
        let mut state = self.lock();
        if state.current.is_none() {
            state.current = Some(Arc::new(dict));
        }
    }

    /// Returns the current dictionary, if any.
    #[must_use]
    pub fn current(&self) -> Option<Arc<SharedStoredDict>> {
        self.lock().current.clone()
    }
}

impl std::fmt::Debug for StoredDictCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let state = self.lock();
        f.debug_struct("StoredDictCache")
            .field("current", &state.current)
            .field("training", &state.training)
            .field("retrain", &state.retrain)
            .finish()
    }
}

/// Returns the shared Zstd dictionary of a canonical `QSTF` section without verifying the
/// block data (the dictionary checksum is verified).
#[must_use]
pub fn section_zstd_dictionary(section: &[u8]) -> Option<&[u8]> {
    let header = StoredFieldsHeader::decode_slice(
        section.get(..STORED_FIELDS_HEADER_LEN)?,
        section.len() as u64,
    )
    .ok()?;
    if header.compression_codec().ok()? != StoredCompressionCodec::ZstdDict
        || header.block_count == 0
    {
        return None;
    }
    let start = usize::try_from(header.block_index_offset).ok()?;
    let arr: &[u8; BLOCK_INDEX_ENTRY_LEN] = section
        .get(start..start.checked_add(BLOCK_INDEX_ENTRY_LEN)?)?
        .try_into()
        .ok()?;
    let first = BlockIndexEntry::decode(arr);
    validate_zstd_dict_blob(section, header.data_offset, &[first]).ok()
}

/// Picks up to `total_bytes / chunk_bytes` slices of `chunk_bytes` spread evenly over all of
/// `data` (first and last chunk included).
#[must_use]
pub fn spread_samples(data: &[u8], total_bytes: usize, chunk_bytes: usize) -> Vec<&[u8]> {
    if data.is_empty() || chunk_bytes == 0 || total_bytes == 0 {
        return Vec::new();
    }
    if data.len() <= chunk_bytes {
        return vec![data];
    }
    let count = (total_bytes / chunk_bytes).clamp(1, data.len() / chunk_bytes);
    let last_start = data.len() - chunk_bytes;
    (0..count)
        .map(|i| {
            let start = if count == 1 {
                0
            } else {
                (i as u128 * last_start as u128 / (count as u128 - 1)) as usize
            };
            &data[start..start + chunk_bytes]
        })
        .collect()
}

/// Trains a dictionary of `config.zstd_dict_bytes` from samples spread over `data`.
///
/// Returns `None` when the data is too small or training fails.
#[must_use]
pub fn train_dictionary(data: &[u8], config: &StoredFieldsConfig) -> Option<Vec<u8>> {
    if data.len() < config.zstd_dict_min_raw_bytes {
        return None;
    }
    let samples = spread_samples(
        data,
        config.zstd_dict_training_bytes,
        crate::stored_fields::format::ZSTD_DICT_SAMPLE_CHUNK_BYTES,
    );
    zstd::dict::from_samples(&samples, config.zstd_dict_bytes)
        .ok()
        .filter(|dict| !dict.is_empty())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny_dict() -> Vec<u8> {
        let data: Vec<u8> = (0..200_000u32)
            .flat_map(|i| format!("{{\"k\":{},\"v\":\"value-{}\"}}", i % 50, i % 7).into_bytes())
            .collect();
        let samples = spread_samples(&data, 256 * 1024, 4096);
        zstd::dict::from_samples(&samples, 4096).expect("train")
    }

    #[test]
    fn spread_samples_covers_first_and_last_chunk() {
        let data: Vec<u8> = (0..100_000u32).map(|i| (i % 251) as u8).collect();
        let samples = spread_samples(&data, 40_000, 4_000);
        assert_eq!(samples.len(), 10);
        assert_eq!(samples[0], &data[..4_000]);
        assert_eq!(samples[9], &data[96_000..]);
        assert!(samples.iter().all(|s| s.len() == 4_000));
    }

    #[test]
    fn spread_samples_edge_cases() {
        assert!(spread_samples(&[], 10, 4).is_empty());
        assert!(spread_samples(&[1, 2, 3], 0, 4).is_empty());
        assert_eq!(spread_samples(&[1, 2, 3], 100, 4), vec![&[1u8, 2, 3][..]]);
        let data = [7u8; 10];
        assert_eq!(spread_samples(&data, 4, 4).len(), 1);
        assert_eq!(spread_samples(&data, 100, 4).len(), 2);
    }

    #[test]
    fn first_acquire_trains_and_later_acquires_share() {
        let cache = StoredDictCache::new();
        let ticket = match cache.acquire() {
            DictLease::Train(ticket) => ticket,
            _ => panic!("first acquire must train"),
        };
        let dict = Arc::new(SharedStoredDict::new(tiny_dict(), 1).expect("dict"));
        ticket.publish(Arc::clone(&dict));
        match cache.acquire() {
            DictLease::Shared(got) => assert!(Arc::ptr_eq(&got, &dict)),
            _ => panic!("later acquire must share"),
        }
    }

    #[test]
    fn dropped_ticket_lets_another_flush_train() {
        let cache = StoredDictCache::new();
        let DictLease::Train(ticket) = cache.acquire() else {
            panic!("first acquire must train");
        };
        drop(ticket);
        assert!(matches!(cache.acquire(), DictLease::Train(_)));
    }

    #[test]
    fn drift_requests_one_retrain_and_keeps_serving_the_old_dictionary() {
        let cache = StoredDictCache::new();
        let DictLease::Train(ticket) = cache.acquire() else {
            panic!("train");
        };
        let old = Arc::new(SharedStoredDict::new(tiny_dict(), 1).expect("dict"));
        ticket.publish(Arc::clone(&old));
        let raw = 1_000_000;
        cache.report(&old, raw, 100_000);
        assert_eq!(old.reference_ratio(), Some(0.1));
        cache.report(&old, raw, 120_000);
        assert!(matches!(cache.acquire(), DictLease::Shared(_)));
        cache.report(&old, raw, 140_000);
        let DictLease::Train(ticket) = cache.acquire() else {
            panic!("drift must trigger training");
        };
        match cache.acquire() {
            DictLease::Shared(got) => assert!(Arc::ptr_eq(&got, &old)),
            _ => panic!("old dictionary stays in use while training"),
        }
        let new = Arc::new(SharedStoredDict::new(tiny_dict(), 1).expect("dict"));
        ticket.publish(Arc::clone(&new));
        // A late report for the replaced dictionary does not request another retrain.
        cache.report(&old, raw, 900_000);
        match cache.acquire() {
            DictLease::Shared(got) => assert!(Arc::ptr_eq(&got, &new)),
            _ => panic!("new dictionary expected"),
        }
    }

    #[test]
    fn tiny_segments_do_not_judge_the_dictionary() {
        let cache = StoredDictCache::new();
        let DictLease::Train(ticket) = cache.acquire() else {
            panic!("train");
        };
        let dict = Arc::new(SharedStoredDict::new(tiny_dict(), 1).expect("dict"));
        ticket.publish(Arc::clone(&dict));
        cache.report(&dict, 1_000, 900);
        assert_eq!(dict.reference_ratio(), None);
    }

    #[test]
    fn empty_dictionary_is_rejected() {
        assert!(SharedStoredDict::new(Vec::new(), 1).is_err());
    }
}
