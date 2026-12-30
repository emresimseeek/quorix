//! Pure-Rust safe HyperLogLog++ (`cardinality`) aggregation.
//!
//! Features:
//! - **Exact sparse mode:** stores a sorted, deduplicated `Vec<u64>` of 64-bit hashes up to
//!   `precision_threshold` (`1..=40_000`, default `3_000`), returning 100% exact distinct counts
//!   whenever cardinality `<= precision_threshold`.
//! - **Automatic sparse-to-dense promotion:** promotes seamlessly into `m = 2^p` dense registers
//!   (`p ∈ 4..=16`) using standard HLL++ register updates and linear counting for small ranges.
//! - **Segment-local ordinal deduplication fast-path:** for sorted keyword Doc Values, records
//!   seen local ordinals in a compact bitset (or hash set under active DLS) and decodes/hashes
//!   each distinct ordinal term **at most once per segment**.
//! - **Associative `ShardReduce` merge:** supports sparse+sparse, sparse+dense, dense+sparse,
//!   and dense+dense merging across segments and shards.

use hashbrown::HashSet;
use quorix_common::{QuorixResult, SecurityContext};
use quorix_index::{ColumnKind, ScopedDocValues, SegmentReader};
use quorix_query::{MICRO_BATCH_DOCS, MICRO_BATCH_WORDS, SelectionMask};

use crate::ast::{
    CardinalitySpec, MAX_CARDINALITY_PRECISION_THRESHOLD, MIN_CARDINALITY_PRECISION_THRESHOLD,
    MetricResult, TermsMissing,
};
use crate::partial::MetricState;
use crate::traits::{AggMemoryTracker, MetricAccumulator};

/// Minimum HLL++ register precision (`m = 16`).
pub const HLL_MIN_PRECISION: u8 = 4;

/// Maximum HLL++ register precision (`m = 65_536`).
pub const HLL_MAX_PRECISION: u8 = 16;

/// Maps a `precision_threshold` (`1..=40_000`) to HLL++ precision `p ∈ 4..=16`.
///
/// Chooses `ceil(log2(precision_threshold))` clamped to `4..=16`, guaranteeing
/// `2^p >= precision_threshold` whenever `precision_threshold <= 32_768`.
#[must_use]
pub fn precision_for_threshold(threshold: usize) -> u8 {
    let clamped = threshold.clamp(
        MIN_CARDINALITY_PRECISION_THRESHOLD,
        MAX_CARDINALITY_PRECISION_THRESHOLD,
    );
    let p = (usize::BITS - (clamped - 1).leading_zeros()) as u8;
    p.clamp(HLL_MIN_PRECISION, HLL_MAX_PRECISION)
}

/// Computes a fast, high-avalanche 64-bit hash (MurmurHash3_x64_128 `h1` half) in pure safe Rust.
#[must_use]
pub fn hash64(data: &[u8]) -> u64 {
    const C1: u64 = 0x87c3_7b91_1142_53d5;
    const C2: u64 = 0x4cf5_ad43_2745_937f;

    let mut h1 = 0_u64;
    let mut h2 = 0_u64;

    let (chunks, tail) = data.as_chunks::<16>();
    for chunk in chunks {
        let mut k1 = u64::from_le_bytes([
            chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
        ]);
        let mut k2 = u64::from_le_bytes([
            chunk[8], chunk[9], chunk[10], chunk[11], chunk[12], chunk[13], chunk[14], chunk[15],
        ]);

        k1 = k1.wrapping_mul(C1).rotate_left(31).wrapping_mul(C2);
        h1 ^= k1;
        h1 = h1.rotate_left(27).wrapping_add(h2);
        h1 = h1.wrapping_mul(5).wrapping_add(0x52dc_e729);

        k2 = k2.wrapping_mul(C2).rotate_left(33).wrapping_mul(C1);
        h2 ^= k2;
        h2 = h2.rotate_left(31).wrapping_add(h1);
        h2 = h2.wrapping_mul(5).wrapping_add(0x3849_5ab5);
    }

    let mut k1 = 0_u64;
    let mut k2 = 0_u64;
    for (i, &b) in tail.iter().enumerate() {
        if i < 8 {
            k1 |= u64::from(b) << (i * 8);
        } else {
            k2 |= u64::from(b) << ((i - 8) * 8);
        }
    }
    if tail.len() > 8 {
        k2 = k2.wrapping_mul(C2).rotate_left(33).wrapping_mul(C1);
        h2 ^= k2;
    }
    if !tail.is_empty() {
        k1 = k1.wrapping_mul(C1).rotate_left(31).wrapping_mul(C2);
        h1 ^= k1;
    }

    let len = data.len() as u64;
    h1 ^= len;
    h2 ^= len;

    h1 = h1.wrapping_add(h2);
    h2 = h2.wrapping_add(h1);

    h1 = fmix64(h1);
    h2 = fmix64(h2);

    h1 = h1.wrapping_add(h2);
    h1
}

#[inline]
const fn fmix64(mut k: u64) -> u64 {
    k ^= k >> 33;
    k = k.wrapping_mul(0xff51_afd7_ed55_8ccd);
    k ^= k >> 33;
    k = k.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    k ^ (k >> 33)
}

#[inline]
pub(crate) fn hash_missing(missing: &TermsMissing) -> u64 {
    match missing {
        TermsMissing::String(s) => hash64(s.as_bytes()),
        TermsMissing::Integer(v) => hash64(&v.to_le_bytes()),
        TermsMissing::Float(v) => hash64(&v.to_bits().to_le_bytes()),
        TermsMissing::Bool(v) => hash64(&[u8::from(*v)]),
    }
}

/// Computes `(register_index, rho)` for a 64-bit hash at precision `p ∈ 4..=16`.
#[inline]
const fn register_and_rho(hash: u64, precision: u8) -> (usize, u8) {
    let shift = 64 - precision as u32;
    let index = (hash >> shift) as usize;
    let w = hash << (precision as u32);
    let rho = if w == 0 {
        (shift + 1) as u8
    } else {
        (w.leading_zeros() + 1) as u8
    };
    (index, rho)
}

/// Returns the HLL bias correction constant `alpha_m` for `m = 2^p` registers.
#[inline]
fn alpha_m(m: usize) -> f64 {
    match m {
        16 => 0.673,
        32 => 0.697,
        64 => 0.709,
        _ => 0.7213 / (1.0 + 1.079 / (m as f64)),
    }
}

/// Internal HLL++ storage transitioning from exact sorted hash set to dense `2^p` registers.
#[derive(Debug, Clone)]
enum HllStorage {
    /// Unsorted/sorted buffer of 64-bit hashes; compacted into a sorted deduplicated set
    /// before promotion, merging, or estimation.
    Sparse { hashes: Vec<u64>, sorted: bool },
    /// Dense array of `m = 2^p` 8-bit registers holding max `rho` per bucket.
    Dense(Vec<u8>),
}

/// Pure-Rust HyperLogLog++ cardinality estimator with exact sparse mode up to
/// `precision_threshold`.
#[derive(Debug, Clone)]
pub struct HllPlusPlus {
    precision: u8,
    precision_threshold: usize,
    storage: HllStorage,
}

impl HllPlusPlus {
    /// Creates a new empty [`HllPlusPlus`] configured with `precision_threshold`
    /// (clamped to `1..=40_000`).
    #[must_use]
    pub fn new(precision_threshold: usize) -> Self {
        let clamped = precision_threshold.clamp(
            MIN_CARDINALITY_PRECISION_THRESHOLD,
            MAX_CARDINALITY_PRECISION_THRESHOLD,
        );
        Self {
            precision: precision_for_threshold(clamped),
            precision_threshold: clamped,
            storage: HllStorage::Sparse {
                hashes: Vec::new(),
                sorted: true,
            },
        }
    }

    /// Returns the HLL++ precision `p ∈ 4..=16`.
    #[must_use]
    pub const fn precision(&self) -> u8 {
        self.precision
    }

    /// Returns the number of dense registers `m = 2^p`.
    #[must_use]
    pub const fn register_count(&self) -> usize {
        1_usize << self.precision
    }

    /// Returns `true` if this sketch is currently in exact sparse mode.
    #[must_use]
    pub const fn is_sparse(&self) -> bool {
        matches!(self.storage, HllStorage::Sparse { .. })
    }

    /// Returns `true` if this sketch has been promoted to dense register mode.
    #[must_use]
    pub const fn is_dense(&self) -> bool {
        matches!(self.storage, HllStorage::Dense(_))
    }

    /// Returns the configured exact sparse threshold.
    #[must_use]
    pub const fn precision_threshold(&self) -> usize {
        self.precision_threshold
    }

    /// Inserts raw bytes by hashing with [`hash64`].
    #[inline]
    pub fn insert_bytes(&mut self, data: &[u8]) {
        self.insert_hash(hash64(data));
    }

    /// Upper bound on additional heap bytes that the next [`Self::insert_hash`] call may allocate
    /// before it executes (for reserving against the request circuit breaker up front).
    #[must_use]
    pub(crate) fn next_insert_bytes(&self) -> u64 {
        match &self.storage {
            HllStorage::Dense(_) => 0,
            HllStorage::Sparse { hashes, .. } => {
                let vec_grow = if hashes.len() == hashes.capacity() {
                    let cur = hashes.capacity();
                    let next = cur.max(4).saturating_mul(2);
                    (next - cur).saturating_mul(core::mem::size_of::<u64>()) as u64
                } else {
                    0
                };
                let compact_limit = self.precision_threshold.saturating_mul(2).max(64);
                let promote_grow = if hashes.len().saturating_add(1) >= compact_limit {
                    1_u64 << self.precision
                } else {
                    0
                };
                vec_grow.saturating_add(promote_grow)
            }
        }
    }

    /// Inserts a precomputed 64-bit hash into the sketch.
    #[inline]
    pub fn insert_hash(&mut self, hash: u64) {
        match &mut self.storage {
            HllStorage::Sparse { hashes, sorted } => {
                hashes.push(hash);
                *sorted = false;
                let compact_limit = self.precision_threshold.saturating_mul(2).max(64);
                if hashes.len() >= compact_limit {
                    self.compact_sparse_and_maybe_promote();
                }
            }
            HllStorage::Dense(regs) => {
                let (idx, rho) = register_and_rho(hash, self.precision);
                if rho > regs[idx] {
                    regs[idx] = rho;
                }
            }
        }
    }

    /// Sorts and deduplicates sparse hashes; promotes to dense registers if unique count exceeds
    /// `precision_threshold`.
    pub fn compact_sparse_and_maybe_promote(&mut self) {
        let should_promote = match &mut self.storage {
            HllStorage::Sparse { hashes, sorted } => {
                if !*sorted {
                    hashes.sort_unstable();
                    hashes.dedup();
                    *sorted = true;
                }
                hashes.len() > self.precision_threshold
            }
            HllStorage::Dense(_) => false,
        };
        if should_promote {
            self.promote_to_dense();
        }
    }

    /// Forces promotion from sparse mode to dense `2^p` register mode.
    pub fn promote_to_dense(&mut self) {
        let m = self.register_count();
        let precision = self.precision;
        if let HllStorage::Sparse { hashes, .. } = &mut self.storage {
            let mut regs = vec![0_u8; m];
            for &h in hashes.iter() {
                let (idx, rho) = register_and_rho(h, precision);
                if rho > regs[idx] {
                    regs[idx] = rho;
                }
            }
            self.storage = HllStorage::Dense(regs);
        }
    }

    /// The hashes of a sparse sketch in ascending order, or the registers of a dense one.
    pub(crate) fn into_state(mut self) -> MetricState {
        self.compact_sparse_and_maybe_promote();
        match self.storage {
            HllStorage::Sparse { hashes, .. } => MetricState::Hashes(hashes),
            HllStorage::Dense(registers) => MetricState::Registers(registers),
        }
    }

    /// Merges what [`Self::into_state`] gave for a sketch of the same threshold; `None` when the
    /// state is not one of such a sketch.
    pub(crate) fn merge_state(&mut self, state: MetricState) -> Option<()> {
        let storage = match state {
            MetricState::Hashes(hashes) => HllStorage::Sparse {
                hashes,
                sorted: false,
            },
            MetricState::Registers(registers) => {
                let highest = 64 - self.precision + 1;
                if registers.len() != self.register_count()
                    || registers.iter().any(|&r| r > highest)
                {
                    return None;
                }
                HllStorage::Dense(registers)
            }
            _ => return None,
        };
        self.merge(&Self {
            precision: self.precision,
            precision_threshold: self.precision_threshold,
            storage,
        });
        Some(())
    }

    /// Merges another [`HllPlusPlus`] sketch into `self` associatively.
    pub fn merge(&mut self, other: &Self) {
        match (&mut self.storage, &other.storage) {
            (
                HllStorage::Sparse { hashes, sorted },
                HllStorage::Sparse {
                    hashes: other_hashes,
                    ..
                },
            ) => {
                if other_hashes.is_empty() {
                    return;
                }
                hashes.extend_from_slice(other_hashes);
                *sorted = false;
                self.compact_sparse_and_maybe_promote();
            }
            (HllStorage::Sparse { .. }, HllStorage::Dense(other_regs)) => {
                self.promote_to_dense();
                if let HllStorage::Dense(regs) = &mut self.storage {
                    merge_dense_registers(regs, self.precision, other_regs, other.precision);
                }
            }
            (
                HllStorage::Dense(regs),
                HllStorage::Sparse {
                    hashes: other_hashes,
                    ..
                },
            ) => {
                for &h in other_hashes {
                    let (idx, rho) = register_and_rho(h, self.precision);
                    if rho > regs[idx] {
                        regs[idx] = rho;
                    }
                }
            }
            (HllStorage::Dense(regs), HllStorage::Dense(other_regs)) => {
                merge_dense_registers(regs, self.precision, other_regs, other.precision);
            }
        }
    }

    /// Estimates the distinct count.
    ///
    /// Returns an exact count when still in sparse mode (`unique <= precision_threshold`).
    #[must_use]
    pub fn estimate(&self) -> u64 {
        match &self.storage {
            HllStorage::Sparse { hashes, sorted } => {
                if hashes.is_empty() {
                    return 0;
                }
                if *sorted {
                    if hashes.len() <= self.precision_threshold {
                        return hashes.len() as u64;
                    }
                    return estimate_from_hashes_dense(hashes, self.precision);
                }
                let mut copy = hashes.clone();
                copy.sort_unstable();
                copy.dedup();
                if copy.len() <= self.precision_threshold {
                    copy.len() as u64
                } else {
                    estimate_from_hashes_dense(&copy, self.precision)
                }
            }
            HllStorage::Dense(regs) => estimate_dense(regs),
        }
    }

    /// Finalizes sparse storage (sorting/deduping and promoting if over threshold) and returns
    /// the estimate without cloning.
    pub fn finalize_estimate(&mut self) -> u64 {
        self.compact_sparse_and_maybe_promote();
        match &self.storage {
            HllStorage::Sparse { hashes, .. } => hashes.len() as u64,
            HllStorage::Dense(regs) => estimate_dense(regs),
        }
    }

    /// Returns the estimated heap footprint of this sketch in bytes.
    #[must_use]
    pub fn estimated_bytes(&self) -> u64 {
        let base = core::mem::size_of::<Self>() as u64;
        let heap = match &self.storage {
            HllStorage::Sparse { hashes, .. } => {
                (hashes
                    .capacity()
                    .saturating_mul(core::mem::size_of::<u64>())) as u64
            }
            HllStorage::Dense(regs) => regs.capacity() as u64,
        };
        base.saturating_add(heap)
    }
}

fn merge_dense_registers(dst: &mut [u8], dst_p: u8, src: &[u8], src_p: u8) {
    if dst_p == src_p && dst.len() == src.len() {
        for (d, &s) in dst.iter_mut().zip(src.iter()) {
            if s > *d {
                *d = s;
            }
        }
    } else if src_p > dst_p {
        let factor = 1_usize << (src_p - dst_p);
        for (i, d) in dst.iter_mut().enumerate() {
            let start = i * factor;
            let end = (start + factor).min(src.len());
            let mut max_r = *d;
            for &s in &src[start..end] {
                if s > max_r {
                    max_r = s;
                }
            }
            *d = max_r;
        }
    }
}

fn estimate_from_hashes_dense(hashes: &[u64], precision: u8) -> u64 {
    let m = 1_usize << precision;
    let mut regs = vec![0_u8; m];
    for &h in hashes {
        let (idx, rho) = register_and_rho(h, precision);
        if rho > regs[idx] {
            regs[idx] = rho;
        }
    }
    estimate_dense(&regs)
}

fn estimate_dense(regs: &[u8]) -> u64 {
    let m = regs.len();
    let mf = m as f64;
    let mut sum = 0.0_f64;
    let mut zeros = 0_usize;

    for &r in regs {
        if r == 0 {
            zeros += 1;
            sum += 1.0;
        } else {
            sum += f64::from_bits(((1023_i32 - i32::from(r)) as u64) << 52);
        }
    }

    let raw = alpha_m(m) * mf * mf / sum;

    // Small-range Linear Counting correction.
    let est = if raw <= 2.5 * mf && zeros > 0 {
        mf * (mf / (zeros as f64)).ln()
    } else {
        raw
    };

    if est <= 0.0 || !est.is_finite() {
        0
    } else {
        est.round() as u64
    }
}

/// Accumulator wrapper implementing [`MetricAccumulator`] for `cardinality`.
#[derive(Debug, Clone)]
pub struct CardinalityAccumulator {
    spec: CardinalitySpec,
    hll: HllPlusPlus,
    last_reserved_bytes: u64,
}

impl CardinalityAccumulator {
    /// Creates a new [`CardinalityAccumulator`].
    #[must_use]
    pub fn new(spec: CardinalitySpec) -> Self {
        let hll = HllPlusPlus::new(spec.precision_threshold);
        Self {
            spec,
            hll,
            last_reserved_bytes: 0,
        }
    }

    /// Returns a reference to the underlying [`HllPlusPlus`] sketch.
    #[must_use]
    pub const fn sketch(&self) -> &HllPlusPlus {
        &self.hll
    }

    /// Returns a reference to the [`CardinalitySpec`].
    #[must_use]
    pub const fn spec(&self) -> &CardinalitySpec {
        &self.spec
    }

    /// Charges any memory growth since the last reservation to `tracker`.
    pub fn account_growth(&mut self, tracker: &mut AggMemoryTracker<'_>) -> QuorixResult<()> {
        let cur = self.hll.estimated_bytes();
        if cur > self.last_reserved_bytes {
            let delta = cur - self.last_reserved_bytes;
            tracker.reserve(delta)?;
            self.last_reserved_bytes = cur;
        }
        Ok(())
    }

    /// Accumulates all active, live, and permitted documents in a single segment for this
    /// `cardinality` aggregation, using the segment-local ordinal deduplication fast-path for
    /// sorted keyword Doc Values.
    pub fn accumulate_segment(
        &mut self,
        seg_idx: usize,
        segment: &dyn SegmentReader,
        sec: &SecurityContext,
        tracker: &mut AggMemoryTracker<'_>,
        fill_mask: &mut dyn FnMut(usize, u32, &mut SelectionMask),
    ) -> QuorixResult<()> {
        let max_doc = segment.effective_live_docs(sec).max_doc();
        if max_doc == 0 {
            return Ok(());
        }

        let mut mask = SelectionMask::new_empty();
        // Fail-closed FLS: if field is denied or missing, only apply `missing` once if any doc is active.
        let dv_opt = segment
            .field_id_by_name(&self.spec.field, sec)
            .and_then(|fid| segment.agg_doc_values(fid, sec));
        let Some(dv) = dv_opt else {
            if let Some(ref missing_val) = self.spec.missing {
                let mut base_doc = 0_u32;
                while base_doc < max_doc {
                    mask.clear_all();
                    fill_mask(seg_idx, base_doc, &mut mask);
                    let remaining = (max_doc - base_doc) as usize;
                    if remaining < MICRO_BATCH_DOCS {
                        mask.mask_tail(remaining);
                    }
                    if !mask.is_empty() {
                        let (_, active) = effective_mask_1024(segment, sec, base_doc, &mask);
                        if active > 0 {
                            self.hll.insert_hash(hash_missing(missing_val));
                            self.account_growth(tracker)?;
                            break;
                        }
                    }
                    let Some(next) = base_doc.checked_add(MICRO_BATCH_DOCS as u32) else {
                        break;
                    };
                    base_doc = next;
                }
            }
            return Ok(());
        };

        let mut saw_missing = false;
        if dv.column_kind() == ColumnKind::SortedKeyword {
            self.accumulate_keyword_segment(
                seg_idx,
                segment,
                &dv,
                sec,
                max_doc,
                &mut mask,
                fill_mask,
                &mut saw_missing,
                tracker,
            )?;
        } else {
            self.accumulate_non_keyword_segment(
                seg_idx,
                segment,
                &dv,
                sec,
                max_doc,
                &mut mask,
                fill_mask,
                &mut saw_missing,
                tracker,
            )?;
        }

        if saw_missing && let Some(ref missing_val) = self.spec.missing {
            self.hll.insert_hash(hash_missing(missing_val));
        }
        self.hll.compact_sparse_and_maybe_promote();
        self.account_growth(tracker)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn accumulate_keyword_segment(
        &mut self,
        seg_idx: usize,
        segment: &dyn SegmentReader,
        dv: &ScopedDocValues<'_>,
        sec: &SecurityContext,
        max_doc: u32,
        mask: &mut SelectionMask,
        fill_mask: &mut dyn FnMut(usize, u32, &mut SelectionMask),
        saw_missing: &mut bool,
        tracker: &mut AggMemoryTracker<'_>,
    ) -> QuorixResult<()> {
        let track_missing = self.spec.missing.is_some();
        let mut term_buf = Vec::new();

        if let Some(term_count) = dv.term_count()? {
            // Fast-path: dense bitset tracking seen local ordinals so each term is decoded &
            // hashed ONCE per segment.
            let num_words = (term_count as usize).div_ceil(64);
            let bitset_bytes = (num_words.saturating_mul(8)) as u64;
            tracker.reserve(bitset_bytes)?;
            let mut seen_ords = vec![0_u64; num_words];

            let mut base_doc = 0_u32;
            while base_doc < max_doc {
                mask.clear_all();
                fill_mask(seg_idx, base_doc, mask);
                let remaining = (max_doc - base_doc) as usize;
                if remaining < MICRO_BATCH_DOCS {
                    mask.mask_tail(remaining);
                }
                if !mask.is_empty() {
                    let (eff_mask, active) = effective_mask_1024(segment, sec, base_doc, mask);
                    if active > 0 {
                        let mut present_mask = [0_u64; MICRO_BATCH_WORDS];
                        dv.for_each_batch_1024_ordinals(base_doc, &eff_mask, |doc_id, ord| {
                            let idx = ord as usize;
                            let w = idx >> 6;
                            if w < seen_ords.len() {
                                seen_ords[w] |= 1_u64 << (idx & 63);
                            }
                            if track_missing {
                                let rel = (doc_id - base_doc) as usize;
                                present_mask[rel >> 6] |= 1_u64 << (rel & 63);
                            }
                        })?;
                        if track_missing && !*saw_missing && has_missing(&eff_mask, &present_mask) {
                            *saw_missing = true;
                        }
                    }
                }
                let Some(next) = base_doc.checked_add(MICRO_BATCH_DOCS as u32) else {
                    break;
                };
                base_doc = next;
            }

            // Decode and hash each seen ordinal ONCE.
            for (word_idx, &w_bits) in seen_ords.iter().enumerate() {
                let mut w = w_bits;
                let base_ord = (word_idx as u32) << 6;
                while w != 0 {
                    let bit = w.trailing_zeros();
                    let ord = base_ord + bit;
                    if ord < term_count && dv.decode_ord_into(ord, &mut term_buf)? {
                        self.hll.insert_bytes(&term_buf);
                    }
                    w &= w - 1;
                }
                self.account_growth(tracker)?;
            }
        } else {
            // DLS is active: never query term_count(); deduplicate seen ordinals via HashSet.
            let mut seen_ords: HashSet<u32> = HashSet::new();
            let mut base_doc = 0_u32;
            while base_doc < max_doc {
                mask.clear_all();
                fill_mask(seg_idx, base_doc, mask);
                let remaining = (max_doc - base_doc) as usize;
                if remaining < MICRO_BATCH_DOCS {
                    mask.mask_tail(remaining);
                }
                if !mask.is_empty() {
                    let (eff_mask, active) = effective_mask_1024(segment, sec, base_doc, mask);
                    if active > 0 {
                        let mut present_mask = [0_u64; MICRO_BATCH_WORDS];
                        dv.for_each_batch_1024_ordinals(base_doc, &eff_mask, |doc_id, ord| {
                            if seen_ords.insert(ord)
                                && let Ok(true) = dv.decode_ord_into(ord, &mut term_buf)
                            {
                                self.hll.insert_bytes(&term_buf);
                            }
                            if track_missing {
                                let rel = (doc_id - base_doc) as usize;
                                present_mask[rel >> 6] |= 1_u64 << (rel & 63);
                            }
                        })?;
                        if track_missing && !*saw_missing && has_missing(&eff_mask, &present_mask) {
                            *saw_missing = true;
                        }
                        self.account_growth(tracker)?;
                    }
                }
                let Some(next) = base_doc.checked_add(MICRO_BATCH_DOCS as u32) else {
                    break;
                };
                base_doc = next;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn accumulate_non_keyword_segment(
        &mut self,
        seg_idx: usize,
        segment: &dyn SegmentReader,
        dv: &ScopedDocValues<'_>,
        sec: &SecurityContext,
        max_doc: u32,
        mask: &mut SelectionMask,
        fill_mask: &mut dyn FnMut(usize, u32, &mut SelectionMask),
        saw_missing: &mut bool,
        tracker: &mut AggMemoryTracker<'_>,
    ) -> QuorixResult<()> {
        let track_missing = self.spec.missing.is_some();
        let col_kind = dv.column_kind();
        let mut base_doc = 0_u32;
        while base_doc < max_doc {
            mask.clear_all();
            fill_mask(seg_idx, base_doc, mask);
            let remaining = (max_doc - base_doc) as usize;
            if remaining < MICRO_BATCH_DOCS {
                mask.mask_tail(remaining);
            }
            if !mask.is_empty() {
                let (eff_mask, active) = effective_mask_1024(segment, sec, base_doc, mask);
                if active > 0 {
                    let mut present_mask = [0_u64; MICRO_BATCH_WORDS];
                    match col_kind {
                        ColumnKind::NumericI64 | ColumnKind::DateMillis => {
                            dv.for_each_batch_1024_i64(base_doc, &eff_mask, |doc_id, vals| {
                                if track_missing {
                                    let rel = (doc_id - base_doc) as usize;
                                    present_mask[rel >> 6] |= 1_u64 << (rel & 63);
                                }
                                for &v in vals {
                                    self.hll.insert_bytes(&v.to_le_bytes());
                                }
                            })?;
                        }
                        ColumnKind::NumericU64 => {
                            dv.for_each_batch_1024_u64(base_doc, &eff_mask, |doc_id, vals| {
                                if track_missing {
                                    let rel = (doc_id - base_doc) as usize;
                                    present_mask[rel >> 6] |= 1_u64 << (rel & 63);
                                }
                                // `unsigned_long` values are distinguished at double precision.
                                for &v in vals {
                                    self.hll.insert_bytes(&(v as f64).to_bits().to_le_bytes());
                                }
                            })?;
                        }
                        ColumnKind::NumericF64 => {
                            dv.for_each_batch_1024_f64(base_doc, &eff_mask, |doc_id, vals| {
                                if track_missing {
                                    let rel = (doc_id - base_doc) as usize;
                                    present_mask[rel >> 6] |= 1_u64 << (rel & 63);
                                }
                                for &v in vals {
                                    self.hll.insert_bytes(&v.to_bits().to_le_bytes());
                                }
                            })?;
                        }
                        ColumnKind::Boolean => {
                            dv.for_each_batch_1024_bool(base_doc, &eff_mask, |doc_id, vals| {
                                if track_missing {
                                    let rel = (doc_id - base_doc) as usize;
                                    present_mask[rel >> 6] |= 1_u64 << (rel & 63);
                                }
                                for &v in vals {
                                    self.hll.insert_bytes(&[u8::from(v)]);
                                }
                            })?;
                        }
                        ColumnKind::SortedKeyword => {}
                    }
                    if track_missing && !*saw_missing && has_missing(&eff_mask, &present_mask) {
                        *saw_missing = true;
                    }
                    self.account_growth(tracker)?;
                }
            }
            let Some(next) = base_doc.checked_add(MICRO_BATCH_DOCS as u32) else {
                break;
            };
            base_doc = next;
        }
        Ok(())
    }
}

impl MetricAccumulator for CardinalityAccumulator {
    type Output = MetricResult;

    fn merge(&mut self, other: &Self) {
        self.hll.merge(&other.hll);
    }

    fn finalize(&self) -> Self::Output {
        MetricResult::Cardinality {
            value: self.hll.estimate(),
        }
    }

    fn estimated_bytes(&self) -> u64 {
        self.hll.estimated_bytes()
    }
}

#[inline]
fn effective_mask_1024(
    segment: &dyn SegmentReader,
    sec: &SecurityContext,
    base_doc: u32,
    caller_mask: &SelectionMask,
) -> ([u64; MICRO_BATCH_WORDS], u32) {
    let live = segment.effective_live_docs(sec);
    let mut eff = [0_u64; MICRO_BATCH_WORDS];
    if live.fill_selection_mask_1024(base_doc, &mut eff) == 0 {
        return ([0_u64; MICRO_BATCH_WORDS], 0);
    }
    let mut active = 0_u32;
    for (dst, &src) in eff.iter_mut().zip(caller_mask.as_words().iter()) {
        *dst &= src;
        active += dst.count_ones();
    }
    (eff, active)
}

#[inline]
fn has_missing(
    eff_mask: &[u64; MICRO_BATCH_WORDS],
    present_mask: &[u64; MICRO_BATCH_WORDS],
) -> bool {
    eff_mask
        .iter()
        .zip(present_mask.iter())
        .any(|(&e, &p)| (e & !p) != 0)
}
