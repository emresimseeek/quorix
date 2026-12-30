//! Pure-Rust safe T-Digest and HDR Histogram (`percentiles` / `percentile_ranks`) aggregations
//!.
//!
//! - **Merging `TDigest`:** uses the `k_1` scale function (`arcsin`), configurable `compression`
//!   (default `100.0`), deterministic centroid merging, linear interpolation, exact `min`/`max`
//!   clamping, and associative `merge`.
//! - **`HdrHistogram`:** configurable `number_of_significant_value_digits` (`1..=5`, default `3`)
//!   with sparse logarithmic exponent/sub-bucket indexing over IEEE-754 `f64` (supporting
//!   non-negative, negative, fractional, and huge finite values without scaling overflow) and
//!   associative `merge`.

use std::collections::BTreeMap;
use std::collections::btree_map::Entry;

use quorix_common::{QuorixError, QuorixResult, SecurityContext};
use quorix_index::{ColumnKind, ScopedDocValues, SegmentReader};
use quorix_query::{MICRO_BATCH_DOCS, MICRO_BATCH_WORDS, SelectionMask};

use crate::ast::{
    MAX_HDR_SIGNIFICANT_DIGITS, MIN_HDR_SIGNIFICANT_DIGITS, MetricResult, PercentileBucket,
    PercentileMethod, PercentileRanksSpec, PercentilesResult, PercentilesSpec,
    format_percentile_key,
};
use crate::traits::{AggMemoryTracker, MetricAccumulator};

pub use crate::tdigest::{Centroid, TDigest};

/// Median absolute deviation as OpenSearch computes it: a digest of the values, then a digest
/// of the distances of its centroids to the approximate median.
#[cfg(test)]
pub(crate) fn median_absolute_deviation(values: &[f64], compression: f64) -> Option<f64> {
    let mut shard = TDigest::new(compression);
    for &v in values {
        shard.push(v);
    }
    digest_absolute_deviation(&mut shard, compression)
}

/// [`median_absolute_deviation`] of the values in a digest.
pub(crate) fn digest_absolute_deviation(shard: &mut TDigest, compression: f64) -> Option<f64> {
    if shard.is_empty() {
        return None;
    }
    // The value is computed once, from the shard digest itself; a single shard is not merged
    // again.
    let median = shard.quantile(50.0)?;
    let mut deviations = TDigest::new(compression);
    for c in shard.centroids() {
        let deviation = (median - c.mean).abs();
        // Whole counts only: a centroid weight is an integral observation count.
        for _ in 0..(c.weight as u64) {
            deviations.push(deviation);
        }
    }
    deviations.quantile(50.0)
}

/// The deviation from the median in a digest merged from several shards. A centroid counts with
/// its weight in one step: the weights come from other nodes and must not decide how long this
/// runs.
pub(crate) fn merged_absolute_deviation(mut merged: TDigest, compression: f64) -> Option<f64> {
    let median = merged.quantile(50.0)?;
    let (deviations, weights) = merged
        .centroids()
        .into_iter()
        .map(|c| ((median - c.mean).abs(), c.weight))
        .unzip();
    TDigest::from_centroids(deviations, weights, compression).quantile(50.0)
}

/// Computes the number of IEEE-754 mantissa sub-bucket bits for HDR `sig_digits ∈ 1..=5`.
#[must_use]
pub fn hdr_sub_bucket_bits(sig_digits: u8) -> u32 {
    let clamped = sig_digits.clamp(MIN_HDR_SIGNIFICANT_DIGITS, MAX_HDR_SIGNIFICANT_DIGITS);
    let largest_single_unit = 2_u64.saturating_mul(10_u64.saturating_pow(u32::from(clamped)));
    let mag = u64::BITS - (largest_single_unit - 1).leading_zeros();
    mag.saturating_sub(1).clamp(4, 17)
}

/// Pure-Rust sparse logarithmic HDR Histogram supporting positive, negative, zero, fractional,
/// and large finite `f64` values with `1..=5` significant value digits.
///
/// Buckets are keyed by IEEE-754 unbiased binary exponent (`i32`) and lazily allocated as
/// fixed-length arrays of `2^sub_bits` `u64` counters, guaranteeing zero overflow and relative
/// step error `<= 2^(-sub_bits)` (`< 0.1%` at default `sig_digits = 3`).
#[derive(Debug, Clone)]
pub struct HdrHistogram {
    sig_digits: u8,
    sub_bits: u32,
    sub_len: usize,
    /// Counts for strictly positive normal values keyed by IEEE-754 exponent (ascending).
    pos_octaves: BTreeMap<i32, Vec<u64>>,
    /// Counts for strictly negative normal values (stored by magnitude `|v|`) keyed by exponent.
    neg_octaves: BTreeMap<i32, Vec<u64>>,
    /// Exact count of zero (and subnormal values rounded to zero).
    zero_count: u64,
    total_count: u64,
    min: f64,
    max: f64,
}

impl HdrHistogram {
    /// Creates a new empty [`HdrHistogram`] with `sig_digits` clamped to `1..=5`.
    #[must_use]
    pub fn new(sig_digits: u8) -> Self {
        let clamped = sig_digits.clamp(MIN_HDR_SIGNIFICANT_DIGITS, MAX_HDR_SIGNIFICANT_DIGITS);
        let sub_bits = hdr_sub_bucket_bits(clamped);
        let sub_len = 1_usize << sub_bits;
        Self {
            sig_digits: clamped,
            sub_bits,
            sub_len,
            pos_octaves: BTreeMap::new(),
            neg_octaves: BTreeMap::new(),
            zero_count: 0,
            total_count: 0,
            min: f64::INFINITY,
            max: f64::NEG_INFINITY,
        }
    }

    /// Returns the configured `number_of_significant_value_digits`.
    #[must_use]
    pub const fn significant_digits(&self) -> u8 {
        self.sig_digits
    }

    /// Returns the total number of observations recorded.
    #[must_use]
    pub const fn count(&self) -> u64 {
        self.total_count
    }

    /// Returns `true` if no observations have been recorded.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.total_count == 0
    }

    /// Upper bound on additional heap bytes that the next [`Self::record`] call may allocate.
    #[must_use]
    pub(crate) fn next_record_bytes(&self, value: f64) -> u64 {
        if !value.is_finite() || value == 0.0 || value.is_subnormal() {
            return 0;
        }
        let (exp, _) = self.decompose(value.abs());
        let octaves = if value > 0.0 {
            &self.pos_octaves
        } else {
            &self.neg_octaves
        };
        if octaves.contains_key(&exp) {
            0
        } else {
            (self.sub_len.saturating_mul(8) + 64) as u64
        }
    }

    /// Records a single finite `f64` observation.
    #[inline]
    pub fn record(&mut self, value: f64) {
        if !value.is_finite() {
            return;
        }
        if value < self.min {
            self.min = value;
        }
        if value > self.max {
            self.max = value;
        }
        self.total_count = self.total_count.saturating_add(1);

        if value == 0.0 || value.is_subnormal() {
            self.zero_count = self.zero_count.saturating_add(1);
            return;
        }

        let abs_val = value.abs();
        let (exp, sub_idx) = self.decompose(abs_val);
        let octaves = if value > 0.0 {
            &mut self.pos_octaves
        } else {
            &mut self.neg_octaves
        };
        let sub = octaves
            .entry(exp)
            .or_insert_with(|| vec![0_u64; self.sub_len]);
        sub[sub_idx] = sub[sub_idx].saturating_add(1);
    }

    /// Decomposes a strictly positive normal `f64` into `(unbiased_exp, sub_bucket_idx)`.
    #[inline]
    const fn decompose(&self, abs_val: f64) -> (i32, usize) {
        let bits = abs_val.to_bits();
        let exp = ((bits >> 52) & 0x7ff) as i32 - 1023;
        let mant = bits & ((1_u64 << 52) - 1);
        let sub_idx = (mant >> (52 - self.sub_bits)) as usize;
        (exp, sub_idx)
    }

    /// Returns the lower bound magnitude represented by `(exp, sub_idx)`.
    #[inline]
    fn bucket_low(&self, exp: i32, sub_idx: usize) -> f64 {
        let biased = (exp + 1023) as u64;
        let mant = (sub_idx as u64) << (52 - self.sub_bits);
        f64::from_bits((biased << 52) | mant)
    }

    /// Returns the OpenSearch/HdrHistogram `highestEquivalentValue` magnitude for `(exp, sub_idx)`,
    /// anchored at the smallest non-zero exponent `min_exp` for that sign.
    #[inline]
    fn bucket_highest_equivalent(&self, exp: i32, sub_idx: usize, min_exp: i32) -> f64 {
        let lo = self.bucket_low(exp, sub_idx);
        let step = 2.0_f64.powi(exp - self.sub_bits as i32);
        let unit = 2.0_f64.powi(min_exp - self.sub_bits as i32);
        if unit < step { lo + (step - unit) } else { lo }
    }

    /// Returns the midpoint magnitude represented by `(exp, sub_idx)`.
    #[inline]
    fn bucket_mid(&self, exp: i32, sub_idx: usize) -> f64 {
        let lo = self.bucket_low(exp, sub_idx);
        lo * (1.0 + 0.5 / (self.sub_len as f64))
    }

    /// Merges another [`HdrHistogram`] into `self` associatively.
    pub fn merge(&mut self, other: &Self) {
        if other.total_count == 0 {
            return;
        }
        if other.min < self.min {
            self.min = other.min;
        }
        if other.max > self.max {
            self.max = other.max;
        }
        self.total_count = self.total_count.saturating_add(other.total_count);
        self.zero_count = self.zero_count.saturating_add(other.zero_count);

        if self.sub_bits == other.sub_bits {
            for (&exp, src) in &other.pos_octaves {
                let dst = self
                    .pos_octaves
                    .entry(exp)
                    .or_insert_with(|| vec![0_u64; self.sub_len]);
                for (d, &s) in dst.iter_mut().zip(src.iter()) {
                    *d = d.saturating_add(s);
                }
            }
            for (&exp, src) in &other.neg_octaves {
                let dst = self
                    .neg_octaves
                    .entry(exp)
                    .or_insert_with(|| vec![0_u64; self.sub_len]);
                for (d, &s) in dst.iter_mut().zip(src.iter()) {
                    *d = d.saturating_add(s);
                }
            }
        } else {
            // Re-bin cross-precision histograms using bucket midpoints.
            for (&exp, src) in &other.pos_octaves {
                for (sub_idx, &cnt) in src.iter().enumerate() {
                    if cnt > 0 {
                        let v = other.bucket_mid(exp, sub_idx);
                        let (e, s) = self.decompose(v);
                        let dst = self
                            .pos_octaves
                            .entry(e)
                            .or_insert_with(|| vec![0_u64; self.sub_len]);
                        dst[s] = dst[s].saturating_add(cnt);
                    }
                }
            }
            for (&exp, src) in &other.neg_octaves {
                for (sub_idx, &cnt) in src.iter().enumerate() {
                    if cnt > 0 {
                        let v = other.bucket_mid(exp, sub_idx);
                        let (e, s) = self.decompose(v);
                        let dst = self
                            .neg_octaves
                            .entry(e)
                            .or_insert_with(|| vec![0_u64; self.sub_len]);
                        dst[s] = dst[s].saturating_add(cnt);
                    }
                }
            }
        }
    }

    /// Computes the value at percentile `p ∈ 0.0..=100.0`, returning `None` if empty.
    #[must_use]
    pub fn quantile(&self, p: f64) -> Option<f64> {
        if self.total_count == 0 {
            return None;
        }
        let q = (p / 100.0).clamp(0.0, 1.0);
        if q == 0.0 {
            return Some(self.min);
        }
        if q == 1.0 {
            return Some(self.max);
        }

        let target = (q * (self.total_count as f64)).ceil().max(1.0) as u64;
        let mut seen = 0_u64;

        // 1. Negative values (largest magnitude -> smallest magnitude = ascending numeric order).
        if let Some(&min_neg_exp) = self.neg_octaves.keys().next() {
            for (&exp, sub) in self.neg_octaves.iter().rev() {
                for (sub_idx, &cnt) in sub.iter().enumerate().rev() {
                    if cnt == 0 {
                        continue;
                    }
                    seen = seen.saturating_add(cnt);
                    if seen >= target {
                        let v = -self.bucket_highest_equivalent(exp, sub_idx, min_neg_exp);
                        return Some(v);
                    }
                }
            }
        }

        // 2. Zeros.
        if self.zero_count > 0 {
            seen = seen.saturating_add(self.zero_count);
            if seen >= target {
                return Some(0.0_f64.clamp(self.min, self.max));
            }
        }

        // 3. Positive values (ascending exponent & sub-bucket).
        if let Some(&min_pos_exp) = self.pos_octaves.keys().next() {
            for (&exp, sub) in &self.pos_octaves {
                for (sub_idx, &cnt) in sub.iter().enumerate() {
                    if cnt == 0 {
                        continue;
                    }
                    seen = seen.saturating_add(cnt);
                    if seen >= target {
                        return Some(self.bucket_highest_equivalent(exp, sub_idx, min_pos_exp));
                    }
                }
            }
        }

        Some(self.max)
    }

    /// Computes the cumulative percentile rank (`0.0..=100.0`) of `value`, returning `None` if
    /// empty.
    #[must_use]
    pub fn cdf_percent(&self, value: f64) -> Option<f64> {
        if self.total_count == 0 {
            return None;
        }
        if value < self.min {
            return Some(0.0);
        }
        if value >= self.max {
            return Some(100.0);
        }

        let mut below = 0_u64;

        if value < 0.0 && !value.is_subnormal() {
            let (t_exp, t_sub) = self.decompose(value.abs());
            for (&exp, sub) in self.neg_octaves.iter().rev() {
                if exp > t_exp {
                    below = below.saturating_add(sub.iter().sum::<u64>());
                } else if exp == t_exp {
                    for &cnt in &sub[(t_sub + 1)..] {
                        below = below.saturating_add(cnt);
                    }
                    // Include the full matching bucket to match HDR getPercentileAtOrBelowValue.
                    below = below.saturating_add(sub[t_sub]);
                    break;
                } else {
                    break;
                }
            }
            return Some((100.0 * (below as f64) / (self.total_count as f64)).clamp(0.0, 100.0));
        }

        // All negatives are below any value >= 0.
        for sub in self.neg_octaves.values() {
            below = below.saturating_add(sub.iter().sum::<u64>());
        }
        below = below.saturating_add(self.zero_count);

        if value == 0.0 || value.is_subnormal() {
            return Some((100.0 * (below as f64) / (self.total_count as f64)).clamp(0.0, 100.0));
        }

        let (t_exp, t_sub) = self.decompose(value);
        for (&exp, sub) in &self.pos_octaves {
            if exp < t_exp {
                below = below.saturating_add(sub.iter().sum::<u64>());
            } else if exp == t_exp {
                for &cnt in &sub[..t_sub] {
                    below = below.saturating_add(cnt);
                }
                // Include the full matching bucket to match HDR getPercentileAtOrBelowValue.
                below = below.saturating_add(sub[t_sub]);
                break;
            } else {
                break;
            }
        }

        Some((100.0 * (below as f64) / (self.total_count as f64)).clamp(0.0, 100.0))
    }

    /// The buckets that hold a count.
    pub(crate) fn counts(&self) -> HdrCounts {
        let used = |octaves: &BTreeMap<i32, Vec<u64>>| {
            octaves
                .iter()
                .flat_map(|(&exp, sub)| {
                    sub.iter()
                        .enumerate()
                        .filter(|&(_, &n)| n > 0)
                        .map(move |(at, &n)| ((exp, at as u32), n))
                })
                .collect()
        };
        HdrCounts {
            min: self.min,
            max: self.max,
            zero: self.zero_count,
            positive: used(&self.pos_octaves),
            negative: used(&self.neg_octaves),
        }
    }

    /// The histogram with the buckets `counts`; `None` when they are not buckets of a histogram
    /// with `sig_digits`. Its memory is reserved with `tracker` first, because a few counts can
    /// ask for many octaves.
    pub(crate) fn from_counts(
        sig_digits: u8,
        counts: &HdrCounts,
        tracker: &mut AggMemoryTracker<'_>,
    ) -> QuorixResult<Option<Self>> {
        let mut out = Self::new(sig_digits);
        out.min = counts.min;
        out.max = counts.max;
        out.zero_count = counts.zero;
        out.total_count = counts.zero;
        let filled = counts.zero > 0 || !counts.positive.is_empty() || !counts.negative.is_empty();
        // Also refuses bounds that are not a number.
        let ordered = counts
            .min
            .partial_cmp(&counts.max)
            .is_some_and(|o| o.is_le());
        if filled && !ordered {
            return Ok(None);
        }
        let octave_bytes = (out.sub_len as u64).saturating_mul(8);
        for (source, octaves) in [
            (&counts.positive, &mut out.pos_octaves),
            (&counts.negative, &mut out.neg_octaves),
        ] {
            for (&(exp, at), &n) in source {
                if !(-1022..=1023).contains(&exp) || at as usize >= out.sub_len {
                    return Ok(None);
                }
                let octave = match octaves.entry(exp) {
                    Entry::Occupied(octave) => octave.into_mut(),
                    Entry::Vacant(place) => {
                        tracker.reserve(octave_bytes)?;
                        place.insert(vec![0_u64; out.sub_len])
                    }
                };
                octave[at as usize] = n;
                out.total_count = out.total_count.saturating_add(n);
            }
        }
        Ok(Some(out))
    }

    /// Returns the estimated heap footprint of this histogram in bytes.
    #[must_use]
    pub fn estimated_bytes(&self) -> u64 {
        let base = core::mem::size_of::<Self>() as u64;
        let octave_count = self.pos_octaves.len() + self.neg_octaves.len();
        let octave_bytes = octave_count.saturating_mul(self.sub_len.saturating_mul(8) + 64) as u64;
        base.saturating_add(octave_bytes)
    }
}

/// The filled buckets of an [`HdrHistogram`], by exponent and sub-bucket.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct HdrCounts {
    pub(crate) min: f64,
    pub(crate) max: f64,
    pub(crate) zero: u64,
    pub(crate) positive: BTreeMap<(i32, u32), u64>,
    pub(crate) negative: BTreeMap<(i32, u32), u64>,
}

impl HdrCounts {
    /// Adds the counts of a histogram with the same number of digits.
    pub(crate) fn merge(&mut self, other: Self) {
        if other.min < self.min {
            self.min = other.min;
        }
        if other.max > self.max {
            self.max = other.max;
        }
        self.zero = self.zero.saturating_add(other.zero);
        for (own, theirs) in [
            (&mut self.positive, other.positive),
            (&mut self.negative, other.negative),
        ] {
            for (bucket, n) in theirs {
                let slot = own.entry(bucket).or_default();
                *slot = slot.saturating_add(n);
            }
        }
    }
}

/// Unified quantile sketch backing both `percentiles` and `percentile_ranks`.
#[derive(Debug, Clone)]
pub enum PercentileSketch {
    /// T-Digest sketch.
    TDigest(TDigest),
    /// HDR Histogram sketch.
    Hdr(HdrHistogram),
}

impl PercentileSketch {
    /// Constructs a new sketch matching `method`.
    #[must_use]
    pub fn from_method(method: PercentileMethod) -> Self {
        match method {
            PercentileMethod::TDigest { compression } => Self::TDigest(TDigest::new(compression)),
            PercentileMethod::Hdr {
                number_of_significant_value_digits,
            } => Self::Hdr(HdrHistogram::new(number_of_significant_value_digits)),
        }
    }

    /// Upper bound on additional heap bytes that the next [`Self::push`] call may allocate.
    #[must_use]
    pub(crate) fn next_push_bytes(&self, value: f64) -> u64 {
        match self {
            Self::TDigest(td) => td.next_push_bytes(value),
            Self::Hdr(hdr) => hdr.next_record_bytes(value),
        }
    }

    /// Records a single observation.
    #[inline]
    pub fn push(&mut self, value: f64) {
        match self {
            Self::TDigest(td) => td.push(value),
            Self::Hdr(hdr) => hdr.record(value),
        }
    }

    /// Records `repeat` copies of `value` (used for `missing` substitution).
    #[inline]
    pub fn push_repeated(&mut self, value: f64, repeat: u64) {
        if repeat == 0 {
            return;
        }
        match self {
            Self::TDigest(td) => td.push_repeated(value, repeat),
            Self::Hdr(hdr) => {
                for _ in 0..repeat {
                    hdr.record(value);
                }
            }
        }
    }

    /// Records all observations selected by `presence` from `values`.
    #[inline]
    pub(crate) fn push_masked_i64_batch(
        &mut self,
        values: &[i64; MICRO_BATCH_DOCS],
        presence: &[u64; MICRO_BATCH_WORDS],
    ) {
        match self {
            Self::TDigest(td) => td.push_masked_values(presence, |idx| values[idx] as f64),
            Self::Hdr(hdr) => {
                for (wi, &bits) in presence.iter().enumerate() {
                    let mut w = bits;
                    let base = wi << 6;
                    while w != 0 {
                        let bit = w.trailing_zeros() as usize;
                        w &= w - 1;
                        hdr.record(values[base + bit] as f64);
                    }
                }
            }
        }
    }

    /// Records all observations selected by `presence` from `values`.
    #[inline]
    pub(crate) fn push_masked_u64_batch(
        &mut self,
        values: &[u64; MICRO_BATCH_DOCS],
        presence: &[u64; MICRO_BATCH_WORDS],
    ) {
        match self {
            Self::TDigest(td) => td.push_masked_values(presence, |idx| values[idx] as f64),
            Self::Hdr(hdr) => {
                for (wi, &bits) in presence.iter().enumerate() {
                    let mut w = bits;
                    let base = wi << 6;
                    while w != 0 {
                        let bit = w.trailing_zeros() as usize;
                        w &= w - 1;
                        hdr.record(values[base + bit] as f64);
                    }
                }
            }
        }
    }

    /// Records all observations selected by `presence` from `values`.
    #[inline]
    pub(crate) fn push_masked_f64_batch(
        &mut self,
        values: &[f64; MICRO_BATCH_DOCS],
        presence: &[u64; MICRO_BATCH_WORDS],
    ) {
        match self {
            Self::TDigest(td) => td.push_masked_f64_slice(values, presence),
            Self::Hdr(hdr) => {
                for (wi, &bits) in presence.iter().enumerate() {
                    let mut w = bits;
                    let base = wi << 6;
                    while w != 0 {
                        let bit = w.trailing_zeros() as usize;
                        w &= w - 1;
                        hdr.record(values[base + bit]);
                    }
                }
            }
        }
    }

    /// Records all observations selected by `presence` from `bool` values.
    #[inline]
    pub(crate) fn push_masked_bool_batch(
        &mut self,
        values: &[bool; MICRO_BATCH_DOCS],
        presence: &[u64; MICRO_BATCH_WORDS],
    ) {
        match self {
            Self::TDigest(td) => {
                td.push_masked_values(presence, |idx| if values[idx] { 1.0 } else { 0.0 });
            }
            Self::Hdr(hdr) => {
                for (wi, &bits) in presence.iter().enumerate() {
                    let mut w = bits;
                    let base = wi << 6;
                    while w != 0 {
                        let bit = w.trailing_zeros() as usize;
                        w &= w - 1;
                        hdr.record(if values[base + bit] { 1.0 } else { 0.0 });
                    }
                }
            }
        }
    }

    /// Records a slice of values (used for multi-valued columns).
    #[inline]
    pub(crate) fn push_slice(&mut self, values: &[f64]) {
        match self {
            Self::TDigest(td) => td.push_f64_slice(values),
            Self::Hdr(hdr) => {
                for &value in values {
                    hdr.record(value);
                }
            }
        }
    }

    /// Merges `other` into `self` associatively.
    pub fn merge(&mut self, other: &Self) {
        match (self, other) {
            (Self::TDigest(a), Self::TDigest(b)) => a.merge(b),
            (Self::Hdr(a), Self::Hdr(b)) => a.merge(b),
            _ => {}
        }
    }

    /// `true` when nothing was recorded yet.
    pub(crate) fn is_empty(&self) -> bool {
        match self {
            Self::TDigest(td) => td.is_empty(),
            Self::Hdr(hdr) => hdr.is_empty(),
        }
    }

    /// The sketch a final reduce of the shard sketches `done` and the running one `current`
    /// gives.
    #[must_use]
    pub(crate) fn reduced_shards(done: &[Self], current: &Self) -> Self {
        let mut parts: Vec<&TDigest> = Vec::new();
        let mut requested = None;
        let mut hdr: Option<HdrHistogram> = None;
        for sketch in done.iter().chain(std::iter::once(current)) {
            match sketch {
                Self::TDigest(td) => {
                    requested.get_or_insert(td.compression());
                    if !td.is_empty() {
                        parts.push(td);
                    }
                }
                Self::Hdr(h) => {
                    if let Some(merged) = &mut hdr {
                        merged.merge(h);
                    } else if !h.is_empty() {
                        hdr = Some(h.clone());
                    }
                }
            }
        }
        if let Some(c) = requested {
            Self::TDigest(TDigest::reduced_many(&parts, c))
        } else if let Some(merged) = hdr {
            Self::Hdr(merged)
        } else {
            current.reduced()
        }
    }

    /// The sketch a final reduce of this one gives, which results are read from.
    #[must_use]
    pub(crate) fn reduced(&self) -> Self {
        match self {
            Self::TDigest(td) => Self::TDigest(td.reduced()),
            Self::Hdr(h) => Self::Hdr(h.clone()),
        }
    }

    /// Computes the quantile at `p ∈ 0.0..=100.0`.
    #[must_use]
    pub fn quantile(&mut self, p: f64) -> Option<f64> {
        match self {
            Self::TDigest(td) => td.quantile(p),
            Self::Hdr(hdr) => hdr.quantile(p),
        }
    }

    /// Computes the cumulative percentile rank (`0.0..=100.0`) of `value`.
    #[must_use]
    pub fn cdf_percent(&mut self, value: f64) -> Option<f64> {
        match self {
            Self::TDigest(td) => td.cdf_percent(value),
            Self::Hdr(hdr) => hdr.cdf_percent(value),
        }
    }

    /// Returns the estimated heap footprint in bytes.
    #[must_use]
    pub fn estimated_bytes(&self) -> u64 {
        match self {
            Self::TDigest(td) => td.estimated_bytes(),
            Self::Hdr(hdr) => hdr.estimated_bytes(),
        }
    }
}

/// Accumulator for `percentiles`.
#[derive(Debug, Clone)]
pub struct PercentilesAccumulator {
    spec: PercentilesSpec,
    sketch: PercentileSketch,
    /// Sketches of earlier indices (one shard each); the running one is `sketch`.
    shards: Vec<PercentileSketch>,
    last_reserved_bytes: u64,
}

impl PercentilesAccumulator {
    /// Creates a new [`PercentilesAccumulator`].
    #[must_use]
    pub fn new(spec: PercentilesSpec) -> Self {
        let sketch = PercentileSketch::from_method(spec.method);
        Self {
            spec,
            sketch,
            shards: Vec::new(),
            last_reserved_bytes: 0,
        }
    }

    #[inline]
    pub(crate) fn sketch(&self) -> &PercentileSketch {
        &self.sketch
    }

    #[inline]
    pub(crate) fn sketch_mut(&mut self) -> &mut PercentileSketch {
        &mut self.sketch
    }

    /// Starts the sketch of the next index; what was recorded so far is one shard of the reduce.
    pub(crate) fn next_shard(&mut self) {
        if !self.sketch.is_empty() {
            let fresh = PercentileSketch::from_method(self.spec.method);
            self.shards.push(std::mem::replace(&mut self.sketch, fresh));
            self.last_reserved_bytes = 0;
        }
    }

    /// Charges any memory growth since the last reservation to `tracker`.
    pub fn account_growth(&mut self, tracker: &mut AggMemoryTracker<'_>) -> QuorixResult<()> {
        let cur = self.sketch.estimated_bytes();
        if cur > self.last_reserved_bytes {
            let delta = cur - self.last_reserved_bytes;
            tracker.reserve(delta)?;
            self.last_reserved_bytes = cur;
        }
        Ok(())
    }

    /// Accumulates all active, live, and permitted documents in one segment.
    pub fn accumulate_segment(
        &mut self,
        seg_idx: usize,
        segment: &dyn SegmentReader,
        sec: &SecurityContext,
        tracker: &mut AggMemoryTracker<'_>,
        fill_mask: &mut dyn FnMut(usize, u32, &mut SelectionMask),
    ) -> QuorixResult<()> {
        accumulate_numeric_sketch_segment(
            &self.spec.field,
            self.spec.missing,
            &mut self.sketch,
            &mut self.last_reserved_bytes,
            seg_idx,
            segment,
            sec,
            tracker,
            fill_mask,
        )
    }
}

impl MetricAccumulator for PercentilesAccumulator {
    type Output = MetricResult;

    fn merge(&mut self, other: &Self) {
        if self.shards.is_empty() && other.shards.is_empty() {
            self.sketch.merge(&other.sketch);
        } else {
            self.shards.extend(other.shards.iter().cloned());
            self.shards.push(other.sketch.clone());
        }
    }

    fn finalize(&self) -> Self::Output {
        self.read(if self.shards.is_empty() {
            self.sketch.reduced()
        } else {
            PercentileSketch::reduced_shards(&self.shards, &self.sketch)
        })
    }

    fn estimated_bytes(&self) -> u64 {
        self.sketch.estimated_bytes()
    }
}

impl PercentilesAccumulator {
    /// The sketches of the shards, the running one last.
    pub(crate) fn shard_sketches(&self) -> impl Iterator<Item = &PercentileSketch> {
        self.shards.iter().chain(std::iter::once(&self.sketch))
    }

    /// The result that a reduced sketch gives.
    pub(crate) fn read(&self, mut sketch: PercentileSketch) -> MetricResult {
        let result = if self.spec.keyed {
            let mut map = BTreeMap::new();
            for &p in &self.spec.percents {
                map.insert(format_percentile_key(p), sketch.quantile(p));
            }
            PercentilesResult::keyed(map)
        } else {
            let values = self
                .spec
                .percents
                .iter()
                .map(|&p| PercentileBucket {
                    key: p,
                    value: sketch.quantile(p),
                    value_as_string: None,
                })
                .collect();
            PercentilesResult::Unkeyed { values }
        };
        MetricResult::Percentiles(result)
    }
}

/// Accumulator for `percentile_ranks`.
#[derive(Debug, Clone)]
pub struct PercentileRanksAccumulator {
    spec: PercentileRanksSpec,
    sketch: PercentileSketch,
    /// Sketches of earlier indices (one shard each); the running one is `sketch`.
    shards: Vec<PercentileSketch>,
    last_reserved_bytes: u64,
}

impl PercentileRanksAccumulator {
    /// Creates a new [`PercentileRanksAccumulator`].
    #[must_use]
    pub fn new(spec: PercentileRanksSpec) -> Self {
        let sketch = PercentileSketch::from_method(spec.method);
        Self {
            spec,
            sketch,
            shards: Vec::new(),
            last_reserved_bytes: 0,
        }
    }

    #[inline]
    pub(crate) fn sketch(&self) -> &PercentileSketch {
        &self.sketch
    }

    #[inline]
    pub(crate) fn sketch_mut(&mut self) -> &mut PercentileSketch {
        &mut self.sketch
    }

    /// Starts the sketch of the next index; what was recorded so far is one shard of the reduce.
    pub(crate) fn next_shard(&mut self) {
        if !self.sketch.is_empty() {
            let fresh = PercentileSketch::from_method(self.spec.method);
            self.shards.push(std::mem::replace(&mut self.sketch, fresh));
            self.last_reserved_bytes = 0;
        }
    }

    /// Charges any memory growth since the last reservation to `tracker`.
    pub fn account_growth(&mut self, tracker: &mut AggMemoryTracker<'_>) -> QuorixResult<()> {
        let cur = self.sketch.estimated_bytes();
        if cur > self.last_reserved_bytes {
            let delta = cur - self.last_reserved_bytes;
            tracker.reserve(delta)?;
            self.last_reserved_bytes = cur;
        }
        Ok(())
    }

    /// Accumulates all active, live, and permitted documents in one segment.
    pub fn accumulate_segment(
        &mut self,
        seg_idx: usize,
        segment: &dyn SegmentReader,
        sec: &SecurityContext,
        tracker: &mut AggMemoryTracker<'_>,
        fill_mask: &mut dyn FnMut(usize, u32, &mut SelectionMask),
    ) -> QuorixResult<()> {
        accumulate_numeric_sketch_segment(
            &self.spec.field,
            self.spec.missing,
            &mut self.sketch,
            &mut self.last_reserved_bytes,
            seg_idx,
            segment,
            sec,
            tracker,
            fill_mask,
        )
    }
}

impl MetricAccumulator for PercentileRanksAccumulator {
    type Output = MetricResult;

    fn merge(&mut self, other: &Self) {
        if self.shards.is_empty() && other.shards.is_empty() {
            self.sketch.merge(&other.sketch);
        } else {
            self.shards.extend(other.shards.iter().cloned());
            self.shards.push(other.sketch.clone());
        }
    }

    fn finalize(&self) -> Self::Output {
        self.read(if self.shards.is_empty() {
            self.sketch.reduced()
        } else {
            PercentileSketch::reduced_shards(&self.shards, &self.sketch)
        })
    }

    fn estimated_bytes(&self) -> u64 {
        self.sketch.estimated_bytes()
    }
}

impl PercentileRanksAccumulator {
    /// The sketches of the shards, the running one last.
    pub(crate) fn shard_sketches(&self) -> impl Iterator<Item = &PercentileSketch> {
        self.shards.iter().chain(std::iter::once(&self.sketch))
    }

    /// The result that a reduced sketch gives.
    pub(crate) fn read(&self, mut sketch: PercentileSketch) -> MetricResult {
        let result = if self.spec.keyed {
            let mut map = BTreeMap::new();
            for &v in &self.spec.values {
                map.insert(format_percentile_key(v), sketch.cdf_percent(v));
            }
            PercentilesResult::keyed(map)
        } else {
            let values = self
                .spec
                .values
                .iter()
                .map(|&v| PercentileBucket {
                    key: v,
                    value: sketch.cdf_percent(v),
                    value_as_string: None,
                })
                .collect();
            PercentilesResult::Unkeyed { values }
        };
        MetricResult::Percentiles(result)
    }
}

/// Per-segment numeric Doc Values runner reused across 1024-doc micro-batch windows so multiple
/// percentile sketches can share a single segment/window scan.
pub(crate) struct NumericSketchRunner<'a> {
    dv: Option<ScopedDocValues<'a>>,
    missing: Option<f64>,
    multi: bool,
}

impl<'a> NumericSketchRunner<'a> {
    pub(crate) fn new(
        field: &str,
        missing: Option<f64>,
        segment: &'a dyn SegmentReader,
        sec: &SecurityContext,
    ) -> QuorixResult<Self> {
        let dv_opt = segment
            .field_id_by_name(field, sec)
            .and_then(|fid| segment.agg_doc_values(fid, sec));
        let Some(dv) = dv_opt else {
            return Ok(Self {
                dv: None,
                missing,
                multi: false,
            });
        };
        if !dv.is_numeric() {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "field [{field}] has non-numeric Doc Values kind [{:?}]",
                    dv.column_kind()
                ),
            });
        }
        let multi = dv.is_multi_valued();
        Ok(Self {
            dv: Some(dv),
            missing,
            multi,
        })
    }

    #[inline]
    pub(crate) fn dv(&self) -> Option<&ScopedDocValues<'a>> {
        self.dv.as_ref()
    }

    #[inline]
    pub(crate) fn is_single_valued_numeric(&self) -> bool {
        self.dv.is_some() && !self.multi
    }

    #[inline]
    pub(crate) fn missing(&self) -> Option<f64> {
        self.missing
    }

    pub(crate) fn accumulate_batch(
        &mut self,
        sketch: &mut PercentileSketch,
        base_doc: u32,
        mask: &SelectionMask,
        segment: &dyn SegmentReader,
        sec: &SecurityContext,
    ) -> QuorixResult<()> {
        let (eff_mask, active) = effective_mask_1024(segment, sec, base_doc, mask);
        if active == 0 {
            return Ok(());
        }
        let Some(dv) = &self.dv else {
            if let Some(m) = self.missing {
                sketch.push_repeated(m, u64::from(active));
            }
            return Ok(());
        };
        if !self.multi {
            accumulate_single_valued(dv, base_doc, &eff_mask, active, self.missing, sketch)?;
        } else {
            accumulate_multi_valued(dv, base_doc, &eff_mask, self.missing, sketch)?;
        }
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
fn accumulate_numeric_sketch_segment(
    field: &str,
    missing: Option<f64>,
    sketch: &mut PercentileSketch,
    last_reserved_bytes: &mut u64,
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
    let mut runner = NumericSketchRunner::new(field, missing, segment, sec)?;
    let mut mask = SelectionMask::new_empty();
    let mut base_doc = 0_u32;
    while base_doc < max_doc {
        mask.clear_all();
        fill_mask(seg_idx, base_doc, &mut mask);
        let remaining = (max_doc - base_doc) as usize;
        if remaining < MICRO_BATCH_DOCS {
            mask.mask_tail(remaining);
        }
        if !mask.is_empty() {
            runner.accumulate_batch(sketch, base_doc, &mask, segment, sec)?;
            account_sketch_growth(sketch, last_reserved_bytes, tracker)?;
        }
        let Some(next) = base_doc.checked_add(MICRO_BATCH_DOCS as u32) else {
            break;
        };
        base_doc = next;
    }
    Ok(())
}

#[inline]
pub(crate) fn account_sketch_growth(
    sketch: &PercentileSketch,
    last_reserved_bytes: &mut u64,
    tracker: &mut AggMemoryTracker<'_>,
) -> QuorixResult<()> {
    let cur = sketch.estimated_bytes();
    if cur > *last_reserved_bytes {
        tracker.reserve(cur - *last_reserved_bytes)?;
        *last_reserved_bytes = cur;
    }
    Ok(())
}

fn accumulate_single_valued(
    dv: &ScopedDocValues<'_>,
    base_doc: u32,
    eff_mask: &[u64; MICRO_BATCH_WORDS],
    active_docs: u32,
    missing: Option<f64>,
    sketch: &mut PercentileSketch,
) -> QuorixResult<()> {
    let mut presence = [0_u64; MICRO_BATCH_WORDS];
    let present = match dv.column_kind() {
        ColumnKind::NumericI64 | ColumnKind::DateMillis => {
            let mut raw = [0_i64; MICRO_BATCH_DOCS];
            let p = dv.extract_batch_1024_i64(base_doc, eff_mask, &mut presence, &mut raw)?;
            if p > 0 {
                sketch.push_masked_i64_batch(&raw, &presence);
            }
            p
        }
        ColumnKind::NumericU64 => {
            let mut raw = [0_u64; MICRO_BATCH_DOCS];
            let p = dv.extract_batch_1024_u64(base_doc, eff_mask, &mut presence, &mut raw)?;
            if p > 0 {
                sketch.push_masked_u64_batch(&raw, &presence);
            }
            p
        }
        ColumnKind::NumericF64 => {
            let mut raw = [0.0_f64; MICRO_BATCH_DOCS];
            let p = dv.extract_batch_1024_f64(base_doc, eff_mask, &mut presence, &mut raw)?;
            if p > 0 {
                sketch.push_masked_f64_batch(&raw, &presence);
            }
            p
        }
        ColumnKind::Boolean => {
            let mut raw = [false; MICRO_BATCH_DOCS];
            let p = dv.extract_batch_1024_bool(base_doc, eff_mask, &mut presence, &mut raw)?;
            if p > 0 {
                sketch.push_masked_bool_batch(&raw, &presence);
            }
            p
        }
        ColumnKind::SortedKeyword => return Ok(()),
    };
    if let Some(m) = missing {
        sketch.push_repeated(m, u64::from(active_docs.saturating_sub(present)));
    }
    Ok(())
}

fn accumulate_multi_valued(
    dv: &ScopedDocValues<'_>,
    base_doc: u32,
    eff_mask: &[u64; MICRO_BATCH_WORDS],
    missing: Option<f64>,
    sketch: &mut PercentileSketch,
) -> QuorixResult<()> {
    let mut seen = [0_u64; MICRO_BATCH_WORDS];
    match dv.column_kind() {
        ColumnKind::NumericI64 | ColumnKind::DateMillis => {
            dv.for_each_batch_1024_i64(base_doc, eff_mask, |doc_id, vals| {
                let rel = (doc_id - base_doc) as usize;
                seen[rel >> 6] |= 1_u64 << (rel & 63);
                for &v in vals {
                    sketch.push(v as f64);
                }
            })?;
        }
        ColumnKind::NumericU64 => {
            dv.for_each_batch_1024_u64(base_doc, eff_mask, |doc_id, vals| {
                let rel = (doc_id - base_doc) as usize;
                seen[rel >> 6] |= 1_u64 << (rel & 63);
                for &v in vals {
                    sketch.push(v as f64);
                }
            })?;
        }
        ColumnKind::NumericF64 => {
            dv.for_each_batch_1024_f64(base_doc, eff_mask, |doc_id, vals| {
                let rel = (doc_id - base_doc) as usize;
                seen[rel >> 6] |= 1_u64 << (rel & 63);
                sketch.push_slice(vals);
            })?;
        }
        ColumnKind::Boolean => {
            dv.for_each_batch_1024_bool(base_doc, eff_mask, |doc_id, vals| {
                let rel = (doc_id - base_doc) as usize;
                seen[rel >> 6] |= 1_u64 << (rel & 63);
                for &v in vals {
                    sketch.push(if v { 1.0 } else { 0.0 });
                }
            })?;
        }
        ColumnKind::SortedKeyword => {}
    }
    if let Some(m) = missing {
        let mut missing_docs = 0_u64;
        for (&e, &s) in eff_mask.iter().zip(seen.iter()) {
            missing_docs += u64::from((e & !s).count_ones());
        }
        sketch.push_repeated(m, missing_docs);
    }
    Ok(())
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

#[cfg(test)]
mod tests {
    use super::*;

    fn hdr_percentiles_acc(percents: Vec<f64>, digits: u8) -> PercentilesAccumulator {
        PercentilesAccumulator::new(PercentilesSpec {
            field: "n".to_owned(),
            percents,
            keyed: true,
            missing: None,
            method: PercentileMethod::Hdr {
                number_of_significant_value_digits: digits,
            },
        })
    }

    fn hdr_ranks_acc(values: Vec<f64>, digits: u8) -> PercentileRanksAccumulator {
        PercentileRanksAccumulator::new(PercentileRanksSpec {
            field: "n".to_owned(),
            values,
            keyed: true,
            missing: None,
            method: PercentileMethod::Hdr {
                number_of_significant_value_digits: digits,
            },
        })
    }

    fn keyed_values(result: MetricResult) -> BTreeMap<String, Option<f64>> {
        match result {
            MetricResult::Percentiles(PercentilesResult::Keyed { values, .. }) => values,
            other => panic!("expected keyed percentiles result, got {other:?}"),
        }
    }

    #[test]
    fn hdr_percentiles_merge_across_indices() {
        let mut acc = hdr_percentiles_acc(vec![1.0, 5.0, 25.0, 50.0, 75.0, 95.0, 99.0], 2);
        for v in 0..=7 {
            acc.sketch_mut().push(f64::from(v));
        }
        acc.next_shard();
        for v in 100..=103 {
            acc.sketch_mut().push(f64::from(v));
        }
        let values = keyed_values(acc.finalize());
        assert_eq!(values["1.0"], Some(0.0));
        assert_eq!(values["5.0"], Some(0.0));
        assert_eq!(values["25.0"], Some(2.0078125));
        assert_eq!(values["50.0"], Some(5.0234375));
        assert_eq!(values["75.0"], Some(100.4921875));
        assert_eq!(values["95.0"], Some(103.4921875));
        assert_eq!(values["99.0"], Some(103.4921875));
    }

    #[test]
    fn hdr_percentile_ranks_merge_across_indices() {
        let mut acc = hdr_ranks_acc(vec![-1.0, 5.0, 100.0, 103.0], 2);
        for v in 0..=7 {
            acc.sketch_mut().push(f64::from(v));
        }
        acc.next_shard();
        for v in 100..=103 {
            acc.sketch_mut().push(f64::from(v));
        }
        let values = keyed_values(acc.finalize());
        assert_eq!(values["-1.0"], Some(0.0));
        assert_eq!(values["5.0"], Some(100.0 * 6.0 / 12.0));
        assert_eq!(values["100.0"], Some(100.0 * 9.0 / 12.0));
        assert_eq!(values["103.0"], Some(100.0));
    }

    #[test]
    fn hdr_empty_first_last_and_all_indices() {
        // Last index empty.
        let mut last_empty = hdr_percentiles_acc(vec![1.0, 50.0, 99.0], 2);
        for v in 0..=7 {
            last_empty.sketch_mut().push(f64::from(v));
        }
        last_empty.next_shard();
        let last_values = keyed_values(last_empty.finalize());
        assert_eq!(last_values["1.0"], Some(0.0));
        assert_eq!(last_values["50.0"], Some(3.0078125));
        assert_eq!(last_values["99.0"], Some(7.0234375));

        // First index empty.
        let mut first_empty = hdr_percentiles_acc(vec![1.0, 50.0, 99.0], 2);
        first_empty.next_shard();
        assert!(first_empty.shards.is_empty());
        for v in 100..=103 {
            first_empty.sketch_mut().push(f64::from(v));
        }
        let first_values = keyed_values(first_empty.finalize());
        assert_eq!(first_values["1.0"], Some(100.0));
        assert_eq!(first_values["50.0"], Some(101.0));
        assert_eq!(first_values["99.0"], Some(103.0));

        // All indices empty.
        let mut all_empty = hdr_percentiles_acc(vec![1.0, 50.0, 99.0], 2);
        all_empty.next_shard();
        all_empty.next_shard();
        let all_values = keyed_values(all_empty.finalize());
        assert_eq!(all_values["1.0"], None);
        assert_eq!(all_values["50.0"], None);
        assert_eq!(all_values["99.0"], None);
    }

    #[test]
    fn hdr_percentiles_merge_three_indices_and_empty_self_shards() {
        let mut first = hdr_percentiles_acc(vec![1.0, 50.0, 75.0, 99.0], 2);
        for v in 0..=3 {
            first.sketch_mut().push(f64::from(v));
        }

        let mut rest = hdr_percentiles_acc(vec![1.0, 50.0, 75.0, 99.0], 2);
        for v in 4..=7 {
            rest.sketch_mut().push(f64::from(v));
        }
        rest.next_shard();
        for v in 100..=103 {
            rest.sketch_mut().push(f64::from(v));
        }

        // self.shards is empty while other.shards is non-empty.
        first.merge(&rest);
        let values = keyed_values(first.finalize());
        assert_eq!(values["1.0"], Some(0.0));
        assert_eq!(values["50.0"], Some(5.0234375));
        assert_eq!(values["75.0"], Some(100.4921875));
        assert_eq!(values["99.0"], Some(103.4921875));
    }
}
