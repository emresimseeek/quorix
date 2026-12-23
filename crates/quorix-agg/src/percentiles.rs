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
use std::f64::consts::PI;

use quorix_common::{QuorixError, QuorixResult, SecurityContext};
use quorix_index::{ColumnKind, ScopedDocValues, SegmentReader};
use quorix_query::{MICRO_BATCH_DOCS, MICRO_BATCH_WORDS, SelectionMask};

use crate::ast::{
    DEFAULT_TDIGEST_COMPRESSION, MAX_HDR_SIGNIFICANT_DIGITS, MIN_HDR_SIGNIFICANT_DIGITS,
    MetricResult, PercentileBucket, PercentileMethod, PercentileRanksSpec, PercentilesResult,
    PercentilesSpec, format_percentile_key,
};
use crate::traits::{AggMemoryTracker, MetricAccumulator};

/// Single weighted centroid in a [`TDigest`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Centroid {
    /// Weighted mean of observations in this centroid.
    pub mean: f64,
    /// Total observation weight (count) in this centroid.
    pub weight: f64,
}

impl Centroid {
    #[inline]
    fn add(&mut self, mean: f64, weight: f64) {
        let new_weight = self.weight + weight;
        if new_weight > 0.0 {
            // Identical bit patterns (including `-0.0`) keep the mean unchanged.
            if mean.to_bits() != self.mean.to_bits() {
                self.mean += weight * (mean - self.mean) / new_weight;
            }
            self.weight = new_weight;
        }
    }
}

/// Pure-Rust Merging T-Digest using the `k_1` scale function (`arcsin`).
#[derive(Debug, Clone)]
pub struct TDigest {
    compression: f64,
    centroids: Vec<Centroid>,
    /// Reusable scratch buffer swapped with `centroids` on each `compress()` to avoid allocations.
    merge_buf: Vec<Centroid>,
    pending: Vec<Centroid>,
    /// Flat unweighted observation buffer (8B/elem instead of 16B `Centroid`) flushed in batches.
    unweighted_buf: Vec<f64>,
    total_weight: f64,
    pending_weight: f64,
    min: f64,
    max: f64,
    buffer_capacity: usize,
    raw_buffer_capacity: usize,
}

impl TDigest {
    /// Creates a new empty [`TDigest`] with the given `compression` (default `100.0`).
    #[must_use]
    pub fn new(compression: f64) -> Self {
        let comp = if compression.is_finite() && compression >= 1.0 {
            compression
        } else {
            DEFAULT_TDIGEST_COMPRESSION
        };
        let buffer_capacity = (comp * 5.0).clamp(256.0, 2048.0) as usize;
        let raw_buffer_capacity = (comp * 164.0).clamp(8_192.0, 16_384.0) as usize;
        Self {
            compression: comp,
            centroids: Vec::new(),
            merge_buf: Vec::new(),
            pending: Vec::new(),
            unweighted_buf: Vec::new(),
            total_weight: 0.0,
            pending_weight: 0.0,
            min: f64::INFINITY,
            max: f64::NEG_INFINITY,
            buffer_capacity,
            raw_buffer_capacity,
        }
    }

    /// Returns the configured compression factor.
    #[must_use]
    pub const fn compression(&self) -> f64 {
        self.compression
    }

    /// Returns the total weight (number of observations) recorded.
    #[must_use]
    pub const fn count(&self) -> f64 {
        self.total_weight + self.pending_weight
    }

    /// Returns `true` if no observations have been added.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.count() == 0.0
    }

    /// Returns the exact minimum observed value, or `None` if empty.
    #[must_use]
    pub fn min(&self) -> Option<f64> {
        (!self.is_empty()).then_some(self.min)
    }

    /// Returns the exact maximum observed value, or `None` if empty.
    #[must_use]
    pub fn max(&self) -> Option<f64> {
        (!self.is_empty()).then_some(self.max)
    }

    /// Adds a single finite observation with weight `1.0`.
    #[inline]
    pub fn push(&mut self, value: f64) {
        if !value.is_finite() {
            return;
        }
        if value < self.min {
            self.min = value;
        }
        if value > self.max {
            self.max = value;
        }
        self.unweighted_buf.push(value);
        self.pending_weight += 1.0;
        if self.unweighted_buf.len() >= self.raw_buffer_capacity {
            self.compress();
        }
    }

    /// Adds a finite observation with an explicit positive `weight`.
    #[inline]
    pub fn push_weighted(&mut self, value: f64, weight: f64) {
        if !value.is_finite() || !weight.is_finite() || weight <= 0.0 {
            return;
        }
        if value < self.min {
            self.min = value;
        }
        if value > self.max {
            self.max = value;
        }
        self.pending.push(Centroid {
            mean: value,
            weight,
        });
        self.pending_weight += weight;
        if self.pending.len() >= self.buffer_capacity {
            self.compress();
        }
    }

    /// Adds a dense slice of unweighted `f64` observations, using a single `extend_from_slice`
    /// fast path when the buffer has capacity and all values are finite.
    #[inline]
    fn push_f64_slice(&mut self, values: &[f64]) {
        if values.is_empty() {
            return;
        }
        let raw_cap = self.raw_buffer_capacity;
        let mut min = self.min;
        let mut max = self.max;
        if self.unweighted_buf.len() + values.len() < raw_cap {
            let mut all_finite = true;
            let mut lmin = min;
            let mut lmax = max;
            for &value in values {
                if !value.is_finite() {
                    all_finite = false;
                    break;
                }
                if value < lmin {
                    lmin = value;
                }
                if value > lmax {
                    lmax = value;
                }
            }
            if all_finite {
                self.unweighted_buf.extend_from_slice(values);
                self.pending_weight += values.len() as f64;
                self.min = lmin;
                self.max = lmax;
                return;
            }
        }
        let mut added_weight = 0.0_f64;
        for &value in values {
            if !value.is_finite() {
                continue;
            }
            if value < min {
                min = value;
            }
            if value > max {
                max = value;
            }
            self.unweighted_buf.push(value);
            added_weight += 1.0;
            if self.unweighted_buf.len() >= raw_cap {
                self.pending_weight += added_weight;
                added_weight = 0.0;
                self.compress();
            }
        }
        self.pending_weight += added_weight;
        self.min = min;
        self.max = max;
    }

    /// Adds all finite `f64` observations selected by `presence` with weight `1.0`, copying
    /// dense 64-element words directly into `unweighted_buf` when all elements are finite.
    #[inline]
    fn push_masked_f64_slice(
        &mut self,
        values: &[f64; MICRO_BATCH_DOCS],
        presence: &[u64; MICRO_BATCH_WORDS],
    ) {
        let mut min = self.min;
        let mut max = self.max;
        let mut added_weight = 0.0_f64;
        let raw_cap = self.raw_buffer_capacity;
        for (wi, &bits) in presence.iter().enumerate() {
            if bits == 0 {
                continue;
            }
            let base = wi << 6;
            if bits == u64::MAX {
                let word_vals = &values[base..base + 64];
                if self.unweighted_buf.len() + 64 < raw_cap {
                    let mut all_finite = true;
                    let mut lmin = min;
                    let mut lmax = max;
                    for &value in word_vals {
                        if !value.is_finite() {
                            all_finite = false;
                            break;
                        }
                        if value < lmin {
                            lmin = value;
                        }
                        if value > lmax {
                            lmax = value;
                        }
                    }
                    if all_finite {
                        self.unweighted_buf.extend_from_slice(word_vals);
                        added_weight += 64.0;
                        min = lmin;
                        max = lmax;
                        continue;
                    }
                }
                for &value in word_vals {
                    if !value.is_finite() {
                        continue;
                    }
                    if value < min {
                        min = value;
                    }
                    if value > max {
                        max = value;
                    }
                    self.unweighted_buf.push(value);
                    added_weight += 1.0;
                    if self.unweighted_buf.len() >= raw_cap {
                        self.pending_weight += added_weight;
                        added_weight = 0.0;
                        self.compress();
                    }
                }
            } else {
                let mut w = bits;
                while w != 0 {
                    let bit = w.trailing_zeros() as usize;
                    w &= w - 1;
                    let value = values[base + bit];
                    if !value.is_finite() {
                        continue;
                    }
                    if value < min {
                        min = value;
                    }
                    if value > max {
                        max = value;
                    }
                    self.unweighted_buf.push(value);
                    added_weight += 1.0;
                    if self.unweighted_buf.len() >= raw_cap {
                        self.pending_weight += added_weight;
                        added_weight = 0.0;
                        self.compress();
                    }
                }
            }
        }
        self.pending_weight += added_weight;
        self.min = min;
        self.max = max;
    }

    /// Adds all finite observations selected by `presence` (bitset over `values` indices) with
    /// weight `1.0`, batching raw `f64` values before sorting & merging into centroids.
    #[inline]
    fn push_masked_values<F: Fn(usize) -> f64>(&mut self, presence: &[u64], value_of: F) {
        let mut min = self.min;
        let mut max = self.max;
        let mut added_weight = 0.0_f64;
        let raw_cap = self.raw_buffer_capacity;
        for (wi, &bits) in presence.iter().enumerate() {
            if bits == 0 {
                continue;
            }
            let base = wi << 6;
            if bits == u64::MAX {
                if self.unweighted_buf.len() + 64 < raw_cap {
                    self.unweighted_buf.reserve(64);
                    for off in 0..64 {
                        let value = value_of(base + off);
                        if !value.is_finite() {
                            continue;
                        }
                        if value < min {
                            min = value;
                        }
                        if value > max {
                            max = value;
                        }
                        self.unweighted_buf.push(value);
                        added_weight += 1.0;
                    }
                } else {
                    for off in 0..64 {
                        let value = value_of(base + off);
                        if !value.is_finite() {
                            continue;
                        }
                        if value < min {
                            min = value;
                        }
                        if value > max {
                            max = value;
                        }
                        self.unweighted_buf.push(value);
                        added_weight += 1.0;
                        if self.unweighted_buf.len() >= raw_cap {
                            self.pending_weight += added_weight;
                            added_weight = 0.0;
                            self.compress();
                        }
                    }
                }
            } else {
                let mut w = bits;
                while w != 0 {
                    let bit = w.trailing_zeros() as usize;
                    w &= w - 1;
                    let value = value_of(base + bit);
                    if !value.is_finite() {
                        continue;
                    }
                    if value < min {
                        min = value;
                    }
                    if value > max {
                        max = value;
                    }
                    self.unweighted_buf.push(value);
                    added_weight += 1.0;
                    if self.unweighted_buf.len() >= raw_cap {
                        self.pending_weight += added_weight;
                        added_weight = 0.0;
                        self.compress();
                    }
                }
            }
        }
        self.pending_weight += added_weight;
        self.min = min;
        self.max = max;
    }

    /// Flushes all pending observations and deterministically merges centroids using `k_1`.
    pub fn compress(&mut self) {
        if self.pending.is_empty() && self.unweighted_buf.is_empty() && self.centroids.len() <= 1 {
            return;
        }

        let total = self.total_weight + self.pending_weight;
        self.pending_weight = 0.0;
        self.total_weight = total;

        if (self.centroids.is_empty() && self.pending.is_empty() && self.unweighted_buf.is_empty())
            || total <= 0.0
        {
            return;
        }

        let mut pending = core::mem::take(&mut self.pending);
        let mut raw = core::mem::take(&mut self.unweighted_buf);
        if pending.len() > 1 {
            pending.sort_unstable_by(|a, b| a.mean.total_cmp(&b.mean));
        }
        if raw.len() > 1 {
            raw.sort_unstable_by(f64::total_cmp);
        }
        let mut centroids = core::mem::take(&mut self.centroids);

        // 3-way sorted merge across `centroids`, `pending`, and `unweighted_buf` without allocating
        // 16-byte `Centroid` structs for buffered unweighted observations.
        let mut ci = 0_usize;
        let mut pi = 0_usize;
        let mut ri = 0_usize;
        let c_len = centroids.len();
        let p_len = pending.len();
        let r_len = raw.len();
        let mut next_sorted =
            |centroids: &[Centroid], pending: &[Centroid], raw: &[f64]| -> Option<Centroid> {
                let mut best_src: u8 = 0; // 1=centroids, 2=pending, 3=raw
                let mut best_mean = f64::INFINITY;
                if ci < c_len {
                    best_src = 1;
                    best_mean = centroids[ci].mean;
                }
                if pi < p_len && (best_src == 0 || pending[pi].mean.total_cmp(&best_mean).is_lt()) {
                    best_src = 2;
                    best_mean = pending[pi].mean;
                }
                if ri < r_len && (best_src == 0 || raw[ri].total_cmp(&best_mean).is_lt()) {
                    best_src = 3;
                }
                match best_src {
                    1 => {
                        let c = centroids[ci];
                        ci += 1;
                        Some(c)
                    }
                    2 => {
                        let p = pending[pi];
                        pi += 1;
                        Some(p)
                    }
                    3 => {
                        let mean = raw[ri];
                        ri += 1;
                        Some(Centroid { mean, weight: 1.0 })
                    }
                    _ => None,
                }
            };

        let mut merged = core::mem::take(&mut self.merge_buf);
        merged.clear();
        let min_cap = (self.compression * 2.0) as usize + 4;
        if merged.capacity() < min_cap {
            merged.reserve(min_cap - merged.capacity());
        }
        let mut current = next_sorted(&centroids, &pending, &raw).expect("non-empty");
        let mut weight_so_far = 0.0_f64;
        let inv_total = 1.0 / total;
        let mut k_limit = self.scale_k1(current.weight * inv_total) + 1.0;

        while let Some(next) = next_sorted(&centroids, &pending, &raw) {
            // `-0.0` and `+0.0` are distinct values and never share a centroid.
            if next.mean.to_bits() == current.mean.to_bits() {
                current.add(next.mean, next.weight);
                continue;
            }
            let proposed_weight = current.weight + next.weight;
            let q = (weight_so_far + proposed_weight) * inv_total;
            let k_next = self.scale_k1(q);
            if k_next <= k_limit {
                current.add(next.mean, next.weight);
            } else {
                weight_so_far += current.weight;
                merged.push(current);
                current = next;
                k_limit = self.scale_k1(weight_so_far * inv_total) + 1.0;
            }
        }
        merged.push(current);
        self.centroids = merged;
        centroids.clear();
        self.merge_buf = centroids;
        pending.clear();
        self.pending = pending;
        raw.clear();
        self.unweighted_buf = raw;
    }

    /// The `k_1` scale function: `(compression / (2 * PI)) * asin(2*q - 1)`.
    #[inline]
    fn scale_k1(&self, q: f64) -> f64 {
        let clamped = (2.0 * q - 1.0).clamp(-1.0, 1.0);
        (self.compression / (2.0 * PI)) * clamped.asin()
    }

    /// Merges another [`TDigest`] into `self` associatively.
    pub fn merge(&mut self, other: &Self) {
        if other.is_empty() {
            return;
        }
        if other.min < self.min {
            self.min = other.min;
        }
        if other.max > self.max {
            self.max = other.max;
        }
        self.pending.extend_from_slice(&other.centroids);
        self.pending.extend_from_slice(&other.pending);
        self.unweighted_buf.extend_from_slice(&other.unweighted_buf);
        self.pending_weight += other.total_weight + other.pending_weight;
        self.compress();
    }

    /// Estimates the value at percentile `p ∈ 0.0..=100.0`, returning `None` if empty.
    #[must_use]
    pub fn quantile(&mut self, p: f64) -> Option<f64> {
        self.compress();
        if self.centroids.is_empty() || self.total_weight <= 0.0 {
            return None;
        }
        if self.centroids.len() == 1 {
            return Some(self.centroids[0].mean.clamp(self.min, self.max));
        }
        let q = (p / 100.0).clamp(0.0, 1.0);
        if q == 0.0 {
            return Some(self.min);
        }
        if q == 1.0 {
            return Some(self.max);
        }

        let index = q * self.total_weight;
        let first = &self.centroids[0];
        if index < first.weight * 0.5 {
            let frac = index / (first.weight * 0.5);
            return Some(lerp(self.min, first.mean, frac).clamp(self.min, self.max));
        }

        let mut weight_so_far = first.weight * 0.5;
        for pair in self.centroids.windows(2) {
            let left = &pair[0];
            let right = &pair[1];
            let dw = (left.weight + right.weight) * 0.5;
            if weight_so_far + dw > index {
                // Match OpenSearch MergingDigest singleton handling so exact single-point
                // centroids return exact sample values instead of interpolating between them.
                let left_unit = if left.weight == 1.0 {
                    if index - weight_so_far < 0.5 {
                        return Some(left.mean.clamp(self.min, self.max));
                    }
                    0.5
                } else {
                    0.0
                };
                let right_unit = if right.weight == 1.0 {
                    if weight_so_far + dw - index <= 0.5 {
                        return Some(right.mean.clamp(self.min, self.max));
                    }
                    0.5
                } else {
                    0.0
                };
                let z1 = index - weight_so_far - left_unit;
                let z2 = weight_so_far + dw - index - right_unit;
                let denom = z1 + z2;
                if denom <= 0.0 {
                    return Some(left.mean.clamp(self.min, self.max));
                }
                return Some(
                    ((left.mean * z2 + right.mean * z1) / denom).clamp(self.min, self.max),
                );
            }
            weight_so_far += dw;
        }

        let last = self.centroids.last().expect("len >= 2");
        if last.weight == 1.0 {
            return Some(self.max);
        }
        let z = index - weight_so_far;
        let half = last.weight * 0.5;
        if half <= 0.0 {
            return Some(self.max);
        }
        let frac = (z / half).clamp(0.0, 1.0);
        Some(lerp(last.mean, self.max, frac).clamp(self.min, self.max))
    }

    /// Estimates the cumulative percentile rank (`0.0..=100.0`) of `value`, returning `None` if
    /// empty.
    #[must_use]
    pub fn cdf_percent(&mut self, value: f64) -> Option<f64> {
        self.compress();
        if self.centroids.is_empty() || self.total_weight <= 0.0 {
            return None;
        }
        if value < self.min {
            return Some(0.0);
        }
        if value >= self.max {
            return Some(100.0);
        }
        if self.centroids.len() == 1 {
            return Some(if value >= self.centroids[0].mean {
                100.0
            } else {
                0.0
            });
        }

        let first = &self.centroids[0];
        if value < first.mean {
            if first.weight == 1.0 {
                return Some(0.0);
            }
            let span = first.mean - self.min;
            let frac = if span <= 0.0 {
                1.0
            } else {
                (value - self.min) / span
            };
            let w = frac * (first.weight * 0.5);
            return Some((100.0 * w / self.total_weight).clamp(0.0, 100.0));
        }

        let mut weight_so_far = first.weight * 0.5;
        for pair in self.centroids.windows(2) {
            let left = &pair[0];
            let right = &pair[1];
            let dw = (left.weight + right.weight) * 0.5;
            if value < right.mean {
                // Match OpenSearch MergingDigest singleton handling for exact step CDFs.
                if left.weight == 1.0 && right.weight == 1.0 {
                    return Some(
                        (100.0 * (weight_so_far + 0.5) / self.total_weight).clamp(0.0, 100.0),
                    );
                }
                let left_unit = if left.weight == 1.0 { 0.5 } else { 0.0 };
                let right_unit = if right.weight == 1.0 { 0.5 } else { 0.0 };
                let span = right.mean - left.mean;
                let frac = if span <= 0.0 {
                    1.0
                } else {
                    (value - left.mean) / span
                };
                let w = weight_so_far + left_unit + frac * (dw - left_unit - right_unit);
                return Some((100.0 * w / self.total_weight).clamp(0.0, 100.0));
            }
            weight_so_far += dw;
        }

        let last = self.centroids.last().expect("len >= 2");
        if last.weight == 1.0 {
            return Some(100.0);
        }
        let span = self.max - last.mean;
        let frac = if span <= 0.0 {
            1.0
        } else {
            (value - last.mean) / span
        };
        let w = weight_so_far + frac * (last.weight * 0.5);
        Some((100.0 * w / self.total_weight).clamp(0.0, 100.0))
    }

    /// Returns the estimated heap footprint of this digest in bytes.
    #[must_use]
    pub fn estimated_bytes(&self) -> u64 {
        let base = core::mem::size_of::<Self>() as u64;
        let c = self
            .centroids
            .capacity()
            .saturating_mul(core::mem::size_of::<Centroid>());
        let mb = self
            .merge_buf
            .capacity()
            .saturating_mul(core::mem::size_of::<Centroid>());
        let p = self
            .pending
            .capacity()
            .saturating_mul(core::mem::size_of::<Centroid>());
        let r = self
            .unweighted_buf
            .capacity()
            .saturating_mul(core::mem::size_of::<f64>());
        base.saturating_add((c + mb + p + r) as u64)
    }
}

#[inline]
fn lerp(a: f64, b: f64, t: f64) -> f64 {
    if a.to_bits() == b.to_bits() {
        return a;
    }
    a + (b - a) * t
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
                    // Include proportional share of the matching bucket.
                    let hi_mag = self.bucket_low(exp, t_sub) * (1.0 + 1.0 / (self.sub_len as f64));
                    let lo_mag = self.bucket_low(exp, t_sub);
                    let frac = ((hi_mag - value.abs()) / (hi_mag - lo_mag)).clamp(0.0, 1.0);
                    let in_bucket = (sub[t_sub] as f64 * frac).round() as u64;
                    below = below.saturating_add(in_bucket);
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
                let lo = self.bucket_low(exp, t_sub);
                let hi = lo * (1.0 + 1.0 / (self.sub_len as f64));
                let frac = ((value - lo) / (hi - lo)).clamp(0.0, 1.0);
                let in_bucket = (sub[t_sub] as f64 * frac).round() as u64;
                below = below.saturating_add(in_bucket);
                break;
            } else {
                break;
            }
        }

        Some((100.0 * (below as f64) / (self.total_count as f64)).clamp(0.0, 100.0))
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
            Self::TDigest(td) => td.push_weighted(value, repeat as f64),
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
        self.sketch.merge(&other.sketch);
    }

    fn finalize(&self) -> Self::Output {
        let mut sketch = self.sketch.clone();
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

    fn estimated_bytes(&self) -> u64 {
        self.sketch.estimated_bytes()
    }
}

/// Accumulator for `percentile_ranks`.
#[derive(Debug, Clone)]
pub struct PercentileRanksAccumulator {
    spec: PercentileRanksSpec,
    sketch: PercentileSketch,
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
        self.sketch.merge(&other.sketch);
    }

    fn finalize(&self) -> Self::Output {
        let mut sketch = self.sketch.clone();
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

    fn estimated_bytes(&self) -> u64 {
        self.sketch.estimated_bytes()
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
