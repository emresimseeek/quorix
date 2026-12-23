//! Merging t-digest with the buffering, merge order and interpolation rules of the t-digest 3.3
//! `MergingDigest` that OpenSearch 3.10.1 uses (scale function `K_2`, weight-limit merging,
//! alternating merge direction, two-level compression), so small data sets give the same numbers.

use quorix_query::{MICRO_BATCH_DOCS, MICRO_BATCH_WORDS};

use crate::ast::DEFAULT_TDIGEST_COMPRESSION;

/// Single weighted centroid in a [`TDigest`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Centroid {
    /// Weighted mean of observations in this centroid.
    pub mean: f64,
    /// Total observation weight (count) in this centroid.
    pub weight: f64,
}

/// Merging t-digest (`K_2` scale function).
#[derive(Debug, Clone)]
pub struct TDigest {
    /// Compression as requested, reported back to callers.
    requested: f64,
    public_compression: f64,
    internal_compression: f64,
    /// Capacity of the temporary buffer in the reference layout.
    buffer_size: usize,
    mean: Vec<f64>,
    weight: Vec<f64>,
    temp_mean: Vec<f64>,
    temp_weight: Vec<f64>,
    total_weight: f64,
    unmerged_weight: f64,
    merge_count: u64,
    min: f64,
    max: f64,
    // Scratch space reused by every merge.
    inc_mean: Vec<f64>,
    inc_weight: Vec<f64>,
    order: Vec<u32>,
    out_mean: Vec<f64>,
    out_weight: Vec<f64>,
}

#[inline]
fn z_value(compression: f64, n: f64) -> f64 {
    4.0 * (n / compression).ln() + 24.0
}

#[inline]
fn max_size(q: f64, normalizer: f64) -> f64 {
    q * (1.0 - q) / normalizer
}

#[inline]
fn weighted_average(x1: f64, w1: f64, x2: f64, w2: f64) -> f64 {
    let (x1, w1, x2, w2) = if x1 <= x2 {
        (x1, w1, x2, w2)
    } else {
        (x2, w2, x1, w1)
    };
    let x = (x1 * w1 + x2 * w2) / (w1 + w2);
    x1.max(x.min(x2))
}

impl TDigest {
    /// Creates a new empty [`TDigest`] with the given `compression` (default `100.0`).
    #[must_use]
    pub fn new(compression: f64) -> Self {
        let requested = if compression.is_finite() && compression >= 1.0 {
            compression
        } else {
            DEFAULT_TDIGEST_COMPRESSION
        };
        let comp = requested.max(10.0);
        let fudge = if comp < 30.0 { 30.0 } else { 10.0 };
        let mut size = (2.0 * comp + fudge) as usize;
        let mut buffer_size = 5 * size;
        if buffer_size <= 2 * size {
            buffer_size = 2 * size;
        }
        let scale = ((buffer_size / size) as f64 - 1.0).max(1.0);
        let internal = scale.sqrt() * comp;
        if (size as f64) < internal + fudge {
            size = (internal + fudge).ceil() as usize;
        }
        if buffer_size <= 2 * size {
            buffer_size = 2 * size;
        }
        Self {
            requested,
            public_compression: comp,
            internal_compression: internal,
            buffer_size,
            mean: Vec::new(),
            weight: Vec::new(),
            temp_mean: Vec::new(),
            temp_weight: Vec::new(),
            total_weight: 0.0,
            unmerged_weight: 0.0,
            merge_count: 0,
            min: f64::INFINITY,
            max: f64::NEG_INFINITY,
            inc_mean: Vec::new(),
            inc_weight: Vec::new(),
            order: Vec::new(),
            out_mean: Vec::new(),
            out_weight: Vec::new(),
        }
    }

    /// Returns the configured compression factor.
    #[must_use]
    pub const fn compression(&self) -> f64 {
        self.requested
    }

    /// Returns the total weight (number of observations) recorded.
    #[must_use]
    pub fn count(&self) -> f64 {
        self.total_weight + self.unmerged_weight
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

    /// Adds a single finite observation with weight `1.0`; other values are ignored.
    #[inline]
    pub fn push(&mut self, value: f64) {
        if !value.is_finite() {
            return;
        }
        if self.temp_mean.len() + self.mean.len() + 1 >= self.buffer_size {
            self.merge_new_values(false, self.internal_compression);
        }
        self.temp_mean.push(value);
        self.temp_weight.push(1.0);
        self.unmerged_weight += 1.0;
        if value < self.min {
            self.min = value;
        }
        if value > self.max {
            self.max = value;
        }
    }

    /// Adds `repeat` copies of a finite observation, one at a time like single documents.
    pub fn push_repeated(&mut self, value: f64, repeat: u64) {
        for _ in 0..repeat {
            self.push(value);
        }
    }

    #[inline]
    pub(crate) fn push_f64_slice(&mut self, values: &[f64]) {
        for &v in values {
            self.push(v);
        }
    }

    #[inline]
    pub(crate) fn push_masked_f64_slice(
        &mut self,
        values: &[f64; MICRO_BATCH_DOCS],
        presence: &[u64; MICRO_BATCH_WORDS],
    ) {
        self.push_masked_values(presence, |idx| values[idx]);
    }

    #[inline]
    pub(crate) fn push_masked_values<F: Fn(usize) -> f64>(
        &mut self,
        presence: &[u64],
        value_of: F,
    ) {
        for (wi, &bits) in presence.iter().enumerate() {
            let mut w = bits;
            let base = wi << 6;
            while w != 0 {
                let bit = w.trailing_zeros() as usize;
                w &= w - 1;
                self.push(value_of(base + bit));
            }
        }
    }

    fn merge_new_values(&mut self, force: bool, compression: f64) {
        if self.total_weight == 0.0 && self.unmerged_weight == 0.0 {
            return;
        }
        if force || self.unmerged_weight > 0.0 {
            let backwards = self.merge_count % 2 == 1;
            let mut in_mean = std::mem::take(&mut self.temp_mean);
            let mut in_weight = std::mem::take(&mut self.temp_weight);
            let unmerged = self.unmerged_weight;
            self.merge_centroids(
                &mut in_mean,
                &mut in_weight,
                unmerged,
                backwards,
                compression,
            );
            in_mean.clear();
            in_weight.clear();
            self.temp_mean = in_mean;
            self.temp_weight = in_weight;
            self.merge_count += 1;
            self.unmerged_weight = 0.0;
        }
    }

    /// Combines `incoming` (consumed as scratch) with the live centroids.
    fn merge_centroids(
        &mut self,
        incoming_mean: &mut Vec<f64>,
        incoming_weight: &mut Vec<f64>,
        unmerged_weight: f64,
        run_backwards: bool,
        compression: f64,
    ) {
        incoming_mean.extend_from_slice(&self.mean);
        incoming_weight.extend_from_slice(&self.weight);
        let count = incoming_mean.len();
        if count == 0 {
            return;
        }
        self.order.clear();
        self.order.extend(0..count as u32);
        {
            let vals = &*incoming_mean;
            self.order.sort_by(|&a, &b| {
                vals[a as usize]
                    .partial_cmp(&vals[b as usize])
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
        }
        self.total_weight += unmerged_weight;
        if run_backwards {
            self.order.reverse();
        }
        let total = self.total_weight;
        let normalizer = compression / z_value(compression, total);

        self.out_mean.clear();
        self.out_weight.clear();
        let first = self.order[0] as usize;
        self.out_mean.push(incoming_mean[first]);
        self.out_weight.push(incoming_weight[first]);
        let mut w_so_far = 0.0_f64;
        for i in 1..count {
            let ix = self.order[i] as usize;
            let last = self.out_weight.len() - 1;
            let proposed = self.out_weight[last] + incoming_weight[ix];
            let q0 = w_so_far / total;
            let q2 = (w_so_far + proposed) / total;
            let mut add_this =
                proposed <= total * max_size(q0, normalizer).min(max_size(q2, normalizer));
            if i == 1 || i == count - 1 {
                add_this = false;
            }
            if add_this {
                self.out_weight[last] += incoming_weight[ix];
                let w = self.out_weight[last];
                let m = self.out_mean[last];
                self.out_mean[last] = m + (incoming_mean[ix] - m) * incoming_weight[ix] / w;
            } else {
                w_so_far += self.out_weight[last];
                self.out_mean.push(incoming_mean[ix]);
                self.out_weight.push(incoming_weight[ix]);
            }
        }
        if run_backwards {
            self.out_mean.reverse();
            self.out_weight.reverse();
        }
        std::mem::swap(&mut self.mean, &mut self.out_mean);
        std::mem::swap(&mut self.weight, &mut self.out_weight);
        if self.total_weight > 0.0 {
            self.min = self.min.min(self.mean[0]);
            self.max = self.max.max(self.mean[self.mean.len() - 1]);
        }
    }

    /// Re-merges all buffered values with the public compression.
    pub fn compress(&mut self) {
        self.merge_new_values(true, self.public_compression);
    }

    /// Adds `other` the way a reduce step does: `other` is compressed first, then its
    /// centroids are merged into this digest.
    pub fn merge_digest(&mut self, other: &mut Self) {
        other.compress();
        if other.mean.is_empty() {
            return;
        }
        self.merge_new_values(false, self.internal_compression);
        let mut in_mean = other.mean.clone();
        let mut in_weight = other.weight.clone();
        let total: f64 = in_weight.iter().sum();
        self.merge_centroids(
            &mut in_mean,
            &mut in_weight,
            total,
            false,
            self.internal_compression,
        );
    }

    /// Merges another [`TDigest`] into `self`.
    pub fn merge(&mut self, other: &Self) {
        if other.is_empty() {
            return;
        }
        let mut copy = other.clone();
        self.merge_digest(&mut copy);
    }

    /// The digest a final reduce of this digest produces, which is what results are read from.
    #[must_use]
    pub fn reduced(&self) -> Self {
        let mut merged = Self::new(self.requested);
        let mut copy = self.clone();
        merged.merge_digest(&mut copy);
        merged
    }

    /// The digest a final reduce of `parts` (one per shard, in order) produces: every part is
    /// compressed and all their centroids are merged in one pass.
    #[must_use]
    pub fn reduced_many(parts: &[&Self], requested: f64) -> Self {
        let mut merged = Self::new(requested);
        let mut in_mean: Vec<f64> = Vec::new();
        let mut in_weight: Vec<f64> = Vec::new();
        for part in parts {
            let mut copy = (*part).clone();
            copy.compress();
            in_mean.extend_from_slice(&copy.mean);
            in_weight.extend_from_slice(&copy.weight);
        }
        if in_mean.is_empty() {
            return merged;
        }
        let total: f64 = in_weight.iter().sum();
        let internal = merged.internal_compression;
        merged.merge_centroids(&mut in_mean, &mut in_weight, total, false, internal);
        merged
    }

    /// Centroids after a compress, in ascending order.
    #[must_use]
    pub fn centroids(&mut self) -> Vec<Centroid> {
        self.compress();
        self.mean
            .iter()
            .zip(&self.weight)
            .map(|(&mean, &weight)| Centroid { mean, weight })
            .collect()
    }

    /// Estimates the value at percentile `p` in `0.0..=100.0`, `None` if empty.
    #[must_use]
    pub fn quantile(&mut self, p: f64) -> Option<f64> {
        let q = (p / 100.0).clamp(0.0, 1.0);
        self.merge_new_values(false, self.internal_compression);
        let n = self.mean.len();
        if n == 0 {
            return None;
        }
        if n == 1 {
            return Some(self.mean[0]);
        }
        let (mean, weight) = (&self.mean, &self.weight);
        let total = self.total_weight;
        let (min, max) = (self.min, self.max);
        let index = q * total;
        if index < 1.0 {
            return Some(min);
        }
        if weight[0] > 1.0 && index < weight[0] / 2.0 {
            return Some(min + (index - 1.0) / (weight[0] / 2.0 - 1.0) * (mean[0] - min));
        }
        if index > total - 1.0 {
            return Some(max);
        }
        if weight[n - 1] > 1.0 && total - index <= weight[n - 1] / 2.0 {
            return Some(
                max - (total - index - 1.0) / (weight[n - 1] / 2.0 - 1.0) * (max - mean[n - 1]),
            );
        }
        let mut weight_so_far = weight[0] / 2.0;
        for i in 0..n - 1 {
            let dw = (weight[i] + weight[i + 1]) / 2.0;
            if weight_so_far + dw > index {
                let mut left_unit = 0.0;
                if weight[i] == 1.0 {
                    if index - weight_so_far < 0.5 {
                        return Some(mean[i]);
                    }
                    left_unit = 0.5;
                }
                let mut right_unit = 0.0;
                if weight[i + 1] == 1.0 {
                    if weight_so_far + dw - index <= 0.5 {
                        return Some(mean[i + 1]);
                    }
                    right_unit = 0.5;
                }
                let z1 = index - weight_so_far - left_unit;
                let z2 = weight_so_far + dw - index - right_unit;
                return Some(weighted_average(mean[i], z2, mean[i + 1], z1));
            }
            weight_so_far += dw;
        }
        let z1 = index - total - weight[n - 1] / 2.0;
        let z2 = weight[n - 1] / 2.0 - z1;
        Some(weighted_average(mean[n - 1], z1, max, z2))
    }

    /// Estimates the cumulative percentile rank in `0.0..=100.0` of `value`, `None` if empty.
    #[must_use]
    pub fn cdf_percent(&mut self, value: f64) -> Option<f64> {
        if !value.is_finite() {
            return None;
        }
        self.merge_new_values(false, self.internal_compression);
        let n = self.mean.len();
        if n == 0 {
            return None;
        }
        let rank = self.cdf(value);
        Some(rank.clamp(0.0, 1.0) * 100.0)
    }

    fn cdf(&self, x: f64) -> f64 {
        let n = self.mean.len();
        let (mean, weight) = (&self.mean, &self.weight);
        let total = self.total_weight;
        let (min, max) = (self.min, self.max);
        if n == 1 {
            let width = max - min;
            return if x < min {
                0.0
            } else if x > max {
                1.0
            } else if x - min <= width {
                0.5
            } else {
                (x - min) / (max - min)
            };
        }
        if x < min {
            return 0.0;
        }
        if x > max {
            return 1.0;
        }
        if x < mean[0] {
            return if mean[0] - min > 0.0 {
                if x == min {
                    0.5 / total
                } else {
                    (1.0 + (x - min) / (mean[0] - min) * (weight[0] / 2.0 - 1.0)) / total
                }
            } else {
                0.0
            };
        }
        if x > mean[n - 1] {
            return if max - mean[n - 1] > 0.0 {
                if x == max {
                    1.0 - 0.5 / total
                } else {
                    let dq = (1.0 + (max - x) / (max - mean[n - 1]) * (weight[n - 1] / 2.0 - 1.0))
                        / total;
                    1.0 - dq
                }
            } else {
                1.0
            };
        }
        let mut weight_so_far = 0.0;
        let mut it = 0;
        while it + 1 < n {
            if mean[it] == x {
                let mut dw = 0.0;
                while it < n && mean[it] == x {
                    dw += weight[it];
                    it += 1;
                }
                return (weight_so_far + dw / 2.0) / total;
            } else if mean[it] <= x && x < mean[it + 1] {
                if mean[it + 1] - mean[it] > 0.0 {
                    let mut left_excluded = 0.0;
                    let mut right_excluded = 0.0;
                    if weight[it] == 1.0 {
                        if weight[it + 1] == 1.0 {
                            return (weight_so_far + 1.0) / total;
                        }
                        left_excluded = 0.5;
                    } else if weight[it + 1] == 1.0 {
                        right_excluded = 0.5;
                    }
                    let dw = (weight[it] + weight[it + 1]) / 2.0;
                    let left = mean[it];
                    let right = mean[it + 1];
                    let dw_no_singleton = dw - left_excluded - right_excluded;
                    let base = weight_so_far + weight[it] / 2.0 + left_excluded;
                    return (base + dw_no_singleton * (x - left) / (right - left)) / total;
                }
                let dw = (weight[it] + weight[it + 1]) / 2.0;
                return (weight_so_far + dw) / total;
            }
            weight_so_far += weight[it];
            it += 1;
        }
        1.0 - 0.5 / total
    }

    /// Returns the estimated heap footprint of this digest in bytes.
    #[must_use]
    pub fn estimated_bytes(&self) -> u64 {
        let f = core::mem::size_of::<f64>();
        let cap = self.mean.capacity()
            + self.weight.capacity()
            + self.temp_mean.capacity()
            + self.temp_weight.capacity()
            + self.inc_mean.capacity()
            + self.inc_weight.capacity()
            + self.out_mean.capacity()
            + self.out_weight.capacity();
        (core::mem::size_of::<Self>() + cap * f + self.order.capacity() * 4) as u64
    }
}

#[cfg(test)]
mod tests {
    use super::TDigest;

    /// Values of a request run against the reference implementation (one shard, 300 values,
    /// enough for the digest to merge centroids).
    fn series() -> Vec<f64> {
        (0..300)
            .map(|i| f64::from((i * 37) % 1000) / 10.0)
            .collect()
    }

    fn digest(compression: f64) -> TDigest {
        let mut td = TDigest::new(compression);
        for v in series() {
            td.push(v);
        }
        td.reduced()
    }

    #[test]
    fn percentiles_follow_the_reference_after_a_reduce() {
        let mut td = digest(100.0);
        for (p, expected) in [
            (1.0, 2.8),
            (10.0, 10.488_095_238_095_239),
            (25.0, 25.697_619_047_619_05),
            (50.0, 50.798_048_780_487_8),
            (75.0, 75.971_428_571_428_56),
            (90.0, 91.064_285_714_285_7),
            (99.0, 99.7),
        ] {
            assert_eq!(td.quantile(p), Some(expected), "p{p}");
        }
    }

    #[test]
    fn small_compression_merges_like_the_reference() {
        let mut td = digest(20.0);
        assert_eq!(td.quantile(10.0), Some(10.575_440_313_111_542));
        assert_eq!(td.quantile(50.0), Some(50.779_505_410_654_84));
        assert_eq!(td.quantile(90.0), Some(91.286_216_216_216_19));
    }

    #[test]
    fn ranks_follow_the_reference() {
        let mut td = digest(100.0);
        assert_eq!(td.cdf_percent(20.0), Some(19.481_981_981_981_98));
        assert_eq!(td.cdf_percent(50.0), Some(49.205_053_449_951_42));
        assert_eq!(td.cdf_percent(80.0), Some(79.0));
    }

    #[test]
    fn median_absolute_deviation_follows_the_reference() {
        let mad = crate::percentiles::median_absolute_deviation(&series(), 1000.0);
        assert_eq!(mad, Some(25.700_000_000_000_003));
    }
}
