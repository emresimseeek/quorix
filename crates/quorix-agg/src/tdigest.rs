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
    total_weight: f64,
    unmerged_weight: f64,
    merge_count: u64,
    min: f64,
    max: f64,
    // Scratch space reused by every merge.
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
            total_weight: 0.0,
            unmerged_weight: 0.0,
            merge_count: 0,
            min: f64::INFINITY,
            max: f64::NEG_INFINITY,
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

    /// Upper bound on additional heap bytes that the next [`Self::push`] call may allocate.
    #[must_use]
    pub(crate) fn next_push_bytes(&self, value: f64) -> u64 {
        if !value.is_finite() {
            return 0;
        }
        let temp_grow = if self.temp_mean.len() == self.temp_mean.capacity() {
            let cur = self.temp_mean.capacity();
            let next = cur.max(4).saturating_mul(2);
            (next - cur).saturating_mul(core::mem::size_of::<f64>()) as u64
        } else {
            0
        };
        let merge_grow = if self.temp_mean.len() + self.mean.len() + 1 >= self.buffer_size {
            let total = self.temp_mean.len() + self.mean.len();
            let order_g = total.saturating_sub(self.order.capacity()) * 4;
            let out_g = total
                .saturating_sub(self.out_mean.capacity())
                .max(total.saturating_sub(self.out_weight.capacity()))
                * 16;
            let mean_g = total
                .saturating_sub(self.mean.capacity())
                .max(total.saturating_sub(self.weight.capacity()))
                * 16;
            (order_g + out_g + mean_g) as u64
        } else {
            0
        };
        temp_grow.saturating_add(merge_grow)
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
        let mut rest = values;
        while !rest.is_empty() {
            let used = self.temp_mean.len() + self.mean.len() + 1;
            let free = self.buffer_size.saturating_sub(used);
            if free == 0 {
                // The next finite value empties the buffer first.
                self.push(rest[0]);
                rest = &rest[1..];
                continue;
            }
            let (part, later) = rest.split_at(free.min(rest.len()));
            rest = later;
            if part.iter().all(|v| v.is_finite()) {
                self.temp_mean.extend_from_slice(part);
                self.unmerged_weight += part.len() as f64;
                for &v in part {
                    if v < self.min {
                        self.min = v;
                    }
                    if v > self.max {
                        self.max = v;
                    }
                }
            } else {
                for &v in part {
                    self.push(v);
                }
            }
        }
    }

    #[inline]
    pub(crate) fn push_masked_f64_slice(
        &mut self,
        values: &[f64; MICRO_BATCH_DOCS],
        presence: &[u64; MICRO_BATCH_WORDS],
    ) {
        let mut packed = [0.0_f64; 64];
        for (block, &bits) in values.as_chunks::<64>().0.iter().zip(presence) {
            if bits == u64::MAX {
                self.push_f64_slice(block);
                continue;
            }
            let (mut w, mut n) = (bits, 0);
            while w != 0 {
                packed[n] = block[w.trailing_zeros() as usize];
                n += 1;
                w &= w - 1;
            }
            self.push_f64_slice(&packed[..n]);
        }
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
            let mut values = std::mem::take(&mut self.temp_mean);
            self.merge_units(&mut values, backwards, compression);
            values.clear();
            self.temp_mean = values;
            self.merge_count += 1;
            self.unmerged_weight = 0.0;
        }
    }

    /// Combines new observations of weight one (sorted in place) with the live centroids. Gives
    /// bit for bit what [`Self::merge_centroids`] gives for them.
    fn merge_units(&mut self, values: &mut Vec<f64>, run_backwards: bool, compression: f64) {
        let unmerged = values.len() as f64;
        if !self.mean.is_sorted() {
            // Rounding of a mean may put two neighbours out of order by one step.
            let mut weights = vec![1.0; values.len()];
            self.merge_centroids(values, &mut weights, unmerged, run_backwards, compression);
            return;
        }
        // Stable, because `0.0` and `-0.0` are equal and keep their order.
        values.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let mean = std::mem::take(&mut self.mean);
        let weight = std::mem::take(&mut self.weight);
        let count = values.len() + mean.len();
        self.total_weight += unmerged;
        if run_backwards {
            let (mut v, mut c) = (values.len(), mean.len());
            let merged = std::iter::from_fn(|| {
                // Of equal means the observation comes first in ascending order, so last here.
                if c > 0 && (v == 0 || mean[c - 1] >= values[v - 1]) {
                    c -= 1;
                    Some((mean[c], weight[c]))
                } else if v > 0 {
                    v -= 1;
                    Some((values[v], 1.0))
                } else {
                    None
                }
            });
            self.absorb(merged, count, true, compression);
        } else {
            let (mut v, mut c) = (0, 0);
            let merged = std::iter::from_fn(|| {
                if v < values.len() && (c == mean.len() || values[v] <= mean[c]) {
                    v += 1;
                    Some((values[v - 1], 1.0))
                } else if c < mean.len() {
                    c += 1;
                    Some((mean[c - 1], weight[c - 1]))
                } else {
                    None
                }
            });
            self.absorb(merged, count, false, compression);
        }
        // Their memory serves the next merge.
        self.out_mean = mean;
        self.out_weight = weight;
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
        let mut order = std::mem::take(&mut self.order);
        order.clear();
        order.extend(0..count as u32);
        {
            let vals = &*incoming_mean;
            order.sort_by(|&a, &b| {
                vals[a as usize]
                    .partial_cmp(&vals[b as usize])
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
        }
        self.total_weight += unmerged_weight;
        if run_backwards {
            order.reverse();
        }
        let merged = order
            .iter()
            .map(|&ix| (incoming_mean[ix as usize], incoming_weight[ix as usize]));
        self.absorb(merged, count, run_backwards, compression);
        self.order = order;
    }

    /// Replaces the live centroids by those made from `merged`: `count` means with their weights
    /// in the direction of the run.
    fn absorb(
        &mut self,
        mut merged: impl Iterator<Item = (f64, f64)>,
        count: usize,
        run_backwards: bool,
        compression: f64,
    ) {
        let total = self.total_weight;
        let normalizer = compression / z_value(compression, total);

        self.out_mean.clear();
        self.out_weight.clear();
        let Some((mut last_mean, mut last_weight)) = merged.next() else {
            return;
        };
        let mut w_so_far = 0.0_f64;
        let mut size_before = max_size(w_so_far / total, normalizer);
        for (i, (mean, weight)) in merged.enumerate() {
            let proposed = last_weight + weight;
            let q2 = (w_so_far + proposed) / total;
            // The first and the last one stay on their own.
            let add_this = i != 0
                && i + 2 != count
                && proposed <= total * size_before.min(max_size(q2, normalizer));
            if add_this {
                last_weight = proposed;
                last_mean += (mean - last_mean) * weight / last_weight;
            } else {
                w_so_far += last_weight;
                size_before = max_size(w_so_far / total, normalizer);
                self.out_mean.push(last_mean);
                self.out_weight.push(last_weight);
                (last_mean, last_weight) = (mean, weight);
            }
        }
        self.out_mean.push(last_mean);
        self.out_weight.push(last_weight);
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
        let mut in_mean: Vec<f64> = Vec::new();
        let mut in_weight: Vec<f64> = Vec::new();
        for part in parts {
            let mut copy = (*part).clone();
            copy.compress();
            in_mean.extend_from_slice(&copy.mean);
            in_weight.extend_from_slice(&copy.weight);
        }
        Self::from_centroids(in_mean, in_weight, requested)
    }

    /// [`Self::reduced_many`] for the centroids of parts that are compressed already, one part
    /// after the other.
    pub(crate) fn from_centroids(
        mut in_mean: Vec<f64>,
        mut in_weight: Vec<f64>,
        requested: f64,
    ) -> Self {
        let mut merged = Self::new(requested);
        if in_mean.is_empty() {
            return merged;
        }
        let total: f64 = in_weight.iter().sum();
        let compression = merged.public_compression;
        merged.merge_centroids(&mut in_mean, &mut in_weight, total, false, compression);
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

    /// The digest of `values` made with the general merge for every full buffer.
    fn general(values: &[f64], compression: f64) -> TDigest {
        let mut td = TDigest::new(compression);
        let mut buffer: Vec<f64> = Vec::new();
        let flush = |td: &mut TDigest, buffer: &mut Vec<f64>| {
            let backwards = td.merge_count % 2 == 1;
            let mut weights = vec![1.0; buffer.len()];
            let (new, internal) = (buffer.len() as f64, td.internal_compression);
            td.merge_centroids(buffer, &mut weights, new, backwards, internal);
            td.merge_count += 1;
            buffer.clear();
        };
        for &v in values {
            if buffer.len() + td.mean.len() + 1 >= td.buffer_size {
                flush(&mut td, &mut buffer);
            }
            buffer.push(v);
            td.min = if v < td.min { v } else { td.min };
            td.max = if v > td.max { v } else { td.max };
        }
        flush(&mut td, &mut buffer);
        td
    }

    #[test]
    fn merging_sorted_runs_gives_the_same_bits_as_the_general_merge() {
        let n = 20_000_u64;
        let random = |i: u64| {
            let x = i.wrapping_mul(0x9E37_79B9_7F4A_7C15);
            ((x ^ (x >> 29)) % 1_000_003) as f64 / 7.0
        };
        let shapes: [(&str, Vec<f64>); 6] = [
            ("sorted", (0..n).map(|i| i as f64 / 3.0).collect()),
            ("reversed", (0..n).rev().map(|i| i as f64 / 3.0).collect()),
            ("random", (0..n).map(random).collect()),
            (
                "few",
                (0..n).map(|i| (random(i) as u64 % 5) as f64).collect(),
            ),
            ("equal", vec![0.1; n as usize]),
            (
                "zeros",
                (0..n)
                    .map(|i| [0.0, -0.0, 1.0, -1.0][random(i) as usize % 4])
                    .collect(),
            ),
        ];
        let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        for (name, values) in &shapes {
            for compression in [20.0, 100.0, 1000.0] {
                let expected = general(values, compression);
                let mut slice = TDigest::new(compression);
                for part in values.chunks(777) {
                    slice.push_f64_slice(part);
                }
                let mut single = TDigest::new(compression);
                values.iter().for_each(|&v| single.push(v));
                for td in [&mut slice, &mut single] {
                    td.merge_new_values(false, td.internal_compression);
                    assert_eq!(bits(&td.mean), bits(&expected.mean), "{name} {compression}");
                    assert_eq!(bits(&td.weight), bits(&expected.weight), "{name}");
                    assert_eq!(td.min.to_bits(), expected.min.to_bits(), "{name}");
                    assert_eq!(td.max.to_bits(), expected.max.to_bits(), "{name}");
                    assert_eq!(td.merge_count, expected.merge_count, "{name}");
                }
            }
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

    #[test]
    fn from_centroids_merges_with_public_compression() {
        let mut means = Vec::new();
        let mut weights = Vec::new();
        for shard in 0..6 {
            let mut td = TDigest::new(100.0);
            for i in (shard..300).step_by(6) {
                td.push(f64::from(i));
            }
            for c in td.centroids() {
                means.push(c.mean);
                weights.push(c.weight);
            }
        }
        let mut merged = TDigest::from_centroids(means, weights, 100.0);
        assert_eq!(merged.quantile(5.0), Some(14.5));
        assert_eq!(merged.quantile(95.0), Some(284.5));
    }
}
