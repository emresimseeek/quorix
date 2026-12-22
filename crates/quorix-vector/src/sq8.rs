//! Centroid-centered symmetric SQ8 scalar quantizer (`4x` compression).
//!
//! Each centered/rotated coordinate is stored as a signed 8-bit value in `[-127, 127]` (biased by
//! 128) with a per-vector scale in a parallel 8-byte [`RaBitQFactors`] array:
//! `f_add = ‖v_r‖²`, `f_rescale = max(|v_r|) / 127`.

use crate::quant_query::QuantizedQueryU8;
use crate::rabitq::RaBitQFactors;
use crate::rotation::CentroidRotator;
use crate::simd_dot::{SimdDotBackend, dot_u8_u8_with_sum_a};
use crate::{DistanceMetric, VectorError, dot_f32, validate_flat_len};

/// Query-side precomputed state for integer SIMD SQ8 distance estimation.
#[derive(Debug, Clone)]
pub struct Sq8SimdQuery {
    backend: SimdDotBackend,
    q_norm_sq_centered: f32,
    q_norm_sq: f32,
    q_dot_centroid: f32,
    centroid_norm_sq: f32,
    query_centered: QuantizedQueryU8,
    centroid: QuantizedQueryU8,
}

impl Sq8SimdQuery {
    /// Selected integer dot-product SIMD backend.
    #[must_use]
    pub fn backend(&self) -> SimdDotBackend {
        self.backend
    }
}

/// Query-side precomputed state for asymmetric SQ8 distance estimation.
#[derive(Debug, Clone)]
pub struct Sq8PreparedQuery {
    q_centered_rot: Vec<f32>,
    q_norm_sq_centered: f32,
    q_norm_sq: f32,
    q_dot_centroid: f32,
    centroid_norm_sq: f32,
}

/// Flat SQ8 code store with per-vector scales in a parallel SoA factor array.
#[derive(Debug, Clone)]
pub struct Sq8Store {
    rotator: CentroidRotator,
    dim: usize,
    /// Flat row-major codes: vector `i` occupies `codes[i * dim .. (i + 1) * dim]`.
    codes: Vec<u8>,
    /// Parallel SoA factors: `f_add = ‖v_r‖²`, `f_rescale = scale`.
    factors: Vec<RaBitQFactors>,
}

impl Sq8Store {
    /// Creates an empty SQ8 store using `rotator` for centering/rotation.
    #[must_use]
    pub fn new(rotator: CentroidRotator) -> Self {
        let dim = rotator.dim();
        Self {
            rotator,
            dim,
            codes: Vec::new(),
            factors: Vec::new(),
        }
    }

    /// Reconstructs an SQ8 store from pre-encoded codes and parallel SoA factors (zero FHT).
    pub fn from_parts(
        rotator: CentroidRotator,
        codes: Vec<u8>,
        factors: Vec<RaBitQFactors>,
    ) -> Result<Self, VectorError> {
        let dim = rotator.dim();
        let expected = factors.len().checked_mul(dim).ok_or_else(|| {
            VectorError::InvalidHnswFormat("SQ8 codes byte length overflow".to_owned())
        })?;
        if codes.len() != expected {
            return Err(VectorError::InvalidHnswFormat(format!(
                "SQ8 codes length {} does not match expected {expected}",
                codes.len()
            )));
        }
        Ok(Self {
            rotator,
            dim,
            codes,
            factors,
        })
    }

    /// Fits the centroid on up to the first `10_000` flat row-major vectors and encodes all rows.
    pub fn build_from_flat(
        flat: &[f32],
        dim: usize,
        block_size: usize,
        seed: u64,
    ) -> Result<Self, VectorError> {
        let count = validate_flat_len(flat, dim)?;
        let rotator =
            CentroidRotator::fit_from_iter(dim, block_size, seed, flat.chunks_exact(dim))?;
        let mut store = Self::new(rotator);
        store.codes = Vec::with_capacity(count * dim);
        store.factors = Vec::with_capacity(count);
        let mut scratch = vec![0.0f32; dim];
        for vector in flat.chunks_exact(dim) {
            store.encode_into(vector, &mut scratch)?;
        }
        Ok(store)
    }

    /// Appends one vector to the store and returns its index.
    pub fn encode(&mut self, vector: &[f32]) -> Result<usize, VectorError> {
        let mut scratch = vec![0.0f32; self.dim];
        self.encode_into(vector, &mut scratch)
    }

    /// Appends a batch of vectors from an iterator of slices.
    pub fn encode_batch<'a, I>(&mut self, vectors: I) -> Result<(), VectorError>
    where
        I: IntoIterator<Item = &'a [f32]>,
    {
        let mut scratch = vec![0.0f32; self.dim];
        for vector in vectors {
            self.encode_into(vector, &mut scratch)?;
        }
        Ok(())
    }

    fn encode_into(&mut self, vector: &[f32], scratch: &mut [f32]) -> Result<usize, VectorError> {
        if vector.len() != self.dim || scratch.len() != self.dim {
            return Err(VectorError::DimensionMismatch {
                expected: self.dim,
                actual: vector.len().min(scratch.len()),
            });
        }
        self.rotator.rotate_centered_into(vector, scratch)?;
        let norm_sq = dot_f32(scratch, scratch);
        let max_abs = scratch.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
        let index = self.factors.len();

        if max_abs == 0.0 || !max_abs.is_finite() {
            self.codes.extend(std::iter::repeat_n(128u8, self.dim));
            self.factors.push(RaBitQFactors::new(0.0, 0.0));
            return Ok(index);
        }

        let scale = max_abs / 127.0;
        for &value in scratch.iter() {
            let quantized = (value / scale).round().clamp(-127.0, 127.0) as i32 + 128;
            self.codes.push(quantized as u8);
        }
        self.factors.push(RaBitQFactors::new(norm_sq, scale));
        Ok(index)
    }

    /// Rotation/centroid state used by this store.
    #[must_use]
    pub fn rotator(&self) -> &CentroidRotator {
        &self.rotator
    }

    /// Vector dimension.
    #[must_use]
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Number of stored vectors.
    #[must_use]
    pub fn len(&self) -> usize {
        self.factors.len()
    }

    /// Returns whether the store is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.factors.is_empty()
    }

    /// Flat SQ8 code bytes for all vectors.
    #[must_use]
    pub fn codes(&self) -> &[u8] {
        &self.codes
    }

    /// Code bytes for one vector.
    #[must_use]
    pub fn code(&self, index: usize) -> &[u8] {
        let start = index * self.dim;
        &self.codes[start..start + self.dim]
    }

    /// Parallel SoA factors (`f_add = ‖v_r‖²`, `f_rescale = scale`).
    #[must_use]
    pub fn factors(&self) -> &[RaBitQFactors] {
        &self.factors
    }

    /// Heap footprint of the code and factor arrays in bytes.
    #[must_use]
    pub fn memory_footprint_bytes(&self) -> usize {
        self.codes.capacity() + self.factors.capacity() * std::mem::size_of::<RaBitQFactors>()
    }

    /// Prepares query-side rotated state for asymmetric SQ8 estimation.
    pub fn prepare_query(&self, query: &[f32]) -> Result<Sq8PreparedQuery, VectorError> {
        if query.len() != self.dim {
            return Err(VectorError::DimensionMismatch {
                expected: self.dim,
                actual: query.len(),
            });
        }
        let q_centered_rot = self.rotator.rotate_centered(query)?;
        let q_norm_sq_centered = dot_f32(&q_centered_rot, &q_centered_rot);
        let q_norm_sq = dot_f32(query, query);
        let q_dot_centroid = dot_f32(query, self.rotator.centroid());
        let centroid_norm_sq = dot_f32(self.rotator.centroid(), self.rotator.centroid());
        Ok(Sq8PreparedQuery {
            q_centered_rot,
            q_norm_sq_centered,
            q_norm_sq,
            q_dot_centroid,
            centroid_norm_sq,
        })
    }

    #[inline]
    fn dot_centered(&self, prepared: &Sq8PreparedQuery, index: usize) -> f32 {
        let scale = self.factors[index].f_rescale;
        let code = self.code(index);
        let mut accum = 0.0f32;
        for (&q, &c) in prepared.q_centered_rot.iter().zip(code.iter()) {
            accum += q * (f32::from(c) - 128.0);
        }
        scale * accum
    }

    #[inline]
    fn dot_centroid(&self, index: usize) -> f32 {
        let scale = self.factors[index].f_rescale;
        let code = self.code(index);
        let centroid_rotated = self.rotator.centroid_rotated();
        let mut accum = 0.0f32;
        for (&c_rot, &c) in centroid_rotated.iter().zip(code.iter()) {
            accum += c_rot * (f32::from(c) - 128.0);
        }
        scale * accum
    }

    /// Asymmetric centered inner product `⟨q - c, o - c⟩`.
    #[must_use]
    pub fn estimate_centered_inner_product(
        &self,
        prepared: &Sq8PreparedQuery,
        index: usize,
    ) -> f32 {
        self.dot_centered(prepared, index)
    }

    /// Asymmetric original inner product `⟨q, o⟩`.
    #[must_use]
    pub fn estimate_inner_product(&self, prepared: &Sq8PreparedQuery, index: usize) -> f32 {
        self.dot_centered(prepared, index) + self.dot_centroid(index) + prepared.q_dot_centroid
    }

    /// Asymmetric squared L2 distance estimate `‖q - o‖²`.
    #[must_use]
    pub fn estimate_l2_squared(&self, prepared: &Sq8PreparedQuery, index: usize) -> f32 {
        let factors = self.factors[index];
        let dot_centered = self.dot_centered(prepared, index);
        let estimate = prepared.q_norm_sq_centered + factors.f_add - 2.0 * dot_centered;
        estimate.max(0.0)
    }

    /// Asymmetric L2 distance estimate `‖q - o‖`.
    #[must_use]
    pub fn estimate_l2(&self, prepared: &Sq8PreparedQuery, index: usize) -> f32 {
        self.estimate_l2_squared(prepared, index).sqrt()
    }

    /// Asymmetric cosine similarity estimate `⟨q, o⟩ / (‖q‖ ‖o‖)`.
    #[must_use]
    pub fn estimate_cosine_similarity(&self, prepared: &Sq8PreparedQuery, index: usize) -> f32 {
        let factors = self.factors[index];
        let dot_centered = self.dot_centered(prepared, index);
        let dot_centroid = self.dot_centroid(index);
        let inner_product = dot_centered + dot_centroid + prepared.q_dot_centroid;
        let o_norm_sq = (factors.f_add + 2.0 * dot_centroid + prepared.centroid_norm_sq).max(0.0);
        let denominator = (prepared.q_norm_sq * o_norm_sq).sqrt();
        if denominator <= 1.0e-20 {
            0.0
        } else {
            (inner_product / denominator).clamp(-1.0, 1.0)
        }
    }

    /// Asymmetric cosine distance estimate `1 - cosine_similarity`.
    #[must_use]
    pub fn estimate_cosine_distance(&self, prepared: &Sq8PreparedQuery, index: usize) -> f32 {
        1.0 - self.estimate_cosine_similarity(prepared, index)
    }

    /// Returns a higher-is-better score for `metric` (negated squared L2 for [`DistanceMetric::L2`]).
    #[must_use]
    pub fn score(&self, prepared: &Sq8PreparedQuery, index: usize, metric: DistanceMetric) -> f32 {
        match metric {
            DistanceMetric::L2 => -self.estimate_l2_squared(prepared, index),
            DistanceMetric::InnerProduct => self.estimate_inner_product(prepared, index),
            DistanceMetric::Cosine => self.estimate_cosine_similarity(prepared, index),
        }
    }

    /// Scans all stored codes with asymmetric estimates and returns the top `k` candidates.
    pub fn search_top_k(
        &self,
        query: &[f32],
        k: usize,
        metric: DistanceMetric,
    ) -> Result<Vec<(usize, f32)>, VectorError> {
        let prepared = self.prepare_query(query)?;
        let mut scored: Vec<(usize, f32)> = (0..self.len())
            .map(|index| (index, self.score(&prepared, index, metric)))
            .collect();
        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        scored.truncate(k);
        Ok(scored)
    }

    /// Prepares an integer SIMD SQ8 query using [`SimdDotBackend::detect`].
    pub fn prepare_query_simd(&self, query: &[f32]) -> Result<Sq8SimdQuery, VectorError> {
        self.prepare_query_simd_with_backend(query, SimdDotBackend::detect())
    }

    /// Prepares an integer SIMD SQ8 query with an explicit `backend`.
    pub fn prepare_query_simd_with_backend(
        &self,
        query: &[f32],
        backend: SimdDotBackend,
    ) -> Result<Sq8SimdQuery, VectorError> {
        if query.len() != self.dim {
            return Err(VectorError::DimensionMismatch {
                expected: self.dim,
                actual: query.len(),
            });
        }
        let q_centered_rot = self.rotator.rotate_centered(query)?;
        let q_norm_sq_centered = dot_f32(&q_centered_rot, &q_centered_rot);
        let q_norm_sq = dot_f32(query, query);
        let q_dot_centroid = dot_f32(query, self.rotator.centroid());
        let centroid_norm_sq = dot_f32(self.rotator.centroid(), self.rotator.centroid());
        let query_centered = QuantizedQueryU8::from_rotated(&q_centered_rot)?;
        let centroid = QuantizedQueryU8::from_rotated(self.rotator.centroid_rotated())?;
        Ok(Sq8SimdQuery {
            backend,
            q_norm_sq_centered,
            q_norm_sq,
            q_dot_centroid,
            centroid_norm_sq,
            query_centered,
            centroid,
        })
    }

    #[inline]
    fn dot_quant_simd(
        &self,
        query: &QuantizedQueryU8,
        backend: SimdDotBackend,
        index: usize,
    ) -> f32 {
        let scale = self.factors[index].f_rescale;
        let accum = dot_u8_u8_with_sum_a(self.code(index), query.values(), backend);
        scale * query.reconstruct_sq8_dot(accum)
    }

    /// SIMD SQ8 centered inner product estimate `⟨q - c, o - c⟩`.
    #[must_use]
    pub fn estimate_centered_inner_product_simd(
        &self,
        prepared: &Sq8SimdQuery,
        index: usize,
    ) -> f32 {
        self.dot_quant_simd(&prepared.query_centered, prepared.backend, index)
    }

    /// SIMD SQ8 original inner product estimate `⟨q, o⟩`.
    #[must_use]
    pub fn estimate_inner_product_simd(&self, prepared: &Sq8SimdQuery, index: usize) -> f32 {
        self.dot_quant_simd(&prepared.query_centered, prepared.backend, index)
            + self.dot_quant_simd(&prepared.centroid, prepared.backend, index)
            + prepared.q_dot_centroid
    }

    /// SIMD SQ8 squared L2 distance estimate `‖q - o‖²`.
    #[must_use]
    pub fn estimate_l2_squared_simd(&self, prepared: &Sq8SimdQuery, index: usize) -> f32 {
        let factors = self.factors[index];
        let dot_centered = self.dot_quant_simd(&prepared.query_centered, prepared.backend, index);
        (prepared.q_norm_sq_centered + factors.f_add - 2.0 * dot_centered).max(0.0)
    }

    /// SIMD SQ8 L2 distance estimate `‖q - o‖`.
    #[must_use]
    pub fn estimate_l2_simd(&self, prepared: &Sq8SimdQuery, index: usize) -> f32 {
        self.estimate_l2_squared_simd(prepared, index).sqrt()
    }

    /// SIMD SQ8 cosine similarity estimate `⟨q, o⟩ / (‖q‖ ‖o‖)`.
    #[must_use]
    pub fn estimate_cosine_similarity_simd(&self, prepared: &Sq8SimdQuery, index: usize) -> f32 {
        let factors = self.factors[index];
        let dot_centered = self.dot_quant_simd(&prepared.query_centered, prepared.backend, index);
        let dot_centroid = self.dot_quant_simd(&prepared.centroid, prepared.backend, index);
        let inner_product = dot_centered + dot_centroid + prepared.q_dot_centroid;
        let o_norm_sq = (factors.f_add + 2.0 * dot_centroid + prepared.centroid_norm_sq).max(0.0);
        let denominator = (prepared.q_norm_sq * o_norm_sq).sqrt();
        if denominator <= 1.0e-20 {
            0.0
        } else {
            (inner_product / denominator).clamp(-1.0, 1.0)
        }
    }

    /// SIMD SQ8 cosine distance estimate `1 - cosine_similarity`.
    #[must_use]
    pub fn estimate_cosine_distance_simd(&self, prepared: &Sq8SimdQuery, index: usize) -> f32 {
        1.0 - self.estimate_cosine_similarity_simd(prepared, index)
    }

    /// Higher-is-better score for `metric` using integer SIMD SQ8 kernels.
    #[must_use]
    pub fn score_simd(&self, prepared: &Sq8SimdQuery, index: usize, metric: DistanceMetric) -> f32 {
        match metric {
            DistanceMetric::L2 => -self.estimate_l2_squared_simd(prepared, index),
            DistanceMetric::InnerProduct => self.estimate_inner_product_simd(prepared, index),
            DistanceMetric::Cosine => self.estimate_cosine_similarity_simd(prepared, index),
        }
    }

    /// Scans all SQ8 codes using [`SimdDotBackend::detect`].
    pub fn search_top_k_simd(
        &self,
        query: &[f32],
        k: usize,
        metric: DistanceMetric,
    ) -> Result<Vec<(usize, f32)>, VectorError> {
        self.search_top_k_simd_with_backend(query, k, metric, SimdDotBackend::detect())
    }

    /// Scans all SQ8 codes using an explicit `backend`.
    pub fn search_top_k_simd_with_backend(
        &self,
        query: &[f32],
        k: usize,
        metric: DistanceMetric,
        backend: SimdDotBackend,
    ) -> Result<Vec<(usize, f32)>, VectorError> {
        let prepared = self.prepare_query_simd_with_backend(query, backend)?;
        let mut scored: Vec<(usize, f32)> = (0..self.len())
            .map(|index| (index, self.score_simd(&prepared, index, metric)))
            .collect();
        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        scored.truncate(k);
        Ok(scored)
    }
}

#[cfg(test)]
mod tests {
    use super::Sq8Store;
    use crate::DistanceMetric;
    use crate::rabitq::RaBitQBits;
    use crate::rabitq::RaBitQStore;
    use crate::rotation::CentroidRotator;

    #[test]
    fn sq8_encodes_and_preserves_zero_and_memory_layout() {
        let dim = if cfg!(miri) { 64 } else { 256 };
        let ones = vec![1.0f32; dim];
        let zeros = vec![0.0f32; dim];
        let mut store = Sq8Store::new(CentroidRotator::new(dim, 128, 5).expect("rotator"));
        store.encode(&zeros).expect("encode zero");
        store.encode(&ones).expect("encode ones");
        assert_eq!(store.len(), 2);
        assert_eq!(store.codes().len(), 2 * dim);
        assert_eq!(store.factors().len(), 2);
        assert!(store.code(0).iter().all(|&b| b == 128));
        assert_eq!(store.factors()[0].f_rescale, 0.0);
        assert!(store.factors()[1].f_rescale > 0.0);
        let prepared = store.prepare_query(&ones).expect("prepare");
        assert!(store.estimate_l2_squared(&prepared, 1).is_finite());
        assert!(store.estimate_cosine_similarity(&prepared, 1).is_finite());
        let results = store
            .search_top_k(&ones, 1, DistanceMetric::L2)
            .expect("search");
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].0, 1);
    }

    #[test]
    fn sq8_memory_is_smaller_than_rabitq_one_bit_plus_factors_ratio() {
        // 1-byte/dim SQ8 + 8-byte factor should be far below FP32 memory.
        let dim = if cfg!(miri) { 64 } else { 768 };
        let flat: Vec<f32> = (0..dim).map(|i| ((i as f32) * 0.13).sin()).collect();
        let sq8 = Sq8Store::build_from_flat(&flat, dim, 256, 1).expect("sq8");
        let raw_sq8 = dim + 8;
        assert_eq!(
            sq8.memory_footprint_bytes(),
            sq8.codes().len() + sq8.factors().len() * 8
        );
        assert!(sq8.memory_footprint_bytes() <= raw_sq8 * 2);
        let bits = RaBitQBits::One;
        let rabitq = RaBitQStore::build_from_flat(&flat, dim, bits, 256, 1).expect("rabitq");
        assert_eq!(rabitq.bytes_per_vector(), dim / 8);
    }
}
