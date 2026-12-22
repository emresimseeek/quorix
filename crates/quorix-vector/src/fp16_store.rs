//! Centroid-centered FP16 scalar quantizer (`2x` compression).
//!
//! Vectors are centered and rotated (`v_r = P(o - c)`) and each coordinate is stored as an IEEE
//! 754 binary16 value using the pure safe Rust conversion routines in [`crate::f16`].

use crate::f16::{f16_bits_to_f32, f32_to_f16_bits};
use crate::rotation::CentroidRotator;
use crate::simd_exact::{ExactSimdBackend, dot_f32_f16_simd, l2_squared_f32_f16_simd};
use crate::{DistanceMetric, VectorError, dot_f32, validate_flat_len};

/// Query-side precomputed state for asymmetric FP16 distance estimation.
#[derive(Debug, Clone)]
pub struct Fp16PreparedQuery {
    q_centered_rot: Vec<f32>,
    q_norm_sq: f32,
    q_dot_centroid: f32,
    centroid_norm_sq: f32,
}

/// Flat FP16 code store with centroid-centered rotated coordinates.
#[derive(Debug, Clone)]
pub struct Fp16Store {
    rotator: CentroidRotator,
    dim: usize,
    /// Flat row-major binary16 codes: vector `i` occupies `codes[i * dim .. (i + 1) * dim]`.
    codes: Vec<u16>,
}

impl Fp16Store {
    /// Creates an empty FP16 store using `rotator` for centering/rotation.
    #[must_use]
    pub fn new(rotator: CentroidRotator) -> Self {
        let dim = rotator.dim();
        Self {
            rotator,
            dim,
            codes: Vec::new(),
        }
    }

    /// Reconstructs an FP16 store from pre-encoded binary16 codes (zero FHT).
    pub fn from_parts(rotator: CentroidRotator, codes: Vec<u16>) -> Result<Self, VectorError> {
        let dim = rotator.dim();
        if !codes.len().is_multiple_of(dim) {
            return Err(VectorError::InvalidHnswFormat(format!(
                "FP16 codes length {} is not a multiple of dim {dim}",
                codes.len()
            )));
        }
        Ok(Self {
            rotator,
            dim,
            codes,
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
        let index = self.len();
        for &value in scratch.iter() {
            self.codes.push(f32_to_f16_bits(value));
        }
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
        self.codes.len() / self.dim
    }

    /// Returns whether the store is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.codes.is_empty()
    }

    /// Flat binary16 codes for all vectors.
    #[must_use]
    pub fn codes(&self) -> &[u16] {
        &self.codes
    }

    /// Binary16 codes for one vector.
    #[must_use]
    pub fn code(&self, index: usize) -> &[u16] {
        let start = index * self.dim;
        &self.codes[start..start + self.dim]
    }

    /// Heap footprint of the binary16 code array in bytes.
    #[must_use]
    pub fn memory_footprint_bytes(&self) -> usize {
        self.codes.capacity() * std::mem::size_of::<u16>()
    }

    /// Prepares query-side rotated state for asymmetric FP16 estimation.
    pub fn prepare_query(&self, query: &[f32]) -> Result<Fp16PreparedQuery, VectorError> {
        if query.len() != self.dim {
            return Err(VectorError::DimensionMismatch {
                expected: self.dim,
                actual: query.len(),
            });
        }
        let q_centered_rot = self.rotator.rotate_centered(query)?;
        let q_norm_sq = dot_f32(query, query);
        let q_dot_centroid = dot_f32(query, self.rotator.centroid());
        let centroid_norm_sq = dot_f32(self.rotator.centroid(), self.rotator.centroid());
        Ok(Fp16PreparedQuery {
            q_centered_rot,
            q_norm_sq,
            q_dot_centroid,
            centroid_norm_sq,
        })
    }

    /// Asymmetric centered inner product `⟨q - c, o - c⟩`.
    #[must_use]
    pub fn estimate_centered_inner_product(
        &self,
        prepared: &Fp16PreparedQuery,
        index: usize,
    ) -> f32 {
        let code = self.code(index);
        let mut sum = 0.0f32;
        for (&q, &h) in prepared.q_centered_rot.iter().zip(code.iter()) {
            sum += q * f16_bits_to_f32(h);
        }
        sum
    }

    /// Asymmetric original inner product `⟨q, o⟩`.
    #[must_use]
    pub fn estimate_inner_product(&self, prepared: &Fp16PreparedQuery, index: usize) -> f32 {
        let code = self.code(index);
        let centroid_rotated = self.rotator.centroid_rotated();
        let mut sum = 0.0f32;
        for ((&q, &c_rot), &h) in prepared
            .q_centered_rot
            .iter()
            .zip(centroid_rotated.iter())
            .zip(code.iter())
        {
            sum += (q + c_rot) * f16_bits_to_f32(h);
        }
        sum + prepared.q_dot_centroid
    }

    /// Asymmetric squared L2 distance estimate `‖q - o‖²`.
    #[must_use]
    pub fn estimate_l2_squared(&self, prepared: &Fp16PreparedQuery, index: usize) -> f32 {
        let code = self.code(index);
        let mut sum = 0.0f32;
        for (&q, &h) in prepared.q_centered_rot.iter().zip(code.iter()) {
            let diff = q - f16_bits_to_f32(h);
            sum += diff * diff;
        }
        sum.max(0.0)
    }

    /// Asymmetric L2 distance estimate `‖q - o‖`.
    #[must_use]
    pub fn estimate_l2(&self, prepared: &Fp16PreparedQuery, index: usize) -> f32 {
        self.estimate_l2_squared(prepared, index).sqrt()
    }

    /// Asymmetric cosine similarity estimate `⟨q, o⟩ / (‖q‖ ‖o‖)`.
    #[must_use]
    pub fn estimate_cosine_similarity(&self, prepared: &Fp16PreparedQuery, index: usize) -> f32 {
        let code = self.code(index);
        let centroid_rotated = self.rotator.centroid_rotated();
        let mut inner_rot = 0.0f32;
        let mut norm_x = 0.0f32;
        let mut cross = 0.0f32;
        for ((&q, &c_rot), &h) in prepared
            .q_centered_rot
            .iter()
            .zip(centroid_rotated.iter())
            .zip(code.iter())
        {
            let x = f16_bits_to_f32(h);
            inner_rot += (q + c_rot) * x;
            norm_x += x * x;
            cross += c_rot * x;
        }
        let inner_product = inner_rot + prepared.q_dot_centroid;
        let o_norm_sq = (norm_x + 2.0 * cross + prepared.centroid_norm_sq).max(0.0);
        let denominator = (prepared.q_norm_sq * o_norm_sq).sqrt();
        if denominator <= 1.0e-20 {
            0.0
        } else {
            (inner_product / denominator).clamp(-1.0, 1.0)
        }
    }

    /// Asymmetric cosine distance estimate `1 - cosine_similarity`.
    #[must_use]
    pub fn estimate_cosine_distance(&self, prepared: &Fp16PreparedQuery, index: usize) -> f32 {
        1.0 - self.estimate_cosine_similarity(prepared, index)
    }

    /// Returns a higher-is-better score for `metric` (negated squared L2 for [`DistanceMetric::L2`]).
    #[must_use]
    pub fn score(&self, prepared: &Fp16PreparedQuery, index: usize, metric: DistanceMetric) -> f32 {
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

    /// SIMD centered inner product `⟨q - c, o - c⟩` using `backend`.
    #[must_use]
    pub fn estimate_centered_inner_product_simd(
        &self,
        prepared: &Fp16PreparedQuery,
        index: usize,
        backend: ExactSimdBackend,
    ) -> f32 {
        dot_f32_f16_simd(&prepared.q_centered_rot, self.code(index), backend)
    }

    /// SIMD original inner product `⟨q, o⟩` using `backend`.
    #[must_use]
    pub fn estimate_inner_product_simd(
        &self,
        prepared: &Fp16PreparedQuery,
        index: usize,
        backend: ExactSimdBackend,
    ) -> f32 {
        let code = self.code(index);
        let dot_q = dot_f32_f16_simd(&prepared.q_centered_rot, code, backend);
        let dot_c = dot_f32_f16_simd(self.rotator.centroid_rotated(), code, backend);
        dot_q + dot_c + prepared.q_dot_centroid
    }

    /// SIMD squared L2 distance `‖q - o‖²` using `backend`.
    #[must_use]
    pub fn estimate_l2_squared_simd(
        &self,
        prepared: &Fp16PreparedQuery,
        index: usize,
        backend: ExactSimdBackend,
    ) -> f32 {
        l2_squared_f32_f16_simd(&prepared.q_centered_rot, self.code(index), backend).max(0.0)
    }

    /// SIMD L2 distance `‖q - o‖` using `backend`.
    #[must_use]
    pub fn estimate_l2_simd(
        &self,
        prepared: &Fp16PreparedQuery,
        index: usize,
        backend: ExactSimdBackend,
    ) -> f32 {
        self.estimate_l2_squared_simd(prepared, index, backend)
            .sqrt()
    }

    /// SIMD cosine similarity `⟨q, o⟩ / (‖q‖ ‖o‖)` using `backend`.
    #[must_use]
    pub fn estimate_cosine_similarity_simd(
        &self,
        prepared: &Fp16PreparedQuery,
        index: usize,
        backend: ExactSimdBackend,
    ) -> f32 {
        let code = self.code(index);
        let c_rot = self.rotator.centroid_rotated();
        let dot_q = dot_f32_f16_simd(&prepared.q_centered_rot, code, backend);
        let cross = dot_f32_f16_simd(c_rot, code, backend);
        let norm_x = crate::simd_exact::dot_f16_f16_simd(code, code, backend);
        let inner_product = dot_q + cross + prepared.q_dot_centroid;
        let o_norm_sq = (norm_x + 2.0 * cross + prepared.centroid_norm_sq).max(0.0);
        let denominator = (prepared.q_norm_sq * o_norm_sq).sqrt();
        if denominator <= 1.0e-20 {
            0.0
        } else {
            (inner_product / denominator).clamp(-1.0, 1.0)
        }
    }

    /// SIMD cosine distance `1 - cosine_similarity` using `backend`.
    #[must_use]
    pub fn estimate_cosine_distance_simd(
        &self,
        prepared: &Fp16PreparedQuery,
        index: usize,
        backend: ExactSimdBackend,
    ) -> f32 {
        1.0 - self.estimate_cosine_similarity_simd(prepared, index, backend)
    }

    /// Higher-is-better score for `metric` using `backend`.
    #[must_use]
    pub fn score_simd(
        &self,
        prepared: &Fp16PreparedQuery,
        index: usize,
        metric: DistanceMetric,
        backend: ExactSimdBackend,
    ) -> f32 {
        match metric {
            DistanceMetric::L2 => -self.estimate_l2_squared_simd(prepared, index, backend),
            DistanceMetric::InnerProduct => {
                self.estimate_inner_product_simd(prepared, index, backend)
            }
            DistanceMetric::Cosine => {
                self.estimate_cosine_similarity_simd(prepared, index, backend)
            }
        }
    }

    /// Scans all FP16 codes using [`ExactSimdBackend::detect`].
    pub fn search_top_k_simd(
        &self,
        query: &[f32],
        k: usize,
        metric: DistanceMetric,
    ) -> Result<Vec<(usize, f32)>, VectorError> {
        self.search_top_k_simd_with_backend(query, k, metric, ExactSimdBackend::detect())
    }

    /// Scans all FP16 codes using an explicit `backend`.
    pub fn search_top_k_simd_with_backend(
        &self,
        query: &[f32],
        k: usize,
        metric: DistanceMetric,
        backend: ExactSimdBackend,
    ) -> Result<Vec<(usize, f32)>, VectorError> {
        let prepared = self.prepare_query(query)?;
        let mut scored: Vec<(usize, f32)> = (0..self.len())
            .map(|index| (index, self.score_simd(&prepared, index, metric, backend)))
            .collect();
        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        scored.truncate(k);
        Ok(scored)
    }
}

#[cfg(test)]
mod tests {
    use super::Fp16Store;
    use crate::DistanceMetric;
    use crate::f16::f16_bits_to_f32;
    use crate::rotation::CentroidRotator;

    #[test]
    fn fp16_store_roundtrip_and_memory() {
        let dim = if cfg!(miri) { 64 } else { 256 };
        let query: Vec<f32> = (0..dim).map(|i| ((i as f32) * 0.11).sin()).collect();
        let zeros = vec![0.0f32; dim];
        let mut store = Fp16Store::new(CentroidRotator::new(dim, 128, 3).expect("rotator"));
        store.encode(&query).expect("encode query");
        store.encode(&zeros).expect("encode zero");
        assert_eq!(store.len(), 2);
        assert_eq!(store.codes().len(), 2 * dim);
        assert!(store.memory_footprint_bytes() >= store.codes().len() * 2);
        assert!(store.code(1).iter().all(|&h| f16_bits_to_f32(h) == 0.0));
        let prepared = store.prepare_query(&query).expect("prepare");
        let l2 = store.estimate_l2_squared(&prepared, 0);
        // Query is the exact source of vector 0, so FP16 quantization error is tiny.
        assert!((0.0..1.0e-2).contains(&l2));
        assert!(store.estimate_cosine_similarity(&prepared, 0) > 0.99);
        let results = store
            .search_top_k(&query, 1, DistanceMetric::Cosine)
            .expect("search");
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].0, 0);
    }
}
