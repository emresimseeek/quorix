//! 32-vector transposed 64B-aligned FastScan store strictly for flat NRT (`< 10K`) segments
//! and IVF cluster posting lists.

use crate::rabitq::{RaBitQBits, RaBitQFactors, RaBitQStore};
use crate::rotation::CentroidRotator;
use crate::simd_fastscan::{
    CacheLine64, FASTSCAN_BLOCK_ALIGN, FASTSCAN_BLOCK_VECTORS, FastScanBackend,
    bytes_to_cache_lines, cache_lines_as_bytes, fastscan_accumulate_block32,
};
use crate::{DistanceMetric, VectorError, dot_f32, validate_flat_len};

/// Maximum vector count recommended for flat NRT FastScan segments before merge-time promotion
/// to HNSW/Vamana.
pub const NRT_FLAT_FASTSCAN_MAX_VECTORS: usize = 10_000;

/// Quantized 4-bit asymmetric lookup tables (`16` entries per sub-code) for one rotated vector.
#[derive(Debug, Clone)]
pub struct QuantizedLut4 {
    num_subcodes: usize,
    num_pairs: usize,
    total_bias: f32,
    scale: f32,
    luts: Vec<[u8; 16]>,
}

impl QuantizedLut4 {
    /// Builds quantized `u8` 4-bit LUTs from a rotated vector matching `bits` packing order.
    ///
    /// - `One`: 4 coordinates per nibble (`M = dim.div_ceil(4)`)
    /// - `Two`: 2 coordinates per nibble (`M = dim.div_ceil(2)`)
    /// - `Four`: 1 coordinate per nibble (`M = dim`)
    pub fn from_rotated(values: &[f32], bits: RaBitQBits) -> Result<Self, VectorError> {
        if values.is_empty() {
            return Err(VectorError::ZeroDimension);
        }
        let dim = values.len();
        let bit_width = bits.bits();
        let coords_per_nibble = 4 / bit_width;
        let num_subcodes = dim.div_ceil(coords_per_nibble);
        let num_pairs = num_subcodes.div_ceil(2);
        let levels = 1i32 << bit_width;
        let mask = (1u32 << bit_width) - 1;

        let mut float_luts = vec![[0.0f32; 16]; num_subcodes];
        let mut biases = vec![0.0f32; num_subcodes];
        let mut total_bias = 0.0f32;
        let mut max_range = 0.0f32;

        for (subcode, lut) in float_luts.iter_mut().enumerate() {
            let base_coord = subcode * coords_per_nibble;
            let coord_count = coords_per_nibble.min(dim.saturating_sub(base_coord));
            let mut min_v = f32::INFINITY;
            let mut max_v = f32::NEG_INFINITY;
            for (pattern, entry) in lut.iter_mut().enumerate() {
                let mut sum = 0.0f32;
                for offset in 0..coord_count {
                    let level_index = ((pattern as u32) >> (offset * bit_width)) & mask;
                    let level = 2 * level_index as i32 - (levels - 1);
                    sum += values[base_coord + offset] * (level as f32);
                }
                *entry = sum;
                if sum < min_v {
                    min_v = sum;
                }
                if sum > max_v {
                    max_v = sum;
                }
            }
            if !min_v.is_finite() || !max_v.is_finite() {
                min_v = 0.0;
                max_v = 0.0;
            }
            biases[subcode] = min_v;
            total_bias += min_v;
            let range = max_v - min_v;
            if range.is_finite() && range > max_range {
                max_range = range;
            }
        }

        let scale = if max_range <= 1.0e-20 || !max_range.is_finite() {
            0.0
        } else {
            max_range / 255.0
        };
        let inv_scale = if scale == 0.0 { 0.0 } else { 1.0 / scale };

        let mut luts = vec![[0u8; 16]; num_pairs * 2];
        if scale > 0.0 {
            for (subcode, src) in float_luts.iter().enumerate() {
                let bias = biases[subcode];
                let dst = &mut luts[subcode];
                for k in 0..16 {
                    dst[k] = ((src[k] - bias) * inv_scale).round().clamp(0.0, 255.0) as u8;
                }
            }
        }

        Ok(Self {
            num_subcodes,
            num_pairs,
            total_bias,
            scale,
            luts,
        })
    }

    /// Number of active 4-bit sub-codes per vector.
    #[must_use]
    pub fn num_subcodes(&self) -> usize {
        self.num_subcodes
    }

    /// Number of packed byte pairs (`num_subcodes.div_ceil(2)`).
    #[must_use]
    pub fn num_pairs(&self) -> usize {
        self.num_pairs
    }

    /// Total additive bias `sum_m min_k f_lut[m][k]`.
    #[must_use]
    pub fn total_bias(&self) -> f32 {
        self.total_bias
    }

    /// Global quantization step `max_range / 255.0`.
    #[must_use]
    pub fn scale(&self) -> f32 {
        self.scale
    }

    /// Lookup tables slice (`len == 2 * num_pairs`; odd trailing table is zeroed).
    #[must_use]
    pub fn luts(&self) -> &[[u8; 16]] {
        &self.luts
    }

    /// Evaluates an un-transposed per-vector nibble-packed code slice directly against these LUTs.
    #[must_use]
    pub fn eval_untransposed(&self, packed_nibbles: &[u8]) -> (u32, f32) {
        let mut raw_sum = 0u32;
        for p in 0..self.num_pairs {
            let b = packed_nibbles.get(p).copied().unwrap_or(0);
            raw_sum += u32::from(self.luts[2 * p][(b & 0x0f) as usize])
                + u32::from(self.luts[2 * p + 1][(b >> 4) as usize]);
        }
        (raw_sum, self.reconstruct(raw_sum))
    }

    /// Reconstructs the approximate floating-point inner product from an integer LUT sum.
    #[must_use]
    pub fn reconstruct(&self, raw_sum: u32) -> f32 {
        self.total_bias + self.scale * (raw_sum as f32)
    }
}

/// Prepared query state for 32-vector transposed FastScan scoring.
#[derive(Debug, Clone)]
pub struct FastScanPreparedQuery {
    backend: FastScanBackend,
    q_norm_sq_centered: f32,
    q_norm_sq: f32,
    q_dot_centroid: f32,
    centroid_norm_sq: f32,
    lut_query: QuantizedLut4,
    lut_centroid: QuantizedLut4,
}

impl FastScanPreparedQuery {
    /// Selected FastScan SIMD backend.
    #[must_use]
    pub fn backend(&self) -> FastScanBackend {
        self.backend
    }

    /// Query LUT used for `⟨q - c, o - c⟩`.
    #[must_use]
    pub fn lut_query(&self) -> &QuantizedLut4 {
        &self.lut_query
    }

    /// Centroid LUT used for `⟨c, o - c⟩`.
    #[must_use]
    pub fn lut_centroid(&self) -> &QuantizedLut4 {
        &self.lut_centroid
    }
}

/// 64B-aligned 32-vector transposed FastScan store for flat NRT (`< 10K`) segments and IVF lists.
#[derive(Debug, Clone)]
pub struct FastScanFlatStore {
    rotator: CentroidRotator,
    bits: RaBitQBits,
    dim: usize,
    num_subcodes: usize,
    num_pairs: usize,
    cache_lines_per_block: usize,
    len: usize,
    blocks: Vec<CacheLine64>,
    factors: Vec<RaBitQFactors>,
}

impl FastScanFlatStore {
    /// Computes `(num_subcodes, num_pairs, cache_lines_per_block)` for `(dim, bits)`.
    #[must_use]
    pub fn layout_for(dim: usize, bits: RaBitQBits) -> (usize, usize, usize) {
        let coords_per_nibble = 4 / bits.bits();
        let num_subcodes = dim.div_ceil(coords_per_nibble);
        let num_pairs = num_subcodes.div_ceil(2);
        let stride_bytes =
            (num_pairs * FASTSCAN_BLOCK_VECTORS).next_multiple_of(FASTSCAN_BLOCK_ALIGN);
        (num_subcodes, num_pairs, stride_bytes / FASTSCAN_BLOCK_ALIGN)
    }

    /// Fits a centroid on up to `10_000` vectors, encodes them, and transposes into 32-vec blocks.
    pub fn build_from_flat(
        flat: &[f32],
        dim: usize,
        bits: RaBitQBits,
        block_size: usize,
        seed: u64,
    ) -> Result<Self, VectorError> {
        let _ = validate_flat_len(flat, dim)?;
        let rabitq = RaBitQStore::build_from_flat(flat, dim, bits, block_size, seed)?;
        Ok(Self::from_rabitq_store(&rabitq))
    }

    /// Transposes an existing [`RaBitQStore`] into contiguous 64B-aligned 32-vector blocks.
    #[must_use]
    pub fn from_rabitq_store(store: &RaBitQStore) -> Self {
        let dim = store.dim();
        let bits = store.bits();
        let len = store.len();
        let (num_subcodes, num_pairs, cache_lines_per_block) = Self::layout_for(dim, bits);
        let num_blocks = len.div_ceil(FASTSCAN_BLOCK_VECTORS);
        let stride_bytes = cache_lines_per_block * FASTSCAN_BLOCK_ALIGN;
        let mut raw_blocks = vec![0u8; num_blocks * stride_bytes];

        for block_idx in 0..num_blocks {
            let block_start = block_idx * stride_bytes;
            let vec_base = block_idx * FASTSCAN_BLOCK_VECTORS;
            let active = (len - vec_base).min(FASTSCAN_BLOCK_VECTORS);
            for lane in 0..active {
                let code = store.code(vec_base + lane);
                for (p, &byte) in code.iter().enumerate().take(num_pairs) {
                    raw_blocks[block_start + p * FASTSCAN_BLOCK_VECTORS + lane] = byte;
                }
            }
        }

        Self {
            rotator: store.rotator().clone(),
            bits,
            dim,
            num_subcodes,
            num_pairs,
            cache_lines_per_block,
            len,
            blocks: bytes_to_cache_lines(&raw_blocks),
            factors: store.factors().to_vec(),
        }
    }

    /// Constructs a store directly from pre-transposed 64B-aligned bytes (zero repack on load).
    pub fn from_parts(
        rotator: CentroidRotator,
        bits: RaBitQBits,
        len: usize,
        blocks_bytes: &[u8],
        factors: Vec<RaBitQFactors>,
    ) -> Result<Self, VectorError> {
        let dim = rotator.dim();
        let (num_subcodes, num_pairs, cache_lines_per_block) = Self::layout_for(dim, bits);
        let num_blocks = len.div_ceil(FASTSCAN_BLOCK_VECTORS);
        let expected_bytes = num_blocks * cache_lines_per_block * FASTSCAN_BLOCK_ALIGN;
        if factors.len() != len {
            return Err(VectorError::InvalidFastScanLayout {
                reason: format!(
                    "factors length {} does not match vector count {len}",
                    factors.len()
                ),
            });
        }
        if blocks_bytes.len() != expected_bytes {
            return Err(VectorError::InvalidFastScanLayout {
                reason: format!(
                    "FastScan block bytes length {} does not match expected {expected_bytes}",
                    blocks_bytes.len()
                ),
            });
        }
        Ok(Self {
            rotator,
            bits,
            dim,
            num_subcodes,
            num_pairs,
            cache_lines_per_block,
            len,
            blocks: bytes_to_cache_lines(blocks_bytes),
            factors,
        })
    }

    /// Rotation/centroid state used by this store.
    #[must_use]
    pub fn rotator(&self) -> &CentroidRotator {
        &self.rotator
    }

    /// Code bit width (`One`, `Two`, or `Four`).
    #[must_use]
    pub fn bits(&self) -> RaBitQBits {
        self.bits
    }

    /// Vector dimension.
    #[must_use]
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Number of stored vectors.
    #[must_use]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Returns whether this store has zero vectors.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Number of 32-vector transposed blocks.
    #[must_use]
    pub fn num_blocks(&self) -> usize {
        self.len.div_ceil(FASTSCAN_BLOCK_VECTORS)
    }

    /// Number of active 4-bit sub-codes per vector.
    #[must_use]
    pub fn num_subcodes(&self) -> usize {
        self.num_subcodes
    }

    /// Number of packed nibble byte pairs per vector.
    #[must_use]
    pub fn num_pairs(&self) -> usize {
        self.num_pairs
    }

    /// Byte stride between consecutive 32-vector blocks (always a multiple of 64).
    #[must_use]
    pub fn block_stride_bytes(&self) -> usize {
        self.cache_lines_per_block * FASTSCAN_BLOCK_ALIGN
    }

    /// 64B-aligned cache-line backing slice.
    #[must_use]
    pub fn blocks(&self) -> &[CacheLine64] {
        &self.blocks
    }

    /// Zero-copy raw byte view over all transposed 64B-aligned blocks.
    #[must_use]
    pub fn blocks_as_bytes(&self) -> &[u8] {
        cache_lines_as_bytes(&self.blocks)
    }

    /// Parallel SoA correction factors `(f_add, f_rescale)`.
    #[must_use]
    pub fn factors(&self) -> &[RaBitQFactors] {
        &self.factors
    }

    /// Prepares query-side 4-bit LUTs using [`FastScanBackend::detect`].
    pub fn prepare_query(&self, query: &[f32]) -> Result<FastScanPreparedQuery, VectorError> {
        self.prepare_query_with_backend(query, FastScanBackend::detect())
    }

    /// Prepares query-side 4-bit LUTs configured for `backend`.
    pub fn prepare_query_with_backend(
        &self,
        query: &[f32],
        backend: FastScanBackend,
    ) -> Result<FastScanPreparedQuery, VectorError> {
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
        let lut_query = QuantizedLut4::from_rotated(&q_centered_rot, self.bits)?;
        let lut_centroid = QuantizedLut4::from_rotated(self.rotator.centroid_rotated(), self.bits)?;
        Ok(FastScanPreparedQuery {
            backend,
            q_norm_sq_centered,
            q_norm_sq,
            q_dot_centroid,
            centroid_norm_sq,
            lut_query,
            lut_centroid,
        })
    }

    /// Computes raw integer LUT sums for every active vector using `lut`.
    #[must_use]
    pub fn accumulate_raw_sums(&self, lut: &QuantizedLut4, backend: FastScanBackend) -> Vec<u32> {
        let mut sums = Vec::with_capacity(self.len);
        let all_bytes = self.blocks_as_bytes();
        let stride = self.block_stride_bytes();
        let num_blocks = self.num_blocks();
        for block_idx in 0..num_blocks {
            let start = block_idx * stride;
            let block_sums = fastscan_accumulate_block32(
                &all_bytes[start..start + stride],
                lut.luts(),
                self.num_pairs,
                backend,
            );
            let active =
                (self.len - block_idx * FASTSCAN_BLOCK_VECTORS).min(FASTSCAN_BLOCK_VECTORS);
            sums.extend_from_slice(&block_sums[..active]);
        }
        sums
    }

    /// Scores every vector in the store with higher-is-better metric scores (`-L2²`, IP, Cosine).
    #[must_use]
    pub fn score_all_blocks(
        &self,
        prepared: &FastScanPreparedQuery,
        metric: DistanceMetric,
    ) -> Vec<f32> {
        let mut scores = Vec::with_capacity(self.len);
        let all_bytes = self.blocks_as_bytes();
        let stride = self.block_stride_bytes();
        let num_blocks = self.num_blocks();

        for block_idx in 0..num_blocks {
            let start = block_idx * stride;
            let block_bytes = &all_bytes[start..start + stride];
            let vec_base = block_idx * FASTSCAN_BLOCK_VECTORS;
            let active = (self.len - vec_base).min(FASTSCAN_BLOCK_VECTORS);

            let q_sums = fastscan_accumulate_block32(
                block_bytes,
                prepared.lut_query.luts(),
                self.num_pairs,
                prepared.backend,
            );

            match metric {
                DistanceMetric::L2 => {
                    for lane in 0..active {
                        let f = self.factors[vec_base + lane];
                        let dot_q = prepared.lut_query.reconstruct(q_sums[lane]);
                        let dist_sq = (prepared.q_norm_sq_centered + f.f_add
                            - 2.0 * f.f_rescale * dot_q)
                            .max(0.0);
                        scores.push(-dist_sq);
                    }
                }
                DistanceMetric::InnerProduct => {
                    let c_sums = fastscan_accumulate_block32(
                        block_bytes,
                        prepared.lut_centroid.luts(),
                        self.num_pairs,
                        prepared.backend,
                    );
                    for lane in 0..active {
                        let f = self.factors[vec_base + lane];
                        let dot_q = prepared.lut_query.reconstruct(q_sums[lane]);
                        let dot_c = prepared.lut_centroid.reconstruct(c_sums[lane]);
                        scores.push(f.f_rescale * (dot_q + dot_c) + prepared.q_dot_centroid);
                    }
                }
                DistanceMetric::Cosine => {
                    let c_sums = fastscan_accumulate_block32(
                        block_bytes,
                        prepared.lut_centroid.luts(),
                        self.num_pairs,
                        prepared.backend,
                    );
                    for lane in 0..active {
                        let f = self.factors[vec_base + lane];
                        let dot_q = prepared.lut_query.reconstruct(q_sums[lane]);
                        let dot_c = prepared.lut_centroid.reconstruct(c_sums[lane]);
                        let cross = f.f_rescale * dot_c;
                        let ip = f.f_rescale * (dot_q + dot_c) + prepared.q_dot_centroid;
                        let o_norm_sq =
                            (f.f_add + 2.0 * cross + prepared.centroid_norm_sq).max(0.0);
                        let denom = (prepared.q_norm_sq * o_norm_sq).sqrt();
                        let cos = if denom <= 1.0e-20 {
                            0.0
                        } else {
                            (ip / denom).clamp(-1.0, 1.0)
                        };
                        scores.push(cos);
                    }
                }
            }
        }
        scores
    }

    /// Scans all vectors using [`FastScanBackend::detect`] and returns the top `k`.
    pub fn search_top_k(
        &self,
        query: &[f32],
        k: usize,
        metric: DistanceMetric,
    ) -> Result<Vec<(usize, f32)>, VectorError> {
        self.search_top_k_with_backend(query, k, metric, FastScanBackend::detect())
    }

    /// Scans all vectors using an explicit `backend` and returns the top `k`.
    pub fn search_top_k_with_backend(
        &self,
        query: &[f32],
        k: usize,
        metric: DistanceMetric,
        backend: FastScanBackend,
    ) -> Result<Vec<(usize, f32)>, VectorError> {
        self.search_top_k_filtered(query, k, metric, backend, |_| true)
    }

    /// Scans all vectors and keeps only indices matching `predicate` (for DLS/live-docs masks).
    pub fn search_top_k_filtered<F>(
        &self,
        query: &[f32],
        k: usize,
        metric: DistanceMetric,
        backend: FastScanBackend,
        predicate: F,
    ) -> Result<Vec<(usize, f32)>, VectorError>
    where
        F: Fn(usize) -> bool,
    {
        if k == 0 || self.is_empty() {
            let _ = self.prepare_query_with_backend(query, backend)?;
            return Ok(Vec::new());
        }
        let prepared = self.prepare_query_with_backend(query, backend)?;
        let scores = self.score_all_blocks(&prepared, metric);
        let mut results: Vec<(usize, f32)> = scores
            .into_iter()
            .enumerate()
            .filter(|&(idx, _)| predicate(idx))
            .collect();
        results.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        results.truncate(k);
        Ok(results)
    }
}
