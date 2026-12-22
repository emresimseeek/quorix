//! Centroid-centered RaBitQ/OSQ quantizers with parallel SoA correction factors.
//!
//! Data vectors are centered and rotated with [`CentroidRotator`] (`v_r = P(o - c)`), then
//! scalar-quantized to 1-, 2-, or 4-bit integer levels. Packed bit-codes live in a flat
//! byte-addressed `Vec<u8>`; per-vector 8-byte [`RaBitQFactors`] live in a separate parallel
//! `Vec<RaBitQFactors>` (SoA layout) so packed codes never incur per-vector alignment padding.

use crate::bitplane::BitplaneQuery4;
use crate::quant_query::QuantizedQueryU8;
use crate::rotation::CentroidRotator;
use crate::simd_bitplane::BitplaneBackend;
use crate::simd_dot::{SimdDotBackend, dot_2bit_packed_u8, dot_4bit_packed_u8};
use crate::{DistanceMetric, VectorError, dot_f32, validate_flat_len};

/// Number of bits used by a packed RaBitQ/OSQ code.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum RaBitQBits {
    /// 1-bit RaBitQ (`32x` compression before the 8-byte factors).
    One = 1,
    /// 2-bit RaBitQ/OSQ (`16x` compression before the 8-byte factors).
    Two = 2,
    /// 4-bit RaBitQ/OSQ (`8x` compression before the 8-byte factors).
    Four = 4,
}

impl RaBitQBits {
    /// Parses a bit width (`1`, `2`, or `4`).
    pub fn from_bits(bits: u8) -> Result<Self, VectorError> {
        match bits {
            1 => Ok(Self::One),
            2 => Ok(Self::Two),
            4 => Ok(Self::Four),
            other => Err(VectorError::InvalidBits(other)),
        }
    }

    /// Raw bit width.
    #[must_use]
    pub fn bits(self) -> usize {
        self as usize
    }

    /// Number of scalar quantization levels (`2^bits`).
    #[must_use]
    pub fn levels(self) -> usize {
        1usize << self.bits()
    }

    /// Compression ratio of the packed code relative to FP32 (excluding factors).
    #[must_use]
    pub fn compression_ratio(self) -> f32 {
        32.0 / self.bits() as f32
    }

    /// Step size in unit-RMS coordinate units.
    ///
    /// After rotation, coordinates of a unit vector have RMS `1 / sqrt(dim)`. We scale by
    /// `sqrt(dim)` so coordinates are approximately standard normal and quantize to odd integer
    /// levels `-(L-1), ..., +(L-1)` times `grid_step`.
    fn grid_step(self) -> f32 {
        match self {
            Self::One => 1.0,
            Self::Two => 0.5,
            Self::Four => 0.2,
        }
    }

    /// Packed bytes required for one vector of dimension `dim`.
    #[must_use]
    pub fn bytes_per_vector(self, dim: usize) -> usize {
        (dim * self.bits()).div_ceil(8)
    }
}

/// Per-vector RaBitQ correction factors stored in a separate parallel SoA array.
///
/// Given a packed integer code vector `code` approximating the centered rotated data vector
/// `v_r` via `v_r ≈ f_rescale * code`:
/// - `f_rescale` is the optimal least-squares scale `⟨v_r, code⟩ / ‖code‖²` (used as the
///   multiplicative rescaling factor for asymmetric inner-product estimation).
/// - `f_add` is `‖v_r‖²`, the additive squared-norm term used by L2 distance estimation and
///   norm reconstruction.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
#[repr(C)]
pub struct RaBitQFactors {
    /// Additive squared-norm term `‖v_r‖²`.
    pub f_add: f32,
    /// Multiplicative rescaling factor `⟨v_r, code⟩ / ‖code‖²`.
    pub f_rescale: f32,
}

const _: () = assert!(std::mem::size_of::<RaBitQFactors>() == 8);
const _: () = assert!(std::mem::align_of::<RaBitQFactors>() == 4);

impl RaBitQFactors {
    /// Constructs a new factor pair.
    #[must_use]
    pub const fn new(f_add: f32, f_rescale: f32) -> Self {
        Self { f_add, f_rescale }
    }
}

/// Precomputed byte-position lookup tables for fast asymmetric inner products of one query.
#[derive(Clone)]
struct CodeLut {
    tables: Vec<f32>,
    bytes_per_vector: usize,
}

impl CodeLut {
    fn build(query_rotated: &[f32], bits: RaBitQBits, bytes_per_vector: usize) -> Self {
        let dim = query_rotated.len();
        let bit_width = bits.bits();
        let levels = 1i32 << bit_width;
        let coords_per_byte = 8 / bit_width;
        let mask = (1u32 << bit_width) - 1;
        let mut tables = vec![0.0f32; bytes_per_vector * 256];

        for byte_index in 0..bytes_per_vector {
            let base_coord = byte_index * coords_per_byte;
            let coord_count = coords_per_byte.min(dim.saturating_sub(base_coord));
            for pattern in 0..256usize {
                let mut sum = 0.0f32;
                for offset in 0..coord_count {
                    let level_index = ((pattern as u32) >> (offset * bit_width)) & mask;
                    let level = 2 * level_index as i32 - (levels - 1);
                    sum += query_rotated[base_coord + offset] * level as f32;
                }
                tables[byte_index * 256 + pattern] = sum;
            }
        }

        Self {
            tables,
            bytes_per_vector,
        }
    }

    #[inline]
    fn dot(&self, code: &[u8]) -> f32 {
        let mut sum = 0.0f32;
        for (byte_index, &byte) in code.iter().enumerate().take(self.bytes_per_vector) {
            sum += self.tables[byte_index * 256 + byte as usize];
        }
        sum
    }
}

/// Query-side precomputed state for asymmetric RaBitQ distance estimation.
#[derive(Clone)]
pub struct RaBitQPreparedQuery {
    q_norm_sq_centered: f32,
    q_norm_sq: f32,
    q_dot_centroid: f32,
    centroid_norm_sq: f32,
    lut_query: CodeLut,
    lut_centroid: CodeLut,
}

/// Query-side precomputed state for 2-bit/4-bit SIMD RaBitQ distance estimation.
#[derive(Debug, Clone)]
pub struct RaBitQSimdQuery {
    backend: SimdDotBackend,
    q_norm_sq_centered: f32,
    q_norm_sq: f32,
    q_dot_centroid: f32,
    centroid_norm_sq: f32,
    query_centered: QuantizedQueryU8,
    centroid: QuantizedQueryU8,
}

impl RaBitQSimdQuery {
    /// Selected integer dot-product SIMD backend.
    #[must_use]
    pub fn backend(&self) -> SimdDotBackend {
        self.backend
    }
}

/// Flat packed RaBitQ/OSQ code store with parallel SoA [`RaBitQFactors`].
#[derive(Debug, Clone)]
pub struct RaBitQStore {
    rotator: CentroidRotator,
    bits: RaBitQBits,
    dim: usize,
    bytes_per_vector: usize,
    /// Flat packed bit-codes: vector `i` occupies
    /// `codes[i * bytes_per_vector .. (i + 1) * bytes_per_vector]`.
    codes: Vec<u8>,
    /// Parallel SoA factors, deliberately separated from `codes` to avoid inline alignment waste.
    factors: Vec<RaBitQFactors>,
}

/// Convenience alias matching the RaBitQ/OSQ quantizer terminology.
pub type RaBitQQuantizer = RaBitQStore;

impl RaBitQStore {
    /// Creates an empty store using `rotator` for centering/rotation.
    #[must_use]
    pub fn new(rotator: CentroidRotator, bits: RaBitQBits) -> Self {
        let dim = rotator.dim();
        let bytes_per_vector = bits.bytes_per_vector(dim);
        Self {
            rotator,
            bits,
            dim,
            bytes_per_vector,
            codes: Vec::new(),
            factors: Vec::new(),
        }
    }

    /// Reconstructs a store from pre-encoded packed codes and parallel SoA factors (zero FHT).
    pub fn from_parts(
        rotator: CentroidRotator,
        bits: RaBitQBits,
        codes: Vec<u8>,
        factors: Vec<RaBitQFactors>,
    ) -> Result<Self, VectorError> {
        let dim = rotator.dim();
        let bytes_per_vector = bits.bytes_per_vector(dim);
        let expected_codes = factors.len().checked_mul(bytes_per_vector).ok_or_else(|| {
            VectorError::InvalidHnswFormat("RaBitQ codes byte length overflow".to_owned())
        })?;
        if codes.len() != expected_codes {
            return Err(VectorError::InvalidHnswFormat(format!(
                "RaBitQ codes length {} does not match expected {expected_codes}",
                codes.len()
            )));
        }
        Ok(Self {
            rotator,
            bits,
            dim,
            bytes_per_vector,
            codes,
            factors,
        })
    }

    /// Fits the centroid on up to the first `10_000` flat row-major vectors and encodes all rows.
    pub fn build_from_flat(
        flat: &[f32],
        dim: usize,
        bits: RaBitQBits,
        block_size: usize,
        seed: u64,
    ) -> Result<Self, VectorError> {
        let count = validate_flat_len(flat, dim)?;
        let rotator =
            CentroidRotator::fit_from_iter(dim, block_size, seed, flat.chunks_exact(dim))?;
        let mut store = Self::new(rotator, bits);
        store.codes = Vec::with_capacity(count * store.bytes_per_vector);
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

        let code_start = self.codes.len();
        self.codes.resize(code_start + self.bytes_per_vector, 0);
        let index = self.factors.len();

        if norm_sq == 0.0 || !norm_sq.is_finite() {
            self.factors.push(RaBitQFactors::new(0.0, 0.0));
            return Ok(index);
        }

        let bit_width = self.bits.bits();
        let levels = self.bits.levels();
        let levels_i32 = levels as i32;
        let inv_step = 1.0f32 / self.bits.grid_step();
        let coord_scale = (self.dim as f32 / norm_sq).sqrt() * inv_step;

        let code_slice = &mut self.codes[code_start..code_start + self.bytes_per_vector];
        let mut dot_xc = 0.0f32;
        let mut norm_code_sq = 0.0f32;
        for (coord, &value) in scratch.iter().enumerate() {
            let scaled = value * coord_scale;
            let bucket = ((scaled + levels as f32) * 0.5).floor();
            let level_index = bucket.clamp(0.0, (levels - 1) as f32) as usize;
            let level = 2 * level_index as i32 - (levels_i32 - 1);

            let bit_pos = coord * bit_width;
            code_slice[bit_pos / 8] |= (level_index as u8) << (bit_pos % 8);

            let level_f = level as f32;
            dot_xc += value * level_f;
            norm_code_sq += level_f * level_f;
        }

        let f_rescale = if norm_code_sq > 0.0 {
            dot_xc / norm_code_sq
        } else {
            0.0
        };
        self.factors.push(RaBitQFactors::new(norm_sq, f_rescale));
        Ok(index)
    }

    /// Rotation/centroid state used by this store.
    #[must_use]
    pub fn rotator(&self) -> &CentroidRotator {
        &self.rotator
    }

    /// Bit width of packed codes.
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
        self.factors.len()
    }

    /// Returns whether the store is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.factors.is_empty()
    }

    /// Packed bytes per vector.
    #[must_use]
    pub fn bytes_per_vector(&self) -> usize {
        self.bytes_per_vector
    }

    /// Flat packed code bytes for all vectors.
    #[must_use]
    pub fn codes(&self) -> &[u8] {
        &self.codes
    }

    /// Packed code bytes for a single vector.
    #[must_use]
    pub fn code(&self, index: usize) -> &[u8] {
        let start = index * self.bytes_per_vector;
        &self.codes[start..start + self.bytes_per_vector]
    }

    /// Parallel SoA factor array.
    #[must_use]
    pub fn factors(&self) -> &[RaBitQFactors] {
        &self.factors
    }

    /// Heap footprint of the separate packed-code and SoA-factor arrays in bytes.
    #[must_use]
    pub fn memory_footprint_bytes(&self) -> usize {
        self.codes.capacity() + self.factors.capacity() * std::mem::size_of::<RaBitQFactors>()
    }

    /// Prepares query-side rotated vectors and byte lookup tables for asymmetric estimation.
    pub fn prepare_query(&self, query: &[f32]) -> Result<RaBitQPreparedQuery, VectorError> {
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
        let lut_query = CodeLut::build(&q_centered_rot, self.bits, self.bytes_per_vector);
        let lut_centroid = CodeLut::build(
            self.rotator.centroid_rotated(),
            self.bits,
            self.bytes_per_vector,
        );
        Ok(RaBitQPreparedQuery {
            q_norm_sq_centered,
            q_norm_sq,
            q_dot_centroid,
            centroid_norm_sq,
            lut_query,
            lut_centroid,
        })
    }

    /// Asymmetric centered inner product `⟨q - c, o - c⟩`.
    #[must_use]
    pub fn estimate_centered_inner_product(
        &self,
        prepared: &RaBitQPreparedQuery,
        index: usize,
    ) -> f32 {
        let factors = self.factors[index];
        let dot_q = prepared.lut_query.dot(self.code(index));
        factors.f_rescale * dot_q
    }

    /// Asymmetric original inner product `⟨q, o⟩`.
    #[must_use]
    pub fn estimate_inner_product(&self, prepared: &RaBitQPreparedQuery, index: usize) -> f32 {
        let factors = self.factors[index];
        let code = self.code(index);
        let dot_q = prepared.lut_query.dot(code);
        let dot_centroid = prepared.lut_centroid.dot(code);
        factors.f_rescale * (dot_q + dot_centroid) + prepared.q_dot_centroid
    }

    /// Asymmetric squared L2 distance estimate `‖q - o‖²`.
    #[must_use]
    pub fn estimate_l2_squared(&self, prepared: &RaBitQPreparedQuery, index: usize) -> f32 {
        let factors = self.factors[index];
        let dot_q = prepared.lut_query.dot(self.code(index));
        let estimate =
            prepared.q_norm_sq_centered + factors.f_add - 2.0 * factors.f_rescale * dot_q;
        estimate.max(0.0)
    }

    /// Asymmetric L2 distance estimate `‖q - o‖`.
    #[must_use]
    pub fn estimate_l2(&self, prepared: &RaBitQPreparedQuery, index: usize) -> f32 {
        self.estimate_l2_squared(prepared, index).sqrt()
    }

    /// Asymmetric cosine similarity estimate `⟨q, o⟩ / (‖q‖ ‖o‖)`.
    #[must_use]
    pub fn estimate_cosine_similarity(&self, prepared: &RaBitQPreparedQuery, index: usize) -> f32 {
        let factors = self.factors[index];
        let code = self.code(index);
        let dot_q = prepared.lut_query.dot(code);
        let dot_centroid = prepared.lut_centroid.dot(code);
        let cross = factors.f_rescale * dot_centroid;
        let inner_product = factors.f_rescale * (dot_q + dot_centroid) + prepared.q_dot_centroid;
        let o_norm_sq = (factors.f_add + 2.0 * cross + prepared.centroid_norm_sq).max(0.0);
        let denominator = (prepared.q_norm_sq * o_norm_sq).sqrt();
        if denominator <= 1.0e-20 {
            0.0
        } else {
            (inner_product / denominator).clamp(-1.0, 1.0)
        }
    }

    /// Asymmetric cosine distance estimate `1 - cosine_similarity`.
    #[must_use]
    pub fn estimate_cosine_distance(&self, prepared: &RaBitQPreparedQuery, index: usize) -> f32 {
        1.0 - self.estimate_cosine_similarity(prepared, index)
    }

    /// Returns a higher-is-better score for `metric` (negated squared L2 for [`DistanceMetric::L2`]).
    #[must_use]
    pub fn score(
        &self,
        prepared: &RaBitQPreparedQuery,
        index: usize,
        metric: DistanceMetric,
    ) -> f32 {
        match metric {
            DistanceMetric::L2 => -self.estimate_l2_squared(prepared, index),
            DistanceMetric::InnerProduct => self.estimate_inner_product(prepared, index),
            DistanceMetric::Cosine => self.estimate_cosine_similarity(prepared, index),
        }
    }

    /// Scans all stored codes with asymmetric estimates and returns the top `k` candidates.
    ///
    /// Results are sorted by descending score (`-L2²`, inner product, or cosine similarity) with
    /// ties broken by ascending vector index.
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

    /// Prepares a 4-bitplane asymmetric query using [`BitplaneBackend::detect`].
    ///
    /// Returns [`VectorError::UnsupportedBitplaneBits`] when this store does not use 1-bit codes.
    pub fn prepare_query_bitplane4(&self, query: &[f32]) -> Result<BitplaneQuery4, VectorError> {
        self.prepare_query_bitplane4_with_backend(query, BitplaneBackend::detect())
    }

    /// Prepares a 4-bitplane asymmetric query configured to execute with `backend`.
    ///
    /// Returns [`VectorError::UnsupportedBitplaneBits`] when this store does not use 1-bit codes.
    pub fn prepare_query_bitplane4_with_backend(
        &self,
        query: &[f32],
        backend: BitplaneBackend,
    ) -> Result<BitplaneQuery4, VectorError> {
        if self.bits != RaBitQBits::One {
            return Err(VectorError::UnsupportedBitplaneBits {
                expected: 1,
                actual: self.bits.bits() as u8,
            });
        }
        if query.len() != self.dim {
            return Err(VectorError::DimensionMismatch {
                expected: self.dim,
                actual: query.len(),
            });
        }

        let q_centered_rot = self.rotator.rotate_centered(query)?;
        let c_rot = self.rotator.centroid_rotated();
        let q_raw_rot: Vec<f32> = q_centered_rot
            .iter()
            .zip(c_rot.iter())
            .map(|(&qc, &c)| qc + c)
            .collect();

        let q_norm_sq_centered = dot_f32(&q_centered_rot, &q_centered_rot);
        let q_norm_sq = dot_f32(query, query);
        let q_dot_centroid = dot_f32(query, self.rotator.centroid());
        let centroid_norm_sq = dot_f32(self.rotator.centroid(), self.rotator.centroid());

        BitplaneQuery4::new(
            self.dim,
            backend,
            q_norm_sq_centered,
            q_norm_sq,
            q_dot_centroid,
            centroid_norm_sq,
            &q_centered_rot,
            &q_raw_rot,
            c_rot,
        )
    }

    /// Zero-copy 4-bitplane centered inner product estimate `⟨q - c, o - c⟩`.
    #[must_use]
    pub fn estimate_centered_inner_product_bitplane4(
        &self,
        prepared: &BitplaneQuery4,
        index: usize,
    ) -> f32 {
        let factors = self.factors[index];
        let (dot_q, _) = prepared
            .query_centered()
            .dot_with_code(self.code(index), prepared.backend());
        factors.f_rescale * dot_q
    }

    /// Zero-copy 4-bitplane original inner product estimate `⟨q, o⟩`.
    #[must_use]
    pub fn estimate_inner_product_bitplane4(&self, prepared: &BitplaneQuery4, index: usize) -> f32 {
        let factors = self.factors[index];
        let (dot_q_raw, _) = prepared
            .query_raw()
            .dot_with_code(self.code(index), prepared.backend());
        factors.f_rescale * dot_q_raw + prepared.q_dot_centroid
    }

    /// Zero-copy 4-bitplane squared L2 distance estimate `‖q - o‖²`.
    #[must_use]
    pub fn estimate_l2_squared_bitplane4(&self, prepared: &BitplaneQuery4, index: usize) -> f32 {
        let factors = self.factors[index];
        let (dot_q, _) = prepared
            .query_centered()
            .dot_with_code(self.code(index), prepared.backend());
        let estimate =
            prepared.q_norm_sq_centered + factors.f_add - 2.0 * factors.f_rescale * dot_q;
        estimate.max(0.0)
    }

    /// Zero-copy 4-bitplane L2 distance estimate `‖q - o‖`.
    #[must_use]
    pub fn estimate_l2_bitplane4(&self, prepared: &BitplaneQuery4, index: usize) -> f32 {
        self.estimate_l2_squared_bitplane4(prepared, index).sqrt()
    }

    /// Zero-copy 4-bitplane cosine similarity estimate `⟨q, o⟩ / (‖q‖ ‖o‖)`.
    #[must_use]
    pub fn estimate_cosine_similarity_bitplane4(
        &self,
        prepared: &BitplaneQuery4,
        index: usize,
    ) -> f32 {
        let factors = self.factors[index];
        let code = self.code(index);
        let backend = prepared.backend();
        let (dot_q_raw, code_pop) = prepared.query_raw().dot_with_code(code, backend);
        let dot_centroid = prepared
            .centroid()
            .dot_with_code_and_popcount(code, code_pop, backend);
        let cross = factors.f_rescale * dot_centroid;
        let inner_product = factors.f_rescale * dot_q_raw + prepared.q_dot_centroid;
        let o_norm_sq = (factors.f_add + 2.0 * cross + prepared.centroid_norm_sq).max(0.0);
        let denominator = (prepared.q_norm_sq * o_norm_sq).sqrt();
        if denominator <= 1.0e-20 {
            0.0
        } else {
            (inner_product / denominator).clamp(-1.0, 1.0)
        }
    }

    /// Zero-copy 4-bitplane cosine distance estimate `1 - cosine_similarity`.
    #[must_use]
    pub fn estimate_cosine_distance_bitplane4(
        &self,
        prepared: &BitplaneQuery4,
        index: usize,
    ) -> f32 {
        1.0 - self.estimate_cosine_similarity_bitplane4(prepared, index)
    }

    /// Higher-is-better score for `metric` using the 4-bitplane kernel (`-L2²`, IP, or cosine).
    #[must_use]
    pub fn score_bitplane4(
        &self,
        prepared: &BitplaneQuery4,
        index: usize,
        metric: DistanceMetric,
    ) -> f32 {
        match metric {
            DistanceMetric::L2 => -self.estimate_l2_squared_bitplane4(prepared, index),
            DistanceMetric::InnerProduct => self.estimate_inner_product_bitplane4(prepared, index),
            DistanceMetric::Cosine => self.estimate_cosine_similarity_bitplane4(prepared, index),
        }
    }

    /// Scans all 1-bit codes using 4-bitplane scoring with [`BitplaneBackend::detect`].
    pub fn search_top_k_bitplane4(
        &self,
        query: &[f32],
        k: usize,
        metric: DistanceMetric,
    ) -> Result<Vec<(usize, f32)>, VectorError> {
        self.search_top_k_bitplane4_with_backend(query, k, metric, BitplaneBackend::detect())
    }

    /// Scans all 1-bit codes using 4-bitplane scoring with an explicit `backend`.
    pub fn search_top_k_bitplane4_with_backend(
        &self,
        query: &[f32],
        k: usize,
        metric: DistanceMetric,
        backend: BitplaneBackend,
    ) -> Result<Vec<(usize, f32)>, VectorError> {
        let prepared = self.prepare_query_bitplane4_with_backend(query, backend)?;
        let mut scored: Vec<(usize, f32)> = (0..self.len())
            .map(|index| (index, self.score_bitplane4(&prepared, index, metric)))
            .collect();
        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        scored.truncate(k);
        Ok(scored)
    }

    /// Prepares a 2-bit/4-bit SIMD query using [`SimdDotBackend::detect`].
    ///
    /// Returns [`VectorError::UnsupportedSimdDotBits`] when called on a 1-bit store (use
    /// [`Self::prepare_query_bitplane4`] for 1-bit codes).
    pub fn prepare_query_simd(&self, query: &[f32]) -> Result<RaBitQSimdQuery, VectorError> {
        self.prepare_query_simd_with_backend(query, SimdDotBackend::detect())
    }

    /// Prepares a 2-bit/4-bit SIMD query configured to execute with `backend`.
    pub fn prepare_query_simd_with_backend(
        &self,
        query: &[f32],
        backend: SimdDotBackend,
    ) -> Result<RaBitQSimdQuery, VectorError> {
        if matches!(self.bits, RaBitQBits::One) {
            return Err(VectorError::UnsupportedSimdDotBits {
                actual: self.bits.bits() as u8,
            });
        }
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
        Ok(RaBitQSimdQuery {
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
        let code = self.code(index);
        let accum = match self.bits {
            RaBitQBits::Four => dot_4bit_packed_u8(code, query.values(), self.dim, backend),
            RaBitQBits::Two => dot_2bit_packed_u8(code, query.values(), self.dim, backend),
            RaBitQBits::One => unreachable!("prepare_query_simd rejects 1-bit stores"),
        };
        query.reconstruct_rabitq_dot(accum, self.bits.levels())
    }

    /// 2/4-bit SIMD centered inner product estimate `⟨q - c, o - c⟩`.
    #[must_use]
    pub fn estimate_centered_inner_product_simd(
        &self,
        prepared: &RaBitQSimdQuery,
        index: usize,
    ) -> f32 {
        let factors = self.factors[index];
        factors.f_rescale * self.dot_quant_simd(&prepared.query_centered, prepared.backend, index)
    }

    /// 2/4-bit SIMD original inner product estimate `⟨q, o⟩`.
    #[must_use]
    pub fn estimate_inner_product_simd(&self, prepared: &RaBitQSimdQuery, index: usize) -> f32 {
        let factors = self.factors[index];
        let dot_q = self.dot_quant_simd(&prepared.query_centered, prepared.backend, index);
        let dot_c = self.dot_quant_simd(&prepared.centroid, prepared.backend, index);
        factors.f_rescale * (dot_q + dot_c) + prepared.q_dot_centroid
    }

    /// 2/4-bit SIMD squared L2 distance estimate `‖q - o‖²`.
    #[must_use]
    pub fn estimate_l2_squared_simd(&self, prepared: &RaBitQSimdQuery, index: usize) -> f32 {
        let factors = self.factors[index];
        let dot_q = self.dot_quant_simd(&prepared.query_centered, prepared.backend, index);
        (prepared.q_norm_sq_centered + factors.f_add - 2.0 * factors.f_rescale * dot_q).max(0.0)
    }

    /// 2/4-bit SIMD L2 distance estimate `‖q - o‖`.
    #[must_use]
    pub fn estimate_l2_simd(&self, prepared: &RaBitQSimdQuery, index: usize) -> f32 {
        self.estimate_l2_squared_simd(prepared, index).sqrt()
    }

    /// 2/4-bit SIMD cosine similarity estimate `⟨q, o⟩ / (‖q‖ ‖o‖)`.
    #[must_use]
    pub fn estimate_cosine_similarity_simd(&self, prepared: &RaBitQSimdQuery, index: usize) -> f32 {
        let factors = self.factors[index];
        let dot_q = self.dot_quant_simd(&prepared.query_centered, prepared.backend, index);
        let dot_c = self.dot_quant_simd(&prepared.centroid, prepared.backend, index);
        let cross = factors.f_rescale * dot_c;
        let inner_product = factors.f_rescale * (dot_q + dot_c) + prepared.q_dot_centroid;
        let o_norm_sq = (factors.f_add + 2.0 * cross + prepared.centroid_norm_sq).max(0.0);
        let denominator = (prepared.q_norm_sq * o_norm_sq).sqrt();
        if denominator <= 1.0e-20 {
            0.0
        } else {
            (inner_product / denominator).clamp(-1.0, 1.0)
        }
    }

    /// 2/4-bit SIMD cosine distance estimate `1 - cosine_similarity`.
    #[must_use]
    pub fn estimate_cosine_distance_simd(&self, prepared: &RaBitQSimdQuery, index: usize) -> f32 {
        1.0 - self.estimate_cosine_similarity_simd(prepared, index)
    }

    /// Higher-is-better score for `metric` using the 2/4-bit SIMD kernel.
    #[must_use]
    pub fn score_simd(
        &self,
        prepared: &RaBitQSimdQuery,
        index: usize,
        metric: DistanceMetric,
    ) -> f32 {
        match metric {
            DistanceMetric::L2 => -self.estimate_l2_squared_simd(prepared, index),
            DistanceMetric::InnerProduct => self.estimate_inner_product_simd(prepared, index),
            DistanceMetric::Cosine => self.estimate_cosine_similarity_simd(prepared, index),
        }
    }

    /// Scans all 2/4-bit codes with [`SimdDotBackend::detect`].
    pub fn search_top_k_simd(
        &self,
        query: &[f32],
        k: usize,
        metric: DistanceMetric,
    ) -> Result<Vec<(usize, f32)>, VectorError> {
        self.search_top_k_simd_with_backend(query, k, metric, SimdDotBackend::detect())
    }

    /// Scans all 2/4-bit codes with an explicit `backend`.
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
    use super::{RaBitQBits, RaBitQFactors, RaBitQStore};
    use crate::rotation::CentroidRotator;
    use crate::{DistanceMetric, VectorError};

    #[test]
    fn factors_layout_is_exactly_eight_bytes() {
        assert_eq!(std::mem::size_of::<RaBitQFactors>(), 8);
        assert_eq!(std::mem::align_of::<RaBitQFactors>(), 4);
        let factors = RaBitQFactors::new(3.0, 0.25);
        assert_eq!(factors.f_add, 3.0);
        assert_eq!(factors.f_rescale, 0.25);
    }

    #[test]
    fn bits_and_packing_sizes() {
        assert_eq!(RaBitQBits::from_bits(1).expect("1"), RaBitQBits::One);
        assert_eq!(RaBitQBits::from_bits(2).expect("2"), RaBitQBits::Two);
        assert_eq!(RaBitQBits::from_bits(4).expect("4"), RaBitQBits::Four);
        assert!(matches!(
            RaBitQBits::from_bits(3),
            Err(VectorError::InvalidBits(3))
        ));
        assert_eq!(RaBitQBits::One.bytes_per_vector(768), 96);
        assert_eq!(RaBitQBits::Two.bytes_per_vector(768), 192);
        assert_eq!(RaBitQBits::Four.bytes_per_vector(768), 384);
        assert_eq!(RaBitQBits::One.compression_ratio(), 32.0);
    }

    #[test]
    fn encodings_have_expected_memory_layout_and_zero_vector() {
        let dim = if cfg!(miri) { 64 } else { 768 };
        let vectors = [vec![0.0f32; dim], vec![1.0f32; dim], vec![-1.0f32; dim]];
        let store = RaBitQStore::build_from_flat(
            &vectors.iter().flatten().copied().collect::<Vec<_>>(),
            dim,
            RaBitQBits::One,
            256,
            if cfg!(miri) { 7 } else { 91 },
        )
        .expect("store");
        assert_eq!(store.len(), 3);
        assert_eq!(store.bytes_per_vector(), dim / 8);
        assert_eq!(store.codes().len(), 3 * store.bytes_per_vector());
        assert_eq!(store.factors().len(), 3);
        assert_eq!(store.factors()[0], RaBitQFactors::new(0.0, 0.0));
        assert!(store.code(0).iter().all(|&b| b == 0));
        assert!(store.factors()[1].f_add > 0.0);
        assert!(store.factors()[1].f_rescale > 0.0);

        let prepared = store.prepare_query(&vectors[1]).expect("prepare");
        let l2 = store.estimate_l2_squared(&prepared, 1);
        assert!(l2 >= 0.0 && l2.is_finite());
        assert!(store.estimate_cosine_similarity(&prepared, 1).is_finite());
        let results = store
            .search_top_k(&vectors[1], 2, DistanceMetric::L2)
            .expect("search");
        assert_eq!(results.len(), 2);
        assert!(results[0].1 >= results[1].1);
    }

    #[test]
    fn rejects_bad_dimensions_and_block_sizes() {
        assert!(matches!(
            CentroidRotator::new(0, 64, 1),
            Err(VectorError::ZeroDimension)
        ));
        assert!(matches!(
            CentroidRotator::new(64, 32, 0),
            Err(VectorError::InvalidBlockSize(32))
        ));
        assert!(matches!(
            RaBitQStore::build_from_flat(&[0.0; 3], 2, RaBitQBits::One, 64, 0),
            Err(VectorError::FlatLengthNotMultiple { dim: 2, len: 3 })
        ));
    }
}
