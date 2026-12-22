//! Compact in-RAM quantized code store for zero-I/O DiskANN/Vamana neighbor expansion
//!.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`, zero `unsafe` blocks).

use quorix_common::KnnCompressionLevel;

use crate::bitplane::BitplaneQuery4;
use crate::fp16_store::{Fp16PreparedQuery, Fp16Store};
use crate::rabitq::{RaBitQBits, RaBitQFactors, RaBitQSimdQuery, RaBitQStore};
use crate::simd_exact::{
    ExactSimdBackend, cosine_similarity_f32_simd, dot_f32_simd, l2_squared_f32_simd,
};
use crate::sq8::{Sq8SimdQuery, Sq8Store};
use crate::{DistanceMetric, VectorError, validate_flat_len};

/// Lower-is-better exact distance helper shared across Vamana construction and beam reranking.
#[inline]
#[must_use]
pub(crate) fn exact_distance_f32(left: &[f32], right: &[f32], metric: DistanceMetric) -> f32 {
    let backend = ExactSimdBackend::detect();
    match metric {
        DistanceMetric::L2 => l2_squared_f32_simd(left, right, backend),
        DistanceMetric::Cosine => 1.0 - cosine_similarity_f32_simd(left, right, backend),
        DistanceMetric::InnerProduct => -dot_f32_simd(left, right, backend),
    }
}

/// Converts a lower-is-better internal distance back into [`crate::ScoreTransform`]'s
/// higher-is-better internal score convention (`-d²`, `cos`, `dot`).
#[inline]
#[must_use]
pub(crate) fn internal_score_from_distance(distance: f32, metric: DistanceMetric) -> f32 {
    match metric {
        DistanceMetric::L2 | DistanceMetric::InnerProduct => -distance,
        DistanceMetric::Cosine => 1.0 - distance,
    }
}

/// Selects a valid Block-FHT rotation width (`64`, `128`, or `256`) suited for `dim`.
#[must_use]
pub const fn default_block_size_for_dim(dim: usize) -> usize {
    if dim >= 192 {
        256
    } else if dim >= 96 {
        128
    } else {
        64
    }
}

/// Prepared query representation matching the backing variant of [`DiskAnnRamCodes`].
#[derive(Debug)]
pub enum DiskAnnPreparedQuery {
    /// Prepared 4-bitplane query for `32x` 1-bit RaBitQ.
    RaBitQ1(Box<BitplaneQuery4>),
    /// Prepared SIMD dot-product query for `16x` 2-bit RaBitQ.
    RaBitQ2(RaBitQSimdQuery),
    /// Prepared SIMD dot-product query for `8x` 4-bit RaBitQ.
    RaBitQ4(RaBitQSimdQuery),
    /// Prepared SIMD dot-product query for `4x` SQ8.
    Sq8(Sq8SimdQuery),
    /// Prepared FP16 query for `2x` binary16.
    Fp16(Fp16PreparedQuery),
    /// Raw FP32 query copy for `1x` exact scoring.
    Fp32(Vec<f32>),
}

/// In-RAM quantized vector store used during DiskANN beam expansion to score disk neighbor IDs
/// with zero disk I/O.
#[derive(Debug, Clone)]
pub enum DiskAnnRamCodes {
    /// `32x` — 1-bit RaBitQ + `RaBitQFactors` SoA (`~104 B/vec` at 768D).
    RaBitQ1(RaBitQStore),
    /// `16x` — 2-bit RaBitQ + `RaBitQFactors` SoA.
    RaBitQ2(RaBitQStore),
    /// `8x` — 4-bit RaBitQ + `RaBitQFactors` SoA.
    RaBitQ4(RaBitQStore),
    /// `4x` — 8-bit scalar quantization (SQ8) + `RaBitQFactors` SoA.
    Sq8(Sq8Store),
    /// `2x` — IEEE 754 binary16 (FP16).
    Fp16(Fp16Store),
    /// `1x` — full FP32 vectors in RAM.
    Fp32 {
        /// Vector dimension.
        dim: usize,
        /// Contiguous row-major FP32 vectors (`len == count * dim`).
        vectors: Vec<f32>,
    },
}

impl DiskAnnRamCodes {
    /// Builds an in-RAM quantized code store from row-major `flat` FP32 vectors.
    pub fn build_from_flat(
        flat: &[f32],
        dim: usize,
        level: KnnCompressionLevel,
        block_size: usize,
        seed: u64,
    ) -> Result<Self, VectorError> {
        let _count = validate_flat_len(flat, dim)?;
        match level {
            KnnCompressionLevel::X32 => {
                let store =
                    RaBitQStore::build_from_flat(flat, dim, RaBitQBits::One, block_size, seed)?;
                Ok(Self::RaBitQ1(store))
            }
            KnnCompressionLevel::X16 => {
                let store =
                    RaBitQStore::build_from_flat(flat, dim, RaBitQBits::Two, block_size, seed)?;
                Ok(Self::RaBitQ2(store))
            }
            KnnCompressionLevel::X8 => {
                let store =
                    RaBitQStore::build_from_flat(flat, dim, RaBitQBits::Four, block_size, seed)?;
                Ok(Self::RaBitQ4(store))
            }
            KnnCompressionLevel::X4 => {
                let store = Sq8Store::build_from_flat(flat, dim, block_size, seed)?;
                Ok(Self::Sq8(store))
            }
            KnnCompressionLevel::X2 => {
                let store = Fp16Store::build_from_flat(flat, dim, block_size, seed)?;
                Ok(Self::Fp16(store))
            }
            KnnCompressionLevel::X1 => Ok(Self::Fp32 {
                dim,
                vectors: flat.to_vec(),
            }),
        }
    }

    /// Returns the compression level represented by this store.
    #[must_use]
    pub const fn compression_level(&self) -> KnnCompressionLevel {
        match self {
            Self::RaBitQ1(_) => KnnCompressionLevel::X32,
            Self::RaBitQ2(_) => KnnCompressionLevel::X16,
            Self::RaBitQ4(_) => KnnCompressionLevel::X8,
            Self::Sq8(_) => KnnCompressionLevel::X4,
            Self::Fp16(_) => KnnCompressionLevel::X2,
            Self::Fp32 { .. } => KnnCompressionLevel::X1,
        }
    }

    /// Vector dimension.
    #[must_use]
    pub fn dim(&self) -> usize {
        match self {
            Self::RaBitQ1(s) | Self::RaBitQ2(s) | Self::RaBitQ4(s) => s.dim(),
            Self::Sq8(s) => s.dim(),
            Self::Fp16(s) => s.dim(),
            Self::Fp32 { dim, .. } => *dim,
        }
    }

    /// Number of encoded vectors.
    #[must_use]
    pub fn len(&self) -> usize {
        match self {
            Self::RaBitQ1(s) | Self::RaBitQ2(s) | Self::RaBitQ4(s) => s.len(),
            Self::Sq8(s) => s.len(),
            Self::Fp16(s) => s.len(),
            Self::Fp32 { dim, vectors } => vectors.len().checked_div(*dim).unwrap_or(0),
        }
    }

    /// Returns `true` when the store contains zero vectors.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns the resident quantized code + factor RAM footprint in bytes.
    #[must_use]
    pub fn ram_bytes(&self) -> usize {
        match self {
            Self::RaBitQ1(s) | Self::RaBitQ2(s) | Self::RaBitQ4(s) => {
                s.codes().len() + std::mem::size_of_val(s.factors())
            }
            Self::Sq8(s) => s.codes().len() + std::mem::size_of_val(s.factors()),
            Self::Fp16(s) => std::mem::size_of_val(s.codes()),
            Self::Fp32 { vectors, .. } => std::mem::size_of_val(vectors.as_slice()),
        }
    }

    /// Projected resident code + factor RAM footprint in bytes for `(count, dim, level)`.
    ///
    /// For `1_000_000` `768D` vectors at `32x` (1-bit RaBitQ):
    /// `1_000_000 * (768 / 8 + 8) = 104_000_000` bytes (`~104 MB <= 150 MB`).
    #[must_use]
    pub const fn estimate_ram_bytes(count: usize, dim: usize, level: KnnCompressionLevel) -> usize {
        let factors_bytes = std::mem::size_of::<RaBitQFactors>();
        let per_vec = match level {
            KnnCompressionLevel::X32 => dim.div_ceil(8) + factors_bytes,
            KnnCompressionLevel::X16 => dim.div_ceil(4) + factors_bytes,
            KnnCompressionLevel::X8 => dim.div_ceil(2) + factors_bytes,
            KnnCompressionLevel::X4 => dim + factors_bytes,
            KnnCompressionLevel::X2 => dim * 2,
            KnnCompressionLevel::X1 => dim * 4,
        };
        count.saturating_mul(per_vec)
    }

    /// Prepares a query once for zero-I/O approximate distance scoring across all nodes.
    pub fn prepare_query(&self, query: &[f32]) -> Result<DiskAnnPreparedQuery, VectorError> {
        let expected = self.dim();
        if query.len() != expected {
            return Err(VectorError::DimensionMismatch {
                expected,
                actual: query.len(),
            });
        }
        match self {
            Self::RaBitQ1(s) => Ok(DiskAnnPreparedQuery::RaBitQ1(Box::new(
                s.prepare_query_bitplane4(query)?,
            ))),
            Self::RaBitQ2(s) => Ok(DiskAnnPreparedQuery::RaBitQ2(s.prepare_query_simd(query)?)),
            Self::RaBitQ4(s) => Ok(DiskAnnPreparedQuery::RaBitQ4(s.prepare_query_simd(query)?)),
            Self::Sq8(s) => Ok(DiskAnnPreparedQuery::Sq8(s.prepare_query_simd(query)?)),
            Self::Fp16(s) => Ok(DiskAnnPreparedQuery::Fp16(s.prepare_query(query)?)),
            Self::Fp32 { .. } => Ok(DiskAnnPreparedQuery::Fp32(query.to_vec())),
        }
    }

    /// Computes a lower-is-better approximate distance to `node_id` purely in RAM (zero disk I/O).
    #[inline]
    #[must_use]
    pub fn approx_distance(
        &self,
        prepared: &DiskAnnPreparedQuery,
        node_id: u32,
        metric: DistanceMetric,
    ) -> f32 {
        let idx = node_id as usize;
        match (self, prepared) {
            (Self::RaBitQ1(s), DiskAnnPreparedQuery::RaBitQ1(q)) => match metric {
                DistanceMetric::L2 => s.estimate_l2_squared_bitplane4(q, idx),
                DistanceMetric::Cosine => s.estimate_cosine_distance_bitplane4(q, idx),
                DistanceMetric::InnerProduct => -s.estimate_inner_product_bitplane4(q, idx),
            },
            (Self::RaBitQ2(s), DiskAnnPreparedQuery::RaBitQ2(q))
            | (Self::RaBitQ4(s), DiskAnnPreparedQuery::RaBitQ4(q)) => match metric {
                DistanceMetric::L2 => s.estimate_l2_squared_simd(q, idx),
                DistanceMetric::Cosine => s.estimate_cosine_distance_simd(q, idx),
                DistanceMetric::InnerProduct => -s.estimate_inner_product_simd(q, idx),
            },
            (Self::Sq8(s), DiskAnnPreparedQuery::Sq8(q)) => match metric {
                DistanceMetric::L2 => s.estimate_l2_squared_simd(q, idx),
                DistanceMetric::Cosine => s.estimate_cosine_distance_simd(q, idx),
                DistanceMetric::InnerProduct => -s.estimate_inner_product_simd(q, idx),
            },
            (Self::Fp16(s), DiskAnnPreparedQuery::Fp16(q)) => {
                let backend = ExactSimdBackend::detect();
                match metric {
                    DistanceMetric::L2 => s.estimate_l2_squared_simd(q, idx, backend),
                    DistanceMetric::Cosine => s.estimate_cosine_distance_simd(q, idx, backend),
                    DistanceMetric::InnerProduct => -s.estimate_inner_product_simd(q, idx, backend),
                }
            }
            (Self::Fp32 { dim, vectors }, DiskAnnPreparedQuery::Fp32(q)) => {
                let start = idx * *dim;
                exact_distance_f32(&vectors[start..start + *dim], q, metric)
            }
            _ => f32::INFINITY,
        }
    }
}
