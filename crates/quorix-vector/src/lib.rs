//! 4-bitplane VPOPCNTDQ HNSW, FastScan IVF, Filtered-DiskANN .qvec, and RaBitQ.

#![deny(unsafe_code)]

pub mod bitplane;
pub mod cache;
pub mod diskann;
pub mod drift;
pub mod f16;
pub mod fastscan;
pub mod fp16_store;
pub mod hnsw;
pub mod ivf_fastscan;
pub mod nested;
pub mod quant_query;
pub mod qvec;
pub mod rabitq;
pub mod rotation;
pub mod scoring;
pub mod simd_bitplane;
pub mod simd_dot;
pub mod simd_exact;
pub mod simd_fastscan;
pub mod sq8;
pub mod two_stage;

use std::fmt;

pub use bitplane::{BitplaneQuery4, QuantizedBitplane4};
pub use cache::{
    KnnCacheKey, KnnCacheStats, KnnCircuitBreakerConfig, KnnEntryBreakdown, KnnGraphCache,
    KnnGraphPin, KnnIndexCacheStats, MAX_KNN_INDEX_THREAD_QTY, default_knn_index_thread_qty,
    parse_knn_memory_limit,
};
pub use diskann::{
    BeamSearchHit, BeamSearchParams, BeamSearchStats, DEFAULT_ADAPTIVE_BEAM_MAX_EXPANSION,
    DEFAULT_DISKANN_BEAM_WIDTH, DEFAULT_RAM_RABITQ_MAX_MATCHES, DEFAULT_RAM_RABITQ_MAX_SELECTIVITY,
    DEFAULT_RESCORE_MIN_CANDIDATES, DEFAULT_RESCORE_OVERSAMPLE, DEFAULT_VAMANA_ALPHA,
    DEFAULT_VAMANA_CHUNK_SIZE, DEFAULT_VAMANA_MAX_DEGREE, DEFAULT_VAMANA_SEARCH_LIST_SIZE,
    DiskAnnPreparedQuery, DiskAnnRamCodes, DiskAnnSegment, FilteredDiskAnnParams,
    FilteredDiskAnnStats, GlobalBeamScheduler, MAX_DISKANN_BEAM_WIDTH, MIN_DISKANN_BEAM_WIDTH,
    OnDiskFilterPath, VamanaConfig, VamanaGraph, build_diskann_artifacts, build_vamana,
    build_vamana_chunked, compute_adaptive_beam_params, default_block_size_for_dim,
    search_on_disk_filtered, select_medoid, write_diskann_segment,
};
pub use drift::{
    CentroidDriftDecision, DEFAULT_CENTROID_DRIFT_THRESHOLD, DriftRebuildResult,
    SegmentCentroidStats, derive_requantized_seed, evaluate_centroid_drift,
    rebuild_hnsw_with_drift_check, requantize_merged_vectors,
};
pub use f16::{
    F16_EXPONENT_MASK, F16_MANTISSA_MASK, F16_SIGN_MASK, f16_bits_to_f32, f16_is_infinite,
    f16_is_nan, f32_to_f16_bits,
};
pub use fastscan::{
    FastScanFlatStore, FastScanPreparedQuery, NRT_FLAT_FASTSCAN_MAX_VECTORS, QuantizedLut4,
};
pub use fp16_store::{Fp16PreparedQuery, Fp16Store};
pub use hnsw::{
    AsyncFp32Rescorer, DEFAULT_EXACT_BRUTE_FORCE_THRESHOLD, DEFAULT_MAX_EF_INFLATION,
    DEFAULT_MAX_RADIAL_RESULTS, FilterExecutionMode, FilteredPlanStrategy, FilteredSearchParams,
    FilteredSearchStats, HnswBuildLimiter, HnswBuildPermit, HnswConfig, HnswGraph, HnswIndex,
    HnswPreparedQuery, HnswQuantization, HnswSearchParams, HnswThreadBudget, HnswThreadPermit,
    HnswVectorStore, RESCORE_DIM_THRESHOLD_768, RESCORE_DIM_THRESHOLD_1000,
    RESCORE_MAX_FIRST_PASS_RESULTS, RESCORE_MIN_FIRST_PASS_RESULTS, RESCORE_OVERSAMPLE_768_TO_999,
    RESCORE_OVERSAMPLE_1000_PLUS, RESCORE_OVERSAMPLE_BELOW_768, RadialConstraint, RescoreStats,
    inflate_ef_search_for_deletes, rescore_first_pass_k,
};
pub use ivf_fastscan::IvfFastScanIndex;
pub use nested::{ParentDiversifiedCollector, ParentDiversifiedHit, resolve_parent_doc};
pub use quant_query::QuantizedQueryU8;
pub use qvec::{
    MAX_QVEC_FOOTER_LEN, QVEC_EMPTY_NEIGHBOR, QVEC_FIELD_META_LEN, QVEC_FOOTER_HEADER_LEN,
    QVEC_FOOTER_MAGIC, QVEC_FORMAT_VERSION, QVEC_HEADER_LEN, QVEC_MAGIC, QVEC_MAX_DOC_ID,
    QVEC_MIN_FILE_LEN, QVEC_SECTOR_SIZE, QVEC_TRAILER_LEN, QVEC_TRAILER_MAGIC, QvecFieldInput,
    QvecFieldMeta, QvecFooter, QvecFormatError, QvecHeader, QvecNodeRecord, QvecReadBatchStats,
    QvecReader, QvecSectorLayout, QvecTrailer, QvecVectorEncoding, QvecWriteSummary, QvecWriter,
};
pub use rabitq::{
    RaBitQBits, RaBitQFactors, RaBitQPreparedQuery, RaBitQQuantizer, RaBitQSimdQuery, RaBitQStore,
};
pub use rotation::{CENTROID_SAMPLE_LIMIT, CentroidRotator, SUPPORTED_BLOCK_SIZES};
pub use scoring::{
    BinaryHammingStore, CompiledRadialThreshold, KnnDataType, KnnEngine, KnnSpaceType,
    ScoreTransform, validate_non_zero_f32,
};
pub use simd_bitplane::{
    BitplaneAccum, BitplaneBackend, dot_4bitplane, dot_4bitplane_with_popcount, popcount_and,
    popcount_bytes,
};
pub use simd_dot::{
    QuantDotAccum, SimdDotBackend, dot_2bit_packed_u8, dot_4bit_packed_u8, dot_u8_i8, dot_u8_u8,
    dot_u8_u8_with_sum_a,
};
pub use simd_exact::{
    ExactSimdBackend, cosine_distance_f32_simd, cosine_similarity_f32_f16_simd,
    cosine_similarity_f32_simd, dot_f16_f16_simd, dot_f32_f16_simd, dot_f32_simd,
    hamming_distance_bytes, l2_f32_simd, l2_squared_f16_f16_simd, l2_squared_f32_f16_simd,
    l2_squared_f32_simd,
};
pub use simd_fastscan::{
    CacheLine64, FASTSCAN_BLOCK_ALIGN, FASTSCAN_BLOCK_VECTORS, FastScanBackend,
    bytes_to_cache_lines, cache_lines_as_bytes, fastscan_accumulate_block32,
};
pub use sq8::{Sq8PreparedQuery, Sq8SimdQuery, Sq8Store};
pub use two_stage::{TwoStageRaBitQ4Store, decompose_4bit_level};

/// Canonical crate identifier for diagnostics and workspace checks.
pub const CRATE_NAME: &str = "quorix-vector";

/// Direct internal DAG dependencies enforced by `cargo xtask check-dag`.
pub const UPSTREAM_CRATES: &[&str] = &[quorix_common::CRATE_NAME, quorix_storage::CRATE_NAME];

/// Errors produced while validating vector dimensions, quantization parameters, or inputs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VectorError {
    /// A vector dimension of zero is not supported.
    ZeroDimension,
    /// The configured FHT block width is not one of `64`, `128`, or `256`.
    InvalidBlockSize(usize),
    /// A vector or flat dataset had a dimension different from the expected one.
    DimensionMismatch {
        /// Expected dimension.
        expected: usize,
        /// Actual dimension or length.
        actual: usize,
    },
    /// A flat dataset length is not an exact multiple of the vector dimension.
    FlatLengthNotMultiple {
        /// Vector dimension.
        dim: usize,
        /// Flat dataset length.
        len: usize,
    },
    /// A packed bit width other than 1, 2, or 4 was requested.
    InvalidBits(u8),
    /// A 4-bitplane kernel was invoked on a store with an incompatible code bit width.
    UnsupportedBitplaneBits {
        /// Required packed bit width.
        expected: u8,
        /// Actual store bit width.
        actual: u8,
    },
    /// A 2/4-bit SIMD dot-product kernel was invoked on a store with an incompatible bit width.
    UnsupportedSimdDotBits {
        /// Actual store bit width.
        actual: u8,
    },
    /// FastScan serialized layout buffers did not match expected dimensions or alignment.
    InvalidFastScanLayout {
        /// Human-readable validation failure.
        reason: String,
    },
    /// Invalid HNSW construction parameter.
    InvalidHnswConfig(String),
    /// Invalid or corrupted HNSW serialized payload.
    InvalidHnswFormat(String),
    /// Concurrent HNSW graph build cap reached.
    BuildConcurrencyLimitReached {
        /// Maximum simultaneous builds permitted by the limiter.
        max_concurrent: usize,
    },
    /// HNSW graph build was cancelled (for example during shutdown or merge abort).
    Cancelled,
}

impl fmt::Display for VectorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroDimension => write!(f, "vector dimension must be greater than zero"),
            Self::InvalidBlockSize(size) => {
                write!(f, "invalid FHT block size {size}; expected 64, 128, or 256")
            }
            Self::DimensionMismatch { expected, actual } => {
                write!(
                    f,
                    "vector dimension mismatch: expected {expected}, got {actual}"
                )
            }
            Self::FlatLengthNotMultiple { dim, len } => write!(
                f,
                "flat dataset length {len} is not a multiple of vector dimension {dim}"
            ),
            Self::InvalidBits(bits) => {
                write!(f, "invalid RaBitQ bit width {bits}; expected 1, 2, or 4")
            }
            Self::UnsupportedBitplaneBits { expected, actual } => write!(
                f,
                "4-bitplane kernel requires {expected}-bit RaBitQ codes, got {actual}-bit"
            ),
            Self::UnsupportedSimdDotBits { actual } => write!(
                f,
                "2/4-bit SIMD dot kernel requires 2-bit or 4-bit RaBitQ codes, got {actual}-bit"
            ),
            Self::InvalidFastScanLayout { reason } => {
                write!(f, "invalid FastScan layout: {reason}")
            }
            Self::InvalidHnswConfig(reason) => write!(f, "invalid HNSW config: {reason}"),
            Self::InvalidHnswFormat(reason) => write!(f, "invalid HNSW format: {reason}"),
            Self::BuildConcurrencyLimitReached { max_concurrent } => write!(
                f,
                "HNSW concurrent build limit reached (max={max_concurrent})"
            ),
            Self::Cancelled => write!(f, "HNSW graph build cancelled"),
        }
    }
}

impl std::error::Error for VectorError {}

/// Distance metric used by the asymmetric estimators and top-k search helpers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DistanceMetric {
    /// Squared Euclidean (L2) distance; lower is better.
    L2,
    /// Inner product; higher is better.
    InnerProduct,
    /// Cosine similarity; higher is better.
    Cosine,
}

/// Validates that a flat row-major dataset is an exact multiple of `dim` and returns its row count.
pub(crate) fn validate_flat_len(flat: &[f32], dim: usize) -> Result<usize, VectorError> {
    if dim == 0 {
        return Err(VectorError::ZeroDimension);
    }
    if !flat.len().is_multiple_of(dim) {
        return Err(VectorError::FlatLengthNotMultiple {
            dim,
            len: flat.len(),
        });
    }
    Ok(flat.len() / dim)
}

pub(crate) fn dot_f32(left: &[f32], right: &[f32]) -> f32 {
    debug_assert_eq!(left.len(), right.len());
    left.iter().zip(right.iter()).map(|(&a, &b)| a * b).sum()
}
