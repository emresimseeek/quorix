//! Section 6 (`VECTORS`) flat FastScan binary codec for small NRT (`< 10K`) segments
//!.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`, zero `unsafe` blocks). All multi-byte fields
//! are strictly Little-Endian.

pub mod qvec_ref;
pub mod reclaim;

pub use qvec_ref::{OnDiskQvecFieldRef, QsegAndQvecIntegrityVerifier, qvec_filename};
pub use reclaim::{
    VectorMergeOutput, VectorMergeRequest, VectorMergeSource, merge_hnsw_vector_segments,
};

use std::error::Error;
use std::fmt;
use std::sync::Arc;

use quorix_common::{
    BreakerKind, CircuitBreakerRegistry, EffectiveLiveDocs, FieldId, MemoryReservation,
    QuorixError, QuorixResult, SecurityContext,
};
use quorix_storage::{AlignedBufPool, PAGE_SIZE, RandomReadWrite, crc32c};
use quorix_vector::{
    AsyncFp32Rescorer, BinaryHammingStore, CentroidRotator, DistanceMetric, FastScanBackend,
    FastScanFlatStore, HnswIndex, HnswSearchParams, KnnDataType, KnnEngine, KnnSpaceType,
    QvecVectorEncoding, RaBitQBits, RaBitQFactors, RescoreStats, ScoreTransform, VectorError,
};
use xxhash_rust::xxh3::xxh3_64;

use crate::ScopedVectorReader;
use crate::qseg::{QsegError, QsegReader, QsegWriter, SectionKind};

/// 4-byte magic starting every Section 6 (`VECTORS`) payload (`*b"QVS6"`).
pub const VECTOR_SECTION_MAGIC: [u8; 4] = *b"QVS6";

/// Active binary format version for Section 6 (`VECTORS`).
pub const VECTOR_SECTION_FORMAT_VERSION: u16 = 1;

/// Fixed byte length of the Section 6 header (`64 B`).
pub const VECTOR_SECTION_HEADER_LEN: usize = 64;

/// Fixed byte length of each vector field directory entry (`64 B`).
pub const VECTOR_FIELD_ENTRY_LEN: usize = 64;

/// Hardware cache-line alignment for vector arrays and FastScan blocks (`64 B`).
pub const VECTOR_SECTION_ALIGN: usize = 64;

/// Fixed byte length of the trailing `XXH3-64` checksum (`8 B`).
pub const VECTOR_SECTION_TRAILER_LEN: usize = 8;

const HEADER_CRC_PREFIX_LEN: usize = 60;

/// Stored layout kind for a field inside `.qseg` Section 6.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum VectorLayoutKind {
    /// Contiguous 32-vector 64B-aligned transposed FastScan blocks (flat NRT `< 10K`).
    FlatFastScan = 1,
    /// Immutable zero-copy `in_memory` HNSW graph + quantized codes + optional cold 4KB FP32.
    InMemoryHnsw = 2,
    /// Packed binary byte vectors evaluated via exact SIMD Hamming popcount.
    BinaryHamming = 3,
    /// Metadata-only reference to an external `O_DIRECT`-only `.qvec` file (`raw_fp32_len == 0`).
    OnDiskQvec = 4,
}

impl VectorLayoutKind {
    fn from_u32(value: u32) -> Result<Self, VectorSectionError> {
        match value {
            1 => Ok(Self::FlatFastScan),
            2 => Ok(Self::InMemoryHnsw),
            3 => Ok(Self::BinaryHamming),
            4 => Ok(Self::OnDiskQvec),
            other => Err(VectorSectionError::InvalidFormat(format!(
                "unknown vector layout kind {other}"
            ))),
        }
    }
}

const HNSW_FIELD_META_LEN: usize = 64;
const ON_DISK_QVEC_META_HEADER_LEN: usize = 16;

/// Errors produced while encoding, decoding, or querying `.qseg` Section 6.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VectorSectionError {
    /// Input field metadata or array lengths were invalid.
    InvalidArgument(String),
    /// Binary payload failed magic, version, alignment, or bounds validation.
    InvalidFormat(String),
    /// Header CRC32C or trailing XXH3-64 checksum did not match.
    ChecksumMismatch(String),
    /// Decoding would exceed the configured `knn` or parent circuit breaker.
    CircuitBreaking(QuorixError),
    /// Underlying `quorix-vector` error.
    Vector(VectorError),
}

impl fmt::Display for VectorSectionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidArgument(msg) => write!(f, "invalid vector section argument: {msg}"),
            Self::InvalidFormat(msg) => write!(f, "invalid vector section format: {msg}"),
            Self::ChecksumMismatch(msg) => write!(f, "vector section checksum mismatch: {msg}"),
            Self::CircuitBreaking(err) => write!(f, "{err}"),
            Self::Vector(err) => write!(f, "vector error: {err}"),
        }
    }
}

impl Error for VectorSectionError {}

impl From<VectorError> for VectorSectionError {
    fn from(value: VectorError) -> Self {
        Self::Vector(value)
    }
}

fn encode_metric(metric: DistanceMetric) -> u8 {
    match metric {
        DistanceMetric::L2 => 0,
        DistanceMetric::InnerProduct => 1,
        DistanceMetric::Cosine => 2,
    }
}

fn decode_metric(tag: u8) -> Result<DistanceMetric, VectorSectionError> {
    match tag {
        0 => Ok(DistanceMetric::L2),
        1 => Ok(DistanceMetric::InnerProduct),
        2 => Ok(DistanceMetric::Cosine),
        other => Err(VectorSectionError::InvalidFormat(format!(
            "unknown distance metric tag {other}"
        ))),
    }
}

fn encode_score_transform(transform: Option<ScoreTransform>) -> [u8; 3] {
    let Some(t) = transform else {
        return [0, 0, 0];
    };
    let engine = match t.engine {
        KnnEngine::Lucene => 1,
        KnnEngine::Faiss => 2,
        KnnEngine::Nmslib => 3,
    };
    let space = match t.space_type {
        KnnSpaceType::L2 => 1,
        KnnSpaceType::CosineSimil => 2,
        KnnSpaceType::InnerProduct => 3,
        KnnSpaceType::Hamming => 4,
    };
    let dtype = match t.data_type {
        KnnDataType::Float => 1,
        KnnDataType::Byte => 2,
        KnnDataType::Binary => 3,
    };
    [engine, space, dtype]
}

fn decode_score_transform(
    engine_tag: u8,
    space_tag: u8,
    dtype_tag: u8,
) -> Result<Option<ScoreTransform>, VectorSectionError> {
    if engine_tag == 0 && space_tag == 0 && dtype_tag == 0 {
        return Ok(None);
    }
    let engine = match engine_tag {
        1 => KnnEngine::Lucene,
        2 => KnnEngine::Faiss,
        3 => KnnEngine::Nmslib,
        other => {
            return Err(VectorSectionError::InvalidFormat(format!(
                "invalid or partial ScoreTransform engine tag {other}"
            )));
        }
    };
    let space_type = match space_tag {
        1 => KnnSpaceType::L2,
        2 => KnnSpaceType::CosineSimil,
        3 => KnnSpaceType::InnerProduct,
        4 => KnnSpaceType::Hamming,
        other => {
            return Err(VectorSectionError::InvalidFormat(format!(
                "invalid or partial ScoreTransform space tag {other}"
            )));
        }
    };
    let data_type = match dtype_tag {
        1 => KnnDataType::Float,
        2 => KnnDataType::Byte,
        3 => KnnDataType::Binary,
        other => {
            return Err(VectorSectionError::InvalidFormat(format!(
                "invalid or partial ScoreTransform data_type tag {other}"
            )));
        }
    };
    ScoreTransform::new(engine, space_type, data_type)
        .map(Some)
        .map_err(|err| VectorSectionError::InvalidFormat(err.to_string()))
}

fn pad_to_align(buf: &mut Vec<u8>, align: usize) {
    let rem = buf.len() % align;
    if rem != 0 {
        buf.resize(buf.len() + (align - rem), 0);
    }
}

fn read_u16_le(bytes: &[u8], offset: usize) -> Result<u16, VectorSectionError> {
    let slice = bytes
        .get(offset..offset + 2)
        .ok_or_else(|| VectorSectionError::InvalidFormat("truncated u16".to_owned()))?;
    Ok(u16::from_le_bytes([slice[0], slice[1]]))
}

fn read_u32_le(bytes: &[u8], offset: usize) -> Result<u32, VectorSectionError> {
    let slice = bytes
        .get(offset..offset + 4)
        .ok_or_else(|| VectorSectionError::InvalidFormat("truncated u32".to_owned()))?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn read_u64_le(bytes: &[u8], offset: usize) -> Result<u64, VectorSectionError> {
    let slice = bytes
        .get(offset..offset + 8)
        .ok_or_else(|| VectorSectionError::InvalidFormat("truncated u64".to_owned()))?;
    Ok(u64::from_le_bytes([
        slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
    ]))
}

enum PendingVectorField {
    FlatFastScan {
        field_name: String,
        metric: DistanceMetric,
        doc_ids: Vec<u32>,
        store: Box<FastScanFlatStore>,
        score_transform: Option<ScoreTransform>,
    },
    InMemoryHnsw {
        field_name: String,
        doc_ids: Vec<u32>,
        index: Box<HnswIndex>,
        raw_fp32: Option<Vec<f32>>,
        score_transform: Option<ScoreTransform>,
    },
    BinaryHamming {
        field_name: String,
        doc_ids: Vec<u32>,
        store: BinaryHammingStore,
        score_transform: ScoreTransform,
    },
    OnDiskQvec(OnDiskQvecFieldRef),
}

impl PendingVectorField {
    fn field_name(&self) -> &str {
        match self {
            Self::FlatFastScan { field_name, .. }
            | Self::InMemoryHnsw { field_name, .. }
            | Self::BinaryHamming { field_name, .. } => field_name,
            Self::OnDiskQvec(field_ref) => &field_ref.field_name,
        }
    }
}

/// Builder for `.qseg` Section 6 (`VECTORS`) storing flat FastScan and/or `in_memory` HNSW fields.
#[derive(Default)]
pub struct VectorSectionWriter {
    fields: Vec<PendingVectorField>,
}

impl VectorSectionWriter {
    /// Creates an empty Section 6 writer.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers a flat transposed FastScan vector field for serialization.
    pub fn add_flat_fastscan_field(
        &mut self,
        field_name: impl Into<String>,
        metric: DistanceMetric,
        doc_ids: Vec<u32>,
        store: FastScanFlatStore,
    ) -> Result<(), VectorSectionError> {
        self.add_flat_fastscan_field_opt_transform(field_name, metric, doc_ids, store, None)
    }

    /// Registers a flat transposed FastScan vector field with an explicit OpenSearch 3.10.1
    /// [`ScoreTransform`].
    pub fn add_flat_fastscan_field_with_transform(
        &mut self,
        field_name: impl Into<String>,
        metric: DistanceMetric,
        doc_ids: Vec<u32>,
        store: FastScanFlatStore,
        score_transform: ScoreTransform,
    ) -> Result<(), VectorSectionError> {
        score_transform
            .validate()
            .map_err(|err| VectorSectionError::InvalidArgument(err.to_string()))?;
        if score_transform.internal_metric() != Some(metric) {
            return Err(VectorSectionError::InvalidArgument(format!(
                "score_transform space [{}] does not match metric [{metric:?}]",
                score_transform.space_type.as_str()
            )));
        }
        self.add_flat_fastscan_field_opt_transform(
            field_name,
            metric,
            doc_ids,
            store,
            Some(score_transform),
        )
    }

    fn add_flat_fastscan_field_opt_transform(
        &mut self,
        field_name: impl Into<String>,
        metric: DistanceMetric,
        doc_ids: Vec<u32>,
        store: FastScanFlatStore,
        score_transform: Option<ScoreTransform>,
    ) -> Result<(), VectorSectionError> {
        let field_name = field_name.into();
        if field_name.is_empty() {
            return Err(VectorSectionError::InvalidArgument(
                "field_name must not be empty".to_owned(),
            ));
        }
        if self.fields.iter().any(|f| f.field_name() == field_name) {
            return Err(VectorSectionError::InvalidArgument(format!(
                "duplicate vector field '{field_name}'"
            )));
        }
        if doc_ids.len() != store.len() {
            return Err(VectorSectionError::InvalidArgument(format!(
                "doc_ids length ({}) must equal store vector count ({})",
                doc_ids.len(),
                store.len()
            )));
        }
        self.fields.push(PendingVectorField::FlatFastScan {
            field_name,
            metric,
            doc_ids,
            store: Box::new(store),
            score_transform,
        });
        Ok(())
    }

    /// Registers an `in_memory` HNSW field plus optional 4KB-aligned cold raw FP32 vectors.
    pub fn add_hnsw_field(
        &mut self,
        field_name: impl Into<String>,
        doc_ids: Vec<u32>,
        index: HnswIndex,
        raw_fp32: Option<&[f32]>,
    ) -> Result<(), VectorSectionError> {
        self.add_hnsw_field_opt_transform(field_name, doc_ids, index, raw_fp32, None)
    }

    /// Registers an `in_memory` HNSW field with an explicit OpenSearch 3.10.1 [`ScoreTransform`]
    /// plus optional 4KB-aligned cold raw FP32 vectors.
    pub fn add_hnsw_field_with_transform(
        &mut self,
        field_name: impl Into<String>,
        doc_ids: Vec<u32>,
        index: HnswIndex,
        raw_fp32: Option<&[f32]>,
        score_transform: ScoreTransform,
    ) -> Result<(), VectorSectionError> {
        score_transform
            .validate()
            .map_err(|err| VectorSectionError::InvalidArgument(err.to_string()))?;
        if score_transform.internal_metric() != Some(index.config().metric) {
            return Err(VectorSectionError::InvalidArgument(format!(
                "score_transform space [{}] does not match HNSW metric [{:?}]",
                score_transform.space_type.as_str(),
                index.config().metric
            )));
        }
        self.add_hnsw_field_opt_transform(
            field_name,
            doc_ids,
            index,
            raw_fp32,
            Some(score_transform),
        )
    }

    fn add_hnsw_field_opt_transform(
        &mut self,
        field_name: impl Into<String>,
        doc_ids: Vec<u32>,
        index: HnswIndex,
        raw_fp32: Option<&[f32]>,
        score_transform: Option<ScoreTransform>,
    ) -> Result<(), VectorSectionError> {
        let field_name = field_name.into();
        if field_name.is_empty() {
            return Err(VectorSectionError::InvalidArgument(
                "field_name must not be empty".to_owned(),
            ));
        }
        if self.fields.iter().any(|f| f.field_name() == field_name) {
            return Err(VectorSectionError::InvalidArgument(format!(
                "duplicate vector field '{field_name}'"
            )));
        }
        if doc_ids.len() != index.len() {
            return Err(VectorSectionError::InvalidArgument(format!(
                "doc_ids length ({}) must equal HNSW vector count ({})",
                doc_ids.len(),
                index.len()
            )));
        }
        let owned_fp32 = if let Some(flat) = raw_fp32 {
            let expected = index.len() * index.dim();
            if flat.len() != expected {
                return Err(VectorSectionError::InvalidArgument(format!(
                    "raw_fp32 length ({}) must equal count * dim ({expected})",
                    flat.len()
                )));
            }
            Some(flat.to_vec())
        } else {
            None
        };
        self.fields.push(PendingVectorField::InMemoryHnsw {
            field_name,
            doc_ids,
            index: Box::new(index),
            raw_fp32: owned_fp32,
            score_transform,
        });
        Ok(())
    }

    /// Registers a packed binary Hamming vector field (`data_type: binary`, `space_type: hamming`).
    pub fn add_binary_hamming_field(
        &mut self,
        field_name: impl Into<String>,
        doc_ids: Vec<u32>,
        store: BinaryHammingStore,
        engine: KnnEngine,
    ) -> Result<(), VectorSectionError> {
        let field_name = field_name.into();
        if field_name.is_empty() {
            return Err(VectorSectionError::InvalidArgument(
                "field_name must not be empty".to_owned(),
            ));
        }
        if self.fields.iter().any(|f| f.field_name() == field_name) {
            return Err(VectorSectionError::InvalidArgument(format!(
                "duplicate vector field '{field_name}'"
            )));
        }
        if doc_ids.len() != store.len() {
            return Err(VectorSectionError::InvalidArgument(format!(
                "doc_ids length ({}) must equal binary store vector count ({})",
                doc_ids.len(),
                store.len()
            )));
        }
        let score_transform =
            ScoreTransform::new(engine, KnnSpaceType::Hamming, KnnDataType::Binary)
                .map_err(|err| VectorSectionError::InvalidArgument(err.to_string()))?;
        self.fields.push(PendingVectorField::BinaryHamming {
            field_name,
            doc_ids,
            store,
            score_transform,
        });
        Ok(())
    }

    /// Registers a metadata-only `mode: on_disk` `.qvec` field reference (`raw_fp32_len == 0`).
    ///
    /// Asserts that no raw FP32/FP16 vector bytes are embedded inside `.qseg` Section 6.
    pub fn add_on_disk_qvec_field(
        &mut self,
        field_ref: OnDiskQvecFieldRef,
    ) -> Result<(), VectorSectionError> {
        if field_ref.field_name.is_empty() {
            return Err(VectorSectionError::InvalidArgument(
                "field_name must not be empty".to_owned(),
            ));
        }
        if field_ref.qvec_filename.is_empty() {
            return Err(VectorSectionError::InvalidArgument(
                "qvec_filename must not be empty".to_owned(),
            ));
        }
        if field_ref.dim == 0 {
            return Err(VectorSectionError::InvalidArgument(
                "on_disk .qvec field dim must be greater than zero".to_owned(),
            ));
        }
        if field_ref.raw_fp32_len != 0 {
            return Err(VectorSectionError::InvalidArgument(format!(
                "on_disk .qvec field '{}' must have raw_fp32_len == 0 in .qseg Section 6 (got {})",
                field_ref.field_name, field_ref.raw_fp32_len
            )));
        }
        if let Some(transform) = field_ref.score_transform {
            transform
                .validate()
                .map_err(|err| VectorSectionError::InvalidArgument(err.to_string()))?;
            if transform.internal_metric() != Some(field_ref.metric) {
                return Err(VectorSectionError::InvalidArgument(format!(
                    "score_transform space [{}] does not match metric [{:?}]",
                    transform.space_type.as_str(),
                    field_ref.metric
                )));
            }
        }
        if self
            .fields
            .iter()
            .any(|f| f.field_name() == field_ref.field_name)
        {
            return Err(VectorSectionError::InvalidArgument(format!(
                "duplicate vector field '{}'",
                field_ref.field_name
            )));
        }
        self.fields.push(PendingVectorField::OnDiskQvec(field_ref));
        Ok(())
    }

    /// Serializes all registered vector fields into a checksummed Little-Endian Section 6 blob.
    ///
    /// Hot metadata/graphs/quantized codes are written first (64B-aligned); optional cold FP32
    /// vectors are placed at the end on 4KB (`PAGE_SIZE`) boundaries so readers never fault them
    /// in during `decode`.
    pub fn encode(&self) -> Result<Vec<u8>, VectorSectionError> {
        let field_count = u32::try_from(self.fields.len()).map_err(|_| {
            VectorSectionError::InvalidArgument("field_count exceeds u32::MAX".to_owned())
        })?;
        let dir_start = VECTOR_SECTION_HEADER_LEN;
        let dir_len = self.fields.len() * VECTOR_FIELD_ENTRY_LEN;
        let mut buf = vec![0u8; dir_start + dir_len];
        let mut deferred_fp32: Vec<(usize, &Vec<f32>)> = Vec::new();

        for (i, field) in self.fields.iter().enumerate() {
            let entry_off = dir_start + i * VECTOR_FIELD_ENTRY_LEN;
            match field {
                PendingVectorField::FlatFastScan {
                    field_name,
                    metric,
                    doc_ids,
                    store,
                    score_transform,
                } => {
                    let name_bytes = field_name.as_bytes();
                    let name_offset = u32::try_from(buf.len()).map_err(|_| {
                        VectorSectionError::InvalidArgument("section exceeds u32 offset".to_owned())
                    })?;
                    let name_len = u32::try_from(name_bytes.len()).map_err(|_| {
                        VectorSectionError::InvalidArgument(
                            "field name exceeds u32 length".to_owned(),
                        )
                    })?;
                    buf.extend_from_slice(name_bytes);

                    pad_to_align(&mut buf, VECTOR_SECTION_ALIGN);
                    let centroid_offset = u32::try_from(buf.len()).map_err(|_| {
                        VectorSectionError::InvalidArgument("section exceeds u32 offset".to_owned())
                    })?;
                    for &val in store.rotator().centroid() {
                        buf.extend_from_slice(&val.to_le_bytes());
                    }

                    pad_to_align(&mut buf, VECTOR_SECTION_ALIGN);
                    let doc_ids_offset = u32::try_from(buf.len()).map_err(|_| {
                        VectorSectionError::InvalidArgument("section exceeds u32 offset".to_owned())
                    })?;
                    for &doc_id in doc_ids {
                        buf.extend_from_slice(&doc_id.to_le_bytes());
                    }

                    pad_to_align(&mut buf, VECTOR_SECTION_ALIGN);
                    let factors_offset = u32::try_from(buf.len()).map_err(|_| {
                        VectorSectionError::InvalidArgument("section exceeds u32 offset".to_owned())
                    })?;
                    for factor in store.factors() {
                        buf.extend_from_slice(&factor.f_add.to_le_bytes());
                        buf.extend_from_slice(&factor.f_rescale.to_le_bytes());
                    }

                    pad_to_align(&mut buf, VECTOR_SECTION_ALIGN);
                    let blocks_offset = u32::try_from(buf.len()).map_err(|_| {
                        VectorSectionError::InvalidArgument("section exceeds u32 offset".to_owned())
                    })?;
                    let block_bytes = store.blocks_as_bytes();
                    let blocks_len = u32::try_from(block_bytes.len()).map_err(|_| {
                        VectorSectionError::InvalidArgument("blocks exceed u32 length".to_owned())
                    })?;
                    buf.extend_from_slice(block_bytes);

                    buf[entry_off..entry_off + 4]
                        .copy_from_slice(&(VectorLayoutKind::FlatFastScan as u32).to_le_bytes());
                    buf[entry_off + 4] = store.bits().bits() as u8;
                    buf[entry_off + 5] = encode_metric(*metric);
                    buf[entry_off + 6..entry_off + 8].copy_from_slice(
                        &(store.rotator().configured_block_size() as u16).to_le_bytes(),
                    );
                    buf[entry_off + 8..entry_off + 12]
                        .copy_from_slice(&(store.dim() as u32).to_le_bytes());
                    buf[entry_off + 12..entry_off + 16]
                        .copy_from_slice(&(store.len() as u32).to_le_bytes());
                    buf[entry_off + 16..entry_off + 24]
                        .copy_from_slice(&store.rotator().seed().to_le_bytes());
                    buf[entry_off + 24..entry_off + 28].copy_from_slice(&name_offset.to_le_bytes());
                    buf[entry_off + 28..entry_off + 32].copy_from_slice(&name_len.to_le_bytes());
                    buf[entry_off + 32..entry_off + 36]
                        .copy_from_slice(&centroid_offset.to_le_bytes());
                    buf[entry_off + 36..entry_off + 40]
                        .copy_from_slice(&doc_ids_offset.to_le_bytes());
                    buf[entry_off + 40..entry_off + 44]
                        .copy_from_slice(&factors_offset.to_le_bytes());
                    buf[entry_off + 44..entry_off + 48]
                        .copy_from_slice(&blocks_offset.to_le_bytes());
                    buf[entry_off + 48..entry_off + 52].copy_from_slice(&blocks_len.to_le_bytes());
                    buf[entry_off + 52..entry_off + 55]
                        .copy_from_slice(&encode_score_transform(*score_transform));
                }
                PendingVectorField::InMemoryHnsw {
                    field_name,
                    doc_ids,
                    index,
                    raw_fp32,
                    score_transform,
                } => {
                    let name_bytes = field_name.as_bytes();
                    let name_offset = u32::try_from(buf.len()).map_err(|_| {
                        VectorSectionError::InvalidArgument("section exceeds u32 offset".to_owned())
                    })?;
                    let name_len = u32::try_from(name_bytes.len()).map_err(|_| {
                        VectorSectionError::InvalidArgument(
                            "field name exceeds u32 length".to_owned(),
                        )
                    })?;
                    buf.extend_from_slice(name_bytes);

                    pad_to_align(&mut buf, VECTOR_SECTION_ALIGN);
                    let doc_ids_offset = u32::try_from(buf.len()).map_err(|_| {
                        VectorSectionError::InvalidArgument("section exceeds u32 offset".to_owned())
                    })?;
                    for &doc_id in doc_ids {
                        buf.extend_from_slice(&doc_id.to_le_bytes());
                    }

                    pad_to_align(&mut buf, VECTOR_SECTION_ALIGN);
                    let meta_offset = u32::try_from(buf.len()).map_err(|_| {
                        VectorSectionError::InvalidArgument("section exceeds u32 offset".to_owned())
                    })?;
                    buf.resize(buf.len() + HNSW_FIELD_META_LEN, 0);
                    let index_bytes = index.encode_bytes();
                    let index_len_u64 = index_bytes.len() as u64;
                    buf[meta_offset as usize..meta_offset as usize + 8]
                        .copy_from_slice(&index_len_u64.to_le_bytes());
                    buf.extend_from_slice(&index_bytes);
                    let total_blob_len = u32::try_from(HNSW_FIELD_META_LEN + index_bytes.len())
                        .map_err(|_| {
                            VectorSectionError::InvalidArgument(
                                "HNSW payload exceeds u32 length".to_owned(),
                            )
                        })?;

                    if let Some(flat) = raw_fp32 {
                        deferred_fp32.push((meta_offset as usize, flat));
                    }

                    let cfg = index.config();
                    buf[entry_off..entry_off + 4]
                        .copy_from_slice(&(VectorLayoutKind::InMemoryHnsw as u32).to_le_bytes());
                    buf[entry_off + 4] = cfg.quantization as u8;
                    buf[entry_off + 5] = encode_metric(cfg.metric);
                    buf[entry_off + 6..entry_off + 8]
                        .copy_from_slice(&(cfg.block_size as u16).to_le_bytes());
                    buf[entry_off + 8..entry_off + 12]
                        .copy_from_slice(&(index.dim() as u32).to_le_bytes());
                    buf[entry_off + 12..entry_off + 16]
                        .copy_from_slice(&(index.len() as u32).to_le_bytes());
                    buf[entry_off + 16..entry_off + 24].copy_from_slice(&cfg.seed.to_le_bytes());
                    buf[entry_off + 24..entry_off + 28].copy_from_slice(&name_offset.to_le_bytes());
                    buf[entry_off + 28..entry_off + 32].copy_from_slice(&name_len.to_le_bytes());
                    buf[entry_off + 36..entry_off + 40]
                        .copy_from_slice(&doc_ids_offset.to_le_bytes());
                    buf[entry_off + 44..entry_off + 48].copy_from_slice(&meta_offset.to_le_bytes());
                    buf[entry_off + 48..entry_off + 52]
                        .copy_from_slice(&total_blob_len.to_le_bytes());
                    buf[entry_off + 52..entry_off + 55]
                        .copy_from_slice(&encode_score_transform(*score_transform));
                }
                PendingVectorField::BinaryHamming {
                    field_name,
                    doc_ids,
                    store,
                    score_transform,
                } => {
                    let name_bytes = field_name.as_bytes();
                    let name_offset = u32::try_from(buf.len()).map_err(|_| {
                        VectorSectionError::InvalidArgument("section exceeds u32 offset".to_owned())
                    })?;
                    let name_len = u32::try_from(name_bytes.len()).map_err(|_| {
                        VectorSectionError::InvalidArgument(
                            "field name exceeds u32 length".to_owned(),
                        )
                    })?;
                    buf.extend_from_slice(name_bytes);

                    pad_to_align(&mut buf, VECTOR_SECTION_ALIGN);
                    let doc_ids_offset = u32::try_from(buf.len()).map_err(|_| {
                        VectorSectionError::InvalidArgument("section exceeds u32 offset".to_owned())
                    })?;
                    for &doc_id in doc_ids {
                        buf.extend_from_slice(&doc_id.to_le_bytes());
                    }

                    pad_to_align(&mut buf, VECTOR_SECTION_ALIGN);
                    let blocks_offset = u32::try_from(buf.len()).map_err(|_| {
                        VectorSectionError::InvalidArgument("section exceeds u32 offset".to_owned())
                    })?;
                    let raw = store.as_bytes();
                    let blocks_len = u32::try_from(raw.len()).map_err(|_| {
                        VectorSectionError::InvalidArgument(
                            "binary vector payload exceeds u32 length".to_owned(),
                        )
                    })?;
                    buf.extend_from_slice(raw);

                    buf[entry_off..entry_off + 4]
                        .copy_from_slice(&(VectorLayoutKind::BinaryHamming as u32).to_le_bytes());
                    buf[entry_off + 8..entry_off + 12]
                        .copy_from_slice(&(store.dim_bits() as u32).to_le_bytes());
                    buf[entry_off + 12..entry_off + 16]
                        .copy_from_slice(&(store.len() as u32).to_le_bytes());
                    buf[entry_off + 24..entry_off + 28].copy_from_slice(&name_offset.to_le_bytes());
                    buf[entry_off + 28..entry_off + 32].copy_from_slice(&name_len.to_le_bytes());
                    buf[entry_off + 36..entry_off + 40]
                        .copy_from_slice(&doc_ids_offset.to_le_bytes());
                    buf[entry_off + 44..entry_off + 48]
                        .copy_from_slice(&blocks_offset.to_le_bytes());
                    buf[entry_off + 48..entry_off + 52].copy_from_slice(&blocks_len.to_le_bytes());
                    buf[entry_off + 52..entry_off + 55]
                        .copy_from_slice(&encode_score_transform(Some(*score_transform)));
                }
                PendingVectorField::OnDiskQvec(field_ref) => {
                    assert_eq!(
                        field_ref.raw_fp32_len, 0,
                        "on_disk .qvec field '{}' must not embed raw vectors in .qseg Section 6",
                        field_ref.field_name
                    );
                    let name_bytes = field_ref.field_name.as_bytes();
                    let name_offset = u32::try_from(buf.len()).map_err(|_| {
                        VectorSectionError::InvalidArgument("section exceeds u32 offset".to_owned())
                    })?;
                    let name_len = u32::try_from(name_bytes.len()).map_err(|_| {
                        VectorSectionError::InvalidArgument(
                            "field name exceeds u32 length".to_owned(),
                        )
                    })?;
                    buf.extend_from_slice(name_bytes);

                    pad_to_align(&mut buf, VECTOR_SECTION_ALIGN);
                    let meta_offset = u32::try_from(buf.len()).map_err(|_| {
                        VectorSectionError::InvalidArgument("section exceeds u32 offset".to_owned())
                    })?;
                    let qvec_name_bytes = field_ref.qvec_filename.as_bytes();
                    let qvec_name_len = u32::try_from(qvec_name_bytes.len()).map_err(|_| {
                        VectorSectionError::InvalidArgument(
                            "qvec_filename exceeds u32 length".to_owned(),
                        )
                    })?;
                    buf.extend_from_slice(&0u64.to_le_bytes()); // raw_fp32_len == 0
                    buf.extend_from_slice(&field_ref.max_degree.to_le_bytes());
                    buf.extend_from_slice(&qvec_name_len.to_le_bytes());
                    buf.extend_from_slice(qvec_name_bytes);
                    let meta_len =
                        u32::try_from(ON_DISK_QVEC_META_HEADER_LEN + qvec_name_bytes.len())
                            .map_err(|_| {
                                VectorSectionError::InvalidArgument(
                                    "on_disk .qvec metadata exceeds u32 length".to_owned(),
                                )
                            })?;

                    buf[entry_off..entry_off + 4]
                        .copy_from_slice(&(VectorLayoutKind::OnDiskQvec as u32).to_le_bytes());
                    buf[entry_off + 4] = field_ref.encoding as u8;
                    buf[entry_off + 5] = encode_metric(field_ref.metric);
                    buf[entry_off + 8..entry_off + 12]
                        .copy_from_slice(&field_ref.dim.to_le_bytes());
                    buf[entry_off + 12..entry_off + 16]
                        .copy_from_slice(&field_ref.node_count.to_le_bytes());
                    buf[entry_off + 16..entry_off + 24]
                        .copy_from_slice(&u64::from(field_ref.field_id).to_le_bytes());
                    buf[entry_off + 24..entry_off + 28].copy_from_slice(&name_offset.to_le_bytes());
                    buf[entry_off + 28..entry_off + 32].copy_from_slice(&name_len.to_le_bytes());
                    // doc_ids_offset (36..40) intentionally 0; doc_ids live only in .qvec footer.
                    buf[entry_off + 44..entry_off + 48].copy_from_slice(&meta_offset.to_le_bytes());
                    buf[entry_off + 48..entry_off + 52].copy_from_slice(&meta_len.to_le_bytes());
                    buf[entry_off + 52..entry_off + 55]
                        .copy_from_slice(&encode_score_transform(field_ref.score_transform));
                }
            }
        }

        // Write cold raw FP32 vectors strictly on 4KB page boundaries at the tail of Section 6.
        for (meta_off, flat) in deferred_fp32 {
            pad_to_align(&mut buf, PAGE_SIZE);
            let fp32_rel_offset = buf.len() as u64;
            let fp32_byte_len = (flat.len() * 4) as u64;
            buf.reserve(flat.len() * 4);
            for &v in flat {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            buf[meta_off + 8..meta_off + 16].copy_from_slice(&fp32_rel_offset.to_le_bytes());
            buf[meta_off + 16..meta_off + 24].copy_from_slice(&fp32_byte_len.to_le_bytes());
        }

        buf[0..4].copy_from_slice(&VECTOR_SECTION_MAGIC);
        buf[4..6].copy_from_slice(&VECTOR_SECTION_FORMAT_VERSION.to_le_bytes());
        buf[6..8].copy_from_slice(&0u16.to_le_bytes());
        buf[8..12].copy_from_slice(&field_count.to_le_bytes());
        let header_crc = crc32c(&buf[0..HEADER_CRC_PREFIX_LEN]);
        buf[HEADER_CRC_PREFIX_LEN..VECTOR_SECTION_HEADER_LEN]
            .copy_from_slice(&header_crc.to_le_bytes());

        let checksum = xxh3_64(&buf);
        buf.extend_from_slice(&checksum.to_le_bytes());
        Ok(buf)
    }

    /// Encodes and adds Section 6 (`VECTORS`) to `writer`.
    pub fn write_to_qseg(&self, writer: &mut QsegWriter) -> Result<usize, QsegError> {
        let encoded = self.encode().map_err(|err| QsegError::InvalidArgument {
            reason: err.to_string(),
        })?;
        let byte_len = encoded.len();
        writer.add_section(SectionKind::Vectors, encoded)?;
        Ok(byte_len)
    }
}

/// Decoded flat FastScan field loaded directly from `.qseg` Section 6 without re-transposition.
#[derive(Debug, Clone)]
pub struct FlatFastScanFieldReader {
    /// Field name.
    pub field_name: String,
    /// Configured default distance metric.
    pub metric: DistanceMetric,
    /// Segment-local document IDs aligned with `store` indices.
    pub doc_ids: Vec<u32>,
    /// Pre-transposed 64B-aligned FastScan store.
    pub store: FastScanFlatStore,
    /// Optional OpenSearch 3.10.1 engine-specific score transform persisted for this field.
    pub score_transform: Option<ScoreTransform>,
}

/// Decoded `in_memory` HNSW field loaded from `.qseg` Section 6.
///
/// Cold raw FP32 bytes are NOT copied into RAM during decode; only their 4KB-aligned relative
/// offset and byte length are recorded for [`VectorSectionReader::search_hnsw_rescored_scoped`].
#[derive(Debug, Clone)]
pub struct HnswFieldReader {
    /// Field name.
    pub field_name: String,
    /// Configured distance metric.
    pub metric: DistanceMetric,
    /// Segment-local document IDs aligned with `index` node IDs.
    pub doc_ids: Vec<u32>,
    /// Hot immutable graph + zero-copy quantized vector store.
    pub index: HnswIndex,
    /// Optional Section-6-relative offset of cold 4KB-aligned raw FP32 vectors.
    pub fp32_section_rel_offset: Option<u64>,
    /// Byte length of the cold raw FP32 vector array (`0` when absent).
    pub fp32_byte_len: u64,
    /// Optional OpenSearch 3.10.1 engine-specific score transform persisted for this field.
    pub score_transform: Option<ScoreTransform>,
}

/// Decoded packed binary Hamming vector field loaded from `.qseg` Section 6.
#[derive(Debug, Clone)]
pub struct BinaryHammingFieldReader {
    /// Field name.
    pub field_name: String,
    /// Segment-local document IDs aligned with `store` indices.
    pub doc_ids: Vec<u32>,
    /// Packed binary byte vector store (`dim_bits` multiple of 8).
    pub store: BinaryHammingStore,
    /// Persisted OpenSearch 3.10.1 engine-specific score transform (`hamming`/`binary`).
    pub score_transform: ScoreTransform,
}

impl HnswFieldReader {
    /// Iterates `(doc_id, exact_fp32_row)` directly from Section 6 when exact coordinates are
    /// present (cold 4KB-aligned FP32 tail or `HnswVectorStore::Fp32`).
    ///
    /// Returns `false` without calling `f` when the field is quantized without an FP32 tail so
    /// merges fall back to `_source` instead of compounding quantization error.
    pub fn for_each_exact_f32_vector(
        &self,
        section_bytes: Option<&[u8]>,
        mut f: impl FnMut(u32, &[f32]),
    ) -> bool {
        let dim = self.index.dim();
        if let (Some(sec), Some(rel)) = (section_bytes, self.fp32_section_rel_offset)
            && let Some(row_bytes) = dim.checked_mul(4)
            && let (Ok(base), Ok(len)) = (usize::try_from(rel), usize::try_from(self.fp32_byte_len))
            && let Some(end) = base.checked_add(len)
            && let Some(fp32_bytes) = sec.get(base..end)
            && fp32_bytes.len() == self.doc_ids.len().saturating_mul(row_bytes)
        {
            let mut row = vec![0.0f32; dim];
            for (i, &doc_id) in self.doc_ids.iter().enumerate() {
                let off = i * row_bytes;
                for (dst, chunk) in row
                    .iter_mut()
                    .zip(fp32_bytes[off..off + row_bytes].as_chunks::<4>().0)
                {
                    *dst = f32::from_le_bytes(*chunk);
                }
                f(doc_id, &row);
            }
            return true;
        }
        if let quorix_vector::HnswVectorStore::Fp32 { dim: sdim, vectors } = self.index.store()
            && *sdim == dim
            && vectors.len() == self.doc_ids.len().saturating_mul(dim)
        {
            for (i, &doc_id) in self.doc_ids.iter().enumerate() {
                let off = i * dim;
                f(doc_id, &vectors[off..off + dim]);
            }
            return true;
        }
        false
    }
}

impl BinaryHammingFieldReader {
    /// Iterates `(doc_id, packed_bytes)` directly from Section 6.
    pub fn for_each_vector(&self, mut f: impl FnMut(u32, &[u8])) {
        for (i, &doc_id) in self.doc_ids.iter().enumerate() {
            if let Some(vec) = self.store.vector(i) {
                f(doc_id, vec);
            }
        }
    }
}

/// Decoded `.qseg` Section 6 (`VECTORS`) reader enforcing fail-closed FLS & DLS filtering.
#[derive(Debug, Clone)]
pub struct VectorSectionReader {
    fields: Vec<FlatFastScanFieldReader>,
    hnsw_fields: Vec<HnswFieldReader>,
    binary_fields: Vec<BinaryHammingFieldReader>,
    on_disk_qvec_fields: Vec<OnDiskQvecFieldRef>,
    heap_bytes: usize,
    _reservation: Option<Arc<MemoryReservation>>,
}

fn estimate_section_heap_bytes(
    payload: &[u8],
    field_count: usize,
) -> Result<usize, VectorSectionError> {
    let overflow = || VectorSectionError::InvalidFormat("vector heap estimate overflow".to_owned());
    let mut total = 0usize;
    for i in 0..field_count {
        let entry_off = VECTOR_SECTION_HEADER_LEN + i * VECTOR_FIELD_ENTRY_LEN;
        let layout = VectorLayoutKind::from_u32(read_u32_le(payload, entry_off)?)?;
        let dim = read_u32_le(payload, entry_off + 8)? as usize;
        let vector_count = read_u32_le(payload, entry_off + 12)? as usize;
        let blocks_offset = read_u32_le(payload, entry_off + 44)? as usize;
        let blocks_len = read_u32_le(payload, entry_off + 48)? as usize;
        if layout == VectorLayoutKind::OnDiskQvec {
            continue;
        }
        let doc_ids_bytes = vector_count.checked_mul(4).ok_or_else(overflow)?;
        total = total.checked_add(doc_ids_bytes).ok_or_else(overflow)?;
        let field_bytes = match layout {
            VectorLayoutKind::FlatFastScan => {
                let centroid = dim.checked_mul(4).ok_or_else(overflow)?;
                let factors = vector_count
                    .checked_mul(std::mem::size_of::<RaBitQFactors>())
                    .ok_or_else(overflow)?;
                centroid
                    .checked_add(factors)
                    .and_then(|v| v.checked_add(blocks_len))
                    .ok_or_else(overflow)?
            }
            VectorLayoutKind::InMemoryHnsw => {
                if blocks_len < HNSW_FIELD_META_LEN {
                    return Err(VectorSectionError::InvalidFormat(
                        "truncated HNSW field metadata".to_owned(),
                    ));
                }
                let meta_slice = payload
                    .get(blocks_offset..blocks_offset.saturating_add(blocks_len))
                    .ok_or_else(|| {
                        VectorSectionError::InvalidFormat(
                            "HNSW field payload out of bounds".to_owned(),
                        )
                    })?;
                let index_len = read_u64_le(meta_slice, 0)? as usize;
                let index_end = HNSW_FIELD_META_LEN
                    .checked_add(index_len)
                    .ok_or_else(overflow)?;
                let index_slice =
                    meta_slice
                        .get(HNSW_FIELD_META_LEN..index_end)
                        .ok_or_else(|| {
                            VectorSectionError::InvalidFormat(
                                "HNSW index bytes out of bounds".to_owned(),
                            )
                        })?;
                HnswIndex::encoded_heap_bytes(index_slice)?
            }
            VectorLayoutKind::BinaryHamming => blocks_len,
            VectorLayoutKind::OnDiskQvec => 0,
        };
        total = total.checked_add(field_bytes).ok_or_else(overflow)?;
    }
    Ok(total)
}

impl VectorSectionReader {
    /// Decodes and validates checksums for a Section 6 byte slice.
    pub fn decode(bytes: &[u8]) -> Result<Self, VectorSectionError> {
        Self::decode_with_breakers(bytes, None)
    }

    /// Decodes Section 6, reserving its vector-scaled heap footprint against [`BreakerKind::Knn`]
    /// (and [`BreakerKind::Parent`]) before allocating any per-vector arrays.
    ///
    /// Verifies both the header CRC32C and the full trailing `XXH3-64` checksum.
    pub fn decode_with_breakers(
        bytes: &[u8],
        breakers: Option<&CircuitBreakerRegistry>,
    ) -> Result<Self, VectorSectionError> {
        Self::decode_with_breakers_mode(bytes, breakers, true)
    }

    /// Decodes Section 6 for segment open without paging in cold FP32 tails solely for the
    /// trailing `XXH3-64` checksum.
    ///
    /// Always verifies the header CRC32C, directory bounds, alignment, `doc_ids`, and in-memory
    /// graph/code payloads. When no field carries a cold FP32 tail, the trailing `XXH3-64`
    /// checksum is also verified immediately. Cold tails are verified when read completely
    /// (merge, recovery, or full-file scrub).
    pub fn decode_open_with_breakers(
        bytes: &[u8],
        breakers: Option<&CircuitBreakerRegistry>,
    ) -> Result<Self, VectorSectionError> {
        Self::decode_with_breakers_mode(bytes, breakers, false)
    }

    fn decode_with_breakers_mode(
        bytes: &[u8],
        breakers: Option<&CircuitBreakerRegistry>,
        always_verify_trailer: bool,
    ) -> Result<Self, VectorSectionError> {
        let min_len = VECTOR_SECTION_HEADER_LEN + VECTOR_SECTION_TRAILER_LEN;
        if bytes.len() < min_len {
            return Err(VectorSectionError::InvalidFormat(format!(
                "section length {} smaller than minimum {min_len}",
                bytes.len()
            )));
        }
        if bytes[0..4] != VECTOR_SECTION_MAGIC {
            return Err(VectorSectionError::InvalidFormat(
                "invalid Section 6 magic".to_owned(),
            ));
        }
        let version = read_u16_le(bytes, 4)?;
        if version != VECTOR_SECTION_FORMAT_VERSION {
            return Err(VectorSectionError::InvalidFormat(format!(
                "unsupported Section 6 format version {version}"
            )));
        }
        let expected_crc = read_u32_le(bytes, HEADER_CRC_PREFIX_LEN)?;
        let actual_crc = crc32c(&bytes[0..HEADER_CRC_PREFIX_LEN]);
        if expected_crc != actual_crc {
            return Err(VectorSectionError::ChecksumMismatch(format!(
                "header crc32c mismatch: expected {expected_crc:#x}, got {actual_crc:#x}"
            )));
        }

        let payload_end = bytes.len() - VECTOR_SECTION_TRAILER_LEN;
        let field_count = read_u32_le(bytes, 8)? as usize;
        let dir_end = VECTOR_SECTION_HEADER_LEN + field_count * VECTOR_FIELD_ENTRY_LEN;
        if dir_end > payload_end {
            return Err(VectorSectionError::InvalidFormat(
                "directory extends past section payload".to_owned(),
            ));
        }

        let payload = &bytes[..payload_end];
        let mut has_cold_fp32_tail = false;
        if !always_verify_trailer {
            for i in 0..field_count {
                let entry_off = VECTOR_SECTION_HEADER_LEN + i * VECTOR_FIELD_ENTRY_LEN;
                let layout = VectorLayoutKind::from_u32(read_u32_le(payload, entry_off)?)?;
                if layout == VectorLayoutKind::InMemoryHnsw {
                    let blocks_offset = read_u32_le(payload, entry_off + 44)? as usize;
                    let blocks_len = read_u32_le(payload, entry_off + 48)? as usize;
                    if blocks_len >= HNSW_FIELD_META_LEN
                        && let Some(meta_slice) =
                            payload.get(blocks_offset..blocks_offset.saturating_add(blocks_len))
                        && read_u64_le(meta_slice, 16)? > 0
                    {
                        has_cold_fp32_tail = true;
                        break;
                    }
                }
            }
        }
        if always_verify_trailer || !has_cold_fp32_tail {
            let expected_xxh = read_u64_le(bytes, payload_end)?;
            let actual_xxh = xxh3_64(&bytes[..payload_end]);
            if expected_xxh != actual_xxh {
                return Err(VectorSectionError::ChecksumMismatch(format!(
                    "trailer xxh3_64 mismatch: expected {expected_xxh:#x}, got {actual_xxh:#x}"
                )));
            }
        }
        let heap_bytes = estimate_section_heap_bytes(payload, field_count)?;
        let reservation = match breakers {
            Some(reg) if heap_bytes > 0 => Some(Arc::new(
                reg.reserve(BreakerKind::Knn, heap_bytes as u64)
                    .map_err(VectorSectionError::CircuitBreaking)?,
            )),
            _ => None,
        };
        let mut fields = Vec::new();
        let mut hnsw_fields = Vec::new();
        let mut binary_fields = Vec::new();
        let mut on_disk_qvec_fields = Vec::new();
        for i in 0..field_count {
            let entry_off = VECTOR_SECTION_HEADER_LEN + i * VECTOR_FIELD_ENTRY_LEN;
            let layout = VectorLayoutKind::from_u32(read_u32_le(payload, entry_off)?)?;
            let metric = decode_metric(payload[entry_off + 5])?;
            let dim = read_u32_le(payload, entry_off + 8)? as usize;
            let vector_count = read_u32_le(payload, entry_off + 12)? as usize;
            let name_offset = read_u32_le(payload, entry_off + 24)? as usize;
            let name_len = read_u32_le(payload, entry_off + 28)? as usize;
            let doc_ids_offset = read_u32_le(payload, entry_off + 36)? as usize;
            let blocks_offset = read_u32_le(payload, entry_off + 44)? as usize;
            let blocks_len = read_u32_le(payload, entry_off + 48)? as usize;
            let score_transform = decode_score_transform(
                payload[entry_off + 52],
                payload[entry_off + 53],
                payload[entry_off + 54],
            )?;

            if !doc_ids_offset.is_multiple_of(VECTOR_SECTION_ALIGN)
                || !blocks_offset.is_multiple_of(VECTOR_SECTION_ALIGN)
            {
                return Err(VectorSectionError::InvalidFormat(
                    "vector data offset is not 64B aligned".to_owned(),
                ));
            }

            let name_slice = payload
                .get(name_offset..name_offset.saturating_add(name_len))
                .ok_or_else(|| {
                    VectorSectionError::InvalidFormat("field name out of bounds".to_owned())
                })?;
            let field_name = std::str::from_utf8(name_slice)
                .map_err(|_| {
                    VectorSectionError::InvalidFormat("field name is not valid UTF-8".to_owned())
                })?
                .to_owned();

            let doc_ids = if layout == VectorLayoutKind::OnDiskQvec {
                Vec::new()
            } else {
                let doc_ids_bytes = payload
                    .get(doc_ids_offset..doc_ids_offset.saturating_add(vector_count * 4))
                    .ok_or_else(|| {
                        VectorSectionError::InvalidFormat("doc_ids out of bounds".to_owned())
                    })?;
                doc_ids_bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| u32::from_le_bytes(*c))
                    .collect()
            };

            match layout {
                VectorLayoutKind::FlatFastScan => {
                    let bits = RaBitQBits::from_bits(payload[entry_off + 4])?;
                    let block_size = read_u16_le(payload, entry_off + 6)? as usize;
                    let seed = read_u64_le(payload, entry_off + 16)?;
                    let centroid_offset = read_u32_le(payload, entry_off + 32)? as usize;
                    let factors_offset = read_u32_le(payload, entry_off + 40)? as usize;

                    if !centroid_offset.is_multiple_of(VECTOR_SECTION_ALIGN)
                        || !factors_offset.is_multiple_of(VECTOR_SECTION_ALIGN)
                    {
                        return Err(VectorSectionError::InvalidFormat(
                            "vector data offset is not 64B aligned".to_owned(),
                        ));
                    }

                    let centroid_bytes = payload
                        .get(centroid_offset..centroid_offset.saturating_add(dim * 4))
                        .ok_or_else(|| {
                            VectorSectionError::InvalidFormat("centroid out of bounds".to_owned())
                        })?;
                    let centroid: Vec<f32> = centroid_bytes
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|c| f32::from_le_bytes(*c))
                        .collect();

                    let factors_bytes = payload
                        .get(factors_offset..factors_offset.saturating_add(vector_count * 8))
                        .ok_or_else(|| {
                            VectorSectionError::InvalidFormat("factors out of bounds".to_owned())
                        })?;
                    let factors: Vec<RaBitQFactors> = factors_bytes
                        .as_chunks::<8>()
                        .0
                        .iter()
                        .map(|c| {
                            let f_add = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                            let f_rescale = f32::from_le_bytes([c[4], c[5], c[6], c[7]]);
                            RaBitQFactors::new(f_add, f_rescale)
                        })
                        .collect();

                    let blocks_bytes = payload
                        .get(blocks_offset..blocks_offset.saturating_add(blocks_len))
                        .ok_or_else(|| {
                            VectorSectionError::InvalidFormat(
                                "FastScan blocks out of bounds".to_owned(),
                            )
                        })?;

                    let rotator = CentroidRotator::from_centroid(centroid, block_size, seed)?;
                    let store = FastScanFlatStore::from_parts(
                        rotator,
                        bits,
                        vector_count,
                        blocks_bytes,
                        factors,
                    )?;

                    fields.push(FlatFastScanFieldReader {
                        field_name,
                        metric,
                        doc_ids,
                        store,
                        score_transform,
                    });
                }
                VectorLayoutKind::InMemoryHnsw => {
                    if blocks_len < HNSW_FIELD_META_LEN {
                        return Err(VectorSectionError::InvalidFormat(
                            "truncated HNSW field metadata".to_owned(),
                        ));
                    }
                    let meta_slice = payload
                        .get(blocks_offset..blocks_offset.saturating_add(blocks_len))
                        .ok_or_else(|| {
                            VectorSectionError::InvalidFormat(
                                "HNSW field payload out of bounds".to_owned(),
                            )
                        })?;
                    let index_len = read_u64_le(meta_slice, 0)? as usize;
                    let fp32_rel_offset = read_u64_le(meta_slice, 8)?;
                    let fp32_byte_len = read_u64_le(meta_slice, 16)?;
                    if HNSW_FIELD_META_LEN.saturating_add(index_len) > meta_slice.len() {
                        return Err(VectorSectionError::InvalidFormat(
                            "HNSW index bytes out of bounds".to_owned(),
                        ));
                    }
                    let index = HnswIndex::decode_bytes(
                        &meta_slice[HNSW_FIELD_META_LEN..HNSW_FIELD_META_LEN + index_len],
                    )?;
                    if index.len() != vector_count || index.dim() != dim {
                        return Err(VectorSectionError::InvalidFormat(
                            "HNSW index dimensions mismatch directory entry".to_owned(),
                        ));
                    }
                    let fp32_opt = if fp32_byte_len > 0 {
                        if !fp32_rel_offset.is_multiple_of(PAGE_SIZE as u64) {
                            return Err(VectorSectionError::InvalidFormat(
                                "cold FP32 offset is not 4KB page aligned".to_owned(),
                            ));
                        }
                        let end = fp32_rel_offset.checked_add(fp32_byte_len).ok_or_else(|| {
                            VectorSectionError::InvalidFormat(
                                "cold FP32 offset overflow".to_owned(),
                            )
                        })?;
                        if end > payload_end as u64 {
                            return Err(VectorSectionError::InvalidFormat(
                                "cold FP32 region extends past section payload".to_owned(),
                            ));
                        }
                        Some(fp32_rel_offset)
                    } else {
                        None
                    };

                    hnsw_fields.push(HnswFieldReader {
                        field_name,
                        metric,
                        doc_ids,
                        index,
                        fp32_section_rel_offset: fp32_opt,
                        fp32_byte_len,
                        score_transform,
                    });
                }
                VectorLayoutKind::BinaryHamming => {
                    let st = score_transform.ok_or_else(|| {
                        VectorSectionError::InvalidFormat(
                            "BinaryHamming field requires explicit ScoreTransform metadata"
                                .to_owned(),
                        )
                    })?;
                    if st.space_type != KnnSpaceType::Hamming || st.data_type != KnnDataType::Binary
                    {
                        return Err(VectorSectionError::InvalidFormat(
                            "BinaryHamming field must use hamming/binary ScoreTransform".to_owned(),
                        ));
                    }
                    let blocks_bytes = payload
                        .get(blocks_offset..blocks_offset.saturating_add(blocks_len))
                        .ok_or_else(|| {
                            VectorSectionError::InvalidFormat(
                                "binary vector payload out of bounds".to_owned(),
                            )
                        })?;
                    let store = BinaryHammingStore::new(dim, blocks_bytes.to_vec())?;
                    if store.len() != vector_count {
                        return Err(VectorSectionError::InvalidFormat(
                            "binary vector count mismatches directory entry".to_owned(),
                        ));
                    }
                    binary_fields.push(BinaryHammingFieldReader {
                        field_name,
                        doc_ids,
                        store,
                        score_transform: st,
                    });
                }
                VectorLayoutKind::OnDiskQvec => {
                    if blocks_len < ON_DISK_QVEC_META_HEADER_LEN {
                        return Err(VectorSectionError::InvalidFormat(
                            "truncated OnDiskQvec metadata".to_owned(),
                        ));
                    }
                    let meta_slice = payload
                        .get(blocks_offset..blocks_offset.saturating_add(blocks_len))
                        .ok_or_else(|| {
                            VectorSectionError::InvalidFormat(
                                "OnDiskQvec metadata out of bounds".to_owned(),
                            )
                        })?;
                    let raw_fp32_len = read_u64_le(meta_slice, 0)?;
                    if raw_fp32_len != 0 {
                        return Err(VectorSectionError::InvalidFormat(format!(
                            "OnDiskQvec field '{field_name}' must have raw_fp32_len == 0 (got {raw_fp32_len})"
                        )));
                    }
                    let max_degree = read_u32_le(meta_slice, 8)?;
                    let qvec_name_len = read_u32_le(meta_slice, 12)? as usize;
                    let qvec_name_bytes = meta_slice
                        .get(
                            ON_DISK_QVEC_META_HEADER_LEN
                                ..ON_DISK_QVEC_META_HEADER_LEN.saturating_add(qvec_name_len),
                        )
                        .ok_or_else(|| {
                            VectorSectionError::InvalidFormat(
                                "OnDiskQvec filename out of bounds".to_owned(),
                            )
                        })?;
                    let qvec_name = std::str::from_utf8(qvec_name_bytes)
                        .map_err(|_| {
                            VectorSectionError::InvalidFormat(
                                "OnDiskQvec filename is not valid UTF-8".to_owned(),
                            )
                        })?
                        .to_owned();
                    let encoding = QvecVectorEncoding::from_u8(payload[entry_off + 4])
                        .map_err(|err| VectorSectionError::InvalidFormat(err.to_string()))?;
                    let field_id_u64 = read_u64_le(payload, entry_off + 16)?;
                    let field_id = u32::try_from(field_id_u64).map_err(|_| {
                        VectorSectionError::InvalidFormat(
                            "OnDiskQvec field_id exceeds u32::MAX".to_owned(),
                        )
                    })?;

                    on_disk_qvec_fields.push(OnDiskQvecFieldRef {
                        field_name,
                        qvec_filename: qvec_name,
                        field_id,
                        encoding,
                        metric,
                        dim: dim as u32,
                        node_count: vector_count as u32,
                        max_degree,
                        score_transform,
                        raw_fp32_len,
                    });
                }
            }
        }

        Ok(Self {
            fields,
            hnsw_fields,
            binary_fields,
            on_disk_qvec_fields,
            heap_bytes,
            _reservation: reservation,
        })
    }

    /// Vector-scaled heap bytes held by decoded `doc_ids`, graphs, codes, and factors.
    #[must_use]
    pub const fn heap_bytes(&self) -> usize {
        self.heap_bytes
    }

    /// Reads Section 6 (`VECTORS`) from `reader`, returning `Ok(None)` if absent.
    pub fn from_qseg(reader: &QsegReader) -> Result<Option<Self>, VectorSectionError> {
        Self::from_qseg_with_breakers(reader, None)
    }

    /// Reads Section 6 (`VECTORS`) from `reader`, accounting its heap allocation in `breakers`
    /// and verifying the full trailing `XXH3-64` checksum.
    pub fn from_qseg_with_breakers(
        reader: &QsegReader,
        breakers: Option<&CircuitBreakerRegistry>,
    ) -> Result<Option<Self>, VectorSectionError> {
        let Some(bytes) = reader.section_bytes(SectionKind::Vectors) else {
            return Ok(None);
        };
        Self::decode_with_breakers(bytes, breakers).map(Some)
    }

    /// Reads Section 6 (`VECTORS`) for segment open, skipping full-section `XXH3-64` hashing
    /// when a cold FP32 tail is present (header CRC32C and all in-memory data are still checked).
    pub fn from_qseg_open_with_breakers(
        reader: &QsegReader,
        breakers: Option<&CircuitBreakerRegistry>,
    ) -> Result<Option<Self>, VectorSectionError> {
        let Some(bytes) = reader.section_bytes(SectionKind::Vectors) else {
            return Ok(None);
        };
        Self::decode_open_with_breakers(bytes, breakers).map(Some)
    }

    /// Looks up a decoded flat FastScan field reader by name.
    #[must_use]
    pub fn field(&self, name: &str) -> Option<&FlatFastScanFieldReader> {
        self.fields.iter().find(|f| f.field_name == name)
    }

    /// Looks up a decoded `in_memory` HNSW field reader by name.
    #[must_use]
    pub fn hnsw_field(&self, name: &str) -> Option<&HnswFieldReader> {
        self.hnsw_fields.iter().find(|f| f.field_name == name)
    }

    /// Looks up a decoded packed binary Hamming field reader by name.
    #[must_use]
    pub fn binary_field(&self, name: &str) -> Option<&BinaryHammingFieldReader> {
        self.binary_fields.iter().find(|f| f.field_name == name)
    }

    /// Looks up a metadata-only `mode: on_disk` `.qvec` field reference by name.
    #[must_use]
    pub fn on_disk_qvec_field(&self, name: &str) -> Option<&OnDiskQvecFieldRef> {
        self.on_disk_qvec_fields
            .iter()
            .find(|f| f.field_name == name)
    }

    /// Total number of vector fields (flat FastScan + `in_memory` HNSW + binary Hamming + on-disk `.qvec`).
    #[must_use]
    pub fn len(&self) -> usize {
        self.fields.len()
            + self.hnsw_fields.len()
            + self.binary_fields.len()
            + self.on_disk_qvec_fields.len()
    }

    /// Returns whether Section 6 contains no fields.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.fields.is_empty()
            && self.hnsw_fields.is_empty()
            && self.binary_fields.is_empty()
            && self.on_disk_qvec_fields.is_empty()
    }

    /// Returns resident memory breakdowns for every Section 6 vector field permitted by `ctx`.
    ///
    /// Used by `_plugins/_knn/warmup/{index}` to preload immutable segment vector graphs into
    /// the resident S3-FIFO k-NN cache while obeying fail-closed FLS filtering.
    #[must_use]
    pub fn field_memory_breakdowns(
        &self,
        ctx: &SecurityContext,
    ) -> Vec<(String, quorix_vector::KnnEntryBreakdown)> {
        let mut out = Vec::with_capacity(self.len());
        for hnsw in &self.hnsw_fields {
            if !ctx.is_field_allowed(&hnsw.field_name) {
                continue;
            }
            let total = hnsw.index.memory_footprint_bytes() as u64;
            let code_bytes = hnsw.index.store().memory_footprint_bytes() as u64;
            let graph_bytes = total.saturating_sub(code_bytes);
            let soa_factor_bytes = (hnsw.doc_ids.len() * std::mem::size_of::<u32>()) as u64;
            out.push((
                hnsw.field_name.clone(),
                quorix_vector::KnnEntryBreakdown {
                    graph_bytes,
                    rabitq_code_bytes: code_bytes,
                    soa_factor_bytes,
                },
            ));
        }
        for flat in &self.fields {
            if !ctx.is_field_allowed(&flat.field_name) {
                continue;
            }
            let code_bytes = (flat.store.len().saturating_mul(flat.store.dim()) / 2) as u64;
            let soa_factor_bytes = (flat.doc_ids.len() * std::mem::size_of::<u32>()) as u64;
            out.push((
                flat.field_name.clone(),
                quorix_vector::KnnEntryBreakdown {
                    graph_bytes: 0,
                    rabitq_code_bytes: code_bytes.max(1),
                    soa_factor_bytes,
                },
            ));
        }
        for bin in &self.binary_fields {
            if !ctx.is_field_allowed(&bin.field_name) {
                continue;
            }
            let code_bytes = bin.store.as_bytes().len() as u64;
            let soa_factor_bytes = (bin.doc_ids.len() * std::mem::size_of::<u32>()) as u64;
            out.push((
                bin.field_name.clone(),
                quorix_vector::KnnEntryBreakdown {
                    graph_bytes: 0,
                    rabitq_code_bytes: code_bytes,
                    soa_factor_bytes,
                },
            ));
        }
        out
    }

    /// Constructs a fail-closed [`ScopedVectorReader`] enforcing `ctx.is_field_allowed(field_name)`
    /// and binding `live_docs = live_docs & dls_bitset`.
    #[must_use]
    pub fn scoped_vector_reader<'a>(
        &'a self,
        ctx: &SecurityContext,
        live_docs: EffectiveLiveDocs<'a>,
        field_id: FieldId,
        field_name: &str,
        section_file_offset: Option<u64>,
    ) -> Option<ScopedVectorReader<'a>> {
        if !ctx.is_field_allowed(field_name) {
            return None;
        }
        if let Some(hnsw) = self.hnsw_field(field_name) {
            return Some(ScopedVectorReader::from_hnsw(
                field_id,
                live_docs,
                hnsw,
                section_file_offset,
            ));
        }
        if let Some(flat) = self.field(field_name) {
            return Some(ScopedVectorReader::from_flat(
                field_id,
                live_docs,
                flat,
                section_file_offset,
            ));
        }
        if let Some(bin) = self.binary_field(field_name) {
            return Some(ScopedVectorReader::from_binary(
                field_id,
                live_docs,
                bin,
                section_file_offset,
            ));
        }
        if let Some(qvec) = self.on_disk_qvec_field(field_name) {
            return Some(ScopedVectorReader::from_on_disk(
                field_id,
                live_docs,
                qvec,
                section_file_offset,
            ));
        }
        None
    }

    /// Performs a fail-closed FLS + DLS/tombstone-scoped FastScan search returning `(doc_id, score)`.
    ///
    /// If `ctx.is_field_allowed(field_name)` is false, returns an empty result set without
    /// scoring or exposing any vector metadata.
    pub fn search_scoped(
        &self,
        ctx: &SecurityContext,
        live_docs: &EffectiveLiveDocs<'_>,
        field_name: &str,
        query: &[f32],
        k: usize,
        metric_override: Option<DistanceMetric>,
    ) -> Result<Vec<(u32, f32)>, VectorSectionError> {
        if !ctx.is_field_allowed(field_name) {
            return Ok(Vec::new());
        }
        let Some(field) = self.field(field_name) else {
            return Ok(Vec::new());
        };
        let metric = metric_override.unwrap_or(field.metric);
        let hits = field.store.search_top_k_filtered(
            query,
            k,
            metric,
            FastScanBackend::detect(),
            |vec_idx| live_docs.is_live(field.doc_ids[vec_idx]),
        )?;
        Ok(hits
            .into_iter()
            .map(|(vec_idx, score)| (field.doc_ids[vec_idx], score))
            .collect())
    }

    /// Performs fail-closed FLS + DLS/tombstone-scoped Stage-1 HNSW search on hot quantized codes.
    pub fn search_hnsw_scoped(
        &self,
        ctx: &SecurityContext,
        live_docs: &EffectiveLiveDocs<'_>,
        field_name: &str,
        query: &[f32],
        params: &HnswSearchParams,
    ) -> QuorixResult<Vec<(u32, f32)>> {
        if !ctx.is_field_allowed(field_name) {
            return Ok(Vec::new());
        }
        let Some(field) = self.hnsw_field(field_name) else {
            return Ok(Vec::new());
        };
        let hits = field.index.search_with_filter(query, params, |vec_idx| {
            live_docs.is_live(field.doc_ids[vec_idx as usize])
        })?;
        Ok(hits
            .into_iter()
            .map(|(vec_idx, score)| (field.doc_ids[vec_idx as usize], score))
            .collect())
    }

    /// Performs fail-closed FLS + DLS-scoped 2-phase HNSW search: hot quantized traversal
    /// followed by exact FP32 rescoring fetched exclusively via `file.read_batch`.
    #[allow(clippy::too_many_arguments)]
    pub async fn search_hnsw_rescored_scoped<F: RandomReadWrite>(
        &self,
        ctx: &SecurityContext,
        live_docs: &EffectiveLiveDocs<'_>,
        field_name: &str,
        query: &[f32],
        params: &HnswSearchParams,
        section_file_offset: u64,
        file: &F,
        pool: &Arc<AlignedBufPool>,
    ) -> QuorixResult<(Vec<(u32, f32)>, RescoreStats)> {
        if !ctx.is_field_allowed(field_name) {
            return Ok((Vec::new(), RescoreStats::default()));
        }
        let Some(field) = self.hnsw_field(field_name) else {
            return Ok((Vec::new(), RescoreStats::default()));
        };
        let stage1 = field.index.search_with_filter(query, params, |vec_idx| {
            live_docs.is_live(field.doc_ids[vec_idx as usize])
        })?;
        let Some(fp32_rel) = field.fp32_section_rel_offset else {
            let mut truncated = stage1;
            truncated.truncate(params.k);
            return Ok((
                truncated
                    .into_iter()
                    .map(|(vec_idx, score)| (field.doc_ids[vec_idx as usize], score))
                    .collect(),
                RescoreStats::default(),
            ));
        };

        let fp32_base_offset = section_file_offset.checked_add(fp32_rel).ok_or_else(|| {
            QuorixError::IllegalArgument {
                reason: "Section 6 FP32 base offset overflow".to_owned(),
            }
        })?;
        let rescorer = AsyncFp32Rescorer::new(file, pool, fp32_base_offset, field.index.dim());
        let (rescored, stats) = rescorer
            .rescore_candidates(
                query,
                &stage1,
                params.k,
                field.metric,
                params.cancel.as_ref(),
            )
            .await?;
        let mapped = rescored
            .into_iter()
            .map(|(vec_idx, score)| (field.doc_ids[vec_idx as usize], score))
            .collect();
        Ok((mapped, stats))
    }
}
