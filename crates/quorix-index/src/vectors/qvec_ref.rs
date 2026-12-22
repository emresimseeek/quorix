//! `.qseg` Section 6 non-duplicating references to `O_DIRECT`-only `.qvec` files and
//! [`QsegAndQvecIntegrityVerifier`] for crash-safe shard recovery.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`, zero `unsafe` blocks).

use std::fmt::Write as _;
use std::path::Path;
use std::sync::Arc;

use quorix_common::{BoxFuture, SegmentUlid};
use quorix_storage::{
    AlignedBufPool, QsegHeaderTrailerVerifier, SegmentCorruption, SegmentFileRef,
    SegmentIntegrityVerifier, StorageIo,
};
use quorix_vector::{DistanceMetric, QvecReader, QvecVectorEncoding, ScoreTransform};

/// Formats the canonical `.qvec` filename `seg_<ulid_hex>.qvec` using lowercase hex encoding.
#[must_use]
pub fn qvec_filename(ulid: SegmentUlid) -> String {
    let mut hex = String::with_capacity(32);
    for byte in ulid.to_bytes() {
        let _ = write!(&mut hex, "{byte:02x}");
    }
    format!("seg_{hex}.qvec")
}

/// Metadata-only reference persisted in `.qseg` Section 6 for `mode: on_disk` vector fields.
///
/// Raw FP32/FP16 vector bytes MUST live exclusively in the referenced `.qvec` file;
/// [`Self::raw_fp32_len`] is strictly asserted to be `0` on both encode and decode.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OnDiskQvecFieldRef {
    /// Vector field name.
    pub field_name: String,
    /// Relative `.qvec` filename inside the shard directory.
    pub qvec_filename: String,
    /// Stable field ID matching [`quorix_vector::QvecFieldMeta::field_id`].
    pub field_id: u32,
    /// Element encoding stored inside the `.qvec` sectors (`Fp16` or `Fp32`).
    pub encoding: QvecVectorEncoding,
    /// Internal distance metric.
    pub metric: DistanceMetric,
    /// Vector dimension.
    pub dim: u32,
    /// Number of vectors/nodes stored in the `.qvec` file.
    pub node_count: u32,
    /// Fixed neighbor degree stored in each `.qvec` node record.
    pub max_degree: u32,
    /// Optional OpenSearch 3.10.1 engine-specific score transform.
    pub score_transform: Option<ScoreTransform>,
    /// Embedded raw FP32 byte count inside `.qseg` Section 6 (MUST always be `0`).
    pub raw_fp32_len: u64,
}

impl OnDiskQvecFieldRef {
    /// Constructs a validated `on_disk` `.qvec` reference with `raw_fp32_len == 0`.
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn new(
        field_name: impl Into<String>,
        qvec_filename: impl Into<String>,
        field_id: u32,
        encoding: QvecVectorEncoding,
        metric: DistanceMetric,
        dim: u32,
        node_count: u32,
        max_degree: u32,
        score_transform: Option<ScoreTransform>,
    ) -> Self {
        Self {
            field_name: field_name.into(),
            qvec_filename: qvec_filename.into(),
            field_id,
            encoding,
            metric,
            dim,
            node_count,
            max_degree,
            score_transform,
            raw_fp32_len: 0,
        }
    }
}

/// Recovery integrity verifier validating both `.qseg` (via [`QsegHeaderTrailerVerifier`]) and
/// any referenced `.qvec` file strictly via [`StorageIo::open_direct`].
#[derive(Debug, Clone)]
pub struct QsegAndQvecIntegrityVerifier {
    buf_pool: Arc<AlignedBufPool>,
    inner: QsegHeaderTrailerVerifier,
}

impl Default for QsegAndQvecIntegrityVerifier {
    fn default() -> Self {
        Self::new(AlignedBufPool::with_capacity(4))
    }
}

impl QsegAndQvecIntegrityVerifier {
    /// Creates a verifier reusing pooled 4KB-aligned buffers from `buf_pool`.
    #[must_use]
    pub fn new(buf_pool: Arc<AlignedBufPool>) -> Self {
        let inner = QsegHeaderTrailerVerifier::new(Arc::clone(&buf_pool));
        Self { buf_pool, inner }
    }

    async fn verify_inner<S: StorageIo>(
        &self,
        io: &S,
        shard_dir: &Path,
        seg: &SegmentFileRef,
    ) -> Result<(), SegmentCorruption> {
        self.inner.verify_segment(io, shard_dir, seg).await?;

        let Some(qvec_name) = &seg.qvec_filename else {
            return Ok(());
        };
        let expected_ulid =
            seg.ulid()
                .map_err(|err| SegmentCorruption::MissingOrUnreadableFile {
                    filename: seg.qseg_filename.clone(),
                    reason: err.to_string(),
                })?;

        let qvec_path = shard_dir.join(qvec_name);
        let reader = QvecReader::open(io, Arc::clone(&self.buf_pool), &qvec_path)
            .await
            .map_err(|err| SegmentCorruption::MissingAuxiliaryFile {
                filename: qvec_name.clone(),
                reason: err.to_string(),
            })?;

        if reader.header().segment_ulid != expected_ulid.to_bytes() {
            return Err(SegmentCorruption::UlidMismatch {
                filename: qvec_name.clone(),
                expected: expected_ulid.to_bytes(),
                found: reader.header().segment_ulid,
            });
        }

        Ok(())
    }
}

impl<S: StorageIo> SegmentIntegrityVerifier<S> for QsegAndQvecIntegrityVerifier {
    fn verify_segment<'a>(
        &'a self,
        io: &'a S,
        shard_dir: &'a Path,
        seg: &'a SegmentFileRef,
    ) -> BoxFuture<'a, Result<(), SegmentCorruption>> {
        Box::pin(self.verify_inner(io, shard_dir, seg))
    }
}
