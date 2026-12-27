//! Crash-safe Protobuf `commit_<gen:016x>.qmeta` atomic commit protocol and shard recovery.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`).

#![deny(unsafe_code)]

use std::sync::Arc;

use quorix_common::{QuorixError, QuorixResult};

use crate::aligned_buf::{AlignedBufPool, PAGE_SIZE};
use crate::traits::{RandomReadWrite, SyncMode};

pub mod manager;
pub mod recovery;
pub mod schema;

pub use manager::{
    CommitError, CommitReport, DEFAULT_RETAIN_PREVIOUS_COMMITS, NoPinnedSegments, SegmentPinSet,
    ShardCommitManager,
};
pub use recovery::{
    MAX_QSEG_FOOTER_LEN, QSEG_FORMAT_VERSION, QSEG_HEADER_LEN, QSEG_MAGIC, QSEG_MIN_FILE_LEN,
    QSEG_TRAILER_LEN, QSEG_TRAILER_MAGIC, QsegHeaderTrailerVerifier, RecoveredShardState,
    SegmentCorruption, SegmentIntegrityVerifier, ShardRecoveryError, recover_shard,
};
pub use schema::{
    COMMIT_META_FORMAT_VERSION, COMMIT_META_HEADER_LEN, COMMIT_META_MAGIC, COMMIT_META_MIN_LEN,
    COMMIT_META_PREFIX, COMMIT_META_SUFFIX, COMMIT_META_TEMP_SUFFIX, COMMIT_META_TRAILER_LEN,
    CommitDecodeError, CommitMeta, CommitMetaProto, MAX_COMMIT_META_FILE_BYTES,
    MAX_COMMIT_META_PAYLOAD_BYTES, ORPHAN_TEMP_SUFFIX, SEGMENT_SIDECAR_SUFFIXES, SegmentFileRef,
    commit_meta_filename, commit_meta_temp_filename, decode_commit_meta, encode_commit_meta,
    is_orphan_temp_filename, is_segment_artifact_filename, parse_commit_meta_filename,
    segment_sidecar_owner,
};

const BUFFERED_CHUNK_MAX_BYTES: usize = 64 * 1024;

/// Writes all bytes of `data` sequentially from offset `0` using pooled `AlignedBuf` chunks.
pub(super) async fn write_all_buffered<F: RandomReadWrite>(
    file: &F,
    buf_pool: &Arc<AlignedBufPool>,
    data: &[u8],
) -> QuorixResult<()> {
    if data.is_empty() {
        return Ok(());
    }
    let chunk_cap = data.len().clamp(PAGE_SIZE, BUFFERED_CHUNK_MAX_BYTES);
    let mut buf = buf_pool.acquire(chunk_cap);
    let mut offset = 0usize;

    while offset < data.len() {
        let take = (data.len() - offset).min(buf.cap());
        buf.copy_from_slice(&data[offset..offset + take]);
        let (res, returned) = file.write_at(offset as u64, buf, SyncMode::None).await;
        buf = returned;
        let written = res?;
        if written == 0 {
            return Err(QuorixError::Io {
                reason: format!(
                    "zero-byte buffered write at offset {offset} (remaining {} bytes)",
                    data.len() - offset
                ),
                caused_by: None,
            });
        }
        offset += written;
    }

    Ok(())
}

/// Reads up to `dst.len()` bytes starting at `offset` using pooled `AlignedBuf` chunks.
pub(super) async fn read_exact_at_buffered<F: RandomReadWrite>(
    file: &F,
    buf_pool: &Arc<AlignedBufPool>,
    offset: u64,
    dst: &mut [u8],
) -> QuorixResult<usize> {
    if dst.is_empty() {
        return Ok(0);
    }
    let chunk_cap = dst.len().clamp(PAGE_SIZE, BUFFERED_CHUNK_MAX_BYTES);
    let mut buf = buf_pool.acquire(chunk_cap);
    let mut read_total = 0usize;

    while read_total < dst.len() {
        let remaining = dst.len() - read_total;
        let want = remaining.min(buf.cap());
        buf.clear();
        let (res, returned) = file.read_at(offset + read_total as u64, want, buf).await;
        buf = returned;
        let got = res?;
        if got == 0 {
            break;
        }
        if got > want || got > buf.len() {
            return Err(QuorixError::Io {
                reason: format!(
                    "invalid buffered read length {got} (requested {want}, buf.len() {})",
                    buf.len()
                ),
                caused_by: None,
            });
        }
        dst[read_total..read_total + got].copy_from_slice(&buf.as_slice()[..got]);
        read_total += got;
    }

    Ok(read_total)
}

/// Reads an entire buffered file into memory if its length does not exceed `max_bytes`.
///
/// Returns `Ok(Err(actual_len))` when the file is larger than `max_bytes` so callers can
/// classify oversized metadata files as corrupt instead of failing with a generic I/O error.
pub(super) async fn read_all_bounded_buffered<F: RandomReadWrite>(
    file: &F,
    buf_pool: &Arc<AlignedBufPool>,
    max_bytes: usize,
) -> QuorixResult<Result<Vec<u8>, usize>> {
    let file_len = file.len().await?;
    if file_len > max_bytes as u64 {
        let reported = usize::try_from(file_len).unwrap_or(usize::MAX);
        return Ok(Err(reported));
    }
    let target_len = file_len as usize;
    let mut out = vec![0u8; target_len];
    let got = read_exact_at_buffered(file, buf_pool, 0, &mut out).await?;
    out.truncate(got);
    Ok(Ok(out))
}
