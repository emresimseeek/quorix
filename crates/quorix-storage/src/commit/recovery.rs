//! Crash recovery state machine.
//!
//! Cleans orphan `*.tmp` and `wal_alloc_*.tmp` files, picks the highest valid
//! `commit_<gen:016x>.qmeta` matching `shard_uuid` (falling back past corrupt newer generations,
//! quarantining only if none validate), verifies every referenced `.qseg` header CRC32C / trailer
//! `footer_xxh3_64` and non-empty `.qvec`/`.del` files, and replays WAL from `min_wal_gen`.

use std::error::Error;
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use quorix_common::{BoxFuture, QuorixError};
use xxhash_rust::xxh3::Xxh3;

use crate::aligned_buf::{AlignedBufPool, PAGE_SIZE};
use crate::commit::schema::{
    CommitMeta, MAX_COMMIT_META_FILE_BYTES, SegmentFileRef, decode_commit_meta,
    is_orphan_temp_filename, parse_commit_meta_filename,
};
use crate::commit::{read_all_bounded_buffered, read_exact_at_buffered};
use crate::traits::{OpenFlags, RandomReadWrite, StorageIo};
use crate::wal::crc32c::crc32c;
use crate::wal::reader::{WalReplayOptions, WalReplayReader, WalReplayResult};
use crate::wal::segment_pool::{is_wal_alloc_temp_filename, replay_wal_dir};

/// Magic bytes starting every immutable `.qseg` `SegmentHeader`.
pub const QSEG_MAGIC: [u8; 12] = *b"QUORIX_SEG\x00\x01";

/// Active `.qseg` `SegmentHeader` format version.
pub const QSEG_FORMAT_VERSION: u16 = 1;

/// Byte length of the `.qseg` `SegmentHeader` at offset `0`.
pub const QSEG_HEADER_LEN: usize = 64;

/// Magic bytes inside the `.qseg` `Trailer` at offset `EOF - 64` (`[12..16]`).
pub const QSEG_TRAILER_MAGIC: [u8; 4] = *b"QEND";

/// Byte length of the `.qseg` `Trailer` at offset `EOF - 64`.
pub const QSEG_TRAILER_LEN: usize = 64;

/// Minimum valid `.qseg` file length (`4096B` aligned header page + `64B` trailer).
pub const QSEG_MIN_FILE_LEN: u64 = (PAGE_SIZE as u64) + (QSEG_TRAILER_LEN as u64);

/// Maximum allowed `.qseg` footer length in bytes to bound corruption checks.
pub const MAX_QSEG_FOOTER_LEN: u32 = 64 * 1024 * 1024;

const FOOTER_HASH_CHUNK_BYTES: usize = 64 * 1024;

/// Specific segment integrity failure detected during shard recovery.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SegmentCorruption {
    /// Referenced `.qseg` file was missing or could not be opened/read.
    MissingOrUnreadableFile {
        /// Relative `.qseg` filename.
        filename: String,
        /// Underlying failure detail.
        reason: String,
    },
    /// `.qseg` file size violated minimum, 4KB alignment, or recorded `qseg_size_bytes`.
    InvalidSize {
        /// Relative `.qseg` filename.
        filename: String,
        /// Actual byte length observed on disk.
        actual_len: u64,
        /// Recorded `qseg_size_bytes` when non-zero.
        expected_len: Option<u64>,
    },
    /// `.qseg` header magic did not match [`QSEG_MAGIC`].
    BadHeaderMagic {
        /// Relative `.qseg` filename.
        filename: String,
        /// Invalid 12-byte magic prefix observed.
        found: [u8; 12],
    },
    /// `.qseg` header `format_version` was unsupported.
    UnsupportedHeaderVersion {
        /// Relative `.qseg` filename.
        filename: String,
        /// Unsupported version field observed.
        version: u16,
    },
    /// `.qseg` header `segment_ulid` did not match the commit metadata reference.
    UlidMismatch {
        /// Relative `.qseg` filename.
        filename: String,
        /// Expected 16-byte ULID from `commit_<gen>.qmeta`.
        expected: [u8; 16],
        /// Actual 16-byte ULID found in `.qseg` header.
        found: [u8; 16],
    },
    /// `.qseg` header CRC32C over bytes `0..60` did not match bytes `60..64`.
    HeaderCrcMismatch {
        /// Relative `.qseg` filename.
        filename: String,
        /// Stored CRC32C value.
        expected: u32,
        /// Recomputed CRC32C value.
        actual: u32,
    },
    /// `.qseg` trailer `magic_end` did not match [`QSEG_TRAILER_MAGIC`].
    BadTrailerMagic {
        /// Relative `.qseg` filename.
        filename: String,
        /// Invalid 4-byte trailer magic observed.
        found: [u8; 4],
    },
    /// `.qseg` trailer `(footer_offset, footer_len)` exceeded valid file bounds.
    InvalidFooterBounds {
        /// Relative `.qseg` filename.
        filename: String,
        /// Footer start offset recorded in trailer.
        footer_offset: u64,
        /// Footer byte length recorded in trailer.
        footer_len: u32,
        /// Total `.qseg` file length.
        file_len: u64,
    },
    /// `.qseg` `footer_xxh3_64` did not match bytes `footer_offset..+footer_len`.
    FooterChecksumMismatch {
        /// Relative `.qseg` filename.
        filename: String,
        /// Stored `XXH3-64` digest in trailer.
        expected: u64,
        /// Recomputed `XXH3-64` digest over the footer bytes.
        actual: u64,
    },
    /// Referenced optional `.qvec` or `.del` file was missing or unreadable.
    MissingAuxiliaryFile {
        /// Relative `.qvec` or `.del` filename.
        filename: String,
        /// Underlying failure detail.
        reason: String,
    },
    /// Referenced optional `.qvec` or `.del` file existed with zero bytes.
    EmptyAuxiliaryFile {
        /// Relative `.qvec` or `.del` filename.
        filename: String,
    },
}

impl fmt::Display for SegmentCorruption {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingOrUnreadableFile { filename, reason } => {
                write!(f, "segment '{filename}' missing or unreadable: {reason}")
            }
            Self::InvalidSize {
                filename,
                actual_len,
                expected_len,
            } => write!(
                f,
                "segment '{filename}' has invalid size {actual_len} (expected {expected_len:?})"
            ),
            Self::BadHeaderMagic { filename, found } => {
                write!(f, "segment '{filename}' bad header magic {found:02x?}")
            }
            Self::UnsupportedHeaderVersion { filename, version } => {
                write!(
                    f,
                    "segment '{filename}' unsupported header format_version {version}"
                )
            }
            Self::UlidMismatch {
                filename,
                expected,
                found,
            } => write!(
                f,
                "segment '{filename}' ULID mismatch: expected {expected:02x?}, found {found:02x?}"
            ),
            Self::HeaderCrcMismatch {
                filename,
                expected,
                actual,
            } => write!(
                f,
                "segment '{filename}' header CRC32C mismatch: stored {expected:#010x}, computed {actual:#010x}"
            ),
            Self::BadTrailerMagic { filename, found } => {
                write!(f, "segment '{filename}' bad trailer magic {found:02x?}")
            }
            Self::InvalidFooterBounds {
                filename,
                footer_offset,
                footer_len,
                file_len,
            } => write!(
                f,
                "segment '{filename}' invalid footer bounds (offset={footer_offset}, len={footer_len}, file_len={file_len})"
            ),
            Self::FooterChecksumMismatch {
                filename,
                expected,
                actual,
            } => write!(
                f,
                "segment '{filename}' footer XXH3-64 mismatch: stored {expected:#018x}, computed {actual:#018x}"
            ),
            Self::MissingAuxiliaryFile { filename, reason } => {
                write!(
                    f,
                    "auxiliary segment file '{filename}' missing or unreadable: {reason}"
                )
            }
            Self::EmptyAuxiliaryFile { filename } => {
                write!(f, "auxiliary segment file '{filename}' is empty")
            }
        }
    }
}

impl Error for SegmentCorruption {}

impl From<SegmentCorruption> for QuorixError {
    fn from(err: SegmentCorruption) -> Self {
        Self::StorageCorruption {
            reason: err.to_string(),
            caused_by: None,
        }
    }
}

/// `dyn`-compatible integrity verifier invoked for every active segment during [`recover_shard`].
pub trait SegmentIntegrityVerifier<S: StorageIo>: Send + Sync {
    /// Verifies that `seg` and its referenced auxiliary files inside `shard_dir` are intact.
    fn verify_segment<'a>(
        &'a self,
        io: &'a S,
        shard_dir: &'a Path,
        seg: &'a SegmentFileRef,
    ) -> BoxFuture<'a, Result<(), SegmentCorruption>>;
}

/// Default `.qseg` verifier checking `SegmentHeader` CRC32C, `Trailer` `footer_xxh3_64`,
/// file alignment/bounds, ULID equality, and non-empty `.qvec`/`.del` existence.
#[derive(Debug, Clone)]
pub struct QsegHeaderTrailerVerifier {
    buf_pool: Arc<AlignedBufPool>,
}

impl Default for QsegHeaderTrailerVerifier {
    fn default() -> Self {
        Self::new(AlignedBufPool::with_capacity(4))
    }
}

impl QsegHeaderTrailerVerifier {
    /// Creates a verifier reusing pooled 4KB-aligned buffers from `buf_pool`.
    #[must_use]
    pub fn new(buf_pool: Arc<AlignedBufPool>) -> Self {
        Self { buf_pool }
    }

    async fn verify_inner<S: StorageIo>(
        &self,
        io: &S,
        shard_dir: &Path,
        seg: &SegmentFileRef,
    ) -> Result<(), SegmentCorruption> {
        let qseg_path = shard_dir.join(&seg.qseg_filename);
        let file = io
            .open_buffered(&qseg_path, OpenFlags::read_only())
            .await
            .map_err(|err| SegmentCorruption::MissingOrUnreadableFile {
                filename: seg.qseg_filename.clone(),
                reason: err.to_string(),
            })?;
        let _ = file.advise_read(crate::mmap_slice::FileAdvice::Sequential, 0, 0);

        let file_len =
            file.len()
                .await
                .map_err(|err| SegmentCorruption::MissingOrUnreadableFile {
                    filename: seg.qseg_filename.clone(),
                    reason: err.to_string(),
                })?;

        let expected_len = (seg.qseg_size_bytes != 0).then_some(seg.qseg_size_bytes);
        if file_len < QSEG_MIN_FILE_LEN
            || !file_len.is_multiple_of(PAGE_SIZE as u64)
            || expected_len.is_some_and(|exp| file_len != exp)
        {
            return Err(SegmentCorruption::InvalidSize {
                filename: seg.qseg_filename.clone(),
                actual_len: file_len,
                expected_len,
            });
        }

        let mut header = [0u8; QSEG_HEADER_LEN];
        let hdr_read = read_exact_at_buffered(&file, &self.buf_pool, 0, &mut header)
            .await
            .map_err(|err| SegmentCorruption::MissingOrUnreadableFile {
                filename: seg.qseg_filename.clone(),
                reason: err.to_string(),
            })?;
        if hdr_read != QSEG_HEADER_LEN {
            return Err(SegmentCorruption::InvalidSize {
                filename: seg.qseg_filename.clone(),
                actual_len: hdr_read as u64,
                expected_len: Some(file_len),
            });
        }

        let magic: [u8; 12] = header[0..12].try_into().expect("exact header slice");
        if magic != QSEG_MAGIC {
            return Err(SegmentCorruption::BadHeaderMagic {
                filename: seg.qseg_filename.clone(),
                found: magic,
            });
        }

        let version = u16::from_le_bytes(header[12..14].try_into().expect("exact version slice"));
        if version != QSEG_FORMAT_VERSION {
            return Err(SegmentCorruption::UnsupportedHeaderVersion {
                filename: seg.qseg_filename.clone(),
                version,
            });
        }

        let header_ulid: [u8; 16] = header[16..32].try_into().expect("exact ulid slice");
        let expected_ulid: [u8; 16] = seg.segment_ulid.as_slice().try_into().map_err(|_| {
            SegmentCorruption::MissingOrUnreadableFile {
                filename: seg.qseg_filename.clone(),
                reason: format!(
                    "commit metadata segment_ulid must be 16 bytes, got {}",
                    seg.segment_ulid.len()
                ),
            }
        })?;
        if header_ulid != expected_ulid {
            return Err(SegmentCorruption::UlidMismatch {
                filename: seg.qseg_filename.clone(),
                expected: expected_ulid,
                found: header_ulid,
            });
        }

        let stored_hdr_crc =
            u32::from_le_bytes(header[60..64].try_into().expect("exact crc slice"));
        let actual_hdr_crc = crc32c(&header[0..60]);
        if stored_hdr_crc != actual_hdr_crc {
            return Err(SegmentCorruption::HeaderCrcMismatch {
                filename: seg.qseg_filename.clone(),
                expected: stored_hdr_crc,
                actual: actual_hdr_crc,
            });
        }

        let trailer_offset = file_len - (QSEG_TRAILER_LEN as u64);
        let mut trailer = [0u8; QSEG_TRAILER_LEN];
        let trl_read = read_exact_at_buffered(&file, &self.buf_pool, trailer_offset, &mut trailer)
            .await
            .map_err(|err| SegmentCorruption::MissingOrUnreadableFile {
                filename: seg.qseg_filename.clone(),
                reason: err.to_string(),
            })?;
        if trl_read != QSEG_TRAILER_LEN {
            return Err(SegmentCorruption::InvalidSize {
                filename: seg.qseg_filename.clone(),
                actual_len: trailer_offset + (trl_read as u64),
                expected_len: Some(file_len),
            });
        }

        let footer_offset = u64::from_le_bytes(trailer[0..8].try_into().expect("footer_offset"));
        let footer_len = u32::from_le_bytes(trailer[8..12].try_into().expect("footer_len"));
        let magic_end: [u8; 4] = trailer[12..16].try_into().expect("magic_end");
        if magic_end != QSEG_TRAILER_MAGIC {
            return Err(SegmentCorruption::BadTrailerMagic {
                filename: seg.qseg_filename.clone(),
                found: magic_end,
            });
        }
        let stored_footer_hash =
            u64::from_le_bytes(trailer[16..24].try_into().expect("footer_xxh3_64"));

        let footer_end = footer_offset.checked_add(u64::from(footer_len));
        if footer_offset < (PAGE_SIZE as u64)
            || footer_len > MAX_QSEG_FOOTER_LEN
            || footer_end.is_none_or(|end| end > trailer_offset)
        {
            return Err(SegmentCorruption::InvalidFooterBounds {
                filename: seg.qseg_filename.clone(),
                footer_offset,
                footer_len,
                file_len,
            });
        }

        let actual_footer_hash =
            hash_file_range_xxh3_64(&file, &self.buf_pool, footer_offset, footer_len as usize)
                .await
                .map_err(|err| SegmentCorruption::MissingOrUnreadableFile {
                    filename: seg.qseg_filename.clone(),
                    reason: err.to_string(),
                })?;
        if stored_footer_hash != actual_footer_hash {
            return Err(SegmentCorruption::FooterChecksumMismatch {
                filename: seg.qseg_filename.clone(),
                expected: stored_footer_hash,
                actual: actual_footer_hash,
            });
        }

        for aux in [seg.qvec_filename.as_deref(), seg.del_filename.as_deref()]
            .into_iter()
            .flatten()
        {
            verify_auxiliary_non_empty(io, shard_dir, aux).await?;
        }

        Ok(())
    }
}

impl<S: StorageIo> SegmentIntegrityVerifier<S> for QsegHeaderTrailerVerifier {
    fn verify_segment<'a>(
        &'a self,
        io: &'a S,
        shard_dir: &'a Path,
        seg: &'a SegmentFileRef,
    ) -> BoxFuture<'a, Result<(), SegmentCorruption>> {
        Box::pin(self.verify_inner(io, shard_dir, seg))
    }
}

async fn hash_file_range_xxh3_64<F: RandomReadWrite>(
    file: &F,
    buf_pool: &Arc<AlignedBufPool>,
    start_offset: u64,
    len: usize,
) -> Result<u64, QuorixError> {
    if len == 0 {
        return Ok(Xxh3::new().digest());
    }
    let chunk_cap = len.clamp(PAGE_SIZE, FOOTER_HASH_CHUNK_BYTES);
    let mut buf = buf_pool.acquire(chunk_cap);
    let mut hasher = Xxh3::new();
    let mut remaining = len;
    let mut offset = start_offset;

    while remaining > 0 {
        let want = remaining.min(buf.cap());
        buf.clear();
        let (res, returned) = file.read_at(offset, want, buf).await;
        buf = returned;
        let got = res?;
        if got == 0 {
            return Err(QuorixError::Io {
                reason: format!("unexpected EOF hashing .qseg footer at offset {offset}"),
                caused_by: None,
            });
        }
        hasher.update(&buf.as_slice()[..got]);
        offset += got as u64;
        remaining -= got;
    }

    Ok(hasher.digest())
}

async fn verify_auxiliary_non_empty<S: StorageIo>(
    io: &S,
    shard_dir: &Path,
    filename: &str,
) -> Result<(), SegmentCorruption> {
    let path = shard_dir.join(filename);
    let file = io
        .open_buffered(&path, OpenFlags::read_only())
        .await
        .map_err(|err| SegmentCorruption::MissingAuxiliaryFile {
            filename: filename.to_owned(),
            reason: err.to_string(),
        })?;
    let len = file
        .len()
        .await
        .map_err(|err| SegmentCorruption::MissingAuxiliaryFile {
            filename: filename.to_owned(),
            reason: err.to_string(),
        })?;
    if len == 0 {
        return Err(SegmentCorruption::EmptyAuxiliaryFile {
            filename: filename.to_owned(),
        });
    }
    Ok(())
}

/// Fatal recovery outcome returned by [`recover_shard`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ShardRecoveryError {
    /// Shard contains unrecoverable commit or segment corruption and must be quarantined for peer recovery.
    QuarantineRequired {
        /// Human-readable summary describing why the shard was quarantined.
        reason: String,
        /// Commit generations that failed decoding/validation during fallback search.
        corrupted_commits: Vec<(u64, String)>,
        /// Segment integrity failures detected under the selected commit snapshot.
        corrupted_segments: Vec<SegmentCorruption>,
    },
    /// Underlying filesystem or storage backend I/O error.
    Io(QuorixError),
}

impl ShardRecoveryError {
    /// Whether a later try may succeed although nothing repaired the files: an I/O error, or
    /// a file that could not be opened or read.
    #[must_use]
    pub fn may_pass(&self) -> bool {
        match self {
            Self::Io(_) => true,
            Self::QuarantineRequired {
                corrupted_commits,
                corrupted_segments,
                ..
            } => {
                corrupted_commits.iter().any(|(_, why)| {
                    why.starts_with("open failed") || why.starts_with("read failed")
                }) || corrupted_segments.iter().any(|segment| {
                    matches!(
                        segment,
                        SegmentCorruption::MissingOrUnreadableFile { .. }
                            | SegmentCorruption::MissingAuxiliaryFile { .. }
                    )
                })
            }
        }
    }
}

impl fmt::Display for ShardRecoveryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::QuarantineRequired {
                reason,
                corrupted_commits,
                corrupted_segments,
            } => write!(
                f,
                "shard quarantine required: {reason} (corrupted_commits={}, corrupted_segments={})",
                corrupted_commits.len(),
                corrupted_segments.len()
            ),
            Self::Io(err) => write!(f, "shard recovery I/O error: {err}"),
        }
    }
}

impl Error for ShardRecoveryError {}

impl From<ShardRecoveryError> for QuorixError {
    fn from(err: ShardRecoveryError) -> Self {
        match err {
            ShardRecoveryError::QuarantineRequired { .. } => Self::StorageCorruption {
                reason: err.to_string(),
                caused_by: None,
            },
            ShardRecoveryError::Io(io_err) => io_err,
        }
    }
}

/// Result produced by [`recover_shard`] when a shard is intact and ready to replay/serve.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecoveredShardState {
    /// Latest valid commit metadata loaded from disk (`None` on a fresh shard with no commits).
    pub commit_meta: Option<CommitMeta>,
    /// WAL entries recovered from `min_wal_gen` (or `0` on a fresh shard).
    pub wal_replay: WalReplayResult,
    /// Highest LSN of any log file that is there, also of those below `min_wal_gen`.
    pub highest_lsn: Option<u64>,
    /// Orphan `*.tmp` and `wal_alloc_*.tmp` paths deleted during recovery.
    pub cleaned_tmp_files: Vec<PathBuf>,
    /// Newer corrupt/mismatched `commit_<gen>.qmeta` generations skipped in favor of an older valid one.
    pub skipped_corrupt_commits: Vec<(u64, String)>,
    /// `true` when no `commit_<gen>.qmeta` files existed on disk.
    pub is_fresh_shard: bool,
}

/// Executes the shard crash-recovery state machine.
pub async fn recover_shard<S: StorageIo>(
    io: &S,
    buf_pool: &Arc<AlignedBufPool>,
    shard_dir: &Path,
    wal_dir: &Path,
    shard_uuid: [u8; 16],
    verifier: &dyn SegmentIntegrityVerifier<S>,
    wal_options: WalReplayOptions,
) -> Result<RecoveredShardState, ShardRecoveryError> {
    let mut cleaned_tmp_files = Vec::new();

    // 1. Clean orphan `*.tmp` files inside shard_dir.
    let shard_entries = io
        .read_dir(shard_dir)
        .await
        .map_err(ShardRecoveryError::Io)?;
    let mut commit_candidates: Vec<(u64, PathBuf)> = Vec::new();

    for path in shard_entries {
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if is_orphan_temp_filename(name) {
            io.remove_file(&path)
                .await
                .map_err(ShardRecoveryError::Io)?;
            cleaned_tmp_files.push(path);
        } else if let Some(commit_gen) = parse_commit_meta_filename(name) {
            commit_candidates.push((commit_gen, path));
        }
    }
    // A commit or log file seen here may be there only in memory: the sync that was to make its
    // name durable failed. Nothing is built on it before a sync of the directory succeeded.
    io.fsync_dir(shard_dir)
        .await
        .map_err(ShardRecoveryError::Io)?;

    // 2. Clean orphan `wal_alloc_*.tmp` files inside wal_dir if it exists.
    let wal_dir_exists = if wal_dir == shard_dir {
        true
    } else {
        match io.read_dir(wal_dir).await {
            Ok(wal_entries) => {
                for path in wal_entries {
                    if let Some(name) = path.file_name().and_then(|n| n.to_str())
                        && is_wal_alloc_temp_filename(name)
                    {
                        io.remove_file(&path)
                            .await
                            .map_err(ShardRecoveryError::Io)?;
                        cleaned_tmp_files.push(path);
                    }
                }
                io.fsync_dir(wal_dir)
                    .await
                    .map_err(ShardRecoveryError::Io)?;
                true
            }
            Err(err) if is_not_found_io_error(&err) => false,
            Err(err) => return Err(ShardRecoveryError::Io(err)),
        }
    };

    // 3. Pick the highest valid `commit_<gen>.qmeta` matching shard_uuid.
    commit_candidates.sort_unstable_by_key(|a| std::cmp::Reverse(a.0));
    let mut skipped_corrupt_commits = Vec::new();
    let mut commit_meta = None;

    for (commit_gen, path) in &commit_candidates {
        let file = match io.open_buffered(path, OpenFlags::read_only()).await {
            Ok(file) => file,
            Err(err) => {
                skipped_corrupt_commits.push((*commit_gen, format!("open failed: {err}")));
                continue;
            }
        };
        let bytes = match read_all_bounded_buffered(&file, buf_pool, MAX_COMMIT_META_FILE_BYTES)
            .await
        {
            Ok(Ok(bytes)) => bytes,
            Ok(Err(actual_len)) => {
                skipped_corrupt_commits.push((
                    *commit_gen,
                    format!(
                        "commit metadata file size {actual_len} exceeds maximum {MAX_COMMIT_META_FILE_BYTES}"
                    ),
                ));
                continue;
            }
            Err(err) => {
                skipped_corrupt_commits.push((*commit_gen, format!("read failed: {err}")));
                continue;
            }
        };
        let decoded = match decode_commit_meta(&bytes) {
            Ok(meta) => meta,
            Err(err) => {
                skipped_corrupt_commits.push((*commit_gen, err.to_string()));
                continue;
            }
        };
        if decoded.commit_gen != *commit_gen {
            skipped_corrupt_commits.push((
                *commit_gen,
                format!(
                    "filename commit_gen ({commit_gen}) does not match payload commit_gen ({})",
                    decoded.commit_gen
                ),
            ));
            continue;
        }
        if decoded.shard_uuid != shard_uuid {
            skipped_corrupt_commits.push((
                *commit_gen,
                "commit metadata shard_uuid mismatch".to_owned(),
            ));
            continue;
        }
        commit_meta = Some(decoded);
        break;
    }

    let (is_fresh_shard, min_wal_gen) = if commit_candidates.is_empty() {
        (true, 0)
    } else if let Some(ref chosen) = commit_meta {
        let mut corrupted_segments = Vec::new();
        for seg in &chosen.segments {
            if let Err(corruption) = verifier.verify_segment(io, shard_dir, seg).await {
                corrupted_segments.push(corruption);
            }
        }
        if !corrupted_segments.is_empty() {
            return Err(ShardRecoveryError::QuarantineRequired {
                reason: format!(
                    "{} active segment(s) failed integrity verification in commit gen {}",
                    corrupted_segments.len(),
                    chosen.commit_gen
                ),
                corrupted_commits: skipped_corrupt_commits,
                corrupted_segments,
            });
        }
        (false, chosen.min_wal_gen)
    } else {
        return Err(ShardRecoveryError::QuarantineRequired {
            reason: format!(
                "all {} commit metadata file(s) failed validation",
                commit_candidates.len()
            ),
            corrupted_commits: skipped_corrupt_commits,
            corrupted_segments: Vec::new(),
        });
    };

    // 4. Replay WAL from min_wal_gen (or 0 on fresh shard). Allow skipping a valid leading orphan
    // continuation chain ONLY when the first retained generation is exactly `min_wal_gen` (> 1).
    let wal_replay = if wal_dir_exists {
        let opts = wal_options.with_allow_leading_orphan_for_gen(
            wal_options
                .allow_leading_orphan_for_gen
                .or_else(|| (min_wal_gen > 1).then_some(min_wal_gen)),
        );
        replay_wal_dir(io, buf_pool, wal_dir, shard_uuid, min_wal_gen, opts)
            .await
            .map_err(ShardRecoveryError::Io)?
    } else {
        WalReplayReader::with_options(shard_uuid, wal_options).finish()
    };

    // An older commit in the place of an unreadable newer one is whole only if the log still
    // has everything since it: the log is retired up to what the newest commit needs, and
    // opening the older one then would lose confirmed operations without a trace.
    if let Some(chosen) = &commit_meta
        && !skipped_corrupt_commits.is_empty()
        && wal_replay.segments.first().map(|segment| segment.wal_gen)
            != Some(chosen.min_wal_gen.max(1))
    {
        return Err(ShardRecoveryError::QuarantineRequired {
            reason: format!(
                "a newer commit is unreadable and the log no longer reaches back to commit gen {}",
                chosen.commit_gen
            ),
            corrupted_commits: skipped_corrupt_commits,
            corrupted_segments: Vec::new(),
        });
    }

    // Files below `min_wal_gen` are not replayed, but their numbers are taken: a log that
    // continued below them would not replay together with them.
    let mut highest_lsn = wal_replay.last_lsn;
    if wal_dir_exists && min_wal_gen > 1 {
        let all = replay_wal_dir(io, buf_pool, wal_dir, shard_uuid, 0, wal_options).await;
        highest_lsn = highest_lsn.max(all.ok().and_then(|all| all.last_lsn));
    }

    cleaned_tmp_files.sort();

    Ok(RecoveredShardState {
        commit_meta,
        highest_lsn,
        wal_replay,
        cleaned_tmp_files,
        skipped_corrupt_commits,
        is_fresh_shard,
    })
}

fn is_not_found_io_error(err: &QuorixError) -> bool {
    match err {
        QuorixError::Io { reason, .. } => {
            let lower = reason.to_ascii_lowercase();
            lower.contains("no such file or directory") || lower.contains("not found")
        }
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use quorix_common::{PrimaryTerm, SegmentUlid, SeqNo};

    use super::*;
    use crate::commit::manager::{CommitError, NoPinnedSegments, ShardCommitManager};
    use crate::commit::schema::{commit_meta_filename, commit_meta_temp_filename};
    use crate::sim::{SimFaultKind, SimFaultOp, SimFaultRule, SimStorageIo};
    use crate::wal::codec::{WalRecord, WalWriteCursor};
    use crate::wal::segment_pool::{wal_alloc_temp_filename, wal_segment_filename};
    use crate::wal::test_io::MemStorageIo;

    fn run_current_thread<F: std::future::Future>(fut: F) -> F::Output {
        tokio::runtime::Builder::new_current_thread()
            .build()
            .expect("tokio current_thread runtime")
            .block_on(fut)
    }

    fn build_valid_qseg(ulid: [u8; 16], footer_payload: &[u8]) -> Vec<u8> {
        let footer_offset = PAGE_SIZE;
        let data_end = (footer_offset + footer_payload.len()).next_multiple_of(PAGE_SIZE);
        let file_len = data_end + PAGE_SIZE;
        // Total file size must be a multiple of 4096 and >= 4096 + 64 (so 8192 bytes minimum).
        let mut bytes = vec![0u8; file_len];

        // SegmentHeader at [0..64]
        bytes[0..12].copy_from_slice(&QSEG_MAGIC);
        bytes[12..14].copy_from_slice(&QSEG_FORMAT_VERSION.to_le_bytes());
        bytes[16..32].copy_from_slice(&ulid);
        let hdr_crc = crc32c(&bytes[0..60]);
        bytes[60..64].copy_from_slice(&hdr_crc.to_le_bytes());

        // Footer payload starting at offset 4096
        bytes[footer_offset..footer_offset + footer_payload.len()].copy_from_slice(footer_payload);
        let mut hasher = Xxh3::new();
        hasher.update(footer_payload);
        let footer_hash = hasher.digest();

        // Trailer at [file_len - 64 .. file_len]
        let trl = file_len - QSEG_TRAILER_LEN;
        bytes[trl..trl + 8].copy_from_slice(&(footer_offset as u64).to_le_bytes());
        bytes[trl + 8..trl + 12].copy_from_slice(&(footer_payload.len() as u32).to_le_bytes());
        bytes[trl + 12..trl + 16].copy_from_slice(&QSEG_TRAILER_MAGIC);
        bytes[trl + 16..trl + 24].copy_from_slice(&footer_hash.to_le_bytes());
        bytes
    }

    fn build_wal_segment(shard_uuid: [u8; 16], wal_gen: u64, seq: u64, lsn: u64) -> Vec<u8> {
        let mut seg = vec![0u8; PAGE_SIZE * 2];
        let mut cursor =
            WalWriteCursor::new(shard_uuid, wal_gen, lsn, seg.len() as u64).expect("cursor");
        let rec = WalRecord::index(
            SeqNo::new(seq).expect("seq"),
            PrimaryTerm::new(1),
            1,
            None,
            format!("doc-{seq}"),
            br#"{"ok":true}"#.to_vec(),
        );
        let frames = cursor.encode_records(1, &[rec]).expect("encode wal frame");
        assert_eq!(frames.len(), 1);
        seg[..frames[0].bytes.len()].copy_from_slice(&frames[0].bytes);
        seg
    }

    #[test]
    fn a_commit_seen_at_the_open_is_still_there_after_a_loss_of_power() {
        run_current_thread(async {
            let io = Arc::new(SimStorageIo::new());
            let buf_pool = AlignedBufPool::with_capacity(4);
            let shard_dir = PathBuf::from("/shard/0");
            let wal_dir = shard_dir.join("wal");
            let shard_uuid = [0x44; 16];
            io.create_dir_all(&wal_dir).expect("dirs");
            for dir in [Path::new("/"), Path::new("/shard"), &shard_dir] {
                io.fsync_dir(dir).await.expect("sync the directories");
            }
            let mgr = ShardCommitManager::new(
                Arc::clone(&io),
                Arc::clone(&buf_pool),
                shard_dir.clone(),
                shard_uuid,
                None,
            );
            let meta = |generation: u64| {
                let seq = SeqNo::new(generation).expect("seq");
                CommitMeta::new(
                    generation,
                    shard_uuid,
                    PrimaryTerm::new(1),
                    seq,
                    seq,
                    generation,
                    Vec::new(),
                )
            };
            mgr.commit_next(&meta(1), &[], None, &NoPinnedSegments)
                .await
                .expect("commit 1");
            // The second commit gets its name, the sync of the name fails.
            io.inject_fault(SimFaultRule::one_shot(
                SimFaultOp::FsyncDir,
                SimFaultKind::Io,
            ));
            assert!(matches!(
                mgr.commit_next_detailed(&meta(2), &[], None, &NoPinnedSegments)
                    .await,
                Err(CommitError::AfterRename(_))
            ));
            let verifier = QsegHeaderTrailerVerifier::new(Arc::clone(&buf_pool));
            let open = || {
                recover_shard(
                    io.as_ref(),
                    &buf_pool,
                    &shard_dir,
                    &wal_dir,
                    shard_uuid,
                    &verifier,
                    WalReplayOptions::default(),
                )
            };

            // Nothing is opened while the directory cannot be synced.
            io.inject_fault(SimFaultRule::one_shot(
                SimFaultOp::FsyncDir,
                SimFaultKind::Io,
            ));
            open()
                .await
                .expect_err("opened on a commit that may vanish");

            let seen = open().await.expect("open").commit_meta.expect("a commit");
            assert_eq!(seen.commit_gen, 2);
            let _ = io.simulate_power_loss(1);
            let left = open().await.expect("open after the cut").commit_meta;
            assert_eq!(left.map(|meta| meta.commit_gen), Some(2));
        });
    }

    #[test]
    fn recover_fresh_shard_cleans_temps_and_replays_wal() {
        run_current_thread(async {
            let io = Arc::new(MemStorageIo::new());
            let buf_pool = AlignedBufPool::with_capacity(4);
            let shard_dir = PathBuf::from("/shard/0");
            let wal_dir = shard_dir.join("wal");
            let shard_uuid = [0x91; 16];

            let orphan_commit_tmp = shard_dir.join(commit_meta_temp_filename(1));
            let orphan_seg_tmp = shard_dir.join("seg_partial.qseg.tmp");
            let orphan_wal_tmp = wal_dir.join(wal_alloc_temp_filename(7));
            io.seed_file(orphan_commit_tmp.clone(), b"partial".to_vec());
            io.seed_file(orphan_seg_tmp.clone(), b"partial".to_vec());
            io.seed_file(orphan_wal_tmp.clone(), b"partial".to_vec());
            io.seed_file(
                wal_dir.join(wal_segment_filename(0)),
                build_wal_segment(shard_uuid, 0, 1, 1),
            );

            let verifier = QsegHeaderTrailerVerifier::new(Arc::clone(&buf_pool));
            let state = recover_shard(
                io.as_ref(),
                &buf_pool,
                &shard_dir,
                &wal_dir,
                shard_uuid,
                &verifier,
                WalReplayOptions::default(),
            )
            .await
            .expect("fresh recover");

            assert!(state.is_fresh_shard);
            assert!(state.commit_meta.is_none());
            assert!(state.skipped_corrupt_commits.is_empty());
            assert_eq!(state.cleaned_tmp_files.len(), 3);
            assert_eq!(state.wal_replay.records().count(), 1);
            assert!(state.wal_replay.is_clean());
            assert!(io.file_bytes(&orphan_commit_tmp).is_none());
            assert!(io.file_bytes(&orphan_seg_tmp).is_none());
            assert!(io.file_bytes(&orphan_wal_tmp).is_none());
            assert_eq!(buf_pool.stats().checked_out, 0);
        });
    }

    #[test]
    fn recover_falls_back_past_corrupt_and_mismatched_commits_and_replays_from_min_wal_gen() {
        run_current_thread(async {
            let io = Arc::new(MemStorageIo::new());
            let buf_pool = AlignedBufPool::with_capacity(8);
            let shard_dir = PathBuf::from("/shard/0");
            let wal_dir = shard_dir.join("wal");
            let shard_uuid = [0xA2; 16];

            let ulid = [0x55; 16];
            let qseg_bytes = build_valid_qseg(ulid, b"footer-v1-metadata");
            let qseg_path = shard_dir.join("seg_01.qseg");
            io.seed_file(qseg_path.clone(), qseg_bytes.clone());
            io.seed_file(shard_dir.join("seg_01.qvec"), vec![1u8; 64]);
            io.seed_file(shard_dir.join("seg_01_1.del"), vec![2u8; 32]);

            let mgr = ShardCommitManager::new(
                Arc::clone(&io),
                Arc::clone(&buf_pool),
                shard_dir.clone(),
                shard_uuid,
                None,
            );
            let seg = SegmentFileRef::new(
                SegmentUlid::from_bytes(ulid),
                "seg_01.qseg",
                10,
                9,
                qseg_bytes.len() as u64,
            )
            .with_qvec_filename("seg_01.qvec")
            .with_del_filename("seg_01_1.del", 1);

            let meta1 = CommitMeta::new(
                1,
                shard_uuid,
                PrimaryTerm::new(1),
                SeqNo::new(5).expect("cp"),
                SeqNo::new(5).expect("max"),
                2,
                vec![seg],
            );
            mgr.commit_next(&meta1, &[qseg_path], None, &NoPinnedSegments)
                .await
                .expect("commit 1");

            // Commit gen 2 with valid data, then corrupt its trailing checksum byte.
            let meta2 = CommitMeta::new(
                2,
                shard_uuid,
                PrimaryTerm::new(1),
                SeqNo::new(8).expect("cp"),
                SeqNo::new(8).expect("max"),
                3,
                Vec::new(),
            );
            mgr.commit_next(&meta2, &[], None, &NoPinnedSegments)
                .await
                .expect("commit 2");
            io.mutate_file_bytes(&shard_dir.join(commit_meta_filename(2)), |b| {
                let last = b.len() - 1;
                b[last] ^= 0xFF;
            });

            // Seed gen 3 with a mismatched shard_uuid and gen 4 with mismatched filename commit_gen.
            let wrong_uuid_meta = CommitMeta::new(
                3,
                [0xBB; 16],
                PrimaryTerm::new(1),
                SeqNo::new(9).expect("cp"),
                SeqNo::new(9).expect("max"),
                3,
                Vec::new(),
            );
            io.seed_file(
                shard_dir.join(commit_meta_filename(3)),
                crate::commit::schema::encode_commit_meta(&wrong_uuid_meta).expect("encode 3"),
            );
            let wrong_gen_meta = CommitMeta::new(
                99,
                shard_uuid,
                PrimaryTerm::new(1),
                SeqNo::new(9).expect("cp"),
                SeqNo::new(9).expect("max"),
                3,
                Vec::new(),
            );
            io.seed_file(
                shard_dir.join(commit_meta_filename(4)),
                crate::commit::schema::encode_commit_meta(&wrong_gen_meta).expect("encode 4"),
            );

            // Seed WAL gen 1 (below min_wal_gen=2, must be ignored) and gen 2 (plus torn frame tail).
            io.seed_file(
                wal_dir.join(wal_segment_filename(1)),
                build_wal_segment(shard_uuid, 1, 1, 1),
            );
            let mut wal2 = build_wal_segment(shard_uuid, 2, 6, 10);
            wal2[PAGE_SIZE..PAGE_SIZE + 4].copy_from_slice(b"XXXX");
            io.seed_file(wal_dir.join(wal_segment_filename(2)), wal2);

            let verifier = QsegHeaderTrailerVerifier::new(Arc::clone(&buf_pool));
            let recovered = recover_shard(
                io.as_ref(),
                &buf_pool,
                &shard_dir,
                &wal_dir,
                shard_uuid,
                &verifier,
                WalReplayOptions::default(),
            )
            .await
            .expect("fallback recover");

            assert!(!recovered.is_fresh_shard);
            assert_eq!(recovered.commit_meta, Some(meta1));
            assert_eq!(recovered.skipped_corrupt_commits.len(), 3);
            assert_eq!(
                recovered
                    .skipped_corrupt_commits
                    .iter()
                    .map(|(g, _)| *g)
                    .collect::<Vec<_>>(),
                vec![4, 3, 2]
            );
            assert_eq!(recovered.wal_replay.records().count(), 1);
            assert_eq!(recovered.wal_replay.last_lsn, Some(10));
            assert!(!recovered.wal_replay.is_clean());
            assert_eq!(buf_pool.stats().checked_out, 0);
        });
    }

    #[test]
    fn an_older_commit_is_not_opened_when_the_log_since_it_was_retired() {
        run_current_thread(async {
            let io = Arc::new(MemStorageIo::new());
            let buf_pool = AlignedBufPool::with_capacity(4);
            let shard_dir = PathBuf::from("/shard/0");
            let wal_dir = shard_dir.join("wal");
            let shard_uuid = [0xD4; 16];
            let older = CommitMeta::new(
                1,
                shard_uuid,
                PrimaryTerm::new(1),
                SeqNo::new(5).expect("cp"),
                SeqNo::new(5).expect("max"),
                1,
                Vec::new(),
            );
            io.seed_file(
                shard_dir.join(commit_meta_filename(1)),
                crate::commit::schema::encode_commit_meta(&older).expect("encode"),
            );
            io.seed_file(shard_dir.join(commit_meta_filename(2)), b"bad".to_vec());
            // The newer commit let generation 1 of the log be retired.
            io.seed_file(
                wal_dir.join(wal_segment_filename(2)),
                build_wal_segment(shard_uuid, 2, 6, 10),
            );

            let verifier = QsegHeaderTrailerVerifier::new(Arc::clone(&buf_pool));
            let err = recover_shard(
                io.as_ref(),
                &buf_pool,
                &shard_dir,
                &wal_dir,
                shard_uuid,
                &verifier,
                WalReplayOptions::default(),
            )
            .await
            .expect_err("operations between the commits are gone");
            assert!(err.to_string().contains("no longer reaches back"), "{err}");
        });
    }

    #[test]
    fn recover_quarantines_when_all_commits_corrupt_or_segment_checks_fail() {
        run_current_thread(async {
            let io = Arc::new(MemStorageIo::new());
            let buf_pool = AlignedBufPool::with_capacity(4);
            let shard_dir = PathBuf::from("/shard/0");
            let wal_dir = shard_dir.join("wal");
            let shard_uuid = [0xC3; 16];
            let verifier = QsegHeaderTrailerVerifier::new(Arc::clone(&buf_pool));

            // Case 1: all commit files corrupt.
            io.seed_file(shard_dir.join(commit_meta_filename(1)), b"bad".to_vec());
            let err = recover_shard(
                io.as_ref(),
                &buf_pool,
                &shard_dir,
                &wal_dir,
                shard_uuid,
                &verifier,
                WalReplayOptions::default(),
            )
            .await
            .expect_err("must quarantine");
            assert!(matches!(
                err,
                ShardRecoveryError::QuarantineRequired {
                    corrupted_commits,
                    corrupted_segments,
                    ..
                } if corrupted_commits.len() == 1 && corrupted_segments.is_empty()
            ));

            // Case 2: valid commit, exercise every `.qseg`/`.qvec`/`.del` failure mode.
            let ulid = [0x77; 16];
            let valid_qseg = build_valid_qseg(ulid, b"footer-payload");
            let seg = SegmentFileRef::new(
                SegmentUlid::from_bytes(ulid),
                "seg_a.qseg",
                5,
                5,
                valid_qseg.len() as u64,
            )
            .with_qvec_filename("seg_a.qvec")
            .with_del_filename("seg_a_1.del", 1);
            let meta = CommitMeta::new(
                1,
                shard_uuid,
                PrimaryTerm::new(1),
                SeqNo::new(1).expect("cp"),
                SeqNo::new(1).expect("max"),
                0,
                vec![seg],
            );
            io.seed_file(
                shard_dir.join(commit_meta_filename(1)),
                crate::commit::schema::encode_commit_meta(&meta).expect("encode"),
            );
            let qseg_path = shard_dir.join("seg_a.qseg");
            let qvec_path = shard_dir.join("seg_a.qvec");
            let del_path = shard_dir.join("seg_a_1.del");

            // Missing .qseg
            let err = recover_shard(
                io.as_ref(),
                &buf_pool,
                &shard_dir,
                &wal_dir,
                shard_uuid,
                &verifier,
                WalReplayOptions::default(),
            )
            .await
            .expect_err("missing qseg");
            assert!(matches!(
                err,
                ShardRecoveryError::QuarantineRequired { corrupted_segments, .. }
                    if matches!(corrupted_segments.as_slice(), [SegmentCorruption::MissingOrUnreadableFile { .. }])
            ));

            // Helper to test single mutations cleanly.
            type MutationCase = (
                &'static str,
                fn(&mut Vec<u8>),
                fn(&SegmentCorruption) -> bool,
            );
            let cases: Vec<MutationCase> = vec![
                (
                    "invalid size",
                    |b| b.truncate(PAGE_SIZE),
                    |c| matches!(c, SegmentCorruption::InvalidSize { .. }),
                ),
                (
                    "bad header magic",
                    |b| b[0] = b'Z',
                    |c| matches!(c, SegmentCorruption::BadHeaderMagic { .. }),
                ),
                (
                    "bad header crc",
                    |b| b[60] ^= 0x01,
                    |c| matches!(c, SegmentCorruption::HeaderCrcMismatch { .. }),
                ),
                (
                    "ulid mismatch",
                    |b| {
                        b[16] ^= 0xFF;
                        let crc = crc32c(&b[0..60]);
                        b[60..64].copy_from_slice(&crc.to_le_bytes());
                    },
                    |c| matches!(c, SegmentCorruption::UlidMismatch { .. }),
                ),
                (
                    "bad trailer magic",
                    |b| {
                        let trl = b.len() - QSEG_TRAILER_LEN;
                        b[trl + 12] = b'Z';
                    },
                    |c| matches!(c, SegmentCorruption::BadTrailerMagic { .. }),
                ),
                (
                    "invalid footer bounds",
                    |b| {
                        let trl = b.len() - QSEG_TRAILER_LEN;
                        b[trl + 8..trl + 12].copy_from_slice(&9000u32.to_le_bytes());
                    },
                    |c| matches!(c, SegmentCorruption::InvalidFooterBounds { .. }),
                ),
                (
                    "bad footer xxh3_64",
                    |b| {
                        let trl = b.len() - QSEG_TRAILER_LEN;
                        b[trl + 16] ^= 0x01;
                    },
                    |c| matches!(c, SegmentCorruption::FooterChecksumMismatch { .. }),
                ),
            ];

            io.seed_file(qvec_path.clone(), vec![1u8; 32]);
            io.seed_file(del_path.clone(), vec![2u8; 32]);
            for (label, mutate, pred) in cases {
                let mut mutated = valid_qseg.clone();
                mutate(&mut mutated);
                io.seed_file(qseg_path.clone(), mutated);
                let err = recover_shard(
                    io.as_ref(),
                    &buf_pool,
                    &shard_dir,
                    &wal_dir,
                    shard_uuid,
                    &verifier,
                    WalReplayOptions::default(),
                )
                .await
                .expect_err(label);
                match err {
                    ShardRecoveryError::QuarantineRequired {
                        corrupted_segments, ..
                    } => {
                        assert_eq!(corrupted_segments.len(), 1, "case {label}");
                        assert!(
                            pred(&corrupted_segments[0]),
                            "case {label}: {corrupted_segments:?}"
                        );
                    }
                    other => panic!("expected quarantine for {label}, got {other:?}"),
                }
            }

            // Missing .qvec
            io.seed_file(qseg_path.clone(), valid_qseg.clone());
            io.remove_file_silent(&qvec_path);
            let err = recover_shard(
                io.as_ref(),
                &buf_pool,
                &shard_dir,
                &wal_dir,
                shard_uuid,
                &verifier,
                WalReplayOptions::default(),
            )
            .await
            .expect_err("missing qvec");
            assert!(matches!(
                err,
                ShardRecoveryError::QuarantineRequired { corrupted_segments, .. }
                    if matches!(corrupted_segments.as_slice(), [SegmentCorruption::MissingAuxiliaryFile { .. }])
            ));

            // Empty .del
            io.seed_file(qvec_path, vec![1u8; 32]);
            io.seed_file(del_path, Vec::new());
            let err = recover_shard(
                io.as_ref(),
                &buf_pool,
                &shard_dir,
                &wal_dir,
                shard_uuid,
                &verifier,
                WalReplayOptions::default(),
            )
            .await
            .expect_err("empty del");
            assert!(matches!(
                err,
                ShardRecoveryError::QuarantineRequired { ref corrupted_segments, .. }
                    if matches!(corrupted_segments.as_slice(), [SegmentCorruption::EmptyAuxiliaryFile { .. }])
            ));

            let qerr: QuorixError = err.into();
            assert!(matches!(qerr, QuorixError::StorageCorruption { .. }));
            assert_eq!(buf_pool.stats().checked_out, 0);
        });
    }
}
