//! Crash-safe read-only mapped sidecar files for legacy whole-section Zstd payloads (`QPOZ`,
//! `QDV2`, `QNRZ`) and large derived `_id` lookup tables (`.idtab`).
//!
//! Raw `.qseg` sections (`QPOS`, `QDV1`, `QNRM`) are borrowed directly from the segment's
//! `MmapSlice` with zero extra disk or heap. Legacy Zstd-wrapped sections are stream-decompressed
//! once into a sibling file (`seg_<ulid>.qseg.<ext>`) with a 64-byte CRC-protected header so the
//! payload stays 64-byte aligned, mapped read-only so the OS can reclaim pages, and deleted when
//! the owning segment is retired. When no filesystem path exists (in-memory/DST) or disk space is
//! insufficient, decoding falls back to a bounded buffer counted by [`CircuitBreakerRegistry`].
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`).

use std::collections::HashMap;
use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, PoisonError, Weak};

use quorix_common::{
    BreakerKind, CircuitBreakerRegistry, MemoryReservation, QuorixError, QuorixResult, SegmentUlid,
};
use quorix_storage::{MmapSlice, ReadAdvice, available_disk_bytes, crc32c};

use crate::doc_values::{DOC_VALUES_ZSTD_MAGIC, DOC_VALUES_ZSTD_VERSION};
use crate::dwpt::flush::{NORMS_ZSTD_MAGIC, NORMS_ZSTD_VERSION};
use crate::id_index::IdPrimaryIndexReader;
use crate::norms_positions::{POSITIONS_ZSTD_MAGIC, POSITIONS_ZSTD_VERSION};
use crate::qseg::{QsegReader, SectionKind};

/// 8-byte magic header identifying a Quorix derived sidecar file.
const SIDECAR_MAGIC: [u8; 8] = *b"QSIDE001";
/// Wire format version for [`SidecarHeader`].
const SIDECAR_VERSION: u16 = 1;
/// Fixed header length preserving 64-byte alignment for mmap'd payloads.
pub(crate) const SIDECAR_HEADER_LEN: usize = 64;
/// Minimum free filesystem headroom required after creating a sidecar (`64 MiB`).
const SIDECAR_MIN_FREE_MARGIN_BYTES: u64 = 64 * 1024 * 1024;
/// Streaming buffer size used when decompressing a legacy Zstd section to disk (`64 KiB`).
const STREAM_BUF_BYTES: usize = 64 * 1024;
/// Maximum concurrent sidecar materializations across the process.
const MAX_CONCURRENT_UNPACKS: usize = 2;
/// Minimum document count before building a disk-backed `.idtab` sidecar (`16,384` docs = 128 KiB).
pub(crate) const ID_TABLE_SIDECAR_MIN_DOCS: u32 = 16_384;
/// Documents processed per pass when building `.idtab` (`2M * 8 B = 16 MiB` bounded scratch).
const ID_TABLE_PASS_DOCS: usize = 2 * 1024 * 1024;

static NEXT_TMP_SEQ: AtomicU64 = AtomicU64::new(1);

/// Kind of derived local sidecar stored beside an immutable `.qseg` file.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SidecarKind {
    /// Decompressed Section 3 (`QPOS`) payload (`seg_<ulid>.qseg.qpos`).
    Positions = 1,
    /// Decompressed Section 4 (`QDV1`) payload (`seg_<ulid>.qseg.qdv1`).
    DocValues = 2,
    /// Decompressed Section 8 (`QNRM`) payload (`seg_<ulid>.qseg.qnrm`).
    Norms = 3,
    /// Derived `doc_id -> (id_bytes_offset, id_bytes_len)` table (`seg_<ulid>.qseg.idtab`).
    IdTable = 4,
    /// Derived `_seq_no` `QDV1` numeric doc values column (`seg_<ulid>.qseg.seqno`).
    SeqNo = 5,
}

impl SidecarKind {
    const fn suffix(self) -> &'static str {
        match self {
            Self::Positions => ".qpos",
            Self::DocValues => ".qdv1",
            Self::Norms => ".qnrm",
            Self::IdTable => ".idtab",
            Self::SeqNo => ".seqno",
        }
    }

    const fn from_section(section: SectionKind) -> Option<Self> {
        match section {
            SectionKind::PositionsOffsets => Some(Self::Positions),
            SectionKind::DocValues => Some(Self::DocValues),
            SectionKind::Norms => Some(Self::Norms),
            _ => None,
        }
    }
}

/// Returns the sibling sidecar path (`<qseg_path><suffix>`) for `kind`.
#[must_use]
pub(crate) fn sidecar_path_for(qseg_path: &Path, kind: SidecarKind) -> PathBuf {
    let mut os = qseg_path.as_os_str().to_os_string();
    os.push(kind.suffix());
    PathBuf::from(os)
}

#[derive(Debug, Clone, Copy)]
struct SidecarIdentity {
    kind: SidecarKind,
    segment_ulid: SegmentUlid,
    source_len: u64,
    source_xxh3_64: u64,
    payload_len: u64,
}

fn encode_sidecar_header(id: SidecarIdentity) -> [u8; SIDECAR_HEADER_LEN] {
    let mut buf = [0u8; SIDECAR_HEADER_LEN];
    buf[0..8].copy_from_slice(&SIDECAR_MAGIC);
    buf[8..10].copy_from_slice(&SIDECAR_VERSION.to_le_bytes());
    buf[10] = id.kind as u8;
    buf[11] = 0;
    buf[16..32].copy_from_slice(&id.segment_ulid.to_bytes());
    buf[32..40].copy_from_slice(&id.source_len.to_le_bytes());
    buf[40..48].copy_from_slice(&id.source_xxh3_64.to_le_bytes());
    buf[48..56].copy_from_slice(&id.payload_len.to_le_bytes());
    let crc = crc32c(&buf[..60]);
    buf[60..64].copy_from_slice(&crc.to_le_bytes());
    buf
}

fn header_matches_identity(header: &[u8], file_len: usize, id: SidecarIdentity) -> bool {
    let Some(payload_len) = parse_matching_sidecar_header(header, file_len, id) else {
        return false;
    };
    payload_len == id.payload_len
}

fn parse_matching_sidecar_header(
    header: &[u8],
    file_len: usize,
    id: SidecarIdentity,
) -> Option<u64> {
    if header.len() < SIDECAR_HEADER_LEN {
        return None;
    }
    if header[0..8] != SIDECAR_MAGIC {
        return None;
    }
    let version = u16::from_le_bytes([header[8], header[9]]);
    if version != SIDECAR_VERSION || header[10] != id.kind as u8 || header[11] != 0 {
        return None;
    }
    let stored_crc = u32::from_le_bytes([header[60], header[61], header[62], header[63]]);
    if stored_crc != crc32c(&header[..60]) {
        return None;
    }
    let ulid_bytes = id.segment_ulid.to_bytes();
    if header[16..32] != ulid_bytes {
        return None;
    }
    let source_len = u64::from_le_bytes([
        header[32], header[33], header[34], header[35], header[36], header[37], header[38],
        header[39],
    ]);
    let source_xxh3 = u64::from_le_bytes([
        header[40], header[41], header[42], header[43], header[44], header[45], header[46],
        header[47],
    ]);
    let payload_len = u64::from_le_bytes([
        header[48], header[49], header[50], header[51], header[52], header[53], header[54],
        header[55],
    ]);
    let expected_file_len = usize::try_from(payload_len)
        .ok()
        .and_then(|n| n.checked_add(SIDECAR_HEADER_LEN))?;
    if file_len != expected_file_len
        || source_len != id.source_len
        || source_xxh3 != id.source_xxh3_64
    {
        return None;
    }
    Some(payload_len)
}

/// Parsed 16-byte header of a legacy Zstd-wrapped section (`QPOZ`, `QDV2`, `QNRZ`).
#[derive(Debug, Clone, Copy)]
pub(crate) struct ZstdWrapperInfo {
    pub(crate) raw_len: usize,
    pub(crate) compressed: usize,
}

/// Checks whether `bytes` starts with the Zstd wrapper magic for `section`, validating its
/// 16-byte header (version, flags, CRC32C) and returning `Ok(None)` for raw uncompressed data.
pub(crate) fn parse_zstd_wrapper(
    section: SectionKind,
    bytes: &[u8],
) -> QuorixResult<Option<ZstdWrapperInfo>> {
    let (magic, expected_ver, label) = match section {
        SectionKind::PositionsOffsets => (POSITIONS_ZSTD_MAGIC, POSITIONS_ZSTD_VERSION, "QPOZ"),
        SectionKind::DocValues => (DOC_VALUES_ZSTD_MAGIC, DOC_VALUES_ZSTD_VERSION, "QDV2"),
        SectionKind::Norms => (NORMS_ZSTD_MAGIC, NORMS_ZSTD_VERSION, "QNRZ"),
        _ => return Ok(None),
    };
    if bytes.get(..4) != Some(&magic[..]) {
        return Ok(None);
    }
    if bytes.len() < 16 {
        return Err(QuorixError::StorageCorruption {
            reason: format!("{label} wrapper too short ({} bytes)", bytes.len()),
            caused_by: None,
        });
    }
    let version = u16::from_le_bytes([bytes[4], bytes[5]]);
    let flags = u16::from_le_bytes([bytes[6], bytes[7]]);
    let raw_len = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
    let stored_crc = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
    if version != expected_ver || flags != 0 {
        return Err(QuorixError::StorageCorruption {
            reason: format!("unsupported {label} version={version} flags={flags}"),
            caused_by: None,
        });
    }
    let actual_crc = crc32c(&bytes[..12]);
    if stored_crc != actual_crc {
        return Err(QuorixError::StorageCorruption {
            reason: format!(
                "{label} header CRC mismatch: expected {stored_crc:#010x}, actual {actual_crc:#010x}"
            ),
            caused_by: None,
        });
    }
    Ok(Some(ZstdWrapperInfo {
        raw_len,
        compressed: 16,
    }))
}

/// Validates the 16-byte `QPOZ` header and streams only the first `prefix.len()` bytes of the
/// Zstd payload so segment open does not allocate or decompress the entire section.
pub(crate) fn read_zstd_prefix(
    section: SectionKind,
    bytes: &[u8],
    prefix: &mut [u8],
) -> QuorixResult<usize> {
    let Some(info) = parse_zstd_wrapper(section, bytes)? else {
        return Err(QuorixError::StorageCorruption {
            reason: "expected Zstd-wrapped section prefix".to_owned(),
            caused_by: None,
        });
    };
    let mut decoder =
        zstd::stream::read::Decoder::with_buffer(&bytes[info.compressed..]).map_err(|err| {
            QuorixError::StorageCorruption {
                reason: format!("failed to initialize Zstd prefix decoder: {err}"),
                caused_by: None,
            }
        })?;
    decoder
        .read_exact(prefix)
        .map_err(|err| QuorixError::StorageCorruption {
            reason: format!("failed to decode Zstd section prefix: {err}"),
            caused_by: None,
        })?;
    Ok(info.raw_len)
}

/// Per-path lock table preventing duplicate concurrent sidecar builds within one process.
fn path_lock_for(path: &Path) -> Arc<Mutex<()>> {
    static LOCKS: OnceLock<Mutex<HashMap<PathBuf, Weak<Mutex<()>>>>> = OnceLock::new();
    let table = LOCKS.get_or_init(|| Mutex::new(HashMap::new()));
    let mut map = table.lock().unwrap_or_else(PoisonError::into_inner);
    map.retain(|_, weak| weak.strong_count() > 0);
    if let Some(existing) = map.get(path).and_then(Weak::upgrade) {
        return existing;
    }
    let lock = Arc::new(Mutex::new(()));
    map.insert(path.to_path_buf(), Arc::downgrade(&lock));
    lock
}

/// Bounds concurrent streaming decompressions/sidecar builds so burst traffic cannot spike RSS.
struct UnpackPermit;

fn unpack_gate() -> &'static (Mutex<usize>, Condvar) {
    static GATE: OnceLock<(Mutex<usize>, Condvar)> = OnceLock::new();
    GATE.get_or_init(|| (Mutex::new(0), Condvar::new()))
}

impl UnpackPermit {
    fn acquire() -> Self {
        let (lock, cv) = unpack_gate();
        let mut active = lock.lock().unwrap_or_else(PoisonError::into_inner);
        while *active >= MAX_CONCURRENT_UNPACKS {
            active = cv.wait(active).unwrap_or_else(PoisonError::into_inner);
        }
        *active += 1;
        Self
    }
}

impl Drop for UnpackPermit {
    fn drop(&mut self) {
        let (lock, cv) = unpack_gate();
        let mut active = lock.lock().unwrap_or_else(PoisonError::into_inner);
        *active = active.saturating_sub(1);
        cv.notify_one();
    }
}

/// Deletes an unfinished temporary sidecar file on drop unless defused after atomic rename.
struct TempFileGuard {
    path: Option<PathBuf>,
}

impl TempFileGuard {
    fn new(path: PathBuf) -> Self {
        Self { path: Some(path) }
    }

    fn path(&self) -> &Path {
        self.path.as_deref().expect("temp file guard active")
    }

    fn defuse(&mut self) {
        self.path = None;
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if let Some(path) = self.path.take() {
            let _ = fs::remove_file(path);
        }
    }
}

fn create_temp_file(sidecar_path: &Path) -> std::io::Result<(File, PathBuf)> {
    let seq = NEXT_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let mut os = sidecar_path.as_os_str().to_os_string();
    os.push(format!(".{pid}.{seq}.tmp"));
    let tmp_path = PathBuf::from(os);
    let file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&tmp_path)?;
    Ok((file, tmp_path))
}

fn has_disk_room(dir: &Path, bytes_needed: u64, min_margin: u64) -> bool {
    let Some(avail) = available_disk_bytes(dir) else {
        return true;
    };
    avail >= bytes_needed.saturating_add(min_margin)
}

fn is_disk_fallback_error(err: &std::io::Error) -> bool {
    matches!(
        err.kind(),
        std::io::ErrorKind::StorageFull
            | std::io::ErrorKind::ReadOnlyFilesystem
            | std::io::ErrorKind::PermissionDenied
            | std::io::ErrorKind::Unsupported
    ) || matches!(
        err.raw_os_error(),
        Some(28 | 30 | 122) // ENOSPC, EROFS, EDQUOT
    )
}

fn try_open_valid_sidecar(
    path: &Path,
    id: SidecarIdentity,
    advice: ReadAdvice,
) -> Option<MmapSlice> {
    let slice = MmapSlice::map_read_only_with_advice(path, advice).ok()?;
    if !header_matches_identity(slice.as_slice(), slice.len(), id) {
        return None;
    }
    Some(slice)
}

fn try_open_valid_varlen_sidecar(path: &Path, id: SidecarIdentity) -> Option<MmapSlice> {
    let slice = MmapSlice::map_read_only(path).ok()?;
    parse_matching_sidecar_header(slice.as_slice(), slice.len(), id)?;
    Some(slice)
}

/// Materializes or opens a variable-length `.seqno` sidecar keyed to `IdPrimaryIndex`.
pub(crate) fn load_seq_no_sidecar<F>(
    qseg: &QsegReader,
    estimated_payload_bytes: u64,
    build: F,
) -> QuorixResult<Option<MmapSlice>>
where
    F: FnOnce(&Path, &mut BufWriter<File>) -> Result<Result<u64, QuorixError>, std::io::Error>,
{
    use std::io::{Seek, SeekFrom};

    let (Some(qseg_path), Some(entry)) = (
        qseg.source_path(),
        qseg.section_entry(SectionKind::IdPrimaryIndex),
    ) else {
        return Ok(None);
    };
    let id = SidecarIdentity {
        kind: SidecarKind::SeqNo,
        segment_ulid: qseg.segment_ulid(),
        source_len: entry.len,
        source_xxh3_64: entry.xxh3_64,
        payload_len: 0,
    };
    let sidecar_path = sidecar_path_for(qseg_path, id.kind);
    if let Some(mapped) = try_open_valid_varlen_sidecar(&sidecar_path, id) {
        return Ok(Some(mapped));
    }

    let lock = path_lock_for(&sidecar_path);
    let _path_guard = lock.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(mapped) = try_open_valid_varlen_sidecar(&sidecar_path, id) {
        return Ok(Some(mapped));
    }
    if sidecar_path.exists() {
        let _ = fs::remove_file(&sidecar_path);
    }

    let parent = qseg_path.parent().unwrap_or_else(|| Path::new("."));
    let total_needed = estimated_payload_bytes.saturating_add(SIDECAR_HEADER_LEN as u64);
    if !has_disk_room(parent, total_needed, SIDECAR_MIN_FREE_MARGIN_BYTES) {
        return Ok(None);
    }

    let _permit = UnpackPermit::acquire();
    let (file, tmp_path) = match create_temp_file(&sidecar_path) {
        Ok(pair) => pair,
        Err(_) => return Ok(None),
    };
    let mut guard = TempFileGuard::new(tmp_path);

    let mut out = BufWriter::with_capacity(STREAM_BUF_BYTES, file);
    let placeholder = encode_sidecar_header(id);
    if let Err(err) = out.write_all(&placeholder) {
        if is_disk_fallback_error(&err) {
            return Ok(None);
        }
        return Err(err.into());
    }

    let payload_len = match build(parent, &mut out) {
        Ok(Ok(len)) => len,
        Ok(Err(corrupt)) => return Err(corrupt),
        Err(err) if is_disk_fallback_error(&err) => return Ok(None),
        Err(err) => return Err(err.into()),
    };

    if let Err(err) = out.flush() {
        if is_disk_fallback_error(&err) {
            return Ok(None);
        }
        return Err(err.into());
    }
    let mut file = out.into_inner().map_err(|err| QuorixError::Io {
        reason: format!("seqno sidecar buffer flush failed: {}", err.error()),
        caused_by: None,
    })?;
    let final_header = encode_sidecar_header(SidecarIdentity { payload_len, ..id });
    if let Err(err) = file
        .seek(SeekFrom::Start(0))
        .and_then(|_| file.write_all(&final_header))
    {
        if is_disk_fallback_error(&err) {
            return Ok(None);
        }
        return Err(err.into());
    }
    if let Err(err) = quorix_common::durability::sync_data(&file) {
        if is_disk_fallback_error(&err) {
            return Ok(None);
        }
        return Err(err.into());
    }
    drop(file);

    if let Err(err) = fs::rename(guard.path(), &sidecar_path) {
        if is_disk_fallback_error(&err) {
            return Ok(None);
        }
        return Err(err.into());
    }
    guard.defuse();
    sync_dir_best_effort(parent);

    Ok(try_open_valid_varlen_sidecar(&sidecar_path, id))
}

fn sync_dir_best_effort(dir: &Path) {
    let _ = quorix_common::durability::sync_dir(dir);
}

/// Materializes a sidecar file atomically via `writer`, returning `Ok(None)` when disk space or
/// filesystem permissions prevent creating it (so callers can fall back to bounded heap).
fn materialize_sidecar<F>(
    qseg_path: &Path,
    id: SidecarIdentity,
    min_free_margin: u64,
    advice: ReadAdvice,
    writer: F,
) -> QuorixResult<Option<MmapSlice>>
where
    F: FnOnce(&mut BufWriter<File>) -> Result<Result<(), QuorixError>, std::io::Error>,
{
    let sidecar_path = sidecar_path_for(qseg_path, id.kind);
    if let Some(mapped) = try_open_valid_sidecar(&sidecar_path, id, advice) {
        return Ok(Some(mapped));
    }

    let lock = path_lock_for(&sidecar_path);
    let _path_guard = lock.lock().unwrap_or_else(PoisonError::into_inner);

    if let Some(mapped) = try_open_valid_sidecar(&sidecar_path, id, advice) {
        return Ok(Some(mapped));
    }
    // Remove a stale, truncated, or corrupted sidecar before rebuilding.
    if sidecar_path.exists() {
        let _ = fs::remove_file(&sidecar_path);
    }

    let parent = qseg_path.parent().unwrap_or_else(|| Path::new("."));
    let total_needed = id.payload_len.saturating_add(SIDECAR_HEADER_LEN as u64);
    if !has_disk_room(parent, total_needed, min_free_margin) {
        return Ok(None);
    }

    let _permit = UnpackPermit::acquire();

    let (file, tmp_path) = match create_temp_file(&sidecar_path) {
        Ok(pair) => pair,
        Err(err) if is_disk_fallback_error(&err) => return Ok(None),
        Err(_) => return Ok(None),
    };
    let mut guard = TempFileGuard::new(tmp_path);

    let mut out = BufWriter::with_capacity(STREAM_BUF_BYTES, file);
    let header = encode_sidecar_header(id);
    if let Err(err) = out.write_all(&header) {
        if is_disk_fallback_error(&err) {
            return Ok(None);
        }
        return Err(err.into());
    }

    match writer(&mut out) {
        Ok(Ok(())) => {}
        Ok(Err(corrupt)) => return Err(corrupt),
        Err(err) if is_disk_fallback_error(&err) => return Ok(None),
        Err(err) => return Err(err.into()),
    }

    if let Err(err) = out.flush() {
        if is_disk_fallback_error(&err) {
            return Ok(None);
        }
        return Err(err.into());
    }
    let file = out.into_inner().map_err(|err| QuorixError::Io {
        reason: format!("sidecar buffer flush failed: {}", err.error()),
        caused_by: None,
    })?;
    if let Err(err) = quorix_common::durability::sync_data(&file) {
        if is_disk_fallback_error(&err) {
            return Ok(None);
        }
        return Err(err.into());
    }
    drop(file);

    if let Err(err) = fs::rename(guard.path(), &sidecar_path) {
        if is_disk_fallback_error(&err) {
            return Ok(None);
        }
        return Err(err.into());
    }
    guard.defuse();
    sync_dir_best_effort(parent);

    Ok(try_open_valid_sidecar(&sidecar_path, id, advice))
}

fn stream_zstd_to_writer(
    compressed: &[u8],
    expected_len: usize,
    out: &mut BufWriter<File>,
) -> Result<Result<(), QuorixError>, std::io::Error> {
    let mut decoder = match zstd::stream::read::Decoder::with_buffer(compressed) {
        Ok(d) => d,
        Err(err) => {
            return Ok(Err(QuorixError::StorageCorruption {
                reason: format!("failed to initialize Zstd stream decoder: {err}"),
                caused_by: None,
            }));
        }
    };
    let mut buf = vec![0u8; STREAM_BUF_BYTES];
    let mut written = 0usize;
    loop {
        let n = match decoder.read(&mut buf) {
            Ok(n) => n,
            Err(err) => {
                return Ok(Err(QuorixError::StorageCorruption {
                    reason: format!("Zstd sidecar stream decompression failed: {err}"),
                    caused_by: None,
                }));
            }
        };
        if n == 0 {
            break;
        }
        written = match written.checked_add(n) {
            Some(next) if next <= expected_len => next,
            _ => {
                return Ok(Err(QuorixError::StorageCorruption {
                    reason: format!("Zstd sidecar stream exceeded declared length {expected_len}"),
                    caused_by: None,
                }));
            }
        };
        out.write_all(&buf[..n])?;
    }
    if written != expected_len {
        return Ok(Err(QuorixError::StorageCorruption {
            reason: format!("Zstd sidecar length mismatch: expected {expected_len}, got {written}"),
            caused_by: None,
        }));
    }
    Ok(Ok(()))
}

/// Above this declared length, Zstd decoding streams instead of pre-allocating `expected_len` so
/// a corrupted or crafted header (for example `u32::MAX`) cannot OOM-abort the node while normal
/// blocks stay on the fast `zstd::bulk::decompress` path.
pub(crate) const ZSTD_BULK_LIMIT_BYTES: usize = 64 * 1024 * 1024;

/// Decodes a Zstd payload whose declared uncompressed size is `expected_len`.
///
/// Uses `zstd::bulk::decompress` up to [`ZSTD_BULK_LIMIT_BYTES`] so hot-path blocks keep their
/// existing performance, and streams above that limit without pre-allocating an untrusted header
/// length. Rejects payloads whose decoded length exceeds or does not match `expected_len`.
pub(crate) fn decompress_zstd_exact(
    compressed: &[u8],
    expected_len: usize,
) -> Result<Vec<u8>, String> {
    if expected_len <= ZSTD_BULK_LIMIT_BYTES {
        let decoded = zstd::bulk::decompress(compressed, expected_len)
            .map_err(|err| format!("Zstd decompression failed: {err}"))?;
        if decoded.len() != expected_len {
            return Err(format!(
                "Zstd decoded length mismatch: expected {expected_len}, got {}",
                decoded.len()
            ));
        }
        return Ok(decoded);
    }
    let mut decoder = zstd::stream::read::Decoder::with_buffer(compressed)
        .map_err(|err| format!("failed to initialize Zstd stream decoder: {err}"))?;
    let initial_cap = compressed
        .len()
        .saturating_mul(4)
        .clamp(1024, STREAM_BUF_BYTES);
    let mut out = Vec::with_capacity(initial_cap);
    let mut buf = [0u8; 8192];
    loop {
        let n = decoder
            .read(&mut buf)
            .map_err(|err| format!("Zstd stream decompression failed: {err}"))?;
        if n == 0 {
            break;
        }
        let next_len = out
            .len()
            .checked_add(n)
            .ok_or_else(|| "Zstd decoded length overflow".to_owned())?;
        if next_len > expected_len {
            return Err(format!(
                "Zstd stream exceeded declared length {expected_len}"
            ));
        }
        out.extend_from_slice(&buf[..n]);
    }
    if out.len() != expected_len {
        return Err(format!(
            "Zstd decoded length mismatch: expected {expected_len}, got {}",
            out.len()
        ));
    }
    Ok(out)
}

fn decompress_bounded_heap(
    compressed: &[u8],
    raw_len: usize,
    breakers: Option<&CircuitBreakerRegistry>,
) -> QuorixResult<(Vec<u8>, Option<MemoryReservation>)> {
    let reservation = if let Some(reg) = breakers {
        Some(reg.reserve(BreakerKind::Fielddata, raw_len as u64)?)
    } else {
        None
    };
    let decoded = decompress_zstd_exact(compressed, raw_len).map_err(|err| {
        QuorixError::StorageCorruption {
            reason: format!("legacy Zstd section decompression failed: {err}"),
            caused_by: None,
        }
    })?;
    Ok((decoded, reservation))
}

/// Owned backing for a segment section, held inside `QsegSegmentInner`.
pub(crate) enum OwnedSectionBacking {
    /// Raw section lives directly in `qseg`'s `MmapSlice` (zero extra disk or heap).
    InQseg,
    /// Unpacked sidecar mapped read-only (`data` starts at byte [`SIDECAR_HEADER_LEN`]).
    Sidecar(MmapSlice),
    /// Bounded heap fallback used only when no filesystem path exists or disk space is too low.
    Heap {
        bytes: Vec<u8>,
        _reservation: Option<MemoryReservation>,
    },
}

impl OwnedSectionBacking {
    pub(crate) fn as_slice<'a>(
        &'a self,
        qseg: &'a QsegReader,
        section: SectionKind,
    ) -> Option<&'a [u8]> {
        match self {
            Self::InQseg => qseg.section_bytes(section),
            Self::Sidecar(mapped) => mapped.as_slice().get(SIDECAR_HEADER_LEN..),
            Self::Heap { bytes, .. } => Some(bytes.as_ref()),
        }
    }
}

/// Borrowed-or-mapped section bytes for transient callers such as segment merging.
pub(crate) enum SectionBytes<'a> {
    /// Raw uncompressed slice borrowed directly from `.qseg`.
    Borrowed(&'a [u8]),
    /// Unpacked sidecar mapped read-only (`data` starts at byte [`SIDECAR_HEADER_LEN`]).
    Mapped(MmapSlice),
    /// Bounded heap fallback holding an optional RAII breaker reservation.
    Heap {
        bytes: Vec<u8>,
        _reservation: Option<MemoryReservation>,
    },
}

impl SectionBytes<'_> {
    pub(crate) fn as_bytes(&self) -> &[u8] {
        match self {
            Self::Borrowed(slice) => slice,
            Self::Mapped(mapped) => mapped.as_slice().get(SIDECAR_HEADER_LEN..).unwrap_or(&[]),
            Self::Heap { bytes, .. } => bytes.as_slice(),
        }
    }
}

/// Loads `section` into an [`OwnedSectionBacking`] without ever keeping a legacy Zstd section on
/// heap when a sibling sidecar can be created and mapped read-only.
pub(crate) fn load_owned_section(
    qseg: &QsegReader,
    section: SectionKind,
    breakers: Option<&CircuitBreakerRegistry>,
) -> QuorixResult<OwnedSectionBacking> {
    let Some(raw) = qseg.section_bytes(section) else {
        return Ok(OwnedSectionBacking::InQseg);
    };
    let Some(info) = parse_zstd_wrapper(section, raw)? else {
        return Ok(OwnedSectionBacking::InQseg);
    };
    let compressed = &raw[info.compressed..];
    if let (Some(qseg_path), Some(kind), Some(entry)) = (
        qseg.source_path(),
        SidecarKind::from_section(section),
        qseg.section_entry(section),
    ) {
        let id = SidecarIdentity {
            kind,
            segment_ulid: qseg.segment_ulid(),
            source_len: entry.len,
            source_xxh3_64: entry.xxh3_64,
            payload_len: info.raw_len as u64,
        };
        // Keep legacy `.qdv1` sidecars at `Normal` to match in-bundle `DocValues` so cold
        // column scans and open-time verification retain OS readahead.
        let advice = if section == SectionKind::DocValues {
            ReadAdvice::Normal
        } else {
            ReadAdvice::Random
        };
        if let Some(mapped) = materialize_sidecar(
            qseg_path,
            id,
            SIDECAR_MIN_FREE_MARGIN_BYTES,
            advice,
            |out| stream_zstd_to_writer(compressed, info.raw_len, out),
        )? {
            return Ok(OwnedSectionBacking::Sidecar(mapped));
        }
    }
    let (bytes, reservation) = decompress_bounded_heap(compressed, info.raw_len, breakers)?;
    Ok(OwnedSectionBacking::Heap {
        bytes,
        _reservation: reservation,
    })
}

/// Opens `section` for merge without decompressing every input segment onto the heap at once.
pub(crate) fn open_section_for_merge<'a>(
    qseg: &'a QsegReader,
    section: SectionKind,
    raw: &'a [u8],
    breakers: Option<&CircuitBreakerRegistry>,
) -> QuorixResult<SectionBytes<'a>> {
    let Some(info) = parse_zstd_wrapper(section, raw)? else {
        return Ok(SectionBytes::Borrowed(raw));
    };
    let compressed = &raw[info.compressed..];
    if let (Some(qseg_path), Some(kind), Some(entry)) = (
        qseg.source_path(),
        SidecarKind::from_section(section),
        qseg.section_entry(section),
    ) {
        let id = SidecarIdentity {
            kind,
            segment_ulid: qseg.segment_ulid(),
            source_len: entry.len,
            source_xxh3_64: entry.xxh3_64,
            payload_len: info.raw_len as u64,
        };
        if let Some(mapped) = materialize_sidecar(
            qseg_path,
            id,
            SIDECAR_MIN_FREE_MARGIN_BYTES,
            ReadAdvice::Sequential,
            |out| stream_zstd_to_writer(compressed, info.raw_len, out),
        )? {
            return Ok(SectionBytes::Mapped(mapped));
        }
    }
    let reservation = if let Some(reg) = breakers {
        Some(reg.reserve(BreakerKind::Request, info.raw_len as u64)?)
    } else {
        None
    };
    let decoded = decompress_zstd_exact(compressed, info.raw_len).map_err(|err| {
        QuorixError::StorageCorruption {
            reason: format!("legacy Zstd section decompression failed during merge: {err}"),
            caused_by: None,
        }
    })?;
    Ok(SectionBytes::Heap {
        bytes: decoded,
        _reservation: reservation,
    })
}

/// Backing store for `doc_id -> (id_bytes_offset, id_bytes_len)`.
pub(crate) enum IdTableBacking {
    /// Disk-backed read-only mapped `.idtab` sidecar (zero permanent heap).
    Sidecar(MmapSlice),
    /// Heap-backed table (used for small segments or disk-full fallback).
    Heap {
        entries: Box<[(u32, u32)]>,
        _reservation: Option<MemoryReservation>,
    },
}

impl IdTableBacking {
    #[inline]
    pub(crate) fn get(&self, doc_id: u32) -> Option<(u32, u32)> {
        match self {
            Self::Sidecar(mapped) => {
                let start = SIDECAR_HEADER_LEN.checked_add((doc_id as usize).checked_mul(8)?)?;
                let bytes = mapped.as_slice().get(start..start + 8)?;
                let off = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
                let len = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
                Some((off, len))
            }
            Self::Heap { entries, .. } => entries.get(doc_id as usize).copied(),
        }
    }
}

/// Builds or opens the `doc_id -> (offset, len)` lookup table, preferring a read-only mapped
/// `.idtab` sidecar for segments at or above [`ID_TABLE_SIDECAR_MIN_DOCS`].
///
/// Returns `Ok(None)` when disk space is unavailable and the circuit breaker rejects the heap
/// fallback (callers then fall back to streaming lookup over `QIDIDX02`).
pub(crate) fn load_id_table(
    qseg: &QsegReader,
    id_reader: &IdPrimaryIndexReader<'_>,
    breakers: Option<&CircuitBreakerRegistry>,
) -> QuorixResult<Option<IdTableBacking>> {
    let max_doc = qseg.doc_count();
    let table_bytes = (max_doc as u64).saturating_mul(8);

    if max_doc >= ID_TABLE_SIDECAR_MIN_DOCS
        && let (Some(qseg_path), Some(entry)) = (
            qseg.source_path(),
            qseg.section_entry(SectionKind::IdPrimaryIndex),
        )
    {
        let id = SidecarIdentity {
            kind: SidecarKind::IdTable,
            segment_ulid: qseg.segment_ulid(),
            source_len: entry.len,
            source_xxh3_64: entry.xxh3_64,
            payload_len: table_bytes,
        };
        if let Some(mapped) = materialize_sidecar(
            qseg_path,
            id,
            SIDECAR_MIN_FREE_MARGIN_BYTES,
            ReadAdvice::Random,
            |out| write_id_table_multipass(id_reader, max_doc, out),
        )? {
            return Ok(Some(IdTableBacking::Sidecar(mapped)));
        }
    }

    let reservation = if let Some(reg) = breakers {
        match reg.reserve(BreakerKind::Fielddata, table_bytes) {
            Ok(res) => Some(res),
            Err(_) => return Ok(None),
        }
    } else {
        None
    };
    let entries = id_reader
        .build_doc_id_offset_table(max_doc)
        .map_err(|err| QuorixError::StorageCorruption {
            reason: err.to_string(),
            caused_by: None,
        })?;
    Ok(Some(IdTableBacking::Heap {
        entries,
        _reservation: reservation,
    }))
}

fn write_id_table_multipass(
    id_reader: &IdPrimaryIndexReader<'_>,
    max_doc: u32,
    out: &mut BufWriter<File>,
) -> Result<Result<(), QuorixError>, std::io::Error> {
    let total = max_doc as usize;
    let window_len = total.min(ID_TABLE_PASS_DOCS);
    let mut window = vec![(0u32, 0u32); window_len];
    let mut base = 0usize;
    while base < total {
        let len = (total - base).min(window_len);
        window[..len].fill((0, 0));
        if let Err(err) = id_reader.fill_doc_id_offset_window(base as u32, &mut window[..len]) {
            return Ok(Err(QuorixError::StorageCorruption {
                reason: err.to_string(),
                caused_by: None,
            }));
        }
        let mut chunk = [0u8; 8 * 128];
        let mut idx = 0usize;
        while idx < len {
            let take = (len - idx).min(128);
            for i in 0..take {
                let (off, l) = window[idx + i];
                let dst = &mut chunk[i * 8..i * 8 + 8];
                dst[0..4].copy_from_slice(&off.to_le_bytes());
                dst[4..8].copy_from_slice(&l.to_le_bytes());
            }
            out.write_all(&chunk[..take * 8])?;
            idx += take;
        }
        base += len;
    }
    Ok(Ok(()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::norms_positions::{
        IndexOptions, POSITIONS_ZSTD_HEADER_LEN, POSITIONS_ZSTD_LEVEL, PositionOccurrence,
        PositionsSectionReader, PositionsSectionWriter,
    };
    use crate::qseg::QsegWriter;

    fn wrap_legacy_qpoz(raw_qpos: &[u8]) -> Vec<u8> {
        let comp = zstd::bulk::compress(raw_qpos, POSITIONS_ZSTD_LEVEL).expect("compress qpos");
        let raw_len = u32::try_from(raw_qpos.len()).expect("raw_qpos fits u32");
        let mut out = Vec::with_capacity(POSITIONS_ZSTD_HEADER_LEN + comp.len());
        out.extend_from_slice(&POSITIONS_ZSTD_MAGIC);
        out.extend_from_slice(&POSITIONS_ZSTD_VERSION.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&raw_len.to_le_bytes());
        let crc = crc32c(&out[..12]);
        out.extend_from_slice(&crc.to_le_bytes());
        out.extend_from_slice(&comp);
        out
    }

    fn build_qpoz_qseg_file(dir: &Path, ulid: SegmentUlid) -> (PathBuf, Vec<u8>) {
        let mut pw = PositionsSectionWriter::new();
        let occs: Vec<PositionOccurrence> = (0..128)
            .map(|i| PositionOccurrence::with_offsets(i * 2, i * 5, i * 5 + 3))
            .collect();
        let _ = pw
            .write_term(IndexOptions::Offsets, [(0u32, occs.as_slice())])
            .expect("write term");
        let raw_qpos = pw.finish().expect("finish qpos");
        // Wrap unconditionally so the test keeps covering legacy QPOZ segments even when
        // Zstd level 1 does not shrink this small synthetic fixture.
        let qpoz = wrap_legacy_qpoz(&raw_qpos);
        assert_eq!(&qpoz[..4], &POSITIONS_ZSTD_MAGIC);

        let mut writer = QsegWriter::new(ulid, 1).expect("qseg writer");
        writer
            .add_section(SectionKind::PositionsOffsets, qpoz)
            .expect("add qpoz");
        let path = dir.join(format!("seg_{ulid}.qseg"));
        let mut file = File::create(&path).expect("create qseg");
        writer.write_to_writer(&mut file).expect("write qseg");
        file.sync_all().expect("sync qseg");
        (path, raw_qpos)
    }

    #[test]
    fn qpoz_sidecar_materializes_rebuilds_after_corruption_and_ignores_temp() {
        let dir = std::env::temp_dir().join(format!(
            "quorix-sidecar-test-{}-{}",
            std::process::id(),
            NEXT_TMP_SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&dir).expect("mkdir");
        let ulid = SegmentUlid::from_bytes([0xAB; 16]);
        let (path, raw_qpos) = build_qpoz_qseg_file(&dir, ulid);
        let sidecar = sidecar_path_for(&path, SidecarKind::Positions);

        // Simulate a leftover temp file from a crashed prior unpack.
        let crashed_tmp = dir.join(format!("seg_{ulid}.qseg.qpos.99999.1.tmp"));
        fs::write(&crashed_tmp, b"partial").expect("write crashed tmp");

        let qseg = QsegReader::open_path_mmap(&path).expect("open qseg");
        let backing = load_owned_section(&qseg, SectionKind::PositionsOffsets, None)
            .expect("load qpoz sidecar");
        assert!(matches!(backing, OwnedSectionBacking::Sidecar(_)));
        assert!(sidecar.exists());
        let slice = backing
            .as_slice(&qseg, SectionKind::PositionsOffsets)
            .expect("slice");
        assert_eq!(slice, raw_qpos.as_slice());
        assert!(PositionsSectionReader::open(slice).is_ok());
        drop(backing);

        // Truncate the sidecar to simulate a crash/corrupt file and confirm rebuild.
        fs::write(&sidecar, b"corrupt-truncated").expect("truncate sidecar");
        let rebuilt = load_owned_section(&qseg, SectionKind::PositionsOffsets, None)
            .expect("rebuild sidecar");
        assert!(matches!(rebuilt, OwnedSectionBacking::Sidecar(_)));
        assert_eq!(
            rebuilt
                .as_slice(&qseg, SectionKind::PositionsOffsets)
                .expect("rebuilt slice"),
            raw_qpos.as_slice()
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn heap_fallback_respects_circuit_breaker_limit() {
        let dir = std::env::temp_dir().join(format!(
            "quorix-sidecar-breaker-{}-{}",
            std::process::id(),
            NEXT_TMP_SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&dir).expect("mkdir");
        let ulid = SegmentUlid::from_bytes([0xCD; 16]);
        let (path, raw_qpos) = build_qpoz_qseg_file(&dir, ulid);
        let qseg_bytes = fs::read(&path).expect("read qseg");
        // In-memory QsegReader has no source_path, forcing the bounded heap fallback.
        let qseg = QsegReader::open_bytes(qseg_bytes).expect("open in-memory qseg");

        let tiny = CircuitBreakerRegistry::from_limits(
            quorix_common::BreakerLimits::from_budget(
                &quorix_common::MemoryBudget::from_total_bytes(
                    1024,
                    quorix_common::MemoryProfile::Balanced,
                ),
            )
            .with_parent(raw_qpos.len() as u64 / 2)
            .with_fielddata(raw_qpos.len() as u64 / 2),
        );
        let err = load_owned_section(&qseg, SectionKind::PositionsOffsets, Some(&tiny))
            .err()
            .expect("expected circuit breaking error");
        assert!(matches!(err, QuorixError::CircuitBreaking { .. }));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn decompress_zstd_exact_rejects_forged_and_oversized_lengths() {
        let payload = b"hello-quorix-abort-paths";
        let compressed = zstd::bulk::compress(payload, 1).expect("compress");
        assert_eq!(
            decompress_zstd_exact(&compressed, payload.len()).expect("round trip"),
            payload
        );
        // Forged huge header length must fail cleanly without allocating u32::MAX.
        assert!(decompress_zstd_exact(&compressed, u32::MAX as usize).is_err());
        // Stream larger than declared expected_len must stop and error.
        assert!(decompress_zstd_exact(&compressed, payload.len() - 1).is_err());
    }
}
