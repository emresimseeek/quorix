//! Crash-safe file framing, XXH3 checksums, and atomic [`StorageIo`] helpers.
//!
//! All durable Raft metadata files (`vote.bin`, `committed.bin`, `purged.bin`, `snapshot.bin`)
//! use the same framed envelope:
//!
//! ```text
//! [magic: 4B][version: 2B LE][flags: 2B LE][payload_len: 4B LE][payload: NB][xxh3_64: 8B LE]
//! ```
//!
//! Every update writes a temporary file, calls `fsync(file)`, executes `atomic_rename`, and
//! calls `fsync_dir(dir)` before returning.

use std::io;
use std::path::{Path, PathBuf};

use quorix_common::QuorixError;
use quorix_storage::{AlignedBuf, OpenFlags, PAGE_SIZE, RandomReadWrite, StorageIo, SyncMode};
use xxhash_rust::xxh3::xxh3_64;

/// Envelope format version.
pub(crate) const ENVELOPE_VERSION: u16 = 1;
/// Header length: `magic (4) + version (2) + flags (2) + payload_len (4)`.
pub(crate) const ENVELOPE_HEADER_LEN: usize = 12;
/// Trailer length: `xxh3_64 (8)`.
pub(crate) const ENVELOPE_TRAILER_LEN: usize = 8;

/// Converts a [`QuorixError`] into [`std::io::Error`].
pub(crate) fn to_io_error(err: QuorixError) -> io::Error {
    io::Error::other(err.to_string())
}

/// Encodes a payload inside the checksummed Raft envelope.
pub(crate) fn encode_envelope(magic: &[u8; 4], payload: &[u8]) -> io::Result<Vec<u8>> {
    let payload_len = u32::try_from(payload.len()).map_err(|_| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("envelope payload too large: {} bytes", payload.len()),
        )
    })?;
    let mut buf = Vec::with_capacity(ENVELOPE_HEADER_LEN + payload.len() + ENVELOPE_TRAILER_LEN);
    buf.extend_from_slice(magic);
    buf.extend_from_slice(&ENVELOPE_VERSION.to_le_bytes());
    buf.extend_from_slice(&0u16.to_le_bytes());
    buf.extend_from_slice(&payload_len.to_le_bytes());
    buf.extend_from_slice(payload);
    let checksum = xxh3_64(&buf);
    buf.extend_from_slice(&checksum.to_le_bytes());
    Ok(buf)
}

/// Decodes and validates a checksummed Raft envelope.
pub(crate) fn decode_envelope(magic: &[u8; 4], bytes: &[u8]) -> io::Result<Vec<u8>> {
    if bytes.len() < ENVELOPE_HEADER_LEN + ENVELOPE_TRAILER_LEN {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("truncated envelope: {} bytes", bytes.len()),
        ));
    }
    if &bytes[0..4] != magic {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "envelope magic mismatch: expected {:?}, got {:?}",
                magic,
                &bytes[0..4]
            ),
        ));
    }
    let version = u16::from_le_bytes([bytes[4], bytes[5]]);
    if version != ENVELOPE_VERSION {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("unsupported envelope version: {version}"),
        ));
    }
    let payload_len = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
    let expected_total = ENVELOPE_HEADER_LEN
        .checked_add(payload_len)
        .and_then(|n| n.checked_add(ENVELOPE_TRAILER_LEN))
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "envelope length overflow"))?;
    if bytes.len() != expected_total {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "envelope length mismatch: expected {expected_total} bytes, got {}",
                bytes.len()
            ),
        ));
    }
    let checksum_offset = ENVELOPE_HEADER_LEN + payload_len;
    let expected_checksum = u64::from_le_bytes(
        bytes[checksum_offset..checksum_offset + ENVELOPE_TRAILER_LEN]
            .try_into()
            .expect("trailer slice length is 8"),
    );
    let actual_checksum = xxh3_64(&bytes[..checksum_offset]);
    if actual_checksum != expected_checksum {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "envelope checksum mismatch: expected {expected_checksum:#018x}, got {actual_checksum:#018x}"
            ),
        ));
    }
    Ok(bytes[ENVELOPE_HEADER_LEN..checksum_offset].to_vec())
}

/// Checks whether a filename exists inside `dir` via [`StorageIo::read_dir`].
pub(crate) async fn file_exists<S: StorageIo>(
    storage: &S,
    dir: &Path,
    filename: &str,
) -> io::Result<bool> {
    let entries = storage.read_dir(dir).await.map_err(to_io_error)?;
    let target = dir.join(filename);
    Ok(entries.iter().any(|p| p == &target))
}

/// Reads an entire file from `storage` if present; returns `Ok(None)` if absent.
pub(crate) async fn read_optional_file<S: StorageIo>(
    storage: &S,
    dir: &Path,
    filename: &str,
) -> io::Result<Option<Vec<u8>>> {
    if !file_exists(storage, dir, filename).await? {
        return Ok(None);
    }
    let path = dir.join(filename);
    let file = storage
        .open_buffered(&path, OpenFlags::read_only())
        .await
        .map_err(to_io_error)?;
    let total_len = usize::try_from(file.len().await.map_err(to_io_error)?).map_err(|_| {
        io::Error::new(io::ErrorKind::InvalidData, "file length exceeds usize::MAX")
    })?;
    let mut out = Vec::with_capacity(total_len);
    let mut offset = 0u64;
    let chunk_cap = PAGE_SIZE * 16;
    while (offset as usize) < total_len {
        let to_read = (total_len - offset as usize).min(chunk_cap);
        let buf = AlignedBuf::new_unpooled(to_read.next_multiple_of(PAGE_SIZE));
        let (res, buf) = file.read_at(offset, to_read, buf).await;
        let n = res.map_err(to_io_error)?;
        if n == 0 {
            break;
        }
        out.extend_from_slice(&buf.as_slice()[..n]);
        offset += n as u64;
    }
    Ok(Some(out))
}

/// Writes `data` to `file` starting at `offset` in [`AlignedBuf`] chunks.
pub(crate) async fn write_all_at<F: RandomReadWrite>(
    file: &F,
    mut offset: u64,
    data: &[u8],
) -> io::Result<()> {
    let chunk_cap = PAGE_SIZE * 16;
    let mut pos = 0usize;
    while pos < data.len() {
        let end = (pos + chunk_cap).min(data.len());
        let slice = &data[pos..end];
        let mut buf = AlignedBuf::new_unpooled(slice.len().next_multiple_of(PAGE_SIZE));
        buf.write_from_slice(slice).map_err(to_io_error)?;
        let (res, _buf) = file.write_at(offset, buf, SyncMode::None).await;
        let written = res.map_err(to_io_error)?;
        if written != slice.len() {
            return Err(io::Error::new(
                io::ErrorKind::WriteZero,
                format!("short write: wrote {written} of {} bytes", slice.len()),
            ));
        }
        pos = end;
        offset += written as u64;
    }
    Ok(())
}

/// Atomically persists `data` to `dir/final_name` via `tmp_name` + `fsync(file)` +
/// `atomic_rename` + `fsync_dir(dir)`.
pub(crate) async fn write_atomic_file<S: StorageIo>(
    storage: &S,
    dir: &Path,
    final_name: &str,
    tmp_name: &str,
    data: &[u8],
) -> io::Result<PathBuf> {
    let tmp_path = dir.join(tmp_name);
    let final_path = dir.join(final_name);

    let file = storage
        .open_buffered(&tmp_path, OpenFlags::create_truncate())
        .await
        .map_err(to_io_error)?;
    write_all_at(&file, 0, data).await?;
    file.fsync().await.map_err(to_io_error)?;
    storage
        .atomic_rename(&tmp_path, &final_path)
        .await
        .map_err(to_io_error)?;
    storage.fsync_dir(dir).await.map_err(to_io_error)?;
    Ok(final_path)
}
