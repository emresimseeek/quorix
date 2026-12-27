//! Immutable `.qseg` v1.2 bundle reader backed by [`MmapSlice`].
//!
//! Opening a segment performs fast O(1) validation of file bounds, [`SegmentHeader`],
//! [`SegmentTrailer`], `footer_xxh3_64`, and the Protobuf section directory without hashing
//! section payloads or the full file. Individual sections and the full-file `XXH3-128` digest
//! can be verified on demand or via streaming async scrubbing.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use quorix_common::SegmentUlid;
use quorix_storage::{AlignedBufPool, MmapSlice, RandomReadWrite, ReadAdvice, StorageIo};
use xxhash_rust::xxh3::{Xxh3, xxh3_64};

use crate::qseg::format::{
    MAX_QSEG_FOOTER_LEN, QSEG_FOOTER_ALIGN, QSEG_HEADER_LEN, QSEG_MIN_BUNDLE_LEN,
    QSEG_SECTION_ALIGN, QSEG_TRAILER_LEN, QsegError, SectionKind, SegmentHeader, SegmentTrailer,
    TRAILER_FILE_HASH_LEN,
};
use crate::qseg::proto::{
    FieldInfosProto, SectionEntry, SegmentFooterProto, decode_field_infos, decode_segment_footer,
};

const STREAM_CHUNK_BYTES: usize = 64 * 1024;

/// Zero-copy reader for an immutable `.qseg` v1.2 bundle backed by [`MmapSlice`].
#[derive(Debug)]
pub struct QsegReader {
    slice: MmapSlice,
    source_path: Option<PathBuf>,
    header: SegmentHeader,
    trailer: SegmentTrailer,
    footer: SegmentFooterProto,
    section_index: [Option<usize>; SectionKind::COUNT],
    random_advised: AtomicBool,
    evict_on_drop: AtomicBool,
}

impl Drop for QsegReader {
    fn drop(&mut self) {
        if *self.evict_on_drop.get_mut() {
            let _ = self.slice.drop_file_cache();
        }
    }
}

impl QsegReader {
    /// Opens and validates a `.qseg` bundle from a dual-backed [`MmapSlice`].
    ///
    /// Performs fast O(1) verification of header CRC32C, trailer magic/reserved fields,
    /// footer alignment/bounds, `footer_xxh3_64`, header/footer metadata agreement, and
    /// non-overlapping 4KB-aligned section spans. Does NOT hash section payloads or the full file.
    pub fn open_slice(slice: MmapSlice) -> Result<Self, QsegError> {
        let bytes = slice.as_slice();
        let file_len = bytes.len() as u64;
        if file_len < QSEG_MIN_BUNDLE_LEN || !file_len.is_multiple_of(QSEG_SECTION_ALIGN as u64) {
            return Err(QsegError::InvalidFileSize {
                actual_len: file_len,
            });
        }

        let header = SegmentHeader::decode_slice(&bytes[..QSEG_HEADER_LEN])?;

        let trailer_offset = file_len - QSEG_TRAILER_LEN as u64;
        let trailer = SegmentTrailer::decode_slice(&bytes[trailer_offset as usize..])?;

        let footer_end = trailer
            .footer_offset
            .checked_add(u64::from(trailer.footer_len));
        if trailer.footer_offset < QSEG_SECTION_ALIGN as u64
            || !trailer
                .footer_offset
                .is_multiple_of(QSEG_FOOTER_ALIGN as u64)
            || trailer.footer_len > MAX_QSEG_FOOTER_LEN
            || footer_end.is_none_or(|end| end > trailer_offset)
        {
            return Err(QsegError::InvalidFooterBounds {
                footer_offset: trailer.footer_offset,
                footer_len: trailer.footer_len,
                file_len,
            });
        }

        let footer_start = trailer.footer_offset as usize;
        let footer_end = footer_end.expect("validated footer_end") as usize;
        let footer_bytes = &bytes[footer_start..footer_end];

        let actual_footer_hash = xxh3_64(footer_bytes);
        if actual_footer_hash != trailer.footer_xxh3_64 {
            return Err(QsegError::FooterChecksumMismatch {
                expected: trailer.footer_xxh3_64,
                actual: actual_footer_hash,
            });
        }

        let footer = decode_segment_footer(footer_bytes)?;
        if usize::from(header.section_count) != footer.sections.len() {
            return Err(QsegError::SectionCountMismatch {
                header_count: header.section_count,
                footer_count: footer.sections.len(),
            });
        }
        if footer.segment_ulid.as_slice() != header.segment_ulid.as_slice() {
            return Err(QsegError::HeaderFooterMetadataMismatch {
                field: "segment_ulid",
            });
        }
        if footer.doc_count != header.doc_count {
            return Err(QsegError::HeaderFooterMetadataMismatch { field: "doc_count" });
        }

        let mut section_index = [None; SectionKind::COUNT];
        let mut spans = Vec::with_capacity(footer.sections.len());
        let align = QSEG_SECTION_ALIGN as u64;

        for (idx, entry) in footer.sections.iter().enumerate() {
            let kind = entry.section_kind()?;
            let slot = &mut section_index[kind as usize];
            if slot.is_some() {
                return Err(QsegError::DuplicateFooterSection { kind });
            }
            *slot = Some(idx);

            let end = entry.offset.checked_add(entry.len);
            if entry.offset < align
                || !entry.offset.is_multiple_of(align)
                || end.is_none_or(|section_end| section_end > trailer.footer_offset)
            {
                return Err(QsegError::InvalidSectionBounds {
                    kind,
                    offset: entry.offset,
                    len: entry.len,
                    footer_offset: trailer.footer_offset,
                });
            }
            spans.push((entry.offset, end.expect("validated section end"), kind));
        }

        spans.sort_unstable_by_key(|&(offset, end, kind)| (offset, end, kind));
        for pair in spans.windows(2) {
            let (_, prev_end, prev_kind) = pair[0];
            let (next_offset, _, next_kind) = pair[1];
            if prev_end > next_offset {
                return Err(QsegError::OverlappingSections {
                    prev_kind,
                    prev_end,
                    next_kind,
                    next_offset,
                });
            }
        }

        Ok(Self {
            slice,
            source_path: None,
            header,
            trailer,
            footer,
            section_index,
            random_advised: AtomicBool::new(false),
            evict_on_drop: AtomicBool::new(false),
        })
    }

    /// Opens and validates an in-memory `.qseg` bundle without requiring callers to import
    /// `quorix_storage::MmapSlice`.
    pub fn open_bytes(bytes: impl Into<Arc<[u8]>>) -> Result<Self, QsegError> {
        Self::open_slice(MmapSlice::from_memory(bytes.into()))
    }

    /// Opens and validates an in-memory `.qseg` bundle that takes ownership of `bytes` without
    /// copying them.
    pub fn open_owned(bytes: Vec<u8>) -> Result<Self, QsegError> {
        Self::open_slice(MmapSlice::from_bytes(bytes))
    }

    /// Maps the file at `path` read-only (shared advisory lock) and opens it with
    /// [`Self::open_slice`]. Synchronous counterpart of [`Self::open_from_storage`].
    pub fn open_path_mmap(path: &Path) -> Result<Self, QsegError> {
        let slice = MmapSlice::map_read_only(path).map_err(QsegError::from_io_error)?;
        let mut reader = Self::open_slice(slice)?;
        if reader.slice.is_mmap() {
            reader.source_path = Some(path.to_path_buf());
        }
        Ok(reader)
    }

    /// Maps the file at `path` read-only with an initial OS [`ReadAdvice`] applied across the
    /// whole mapping before pages are faulted in.
    pub fn open_path_mmap_with_advice(path: &Path, advice: ReadAdvice) -> Result<Self, QsegError> {
        let slice =
            MmapSlice::map_read_only_with_advice(path, advice).map_err(QsegError::from_io_error)?;
        let mut reader = Self::open_slice(slice)?;
        if reader.slice.is_mmap() {
            reader.source_path = Some(path.to_path_buf());
            if advice == ReadAdvice::Random {
                reader.random_advised.store(true, Ordering::Release);
            }
        }
        Ok(reader)
    }

    /// Opens an independent read-only mapping advised for sequential scans (used by merges and
    /// full-file checksum verification so live search mappings keep their random-access flags).
    /// Returns `Ok(None)` for heap-backed/in-memory readers.
    pub fn open_sequential_view(&self) -> Result<Option<Self>, QsegError> {
        if !self.slice.is_mmap() {
            return Ok(None);
        }
        let Some(path) = self.source_path() else {
            return Ok(None);
        };
        Self::open_path_mmap_with_advice(path, ReadAdvice::Sequential).map(Some)
    }

    /// Marks this segment so clean page-cache pages of its backing file are dropped when the
    /// final `Arc<QsegReader>` reference is released (used when retiring segments after a merge).
    pub fn mark_evict_on_drop(&self) {
        self.evict_on_drop.store(true, Ordering::Release);
    }

    /// Applies page-access advice suitable for query execution across this `.qseg` mapping.
    ///
    /// Scattered sections (`Postings`, `PositionsOffsets`, `TermDictFst`, `IdPrimaryIndex`,
    /// `Norms`, and any mmap'd stored fields) get `Random` to suppress speculative readahead.
    /// `DocValues` and `BkdPoints` stay `Normal` so cold full-column scans get OS readahead
    /// instead of serial 4 KiB page faults. Because adjacent sections with identical advice share
    /// a VMA, this adds only 3-5 VMAs per `.qseg` (plus `.idtab`: ~4k-6k VMAs at 1,000 segments,
    /// well below the default `vm.max_map_count = 65,530`).
    pub fn advise_for_search(&self) {
        if !self.slice.is_mmap() {
            return;
        }
        let _ = self.slice.advise(ReadAdvice::Random);
        self.random_advised.store(true, Ordering::Release);
        for kind in [SectionKind::DocValues, SectionKind::BkdPoints] {
            if let Some(entry) = self.section_entry(kind)
                && let (Ok(offset), Ok(len)) =
                    (usize::try_from(entry.offset), usize::try_from(entry.len))
            {
                let _ = self.slice.advise_range(ReadAdvice::Normal, offset, len);
            }
        }
    }

    /// Maps `path` read-only via `io` and opens it with [`Self::open_slice`].
    pub async fn open_from_storage<S: StorageIo>(io: &S, path: &Path) -> Result<Self, QsegError> {
        let slice = io
            .mmap_read_only(path)
            .await
            .map_err(QsegError::from_io_error)?;
        let mut reader = Self::open_slice(slice)?;
        if reader.slice.is_mmap() {
            reader.source_path = Some(path.to_path_buf());
        }
        Ok(reader)
    }

    /// Returns the filesystem path of the mapped `.qseg` file, or `None` for in-memory readers.
    #[must_use]
    pub fn source_path(&self) -> Option<&Path> {
        self.source_path.as_deref()
    }

    /// Returns the validated 64-byte [`SegmentHeader`].
    #[must_use]
    pub const fn header(&self) -> &SegmentHeader {
        &self.header
    }

    /// Returns the validated 64-byte [`SegmentTrailer`].
    #[must_use]
    pub const fn trailer(&self) -> &SegmentTrailer {
        &self.trailer
    }

    /// Returns the decoded [`SegmentFooterProto`].
    #[must_use]
    pub const fn footer(&self) -> &SegmentFooterProto {
        &self.footer
    }

    /// Returns the total byte length of the underlying `.qseg` bundle.
    #[must_use]
    pub fn file_len(&self) -> u64 {
        self.slice.len() as u64
    }

    /// Returns the strongly typed [`SegmentUlid`] of this segment.
    #[must_use]
    pub const fn segment_ulid(&self) -> SegmentUlid {
        self.header.ulid()
    }

    /// Returns the total document count recorded in this segment.
    #[must_use]
    pub const fn doc_count(&self) -> u32 {
        self.header.doc_count
    }

    /// Returns `true` when backed by an OS memory mapping ([`MmapSlice::Mmap`]).
    #[must_use]
    pub fn is_mmap(&self) -> bool {
        self.slice.is_mmap()
    }

    /// Returns the footer directory entry for `kind`, if present.
    #[must_use]
    pub fn section_entry(&self, kind: SectionKind) -> Option<&SectionEntry> {
        let idx = self.section_index[kind as usize]?;
        Some(&self.footer.sections[idx])
    }

    /// Returns a zero-copy slice over the unpadded payload of `kind`, if present.
    #[must_use]
    pub fn section_bytes(&self, kind: SectionKind) -> Option<&[u8]> {
        let entry = self.section_entry(kind)?;
        let start = entry.offset as usize;
        let end = (entry.offset + entry.len) as usize;
        Some(&self.slice.as_slice()[start..end])
    }

    /// Verifies `SectionEntry.xxh3_64` for `kind` on demand and returns its zero-copy payload slice.
    pub fn verify_section(&self, kind: SectionKind) -> Result<&[u8], QsegError> {
        let entry = self
            .section_entry(kind)
            .ok_or(QsegError::SectionNotFound { kind })?;
        let start = entry.offset as usize;
        let end = (entry.offset + entry.len) as usize;
        let payload = &self.slice.as_slice()[start..end];
        let actual = xxh3_64(payload);
        if actual != entry.xxh3_64 {
            return Err(QsegError::SectionChecksumMismatch {
                kind,
                expected: entry.xxh3_64,
                actual,
            });
        }
        Ok(payload)
    }

    /// Verifies and decodes Section 0 ([`SectionKind::FieldInfos`]), returning `Ok(None)` if absent.
    pub fn read_field_infos(&self) -> Result<Option<FieldInfosProto>, QsegError> {
        if self.section_entry(SectionKind::FieldInfos).is_none() {
            return Ok(None);
        }
        let payload = self.verify_section(SectionKind::FieldInfos)?;
        decode_field_infos(payload).map(Some)
    }

    /// Recomputes and verifies the full-file `XXH3-128` digest over `0..EOF - 16`.
    pub fn verify_full_file_xxh3_128(&self) -> Result<u128, QsegError> {
        if self.random_advised.load(Ordering::Acquire)
            && let Ok(Some(seq)) = self.open_sequential_view()
        {
            return seq.verify_full_file_xxh3_128();
        }
        let bytes = self.slice.as_slice();
        let hash_end = bytes.len() - TRAILER_FILE_HASH_LEN;
        let mut hasher = Xxh3::new();
        hasher.update(&bytes[..hash_end]);
        let actual = hasher.digest128();
        if actual != self.trailer.file_xxh3_128 {
            return Err(QsegError::FileChecksumMismatch {
                expected: self.trailer.file_xxh3_128,
                actual,
            });
        }
        Ok(actual)
    }
}

/// Streams a `.qseg` file through a single pooled `AlignedBuf` to verify its trailing
/// `file_xxh3_128` digest over `0..EOF - 16` without mapping the entire file.
pub async fn verify_file_xxh3_128_streaming<F: RandomReadWrite>(
    file: &F,
    buf_pool: &Arc<AlignedBufPool>,
) -> Result<u128, QsegError> {
    let file_len = file.len().await.map_err(QsegError::from_io_error)?;
    if file_len < QSEG_MIN_BUNDLE_LEN || !file_len.is_multiple_of(QSEG_SECTION_ALIGN as u64) {
        return Err(QsegError::InvalidFileSize {
            actual_len: file_len,
        });
    }

    let hash_end = file_len - TRAILER_FILE_HASH_LEN as u64;
    let trailer_start = file_len - QSEG_TRAILER_LEN as u64;
    let mut trailer_bytes = [0u8; QSEG_TRAILER_LEN];
    let mut hasher = Xxh3::new();
    let mut buf = buf_pool.acquire(STREAM_CHUNK_BYTES);
    let mut offset = 0u64;

    while offset < file_len {
        let want = ((file_len - offset) as usize).min(buf.cap());
        buf.clear();
        let (res, returned) = file.read_at(offset, want, buf).await;
        buf = returned;
        let got = res.map_err(QsegError::from_io_error)?;
        if got == 0 {
            return Err(QsegError::Io {
                reason: format!("unexpected EOF scrubbing .qseg file at offset {offset}"),
            });
        }
        if got > want || got > buf.len() {
            return Err(QsegError::Io {
                reason: format!(
                    "invalid .qseg read length {got} (requested {want}, buf.len() {})",
                    buf.len()
                ),
            });
        }

        let chunk = &buf.as_slice()[..got];
        let chunk_end = offset + got as u64;

        if offset < hash_end {
            let hash_take = (hash_end - offset).min(got as u64) as usize;
            hasher.update(&chunk[..hash_take]);
        }

        let ov_start = offset.max(trailer_start);
        let ov_end = chunk_end.min(file_len);
        if ov_start < ov_end {
            let src_start = (ov_start - offset) as usize;
            let src_end = (ov_end - offset) as usize;
            let dst_start = (ov_start - trailer_start) as usize;
            let dst_end = (ov_end - trailer_start) as usize;
            trailer_bytes[dst_start..dst_end].copy_from_slice(&chunk[src_start..src_end]);
        }

        offset = chunk_end;
    }

    drop(buf);

    let trailer = SegmentTrailer::decode(&trailer_bytes)?;
    let actual = hasher.digest128();
    if actual != trailer.file_xxh3_128 {
        return Err(QsegError::FileChecksumMismatch {
            expected: trailer.file_xxh3_128,
            actual,
        });
    }
    Ok(actual)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qseg::writer::QsegWriter;

    #[test]
    fn reader_open_and_absent_section_behavior() {
        let ulid = SegmentUlid::from_bytes([0x5A; 16]);
        let (bytes, summary) = QsegWriter::new(ulid, 0)
            .expect("writer")
            .into_bytes()
            .expect("serialize empty");
        let reader = QsegReader::open_slice(MmapSlice::from_bytes(bytes)).expect("open empty");
        assert!(!reader.is_mmap());
        assert_eq!(reader.file_len(), QSEG_MIN_BUNDLE_LEN);
        assert_eq!(reader.segment_ulid(), ulid);
        assert_eq!(reader.doc_count(), 0);
        assert!(reader.section_entry(SectionKind::FieldInfos).is_none());
        assert!(reader.section_bytes(SectionKind::FieldInfos).is_none());
        assert_eq!(
            reader.verify_section(SectionKind::FieldInfos),
            Err(QsegError::SectionNotFound {
                kind: SectionKind::FieldInfos
            })
        );
        assert_eq!(reader.read_field_infos().expect("no field infos"), None);
        assert_eq!(
            reader.verify_full_file_xxh3_128().expect("file hash"),
            summary.file_xxh3_128
        );
    }
}
