//! Immutable `.qseg` v1.2 bundle writer.
//!
//! Supports zero-syscall in-memory serialization ([`QsegWriter::into_bytes`],
//! [`QsegWriter::to_bytes`]), sequential writes to any [`std::io::Write`]
//! ([`QsegWriter::write_to_writer`]) and streaming 4KB-aligned `AlignedBuf` writes through
//! [`StorageIo`] ([`QsegWriter::write_to_storage`]). All paths emit bit-for-bit identical output.

use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use quorix_common::SegmentUlid;
use quorix_storage::{
    AlignedBuf, AlignedBufPool, RandomReadWrite, SegmentFileRef, StorageIo, SyncMode,
};
use xxhash_rust::xxh3::{Xxh3, xxh3_64};

use crate::qseg::format::{
    CODEC_FLAG_NONE, MAX_QSEG_DOC_COUNT, MAX_QSEG_FOOTER_LEN, QSEG_HEADER_LEN, QSEG_SECTION_ALIGN,
    QSEG_TRAILER_LEN, QsegError, SectionKind, SegmentHeader, SegmentTrailer,
    TRAILER_HASH_PREFIX_LEN, qseg_filename,
};
use crate::qseg::proto::{
    FieldBm25Stats, FieldInfosProto, FieldMinMaxStats, IndexSortField, SectionEntry,
    SegmentFooterProto,
};

const STREAM_CHUNK_BYTES: usize = 64 * 1024;
/// Buffer size used when copying file-backed `.qseg` sections into the final bundle.
pub const SECTION_COPY_BUF_BYTES: usize = 256 * 1024;
const ZERO_PAGE: [u8; QSEG_SECTION_ALIGN] = [0u8; QSEG_SECTION_ALIGN];

/// Builds a deterministic sibling `*.tmp` path beside `seg_<ulid>.qseg`.
///
/// Every path produced here ends in `.tmp`, matching `quorix_storage::ORPHAN_TEMP_SUFFIX` so
/// startup crash recovery removes leftovers automatically.
#[must_use]
pub fn temp_section_path(dir: &Path, ulid: SegmentUlid, tag: &str) -> PathBuf {
    dir.join(format!("seg_{ulid}.qseg.{tag}.tmp"))
}

/// Removes a temporary spill file on drop unless disarmed (e.g. converted into a [`SectionFile`]).
#[derive(Debug)]
pub struct TempFileGuard {
    path: Option<PathBuf>,
}

impl TempFileGuard {
    /// Creates a guard that removes `path` when dropped.
    #[must_use]
    pub const fn new(path: PathBuf) -> Self {
        Self { path: Some(path) }
    }

    /// Borrows the guarded path.
    #[must_use]
    pub fn path(&self) -> &Path {
        self.path.as_deref().expect("temp file guard still armed")
    }

    /// Disarms the guard and returns the path without deleting the file.
    #[must_use]
    pub fn disarm(mut self) -> PathBuf {
        self.path.take().expect("temp file guard still armed")
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if let Some(path) = self.path.take() {
            let _ = std::fs::remove_file(path);
        }
    }
}

/// Temporary file backing one `.qseg` section until copied into the final `.qseg.tmp` bundle.
///
/// Automatically deletes the file on drop (including after errors or unwinding).
#[derive(Debug)]
pub struct SectionFile {
    guard: TempFileGuard,
    len: u64,
    xxh3_64: Option<u64>,
}

impl SectionFile {
    /// Wraps an already-flushed temporary section file of `len` bytes.
    ///
    /// Pass `xxh3_64 = Some(hash)` when the hash was computed during writing; otherwise
    /// [`QsegWriter`] hashes the section while copying it into the bundle (still one pass).
    #[must_use]
    pub const fn new(guard: TempFileGuard, len: u64, xxh3_64: Option<u64>) -> Self {
        Self {
            guard,
            len,
            xxh3_64,
        }
    }

    /// Borrows the temporary file path.
    #[must_use]
    pub fn path(&self) -> &Path {
        self.guard.path()
    }

    /// Byte length of the section payload.
    #[must_use]
    pub const fn len(&self) -> u64 {
        self.len
    }

    /// Returns `true` if the section file is empty.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }
}

/// One contiguous slice of a multi-part `.qseg` section payload.
#[derive(Debug)]
pub enum SectionPart {
    /// Small in-memory prefix or suffix (such as a section header, directory, or dictionary).
    Memory(Vec<u8>),
    /// File-backed body streamed directly into the bundle and unlinked on drop.
    File(SectionFile),
}

impl SectionPart {
    const fn len(&self) -> u64 {
        match self {
            Self::Memory(bytes) => bytes.len() as u64,
            Self::File(file) => file.len,
        }
    }
}

#[derive(Debug)]
enum SectionPayload {
    Memory(Vec<u8>),
    File(SectionFile),
    Parts(Vec<SectionPart>),
}

impl SectionPayload {
    fn len(&self) -> u64 {
        match self {
            Self::Memory(bytes) => bytes.len() as u64,
            Self::File(file) => file.len,
            Self::Parts(parts) => parts.iter().map(SectionPart::len).sum(),
        }
    }
}

#[derive(Debug)]
struct DirectPrefix {
    kind: SectionKind,
    file: SectionFile,
    base_offset: u64,
}

/// Summary metadata returned after serializing or persisting a `.qseg` v1.2 bundle.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QsegWriteSummary {
    /// Destination path passed to [`QsegWriter::write_to_storage`], or empty for in-memory writes.
    pub path: PathBuf,
    /// Total 4KB-aligned byte length of the generated `.qseg` bundle.
    pub file_len: u64,
    /// 128-bit big-endian segment ULID stored in the header and footer.
    pub segment_ulid: SegmentUlid,
    /// Total document count stored in the segment (`<= i32::MAX`).
    pub doc_count: u32,
    /// Number of sections written into the bundle.
    pub section_count: u16,
    /// Full-file `XXH3-128` digest computed over `0..EOF - 16`.
    pub file_xxh3_128: u128,
    /// Byte offset where the Protobuf `SegmentFooterProto` starts.
    pub footer_offset: u64,
    /// Unpadded byte length of the encoded `SegmentFooterProto`.
    pub footer_len: u32,
}

impl QsegWriteSummary {
    /// Builds a [`SegmentFileRef`] suitable for `commit_<gen>.qmeta` assuming no deleted docs yet.
    #[must_use]
    pub fn to_segment_file_ref(&self) -> SegmentFileRef {
        self.build_segment_file_ref(self.doc_count)
    }

    /// Builds a [`SegmentFileRef`] with an explicit `live_doc_count` (`<= doc_count`).
    pub fn to_segment_file_ref_with_live_docs(
        &self,
        live_doc_count: u32,
    ) -> Result<SegmentFileRef, QsegError> {
        if live_doc_count > self.doc_count {
            return Err(QsegError::InvalidArgument {
                reason: format!(
                    "live_doc_count ({live_doc_count}) exceeds doc_count ({})",
                    self.doc_count
                ),
            });
        }
        Ok(self.build_segment_file_ref(live_doc_count))
    }

    fn build_segment_file_ref(&self, live_doc_count: u32) -> SegmentFileRef {
        let filename = self
            .path
            .file_name()
            .and_then(|n| n.to_str())
            .filter(|n| !n.is_empty())
            .map_or_else(|| qseg_filename(self.segment_ulid), str::to_owned);
        SegmentFileRef::new(
            self.segment_ulid,
            filename,
            self.doc_count,
            live_doc_count,
            self.file_len,
        )
        .with_qseg_file_xxh3_128(self.file_xxh3_128.to_le_bytes())
    }
}

struct BundleMeta {
    footer_bytes: Vec<u8>,
    footer_offset: u64,
    footer_len: u32,
    trailer_offset: u64,
    trailer_prefix: [u8; TRAILER_HASH_PREFIX_LEN],
    file_len: u64,
    section_count: u16,
}

#[derive(Debug, Default)]
struct QsegFooterFields {
    index_sort_spec: Vec<IndexSortField>,
    field_stats: Vec<FieldBm25Stats>,
    min_max_stats: Vec<FieldMinMaxStats>,
    valid_completion_companions: Vec<u32>,
}

/// Builder that emits 4KB-aligned immutable `.qseg` v1.2 segment bundles.
#[derive(Debug)]
pub struct QsegWriter {
    segment_ulid: SegmentUlid,
    doc_count: u32,
    codec_flags: u16,
    sections: Vec<(SectionKind, SectionPayload)>,
    direct_prefix: Option<DirectPrefix>,
    seen_sections: [bool; SectionKind::COUNT],
    footer_fields: Box<QsegFooterFields>,
}

impl QsegWriter {
    /// Creates a new `.qseg` writer enforcing `doc_count <= i32::MAX`.
    pub fn new(segment_ulid: SegmentUlid, doc_count: u32) -> Result<Self, QsegError> {
        if doc_count > MAX_QSEG_DOC_COUNT {
            return Err(QsegError::DocCountExceedsLimit { doc_count });
        }
        Ok(Self {
            segment_ulid,
            doc_count,
            codec_flags: CODEC_FLAG_NONE,
            sections: Vec::new(),
            direct_prefix: None,
            seen_sections: [false; SectionKind::COUNT],
            footer_fields: Box::default(),
        })
    }

    /// Returns the ULID this bundle is written under.
    #[must_use]
    pub const fn segment_ulid(&self) -> SegmentUlid {
        self.segment_ulid
    }

    /// Sets the `codec_flags` bitfield written into [`SegmentHeader`].
    #[must_use]
    pub const fn with_codec_flags(mut self, codec_flags: u16) -> Self {
        self.codec_flags = codec_flags;
        self
    }

    /// Replaces the `codec_flags` bitfield written into [`SegmentHeader`].
    pub fn set_codec_flags(&mut self, codec_flags: u16) -> &mut Self {
        self.codec_flags = codec_flags;
        self
    }

    /// Appends a section payload, rejecting duplicate [`SectionKind`] entries.
    pub fn add_section(
        &mut self,
        kind: SectionKind,
        payload: impl Into<Vec<u8>>,
    ) -> Result<&mut Self, QsegError> {
        let slot = &mut self.seen_sections[kind as usize];
        if *slot {
            return Err(QsegError::DuplicateSection { kind });
        }
        *slot = true;
        self.sections
            .push((kind, SectionPayload::Memory(payload.into())));
        Ok(self)
    }

    /// Appends a file-backed section payload that is streamed into the bundle and deleted on
    /// completion (or drop), rejecting duplicate [`SectionKind`] entries.
    pub fn add_section_file(
        &mut self,
        kind: SectionKind,
        file: SectionFile,
    ) -> Result<&mut Self, QsegError> {
        let slot = &mut self.seen_sections[kind as usize];
        if *slot {
            return Err(QsegError::DuplicateSection { kind });
        }
        *slot = true;
        self.sections.push((kind, SectionPayload::File(file)));
        Ok(self)
    }

    /// Appends a multi-part section payload whose parts are concatenated in order without
    /// materializing an intermediate combined section file.
    pub fn add_section_parts(
        &mut self,
        kind: SectionKind,
        parts: Vec<SectionPart>,
    ) -> Result<&mut Self, QsegError> {
        let slot = &mut self.seen_sections[kind as usize];
        if *slot {
            return Err(QsegError::DuplicateSection { kind });
        }
        *slot = true;
        self.sections.push((kind, SectionPayload::Parts(parts)));
        Ok(self)
    }

    /// Registers a section already written inside a `.qseg.tmp` file starting at `base_offset`.
    ///
    /// When finalized via [`Self::write_in_place_to_path`] on that exact path at
    /// [`QSEG_SECTION_ALIGN`], the payload is hashed and left in place with zero extra writes.
    pub fn set_direct_prefix(
        &mut self,
        kind: SectionKind,
        file: SectionFile,
        base_offset: u64,
    ) -> Result<&mut Self, QsegError> {
        if self.direct_prefix.is_some() {
            return Err(QsegError::InvalidArgument {
                reason: "direct prefix section already registered".to_owned(),
            });
        }
        let slot = &mut self.seen_sections[kind as usize];
        if *slot {
            return Err(QsegError::DuplicateSection { kind });
        }
        *slot = true;
        self.direct_prefix = Some(DirectPrefix {
            kind,
            file,
            base_offset,
        });
        Ok(self)
    }

    /// Returns `true` when this writer holds a direct-prefix section already written at offset
    /// [`QSEG_SECTION_ALIGN`] inside `path`.
    #[must_use]
    pub fn direct_prefix_matches_path(&self, path: &Path) -> bool {
        self.direct_prefix.as_ref().is_some_and(|prefix| {
            prefix.base_offset == QSEG_SECTION_ALIGN as u64 && prefix.file.path() == path
        })
    }

    /// Appends every section of `other` after the sections already present, in `other`'s order.
    ///
    /// Only sections are taken; `other`'s codec flags, sort spec and footer statistics are
    /// ignored. Rejects a [`SectionKind`] that is already present, leaving `self` unchanged.
    pub fn append_sections_from(&mut self, other: Self) -> Result<&mut Self, QsegError> {
        if let Some(prefix) = &other.direct_prefix {
            if self.direct_prefix.is_some() {
                return Err(QsegError::InvalidArgument {
                    reason: "cannot combine two direct prefix sections".to_owned(),
                });
            }
            if self.seen_sections[prefix.kind as usize] {
                return Err(QsegError::DuplicateSection { kind: prefix.kind });
            }
        }
        if let Some((kind, _)) = other
            .sections
            .iter()
            .find(|(kind, _)| self.seen_sections[*kind as usize])
        {
            return Err(QsegError::DuplicateSection { kind: *kind });
        }
        if let Some(prefix) = other.direct_prefix {
            self.seen_sections[prefix.kind as usize] = true;
            self.direct_prefix = Some(prefix);
        }
        for (kind, payload) in other.sections {
            self.seen_sections[kind as usize] = true;
            self.sections.push((kind, payload));
        }
        for fid in other.footer_fields.valid_completion_companions {
            self.add_valid_completion_companion(fid);
        }
        Ok(self)
    }

    /// Marks `field_id` as a complete, maintained `<field>._index_completion` companion field in
    /// the segment footer.
    pub fn add_valid_completion_companion(&mut self, field_id: u32) -> &mut Self {
        let list = &mut self.footer_fields.valid_completion_companions;
        if !list.contains(&field_id) {
            list.push(field_id);
        }
        self
    }

    /// Encodes and appends Section 0 ([`SectionKind::FieldInfos`]).
    pub fn add_field_infos(
        &mut self,
        field_infos: &FieldInfosProto,
    ) -> Result<&mut Self, QsegError> {
        self.add_section(
            SectionKind::FieldInfos,
            field_infos.encode_section_payload(),
        )
    }

    /// Replaces the footer `index_sort_spec`.
    pub fn set_index_sort_spec(&mut self, spec: Vec<IndexSortField>) -> &mut Self {
        self.footer_fields.index_sort_spec = spec;
        self
    }

    /// Appends an entry to the footer `index_sort_spec`.
    pub fn add_index_sort_field(&mut self, field: IndexSortField) -> &mut Self {
        self.footer_fields.index_sort_spec.push(field);
        self
    }

    /// Replaces the footer BM25 `field_stats`.
    pub fn set_field_stats(&mut self, stats: Vec<FieldBm25Stats>) -> &mut Self {
        self.footer_fields.field_stats = stats;
        self
    }

    /// Appends a field entry to the footer BM25 `field_stats`.
    pub fn add_field_stats(&mut self, stat: FieldBm25Stats) -> &mut Self {
        self.footer_fields.field_stats.push(stat);
        self
    }

    /// Replaces the footer `min_max_stats`.
    pub fn set_min_max_stats(&mut self, stats: Vec<FieldMinMaxStats>) -> &mut Self {
        self.footer_fields.min_max_stats = stats;
        self
    }

    /// Appends a field entry to the footer `min_max_stats`.
    pub fn add_min_max_stats(&mut self, stat: FieldMinMaxStats) -> &mut Self {
        self.footer_fields.min_max_stats.push(stat);
        self
    }

    /// Serializes this bundle into an owned `Vec<u8>`.
    pub fn to_bytes(&self) -> Result<(Vec<u8>, QsegWriteSummary), QsegError> {
        let total_sections = self.sections.len() + usize::from(self.direct_prefix.is_some());
        let section_count =
            u16::try_from(total_sections).map_err(|_| QsegError::LayoutOverflow {
                reason: "section count exceeds u16::MAX",
            })?;
        let header = SegmentHeader::new(
            self.segment_ulid,
            self.doc_count,
            section_count,
            self.codec_flags,
        )?;
        let header_bytes = header.to_le_bytes();

        let align = QSEG_SECTION_ALIGN as u64;
        let mut cursor = align;
        let mut section_entries = Vec::with_capacity(total_sections);
        let mut total_hint = QSEG_SECTION_ALIGN;
        if let Some(prefix) = &self.direct_prefix {
            let padded = prefix.file.len.checked_next_multiple_of(align).ok_or(
                QsegError::LayoutOverflow {
                    reason: "section padding overflow",
                },
            )?;
            total_hint = total_hint.saturating_add(usize::try_from(padded).unwrap_or(0));
        }
        for (_, payload) in &self.sections {
            let padded =
                payload
                    .len()
                    .checked_next_multiple_of(align)
                    .ok_or(QsegError::LayoutOverflow {
                        reason: "section padding overflow",
                    })?;
            total_hint = total_hint.saturating_add(usize::try_from(padded).unwrap_or(0));
        }
        let mut out = Vec::with_capacity(total_hint.saturating_add(QSEG_SECTION_ALIGN));
        let mut sink = HashingSink {
            out: &mut out,
            hasher: Xxh3::new(),
        };
        sink.write_hashed(&header_bytes)?;
        sink.write_zeroes_hashed((QSEG_SECTION_ALIGN - QSEG_HEADER_LEN) as u64)?;

        let mut copy_buf: Vec<u8> = Vec::new();
        if let Some(prefix) = &self.direct_prefix {
            if copy_buf.is_empty() {
                copy_buf.resize(SECTION_COPY_BUF_BYTES, 0);
            }
            let (len, section_hash) =
                copy_file_slice_hashed(&prefix.file, prefix.base_offset, &mut copy_buf, &mut sink)?;
            push_section_entry(
                prefix.kind,
                len,
                section_hash,
                align,
                &mut cursor,
                &mut section_entries,
                &mut sink,
            )?;
        }
        for (kind, payload) in &self.sections {
            let (len, section_hash) = match payload {
                SectionPayload::Memory(bytes) => {
                    let hash = xxh3_64(bytes);
                    sink.write_hashed(bytes)?;
                    (bytes.len() as u64, hash)
                }
                SectionPayload::File(file) => {
                    if copy_buf.is_empty() {
                        copy_buf.resize(SECTION_COPY_BUF_BYTES, 0);
                    }
                    copy_file_slice_hashed(file, 0, &mut copy_buf, &mut sink)?
                }
                SectionPayload::Parts(parts) => {
                    if copy_buf.is_empty() {
                        copy_buf.resize(SECTION_COPY_BUF_BYTES, 0);
                    }
                    copy_parts_hashed(parts, &mut copy_buf, &mut sink)?
                }
            };
            push_section_entry(
                *kind,
                len,
                section_hash,
                align,
                &mut cursor,
                &mut section_entries,
                &mut sink,
            )?;
        }

        let meta = self.finalize_bundle_meta(section_count, section_entries, cursor)?;
        sink.write_hashed(&meta.footer_bytes)?;
        cursor += meta.footer_bytes.len() as u64;
        sink.write_zeroes_hashed(meta.trailer_offset - cursor)?;
        sink.write_hashed(&meta.trailer_prefix)?;
        let file_xxh3_128 = sink.hasher.digest128();
        sink.out
            .write_all(&file_xxh3_128.to_le_bytes())
            .map_err(io_error)?;

        let summary = self.build_summary(PathBuf::new(), &meta, file_xxh3_128);
        Ok((out, summary))
    }

    /// Consumes this writer and serializes the bundle into one owned `Vec<u8>` of exactly the
    /// bundle length. Each section payload is released (and file-backed temp files deleted) as
    /// soon as it has been copied.
    pub fn into_bytes(self) -> Result<(Vec<u8>, QsegWriteSummary), QsegError> {
        let align = QSEG_SECTION_ALIGN as u64;
        let mut total_hint = QSEG_SECTION_ALIGN;
        if let Some(prefix) = &self.direct_prefix {
            let padded = prefix.file.len.checked_next_multiple_of(align).ok_or(
                QsegError::LayoutOverflow {
                    reason: "section padding overflow",
                },
            )?;
            total_hint = total_hint.saturating_add(usize::try_from(padded).unwrap_or(0));
        }
        for (_, payload) in &self.sections {
            let padded =
                payload
                    .len()
                    .checked_next_multiple_of(align)
                    .ok_or(QsegError::LayoutOverflow {
                        reason: "section padding overflow",
                    })?;
            total_hint = total_hint.saturating_add(usize::try_from(padded).unwrap_or(0));
        }
        let mut out = Vec::with_capacity(total_hint.saturating_add(QSEG_SECTION_ALIGN));
        let summary = self.write_prepared(&mut out)?;
        Ok((out, summary))
    }

    /// Consumes this writer and streams the bundle sequentially to `out`, releasing each
    /// section payload (and deleting each temporary section file) as soon as it has been written.
    ///
    /// The bytes are identical to [`Self::into_bytes`]. Section `XXH3-64` and whole-file
    /// `XXH3-128` digests are computed in one pass while writing. The caller owns durability:
    /// flush `out`, `fsync` the file, rename it into place and `fsync` the directory.
    pub fn write_to_writer<W: std::io::Write>(
        self,
        out: &mut W,
    ) -> Result<QsegWriteSummary, QsegError> {
        self.write_prepared(out)
    }

    /// Completes a `.qseg.tmp` file that already holds the registered direct-prefix section at
    /// offset [`QSEG_SECTION_ALIGN`], avoiding any rewrite of that section.
    ///
    /// Writes the header at offset 0, reads the direct-prefix section once sequentially to compute
    /// both its `XXH3-64` digest and its contribution to `file_xxh3_128`, streams the remaining
    /// sections (unlinking each temp file as soon as copied), writes the footer and trailer, calls
    /// `sync_data()`, and disarms the direct-prefix [`TempFileGuard`] only after success.
    pub fn write_in_place_to_path(
        mut self,
        path: &Path,
        buf_capacity: usize,
    ) -> Result<QsegWriteSummary, QsegError> {
        let Some(prefix) = self.direct_prefix.take() else {
            return Err(QsegError::InvalidArgument {
                reason: "write_in_place_to_path requires a direct prefix section".to_owned(),
            });
        };
        if prefix.base_offset != QSEG_SECTION_ALIGN as u64 || prefix.file.path() != path {
            return Err(QsegError::InvalidArgument {
                reason: format!(
                    "direct prefix {}@offset {} does not match {}@{}",
                    prefix.file.path().display(),
                    prefix.base_offset,
                    path.display(),
                    QSEG_SECTION_ALIGN
                ),
            });
        }

        let sections = std::mem::take(&mut self.sections);
        let total_sections = sections.len() + 1;
        let section_count =
            u16::try_from(total_sections).map_err(|_| QsegError::LayoutOverflow {
                reason: "section count exceeds u16::MAX",
            })?;
        let header = SegmentHeader::new(
            self.segment_ulid,
            self.doc_count,
            section_count,
            self.codec_flags,
        )?;
        let header_bytes = header.to_le_bytes();

        let mut file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(path)
            .map_err(io_error)?;

        let mut file_hasher = Xxh3::new();
        let mut header_page = [0u8; QSEG_SECTION_ALIGN];
        header_page[..QSEG_HEADER_LEN].copy_from_slice(&header_bytes);
        file.seek(SeekFrom::Start(0)).map_err(io_error)?;
        file.write_all(&header_page).map_err(io_error)?;
        file_hasher.update(&header_page);

        let mut copy_buf = vec![0u8; SECTION_COPY_BUF_BYTES];
        let mut prefix_hasher = Xxh3::new();
        let mut remaining = prefix.file.len;
        while remaining > 0 {
            let take = (copy_buf.len() as u64).min(remaining) as usize;
            let n = file.read(&mut copy_buf[..take]).map_err(io_error)?;
            if n == 0 {
                return Err(QsegError::Io {
                    reason: format!(
                        "direct prefix {} truncated: expected {} bytes, {} remaining",
                        path.display(),
                        prefix.file.len,
                        remaining
                    ),
                });
            }
            prefix_hasher.update(&copy_buf[..n]);
            file_hasher.update(&copy_buf[..n]);
            remaining -= n as u64;
        }
        let prefix_hash = prefix_hasher.digest();

        // Position at the exact end of the direct-prefix payload before wrapping in BufWriter.
        let align = QSEG_SECTION_ALIGN as u64;
        file.seek(SeekFrom::Start(align + prefix.file.len))
            .map_err(io_error)?;
        let mut out = std::io::BufWriter::with_capacity(buf_capacity, file);
        let mut sink = HashingSink {
            out: &mut out,
            hasher: file_hasher,
        };
        let mut cursor = align;
        let mut section_entries = Vec::with_capacity(total_sections);
        push_section_entry(
            prefix.kind,
            prefix.file.len,
            prefix_hash,
            align,
            &mut cursor,
            &mut section_entries,
            &mut sink,
        )?;
        Self::write_remaining_sections(
            sections,
            align,
            &mut cursor,
            &mut section_entries,
            &mut copy_buf,
            &mut sink,
        )?;

        let meta = self.finalize_bundle_meta(section_count, section_entries, cursor)?;
        sink.write_hashed(&meta.footer_bytes)?;
        cursor += meta.footer_bytes.len() as u64;
        sink.write_zeroes_hashed(meta.trailer_offset - cursor)?;
        sink.write_hashed(&meta.trailer_prefix)?;
        let file_xxh3_128 = sink.hasher.digest128();
        sink.out
            .write_all(&file_xxh3_128.to_le_bytes())
            .map_err(io_error)?;

        let file = out.into_inner().map_err(|err| io_error(err.into_error()))?;
        quorix_common::durability::sync_data(&file).map_err(io_error)?;
        drop(file);
        // Caller renames `path` into its final `.qseg` name right after this succeeds.
        let _ = prefix.file.guard.disarm();
        Ok(self.build_summary(PathBuf::new(), &meta, file_xxh3_128))
    }

    fn write_prepared<W: std::io::Write>(
        mut self,
        out: &mut W,
    ) -> Result<QsegWriteSummary, QsegError> {
        let direct_prefix = self.direct_prefix.take();
        let sections = std::mem::take(&mut self.sections);
        let total_sections = sections.len() + usize::from(direct_prefix.is_some());
        let section_count =
            u16::try_from(total_sections).map_err(|_| QsegError::LayoutOverflow {
                reason: "section count exceeds u16::MAX",
            })?;
        let header = SegmentHeader::new(
            self.segment_ulid,
            self.doc_count,
            section_count,
            self.codec_flags,
        )?;
        let header_bytes = header.to_le_bytes();

        let mut sink = HashingSink {
            out,
            hasher: Xxh3::new(),
        };

        // Offset 0..64: header; 64..4096: zero padding.
        sink.write_hashed(&header_bytes)?;
        sink.write_zeroes_hashed((QSEG_SECTION_ALIGN - QSEG_HEADER_LEN) as u64)?;

        // Offset 4096..footer_offset: 4KB-aligned sections with zero padding.
        let align = QSEG_SECTION_ALIGN as u64;
        let mut cursor = align;
        let mut section_entries = Vec::with_capacity(total_sections);
        let mut copy_buf: Vec<u8> = Vec::new();
        if let Some(prefix) = direct_prefix {
            if copy_buf.is_empty() {
                copy_buf.resize(SECTION_COPY_BUF_BYTES, 0);
            }
            let (len, section_hash) =
                copy_file_slice_hashed(&prefix.file, prefix.base_offset, &mut copy_buf, &mut sink)?;
            let kind = prefix.kind;
            drop(prefix);
            push_section_entry(
                kind,
                len,
                section_hash,
                align,
                &mut cursor,
                &mut section_entries,
                &mut sink,
            )?;
        }
        Self::write_remaining_sections(
            sections,
            align,
            &mut cursor,
            &mut section_entries,
            &mut copy_buf,
            &mut sink,
        )?;

        let meta = self.finalize_bundle_meta(section_count, section_entries, cursor)?;

        // Footer payload + zero padding up to trailer_offset.
        sink.write_hashed(&meta.footer_bytes)?;
        cursor += meta.footer_bytes.len() as u64;
        sink.write_zeroes_hashed(meta.trailer_offset - cursor)?;

        // Trailer prefix [0..48] (hashed), then file_xxh3_128 [48..64] (unhashed).
        sink.write_hashed(&meta.trailer_prefix)?;
        let file_xxh3_128 = sink.hasher.digest128();
        sink.out
            .write_all(&file_xxh3_128.to_le_bytes())
            .map_err(io_error)?;

        Ok(self.build_summary(PathBuf::new(), &meta, file_xxh3_128))
    }

    fn write_remaining_sections<W: std::io::Write>(
        sections: Vec<(SectionKind, SectionPayload)>,
        align: u64,
        cursor: &mut u64,
        section_entries: &mut Vec<SectionEntry>,
        copy_buf: &mut Vec<u8>,
        sink: &mut HashingSink<'_, W>,
    ) -> Result<(), QsegError> {
        for (kind, payload) in sections {
            let (len, section_hash) = match payload {
                SectionPayload::Memory(bytes) => {
                    let hash = xxh3_64(&bytes);
                    sink.write_hashed(&bytes)?;
                    let len = bytes.len() as u64;
                    drop(bytes);
                    (len, hash)
                }
                SectionPayload::File(file) => {
                    if copy_buf.is_empty() {
                        copy_buf.resize(SECTION_COPY_BUF_BYTES, 0);
                    }
                    let res = copy_file_slice_hashed(&file, 0, copy_buf, sink)?;
                    // Explicitly unlink the section temp file before moving to the next section.
                    drop(file);
                    res
                }
                SectionPayload::Parts(parts) => {
                    if copy_buf.is_empty() {
                        copy_buf.resize(SECTION_COPY_BUF_BYTES, 0);
                    }
                    let mut section_hasher = Xxh3::new();
                    let mut len = 0u64;
                    for part in parts {
                        match part {
                            SectionPart::Memory(bytes) => {
                                section_hasher.update(&bytes);
                                sink.write_hashed(&bytes)?;
                                len = len.checked_add(bytes.len() as u64).ok_or(
                                    QsegError::LayoutOverflow {
                                        reason: "section length overflow",
                                    },
                                )?;
                            }
                            SectionPart::File(file) => {
                                let copied = copy_raw_file_part(
                                    &file,
                                    0,
                                    copy_buf,
                                    &mut section_hasher,
                                    sink,
                                )?;
                                drop(file);
                                len = len.checked_add(copied).ok_or(QsegError::LayoutOverflow {
                                    reason: "section length overflow",
                                })?;
                            }
                        }
                    }
                    (len, section_hasher.digest())
                }
            };
            push_section_entry(
                kind,
                len,
                section_hash,
                align,
                cursor,
                section_entries,
                sink,
            )?;
        }
        Ok(())
    }

    /// Streams the `.qseg` bundle sequentially to `path` via pooled 4KB-aligned `AlignedBuf`
    /// chunks and calls `fsync()` before returning.
    pub async fn write_to_storage<S: StorageIo>(
        &self,
        io: &S,
        buf_pool: &Arc<AlignedBufPool>,
        path: &Path,
    ) -> Result<QsegWriteSummary, QsegError> {
        let total_sections = self.sections.len() + usize::from(self.direct_prefix.is_some());
        let section_count =
            u16::try_from(total_sections).map_err(|_| QsegError::LayoutOverflow {
                reason: "section count exceeds u16::MAX",
            })?;
        let header = SegmentHeader::new(
            self.segment_ulid,
            self.doc_count,
            section_count,
            self.codec_flags,
        )?;
        let header_bytes = header.to_le_bytes();

        let file = io
            .open_buffered(path, quorix_storage::OpenFlags::create_truncate())
            .await
            .map_err(QsegError::from_io_error)?;

        let mut writer = StreamingFileWriter::new(&file, buf_pool);

        // Offset 0..64: header; 64..4096: zero padding.
        writer.write_hashed(&header_bytes).await?;
        let header_pad = (QSEG_SECTION_ALIGN - QSEG_HEADER_LEN) as u64;
        writer.write_zeroes_hashed(header_pad).await?;

        // Offset 4096..footer_offset: 4KB-aligned sections with zero padding.
        let align = QSEG_SECTION_ALIGN as u64;
        let mut cursor = align;
        let mut section_entries = Vec::with_capacity(total_sections);
        let mut copy_buf: Vec<u8> = Vec::new();
        if let Some(prefix) = &self.direct_prefix {
            if copy_buf.is_empty() {
                copy_buf.resize(SECTION_COPY_BUF_BYTES, 0);
            }
            let (len, section_hash) = stream_file_slice_hashed(
                &prefix.file,
                prefix.base_offset,
                &mut copy_buf,
                &mut writer,
            )
            .await?;
            section_entries.push(SectionEntry {
                kind: prefix.kind.as_u32(),
                offset: cursor,
                len,
                xxh3_64: section_hash,
            });
            if len > 0 {
                let padded_len =
                    len.checked_next_multiple_of(align)
                        .ok_or(QsegError::LayoutOverflow {
                            reason: "section padding overflow",
                        })?;
                writer.write_zeroes_hashed(padded_len - len).await?;
                cursor = cursor
                    .checked_add(padded_len)
                    .ok_or(QsegError::LayoutOverflow {
                        reason: "segment offset overflow",
                    })?;
            }
        }
        for (kind, payload) in &self.sections {
            let (len, section_hash) = match payload {
                SectionPayload::Memory(bytes) => {
                    let hash = xxh3_64(bytes);
                    writer.write_hashed(bytes).await?;
                    (bytes.len() as u64, hash)
                }
                SectionPayload::File(sec_file) => {
                    if copy_buf.is_empty() {
                        copy_buf.resize(SECTION_COPY_BUF_BYTES, 0);
                    }
                    stream_file_slice_hashed(sec_file, 0, &mut copy_buf, &mut writer).await?
                }
                SectionPayload::Parts(parts) => {
                    if copy_buf.is_empty() {
                        copy_buf.resize(SECTION_COPY_BUF_BYTES, 0);
                    }
                    let mut section_hasher = Xxh3::new();
                    let mut len = 0u64;
                    for part in parts {
                        match part {
                            SectionPart::Memory(bytes) => {
                                section_hasher.update(bytes);
                                writer.write_hashed(bytes).await?;
                                len = len.checked_add(bytes.len() as u64).ok_or(
                                    QsegError::LayoutOverflow {
                                        reason: "section length overflow",
                                    },
                                )?;
                            }
                            SectionPart::File(sec_file) => {
                                let copied = stream_raw_file_part(
                                    sec_file,
                                    0,
                                    &mut copy_buf,
                                    &mut section_hasher,
                                    &mut writer,
                                )
                                .await?;
                                len = len.checked_add(copied).ok_or(QsegError::LayoutOverflow {
                                    reason: "section length overflow",
                                })?;
                            }
                        }
                    }
                    (len, section_hasher.digest())
                }
            };
            section_entries.push(SectionEntry {
                kind: kind.as_u32(),
                offset: cursor,
                len,
                xxh3_64: section_hash,
            });
            if len > 0 {
                let padded_len =
                    len.checked_next_multiple_of(align)
                        .ok_or(QsegError::LayoutOverflow {
                            reason: "section padding overflow",
                        })?;
                writer.write_zeroes_hashed(padded_len - len).await?;
                cursor = cursor
                    .checked_add(padded_len)
                    .ok_or(QsegError::LayoutOverflow {
                        reason: "segment offset overflow",
                    })?;
            }
        }

        let meta = self.finalize_bundle_meta(section_count, section_entries, cursor)?;

        // Footer payload + zero padding up to trailer_offset.
        writer.write_hashed(&meta.footer_bytes).await?;
        cursor += meta.footer_bytes.len() as u64;
        let footer_pad = meta.trailer_offset - cursor;
        writer.write_zeroes_hashed(footer_pad).await?;

        // Trailer prefix [0..48] (hashed), then file_xxh3_128 [48..64] (unhashed).
        writer.write_hashed(&meta.trailer_prefix).await?;
        let file_xxh3_128 = writer.finish_with_digest(meta.file_len).await?;

        file.fsync().await.map_err(QsegError::from_io_error)?;

        Ok(self.build_summary(path.to_path_buf(), &meta, file_xxh3_128))
    }

    fn finalize_bundle_meta(
        &self,
        section_count: u16,
        section_entries: Vec<SectionEntry>,
        footer_offset: u64,
    ) -> Result<BundleMeta, QsegError> {
        let align = QSEG_SECTION_ALIGN as u64;
        let footer = SegmentFooterProto {
            sections: section_entries,
            index_sort_spec: self.footer_fields.index_sort_spec.clone(),
            field_stats: self.footer_fields.field_stats.clone(),
            min_max_stats: self.footer_fields.min_max_stats.clone(),
            segment_ulid: self.segment_ulid.to_bytes().to_vec(),
            doc_count: self.doc_count,
            valid_completion_companions: self.footer_fields.valid_completion_companions.clone(),
        };
        let footer_bytes = footer.encode_payload();
        if footer_bytes.len() > MAX_QSEG_FOOTER_LEN as usize {
            return Err(QsegError::FooterTooLarge {
                len: footer_bytes.len(),
                max_len: MAX_QSEG_FOOTER_LEN,
            });
        }
        let footer_len =
            u32::try_from(footer_bytes.len()).map_err(|_| QsegError::FooterTooLarge {
                len: footer_bytes.len(),
                max_len: MAX_QSEG_FOOTER_LEN,
            })?;
        let footer_xxh3_64 = xxh3_64(&footer_bytes);

        let min_end = footer_offset
            .checked_add(u64::from(footer_len))
            .and_then(|end| end.checked_add(QSEG_TRAILER_LEN as u64))
            .ok_or(QsegError::LayoutOverflow {
                reason: "footer/trailer end offset overflow",
            })?;
        let file_len =
            min_end
                .checked_next_multiple_of(align)
                .ok_or(QsegError::LayoutOverflow {
                    reason: "aligned file length overflow",
                })?;
        let trailer_offset = file_len - QSEG_TRAILER_LEN as u64;
        let trailer_prefix =
            SegmentTrailer::prefix_le_bytes(footer_offset, footer_len, footer_xxh3_64);

        Ok(BundleMeta {
            footer_bytes,
            footer_offset,
            footer_len,
            trailer_offset,
            trailer_prefix,
            file_len,
            section_count,
        })
    }

    fn build_summary(
        &self,
        path: PathBuf,
        meta: &BundleMeta,
        file_xxh3_128: u128,
    ) -> QsegWriteSummary {
        QsegWriteSummary {
            path,
            file_len: meta.file_len,
            segment_ulid: self.segment_ulid,
            doc_count: self.doc_count,
            section_count: meta.section_count,
            file_xxh3_128,
            footer_offset: meta.footer_offset,
            footer_len: meta.footer_len,
        }
    }
}

fn push_section_entry<W: std::io::Write>(
    kind: SectionKind,
    len: u64,
    section_hash: u64,
    align: u64,
    cursor: &mut u64,
    section_entries: &mut Vec<SectionEntry>,
    sink: &mut HashingSink<'_, W>,
) -> Result<(), QsegError> {
    section_entries.push(SectionEntry {
        kind: kind.as_u32(),
        offset: *cursor,
        len,
        xxh3_64: section_hash,
    });
    if len > 0 {
        let padded_len = len
            .checked_next_multiple_of(align)
            .ok_or(QsegError::LayoutOverflow {
                reason: "section padding overflow",
            })?;
        sink.write_zeroes_hashed(padded_len - len)?;
        *cursor = cursor
            .checked_add(padded_len)
            .ok_or(QsegError::LayoutOverflow {
                reason: "segment offset overflow",
            })?;
    }
    Ok(())
}

fn copy_file_slice_hashed<W: std::io::Write>(
    file: &SectionFile,
    base_offset: u64,
    copy_buf: &mut [u8],
    sink: &mut HashingSink<'_, W>,
) -> Result<(u64, u64), QsegError> {
    let mut section_hasher = file.xxh3_64.is_none().then(Xxh3::new);
    let mut src = std::fs::File::open(file.path()).map_err(io_error)?;
    if base_offset > 0 {
        src.seek(SeekFrom::Start(base_offset)).map_err(io_error)?;
    }
    let mut remaining = file.len;
    let mut copied = 0u64;
    while remaining > 0 {
        let take = (copy_buf.len() as u64).min(remaining) as usize;
        let n = src.read(&mut copy_buf[..take]).map_err(io_error)?;
        if n == 0 {
            return Err(QsegError::Io {
                reason: format!(
                    "section temp file {} changed size: expected {} bytes, read {copied}",
                    file.path().display(),
                    file.len
                ),
            });
        }
        if let Some(h) = section_hasher.as_mut() {
            h.update(&copy_buf[..n]);
        }
        sink.write_hashed(&copy_buf[..n])?;
        copied += n as u64;
        remaining -= n as u64;
    }
    let hash = file
        .xxh3_64
        .unwrap_or_else(|| section_hasher.expect("hasher active").digest());
    Ok((copied, hash))
}

fn copy_raw_file_part<W: std::io::Write>(
    file: &SectionFile,
    base_offset: u64,
    copy_buf: &mut [u8],
    section_hasher: &mut Xxh3,
    sink: &mut HashingSink<'_, W>,
) -> Result<u64, QsegError> {
    let mut src = std::fs::File::open(file.path()).map_err(io_error)?;
    if base_offset > 0 {
        src.seek(SeekFrom::Start(base_offset)).map_err(io_error)?;
    }
    let mut remaining = file.len;
    let mut copied = 0u64;
    while remaining > 0 {
        let take = (copy_buf.len() as u64).min(remaining) as usize;
        let n = src.read(&mut copy_buf[..take]).map_err(io_error)?;
        if n == 0 {
            return Err(QsegError::Io {
                reason: format!(
                    "section temp file {} changed size: expected {} bytes, read {copied}",
                    file.path().display(),
                    file.len
                ),
            });
        }
        section_hasher.update(&copy_buf[..n]);
        sink.write_hashed(&copy_buf[..n])?;
        copied += n as u64;
        remaining -= n as u64;
    }
    Ok(copied)
}

fn copy_parts_hashed<W: std::io::Write>(
    parts: &[SectionPart],
    copy_buf: &mut [u8],
    sink: &mut HashingSink<'_, W>,
) -> Result<(u64, u64), QsegError> {
    let mut section_hasher = Xxh3::new();
    let mut len = 0u64;
    for part in parts {
        match part {
            SectionPart::Memory(bytes) => {
                section_hasher.update(bytes);
                sink.write_hashed(bytes)?;
                len = len
                    .checked_add(bytes.len() as u64)
                    .ok_or(QsegError::LayoutOverflow {
                        reason: "section length overflow",
                    })?;
            }
            SectionPart::File(file) => {
                let copied = copy_raw_file_part(file, 0, copy_buf, &mut section_hasher, sink)?;
                len = len.checked_add(copied).ok_or(QsegError::LayoutOverflow {
                    reason: "section length overflow",
                })?;
            }
        }
    }
    Ok((len, section_hasher.digest()))
}

async fn stream_file_slice_hashed<F: RandomReadWrite>(
    sec_file: &SectionFile,
    base_offset: u64,
    copy_buf: &mut [u8],
    writer: &mut StreamingFileWriter<'_, F>,
) -> Result<(u64, u64), QsegError> {
    let mut src = std::fs::File::open(sec_file.path()).map_err(io_error)?;
    if base_offset > 0 {
        src.seek(SeekFrom::Start(base_offset)).map_err(io_error)?;
    }
    let mut section_hasher = sec_file.xxh3_64.is_none().then(Xxh3::new);
    let mut remaining = sec_file.len;
    let mut copied = 0u64;
    while remaining > 0 {
        let take = (copy_buf.len() as u64).min(remaining) as usize;
        let n = src.read(&mut copy_buf[..take]).map_err(io_error)?;
        if n == 0 {
            return Err(QsegError::Io {
                reason: format!(
                    "section temp file {} changed size: expected {} bytes, read {copied}",
                    sec_file.path().display(),
                    sec_file.len
                ),
            });
        }
        if let Some(h) = section_hasher.as_mut() {
            h.update(&copy_buf[..n]);
        }
        writer.write_hashed(&copy_buf[..n]).await?;
        copied += n as u64;
        remaining -= n as u64;
    }
    let hash = sec_file
        .xxh3_64
        .unwrap_or_else(|| section_hasher.expect("hasher active").digest());
    Ok((copied, hash))
}

async fn stream_raw_file_part<F: RandomReadWrite>(
    sec_file: &SectionFile,
    base_offset: u64,
    copy_buf: &mut [u8],
    section_hasher: &mut Xxh3,
    writer: &mut StreamingFileWriter<'_, F>,
) -> Result<u64, QsegError> {
    let mut src = std::fs::File::open(sec_file.path()).map_err(io_error)?;
    if base_offset > 0 {
        src.seek(SeekFrom::Start(base_offset)).map_err(io_error)?;
    }
    let mut remaining = sec_file.len;
    let mut copied = 0u64;
    while remaining > 0 {
        let take = (copy_buf.len() as u64).min(remaining) as usize;
        let n = src.read(&mut copy_buf[..take]).map_err(io_error)?;
        if n == 0 {
            return Err(QsegError::Io {
                reason: format!(
                    "section temp file {} changed size: expected {} bytes, read {copied}",
                    sec_file.path().display(),
                    sec_file.len
                ),
            });
        }
        section_hasher.update(&copy_buf[..n]);
        writer.write_hashed(&copy_buf[..n]).await?;
        copied += n as u64;
        remaining -= n as u64;
    }
    Ok(copied)
}

fn io_error(err: std::io::Error) -> QsegError {
    QsegError::Io {
        reason: err.to_string(),
    }
}

/// Hashes every byte it forwards to a synchronous writer.
struct HashingSink<'a, W: std::io::Write> {
    out: &'a mut W,
    hasher: Xxh3,
}

impl<W: std::io::Write> HashingSink<'_, W> {
    fn write_hashed(&mut self, data: &[u8]) -> Result<(), QsegError> {
        if data.is_empty() {
            return Ok(());
        }
        self.hasher.update(data);
        self.out.write_all(data).map_err(io_error)
    }

    fn write_zeroes_hashed(&mut self, mut count: u64) -> Result<(), QsegError> {
        while count > 0 {
            let take = (count as usize).min(ZERO_PAGE.len());
            self.write_hashed(&ZERO_PAGE[..take])?;
            count -= take as u64;
        }
        Ok(())
    }
}

struct StreamingFileWriter<'a, F: RandomReadWrite> {
    file: &'a F,
    buf: Option<AlignedBuf>,
    hasher: Xxh3,
    file_offset: u64,
}

impl<'a, F: RandomReadWrite> StreamingFileWriter<'a, F> {
    fn new(file: &'a F, buf_pool: &Arc<AlignedBufPool>) -> Self {
        Self {
            file,
            buf: Some(buf_pool.acquire(STREAM_CHUNK_BYTES)),
            hasher: Xxh3::new(),
            file_offset: 0,
        }
    }

    async fn write_hashed(&mut self, data: &[u8]) -> Result<(), QsegError> {
        if data.is_empty() {
            return Ok(());
        }
        self.hasher.update(data);
        self.write_raw(data).await
    }

    async fn write_zeroes_hashed(&mut self, mut count: u64) -> Result<(), QsegError> {
        while count > 0 {
            let take = (count as usize).min(ZERO_PAGE.len());
            self.write_hashed(&ZERO_PAGE[..take]).await?;
            count -= take as u64;
        }
        Ok(())
    }

    async fn write_raw(&mut self, mut data: &[u8]) -> Result<(), QsegError> {
        while !data.is_empty() {
            let (copied, full) = {
                let buf = self.buf.as_mut().expect("streaming buffer present");
                let avail = buf.cap() - buf.len();
                let take = data.len().min(avail);
                buf.extend_from_slice(&data[..take]);
                (take, buf.len() == buf.cap())
            };
            data = &data[copied..];
            if full {
                self.flush().await?;
            }
        }
        Ok(())
    }

    async fn flush(&mut self) -> Result<(), QsegError> {
        loop {
            let pending = self.buf.as_ref().expect("streaming buffer present").len();
            if pending == 0 {
                return Ok(());
            }
            let buf = self.buf.take().expect("streaming buffer present");
            let (res, mut returned) = self
                .file
                .write_at(self.file_offset, buf, SyncMode::None)
                .await;
            let written = match res {
                Ok(n) => n,
                Err(err) => {
                    self.buf = Some(returned);
                    return Err(QsegError::from_io_error(err));
                }
            };
            if written == 0 {
                self.buf = Some(returned);
                return Err(QsegError::Io {
                    reason: format!(
                        "zero-byte .qseg write at offset {} (remaining {pending} bytes)",
                        self.file_offset
                    ),
                });
            }
            if written > pending {
                self.buf = Some(returned);
                return Err(QsegError::Io {
                    reason: format!(
                        "invalid .qseg write length {written} (attempted {pending} bytes) at offset {}",
                        self.file_offset
                    ),
                });
            }
            self.file_offset += written as u64;
            if written < pending {
                returned.as_mut_slice().copy_within(written..pending, 0);
                returned.set_len(pending - written);
            } else {
                returned.clear();
            }
            self.buf = Some(returned);
        }
    }

    async fn finish_with_digest(mut self, expected_file_len: u64) -> Result<u128, QsegError> {
        let file_xxh3_128 = self.hasher.digest128();
        self.write_raw(&file_xxh3_128.to_le_bytes()).await?;
        self.flush().await?;
        if self.file_offset != expected_file_len {
            return Err(QsegError::Io {
                reason: format!(
                    "wrote {} bytes for .qseg bundle, expected {expected_file_len}",
                    self.file_offset
                ),
            });
        }
        // Dropping `self` returns `AlignedBuf` to `buf_pool` before the caller calls `fsync()`.
        Ok(file_xxh3_128)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writer_rejects_oversized_doc_count_and_duplicate_sections() {
        let ulid = SegmentUlid::from_bytes([0x42; 16]);
        assert_eq!(
            QsegWriter::new(ulid, MAX_QSEG_DOC_COUNT + 1).expect_err("overflow doc_count"),
            QsegError::DocCountExceedsLimit {
                doc_count: MAX_QSEG_DOC_COUNT + 1
            }
        );

        let mut writer = QsegWriter::new(ulid, MAX_QSEG_DOC_COUNT).expect("exact i32::MAX allowed");
        writer
            .add_section(SectionKind::Postings, vec![1, 2, 3])
            .expect("first postings");
        assert_eq!(
            writer
                .add_section(SectionKind::Postings, vec![4, 5, 6])
                .expect_err("duplicate postings"),
            QsegError::DuplicateSection {
                kind: SectionKind::Postings
            }
        );
    }

    #[test]
    fn append_sections_from_keeps_order_and_rejects_duplicates() {
        let ulid = SegmentUlid::from_bytes([0x43; 16]);
        let mut main = QsegWriter::new(ulid, 4).expect("main");
        main.add_section(SectionKind::Norms, vec![1])
            .expect("norms");

        let mut part = QsegWriter::new(ulid, 4).expect("part");
        part.add_section(SectionKind::StoredFields, vec![2])
            .expect("stored");
        part.add_section(SectionKind::Postings, vec![3])
            .expect("postings");
        main.append_sections_from(part).expect("append part");
        assert_eq!(
            main.sections
                .iter()
                .map(|(kind, _)| *kind)
                .collect::<Vec<_>>(),
            vec![
                SectionKind::Norms,
                SectionKind::StoredFields,
                SectionKind::Postings
            ]
        );

        let mut clash = QsegWriter::new(ulid, 4).expect("clash");
        clash
            .add_section(SectionKind::BkdPoints, vec![4])
            .expect("bkd");
        clash
            .add_section(SectionKind::Postings, vec![5])
            .expect("postings");
        assert_eq!(
            main.append_sections_from(clash).expect_err("duplicate"),
            QsegError::DuplicateSection {
                kind: SectionKind::Postings
            }
        );
        assert_eq!(main.sections.len(), 3);
        main.add_section(SectionKind::BkdPoints, vec![6])
            .expect("bkd still free after rejected append");
    }

    #[test]
    fn summary_to_segment_file_ref_uses_filename_or_canonical_fallback() {
        let ulid = SegmentUlid::from_bytes([0x0A; 16]);
        let canonical = qseg_filename(ulid);
        let summary = QsegWriteSummary {
            path: PathBuf::new(),
            file_len: 8192,
            segment_ulid: ulid,
            doc_count: 10,
            section_count: 0,
            file_xxh3_128: 0x0102_0304_0506_0708_090A_0B0C_0D0E_0F10,
            footer_offset: 4096,
            footer_len: 24,
        };
        let seg_ref = summary.to_segment_file_ref();
        assert_eq!(seg_ref.qseg_filename, canonical);
        assert_eq!(seg_ref.doc_count, 10);
        assert_eq!(seg_ref.live_doc_count, 10);
        assert_eq!(seg_ref.qseg_size_bytes, 8192);
        assert_eq!(
            seg_ref.file_xxh3_128().expect("valid digest"),
            Some(summary.file_xxh3_128.to_le_bytes())
        );
        seg_ref.validate().expect("valid SegmentFileRef");

        let with_deletes = summary
            .to_segment_file_ref_with_live_docs(7)
            .expect("valid live_doc_count");
        assert_eq!(with_deletes.live_doc_count, 7);
        assert!(matches!(
            summary.to_segment_file_ref_with_live_docs(11),
            Err(QsegError::InvalidArgument { .. })
        ));
    }

    #[test]
    fn direct_prefix_and_section_parts_match_reader_verification() {
        let dir =
            std::env::temp_dir().join(format!("quorix_qseg_direct_prefix_{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let ulid = SegmentUlid::from_bytes([0x55; 16]);
        let tmp_path = dir.join(format!("{}.tmp", qseg_filename(ulid)));
        let part_path = temp_section_path(&dir, ulid, "part");

        let pos_payload: Vec<u8> = (0..5000u32).map(|i| (i % 251) as u8).collect();
        let mut f = std::fs::File::create(&tmp_path).expect("create qseg tmp");
        f.seek(SeekFrom::Start(QSEG_SECTION_ALIGN as u64))
            .expect("seek");
        f.write_all(&pos_payload).expect("write prefix");
        f.flush().expect("flush");
        drop(f);

        let stored_head = b"HEAD-".to_vec();
        let stored_body = vec![0xABu8; 7000];
        std::fs::write(&part_path, &stored_body).expect("write part");

        let mut writer = QsegWriter::new(ulid, 3).expect("writer");
        writer
            .set_direct_prefix(
                SectionKind::PositionsOffsets,
                SectionFile::new(
                    TempFileGuard::new(tmp_path.clone()),
                    pos_payload.len() as u64,
                    None,
                ),
                QSEG_SECTION_ALIGN as u64,
            )
            .expect("set direct prefix");
        writer
            .add_section_parts(
                SectionKind::StoredFields,
                vec![
                    SectionPart::Memory(stored_head.clone()),
                    SectionPart::File(SectionFile::new(
                        TempFileGuard::new(part_path.clone()),
                        stored_body.len() as u64,
                        None,
                    )),
                ],
            )
            .expect("add parts");
        assert!(writer.direct_prefix_matches_path(&tmp_path));

        let (expected_bytes, expected_summary) = writer.to_bytes().expect("to_bytes");
        let actual_summary = writer
            .write_in_place_to_path(&tmp_path, 64 * 1024)
            .expect("write in place");
        let actual_bytes = std::fs::read(&tmp_path).expect("read tmp");
        assert_eq!(actual_summary, expected_summary);
        assert_eq!(actual_bytes, expected_bytes);
        assert!(
            !part_path.exists(),
            "section part temp file must be unlinked"
        );

        let reader = crate::qseg::QsegReader::open_path_mmap(&tmp_path).expect("open mmap");
        reader.verify_full_file_xxh3_128().expect("verify file");
        assert_eq!(
            reader
                .verify_section(SectionKind::PositionsOffsets)
                .expect("verify pos"),
            pos_payload.as_slice()
        );
        let mut expected_stored = stored_head;
        expected_stored.extend_from_slice(&stored_body);
        assert_eq!(
            reader
                .verify_section(SectionKind::StoredFields)
                .expect("verify stored"),
            expected_stored.as_slice()
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
