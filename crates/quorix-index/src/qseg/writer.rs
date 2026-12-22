//! Immutable `.qseg` v1.2 bundle writer.
//!
//! Supports zero-syscall in-memory serialization ([`QsegWriter::into_bytes`],
//! [`QsegWriter::to_bytes`]), sequential writes to any [`std::io::Write`]
//! ([`QsegWriter::write_to_writer`]) and streaming 4KB-aligned `AlignedBuf` writes through
//! [`StorageIo`] ([`QsegWriter::write_to_storage`]). All paths emit bit-for-bit identical output.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use quorix_common::SegmentUlid;
use quorix_storage::{
    AlignedBuf, AlignedBufPool, RandomReadWrite, SegmentFileRef, StorageIo, SyncMode,
};
use xxhash_rust::xxh3::{Xxh3, xxh3_64};

use crate::qseg::format::{
    CODEC_FLAG_NONE, MAX_QSEG_DOC_COUNT, MAX_QSEG_FOOTER_LEN, QSEG_HEADER_LEN, QSEG_SECTION_ALIGN,
    QSEG_TRAILER_LEN, QsegError, SectionKind, SegmentHeader, SegmentTrailer, TRAILER_FILE_HASH_LEN,
    TRAILER_HASH_PREFIX_LEN, qseg_filename,
};
use crate::qseg::proto::{
    FieldBm25Stats, FieldInfosProto, FieldMinMaxStats, IndexSortField, SectionEntry,
    SegmentFooterProto,
};

const STREAM_CHUNK_BYTES: usize = 64 * 1024;
const ZERO_PAGE: [u8; QSEG_SECTION_ALIGN] = [0u8; QSEG_SECTION_ALIGN];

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

struct PreparedBundle {
    header_bytes: [u8; QSEG_HEADER_LEN],
    footer_bytes: Vec<u8>,
    footer_offset: u64,
    footer_len: u32,
    trailer_offset: u64,
    trailer_prefix: [u8; TRAILER_HASH_PREFIX_LEN],
    file_len: u64,
    section_count: u16,
    section_offsets: Vec<u64>,
}

/// Builder that emits 4KB-aligned immutable `.qseg` v1.2 segment bundles.
#[derive(Debug, Clone)]
pub struct QsegWriter {
    segment_ulid: SegmentUlid,
    doc_count: u32,
    codec_flags: u16,
    sections: Vec<(SectionKind, Vec<u8>)>,
    seen_sections: [bool; SectionKind::COUNT],
    index_sort_spec: Vec<IndexSortField>,
    field_stats: Vec<FieldBm25Stats>,
    min_max_stats: Vec<FieldMinMaxStats>,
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
            seen_sections: [false; SectionKind::COUNT],
            index_sort_spec: Vec::new(),
            field_stats: Vec::new(),
            min_max_stats: Vec::new(),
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
        self.sections.push((kind, payload.into()));
        Ok(self)
    }

    /// Appends every section of `other` after the sections already present, in `other`'s order.
    ///
    /// Only sections are taken; `other`'s codec flags, sort spec and footer statistics are
    /// ignored. Rejects a [`SectionKind`] that is already present, leaving `self` unchanged.
    pub fn append_sections_from(&mut self, other: Self) -> Result<&mut Self, QsegError> {
        if let Some((kind, _)) = other
            .sections
            .iter()
            .find(|(kind, _)| self.seen_sections[*kind as usize])
        {
            return Err(QsegError::DuplicateSection { kind: *kind });
        }
        for (kind, payload) in other.sections {
            self.seen_sections[kind as usize] = true;
            self.sections.push((kind, payload));
        }
        Ok(self)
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
        self.index_sort_spec = spec;
        self
    }

    /// Appends an entry to the footer `index_sort_spec`.
    pub fn add_index_sort_field(&mut self, field: IndexSortField) -> &mut Self {
        self.index_sort_spec.push(field);
        self
    }

    /// Replaces the footer BM25 `field_stats`.
    pub fn set_field_stats(&mut self, stats: Vec<FieldBm25Stats>) -> &mut Self {
        self.field_stats = stats;
        self
    }

    /// Appends a field entry to the footer BM25 `field_stats`.
    pub fn add_field_stats(&mut self, stat: FieldBm25Stats) -> &mut Self {
        self.field_stats.push(stat);
        self
    }

    /// Replaces the footer `min_max_stats`.
    pub fn set_min_max_stats(&mut self, stats: Vec<FieldMinMaxStats>) -> &mut Self {
        self.min_max_stats = stats;
        self
    }

    /// Appends a field entry to the footer `min_max_stats`.
    pub fn add_min_max_stats(&mut self, stat: FieldMinMaxStats) -> &mut Self {
        self.min_max_stats.push(stat);
        self
    }

    /// Serializes this bundle into an owned `Vec<u8>` without performing any I/O.
    pub fn to_bytes(&self) -> Result<(Vec<u8>, QsegWriteSummary), QsegError> {
        let plan = self.prepare_plan()?;
        let total_len = usize::try_from(plan.file_len).map_err(|_| QsegError::LayoutOverflow {
            reason: "bundle byte length exceeds usize",
        })?;
        let mut out = vec![0u8; total_len];

        out[..QSEG_HEADER_LEN].copy_from_slice(&plan.header_bytes);

        for ((_, payload), &offset) in self.sections.iter().zip(&plan.section_offsets) {
            let start = usize::try_from(offset).map_err(|_| QsegError::LayoutOverflow {
                reason: "section offset exceeds usize",
            })?;
            let end = start
                .checked_add(payload.len())
                .ok_or(QsegError::LayoutOverflow {
                    reason: "section end offset overflow",
                })?;
            out[start..end].copy_from_slice(payload);
        }

        let footer_start =
            usize::try_from(plan.footer_offset).map_err(|_| QsegError::LayoutOverflow {
                reason: "footer offset exceeds usize",
            })?;
        let footer_end =
            footer_start
                .checked_add(plan.footer_bytes.len())
                .ok_or(QsegError::LayoutOverflow {
                    reason: "footer end offset overflow",
                })?;
        out[footer_start..footer_end].copy_from_slice(&plan.footer_bytes);

        let trailer_start =
            usize::try_from(plan.trailer_offset).map_err(|_| QsegError::LayoutOverflow {
                reason: "trailer offset exceeds usize",
            })?;
        out[trailer_start..trailer_start + TRAILER_HASH_PREFIX_LEN]
            .copy_from_slice(&plan.trailer_prefix);

        let hash_end = total_len - TRAILER_FILE_HASH_LEN;
        let mut hasher = Xxh3::new();
        hasher.update(&out[..hash_end]);
        let file_xxh3_128 = hasher.digest128();
        out[hash_end..total_len].copy_from_slice(&file_xxh3_128.to_le_bytes());

        let summary = self.build_summary(PathBuf::new(), &plan, file_xxh3_128);
        Ok((out, summary))
    }

    /// Consumes this writer and serializes the bundle into one owned `Vec<u8>` of exactly the
    /// bundle length. Each section payload is released as soon as it has been copied, so the
    /// peak is one bundle plus the payloads not yet copied, and the output is not zero-filled
    /// first.
    pub fn into_bytes(self) -> Result<(Vec<u8>, QsegWriteSummary), QsegError> {
        let plan = self.prepare_plan()?;
        let total_len = usize::try_from(plan.file_len).map_err(|_| QsegError::LayoutOverflow {
            reason: "bundle byte length exceeds usize",
        })?;
        let mut out = Vec::with_capacity(total_len);
        let summary = self.write_prepared(plan, &mut out)?;
        debug_assert_eq!(out.len(), total_len);
        Ok((out, summary))
    }

    /// Consumes this writer and streams the bundle sequentially to `out`, releasing each
    /// section payload as soon as it has been written.
    ///
    /// The bytes are identical to [`Self::into_bytes`]. The whole-file `XXH3-128` is computed
    /// incrementally while writing. The caller owns durability: flush `out`, `fsync` the file,
    /// rename it into place and `fsync` the directory.
    pub fn write_to_writer<W: std::io::Write>(
        self,
        out: &mut W,
    ) -> Result<QsegWriteSummary, QsegError> {
        let plan = self.prepare_plan()?;
        self.write_prepared(plan, out)
    }

    fn write_prepared<W: std::io::Write>(
        mut self,
        plan: PreparedBundle,
        out: &mut W,
    ) -> Result<QsegWriteSummary, QsegError> {
        let sections = std::mem::take(&mut self.sections);
        let mut sink = HashingSink {
            out,
            hasher: Xxh3::new(),
        };

        // Offset 0..64: header; 64..4096: zero padding.
        sink.write_hashed(&plan.header_bytes)?;
        sink.write_zeroes_hashed((QSEG_SECTION_ALIGN - QSEG_HEADER_LEN) as u64)?;

        // Offset 4096..footer_offset: 4KB-aligned sections with zero padding.
        let mut cursor = QSEG_SECTION_ALIGN as u64;
        for ((_, payload), &section_offset) in sections.into_iter().zip(&plan.section_offsets) {
            debug_assert_eq!(cursor, section_offset);
            if payload.is_empty() {
                continue;
            }
            sink.write_hashed(&payload)?;
            let padded_len = (payload.len() as u64)
                .checked_next_multiple_of(QSEG_SECTION_ALIGN as u64)
                .ok_or(QsegError::LayoutOverflow {
                    reason: "section padding overflow",
                })?;
            sink.write_zeroes_hashed(padded_len - payload.len() as u64)?;
            cursor += padded_len;
            drop(payload);
        }
        debug_assert_eq!(cursor, plan.footer_offset);

        // Footer payload + zero padding up to trailer_offset.
        sink.write_hashed(&plan.footer_bytes)?;
        cursor += plan.footer_bytes.len() as u64;
        sink.write_zeroes_hashed(plan.trailer_offset - cursor)?;

        // Trailer prefix [0..48] (hashed), then file_xxh3_128 [48..64] (unhashed).
        sink.write_hashed(&plan.trailer_prefix)?;
        let file_xxh3_128 = sink.hasher.digest128();
        sink.out
            .write_all(&file_xxh3_128.to_le_bytes())
            .map_err(io_error)?;

        Ok(self.build_summary(PathBuf::new(), &plan, file_xxh3_128))
    }

    /// Streams the `.qseg` bundle sequentially to `path` via pooled 4KB-aligned `AlignedBuf`
    /// chunks and calls `fsync()` before returning.
    pub async fn write_to_storage<S: StorageIo>(
        &self,
        io: &S,
        buf_pool: &Arc<AlignedBufPool>,
        path: &Path,
    ) -> Result<QsegWriteSummary, QsegError> {
        let plan = self.prepare_plan()?;
        let file = io
            .open_buffered(path, quorix_storage::OpenFlags::create_truncate())
            .await
            .map_err(QsegError::from_io_error)?;

        let mut writer = StreamingFileWriter::new(&file, buf_pool);

        // Offset 0..64: header; 64..4096: zero padding.
        writer.write_hashed(&plan.header_bytes).await?;
        let header_pad = (QSEG_SECTION_ALIGN - QSEG_HEADER_LEN) as u64;
        writer.write_zeroes_hashed(header_pad).await?;

        // Offset 4096..footer_offset: 4KB-aligned sections with zero padding.
        let mut cursor = QSEG_SECTION_ALIGN as u64;
        for ((_, payload), &section_offset) in self.sections.iter().zip(&plan.section_offsets) {
            debug_assert_eq!(cursor, section_offset);
            if !payload.is_empty() {
                writer.write_hashed(payload).await?;
                cursor += payload.len() as u64;
                let padded_len = (payload.len() as u64)
                    .checked_next_multiple_of(QSEG_SECTION_ALIGN as u64)
                    .ok_or(QsegError::LayoutOverflow {
                        reason: "section padding overflow",
                    })?;
                let pad_bytes = padded_len - payload.len() as u64;
                writer.write_zeroes_hashed(pad_bytes).await?;
                cursor += pad_bytes;
            }
        }
        debug_assert_eq!(cursor, plan.footer_offset);

        // Footer payload + zero padding up to trailer_offset.
        writer.write_hashed(&plan.footer_bytes).await?;
        cursor += plan.footer_bytes.len() as u64;
        let footer_pad = plan.trailer_offset - cursor;
        writer.write_zeroes_hashed(footer_pad).await?;

        // Trailer prefix [0..48] (hashed), then file_xxh3_128 [48..64] (unhashed).
        writer.write_hashed(&plan.trailer_prefix).await?;
        let file_xxh3_128 = writer.finish_with_digest(plan.file_len).await?;

        file.fsync().await.map_err(QsegError::from_io_error)?;

        Ok(self.build_summary(path.to_path_buf(), &plan, file_xxh3_128))
    }

    fn prepare_plan(&self) -> Result<PreparedBundle, QsegError> {
        let section_count =
            u16::try_from(self.sections.len()).map_err(|_| QsegError::LayoutOverflow {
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
        let mut cur_offset = align;
        let mut section_entries = Vec::with_capacity(self.sections.len());
        let mut section_offsets = Vec::with_capacity(self.sections.len());

        for (kind, payload) in &self.sections {
            debug_assert!(cur_offset.is_multiple_of(align));
            let len = payload.len() as u64;
            let section_hash = xxh3_64(payload);
            section_entries.push(SectionEntry {
                kind: kind.as_u32(),
                offset: cur_offset,
                len,
                xxh3_64: section_hash,
            });
            section_offsets.push(cur_offset);

            let padded_len =
                len.checked_next_multiple_of(align)
                    .ok_or(QsegError::LayoutOverflow {
                        reason: "aligned section length overflow",
                    })?;
            cur_offset = cur_offset
                .checked_add(padded_len)
                .ok_or(QsegError::LayoutOverflow {
                    reason: "segment offset overflow",
                })?;
        }

        let footer_offset = cur_offset;
        let footer = SegmentFooterProto {
            sections: section_entries,
            index_sort_spec: self.index_sort_spec.clone(),
            field_stats: self.field_stats.clone(),
            min_max_stats: self.min_max_stats.clone(),
            segment_ulid: self.segment_ulid.to_bytes().to_vec(),
            doc_count: self.doc_count,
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

        Ok(PreparedBundle {
            header_bytes,
            footer_bytes,
            footer_offset,
            footer_len,
            trailer_offset,
            trailer_prefix,
            file_len,
            section_count,
            section_offsets,
        })
    }

    fn build_summary(
        &self,
        path: PathBuf,
        plan: &PreparedBundle,
        file_xxh3_128: u128,
    ) -> QsegWriteSummary {
        QsegWriteSummary {
            path,
            file_len: plan.file_len,
            segment_ulid: self.segment_ulid,
            doc_count: self.doc_count,
            section_count: plan.section_count,
            file_xxh3_128,
            footer_offset: plan.footer_offset,
            footer_len: plan.footer_len,
        }
    }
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
}
