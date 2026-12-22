//! Async buffered Section 7 `STORED_FIELDS` reader with sorted, deduplicated `read_batch`
//! execution and fail-closed `SecurityContext` enforcement (`SYSTEM-LIFECYCLES.md §2`).
//!
//! NEVER uses `mmap`. All reads go through [`RandomReadWrite`] and [`AlignedBufPool`].
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`).

use std::borrow::Cow;
use std::sync::Arc;

use bytes::Bytes;
use quorix_common::{EffectiveLiveDocs, QuorixError, QuorixResult, SecurityContext};
use quorix_storage::{AlignedBuf, AlignedBufPool, RandomReadWrite};
use xxhash_rust::xxh3::xxh3_64;

use crate::qseg::{SectionEntry, SectionKind};
use crate::stored_fields::format::{
    BLOCK_INDEX_ENTRY_LEN, BlockIndexEntry, DEFAULT_MAX_UNCOMPRESSED_BLOCK_BYTES, DecodedBlock,
    MIN_MAX_UNCOMPRESSED_BLOCK_BYTES, STORED_FIELDS_HEADER_LEN, StoredCompressionCodec,
    StoredFieldsError, StoredFieldsHeader, ZSTD_DICT_HEADER_LEN, decode_zstd_dict_header,
    validate_block_index, validate_zstd_dict_blob,
};
use crate::stored_fields::lz4_block::{Lz4DecodeError, Lz4Scratch};
use crate::stored_fields::zstd_ctx;

/// Maximum byte span issued per `read_at` while loading large block index tables (`64 KiB`).
const INDEX_READ_CHUNK_BYTES: usize = 64 * 1024;

/// Validated in-memory directory of blocks inside Section 7 (`STORED_FIELDS`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoredFieldsIndex {
    header: StoredFieldsHeader,
    compression: StoredCompressionCodec,
    entries: Box<[BlockIndexEntry]>,
}

impl StoredFieldsIndex {
    /// Validates `entries` against `header`, `section_len`, and `max_uncompressed_block_bytes`.
    pub fn from_validated(
        header: StoredFieldsHeader,
        entries: Box<[BlockIndexEntry]>,
        section_len: u64,
        max_uncompressed_block_bytes: usize,
    ) -> Result<Self, StoredFieldsError> {
        let compression = header.compression_codec()?;
        validate_block_index(&header, &entries, section_len, max_uncompressed_block_bytes)?;
        Ok(Self {
            header,
            compression,
            entries,
        })
    }

    /// Finds the index of the block containing `doc_id` in `O(log B)` time via binary search.
    #[must_use]
    pub fn lookup_block(&self, doc_id: u32) -> Option<usize> {
        let pos = self.entries.partition_point(|e| e.first_doc_id <= doc_id);
        let block_idx = pos.checked_sub(1)?;
        let entry = &self.entries[block_idx];
        let local_idx = doc_id - entry.first_doc_id;
        (local_idx < entry.doc_count).then_some(block_idx)
    }

    /// Returns the validated [`StoredFieldsHeader`].
    #[must_use]
    pub const fn header(&self) -> &StoredFieldsHeader {
        &self.header
    }

    /// Returns all validated [`BlockIndexEntry`] records in ascending `first_doc_id` order.
    #[must_use]
    pub fn entries(&self) -> &[BlockIndexEntry] {
        &self.entries
    }

    /// Returns the total document count stored in this section.
    #[must_use]
    pub const fn doc_count(&self) -> u32 {
        self.header.doc_count
    }

    /// Returns the total number of blocks stored in this section.
    #[must_use]
    pub const fn block_count(&self) -> u32 {
        self.header.block_count
    }

    /// Returns the block compression codec for this section.
    #[must_use]
    pub const fn compression(&self) -> StoredCompressionCodec {
        self.compression
    }
}

/// Telemetry counters describing a single batched stored-fields fetch call.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct StoredFetchStats {
    /// Total number of `doc_id` slots requested by the caller.
    pub requested_docs: usize,
    /// Number of unique on-disk blocks fetched in the batch.
    pub unique_blocks_read: usize,
    /// Number of unique blocks decompressed/decoded (at most one per unique block).
    pub blocks_decompressed: usize,
    /// Number of [`RandomReadWrite::read_batch`] calls issued (`0` or `1`).
    pub read_batch_calls: usize,
    /// Total compressed bytes read from storage across unique blocks.
    pub compressed_bytes_read: u64,
    /// Total uncompressed block payload bytes decoded across unique blocks.
    pub uncompressed_bytes_decoded: u64,
}

struct BlockFetchGroup {
    block_idx: usize,
    start: usize,
    end: usize,
}

/// Cold-path async reader for Section 7 (`STORED_FIELDS`) backed solely by buffered
/// [`RandomReadWrite`] I/O and pooled [`AlignedBuf`]s (never `mmap`).
pub struct StoredFieldsReader<F: RandomReadWrite> {
    file: F,
    section_offset: u64,
    section_len: u64,
    index: StoredFieldsIndex,
    /// Dictionary bytes of a `ZstdDict` section; digested lazily into `zstd_prepared`.
    zstd_dict: Option<Box<[u8]>>,
    /// Dictionary digested by the first fetch that needs it, shared by all later ones.
    zstd_prepared: zstd_ctx::LazyDict,
    /// Shared LZ4 dictionary of an `Lz4Dict` section.
    lz4_dict: Option<Box<[u8]>>,
    buf_pool: Arc<AlignedBufPool>,
}

impl<F: RandomReadWrite> StoredFieldsReader<F> {
    /// Opens a Section 7 reader using [`DEFAULT_MAX_UNCOMPRESSED_BLOCK_BYTES`] (`128 MiB`).
    ///
    /// Reads only the 40-byte header and the block index table via chunked buffered `read_at`
    /// calls. Never invokes `mmap`.
    pub async fn open(
        file: F,
        section_offset: u64,
        section_len: u64,
        buf_pool: Arc<AlignedBufPool>,
    ) -> QuorixResult<Self> {
        Self::open_with_max_block_bytes(
            file,
            section_offset,
            section_len,
            buf_pool,
            DEFAULT_MAX_UNCOMPRESSED_BLOCK_BYTES,
        )
        .await
    }

    /// Opens a Section 7 reader with an explicit `max_uncompressed_block_bytes` safety limit.
    pub async fn open_with_max_block_bytes(
        file: F,
        section_offset: u64,
        section_len: u64,
        buf_pool: Arc<AlignedBufPool>,
        max_uncompressed_block_bytes: usize,
    ) -> QuorixResult<Self> {
        if !(MIN_MAX_UNCOMPRESSED_BLOCK_BYTES..=u32::MAX as usize)
            .contains(&max_uncompressed_block_bytes)
        {
            return Err(StoredFieldsError::InvalidConfig {
                reason: format!(
                    "max_uncompressed_block_bytes ({max_uncompressed_block_bytes}) must be in {MIN_MAX_UNCOMPRESSED_BLOCK_BYTES}..={}",
                    u32::MAX
                ),
            }
            .into());
        }

        section_offset
            .checked_add(section_len)
            .ok_or(StoredFieldsError::LayoutOverflow {
                reason: "section_offset + section_len overflow",
            })?;

        if section_len < STORED_FIELDS_HEADER_LEN as u64 {
            return Err(StoredFieldsError::SectionTooShort {
                actual_len: section_len,
                min_len: STORED_FIELDS_HEADER_LEN as u64,
            }
            .into());
        }

        let mut header_bytes = [0u8; STORED_FIELDS_HEADER_LEN];
        let buf = buf_pool.acquire(STORED_FIELDS_HEADER_LEN);
        let mut buf = read_exact_into(&file, section_offset, &mut header_bytes, buf).await?;
        let header = StoredFieldsHeader::decode(&header_bytes, section_len)?;

        let entries = if header.block_count == 0 {
            drop(buf);
            Box::new([])
        } else {
            let block_count = header.block_count as usize;
            let index_bytes_len = block_count.checked_mul(BLOCK_INDEX_ENTRY_LEN).ok_or(
                StoredFieldsError::LayoutOverflow {
                    reason: "block index byte length overflow",
                },
            )?;
            let index_start = section_offset
                .checked_add(header.block_index_offset)
                .ok_or(StoredFieldsError::LayoutOverflow {
                    reason: "block index file offset overflow",
                })?;

            // Reuse a buffer of up to 64 KiB so large block indexes never exceed pool classes.
            let target_cap = index_bytes_len.min(INDEX_READ_CHUNK_BYTES);
            if buf.cap() < target_cap {
                drop(buf);
                buf = buf_pool.acquire(target_cap);
            }

            let mut entries = Vec::with_capacity(block_count);
            let mut pending = [0u8; BLOCK_INDEX_ENTRY_LEN];
            let mut pending_len = 0usize;
            let mut remaining = index_bytes_len;
            let mut cursor = index_start;

            while remaining > 0 {
                let want = remaining.min(INDEX_READ_CHUNK_BYTES).min(buf.cap());
                buf.clear();
                let (read_res, returned) = file.read_at(cursor, want, buf).await;
                buf = returned;
                let got = read_res?;
                if got == 0 || got > want || got > buf.len() {
                    return Err(StoredFieldsError::ShortRead {
                        offset: cursor,
                        expected: want,
                        actual: got,
                    }
                    .into());
                }

                let mut chunk = &buf[..got];
                if pending_len > 0 {
                    let take = (BLOCK_INDEX_ENTRY_LEN - pending_len).min(chunk.len());
                    pending[pending_len..pending_len + take].copy_from_slice(&chunk[..take]);
                    pending_len += take;
                    chunk = &chunk[take..];
                    if pending_len == BLOCK_INDEX_ENTRY_LEN {
                        entries.push(BlockIndexEntry::decode(&pending));
                        pending_len = 0;
                    }
                }

                let (chunks, rem) = chunk.as_chunks::<BLOCK_INDEX_ENTRY_LEN>();
                for raw_entry in chunks {
                    entries.push(BlockIndexEntry::decode(raw_entry));
                }

                if !rem.is_empty() {
                    pending[..rem.len()].copy_from_slice(rem);
                    pending_len = rem.len();
                }

                cursor =
                    cursor
                        .checked_add(got as u64)
                        .ok_or(StoredFieldsError::LayoutOverflow {
                            reason: "block index read cursor overflow",
                        })?;
                remaining -= got;
            }
            drop(buf);
            debug_assert_eq!(pending_len, 0);
            entries.into_boxed_slice()
        };

        let index = StoredFieldsIndex::from_validated(
            header,
            entries,
            section_len,
            max_uncompressed_block_bytes,
        )?;

        let (zstd_dict, lz4_dict) = if index.compression().has_dictionary()
            && index.block_count() > 0
        {
            let mut dict_hdr_bytes = [0u8; ZSTD_DICT_HEADER_LEN];
            let dict_hdr_offset = section_offset.checked_add(header.data_offset).ok_or(
                StoredFieldsError::LayoutOverflow {
                    reason: "zstd dictionary header file offset overflow",
                },
            )?;
            let mut buf = buf_pool.acquire(ZSTD_DICT_HEADER_LEN);
            buf = read_exact_into(&file, dict_hdr_offset, &mut dict_hdr_bytes, buf).await?;
            let (dict_len, expected_hash) =
                decode_zstd_dict_header(&dict_hdr_bytes, header.data_offset, section_len)?;
            let dict_end_in_section = header
                .data_offset
                .checked_add(ZSTD_DICT_HEADER_LEN as u64)
                .and_then(|o| o.checked_add(u64::from(dict_len)))
                .ok_or(StoredFieldsError::LayoutOverflow {
                    reason: "zstd dictionary end offset overflow",
                })?;
            if let Some(first_entry) = index.entries().first()
                && first_entry.block_offset < dict_end_in_section
            {
                drop(buf);
                return Err(StoredFieldsError::OverlappingBlockSpan {
                    block_idx: 0,
                    prev_end: dict_end_in_section,
                    block_offset: first_entry.block_offset,
                }
                .into());
            }

            let dict_len_usize = dict_len as usize;
            let mut dict_bytes = vec![0u8; dict_len_usize];
            let dict_data_offset = dict_hdr_offset
                .checked_add(ZSTD_DICT_HEADER_LEN as u64)
                .ok_or(StoredFieldsError::LayoutOverflow {
                    reason: "zstd dictionary data file offset overflow",
                })?;
            let want_cap = dict_len_usize.min(INDEX_READ_CHUNK_BYTES);
            if buf.cap() < want_cap {
                drop(buf);
                buf = buf_pool.acquire(want_cap);
            }
            buf = read_exact_into(&file, dict_data_offset, &mut dict_bytes, buf).await?;
            drop(buf);

            let actual_hash = xxh3_64(&dict_bytes);
            if actual_hash != expected_hash {
                return Err(StoredFieldsError::InvalidHeaderBounds {
                        reason: format!(
                            "zstd dictionary XXH3-64 mismatch: stored {expected_hash:#018x}, computed {actual_hash:#018x}"
                        ),
                    }
                    .into());
            }
            if index.compression() == StoredCompressionCodec::Lz4Dict {
                (None, Some(dict_bytes.into_boxed_slice()))
            } else {
                (Some(dict_bytes.into_boxed_slice()), None)
            }
        } else {
            (None, None)
        };

        Ok(Self {
            file,
            section_offset,
            section_len,
            index,
            zstd_dict,
            zstd_prepared: zstd_ctx::LazyDict::new(),
            lz4_dict,
            buf_pool,
        })
    }

    /// Heap bytes held by the digested `ZstdDict` dictionary (`0` until the first fetch that
    /// needs it, and for sections without one).
    #[must_use]
    pub fn zstd_dictionary_resident_bytes(&self) -> usize {
        self.zstd_prepared.resident_bytes()
    }

    /// Opens a Section 7 reader from a validated `.qseg` [`SectionEntry`].
    pub async fn open_from_qseg_entry(
        file: F,
        entry: &SectionEntry,
        buf_pool: Arc<AlignedBufPool>,
    ) -> QuorixResult<Self> {
        let kind = entry.section_kind()?;
        if kind != SectionKind::StoredFields {
            return Err(StoredFieldsError::WrongSectionKind { found: kind }.into());
        }
        Self::open(file, entry.offset, entry.len, buf_pool).await
    }

    /// Returns the validated [`StoredFieldsIndex`].
    #[must_use]
    pub const fn index(&self) -> &StoredFieldsIndex {
        &self.index
    }

    /// Returns the validated [`StoredFieldsHeader`].
    #[must_use]
    pub const fn header(&self) -> &StoredFieldsHeader {
        self.index.header()
    }

    /// Returns the total document count stored in this section.
    #[must_use]
    pub const fn doc_count(&self) -> u32 {
        self.index.doc_count()
    }

    /// Returns the total number of blocks stored in this section.
    #[must_use]
    pub const fn block_count(&self) -> u32 {
        self.index.block_count()
    }

    /// Returns the block compression codec for this section.
    #[must_use]
    pub const fn compression(&self) -> StoredCompressionCodec {
        self.index.compression()
    }

    /// Returns the absolute file offset where Section 7 starts.
    #[must_use]
    pub const fn section_offset(&self) -> u64 {
        self.section_offset
    }

    /// Returns the unpadded byte length of Section 7.
    #[must_use]
    pub const fn section_len(&self) -> u64 {
        self.section_len
    }

    /// Returns a shared reference to the underlying [`RandomReadWrite`] file handle.
    #[must_use]
    pub const fn file(&self) -> &F {
        &self.file
    }

    /// Consumes this reader and returns the underlying [`RandomReadWrite`] file handle.
    #[must_use]
    pub fn into_inner(self) -> F {
        self.file
    }

    /// Fetches raw `_source` payloads in exact caller order using a single sorted `read_batch`
    /// call.
    ///
    /// Fails closed before performing any I/O when `sec` carries FLS, masking, or DLS rules
    /// (DLS-restricted callers must use [`Self::fetch_stored_sources_filtered`] with an
    /// [`EffectiveLiveDocs`] view).
    pub async fn fetch_stored_sources(
        &self,
        doc_ids: &[u32],
        sec: &SecurityContext,
    ) -> QuorixResult<Vec<Option<Bytes>>> {
        let (sources, _) = self
            .fetch_stored_sources_filtered(doc_ids, None, sec)
            .await?;
        Ok(sources)
    }

    /// Fetches raw `_source` payloads together with [`StoredFetchStats`] telemetry.
    pub async fn fetch_stored_sources_with_stats(
        &self,
        doc_ids: &[u32],
        sec: &SecurityContext,
    ) -> QuorixResult<(Vec<Option<Bytes>>, StoredFetchStats)> {
        self.fetch_stored_sources_filtered(doc_ids, None, sec).await
    }

    /// Fetches raw `_source` payloads respecting optional `live_docs` / DLS filtering and
    /// enforcing fail-closed [`SecurityContext`] checks before issuing any storage I/O.
    pub async fn fetch_stored_sources_filtered(
        &self,
        doc_ids: &[u32],
        live_docs: Option<&EffectiveLiveDocs<'_>>,
        sec: &SecurityContext,
    ) -> QuorixResult<(Vec<Option<Bytes>>, StoredFetchStats)> {
        // Fail-closed security check FIRST before any I/O (even for empty doc_ids).
        if sec.has_fls() || sec.has_masking() {
            return Err(QuorixError::Forbidden {
                reason: "raw _source fetch denied when FLS or field masking is active; streaming _source projector is required".to_owned(),
            });
        }
        if live_docs.is_none() && sec.has_dls() {
            return Err(QuorixError::Forbidden {
                reason: "raw _source fetch denied when DLS is active without EffectiveLiveDocs"
                    .to_owned(),
            });
        }

        let mut stats = StoredFetchStats {
            requested_docs: doc_ids.len(),
            ..StoredFetchStats::default()
        };
        let mut results: Vec<Option<Bytes>> = vec![None; doc_ids.len()];
        if doc_ids.is_empty() {
            return Ok((results, stats));
        }

        let mut plan: Vec<(usize, u32, usize)> = Vec::with_capacity(doc_ids.len());
        for (caller_idx, &doc_id) in doc_ids.iter().enumerate() {
            if let Some(ld) = live_docs
                && !ld.is_live(doc_id)
            {
                continue;
            }
            if let Some(block_idx) = self.index.lookup_block(doc_id) {
                plan.push((block_idx, doc_id, caller_idx));
            }
        }

        if plan.is_empty() {
            return Ok((results, stats));
        }

        plan.sort_unstable_by_key(|&(block_idx, doc_id, caller_idx)| {
            (block_idx, doc_id, caller_idx)
        });

        let mut groups: Vec<BlockFetchGroup> = Vec::new();
        let mut group_start = 0usize;
        while group_start < plan.len() {
            let block_idx = plan[group_start].0;
            let mut group_end = group_start + 1;
            while group_end < plan.len() && plan[group_end].0 == block_idx {
                group_end += 1;
            }
            groups.push(BlockFetchGroup {
                block_idx,
                start: group_start,
                end: group_end,
            });
            group_start = group_end;
        }

        let entries = self.index.entries();
        let mut ops: Vec<(u64, usize, AlignedBuf)> = Vec::with_capacity(groups.len());
        for group in &groups {
            let entry = &entries[group.block_idx];
            let file_offset = self.section_offset.checked_add(entry.block_offset).ok_or(
                StoredFieldsError::LayoutOverflow {
                    reason: "block file offset overflow",
                },
            )?;
            let read_len = entry.compressed_len as usize;
            let buf = self.buf_pool.acquire(read_len);
            ops.push((file_offset, read_len, buf));
        }

        stats.unique_blocks_read = groups.len();
        stats.read_batch_calls = 1;

        let batch_results = self.file.read_batch(ops).await;
        if batch_results.len() != groups.len() {
            return Err(QuorixError::Io {
                reason: format!(
                    "read_batch returned {} results for {} block reads",
                    batch_results.len(),
                    groups.len()
                ),
                caused_by: None,
            });
        }

        let codec = self.index.compression();
        let dict = if codec == StoredCompressionCodec::ZstdDict {
            let dict_bytes = self.zstd_dict.as_deref().ok_or_else(|| {
                StoredFieldsError::DecompressionFailed {
                    block_idx: 0,
                    codec: StoredCompressionCodec::ZstdDict,
                    reason: "missing zstd dictionary for ZstdDict section".to_owned(),
                }
            })?;
            Some(self.zstd_prepared.get(dict_bytes).map_err(|reason| {
                StoredFieldsError::DecompressionFailed {
                    block_idx: 0,
                    codec: StoredCompressionCodec::ZstdDict,
                    reason: format!("failed to load zstd dictionary: {reason}"),
                }
            })?)
        } else {
            None
        };
        let lz4_dict: Option<&[u8]> = if codec == StoredCompressionCodec::Lz4Dict {
            Some(self.lz4_dict.as_deref().ok_or_else(|| {
                StoredFieldsError::DecompressionFailed {
                    block_idx: 0,
                    codec: StoredCompressionCodec::Lz4Dict,
                    reason: "missing lz4 dictionary for Lz4Dict section".to_owned(),
                }
            })?)
        } else {
            None
        };
        // One decompression context and one LZ4 buffer serve every block of this fetch.
        let mut zstd = zstd_ctx::FetchCtx::new();
        let mut lz4: Option<Lz4Scratch> = None;
        for (group, (read_res, buf)) in groups.iter().zip(batch_results) {
            let entry = &entries[group.block_idx];
            let file_offset = self.section_offset + entry.block_offset;
            let expected_compressed = entry.compressed_len as usize;
            let got = read_res?;
            if got != expected_compressed || got > buf.len() {
                return Err(StoredFieldsError::ShortRead {
                    offset: file_offset,
                    expected: expected_compressed,
                    actual: got,
                }
                .into());
            }

            let compressed = &buf[..got];
            // Verify XXH3-64 integrity BEFORE attempting decompression.
            let actual_hash = xxh3_64(compressed);
            if actual_hash != entry.block_xxh3_64 {
                return Err(StoredFieldsError::BlockChecksumMismatch {
                    block_idx: group.block_idx,
                    expected: entry.block_xxh3_64,
                    actual: actual_hash,
                }
                .into());
            }

            let expected_uncompressed = entry.uncompressed_len as usize;
            let payload: Cow<'_, [u8]> = match codec {
                StoredCompressionCodec::None => {
                    if compressed.len() != expected_uncompressed {
                        return Err(StoredFieldsError::DecompressedLengthMismatch {
                            block_idx: group.block_idx,
                            expected: expected_uncompressed,
                            actual: compressed.len(),
                        }
                        .into());
                    }
                    Cow::Borrowed(compressed)
                }
                StoredCompressionCodec::Lz4 | StoredCompressionCodec::Lz4Dict => {
                    let raw = lz4
                        .get_or_insert_with(Lz4Scratch::take)
                        .decompress(compressed, expected_uncompressed, lz4_dict)
                        .map_err(|err| match err {
                            Lz4DecodeError::LengthMismatch { expected, actual } => {
                                StoredFieldsError::DecompressedLengthMismatch {
                                    block_idx: group.block_idx,
                                    expected,
                                    actual,
                                }
                            }
                            Lz4DecodeError::Malformed(reason) => {
                                StoredFieldsError::DecompressionFailed {
                                    block_idx: group.block_idx,
                                    codec,
                                    reason,
                                }
                            }
                        })?;
                    Cow::Borrowed(raw)
                }
                StoredCompressionCodec::Zstd => {
                    let raw = zstd
                        .decompress_plain(compressed, expected_uncompressed)
                        .map_err(|err| StoredFieldsError::DecompressionFailed {
                            block_idx: group.block_idx,
                            codec: StoredCompressionCodec::Zstd,
                            reason: err.to_string(),
                        })?;
                    if raw.len() != expected_uncompressed {
                        return Err(StoredFieldsError::DecompressedLengthMismatch {
                            block_idx: group.block_idx,
                            expected: expected_uncompressed,
                            actual: raw.len(),
                        }
                        .into());
                    }
                    Cow::Borrowed(raw)
                }
                StoredCompressionCodec::ZstdDict => {
                    let prepared = dict.ok_or_else(|| StoredFieldsError::DecompressionFailed {
                        block_idx: group.block_idx,
                        codec: StoredCompressionCodec::ZstdDict,
                        reason: "missing zstd dictionary".to_owned(),
                    })?;
                    let raw = zstd
                        .decompress_with_dict(prepared, compressed, expected_uncompressed)
                        .map_err(|err| StoredFieldsError::DecompressionFailed {
                            block_idx: group.block_idx,
                            codec: StoredCompressionCodec::ZstdDict,
                            reason: err.to_string(),
                        })?;
                    if raw.len() != expected_uncompressed {
                        return Err(StoredFieldsError::DecompressedLengthMismatch {
                            block_idx: group.block_idx,
                            expected: expected_uncompressed,
                            actual: raw.len(),
                        }
                        .into());
                    }
                    Cow::Borrowed(raw)
                }
            };

            stats.compressed_bytes_read += got as u64;
            stats.blocks_decompressed += 1;
            stats.uncompressed_bytes_decoded += payload.len() as u64;

            let decoded = DecodedBlock::parse_for_codec(
                payload.as_ref(),
                entry.doc_count,
                group.block_idx,
                codec,
            )?;
            let mut last_doc: Option<(u32, Option<Bytes>)> = None;

            for &(_, doc_id, caller_idx) in &plan[group.start..group.end] {
                if let Some((prev_doc, ref cached)) = last_doc
                    && prev_doc == doc_id
                {
                    results[caller_idx] = cached.clone();
                    continue;
                }

                let local_idx = (doc_id - entry.first_doc_id) as usize;
                let value = decoded
                    .get_doc(local_idx, group.block_idx)?
                    .map(Bytes::copy_from_slice);
                results[caller_idx] = value.clone();
                last_doc = Some((doc_id, value));
            }
        }

        Ok((results, stats))
    }
}

/// Calls `f(doc_id, source)` for every document of an in-memory canonical `QSTF` section in
/// document order, decompressing each block once.
///
/// `source` is `None` for documents stored without `_source`. The section header, block index,
/// dictionary and every block checksum are validated first. This is an internal bulk path for
/// rebuilding derived data from whole segments; it is not scoped by a [`SecurityContext`].
pub fn for_each_source_in_section(
    payload: &[u8],
    expected_doc_count: u32,
    mut f: impl FnMut(u32, Option<&[u8]>) -> QuorixResult<()>,
) -> QuorixResult<()> {
    let corrupt = |reason: String| QuorixError::StorageCorruption {
        reason,
        caused_by: None,
    };
    let header_bytes: &[u8; STORED_FIELDS_HEADER_LEN] = payload
        .get(..STORED_FIELDS_HEADER_LEN)
        .and_then(|s| s.try_into().ok())
        .ok_or_else(|| corrupt("truncated QSTF header".to_owned()))?;
    let header = StoredFieldsHeader::decode(header_bytes, payload.len() as u64)?;
    if header.doc_count != expected_doc_count {
        return Err(corrupt(format!(
            "QSTF doc_count ({}) does not match segment doc_count ({expected_doc_count})",
            header.doc_count
        )));
    }
    let index_start = header.block_index_offset as usize;
    let mut entries = Vec::with_capacity(header.block_count as usize);
    for idx in 0..header.block_count as usize {
        let start = index_start + idx * BLOCK_INDEX_ENTRY_LEN;
        let raw: &[u8; BLOCK_INDEX_ENTRY_LEN] = payload
            .get(start..start + BLOCK_INDEX_ENTRY_LEN)
            .and_then(|s| s.try_into().ok())
            .ok_or_else(|| corrupt("truncated QSTF block index entry".to_owned()))?;
        entries.push(BlockIndexEntry::decode(raw));
    }
    let index = StoredFieldsIndex::from_validated(
        header,
        entries.into_boxed_slice(),
        payload.len() as u64,
        DEFAULT_MAX_UNCOMPRESSED_BLOCK_BYTES,
    )?;
    let codec = index.compression();
    let dict = if codec.has_dictionary() && index.block_count() > 0 {
        Some(validate_zstd_dict_blob(
            payload,
            header.data_offset,
            index.entries(),
        )?)
    } else {
        None
    };
    let mut zstd_dict = match dict {
        Some(dict) if codec == StoredCompressionCodec::ZstdDict => Some(
            zstd::bulk::Decompressor::with_dictionary(dict)
                .map_err(|err| corrupt(format!("failed to load QSTF zstd dictionary: {err}")))?,
        ),
        _ => None,
    };
    let lz4_dict = dict.filter(|_| codec == StoredCompressionCodec::Lz4Dict);
    let mut lz4 = Lz4Scratch::take();

    for (block_idx, entry) in index.entries().iter().enumerate() {
        let start = entry.block_offset as usize;
        let compressed = &payload[start..start + entry.compressed_len as usize];
        let actual_hash = xxh3_64(compressed);
        if actual_hash != entry.block_xxh3_64 {
            return Err(corrupt(format!(
                "QSTF block {block_idx} XXH3-64 mismatch: stored {:#018x}, computed {actual_hash:#018x}",
                entry.block_xxh3_64
            )));
        }
        let expected = entry.uncompressed_len as usize;
        let raw: Cow<'_, [u8]> = match codec {
            StoredCompressionCodec::None => {
                if compressed.len() != expected {
                    return Err(corrupt(format!(
                        "QSTF block {block_idx} uncompressed length mismatch"
                    )));
                }
                Cow::Borrowed(compressed)
            }
            StoredCompressionCodec::Lz4 | StoredCompressionCodec::Lz4Dict => Cow::Borrowed(
                lz4.decompress(compressed, expected, lz4_dict)
                    .map_err(|err| {
                        corrupt(format!(
                            "QSTF block {block_idx} {codec} decompress failed: {err}"
                        ))
                    })?,
            ),
            StoredCompressionCodec::Zstd | StoredCompressionCodec::ZstdDict => {
                let decoded = match zstd_dict.as_mut() {
                    Some(dec) => dec.decompress(compressed, expected),
                    None => zstd::bulk::decompress(compressed, expected),
                }
                .map_err(|err| {
                    corrupt(format!(
                        "QSTF block {block_idx} {codec} decompress failed: {err}"
                    ))
                })?;
                if decoded.len() != expected {
                    return Err(corrupt(format!(
                        "QSTF block {block_idx} {codec} output length mismatch"
                    )));
                }
                Cow::Owned(decoded)
            }
        };
        let decoded = DecodedBlock::parse_for_codec(&raw, entry.doc_count, block_idx, codec)?;
        for local in 0..entry.doc_count as usize {
            f(
                entry.first_doc_id + local as u32,
                decoded.get_doc(local, block_idx)?,
            )?;
        }
    }
    Ok(())
}

async fn read_exact_into<F: RandomReadWrite>(
    file: &F,
    start_offset: u64,
    dst: &mut [u8],
    mut buf: AlignedBuf,
) -> QuorixResult<AlignedBuf> {
    let mut written = 0usize;
    while written < dst.len() {
        let want = (dst.len() - written).min(buf.cap());
        let cursor =
            start_offset
                .checked_add(written as u64)
                .ok_or(StoredFieldsError::LayoutOverflow {
                    reason: "header read cursor overflow",
                })?;
        buf.clear();
        let (read_res, returned) = file.read_at(cursor, want, buf).await;
        buf = returned;
        let got = read_res?;
        if got == 0 || got > want || got > buf.len() {
            return Err(StoredFieldsError::ShortRead {
                offset: cursor,
                expected: want,
                actual: got,
            }
            .into());
        }
        dst[written..written + got].copy_from_slice(&buf[..got]);
        written += got;
    }
    Ok(buf)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stored_fields::format::BLOCK_INDEX_ENTRY_LEN;

    #[test]
    fn stored_fields_index_lookup_block_binary_search() {
        let header = StoredFieldsHeader::new(StoredCompressionCodec::Lz4, 10, 3).expect("header");
        let entries = vec![
            BlockIndexEntry {
                first_doc_id: 0,
                doc_count: 3,
                block_offset: header.data_offset,
                compressed_len: 30,
                uncompressed_len: 30,
                block_xxh3_64: 1,
            },
            BlockIndexEntry {
                first_doc_id: 3,
                doc_count: 5,
                block_offset: header.data_offset + 30,
                compressed_len: 40,
                uncompressed_len: 40,
                block_xxh3_64: 2,
            },
            BlockIndexEntry {
                first_doc_id: 8,
                doc_count: 2,
                block_offset: header.data_offset + 70,
                compressed_len: 20,
                uncompressed_len: 20,
                block_xxh3_64: 3,
            },
        ];
        assert_eq!(header.data_offset, 40 + 3 * BLOCK_INDEX_ENTRY_LEN as u64);
        let index = StoredFieldsIndex::from_validated(
            header,
            entries.into_boxed_slice(),
            header.data_offset + 90,
            1024,
        )
        .expect("index");
        assert_eq!(index.lookup_block(0), Some(0));
        assert_eq!(index.lookup_block(2), Some(0));
        assert_eq!(index.lookup_block(3), Some(1));
        assert_eq!(index.lookup_block(7), Some(1));
        assert_eq!(index.lookup_block(8), Some(2));
        assert_eq!(index.lookup_block(9), Some(2));
        assert_eq!(index.lookup_block(10), None);
        assert_eq!(index.lookup_block(u32::MAX), None);
        assert_eq!(index.doc_count(), 10);
        assert_eq!(index.block_count(), 3);
    }
}
