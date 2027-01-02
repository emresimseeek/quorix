//! Zero-copy Section 4 (`DOC_VALUES`) reader, 1024-doc batch extraction, and direct SIMD
//! range evaluation.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`).

use std::borrow::Cow;
use std::cell::Cell;
use std::sync::OnceLock;
use std::vec;

use pulp::bytemuck;
use quorix_common::{FieldId, SELECTION_MASK_DOCS, SELECTION_MASK_WORDS};
use xxhash_rust::xxh3::xxh3_64;

use crate::doc_values::format::{
    ColumnKind, DOC_VALUES_ALIGN, DOC_VALUES_BLOCK_DOCS, DOC_VALUES_HEADER_LEN, DocValuesError,
    DocValuesSectionHeader, FIELD_COLUMN_DIR_ENTRY_LEN, FieldColumnDirEntry,
    MULTI_VALUED_BLOCK_HEADER_LEN, MultiValuedBlockHeader, NUMERIC_BLOCK_HEADER_LEN,
    NumericBlockHeader, NumericEncoding, PRESENCE_BITMAP_BYTES, SUB_BATCHES_PER_BLOCK,
    padded_offset_table_bytes, validate_directory,
};
use crate::doc_values::numeric::{
    chunk_byte_offset, compute_i64_gcd_quotient_bounds, compute_u64_gcd_quotient_bounds,
    eval_raw_f64_range_1024, eval_raw_i64_range_1024, eval_raw_u64_range_1024,
    eval_table_dict_match_chunks_1024, eval_u32_range_chunks_1024, is_i64_or_date,
    matches_f64_range, matches_i64_range, matches_u64_range, read_dict_u64, read_raw_u64,
    reconstruct_i64, reconstruct_u64, table_dict_ordinals_offset, unpack_chunk_one,
};
use crate::doc_values::presence::{
    PresenceKind, PresenceSlice, valid_doc_mask_1024, validate_bitmap_tail_zero_bytes,
};
use crate::doc_values::sorted_keyword::SortedKeywordColumnReader;
use crate::postings::{BLOCK_LEN, Bp128Codec, encoded_bytes};
use crate::qseg::{QsegReader, SectionKind};

const CHUNKS_PER_SUB_BATCH: usize = 8;

/// Zero-allocation iterator for single-valued and missing lookups, falling back to `Vec` only
/// for multi-valued documents holding `>= 2` values.
#[derive(Debug, Clone)]
pub enum DocValuesIter<T> {
    /// Document had no values for this field.
    Empty,
    /// Document held exactly one value (zero heap allocation).
    Single(Option<T>),
    /// Document held multiple values.
    Many(vec::IntoIter<T>),
}

impl<T> DocValuesIter<T> {
    /// Returns an empty iterator.
    #[must_use]
    pub const fn empty() -> Self {
        Self::Empty
    }

    /// Returns a single-value iterator without allocating.
    #[must_use]
    pub const fn single(value: T) -> Self {
        Self::Single(Some(value))
    }

    /// Returns a multi-value iterator backed by `values`.
    #[must_use]
    pub fn many(values: Vec<T>) -> Self {
        Self::Many(values.into_iter())
    }
}

impl<T> Iterator for DocValuesIter<T> {
    type Item = T;

    fn next(&mut self) -> Option<Self::Item> {
        match self {
            Self::Empty => None,
            Self::Single(opt) => opt.take(),
            Self::Many(iter) => iter.next(),
        }
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        match self {
            Self::Empty => (0, Some(0)),
            Self::Single(Some(_)) => (1, Some(1)),
            Self::Single(None) => (0, Some(0)),
            Self::Many(iter) => iter.size_hint(),
        }
    }
}

impl<T> ExactSizeIterator for DocValuesIter<T> {}

/// Transparently decodes `QDV2` (Zstd-3 wrapped `QDV1`) or returns raw `QDV1` bytes borrowed.
pub fn decode_doc_values_bytes(bytes: &[u8]) -> Result<Cow<'_, [u8]>, DocValuesError> {
    if bytes.get(..4) != Some(&b"QDV2"[..]) {
        return Ok(Cow::Borrowed(bytes));
    }
    if bytes.len() < 16 {
        return Err(DocValuesError::SectionTooShort {
            actual_len: bytes.len(),
            min_len: 16,
        });
    }
    let version = u16::from_le_bytes([bytes[4], bytes[5]]);
    let flags = u16::from_le_bytes([bytes[6], bytes[7]]);
    let raw_len = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
    let stored_crc = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
    if version != 2 || flags != 0 {
        return Err(DocValuesError::UnsupportedFormatVersion { version });
    }
    let actual_crc = quorix_storage::crc32c(&bytes[..12]);
    if stored_crc != actual_crc {
        return Err(DocValuesError::HeaderCrcMismatch {
            expected: stored_crc,
            actual: actual_crc,
        });
    }
    let decoded = zstd::bulk::decompress(&bytes[16..], raw_len).map_err(|_| {
        DocValuesError::InvalidDirectory {
            entry_idx: 0,
            reason: "QDV2 Zstd decompression failed".to_owned(),
        }
    })?;
    if decoded.len() != raw_len {
        return Err(DocValuesError::InvalidDirectory {
            entry_idx: 0,
            reason: format!(
                "QDV2 decompressed length mismatch: expected {raw_len}, got {}",
                decoded.len()
            ),
        });
    }
    Ok(Cow::Owned(decoded))
}

/// Zero-copy reader for the `QDV1` Section 4 (`DOC_VALUES`) container.
#[derive(Debug, Clone)]
pub struct DocValuesSectionReader<'a> {
    bytes: &'a [u8],
    header: DocValuesSectionHeader,
    directory: Vec<FieldColumnDirEntry>,
}

impl<'a> DocValuesSectionReader<'a> {
    /// Opens and validates a `QDV1` Section 4 container over `bytes`.
    pub fn open(bytes: &'a [u8]) -> Result<Self, DocValuesError> {
        let header = DocValuesSectionHeader::decode_slice(bytes)?;
        let mut directory = Vec::with_capacity(header.field_count as usize);
        for idx in 0..header.field_count as usize {
            let start = DOC_VALUES_HEADER_LEN + idx * FIELD_COLUMN_DIR_ENTRY_LEN;
            let raw: &[u8; FIELD_COLUMN_DIR_ENTRY_LEN] = bytes
                [start..start + FIELD_COLUMN_DIR_ENTRY_LEN]
                .try_into()
                .expect("header validated directory bounds");
            directory.push(FieldColumnDirEntry::decode(raw));
        }
        validate_directory(&header, &directory, bytes.len())?;
        Ok(Self {
            bytes,
            header,
            directory,
        })
    }

    /// Opens Section 4 from a [`QsegReader`] and checks that `doc_count` matches the segment.
    pub fn open_from_qseg(qseg: &'a QsegReader) -> Result<Self, DocValuesError> {
        let bytes = qseg
            .section_bytes(SectionKind::DocValues)
            .ok_or(DocValuesError::MissingDocValuesSection)?;
        let reader = Self::open(bytes)?;
        if reader.header.doc_count != qseg.doc_count() {
            return Err(DocValuesError::SegmentDocCountMismatch {
                segment_doc_count: qseg.doc_count(),
                section_doc_count: reader.header.doc_count,
            });
        }
        Ok(reader)
    }

    /// Returns the validated 32B [`DocValuesSectionHeader`].
    #[must_use]
    pub const fn header(&self) -> &DocValuesSectionHeader {
        &self.header
    }

    /// Returns the total segment document count.
    #[must_use]
    pub const fn doc_count(&self) -> u32 {
        self.header.doc_count
    }

    /// Returns the number of columns registered in the directory.
    #[must_use]
    pub const fn field_count(&self) -> u32 {
        self.header.field_count
    }

    /// Returns the sorted column directory entries.
    #[must_use]
    pub fn directory(&self) -> &[FieldColumnDirEntry] {
        &self.directory
    }

    /// Binary-searches the sorted directory for `field_id`.
    #[must_use]
    pub fn find_entry(&self, field_id: FieldId) -> Option<&FieldColumnDirEntry> {
        let target = field_id.as_u32();
        let idx = self
            .directory
            .binary_search_by_key(&target, |entry| entry.field_id)
            .ok()?;
        Some(&self.directory[idx])
    }

    /// Returns the raw borrowed payload bytes for `field_id` without checking its hash.
    pub fn raw_column_bytes(&self, field_id: FieldId) -> Result<&'a [u8], DocValuesError> {
        let entry = self
            .find_entry(field_id)
            .ok_or(DocValuesError::FieldNotFound {
                field_id: field_id.as_u32(),
            })?;
        let start = entry.data_offset as usize;
        let end = (entry.data_offset + entry.data_len) as usize;
        Ok(&self.bytes[start..end])
    }

    /// Recomputes and verifies `column_xxh3_64` for `field_id`.
    pub fn verify_column_checksum(&self, field_id: FieldId) -> Result<(), DocValuesError> {
        let entry = self
            .find_entry(field_id)
            .ok_or(DocValuesError::FieldNotFound {
                field_id: field_id.as_u32(),
            })?;
        let start = entry.data_offset as usize;
        let end = (entry.data_offset + entry.data_len) as usize;
        let actual = xxh3_64(&self.bytes[start..end]);
        if actual != entry.column_xxh3_64 {
            return Err(DocValuesError::ColumnChecksumMismatch {
                field_id: entry.field_id,
                expected: entry.column_xxh3_64,
                actual,
            });
        }
        Ok(())
    }

    /// Verifies `column_xxh3_64` across every directory entry.
    pub fn verify_all_columns(&self) -> Result<(), DocValuesError> {
        for entry in &self.directory {
            let start = entry.data_offset as usize;
            let end = (entry.data_offset + entry.data_len) as usize;
            let actual = xxh3_64(&self.bytes[start..end]);
            if actual != entry.column_xxh3_64 {
                return Err(DocValuesError::ColumnChecksumMismatch {
                    field_id: entry.field_id,
                    expected: entry.column_xxh3_64,
                    actual,
                });
            }
        }
        Ok(())
    }

    /// Verifies checksum and opens a zero-copy [`NumericColumnReader`] using the host's detected
    /// [`Bp128Codec`].
    pub fn open_numeric_column(
        &self,
        field_id: FieldId,
    ) -> Result<NumericColumnReader<'a>, DocValuesError> {
        self.open_numeric_column_with_codec(field_id, Bp128Codec::new())
    }

    /// Verifies checksum and opens a zero-copy [`NumericColumnReader`] pinned to `codec`.
    pub fn open_numeric_column_with_codec(
        &self,
        field_id: FieldId,
        codec: Bp128Codec,
    ) -> Result<NumericColumnReader<'a>, DocValuesError> {
        let entry = *self
            .find_entry(field_id)
            .ok_or(DocValuesError::FieldNotFound {
                field_id: field_id.as_u32(),
            })?;
        let kind = entry.kind()?;
        if !kind.is_numeric_like() {
            return Err(DocValuesError::ColumnKindMismatch {
                field_id: entry.field_id,
                expected: "numeric/date/boolean",
                found: kind,
            });
        }
        let start = entry.data_offset as usize;
        let end = (entry.data_offset + entry.data_len) as usize;
        let col_bytes = &self.bytes[start..end];
        let actual_hash = xxh3_64(col_bytes);
        if actual_hash != entry.column_xxh3_64 {
            return Err(DocValuesError::ColumnChecksumMismatch {
                field_id: entry.field_id,
                expected: entry.column_xxh3_64,
                actual: actual_hash,
            });
        }

        let block_offsets = parse_and_validate_block_offsets(
            col_bytes,
            entry.block_count as usize,
            entry.field_id,
        )?;
        Ok(NumericColumnReader {
            field_id,
            column_kind: kind,
            multi_valued: entry.is_multi_valued(),
            doc_count: self.header.doc_count,
            data_offset: entry.data_offset,
            data_len: entry.data_len,
            col_bytes,
            block_offsets: Cow::Owned(block_offsets),
            window_bounds: Cow::Borrowed(&[]),
            lazy_window_index: None,
            lazy_dict_stats: None,
            codec,
            open_block: Cell::new(None),
        })
    }

    /// Parses and validates `block_offsets` for a numeric column directory entry.
    pub(crate) fn parse_numeric_block_offsets(
        &self,
        entry: &FieldColumnDirEntry,
    ) -> Result<Box<[u64]>, DocValuesError> {
        let start = entry.data_offset as usize;
        let end = (entry.data_offset + entry.data_len) as usize;
        let col_bytes = &self.bytes[start..end];
        parse_and_validate_block_offsets(col_bytes, entry.block_count as usize, entry.field_id)
            .map(Vec::into_boxed_slice)
    }

    /// Builds in-memory per-1024-doc-window sortable min/max bounds for a single-valued
    /// numeric/date column at segment open time (no on-disk format change).
    ///
    /// Returns an empty slice for multi-valued columns, boolean columns, or empty segments.
    pub(crate) fn parse_numeric_window_bounds(
        &self,
        entry: &FieldColumnDirEntry,
        column_kind: ColumnKind,
        block_offsets: &'a [u64],
    ) -> Result<Box<[NumericWindowBounds]>, DocValuesError> {
        if entry.is_multi_valued()
            || !matches!(
                column_kind,
                ColumnKind::NumericI64
                    | ColumnKind::NumericU64
                    | ColumnKind::NumericF64
                    | ColumnKind::DateMillis
            )
            || self.header.doc_count == 0
            || block_offsets.len() < 2
        {
            return Ok(Box::new([]));
        }
        let reader = Self::open_numeric_column_cached(
            self.bytes,
            self.header.doc_count,
            entry,
            column_kind,
            block_offsets,
            &[],
        );
        reader.compute_all_window_bounds()
    }

    /// Opens a zero-copy [`NumericColumnReader`] from a pre-validated directory entry,
    /// cached `block_offsets`, and optional precomputed per-1024-doc `window_bounds` without
    /// re-hashing `column_xxh3_64` or allocating.
    pub(crate) fn open_numeric_column_cached(
        bytes: &'a [u8],
        doc_count: u32,
        entry: &FieldColumnDirEntry,
        column_kind: ColumnKind,
        block_offsets: &'a [u64],
        window_bounds: &'a [NumericWindowBounds],
    ) -> NumericColumnReader<'a> {
        let start = entry.data_offset as usize;
        let end = (entry.data_offset + entry.data_len) as usize;
        NumericColumnReader {
            field_id: FieldId::new(entry.field_id),
            column_kind,
            multi_valued: entry.is_multi_valued(),
            doc_count,
            data_offset: entry.data_offset,
            data_len: entry.data_len,
            col_bytes: &bytes[start..end],
            block_offsets: Cow::Borrowed(block_offsets),
            window_bounds: Cow::Borrowed(window_bounds),
            lazy_window_index: None,
            lazy_dict_stats: None,
            codec: Bp128Codec::new(),
            open_block: Cell::new(None),
        }
    }

    /// Opens a zero-copy [`NumericColumnReader`] whose per-1024-doc bounds, sortedness flag, and
    /// optional `TABLE_DICT` block/segment counts are built lazily on first use.
    pub(crate) fn open_numeric_column_lazy(
        bytes: &'a [u8],
        doc_count: u32,
        entry: &FieldColumnDirEntry,
        column_kind: ColumnKind,
        block_offsets: &'a [u64],
        lazy_window_index: &'a OnceLock<Option<Box<NumericWindowIndex>>>,
        lazy_dict_stats: &'a OnceLock<Option<Box<TableDictStats>>>,
    ) -> NumericColumnReader<'a> {
        let start = entry.data_offset as usize;
        let end = (entry.data_offset + entry.data_len) as usize;
        NumericColumnReader {
            field_id: FieldId::new(entry.field_id),
            column_kind,
            multi_valued: entry.is_multi_valued(),
            doc_count,
            data_offset: entry.data_offset,
            data_len: entry.data_len,
            col_bytes: &bytes[start..end],
            block_offsets: Cow::Borrowed(block_offsets),
            window_bounds: Cow::Borrowed(&[]),
            lazy_window_index: Some(lazy_window_index),
            lazy_dict_stats: Some(lazy_dict_stats),
            codec: Bp128Codec::new(),
            open_block: Cell::new(None),
        }
    }

    /// Opens a zero-copy [`SortedKeywordColumnReader`] from a pre-validated directory entry
    /// without re-hashing `column_xxh3_64`.
    pub(crate) fn sorted_keyword_column_unverified(
        bytes: &'a [u8],
        doc_count: u32,
        entry: &FieldColumnDirEntry,
    ) -> Result<SortedKeywordColumnReader<'a>, DocValuesError> {
        let start = entry.data_offset as usize;
        let end = (entry.data_offset + entry.data_len) as usize;
        SortedKeywordColumnReader::open_with_codec(
            FieldId::new(entry.field_id),
            doc_count,
            entry.is_multi_valued(),
            entry.block_count,
            entry.data_offset,
            entry.data_len,
            &bytes[start..end],
            Bp128Codec::new(),
        )
    }

    /// Verifies checksum and opens a zero-copy [`SortedKeywordColumnReader`] using the host's
    /// detected [`Bp128Codec`].
    pub fn sorted_keyword_column(
        &self,
        field_id: FieldId,
    ) -> Result<SortedKeywordColumnReader<'a>, DocValuesError> {
        self.sorted_keyword_column_with_codec(field_id, Bp128Codec::new())
    }

    /// Verifies checksum and opens a zero-copy [`SortedKeywordColumnReader`] pinned to `codec`.
    pub fn sorted_keyword_column_with_codec(
        &self,
        field_id: FieldId,
        codec: Bp128Codec,
    ) -> Result<SortedKeywordColumnReader<'a>, DocValuesError> {
        let entry = *self
            .find_entry(field_id)
            .ok_or(DocValuesError::FieldNotFound {
                field_id: field_id.as_u32(),
            })?;
        let kind = entry.kind()?;
        if kind != ColumnKind::SortedKeyword {
            return Err(DocValuesError::ColumnKindMismatch {
                field_id: entry.field_id,
                expected: "sorted_keyword",
                found: kind,
            });
        }
        let start = entry.data_offset as usize;
        let end = (entry.data_offset + entry.data_len) as usize;
        let col_bytes = &self.bytes[start..end];
        let actual_hash = xxh3_64(col_bytes);
        if actual_hash != entry.column_xxh3_64 {
            return Err(DocValuesError::ColumnChecksumMismatch {
                field_id: entry.field_id,
                expected: entry.column_xxh3_64,
                actual: actual_hash,
            });
        }
        SortedKeywordColumnReader::open_with_codec(
            field_id,
            self.header.doc_count,
            entry.is_multi_valued(),
            entry.block_count,
            entry.data_offset,
            entry.data_len,
            col_bytes,
            codec,
        )
    }
}

fn parse_and_validate_block_offsets(
    col_bytes: &[u8],
    block_count: usize,
    field_id: u32,
) -> Result<Vec<u64>, DocValuesError> {
    if block_count == 0 {
        return Ok(Vec::new());
    }
    let table_padded =
        padded_offset_table_bytes(block_count).ok_or(DocValuesError::LayoutOverflow {
            reason: "block offset table overflow",
        })?;
    if col_bytes.len() < table_padded {
        return Err(DocValuesError::SectionTooShort {
            actual_len: col_bytes.len(),
            min_len: table_padded,
        });
    }
    let mut offsets = Vec::with_capacity(block_count + 1);
    for idx in 0..=block_count {
        let s = idx * 8;
        let off = u64::from_le_bytes([
            col_bytes[s],
            col_bytes[s + 1],
            col_bytes[s + 2],
            col_bytes[s + 3],
            col_bytes[s + 4],
            col_bytes[s + 5],
            col_bytes[s + 6],
            col_bytes[s + 7],
        ]);
        offsets.push(off);
    }
    if offsets[0] != table_padded as u64 {
        return Err(DocValuesError::InvalidDirectory {
            entry_idx: field_id as usize,
            reason: format!(
                "block offset[0] ({}) must equal padded table length ({table_padded})",
                offsets[0]
            ),
        });
    }
    for (block_idx, pair) in offsets.windows(2).enumerate() {
        let start = pair[0];
        let end = pair[1];
        if !start.is_multiple_of(DOC_VALUES_ALIGN as u64) {
            return Err(DocValuesError::CorruptBlock {
                block_idx,
                reason: format!("block start offset ({start}) is not 64-byte aligned"),
            });
        }
        if end <= start || end > col_bytes.len() as u64 {
            return Err(DocValuesError::CorruptBlock {
                block_idx,
                reason: format!(
                    "invalid block span {start}..{end} (column len {})",
                    col_bytes.len()
                ),
            });
        }
        if end - start < NUMERIC_BLOCK_HEADER_LEN as u64 {
            return Err(DocValuesError::CorruptBlock {
                block_idx,
                reason: format!("block span ({} bytes) smaller than 64B header", end - start),
            });
        }
    }
    if offsets[block_count] != col_bytes.len() as u64 {
        return Err(DocValuesError::CorruptBlock {
            block_idx: block_count - 1,
            reason: format!(
                "final block offset ({}) does not match column length ({})",
                offsets[block_count],
                col_bytes.len()
            ),
        });
    }
    Ok(offsets)
}

/// Zero-copy borrowed view of one decoded single-valued numeric/date/boolean block.
#[derive(Debug, Clone, Copy)]
struct SingleBlockView<'a> {
    header: NumericBlockHeader,
    presence: PresenceSlice<'a>,
    payload: &'a [u8],
    payload_section_offset: u64,
    bitmap_section_offset: Option<u64>,
}

/// Zero-copy borrowed view of one decoded multi-valued block.
struct MultiBlockView<'a> {
    header: MultiValuedBlockHeader,
    presence: PresenceSlice<'a>,
    counts_bp: &'a [u8],
    sub_offsets: Vec<u64>,
    block_bytes: &'a [u8],
    bitmap_section_offset: Option<u64>,
}

const WINDOW_FLAG_HAS_PRESENT: u8 = 1;
const WINDOW_FLAG_HAS_MISSING: u8 = 2;

/// Precomputed in-memory sortable min/max bounds for one 1024-doc Doc Values micro-batch.
///
/// Built once at segment open time from the existing `QDV1` Section 4 container (no on-disk
/// format change). Values use order-preserving sortable `u64` keys matching:
/// - `NumericI64` / `DateMillis`: `(v as u64) ^ (1 << 63)`
/// - `NumericU64`: `v`
/// - `NumericF64`: total-order IEEE-754 transform matching `f64::total_cmp`
///
/// Bounds cover all present (non-missing) documents in the window regardless of deletions or
/// DLS filtering, so pruning is strictly conservative (false keeps are possible; false skips
/// are impossible). Never expose raw bounds in user-facing responses.
/// Pair of `(bucket_index, doc_count)` entries returned by
/// [`NumericColumnReader::count_one_or_two_buckets_window_i64`].
pub type TwoBucketCounts = ((i64, u32), (i64, u32));

/// Conservative classification of a 1024-doc numeric window against an inclusive sortable range.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WindowRangeRelation {
    /// Every valid document is missing or outside the range.
    Outside,
    /// Every present value lies inside the range (missing docs, if any, must still be masked out).
    Inside,
    /// At least one value may lie inside and another outside.
    Crosses,
    /// Window bounds are unavailable or unaligned.
    Unknown,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NumericWindowBounds {
    /// Minimum sortable `u64` key among present values (`u64::MAX` when empty).
    pub min_sortable: u64,
    /// Maximum sortable `u64` key among present values (`0` when empty).
    pub max_sortable: u64,
    flags: u8,
}

impl NumericWindowBounds {
    /// Bounds for a window where every valid document is missing.
    pub const ALL_MISSING: Self = Self {
        min_sortable: u64::MAX,
        max_sortable: 0,
        flags: WINDOW_FLAG_HAS_MISSING,
    };

    /// Creates bounds from present min/max and missing flag.
    #[must_use]
    #[inline]
    pub const fn new(min_sortable: u64, max_sortable: u64, has_missing: bool) -> Self {
        let mut flags = WINDOW_FLAG_HAS_PRESENT;
        if has_missing {
            flags |= WINDOW_FLAG_HAS_MISSING;
        }
        Self {
            min_sortable,
            max_sortable,
            flags,
        }
    }

    /// Returns `true` if at least one valid document in the window has a value.
    #[must_use]
    #[inline]
    pub const fn has_present(self) -> bool {
        (self.flags & WINDOW_FLAG_HAS_PRESENT) != 0
    }

    /// Returns `true` if at least one valid document in the window is missing.
    #[must_use]
    #[inline]
    pub const fn has_missing(self) -> bool {
        (self.flags & WINDOW_FLAG_HAS_MISSING) != 0
    }

    /// Classifies this window's present values against the inclusive sortable range `[lo, hi]`.
    #[must_use]
    #[inline]
    pub const fn range_relation(self, lo: u64, hi: u64) -> WindowRangeRelation {
        if !self.has_present() {
            return WindowRangeRelation::Outside;
        }
        if self.max_sortable < lo || self.min_sortable > hi {
            WindowRangeRelation::Outside
        } else if self.min_sortable >= lo && self.max_sortable <= hi {
            WindowRangeRelation::Inside
        } else {
            WindowRangeRelation::Crosses
        }
    }

    /// Returns `true` if any document in `[base_doc, base_doc + 1024)` could compare strictly
    /// before a full Top-K heap's non-missing bottom `(bottom_sortable, bottom_seg, bottom_doc)`.
    #[must_use]
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub const fn can_beat_bottom(
        self,
        desc: bool,
        missing_first: bool,
        bottom_sortable: u64,
        seg_idx: usize,
        base_doc: u32,
        bottom_seg: usize,
        bottom_doc: u32,
    ) -> bool {
        if missing_first && self.has_missing() {
            return true;
        }
        if !self.has_present() {
            return false;
        }
        if desc {
            if self.max_sortable > bottom_sortable {
                return true;
            }
            if self.max_sortable < bottom_sortable {
                return false;
            }
        } else {
            if self.min_sortable < bottom_sortable {
                return true;
            }
            if self.min_sortable > bottom_sortable {
                return false;
            }
        }
        // Tie on sort value: break by (segment_index ASC, doc_id ASC).
        if seg_idx < bottom_seg {
            true
        } else if seg_idx > bottom_seg {
            false
        } else {
            base_doc < bottom_doc
        }
    }

    /// Returns `true` if any document in this window could compare at or after a cursor lead key
    /// (`Some(sortable)` for a finite key, `None` for `Missing`). Ties stay `true` so later sort
    /// keys and tie-breakers decide them.
    #[must_use]
    #[inline]
    pub const fn can_follow_cursor(
        self,
        desc: bool,
        missing_first: bool,
        cursor_sortable: Option<u64>,
    ) -> bool {
        let Some(cursor) = cursor_sortable else {
            return missing_first || self.has_missing();
        };
        if !missing_first && self.has_missing() {
            return true;
        }
        if !self.has_present() {
            return false;
        }
        if desc {
            self.min_sortable <= cursor
        } else {
            self.max_sortable >= cursor
        }
    }
}

/// Counts all 128 ordinals of a full `SIMD-BP128` `TABLE_DICT` chunk directly from packed bytes
/// when `bit_width` divides 32 (`0, 1, 2, 4`). Because histogram counting is order-independent,
/// the 4-lane vertical layout requires no lane shuffle and no unpacked `[u32; 128]` scratch buffer.
#[inline]
fn count_packed_table_dict_chunk(bw: u8, chunk_bytes: &[u8], ord_counts: &mut [u64; 64]) {
    match bw {
        0 => ord_counts[0] += BLOCK_LEN as u64,
        1 => {
            let w0 = u64::from_le_bytes(chunk_bytes[0..8].try_into().expect("16B chunk"));
            let w1 = u64::from_le_bytes(chunk_bytes[8..16].try_into().expect("16B chunk"));
            let ones = u64::from(w0.count_ones() + w1.count_ones());
            ord_counts[1] += ones;
            ord_counts[0] += (BLOCK_LEN as u64) - ones;
        }
        2 => {
            let mut t0 = [0_u32; 4];
            let mut t1 = [0_u32; 4];
            let mut t2 = [0_u32; 4];
            let mut t3 = [0_u32; 4];
            for &b in chunk_bytes {
                t0[(b & 3) as usize] += 1;
                t1[((b >> 2) & 3) as usize] += 1;
                t2[((b >> 4) & 3) as usize] += 1;
                t3[((b >> 6) & 3) as usize] += 1;
            }
            for i in 0..4 {
                ord_counts[i] += u64::from(t0[i] + t1[i] + t2[i] + t3[i]);
            }
        }
        4 => {
            let mut t0 = [0_u32; 16];
            let mut t1 = [0_u32; 16];
            let mut t2 = [0_u32; 16];
            let mut t3 = [0_u32; 16];
            for pair in chunk_bytes.as_chunks::<2>().0 {
                let b0 = pair[0];
                let b1 = pair[1];
                t0[(b0 & 0x0f) as usize] += 1;
                t1[(b0 >> 4) as usize] += 1;
                t2[(b1 & 0x0f) as usize] += 1;
                t3[(b1 >> 4) as usize] += 1;
            }
            for i in 0..16 {
                ord_counts[i] += u64::from(t0[i] + t1[i] + t2[i] + t3[i]);
            }
        }
        _ => unreachable!("only bit widths 0, 1, 2, 4 take the packed direct path"),
    }
}

#[inline]
const fn i64_to_sortable_u64(v: i64) -> u64 {
    (v as u64) ^ (1_u64 << 63)
}

#[inline]
const fn f64_to_sortable_u64(v: f64) -> u64 {
    let bits = v.to_bits();
    if (bits & (1_u64 << 63)) != 0 {
        !bits
    } else {
        bits ^ (1_u64 << 63)
    }
}

/// Returns `true` when 128-value chunk `chunk` (`0..8`) of a 1024-doc window holds a set bit.
#[inline]
fn chunk_selected(active_mask: &[u64; SELECTION_MASK_WORDS], chunk: usize) -> bool {
    (active_mask[chunk * 2] | active_mask[chunk * 2 + 1]) != 0
}

/// Zero-copy reader for a single numeric, date, or boolean column in Section 4 (`DOC_VALUES`).
/// Maximum flat `u16` ordinal counter entries cached per segment (~4 MiB).
const MAX_CACHED_DICT_COUNT_ENTRIES: usize = 2_000_000;

#[derive(Debug, Clone, Copy)]
struct BlockDictMeta {
    offset: u32,
    len: u16,
    present: u16,
    /// `0` = other encoding, `1` = `CONST` (or `ALL_MISSING`), `2` = `TABLE_DICT`.
    kind: u8,
}

/// Lazily computed per-4096-doc `TABLE_DICT` ordinal counts and (when every block is `CONST`,
/// `ALL_MISSING`, or `TABLE_DICT`) segment-level `(i64, u64)` totals.
#[derive(Debug)]
pub(crate) struct TableDictStats {
    blocks: Box<[BlockDictMeta]>,
    counts: Box<[u16]>,
    segment_totals: Option<Box<[(i64, u64)]>>,
    segment_present: u64,
}

/// Cached per-1024-doc numeric bounds together with whether present values are non-decreasing
/// across window boundaries, whether any window holds missing documents, and (when sorted with
/// all-missing windows) the indices of windows that contain at least one present document.
#[derive(Debug)]
pub(crate) struct NumericWindowIndex {
    pub(crate) bounds: Box<[NumericWindowBounds]>,
    pub(crate) is_sorted: bool,
    pub(crate) has_any_missing: bool,
    pub(crate) present_windows: Option<Box<[u32]>>,
}

enum SortedBucketRun {
    Bucket(i64, u64),
    Crossing(u32),
}

impl NumericWindowIndex {
    fn from_bounds(bounds: Box<[NumericWindowBounds]>) -> Self {
        let mut is_sorted = true;
        let mut has_any_missing = false;
        let mut has_all_missing = false;
        let mut prev_max: Option<u64> = None;
        for &b in bounds.iter() {
            if b.has_missing() {
                has_any_missing = true;
            }
            if !b.has_present() {
                has_all_missing = true;
                continue;
            }
            if let Some(pm) = prev_max
                && b.min_sortable < pm
            {
                is_sorted = false;
            }
            prev_max = Some(b.max_sortable);
        }
        // Keep all-missing windows out of binary searches so predicates on max_sortable stay
        // monotonic even when empty windows sit at the start, middle, or end.
        let present_windows = if is_sorted && has_all_missing {
            Some(
                bounds
                    .iter()
                    .enumerate()
                    .filter_map(|(i, b)| b.has_present().then_some(i as u32))
                    .collect::<Vec<_>>()
                    .into_boxed_slice(),
            )
        } else {
            None
        };
        Self {
            bounds,
            is_sorted,
            has_any_missing,
            present_windows,
        }
    }

    fn walk_sorted_fixed_bucket_runs_i64(
        &self,
        doc_count: u32,
        interval_ms: i64,
        offset_ms: i64,
        hard_bounds: Option<(i64, i64)>,
        mut emit: impl FnMut(SortedBucketRun),
        mut count_present_1024: impl FnMut(u32) -> Result<u32, DocValuesError>,
    ) -> Result<bool, DocValuesError> {
        if !self.is_sorted || interval_ms <= 0 {
            return Ok(false);
        }
        let bounds = &*self.bounds;
        let present = self.present_windows.as_deref();
        let n = present.map_or(bounds.len(), <[u32]>::len);
        let win_at = |idx: usize| present.map_or(idx, |pw| pw[idx] as usize);
        let (hmin, hmax) = hard_bounds.unwrap_or((i64::MIN, i64::MAX));
        let hmin_s = i64_to_sortable_u64(hmin);
        let hmax_s = i64_to_sortable_u64(hmax);
        let mut p = 0_usize;
        if hard_bounds.is_some() {
            if let Some(pw) = present {
                p = pw.partition_point(|&w| bounds[w as usize].max_sortable < hmin_s);
            } else {
                p = bounds.partition_point(|b| b.max_sortable < hmin_s);
            }
        }
        while p < n {
            let w = win_at(p);
            let bnd = bounds[w];
            if bnd.min_sortable > hmax_s {
                break;
            }
            let base_doc = (w as u32) * SELECTION_MASK_DOCS;
            if bnd.min_sortable < hmin_s || bnd.max_sortable > hmax_s {
                emit(SortedBucketRun::Crossing(base_doc));
                p += 1;
                continue;
            }
            let lo_ts = (bnd.min_sortable ^ (1_u64 << 63)) as i64;
            let hi_ts = (bnd.max_sortable ^ (1_u64 << 63)) as i64;
            let (Some(lo_shifted), Some(hi_shifted)) =
                (lo_ts.checked_sub(offset_ms), hi_ts.checked_sub(offset_ms))
            else {
                emit(SortedBucketRun::Crossing(base_doc));
                p += 1;
                continue;
            };
            let b_lo = lo_shifted.div_euclid(interval_ms);
            let b_hi = hi_shifted.div_euclid(interval_ms);
            if b_lo != b_hi {
                emit(SortedBucketRun::Crossing(base_doc));
                p += 1;
                continue;
            }
            // Highest timestamp belonging to bucket `b_lo`, clamped to `hmax`.
            let bucket_hi_ts = b_lo
                .checked_add(1)
                .and_then(|next| next.checked_mul(interval_ms))
                .and_then(|end| end.checked_add(offset_ms))
                .and_then(|end| end.checked_sub(1))
                .map_or(hmax, |hi| hi.min(hmax));
            let bucket_hi_s = i64_to_sortable_u64(bucket_hi_ts);

            // Exponential search then binary search over present windows only.
            let mut step = 1_usize;
            let mut hi = p + 1;
            while hi < n && bounds[win_at(hi)].max_sortable <= bucket_hi_s {
                hi += step;
                step <<= 1;
            }
            let search_end = hi.min(n);
            let mut lo = p + 1;
            let mut r = search_end;
            while lo < r {
                let mid = lo + (r - lo) / 2;
                if bounds[win_at(mid)].max_sortable <= bucket_hi_s {
                    lo = mid + 1;
                } else {
                    r = mid;
                }
            }
            let p_end = lo;
            let count = if !self.has_any_missing {
                let start_doc = u64::from(base_doc);
                let end_doc = u64::from((p_end as u32).saturating_mul(SELECTION_MASK_DOCS))
                    .min(u64::from(doc_count));
                end_doc.saturating_sub(start_doc)
            } else {
                let mut acc = 0_u64;
                for idx in p..p_end {
                    let win = win_at(idx);
                    let wb = bounds[win];
                    let doc = (win as u32) * SELECTION_MASK_DOCS;
                    if !wb.has_missing() {
                        acc += u64::from((doc_count - doc).min(SELECTION_MASK_DOCS));
                    } else {
                        acc += u64::from(count_present_1024(doc)?);
                    }
                }
                acc
            };
            if count > 0 {
                emit(SortedBucketRun::Bucket(b_lo, count));
            }
            p = p_end;
        }
        Ok(true)
    }
}

#[derive(Debug, Clone)]
pub struct NumericColumnReader<'a> {
    field_id: FieldId,
    column_kind: ColumnKind,
    multi_valued: bool,
    doc_count: u32,
    data_offset: u64,
    data_len: u64,
    col_bytes: &'a [u8],
    block_offsets: Cow<'a, [u64]>,
    window_bounds: Cow<'a, [NumericWindowBounds]>,
    lazy_window_index: Option<&'a OnceLock<Option<Box<NumericWindowIndex>>>>,
    lazy_dict_stats: Option<&'a OnceLock<Option<Box<TableDictStats>>>>,
    codec: Bp128Codec,
    /// Last opened single-valued block: consecutive 1024-doc windows of one 4096-doc block reuse
    /// the decoded header and validated bitmap instead of re-opening the block per window.
    open_block: Cell<Option<(usize, SingleBlockView<'a>)>>,
}

impl<'a> NumericColumnReader<'a> {
    #[inline]
    fn ensure_window_index(&self) -> Option<&NumericWindowIndex> {
        let lock = self.lazy_window_index?;
        lock.get_or_init(|| {
            if self.multi_valued
                || !matches!(
                    self.column_kind,
                    ColumnKind::NumericI64
                        | ColumnKind::NumericU64
                        | ColumnKind::NumericF64
                        | ColumnKind::DateMillis
                )
                || self.doc_count == 0
                || self.block_offsets.len() < 2
            {
                return None;
            }
            self.compute_all_window_bounds()
                .ok()
                .map(|b| Box::new(NumericWindowIndex::from_bounds(b)))
        })
        .as_deref()
    }

    #[inline]
    fn ensure_window_bounds(&self) -> Option<(&[NumericWindowBounds], bool)> {
        if let Some(idx) = self.ensure_window_index() {
            return Some((&idx.bounds, idx.is_sorted));
        }
        (!self.window_bounds.is_empty()).then_some((&*self.window_bounds, false))
    }

    fn ensure_dict_stats(&self) -> Option<&TableDictStats> {
        let lock = self.lazy_dict_stats?;
        lock.get_or_init(|| self.compute_table_dict_stats().ok().flatten())
            .as_deref()
    }

    fn compute_table_dict_stats(&self) -> Result<Option<Box<TableDictStats>>, DocValuesError> {
        if self.multi_valued
            || !is_i64_or_date(self.column_kind)
            || self.doc_count == 0
            || self.block_offsets.len() < 2
        {
            return Ok(None);
        }
        let block_count = self.block_count();
        let mut blocks = Vec::with_capacity(block_count);
        let mut counts: Vec<u16> = Vec::new();
        let mut totals: std::collections::BTreeMap<i64, u64> = std::collections::BTreeMap::new();
        let mut all_const_or_dict = true;
        let mut segment_present = 0_u64;
        let mut any_table_dict = false;

        for block_idx in 0..block_count {
            let block = self.open_single_block(block_idx)?;
            let presence_kind = block.header.presence()?;
            let valid_docs = block.header.value_count;
            let enc = block.header.encoding_kind()?;
            if presence_kind == PresenceKind::AllMissing {
                blocks.push(BlockDictMeta {
                    offset: 0,
                    len: 0,
                    present: 0,
                    kind: 1,
                });
                continue;
            }
            match enc {
                NumericEncoding::Const => {
                    let present = if presence_kind == PresenceKind::AllPresent {
                        valid_docs
                    } else {
                        let mut p = 0_u32;
                        for sub in 0..(valid_docs as usize).div_ceil(SELECTION_MASK_DOCS as usize) {
                            let sub_valid = (valid_docs as usize
                                - sub * SELECTION_MASK_DOCS as usize)
                                .min(SELECTION_MASK_DOCS as usize)
                                as u32;
                            let words = block.presence.sub_batch_words_1024(sub);
                            let vm = valid_doc_mask_1024(sub_valid);
                            p += words
                                .iter()
                                .zip(vm.iter())
                                .map(|(&a, &b)| (a & b).count_ones())
                                .sum::<u32>();
                        }
                        p
                    };
                    if all_const_or_dict && present > 0 {
                        *totals.entry(block.header.min_val).or_insert(0) += u64::from(present);
                        segment_present = segment_present.saturating_add(u64::from(present));
                    }
                    blocks.push(BlockDictMeta {
                        offset: 0,
                        len: 0,
                        present: present as u16,
                        kind: 1,
                    });
                }
                NumericEncoding::TableDict => {
                    any_table_dict = true;
                    let dlen = usize::from(block.header.dict_len);
                    if counts.len() + dlen > MAX_CACHED_DICT_COUNT_ENTRIES {
                        return Ok(None);
                    }
                    let offset =
                        u32::try_from(counts.len()).map_err(|_| DocValuesError::CorruptBlock {
                            block_idx,
                            reason: "cached dict count offset overflow".to_owned(),
                        })?;
                    let mut ord_counts = [0_u64; 64];
                    let num_sub = (valid_docs as usize).div_ceil(SELECTION_MASK_DOCS as usize);
                    let ord_off = table_dict_ordinals_offset(block.header.dict_len);
                    let ord_bytes = block.payload.get(ord_off..).ok_or_else(|| {
                        DocValuesError::CorruptBlock {
                            block_idx,
                            reason: "truncated TABLE_DICT ordinal stream".to_owned(),
                        }
                    })?;
                    let dict_bytes = block.payload.get(..dlen * 8).ok_or_else(|| {
                        DocValuesError::CorruptBlock {
                            block_idx,
                            reason: "truncated TABLE_DICT dictionary".to_owned(),
                        }
                    })?;
                    let active_chunks = (valid_docs as usize).div_ceil(BLOCK_LEN);
                    for sub in 0..num_sub {
                        let sub_start = sub * SELECTION_MASK_DOCS as usize;
                        let sub_valid =
                            (valid_docs as usize - sub_start).min(SELECTION_MASK_DOCS as usize);
                        let vm = valid_doc_mask_1024(sub_valid as u32);
                        let pres_mask = if presence_kind == PresenceKind::AllPresent {
                            vm
                        } else {
                            let words = block.presence.sub_batch_words_1024(sub);
                            let mut out = [0_u64; SELECTION_MASK_WORDS];
                            for i in 0..SELECTION_MASK_WORDS {
                                out[i] = words[i] & vm[i];
                            }
                            out
                        };
                        self.accumulate_table_dict_sub_batch_into(
                            &block.header,
                            ord_bytes,
                            sub,
                            sub_valid,
                            active_chunks,
                            &pres_mask,
                            block_idx,
                            &mut ord_counts,
                        )?;
                    }
                    if let Some((bad_off, _)) = ord_counts[dlen..]
                        .iter()
                        .enumerate()
                        .find(|&(_, &cnt)| cnt != 0)
                    {
                        return Err(DocValuesError::DictOrdinalOutOfBounds {
                            block_idx,
                            ordinal: (dlen + bad_off) as u32,
                            dict_len: block.header.dict_len,
                        });
                    }
                    let mut present = 0_u64;
                    for (ord, raw) in dict_bytes.as_chunks::<8>().0.iter().enumerate() {
                        let cnt = ord_counts[ord];
                        counts.push(cnt as u16);
                        present += cnt;
                        if all_const_or_dict && cnt > 0 {
                            let bytes: [u8; 8] = *raw;
                            let val = u64::from_le_bytes(bytes) as i64;
                            *totals.entry(val).or_insert(0) += cnt;
                        }
                    }
                    if all_const_or_dict {
                        segment_present = segment_present.saturating_add(present);
                    }
                    blocks.push(BlockDictMeta {
                        offset,
                        len: dlen as u16,
                        present: present as u16,
                        kind: 2,
                    });
                }
                NumericEncoding::GcdForBp | NumericEncoding::Raw64B => {
                    all_const_or_dict = false;
                    blocks.push(BlockDictMeta {
                        offset: 0,
                        len: 0,
                        present: 0,
                        kind: 0,
                    });
                }
            }
        }
        if !any_table_dict && !all_const_or_dict {
            return Ok(None);
        }
        let segment_totals = all_const_or_dict.then(|| totals.into_iter().collect());
        Ok(Some(Box::new(TableDictStats {
            blocks: blocks.into_boxed_slice(),
            counts: counts.into_boxed_slice(),
            segment_totals,
            segment_present,
        })))
    }

    #[allow(clippy::too_many_arguments)]
    fn accumulate_table_dict_sub_batch_into(
        &self,
        header: &NumericBlockHeader,
        ord_bytes: &[u8],
        sub_batch: usize,
        block_valid: usize,
        active_chunks: usize,
        out_presence: &[u64; SELECTION_MASK_WORDS],
        block_idx: usize,
        ord_counts: &mut [u64; 64],
    ) -> Result<(), DocValuesError> {
        let first_chunk = sub_batch * CHUNKS_PER_SUB_BATCH;
        let mut unpack_mask = [0_u64; SELECTION_MASK_WORDS];
        let mut any_unpack = false;
        let mut bp_off = chunk_byte_offset(&header.chunk_bit_widths, first_chunk);

        for c in 0..CHUNKS_PER_SUB_BATCH {
            let chunk_idx = first_chunk + c;
            if chunk_idx >= active_chunks {
                break;
            }
            let c_base = c * BLOCK_LEN;
            if c_base >= block_valid {
                break;
            }
            let bw = header.chunk_bit_widths[chunk_idx];
            let chunk_len = encoded_bytes(bw);
            let w0 = out_presence[c * 2];
            let w1 = out_presence[c * 2 + 1];
            if w0 == 0 && w1 == 0 {
                bp_off += chunk_len;
                continue;
            }
            let take = (block_valid - c_base).min(BLOCK_LEN);
            if w0 == u64::MAX && w1 == u64::MAX && take == BLOCK_LEN && matches!(bw, 0 | 1 | 2 | 4)
            {
                let slice = ord_bytes.get(bp_off..bp_off + chunk_len).ok_or_else(|| {
                    DocValuesError::CorruptBlock {
                        block_idx,
                        reason: "truncated SIMD-BP128 sub-batch payload".to_owned(),
                    }
                })?;
                count_packed_table_dict_chunk(bw, slice, ord_counts);
            } else {
                unpack_mask[c * 2] = w0;
                unpack_mask[c * 2 + 1] = w1;
                any_unpack = true;
            }
            bp_off += chunk_len;
        }

        if any_unpack {
            let chunks = self.unpack_selected_sub_batch_chunks(
                header,
                ord_bytes,
                sub_batch,
                block_idx,
                &unpack_mask,
            )?;
            let mut c0 = [0_u32; 64];
            let mut c1 = [0_u32; 64];
            let mut c2 = [0_u32; 64];
            let mut c3 = [0_u32; 64];
            for (c, chunk) in chunks.iter().enumerate() {
                let c_base = c * BLOCK_LEN;
                if c_base >= block_valid {
                    break;
                }
                let w0 = unpack_mask[c * 2];
                let w1 = unpack_mask[c * 2 + 1];
                if w0 == 0 && w1 == 0 {
                    continue;
                }
                let take = (block_valid - c_base).min(BLOCK_LEN);
                let src = &chunk[..take];
                for (wi, &word) in [w0, w1].iter().enumerate() {
                    let base = wi << 6;
                    if word == u64::MAX && base + 64 <= take {
                        let slice = &src[base..base + 64];
                        for q in slice.as_chunks::<4>().0 {
                            c0[(q[0] & 63) as usize] += 1;
                            c1[(q[1] & 63) as usize] += 1;
                            c2[(q[2] & 63) as usize] += 1;
                            c3[(q[3] & 63) as usize] += 1;
                        }
                        continue;
                    }
                    let mut w = word;
                    while w != 0 {
                        let bit = w.trailing_zeros() as usize;
                        let idx = base + bit;
                        if idx < take {
                            ord_counts[(src[idx] & 63) as usize] += 1;
                        }
                        w &= w - 1;
                    }
                }
            }
            for i in 0..64 {
                ord_counts[i] += u64::from(c0[i] + c1[i] + c2[i] + c3[i]);
            }
        }
        Ok(())
    }

    /// Emits precomputed segment-level `(value, count)` pairs when every block is `CONST`,
    /// `ALL_MISSING`, or `TABLE_DICT`, returning the total present document count.
    pub fn accumulate_segment_terms_i64(
        &self,
        mut on_value: impl FnMut(i64, u64),
    ) -> Result<Option<u64>, DocValuesError> {
        self.ensure_single_valued()?;
        self.ensure_i64_or_date()?;
        let Some(stats) = self.ensure_dict_stats() else {
            return Ok(None);
        };
        let Some(totals) = stats.segment_totals.as_deref() else {
            return Ok(None);
        };
        for &(val, cnt) in totals {
            on_value(val, cnt);
        }
        Ok(Some(stats.segment_present))
    }

    /// Emits precomputed `(value, count)` pairs for the full 4096-doc block `block_idx` when it is
    /// `CONST`, `ALL_MISSING`, or `TABLE_DICT`, returning the present document count in the block.
    pub fn accumulate_block_terms_i64(
        &self,
        block_idx: usize,
        mut on_value: impl FnMut(i64, u64),
    ) -> Result<Option<u64>, DocValuesError> {
        self.ensure_single_valued()?;
        self.ensure_i64_or_date()?;
        let Some(stats) = self.ensure_dict_stats() else {
            return Ok(None);
        };
        let Some(&meta) = stats.blocks.get(block_idx) else {
            return Ok(None);
        };
        match meta.kind {
            1 => {
                if meta.present > 0 {
                    let block = self.open_single_block(block_idx)?;
                    on_value(block.header.min_val, u64::from(meta.present));
                }
                Ok(Some(u64::from(meta.present)))
            }
            2 => {
                let block = self.open_single_block(block_idx)?;
                let dlen = usize::from(meta.len);
                let dict_bytes =
                    block
                        .payload
                        .get(..dlen * 8)
                        .ok_or_else(|| DocValuesError::CorruptBlock {
                            block_idx,
                            reason: "truncated TABLE_DICT dictionary".to_owned(),
                        })?;
                let start = meta.offset as usize;
                let block_counts = &stats.counts[start..start + dlen];
                for (raw, &cnt) in dict_bytes.as_chunks::<8>().0.iter().zip(block_counts) {
                    if cnt > 0 {
                        let bytes: [u8; 8] = *raw;
                        on_value(u64::from_le_bytes(bytes) as i64, u64::from(cnt));
                    }
                }
                Ok(Some(u64::from(meta.present)))
            }
            _ => Ok(None),
        }
    }

    /// Walks a sorted single-valued `i64`/`DateMillis` column in O(buckets * log(windows)) using
    /// precomputed window bounds, emitting whole uniform bucket counts to `on_bucket` and calling
    /// `on_crossing_window(base_doc)` only for windows crossing a bucket or `hard_bounds` edge.
    ///
    /// Returns `Ok(false)` when window bounds are unavailable or not non-decreasing.
    pub fn for_each_sorted_fixed_bucket_runs_i64(
        &self,
        interval_ms: i64,
        offset_ms: i64,
        hard_bounds: Option<(i64, i64)>,
        mut on_bucket: impl FnMut(i64, u64),
        mut on_crossing_window: impl FnMut(u32),
    ) -> Result<bool, DocValuesError> {
        self.ensure_single_valued()?;
        self.ensure_i64_or_date()?;
        let Some(index) = self.ensure_window_index() else {
            return Ok(false);
        };
        let all_ones = [u64::MAX; SELECTION_MASK_WORDS];
        index.walk_sorted_fixed_bucket_runs_i64(
            self.doc_count,
            interval_ms,
            offset_ms,
            hard_bounds,
            |event| match event {
                SortedBucketRun::Bucket(bucket, count) => on_bucket(bucket, count),
                SortedBucketRun::Crossing(base_doc) => on_crossing_window(base_doc),
            },
            |doc| self.count_present_1024(doc, &all_ones),
        )
    }

    /// Returns precomputed sortable min/max bounds for the 1024-doc-aligned window starting at
    /// `base_doc`, or `None` if unaligned or unavailable.
    #[must_use]
    #[inline]
    pub fn window_bounds(&self, base_doc: u32) -> Option<NumericWindowBounds> {
        if !(base_doc as usize).is_multiple_of(SELECTION_MASK_DOCS as usize) {
            return None;
        }
        let win_idx = (base_doc as usize) / (SELECTION_MASK_DOCS as usize);
        let (bounds, _) = self.ensure_window_bounds()?;
        bounds.get(win_idx).copied()
    }
    /// Returns the column's [`FieldId`].
    #[must_use]
    pub const fn field_id(&self) -> FieldId {
        self.field_id
    }

    /// Returns the column's [`ColumnKind`].
    #[must_use]
    pub const fn column_kind(&self) -> ColumnKind {
        self.column_kind
    }

    /// Returns `true` when this column was encoded with `multi_valued == true`.
    #[must_use]
    pub const fn is_multi_valued(&self) -> bool {
        self.multi_valued
    }

    /// Returns the segment document count.
    #[must_use]
    pub const fn doc_count(&self) -> u32 {
        self.doc_count
    }

    /// Returns the number of top-level 4096-doc blocks.
    #[must_use]
    pub fn block_count(&self) -> usize {
        self.block_offsets.len().saturating_sub(1)
    }

    /// Returns the 64B-aligned column start offset relative to Section 4 start.
    #[must_use]
    pub const fn data_offset(&self) -> u64 {
        self.data_offset
    }

    /// Returns the column payload byte length.
    #[must_use]
    pub const fn data_len(&self) -> u64 {
        self.data_len
    }

    /// Returns the start offset of `block_idx` relative to Section 4 start (guaranteed `% 64 == 0`).
    pub fn block_section_offset(&self, block_idx: usize) -> Result<u64, DocValuesError> {
        self.check_block_idx(block_idx)?;
        Ok(self.data_offset + self.block_offsets[block_idx])
    }

    /// Returns the borrowed raw bytes for `block_idx` (including header and any alignment pad).
    pub fn raw_block_bytes(&self, block_idx: usize) -> Result<&'a [u8], DocValuesError> {
        self.check_block_idx(block_idx)?;
        let start = self.block_offsets[block_idx] as usize;
        let end = self.block_offsets[block_idx + 1] as usize;
        Ok(&self.col_bytes[start..end])
    }

    /// Decodes and validates the 64B [`NumericBlockHeader`] for a single-valued block.
    pub fn single_valued_block_header(
        &self,
        block_idx: usize,
    ) -> Result<NumericBlockHeader, DocValuesError> {
        self.ensure_single_valued()?;
        Ok(self.open_single_block(block_idx)?.header)
    }

    /// Decodes and validates the 64B [`MultiValuedBlockHeader`] for a multi-valued block.
    pub fn multi_valued_block_header(
        &self,
        block_idx: usize,
    ) -> Result<MultiValuedBlockHeader, DocValuesError> {
        self.ensure_multi_valued()?;
        Ok(self.open_multi_block(block_idx)?.header)
    }

    /// Returns the Section-4-relative offset of `block_idx`'s 512B presence `BITMAP`, if present.
    pub fn block_presence_bitmap_section_offset(
        &self,
        block_idx: usize,
    ) -> Result<Option<u64>, DocValuesError> {
        if self.multi_valued {
            Ok(self.open_multi_block(block_idx)?.bitmap_section_offset)
        } else {
            Ok(self.open_single_block(block_idx)?.bitmap_section_offset)
        }
    }

    /// Returns the Section-4-relative offset of a single-valued block's value payload.
    pub fn block_payload_section_offset(&self, block_idx: usize) -> Result<u64, DocValuesError> {
        self.ensure_single_valued()?;
        Ok(self.open_single_block(block_idx)?.payload_section_offset)
    }

    /// Returns a zero-copy `&[i64]` slice when `block_idx` is `RAW_64B` and properly aligned on a
    /// little-endian host.
    pub fn try_raw_i64_slice(&self, block_idx: usize) -> Result<Option<&'a [i64]>, DocValuesError> {
        self.ensure_single_valued()?;
        self.ensure_i64_or_date()?;
        let block = self.open_single_block(block_idx)?;
        if block.header.encoding_kind()? != NumericEncoding::Raw64B
            || block.header.presence()? == PresenceKind::AllMissing
            || !cfg!(target_endian = "little")
        {
            return Ok(None);
        }
        Ok(bytemuck::try_cast_slice::<u8, i64>(block.payload).ok())
    }

    /// Returns a zero-copy `&[u64]` slice when `block_idx` is `RAW_64B` and properly aligned on a
    /// little-endian host.
    pub fn try_raw_u64_slice(&self, block_idx: usize) -> Result<Option<&'a [u64]>, DocValuesError> {
        self.ensure_single_valued()?;
        self.ensure_kind(ColumnKind::NumericU64, "numeric_u64")?;
        let block = self.open_single_block(block_idx)?;
        if block.header.encoding_kind()? != NumericEncoding::Raw64B
            || block.header.presence()? == PresenceKind::AllMissing
            || !cfg!(target_endian = "little")
        {
            return Ok(None);
        }
        Ok(bytemuck::try_cast_slice::<u8, u64>(block.payload).ok())
    }

    /// Returns a zero-copy `&[f64]` slice when `block_idx` is `RAW_64B` and properly aligned on a
    /// little-endian host.
    pub fn try_raw_f64_slice(&self, block_idx: usize) -> Result<Option<&'a [f64]>, DocValuesError> {
        self.ensure_single_valued()?;
        self.ensure_kind(ColumnKind::NumericF64, "numeric_f64")?;
        let block = self.open_single_block(block_idx)?;
        if block.header.encoding_kind()? != NumericEncoding::Raw64B
            || block.header.presence()? == PresenceKind::AllMissing
            || !cfg!(target_endian = "little")
        {
            return Ok(None);
        }
        Ok(bytemuck::try_cast_slice::<u8, f64>(block.payload).ok())
    }

    /// Returns the raw byte slice (`0`/`1`) when a single-valued `Boolean` block uses `RAW_64B`.
    pub fn raw_bool_slice(&self, block_idx: usize) -> Result<Option<&'a [u8]>, DocValuesError> {
        self.ensure_single_valued()?;
        self.ensure_kind(ColumnKind::Boolean, "boolean")?;
        let block = self.open_single_block(block_idx)?;
        if block.header.encoding_kind()? != NumericEncoding::Raw64B
            || block.header.presence()? == PresenceKind::AllMissing
        {
            return Ok(None);
        }
        Ok(Some(block.payload))
    }

    /// Extracts up to 1024 single-valued `i64`/`DateMillis` entries starting at `base_doc`.
    ///
    /// Writes `out_presence = live_mask & presence & valid_doc_mask` and returns its popcount.
    /// `out_values[i]` is populated for every slot whose bit is set in `out_presence`.
    pub fn extract_batch_1024_i64(
        &self,
        base_doc: u32,
        live_mask: &[u64; SELECTION_MASK_WORDS],
        out_presence: &mut [u64; SELECTION_MASK_WORDS],
        out_values: &mut [i64; SELECTION_MASK_DOCS as usize],
    ) -> Result<u32, DocValuesError> {
        self.ensure_single_valued()?;
        self.ensure_i64_or_date()?;
        if base_doc >= self.doc_count {
            *out_presence = [0; SELECTION_MASK_WORDS];
            *out_values = [0; SELECTION_MASK_DOCS as usize];
            return Ok(0);
        }
        if !(base_doc as usize).is_multiple_of(SELECTION_MASK_DOCS as usize) {
            let shift = (base_doc as usize) % (SELECTION_MASK_DOCS as usize);
            let aligned0 = base_doc - shift as u32;
            let aligned1 = aligned0.saturating_add(SELECTION_MASK_DOCS);
            let (live0, live1) = split_unaligned_live_mask(live_mask, shift);
            let mut p0 = [0u64; SELECTION_MASK_WORDS];
            let mut p1 = [0u64; SELECTION_MASK_WORDS];
            let mut v0 = [0i64; SELECTION_MASK_DOCS as usize];
            let mut v1 = [0i64; SELECTION_MASK_DOCS as usize];
            if live0.iter().any(|&w| w != 0) {
                self.extract_batch_1024_i64(aligned0, &live0, &mut p0, &mut v0)?;
            }
            if aligned1 < self.doc_count && live1.iter().any(|&w| w != 0) {
                self.extract_batch_1024_i64(aligned1, &live1, &mut p1, &mut v1)?;
            }
            *out_presence = merge_unaligned_mask(&p0, &p1, shift);
            let first_len = (SELECTION_MASK_DOCS as usize) - shift;
            out_values[..first_len].copy_from_slice(&v0[shift..]);
            out_values[first_len..].copy_from_slice(&v1[..shift]);
            return Ok(out_presence.iter().map(|w| w.count_ones()).sum());
        }
        let block_idx = (base_doc as usize) / DOC_VALUES_BLOCK_DOCS;
        let sub_batch =
            ((base_doc as usize) % DOC_VALUES_BLOCK_DOCS) / (SELECTION_MASK_DOCS as usize);
        let valid_docs = (self.doc_count - base_doc).min(SELECTION_MASK_DOCS);
        let block = self.open_single_block(block_idx)?;
        let active = block.presence.and_with_live_mask_1024(
            sub_batch,
            valid_docs,
            live_mask,
            self.codec.arch(),
            out_presence,
        );
        if active == 0 {
            if block.header.presence()? == PresenceKind::AllMissing {
                *out_values = [0; SELECTION_MASK_DOCS as usize];
            }
            return Ok(0);
        }
        self.decode_single_sub_batch_i64(
            &block.header,
            block.payload,
            sub_batch,
            out_presence,
            out_values,
            block_idx,
        )?;
        Ok(active)
    }

    /// Accumulates single-valued `i64`/`DateMillis` counts for the 1024-aligned window at
    /// `base_doc` directly from `Const` or `TableDict` encodings without materializing per-doc
    /// values. Returns `Ok(None)` for unaligned windows or `GcdForBp`/`Raw64B` blocks so callers
    /// can fall back to [`Self::extract_batch_1024_i64`] (reusing the cached block header).
    pub fn accumulate_terms_batch_1024_i64(
        &self,
        base_doc: u32,
        live_mask: &[u64; SELECTION_MASK_WORDS],
        mut on_value: impl FnMut(i64, u64),
    ) -> Result<Option<u32>, DocValuesError> {
        self.ensure_single_valued()?;
        self.ensure_i64_or_date()?;
        if base_doc >= self.doc_count {
            return Ok(Some(0));
        }
        if !(base_doc as usize).is_multiple_of(SELECTION_MASK_DOCS as usize) {
            return Ok(None);
        }
        let block_idx = (base_doc as usize) / DOC_VALUES_BLOCK_DOCS;
        let sub_batch =
            ((base_doc as usize) % DOC_VALUES_BLOCK_DOCS) / (SELECTION_MASK_DOCS as usize);
        let valid_docs = (self.doc_count - base_doc).min(SELECTION_MASK_DOCS);
        let block = self.open_single_block(block_idx)?;
        let mut out_presence = [0u64; SELECTION_MASK_WORDS];
        let active = block.presence.and_with_live_mask_1024(
            sub_batch,
            valid_docs,
            live_mask,
            self.codec.arch(),
            &mut out_presence,
        );
        if active == 0 {
            return Ok(Some(0));
        }
        match block.header.encoding_kind()? {
            NumericEncoding::Const => {
                on_value(block.header.min_val, u64::from(active));
                Ok(Some(active))
            }
            NumericEncoding::TableDict => {
                let dlen = usize::from(block.header.dict_len);
                if dlen > 64 {
                    return Err(DocValuesError::CorruptBlock {
                        block_idx,
                        reason: format!("TABLE_DICT dict_len {dlen} exceeds 64"),
                    });
                }
                let dict_bytes =
                    block
                        .payload
                        .get(..dlen * 8)
                        .ok_or_else(|| DocValuesError::CorruptBlock {
                            block_idx,
                            reason: "truncated TABLE_DICT dictionary".to_owned(),
                        })?;
                let ord_off = table_dict_ordinals_offset(block.header.dict_len);
                let ord_bytes =
                    block
                        .payload
                        .get(ord_off..)
                        .ok_or_else(|| DocValuesError::CorruptBlock {
                            block_idx,
                            reason: "truncated TABLE_DICT ordinal stream".to_owned(),
                        })?;
                let base_idx = sub_batch * (SELECTION_MASK_DOCS as usize);
                let block_valid = (block.header.value_count as usize)
                    .saturating_sub(base_idx)
                    .min(SELECTION_MASK_DOCS as usize);
                let active_chunks = (block.header.value_count as usize).div_ceil(BLOCK_LEN);
                let mut ord_counts = [0_u64; 64];
                self.accumulate_table_dict_sub_batch_into(
                    &block.header,
                    ord_bytes,
                    sub_batch,
                    block_valid,
                    active_chunks,
                    &out_presence,
                    block_idx,
                    &mut ord_counts,
                )?;
                // `decode_and_validate` guarantees `bw <= table_dict_max_bit_width(dict_len) <= 6`,
                // so every unpacked ordinal is `< 64`; checking the unused tail detects corruption
                // without a second scan over the ordinals.
                if let Some((offset, _)) = ord_counts[dlen..]
                    .iter()
                    .enumerate()
                    .find(|&(_, &cnt)| cnt != 0)
                {
                    return Err(DocValuesError::DictOrdinalOutOfBounds {
                        block_idx,
                        ordinal: (dlen + offset) as u32,
                        dict_len: block.header.dict_len,
                    });
                }
                for (ord, raw) in dict_bytes.as_chunks::<8>().0.iter().enumerate() {
                    let count = ord_counts[ord];
                    if count > 0 {
                        let bytes: [u8; 8] = *raw;
                        on_value(u64::from_le_bytes(bytes) as i64, count);
                    }
                }
                Ok(Some(active))
            }
            NumericEncoding::GcdForBp | NumericEncoding::Raw64B => Ok(None),
        }
    }

    /// Returns the bucket shared by every value of the 1024-aligned window at `base_doc`, or
    /// `None` when the shortcut does not apply.
    ///
    /// The precomputed window minimum and maximum cover every stored value, so when both map to
    /// the same `Some(bucket)` under `bucket_of`, every value of the window lies in that bucket.
    /// `None` is returned for unaligned `base_doc`, unavailable bounds, windows without a
    /// present value, and windows whose minimum and maximum do not share a bucket.
    pub fn uniform_window_bucket_i64<B: Copy + PartialEq>(
        &self,
        base_doc: u32,
        bucket_of: impl Fn(i64) -> Option<B>,
    ) -> Result<Option<B>, DocValuesError> {
        self.ensure_single_valued()?;
        self.ensure_i64_or_date()?;
        if base_doc >= self.doc_count {
            return Ok(None);
        }
        let Some(bounds) = self.window_bounds(base_doc) else {
            return Ok(None);
        };
        if !bounds.has_present() {
            return Ok(None);
        }
        let min = (bounds.min_sortable ^ (1_u64 << 63)) as i64;
        let max = (bounds.max_sortable ^ (1_u64 << 63)) as i64;
        let (Some(lo_bucket), Some(hi_bucket)) = (bucket_of(min), bucket_of(max)) else {
            return Ok(None);
        };
        Ok((lo_bucket == hi_bucket).then_some(lo_bucket))
    }

    /// Counts live, present documents in the 1024-aligned window at `base_doc` when every value
    /// falls into one or two adjacent fixed-interval UTC buckets.
    ///
    /// For two-bucket windows, splits directly via SIMD range comparison on packed `GCD_FOR_BP`
    /// quotients without reconstructing `i64` values or executing per-document division.
    /// Returns `Ok(None)` when bounds are unavailable, `hard_bounds` clips the window, or the
    /// window spans more than two buckets.
    pub fn count_one_or_two_buckets_window_i64(
        &self,
        base_doc: u32,
        live_mask: &[u64; SELECTION_MASK_WORDS],
        interval_ms: i64,
        offset_ms: i64,
        hard_bounds: Option<(i64, i64)>,
    ) -> Result<Option<TwoBucketCounts>, DocValuesError> {
        self.ensure_single_valued()?;
        self.ensure_i64_or_date()?;
        if base_doc >= self.doc_count || interval_ms <= 0 {
            return Ok(Some(((0, 0), (0, 0))));
        }
        let Some(bounds) = self.window_bounds(base_doc) else {
            return Ok(None);
        };
        if !bounds.has_present() {
            return Ok(Some(((0, 0), (0, 0))));
        }
        let lo_ts = (bounds.min_sortable ^ (1_u64 << 63)) as i64;
        let hi_ts = (bounds.max_sortable ^ (1_u64 << 63)) as i64;
        if let Some((hmin, hmax)) = hard_bounds
            && (lo_ts < hmin || hi_ts > hmax)
        {
            return Ok(None);
        }
        let (Some(lo_shifted), Some(hi_shifted)) =
            (lo_ts.checked_sub(offset_ms), hi_ts.checked_sub(offset_ms))
        else {
            return Ok(None);
        };
        let b_lo = lo_shifted.div_euclid(interval_ms);
        let b_hi = hi_shifted.div_euclid(interval_ms);
        if b_lo != b_hi && b_hi != b_lo.wrapping_add(1) {
            return Ok(None);
        }
        let block_idx = (base_doc as usize) / DOC_VALUES_BLOCK_DOCS;
        let sub_batch =
            ((base_doc as usize) % DOC_VALUES_BLOCK_DOCS) / (SELECTION_MASK_DOCS as usize);
        let valid_docs = (self.doc_count - base_doc).min(SELECTION_MASK_DOCS);
        let block = self.open_single_block(block_idx)?;
        let mut active_mask = [0_u64; SELECTION_MASK_WORDS];
        let active = block.presence.and_with_live_mask_1024(
            sub_batch,
            valid_docs,
            live_mask,
            self.codec.arch(),
            &mut active_mask,
        );
        if active == 0 {
            return Ok(Some(((b_lo, 0), (b_hi, 0))));
        }
        if b_lo == b_hi {
            return Ok(Some(((b_lo, active), (b_hi, 0))));
        }
        let Some(split_ts) = b_hi
            .checked_mul(interval_ms)
            .and_then(|start| start.checked_add(offset_ms))
        else {
            return Ok(None);
        };
        let mut ge_mask = [0_u64; SELECTION_MASK_WORDS];
        let hi_count = self.eval_single_sub_batch_i64(
            &block.header,
            block.payload,
            sub_batch,
            &active_mask,
            active,
            Some(split_ts),
            None,
            true,
            true,
            &mut ge_mask,
            block_idx,
        )?;
        let lo_count = active.saturating_sub(hi_count);
        Ok(Some(((b_lo, lo_count), (b_hi, hi_count))))
    }

    /// Counts the documents of the 1024-aligned window at `base_doc` that are selected by
    /// `live_mask` and have a value, without decoding any value.
    pub fn count_present_1024(
        &self,
        base_doc: u32,
        live_mask: &[u64; SELECTION_MASK_WORDS],
    ) -> Result<u32, DocValuesError> {
        if base_doc >= self.doc_count
            || !(base_doc as usize).is_multiple_of(SELECTION_MASK_DOCS as usize)
        {
            return Ok(0);
        }
        let block_idx = (base_doc as usize) / DOC_VALUES_BLOCK_DOCS;
        let sub_batch =
            ((base_doc as usize) % DOC_VALUES_BLOCK_DOCS) / (SELECTION_MASK_DOCS as usize);
        let valid_docs = (self.doc_count - base_doc).min(SELECTION_MASK_DOCS);
        let block = self.open_single_block(block_idx)?;
        let mut presence = [0_u64; SELECTION_MASK_WORDS];
        Ok(block.presence.and_with_live_mask_1024(
            sub_batch,
            valid_docs,
            live_mask,
            self.codec.arch(),
            &mut presence,
        ))
    }

    /// Writes the raw presence mask of the 1024-aligned window at `base_doc` (masked to
    /// `valid_docs`) into `out_mask` and returns its popcount, or `Ok(None)` if unaligned.
    pub fn fill_present_words_1024(
        &self,
        base_doc: u32,
        out_mask: &mut [u64; SELECTION_MASK_WORDS],
    ) -> Result<Option<u32>, DocValuesError> {
        if base_doc >= self.doc_count
            || !(base_doc as usize).is_multiple_of(SELECTION_MASK_DOCS as usize)
        {
            *out_mask = [0; SELECTION_MASK_WORDS];
            return Ok(None);
        }
        let block_idx = (base_doc as usize) / DOC_VALUES_BLOCK_DOCS;
        let sub_batch =
            ((base_doc as usize) % DOC_VALUES_BLOCK_DOCS) / (SELECTION_MASK_DOCS as usize);
        let valid_docs = (self.doc_count - base_doc).min(SELECTION_MASK_DOCS);
        let block = self.open_single_block(block_idx)?;
        match block.presence {
            PresenceSlice::AllMissing => {
                *out_mask = [0; SELECTION_MASK_WORDS];
                Ok(Some(0))
            }
            PresenceSlice::AllPresent => {
                *out_mask = valid_doc_mask_1024(valid_docs);
                Ok(Some(valid_docs))
            }
            PresenceSlice::Bitmap(_) => {
                let bmp = block.presence.sub_batch_words_1024(sub_batch);
                let valid = valid_doc_mask_1024(valid_docs);
                let mut count = 0_u32;
                for (dst, (&b, &v)) in out_mask.iter_mut().zip(bmp.iter().zip(valid.iter())) {
                    let w = b & v;
                    *dst = w;
                    count += w.count_ones();
                }
                Ok(Some(count))
            }
        }
    }

    /// Extracts up to 1024 single-valued `u64` entries starting at `base_doc`.
    pub fn extract_batch_1024_u64(
        &self,
        base_doc: u32,
        live_mask: &[u64; SELECTION_MASK_WORDS],
        out_presence: &mut [u64; SELECTION_MASK_WORDS],
        out_values: &mut [u64; SELECTION_MASK_DOCS as usize],
    ) -> Result<u32, DocValuesError> {
        self.ensure_single_valued()?;
        self.ensure_kind(ColumnKind::NumericU64, "numeric_u64")?;
        if base_doc >= self.doc_count {
            *out_presence = [0; SELECTION_MASK_WORDS];
            *out_values = [0; SELECTION_MASK_DOCS as usize];
            return Ok(0);
        }
        if !(base_doc as usize).is_multiple_of(SELECTION_MASK_DOCS as usize) {
            let shift = (base_doc as usize) % (SELECTION_MASK_DOCS as usize);
            let aligned0 = base_doc - shift as u32;
            let aligned1 = aligned0.saturating_add(SELECTION_MASK_DOCS);
            let (live0, live1) = split_unaligned_live_mask(live_mask, shift);
            let mut p0 = [0u64; SELECTION_MASK_WORDS];
            let mut p1 = [0u64; SELECTION_MASK_WORDS];
            let mut v0 = [0u64; SELECTION_MASK_DOCS as usize];
            let mut v1 = [0u64; SELECTION_MASK_DOCS as usize];
            if live0.iter().any(|&w| w != 0) {
                self.extract_batch_1024_u64(aligned0, &live0, &mut p0, &mut v0)?;
            }
            if aligned1 < self.doc_count && live1.iter().any(|&w| w != 0) {
                self.extract_batch_1024_u64(aligned1, &live1, &mut p1, &mut v1)?;
            }
            *out_presence = merge_unaligned_mask(&p0, &p1, shift);
            let first_len = (SELECTION_MASK_DOCS as usize) - shift;
            out_values[..first_len].copy_from_slice(&v0[shift..]);
            out_values[first_len..].copy_from_slice(&v1[..shift]);
            return Ok(out_presence.iter().map(|w| w.count_ones()).sum());
        }
        let block_idx = (base_doc as usize) / DOC_VALUES_BLOCK_DOCS;
        let sub_batch =
            ((base_doc as usize) % DOC_VALUES_BLOCK_DOCS) / (SELECTION_MASK_DOCS as usize);
        let valid_docs = (self.doc_count - base_doc).min(SELECTION_MASK_DOCS);
        let block = self.open_single_block(block_idx)?;
        let active = block.presence.and_with_live_mask_1024(
            sub_batch,
            valid_docs,
            live_mask,
            self.codec.arch(),
            out_presence,
        );
        if active == 0 {
            if block.header.presence()? == PresenceKind::AllMissing {
                *out_values = [0; SELECTION_MASK_DOCS as usize];
            }
            return Ok(0);
        }
        self.decode_single_sub_batch_u64(
            &block.header,
            block.payload,
            sub_batch,
            out_presence,
            out_values,
            block_idx,
        )?;
        Ok(active)
    }

    /// Extracts up to 1024 single-valued `f64` entries starting at `base_doc`.
    pub fn extract_batch_1024_f64(
        &self,
        base_doc: u32,
        live_mask: &[u64; SELECTION_MASK_WORDS],
        out_presence: &mut [u64; SELECTION_MASK_WORDS],
        out_values: &mut [f64; SELECTION_MASK_DOCS as usize],
    ) -> Result<u32, DocValuesError> {
        self.ensure_single_valued()?;
        self.ensure_kind(ColumnKind::NumericF64, "numeric_f64")?;
        if base_doc >= self.doc_count {
            *out_presence = [0; SELECTION_MASK_WORDS];
            *out_values = [0.0; SELECTION_MASK_DOCS as usize];
            return Ok(0);
        }
        if !(base_doc as usize).is_multiple_of(SELECTION_MASK_DOCS as usize) {
            let shift = (base_doc as usize) % (SELECTION_MASK_DOCS as usize);
            let aligned0 = base_doc - shift as u32;
            let aligned1 = aligned0.saturating_add(SELECTION_MASK_DOCS);
            let (live0, live1) = split_unaligned_live_mask(live_mask, shift);
            let mut p0 = [0u64; SELECTION_MASK_WORDS];
            let mut p1 = [0u64; SELECTION_MASK_WORDS];
            let mut v0 = [0.0_f64; SELECTION_MASK_DOCS as usize];
            let mut v1 = [0.0_f64; SELECTION_MASK_DOCS as usize];
            if live0.iter().any(|&w| w != 0) {
                self.extract_batch_1024_f64(aligned0, &live0, &mut p0, &mut v0)?;
            }
            if aligned1 < self.doc_count && live1.iter().any(|&w| w != 0) {
                self.extract_batch_1024_f64(aligned1, &live1, &mut p1, &mut v1)?;
            }
            *out_presence = merge_unaligned_mask(&p0, &p1, shift);
            let first_len = (SELECTION_MASK_DOCS as usize) - shift;
            out_values[..first_len].copy_from_slice(&v0[shift..]);
            out_values[first_len..].copy_from_slice(&v1[..shift]);
            return Ok(out_presence.iter().map(|w| w.count_ones()).sum());
        }
        let block_idx = (base_doc as usize) / DOC_VALUES_BLOCK_DOCS;
        let sub_batch =
            ((base_doc as usize) % DOC_VALUES_BLOCK_DOCS) / (SELECTION_MASK_DOCS as usize);
        let valid_docs = (self.doc_count - base_doc).min(SELECTION_MASK_DOCS);
        let block = self.open_single_block(block_idx)?;
        let active = block.presence.and_with_live_mask_1024(
            sub_batch,
            valid_docs,
            live_mask,
            self.codec.arch(),
            out_presence,
        );
        if active == 0 {
            if block.header.presence()? == PresenceKind::AllMissing {
                *out_values = [0.0; SELECTION_MASK_DOCS as usize];
            }
            return Ok(0);
        }
        self.decode_single_sub_batch_f64(
            &block.header,
            block.payload,
            sub_batch,
            out_presence,
            out_values,
            block_idx,
        )?;
        Ok(active)
    }

    /// Extracts up to 1024 single-valued `bool` entries starting at `base_doc`.
    pub fn extract_batch_1024_bool(
        &self,
        base_doc: u32,
        live_mask: &[u64; SELECTION_MASK_WORDS],
        out_presence: &mut [u64; SELECTION_MASK_WORDS],
        out_values: &mut [bool; SELECTION_MASK_DOCS as usize],
    ) -> Result<u32, DocValuesError> {
        self.ensure_single_valued()?;
        self.ensure_kind(ColumnKind::Boolean, "boolean")?;
        if base_doc >= self.doc_count {
            *out_presence = [0; SELECTION_MASK_WORDS];
            *out_values = [false; SELECTION_MASK_DOCS as usize];
            return Ok(0);
        }
        if !(base_doc as usize).is_multiple_of(SELECTION_MASK_DOCS as usize) {
            let shift = (base_doc as usize) % (SELECTION_MASK_DOCS as usize);
            let aligned0 = base_doc - shift as u32;
            let aligned1 = aligned0.saturating_add(SELECTION_MASK_DOCS);
            let (live0, live1) = split_unaligned_live_mask(live_mask, shift);
            let mut p0 = [0u64; SELECTION_MASK_WORDS];
            let mut p1 = [0u64; SELECTION_MASK_WORDS];
            let mut v0 = [false; SELECTION_MASK_DOCS as usize];
            let mut v1 = [false; SELECTION_MASK_DOCS as usize];
            if live0.iter().any(|&w| w != 0) {
                self.extract_batch_1024_bool(aligned0, &live0, &mut p0, &mut v0)?;
            }
            if aligned1 < self.doc_count && live1.iter().any(|&w| w != 0) {
                self.extract_batch_1024_bool(aligned1, &live1, &mut p1, &mut v1)?;
            }
            *out_presence = merge_unaligned_mask(&p0, &p1, shift);
            let first_len = (SELECTION_MASK_DOCS as usize) - shift;
            out_values[..first_len].copy_from_slice(&v0[shift..]);
            out_values[first_len..].copy_from_slice(&v1[..shift]);
            return Ok(out_presence.iter().map(|w| w.count_ones()).sum());
        }
        let block_idx = (base_doc as usize) / DOC_VALUES_BLOCK_DOCS;
        let sub_batch =
            ((base_doc as usize) % DOC_VALUES_BLOCK_DOCS) / (SELECTION_MASK_DOCS as usize);
        let valid_docs = (self.doc_count - base_doc).min(SELECTION_MASK_DOCS);
        let block = self.open_single_block(block_idx)?;
        let active = block.presence.and_with_live_mask_1024(
            sub_batch,
            valid_docs,
            live_mask,
            self.codec.arch(),
            out_presence,
        );
        if active == 0 {
            if block.header.presence()? == PresenceKind::AllMissing {
                *out_values = [false; SELECTION_MASK_DOCS as usize];
            }
            return Ok(0);
        }
        self.decode_single_sub_batch_bool(
            &block.header,
            block.payload,
            sub_batch,
            out_presence,
            out_values,
            block_idx,
        )?;
        Ok(active)
    }

    /// Returns all `i64`/`DateMillis` values stored for `doc_id` (supports single and multi-valued).
    pub fn iter_doc_values_i64(&self, doc_id: u32) -> Result<DocValuesIter<i64>, DocValuesError> {
        self.ensure_i64_or_date()?;
        self.check_doc_id(doc_id)?;
        let block_idx = (doc_id as usize) / DOC_VALUES_BLOCK_DOCS;
        let local_doc = (doc_id as usize) % DOC_VALUES_BLOCK_DOCS;
        if !self.multi_valued {
            let block = self.open_single_block(block_idx)?;
            if !block
                .presence
                .is_present(local_doc, block.header.value_count as usize)
            {
                return Ok(DocValuesIter::empty());
            }
            let val = self.decode_single_i64_in_block(
                &block.header,
                block.payload,
                local_doc,
                block_idx,
            )?;
            return Ok(DocValuesIter::single(val));
        }
        let block = self.open_multi_block(block_idx)?;
        let Some((start, end)) = self.multi_doc_span(&block, local_doc, block_idx)? else {
            return Ok(DocValuesIter::empty());
        };
        let mut out = Vec::with_capacity((end - start) as usize);
        self.decode_multi_span_chunks(
            &block,
            start,
            end,
            block_idx,
            &mut out,
            |this, hdr, payload, s, e, bidx, dst| {
                this.decode_sub_range_i64(hdr, payload, s, e, bidx, dst)
            },
        )?;
        Ok(DocValuesIter::many(out))
    }

    /// Returns all `u64` values stored for `doc_id` (supports single and multi-valued).
    pub fn iter_doc_values_u64(&self, doc_id: u32) -> Result<DocValuesIter<u64>, DocValuesError> {
        self.ensure_kind(ColumnKind::NumericU64, "numeric_u64")?;
        self.check_doc_id(doc_id)?;
        let block_idx = (doc_id as usize) / DOC_VALUES_BLOCK_DOCS;
        let local_doc = (doc_id as usize) % DOC_VALUES_BLOCK_DOCS;
        if !self.multi_valued {
            let block = self.open_single_block(block_idx)?;
            if !block
                .presence
                .is_present(local_doc, block.header.value_count as usize)
            {
                return Ok(DocValuesIter::empty());
            }
            let val = self.decode_single_u64_in_block(
                &block.header,
                block.payload,
                local_doc,
                block_idx,
            )?;
            return Ok(DocValuesIter::single(val));
        }
        let block = self.open_multi_block(block_idx)?;
        let Some((start, end)) = self.multi_doc_span(&block, local_doc, block_idx)? else {
            return Ok(DocValuesIter::empty());
        };
        let mut out = Vec::with_capacity((end - start) as usize);
        self.decode_multi_span_chunks(
            &block,
            start,
            end,
            block_idx,
            &mut out,
            |this, hdr, payload, s, e, bidx, dst| {
                this.decode_sub_range_u64(hdr, payload, s, e, bidx, dst)
            },
        )?;
        Ok(DocValuesIter::many(out))
    }

    /// Returns all `f64` values stored for `doc_id` (supports single and multi-valued).
    pub fn iter_doc_values_f64(&self, doc_id: u32) -> Result<DocValuesIter<f64>, DocValuesError> {
        self.ensure_kind(ColumnKind::NumericF64, "numeric_f64")?;
        self.check_doc_id(doc_id)?;
        let block_idx = (doc_id as usize) / DOC_VALUES_BLOCK_DOCS;
        let local_doc = (doc_id as usize) % DOC_VALUES_BLOCK_DOCS;
        if !self.multi_valued {
            let block = self.open_single_block(block_idx)?;
            if !block
                .presence
                .is_present(local_doc, block.header.value_count as usize)
            {
                return Ok(DocValuesIter::empty());
            }
            let val = self.decode_single_f64_in_block(
                &block.header,
                block.payload,
                local_doc,
                block_idx,
            )?;
            return Ok(DocValuesIter::single(val));
        }
        let block = self.open_multi_block(block_idx)?;
        let Some((start, end)) = self.multi_doc_span(&block, local_doc, block_idx)? else {
            return Ok(DocValuesIter::empty());
        };
        let mut out = Vec::with_capacity((end - start) as usize);
        self.decode_multi_span_chunks(
            &block,
            start,
            end,
            block_idx,
            &mut out,
            |this, hdr, payload, s, e, bidx, dst| {
                this.decode_sub_range_f64(hdr, payload, s, e, bidx, dst)
            },
        )?;
        Ok(DocValuesIter::many(out))
    }

    /// Returns all `bool` values stored for `doc_id` (supports single and multi-valued).
    pub fn iter_doc_values_bool(&self, doc_id: u32) -> Result<DocValuesIter<bool>, DocValuesError> {
        self.ensure_kind(ColumnKind::Boolean, "boolean")?;
        self.check_doc_id(doc_id)?;
        let block_idx = (doc_id as usize) / DOC_VALUES_BLOCK_DOCS;
        let local_doc = (doc_id as usize) % DOC_VALUES_BLOCK_DOCS;
        if !self.multi_valued {
            let block = self.open_single_block(block_idx)?;
            if !block
                .presence
                .is_present(local_doc, block.header.value_count as usize)
            {
                return Ok(DocValuesIter::empty());
            }
            let val = self.decode_single_bool_in_block(
                &block.header,
                block.payload,
                local_doc,
                block_idx,
            )?;
            return Ok(DocValuesIter::single(val));
        }
        let block = self.open_multi_block(block_idx)?;
        let Some((start, end)) = self.multi_doc_span(&block, local_doc, block_idx)? else {
            return Ok(DocValuesIter::empty());
        };
        let mut out = Vec::with_capacity((end - start) as usize);
        self.decode_multi_span_chunks(
            &block,
            start,
            end,
            block_idx,
            &mut out,
            |this, hdr, payload, s, e, bidx, dst| {
                this.decode_sub_range_bool(hdr, payload, s, e, bidx, dst)
            },
        )?;
        Ok(DocValuesIter::many(out))
    }

    /// Invokes `f(doc_id, values)` for every live, present `i64`/`DateMillis` document in
    /// `[base_doc, base_doc + 1024)`.
    pub fn for_each_batch_1024_i64(
        &self,
        base_doc: u32,
        live_mask: &[u64; SELECTION_MASK_WORDS],
        mut f: impl FnMut(u32, &[i64]),
    ) -> Result<(), DocValuesError> {
        self.ensure_i64_or_date()?;
        if !self.multi_valued {
            let mut pres = [0u64; SELECTION_MASK_WORDS];
            let mut vals = [0i64; SELECTION_MASK_DOCS as usize];
            if self.extract_batch_1024_i64(base_doc, live_mask, &mut pres, &mut vals)? == 0 {
                return Ok(());
            }
            for_each_single_from_batch(base_doc, &pres, &vals, &mut f);
            return Ok(());
        }
        self.for_each_multi_batch_1024(base_doc, live_mask, &mut f, Self::decode_sub_range_i64)
    }

    /// Invokes `f(doc_id, values)` for every live, present `u64` document in
    /// `[base_doc, base_doc + 1024)`.
    pub fn for_each_batch_1024_u64(
        &self,
        base_doc: u32,
        live_mask: &[u64; SELECTION_MASK_WORDS],
        mut f: impl FnMut(u32, &[u64]),
    ) -> Result<(), DocValuesError> {
        self.ensure_kind(ColumnKind::NumericU64, "numeric_u64")?;
        if !self.multi_valued {
            let mut pres = [0u64; SELECTION_MASK_WORDS];
            let mut vals = [0u64; SELECTION_MASK_DOCS as usize];
            if self.extract_batch_1024_u64(base_doc, live_mask, &mut pres, &mut vals)? == 0 {
                return Ok(());
            }
            for_each_single_from_batch(base_doc, &pres, &vals, &mut f);
            return Ok(());
        }
        self.for_each_multi_batch_1024(base_doc, live_mask, &mut f, Self::decode_sub_range_u64)
    }

    /// Invokes `f(doc_id, values)` for every live, present `f64` document in
    /// `[base_doc, base_doc + 1024)`.
    pub fn for_each_batch_1024_f64(
        &self,
        base_doc: u32,
        live_mask: &[u64; SELECTION_MASK_WORDS],
        mut f: impl FnMut(u32, &[f64]),
    ) -> Result<(), DocValuesError> {
        self.ensure_kind(ColumnKind::NumericF64, "numeric_f64")?;
        if !self.multi_valued {
            let mut pres = [0u64; SELECTION_MASK_WORDS];
            let mut vals = [0.0_f64; SELECTION_MASK_DOCS as usize];
            if self.extract_batch_1024_f64(base_doc, live_mask, &mut pres, &mut vals)? == 0 {
                return Ok(());
            }
            for_each_single_from_batch(base_doc, &pres, &vals, &mut f);
            return Ok(());
        }
        self.for_each_multi_batch_1024(base_doc, live_mask, &mut f, Self::decode_sub_range_f64)
    }

    /// Invokes `f(doc_id, values)` for every live, present `bool` document in
    /// `[base_doc, base_doc + 1024)`.
    pub fn for_each_batch_1024_bool(
        &self,
        base_doc: u32,
        live_mask: &[u64; SELECTION_MASK_WORDS],
        mut f: impl FnMut(u32, &[bool]),
    ) -> Result<(), DocValuesError> {
        self.ensure_kind(ColumnKind::Boolean, "boolean")?;
        if !self.multi_valued {
            let mut pres = [0u64; SELECTION_MASK_WORDS];
            let mut vals = [false; SELECTION_MASK_DOCS as usize];
            if self.extract_batch_1024_bool(base_doc, live_mask, &mut pres, &mut vals)? == 0 {
                return Ok(());
            }
            for_each_single_from_batch(base_doc, &pres, &vals, &mut f);
            return Ok(());
        }
        self.for_each_multi_batch_1024(base_doc, live_mask, &mut f, Self::decode_sub_range_bool)
    }

    /// Directly evaluates a range predicate over `[base_doc, base_doc + 1024)` for `i64` /
    /// `DateMillis` columns (both single-valued and multi-valued), writing matching docs into
    /// `out_mask` and returning the match count.
    ///
    /// For `GCD_FOR_BP`, bounds are transformed once via exact `i128` ceiling/floor division into
    /// `[q_lo, q_hi]` and compared directly on unpacked `u32` quotients via `pulp` SIMD without
    /// reconstructing `min_val + q * gcd`.
    #[allow(clippy::too_many_arguments)]
    pub fn eval_range_1024_i64(
        &self,
        base_doc: u32,
        live_mask: &[u64; SELECTION_MASK_WORDS],
        lo: Option<i64>,
        hi: Option<i64>,
        lo_inclusive: bool,
        hi_inclusive: bool,
        out_mask: &mut [u64; SELECTION_MASK_WORDS],
    ) -> Result<u32, DocValuesError> {
        self.ensure_i64_or_date()?;
        if base_doc >= self.doc_count {
            *out_mask = [0; SELECTION_MASK_WORDS];
            return Ok(0);
        }
        if !(base_doc as usize).is_multiple_of(SELECTION_MASK_DOCS as usize) {
            let shift = (base_doc as usize) % (SELECTION_MASK_DOCS as usize);
            let aligned0 = base_doc - shift as u32;
            let aligned1 = aligned0.saturating_add(SELECTION_MASK_DOCS);
            let (live0, live1) = split_unaligned_live_mask(live_mask, shift);
            let mut m0 = [0u64; SELECTION_MASK_WORDS];
            let mut m1 = [0u64; SELECTION_MASK_WORDS];
            if live0.iter().any(|&w| w != 0) {
                self.eval_range_1024_i64(
                    aligned0,
                    &live0,
                    lo,
                    hi,
                    lo_inclusive,
                    hi_inclusive,
                    &mut m0,
                )?;
            }
            if aligned1 < self.doc_count && live1.iter().any(|&w| w != 0) {
                self.eval_range_1024_i64(
                    aligned1,
                    &live1,
                    lo,
                    hi,
                    lo_inclusive,
                    hi_inclusive,
                    &mut m1,
                )?;
            }
            *out_mask = merge_unaligned_mask(&m0, &m1, shift);
            return Ok(out_mask.iter().map(|w| w.count_ones()).sum());
        }
        let block_idx = (base_doc as usize) / DOC_VALUES_BLOCK_DOCS;
        let sub_batch =
            ((base_doc as usize) % DOC_VALUES_BLOCK_DOCS) / (SELECTION_MASK_DOCS as usize);
        let valid_docs = (self.doc_count - base_doc).min(SELECTION_MASK_DOCS);

        if !self.multi_valued {
            let block = self.open_single_block(block_idx)?;
            let mut active_mask = [0u64; SELECTION_MASK_WORDS];
            let active = block.presence.and_with_live_mask_1024(
                sub_batch,
                valid_docs,
                live_mask,
                self.codec.arch(),
                &mut active_mask,
            );
            if active == 0 {
                *out_mask = [0; SELECTION_MASK_WORDS];
                return Ok(0);
            }
            return self.eval_single_sub_batch_i64(
                &block.header,
                block.payload,
                sub_batch,
                &active_mask,
                active,
                lo,
                hi,
                lo_inclusive,
                hi_inclusive,
                out_mask,
                block_idx,
            );
        }

        let block = self.open_multi_block(block_idx)?;
        let mut active_mask = [0u64; SELECTION_MASK_WORDS];
        let active = block.presence.and_with_live_mask_1024(
            sub_batch,
            valid_docs,
            live_mask,
            self.codec.arch(),
            &mut active_mask,
        );
        if active == 0 {
            *out_mask = [0; SELECTION_MASK_WORDS];
            return Ok(0);
        }
        self.eval_multi_sub_batch_range(
            &block,
            sub_batch,
            &active_mask,
            out_mask,
            block_idx,
            |this, hdr, payload, sb, mask, active_cnt, dst, bidx| {
                this.eval_single_sub_batch_i64(
                    hdr,
                    payload,
                    sb,
                    mask,
                    active_cnt,
                    lo,
                    hi,
                    lo_inclusive,
                    hi_inclusive,
                    dst,
                    bidx,
                )
            },
        )
    }

    /// Directly evaluates a range predicate over `[base_doc, base_doc + 1024)` for `u64` columns
    /// (both single-valued and multi-valued).
    #[allow(clippy::too_many_arguments)]
    pub fn eval_range_1024_u64(
        &self,
        base_doc: u32,
        live_mask: &[u64; SELECTION_MASK_WORDS],
        lo: Option<u64>,
        hi: Option<u64>,
        lo_inclusive: bool,
        hi_inclusive: bool,
        out_mask: &mut [u64; SELECTION_MASK_WORDS],
    ) -> Result<u32, DocValuesError> {
        self.ensure_kind(ColumnKind::NumericU64, "numeric_u64")?;
        if base_doc >= self.doc_count {
            *out_mask = [0; SELECTION_MASK_WORDS];
            return Ok(0);
        }
        if !(base_doc as usize).is_multiple_of(SELECTION_MASK_DOCS as usize) {
            let shift = (base_doc as usize) % (SELECTION_MASK_DOCS as usize);
            let aligned0 = base_doc - shift as u32;
            let aligned1 = aligned0.saturating_add(SELECTION_MASK_DOCS);
            let (live0, live1) = split_unaligned_live_mask(live_mask, shift);
            let mut m0 = [0u64; SELECTION_MASK_WORDS];
            let mut m1 = [0u64; SELECTION_MASK_WORDS];
            if live0.iter().any(|&w| w != 0) {
                self.eval_range_1024_u64(
                    aligned0,
                    &live0,
                    lo,
                    hi,
                    lo_inclusive,
                    hi_inclusive,
                    &mut m0,
                )?;
            }
            if aligned1 < self.doc_count && live1.iter().any(|&w| w != 0) {
                self.eval_range_1024_u64(
                    aligned1,
                    &live1,
                    lo,
                    hi,
                    lo_inclusive,
                    hi_inclusive,
                    &mut m1,
                )?;
            }
            *out_mask = merge_unaligned_mask(&m0, &m1, shift);
            return Ok(out_mask.iter().map(|w| w.count_ones()).sum());
        }
        let block_idx = (base_doc as usize) / DOC_VALUES_BLOCK_DOCS;
        let sub_batch =
            ((base_doc as usize) % DOC_VALUES_BLOCK_DOCS) / (SELECTION_MASK_DOCS as usize);
        let valid_docs = (self.doc_count - base_doc).min(SELECTION_MASK_DOCS);

        if !self.multi_valued {
            let block = self.open_single_block(block_idx)?;
            let mut active_mask = [0u64; SELECTION_MASK_WORDS];
            let active = block.presence.and_with_live_mask_1024(
                sub_batch,
                valid_docs,
                live_mask,
                self.codec.arch(),
                &mut active_mask,
            );
            if active == 0 {
                *out_mask = [0; SELECTION_MASK_WORDS];
                return Ok(0);
            }
            return self.eval_single_sub_batch_u64(
                &block.header,
                block.payload,
                sub_batch,
                &active_mask,
                active,
                lo,
                hi,
                lo_inclusive,
                hi_inclusive,
                out_mask,
                block_idx,
            );
        }

        let block = self.open_multi_block(block_idx)?;
        let mut active_mask = [0u64; SELECTION_MASK_WORDS];
        let active = block.presence.and_with_live_mask_1024(
            sub_batch,
            valid_docs,
            live_mask,
            self.codec.arch(),
            &mut active_mask,
        );
        if active == 0 {
            *out_mask = [0; SELECTION_MASK_WORDS];
            return Ok(0);
        }
        self.eval_multi_sub_batch_range(
            &block,
            sub_batch,
            &active_mask,
            out_mask,
            block_idx,
            |this, hdr, payload, sb, mask, active_cnt, dst, bidx| {
                this.eval_single_sub_batch_u64(
                    hdr,
                    payload,
                    sb,
                    mask,
                    active_cnt,
                    lo,
                    hi,
                    lo_inclusive,
                    hi_inclusive,
                    dst,
                    bidx,
                )
            },
        )
    }

    /// Directly evaluates an IEEE-754 range predicate over `[base_doc, base_doc + 1024)` for
    /// `f64` columns (both single-valued and multi-valued).
    #[allow(clippy::too_many_arguments)]
    pub fn eval_range_1024_f64(
        &self,
        base_doc: u32,
        live_mask: &[u64; SELECTION_MASK_WORDS],
        lo: Option<f64>,
        hi: Option<f64>,
        lo_inclusive: bool,
        hi_inclusive: bool,
        out_mask: &mut [u64; SELECTION_MASK_WORDS],
    ) -> Result<u32, DocValuesError> {
        self.ensure_kind(ColumnKind::NumericF64, "numeric_f64")?;
        if base_doc >= self.doc_count {
            *out_mask = [0; SELECTION_MASK_WORDS];
            return Ok(0);
        }
        if !(base_doc as usize).is_multiple_of(SELECTION_MASK_DOCS as usize) {
            let shift = (base_doc as usize) % (SELECTION_MASK_DOCS as usize);
            let aligned0 = base_doc - shift as u32;
            let aligned1 = aligned0.saturating_add(SELECTION_MASK_DOCS);
            let (live0, live1) = split_unaligned_live_mask(live_mask, shift);
            let mut m0 = [0u64; SELECTION_MASK_WORDS];
            let mut m1 = [0u64; SELECTION_MASK_WORDS];
            if live0.iter().any(|&w| w != 0) {
                self.eval_range_1024_f64(
                    aligned0,
                    &live0,
                    lo,
                    hi,
                    lo_inclusive,
                    hi_inclusive,
                    &mut m0,
                )?;
            }
            if aligned1 < self.doc_count && live1.iter().any(|&w| w != 0) {
                self.eval_range_1024_f64(
                    aligned1,
                    &live1,
                    lo,
                    hi,
                    lo_inclusive,
                    hi_inclusive,
                    &mut m1,
                )?;
            }
            *out_mask = merge_unaligned_mask(&m0, &m1, shift);
            return Ok(out_mask.iter().map(|w| w.count_ones()).sum());
        }
        let block_idx = (base_doc as usize) / DOC_VALUES_BLOCK_DOCS;
        let sub_batch =
            ((base_doc as usize) % DOC_VALUES_BLOCK_DOCS) / (SELECTION_MASK_DOCS as usize);
        let valid_docs = (self.doc_count - base_doc).min(SELECTION_MASK_DOCS);

        if !self.multi_valued {
            let block = self.open_single_block(block_idx)?;
            let mut active_mask = [0u64; SELECTION_MASK_WORDS];
            let active = block.presence.and_with_live_mask_1024(
                sub_batch,
                valid_docs,
                live_mask,
                self.codec.arch(),
                &mut active_mask,
            );
            if active == 0 {
                *out_mask = [0; SELECTION_MASK_WORDS];
                return Ok(0);
            }
            return self.eval_single_sub_batch_f64(
                &block.header,
                block.payload,
                sub_batch,
                &active_mask,
                active,
                lo,
                hi,
                lo_inclusive,
                hi_inclusive,
                out_mask,
                block_idx,
            );
        }

        let block = self.open_multi_block(block_idx)?;
        let mut active_mask = [0u64; SELECTION_MASK_WORDS];
        let active = block.presence.and_with_live_mask_1024(
            sub_batch,
            valid_docs,
            live_mask,
            self.codec.arch(),
            &mut active_mask,
        );
        if active == 0 {
            *out_mask = [0; SELECTION_MASK_WORDS];
            return Ok(0);
        }
        self.eval_multi_sub_batch_range(
            &block,
            sub_batch,
            &active_mask,
            out_mask,
            block_idx,
            |this, hdr, payload, sb, mask, active_cnt, dst, bidx| {
                this.eval_single_sub_batch_f64(
                    hdr,
                    payload,
                    sb,
                    mask,
                    active_cnt,
                    lo,
                    hi,
                    lo_inclusive,
                    hi_inclusive,
                    dst,
                    bidx,
                )
            },
        )
    }

    fn ensure_single_valued(&self) -> Result<(), DocValuesError> {
        if self.multi_valued {
            return Err(DocValuesError::MultiValuedMismatch {
                field_id: self.field_id.as_u32(),
                expected: false,
                actual: true,
            });
        }
        Ok(())
    }

    fn ensure_multi_valued(&self) -> Result<(), DocValuesError> {
        if !self.multi_valued {
            return Err(DocValuesError::MultiValuedMismatch {
                field_id: self.field_id.as_u32(),
                expected: true,
                actual: false,
            });
        }
        Ok(())
    }

    fn ensure_i64_or_date(&self) -> Result<(), DocValuesError> {
        if !is_i64_or_date(self.column_kind) {
            return Err(DocValuesError::ColumnKindMismatch {
                field_id: self.field_id.as_u32(),
                expected: "numeric_i64 or date_millis",
                found: self.column_kind,
            });
        }
        Ok(())
    }

    fn ensure_kind(&self, expected: ColumnKind, label: &'static str) -> Result<(), DocValuesError> {
        if self.column_kind != expected {
            return Err(DocValuesError::ColumnKindMismatch {
                field_id: self.field_id.as_u32(),
                expected: label,
                found: self.column_kind,
            });
        }
        Ok(())
    }

    fn check_block_idx(&self, block_idx: usize) -> Result<(), DocValuesError> {
        if block_idx >= self.block_count() {
            return Err(DocValuesError::CorruptBlock {
                block_idx,
                reason: format!(
                    "block_idx {block_idx} out of range for block_count={}",
                    self.block_count()
                ),
            });
        }
        Ok(())
    }

    fn check_doc_id(&self, doc_id: u32) -> Result<(), DocValuesError> {
        if doc_id >= self.doc_count {
            return Err(DocValuesError::DocIdOutOfRange {
                doc_id,
                doc_count: self.doc_count,
            });
        }
        Ok(())
    }

    fn expected_block_docs(&self, block_idx: usize) -> u32 {
        let start = (block_idx * DOC_VALUES_BLOCK_DOCS) as u32;
        (self.doc_count - start).min(DOC_VALUES_BLOCK_DOCS as u32)
    }

    fn open_single_block(&self, block_idx: usize) -> Result<SingleBlockView<'a>, DocValuesError> {
        if let Some((cached_idx, view)) = self.open_block.get()
            && cached_idx == block_idx
        {
            return Ok(view);
        }
        let view = self.open_single_block_uncached(block_idx)?;
        self.open_block.set(Some((block_idx, view)));
        Ok(view)
    }

    fn open_single_block_uncached(
        &self,
        block_idx: usize,
    ) -> Result<SingleBlockView<'a>, DocValuesError> {
        self.check_block_idx(block_idx)?;
        let block_section_offset = self.data_offset + self.block_offsets[block_idx];
        let block_bytes = self.raw_block_bytes(block_idx)?;
        let hdr_arr: &[u8; NUMERIC_BLOCK_HEADER_LEN] = block_bytes
            .get(..NUMERIC_BLOCK_HEADER_LEN)
            .ok_or_else(|| DocValuesError::CorruptBlock {
                block_idx,
                reason: "truncated single-valued block header".to_owned(),
            })?
            .try_into()
            .expect("64B block header");
        let expected_docs = self.expected_block_docs(block_idx);
        let header = NumericBlockHeader::decode_and_validate(
            hdr_arr,
            self.column_kind,
            expected_docs,
            block_idx,
        )?;
        let presence_kind = header.presence()?;
        let (presence, bitmap_section_offset, payload_start) = match presence_kind {
            PresenceKind::AllPresent => (PresenceSlice::AllPresent, None, NUMERIC_BLOCK_HEADER_LEN),
            PresenceKind::AllMissing => (PresenceSlice::AllMissing, None, NUMERIC_BLOCK_HEADER_LEN),
            PresenceKind::Bitmap => {
                let bmp_end = NUMERIC_BLOCK_HEADER_LEN + PRESENCE_BITMAP_BYTES;
                let bmp_arr: &[u8; PRESENCE_BITMAP_BYTES] = block_bytes
                    .get(NUMERIC_BLOCK_HEADER_LEN..bmp_end)
                    .ok_or_else(|| DocValuesError::CorruptBlock {
                        block_idx,
                        reason: "truncated 512B presence bitmap".to_owned(),
                    })?
                    .try_into()
                    .expect("512B presence bitmap");
                validate_bitmap_tail_zero_bytes(bmp_arr, expected_docs as usize, block_idx)?;
                (
                    PresenceSlice::Bitmap(bmp_arr),
                    Some(block_section_offset + NUMERIC_BLOCK_HEADER_LEN as u64),
                    bmp_end,
                )
            }
        };
        let payload_end = payload_start
            .checked_add(header.payload_len as usize)
            .ok_or_else(|| DocValuesError::CorruptBlock {
                block_idx,
                reason: "block payload end overflow".to_owned(),
            })?;
        let payload = block_bytes.get(payload_start..payload_end).ok_or_else(|| {
            DocValuesError::CorruptBlock {
                block_idx,
                reason: format!(
                    "truncated block payload: need {payload_end} bytes, got {}",
                    block_bytes.len()
                ),
            }
        })?;
        Ok(SingleBlockView {
            header,
            presence,
            payload,
            payload_section_offset: block_section_offset + payload_start as u64,
            bitmap_section_offset,
        })
    }

    fn open_multi_block(&self, block_idx: usize) -> Result<MultiBlockView<'a>, DocValuesError> {
        self.check_block_idx(block_idx)?;
        let block_section_offset = self.data_offset + self.block_offsets[block_idx];
        let block_bytes = self.raw_block_bytes(block_idx)?;
        let hdr_arr: &[u8; MULTI_VALUED_BLOCK_HEADER_LEN] = block_bytes
            .get(..MULTI_VALUED_BLOCK_HEADER_LEN)
            .ok_or_else(|| DocValuesError::CorruptBlock {
                block_idx,
                reason: "truncated multi-valued block header".to_owned(),
            })?
            .try_into()
            .expect("64B multi block header");
        let expected_docs = self.expected_block_docs(block_idx);
        let header =
            MultiValuedBlockHeader::decode_and_validate(hdr_arr, expected_docs, block_idx)?;
        let presence_kind = header.presence()?;
        if presence_kind == PresenceKind::AllMissing {
            return Ok(MultiBlockView {
                header,
                presence: PresenceSlice::AllMissing,
                counts_bp: &[],
                sub_offsets: Vec::new(),
                block_bytes,
                bitmap_section_offset: None,
            });
        }
        let (presence, bitmap_section_offset, counts_start) = match presence_kind {
            PresenceKind::AllPresent => (
                PresenceSlice::AllPresent,
                None,
                MULTI_VALUED_BLOCK_HEADER_LEN,
            ),
            PresenceKind::Bitmap => {
                let bmp_end = MULTI_VALUED_BLOCK_HEADER_LEN + PRESENCE_BITMAP_BYTES;
                let bmp_arr: &[u8; PRESENCE_BITMAP_BYTES] = block_bytes
                    .get(MULTI_VALUED_BLOCK_HEADER_LEN..bmp_end)
                    .ok_or_else(|| DocValuesError::CorruptBlock {
                        block_idx,
                        reason: "truncated multi-valued 512B presence bitmap".to_owned(),
                    })?
                    .try_into()
                    .expect("512B presence bitmap");
                validate_bitmap_tail_zero_bytes(bmp_arr, expected_docs as usize, block_idx)?;
                (
                    PresenceSlice::Bitmap(bmp_arr),
                    Some(block_section_offset + MULTI_VALUED_BLOCK_HEADER_LEN as u64),
                    bmp_end,
                )
            }
            PresenceKind::AllMissing => unreachable!(),
        };
        let counts_len = header.counts_packed_bytes();
        let counts_end =
            counts_start
                .checked_add(counts_len)
                .ok_or_else(|| DocValuesError::CorruptBlock {
                    block_idx,
                    reason: "multi-valued counts end overflow".to_owned(),
                })?;
        let counts_bp = block_bytes.get(counts_start..counts_end).ok_or_else(|| {
            DocValuesError::CorruptBlock {
                block_idx,
                reason: "truncated multi-valued counts stream".to_owned(),
            }
        })?;

        let table_start = counts_end
            .checked_next_multiple_of(DOC_VALUES_ALIGN)
            .ok_or_else(|| DocValuesError::CorruptBlock {
                block_idx,
                reason: "multi-valued sub-block table alignment overflow".to_owned(),
            })?;
        let sub_count = header.sub_block_count as usize;
        let table_padded =
            padded_offset_table_bytes(sub_count).ok_or_else(|| DocValuesError::CorruptBlock {
                block_idx,
                reason: "multi-valued sub-block table size overflow".to_owned(),
            })?;
        let table_end =
            table_start
                .checked_add(table_padded)
                .ok_or_else(|| DocValuesError::CorruptBlock {
                    block_idx,
                    reason: "multi-valued sub-block table end overflow".to_owned(),
                })?;
        if block_bytes.len() < table_end {
            return Err(DocValuesError::CorruptBlock {
                block_idx,
                reason: "truncated multi-valued sub-block offset table".to_owned(),
            });
        }

        let mut sub_offsets = Vec::with_capacity(sub_count + 1);
        for i in 0..=sub_count {
            let s = table_start + i * 8;
            let off = u64::from_le_bytes([
                block_bytes[s],
                block_bytes[s + 1],
                block_bytes[s + 2],
                block_bytes[s + 3],
                block_bytes[s + 4],
                block_bytes[s + 5],
                block_bytes[s + 6],
                block_bytes[s + 7],
            ]);
            sub_offsets.push(off);
        }
        if sub_offsets[0] != table_end as u64 {
            return Err(DocValuesError::CorruptBlock {
                block_idx,
                reason: format!(
                    "sub_offsets[0] ({}) must equal table_end ({table_end})",
                    sub_offsets[0]
                ),
            });
        }
        for pair in sub_offsets.windows(2) {
            if !pair[0].is_multiple_of(DOC_VALUES_ALIGN as u64)
                || pair[1] <= pair[0]
                || pair[1] > block_bytes.len() as u64
            {
                return Err(DocValuesError::CorruptBlock {
                    block_idx,
                    reason: format!(
                        "invalid multi-valued sub-block span {}..{}",
                        pair[0], pair[1]
                    ),
                });
            }
        }

        Ok(MultiBlockView {
            header,
            presence,
            counts_bp,
            sub_offsets,
            block_bytes,
            bitmap_section_offset,
        })
    }

    fn open_multi_sub_block(
        &self,
        block: &MultiBlockView<'a>,
        sub_idx: usize,
        block_idx: usize,
    ) -> Result<(NumericBlockHeader, &'a [u8]), DocValuesError> {
        let sub_count = block.header.sub_block_count as usize;
        if sub_idx >= sub_count {
            return Err(DocValuesError::CorruptBlock {
                block_idx,
                reason: format!("sub_block index {sub_idx} out of range ({sub_count})"),
            });
        }
        let s = block.sub_offsets[sub_idx] as usize;
        let e = block.sub_offsets[sub_idx + 1] as usize;
        let sub_bytes = &block.block_bytes[s..e];
        let hdr_arr: &[u8; NUMERIC_BLOCK_HEADER_LEN] = sub_bytes
            .get(..NUMERIC_BLOCK_HEADER_LEN)
            .ok_or_else(|| DocValuesError::CorruptBlock {
                block_idx,
                reason: "truncated multi-valued sub-block header".to_owned(),
            })?
            .try_into()
            .expect("64B sub-block header");
        let start_val = (sub_idx * DOC_VALUES_BLOCK_DOCS) as u32;
        let expected_vals =
            (block.header.total_values - start_val).min(DOC_VALUES_BLOCK_DOCS as u32);
        let header = NumericBlockHeader::decode_and_validate(
            hdr_arr,
            self.column_kind,
            expected_vals,
            block_idx,
        )?;
        if header.presence()? != PresenceKind::AllPresent {
            return Err(DocValuesError::CorruptBlock {
                block_idx,
                reason: "multi-valued value sub-block must have ALL_PRESENT presence".to_owned(),
            });
        }
        let payload_end = NUMERIC_BLOCK_HEADER_LEN
            .checked_add(header.payload_len as usize)
            .ok_or_else(|| DocValuesError::CorruptBlock {
                block_idx,
                reason: "multi-valued sub-block payload end overflow".to_owned(),
            })?;
        let payload = sub_bytes
            .get(NUMERIC_BLOCK_HEADER_LEN..payload_end)
            .ok_or_else(|| DocValuesError::CorruptBlock {
                block_idx,
                reason: "truncated multi-valued sub-block payload".to_owned(),
            })?;
        Ok((header, payload))
    }

    fn unpack_multi_sub_batch_end_offsets(
        &self,
        block: &MultiBlockView<'a>,
        sub_batch: usize,
        block_idx: usize,
    ) -> Result<([u32; CHUNKS_PER_SUB_BATCH * BLOCK_LEN], usize), DocValuesError> {
        let active_chunks = (block.header.doc_count as usize).div_ceil(BLOCK_LEN);
        let first_chunk = sub_batch * CHUNKS_PER_SUB_BATCH;
        let end_chunk = (first_chunk + CHUNKS_PER_SUB_BATCH).min(active_chunks);
        let count_chunks = end_chunk.saturating_sub(first_chunk);
        let mut unpacked = [[0u32; BLOCK_LEN]; CHUNKS_PER_SUB_BATCH];
        let mut flat = [0u32; CHUNKS_PER_SUB_BATCH * BLOCK_LEN];
        if count_chunks == 0 {
            return Ok((flat, 0));
        }
        let bp_off = chunk_byte_offset(&block.header.count_bit_widths, first_chunk);
        let widths = &block.header.count_bit_widths[first_chunk..end_chunk];
        let bp_bytes: usize = widths.iter().map(|&bw| encoded_bytes(bw)).sum();
        let slice = block
            .counts_bp
            .get(bp_off..bp_off + bp_bytes)
            .ok_or_else(|| DocValuesError::CorruptBlock {
                block_idx,
                reason: "truncated multi-valued counts sub-batch".to_owned(),
            })?;
        let base = block.header.sub_batch_base_offsets[sub_batch];
        self.codec
            .unpack_doc_ids_batch(base, widths, slice, &mut unpacked[..count_chunks])?;
        for (c, chunk) in unpacked[..count_chunks].iter().enumerate() {
            flat[c * BLOCK_LEN..(c + 1) * BLOCK_LEN].copy_from_slice(chunk);
        }
        Ok((flat, count_chunks))
    }

    fn multi_doc_span(
        &self,
        block: &MultiBlockView<'a>,
        local_doc: usize,
        block_idx: usize,
    ) -> Result<Option<(u32, u32)>, DocValuesError> {
        if !block
            .presence
            .is_present(local_doc, block.header.doc_count as usize)
        {
            return Ok(None);
        }
        let sub_batch = local_doc / (SELECTION_MASK_DOCS as usize);
        let in_batch = local_doc % (SELECTION_MASK_DOCS as usize);
        let (end_offsets, _) =
            self.unpack_multi_sub_batch_end_offsets(block, sub_batch, block_idx)?;
        let start = if in_batch == 0 {
            block.header.sub_batch_base_offsets[sub_batch]
        } else {
            end_offsets[in_batch - 1]
        };
        let end = end_offsets[in_batch];
        if start > end || end > block.header.total_values {
            return Err(DocValuesError::CorruptBlock {
                block_idx,
                reason: format!(
                    "corrupt multi-valued doc span {start}..{end} (total_values={})",
                    block.header.total_values
                ),
            });
        }
        if start == end {
            Ok(None)
        } else {
            Ok(Some((start, end)))
        }
    }

    fn decode_multi_span_chunks<T>(
        &self,
        block: &MultiBlockView<'a>,
        start: u32,
        end: u32,
        block_idx: usize,
        out: &mut Vec<T>,
        decode_sub_range: impl Fn(
            &Self,
            &NumericBlockHeader,
            &[u8],
            usize,
            usize,
            usize,
            &mut Vec<T>,
        ) -> Result<(), DocValuesError>,
    ) -> Result<(), DocValuesError> {
        let mut cursor = start as usize;
        let limit = end as usize;
        while cursor < limit {
            let sub_idx = cursor / DOC_VALUES_BLOCK_DOCS;
            let sub_base = sub_idx * DOC_VALUES_BLOCK_DOCS;
            let sub_end = (sub_base + DOC_VALUES_BLOCK_DOCS).min(limit);
            let (hdr, payload) = self.open_multi_sub_block(block, sub_idx, block_idx)?;
            decode_sub_range(
                self,
                &hdr,
                payload,
                cursor - sub_base,
                sub_end - sub_base,
                block_idx,
                out,
            )?;
            cursor = sub_end;
        }
        Ok(())
    }

    fn decode_sub_range_i64(
        &self,
        header: &NumericBlockHeader,
        payload: &[u8],
        local_start: usize,
        local_end: usize,
        block_idx: usize,
        out: &mut Vec<i64>,
    ) -> Result<(), DocValuesError> {
        match header.encoding_kind()? {
            NumericEncoding::Const => {
                out.extend(std::iter::repeat_n(header.min_val, local_end - local_start));
            }
            NumericEncoding::GcdForBp => {
                let first_chunk = local_start / BLOCK_LEN;
                let last_chunk = (local_end - 1) / BLOCK_LEN;
                let mut bp_off = chunk_byte_offset(&header.chunk_bit_widths, first_chunk);
                let mut buf = [0u32; BLOCK_LEN];
                for (chunk_idx, &bw) in header
                    .chunk_bit_widths
                    .iter()
                    .enumerate()
                    .take(last_chunk + 1)
                    .skip(first_chunk)
                {
                    let len = encoded_bytes(bw);
                    let slice = payload.get(bp_off..bp_off + len).ok_or_else(|| {
                        DocValuesError::CorruptBlock {
                            block_idx,
                            reason: format!("truncated SIMD-BP128 chunk {chunk_idx}"),
                        }
                    })?;
                    self.codec.unpack_raw(bw, slice, &mut buf)?;
                    bp_off += len;
                    let c_base = chunk_idx * BLOCK_LEN;
                    let s = local_start.saturating_sub(c_base);
                    let e = (local_end - c_base).min(BLOCK_LEN);
                    for &q in &buf[s..e] {
                        out.push(reconstruct_i64(header.min_val, header.gcd, q, block_idx)?);
                    }
                }
            }
            NumericEncoding::TableDict => {
                let ord_off = table_dict_ordinals_offset(header.dict_len);
                let mut dict = [0i64; 64];
                for (i, slot) in dict[..usize::from(header.dict_len)].iter_mut().enumerate() {
                    *slot = read_dict_u64(payload, i) as i64;
                }
                let ord_bytes = &payload[ord_off..];
                let first_chunk = local_start / BLOCK_LEN;
                let last_chunk = (local_end - 1) / BLOCK_LEN;
                let mut bp_off = chunk_byte_offset(&header.chunk_bit_widths, first_chunk);
                let mut buf = [0u32; BLOCK_LEN];
                for (chunk_idx, &bw) in header
                    .chunk_bit_widths
                    .iter()
                    .enumerate()
                    .take(last_chunk + 1)
                    .skip(first_chunk)
                {
                    let len = encoded_bytes(bw);
                    let slice = ord_bytes.get(bp_off..bp_off + len).ok_or_else(|| {
                        DocValuesError::CorruptBlock {
                            block_idx,
                            reason: format!("truncated TABLE_DICT chunk {chunk_idx}"),
                        }
                    })?;
                    self.codec.unpack_raw(bw, slice, &mut buf)?;
                    bp_off += len;
                    let c_base = chunk_idx * BLOCK_LEN;
                    let s = local_start.saturating_sub(c_base);
                    let e = (local_end - c_base).min(BLOCK_LEN);
                    for &ord in &buf[s..e] {
                        if ord >= u32::from(header.dict_len) {
                            return Err(DocValuesError::DictOrdinalOutOfBounds {
                                block_idx,
                                ordinal: ord,
                                dict_len: header.dict_len,
                            });
                        }
                        out.push(dict[ord as usize]);
                    }
                }
            }
            NumericEncoding::Raw64B => {
                for idx in local_start..local_end {
                    out.push(read_raw_u64(payload, idx) as i64);
                }
            }
        }
        Ok(())
    }

    fn decode_sub_range_u64(
        &self,
        header: &NumericBlockHeader,
        payload: &[u8],
        local_start: usize,
        local_end: usize,
        block_idx: usize,
        out: &mut Vec<u64>,
    ) -> Result<(), DocValuesError> {
        match header.encoding_kind()? {
            NumericEncoding::Const => {
                out.extend(std::iter::repeat_n(
                    header.min_val as u64,
                    local_end - local_start,
                ));
            }
            NumericEncoding::GcdForBp => {
                let first_chunk = local_start / BLOCK_LEN;
                let last_chunk = (local_end - 1) / BLOCK_LEN;
                let mut bp_off = chunk_byte_offset(&header.chunk_bit_widths, first_chunk);
                let mut buf = [0u32; BLOCK_LEN];
                for (chunk_idx, &bw) in header
                    .chunk_bit_widths
                    .iter()
                    .enumerate()
                    .take(last_chunk + 1)
                    .skip(first_chunk)
                {
                    let len = encoded_bytes(bw);
                    let slice = payload.get(bp_off..bp_off + len).ok_or_else(|| {
                        DocValuesError::CorruptBlock {
                            block_idx,
                            reason: format!("truncated SIMD-BP128 chunk {chunk_idx}"),
                        }
                    })?;
                    self.codec.unpack_raw(bw, slice, &mut buf)?;
                    bp_off += len;
                    let c_base = chunk_idx * BLOCK_LEN;
                    let s = local_start.saturating_sub(c_base);
                    let e = (local_end - c_base).min(BLOCK_LEN);
                    for &q in &buf[s..e] {
                        out.push(reconstruct_u64(
                            header.min_val as u64,
                            header.gcd,
                            q,
                            block_idx,
                        )?);
                    }
                }
            }
            NumericEncoding::TableDict => {
                let ord_off = table_dict_ordinals_offset(header.dict_len);
                let mut dict = [0u64; 64];
                for (i, slot) in dict[..usize::from(header.dict_len)].iter_mut().enumerate() {
                    *slot = read_dict_u64(payload, i);
                }
                let ord_bytes = &payload[ord_off..];
                let first_chunk = local_start / BLOCK_LEN;
                let last_chunk = (local_end - 1) / BLOCK_LEN;
                let mut bp_off = chunk_byte_offset(&header.chunk_bit_widths, first_chunk);
                let mut buf = [0u32; BLOCK_LEN];
                for (chunk_idx, &bw) in header
                    .chunk_bit_widths
                    .iter()
                    .enumerate()
                    .take(last_chunk + 1)
                    .skip(first_chunk)
                {
                    let len = encoded_bytes(bw);
                    let slice = ord_bytes.get(bp_off..bp_off + len).ok_or_else(|| {
                        DocValuesError::CorruptBlock {
                            block_idx,
                            reason: format!("truncated TABLE_DICT chunk {chunk_idx}"),
                        }
                    })?;
                    self.codec.unpack_raw(bw, slice, &mut buf)?;
                    bp_off += len;
                    let c_base = chunk_idx * BLOCK_LEN;
                    let s = local_start.saturating_sub(c_base);
                    let e = (local_end - c_base).min(BLOCK_LEN);
                    for &ord in &buf[s..e] {
                        if ord >= u32::from(header.dict_len) {
                            return Err(DocValuesError::DictOrdinalOutOfBounds {
                                block_idx,
                                ordinal: ord,
                                dict_len: header.dict_len,
                            });
                        }
                        out.push(dict[ord as usize]);
                    }
                }
            }
            NumericEncoding::Raw64B => {
                for idx in local_start..local_end {
                    out.push(read_raw_u64(payload, idx));
                }
            }
        }
        Ok(())
    }

    fn decode_sub_range_f64(
        &self,
        header: &NumericBlockHeader,
        payload: &[u8],
        local_start: usize,
        local_end: usize,
        block_idx: usize,
        out: &mut Vec<f64>,
    ) -> Result<(), DocValuesError> {
        match header.encoding_kind()? {
            NumericEncoding::Const => {
                out.extend(std::iter::repeat_n(
                    f64::from_bits(header.min_val as u64),
                    local_end - local_start,
                ));
            }
            NumericEncoding::GcdForBp => {
                return Err(DocValuesError::CorruptBlock {
                    block_idx,
                    reason: "GCD_FOR_BP forbidden for NumericF64".to_owned(),
                });
            }
            NumericEncoding::TableDict => {
                let ord_off = table_dict_ordinals_offset(header.dict_len);
                let mut dict = [0.0_f64; 64];
                for (i, slot) in dict[..usize::from(header.dict_len)].iter_mut().enumerate() {
                    *slot = f64::from_bits(read_dict_u64(payload, i));
                }
                let ord_bytes = &payload[ord_off..];
                let first_chunk = local_start / BLOCK_LEN;
                let last_chunk = (local_end - 1) / BLOCK_LEN;
                let mut bp_off = chunk_byte_offset(&header.chunk_bit_widths, first_chunk);
                let mut buf = [0u32; BLOCK_LEN];
                for (chunk_idx, &bw) in header
                    .chunk_bit_widths
                    .iter()
                    .enumerate()
                    .take(last_chunk + 1)
                    .skip(first_chunk)
                {
                    let len = encoded_bytes(bw);
                    let slice = ord_bytes.get(bp_off..bp_off + len).ok_or_else(|| {
                        DocValuesError::CorruptBlock {
                            block_idx,
                            reason: format!("truncated TABLE_DICT chunk {chunk_idx}"),
                        }
                    })?;
                    self.codec.unpack_raw(bw, slice, &mut buf)?;
                    bp_off += len;
                    let c_base = chunk_idx * BLOCK_LEN;
                    let s = local_start.saturating_sub(c_base);
                    let e = (local_end - c_base).min(BLOCK_LEN);
                    for &ord in &buf[s..e] {
                        if ord >= u32::from(header.dict_len) {
                            return Err(DocValuesError::DictOrdinalOutOfBounds {
                                block_idx,
                                ordinal: ord,
                                dict_len: header.dict_len,
                            });
                        }
                        out.push(dict[ord as usize]);
                    }
                }
            }
            NumericEncoding::Raw64B => {
                for idx in local_start..local_end {
                    out.push(f64::from_bits(read_raw_u64(payload, idx)));
                }
            }
        }
        Ok(())
    }

    fn decode_sub_range_bool(
        &self,
        header: &NumericBlockHeader,
        payload: &[u8],
        local_start: usize,
        local_end: usize,
        block_idx: usize,
        out: &mut Vec<bool>,
    ) -> Result<(), DocValuesError> {
        match header.encoding_kind()? {
            NumericEncoding::Const => {
                let b = match header.min_val {
                    0 => false,
                    1 => true,
                    other => {
                        return Err(DocValuesError::InvalidBooleanValue {
                            block_idx,
                            byte: other as u8,
                        });
                    }
                };
                out.extend(std::iter::repeat_n(b, local_end - local_start));
            }
            NumericEncoding::GcdForBp => {
                let first_chunk = local_start / BLOCK_LEN;
                let last_chunk = (local_end - 1) / BLOCK_LEN;
                let mut bp_off = chunk_byte_offset(&header.chunk_bit_widths, first_chunk);
                let mut buf = [0u32; BLOCK_LEN];
                for (chunk_idx, &bw) in header
                    .chunk_bit_widths
                    .iter()
                    .enumerate()
                    .take(last_chunk + 1)
                    .skip(first_chunk)
                {
                    let len = encoded_bytes(bw);
                    let slice = payload.get(bp_off..bp_off + len).ok_or_else(|| {
                        DocValuesError::CorruptBlock {
                            block_idx,
                            reason: format!("truncated SIMD-BP128 chunk {chunk_idx}"),
                        }
                    })?;
                    self.codec.unpack_raw(bw, slice, &mut buf)?;
                    bp_off += len;
                    let c_base = chunk_idx * BLOCK_LEN;
                    let s = local_start.saturating_sub(c_base);
                    let e = (local_end - c_base).min(BLOCK_LEN);
                    for &v in &buf[s..e] {
                        match v {
                            0 => out.push(false),
                            1 => out.push(true),
                            other => {
                                return Err(DocValuesError::InvalidBooleanValue {
                                    block_idx,
                                    byte: other as u8,
                                });
                            }
                        }
                    }
                }
            }
            NumericEncoding::TableDict => {
                return Err(DocValuesError::CorruptBlock {
                    block_idx,
                    reason: "TABLE_DICT invalid for Boolean".to_owned(),
                });
            }
            NumericEncoding::Raw64B => {
                for &byte in &payload[local_start..local_end] {
                    match byte {
                        0 => out.push(false),
                        1 => out.push(true),
                        other => {
                            return Err(DocValuesError::InvalidBooleanValue {
                                block_idx,
                                byte: other,
                            });
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn decode_single_i64_in_block(
        &self,
        header: &NumericBlockHeader,
        payload: &[u8],
        local_idx: usize,
        block_idx: usize,
    ) -> Result<i64, DocValuesError> {
        match header.encoding_kind()? {
            NumericEncoding::Const => Ok(header.min_val),
            NumericEncoding::GcdForBp => {
                let chunk_idx = local_idx / BLOCK_LEN;
                let in_chunk = local_idx % BLOCK_LEN;
                let q = unpack_chunk_one(payload, &header.chunk_bit_widths, chunk_idx, in_chunk)?;
                reconstruct_i64(header.min_val, header.gcd, q, block_idx)
            }
            NumericEncoding::TableDict => {
                let ord_off = table_dict_ordinals_offset(header.dict_len);
                let chunk_idx = local_idx / BLOCK_LEN;
                let in_chunk = local_idx % BLOCK_LEN;
                let ord = unpack_chunk_one(
                    &payload[ord_off..],
                    &header.chunk_bit_widths,
                    chunk_idx,
                    in_chunk,
                )?;
                if ord >= u32::from(header.dict_len) {
                    return Err(DocValuesError::DictOrdinalOutOfBounds {
                        block_idx,
                        ordinal: ord,
                        dict_len: header.dict_len,
                    });
                }
                Ok(read_dict_u64(payload, ord as usize) as i64)
            }
            NumericEncoding::Raw64B => Ok(read_raw_u64(payload, local_idx) as i64),
        }
    }

    fn decode_single_u64_in_block(
        &self,
        header: &NumericBlockHeader,
        payload: &[u8],
        local_idx: usize,
        block_idx: usize,
    ) -> Result<u64, DocValuesError> {
        match header.encoding_kind()? {
            NumericEncoding::Const => Ok(header.min_val as u64),
            NumericEncoding::GcdForBp => {
                let chunk_idx = local_idx / BLOCK_LEN;
                let in_chunk = local_idx % BLOCK_LEN;
                let q = unpack_chunk_one(payload, &header.chunk_bit_widths, chunk_idx, in_chunk)?;
                reconstruct_u64(header.min_val as u64, header.gcd, q, block_idx)
            }
            NumericEncoding::TableDict => {
                let ord_off = table_dict_ordinals_offset(header.dict_len);
                let chunk_idx = local_idx / BLOCK_LEN;
                let in_chunk = local_idx % BLOCK_LEN;
                let ord = unpack_chunk_one(
                    &payload[ord_off..],
                    &header.chunk_bit_widths,
                    chunk_idx,
                    in_chunk,
                )?;
                if ord >= u32::from(header.dict_len) {
                    return Err(DocValuesError::DictOrdinalOutOfBounds {
                        block_idx,
                        ordinal: ord,
                        dict_len: header.dict_len,
                    });
                }
                Ok(read_dict_u64(payload, ord as usize))
            }
            NumericEncoding::Raw64B => Ok(read_raw_u64(payload, local_idx)),
        }
    }

    fn decode_single_f64_in_block(
        &self,
        header: &NumericBlockHeader,
        payload: &[u8],
        local_idx: usize,
        block_idx: usize,
    ) -> Result<f64, DocValuesError> {
        match header.encoding_kind()? {
            NumericEncoding::Const => Ok(f64::from_bits(header.min_val as u64)),
            NumericEncoding::GcdForBp => Err(DocValuesError::CorruptBlock {
                block_idx,
                reason: "GCD_FOR_BP forbidden for NumericF64".to_owned(),
            }),
            NumericEncoding::TableDict => {
                let ord_off = table_dict_ordinals_offset(header.dict_len);
                let chunk_idx = local_idx / BLOCK_LEN;
                let in_chunk = local_idx % BLOCK_LEN;
                let ord = unpack_chunk_one(
                    &payload[ord_off..],
                    &header.chunk_bit_widths,
                    chunk_idx,
                    in_chunk,
                )?;
                if ord >= u32::from(header.dict_len) {
                    return Err(DocValuesError::DictOrdinalOutOfBounds {
                        block_idx,
                        ordinal: ord,
                        dict_len: header.dict_len,
                    });
                }
                Ok(f64::from_bits(read_dict_u64(payload, ord as usize)))
            }
            NumericEncoding::Raw64B => Ok(f64::from_bits(read_raw_u64(payload, local_idx))),
        }
    }

    fn decode_single_bool_in_block(
        &self,
        header: &NumericBlockHeader,
        payload: &[u8],
        local_idx: usize,
        block_idx: usize,
    ) -> Result<bool, DocValuesError> {
        match header.encoding_kind()? {
            NumericEncoding::Const => match header.min_val {
                0 => Ok(false),
                1 => Ok(true),
                other => Err(DocValuesError::InvalidBooleanValue {
                    block_idx,
                    byte: other as u8,
                }),
            },
            NumericEncoding::GcdForBp => {
                let chunk_idx = local_idx / BLOCK_LEN;
                let in_chunk = local_idx % BLOCK_LEN;
                match unpack_chunk_one(payload, &header.chunk_bit_widths, chunk_idx, in_chunk)? {
                    0 => Ok(false),
                    1 => Ok(true),
                    other => Err(DocValuesError::InvalidBooleanValue {
                        block_idx,
                        byte: other as u8,
                    }),
                }
            }
            NumericEncoding::TableDict => Err(DocValuesError::CorruptBlock {
                block_idx,
                reason: "TABLE_DICT invalid for Boolean".to_owned(),
            }),
            NumericEncoding::Raw64B => {
                let byte = payload[local_idx];
                match byte {
                    0 => Ok(false),
                    1 => Ok(true),
                    other => Err(DocValuesError::InvalidBooleanValue {
                        block_idx,
                        byte: other,
                    }),
                }
            }
        }
    }

    fn decode_single_sub_batch_i64(
        &self,
        header: &NumericBlockHeader,
        payload: &[u8],
        sub_batch: usize,
        active_mask: &[u64; SELECTION_MASK_WORDS],
        out_values: &mut [i64; SELECTION_MASK_DOCS as usize],
        block_idx: usize,
    ) -> Result<(), DocValuesError> {
        let base_idx = sub_batch * (SELECTION_MASK_DOCS as usize);
        let valid_docs = (header.value_count as usize)
            .saturating_sub(base_idx)
            .min(SELECTION_MASK_DOCS as usize);
        match header.encoding_kind()? {
            NumericEncoding::Const => {
                out_values.fill(header.min_val);
            }
            NumericEncoding::GcdForBp => {
                let chunks = self.unpack_selected_sub_batch_chunks(
                    header,
                    payload,
                    sub_batch,
                    block_idx,
                    active_mask,
                )?;
                let min_bits = header.min_val as u64;
                let gcd = header.gcd;
                let first_chunk = sub_batch * CHUNKS_PER_SUB_BATCH;
                for (c, chunk) in chunks.iter().enumerate() {
                    let c_base = c * BLOCK_LEN;
                    if c_base >= valid_docs {
                        break;
                    }
                    if active_mask[c * 2] == 0 && active_mask[c * 2 + 1] == 0 {
                        continue;
                    }
                    let take = (valid_docs - c_base).min(BLOCK_LEN);
                    let src = &chunk[..take];
                    let dst = &mut out_values[c_base..c_base + take];
                    // The chunk's bit width bounds every quotient, so one overflow check on the
                    // bound replaces a scan of the unpacked values.
                    let max_q = header
                        .chunk_bit_widths
                        .get(first_chunk + c)
                        .map_or(u32::MAX, |&bw| max_value_for_bits(bw) as u32);
                    if reconstruct_i64(header.min_val, gcd, max_q, block_idx).is_ok() {
                        if let Ok(gcd32) = u32::try_from(gcd) {
                            // Widening 32x32 -> 64 multiply keeps the loop vectorizable.
                            for (slot, &q) in dst.iter_mut().zip(src) {
                                *slot =
                                    min_bits.wrapping_add(u64::from(q) * u64::from(gcd32)) as i64;
                            }
                        } else {
                            for (slot, &q) in dst.iter_mut().zip(src) {
                                *slot =
                                    min_bits.wrapping_add(u64::from(q).wrapping_mul(gcd)) as i64;
                            }
                        }
                    } else {
                        for (slot, &q) in dst.iter_mut().zip(src) {
                            *slot = reconstruct_i64(header.min_val, gcd, q, block_idx)?;
                        }
                    }
                }
            }
            NumericEncoding::TableDict => {
                let dlen = usize::from(header.dict_len);
                let dict_bytes =
                    payload
                        .get(..dlen * 8)
                        .ok_or_else(|| DocValuesError::CorruptBlock {
                            block_idx,
                            reason: "truncated TABLE_DICT dictionary".to_owned(),
                        })?;
                let ord_off = table_dict_ordinals_offset(header.dict_len);
                let ord_bytes =
                    payload
                        .get(ord_off..)
                        .ok_or_else(|| DocValuesError::CorruptBlock {
                            block_idx,
                            reason: "truncated TABLE_DICT ordinal stream".to_owned(),
                        })?;
                let chunks = self.unpack_selected_sub_batch_chunks(
                    header,
                    ord_bytes,
                    sub_batch,
                    block_idx,
                    active_mask,
                )?;
                let mut dict = [0i64; 64];
                for (slot, raw) in dict[..dlen].iter_mut().zip(dict_bytes.as_chunks::<8>().0) {
                    let bytes: [u8; 8] = *raw;
                    *slot = u64::from_le_bytes(bytes) as i64;
                }
                let dlen_u32 = u32::from(header.dict_len);
                let first_chunk = sub_batch * CHUNKS_PER_SUB_BATCH;
                for (c, chunk) in chunks.iter().enumerate() {
                    let c_base = c * BLOCK_LEN;
                    if c_base >= valid_docs {
                        break;
                    }
                    if active_mask[c * 2] == 0 && active_mask[c * 2 + 1] == 0 {
                        continue;
                    }
                    let take = (valid_docs - c_base).min(BLOCK_LEN);
                    let src = &chunk[..take];
                    // Ordinals fit the chunk's bit width; only a wider width can hold a bad one.
                    let width_bound = header
                        .chunk_bit_widths
                        .get(first_chunk + c)
                        .map_or(u32::MAX, |&bw| max_value_for_bits(bw) as u32);
                    if width_bound >= dlen_u32
                        && let Some(&bad) = src.iter().find(|&&o| o >= dlen_u32)
                    {
                        return Err(DocValuesError::DictOrdinalOutOfBounds {
                            block_idx,
                            ordinal: bad,
                            dict_len: header.dict_len,
                        });
                    }
                    let dst = &mut out_values[c_base..c_base + take];
                    for (slot, &ord) in dst.iter_mut().zip(src) {
                        *slot = dict[(ord & 63) as usize];
                    }
                }
            }
            NumericEncoding::Raw64B => {
                let active_count: u32 = active_mask.iter().map(|w| w.count_ones()).sum();
                if active_count == 0 {
                    return Ok(());
                }
                let byte_start = base_idx * 8;
                let byte_end = byte_start + valid_docs * 8;
                let src = payload.get(byte_start..byte_end).ok_or_else(|| {
                    DocValuesError::CorruptBlock {
                        block_idx,
                        reason: "truncated RAW_64B sub-batch payload".to_owned(),
                    }
                })?;
                if cfg!(target_endian = "little")
                    && let Ok(typed) = bytemuck::try_cast_slice::<u8, i64>(src)
                {
                    if active_count <= 128 {
                        for (wi, &word) in active_mask.iter().enumerate() {
                            let mut w = word;
                            let base = wi << 6;
                            while w != 0 {
                                let bit = w.trailing_zeros() as usize;
                                w &= w - 1;
                                let rel = base + bit;
                                if rel < typed.len() {
                                    out_values[rel] = typed[rel];
                                }
                            }
                        }
                    } else {
                        out_values[..valid_docs].copy_from_slice(typed);
                    }
                } else if active_count <= 128 {
                    for (wi, &word) in active_mask.iter().enumerate() {
                        let mut w = word;
                        let base = wi << 6;
                        while w != 0 {
                            let bit = w.trailing_zeros() as usize;
                            w &= w - 1;
                            let rel = base + bit;
                            if rel < valid_docs {
                                out_values[rel] = read_raw_u64(src, rel) as i64;
                            }
                        }
                    }
                } else {
                    for (dst, raw) in out_values[..valid_docs]
                        .iter_mut()
                        .zip(src.as_chunks::<8>().0)
                    {
                        let bytes: [u8; 8] = *raw;
                        *dst = u64::from_le_bytes(bytes) as i64;
                    }
                }
            }
        }
        Ok(())
    }

    fn decode_single_sub_batch_u64(
        &self,
        header: &NumericBlockHeader,
        payload: &[u8],
        sub_batch: usize,
        active_mask: &[u64; SELECTION_MASK_WORDS],
        out_values: &mut [u64; SELECTION_MASK_DOCS as usize],
        block_idx: usize,
    ) -> Result<(), DocValuesError> {
        let base_idx = sub_batch * (SELECTION_MASK_DOCS as usize);
        let valid_docs = (header.value_count as usize)
            .saturating_sub(base_idx)
            .min(SELECTION_MASK_DOCS as usize);
        match header.encoding_kind()? {
            NumericEncoding::Const => {
                out_values.fill(header.min_val as u64);
            }
            NumericEncoding::GcdForBp => {
                let chunks = self.unpack_selected_sub_batch_chunks(
                    header,
                    payload,
                    sub_batch,
                    block_idx,
                    active_mask,
                )?;
                let min_val = header.min_val as u64;
                let gcd = header.gcd;
                for (c, chunk) in chunks.iter().enumerate() {
                    let c_base = c * BLOCK_LEN;
                    if c_base >= valid_docs {
                        break;
                    }
                    if active_mask[c * 2] == 0 && active_mask[c * 2 + 1] == 0 {
                        continue;
                    }
                    let take = (valid_docs - c_base).min(BLOCK_LEN);
                    let src = &chunk[..take];
                    let dst = &mut out_values[c_base..c_base + take];
                    let max_q = src.iter().copied().fold(0_u32, u32::max);
                    if u64::from(max_q)
                        .checked_mul(gcd)
                        .and_then(|d| min_val.checked_add(d))
                        .is_some()
                    {
                        for (slot, &q) in dst.iter_mut().zip(src) {
                            *slot = min_val.wrapping_add(u64::from(q).wrapping_mul(gcd));
                        }
                    } else {
                        for (slot, &q) in dst.iter_mut().zip(src) {
                            *slot = reconstruct_u64(min_val, gcd, q, block_idx)?;
                        }
                    }
                }
            }
            NumericEncoding::TableDict => {
                let dlen = usize::from(header.dict_len);
                let dict_bytes =
                    payload
                        .get(..dlen * 8)
                        .ok_or_else(|| DocValuesError::CorruptBlock {
                            block_idx,
                            reason: "truncated TABLE_DICT dictionary".to_owned(),
                        })?;
                let ord_off = table_dict_ordinals_offset(header.dict_len);
                let ord_bytes =
                    payload
                        .get(ord_off..)
                        .ok_or_else(|| DocValuesError::CorruptBlock {
                            block_idx,
                            reason: "truncated TABLE_DICT ordinal stream".to_owned(),
                        })?;
                let chunks = self.unpack_selected_sub_batch_chunks(
                    header,
                    ord_bytes,
                    sub_batch,
                    block_idx,
                    active_mask,
                )?;
                let mut dict = [0u64; 64];
                for (slot, raw) in dict[..dlen].iter_mut().zip(dict_bytes.as_chunks::<8>().0) {
                    let bytes: [u8; 8] = *raw;
                    *slot = u64::from_le_bytes(bytes);
                }
                let dlen_u32 = u32::from(header.dict_len);
                for (c, chunk) in chunks.iter().enumerate() {
                    let c_base = c * BLOCK_LEN;
                    if c_base >= valid_docs {
                        break;
                    }
                    if active_mask[c * 2] == 0 && active_mask[c * 2 + 1] == 0 {
                        continue;
                    }
                    let take = (valid_docs - c_base).min(BLOCK_LEN);
                    let src = &chunk[..take];
                    let max_ord = src.iter().copied().fold(0_u32, u32::max);
                    if max_ord >= dlen_u32
                        && let Some(&bad) = src.iter().find(|&&o| o >= dlen_u32)
                    {
                        return Err(DocValuesError::DictOrdinalOutOfBounds {
                            block_idx,
                            ordinal: bad,
                            dict_len: header.dict_len,
                        });
                    }
                    let dst = &mut out_values[c_base..c_base + take];
                    for (slot, &ord) in dst.iter_mut().zip(src) {
                        *slot = dict[(ord & 63) as usize];
                    }
                }
            }
            NumericEncoding::Raw64B => {
                let active_count: u32 = active_mask.iter().map(|w| w.count_ones()).sum();
                if active_count == 0 {
                    return Ok(());
                }
                let byte_start = base_idx * 8;
                let byte_end = byte_start + valid_docs * 8;
                let src = payload.get(byte_start..byte_end).ok_or_else(|| {
                    DocValuesError::CorruptBlock {
                        block_idx,
                        reason: "truncated RAW_64B sub-batch payload".to_owned(),
                    }
                })?;
                if cfg!(target_endian = "little")
                    && let Ok(typed) = bytemuck::try_cast_slice::<u8, u64>(src)
                {
                    if active_count <= 128 {
                        for (wi, &word) in active_mask.iter().enumerate() {
                            let mut w = word;
                            let base = wi << 6;
                            while w != 0 {
                                let bit = w.trailing_zeros() as usize;
                                w &= w - 1;
                                let rel = base + bit;
                                if rel < typed.len() {
                                    out_values[rel] = typed[rel];
                                }
                            }
                        }
                    } else {
                        out_values[..valid_docs].copy_from_slice(typed);
                    }
                } else if active_count <= 128 {
                    for (wi, &word) in active_mask.iter().enumerate() {
                        let mut w = word;
                        let base = wi << 6;
                        while w != 0 {
                            let bit = w.trailing_zeros() as usize;
                            w &= w - 1;
                            let rel = base + bit;
                            if rel < valid_docs {
                                out_values[rel] = read_raw_u64(src, rel);
                            }
                        }
                    }
                } else {
                    for (dst, raw) in out_values[..valid_docs]
                        .iter_mut()
                        .zip(src.as_chunks::<8>().0)
                    {
                        let bytes: [u8; 8] = *raw;
                        *dst = u64::from_le_bytes(bytes);
                    }
                }
            }
        }
        Ok(())
    }

    fn decode_single_sub_batch_f64(
        &self,
        header: &NumericBlockHeader,
        payload: &[u8],
        sub_batch: usize,
        active_mask: &[u64; SELECTION_MASK_WORDS],
        out_values: &mut [f64; SELECTION_MASK_DOCS as usize],
        block_idx: usize,
    ) -> Result<(), DocValuesError> {
        let base_idx = sub_batch * (SELECTION_MASK_DOCS as usize);
        let valid_docs = (header.value_count as usize)
            .saturating_sub(base_idx)
            .min(SELECTION_MASK_DOCS as usize);
        match header.encoding_kind()? {
            NumericEncoding::Const => {
                out_values.fill(f64::from_bits(header.min_val as u64));
            }
            NumericEncoding::GcdForBp => {
                return Err(DocValuesError::CorruptBlock {
                    block_idx,
                    reason: "GCD_FOR_BP forbidden for NumericF64".to_owned(),
                });
            }
            NumericEncoding::TableDict => {
                let dlen = usize::from(header.dict_len);
                let dict_bytes =
                    payload
                        .get(..dlen * 8)
                        .ok_or_else(|| DocValuesError::CorruptBlock {
                            block_idx,
                            reason: "truncated TABLE_DICT dictionary".to_owned(),
                        })?;
                let ord_off = table_dict_ordinals_offset(header.dict_len);
                let ord_bytes =
                    payload
                        .get(ord_off..)
                        .ok_or_else(|| DocValuesError::CorruptBlock {
                            block_idx,
                            reason: "truncated TABLE_DICT ordinal stream".to_owned(),
                        })?;
                let chunks = self.unpack_selected_sub_batch_chunks(
                    header,
                    ord_bytes,
                    sub_batch,
                    block_idx,
                    active_mask,
                )?;
                let mut dict = [0.0_f64; 64];
                for (slot, raw) in dict[..dlen].iter_mut().zip(dict_bytes.as_chunks::<8>().0) {
                    let bytes: [u8; 8] = *raw;
                    *slot = f64::from_bits(u64::from_le_bytes(bytes));
                }
                let dlen_u32 = u32::from(header.dict_len);
                for (c, chunk) in chunks.iter().enumerate() {
                    let c_base = c * BLOCK_LEN;
                    if c_base >= valid_docs {
                        break;
                    }
                    if active_mask[c * 2] == 0 && active_mask[c * 2 + 1] == 0 {
                        continue;
                    }
                    let take = (valid_docs - c_base).min(BLOCK_LEN);
                    let src = &chunk[..take];
                    let max_ord = src.iter().copied().fold(0_u32, u32::max);
                    if max_ord >= dlen_u32
                        && let Some(&bad) = src.iter().find(|&&o| o >= dlen_u32)
                    {
                        return Err(DocValuesError::DictOrdinalOutOfBounds {
                            block_idx,
                            ordinal: bad,
                            dict_len: header.dict_len,
                        });
                    }
                    let dst = &mut out_values[c_base..c_base + take];
                    for (slot, &ord) in dst.iter_mut().zip(src) {
                        *slot = dict[(ord & 63) as usize];
                    }
                }
            }
            NumericEncoding::Raw64B => {
                let active_count: u32 = active_mask.iter().map(|w| w.count_ones()).sum();
                if active_count == 0 {
                    return Ok(());
                }
                let byte_start = base_idx * 8;
                let byte_end = byte_start + valid_docs * 8;
                let src = payload.get(byte_start..byte_end).ok_or_else(|| {
                    DocValuesError::CorruptBlock {
                        block_idx,
                        reason: "truncated RAW_64B sub-batch payload".to_owned(),
                    }
                })?;
                if cfg!(target_endian = "little")
                    && let Ok(typed) = bytemuck::try_cast_slice::<u8, f64>(src)
                {
                    if active_count <= 128 {
                        for (wi, &word) in active_mask.iter().enumerate() {
                            let mut w = word;
                            let base = wi << 6;
                            while w != 0 {
                                let bit = w.trailing_zeros() as usize;
                                w &= w - 1;
                                let rel = base + bit;
                                if rel < typed.len() {
                                    out_values[rel] = typed[rel];
                                }
                            }
                        }
                    } else {
                        out_values[..valid_docs].copy_from_slice(typed);
                    }
                } else if active_count <= 128 {
                    for (wi, &word) in active_mask.iter().enumerate() {
                        let mut w = word;
                        let base = wi << 6;
                        while w != 0 {
                            let bit = w.trailing_zeros() as usize;
                            w &= w - 1;
                            let rel = base + bit;
                            if rel < valid_docs {
                                out_values[rel] = f64::from_bits(read_raw_u64(src, rel));
                            }
                        }
                    }
                } else {
                    for (dst, raw) in out_values[..valid_docs]
                        .iter_mut()
                        .zip(src.as_chunks::<8>().0)
                    {
                        let bytes: [u8; 8] = *raw;
                        *dst = f64::from_bits(u64::from_le_bytes(bytes));
                    }
                }
            }
        }
        Ok(())
    }

    fn compute_all_window_bounds(&self) -> Result<Box<[NumericWindowBounds]>, DocValuesError> {
        let total_windows = (self.doc_count as usize).div_ceil(SELECTION_MASK_DOCS as usize);
        let mut out = Vec::with_capacity(total_windows);
        let block_count = self.block_count();
        for block_idx in 0..block_count {
            let block = self.open_single_block(block_idx)?;
            let header = &block.header;
            let enc = header.encoding_kind()?;
            let presence_kind = header.presence()?;
            let value_count = header.value_count as usize;
            let num_sub = value_count.div_ceil(SELECTION_MASK_DOCS as usize);

            // Pre-decode TABLE_DICT sortable lookup table once per 4096-doc block.
            let mut dict_sortable = [0_u64; 64];
            let ord_bytes =
                if enc == NumericEncoding::TableDict {
                    let dlen = usize::from(header.dict_len);
                    let dict_bytes = block.payload.get(..dlen * 8).ok_or_else(|| {
                        DocValuesError::CorruptBlock {
                            block_idx,
                            reason: "truncated TABLE_DICT dictionary".to_owned(),
                        }
                    })?;
                    for (slot, raw) in dict_sortable[..dlen]
                        .iter_mut()
                        .zip(dict_bytes.as_chunks::<8>().0)
                    {
                        let bytes: [u8; 8] = *raw;
                        let raw_u64 = u64::from_le_bytes(bytes);
                        *slot = match self.column_kind {
                            ColumnKind::NumericI64 | ColumnKind::DateMillis => {
                                i64_to_sortable_u64(raw_u64 as i64)
                            }
                            ColumnKind::NumericU64 => raw_u64,
                            ColumnKind::NumericF64 => f64_to_sortable_u64(f64::from_bits(raw_u64)),
                            _ => raw_u64,
                        };
                    }
                    let ord_off = table_dict_ordinals_offset(header.dict_len);
                    block
                        .payload
                        .get(ord_off..)
                        .ok_or_else(|| DocValuesError::CorruptBlock {
                            block_idx,
                            reason: "truncated TABLE_DICT ordinal stream".to_owned(),
                        })?
                } else {
                    &[]
                };

            for sub_batch in 0..num_sub {
                let sub_start = sub_batch * (SELECTION_MASK_DOCS as usize);
                let valid_docs = (value_count - sub_start).min(SELECTION_MASK_DOCS as usize);
                if presence_kind == PresenceKind::AllMissing {
                    out.push(NumericWindowBounds::ALL_MISSING);
                    continue;
                }
                let all_present = presence_kind == PresenceKind::AllPresent;
                let pres_words = block.presence.sub_batch_words_1024(sub_batch);
                let valid_mask = valid_doc_mask_1024(valid_docs as u32);
                let has_missing = !all_present
                    && (0..SELECTION_MASK_WORDS).any(|w| (!pres_words[w] & valid_mask[w]) != 0);

                let (min_s, max_s, any_present) = match enc {
                    NumericEncoding::Const => {
                        let s = match self.column_kind {
                            ColumnKind::NumericI64 | ColumnKind::DateMillis => {
                                i64_to_sortable_u64(header.min_val)
                            }
                            ColumnKind::NumericU64 => header.min_val as u64,
                            ColumnKind::NumericF64 => {
                                f64_to_sortable_u64(f64::from_bits(header.min_val as u64))
                            }
                            _ => header.min_val as u64,
                        };
                        let any = all_present
                            || (0..SELECTION_MASK_WORDS)
                                .any(|w| (pres_words[w] & valid_mask[w]) != 0);
                        (s, s, any)
                    }
                    NumericEncoding::GcdForBp => {
                        if self.column_kind == ColumnKind::NumericF64 {
                            return Err(DocValuesError::CorruptBlock {
                                block_idx,
                                reason: "GCD_FOR_BP forbidden for NumericF64".to_owned(),
                            });
                        }
                        let chunks = self.unpack_sub_batch_chunks(
                            header,
                            block.payload,
                            sub_batch,
                            block_idx,
                        )?;
                        let mut q_min = u32::MAX;
                        let mut q_max = 0_u32;
                        for (c, chunk) in chunks.iter().enumerate() {
                            let c_base = c * BLOCK_LEN;
                            if c_base >= valid_docs {
                                break;
                            }
                            let take = (valid_docs - c_base).min(BLOCK_LEN);
                            if all_present {
                                for &q in &chunk[..take] {
                                    q_min = q_min.min(q);
                                    q_max = q_max.max(q);
                                }
                            } else {
                                for half in 0..2 {
                                    let w_idx = c * 2 + half;
                                    let mut w = pres_words[w_idx] & valid_mask[w_idx];
                                    let h_base = half * 64;
                                    while w != 0 {
                                        let bit = w.trailing_zeros() as usize;
                                        w &= w - 1;
                                        let q = chunk[h_base + bit];
                                        q_min = q_min.min(q);
                                        q_max = q_max.max(q);
                                    }
                                }
                            }
                        }
                        if q_min <= q_max {
                            match self.column_kind {
                                ColumnKind::NumericI64 | ColumnKind::DateMillis => {
                                    let lo = i64_to_sortable_u64(reconstruct_i64(
                                        header.min_val,
                                        header.gcd,
                                        q_min,
                                        block_idx,
                                    )?);
                                    let hi = i64_to_sortable_u64(reconstruct_i64(
                                        header.min_val,
                                        header.gcd,
                                        q_max,
                                        block_idx,
                                    )?);
                                    (lo, hi, true)
                                }
                                ColumnKind::NumericU64 => {
                                    let lo = reconstruct_u64(
                                        header.min_val as u64,
                                        header.gcd,
                                        q_min,
                                        block_idx,
                                    )?;
                                    let hi = reconstruct_u64(
                                        header.min_val as u64,
                                        header.gcd,
                                        q_max,
                                        block_idx,
                                    )?;
                                    (lo, hi, true)
                                }
                                _ => (u64::MAX, 0, false),
                            }
                        } else {
                            (u64::MAX, 0, false)
                        }
                    }
                    NumericEncoding::TableDict => {
                        let chunks =
                            self.unpack_sub_batch_chunks(header, ord_bytes, sub_batch, block_idx)?;
                        let dlen_u32 = u32::from(header.dict_len);
                        let mut lo = u64::MAX;
                        let mut hi = 0_u64;
                        let mut any = false;
                        for (c, chunk) in chunks.iter().enumerate() {
                            let c_base = c * BLOCK_LEN;
                            if c_base >= valid_docs {
                                break;
                            }
                            let take = (valid_docs - c_base).min(BLOCK_LEN);
                            if all_present {
                                let src = &chunk[..take];
                                let max_ord = src.iter().copied().fold(0_u32, u32::max);
                                if max_ord >= dlen_u32
                                    && let Some(&bad) = src.iter().find(|&&o| o >= dlen_u32)
                                {
                                    return Err(DocValuesError::DictOrdinalOutOfBounds {
                                        block_idx,
                                        ordinal: bad,
                                        dict_len: header.dict_len,
                                    });
                                }
                                for &ord in src {
                                    let s = dict_sortable[(ord & 63) as usize];
                                    lo = lo.min(s);
                                    hi = hi.max(s);
                                }
                                any |= !src.is_empty();
                            } else {
                                for half in 0..2 {
                                    let w_idx = c * 2 + half;
                                    let mut w = pres_words[w_idx] & valid_mask[w_idx];
                                    let h_base = half * 64;
                                    while w != 0 {
                                        let bit = w.trailing_zeros() as usize;
                                        w &= w - 1;
                                        let ord = chunk[h_base + bit];
                                        if ord >= dlen_u32 {
                                            return Err(DocValuesError::DictOrdinalOutOfBounds {
                                                block_idx,
                                                ordinal: ord,
                                                dict_len: header.dict_len,
                                            });
                                        }
                                        let s = dict_sortable[(ord & 63) as usize];
                                        lo = lo.min(s);
                                        hi = hi.max(s);
                                        any = true;
                                    }
                                }
                            }
                        }
                        (lo, hi, any)
                    }
                    NumericEncoding::Raw64B => {
                        let byte_start = sub_start * 8;
                        let byte_end = byte_start + valid_docs * 8;
                        let src = block.payload.get(byte_start..byte_end).ok_or_else(|| {
                            DocValuesError::CorruptBlock {
                                block_idx,
                                reason: "truncated RAW_64B sub-batch payload".to_owned(),
                            }
                        })?;
                        let mut lo = u64::MAX;
                        let mut hi = 0_u64;
                        let mut any = false;
                        if cfg!(target_endian = "little")
                            && let Ok(typed) = bytemuck::try_cast_slice::<u8, u64>(src)
                        {
                            if all_present {
                                match self.column_kind {
                                    ColumnKind::NumericI64 | ColumnKind::DateMillis => {
                                        for &raw in typed {
                                            let s = i64_to_sortable_u64(raw as i64);
                                            lo = lo.min(s);
                                            hi = hi.max(s);
                                        }
                                    }
                                    ColumnKind::NumericU64 => {
                                        for &raw in typed {
                                            lo = lo.min(raw);
                                            hi = hi.max(raw);
                                        }
                                    }
                                    ColumnKind::NumericF64 => {
                                        for &raw in typed {
                                            let s = f64_to_sortable_u64(f64::from_bits(raw));
                                            lo = lo.min(s);
                                            hi = hi.max(s);
                                        }
                                    }
                                    _ => {}
                                }
                                any = !typed.is_empty();
                            } else {
                                for wi in 0..SELECTION_MASK_WORDS {
                                    let mut w = pres_words[wi] & valid_mask[wi];
                                    let base = wi << 6;
                                    while w != 0 {
                                        let bit = w.trailing_zeros() as usize;
                                        w &= w - 1;
                                        let raw = typed[base + bit];
                                        let s = match self.column_kind {
                                            ColumnKind::NumericI64 | ColumnKind::DateMillis => {
                                                i64_to_sortable_u64(raw as i64)
                                            }
                                            ColumnKind::NumericU64 => raw,
                                            ColumnKind::NumericF64 => {
                                                f64_to_sortable_u64(f64::from_bits(raw))
                                            }
                                            _ => raw,
                                        };
                                        lo = lo.min(s);
                                        hi = hi.max(s);
                                        any = true;
                                    }
                                }
                            }
                        } else if all_present {
                            for raw_bytes in src.as_chunks::<8>().0 {
                                let bytes: [u8; 8] = *raw_bytes;
                                let raw = u64::from_le_bytes(bytes);
                                let s = match self.column_kind {
                                    ColumnKind::NumericI64 | ColumnKind::DateMillis => {
                                        i64_to_sortable_u64(raw as i64)
                                    }
                                    ColumnKind::NumericU64 => raw,
                                    ColumnKind::NumericF64 => {
                                        f64_to_sortable_u64(f64::from_bits(raw))
                                    }
                                    _ => raw,
                                };
                                lo = lo.min(s);
                                hi = hi.max(s);
                                any = true;
                            }
                        } else {
                            for wi in 0..SELECTION_MASK_WORDS {
                                let mut w = pres_words[wi] & valid_mask[wi];
                                let base = wi << 6;
                                while w != 0 {
                                    let bit = w.trailing_zeros() as usize;
                                    w &= w - 1;
                                    let raw = read_raw_u64(src, base + bit);
                                    let s = match self.column_kind {
                                        ColumnKind::NumericI64 | ColumnKind::DateMillis => {
                                            i64_to_sortable_u64(raw as i64)
                                        }
                                        ColumnKind::NumericU64 => raw,
                                        ColumnKind::NumericF64 => {
                                            f64_to_sortable_u64(f64::from_bits(raw))
                                        }
                                        _ => raw,
                                    };
                                    lo = lo.min(s);
                                    hi = hi.max(s);
                                    any = true;
                                }
                            }
                        }
                        (lo, hi, any)
                    }
                };

                if any_present {
                    out.push(NumericWindowBounds::new(min_s, max_s, has_missing));
                } else {
                    out.push(NumericWindowBounds::ALL_MISSING);
                }
            }
        }
        Ok(out.into_boxed_slice())
    }

    fn decode_single_sub_batch_bool(
        &self,
        header: &NumericBlockHeader,
        payload: &[u8],
        sub_batch: usize,
        active_mask: &[u64; SELECTION_MASK_WORDS],
        out_values: &mut [bool; SELECTION_MASK_DOCS as usize],
        block_idx: usize,
    ) -> Result<(), DocValuesError> {
        let base_idx = sub_batch * (SELECTION_MASK_DOCS as usize);
        let valid_docs = (header.value_count as usize)
            .saturating_sub(base_idx)
            .min(SELECTION_MASK_DOCS as usize);
        match header.encoding_kind()? {
            NumericEncoding::Const => {
                let b = match header.min_val {
                    0 => false,
                    1 => true,
                    other => {
                        return Err(DocValuesError::InvalidBooleanValue {
                            block_idx,
                            byte: other as u8,
                        });
                    }
                };
                out_values.fill(b);
            }
            NumericEncoding::GcdForBp => {
                let chunks = self.unpack_selected_sub_batch_chunks(
                    header,
                    payload,
                    sub_batch,
                    block_idx,
                    active_mask,
                )?;
                for (c, chunk) in chunks.iter().enumerate() {
                    let c_base = c * BLOCK_LEN;
                    if c_base >= valid_docs {
                        break;
                    }
                    if active_mask[c * 2] == 0 && active_mask[c * 2 + 1] == 0 {
                        continue;
                    }
                    let take = (valid_docs - c_base).min(BLOCK_LEN);
                    for i in 0..take {
                        out_values[c_base + i] = match chunk[i] {
                            0 => false,
                            1 => true,
                            other => {
                                return Err(DocValuesError::InvalidBooleanValue {
                                    block_idx,
                                    byte: other as u8,
                                });
                            }
                        };
                    }
                }
            }
            NumericEncoding::TableDict => {
                return Err(DocValuesError::CorruptBlock {
                    block_idx,
                    reason: "TABLE_DICT invalid for Boolean".to_owned(),
                });
            }
            NumericEncoding::Raw64B => {
                for i in 0..valid_docs {
                    out_values[i] = match payload[base_idx + i] {
                        0 => false,
                        1 => true,
                        other => {
                            return Err(DocValuesError::InvalidBooleanValue {
                                block_idx,
                                byte: other,
                            });
                        }
                    };
                }
            }
        }
        Ok(())
    }

    /// Like [`Self::unpack_sub_batch_chunks`], but only unpacks the 128-value chunks that hold at
    /// least one bit of `active_mask`; the remaining chunks stay zeroed and must not be read.
    fn unpack_selected_sub_batch_chunks(
        &self,
        header: &NumericBlockHeader,
        bp_bytes: &[u8],
        sub_batch: usize,
        block_idx: usize,
        active_mask: &[u64; SELECTION_MASK_WORDS],
    ) -> Result<[[u32; BLOCK_LEN]; CHUNKS_PER_SUB_BATCH], DocValuesError> {
        let active_chunks = (header.value_count as usize).div_ceil(BLOCK_LEN);
        let first_chunk = sub_batch * CHUNKS_PER_SUB_BATCH;
        let end_chunk = (first_chunk + CHUNKS_PER_SUB_BATCH).min(active_chunks);
        let mut out = [[0u32; BLOCK_LEN]; CHUNKS_PER_SUB_BATCH];
        let mut chunk = first_chunk;
        while chunk < end_chunk {
            if !chunk_selected(active_mask, chunk - first_chunk) {
                chunk += 1;
                continue;
            }
            let run_start = chunk;
            while chunk < end_chunk && chunk_selected(active_mask, chunk - first_chunk) {
                chunk += 1;
            }
            let widths = &header.chunk_bit_widths[run_start..chunk];
            let bp_off = chunk_byte_offset(&header.chunk_bit_widths, run_start);
            let needed: usize = widths.iter().map(|&bw| encoded_bytes(bw)).sum();
            let slice = bp_bytes.get(bp_off..bp_off + needed).ok_or_else(|| {
                DocValuesError::CorruptBlock {
                    block_idx,
                    reason: "truncated SIMD-BP128 sub-batch payload".to_owned(),
                }
            })?;
            let dst_start = run_start - first_chunk;
            self.codec.unpack_raw_batch(
                widths,
                slice,
                &mut out[dst_start..dst_start + (chunk - run_start)],
            )?;
        }
        Ok(out)
    }

    fn unpack_sub_batch_chunks(
        &self,
        header: &NumericBlockHeader,
        bp_bytes: &[u8],
        sub_batch: usize,
        block_idx: usize,
    ) -> Result<[[u32; BLOCK_LEN]; CHUNKS_PER_SUB_BATCH], DocValuesError> {
        let active_chunks = (header.value_count as usize).div_ceil(BLOCK_LEN);
        let first_chunk = sub_batch * CHUNKS_PER_SUB_BATCH;
        let end_chunk = (first_chunk + CHUNKS_PER_SUB_BATCH).min(active_chunks);
        let count_chunks = end_chunk.saturating_sub(first_chunk);
        let mut out = [[0u32; BLOCK_LEN]; CHUNKS_PER_SUB_BATCH];
        if count_chunks == 0 {
            return Ok(out);
        }
        let bp_off = chunk_byte_offset(&header.chunk_bit_widths, first_chunk);
        let widths = &header.chunk_bit_widths[first_chunk..end_chunk];
        let needed: usize = widths.iter().map(|&bw| encoded_bytes(bw)).sum();
        let slice =
            bp_bytes
                .get(bp_off..bp_off + needed)
                .ok_or_else(|| DocValuesError::CorruptBlock {
                    block_idx,
                    reason: "truncated SIMD-BP128 sub-batch payload".to_owned(),
                })?;
        self.codec
            .unpack_raw_batch(widths, slice, &mut out[..count_chunks])?;
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_single_sub_batch_i64(
        &self,
        header: &NumericBlockHeader,
        payload: &[u8],
        sub_batch: usize,
        active_mask: &[u64; SELECTION_MASK_WORDS],
        active_count: u32,
        lo: Option<i64>,
        hi: Option<i64>,
        lo_inclusive: bool,
        hi_inclusive: bool,
        out_mask: &mut [u64; SELECTION_MASK_WORDS],
        block_idx: usize,
    ) -> Result<u32, DocValuesError> {
        let base_idx = sub_batch * (SELECTION_MASK_DOCS as usize);
        let valid_docs = (header.value_count as usize)
            .saturating_sub(base_idx)
            .min(SELECTION_MASK_DOCS as usize);
        match header.encoding_kind()? {
            NumericEncoding::Const => {
                if matches_i64_range(header.min_val, lo, hi, lo_inclusive, hi_inclusive) {
                    *out_mask = *active_mask;
                    Ok(active_count)
                } else {
                    *out_mask = [0; SELECTION_MASK_WORDS];
                    Ok(0)
                }
            }
            NumericEncoding::GcdForBp => {
                let Some((q_lo, q_hi)) = compute_i64_gcd_quotient_bounds(
                    header.min_val,
                    header.gcd,
                    lo,
                    hi,
                    lo_inclusive,
                    hi_inclusive,
                ) else {
                    *out_mask = [0; SELECTION_MASK_WORDS];
                    return Ok(0);
                };
                let max_possible = max_value_for_bits(header.bit_width);
                if u64::from(q_lo) > max_possible {
                    *out_mask = [0; SELECTION_MASK_WORDS];
                    return Ok(0);
                }
                if q_lo == 0 && u64::from(q_hi) >= max_possible {
                    *out_mask = *active_mask;
                    return Ok(active_count);
                }
                let chunks = self.unpack_sub_batch_chunks(header, payload, sub_batch, block_idx)?;
                Ok(eval_u32_range_chunks_1024(
                    self.codec.arch(),
                    &chunks,
                    q_lo,
                    q_hi,
                    active_mask,
                    out_mask,
                ))
            }
            NumericEncoding::TableDict => {
                let mut match_bits = 0u64;
                for ord in 0..usize::from(header.dict_len) {
                    let v = read_dict_u64(payload, ord) as i64;
                    if matches_i64_range(v, lo, hi, lo_inclusive, hi_inclusive) {
                        match_bits |= 1u64 << ord;
                    }
                }
                if match_bits == 0 {
                    *out_mask = [0; SELECTION_MASK_WORDS];
                    return Ok(0);
                }
                let all_bits = all_dict_bits(header.dict_len);
                if match_bits == all_bits {
                    *out_mask = *active_mask;
                    return Ok(active_count);
                }
                let ord_off = table_dict_ordinals_offset(header.dict_len);
                let chunks = self.unpack_sub_batch_chunks(
                    header,
                    &payload[ord_off..],
                    sub_batch,
                    block_idx,
                )?;
                eval_table_dict_match_chunks_1024(
                    &chunks,
                    header.dict_len,
                    match_bits,
                    active_mask,
                    out_mask,
                    block_idx,
                )
            }
            NumericEncoding::Raw64B => Ok(eval_raw_i64_range_1024(
                self.codec.arch(),
                &payload[base_idx * 8..],
                valid_docs,
                lo,
                hi,
                lo_inclusive,
                hi_inclusive,
                active_mask,
                out_mask,
            )),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_single_sub_batch_u64(
        &self,
        header: &NumericBlockHeader,
        payload: &[u8],
        sub_batch: usize,
        active_mask: &[u64; SELECTION_MASK_WORDS],
        active_count: u32,
        lo: Option<u64>,
        hi: Option<u64>,
        lo_inclusive: bool,
        hi_inclusive: bool,
        out_mask: &mut [u64; SELECTION_MASK_WORDS],
        block_idx: usize,
    ) -> Result<u32, DocValuesError> {
        let base_idx = sub_batch * (SELECTION_MASK_DOCS as usize);
        let valid_docs = (header.value_count as usize)
            .saturating_sub(base_idx)
            .min(SELECTION_MASK_DOCS as usize);
        match header.encoding_kind()? {
            NumericEncoding::Const => {
                if matches_u64_range(header.min_val as u64, lo, hi, lo_inclusive, hi_inclusive) {
                    *out_mask = *active_mask;
                    Ok(active_count)
                } else {
                    *out_mask = [0; SELECTION_MASK_WORDS];
                    Ok(0)
                }
            }
            NumericEncoding::GcdForBp => {
                let Some((q_lo, q_hi)) = compute_u64_gcd_quotient_bounds(
                    header.min_val as u64,
                    header.gcd,
                    lo,
                    hi,
                    lo_inclusive,
                    hi_inclusive,
                ) else {
                    *out_mask = [0; SELECTION_MASK_WORDS];
                    return Ok(0);
                };
                let max_possible = max_value_for_bits(header.bit_width);
                if u64::from(q_lo) > max_possible {
                    *out_mask = [0; SELECTION_MASK_WORDS];
                    return Ok(0);
                }
                if q_lo == 0 && u64::from(q_hi) >= max_possible {
                    *out_mask = *active_mask;
                    return Ok(active_count);
                }
                let chunks = self.unpack_sub_batch_chunks(header, payload, sub_batch, block_idx)?;
                Ok(eval_u32_range_chunks_1024(
                    self.codec.arch(),
                    &chunks,
                    q_lo,
                    q_hi,
                    active_mask,
                    out_mask,
                ))
            }
            NumericEncoding::TableDict => {
                let mut match_bits = 0u64;
                for ord in 0..usize::from(header.dict_len) {
                    let v = read_dict_u64(payload, ord);
                    if matches_u64_range(v, lo, hi, lo_inclusive, hi_inclusive) {
                        match_bits |= 1u64 << ord;
                    }
                }
                if match_bits == 0 {
                    *out_mask = [0; SELECTION_MASK_WORDS];
                    return Ok(0);
                }
                let all_bits = all_dict_bits(header.dict_len);
                if match_bits == all_bits {
                    *out_mask = *active_mask;
                    return Ok(active_count);
                }
                let ord_off = table_dict_ordinals_offset(header.dict_len);
                let chunks = self.unpack_sub_batch_chunks(
                    header,
                    &payload[ord_off..],
                    sub_batch,
                    block_idx,
                )?;
                eval_table_dict_match_chunks_1024(
                    &chunks,
                    header.dict_len,
                    match_bits,
                    active_mask,
                    out_mask,
                    block_idx,
                )
            }
            NumericEncoding::Raw64B => Ok(eval_raw_u64_range_1024(
                self.codec.arch(),
                &payload[base_idx * 8..],
                valid_docs,
                lo,
                hi,
                lo_inclusive,
                hi_inclusive,
                active_mask,
                out_mask,
            )),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_single_sub_batch_f64(
        &self,
        header: &NumericBlockHeader,
        payload: &[u8],
        sub_batch: usize,
        active_mask: &[u64; SELECTION_MASK_WORDS],
        active_count: u32,
        lo: Option<f64>,
        hi: Option<f64>,
        lo_inclusive: bool,
        hi_inclusive: bool,
        out_mask: &mut [u64; SELECTION_MASK_WORDS],
        block_idx: usize,
    ) -> Result<u32, DocValuesError> {
        let base_idx = sub_batch * (SELECTION_MASK_DOCS as usize);
        let valid_docs = (header.value_count as usize)
            .saturating_sub(base_idx)
            .min(SELECTION_MASK_DOCS as usize);
        match header.encoding_kind()? {
            NumericEncoding::Const => {
                let v = f64::from_bits(header.min_val as u64);
                if matches_f64_range(v, lo, hi, lo_inclusive, hi_inclusive) {
                    *out_mask = *active_mask;
                    Ok(active_count)
                } else {
                    *out_mask = [0; SELECTION_MASK_WORDS];
                    Ok(0)
                }
            }
            NumericEncoding::GcdForBp => Err(DocValuesError::CorruptBlock {
                block_idx,
                reason: "GCD_FOR_BP forbidden for NumericF64".to_owned(),
            }),
            NumericEncoding::TableDict => {
                let mut match_bits = 0u64;
                for ord in 0..usize::from(header.dict_len) {
                    let v = f64::from_bits(read_dict_u64(payload, ord));
                    if matches_f64_range(v, lo, hi, lo_inclusive, hi_inclusive) {
                        match_bits |= 1u64 << ord;
                    }
                }
                if match_bits == 0 {
                    *out_mask = [0; SELECTION_MASK_WORDS];
                    return Ok(0);
                }
                let all_bits = all_dict_bits(header.dict_len);
                if match_bits == all_bits {
                    *out_mask = *active_mask;
                    return Ok(active_count);
                }
                let ord_off = table_dict_ordinals_offset(header.dict_len);
                let chunks = self.unpack_sub_batch_chunks(
                    header,
                    &payload[ord_off..],
                    sub_batch,
                    block_idx,
                )?;
                eval_table_dict_match_chunks_1024(
                    &chunks,
                    header.dict_len,
                    match_bits,
                    active_mask,
                    out_mask,
                    block_idx,
                )
            }
            NumericEncoding::Raw64B => Ok(eval_raw_f64_range_1024(
                self.codec.arch(),
                &payload[base_idx * 8..],
                valid_docs,
                lo,
                hi,
                lo_inclusive,
                hi_inclusive,
                active_mask,
                out_mask,
            )),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_multi_sub_batch_range<F>(
        &self,
        block: &MultiBlockView<'a>,
        sub_batch: usize,
        active_mask: &[u64; SELECTION_MASK_WORDS],
        out_mask: &mut [u64; SELECTION_MASK_WORDS],
        block_idx: usize,
        eval_quarter: F,
    ) -> Result<u32, DocValuesError>
    where
        F: Fn(
            &Self,
            &NumericBlockHeader,
            &[u8],
            usize,
            &[u64; SELECTION_MASK_WORDS],
            u32,
            &mut [u64; SELECTION_MASK_WORDS],
            usize,
        ) -> Result<u32, DocValuesError>,
    {
        let (end_offsets, _) =
            self.unpack_multi_sub_batch_end_offsets(block, sub_batch, block_idx)?;
        let base_off = block.header.sub_batch_base_offsets[sub_batch];
        let mut cached_key: Option<(usize, usize)> = None;
        let mut cached_mask = [0u64; SELECTION_MASK_WORDS];
        let full_mask = [u64::MAX; SELECTION_MASK_WORDS];
        *out_mask = [0; SELECTION_MASK_WORDS];
        let mut total_hits = 0u32;

        for (w, &word_raw) in active_mask.iter().enumerate() {
            let mut word = word_raw;
            let mut matched_word = 0u64;
            while word != 0 {
                let bit_idx = word.trailing_zeros() as usize;
                let in_batch = w * 64 + bit_idx;
                let start = if in_batch == 0 {
                    base_off
                } else {
                    end_offsets[in_batch - 1]
                };
                let end = end_offsets[in_batch];
                if start > end || end > block.header.total_values {
                    return Err(DocValuesError::CorruptBlock {
                        block_idx,
                        reason: format!("corrupt multi-valued doc span {start}..{end}"),
                    });
                }

                let mut hit = false;
                let mut cursor = start as usize;
                let limit = end as usize;
                while cursor < limit && !hit {
                    let q_global = cursor / (SELECTION_MASK_DOCS as usize);
                    let sub_idx = q_global / SUB_BATCHES_PER_BLOCK;
                    let sub_q = q_global % SUB_BATCHES_PER_BLOCK;
                    let q_start = q_global * (SELECTION_MASK_DOCS as usize);
                    let q_end = (q_start + SELECTION_MASK_DOCS as usize).min(limit);
                    if cached_key != Some((sub_idx, sub_q)) {
                        let (hdr, payload) =
                            self.open_multi_sub_block(block, sub_idx, block_idx)?;
                        let valid = (hdr.value_count as usize)
                            .saturating_sub(sub_q * (SELECTION_MASK_DOCS as usize))
                            .min(SELECTION_MASK_DOCS as usize)
                            as u32;
                        let mut q_active = [0u64; SELECTION_MASK_WORDS];
                        let q_active_cnt = PresenceSlice::AllPresent.and_with_live_mask_1024(
                            sub_q,
                            valid,
                            &full_mask,
                            self.codec.arch(),
                            &mut q_active,
                        );
                        eval_quarter(
                            self,
                            &hdr,
                            payload,
                            sub_q,
                            &q_active,
                            q_active_cnt,
                            &mut cached_mask,
                            block_idx,
                        )?;
                        cached_key = Some((sub_idx, sub_q));
                    }
                    let local_s = cursor - q_start;
                    let local_e = q_end - q_start;
                    if range_has_any_bit(&cached_mask, local_s, local_e) {
                        hit = true;
                    }
                    cursor = q_end;
                }
                if hit {
                    matched_word |= 1u64 << bit_idx;
                }
                word &= word - 1;
            }
            out_mask[w] = matched_word;
            total_hits += matched_word.count_ones();
        }
        Ok(total_hits)
    }

    fn for_each_multi_batch_1024<T: Copy>(
        &self,
        base_doc: u32,
        live_mask: &[u64; SELECTION_MASK_WORDS],
        f: &mut impl FnMut(u32, &[T]),
        decode_sub_range: impl Fn(
            &Self,
            &NumericBlockHeader,
            &[u8],
            usize,
            usize,
            usize,
            &mut Vec<T>,
        ) -> Result<(), DocValuesError>,
    ) -> Result<(), DocValuesError> {
        if base_doc >= self.doc_count {
            return Ok(());
        }
        if !(base_doc as usize).is_multiple_of(SELECTION_MASK_DOCS as usize) {
            let shift = (base_doc as usize) % (SELECTION_MASK_DOCS as usize);
            let aligned0 = base_doc - shift as u32;
            let aligned1 = aligned0.saturating_add(SELECTION_MASK_DOCS);
            let (live0, live1) = split_unaligned_live_mask(live_mask, shift);
            if live0.iter().any(|&w| w != 0) {
                self.for_each_multi_batch_1024_aligned(aligned0, &live0, f, &decode_sub_range)?;
            }
            if aligned1 < self.doc_count && live1.iter().any(|&w| w != 0) {
                self.for_each_multi_batch_1024_aligned(aligned1, &live1, f, &decode_sub_range)?;
            }
            return Ok(());
        }
        self.for_each_multi_batch_1024_aligned(base_doc, live_mask, f, &decode_sub_range)
    }

    fn for_each_multi_batch_1024_aligned<T: Copy>(
        &self,
        base_doc: u32,
        live_mask: &[u64; SELECTION_MASK_WORDS],
        f: &mut impl FnMut(u32, &[T]),
        decode_sub_range: &impl Fn(
            &Self,
            &NumericBlockHeader,
            &[u8],
            usize,
            usize,
            usize,
            &mut Vec<T>,
        ) -> Result<(), DocValuesError>,
    ) -> Result<(), DocValuesError> {
        debug_assert!((base_doc as usize).is_multiple_of(SELECTION_MASK_DOCS as usize));
        let block_idx = (base_doc as usize) / DOC_VALUES_BLOCK_DOCS;
        let sub_batch =
            ((base_doc as usize) % DOC_VALUES_BLOCK_DOCS) / (SELECTION_MASK_DOCS as usize);
        let valid_docs = (self.doc_count - base_doc).min(SELECTION_MASK_DOCS);
        let block = self.open_multi_block(block_idx)?;
        let mut active_mask = [0u64; SELECTION_MASK_WORDS];
        if block.presence.and_with_live_mask_1024(
            sub_batch,
            valid_docs,
            live_mask,
            self.codec.arch(),
            &mut active_mask,
        ) == 0
        {
            return Ok(());
        }
        let (end_offsets, _) =
            self.unpack_multi_sub_batch_end_offsets(&block, sub_batch, block_idx)?;
        let base_off = block.header.sub_batch_base_offsets[sub_batch];
        let mut scratch = Vec::new();
        for (w, &word_raw) in active_mask.iter().enumerate() {
            let mut word = word_raw;
            while word != 0 {
                let bit = word.trailing_zeros() as usize;
                let in_batch = w * 64 + bit;
                let start = if in_batch == 0 {
                    base_off
                } else {
                    end_offsets[in_batch - 1]
                };
                let end = end_offsets[in_batch];
                if start > end || end > block.header.total_values {
                    return Err(DocValuesError::CorruptBlock {
                        block_idx,
                        reason: format!(
                            "corrupt multi-valued doc span {start}..{end} (total_values={})",
                            block.header.total_values
                        ),
                    });
                }
                if start < end {
                    scratch.clear();
                    self.decode_multi_span_chunks(
                        &block,
                        start,
                        end,
                        block_idx,
                        &mut scratch,
                        decode_sub_range,
                    )?;
                    f(base_doc + in_batch as u32, &scratch);
                }
                word &= word - 1;
            }
        }
        Ok(())
    }
}

fn for_each_single_from_batch<T: Copy>(
    base_doc: u32,
    presence: &[u64; SELECTION_MASK_WORDS],
    values: &[T; SELECTION_MASK_DOCS as usize],
    f: &mut impl FnMut(u32, &[T]),
) {
    for (w, &word_raw) in presence.iter().enumerate() {
        let mut word = word_raw;
        while word != 0 {
            let bit = word.trailing_zeros() as usize;
            let offset = w * 64 + bit;
            f(base_doc + offset as u32, &[values[offset]]);
            word &= word - 1;
        }
    }
}

#[inline]
fn shl_mask_1024(mask: &[u64; SELECTION_MASK_WORDS], shift: usize) -> [u64; SELECTION_MASK_WORDS] {
    if shift == 0 {
        return *mask;
    }
    if shift >= SELECTION_MASK_DOCS as usize {
        return [0u64; SELECTION_MASK_WORDS];
    }
    let w_shift = shift / 64;
    let b_shift = shift % 64;
    let mut out = [0u64; SELECTION_MASK_WORDS];
    if b_shift == 0 {
        for (w, dst) in out.iter_mut().enumerate().skip(w_shift) {
            *dst = mask[w - w_shift];
        }
    } else {
        let inv = 64 - b_shift;
        for (w, dst) in out.iter_mut().enumerate().skip(w_shift) {
            let lo = mask[w - w_shift] << b_shift;
            let hi = if w > w_shift {
                mask[w - w_shift - 1] >> inv
            } else {
                0
            };
            *dst = lo | hi;
        }
    }
    out
}

#[inline]
fn shr_mask_1024(mask: &[u64; SELECTION_MASK_WORDS], shift: usize) -> [u64; SELECTION_MASK_WORDS] {
    if shift == 0 {
        return *mask;
    }
    if shift >= SELECTION_MASK_DOCS as usize {
        return [0u64; SELECTION_MASK_WORDS];
    }
    let w_shift = shift / 64;
    let b_shift = shift % 64;
    let mut out = [0u64; SELECTION_MASK_WORDS];
    if b_shift == 0 {
        for (w, dst) in out
            .iter_mut()
            .enumerate()
            .take(SELECTION_MASK_WORDS - w_shift)
        {
            *dst = mask[w + w_shift];
        }
    } else {
        let inv = 64 - b_shift;
        for (w, dst) in out
            .iter_mut()
            .enumerate()
            .take(SELECTION_MASK_WORDS - w_shift)
        {
            let lo = mask[w + w_shift] >> b_shift;
            let hi = if w + w_shift + 1 < SELECTION_MASK_WORDS {
                mask[w + w_shift + 1] << inv
            } else {
                0
            };
            *dst = lo | hi;
        }
    }
    out
}

#[inline]
fn split_unaligned_live_mask(
    live_mask: &[u64; SELECTION_MASK_WORDS],
    shift: usize,
) -> ([u64; SELECTION_MASK_WORDS], [u64; SELECTION_MASK_WORDS]) {
    (
        shl_mask_1024(live_mask, shift),
        shr_mask_1024(live_mask, (SELECTION_MASK_DOCS as usize) - shift),
    )
}

#[inline]
fn merge_unaligned_mask(
    m0: &[u64; SELECTION_MASK_WORDS],
    m1: &[u64; SELECTION_MASK_WORDS],
    shift: usize,
) -> [u64; SELECTION_MASK_WORDS] {
    let a = shr_mask_1024(m0, shift);
    let b = shl_mask_1024(m1, (SELECTION_MASK_DOCS as usize) - shift);
    let mut out = [0u64; SELECTION_MASK_WORDS];
    for ((dst, &av), &bv) in out.iter_mut().zip(&a).zip(&b) {
        *dst = av | bv;
    }
    out
}

#[inline]
const fn max_value_for_bits(bit_width: u8) -> u64 {
    if bit_width == 0 {
        0
    } else if bit_width >= 32 {
        u32::MAX as u64
    } else {
        (1u64 << bit_width) - 1
    }
}

#[inline]
const fn all_dict_bits(dict_len: u8) -> u64 {
    if dict_len >= 64 {
        u64::MAX
    } else {
        (1u64 << dict_len) - 1
    }
}

#[inline]
fn range_has_any_bit(mask: &[u64; SELECTION_MASK_WORDS], start: usize, end: usize) -> bool {
    let mut cur = start;
    while cur < end {
        let w = cur / 64;
        let bit_start = cur % 64;
        let word_end = ((w + 1) * 64).min(end);
        let len = word_end - cur;
        let sub_mask = if len == 64 {
            u64::MAX
        } else {
            ((1u64 << len) - 1) << bit_start
        };
        if (mask[w] & sub_mask) != 0 {
            return true;
        }
        cur = word_end;
    }
    false
}

#[cfg(test)]
mod sorted_bucket_runs_tests {
    use std::collections::BTreeMap;

    use super::*;

    fn next_u64(state: &mut u64) -> u64 {
        let mut x = *state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *state = x;
        x
    }

    /// Plain linear scan over windows as the reference oracle for bucket counts and crossings.
    fn reference_scan(
        bounds: &[NumericWindowBounds],
        counts: &[u32],
        doc_count: u32,
        interval_ms: i64,
        offset_ms: i64,
        hard_bounds: Option<(i64, i64)>,
    ) -> (BTreeMap<i64, u64>, Vec<u32>) {
        let (hmin, hmax) = hard_bounds.unwrap_or((i64::MIN, i64::MAX));
        let hmin_s = i64_to_sortable_u64(hmin);
        let hmax_s = i64_to_sortable_u64(hmax);
        let mut buckets: BTreeMap<i64, u64> = BTreeMap::new();
        let mut crossings = Vec::new();
        for (w, &bnd) in bounds.iter().enumerate() {
            if !bnd.has_present() {
                continue;
            }
            if bnd.max_sortable < hmin_s || bnd.min_sortable > hmax_s {
                continue;
            }
            let base_doc = (w as u32) * SELECTION_MASK_DOCS;
            if bnd.min_sortable < hmin_s || bnd.max_sortable > hmax_s {
                crossings.push(base_doc);
                continue;
            }
            let lo_ts = (bnd.min_sortable ^ (1_u64 << 63)) as i64;
            let hi_ts = (bnd.max_sortable ^ (1_u64 << 63)) as i64;
            let (Some(lo_s), Some(hi_s)) =
                (lo_ts.checked_sub(offset_ms), hi_ts.checked_sub(offset_ms))
            else {
                crossings.push(base_doc);
                continue;
            };
            let b_lo = lo_s.div_euclid(interval_ms);
            let b_hi = hi_s.div_euclid(interval_ms);
            if b_lo != b_hi {
                crossings.push(base_doc);
                continue;
            }
            let cnt = if !bnd.has_missing() {
                u64::from((doc_count - base_doc).min(SELECTION_MASK_DOCS))
            } else {
                u64::from(counts[w])
            };
            if cnt > 0 {
                *buckets.entry(b_lo).or_default() += cnt;
            }
        }
        (buckets, crossings)
    }

    fn run_fast(
        index: &NumericWindowIndex,
        counts: &[u32],
        doc_count: u32,
        interval_ms: i64,
        offset_ms: i64,
        hard_bounds: Option<(i64, i64)>,
    ) -> (bool, BTreeMap<i64, u64>, Vec<u32>) {
        let mut buckets: BTreeMap<i64, u64> = BTreeMap::new();
        let mut crossings = Vec::new();
        let used = index
            .walk_sorted_fixed_bucket_runs_i64(
                doc_count,
                interval_ms,
                offset_ms,
                hard_bounds,
                |event| match event {
                    SortedBucketRun::Bucket(b, c) => *buckets.entry(b).or_default() += c,
                    SortedBucketRun::Crossing(doc) => crossings.push(doc),
                },
                |doc| Ok(counts[(doc / SELECTION_MASK_DOCS) as usize]),
            )
            .expect("walk should succeed");
        (used, buckets, crossings)
    }

    #[test]
    fn sorted_bucket_runs_handles_missing_tail_and_hard_bounds() {
        // Bug 1: trailing all-missing windows with hard_bounds previously returned nothing.
        let bounds = vec![
            NumericWindowBounds::new(i64_to_sortable_u64(100), i64_to_sortable_u64(200), false),
            NumericWindowBounds::new(i64_to_sortable_u64(300), i64_to_sortable_u64(400), false),
            NumericWindowBounds::ALL_MISSING,
            NumericWindowBounds::ALL_MISSING,
        ];
        let counts = vec![1024, 1024, 0, 0];
        let doc_count = 4 * SELECTION_MASK_DOCS;
        let idx = NumericWindowIndex::from_bounds(bounds.clone().into_boxed_slice());
        assert!(idx.is_sorted);
        let (used, got_b, got_c) = run_fast(&idx, &counts, doc_count, 1000, 0, Some((150, 500)));
        assert!(used);
        let (exp_b, exp_c) = reference_scan(&bounds, &counts, doc_count, 1000, 0, Some((150, 500)));
        assert_eq!(got_b, exp_b);
        assert_eq!(got_c, exp_c);
        assert_eq!(got_c, vec![0]);
        assert_eq!(got_b.get(&0).copied(), Some(1024));

        // Bug 2: trailing all-missing windows without hard_bounds previously merged bucket 1 into 0.
        let bounds2 = vec![
            NumericWindowBounds::new(i64_to_sortable_u64(10), i64_to_sortable_u64(20), false),
            NumericWindowBounds::new(i64_to_sortable_u64(30), i64_to_sortable_u64(40), false),
            NumericWindowBounds::new(i64_to_sortable_u64(50), i64_to_sortable_u64(60), false),
            NumericWindowBounds::new(i64_to_sortable_u64(110), i64_to_sortable_u64(120), false),
            NumericWindowBounds::ALL_MISSING,
            NumericWindowBounds::ALL_MISSING,
            NumericWindowBounds::ALL_MISSING,
        ];
        let counts2 = vec![1024, 1024, 1024, 1024, 0, 0, 0];
        let doc_count2 = 7 * SELECTION_MASK_DOCS;
        let idx2 = NumericWindowIndex::from_bounds(bounds2.clone().into_boxed_slice());
        assert!(idx2.is_sorted);
        let (used2, got_b2, got_c2) = run_fast(&idx2, &counts2, doc_count2, 100, 0, None);
        assert!(used2);
        let (exp_b2, exp_c2) = reference_scan(&bounds2, &counts2, doc_count2, 100, 0, None);
        assert_eq!(got_b2, exp_b2);
        assert_eq!(got_c2, exp_c2);
        assert_eq!(got_b2.get(&0).copied(), Some(3 * 1024));
        assert_eq!(got_b2.get(&1).copied(), Some(1024));
    }

    #[test]
    fn sorted_bucket_runs_matches_reference_across_random_layouts() {
        let mut rng = 0x5eed_c0de_f601_u64;
        for case in 0..400_u32 {
            let num_windows = (next_u64(&mut rng) % 40) as usize;
            let layout = case % 6;
            let tail_docs = (next_u64(&mut rng) % u64::from(SELECTION_MASK_DOCS)) as u32 + 1;
            let doc_count = if num_windows == 0 {
                0
            } else {
                (num_windows as u32 - 1) * SELECTION_MASK_DOCS + tail_docs
            };

            let mut cur_ts = -1000_i64 + (next_u64(&mut rng) % 2000) as i64;
            let mut bounds = Vec::with_capacity(num_windows);
            let mut counts = Vec::with_capacity(num_windows);

            let prefix_missing = match layout {
                1 | 3 => (next_u64(&mut rng) % (num_windows as u64 + 1)) as usize,
                _ => 0,
            };
            let suffix_missing = match layout {
                2 | 3 => (next_u64(&mut rng) % (num_windows as u64 + 1)) as usize,
                _ => 0,
            };

            for w in 0..num_windows {
                let win_len =
                    (doc_count - (w as u32) * SELECTION_MASK_DOCS).min(SELECTION_MASK_DOCS);
                let is_all_missing = match layout {
                    0 => false, // dense/partial only
                    1 => w < prefix_missing,
                    2 => w >= num_windows.saturating_sub(suffix_missing),
                    3 => w < prefix_missing || w >= num_windows.saturating_sub(suffix_missing),
                    4 => true, // all windows missing
                    _ => next_u64(&mut rng).is_multiple_of(3),
                };
                if is_all_missing {
                    bounds.push(NumericWindowBounds::ALL_MISSING);
                    counts.push(0);
                    continue;
                }
                let gap = (next_u64(&mut rng) % 80) as i64;
                let span = (next_u64(&mut rng) % 60) as i64;
                let lo = cur_ts.saturating_add(gap);
                let hi = lo.saturating_add(span);
                cur_ts = hi;
                let partial_missing = next_u64(&mut rng).is_multiple_of(3);
                let present = if partial_missing {
                    ((next_u64(&mut rng) % u64::from(win_len)) as u32).max(1)
                } else {
                    win_len
                };
                let has_missing = present < win_len;
                bounds.push(NumericWindowBounds::new(
                    i64_to_sortable_u64(lo),
                    i64_to_sortable_u64(hi),
                    has_missing,
                ));
                counts.push(present);
            }

            let idx = NumericWindowIndex::from_bounds(bounds.clone().into_boxed_slice());
            assert!(idx.is_sorted, "case {case} must be sorted");

            let intervals = [1_i64, 17, 50, 100, 500];
            let offsets = [-13_i64, 0, 29];
            let interval_ms = intervals[(next_u64(&mut rng) as usize) % intervals.len()];
            let offset_ms = offsets[(next_u64(&mut rng) as usize) % offsets.len()];
            let hard_bounds_choices = [
                None,
                Some((-500_i64, 500_i64)),
                Some((0_i64, cur_ts.saturating_sub(20))),
                Some((cur_ts.saturating_add(100), cur_ts.saturating_add(500))),
                Some((-10_000_i64, -9_000_i64)),
                Some((-100_i64, cur_ts.saturating_add(10))),
            ];
            let hard_bounds =
                hard_bounds_choices[(next_u64(&mut rng) as usize) % hard_bounds_choices.len()];

            let (used, got_b, got_c) = run_fast(
                &idx,
                &counts,
                doc_count,
                interval_ms,
                offset_ms,
                hard_bounds,
            );
            assert!(used, "case {case}");
            let (exp_b, exp_c) = reference_scan(
                &bounds,
                &counts,
                doc_count,
                interval_ms,
                offset_ms,
                hard_bounds,
            );
            assert_eq!(
                got_b, exp_b,
                "buckets mismatch in case {case} layout {layout}"
            );
            assert_eq!(
                got_c, exp_c,
                "crossings mismatch in case {case} layout {layout}"
            );
        }
    }
}
