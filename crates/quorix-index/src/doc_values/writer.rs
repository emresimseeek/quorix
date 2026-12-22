//! Section 4 (`DOC_VALUES`) columnar builder and `.qseg` integration
//!.
//!
//! # Single-Valued Dense Placeholder Invariant
//! For single-valued blocks with [`PresenceKind::Bitmap`], missing document slots are filled with
//! a dense placeholder value (`min_present` for integers, `first_present` for `f64`/`bool`) and
//! masked out by the 512-byte presence bitmap. This design guarantees:
//! 1. `O(1)` `doc_idx -> val[doc_idx]` lookup with zero prefix-popcount indirection.
//! 2. Branchless 1024-doc SIMD range evaluation directly over `GCD_FOR_BP` packed arrays.
//! 3. Zero distortion of `CONST`, Euclidean `GCD`, or `TABLE_DICT` cardinality.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`).

use std::collections::BTreeMap;

use quorix_common::FieldId;
use xxhash_rust::xxh3::xxh3_64;

use crate::doc_values::format::{
    BP128_CHUNKS_PER_BLOCK, ColumnKind, DOC_VALUES_ALIGN, DOC_VALUES_BLOCK_DOCS,
    DOC_VALUES_HEADER_LEN, DocValuesError, DocValuesSectionHeader, FIELD_COLUMN_DIR_ENTRY_LEN,
    FieldColumnDirEntry, MultiValuedBlockHeader, NUMERIC_BLOCK_HEADER_LEN, NumericBlockHeader,
    NumericEncoding, SUB_BATCHES_PER_BLOCK, padded_offset_table_bytes,
};
use crate::doc_values::numeric::{
    encode_all_missing_header, encode_bool_block, encode_f64_block, encode_i64_block,
    encode_u64_block,
};
use crate::doc_values::presence::{PresenceBitmap, PresenceKind};
use crate::doc_values::sorted_keyword::{
    EncodedSortedKeywordColumn, KeywordDictionary, encode_sorted_keyword_dense_column,
    encode_sorted_keyword_multi_column, encode_sorted_keyword_multi_from_ordinals,
    encode_sorted_keyword_single_column, encode_sorted_keyword_single_from_ordinals,
};
use crate::postings::{BLOCK_LEN, Bp128Codec, MAX_ENCODED_BYTES};
use crate::qseg::{FieldInfosProto, MAX_QSEG_DOC_COUNT, QsegError, QsegWriter, SectionKind};

/// Per-column encoding summary returned by [`DocValuesSectionWriter::finish`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ColumnWriteStats {
    /// Numeric field identifier.
    pub field_id: FieldId,
    /// Logical column kind.
    pub column_kind: ColumnKind,
    /// Whether the column is multi-valued.
    pub multi_valued: bool,
    /// Number of top-level 4096-doc blocks.
    pub block_count: u32,
    /// Encoded column payload byte length (excluding section header/directory padding).
    pub data_len: u64,
    /// Uncompressed raw byte baseline (`elem_bytes * value_count`).
    pub raw_bytes: u64,
    /// Count of numeric blocks/sub-blocks encoded with each [`NumericEncoding`] discriminant.
    pub encoding_counts: [usize; 4],
}

impl ColumnWriteStats {
    /// Returns the compression ratio `raw_bytes / data_len` (or `0.0` if `data_len == 0`).
    #[must_use]
    pub fn compression_ratio(&self) -> f64 {
        if self.data_len == 0 {
            0.0
        } else {
            self.raw_bytes as f64 / self.data_len as f64
        }
    }

    /// Returns the number of blocks/sub-blocks encoded with `encoding`.
    #[must_use]
    pub const fn count_for(&self, encoding: NumericEncoding) -> usize {
        self.encoding_counts[encoding as usize]
    }
}

/// Summary returned after serializing a complete Section 4 (`DOC_VALUES`) payload.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DocValuesWriteSummary {
    /// Total segment document count recorded in the header.
    pub doc_count: u32,
    /// Number of columns written into the directory.
    pub field_count: u32,
    /// Total byte length of the serialized Section 4 payload.
    pub section_len: usize,
    /// Per-column encoding and compression statistics ordered by `field_id`.
    pub columns: Vec<ColumnWriteStats>,
}

struct StagedColumn {
    field_id: FieldId,
    column_kind: ColumnKind,
    multi_valued: bool,
    block_count: u32,
    payload: Vec<u8>,
    stats: ColumnWriteStats,
}

/// 4-byte magic prefix for Zstd-3 wrapped Section 4 (`DOC_VALUES`) payload (`QDV2`).
pub const DOC_VALUES_ZSTD_MAGIC: [u8; 4] = *b"QDV2";

/// Wire version for `QDV2`.
pub const DOC_VALUES_ZSTD_VERSION: u16 = 2;

/// Fixed byte length of the `QDV2` wrapper header (`magic[4] + ver[2] + flags[2] + raw_len[4] + crc32[4]`).
pub const DOC_VALUES_ZSTD_HEADER_LEN: usize = 16;

/// Default Zstd compression level for `QDV2` DocValues payloads.
pub const DOC_VALUES_ZSTD_LEVEL: i32 = 3;

/// Wraps a raw `QDV1` DocValues section in `QDV2` if Zstd-3 saves bytes; otherwise returns `raw`.
pub fn maybe_compress_doc_values_zstd(raw: Vec<u8>) -> Vec<u8> {
    if raw.len() < 256 {
        return raw;
    }
    let Ok(raw_len_u32) = u32::try_from(raw.len()) else {
        return raw;
    };
    let Ok(comp) = zstd::bulk::compress(&raw, DOC_VALUES_ZSTD_LEVEL) else {
        return raw;
    };
    if DOC_VALUES_ZSTD_HEADER_LEN + comp.len() >= raw.len() {
        return raw;
    }
    let mut out = Vec::with_capacity(DOC_VALUES_ZSTD_HEADER_LEN + comp.len());
    out.extend_from_slice(&DOC_VALUES_ZSTD_MAGIC);
    out.extend_from_slice(&DOC_VALUES_ZSTD_VERSION.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&raw_len_u32.to_le_bytes());
    let crc = quorix_storage::crc32c(&out[..12]);
    out.extend_from_slice(&crc.to_le_bytes());
    out.extend_from_slice(&comp);
    out
}

/// Encoded top-level 4096-doc blocks of one column under construction.
///
/// Filled by the `push_*_block` methods of [`DocValuesSectionWriter`], which accept the column
/// in consecutive chunks of [`DOC_VALUES_BLOCK_DOCS`] documents (only the last chunk may be
/// shorter), and turned into a column by [`DocValuesSectionWriter::add_streamed_column`]. The
/// produced bytes equal those of the matching one-shot `add_*_column` call.
#[derive(Debug, Default)]
pub struct ColumnBlockStream {
    blocks: Vec<Vec<u8>>,
    encoding_counts: [usize; 4],
    docs: u64,
    raw_bytes: u64,
}

impl ColumnBlockStream {
    /// Creates an empty stream.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates an empty stream with room for `blocks` encoded blocks.
    #[must_use]
    pub fn with_capacity(blocks: usize) -> Self {
        Self {
            blocks: Vec::with_capacity(blocks),
            ..Self::default()
        }
    }

    /// Returns the number of documents pushed so far.
    #[must_use]
    pub const fn doc_count(&self) -> u64 {
        self.docs
    }

    fn check_next(&self, len: usize) -> Result<(), DocValuesError> {
        if len == 0 || len > DOC_VALUES_BLOCK_DOCS {
            return Err(DocValuesError::LayoutOverflow {
                reason: "column block must hold 1..=4096 documents",
            });
        }
        if !self.docs.is_multiple_of(DOC_VALUES_BLOCK_DOCS as u64) {
            return Err(DocValuesError::LayoutOverflow {
                reason: "column block pushed after a short block",
            });
        }
        Ok(())
    }

    fn push_all_missing(&mut self, len: usize, elem_bytes: u64) {
        let header = encode_all_missing_header(len as u32);
        self.blocks.push(header.to_le_bytes().to_vec());
        self.docs += len as u64;
        self.raw_bytes = self
            .raw_bytes
            .saturating_add((len as u64).saturating_mul(elem_bytes));
    }

    fn push_single(
        &mut self,
        header: &NumericBlockHeader,
        presence: PresenceKind,
        bitmap: &PresenceBitmap,
        payload: &[u8],
        len: usize,
        elem_bytes: u64,
    ) {
        self.encoding_counts[header.encoding as usize] += 1;
        self.blocks.push(assemble_single_valued_block(
            header, presence, bitmap, payload,
        ));
        self.docs += len as u64;
        self.raw_bytes = self
            .raw_bytes
            .saturating_add((len as u64).saturating_mul(elem_bytes));
    }
}

/// Builder that encodes numeric, date, boolean, and reserved keyword columns into a 64B-aligned
/// Section 4 (`DOC_VALUES`) `QDV1` binary payload.
pub struct DocValuesSectionWriter {
    doc_count: u32,
    codec: Bp128Codec,
    columns: BTreeMap<u32, StagedColumn>,
}

impl DocValuesSectionWriter {
    /// Creates a new Section 4 writer for a segment with `doc_count` documents (`<= i32::MAX`).
    pub fn new(doc_count: u32) -> Result<Self, DocValuesError> {
        if doc_count > MAX_QSEG_DOC_COUNT {
            return Err(DocValuesError::DocCountExceedsLimit { doc_count });
        }
        Ok(Self {
            doc_count,
            codec: Bp128Codec::new(),
            columns: BTreeMap::new(),
        })
    }

    /// Overrides the [`Bp128Codec`] used for `SIMD-BP128` packing (e.g., pinning scalar mode).
    #[must_use]
    pub const fn with_codec(mut self, codec: Bp128Codec) -> Self {
        self.codec = codec;
        self
    }

    /// Returns the segment document count.
    #[must_use]
    pub const fn doc_count(&self) -> u32 {
        self.doc_count
    }

    /// Adds a nullable single-valued `i64` column ([`ColumnKind::NumericI64`]).
    pub fn add_i64_column(
        &mut self,
        field_id: FieldId,
        values: &[Option<i64>],
    ) -> Result<&mut Self, DocValuesError> {
        self.add_single_i64_like(field_id, ColumnKind::NumericI64, values)
    }

    /// Adds a dense (`ALL_PRESENT`) single-valued `i64` column ([`ColumnKind::NumericI64`]).
    pub fn add_dense_i64_column(
        &mut self,
        field_id: FieldId,
        values: &[i64],
    ) -> Result<&mut Self, DocValuesError> {
        self.add_dense_i64_like(field_id, ColumnKind::NumericI64, values)
    }

    /// Adds a nullable single-valued epoch-millisecond timestamp column ([`ColumnKind::DateMillis`]).
    pub fn add_date_millis_column(
        &mut self,
        field_id: FieldId,
        values: &[Option<i64>],
    ) -> Result<&mut Self, DocValuesError> {
        self.add_single_i64_like(field_id, ColumnKind::DateMillis, values)
    }

    /// Adds a dense (`ALL_PRESENT`) single-valued epoch-millisecond timestamp column
    /// ([`ColumnKind::DateMillis`]).
    pub fn add_dense_date_millis_column(
        &mut self,
        field_id: FieldId,
        values: &[i64],
    ) -> Result<&mut Self, DocValuesError> {
        self.add_dense_i64_like(field_id, ColumnKind::DateMillis, values)
    }

    /// Adds a nullable single-valued `u64` column ([`ColumnKind::NumericU64`]).
    pub fn add_u64_column(
        &mut self,
        field_id: FieldId,
        values: &[Option<u64>],
    ) -> Result<&mut Self, DocValuesError> {
        self.check_new_column(field_id, values.len())?;
        let mut stream = ColumnBlockStream::with_capacity(self.expected_block_count());
        for chunk in values.chunks(DOC_VALUES_BLOCK_DOCS) {
            self.push_u64_block(&mut stream, chunk)?;
        }
        self.add_streamed_column(field_id, ColumnKind::NumericU64, false, stream)
    }

    /// Adds a dense (`ALL_PRESENT`) single-valued `u64` column ([`ColumnKind::NumericU64`]).
    pub fn add_dense_u64_column(
        &mut self,
        field_id: FieldId,
        values: &[u64],
    ) -> Result<&mut Self, DocValuesError> {
        self.check_new_column(field_id, values.len())?;
        let mut encoding_counts = [0usize; 4];
        let mut blocks = Vec::with_capacity(self.expected_block_count());
        let dummy_bitmap = PresenceBitmap::new_empty();

        for chunk in values.chunks(DOC_VALUES_BLOCK_DOCS) {
            let (header, payload) = encode_u64_block(chunk, PresenceKind::AllPresent, &self.codec)?;
            encoding_counts[header.encoding as usize] += 1;
            blocks.push(assemble_single_valued_block(
                &header,
                PresenceKind::AllPresent,
                &dummy_bitmap,
                &payload,
            ));
        }

        let raw_bytes = u64::from(self.doc_count) * 8;
        self.insert_column(
            field_id,
            ColumnKind::NumericU64,
            false,
            &blocks,
            raw_bytes,
            encoding_counts,
        )
    }

    /// Adds a nullable single-valued `f64` column ([`ColumnKind::NumericF64`]).
    pub fn add_f64_column(
        &mut self,
        field_id: FieldId,
        values: &[Option<f64>],
    ) -> Result<&mut Self, DocValuesError> {
        self.check_new_column(field_id, values.len())?;
        let mut stream = ColumnBlockStream::with_capacity(self.expected_block_count());
        for chunk in values.chunks(DOC_VALUES_BLOCK_DOCS) {
            self.push_f64_block(&mut stream, chunk)?;
        }
        self.add_streamed_column(field_id, ColumnKind::NumericF64, false, stream)
    }

    /// Adds a dense (`ALL_PRESENT`) single-valued `f64` column ([`ColumnKind::NumericF64`]).
    pub fn add_dense_f64_column(
        &mut self,
        field_id: FieldId,
        values: &[f64],
    ) -> Result<&mut Self, DocValuesError> {
        self.check_new_column(field_id, values.len())?;
        let mut encoding_counts = [0usize; 4];
        let mut blocks = Vec::with_capacity(self.expected_block_count());
        let dummy_bitmap = PresenceBitmap::new_empty();

        for chunk in values.chunks(DOC_VALUES_BLOCK_DOCS) {
            let (header, payload) = encode_f64_block(chunk, PresenceKind::AllPresent, &self.codec)?;
            encoding_counts[header.encoding as usize] += 1;
            blocks.push(assemble_single_valued_block(
                &header,
                PresenceKind::AllPresent,
                &dummy_bitmap,
                &payload,
            ));
        }

        let raw_bytes = u64::from(self.doc_count) * 8;
        self.insert_column(
            field_id,
            ColumnKind::NumericF64,
            false,
            &blocks,
            raw_bytes,
            encoding_counts,
        )
    }

    /// Adds a nullable single-valued `bool` column ([`ColumnKind::Boolean`]).
    pub fn add_bool_column(
        &mut self,
        field_id: FieldId,
        values: &[Option<bool>],
    ) -> Result<&mut Self, DocValuesError> {
        self.check_new_column(field_id, values.len())?;
        let mut stream = ColumnBlockStream::with_capacity(self.expected_block_count());
        for chunk in values.chunks(DOC_VALUES_BLOCK_DOCS) {
            self.push_bool_block(&mut stream, chunk)?;
        }
        self.add_streamed_column(field_id, ColumnKind::Boolean, false, stream)
    }

    /// Adds a dense (`ALL_PRESENT`) single-valued `bool` column ([`ColumnKind::Boolean`]).
    pub fn add_dense_bool_column(
        &mut self,
        field_id: FieldId,
        values: &[bool],
    ) -> Result<&mut Self, DocValuesError> {
        self.check_new_column(field_id, values.len())?;
        let mut encoding_counts = [0usize; 4];
        let mut blocks = Vec::with_capacity(self.expected_block_count());
        let dummy_bitmap = PresenceBitmap::new_empty();

        for chunk in values.chunks(DOC_VALUES_BLOCK_DOCS) {
            let (header, payload) =
                encode_bool_block(chunk, PresenceKind::AllPresent, &self.codec)?;
            encoding_counts[header.encoding as usize] += 1;
            blocks.push(assemble_single_valued_block(
                &header,
                PresenceKind::AllPresent,
                &dummy_bitmap,
                &payload,
            ));
        }

        let raw_bytes = u64::from(self.doc_count);
        self.insert_column(
            field_id,
            ColumnKind::Boolean,
            false,
            &blocks,
            raw_bytes,
            encoding_counts,
        )
    }

    /// Adds a multi-valued `i64` column (`FIELD_INFOS.multi_valued == true`).
    pub fn add_multi_i64_column<S: AsRef<[i64]>>(
        &mut self,
        field_id: FieldId,
        values: &[S],
    ) -> Result<&mut Self, DocValuesError> {
        self.add_multi_i64_like(field_id, ColumnKind::NumericI64, values)
    }

    /// Adds a multi-valued epoch-millisecond timestamp column (`FIELD_INFOS.multi_valued == true`).
    pub fn add_multi_date_millis_column<S: AsRef<[i64]>>(
        &mut self,
        field_id: FieldId,
        values: &[S],
    ) -> Result<&mut Self, DocValuesError> {
        self.add_multi_i64_like(field_id, ColumnKind::DateMillis, values)
    }

    /// Adds a multi-valued `u64` column (`FIELD_INFOS.multi_valued == true`).
    pub fn add_multi_u64_column<S: AsRef<[u64]>>(
        &mut self,
        field_id: FieldId,
        values: &[S],
    ) -> Result<&mut Self, DocValuesError> {
        self.add_multi_generic(
            field_id,
            ColumnKind::NumericU64,
            8,
            values,
            |slice, codec| encode_u64_block(slice, PresenceKind::AllPresent, codec),
        )
    }

    /// Adds a multi-valued `f64` column (`FIELD_INFOS.multi_valued == true`).
    pub fn add_multi_f64_column<S: AsRef<[f64]>>(
        &mut self,
        field_id: FieldId,
        values: &[S],
    ) -> Result<&mut Self, DocValuesError> {
        self.add_multi_generic(
            field_id,
            ColumnKind::NumericF64,
            8,
            values,
            |slice, codec| encode_f64_block(slice, PresenceKind::AllPresent, codec),
        )
    }

    /// Adds a multi-valued `bool` column (`FIELD_INFOS.multi_valued == true`).
    pub fn add_multi_bool_column<S: AsRef<[bool]>>(
        &mut self,
        field_id: FieldId,
        values: &[S],
    ) -> Result<&mut Self, DocValuesError> {
        self.add_multi_generic(field_id, ColumnKind::Boolean, 1, values, |slice, codec| {
            encode_bool_block(slice, PresenceKind::AllPresent, codec)
        })
    }

    /// Adds a nullable single-valued sorted keyword column ([`ColumnKind::SortedKeyword`]).
    pub fn add_sorted_keyword_column<T: AsRef<[u8]>>(
        &mut self,
        field_id: FieldId,
        values: &[Option<T>],
    ) -> Result<&mut Self, DocValuesError> {
        self.check_new_column(field_id, values.len())?;
        let encoded = encode_sorted_keyword_single_column(values, &self.codec)?;
        let data_len = encoded.payload.len() as u64;
        self.columns.insert(
            field_id.as_u32(),
            StagedColumn {
                field_id,
                column_kind: ColumnKind::SortedKeyword,
                multi_valued: false,
                block_count: encoded.block_count,
                payload: encoded.payload,
                stats: ColumnWriteStats {
                    field_id,
                    column_kind: ColumnKind::SortedKeyword,
                    multi_valued: false,
                    block_count: encoded.block_count,
                    data_len,
                    raw_bytes: encoded.raw_bytes,
                    encoding_counts: [0usize; 4],
                },
            },
        );
        Ok(self)
    }

    /// Adds a dense (`ALL_PRESENT`) single-valued sorted keyword column
    /// ([`ColumnKind::SortedKeyword`]).
    pub fn add_dense_sorted_keyword_column<T: AsRef<[u8]>>(
        &mut self,
        field_id: FieldId,
        values: &[T],
    ) -> Result<&mut Self, DocValuesError> {
        self.check_new_column(field_id, values.len())?;
        let encoded = encode_sorted_keyword_dense_column(values, &self.codec)?;
        let data_len = encoded.payload.len() as u64;
        self.columns.insert(
            field_id.as_u32(),
            StagedColumn {
                field_id,
                column_kind: ColumnKind::SortedKeyword,
                multi_valued: false,
                block_count: encoded.block_count,
                payload: encoded.payload,
                stats: ColumnWriteStats {
                    field_id,
                    column_kind: ColumnKind::SortedKeyword,
                    multi_valued: false,
                    block_count: encoded.block_count,
                    data_len,
                    raw_bytes: encoded.raw_bytes,
                    encoding_counts: [0usize; 4],
                },
            },
        );
        Ok(self)
    }

    /// Adds a multi-valued sorted keyword column ([`ColumnKind::SortedKeyword`],
    /// `FIELD_INFOS.multi_valued == true`).
    pub fn add_sorted_keyword_multi_column<S, T>(
        &mut self,
        field_id: FieldId,
        values: &[S],
    ) -> Result<&mut Self, DocValuesError>
    where
        S: AsRef<[T]>,
        T: AsRef<[u8]>,
    {
        self.check_new_column(field_id, values.len())?;
        let encoded = encode_sorted_keyword_multi_column(values, &self.codec)?;
        let data_len = encoded.payload.len() as u64;
        self.columns.insert(
            field_id.as_u32(),
            StagedColumn {
                field_id,
                column_kind: ColumnKind::SortedKeyword,
                multi_valued: true,
                block_count: encoded.block_count,
                payload: encoded.payload,
                stats: ColumnWriteStats {
                    field_id,
                    column_kind: ColumnKind::SortedKeyword,
                    multi_valued: true,
                    block_count: encoded.block_count,
                    data_len,
                    raw_bytes: encoded.raw_bytes,
                    encoding_counts: [0usize; 4],
                },
            },
        );
        Ok(self)
    }

    /// Encodes the next chunk of a nullable single-valued `i64` or date column.
    ///
    /// Every chunk but the last must hold exactly [`DOC_VALUES_BLOCK_DOCS`] documents.
    pub fn push_i64_block(
        &self,
        stream: &mut ColumnBlockStream,
        chunk: &[Option<i64>],
    ) -> Result<(), DocValuesError> {
        stream.check_next(chunk.len())?;
        let mut bitmap = PresenceBitmap::new_empty();
        let mut min_present: Option<i64> = None;
        for (i, opt) in chunk.iter().enumerate() {
            if let Some(v) = *opt {
                bitmap.set(i);
                min_present = Some(min_present.map_or(v, |m| m.min(v)));
            }
        }
        let presence = bitmap.classify(chunk.len());
        let Some(placeholder) = min_present else {
            stream.push_all_missing(chunk.len(), 8);
            return Ok(());
        };
        let dense: Vec<i64> = chunk.iter().map(|o| o.unwrap_or(placeholder)).collect();
        let (header, payload) = encode_i64_block(&dense, presence, &self.codec)?;
        stream.push_single(&header, presence, &bitmap, &payload, chunk.len(), 8);
        Ok(())
    }

    /// Encodes the next chunk of a nullable single-valued `u64` column (see
    /// [`Self::push_i64_block`] for the chunking contract).
    pub fn push_u64_block(
        &self,
        stream: &mut ColumnBlockStream,
        chunk: &[Option<u64>],
    ) -> Result<(), DocValuesError> {
        stream.check_next(chunk.len())?;
        let mut bitmap = PresenceBitmap::new_empty();
        let mut min_present: Option<u64> = None;
        for (i, opt) in chunk.iter().enumerate() {
            if let Some(v) = *opt {
                bitmap.set(i);
                min_present = Some(min_present.map_or(v, |m| m.min(v)));
            }
        }
        let presence = bitmap.classify(chunk.len());
        let Some(placeholder) = min_present else {
            stream.push_all_missing(chunk.len(), 8);
            return Ok(());
        };
        let dense: Vec<u64> = chunk.iter().map(|o| o.unwrap_or(placeholder)).collect();
        let (header, payload) = encode_u64_block(&dense, presence, &self.codec)?;
        stream.push_single(&header, presence, &bitmap, &payload, chunk.len(), 8);
        Ok(())
    }

    /// Encodes the next chunk of a nullable single-valued `f64` column (see
    /// [`Self::push_i64_block`] for the chunking contract).
    pub fn push_f64_block(
        &self,
        stream: &mut ColumnBlockStream,
        chunk: &[Option<f64>],
    ) -> Result<(), DocValuesError> {
        stream.check_next(chunk.len())?;
        let mut bitmap = PresenceBitmap::new_empty();
        let mut first_present: Option<f64> = None;
        for (i, opt) in chunk.iter().enumerate() {
            if let Some(v) = *opt {
                bitmap.set(i);
                if first_present.is_none() {
                    first_present = Some(v);
                }
            }
        }
        let presence = bitmap.classify(chunk.len());
        let Some(placeholder) = first_present else {
            stream.push_all_missing(chunk.len(), 8);
            return Ok(());
        };
        let dense: Vec<f64> = chunk.iter().map(|o| o.unwrap_or(placeholder)).collect();
        let (header, payload) = encode_f64_block(&dense, presence, &self.codec)?;
        stream.push_single(&header, presence, &bitmap, &payload, chunk.len(), 8);
        Ok(())
    }

    /// Encodes the next chunk of a nullable single-valued `bool` column (see
    /// [`Self::push_i64_block`] for the chunking contract).
    pub fn push_bool_block(
        &self,
        stream: &mut ColumnBlockStream,
        chunk: &[Option<bool>],
    ) -> Result<(), DocValuesError> {
        stream.check_next(chunk.len())?;
        let mut bitmap = PresenceBitmap::new_empty();
        let mut first_present: Option<bool> = None;
        for (i, opt) in chunk.iter().enumerate() {
            if let Some(v) = *opt {
                bitmap.set(i);
                if first_present.is_none() {
                    first_present = Some(v);
                }
            }
        }
        let presence = bitmap.classify(chunk.len());
        let Some(placeholder) = first_present else {
            stream.push_all_missing(chunk.len(), 1);
            return Ok(());
        };
        let dense: Vec<bool> = chunk.iter().map(|o| o.unwrap_or(placeholder)).collect();
        let (header, payload) = encode_bool_block(&dense, presence, &self.codec)?;
        stream.push_single(&header, presence, &bitmap, &payload, chunk.len(), 1);
        Ok(())
    }

    /// Encodes the next chunk of a multi-valued `i64` or date column (an empty slice marks a
    /// document without values; see [`Self::push_i64_block`] for the chunking contract).
    pub fn push_multi_i64_block<S: AsRef<[i64]>>(
        &self,
        stream: &mut ColumnBlockStream,
        chunk: &[S],
    ) -> Result<(), DocValuesError> {
        self.encode_multi_block(stream, chunk, 8, &|slice, codec| {
            encode_i64_block(slice, PresenceKind::AllPresent, codec)
        })
    }

    /// Encodes the next chunk of a multi-valued `u64` column.
    pub fn push_multi_u64_block<S: AsRef<[u64]>>(
        &self,
        stream: &mut ColumnBlockStream,
        chunk: &[S],
    ) -> Result<(), DocValuesError> {
        self.encode_multi_block(stream, chunk, 8, &|slice, codec| {
            encode_u64_block(slice, PresenceKind::AllPresent, codec)
        })
    }

    /// Encodes the next chunk of a multi-valued `f64` column.
    pub fn push_multi_f64_block<S: AsRef<[f64]>>(
        &self,
        stream: &mut ColumnBlockStream,
        chunk: &[S],
    ) -> Result<(), DocValuesError> {
        self.encode_multi_block(stream, chunk, 8, &|slice, codec| {
            encode_f64_block(slice, PresenceKind::AllPresent, codec)
        })
    }

    /// Encodes the next chunk of a multi-valued `bool` column.
    pub fn push_multi_bool_block<S: AsRef<[bool]>>(
        &self,
        stream: &mut ColumnBlockStream,
        chunk: &[S],
    ) -> Result<(), DocValuesError> {
        self.encode_multi_block(stream, chunk, 1, &|slice, codec| {
            encode_bool_block(slice, PresenceKind::AllPresent, codec)
        })
    }

    /// Registers a column assembled from [`ColumnBlockStream`] blocks. The stream must cover
    /// exactly [`Self::doc_count`] documents.
    pub fn add_streamed_column(
        &mut self,
        field_id: FieldId,
        column_kind: ColumnKind,
        multi_valued: bool,
        stream: ColumnBlockStream,
    ) -> Result<&mut Self, DocValuesError> {
        let docs = usize::try_from(stream.docs).unwrap_or(usize::MAX);
        self.check_new_column(field_id, docs)?;
        self.insert_column(
            field_id,
            column_kind,
            multi_valued,
            &stream.blocks,
            stream.raw_bytes,
            stream.encoding_counts,
        )
    }

    /// Adds a sorted keyword column whose per-document values are final ordinals into `dict`
    /// ([`MISSING_KEYWORD_ORDINAL`] marks a document without a value). `raw_bytes` is the total
    /// byte length of all values and only feeds the write statistics.
    pub fn add_sorted_keyword_column_from_ordinals(
        &mut self,
        field_id: FieldId,
        dict: &KeywordDictionary,
        ords: &[u32],
        raw_bytes: u64,
    ) -> Result<&mut Self, DocValuesError> {
        self.check_new_column(field_id, ords.len())?;
        let encoded =
            encode_sorted_keyword_single_from_ordinals(dict, ords, raw_bytes, &self.codec)?;
        Ok(self.insert_keyword_column(field_id, false, encoded))
    }

    /// Adds a multi-valued sorted keyword column from per-document value counts and the
    /// flattened final ordinals into `dict`.
    pub fn add_sorted_keyword_multi_column_from_ordinals(
        &mut self,
        field_id: FieldId,
        dict: &KeywordDictionary,
        counts_per_doc: &[u32],
        flat_ords: &[u32],
        raw_bytes: u64,
    ) -> Result<&mut Self, DocValuesError> {
        self.check_new_column(field_id, counts_per_doc.len())?;
        let encoded = encode_sorted_keyword_multi_from_ordinals(
            dict,
            counts_per_doc,
            flat_ords,
            raw_bytes,
            &self.codec,
        )?;
        Ok(self.insert_keyword_column(field_id, true, encoded))
    }

    fn insert_keyword_column(
        &mut self,
        field_id: FieldId,
        multi_valued: bool,
        encoded: EncodedSortedKeywordColumn,
    ) -> &mut Self {
        let data_len = encoded.payload.len() as u64;
        self.columns.insert(
            field_id.as_u32(),
            StagedColumn {
                field_id,
                column_kind: ColumnKind::SortedKeyword,
                multi_valued,
                block_count: encoded.block_count,
                payload: encoded.payload,
                stats: ColumnWriteStats {
                    field_id,
                    column_kind: ColumnKind::SortedKeyword,
                    multi_valued,
                    block_count: encoded.block_count,
                    data_len,
                    raw_bytes: encoded.raw_bytes,
                    encoding_counts: [0usize; 4],
                },
            },
        );
        self
    }

    /// Extensibility hook allowing sibling modules (such as sorted keyword Doc Values)
    /// to store a pre-encoded column inside the same `QDV1` Section 4 container.
    pub fn add_raw_column(
        &mut self,
        field_id: FieldId,
        column_kind: ColumnKind,
        multi_valued: bool,
        block_count: u32,
        payload: Vec<u8>,
    ) -> Result<&mut Self, DocValuesError> {
        let id = field_id.as_u32();
        if self.columns.contains_key(&id) {
            return Err(DocValuesError::DuplicateFieldId { field_id: id });
        }
        if column_kind.is_numeric_like() {
            let expected = self.expected_block_count() as u32;
            if block_count != expected {
                return Err(DocValuesError::InvalidDirectory {
                    entry_idx: self.columns.len(),
                    reason: format!(
                        "numeric column block_count ({block_count}) must equal {expected}"
                    ),
                });
            }
            if block_count == 0 && !payload.is_empty() {
                return Err(DocValuesError::InvalidDirectory {
                    entry_idx: self.columns.len(),
                    reason: "empty numeric column payload must be 0 bytes".to_owned(),
                });
            }
        }
        let data_len = payload.len() as u64;
        self.columns.insert(
            id,
            StagedColumn {
                field_id,
                column_kind,
                multi_valued,
                block_count,
                payload,
                stats: ColumnWriteStats {
                    field_id,
                    column_kind,
                    multi_valued,
                    block_count,
                    data_len,
                    raw_bytes: data_len,
                    encoding_counts: [0usize; 4],
                },
            },
        );
        Ok(self)
    }

    /// Validates that every staged column exists in `field_infos` with `doc_values == true` and
    /// matching `multi_valued` flag.
    pub fn validate_against_field_infos(
        &self,
        field_infos: &FieldInfosProto,
    ) -> Result<(), DocValuesError> {
        for (&id, col) in &self.columns {
            let Some(info) = field_infos.field_by_id(id) else {
                return Err(DocValuesError::FieldInfosMismatch {
                    field_id: id,
                    reason: "field missing from Section 0 FIELD_INFOS".to_owned(),
                });
            };
            if !info.doc_values {
                return Err(DocValuesError::FieldInfosMismatch {
                    field_id: id,
                    reason: "FIELD_INFOS.doc_values is false".to_owned(),
                });
            }
            if info.multi_valued != col.multi_valued {
                return Err(DocValuesError::FieldInfosMismatch {
                    field_id: id,
                    reason: format!(
                        "FIELD_INFOS.multi_valued={} disagrees with column multi_valued={}",
                        info.multi_valued, col.multi_valued
                    ),
                });
            }
        }
        Ok(())
    }

    /// Serializes all staged columns into a 64B-aligned `QDV1` Section 4 byte buffer.
    pub fn finish(self) -> Result<(Vec<u8>, DocValuesWriteSummary), DocValuesError> {
        let field_count =
            u32::try_from(self.columns.len()).map_err(|_| DocValuesError::LayoutOverflow {
                reason: "field count exceeds u32::MAX",
            })?;
        let header = DocValuesSectionHeader::new(self.doc_count, field_count)?;
        let dir_bytes = (field_count as usize)
            .checked_mul(FIELD_COLUMN_DIR_ENTRY_LEN)
            .ok_or(DocValuesError::LayoutOverflow {
                reason: "directory byte length overflow",
            })?;
        let dir_end =
            DOC_VALUES_HEADER_LEN
                .checked_add(dir_bytes)
                .ok_or(DocValuesError::LayoutOverflow {
                    reason: "directory end offset overflow",
                })?;
        let first_col_offset = dir_end.checked_next_multiple_of(DOC_VALUES_ALIGN).ok_or(
            DocValuesError::LayoutOverflow {
                reason: "first column alignment overflow",
            },
        )?;

        let mut total_size = first_col_offset;
        for col in self.columns.values() {
            if !col.payload.is_empty() {
                total_size = total_size
                    .checked_next_multiple_of(DOC_VALUES_ALIGN)
                    .and_then(|o| o.checked_add(col.payload.len()))
                    .ok_or(DocValuesError::LayoutOverflow {
                        reason: "section payload size overflow",
                    })?;
            }
        }

        let mut out = vec![0u8; total_size];
        out[..DOC_VALUES_HEADER_LEN].copy_from_slice(&header.to_le_bytes());

        let mut cursor = first_col_offset;
        let mut stats_vec = Vec::with_capacity(self.columns.len());
        for (idx, col) in self.columns.into_values().enumerate() {
            if !col.payload.is_empty() {
                cursor = cursor.checked_next_multiple_of(DOC_VALUES_ALIGN).ok_or(
                    DocValuesError::LayoutOverflow {
                        reason: "column alignment overflow",
                    },
                )?;
            }
            let data_offset = cursor;
            let data_len = col.payload.len();
            let column_xxh3_64 = xxh3_64(&col.payload);
            out[data_offset..data_offset + data_len].copy_from_slice(&col.payload);
            cursor = data_offset + data_len;

            let entry = FieldColumnDirEntry {
                field_id: col.field_id.as_u32(),
                column_kind: col.column_kind.as_u8(),
                multi_valued: u8::from(col.multi_valued),
                reserved0: 0,
                block_count: col.block_count,
                reserved1: 0,
                data_offset: data_offset as u64,
                data_len: data_len as u64,
                column_xxh3_64,
            };
            let entry_start = DOC_VALUES_HEADER_LEN + idx * FIELD_COLUMN_DIR_ENTRY_LEN;
            out[entry_start..entry_start + FIELD_COLUMN_DIR_ENTRY_LEN]
                .copy_from_slice(&entry.to_le_bytes());
            stats_vec.push(col.stats);
        }

        let summary = DocValuesWriteSummary {
            doc_count: self.doc_count,
            field_count,
            section_len: out.len(),
            columns: stats_vec,
        };
        Ok((out, summary))
    }

    /// Serializes Section 4 and appends it to `qseg` as [`SectionKind::DocValues`] (using `QDV2` when smaller).
    pub fn write_to_qseg(self, qseg: &mut QsegWriter) -> Result<DocValuesWriteSummary, QsegError> {
        let (raw_bytes, mut summary) = self.finish().map_err(|err| QsegError::InvalidArgument {
            reason: err.to_string(),
        })?;
        let bytes = maybe_compress_doc_values_zstd(raw_bytes);
        summary.section_len = bytes.len();
        qseg.add_section(SectionKind::DocValues, bytes)?;
        Ok(summary)
    }

    fn expected_block_count(&self) -> usize {
        (self.doc_count as usize).div_ceil(DOC_VALUES_BLOCK_DOCS)
    }

    fn check_new_column(&self, field_id: FieldId, len: usize) -> Result<(), DocValuesError> {
        let id = field_id.as_u32();
        if self.columns.contains_key(&id) {
            return Err(DocValuesError::DuplicateFieldId { field_id: id });
        }
        if len != self.doc_count as usize {
            return Err(DocValuesError::DocCountMismatch {
                field_id: id,
                expected: self.doc_count,
                actual: len,
            });
        }
        Ok(())
    }

    fn add_single_i64_like(
        &mut self,
        field_id: FieldId,
        column_kind: ColumnKind,
        values: &[Option<i64>],
    ) -> Result<&mut Self, DocValuesError> {
        self.check_new_column(field_id, values.len())?;
        let mut stream = ColumnBlockStream::with_capacity(self.expected_block_count());
        for chunk in values.chunks(DOC_VALUES_BLOCK_DOCS) {
            self.push_i64_block(&mut stream, chunk)?;
        }
        self.add_streamed_column(field_id, column_kind, false, stream)
    }

    fn add_dense_i64_like(
        &mut self,
        field_id: FieldId,
        column_kind: ColumnKind,
        values: &[i64],
    ) -> Result<&mut Self, DocValuesError> {
        self.check_new_column(field_id, values.len())?;
        let mut encoding_counts = [0usize; 4];
        let mut blocks = Vec::with_capacity(self.expected_block_count());
        let dummy_bitmap = PresenceBitmap::new_empty();

        for chunk in values.chunks(DOC_VALUES_BLOCK_DOCS) {
            let (header, payload) = encode_i64_block(chunk, PresenceKind::AllPresent, &self.codec)?;
            encoding_counts[header.encoding as usize] += 1;
            blocks.push(assemble_single_valued_block(
                &header,
                PresenceKind::AllPresent,
                &dummy_bitmap,
                &payload,
            ));
        }

        let raw_bytes = u64::from(self.doc_count) * 8;
        self.insert_column(
            field_id,
            column_kind,
            false,
            &blocks,
            raw_bytes,
            encoding_counts,
        )
    }

    fn add_multi_i64_like<S: AsRef<[i64]>>(
        &mut self,
        field_id: FieldId,
        column_kind: ColumnKind,
        values: &[S],
    ) -> Result<&mut Self, DocValuesError> {
        self.add_multi_generic(field_id, column_kind, 8, values, |slice, codec| {
            encode_i64_block(slice, PresenceKind::AllPresent, codec)
        })
    }

    fn add_multi_generic<T: Copy, S: AsRef<[T]>, F>(
        &mut self,
        field_id: FieldId,
        column_kind: ColumnKind,
        elem_bytes: u64,
        values: &[S],
        encode_sub_block: F,
    ) -> Result<&mut Self, DocValuesError>
    where
        F: Fn(&[T], &Bp128Codec) -> Result<(NumericBlockHeader, Vec<u8>), DocValuesError>,
    {
        self.check_new_column(field_id, values.len())?;
        let mut stream = ColumnBlockStream::with_capacity(self.expected_block_count());
        for doc_chunk in values.chunks(DOC_VALUES_BLOCK_DOCS) {
            self.encode_multi_block(&mut stream, doc_chunk, elem_bytes, &encode_sub_block)?;
        }
        self.add_streamed_column(field_id, column_kind, true, stream)
    }

    /// Encodes one top-level multi-valued block of at most [`DOC_VALUES_BLOCK_DOCS`] documents.
    fn encode_multi_block<T: Copy, S: AsRef<[T]>, F>(
        &self,
        stream: &mut ColumnBlockStream,
        doc_chunk: &[S],
        elem_bytes: u64,
        encode_sub_block: &F,
    ) -> Result<(), DocValuesError>
    where
        F: Fn(&[T], &Bp128Codec) -> Result<(NumericBlockHeader, Vec<u8>), DocValuesError>,
    {
        stream.check_next(doc_chunk.len())?;
        let block_idx = stream.blocks.len();
        let mut flat: Vec<T> = Vec::new();
        let mut counts: [u32; DOC_VALUES_BLOCK_DOCS] = [0u32; DOC_VALUES_BLOCK_DOCS];
        let mut bitmap = PresenceBitmap::new_empty();
        let mut sub_batch_base_offsets = [0u32; SUB_BATCHES_PER_BLOCK];
        let mut total_values = 0u32;

        for (local_doc, vals_ref) in doc_chunk.iter().enumerate() {
            if local_doc % 1024 == 0 {
                sub_batch_base_offsets[local_doc / 1024] = total_values;
            }
            let slice = vals_ref.as_ref();
            if !slice.is_empty() {
                bitmap.set(local_doc);
                let count_u32 = u32::try_from(slice.len())
                    .map_err(|_| DocValuesError::BlockValueCountOverflow { block_idx })?;
                counts[local_doc] = count_u32;
                total_values = total_values
                    .checked_add(count_u32)
                    .ok_or(DocValuesError::BlockValueCountOverflow { block_idx })?;
                flat.extend_from_slice(slice);
            }
        }
        for (sb, slot) in sub_batch_base_offsets.iter_mut().enumerate() {
            if sb * 1024 >= doc_chunk.len() {
                *slot = total_values;
            }
        }
        stream.raw_bytes = stream
            .raw_bytes
            .saturating_add(u64::from(total_values).saturating_mul(elem_bytes));

        let presence = bitmap.classify(doc_chunk.len());
        if presence == PresenceKind::AllMissing {
            let header = MultiValuedBlockHeader {
                presence_kind: PresenceKind::AllMissing.as_u8(),
                reserved0: 0,
                reserved1: 0,
                doc_count: doc_chunk.len() as u32,
                total_values: 0,
                sub_block_count: 0,
                sub_batch_base_offsets: [0; SUB_BATCHES_PER_BLOCK],
                count_bit_widths: [0; BP128_CHUNKS_PER_BLOCK],
            };
            stream.blocks.push(header.to_le_bytes().to_vec());
            stream.docs += doc_chunk.len() as u64;
            return Ok(());
        }

        let active_chunks = doc_chunk.len().div_ceil(BLOCK_LEN);
        let mut count_bit_widths = [0u8; BP128_CHUNKS_PER_BLOCK];
        let mut counts_bp = Vec::new();
        let mut pack_buf = [0u8; MAX_ENCODED_BYTES];
        let mut chunk_arr = [0u32; BLOCK_LEN];
        for (chunk_idx, slot) in count_bit_widths.iter_mut().enumerate().take(active_chunks) {
            let start = chunk_idx * BLOCK_LEN;
            chunk_arr.copy_from_slice(&counts[start..start + BLOCK_LEN]);
            let (bw, written) = self.codec.pack_raw(&chunk_arr, &mut pack_buf)?;
            *slot = bw;
            counts_bp.extend_from_slice(&pack_buf[..written]);
        }

        let mut sub_blocks = Vec::with_capacity(flat.len().div_ceil(DOC_VALUES_BLOCK_DOCS));
        for sub_slice in flat.chunks(DOC_VALUES_BLOCK_DOCS) {
            let (sub_hdr, sub_payload) = encode_sub_block(sub_slice, &self.codec)?;
            stream.encoding_counts[sub_hdr.encoding as usize] += 1;
            let mut buf = Vec::with_capacity(NUMERIC_BLOCK_HEADER_LEN + sub_payload.len());
            buf.extend_from_slice(&sub_hdr.to_le_bytes());
            buf.extend_from_slice(&sub_payload);
            sub_blocks.push(buf);
        }

        let sub_block_count = sub_blocks.len() as u32;
        let header = MultiValuedBlockHeader {
            presence_kind: presence.as_u8(),
            reserved0: 0,
            reserved1: 0,
            doc_count: doc_chunk.len() as u32,
            total_values,
            sub_block_count,
            sub_batch_base_offsets,
            count_bit_widths,
        };

        let mut block_bytes = Vec::new();
        block_bytes.extend_from_slice(&header.to_le_bytes());
        if presence == PresenceKind::Bitmap {
            block_bytes.extend_from_slice(&bitmap.to_le_bytes());
        }
        block_bytes.extend_from_slice(&counts_bp);
        let table_start = block_bytes
            .len()
            .checked_next_multiple_of(DOC_VALUES_ALIGN)
            .ok_or(DocValuesError::LayoutOverflow {
                reason: "multi-valued sub-block table alignment overflow",
            })?;
        block_bytes.resize(table_start, 0u8);

        let table_padded =
            padded_offset_table_bytes(sub_blocks.len()).ok_or(DocValuesError::LayoutOverflow {
                reason: "multi-valued sub-block table size overflow",
            })?;
        let mut sub_cursor = table_start + table_padded;
        let mut sub_offsets = Vec::with_capacity(sub_blocks.len() + 1);
        for sub in &sub_blocks {
            sub_cursor = sub_cursor
                .checked_next_multiple_of(DOC_VALUES_ALIGN)
                .ok_or(DocValuesError::LayoutOverflow {
                    reason: "multi-valued sub-block offset overflow",
                })?;
            sub_offsets.push(sub_cursor as u64);
            sub_cursor =
                sub_cursor
                    .checked_add(sub.len())
                    .ok_or(DocValuesError::LayoutOverflow {
                        reason: "multi-valued sub-block end overflow",
                    })?;
        }
        sub_offsets.push(sub_cursor as u64);

        for off in &sub_offsets {
            block_bytes.extend_from_slice(&off.to_le_bytes());
        }
        block_bytes.resize(table_start + table_padded, 0u8);
        for (sub, &off) in sub_blocks.iter().zip(&sub_offsets) {
            block_bytes.resize(off as usize, 0u8);
            block_bytes.extend_from_slice(sub);
        }
        stream.blocks.push(block_bytes);

        stream.docs += doc_chunk.len() as u64;
        Ok(())
    }

    fn insert_column(
        &mut self,
        field_id: FieldId,
        column_kind: ColumnKind,
        multi_valued: bool,
        blocks: &[Vec<u8>],
        raw_bytes: u64,
        encoding_counts: [usize; 4],
    ) -> Result<&mut Self, DocValuesError> {
        let payload = frame_column_blocks(blocks)?;
        let data_len = payload.len() as u64;
        let block_count = blocks.len() as u32;
        self.columns.insert(
            field_id.as_u32(),
            StagedColumn {
                field_id,
                column_kind,
                multi_valued,
                block_count,
                payload,
                stats: ColumnWriteStats {
                    field_id,
                    column_kind,
                    multi_valued,
                    block_count,
                    data_len,
                    raw_bytes,
                    encoding_counts,
                },
            },
        );
        Ok(self)
    }
}

fn assemble_single_valued_block(
    header: &NumericBlockHeader,
    presence: PresenceKind,
    bitmap: &PresenceBitmap,
    payload: &[u8],
) -> Vec<u8> {
    let mut block =
        Vec::with_capacity(NUMERIC_BLOCK_HEADER_LEN + presence.encoded_bytes() + payload.len());
    block.extend_from_slice(&header.to_le_bytes());
    if presence == PresenceKind::Bitmap {
        block.extend_from_slice(&bitmap.to_le_bytes());
    }
    block.extend_from_slice(payload);
    block
}

/// Frames top-level 4096-doc blocks behind a 64B-aligned `[u64; block_count + 1]` offset table
/// so every block starts at a 64-byte boundary relative to the column start (and Section 4 start).
fn frame_column_blocks(blocks: &[Vec<u8>]) -> Result<Vec<u8>, DocValuesError> {
    if blocks.is_empty() {
        return Ok(Vec::new());
    }
    let table_padded =
        padded_offset_table_bytes(blocks.len()).ok_or(DocValuesError::LayoutOverflow {
            reason: "column block offset table overflow",
        })?;
    let mut cursor = table_padded;
    let mut offsets = Vec::with_capacity(blocks.len() + 1);
    for block in blocks {
        cursor = cursor.checked_next_multiple_of(DOC_VALUES_ALIGN).ok_or(
            DocValuesError::LayoutOverflow {
                reason: "column block offset alignment overflow",
            },
        )?;
        offsets.push(cursor as u64);
        cursor = cursor
            .checked_add(block.len())
            .ok_or(DocValuesError::LayoutOverflow {
                reason: "column block end offset overflow",
            })?;
    }
    offsets.push(cursor as u64);

    let mut out = Vec::with_capacity(cursor);
    for off in &offsets {
        out.extend_from_slice(&off.to_le_bytes());
    }
    out.resize(table_padded, 0u8);
    for (block, &off) in blocks.iter().zip(&offsets) {
        out.resize(off as usize, 0u8);
        out.extend_from_slice(block);
    }
    Ok(out)
}
