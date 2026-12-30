//! Front-coded sorted keyword Doc Values (`ColumnKind::SortedKeyword = 10`) with 4096-doc
//! `SIMD-BP128` ordinal blocks, presence bitmaps, and multi-valued support
//!.
//!
//! # Column Payload Layout (`QSK1`)
//! Every `ColumnKind::SortedKeyword` column stored inside Section 4 (`DOC_VALUES`, `QDV1`) is
//! 64-byte aligned relative to Section 4 start and laid out as:
//! 1. Fixed 64B Little-Endian [`SortedKeywordColumnHeader`] with CRC32C over bytes `0..56`.
//! 2. Front-coded term dictionary (`QFD1`) starting at `dict_offset` (`64`):
//!    - Fixed 40B Little-Endian [`FrontCodedDictHeader`] with CRC32C over bytes `0..32`.
//!    - Optional `[u64; block_count + 1]` LE byte offset table relative to `blocks_bytes` start
//!      (`0` bytes when `term_count == 0`).
//!    - Contiguous front-coded blocks of [`FRONT_CODE_BLOCK_SIZE`] (`16`) strictly sorted unique
//!      byte strings: entry `0` is stored uncompressed (`[len: varint_u32][raw bytes]`) for zero-copy
//!      anchor binary search; entries `1..m` store
//!      `[shared_prefix: varint_u32][suffix_len: varint_u32][suffix bytes]`.
//! 3. Zero padding up to `ord_blocks_offset` (`(64 + dict_len).next_multiple_of(64)`).
//! 4. Framed 4096-doc ordinal blocks:
//!    - `0` bytes when `doc_count == 0`.
//!    - Otherwise a 64B-aligned `[u64; block_count + 1]` LE offset table relative to
//!      `ord_blocks_offset` followed by 64B-aligned blocks:
//!      - Single-valued (`multi_valued == false`): 64B [`OrdinalBlockHeader`] + optional 512B
//!        `BITMAP` + `0` bytes (`CONST` / `ALL_MISSING`) or `SIMD-BP128` packed ordinal chunks.
//!      - Multi-valued (`multi_valued == true`): 64B [`MultiValuedBlockHeader`] (reused from
//!        layout) + optional 512B `BITMAP` + `SIMD-BP128` per-doc ordinal counts + 64B-aligned
//!        `[u64; sub_block_count + 1]` offset table + 64B-aligned 4096-ordinal sub-blocks each
//!        headed by [`OrdinalBlockHeader`] (`AllPresent`, `Const` or `Bp128`).
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`).

use std::cell::Cell;
use std::cmp::Ordering;
use std::collections::HashMap;
use std::fmt;
use std::mem::{align_of, offset_of, size_of};

use quorix_common::{FieldId, SELECTION_MASK_DOCS, SELECTION_MASK_WORDS};
use quorix_storage::crc32c;

use crate::doc_values::format::{
    BP128_CHUNKS_PER_BLOCK, DOC_VALUES_ALIGN, DOC_VALUES_BLOCK_DOCS, DocValuesError,
    MULTI_VALUED_BLOCK_HEADER_LEN, MultiValuedBlockHeader, PRESENCE_BITMAP_BYTES,
    SUB_BATCHES_PER_BLOCK, padded_offset_table_bytes,
};
use crate::doc_values::numeric::chunk_byte_offset;
use crate::doc_values::presence::{
    PresenceBitmap, PresenceKind, PresenceSlice, validate_bitmap_tail_zero_bytes,
};
use crate::postings::{
    BLOCK_LEN, Bp128Codec, MAX_ENCODED_BYTES, decode_varint_u32, encode_varint_u32, encoded_bytes,
};
use crate::qseg::MAX_QSEG_DOC_COUNT;

/// Number of strictly sorted terms grouped into each front-coded dictionary block.
pub const FRONT_CODE_BLOCK_SIZE: usize = 16;

/// 4-byte magic identifier at the start of a front-coded dictionary payload.
pub const FRONT_CODED_DICT_MAGIC: [u8; 4] = *b"QFD1";

/// Current wire format version for [`FrontCodedDictHeader`].
pub const FRONT_CODED_DICT_FORMAT_VERSION: u16 = 1;

/// Fixed byte length of [`FrontCodedDictHeader`] (`40 B`, 8B-aligned).
pub const FRONT_CODED_DICT_HEADER_LEN: usize = 40;

/// 4-byte magic identifier at the start of a `ColumnKind::SortedKeyword` column payload.
pub const SORTED_KEYWORD_MAGIC: [u8; 4] = *b"QSK1";

/// Current wire format version for [`SortedKeywordColumnHeader`].
pub const SORTED_KEYWORD_FORMAT_VERSION: u16 = 1;

/// Fixed byte length of [`SortedKeywordColumnHeader`] (`64 B`, 8B-aligned).
pub const SORTED_KEYWORD_HEADER_LEN: usize = 64;

/// Fixed byte length of [`OrdinalBlockHeader`] (`64 B`, 4B-aligned).
pub const ORDINAL_BLOCK_HEADER_LEN: usize = 64;

const DICT_HEADER_CRC_PREFIX_LEN: usize = 32;
const COLUMN_HEADER_CRC_PREFIX_LEN: usize = 56;
const CHUNKS_PER_SUB_BATCH: usize = 8;

const _: () = {
    assert!(FRONT_CODE_BLOCK_SIZE == 16);
    assert!(FRONT_CODED_DICT_HEADER_LEN == 40);
    assert!(SORTED_KEYWORD_HEADER_LEN == 64);
    assert!(ORDINAL_BLOCK_HEADER_LEN == 64);
    assert!(SORTED_KEYWORD_HEADER_LEN.is_multiple_of(DOC_VALUES_ALIGN));
    assert!(ORDINAL_BLOCK_HEADER_LEN.is_multiple_of(DOC_VALUES_ALIGN));
    assert!(CHUNKS_PER_SUB_BATCH * BLOCK_LEN == SELECTION_MASK_DOCS as usize);

    assert!(size_of::<FrontCodedDictHeader>() == FRONT_CODED_DICT_HEADER_LEN);
    assert!(align_of::<FrontCodedDictHeader>() == 8);
    assert!(offset_of!(FrontCodedDictHeader, magic) == 0);
    assert!(offset_of!(FrontCodedDictHeader, format_version) == 4);
    assert!(offset_of!(FrontCodedDictHeader, block_size) == 6);
    assert!(offset_of!(FrontCodedDictHeader, reserved0) == 7);
    assert!(offset_of!(FrontCodedDictHeader, term_count) == 8);
    assert!(offset_of!(FrontCodedDictHeader, block_count) == 12);
    assert!(offset_of!(FrontCodedDictHeader, max_term_len) == 16);
    assert!(offset_of!(FrontCodedDictHeader, reserved1) == 20);
    assert!(offset_of!(FrontCodedDictHeader, blocks_len) == 24);
    assert!(offset_of!(FrontCodedDictHeader, header_crc32) == 32);
    assert!(offset_of!(FrontCodedDictHeader, reserved2) == 36);

    assert!(size_of::<SortedKeywordColumnHeader>() == SORTED_KEYWORD_HEADER_LEN);
    assert!(align_of::<SortedKeywordColumnHeader>() == 8);
    assert!(offset_of!(SortedKeywordColumnHeader, magic) == 0);
    assert!(offset_of!(SortedKeywordColumnHeader, format_version) == 4);
    assert!(offset_of!(SortedKeywordColumnHeader, multi_valued) == 6);
    assert!(offset_of!(SortedKeywordColumnHeader, dict_block_size) == 7);
    assert!(offset_of!(SortedKeywordColumnHeader, doc_count) == 8);
    assert!(offset_of!(SortedKeywordColumnHeader, block_count) == 12);
    assert!(offset_of!(SortedKeywordColumnHeader, term_count) == 16);
    assert!(offset_of!(SortedKeywordColumnHeader, max_term_len) == 20);
    assert!(offset_of!(SortedKeywordColumnHeader, dict_offset) == 24);
    assert!(offset_of!(SortedKeywordColumnHeader, dict_len) == 32);
    assert!(offset_of!(SortedKeywordColumnHeader, ord_blocks_offset) == 40);
    assert!(offset_of!(SortedKeywordColumnHeader, ord_blocks_len) == 48);
    assert!(offset_of!(SortedKeywordColumnHeader, header_crc32) == 56);
    assert!(offset_of!(SortedKeywordColumnHeader, reserved) == 60);

    assert!(size_of::<OrdinalBlockHeader>() == ORDINAL_BLOCK_HEADER_LEN);
    assert!(align_of::<OrdinalBlockHeader>() == 4);
    assert!(offset_of!(OrdinalBlockHeader, encoding) == 0);
    assert!(offset_of!(OrdinalBlockHeader, bit_width) == 1);
    assert!(offset_of!(OrdinalBlockHeader, presence_kind) == 2);
    assert!(offset_of!(OrdinalBlockHeader, reserved0) == 3);
    assert!(offset_of!(OrdinalBlockHeader, value_count) == 4);
    assert!(offset_of!(OrdinalBlockHeader, const_ord) == 8);
    assert!(offset_of!(OrdinalBlockHeader, payload_len) == 12);
    assert!(offset_of!(OrdinalBlockHeader, reserved1) == 16);
    assert!(offset_of!(OrdinalBlockHeader, chunk_bit_widths) == 32);
};

/// Per-block encoding discriminant for sorted keyword ordinal blocks.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum OrdinalEncoding {
    /// All present ordinals in the block equal [`OrdinalBlockHeader::const_ord`] (`0` data bytes).
    Const = 0,
    /// Ordinals packed as 128-value `SIMD-BP128` chunks (`32` chunks max per 4096-doc block).
    Bp128 = 1,
}

impl OrdinalEncoding {
    /// Returns the wire discriminant byte.
    #[must_use]
    #[inline]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    /// Decodes a wire discriminant byte into a validated [`OrdinalEncoding`].
    pub fn try_from_u8(raw: u8) -> Result<Self, DocValuesError> {
        match raw {
            0 => Ok(Self::Const),
            1 => Ok(Self::Bp128),
            _ => Err(DocValuesError::InvalidEncodingTag { raw }),
        }
    }
}

impl fmt::Display for OrdinalEncoding {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = match self {
            Self::Const => "CONST",
            Self::Bp128 => "BP128",
        };
        f.write_str(name)
    }
}

impl TryFrom<u8> for OrdinalEncoding {
    type Error = DocValuesError;

    fn try_from(raw: u8) -> Result<Self, Self::Error> {
        Self::try_from_u8(raw)
    }
}

/// Fixed 40-byte Little-Endian header at offset 0 of a `QFD1` front-coded term dictionary.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrontCodedDictHeader {
    /// Magic bytes ([`FRONT_CODED_DICT_MAGIC`] = `*b"QFD1"`).
    pub magic: [u8; 4],
    /// Wire format version ([`FRONT_CODED_DICT_FORMAT_VERSION`] = `1`).
    pub format_version: u16,
    /// Number of terms per front-coded block ([`FRONT_CODE_BLOCK_SIZE`] = `16`).
    pub block_size: u8,
    /// Reserved byte (must be zero).
    pub reserved0: u8,
    /// Total number of unique sorted terms (`0..=u32::MAX`).
    pub term_count: u32,
    /// Number of front-coded blocks (`term_count.div_ceil(16)`).
    pub block_count: u32,
    /// Maximum byte length among all terms in the dictionary (`0` when empty).
    pub max_term_len: u32,
    /// Reserved word (must be zero).
    pub reserved1: u32,
    /// Exact byte length of the concatenated front-coded blocks payload.
    pub blocks_len: u64,
    /// Castagnoli CRC32C checksum over header bytes `0..32`.
    pub header_crc32: u32,
    /// Reserved trailing word (must be zero).
    pub reserved2: u32,
}

impl FrontCodedDictHeader {
    /// Builds a validated [`FrontCodedDictHeader`] and computes `header_crc32`.
    pub fn new(
        term_count: u32,
        max_term_len: u32,
        blocks_len: u64,
    ) -> Result<Self, DocValuesError> {
        let block_count = term_count.div_ceil(FRONT_CODE_BLOCK_SIZE as u32);
        if term_count == 0 && (max_term_len != 0 || blocks_len != 0) {
            return Err(DocValuesError::InvalidHeaderBounds {
                reason: "empty front-coded dict must have max_term_len=0 and blocks_len=0"
                    .to_owned(),
            });
        }
        if u64::from(max_term_len) > blocks_len {
            return Err(DocValuesError::InvalidHeaderBounds {
                reason: format!(
                    "front-coded dict max_term_len ({max_term_len}) exceeds blocks_len ({blocks_len})"
                ),
            });
        }
        let mut header = Self {
            magic: FRONT_CODED_DICT_MAGIC,
            format_version: FRONT_CODED_DICT_FORMAT_VERSION,
            block_size: FRONT_CODE_BLOCK_SIZE as u8,
            reserved0: 0,
            term_count,
            block_count,
            max_term_len,
            reserved1: 0,
            blocks_len,
            header_crc32: 0,
            reserved2: 0,
        };
        let encoded = header.to_le_bytes();
        header.header_crc32 = crc32c(&encoded[..DICT_HEADER_CRC_PREFIX_LEN]);
        Ok(header)
    }

    /// Serializes this header into its 40-byte Little-Endian wire representation.
    #[must_use]
    pub fn to_le_bytes(&self) -> [u8; FRONT_CODED_DICT_HEADER_LEN] {
        let mut out = [0u8; FRONT_CODED_DICT_HEADER_LEN];
        out[0..4].copy_from_slice(&self.magic);
        out[4..6].copy_from_slice(&self.format_version.to_le_bytes());
        out[6] = self.block_size;
        out[7] = self.reserved0;
        out[8..12].copy_from_slice(&self.term_count.to_le_bytes());
        out[12..16].copy_from_slice(&self.block_count.to_le_bytes());
        out[16..20].copy_from_slice(&self.max_term_len.to_le_bytes());
        out[20..24].copy_from_slice(&self.reserved1.to_le_bytes());
        out[24..32].copy_from_slice(&self.blocks_len.to_le_bytes());
        out[32..36].copy_from_slice(&self.header_crc32.to_le_bytes());
        out[36..40].copy_from_slice(&self.reserved2.to_le_bytes());
        out
    }

    /// Decodes and validates a 40-byte [`FrontCodedDictHeader`] against `dict_len`.
    pub fn decode_slice(bytes: &[u8]) -> Result<Self, DocValuesError> {
        let head =
            bytes
                .get(..FRONT_CODED_DICT_HEADER_LEN)
                .ok_or(DocValuesError::SectionTooShort {
                    actual_len: bytes.len(),
                    min_len: FRONT_CODED_DICT_HEADER_LEN,
                })?;
        let magic = [head[0], head[1], head[2], head[3]];
        if magic != FRONT_CODED_DICT_MAGIC {
            return Err(DocValuesError::BadMagic { found: magic });
        }
        let format_version = u16::from_le_bytes([head[4], head[5]]);
        if format_version != FRONT_CODED_DICT_FORMAT_VERSION {
            return Err(DocValuesError::UnsupportedFormatVersion {
                version: format_version,
            });
        }
        let header_crc32 = u32::from_le_bytes([head[32], head[33], head[34], head[35]]);
        let actual_crc = crc32c(&head[..DICT_HEADER_CRC_PREFIX_LEN]);
        if header_crc32 != actual_crc {
            return Err(DocValuesError::HeaderCrcMismatch {
                expected: header_crc32,
                actual: actual_crc,
            });
        }
        let block_size = head[6];
        if block_size != FRONT_CODE_BLOCK_SIZE as u8 {
            return Err(DocValuesError::InvalidHeaderBounds {
                reason: format!(
                    "front-coded dict block_size ({block_size}) must equal {FRONT_CODE_BLOCK_SIZE}"
                ),
            });
        }
        let reserved0 = head[7];
        if reserved0 != 0 {
            return Err(DocValuesError::NonZeroReserved {
                field: "front_coded_dict.reserved0",
                value: u32::from(reserved0),
            });
        }
        let reserved1 = u32::from_le_bytes([head[20], head[21], head[22], head[23]]);
        if reserved1 != 0 {
            return Err(DocValuesError::NonZeroReserved {
                field: "front_coded_dict.reserved1",
                value: reserved1,
            });
        }
        let reserved2 = u32::from_le_bytes([head[36], head[37], head[38], head[39]]);
        if reserved2 != 0 {
            return Err(DocValuesError::NonZeroReserved {
                field: "front_coded_dict.reserved2",
                value: reserved2,
            });
        }
        let term_count = u32::from_le_bytes([head[8], head[9], head[10], head[11]]);
        let block_count = u32::from_le_bytes([head[12], head[13], head[14], head[15]]);
        let expected_blocks = term_count.div_ceil(FRONT_CODE_BLOCK_SIZE as u32);
        if block_count != expected_blocks {
            return Err(DocValuesError::InvalidHeaderBounds {
                reason: format!(
                    "front-coded dict block_count ({block_count}) does not match expected {expected_blocks} for term_count={term_count}"
                ),
            });
        }
        let max_term_len = u32::from_le_bytes([head[16], head[17], head[18], head[19]]);
        let blocks_len = u64::from_le_bytes([
            head[24], head[25], head[26], head[27], head[28], head[29], head[30], head[31],
        ]);
        if term_count == 0 && (max_term_len != 0 || blocks_len != 0) {
            return Err(DocValuesError::InvalidHeaderBounds {
                reason: "empty front-coded dict must have max_term_len=0 and blocks_len=0"
                    .to_owned(),
            });
        }
        // Defend against crafted corrupt headers attempting to trigger a huge allocation before
        // block scanning: every front-coded term length is bounded by total encoded block bytes.
        if u64::from(max_term_len) > blocks_len {
            return Err(DocValuesError::InvalidHeaderBounds {
                reason: format!(
                    "front-coded dict max_term_len ({max_term_len}) exceeds blocks_len ({blocks_len})"
                ),
            });
        }
        let offsets_len = dict_offsets_table_bytes(block_count as usize)?;
        let blocks_len_usize =
            usize::try_from(blocks_len).map_err(|_| DocValuesError::InvalidHeaderBounds {
                reason: "front-coded dict blocks_len exceeds usize".to_owned(),
            })?;
        let total_expected = FRONT_CODED_DICT_HEADER_LEN
            .checked_add(offsets_len)
            .and_then(|v| v.checked_add(blocks_len_usize))
            .ok_or_else(|| DocValuesError::InvalidHeaderBounds {
                reason: "front-coded dict total length overflow".to_owned(),
            })?;
        if bytes.len() != total_expected {
            return Err(DocValuesError::SectionTooShort {
                actual_len: bytes.len(),
                min_len: total_expected,
            });
        }
        Ok(Self {
            magic,
            format_version,
            block_size,
            reserved0,
            term_count,
            block_count,
            max_term_len,
            reserved1,
            blocks_len,
            header_crc32,
            reserved2,
        })
    }
}

/// Fixed 64-byte Little-Endian header at offset 0 of a `QSK1` sorted keyword column payload.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SortedKeywordColumnHeader {
    /// Magic bytes ([`SORTED_KEYWORD_MAGIC`] = `*b"QSK1"`).
    pub magic: [u8; 4],
    /// Wire format version ([`SORTED_KEYWORD_FORMAT_VERSION`] = `1`).
    pub format_version: u16,
    /// `0` for single-valued, `1` for multi-valued (`FIELD_INFOS.multi_valued`).
    pub multi_valued: u8,
    /// Front-coded dictionary block size ([`FRONT_CODE_BLOCK_SIZE`] = `16`).
    pub dict_block_size: u8,
    /// Total segment document count (`<= i32::MAX`).
    pub doc_count: u32,
    /// Number of 4096-doc ordinal blocks (`doc_count.div_ceil(4096)`).
    pub block_count: u32,
    /// Number of unique sorted terms in the embedded `QFD1` dictionary.
    pub term_count: u32,
    /// Maximum byte length among all dictionary terms.
    pub max_term_len: u32,
    /// Byte offset of the `QFD1` dictionary relative to column start (always `64`).
    pub dict_offset: u64,
    /// Exact byte length of the `QFD1` dictionary.
    pub dict_len: u64,
    /// 64B-aligned byte offset of the framed ordinal blocks relative to column start.
    pub ord_blocks_offset: u64,
    /// Exact byte length of the framed ordinal blocks (`0` when `doc_count == 0`).
    pub ord_blocks_len: u64,
    /// Castagnoli CRC32C checksum over header bytes `0..56`.
    pub header_crc32: u32,
    /// Reserved trailing word (must be zero).
    pub reserved: u32,
}

impl SortedKeywordColumnHeader {
    /// Builds a validated [`SortedKeywordColumnHeader`] and computes `header_crc32`.
    pub fn new(
        multi_valued: bool,
        doc_count: u32,
        term_count: u32,
        max_term_len: u32,
        dict_len: u64,
        ord_blocks_len: u64,
    ) -> Result<Self, DocValuesError> {
        if doc_count > MAX_QSEG_DOC_COUNT {
            return Err(DocValuesError::DocCountExceedsLimit { doc_count });
        }
        let block_count = doc_count.div_ceil(DOC_VALUES_BLOCK_DOCS as u32);
        let dict_offset = SORTED_KEYWORD_HEADER_LEN as u64;
        let dict_end = dict_offset
            .checked_add(dict_len)
            .ok_or(DocValuesError::LayoutOverflow {
                reason: "sorted keyword dict end overflow",
            })?;
        let ord_blocks_offset = dict_end
            .checked_next_multiple_of(DOC_VALUES_ALIGN as u64)
            .ok_or(DocValuesError::LayoutOverflow {
                reason: "sorted keyword ordinal blocks alignment overflow",
            })?;
        let mut header = Self {
            magic: SORTED_KEYWORD_MAGIC,
            format_version: SORTED_KEYWORD_FORMAT_VERSION,
            multi_valued: u8::from(multi_valued),
            dict_block_size: FRONT_CODE_BLOCK_SIZE as u8,
            doc_count,
            block_count,
            term_count,
            max_term_len,
            dict_offset,
            dict_len,
            ord_blocks_offset,
            ord_blocks_len,
            header_crc32: 0,
            reserved: 0,
        };
        let encoded = header.to_le_bytes();
        header.header_crc32 = crc32c(&encoded[..COLUMN_HEADER_CRC_PREFIX_LEN]);
        Ok(header)
    }

    /// Serializes this header into its 64-byte Little-Endian wire representation.
    #[must_use]
    pub fn to_le_bytes(&self) -> [u8; SORTED_KEYWORD_HEADER_LEN] {
        let mut out = [0u8; SORTED_KEYWORD_HEADER_LEN];
        out[0..4].copy_from_slice(&self.magic);
        out[4..6].copy_from_slice(&self.format_version.to_le_bytes());
        out[6] = self.multi_valued;
        out[7] = self.dict_block_size;
        out[8..12].copy_from_slice(&self.doc_count.to_le_bytes());
        out[12..16].copy_from_slice(&self.block_count.to_le_bytes());
        out[16..20].copy_from_slice(&self.term_count.to_le_bytes());
        out[20..24].copy_from_slice(&self.max_term_len.to_le_bytes());
        out[24..32].copy_from_slice(&self.dict_offset.to_le_bytes());
        out[32..40].copy_from_slice(&self.dict_len.to_le_bytes());
        out[40..48].copy_from_slice(&self.ord_blocks_offset.to_le_bytes());
        out[48..56].copy_from_slice(&self.ord_blocks_len.to_le_bytes());
        out[56..60].copy_from_slice(&self.header_crc32.to_le_bytes());
        out[60..64].copy_from_slice(&self.reserved.to_le_bytes());
        out
    }

    /// Decodes and validates a 64-byte [`SortedKeywordColumnHeader`] against `col_bytes`.
    pub fn decode_slice(col_bytes: &[u8]) -> Result<Self, DocValuesError> {
        let head =
            col_bytes
                .get(..SORTED_KEYWORD_HEADER_LEN)
                .ok_or(DocValuesError::SectionTooShort {
                    actual_len: col_bytes.len(),
                    min_len: SORTED_KEYWORD_HEADER_LEN,
                })?;
        let magic = [head[0], head[1], head[2], head[3]];
        if magic != SORTED_KEYWORD_MAGIC {
            return Err(DocValuesError::BadMagic { found: magic });
        }
        let format_version = u16::from_le_bytes([head[4], head[5]]);
        if format_version != SORTED_KEYWORD_FORMAT_VERSION {
            return Err(DocValuesError::UnsupportedFormatVersion {
                version: format_version,
            });
        }
        let header_crc32 = u32::from_le_bytes([head[56], head[57], head[58], head[59]]);
        let actual_crc = crc32c(&head[..COLUMN_HEADER_CRC_PREFIX_LEN]);
        if header_crc32 != actual_crc {
            return Err(DocValuesError::HeaderCrcMismatch {
                expected: header_crc32,
                actual: actual_crc,
            });
        }
        let reserved = u32::from_le_bytes([head[60], head[61], head[62], head[63]]);
        if reserved != 0 {
            return Err(DocValuesError::NonZeroReserved {
                field: "sorted_keyword.reserved",
                value: reserved,
            });
        }
        let multi_valued = head[6];
        if multi_valued > 1 {
            return Err(DocValuesError::InvalidHeaderBounds {
                reason: format!("sorted keyword multi_valued must be 0 or 1, found {multi_valued}"),
            });
        }
        let dict_block_size = head[7];
        if dict_block_size != FRONT_CODE_BLOCK_SIZE as u8 {
            return Err(DocValuesError::InvalidHeaderBounds {
                reason: format!(
                    "sorted keyword dict_block_size ({dict_block_size}) must equal {FRONT_CODE_BLOCK_SIZE}"
                ),
            });
        }
        let doc_count = u32::from_le_bytes([head[8], head[9], head[10], head[11]]);
        if doc_count > MAX_QSEG_DOC_COUNT {
            return Err(DocValuesError::InvalidHeaderBounds {
                reason: format!(
                    "sorted keyword doc_count ({doc_count}) exceeds i32::MAX ({MAX_QSEG_DOC_COUNT})"
                ),
            });
        }
        let block_count = u32::from_le_bytes([head[12], head[13], head[14], head[15]]);
        let expected_blocks = doc_count.div_ceil(DOC_VALUES_BLOCK_DOCS as u32);
        if block_count != expected_blocks {
            return Err(DocValuesError::InvalidHeaderBounds {
                reason: format!(
                    "sorted keyword block_count ({block_count}) does not match expected {expected_blocks} for doc_count={doc_count}"
                ),
            });
        }
        let term_count = u32::from_le_bytes([head[16], head[17], head[18], head[19]]);
        let max_term_len = u32::from_le_bytes([head[20], head[21], head[22], head[23]]);
        let dict_offset = u64::from_le_bytes([
            head[24], head[25], head[26], head[27], head[28], head[29], head[30], head[31],
        ]);
        let dict_len = u64::from_le_bytes([
            head[32], head[33], head[34], head[35], head[36], head[37], head[38], head[39],
        ]);
        let ord_blocks_offset = u64::from_le_bytes([
            head[40], head[41], head[42], head[43], head[44], head[45], head[46], head[47],
        ]);
        let ord_blocks_len = u64::from_le_bytes([
            head[48], head[49], head[50], head[51], head[52], head[53], head[54], head[55],
        ]);
        if dict_offset != SORTED_KEYWORD_HEADER_LEN as u64 {
            return Err(DocValuesError::InvalidHeaderBounds {
                reason: format!(
                    "sorted keyword dict_offset ({dict_offset}) must equal {SORTED_KEYWORD_HEADER_LEN}"
                ),
            });
        }
        let dict_end = dict_offset.checked_add(dict_len).ok_or_else(|| {
            DocValuesError::InvalidHeaderBounds {
                reason: "sorted keyword dict end overflow".to_owned(),
            }
        })?;
        let expected_ord_off = dict_end
            .checked_next_multiple_of(DOC_VALUES_ALIGN as u64)
            .ok_or_else(|| DocValuesError::InvalidHeaderBounds {
                reason: "sorted keyword ord_blocks_offset overflow".to_owned(),
            })?;
        if ord_blocks_offset != expected_ord_off {
            return Err(DocValuesError::InvalidHeaderBounds {
                reason: format!(
                    "sorted keyword ord_blocks_offset ({ord_blocks_offset}) must equal {expected_ord_off}"
                ),
            });
        }
        if doc_count == 0 && ord_blocks_len != 0 {
            return Err(DocValuesError::InvalidHeaderBounds {
                reason: "empty sorted keyword column must have ord_blocks_len=0".to_owned(),
            });
        }
        let total_expected = ord_blocks_offset
            .checked_add(ord_blocks_len)
            .ok_or_else(|| DocValuesError::InvalidHeaderBounds {
                reason: "sorted keyword column total length overflow".to_owned(),
            })?;
        if col_bytes.len() as u64 != total_expected {
            return Err(DocValuesError::SectionTooShort {
                actual_len: col_bytes.len(),
                min_len: usize::try_from(total_expected).unwrap_or(usize::MAX),
            });
        }
        // Check that padding bytes between dict_end and ord_blocks_offset are zero.
        let pad_start = dict_end as usize;
        let pad_end = ord_blocks_offset as usize;
        if col_bytes[pad_start..pad_end].iter().any(|&b| b != 0) {
            return Err(DocValuesError::InvalidHeaderBounds {
                reason: "sorted keyword alignment padding bytes must be zero".to_owned(),
            });
        }
        Ok(Self {
            magic,
            format_version,
            multi_valued,
            dict_block_size,
            doc_count,
            block_count,
            term_count,
            max_term_len,
            dict_offset,
            dict_len,
            ord_blocks_offset,
            ord_blocks_len,
            header_crc32,
            reserved,
        })
    }
}

/// Fixed 64-byte Little-Endian header at the start of every single-valued sorted keyword block
/// and every multi-valued flattened ordinal sub-block.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OrdinalBlockHeader {
    /// Block encoding discriminant ([`OrdinalEncoding`]).
    pub encoding: u8,
    /// Maximum `SIMD-BP128` chunk bit width across the block (`0` for `Const`).
    pub bit_width: u8,
    /// Presence bitmap mode ([`PresenceKind`]).
    pub presence_kind: u8,
    /// Reserved byte (must be zero).
    pub reserved0: u8,
    /// Number of logical slots covered by this block (`1..=4096`).
    pub value_count: u32,
    /// Constant ordinal value when `encoding == Const` and `presence != AllMissing`; `0` otherwise.
    pub const_ord: u32,
    /// Exact byte length of the `SIMD-BP128` payload following header and optional 512B bitmap.
    pub payload_len: u32,
    /// Reserved bytes (must all be zero).
    pub reserved1: [u8; 16],
    /// Per-128-value `SIMD-BP128` bit widths for `Bp128` blocks (zeroed for `Const`/`AllMissing`).
    pub chunk_bit_widths: [u8; BP128_CHUNKS_PER_BLOCK],
}

impl OrdinalBlockHeader {
    /// Serializes this header into its 64-byte Little-Endian wire representation.
    #[must_use]
    pub fn to_le_bytes(&self) -> [u8; ORDINAL_BLOCK_HEADER_LEN] {
        let mut out = [0u8; ORDINAL_BLOCK_HEADER_LEN];
        out[0] = self.encoding;
        out[1] = self.bit_width;
        out[2] = self.presence_kind;
        out[3] = self.reserved0;
        out[4..8].copy_from_slice(&self.value_count.to_le_bytes());
        out[8..12].copy_from_slice(&self.const_ord.to_le_bytes());
        out[12..16].copy_from_slice(&self.payload_len.to_le_bytes());
        out[16..32].copy_from_slice(&self.reserved1);
        out[32..64].copy_from_slice(&self.chunk_bit_widths);
        out
    }

    /// Parses [`Self::encoding`].
    pub fn encoding_kind(&self) -> Result<OrdinalEncoding, DocValuesError> {
        OrdinalEncoding::try_from_u8(self.encoding)
    }

    /// Parses [`Self::presence_kind`].
    pub fn presence(&self) -> Result<PresenceKind, DocValuesError> {
        PresenceKind::try_from_u8(self.presence_kind)
    }

    /// Decodes and strictly validates a 64-byte [`OrdinalBlockHeader`].
    pub fn decode_and_validate(
        bytes: &[u8; ORDINAL_BLOCK_HEADER_LEN],
        expected_value_count: u32,
        term_count: u32,
        block_idx: usize,
    ) -> Result<Self, DocValuesError> {
        let encoding_raw = bytes[0];
        let encoding = OrdinalEncoding::try_from_u8(encoding_raw)?;
        let bit_width = bytes[1];
        let presence_raw = bytes[2];
        let presence = PresenceKind::try_from_u8(presence_raw)?;
        let reserved0 = bytes[3];
        if reserved0 != 0 {
            return Err(DocValuesError::NonZeroReserved {
                field: "ordinal_block.reserved0",
                value: u32::from(reserved0),
            });
        }
        let value_count = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
        let const_ord = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
        let payload_len = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
        let mut reserved1 = [0u8; 16];
        reserved1.copy_from_slice(&bytes[16..32]);
        if reserved1.iter().any(|&b| b != 0) {
            return Err(DocValuesError::NonZeroReserved {
                field: "ordinal_block.reserved1",
                value: 1,
            });
        }
        let mut chunk_bit_widths = [0u8; BP128_CHUNKS_PER_BLOCK];
        chunk_bit_widths.copy_from_slice(&bytes[32..64]);

        if value_count == 0
            || value_count as usize > DOC_VALUES_BLOCK_DOCS
            || value_count != expected_value_count
        {
            return Err(DocValuesError::CorruptBlock {
                block_idx,
                reason: format!(
                    "ordinal block value_count ({value_count}) does not match expected {expected_value_count}"
                ),
            });
        }

        if presence == PresenceKind::AllMissing {
            if encoding != OrdinalEncoding::Const
                || bit_width != 0
                || const_ord != 0
                || payload_len != 0
                || chunk_bit_widths.iter().any(|&bw| bw != 0)
            {
                return Err(DocValuesError::CorruptBlock {
                    block_idx,
                    reason: "ALL_MISSING ordinal block must have zeroed CONST fields".to_owned(),
                });
            }
            return Ok(Self {
                encoding: encoding_raw,
                bit_width,
                presence_kind: presence_raw,
                reserved0,
                value_count,
                const_ord,
                payload_len,
                reserved1,
                chunk_bit_widths,
            });
        }

        if term_count == 0 {
            return Err(DocValuesError::CorruptBlock {
                block_idx,
                reason: "non-missing ordinal block cannot exist with term_count=0".to_owned(),
            });
        }

        match encoding {
            OrdinalEncoding::Const => {
                if bit_width != 0 || payload_len != 0 || chunk_bit_widths.iter().any(|&bw| bw != 0)
                {
                    return Err(DocValuesError::CorruptBlock {
                        block_idx,
                        reason: "CONST ordinal block must have zero bit_width, payload_len, and chunk_bit_widths".to_owned(),
                    });
                }
                if const_ord >= term_count {
                    return Err(DocValuesError::CorruptBlock {
                        block_idx,
                        reason: format!(
                            "CONST ordinal ({const_ord}) out of bounds for term_count={term_count}"
                        ),
                    });
                }
            }
            OrdinalEncoding::Bp128 => {
                if const_ord != 0 {
                    return Err(DocValuesError::CorruptBlock {
                        block_idx,
                        reason: "BP128 ordinal block must have const_ord=0".to_owned(),
                    });
                }
                let active_chunks = (value_count as usize).div_ceil(BLOCK_LEN);
                let max_allowed_bw = max_ord_bit_width(term_count);
                let mut max_bw = 0u8;
                let mut total_bytes = 0usize;
                for (idx, &bw) in chunk_bit_widths.iter().enumerate() {
                    if idx < active_chunks {
                        if bw > max_allowed_bw {
                            return Err(DocValuesError::CorruptBlock {
                                block_idx,
                                reason: format!(
                                    "ordinal chunk {idx} bit_width ({bw}) exceeds max {max_allowed_bw} for term_count={term_count}"
                                ),
                            });
                        }
                        if bw > max_bw {
                            max_bw = bw;
                        }
                        total_bytes += encoded_bytes(bw);
                    } else if bw != 0 {
                        return Err(DocValuesError::CorruptBlock {
                            block_idx,
                            reason: format!(
                                "unused ordinal chunk {idx} bit_width ({bw}) must be zero"
                            ),
                        });
                    }
                }
                if bit_width != max_bw {
                    return Err(DocValuesError::CorruptBlock {
                        block_idx,
                        reason: format!(
                            "ordinal block bit_width ({bit_width}) does not match max chunk bit_width ({max_bw})"
                        ),
                    });
                }
                if payload_len as usize != total_bytes {
                    return Err(DocValuesError::CorruptBlock {
                        block_idx,
                        reason: format!(
                            "ordinal block payload_len ({payload_len}) does not match chunk sum ({total_bytes})"
                        ),
                    });
                }
            }
        }

        Ok(Self {
            encoding: encoding_raw,
            bit_width,
            presence_kind: presence_raw,
            reserved0,
            value_count,
            const_ord,
            payload_len,
            reserved1,
            chunk_bit_widths,
        })
    }
}

/// Returns the minimum bit width (`0..=32`) required to represent ordinals `0..term_count`.
#[must_use]
#[inline]
pub const fn max_ord_bit_width(term_count: u32) -> u8 {
    if term_count <= 1 {
        0
    } else {
        (u32::BITS - (term_count - 1).leading_zeros()) as u8
    }
}

fn dict_offsets_table_bytes(block_count: usize) -> Result<usize, DocValuesError> {
    if block_count == 0 {
        return Ok(0);
    }
    block_count
        .checked_add(1)
        .and_then(|n| n.checked_mul(8))
        .ok_or(DocValuesError::LayoutOverflow {
            reason: "front-coded dict block offset table overflow",
        })
}

#[inline]
fn lcp_bytes(a: &[u8], b: &[u8]) -> usize {
    let limit = a.len().min(b.len());
    let mut i = 0usize;
    while i < limit && a[i] == b[i] {
        i += 1;
    }
    i
}

#[inline]
fn read_u64_le(bytes: &[u8], index: usize) -> u64 {
    let s = index * 8;
    u64::from_le_bytes([
        bytes[s],
        bytes[s + 1],
        bytes[s + 2],
        bytes[s + 3],
        bytes[s + 4],
        bytes[s + 5],
        bytes[s + 6],
        bytes[s + 7],
    ])
}

/// Encodes a slice of strictly ascending unique byte strings into a validated `QFD1`
/// front-coded dictionary payload (`FRONT_CODE_BLOCK_SIZE = 16`).
///
/// Rejects unsorted or duplicate terms with [`DocValuesError::CorruptBlock`].
pub fn encode_front_coded_dict<T: AsRef<[u8]>>(
    sorted_terms: &[T],
) -> Result<Vec<u8>, DocValuesError> {
    encode_front_coded_dict_iter(sorted_terms.iter().map(AsRef::as_ref))
}

fn encode_front_coded_dict_iter<'a, I>(terms: I) -> Result<Vec<u8>, DocValuesError>
where
    I: IntoIterator<Item = &'a [u8]>,
{
    let mut builder = FrontCodedDictBuilder::new();
    for term in terms {
        builder.push(term)?;
    }
    Ok(builder.finish()?.bytes)
}

/// Finished `QFD1` dictionary bytes plus the counters a `QSK1` column header needs.
#[derive(Debug, Clone)]
pub struct KeywordDictionary {
    bytes: Vec<u8>,
    term_count: u32,
    max_term_len: u32,
}

impl KeywordDictionary {
    /// Returns the number of terms in the dictionary.
    #[must_use]
    pub const fn term_count(&self) -> u32 {
        self.term_count
    }

    /// Returns the maximum term byte length in the dictionary.
    #[must_use]
    pub const fn max_term_len(&self) -> u32 {
        self.max_term_len
    }

    /// Returns the encoded `QFD1` bytes.
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }
}

/// Streaming encoder for a `QFD1` front-coded dictionary: terms are pushed in strictly
/// ascending byte order and are never held beyond the previous one.
#[derive(Debug, Default)]
pub struct FrontCodedDictBuilder {
    blocks_bytes: Vec<u8>,
    block_offsets: Vec<u64>,
    prev: Vec<u8>,
    term_count: u32,
    max_term_len: u32,
}

impl FrontCodedDictBuilder {
    /// Creates an empty builder.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the number of terms pushed so far.
    #[must_use]
    pub const fn term_count(&self) -> u32 {
        self.term_count
    }

    /// Appends `term`, which must sort strictly after the previous term.
    pub fn push(&mut self, term: &[u8]) -> Result<(), DocValuesError> {
        if self.term_count == u32::MAX {
            return Err(DocValuesError::LayoutOverflow {
                reason: "front-coded dict term_count exceeds u32::MAX",
            });
        }
        let term_len = u32::try_from(term.len()).map_err(|_| DocValuesError::LayoutOverflow {
            reason: "front-coded dict term byte length exceeds u32::MAX",
        })?;
        if self.term_count > 0 && self.prev.as_slice() >= term {
            return Err(DocValuesError::CorruptBlock {
                block_idx: (self.term_count as usize) / FRONT_CODE_BLOCK_SIZE,
                reason: format!(
                    "front-coded dict terms must be strictly sorted and unique at ord {}",
                    self.term_count
                ),
            });
        }
        let in_block = (self.term_count as usize) % FRONT_CODE_BLOCK_SIZE;
        if in_block == 0 {
            self.block_offsets.push(self.blocks_bytes.len() as u64);
            encode_varint_u32(term_len, &mut self.blocks_bytes);
            self.blocks_bytes.extend_from_slice(term);
        } else {
            let shared = lcp_bytes(&self.prev, term);
            let suffix = &term[shared..];
            encode_varint_u32(shared as u32, &mut self.blocks_bytes);
            encode_varint_u32(suffix.len() as u32, &mut self.blocks_bytes);
            self.blocks_bytes.extend_from_slice(suffix);
        }
        self.max_term_len = self.max_term_len.max(term_len);
        self.prev.clear();
        self.prev.extend_from_slice(term);
        self.term_count += 1;
        Ok(())
    }

    /// Finalizes the dictionary bytes.
    pub fn finish(mut self) -> Result<KeywordDictionary, DocValuesError> {
        if self.term_count > 0 {
            self.block_offsets.push(self.blocks_bytes.len() as u64);
        }
        let header = FrontCodedDictHeader::new(
            self.term_count,
            self.max_term_len,
            self.blocks_bytes.len() as u64,
        )?;
        let offsets_bytes_len = dict_offsets_table_bytes(header.block_count as usize)?;
        let mut out = Vec::with_capacity(
            FRONT_CODED_DICT_HEADER_LEN + offsets_bytes_len + self.blocks_bytes.len(),
        );
        out.extend_from_slice(&header.to_le_bytes());
        for off in &self.block_offsets {
            out.extend_from_slice(&off.to_le_bytes());
        }
        out.extend_from_slice(&self.blocks_bytes);
        Ok(KeywordDictionary {
            bytes: out,
            term_count: self.term_count,
            max_term_len: self.max_term_len,
        })
    }
}

/// Zero-copy borrowed view over a validated `QFD1` front-coded term dictionary.
///
/// Supports zero-allocation sequential iteration via [`SortedKeywordDictIter`] and zero-allocation
/// binary-search lookups via [`Self::lookup_term`] for keys of arbitrary length.
#[derive(Debug, Clone, Copy)]
pub struct FrontCodedDict<'a> {
    header: FrontCodedDictHeader,
    offsets_bytes: &'a [u8],
    blocks_bytes: &'a [u8],
    total_bytes_len: usize,
}

impl<'a> FrontCodedDict<'a> {
    /// Parses and strictly validates a `QFD1` front-coded dictionary slice.
    ///
    /// Rejects invalid headers, bad CRC32C, truncated or trailing bytes, non-monotonic block
    /// offsets, out-of-order cross-block anchors, out-of-order or non-canonical in-block deltas,
    /// and mismatched `max_term_len`.
    pub fn open(bytes: &'a [u8]) -> Result<Self, DocValuesError> {
        let header = FrontCodedDictHeader::decode_slice(bytes)?;
        let block_count = header.block_count as usize;
        let offsets_len = dict_offsets_table_bytes(block_count)?;
        let offsets_end = FRONT_CODED_DICT_HEADER_LEN + offsets_len;
        let offsets_bytes = &bytes[FRONT_CODED_DICT_HEADER_LEN..offsets_end];
        let blocks_bytes = &bytes[offsets_end..];

        if block_count > 0 {
            let first = read_u64_le(offsets_bytes, 0);
            if first != 0 {
                return Err(DocValuesError::CorruptBlock {
                    block_idx: 0,
                    reason: format!("front-coded dict block_offsets[0] ({first}) must be 0"),
                });
            }
            let mut prev_off = 0u64;
            for b in 1..=block_count {
                let off = read_u64_le(offsets_bytes, b);
                if off <= prev_off || off > header.blocks_len {
                    return Err(DocValuesError::CorruptBlock {
                        block_idx: b - 1,
                        reason: format!(
                            "front-coded dict block_offsets[{b}] ({off}) invalid (prev={prev_off}, blocks_len={})",
                            header.blocks_len
                        ),
                    });
                }
                prev_off = off;
            }
            if prev_off != header.blocks_len {
                return Err(DocValuesError::CorruptBlock {
                    block_idx: block_count - 1,
                    reason: format!(
                        "front-coded dict final offset ({prev_off}) does not equal blocks_len ({})",
                        header.blocks_len
                    ),
                });
            }
        }

        // Validate every term across every block with one reusable scratch buffer.
        let mut prev = Vec::with_capacity(header.max_term_len as usize);
        let mut has_prev = false;
        let mut observed_max_len = 0u32;
        for b in 0..block_count {
            let start = read_u64_le(offsets_bytes, b) as usize;
            let end = read_u64_le(offsets_bytes, b + 1) as usize;
            let block = &blocks_bytes[start..end];
            let terms_in_block = ((header.term_count as usize) - b * FRONT_CODE_BLOCK_SIZE)
                .min(FRONT_CODE_BLOCK_SIZE);
            let mut pos = 0usize;

            // Entry 0: uncompressed anchor term.
            let (anchor_len_u32, used) =
                decode_varint_u32(&block[pos..]).map_err(|err| DocValuesError::CorruptBlock {
                    block_idx: b,
                    reason: format!("invalid anchor length varint: {err}"),
                })?;
            pos += used;
            let anchor_len = anchor_len_u32 as usize;
            let anchor_end =
                pos.checked_add(anchor_len)
                    .ok_or_else(|| DocValuesError::CorruptBlock {
                        block_idx: b,
                        reason: "anchor term length overflow".to_owned(),
                    })?;
            let anchor =
                block
                    .get(pos..anchor_end)
                    .ok_or_else(|| DocValuesError::CorruptBlock {
                        block_idx: b,
                        reason: "truncated front-coded dict anchor term".to_owned(),
                    })?;
            pos = anchor_end;
            if anchor_len_u32 > header.max_term_len {
                return Err(DocValuesError::CorruptBlock {
                    block_idx: b,
                    reason: format!(
                        "anchor length ({anchor_len_u32}) exceeds header max_term_len ({})",
                        header.max_term_len
                    ),
                });
            }
            if has_prev && prev.as_slice() >= anchor {
                return Err(DocValuesError::CorruptBlock {
                    block_idx: b,
                    reason: "front-coded dict cross-block anchor is not strictly greater than previous term".to_owned(),
                });
            }
            observed_max_len = observed_max_len.max(anchor_len_u32);
            prev.clear();
            prev.extend_from_slice(anchor);
            has_prev = true;

            // Entries 1..terms_in_block: canonical front-coded suffix deltas.
            for j in 1..terms_in_block {
                let (shared_u32, u1) = decode_varint_u32(&block[pos..]).map_err(|err| {
                    DocValuesError::CorruptBlock {
                        block_idx: b,
                        reason: format!("invalid prefix length varint at slot {j}: {err}"),
                    }
                })?;
                pos += u1;
                let (suffix_len_u32, u2) = decode_varint_u32(&block[pos..]).map_err(|err| {
                    DocValuesError::CorruptBlock {
                        block_idx: b,
                        reason: format!("invalid suffix length varint at slot {j}: {err}"),
                    }
                })?;
                pos += u2;
                let shared = shared_u32 as usize;
                let suffix_len = suffix_len_u32 as usize;
                if shared > prev.len() {
                    return Err(DocValuesError::CorruptBlock {
                        block_idx: b,
                        reason: format!(
                            "front-coded dict prefix length ({shared}) exceeds previous term length ({}) at slot {j}",
                            prev.len()
                        ),
                    });
                }
                if suffix_len == 0 {
                    return Err(DocValuesError::CorruptBlock {
                        block_idx: b,
                        reason: format!("front-coded dict suffix length must be >= 1 at slot {j}"),
                    });
                }
                let suffix_end =
                    pos.checked_add(suffix_len)
                        .ok_or_else(|| DocValuesError::CorruptBlock {
                            block_idx: b,
                            reason: "suffix length overflow".to_owned(),
                        })?;
                let suffix =
                    block
                        .get(pos..suffix_end)
                        .ok_or_else(|| DocValuesError::CorruptBlock {
                            block_idx: b,
                            reason: format!("truncated front-coded dict suffix at slot {j}"),
                        })?;
                pos = suffix_end;
                let term_len_u32 = shared_u32.checked_add(suffix_len_u32).ok_or_else(|| {
                    DocValuesError::CorruptBlock {
                        block_idx: b,
                        reason: "reconstructed term length overflow".to_owned(),
                    }
                })?;
                if term_len_u32 > header.max_term_len {
                    return Err(DocValuesError::CorruptBlock {
                        block_idx: b,
                        reason: format!(
                            "term length ({term_len_u32}) exceeds header max_term_len ({})",
                            header.max_term_len
                        ),
                    });
                }
                // Enforce both strict lexicographic order AND canonical maximal prefix sharing:
                // if `shared < prev.len()`, the first differing byte must strictly exceed `prev[shared]`.
                if shared < prev.len() && suffix[0] <= prev[shared] {
                    return Err(DocValuesError::CorruptBlock {
                        block_idx: b,
                        reason: format!(
                            "front-coded dict entry at slot {j} is out of order or non-canonical"
                        ),
                    });
                }
                observed_max_len = observed_max_len.max(term_len_u32);
                prev.truncate(shared);
                prev.extend_from_slice(suffix);
            }

            if pos != block.len() {
                return Err(DocValuesError::CorruptBlock {
                    block_idx: b,
                    reason: format!(
                        "front-coded dict block {b} has {} trailing unread bytes",
                        block.len() - pos
                    ),
                });
            }
        }

        if observed_max_len != header.max_term_len {
            return Err(DocValuesError::InvalidHeaderBounds {
                reason: format!(
                    "front-coded dict header max_term_len ({}) does not match observed ({observed_max_len})",
                    header.max_term_len
                ),
            });
        }

        Ok(Self {
            header,
            offsets_bytes,
            blocks_bytes,
            total_bytes_len: bytes.len(),
        })
    }

    /// Returns the validated 40B dictionary header.
    #[must_use]
    #[inline]
    pub const fn header(&self) -> &FrontCodedDictHeader {
        &self.header
    }

    /// Returns the number of unique sorted terms.
    #[must_use]
    #[inline]
    pub const fn term_count(&self) -> u32 {
        self.header.term_count
    }

    /// Returns the number of 16-term front-coded blocks.
    #[must_use]
    #[inline]
    pub const fn block_count(&self) -> u32 {
        self.header.block_count
    }

    /// Returns the maximum term byte length in the dictionary.
    #[must_use]
    #[inline]
    pub const fn max_term_len(&self) -> u32 {
        self.header.max_term_len
    }

    /// Returns the total encoded byte length of this dictionary (header + offsets + blocks).
    #[must_use]
    #[inline]
    pub const fn dict_bytes_len(&self) -> usize {
        self.total_bytes_len
    }

    #[inline]
    fn block_slice(&self, block_idx: usize) -> &'a [u8] {
        let start = read_u64_le(self.offsets_bytes, block_idx) as usize;
        let end = read_u64_le(self.offsets_bytes, block_idx + 1) as usize;
        &self.blocks_bytes[start..end]
    }

    #[inline]
    fn decode_anchor_and_rest(&self, block_idx: usize) -> (&'a [u8], &'a [u8]) {
        let block = self.block_slice(block_idx);
        let (anchor_len, used) =
            decode_varint_u32(block).expect("validated front-coded dict anchor length");
        let end = used + anchor_len as usize;
        (&block[used..end], &block[end..])
    }

    /// Returns the zero-copy uncompressed anchor term bytes for `block_idx` (`0..block_count`).
    #[must_use]
    #[inline]
    pub fn anchor_bytes(&self, block_idx: usize) -> Option<&'a [u8]> {
        if block_idx >= self.header.block_count as usize {
            return None;
        }
        Some(self.decode_anchor_and_rest(block_idx).0)
    }

    /// Binary-searches block anchors and scans at most 15 front-coded deltas in the candidate
    /// block directly against `target` by tracking `lcp(prev, target)`.
    ///
    /// Performs **zero heap allocations** for any `target` length.
    ///
    /// Returns `Ok(ord)` if `target` exists in the dictionary, or `Err(insert_pos)` matching
    /// Rust `slice::binary_search` and Lucene `SortedDocValues.lookupTerm` insertion-point
    /// semantics (`-(insert_pos) - 1` corresponds to `insert_pos`).
    pub fn lookup_term(&self, target: &[u8]) -> Result<u32, u32> {
        let block_count = self.header.block_count as usize;
        if block_count == 0 {
            return Err(0);
        }

        // Binary-search the largest block_idx whose anchor <= target.
        let mut lo = 0usize;
        let mut hi = block_count;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let anchor = self.decode_anchor_and_rest(mid).0;
            match anchor.cmp(target) {
                Ordering::Equal => return Ok((mid * FRONT_CODE_BLOCK_SIZE) as u32),
                Ordering::Less => lo = mid + 1,
                Ordering::Greater => hi = mid,
            }
        }
        if lo == 0 {
            return Err(0);
        }
        let block_idx = lo - 1;
        let base_ord = (block_idx * FRONT_CODE_BLOCK_SIZE) as u32;
        let terms_in_block = ((self.header.term_count as usize)
            - block_idx * FRONT_CODE_BLOCK_SIZE)
            .min(FRONT_CODE_BLOCK_SIZE);
        let (anchor, rest) = self.decode_anchor_and_rest(block_idx);

        // Invariant: T_{j-1} < target and `k == lcp(T_{j-1}, target)`.
        let mut k = lcp_bytes(anchor, target);
        let mut pos = 0usize;
        for j in 1..terms_in_block {
            let (shared_u32, u1) =
                decode_varint_u32(&rest[pos..]).expect("validated dict prefix varint");
            pos += u1;
            let (suffix_len_u32, u2) =
                decode_varint_u32(&rest[pos..]).expect("validated dict suffix varint");
            pos += u2;
            let p = shared_u32 as usize;
            let suffix_end = pos + suffix_len_u32 as usize;
            let suffix = &rest[pos..suffix_end];
            pos = suffix_end;

            if p > k {
                // T_j shares 0..=k with T_{j-1}, so T_j < target and `k` is unchanged.
                continue;
            }
            if p < k {
                // Canonical front-coding guarantees T_j[p] > T_{j-1}[p] == target[p], so T_j > target.
                return Err(base_ord + j as u32);
            }
            // p == k: compare suffix directly against target[p..].
            let tail = &target[p..];
            let common = lcp_bytes(suffix, tail);
            match (suffix.get(common), tail.get(common)) {
                (None, None) => return Ok(base_ord + j as u32),
                (None, Some(_)) => {
                    k = p + common;
                }
                (Some(_), None) => return Err(base_ord + j as u32),
                (Some(&sb), Some(&tb)) => {
                    if sb < tb {
                        k = p + common;
                    } else {
                        return Err(base_ord + j as u32);
                    }
                }
            }
        }
        Err(base_ord + terms_in_block as u32)
    }

    /// Decodes the term bytes at ordinal `ord` into `out` (zero heap allocations when `out` has
    /// capacity `>= self.max_term_len()`).
    pub fn decode_ord_into(&self, ord: u32, out: &mut Vec<u8>) -> Result<(), DocValuesError> {
        if ord >= self.header.term_count {
            return Err(DocValuesError::CorruptBlock {
                block_idx: (ord as usize) / FRONT_CODE_BLOCK_SIZE,
                reason: format!(
                    "keyword ordinal {ord} out of range for term_count={}",
                    self.header.term_count
                ),
            });
        }
        let block_idx = (ord as usize) / FRONT_CODE_BLOCK_SIZE;
        let in_block = (ord as usize) % FRONT_CODE_BLOCK_SIZE;
        let (anchor, rest) = self.decode_anchor_and_rest(block_idx);
        out.clear();
        out.extend_from_slice(anchor);

        let mut pos = 0usize;
        for _ in 1..=in_block {
            let (shared_u32, u1) =
                decode_varint_u32(&rest[pos..]).expect("validated dict prefix varint");
            pos += u1;
            let (suffix_len_u32, u2) =
                decode_varint_u32(&rest[pos..]).expect("validated dict suffix varint");
            pos += u2;
            let suffix_end = pos + suffix_len_u32 as usize;
            out.truncate(shared_u32 as usize);
            out.extend_from_slice(&rest[pos..suffix_end]);
            pos = suffix_end;
        }
        Ok(())
    }

    /// Decodes and returns an owned copy of the term at ordinal `ord`.
    pub fn get_term_owned(&self, ord: u32) -> Result<Vec<u8>, DocValuesError> {
        let mut out = Vec::new();
        self.decode_ord_into(ord, &mut out)?;
        Ok(out)
    }

    /// Returns a sequential iterator owning one reusable buffer pre-sized to `max_term_len`.
    #[must_use]
    pub fn iter(&self) -> SortedKeywordDictIter<'a> {
        SortedKeywordDictIter {
            dict: *self,
            next_ord: 0,
            block_idx: 0,
            in_block_idx: 0,
            block_rest: &[],
            block_pos: 0,
            buf: Vec::with_capacity(self.header.max_term_len as usize),
        }
    }
}

/// Zero-allocation sequential iterator over a [`FrontCodedDict`].
///
/// Allocates at most one internal `Vec<u8>` buffer sized to `max_term_len` upon construction;
/// subsequent [`Self::next_term`] calls perform zero heap allocations across the entire dictionary.
pub struct SortedKeywordDictIter<'a> {
    dict: FrontCodedDict<'a>,
    next_ord: u32,
    block_idx: usize,
    in_block_idx: usize,
    block_rest: &'a [u8],
    block_pos: usize,
    buf: Vec<u8>,
}

impl<'a> SortedKeywordDictIter<'a> {
    /// Advances to the next `(ord, term_bytes)` entry with zero heap allocations.
    #[must_use]
    pub fn next_term(&mut self) -> Option<(u32, &[u8])> {
        if self.next_ord >= self.dict.header.term_count {
            return None;
        }
        let ord = self.next_ord;
        if self.in_block_idx == 0 {
            let (anchor, rest) = self.dict.decode_anchor_and_rest(self.block_idx);
            self.block_rest = rest;
            self.block_pos = 0;
            self.buf.clear();
            self.buf.extend_from_slice(anchor);
        } else {
            let (shared_u32, u1) = decode_varint_u32(&self.block_rest[self.block_pos..])
                .expect("validated dict prefix varint");
            self.block_pos += u1;
            let (suffix_len_u32, u2) = decode_varint_u32(&self.block_rest[self.block_pos..])
                .expect("validated dict suffix varint");
            self.block_pos += u2;
            let suffix_end = self.block_pos + suffix_len_u32 as usize;
            self.buf.truncate(shared_u32 as usize);
            self.buf
                .extend_from_slice(&self.block_rest[self.block_pos..suffix_end]);
            self.block_pos = suffix_end;
        }

        self.next_ord += 1;
        self.in_block_idx += 1;
        if self.in_block_idx == FRONT_CODE_BLOCK_SIZE {
            self.in_block_idx = 0;
            self.block_idx += 1;
        }
        Some((ord, self.buf.as_slice()))
    }

    /// Resets the iterator back to ordinal `0` while keeping the pre-allocated scratch buffer.
    pub fn reset(&mut self) {
        self.next_ord = 0;
        self.block_idx = 0;
        self.in_block_idx = 0;
        self.block_rest = &[];
        self.block_pos = 0;
        self.buf.clear();
    }

    /// Returns the number of unread terms remaining in the iterator.
    #[must_use]
    #[inline]
    pub const fn remaining(&self) -> u32 {
        self.dict.header.term_count - self.next_ord
    }
}

/// Output produced by internal sorted keyword column encoders.
pub(crate) struct EncodedSortedKeywordColumn {
    pub(crate) block_count: u32,
    pub(crate) payload: Vec<u8>,
    pub(crate) raw_bytes: u64,
}

fn build_sorted_dict_and_remap(
    unique_terms: &[&[u8]],
) -> Result<(Vec<u8>, Vec<u32>, u32, u32), DocValuesError> {
    let term_count =
        u32::try_from(unique_terms.len()).map_err(|_| DocValuesError::LayoutOverflow {
            reason: "unique keyword term count exceeds u32::MAX",
        })?;
    let mut sorted_indices: Vec<u32> = (0..term_count).collect();
    sorted_indices
        .sort_unstable_by(|&a, &b| unique_terms[a as usize].cmp(unique_terms[b as usize]));

    let mut remap = vec![0u32; unique_terms.len()];
    let mut max_term_len = 0u32;
    for (sorted_ord, &orig_idx) in sorted_indices.iter().enumerate() {
        remap[orig_idx as usize] = sorted_ord as u32;
        let tlen = u32::try_from(unique_terms[orig_idx as usize].len()).map_err(|_| {
            DocValuesError::LayoutOverflow {
                reason: "keyword term byte length exceeds u32::MAX",
            }
        })?;
        max_term_len = max_term_len.max(tlen);
    }

    let dict_bytes =
        encode_front_coded_dict_iter(sorted_indices.iter().map(|&idx| unique_terms[idx as usize]))?;
    Ok((dict_bytes, remap, term_count, max_term_len))
}

pub(crate) fn encode_ordinal_block(
    ords: &[u32],
    presence: PresenceKind,
    bitmap: &PresenceBitmap,
    codec: &Bp128Codec,
) -> Result<Vec<u8>, DocValuesError> {
    debug_assert!(!ords.is_empty() && ords.len() <= DOC_VALUES_BLOCK_DOCS);
    if presence == PresenceKind::AllMissing {
        let header = OrdinalBlockHeader {
            encoding: OrdinalEncoding::Const.as_u8(),
            bit_width: 0,
            presence_kind: PresenceKind::AllMissing.as_u8(),
            reserved0: 0,
            value_count: ords.len() as u32,
            const_ord: 0,
            payload_len: 0,
            reserved1: [0u8; 16],
            chunk_bit_widths: [0u8; BP128_CHUNKS_PER_BLOCK],
        };
        return Ok(header.to_le_bytes().to_vec());
    }

    // Check if every present slot holds the exact same ordinal (`CONST`).
    let mut const_candidate: Option<u32> = None;
    let mut all_equal = true;
    for (i, &ord) in ords.iter().enumerate() {
        if presence == PresenceKind::Bitmap && !bitmap.is_set(i) {
            continue;
        }
        match const_candidate {
            None => const_candidate = Some(ord),
            Some(c) if c == ord => {}
            Some(_) => {
                all_equal = false;
                break;
            }
        }
    }

    if all_equal {
        let const_ord = const_candidate.expect("non-empty block has at least one present ordinal");
        let header = OrdinalBlockHeader {
            encoding: OrdinalEncoding::Const.as_u8(),
            bit_width: 0,
            presence_kind: presence.as_u8(),
            reserved0: 0,
            value_count: ords.len() as u32,
            const_ord,
            payload_len: 0,
            reserved1: [0u8; 16],
            chunk_bit_widths: [0u8; BP128_CHUNKS_PER_BLOCK],
        };
        let mut block = Vec::with_capacity(ORDINAL_BLOCK_HEADER_LEN + presence.encoded_bytes());
        block.extend_from_slice(&header.to_le_bytes());
        if presence == PresenceKind::Bitmap {
            block.extend_from_slice(&bitmap.to_le_bytes());
        }
        return Ok(block);
    }

    let active_chunks = ords.len().div_ceil(BLOCK_LEN);
    let mut chunk_bit_widths = [0u8; BP128_CHUNKS_PER_BLOCK];
    let mut max_bw = 0u8;
    let mut bp_payload = Vec::new();
    let mut chunk_arr = [0u32; BLOCK_LEN];
    let mut pack_buf = [0u8; MAX_ENCODED_BYTES];
    for (chunk_idx, slot) in chunk_bit_widths.iter_mut().enumerate().take(active_chunks) {
        let start = chunk_idx * BLOCK_LEN;
        let end = (start + BLOCK_LEN).min(ords.len());
        chunk_arr.fill(0);
        chunk_arr[..end - start].copy_from_slice(&ords[start..end]);
        let (bw, written) = codec.pack_raw(&chunk_arr, &mut pack_buf)?;
        *slot = bw;
        max_bw = max_bw.max(bw);
        bp_payload.extend_from_slice(&pack_buf[..written]);
    }

    let header = OrdinalBlockHeader {
        encoding: OrdinalEncoding::Bp128.as_u8(),
        bit_width: max_bw,
        presence_kind: presence.as_u8(),
        reserved0: 0,
        value_count: ords.len() as u32,
        const_ord: 0,
        payload_len: bp_payload.len() as u32,
        reserved1: [0u8; 16],
        chunk_bit_widths,
    };
    let mut block =
        Vec::with_capacity(ORDINAL_BLOCK_HEADER_LEN + presence.encoded_bytes() + bp_payload.len());
    block.extend_from_slice(&header.to_le_bytes());
    if presence == PresenceKind::Bitmap {
        block.extend_from_slice(&bitmap.to_le_bytes());
    }
    block.extend_from_slice(&bp_payload);
    Ok(block)
}

fn frame_aligned_blocks(blocks: &[Vec<u8>]) -> Result<Vec<u8>, DocValuesError> {
    if blocks.is_empty() {
        return Ok(Vec::new());
    }
    let table_padded =
        padded_offset_table_bytes(blocks.len()).ok_or(DocValuesError::LayoutOverflow {
            reason: "ordinal block offset table overflow",
        })?;
    let mut cursor = table_padded;
    let mut offsets = Vec::with_capacity(blocks.len() + 1);
    for block in blocks {
        cursor = cursor.checked_next_multiple_of(DOC_VALUES_ALIGN).ok_or(
            DocValuesError::LayoutOverflow {
                reason: "ordinal block offset alignment overflow",
            },
        )?;
        offsets.push(cursor as u64);
        cursor = cursor
            .checked_add(block.len())
            .ok_or(DocValuesError::LayoutOverflow {
                reason: "ordinal block end offset overflow",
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

fn assemble_column_payload(
    multi_valued: bool,
    doc_count: u32,
    term_count: u32,
    max_term_len: u32,
    dict_bytes: &[u8],
    ord_blocks_bytes: &[u8],
    raw_bytes: u64,
) -> Result<EncodedSortedKeywordColumn, DocValuesError> {
    let header = SortedKeywordColumnHeader::new(
        multi_valued,
        doc_count,
        term_count,
        max_term_len,
        dict_bytes.len() as u64,
        ord_blocks_bytes.len() as u64,
    )?;
    let total_len =
        usize::try_from(header.ord_blocks_offset + header.ord_blocks_len).map_err(|_| {
            DocValuesError::LayoutOverflow {
                reason: "sorted keyword column total length exceeds usize",
            }
        })?;
    let mut payload = Vec::with_capacity(total_len);
    payload.extend_from_slice(&header.to_le_bytes());
    payload.extend_from_slice(dict_bytes);
    payload.resize(header.ord_blocks_offset as usize, 0u8);
    payload.extend_from_slice(ord_blocks_bytes);
    Ok(EncodedSortedKeywordColumn {
        block_count: header.block_count,
        payload,
        raw_bytes,
    })
}

/// Encodes a nullable single-valued sorted keyword column into a `QSK1` payload.
pub(crate) fn encode_sorted_keyword_single_column<T: AsRef<[u8]>>(
    values: &[Option<T>],
    codec: &Bp128Codec,
) -> Result<EncodedSortedKeywordColumn, DocValuesError> {
    let doc_count =
        u32::try_from(values.len()).map_err(|_| DocValuesError::DocCountExceedsLimit {
            doc_count: u32::MAX,
        })?;
    if doc_count > MAX_QSEG_DOC_COUNT {
        return Err(DocValuesError::DocCountExceedsLimit { doc_count });
    }
    let mut term_to_temp: HashMap<&[u8], u32> = HashMap::new();
    let mut unique_terms: Vec<&[u8]> = Vec::new();
    let mut temp_ords: Vec<u32> = Vec::with_capacity(values.len());
    let mut raw_bytes = 0u64;

    for opt in values {
        match opt {
            None => temp_ords.push(u32::MAX),
            Some(v) => {
                let bytes = v.as_ref();
                raw_bytes = raw_bytes.saturating_add(bytes.len() as u64);
                let temp_id = if let Some(&id) = term_to_temp.get(bytes) {
                    id
                } else {
                    let id = u32::try_from(unique_terms.len()).map_err(|_| {
                        DocValuesError::LayoutOverflow {
                            reason: "unique keyword term count exceeds u32::MAX",
                        }
                    })?;
                    unique_terms.push(bytes);
                    term_to_temp.insert(bytes, id);
                    id
                };
                temp_ords.push(temp_id);
            }
        }
    }

    let (dict_bytes, remap, term_count, max_term_len) = build_sorted_dict_and_remap(&unique_terms)?;
    let mut blocks = Vec::with_capacity(values.len().div_ceil(DOC_VALUES_BLOCK_DOCS));
    let mut dense = Vec::with_capacity(DOC_VALUES_BLOCK_DOCS);

    for chunk in temp_ords.chunks(DOC_VALUES_BLOCK_DOCS) {
        let mut bitmap = PresenceBitmap::new_empty();
        dense.clear();
        for (i, &temp_id) in chunk.iter().enumerate() {
            if temp_id == u32::MAX {
                dense.push(0u32);
            } else {
                bitmap.set(i);
                dense.push(remap[temp_id as usize]);
            }
        }
        let presence = bitmap.classify(chunk.len());
        blocks.push(encode_ordinal_block(&dense, presence, &bitmap, codec)?);
    }

    let ord_blocks_bytes = frame_aligned_blocks(&blocks)?;
    assemble_column_payload(
        false,
        doc_count,
        term_count,
        max_term_len,
        &dict_bytes,
        &ord_blocks_bytes,
        raw_bytes,
    )
}

/// Encodes a dense (`ALL_PRESENT`) single-valued sorted keyword column into a `QSK1` payload.
pub(crate) fn encode_sorted_keyword_dense_column<T: AsRef<[u8]>>(
    values: &[T],
    codec: &Bp128Codec,
) -> Result<EncodedSortedKeywordColumn, DocValuesError> {
    let doc_count =
        u32::try_from(values.len()).map_err(|_| DocValuesError::DocCountExceedsLimit {
            doc_count: u32::MAX,
        })?;
    if doc_count > MAX_QSEG_DOC_COUNT {
        return Err(DocValuesError::DocCountExceedsLimit { doc_count });
    }
    let mut term_to_temp: HashMap<&[u8], u32> = HashMap::new();
    let mut unique_terms: Vec<&[u8]> = Vec::new();
    let mut temp_ords: Vec<u32> = Vec::with_capacity(values.len());
    let mut raw_bytes = 0u64;

    for v in values {
        let bytes = v.as_ref();
        raw_bytes = raw_bytes.saturating_add(bytes.len() as u64);
        let temp_id = if let Some(&id) = term_to_temp.get(bytes) {
            id
        } else {
            let id =
                u32::try_from(unique_terms.len()).map_err(|_| DocValuesError::LayoutOverflow {
                    reason: "unique keyword term count exceeds u32::MAX",
                })?;
            unique_terms.push(bytes);
            term_to_temp.insert(bytes, id);
            id
        };
        temp_ords.push(temp_id);
    }

    let (dict_bytes, remap, term_count, max_term_len) = build_sorted_dict_and_remap(&unique_terms)?;
    let dummy_bitmap = PresenceBitmap::new_empty();
    let mut blocks = Vec::with_capacity(values.len().div_ceil(DOC_VALUES_BLOCK_DOCS));
    let mut dense = Vec::with_capacity(DOC_VALUES_BLOCK_DOCS);

    for chunk in temp_ords.chunks(DOC_VALUES_BLOCK_DOCS) {
        dense.clear();
        for &temp_id in chunk {
            dense.push(remap[temp_id as usize]);
        }
        blocks.push(encode_ordinal_block(
            &dense,
            PresenceKind::AllPresent,
            &dummy_bitmap,
            codec,
        )?);
    }

    let ord_blocks_bytes = frame_aligned_blocks(&blocks)?;
    assemble_column_payload(
        false,
        doc_count,
        term_count,
        max_term_len,
        &dict_bytes,
        &ord_blocks_bytes,
        raw_bytes,
    )
}

/// Encodes the top-level blocks of a multi-valued keyword column from per-doc value counts and
/// the flattened final ordinals of every value in document order.
pub(crate) fn encode_multi_ordinal_blocks(
    counts_per_doc: &[u32],
    all_ords: &[u32],
    codec: &Bp128Codec,
) -> Result<Vec<Vec<u8>>, DocValuesError> {
    let dummy_bitmap = PresenceBitmap::new_empty();
    let mut blocks = Vec::with_capacity(counts_per_doc.len().div_ceil(DOC_VALUES_BLOCK_DOCS));
    let mut counts = [0u32; DOC_VALUES_BLOCK_DOCS];
    let mut flat_ords: Vec<u32> = Vec::new();
    let mut ord_cursor = 0usize;

    for (block_idx, count_chunk) in counts_per_doc.chunks(DOC_VALUES_BLOCK_DOCS).enumerate() {
        let mut bitmap = PresenceBitmap::new_empty();
        counts.fill(0);
        flat_ords.clear();
        let mut sub_batch_base_offsets = [0u32; SUB_BATCHES_PER_BLOCK];
        let mut total_values = 0u32;

        for (local_doc, &cnt) in count_chunk.iter().enumerate() {
            if local_doc.is_multiple_of(SELECTION_MASK_DOCS as usize) {
                sub_batch_base_offsets[local_doc / (SELECTION_MASK_DOCS as usize)] = total_values;
            }
            if cnt > 0 {
                bitmap.set(local_doc);
                counts[local_doc] = cnt;
                total_values = total_values
                    .checked_add(cnt)
                    .ok_or(DocValuesError::BlockValueCountOverflow { block_idx })?;
                let next_cursor = ord_cursor + cnt as usize;
                flat_ords.extend_from_slice(&all_ords[ord_cursor..next_cursor]);
                ord_cursor = next_cursor;
            }
        }
        for (sb, slot) in sub_batch_base_offsets.iter_mut().enumerate() {
            if sb * (SELECTION_MASK_DOCS as usize) >= count_chunk.len() {
                *slot = total_values;
            }
        }

        let presence = bitmap.classify(count_chunk.len());
        if presence == PresenceKind::AllMissing {
            let header = MultiValuedBlockHeader {
                presence_kind: PresenceKind::AllMissing.as_u8(),
                reserved0: 0,
                reserved1: 0,
                doc_count: count_chunk.len() as u32,
                total_values: 0,
                sub_block_count: 0,
                sub_batch_base_offsets: [0; SUB_BATCHES_PER_BLOCK],
                count_bit_widths: [0; BP128_CHUNKS_PER_BLOCK],
            };
            blocks.push(header.to_le_bytes().to_vec());
            continue;
        }

        let active_chunks = count_chunk.len().div_ceil(BLOCK_LEN);
        let mut count_bit_widths = [0u8; BP128_CHUNKS_PER_BLOCK];
        let mut counts_bp = Vec::new();
        let mut pack_buf = [0u8; MAX_ENCODED_BYTES];
        let mut chunk_arr = [0u32; BLOCK_LEN];
        for (chunk_idx, slot) in count_bit_widths.iter_mut().enumerate().take(active_chunks) {
            let start = chunk_idx * BLOCK_LEN;
            chunk_arr.copy_from_slice(&counts[start..start + BLOCK_LEN]);
            let (bw, written) = codec.pack_raw(&chunk_arr, &mut pack_buf)?;
            *slot = bw;
            counts_bp.extend_from_slice(&pack_buf[..written]);
        }

        let mut sub_blocks = Vec::with_capacity(flat_ords.len().div_ceil(DOC_VALUES_BLOCK_DOCS));
        for sub_slice in flat_ords.chunks(DOC_VALUES_BLOCK_DOCS) {
            sub_blocks.push(encode_ordinal_block(
                sub_slice,
                PresenceKind::AllPresent,
                &dummy_bitmap,
                codec,
            )?);
        }

        let header = MultiValuedBlockHeader {
            presence_kind: presence.as_u8(),
            reserved0: 0,
            reserved1: 0,
            doc_count: count_chunk.len() as u32,
            total_values,
            sub_block_count: sub_blocks.len() as u32,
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
                reason: "multi-valued keyword sub-block table alignment overflow",
            })?;
        block_bytes.resize(table_start, 0u8);

        let table_padded =
            padded_offset_table_bytes(sub_blocks.len()).ok_or(DocValuesError::LayoutOverflow {
                reason: "multi-valued keyword sub-block table size overflow",
            })?;
        let mut sub_cursor = table_start + table_padded;
        let mut sub_offsets = Vec::with_capacity(sub_blocks.len() + 1);
        for sub in &sub_blocks {
            sub_cursor = sub_cursor
                .checked_next_multiple_of(DOC_VALUES_ALIGN)
                .ok_or(DocValuesError::LayoutOverflow {
                    reason: "multi-valued keyword sub-block offset overflow",
                })?;
            sub_offsets.push(sub_cursor as u64);
            sub_cursor =
                sub_cursor
                    .checked_add(sub.len())
                    .ok_or(DocValuesError::LayoutOverflow {
                        reason: "multi-valued keyword sub-block end overflow",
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
        blocks.push(block_bytes);
    }
    Ok(blocks)
}

/// Encodes a multi-valued sorted keyword column (`FIELD_INFOS.multi_valued == true`) into a
/// `QSK1` payload matching the [`MultiValuedBlockHeader`] layout.
pub(crate) fn encode_sorted_keyword_multi_column<S, T>(
    values: &[S],
    codec: &Bp128Codec,
) -> Result<EncodedSortedKeywordColumn, DocValuesError>
where
    S: AsRef<[T]>,
    T: AsRef<[u8]>,
{
    let doc_count =
        u32::try_from(values.len()).map_err(|_| DocValuesError::DocCountExceedsLimit {
            doc_count: u32::MAX,
        })?;
    if doc_count > MAX_QSEG_DOC_COUNT {
        return Err(DocValuesError::DocCountExceedsLimit { doc_count });
    }
    let mut term_to_temp: HashMap<&[u8], u32> = HashMap::new();
    let mut unique_terms: Vec<&[u8]> = Vec::new();
    let mut doc_counts: Vec<u32> = Vec::with_capacity(values.len());
    let mut temp_ords: Vec<u32> = Vec::new();
    let mut raw_bytes = 0u64;

    for (doc_idx, doc_vals_ref) in values.iter().enumerate() {
        let doc_vals = doc_vals_ref.as_ref();
        let count_u32 =
            u32::try_from(doc_vals.len()).map_err(|_| DocValuesError::BlockValueCountOverflow {
                block_idx: doc_idx / DOC_VALUES_BLOCK_DOCS,
            })?;
        doc_counts.push(count_u32);
        for v in doc_vals {
            let bytes = v.as_ref();
            raw_bytes = raw_bytes.saturating_add(bytes.len() as u64);
            let temp_id = if let Some(&id) = term_to_temp.get(bytes) {
                id
            } else {
                let id = u32::try_from(unique_terms.len()).map_err(|_| {
                    DocValuesError::LayoutOverflow {
                        reason: "unique keyword term count exceeds u32::MAX",
                    }
                })?;
                unique_terms.push(bytes);
                term_to_temp.insert(bytes, id);
                id
            };
            temp_ords.push(temp_id);
        }
    }

    let (dict_bytes, remap, term_count, max_term_len) = build_sorted_dict_and_remap(&unique_terms)?;
    let mut final_ords: Vec<u32> = Vec::with_capacity(temp_ords.len());
    let mut dedup_counts: Vec<u32> = Vec::with_capacity(doc_counts.len());
    let mut cursor = 0usize;
    let mut doc_buf: Vec<u32> = Vec::new();
    for &cnt in &doc_counts {
        let end = cursor + cnt as usize;
        doc_buf.clear();
        for &temp_id in &temp_ords[cursor..end] {
            doc_buf.push(remap[temp_id as usize]);
        }
        // Match Lucene `SortedSetDocValues`: ordinals within a document are sorted and unique.
        doc_buf.sort_unstable();
        doc_buf.dedup();
        dedup_counts.push(doc_buf.len() as u32);
        final_ords.extend_from_slice(&doc_buf);
        cursor = end;
    }
    let blocks = encode_multi_ordinal_blocks(&dedup_counts, &final_ords, codec)?;
    let ord_blocks_bytes = frame_aligned_blocks(&blocks)?;
    assemble_column_payload(
        true,
        doc_count,
        term_count,
        max_term_len,
        &dict_bytes,
        &ord_blocks_bytes,
        raw_bytes,
    )
}

/// Sentinel ordinal marking a document without a value in
/// [`encode_sorted_keyword_single_from_ordinals`].
pub const MISSING_KEYWORD_ORDINAL: u32 = u32::MAX;

fn check_ordinals_in_dictionary(
    dict: &KeywordDictionary,
    ords: &[u32],
) -> Result<(), DocValuesError> {
    if ords
        .iter()
        .any(|&ord| ord != MISSING_KEYWORD_ORDINAL && ord >= dict.term_count)
    {
        return Err(DocValuesError::LayoutOverflow {
            reason: "keyword ordinal outside the dictionary",
        });
    }
    Ok(())
}

/// Encodes a nullable single-valued sorted keyword column from final ordinals into `dict`
/// (`MISSING_KEYWORD_ORDINAL` marks a document without a value). Produces the bytes
/// [`encode_sorted_keyword_single_column`] would produce for the same terms.
pub(crate) fn encode_sorted_keyword_single_from_ordinals(
    dict: &KeywordDictionary,
    ords: &[u32],
    raw_bytes: u64,
    codec: &Bp128Codec,
) -> Result<EncodedSortedKeywordColumn, DocValuesError> {
    let doc_count =
        u32::try_from(ords.len()).map_err(|_| DocValuesError::DocCountExceedsLimit {
            doc_count: u32::MAX,
        })?;
    if doc_count > MAX_QSEG_DOC_COUNT {
        return Err(DocValuesError::DocCountExceedsLimit { doc_count });
    }
    check_ordinals_in_dictionary(dict, ords)?;
    let mut blocks = Vec::with_capacity(ords.len().div_ceil(DOC_VALUES_BLOCK_DOCS));
    let mut dense = Vec::with_capacity(DOC_VALUES_BLOCK_DOCS);
    for chunk in ords.chunks(DOC_VALUES_BLOCK_DOCS) {
        let mut bitmap = PresenceBitmap::new_empty();
        dense.clear();
        for (i, &ord) in chunk.iter().enumerate() {
            if ord == MISSING_KEYWORD_ORDINAL {
                dense.push(0u32);
            } else {
                bitmap.set(i);
                dense.push(ord);
            }
        }
        let presence = bitmap.classify(chunk.len());
        blocks.push(encode_ordinal_block(&dense, presence, &bitmap, codec)?);
    }
    let ord_blocks_bytes = frame_aligned_blocks(&blocks)?;
    assemble_column_payload(
        false,
        doc_count,
        dict.term_count,
        dict.max_term_len,
        &dict.bytes,
        &ord_blocks_bytes,
        raw_bytes,
    )
}

/// Encodes a multi-valued sorted keyword column from per-document value counts and the
/// flattened final ordinals into `dict`. Produces the bytes
/// [`encode_sorted_keyword_multi_column`] would produce for the same terms.
pub(crate) fn encode_sorted_keyword_multi_from_ordinals(
    dict: &KeywordDictionary,
    counts_per_doc: &[u32],
    flat_ords: &[u32],
    raw_bytes: u64,
    codec: &Bp128Codec,
) -> Result<EncodedSortedKeywordColumn, DocValuesError> {
    let doc_count =
        u32::try_from(counts_per_doc.len()).map_err(|_| DocValuesError::DocCountExceedsLimit {
            doc_count: u32::MAX,
        })?;
    if doc_count > MAX_QSEG_DOC_COUNT {
        return Err(DocValuesError::DocCountExceedsLimit { doc_count });
    }
    let total: u64 = counts_per_doc.iter().map(|&c| u64::from(c)).sum();
    if total != flat_ords.len() as u64 {
        return Err(DocValuesError::LayoutOverflow {
            reason: "keyword value counts disagree with the flattened ordinals",
        });
    }
    check_ordinals_in_dictionary(dict, flat_ords)?;
    let mut dedup_ords: Vec<u32> = Vec::with_capacity(flat_ords.len());
    let mut dedup_counts: Vec<u32> = Vec::with_capacity(counts_per_doc.len());
    let mut cursor = 0usize;
    let mut doc_buf: Vec<u32> = Vec::new();
    for &cnt in counts_per_doc {
        let end = cursor + cnt as usize;
        doc_buf.clear();
        doc_buf.extend_from_slice(&flat_ords[cursor..end]);
        // Match Lucene `SortedSetDocValues`: deduplicate on merge so older segments converge.
        doc_buf.sort_unstable();
        doc_buf.dedup();
        dedup_counts.push(doc_buf.len() as u32);
        dedup_ords.extend_from_slice(&doc_buf);
        cursor = end;
    }
    let blocks = encode_multi_ordinal_blocks(&dedup_counts, &dedup_ords, codec)?;
    let ord_blocks_bytes = frame_aligned_blocks(&blocks)?;
    assemble_column_payload(
        true,
        doc_count,
        dict.term_count,
        dict.max_term_len,
        &dict.bytes,
        &ord_blocks_bytes,
        raw_bytes,
    )
}

#[derive(Debug, Clone, Copy)]
struct SingleOrdinalBlockView<'a> {
    header: OrdinalBlockHeader,
    presence: PresenceSlice<'a>,
    payload: &'a [u8],
    bitmap_section_offset: Option<u64>,
}

struct MultiOrdinalBlockView<'a> {
    header: MultiValuedBlockHeader,
    presence: PresenceSlice<'a>,
    counts_bp: &'a [u8],
    sub_offsets_bytes: &'a [u8],
    block_bytes: &'a [u8],
    bitmap_section_offset: Option<u64>,
}

/// Zero-copy reader for a `ColumnKind::SortedKeyword` (`QSK1`) column in Section 4 (`DOC_VALUES`).
///
/// Stores only borrowed slices and scalar metadata so `lookup_term`, `extract_ordinals_batch_1024`,
/// and `for_each_batch_1024_ordinals` (single- and multi-valued) execute with **zero heap
/// allocations**.
#[derive(Debug, Clone)]
pub struct SortedKeywordColumnReader<'a> {
    field_id: FieldId,
    header: SortedKeywordColumnHeader,
    dict: FrontCodedDict<'a>,
    data_offset: u64,
    data_len: u64,
    ord_offsets_bytes: &'a [u8],
    ord_blocks_bytes: &'a [u8],
    codec: Bp128Codec,
    /// Last opened single-valued block: consecutive 1024-doc windows of one 4096-doc block reuse
    /// the decoded header and validated bitmap instead of re-opening the block per window.
    open_block: Cell<Option<(usize, SingleOrdinalBlockView<'a>)>>,
}

impl<'a> SortedKeywordColumnReader<'a> {
    /// Parses and validates a `QSK1` column payload against its directory metadata.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn open_with_codec(
        field_id: FieldId,
        expected_doc_count: u32,
        expected_multi_valued: bool,
        expected_block_count: u32,
        data_offset: u64,
        data_len: u64,
        col_bytes: &'a [u8],
        codec: Bp128Codec,
    ) -> Result<Self, DocValuesError> {
        let header = SortedKeywordColumnHeader::decode_slice(col_bytes)?;
        if header.doc_count != expected_doc_count {
            return Err(DocValuesError::InvalidHeaderBounds {
                reason: format!(
                    "sorted keyword doc_count ({}) disagrees with section doc_count ({expected_doc_count})",
                    header.doc_count
                ),
            });
        }
        if (header.multi_valued != 0) != expected_multi_valued {
            return Err(DocValuesError::MultiValuedMismatch {
                field_id: field_id.as_u32(),
                expected: expected_multi_valued,
                actual: header.multi_valued != 0,
            });
        }
        if header.block_count != expected_block_count {
            return Err(DocValuesError::InvalidDirectory {
                entry_idx: field_id.as_u32() as usize,
                reason: format!(
                    "sorted keyword dir block_count ({expected_block_count}) disagrees with header ({})",
                    header.block_count
                ),
            });
        }

        let dict_start = header.dict_offset as usize;
        let dict_end = dict_start + header.dict_len as usize;
        let dict = FrontCodedDict::open(&col_bytes[dict_start..dict_end])?;
        if dict.term_count() != header.term_count || dict.max_term_len() != header.max_term_len {
            return Err(DocValuesError::InvalidHeaderBounds {
                reason: "sorted keyword header term_count/max_term_len disagrees with QFD1 dict"
                    .to_owned(),
            });
        }

        let ord_start = header.ord_blocks_offset as usize;
        let ord_end = ord_start + header.ord_blocks_len as usize;
        let ord_blocks_bytes = &col_bytes[ord_start..ord_end];
        let block_count = header.block_count as usize;
        let ord_offsets_bytes = validate_aligned_offset_table(
            ord_blocks_bytes,
            block_count,
            ORDINAL_BLOCK_HEADER_LEN,
            None,
        )?;

        Ok(Self {
            field_id,
            header,
            dict,
            data_offset,
            data_len,
            ord_offsets_bytes,
            ord_blocks_bytes,
            codec,
            open_block: Cell::new(None),
        })
    }

    /// Returns the column's [`FieldId`].
    #[must_use]
    #[inline]
    pub const fn field_id(&self) -> FieldId {
        self.field_id
    }

    /// Returns the validated 64B column header.
    #[must_use]
    #[inline]
    pub const fn header(&self) -> &SortedKeywordColumnHeader {
        &self.header
    }

    /// Returns the borrowed front-coded term dictionary.
    #[must_use]
    #[inline]
    pub const fn dict(&self) -> &FrontCodedDict<'a> {
        &self.dict
    }

    /// Returns the segment document count.
    #[must_use]
    #[inline]
    pub const fn doc_count(&self) -> u32 {
        self.header.doc_count
    }

    /// Returns `true` if this column was encoded with `multi_valued == true`.
    #[must_use]
    #[inline]
    pub const fn is_multi_valued(&self) -> bool {
        self.header.multi_valued != 0
    }

    /// Returns the number of unique sorted terms.
    #[must_use]
    #[inline]
    pub const fn term_count(&self) -> u32 {
        self.header.term_count
    }

    /// Returns the number of top-level 4096-doc blocks.
    #[must_use]
    #[inline]
    pub const fn block_count(&self) -> usize {
        self.header.block_count as usize
    }

    /// Returns the 64B-aligned column start offset relative to Section 4 start.
    #[must_use]
    #[inline]
    pub const fn data_offset(&self) -> u64 {
        self.data_offset
    }

    /// Returns the column payload byte length.
    #[must_use]
    #[inline]
    pub const fn data_len(&self) -> u64 {
        self.data_len
    }

    /// Looks up `term` in the embedded front-coded dictionary with zero heap allocations.
    #[inline]
    pub fn lookup_term(&self, term: &[u8]) -> Result<u32, u32> {
        self.dict.lookup_term(term)
    }

    /// Returns the start offset of `block_idx` relative to Section 4 start (`% 64 == 0`).
    pub fn block_section_offset(&self, block_idx: usize) -> Result<u64, DocValuesError> {
        self.check_block_idx(block_idx)?;
        let rel = read_u64_le(self.ord_offsets_bytes, block_idx);
        Ok(self.data_offset + self.header.ord_blocks_offset + rel)
    }

    /// Decodes and validates the 64B [`OrdinalBlockHeader`] for a single-valued block.
    pub fn single_valued_block_header(
        &self,
        block_idx: usize,
    ) -> Result<OrdinalBlockHeader, DocValuesError> {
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
        if self.is_multi_valued() {
            Ok(self.open_multi_block(block_idx)?.bitmap_section_offset)
        } else {
            Ok(self.open_single_block(block_idx)?.bitmap_section_offset)
        }
    }

    /// Extracts up to 1024 single-valued ordinals starting at `base_doc` with zero heap
    /// allocations.
    ///
    /// Writes `out_presence = live_mask & presence & valid_doc_mask` and returns its popcount.
    /// Every slot whose bit is set in `out_presence` receives its validated ordinal
    /// (`< self.term_count()`).
    pub fn extract_ordinals_batch_1024(
        &self,
        base_doc: u32,
        live_mask: &[u64; SELECTION_MASK_WORDS],
        out_presence: &mut [u64; SELECTION_MASK_WORDS],
        out_ords: &mut [u32; SELECTION_MASK_DOCS as usize],
    ) -> Result<u32, DocValuesError> {
        self.ensure_single_valued()?;
        if base_doc >= self.header.doc_count {
            *out_presence = [0; SELECTION_MASK_WORDS];
            *out_ords = [0; SELECTION_MASK_DOCS as usize];
            return Ok(0);
        }
        if !(base_doc as usize).is_multiple_of(SELECTION_MASK_DOCS as usize) {
            let shift = (base_doc as usize) % (SELECTION_MASK_DOCS as usize);
            let aligned0 = base_doc - shift as u32;
            let aligned1 = aligned0.saturating_add(SELECTION_MASK_DOCS);
            let (live0, live1) = split_unaligned_live_mask(live_mask, shift);
            let mut p0 = [0u64; SELECTION_MASK_WORDS];
            let mut p1 = [0u64; SELECTION_MASK_WORDS];
            let mut v0 = [0u32; SELECTION_MASK_DOCS as usize];
            let mut v1 = [0u32; SELECTION_MASK_DOCS as usize];
            if live0.iter().any(|&w| w != 0) {
                self.extract_ordinals_batch_1024(aligned0, &live0, &mut p0, &mut v0)?;
            }
            if aligned1 < self.header.doc_count && live1.iter().any(|&w| w != 0) {
                self.extract_ordinals_batch_1024(aligned1, &live1, &mut p1, &mut v1)?;
            }
            *out_presence = merge_unaligned_mask(&p0, &p1, shift);
            let first_len = (SELECTION_MASK_DOCS as usize) - shift;
            out_ords[..first_len].copy_from_slice(&v0[shift..]);
            out_ords[first_len..].copy_from_slice(&v1[..shift]);
            return Ok(out_presence.iter().map(|w| w.count_ones()).sum());
        }

        let block_idx = (base_doc as usize) / DOC_VALUES_BLOCK_DOCS;
        let sub_batch =
            ((base_doc as usize) % DOC_VALUES_BLOCK_DOCS) / (SELECTION_MASK_DOCS as usize);
        let valid_docs = (self.header.doc_count - base_doc).min(SELECTION_MASK_DOCS);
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
                *out_ords = [0; SELECTION_MASK_DOCS as usize];
            }
            return Ok(0);
        }

        match block.header.encoding_kind()? {
            OrdinalEncoding::Const => {
                out_ords[..valid_docs as usize].fill(block.header.const_ord);
            }
            OrdinalEncoding::Bp128 => {
                let active_chunks = (block.header.value_count as usize).div_ceil(BLOCK_LEN);
                let first_chunk = sub_batch * CHUNKS_PER_SUB_BATCH;
                let end_chunk = (first_chunk + CHUNKS_PER_SUB_BATCH).min(active_chunks);
                let valid_usize = valid_docs as usize;
                // Chunks without a selected document are neither unpacked nor validated; their
                // output slots are zeroed.
                let chunk_selected =
                    |rel: usize| (out_presence[rel * 2] | out_presence[rel * 2 + 1]) != 0;
                let mut chunk = first_chunk;
                while chunk < end_chunk {
                    let rel = chunk - first_chunk;
                    if !chunk_selected(rel) {
                        let dst_start = rel * BLOCK_LEN;
                        let take = valid_usize.saturating_sub(dst_start).min(BLOCK_LEN);
                        out_ords[dst_start..dst_start + take].fill(0);
                        chunk += 1;
                        continue;
                    }
                    let run_start = chunk;
                    while chunk < end_chunk && chunk_selected(chunk - first_chunk) {
                        chunk += 1;
                    }
                    let chunk_count = chunk - run_start;
                    let bp_off = chunk_byte_offset(&block.header.chunk_bit_widths, run_start);
                    let widths = &block.header.chunk_bit_widths[run_start..chunk];
                    let bp_bytes: usize = widths.iter().map(|&bw| encoded_bytes(bw)).sum();
                    let slice = block
                        .payload
                        .get(bp_off..bp_off + bp_bytes)
                        .ok_or_else(|| DocValuesError::CorruptBlock {
                            block_idx,
                            reason: "truncated BP128 ordinal sub-batch".to_owned(),
                        })?;
                    let mut unpacked = [[0u32; BLOCK_LEN]; CHUNKS_PER_SUB_BATCH];
                    self.codec
                        .unpack_raw_batch(widths, slice, &mut unpacked[..chunk_count])?;
                    for (c, decoded) in unpacked[..chunk_count].iter().enumerate() {
                        let dst_start = (run_start - first_chunk + c) * BLOCK_LEN;
                        let take = valid_usize.saturating_sub(dst_start).min(BLOCK_LEN);
                        // One branch-free max reduction per chunk instead of a compare-and-return
                        // per ordinal, so the check vectorizes.
                        let max_ord = decoded[..take].iter().copied().fold(0_u32, u32::max);
                        if take > 0 && max_ord >= self.header.term_count {
                            return Err(DocValuesError::CorruptBlock {
                                block_idx,
                                reason: format!(
                                    "decoded ordinal {max_ord} out of range for term_count={}",
                                    self.header.term_count
                                ),
                            });
                        }
                        out_ords[dst_start..dst_start + take].copy_from_slice(&decoded[..take]);
                    }
                }
            }
        }
        Ok(active)
    }

    /// Writes all ordinals associated with `doc_id` into `out` (zero heap allocations when `out`
    /// already has sufficient capacity).
    pub fn doc_ordinals(&self, doc_id: u32, out: &mut Vec<u32>) -> Result<(), DocValuesError> {
        if doc_id >= self.header.doc_count {
            return Err(DocValuesError::DocIdOutOfRange {
                doc_id,
                doc_count: self.header.doc_count,
            });
        }
        out.clear();
        let block_idx = (doc_id as usize) / DOC_VALUES_BLOCK_DOCS;
        let local_doc = (doc_id as usize) % DOC_VALUES_BLOCK_DOCS;

        if !self.is_multi_valued() {
            let block = self.open_single_block(block_idx)?;
            if !block
                .presence
                .is_present(local_doc, block.header.value_count as usize)
            {
                return Ok(());
            }
            let ord = self.decode_single_ordinal_in_block(
                &block.header,
                block.payload,
                local_doc,
                block_idx,
            )?;
            out.push(ord);
            return Ok(());
        }

        let block = self.open_multi_block(block_idx)?;
        if !block
            .presence
            .is_present(local_doc, block.header.doc_count as usize)
        {
            return Ok(());
        }
        let sub_batch = local_doc / (SELECTION_MASK_DOCS as usize);
        let in_batch = local_doc % (SELECTION_MASK_DOCS as usize);
        let needed_chunks = (in_batch / BLOCK_LEN) + 1;
        let end_offsets =
            self.unpack_multi_sub_batch_end_offsets(&block, sub_batch, needed_chunks, block_idx)?;
        let start = if in_batch == 0 {
            block.header.sub_batch_base_offsets[sub_batch]
        } else {
            end_offsets[(in_batch - 1) / BLOCK_LEN][(in_batch - 1) % BLOCK_LEN]
        };
        let end = end_offsets[in_batch / BLOCK_LEN][in_batch % BLOCK_LEN];
        if start > end || end > block.header.total_values {
            return Err(DocValuesError::CorruptBlock {
                block_idx,
                reason: format!(
                    "corrupt multi-valued keyword span {start}..{end} (total_values={})",
                    block.header.total_values
                ),
            });
        }
        let mut cursor = start as usize;
        let limit = end as usize;
        let mut chunk_buf = [0u32; BLOCK_LEN];
        while cursor < limit {
            let sub_idx = cursor / DOC_VALUES_BLOCK_DOCS;
            let sub_base = sub_idx * DOC_VALUES_BLOCK_DOCS;
            let sub_end = (sub_base + DOC_VALUES_BLOCK_DOCS).min(limit);
            let (sub_hdr, sub_payload) = self.open_multi_sub_block(&block, sub_idx, block_idx)?;
            let local_start = cursor - sub_base;
            let local_end = sub_end - sub_base;
            match sub_hdr.encoding_kind()? {
                OrdinalEncoding::Const => {
                    out.extend(std::iter::repeat_n(
                        sub_hdr.const_ord,
                        local_end - local_start,
                    ));
                }
                OrdinalEncoding::Bp128 => {
                    let first_chunk = local_start / BLOCK_LEN;
                    let last_chunk = (local_end - 1) / BLOCK_LEN;
                    let mut bp_off = chunk_byte_offset(&sub_hdr.chunk_bit_widths, first_chunk);
                    for (c, &bw) in sub_hdr
                        .chunk_bit_widths
                        .iter()
                        .enumerate()
                        .take(last_chunk + 1)
                        .skip(first_chunk)
                    {
                        let len = encoded_bytes(bw);
                        let slice = sub_payload.get(bp_off..bp_off + len).ok_or_else(|| {
                            DocValuesError::CorruptBlock {
                                block_idx,
                                reason: format!("truncated multi-valued ordinal chunk {c}"),
                            }
                        })?;
                        self.codec.unpack_raw(bw, slice, &mut chunk_buf)?;
                        bp_off += len;
                        let c_base = c * BLOCK_LEN;
                        let s = local_start.saturating_sub(c_base);
                        let e = (local_end - c_base).min(BLOCK_LEN);
                        for &ord in &chunk_buf[s..e] {
                            if ord >= self.header.term_count {
                                return Err(DocValuesError::CorruptBlock {
                                    block_idx,
                                    reason: format!(
                                        "decoded multi-valued ordinal {ord} out of range for term_count={}",
                                        self.header.term_count
                                    ),
                                });
                            }
                            out.push(ord);
                        }
                    }
                }
            }
            cursor = sub_end;
        }
        Ok(())
    }

    /// Invokes `visitor(doc_id, ord)` for every live, present `(doc_id, ord)` pair in
    /// `[base_doc, base_doc + 1024)` across both single-valued and multi-valued columns.
    ///
    /// Performs **zero heap allocations** on both single-valued and multi-valued paths.
    pub fn for_each_batch_1024_ordinals(
        &self,
        base_doc: u32,
        live_mask: &[u64; SELECTION_MASK_WORDS],
        mut visitor: impl FnMut(u32, u32),
    ) -> Result<(), DocValuesError> {
        if base_doc >= self.header.doc_count {
            return Ok(());
        }
        if !self.is_multi_valued() {
            let mut pres = [0u64; SELECTION_MASK_WORDS];
            let mut ords = [0u32; SELECTION_MASK_DOCS as usize];
            if self.extract_ordinals_batch_1024(base_doc, live_mask, &mut pres, &mut ords)? == 0 {
                return Ok(());
            }
            for (w, &word_raw) in pres.iter().enumerate() {
                let mut word = word_raw;
                while word != 0 {
                    let bit = word.trailing_zeros() as usize;
                    let offset = w * 64 + bit;
                    visitor(base_doc + offset as u32, ords[offset]);
                    word &= word - 1;
                }
            }
            return Ok(());
        }

        if !(base_doc as usize).is_multiple_of(SELECTION_MASK_DOCS as usize) {
            let shift = (base_doc as usize) % (SELECTION_MASK_DOCS as usize);
            let aligned0 = base_doc - shift as u32;
            let aligned1 = aligned0.saturating_add(SELECTION_MASK_DOCS);
            let (live0, live1) = split_unaligned_live_mask(live_mask, shift);
            if live0.iter().any(|&w| w != 0) {
                self.for_each_multi_batch_1024_aligned(aligned0, &live0, &mut visitor)?;
            }
            if aligned1 < self.header.doc_count && live1.iter().any(|&w| w != 0) {
                self.for_each_multi_batch_1024_aligned(aligned1, &live1, &mut visitor)?;
            }
            return Ok(());
        }
        self.for_each_multi_batch_1024_aligned(base_doc, live_mask, &mut visitor)
    }

    fn for_each_multi_batch_1024_aligned(
        &self,
        base_doc: u32,
        live_mask: &[u64; SELECTION_MASK_WORDS],
        visitor: &mut impl FnMut(u32, u32),
    ) -> Result<(), DocValuesError> {
        debug_assert!((base_doc as usize).is_multiple_of(SELECTION_MASK_DOCS as usize));
        let block_idx = (base_doc as usize) / DOC_VALUES_BLOCK_DOCS;
        let sub_batch =
            ((base_doc as usize) % DOC_VALUES_BLOCK_DOCS) / (SELECTION_MASK_DOCS as usize);
        let valid_docs = (self.header.doc_count - base_doc).min(SELECTION_MASK_DOCS);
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

        let end_offsets = self.unpack_multi_sub_batch_end_offsets(
            &block,
            sub_batch,
            CHUNKS_PER_SUB_BATCH,
            block_idx,
        )?;
        let base_off = block.header.sub_batch_base_offsets[sub_batch];

        // Single-chunk stack cache avoids redundant BP128 unpacking and keeps allocations at 0.
        let mut cached_sub: Option<(usize, OrdinalBlockHeader, &'a [u8])> = None;
        let mut cached_chunk_key: Option<(usize, usize)> = None;
        let mut cached_chunk_ords = [0u32; BLOCK_LEN];

        for (w, &word_raw) in active_mask.iter().enumerate() {
            let mut word = word_raw;
            while word != 0 {
                let bit = word.trailing_zeros() as usize;
                let in_batch = w * 64 + bit;
                let start = if in_batch == 0 {
                    base_off
                } else {
                    end_offsets[(in_batch - 1) / BLOCK_LEN][(in_batch - 1) % BLOCK_LEN]
                };
                let end = end_offsets[in_batch / BLOCK_LEN][in_batch % BLOCK_LEN];
                if start > end || end > block.header.total_values {
                    return Err(DocValuesError::CorruptBlock {
                        block_idx,
                        reason: format!(
                            "corrupt multi-valued keyword span {start}..{end} (total_values={})",
                            block.header.total_values
                        ),
                    });
                }
                let doc_id = base_doc + in_batch as u32;
                let mut cursor = start as usize;
                let limit = end as usize;
                while cursor < limit {
                    let sub_idx = cursor / DOC_VALUES_BLOCK_DOCS;
                    let (sub_hdr, sub_payload) = match cached_sub {
                        Some((idx, hdr, pay)) if idx == sub_idx => (hdr, pay),
                        _ => {
                            let opened = self.open_multi_sub_block(&block, sub_idx, block_idx)?;
                            cached_sub = Some((sub_idx, opened.0, opened.1));
                            opened
                        }
                    };
                    let sub_base = sub_idx * DOC_VALUES_BLOCK_DOCS;
                    let sub_end = (sub_base + DOC_VALUES_BLOCK_DOCS).min(limit);
                    let mut local_cur = cursor - sub_base;
                    let local_end = sub_end - sub_base;
                    match sub_hdr.encoding_kind()? {
                        OrdinalEncoding::Const => {
                            let ord = sub_hdr.const_ord;
                            while local_cur < local_end {
                                visitor(doc_id, ord);
                                local_cur += 1;
                            }
                        }
                        OrdinalEncoding::Bp128 => {
                            while local_cur < local_end {
                                let chunk_idx = local_cur / BLOCK_LEN;
                                if cached_chunk_key != Some((sub_idx, chunk_idx)) {
                                    unpack_ordinal_chunk_128(
                                        sub_payload,
                                        &sub_hdr.chunk_bit_widths,
                                        chunk_idx,
                                        &self.codec,
                                        &mut cached_chunk_ords,
                                        block_idx,
                                    )?;
                                    let valid_in_chunk = (sub_hdr.value_count as usize)
                                        .saturating_sub(chunk_idx * BLOCK_LEN)
                                        .min(BLOCK_LEN);
                                    for &ord in &cached_chunk_ords[..valid_in_chunk] {
                                        if ord >= self.header.term_count {
                                            return Err(DocValuesError::CorruptBlock {
                                                block_idx,
                                                reason: format!(
                                                    "decoded multi-valued ordinal {ord} out of range for term_count={}",
                                                    self.header.term_count
                                                ),
                                            });
                                        }
                                    }
                                    cached_chunk_key = Some((sub_idx, chunk_idx));
                                }
                                let c_base = chunk_idx * BLOCK_LEN;
                                let c_end = (c_base + BLOCK_LEN).min(local_end);
                                for &ord in &cached_chunk_ords[local_cur - c_base..c_end - c_base] {
                                    visitor(doc_id, ord);
                                }
                                local_cur = c_end;
                            }
                        }
                    }
                    cursor = sub_end;
                }
                word &= word - 1;
            }
        }
        Ok(())
    }

    fn ensure_single_valued(&self) -> Result<(), DocValuesError> {
        if self.is_multi_valued() {
            return Err(DocValuesError::MultiValuedMismatch {
                field_id: self.field_id.as_u32(),
                expected: false,
                actual: true,
            });
        }
        Ok(())
    }

    fn ensure_multi_valued(&self) -> Result<(), DocValuesError> {
        if !self.is_multi_valued() {
            return Err(DocValuesError::MultiValuedMismatch {
                field_id: self.field_id.as_u32(),
                expected: true,
                actual: false,
            });
        }
        Ok(())
    }

    fn check_block_idx(&self, block_idx: usize) -> Result<(), DocValuesError> {
        if block_idx >= self.block_count() {
            return Err(DocValuesError::CorruptBlock {
                block_idx,
                reason: format!(
                    "ordinal block_idx {block_idx} out of range for block_count={}",
                    self.block_count()
                ),
            });
        }
        Ok(())
    }

    fn expected_block_docs(&self, block_idx: usize) -> u32 {
        let start = (block_idx * DOC_VALUES_BLOCK_DOCS) as u32;
        (self.header.doc_count - start).min(DOC_VALUES_BLOCK_DOCS as u32)
    }

    fn raw_block_bytes(&self, block_idx: usize) -> Result<&'a [u8], DocValuesError> {
        self.check_block_idx(block_idx)?;
        let start = read_u64_le(self.ord_offsets_bytes, block_idx) as usize;
        let end = read_u64_le(self.ord_offsets_bytes, block_idx + 1) as usize;
        Ok(&self.ord_blocks_bytes[start..end])
    }

    fn open_single_block(
        &self,
        block_idx: usize,
    ) -> Result<SingleOrdinalBlockView<'a>, DocValuesError> {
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
    ) -> Result<SingleOrdinalBlockView<'a>, DocValuesError> {
        self.check_block_idx(block_idx)?;
        let block_sec_off = self.data_offset
            + self.header.ord_blocks_offset
            + read_u64_le(self.ord_offsets_bytes, block_idx);
        let block_bytes = self.raw_block_bytes(block_idx)?;
        let hdr_arr: &[u8; ORDINAL_BLOCK_HEADER_LEN] = block_bytes
            .get(..ORDINAL_BLOCK_HEADER_LEN)
            .ok_or_else(|| DocValuesError::CorruptBlock {
                block_idx,
                reason: "truncated single-valued ordinal block header".to_owned(),
            })?
            .try_into()
            .expect("64B ordinal block header");
        let expected_docs = self.expected_block_docs(block_idx);
        let header = OrdinalBlockHeader::decode_and_validate(
            hdr_arr,
            expected_docs,
            self.header.term_count,
            block_idx,
        )?;
        let (presence, bitmap_section_offset, payload_start) = match header.presence()? {
            PresenceKind::AllPresent => (PresenceSlice::AllPresent, None, ORDINAL_BLOCK_HEADER_LEN),
            PresenceKind::AllMissing => (PresenceSlice::AllMissing, None, ORDINAL_BLOCK_HEADER_LEN),
            PresenceKind::Bitmap => {
                let bmp_end = ORDINAL_BLOCK_HEADER_LEN + PRESENCE_BITMAP_BYTES;
                let bmp_arr: &[u8; PRESENCE_BITMAP_BYTES] = block_bytes
                    .get(ORDINAL_BLOCK_HEADER_LEN..bmp_end)
                    .ok_or_else(|| DocValuesError::CorruptBlock {
                        block_idx,
                        reason: "truncated 512B ordinal presence bitmap".to_owned(),
                    })?
                    .try_into()
                    .expect("512B presence bitmap");
                validate_bitmap_tail_zero_bytes(bmp_arr, expected_docs as usize, block_idx)?;
                (
                    PresenceSlice::Bitmap(bmp_arr),
                    Some(block_sec_off + ORDINAL_BLOCK_HEADER_LEN as u64),
                    bmp_end,
                )
            }
        };
        let payload_end = payload_start
            .checked_add(header.payload_len as usize)
            .ok_or_else(|| DocValuesError::CorruptBlock {
                block_idx,
                reason: "ordinal block payload end overflow".to_owned(),
            })?;
        let payload = block_bytes.get(payload_start..payload_end).ok_or_else(|| {
            DocValuesError::CorruptBlock {
                block_idx,
                reason: format!(
                    "truncated ordinal block payload: need {payload_end} bytes, got {}",
                    block_bytes.len()
                ),
            }
        })?;
        Ok(SingleOrdinalBlockView {
            header,
            presence,
            payload,
            bitmap_section_offset,
        })
    }

    fn open_multi_block(
        &self,
        block_idx: usize,
    ) -> Result<MultiOrdinalBlockView<'a>, DocValuesError> {
        self.check_block_idx(block_idx)?;
        let block_sec_off = self.data_offset
            + self.header.ord_blocks_offset
            + read_u64_le(self.ord_offsets_bytes, block_idx);
        let block_bytes = self.raw_block_bytes(block_idx)?;
        let hdr_arr: &[u8; MULTI_VALUED_BLOCK_HEADER_LEN] = block_bytes
            .get(..MULTI_VALUED_BLOCK_HEADER_LEN)
            .ok_or_else(|| DocValuesError::CorruptBlock {
                block_idx,
                reason: "truncated multi-valued keyword block header".to_owned(),
            })?
            .try_into()
            .expect("64B multi-valued block header");
        let expected_docs = self.expected_block_docs(block_idx);
        let header =
            MultiValuedBlockHeader::decode_and_validate(hdr_arr, expected_docs, block_idx)?;
        if header.presence()? == PresenceKind::AllMissing {
            return Ok(MultiOrdinalBlockView {
                header,
                presence: PresenceSlice::AllMissing,
                counts_bp: &[],
                sub_offsets_bytes: &[],
                block_bytes,
                bitmap_section_offset: None,
            });
        }
        let (presence, bitmap_section_offset, counts_start) = match header.presence()? {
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
                        reason: "truncated multi-valued keyword 512B presence bitmap".to_owned(),
                    })?
                    .try_into()
                    .expect("512B presence bitmap");
                validate_bitmap_tail_zero_bytes(bmp_arr, expected_docs as usize, block_idx)?;
                (
                    PresenceSlice::Bitmap(bmp_arr),
                    Some(block_sec_off + MULTI_VALUED_BLOCK_HEADER_LEN as u64),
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
                    reason: "multi-valued keyword counts end overflow".to_owned(),
                })?;
        let counts_bp = block_bytes.get(counts_start..counts_end).ok_or_else(|| {
            DocValuesError::CorruptBlock {
                block_idx,
                reason: "truncated multi-valued keyword counts stream".to_owned(),
            }
        })?;

        let table_start = counts_end
            .checked_next_multiple_of(DOC_VALUES_ALIGN)
            .ok_or_else(|| DocValuesError::CorruptBlock {
                block_idx,
                reason: "multi-valued keyword sub-block table alignment overflow".to_owned(),
            })?;
        let sub_offsets_bytes = validate_aligned_offset_table(
            &block_bytes[table_start..],
            header.sub_block_count as usize,
            ORDINAL_BLOCK_HEADER_LEN,
            Some(table_start as u64),
        )?;

        Ok(MultiOrdinalBlockView {
            header,
            presence,
            counts_bp,
            sub_offsets_bytes,
            block_bytes,
            bitmap_section_offset,
        })
    }

    fn open_multi_sub_block(
        &self,
        block: &MultiOrdinalBlockView<'a>,
        sub_idx: usize,
        block_idx: usize,
    ) -> Result<(OrdinalBlockHeader, &'a [u8]), DocValuesError> {
        let sub_count = block.header.sub_block_count as usize;
        if sub_idx >= sub_count {
            return Err(DocValuesError::CorruptBlock {
                block_idx,
                reason: format!("ordinal sub_block index {sub_idx} out of range ({sub_count})"),
            });
        }
        let s = read_u64_le(block.sub_offsets_bytes, sub_idx) as usize;
        let e = read_u64_le(block.sub_offsets_bytes, sub_idx + 1) as usize;
        let sub_bytes = &block.block_bytes[s..e];
        let hdr_arr: &[u8; ORDINAL_BLOCK_HEADER_LEN] = sub_bytes
            .get(..ORDINAL_BLOCK_HEADER_LEN)
            .ok_or_else(|| DocValuesError::CorruptBlock {
                block_idx,
                reason: "truncated multi-valued ordinal sub-block header".to_owned(),
            })?
            .try_into()
            .expect("64B ordinal sub-block header");
        let start_val = (sub_idx * DOC_VALUES_BLOCK_DOCS) as u32;
        let expected_vals =
            (block.header.total_values - start_val).min(DOC_VALUES_BLOCK_DOCS as u32);
        let header = OrdinalBlockHeader::decode_and_validate(
            hdr_arr,
            expected_vals,
            self.header.term_count,
            block_idx,
        )?;
        if header.presence()? != PresenceKind::AllPresent {
            return Err(DocValuesError::CorruptBlock {
                block_idx,
                reason: "multi-valued ordinal sub-block must have ALL_PRESENT presence".to_owned(),
            });
        }
        let payload_end = ORDINAL_BLOCK_HEADER_LEN
            .checked_add(header.payload_len as usize)
            .ok_or_else(|| DocValuesError::CorruptBlock {
                block_idx,
                reason: "multi-valued ordinal sub-block payload end overflow".to_owned(),
            })?;
        let payload = sub_bytes
            .get(ORDINAL_BLOCK_HEADER_LEN..payload_end)
            .ok_or_else(|| DocValuesError::CorruptBlock {
                block_idx,
                reason: "truncated multi-valued ordinal sub-block payload".to_owned(),
            })?;
        Ok((header, payload))
    }

    fn unpack_multi_sub_batch_end_offsets(
        &self,
        block: &MultiOrdinalBlockView<'a>,
        sub_batch: usize,
        max_chunks: usize,
        block_idx: usize,
    ) -> Result<[[u32; BLOCK_LEN]; CHUNKS_PER_SUB_BATCH], DocValuesError> {
        let active_chunks = (block.header.doc_count as usize).div_ceil(BLOCK_LEN);
        let first_chunk = sub_batch * CHUNKS_PER_SUB_BATCH;
        let limit_chunks = max_chunks.min(CHUNKS_PER_SUB_BATCH);
        let end_chunk = (first_chunk + limit_chunks).min(active_chunks);
        let count_chunks = end_chunk.saturating_sub(first_chunk);
        let mut unpacked = [[0u32; BLOCK_LEN]; CHUNKS_PER_SUB_BATCH];
        if count_chunks == 0 {
            return Ok(unpacked);
        }
        let bp_off = chunk_byte_offset(&block.header.count_bit_widths, first_chunk);
        let widths = &block.header.count_bit_widths[first_chunk..end_chunk];
        let bp_bytes: usize = widths.iter().map(|&bw| encoded_bytes(bw)).sum();
        let slice = block
            .counts_bp
            .get(bp_off..bp_off + bp_bytes)
            .ok_or_else(|| DocValuesError::CorruptBlock {
                block_idx,
                reason: "truncated multi-valued keyword counts sub-batch".to_owned(),
            })?;
        let base = block.header.sub_batch_base_offsets[sub_batch];
        self.codec
            .unpack_doc_ids_batch(base, widths, slice, &mut unpacked[..count_chunks])?;
        Ok(unpacked)
    }

    fn decode_single_ordinal_in_block(
        &self,
        header: &OrdinalBlockHeader,
        payload: &[u8],
        local_idx: usize,
        block_idx: usize,
    ) -> Result<u32, DocValuesError> {
        match header.encoding_kind()? {
            OrdinalEncoding::Const => Ok(header.const_ord),
            OrdinalEncoding::Bp128 => {
                let chunk_idx = local_idx / BLOCK_LEN;
                let in_chunk = local_idx % BLOCK_LEN;
                let mut buf = [0u32; BLOCK_LEN];
                unpack_ordinal_chunk_128(
                    payload,
                    &header.chunk_bit_widths,
                    chunk_idx,
                    &self.codec,
                    &mut buf,
                    block_idx,
                )?;
                let ord = buf[in_chunk];
                if ord >= self.header.term_count {
                    return Err(DocValuesError::CorruptBlock {
                        block_idx,
                        reason: format!(
                            "decoded ordinal {ord} out of range for term_count={}",
                            self.header.term_count
                        ),
                    });
                }
                Ok(ord)
            }
        }
    }
}

/// Validates a 64B-aligned `[u64; count + 1]` offset table in place without heap allocation.
///
/// When `base_offset` is `None`, offsets are relative to `container`'s start (`offsets[0] == table_padded`).
/// When `base_offset` is `Some(base)`, offsets are relative to the enclosing block (`offsets[0] == base + table_padded`).
fn validate_aligned_offset_table(
    container: &[u8],
    count: usize,
    min_block_bytes: usize,
    base_offset: Option<u64>,
) -> Result<&[u8], DocValuesError> {
    if count == 0 {
        if !container.is_empty() {
            return Err(DocValuesError::CorruptBlock {
                block_idx: 0,
                reason: "empty offset table container must have 0 bytes".to_owned(),
            });
        }
        return Ok(&[]);
    }
    let table_padded = padded_offset_table_bytes(count).ok_or(DocValuesError::LayoutOverflow {
        reason: "aligned offset table size overflow",
    })?;
    if container.len() < table_padded {
        return Err(DocValuesError::SectionTooShort {
            actual_len: container.len(),
            min_len: table_padded,
        });
    }
    let base = base_offset.unwrap_or(0);
    let container_end =
        base.checked_add(container.len() as u64)
            .ok_or(DocValuesError::LayoutOverflow {
                reason: "aligned offset table end overflow",
            })?;
    let expected_first = base + table_padded as u64;
    let first = read_u64_le(container, 0);
    if first != expected_first {
        return Err(DocValuesError::CorruptBlock {
            block_idx: 0,
            reason: format!("offset[0] ({first}) must equal {expected_first}"),
        });
    }
    let mut prev = first;
    for idx in 1..=count {
        let next = read_u64_le(container, idx);
        if !prev.is_multiple_of(DOC_VALUES_ALIGN as u64) {
            return Err(DocValuesError::CorruptBlock {
                block_idx: idx - 1,
                reason: format!("block offset ({prev}) is not 64-byte aligned"),
            });
        }
        if next <= prev || next > container_end {
            return Err(DocValuesError::CorruptBlock {
                block_idx: idx - 1,
                reason: format!(
                    "invalid block span {prev}..{next} (container end {container_end})"
                ),
            });
        }
        if next - prev < min_block_bytes as u64 {
            return Err(DocValuesError::CorruptBlock {
                block_idx: idx - 1,
                reason: format!(
                    "block span ({} bytes) smaller than header ({min_block_bytes} bytes)",
                    next - prev
                ),
            });
        }
        prev = next;
    }
    if let Some(_base) = base_offset {
        // Multi-valued sub-block tables live inside a top-level 4096-doc block whose slice may
        // carry up to 63 trailing zero bytes of inter-block 64B alignment padding.
        let tail = container_end - prev;
        if tail >= DOC_VALUES_ALIGN as u64 {
            return Err(DocValuesError::CorruptBlock {
                block_idx: count - 1,
                reason: format!(
                    "final sub-block offset ({prev}) leaves excessive trailing bytes ({tail})"
                ),
            });
        }
        let tail_start = (prev - base) as usize;
        if container[tail_start..].iter().any(|&b| b != 0) {
            return Err(DocValuesError::CorruptBlock {
                block_idx: count - 1,
                reason: "non-zero alignment padding bytes after final sub-block".to_owned(),
            });
        }
    } else if prev != container_end {
        return Err(DocValuesError::CorruptBlock {
            block_idx: count - 1,
            reason: format!("final offset ({prev}) does not match container end ({container_end})"),
        });
    }
    Ok(&container[..table_padded])
}

fn unpack_ordinal_chunk_128(
    payload: &[u8],
    chunk_bit_widths: &[u8; BP128_CHUNKS_PER_BLOCK],
    chunk_idx: usize,
    codec: &Bp128Codec,
    out: &mut [u32; BLOCK_LEN],
    block_idx: usize,
) -> Result<(), DocValuesError> {
    let bw = chunk_bit_widths[chunk_idx];
    let bp_off = chunk_byte_offset(chunk_bit_widths, chunk_idx);
    let len = encoded_bytes(bw);
    let slice = payload
        .get(bp_off..bp_off + len)
        .ok_or_else(|| DocValuesError::CorruptBlock {
            block_idx,
            reason: format!("truncated ordinal BP128 chunk {chunk_idx}"),
        })?;
    codec.unpack_raw(bw, slice, out)?;
    Ok(())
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sorted_keyword_headers_round_trip_and_crc_checks() {
        let d_hdr = FrontCodedDictHeader::new(33, 128, 512).expect("dict hdr");
        assert_eq!(d_hdr.block_count, 3);
        let d_bytes = d_hdr.to_le_bytes();
        let mut fake_dict = vec![0u8; FRONT_CODED_DICT_HEADER_LEN + 4 * 8 + 512];
        fake_dict[..FRONT_CODED_DICT_HEADER_LEN].copy_from_slice(&d_bytes);
        assert_eq!(
            FrontCodedDictHeader::decode_slice(&fake_dict).expect("decode dict hdr"),
            d_hdr
        );
        fake_dict[8] ^= 1;
        assert!(matches!(
            FrontCodedDictHeader::decode_slice(&fake_dict),
            Err(DocValuesError::HeaderCrcMismatch { .. })
        ));

        let c_hdr = SortedKeywordColumnHeader::new(true, 4097, 33, 128, 100, 256).expect("col hdr");
        assert_eq!(c_hdr.block_count, 2);
        assert_eq!(c_hdr.ord_blocks_offset, 192);
        let mut fake_col = vec![0u8; 192 + 256];
        fake_col[..SORTED_KEYWORD_HEADER_LEN].copy_from_slice(&c_hdr.to_le_bytes());
        assert_eq!(
            SortedKeywordColumnHeader::decode_slice(&fake_col).expect("decode col hdr"),
            c_hdr
        );
        fake_col[10] ^= 1;
        assert!(matches!(
            SortedKeywordColumnHeader::decode_slice(&fake_col),
            Err(DocValuesError::HeaderCrcMismatch { .. })
        ));

        let o_hdr = OrdinalBlockHeader {
            encoding: OrdinalEncoding::Const.as_u8(),
            bit_width: 0,
            presence_kind: PresenceKind::AllPresent.as_u8(),
            reserved0: 0,
            value_count: 128,
            const_ord: 32,
            payload_len: 0,
            reserved1: [0; 16],
            chunk_bit_widths: [0; BP128_CHUNKS_PER_BLOCK],
        };
        let o_bytes = o_hdr.to_le_bytes();
        assert_eq!(
            OrdinalBlockHeader::decode_and_validate(&o_bytes, 128, 33, 0).expect("decode ord hdr"),
            o_hdr
        );
        assert!(OrdinalBlockHeader::decode_and_validate(&o_bytes, 128, 32, 0).is_err());
    }

    #[test]
    fn sorted_keyword_front_coded_dict_empty_singleton_and_boundary_16() {
        let empty: [&[u8]; 0] = [];
        let empty_raw = encode_front_coded_dict(&empty).expect("empty dict");
        let empty_dict = FrontCodedDict::open(&empty_raw).expect("open empty");
        assert_eq!(empty_dict.term_count(), 0);
        assert_eq!(empty_dict.block_count(), 0);
        assert_eq!(empty_dict.max_term_len(), 0);
        assert_eq!(empty_dict.anchor_bytes(0), None);
        assert_eq!(empty_dict.lookup_term(b""), Err(0));
        assert!(empty_dict.iter().next_term().is_none());

        let single = [b"".as_slice()];
        let single_raw = encode_front_coded_dict(&single).expect("single dict");
        let single_dict = FrontCodedDict::open(&single_raw).expect("open single");
        assert_eq!(single_dict.term_count(), 1);
        assert_eq!(single_dict.block_count(), 1);
        assert_eq!(single_dict.anchor_bytes(0), Some(b"".as_slice()));
        assert_eq!(single_dict.lookup_term(b""), Ok(0));
        assert_eq!(single_dict.lookup_term(b"a"), Err(1));

        for count in [15usize, 16, 17, 32, 33] {
            let terms: Vec<Vec<u8>> = (0..count)
                .map(|i| format!("prefix/item_{i:04}").into_bytes())
                .collect();
            let raw = encode_front_coded_dict(&terms).expect("dict");
            let dict = FrontCodedDict::open(&raw).expect("open");
            assert_eq!(dict.term_count() as usize, count);
            assert_eq!(
                dict.block_count() as usize,
                count.div_ceil(FRONT_CODE_BLOCK_SIZE)
            );
            let mut iter = dict.iter();
            for (expected_ord, expected) in terms.iter().enumerate() {
                let (ord, got) = iter.next_term().expect("term");
                assert_eq!(ord as usize, expected_ord);
                assert_eq!(got, expected.as_slice());
                assert_eq!(dict.lookup_term(expected), Ok(expected_ord as u32));
            }
            assert!(iter.next_term().is_none());
            iter.reset();
            assert_eq!(iter.remaining() as usize, count);
            assert_eq!(iter.next_term(), Some((0, terms[0].as_slice())));
        }

        // Duplicate / unsorted rejection on encode.
        assert!(encode_front_coded_dict(&[b"b", b"a"]).is_err());
        assert!(encode_front_coded_dict(&[b"same", b"same"]).is_err());
    }

    #[test]
    fn sorted_keyword_lookup_term_all_lcp_branches_and_long_keys() {
        let long_prefix = "p".repeat(512);
        let mut terms: Vec<Vec<u8>> = vec![
            b"".to_vec(),
            b"aa".to_vec(),
            b"aab".to_vec(),
            b"aabc".to_vec(),
            b"aabd".to_vec(),
            b"ab".to_vec(),
            b"ac".to_vec(),
            b"b".to_vec(),
            format!("{long_prefix}alpha").into_bytes(),
            format!("{long_prefix}alpha/1").into_bytes(),
            format!("{long_prefix}beta").into_bytes(),
            format!("{long_prefix}gamma").into_bytes(),
            format!("{long_prefix}gamma/z").into_bytes(),
            "İstanbul".as_bytes().to_vec(),
            "ılgaz".as_bytes().to_vec(),
            "日本語".as_bytes().to_vec(),
            "🚀".as_bytes().to_vec(),
        ];
        terms.sort();
        let raw = encode_front_coded_dict(&terms).expect("encode");
        let dict = FrontCodedDict::open(&raw).expect("open");
        assert_eq!(dict.block_count(), 2);

        for (i, t) in terms.iter().enumerate() {
            assert_eq!(dict.lookup_term(t), Ok(i as u32));
            assert_eq!(dict.get_term_owned(i as u32).expect("owned"), *t);
        }

        // Probe keys exercising p > k, p < k, p == k (prefix / shorter / byte mismatch), and >512B keys.
        let probes: Vec<Vec<u8>> = vec![
            b"a".to_vec(),                                 // between "" and "aa"
            b"aaa".to_vec(),                               // p=2 > k=2 -> between "aa" and "aab"
            b"aab\x00".to_vec(),                           // between "aab" and "aabc"
            b"aabb".to_vec(),                              // p=3 == k=3 -> before "aabc"
            b"aabcc".to_vec(), // p=3 == k=3 -> between "aabc" and "aabd"
            b"aabe".to_vec(),  // p=1 < k=3 -> between "aabd" and "ab"
            b"az".to_vec(),    // after "ac", before "b"
            b"c".to_vec(),     // between "b" and UTF-8 bytes
            format!("{long_prefix}alph").into_bytes(), // shorter prefix of long key
            format!("{long_prefix}alpha/0").into_bytes(), // between alpha and alpha/1
            format!("{long_prefix}alpha/2").into_bytes(), // between alpha/1 and beta
            format!("{long_prefix}bet").into_bytes(), // shorter than beta
            format!("{long_prefix}delta").into_bytes(), // between beta and gamma
            format!("{long_prefix}gamma/a").into_bytes(), // block 1 anchor + delta
            format!("{long_prefix}gamma/zz").into_bytes(), // past end
            b"\xff\xff".to_vec(), // past all UTF-8
        ];
        for probe in &probes {
            let expected = terms
                .binary_search_by(|t| t.as_slice().cmp(probe.as_slice()))
                .map(|i| i as u32)
                .map_err(|i| i as u32);
            assert_eq!(dict.lookup_term(probe), expected, "probe={probe:?}");
        }
    }

    #[test]
    fn sorted_keyword_single_and_multi_const_missing_bitmap_blocks() {
        let codec = Bp128Codec::new();
        // Block 0: CONST + AllPresent; Block 1: AllMissing; Block 2: CONST + Bitmap; Block 3: BP128 + Bitmap.
        let mut single: Vec<Option<&str>> = Vec::with_capacity(DOC_VALUES_BLOCK_DOCS * 3 + 200);
        single.extend(std::iter::repeat_n(Some("only"), DOC_VALUES_BLOCK_DOCS));
        single.extend(std::iter::repeat_n(None, DOC_VALUES_BLOCK_DOCS));
        for i in 0..DOC_VALUES_BLOCK_DOCS {
            single.push(if i % 3 == 0 { Some("only") } else { None });
        }
        for i in 0..200 {
            single.push(match i % 4 {
                0 => None,
                1 => Some("alpha"),
                2 => Some("only"),
                _ => Some("zeta"),
            });
        }

        let enc = encode_sorted_keyword_single_column(&single, &codec).expect("encode single");
        let reader = SortedKeywordColumnReader::open_with_codec(
            FieldId::new(1),
            single.len() as u32,
            false,
            enc.block_count,
            64,
            enc.payload.len() as u64,
            &enc.payload,
            codec,
        )
        .expect("open single");

        assert_eq!(
            reader
                .single_valued_block_header(0)
                .expect("b0")
                .encoding_kind(),
            Ok(OrdinalEncoding::Const)
        );
        assert_eq!(
            reader.single_valued_block_header(0).expect("b0").presence(),
            Ok(PresenceKind::AllPresent)
        );
        assert_eq!(
            reader.single_valued_block_header(1).expect("b1").presence(),
            Ok(PresenceKind::AllMissing)
        );
        assert_eq!(
            reader
                .single_valued_block_header(2)
                .expect("b2")
                .encoding_kind(),
            Ok(OrdinalEncoding::Const)
        );
        assert_eq!(
            reader.single_valued_block_header(2).expect("b2").presence(),
            Ok(PresenceKind::Bitmap)
        );
        assert_eq!(
            reader
                .single_valued_block_header(3)
                .expect("b3")
                .encoding_kind(),
            Ok(OrdinalEncoding::Bp128)
        );
        assert_eq!(
            reader.single_valued_block_header(3).expect("b3").presence(),
            Ok(PresenceKind::Bitmap)
        );

        let mut buf = Vec::new();
        for (doc_id, expected) in single.iter().enumerate() {
            if doc_id % 127 == 0 || doc_id >= DOC_VALUES_BLOCK_DOCS * 3 {
                reader.doc_ordinals(doc_id as u32, &mut buf).expect("doc");
                match expected {
                    None => assert!(buf.is_empty()),
                    Some(s) => assert_eq!(buf, vec![reader.lookup_term(s.as_bytes()).expect("ok")]),
                }
            }
        }

        // Multi-valued round-trip with empty, singleton, and multi-term docs.
        let mv: Vec<Vec<&str>> = (0..1500)
            .map(|i| match i % 5 {
                0 => vec![],
                1 => vec!["b"],
                2 => vec!["a", "c"],
                3 => vec!["a", "b", "c"],
                _ => vec!["d", "a"],
            })
            .collect();
        let enc_mv = encode_sorted_keyword_multi_column(&mv, &codec).expect("encode mv");
        let r_mv = SortedKeywordColumnReader::open_with_codec(
            FieldId::new(2),
            mv.len() as u32,
            true,
            enc_mv.block_count,
            64,
            enc_mv.payload.len() as u64,
            &enc_mv.payload,
            codec,
        )
        .expect("open mv");

        let full = [u64::MAX; SELECTION_MASK_WORDS];
        let mut collected: Vec<Vec<u32>> = vec![Vec::new(); mv.len()];
        for base in (0..mv.len()).step_by(SELECTION_MASK_DOCS as usize) {
            r_mv.for_each_batch_1024_ordinals(base as u32, &full, |doc_id, ord| {
                collected[doc_id as usize].push(ord);
            })
            .expect("for_each mv");
        }
        let mut term_buf = Vec::new();
        for (doc_id, raw_expected) in mv.iter().enumerate() {
            let mut expected = raw_expected.clone();
            expected.sort_unstable();
            expected.dedup();
            assert_eq!(collected[doc_id].len(), expected.len());
            for (&ord, &exp_s) in collected[doc_id].iter().zip(expected.iter()) {
                r_mv.dict()
                    .decode_ord_into(ord, &mut term_buf)
                    .expect("dec");
                assert_eq!(term_buf.as_slice(), exp_s.as_bytes());
            }
        }
    }
}
