//! On-disk Section 1 (`TERM_DICT_FST`) wire layout, compile-time assertions, term metadata
//! codec, and error types.
//!
//! All multi-byte integers are strictly Little-Endian with zero implicit padding and zero `unsafe`
//! code. Every field's suffix-block payload starts at a 64-byte boundary relative to Section 1
//! start, and every individual suffix block within a field is padded to a 64-byte boundary.

use std::error::Error;
use std::fmt;
use std::mem::{align_of, offset_of, size_of};

use quorix_common::QuorixError;
use quorix_storage::crc32c;
use xxhash_rust::xxh3::xxh3_64;

use crate::norms_positions::{IndexOptions, TermPositionsMeta};
use crate::postings::{
    CONTAINER_MODE_DENSE_BITSET, CONTAINER_MODE_POSTINGS, CONTAINER_MODE_SPARSE_WEIGHT_1B,
    CONTAINER_MODE_SPARSE_WEIGHT_2B, TermPostingMeta, VarintError, decode_varint_u32,
    decode_varint_u64, encode_varint_u32, encode_varint_u64,
};
use crate::qseg::FieldBm25Stats;

/// 4-byte magic identifier at the start of Section 1 (`TERM_DICT_FST`) v1.
pub const TERM_DICT_MAGIC: [u8; 4] = *b"QTD1";

/// 4-byte magic identifier at the start of Section 1 (`TERM_DICT_FST`) v2 (chunked Zstd-3 blocks).
pub const TERM_DICT_V2_MAGIC: [u8; 4] = *b"QTD2";

/// Current wire format version for Section 1 (`TERM_DICT_FST`) v1.
pub const TERM_DICT_FORMAT_VERSION: u16 = 1;

/// Wire format version for Section 1 (`TERM_DICT_FST`) v2.
pub const TERM_DICT_V2_FORMAT_VERSION: u16 = 2;

/// Number of suffix blocks grouped into each Zstd-3 chunk in `QTD2`.
pub const TERM_DICT_V2_BLOCKS_PER_CHUNK: usize = 32;

/// Zstd compression level used for `QTD2` suffix-block chunks.
pub const TERM_DICT_V2_ZSTD_LEVEL: i32 = 1;

/// Fixed byte length of each `QTD2` chunk directory entry (`comp_off`, `comp_len`, `raw_len`).
pub const TERM_DICT_V2_CHUNK_DIR_ENTRY_LEN: usize = 12;

/// Fixed byte length of [`TermDictHeader`] (`32 B`, 8B-aligned).
pub const TERM_DICT_HEADER_LEN: usize = 32;

/// Fixed byte length of [`TermDictFieldDirEntry`] (`88 B`, 8B-aligned).
pub const TERM_DICT_DIR_ENTRY_LEN: usize = 88;

/// Hardware cache-line alignment (bytes) for suffix blocks relative to Section 1 start.
pub const TERM_DICT_BLOCK_ALIGN: usize = 64;

/// Default minimum number of terms per BlockTree suffix block (Lucene `DEFAULT_MIN_BLOCK_SIZE`).
pub const DEFAULT_MIN_BLOCK_TERMS: usize = 25;

/// Default maximum number of terms per BlockTree suffix block (Lucene `DEFAULT_MAX_BLOCK_SIZE`).
pub const DEFAULT_MAX_BLOCK_TERMS: usize = 48;

/// [`TermMeta::flags`] bit indicating per-document term frequencies are stored.
pub const TERM_FLAG_HAS_FREQS: u8 = 1 << 0;

/// [`TermMeta::flags`] bit indicating token positions are stored in Section 3.
pub const TERM_FLAG_HAS_POSITIONS: u8 = 1 << 1;

/// [`TermMeta::flags`] bit indicating UTF-16 highlight offsets are stored in Section 3.
pub const TERM_FLAG_HAS_OFFSETS: u8 = 1 << 2;

/// Bitmask covering all defined [`TermMeta::flags`] bits.
pub const KNOWN_TERM_FLAGS_MASK: u8 =
    TERM_FLAG_HAS_FREQS | TERM_FLAG_HAS_POSITIONS | TERM_FLAG_HAS_OFFSETS;

/// Byte length of the CRC32C-covered prefix of [`TermDictHeader`] (`[0..24]`).
const HEADER_CRC_PREFIX_LEN: usize = 24;

/// Compact `meta_tag` bits used by [`encode_term_meta`] / [`decode_term_meta`].
const META_TAG_HAS_POSITIONS: u8 = 1 << 1;
const META_TAG_HAS_OFFSETS: u8 = 1 << 2;
const META_TAG_DENSE_BITSET: u8 = 1 << 3;
const META_TAG_HAS_SKIP: u8 = 1 << 4;
const META_TAG_HAS_POSTINGS_LEN: u8 = 1 << 5;
const META_TAG_SINGLE_BLOCK: u8 = 1 << 6;
const META_TAG_TTF_EQ_DF: u8 = 1 << 7;

const _: () = {
    assert!(TERM_DICT_HEADER_LEN == 32);
    assert!(TERM_DICT_DIR_ENTRY_LEN == 88);
    assert!(TERM_DICT_BLOCK_ALIGN == 64);
    assert!(DEFAULT_MIN_BLOCK_TERMS == 25);
    assert!(DEFAULT_MAX_BLOCK_TERMS == 48);

    assert!(size_of::<TermDictHeader>() == TERM_DICT_HEADER_LEN);
    assert!(align_of::<TermDictHeader>() == 8);
    assert!(offset_of!(TermDictHeader, magic) == 0);
    assert!(offset_of!(TermDictHeader, format_version) == 4);
    assert!(offset_of!(TermDictHeader, reserved0) == 6);
    assert!(offset_of!(TermDictHeader, field_count) == 8);
    assert!(offset_of!(TermDictHeader, reserved1) == 12);
    assert!(offset_of!(TermDictHeader, dir_offset) == 16);
    assert!(offset_of!(TermDictHeader, header_crc32) == 24);
    assert!(offset_of!(TermDictHeader, reserved2) == 28);

    assert!(size_of::<TermDictFieldDirEntry>() == TERM_DICT_DIR_ENTRY_LEN);
    assert!(align_of::<TermDictFieldDirEntry>() == 8);
    assert!(offset_of!(TermDictFieldDirEntry, field_id) == 0);
    assert!(offset_of!(TermDictFieldDirEntry, block_count) == 4);
    assert!(offset_of!(TermDictFieldDirEntry, doc_count) == 8);
    assert!(offset_of!(TermDictFieldDirEntry, term_count) == 16);
    assert!(offset_of!(TermDictFieldDirEntry, sum_doc_freq) == 24);
    assert!(offset_of!(TermDictFieldDirEntry, sum_total_term_freq) == 32);
    assert!(offset_of!(TermDictFieldDirEntry, fst_offset) == 40);
    assert!(offset_of!(TermDictFieldDirEntry, fst_len) == 48);
    assert!(offset_of!(TermDictFieldDirEntry, block_offsets_offset) == 56);
    assert!(offset_of!(TermDictFieldDirEntry, blocks_offset) == 64);
    assert!(offset_of!(TermDictFieldDirEntry, blocks_len) == 72);
    assert!(offset_of!(TermDictFieldDirEntry, field_xxh3_64) == 80);
};

/// 32-byte Little-Endian Section 1 (`TERM_DICT_FST`) container header.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TermDictHeader {
    /// Magic identifier bytes ([`TERM_DICT_MAGIC`] = `*b"QTD1"`).
    pub magic: [u8; 4],
    /// Wire format version ([`TERM_DICT_FORMAT_VERSION`] = `1`).
    pub format_version: u16,
    /// Reserved half-word (must be zero).
    pub reserved0: u16,
    /// Number of field entries in the directory table.
    pub field_count: u32,
    /// Reserved word (must be zero).
    pub reserved1: u32,
    /// Byte offset of the [`TermDictFieldDirEntry`] array relative to Section 1 start.
    pub dir_offset: u64,
    /// Castagnoli CRC32C checksum over header bytes `0..24`.
    pub header_crc32: u32,
    /// Reserved trailing word (must be zero).
    pub reserved2: u32,
}

impl TermDictHeader {
    /// Constructs a validated v1 [`TermDictHeader`] and computes its Castagnoli `header_crc32`.
    #[must_use]
    pub fn new(field_count: u32, dir_offset: u64) -> Self {
        let mut header = Self {
            magic: TERM_DICT_MAGIC,
            format_version: TERM_DICT_FORMAT_VERSION,
            reserved0: 0,
            field_count,
            reserved1: 0,
            dir_offset,
            header_crc32: 0,
            reserved2: 0,
        };
        let encoded = header.to_le_bytes();
        header.header_crc32 = crc32c(&encoded[..HEADER_CRC_PREFIX_LEN]);
        header
    }

    /// Constructs a validated v2 ([`TERM_DICT_V2_MAGIC`]) [`TermDictHeader`] with CRC32C.
    #[must_use]
    pub fn new_v2(field_count: u32, dir_offset: u64) -> Self {
        let mut header = Self {
            magic: TERM_DICT_V2_MAGIC,
            format_version: TERM_DICT_V2_FORMAT_VERSION,
            reserved0: 0,
            field_count,
            reserved1: 0,
            dir_offset,
            header_crc32: 0,
            reserved2: 0,
        };
        let encoded = header.to_le_bytes();
        header.header_crc32 = crc32c(&encoded[..HEADER_CRC_PREFIX_LEN]);
        header
    }

    /// Serializes this header into its exact 32-byte Little-Endian wire representation.
    #[must_use]
    pub fn to_le_bytes(&self) -> [u8; TERM_DICT_HEADER_LEN] {
        let mut out = [0u8; TERM_DICT_HEADER_LEN];
        out[0..4].copy_from_slice(&self.magic);
        out[4..6].copy_from_slice(&self.format_version.to_le_bytes());
        out[6..8].copy_from_slice(&self.reserved0.to_le_bytes());
        out[8..12].copy_from_slice(&self.field_count.to_le_bytes());
        out[12..16].copy_from_slice(&self.reserved1.to_le_bytes());
        out[16..24].copy_from_slice(&self.dir_offset.to_le_bytes());
        out[24..28].copy_from_slice(&self.header_crc32.to_le_bytes());
        out[28..32].copy_from_slice(&self.reserved2.to_le_bytes());
        out
    }

    /// Decodes and validates a 32-byte Little-Endian [`TermDictHeader`] (`QTD1` or `QTD2`).
    pub fn decode(bytes: &[u8; TERM_DICT_HEADER_LEN]) -> Result<Self, TermDictError> {
        let magic = [bytes[0], bytes[1], bytes[2], bytes[3]];
        if magic != TERM_DICT_MAGIC && magic != TERM_DICT_V2_MAGIC {
            return Err(TermDictError::BadMagic { found: magic });
        }

        let format_version = u16::from_le_bytes([bytes[4], bytes[5]]);
        let expected_version = if magic == TERM_DICT_V2_MAGIC {
            TERM_DICT_V2_FORMAT_VERSION
        } else {
            TERM_DICT_FORMAT_VERSION
        };
        if format_version != expected_version {
            return Err(TermDictError::UnsupportedVersion {
                version: format_version,
            });
        }

        let header_crc32 = u32::from_le_bytes([bytes[24], bytes[25], bytes[26], bytes[27]]);
        let actual_crc = crc32c(&bytes[..HEADER_CRC_PREFIX_LEN]);
        if header_crc32 != actual_crc {
            return Err(TermDictError::HeaderCrcMismatch {
                expected: header_crc32,
                actual: actual_crc,
            });
        }

        let reserved0 = u16::from_le_bytes([bytes[6], bytes[7]]);
        if reserved0 != 0 {
            return Err(TermDictError::NonZeroReserved {
                field: "reserved0",
                value: u32::from(reserved0),
            });
        }
        let reserved1 = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
        if reserved1 != 0 {
            return Err(TermDictError::NonZeroReserved {
                field: "reserved1",
                value: reserved1,
            });
        }
        let reserved2 = u32::from_le_bytes([bytes[28], bytes[29], bytes[30], bytes[31]]);
        if reserved2 != 0 {
            return Err(TermDictError::NonZeroReserved {
                field: "reserved2",
                value: reserved2,
            });
        }

        let field_count = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
        let dir_offset = u64::from_le_bytes([
            bytes[16], bytes[17], bytes[18], bytes[19], bytes[20], bytes[21], bytes[22], bytes[23],
        ]);
        if dir_offset < TERM_DICT_HEADER_LEN as u64 || !dir_offset.is_multiple_of(8) {
            return Err(TermDictError::InvalidDirectory {
                reason: "header dir_offset must be >= 32 and 8B-aligned",
            });
        }

        Ok(Self {
            magic,
            format_version,
            reserved0,
            field_count,
            reserved1,
            dir_offset,
            header_crc32,
            reserved2,
        })
    }

    /// Decodes and validates a [`TermDictHeader`] from the start of a section byte slice.
    pub fn decode_slice(bytes: &[u8]) -> Result<Self, TermDictError> {
        let Some(head) = bytes.get(..TERM_DICT_HEADER_LEN) else {
            return Err(TermDictError::SectionTooShort {
                actual_len: bytes.len(),
                min_len: TERM_DICT_HEADER_LEN,
            });
        };
        let arr: &[u8; TERM_DICT_HEADER_LEN] =
            head.try_into().expect("validated 32-byte header slice");
        Self::decode(arr)
    }
}

/// 88-byte Little-Endian directory entry describing one field inside Section 1 (`TERM_DICT_FST`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TermDictFieldDirEntry {
    /// Numeric field identifier (strictly ascending across the directory).
    pub field_id: u32,
    /// Number of 64B-aligned suffix blocks (`0` for empty fields).
    pub block_count: u32,
    /// Number of documents containing at least one term for this field.
    pub doc_count: u64,
    /// Number of unique terms stored for this field.
    pub term_count: u64,
    /// Sum of `doc_freq` across all unique terms in this field.
    pub sum_doc_freq: u64,
    /// Sum of `total_term_freq` across all unique terms in this field.
    pub sum_total_term_freq: u64,
    /// Section-relative start byte offset of the serialized `fst::Map` (`0` for empty fields).
    pub fst_offset: u64,
    /// Byte length of the serialized `fst::Map` (`0` for empty fields).
    pub fst_len: u64,
    /// Section-relative start byte offset of the `(block_count + 1)` LE `u64` offset table.
    pub block_offsets_offset: u64,
    /// Section-relative start byte offset of the suffix blocks (strictly 64B-aligned).
    pub blocks_offset: u64,
    /// Total byte length of the suffix block region (`0` for empty fields).
    pub blocks_len: u64,
    /// `XXH3-64` digest over `fst_offset .. blocks_offset + blocks_len` (or empty bytes if 0 terms).
    pub field_xxh3_64: u64,
}

impl TermDictFieldDirEntry {
    /// Serializes this entry into its exact 88-byte Little-Endian wire representation.
    #[must_use]
    pub fn to_le_bytes(&self) -> [u8; TERM_DICT_DIR_ENTRY_LEN] {
        let mut out = [0u8; TERM_DICT_DIR_ENTRY_LEN];
        out[0..4].copy_from_slice(&self.field_id.to_le_bytes());
        out[4..8].copy_from_slice(&self.block_count.to_le_bytes());
        out[8..16].copy_from_slice(&self.doc_count.to_le_bytes());
        out[16..24].copy_from_slice(&self.term_count.to_le_bytes());
        out[24..32].copy_from_slice(&self.sum_doc_freq.to_le_bytes());
        out[32..40].copy_from_slice(&self.sum_total_term_freq.to_le_bytes());
        out[40..48].copy_from_slice(&self.fst_offset.to_le_bytes());
        out[48..56].copy_from_slice(&self.fst_len.to_le_bytes());
        out[56..64].copy_from_slice(&self.block_offsets_offset.to_le_bytes());
        out[64..72].copy_from_slice(&self.blocks_offset.to_le_bytes());
        out[72..80].copy_from_slice(&self.blocks_len.to_le_bytes());
        out[80..88].copy_from_slice(&self.field_xxh3_64.to_le_bytes());
        out
    }

    /// Decodes an 88-byte Little-Endian [`TermDictFieldDirEntry`].
    #[must_use]
    pub fn decode(bytes: &[u8; TERM_DICT_DIR_ENTRY_LEN]) -> Self {
        Self {
            field_id: u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
            block_count: u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]),
            doc_count: u64::from_le_bytes([
                bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14],
                bytes[15],
            ]),
            term_count: u64::from_le_bytes([
                bytes[16], bytes[17], bytes[18], bytes[19], bytes[20], bytes[21], bytes[22],
                bytes[23],
            ]),
            sum_doc_freq: u64::from_le_bytes([
                bytes[24], bytes[25], bytes[26], bytes[27], bytes[28], bytes[29], bytes[30],
                bytes[31],
            ]),
            sum_total_term_freq: u64::from_le_bytes([
                bytes[32], bytes[33], bytes[34], bytes[35], bytes[36], bytes[37], bytes[38],
                bytes[39],
            ]),
            fst_offset: u64::from_le_bytes([
                bytes[40], bytes[41], bytes[42], bytes[43], bytes[44], bytes[45], bytes[46],
                bytes[47],
            ]),
            fst_len: u64::from_le_bytes([
                bytes[48], bytes[49], bytes[50], bytes[51], bytes[52], bytes[53], bytes[54],
                bytes[55],
            ]),
            block_offsets_offset: u64::from_le_bytes([
                bytes[56], bytes[57], bytes[58], bytes[59], bytes[60], bytes[61], bytes[62],
                bytes[63],
            ]),
            blocks_offset: u64::from_le_bytes([
                bytes[64], bytes[65], bytes[66], bytes[67], bytes[68], bytes[69], bytes[70],
                bytes[71],
            ]),
            blocks_len: u64::from_le_bytes([
                bytes[72], bytes[73], bytes[74], bytes[75], bytes[76], bytes[77], bytes[78],
                bytes[79],
            ]),
            field_xxh3_64: u64::from_le_bytes([
                bytes[80], bytes[81], bytes[82], bytes[83], bytes[84], bytes[85], bytes[86],
                bytes[87],
            ]),
        }
    }

    /// Returns the per-field corpus statistics recorded in this directory entry.
    #[must_use]
    pub const fn stats(&self) -> FieldTermStats {
        FieldTermStats {
            field_id: self.field_id,
            doc_count: self.doc_count,
            term_count: self.term_count,
            sum_doc_freq: self.sum_doc_freq,
            sum_total_term_freq: self.sum_total_term_freq,
        }
    }

    /// Computes the `XXH3-64` hash over this field's payload span (or `&[]` for empty fields).
    #[must_use]
    pub fn expected_payload_hash_input<'a>(&self, section_bytes: &'a [u8]) -> &'a [u8] {
        if self.block_count == 0 {
            &[]
        } else {
            let start = self.fst_offset as usize;
            let end = (self.blocks_offset + self.blocks_len) as usize;
            &section_bytes[start..end]
        }
    }

    /// Verifies this field's `field_xxh3_64` against `section_bytes`.
    pub fn verify_checksum(&self, section_bytes: &[u8]) -> Result<(), TermDictError> {
        let actual = xxh3_64(self.expected_payload_hash_input(section_bytes));
        if actual != self.field_xxh3_64 {
            return Err(TermDictError::FieldChecksumMismatch {
                field_id: self.field_id,
                expected: self.field_xxh3_64,
                actual,
            });
        }
        Ok(())
    }
}

/// Segment-level corpus statistics for one indexed field in Section 1 (`TERM_DICT_FST`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FieldTermStats {
    /// Numeric field identifier.
    pub field_id: u32,
    /// Number of documents containing at least one term for this field.
    pub doc_count: u64,
    /// Number of unique terms stored for this field.
    pub term_count: u64,
    /// Sum of `doc_freq` across all unique terms in this field.
    pub sum_doc_freq: u64,
    /// Sum of `total_term_freq` across all unique terms in this field.
    pub sum_total_term_freq: u64,
}

impl FieldTermStats {
    /// Converts these statistics into the `.qseg` footer Protobuf [`FieldBm25Stats`].
    #[must_use]
    pub const fn to_field_bm25_stats(&self) -> FieldBm25Stats {
        FieldBm25Stats {
            field_id: self.field_id,
            doc_count: self.doc_count,
            sum_total_term_freq: self.sum_total_term_freq,
            sum_doc_freq: self.sum_doc_freq,
        }
    }
}

impl From<&FieldTermStats> for FieldBm25Stats {
    fn from(stats: &FieldTermStats) -> Self {
        stats.to_field_bm25_stats()
    }
}

impl From<FieldTermStats> for FieldBm25Stats {
    fn from(stats: FieldTermStats) -> Self {
        stats.to_field_bm25_stats()
    }
}

/// BlockTree suffix-block sizing configuration for [`crate::term_dict::TermDictSectionWriter`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TermDictConfig {
    /// Minimum target number of terms per suffix block (default [`DEFAULT_MIN_BLOCK_TERMS`] = `25`).
    pub min_block_terms: usize,
    /// Maximum number of terms per suffix block (default [`DEFAULT_MAX_BLOCK_TERMS`] = `48`).
    pub max_block_terms: usize,
}

impl Default for TermDictConfig {
    fn default() -> Self {
        Self {
            min_block_terms: DEFAULT_MIN_BLOCK_TERMS,
            max_block_terms: DEFAULT_MAX_BLOCK_TERMS,
        }
    }
}

impl TermDictConfig {
    /// Validates `1 <= min_block_terms <= max_block_terms <= u16::MAX as usize`.
    pub fn validate(&self) -> Result<(), TermDictError> {
        if self.min_block_terms == 0
            || self.min_block_terms > self.max_block_terms
            || self.max_block_terms > usize::from(u16::MAX)
        {
            return Err(TermDictError::InvalidBlockConfig {
                min_block_terms: self.min_block_terms,
                max_block_terms: self.max_block_terms,
            });
        }
        Ok(())
    }
}

/// Per-term inverted-index pointers and statistics stored inside suffix blocks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TermMeta {
    /// Number of documents containing this term (`>= 1`).
    pub doc_freq: u32,
    /// Sum of term frequencies across all postings (`doc_freq` when `!has_freqs`).
    pub total_term_freq: u64,
    /// Byte offset of this term's posting list inside Section 2 (`POSTINGS`).
    pub postings_offset: u64,
    /// Byte offset of the 2-level BMW skip-list inside Section 2 (`0` when absent).
    pub skip_offset: u64,
    /// Optional byte length of this term's posting list (`0` when unspecified).
    pub postings_len: u32,
    /// Number of posting blocks (`>= 1` when specified, defaults to `doc_freq.div_ceil(128)`).
    pub block_count: u32,
    /// Posting container mode (`CONTAINER_MODE_POSTINGS` = `0`, `CONTAINER_MODE_DENSE_BITSET` = `1`).
    pub container_mode: u8,
    /// Bitfield of [`TERM_FLAG_HAS_FREQS`], [`TERM_FLAG_HAS_POSITIONS`], [`TERM_FLAG_HAS_OFFSETS`].
    pub flags: u8,
    /// Section 3 position-delta stream offset (encoded only when `has_positions()`).
    pub pos_offset: u64,
    /// Section 3 position-delta stream byte length (encoded only when `has_positions()`).
    pub pos_len: u32,
    /// Section 3 UTF-16 `start_delta` stream offset (encoded only when `has_offsets()`).
    pub start_offsets_offset: u64,
    /// Section 3 UTF-16 `start_delta` stream byte length (encoded only when `has_offsets()`).
    pub start_offsets_len: u32,
    /// Section 3 UTF-16 `span_len` stream offset (encoded only when `has_offsets()`).
    pub len_offsets_offset: u64,
    /// Section 3 UTF-16 `span_len` stream byte length (encoded only when `has_offsets()`).
    pub len_offsets_len: u32,
}

impl TermMeta {
    /// Returns `true` when per-document term frequencies are indexed for this term.
    #[must_use]
    #[inline]
    pub const fn has_freqs(&self) -> bool {
        (self.flags & TERM_FLAG_HAS_FREQS) != 0
    }

    /// Returns `true` when token positions are stored in Section 3.
    #[must_use]
    #[inline]
    pub const fn has_positions(&self) -> bool {
        (self.flags & TERM_FLAG_HAS_POSITIONS) != 0
    }

    /// Returns `true` when UTF-16 highlight offsets are stored in Section 3.
    #[must_use]
    #[inline]
    pub const fn has_offsets(&self) -> bool {
        (self.flags & TERM_FLAG_HAS_OFFSETS) != 0
    }

    /// Attaches an explicit posting byte length to this term metadata.
    #[must_use]
    #[inline]
    pub const fn with_postings_len(mut self, postings_len: u32) -> Self {
        self.postings_len = postings_len;
        self
    }

    /// Attaches an explicit Section 2 posting block count to this term metadata.
    #[must_use]
    #[inline]
    pub const fn with_block_count(mut self, block_count: u32) -> Self {
        self.block_count = block_count;
        self
    }

    /// Attaches Section 3 [`TermPositionsMeta`] pointers, converting stream lengths strictly to `u32`.
    pub fn with_positions_meta(mut self, pos: &TermPositionsMeta) -> Result<Self, TermDictError> {
        if pos.has_positions() {
            self.flags |= TERM_FLAG_HAS_POSITIONS;
            self.pos_offset = pos.pos_offset;
            self.pos_len =
                u32::try_from(pos.pos_len).map_err(|_| TermDictError::InvalidTermMeta {
                    reason: "pos_len exceeds u32::MAX",
                })?;
        } else {
            self.flags &= !(TERM_FLAG_HAS_POSITIONS | TERM_FLAG_HAS_OFFSETS);
            self.pos_offset = 0;
            self.pos_len = 0;
        }

        if pos.has_offsets() {
            self.flags |= TERM_FLAG_HAS_POSITIONS | TERM_FLAG_HAS_OFFSETS;
            self.start_offsets_offset = pos.start_offsets_offset;
            self.start_offsets_len = u32::try_from(pos.start_offsets_len).map_err(|_| {
                TermDictError::InvalidTermMeta {
                    reason: "start_offsets_len exceeds u32::MAX",
                }
            })?;
            self.len_offsets_offset = pos.len_offsets_offset;
            self.len_offsets_len =
                u32::try_from(pos.len_offsets_len).map_err(|_| TermDictError::InvalidTermMeta {
                    reason: "len_offsets_len exceeds u32::MAX",
                })?;
        } else {
            self.flags &= !TERM_FLAG_HAS_OFFSETS;
            self.start_offsets_offset = 0;
            self.start_offsets_len = 0;
            self.len_offsets_offset = 0;
            self.len_offsets_len = 0;
        }

        self.validate()?;
        Ok(self)
    }

    /// Reconstructs [`TermPostingMeta`] for opening a `PostingsCursor` in Section 2.
    #[must_use]
    pub const fn to_term_posting_meta(&self) -> TermPostingMeta {
        TermPostingMeta {
            posting_offset: self.postings_offset,
            skip_offset: self.skip_offset,
            doc_freq: self.doc_freq,
            total_term_freq: self.total_term_freq,
            has_freqs: self.has_freqs(),
            container_mode: self.container_mode,
        }
    }

    /// Reconstructs [`TermPositionsMeta`] for opening a `PositionsReader` in Section 3.
    #[must_use]
    pub const fn to_term_positions_meta(&self) -> TermPositionsMeta {
        let index_options = if self.has_offsets() {
            IndexOptions::Offsets
        } else if self.has_positions() {
            IndexOptions::Positions
        } else if self.has_freqs() {
            IndexOptions::Freqs
        } else {
            IndexOptions::Docs
        };

        TermPositionsMeta {
            index_options,
            total_term_freq: self.total_term_freq,
            pos_offset: self.pos_offset,
            pos_len: self.pos_len as u64,
            start_offsets_offset: self.start_offsets_offset,
            start_offsets_len: self.start_offsets_len as u64,
            len_offsets_offset: self.len_offsets_offset,
            len_offsets_len: self.len_offsets_len as u64,
        }
    }

    /// Validates invariants required before encoding or after decoding [`TermMeta`].
    pub fn validate(&self) -> Result<(), TermDictError> {
        if self.doc_freq == 0 {
            return Err(TermDictError::InvalidTermMeta {
                reason: "doc_freq must be >= 1",
            });
        }
        if self.total_term_freq < u64::from(self.doc_freq) {
            return Err(TermDictError::InvalidTermMeta {
                reason: "total_term_freq must be >= doc_freq",
            });
        }
        if !self.has_freqs() && self.total_term_freq != u64::from(self.doc_freq) {
            return Err(TermDictError::InvalidTermMeta {
                reason: "total_term_freq must equal doc_freq when has_freqs is false",
            });
        }
        if self.container_mode != CONTAINER_MODE_POSTINGS
            && self.container_mode != CONTAINER_MODE_DENSE_BITSET
            && self.container_mode != CONTAINER_MODE_SPARSE_WEIGHT_1B
            && self.container_mode != CONTAINER_MODE_SPARSE_WEIGHT_2B
        {
            return Err(TermDictError::InvalidContainerMode {
                mode: self.container_mode,
            });
        }
        if (self.flags & !KNOWN_TERM_FLAGS_MASK) != 0 {
            return Err(TermDictError::InvalidTermFlags { flags: self.flags });
        }
        if self.has_offsets() && !self.has_positions() {
            return Err(TermDictError::InvalidTermMeta {
                reason: "has_offsets requires has_positions",
            });
        }
        if !self.has_positions() && (self.pos_offset != 0 || self.pos_len != 0) {
            return Err(TermDictError::InvalidTermMeta {
                reason: "position fields must be zero when has_positions is false",
            });
        }
        if !self.has_offsets()
            && (self.start_offsets_offset != 0
                || self.start_offsets_len != 0
                || self.len_offsets_offset != 0
                || self.len_offsets_len != 0)
        {
            return Err(TermDictError::InvalidTermMeta {
                reason: "offset fields must be zero when has_offsets is false",
            });
        }
        Ok(())
    }
}

impl From<&TermPostingMeta> for TermMeta {
    fn from(meta: &TermPostingMeta) -> Self {
        let flags = if meta.has_freqs {
            TERM_FLAG_HAS_FREQS
        } else {
            0
        };
        Self {
            doc_freq: meta.doc_freq,
            total_term_freq: meta.total_term_freq,
            postings_offset: meta.posting_offset,
            skip_offset: meta.skip_offset,
            postings_len: 0,
            block_count: meta.total_block_count() as u32,
            container_mode: meta.container_mode,
            flags,
            pos_offset: 0,
            pos_len: 0,
            start_offsets_offset: 0,
            start_offsets_len: 0,
            len_offsets_offset: 0,
            len_offsets_len: 0,
        }
    }
}

impl From<TermPostingMeta> for TermMeta {
    fn from(meta: TermPostingMeta) -> Self {
        Self::from(&meta)
    }
}

/// Encodes a validated [`TermMeta`] compactly into `out` using unsigned LEB128 varints.
///
/// Positionless terms emit zero bytes for position/offset pointers.
pub(crate) fn encode_term_meta(meta: &TermMeta, out: &mut Vec<u8>) {
    let mut tag = meta.flags;
    if meta.container_mode == CONTAINER_MODE_DENSE_BITSET {
        tag |= META_TAG_DENSE_BITSET;
    } else if meta.container_mode == CONTAINER_MODE_SPARSE_WEIGHT_1B {
        // SPARSE_WEIGHT terms never carry positions/offsets; reuse the otherwise-invalid
        // (has_offsets && !has_positions) tag combination with zero wire overhead.
        tag |= META_TAG_DENSE_BITSET | META_TAG_HAS_OFFSETS;
    } else if meta.container_mode == CONTAINER_MODE_SPARSE_WEIGHT_2B {
        tag |= META_TAG_HAS_OFFSETS;
    }
    if meta.skip_offset != 0 {
        tag |= META_TAG_HAS_SKIP;
    }
    if meta.postings_len != 0 {
        tag |= META_TAG_HAS_POSTINGS_LEN;
    }
    if meta.block_count == 1 {
        tag |= META_TAG_SINGLE_BLOCK;
    }
    let ttf_eq_df = meta.total_term_freq == u64::from(meta.doc_freq);
    if ttf_eq_df {
        tag |= META_TAG_TTF_EQ_DF;
    }

    out.push(tag);
    encode_varint_u32(meta.doc_freq, out);
    if !ttf_eq_df {
        encode_varint_u64(meta.total_term_freq - u64::from(meta.doc_freq), out);
    }
    encode_varint_u64(meta.postings_offset, out);
    if meta.skip_offset != 0 {
        encode_varint_u64(meta.skip_offset, out);
    }
    if meta.postings_len != 0 {
        encode_varint_u32(meta.postings_len, out);
    }
    if meta.block_count != 1 {
        encode_varint_u32(meta.block_count, out);
    }
    if meta.has_positions() {
        encode_varint_u64(meta.pos_offset, out);
        encode_varint_u32(meta.pos_len, out);
    }
    if meta.has_offsets() {
        encode_varint_u64(meta.start_offsets_offset, out);
        encode_varint_u32(meta.start_offsets_len, out);
        encode_varint_u64(meta.len_offsets_offset, out);
        encode_varint_u32(meta.len_offsets_len, out);
    }
}

/// Decodes a [`TermMeta`] from the start of `input`, returning `(meta, bytes_consumed)`.
pub(crate) fn decode_term_meta(input: &[u8]) -> Result<(TermMeta, usize), TermDictError> {
    let Some(&tag) = input.first() else {
        return Err(TermDictError::TruncatedBlock {
            reason: "missing term metadata tag byte",
        });
    };
    let mut pos = 1usize;

    let mut flags = tag & KNOWN_TERM_FLAGS_MASK;
    let has_positions = (tag & META_TAG_HAS_POSITIONS) != 0;
    let raw_has_offsets = (tag & META_TAG_HAS_OFFSETS) != 0;
    let (container_mode, has_offsets) = if raw_has_offsets && !has_positions {
        // Clear the reused tag bit so callers observe has_offsets == false.
        flags &= !META_TAG_HAS_OFFSETS;
        let mode = if (tag & META_TAG_DENSE_BITSET) != 0 {
            CONTAINER_MODE_SPARSE_WEIGHT_1B
        } else {
            CONTAINER_MODE_SPARSE_WEIGHT_2B
        };
        (mode, false)
    } else {
        let mode = if (tag & META_TAG_DENSE_BITSET) != 0 {
            CONTAINER_MODE_DENSE_BITSET
        } else {
            CONTAINER_MODE_POSTINGS
        };
        (mode, raw_has_offsets)
    };

    let (doc_freq, used) = decode_varint_u32(&input[pos..])?;
    pos += used;

    let total_term_freq = if (tag & META_TAG_TTF_EQ_DF) != 0 {
        u64::from(doc_freq)
    } else {
        let (extra, used) = decode_varint_u64(&input[pos..])?;
        pos += used;
        u64::from(doc_freq)
            .checked_add(extra)
            .ok_or(TermDictError::CorruptBlock {
                reason: "total_term_freq overflowed u64",
            })?
    };

    let (postings_offset, used) = decode_varint_u64(&input[pos..])?;
    pos += used;

    let skip_offset = if (tag & META_TAG_HAS_SKIP) != 0 {
        let (v, used) = decode_varint_u64(&input[pos..])?;
        pos += used;
        v
    } else {
        0
    };

    let postings_len = if (tag & META_TAG_HAS_POSTINGS_LEN) != 0 {
        let (v, used) = decode_varint_u32(&input[pos..])?;
        pos += used;
        v
    } else {
        0
    };

    let block_count = if (tag & META_TAG_SINGLE_BLOCK) != 0 {
        1
    } else {
        let (v, used) = decode_varint_u32(&input[pos..])?;
        pos += used;
        v
    };

    let (pos_offset, pos_len) = if has_positions {
        let (off, u1) = decode_varint_u64(&input[pos..])?;
        pos += u1;
        let (len, u2) = decode_varint_u32(&input[pos..])?;
        pos += u2;
        (off, len)
    } else {
        (0, 0)
    };

    let (start_offsets_offset, start_offsets_len, len_offsets_offset, len_offsets_len) =
        if has_offsets {
            let (s_off, u1) = decode_varint_u64(&input[pos..])?;
            pos += u1;
            let (s_len, u2) = decode_varint_u32(&input[pos..])?;
            pos += u2;
            let (l_off, u3) = decode_varint_u64(&input[pos..])?;
            pos += u3;
            let (l_len, u4) = decode_varint_u32(&input[pos..])?;
            pos += u4;
            (s_off, s_len, l_off, l_len)
        } else {
            (0, 0, 0, 0)
        };

    let meta = TermMeta {
        doc_freq,
        total_term_freq,
        postings_offset,
        skip_offset,
        postings_len,
        block_count,
        container_mode,
        flags,
        pos_offset,
        pos_len,
        start_offsets_offset,
        start_offsets_len,
        len_offsets_offset,
        len_offsets_len,
    };
    meta.validate()?;
    Ok((meta, pos))
}

/// Skips over an encoded [`TermMeta`] without constructing it, returning bytes consumed.
#[inline]
pub(crate) fn skip_term_meta(input: &[u8]) -> Result<usize, TermDictError> {
    let Some(&tag) = input.first() else {
        return Err(TermDictError::TruncatedBlock {
            reason: "missing term metadata tag byte",
        });
    };
    let mut pos = 1usize;

    let has_positions = (tag & META_TAG_HAS_POSITIONS) != 0;
    let raw_has_offsets = (tag & META_TAG_HAS_OFFSETS) != 0;
    // (has_offsets && !has_positions) encodes SPARSE_WEIGHT_1B/2B container modes (no offsets).
    let has_offsets = raw_has_offsets && has_positions;

    let mut varint_count = 2usize; // doc_freq + postings_offset
    if (tag & META_TAG_TTF_EQ_DF) == 0 {
        varint_count += 1;
    }
    if (tag & META_TAG_HAS_SKIP) != 0 {
        varint_count += 1;
    }
    if (tag & META_TAG_HAS_POSTINGS_LEN) != 0 {
        varint_count += 1;
    }
    if (tag & META_TAG_SINGLE_BLOCK) == 0 {
        varint_count += 1;
    }
    if has_positions {
        varint_count += 2;
    }
    if has_offsets {
        varint_count += 4;
    }

    for _ in 0..varint_count {
        pos += skip_varint(&input[pos..])?;
    }
    Ok(pos)
}

#[inline]
fn skip_varint(input: &[u8]) -> Result<usize, TermDictError> {
    for (idx, &byte) in input.iter().take(10).enumerate() {
        if (byte & 0x80) == 0 {
            return Ok(idx + 1);
        }
    }
    if input.len() < 10 {
        Err(TermDictError::TruncatedBlock {
            reason: "unexpected EOF skipping varint in term metadata",
        })
    } else {
        Err(TermDictError::CorruptBlock {
            reason: "varint exceeded 10 bytes while skipping term metadata",
        })
    }
}

/// Validates the Section 1 header, directory ordering, 64B block alignment, and non-overlapping spans.
pub(crate) fn validate_directory(
    header: &TermDictHeader,
    directory: &[TermDictFieldDirEntry],
    section_len: usize,
) -> Result<(), TermDictError> {
    let field_count = header.field_count as usize;
    if directory.len() != field_count {
        return Err(TermDictError::InvalidDirectory {
            reason: "directory length disagrees with header field_count",
        });
    }

    let dir_bytes = (field_count as u64)
        .checked_mul(TERM_DICT_DIR_ENTRY_LEN as u64)
        .ok_or(TermDictError::InvalidDirectory {
            reason: "directory byte size overflowed u64",
        })?;
    let dir_end =
        header
            .dir_offset
            .checked_add(dir_bytes)
            .ok_or(TermDictError::InvalidDirectory {
                reason: "directory end offset overflowed u64",
            })?;
    if dir_end > section_len as u64 {
        return Err(TermDictError::SectionTooShort {
            actual_len: section_len,
            min_len: usize::try_from(dir_end).unwrap_or(usize::MAX),
        });
    }

    let mut prev_field_id: Option<u32> = None;
    let mut spans: Vec<(u64, u64)> = Vec::new();
    let align = TERM_DICT_BLOCK_ALIGN as u64;

    for entry in directory {
        if let Some(prev) = prev_field_id
            && entry.field_id <= prev
        {
            return Err(TermDictError::InvalidDirectory {
                reason: "directory field_id entries must be strictly ascending",
            });
        }
        prev_field_id = Some(entry.field_id);

        if entry.block_count == 0 {
            if entry.term_count != 0
                || entry.sum_doc_freq != 0
                || entry.sum_total_term_freq != 0
                || entry.fst_offset != 0
                || entry.fst_len != 0
                || entry.block_offsets_offset != 0
                || entry.blocks_offset != 0
                || entry.blocks_len != 0
            {
                return Err(TermDictError::InvalidDirectory {
                    reason: "empty field must have zero counts, offsets, and lengths",
                });
            }
            continue;
        }

        if entry.term_count == 0 {
            return Err(TermDictError::InvalidDirectory {
                reason: "non-empty field block_count must have term_count > 0",
            });
        }
        if entry.fst_offset < dir_end || entry.fst_len == 0 {
            return Err(TermDictError::InvalidDirectory {
                reason: "field fst_offset must follow directory and fst_len must be > 0",
            });
        }
        let fst_end =
            entry
                .fst_offset
                .checked_add(entry.fst_len)
                .ok_or(TermDictError::InvalidDirectory {
                    reason: "field fst_end overflowed u64",
                })?;

        if entry.block_offsets_offset < fst_end || !entry.block_offsets_offset.is_multiple_of(8) {
            return Err(TermDictError::InvalidDirectory {
                reason: "field block_offsets_offset must follow FST and be 8B-aligned",
            });
        }
        let offsets_entries = u64::from(entry.block_count) + 1;
        let offsets_len =
            offsets_entries
                .checked_mul(8)
                .ok_or(TermDictError::InvalidDirectory {
                    reason: "field block_offsets byte length overflowed u64",
                })?;
        let offsets_end = entry.block_offsets_offset.checked_add(offsets_len).ok_or(
            TermDictError::InvalidDirectory {
                reason: "field block_offsets end overflowed u64",
            },
        )?;

        if !entry.blocks_offset.is_multiple_of(align) {
            return Err(TermDictError::UnalignedBlocksOffset {
                field_id: entry.field_id,
                blocks_offset: entry.blocks_offset,
            });
        }
        if entry.blocks_offset < offsets_end || entry.blocks_len == 0 {
            return Err(TermDictError::InvalidDirectory {
                reason: "field blocks_offset must follow block_offsets and blocks_len must be > 0",
            });
        }
        let blocks_end = entry.blocks_offset.checked_add(entry.blocks_len).ok_or(
            TermDictError::InvalidDirectory {
                reason: "field blocks_end overflowed u64",
            },
        )?;
        if blocks_end > section_len as u64 {
            return Err(TermDictError::InvalidDirectory {
                reason: "field payload extends beyond section bounds",
            });
        }

        spans.push((entry.fst_offset, blocks_end));
    }

    spans.sort_unstable();
    for pair in spans.windows(2) {
        if pair[0].1 > pair[1].0 {
            return Err(TermDictError::InvalidDirectory {
                reason: "field payload spans overlap inside Section 1",
            });
        }
    }

    Ok(())
}

/// Errors produced by Section 1 (`TERM_DICT_FST`) building, opening, querying, or verification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TermDictError {
    /// Terms were not passed in strictly ascending lexicographical byte order.
    UnsortedOrDuplicateTerm,
    /// BlockTree `min_block_terms`/`max_block_terms` configuration was invalid.
    InvalidBlockConfig {
        /// Configured minimum terms per block.
        min_block_terms: usize,
        /// Configured maximum terms per block.
        max_block_terms: usize,
    },
    /// Attempted to register the same `field_id` more than once in a section writer.
    DuplicateField {
        /// Duplicate field identifier.
        field_id: u32,
    },
    /// Caller or wire bytes supplied invalid [`TermMeta`] fields.
    InvalidTermMeta {
        /// Short diagnostic description.
        reason: &'static str,
    },
    /// Unrecognized posting container mode.
    InvalidContainerMode {
        /// Observed container mode byte.
        mode: u8,
    },
    /// Unknown flag bits set in [`TermMeta::flags`].
    InvalidTermFlags {
        /// Observed flags byte.
        flags: u8,
    },
    /// Checked arithmetic overflowed while constructing Section 1.
    LayoutOverflow {
        /// Short diagnostic description.
        reason: &'static str,
    },
    /// `.qseg` bundle did not contain Section 1 (`TERM_DICT_FST`).
    MissingTermDictSection,
    /// Section buffer was shorter than the required header or directory length.
    SectionTooShort {
        /// Actual byte length observed.
        actual_len: usize,
        /// Minimum byte length required.
        min_len: usize,
    },
    /// Section header magic did not match [`TERM_DICT_MAGIC`].
    BadMagic {
        /// Observed 4-byte magic.
        found: [u8; 4],
    },
    /// Section format version is unsupported.
    UnsupportedVersion {
        /// Observed version value.
        version: u16,
    },
    /// Castagnoli CRC32C over header bytes `0..24` did not match `header_crc32`.
    HeaderCrcMismatch {
        /// Stored checksum.
        expected: u32,
        /// Recomputed checksum.
        actual: u32,
    },
    /// A reserved header field contained non-zero bits.
    NonZeroReserved {
        /// Name of the offending field.
        field: &'static str,
        /// Non-zero value observed.
        value: u32,
    },
    /// Field directory table failed structural or bounds validation.
    InvalidDirectory {
        /// Short diagnostic description.
        reason: &'static str,
    },
    /// A field's `blocks_offset` was not 64B-aligned relative to Section 1 start.
    UnalignedBlocksOffset {
        /// Offending field identifier.
        field_id: u32,
        /// Misaligned offset observed.
        blocks_offset: u64,
    },
    /// A field's `XXH3-64` payload checksum failed verification.
    FieldChecksumMismatch {
        /// Offending field identifier.
        field_id: u32,
        /// Stored checksum.
        expected: u64,
        /// Recomputed checksum.
        actual: u64,
    },
    /// The embedded `fst::Map` failed parsing, traversal bounds checks, or CRC verification.
    CorruptFst {
        /// Short diagnostic description.
        reason: &'static str,
    },
    /// The field's `block_offsets` table was malformed or violated 64B block alignment.
    CorruptBlockOffsets {
        /// Short diagnostic description.
        reason: &'static str,
    },
    /// A suffix block failed structural or monotonicity validation.
    CorruptBlock {
        /// Short diagnostic description.
        reason: &'static str,
    },
    /// A suffix block ended unexpectedly before all encoded entries were read.
    TruncatedBlock {
        /// Short diagnostic description.
        reason: &'static str,
    },
    /// Underlying varint decoding error.
    Varint(VarintError),
    /// Disk I/O error while streaming Section 1 to temporary files.
    Io {
        /// Underlying OS error description.
        reason: String,
    },
}

impl fmt::Display for TermDictError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsortedOrDuplicateTerm => {
                f.write_str("term dictionary entries must be unique and strictly ascending")
            }
            Self::InvalidBlockConfig {
                min_block_terms,
                max_block_terms,
            } => write!(
                f,
                "invalid BlockTree config: min={min_block_terms}, max={max_block_terms}"
            ),
            Self::DuplicateField { field_id } => {
                write!(f, "duplicate field_id {field_id} in TERM_DICT_FST section")
            }
            Self::InvalidTermMeta { reason } => write!(f, "invalid TermMeta: {reason}"),
            Self::InvalidContainerMode { mode } => {
                write!(f, "invalid posting container_mode {mode}")
            }
            Self::InvalidTermFlags { flags } => {
                write!(f, "invalid TermMeta flags byte {flags:#04x}")
            }
            Self::LayoutOverflow { reason } => write!(f, "term dict layout overflow: {reason}"),
            Self::MissingTermDictSection => {
                f.write_str(".qseg bundle is missing Section 1 (TERM_DICT_FST)")
            }
            Self::SectionTooShort {
                actual_len,
                min_len,
            } => write!(
                f,
                "TERM_DICT_FST section too short: {actual_len} bytes (minimum {min_len})"
            ),
            Self::BadMagic { found } => {
                write!(f, "invalid TERM_DICT_FST header magic {found:02x?}")
            }
            Self::UnsupportedVersion { version } => {
                write!(f, "unsupported TERM_DICT_FST format version {version}")
            }
            Self::HeaderCrcMismatch { expected, actual } => write!(
                f,
                "TERM_DICT_FST header CRC32C mismatch: stored {expected:#010x}, computed {actual:#010x}"
            ),
            Self::NonZeroReserved { field, value } => write!(
                f,
                "TERM_DICT_FST reserved field '{field}' must be zero, found {value:#x}"
            ),
            Self::InvalidDirectory { reason } => {
                write!(f, "invalid TERM_DICT_FST directory: {reason}")
            }
            Self::UnalignedBlocksOffset {
                field_id,
                blocks_offset,
            } => write!(
                f,
                "field {field_id} blocks_offset {blocks_offset} is not 64B-aligned"
            ),
            Self::FieldChecksumMismatch {
                field_id,
                expected,
                actual,
            } => write!(
                f,
                "field {field_id} XXH3-64 mismatch: stored {expected:#018x}, computed {actual:#018x}"
            ),
            Self::CorruptFst { reason } => write!(f, "corrupt term dict FST: {reason}"),
            Self::CorruptBlockOffsets { reason } => {
                write!(f, "corrupt term dict block_offsets: {reason}")
            }
            Self::CorruptBlock { reason } => write!(f, "corrupt term dict suffix block: {reason}"),
            Self::TruncatedBlock { reason } => {
                write!(f, "truncated term dict suffix block: {reason}")
            }
            Self::Varint(err) => write!(f, "varint error: {err}"),
            Self::Io { reason } => write!(f, "term dict I/O error: {reason}"),
        }
    }
}

impl Error for TermDictError {}

impl From<VarintError> for TermDictError {
    fn from(err: VarintError) -> Self {
        Self::Varint(err)
    }
}

impl From<TermDictError> for QuorixError {
    fn from(err: TermDictError) -> Self {
        match err {
            TermDictError::UnsortedOrDuplicateTerm
            | TermDictError::InvalidBlockConfig { .. }
            | TermDictError::DuplicateField { .. }
            | TermDictError::InvalidTermMeta { .. }
            | TermDictError::InvalidContainerMode { .. }
            | TermDictError::InvalidTermFlags { .. }
            | TermDictError::LayoutOverflow { .. }
            | TermDictError::MissingTermDictSection => Self::IllegalArgument {
                reason: err.to_string(),
            },
            TermDictError::Varint(e) => Self::from(e),
            TermDictError::Io { reason } => Self::Io {
                reason,
                caused_by: None,
            },
            other => Self::StorageCorruption {
                reason: other.to_string(),
                caused_by: None,
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn header_and_dir_entry_roundtrip_and_crc_checks() {
        let header = TermDictHeader::new(3, TERM_DICT_HEADER_LEN as u64);
        let raw = header.to_le_bytes();
        let decoded = TermDictHeader::decode(&raw).expect("decode valid header");
        assert_eq!(decoded, header);

        let mut bad_magic = raw;
        bad_magic[0] = b'X';
        assert!(matches!(
            TermDictHeader::decode(&bad_magic),
            Err(TermDictError::BadMagic { .. })
        ));

        let mut bad_ver = raw;
        bad_ver[4..6].copy_from_slice(&2_u16.to_le_bytes());
        assert!(matches!(
            TermDictHeader::decode(&bad_ver),
            Err(TermDictError::UnsupportedVersion { version: 2 })
        ));

        let mut bad_crc = raw;
        bad_crc[8] ^= 0x01;
        assert!(matches!(
            TermDictHeader::decode(&bad_crc),
            Err(TermDictError::HeaderCrcMismatch { .. })
        ));

        let entry = TermDictFieldDirEntry {
            field_id: 7,
            block_count: 12,
            doc_count: 500,
            term_count: 420,
            sum_doc_freq: 1_234,
            sum_total_term_freq: 2_345,
            fst_offset: 120,
            fst_len: 96,
            block_offsets_offset: 216,
            blocks_offset: 320,
            blocks_len: 1_024,
            field_xxh3_64: 0x1234_5678_9ABC_DEF0,
        };
        assert_eq!(TermDictFieldDirEntry::decode(&entry.to_le_bytes()), entry);
        assert_eq!(
            entry.stats().to_field_bm25_stats(),
            FieldBm25Stats {
                field_id: 7,
                doc_count: 500,
                sum_total_term_freq: 2_345,
                sum_doc_freq: 1_234,
            }
        );
    }

    #[test]
    fn term_meta_varint_roundtrip_and_zero_overhead_without_positions() {
        let bare = TermMeta {
            doc_freq: 1,
            total_term_freq: 1,
            postings_offset: 64,
            skip_offset: 0,
            postings_len: 0,
            block_count: 1,
            container_mode: CONTAINER_MODE_POSTINGS,
            flags: 0,
            pos_offset: 0,
            pos_len: 0,
            start_offsets_offset: 0,
            start_offsets_len: 0,
            len_offsets_offset: 0,
            len_offsets_len: 0,
        };
        let mut bare_buf = Vec::new();
        encode_term_meta(&bare, &mut bare_buf);
        // 1B tag + 1B df(1) + 1B postings_offset(64) = 3 bytes total!
        assert_eq!(bare_buf.len(), 3);
        assert_eq!(skip_term_meta(&bare_buf).expect("skip bare"), 3);
        assert_eq!(decode_term_meta(&bare_buf).expect("decode bare"), (bare, 3));

        let with_freqs = TermMeta {
            doc_freq: 200,
            total_term_freq: 450,
            postings_offset: 4096,
            skip_offset: 5120,
            postings_len: 1024,
            block_count: 2,
            container_mode: CONTAINER_MODE_DENSE_BITSET,
            flags: TERM_FLAG_HAS_FREQS,
            pos_offset: 0,
            pos_len: 0,
            start_offsets_offset: 0,
            start_offsets_len: 0,
            len_offsets_offset: 0,
            len_offsets_len: 0,
        };
        let mut freq_buf = Vec::new();
        encode_term_meta(&with_freqs, &mut freq_buf);
        assert_eq!(
            decode_term_meta(&freq_buf).expect("decode freqs"),
            (with_freqs, freq_buf.len())
        );
        assert_eq!(
            skip_term_meta(&freq_buf).expect("skip freqs"),
            freq_buf.len()
        );

        let with_pos = TermMeta {
            flags: TERM_FLAG_HAS_FREQS | TERM_FLAG_HAS_POSITIONS,
            pos_offset: 128,
            pos_len: 300,
            ..with_freqs
        };
        let mut pos_buf = Vec::new();
        encode_term_meta(&with_pos, &mut pos_buf);
        assert!(pos_buf.len() > freq_buf.len());
        assert_eq!(
            decode_term_meta(&pos_buf).expect("decode pos"),
            (with_pos, pos_buf.len())
        );
        assert_eq!(skip_term_meta(&pos_buf).expect("skip pos"), pos_buf.len());

        let with_offsets = TermMeta {
            flags: TERM_FLAG_HAS_FREQS | TERM_FLAG_HAS_POSITIONS | TERM_FLAG_HAS_OFFSETS,
            start_offsets_offset: 500,
            start_offsets_len: 210,
            len_offsets_offset: 710,
            len_offsets_len: 190,
            ..with_pos
        };
        let mut off_buf = Vec::new();
        encode_term_meta(&with_offsets, &mut off_buf);
        assert!(off_buf.len() > pos_buf.len());
        assert_eq!(
            decode_term_meta(&off_buf).expect("decode offsets"),
            (with_offsets, off_buf.len())
        );
        assert_eq!(
            skip_term_meta(&off_buf).expect("skip offsets"),
            off_buf.len()
        );

        let invalid_offsets = TermMeta {
            flags: TERM_FLAG_HAS_FREQS | TERM_FLAG_HAS_OFFSETS,
            ..bare
        };
        assert!(matches!(
            invalid_offsets.validate(),
            Err(TermDictError::InvalidTermMeta { .. })
        ));
    }
}
