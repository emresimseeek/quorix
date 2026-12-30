//! On-disk Section 4 (`DOC_VALUES`) wire layout, compile-time assertions, and error types
//!.
//!
//! All multi-byte integers are strictly Little-Endian with zero implicit padding and zero `unsafe`
//! code. Every column payload and every 4096-doc block starts at a 64-byte boundary relative to
//! Section 4 start, so both optional 512-byte `BITMAP` presence masks and `RAW_64B` / `GCD_FOR_BP`
//! / `TABLE_DICT` payloads stay 64B-aligned for AVX-512 / NEON SIMD evaluation.
//!
//! The container directory reserves [`ColumnKind::SortedKeyword`] (`10`) so sorted
//! keyword Doc Values plugs into the same `QDV1` Section 4 container without format breakage.

use std::error::Error;
use std::fmt;
use std::mem::{align_of, offset_of, size_of};

use quorix_common::QuorixError;
use quorix_storage::crc32c;

use crate::doc_values::presence::PresenceKind;
use crate::postings::{Bp128Error, MAX_BIT_WIDTH, encoded_bytes};
use crate::qseg::MAX_QSEG_DOC_COUNT;

/// Number of documents per columnar Doc Values block (`4 * 1024-doc` micro-batches).
pub const DOC_VALUES_BLOCK_DOCS: usize = 4096;

/// Hardware cache-line alignment (bytes) for Section 4 column data, blocks, bitmaps, and `RAW_64B`.
pub const DOC_VALUES_ALIGN: usize = 64;

/// 4-byte magic identifier at the start of Section 4 (`DOC_VALUES`).
pub const DOC_VALUES_MAGIC: [u8; 4] = *b"QDV1";

/// Current wire format version for Section 4 (`DOC_VALUES`).
pub const DOC_VALUES_FORMAT_VERSION: u16 = 1;

/// Fixed byte length of [`DocValuesSectionHeader`] (`32 B`, 8B-aligned).
pub const DOC_VALUES_HEADER_LEN: usize = 32;

/// Fixed byte length of [`FieldColumnDirEntry`] (`40 B`, 8B-aligned).
pub const FIELD_COLUMN_DIR_ENTRY_LEN: usize = 40;

/// Fixed byte length of [`NumericBlockHeader`] (`64 B`, preserving 64B payload alignment).
pub const NUMERIC_BLOCK_HEADER_LEN: usize = 64;

/// Fixed byte length of [`MultiValuedBlockHeader`] (`64 B`, preserving 64B payload alignment).
pub const MULTI_VALUED_BLOCK_HEADER_LEN: usize = 64;

/// Number of `u64` words in a per-4096-doc presence bitmap (`4096 / 64`).
pub const PRESENCE_BITMAP_WORDS: usize = 64;

/// Exact byte length of a per-4096-doc presence bitmap (`64 * 8 = 512 B`).
pub const PRESENCE_BITMAP_BYTES: usize = 512;

/// Maximum number of distinct values eligible for `TABLE_DICT` encoding (`1..=6` bit ordinals).
pub const TABLE_DICT_MAX_LEN: usize = 64;

/// Number of 128-doc `SIMD-BP128` chunks in a full 4096-doc/value block (`4096 / 128`).
pub const BP128_CHUNKS_PER_BLOCK: usize = 32;

/// Number of 1024-doc micro-batches inside a 4096-doc block (`4096 / 1024`).
pub const SUB_BATCHES_PER_BLOCK: usize = 4;

/// Byte length of the CRC32C-covered prefix of [`DocValuesSectionHeader`] (`[0..24]`).
const HEADER_CRC_PREFIX_LEN: usize = 24;

const _: () = {
    assert!(DOC_VALUES_BLOCK_DOCS == 4096);
    assert!(DOC_VALUES_ALIGN == 64);
    assert!(DOC_VALUES_HEADER_LEN == 32);
    assert!(FIELD_COLUMN_DIR_ENTRY_LEN == 40);
    assert!(NUMERIC_BLOCK_HEADER_LEN == 64);
    assert!(MULTI_VALUED_BLOCK_HEADER_LEN == 64);
    assert!(PRESENCE_BITMAP_WORDS * 8 == PRESENCE_BITMAP_BYTES);
    assert!(PRESENCE_BITMAP_BYTES.is_multiple_of(DOC_VALUES_ALIGN));
    assert!(BP128_CHUNKS_PER_BLOCK * 128 == DOC_VALUES_BLOCK_DOCS);

    assert!(size_of::<DocValuesSectionHeader>() == DOC_VALUES_HEADER_LEN);
    assert!(align_of::<DocValuesSectionHeader>() == 8);
    assert!(offset_of!(DocValuesSectionHeader, magic) == 0);
    assert!(offset_of!(DocValuesSectionHeader, format_version) == 4);
    assert!(offset_of!(DocValuesSectionHeader, reserved0) == 6);
    assert!(offset_of!(DocValuesSectionHeader, doc_count) == 8);
    assert!(offset_of!(DocValuesSectionHeader, field_count) == 12);
    assert!(offset_of!(DocValuesSectionHeader, dir_offset) == 16);
    assert!(offset_of!(DocValuesSectionHeader, header_crc32) == 24);
    assert!(offset_of!(DocValuesSectionHeader, reserved1) == 28);

    assert!(size_of::<FieldColumnDirEntry>() == FIELD_COLUMN_DIR_ENTRY_LEN);
    assert!(align_of::<FieldColumnDirEntry>() == 8);
    assert!(offset_of!(FieldColumnDirEntry, field_id) == 0);
    assert!(offset_of!(FieldColumnDirEntry, column_kind) == 4);
    assert!(offset_of!(FieldColumnDirEntry, multi_valued) == 5);
    assert!(offset_of!(FieldColumnDirEntry, reserved0) == 6);
    assert!(offset_of!(FieldColumnDirEntry, block_count) == 8);
    assert!(offset_of!(FieldColumnDirEntry, reserved1) == 12);
    assert!(offset_of!(FieldColumnDirEntry, data_offset) == 16);
    assert!(offset_of!(FieldColumnDirEntry, data_len) == 24);
    assert!(offset_of!(FieldColumnDirEntry, column_xxh3_64) == 32);

    assert!(size_of::<NumericBlockHeader>() == NUMERIC_BLOCK_HEADER_LEN);
    assert!(align_of::<NumericBlockHeader>() == 8);
    assert!(offset_of!(NumericBlockHeader, encoding) == 0);
    assert!(offset_of!(NumericBlockHeader, bit_width) == 1);
    assert!(offset_of!(NumericBlockHeader, dict_len) == 2);
    assert!(offset_of!(NumericBlockHeader, presence_kind) == 3);
    assert!(offset_of!(NumericBlockHeader, value_count) == 4);
    assert!(offset_of!(NumericBlockHeader, min_val) == 8);
    assert!(offset_of!(NumericBlockHeader, gcd) == 16);
    assert!(offset_of!(NumericBlockHeader, payload_len) == 24);
    assert!(offset_of!(NumericBlockHeader, reserved) == 28);
    assert!(offset_of!(NumericBlockHeader, chunk_bit_widths) == 32);

    assert!(size_of::<MultiValuedBlockHeader>() == MULTI_VALUED_BLOCK_HEADER_LEN);
    assert!(align_of::<MultiValuedBlockHeader>() == 4);
    assert!(offset_of!(MultiValuedBlockHeader, presence_kind) == 0);
    assert!(offset_of!(MultiValuedBlockHeader, reserved0) == 1);
    assert!(offset_of!(MultiValuedBlockHeader, reserved1) == 2);
    assert!(offset_of!(MultiValuedBlockHeader, doc_count) == 4);
    assert!(offset_of!(MultiValuedBlockHeader, total_values) == 8);
    assert!(offset_of!(MultiValuedBlockHeader, sub_block_count) == 12);
    assert!(offset_of!(MultiValuedBlockHeader, sub_batch_base_offsets) == 16);
    assert!(offset_of!(MultiValuedBlockHeader, count_bit_widths) == 32);
};

/// Discriminant identifying the logical value type stored in a Section 4 column directory entry.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ColumnKind {
    /// Signed 64-bit integer (`long`, `integer`, `short`, `byte`).
    NumericI64 = 1,
    /// Unsigned 64-bit integer (`unsigned_long`).
    NumericU64 = 2,
    /// IEEE-754 64-bit floating point (`double`, `float`, `half_float`).
    NumericF64 = 3,
    /// Millisecond Unix epoch timestamp (`date`, stored as `i64`).
    DateMillis = 4,
    /// Boolean flag (`boolean`, stored as `0`/`1` or `GCD_FOR_BP` 1-bit packed).
    Boolean = 5,
    /// Reserved for sorted lexicographical keyword Doc Values.
    SortedKeyword = 10,
}

impl ColumnKind {
    /// Returns the wire discriminant byte.
    #[must_use]
    #[inline]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    /// Decodes a wire discriminant byte into a validated [`ColumnKind`].
    pub fn try_from_u8(raw: u8) -> Result<Self, DocValuesError> {
        match raw {
            1 => Ok(Self::NumericI64),
            2 => Ok(Self::NumericU64),
            3 => Ok(Self::NumericF64),
            4 => Ok(Self::DateMillis),
            5 => Ok(Self::Boolean),
            10 => Ok(Self::SortedKeyword),
            _ => Err(DocValuesError::InvalidColumnKind { raw }),
        }
    }

    /// Returns `true` for numeric, date, and boolean columns handled by `NumericColumnReader`.
    #[must_use]
    #[inline]
    pub const fn is_numeric_like(self) -> bool {
        matches!(
            self,
            Self::NumericI64
                | Self::NumericU64
                | Self::NumericF64
                | Self::DateMillis
                | Self::Boolean
        )
    }

    /// Returns the uncompressed element byte width for `RAW_64B` payloads, or `None` for
    /// [`Self::SortedKeyword`].
    #[must_use]
    #[inline]
    pub const fn raw_elem_bytes(self) -> Option<usize> {
        match self {
            Self::NumericI64 | Self::NumericU64 | Self::NumericF64 | Self::DateMillis => Some(8),
            Self::Boolean => Some(1),
            Self::SortedKeyword => None,
        }
    }
}

impl fmt::Display for ColumnKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = match self {
            Self::NumericI64 => "numeric_i64",
            Self::NumericU64 => "numeric_u64",
            Self::NumericF64 => "numeric_f64",
            Self::DateMillis => "date_millis",
            Self::Boolean => "boolean",
            Self::SortedKeyword => "sorted_keyword",
        };
        f.write_str(name)
    }
}

impl TryFrom<u8> for ColumnKind {
    type Error = DocValuesError;

    fn try_from(raw: u8) -> Result<Self, Self::Error> {
        Self::try_from_u8(raw)
    }
}

/// Per-block value compression encoding.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NumericEncoding {
    /// All values in the block are bit-identical (`0` payload bytes).
    Const = 0,
    /// Frame-of-Reference + Euclidean GCD + 128-value `SIMD-BP128` quotient packing.
    GcdForBp = 1,
    /// Sorted unique value dictionary (`<= 64` entries) + 64B-aligned `SIMD-BP128` ordinals.
    TableDict = 2,
    /// Uncompressed 64B-aligned Little-Endian values (zero-copy readable when aligned).
    Raw64B = 3,
}

impl NumericEncoding {
    /// Returns the wire discriminant byte.
    #[must_use]
    #[inline]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    /// Decodes a wire discriminant byte into a validated [`NumericEncoding`].
    pub fn try_from_u8(raw: u8) -> Result<Self, DocValuesError> {
        match raw {
            0 => Ok(Self::Const),
            1 => Ok(Self::GcdForBp),
            2 => Ok(Self::TableDict),
            3 => Ok(Self::Raw64B),
            _ => Err(DocValuesError::InvalidEncodingTag { raw }),
        }
    }
}

impl fmt::Display for NumericEncoding {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = match self {
            Self::Const => "CONST",
            Self::GcdForBp => "GCD_FOR_BP",
            Self::TableDict => "TABLE_DICT",
            Self::Raw64B => "RAW_64B",
        };
        f.write_str(name)
    }
}

impl TryFrom<u8> for NumericEncoding {
    type Error = DocValuesError;

    fn try_from(raw: u8) -> Result<Self, Self::Error> {
        Self::try_from_u8(raw)
    }
}

/// Structured errors returned by Section 4 (`DOC_VALUES`) writer, format, and reader APIs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DocValuesError {
    /// Document count exceeded `i32::MAX` (`MAX_QSEG_DOC_COUNT`).
    DocCountExceedsLimit {
        /// Observed document count.
        doc_count: u32,
    },
    /// Supplied column slice length did not match section `doc_count`.
    DocCountMismatch {
        /// Field identifier being added.
        field_id: u32,
        /// Expected document count.
        expected: u32,
        /// Actual slice length provided.
        actual: usize,
    },
    /// Attempted to add the same `field_id` twice to one section.
    DuplicateFieldId {
        /// Duplicate field identifier.
        field_id: u32,
    },
    /// Column was not found in the section directory.
    FieldNotFound {
        /// Missing field identifier.
        field_id: u32,
    },
    /// Column kind did not match the requested reader or operation.
    ColumnKindMismatch {
        /// Field identifier inspected.
        field_id: u32,
        /// Expected column kind description.
        expected: &'static str,
        /// Observed column kind.
        found: ColumnKind,
    },
    /// Requested `multi_valued` mode did not match the column directory entry.
    MultiValuedMismatch {
        /// Field identifier inspected.
        field_id: u32,
        /// Expected flag.
        expected: bool,
        /// Observed flag.
        actual: bool,
    },
    /// Requested `doc_id` exceeded column `doc_count`.
    DocIdOutOfRange {
        /// Requested document ID.
        doc_id: u32,
        /// Segment document count.
        doc_count: u32,
    },
    /// Section 4 was missing from the `.qseg` bundle.
    MissingDocValuesSection,
    /// Section 4 header `doc_count` disagreed with `.qseg` header `doc_count`.
    SegmentDocCountMismatch {
        /// `.qseg` segment `doc_count`.
        segment_doc_count: u32,
        /// Section 4 `doc_count`.
        section_doc_count: u32,
    },
    /// `FIELD_INFOS` validation detected a schema mismatch against staged Doc Values columns.
    FieldInfosMismatch {
        /// Field identifier with mismatch.
        field_id: u32,
        /// Diagnostic description.
        reason: String,
    },
    /// Checked arithmetic overflowed while computing offsets or sizes.
    LayoutOverflow {
        /// Short description of the overflowing calculation.
        reason: &'static str,
    },
    /// Multi-valued block exceeded `u32::MAX` flattened values.
    BlockValueCountOverflow {
        /// Zero-based block index.
        block_idx: usize,
    },
    /// Underlying `SIMD-BP128` codec error.
    Bp128(Bp128Error),
    /// Section buffer was shorter than required.
    SectionTooShort {
        /// Observed byte length.
        actual_len: usize,
        /// Minimum required byte length.
        min_len: usize,
    },
    /// Header magic bytes did not equal [`DOC_VALUES_MAGIC`].
    BadMagic {
        /// Observed magic bytes.
        found: [u8; 4],
    },
    /// Header `format_version` is not supported.
    UnsupportedFormatVersion {
        /// Observed version.
        version: u16,
    },
    /// Castagnoli CRC32C over header bytes `0..24` did not match `header_crc32`.
    HeaderCrcMismatch {
        /// Stored CRC32C.
        expected: u32,
        /// Recomputed CRC32C.
        actual: u32,
    },
    /// Reserved wire field contained non-zero bytes.
    NonZeroReserved {
        /// Name of the offending reserved field.
        field: &'static str,
        /// Observed non-zero value.
        value: u32,
    },
    /// Header count or offset invariants were violated.
    InvalidHeaderBounds {
        /// Diagnostic description.
        reason: String,
    },
    /// Directory `column_kind` byte was not recognized.
    InvalidColumnKind {
        /// Observed discriminant byte.
        raw: u8,
    },
    /// Block `encoding` byte was not recognized.
    InvalidEncodingTag {
        /// Observed discriminant byte.
        raw: u8,
    },
    /// Block `presence_kind` byte was not recognized.
    InvalidPresenceKind {
        /// Observed discriminant byte.
        raw: u8,
    },
    /// Column directory violated ordering, alignment, count, or bounds invariants.
    InvalidDirectory {
        /// Entry index.
        entry_idx: usize,
        /// Diagnostic description.
        reason: String,
    },
    /// Column `XXH3-64` digest did not match `FieldColumnDirEntry::column_xxh3_64`.
    ColumnChecksumMismatch {
        /// Field identifier.
        field_id: u32,
        /// Stored `XXH3-64`.
        expected: u64,
        /// Recomputed `XXH3-64`.
        actual: u64,
    },
    /// Block header or payload was truncated or violated format invariants.
    CorruptBlock {
        /// Zero-based block index.
        block_idx: usize,
        /// Diagnostic description.
        reason: String,
    },
    /// Invalid or non-canonical `Boolean` payload byte (`> 1`).
    InvalidBooleanValue {
        /// Zero-based block index.
        block_idx: usize,
        /// Offending byte value.
        byte: u8,
    },
    /// `TABLE_DICT` ordinal exceeded `dict_len - 1`.
    DictOrdinalOutOfBounds {
        /// Zero-based block index.
        block_idx: usize,
        /// Decoded ordinal.
        ordinal: u32,
        /// Block dictionary length.
        dict_len: u8,
    },
    /// Disk I/O error while streaming Section 4 to temporary files.
    Io {
        /// Underlying OS error description.
        reason: String,
    },
    /// Circuit breaker refused memory for a derived doc-values structure.
    CircuitBreaking {
        /// Diagnostic message matching `circuit_breaking_exception`.
        reason: String,
        /// Requested bytes that tripped the breaker.
        bytes_wanted: u64,
        /// Configured breaker limit in bytes.
        bytes_limit: u64,
        /// Optional durability (`"TRANSIENT"` or `"PERMANENT"`).
        durability: Option<String>,
    },
}

impl fmt::Display for DocValuesError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DocCountExceedsLimit { doc_count } => write!(
                f,
                "doc_values doc_count ({doc_count}) exceeds i32::MAX ({MAX_QSEG_DOC_COUNT})"
            ),
            Self::DocCountMismatch {
                field_id,
                expected,
                actual,
            } => write!(
                f,
                "doc_values field {field_id}: expected {expected} docs, got {actual}"
            ),
            Self::DuplicateFieldId { field_id } => {
                write!(f, "duplicate doc_values field_id {field_id}")
            }
            Self::FieldNotFound { field_id } => {
                write!(f, "doc_values field_id {field_id} not found")
            }
            Self::ColumnKindMismatch {
                field_id,
                expected,
                found,
            } => write!(
                f,
                "doc_values field {field_id}: expected column kind {expected}, found {found}"
            ),
            Self::MultiValuedMismatch {
                field_id,
                expected,
                actual,
            } => write!(
                f,
                "doc_values field {field_id}: expected multi_valued={expected}, found {actual}"
            ),
            Self::DocIdOutOfRange { doc_id, doc_count } => {
                write!(f, "doc_id {doc_id} out of range for doc_count {doc_count}")
            }
            Self::MissingDocValuesSection => {
                f.write_str(".qseg bundle is missing Section 4 (DOC_VALUES)")
            }
            Self::SegmentDocCountMismatch {
                segment_doc_count,
                section_doc_count,
            } => write!(
                f,
                "doc_values doc_count ({section_doc_count}) does not match .qseg doc_count ({segment_doc_count})"
            ),
            Self::FieldInfosMismatch { field_id, reason } => {
                write!(
                    f,
                    "doc_values field {field_id} disagrees with FIELD_INFOS: {reason}"
                )
            }
            Self::LayoutOverflow { reason } => write!(f, "doc_values layout overflow: {reason}"),
            Self::BlockValueCountOverflow { block_idx } => {
                write!(
                    f,
                    "multi-valued doc_values block {block_idx} exceeds u32::MAX values"
                )
            }
            Self::Bp128(err) => write!(f, "doc_values BP128 error: {err}"),
            Self::SectionTooShort {
                actual_len,
                min_len,
            } => write!(
                f,
                "doc_values section too short: {actual_len} bytes (minimum {min_len})"
            ),
            Self::BadMagic { found } => write!(f, "invalid doc_values magic {found:02x?}"),
            Self::UnsupportedFormatVersion { version } => {
                write!(f, "unsupported doc_values format_version {version}")
            }
            Self::HeaderCrcMismatch { expected, actual } => write!(
                f,
                "doc_values header CRC32C mismatch: stored {expected:#010x}, computed {actual:#010x}"
            ),
            Self::NonZeroReserved { field, value } => write!(
                f,
                "doc_values reserved field '{field}' must be zero, found {value:#x}"
            ),
            Self::InvalidHeaderBounds { reason } => {
                write!(f, "invalid doc_values header bounds: {reason}")
            }
            Self::InvalidColumnKind { raw } => {
                write!(f, "invalid doc_values column_kind discriminant {raw}")
            }
            Self::InvalidEncodingTag { raw } => {
                write!(f, "invalid doc_values numeric encoding tag {raw}")
            }
            Self::InvalidPresenceKind { raw } => {
                write!(f, "invalid doc_values presence_kind tag {raw}")
            }
            Self::InvalidDirectory { entry_idx, reason } => {
                write!(
                    f,
                    "invalid doc_values directory entry {entry_idx}: {reason}"
                )
            }
            Self::ColumnChecksumMismatch {
                field_id,
                expected,
                actual,
            } => write!(
                f,
                "doc_values field {field_id} XXH3-64 mismatch: stored {expected:#018x}, computed {actual:#018x}"
            ),
            Self::CorruptBlock { block_idx, reason } => {
                write!(f, "corrupt doc_values block {block_idx}: {reason}")
            }
            Self::InvalidBooleanValue { block_idx, byte } => write!(
                f,
                "invalid boolean value byte {byte:#04x} in doc_values block {block_idx}"
            ),
            Self::DictOrdinalOutOfBounds {
                block_idx,
                ordinal,
                dict_len,
            } => write!(
                f,
                "TABLE_DICT ordinal {ordinal} out of bounds for dict_len={dict_len} in block {block_idx}"
            ),
            Self::Io { reason } => write!(f, "doc_values I/O error: {reason}"),
            Self::CircuitBreaking { reason, .. } => write!(f, "{reason}"),
        }
    }
}

impl Error for DocValuesError {}

impl From<Bp128Error> for DocValuesError {
    fn from(err: Bp128Error) -> Self {
        Self::Bp128(err)
    }
}

impl From<DocValuesError> for QuorixError {
    fn from(err: DocValuesError) -> Self {
        match err {
            DocValuesError::DocCountExceedsLimit { .. }
            | DocValuesError::DocCountMismatch { .. }
            | DocValuesError::DuplicateFieldId { .. }
            | DocValuesError::FieldNotFound { .. }
            | DocValuesError::ColumnKindMismatch { .. }
            | DocValuesError::MultiValuedMismatch { .. }
            | DocValuesError::DocIdOutOfRange { .. }
            | DocValuesError::FieldInfosMismatch { .. }
            | DocValuesError::LayoutOverflow { .. }
            | DocValuesError::BlockValueCountOverflow { .. } => Self::IllegalArgument {
                reason: err.to_string(),
            },
            DocValuesError::Bp128(bp_err) => Self::from(bp_err),
            DocValuesError::Io { reason } => Self::Io {
                reason,
                caused_by: None,
            },
            DocValuesError::CircuitBreaking {
                reason,
                bytes_wanted,
                bytes_limit,
                durability,
            } => Self::CircuitBreaking {
                reason,
                bytes_wanted,
                bytes_limit,
                durability,
            },
            other => Self::StorageCorruption {
                reason: other.to_string(),
                caused_by: None,
            },
        }
    }
}

/// Fixed 32-byte Little-Endian header at offset 0 of Section 4 (`DOC_VALUES`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DocValuesSectionHeader {
    /// Magic bytes ([`DOC_VALUES_MAGIC`] = `*b"QDV1"`).
    pub magic: [u8; 4],
    /// Wire format version ([`DOC_VALUES_FORMAT_VERSION`] = `1`).
    pub format_version: u16,
    /// Reserved half-word (must be zero).
    pub reserved0: u16,
    /// Total segment document count (`<= i32::MAX`).
    pub doc_count: u32,
    /// Number of column entries stored in the directory.
    pub field_count: u32,
    /// Byte offset of the directory relative to Section 4 start (`32`).
    pub dir_offset: u64,
    /// Castagnoli CRC32C checksum over header bytes `0..24`.
    pub header_crc32: u32,
    /// Reserved trailing word (must be zero).
    pub reserved1: u32,
}

impl DocValuesSectionHeader {
    /// Builds a validated [`DocValuesSectionHeader`] and computes `header_crc32`.
    pub fn new(doc_count: u32, field_count: u32) -> Result<Self, DocValuesError> {
        if doc_count > MAX_QSEG_DOC_COUNT {
            return Err(DocValuesError::DocCountExceedsLimit { doc_count });
        }
        let mut header = Self {
            magic: DOC_VALUES_MAGIC,
            format_version: DOC_VALUES_FORMAT_VERSION,
            reserved0: 0,
            doc_count,
            field_count,
            dir_offset: DOC_VALUES_HEADER_LEN as u64,
            header_crc32: 0,
            reserved1: 0,
        };
        let encoded = header.to_le_bytes();
        header.header_crc32 = crc32c(&encoded[..HEADER_CRC_PREFIX_LEN]);
        Ok(header)
    }

    /// Serializes this header into its 32-byte Little-Endian wire representation.
    #[must_use]
    pub fn to_le_bytes(&self) -> [u8; DOC_VALUES_HEADER_LEN] {
        let mut out = [0u8; DOC_VALUES_HEADER_LEN];
        out[0..4].copy_from_slice(&self.magic);
        out[4..6].copy_from_slice(&self.format_version.to_le_bytes());
        out[6..8].copy_from_slice(&self.reserved0.to_le_bytes());
        out[8..12].copy_from_slice(&self.doc_count.to_le_bytes());
        out[12..16].copy_from_slice(&self.field_count.to_le_bytes());
        out[16..24].copy_from_slice(&self.dir_offset.to_le_bytes());
        out[24..28].copy_from_slice(&self.header_crc32.to_le_bytes());
        out[28..32].copy_from_slice(&self.reserved1.to_le_bytes());
        out
    }

    /// Decodes and validates a 32-byte Little-Endian header against `section_len`.
    pub fn decode(
        bytes: &[u8; DOC_VALUES_HEADER_LEN],
        section_len: usize,
    ) -> Result<Self, DocValuesError> {
        if section_len < DOC_VALUES_HEADER_LEN {
            return Err(DocValuesError::SectionTooShort {
                actual_len: section_len,
                min_len: DOC_VALUES_HEADER_LEN,
            });
        }
        let magic = [bytes[0], bytes[1], bytes[2], bytes[3]];
        if magic != DOC_VALUES_MAGIC {
            return Err(DocValuesError::BadMagic { found: magic });
        }
        let format_version = u16::from_le_bytes([bytes[4], bytes[5]]);
        if format_version != DOC_VALUES_FORMAT_VERSION {
            return Err(DocValuesError::UnsupportedFormatVersion {
                version: format_version,
            });
        }
        let header_crc32 = u32::from_le_bytes([bytes[24], bytes[25], bytes[26], bytes[27]]);
        let actual_crc = crc32c(&bytes[..HEADER_CRC_PREFIX_LEN]);
        if header_crc32 != actual_crc {
            return Err(DocValuesError::HeaderCrcMismatch {
                expected: header_crc32,
                actual: actual_crc,
            });
        }
        let reserved0 = u16::from_le_bytes([bytes[6], bytes[7]]);
        if reserved0 != 0 {
            return Err(DocValuesError::NonZeroReserved {
                field: "reserved0",
                value: u32::from(reserved0),
            });
        }
        let reserved1 = u32::from_le_bytes([bytes[28], bytes[29], bytes[30], bytes[31]]);
        if reserved1 != 0 {
            return Err(DocValuesError::NonZeroReserved {
                field: "reserved1",
                value: reserved1,
            });
        }
        let doc_count = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
        if doc_count > MAX_QSEG_DOC_COUNT {
            return Err(DocValuesError::InvalidHeaderBounds {
                reason: format!("doc_count ({doc_count}) exceeds i32::MAX ({MAX_QSEG_DOC_COUNT})"),
            });
        }
        let field_count = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
        let dir_offset = u64::from_le_bytes([
            bytes[16], bytes[17], bytes[18], bytes[19], bytes[20], bytes[21], bytes[22], bytes[23],
        ]);
        if dir_offset != DOC_VALUES_HEADER_LEN as u64 {
            return Err(DocValuesError::InvalidHeaderBounds {
                reason: format!("dir_offset ({dir_offset}) must equal {DOC_VALUES_HEADER_LEN}"),
            });
        }
        let dir_bytes = (field_count as usize)
            .checked_mul(FIELD_COLUMN_DIR_ENTRY_LEN)
            .ok_or_else(|| DocValuesError::InvalidHeaderBounds {
                reason: "directory byte length overflow".to_owned(),
            })?;
        let dir_end = DOC_VALUES_HEADER_LEN
            .checked_add(dir_bytes)
            .ok_or_else(|| DocValuesError::InvalidHeaderBounds {
                reason: "directory end offset overflow".to_owned(),
            })?;
        if dir_end > section_len {
            return Err(DocValuesError::SectionTooShort {
                actual_len: section_len,
                min_len: dir_end,
            });
        }
        Ok(Self {
            magic,
            format_version,
            reserved0,
            doc_count,
            field_count,
            dir_offset,
            header_crc32,
            reserved1,
        })
    }

    /// Decodes a header from the prefix of `section_bytes`.
    pub fn decode_slice(section_bytes: &[u8]) -> Result<Self, DocValuesError> {
        let head =
            section_bytes
                .get(..DOC_VALUES_HEADER_LEN)
                .ok_or(DocValuesError::SectionTooShort {
                    actual_len: section_bytes.len(),
                    min_len: DOC_VALUES_HEADER_LEN,
                })?;
        let arr: &[u8; DOC_VALUES_HEADER_LEN] =
            head.try_into().expect("checked exact 32-byte header");
        Self::decode(arr, section_bytes.len())
    }
}

/// 40-byte Little-Endian directory entry describing one column in Section 4 (`DOC_VALUES`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FieldColumnDirEntry {
    /// Numeric field identifier (`quorix_common::FieldId`).
    pub field_id: u32,
    /// Logical column type discriminant ([`ColumnKind`]).
    pub column_kind: u8,
    /// `0` for single-valued, `1` for multi-valued (`FIELD_INFOS.multi_valued`).
    pub multi_valued: u8,
    /// Reserved half-word (must be zero).
    pub reserved0: u16,
    /// Number of 4096-doc blocks stored for this column.
    pub block_count: u32,
    /// Reserved word (must be zero).
    pub reserved1: u32,
    /// 64B-aligned byte offset of column data relative to Section 4 start.
    pub data_offset: u64,
    /// Exact unpadded byte length of column data.
    pub data_len: u64,
    /// `XXH3-64` checksum over `section[data_offset .. data_offset + data_len]`.
    pub column_xxh3_64: u64,
}

impl FieldColumnDirEntry {
    /// Serializes this entry into its 40-byte Little-Endian wire representation.
    #[must_use]
    pub fn to_le_bytes(&self) -> [u8; FIELD_COLUMN_DIR_ENTRY_LEN] {
        let mut out = [0u8; FIELD_COLUMN_DIR_ENTRY_LEN];
        out[0..4].copy_from_slice(&self.field_id.to_le_bytes());
        out[4] = self.column_kind;
        out[5] = self.multi_valued;
        out[6..8].copy_from_slice(&self.reserved0.to_le_bytes());
        out[8..12].copy_from_slice(&self.block_count.to_le_bytes());
        out[12..16].copy_from_slice(&self.reserved1.to_le_bytes());
        out[16..24].copy_from_slice(&self.data_offset.to_le_bytes());
        out[24..32].copy_from_slice(&self.data_len.to_le_bytes());
        out[32..40].copy_from_slice(&self.column_xxh3_64.to_le_bytes());
        out
    }

    /// Decodes a 40-byte Little-Endian [`FieldColumnDirEntry`] without cross-entry validation.
    #[must_use]
    pub fn decode(bytes: &[u8; FIELD_COLUMN_DIR_ENTRY_LEN]) -> Self {
        Self {
            field_id: u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
            column_kind: bytes[4],
            multi_valued: bytes[5],
            reserved0: u16::from_le_bytes([bytes[6], bytes[7]]),
            block_count: u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]),
            reserved1: u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]),
            data_offset: u64::from_le_bytes([
                bytes[16], bytes[17], bytes[18], bytes[19], bytes[20], bytes[21], bytes[22],
                bytes[23],
            ]),
            data_len: u64::from_le_bytes([
                bytes[24], bytes[25], bytes[26], bytes[27], bytes[28], bytes[29], bytes[30],
                bytes[31],
            ]),
            column_xxh3_64: u64::from_le_bytes([
                bytes[32], bytes[33], bytes[34], bytes[35], bytes[36], bytes[37], bytes[38],
                bytes[39],
            ]),
        }
    }

    /// Parses and validates [`Self::column_kind`].
    pub fn kind(&self) -> Result<ColumnKind, DocValuesError> {
        ColumnKind::try_from_u8(self.column_kind)
    }

    /// Returns whether this column is marked `multi_valued`.
    #[must_use]
    #[inline]
    pub const fn is_multi_valued(&self) -> bool {
        self.multi_valued != 0
    }
}

/// Validates ordering, reserved fields, 64B alignment, bounds, and block counts across all
/// directory entries.
pub(crate) fn validate_directory(
    header: &DocValuesSectionHeader,
    entries: &[FieldColumnDirEntry],
    section_len: usize,
) -> Result<(), DocValuesError> {
    if entries.len() != header.field_count as usize {
        return Err(DocValuesError::InvalidHeaderBounds {
            reason: format!(
                "decoded {} directory entries, header expects {}",
                entries.len(),
                header.field_count
            ),
        });
    }

    let dir_end = DOC_VALUES_HEADER_LEN
        .checked_add(
            (header.field_count as usize)
                .checked_mul(FIELD_COLUMN_DIR_ENTRY_LEN)
                .ok_or_else(|| DocValuesError::InvalidHeaderBounds {
                    reason: "directory byte length overflow".to_owned(),
                })?,
        )
        .ok_or_else(|| DocValuesError::InvalidHeaderBounds {
            reason: "directory end offset overflow".to_owned(),
        })? as u64;

    let expected_numeric_blocks = header.doc_count.div_ceil(DOC_VALUES_BLOCK_DOCS as u32);
    let mut prev_field_id: Option<u32> = None;
    let mut prev_end = dir_end;

    for (entry_idx, entry) in entries.iter().enumerate() {
        if let Some(prev) = prev_field_id
            && entry.field_id <= prev
        {
            return Err(DocValuesError::InvalidDirectory {
                entry_idx,
                reason: format!(
                    "field_id ({}) must be strictly ascending (previous {prev})",
                    entry.field_id
                ),
            });
        }
        prev_field_id = Some(entry.field_id);

        let kind = entry.kind()?;
        if entry.multi_valued > 1 {
            return Err(DocValuesError::InvalidDirectory {
                entry_idx,
                reason: format!(
                    "multi_valued flag must be 0 or 1, found {}",
                    entry.multi_valued
                ),
            });
        }
        if entry.reserved0 != 0 {
            return Err(DocValuesError::NonZeroReserved {
                field: "dir.reserved0",
                value: u32::from(entry.reserved0),
            });
        }
        if entry.reserved1 != 0 {
            return Err(DocValuesError::NonZeroReserved {
                field: "dir.reserved1",
                value: entry.reserved1,
            });
        }
        if !entry.data_offset.is_multiple_of(DOC_VALUES_ALIGN as u64) {
            return Err(DocValuesError::InvalidDirectory {
                entry_idx,
                reason: format!(
                    "data_offset ({}) is not {DOC_VALUES_ALIGN}-byte aligned",
                    entry.data_offset
                ),
            });
        }
        if entry.data_offset < dir_end {
            return Err(DocValuesError::InvalidDirectory {
                entry_idx,
                reason: format!(
                    "data_offset ({}) overlaps directory ending at {dir_end}",
                    entry.data_offset
                ),
            });
        }
        if entry.data_offset < prev_end {
            return Err(DocValuesError::InvalidDirectory {
                entry_idx,
                reason: format!(
                    "column data_offset ({}) overlaps previous column end ({prev_end})",
                    entry.data_offset
                ),
            });
        }
        let end = entry
            .data_offset
            .checked_add(entry.data_len)
            .ok_or_else(|| DocValuesError::InvalidDirectory {
                entry_idx,
                reason: "column end offset overflow".to_owned(),
            })?;
        if end > section_len as u64 {
            return Err(DocValuesError::InvalidDirectory {
                entry_idx,
                reason: format!(
                    "column span {}..{end} exceeds section length {section_len}",
                    entry.data_offset
                ),
            });
        }
        if kind.is_numeric_like() {
            if entry.block_count != expected_numeric_blocks {
                return Err(DocValuesError::InvalidDirectory {
                    entry_idx,
                    reason: format!(
                        "block_count ({}) does not match expected {expected_numeric_blocks} for doc_count={}",
                        entry.block_count, header.doc_count
                    ),
                });
            }
            if entry.block_count == 0 && entry.data_len != 0 {
                return Err(DocValuesError::InvalidDirectory {
                    entry_idx,
                    reason: format!(
                        "empty column (block_count=0) must have data_len=0, found {}",
                        entry.data_len
                    ),
                });
            }
        }
        prev_end = end;
    }

    Ok(())
}

/// Fixed 64-byte Little-Endian header at the start of every single-valued numeric/date/bool block
/// and every multi-valued flat value sub-block.
///
/// The 64-byte size guarantees that when a block starts on a 64B boundary relative to Section 4,
/// both the optional 512B presence `BITMAP` (at `+64`) and the value payload (`RAW_64B`,
/// `GCD_FOR_BP`, or `TABLE_DICT` at `+64` or `+576`) remain 64B-aligned relative to Section 4.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NumericBlockHeader {
    /// Value codec discriminant ([`NumericEncoding`]).
    pub encoding: u8,
    /// Maximum `SIMD-BP128` chunk bit width across the block (`0..=32`, `0..=6` for `TABLE_DICT`).
    pub bit_width: u8,
    /// Dictionary entry count for `TABLE_DICT` (`1..=64`); `0` otherwise.
    pub dict_len: u8,
    /// Presence bitmap mode ([`PresenceKind`]).
    pub presence_kind: u8,
    /// Number of logical values covered by this block (`1..=4096`).
    pub value_count: u32,
    /// Frame-of-reference base value (`i64`, `u64 as i64`, `f64::to_bits() as i64`, or `0`/`1`).
    pub min_val: i64,
    /// Exact Euclidean GCD (`>= 1`) for `GCD_FOR_BP`; `0` for other encodings.
    pub gcd: u64,
    /// Byte length of the encoded value payload following the header and optional 512B bitmap.
    pub payload_len: u32,
    /// Reserved word (must be zero).
    pub reserved: u32,
    /// Per-128-value `SIMD-BP128` chunk bit widths for `GCD_FOR_BP` and `TABLE_DICT`.
    pub chunk_bit_widths: [u8; BP128_CHUNKS_PER_BLOCK],
}

impl NumericBlockHeader {
    /// Serializes this header into its 64-byte Little-Endian wire representation.
    #[must_use]
    pub fn to_le_bytes(&self) -> [u8; NUMERIC_BLOCK_HEADER_LEN] {
        let mut out = [0u8; NUMERIC_BLOCK_HEADER_LEN];
        out[0] = self.encoding;
        out[1] = self.bit_width;
        out[2] = self.dict_len;
        out[3] = self.presence_kind;
        out[4..8].copy_from_slice(&self.value_count.to_le_bytes());
        out[8..16].copy_from_slice(&self.min_val.to_le_bytes());
        out[16..24].copy_from_slice(&self.gcd.to_le_bytes());
        out[24..28].copy_from_slice(&self.payload_len.to_le_bytes());
        out[28..32].copy_from_slice(&self.reserved.to_le_bytes());
        out[32..64].copy_from_slice(&self.chunk_bit_widths);
        out
    }

    /// Parses [`Self::encoding`].
    pub fn encoding_kind(&self) -> Result<NumericEncoding, DocValuesError> {
        NumericEncoding::try_from_u8(self.encoding)
    }

    /// Parses [`Self::presence_kind`].
    pub fn presence(&self) -> Result<PresenceKind, DocValuesError> {
        PresenceKind::try_from_u8(self.presence_kind)
    }

    /// Decodes and strictly validates a 64-byte [`NumericBlockHeader`].
    pub fn decode_and_validate(
        bytes: &[u8; NUMERIC_BLOCK_HEADER_LEN],
        column_kind: ColumnKind,
        expected_value_count: u32,
        block_idx: usize,
    ) -> Result<Self, DocValuesError> {
        let encoding_raw = bytes[0];
        let encoding = NumericEncoding::try_from_u8(encoding_raw)?;
        let bit_width = bytes[1];
        let dict_len = bytes[2];
        let presence_raw = bytes[3];
        let presence = PresenceKind::try_from_u8(presence_raw)?;
        let value_count = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
        let min_val = i64::from_le_bytes([
            bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15],
        ]);
        let gcd = u64::from_le_bytes([
            bytes[16], bytes[17], bytes[18], bytes[19], bytes[20], bytes[21], bytes[22], bytes[23],
        ]);
        let payload_len = u32::from_le_bytes([bytes[24], bytes[25], bytes[26], bytes[27]]);
        let reserved = u32::from_le_bytes([bytes[28], bytes[29], bytes[30], bytes[31]]);
        let mut chunk_bit_widths = [0u8; BP128_CHUNKS_PER_BLOCK];
        chunk_bit_widths.copy_from_slice(&bytes[32..64]);

        if reserved != 0 {
            return Err(DocValuesError::NonZeroReserved {
                field: "numeric_block.reserved",
                value: reserved,
            });
        }
        if value_count == 0
            || value_count as usize > DOC_VALUES_BLOCK_DOCS
            || value_count != expected_value_count
        {
            return Err(DocValuesError::CorruptBlock {
                block_idx,
                reason: format!(
                    "value_count ({value_count}) does not match expected {expected_value_count}"
                ),
            });
        }

        let elem_bytes =
            column_kind
                .raw_elem_bytes()
                .ok_or_else(|| DocValuesError::CorruptBlock {
                    block_idx,
                    reason: format!("numeric block header invalid for column kind {column_kind}"),
                })?;

        if presence == PresenceKind::AllMissing {
            if encoding != NumericEncoding::Const
                || bit_width != 0
                || dict_len != 0
                || gcd != 0
                || min_val != 0
                || payload_len != 0
                || chunk_bit_widths.iter().any(|&bw| bw != 0)
            {
                return Err(DocValuesError::CorruptBlock {
                    block_idx,
                    reason: "ALL_MISSING block must have zeroed CONST header fields".to_owned(),
                });
            }
            return Ok(Self {
                encoding: encoding_raw,
                bit_width,
                dict_len,
                presence_kind: presence_raw,
                value_count,
                min_val,
                gcd,
                payload_len,
                reserved,
                chunk_bit_widths,
            });
        }

        let active_chunks = (value_count as usize).div_ceil(128);
        match encoding {
            NumericEncoding::Const => {
                if bit_width != 0
                    || dict_len != 0
                    || gcd != 0
                    || payload_len != 0
                    || chunk_bit_widths.iter().any(|&bw| bw != 0)
                {
                    return Err(DocValuesError::CorruptBlock {
                        block_idx,
                        reason: "CONST block must have zero bit_width, dict_len, gcd, payload_len, and chunk_bit_widths".to_owned(),
                    });
                }
                if column_kind == ColumnKind::Boolean && !(min_val == 0 || min_val == 1) {
                    return Err(DocValuesError::InvalidBooleanValue {
                        block_idx,
                        byte: min_val as u8,
                    });
                }
            }
            NumericEncoding::GcdForBp => {
                if column_kind == ColumnKind::NumericF64 {
                    return Err(DocValuesError::CorruptBlock {
                        block_idx,
                        reason: "GCD_FOR_BP encoding is forbidden for NumericF64".to_owned(),
                    });
                }
                if dict_len != 0 || gcd == 0 {
                    return Err(DocValuesError::CorruptBlock {
                        block_idx,
                        reason: format!(
                            "invalid GCD_FOR_BP metadata: dict_len={dict_len}, gcd={gcd}"
                        ),
                    });
                }
                if column_kind == ColumnKind::Boolean && (min_val != 0 || gcd != 1) {
                    return Err(DocValuesError::CorruptBlock {
                        block_idx,
                        reason: format!(
                            "boolean GCD_FOR_BP requires min_val=0 and gcd=1, got min_val={min_val}, gcd={gcd}"
                        ),
                    });
                }
                let max_allowed_bw = if column_kind == ColumnKind::Boolean {
                    1
                } else {
                    MAX_BIT_WIDTH
                };
                let expected_payload = validate_chunk_bit_widths(
                    &chunk_bit_widths,
                    active_chunks,
                    max_allowed_bw,
                    bit_width,
                    block_idx,
                )?;
                if payload_len as usize != expected_payload {
                    return Err(DocValuesError::CorruptBlock {
                        block_idx,
                        reason: format!(
                            "GCD_FOR_BP payload_len ({payload_len}) does not match chunk sum ({expected_payload})"
                        ),
                    });
                }
            }
            NumericEncoding::TableDict => {
                if column_kind == ColumnKind::Boolean {
                    return Err(DocValuesError::CorruptBlock {
                        block_idx,
                        reason: "TABLE_DICT encoding is invalid for Boolean columns".to_owned(),
                    });
                }
                if dict_len == 0 || usize::from(dict_len) > TABLE_DICT_MAX_LEN {
                    return Err(DocValuesError::CorruptBlock {
                        block_idx,
                        reason: format!(
                            "TABLE_DICT dict_len ({dict_len}) must be in 1..={TABLE_DICT_MAX_LEN}"
                        ),
                    });
                }
                if gcd != 0 || min_val != 0 {
                    return Err(DocValuesError::CorruptBlock {
                        block_idx,
                        reason: "TABLE_DICT block must have min_val=0 and gcd=0".to_owned(),
                    });
                }
                let max_ord_bw = table_dict_max_bit_width(dict_len);
                let bp_bytes = validate_chunk_bit_widths(
                    &chunk_bit_widths,
                    active_chunks,
                    max_ord_bw,
                    bit_width,
                    block_idx,
                )?;
                let dict_padded = (usize::from(dict_len) * 8).next_multiple_of(DOC_VALUES_ALIGN);
                let expected_payload = dict_padded.checked_add(bp_bytes).ok_or_else(|| {
                    DocValuesError::CorruptBlock {
                        block_idx,
                        reason: "TABLE_DICT payload size overflow".to_owned(),
                    }
                })?;
                if payload_len as usize != expected_payload {
                    return Err(DocValuesError::CorruptBlock {
                        block_idx,
                        reason: format!(
                            "TABLE_DICT payload_len ({payload_len}) does not match expected {expected_payload}"
                        ),
                    });
                }
            }
            NumericEncoding::Raw64B => {
                if bit_width != 0
                    || dict_len != 0
                    || gcd != 0
                    || min_val != 0
                    || chunk_bit_widths.iter().any(|&bw| bw != 0)
                {
                    return Err(DocValuesError::CorruptBlock {
                        block_idx,
                        reason: "RAW_64B block must have zero bit_width, dict_len, gcd, min_val, and chunk_bit_widths".to_owned(),
                    });
                }
                let expected_payload =
                    (value_count as usize)
                        .checked_mul(elem_bytes)
                        .ok_or_else(|| DocValuesError::CorruptBlock {
                            block_idx,
                            reason: "RAW_64B payload size overflow".to_owned(),
                        })?;
                if payload_len as usize != expected_payload {
                    return Err(DocValuesError::CorruptBlock {
                        block_idx,
                        reason: format!(
                            "RAW_64B payload_len ({payload_len}) does not match expected {expected_payload}"
                        ),
                    });
                }
            }
        }

        Ok(Self {
            encoding: encoding_raw,
            bit_width,
            dict_len,
            presence_kind: presence_raw,
            value_count,
            min_val,
            gcd,
            payload_len,
            reserved,
            chunk_bit_widths,
        })
    }
}

/// Returns the maximum bit width required to represent ordinals `0..dict_len`.
#[must_use]
#[inline]
pub const fn table_dict_max_bit_width(dict_len: u8) -> u8 {
    if dict_len <= 1 {
        0
    } else {
        (u8::BITS - (dict_len - 1).leading_zeros()) as u8
    }
}

/// Validates per-chunk `SIMD-BP128` bit widths and returns their total packed byte length.
fn validate_chunk_bit_widths(
    chunk_bit_widths: &[u8; BP128_CHUNKS_PER_BLOCK],
    active_chunks: usize,
    max_allowed_bw: u8,
    header_bit_width: u8,
    block_idx: usize,
) -> Result<usize, DocValuesError> {
    let mut max_bw = 0u8;
    let mut total_bytes = 0usize;
    for (idx, &bw) in chunk_bit_widths.iter().enumerate() {
        if idx < active_chunks {
            if bw > max_allowed_bw {
                return Err(DocValuesError::CorruptBlock {
                    block_idx,
                    reason: format!(
                        "chunk {idx} bit_width ({bw}) exceeds maximum {max_allowed_bw}"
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
                reason: format!("unused chunk {idx} bit_width ({bw}) must be zero"),
            });
        }
    }
    if header_bit_width != max_bw {
        return Err(DocValuesError::CorruptBlock {
            block_idx,
            reason: format!(
                "header bit_width ({header_bit_width}) does not match max chunk bit_width ({max_bw})"
            ),
        });
    }
    Ok(total_bytes)
}

/// Fixed 64-byte Little-Endian header at the start of every multi-valued 4096-doc block.
///
/// Layout after this header:
/// 1. Optional 512B presence bitmap (when `presence_kind == Bitmap`, 64B-aligned).
/// 2. `SIMD-BP128` packed per-doc value counts (128-doc chunks, padded to 64B boundary).
/// 3. `[u64; sub_block_count + 1]` LE sub-block offset table relative to block start (padded to 64B).
/// 4. Flattened value stream split into 4096-value sub-blocks, each starting with a 64B
///    [`NumericBlockHeader`] at a 64B-aligned offset relative to Section 4 start.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MultiValuedBlockHeader {
    /// Presence bitmap mode ([`PresenceKind`]); bit `i` is set iff doc `i` has `>= 1` value.
    pub presence_kind: u8,
    /// Reserved byte (must be zero).
    pub reserved0: u8,
    /// Reserved half-word (must be zero).
    pub reserved1: u16,
    /// Number of documents covered by this block (`1..=4096`).
    pub doc_count: u32,
    /// Total flattened values stored across all documents in this block.
    pub total_values: u32,
    /// Number of 4096-value sub-blocks (`total_values.div_ceil(4096)`).
    pub sub_block_count: u32,
    /// Prefix value offset at the start of each 1024-doc micro-batch (`sub_batch 0..4`).
    pub sub_batch_base_offsets: [u32; SUB_BATCHES_PER_BLOCK],
    /// Per-128-doc `SIMD-BP128` bit widths for the per-doc value counts array.
    pub count_bit_widths: [u8; BP128_CHUNKS_PER_BLOCK],
}

impl MultiValuedBlockHeader {
    /// Serializes this header into its 64-byte Little-Endian wire representation.
    #[must_use]
    pub fn to_le_bytes(&self) -> [u8; MULTI_VALUED_BLOCK_HEADER_LEN] {
        let mut out = [0u8; MULTI_VALUED_BLOCK_HEADER_LEN];
        out[0] = self.presence_kind;
        out[1] = self.reserved0;
        out[2..4].copy_from_slice(&self.reserved1.to_le_bytes());
        out[4..8].copy_from_slice(&self.doc_count.to_le_bytes());
        out[8..12].copy_from_slice(&self.total_values.to_le_bytes());
        out[12..16].copy_from_slice(&self.sub_block_count.to_le_bytes());
        for (i, &off) in self.sub_batch_base_offsets.iter().enumerate() {
            let start = 16 + i * 4;
            out[start..start + 4].copy_from_slice(&off.to_le_bytes());
        }
        out[32..64].copy_from_slice(&self.count_bit_widths);
        out
    }

    /// Parses [`Self::presence_kind`].
    pub fn presence(&self) -> Result<PresenceKind, DocValuesError> {
        PresenceKind::try_from_u8(self.presence_kind)
    }

    /// Returns the total packed byte length of the `SIMD-BP128` per-doc counts stream.
    #[must_use]
    pub fn counts_packed_bytes(&self) -> usize {
        self.count_bit_widths
            .iter()
            .map(|&bw| encoded_bytes(bw))
            .sum()
    }

    /// Decodes and strictly validates a 64-byte [`MultiValuedBlockHeader`].
    pub fn decode_and_validate(
        bytes: &[u8; MULTI_VALUED_BLOCK_HEADER_LEN],
        expected_doc_count: u32,
        block_idx: usize,
    ) -> Result<Self, DocValuesError> {
        let presence_raw = bytes[0];
        let presence = PresenceKind::try_from_u8(presence_raw)?;
        let reserved0 = bytes[1];
        if reserved0 != 0 {
            return Err(DocValuesError::NonZeroReserved {
                field: "multi_block.reserved0",
                value: u32::from(reserved0),
            });
        }
        let reserved1 = u16::from_le_bytes([bytes[2], bytes[3]]);
        if reserved1 != 0 {
            return Err(DocValuesError::NonZeroReserved {
                field: "multi_block.reserved1",
                value: u32::from(reserved1),
            });
        }
        let doc_count = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
        if doc_count == 0
            || doc_count as usize > DOC_VALUES_BLOCK_DOCS
            || doc_count != expected_doc_count
        {
            return Err(DocValuesError::CorruptBlock {
                block_idx,
                reason: format!(
                    "multi-valued doc_count ({doc_count}) does not match expected {expected_doc_count}"
                ),
            });
        }
        let total_values = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
        let sub_block_count = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
        let expected_sub_blocks = total_values.div_ceil(DOC_VALUES_BLOCK_DOCS as u32);
        if sub_block_count != expected_sub_blocks {
            return Err(DocValuesError::CorruptBlock {
                block_idx,
                reason: format!(
                    "sub_block_count ({sub_block_count}) does not match expected {expected_sub_blocks}"
                ),
            });
        }
        let mut sub_batch_base_offsets = [0u32; SUB_BATCHES_PER_BLOCK];
        for (i, slot) in sub_batch_base_offsets.iter_mut().enumerate() {
            let start = 16 + i * 4;
            *slot = u32::from_le_bytes([
                bytes[start],
                bytes[start + 1],
                bytes[start + 2],
                bytes[start + 3],
            ]);
        }
        let mut count_bit_widths = [0u8; BP128_CHUNKS_PER_BLOCK];
        count_bit_widths.copy_from_slice(&bytes[32..64]);

        if presence == PresenceKind::AllMissing {
            if total_values != 0
                || sub_block_count != 0
                || sub_batch_base_offsets != [0; SUB_BATCHES_PER_BLOCK]
                || count_bit_widths.iter().any(|&bw| bw != 0)
            {
                return Err(DocValuesError::CorruptBlock {
                    block_idx,
                    reason: "multi-valued ALL_MISSING block must have zero counts and offsets"
                        .to_owned(),
                });
            }
        } else {
            if total_values == 0 {
                return Err(DocValuesError::CorruptBlock {
                    block_idx,
                    reason: "non-empty multi-valued block must have total_values > 0".to_owned(),
                });
            }
            if sub_batch_base_offsets[0] != 0 {
                return Err(DocValuesError::CorruptBlock {
                    block_idx,
                    reason: format!(
                        "sub_batch_base_offsets[0] ({}) must be 0",
                        sub_batch_base_offsets[0]
                    ),
                });
            }
            let mut prev = 0u32;
            for (sb, &off) in sub_batch_base_offsets.iter().enumerate() {
                if off < prev || off > total_values {
                    return Err(DocValuesError::CorruptBlock {
                        block_idx,
                        reason: format!(
                            "sub_batch_base_offsets[{sb}] ({off}) out of monotonic range {prev}..={total_values}"
                        ),
                    });
                }
                if sb * 1024 >= doc_count as usize && off != total_values {
                    return Err(DocValuesError::CorruptBlock {
                        block_idx,
                        reason: format!(
                            "unused sub_batch_base_offsets[{sb}] ({off}) must equal total_values ({total_values})"
                        ),
                    });
                }
                prev = off;
            }
            let active_chunks = (doc_count as usize).div_ceil(128);
            for (idx, &bw) in count_bit_widths.iter().enumerate() {
                if idx < active_chunks {
                    if bw > MAX_BIT_WIDTH {
                        return Err(DocValuesError::CorruptBlock {
                            block_idx,
                            reason: format!(
                                "count chunk {idx} bit_width ({bw}) exceeds {MAX_BIT_WIDTH}"
                            ),
                        });
                    }
                } else if bw != 0 {
                    return Err(DocValuesError::CorruptBlock {
                        block_idx,
                        reason: format!("unused count chunk {idx} bit_width ({bw}) must be zero"),
                    });
                }
            }
        }

        Ok(Self {
            presence_kind: presence_raw,
            reserved0,
            reserved1,
            doc_count,
            total_values,
            sub_block_count,
            sub_batch_base_offsets,
            count_bit_widths,
        })
    }
}

/// Computes the padded byte length of a `[u64; count + 1]` offset table aligned to `64` bytes.
#[must_use]
#[inline]
pub const fn padded_offset_table_bytes(count: usize) -> Option<usize> {
    let Some(entries) = count.checked_add(1) else {
        return None;
    };
    let Some(raw) = entries.checked_mul(8) else {
        return None;
    };
    raw.checked_next_multiple_of(DOC_VALUES_ALIGN)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn doc_values_section_header_and_dir_entry_round_trip() {
        let header = DocValuesSectionHeader::new(100_000, 1).expect("header");
        let encoded = header.to_le_bytes();
        let entry = FieldColumnDirEntry {
            field_id: 7,
            column_kind: ColumnKind::DateMillis.as_u8(),
            multi_valued: 0,
            reserved0: 0,
            block_count: 25,
            reserved1: 0,
            data_offset: 128,
            data_len: 1024,
            column_xxh3_64: 0xDEAD_BEEF_CAFE_BABE,
        };
        let entry_bytes = entry.to_le_bytes();
        let section_len = 128 + 1024;
        let decoded_header =
            DocValuesSectionHeader::decode(&encoded, section_len).expect("decode header");
        assert_eq!(decoded_header, header);
        let decoded_entry = FieldColumnDirEntry::decode(&entry_bytes);
        assert_eq!(decoded_entry, entry);
        validate_directory(&decoded_header, &[decoded_entry], section_len).expect("valid dir");
    }

    #[test]
    fn doc_values_numeric_block_header_rejects_invalid_codecs() {
        let mut hdr = NumericBlockHeader {
            encoding: NumericEncoding::GcdForBp.as_u8(),
            bit_width: 0,
            dict_len: 0,
            presence_kind: PresenceKind::AllPresent.as_u8(),
            value_count: 128,
            min_val: 0,
            gcd: 1,
            payload_len: 0,
            reserved: 0,
            chunk_bit_widths: [0; BP128_CHUNKS_PER_BLOCK],
        };
        let bytes = hdr.to_le_bytes();
        assert!(
            NumericBlockHeader::decode_and_validate(&bytes, ColumnKind::NumericF64, 128, 0)
                .is_err()
        );

        hdr.gcd = 0;
        let bytes = hdr.to_le_bytes();
        assert!(
            NumericBlockHeader::decode_and_validate(&bytes, ColumnKind::NumericI64, 128, 0)
                .is_err()
        );

        hdr.encoding = NumericEncoding::TableDict.as_u8();
        hdr.dict_len = 65;
        let bytes = hdr.to_le_bytes();
        assert!(
            NumericBlockHeader::decode_and_validate(&bytes, ColumnKind::NumericI64, 128, 0)
                .is_err()
        );

        hdr.dict_len = 0;
        let bytes = hdr.to_le_bytes();
        assert!(
            NumericBlockHeader::decode_and_validate(&bytes, ColumnKind::NumericI64, 128, 0)
                .is_err()
        );
    }
}
