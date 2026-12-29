//! On-disk Section 7 `STORED_FIELDS` binary layout, codec tags, validation, and error types
//!.
//!
//! All multi-byte integers are strictly Little-Endian. Encoding and decoding use explicit byte
//! array conversions with zero `unsafe` code.

use std::error::Error;
use std::fmt;
use std::mem::{align_of, offset_of, size_of};

use quorix_common::QuorixError;
use quorix_storage::crc32c;

use crate::postings::decode_varint_u32;
use crate::qseg::{
    CODEC_FLAG_LZ4, CODEC_FLAG_NONE, CODEC_FLAG_ZSTD, MAX_QSEG_DOC_COUNT, SectionKind,
};

/// 1-byte per-document codec tag marking an absent (`None`) `_source` payload.
pub const SOURCE_CODEC_ABSENT: u8 = 0x00;

/// 1-byte per-document codec tag marking a raw UTF-8 JSON `_source` payload.
pub const SOURCE_CODEC_RAW_UTF8: u8 = 0x01;

/// Default target uncompressed payload size per stored-fields block (`64 KiB`).
pub const DEFAULT_STORED_BLOCK_TARGET_BYTES: usize = 64 * 1024;

/// Default Zstd compression level (`best_compression`).
pub const DEFAULT_ZSTD_LEVEL: i32 = 3;

/// Default Zstd compression level for dictionary-trained force-merge blocks.
pub const DEFAULT_ZSTD_DICT_LEVEL: i32 = 6;

/// Zstd compression level used by explicit force merges when blocks must be recompressed.
///
/// Level 1 matches the flush and background-merge level so force merges reuse compatible
/// shared-dictionary blocks verbatim without triggering a full level-3 recompression pass.
pub const FORCE_MERGE_ZSTD_DICT_LEVEL: i32 = 1;

/// Zstd compression level of dictionary blocks written by background merges.
pub const MERGE_ZSTD_DICT_LEVEL: i32 = 1;

/// Zstd compression level of dictionary blocks written at flush time.
pub const FLUSH_ZSTD_DICT_LEVEL: i32 = 1;

/// Default target uncompressed payload size per dictionary-compressed block (`80 KiB`).
///
/// Packs ~630 small log records or two ~38 KiB text documents per block while keeping index
/// overhead under `0.04%` and point-lookup decompression fast.
pub const DEFAULT_ZSTD_DICT_BLOCK_TARGET_BYTES: usize = 80 * 1024;

/// Raw bytes sampled for the dictionary of a flush or background-merge `ZstdDict` section (`1 MiB`).
pub const ZSTD_DICT_FAST_TRAINING_BYTES: usize = 1024 * 1024;

/// Raw bytes sampled for the dictionary of a force-merge `ZstdDict` section (`4 MiB`).
pub const ZSTD_DICT_FORCE_MERGE_TRAINING_BYTES: usize = 4 * 1024 * 1024;

/// Target uncompressed block size for [`StoredCompressionCodec::Lz4Dict`] (`16 KiB`).
pub const DEFAULT_LZ4_DICT_BLOCK_TARGET_BYTES: usize = 16 * 1024;

/// Maximum shared LZ4 dictionary size in bytes (`64 KiB`, the LZ4 match window).
pub const DEFAULT_LZ4_DICT_BYTES: usize = 64 * 1024;

/// Minimum raw bytes before a shared LZ4 dictionary is built (`256 KiB`); smaller segments store
/// plain LZ4 blocks.
pub const DEFAULT_LZ4_DICT_MIN_RAW_BYTES: usize = 256 * 1024;

/// Raw payload bytes buffered before the shared LZ4 dictionary is built (`1 MiB`).
pub const DEFAULT_LZ4_DICT_TRAINING_BYTES: usize = 1024 * 1024;

/// Default trained Zstd dictionary size in bytes (`64 KiB`).
pub const DEFAULT_ZSTD_DICT_BYTES: usize = 64 * 1024;

/// Default maximum number of samples fed to Zstd dictionary training.
pub const DEFAULT_ZSTD_DICT_MAX_SAMPLES: usize = 2000;

/// Default minimum total raw block bytes required before training a Zstd dictionary (`256 KiB`).
pub const DEFAULT_ZSTD_DICT_MIN_RAW_BYTES: usize = 256 * 1024;

/// Default maximum raw payload bytes buffered while collecting Zstd dictionary samples (`16 MiB`).
pub const DEFAULT_ZSTD_DICT_TRAINING_BYTES: usize = 16 * 1024 * 1024;

/// Maximum permitted Zstd dictionary size in bytes (`16 MiB`).
pub const MAX_ZSTD_DICT_BYTES: usize = 16 * 1024 * 1024;

/// Byte length of the Zstd dictionary blob header (`[dict_len: u32 LE][dict_xxh3_64: u64 LE]`).
pub const ZSTD_DICT_HEADER_LEN: usize = 12;

/// Maximum byte length of each raw block slice collected as a dictionary training sample (`4 KiB`).
pub const ZSTD_DICT_SAMPLE_CHUNK_BYTES: usize = 4 * 1024;

/// Default upper bound on a single decompressed stored-fields block (`128 MiB`), above the
/// default `100 MB` HTTP body limit so every accepted document can be flushed, merged and read.
pub const DEFAULT_MAX_UNCOMPRESSED_BLOCK_BYTES: usize = 128 * 1024 * 1024;

/// 4-byte magic identifier at the start of Section 7 (`STORED_FIELDS`).
pub const STORED_FIELDS_MAGIC: [u8; 4] = *b"QSTF";

/// Current wire format version for Section 7 (`STORED_FIELDS`).
pub const STORED_FIELDS_FORMAT_VERSION: u16 = 1;

/// Fixed byte length of [`StoredFieldsHeader`] (`40` bytes, 8B-aligned).
pub const STORED_FIELDS_HEADER_LEN: usize = 40;

/// Fixed byte length of [`BlockIndexEntry`] (`32` bytes, 8B-aligned).
pub const BLOCK_INDEX_ENTRY_LEN: usize = 32;

/// Minimum allowed configured `max_uncompressed_block_bytes` (`(1 + 1) * 4`).
pub(crate) const MIN_MAX_UNCOMPRESSED_BLOCK_BYTES: usize = 8;

/// Byte length of the CRC32C-covered prefix of [`StoredFieldsHeader`] (`[0..32]`).
const HEADER_CRC_PREFIX_LEN: usize = 32;

const _: () = {
    assert!(SOURCE_CODEC_RAW_UTF8 == quorix_storage::SOURCE_CODEC_RAW_UTF8);
    assert!(STORED_FIELDS_HEADER_LEN == 40);
    assert!(BLOCK_INDEX_ENTRY_LEN == 32);

    assert!(size_of::<StoredFieldsHeader>() == STORED_FIELDS_HEADER_LEN);
    assert!(align_of::<StoredFieldsHeader>() == 8);
    assert!(offset_of!(StoredFieldsHeader, magic) == 0);
    assert!(offset_of!(StoredFieldsHeader, format_version) == 4);
    assert!(offset_of!(StoredFieldsHeader, compression) == 6);
    assert!(offset_of!(StoredFieldsHeader, reserved0) == 7);
    assert!(offset_of!(StoredFieldsHeader, doc_count) == 8);
    assert!(offset_of!(StoredFieldsHeader, block_count) == 12);
    assert!(offset_of!(StoredFieldsHeader, block_index_offset) == 16);
    assert!(offset_of!(StoredFieldsHeader, data_offset) == 24);
    assert!(offset_of!(StoredFieldsHeader, header_crc32) == 32);
    assert!(offset_of!(StoredFieldsHeader, reserved1) == 36);

    assert!(size_of::<BlockIndexEntry>() == BLOCK_INDEX_ENTRY_LEN);
    assert!(align_of::<BlockIndexEntry>() == 8);
    assert!(offset_of!(BlockIndexEntry, first_doc_id) == 0);
    assert!(offset_of!(BlockIndexEntry, doc_count) == 4);
    assert!(offset_of!(BlockIndexEntry, block_offset) == 8);
    assert!(offset_of!(BlockIndexEntry, compressed_len) == 16);
    assert!(offset_of!(BlockIndexEntry, uncompressed_len) == 20);
    assert!(offset_of!(BlockIndexEntry, block_xxh3_64) == 24);
};

/// Block-level compression codec used by Section 7 (`STORED_FIELDS`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash)]
pub enum StoredCompressionCodec {
    /// No block compression (`compressed_len == uncompressed_len`).
    None = 0,
    /// Pure-Rust LZ4 block compression (default).
    #[default]
    Lz4 = 1,
    /// Zstd bulk block compression (`best_compression`).
    Zstd = 2,
    /// Zstd bulk block compression using a shared per-section trained dictionary.
    ///
    /// When `doc_count > 0`, the section stores a 12-byte dictionary header
    /// (`[dict_len: u32 LE][dict_xxh3_64: u64 LE]`) followed immediately by `dict_len` raw
    /// dictionary bytes at `header.data_offset`, ahead of the first compressed block.
    ZstdDict = 3,
    /// LZ4 block compression using a shared per-section dictionary.
    ///
    /// Same dictionary storage as [`Self::ZstdDict`] (`[dict_len: u32 LE][dict_xxh3_64: u64 LE]`
    /// plus the dictionary bytes at `header.data_offset`) and the standard offset-table block
    /// layout. Every block is an LZ4 block that may reference the dictionary as preceding bytes.
    Lz4Dict = 4,
}

impl StoredCompressionCodec {
    /// Returns the wire discriminant byte (`0` to `4`).
    #[must_use]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    /// Parses a wire discriminant byte into a [`StoredCompressionCodec`].
    pub fn try_from_u8(raw: u8) -> Result<Self, StoredFieldsError> {
        match raw {
            0 => Ok(Self::None),
            1 => Ok(Self::Lz4),
            2 => Ok(Self::Zstd),
            3 => Ok(Self::ZstdDict),
            4 => Ok(Self::Lz4Dict),
            _ => Err(StoredFieldsError::UnsupportedCompressionCodec { raw }),
        }
    }

    /// Maps this codec to the corresponding `.qseg` [`crate::qseg::SegmentHeader::codec_flags`] bit.
    #[must_use]
    pub const fn qseg_codec_flag(&self) -> u16 {
        match self {
            Self::None => CODEC_FLAG_NONE,
            Self::Lz4 | Self::Lz4Dict => CODEC_FLAG_LZ4,
            Self::Zstd | Self::ZstdDict => CODEC_FLAG_ZSTD,
        }
    }

    /// Returns the canonical lowercase codec name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Lz4 => "lz4",
            Self::Zstd => "zstd",
            Self::ZstdDict => "zstd_dict",
            Self::Lz4Dict => "lz4_dict",
        }
    }

    /// Returns whether sections of this codec store a shared dictionary ahead of the blocks.
    #[must_use]
    pub const fn has_dictionary(self) -> bool {
        matches!(self, Self::ZstdDict | Self::Lz4Dict)
    }
}

impl fmt::Display for StoredCompressionCodec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

impl TryFrom<u8> for StoredCompressionCodec {
    type Error = StoredFieldsError;

    fn try_from(raw: u8) -> Result<Self, Self::Error> {
        Self::try_from_u8(raw)
    }
}

/// 1-byte per-document `_source` encoding tag for present stored documents.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SourceCodecTag {
    /// Raw UTF-8 JSON bytes stored verbatim without re-encoding (`0x01`).
    RawUtf8Json = SOURCE_CODEC_RAW_UTF8,
}

impl SourceCodecTag {
    /// Returns the 1-byte wire tag value.
    #[must_use]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    /// Validates a raw codec tag byte, rejecting unknown values.
    pub fn try_from_u8(raw: u8) -> Result<Self, StoredFieldsError> {
        match raw {
            SOURCE_CODEC_RAW_UTF8 => Ok(Self::RawUtf8Json),
            _ => Err(StoredFieldsError::UnsupportedSourceCodec { tag: raw }),
        }
    }
}

impl TryFrom<u8> for SourceCodecTag {
    type Error = StoredFieldsError;

    fn try_from(raw: u8) -> Result<Self, Self::Error> {
        Self::try_from_u8(raw)
    }
}

/// Structured errors returned by Section 7 `STORED_FIELDS` format, writer, and reader operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StoredFieldsError {
    /// Writer or reader configuration violated an invariant.
    InvalidConfig {
        /// Human-readable reason.
        reason: String,
    },
    /// Document count exceeded `i32::MAX`.
    DocCountExceedsLimit {
        /// Observed document count.
        doc_count: u32,
    },
    /// A single document's encoded block exceeded `max_uncompressed_block_bytes` or `u32::MAX`.
    DocumentTooLarge {
        /// Raw payload byte length of the rejected document.
        doc_bytes: usize,
        /// Configured uncompressed block size limit.
        max_block_bytes: usize,
    },
    /// [`crate::stored_fields::StoredFieldsReader::open_from_qseg_entry`] received a non-Section-7 entry.
    WrongSectionKind {
        /// Unexpected section kind present in the [`crate::qseg::SectionEntry`].
        found: SectionKind,
    },
    /// Checked integer arithmetic overflowed while computing layout offsets or lengths.
    LayoutOverflow {
        /// Short description of the overflowing calculation.
        reason: &'static str,
    },
    /// Block compression failed during encoding.
    CompressionFailed {
        /// Active compression codec.
        codec: StoredCompressionCodec,
        /// Underlying codec error description.
        reason: String,
    },
    /// Section byte length was smaller than the minimum required length.
    SectionTooShort {
        /// Observed section length in bytes.
        actual_len: u64,
        /// Minimum required section length in bytes.
        min_len: u64,
    },
    /// Header magic bytes did not equal [`STORED_FIELDS_MAGIC`].
    BadMagic {
        /// Observed 4-byte magic.
        found: [u8; 4],
    },
    /// Header `format_version` is not supported.
    UnsupportedFormatVersion {
        /// Observed format version.
        version: u16,
    },
    /// Header `compression` byte is not a recognized [`StoredCompressionCodec`].
    UnsupportedCompressionCodec {
        /// Observed discriminant byte.
        raw: u8,
    },
    /// Per-document `_source` codec tag byte is not recognized.
    UnsupportedSourceCodec {
        /// Observed codec tag byte.
        tag: u8,
    },
    /// Reserved header field contained non-zero bytes.
    NonZeroReserved {
        /// Name of the offending reserved field.
        field: &'static str,
        /// Non-zero value observed on disk.
        value: u32,
    },
    /// Castagnoli CRC32C over header bytes `0..32` did not match `header_crc32`.
    HeaderCrcMismatch {
        /// Stored CRC32C value.
        expected: u32,
        /// Recomputed CRC32C value.
        actual: u32,
    },
    /// Header offset or count invariants were violated.
    InvalidHeaderBounds {
        /// Diagnostic description.
        reason: String,
    },
    /// A [`BlockIndexEntry`] violated monotonicity, alignment, size, or section-bound invariants.
    InvalidBlockIndex {
        /// Index of the offending block entry.
        block_idx: usize,
        /// Diagnostic description.
        reason: String,
    },
    /// Two block byte spans overlapped or were out of ascending offset order.
    OverlappingBlockSpan {
        /// Index of the offending block entry.
        block_idx: usize,
        /// Exclusive end offset of the previous block (or `data_offset` for block `0`).
        prev_end: u64,
        /// Recorded start offset of `block_idx`.
        block_offset: u64,
    },
    /// Block `uncompressed_len` exceeded the configured decompression-bomb guard.
    BlockTooLarge {
        /// Index of the offending block entry.
        block_idx: usize,
        /// Recorded uncompressed block length.
        uncompressed_len: u32,
        /// Configured maximum allowed uncompressed block length.
        max_allowed: usize,
    },
    /// Compressed block `XXH3-64` digest mismatch detected prior to decompression.
    BlockChecksumMismatch {
        /// Index of the corrupted block.
        block_idx: usize,
        /// Stored `XXH3-64` digest.
        expected: u64,
        /// Recomputed `XXH3-64` digest.
        actual: u64,
    },
    /// Storage returned fewer bytes than requested or an invalid length.
    ShortRead {
        /// File offset of the failing read.
        offset: u64,
        /// Expected byte count.
        expected: usize,
        /// Actual byte count returned.
        actual: usize,
    },
    /// Block decompression failed after checksum verification.
    DecompressionFailed {
        /// Index of the offending block.
        block_idx: usize,
        /// Active compression codec.
        codec: StoredCompressionCodec,
        /// Underlying decoder error message.
        reason: String,
    },
    /// Decompressed byte length differed from `BlockIndexEntry::uncompressed_len`.
    DecompressedLengthMismatch {
        /// Index of the offending block.
        block_idx: usize,
        /// Expected uncompressed length recorded in the block index.
        expected: usize,
        /// Actual byte length produced by decompression.
        actual: usize,
    },
    /// Uncompressed block offset table or document framing was invalid.
    CorruptBlockPayload {
        /// Index of the offending block.
        block_idx: usize,
        /// Diagnostic description.
        reason: String,
    },
    /// Disk I/O error while streaming Section 7 to temporary files.
    Io {
        /// Underlying OS error description.
        reason: String,
    },
}

impl fmt::Display for StoredFieldsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig { reason } => {
                write!(f, "invalid stored_fields config: {reason}")
            }
            Self::DocCountExceedsLimit { doc_count } => write!(
                f,
                "stored_fields doc_count ({doc_count}) exceeds i32::MAX ({MAX_QSEG_DOC_COUNT})"
            ),
            Self::DocumentTooLarge {
                doc_bytes,
                max_block_bytes,
            } => write!(
                f,
                "stored document ({doc_bytes} bytes) exceeds maximum block size ({max_block_bytes} bytes)"
            ),
            Self::WrongSectionKind { found } => write!(
                f,
                "expected section '{}' for StoredFieldsReader, found '{found}'",
                SectionKind::StoredFields
            ),
            Self::LayoutOverflow { reason } => {
                write!(f, "stored_fields layout overflow: {reason}")
            }
            Self::CompressionFailed { codec, reason } => {
                write!(f, "stored_fields {codec} compression failed: {reason}")
            }
            Self::SectionTooShort {
                actual_len,
                min_len,
            } => write!(
                f,
                "stored_fields section too short: {actual_len} bytes (minimum {min_len})"
            ),
            Self::BadMagic { found } => {
                write!(f, "invalid stored_fields magic {found:02x?}")
            }
            Self::UnsupportedFormatVersion { version } => {
                write!(f, "unsupported stored_fields format_version {version}")
            }
            Self::UnsupportedCompressionCodec { raw } => {
                write!(f, "unsupported stored_fields compression codec {raw}")
            }
            Self::UnsupportedSourceCodec { tag } => {
                write!(f, "unsupported stored_fields source codec tag {tag:#04x}")
            }
            Self::NonZeroReserved { field, value } => {
                write!(
                    f,
                    "stored_fields header reserved field '{field}' must be zero, found {value:#x}"
                )
            }
            Self::HeaderCrcMismatch { expected, actual } => write!(
                f,
                "stored_fields header CRC32C mismatch: stored {expected:#010x}, computed {actual:#010x}"
            ),
            Self::InvalidHeaderBounds { reason } => {
                write!(f, "invalid stored_fields header bounds: {reason}")
            }
            Self::InvalidBlockIndex { block_idx, reason } => {
                write!(
                    f,
                    "invalid stored_fields block index entry {block_idx}: {reason}"
                )
            }
            Self::OverlappingBlockSpan {
                block_idx,
                prev_end,
                block_offset,
            } => write!(
                f,
                "stored_fields block {block_idx} overlaps preceding span: offset={block_offset} < prev_end={prev_end}"
            ),
            Self::BlockTooLarge {
                block_idx,
                uncompressed_len,
                max_allowed,
            } => write!(
                f,
                "stored_fields block {block_idx} uncompressed_len ({uncompressed_len}) exceeds max ({max_allowed})"
            ),
            Self::BlockChecksumMismatch {
                block_idx,
                expected,
                actual,
            } => write!(
                f,
                "stored_fields block {block_idx} XXH3-64 mismatch: stored {expected:#018x}, computed {actual:#018x}"
            ),
            Self::ShortRead {
                offset,
                expected,
                actual,
            } => write!(
                f,
                "stored_fields short read at offset {offset}: expected {expected} bytes, got {actual}"
            ),
            Self::DecompressionFailed {
                block_idx,
                codec,
                reason,
            } => write!(
                f,
                "stored_fields block {block_idx} {codec} decompression failed: {reason}"
            ),
            Self::DecompressedLengthMismatch {
                block_idx,
                expected,
                actual,
            } => write!(
                f,
                "stored_fields block {block_idx} decompressed length mismatch: expected {expected}, got {actual}"
            ),
            Self::CorruptBlockPayload { block_idx, reason } => {
                write!(f, "corrupt stored_fields block {block_idx}: {reason}")
            }
            Self::Io { reason } => write!(f, "stored_fields I/O error: {reason}"),
        }
    }
}

impl Error for StoredFieldsError {}

impl From<StoredFieldsError> for QuorixError {
    fn from(err: StoredFieldsError) -> Self {
        match err {
            StoredFieldsError::InvalidConfig { .. }
            | StoredFieldsError::DocCountExceedsLimit { .. }
            | StoredFieldsError::DocumentTooLarge { .. }
            | StoredFieldsError::WrongSectionKind { .. }
            | StoredFieldsError::LayoutOverflow { .. } => Self::IllegalArgument {
                reason: err.to_string(),
            },
            StoredFieldsError::CompressionFailed { .. } => Self::Internal {
                reason: err.to_string(),
                caused_by: None,
            },
            StoredFieldsError::Io { reason } => Self::Io {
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

/// 40-byte Little-Endian Section 7 header (`STORED_FIELDS`, 8B-aligned).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StoredFieldsHeader {
    /// Magic bytes ([`STORED_FIELDS_MAGIC`] = `*b"QSTF"`).
    pub magic: [u8; 4],
    /// Wire format version ([`STORED_FIELDS_FORMAT_VERSION`] = `1`).
    pub format_version: u16,
    /// Block compression codec discriminant ([`StoredCompressionCodec`]).
    pub compression: u8,
    /// Reserved byte (must be zero).
    pub reserved0: u8,
    /// Total number of documents stored in this section (`<= i32::MAX`).
    pub doc_count: u32,
    /// Number of compressed blocks stored in this section.
    pub block_count: u32,
    /// Byte offset of the block index table relative to Section 7 start (`40`).
    pub block_index_offset: u64,
    /// Byte offset of the compressed block data relative to Section 7 start (`40 + block_count * 32`).
    pub data_offset: u64,
    /// Castagnoli CRC32C checksum over header bytes `0..32`.
    pub header_crc32: u32,
    /// Reserved trailing word (must be zero).
    pub reserved1: u32,
}

impl StoredFieldsHeader {
    /// Builds a validated [`StoredFieldsHeader`] and computes `header_crc32`.
    pub fn new(
        compression: StoredCompressionCodec,
        doc_count: u32,
        block_count: u32,
    ) -> Result<Self, StoredFieldsError> {
        validate_header_counts(doc_count, block_count)?;
        let block_index_offset = STORED_FIELDS_HEADER_LEN as u64;
        let index_bytes = u64::from(block_count)
            .checked_mul(BLOCK_INDEX_ENTRY_LEN as u64)
            .ok_or(StoredFieldsError::LayoutOverflow {
                reason: "block index byte length overflow",
            })?;
        let data_offset = block_index_offset.checked_add(index_bytes).ok_or(
            StoredFieldsError::LayoutOverflow {
                reason: "stored fields data_offset overflow",
            },
        )?;

        let mut header = Self {
            magic: STORED_FIELDS_MAGIC,
            format_version: STORED_FIELDS_FORMAT_VERSION,
            compression: compression.as_u8(),
            reserved0: 0,
            doc_count,
            block_count,
            block_index_offset,
            data_offset,
            header_crc32: 0,
            reserved1: 0,
        };
        let encoded = header.to_le_bytes();
        header.header_crc32 = crc32c(&encoded[..HEADER_CRC_PREFIX_LEN]);
        Ok(header)
    }

    /// Serializes this header into its exact 40-byte Little-Endian wire representation.
    #[must_use]
    pub fn to_le_bytes(&self) -> [u8; STORED_FIELDS_HEADER_LEN] {
        let mut out = [0u8; STORED_FIELDS_HEADER_LEN];
        out[0..4].copy_from_slice(&self.magic);
        out[4..6].copy_from_slice(&self.format_version.to_le_bytes());
        out[6] = self.compression;
        out[7] = self.reserved0;
        out[8..12].copy_from_slice(&self.doc_count.to_le_bytes());
        out[12..16].copy_from_slice(&self.block_count.to_le_bytes());
        out[16..24].copy_from_slice(&self.block_index_offset.to_le_bytes());
        out[24..32].copy_from_slice(&self.data_offset.to_le_bytes());
        out[32..36].copy_from_slice(&self.header_crc32.to_le_bytes());
        out[36..40].copy_from_slice(&self.reserved1.to_le_bytes());
        out
    }

    /// Decodes and validates a 40-byte Little-Endian header against `section_len`.
    pub fn decode(
        bytes: &[u8; STORED_FIELDS_HEADER_LEN],
        section_len: u64,
    ) -> Result<Self, StoredFieldsError> {
        if section_len < STORED_FIELDS_HEADER_LEN as u64 {
            return Err(StoredFieldsError::SectionTooShort {
                actual_len: section_len,
                min_len: STORED_FIELDS_HEADER_LEN as u64,
            });
        }

        let magic: [u8; 4] = [bytes[0], bytes[1], bytes[2], bytes[3]];
        if magic != STORED_FIELDS_MAGIC {
            return Err(StoredFieldsError::BadMagic { found: magic });
        }

        let format_version = u16::from_le_bytes([bytes[4], bytes[5]]);
        if format_version != STORED_FIELDS_FORMAT_VERSION {
            return Err(StoredFieldsError::UnsupportedFormatVersion {
                version: format_version,
            });
        }

        let header_crc32 = u32::from_le_bytes([bytes[32], bytes[33], bytes[34], bytes[35]]);
        let actual_crc = crc32c(&bytes[..HEADER_CRC_PREFIX_LEN]);
        if header_crc32 != actual_crc {
            return Err(StoredFieldsError::HeaderCrcMismatch {
                expected: header_crc32,
                actual: actual_crc,
            });
        }

        let compression = bytes[6];
        StoredCompressionCodec::try_from_u8(compression)?;

        let reserved0 = bytes[7];
        if reserved0 != 0 {
            return Err(StoredFieldsError::NonZeroReserved {
                field: "reserved0",
                value: u32::from(reserved0),
            });
        }

        let reserved1 = u32::from_le_bytes([bytes[36], bytes[37], bytes[38], bytes[39]]);
        if reserved1 != 0 {
            return Err(StoredFieldsError::NonZeroReserved {
                field: "reserved1",
                value: reserved1,
            });
        }

        let doc_count = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
        let block_count = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
        validate_header_counts(doc_count, block_count)?;

        let block_index_offset = u64::from_le_bytes([
            bytes[16], bytes[17], bytes[18], bytes[19], bytes[20], bytes[21], bytes[22], bytes[23],
        ]);
        let expected_index_offset = STORED_FIELDS_HEADER_LEN as u64;
        if block_index_offset != expected_index_offset {
            return Err(StoredFieldsError::InvalidHeaderBounds {
                reason: format!(
                    "block_index_offset ({block_index_offset}) must equal {expected_index_offset}"
                ),
            });
        }

        let data_offset = u64::from_le_bytes([
            bytes[24], bytes[25], bytes[26], bytes[27], bytes[28], bytes[29], bytes[30], bytes[31],
        ]);
        let expected_data_offset = u64::from(block_count)
            .checked_mul(BLOCK_INDEX_ENTRY_LEN as u64)
            .and_then(|len| expected_index_offset.checked_add(len))
            .ok_or_else(|| StoredFieldsError::InvalidHeaderBounds {
                reason: "expected data_offset overflow".to_owned(),
            })?;
        if data_offset != expected_data_offset {
            return Err(StoredFieldsError::InvalidHeaderBounds {
                reason: format!(
                    "data_offset ({data_offset}) must equal {expected_data_offset} for block_count={block_count}"
                ),
            });
        }
        if data_offset > section_len {
            return Err(StoredFieldsError::SectionTooShort {
                actual_len: section_len,
                min_len: data_offset,
            });
        }

        Ok(Self {
            magic,
            format_version,
            compression,
            reserved0,
            doc_count,
            block_count,
            block_index_offset,
            data_offset,
            header_crc32,
            reserved1,
        })
    }

    /// Decodes and validates a header from a byte slice that must be exactly 40 bytes.
    pub fn decode_slice(bytes: &[u8], section_len: u64) -> Result<Self, StoredFieldsError> {
        let arr: &[u8; STORED_FIELDS_HEADER_LEN] =
            bytes
                .try_into()
                .map_err(|_| StoredFieldsError::SectionTooShort {
                    actual_len: bytes.len() as u64,
                    min_len: STORED_FIELDS_HEADER_LEN as u64,
                })?;
        Self::decode(arr, section_len)
    }

    /// Returns the validated [`StoredCompressionCodec`] for this section.
    pub fn compression_codec(&self) -> Result<StoredCompressionCodec, StoredFieldsError> {
        StoredCompressionCodec::try_from_u8(self.compression)
    }
}

fn validate_header_counts(doc_count: u32, block_count: u32) -> Result<(), StoredFieldsError> {
    if doc_count > MAX_QSEG_DOC_COUNT {
        return Err(StoredFieldsError::InvalidHeaderBounds {
            reason: format!("doc_count ({doc_count}) exceeds i32::MAX ({MAX_QSEG_DOC_COUNT})"),
        });
    }
    if doc_count == 0 {
        if block_count != 0 {
            return Err(StoredFieldsError::InvalidHeaderBounds {
                reason: format!(
                    "empty section (doc_count=0) must have block_count=0, found {block_count}"
                ),
            });
        }
    } else if block_count == 0 || block_count > doc_count {
        return Err(StoredFieldsError::InvalidHeaderBounds {
            reason: format!(
                "block_count ({block_count}) must be in 1..={doc_count} for doc_count={doc_count}"
            ),
        });
    }
    Ok(())
}

/// 32-byte Little-Endian block index record stored in ascending `first_doc_id` order.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockIndexEntry {
    /// First segment-local `doc_id` stored in this block.
    pub first_doc_id: u32,
    /// Number of consecutive documents stored in this block (`>= 1`).
    pub doc_count: u32,
    /// Byte offset of the compressed block relative to Section 7 start (`>= data_offset`).
    pub block_offset: u64,
    /// Byte length of the compressed block on disk.
    pub compressed_len: u32,
    /// Exact decompressed payload byte length.
    pub uncompressed_len: u32,
    /// `XXH3-64` digest computed over the compressed block bytes on disk.
    pub block_xxh3_64: u64,
}

impl BlockIndexEntry {
    /// Serializes this entry into its exact 32-byte Little-Endian wire representation.
    #[must_use]
    pub fn to_le_bytes(&self) -> [u8; BLOCK_INDEX_ENTRY_LEN] {
        let mut out = [0u8; BLOCK_INDEX_ENTRY_LEN];
        out[0..4].copy_from_slice(&self.first_doc_id.to_le_bytes());
        out[4..8].copy_from_slice(&self.doc_count.to_le_bytes());
        out[8..16].copy_from_slice(&self.block_offset.to_le_bytes());
        out[16..20].copy_from_slice(&self.compressed_len.to_le_bytes());
        out[20..24].copy_from_slice(&self.uncompressed_len.to_le_bytes());
        out[24..32].copy_from_slice(&self.block_xxh3_64.to_le_bytes());
        out
    }

    /// Decodes a 32-byte Little-Endian [`BlockIndexEntry`] without cross-entry validation.
    #[must_use]
    pub fn decode(bytes: &[u8; BLOCK_INDEX_ENTRY_LEN]) -> Self {
        Self {
            first_doc_id: u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
            doc_count: u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]),
            block_offset: u64::from_le_bytes([
                bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14],
                bytes[15],
            ]),
            compressed_len: u32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]),
            uncompressed_len: u32::from_le_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]),
            block_xxh3_64: u64::from_le_bytes([
                bytes[24], bytes[25], bytes[26], bytes[27], bytes[28], bytes[29], bytes[30],
                bytes[31],
            ]),
        }
    }

    /// Returns the exclusive ending `doc_id` (`first_doc_id + doc_count`), if it does not overflow.
    #[must_use]
    pub const fn end_doc_id(&self) -> Option<u32> {
        self.first_doc_id.checked_add(self.doc_count)
    }

    /// Returns the exclusive ending byte offset (`block_offset + compressed_len`), if it does not overflow.
    #[must_use]
    pub const fn block_end_offset(&self) -> Option<u64> {
        self.block_offset.checked_add(self.compressed_len as u64)
    }
}

/// Serializes the 12-byte Little-Endian header preceding a [`StoredCompressionCodec::ZstdDict`]
/// dictionary blob (`[dict_len: u32 LE][dict_xxh3_64: u64 LE]`).
#[must_use]
pub fn encode_zstd_dict_header(dict_len: u32, dict_xxh3_64: u64) -> [u8; ZSTD_DICT_HEADER_LEN] {
    let mut out = [0u8; ZSTD_DICT_HEADER_LEN];
    out[0..4].copy_from_slice(&dict_len.to_le_bytes());
    out[4..12].copy_from_slice(&dict_xxh3_64.to_le_bytes());
    out
}

/// Decodes and bounds-checks the 12-byte header of a [`StoredCompressionCodec::ZstdDict`]
/// dictionary blob located at `data_offset`.
pub fn decode_zstd_dict_header(
    bytes: &[u8; ZSTD_DICT_HEADER_LEN],
    data_offset: u64,
    section_len: u64,
) -> Result<(u32, u64), StoredFieldsError> {
    let dict_len = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    let dict_xxh3_64 = u64::from_le_bytes([
        bytes[4], bytes[5], bytes[6], bytes[7], bytes[8], bytes[9], bytes[10], bytes[11],
    ]);
    if dict_len == 0 {
        return Err(StoredFieldsError::InvalidHeaderBounds {
            reason: "zstd dictionary length must be > 0".to_owned(),
        });
    }
    if (dict_len as usize) > MAX_ZSTD_DICT_BYTES {
        return Err(StoredFieldsError::InvalidHeaderBounds {
            reason: format!(
                "zstd dictionary length ({dict_len}) exceeds MAX_ZSTD_DICT_BYTES ({MAX_ZSTD_DICT_BYTES})"
            ),
        });
    }
    let min_end = data_offset
        .checked_add(ZSTD_DICT_HEADER_LEN as u64)
        .and_then(|o| o.checked_add(u64::from(dict_len)))
        .ok_or(StoredFieldsError::LayoutOverflow {
            reason: "zstd dictionary end offset overflow",
        })?;
    if min_end > section_len {
        return Err(StoredFieldsError::SectionTooShort {
            actual_len: section_len,
            min_len: min_end,
        });
    }
    Ok((dict_len, dict_xxh3_64))
}

/// Validates and slices the shared Zstd dictionary blob from an in-memory QSTF section payload,
/// verifying its `XXH3-64` checksum and ensuring block `0` does not overlap the dictionary bytes.
pub(crate) fn validate_zstd_dict_blob<'a>(
    payload: &'a [u8],
    data_offset: u64,
    entries: &[BlockIndexEntry],
) -> Result<&'a [u8], StoredFieldsError> {
    let section_len = payload.len() as u64;
    let hdr_start =
        usize::try_from(data_offset).map_err(|_| StoredFieldsError::LayoutOverflow {
            reason: "zstd dictionary header offset exceeds usize",
        })?;
    let hdr_end =
        hdr_start
            .checked_add(ZSTD_DICT_HEADER_LEN)
            .ok_or(StoredFieldsError::LayoutOverflow {
                reason: "zstd dictionary header end offset overflow",
            })?;
    let hdr_bytes: &[u8; ZSTD_DICT_HEADER_LEN] = payload
        .get(hdr_start..hdr_end)
        .and_then(|s| s.try_into().ok())
        .ok_or(StoredFieldsError::SectionTooShort {
            actual_len: section_len,
            min_len: hdr_end as u64,
        })?;
    let (dict_len, expected_hash) = decode_zstd_dict_header(hdr_bytes, data_offset, section_len)?;
    let dict_end = hdr_end + dict_len as usize;
    let dict_bytes = payload
        .get(hdr_end..dict_end)
        .ok_or(StoredFieldsError::SectionTooShort {
            actual_len: section_len,
            min_len: dict_end as u64,
        })?;
    let actual_hash = xxhash_rust::xxh3::xxh3_64(dict_bytes);
    if actual_hash != expected_hash {
        return Err(StoredFieldsError::InvalidHeaderBounds {
            reason: format!(
                "zstd dictionary XXH3-64 mismatch: stored {expected_hash:#018x}, computed {actual_hash:#018x}"
            ),
        });
    }
    if let Some(first_entry) = entries.first()
        && first_entry.block_offset < dict_end as u64
    {
        return Err(StoredFieldsError::OverlappingBlockSpan {
            block_idx: 0,
            prev_end: dict_end as u64,
            block_offset: first_entry.block_offset,
        });
    }
    Ok(dict_bytes)
}

/// Validates all block index invariants: contiguous doc ranges, bounds, compression-bomb cap,
/// non-overlapping ascending disk spans, and exact coverage of `0..header.doc_count`.
pub(crate) fn validate_block_index(
    header: &StoredFieldsHeader,
    entries: &[BlockIndexEntry],
    section_len: u64,
    max_uncompressed_block_bytes: usize,
) -> Result<(), StoredFieldsError> {
    let codec = header.compression_codec()?;
    let expected_count = header.block_count as usize;
    if entries.len() != expected_count {
        return Err(StoredFieldsError::InvalidHeaderBounds {
            reason: format!(
                "decoded {} block index entries, header expects {expected_count}",
                entries.len()
            ),
        });
    }

    let max_compressed_bytes = max_uncompressed_block_bytes
        .saturating_add(max_uncompressed_block_bytes / 16)
        .saturating_add(4096);

    let mut expected_first_doc = 0u32;
    let mut prev_block_end = header.data_offset;

    for (block_idx, entry) in entries.iter().enumerate() {
        if entry.doc_count == 0 {
            return Err(StoredFieldsError::InvalidBlockIndex {
                block_idx,
                reason: "block doc_count must be >= 1".to_owned(),
            });
        }
        if entry.first_doc_id != expected_first_doc {
            return Err(StoredFieldsError::InvalidBlockIndex {
                block_idx,
                reason: format!(
                    "expected first_doc_id={expected_first_doc}, found {}",
                    entry.first_doc_id
                ),
            });
        }
        expected_first_doc =
            entry
                .end_doc_id()
                .ok_or_else(|| StoredFieldsError::InvalidBlockIndex {
                    block_idx,
                    reason: "first_doc_id + doc_count overflow".to_owned(),
                })?;

        if entry.compressed_len == 0 || entry.uncompressed_len == 0 {
            return Err(StoredFieldsError::InvalidBlockIndex {
                block_idx,
                reason: format!(
                    "block lengths must be positive (compressed={}, uncompressed={})",
                    entry.compressed_len, entry.uncompressed_len
                ),
            });
        }

        if (entry.uncompressed_len as usize) > max_uncompressed_block_bytes {
            return Err(StoredFieldsError::BlockTooLarge {
                block_idx,
                uncompressed_len: entry.uncompressed_len,
                max_allowed: max_uncompressed_block_bytes,
            });
        }

        let min_uncompressed = if codec == StoredCompressionCodec::ZstdDict {
            // Minimum ZstdDict payload for k docs: k 1-byte length varints + k 1-byte codec tags.
            u64::from(entry.doc_count) * 2
        } else {
            // Minimum payload for k docs: (k + 1) * 4 offset table + k * 1-byte codec tag.
            u64::from(entry.doc_count) * 5 + 4
        };
        if u64::from(entry.uncompressed_len) < min_uncompressed {
            return Err(StoredFieldsError::InvalidBlockIndex {
                block_idx,
                reason: format!(
                    "uncompressed_len ({}) smaller than minimum {min_uncompressed} bytes for {} docs",
                    entry.uncompressed_len, entry.doc_count
                ),
            });
        }

        if (entry.compressed_len as usize) > max_compressed_bytes {
            return Err(StoredFieldsError::InvalidBlockIndex {
                block_idx,
                reason: format!(
                    "compressed_len ({}) exceeds bound ({max_compressed_bytes})",
                    entry.compressed_len
                ),
            });
        }

        if codec == StoredCompressionCodec::None && entry.compressed_len != entry.uncompressed_len {
            return Err(StoredFieldsError::InvalidBlockIndex {
                block_idx,
                reason: format!(
                    "uncompressed codec requires compressed_len ({}) == uncompressed_len ({})",
                    entry.compressed_len, entry.uncompressed_len
                ),
            });
        }

        if entry.block_offset < header.data_offset {
            return Err(StoredFieldsError::InvalidBlockIndex {
                block_idx,
                reason: format!(
                    "block_offset ({}) precedes data_offset ({})",
                    entry.block_offset, header.data_offset
                ),
            });
        }

        let block_end =
            entry
                .block_end_offset()
                .ok_or_else(|| StoredFieldsError::InvalidBlockIndex {
                    block_idx,
                    reason: "block_offset + compressed_len overflow".to_owned(),
                })?;

        if block_end > section_len {
            return Err(StoredFieldsError::InvalidBlockIndex {
                block_idx,
                reason: format!(
                    "block span ends at {block_end}, exceeding section_len {section_len}"
                ),
            });
        }

        if entry.block_offset < prev_block_end {
            return Err(StoredFieldsError::OverlappingBlockSpan {
                block_idx,
                prev_end: prev_block_end,
                block_offset: entry.block_offset,
            });
        }
        prev_block_end = block_end;
    }

    if expected_first_doc != header.doc_count {
        return Err(StoredFieldsError::InvalidHeaderBounds {
            reason: format!(
                "block index covers 0..{expected_first_doc}, header declares doc_count={}",
                header.doc_count
            ),
        });
    }

    Ok(())
}

enum DecodedBlockLayout<'a> {
    OffsetTable {
        raw: &'a [u8],
        payload_start: usize,
    },
    VarintLengths {
        payload: &'a [u8],
        /// Prefix sums of record lengths (`len == doc_count + 1`, `offsets[0] == 0`).
        offsets: Vec<usize>,
    },
}

/// Validated zero-copy view over a decompressed stored-fields block payload.
pub(crate) struct DecodedBlock<'a> {
    layout: DecodedBlockLayout<'a>,
    doc_count: usize,
}

impl<'a> DecodedBlock<'a> {
    /// Dispatches block decoding according to the section compression codec.
    pub(crate) fn parse_for_codec(
        raw: &'a [u8],
        doc_count: u32,
        block_idx: usize,
        codec: StoredCompressionCodec,
    ) -> Result<Self, StoredFieldsError> {
        if codec == StoredCompressionCodec::ZstdDict {
            Self::parse_varint_lengths(raw, doc_count, block_idx)
        } else {
            Self::parse(raw, doc_count, block_idx)
        }
    }

    /// Validates the `(doc_count + 1)`-element Little-Endian `u32` offset table at the start of `raw`.
    pub(crate) fn parse(
        raw: &'a [u8],
        doc_count: u32,
        block_idx: usize,
    ) -> Result<Self, StoredFieldsError> {
        let count = doc_count as usize;
        if count == 0 {
            return Err(StoredFieldsError::CorruptBlockPayload {
                block_idx,
                reason: "block doc_count must be >= 1".to_owned(),
            });
        }

        let table_bytes = count
            .checked_add(1)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| StoredFieldsError::CorruptBlockPayload {
                block_idx,
                reason: "offset table byte length overflow".to_owned(),
            })?;

        if table_bytes > raw.len() {
            return Err(StoredFieldsError::CorruptBlockPayload {
                block_idx,
                reason: format!(
                    "offset table ({table_bytes} bytes) exceeds block payload ({} bytes)",
                    raw.len()
                ),
            });
        }

        let payload_len = raw.len() - table_bytes;
        let first = read_u32_le(raw, 0);
        if first != 0 {
            return Err(StoredFieldsError::CorruptBlockPayload {
                block_idx,
                reason: format!("offsets[0] must be 0, found {first}"),
            });
        }

        let mut prev = 0u32;
        for i in 1..=count {
            let next = read_u32_le(raw, i * 4);
            if next <= prev {
                return Err(StoredFieldsError::CorruptBlockPayload {
                    block_idx,
                    reason: format!(
                        "offsets[{i}] ({next}) must be strictly greater than offsets[{}] ({prev})",
                        i - 1
                    ),
                });
            }
            if (next as usize) > payload_len {
                return Err(StoredFieldsError::CorruptBlockPayload {
                    block_idx,
                    reason: format!("offsets[{i}] ({next}) exceeds payload length ({payload_len})"),
                });
            }
            prev = next;
        }

        if (prev as usize) != payload_len {
            return Err(StoredFieldsError::CorruptBlockPayload {
                block_idx,
                reason: format!(
                    "offsets[{count}] ({prev}) must equal payload length ({payload_len})"
                ),
            });
        }

        Ok(Self {
            layout: DecodedBlockLayout::OffsetTable {
                raw,
                payload_start: table_bytes,
            },
            doc_count: count,
        })
    }

    /// Validates a `ZstdDict` block laid out as `[doc_count LEB128 u32 record lengths][concatenated records]`.
    pub(crate) fn parse_varint_lengths(
        raw: &'a [u8],
        doc_count: u32,
        block_idx: usize,
    ) -> Result<Self, StoredFieldsError> {
        let count = doc_count as usize;
        if count == 0 {
            return Err(StoredFieldsError::CorruptBlockPayload {
                block_idx,
                reason: "block doc_count must be >= 1".to_owned(),
            });
        }
        // Each record needs at least 1 byte for its varint length and 1 byte for its codec tag.
        let min_bytes =
            count
                .checked_mul(2)
                .ok_or_else(|| StoredFieldsError::CorruptBlockPayload {
                    block_idx,
                    reason: "varint block doc_count overflow".to_owned(),
                })?;
        if min_bytes > raw.len() {
            return Err(StoredFieldsError::CorruptBlockPayload {
                block_idx,
                reason: format!(
                    "block payload ({} bytes) smaller than minimum {min_bytes} bytes for {count} varint records",
                    raw.len()
                ),
            });
        }

        let mut offsets = Vec::with_capacity(count + 1);
        offsets.push(0);
        let mut pos = 0usize;
        let mut total_payload = 0usize;

        for i in 0..count {
            let (len_u32, used) = decode_varint_u32(&raw[pos..]).map_err(|err| {
                StoredFieldsError::CorruptBlockPayload {
                    block_idx,
                    reason: format!("invalid length varint for doc {i}: {err}"),
                }
            })?;
            pos = pos
                .checked_add(used)
                .ok_or_else(|| StoredFieldsError::CorruptBlockPayload {
                    block_idx,
                    reason: "varint cursor overflow".to_owned(),
                })?;
            if len_u32 == 0 {
                return Err(StoredFieldsError::CorruptBlockPayload {
                    block_idx,
                    reason: format!("record length for doc {i} must be >= 1"),
                });
            }
            let len_usize =
                usize::try_from(len_u32).map_err(|_| StoredFieldsError::CorruptBlockPayload {
                    block_idx,
                    reason: format!("record length {len_u32} for doc {i} exceeds usize"),
                })?;
            total_payload = total_payload.checked_add(len_usize).ok_or_else(|| {
                StoredFieldsError::CorruptBlockPayload {
                    block_idx,
                    reason: format!("record length sum overflow at doc {i}"),
                }
            })?;
            offsets.push(total_payload);
        }

        let payload = &raw[pos..];
        if total_payload != payload.len() {
            return Err(StoredFieldsError::CorruptBlockPayload {
                block_idx,
                reason: format!(
                    "varint record lengths sum ({total_payload}) does not match remaining payload length ({})",
                    payload.len()
                ),
            });
        }

        Ok(Self {
            layout: DecodedBlockLayout::VarintLengths { payload, offsets },
            doc_count: count,
        })
    }

    /// Returns the concatenated encoded records (`[tag, payload...]` each) of this block and the
    /// `doc_count + 1` record boundaries into them, starting at `0`.
    pub(crate) fn encoded_records(
        &self,
        block_idx: usize,
    ) -> Result<(&'a [u8], Vec<u32>), StoredFieldsError> {
        let too_large = || StoredFieldsError::CorruptBlockPayload {
            block_idx,
            reason: "record boundary exceeds u32::MAX".to_owned(),
        };
        match &self.layout {
            DecodedBlockLayout::OffsetTable { raw, payload_start } => {
                let offsets = (0..=self.doc_count)
                    .map(|i| read_u32_le(raw, i * 4))
                    .collect();
                Ok((&raw[*payload_start..], offsets))
            }
            DecodedBlockLayout::VarintLengths { payload, offsets } => {
                let offsets = offsets
                    .iter()
                    .map(|&o| u32::try_from(o).map_err(|_| too_large()))
                    .collect::<Result<Vec<u32>, _>>()?;
                Ok((payload, offsets))
            }
        }
    }

    /// Extracts the decoded `_source` slice for `local_idx` (`0..doc_count`) within this block.
    pub(crate) fn get_doc(
        &self,
        local_idx: usize,
        block_idx: usize,
    ) -> Result<Option<&'a [u8]>, StoredFieldsError> {
        if local_idx >= self.doc_count {
            return Err(StoredFieldsError::CorruptBlockPayload {
                block_idx,
                reason: format!(
                    "local doc index {local_idx} out of range (doc_count={})",
                    self.doc_count
                ),
            });
        }
        let entry = match &self.layout {
            DecodedBlockLayout::OffsetTable { raw, payload_start } => {
                let start = read_u32_le(raw, local_idx * 4) as usize;
                let end = read_u32_le(raw, (local_idx + 1) * 4) as usize;
                &raw[payload_start + start..payload_start + end]
            }
            DecodedBlockLayout::VarintLengths { payload, offsets } => {
                let start = offsets[local_idx];
                let end = offsets[local_idx + 1];
                &payload[start..end]
            }
        };
        let Some((&tag, rest)) = entry.split_first() else {
            return Err(StoredFieldsError::CorruptBlockPayload {
                block_idx,
                reason: format!("doc {local_idx} has empty encoded entry"),
            });
        };

        match tag {
            SOURCE_CODEC_ABSENT => {
                if rest.is_empty() {
                    Ok(None)
                } else {
                    Err(StoredFieldsError::CorruptBlockPayload {
                        block_idx,
                        reason: format!(
                            "absent source tag 0x00 for doc {local_idx} has {} unexpected trailing bytes",
                            rest.len()
                        ),
                    })
                }
            }
            SOURCE_CODEC_RAW_UTF8 => Ok(Some(rest)),
            other => Err(StoredFieldsError::UnsupportedSourceCodec { tag: other }),
        }
    }
}

#[inline]
fn read_u32_le(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stored_fields_codec_mappings_and_tags() {
        assert_eq!(
            StoredCompressionCodec::default(),
            StoredCompressionCodec::Lz4
        );
        assert_eq!(
            StoredCompressionCodec::None.qseg_codec_flag(),
            CODEC_FLAG_NONE
        );
        assert_eq!(
            StoredCompressionCodec::Lz4.qseg_codec_flag(),
            CODEC_FLAG_LZ4
        );
        assert_eq!(
            StoredCompressionCodec::Zstd.qseg_codec_flag(),
            CODEC_FLAG_ZSTD
        );
        assert_eq!(
            StoredCompressionCodec::ZstdDict.qseg_codec_flag(),
            CODEC_FLAG_ZSTD
        );
        assert_eq!(
            StoredCompressionCodec::Lz4Dict.qseg_codec_flag(),
            CODEC_FLAG_LZ4
        );
        assert!(StoredCompressionCodec::Lz4Dict.has_dictionary());
        assert!(StoredCompressionCodec::ZstdDict.has_dictionary());
        assert!(!StoredCompressionCodec::Lz4.has_dictionary());
        for codec in [
            StoredCompressionCodec::None,
            StoredCompressionCodec::Lz4,
            StoredCompressionCodec::Zstd,
            StoredCompressionCodec::ZstdDict,
            StoredCompressionCodec::Lz4Dict,
        ] {
            assert_eq!(
                StoredCompressionCodec::try_from_u8(codec.as_u8()),
                Ok(codec)
            );
            assert_eq!(StoredCompressionCodec::try_from(codec.as_u8()), Ok(codec));
            assert_eq!(codec.to_string(), codec.name());
        }
        assert!(matches!(
            StoredCompressionCodec::try_from_u8(9),
            Err(StoredFieldsError::UnsupportedCompressionCodec { raw: 9 })
        ));
        assert_eq!(
            SourceCodecTag::try_from_u8(SOURCE_CODEC_RAW_UTF8),
            Ok(SourceCodecTag::RawUtf8Json)
        );
        assert_eq!(SourceCodecTag::RawUtf8Json.as_u8(), 0x01);
        assert!(matches!(
            SourceCodecTag::try_from_u8(0x02),
            Err(StoredFieldsError::UnsupportedSourceCodec { tag: 0x02 })
        ));
    }

    #[test]
    fn stored_fields_header_and_entry_round_trip() {
        let header = StoredFieldsHeader::new(StoredCompressionCodec::Lz4, 50, 10).expect("header");
        let bytes = header.to_le_bytes();
        let section_len = 40 + 10 * 32 + 128;
        let decoded = StoredFieldsHeader::decode(&bytes, section_len).expect("decode");
        assert_eq!(decoded, header);
        assert_eq!(decoded.block_index_offset, 40);
        assert_eq!(decoded.data_offset, 40 + 10 * 32);
        assert_eq!(decoded.compression_codec(), Ok(StoredCompressionCodec::Lz4));

        let entry = BlockIndexEntry {
            first_doc_id: 5,
            doc_count: 7,
            block_offset: 360,
            compressed_len: 111,
            uncompressed_len: 222,
            block_xxh3_64: 0x0123_4567_89ab_cdef,
        };
        assert_eq!(BlockIndexEntry::decode(&entry.to_le_bytes()), entry);
        assert_eq!(entry.end_doc_id(), Some(12));
        assert_eq!(entry.block_end_offset(), Some(471));
    }

    #[test]
    fn stored_fields_header_rejects_corruption() {
        let valid = StoredFieldsHeader::new(StoredCompressionCodec::None, 1, 1).expect("header");
        let raw = valid.to_le_bytes();
        let section_len = 40 + 32 + 10;

        // Short section length.
        assert!(matches!(
            StoredFieldsHeader::decode(&raw, 39),
            Err(StoredFieldsError::SectionTooShort { .. })
        ));

        // Bad magic.
        let mut bad_magic = raw;
        bad_magic[0] = b'X';
        assert!(matches!(
            StoredFieldsHeader::decode(&bad_magic, section_len),
            Err(StoredFieldsError::BadMagic { .. })
        ));

        // Bad version.
        let mut bad_ver = raw;
        bad_ver[4..6].copy_from_slice(&2u16.to_le_bytes());
        assert!(matches!(
            StoredFieldsHeader::decode(&bad_ver, section_len),
            Err(StoredFieldsError::UnsupportedFormatVersion { version: 2 })
        ));

        // Bit-flip caught by CRC32C.
        let mut bad_crc = raw;
        bad_crc[8] ^= 0x01;
        assert!(matches!(
            StoredFieldsHeader::decode(&bad_crc, section_len),
            Err(StoredFieldsError::HeaderCrcMismatch { .. })
        ));

        // Recomputed CRC catches reserved fields, codec, and bounds.
        let with_crc = |mut buf: [u8; STORED_FIELDS_HEADER_LEN]| {
            let crc = crc32c(&buf[..HEADER_CRC_PREFIX_LEN]);
            buf[32..36].copy_from_slice(&crc.to_le_bytes());
            buf
        };

        let mut bad_codec = raw;
        bad_codec[6] = 99;
        assert!(matches!(
            StoredFieldsHeader::decode(&with_crc(bad_codec), section_len),
            Err(StoredFieldsError::UnsupportedCompressionCodec { raw: 99 })
        ));

        let mut bad_res0 = raw;
        bad_res0[7] = 1;
        assert!(matches!(
            StoredFieldsHeader::decode(&with_crc(bad_res0), section_len),
            Err(StoredFieldsError::NonZeroReserved {
                field: "reserved0",
                value: 1
            })
        ));

        let mut bad_res1 = raw;
        bad_res1[36..40].copy_from_slice(&7u32.to_le_bytes());
        assert!(matches!(
            StoredFieldsHeader::decode(&with_crc(bad_res1), section_len),
            Err(StoredFieldsError::NonZeroReserved {
                field: "reserved1",
                value: 7
            })
        ));

        let mut bad_idx_off = raw;
        bad_idx_off[16..24].copy_from_slice(&48u64.to_le_bytes());
        assert!(matches!(
            StoredFieldsHeader::decode(&with_crc(bad_idx_off), section_len),
            Err(StoredFieldsError::InvalidHeaderBounds { .. })
        ));

        let mut bad_data_off = raw;
        bad_data_off[24..32].copy_from_slice(&80u64.to_le_bytes());
        assert!(matches!(
            StoredFieldsHeader::decode(&with_crc(bad_data_off), section_len),
            Err(StoredFieldsError::InvalidHeaderBounds { .. })
        ));
    }

    #[test]
    fn stored_fields_block_index_and_decoded_block_validation() {
        let header = StoredFieldsHeader::new(StoredCompressionCodec::None, 3, 2).expect("header");
        let e0 = BlockIndexEntry {
            first_doc_id: 0,
            doc_count: 2,
            block_offset: header.data_offset,
            compressed_len: 20,
            uncompressed_len: 20,
            block_xxh3_64: 1,
        };
        let e1 = BlockIndexEntry {
            first_doc_id: 2,
            doc_count: 1,
            block_offset: header.data_offset + 20,
            compressed_len: 10,
            uncompressed_len: 10,
            block_xxh3_64: 2,
        };
        let section_len = header.data_offset + 30;
        validate_block_index(&header, &[e0, e1], section_len, 1024).expect("valid index");

        // Overlapping span.
        let mut overlap = e1;
        overlap.block_offset = header.data_offset + 19;
        assert!(matches!(
            validate_block_index(&header, &[e0, overlap], section_len, 1024),
            Err(StoredFieldsError::OverlappingBlockSpan { block_idx: 1, .. })
        ));

        // Decompression bomb cap.
        assert!(matches!(
            validate_block_index(&header, &[e0, e1], section_len, 19),
            Err(StoredFieldsError::BlockTooLarge {
                block_idx: 0,
                uncompressed_len: 20,
                max_allowed: 19
            })
        ));

        // Non-contiguous doc range.
        let mut gapped = e1;
        gapped.first_doc_id = 3;
        assert!(matches!(
            validate_block_index(&header, &[e0, gapped], section_len, 1024),
            Err(StoredFieldsError::InvalidBlockIndex { block_idx: 1, .. })
        ));

        // DecodedBlock valid + corrupt tags.
        let mut block = Vec::new();
        for off in [0u32, 3, 4] {
            block.extend_from_slice(&off.to_le_bytes());
        }
        block.extend_from_slice(&[SOURCE_CODEC_RAW_UTF8, b'{', b'}', SOURCE_CODEC_ABSENT]);
        let decoded = DecodedBlock::parse(&block, 2, 0).expect("parse block");
        assert_eq!(decoded.get_doc(0, 0), Ok(Some(&b"{}"[..])));
        assert_eq!(decoded.get_doc(1, 0), Ok(None));

        // Non-empty 0x00 entry.
        let mut bad_absent = Vec::new();
        for off in [0u32, 2] {
            bad_absent.extend_from_slice(&off.to_le_bytes());
        }
        bad_absent.extend_from_slice(&[SOURCE_CODEC_ABSENT, b'x']);
        let decoded_bad = DecodedBlock::parse(&bad_absent, 1, 0).expect("offsets valid");
        assert!(matches!(
            decoded_bad.get_doc(0, 0),
            Err(StoredFieldsError::CorruptBlockPayload { .. })
        ));

        // Unknown tag 0x02.
        let mut bad_tag = Vec::new();
        for off in [0u32, 2] {
            bad_tag.extend_from_slice(&off.to_le_bytes());
        }
        bad_tag.extend_from_slice(&[0x02, b'x']);
        let decoded_tag = DecodedBlock::parse(&bad_tag, 1, 0).expect("offsets valid");
        assert!(matches!(
            decoded_tag.get_doc(0, 0),
            Err(StoredFieldsError::UnsupportedSourceCodec { tag: 0x02 })
        ));
    }

    #[test]
    fn decoded_block_varint_lengths_valid_and_corrupt() {
        use crate::postings::encode_varint_u32;

        let mut block = Vec::new();
        encode_varint_u32(3, &mut block);
        encode_varint_u32(1, &mut block);
        block.extend_from_slice(&[SOURCE_CODEC_RAW_UTF8, b'{', b'}', SOURCE_CODEC_ABSENT]);

        let decoded = DecodedBlock::parse_for_codec(&block, 2, 0, StoredCompressionCodec::ZstdDict)
            .expect("parse varint block");
        assert_eq!(decoded.get_doc(0, 0), Ok(Some(&b"{}"[..])));
        assert_eq!(decoded.get_doc(1, 0), Ok(None));

        // Truncated varint length (high continuation bit set at EOF).
        let truncated = [0x80u8, 0x80];
        assert!(matches!(
            DecodedBlock::parse_varint_lengths(&truncated, 1, 0),
            Err(StoredFieldsError::CorruptBlockPayload { .. })
        ));

        // Lengths overflowing remaining block payload.
        let mut overflow = Vec::new();
        encode_varint_u32(10, &mut overflow);
        overflow.extend_from_slice(&[SOURCE_CODEC_RAW_UTF8, b'a']);
        assert!(matches!(
            DecodedBlock::parse_varint_lengths(&overflow, 1, 0),
            Err(StoredFieldsError::CorruptBlockPayload { .. })
        ));

        // Zero record length rejected.
        let zero_len = [0x00u8, SOURCE_CODEC_ABSENT];
        assert!(matches!(
            DecodedBlock::parse_varint_lengths(&zero_len, 1, 0),
            Err(StoredFieldsError::CorruptBlockPayload { .. })
        ));

        // Trailing unreferenced bytes rejected.
        let mut trailing = Vec::new();
        encode_varint_u32(1, &mut trailing);
        trailing.extend_from_slice(&[SOURCE_CODEC_ABSENT, 0xFF]);
        assert!(matches!(
            DecodedBlock::parse_varint_lengths(&trailing, 1, 0),
            Err(StoredFieldsError::CorruptBlockPayload { .. })
        ));
    }
}
