//! `.qseg` Section 3 (`POSITIONS_OFFSETS`) writer and zero-allocation streaming reader
//!.
//!
//! # Binary Layout (Little-Endian, SIMD-BP128 + `VINT_TAIL` streams)
//! ```text
//! [0..32]     PositionsHeader (32B, CRC32C over 0..24, payload XXH3-64 over 32..EOF)
//! [32..EOF]   Immutable per-term streams referenced by TermPositionsMeta:
//!               - pos_delta stream (always present when Positions/Offsets & total_term_freq > 0)
//!               - start_utf16_delta stream (present only when IndexOptions::Offsets)
//!               - span_len (end_utf16 - start_utf16) stream (present only when IndexOptions::Offsets)
//! ```
//!
//! Each stream encodes every full 128-occurrence chunk as `[bit_width: u8][packed: bit_width * 16 B]`
//! via [`Bp128Codec::pack_raw`], followed by `< 128` trailing occurrences encoded as unsigned LEB128
//! varints via [`encode_varint_u32`]. Skipping whole 128-occurrence blocks advances in O(1) by
//! inspecting only the 1-byte `bit_width` header without unpacking payloads.

use std::error::Error;
use std::fmt;
use std::fs::File;
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::mem::{align_of, offset_of, size_of};
use std::path::PathBuf;

use quorix_common::QuorixError;
use quorix_storage::crc32c;
use xxhash_rust::xxh3::{Xxh3, xxh3_64};

use crate::postings::{
    BLOCK_LEN, Bp128Codec, Bp128Error, MAX_BIT_WIDTH, MAX_ENCODED_BYTES, VarintError,
    decode_varint_u32, encode_varint_u32, encoded_bytes,
};
use crate::qseg::{
    MAX_QSEG_DOC_COUNT, QsegError, QsegReader, QsegWriter, SECTION_COPY_BUF_BYTES, SectionFile,
    SectionKind, TempFileGuard,
};

/// 4-byte magic prefix for Zstd-1 wrapped Section 3 (`POSITIONS_OFFSETS`) payload (`QPOZ`).
pub const POSITIONS_ZSTD_MAGIC: [u8; 4] = *b"QPOZ";

/// Wire version for `QPOZ`.
pub const POSITIONS_ZSTD_VERSION: u16 = 1;

/// Fixed byte length of the `QPOZ` wrapper header (`magic[4] + ver[2] + flags[2] + raw_len[4] + crc32[4]`).
pub const POSITIONS_ZSTD_HEADER_LEN: usize = 16;

/// Default Zstd compression level for `QPOZ` positions payloads.
pub const POSITIONS_ZSTD_LEVEL: i32 = 1;

/// Wraps a raw `QPOS` positions section in `QPOZ` if Zstd-1 saves bytes; otherwise returns `raw`.
pub fn maybe_compress_positions_zstd(raw: Vec<u8>) -> Vec<u8> {
    if raw.len() < 256 {
        return raw;
    }
    let Ok(raw_len_u32) = u32::try_from(raw.len()) else {
        return raw;
    };
    let Ok(comp) = zstd::bulk::compress(&raw, POSITIONS_ZSTD_LEVEL) else {
        return raw;
    };
    if POSITIONS_ZSTD_HEADER_LEN + comp.len() >= raw.len() {
        return raw;
    }
    let mut out = Vec::with_capacity(POSITIONS_ZSTD_HEADER_LEN + comp.len());
    out.extend_from_slice(&POSITIONS_ZSTD_MAGIC);
    out.extend_from_slice(&POSITIONS_ZSTD_VERSION.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&raw_len_u32.to_le_bytes());
    let crc = crc32c(&out[..12]);
    out.extend_from_slice(&crc.to_le_bytes());
    out.extend_from_slice(&comp);
    out
}

/// Transparently decodes `QPOZ` (Zstd-1 wrapped `QPOS`) or returns raw `QPOS` bytes borrowed.
pub fn decode_positions_bytes(bytes: &[u8]) -> Result<std::borrow::Cow<'_, [u8]>, PositionsError> {
    if bytes.get(..4) != Some(&POSITIONS_ZSTD_MAGIC[..]) {
        return Ok(std::borrow::Cow::Borrowed(bytes));
    }
    if bytes.len() < POSITIONS_ZSTD_HEADER_LEN {
        return Err(PositionsError::SectionTooShort {
            actual_len: bytes.len(),
            min_len: POSITIONS_ZSTD_HEADER_LEN,
        });
    }
    let version = u16::from_le_bytes([bytes[4], bytes[5]]);
    let flags = u16::from_le_bytes([bytes[6], bytes[7]]);
    let raw_len = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
    let stored_crc = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
    if version != POSITIONS_ZSTD_VERSION || flags != 0 {
        return Err(PositionsError::UnsupportedVersion { version });
    }
    let actual_crc = crc32c(&bytes[..12]);
    if stored_crc != actual_crc {
        return Err(PositionsError::HeaderCrcMismatch {
            expected: stored_crc,
            actual: actual_crc,
        });
    }
    let decoded =
        zstd::bulk::decompress(&bytes[POSITIONS_ZSTD_HEADER_LEN..], raw_len).map_err(|_| {
            PositionsError::CorruptStream {
                reason: "QPOZ Zstd decompression failed",
            }
        })?;
    if decoded.len() != raw_len {
        return Err(PositionsError::CorruptStream {
            reason: "QPOZ decompressed length mismatch",
        });
    }
    Ok(std::borrow::Cow::Owned(decoded))
}

/// 4-byte identifier at the start of Section 3 (`POSITIONS_OFFSETS`) v1.
pub const POSITIONS_SECTION_MAGIC: [u8; 4] = *b"QPOS";

/// Wire format version for Section 3 (`POSITIONS_OFFSETS`) v1.
pub const POSITIONS_SECTION_VERSION: u16 = 1;

/// Fixed byte length of [`PositionsHeader`] (`32` bytes, 8B-aligned).
pub const POSITIONS_HEADER_LEN: usize = 32;

/// Byte length of the CRC32C-covered prefix of [`PositionsHeader`] (`0..24`).
const HEADER_CRC_PREFIX_LEN: usize = 24;

const _: () = {
    assert!(POSITIONS_HEADER_LEN == 32);

    assert!(size_of::<PositionsHeader>() == POSITIONS_HEADER_LEN);
    assert!(align_of::<PositionsHeader>() == 8);
    assert!(offset_of!(PositionsHeader, magic) == 0);
    assert!(offset_of!(PositionsHeader, version) == 4);
    assert!(offset_of!(PositionsHeader, reserved0) == 6);
    assert!(offset_of!(PositionsHeader, term_count) == 8);
    assert!(offset_of!(PositionsHeader, reserved1) == 12);
    assert!(offset_of!(PositionsHeader, payload_xxh3_64) == 16);
    assert!(offset_of!(PositionsHeader, header_crc32) == 24);
    assert!(offset_of!(PositionsHeader, reserved2) == 28);
};

/// OpenSearch/Lucene-compatible inverted-index storage granularity for a field.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum IndexOptions {
    /// Only document IDs are indexed (`0` bytes emitted in Section 3).
    Docs = 0,
    /// Document IDs and term frequencies are indexed (`0` bytes emitted in Section 3).
    Freqs = 1,
    /// Document IDs, frequencies, and token positions are indexed.
    Positions = 2,
    /// Document IDs, frequencies, token positions, and UTF-16 character offsets are indexed.
    Offsets = 3,
}

impl IndexOptions {
    /// Returns the wire discriminant byte (`0..=3`).
    #[must_use]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    /// Parses a wire discriminant byte into [`IndexOptions`].
    pub fn try_from_u8(raw: u8) -> Result<Self, PositionsError> {
        match raw {
            0 => Ok(Self::Docs),
            1 => Ok(Self::Freqs),
            2 => Ok(Self::Positions),
            3 => Ok(Self::Offsets),
            _ => Err(PositionsError::UnsupportedIndexOptions { raw }),
        }
    }

    /// Returns `true` when token positions are stored (`Positions` or `Offsets`).
    #[must_use]
    pub const fn has_positions(self) -> bool {
        matches!(self, Self::Positions | Self::Offsets)
    }

    /// Returns `true` when UTF-16 highlight offsets are stored (`Offsets`).
    #[must_use]
    pub const fn has_offsets(self) -> bool {
        matches!(self, Self::Offsets)
    }
}

impl TryFrom<u8> for IndexOptions {
    type Error = PositionsError;

    fn try_from(raw: u8) -> Result<Self, Self::Error> {
        Self::try_from_u8(raw)
    }
}

impl fmt::Display for IndexOptions {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = match self {
            Self::Docs => "docs",
            Self::Freqs => "freqs",
            Self::Positions => "positions",
            Self::Offsets => "offsets",
        };
        f.write_str(name)
    }
}

/// Single term occurrence within a document carrying position and optional UTF-16 span offsets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PositionOccurrence {
    /// Document-local token position (non-decreasing within a document; repeats allowed for `pos_inc == 0`).
    pub position: u32,
    /// Optional inclusive start offset in UTF-16 code units.
    pub start_utf16: Option<u32>,
    /// Optional exclusive end offset in UTF-16 code units.
    pub end_utf16: Option<u32>,
}

impl PositionOccurrence {
    /// Constructs a position-only occurrence with no UTF-16 offsets.
    #[must_use]
    pub const fn position_only(position: u32) -> Self {
        Self {
            position,
            start_utf16: None,
            end_utf16: None,
        }
    }

    /// Constructs an occurrence carrying both position and UTF-16 `[start_utf16, end_utf16)`.
    #[must_use]
    pub const fn with_offsets(position: u32, start_utf16: u32, end_utf16: u32) -> Self {
        Self {
            position,
            start_utf16: Some(start_utf16),
            end_utf16: Some(end_utf16),
        }
    }
}

/// 32-byte Little-Endian Section 3 (`POSITIONS_OFFSETS`) v1 header.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PositionsHeader {
    /// Magic bytes ([`POSITIONS_SECTION_MAGIC`] = `*b"QPOS"`).
    pub magic: [u8; 4],
    /// Wire format version ([`POSITIONS_SECTION_VERSION`] = `1`).
    pub version: u16,
    /// Reserved half-word (must be zero).
    pub reserved0: u16,
    /// Number of terms recorded through [`PositionsSectionWriter::write_term`].
    pub term_count: u32,
    /// Reserved word (must be zero).
    pub reserved1: u32,
    /// `XXH3-64` digest computed over section payload bytes `32..EOF`.
    pub payload_xxh3_64: u64,
    /// Castagnoli CRC32C checksum over header bytes `0..24`.
    pub header_crc32: u32,
    /// Reserved trailing word (must be zero).
    pub reserved2: u32,
}

impl PositionsHeader {
    /// Constructs a validated [`PositionsHeader`] and computes its Castagnoli `header_crc32`.
    #[must_use]
    pub fn new(term_count: u32, payload_xxh3_64: u64) -> Self {
        let mut header = Self {
            magic: POSITIONS_SECTION_MAGIC,
            version: POSITIONS_SECTION_VERSION,
            reserved0: 0,
            term_count,
            reserved1: 0,
            payload_xxh3_64,
            header_crc32: 0,
            reserved2: 0,
        };
        let encoded = header.to_le_bytes();
        header.header_crc32 = crc32c(&encoded[..HEADER_CRC_PREFIX_LEN]);
        header
    }

    /// Serializes this header into its exact 32-byte Little-Endian wire representation.
    #[must_use]
    pub fn to_le_bytes(&self) -> [u8; POSITIONS_HEADER_LEN] {
        let mut out = [0u8; POSITIONS_HEADER_LEN];
        out[0..4].copy_from_slice(&self.magic);
        out[4..6].copy_from_slice(&self.version.to_le_bytes());
        out[6..8].copy_from_slice(&self.reserved0.to_le_bytes());
        out[8..12].copy_from_slice(&self.term_count.to_le_bytes());
        out[12..16].copy_from_slice(&self.reserved1.to_le_bytes());
        out[16..24].copy_from_slice(&self.payload_xxh3_64.to_le_bytes());
        out[24..28].copy_from_slice(&self.header_crc32.to_le_bytes());
        out[28..32].copy_from_slice(&self.reserved2.to_le_bytes());
        out
    }

    /// Decodes and validates a 32-byte Little-Endian [`PositionsHeader`].
    pub fn decode(bytes: &[u8; POSITIONS_HEADER_LEN]) -> Result<Self, PositionsError> {
        let magic = [bytes[0], bytes[1], bytes[2], bytes[3]];
        if magic != POSITIONS_SECTION_MAGIC {
            return Err(PositionsError::BadMagic { found: magic });
        }

        let version = u16::from_le_bytes([bytes[4], bytes[5]]);
        if version != POSITIONS_SECTION_VERSION {
            return Err(PositionsError::UnsupportedVersion { version });
        }

        let header_crc32 = u32::from_le_bytes([bytes[24], bytes[25], bytes[26], bytes[27]]);
        let actual_crc = crc32c(&bytes[..HEADER_CRC_PREFIX_LEN]);
        if header_crc32 != actual_crc {
            return Err(PositionsError::HeaderCrcMismatch {
                expected: header_crc32,
                actual: actual_crc,
            });
        }

        let reserved0 = u16::from_le_bytes([bytes[6], bytes[7]]);
        if reserved0 != 0 {
            return Err(PositionsError::NonZeroReserved {
                field: "reserved0",
                value: u32::from(reserved0),
            });
        }
        let reserved1 = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
        if reserved1 != 0 {
            return Err(PositionsError::NonZeroReserved {
                field: "reserved1",
                value: reserved1,
            });
        }
        let reserved2 = u32::from_le_bytes([bytes[28], bytes[29], bytes[30], bytes[31]]);
        if reserved2 != 0 {
            return Err(PositionsError::NonZeroReserved {
                field: "reserved2",
                value: reserved2,
            });
        }

        let term_count = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
        let payload_xxh3_64 = u64::from_le_bytes([
            bytes[16], bytes[17], bytes[18], bytes[19], bytes[20], bytes[21], bytes[22], bytes[23],
        ]);

        Ok(Self {
            magic,
            version,
            reserved0,
            term_count,
            reserved1,
            payload_xxh3_64,
            header_crc32,
            reserved2,
        })
    }
}

/// Metadata returned by [`PositionsSectionWriter::write_term`] locating a term's streams inside
/// Section 3 (`POSITIONS_OFFSETS`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TermPositionsMeta {
    /// Storage granularity used when encoding this term.
    pub index_options: IndexOptions,
    /// Total number of occurrences across all documents containing this term.
    pub total_term_freq: u64,
    /// Section-relative start byte offset of the position-delta stream (`0` if empty).
    pub pos_offset: u64,
    /// Byte length of the position-delta stream (`0` for `Docs`/`Freqs` or empty).
    pub pos_len: u64,
    /// Section-relative start byte offset of the UTF-16 `start_delta` stream (`0` if absent).
    pub start_offsets_offset: u64,
    /// Byte length of the UTF-16 `start_delta` stream (`0` unless `Offsets` and non-empty).
    pub start_offsets_len: u64,
    /// Section-relative start byte offset of the UTF-16 `span_len` stream (`0` if absent).
    pub len_offsets_offset: u64,
    /// Byte length of the UTF-16 `span_len` stream (`0` unless `Offsets` and non-empty).
    pub len_offsets_len: u64,
}

impl TermPositionsMeta {
    /// Returns `true` if this term stores token positions.
    #[must_use]
    pub const fn has_positions(&self) -> bool {
        self.index_options.has_positions()
    }

    /// Returns `true` if this term stores UTF-16 highlight offsets.
    #[must_use]
    pub const fn has_offsets(&self) -> bool {
        self.index_options.has_offsets()
    }
}

/// Errors produced by Section 3 (`POSITIONS_OFFSETS`) encoding, opening, or streaming decode.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PositionsError {
    /// Document ID exceeded `i32::MAX`.
    DocIdOutOfRange {
        /// Offending document ID.
        doc_id: u32,
    },
    /// Document IDs were not strictly ascending across a term's postings.
    NonMonotonicDocId {
        /// Previous document ID.
        prev_doc_id: u32,
        /// Offending document ID.
        doc_id: u32,
    },
    /// Token position decreased within a single document.
    NonMonotonicPosition {
        /// Document containing the invalid sequence.
        doc_id: u32,
        /// Previous token position within `doc_id`.
        prev_position: u32,
        /// Offending token position.
        position: u32,
    },
    /// UTF-16 offsets were missing, inverted (`end < start`), or decreased within a document.
    InvalidOffsets {
        /// Document containing the invalid offsets.
        doc_id: u32,
        /// Short diagnostic description.
        reason: &'static str,
    },
    /// Unrecognized [`IndexOptions`] discriminant byte.
    UnsupportedIndexOptions {
        /// Raw discriminant observed.
        raw: u8,
    },
    /// Attempted to open a [`PositionsReader`] for a term indexed with `Docs` or `Freqs`.
    PositionsNotIndexed {
        /// Term's configured [`IndexOptions`].
        index_options: IndexOptions,
    },
    /// `.qseg` bundle did not contain Section 3 (`POSITIONS_OFFSETS`).
    MissingPositionsSection,
    /// Requested `skip_occurrences` count exceeded remaining occurrences in the term stream.
    SkipOutOfBounds {
        /// Skip count requested.
        requested: u64,
        /// Occurrences remaining in the stream.
        remaining: u64,
    },
    /// Checked arithmetic overflowed while computing layout offsets or term frequency totals.
    LayoutOverflow {
        /// Diagnostic description.
        reason: &'static str,
    },
    /// Section byte slice was shorter than the 32-byte header.
    SectionTooShort {
        /// Actual slice length in bytes.
        actual_len: usize,
        /// Minimum required byte length.
        min_len: usize,
    },
    /// Header magic bytes did not match [`POSITIONS_SECTION_MAGIC`].
    BadMagic {
        /// Observed 4-byte magic.
        found: [u8; 4],
    },
    /// Header format version is unsupported.
    UnsupportedVersion {
        /// Observed version value.
        version: u16,
    },
    /// Castagnoli CRC32C over header bytes `0..24` did not match `header_crc32`.
    HeaderCrcMismatch {
        /// Stored CRC32C checksum.
        expected: u32,
        /// Recomputed CRC32C checksum.
        actual: u32,
    },
    /// A reserved header field contained non-zero bits.
    NonZeroReserved {
        /// Name of the offending field.
        field: &'static str,
        /// Non-zero value observed on disk.
        value: u32,
    },
    /// Payload `XXH3-64` digest over bytes `32..EOF` did not match the header checksum.
    PayloadChecksumMismatch {
        /// Stored `XXH3-64` digest.
        expected: u64,
        /// Recomputed `XXH3-64` digest.
        actual: u64,
    },
    /// [`TermPositionsMeta`] offsets or lengths were inconsistent with section bounds or mode.
    InvalidTermMeta {
        /// Short diagnostic description.
        reason: &'static str,
    },
    /// Encoded `SIMD-BP128` block carried a `bit_width > 32`.
    InvalidBitWidth {
        /// Invalid bit width byte observed.
        bit_width: u8,
    },
    /// Encoded stream ended before all expected values were read or skipped.
    TruncatedStream {
        /// Name of the truncated stream (`"positions"`, `"start_offsets"`, or `"len_offsets"`).
        stream: &'static str,
    },
    /// Encoded stream contained trailing garbage or inconsistent framing.
    CorruptStream {
        /// Short diagnostic description.
        reason: &'static str,
    },
    /// Unexpected end of occurrence stream while reading a document.
    UnexpectedEof,
    /// Decoded position delta accumulation overflowed `u32`.
    PositionOverflow,
    /// Decoded UTF-16 offset delta or span addition overflowed `u32`.
    OffsetOverflow,
    /// Underlying `SIMD-BP128` codec error.
    Bp128(Bp128Error),
    /// Underlying varint codec error.
    Varint(VarintError),
    /// Disk I/O error while streaming Section 3 to a temporary file.
    Io {
        /// Underlying OS error description.
        reason: String,
    },
}

impl fmt::Display for PositionsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DocIdOutOfRange { doc_id } => write!(
                f,
                "positions doc_id {doc_id} exceeds MAX_QSEG_DOC_COUNT ({MAX_QSEG_DOC_COUNT})"
            ),
            Self::NonMonotonicDocId {
                prev_doc_id,
                doc_id,
            } => write!(
                f,
                "positions doc_ids must be strictly ascending: prev={prev_doc_id}, next={doc_id}"
            ),
            Self::NonMonotonicPosition {
                doc_id,
                prev_position,
                position,
            } => write!(
                f,
                "position decreased in doc {doc_id}: prev={prev_position}, next={position}"
            ),
            Self::InvalidOffsets { doc_id, reason } => {
                write!(f, "invalid UTF-16 offsets in doc {doc_id}: {reason}")
            }
            Self::UnsupportedIndexOptions { raw } => {
                write!(f, "unsupported IndexOptions discriminant {raw}")
            }
            Self::PositionsNotIndexed { index_options } => write!(
                f,
                "positions are not stored for term indexed with '{index_options}'"
            ),
            Self::MissingPositionsSection => {
                f.write_str(".qseg bundle is missing Section 3 (POSITIONS_OFFSETS)")
            }
            Self::SkipOutOfBounds {
                requested,
                remaining,
            } => write!(
                f,
                "cannot skip {requested} occurrences; only {remaining} remain in stream"
            ),
            Self::LayoutOverflow { reason } => write!(f, "positions layout overflow: {reason}"),
            Self::SectionTooShort {
                actual_len,
                min_len,
            } => write!(
                f,
                "POSITIONS_OFFSETS section too short: {actual_len} bytes (minimum {min_len})"
            ),
            Self::BadMagic { found } => {
                write!(f, "invalid POSITIONS_OFFSETS header magic {found:02x?}")
            }
            Self::UnsupportedVersion { version } => {
                write!(f, "unsupported POSITIONS_OFFSETS format version {version}")
            }
            Self::HeaderCrcMismatch { expected, actual } => write!(
                f,
                "POSITIONS_OFFSETS header CRC32C mismatch: stored {expected:#010x}, computed {actual:#010x}"
            ),
            Self::NonZeroReserved { field, value } => write!(
                f,
                "POSITIONS_OFFSETS reserved field '{field}' must be zero, found {value:#x}"
            ),
            Self::PayloadChecksumMismatch { expected, actual } => write!(
                f,
                "POSITIONS_OFFSETS payload XXH3-64 mismatch: stored {expected:#018x}, computed {actual:#018x}"
            ),
            Self::InvalidTermMeta { reason } => write!(f, "invalid TermPositionsMeta: {reason}"),
            Self::InvalidBitWidth { bit_width } => {
                write!(
                    f,
                    "invalid SIMD-BP128 bit width {bit_width}; expected 0..=32"
                )
            }
            Self::TruncatedStream { stream } => {
                write!(f, "truncated POSITIONS_OFFSETS {stream} stream")
            }
            Self::CorruptStream { reason } => write!(f, "corrupt positions stream: {reason}"),
            Self::UnexpectedEof => f.write_str("unexpected EOF in positions occurrence stream"),
            Self::PositionOverflow => f.write_str("position delta accumulation overflowed u32"),
            Self::OffsetOverflow => f.write_str("UTF-16 offset delta or span overflowed u32"),
            Self::Bp128(err) => write!(f, "BP128 error: {err}"),
            Self::Varint(err) => write!(f, "varint error: {err}"),
            Self::Io { reason } => write!(f, "positions I/O error: {reason}"),
        }
    }
}

impl Error for PositionsError {}

impl From<Bp128Error> for PositionsError {
    fn from(err: Bp128Error) -> Self {
        Self::Bp128(err)
    }
}

impl From<VarintError> for PositionsError {
    fn from(err: VarintError) -> Self {
        Self::Varint(err)
    }
}

impl From<PositionsError> for QuorixError {
    fn from(err: PositionsError) -> Self {
        match err {
            PositionsError::DocIdOutOfRange { .. }
            | PositionsError::NonMonotonicDocId { .. }
            | PositionsError::NonMonotonicPosition { .. }
            | PositionsError::InvalidOffsets { .. }
            | PositionsError::UnsupportedIndexOptions { .. }
            | PositionsError::PositionsNotIndexed { .. }
            | PositionsError::MissingPositionsSection
            | PositionsError::SkipOutOfBounds { .. }
            | PositionsError::LayoutOverflow { .. } => Self::IllegalArgument {
                reason: err.to_string(),
            },
            PositionsError::Bp128(e) => Self::from(e),
            PositionsError::Varint(e) => Self::from(e),
            PositionsError::Io { reason } => Self::Io {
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

/// Encodes a flat `u32` sequence into full 128-value `SIMD-BP128` blocks + `VINT_TAIL`.
fn encode_u32_stream(
    codec: &Bp128Codec,
    values: &[u32],
    base_offset: u64,
    out: &mut Vec<u8>,
) -> Result<(u64, u64), PositionsError> {
    let offset =
        base_offset
            .checked_add(out.len() as u64)
            .ok_or(PositionsError::LayoutOverflow {
                reason: "positions stream offset overflowed u64",
            })?;
    let mut packed = [0u8; MAX_ENCODED_BYTES];

    let (chunks, remainder) = values.as_chunks::<BLOCK_LEN>();
    for chunk in chunks {
        let (bit_width, written) = codec.pack_raw(chunk, &mut packed)?;
        out.push(bit_width);
        out.extend_from_slice(&packed[..written]);
    }
    for &val in remainder {
        encode_varint_u32(val, out);
    }

    let len = base_offset
        .checked_add(out.len() as u64)
        .and_then(|end| end.checked_sub(offset))
        .ok_or(PositionsError::LayoutOverflow {
            reason: "positions stream length overflowed u64",
        })?;
    Ok((offset, len))
}

const POS_OFFSET_MEM_CAP_BYTES: usize = 512 * 1024;

struct PositionsSpill {
    out: BufWriter<File>,
    guard: TempFileGuard,
    base_offset: u64,
    payload_hasher: Xxh3,
    start_buf: Vec<u8>,
    len_buf: Vec<u8>,
    copy_buf: Vec<u8>,
    // Reused across every term so `begin_term` does not zero 1.5 KiB on the stack per term.
    pos_blk: [u32; BLOCK_LEN],
    start_blk: [u32; BLOCK_LEN],
    len_blk: [u32; BLOCK_LEN],
    tail_buf: Vec<u8>,
}

fn sibling_stream_temp_path(main_path: &std::path::Path, suffix: &str) -> PathBuf {
    let base = main_path.to_string_lossy();
    let stem = base.strip_suffix(".tmp").unwrap_or(&base);
    PathBuf::from(format!("{stem}_{suffix}.tmp"))
}

fn append_offset_bytes(
    buf: &mut Vec<u8>,
    file_opt: &mut Option<(BufWriter<File>, TempFileGuard)>,
    main_path: &std::path::Path,
    suffix: &str,
    bytes: &[u8],
) -> Result<(), PositionsError> {
    if bytes.is_empty() {
        return Ok(());
    }
    if file_opt.is_none() && buf.len().saturating_add(bytes.len()) > POS_OFFSET_MEM_CAP_BYTES {
        let guard = TempFileGuard::new(sibling_stream_temp_path(main_path, suffix));
        let file = File::create(guard.path()).map_err(|err| PositionsError::Io {
            reason: err.to_string(),
        })?;
        let mut out = BufWriter::with_capacity(SECTION_COPY_BUF_BYTES, file);
        if !buf.is_empty() {
            out.write_all(buf).map_err(|err| PositionsError::Io {
                reason: err.to_string(),
            })?;
            buf.clear();
        }
        *file_opt = Some((out, guard));
    }
    if let Some((out, _)) = file_opt.as_mut() {
        out.write_all(bytes).map_err(|err| PositionsError::Io {
            reason: err.to_string(),
        })?;
    } else {
        buf.extend_from_slice(bytes);
    }
    Ok(())
}

/// Tracks remaining occurrences per document so delta overflow checks reset at doc boundaries.
#[derive(Clone, Copy)]
struct DocTfCursor<'a> {
    tfs: &'a [u32],
    idx: usize,
    rem: u32,
}

impl<'a> DocTfCursor<'a> {
    fn new(tfs: &'a [u32]) -> Self {
        let mut c = Self {
            tfs,
            idx: 0,
            rem: 0,
        };
        c.advance_empty();
        c
    }

    #[inline]
    fn advance_empty(&mut self) {
        while self.rem == 0 {
            if let Some(&tf) = self.tfs.get(self.idx) {
                self.idx += 1;
                self.rem = tf;
            } else {
                break;
            }
        }
    }

    fn skip(&mut self, mut n: u64) {
        while n > 0 {
            if self.rem == 0 {
                self.advance_empty();
                if self.rem == 0 {
                    return;
                }
            }
            let take = (self.rem as u64).min(n) as u32;
            self.rem -= take;
            n -= u64::from(take);
        }
        if self.rem == 0 {
            self.advance_empty();
        }
    }

    /// Consumes one occurrence; returns `true` when this occurrence finishes the current doc.
    #[inline]
    fn step(&mut self) -> bool {
        if self.rem == 0 {
            self.advance_empty();
        }
        if self.rem > 0 {
            self.rem -= 1;
        }
        if self.rem == 0 {
            self.advance_empty();
            true
        } else {
            false
        }
    }
}

/// Appends one term-segment raw position delta stream into `blk` + `write_raw`.
///
/// Only whole 128-occurrence BP128 blocks at an aligned output position (`blk_len_in == 0`) are
/// copied verbatim. Whole copied blocks are not unpacked because write-time encoding validates
/// every delta and the section `XXH3-64` checksum guards against corruption; unpacking them here
/// would defeat the copy fast path. A crafted-but-checksummed full block (or a single doc
/// overflowing across a skipped block boundary) is still caught on decode in
/// [`PositionsReader::next_occurrence`].
///
/// Every decoded delta (unaligned full blocks when `blk_len_in != 0` and trailing varints) is
/// checked per document for `u32` running-sum overflow via `doc_tfs`.
fn append_pos_delta_stream(
    codec: &Bp128Codec,
    src: &[u8],
    total_count: u64,
    doc_tfs: &[u32],
    blk: &mut [u32; BLOCK_LEN],
    blk_len_in: usize,
    mut write_raw: impl FnMut(&[u8]) -> Result<(), PositionsError>,
) -> Result<usize, PositionsError> {
    let full_blocks = (total_count / BLOCK_LEN as u64) as usize;
    let rem = (total_count % BLOCK_LEN as u64) as usize;
    let mut cursor = 0usize;
    let mut blk_len = blk_len_in;
    let mut tf_cursor = DocTfCursor::new(doc_tfs);
    let mut prev_pos = 0u32;

    if blk_len == 0 && full_blocks > 0 {
        for _ in 0..full_blocks {
            let &bit_width = src.get(cursor).ok_or(PositionsError::TruncatedStream {
                stream: "positions",
            })?;
            if bit_width > MAX_BIT_WIDTH {
                return Err(PositionsError::InvalidBitWidth { bit_width });
            }
            let block_bytes = encoded_bytes(bit_width);
            let next = cursor
                .checked_add(1 + block_bytes)
                .filter(|&end| end <= src.len())
                .ok_or(PositionsError::TruncatedStream {
                    stream: "positions",
                })?;
            cursor = next;
        }
        write_raw(&src[..cursor])?;
        tf_cursor.skip(full_blocks as u64 * BLOCK_LEN as u64);
    } else if full_blocks > 0 {
        let mut decoded = [0u32; BLOCK_LEN];
        let mut packed = [0u8; 1 + MAX_ENCODED_BYTES];
        for _ in 0..full_blocks {
            let &bit_width = src.get(cursor).ok_or(PositionsError::TruncatedStream {
                stream: "positions",
            })?;
            if bit_width > MAX_BIT_WIDTH {
                return Err(PositionsError::InvalidBitWidth { bit_width });
            }
            let payload_start = cursor + 1;
            let block_bytes = encoded_bytes(bit_width);
            let payload_end = payload_start
                .checked_add(block_bytes)
                .filter(|&end| end <= src.len())
                .ok_or(PositionsError::TruncatedStream {
                    stream: "positions",
                })?;
            let used =
                codec.unpack_raw(bit_width, &src[payload_start..payload_end], &mut decoded)?;
            debug_assert_eq!(used, block_bytes);
            cursor = payload_end;

            for &delta in &decoded {
                prev_pos = prev_pos
                    .checked_add(delta)
                    .ok_or(PositionsError::PositionOverflow)?;
                if tf_cursor.step() {
                    prev_pos = 0;
                }
            }

            let take = BLOCK_LEN - blk_len;
            blk[blk_len..BLOCK_LEN].copy_from_slice(&decoded[..take]);
            let (bw, written) = codec.pack_raw(blk, &mut packed[1..])?;
            packed[0] = bw;
            write_raw(&packed[..1 + written])?;
            let left = BLOCK_LEN - take;
            if left > 0 {
                blk[..left].copy_from_slice(&decoded[take..]);
            }
            blk_len = left;
        }
    }

    if rem > 0 {
        let mut packed = [0u8; 1 + MAX_ENCODED_BYTES];
        for _ in 0..rem {
            let slice = src.get(cursor..).ok_or(PositionsError::TruncatedStream {
                stream: "positions",
            })?;
            if slice.is_empty() {
                return Err(PositionsError::TruncatedStream {
                    stream: "positions",
                });
            }
            let (val, used) = decode_varint_u32(slice)?;
            cursor += used;
            prev_pos = prev_pos
                .checked_add(val)
                .ok_or(PositionsError::PositionOverflow)?;
            if tf_cursor.step() {
                prev_pos = 0;
            }
            blk[blk_len] = val;
            blk_len += 1;
            if blk_len == BLOCK_LEN {
                let (bw, written) = codec.pack_raw(blk, &mut packed[1..])?;
                packed[0] = bw;
                write_raw(&packed[..1 + written])?;
                blk_len = 0;
            }
        }
    }

    if cursor != src.len() {
        return Err(PositionsError::CorruptStream {
            reason: "unexpected trailing bytes in stream",
        });
    }
    Ok(blk_len)
}

/// Appends paired `start_offsets` and `len_offsets` raw delta streams in lockstep so every
/// decoded occurrence is checked for both `prev_start + start_delta` and `start + span_len`
/// overflow without allocating a temporary `start` buffer.
///
/// Whole 128-occurrence BP128 blocks at an aligned output position (`blk_len_in == 0`) are copied
/// verbatim for the same reason as [`append_pos_delta_stream`].
#[allow(clippy::too_many_arguments)]
fn append_offset_delta_streams(
    codec: &Bp128Codec,
    start_src: &[u8],
    len_src: &[u8],
    total_count: u64,
    doc_tfs: &[u32],
    start_blk: &mut [u32; BLOCK_LEN],
    len_blk: &mut [u32; BLOCK_LEN],
    blk_len_in: usize,
    mut write_start: impl FnMut(&[u8]) -> Result<(), PositionsError>,
    mut write_len: impl FnMut(&[u8]) -> Result<(), PositionsError>,
) -> Result<usize, PositionsError> {
    let full_blocks = (total_count / BLOCK_LEN as u64) as usize;
    let rem = (total_count % BLOCK_LEN as u64) as usize;
    let mut s_cursor = 0usize;
    let mut l_cursor = 0usize;
    let mut blk_len = blk_len_in;
    let mut tf_cursor = DocTfCursor::new(doc_tfs);
    let mut prev_start = 0u32;

    if blk_len == 0 && full_blocks > 0 {
        for _ in 0..full_blocks {
            let &s_bw = start_src
                .get(s_cursor)
                .ok_or(PositionsError::TruncatedStream {
                    stream: "start_offsets",
                })?;
            if s_bw > MAX_BIT_WIDTH {
                return Err(PositionsError::InvalidBitWidth { bit_width: s_bw });
            }
            let s_bytes = encoded_bytes(s_bw);
            s_cursor = s_cursor
                .checked_add(1 + s_bytes)
                .filter(|&end| end <= start_src.len())
                .ok_or(PositionsError::TruncatedStream {
                    stream: "start_offsets",
                })?;

            let &l_bw = len_src
                .get(l_cursor)
                .ok_or(PositionsError::TruncatedStream {
                    stream: "len_offsets",
                })?;
            if l_bw > MAX_BIT_WIDTH {
                return Err(PositionsError::InvalidBitWidth { bit_width: l_bw });
            }
            let l_bytes = encoded_bytes(l_bw);
            l_cursor = l_cursor
                .checked_add(1 + l_bytes)
                .filter(|&end| end <= len_src.len())
                .ok_or(PositionsError::TruncatedStream {
                    stream: "len_offsets",
                })?;
        }
        write_start(&start_src[..s_cursor])?;
        write_len(&len_src[..l_cursor])?;
        tf_cursor.skip(full_blocks as u64 * BLOCK_LEN as u64);
    } else if full_blocks > 0 {
        let mut s_decoded = [0u32; BLOCK_LEN];
        let mut l_decoded = [0u32; BLOCK_LEN];
        let mut packed = [0u8; 1 + MAX_ENCODED_BYTES];
        for _ in 0..full_blocks {
            let &s_bw = start_src
                .get(s_cursor)
                .ok_or(PositionsError::TruncatedStream {
                    stream: "start_offsets",
                })?;
            if s_bw > MAX_BIT_WIDTH {
                return Err(PositionsError::InvalidBitWidth { bit_width: s_bw });
            }
            let s_start = s_cursor + 1;
            let s_bytes = encoded_bytes(s_bw);
            let s_end = s_start
                .checked_add(s_bytes)
                .filter(|&end| end <= start_src.len())
                .ok_or(PositionsError::TruncatedStream {
                    stream: "start_offsets",
                })?;
            let s_used = codec.unpack_raw(s_bw, &start_src[s_start..s_end], &mut s_decoded)?;
            debug_assert_eq!(s_used, s_bytes);
            s_cursor = s_end;

            let &l_bw = len_src
                .get(l_cursor)
                .ok_or(PositionsError::TruncatedStream {
                    stream: "len_offsets",
                })?;
            if l_bw > MAX_BIT_WIDTH {
                return Err(PositionsError::InvalidBitWidth { bit_width: l_bw });
            }
            let l_start = l_cursor + 1;
            let l_bytes = encoded_bytes(l_bw);
            let l_end = l_start
                .checked_add(l_bytes)
                .filter(|&end| end <= len_src.len())
                .ok_or(PositionsError::TruncatedStream {
                    stream: "len_offsets",
                })?;
            let l_used = codec.unpack_raw(l_bw, &len_src[l_start..l_end], &mut l_decoded)?;
            debug_assert_eq!(l_used, l_bytes);
            l_cursor = l_end;

            for (&start_delta, &span_len) in s_decoded.iter().zip(&l_decoded) {
                let start = prev_start
                    .checked_add(start_delta)
                    .ok_or(PositionsError::OffsetOverflow)?;
                let _end = start
                    .checked_add(span_len)
                    .ok_or(PositionsError::OffsetOverflow)?;
                prev_start = if tf_cursor.step() { 0 } else { start };
            }

            let take = BLOCK_LEN - blk_len;
            start_blk[blk_len..BLOCK_LEN].copy_from_slice(&s_decoded[..take]);
            let (bw, written) = codec.pack_raw(start_blk, &mut packed[1..])?;
            packed[0] = bw;
            write_start(&packed[..1 + written])?;

            len_blk[blk_len..BLOCK_LEN].copy_from_slice(&l_decoded[..take]);
            let (bw, written) = codec.pack_raw(len_blk, &mut packed[1..])?;
            packed[0] = bw;
            write_len(&packed[..1 + written])?;

            let left = BLOCK_LEN - take;
            if left > 0 {
                start_blk[..left].copy_from_slice(&s_decoded[take..]);
                len_blk[..left].copy_from_slice(&l_decoded[take..]);
            }
            blk_len = left;
        }
    }

    if rem > 0 {
        let mut packed = [0u8; 1 + MAX_ENCODED_BYTES];
        for _ in 0..rem {
            let s_slice = start_src
                .get(s_cursor..)
                .ok_or(PositionsError::TruncatedStream {
                    stream: "start_offsets",
                })?;
            if s_slice.is_empty() {
                return Err(PositionsError::TruncatedStream {
                    stream: "start_offsets",
                });
            }
            let (start_delta, s_used) = decode_varint_u32(s_slice)?;
            s_cursor += s_used;

            let l_slice = len_src
                .get(l_cursor..)
                .ok_or(PositionsError::TruncatedStream {
                    stream: "len_offsets",
                })?;
            if l_slice.is_empty() {
                return Err(PositionsError::TruncatedStream {
                    stream: "len_offsets",
                });
            }
            let (span_len, l_used) = decode_varint_u32(l_slice)?;
            l_cursor += l_used;

            let start = prev_start
                .checked_add(start_delta)
                .ok_or(PositionsError::OffsetOverflow)?;
            let _end = start
                .checked_add(span_len)
                .ok_or(PositionsError::OffsetOverflow)?;
            prev_start = if tf_cursor.step() { 0 } else { start };

            start_blk[blk_len] = start_delta;
            len_blk[blk_len] = span_len;
            blk_len += 1;
            if blk_len == BLOCK_LEN {
                let (bw, written) = codec.pack_raw(start_blk, &mut packed[1..])?;
                packed[0] = bw;
                write_start(&packed[..1 + written])?;

                let (bw, written) = codec.pack_raw(len_blk, &mut packed[1..])?;
                packed[0] = bw;
                write_len(&packed[..1 + written])?;
                blk_len = 0;
            }
        }
    }

    if s_cursor != start_src.len() || l_cursor != len_src.len() {
        return Err(PositionsError::CorruptStream {
            reason: "unexpected trailing bytes in stream",
        });
    }
    Ok(blk_len)
}

fn append_offset_block(
    buf: &mut Vec<u8>,
    file_opt: &mut Option<(BufWriter<File>, TempFileGuard)>,
    main_path: &std::path::Path,
    suffix: &str,
    bit_width: u8,
    packed: &[u8],
) -> Result<(), PositionsError> {
    let needed = 1usize.saturating_add(packed.len());
    if file_opt.is_none() && buf.len().saturating_add(needed) > POS_OFFSET_MEM_CAP_BYTES {
        let guard = TempFileGuard::new(sibling_stream_temp_path(main_path, suffix));
        let file = File::create(guard.path()).map_err(|err| PositionsError::Io {
            reason: err.to_string(),
        })?;
        let mut out = BufWriter::with_capacity(SECTION_COPY_BUF_BYTES, file);
        if !buf.is_empty() {
            out.write_all(buf).map_err(|err| PositionsError::Io {
                reason: err.to_string(),
            })?;
            buf.clear();
        }
        *file_opt = Some((out, guard));
    }
    if let Some((out, _)) = file_opt.as_mut() {
        out.write_all(&[bit_width])
            .map_err(|err| PositionsError::Io {
                reason: err.to_string(),
            })?;
        out.write_all(packed).map_err(|err| PositionsError::Io {
            reason: err.to_string(),
        })?;
    } else {
        buf.push(bit_width);
        buf.extend_from_slice(packed);
    }
    Ok(())
}

fn write_and_hash(
    spill: &mut PositionsSpill,
    flushed_len: &mut u64,
    bytes: &[u8],
) -> Result<(), PositionsError> {
    if bytes.is_empty() {
        return Ok(());
    }
    spill
        .out
        .write_all(bytes)
        .map_err(|err| PositionsError::Io {
            reason: err.to_string(),
        })?;
    spill.payload_hasher.update(bytes);
    *flushed_len = flushed_len.saturating_add(bytes.len() as u64);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn flush_offset_stream(
    out: &mut BufWriter<File>,
    payload_hasher: &mut Xxh3,
    flushed_len: &mut u64,
    buf: &mut Vec<u8>,
    file_opt: &mut Option<(BufWriter<File>, TempFileGuard)>,
    copy_buf: &mut [u8],
    tail_buf: &mut Vec<u8>,
    rem: &[u32],
) -> Result<(u64, u64), PositionsError> {
    let offset = *flushed_len;
    if let Some((mut fw, fg)) = file_opt.take() {
        fw.flush().map_err(|err| PositionsError::Io {
            reason: err.to_string(),
        })?;
        drop(fw);
        let mut src = File::open(fg.path()).map_err(|err| PositionsError::Io {
            reason: err.to_string(),
        })?;
        loop {
            let n = src.read(copy_buf).map_err(|err| PositionsError::Io {
                reason: err.to_string(),
            })?;
            if n == 0 {
                break;
            }
            out.write_all(&copy_buf[..n])
                .map_err(|err| PositionsError::Io {
                    reason: err.to_string(),
                })?;
            payload_hasher.update(&copy_buf[..n]);
            *flushed_len = flushed_len.saturating_add(n as u64);
        }
        drop(src);
        drop(fg);
    } else if !buf.is_empty() {
        out.write_all(buf).map_err(|err| PositionsError::Io {
            reason: err.to_string(),
        })?;
        payload_hasher.update(buf);
        *flushed_len = flushed_len.saturating_add(buf.len() as u64);
        buf.clear();
    }
    if !rem.is_empty() {
        tail_buf.clear();
        for &val in rem {
            encode_varint_u32(val, tail_buf);
        }
        out.write_all(tail_buf).map_err(|err| PositionsError::Io {
            reason: err.to_string(),
        })?;
        payload_hasher.update(tail_buf);
        *flushed_len = flushed_len.saturating_add(tail_buf.len() as u64);
    }
    let len = flushed_len
        .checked_sub(offset)
        .ok_or(PositionsError::LayoutOverflow {
            reason: "positions stream length overflowed u64",
        })?;
    Ok((offset, len))
}

/// Streaming single-term encoder for a file-backed [`PositionsSectionWriter`].
///
/// Packs `pos_deltas` straight into the section spill file in 128-occurrence BP128 blocks and
/// buffers `start_deltas`/`span_lens` up to [`POS_OFFSET_MEM_CAP_BYTES`] before spilling to
/// sibling `.tmp` files, keeping heap usage bounded even for stopword terms with tens of millions
/// of occurrences.
pub struct PositionsTermStream<'a> {
    writer: &'a mut PositionsSectionWriter,
    index_options: IndexOptions,
    store_positions: bool,
    store_offsets: bool,
    prev_doc_id: Option<u32>,
    total_term_freq: u64,
    pos_offset: u64,
    blk_len: usize,
    start_file: Option<(BufWriter<File>, TempFileGuard)>,
    len_file: Option<(BufWriter<File>, TempFileGuard)>,
}

impl PositionsTermStream<'_> {
    /// Appends every occurrence of one all-live input segment's term directly from its encoded
    /// Section 3 streams without decoding to absolute [`PositionOccurrence`] structs.
    ///
    /// Whole 128-occurrence BP128 blocks are copied verbatim when the output sits on a block
    /// boundary (`blk_len == 0`). When a preceding source left a partial (< 128) block, or for
    /// this source's varint tail, values are decoded straight to raw deltas, checked per document
    /// against `u32` overflow using `doc_tfs`, and repacked.
    pub fn append_term_raw(
        &mut self,
        src_section: &PositionsSectionReader<'_>,
        meta: &TermPositionsMeta,
        first_doc_id: u32,
        last_doc_id: u32,
        doc_tfs: &[u32],
    ) -> Result<(), PositionsError> {
        if first_doc_id > last_doc_id || last_doc_id > MAX_QSEG_DOC_COUNT {
            return Err(PositionsError::DocIdOutOfRange {
                doc_id: last_doc_id,
            });
        }
        if let Some(prev) = self.prev_doc_id
            && first_doc_id <= prev
        {
            return Err(PositionsError::NonMonotonicDocId {
                prev_doc_id: prev,
                doc_id: first_doc_id,
            });
        }
        if !meta.index_options.has_positions() {
            return Err(PositionsError::PositionsNotIndexed {
                index_options: meta.index_options,
            });
        }
        if self.store_offsets && !meta.index_options.has_offsets() {
            return Err(PositionsError::InvalidTermMeta {
                reason: "source term lacks offset streams required for IndexOptions::Offsets",
            });
        }
        let tf_sum: u64 = doc_tfs.iter().map(|&tf| u64::from(tf)).sum();
        if tf_sum != meta.total_term_freq {
            return Err(PositionsError::InvalidTermMeta {
                reason: "doc_tfs sum does not match total_term_freq",
            });
        }
        let next_ttf = self
            .total_term_freq
            .checked_add(meta.total_term_freq)
            .ok_or(PositionsError::LayoutOverflow {
                reason: "total_term_freq overflowed u64",
            })?;
        self.prev_doc_id = Some(last_doc_id);
        self.total_term_freq = next_ttf;
        if !self.store_positions || meta.total_term_freq == 0 {
            return Ok(());
        }

        let pos_slice = src_section.stream_slice(
            meta.pos_offset,
            meta.pos_len,
            meta.total_term_freq,
            "positions",
        )?;
        let (start_slice, len_slice) = if self.store_offsets {
            (
                Some(src_section.stream_slice(
                    meta.start_offsets_offset,
                    meta.start_offsets_len,
                    meta.total_term_freq,
                    "start_offsets",
                )?),
                Some(src_section.stream_slice(
                    meta.len_offsets_offset,
                    meta.len_offsets_len,
                    meta.total_term_freq,
                    "len_offsets",
                )?),
            )
        } else {
            (None, None)
        };

        let spill = self
            .writer
            .spill
            .as_mut()
            .expect("PositionsTermStream requires a spilled writer");
        let codec = &self.writer.codec;
        let flushed_len = &mut self.writer.flushed_len;
        let new_blk_len = append_pos_delta_stream(
            codec,
            pos_slice,
            meta.total_term_freq,
            doc_tfs,
            &mut spill.pos_blk,
            self.blk_len,
            |bytes| {
                if bytes.is_empty() {
                    return Ok(());
                }
                spill
                    .out
                    .write_all(bytes)
                    .map_err(|err| PositionsError::Io {
                        reason: err.to_string(),
                    })?;
                spill.payload_hasher.update(bytes);
                *flushed_len = flushed_len.saturating_add(bytes.len() as u64);
                Ok(())
            },
        )?;

        if let (Some(s_slice), Some(l_slice)) = (start_slice, len_slice) {
            let off_blk_len = append_offset_delta_streams(
                codec,
                s_slice,
                l_slice,
                meta.total_term_freq,
                doc_tfs,
                &mut spill.start_blk,
                &mut spill.len_blk,
                self.blk_len,
                |bytes| {
                    append_offset_bytes(
                        &mut spill.start_buf,
                        &mut self.start_file,
                        spill.guard.path(),
                        "start",
                        bytes,
                    )
                },
                |bytes| {
                    append_offset_bytes(
                        &mut spill.len_buf,
                        &mut self.len_file,
                        spill.guard.path(),
                        "len",
                        bytes,
                    )
                },
            )?;
            debug_assert_eq!(off_blk_len, new_blk_len);
        }

        self.blk_len = new_blk_len;
        Ok(())
    }

    /// Appends one live document's occurrences in strictly ascending `doc_id` order.
    pub fn push_doc(
        &mut self,
        doc_id: u32,
        occurrences: &[PositionOccurrence],
    ) -> Result<(), PositionsError> {
        if doc_id > MAX_QSEG_DOC_COUNT {
            return Err(PositionsError::DocIdOutOfRange { doc_id });
        }
        if let Some(prev) = self.prev_doc_id
            && doc_id <= prev
        {
            return Err(PositionsError::NonMonotonicDocId {
                prev_doc_id: prev,
                doc_id,
            });
        }
        self.prev_doc_id = Some(doc_id);
        self.total_term_freq = self
            .total_term_freq
            .checked_add(occurrences.len() as u64)
            .ok_or(PositionsError::LayoutOverflow {
                reason: "total_term_freq overflowed u64",
            })?;
        if !self.store_positions {
            return Ok(());
        }

        let spill = self
            .writer
            .spill
            .as_mut()
            .expect("PositionsTermStream requires a spilled writer");
        let mut prev_pos = 0u32;
        let mut prev_start = 0u32;
        let mut packed = [0u8; 1 + MAX_ENCODED_BYTES];

        for occ in occurrences {
            let pos_delta =
                occ.position
                    .checked_sub(prev_pos)
                    .ok_or(PositionsError::NonMonotonicPosition {
                        doc_id,
                        prev_position: prev_pos,
                        position: occ.position,
                    })?;
            prev_pos = occ.position;
            spill.pos_blk[self.blk_len] = pos_delta;

            if self.store_offsets {
                let (Some(start), Some(end)) = (occ.start_utf16, occ.end_utf16) else {
                    return Err(PositionsError::InvalidOffsets {
                        doc_id,
                        reason: "missing start_utf16 or end_utf16 for IndexOptions::Offsets",
                    });
                };
                let span_len = end
                    .checked_sub(start)
                    .ok_or(PositionsError::InvalidOffsets {
                        doc_id,
                        reason: "end_utf16 is smaller than start_utf16",
                    })?;
                let start_delta =
                    start
                        .checked_sub(prev_start)
                        .ok_or(PositionsError::InvalidOffsets {
                            doc_id,
                            reason: "start_utf16 decreased within document",
                        })?;
                prev_start = start;
                spill.start_blk[self.blk_len] = start_delta;
                spill.len_blk[self.blk_len] = span_len;
            }

            self.blk_len += 1;
            if self.blk_len == BLOCK_LEN {
                let (pos_bw, pos_written) = self
                    .writer
                    .codec
                    .pack_raw(&spill.pos_blk, &mut packed[1..])?;
                packed[0] = pos_bw;
                write_and_hash(
                    spill,
                    &mut self.writer.flushed_len,
                    &packed[..1 + pos_written],
                )?;

                if self.store_offsets {
                    let (s_bw, s_written) = self
                        .writer
                        .codec
                        .pack_raw(&spill.start_blk, &mut packed[1..])?;
                    append_offset_block(
                        &mut spill.start_buf,
                        &mut self.start_file,
                        spill.guard.path(),
                        "start",
                        s_bw,
                        &packed[1..1 + s_written],
                    )?;
                    let (l_bw, l_written) = self
                        .writer
                        .codec
                        .pack_raw(&spill.len_blk, &mut packed[1..])?;
                    append_offset_block(
                        &mut spill.len_buf,
                        &mut self.len_file,
                        spill.guard.path(),
                        "len",
                        l_bw,
                        &packed[1..1 + l_written],
                    )?;
                }
                self.blk_len = 0;
            }
        }
        Ok(())
    }

    /// Finalizes the term's streams, appends any buffered/spilled offsets, and returns metadata.
    pub fn finish(mut self) -> Result<TermPositionsMeta, PositionsError> {
        let next_term_count =
            self.writer
                .term_count
                .checked_add(1)
                .ok_or(PositionsError::LayoutOverflow {
                    reason: "term_count overflowed u32",
                })?;
        if !self.store_positions || self.total_term_freq == 0 {
            self.writer.term_count = next_term_count;
            return Ok(TermPositionsMeta {
                index_options: self.index_options,
                total_term_freq: self.total_term_freq,
                pos_offset: 0,
                pos_len: 0,
                start_offsets_offset: 0,
                start_offsets_len: 0,
                len_offsets_offset: 0,
                len_offsets_len: 0,
            });
        }

        let spill = self
            .writer
            .spill
            .as_mut()
            .expect("PositionsTermStream requires a spilled writer");
        if self.blk_len > 0 {
            spill.tail_buf.clear();
            for &val in &spill.pos_blk[..self.blk_len] {
                encode_varint_u32(val, &mut spill.tail_buf);
            }
            spill
                .out
                .write_all(&spill.tail_buf)
                .map_err(|err| PositionsError::Io {
                    reason: err.to_string(),
                })?;
            spill.payload_hasher.update(&spill.tail_buf);
            self.writer.flushed_len = self
                .writer
                .flushed_len
                .saturating_add(spill.tail_buf.len() as u64);
        }
        let pos_len = self.writer.flushed_len.checked_sub(self.pos_offset).ok_or(
            PositionsError::LayoutOverflow {
                reason: "positions stream length overflowed u64",
            },
        )?;

        let (start_offsets_offset, start_offsets_len, len_offsets_offset, len_offsets_len) =
            if self.store_offsets {
                let (s_off, s_len) = flush_offset_stream(
                    &mut spill.out,
                    &mut spill.payload_hasher,
                    &mut self.writer.flushed_len,
                    &mut spill.start_buf,
                    &mut self.start_file,
                    &mut spill.copy_buf,
                    &mut spill.tail_buf,
                    &spill.start_blk[..self.blk_len],
                )?;
                let (l_off, l_len) = flush_offset_stream(
                    &mut spill.out,
                    &mut spill.payload_hasher,
                    &mut self.writer.flushed_len,
                    &mut spill.len_buf,
                    &mut self.len_file,
                    &mut spill.copy_buf,
                    &mut spill.tail_buf,
                    &spill.len_blk[..self.blk_len],
                )?;
                (s_off, s_len, l_off, l_len)
            } else {
                (0, 0, 0, 0)
            };

        self.writer.term_count = next_term_count;
        Ok(TermPositionsMeta {
            index_options: self.index_options,
            total_term_freq: self.total_term_freq,
            pos_offset: self.pos_offset,
            pos_len,
            start_offsets_offset,
            start_offsets_len,
            len_offsets_offset,
            len_offsets_len,
        })
    }
}

/// Streaming single-term encoder for an in-memory [`PositionsSectionWriter`].
///
/// Produces byte-for-byte identical output to [`PositionsSectionWriter::write_term`] without
/// allocating per-term occurrence lists.
pub struct PositionsMemTermStream<'a> {
    writer: &'a mut PositionsSectionWriter,
    index_options: IndexOptions,
    store_positions: bool,
    store_offsets: bool,
    start_buf_len: usize,
    pos_offset: u64,
    prev_doc_id: Option<u32>,
    cur_doc_id: u32,
    cur_pos: u32,
    prev_start: u32,
    total_term_freq: u64,
    pos_blk: [u32; BLOCK_LEN],
    start_blk: [u32; BLOCK_LEN],
    len_blk: [u32; BLOCK_LEN],
    blk_len: usize,
    finished: bool,
}

impl PositionsMemTermStream<'_> {
    /// Starts a new document in strictly ascending `doc_id` order and resets position/offset bases.
    pub fn begin_doc(&mut self, doc_id: u32) -> Result<(), PositionsError> {
        if doc_id > MAX_QSEG_DOC_COUNT {
            return Err(PositionsError::DocIdOutOfRange { doc_id });
        }
        if let Some(prev) = self.prev_doc_id
            && doc_id <= prev
        {
            return Err(PositionsError::NonMonotonicDocId {
                prev_doc_id: prev,
                doc_id,
            });
        }
        self.prev_doc_id = Some(doc_id);
        self.cur_doc_id = doc_id;
        self.cur_pos = 0;
        self.prev_start = 0;
        Ok(())
    }

    /// Appends one occurrence using its pre-computed `pos_delta` within the current document.
    pub fn push_delta(
        &mut self,
        pos_delta: u32,
        offset: Option<(u32, u32)>,
    ) -> Result<(), PositionsError> {
        self.total_term_freq =
            self.total_term_freq
                .checked_add(1)
                .ok_or(PositionsError::LayoutOverflow {
                    reason: "total_term_freq overflowed u64",
                })?;
        if !self.store_positions {
            return Ok(());
        }
        self.cur_pos = self
            .cur_pos
            .checked_add(pos_delta)
            .ok_or(PositionsError::PositionOverflow)?;
        self.pos_blk[self.blk_len] = pos_delta;

        if self.store_offsets {
            let Some((start, end)) = offset else {
                return Err(PositionsError::InvalidOffsets {
                    doc_id: self.cur_doc_id,
                    reason: "missing start_utf16 or end_utf16 for IndexOptions::Offsets",
                });
            };
            let span_len = end
                .checked_sub(start)
                .ok_or(PositionsError::InvalidOffsets {
                    doc_id: self.cur_doc_id,
                    reason: "end_utf16 is smaller than start_utf16",
                })?;
            let start_delta =
                start
                    .checked_sub(self.prev_start)
                    .ok_or(PositionsError::InvalidOffsets {
                        doc_id: self.cur_doc_id,
                        reason: "start_utf16 decreased within document",
                    })?;
            self.prev_start = start;
            self.start_blk[self.blk_len] = start_delta;
            self.len_blk[self.blk_len] = span_len;
        }

        self.blk_len += 1;
        if self.blk_len == BLOCK_LEN {
            let mut packed = [0u8; MAX_ENCODED_BYTES];
            let (pos_bw, pos_written) = self.writer.codec.pack_raw(&self.pos_blk, &mut packed)?;
            self.writer.buf.push(pos_bw);
            self.writer.buf.extend_from_slice(&packed[..pos_written]);

            if self.store_offsets {
                let (s_bw, s_written) = self.writer.codec.pack_raw(&self.start_blk, &mut packed)?;
                self.writer.start_packed.push(s_bw);
                self.writer
                    .start_packed
                    .extend_from_slice(&packed[..s_written]);

                let (l_bw, l_written) = self.writer.codec.pack_raw(&self.len_blk, &mut packed)?;
                self.writer.len_packed.push(l_bw);
                self.writer
                    .len_packed
                    .extend_from_slice(&packed[..l_written]);
            }
            self.blk_len = 0;
        }
        Ok(())
    }

    /// Finalizes the term's position (and optional offset) streams and returns metadata.
    pub fn finish(mut self) -> Result<TermPositionsMeta, PositionsError> {
        let next_term_count =
            self.writer
                .term_count
                .checked_add(1)
                .ok_or(PositionsError::LayoutOverflow {
                    reason: "term_count overflowed u32",
                })?;
        if !self.store_positions || self.total_term_freq == 0 {
            self.writer.buf.truncate(self.start_buf_len);
            self.writer.term_count = next_term_count;
            self.finished = true;
            return Ok(TermPositionsMeta {
                index_options: self.index_options,
                total_term_freq: self.total_term_freq,
                pos_offset: 0,
                pos_len: 0,
                start_offsets_offset: 0,
                start_offsets_len: 0,
                len_offsets_offset: 0,
                len_offsets_len: 0,
            });
        }

        let base_offset = self.writer.flushed_len;
        for &val in &self.pos_blk[..self.blk_len] {
            encode_varint_u32(val, &mut self.writer.buf);
        }
        let pos_len = base_offset
            .checked_add(self.writer.buf.len() as u64)
            .and_then(|end| end.checked_sub(self.pos_offset))
            .ok_or(PositionsError::LayoutOverflow {
                reason: "positions stream length overflowed u64",
            })?;

        let (start_offsets_offset, start_offsets_len, len_offsets_offset, len_offsets_len) =
            if self.store_offsets {
                let s_off = base_offset
                    .checked_add(self.writer.buf.len() as u64)
                    .ok_or(PositionsError::LayoutOverflow {
                        reason: "start offsets stream offset overflowed u64",
                    })?;
                self.writer.buf.extend_from_slice(&self.writer.start_packed);
                for &val in &self.start_blk[..self.blk_len] {
                    encode_varint_u32(val, &mut self.writer.buf);
                }
                let s_len = base_offset
                    .checked_add(self.writer.buf.len() as u64)
                    .and_then(|end| end.checked_sub(s_off))
                    .ok_or(PositionsError::LayoutOverflow {
                        reason: "start offsets stream length overflowed u64",
                    })?;

                let l_off = base_offset
                    .checked_add(self.writer.buf.len() as u64)
                    .ok_or(PositionsError::LayoutOverflow {
                        reason: "len offsets stream offset overflowed u64",
                    })?;
                self.writer.buf.extend_from_slice(&self.writer.len_packed);
                for &val in &self.len_blk[..self.blk_len] {
                    encode_varint_u32(val, &mut self.writer.buf);
                }
                let l_len = base_offset
                    .checked_add(self.writer.buf.len() as u64)
                    .and_then(|end| end.checked_sub(l_off))
                    .ok_or(PositionsError::LayoutOverflow {
                        reason: "len offsets stream length overflowed u64",
                    })?;
                (s_off, s_len, l_off, l_len)
            } else {
                (0, 0, 0, 0)
            };

        self.writer.term_count = next_term_count;
        self.finished = true;
        Ok(TermPositionsMeta {
            index_options: self.index_options,
            total_term_freq: self.total_term_freq,
            pos_offset: self.pos_offset,
            pos_len,
            start_offsets_offset,
            start_offsets_len,
            len_offsets_offset,
            len_offsets_len,
        })
    }
}

impl Drop for PositionsMemTermStream<'_> {
    fn drop(&mut self) {
        if !self.finished {
            self.writer.buf.truncate(self.start_buf_len);
        }
    }
}

impl fmt::Debug for PositionsSpill {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PositionsSpill")
            .field("path", &self.guard.path())
            .finish()
    }
}

/// Builder emitting `.qseg` Section 3 (`POSITIONS_OFFSETS`) v1 payloads.
#[derive(Debug)]
pub struct PositionsSectionWriter {
    buf: Vec<u8>,
    flushed_len: u64,
    spill: Option<PositionsSpill>,
    term_count: u32,
    codec: Bp128Codec,
    pos_deltas: Vec<u32>,
    start_deltas: Vec<u32>,
    span_lens: Vec<u32>,
    start_packed: Vec<u8>,
    len_packed: Vec<u8>,
}

impl Default for PositionsSectionWriter {
    fn default() -> Self {
        Self::new()
    }
}

impl PositionsSectionWriter {
    /// Creates a new Section 3 writer using runtime SIMD capability dispatch.
    #[must_use]
    pub fn new() -> Self {
        Self::with_codec(Bp128Codec::new())
    }

    /// Creates a new Section 3 writer using an explicit [`Bp128Codec`].
    #[must_use]
    pub fn with_codec(codec: Bp128Codec) -> Self {
        Self {
            buf: vec![0u8; POSITIONS_HEADER_LEN],
            flushed_len: 0,
            spill: None,
            term_count: 0,
            codec,
            pos_deltas: Vec::new(),
            start_deltas: Vec::new(),
            span_lens: Vec::new(),
            start_packed: Vec::new(),
            len_packed: Vec::new(),
        }
    }

    /// Creates a file-backed Section 3 writer streaming every term straight to `guard` so heap
    /// usage stays bounded by the largest single term.
    pub fn with_spill_file(guard: TempFileGuard) -> Result<Self, PositionsError> {
        Self::with_spill_file_at_offset(guard, 0)
    }

    /// Creates a file-backed Section 3 writer streaming every term straight to `guard` starting
    /// at `base_offset` (e.g. `QSEG_SECTION_ALIGN` inside a `.qseg.tmp` bundle). All emitted
    /// [`TermPositionsMeta`] offsets stay relative to `base_offset`.
    pub fn with_spill_file_at_offset(
        guard: TempFileGuard,
        base_offset: u64,
    ) -> Result<Self, PositionsError> {
        let file = File::create(guard.path()).map_err(|err| PositionsError::Io {
            reason: err.to_string(),
        })?;
        let mut out = BufWriter::with_capacity(SECTION_COPY_BUF_BYTES, file);
        if base_offset > 0 {
            out.seek(SeekFrom::Start(base_offset))
                .map_err(|err| PositionsError::Io {
                    reason: err.to_string(),
                })?;
        }
        out.write_all(&[0u8; POSITIONS_HEADER_LEN])
            .map_err(|err| PositionsError::Io {
                reason: err.to_string(),
            })?;
        Ok(Self {
            buf: Vec::new(),
            flushed_len: POSITIONS_HEADER_LEN as u64,
            spill: Some(PositionsSpill {
                out,
                guard,
                base_offset,
                payload_hasher: Xxh3::new(),
                start_buf: Vec::new(),
                len_buf: Vec::new(),
                copy_buf: vec![0u8; SECTION_COPY_BUF_BYTES],
                pos_blk: [0u32; BLOCK_LEN],
                start_blk: [0u32; BLOCK_LEN],
                len_blk: [0u32; BLOCK_LEN],
                tail_buf: Vec::new(),
            }),
            term_count: 0,
            codec: Bp128Codec::new(),
            pos_deltas: Vec::new(),
            start_deltas: Vec::new(),
            span_lens: Vec::new(),
            start_packed: Vec::new(),
            len_packed: Vec::new(),
        })
    }

    /// Byte offset inside the backing spill file where this section starts (`0` unless created
    /// with [`Self::with_spill_file_at_offset`]).
    #[inline]
    #[must_use]
    pub fn spill_base_offset(&self) -> u64 {
        self.spill.as_ref().map_or(0, |s| s.base_offset)
    }

    /// Returns `true` if this writer streams output to a spill file.
    #[inline]
    #[must_use]
    pub const fn is_spilled(&self) -> bool {
        self.spill.is_some()
    }

    /// Starts streaming one term directly to the backing spill file without buffering all
    /// occurrences in memory.
    pub fn begin_term(
        &mut self,
        index_options: IndexOptions,
    ) -> Result<PositionsTermStream<'_>, PositionsError> {
        let Some(spill) = self.spill.as_mut() else {
            return Err(PositionsError::Io {
                reason: "begin_term requires a file-backed positions writer".to_owned(),
            });
        };
        spill.start_buf.clear();
        spill.len_buf.clear();
        let pos_offset = self.flushed_len;
        Ok(PositionsTermStream {
            writer: self,
            index_options,
            store_positions: index_options.has_positions(),
            store_offsets: index_options.has_offsets(),
            prev_doc_id: None,
            total_term_freq: 0,
            pos_offset,
            blk_len: 0,
            start_file: None,
            len_file: None,
        })
    }

    /// Starts streaming one term's delta-encoded occurrences straight into an in-memory Section 3
    /// writer without buffering all occurrences in a `Vec`.
    ///
    /// Packs `pos_deltas` directly into the section buffer and reuses internal scratch buffers
    /// for offsets (staying empty for [`IndexOptions::Positions`]). Dropping the stream before
    /// finishing rolls back any bytes written for the incomplete term.
    pub fn begin_term_mem(
        &mut self,
        index_options: IndexOptions,
    ) -> Result<PositionsMemTermStream<'_>, PositionsError> {
        if self.spill.is_some() {
            return Err(PositionsError::Io {
                reason: "use begin_term for file-backed positions writer".to_owned(),
            });
        }
        let start_buf_len = self.buf.len();
        let pos_offset = self.flushed_len.saturating_add(start_buf_len as u64);
        self.start_packed.clear();
        self.len_packed.clear();
        Ok(PositionsMemTermStream {
            writer: self,
            index_options,
            store_positions: index_options.has_positions(),
            store_offsets: index_options.has_offsets(),
            start_buf_len,
            pos_offset,
            prev_doc_id: None,
            cur_doc_id: 0,
            cur_pos: 0,
            prev_start: 0,
            total_term_freq: 0,
            pos_blk: [0u32; BLOCK_LEN],
            start_blk: [0u32; BLOCK_LEN],
            len_blk: [0u32; BLOCK_LEN],
            blk_len: 0,
            finished: false,
        })
    }

    /// Returns the number of terms written so far.
    #[inline]
    #[must_use]
    pub const fn term_count(&self) -> u32 {
        self.term_count
    }

    /// Returns the current total section byte length (including the 32-byte header).
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.flushed_len.saturating_add(self.buf.len() as u64) as usize
    }

    /// Returns `true` if no payload bytes have been written past the 32-byte header.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.flushed_len.saturating_add(self.buf.len() as u64) == POSITIONS_HEADER_LEN as u64
    }

    /// Encodes one term's occurrences into Section 3 and returns its [`TermPositionsMeta`].
    ///
    /// Validates all documents, positions, and UTF-16 offsets before mutating the writer buffer.
    /// Terms indexed with [`IndexOptions::Docs`] or [`IndexOptions::Freqs`] emit `0` payload bytes.
    pub fn write_term<'a>(
        &mut self,
        index_options: IndexOptions,
        doc_occurrences: impl IntoIterator<Item = (u32, &'a [PositionOccurrence])>,
    ) -> Result<TermPositionsMeta, PositionsError> {
        let next_term_count =
            self.term_count
                .checked_add(1)
                .ok_or(PositionsError::LayoutOverflow {
                    reason: "term_count overflowed u32",
                })?;

        let store_positions = index_options.has_positions();
        let store_offsets = index_options.has_offsets();

        let mut total_term_freq = 0u64;
        let mut prev_doc_id: Option<u32> = None;
        self.pos_deltas.clear();
        self.start_deltas.clear();
        self.span_lens.clear();

        for (doc_id, occurrences) in doc_occurrences {
            if doc_id > MAX_QSEG_DOC_COUNT {
                return Err(PositionsError::DocIdOutOfRange { doc_id });
            }
            if let Some(prev) = prev_doc_id
                && doc_id <= prev
            {
                return Err(PositionsError::NonMonotonicDocId {
                    prev_doc_id: prev,
                    doc_id,
                });
            }
            prev_doc_id = Some(doc_id);

            total_term_freq = total_term_freq
                .checked_add(occurrences.len() as u64)
                .ok_or(PositionsError::LayoutOverflow {
                    reason: "total_term_freq overflowed u64",
                })?;

            if !store_positions {
                continue;
            }

            let mut prev_pos = 0u32;
            let mut prev_start = 0u32;
            for occ in occurrences {
                let pos_delta = occ.position.checked_sub(prev_pos).ok_or(
                    PositionsError::NonMonotonicPosition {
                        doc_id,
                        prev_position: prev_pos,
                        position: occ.position,
                    },
                )?;
                prev_pos = occ.position;
                self.pos_deltas.push(pos_delta);

                if store_offsets {
                    let (Some(start), Some(end)) = (occ.start_utf16, occ.end_utf16) else {
                        return Err(PositionsError::InvalidOffsets {
                            doc_id,
                            reason: "missing start_utf16 or end_utf16 for IndexOptions::Offsets",
                        });
                    };
                    let span_len =
                        end.checked_sub(start)
                            .ok_or(PositionsError::InvalidOffsets {
                                doc_id,
                                reason: "end_utf16 is smaller than start_utf16",
                            })?;
                    let start_delta =
                        start
                            .checked_sub(prev_start)
                            .ok_or(PositionsError::InvalidOffsets {
                                doc_id,
                                reason: "start_utf16 decreased within document",
                            })?;
                    prev_start = start;
                    self.start_deltas.push(start_delta);
                    self.span_lens.push(span_len);
                }
            }
        }

        if !store_positions || total_term_freq == 0 {
            self.term_count = next_term_count;
            return Ok(TermPositionsMeta {
                index_options,
                total_term_freq,
                pos_offset: 0,
                pos_len: 0,
                start_offsets_offset: 0,
                start_offsets_len: 0,
                len_offsets_offset: 0,
                len_offsets_len: 0,
            });
        }

        let start_buf_len = self.buf.len();
        let base_offset = self.flushed_len;
        let encoded = (|| -> Result<TermPositionsMeta, PositionsError> {
            let (pos_offset, pos_len) =
                encode_u32_stream(&self.codec, &self.pos_deltas, base_offset, &mut self.buf)?;
            let (start_offsets_offset, start_offsets_len, len_offsets_offset, len_offsets_len) =
                if store_offsets {
                    let (s_off, s_len) = encode_u32_stream(
                        &self.codec,
                        &self.start_deltas,
                        base_offset,
                        &mut self.buf,
                    )?;
                    let (l_off, l_len) = encode_u32_stream(
                        &self.codec,
                        &self.span_lens,
                        base_offset,
                        &mut self.buf,
                    )?;
                    (s_off, s_len, l_off, l_len)
                } else {
                    (0, 0, 0, 0)
                };
            Ok(TermPositionsMeta {
                index_options,
                total_term_freq,
                pos_offset,
                pos_len,
                start_offsets_offset,
                start_offsets_len,
                len_offsets_offset,
                len_offsets_len,
            })
        })();

        match encoded {
            Ok(meta) => {
                if let Some(spill) = self.spill.as_mut()
                    && !self.buf.is_empty()
                {
                    if let Err(err) = spill.out.write_all(&self.buf) {
                        self.buf.truncate(start_buf_len);
                        return Err(PositionsError::Io {
                            reason: err.to_string(),
                        });
                    }
                    spill.payload_hasher.update(&self.buf);
                    self.flushed_len = self.flushed_len.saturating_add(self.buf.len() as u64);
                    self.buf.clear();
                }
                self.term_count = next_term_count;
                Ok(meta)
            }
            Err(err) => {
                self.buf.truncate(start_buf_len);
                Err(err)
            }
        }
    }

    /// Finalizes the header checksums and returns the complete Section 3 payload bytes.
    pub fn finish(mut self) -> Result<Vec<u8>, PositionsError> {
        debug_assert!(
            self.spill.is_none(),
            "use finish_to_section_file for spilled writers"
        );
        let payload_hash = xxh3_64(&self.buf[POSITIONS_HEADER_LEN..]);
        let header = PositionsHeader::new(self.term_count, payload_hash);
        self.buf[..POSITIONS_HEADER_LEN].copy_from_slice(&header.to_le_bytes());
        Ok(self.buf)
    }

    /// Finalizes a file-backed Section 3 writer, backpatching its 32-byte header at offset 0.
    pub fn finish_to_section_file(mut self) -> Result<SectionFile, PositionsError> {
        let mut spill = self.spill.take().ok_or(PositionsError::Io {
            reason: "positions writer is not file-backed".to_owned(),
        })?;
        if !self.buf.is_empty() {
            spill
                .out
                .write_all(&self.buf)
                .map_err(|err| PositionsError::Io {
                    reason: err.to_string(),
                })?;
            spill.payload_hasher.update(&self.buf);
            self.flushed_len = self.flushed_len.saturating_add(self.buf.len() as u64);
            self.buf.clear();
        }
        let payload_hash = spill.payload_hasher.digest();
        let header = PositionsHeader::new(self.term_count, payload_hash);
        spill
            .out
            .seek(SeekFrom::Start(spill.base_offset))
            .map_err(|err| PositionsError::Io {
                reason: err.to_string(),
            })?;
        spill
            .out
            .write_all(&header.to_le_bytes())
            .map_err(|err| PositionsError::Io {
                reason: err.to_string(),
            })?;
        spill.out.flush().map_err(|err| PositionsError::Io {
            reason: err.to_string(),
        })?;
        Ok(SectionFile::new(spill.guard, self.flushed_len, None))
    }

    /// Finalizes Section 3 as raw `QPOS` and adds it to `qseg` so readers mmap it directly.
    pub fn finish_into_qseg(self, qseg: &mut QsegWriter) -> Result<(), QsegError> {
        let base_offset = self.spill_base_offset();
        if self.spill.is_some() {
            let file = self.finish_to_section_file().map_err(|err| QsegError::Io {
                reason: err.to_string(),
            })?;
            if base_offset > 0 {
                qseg.set_direct_prefix(SectionKind::PositionsOffsets, file, base_offset)?;
            } else {
                qseg.add_section_file(SectionKind::PositionsOffsets, file)?;
            }
            return Ok(());
        }
        let raw = self.finish().map_err(|err| QsegError::InvalidArgument {
            reason: err.to_string(),
        })?;
        qseg.add_section(SectionKind::PositionsOffsets, raw)?;
        Ok(())
    }
}

/// Zero-copy reader over `.qseg` Section 3 (`POSITIONS_OFFSETS`) v1 bytes.
#[derive(Debug, Clone, Copy)]
pub struct PositionsSectionReader<'a> {
    header: PositionsHeader,
    bytes: &'a [u8],
    codec: Bp128Codec,
}

impl<'a> PositionsSectionReader<'a> {
    /// Opens and validates the 32-byte header in O(1) time using runtime SIMD dispatch.
    pub fn open(bytes: &'a [u8]) -> Result<Self, PositionsError> {
        Self::with_codec(bytes, Bp128Codec::new())
    }

    /// Opens and validates the 32-byte header using an explicit [`Bp128Codec`].
    pub fn with_codec(bytes: &'a [u8], codec: Bp128Codec) -> Result<Self, PositionsError> {
        let header_arr: &[u8; POSITIONS_HEADER_LEN] = bytes
            .get(..POSITIONS_HEADER_LEN)
            .and_then(|s| s.try_into().ok())
            .ok_or(PositionsError::SectionTooShort {
                actual_len: bytes.len(),
                min_len: POSITIONS_HEADER_LEN,
            })?;
        let header = PositionsHeader::decode(header_arr)?;
        Ok(Self {
            header,
            bytes,
            codec,
        })
    }

    /// Borrows Section 3 (`POSITIONS_OFFSETS`) directly from an open [`QsegReader`].
    pub fn from_qseg(qseg: &'a QsegReader) -> Result<Self, PositionsError> {
        let bytes = qseg
            .section_bytes(SectionKind::PositionsOffsets)
            .ok_or(PositionsError::MissingPositionsSection)?;
        Self::open(bytes)
    }

    /// Returns the validated 32-byte [`PositionsHeader`].
    #[inline]
    #[must_use]
    pub const fn header(&self) -> &PositionsHeader {
        &self.header
    }

    /// Returns the term count recorded in the header.
    #[inline]
    #[must_use]
    pub const fn term_count(&self) -> u32 {
        self.header.term_count
    }

    /// Recomputes and verifies `payload_xxh3_64` over section bytes `32..EOF`.
    pub fn verify_payload(&self) -> Result<(), PositionsError> {
        let actual = xxh3_64(&self.bytes[POSITIONS_HEADER_LEN..]);
        if actual != self.header.payload_xxh3_64 {
            return Err(PositionsError::PayloadChecksumMismatch {
                expected: self.header.payload_xxh3_64,
                actual,
            });
        }
        Ok(())
    }

    /// Opens a zero-allocation streaming [`PositionsReader`] for `meta`.
    pub fn open_term(
        &self,
        meta: &TermPositionsMeta,
    ) -> Result<PositionsReader<'a>, PositionsError> {
        if !meta.index_options.has_positions() {
            return Err(PositionsError::PositionsNotIndexed {
                index_options: meta.index_options,
            });
        }

        let pos_slice = self.stream_slice(
            meta.pos_offset,
            meta.pos_len,
            meta.total_term_freq,
            "positions",
        )?;
        let pos_stream =
            Bp128StreamReader::new(pos_slice, self.codec, "positions", meta.total_term_freq);

        let (start_stream, len_stream) = if meta.index_options.has_offsets() {
            let start_slice = self.stream_slice(
                meta.start_offsets_offset,
                meta.start_offsets_len,
                meta.total_term_freq,
                "start_offsets",
            )?;
            let len_slice = self.stream_slice(
                meta.len_offsets_offset,
                meta.len_offsets_len,
                meta.total_term_freq,
                "len_offsets",
            )?;
            (
                Some(Bp128StreamReader::new(
                    start_slice,
                    self.codec,
                    "start_offsets",
                    meta.total_term_freq,
                )),
                Some(Bp128StreamReader::new(
                    len_slice,
                    self.codec,
                    "len_offsets",
                    meta.total_term_freq,
                )),
            )
        } else {
            if meta.start_offsets_offset != 0
                || meta.start_offsets_len != 0
                || meta.len_offsets_offset != 0
                || meta.len_offsets_len != 0
            {
                return Err(PositionsError::InvalidTermMeta {
                    reason: "non-zero offset stream metadata for IndexOptions::Positions",
                });
            }
            (None, None)
        };

        Ok(PositionsReader {
            index_options: meta.index_options,
            pos_stream,
            start_stream,
            len_stream,
            prev_pos: 0,
            prev_start: 0,
            doc_remaining: 0,
            deferred_offset_skip: 0,
            window_runs: Vec::new(),
        })
    }

    fn stream_slice(
        &self,
        offset: u64,
        len: u64,
        total_term_freq: u64,
        stream_name: &'static str,
    ) -> Result<&'a [u8], PositionsError> {
        if total_term_freq == 0 {
            if offset != 0 || len != 0 {
                return Err(PositionsError::InvalidTermMeta {
                    reason: "empty term must have zero stream offset and length",
                });
            }
            return Ok(&[]);
        }
        if len == 0 {
            return Err(PositionsError::TruncatedStream {
                stream: stream_name,
            });
        }
        if offset < POSITIONS_HEADER_LEN as u64 {
            return Err(PositionsError::InvalidTermMeta {
                reason: "stream offset points inside Section 3 header",
            });
        }
        let start = usize::try_from(offset).map_err(|_| PositionsError::InvalidTermMeta {
            reason: "stream offset exceeds usize",
        })?;
        let end = offset
            .checked_add(len)
            .and_then(|v| usize::try_from(v).ok())
            .ok_or(PositionsError::InvalidTermMeta {
                reason: "stream end offset overflow",
            })?;
        if end > self.bytes.len() {
            return Err(PositionsError::TruncatedStream {
                stream: stream_name,
            });
        }
        Ok(&self.bytes[start..end])
    }
}

/// Lazy zero-allocation decoder over one `SIMD-BP128` + `VINT_TAIL` `u32` stream.
#[derive(Debug)]
struct Bp128StreamReader<'a> {
    data: &'a [u8],
    codec: Bp128Codec,
    stream_name: &'static str,
    total_count: u64,
    decoded_count: u64,
    consumed: u64,
    byte_cursor: usize,
    buf: [u32; BLOCK_LEN],
    buf_len: usize,
    buf_idx: usize,
    blocks_decoded: u64,
    blocks_skipped: u64,
}

impl<'a> Bp128StreamReader<'a> {
    const fn new(
        data: &'a [u8],
        codec: Bp128Codec,
        stream_name: &'static str,
        total_count: u64,
    ) -> Self {
        Self {
            data,
            codec,
            stream_name,
            total_count,
            decoded_count: 0,
            consumed: 0,
            byte_cursor: 0,
            buf: [0u32; BLOCK_LEN],
            buf_len: 0,
            buf_idx: 0,
            blocks_decoded: 0,
            blocks_skipped: 0,
        }
    }

    #[inline]
    const fn remaining(&self) -> u64 {
        self.total_count - self.consumed
    }

    fn decode_next_chunk(&mut self) -> Result<(), PositionsError> {
        let remaining_undecoded = self.total_count - self.decoded_count;
        if remaining_undecoded == 0 {
            return Err(PositionsError::UnexpectedEof);
        }

        if remaining_undecoded >= BLOCK_LEN as u64 {
            let &bit_width =
                self.data
                    .get(self.byte_cursor)
                    .ok_or(PositionsError::TruncatedStream {
                        stream: self.stream_name,
                    })?;
            if bit_width > MAX_BIT_WIDTH {
                return Err(PositionsError::InvalidBitWidth { bit_width });
            }
            let payload_start =
                self.byte_cursor
                    .checked_add(1)
                    .ok_or(PositionsError::TruncatedStream {
                        stream: self.stream_name,
                    })?;
            let block_bytes = encoded_bytes(bit_width);
            let payload_end =
                payload_start
                    .checked_add(block_bytes)
                    .ok_or(PositionsError::TruncatedStream {
                        stream: self.stream_name,
                    })?;
            let slice = self.data.get(payload_start..payload_end).ok_or(
                PositionsError::TruncatedStream {
                    stream: self.stream_name,
                },
            )?;
            let used = self.codec.unpack_raw(bit_width, slice, &mut self.buf)?;
            debug_assert_eq!(used, block_bytes);

            self.byte_cursor = payload_end;
            self.buf_len = BLOCK_LEN;
            self.buf_idx = 0;
            self.decoded_count += BLOCK_LEN as u64;
            self.blocks_decoded += 1;
        } else {
            let count = remaining_undecoded as usize;
            let mut cursor = self.byte_cursor;
            for dst in &mut self.buf[..count] {
                let slice = self
                    .data
                    .get(cursor..)
                    .ok_or(PositionsError::TruncatedStream {
                        stream: self.stream_name,
                    })?;
                if slice.is_empty() {
                    return Err(PositionsError::TruncatedStream {
                        stream: self.stream_name,
                    });
                }
                let (val, used) = decode_varint_u32(slice)?;
                cursor += used;
                *dst = val;
            }
            self.byte_cursor = cursor;
            self.buf_len = count;
            self.buf_idx = 0;
            self.decoded_count += count as u64;
            self.blocks_decoded += 1;
        }

        if self.decoded_count == self.total_count && self.byte_cursor != self.data.len() {
            return Err(PositionsError::CorruptStream {
                reason: "unexpected trailing bytes in stream",
            });
        }
        Ok(())
    }

    #[inline]
    fn next_value(&mut self) -> Result<Option<u32>, PositionsError> {
        if self.consumed >= self.total_count {
            return Ok(None);
        }
        if self.buf_idx >= self.buf_len {
            self.decode_next_chunk()?;
        }
        let value = self.buf[self.buf_idx];
        self.buf_idx += 1;
        self.consumed += 1;
        Ok(Some(value))
    }

    /// Decodes the next `count` values and appends their running sums, starting from `*acc`, to
    /// `out`; `*acc` ends at the last running sum.
    fn append_running_sums(
        &mut self,
        mut count: usize,
        acc: &mut u32,
        out: &mut Vec<u32>,
    ) -> Result<(), PositionsError> {
        if count as u64 > self.remaining() {
            return Err(PositionsError::UnexpectedEof);
        }
        out.reserve(count);
        let mut sum = *acc;
        while count > 0 {
            if self.buf_idx >= self.buf_len {
                self.decode_next_chunk()?;
            }
            let take = count.min(self.buf_len - self.buf_idx);
            for &delta in &self.buf[self.buf_idx..self.buf_idx + take] {
                sum = sum
                    .checked_add(delta)
                    .ok_or(PositionsError::PositionOverflow)?;
                out.push(sum);
            }
            self.buf_idx += take;
            self.consumed += take as u64;
            count -= take;
        }
        *acc = sum;
        Ok(())
    }

    /// Decodes the next `count` raw values and appends them to `out` without accumulating.
    fn append_raw(&mut self, mut count: usize, out: &mut Vec<u32>) -> Result<(), PositionsError> {
        if count as u64 > self.remaining() {
            return Err(PositionsError::UnexpectedEof);
        }
        out.reserve(count);
        while count > 0 {
            if self.buf_idx >= self.buf_len {
                self.decode_next_chunk()?;
            }
            let take = count.min(self.buf_len - self.buf_idx);
            out.extend_from_slice(&self.buf[self.buf_idx..self.buf_idx + take]);
            self.buf_idx += take;
            self.consumed += take as u64;
            count -= take;
        }
        Ok(())
    }

    /// Decodes the packed blocks that hold at least one occurrence of `runs` into a stack
    /// `[u32; BLOCK_LEN]` buffer, appends every run's running sums (restarting at zero per run)
    /// to `out`, and advances the stream to the end of the `window_total`-occurrence window in
    /// one pass (zero heap scratch allocations, zero skipped-block unpacking).
    ///
    /// Each run is `(start, len)` in occurrences relative to the stream position, ascending and
    /// non-overlapping.
    fn gather_runs_and_advance(
        &mut self,
        runs: &[(u64, u32)],
        window_total: u64,
        out: &mut Vec<u32>,
    ) -> Result<(), PositionsError> {
        let remaining = self.remaining();
        if window_total > remaining {
            return Err(PositionsError::SkipOutOfBounds {
                requested: window_total,
                remaining,
            });
        }
        if window_total == 0 {
            return Ok(());
        }
        if runs.is_empty() {
            return self.skip(window_total);
        }

        let begin = self.consumed;
        let window_end = begin + window_total;
        let mut total_out = 0_usize;
        for &(start, len) in runs {
            let end_rel = start
                .checked_add(u64::from(len))
                .ok_or(PositionsError::UnexpectedEof)?;
            if end_rel > window_total {
                return Err(PositionsError::UnexpectedEof);
            }
            total_out = total_out
                .checked_add(len as usize)
                .ok_or(PositionsError::UnexpectedEof)?;
        }
        out.reserve(total_out);

        let block = BLOCK_LEN as u64;
        let mut run_idx = 0_usize;
        let mut cur_sum = 0_u32;

        // 1. Drain any already-buffered values overlapping `[begin..window_end)`.
        let buffered = (self.buf_len - self.buf_idx) as u64;
        if buffered > 0 {
            let take = buffered.min(window_total) as usize;
            process_run_chunk(
                begin,
                runs,
                begin,
                &self.buf[self.buf_idx..self.buf_idx + take],
                &mut run_idx,
                &mut cur_sum,
                out,
            )?;
            self.buf_idx += take;
            self.consumed += take as u64;
        }

        // 2. Consume full 128-occurrence blocks completely contained within the window.
        let mut stack_buf = [0_u32; BLOCK_LEN];
        while self.consumed + block <= window_end {
            debug_assert_eq!(self.buf_idx, self.buf_len);
            debug_assert_eq!(self.consumed, self.decoded_count);
            while run_idx < runs.len()
                && begin + runs[run_idx].0 + u64::from(runs[run_idx].1) <= self.decoded_count
            {
                run_idx += 1;
                cur_sum = 0;
            }
            if run_idx >= runs.len() {
                return self.skip(window_end - self.consumed);
            }
            let &bit_width =
                self.data
                    .get(self.byte_cursor)
                    .ok_or(PositionsError::TruncatedStream {
                        stream: self.stream_name,
                    })?;
            if bit_width > MAX_BIT_WIDTH {
                return Err(PositionsError::InvalidBitWidth { bit_width });
            }
            let payload_start =
                self.byte_cursor
                    .checked_add(1)
                    .ok_or(PositionsError::TruncatedStream {
                        stream: self.stream_name,
                    })?;
            let block_bytes = encoded_bytes(bit_width);
            let payload_end =
                payload_start
                    .checked_add(block_bytes)
                    .ok_or(PositionsError::TruncatedStream {
                        stream: self.stream_name,
                    })?;
            let block_start = self.decoded_count;
            let needed = begin + runs[run_idx].0 < block_start + block;
            if needed {
                let slice = self.data.get(payload_start..payload_end).ok_or(
                    PositionsError::TruncatedStream {
                        stream: self.stream_name,
                    },
                )?;
                self.codec.unpack_raw(bit_width, slice, &mut stack_buf)?;
                process_run_chunk(
                    begin,
                    runs,
                    block_start,
                    &stack_buf,
                    &mut run_idx,
                    &mut cur_sum,
                    out,
                )?;
            } else if payload_end > self.data.len() {
                return Err(PositionsError::TruncatedStream {
                    stream: self.stream_name,
                });
            }
            self.byte_cursor = payload_end;
            self.decoded_count += block;
            self.consumed += block;
            if needed {
                self.blocks_decoded += 1;
            } else {
                self.blocks_skipped += 1;
            }
        }

        // 3. Process the remaining `< block` (or varint tail) via `self.buf` so leftover values
        //    beyond `window_end` remain buffered for subsequent reads.
        if self.consumed < window_end {
            debug_assert_eq!(self.buf_idx, self.buf_len);
            let take = (window_end - self.consumed) as usize;
            let chunk_start = self.decoded_count;
            self.decode_next_chunk()?;
            debug_assert!(take <= self.buf_len);
            process_run_chunk(
                begin,
                runs,
                chunk_start,
                &self.buf[..take],
                &mut run_idx,
                &mut cur_sum,
                out,
            )?;
            self.buf_idx = take;
            self.consumed = window_end;
        }

        if self.decoded_count == self.total_count && self.byte_cursor != self.data.len() {
            return Err(PositionsError::CorruptStream {
                reason: "unexpected trailing bytes in stream",
            });
        }
        Ok(())
    }

    fn skip(&mut self, mut count: u64) -> Result<(), PositionsError> {
        let remaining = self.remaining();
        if count > remaining {
            return Err(PositionsError::SkipOutOfBounds {
                requested: count,
                remaining,
            });
        }
        if count == 0 {
            return Ok(());
        }

        let buffered = (self.buf_len - self.buf_idx) as u64;
        let from_buf = count.min(buffered);
        self.buf_idx += from_buf as usize;
        self.consumed += from_buf;
        count -= from_buf;

        if count >= BLOCK_LEN as u64 {
            let data = self.data;
            let data_len = data.len();
            let mut cursor = self.byte_cursor;
            let mut skipped = 0_u64;
            while count >= BLOCK_LEN as u64 {
                let Some(&bit_width) = data.get(cursor) else {
                    return Err(PositionsError::TruncatedStream {
                        stream: self.stream_name,
                    });
                };
                if bit_width > MAX_BIT_WIDTH {
                    return Err(PositionsError::InvalidBitWidth { bit_width });
                }
                let block_bytes = (bit_width as usize) << 4;
                if data_len - cursor <= block_bytes {
                    return Err(PositionsError::TruncatedStream {
                        stream: self.stream_name,
                    });
                }
                cursor += 1 + block_bytes;
                count -= BLOCK_LEN as u64;
                skipped += 1;
            }
            let skipped_occs = skipped * BLOCK_LEN as u64;
            self.byte_cursor = cursor;
            self.decoded_count += skipped_occs;
            self.consumed += skipped_occs;
            self.blocks_skipped += skipped;
        }

        if count > 0 {
            self.decode_next_chunk()?;
            debug_assert!(count <= (self.buf_len - self.buf_idx) as u64);
            self.buf_idx += count as usize;
            self.consumed += count;
        }

        if self.decoded_count == self.total_count && self.byte_cursor != self.data.len() {
            return Err(PositionsError::CorruptStream {
                reason: "unexpected trailing bytes in stream",
            });
        }
        Ok(())
    }
}

#[inline]
fn process_run_chunk(
    begin: u64,
    runs: &[(u64, u32)],
    chunk_start: u64,
    vals: &[u32],
    run_idx: &mut usize,
    cur_sum: &mut u32,
    out: &mut Vec<u32>,
) -> Result<(), PositionsError> {
    let chunk_end = chunk_start + vals.len() as u64;
    while *run_idx < runs.len() {
        let (r_start, r_len) = runs[*run_idx];
        let abs_start = begin + r_start;
        let abs_end = abs_start + u64::from(r_len);
        if abs_end <= chunk_start {
            *run_idx += 1;
            *cur_sum = 0;
            continue;
        }
        if abs_start >= chunk_end {
            break;
        }
        let lo = (abs_start.max(chunk_start) - chunk_start) as usize;
        let hi = (abs_end.min(chunk_end) - chunk_start) as usize;
        let mut sum = *cur_sum;
        let mut ovf = 0_u32;
        if hi - lo == 1 {
            let (next, carry) = sum.overflowing_add(vals[lo]);
            if carry {
                return Err(PositionsError::PositionOverflow);
            }
            out.push(next);
            sum = next;
        } else {
            // `Vec::extend` over `slice::Iter::map` (`TrustedLen`) writes directly into `out`'s
            // pre-reserved spare capacity without a stack scratch array memset/memmove.
            out.extend(vals[lo..hi].iter().map(|&d| {
                let (next, carry) = sum.overflowing_add(d);
                ovf |= u32::from(carry);
                sum = next;
                next
            }));
            if ovf != 0 {
                return Err(PositionsError::PositionOverflow);
            }
        }
        if abs_end <= chunk_end {
            *run_idx += 1;
            *cur_sum = 0;
        } else {
            *cur_sum = sum;
            break;
        }
    }
    Ok(())
}

/// Zero-allocation streaming reader decoding one term's positions and optional UTF-16 offsets.
#[derive(Debug)]
pub struct PositionsReader<'a> {
    index_options: IndexOptions,
    pos_stream: Bp128StreamReader<'a>,
    start_stream: Option<Bp128StreamReader<'a>>,
    len_stream: Option<Bp128StreamReader<'a>>,
    prev_pos: u32,
    prev_start: u32,
    doc_remaining: u32,
    /// Offset occurrences skipped lazily when reading positions only (`next_position` /
    /// `append_doc_positions`), flushed in bulk on `skip_occurrences` or `next_occurrence`.
    deferred_offset_skip: u64,
    /// Run list buffer lent out by [`Self::take_run_buffer`].
    window_runs: Vec<(u64, u32)>,
}

impl PositionsReader<'_> {
    /// Returns the [`IndexOptions`] mode of the opened term.
    #[inline]
    #[must_use]
    pub const fn index_options(&self) -> IndexOptions {
        self.index_options
    }

    /// Returns the number of unread occurrences remaining in the current document.
    #[inline]
    #[must_use]
    pub const fn remaining_in_doc(&self) -> u32 {
        self.doc_remaining
    }

    /// Returns the total number of unread occurrences remaining across the entire term stream.
    #[inline]
    #[must_use]
    pub const fn remaining_total(&self) -> u64 {
        self.pos_stream.remaining()
    }

    /// Returns the number of `SIMD-BP128` / `VINT_TAIL` chunks decoded on the position stream.
    #[inline]
    #[must_use]
    pub const fn blocks_decoded(&self) -> u64 {
        self.pos_stream.blocks_decoded
    }

    /// Returns the number of full 128-occurrence `SIMD-BP128` blocks skipped without decoding.
    #[inline]
    #[must_use]
    pub const fn blocks_skipped(&self) -> u64 {
        self.pos_stream.blocks_skipped
    }

    /// Starts decoding a document with term frequency `tf`, resetting doc-local delta bases to `0`.
    #[inline]
    pub fn begin_doc(&mut self, tf: u32) {
        self.prev_pos = 0;
        self.prev_start = 0;
        self.doc_remaining = tf;
    }

    #[inline]
    fn flush_deferred_offset_skip(&mut self) -> Result<(), PositionsError> {
        let pending = self.deferred_offset_skip;
        if pending > 0 {
            if let Some(start_stream) = &mut self.start_stream {
                start_stream.skip(pending)?;
            }
            if let Some(len_stream) = &mut self.len_stream {
                len_stream.skip(pending)?;
            }
            self.deferred_offset_skip = 0;
        }
        Ok(())
    }

    /// Advances the flat occurrence stream(s) by `count`, skipping whole `SIMD-BP128` blocks in O(1).
    ///
    /// Intended for skipping past complete documents (before calling [`Self::begin_doc`] on the
    /// target document). Resets doc-local delta state when `remaining_in_doc` reaches `0`.
    pub fn skip_occurrences(&mut self, count: u64) -> Result<(), PositionsError> {
        let remaining = self.remaining_total();
        if count > remaining {
            return Err(PositionsError::SkipOutOfBounds {
                requested: count,
                remaining,
            });
        }
        self.pos_stream.skip(count)?;
        let offset_skip = count.checked_add(self.deferred_offset_skip).ok_or(
            PositionsError::SkipOutOfBounds {
                requested: u64::MAX,
                remaining,
            },
        )?;
        if let Some(start_stream) = &mut self.start_stream {
            start_stream.skip(offset_skip)?;
        }
        if let Some(len_stream) = &mut self.len_stream {
            len_stream.skip(offset_skip)?;
        }
        self.deferred_offset_skip = 0;
        let sub = u32::try_from(count).unwrap_or(u32::MAX);
        self.doc_remaining = self.doc_remaining.saturating_sub(sub);
        if self.doc_remaining == 0 {
            self.prev_pos = 0;
            self.prev_start = 0;
        }
        Ok(())
    }

    /// Decodes the positions of `tfs.len()` consecutive whole documents (document `i` holds
    /// `tfs[i]` occurrences) and appends them to `out`, back to back, as absolute positions.
    ///
    /// The reader must sit on a document boundary (no unread occurrences of a current document).
    /// One bulk unpack of the delta stream is followed by one pass that turns the deltas into
    /// positions, restarting the running sum at every document. Offset streams stay untouched
    /// and are skipped lazily like in [`Self::append_remaining_positions`].
    pub fn append_window_positions(
        &mut self,
        tfs: &[u32],
        out: &mut Vec<u32>,
    ) -> Result<(), PositionsError> {
        debug_assert_eq!(self.doc_remaining, 0);
        let mut total = 0_u64;
        for &tf in tfs {
            total += u64::from(tf);
        }
        let count = usize::try_from(total).map_err(|_| PositionsError::UnexpectedEof)?;
        if count == 0 {
            return Ok(());
        }
        let base = out.len();
        self.pos_stream.append_raw(count, out)?;
        let mut at = base;
        for &tf in tfs {
            let end = at + tf as usize;
            let mut sum = 0_u32;
            let mut ovf = 0_u32;
            for slot in &mut out[at..end] {
                let (next, carry) = sum.overflowing_add(*slot);
                ovf |= u32::from(carry);
                sum = next;
                *slot = sum;
            }
            if ovf != 0 {
                return Err(PositionsError::PositionOverflow);
            }
            at = end;
        }
        if self.start_stream.is_some() {
            self.deferred_offset_skip += total;
        }
        self.prev_pos = 0;
        self.prev_start = 0;
        self.doc_remaining = 0;
        Ok(())
    }

    /// Skips `gap` occurrences of the window's flat occurrence stream, then decodes one document
    /// of `tf` occurrences and appends its absolute positions to `out`.
    ///
    /// Part of the sparse window read: the reader must sit on a document boundary and the call
    /// sequence for a window must end with [`Self::finish_window_positions`]. Offset streams are
    /// not touched here; that call accounts for them once per window.
    #[inline]
    pub fn append_window_doc_positions(
        &mut self,
        gap: u64,
        tf: u32,
        out: &mut Vec<u32>,
    ) -> Result<(), PositionsError> {
        debug_assert_eq!(self.doc_remaining, 0);
        self.pos_stream.skip(gap)?;
        let mut sum = 0_u32;
        self.pos_stream
            .append_running_sums(tf as usize, &mut sum, out)
    }

    /// Lends the reusable, cleared run list for [`Self::append_window_runs`]; hand it back with
    /// [`Self::return_run_buffer`] so its capacity is kept.
    pub fn take_run_buffer(&mut self) -> Vec<(u64, u32)> {
        let mut runs = std::mem::take(&mut self.window_runs);
        runs.clear();
        runs
    }

    /// Returns the run list lent by [`Self::take_run_buffer`].
    pub fn return_run_buffer(&mut self, runs: Vec<(u64, u32)>) {
        self.window_runs = runs;
    }

    /// Appends the absolute positions of the candidate documents of a window to `out`, back to
    /// back in run order, and leaves the stream at the end of the window.
    ///
    /// `runs` are `(start, tf)` pairs in occurrences relative to the window start, ascending and
    /// non-overlapping; `window_total` is the window's occurrence count. The reader must sit on a
    /// document boundary. Packed blocks without a candidate occurrence are skipped, and needed
    /// blocks are decoded into a stack buffer with zero scratch heap allocations.
    pub fn append_window_runs(
        &mut self,
        runs: &[(u64, u32)],
        window_total: u64,
        out: &mut Vec<u32>,
    ) -> Result<(), PositionsError> {
        debug_assert_eq!(self.doc_remaining, 0);
        self.pos_stream
            .gather_runs_and_advance(runs, window_total, out)?;
        if self.start_stream.is_some() {
            self.deferred_offset_skip += window_total;
        }
        self.prev_pos = 0;
        self.prev_start = 0;
        self.doc_remaining = 0;
        Ok(())
    }

    /// Ends a sparse window read: skips the `tail` occurrences after the last decoded document
    /// and defers the skip of the window's `window_total` offset occurrences.
    pub fn finish_window_positions(
        &mut self,
        tail: u64,
        window_total: u64,
    ) -> Result<(), PositionsError> {
        self.pos_stream.skip(tail)?;
        if self.start_stream.is_some() {
            self.deferred_offset_skip += window_total;
        }
        self.prev_pos = 0;
        self.prev_start = 0;
        self.doc_remaining = 0;
        Ok(())
    }

    /// Decodes the next position in the current document without decoding UTF-16 offset streams.
    ///
    /// Any skipped offset occurrences are deferred and skipped in bulk on the next
    /// [`Self::skip_occurrences`] or [`Self::next_occurrence`] call.
    #[inline]
    pub fn next_position(&mut self) -> Result<Option<u32>, PositionsError> {
        if self.doc_remaining == 0 {
            return Ok(None);
        }
        let pos_delta = self
            .pos_stream
            .next_value()?
            .ok_or(PositionsError::UnexpectedEof)?;
        let position = self
            .prev_pos
            .checked_add(pos_delta)
            .ok_or(PositionsError::PositionOverflow)?;
        self.prev_pos = position;
        if self.start_stream.is_some() {
            self.deferred_offset_skip += 1;
        }
        self.doc_remaining -= 1;
        Ok(Some(position))
    }

    /// Appends all remaining positions for the current document into `out` without decoding
    /// UTF-16 offset streams or allocating per occurrence.
    #[inline]
    pub fn append_remaining_positions(&mut self, out: &mut Vec<u32>) -> Result<(), PositionsError> {
        let rem = self.doc_remaining;
        if rem == 0 {
            return Ok(());
        }
        let mut prev = self.prev_pos;
        self.pos_stream
            .append_running_sums(rem as usize, &mut prev, out)?;
        self.prev_pos = prev;
        if self.start_stream.is_some() {
            self.deferred_offset_skip += u64::from(rem);
        }
        self.doc_remaining = 0;
        Ok(())
    }

    /// Decodes the next occurrence for the current document without heap allocation.
    ///
    /// Returns `Ok(None)` once [`Self::remaining_in_doc`] reaches `0`.
    #[inline]
    pub fn next_occurrence(&mut self) -> Result<Option<PositionOccurrence>, PositionsError> {
        if self.doc_remaining == 0 {
            return Ok(None);
        }

        let pos_delta = self
            .pos_stream
            .next_value()?
            .ok_or(PositionsError::UnexpectedEof)?;
        let position = self
            .prev_pos
            .checked_add(pos_delta)
            .ok_or(PositionsError::PositionOverflow)?;
        self.prev_pos = position;

        let (start_utf16, end_utf16) = if self.start_stream.is_some() && self.len_stream.is_some() {
            self.flush_deferred_offset_skip()?;
            let start_stream = self.start_stream.as_mut().expect("checked above");
            let len_stream = self.len_stream.as_mut().expect("checked above");
            let start_delta = start_stream
                .next_value()?
                .ok_or(PositionsError::UnexpectedEof)?;
            let span_len = len_stream
                .next_value()?
                .ok_or(PositionsError::UnexpectedEof)?;
            let start = self
                .prev_start
                .checked_add(start_delta)
                .ok_or(PositionsError::OffsetOverflow)?;
            let end = start
                .checked_add(span_len)
                .ok_or(PositionsError::OffsetOverflow)?;
            self.prev_start = start;
            (Some(start), Some(end))
        } else {
            (None, None)
        };

        self.doc_remaining -= 1;
        Ok(Some(PositionOccurrence {
            position,
            start_utf16,
            end_utf16,
        }))
    }

    /// Clears `out`, begins a document with frequency `tf`, and appends all `tf` occurrences.
    pub fn collect_doc_occurrences(
        &mut self,
        tf: u32,
        out: &mut Vec<PositionOccurrence>,
    ) -> Result<(), PositionsError> {
        if u64::from(tf) > self.remaining_total() {
            return Err(PositionsError::UnexpectedEof);
        }
        out.clear();
        out.reserve(tf as usize);
        self.begin_doc(tf);
        while let Some(occ) = self.next_occurrence()? {
            out.push(occ);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn index_options_discriminants_and_flags() {
        assert_eq!(IndexOptions::try_from_u8(0), Ok(IndexOptions::Docs));
        assert_eq!(IndexOptions::try_from_u8(1), Ok(IndexOptions::Freqs));
        assert_eq!(IndexOptions::try_from_u8(2), Ok(IndexOptions::Positions));
        assert_eq!(IndexOptions::try_from_u8(3), Ok(IndexOptions::Offsets));
        assert_eq!(
            IndexOptions::try_from_u8(4),
            Err(PositionsError::UnsupportedIndexOptions { raw: 4 })
        );
        assert!(!IndexOptions::Docs.has_positions());
        assert!(!IndexOptions::Freqs.has_positions());
        assert!(IndexOptions::Positions.has_positions());
        assert!(!IndexOptions::Positions.has_offsets());
        assert!(IndexOptions::Offsets.has_positions());
        assert!(IndexOptions::Offsets.has_offsets());
    }

    #[test]
    fn empty_docs_freqs_and_atomic_validation_errors() {
        let mut writer = PositionsSectionWriter::new();
        let occs = [PositionOccurrence::with_offsets(0, 0, 4)];
        let m_docs = writer
            .write_term(IndexOptions::Docs, [(0, occs.as_slice())])
            .expect("docs");
        let m_freqs = writer
            .write_term(IndexOptions::Freqs, [(0, occs.as_slice())])
            .expect("freqs");
        assert_eq!(m_docs.pos_len, 0);
        assert_eq!(m_docs.start_offsets_len, 0);
        assert_eq!(m_docs.len_offsets_len, 0);
        assert_eq!(m_docs.total_term_freq, 1);
        assert_eq!(m_freqs.pos_len, 0);
        assert_eq!(m_freqs.total_term_freq, 1);
        assert!(writer.is_empty());

        let before_len = writer.len();
        let before_terms = writer.term_count();

        assert!(matches!(
            writer.write_term(
                IndexOptions::Positions,
                [(
                    0,
                    [
                        PositionOccurrence::position_only(5),
                        PositionOccurrence::position_only(4)
                    ]
                    .as_slice()
                )]
            ),
            Err(PositionsError::NonMonotonicPosition {
                doc_id: 0,
                prev_position: 5,
                position: 4
            })
        ));
        assert!(matches!(
            writer.write_term(
                IndexOptions::Offsets,
                [(0, [PositionOccurrence::position_only(1)].as_slice())]
            ),
            Err(PositionsError::InvalidOffsets { doc_id: 0, .. })
        ));
        assert!(matches!(
            writer.write_term(
                IndexOptions::Offsets,
                [(0, [PositionOccurrence::with_offsets(1, 10, 9)].as_slice())]
            ),
            Err(PositionsError::InvalidOffsets { doc_id: 0, .. })
        ));
        assert!(matches!(
            writer.write_term(
                IndexOptions::Offsets,
                [(
                    0,
                    [
                        PositionOccurrence::with_offsets(0, 10, 12),
                        PositionOccurrence::with_offsets(1, 9, 11)
                    ]
                    .as_slice()
                )]
            ),
            Err(PositionsError::InvalidOffsets { doc_id: 0, .. })
        ));
        assert!(matches!(
            writer.write_term(
                IndexOptions::Positions,
                [(2, occs.as_slice()), (2, occs.as_slice())]
            ),
            Err(PositionsError::NonMonotonicDocId {
                prev_doc_id: 2,
                doc_id: 2
            })
        ));
        assert_eq!(writer.len(), before_len);
        assert_eq!(writer.term_count(), before_terms);

        let bytes = writer.finish().expect("finish");
        assert_eq!(bytes.len(), POSITIONS_HEADER_LEN);
        let reader = PositionsSectionReader::open(&bytes).expect("open");
        assert_eq!(reader.term_count(), 2);
        reader.verify_payload().expect("verify payload");
        assert_eq!(
            reader.open_term(&m_docs).unwrap_err(),
            PositionsError::PositionsNotIndexed {
                index_options: IndexOptions::Docs
            }
        );
        assert_eq!(
            reader.open_term(&m_freqs).unwrap_err(),
            PositionsError::PositionsNotIndexed {
                index_options: IndexOptions::Freqs
            }
        );
    }

    #[test]
    fn bit_width_zero_block_round_trip_and_skip() {
        let occs: Vec<PositionOccurrence> =
            vec![PositionOccurrence::with_offsets(0, 0, 5); BLOCK_LEN];
        let mut writer = PositionsSectionWriter::new();
        let meta = writer
            .write_term(IndexOptions::Offsets, [(0, occs.as_slice())])
            .expect("write constant block");
        // bit_width=0 blocks take 1 byte (pos_delta=0, start_delta=0); span_len=5 needs 3 bits (1 + 3*16 = 49 bytes).
        assert_eq!(meta.pos_len, 1);
        assert_eq!(meta.start_offsets_len, 1);
        assert_eq!(meta.len_offsets_len, 49);

        let bytes = writer.finish().expect("finish");
        let section = PositionsSectionReader::open(&bytes).expect("open");
        section.verify_payload().expect("verify");

        let mut reader = section.open_term(&meta).expect("open term");
        reader.skip_occurrences(BLOCK_LEN as u64).expect("skip all");
        assert_eq!(reader.blocks_skipped(), 1);
        assert_eq!(reader.blocks_decoded(), 0);
        assert_eq!(reader.remaining_total(), 0);

        let mut reader2 = section.open_term(&meta).expect("open term 2");
        let mut out = Vec::new();
        reader2
            .collect_doc_occurrences(BLOCK_LEN as u32, &mut out)
            .expect("collect");
        assert_eq!(out, occs);
    }

    #[test]
    fn append_window_positions_matches_per_doc_reads_across_blocks() {
        // 90 documents with tf 1..=4 cycle, spanning several 128-occurrence blocks.
        let docs: Vec<Vec<u32>> = (0..90_u32)
            .map(|d| (0..=(d % 4)).map(|i| d + i * 3).collect())
            .collect();
        let occs: Vec<Vec<PositionOccurrence>> = docs
            .iter()
            .map(|d| {
                d.iter()
                    .map(|&p| PositionOccurrence::position_only(p))
                    .collect()
            })
            .collect();
        let mut writer = PositionsSectionWriter::new();
        let meta = writer
            .write_term(
                IndexOptions::Positions,
                occs.iter()
                    .enumerate()
                    .map(|(i, o)| (i as u32, o.as_slice())),
            )
            .expect("write");
        let bytes = writer.finish().expect("finish");
        let section = PositionsSectionReader::open(&bytes).expect("open");
        let tfs: Vec<u32> = docs.iter().map(|d| d.len() as u32).collect();

        let mut reader = section.open_term(&meta).expect("open");
        let mut out = Vec::new();
        reader
            .append_window_positions(&tfs[..40], &mut out)
            .expect("bulk head");
        reader
            .append_window_positions(&tfs[40..], &mut out)
            .expect("bulk tail");
        let expected: Vec<u32> = docs.iter().flatten().copied().collect();
        assert_eq!(out, expected);
        assert_eq!(reader.remaining_total(), 0);
    }

    #[test]
    fn sparse_window_reads_match_per_doc_reads() {
        let docs: Vec<Vec<u32>> = (0..90_u32)
            .map(|d| (0..=(d % 4)).map(|i| d + i * 3).collect())
            .collect();
        let occs: Vec<Vec<PositionOccurrence>> = docs
            .iter()
            .map(|d| {
                d.iter()
                    .map(|&p| PositionOccurrence::position_only(p))
                    .collect()
            })
            .collect();
        let mut writer = PositionsSectionWriter::new();
        let meta = writer
            .write_term(
                IndexOptions::Positions,
                occs.iter()
                    .enumerate()
                    .map(|(i, o)| (i as u32, o.as_slice())),
            )
            .expect("write");
        let bytes = writer.finish().expect("finish");
        let section = PositionsSectionReader::open(&bytes).expect("open");
        let tfs: Vec<u32> = docs.iter().map(|d| d.len() as u32).collect();
        let prefix = |r: usize| tfs[..r].iter().map(|&t| u64::from(t)).sum::<u64>();

        let mut reader = section.open_term(&meta).expect("open");
        let mut out = Vec::new();
        let mut done = 0_usize;
        for &doc in &[3_usize, 4, 30, 31, 70] {
            reader
                .append_window_doc_positions(prefix(doc) - prefix(done), tfs[doc], &mut out)
                .expect("sparse doc");
            done = doc + 1;
        }
        reader
            .finish_window_positions(prefix(90) - prefix(done), prefix(90))
            .expect("finish");
        let expected: Vec<u32> = [3_usize, 4, 30, 31, 70]
            .iter()
            .flat_map(|&d| docs[d].iter().copied())
            .collect();
        assert_eq!(out, expected);
        assert_eq!(reader.remaining_total(), 0);
    }
    #[test]
    fn window_runs_match_per_doc_reads_across_blocks_and_tail() {
        // 90 documents with a tf 1..=4 cycle: 225 occurrences, one packed block and a varint tail.
        let docs: Vec<Vec<u32>> = (0..90_u32)
            .map(|d| (0..=(d % 4)).map(|i| d + i * 3).collect())
            .collect();
        let occs: Vec<Vec<PositionOccurrence>> = docs
            .iter()
            .map(|d| {
                d.iter()
                    .map(|&p| PositionOccurrence::position_only(p))
                    .collect()
            })
            .collect();
        let mut writer = PositionsSectionWriter::new();
        let meta = writer
            .write_term(
                IndexOptions::Positions,
                occs.iter()
                    .enumerate()
                    .map(|(i, o)| (i as u32, o.as_slice())),
            )
            .expect("write");
        let bytes = writer.finish().expect("finish");
        let section = PositionsSectionReader::open(&bytes).expect("open");
        let tfs: Vec<u32> = docs.iter().map(|d| d.len() as u32).collect();
        let prefix =
            |from: usize, to: usize| tfs[from..to].iter().map(|&t| u64::from(t)).sum::<u64>();

        // Three windows: [0, 40) with candidates in the first block, [40, 70) starting mid-block
        // with a candidate in each of the two chunks, and [70, 90) ending exactly at the stream end.
        let mut reader = section.open_term(&meta).expect("open");
        let mut out = Vec::new();
        let mut expected = Vec::new();
        for (from, to, picks) in [
            (0_usize, 40_usize, vec![2_usize, 3, 20]),
            (40, 70, vec![41, 55, 69]),
            (70, 90, vec![89]),
        ] {
            let runs: Vec<(u64, u32)> = picks.iter().map(|&d| (prefix(from, d), tfs[d])).collect();
            reader
                .append_window_runs(&runs, prefix(from, to), &mut out)
                .expect("window runs");
            for &d in &picks {
                expected.extend_from_slice(&docs[d]);
            }
            assert_eq!(out, expected, "window {from}..{to}");
            assert_eq!(reader.remaining_total(), prefix(to, 90));
        }

        // An empty candidate list still moves the stream to the end of the window.
        let mut reader = section.open_term(&meta).expect("open");
        let mut out = Vec::new();
        reader
            .append_window_runs(&[], prefix(0, 40), &mut out)
            .expect("no runs");
        assert!(out.is_empty());
        assert_eq!(reader.remaining_total(), prefix(40, 90));

        // Runs past the window total are rejected instead of reading beyond the stream.
        let mut reader = section.open_term(&meta).expect("open");
        let err = reader.append_window_runs(&[(prefix(0, 90), 1)], prefix(0, 90), &mut Vec::new());
        assert!(err.is_err());
    }
}
