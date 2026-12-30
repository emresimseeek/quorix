//! Little-Endian 4KB sector-aligned `.qwal` frame codec.
//!
//! Layout per frame (always a positive multiple of [`WAL_BLOCK_SIZE`] = `4096` bytes):
//! - `[0..40]` — [`WalFrameHeader`] (`magic`, `flags`, `reserved`, `record_count`, `payload_len`,
//!   `lsn`, `term`, `header_crc32` over `0..32`, `pad`)
//! - `[40..40 + payload_len]` — raw payload bytes (either full [`WalRecord`] batch or a
//!   `CONTINUATION` fragment)
//! - `[40 + payload_len..frame_bytes - 8]` — strict zero padding
//! - `[frame_bytes - 8..frame_bytes]` — contextual `frame_xxh3_64` over
//!   `(shard_uuid, wal_gen, frame_offset, header_40b, payload)`

use std::error::Error;
use std::fmt;
use std::mem::{align_of, offset_of, size_of};
use std::ops::{Deref, Range};
use std::sync::Arc;

use quorix_common::{PrimaryTerm, QuorixError, SeqNo};
use xxhash_rust::xxh3::Xxh3;

use crate::aligned_buf::{AlignedBuf, PAGE_SIZE};
use crate::wal::crc32c::crc32c;

/// 4-byte WAL frame magic (`"QWAL"`).
pub const WAL_MAGIC: [u8; 4] = *b"QWAL";

/// Exact on-disk byte length of [`WalFrameHeader`].
pub const WAL_FRAME_HEADER_LEN: usize = 40;

/// Exact on-disk byte length of the trailing contextual `XXH3-64` checksum.
pub const WAL_TRAILER_LEN: usize = 8;

/// Sector alignment of every WAL frame on disk (`4096` bytes).
pub const WAL_BLOCK_SIZE: usize = 4096;

/// Default recycled/zero-filled WAL segment size (`64 MiB`).
pub const DEFAULT_WAL_SEGMENT_SIZE: u64 = 64 * 1024 * 1024;

/// Default maximum reassembled `CONTINUATION` payload size (`256 MiB`).
///
/// Accommodates a full `128 MiB` document `_source` record plus record framing overhead.
pub const MAX_CONTINUATION_PAYLOAD_BYTES: usize = 256 * 1024 * 1024;

/// Raw UTF-8 JSON `_source` codec tag.
pub const SOURCE_CODEC_RAW_UTF8: u8 = 0x01;

/// Minimum serialized byte length of a single [`WalRecord`] (empty `id`, `None` routing, empty `source`).
///
/// `op_type(1) + seq_no(8) + primary_term(8) + version(8) + routing_tag(1) + id_len(4) + source_codec(1) + source_len(4)`.
pub const MIN_WAL_RECORD_LEN: usize = 35;

/// Frame flag value indicating no special flags (standalone uncompressed frame).
pub const FLAG_NONE: u16 = 0;

/// Frame flag marking the first fragment of a multi-frame `CONTINUATION` chain.
pub const FLAG_CONT_START: u16 = 1 << 0;

/// Frame flag marking an interior fragment of a multi-frame `CONTINUATION` chain.
pub const FLAG_CONT_MID: u16 = 1 << 1;

/// Frame flag marking the final fragment of a multi-frame `CONTINUATION` chain.
pub const FLAG_CONT_END: u16 = 1 << 2;

/// Frame flag marking a compressed payload (reserved; rejected by the codec/reader).
pub const FLAG_COMP: u16 = 1 << 3;

/// Bitmask covering the mutually exclusive continuation flags.
pub const CONT_FLAGS_MASK: u16 = FLAG_CONT_START | FLAG_CONT_MID | FLAG_CONT_END;

/// Bitmask covering all defined frame header flags.
pub const KNOWN_FLAGS_MASK: u16 = CONT_FLAGS_MASK | FLAG_COMP;

const FRAME_OVERHEAD_BYTES: usize = WAL_FRAME_HEADER_LEN + WAL_TRAILER_LEN;

const _: () = {
    assert!(WAL_BLOCK_SIZE == PAGE_SIZE);
    assert!(size_of::<WalFrameHeader>() == WAL_FRAME_HEADER_LEN);
    assert!(align_of::<WalFrameHeader>() == 8);
    assert!(offset_of!(WalFrameHeader, magic) == 0);
    assert!(offset_of!(WalFrameHeader, flags) == 4);
    assert!(offset_of!(WalFrameHeader, reserved) == 6);
    assert!(offset_of!(WalFrameHeader, record_count) == 8);
    assert!(offset_of!(WalFrameHeader, payload_len) == 12);
    assert!(offset_of!(WalFrameHeader, lsn) == 16);
    assert!(offset_of!(WalFrameHeader, term) == 24);
    assert!(offset_of!(WalFrameHeader, header_crc32) == 32);
    assert!(offset_of!(WalFrameHeader, pad) == 36);
};

/// Continuation state carried by a WAL frame header.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ContinuationKind {
    /// Complete payload contained in a single frame (`CONT_*` bits all clear).
    Standalone,
    /// First fragment of a multi-frame payload (`FLAG_CONT_START`).
    Start,
    /// Middle fragment of a multi-frame payload (`FLAG_CONT_MID`).
    Mid,
    /// Final fragment of a multi-frame payload (`FLAG_CONT_END`).
    End,
}

impl ContinuationKind {
    /// Validates `flags` and extracts its [`ContinuationKind`].
    pub const fn from_flags(flags: u16) -> Result<Self, WalCodecError> {
        if (flags & !KNOWN_FLAGS_MASK) != 0 {
            return Err(WalCodecError::UnknownFlags { flags });
        }
        match flags & CONT_FLAGS_MASK {
            0 => Ok(Self::Standalone),
            FLAG_CONT_START => Ok(Self::Start),
            FLAG_CONT_MID => Ok(Self::Mid),
            FLAG_CONT_END => Ok(Self::End),
            _ => Err(WalCodecError::ConflictingContinuationFlags { flags }),
        }
    }
}

/// Errors produced while encoding, validating, or decoding WAL frames and records.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WalCodecError {
    /// Encountered a zeroed magic prefix indicating an unwritten preallocated WAL tail.
    ZeroTail,
    /// Available slice ended before the full frame or 40-byte header.
    TruncatedFrame {
        /// Bytes required.
        expected: usize,
        /// Bytes available.
        available: usize,
    },
    /// Frame magic did not match [`WAL_MAGIC`].
    BadMagic {
        /// Invalid 4-byte magic observed.
        found: [u8; 4],
    },
    /// Header CRC32C over bytes `0..32` did not match `header_crc32`.
    HeaderCrcMismatch {
        /// CRC32C stored in header bytes `32..36`.
        expected: u32,
        /// Recomputed CRC32C over header bytes `0..32`.
        actual: u32,
    },
    /// Header `reserved` or `pad` fields contained non-zero bytes.
    NonZeroHeaderReserved {
        /// Value of header `reserved` field (`6..8`).
        reserved: u16,
        /// Value of header `pad` field (`36..40`).
        pad: u32,
    },
    /// Header `flags` contained undefined bits outside [`KNOWN_FLAGS_MASK`].
    UnknownFlags {
        /// Raw flags field.
        flags: u16,
    },
    /// Header `flags` set more than one mutually exclusive `FLAG_CONT_*` bit.
    ConflictingContinuationFlags {
        /// Raw flags field.
        flags: u16,
    },
    /// Header set [`FLAG_COMP`], which is not supported by the replay/decoder.
    UnsupportedCompression,
    /// Zero-padding region `[40 + payload_len..frame_bytes - 8]` contained a non-zero byte.
    NonZeroPadding {
        /// Offset within the frame where the first non-zero padding byte appeared.
        offset: usize,
    },
    /// Contextual trailing `XXH3-64` checksum mismatch.
    TrailerChecksumMismatch {
        /// Checksum stored in trailer bytes `frame_bytes - 8..frame_bytes`.
        expected: u64,
        /// Recomputed contextual `frame_xxh3_64`.
        actual: u64,
    },
    /// Frame offset is not a multiple of [`WAL_BLOCK_SIZE`].
    UnalignedFrameOffset {
        /// Misaligned byte offset.
        frame_offset: u64,
    },
    /// Frame offset exceeds the configured segment size.
    FrameOffsetOutOfBounds {
        /// Requested byte offset.
        frame_offset: u64,
        /// Configured segment size in bytes.
        segment_size: u64,
    },
    /// Payload size exceeds the maximum representable frame payload or overflowed `usize`.
    PayloadTooLarge {
        /// Requested payload byte length.
        payload_len: usize,
        /// Maximum supported payload byte length.
        max_len: usize,
    },
    /// Caller-supplied destination buffer is smaller than `frame_bytes`.
    BufferTooSmall {
        /// Required byte capacity.
        required: usize,
        /// Available byte capacity.
        available: usize,
    },
    /// Configured WAL segment size is zero or not a multiple of [`WAL_BLOCK_SIZE`].
    InvalidSegmentSize {
        /// Invalid segment size in bytes.
        segment_size: u64,
    },
    /// Configured maximum frame size is invalid or exceeds segment size.
    InvalidMaxFrameBytes {
        /// Invalid frame byte limit.
        max_frame_bytes: usize,
        /// Configured segment size in bytes.
        segment_size: u64,
    },
    /// Unknown serialized [`WalOpType`] discriminant.
    InvalidOpType {
        /// Raw byte read from payload.
        raw: u8,
    },
    /// Serialized `seq_no` is `< -2` ([`SeqNo::UNASSIGNED`]).
    InvalidSeqNo {
        /// Raw signed 64-bit integer read from payload.
        raw: i64,
    },
    /// Optional routing presence tag was neither `0` nor `1`.
    InvalidRoutingTag {
        /// Raw byte read from payload.
        raw: u8,
    },
    /// UTF-8 validation failed while decoding a string field inside a [`WalRecord`].
    InvalidUtf8 {
        /// Name of the malformed field (`"routing"` or `"id"`).
        field: &'static str,
    },
    /// Variable-length field exceeded `u32::MAX` bytes during encoding.
    FieldTooLarge {
        /// Name of the oversized field.
        field: &'static str,
        /// Actual byte length.
        len: usize,
    },
    /// Record payload ended prematurely while decoding a field.
    TruncatedRecord {
        /// Name of the truncated field.
        field: &'static str,
    },
    /// Unconsumed trailing bytes remained after decoding `expected_count` records.
    TrailingRecordBytes {
        /// Number of leftover bytes.
        remaining: usize,
    },
    /// Record batch count exceeded `u32::MAX`.
    TooManyRecords {
        /// Record count supplied.
        count: usize,
    },
    /// Frame LSN counter overflowed `u64::MAX`.
    LsnOverflow,
    /// Segment generation counter overflowed `u64::MAX`.
    WalGenOverflow,
}

impl fmt::Display for WalCodecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroTail => f.write_str("reached zeroed WAL tail"),
            Self::TruncatedFrame {
                expected,
                available,
            } => write!(
                f,
                "truncated WAL frame: expected {expected} bytes, got {available}"
            ),
            Self::BadMagic { found } => write!(f, "invalid WAL frame magic {found:02x?}"),
            Self::HeaderCrcMismatch { expected, actual } => write!(
                f,
                "WAL header CRC32C mismatch: stored {expected:#010x}, computed {actual:#010x}"
            ),
            Self::NonZeroHeaderReserved { reserved, pad } => write!(
                f,
                "non-zero WAL header reserved/pad fields: reserved={reserved:#x}, pad={pad:#x}"
            ),
            Self::UnknownFlags { flags } => write!(f, "unknown WAL frame flags {flags:#06x}"),
            Self::ConflictingContinuationFlags { flags } => {
                write!(f, "conflicting WAL continuation flags {flags:#06x}")
            }
            Self::UnsupportedCompression => {
                f.write_str("WAL frame compression (FLAG_COMP) is not supported yet")
            }
            Self::NonZeroPadding { offset } => {
                write!(f, "non-zero WAL frame padding at byte offset {offset}")
            }
            Self::TrailerChecksumMismatch { expected, actual } => write!(
                f,
                "WAL trailer XXH3-64 mismatch: stored {expected:#018x}, computed {actual:#018x}"
            ),
            Self::UnalignedFrameOffset { frame_offset } => write!(
                f,
                "WAL frame offset {frame_offset} is not aligned to {WAL_BLOCK_SIZE} bytes"
            ),
            Self::FrameOffsetOutOfBounds {
                frame_offset,
                segment_size,
            } => write!(
                f,
                "WAL frame offset {frame_offset} exceeds segment_size {segment_size}"
            ),
            Self::PayloadTooLarge {
                payload_len,
                max_len,
            } => write!(
                f,
                "WAL payload length {payload_len} exceeds maximum {max_len} bytes"
            ),
            Self::BufferTooSmall {
                required,
                available,
            } => write!(
                f,
                "WAL destination buffer too small: need {required} bytes, have {available}"
            ),
            Self::InvalidSegmentSize { segment_size } => write!(
                f,
                "WAL segment_size {segment_size} must be a positive multiple of {WAL_BLOCK_SIZE}"
            ),
            Self::InvalidMaxFrameBytes {
                max_frame_bytes,
                segment_size,
            } => write!(
                f,
                "WAL max_frame_bytes {max_frame_bytes} must be a positive multiple of {WAL_BLOCK_SIZE} and <= segment_size {segment_size}"
            ),
            Self::InvalidOpType { raw } => write!(f, "invalid WAL op_type tag {raw}"),
            Self::InvalidSeqNo { raw } => write!(f, "invalid WAL seq_no {raw} (must be >= -2)"),
            Self::InvalidRoutingTag { raw } => {
                write!(
                    f,
                    "invalid WAL routing presence tag {raw} (expected 0 or 1)"
                )
            }
            Self::InvalidUtf8 { field } => {
                write!(f, "invalid UTF-8 in WAL record field '{field}'")
            }
            Self::FieldTooLarge { field, len } => {
                write!(
                    f,
                    "WAL record field '{field}' length {len} exceeds u32::MAX"
                )
            }
            Self::TruncatedRecord { field } => {
                write!(f, "truncated WAL record while reading field '{field}'")
            }
            Self::TrailingRecordBytes { remaining } => {
                write!(f, "WAL record payload has {remaining} trailing bytes")
            }
            Self::TooManyRecords { count } => {
                write!(f, "WAL record count {count} exceeds u32::MAX")
            }
            Self::LsnOverflow => f.write_str("WAL LSN counter overflowed u64::MAX"),
            Self::WalGenOverflow => f.write_str("WAL generation counter overflowed u64::MAX"),
        }
    }
}

impl Error for WalCodecError {}

impl From<WalCodecError> for QuorixError {
    fn from(err: WalCodecError) -> Self {
        match err {
            WalCodecError::UnalignedFrameOffset { .. }
            | WalCodecError::FrameOffsetOutOfBounds { .. }
            | WalCodecError::PayloadTooLarge { .. }
            | WalCodecError::BufferTooSmall { .. }
            | WalCodecError::InvalidSegmentSize { .. }
            | WalCodecError::InvalidMaxFrameBytes { .. }
            | WalCodecError::FieldTooLarge { .. }
            | WalCodecError::TooManyRecords { .. }
            | WalCodecError::LsnOverflow
            | WalCodecError::WalGenOverflow => Self::IllegalArgument {
                reason: err.to_string(),
            },
            other => Self::StorageCorruption {
                reason: other.to_string(),
                caused_by: None,
            },
        }
    }
}

/// Exact Little-Endian 40-byte WAL frame header.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WalFrameHeader {
    /// Magic bytes (`*b"QWAL"`), offset `0..4`.
    pub magic: [u8; 4],
    /// Bitmask of `FLAG_*` values, offset `4..6`.
    pub flags: u16,
    /// Reserved (must be `0`), offset `6..8`.
    pub reserved: u16,
    /// Number of [`WalRecord`] entries in this frame (or total count on `FLAG_CONT_START`), offset `8..12`.
    pub record_count: u32,
    /// Byte length of the unpadded frame payload, offset `12..16`.
    pub payload_len: u32,
    /// Monotonically increasing frame log sequence number, offset `16..24`.
    pub lsn: u64,
    /// Active shard primary term when this frame was emitted, offset `24..32`.
    pub term: u64,
    /// Castagnoli CRC32C checksum covering bytes `0..32`, offset `32..36`.
    pub header_crc32: u32,
    /// Trailing alignment padding (must be `0`), offset `36..40`.
    pub pad: u32,
}

impl WalFrameHeader {
    /// Validates `flags`, constructs a canonical header, and computes `header_crc32` over `0..32`.
    pub fn new(
        flags: u16,
        record_count: u32,
        payload_len: u32,
        lsn: u64,
        term: u64,
    ) -> Result<Self, WalCodecError> {
        let _ = ContinuationKind::from_flags(flags)?;
        let mut hdr = Self {
            magic: WAL_MAGIC,
            flags,
            reserved: 0,
            record_count,
            payload_len,
            lsn,
            term,
            header_crc32: 0,
            pad: 0,
        };
        let raw = hdr.to_bytes();
        hdr.header_crc32 = crc32c(&raw[0..32]);
        Ok(hdr)
    }

    /// Serializes this header into its exact 40-byte Little-Endian wire representation.
    #[must_use]
    pub fn to_bytes(&self) -> [u8; WAL_FRAME_HEADER_LEN] {
        let mut out = [0u8; WAL_FRAME_HEADER_LEN];
        out[0..4].copy_from_slice(&self.magic);
        out[4..6].copy_from_slice(&self.flags.to_le_bytes());
        out[6..8].copy_from_slice(&self.reserved.to_le_bytes());
        out[8..12].copy_from_slice(&self.record_count.to_le_bytes());
        out[12..16].copy_from_slice(&self.payload_len.to_le_bytes());
        out[16..24].copy_from_slice(&self.lsn.to_le_bytes());
        out[24..32].copy_from_slice(&self.term.to_le_bytes());
        out[32..36].copy_from_slice(&self.header_crc32.to_le_bytes());
        out[36..40].copy_from_slice(&self.pad.to_le_bytes());
        out
    }

    /// Parses and validates a 40-byte Little-Endian header prefix.
    ///
    /// Verifies non-zero tail magic, [`WAL_MAGIC`], CRC32C over bytes `0..32`, zero `reserved`
    /// and `pad` fields, and valid `flags`.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, WalCodecError> {
        if bytes.len() < WAL_FRAME_HEADER_LEN {
            if bytes.len() >= 4 && bytes[0..4] == [0, 0, 0, 0] {
                return Err(WalCodecError::ZeroTail);
            }
            return Err(WalCodecError::TruncatedFrame {
                expected: WAL_FRAME_HEADER_LEN,
                available: bytes.len(),
            });
        }

        let magic = [bytes[0], bytes[1], bytes[2], bytes[3]];
        if magic == [0, 0, 0, 0] {
            return Err(WalCodecError::ZeroTail);
        }
        if magic != WAL_MAGIC {
            return Err(WalCodecError::BadMagic { found: magic });
        }

        let header_crc32 = u32::from_le_bytes([bytes[32], bytes[33], bytes[34], bytes[35]]);
        let actual_crc = crc32c(&bytes[0..32]);
        if header_crc32 != actual_crc {
            return Err(WalCodecError::HeaderCrcMismatch {
                expected: header_crc32,
                actual: actual_crc,
            });
        }

        let flags = u16::from_le_bytes([bytes[4], bytes[5]]);
        let reserved = u16::from_le_bytes([bytes[6], bytes[7]]);
        let record_count = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
        let payload_len = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
        let lsn = u64::from_le_bytes([
            bytes[16], bytes[17], bytes[18], bytes[19], bytes[20], bytes[21], bytes[22], bytes[23],
        ]);
        let term = u64::from_le_bytes([
            bytes[24], bytes[25], bytes[26], bytes[27], bytes[28], bytes[29], bytes[30], bytes[31],
        ]);
        let pad = u32::from_le_bytes([bytes[36], bytes[37], bytes[38], bytes[39]]);

        if reserved != 0 || pad != 0 {
            return Err(WalCodecError::NonZeroHeaderReserved { reserved, pad });
        }

        let _ = ContinuationKind::from_flags(flags)?;

        Ok(Self {
            magic,
            flags,
            reserved,
            record_count,
            payload_len,
            lsn,
            term,
            header_crc32,
            pad,
        })
    }

    /// Extracts and validates the [`ContinuationKind`] encoded in `self.flags`.
    pub const fn continuation_kind(&self) -> Result<ContinuationKind, WalCodecError> {
        ContinuationKind::from_flags(self.flags)
    }

    /// Returns `true` when [`FLAG_COMP`] is set.
    #[must_use]
    pub const fn is_compressed(&self) -> bool {
        (self.flags & FLAG_COMP) != 0
    }

    /// Computes the 4KB-aligned [`WalFrameLayout`] corresponding to `self.payload_len`.
    pub fn layout(&self) -> Result<WalFrameLayout, WalCodecError> {
        WalFrameLayout::compute(self.payload_len as usize)
    }
}

/// Precomputed byte boundaries of a 4KB sector-aligned WAL frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WalFrameLayout {
    /// Payload byte length (`payload_len`).
    pub payload_len: usize,
    /// Total 4KB-aligned on-disk frame size: `(40 + payload_len + 8).next_multiple_of(4096)`.
    pub frame_bytes: usize,
    /// Offset where zero padding begins (`40 + payload_len`).
    pub padding_start: usize,
    /// Length of the zero-padding region (`trailer_start - padding_start`).
    pub padding_len: usize,
    /// Offset where the 8-byte `frame_xxh3_64` trailer begins (`frame_bytes - 8`).
    pub trailer_start: usize,
}

impl WalFrameLayout {
    /// Computes the sector-aligned layout for a payload of `payload_len` bytes.
    pub fn compute(payload_len: usize) -> Result<Self, WalCodecError> {
        if u32::try_from(payload_len).is_err() {
            return Err(WalCodecError::PayloadTooLarge {
                payload_len,
                max_len: u32::MAX as usize,
            });
        }
        let padding_start = WAL_FRAME_HEADER_LEN.checked_add(payload_len).ok_or(
            WalCodecError::PayloadTooLarge {
                payload_len,
                max_len: u32::MAX as usize,
            },
        )?;
        let unaligned =
            padding_start
                .checked_add(WAL_TRAILER_LEN)
                .ok_or(WalCodecError::PayloadTooLarge {
                    payload_len,
                    max_len: u32::MAX as usize,
                })?;
        let frame_bytes =
            checked_round_up_block(unaligned).ok_or(WalCodecError::PayloadTooLarge {
                payload_len,
                max_len: u32::MAX as usize,
            })?;
        let trailer_start = frame_bytes - WAL_TRAILER_LEN;
        let padding_len = trailer_start - padding_start;
        Ok(Self {
            payload_len,
            frame_bytes,
            padding_start,
            padding_len,
            trailer_start,
        })
    }

    /// Returns the maximum payload length that fits inside a frame of `max_frame_bytes`.
    pub fn max_payload_for_frame_bytes(max_frame_bytes: usize) -> Result<usize, WalCodecError> {
        if max_frame_bytes < WAL_BLOCK_SIZE || !max_frame_bytes.is_multiple_of(WAL_BLOCK_SIZE) {
            return Err(WalCodecError::InvalidMaxFrameBytes {
                max_frame_bytes,
                segment_size: max_frame_bytes as u64,
            });
        }
        Ok((max_frame_bytes - FRAME_OVERHEAD_BYTES).min(u32::MAX as usize))
    }

    /// Byte range containing the payload inside the frame.
    #[must_use]
    pub const fn payload_range(&self) -> Range<usize> {
        WAL_FRAME_HEADER_LEN..self.padding_start
    }

    /// Byte range containing the strict zero padding inside the frame.
    #[must_use]
    pub const fn padding_range(&self) -> Range<usize> {
        self.padding_start..self.trailer_start
    }

    /// Byte range containing the 8-byte `frame_xxh3_64` trailer inside the frame.
    #[must_use]
    pub const fn trailer_range(&self) -> Range<usize> {
        self.trailer_start..self.frame_bytes
    }
}

/// Computes the contextual trailing `XXH3-64` checksum binding every frame to
/// `(shard_uuid, wal_gen, frame_offset, header_40b, payload)`.
///
/// Recycled prior-generation WAL segments cannot spoof valid frames in a newer generation because
/// `wal_gen`, `frame_offset`, and `shard_uuid` are all mixed into the digest.
#[must_use]
pub fn frame_xxh3_64(
    shard_uuid: [u8; 16],
    wal_gen: u64,
    frame_offset: u64,
    header_40b: &[u8; WAL_FRAME_HEADER_LEN],
    payload: &[u8],
) -> u64 {
    let mut hasher = Xxh3::new();
    hasher.update(&shard_uuid);
    hasher.update(&wal_gen.to_le_bytes());
    hasher.update(&frame_offset.to_le_bytes());
    hasher.update(header_40b);
    hasher.update(payload);
    hasher.digest()
}

/// WAL operation tag.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum WalOpType {
    /// Index (insert or overwrite) a document.
    Index = 1,
    /// Create a document only if absent.
    Create = 2,
    /// Delete a document tombstone.
    Delete = 3,
    /// Replication/checkpoint no-op operation.
    NoOp = 4,
    /// Shard mapping update record.
    Mapping = 5,
}

impl WalOpType {
    /// Returns the wire-format `u8` tag.
    #[must_use]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    /// Parses a wire-format `u8` tag into a [`WalOpType`].
    pub const fn from_u8(raw: u8) -> Result<Self, WalCodecError> {
        match raw {
            1 => Ok(Self::Index),
            2 => Ok(Self::Create),
            3 => Ok(Self::Delete),
            4 => Ok(Self::NoOp),
            5 => Ok(Self::Mapping),
            _ => Err(WalCodecError::InvalidOpType { raw }),
        }
    }
}

/// Immutable `_source` / mapping bytes carried by a [`WalRecord`].
///
/// Either an owned buffer or a reference-counted slice shared with the caller (for example a
/// zero-copy slice of an HTTP `_bulk` body), so queuing a record for group commit does not copy
/// the document. Dereferences to `[u8]`; equality compares contents.
#[derive(Clone)]
pub struct WalSource(WalSourceRepr);

#[derive(Clone)]
enum WalSourceRepr {
    Owned(Vec<u8>),
    Shared(Arc<dyn AsRef<[u8]> + Send + Sync>),
}

impl WalSource {
    /// Wraps a shared byte container (such as `bytes::Bytes`) without copying its contents.
    #[must_use]
    pub fn from_shared<T>(bytes: T) -> Self
    where
        T: AsRef<[u8]> + Send + Sync + 'static,
    {
        Self(WalSourceRepr::Shared(Arc::new(bytes)))
    }

    /// Returns the bytes.
    #[must_use]
    pub fn as_slice(&self) -> &[u8] {
        match &self.0 {
            WalSourceRepr::Owned(v) => v,
            WalSourceRepr::Shared(s) => (**s).as_ref(),
        }
    }

    /// Converts into an owned buffer, copying only when the bytes are shared.
    #[must_use]
    pub fn into_vec(self) -> Vec<u8> {
        match self.0 {
            WalSourceRepr::Owned(v) => v,
            WalSourceRepr::Shared(s) => (*s).as_ref().to_vec(),
        }
    }
}

impl Default for WalSource {
    fn default() -> Self {
        Self(WalSourceRepr::Owned(Vec::new()))
    }
}

impl Deref for WalSource {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        self.as_slice()
    }
}

impl AsRef<[u8]> for WalSource {
    fn as_ref(&self) -> &[u8] {
        self.as_slice()
    }
}

impl From<Vec<u8>> for WalSource {
    fn from(value: Vec<u8>) -> Self {
        Self(WalSourceRepr::Owned(value))
    }
}

impl From<&[u8]> for WalSource {
    fn from(value: &[u8]) -> Self {
        Self(WalSourceRepr::Owned(value.to_vec()))
    }
}

impl PartialEq for WalSource {
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl Eq for WalSource {}

impl PartialEq<Vec<u8>> for WalSource {
    fn eq(&self, other: &Vec<u8>) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl PartialEq<[u8]> for WalSource {
    fn eq(&self, other: &[u8]) -> bool {
        self.as_slice() == other
    }
}

impl fmt::Debug for WalSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "WalSource({} bytes)", self.as_slice().len())
    }
}

/// Individual logical operation serialized inside a WAL frame payload.
///
/// Wire layout (strictly Little-Endian):
/// `op_type(1B) | seq_no(i64 LE) | primary_term(u64 LE) | version(u64 LE) |`
/// `routing(0u8 | 1u8 + u32 len + utf8) | id(u32 len + utf8) | source_codec(1B) | source(u32 len + bytes)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WalRecord {
    /// Operation kind.
    pub op_type: WalOpType,
    /// Per-shard sequence number (`>= -2`).
    pub seq_no: SeqNo,
    /// Shard primary term assigned when this operation was accepted.
    pub primary_term: PrimaryTerm,
    /// Document or mapping version.
    pub version: u64,
    /// Optional custom routing key.
    pub routing: Option<String>,
    /// Document identifier (`_id`).
    pub id: String,
    /// Codec tag for `source` (defaults to [`SOURCE_CODEC_RAW_UTF8`]).
    pub source_codec: u8,
    /// Raw codec-tagged `_source` or mapping bytes.
    pub source: WalSource,
}

impl WalRecord {
    /// Constructs an [`WalOpType::Index`] record tagged with [`SOURCE_CODEC_RAW_UTF8`].
    #[must_use]
    pub fn index(
        seq_no: SeqNo,
        primary_term: PrimaryTerm,
        version: u64,
        routing: Option<String>,
        id: impl Into<String>,
        source: impl Into<WalSource>,
    ) -> Self {
        Self {
            op_type: WalOpType::Index,
            seq_no,
            primary_term,
            version,
            routing,
            id: id.into(),
            source_codec: SOURCE_CODEC_RAW_UTF8,
            source: source.into(),
        }
    }

    /// Constructs a [`WalOpType::Create`] record tagged with [`SOURCE_CODEC_RAW_UTF8`].
    #[must_use]
    pub fn create(
        seq_no: SeqNo,
        primary_term: PrimaryTerm,
        version: u64,
        routing: Option<String>,
        id: impl Into<String>,
        source: impl Into<WalSource>,
    ) -> Self {
        Self {
            op_type: WalOpType::Create,
            seq_no,
            primary_term,
            version,
            routing,
            id: id.into(),
            source_codec: SOURCE_CODEC_RAW_UTF8,
            source: source.into(),
        }
    }

    /// Constructs a [`WalOpType::Delete`] record with an empty source body.
    #[must_use]
    pub fn delete(
        seq_no: SeqNo,
        primary_term: PrimaryTerm,
        version: u64,
        routing: Option<String>,
        id: impl Into<String>,
    ) -> Self {
        Self {
            op_type: WalOpType::Delete,
            seq_no,
            primary_term,
            version,
            routing,
            id: id.into(),
            source_codec: SOURCE_CODEC_RAW_UTF8,
            source: WalSource::default(),
        }
    }

    /// Constructs a [`WalOpType::NoOp`] record.
    #[must_use]
    pub fn no_op(seq_no: SeqNo, primary_term: PrimaryTerm, version: u64) -> Self {
        Self {
            op_type: WalOpType::NoOp,
            seq_no,
            primary_term,
            version,
            routing: None,
            id: String::new(),
            source_codec: SOURCE_CODEC_RAW_UTF8,
            source: WalSource::default(),
        }
    }

    /// Constructs a [`WalOpType::Mapping`] record tagged with [`SOURCE_CODEC_RAW_UTF8`].
    #[must_use]
    pub fn mapping(
        seq_no: SeqNo,
        primary_term: PrimaryTerm,
        version: u64,
        mapping_json: impl Into<WalSource>,
    ) -> Self {
        Self {
            op_type: WalOpType::Mapping,
            seq_no,
            primary_term,
            version,
            routing: None,
            id: String::new(),
            source_codec: SOURCE_CODEC_RAW_UTF8,
            source: mapping_json.into(),
        }
    }

    /// Returns the exact serialized byte length of this record.
    #[must_use]
    pub fn encoded_len(&self) -> usize {
        let routing_extra = self.routing.as_ref().map_or(0, |r| 4 + r.len());
        MIN_WAL_RECORD_LEN + routing_extra + self.id.len() + self.source.len()
    }

    /// Appends this record's Little-Endian wire encoding to `out`.
    pub fn encode_into(&self, out: &mut Vec<u8>) -> Result<(), WalCodecError> {
        if let Some(routing) = &self.routing
            && u32::try_from(routing.len()).is_err()
        {
            return Err(WalCodecError::FieldTooLarge {
                field: "routing",
                len: routing.len(),
            });
        }
        let id_len = u32::try_from(self.id.len()).map_err(|_| WalCodecError::FieldTooLarge {
            field: "id",
            len: self.id.len(),
        })?;
        let source_len =
            u32::try_from(self.source.len()).map_err(|_| WalCodecError::FieldTooLarge {
                field: "source",
                len: self.source.len(),
            })?;

        out.push(self.op_type.as_u8());
        out.extend_from_slice(&self.seq_no.as_i64().to_le_bytes());
        out.extend_from_slice(&self.primary_term.as_u64().to_le_bytes());
        out.extend_from_slice(&self.version.to_le_bytes());
        match &self.routing {
            Some(routing) => {
                let routing_len = routing.len() as u32;
                out.push(1);
                out.extend_from_slice(&routing_len.to_le_bytes());
                out.extend_from_slice(routing.as_bytes());
            }
            None => out.push(0),
        }
        out.extend_from_slice(&id_len.to_le_bytes());
        out.extend_from_slice(self.id.as_bytes());
        out.push(self.source_codec);
        out.extend_from_slice(&source_len.to_le_bytes());
        out.extend_from_slice(&self.source);
        Ok(())
    }

    /// Decodes a single [`WalRecord`] starting at `bytes[*pos]` and advances `*pos`.
    pub fn decode_from(bytes: &[u8], pos: &mut usize) -> Result<Self, WalCodecError> {
        let op_type = WalOpType::from_u8(read_u8(bytes, pos, "op_type")?)?;
        let raw_seq_no = read_i64_le(bytes, pos, "seq_no")?;
        let seq_no = SeqNo::from_raw(raw_seq_no)
            .map_err(|_| WalCodecError::InvalidSeqNo { raw: raw_seq_no })?;
        let primary_term = PrimaryTerm::new(read_u64_le(bytes, pos, "primary_term")?);
        let version = read_u64_le(bytes, pos, "version")?;

        let routing_tag = read_u8(bytes, pos, "routing_tag")?;
        let routing = match routing_tag {
            0 => None,
            1 => {
                let len = read_u32_le(bytes, pos, "routing_len")? as usize;
                let slice = read_bytes(bytes, pos, len, "routing")?;
                let s = std::str::from_utf8(slice)
                    .map_err(|_| WalCodecError::InvalidUtf8 { field: "routing" })?;
                Some(s.to_owned())
            }
            raw => return Err(WalCodecError::InvalidRoutingTag { raw }),
        };

        let id_len = read_u32_le(bytes, pos, "id_len")? as usize;
        let id_slice = read_bytes(bytes, pos, id_len, "id")?;
        let id = std::str::from_utf8(id_slice)
            .map_err(|_| WalCodecError::InvalidUtf8 { field: "id" })?
            .to_owned();

        let source_codec = read_u8(bytes, pos, "source_codec")?;
        let source_len = read_u32_le(bytes, pos, "source_len")? as usize;
        let source = WalSource::from(read_bytes(bytes, pos, source_len, "source")?.to_vec());

        Ok(Self {
            op_type,
            seq_no,
            primary_term,
            version,
            routing,
            id,
            source_codec,
            source,
        })
    }
}

/// Serializes a slice of [`WalRecord`] entries into a Little-Endian payload buffer.
pub fn encode_records(records: &[WalRecord]) -> Result<Vec<u8>, WalCodecError> {
    let mut total = 0usize;
    for rec in records {
        total = total
            .checked_add(rec.encoded_len())
            .ok_or(WalCodecError::PayloadTooLarge {
                payload_len: usize::MAX,
                max_len: usize::MAX,
            })?;
    }
    let mut out = Vec::with_capacity(total);
    for rec in records {
        rec.encode_into(&mut out)?;
    }
    Ok(out)
}

/// Decodes exactly `expected_count` [`WalRecord`] entries occupying all of `bytes`.
pub fn decode_records(bytes: &[u8], expected_count: u32) -> Result<Vec<WalRecord>, WalCodecError> {
    let max_possible = bytes.len() / MIN_WAL_RECORD_LEN;
    let initial_cap = (expected_count as usize).min(max_possible);
    let mut records = Vec::with_capacity(initial_cap);
    let mut pos = 0usize;
    for _ in 0..expected_count {
        records.push(WalRecord::decode_from(bytes, &mut pos)?);
    }
    if pos != bytes.len() {
        return Err(WalCodecError::TrailingRecordBytes {
            remaining: bytes.len() - pos,
        });
    }
    Ok(records)
}

/// Cryptographic/location context bound into every frame's trailing `XXH3-64` checksum.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WalFrameContext {
    /// Owning shard UUID (16 bytes).
    pub shard_uuid: [u8; 16],
    /// Monotonic WAL segment generation (`wal_<gen:016x>.qwal`).
    pub wal_gen: u64,
    /// 4KB-aligned byte offset of this frame inside its WAL segment.
    pub frame_offset: u64,
}

/// Logical metadata written into a frame's 40-byte header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WalFrameMeta {
    /// Bitmask of `FLAG_*` flags.
    pub flags: u16,
    /// Record count (set to `0` on `FLAG_CONT_MID` and `FLAG_CONT_END` frames).
    pub record_count: u32,
    /// Frame log sequence number.
    pub lsn: u64,
    /// Active shard primary term.
    pub term: u64,
}

/// Zero-copy view over a decoded and integrity-verified WAL frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecodedFrame<'a> {
    /// Validated 40-byte frame header.
    pub header: WalFrameHeader,
    /// Computed 4KB-aligned frame layout.
    pub layout: WalFrameLayout,
    /// Unpadded payload slice inside the source buffer.
    pub payload: &'a [u8],
    /// Verified contextual trailing `XXH3-64` digest.
    pub frame_xxh3_64: u64,
}

/// Encodes one 4KB-aligned WAL frame into `dst[..layout.frame_bytes]`, strictly zeroing padding.
pub fn encode_frame_into_slice(
    dst: &mut [u8],
    ctx: WalFrameContext,
    meta: WalFrameMeta,
    payload: &[u8],
) -> Result<WalFrameLayout, WalCodecError> {
    if !ctx.frame_offset.is_multiple_of(WAL_BLOCK_SIZE as u64) {
        return Err(WalCodecError::UnalignedFrameOffset {
            frame_offset: ctx.frame_offset,
        });
    }
    let layout = WalFrameLayout::compute(payload.len())?;
    if dst.len() < layout.frame_bytes {
        return Err(WalCodecError::BufferTooSmall {
            required: layout.frame_bytes,
            available: dst.len(),
        });
    }

    let header = WalFrameHeader::new(
        meta.flags,
        meta.record_count,
        payload.len() as u32,
        meta.lsn,
        meta.term,
    )?;
    let header_bytes = header.to_bytes();
    let digest = frame_xxh3_64(
        ctx.shard_uuid,
        ctx.wal_gen,
        ctx.frame_offset,
        &header_bytes,
        payload,
    );

    dst[0..WAL_FRAME_HEADER_LEN].copy_from_slice(&header_bytes);
    dst[layout.payload_range()].copy_from_slice(payload);
    dst[layout.padding_range()].fill(0);
    dst[layout.trailer_range()].copy_from_slice(&digest.to_le_bytes());

    Ok(layout)
}

/// Encodes one 4KB-aligned WAL frame into an [`AlignedBuf`] and updates `buf.len()`.
pub fn encode_frame_into_aligned_buf(
    buf: &mut AlignedBuf,
    ctx: WalFrameContext,
    meta: WalFrameMeta,
    payload: &[u8],
) -> Result<WalFrameLayout, WalCodecError> {
    let layout = WalFrameLayout::compute(payload.len())?;
    if buf.cap() < layout.frame_bytes {
        return Err(WalCodecError::BufferTooSmall {
            required: layout.frame_bytes,
            available: buf.cap(),
        });
    }
    let written = encode_frame_into_slice(
        &mut buf.as_full_mut_slice()[..layout.frame_bytes],
        ctx,
        meta,
        payload,
    )?;
    buf.set_len(written.frame_bytes);
    Ok(written)
}

/// Allocates a `Vec<u8>` of length `layout.frame_bytes` and encodes one WAL frame into it.
pub fn encode_frame_to_vec(
    ctx: WalFrameContext,
    meta: WalFrameMeta,
    payload: &[u8],
) -> Result<Vec<u8>, WalCodecError> {
    let layout = WalFrameLayout::compute(payload.len())?;
    let mut out = vec![0u8; layout.frame_bytes];
    let _ = encode_frame_into_slice(&mut out, ctx, meta, payload)?;
    Ok(out)
}

/// Decodes and cryptographically verifies a 4KB-aligned WAL frame at `ctx`.
///
/// Checks offset alignment, header magic/CRC32C/reserved/flags, frame length bounds, contextual
/// `frame_xxh3_64`, and (when `verify_zero_padding` is `true`) strict zero padding between
/// `40 + payload_len` and `frame_bytes - 8`.
pub fn decode_frame<'a>(
    slice: &'a [u8],
    ctx: WalFrameContext,
    verify_zero_padding: bool,
) -> Result<DecodedFrame<'a>, WalCodecError> {
    if !ctx.frame_offset.is_multiple_of(WAL_BLOCK_SIZE as u64) {
        return Err(WalCodecError::UnalignedFrameOffset {
            frame_offset: ctx.frame_offset,
        });
    }

    let header = WalFrameHeader::from_bytes(slice)?;
    let layout = header.layout()?;
    if slice.len() < layout.frame_bytes {
        return Err(WalCodecError::TruncatedFrame {
            expected: layout.frame_bytes,
            available: slice.len(),
        });
    }

    let header_bytes: &[u8; WAL_FRAME_HEADER_LEN] = slice[0..WAL_FRAME_HEADER_LEN]
        .try_into()
        .expect("header slice length already verified");
    let payload = &slice[layout.payload_range()];
    let trailer_bytes: [u8; WAL_TRAILER_LEN] = slice[layout.trailer_range()]
        .try_into()
        .expect("trailer slice length already verified");
    let stored_hash = u64::from_le_bytes(trailer_bytes);
    let computed_hash = frame_xxh3_64(
        ctx.shard_uuid,
        ctx.wal_gen,
        ctx.frame_offset,
        header_bytes,
        payload,
    );
    if stored_hash != computed_hash {
        return Err(WalCodecError::TrailerChecksumMismatch {
            expected: stored_hash,
            actual: computed_hash,
        });
    }

    if verify_zero_padding {
        let padding = &slice[layout.padding_range()];
        if let Some(rel_idx) = padding.iter().position(|&b| b != 0) {
            return Err(WalCodecError::NonZeroPadding {
                offset: layout.padding_start + rel_idx,
            });
        }
    }

    Ok(DecodedFrame {
        header,
        layout,
        payload,
        frame_xxh3_64: stored_hash,
    })
}

/// Planned frame placement emitted by [`WalWriteCursor::plan_payload_frames`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlannedWalFrame {
    /// Target `(shard_uuid, wal_gen, frame_offset)` context.
    pub ctx: WalFrameContext,
    /// Header metadata (`flags`, `record_count`, `lsn`, `term`).
    pub meta: WalFrameMeta,
    /// Computed 4KB-aligned frame layout.
    pub layout: WalFrameLayout,
    /// Start offset of this fragment inside the caller's full payload slice.
    pub payload_start: usize,
    /// Byte length of this fragment inside the caller's full payload slice.
    pub payload_len: usize,
}

impl PlannedWalFrame {
    /// Returns the byte range inside the full payload covered by this frame.
    #[must_use]
    pub const fn payload_range(&self) -> Range<usize> {
        self.payload_start..(self.payload_start + self.payload_len)
    }

    /// Encodes this planned frame fragment from `full_payload` into `dst`.
    pub fn encode_into_slice(
        &self,
        dst: &mut [u8],
        full_payload: &[u8],
    ) -> Result<WalFrameLayout, WalCodecError> {
        let fragment = &full_payload[self.payload_range()];
        encode_frame_into_slice(dst, self.ctx, self.meta, fragment)
    }

    /// Encodes this planned frame fragment from `full_payload` into `buf`.
    pub fn encode_into_aligned_buf(
        &self,
        buf: &mut AlignedBuf,
        full_payload: &[u8],
    ) -> Result<WalFrameLayout, WalCodecError> {
        let fragment = &full_payload[self.payload_range()];
        encode_frame_into_aligned_buf(buf, self.ctx, self.meta, fragment)
    }

    /// Encodes this planned frame fragment from `full_payload` into a newly allocated `Vec<u8>`.
    pub fn encode_to_vec(&self, full_payload: &[u8]) -> Result<Vec<u8>, WalCodecError> {
        let fragment = &full_payload[self.payload_range()];
        encode_frame_to_vec(self.ctx, self.meta, fragment)
    }
}

/// Owned encoded WAL frame paired with its placement plan.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EncodedWalFrame {
    /// Frame context, header metadata, layout, and fragment range.
    pub plan: PlannedWalFrame,
    /// Exact 4KB-aligned on-disk bytes for this frame.
    pub bytes: Vec<u8>,
}

/// Stateful segment-aware frame planner and encoder supporting cross-`wal_gen` `CONTINUATION` chains.
///
/// Record framing layout:
/// - Single frames are never split across segments; if remaining segment space is smaller than
///   `frame_bytes`, the cursor rotates to `wal_gen + 1` at offset `0`.
/// - Payloads exceeding a single frame's capacity are split into
///   `FLAG_CONT_START -> FLAG_CONT_MID* -> FLAG_CONT_END` frames carrying monotonic `lsn` and
///   constant `term`, seamlessly spanning `wal_gen` boundaries.
///   A writer starts a chain that does not fit into the rest of a file at the beginning of the
///   next one ([`Self::plan_append_frames`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WalWriteCursor {
    shard_uuid: [u8; 16],
    wal_gen: u64,
    frame_offset: u64,
    next_lsn: u64,
    segment_size: u64,
    max_frame_bytes: usize,
}

impl WalWriteCursor {
    /// Creates a new cursor positioned at `(initial_wal_gen, 0)` with `next_lsn = initial_lsn`.
    pub fn new(
        shard_uuid: [u8; 16],
        initial_wal_gen: u64,
        initial_lsn: u64,
        segment_size: u64,
    ) -> Result<Self, WalCodecError> {
        if segment_size < WAL_BLOCK_SIZE as u64
            || !segment_size.is_multiple_of(WAL_BLOCK_SIZE as u64)
        {
            return Err(WalCodecError::InvalidSegmentSize { segment_size });
        }
        let default_cap = usize::try_from(segment_size)
            .unwrap_or(DEFAULT_WAL_SEGMENT_SIZE as usize)
            .min(DEFAULT_WAL_SEGMENT_SIZE as usize);
        Ok(Self {
            shard_uuid,
            wal_gen: initial_wal_gen,
            frame_offset: 0,
            next_lsn: initial_lsn,
            segment_size,
            max_frame_bytes: default_cap,
        })
    }

    /// Overrides the maximum frame byte size emitted by this cursor.
    ///
    /// Must be a positive multiple of [`WAL_BLOCK_SIZE`] and `<= segment_size`.
    pub fn with_max_frame_bytes(mut self, max_frame_bytes: usize) -> Result<Self, WalCodecError> {
        if max_frame_bytes < WAL_BLOCK_SIZE
            || !max_frame_bytes.is_multiple_of(WAL_BLOCK_SIZE)
            || (max_frame_bytes as u64) > self.segment_size
        {
            return Err(WalCodecError::InvalidMaxFrameBytes {
                max_frame_bytes,
                segment_size: self.segment_size,
            });
        }
        self.max_frame_bytes = max_frame_bytes;
        Ok(self)
    }

    /// Overrides the starting 4KB-aligned write offset inside the active segment.
    ///
    /// Setting `frame_offset == segment_size` is permitted and represents a full segment whose
    /// next planned frame will rotate to `wal_gen + 1` at offset `0`.
    pub fn with_frame_offset(mut self, frame_offset: u64) -> Result<Self, WalCodecError> {
        if !frame_offset.is_multiple_of(WAL_BLOCK_SIZE as u64) {
            return Err(WalCodecError::UnalignedFrameOffset { frame_offset });
        }
        if frame_offset > self.segment_size {
            return Err(WalCodecError::FrameOffsetOutOfBounds {
                frame_offset,
                segment_size: self.segment_size,
            });
        }
        self.frame_offset = frame_offset;
        Ok(self)
    }

    /// Returns the shard UUID bound into emitted frames.
    #[must_use]
    pub const fn shard_uuid(&self) -> [u8; 16] {
        self.shard_uuid
    }

    /// Returns the active WAL segment generation.
    #[must_use]
    pub const fn wal_gen(&self) -> u64 {
        self.wal_gen
    }

    /// Returns the next 4KB-aligned write offset inside the active segment.
    #[must_use]
    pub const fn frame_offset(&self) -> u64 {
        self.frame_offset
    }

    /// Returns the next LSN that will be assigned.
    #[must_use]
    pub const fn next_lsn(&self) -> u64 {
        self.next_lsn
    }

    /// Returns the configured segment byte size.
    #[must_use]
    pub const fn segment_size(&self) -> u64 {
        self.segment_size
    }

    /// Returns the configured maximum frame byte size.
    #[must_use]
    pub const fn max_frame_bytes(&self) -> usize {
        self.max_frame_bytes
    }

    /// Plans one standalone frame or a multi-frame `CONTINUATION` chain for `payload_len` bytes.
    ///
    /// Updates cursor position atomically only after planning succeeds.
    pub fn plan_payload_frames(
        &mut self,
        term: u64,
        record_count: u32,
        payload_len: usize,
    ) -> Result<Vec<PlannedWalFrame>, WalCodecError> {
        let mut wal_gen = self.wal_gen;
        let mut frame_offset = self.frame_offset;
        let mut next_lsn = self.next_lsn;
        let max_single_payload = WalFrameLayout::max_payload_for_frame_bytes(self.max_frame_bytes)?;

        let mut planned = Vec::new();
        if payload_len <= max_single_payload {
            let layout = WalFrameLayout::compute(payload_len)?;
            if self.segment_size - frame_offset < layout.frame_bytes as u64 {
                wal_gen = wal_gen
                    .checked_add(1)
                    .ok_or(WalCodecError::WalGenOverflow)?;
                frame_offset = 0;
            }
            let lsn = next_lsn;
            next_lsn = next_lsn.checked_add(1).ok_or(WalCodecError::LsnOverflow)?;
            planned.push(PlannedWalFrame {
                ctx: WalFrameContext {
                    shard_uuid: self.shard_uuid,
                    wal_gen,
                    frame_offset,
                },
                meta: WalFrameMeta {
                    flags: FLAG_NONE,
                    record_count,
                    lsn,
                    term,
                },
                layout,
                payload_start: 0,
                payload_len,
            });
            frame_offset += layout.frame_bytes as u64;
        } else {
            let mut pos = 0usize;
            while pos < payload_len {
                if self.segment_size - frame_offset < WAL_BLOCK_SIZE as u64 {
                    wal_gen = wal_gen
                        .checked_add(1)
                        .ok_or(WalCodecError::WalGenOverflow)?;
                    frame_offset = 0;
                }
                let remaining_seg = (self.segment_size - frame_offset) as usize;
                let avail_frame_bytes = remaining_seg.min(self.max_frame_bytes);
                let chunk_cap = WalFrameLayout::max_payload_for_frame_bytes(avail_frame_bytes)?;
                let chunk_len = (payload_len - pos).min(chunk_cap);
                let layout = WalFrameLayout::compute(chunk_len)?;

                let is_first = pos == 0;
                let is_last = pos + chunk_len == payload_len;
                let (flags, frame_record_count) = if is_first {
                    (FLAG_CONT_START, record_count)
                } else if is_last {
                    (FLAG_CONT_END, 0)
                } else {
                    (FLAG_CONT_MID, 0)
                };

                let lsn = next_lsn;
                next_lsn = next_lsn.checked_add(1).ok_or(WalCodecError::LsnOverflow)?;
                planned.push(PlannedWalFrame {
                    ctx: WalFrameContext {
                        shard_uuid: self.shard_uuid,
                        wal_gen,
                        frame_offset,
                    },
                    meta: WalFrameMeta {
                        flags,
                        record_count: frame_record_count,
                        lsn,
                        term,
                    },
                    layout,
                    payload_start: pos,
                    payload_len: chunk_len,
                });
                pos += chunk_len;
                frame_offset += layout.frame_bytes as u64;
            }
        }

        self.wal_gen = wal_gen;
        self.frame_offset = frame_offset;
        self.next_lsn = next_lsn;
        Ok(planned)
    }

    /// Plans the frames of one append, as [`Self::plan_payload_frames`] does, except that a
    /// payload that does not fit completely into the rest of the active file starts at offset 0
    /// of the next one. So a `CONTINUATION` chain always starts at the beginning of a file and no
    /// file holds the end of one chain and the start of another. Without this, chains link one
    /// file to the next, and as the oldest file a commit needs is pulled back to the start of a
    /// chain, no file could ever be retired.
    pub fn plan_append_frames(
        &mut self,
        term: u64,
        record_count: u32,
        payload_len: usize,
    ) -> Result<Vec<PlannedWalFrame>, WalCodecError> {
        let mut next = *self;
        let mut plans = next.plan_payload_frames(term, record_count, payload_len)?;
        if self.frame_offset != 0 && plans.last().is_some_and(|p| p.ctx.wal_gen != self.wal_gen) {
            next = *self;
            next.frame_offset = next.segment_size;
            plans = next.plan_payload_frames(term, record_count, payload_len)?;
        }
        *self = next;
        Ok(plans)
    }

    /// Plans and encodes `payload` into owned 4KB-aligned frame buffers.
    pub fn encode_payload(
        &mut self,
        term: u64,
        record_count: u32,
        payload: &[u8],
    ) -> Result<Vec<EncodedWalFrame>, WalCodecError> {
        let mut temp = *self;
        let plans = temp.plan_payload_frames(term, record_count, payload.len())?;
        let mut frames = Vec::with_capacity(plans.len());
        for plan in plans {
            let bytes = plan.encode_to_vec(payload)?;
            frames.push(EncodedWalFrame { plan, bytes });
        }
        *self = temp;
        Ok(frames)
    }

    /// Serializes `records` and encodes them into one standalone frame or a `CONTINUATION` chain.
    pub fn encode_records(
        &mut self,
        term: u64,
        records: &[WalRecord],
    ) -> Result<Vec<EncodedWalFrame>, WalCodecError> {
        let count = u32::try_from(records.len()).map_err(|_| WalCodecError::TooManyRecords {
            count: records.len(),
        })?;
        let payload = encode_records(records)?;
        self.encode_payload(term, count, &payload)
    }
}

const fn checked_round_up_block(value: usize) -> Option<usize> {
    let rem = value % WAL_BLOCK_SIZE;
    if rem == 0 {
        Some(value)
    } else {
        value.checked_add(WAL_BLOCK_SIZE - rem)
    }
}

fn read_u8(bytes: &[u8], pos: &mut usize, field: &'static str) -> Result<u8, WalCodecError> {
    let byte = *bytes
        .get(*pos)
        .ok_or(WalCodecError::TruncatedRecord { field })?;
    *pos += 1;
    Ok(byte)
}

fn read_u32_le(bytes: &[u8], pos: &mut usize, field: &'static str) -> Result<u32, WalCodecError> {
    let end = pos
        .checked_add(4)
        .ok_or(WalCodecError::TruncatedRecord { field })?;
    let slice = bytes
        .get(*pos..end)
        .ok_or(WalCodecError::TruncatedRecord { field })?;
    *pos = end;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn read_u64_le(bytes: &[u8], pos: &mut usize, field: &'static str) -> Result<u64, WalCodecError> {
    let end = pos
        .checked_add(8)
        .ok_or(WalCodecError::TruncatedRecord { field })?;
    let slice = bytes
        .get(*pos..end)
        .ok_or(WalCodecError::TruncatedRecord { field })?;
    *pos = end;
    Ok(u64::from_le_bytes([
        slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
    ]))
}

fn read_i64_le(bytes: &[u8], pos: &mut usize, field: &'static str) -> Result<i64, WalCodecError> {
    Ok(i64::from_le_bytes(
        read_u64_le(bytes, pos, field)?.to_le_bytes(),
    ))
}

fn read_bytes<'a>(
    bytes: &'a [u8],
    pos: &mut usize,
    len: usize,
    field: &'static str,
) -> Result<&'a [u8], WalCodecError> {
    let end = pos
        .checked_add(len)
        .ok_or(WalCodecError::TruncatedRecord { field })?;
    let slice = bytes
        .get(*pos..end)
        .ok_or(WalCodecError::TruncatedRecord { field })?;
    *pos = end;
    Ok(slice)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::aligned_buf::AlignedBufPool;

    #[test]
    fn shared_source_encodes_identically_to_owned_source() {
        let payload = br#"{"msg":"shared"}"#.to_vec();
        let owned = WalRecord::index(
            SeqNo::new(7).expect("seq"),
            PrimaryTerm::new(1),
            1,
            None,
            "doc-1",
            payload.clone(),
        );
        let shared = WalRecord::index(
            SeqNo::new(7).expect("seq"),
            PrimaryTerm::new(1),
            1,
            None,
            "doc-1",
            WalSource::from_shared(payload.clone()),
        );
        assert_eq!(owned, shared);
        assert_eq!(owned.encoded_len(), shared.encoded_len());
        let a = encode_records(&[owned]).expect("encode owned");
        let b = encode_records(std::slice::from_ref(&shared)).expect("encode shared");
        assert_eq!(a, b);
        let decoded = decode_records(&b, 1).expect("decode");
        assert_eq!(decoded[0], shared);
        assert_eq!(decoded[0].source, payload);
        assert_eq!(shared.source.clone().into_vec(), payload);
    }

    #[test]
    fn wal_source_default_is_empty_and_slice_compares_by_content() {
        let empty = WalSource::default();
        assert!(empty.is_empty());
        assert_eq!(empty, WalSource::from(Vec::new()));
        assert_eq!(
            WalSource::from(&b"ab"[..]),
            WalSource::from_shared(b"ab".to_vec())
        );
        assert_ne!(WalSource::from(&b"ab"[..]), WalSource::from(&b"ac"[..]));
    }

    #[test]
    fn header_layout_and_little_endian_encoding() {
        let hdr = WalFrameHeader::new(
            FLAG_CONT_START | FLAG_COMP,
            0x0102_0304,
            0x0506_0708,
            0x1122_3344_5566_7788,
            0x99AA_BBCC_DDEE_FF00,
        )
        .expect("valid header");
        let raw = hdr.to_bytes();
        assert_eq!(&raw[0..4], b"QWAL");
        assert_eq!(&raw[4..6], &(FLAG_CONT_START | FLAG_COMP).to_le_bytes());
        assert_eq!(&raw[6..8], &[0, 0]);
        assert_eq!(&raw[8..12], &0x0102_0304u32.to_le_bytes());
        assert_eq!(&raw[12..16], &0x0506_0708u32.to_le_bytes());
        assert_eq!(&raw[16..24], &0x1122_3344_5566_7788u64.to_le_bytes());
        assert_eq!(&raw[24..32], &0x99AA_BBCC_DDEE_FF00u64.to_le_bytes());
        assert_eq!(&raw[32..36], &crc32c(&raw[0..32]).to_le_bytes());
        assert_eq!(&raw[36..40], &[0, 0, 0, 0]);

        let decoded = WalFrameHeader::from_bytes(&raw).expect("decode header");
        assert_eq!(decoded, hdr);
        assert_eq!(decoded.continuation_kind(), Ok(ContinuationKind::Start));
        assert!(decoded.is_compressed());
    }

    #[test]
    fn continuation_kind_exhaustive_over_all_flag_bits() {
        for raw_flags in 0u16..16 {
            let cont_bits = raw_flags & CONT_FLAGS_MASK;
            let expected = match cont_bits {
                0 => Ok(ContinuationKind::Standalone),
                FLAG_CONT_START => Ok(ContinuationKind::Start),
                FLAG_CONT_MID => Ok(ContinuationKind::Mid),
                FLAG_CONT_END => Ok(ContinuationKind::End),
                _ => Err(WalCodecError::ConflictingContinuationFlags { flags: raw_flags }),
            };
            assert_eq!(
                ContinuationKind::from_flags(raw_flags),
                expected,
                "flags={raw_flags:#06x}"
            );
        }

        for unknown in [1u16 << 4, 1u16 << 8, 1u16 << 15, u16::MAX] {
            assert_eq!(
                ContinuationKind::from_flags(unknown),
                Err(WalCodecError::UnknownFlags { flags: unknown })
            );
        }
    }

    #[test]
    fn frame_layout_boundaries() {
        let cases = [
            (0usize, 4096usize, 4048usize),
            (1, 4096, 4047),
            (4048, 4096, 0),
            (4049, 8192, 4095),
            (4096, 8192, 4048),
            (
                (DEFAULT_WAL_SEGMENT_SIZE as usize) - FRAME_OVERHEAD_BYTES,
                DEFAULT_WAL_SEGMENT_SIZE as usize,
                0,
            ),
            (
                (DEFAULT_WAL_SEGMENT_SIZE as usize) - FRAME_OVERHEAD_BYTES + 1,
                (DEFAULT_WAL_SEGMENT_SIZE as usize) + WAL_BLOCK_SIZE,
                WAL_BLOCK_SIZE - 1,
            ),
        ];

        for (payload_len, expected_frame, expected_pad) in cases {
            let layout = WalFrameLayout::compute(payload_len).expect("valid layout");
            assert_eq!(layout.payload_len, payload_len);
            assert_eq!(layout.frame_bytes, expected_frame);
            assert_eq!(layout.padding_start, WAL_FRAME_HEADER_LEN + payload_len);
            assert_eq!(layout.padding_len, expected_pad);
            assert_eq!(layout.trailer_start, expected_frame - WAL_TRAILER_LEN);
            assert_eq!(layout.payload_range().len(), payload_len);
            assert_eq!(layout.padding_range().len(), expected_pad);
            assert_eq!(layout.trailer_range().len(), WAL_TRAILER_LEN);
        }

        #[cfg(target_pointer_width = "64")]
        assert!(matches!(
            WalFrameLayout::compute((u32::MAX as usize) + 1),
            Err(WalCodecError::PayloadTooLarge { .. })
        ));
    }

    #[test]
    fn wal_record_all_op_types_and_validation_errors() {
        let records = vec![
            WalRecord::index(
                SeqNo::new(0).expect("seq 0"),
                PrimaryTerm::INITIAL,
                1,
                Some("tenant-ğüşiöç".to_owned()),
                "doc-🚀-1",
                r#"{"title":"merhaba dünya"}"#.as_bytes().to_vec(),
            ),
            WalRecord::create(
                SeqNo::new(1).expect("seq 1"),
                PrimaryTerm::new(2),
                3,
                None,
                "doc-2",
                br#"{"x":42}"#.to_vec(),
            ),
            WalRecord::delete(
                SeqNo::new(2).expect("seq 2"),
                PrimaryTerm::new(2),
                4,
                Some("route-2".to_owned()),
                "doc-1",
            ),
            WalRecord::no_op(SeqNo::NO_OPS_PERFORMED, PrimaryTerm::UNASSIGNED, 0),
            WalRecord::mapping(
                SeqNo::new(3).expect("seq 3"),
                PrimaryTerm::new(3),
                5,
                br#"{"properties":{"name":{"type":"text"}}}"#.to_vec(),
            ),
        ];

        let encoded = encode_records(&records).expect("encode records");
        let decoded = decode_records(&encoded, records.len() as u32).expect("decode records");
        assert_eq!(decoded, records);
        assert_eq!(
            decoded.iter().map(|r| r.source_codec).collect::<Vec<_>>(),
            vec![SOURCE_CODEC_RAW_UTF8; 5]
        );

        // Trailing byte rejection.
        let mut with_tail = encoded.clone();
        with_tail.push(0xAA);
        assert_eq!(
            decode_records(&with_tail, records.len() as u32),
            Err(WalCodecError::TrailingRecordBytes { remaining: 1 })
        );

        // Huge untrusted expected_count must return TruncatedRecord without OOM.
        assert!(matches!(
            decode_records(&encoded[..10], u32::MAX),
            Err(WalCodecError::TruncatedRecord { .. })
        ));

        // Invalid op_type.
        let mut bad_op = encoded.clone();
        bad_op[0] = 99;
        assert_eq!(
            decode_records(&bad_op, records.len() as u32),
            Err(WalCodecError::InvalidOpType { raw: 99 })
        );

        // Invalid seq_no (< -2).
        let mut bad_seq = encoded.clone();
        bad_seq[1..9].copy_from_slice(&(-3i64).to_le_bytes());
        assert_eq!(
            decode_records(&bad_seq, records.len() as u32),
            Err(WalCodecError::InvalidSeqNo { raw: -3 })
        );

        // Invalid routing tag.
        let mut bad_route_tag = encoded.clone();
        bad_route_tag[25] = 2;
        assert_eq!(
            decode_records(&bad_route_tag, records.len() as u32),
            Err(WalCodecError::InvalidRoutingTag { raw: 2 })
        );

        // Invalid UTF-8 in routing field.
        let mut bad_utf8 = encoded.clone();
        bad_utf8[30] = 0xFF;
        assert_eq!(
            decode_records(&bad_utf8, records.len() as u32),
            Err(WalCodecError::InvalidUtf8 { field: "routing" })
        );
    }

    #[test]
    fn encode_into_aligned_buf_clears_dirty_padding_and_recycles() {
        let pool = AlignedBufPool::with_capacity(2);
        let mut buf = pool.acquire(WAL_BLOCK_SIZE);
        buf.as_full_mut_slice().fill(0xDE);

        let ctx = WalFrameContext {
            shard_uuid: [0x33; 16],
            wal_gen: 5,
            frame_offset: WAL_BLOCK_SIZE as u64,
        };
        let meta = WalFrameMeta {
            flags: FLAG_NONE,
            record_count: 1,
            lsn: 12,
            term: 4,
        };
        let payload = b"aligned-wal-payload";
        let layout = encode_frame_into_aligned_buf(&mut buf, ctx, meta, payload).expect("encode");
        assert_eq!(buf.len(), WAL_BLOCK_SIZE);
        assert!(buf[layout.padding_range()].iter().all(|&b| b == 0));

        let decoded = decode_frame(&buf, ctx, true).expect("decode");
        assert_eq!(decoded.payload, payload);
        assert_eq!(decoded.header.lsn, 12);
        assert_eq!(decoded.header.term, 4);

        drop(buf);
        assert_eq!(pool.stats().checked_out, 0);
    }

    #[test]
    fn write_cursor_with_frame_offset_resumes_and_validates_bounds() {
        let shard = [0x77; 16];
        let seg_size = (WAL_BLOCK_SIZE * 2) as u64;

        let mut mid = WalWriteCursor::new(shard, 4, 10, seg_size)
            .expect("cursor")
            .with_frame_offset(WAL_BLOCK_SIZE as u64)
            .expect("aligned mid-segment offset");
        assert_eq!(mid.wal_gen(), 4);
        assert_eq!(mid.frame_offset(), WAL_BLOCK_SIZE as u64);
        let plans = mid.plan_payload_frames(2, 1, 16).expect("plan mid");
        assert_eq!(plans.len(), 1);
        assert_eq!(plans[0].ctx.wal_gen, 4);
        assert_eq!(plans[0].ctx.frame_offset, WAL_BLOCK_SIZE as u64);
        assert_eq!(plans[0].meta.lsn, 10);
        assert_eq!(mid.frame_offset(), seg_size);

        let mut full = WalWriteCursor::new(shard, 4, 11, seg_size)
            .expect("cursor")
            .with_frame_offset(seg_size)
            .expect("exact segment_size allowed");
        assert_eq!(full.frame_offset(), seg_size);
        let next_plans = full.plan_payload_frames(2, 1, 16).expect("plan rotate");
        assert_eq!(next_plans.len(), 1);
        assert_eq!(next_plans[0].ctx.wal_gen, 5);
        assert_eq!(next_plans[0].ctx.frame_offset, 0);
        assert_eq!(next_plans[0].meta.lsn, 11);

        assert_eq!(
            WalWriteCursor::new(shard, 1, 1, seg_size)
                .expect("cursor")
                .with_frame_offset(123),
            Err(WalCodecError::UnalignedFrameOffset { frame_offset: 123 })
        );
        assert_eq!(
            WalWriteCursor::new(shard, 1, 1, seg_size)
                .expect("cursor")
                .with_frame_offset(seg_size + WAL_BLOCK_SIZE as u64),
            Err(WalCodecError::FrameOffsetOutOfBounds {
                frame_offset: seg_size + WAL_BLOCK_SIZE as u64,
                segment_size: seg_size,
            })
        );
    }
}
