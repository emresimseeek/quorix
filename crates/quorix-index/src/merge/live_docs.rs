//! On-disk `.del` tombstone bitset format (`QDEL`), canonical filenames, and in-memory
//! [`LiveDocs`] state.
//!
//! # Binary Layout (strictly Little-Endian)
//! ```text
//! [0..64]                  DelHeader (64B, #[repr(C)], CRC32C over 0..60)
//! [64..64 + payload_len]   Payload:
//!                            - SparseRoaring (1, deleted_count * 20 < doc_count):
//!                              portable `roaring::RoaringBitmap` of deleted `doc_id`s
//!                            - DenseBitset64B (2, deleted_count * 20 >= doc_count):
//!                              64B-aligned LE `u64` words of deleted bits (`1 = deleted`),
//!                              tail bits `>= doc_count` and alignment padding words MUST be 0
//! [EOF - 8 .. EOF]         XXH3-64 LE trailer computed over bytes `0..EOF - 8`
//! ```
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`, zero `unsafe` blocks).

use std::error::Error;
use std::fmt;
use std::io::Cursor;
use std::mem::{align_of, offset_of, size_of};
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::Arc;

use quorix_common::{
    BitsetView, EffectiveLiveDocs, FixedBitset, ParentBitset, QuorixError, QuorixResult,
    SegmentUlid, SliceBitsetView, words_for_bits,
};
use quorix_storage::{AlignedBufPool, OpenFlags, RandomReadWrite, StorageIo, SyncMode, crc32c};
use roaring::RoaringBitmap;
use xxhash_rust::xxh3::xxh3_64;

use crate::qseg::MAX_QSEG_DOC_COUNT;

/// Canonical filename prefix for live-docs tombstone files (`seg_<ulid>_<del_gen:016x>.del`).
pub const DEL_FILENAME_PREFIX: &str = "seg_";

/// Canonical filename suffix for live-docs tombstone files (`seg_<ulid>_<del_gen:016x>.del`).
pub const DEL_FILENAME_SUFFIX: &str = ".del";

/// Canonical filename suffix for staged temporary tombstone files (`.del.tmp`).
pub const DEL_TEMP_FILENAME_SUFFIX: &str = ".del.tmp";

/// 4-byte magic identifier starting every `.del` [`DelHeader`] (`*b"QDEL"`).
pub const DEL_MAGIC: [u8; 4] = *b"QDEL";

/// Active `.del` binary format version.
pub const DEL_FORMAT_VERSION: u16 = 1;

/// Fixed byte length of [`DelHeader`] (`64 B`).
pub const DEL_HEADER_LEN: usize = 64;

/// Fixed byte length of the trailing `XXH3-64` checksum (`8 B`).
pub const DEL_TRAILER_LEN: usize = 8;

/// Minimum valid `.del` file length (`64B header + 8B trailer`).
pub const DEL_MIN_FILE_LEN: usize = DEL_HEADER_LEN + DEL_TRAILER_LEN;

/// Cache-line alignment in bytes for [`DelEncoding::DenseBitset64B`] payloads (`64 B`).
pub const DEL_DENSE_ALIGN_BYTES: usize = 64;

/// Cache-line alignment in `u64` words for [`DelEncoding::DenseBitset64B`] payloads (`8` words).
pub const DEL_DENSE_ALIGN_WORDS: usize = DEL_DENSE_ALIGN_BYTES / 8;

/// Inverse threshold ratio selecting sparse Roaring vs dense bitset (`deleted * 20 < doc_count`).
pub const DEL_SPARSE_THRESHOLD_DENOM: u64 = 20;

/// Maximum permitted `.del` file size when reading from storage (`512 MiB`).
pub const MAX_DEL_FILE_BYTES: usize = 512 * 1024 * 1024;

/// Byte length of the CRC32C-covered prefix of [`DelHeader`] (`[0..60]`).
const HEADER_CRC_PREFIX_LEN: usize = 60;

/// Expected stem length between `seg_` and `.del`: 26-char ULID + `_` + 16-char lowercase hex.
const DEL_STEM_LEN: usize = 26 + 1 + 16;

/// Maximum chunk size for staged buffered writes and reads (`64 KiB`).
const DEL_IO_CHUNK_MAX_BYTES: usize = 64 * 1024;

const _: () = {
    assert!(DEL_HEADER_LEN == 64);
    assert!(DEL_TRAILER_LEN == 8);
    assert!(DEL_MIN_FILE_LEN == 72);
    assert!(DEL_DENSE_ALIGN_BYTES == 64);
    assert!(DEL_DENSE_ALIGN_WORDS == 8);
    assert!(DEL_SPARSE_THRESHOLD_DENOM == 20);

    assert!(size_of::<DelHeader>() == DEL_HEADER_LEN);
    assert!(align_of::<DelHeader>() == 8);
    assert!(offset_of!(DelHeader, magic) == 0);
    assert!(offset_of!(DelHeader, format_version) == 4);
    assert!(offset_of!(DelHeader, encoding) == 6);
    assert!(offset_of!(DelHeader, flags) == 7);
    assert!(offset_of!(DelHeader, segment_ulid) == 8);
    assert!(offset_of!(DelHeader, del_gen) == 24);
    assert!(offset_of!(DelHeader, doc_count) == 32);
    assert!(offset_of!(DelHeader, deleted_count) == 36);
    assert!(offset_of!(DelHeader, payload_len) == 40);
    assert!(offset_of!(DelHeader, reserved) == 48);
    assert!(offset_of!(DelHeader, header_crc32) == 60);
};

/// Formats the canonical tombstone filename `seg_<ulid>_<del_gen:016x>.del`.
#[must_use]
pub fn del_filename(ulid: SegmentUlid, del_gen: u64) -> String {
    format!("{DEL_FILENAME_PREFIX}{ulid}_{del_gen:016x}{DEL_FILENAME_SUFFIX}")
}

/// Formats the canonical staged temporary tombstone filename `seg_<ulid>_<del_gen:016x>.del.tmp`.
#[must_use]
pub fn del_temp_filename(ulid: SegmentUlid, del_gen: u64) -> String {
    format!("{DEL_FILENAME_PREFIX}{ulid}_{del_gen:016x}{DEL_TEMP_FILENAME_SUFFIX}")
}

/// Strictly parses a canonical `seg_<ulid>_<del_gen:016x>.del` filename.
///
/// Requires canonical uppercase Crockford Base32 for the 26-character [`SegmentUlid`] and
/// strictly 16 lowercase ASCII hexadecimal characters for `del_gen`.
#[must_use]
pub fn parse_del_filename(name: &str) -> Option<(SegmentUlid, u64)> {
    let stem = name
        .strip_prefix(DEL_FILENAME_PREFIX)?
        .strip_suffix(DEL_FILENAME_SUFFIX)?;
    if stem.len() != DEL_STEM_LEN || stem.as_bytes()[26] != b'_' {
        return None;
    }
    let ulid_str = &stem[..26];
    let hex_str = &stem[27..];
    let ulid = SegmentUlid::from_str(ulid_str).ok()?;
    if ulid.to_string() != ulid_str {
        return None;
    }
    if !hex_str
        .bytes()
        .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    {
        return None;
    }
    let del_gen = u64::from_str_radix(hex_str, 16).ok()?;
    Some((ulid, del_gen))
}

/// On-disk payload encoding discriminator stored in [`DelHeader::encoding`].
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DelEncoding {
    /// Portable `roaring::RoaringBitmap` of deleted doc IDs (strictly `< 5%` deleted).
    SparseRoaring = 1,
    /// 64B-aligned Little-Endian `u64` words of deleted bits (`>= 5%` deleted).
    DenseBitset64B = 2,
}

impl DelEncoding {
    /// Returns the wire discriminant byte (`1` or `2`).
    #[must_use]
    #[inline]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    /// Parses a wire discriminant byte into a [`DelEncoding`].
    pub fn try_from_u8(raw: u8) -> Result<Self, DelError> {
        match raw {
            1 => Ok(Self::SparseRoaring),
            2 => Ok(Self::DenseBitset64B),
            _ => Err(DelError::UnsupportedEncoding { encoding: raw }),
        }
    }
}

impl fmt::Display for DelEncoding {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SparseRoaring => f.write_str("sparse_roaring"),
            Self::DenseBitset64B => f.write_str("dense_bitset_64b"),
        }
    }
}

/// Selects [`DelEncoding::SparseRoaring`] strictly when `deleted_count * 20 < doc_count` (`< 5%`),
/// otherwise [`DelEncoding::DenseBitset64B`].
#[must_use]
#[inline]
pub const fn select_del_encoding(doc_count: u32, deleted_count: u32) -> DelEncoding {
    if (deleted_count as u64) * DEL_SPARSE_THRESHOLD_DENOM < (doc_count as u64) {
        DelEncoding::SparseRoaring
    } else {
        DelEncoding::DenseBitset64B
    }
}

/// Returns the valid-bit mask for the final `u64` word of a bitset with `len_bits` bits.
#[inline]
const fn tail_word_mask(len_bits: u32) -> u64 {
    let rem = len_bits & 63;
    if rem == 0 {
        u64::MAX
    } else {
        (1u64 << rem) - 1
    }
}

/// Returns the exact payload byte length for [`DelEncoding::DenseBitset64B`].
#[must_use]
pub const fn dense_payload_bytes(doc_count: u32) -> usize {
    let logical_words = words_for_bits(doc_count);
    let aligned_words = logical_words.next_multiple_of(DEL_DENSE_ALIGN_WORDS);
    aligned_words * 8
}

/// 64-byte Little-Endian `.del` file header written at offset `0`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DelHeader {
    /// Magic identifier bytes (`*b"QDEL"`).
    pub magic: [u8; 4],
    /// Wire format version (currently [`DEL_FORMAT_VERSION`] = `1`).
    pub format_version: u16,
    /// Payload encoding discriminant ([`DelEncoding`]).
    pub encoding: u8,
    /// Reserved flags byte (must be `0`).
    pub flags: u8,
    /// 128-bit big-endian owning segment ULID.
    pub segment_ulid: [u8; 16],
    /// Monotonically increasing deletion generation for this segment.
    pub del_gen: u64,
    /// Total document count of the owning `.qseg` segment (`<= i32::MAX`).
    pub doc_count: u32,
    /// Number of deleted documents encoded in the payload (`<= doc_count`).
    pub deleted_count: u32,
    /// Exact byte length of the payload following this header.
    pub payload_len: u64,
    /// Reserved zero bytes for forward compatibility.
    pub reserved: [u8; 12],
    /// Castagnoli CRC32C checksum over bytes `0..60`.
    pub header_crc32: u32,
}

impl DelHeader {
    /// Constructs a validated [`DelHeader`] and computes its Castagnoli `header_crc32`.
    pub fn new(
        segment_ulid: SegmentUlid,
        del_gen: u64,
        doc_count: u32,
        deleted_count: u32,
        encoding: DelEncoding,
        payload_len: u64,
    ) -> Result<Self, DelError> {
        if doc_count > MAX_QSEG_DOC_COUNT {
            return Err(DelError::DocCountExceedsLimit { doc_count });
        }
        if deleted_count > doc_count {
            return Err(DelError::DeletedCountExceedsDocCount {
                deleted_count,
                doc_count,
            });
        }
        let mut header = Self {
            magic: DEL_MAGIC,
            format_version: DEL_FORMAT_VERSION,
            encoding: encoding.as_u8(),
            flags: 0,
            segment_ulid: segment_ulid.to_bytes(),
            del_gen,
            doc_count,
            deleted_count,
            payload_len,
            reserved: [0u8; 12],
            header_crc32: 0,
        };
        let encoded = header.to_le_bytes();
        header.header_crc32 = crc32c(&encoded[..HEADER_CRC_PREFIX_LEN]);
        Ok(header)
    }

    /// Serializes this header into its exact 64-byte Little-Endian wire representation.
    #[must_use]
    pub fn to_le_bytes(&self) -> [u8; DEL_HEADER_LEN] {
        let mut out = [0u8; DEL_HEADER_LEN];
        out[0..4].copy_from_slice(&self.magic);
        out[4..6].copy_from_slice(&self.format_version.to_le_bytes());
        out[6] = self.encoding;
        out[7] = self.flags;
        out[8..24].copy_from_slice(&self.segment_ulid);
        out[24..32].copy_from_slice(&self.del_gen.to_le_bytes());
        out[32..36].copy_from_slice(&self.doc_count.to_le_bytes());
        out[36..40].copy_from_slice(&self.deleted_count.to_le_bytes());
        out[40..48].copy_from_slice(&self.payload_len.to_le_bytes());
        out[48..60].copy_from_slice(&self.reserved);
        out[60..64].copy_from_slice(&self.header_crc32.to_le_bytes());
        out
    }

    /// Parses and validates a 64-byte Little-Endian [`DelHeader`].
    pub fn decode(bytes: &[u8; DEL_HEADER_LEN]) -> Result<Self, DelError> {
        let magic: [u8; 4] = bytes[0..4].try_into().expect("exact 4-byte magic slice");
        if magic != DEL_MAGIC {
            return Err(DelError::BadMagic { found: magic });
        }

        let format_version = u16::from_le_bytes([bytes[4], bytes[5]]);
        if format_version != DEL_FORMAT_VERSION {
            return Err(DelError::UnsupportedVersion {
                version: format_version,
            });
        }

        let header_crc32 = u32::from_le_bytes([bytes[60], bytes[61], bytes[62], bytes[63]]);
        let actual_crc = crc32c(&bytes[..HEADER_CRC_PREFIX_LEN]);
        if header_crc32 != actual_crc {
            return Err(DelError::HeaderCrcMismatch {
                expected: header_crc32,
                actual: actual_crc,
            });
        }

        let encoding = bytes[6];
        let _ = DelEncoding::try_from_u8(encoding)?;

        let flags = bytes[7];
        if flags != 0 {
            return Err(DelError::NonZeroFlags { flags });
        }

        let reserved: [u8; 12] = bytes[48..60].try_into().expect("exact reserved slice");
        if reserved != [0u8; 12] {
            return Err(DelError::NonZeroReserved);
        }

        let segment_ulid: [u8; 16] = bytes[8..24].try_into().expect("exact ulid slice");
        let del_gen = u64::from_le_bytes(bytes[24..32].try_into().expect("exact del_gen slice"));
        let doc_count = u32::from_le_bytes([bytes[32], bytes[33], bytes[34], bytes[35]]);
        if doc_count > MAX_QSEG_DOC_COUNT {
            return Err(DelError::CorruptDocCount { doc_count });
        }
        let deleted_count = u32::from_le_bytes([bytes[36], bytes[37], bytes[38], bytes[39]]);
        if deleted_count > doc_count {
            return Err(DelError::DeletedCountExceedsDocCount {
                deleted_count,
                doc_count,
            });
        }
        let payload_len =
            u64::from_le_bytes(bytes[40..48].try_into().expect("exact payload_len slice"));

        Ok(Self {
            magic,
            format_version,
            encoding,
            flags,
            segment_ulid,
            del_gen,
            doc_count,
            deleted_count,
            payload_len,
            reserved,
            header_crc32,
        })
    }

    /// Returns the strongly typed owning [`SegmentUlid`].
    #[must_use]
    #[inline]
    pub const fn ulid(&self) -> SegmentUlid {
        SegmentUlid::from_bytes(self.segment_ulid)
    }

    /// Parses [`Self::encoding`] into a [`DelEncoding`].
    pub fn encoding_kind(&self) -> Result<DelEncoding, DelError> {
        DelEncoding::try_from_u8(self.encoding)
    }
}

/// Structured errors returned by `.del` encoding, decoding, validation, and [`LiveDocs`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DelError {
    /// Requested `doc_count` exceeded `i32::MAX`.
    DocCountExceedsLimit {
        /// Invalid document count supplied by the caller.
        doc_count: u32,
    },
    /// Supplied `doc_id` was `>= doc_count`.
    DocIdOutOfRange {
        /// Out-of-bounds document ID.
        doc_id: u32,
        /// Owning segment document count.
        doc_count: u32,
    },
    /// Caller supplied an invalid argument.
    InvalidArgument {
        /// Diagnostic description.
        reason: String,
    },
    /// Checked arithmetic overflowed while computing `.del` layout sizes.
    LayoutOverflow {
        /// Short diagnostic description.
        reason: &'static str,
    },
    /// Input buffer ended before header, payload, or trailing `XXH3-64` completed.
    Truncated {
        /// Expected minimum byte length.
        expected: usize,
        /// Actual byte length available.
        available: usize,
    },
    /// Input buffer contained unexpected bytes past the `XXH3-64` trailer.
    TrailingBytes {
        /// Expected exact total length.
        expected: usize,
        /// Actual byte length available.
        available: usize,
    },
    /// Header magic bytes did not match [`DEL_MAGIC`].
    BadMagic {
        /// Invalid 4-byte magic observed.
        found: [u8; 4],
    },
    /// Header `format_version` is unsupported.
    UnsupportedVersion {
        /// Invalid format version observed.
        version: u16,
    },
    /// Header `encoding` byte is unrecognized.
    UnsupportedEncoding {
        /// Invalid encoding discriminant observed.
        encoding: u8,
    },
    /// Header `flags` byte was non-zero.
    NonZeroFlags {
        /// Invalid flags byte observed.
        flags: u8,
    },
    /// Header reserved bytes `48..60` contained non-zero data.
    NonZeroReserved,
    /// Castagnoli CRC32C over header bytes `0..60` did not match `header_crc32`.
    HeaderCrcMismatch {
        /// Stored CRC32C value.
        expected: u32,
        /// Recomputed CRC32C value.
        actual: u32,
    },
    /// Trailing `XXH3-64` digest did not match bytes `0..EOF - 8`.
    TrailerChecksumMismatch {
        /// Stored `XXH3-64` digest.
        expected: u64,
        /// Recomputed `XXH3-64` digest.
        actual: u64,
    },
    /// Decoded header carried `doc_count > i32::MAX`.
    CorruptDocCount {
        /// Invalid on-disk document count.
        doc_count: u32,
    },
    /// `deleted_count` exceeded `doc_count`.
    DeletedCountExceedsDocCount {
        /// Invalid deleted document count.
        deleted_count: u32,
        /// Owning segment document count.
        doc_count: u32,
    },
    /// Payload length violated the encoding's required format or 64B alignment.
    InvalidPayloadLength {
        /// Expected byte length.
        expected: usize,
        /// Actual payload byte length.
        actual: usize,
    },
    /// Embedded `roaring::RoaringBitmap` payload failed deserialization or had trailing bytes.
    CorruptRoaringPayload {
        /// Diagnostic description.
        reason: String,
    },
    /// Deserialized Roaring bitmap contained a `doc_id >= doc_count`.
    RoaringDocIdOutOfRange {
        /// Offending document ID.
        doc_id: u32,
        /// Owning segment document count.
        doc_count: u32,
    },
    /// Decoded deleted bit/card count disagreed with [`DelHeader::deleted_count`].
    DeletedCountMismatch {
        /// Count recorded in [`DelHeader::deleted_count`].
        expected: u32,
        /// Actual count decoded from the payload.
        actual: u64,
    },
    /// Dense bitset contained non-zero bits at positions `>= doc_count` in the final logical word.
    NonZeroTailBits {
        /// Index of the offending logical word.
        word_idx: usize,
        /// Masked invalid high bits observed.
        dirty_bits: u64,
    },
    /// Dense bitset contained non-zero bytes in trailing 64B alignment padding words.
    NonZeroPaddingWord {
        /// Index of the offending padding word.
        word_idx: usize,
        /// Non-zero word observed.
        value: u64,
    },
    /// Decoded `.del` header disagreed with the expected owning segment metadata.
    MetadataMismatch {
        /// Name of the mismatched metadata field.
        field: &'static str,
        /// Diagnostic detail.
        reason: String,
    },
}

impl fmt::Display for DelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DocCountExceedsLimit { doc_count } => write!(
                f,
                ".del doc_count ({doc_count}) exceeds i32::MAX ({MAX_QSEG_DOC_COUNT})"
            ),
            Self::DocIdOutOfRange { doc_id, doc_count } => {
                write!(
                    f,
                    ".del doc_id {doc_id} out of range for doc_count {doc_count}"
                )
            }
            Self::InvalidArgument { reason } => write!(f, "invalid .del argument: {reason}"),
            Self::LayoutOverflow { reason } => write!(f, ".del layout overflow: {reason}"),
            Self::Truncated {
                expected,
                available,
            } => write!(
                f,
                "truncated .del file: expected {expected} bytes, got {available}"
            ),
            Self::TrailingBytes {
                expected,
                available,
            } => write!(
                f,
                "unexpected trailing bytes in .del file: expected {expected}, got {available}"
            ),
            Self::BadMagic { found } => write!(f, "invalid .del magic {found:02x?}"),
            Self::UnsupportedVersion { version } => {
                write!(f, "unsupported .del format_version {version}")
            }
            Self::UnsupportedEncoding { encoding } => {
                write!(f, "unsupported .del encoding {encoding}")
            }
            Self::NonZeroFlags { flags } => {
                write!(f, "non-zero .del header flags {flags:#04x}")
            }
            Self::NonZeroReserved => f.write_str("non-zero .del header reserved bytes [48..60]"),
            Self::HeaderCrcMismatch { expected, actual } => write!(
                f,
                ".del header CRC32C mismatch: stored {expected:#010x}, computed {actual:#010x}"
            ),
            Self::TrailerChecksumMismatch { expected, actual } => write!(
                f,
                ".del trailer XXH3-64 mismatch: stored {expected:#018x}, computed {actual:#018x}"
            ),
            Self::CorruptDocCount { doc_count } => write!(
                f,
                "corrupt .del header doc_count ({doc_count}) exceeds i32::MAX ({MAX_QSEG_DOC_COUNT})"
            ),
            Self::DeletedCountExceedsDocCount {
                deleted_count,
                doc_count,
            } => write!(
                f,
                ".del deleted_count ({deleted_count}) exceeds doc_count ({doc_count})"
            ),
            Self::InvalidPayloadLength { expected, actual } => write!(
                f,
                "invalid .del payload length: expected {expected} bytes, got {actual}"
            ),
            Self::CorruptRoaringPayload { reason } => {
                write!(f, "corrupt .del roaring payload: {reason}")
            }
            Self::RoaringDocIdOutOfRange { doc_id, doc_count } => write!(
                f,
                ".del roaring bitmap contains doc_id {doc_id} >= doc_count {doc_count}"
            ),
            Self::DeletedCountMismatch { expected, actual } => write!(
                f,
                ".del deleted_count mismatch: header expects {expected}, payload decoded {actual}"
            ),
            Self::NonZeroTailBits {
                word_idx,
                dirty_bits,
            } => write!(
                f,
                ".del dense bitset has non-zero tail bits at word {word_idx}: {dirty_bits:#018x}"
            ),
            Self::NonZeroPaddingWord { word_idx, value } => write!(
                f,
                ".del dense bitset has non-zero padding word at {word_idx}: {value:#018x}"
            ),
            Self::MetadataMismatch { field, reason } => {
                write!(f, ".del metadata mismatch on '{field}': {reason}")
            }
        }
    }
}

impl Error for DelError {}

impl From<DelError> for QuorixError {
    fn from(err: DelError) -> Self {
        match err {
            DelError::DocCountExceedsLimit { .. }
            | DelError::DocIdOutOfRange { .. }
            | DelError::InvalidArgument { .. }
            | DelError::LayoutOverflow { .. } => Self::IllegalArgument {
                reason: err.to_string(),
            },
            other => Self::StorageCorruption {
                reason: other.to_string(),
                caused_by: None,
            },
        }
    }
}

/// Summary returned after durably staging and renaming a `.del` file via [`StorageIo`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DelWriteSummary {
    /// Final committed path (`shard_dir/seg_<ulid>_<del_gen:016x>.del`).
    pub path: PathBuf,
    /// Canonical relative filename (`seg_<ulid>_<del_gen:016x>.del`).
    pub filename: String,
    /// Deletion generation written.
    pub del_gen: u64,
    /// Payload encoding selected (`SparseRoaring` vs `DenseBitset64B`).
    pub encoding: DelEncoding,
    /// Total encoded `.del` file length in bytes.
    pub file_len: u64,
    /// Encoded 64-byte header.
    pub header: DelHeader,
}

/// In-memory live-document bitset backing a single immutable `.qseg` segment.
///
/// Internally stores `live_bits` with `1 = live` and `0 = deleted` so [`Self::live_bitset`] plugs
/// zero-copy directly into [`EffectiveLiveDocs::from_parts`]. On-disk `.del` serialization inverts
/// this polarity so payloads store deleted `doc_id`s (`1 = deleted`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LiveDocs {
    segment_ulid: SegmentUlid,
    doc_count: u32,
    del_gen: u64,
    deleted_count: u32,
    live_bits: FixedBitset,
}

impl LiveDocs {
    /// Creates a [`LiveDocs`] bitset where all `0..doc_count` documents are live (`del_gen = 0`).
    pub fn new_all_live(segment_ulid: SegmentUlid, doc_count: u32) -> Result<Self, DelError> {
        if doc_count > MAX_QSEG_DOC_COUNT {
            return Err(DelError::DocCountExceedsLimit { doc_count });
        }
        Ok(Self {
            segment_ulid,
            doc_count,
            del_gen: 0,
            deleted_count: 0,
            live_bits: FixedBitset::new_all_set(doc_count),
        })
    }

    /// Returns the owning segment's [`SegmentUlid`].
    #[must_use]
    #[inline]
    pub const fn segment_ulid(&self) -> SegmentUlid {
        self.segment_ulid
    }

    /// Returns the total document count of the owning segment.
    #[must_use]
    #[inline]
    pub const fn doc_count(&self) -> u32 {
        self.doc_count
    }

    /// Returns the current deletion generation (`0` when no `.del` file has been assigned).
    #[must_use]
    #[inline]
    pub const fn del_gen(&self) -> u64 {
        self.del_gen
    }

    /// Sets the deletion generation explicitly.
    #[inline]
    pub fn set_del_gen(&mut self, del_gen: u64) {
        self.del_gen = del_gen;
    }

    /// Increments the deletion generation by `1` (checked) and returns the new generation.
    pub fn advance_del_gen(&mut self) -> Result<u64, DelError> {
        let next = self
            .del_gen
            .checked_add(1)
            .ok_or(DelError::LayoutOverflow {
                reason: "del_gen overflowed u64",
            })?;
        self.del_gen = next;
        Ok(next)
    }

    /// Returns the number of deleted documents (`<= doc_count`).
    #[must_use]
    #[inline]
    pub const fn deleted_count(&self) -> u32 {
        self.deleted_count
    }

    /// Returns the number of live (non-deleted) documents (`doc_count - deleted_count`).
    #[must_use]
    #[inline]
    pub const fn live_doc_count(&self) -> u32 {
        self.doc_count - self.deleted_count
    }

    /// Returns `true` if at least one document is deleted.
    #[must_use]
    #[inline]
    pub const fn has_deletions(&self) -> bool {
        self.deleted_count > 0
    }

    /// Returns `true` if `doc_id < doc_count` and the document is currently live.
    #[must_use]
    #[inline]
    pub fn is_live(&self, doc_id: u32) -> bool {
        self.live_bits.contains(doc_id)
    }

    /// Returns `true` if `doc_id < doc_count` and the document has been deleted.
    #[must_use]
    #[inline]
    pub fn is_deleted(&self, doc_id: u32) -> bool {
        doc_id < self.doc_count && !self.live_bits.contains(doc_id)
    }

    /// Marks `doc_id` deleted. Returns `Ok(true)` if newly deleted or `Ok(false)` if already deleted.
    pub fn delete(&mut self, doc_id: u32) -> Result<bool, DelError> {
        if doc_id >= self.doc_count {
            return Err(DelError::DocIdOutOfRange {
                doc_id,
                doc_count: self.doc_count,
            });
        }
        if !self.live_bits.contains(doc_id) {
            return Ok(false);
        }
        self.live_bits.clear(doc_id);
        self.deleted_count += 1;
        Ok(true)
    }

    /// Marks all supplied `doc_id`s deleted, returning how many were newly deleted.
    pub fn delete_many(&mut self, doc_ids: impl IntoIterator<Item = u32>) -> Result<u32, DelError> {
        let mut newly = 0u32;
        for doc_id in doc_ids {
            if self.delete(doc_id)? {
                newly += 1;
            }
        }
        Ok(newly)
    }

    /// Atomically tombstones a parent document and its entire contiguous child block
    /// `[prev_parent + 1 ..= parent_doc]`.
    ///
    /// Returns the number of newly deleted documents in the block. Rejects `parent_doc` values
    /// that are out of range or not marked as parent bits in `parent_bitset`.
    pub fn delete_block(
        &mut self,
        parent_bitset: &ParentBitset<'_>,
        parent_doc: u32,
    ) -> Result<u32, DelError> {
        if parent_doc >= self.doc_count {
            return Err(DelError::DocIdOutOfRange {
                doc_id: parent_doc,
                doc_count: self.doc_count,
            });
        }
        if parent_bitset.len_bits() != self.doc_count {
            return Err(DelError::InvalidArgument {
                reason: format!(
                    "parent_bitset length ({}) does not match LiveDocs doc_count ({})",
                    parent_bitset.len_bits(),
                    self.doc_count
                ),
            });
        }
        let Some(block_range) = parent_bitset.block_range(parent_doc) else {
            return Err(DelError::InvalidArgument {
                reason: format!("doc_id {parent_doc} is not a parent bit in parent_bitset"),
            });
        };
        let mut newly = 0u32;
        for doc_id in block_range {
            if self.live_bits.contains(doc_id) {
                self.live_bits.clear(doc_id);
                self.deleted_count += 1;
                newly += 1;
            }
        }
        Ok(newly)
    }

    /// Resolves the owning parent for `doc_id` (which may be either a child or a parent) and
    /// atomically tombstones the entire contiguous `[prev_parent + 1 ..= parent]` block.
    pub fn delete_parent_and_children(
        &mut self,
        parent_bitset: &ParentBitset<'_>,
        doc_id: u32,
    ) -> Result<u32, DelError> {
        if doc_id >= self.doc_count {
            return Err(DelError::DocIdOutOfRange {
                doc_id,
                doc_count: self.doc_count,
            });
        }
        let Some(parent_doc) = parent_bitset.parent_of(doc_id) else {
            return Err(DelError::InvalidArgument {
                reason: format!("doc_id {doc_id} has no owning parent in parent_bitset"),
            });
        };
        self.delete_block(parent_bitset, parent_doc)
    }

    /// Returns `None` when no deletions exist (enabling [`EffectiveLiveDocs::AllLive`] fast path),
    /// or `Some(SliceBitsetView)` with `1 = live, 0 = deleted` when deletions are active.
    #[must_use]
    #[inline]
    pub fn live_bitset(&self) -> Option<SliceBitsetView<'_>> {
        if self.deleted_count == 0 {
            None
        } else {
            Some(self.live_bits.as_view())
        }
    }

    /// Returns an unconditional [`SliceBitsetView`] over `live_bits` (`1 = live, 0 = deleted`).
    #[must_use]
    #[inline]
    pub fn as_live_bitset_view(&self) -> SliceBitsetView<'_> {
        self.live_bits.as_view()
    }

    /// Combines this tombstone mask with an optional DLS mask into [`EffectiveLiveDocs`].
    #[must_use]
    #[inline]
    pub fn effective_live_docs<'a>(
        &'a self,
        dls: Option<SliceBitsetView<'a>>,
    ) -> EffectiveLiveDocs<'a> {
        EffectiveLiveDocs::from_parts(self.doc_count, self.live_bitset(), dls)
    }

    /// Returns the on-disk [`DelEncoding`] selected for the current delete density.
    #[must_use]
    #[inline]
    pub const fn preferred_encoding(&self) -> DelEncoding {
        select_del_encoding(self.doc_count, self.deleted_count)
    }

    /// Encodes this [`LiveDocs`] into the complete `.del` binary format (`QDEL` + payload + `XXH3-64`).
    pub fn encode_bytes(&self) -> Result<(Vec<u8>, DelHeader), DelError> {
        let encoding = self.preferred_encoding();
        let payload = match encoding {
            DelEncoding::SparseRoaring => self.encode_sparse_roaring()?,
            DelEncoding::DenseBitset64B => self.encode_dense_bitset(),
        };
        let payload_len = payload.len() as u64;
        let header = DelHeader::new(
            self.segment_ulid,
            self.del_gen,
            self.doc_count,
            self.deleted_count,
            encoding,
            payload_len,
        )?;
        let total_len = DEL_HEADER_LEN
            .checked_add(payload.len())
            .and_then(|v| v.checked_add(DEL_TRAILER_LEN))
            .ok_or(DelError::LayoutOverflow {
                reason: ".del total file length overflow",
            })?;

        let mut out = Vec::with_capacity(total_len);
        out.extend_from_slice(&header.to_le_bytes());
        out.extend_from_slice(&payload);
        let trailer_hash = xxh3_64(&out);
        out.extend_from_slice(&trailer_hash.to_le_bytes());
        debug_assert_eq!(out.len(), total_len);
        Ok((out, header))
    }

    fn encode_sparse_roaring(&self) -> Result<Vec<u8>, DelError> {
        let mut bitmap = RoaringBitmap::new();
        let live_words = self.live_bits.as_words();
        if let Some((&last_live, prefix)) = live_words.split_last() {
            for (word_idx, &live_word) in prefix.iter().enumerate() {
                let mut deleted = !live_word;
                let base = (word_idx as u32) * 64;
                while deleted != 0 {
                    let bit = deleted.trailing_zeros();
                    bitmap.insert(base + bit);
                    deleted &= deleted - 1;
                }
            }
            let mask = tail_word_mask(self.doc_count);
            let mut deleted = (!last_live) & mask;
            let base = (prefix.len() as u32) * 64;
            while deleted != 0 {
                let bit = deleted.trailing_zeros();
                bitmap.insert(base + bit);
                deleted &= deleted - 1;
            }
        }
        let mut payload = Vec::with_capacity(bitmap.serialized_size());
        bitmap
            .serialize_into(&mut payload)
            .map_err(|err| DelError::CorruptRoaringPayload {
                reason: format!("failed to serialize RoaringBitmap: {err}"),
            })?;
        Ok(payload)
    }

    fn encode_dense_bitset(&self) -> Vec<u8> {
        let live_words = self.live_bits.as_words();
        let logical_words = live_words.len();
        let aligned_words = logical_words.next_multiple_of(DEL_DENSE_ALIGN_WORDS);
        let mut payload = Vec::with_capacity(aligned_words * 8);

        if let Some((&last_live, prefix)) = live_words.split_last() {
            for &live_word in prefix {
                payload.extend_from_slice(&(!live_word).to_le_bytes());
            }
            let mask = tail_word_mask(self.doc_count);
            let last_deleted = (!last_live) & mask;
            payload.extend_from_slice(&last_deleted.to_le_bytes());
        }
        payload.resize(aligned_words * 8, 0u8);
        payload
    }

    /// Decodes and strictly validates a `.del` byte slice.
    pub fn decode_bytes(bytes: &[u8]) -> Result<(Self, DelHeader), DelError> {
        if bytes.len() < DEL_MIN_FILE_LEN {
            return Err(DelError::Truncated {
                expected: DEL_MIN_FILE_LEN,
                available: bytes.len(),
            });
        }
        let header_arr: &[u8; DEL_HEADER_LEN] = bytes[..DEL_HEADER_LEN]
            .try_into()
            .expect("validated DEL_HEADER_LEN");
        let header = DelHeader::decode(header_arr)?;

        let payload_len =
            usize::try_from(header.payload_len).map_err(|_| DelError::InvalidPayloadLength {
                expected: usize::MAX,
                actual: bytes.len() - DEL_MIN_FILE_LEN,
            })?;
        let body_end = DEL_HEADER_LEN
            .checked_add(payload_len)
            .ok_or(DelError::LayoutOverflow {
                reason: ".del body_end overflow",
            })?;
        let expected_total =
            body_end
                .checked_add(DEL_TRAILER_LEN)
                .ok_or(DelError::LayoutOverflow {
                    reason: ".del expected_total overflow",
                })?;

        if bytes.len() < expected_total {
            return Err(DelError::Truncated {
                expected: expected_total,
                available: bytes.len(),
            });
        }
        if bytes.len() > expected_total {
            return Err(DelError::TrailingBytes {
                expected: expected_total,
                available: bytes.len(),
            });
        }

        let stored_hash = u64::from_le_bytes(
            bytes[body_end..expected_total]
                .try_into()
                .expect("exact 8-byte trailer slice"),
        );
        let actual_hash = xxh3_64(&bytes[..body_end]);
        if stored_hash != actual_hash {
            return Err(DelError::TrailerChecksumMismatch {
                expected: stored_hash,
                actual: actual_hash,
            });
        }

        let payload = &bytes[DEL_HEADER_LEN..body_end];
        let live_bits = match header.encoding_kind()? {
            DelEncoding::SparseRoaring => decode_sparse_roaring(payload, &header)?,
            DelEncoding::DenseBitset64B => decode_dense_bitset(payload, &header)?,
        };

        let live_docs = Self {
            segment_ulid: header.ulid(),
            doc_count: header.doc_count,
            del_gen: header.del_gen,
            deleted_count: header.deleted_count,
            live_bits,
        };
        Ok((live_docs, header))
    }

    /// Decodes a `.del` byte slice and checks it matches the expected owning segment metadata.
    pub fn decode_bytes_for_segment(
        bytes: &[u8],
        expected_ulid: SegmentUlid,
        expected_doc_count: u32,
        expected_del_gen: Option<u64>,
    ) -> Result<(Self, DelHeader), DelError> {
        let (live_docs, header) = Self::decode_bytes(bytes)?;
        if header.ulid() != expected_ulid {
            return Err(DelError::MetadataMismatch {
                field: "segment_ulid",
                reason: format!("expected {expected_ulid}, found {}", header.ulid()),
            });
        }
        if header.doc_count != expected_doc_count {
            return Err(DelError::MetadataMismatch {
                field: "doc_count",
                reason: format!("expected {expected_doc_count}, found {}", header.doc_count),
            });
        }
        if let Some(exp_gen) = expected_del_gen
            && header.del_gen != exp_gen
        {
            return Err(DelError::MetadataMismatch {
                field: "del_gen",
                reason: format!("expected {exp_gen}, found {}", header.del_gen),
            });
        }
        Ok((live_docs, header))
    }

    /// Stages this `.del` file to `.del.tmp`, calls `fsync`, atomically renames to `.del`,
    /// and calls `fsync_dir(shard_dir)`.
    pub async fn write_to_storage<S: StorageIo>(
        &self,
        io: &S,
        buf_pool: &Arc<AlignedBufPool>,
        shard_dir: &Path,
    ) -> QuorixResult<DelWriteSummary> {
        let (encoded, header) = self.encode_bytes()?;
        let filename = del_filename(self.segment_ulid, self.del_gen);
        let tmp_name = del_temp_filename(self.segment_ulid, self.del_gen);
        let tmp_path = shard_dir.join(tmp_name);
        let final_path = shard_dir.join(&filename);

        let file = io
            .open_buffered(&tmp_path, OpenFlags::create_truncate())
            .await?;
        write_all_buffered(&file, buf_pool, &encoded).await?;
        file.fsync().await?;
        drop(file);

        io.atomic_rename(&tmp_path, &final_path).await?;
        io.fsync_dir(shard_dir).await?;

        Ok(DelWriteSummary {
            path: final_path,
            filename,
            del_gen: self.del_gen,
            encoding: header.encoding_kind()?,
            file_len: encoded.len() as u64,
            header,
        })
    }

    /// Reads and strictly validates a `.del` file from `path` via [`StorageIo`].
    pub async fn read_from_storage<S: StorageIo>(
        io: &S,
        buf_pool: &Arc<AlignedBufPool>,
        path: &Path,
    ) -> QuorixResult<(Self, DelHeader)> {
        let file = io.open_buffered(path, OpenFlags::read_only()).await?;
        let file_len = file.len().await?;
        if file_len > MAX_DEL_FILE_BYTES as u64 {
            return Err(DelError::InvalidPayloadLength {
                expected: MAX_DEL_FILE_BYTES,
                actual: usize::try_from(file_len).unwrap_or(usize::MAX),
            }
            .into());
        }
        let target_len = file_len as usize;
        let mut bytes = vec![0u8; target_len];
        let got = read_exact_at_buffered(&file, buf_pool, 0, &mut bytes).await?;
        if got != target_len {
            return Err(DelError::Truncated {
                expected: target_len,
                available: got,
            }
            .into());
        }
        Self::decode_bytes(&bytes).map_err(Into::into)
    }
}

fn decode_sparse_roaring(payload: &[u8], header: &DelHeader) -> Result<FixedBitset, DelError> {
    let mut cursor = Cursor::new(payload);
    let bitmap = RoaringBitmap::deserialize_from(&mut cursor).map_err(|err| {
        DelError::CorruptRoaringPayload {
            reason: err.to_string(),
        }
    })?;
    if cursor.position() as usize != payload.len() {
        return Err(DelError::CorruptRoaringPayload {
            reason: format!(
                "trailing bytes after RoaringBitmap: consumed {}, payload len {}",
                cursor.position(),
                payload.len()
            ),
        });
    }
    if let Some(max_doc) = bitmap.max()
        && max_doc >= header.doc_count
    {
        return Err(DelError::RoaringDocIdOutOfRange {
            doc_id: max_doc,
            doc_count: header.doc_count,
        });
    }
    let actual_len = bitmap.len();
    if actual_len != u64::from(header.deleted_count) {
        return Err(DelError::DeletedCountMismatch {
            expected: header.deleted_count,
            actual: actual_len,
        });
    }
    let mut live_bits = FixedBitset::new_all_set(header.doc_count);
    for doc_id in bitmap.iter() {
        live_bits.clear(doc_id);
    }
    Ok(live_bits)
}

fn decode_dense_bitset(payload: &[u8], header: &DelHeader) -> Result<FixedBitset, DelError> {
    let logical_words = words_for_bits(header.doc_count);
    let aligned_words = logical_words.next_multiple_of(DEL_DENSE_ALIGN_WORDS);
    let expected_len = aligned_words * 8;
    if payload.len() != expected_len {
        return Err(DelError::InvalidPayloadLength {
            expected: expected_len,
            actual: payload.len(),
        });
    }

    let mut live_words = Vec::with_capacity(logical_words);
    let mut popcount = 0u64;
    let mask = tail_word_mask(header.doc_count);

    for word_idx in 0..aligned_words {
        let start = word_idx * 8;
        let word = u64::from_le_bytes(
            payload[start..start + 8]
                .try_into()
                .expect("validated dense payload bounds"),
        );
        if word_idx < logical_words {
            if word_idx + 1 == logical_words {
                let dirty_bits = word & !mask;
                if dirty_bits != 0 {
                    return Err(DelError::NonZeroTailBits {
                        word_idx,
                        dirty_bits,
                    });
                }
                popcount += u64::from(word.count_ones());
                live_words.push((!word) & mask);
            } else {
                popcount += u64::from(word.count_ones());
                live_words.push(!word);
            }
        } else if word != 0 {
            return Err(DelError::NonZeroPaddingWord {
                word_idx,
                value: word,
            });
        }
    }

    if popcount != u64::from(header.deleted_count) {
        return Err(DelError::DeletedCountMismatch {
            expected: header.deleted_count,
            actual: popcount,
        });
    }

    FixedBitset::from_words(live_words, header.doc_count).map_err(|err| DelError::InvalidArgument {
        reason: err.to_string(),
    })
}

async fn write_all_buffered<F: RandomReadWrite>(
    file: &F,
    buf_pool: &Arc<AlignedBufPool>,
    data: &[u8],
) -> QuorixResult<()> {
    if data.is_empty() {
        return Ok(());
    }
    let chunk_cap = data.len().clamp(4096, DEL_IO_CHUNK_MAX_BYTES);
    let mut buf = buf_pool.acquire(chunk_cap);
    let mut offset = 0usize;

    while offset < data.len() {
        let take = (data.len() - offset).min(buf.cap());
        buf.copy_from_slice(&data[offset..offset + take]);
        let (res, returned) = file.write_at(offset as u64, buf, SyncMode::None).await;
        buf = returned;
        let written = res?;
        if written == 0 {
            return Err(QuorixError::Io {
                reason: format!(
                    "zero-byte .del write at offset {offset} (remaining {} bytes)",
                    data.len() - offset
                ),
                caused_by: None,
            });
        }
        if written > take {
            return Err(QuorixError::Io {
                reason: format!(
                    "invalid .del write length {written} (attempted {take} bytes) at offset {offset}"
                ),
                caused_by: None,
            });
        }
        offset += written;
    }

    Ok(())
}

async fn read_exact_at_buffered<F: RandomReadWrite>(
    file: &F,
    buf_pool: &Arc<AlignedBufPool>,
    offset: u64,
    dst: &mut [u8],
) -> QuorixResult<usize> {
    if dst.is_empty() {
        return Ok(0);
    }
    let chunk_cap = dst.len().clamp(4096, DEL_IO_CHUNK_MAX_BYTES);
    let mut buf = buf_pool.acquire(chunk_cap);
    let mut read_total = 0usize;

    while read_total < dst.len() {
        let remaining = dst.len() - read_total;
        let want = remaining.min(buf.cap());
        buf.clear();
        let (res, returned) = file.read_at(offset + read_total as u64, want, buf).await;
        buf = returned;
        let got = res?;
        if got == 0 {
            break;
        }
        if got > want || got > buf.len() {
            return Err(QuorixError::Io {
                reason: format!(
                    "invalid .del read length {got} (requested {want}, buf.len() {})",
                    buf.len()
                ),
                caused_by: None,
            });
        }
        dst[read_total..read_total + got].copy_from_slice(&buf.as_slice()[..got]);
        read_total += got;
    }

    Ok(read_total)
}
