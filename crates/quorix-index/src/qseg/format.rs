//! On-disk `.qseg` v1.2 binary header, trailer, section kinds, filenames, and error types
//!.
//!
//! All multi-byte integer fields are strictly Little-Endian. Encoding and decoding use explicit
//! byte array conversions with zero `unsafe` code.

use std::error::Error;
use std::fmt;
use std::mem::{align_of, offset_of, size_of};
use std::str::FromStr;

use quorix_common::{QuorixError, SegmentUlid};
use quorix_storage::{PAGE_SIZE, QSEG_MIN_FILE_LEN, crc32c};

pub use quorix_storage::{
    MAX_QSEG_FOOTER_LEN, QSEG_FORMAT_VERSION, QSEG_HEADER_LEN, QSEG_MAGIC, QSEG_TRAILER_LEN,
    QSEG_TRAILER_MAGIC,
};

/// Byte alignment required for every `.qseg` section start offset and total file length (`4 KiB`).
pub const QSEG_SECTION_ALIGN: usize = 4096;

/// Byte alignment required for the `.qseg` `FooterMeta` start offset and trailer start (`64 B`).
pub const QSEG_FOOTER_ALIGN: usize = 64;

/// Minimum valid `.qseg` bundle file length (`8192 B`: 4KB header page + 4KB footer/trailer page).
pub const QSEG_MIN_BUNDLE_LEN: u64 = 2 * (QSEG_SECTION_ALIGN as u64);

/// Maximum document count representable in a single `.qseg` segment (`i32::MAX`).
pub const MAX_QSEG_DOC_COUNT: u32 = i32::MAX as u32;

/// Canonical filename prefix for immutable segment bundles (`seg_<ulid>.qseg`).
pub const QSEG_FILENAME_PREFIX: &str = "seg_";

/// Canonical filename suffix for immutable segment bundles (`seg_<ulid>.qseg`).
pub const QSEG_FILENAME_SUFFIX: &str = ".qseg";

/// Codec flag value indicating no compression or index sort flags are set.
pub const CODEC_FLAG_NONE: u16 = 0;

/// Codec flag indicating LZ4 compression is enabled (`1 << 0`).
pub const CODEC_FLAG_LZ4: u16 = 1 << 0;

/// Codec flag indicating Zstd compression is enabled (`1 << 1`).
pub const CODEC_FLAG_ZSTD: u16 = 1 << 1;

/// Codec flag indicating the segment documents are pre-sorted (`1 << 2`).
pub const CODEC_FLAG_SORTED: u16 = 1 << 2;

/// Bitmask covering all defined `.qseg` v1.2 `codec_flags`.
pub const KNOWN_CODEC_FLAGS_MASK: u16 = CODEC_FLAG_LZ4 | CODEC_FLAG_ZSTD | CODEC_FLAG_SORTED;

/// Byte length of the unhashed-digest prefix of [`SegmentTrailer`] (`[0..48]`).
pub(crate) const TRAILER_HASH_PREFIX_LEN: usize = 48;

/// Byte length of the trailing `file_xxh3_128` digest excluded from its own hash (`[48..64]`).
pub(crate) const TRAILER_FILE_HASH_LEN: usize = 16;

const _: () = {
    assert!(QSEG_SECTION_ALIGN == PAGE_SIZE);
    assert!(QSEG_HEADER_LEN == 64);
    assert!(QSEG_TRAILER_LEN == 64);
    assert!(QSEG_MIN_BUNDLE_LEN >= QSEG_MIN_FILE_LEN);
    assert!(QSEG_MIN_BUNDLE_LEN.is_multiple_of(QSEG_SECTION_ALIGN as u64));

    assert!(size_of::<SegmentHeader>() == QSEG_HEADER_LEN);
    assert!(align_of::<SegmentHeader>() <= 8);
    assert!(offset_of!(SegmentHeader, magic) == 0);
    assert!(offset_of!(SegmentHeader, format_version) == 12);
    assert!(offset_of!(SegmentHeader, codec_flags) == 14);
    assert!(offset_of!(SegmentHeader, segment_ulid) == 16);
    assert!(offset_of!(SegmentHeader, doc_count) == 32);
    assert!(offset_of!(SegmentHeader, section_count) == 36);
    assert!(offset_of!(SegmentHeader, reserved) == 38);
    assert!(offset_of!(SegmentHeader, header_crc32) == 60);

    assert!(size_of::<SegmentTrailer>() == QSEG_TRAILER_LEN);
    assert!(offset_of!(SegmentTrailer, footer_offset) == 0);
    assert!(offset_of!(SegmentTrailer, footer_len) == 8);
    assert!(offset_of!(SegmentTrailer, magic_end) == 12);
    assert!(offset_of!(SegmentTrailer, footer_xxh3_64) == 16);
    assert!(offset_of!(SegmentTrailer, reserved) == 24);
    assert!(offset_of!(SegmentTrailer, file_xxh3_128) == 48);
    assert!(offset_of!(SegmentTrailer, file_xxh3_128).is_multiple_of(16));
};

/// 64-byte Little-Endian `.qseg` file header written at offset `0`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SegmentHeader {
    /// Magic identifier bytes (`*b"QUORIX_SEG\x00\x01"`).
    pub magic: [u8; 12],
    /// Format version (currently [`QSEG_FORMAT_VERSION`] = `1`).
    pub format_version: u16,
    /// Bitfield of `CODEC_FLAG_*` flags describing segment compression and sort state.
    pub codec_flags: u16,
    /// 128-bit big-endian segment ULID.
    pub segment_ulid: [u8; 16],
    /// Total document count stored in the segment (strictly `<= i32::MAX`).
    pub doc_count: u32,
    /// Number of section entries stored in the segment footer.
    pub section_count: u16,
    /// Reserved zero bytes for forward compatibility.
    pub reserved: [u8; 22],
    /// Castagnoli CRC32C checksum over header bytes `0..60`.
    pub header_crc32: u32,
}

impl SegmentHeader {
    /// Constructs a validated [`SegmentHeader`] and computes its Castagnoli `header_crc32`.
    pub fn new(
        segment_ulid: SegmentUlid,
        doc_count: u32,
        section_count: u16,
        codec_flags: u16,
    ) -> Result<Self, QsegError> {
        if doc_count > MAX_QSEG_DOC_COUNT {
            return Err(QsegError::DocCountExceedsLimit { doc_count });
        }
        let mut header = Self {
            magic: QSEG_MAGIC,
            format_version: QSEG_FORMAT_VERSION,
            codec_flags,
            segment_ulid: segment_ulid.to_bytes(),
            doc_count,
            section_count,
            reserved: [0u8; 22],
            header_crc32: 0,
        };
        let bytes = header.to_le_bytes();
        header.header_crc32 = crc32c(&bytes[0..60]);
        Ok(header)
    }

    /// Serializes this header into its exact 64-byte Little-Endian wire representation.
    #[must_use]
    pub fn to_le_bytes(&self) -> [u8; QSEG_HEADER_LEN] {
        let mut out = [0u8; QSEG_HEADER_LEN];
        out[0..12].copy_from_slice(&self.magic);
        out[12..14].copy_from_slice(&self.format_version.to_le_bytes());
        out[14..16].copy_from_slice(&self.codec_flags.to_le_bytes());
        out[16..32].copy_from_slice(&self.segment_ulid);
        out[32..36].copy_from_slice(&self.doc_count.to_le_bytes());
        out[36..38].copy_from_slice(&self.section_count.to_le_bytes());
        out[38..60].copy_from_slice(&self.reserved);
        out[60..64].copy_from_slice(&self.header_crc32.to_le_bytes());
        out
    }

    /// Parses and validates a 64-byte Little-Endian `.qseg` header.
    pub fn decode(bytes: &[u8; QSEG_HEADER_LEN]) -> Result<Self, QsegError> {
        let magic: [u8; 12] = bytes[0..12].try_into().expect("exact 12-byte magic slice");
        if magic != QSEG_MAGIC {
            return Err(QsegError::BadHeaderMagic { found: magic });
        }

        let format_version =
            u16::from_le_bytes(bytes[12..14].try_into().expect("exact version slice"));
        if format_version != QSEG_FORMAT_VERSION {
            return Err(QsegError::UnsupportedFormatVersion {
                version: format_version,
            });
        }

        let header_crc32 = u32::from_le_bytes(bytes[60..64].try_into().expect("exact crc slice"));
        let actual_crc = crc32c(&bytes[0..60]);
        if header_crc32 != actual_crc {
            return Err(QsegError::HeaderCrcMismatch {
                expected: header_crc32,
                actual: actual_crc,
            });
        }

        let reserved: [u8; 22] = bytes[38..60].try_into().expect("exact reserved slice");
        if reserved != [0u8; 22] {
            return Err(QsegError::NonZeroHeaderReserved);
        }

        let doc_count =
            u32::from_le_bytes(bytes[32..36].try_into().expect("exact doc_count slice"));
        if doc_count > MAX_QSEG_DOC_COUNT {
            return Err(QsegError::CorruptHeaderDocCount { doc_count });
        }

        let codec_flags =
            u16::from_le_bytes(bytes[14..16].try_into().expect("exact codec_flags slice"));
        let segment_ulid: [u8; 16] = bytes[16..32].try_into().expect("exact ulid slice");
        let section_count =
            u16::from_le_bytes(bytes[36..38].try_into().expect("exact section_count slice"));

        Ok(Self {
            magic,
            format_version,
            codec_flags,
            segment_ulid,
            doc_count,
            section_count,
            reserved,
            header_crc32,
        })
    }

    /// Parses and validates a `.qseg` header from a byte slice that must be exactly 64 bytes.
    pub fn decode_slice(bytes: &[u8]) -> Result<Self, QsegError> {
        let arr: &[u8; QSEG_HEADER_LEN] =
            bytes.try_into().map_err(|_| QsegError::InvalidFileSize {
                actual_len: bytes.len() as u64,
            })?;
        Self::decode(arr)
    }

    /// Returns the strongly typed [`SegmentUlid`] stored in this header.
    #[must_use]
    pub const fn ulid(&self) -> SegmentUlid {
        SegmentUlid::from_bytes(self.segment_ulid)
    }

    /// Returns `true` if [`CODEC_FLAG_LZ4`] is set.
    #[must_use]
    pub const fn has_lz4(&self) -> bool {
        (self.codec_flags & CODEC_FLAG_LZ4) != 0
    }

    /// Returns `true` if [`CODEC_FLAG_ZSTD`] is set.
    #[must_use]
    pub const fn has_zstd(&self) -> bool {
        (self.codec_flags & CODEC_FLAG_ZSTD) != 0
    }

    /// Returns `true` if [`CODEC_FLAG_SORTED`] is set.
    #[must_use]
    pub const fn is_sorted(&self) -> bool {
        (self.codec_flags & CODEC_FLAG_SORTED) != 0
    }
}

/// 64-byte Little-Endian `.qseg` file trailer written at offset `EOF - 64`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SegmentTrailer {
    /// Byte offset where the encoded `SegmentFooterProto` begins (64B-aligned).
    pub footer_offset: u64,
    /// Unpadded byte length of the encoded `SegmentFooterProto`.
    pub footer_len: u32,
    /// End magic bytes (`*b"QEND"`).
    pub magic_end: [u8; 4],
    /// `XXH3-64` digest over `footer_offset..footer_offset + footer_len`.
    pub footer_xxh3_64: u64,
    /// Reserved zero bytes for forward compatibility.
    pub reserved: [u8; 24],
    /// `XXH3-128` digest over `0..EOF - 16` (16-byte aligned within the trailer).
    pub file_xxh3_128: u128,
}

impl SegmentTrailer {
    /// Constructs a new [`SegmentTrailer`] with canonical magic and zeroed reserved bytes.
    #[must_use]
    pub const fn new(
        footer_offset: u64,
        footer_len: u32,
        footer_xxh3_64: u64,
        file_xxh3_128: u128,
    ) -> Self {
        Self {
            footer_offset,
            footer_len,
            magic_end: QSEG_TRAILER_MAGIC,
            footer_xxh3_64,
            reserved: [0u8; 24],
            file_xxh3_128,
        }
    }

    /// Serializes trailer bytes `0..48` used as the final hashed prefix before `file_xxh3_128`.
    #[must_use]
    pub fn prefix_le_bytes(
        footer_offset: u64,
        footer_len: u32,
        footer_xxh3_64: u64,
    ) -> [u8; TRAILER_HASH_PREFIX_LEN] {
        let mut out = [0u8; TRAILER_HASH_PREFIX_LEN];
        out[0..8].copy_from_slice(&footer_offset.to_le_bytes());
        out[8..12].copy_from_slice(&footer_len.to_le_bytes());
        out[12..16].copy_from_slice(&QSEG_TRAILER_MAGIC);
        out[16..24].copy_from_slice(&footer_xxh3_64.to_le_bytes());
        // Bytes 24..48 remain zeroed.
        out
    }

    /// Serializes this trailer into its exact 64-byte Little-Endian wire representation.
    #[must_use]
    pub fn to_le_bytes(&self) -> [u8; QSEG_TRAILER_LEN] {
        let mut out = [0u8; QSEG_TRAILER_LEN];
        out[0..8].copy_from_slice(&self.footer_offset.to_le_bytes());
        out[8..12].copy_from_slice(&self.footer_len.to_le_bytes());
        out[12..16].copy_from_slice(&self.magic_end);
        out[16..24].copy_from_slice(&self.footer_xxh3_64.to_le_bytes());
        out[24..48].copy_from_slice(&self.reserved);
        out[48..64].copy_from_slice(&self.file_xxh3_128.to_le_bytes());
        out
    }

    /// Parses and validates a 64-byte Little-Endian `.qseg` trailer.
    pub fn decode(bytes: &[u8; QSEG_TRAILER_LEN]) -> Result<Self, QsegError> {
        let magic_end: [u8; 4] = bytes[12..16].try_into().expect("exact magic_end slice");
        if magic_end != QSEG_TRAILER_MAGIC {
            return Err(QsegError::BadTrailerMagic { found: magic_end });
        }

        let reserved: [u8; 24] = bytes[24..48].try_into().expect("exact reserved slice");
        if reserved != [0u8; 24] {
            return Err(QsegError::NonZeroTrailerReserved);
        }

        let footer_offset =
            u64::from_le_bytes(bytes[0..8].try_into().expect("exact footer_offset slice"));
        let footer_len =
            u32::from_le_bytes(bytes[8..12].try_into().expect("exact footer_len slice"));
        let footer_xxh3_64 = u64::from_le_bytes(
            bytes[16..24]
                .try_into()
                .expect("exact footer_xxh3_64 slice"),
        );
        let file_xxh3_128 =
            u128::from_le_bytes(bytes[48..64].try_into().expect("exact file_xxh3_128 slice"));

        Ok(Self {
            footer_offset,
            footer_len,
            magic_end,
            footer_xxh3_64,
            reserved,
            file_xxh3_128,
        })
    }

    /// Parses and validates a `.qseg` trailer from a byte slice that must be exactly 64 bytes.
    pub fn decode_slice(bytes: &[u8]) -> Result<Self, QsegError> {
        let arr: &[u8; QSEG_TRAILER_LEN] =
            bytes.try_into().map_err(|_| QsegError::InvalidFileSize {
                actual_len: bytes.len() as u64,
            })?;
        Self::decode(arr)
    }
}

/// Canonical `.qseg` v1.2 section identifiers.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SectionKind {
    /// Section 0: Protobuf field schema and flags (`FIELD_INFOS`).
    FieldInfos = 0,
    /// Section 1: Term dictionary FST and BlockTree prefix blocks (`TERM_DICT_FST`).
    TermDictFst = 1,
    /// Section 2: SIMD-BP128 postings and sparse weights (`POSTINGS`).
    Postings = 2,
    /// Section 3: Term positions and UTF-16 highlight offsets (`POSITIONS_OFFSETS`).
    PositionsOffsets = 3,
    /// Section 4: 64B-aligned columnar doc values (`DOC_VALUES`).
    DocValues = 4,
    /// Section 5: Multi-dimensional BKD point trees (`BKD_POINTS`).
    BkdPoints = 5,
    /// Section 6: In-memory HNSW/RaBitQ vector structures (`VECTORS`).
    Vectors = 6,
    /// Section 7: Codec-tagged compressed stored fields and `_source` (`STORED_FIELDS`).
    StoredFields = 7,
    /// Section 8: 1-byte Lucene SmallFloat field norms (`NORMS`).
    Norms = 8,
    /// Section 9: Nested block-join parent bitsets and ordinals (`BLOCK_JOIN_META`).
    BlockJoinMeta = 9,
    /// Section 10: SIMD Split-Block Bloom filter and `_id` lookup table (`ID_PRIMARY_INDEX`).
    IdPrimaryIndex = 10,
    /// Section 11: Star-tree nodes and pre-aggregated doc values (`STAR_TREE`).
    StarTree = 11,
}

impl SectionKind {
    /// Total number of defined `.qseg` v1.2 section kinds.
    pub const COUNT: usize = 12;

    /// Ordered array containing every defined [`SectionKind`].
    pub const ALL: [Self; Self::COUNT] = [
        Self::FieldInfos,
        Self::TermDictFst,
        Self::Postings,
        Self::PositionsOffsets,
        Self::DocValues,
        Self::BkdPoints,
        Self::Vectors,
        Self::StoredFields,
        Self::Norms,
        Self::BlockJoinMeta,
        Self::IdPrimaryIndex,
        Self::StarTree,
    ];

    /// Returns the numeric discriminant.
    #[must_use]
    pub const fn as_u32(self) -> u32 {
        self as u32
    }

    /// Converts a raw numeric discriminant into a [`SectionKind`], returning `None` if unknown.
    #[must_use]
    pub const fn from_u32(raw: u32) -> Option<Self> {
        match raw {
            0 => Some(Self::FieldInfos),
            1 => Some(Self::TermDictFst),
            2 => Some(Self::Postings),
            3 => Some(Self::PositionsOffsets),
            4 => Some(Self::DocValues),
            5 => Some(Self::BkdPoints),
            6 => Some(Self::Vectors),
            7 => Some(Self::StoredFields),
            8 => Some(Self::Norms),
            9 => Some(Self::BlockJoinMeta),
            10 => Some(Self::IdPrimaryIndex),
            11 => Some(Self::StarTree),
            _ => None,
        }
    }

    /// Returns the canonical uppercase section name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::FieldInfos => "FIELD_INFOS",
            Self::TermDictFst => "TERM_DICT_FST",
            Self::Postings => "POSTINGS",
            Self::PositionsOffsets => "POSITIONS_OFFSETS",
            Self::DocValues => "DOC_VALUES",
            Self::BkdPoints => "BKD_POINTS",
            Self::Vectors => "VECTORS",
            Self::StoredFields => "STORED_FIELDS",
            Self::Norms => "NORMS",
            Self::BlockJoinMeta => "BLOCK_JOIN_META",
            Self::IdPrimaryIndex => "ID_PRIMARY_INDEX",
            Self::StarTree => "STAR_TREE",
        }
    }
}

impl fmt::Display for SectionKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

impl From<SectionKind> for u32 {
    fn from(kind: SectionKind) -> Self {
        kind.as_u32()
    }
}

impl TryFrom<u32> for SectionKind {
    type Error = QsegError;

    fn try_from(raw: u32) -> Result<Self, Self::Error> {
        Self::from_u32(raw).ok_or(QsegError::UnknownSectionKind { raw })
    }
}

/// Formats the canonical immutable segment bundle filename `seg_<ulid>.qseg`.
#[must_use]
pub fn qseg_filename(ulid: SegmentUlid) -> String {
    format!("{QSEG_FILENAME_PREFIX}{ulid}{QSEG_FILENAME_SUFFIX}")
}

/// Parses a canonical `seg_<ulid>.qseg` filename into its [`SegmentUlid`].
///
/// Enforces strictly canonical uppercase Crockford Base32 encoding matching [`qseg_filename`].
#[must_use]
pub fn parse_qseg_filename(name: &str) -> Option<SegmentUlid> {
    let stem = name
        .strip_prefix(QSEG_FILENAME_PREFIX)?
        .strip_suffix(QSEG_FILENAME_SUFFIX)?;
    let ulid = SegmentUlid::from_str(stem).ok()?;
    (ulid.to_string() == stem).then_some(ulid)
}

/// Structured errors returned by `.qseg` v1.2 format, writer, and reader operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum QsegError {
    /// Requested `doc_count` exceeded `i32::MAX` during segment construction.
    DocCountExceedsLimit {
        /// Invalid document count supplied by the caller.
        doc_count: u32,
    },
    /// Attempted to add more than one section with the same [`SectionKind`].
    DuplicateSection {
        /// Conflicting section kind.
        kind: SectionKind,
    },
    /// Encoded `SegmentFooterProto` exceeded [`MAX_QSEG_FOOTER_LEN`].
    FooterTooLarge {
        /// Encoded footer byte length.
        len: usize,
        /// Maximum permitted footer byte length.
        max_len: u32,
    },
    /// Checked integer arithmetic overflowed while computing `.qseg` layout offsets.
    LayoutOverflow {
        /// Short description of the overflowing calculation.
        reason: &'static str,
    },
    /// Requested section was not present in the opened segment bundle.
    SectionNotFound {
        /// Missing section kind.
        kind: SectionKind,
    },
    /// Caller passed an invalid argument.
    InvalidArgument {
        /// Human-readable diagnostic message.
        reason: String,
    },
    /// Underlying storage I/O error.
    Io {
        /// Diagnostic message returned by the storage backend.
        reason: String,
    },
    /// `.qseg` file length violated minimum size or 4KB alignment.
    InvalidFileSize {
        /// Actual byte length observed.
        actual_len: u64,
    },
    /// Header magic bytes did not match [`QSEG_MAGIC`].
    BadHeaderMagic {
        /// Observed 12-byte magic prefix.
        found: [u8; 12],
    },
    /// Header `format_version` is unsupported.
    UnsupportedFormatVersion {
        /// Observed format version.
        version: u16,
    },
    /// Header CRC32C over bytes `0..60` did not match bytes `60..64`.
    HeaderCrcMismatch {
        /// Stored CRC32C digest.
        expected: u32,
        /// Recomputed CRC32C digest.
        actual: u32,
    },
    /// Header reserved bytes `38..60` contained non-zero data.
    NonZeroHeaderReserved,
    /// Validated header contained `doc_count > i32::MAX`.
    CorruptHeaderDocCount {
        /// Invalid on-disk document count.
        doc_count: u32,
    },
    /// Trailer `magic_end` bytes did not match [`QSEG_TRAILER_MAGIC`].
    BadTrailerMagic {
        /// Observed 4-byte trailer magic.
        found: [u8; 4],
    },
    /// Trailer reserved bytes `24..48` contained non-zero data.
    NonZeroTrailerReserved,
    /// Trailer footer offset/length violated alignment or file boundaries.
    InvalidFooterBounds {
        /// Recorded footer start offset.
        footer_offset: u64,
        /// Recorded footer byte length.
        footer_len: u32,
        /// Total `.qseg` file length.
        file_len: u64,
    },
    /// Trailer `footer_xxh3_64` did not match the footer payload bytes.
    FooterChecksumMismatch {
        /// Stored `XXH3-64` digest.
        expected: u64,
        /// Recomputed `XXH3-64` digest.
        actual: u64,
    },
    /// `prost` failed to decode a `.qseg` Protobuf payload.
    ProtobufDecode {
        /// Logical payload being decoded (e.g., `"segment_footer"` or `"field_infos"`).
        context: &'static str,
        /// Decoder error description.
        reason: String,
    },
    /// Header `section_count` disagreed with `footer.sections.len()`.
    SectionCountMismatch {
        /// Count recorded in [`SegmentHeader`].
        header_count: u16,
        /// Count decoded from [`crate::qseg::SegmentFooterProto`].
        footer_count: usize,
    },
    /// Header and footer disagreed on an invariant metadata field.
    HeaderFooterMetadataMismatch {
        /// Name of the mismatched field.
        field: &'static str,
    },
    /// Footer contained an unrecognized [`SectionKind`] discriminant.
    UnknownSectionKind {
        /// Raw numeric discriminant from disk.
        raw: u32,
    },
    /// Footer listed the same [`SectionKind`] more than once.
    DuplicateFooterSection {
        /// Repeated section kind.
        kind: SectionKind,
    },
    /// Footer section span violated 4KB alignment or `4096..footer_offset` bounds.
    InvalidSectionBounds {
        /// Offending section kind.
        kind: SectionKind,
        /// Recorded section start offset.
        offset: u64,
        /// Recorded section byte length.
        len: u64,
        /// Start offset of the footer.
        footer_offset: u64,
    },
    /// Two sections listed in the footer overlapped in byte range.
    OverlappingSections {
        /// Preceding section kind.
        prev_kind: SectionKind,
        /// Exclusive end byte offset of the preceding section.
        prev_end: u64,
        /// Following section kind.
        next_kind: SectionKind,
        /// Start byte offset of the following section.
        next_offset: u64,
    },
    /// Section payload digest did not match `SectionEntry.xxh3_64`.
    SectionChecksumMismatch {
        /// Corrupted section kind.
        kind: SectionKind,
        /// Stored `XXH3-64` digest.
        expected: u64,
        /// Recomputed `XXH3-64` digest.
        actual: u64,
    },
    /// Full-file `XXH3-128` digest over `0..EOF - 16` did not match the trailer.
    FileChecksumMismatch {
        /// Stored `XXH3-128` digest in trailer bytes `48..64`.
        expected: u128,
        /// Recomputed `XXH3-128` digest over `0..EOF - 16`.
        actual: u128,
    },
}

impl QsegError {
    pub(crate) fn from_io_error(err: QuorixError) -> Self {
        match err {
            QuorixError::Io { reason, .. } => Self::Io { reason },
            other => Self::Io {
                reason: other.to_string(),
            },
        }
    }
}

impl fmt::Display for QsegError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DocCountExceedsLimit { doc_count } => write!(
                f,
                ".qseg doc_count ({doc_count}) exceeds i32::MAX ({MAX_QSEG_DOC_COUNT})"
            ),
            Self::DuplicateSection { kind } => {
                write!(f, "duplicate .qseg section '{kind}' supplied to writer")
            }
            Self::FooterTooLarge { len, max_len } => write!(
                f,
                ".qseg footer length ({len} bytes) exceeds maximum ({max_len} bytes)"
            ),
            Self::LayoutOverflow { reason } => write!(f, ".qseg layout overflow: {reason}"),
            Self::SectionNotFound { kind } => {
                write!(f, ".qseg section '{kind}' is not present in bundle")
            }
            Self::InvalidArgument { reason } => write!(f, "invalid .qseg argument: {reason}"),
            Self::Io { reason } => write!(f, ".qseg I/O error: {reason}"),
            Self::InvalidFileSize { actual_len } => write!(
                f,
                "invalid .qseg file size {actual_len}: must be >= {QSEG_MIN_BUNDLE_LEN} and a multiple of {QSEG_SECTION_ALIGN}"
            ),
            Self::BadHeaderMagic { found } => write!(f, "invalid .qseg header magic {found:02x?}"),
            Self::UnsupportedFormatVersion { version } => {
                write!(f, "unsupported .qseg format_version {version}")
            }
            Self::HeaderCrcMismatch { expected, actual } => write!(
                f,
                ".qseg header CRC32C mismatch: stored {expected:#010x}, computed {actual:#010x}"
            ),
            Self::NonZeroHeaderReserved => {
                f.write_str(".qseg header reserved bytes [38..60] must be all zero")
            }
            Self::CorruptHeaderDocCount { doc_count } => write!(
                f,
                "corrupt .qseg header doc_count ({doc_count}) exceeds i32::MAX ({MAX_QSEG_DOC_COUNT})"
            ),
            Self::BadTrailerMagic { found } => {
                write!(f, "invalid .qseg trailer magic {found:02x?}")
            }
            Self::NonZeroTrailerReserved => {
                f.write_str(".qseg trailer reserved bytes [24..48] must be all zero")
            }
            Self::InvalidFooterBounds {
                footer_offset,
                footer_len,
                file_len,
            } => write!(
                f,
                "invalid .qseg footer bounds (offset={footer_offset}, len={footer_len}, file_len={file_len})"
            ),
            Self::FooterChecksumMismatch { expected, actual } => write!(
                f,
                ".qseg footer XXH3-64 mismatch: stored {expected:#018x}, computed {actual:#018x}"
            ),
            Self::ProtobufDecode { context, reason } => {
                write!(f, ".qseg {context} protobuf decode failed: {reason}")
            }
            Self::SectionCountMismatch {
                header_count,
                footer_count,
            } => write!(
                f,
                ".qseg section count mismatch: header={header_count}, footer={footer_count}"
            ),
            Self::HeaderFooterMetadataMismatch { field } => {
                write!(f, ".qseg header and footer disagree on '{field}'")
            }
            Self::UnknownSectionKind { raw } => {
                write!(f, "unknown .qseg section kind discriminant {raw}")
            }
            Self::DuplicateFooterSection { kind } => {
                write!(f, "duplicate .qseg section '{kind}' in footer")
            }
            Self::InvalidSectionBounds {
                kind,
                offset,
                len,
                footer_offset,
            } => write!(
                f,
                "invalid .qseg section '{kind}' bounds (offset={offset}, len={len}, footer_offset={footer_offset})"
            ),
            Self::OverlappingSections {
                prev_kind,
                prev_end,
                next_kind,
                next_offset,
            } => write!(
                f,
                "overlapping .qseg sections: '{prev_kind}' ends at {prev_end}, '{next_kind}' starts at {next_offset}"
            ),
            Self::SectionChecksumMismatch {
                kind,
                expected,
                actual,
            } => write!(
                f,
                ".qseg section '{kind}' XXH3-64 mismatch: stored {expected:#018x}, computed {actual:#018x}"
            ),
            Self::FileChecksumMismatch { expected, actual } => write!(
                f,
                ".qseg file XXH3-128 mismatch: stored {expected:#034x}, computed {actual:#034x}"
            ),
        }
    }
}

impl Error for QsegError {}

impl From<QsegError> for QuorixError {
    fn from(err: QsegError) -> Self {
        match err {
            QsegError::DocCountExceedsLimit { .. }
            | QsegError::DuplicateSection { .. }
            | QsegError::FooterTooLarge { .. }
            | QsegError::LayoutOverflow { .. }
            | QsegError::SectionNotFound { .. }
            | QsegError::InvalidArgument { .. } => Self::IllegalArgument {
                reason: err.to_string(),
            },
            QsegError::Io { reason } => Self::Io {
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

    fn sample_ulid(seed: u8) -> SegmentUlid {
        let mut bytes = [0u8; 16];
        for (i, slot) in bytes.iter_mut().enumerate() {
            *slot = seed.wrapping_add(i as u8);
        }
        SegmentUlid::from_bytes(bytes)
    }

    #[test]
    fn error_size_stays_under_128_bytes() {
        assert!(
            size_of::<QsegError>() < 128,
            "QsegError grew to {} bytes",
            size_of::<QsegError>()
        );
    }

    #[test]
    fn header_round_trip_flags_and_validation_errors() {
        let ulid = sample_ulid(0x10);
        let flags = CODEC_FLAG_LZ4 | CODEC_FLAG_SORTED;
        let hdr = SegmentHeader::new(ulid, 42, 3, flags).expect("valid header");
        assert_eq!(hdr.magic, QSEG_MAGIC);
        assert_eq!(hdr.format_version, QSEG_FORMAT_VERSION);
        assert_eq!(hdr.codec_flags, flags);
        assert_eq!(hdr.ulid(), ulid);
        assert_eq!(hdr.doc_count, 42);
        assert_eq!(hdr.section_count, 3);
        assert_eq!(hdr.reserved, [0u8; 22]);
        assert!(hdr.has_lz4());
        assert!(!hdr.has_zstd());
        assert!(hdr.is_sorted());

        let raw = hdr.to_le_bytes();
        assert_eq!(SegmentHeader::decode(&raw).expect("decode header"), hdr);
        assert_eq!(
            SegmentHeader::decode_slice(&raw).expect("decode slice"),
            hdr
        );
        assert!(matches!(
            SegmentHeader::decode_slice(&raw[..63]),
            Err(QsegError::InvalidFileSize { actual_len: 63 })
        ));

        let mut bad_magic = raw;
        bad_magic[0] ^= 0xFF;
        assert!(matches!(
            SegmentHeader::decode(&bad_magic),
            Err(QsegError::BadHeaderMagic { .. })
        ));

        let mut bad_ver = raw;
        bad_ver[12..14].copy_from_slice(&2u16.to_le_bytes());
        assert!(matches!(
            SegmentHeader::decode(&bad_ver),
            Err(QsegError::UnsupportedFormatVersion { version: 2 })
        ));

        let mut bad_crc = raw;
        bad_crc[32] ^= 0x01;
        assert!(matches!(
            SegmentHeader::decode(&bad_crc),
            Err(QsegError::HeaderCrcMismatch { .. })
        ));

        let mut non_zero_reserved = raw;
        non_zero_reserved[45] = 0xAA;
        let crc = crc32c(&non_zero_reserved[0..60]);
        non_zero_reserved[60..64].copy_from_slice(&crc.to_le_bytes());
        assert_eq!(
            SegmentHeader::decode(&non_zero_reserved),
            Err(QsegError::NonZeroHeaderReserved)
        );

        let mut bad_doc_count = raw;
        let overflow_count = MAX_QSEG_DOC_COUNT + 1;
        bad_doc_count[32..36].copy_from_slice(&overflow_count.to_le_bytes());
        let crc = crc32c(&bad_doc_count[0..60]);
        bad_doc_count[60..64].copy_from_slice(&crc.to_le_bytes());
        assert_eq!(
            SegmentHeader::decode(&bad_doc_count),
            Err(QsegError::CorruptHeaderDocCount {
                doc_count: overflow_count
            })
        );

        assert_eq!(
            SegmentHeader::new(ulid, MAX_QSEG_DOC_COUNT + 1, 0, CODEC_FLAG_NONE),
            Err(QsegError::DocCountExceedsLimit {
                doc_count: MAX_QSEG_DOC_COUNT + 1
            })
        );
        assert!(SegmentHeader::new(ulid, MAX_QSEG_DOC_COUNT, 0, CODEC_FLAG_ZSTD).is_ok());
    }

    #[test]
    fn trailer_round_trip_prefix_and_validation_errors() {
        let trl = SegmentTrailer::new(4096, 128, 0x0123_4567_89AB_CDEF, 0xDEAD_BEEF_CAFE_BABE);
        let raw = trl.to_le_bytes();
        assert_eq!(
            &raw[..TRAILER_HASH_PREFIX_LEN],
            &SegmentTrailer::prefix_le_bytes(4096, 128, 0x0123_4567_89AB_CDEF)
        );
        assert_eq!(SegmentTrailer::decode(&raw).expect("decode trailer"), trl);
        assert_eq!(
            SegmentTrailer::decode_slice(&raw).expect("decode slice"),
            trl
        );
        assert!(matches!(
            SegmentTrailer::decode_slice(&raw[..63]),
            Err(QsegError::InvalidFileSize { actual_len: 63 })
        ));

        let mut bad_magic = raw;
        bad_magic[12] ^= 0x01;
        assert!(matches!(
            SegmentTrailer::decode(&bad_magic),
            Err(QsegError::BadTrailerMagic { .. })
        ));

        let mut non_zero_reserved = raw;
        non_zero_reserved[30] = 0x01;
        assert_eq!(
            SegmentTrailer::decode(&non_zero_reserved),
            Err(QsegError::NonZeroTrailerReserved)
        );
    }

    #[test]
    fn section_kinds_and_canonical_filenames() {
        assert_eq!(SectionKind::ALL.len(), SectionKind::COUNT);
        for (idx, &kind) in SectionKind::ALL.iter().enumerate() {
            let disc = idx as u32;
            assert_eq!(kind.as_u32(), disc);
            assert_eq!(u32::from(kind), disc);
            assert_eq!(SectionKind::from_u32(disc), Some(kind));
            assert_eq!(SectionKind::try_from(disc), Ok(kind));
            assert_eq!(kind.to_string(), kind.name());
        }
        assert_eq!(SectionKind::from_u32(12), None);
        assert_eq!(
            SectionKind::try_from(99),
            Err(QsegError::UnknownSectionKind { raw: 99 })
        );

        let ulid = sample_ulid(0x01);
        let name = qseg_filename(ulid);
        assert!(name.starts_with("seg_"));
        assert!(name.ends_with(".qseg"));
        assert_eq!(parse_qseg_filename(&name), Some(ulid));

        // Lowercase / non-canonical Crockford aliases must be rejected.
        assert_eq!(parse_qseg_filename(&name.to_ascii_lowercase()), None);
        assert_eq!(
            parse_qseg_filename("seg_0000000000000000000000000o.qseg"),
            None
        );
        assert_eq!(parse_qseg_filename("bad_prefix.qseg"), None);
        assert_eq!(parse_qseg_filename("seg_too_short.qseg"), None);
        assert_eq!(parse_qseg_filename(&format!("seg_{ulid}.qseg.tmp")), None);
    }

    #[test]
    fn qseg_error_maps_to_expected_quorix_error_variants() {
        let illegal_cases = [
            QsegError::DocCountExceedsLimit {
                doc_count: MAX_QSEG_DOC_COUNT + 1,
            },
            QsegError::DuplicateSection {
                kind: SectionKind::Postings,
            },
            QsegError::FooterTooLarge {
                len: 100,
                max_len: 50,
            },
            QsegError::LayoutOverflow { reason: "test" },
            QsegError::SectionNotFound {
                kind: SectionKind::Norms,
            },
            QsegError::InvalidArgument {
                reason: "bad".to_owned(),
            },
        ];
        for err in illegal_cases {
            let msg = err.to_string();
            assert!(!msg.is_empty());
            assert!(matches!(
                QuorixError::from(err),
                QuorixError::IllegalArgument { .. }
            ));
        }

        let io_err = QsegError::from_io_error(QuorixError::Io {
            reason: "disk full".to_owned(),
            caused_by: None,
        });
        assert!(matches!(
            QuorixError::from(io_err),
            QuorixError::Io { ref reason, .. } if reason == "disk full"
        ));

        let corrupt_cases = [
            QsegError::InvalidFileSize { actual_len: 100 },
            QsegError::BadHeaderMagic { found: [0; 12] },
            QsegError::UnsupportedFormatVersion { version: 9 },
            QsegError::HeaderCrcMismatch {
                expected: 1,
                actual: 2,
            },
            QsegError::NonZeroHeaderReserved,
            QsegError::CorruptHeaderDocCount {
                doc_count: MAX_QSEG_DOC_COUNT + 1,
            },
            QsegError::BadTrailerMagic { found: [0; 4] },
            QsegError::NonZeroTrailerReserved,
            QsegError::InvalidFooterBounds {
                footer_offset: 0,
                footer_len: 1,
                file_len: 8192,
            },
            QsegError::FooterChecksumMismatch {
                expected: 1,
                actual: 2,
            },
            QsegError::ProtobufDecode {
                context: "footer",
                reason: "eof".to_owned(),
            },
            QsegError::SectionCountMismatch {
                header_count: 1,
                footer_count: 2,
            },
            QsegError::HeaderFooterMetadataMismatch { field: "doc_count" },
            QsegError::UnknownSectionKind { raw: 77 },
            QsegError::DuplicateFooterSection {
                kind: SectionKind::FieldInfos,
            },
            QsegError::InvalidSectionBounds {
                kind: SectionKind::Postings,
                offset: 123,
                len: 4,
                footer_offset: 4096,
            },
            QsegError::OverlappingSections {
                prev_kind: SectionKind::FieldInfos,
                prev_end: 8192,
                next_kind: SectionKind::TermDictFst,
                next_offset: 4096,
            },
            QsegError::SectionChecksumMismatch {
                kind: SectionKind::StoredFields,
                expected: 1,
                actual: 2,
            },
            QsegError::FileChecksumMismatch {
                expected: 1,
                actual: 2,
            },
        ];
        for err in corrupt_cases {
            let msg = err.to_string();
            assert!(!msg.is_empty());
            assert!(matches!(
                QuorixError::from(err),
                QuorixError::StorageCorruption { .. }
            ));
        }
    }
}
