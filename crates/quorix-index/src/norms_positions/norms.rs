//! `.qseg` Section 8 (`NORMS`) v1 writer, zero-copy reader, and `discountOverlaps` helpers
//!.
//!
//! # Binary Layout (Little-Endian, 64B-aligned norm arrays)
//! ```text
//! [0..32]                         NormsHeader (32B, CRC32C over 0..24)
//! [32 .. 32 + field_count * 32]   Sorted NormsFieldEntry table keyed by field_id (32B each)
//! [zero padding -> 64B]           Zero padding ensuring every field offset % 64 == 0
//! [offset .. offset + doc_count]  1-byte Lucene 10 SmallFloat length norms per doc
//! ```
//!
//! Because `.qseg` sections start on 4096-byte page boundaries and every field's `offset` is a
//! multiple of 64 bytes relative to the section start, `NormsReader::norms_slice` yields a
//! zero-copy 64B-aligned `&[u8]` slice directly from `MmapSlice`.

use std::collections::BTreeMap;
use std::error::Error;
use std::fmt;
use std::fs::File;
use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::mem::{align_of, offset_of, size_of};

use quorix_analysis::TokenStream;
use quorix_common::{FieldId, QuorixError};
use quorix_storage::crc32c;
use xxhash_rust::xxh3::xxh3_64;

use crate::dwpt::norms::{BYTE4_TO_INT_LUT, int_to_byte4};
use crate::qseg::{
    MAX_QSEG_DOC_COUNT, QsegError, QsegReader, QsegWriter, SECTION_COPY_BUF_BYTES, SectionFile,
    SectionKind, TempFileGuard,
};

/// Required cache-line alignment in bytes for each field's norm array relative to Section 8 start.
pub const NORMS_ALIGN_BYTES: usize = 64;

/// 4-byte magic identifier at the start of Section 8 (`NORMS`) v1.
pub const NORMS_V1_MAGIC: [u8; 4] = *b"QNRM";

/// Wire format version for Section 8 (`NORMS`) v1.
pub const NORMS_V1_VERSION: u16 = 1;

/// Fixed byte length of [`NormsHeader`] (`32` bytes, 8B-aligned).
pub const NORMS_V1_HEADER_LEN: usize = 32;

/// Fixed byte length of each [`NormsFieldEntry`] record (`32` bytes, 8B-aligned).
pub const NORMS_FIELD_ENTRY_LEN: usize = 32;

/// Byte length of the CRC32C-covered prefix of [`NormsHeader`] (`0..24`).
const HEADER_CRC_PREFIX_LEN: usize = 24;

const _: () = {
    assert!(NORMS_ALIGN_BYTES == 64);
    assert!(NORMS_V1_HEADER_LEN == 32);
    assert!(NORMS_FIELD_ENTRY_LEN == 32);

    assert!(size_of::<NormsHeader>() == NORMS_V1_HEADER_LEN);
    assert!(align_of::<NormsHeader>() == 8);
    assert!(offset_of!(NormsHeader, magic) == 0);
    assert!(offset_of!(NormsHeader, version) == 4);
    assert!(offset_of!(NormsHeader, reserved0) == 6);
    assert!(offset_of!(NormsHeader, doc_count) == 8);
    assert!(offset_of!(NormsHeader, field_count) == 12);
    assert!(offset_of!(NormsHeader, dir_offset) == 16);
    assert!(offset_of!(NormsHeader, header_crc32) == 24);
    assert!(offset_of!(NormsHeader, reserved1) == 28);

    assert!(size_of::<NormsFieldEntry>() == NORMS_FIELD_ENTRY_LEN);
    assert!(align_of::<NormsFieldEntry>() == 8);
    assert!(offset_of!(NormsFieldEntry, field_id) == 0);
    assert!(offset_of!(NormsFieldEntry, reserved) == 4);
    assert!(offset_of!(NormsFieldEntry, offset) == 8);
    assert!(offset_of!(NormsFieldEntry, len) == 16);
    assert!(offset_of!(NormsFieldEntry, reserved2) == 20);
    assert!(offset_of!(NormsFieldEntry, field_xxh3_64) == 24);
};

/// 32-byte Little-Endian Section 8 (`NORMS`) v1 header.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NormsHeader {
    /// Magic bytes ([`NORMS_V1_MAGIC`] = `*b"QNRM"`).
    pub magic: [u8; 4],
    /// Wire format version ([`NORMS_V1_VERSION`] = `1`).
    pub version: u16,
    /// Reserved half-word (must be zero).
    pub reserved0: u16,
    /// Total document count stored in the segment (`<= i32::MAX`).
    pub doc_count: u32,
    /// Number of norm-enabled fields recorded in the sorted directory.
    pub field_count: u32,
    /// Byte offset of the directory relative to Section 8 start (always `32`).
    pub dir_offset: u64,
    /// Castagnoli CRC32C checksum over header bytes `0..24`.
    pub header_crc32: u32,
    /// Reserved trailing word (must be zero).
    pub reserved1: u32,
}

impl NormsHeader {
    /// Constructs a validated [`NormsHeader`] and computes its Castagnoli `header_crc32`.
    pub fn new(doc_count: u32, field_count: u32) -> Result<Self, NormsError> {
        if doc_count > MAX_QSEG_DOC_COUNT {
            return Err(NormsError::DocCountExceedsLimit { doc_count });
        }
        let mut header = Self {
            magic: NORMS_V1_MAGIC,
            version: NORMS_V1_VERSION,
            reserved0: 0,
            doc_count,
            field_count,
            dir_offset: NORMS_V1_HEADER_LEN as u64,
            header_crc32: 0,
            reserved1: 0,
        };
        let encoded = header.to_le_bytes();
        header.header_crc32 = crc32c(&encoded[..HEADER_CRC_PREFIX_LEN]);
        Ok(header)
    }

    /// Serializes this header into its exact 32-byte Little-Endian wire representation.
    #[must_use]
    pub fn to_le_bytes(&self) -> [u8; NORMS_V1_HEADER_LEN] {
        let mut out = [0u8; NORMS_V1_HEADER_LEN];
        out[0..4].copy_from_slice(&self.magic);
        out[4..6].copy_from_slice(&self.version.to_le_bytes());
        out[6..8].copy_from_slice(&self.reserved0.to_le_bytes());
        out[8..12].copy_from_slice(&self.doc_count.to_le_bytes());
        out[12..16].copy_from_slice(&self.field_count.to_le_bytes());
        out[16..24].copy_from_slice(&self.dir_offset.to_le_bytes());
        out[24..28].copy_from_slice(&self.header_crc32.to_le_bytes());
        out[28..32].copy_from_slice(&self.reserved1.to_le_bytes());
        out
    }

    /// Decodes and validates a 32-byte Little-Endian [`NormsHeader`].
    pub fn decode(bytes: &[u8; NORMS_V1_HEADER_LEN]) -> Result<Self, NormsError> {
        let magic = [bytes[0], bytes[1], bytes[2], bytes[3]];
        if magic != NORMS_V1_MAGIC {
            return Err(NormsError::BadMagic { found: magic });
        }

        let version = u16::from_le_bytes([bytes[4], bytes[5]]);
        if version != NORMS_V1_VERSION {
            return Err(NormsError::UnsupportedVersion { version });
        }

        let header_crc32 = u32::from_le_bytes([bytes[24], bytes[25], bytes[26], bytes[27]]);
        let actual_crc = crc32c(&bytes[..HEADER_CRC_PREFIX_LEN]);
        if header_crc32 != actual_crc {
            return Err(NormsError::HeaderCrcMismatch {
                expected: header_crc32,
                actual: actual_crc,
            });
        }

        let reserved0 = u16::from_le_bytes([bytes[6], bytes[7]]);
        if reserved0 != 0 {
            return Err(NormsError::NonZeroReserved {
                field: "reserved0",
                value: u32::from(reserved0),
            });
        }

        let reserved1 = u32::from_le_bytes([bytes[28], bytes[29], bytes[30], bytes[31]]);
        if reserved1 != 0 {
            return Err(NormsError::NonZeroReserved {
                field: "reserved1",
                value: reserved1,
            });
        }

        let doc_count = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
        if doc_count > MAX_QSEG_DOC_COUNT {
            return Err(NormsError::InvalidHeaderBounds {
                reason: format!("doc_count ({doc_count}) exceeds i32::MAX ({MAX_QSEG_DOC_COUNT})"),
            });
        }

        let field_count = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
        let dir_offset = u64::from_le_bytes([
            bytes[16], bytes[17], bytes[18], bytes[19], bytes[20], bytes[21], bytes[22], bytes[23],
        ]);
        if dir_offset != NORMS_V1_HEADER_LEN as u64 {
            return Err(NormsError::InvalidHeaderBounds {
                reason: format!("dir_offset ({dir_offset}) must equal {NORMS_V1_HEADER_LEN}"),
            });
        }

        Ok(Self {
            magic,
            version,
            reserved0,
            doc_count,
            field_count,
            dir_offset,
            header_crc32,
            reserved1,
        })
    }
}

/// 32-byte Little-Endian directory entry describing one field's 64B-aligned norm slice.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NormsFieldEntry {
    /// Numeric field identifier sorted strictly ascending in the directory.
    pub field_id: u32,
    /// Reserved word (must be zero).
    pub reserved: u32,
    /// Byte offset of this field's norm slice relative to Section 8 start (multiple of 64).
    pub offset: u64,
    /// Norm slice byte length (must equal [`NormsHeader::doc_count`]).
    pub len: u32,
    /// Reserved word (must be zero).
    pub reserved2: u32,
    /// `XXH3-64` digest computed over this field's `[u8; doc_count]` norm slice.
    pub field_xxh3_64: u64,
}

impl NormsFieldEntry {
    /// Serializes this entry into its exact 32-byte Little-Endian wire representation.
    #[must_use]
    pub fn to_le_bytes(&self) -> [u8; NORMS_FIELD_ENTRY_LEN] {
        let mut out = [0u8; NORMS_FIELD_ENTRY_LEN];
        out[0..4].copy_from_slice(&self.field_id.to_le_bytes());
        out[4..8].copy_from_slice(&self.reserved.to_le_bytes());
        out[8..16].copy_from_slice(&self.offset.to_le_bytes());
        out[16..20].copy_from_slice(&self.len.to_le_bytes());
        out[20..24].copy_from_slice(&self.reserved2.to_le_bytes());
        out[24..32].copy_from_slice(&self.field_xxh3_64.to_le_bytes());
        out
    }

    /// Decodes a 32-byte Little-Endian [`NormsFieldEntry`] and validates reserved words are zero.
    pub fn decode(bytes: &[u8; NORMS_FIELD_ENTRY_LEN]) -> Result<Self, NormsError> {
        let field_id = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        let reserved = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
        if reserved != 0 {
            return Err(NormsError::NonZeroReserved {
                field: "entry.reserved",
                value: reserved,
            });
        }
        let offset = u64::from_le_bytes([
            bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15],
        ]);
        let len = u32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
        let reserved2 = u32::from_le_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]);
        if reserved2 != 0 {
            return Err(NormsError::NonZeroReserved {
                field: "entry.reserved2",
                value: reserved2,
            });
        }
        let field_xxh3_64 = u64::from_le_bytes([
            bytes[24], bytes[25], bytes[26], bytes[27], bytes[28], bytes[29], bytes[30], bytes[31],
        ]);

        Ok(Self {
            field_id,
            reserved,
            offset,
            len,
            reserved2,
            field_xxh3_64,
        })
    }
}

/// Computes effective document field length from a stream of token position increments.
///
/// When `discount_overlaps` is `true` (OpenSearch / Lucene 10 default), overlapping tokens with
/// `pos_inc == 0` are omitted; position gaps (`pos_inc > 1`) still count as a single token.
/// Accumulation uses `u64` and clamps at `i32::MAX as u32`.
#[must_use]
pub fn compute_effective_length(
    pos_increments: impl IntoIterator<Item = u32>,
    discount_overlaps: bool,
) -> u32 {
    let mut count = 0u64;
    for pos_inc in pos_increments {
        if !discount_overlaps || pos_inc > 0 {
            count = count.saturating_add(1);
        }
    }
    count.min(i32::MAX as u64) as u32
}

/// Computes effective document field length directly from a [`TokenStream`] without allocating.
#[must_use]
pub fn compute_effective_length_from_stream(
    stream: &mut dyn TokenStream,
    discount_overlaps: bool,
) -> u32 {
    let pos_increments = std::iter::from_fn(|| stream.next_token().map(|tok| tok.pos_inc));
    compute_effective_length(pos_increments, discount_overlaps)
}

/// Computes effective length and encodes it as a 1-byte Lucene 10 `SmallFloat.intToByte4` norm.
#[must_use]
pub fn encode_doc_length_norm(
    pos_increments: impl IntoIterator<Item = u32>,
    discount_overlaps: bool,
) -> u8 {
    int_to_byte4(compute_effective_length(pos_increments, discount_overlaps))
}

/// Errors produced by Section 8 (`NORMS`) v1 encoding, opening, or verification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NormsError {
    /// Segment `doc_count` exceeded `i32::MAX`.
    DocCountExceedsLimit {
        /// Offending document count.
        doc_count: u32,
    },
    /// Attempted to add the same `field_id` twice to [`NormsWriter`].
    DuplicateField {
        /// Conflicting field identifier.
        field_id: FieldId,
    },
    /// Supplied norm slice length did not match writer `doc_count`.
    NormsLengthMismatch {
        /// Target field identifier.
        field_id: FieldId,
        /// Expected document count.
        expected: usize,
        /// Actual slice length supplied.
        actual: usize,
    },
    /// Requested `field_id` was not present in the `NORMS` directory.
    FieldNotFound {
        /// Missing field identifier.
        field_id: FieldId,
    },
    /// `.qseg` bundle did not contain Section 8 (`NORMS`).
    MissingNormsSection,
    /// Checked arithmetic overflowed while computing section layout offsets.
    LayoutOverflow {
        /// Diagnostic description.
        reason: &'static str,
    },
    /// Section byte slice was shorter than required.
    SectionTooShort {
        /// Actual slice length in bytes.
        actual_len: usize,
        /// Minimum required length in bytes.
        min_len: usize,
    },
    /// Header magic bytes did not match [`NORMS_V1_MAGIC`].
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
    /// A reserved header or directory entry field contained non-zero bits.
    NonZeroReserved {
        /// Name of the offending field.
        field: &'static str,
        /// Non-zero value observed on disk.
        value: u32,
    },
    /// Header bounds or count invariants were violated.
    InvalidHeaderBounds {
        /// Diagnostic description.
        reason: String,
    },
    /// Directory `field_id` values were not strictly ascending.
    UnsortedDirectory {
        /// Previous `field_id` in directory order.
        prev_field_id: u32,
        /// Offending `field_id`.
        field_id: u32,
    },
    /// Directory field `offset` was not 64-byte aligned relative to Section 8 start.
    UnalignedFieldOffset {
        /// Offending `field_id`.
        field_id: u32,
        /// Unaligned section-relative byte offset.
        offset: u64,
    },
    /// Directory field `len` disagreed with header `doc_count`.
    FieldLengthMismatch {
        /// Offending `field_id`.
        field_id: u32,
        /// Header `doc_count`.
        expected: u32,
        /// Entry `len`.
        actual: u32,
    },
    /// Directory field span overlapped a previous region or extended past section bounds.
    InvalidFieldSpan {
        /// Offending `field_id`.
        field_id: u32,
        /// Entry `offset`.
        offset: u64,
        /// Entry `len`.
        len: u32,
        /// Total Section 8 byte length.
        section_len: usize,
    },
    /// Non-zero byte encountered inside 64B alignment padding gap.
    NonZeroPadding {
        /// Byte offset of the non-zero padding byte.
        offset: usize,
    },
    /// Trailing unreferenced bytes existed after the last field payload.
    TrailingBytes {
        /// Exact expected end offset.
        expected_len: usize,
        /// Actual section byte length.
        actual_len: usize,
    },
    /// Field payload `XXH3-64` digest did not match the directory entry checksum.
    FieldChecksumMismatch {
        /// Corrupted field identifier.
        field_id: FieldId,
        /// Stored `XXH3-64` digest.
        expected: u64,
        /// Recomputed `XXH3-64` digest.
        actual: u64,
    },
}

impl fmt::Display for NormsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DocCountExceedsLimit { doc_count } => write!(
                f,
                "NORMS doc_count ({doc_count}) exceeds i32::MAX ({MAX_QSEG_DOC_COUNT})"
            ),
            Self::DuplicateField { field_id } => {
                write!(f, "duplicate field_id {field_id} in NORMS writer")
            }
            Self::NormsLengthMismatch {
                field_id,
                expected,
                actual,
            } => write!(
                f,
                "NORMS slice length mismatch for field_id {field_id}: expected {expected}, got {actual}"
            ),
            Self::FieldNotFound { field_id } => {
                write!(f, "field_id {field_id} not found in NORMS section")
            }
            Self::MissingNormsSection => f.write_str(".qseg bundle is missing Section 8 (NORMS)"),
            Self::LayoutOverflow { reason } => write!(f, "NORMS layout overflow: {reason}"),
            Self::SectionTooShort {
                actual_len,
                min_len,
            } => write!(
                f,
                "NORMS section too short: {actual_len} bytes (minimum {min_len})"
            ),
            Self::BadMagic { found } => write!(f, "invalid NORMS header magic {found:02x?}"),
            Self::UnsupportedVersion { version } => {
                write!(f, "unsupported NORMS format version {version}")
            }
            Self::HeaderCrcMismatch { expected, actual } => write!(
                f,
                "NORMS header CRC32C mismatch: stored {expected:#010x}, computed {actual:#010x}"
            ),
            Self::NonZeroReserved { field, value } => {
                write!(
                    f,
                    "NORMS reserved field '{field}' must be zero, found {value:#x}"
                )
            }
            Self::InvalidHeaderBounds { reason } => {
                write!(f, "invalid NORMS header bounds: {reason}")
            }
            Self::UnsortedDirectory {
                prev_field_id,
                field_id,
            } => write!(
                f,
                "NORMS directory not strictly sorted: prev_field_id={prev_field_id}, field_id={field_id}"
            ),
            Self::UnalignedFieldOffset { field_id, offset } => write!(
                f,
                "NORMS field_id {field_id} offset ({offset}) is not {NORMS_ALIGN_BYTES}B-aligned"
            ),
            Self::FieldLengthMismatch {
                field_id,
                expected,
                actual,
            } => write!(
                f,
                "NORMS field_id {field_id} length mismatch: expected {expected}, found {actual}"
            ),
            Self::InvalidFieldSpan {
                field_id,
                offset,
                len,
                section_len,
            } => write!(
                f,
                "invalid NORMS span for field_id {field_id}: offset={offset}, len={len}, section_len={section_len}"
            ),
            Self::NonZeroPadding { offset } => {
                write!(
                    f,
                    "non-zero NORMS alignment padding byte at offset {offset}"
                )
            }
            Self::TrailingBytes {
                expected_len,
                actual_len,
            } => write!(
                f,
                "unexpected trailing bytes in NORMS section: expected {expected_len}, found {actual_len}"
            ),
            Self::FieldChecksumMismatch {
                field_id,
                expected,
                actual,
            } => write!(
                f,
                "NORMS XXH3-64 mismatch for field_id {field_id}: stored {expected:#018x}, computed {actual:#018x}"
            ),
        }
    }
}

impl Error for NormsError {}

impl From<NormsError> for QuorixError {
    fn from(err: NormsError) -> Self {
        match err {
            NormsError::DocCountExceedsLimit { .. }
            | NormsError::DuplicateField { .. }
            | NormsError::NormsLengthMismatch { .. }
            | NormsError::FieldNotFound { .. }
            | NormsError::MissingNormsSection
            | NormsError::LayoutOverflow { .. } => Self::IllegalArgument {
                reason: err.to_string(),
            },
            other => Self::StorageCorruption {
                reason: other.to_string(),
                caused_by: None,
            },
        }
    }
}

/// Builder emitting `.qseg` Section 8 (`NORMS`) v1 with 64B-aligned per-field norm arrays.
#[derive(Debug, Clone)]
pub struct NormsWriter {
    doc_count: u32,
    fields: BTreeMap<u32, Vec<u8>>,
}

impl NormsWriter {
    /// Creates a new writer enforcing `doc_count <= i32::MAX`.
    pub fn new(doc_count: u32) -> Result<Self, NormsError> {
        if doc_count > MAX_QSEG_DOC_COUNT {
            return Err(NormsError::DocCountExceedsLimit { doc_count });
        }
        Ok(Self {
            doc_count,
            fields: BTreeMap::new(),
        })
    }

    /// Returns the fixed segment document count configured for this writer.
    #[inline]
    #[must_use]
    pub const fn doc_count(&self) -> u32 {
        self.doc_count
    }

    /// Returns the number of norm-enabled fields added so far.
    #[inline]
    #[must_use]
    pub fn field_count(&self) -> usize {
        self.fields.len()
    }

    /// Returns `true` if no fields have been added yet.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.fields.is_empty()
    }

    /// Registers a pre-encoded 1-byte `SmallFloat` norm slice for `field_id`.
    ///
    /// Rejects duplicate `field_id`s and slices whose length differs from `doc_count`.
    pub fn add_field(
        &mut self,
        field_id: FieldId,
        norms: impl Into<Vec<u8>>,
    ) -> Result<&mut Self, NormsError> {
        let raw_id = field_id.as_u32();
        if self.fields.contains_key(&raw_id) {
            return Err(NormsError::DuplicateField { field_id });
        }
        let norms = norms.into();
        let expected = self.doc_count as usize;
        if norms.len() != expected {
            return Err(NormsError::NormsLengthMismatch {
                field_id,
                expected,
                actual: norms.len(),
            });
        }
        self.fields.insert(raw_id, norms);
        Ok(self)
    }

    /// Encodes `effective_lengths` via Lucene 10 `SmallFloat.intToByte4` and registers `field_id`.
    pub fn add_field_from_lengths(
        &mut self,
        field_id: FieldId,
        effective_lengths: &[u32],
    ) -> Result<&mut Self, NormsError> {
        let expected = self.doc_count as usize;
        if self.fields.contains_key(&field_id.as_u32()) {
            return Err(NormsError::DuplicateField { field_id });
        }
        if effective_lengths.len() != expected {
            return Err(NormsError::NormsLengthMismatch {
                field_id,
                expected,
                actual: effective_lengths.len(),
            });
        }
        let encoded: Vec<u8> = effective_lengths
            .iter()
            .map(|&len| int_to_byte4(len))
            .collect();
        self.add_field(field_id, encoded)
    }

    /// Serializes Section 8 (`NORMS`) v1 without consuming the writer.
    pub fn encode(&self) -> Result<Vec<u8>, NormsError> {
        let field_count =
            u32::try_from(self.fields.len()).map_err(|_| NormsError::LayoutOverflow {
                reason: "field_count exceeds u32::MAX",
            })?;
        let header = NormsHeader::new(self.doc_count, field_count)?;

        let dir_bytes = (field_count as u64)
            .checked_mul(NORMS_FIELD_ENTRY_LEN as u64)
            .ok_or(NormsError::LayoutOverflow {
                reason: "directory byte length overflow",
            })?;
        let mut cursor = (NORMS_V1_HEADER_LEN as u64).checked_add(dir_bytes).ok_or(
            NormsError::LayoutOverflow {
                reason: "directory end offset overflow",
            },
        )?;

        let align = NORMS_ALIGN_BYTES as u64;
        let mut entries = Vec::with_capacity(self.fields.len());
        for (&raw_id, norms) in &self.fields {
            let aligned =
                cursor
                    .checked_next_multiple_of(align)
                    .ok_or(NormsError::LayoutOverflow {
                        reason: "field alignment offset overflow",
                    })?;
            let len = u32::try_from(norms.len()).map_err(|_| NormsError::LayoutOverflow {
                reason: "field norm slice length exceeds u32::MAX",
            })?;
            entries.push(NormsFieldEntry {
                field_id: raw_id,
                reserved: 0,
                offset: aligned,
                len,
                reserved2: 0,
                field_xxh3_64: xxh3_64(norms),
            });
            cursor = aligned
                .checked_add(u64::from(len))
                .ok_or(NormsError::LayoutOverflow {
                    reason: "field end offset overflow",
                })?;
        }

        let total_len = usize::try_from(cursor).map_err(|_| NormsError::LayoutOverflow {
            reason: "total NORMS section size exceeds usize",
        })?;
        let mut out = Vec::with_capacity(total_len);
        out.extend_from_slice(&header.to_le_bytes());
        for entry in &entries {
            out.extend_from_slice(&entry.to_le_bytes());
        }
        for (entry, norms) in entries.iter().zip(self.fields.values()) {
            let target_offset =
                usize::try_from(entry.offset).map_err(|_| NormsError::LayoutOverflow {
                    reason: "entry offset exceeds usize",
                })?;
            if target_offset > out.len() {
                out.resize(target_offset, 0u8);
            }
            debug_assert_eq!(out.len(), target_offset);
            debug_assert_eq!(target_offset % NORMS_ALIGN_BYTES, 0);
            out.extend_from_slice(norms);
        }

        debug_assert_eq!(out.len(), total_len);
        Ok(out)
    }

    /// Consumes this writer and emits the encoded Section 8 (`NORMS`) v1 byte payload.
    pub fn finish(self) -> Result<Vec<u8>, NormsError> {
        self.encode()
    }

    /// Encodes Section 8 (`NORMS`) v1 as raw `QNRM` and adds it to `qseg` so readers mmap it
    /// directly without unpacking a sidecar.
    pub fn finish_into_qseg(self, qseg: &mut QsegWriter) -> Result<(), QsegError> {
        let raw = self.finish().map_err(|err| QsegError::InvalidArgument {
            reason: err.to_string(),
        })?;
        qseg.add_section(SectionKind::Norms, raw)?;
        Ok(())
    }
}

/// Streaming Section 8 (`NORMS`) v1 writer that writes each field's norm array straight to a
/// temporary `*.tmp` file and backpatches the header and directory at `finish`.
pub struct NormsFileWriter {
    doc_count: u32,
    expected_fields: u32,
    out: BufWriter<File>,
    guard: TempFileGuard,
    entries: Vec<NormsFieldEntry>,
    cursor: u64,
}

impl NormsFileWriter {
    /// Opens a file-backed `QNRM` writer reserving directory space for `field_count` fields.
    pub fn create(
        doc_count: u32,
        field_count: u32,
        guard: TempFileGuard,
    ) -> Result<Self, QuorixError> {
        if doc_count > MAX_QSEG_DOC_COUNT {
            return Err(QuorixError::IllegalArgument {
                reason: format!("NORMS doc_count {doc_count} exceeds {MAX_QSEG_DOC_COUNT}"),
            });
        }
        let dir_bytes = (field_count as u64)
            .checked_mul(NORMS_FIELD_ENTRY_LEN as u64)
            .ok_or_else(|| QuorixError::IllegalArgument {
                reason: "NORMS directory byte length overflow".to_owned(),
            })?;
        let header_and_dir = (NORMS_V1_HEADER_LEN as u64)
            .checked_add(dir_bytes)
            .ok_or_else(|| QuorixError::IllegalArgument {
                reason: "NORMS directory end offset overflow".to_owned(),
            })?;
        let file = File::create(guard.path()).map_err(|err| QuorixError::Io {
            reason: err.to_string(),
            caused_by: None,
        })?;
        let mut out = BufWriter::with_capacity(SECTION_COPY_BUF_BYTES, file);
        out.write_all(&vec![0u8; header_and_dir as usize])
            .map_err(|err| QuorixError::Io {
                reason: err.to_string(),
                caused_by: None,
            })?;
        Ok(Self {
            doc_count,
            expected_fields: field_count,
            out,
            guard,
            entries: Vec::with_capacity(field_count as usize),
            cursor: header_and_dir,
        })
    }

    /// Writes one field's `doc_count` norm bytes aligned to 64 bytes (fields must be ascending).
    pub fn write_field(&mut self, field_id: FieldId, norms: &[u8]) -> Result<(), QuorixError> {
        if norms.len() != self.doc_count as usize {
            return Err(NormsError::NormsLengthMismatch {
                field_id,
                expected: self.doc_count as usize,
                actual: norms.len(),
            }
            .into());
        }
        let align = NORMS_ALIGN_BYTES as u64;
        let aligned = self.cursor.checked_next_multiple_of(align).ok_or_else(|| {
            QuorixError::IllegalArgument {
                reason: "NORMS field alignment overflow".to_owned(),
            }
        })?;
        let pad = (aligned - self.cursor) as usize;
        if pad > 0 {
            let z = [0u8; NORMS_ALIGN_BYTES];
            self.out
                .write_all(&z[..pad])
                .map_err(|err| QuorixError::Io {
                    reason: err.to_string(),
                    caused_by: None,
                })?;
        }
        self.out.write_all(norms).map_err(|err| QuorixError::Io {
            reason: err.to_string(),
            caused_by: None,
        })?;
        let len = u32::try_from(norms.len()).map_err(|_| QuorixError::IllegalArgument {
            reason: "NORMS field length exceeds u32::MAX".to_owned(),
        })?;
        self.entries.push(NormsFieldEntry {
            field_id: field_id.as_u32(),
            reserved: 0,
            offset: aligned,
            len,
            reserved2: 0,
            field_xxh3_64: xxh3_64(norms),
        });
        self.cursor = aligned.saturating_add(u64::from(len));
        Ok(())
    }

    /// Backpatches the `QNRM` header and sorted directory and returns the temporary [`SectionFile`].
    pub fn finish(mut self) -> Result<SectionFile, QuorixError> {
        let field_count = self.entries.len() as u32;
        if field_count != self.expected_fields {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "NORMS file writer expected {} fields, got {field_count}",
                    self.expected_fields
                ),
            });
        }
        let header = NormsHeader::new(self.doc_count, field_count)?;
        self.out
            .seek(SeekFrom::Start(0))
            .map_err(|err| QuorixError::Io {
                reason: err.to_string(),
                caused_by: None,
            })?;
        self.out
            .write_all(&header.to_le_bytes())
            .map_err(|err| QuorixError::Io {
                reason: err.to_string(),
                caused_by: None,
            })?;
        for entry in &self.entries {
            self.out
                .write_all(&entry.to_le_bytes())
                .map_err(|err| QuorixError::Io {
                    reason: err.to_string(),
                    caused_by: None,
                })?;
        }
        self.out.flush().map_err(|err| QuorixError::Io {
            reason: err.to_string(),
            caused_by: None,
        })?;
        Ok(SectionFile::new(self.guard, self.cursor, None))
    }
}

/// Zero-copy reader over `.qseg` Section 8 (`NORMS`) v1 bytes.
#[derive(Debug, Clone, Copy)]
pub struct NormsReader<'a> {
    header: NormsHeader,
    bytes: &'a [u8],
}

impl<'a> NormsReader<'a> {
    /// Opens and structurally validates a Section 8 (`NORMS`) v1 slice without hashing field data.
    ///
    /// Performs O(F) validation of header CRC32C, reserved fields, strictly ascending `field_id`
    /// ordering, 64B field offset alignment, zero alignment padding, and exact section length.
    /// Call [`Self::verify_field`] or [`Self::verify_all_fields`] for on-demand `XXH3-64` checks.
    pub fn open(bytes: &'a [u8]) -> Result<Self, NormsError> {
        let header_arr: &[u8; NORMS_V1_HEADER_LEN] = bytes
            .get(..NORMS_V1_HEADER_LEN)
            .and_then(|s| s.try_into().ok())
            .ok_or(NormsError::SectionTooShort {
                actual_len: bytes.len(),
                min_len: NORMS_V1_HEADER_LEN,
            })?;
        let header = NormsHeader::decode(header_arr)?;

        let dir_len = u64::from(header.field_count)
            .checked_mul(NORMS_FIELD_ENTRY_LEN as u64)
            .and_then(|len| header.dir_offset.checked_add(len))
            .ok_or_else(|| NormsError::InvalidHeaderBounds {
                reason: "NORMS directory end offset overflow".to_owned(),
            })?;
        let dir_end = usize::try_from(dir_len).map_err(|_| NormsError::InvalidHeaderBounds {
            reason: "NORMS directory end offset exceeds usize".to_owned(),
        })?;
        if dir_end > bytes.len() {
            return Err(NormsError::SectionTooShort {
                actual_len: bytes.len(),
                min_len: dir_end,
            });
        }

        let mut prev_field_id: Option<u32> = None;
        let mut prev_end = dir_end;

        for idx in 0..header.field_count as usize {
            let entry_start = NORMS_V1_HEADER_LEN + idx * NORMS_FIELD_ENTRY_LEN;
            let entry_arr: &[u8; NORMS_FIELD_ENTRY_LEN] = bytes
                [entry_start..entry_start + NORMS_FIELD_ENTRY_LEN]
                .try_into()
                .expect("validated directory entry bounds");
            let entry = NormsFieldEntry::decode(entry_arr)?;

            if let Some(prev) = prev_field_id
                && entry.field_id <= prev
            {
                return Err(NormsError::UnsortedDirectory {
                    prev_field_id: prev,
                    field_id: entry.field_id,
                });
            }
            prev_field_id = Some(entry.field_id);

            if !entry.offset.is_multiple_of(NORMS_ALIGN_BYTES as u64) {
                return Err(NormsError::UnalignedFieldOffset {
                    field_id: entry.field_id,
                    offset: entry.offset,
                });
            }
            if entry.len != header.doc_count {
                return Err(NormsError::FieldLengthMismatch {
                    field_id: entry.field_id,
                    expected: header.doc_count,
                    actual: entry.len,
                });
            }

            let start =
                usize::try_from(entry.offset).map_err(|_| NormsError::InvalidFieldSpan {
                    field_id: entry.field_id,
                    offset: entry.offset,
                    len: entry.len,
                    section_len: bytes.len(),
                })?;
            let end =
                start
                    .checked_add(entry.len as usize)
                    .ok_or(NormsError::InvalidFieldSpan {
                        field_id: entry.field_id,
                        offset: entry.offset,
                        len: entry.len,
                        section_len: bytes.len(),
                    })?;
            if start < prev_end || end > bytes.len() {
                return Err(NormsError::InvalidFieldSpan {
                    field_id: entry.field_id,
                    offset: entry.offset,
                    len: entry.len,
                    section_len: bytes.len(),
                });
            }
            if let Some(rel_nz) = bytes[prev_end..start].iter().position(|&b| b != 0) {
                return Err(NormsError::NonZeroPadding {
                    offset: prev_end + rel_nz,
                });
            }
            prev_end = end;
        }

        if prev_end != bytes.len() {
            return Err(NormsError::TrailingBytes {
                expected_len: prev_end,
                actual_len: bytes.len(),
            });
        }

        Ok(Self { header, bytes })
    }

    /// Borrows Section 8 (`NORMS`) directly from an open [`QsegReader`] without copying.
    pub fn from_qseg(qseg: &'a QsegReader) -> Result<Self, NormsError> {
        let bytes = qseg
            .section_bytes(SectionKind::Norms)
            .ok_or(NormsError::MissingNormsSection)?;
        Self::open(bytes)
    }

    /// Returns the validated 32-byte [`NormsHeader`].
    #[inline]
    #[must_use]
    pub const fn header(&self) -> &NormsHeader {
        &self.header
    }

    /// Returns the segment document count matching every field's norm slice length.
    #[inline]
    #[must_use]
    pub const fn doc_count(&self) -> u32 {
        self.header.doc_count
    }

    /// Returns the number of norm-enabled fields recorded in this section.
    #[inline]
    #[must_use]
    pub const fn field_count(&self) -> u32 {
        self.header.field_count
    }

    /// Returns the directory entry at `index`, if in bounds.
    #[must_use]
    pub fn entry_at(&self, index: usize) -> Option<NormsFieldEntry> {
        if index >= self.header.field_count as usize {
            return None;
        }
        let start = NORMS_V1_HEADER_LEN + index * NORMS_FIELD_ENTRY_LEN;
        let arr: &[u8; NORMS_FIELD_ENTRY_LEN] = self
            .bytes
            .get(start..start + NORMS_FIELD_ENTRY_LEN)?
            .try_into()
            .ok()?;
        NormsFieldEntry::decode(arr).ok()
    }

    /// Looks up the [`NormsFieldEntry`] for `field_id` via O(log F) binary search.
    #[must_use]
    pub fn entry(&self, field_id: FieldId) -> Option<NormsFieldEntry> {
        let target = field_id.as_u32();
        let mut lo = 0usize;
        let mut hi = self.header.field_count as usize;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let start = NORMS_V1_HEADER_LEN + mid * NORMS_FIELD_ENTRY_LEN;
            let cur_id = u32::from_le_bytes([
                self.bytes[start],
                self.bytes[start + 1],
                self.bytes[start + 2],
                self.bytes[start + 3],
            ]);
            match cur_id.cmp(&target) {
                std::cmp::Ordering::Less => lo = mid + 1,
                std::cmp::Ordering::Greater => hi = mid,
                std::cmp::Ordering::Equal => {
                    let arr: &[u8; NORMS_FIELD_ENTRY_LEN] = self
                        .bytes
                        .get(start..start + NORMS_FIELD_ENTRY_LEN)?
                        .try_into()
                        .ok()?;
                    return NormsFieldEntry::decode(arr).ok();
                }
            }
        }
        None
    }

    /// Returns the zero-copy 64B-relative-aligned 1-byte norm slice for `field_id`.
    #[must_use]
    pub fn norms_slice(&self, field_id: FieldId) -> Option<&'a [u8]> {
        let entry = self.entry(field_id)?;
        let start = usize::try_from(entry.offset).ok()?;
        let end = start.checked_add(entry.len as usize)?;
        self.bytes.get(start..end)
    }

    /// Returns the raw 1-byte `SmallFloat` norm for `(field_id, doc_id)`.
    #[must_use]
    pub fn norm_for_doc(&self, field_id: FieldId, doc_id: u32) -> Option<u8> {
        self.norms_slice(field_id)?.get(doc_id as usize).copied()
    }

    /// Decodes the quantized Lucene 10 token length for `(field_id, doc_id)`.
    #[must_use]
    pub fn decoded_length(&self, field_id: FieldId, doc_id: u32) -> Option<u32> {
        let norm = self.norm_for_doc(field_id, doc_id)?;
        Some(BYTE4_TO_INT_LUT[usize::from(norm)])
    }

    /// Verifies `field_xxh3_64` on demand for `field_id` and returns its zero-copy norm slice.
    pub fn verify_field(&self, field_id: FieldId) -> Result<&'a [u8], NormsError> {
        let entry = self
            .entry(field_id)
            .ok_or(NormsError::FieldNotFound { field_id })?;
        let start = usize::try_from(entry.offset).map_err(|_| NormsError::InvalidFieldSpan {
            field_id: entry.field_id,
            offset: entry.offset,
            len: entry.len,
            section_len: self.bytes.len(),
        })?;
        let end = start
            .checked_add(entry.len as usize)
            .ok_or(NormsError::InvalidFieldSpan {
                field_id: entry.field_id,
                offset: entry.offset,
                len: entry.len,
                section_len: self.bytes.len(),
            })?;
        let slice = self
            .bytes
            .get(start..end)
            .ok_or(NormsError::InvalidFieldSpan {
                field_id: entry.field_id,
                offset: entry.offset,
                len: entry.len,
                section_len: self.bytes.len(),
            })?;
        let actual = xxh3_64(slice);
        if actual != entry.field_xxh3_64 {
            return Err(NormsError::FieldChecksumMismatch {
                field_id,
                expected: entry.field_xxh3_64,
                actual,
            });
        }
        Ok(slice)
    }

    /// Verifies `field_xxh3_64` for every field recorded in the section directory.
    pub fn verify_all_fields(&self) -> Result<(), NormsError> {
        for idx in 0..self.header.field_count as usize {
            let entry = self.entry_at(idx).expect("validated directory index");
            let _ = self.verify_field(FieldId::new(entry.field_id))?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dwpt::norms::{SMALL_FLOAT_MAX_INT4, SMALL_FLOAT_NUM_FREE_VALUES, byte4_to_int};
    use quorix_analysis::{TokenKind, TokenRef};

    /// Complete 256-entry Apache Lucene 10.6.0 `SmallFloat.byte4ToInt(b)` reference table.
    const LUCENE_10_6_BYTE4_TO_INT_REF: [u32; 256] = [
        0,
        1,
        2,
        3,
        4,
        5,
        6,
        7,
        8,
        9,
        10,
        11,
        12,
        13,
        14,
        15,
        16,
        17,
        18,
        19,
        20,
        21,
        22,
        23,
        24,
        25,
        26,
        27,
        28,
        29,
        30,
        31,
        32,
        33,
        34,
        35,
        36,
        37,
        38,
        39,
        40,
        42,
        44,
        46,
        48,
        50,
        52,
        54,
        56,
        60,
        64,
        68,
        72,
        76,
        80,
        84,
        88,
        96,
        104,
        112,
        120,
        128,
        136,
        144,
        152,
        168,
        184,
        200,
        216,
        232,
        248,
        264,
        280,
        312,
        344,
        376,
        408,
        440,
        472,
        504,
        536,
        600,
        664,
        728,
        792,
        856,
        920,
        984,
        1_048,
        1_176,
        1_304,
        1_432,
        1_560,
        1_688,
        1_816,
        1_944,
        2_072,
        2_328,
        2_584,
        2_840,
        3_096,
        3_352,
        3_608,
        3_864,
        4_120,
        4_632,
        5_144,
        5_656,
        6_168,
        6_680,
        7_192,
        7_704,
        8_216,
        9_240,
        10_264,
        11_288,
        12_312,
        13_336,
        14_360,
        15_384,
        16_408,
        18_456,
        20_504,
        22_552,
        24_600,
        26_648,
        28_696,
        30_744,
        32_792,
        36_888,
        40_984,
        45_080,
        49_176,
        53_272,
        57_368,
        61_464,
        65_560,
        73_752,
        81_944,
        90_136,
        98_328,
        106_520,
        114_712,
        122_904,
        131_096,
        147_480,
        163_864,
        180_248,
        196_632,
        213_016,
        229_400,
        245_784,
        262_168,
        294_936,
        327_704,
        360_472,
        393_240,
        426_008,
        458_776,
        491_544,
        524_312,
        589_848,
        655_384,
        720_920,
        786_456,
        851_992,
        917_528,
        983_064,
        1_048_600,
        1_179_672,
        1_310_744,
        1_441_816,
        1_572_888,
        1_703_960,
        1_835_032,
        1_966_104,
        2_097_176,
        2_359_320,
        2_621_464,
        2_883_608,
        3_145_752,
        3_407_896,
        3_670_040,
        3_932_184,
        4_194_328,
        4_718_616,
        5_242_904,
        5_767_192,
        6_291_480,
        6_815_768,
        7_340_056,
        7_864_344,
        8_388_632,
        9_437_208,
        10_485_784,
        11_534_360,
        12_582_936,
        13_631_512,
        14_680_088,
        15_728_664,
        16_777_240,
        18_874_392,
        20_971_544,
        23_068_696,
        25_165_848,
        27_263_000,
        29_360_152,
        31_457_304,
        33_554_456,
        37_748_760,
        41_943_064,
        46_137_368,
        50_331_672,
        54_525_976,
        58_720_280,
        62_914_584,
        67_108_888,
        75_497_496,
        83_886_104,
        92_274_712,
        100_663_320,
        109_051_928,
        117_440_536,
        125_829_144,
        134_217_752,
        150_994_968,
        167_772_184,
        184_549_400,
        201_326_616,
        218_103_832,
        234_881_048,
        251_658_264,
        268_435_480,
        301_989_912,
        335_544_344,
        369_098_776,
        402_653_208,
        436_207_640,
        469_762_072,
        503_316_504,
        536_870_936,
        603_979_800,
        671_088_664,
        738_197_528,
        805_306_392,
        872_415_256,
        939_524_120,
        1_006_632_984,
        1_073_741_848,
        1_207_959_576,
        1_342_177_304,
        1_476_395_032,
        1_610_612_760,
        1_744_830_488,
        1_879_048_216,
        2_013_265_944,
    ];

    struct SliceTokenStream<'a> {
        pos_incs: &'a [u32],
        idx: usize,
    }

    impl TokenStream for SliceTokenStream<'_> {
        fn next_token<'a>(&'a mut self) -> Option<TokenRef<'a>> {
            let pos_inc = *self.pos_incs.get(self.idx)?;
            self.idx += 1;
            Some(TokenRef {
                text: "t",
                start_utf16: 0,
                end_utf16: 1,
                pos_inc,
                pos_len: 1,
                kind: TokenKind::Word,
            })
        }
    }

    #[test]
    fn lucene_10_6_small_float_full_256_entry_reference_parity() {
        assert_eq!(SMALL_FLOAT_MAX_INT4, 231);
        assert_eq!(SMALL_FLOAT_NUM_FREE_VALUES, 24);

        for (idx, &expected) in LUCENE_10_6_BYTE4_TO_INT_REF.iter().enumerate() {
            let b = idx as u8;
            assert_eq!(BYTE4_TO_INT_LUT[idx], expected, "LUT mismatch at b={b}");
            assert_eq!(byte4_to_int(b), expected, "byte4_to_int mismatch at b={b}");
            assert_eq!(
                int_to_byte4(expected),
                b,
                "round-trip mismatch at b={b}, len={expected}"
            );
            if idx > 0 {
                assert!(
                    expected > LUCENE_10_6_BYTE4_TO_INT_REF[idx - 1],
                    "table must be strictly increasing at b={b}"
                );
            }
            if idx + 1 < 256 {
                let upper = LUCENE_10_6_BYTE4_TO_INT_REF[idx + 1] - 1;
                assert_eq!(
                    int_to_byte4(upper),
                    b,
                    "upper bucket bound {upper} must encode to {b}"
                );
            }
        }

        assert_eq!(int_to_byte4(i32::MAX as u32), 255);
        assert_eq!(int_to_byte4((i32::MAX as u32) + 1), 255);
        assert_eq!(int_to_byte4(u32::MAX), 255);
    }

    #[test]
    fn effective_length_and_stream_discount_overlaps() {
        let incs = [1u32, 0, 1, 100, 0, 0, 1];
        assert_eq!(compute_effective_length(incs, true), 4);
        assert_eq!(compute_effective_length(incs, false), 7);
        assert_eq!(encode_doc_length_norm(incs, true), int_to_byte4(4));
        assert_eq!(encode_doc_length_norm(incs, false), int_to_byte4(7));

        let mut s_true = SliceTokenStream {
            pos_incs: &incs,
            idx: 0,
        };
        let mut s_false = SliceTokenStream {
            pos_incs: &incs,
            idx: 0,
        };
        assert_eq!(compute_effective_length_from_stream(&mut s_true, true), 4);
        assert_eq!(compute_effective_length_from_stream(&mut s_false, false), 7);

        assert_eq!(compute_effective_length([], true), 0);
        assert_eq!(compute_effective_length([], false), 0);
    }

    #[test]
    fn writer_reader_empty_zero_doc_and_aligned_fields() {
        let empty = NormsWriter::new(5)
            .expect("writer")
            .finish()
            .expect("encode");
        assert_eq!(empty.len(), NORMS_V1_HEADER_LEN);
        let reader = NormsReader::open(&empty).expect("open empty");
        assert_eq!(reader.doc_count(), 5);
        assert_eq!(reader.field_count(), 0);
        assert!(reader.norms_slice(FieldId::new(1)).is_none());
        reader.verify_all_fields().expect("verify empty");

        let mut zero_docs = NormsWriter::new(0).expect("writer");
        zero_docs
            .add_field(FieldId::new(3), vec![])
            .expect("add f3");
        zero_docs
            .add_field(FieldId::new(1), vec![])
            .expect("add f1");
        let zero_bytes = zero_docs.finish().expect("encode zero docs");
        let zero_reader = NormsReader::open(&zero_bytes).expect("open zero docs");
        assert_eq!(zero_reader.doc_count(), 0);
        assert_eq!(zero_reader.field_count(), 2);
        assert_eq!(
            zero_reader.norms_slice(FieldId::new(1)),
            Some([].as_slice())
        );
        assert_eq!(
            zero_reader.norms_slice(FieldId::new(3)),
            Some([].as_slice())
        );
        assert!(
            zero_reader
                .entry(FieldId::new(1))
                .expect("entry 1")
                .offset
                .is_multiple_of(NORMS_ALIGN_BYTES as u64)
        );
        assert!(
            zero_reader
                .entry(FieldId::new(3))
                .expect("entry 3")
                .offset
                .is_multiple_of(NORMS_ALIGN_BYTES as u64)
        );
        zero_reader.verify_all_fields().expect("verify zero docs");

        // Unsorted insertion order must yield strictly sorted directory and 64B-aligned offsets.
        let mut writer = NormsWriter::new(7).expect("writer");
        writer
            .add_field_from_lengths(FieldId::new(10), &[0, 1, 2, 40, 42, 100, i32::MAX as u32])
            .expect("add f10");
        writer
            .add_field(FieldId::new(2), vec![1, 2, 3, 4, 5, 6, 7])
            .expect("add f2");
        assert_eq!(
            writer.add_field(FieldId::new(2), vec![0; 7]).unwrap_err(),
            NormsError::DuplicateField {
                field_id: FieldId::new(2)
            }
        );
        assert_eq!(
            writer.add_field(FieldId::new(9), vec![0; 6]).unwrap_err(),
            NormsError::NormsLengthMismatch {
                field_id: FieldId::new(9),
                expected: 7,
                actual: 6,
            }
        );

        let encoded = writer.finish().expect("encode");
        let r = NormsReader::open(&encoded).expect("open");
        assert_eq!(r.field_count(), 2);
        assert_eq!(r.entry_at(0).expect("e0").field_id, 2);
        assert_eq!(r.entry_at(1).expect("e1").field_id, 10);
        assert_eq!(r.decoded_length(FieldId::new(10), 4), Some(42));
        assert_eq!(r.norm_for_doc(FieldId::new(10), 6), Some(255));
        assert_eq!(r.norm_for_doc(FieldId::new(10), 7), None);
        for fid in [FieldId::new(2), FieldId::new(10)] {
            let entry = r.entry(fid).expect("entry");
            assert_eq!(entry.offset % NORMS_ALIGN_BYTES as u64, 0);
            let slice = r.verify_field(fid).expect("verify");
            assert_eq!(slice.len(), 7);
        }
        assert_eq!(
            r.verify_field(FieldId::new(99)).unwrap_err(),
            NormsError::FieldNotFound {
                field_id: FieldId::new(99)
            }
        );
    }

    #[test]
    fn reader_rejects_corrupt_header_directory_padding_and_payload() {
        let mut writer = NormsWriter::new(3).expect("writer");
        writer
            .add_field(FieldId::new(1), vec![1, 2, 3])
            .expect("f1");
        writer
            .add_field(FieldId::new(2), vec![4, 5, 6])
            .expect("f2");
        let base = writer.finish().expect("encode");

        // Too short.
        assert!(matches!(
            NormsReader::open(&base[..10]),
            Err(NormsError::SectionTooShort { .. })
        ));

        // Bad magic.
        let mut bad = base.clone();
        bad[0] = b'X';
        assert!(matches!(
            NormsReader::open(&bad),
            Err(NormsError::BadMagic { .. })
        ));

        // Bad version.
        let mut bad = base.clone();
        bad[4..6].copy_from_slice(&2u16.to_le_bytes());
        assert!(matches!(
            NormsReader::open(&bad),
            Err(NormsError::UnsupportedVersion { version: 2 })
        ));

        // Bad header CRC32C.
        let mut bad = base.clone();
        bad[24] ^= 0xFF;
        assert!(matches!(
            NormsReader::open(&bad),
            Err(NormsError::HeaderCrcMismatch { .. })
        ));

        // Non-zero alignment padding between directory (end 96) and field 1 (offset 128).
        let mut bad = base.clone();
        bad[100] = 0xAA;
        assert_eq!(
            NormsReader::open(&bad).unwrap_err(),
            NormsError::NonZeroPadding { offset: 100 }
        );

        // Trailing unreferenced byte.
        let mut bad = base.clone();
        bad.push(0);
        assert!(matches!(
            NormsReader::open(&bad),
            Err(NormsError::TrailingBytes { .. })
        ));

        // Payload bit flip caught on demand by verify_field.
        let mut bad = base.clone();
        let f1_off = NormsReader::open(&base)
            .expect("open")
            .entry(FieldId::new(1))
            .expect("e1")
            .offset as usize;
        bad[f1_off] ^= 0x01;
        let reader = NormsReader::open(&bad).expect("header still valid");
        assert!(matches!(
            reader.verify_field(FieldId::new(1)),
            Err(NormsError::FieldChecksumMismatch { .. })
        ));
        assert!(reader.verify_field(FieldId::new(2)).is_ok());

        // Doc count limit rejected by writer.
        assert_eq!(
            NormsWriter::new(MAX_QSEG_DOC_COUNT + 1).unwrap_err(),
            NormsError::DocCountExceedsLimit {
                doc_count: MAX_QSEG_DOC_COUNT + 1
            }
        );
    }
}
