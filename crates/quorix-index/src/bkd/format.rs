//! On-disk Section 5 (`BKD_POINTS`) binary header, directory, leaf header, checksum helper,
//! and error types.
//!
//! All header/directory/offset integers are strictly Little-Endian; sortable key bytes inside
//! `min_packed`, `max_packed`, `split_value`, and leaf prefix/suffix keys are Big-Endian.
//! Zero `unsafe` code is used.

use std::error::Error;
use std::fmt;
use std::mem::{align_of, offset_of, size_of};

use quorix_common::{FieldId, QuorixError};
use quorix_storage::crc32c;
use xxhash_rust::xxh3::Xxh3;

use crate::bkd::keys::{BKD_KEY_BYTES_1D, BkdKeyKind, BkdNdKeyKind};
use crate::postings::{Bp128Error, VarintError};
use crate::qseg::SectionKind;

/// 4-byte magic identifier at the start of Section 5 (`BKD_POINTS`).
pub const BKD_SECTION_MAGIC: [u8; 4] = *b"QBKD";

/// Current wire format version for Section 5 (`BKD_POINTS`).
pub const BKD_FORMAT_VERSION: u16 = 1;

/// Default maximum number of points stored in a single BKD leaf (Lucene 10 default).
pub const DEFAULT_MAX_POINTS_IN_LEAF: usize = 512;

/// Byte alignment required for each field's inner index, leaf region, and individual leaf block.
pub const BKD_LEAF_ALIGN: usize = 64;

/// Fixed byte length of [`BkdSectionHeader`] (`32` bytes, 8B-aligned).
pub const BKD_SECTION_HEADER_LEN: usize = 32;

/// Fixed byte length of [`BkdFieldDirEntry`] (`80` bytes, 8B-aligned).
pub const BKD_FIELD_DIR_ENTRY_LEN: usize = 80;

/// Fixed byte length of the `leaf_count: u32` prefix in a field's inner index buffer.
pub const BKD_INNER_HEADER_LEN: usize = 4;

/// Fixed byte length of a packed 1D internal node (`split_dim: u8` + `split_value: [u8; 8]`).
pub const BKD_INNER_NODE_LEN: usize = 1 + BKD_KEY_BYTES_1D;

/// Fixed byte length of [`BkdLeafHeader`] (`16` bytes, 4B-aligned).
pub const BKD_LEAF_HEADER_LEN: usize = 16;

/// Number of dimensions supported for 1D fields (`1D`).
pub const BKD_1D_NUM_DIMS: u8 = 1;

/// Key bytes per dimension supported by the 1D layout (`8B`).
pub const BKD_1D_BYTES_PER_DIM: u8 = 8;

/// Byte length of the CRC32C-covered prefix of [`BkdSectionHeader`] (`[0..24]`).
const HEADER_CRC_PREFIX_LEN: usize = 24;

const _: () = {
    assert!(BKD_SECTION_HEADER_LEN == 32);
    assert!(BKD_FIELD_DIR_ENTRY_LEN == 80);
    assert!(BKD_INNER_HEADER_LEN == 4);
    assert!(BKD_INNER_NODE_LEN == 9);
    assert!(BKD_LEAF_HEADER_LEN == 16);
    assert!(BKD_LEAF_ALIGN == 64);

    assert!(size_of::<BkdSectionHeader>() == BKD_SECTION_HEADER_LEN);
    assert!(align_of::<BkdSectionHeader>() == 8);
    assert!(offset_of!(BkdSectionHeader, magic) == 0);
    assert!(offset_of!(BkdSectionHeader, format_version) == 4);
    assert!(offset_of!(BkdSectionHeader, reserved0) == 6);
    assert!(offset_of!(BkdSectionHeader, field_count) == 8);
    assert!(offset_of!(BkdSectionHeader, reserved1) == 12);
    assert!(offset_of!(BkdSectionHeader, dir_offset) == 16);
    assert!(offset_of!(BkdSectionHeader, header_crc32) == 24);
    assert!(offset_of!(BkdSectionHeader, reserved2) == 28);

    assert!(size_of::<BkdFieldDirEntry>() == BKD_FIELD_DIR_ENTRY_LEN);
    assert!(align_of::<BkdFieldDirEntry>() == 8);
    assert!(offset_of!(BkdFieldDirEntry, field_id) == 0);
    assert!(offset_of!(BkdFieldDirEntry, key_kind) == 4);
    assert!(offset_of!(BkdFieldDirEntry, num_dims) == 5);
    assert!(offset_of!(BkdFieldDirEntry, bytes_per_dim) == 6);
    assert!(offset_of!(BkdFieldDirEntry, reserved0) == 7);
    assert!(offset_of!(BkdFieldDirEntry, max_points_in_leaf) == 8);
    assert!(offset_of!(BkdFieldDirEntry, reserved1) == 10);
    assert!(offset_of!(BkdFieldDirEntry, doc_count) == 12);
    assert!(offset_of!(BkdFieldDirEntry, point_count) == 16);
    assert!(offset_of!(BkdFieldDirEntry, min_packed) == 24);
    assert!(offset_of!(BkdFieldDirEntry, max_packed) == 32);
    assert!(offset_of!(BkdFieldDirEntry, inner_offset) == 40);
    assert!(offset_of!(BkdFieldDirEntry, inner_len) == 48);
    assert!(offset_of!(BkdFieldDirEntry, leaves_offset) == 56);
    assert!(offset_of!(BkdFieldDirEntry, leaves_len) == 64);
    assert!(offset_of!(BkdFieldDirEntry, field_xxh3_64) == 72);

    assert!(size_of::<BkdLeafHeader>() == BKD_LEAF_HEADER_LEN);
    assert!(align_of::<BkdLeafHeader>() == 4);
    assert!(offset_of!(BkdLeafHeader, point_count) == 0);
    assert!(offset_of!(BkdLeafHeader, common_prefix_len) == 2);
    assert!(offset_of!(BkdLeafHeader, flags) == 3);
    assert!(offset_of!(BkdLeafHeader, min_doc_id) == 4);
    assert!(offset_of!(BkdLeafHeader, max_doc_id) == 8);
    assert!(offset_of!(BkdLeafHeader, doc_stream_len) == 12);
};

/// Computes the streaming `XXH3-64` checksum covering a field's inner index and leaf bytes.
#[must_use]
pub(crate) fn compute_field_xxh3_64(inner: &[u8], leaves: &[u8]) -> u64 {
    let mut hasher = Xxh3::new();
    hasher.update(inner);
    hasher.update(leaves);
    hasher.digest()
}

/// 32-byte Little-Endian header at the start of `.qseg` Section 5 (`BKD_POINTS`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BkdSectionHeader {
    /// Magic identifier (`*b"QBKD"`).
    pub magic: [u8; 4],
    /// Wire format version (currently [`BKD_FORMAT_VERSION`] = `1`).
    pub format_version: u16,
    /// Reserved zero bytes.
    pub reserved0: u16,
    /// Number of field entries in the sorted directory.
    pub field_count: u32,
    /// Reserved zero bytes.
    pub reserved1: u32,
    /// Byte offset from section start to the first [`BkdFieldDirEntry`].
    pub dir_offset: u64,
    /// Castagnoli CRC32C checksum over bytes `[0..24]`.
    pub header_crc32: u32,
    /// Reserved zero bytes.
    pub reserved2: u32,
}

impl BkdSectionHeader {
    /// Creates a new [`BkdSectionHeader`] with computed `header_crc32`.
    #[must_use]
    pub fn new(field_count: u32, dir_offset: u64) -> Self {
        let mut header = Self {
            magic: BKD_SECTION_MAGIC,
            format_version: BKD_FORMAT_VERSION,
            reserved0: 0,
            field_count,
            reserved1: 0,
            dir_offset,
            header_crc32: 0,
            reserved2: 0,
        };
        let bytes = header.to_le_bytes();
        header.header_crc32 = crc32c(&bytes[..HEADER_CRC_PREFIX_LEN]);
        header
    }

    /// Serializes this header into its 32-byte Little-Endian wire representation.
    #[must_use]
    pub fn to_le_bytes(&self) -> [u8; BKD_SECTION_HEADER_LEN] {
        let mut out = [0u8; BKD_SECTION_HEADER_LEN];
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

    /// Parses and validates a 32-byte Little-Endian [`BkdSectionHeader`].
    pub fn decode_slice(bytes: &[u8]) -> Result<Self, BkdError> {
        if bytes.len() < BKD_SECTION_HEADER_LEN {
            return Err(BkdError::TruncatedData {
                context: "BkdSectionHeader",
                expected: BKD_SECTION_HEADER_LEN,
                actual: bytes.len(),
            });
        }
        let header_bytes = &bytes[..BKD_SECTION_HEADER_LEN];
        let magic: [u8; 4] = header_bytes[0..4]
            .try_into()
            .expect("fixed 4-byte magic slice");
        if magic != BKD_SECTION_MAGIC {
            return Err(BkdError::InvalidMagic { found: magic });
        }
        let format_version = u16::from_le_bytes([header_bytes[4], header_bytes[5]]);
        if format_version != BKD_FORMAT_VERSION {
            return Err(BkdError::UnsupportedFormatVersion {
                found: format_version,
            });
        }
        let reserved0 = u16::from_le_bytes([header_bytes[6], header_bytes[7]]);
        let field_count = u32::from_le_bytes([
            header_bytes[8],
            header_bytes[9],
            header_bytes[10],
            header_bytes[11],
        ]);
        let reserved1 = u32::from_le_bytes([
            header_bytes[12],
            header_bytes[13],
            header_bytes[14],
            header_bytes[15],
        ]);
        let dir_offset = u64::from_le_bytes(
            header_bytes[16..24]
                .try_into()
                .expect("fixed 8-byte dir_offset slice"),
        );
        let header_crc32 = u32::from_le_bytes([
            header_bytes[24],
            header_bytes[25],
            header_bytes[26],
            header_bytes[27],
        ]);
        let reserved2 = u32::from_le_bytes([
            header_bytes[28],
            header_bytes[29],
            header_bytes[30],
            header_bytes[31],
        ]);
        if reserved0 != 0 || reserved1 != 0 || reserved2 != 0 {
            return Err(BkdError::NonZeroReserved {
                context: "BkdSectionHeader",
            });
        }
        let actual_crc = crc32c(&header_bytes[..HEADER_CRC_PREFIX_LEN]);
        if actual_crc != header_crc32 {
            return Err(BkdError::HeaderCrcMismatch {
                expected: header_crc32,
                actual: actual_crc,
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
}

/// 80-byte Little-Endian per-field directory entry in Section 5 (`BKD_POINTS`).
///
/// Forward-compatible with multi-dimensional (`num_dims > 1`) fields.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BkdFieldDirEntry {
    /// Numeric field identifier (directory entries are strictly sorted ascending).
    pub field_id: u32,
    /// Wire discriminant for [`BkdKeyKind`].
    pub key_kind: u8,
    /// Number of indexed dimensions (`1` for 1D fields).
    pub num_dims: u8,
    /// Encoded key bytes per dimension (`8` for 1D fields).
    pub bytes_per_dim: u8,
    /// Reserved zero byte.
    pub reserved0: u8,
    /// Maximum points stored per leaf (`512` by default).
    pub max_points_in_leaf: u16,
    /// Reserved zero bytes.
    pub reserved1: u16,
    /// Distinct document count containing at least one indexed point.
    pub doc_count: u32,
    /// Total number of indexed points (may exceed `doc_count` for multi-valued fields).
    pub point_count: u64,
    /// Minimum sortable Big-Endian key in this field (`[0; 8]` if empty).
    pub min_packed: [u8; BKD_KEY_BYTES_1D],
    /// Maximum sortable Big-Endian key in this field (`[0; 8]` if empty).
    pub max_packed: [u8; BKD_KEY_BYTES_1D],
    /// 64B-aligned byte offset from section start to this field's inner index.
    pub inner_offset: u64,
    /// Unpadded byte length of this field's inner index (`0` if empty).
    pub inner_len: u64,
    /// 64B-aligned byte offset from section start to this field's leaf blocks.
    pub leaves_offset: u64,
    /// Total byte length of this field's 64B-aligned leaf region (`0` if empty).
    pub leaves_len: u64,
    /// Streaming `XXH3-64` digest over `inner_bytes || leaves_bytes`.
    pub field_xxh3_64: u64,
}

impl BkdFieldDirEntry {
    /// Returns the strongly typed [`FieldId`].
    #[must_use]
    #[inline]
    pub const fn field_id(&self) -> FieldId {
        FieldId::new(self.field_id)
    }

    /// Parses [`Self::key_kind`] into a [`BkdKeyKind`].
    #[inline]
    pub fn key_kind(&self) -> Result<BkdKeyKind, BkdError> {
        BkdKeyKind::try_from_u8(self.key_kind)
    }

    /// Serializes this directory entry into its 80-byte Little-Endian wire representation.
    #[must_use]
    pub fn to_le_bytes(&self) -> [u8; BKD_FIELD_DIR_ENTRY_LEN] {
        let mut out = [0u8; BKD_FIELD_DIR_ENTRY_LEN];
        out[0..4].copy_from_slice(&self.field_id.to_le_bytes());
        out[4] = self.key_kind;
        out[5] = self.num_dims;
        out[6] = self.bytes_per_dim;
        out[7] = self.reserved0;
        out[8..10].copy_from_slice(&self.max_points_in_leaf.to_le_bytes());
        out[10..12].copy_from_slice(&self.reserved1.to_le_bytes());
        out[12..16].copy_from_slice(&self.doc_count.to_le_bytes());
        out[16..24].copy_from_slice(&self.point_count.to_le_bytes());
        out[24..32].copy_from_slice(&self.min_packed);
        out[32..40].copy_from_slice(&self.max_packed);
        out[40..48].copy_from_slice(&self.inner_offset.to_le_bytes());
        out[48..56].copy_from_slice(&self.inner_len.to_le_bytes());
        out[56..64].copy_from_slice(&self.leaves_offset.to_le_bytes());
        out[64..72].copy_from_slice(&self.leaves_len.to_le_bytes());
        out[72..80].copy_from_slice(&self.field_xxh3_64.to_le_bytes());
        out
    }

    /// Parses and validates an 80-byte Little-Endian [`BkdFieldDirEntry`].
    pub fn decode_slice(bytes: &[u8]) -> Result<Self, BkdError> {
        if bytes.len() < BKD_FIELD_DIR_ENTRY_LEN {
            return Err(BkdError::TruncatedData {
                context: "BkdFieldDirEntry",
                expected: BKD_FIELD_DIR_ENTRY_LEN,
                actual: bytes.len(),
            });
        }
        let b = &bytes[..BKD_FIELD_DIR_ENTRY_LEN];
        let field_id = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
        let key_kind = b[4];
        let num_dims = b[5];
        let bytes_per_dim = b[6];
        if let Ok(_k1) = BkdKeyKind::try_from_u8(key_kind) {
            if num_dims != BKD_1D_NUM_DIMS || bytes_per_dim != BKD_1D_BYTES_PER_DIM {
                return Err(BkdError::UnsupportedDimensions {
                    num_dims,
                    bytes_per_dim,
                });
            }
        } else {
            let knd = BkdNdKeyKind::try_from_u8(key_kind)?;
            if !knd.supports_dimensions(num_dims, bytes_per_dim) {
                return Err(BkdError::UnsupportedDimensions {
                    num_dims,
                    bytes_per_dim,
                });
            }
        }
        let reserved0 = b[7];
        let max_points_in_leaf = u16::from_le_bytes([b[8], b[9]]);
        let reserved1 = u16::from_le_bytes([b[10], b[11]]);
        if reserved0 != 0 || reserved1 != 0 {
            return Err(BkdError::NonZeroReserved {
                context: "BkdFieldDirEntry",
            });
        }
        if max_points_in_leaf == 0 {
            return Err(BkdError::InvalidFieldBounds {
                field_id,
                reason: "max_points_in_leaf must be >= 1",
            });
        }
        let doc_count = u32::from_le_bytes([b[12], b[13], b[14], b[15]]);
        let point_count = u64::from_le_bytes(b[16..24].try_into().expect("fixed 8-byte slice"));
        let min_packed: [u8; BKD_KEY_BYTES_1D] =
            b[24..32].try_into().expect("fixed 8-byte min_packed");
        let max_packed: [u8; BKD_KEY_BYTES_1D] =
            b[32..40].try_into().expect("fixed 8-byte max_packed");
        let inner_offset = u64::from_le_bytes(b[40..48].try_into().expect("fixed 8-byte slice"));
        let inner_len = u64::from_le_bytes(b[48..56].try_into().expect("fixed 8-byte slice"));
        let leaves_offset = u64::from_le_bytes(b[56..64].try_into().expect("fixed 8-byte slice"));
        let leaves_len = u64::from_le_bytes(b[64..72].try_into().expect("fixed 8-byte slice"));
        let field_xxh3_64 = u64::from_le_bytes(b[72..80].try_into().expect("fixed 8-byte slice"));

        if u64::from(doc_count) > point_count {
            return Err(BkdError::InvalidFieldBounds {
                field_id,
                reason: "doc_count exceeds point_count",
            });
        }
        if point_count > 0
            && num_dims == BKD_1D_NUM_DIMS
            && bytes_per_dim == BKD_1D_BYTES_PER_DIM
            && u64::from_be_bytes(min_packed) > u64::from_be_bytes(max_packed)
        {
            return Err(BkdError::InvalidFieldBounds {
                field_id,
                reason: "min_packed exceeds max_packed",
            });
        }
        Ok(Self {
            field_id,
            key_kind,
            num_dims,
            bytes_per_dim,
            reserved0,
            max_points_in_leaf,
            reserved1,
            doc_count,
            point_count,
            min_packed,
            max_packed,
            inner_offset,
            inner_len,
            leaves_offset,
            leaves_len,
            field_xxh3_64,
        })
    }
}

/// 16-byte Little-Endian header at the start of every 64B-aligned BKD leaf block.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BkdLeafHeader {
    /// Number of points stored in this leaf (`1..=max_points_in_leaf`).
    pub point_count: u16,
    /// Shared leading byte count across all encoded 8-byte keys in this leaf (`0..=8`).
    pub common_prefix_len: u8,
    /// Reserved flags byte (must be `0` in format version `1`).
    pub flags: u8,
    /// Smallest `doc_id` stored in this leaf.
    pub min_doc_id: u32,
    /// Largest `doc_id` stored in this leaf.
    pub max_doc_id: u32,
    /// Byte length of the encoded `doc_id` stream immediately following this header.
    pub doc_stream_len: u32,
}

impl BkdLeafHeader {
    /// Serializes this leaf header into its 16-byte Little-Endian wire representation.
    #[must_use]
    pub fn to_le_bytes(&self) -> [u8; BKD_LEAF_HEADER_LEN] {
        let mut out = [0u8; BKD_LEAF_HEADER_LEN];
        out[0..2].copy_from_slice(&self.point_count.to_le_bytes());
        out[2] = self.common_prefix_len;
        out[3] = self.flags;
        out[4..8].copy_from_slice(&self.min_doc_id.to_le_bytes());
        out[8..12].copy_from_slice(&self.max_doc_id.to_le_bytes());
        out[12..16].copy_from_slice(&self.doc_stream_len.to_le_bytes());
        out
    }

    /// Parses and validates a 16-byte Little-Endian [`BkdLeafHeader`] for 1D 8-byte keys.
    pub fn decode_slice(bytes: &[u8]) -> Result<Self, BkdError> {
        Self::decode_slice_for_key_len(bytes, BKD_KEY_BYTES_1D)
    }

    /// Parses and validates a 16-byte Little-Endian [`BkdLeafHeader`] for an explicit key width.
    pub fn decode_slice_for_key_len(bytes: &[u8], key_bytes: usize) -> Result<Self, BkdError> {
        if bytes.len() < BKD_LEAF_HEADER_LEN {
            return Err(BkdError::TruncatedData {
                context: "BkdLeafHeader",
                expected: BKD_LEAF_HEADER_LEN,
                actual: bytes.len(),
            });
        }
        let b = &bytes[..BKD_LEAF_HEADER_LEN];
        let point_count = u16::from_le_bytes([b[0], b[1]]);
        let common_prefix_len = b[2];
        let flags = b[3];
        let min_doc_id = u32::from_le_bytes([b[4], b[5], b[6], b[7]]);
        let max_doc_id = u32::from_le_bytes([b[8], b[9], b[10], b[11]]);
        let doc_stream_len = u32::from_le_bytes([b[12], b[13], b[14], b[15]]);

        if point_count == 0 {
            return Err(BkdError::CorruptLeaf {
                reason: "leaf point_count must be >= 1".to_owned(),
            });
        }
        if usize::from(common_prefix_len) > key_bytes {
            return Err(BkdError::CorruptLeaf {
                reason: format!(
                    "invalid common_prefix_len {common_prefix_len} (expected 0..={key_bytes})"
                ),
            });
        }
        if flags != 0 {
            return Err(BkdError::CorruptLeaf {
                reason: format!("non-zero leaf header flags {flags:#04x}"),
            });
        }
        if min_doc_id > max_doc_id {
            return Err(BkdError::CorruptLeaf {
                reason: format!("min_doc_id ({min_doc_id}) exceeds max_doc_id ({max_doc_id})"),
            });
        }
        Ok(Self {
            point_count,
            common_prefix_len,
            flags,
            min_doc_id,
            max_doc_id,
            doc_stream_len,
        })
    }
}

/// Structured errors returned by Section 5 (`BKD_POINTS`) encoding, validation, and queries.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BkdError {
    /// Invalid builder or format configuration parameter.
    InvalidConfig {
        /// Human-readable reason.
        reason: String,
    },
    /// Attempted to add the same `field_id` more than once.
    DuplicateField {
        /// Conflicting field identifier.
        field_id: FieldId,
    },
    /// Attempted to insert a value with a method incompatible with the field's [`BkdKeyKind`].
    KeyKindMismatch {
        /// Field identifier.
        field_id: FieldId,
        /// Configured key kind for the field.
        expected: BkdKeyKind,
        /// Key kind supplied by the caller.
        actual: BkdKeyKind,
    },
    /// Supplied `doc_id` exceeded `MAX_QSEG_DOC_COUNT` (`i32::MAX`).
    DocIdExceedsLimit {
        /// Invalid document identifier.
        doc_id: u32,
    },
    /// Decoded `doc_id` exceeded the output [`quorix_common::FixedBitset`] capacity.
    DocIdOutOfBounds {
        /// Document identifier encountered in a leaf.
        doc_id: u32,
        /// Output bitset length in bits.
        bitset_len: u32,
    },
    /// `.qseg` bundle did not contain Section 5 (`BKD_POINTS`).
    SectionNotFound,
    /// Input slice was shorter than required for a header, directory, or record.
    TruncatedData {
        /// Structural context being decoded.
        context: &'static str,
        /// Minimum expected byte count.
        expected: usize,
        /// Actual available byte count.
        actual: usize,
    },
    /// Section magic bytes did not match [`BKD_SECTION_MAGIC`].
    InvalidMagic {
        /// Actual magic bytes observed.
        found: [u8; 4],
    },
    /// Section format version was unsupported.
    UnsupportedFormatVersion {
        /// Actual version observed.
        found: u16,
    },
    /// Reserved header or directory field contained non-zero bytes.
    NonZeroReserved {
        /// Structural context containing non-zero reserved bytes.
        context: &'static str,
    },
    /// Section header Castagnoli CRC32C check failed.
    HeaderCrcMismatch {
        /// Checksum recorded in header.
        expected: u32,
        /// Recomputed checksum.
        actual: u32,
    },
    /// Directory entry carried an unrecognized `key_kind` byte.
    UnsupportedKeyKind {
        /// Raw discriminant byte observed.
        raw: u8,
    },
    /// Directory entry used dimensions unsupported by the 1D layout (`num_dims != 1` or `bytes_per_dim != 8`).
    UnsupportedDimensions {
        /// Dimension count observed.
        num_dims: u8,
        /// Bytes per dimension observed.
        bytes_per_dim: u8,
    },
    /// Directory entries were not strictly sorted by `field_id` ascending.
    UnsortedFieldDirectory {
        /// Previous `field_id`.
        prev: u32,
        /// Out-of-order or duplicate `field_id`.
        next: u32,
    },
    /// Field directory metadata or section byte spans were invalid.
    InvalidFieldBounds {
        /// Field identifier.
        field_id: u32,
        /// Human-readable reason.
        reason: &'static str,
    },
    /// Streaming `XXH3-64` checksum over a field's inner index and leaves failed.
    FieldChecksumMismatch {
        /// Field identifier.
        field_id: FieldId,
        /// Checksum recorded in directory.
        expected: u64,
        /// Recomputed checksum.
        actual: u64,
    },
    /// Field inner binary tree or leaf offset table was structurally invalid.
    CorruptInnerTree {
        /// Field identifier.
        field_id: FieldId,
        /// Human-readable reason.
        reason: String,
    },
    /// Leaf block header, doc stream, or suffix payload was structurally invalid.
    CorruptLeaf {
        /// Human-readable reason.
        reason: String,
    },
    /// Error propagated from [`crate::postings::Bp128Codec`].
    Bp128(Bp128Error),
    /// Error propagated from LEB128 varint decoding.
    Varint(VarintError),
    /// Size or offset calculation overflowed integer limits.
    LayoutOverflow {
        /// Description of the overflowing calculation.
        reason: &'static str,
    },
    /// Invalid CIDR prefix length for an IPv4 or IPv6 address.
    InvalidCidrPrefix {
        /// Whether the address was IPv6 (`true`) or IPv4 (`false`).
        is_ipv6: bool,
        /// Supplied prefix length.
        prefix_len: u8,
    },
    /// Invalid geographic or Cartesian coordinate value (e.g. NaN, Inf, or out-of-range lat/lon).
    InvalidCoordinate {
        /// Human-readable reason.
        reason: String,
    },
    /// Failed to parse a GeoJSON or WKT geometry string.
    GeometryParseError {
        /// Human-readable parse error.
        reason: String,
    },
    /// Attempted to insert or query a ND field with an incompatible [`BkdNdKeyKind`].
    NdKeyKindMismatch {
        /// Field identifier.
        field_id: FieldId,
        /// Configured key kind for the field.
        expected: BkdNdKeyKind,
        /// Key kind supplied by the caller.
        actual: BkdNdKeyKind,
    },
}

impl fmt::Display for BkdError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig { reason } => write!(f, "invalid BKD config: {reason}"),
            Self::DuplicateField { field_id } => {
                write!(f, "duplicate BKD field_id {field_id}")
            }
            Self::KeyKindMismatch {
                field_id,
                expected,
                actual,
            } => write!(
                f,
                "BKD key kind mismatch for field {field_id}: expected {expected}, got {actual}"
            ),
            Self::DocIdExceedsLimit { doc_id } => {
                write!(f, "BKD doc_id {doc_id} exceeds MAX_QSEG_DOC_COUNT")
            }
            Self::DocIdOutOfBounds { doc_id, bitset_len } => {
                write!(
                    f,
                    "BKD doc_id {doc_id} out of bounds for FixedBitset of length {bitset_len}"
                )
            }
            Self::SectionNotFound => {
                write!(
                    f,
                    "qseg bundle missing section {:?}",
                    SectionKind::BkdPoints
                )
            }
            Self::TruncatedData {
                context,
                expected,
                actual,
            } => write!(
                f,
                "truncated BKD {context}: expected at least {expected} bytes, got {actual}"
            ),
            Self::InvalidMagic { found } => {
                write!(
                    f,
                    "invalid BKD section magic {found:?}; expected {BKD_SECTION_MAGIC:?}"
                )
            }
            Self::UnsupportedFormatVersion { found } => {
                write!(
                    f,
                    "unsupported BKD format_version {found}; expected {BKD_FORMAT_VERSION}"
                )
            }
            Self::NonZeroReserved { context } => {
                write!(f, "non-zero reserved bytes in {context}")
            }
            Self::HeaderCrcMismatch { expected, actual } => write!(
                f,
                "BKD header CRC32C mismatch: expected {expected:#010x}, actual {actual:#010x}"
            ),
            Self::UnsupportedKeyKind { raw } => {
                write!(f, "unsupported BKD key_kind byte {raw}")
            }
            Self::UnsupportedDimensions {
                num_dims,
                bytes_per_dim,
            } => write!(
                f,
                "unsupported BKD dimensions (num_dims={num_dims}, bytes_per_dim={bytes_per_dim}); requires (1, 8)"
            ),
            Self::UnsortedFieldDirectory { prev, next } => write!(
                f,
                "BKD field directory not strictly sorted: prev={prev}, next={next}"
            ),
            Self::InvalidFieldBounds { field_id, reason } => {
                write!(f, "invalid BKD field bounds for field {field_id}: {reason}")
            }
            Self::FieldChecksumMismatch {
                field_id,
                expected,
                actual,
            } => write!(
                f,
                "BKD field {field_id} XXH3-64 mismatch: expected {expected:#018x}, actual {actual:#018x}"
            ),
            Self::CorruptInnerTree { field_id, reason } => {
                write!(f, "corrupt BKD inner tree for field {field_id}: {reason}")
            }
            Self::CorruptLeaf { reason } => write!(f, "corrupt BKD leaf: {reason}"),
            Self::Bp128(err) => write!(f, "BKD SIMD-BP128 error: {err}"),
            Self::Varint(err) => write!(f, "BKD varint error: {err}"),
            Self::LayoutOverflow { reason } => write!(f, "BKD layout overflow: {reason}"),
            Self::InvalidCidrPrefix {
                is_ipv6,
                prefix_len,
            } => write!(
                f,
                "invalid {} CIDR prefix length {prefix_len}",
                if *is_ipv6 { "IPv6" } else { "IPv4" }
            ),
            Self::InvalidCoordinate { reason } => write!(f, "invalid coordinate: {reason}"),
            Self::GeometryParseError { reason } => write!(f, "geometry parse error: {reason}"),
            Self::NdKeyKindMismatch {
                field_id,
                expected,
                actual,
            } => write!(
                f,
                "BKD ND key kind mismatch for field {field_id}: expected {expected}, got {actual}"
            ),
        }
    }
}

impl Error for BkdError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Bp128(err) => Some(err),
            Self::Varint(err) => Some(err),
            _ => None,
        }
    }
}

impl From<Bp128Error> for BkdError {
    fn from(err: Bp128Error) -> Self {
        Self::Bp128(err)
    }
}

impl From<VarintError> for BkdError {
    fn from(err: VarintError) -> Self {
        Self::Varint(err)
    }
}

impl From<BkdError> for QuorixError {
    fn from(err: BkdError) -> Self {
        match err {
            BkdError::InvalidConfig { .. }
            | BkdError::DuplicateField { .. }
            | BkdError::KeyKindMismatch { .. }
            | BkdError::DocIdExceedsLimit { .. }
            | BkdError::DocIdOutOfBounds { .. }
            | BkdError::LayoutOverflow { .. }
            | BkdError::InvalidCidrPrefix { .. }
            | BkdError::InvalidCoordinate { .. }
            | BkdError::GeometryParseError { .. }
            | BkdError::NdKeyKindMismatch { .. } => Self::IllegalArgument {
                reason: err.to_string(),
            },
            BkdError::Bp128(inner) => inner.into(),
            BkdError::Varint(inner) => inner.into(),
            BkdError::SectionNotFound
            | BkdError::TruncatedData { .. }
            | BkdError::InvalidMagic { .. }
            | BkdError::UnsupportedFormatVersion { .. }
            | BkdError::NonZeroReserved { .. }
            | BkdError::HeaderCrcMismatch { .. }
            | BkdError::UnsupportedKeyKind { .. }
            | BkdError::UnsupportedDimensions { .. }
            | BkdError::UnsortedFieldDirectory { .. }
            | BkdError::InvalidFieldBounds { .. }
            | BkdError::FieldChecksumMismatch { .. }
            | BkdError::CorruptInnerTree { .. }
            | BkdError::CorruptLeaf { .. } => Self::StorageCorruption {
                reason: err.to_string(),
                caused_by: None,
            },
        }
    }
}
