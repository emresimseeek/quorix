//! Binary format definitions, fixed 4KB sector packing geometry, and header/footer/trailer
//! codecs for `O_DIRECT`-only `.qvec` files.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`, zero `unsafe` blocks). All multi-byte fields
//! are strictly Little-Endian.

use std::fmt;

use quorix_common::{KnnDataType, KnnEngine, KnnSpaceType, QuorixError, QuorixResult};
use quorix_storage::{PAGE_SIZE, crc32c};

use crate::DistanceMetric;
use crate::f16::{f16_bits_to_f32, f32_to_f16_bits};
use crate::scoring::ScoreTransform;

/// 12-byte magic prefixing every `.qvec` header sector (`0..12`).
pub const QVEC_MAGIC: [u8; 12] = *b"QUORIX_VEC\x00\x01";

/// Active `.qvec` header and footer format version.
pub const QVEC_FORMAT_VERSION: u16 = 1;

/// Fixed byte size of the `.qvec` binary header inside sector 0 (`64 B`).
pub const QVEC_HEADER_LEN: usize = 64;

/// Fixed byte size of each `.qvec` sector (`4096 B`, matching `PAGE_SIZE`).
pub const QVEC_SECTOR_SIZE: usize = PAGE_SIZE;

/// Fixed byte size of the `.qvec` trailer at `EOF - 64..EOF` (`64 B`).
pub const QVEC_TRAILER_LEN: usize = 64;

/// 4-byte magic inside the `.qvec` trailer (`[12..16]`).
pub const QVEC_TRAILER_MAGIC: [u8; 4] = *b"QVEN";

/// 4-byte magic prefixing the `.qvec` footer payload.
pub const QVEC_FOOTER_MAGIC: [u8; 4] = *b"QVFT";

/// Byte length of the `.qvec` footer header (`16 B`).
pub const QVEC_FOOTER_HEADER_LEN: usize = 16;

/// Byte length of each serialized [`QvecFieldMeta`] record in the footer (`80 B`).
pub const QVEC_FIELD_META_LEN: usize = 80;

/// Sentinel value padding unused neighbor slots in fixed-size `.qvec` node records.
///
/// Valid because segment-local node/doc IDs are strictly bounded by `i32::MAX`.
pub const QVEC_EMPTY_NEIGHBOR: u32 = u32::MAX;

/// Minimum valid `.qvec` file length: sector 0 (header) + sector 1 (footer + trailer).
pub const QVEC_MIN_FILE_LEN: u64 = (QVEC_SECTOR_SIZE as u64) * 2;

/// Maximum permitted `.qvec` footer payload length (`64 MiB`).
pub const MAX_QVEC_FOOTER_LEN: u32 = 64 * 1024 * 1024;

/// Maximum valid node/doc ID stored inside `.qvec` neighbor lists (`i32::MAX`).
pub const QVEC_MAX_DOC_ID: u32 = i32::MAX as u32;

/// Vector element encoding inside a `.qvec` node record.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum QvecVectorEncoding {
    /// IEEE 754 binary16 (`2` bytes per element) via [`crate::f16::f32_to_f16_bits`].
    Fp16 = 1,
    /// IEEE 754 binary32 little-endian (`4` bytes per element).
    Fp32 = 2,
}

impl QvecVectorEncoding {
    /// Byte width of one vector element.
    #[must_use]
    pub const fn elem_bytes(self) -> usize {
        match self {
            Self::Fp16 => 2,
            Self::Fp32 => 4,
        }
    }

    /// Decodes a raw encoding tag byte.
    pub fn from_u8(tag: u8) -> Result<Self, QvecFormatError> {
        match tag {
            1 => Ok(Self::Fp16),
            2 => Ok(Self::Fp32),
            other => Err(QvecFormatError::InvalidFormat(format!(
                "unknown .qvec vector encoding tag {other}"
            ))),
        }
    }
}

/// Exact fixed-size 4KB sector packing geometry for one `.qvec` field.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QvecSectorLayout {
    /// Vector dimension.
    pub dim: usize,
    /// Fixed neighbor list slot count per node.
    pub max_degree: usize,
    /// Element encoding (`Fp16` or `Fp32`).
    pub encoding: QvecVectorEncoding,
    /// Exact byte size of one node record: `dim * elem_bytes + max_degree * 4`.
    pub node_bytes: usize,
    /// Number of complete nodes packed inside a single 4KB sector (`>= 1`).
    pub nodes_per_sector: usize,
    /// Number of 4KB sectors occupied by one node (`1` when `node_bytes <= 4096`).
    pub sectors_per_node: usize,
}

impl QvecSectorLayout {
    /// Computes the exact fixed-size sector layout for `(dim, max_degree, encoding)`.
    ///
    /// Guarantees ZERO inline variable-length metadata tags and ZERO cross-sector splits for
    /// single-sector nodes (`node_bytes <= 4096`).
    pub fn compute(
        dim: usize,
        max_degree: usize,
        encoding: QvecVectorEncoding,
    ) -> Result<Self, QvecFormatError> {
        if dim == 0 {
            return Err(QvecFormatError::InvalidArgument(
                ".qvec vector dimension must be greater than zero".to_owned(),
            ));
        }
        let vec_bytes = dim.checked_mul(encoding.elem_bytes()).ok_or_else(|| {
            QvecFormatError::InvalidArgument(".qvec vector byte size overflow".to_owned())
        })?;
        let neighbor_bytes = max_degree.checked_mul(4).ok_or_else(|| {
            QvecFormatError::InvalidArgument(".qvec neighbor byte size overflow".to_owned())
        })?;
        let node_bytes = vec_bytes.checked_add(neighbor_bytes).ok_or_else(|| {
            QvecFormatError::InvalidArgument(".qvec node byte size overflow".to_owned())
        })?;
        let _ = u32::try_from(node_bytes).map_err(|_| {
            QvecFormatError::InvalidArgument(".qvec node_bytes exceeds u32::MAX".to_owned())
        })?;

        let (nodes_per_sector, sectors_per_node) = if node_bytes <= QVEC_SECTOR_SIZE {
            (QVEC_SECTOR_SIZE / node_bytes, 1)
        } else {
            (1, node_bytes.div_ceil(QVEC_SECTOR_SIZE))
        };

        Ok(Self {
            dim,
            max_degree,
            encoding,
            node_bytes,
            nodes_per_sector,
            sectors_per_node,
        })
    }

    /// Total 4KB sectors required to store `node_count` nodes.
    #[must_use]
    pub const fn sector_count(self, node_count: usize) -> u64 {
        if self.node_bytes <= QVEC_SECTOR_SIZE {
            node_count.div_ceil(self.nodes_per_sector) as u64
        } else {
            (node_count as u64) * (self.sectors_per_node as u64)
        }
    }

    /// Returns `(relative_sector_index, byte_offset_within_sector)` for `node_id`.
    #[must_use]
    pub const fn node_location(self, node_id: u32) -> (u64, usize) {
        if self.node_bytes <= QVEC_SECTOR_SIZE {
            let nps = self.nodes_per_sector as u64;
            let sector = (node_id as u64) / nps;
            let slot = ((node_id as u64) % nps) as usize;
            (sector, slot * self.node_bytes)
        } else {
            ((node_id as u64) * (self.sectors_per_node as u64), 0)
        }
    }

    /// Encodes a single node's vector and neighbor IDs into `dst` (exact length `self.node_bytes`).
    pub fn encode_node_into(
        self,
        vector: &[f32],
        neighbors: &[u32],
        dst: &mut [u8],
    ) -> Result<(), QvecFormatError> {
        if vector.len() != self.dim {
            return Err(QvecFormatError::InvalidArgument(format!(
                "vector dim mismatch: expected {}, got {}",
                self.dim,
                vector.len()
            )));
        }
        if neighbors.len() > self.max_degree {
            return Err(QvecFormatError::InvalidArgument(format!(
                "neighbor count {} exceeds max_degree {}",
                neighbors.len(),
                self.max_degree
            )));
        }
        if dst.len() != self.node_bytes {
            return Err(QvecFormatError::InvalidArgument(format!(
                "destination buffer length {} does not match node_bytes {}",
                dst.len(),
                self.node_bytes
            )));
        }

        let elem_bytes = self.encoding.elem_bytes();
        let vec_bytes_len = self.dim * elem_bytes;
        match self.encoding {
            QvecVectorEncoding::Fp16 => {
                for (i, &val) in vector.iter().enumerate() {
                    let bits = f32_to_f16_bits(val);
                    dst[i * 2..i * 2 + 2].copy_from_slice(&bits.to_le_bytes());
                }
            }
            QvecVectorEncoding::Fp32 => {
                for (i, &val) in vector.iter().enumerate() {
                    dst[i * 4..i * 4 + 4].copy_from_slice(&val.to_le_bytes());
                }
            }
        }

        for slot in 0..self.max_degree {
            let off = vec_bytes_len + slot * 4;
            let raw = neighbors.get(slot).copied().unwrap_or(QVEC_EMPTY_NEIGHBOR);
            dst[off..off + 4].copy_from_slice(&raw.to_le_bytes());
        }
        Ok(())
    }

    /// Decodes a single fixed-size node record from `src` (length >= `self.node_bytes`).
    pub fn decode_node(self, node_id: u32, src: &[u8]) -> Result<QvecNodeRecord, QvecFormatError> {
        if src.len() < self.node_bytes {
            return Err(QvecFormatError::InvalidFormat(format!(
                "truncated node record: expected {} bytes, got {}",
                self.node_bytes,
                src.len()
            )));
        }
        let elem_bytes = self.encoding.elem_bytes();
        let vec_bytes_len = self.dim * elem_bytes;
        let mut vector = Vec::with_capacity(self.dim);
        match self.encoding {
            QvecVectorEncoding::Fp16 => {
                for chunk in src[..vec_bytes_len].as_chunks::<2>().0 {
                    let bits = u16::from_le_bytes(*chunk);
                    vector.push(f16_bits_to_f32(bits));
                }
            }
            QvecVectorEncoding::Fp32 => {
                for chunk in src[..vec_bytes_len].as_chunks::<4>().0 {
                    vector.push(f32::from_le_bytes(*chunk));
                }
            }
        }

        let mut neighbors = Vec::with_capacity(self.max_degree);
        let neighbor_slice = &src[vec_bytes_len..self.node_bytes];
        for chunk in neighbor_slice.as_chunks::<4>().0 {
            neighbors.push(u32::from_le_bytes(*chunk));
        }

        Ok(QvecNodeRecord {
            node_id,
            vector,
            neighbors,
        })
    }
}

/// Decoded node record read directly from a `.qvec` 4KB sector.
#[derive(Debug, Clone, PartialEq)]
pub struct QvecNodeRecord {
    /// Field-local node ID.
    pub node_id: u32,
    /// Decoded FP32 vector (lossless for `Fp32`, exact binary16 widen for `Fp16`).
    pub vector: Vec<f32>,
    /// Fixed-length neighbor array (`max_degree` entries, unused slots set to [`QVEC_EMPTY_NEIGHBOR`]).
    pub neighbors: Vec<u32>,
}

impl QvecNodeRecord {
    /// Iterates over populated neighbor IDs, stopping at [`QVEC_EMPTY_NEIGHBOR`] sentinels.
    pub fn active_neighbors(&self) -> impl Iterator<Item = u32> + '_ {
        self.neighbors
            .iter()
            .copied()
            .filter(|&id| id != QVEC_EMPTY_NEIGHBOR)
    }
}

/// Fixed 64-byte `.qvec` header stored at the beginning of sector 0 (zero-padded to 4096 B).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QvecHeader {
    /// 12-byte magic (`QVEC_MAGIC`).
    pub magic: [u8; 12],
    /// Format version (`QVEC_FORMAT_VERSION`).
    pub format_version: u16,
    /// Reserved flags (`0`).
    pub flags: u16,
    /// Owning segment ULID bytes (big-endian 16 B).
    pub segment_ulid: [u8; 16],
    /// Number of vector fields stored in this `.qvec` file.
    pub field_count: u32,
    /// Fixed sector size in bytes (`QVEC_SECTOR_SIZE == 4096`).
    pub sector_size: u32,
    /// CRC32C checksum over bytes `0..60`.
    pub header_crc32: u32,
}

impl QvecHeader {
    /// Constructs a new header with the computed CRC32C checksum.
    #[must_use]
    pub fn new(segment_ulid: [u8; 16], field_count: u32) -> Self {
        let mut header = Self {
            magic: QVEC_MAGIC,
            format_version: QVEC_FORMAT_VERSION,
            flags: 0,
            segment_ulid,
            field_count,
            sector_size: QVEC_SECTOR_SIZE as u32,
            header_crc32: 0,
        };
        let encoded = header.encode();
        header.header_crc32 =
            u32::from_le_bytes([encoded[60], encoded[61], encoded[62], encoded[63]]);
        header
    }

    /// Encodes the header into exactly 64 Little-Endian bytes with computed CRC32C.
    #[must_use]
    pub fn encode(&self) -> [u8; QVEC_HEADER_LEN] {
        let mut out = [0u8; QVEC_HEADER_LEN];
        out[0..12].copy_from_slice(&self.magic);
        out[12..14].copy_from_slice(&self.format_version.to_le_bytes());
        out[14..16].copy_from_slice(&self.flags.to_le_bytes());
        out[16..32].copy_from_slice(&self.segment_ulid);
        out[32..36].copy_from_slice(&self.field_count.to_le_bytes());
        out[36..40].copy_from_slice(&self.sector_size.to_le_bytes());
        // out[40..60] reserved zeroed.
        let crc = crc32c(&out[0..60]);
        out[60..64].copy_from_slice(&crc.to_le_bytes());
        out
    }

    /// Decodes and validates the 64-byte `.qvec` header.
    pub fn decode(bytes: &[u8]) -> Result<Self, QvecFormatError> {
        if bytes.len() < QVEC_HEADER_LEN {
            return Err(QvecFormatError::InvalidFormat(format!(
                ".qvec header too short: {} < {QVEC_HEADER_LEN}",
                bytes.len()
            )));
        }
        let magic: [u8; 12] = bytes[0..12].try_into().expect("12-byte magic");
        if magic != QVEC_MAGIC {
            return Err(QvecFormatError::BadHeaderMagic(magic));
        }
        let format_version = u16::from_le_bytes([bytes[12], bytes[13]]);
        if format_version != QVEC_FORMAT_VERSION {
            return Err(QvecFormatError::UnsupportedVersion(format_version));
        }
        let flags = u16::from_le_bytes([bytes[14], bytes[15]]);
        let segment_ulid: [u8; 16] = bytes[16..32].try_into().expect("16-byte ulid");
        let field_count = u32::from_le_bytes([bytes[32], bytes[33], bytes[34], bytes[35]]);
        let sector_size = u32::from_le_bytes([bytes[36], bytes[37], bytes[38], bytes[39]]);
        if sector_size != QVEC_SECTOR_SIZE as u32 {
            return Err(QvecFormatError::InvalidSectorSize(sector_size));
        }
        let stored_crc = u32::from_le_bytes([bytes[60], bytes[61], bytes[62], bytes[63]]);
        let actual_crc = crc32c(&bytes[0..60]);
        if stored_crc != actual_crc {
            return Err(QvecFormatError::HeaderCrcMismatch {
                expected: stored_crc,
                actual: actual_crc,
            });
        }
        Ok(Self {
            magic,
            format_version,
            flags,
            segment_ulid,
            field_count,
            sector_size,
            header_crc32: stored_crc,
        })
    }
}

/// Fixed 64-byte `.qvec` trailer stored at `EOF - 64..EOF`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QvecTrailer {
    /// 4KB-aligned byte offset of the footer payload.
    pub footer_offset: u64,
    /// Byte length of the footer payload.
    pub footer_len: u32,
    /// 4-byte end magic (`QVEC_TRAILER_MAGIC == *b"QVEN"`).
    pub magic_end: [u8; 4],
    /// XXH3-64 checksum of `file[footer_offset..footer_offset + footer_len]`.
    pub footer_xxh3_64: u64,
    /// XXH3-128 checksum of `file[0..EOF - 16]`.
    pub file_xxh3_128: u128,
}

impl QvecTrailer {
    /// Encodes the trailer into exactly 64 Little-Endian bytes.
    #[must_use]
    pub fn encode(&self) -> [u8; QVEC_TRAILER_LEN] {
        let mut out = [0u8; QVEC_TRAILER_LEN];
        out[0..8].copy_from_slice(&self.footer_offset.to_le_bytes());
        out[8..12].copy_from_slice(&self.footer_len.to_le_bytes());
        out[12..16].copy_from_slice(&self.magic_end);
        out[16..24].copy_from_slice(&self.footer_xxh3_64.to_le_bytes());
        // out[24..48] reserved zeroed.
        out[48..64].copy_from_slice(&self.file_xxh3_128.to_le_bytes());
        out
    }

    /// Decodes and validates the 64-byte `.qvec` trailer and footer bounds against `file_len`.
    pub fn decode(bytes: &[u8], file_len: u64) -> Result<Self, QvecFormatError> {
        if bytes.len() < QVEC_TRAILER_LEN {
            return Err(QvecFormatError::InvalidFormat(format!(
                ".qvec trailer too short: {} < {QVEC_TRAILER_LEN}",
                bytes.len()
            )));
        }
        let footer_offset = u64::from_le_bytes(bytes[0..8].try_into().expect("8-byte offset"));
        let footer_len = u32::from_le_bytes(bytes[8..12].try_into().expect("4-byte len"));
        let magic_end: [u8; 4] = bytes[12..16].try_into().expect("4-byte magic_end");
        if magic_end != QVEC_TRAILER_MAGIC {
            return Err(QvecFormatError::BadTrailerMagic(magic_end));
        }
        let footer_xxh3_64 = u64::from_le_bytes(bytes[16..24].try_into().expect("8-byte xxh3_64"));
        let file_xxh3_128 =
            u128::from_le_bytes(bytes[48..64].try_into().expect("16-byte xxh3_128"));

        let trailer_offset = file_len.saturating_sub(QVEC_TRAILER_LEN as u64);
        let footer_end = footer_offset.checked_add(u64::from(footer_len));
        if footer_offset < QVEC_SECTOR_SIZE as u64
            || !footer_offset.is_multiple_of(QVEC_SECTOR_SIZE as u64)
            || footer_len < QVEC_FOOTER_HEADER_LEN as u32
            || footer_len > MAX_QVEC_FOOTER_LEN
            || footer_end.is_none_or(|end| end > trailer_offset)
        {
            return Err(QvecFormatError::InvalidFooterBounds {
                footer_offset,
                footer_len,
                file_len,
            });
        }

        Ok(Self {
            footer_offset,
            footer_len,
            magic_end,
            footer_xxh3_64,
            file_xxh3_128,
        })
    }
}

/// Per-field metadata persisted inside the `.qvec` footer (zero inline tags in data sectors).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QvecFieldMeta {
    /// Stable field identifier.
    pub field_id: u32,
    /// Vector dimension.
    pub dim: u32,
    /// Fixed neighbor slot count per node.
    pub max_degree: u32,
    /// Total number of nodes stored for this field.
    pub node_count: u32,
    /// Entry-point / medoid node ID (`0` when empty).
    pub medoid_node_id: u32,
    /// Vector element encoding (`Fp16` or `Fp32`).
    pub encoding: QvecVectorEncoding,
    /// Internal distance metric.
    pub metric: DistanceMetric,
    /// Optional OpenSearch 3.10.1 score transform.
    pub score_transform: Option<ScoreTransform>,
    /// Starting 4KB sector index for this field's packed node data.
    pub data_start_sector: u64,
    /// Number of contiguous 4KB sectors occupied by this field's node data.
    pub sector_count: u64,
    /// Fixed byte size per node record.
    pub node_bytes: u32,
    /// Number of nodes packed into each 4KB sector (`>= 1`).
    pub nodes_per_sector: u32,
    /// Number of 4KB sectors spanned by a single node (`1` when `node_bytes <= 4096`).
    pub sectors_per_node: u32,
    /// Relative byte offset of the `doc_ids` LE `u32` array inside the footer.
    pub doc_id_table_offset: u64,
    /// Byte length of the `doc_ids` array inside the footer (`node_count * 4`).
    pub doc_id_table_len: u64,
    /// XXH3-64 checksum over this field's packed data sectors (`data_start_sector..+sector_count`).
    pub field_data_xxh3_64: u64,
}

impl QvecFieldMeta {
    /// Reconstructs the validated [`QvecSectorLayout`] for this field.
    pub fn layout(&self) -> Result<QvecSectorLayout, QvecFormatError> {
        let computed =
            QvecSectorLayout::compute(self.dim as usize, self.max_degree as usize, self.encoding)?;
        if computed.node_bytes as u32 != self.node_bytes
            || computed.nodes_per_sector as u32 != self.nodes_per_sector
            || computed.sectors_per_node as u32 != self.sectors_per_node
        {
            return Err(QvecFormatError::InvalidFormat(format!(
                "field {} sector layout mismatch: meta=({}, {}, {}), computed=({}, {}, {})",
                self.field_id,
                self.node_bytes,
                self.nodes_per_sector,
                self.sectors_per_node,
                computed.node_bytes,
                computed.nodes_per_sector,
                computed.sectors_per_node
            )));
        }
        Ok(computed)
    }

    fn encode(&self) -> [u8; QVEC_FIELD_META_LEN] {
        let mut out = [0u8; QVEC_FIELD_META_LEN];
        out[0..4].copy_from_slice(&self.field_id.to_le_bytes());
        out[4..8].copy_from_slice(&self.dim.to_le_bytes());
        out[8..12].copy_from_slice(&self.max_degree.to_le_bytes());
        out[12..16].copy_from_slice(&self.node_count.to_le_bytes());
        out[16..20].copy_from_slice(&self.medoid_node_id.to_le_bytes());
        out[20] = self.encoding as u8;
        out[21] = encode_metric(self.metric);
        out[22..25].copy_from_slice(&encode_score_transform(self.score_transform));
        // out[25..28] reserved zeroed.
        out[28..32].copy_from_slice(&self.node_bytes.to_le_bytes());
        out[32..36].copy_from_slice(&self.nodes_per_sector.to_le_bytes());
        out[36..40].copy_from_slice(&self.sectors_per_node.to_le_bytes());
        out[40..48].copy_from_slice(&self.data_start_sector.to_le_bytes());
        out[48..56].copy_from_slice(&self.sector_count.to_le_bytes());
        out[56..64].copy_from_slice(&self.doc_id_table_offset.to_le_bytes());
        out[64..72].copy_from_slice(&self.doc_id_table_len.to_le_bytes());
        out[72..80].copy_from_slice(&self.field_data_xxh3_64.to_le_bytes());
        out
    }

    fn decode(bytes: &[u8]) -> Result<Self, QvecFormatError> {
        let field_id = u32::from_le_bytes(bytes[0..4].try_into().expect("field_id"));
        let dim = u32::from_le_bytes(bytes[4..8].try_into().expect("dim"));
        let max_degree = u32::from_le_bytes(bytes[8..12].try_into().expect("max_degree"));
        let node_count = u32::from_le_bytes(bytes[12..16].try_into().expect("node_count"));
        let medoid_node_id = u32::from_le_bytes(bytes[16..20].try_into().expect("medoid"));
        let encoding = QvecVectorEncoding::from_u8(bytes[20])?;
        let metric = decode_metric(bytes[21])?;
        let score_transform = decode_score_transform(bytes[22], bytes[23], bytes[24])?;
        let node_bytes = u32::from_le_bytes(bytes[28..32].try_into().expect("node_bytes"));
        let nodes_per_sector =
            u32::from_le_bytes(bytes[32..36].try_into().expect("nodes_per_sector"));
        let sectors_per_node =
            u32::from_le_bytes(bytes[36..40].try_into().expect("sectors_per_node"));
        let data_start_sector =
            u64::from_le_bytes(bytes[40..48].try_into().expect("data_start_sector"));
        let sector_count = u64::from_le_bytes(bytes[48..56].try_into().expect("sector_count"));
        let doc_id_table_offset =
            u64::from_le_bytes(bytes[56..64].try_into().expect("doc_id_table_offset"));
        let doc_id_table_len =
            u64::from_le_bytes(bytes[64..72].try_into().expect("doc_id_table_len"));
        let field_data_xxh3_64 =
            u64::from_le_bytes(bytes[72..80].try_into().expect("field_data_xxh3_64"));

        Ok(Self {
            field_id,
            dim,
            max_degree,
            node_count,
            medoid_node_id,
            encoding,
            metric,
            score_transform,
            data_start_sector,
            sector_count,
            node_bytes,
            nodes_per_sector,
            sectors_per_node,
            doc_id_table_offset,
            doc_id_table_len,
            field_data_xxh3_64,
        })
    }
}

/// Decoded footer containing per-field metadata and compact in-RAM `doc_id` lookup tables.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QvecFooter {
    /// Field metadata entries in file order.
    pub fields: Vec<QvecFieldMeta>,
    /// Compact `node_id -> doc_id` tables aligned 1:1 with `fields`.
    pub doc_ids: Vec<Vec<u32>>,
}

impl QvecFooter {
    /// Encodes the footer and computes exact `doc_id_table_offset` / `doc_id_table_len` fields.
    pub fn encode(&mut self) -> Result<Vec<u8>, QvecFormatError> {
        if self.fields.len() != self.doc_ids.len() {
            return Err(QvecFormatError::InvalidArgument(
                "footer fields and doc_ids length mismatch".to_owned(),
            ));
        }
        let field_count = u32::try_from(self.fields.len()).map_err(|_| {
            QvecFormatError::InvalidArgument("field_count exceeds u32::MAX".to_owned())
        })?;
        let table_start = QVEC_FOOTER_HEADER_LEN + self.fields.len() * QVEC_FIELD_META_LEN;
        let mut total_doc_id_bytes = 0usize;
        for (meta, docs) in self.fields.iter().zip(self.doc_ids.iter()) {
            if docs.len() != meta.node_count as usize {
                return Err(QvecFormatError::InvalidArgument(format!(
                    "field {} doc_ids len {} != node_count {}",
                    meta.field_id,
                    docs.len(),
                    meta.node_count
                )));
            }
            let bytes = docs.len().checked_mul(4).ok_or_else(|| {
                QvecFormatError::InvalidArgument("doc_ids table overflow".to_owned())
            })?;
            total_doc_id_bytes = total_doc_id_bytes.checked_add(bytes).ok_or_else(|| {
                QvecFormatError::InvalidArgument("footer size overflow".to_owned())
            })?;
        }
        let total_len = table_start
            .checked_add(total_doc_id_bytes)
            .ok_or_else(|| QvecFormatError::InvalidArgument("footer size overflow".to_owned()))?;
        if total_len > MAX_QVEC_FOOTER_LEN as usize {
            return Err(QvecFormatError::InvalidArgument(format!(
                "footer length {total_len} exceeds max {MAX_QVEC_FOOTER_LEN}"
            )));
        }

        let mut buf = vec![0u8; total_len];
        buf[0..4].copy_from_slice(&QVEC_FOOTER_MAGIC);
        buf[4..6].copy_from_slice(&QVEC_FORMAT_VERSION.to_le_bytes());
        buf[8..12].copy_from_slice(&field_count.to_le_bytes());

        let mut doc_cursor = table_start;
        for (i, (meta, docs)) in self.fields.iter_mut().zip(self.doc_ids.iter()).enumerate() {
            let doc_bytes_len = docs.len() * 4;
            meta.doc_id_table_offset = doc_cursor as u64;
            meta.doc_id_table_len = doc_bytes_len as u64;

            let entry_off = QVEC_FOOTER_HEADER_LEN + i * QVEC_FIELD_META_LEN;
            buf[entry_off..entry_off + QVEC_FIELD_META_LEN].copy_from_slice(&meta.encode());

            for &doc_id in docs {
                buf[doc_cursor..doc_cursor + 4].copy_from_slice(&doc_id.to_le_bytes());
                doc_cursor += 4;
            }
        }
        Ok(buf)
    }

    /// Decodes and validates footer metadata, sector ranges, and `doc_id` bounds.
    pub fn decode(
        bytes: &[u8],
        expected_field_count: u32,
        footer_start_sector: u64,
    ) -> Result<Self, QvecFormatError> {
        if bytes.len() < QVEC_FOOTER_HEADER_LEN {
            return Err(QvecFormatError::InvalidFormat(
                "truncated .qvec footer header".to_owned(),
            ));
        }
        if bytes[0..4] != QVEC_FOOTER_MAGIC {
            return Err(QvecFormatError::InvalidFormat(
                "invalid .qvec footer magic".to_owned(),
            ));
        }
        let version = u16::from_le_bytes([bytes[4], bytes[5]]);
        if version != QVEC_FORMAT_VERSION {
            return Err(QvecFormatError::UnsupportedVersion(version));
        }
        let field_count = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
        if field_count != expected_field_count {
            return Err(QvecFormatError::InvalidFormat(format!(
                ".qvec footer field_count {field_count} != header field_count {expected_field_count}"
            )));
        }

        let dir_end = QVEC_FOOTER_HEADER_LEN
            .checked_add((field_count as usize).saturating_mul(QVEC_FIELD_META_LEN))
            .ok_or_else(|| {
                QvecFormatError::InvalidFormat("footer directory overflow".to_owned())
            })?;
        if dir_end > bytes.len() {
            return Err(QvecFormatError::InvalidFormat(
                ".qvec footer directory extends past footer payload".to_owned(),
            ));
        }

        let mut fields = Vec::with_capacity(field_count as usize);
        let mut doc_ids = Vec::with_capacity(field_count as usize);
        let mut expected_next_sector = 1u64;

        for i in 0..field_count as usize {
            let entry_off = QVEC_FOOTER_HEADER_LEN + i * QVEC_FIELD_META_LEN;
            let meta = QvecFieldMeta::decode(&bytes[entry_off..entry_off + QVEC_FIELD_META_LEN])?;
            let layout = meta.layout()?;
            let expected_sectors = layout.sector_count(meta.node_count as usize);
            if meta.sector_count != expected_sectors {
                return Err(QvecFormatError::InvalidFormat(format!(
                    "field {} sector_count {} != expected {}",
                    meta.field_id, meta.sector_count, expected_sectors
                )));
            }
            if meta.data_start_sector < expected_next_sector {
                return Err(QvecFormatError::InvalidFormat(format!(
                    "field {} data_start_sector {} overlaps prior region (expected >= {})",
                    meta.field_id, meta.data_start_sector, expected_next_sector
                )));
            }
            let data_end_sector = meta
                .data_start_sector
                .checked_add(meta.sector_count)
                .ok_or_else(|| {
                    QvecFormatError::InvalidFormat("field sector range overflow".to_owned())
                })?;
            if data_end_sector > footer_start_sector {
                return Err(QvecFormatError::InvalidFormat(format!(
                    "field {} data region end sector {} exceeds footer_start_sector {}",
                    meta.field_id, data_end_sector, footer_start_sector
                )));
            }
            expected_next_sector = data_end_sector;

            if meta.node_count > 0 && meta.medoid_node_id >= meta.node_count {
                return Err(QvecFormatError::InvalidFormat(format!(
                    "field {} medoid_node_id {} out of range ({})",
                    meta.field_id, meta.medoid_node_id, meta.node_count
                )));
            }

            let expected_doc_len = u64::from(meta.node_count) * 4;
            if meta.doc_id_table_len != expected_doc_len {
                return Err(QvecFormatError::InvalidFormat(format!(
                    "field {} doc_id_table_len {} != expected {}",
                    meta.field_id, meta.doc_id_table_len, expected_doc_len
                )));
            }
            let start = usize::try_from(meta.doc_id_table_offset).map_err(|_| {
                QvecFormatError::InvalidFormat("doc_id_table_offset overflow".to_owned())
            })?;
            let len = usize::try_from(meta.doc_id_table_len).map_err(|_| {
                QvecFormatError::InvalidFormat("doc_id_table_len overflow".to_owned())
            })?;
            let end = start.checked_add(len).ok_or_else(|| {
                QvecFormatError::InvalidFormat("doc_id_table bounds overflow".to_owned())
            })?;
            let raw_docs = bytes.get(start..end).ok_or_else(|| {
                QvecFormatError::InvalidFormat(format!(
                    "field {} doc_id table out of footer bounds",
                    meta.field_id
                ))
            })?;
            let mut field_docs = Vec::with_capacity(meta.node_count as usize);
            for chunk in raw_docs.as_chunks::<4>().0 {
                let doc_id = u32::from_le_bytes(*chunk);
                if doc_id > QVEC_MAX_DOC_ID {
                    return Err(QvecFormatError::InvalidFormat(format!(
                        "field {} doc_id {doc_id} exceeds i32::MAX",
                        meta.field_id
                    )));
                }
                field_docs.push(doc_id);
            }

            fields.push(meta);
            doc_ids.push(field_docs);
        }

        Ok(Self { fields, doc_ids })
    }
}

/// Errors produced while encoding, decoding, or validating `.qvec` binary structures.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum QvecFormatError {
    /// Caller passed an invalid argument.
    InvalidArgument(String),
    /// Binary payload violated magic, alignment, or bounds rules.
    InvalidFormat(String),
    /// File length was too small or not 4KB sector-aligned.
    InvalidFileSize(u64),
    /// Header magic did not match [`QVEC_MAGIC`].
    BadHeaderMagic([u8; 12]),
    /// Unsupported header or footer format version.
    UnsupportedVersion(u16),
    /// Header `sector_size` did not equal [`QVEC_SECTOR_SIZE`].
    InvalidSectorSize(u32),
    /// Header CRC32C mismatch.
    HeaderCrcMismatch {
        /// Stored CRC32C.
        expected: u32,
        /// Recomputed CRC32C.
        actual: u32,
    },
    /// Trailer magic did not match [`QVEC_TRAILER_MAGIC`].
    BadTrailerMagic([u8; 4]),
    /// Trailer footer offset/length was invalid or out of bounds.
    InvalidFooterBounds {
        /// Recorded footer offset.
        footer_offset: u64,
        /// Recorded footer length.
        footer_len: u32,
        /// Total file length.
        file_len: u64,
    },
    /// Footer XXH3-64 checksum mismatch.
    FooterChecksumMismatch {
        /// Stored XXH3-64.
        expected: u64,
        /// Recomputed XXH3-64.
        actual: u64,
    },
    /// Full-file XXH3-128 checksum mismatch.
    FileChecksumMismatch {
        /// Stored XXH3-128.
        expected: u128,
        /// Recomputed XXH3-128.
        actual: u128,
    },
}

impl fmt::Display for QvecFormatError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidArgument(msg) => write!(f, "invalid .qvec argument: {msg}"),
            Self::InvalidFormat(msg) => write!(f, "invalid .qvec format: {msg}"),
            Self::InvalidFileSize(len) => {
                write!(
                    f,
                    "invalid .qvec file size {len} (must be >= {QVEC_MIN_FILE_LEN} and 4KB-aligned)"
                )
            }
            Self::BadHeaderMagic(magic) => write!(f, "bad .qvec header magic {magic:02x?}"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported .qvec format version {v}"),
            Self::InvalidSectorSize(s) => {
                write!(
                    f,
                    "invalid .qvec sector_size {s} (expected {QVEC_SECTOR_SIZE})"
                )
            }
            Self::HeaderCrcMismatch { expected, actual } => write!(
                f,
                ".qvec header CRC32C mismatch: stored {expected:#010x}, computed {actual:#010x}"
            ),
            Self::BadTrailerMagic(m) => write!(f, "bad .qvec trailer magic {m:02x?}"),
            Self::InvalidFooterBounds {
                footer_offset,
                footer_len,
                file_len,
            } => write!(
                f,
                "invalid .qvec footer bounds (offset={footer_offset}, len={footer_len}, file_len={file_len})"
            ),
            Self::FooterChecksumMismatch { expected, actual } => write!(
                f,
                ".qvec footer XXH3-64 mismatch: stored {expected:#018x}, computed {actual:#018x}"
            ),
            Self::FileChecksumMismatch { expected, actual } => write!(
                f,
                ".qvec file XXH3-128 mismatch: stored {expected:#034x}, computed {actual:#034x}"
            ),
        }
    }
}

impl std::error::Error for QvecFormatError {}

impl From<QvecFormatError> for QuorixError {
    fn from(err: QvecFormatError) -> Self {
        match err {
            QvecFormatError::InvalidArgument(msg) => Self::IllegalArgument { reason: msg },
            other => Self::StorageCorruption {
                reason: other.to_string(),
                caused_by: None,
            },
        }
    }
}

fn encode_metric(metric: DistanceMetric) -> u8 {
    match metric {
        DistanceMetric::L2 => 0,
        DistanceMetric::InnerProduct => 1,
        DistanceMetric::Cosine => 2,
    }
}

fn decode_metric(tag: u8) -> Result<DistanceMetric, QvecFormatError> {
    match tag {
        0 => Ok(DistanceMetric::L2),
        1 => Ok(DistanceMetric::InnerProduct),
        2 => Ok(DistanceMetric::Cosine),
        other => Err(QvecFormatError::InvalidFormat(format!(
            "unknown .qvec distance metric tag {other}"
        ))),
    }
}

fn encode_score_transform(transform: Option<ScoreTransform>) -> [u8; 3] {
    let Some(t) = transform else {
        return [0, 0, 0];
    };
    let engine = match t.engine {
        KnnEngine::Lucene => 1,
        KnnEngine::Faiss => 2,
        KnnEngine::Nmslib => 3,
    };
    let space = match t.space_type {
        KnnSpaceType::L2 => 1,
        KnnSpaceType::CosineSimil => 2,
        KnnSpaceType::InnerProduct => 3,
        KnnSpaceType::Hamming => 4,
    };
    let dtype = match t.data_type {
        KnnDataType::Float => 1,
        KnnDataType::Byte => 2,
        KnnDataType::Binary => 3,
    };
    [engine, space, dtype]
}

fn decode_score_transform(
    engine_tag: u8,
    space_tag: u8,
    dtype_tag: u8,
) -> Result<Option<ScoreTransform>, QvecFormatError> {
    if engine_tag == 0 && space_tag == 0 && dtype_tag == 0 {
        return Ok(None);
    }
    let engine = match engine_tag {
        1 => KnnEngine::Lucene,
        2 => KnnEngine::Faiss,
        3 => KnnEngine::Nmslib,
        other => {
            return Err(QvecFormatError::InvalidFormat(format!(
                "invalid .qvec ScoreTransform engine tag {other}"
            )));
        }
    };
    let space_type = match space_tag {
        1 => KnnSpaceType::L2,
        2 => KnnSpaceType::CosineSimil,
        3 => KnnSpaceType::InnerProduct,
        4 => KnnSpaceType::Hamming,
        other => {
            return Err(QvecFormatError::InvalidFormat(format!(
                "invalid .qvec ScoreTransform space tag {other}"
            )));
        }
    };
    let data_type = match dtype_tag {
        1 => KnnDataType::Float,
        2 => KnnDataType::Byte,
        3 => KnnDataType::Binary,
        other => {
            return Err(QvecFormatError::InvalidFormat(format!(
                "invalid .qvec ScoreTransform data_type tag {other}"
            )));
        }
    };
    ScoreTransform::new(engine, space_type, data_type)
        .map(Some)
        .map_err(|err| QvecFormatError::InvalidFormat(err.to_string()))
}

pub(crate) fn checked_sector_offset(sector_idx: u64) -> QuorixResult<u64> {
    sector_idx
        .checked_mul(QVEC_SECTOR_SIZE as u64)
        .ok_or_else(|| QuorixError::StorageCorruption {
            reason: format!(".qvec sector offset overflow at sector {sector_idx}"),
            caused_by: None,
        })
}
