//! 4096-docID chunk `DENSE_BITSET` container mode for high-frequency terms.
//!
//! Layout (`container_mode = CONTAINER_MODE_DENSE_BITSET = 1`, strictly Little-Endian):
//! - **Header ([`DenseBitsetHeader`], `64 B`):** magic `*b"QDBS"`, version `1`, flags
//!   (`HAS_FREQS`, `ALL_TF_ONE`), `doc_freq`, `chunk_count`, `total_term_freq`,
//!   `first_doc_id`, `last_doc_id`, 64B-aligned `chunks_offset`, 64B-aligned `tf_offset`
//!   (`0` when `!has_freqs || all_tf_one`), `total_bytes`, and Castagnoli `header_crc32`.
//! - **Chunk Directory (`chunk_count × 32 B` [`DenseChunkDirEntry`]):** strictly ascending
//!   `chunk_id = doc_id >> 12`, `chunk_doc_count` (`1..=4096`), `chunk_flags`
//!   (`DENSE_CHUNK_FLAG_ALL_SET`), 64B-aligned `bitset_rel_offset`, `tf_rel_offset`,
//!   `chunk_max_tf`, and `chunk_min_norm`.
//! - **Bitset Chunks (64B-aligned, `512 B` = `[u64; 64]` = `4 × [u64; 16]`):** omitted in
//!   `0` bytes when a chunk sets all `4096` documents (`ALL_SET`). Every 1024-doc window
//!   `w = (base_doc >> 10) & 3` maps directly to `128` aligned bytes with zero bit shifts.
//! - **Parallel Aligned `tf` Stream:** omitted in `0` bytes when `!has_freqs || all_tf_one`.
//!   For scored variable-frequency terms, each chunk stores 4 per-1024-window starting offsets
//!   (`16 B`) followed by each window's `tf` values encoded via [`Bp128Codec`] (128-value blocks
//!   with 1-byte header + packed payload) and an optional varint tail (`0x80` for all-ones tail).
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`, zero `unsafe` blocks).

use core::cell::{Cell, OnceCell, RefCell};
use core::mem::{align_of, offset_of, size_of};

use pulp::{Arch, Simd, WithSimd};
use quorix_common::{SELECTION_MASK_DOCS, SELECTION_MASK_WORDS};
use quorix_storage::crc32c;

use crate::postings::bp128::{
    BLOCK_LEN, Bp128Codec, MAX_BIT_WIDTH, MAX_ENCODED_BYTES, TfBlockHeader,
};
use crate::postings::section::{
    MAX_DOC_ID, NO_MORE_DOCS, POSTINGS_BLOCK_ALIGN, PostingInput, PostingsError,
};
use crate::postings::varint::{decode_varint_u32, encode_varint_u32};

/// Number of document IDs represented by a single Roaring-style `DENSE_BITSET` chunk (`2^12`).
pub const DENSE_CHUNK_DOCS: usize = 4096;

/// Right-shift converting a `doc_id` to its owning chunk identifier (`doc_id >> 12`).
pub const DENSE_CHUNK_SHIFT: u32 = 12;

/// Number of `u64` words in a 4096-doc chunk bitset (`4 × [u64; 16]`).
pub const DENSE_CHUNK_WORDS: usize = 64;

/// Byte length of an explicit 4096-doc chunk bitset (`64 × 8`).
pub const DENSE_CHUNK_BYTES: usize = 512;

/// Number of 1024-doc `SelectionMask` windows inside a 4096-doc chunk.
pub const DENSE_WINDOWS_PER_CHUNK: usize = 4;

/// Number of documents represented by a single 1024-doc `SelectionMask` window.
pub const DENSE_WINDOW_DOCS: usize = SELECTION_MASK_DOCS as usize;

/// Number of `u64` words in a single 1024-doc `SelectionMask` window (`16`).
pub const DENSE_WINDOW_WORDS: usize = SELECTION_MASK_WORDS;

/// Byte length of a single 1024-doc `SelectionMask` window (`16 × 8`).
pub const DENSE_WINDOW_BYTES: usize = DENSE_WINDOW_WORDS * 8;

/// Four-byte magic identifying a `DENSE_BITSET` container header (`*b"QDBS"`).
pub const DENSE_BITSET_MAGIC: [u8; 4] = *b"QDBS";

/// Wire format version for the `DENSE_BITSET` container header.
pub const DENSE_BITSET_FORMAT_VERSION: u16 = 1;

/// Default minimum average postings per populated 4096-doc chunk to select `DENSE_BITSET`
/// (one document in 16).
///
/// At this density the bitset takes at most 16 bits per posting versus 5 to 6 for packed deltas;
/// in exchange a disjunction or conjunction reads a window of the term as 16 words.
pub const DEFAULT_DENSE_CHUNK_MIN_DOCS: u32 = 256;

/// Default minimum total `doc_freq` to select `DENSE_BITSET`.
pub const DEFAULT_DENSE_MIN_DOC_FREQ: u32 = 512;

/// Header flag indicating the term carries per-document term frequencies.
pub const DENSE_FLAG_HAS_FREQS: u8 = 0x01;

/// Header flag indicating every term frequency equals `1` (`0` `tf` payload bytes).
pub const DENSE_FLAG_ALL_TF_ONE: u8 = 0x02;

/// Bitmask covering all defined [`DenseBitsetHeader::flags`] bits.
pub const DENSE_FLAGS_KNOWN_MASK: u8 = DENSE_FLAG_HAS_FREQS | DENSE_FLAG_ALL_TF_ONE;

/// Chunk directory flag indicating all `4096` documents in the chunk match (`0` bitset bytes).
pub const DENSE_CHUNK_FLAG_ALL_SET: u16 = 0x0001;

/// Bitmask covering all defined [`DenseChunkDirEntry::chunk_flags`] bits.
pub const DENSE_CHUNK_FLAGS_KNOWN_MASK: u16 = DENSE_CHUNK_FLAG_ALL_SET;

/// Fixed byte length of [`DenseBitsetHeader`] (`64 B`).
pub const DENSE_BITSET_HEADER_LEN: usize = 64;

/// Fixed byte length of [`DenseChunkDirEntry`] (`32 B`).
pub const DENSE_CHUNK_DIR_ENTRY_LEN: usize = 32;

/// Fixed byte length of a chunk's 4-entry `tf` window offset table (`4 × u32`).
pub const DENSE_CHUNK_TF_HEADER_LEN: usize = 16;

/// Byte length of the unhashed prefix of [`DenseBitsetHeader`] (`0..60`).
const HEADER_CRC_PREFIX_LEN: usize = 60;

/// Maximum valid `chunk_id` representable for `doc_id <= MAX_DOC_ID`.
const MAX_CHUNK_ID: u32 = MAX_DOC_ID >> DENSE_CHUNK_SHIFT;

/// Per-block/tail marker byte inside a window `tf` sub-stream denoting all `tf == 1`.
const TF_TAG_ALL_ONE: u8 = 0x80;

/// Tail marker byte inside a window `tf` sub-stream denoting LEB128 varint frequencies.
const TF_TAIL_TAG_VARINT: u8 = 0x00;

/// Maximum number of full 128-doc BP128 blocks inside a single 1024-doc window (`1024 / 128`).
const MAX_TF_BLOCKS_PER_WINDOW: usize = DENSE_WINDOW_DOCS / BLOCK_LEN;

const _: () = {
    assert!(DENSE_CHUNK_DOCS == (1usize << DENSE_CHUNK_SHIFT));
    assert!(DENSE_CHUNK_DOCS == DENSE_WINDOWS_PER_CHUNK * DENSE_WINDOW_DOCS);
    assert!(DENSE_CHUNK_WORDS == DENSE_WINDOWS_PER_CHUNK * DENSE_WINDOW_WORDS);
    assert!(DENSE_CHUNK_BYTES == DENSE_CHUNK_WORDS * size_of::<u64>());
    assert!(DENSE_WINDOW_BYTES == DENSE_WINDOW_WORDS * size_of::<u64>());
    assert!(DENSE_CHUNK_BYTES.is_multiple_of(POSTINGS_BLOCK_ALIGN));
    assert!(DENSE_CHUNK_TF_HEADER_LEN == DENSE_WINDOWS_PER_CHUNK * size_of::<u32>());
    assert!(DENSE_WINDOW_DOCS.is_multiple_of(BLOCK_LEN));

    assert!(size_of::<DenseBitsetHeader>() == DENSE_BITSET_HEADER_LEN);
    assert!(align_of::<DenseBitsetHeader>() <= 8);
    assert!(offset_of!(DenseBitsetHeader, magic) == 0);
    assert!(offset_of!(DenseBitsetHeader, version) == 4);
    assert!(offset_of!(DenseBitsetHeader, flags) == 6);
    assert!(offset_of!(DenseBitsetHeader, reserved_flags) == 7);
    assert!(offset_of!(DenseBitsetHeader, doc_freq) == 8);
    assert!(offset_of!(DenseBitsetHeader, chunk_count) == 12);
    assert!(offset_of!(DenseBitsetHeader, total_term_freq) == 16);
    assert!(offset_of!(DenseBitsetHeader, first_doc_id) == 24);
    assert!(offset_of!(DenseBitsetHeader, last_doc_id) == 28);
    assert!(offset_of!(DenseBitsetHeader, chunks_offset) == 32);
    assert!(offset_of!(DenseBitsetHeader, tf_offset) == 40);
    assert!(offset_of!(DenseBitsetHeader, total_bytes) == 48);
    assert!(offset_of!(DenseBitsetHeader, reserved) == 56);
    assert!(offset_of!(DenseBitsetHeader, header_crc32) == 60);

    assert!(size_of::<DenseChunkDirEntry>() == DENSE_CHUNK_DIR_ENTRY_LEN);
    assert!(align_of::<DenseChunkDirEntry>() <= 8);
    assert!(offset_of!(DenseChunkDirEntry, chunk_id) == 0);
    assert!(offset_of!(DenseChunkDirEntry, chunk_doc_count) == 4);
    assert!(offset_of!(DenseChunkDirEntry, chunk_flags) == 6);
    assert!(offset_of!(DenseChunkDirEntry, bitset_rel_offset) == 8);
    assert!(offset_of!(DenseChunkDirEntry, tf_rel_offset) == 16);
    assert!(offset_of!(DenseChunkDirEntry, chunk_max_tf) == 24);
    assert!(offset_of!(DenseChunkDirEntry, chunk_min_norm) == 28);
    assert!(offset_of!(DenseChunkDirEntry, reserved) == 29);
};

/// 64-byte Little-Endian header for a `DENSE_BITSET` term container.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DenseBitsetHeader {
    /// Magic bytes (`*b"QDBS"`).
    pub magic: [u8; 4],
    /// Wire format version ([`DENSE_BITSET_FORMAT_VERSION`] = `1`).
    pub version: u16,
    /// Bitfield of [`DENSE_FLAG_HAS_FREQS`] and [`DENSE_FLAG_ALL_TF_ONE`].
    pub flags: u8,
    /// Reserved flags byte (must be `0`).
    pub reserved_flags: u8,
    /// Total number of documents matching the term (`>= 1`).
    pub doc_freq: u32,
    /// Number of populated 4096-doc chunks in the directory (`>= 1`).
    pub chunk_count: u32,
    /// Sum of effective term frequencies (`doc_freq` when `!has_freqs || all_tf_one`).
    pub total_term_freq: u64,
    /// Minimum matching document ID in the container.
    pub first_doc_id: u32,
    /// Maximum matching document ID in the container.
    pub last_doc_id: u32,
    /// 64B-aligned byte offset of the chunk bitset region relative to this header.
    pub chunks_offset: u64,
    /// 64B-aligned byte offset of the parallel `tf` region relative to this header (`0` if omitted).
    pub tf_offset: u64,
    /// Exact byte length of the entire `DENSE_BITSET` container from header byte `0`.
    pub total_bytes: u64,
    /// Reserved zero bytes for forward compatibility.
    pub reserved: [u8; 4],
    /// Castagnoli CRC32C checksum over header bytes `0..60`.
    pub header_crc32: u32,
}

impl DenseBitsetHeader {
    /// Returns `true` if this term stores term frequencies.
    #[must_use]
    #[inline]
    pub const fn has_freqs(&self) -> bool {
        (self.flags & DENSE_FLAG_HAS_FREQS) != 0
    }

    /// Returns `true` if every term frequency equals `1` (`0` `tf` payload bytes stored).
    #[must_use]
    #[inline]
    pub const fn all_tf_one(&self) -> bool {
        (self.flags & DENSE_FLAG_ALL_TF_ONE) != 0
    }

    /// Returns `true` if the container stores a parallel `tf` stream.
    #[must_use]
    #[inline]
    pub const fn has_tf_stream(&self) -> bool {
        self.has_freqs() && !self.all_tf_one()
    }

    /// Serializes this header into its exact 64-byte Little-Endian wire representation.
    #[must_use]
    pub fn to_le_bytes(&self) -> [u8; DENSE_BITSET_HEADER_LEN] {
        let mut out = [0_u8; DENSE_BITSET_HEADER_LEN];
        out[0..4].copy_from_slice(&self.magic);
        out[4..6].copy_from_slice(&self.version.to_le_bytes());
        out[6] = self.flags;
        out[7] = self.reserved_flags;
        out[8..12].copy_from_slice(&self.doc_freq.to_le_bytes());
        out[12..16].copy_from_slice(&self.chunk_count.to_le_bytes());
        out[16..24].copy_from_slice(&self.total_term_freq.to_le_bytes());
        out[24..28].copy_from_slice(&self.first_doc_id.to_le_bytes());
        out[28..32].copy_from_slice(&self.last_doc_id.to_le_bytes());
        out[32..40].copy_from_slice(&self.chunks_offset.to_le_bytes());
        out[40..48].copy_from_slice(&self.tf_offset.to_le_bytes());
        out[48..56].copy_from_slice(&self.total_bytes.to_le_bytes());
        out[56..60].copy_from_slice(&self.reserved);
        out[60..64].copy_from_slice(&self.header_crc32.to_le_bytes());
        out
    }

    /// Decodes and validates a 64-byte Little-Endian [`DenseBitsetHeader`].
    pub fn decode(bytes: &[u8; DENSE_BITSET_HEADER_LEN]) -> Result<Self, PostingsError> {
        let magic: [u8; 4] = bytes[0..4].try_into().expect("exact magic slice");
        if magic != DENSE_BITSET_MAGIC {
            return Err(PostingsError::CorruptBlock {
                reason: "invalid DENSE_BITSET header magic",
            });
        }
        let version = u16::from_le_bytes(bytes[4..6].try_into().expect("exact version slice"));
        if version != DENSE_BITSET_FORMAT_VERSION {
            return Err(PostingsError::CorruptBlock {
                reason: "unsupported DENSE_BITSET format version",
            });
        }
        let header_crc32 = u32::from_le_bytes(bytes[60..64].try_into().expect("exact crc slice"));
        let actual_crc = crc32c(&bytes[..HEADER_CRC_PREFIX_LEN]);
        if header_crc32 != actual_crc {
            return Err(PostingsError::CorruptBlock {
                reason: "DENSE_BITSET header CRC32C mismatch",
            });
        }
        let flags = bytes[6];
        if (flags & !DENSE_FLAGS_KNOWN_MASK) != 0 {
            return Err(PostingsError::CorruptBlock {
                reason: "unknown flags in DENSE_BITSET header",
            });
        }
        let reserved_flags = bytes[7];
        if reserved_flags != 0 {
            return Err(PostingsError::CorruptBlock {
                reason: "non-zero reserved_flags in DENSE_BITSET header",
            });
        }
        let reserved: [u8; 4] = bytes[56..60].try_into().expect("exact reserved slice");
        if reserved != [0_u8; 4] {
            return Err(PostingsError::CorruptBlock {
                reason: "non-zero reserved bytes in DENSE_BITSET header",
            });
        }
        let has_freqs = (flags & DENSE_FLAG_HAS_FREQS) != 0;
        let all_tf_one = (flags & DENSE_FLAG_ALL_TF_ONE) != 0;
        if !has_freqs && !all_tf_one {
            return Err(PostingsError::CorruptBlock {
                reason: "scoreless DENSE_BITSET header must set DENSE_FLAG_ALL_TF_ONE",
            });
        }
        let doc_freq = u32::from_le_bytes(bytes[8..12].try_into().expect("exact doc_freq slice"));
        let chunk_count =
            u32::from_le_bytes(bytes[12..16].try_into().expect("exact chunk_count slice"));
        let total_term_freq = u64::from_le_bytes(
            bytes[16..24]
                .try_into()
                .expect("exact total_term_freq slice"),
        );
        let first_doc_id =
            u32::from_le_bytes(bytes[24..28].try_into().expect("exact first_doc_id slice"));
        let last_doc_id =
            u32::from_le_bytes(bytes[28..32].try_into().expect("exact last_doc_id slice"));
        let chunks_offset =
            u64::from_le_bytes(bytes[32..40].try_into().expect("exact chunks_offset slice"));
        let tf_offset =
            u64::from_le_bytes(bytes[40..48].try_into().expect("exact tf_offset slice"));
        let total_bytes =
            u64::from_le_bytes(bytes[48..56].try_into().expect("exact total_bytes slice"));

        Ok(Self {
            magic,
            version,
            flags,
            reserved_flags,
            doc_freq,
            chunk_count,
            total_term_freq,
            first_doc_id,
            last_doc_id,
            chunks_offset,
            tf_offset,
            total_bytes,
            reserved,
            header_crc32,
        })
    }

    /// Decodes and validates a [`DenseBitsetHeader`] from the leading 64 bytes of `bytes`.
    pub fn decode_slice(bytes: &[u8]) -> Result<Self, PostingsError> {
        let header_slice =
            bytes
                .get(..DENSE_BITSET_HEADER_LEN)
                .ok_or(PostingsError::CorruptBlock {
                    reason: "truncated DENSE_BITSET header",
                })?;
        let arr: &[u8; DENSE_BITSET_HEADER_LEN] =
            header_slice.try_into().expect("exact 64-byte slice");
        Self::decode(arr)
    }

    /// Returns a copy with `header_crc32` populated over bytes `0..60`.
    fn with_computed_crc(mut self) -> Self {
        let raw = self.to_le_bytes();
        self.header_crc32 = crc32c(&raw[..HEADER_CRC_PREFIX_LEN]);
        self
    }
}

/// 32-byte Little-Endian chunk directory entry describing one 4096-docID chunk.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DenseChunkDirEntry {
    /// Chunk identifier (`doc_id >> 12`), strictly ascending within a container.
    pub chunk_id: u32,
    /// Number of matching documents inside this chunk (`1..=4096`).
    pub chunk_doc_count: u16,
    /// Bitfield of `DENSE_CHUNK_FLAG_*` flags.
    pub chunk_flags: u16,
    /// 64B-aligned byte offset relative to `header.chunks_offset` (`0` when `ALL_SET`).
    pub bitset_rel_offset: u64,
    /// Byte offset relative to `header.tf_offset` (`0` when `!has_freqs || all_tf_one`).
    pub tf_rel_offset: u64,
    /// Maximum effective term frequency in this chunk (`1` when scoreless / `all_tf_one`).
    pub chunk_max_tf: u32,
    /// Minimum unsigned 1-byte Lucene norm in this chunk (`0` = highest BM25 score).
    pub chunk_min_norm: u8,
    /// Reserved zero bytes for forward compatibility.
    pub reserved: [u8; 3],
}

impl DenseChunkDirEntry {
    /// Returns `true` when all `4096` documents in this chunk match (`0` bitset bytes stored).
    #[must_use]
    #[inline]
    pub const fn is_all_set(&self) -> bool {
        (self.chunk_flags & DENSE_CHUNK_FLAG_ALL_SET) != 0
    }

    /// Serializes this directory entry into its exact 32-byte Little-Endian wire representation.
    #[must_use]
    pub fn to_le_bytes(&self) -> [u8; DENSE_CHUNK_DIR_ENTRY_LEN] {
        let mut out = [0_u8; DENSE_CHUNK_DIR_ENTRY_LEN];
        out[0..4].copy_from_slice(&self.chunk_id.to_le_bytes());
        out[4..6].copy_from_slice(&self.chunk_doc_count.to_le_bytes());
        out[6..8].copy_from_slice(&self.chunk_flags.to_le_bytes());
        out[8..16].copy_from_slice(&self.bitset_rel_offset.to_le_bytes());
        out[16..24].copy_from_slice(&self.tf_rel_offset.to_le_bytes());
        out[24..28].copy_from_slice(&self.chunk_max_tf.to_le_bytes());
        out[28] = self.chunk_min_norm;
        out[29..32].copy_from_slice(&self.reserved);
        out
    }

    /// Decodes and validates a 32-byte Little-Endian [`DenseChunkDirEntry`].
    pub fn decode(bytes: &[u8; DENSE_CHUNK_DIR_ENTRY_LEN]) -> Result<Self, PostingsError> {
        let chunk_id = u32::from_le_bytes(bytes[0..4].try_into().expect("exact chunk_id slice"));
        let chunk_doc_count =
            u16::from_le_bytes(bytes[4..6].try_into().expect("exact chunk_doc_count slice"));
        let chunk_flags =
            u16::from_le_bytes(bytes[6..8].try_into().expect("exact chunk_flags slice"));
        let bitset_rel_offset = u64::from_le_bytes(
            bytes[8..16]
                .try_into()
                .expect("exact bitset_rel_offset slice"),
        );
        let tf_rel_offset =
            u64::from_le_bytes(bytes[16..24].try_into().expect("exact tf_rel_offset slice"));
        let chunk_max_tf =
            u32::from_le_bytes(bytes[24..28].try_into().expect("exact chunk_max_tf slice"));
        let chunk_min_norm = bytes[28];
        let reserved: [u8; 3] = bytes[29..32].try_into().expect("exact reserved slice");

        if (chunk_flags & !DENSE_CHUNK_FLAGS_KNOWN_MASK) != 0 {
            return Err(PostingsError::CorruptBlock {
                reason: "unknown chunk_flags in DENSE_BITSET directory entry",
            });
        }
        if reserved != [0_u8; 3] {
            return Err(PostingsError::CorruptBlock {
                reason: "non-zero reserved bytes in DENSE_BITSET directory entry",
            });
        }
        if chunk_id > MAX_CHUNK_ID {
            return Err(PostingsError::CorruptBlock {
                reason: "DENSE_BITSET chunk_id exceeds MAX_DOC_ID >> 12",
            });
        }
        if chunk_doc_count == 0 || usize::from(chunk_doc_count) > DENSE_CHUNK_DOCS {
            return Err(PostingsError::CorruptBlock {
                reason: "DENSE_BITSET chunk_doc_count out of range 1..=4096",
            });
        }
        if chunk_max_tf == 0 {
            return Err(PostingsError::CorruptBlock {
                reason: "DENSE_BITSET chunk_max_tf must be >= 1",
            });
        }

        Ok(Self {
            chunk_id,
            chunk_doc_count,
            chunk_flags,
            bitset_rel_offset,
            tf_rel_offset,
            chunk_max_tf,
            chunk_min_norm,
            reserved,
        })
    }
}

/// Configurable thresholds controlling automatic `DENSE_BITSET` container selection.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DenseBitsetConfig {
    /// Minimum average matching docs per populated 4096-doc chunk (default `256`).
    pub chunk_min_docs: u32,
    /// Minimum total `doc_freq` required before considering `DENSE_BITSET` (default `512`).
    pub min_doc_freq: u32,
    /// Optional minimum segment density ratio in `[0.0, 1.0]` when `segment_doc_count > 0`.
    pub min_segment_density: f64,
}

impl Default for DenseBitsetConfig {
    fn default() -> Self {
        Self::new()
    }
}

impl DenseBitsetConfig {
    /// Creates the default configuration (`chunk_min_docs = 256`, `min_doc_freq = 512`,
    /// `min_segment_density = 0.0`).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            chunk_min_docs: DEFAULT_DENSE_CHUNK_MIN_DOCS,
            min_doc_freq: DEFAULT_DENSE_MIN_DOC_FREQ,
            min_segment_density: 0.0,
        }
    }

    /// Overrides the minimum average docs per populated 4096-doc chunk.
    #[must_use]
    pub const fn with_chunk_min_docs(mut self, chunk_min_docs: u32) -> Self {
        self.chunk_min_docs = chunk_min_docs;
        self
    }

    /// Overrides the minimum total document frequency threshold.
    #[must_use]
    pub const fn with_min_doc_freq(mut self, min_doc_freq: u32) -> Self {
        self.min_doc_freq = min_doc_freq;
        self
    }

    /// Overrides the optional minimum segment density threshold (`0.0` disables this check).
    #[must_use]
    pub const fn with_min_segment_density(mut self, min_segment_density: f64) -> Self {
        self.min_segment_density = min_segment_density;
        self
    }

    /// Returns `true` when `postings` meets this configuration's thresholds for `DENSE_BITSET`.
    ///
    /// Assumes `postings` is sorted in strictly ascending `doc_id` order (as validated by
    /// `PostingsSectionWriter::write_term_auto`). Setting `chunk_min_docs = 0` allows dense
    /// encoding for any posting list meeting `min_doc_freq` and `min_segment_density`.
    #[must_use]
    pub fn should_use_dense_bitset(
        &self,
        postings: &[PostingInput],
        segment_doc_count: u32,
    ) -> bool {
        if postings.is_empty() {
            return false;
        }
        let doc_freq = postings.len() as u64;
        if doc_freq < u64::from(self.min_doc_freq) {
            return false;
        }
        if self.min_segment_density > 0.0
            && segment_doc_count > 0
            && (doc_freq as f64) < (f64::from(segment_doc_count) * self.min_segment_density)
        {
            return false;
        }
        if self.chunk_min_docs == 0 {
            return true;
        }

        let mut populated_chunks = 0_u64;
        let mut prev_chunk: Option<u32> = None;
        for posting in postings {
            let chunk_id = posting.doc_id >> DENSE_CHUNK_SHIFT;
            if prev_chunk != Some(chunk_id) {
                populated_chunks += 1;
                prev_chunk = Some(chunk_id);
            }
        }
        let min_required = populated_chunks.saturating_mul(u64::from(self.chunk_min_docs));
        doc_freq >= min_required
    }
}

/// Encodes validated postings into a standalone `DENSE_BITSET` container buffer using host SIMD.
pub fn encode_dense_bitset(
    postings: &[PostingInput],
    has_freqs: bool,
) -> Result<(DenseBitsetHeader, Vec<u8>), PostingsError> {
    let mut out = Vec::new();
    let (header, _) = encode_dense_bitset_into(postings, has_freqs, Bp128Codec::new(), &mut out)?;
    Ok((header, out))
}

/// Appends a `DENSE_BITSET` container for `postings` into `out` and returns `(header, bytes_written)`.
///
/// Validates all inputs atomically before mutating `out`.
pub fn encode_dense_bitset_into(
    postings: &[PostingInput],
    has_freqs: bool,
    codec: Bp128Codec,
    out: &mut Vec<u8>,
) -> Result<(DenseBitsetHeader, usize), PostingsError> {
    let (doc_freq, total_term_freq) = validate_dense_postings(postings, has_freqs)?;
    let all_tf_one = !has_freqs || postings.iter().all(|p| p.freq == 1);
    let has_tf_stream = has_freqs && !all_tf_one;

    let first_doc_id = postings[0].doc_id;
    let last_doc_id = postings[postings.len() - 1].doc_id;

    let mut dir_entries = Vec::<DenseChunkDirEntry>::new();
    let mut bitsets_buf = Vec::<u8>::new();
    let mut tf_buf = Vec::<u8>::new();
    let mut tf_block = [0_u32; BLOCK_LEN];
    let mut tf_packed = [0_u8; MAX_ENCODED_BYTES];
    let mut win_block_tags = [0_u8; MAX_TF_BLOCKS_PER_WINDOW];
    let mut win_payload_scratch = Vec::<u8>::with_capacity(DENSE_WINDOW_DOCS * 4);

    let mut start = 0usize;
    while start < postings.len() {
        let chunk_id = postings[start].doc_id >> DENSE_CHUNK_SHIFT;
        let mut end = start + 1;
        while end < postings.len() && (postings[end].doc_id >> DENSE_CHUNK_SHIFT) == chunk_id {
            end += 1;
        }
        let chunk_postings = &postings[start..end];
        let chunk_doc_count = chunk_postings.len() as u16;
        let is_all_set = chunk_postings.len() == DENSE_CHUNK_DOCS;

        let mut chunk_max_tf = 1_u32;
        let mut chunk_min_norm = u8::MAX;
        for p in chunk_postings {
            if has_tf_stream && p.freq > chunk_max_tf {
                chunk_max_tf = p.freq;
            }
            if p.norm < chunk_min_norm {
                chunk_min_norm = p.norm;
            }
        }

        let (chunk_flags, bitset_rel_offset) = if is_all_set {
            (DENSE_CHUNK_FLAG_ALL_SET, 0_u64)
        } else {
            let rel = bitsets_buf.len() as u64;
            let mut words = [0_u64; DENSE_CHUNK_WORDS];
            for p in chunk_postings {
                let local = (p.doc_id & (DENSE_CHUNK_DOCS as u32 - 1)) as usize;
                words[local >> 6] |= 1_u64 << (local & 63);
            }
            let start_len = bitsets_buf.len();
            bitsets_buf.resize(start_len + DENSE_CHUNK_BYTES, 0);
            for (i, &word) in words.iter().enumerate() {
                let dst = start_len + i * 8;
                bitsets_buf[dst..dst + 8].copy_from_slice(&word.to_le_bytes());
            }
            (0_u16, rel)
        };

        let tf_rel_offset = if has_tf_stream {
            let rel = tf_buf.len() as u64;
            let header_pos = tf_buf.len();
            tf_buf.resize(header_pos + DENSE_CHUNK_TF_HEADER_LEN, 0);
            let payload_start = tf_buf.len();

            let mut win_offsets = [0_u32; DENSE_WINDOWS_PER_CHUNK];
            let mut w_start = 0usize;
            for (w_idx, win_off_slot) in win_offsets.iter_mut().enumerate() {
                let off_u32 = u32::try_from(tf_buf.len() - payload_start).map_err(|_| {
                    PostingsError::LayoutOverflow {
                        reason: "DENSE_BITSET chunk window tf offset overflowed u32",
                    }
                })?;
                *win_off_slot = off_u32;

                let mut w_end = w_start;
                while w_end < chunk_postings.len()
                    && (((chunk_postings[w_end].doc_id >> 10) & 3) as usize) == w_idx
                {
                    w_end += 1;
                }
                let win_postings = &chunk_postings[w_start..w_end];
                w_start = w_end;

                if win_postings.is_empty() {
                    continue;
                }

                let full_blocks = win_postings.len() / BLOCK_LEN;
                let tail_len = win_postings.len() % BLOCK_LEN;
                win_payload_scratch.clear();

                for (b_idx, tag_slot) in win_block_tags[..full_blocks].iter_mut().enumerate() {
                    let block_slice = &win_postings[b_idx * BLOCK_LEN..(b_idx + 1) * BLOCK_LEN];
                    for (slot, p) in tf_block.iter_mut().zip(block_slice.iter()) {
                        *slot = p.freq;
                    }
                    let (hdr, written) = codec.pack_tfs(&tf_block, &mut tf_packed)?;
                    if hdr.all_tf_one {
                        *tag_slot = TF_TAG_ALL_ONE;
                    } else {
                        *tag_slot = hdr.bit_width;
                        win_payload_scratch.extend_from_slice(&tf_packed[..written]);
                    }
                }

                if full_blocks > 0 {
                    tf_buf.extend_from_slice(&win_block_tags[..full_blocks]);
                    tf_buf.extend_from_slice(&win_payload_scratch);
                }

                if tail_len > 0 {
                    let tail = &win_postings[full_blocks * BLOCK_LEN..];
                    if tail.iter().all(|p| p.freq == 1) {
                        tf_buf.push(TF_TAG_ALL_ONE);
                    } else {
                        tf_buf.push(TF_TAIL_TAG_VARINT);
                        for p in tail {
                            encode_varint_u32(p.freq, &mut tf_buf);
                        }
                    }
                }
            }
            debug_assert_eq!(w_start, chunk_postings.len());

            for (i, &off) in win_offsets.iter().enumerate() {
                let dst = header_pos + i * 4;
                tf_buf[dst..dst + 4].copy_from_slice(&off.to_le_bytes());
            }
            rel
        } else {
            0_u64
        };

        dir_entries.push(DenseChunkDirEntry {
            chunk_id,
            chunk_doc_count,
            chunk_flags,
            bitset_rel_offset,
            tf_rel_offset,
            chunk_max_tf,
            chunk_min_norm,
            reserved: [0_u8; 3],
        });

        start = end;
    }

    let chunk_count =
        u32::try_from(dir_entries.len()).map_err(|_| PostingsError::LayoutOverflow {
            reason: "DENSE_BITSET chunk_count overflowed u32",
        })?;
    let dir_bytes = (dir_entries.len() as u64)
        .checked_mul(DENSE_CHUNK_DIR_ENTRY_LEN as u64)
        .ok_or(PostingsError::LayoutOverflow {
            reason: "DENSE_BITSET directory size overflowed u64",
        })?;
    let dir_end = (DENSE_BITSET_HEADER_LEN as u64)
        .checked_add(dir_bytes)
        .ok_or(PostingsError::LayoutOverflow {
            reason: "DENSE_BITSET directory end overflowed u64",
        })?;
    let chunks_offset = dir_end
        .checked_next_multiple_of(POSTINGS_BLOCK_ALIGN as u64)
        .ok_or(PostingsError::LayoutOverflow {
            reason: "DENSE_BITSET chunks_offset alignment overflowed u64",
        })?;
    let bitsets_end = chunks_offset.checked_add(bitsets_buf.len() as u64).ok_or(
        PostingsError::LayoutOverflow {
            reason: "DENSE_BITSET bitsets end overflowed u64",
        },
    )?;
    let (tf_offset, total_bytes) = if has_tf_stream {
        let total =
            bitsets_end
                .checked_add(tf_buf.len() as u64)
                .ok_or(PostingsError::LayoutOverflow {
                    reason: "DENSE_BITSET total_bytes overflowed u64",
                })?;
        (bitsets_end, total)
    } else {
        (0_u64, bitsets_end)
    };
    let total_usize = usize::try_from(total_bytes).map_err(|_| PostingsError::LayoutOverflow {
        reason: "DENSE_BITSET total_bytes exceeds usize",
    })?;

    let mut flags = 0_u8;
    if has_freqs {
        flags |= DENSE_FLAG_HAS_FREQS;
    }
    if all_tf_one {
        flags |= DENSE_FLAG_ALL_TF_ONE;
    }

    let header = DenseBitsetHeader {
        magic: DENSE_BITSET_MAGIC,
        version: DENSE_BITSET_FORMAT_VERSION,
        flags,
        reserved_flags: 0,
        doc_freq,
        chunk_count,
        total_term_freq,
        first_doc_id,
        last_doc_id,
        chunks_offset,
        tf_offset,
        total_bytes,
        reserved: [0_u8; 4],
        header_crc32: 0,
    }
    .with_computed_crc();

    let out_start = out.len();
    out.reserve(total_usize);
    out.extend_from_slice(&header.to_le_bytes());
    for entry in &dir_entries {
        out.extend_from_slice(&entry.to_le_bytes());
    }
    let pad = (chunks_offset - dir_end) as usize;
    if pad > 0 {
        out.resize(out.len() + pad, 0);
    }
    out.extend_from_slice(&bitsets_buf);
    if has_tf_stream {
        out.extend_from_slice(&tf_buf);
    }
    debug_assert_eq!(out.len() - out_start, total_usize);
    Ok((header, total_usize))
}

fn validate_dense_postings(
    postings: &[PostingInput],
    has_freqs: bool,
) -> Result<(u32, u64), PostingsError> {
    if postings.is_empty() {
        return Err(PostingsError::EmptyPostings);
    }
    let doc_freq = u32::try_from(postings.len())
        .map_err(|_| PostingsError::InvalidDocCount { doc_freq: u32::MAX })?;
    if doc_freq > MAX_DOC_ID + 1 {
        return Err(PostingsError::InvalidDocCount { doc_freq });
    }
    let mut total_term_freq = 0_u64;
    let mut prev_doc: Option<u32> = None;
    for p in postings {
        if p.doc_id > MAX_DOC_ID {
            return Err(PostingsError::DocIdOutOfRange { doc_id: p.doc_id });
        }
        if prev_doc.is_some_and(|prev| p.doc_id <= prev) {
            return Err(PostingsError::NonMonotonicDocIds);
        }
        if p.freq == 0 {
            return Err(PostingsError::InvalidFrequency { freq: p.freq });
        }
        let eff_freq = if has_freqs { p.freq } else { 1 };
        total_term_freq = total_term_freq.checked_add(u64::from(eff_freq)).ok_or(
            PostingsError::LayoutOverflow {
                reason: "total_term_freq overflowed u64",
            },
        )?;
        prev_doc = Some(p.doc_id);
    }
    Ok((doc_freq, total_term_freq))
}

/// Zero-copy reader over a validated `DENSE_BITSET` container.
#[derive(Debug, Clone, Copy)]
pub struct DenseBitsetReader<'a> {
    data: &'a [u8],
    header: DenseBitsetHeader,
    codec: Bp128Codec,
    contiguous_chunks: bool,
    first_chunk_id: u32,
}

impl<'a> DenseBitsetReader<'a> {
    /// Opens and validates a `DENSE_BITSET` container using runtime CPU SIMD detection
    /// (`Arch::Scalar` under Miri).
    pub fn open(bytes: &'a [u8]) -> Result<Self, PostingsError> {
        Self::open_with_codec(bytes, Bp128Codec::new())
    }

    /// Opens and validates a `DENSE_BITSET` container pinned to an explicit [`pulp::Arch`].
    pub fn open_with_arch(bytes: &'a [u8], arch: Arch) -> Result<Self, PostingsError> {
        Self::open_with_codec(bytes, Bp128Codec::with_arch(arch))
    }

    /// Opens and validates a `DENSE_BITSET` container using an explicit [`Bp128Codec`].
    pub fn open_with_codec(bytes: &'a [u8], codec: Bp128Codec) -> Result<Self, PostingsError> {
        let (header, data, dir_end, bitset_region_end) = validate_header_and_bounds(bytes)?;
        let has_tf_stream = header.has_tf_stream();

        // Verify directory alignment padding bytes are zero.
        let dir_end_usize = dir_end as usize;
        let chunks_offset_usize = header.chunks_offset as usize;
        if data[dir_end_usize..chunks_offset_usize]
            .iter()
            .any(|&b| b != 0)
        {
            return Err(PostingsError::CorruptBlock {
                reason: "non-zero padding bytes between DENSE_BITSET directory and chunks",
            });
        }

        let chunk_count = header.chunk_count as usize;
        let mut prev_chunk_id: Option<u32> = None;
        let mut first_chunk_id = 0_u32;
        let mut contiguous_chunks = true;
        let mut total_docs = 0_u64;
        let mut next_min_bitset_rel = 0_u64;
        let mut prev_tf_rel: Option<u64> = None;
        let mut first_entry: Option<DenseChunkDirEntry> = None;
        let mut last_entry: Option<DenseChunkDirEntry> = None;
        let tf_region_len = if has_tf_stream {
            header.total_bytes - header.tf_offset
        } else {
            0
        };

        for idx in 0..chunk_count {
            let entry = decode_dir_entry_at(data, idx)?;
            if let Some(prev) = prev_chunk_id {
                if entry.chunk_id <= prev {
                    return Err(PostingsError::CorruptBlock {
                        reason: "DENSE_BITSET chunk_id values must be strictly ascending",
                    });
                }
                if entry.chunk_id != prev + 1 {
                    contiguous_chunks = false;
                }
            } else {
                first_chunk_id = entry.chunk_id;
                first_entry = Some(entry);
            }
            prev_chunk_id = Some(entry.chunk_id);
            total_docs += u64::from(entry.chunk_doc_count);

            if entry.is_all_set() {
                if entry.chunk_doc_count as usize != DENSE_CHUNK_DOCS
                    || entry.bitset_rel_offset != 0
                {
                    return Err(PostingsError::CorruptBlock {
                        reason: "ALL_SET chunk must have chunk_doc_count == 4096 and bitset_rel_offset == 0",
                    });
                }
            } else {
                if !entry
                    .bitset_rel_offset
                    .is_multiple_of(POSTINGS_BLOCK_ALIGN as u64)
                {
                    return Err(PostingsError::CorruptBlock {
                        reason: "DENSE_BITSET chunk bitset_rel_offset is not 64B-aligned",
                    });
                }
                if entry.bitset_rel_offset < next_min_bitset_rel {
                    return Err(PostingsError::CorruptBlock {
                        reason: "DENSE_BITSET chunk bitset_rel_offset is non-monotonic or overlapping",
                    });
                }
                let bitset_abs = header
                    .chunks_offset
                    .checked_add(entry.bitset_rel_offset)
                    .ok_or(PostingsError::CorruptBlock {
                        reason: "DENSE_BITSET chunk bitset offset overflow",
                    })?;
                let bitset_end = bitset_abs.checked_add(DENSE_CHUNK_BYTES as u64).ok_or(
                    PostingsError::CorruptBlock {
                        reason: "DENSE_BITSET chunk bitset end overflow",
                    },
                )?;
                if bitset_end > bitset_region_end {
                    return Err(PostingsError::CorruptBlock {
                        reason: "truncated DENSE_BITSET chunk bitset payload",
                    });
                }
                next_min_bitset_rel = entry.bitset_rel_offset + DENSE_CHUNK_BYTES as u64;
                let pop = count_chunk_ones(data, bitset_abs as usize);
                if pop != u32::from(entry.chunk_doc_count) {
                    return Err(PostingsError::CorruptBlock {
                        reason: "DENSE_BITSET chunk popcount disagrees with chunk_doc_count",
                    });
                }
            }

            if has_tf_stream {
                if idx == 0 {
                    if entry.tf_rel_offset != 0 {
                        return Err(PostingsError::CorruptBlock {
                            reason: "first DENSE_BITSET chunk tf_rel_offset must be 0",
                        });
                    }
                } else if prev_tf_rel.is_some_and(|p| entry.tf_rel_offset <= p) {
                    return Err(PostingsError::CorruptBlock {
                        reason: "DENSE_BITSET chunk tf_rel_offset must be strictly ascending",
                    });
                }
                if entry.tf_rel_offset >= tf_region_len {
                    return Err(PostingsError::CorruptBlock {
                        reason: "DENSE_BITSET chunk tf_rel_offset out of bounds",
                    });
                }
                if let Some(prev_off) = prev_tf_rel {
                    validate_chunk_tf_header(
                        data,
                        header.tf_offset,
                        prev_off,
                        entry.tf_rel_offset,
                    )?;
                }
                prev_tf_rel = Some(entry.tf_rel_offset);
            } else if entry.tf_rel_offset != 0 || entry.chunk_max_tf != 1 {
                return Err(PostingsError::CorruptBlock {
                    reason: "scoreless/all_tf_one chunk must have tf_rel_offset == 0 and chunk_max_tf == 1",
                });
            }

            if idx + 1 == chunk_count {
                last_entry = Some(entry);
            }
        }

        if has_tf_stream {
            let last_tf_rel = prev_tf_rel.expect("at least one chunk");
            validate_chunk_tf_header(data, header.tf_offset, last_tf_rel, tf_region_len)?;
        }

        if total_docs != u64::from(header.doc_freq) {
            return Err(PostingsError::CorruptBlock {
                reason: "sum of DENSE_BITSET chunk_doc_count disagrees with header.doc_freq",
            });
        }

        let first = first_entry.expect("at least one chunk");
        let last = last_entry.expect("at least one chunk");
        if first.chunk_id != (header.first_doc_id >> DENSE_CHUNK_SHIFT)
            || last.chunk_id != (header.last_doc_id >> DENSE_CHUNK_SHIFT)
        {
            return Err(PostingsError::CorruptBlock {
                reason: "DENSE_BITSET first/last chunk_id disagrees with header first/last docID",
            });
        }

        let actual_first = first_doc_in_chunk(data, header.chunks_offset, first);
        let actual_last = last_doc_in_chunk(data, header.chunks_offset, last);
        if actual_first != header.first_doc_id || actual_last != header.last_doc_id {
            return Err(PostingsError::CorruptBlock {
                reason: "DENSE_BITSET header first/last docID disagrees with chunk bitsets",
            });
        }

        Ok(Self {
            data,
            header,
            codec,
            contiguous_chunks,
            first_chunk_id,
        })
    }

    /// Opens a previously validated `DENSE_BITSET` container using only `O(1)` header and bounds
    /// checks (skipping the per-chunk directory walk and popcount verification).
    ///
    /// Callers MUST ensure `bytes` has already passed [`Self::open_with_codec`].
    pub fn open_validated(bytes: &'a [u8]) -> Result<Self, PostingsError> {
        Self::open_validated_with_codec(bytes, Bp128Codec::new())
    }

    /// Opens a previously validated `DENSE_BITSET` container with an explicit [`Bp128Codec`]
    /// using only `O(1)` header and bounds checks.
    ///
    /// Callers MUST ensure `bytes` has already passed [`Self::open_with_codec`].
    pub fn open_validated_with_codec(
        bytes: &'a [u8],
        codec: Bp128Codec,
    ) -> Result<Self, PostingsError> {
        let (header, data, _, _) = validate_header_and_bounds(bytes)?;
        let chunk_count = header.chunk_count as usize;
        let first_chunk_id = read_chunk_id_unchecked(data, 0);
        let last_chunk_id = read_chunk_id_unchecked(data, chunk_count - 1);
        let contiguous_chunks = last_chunk_id
            .checked_sub(first_chunk_id)
            .is_some_and(|diff| u64::from(diff) + 1 == header.chunk_count as u64);

        Ok(Self {
            data,
            header,
            codec,
            contiguous_chunks,
            first_chunk_id,
        })
    }

    /// Borrows the validated [`DenseBitsetHeader`].
    #[must_use]
    #[inline]
    pub const fn header(&self) -> &DenseBitsetHeader {
        &self.header
    }

    /// Borrows the exact container wire bytes.
    #[must_use]
    #[inline]
    pub const fn as_bytes(&self) -> &'a [u8] {
        self.data
    }

    /// Returns the number of populated 4096-doc chunks.
    #[must_use]
    #[inline]
    pub const fn chunk_count(&self) -> usize {
        self.header.chunk_count as usize
    }

    /// Returns `true` when chunk IDs form a contiguous dense range (`O(1)` chunk lookup).
    #[must_use]
    #[inline]
    pub const fn has_contiguous_chunks(&self) -> bool {
        self.contiguous_chunks
    }

    /// Returns the active [`pulp::Arch`] used for SIMD mask operations.
    #[must_use]
    #[inline]
    pub const fn arch(&self) -> Arch {
        self.codec.arch()
    }

    /// Reads the chunk directory entry at ordinal `idx` (`0..chunk_count()`).
    #[must_use]
    #[inline]
    pub fn chunk_entry(&self, idx: usize) -> Option<DenseChunkDirEntry> {
        if idx >= self.chunk_count() {
            return None;
        }
        Some(read_dir_entry_unchecked(self.data, idx))
    }

    /// Looks up the directory entry for `chunk_id = doc_id >> 12` (`O(1)` contiguous, `O(log C)`
    /// binary search for gapped containers).
    #[must_use]
    #[inline]
    pub fn find_chunk(&self, chunk_id: u32) -> Option<DenseChunkDirEntry> {
        self.find_chunk_with_index(chunk_id).map(|(_, entry)| entry)
    }

    /// Upper-bound impact `(max_tf, min_norm)` of every posting in the directory chunk covering
    /// the 1024-doc window starting at `base_doc`, without reading any bitset or tf bytes.
    ///
    /// Returns `None` when the container has no posting in that window's chunk. For an unaligned
    /// `base_doc` the loosest bound `(u32::MAX, 0)` is returned.
    #[must_use]
    #[inline]
    pub fn window_impact_bound(&self, base_doc: u32) -> Option<(u32, u8)> {
        if (base_doc & 1023) != 0 {
            return Some((u32::MAX, 0));
        }
        if base_doc > self.header.last_doc_id
            || base_doc.saturating_add(1023) < self.header.first_doc_id
        {
            return None;
        }
        let entry = self.find_chunk(base_doc >> DENSE_CHUNK_SHIFT)?;
        Some((entry.chunk_max_tf, entry.chunk_min_norm))
    }

    /// Returns `true` if `doc_id` is set in this container.
    #[must_use]
    pub fn contains(&self, doc_id: u32) -> bool {
        if doc_id < self.header.first_doc_id || doc_id > self.header.last_doc_id {
            return false;
        }
        let Some(entry) = self.find_chunk(doc_id >> DENSE_CHUNK_SHIFT) else {
            return false;
        };
        if entry.is_all_set() {
            return true;
        }
        let local = (doc_id & (DENSE_CHUNK_DOCS as u32 - 1)) as usize;
        let byte_idx =
            (self.header.chunks_offset + entry.bitset_rel_offset) as usize + (local >> 3);
        ((self.data[byte_idx] >> (local & 7)) & 1) != 0
    }

    /// Opens a [`DenseBitsetCursor`] positioned before the first matching document.
    #[must_use]
    #[inline]
    pub fn cursor(&self) -> DenseBitsetCursor<'a> {
        DenseBitsetCursor::new(*self)
    }

    /// Returns the 1024-doc bitmask covering `[base_doc, base_doc + 1024)`, or `None` when empty.
    ///
    /// When `base_doc % 1024 == 0`, reads the aligned 128-byte sub-window with zero bit shifts.
    #[must_use]
    #[inline]
    pub fn window_mask_1024(&self, base_doc: u32) -> Option<[u64; DENSE_WINDOW_WORDS]> {
        if (base_doc & 1023) == 0 {
            if base_doc > self.header.last_doc_id
                || base_doc.saturating_add(1023) < self.header.first_doc_id
            {
                return None;
            }
            let entry = self.find_chunk(base_doc >> DENSE_CHUNK_SHIFT)?;
            if entry.is_all_set() {
                return Some([u64::MAX; DENSE_WINDOW_WORDS]);
            }
            let win_idx = ((base_doc >> 10) & 3) as usize;
            let words = self.load_window_words(entry, win_idx);
            if words.iter().all(|&w| w == 0) {
                None
            } else {
                Some(words)
            }
        } else {
            let words = self.unaligned_window_words(base_doc);
            if words.iter().all(|&w| w == 0) {
                None
            } else {
                Some(words)
            }
        }
    }

    /// Intersects `in_out_mask` in-place with the 1024-doc window `[base_doc, base_doc + 1024)`
    /// via safe `pulp` SIMD `AND` and returns the resulting popcount.
    ///
    /// When `base_doc % 1024 == 0`, performs zero bit shifts.
    #[inline]
    pub fn intersect_window_1024(
        &self,
        base_doc: u32,
        in_out_mask: &mut [u64; DENSE_WINDOW_WORDS],
    ) -> u32 {
        if (base_doc & 1023) == 0 {
            if base_doc > self.header.last_doc_id
                || base_doc.saturating_add(1023) < self.header.first_doc_id
            {
                *in_out_mask = [0_u64; DENSE_WINDOW_WORDS];
                return 0;
            }
            let Some(entry) = self.find_chunk(base_doc >> DENSE_CHUNK_SHIFT) else {
                *in_out_mask = [0_u64; DENSE_WINDOW_WORDS];
                return 0;
            };
            self.intersect_entry_window_1024(entry, ((base_doc >> 10) & 3) as usize, in_out_mask)
        } else {
            let term_words = self.unaligned_window_words(base_doc);
            self.codec.arch().dispatch(AndInPlaceMask1024Kernel {
                in_out: in_out_mask,
                term: &term_words,
            })
        }
    }

    /// Unions `in_out_mask` in-place with the 1024-doc window `[base_doc, base_doc + 1024)` via
    /// safe `pulp` SIMD `OR` and returns the resulting popcount.
    ///
    /// When `base_doc % 1024 == 0`, performs zero bit shifts.
    #[inline]
    pub fn union_window_1024(
        &self,
        base_doc: u32,
        in_out_mask: &mut [u64; DENSE_WINDOW_WORDS],
    ) -> u32 {
        if (base_doc & 1023) == 0 {
            if base_doc > self.header.last_doc_id
                || base_doc.saturating_add(1023) < self.header.first_doc_id
            {
                return popcount_mask_1024(in_out_mask);
            }
            let Some(entry) = self.find_chunk(base_doc >> DENSE_CHUNK_SHIFT) else {
                return popcount_mask_1024(in_out_mask);
            };
            if entry.is_all_set() {
                *in_out_mask = [u64::MAX; DENSE_WINDOW_WORDS];
                return SELECTION_MASK_DOCS;
            }
            let win_bytes = self.window_bytes(entry, ((base_doc >> 10) & 3) as usize);
            union_window_bytes_simd(self.codec.arch(), win_bytes, in_out_mask)
        } else {
            let term_words = self.unaligned_window_words(base_doc);
            self.codec.arch().dispatch(OrInPlaceMask1024Kernel {
                in_out: in_out_mask,
                term: &term_words,
            })
        }
    }

    /// Intersects `live_mask` with the 1024-doc window `[base_doc, base_doc + 1024)` into
    /// `out_mask`, writes matching term frequencies into `out_tfs[doc_offset]`, and returns the
    /// number of active matching documents.
    ///
    /// When `!has_freqs || all_tf_one`, writes `1` with zero `tf` decoding. For variable-`tf`
    /// terms, jumps directly to window `w`'s `tf` sub-stream via `window_tf_offsets[w]` without
    /// scanning earlier windows in the chunk.
    pub fn extract_window_tfs_1024(
        &self,
        base_doc: u32,
        live_mask: &[u64; DENSE_WINDOW_WORDS],
        out_mask: &mut [u64; DENSE_WINDOW_WORDS],
        out_tfs: &mut [u32; DENSE_WINDOW_DOCS],
    ) -> Result<u32, PostingsError> {
        if (base_doc & 1023) == 0 {
            if base_doc > self.header.last_doc_id
                || base_doc.saturating_add(1023) < self.header.first_doc_id
            {
                *out_mask = [0_u64; DENSE_WINDOW_WORDS];
                return Ok(0);
            }
            let Some((chunk_idx, entry)) =
                self.find_chunk_with_index(base_doc >> DENSE_CHUNK_SHIFT)
            else {
                *out_mask = [0_u64; DENSE_WINDOW_WORDS];
                return Ok(0);
            };
            let win_idx = ((base_doc >> 10) & 3) as usize;
            let term_words = if entry.is_all_set() {
                [u64::MAX; DENSE_WINDOW_WORDS]
            } else {
                self.load_window_words(entry, win_idx)
            };
            let count = self.codec.arch().dispatch(AndOutMask1024Kernel {
                a: live_mask,
                b: &term_words,
                out: out_mask,
            });
            if count == 0 {
                return Ok(0);
            }
            if !self.header.has_tf_stream() {
                scatter_ones(out_mask, out_tfs);
                return Ok(count);
            }

            let mut win_tfs = [0_u32; DENSE_WINDOW_DOCS];
            let mut prefix_counts = [0_u16; DENSE_WINDOW_WORDS];
            let win_docs = build_word_prefix_counts(&term_words, &mut prefix_counts);
            self.decode_window_tfs_into(chunk_idx, entry, win_idx, win_docs, &mut win_tfs)?;

            for (wi, &mask_word) in out_mask.iter().enumerate() {
                let mut m = mask_word;
                if m == 0 {
                    continue;
                }
                let tw = term_words[wi];
                let base_rank = prefix_counts[wi] as usize;
                let base_out = wi * 64;
                while m != 0 {
                    let bit = m.trailing_zeros();
                    m &= m - 1;
                    let below_mask = (1_u64 << bit) - 1;
                    let rank = base_rank + (tw & below_mask).count_ones() as usize;
                    out_tfs[base_out + bit as usize] = win_tfs[rank];
                }
            }
            Ok(count)
        } else {
            let term_words = self.unaligned_window_words(base_doc);
            let count = self.codec.arch().dispatch(AndOutMask1024Kernel {
                a: live_mask,
                b: &term_words,
                out: out_mask,
            });
            if count == 0 {
                return Ok(0);
            }
            if !self.header.has_tf_stream() {
                scatter_ones(out_mask, out_tfs);
                return Ok(count);
            }

            let w0_base = base_doc & !1023;
            let split = 1024 - (base_doc & 1023);
            let mut w0_state: Option<(
                [u64; DENSE_WINDOW_WORDS],
                [u16; DENSE_WINDOW_WORDS],
                [u32; DENSE_WINDOW_DOCS],
            )> = None;
            let mut w1_state: Option<(
                [u64; DENSE_WINDOW_WORDS],
                [u16; DENSE_WINDOW_WORDS],
                [u32; DENSE_WINDOW_DOCS],
            )> = None;

            for (wi, &mask_word) in out_mask.iter().enumerate() {
                let mut m = mask_word;
                while m != 0 {
                    let bit = m.trailing_zeros();
                    m &= m - 1;
                    let rel_doc = (wi as u32) * 64 + bit;
                    let (aligned_base, state_slot) = if rel_doc < split {
                        (w0_base, &mut w0_state)
                    } else {
                        (w0_base + 1024, &mut w1_state)
                    };
                    if state_slot.is_none() {
                        let (c_idx, entry) = self
                            .find_chunk_with_index(aligned_base >> DENSE_CHUNK_SHIFT)
                            .ok_or(PostingsError::CorruptBlock {
                                reason: "matched bit referenced missing aligned DENSE_BITSET chunk",
                            })?;
                        let w_idx = ((aligned_base >> 10) & 3) as usize;
                        let words = if entry.is_all_set() {
                            [u64::MAX; DENSE_WINDOW_WORDS]
                        } else {
                            self.load_window_words(entry, w_idx)
                        };
                        let mut prefixes = [0_u16; DENSE_WINDOW_WORDS];
                        let w_docs = build_word_prefix_counts(&words, &mut prefixes);
                        let mut tfs = [0_u32; DENSE_WINDOW_DOCS];
                        self.decode_window_tfs_into(c_idx, entry, w_idx, w_docs, &mut tfs)?;
                        *state_slot = Some((words, prefixes, tfs));
                    }
                    let (words, prefixes, tfs) = state_slot.as_ref().expect("populated above");
                    let doc_id = base_doc + rel_doc;
                    let local_win_doc = (doc_id & 1023) as usize;
                    let w_word = local_win_doc >> 6;
                    let w_bit = local_win_doc & 63;
                    let below_mask = (1_u64 << w_bit) - 1;
                    let rank = prefixes[w_word] as usize
                        + (words[w_word] & below_mask).count_ones() as usize;
                    out_tfs[rel_doc as usize] = tfs[rank];
                }
            }
            Ok(count)
        }
    }

    /// Writes the term-document mask of the 1024-aligned window `[base_doc, base_doc + 1024)` into
    /// `out_words` and the term frequencies of its documents, in document order, into the first
    /// `count` entries of `out_tfs`, returning `count`.
    ///
    /// Every document of the term is reported, whether or not it is live. Writes `1` for every
    /// document when the container carries no tf stream. `base_doc` must be a multiple of `1024`.
    pub fn window_term_tfs_1024(
        &self,
        base_doc: u32,
        out_words: &mut [u64; DENSE_WINDOW_WORDS],
        out_tfs: &mut [u32; DENSE_WINDOW_DOCS],
    ) -> Result<u32, PostingsError> {
        debug_assert_eq!(base_doc & 1023, 0);
        *out_words = [0_u64; DENSE_WINDOW_WORDS];
        if base_doc > self.header.last_doc_id
            || base_doc.saturating_add(1023) < self.header.first_doc_id
        {
            return Ok(0);
        }
        let Some((chunk_idx, entry)) = self.find_chunk_with_index(base_doc >> DENSE_CHUNK_SHIFT)
        else {
            return Ok(0);
        };
        let win_idx = ((base_doc >> 10) & 3) as usize;
        let words = self.load_window_words(entry, win_idx);
        let mut prefix_counts = [0_u16; DENSE_WINDOW_WORDS];
        let win_docs = build_word_prefix_counts(&words, &mut prefix_counts);
        *out_words = words;
        if win_docs == 0 {
            return Ok(0);
        }
        if self.header.has_tf_stream() {
            self.decode_window_tfs_into(chunk_idx, entry, win_idx, win_docs, out_tfs)?;
        } else {
            out_tfs[..win_docs].fill(1);
        }
        Ok(win_docs as u32)
    }

    #[inline]
    fn find_chunk_with_index(&self, chunk_id: u32) -> Option<(usize, DenseChunkDirEntry)> {
        if chunk_id < self.first_chunk_id {
            return None;
        }
        let count = self.chunk_count();
        if self.contiguous_chunks {
            let idx = (chunk_id - self.first_chunk_id) as usize;
            if idx >= count {
                return None;
            }
            return Some((idx, read_dir_entry_unchecked(self.data, idx)));
        }
        let mut lo = 0usize;
        let mut hi = count;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let mid_id = read_chunk_id_unchecked(self.data, mid);
            if mid_id < chunk_id {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        if lo < count && read_chunk_id_unchecked(self.data, lo) == chunk_id {
            Some((lo, read_dir_entry_unchecked(self.data, lo)))
        } else {
            None
        }
    }

    /// Returns the first chunk index whose `chunk_id >= target_chunk_id`.
    #[inline]
    fn lower_bound_chunk(&self, target_chunk_id: u32) -> Option<(usize, DenseChunkDirEntry)> {
        let count = self.chunk_count();
        if self.contiguous_chunks {
            let idx = if target_chunk_id <= self.first_chunk_id {
                0
            } else {
                (target_chunk_id - self.first_chunk_id) as usize
            };
            if idx >= count {
                return None;
            }
            return Some((idx, read_dir_entry_unchecked(self.data, idx)));
        }
        let mut lo = 0usize;
        let mut hi = count;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if read_chunk_id_unchecked(self.data, mid) < target_chunk_id {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        if lo < count {
            Some((lo, read_dir_entry_unchecked(self.data, lo)))
        } else {
            None
        }
    }

    #[inline]
    fn window_bytes(&self, entry: DenseChunkDirEntry, win_idx: usize) -> &'a [u8] {
        debug_assert!(!entry.is_all_set());
        debug_assert!(win_idx < DENSE_WINDOWS_PER_CHUNK);
        let start = (self.header.chunks_offset + entry.bitset_rel_offset) as usize
            + win_idx * DENSE_WINDOW_BYTES;
        &self.data[start..start + DENSE_WINDOW_BYTES]
    }

    #[inline]
    fn load_window_words(
        &self,
        entry: DenseChunkDirEntry,
        win_idx: usize,
    ) -> [u64; DENSE_WINDOW_WORDS] {
        if entry.is_all_set() {
            return [u64::MAX; DENSE_WINDOW_WORDS];
        }
        decode_window_words_le(self.window_bytes(entry, win_idx))
    }

    #[inline]
    fn aligned_window_words(&self, aligned_base_doc: u32) -> [u64; DENSE_WINDOW_WORDS] {
        if aligned_base_doc > self.header.last_doc_id
            || aligned_base_doc.saturating_add(1023) < self.header.first_doc_id
        {
            return [0_u64; DENSE_WINDOW_WORDS];
        }
        let Some(entry) = self.find_chunk(aligned_base_doc >> DENSE_CHUNK_SHIFT) else {
            return [0_u64; DENSE_WINDOW_WORDS];
        };
        if entry.is_all_set() {
            [u64::MAX; DENSE_WINDOW_WORDS]
        } else {
            self.load_window_words(entry, ((aligned_base_doc >> 10) & 3) as usize)
        }
    }

    fn unaligned_window_words(&self, base_doc: u32) -> [u64; DENSE_WINDOW_WORDS] {
        let w0_base = base_doc & !1023;
        if w0_base > MAX_DOC_ID {
            return [0_u64; DENSE_WINDOW_WORDS];
        }
        let w0 = self.aligned_window_words(w0_base);
        let w1 = match w0_base.checked_add(1024) {
            Some(next) if next <= MAX_DOC_ID => self.aligned_window_words(next),
            _ => [0_u64; DENSE_WINDOW_WORDS],
        };
        let doc_off = (base_doc & 1023) as usize;
        let word_off = doc_off >> 6;
        let bit_shift = (doc_off & 63) as u32;
        let mut out = [0_u64; DENSE_WINDOW_WORDS];
        if bit_shift == 0 {
            for (i, dst) in out.iter_mut().enumerate() {
                let idx = word_off + i;
                *dst = if idx < DENSE_WINDOW_WORDS {
                    w0[idx]
                } else {
                    w1[idx - DENSE_WINDOW_WORDS]
                };
            }
        } else {
            let inv_shift = 64 - bit_shift;
            for (i, dst) in out.iter_mut().enumerate() {
                let idx = word_off + i;
                let lo = if idx < DENSE_WINDOW_WORDS {
                    w0[idx]
                } else {
                    w1[idx - DENSE_WINDOW_WORDS]
                };
                let next_idx = idx + 1;
                let hi = if next_idx < DENSE_WINDOW_WORDS {
                    w0[next_idx]
                } else if next_idx < 2 * DENSE_WINDOW_WORDS {
                    w1[next_idx - DENSE_WINDOW_WORDS]
                } else {
                    0
                };
                *dst = (lo >> bit_shift) | (hi << inv_shift);
            }
        }
        out
    }

    #[inline]
    fn intersect_entry_window_1024(
        &self,
        entry: DenseChunkDirEntry,
        win_idx: usize,
        in_out_mask: &mut [u64; DENSE_WINDOW_WORDS],
    ) -> u32 {
        if entry.is_all_set() {
            return popcount_mask_1024(in_out_mask);
        }
        let win_bytes = self.window_bytes(entry, win_idx);
        intersect_window_bytes_simd(self.codec.arch(), win_bytes, in_out_mask)
    }

    fn decode_window_tfs_into(
        &self,
        chunk_idx: usize,
        entry: DenseChunkDirEntry,
        win_idx: usize,
        win_docs: usize,
        out_tfs: &mut [u32; DENSE_WINDOW_DOCS],
    ) -> Result<(), PostingsError> {
        debug_assert!(self.header.has_tf_stream());
        debug_assert!(win_idx < DENSE_WINDOWS_PER_CHUNK);

        let tf_start = (self.header.tf_offset + entry.tf_rel_offset) as usize;
        let tf_end = if chunk_idx + 1 < self.chunk_count() {
            let next_entry = read_dir_entry_unchecked(self.data, chunk_idx + 1);
            (self.header.tf_offset + next_entry.tf_rel_offset) as usize
        } else {
            self.data.len()
        };
        let payload_start = tf_start + DENSE_CHUNK_TF_HEADER_LEN;
        let offsets = read_tf_window_offsets(&self.data[tf_start..payload_start]);
        let win_start = payload_start + offsets[win_idx] as usize;
        let win_end = if win_idx + 1 < DENSE_WINDOWS_PER_CHUNK {
            payload_start + offsets[win_idx + 1] as usize
        } else {
            tf_end
        };
        let win_slice = &self.data[win_start..win_end];

        if win_docs == 0 {
            if !win_slice.is_empty() {
                return Err(PostingsError::CorruptBlock {
                    reason: "empty DENSE_BITSET window contains non-empty tf sub-stream",
                });
            }
            return Ok(());
        }

        let full_blocks = win_docs / BLOCK_LEN;
        let tail_len = win_docs % BLOCK_LEN;
        let mut pos = 0usize;

        if full_blocks > 0 {
            if win_slice.len() < full_blocks {
                return Err(PostingsError::CorruptBlock {
                    reason: "truncated DENSE_BITSET tf block headers",
                });
            }
            let mut headers = [TfBlockHeader {
                bit_width: 0,
                all_tf_one: true,
            }; MAX_TF_BLOCKS_PER_WINDOW];
            for (hdr, &tag) in headers[..full_blocks]
                .iter_mut()
                .zip(&win_slice[..full_blocks])
            {
                if tag == TF_TAG_ALL_ONE {
                    *hdr = TfBlockHeader {
                        bit_width: 0,
                        all_tf_one: true,
                    };
                } else if tag <= MAX_BIT_WIDTH {
                    *hdr = TfBlockHeader {
                        bit_width: tag,
                        all_tf_one: false,
                    };
                } else {
                    return Err(PostingsError::CorruptBlock {
                        reason: "invalid DENSE_BITSET tf block tag byte",
                    });
                }
            }
            pos = full_blocks;

            let mut decoded_blocks = [[0_u32; BLOCK_LEN]; MAX_TF_BLOCKS_PER_WINDOW];
            let consumed = self.codec.unpack_tfs_batch(
                &headers[..full_blocks],
                &win_slice[pos..],
                &mut decoded_blocks[..full_blocks],
            )?;
            pos += consumed;

            for (b_idx, block) in decoded_blocks[..full_blocks].iter().enumerate() {
                for &tf in block {
                    if tf == 0 || tf > entry.chunk_max_tf {
                        return Err(PostingsError::CorruptBlock {
                            reason: "DENSE_BITSET decoded tf outside 1..=chunk_max_tf",
                        });
                    }
                }
                out_tfs[b_idx * BLOCK_LEN..(b_idx + 1) * BLOCK_LEN].copy_from_slice(block);
            }
        }

        if tail_len > 0 {
            if pos >= win_slice.len() {
                return Err(PostingsError::CorruptBlock {
                    reason: "truncated DENSE_BITSET tf tail tag",
                });
            }
            let tail_tag = win_slice[pos];
            pos += 1;
            let tail_out = &mut out_tfs[full_blocks * BLOCK_LEN..win_docs];
            if tail_tag == TF_TAG_ALL_ONE {
                tail_out.fill(1);
            } else if tail_tag == TF_TAIL_TAG_VARINT {
                for slot in tail_out.iter_mut() {
                    let (tf, used) = decode_varint_u32(&win_slice[pos..])?;
                    pos += used;
                    if tf == 0 || tf > entry.chunk_max_tf {
                        return Err(PostingsError::CorruptBlock {
                            reason: "DENSE_BITSET decoded tail tf outside 1..=chunk_max_tf",
                        });
                    }
                    *slot = tf;
                }
            } else {
                return Err(PostingsError::CorruptBlock {
                    reason: "invalid DENSE_BITSET tf tail tag byte",
                });
            }
        }

        if pos != win_slice.len() {
            return Err(PostingsError::CorruptBlock {
                reason: "trailing bytes in DENSE_BITSET window tf sub-stream",
            });
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DenseCursorState {
    BeforeStart,
    AtDoc,
    Exhausted,
}

#[derive(Debug, Clone)]
struct WindowTfCache {
    chunk_idx: usize,
    win_idx: usize,
    word_prefix_counts: [u16; DENSE_WINDOW_WORDS],
    tfs: [u32; DENSE_WINDOW_DOCS],
}

/// Cursor over a [`DenseBitsetReader`] matching `PostingsCursor` semantics bit-for-bit.
#[derive(Debug, Clone)]
pub struct DenseBitsetCursor<'a> {
    reader: DenseBitsetReader<'a>,
    position: DenseCursorState,
    current_doc: u32,
    current_freq: Cell<u32>,
    chunk_idx: usize,
    cached_entry: Option<DenseChunkDirEntry>,
    cached_win_idx: usize,
    cached_win_words: [u64; DENSE_WINDOW_WORDS],
    word_idx: usize,
    pending_word: u64,
    lookup_cached_entry: Option<DenseChunkDirEntry>,
    tf_cache: RefCell<Option<Box<WindowTfCache>>>,
    last_error: OnceCell<PostingsError>,
}

impl<'a> DenseBitsetCursor<'a> {
    /// Creates a new cursor positioned before the first matching document.
    #[must_use]
    #[inline]
    pub fn new(reader: DenseBitsetReader<'a>) -> Self {
        Self {
            reader,
            position: DenseCursorState::BeforeStart,
            current_doc: NO_MORE_DOCS,
            current_freq: Cell::new(0),
            chunk_idx: 0,
            cached_entry: None,
            cached_win_idx: 0,
            cached_win_words: [0_u64; DENSE_WINDOW_WORDS],
            word_idx: 0,
            pending_word: 0,
            lookup_cached_entry: None,
            tf_cache: RefCell::new(None),
            last_error: OnceCell::new(),
        }
    }

    /// Returns the current document ID, or [`NO_MORE_DOCS`] before start or after exhaustion.
    #[must_use]
    #[inline]
    pub const fn doc(&self) -> u32 {
        match self.position {
            DenseCursorState::AtDoc => self.current_doc,
            DenseCursorState::BeforeStart | DenseCursorState::Exhausted => NO_MORE_DOCS,
        }
    }

    /// Returns the current term frequency, or `0` before start or after exhaustion.
    ///
    /// When the container carries a variable `tf` stream, the current 1024-doc window's `tf`
    /// values are decoded lazily on the first `freq()` access for that window.
    #[must_use]
    #[inline]
    pub fn freq(&self) -> u32 {
        match self.position {
            DenseCursorState::AtDoc => {
                let cached = self.current_freq.get();
                if cached != 0 {
                    return cached;
                }
                let tf = self.load_current_freq();
                self.current_freq.set(tf);
                tf
            }
            DenseCursorState::BeforeStart | DenseCursorState::Exhausted => 0,
        }
    }

    #[inline]
    fn load_current_freq(&self) -> u32 {
        let Some(entry) = self.cached_entry else {
            return 0;
        };
        if !self.reader.header.has_tf_stream() {
            return 1;
        }
        let mut cache_ref = self.tf_cache.borrow_mut();
        let needs_load = !cache_ref
            .as_ref()
            .is_some_and(|c| c.chunk_idx == self.chunk_idx && c.win_idx == self.cached_win_idx);
        if needs_load && !self.ensure_tf_cache_loaded(entry, &mut cache_ref) {
            return 0;
        }
        let cache = cache_ref.as_ref().expect("tf cache loaded");
        let bit = self.current_doc & 63;
        let below_mask = (1_u64 << bit) - 1;
        let rank = cache.word_prefix_counts[self.word_idx] as usize
            + (self.cached_win_words[self.word_idx] & below_mask).count_ones() as usize;
        cache.tfs[rank]
    }

    #[cold]
    #[inline(never)]
    fn ensure_tf_cache_loaded(
        &self,
        entry: DenseChunkDirEntry,
        cache_ref: &mut Option<Box<WindowTfCache>>,
    ) -> bool {
        self.ensure_tf_cache_for(
            self.chunk_idx,
            entry,
            self.cached_win_idx,
            &self.cached_win_words,
            cache_ref,
        )
    }

    #[inline]
    fn ensure_tf_cache_for(
        &self,
        c_idx: usize,
        entry: DenseChunkDirEntry,
        win_idx: usize,
        words: &[u64; DENSE_WINDOW_WORDS],
        cache_ref: &mut Option<Box<WindowTfCache>>,
    ) -> bool {
        if cache_ref
            .as_ref()
            .is_some_and(|c| c.chunk_idx == c_idx && c.win_idx == win_idx)
        {
            return true;
        }
        let mut cache = cache_ref.take().unwrap_or_else(|| {
            Box::new(WindowTfCache {
                chunk_idx: usize::MAX,
                win_idx: usize::MAX,
                word_prefix_counts: [0_u16; DENSE_WINDOW_WORDS],
                tfs: [0_u32; DENSE_WINDOW_DOCS],
            })
        });
        let win_docs = build_word_prefix_counts(words, &mut cache.word_prefix_counts);
        if let Err(err) =
            self.reader
                .decode_window_tfs_into(c_idx, entry, win_idx, win_docs, &mut cache.tfs)
        {
            let _ = self.last_error.set(err);
            return false;
        }
        cache.chunk_idx = c_idx;
        cache.win_idx = win_idx;
        *cache_ref = Some(cache);
        true
    }

    /// Sums decoded term frequencies for the passed document slice inside `(c_idx, win_idx)`.
    /// Returns `None` if decoding failed (error recorded in `last_error`).
    fn sum_window_tf_range(
        &self,
        c_idx: usize,
        entry: DenseChunkDirEntry,
        win_idx: usize,
        words: &[u64; DENSE_WINDOW_WORDS],
        start_word_and_pending: Option<(usize, u64)>,
        end_word_and_bit: Option<(usize, u32)>,
    ) -> Option<u64> {
        let mut cache_ref = self.tf_cache.borrow_mut();
        if !self.ensure_tf_cache_for(c_idx, entry, win_idx, words, &mut cache_ref) {
            return None;
        }
        let cache = cache_ref.as_ref().expect("tf cache loaded");
        let start_rank = match start_word_and_pending {
            None => 0,
            Some((wi, pending)) => {
                cache.word_prefix_counts[wi] as usize
                    + (words[wi].count_ones() - pending.count_ones()) as usize
            }
        };
        let end_rank = match end_word_and_bit {
            None => {
                let last = DENSE_WINDOW_WORDS - 1;
                cache.word_prefix_counts[last] as usize + words[last].count_ones() as usize
            }
            Some((wi, bit)) => {
                let low_mask = (1_u64 << bit) - 1;
                cache.word_prefix_counts[wi] as usize + (words[wi] & low_mask).count_ones() as usize
            }
        };
        debug_assert!(start_rank <= end_rank);
        let sum = cache.tfs[start_rank..end_rank]
            .iter()
            .fold(0_u64, |acc, &tf| acc + u64::from(tf));
        Some(sum)
    }

    /// Borrows the backing [`DenseBitsetHeader`].
    #[must_use]
    #[inline]
    pub const fn header(&self) -> &DenseBitsetHeader {
        self.reader.header()
    }

    /// Borrows the backing [`DenseBitsetReader`].
    #[must_use]
    #[inline]
    pub const fn reader(&self) -> &DenseBitsetReader<'a> {
        &self.reader
    }

    /// Term-document mask and compact term frequencies of the 1024-aligned window starting at
    /// `base_doc`; see [`DenseBitsetReader::window_term_tfs_1024`]. Does not move the cursor.
    #[inline]
    pub fn window_term_tfs_1024(
        &self,
        base_doc: u32,
        out_words: &mut [u64; DENSE_WINDOW_WORDS],
        out_tfs: &mut [u32; DENSE_WINDOW_DOCS],
    ) -> Result<u32, PostingsError> {
        self.reader
            .window_term_tfs_1024(base_doc, out_words, out_tfs)
    }

    /// Returns the first deferred decoding error encountered during iteration, if any.
    #[must_use]
    #[inline]
    pub fn error(&self) -> Option<&PostingsError> {
        self.last_error.get()
    }

    /// Returns the current chunk's `chunk_max_tf` upper bound (`0` when no chunk is active).
    #[must_use]
    #[inline]
    pub const fn current_chunk_max_tf(&self) -> u32 {
        match self.cached_entry {
            Some(entry) => entry.chunk_max_tf,
            None => 0,
        }
    }

    /// Returns the current chunk's `chunk_min_norm` upper bound (`u8::MAX` when no chunk is active).
    #[must_use]
    #[inline]
    pub const fn current_chunk_min_norm(&self) -> u8 {
        match self.cached_entry {
            Some(entry) => entry.chunk_min_norm,
            None => u8::MAX,
        }
    }

    /// Cursor-cached `O(1)` lookup returning the 1024-doc window mask covering `base_doc`.
    #[inline]
    pub fn window_mask_1024(&mut self, base_doc: u32) -> Option<[u64; DENSE_WINDOW_WORDS]> {
        if (base_doc & 1023) == 0 {
            let entry = self.resolve_cached_chunk(base_doc >> DENSE_CHUNK_SHIFT)?;
            if entry.is_all_set() {
                return Some([u64::MAX; DENSE_WINDOW_WORDS]);
            }
            let win_idx = ((base_doc >> 10) & 3) as usize;
            let words = self.reader.load_window_words(entry, win_idx);
            if words.iter().all(|&w| w == 0) {
                None
            } else {
                Some(words)
            }
        } else {
            self.reader.window_mask_1024(base_doc)
        }
    }

    /// Cursor-cached `O(1)` SIMD `AND` intersection over `[base_doc, base_doc + 1024)`.
    #[inline]
    pub fn intersect_window_1024(
        &mut self,
        base_doc: u32,
        in_out_mask: &mut [u64; DENSE_WINDOW_WORDS],
    ) -> u32 {
        if (base_doc & 1023) == 0 {
            let Some(entry) = self.resolve_cached_chunk(base_doc >> DENSE_CHUNK_SHIFT) else {
                *in_out_mask = [0_u64; DENSE_WINDOW_WORDS];
                return 0;
            };
            self.reader.intersect_entry_window_1024(
                entry,
                ((base_doc >> 10) & 3) as usize,
                in_out_mask,
            )
        } else {
            self.reader.intersect_window_1024(base_doc, in_out_mask)
        }
    }

    /// Advances to the next matching document in strictly ascending order, returning [`NO_MORE_DOCS`]
    /// at EOF.
    pub fn next_doc(&mut self) -> u32 {
        match self.position {
            DenseCursorState::Exhausted => NO_MORE_DOCS,
            DenseCursorState::BeforeStart => self.seek_from(0),
            DenseCursorState::AtDoc => {
                if self.pending_word != 0 {
                    let bit = self.pending_word.trailing_zeros();
                    self.pending_word &= self.pending_word - 1;
                    return self.set_current_at_bit(bit);
                }

                for wi in (self.word_idx + 1)..DENSE_WINDOW_WORDS {
                    let w = self.cached_win_words[wi];
                    if w != 0 {
                        self.word_idx = wi;
                        let bit = w.trailing_zeros();
                        self.pending_word = w & (w - 1);
                        return self.set_current_at_bit(bit);
                    }
                }

                let next_base = self
                    .current_doc
                    .saturating_add(1)
                    .checked_next_multiple_of(1024)
                    .unwrap_or(NO_MORE_DOCS);
                if next_base > self.reader.header.last_doc_id || next_base == NO_MORE_DOCS {
                    return self.exhaust();
                }
                self.seek_from(next_base)
            }
        }
    }

    /// Advances to the first matching document with `doc_id >= target`, returning [`NO_MORE_DOCS`]
    /// past EOF. Forward-only: returns current `doc_id` unchanged when `doc_id >= target`.
    pub fn advance(&mut self, target: u32) -> u32 {
        if self.position == DenseCursorState::Exhausted {
            return NO_MORE_DOCS;
        }
        if target == NO_MORE_DOCS {
            return self.exhaust();
        }
        if self.position == DenseCursorState::AtDoc && target <= self.current_doc {
            return self.current_doc;
        }
        if target > self.reader.header.last_doc_id {
            return self.exhaust();
        }

        // Fast path inside currently cached chunk & 1024-doc window.
        if self.position == DenseCursorState::AtDoc
            && let Some(entry) = self.cached_entry
            && (target >> DENSE_CHUNK_SHIFT) == entry.chunk_id
            && (((target >> 10) & 3) as usize) == self.cached_win_idx
        {
            let start_word = ((target & 1023) >> 6) as usize;
            let first = self.cached_win_words[start_word] & (u64::MAX << (target & 63));
            if first != 0 {
                self.word_idx = start_word;
                let bit = first.trailing_zeros();
                self.pending_word = first & (first - 1);
                return self.set_current_at_bit(bit);
            }
            for wi in (start_word + 1)..DENSE_WINDOW_WORDS {
                let w = self.cached_win_words[wi];
                if w != 0 {
                    self.word_idx = wi;
                    let bit = w.trailing_zeros();
                    self.pending_word = w & (w - 1);
                    return self.set_current_at_bit(bit);
                }
            }
            let next_base = (target & !1023).saturating_add(1024);
            return self.seek_from(next_base);
        }

        self.seek_from(target)
    }

    /// Advances past all matching documents with `doc_id < target`, returning
    /// `(first_doc >= target (or NO_MORE_DOCS), sum of tf of every passed doc)`.
    ///
    /// Strictly equivalent to repeatedly calling [`Self::next_doc`] while `doc < target` and
    /// summing [`Self::freq`] of each passed document (excluding both the starting current
    /// document and the returned document).
    pub fn advance_summing_tf(&mut self, target: u32) -> (u32, u64) {
        if self.position == DenseCursorState::Exhausted {
            return (NO_MORE_DOCS, 0);
        }
        if self.position == DenseCursorState::AtDoc && target <= self.current_doc {
            return (self.next_doc(), 0);
        }

        let has_tf = self.reader.header.has_tf_stream();

        // Fast path: when target lies inside the currently cached chunk & 1024-doc window, step
        // directly over the cached words and sum from the cached window tf prefix counts without
        // generic chunk/window loop setup.
        if self.position == DenseCursorState::AtDoc
            && target != NO_MORE_DOCS
            && let Some(entry) = self.cached_entry
            && (target >> DENSE_CHUNK_SHIFT) == entry.chunk_id
            && (((target >> 10) & 3) as usize) == self.cached_win_idx
        {
            let sw = self.word_idx;
            let target_word = ((target & 1023) >> 6) as usize;
            let target_bit = target & 63;
            let start_bits = if target_word == sw {
                self.pending_word
            } else {
                self.cached_win_words[target_word]
            };
            let first = start_bits & (u64::MAX << target_bit);
            let found: Option<(usize, u32, u64)> = if first != 0 {
                let bit = first.trailing_zeros();
                Some((target_word, bit, first & (first - 1)))
            } else {
                let mut hit = None;
                for (wi, &w) in self
                    .cached_win_words
                    .iter()
                    .enumerate()
                    .take(DENSE_WINDOW_WORDS)
                    .skip(target_word + 1)
                {
                    if w != 0 {
                        let bit = w.trailing_zeros();
                        hit = Some((wi, bit, w & (w - 1)));
                        break;
                    }
                }
                hit
            };

            if let Some((land_wi, land_bit, land_pending)) = found {
                let low_mask = (1_u64 << target_bit) - 1;
                let passed_tf = if !has_tf {
                    if target_word == sw {
                        u64::from((self.pending_word & low_mask).count_ones())
                    } else {
                        let mut n = u64::from(self.pending_word.count_ones());
                        for &w in &self.cached_win_words[(sw + 1)..target_word] {
                            n += u64::from(w.count_ones());
                        }
                        n + u64::from((self.cached_win_words[target_word] & low_mask).count_ones())
                    }
                } else {
                    let cache_ref = self.tf_cache.borrow();
                    let loaded = cache_ref.as_ref().filter(|c| {
                        c.chunk_idx == self.chunk_idx && c.win_idx == self.cached_win_idx
                    });
                    if let Some(cache) = loaded {
                        let start_rank = cache.word_prefix_counts[sw] as usize
                            + (self.cached_win_words[sw].count_ones()
                                - self.pending_word.count_ones())
                                as usize;
                        let end_rank = cache.word_prefix_counts[target_word] as usize
                            + (self.cached_win_words[target_word] & low_mask).count_ones() as usize;
                        debug_assert!(start_rank <= end_rank);
                        cache.tfs[start_rank..end_rank]
                            .iter()
                            .fold(0_u64, |acc, &tf| acc + u64::from(tf))
                    } else {
                        drop(cache_ref);
                        let passed = if target_word == sw {
                            (self.pending_word & low_mask).count_ones()
                        } else {
                            let mut n = self.pending_word.count_ones();
                            for &w in &self.cached_win_words[(sw + 1)..target_word] {
                                n += w.count_ones();
                            }
                            n + (self.cached_win_words[target_word] & low_mask).count_ones()
                        };
                        if passed == 0 {
                            0
                        } else {
                            let Some(s) = self.sum_window_tf_range(
                                self.chunk_idx,
                                entry,
                                self.cached_win_idx,
                                &self.cached_win_words,
                                Some((sw, self.pending_word)),
                                Some((target_word, target_bit)),
                            ) else {
                                return (self.exhaust(), 0);
                            };
                            s
                        }
                    }
                };

                self.word_idx = land_wi;
                self.pending_word = land_pending;
                let doc_id = self.set_current_at_bit(land_bit);
                return (doc_id, passed_tf);
            }
        }

        let target_chunk_id = target >> DENSE_CHUNK_SHIFT;
        let mut total_tf = 0_u64;

        let (mut c_idx, mut entry, mut win_idx, mut words, mut start_word_and_pending) =
            match self.position {
                DenseCursorState::Exhausted => unreachable!(),
                DenseCursorState::AtDoc => {
                    let entry = self.cached_entry.expect("cached entry active");
                    (
                        self.chunk_idx,
                        entry,
                        self.cached_win_idx,
                        self.cached_win_words,
                        Some((self.word_idx, self.pending_word)),
                    )
                }
                DenseCursorState::BeforeStart => {
                    if self.reader.chunk_count() == 0 {
                        return (self.exhaust(), 0);
                    }
                    let entry = read_dir_entry_unchecked(self.reader.data, 0);
                    let words = if entry.chunk_id < target_chunk_id && !has_tf {
                        [0_u64; DENSE_WINDOW_WORDS]
                    } else {
                        self.reader.load_window_words(entry, 0)
                    };
                    (0_usize, entry, 0_usize, words, None)
                }
            };

        loop {
            let chunk_id = entry.chunk_id;

            if chunk_id < target_chunk_id {
                if !has_tf && start_word_and_pending.is_none() && win_idx == 0 {
                    // Whole chunks below the target only contribute their document count: read
                    // just that field per directory entry and parse the landing entry once.
                    let count = self.reader.chunk_count();
                    let data = self.reader.data;
                    let mut idx = c_idx;
                    while idx < count && read_chunk_id_unchecked(data, idx) < target_chunk_id {
                        total_tf = total_tf
                            .saturating_add(u64::from(read_chunk_doc_count_unchecked(data, idx)));
                        idx += 1;
                    }
                    if idx >= count {
                        return (self.exhaust(), total_tf);
                    }
                    c_idx = idx;
                    entry = read_dir_entry_unchecked(data, c_idx);
                    win_idx = 0;
                    words = self.reader.load_window_words(entry, 0);
                    continue;
                }
                if start_word_and_pending.is_none() && win_idx == 0 {
                    if !has_tf {
                        total_tf = total_tf.saturating_add(u64::from(entry.chunk_doc_count));
                    } else {
                        for wi in 0..DENSE_WINDOWS_PER_CHUNK {
                            let w_words = if wi == 0 {
                                words
                            } else {
                                self.reader.load_window_words(entry, wi)
                            };
                            if w_words.iter().any(|&w| w != 0) {
                                let Some(s) = self
                                    .sum_window_tf_range(c_idx, entry, wi, &w_words, None, None)
                                else {
                                    return (self.exhaust(), total_tf);
                                };
                                total_tf = total_tf.saturating_add(s);
                            }
                        }
                    }
                } else {
                    for wi in win_idx..DENSE_WINDOWS_PER_CHUNK {
                        let w_words = if wi == win_idx {
                            words
                        } else {
                            self.reader.load_window_words(entry, wi)
                        };
                        let swp = if wi == win_idx {
                            start_word_and_pending
                        } else {
                            None
                        };
                        let passed = count_window_passed(&w_words, swp, None);
                        if passed > 0 {
                            if !has_tf {
                                total_tf = total_tf.saturating_add(passed);
                            } else {
                                let Some(s) =
                                    self.sum_window_tf_range(c_idx, entry, wi, &w_words, swp, None)
                                else {
                                    return (self.exhaust(), total_tf);
                                };
                                total_tf = total_tf.saturating_add(s);
                            }
                        }
                    }
                }

                c_idx += 1;
                if c_idx >= self.reader.chunk_count() {
                    return (self.exhaust(), total_tf);
                }
                entry = read_dir_entry_unchecked(self.reader.data, c_idx);
                win_idx = 0;
                start_word_and_pending = None;
                words = if entry.chunk_id < target_chunk_id && !has_tf {
                    [0_u64; DENSE_WINDOW_WORDS]
                } else {
                    self.reader.load_window_words(entry, 0)
                };
                continue;
            }

            let target_win = if chunk_id == target_chunk_id {
                ((target >> 10) & 3) as usize
            } else {
                0
            };
            let target_word = if chunk_id == target_chunk_id {
                ((target & 1023) >> 6) as usize
            } else {
                0
            };
            let target_bit = if chunk_id == target_chunk_id {
                target & 63
            } else {
                0
            };

            while win_idx < DENSE_WINDOWS_PER_CHUNK {
                if win_idx < target_win {
                    let passed = count_window_passed(&words, start_word_and_pending, None);
                    if passed > 0 {
                        if !has_tf {
                            total_tf = total_tf.saturating_add(passed);
                        } else {
                            let Some(s) = self.sum_window_tf_range(
                                c_idx,
                                entry,
                                win_idx,
                                &words,
                                start_word_and_pending,
                                None,
                            ) else {
                                return (self.exhaust(), total_tf);
                            };
                            total_tf = total_tf.saturating_add(s);
                        }
                    }
                } else {
                    let in_target_win = chunk_id == target_chunk_id && win_idx == target_win;
                    let (sw, first_bits) = match start_word_and_pending {
                        Some((w, pending)) => (w, pending),
                        None => (0, words[0]),
                    };
                    let search_start_word = if in_target_win {
                        sw.max(target_word)
                    } else {
                        sw
                    };

                    let mut found: Option<(usize, u32, u64)> = None;
                    for (wi, &word) in words
                        .iter()
                        .enumerate()
                        .take(DENSE_WINDOW_WORDS)
                        .skip(search_start_word)
                    {
                        let base_word = if wi == sw { first_bits } else { word };
                        let masked = if in_target_win && wi == target_word && target_bit > 0 {
                            base_word & (u64::MAX << target_bit)
                        } else {
                            base_word
                        };
                        if masked != 0 {
                            let bit = masked.trailing_zeros();
                            found = Some((wi, bit, masked & (masked - 1)));
                            break;
                        }
                    }

                    if in_target_win {
                        let end_wb = Some((target_word, target_bit));
                        let passed = count_window_passed(&words, start_word_and_pending, end_wb);
                        if passed > 0 {
                            if !has_tf {
                                total_tf = total_tf.saturating_add(passed);
                            } else {
                                let Some(s) = self.sum_window_tf_range(
                                    c_idx,
                                    entry,
                                    win_idx,
                                    &words,
                                    start_word_and_pending,
                                    end_wb,
                                ) else {
                                    return (self.exhaust(), total_tf);
                                };
                                total_tf = total_tf.saturating_add(s);
                            }
                        }
                    }

                    if let Some((land_wi, land_bit, land_pending)) = found {
                        self.chunk_idx = c_idx;
                        self.cached_entry = Some(entry);
                        self.cached_win_idx = win_idx;
                        self.cached_win_words = words;
                        self.word_idx = land_wi;
                        self.pending_word = land_pending;
                        let doc_id = self.set_current_at_bit(land_bit);
                        return (doc_id, total_tf);
                    }
                }

                win_idx += 1;
                start_word_and_pending = None;
                if win_idx < DENSE_WINDOWS_PER_CHUNK {
                    words = self.reader.load_window_words(entry, win_idx);
                }
            }

            c_idx += 1;
            if c_idx >= self.reader.chunk_count() {
                return (self.exhaust(), total_tf);
            }
            entry = read_dir_entry_unchecked(self.reader.data, c_idx);
            win_idx = 0;
            start_word_and_pending = None;
            words = self.reader.load_window_words(entry, 0);
        }
    }

    fn seek_from(&mut self, target: u32) -> u32 {
        if target > self.reader.header.last_doc_id {
            return self.exhaust();
        }
        let target_chunk_id = target >> DENSE_CHUNK_SHIFT;
        let Some((mut c_idx, mut entry)) = self.find_chunk_forward(target_chunk_id) else {
            return self.exhaust();
        };

        let mut start_win = if entry.chunk_id == target_chunk_id {
            ((target >> 10) & 3) as usize
        } else {
            0
        };
        let mut start_word = if entry.chunk_id == target_chunk_id {
            ((target & 1023) >> 6) as usize
        } else {
            0
        };
        let mut start_bit = if entry.chunk_id == target_chunk_id {
            target & 63
        } else {
            0
        };

        loop {
            for win_idx in start_win..DENSE_WINDOWS_PER_CHUNK {
                let words = self.reader.load_window_words(entry, win_idx);
                for (wi, &word) in words.iter().enumerate().skip(start_word) {
                    let masked = if wi == start_word && start_bit > 0 {
                        word & (u64::MAX << start_bit)
                    } else {
                        word
                    };
                    if masked != 0 {
                        self.chunk_idx = c_idx;
                        self.cached_entry = Some(entry);
                        self.cached_win_idx = win_idx;
                        self.cached_win_words = words;
                        self.word_idx = wi;
                        let bit = masked.trailing_zeros();
                        self.pending_word = masked & (masked - 1);
                        return self.set_current_at_bit(bit);
                    }
                }
                start_word = 0;
                start_bit = 0;
            }

            c_idx += 1;
            if c_idx >= self.reader.chunk_count() {
                return self.exhaust();
            }
            entry = read_dir_entry_unchecked(self.reader.data, c_idx);
            start_win = 0;
            start_word = 0;
            start_bit = 0;
        }
    }

    #[inline]
    fn resolve_cached_chunk(&mut self, chunk_id: u32) -> Option<DenseChunkDirEntry> {
        if let Some(entry) = self.cached_entry
            && entry.chunk_id == chunk_id
        {
            return Some(entry);
        }
        if let Some(entry) = self.lookup_cached_entry
            && entry.chunk_id == chunk_id
        {
            return Some(entry);
        }
        let (_, entry) = self.reader.find_chunk_with_index(chunk_id)?;
        self.lookup_cached_entry = Some(entry);
        Some(entry)
    }

    #[inline]
    fn find_chunk_forward(&self, target_chunk_id: u32) -> Option<(usize, DenseChunkDirEntry)> {
        if let Some(entry) = self.cached_entry {
            if target_chunk_id <= entry.chunk_id {
                return Some((self.chunk_idx, entry));
            }
            if self.reader.contiguous_chunks {
                let delta = (target_chunk_id - entry.chunk_id) as usize;
                let idx = self.chunk_idx.saturating_add(delta);
                if idx >= self.reader.chunk_count() {
                    return None;
                }
                return Some((idx, read_dir_entry_unchecked(self.reader.data, idx)));
            }
        }
        if let Some(entry) = self.cached_entry {
            // Gapped directory: gallop from the cursor's own chunk instead of searching the
            // whole directory, so near targets cost O(log distance).
            let count = self.reader.chunk_count();
            let data = self.reader.data;
            let mut lo = self.chunk_idx + 1;
            if lo >= count {
                return None;
            }
            let mut step = 1_usize;
            let mut hi = lo;
            while hi < count && read_chunk_id_unchecked(data, hi) < target_chunk_id {
                lo = hi + 1;
                hi = hi.saturating_add(step);
                step = step.saturating_mul(2);
            }
            let mut hi = hi.min(count);
            while lo < hi {
                let mid = lo + (hi - lo) / 2;
                if read_chunk_id_unchecked(data, mid) < target_chunk_id {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            debug_assert!(entry.chunk_id < target_chunk_id);
            return (lo < count).then(|| (lo, read_dir_entry_unchecked(data, lo)));
        }
        self.reader.lower_bound_chunk(target_chunk_id)
    }

    #[inline]
    fn set_current_at_bit(&mut self, bit: u32) -> u32 {
        let entry = self.cached_entry.expect("cached entry active");
        let doc_id = (entry.chunk_id << DENSE_CHUNK_SHIFT)
            | ((self.cached_win_idx as u32) << 10)
            | ((self.word_idx as u32) << 6)
            | bit;

        if self.reader.header.has_tf_stream() {
            // Decode window TFs lazily on the first freq() access for this window.
            self.current_freq.set(0);
        } else {
            self.current_freq.set(1);
        }

        self.current_doc = doc_id;
        self.position = DenseCursorState::AtDoc;
        doc_id
    }

    #[inline]
    fn exhaust(&mut self) -> u32 {
        self.position = DenseCursorState::Exhausted;
        self.current_doc = NO_MORE_DOCS;
        self.current_freq.set(0);
        self.pending_word = 0;
        NO_MORE_DOCS
    }
}

/// Borrows the 32-byte directory entry `idx` with a single bounds check so every field read below
/// compiles to a plain load.
#[inline(always)]
fn dir_entry_bytes(data: &[u8], idx: usize) -> &[u8; DENSE_CHUNK_DIR_ENTRY_LEN] {
    let off = DENSE_BITSET_HEADER_LEN + idx * DENSE_CHUNK_DIR_ENTRY_LEN;
    data[off..off + DENSE_CHUNK_DIR_ENTRY_LEN]
        .try_into()
        .expect("slice length equals the directory entry length")
}

#[inline]
fn read_chunk_id_unchecked(data: &[u8], idx: usize) -> u32 {
    let b = dir_entry_bytes(data, idx);
    u32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

/// Reads only `chunk_doc_count` of directory entry `idx`.
#[inline]
fn read_chunk_doc_count_unchecked(data: &[u8], idx: usize) -> u16 {
    let b = dir_entry_bytes(data, idx);
    u16::from_le_bytes([b[4], b[5]])
}

#[inline]
fn read_dir_entry_unchecked(data: &[u8], idx: usize) -> DenseChunkDirEntry {
    let b = dir_entry_bytes(data, idx);
    DenseChunkDirEntry {
        chunk_id: u32::from_le_bytes([b[0], b[1], b[2], b[3]]),
        chunk_doc_count: u16::from_le_bytes([b[4], b[5]]),
        chunk_flags: u16::from_le_bytes([b[6], b[7]]),
        bitset_rel_offset: u64::from_le_bytes([
            b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15],
        ]),
        tf_rel_offset: u64::from_le_bytes([b[16], b[17], b[18], b[19], b[20], b[21], b[22], b[23]]),
        chunk_max_tf: u32::from_le_bytes([b[24], b[25], b[26], b[27]]),
        chunk_min_norm: b[28],
        reserved: [0_u8; 3],
    }
}

fn validate_header_and_bounds(
    bytes: &[u8],
) -> Result<(DenseBitsetHeader, &[u8], u64, u64), PostingsError> {
    let header = DenseBitsetHeader::decode_slice(bytes)?;
    if header.doc_freq == 0 || header.doc_freq > MAX_DOC_ID + 1 {
        return Err(PostingsError::InvalidDocCount {
            doc_freq: header.doc_freq,
        });
    }
    if header.chunk_count == 0 {
        return Err(PostingsError::CorruptBlock {
            reason: "DENSE_BITSET chunk_count must be >= 1",
        });
    }
    if header.first_doc_id > header.last_doc_id || header.last_doc_id > MAX_DOC_ID {
        return Err(PostingsError::CorruptBlock {
            reason: "DENSE_BITSET first_doc_id/last_doc_id out of valid bounds",
        });
    }
    if header.total_term_freq < u64::from(header.doc_freq) {
        return Err(PostingsError::CorruptBlock {
            reason: "DENSE_BITSET total_term_freq is smaller than doc_freq",
        });
    }
    let has_tf_stream = header.has_tf_stream();
    if !has_tf_stream && header.total_term_freq != u64::from(header.doc_freq) {
        return Err(PostingsError::CorruptBlock {
            reason: "scoreless/all_tf_one DENSE_BITSET total_term_freq must equal doc_freq",
        });
    }

    let dir_bytes = (header.chunk_count as u64)
        .checked_mul(DENSE_CHUNK_DIR_ENTRY_LEN as u64)
        .ok_or(PostingsError::CorruptBlock {
            reason: "DENSE_BITSET directory size overflow",
        })?;
    let dir_end = (DENSE_BITSET_HEADER_LEN as u64)
        .checked_add(dir_bytes)
        .ok_or(PostingsError::CorruptBlock {
            reason: "DENSE_BITSET directory end overflow",
        })?;

    if !header
        .chunks_offset
        .is_multiple_of(POSTINGS_BLOCK_ALIGN as u64)
        || header.chunks_offset < dir_end
    {
        return Err(PostingsError::CorruptBlock {
            reason: "DENSE_BITSET chunks_offset is unaligned or overlaps directory",
        });
    }

    let total_bytes_usize =
        usize::try_from(header.total_bytes).map_err(|_| PostingsError::CorruptBlock {
            reason: "DENSE_BITSET total_bytes exceeds usize",
        })?;
    if total_bytes_usize > bytes.len() {
        return Err(PostingsError::CorruptBlock {
            reason: "truncated DENSE_BITSET container",
        });
    }
    if header.total_bytes < header.chunks_offset {
        return Err(PostingsError::CorruptBlock {
            reason: "DENSE_BITSET total_bytes precedes chunks_offset",
        });
    }

    let bitset_region_end = if has_tf_stream {
        if header.tf_offset == 0
            || !header.tf_offset.is_multiple_of(POSTINGS_BLOCK_ALIGN as u64)
            || header.tf_offset < header.chunks_offset
            || header.tf_offset >= header.total_bytes
        {
            return Err(PostingsError::CorruptBlock {
                reason: "invalid or unaligned DENSE_BITSET tf_offset",
            });
        }
        header.tf_offset
    } else {
        if header.tf_offset != 0 {
            return Err(PostingsError::CorruptBlock {
                reason: "scoreless/all_tf_one DENSE_BITSET tf_offset must be 0",
            });
        }
        header.total_bytes
    };

    Ok((
        header,
        &bytes[..total_bytes_usize],
        dir_end,
        bitset_region_end,
    ))
}

fn decode_dir_entry_at(data: &[u8], idx: usize) -> Result<DenseChunkDirEntry, PostingsError> {
    let off = DENSE_BITSET_HEADER_LEN + idx * DENSE_CHUNK_DIR_ENTRY_LEN;
    let slice =
        data.get(off..off + DENSE_CHUNK_DIR_ENTRY_LEN)
            .ok_or(PostingsError::CorruptBlock {
                reason: "truncated DENSE_BITSET chunk directory",
            })?;
    let arr: &[u8; DENSE_CHUNK_DIR_ENTRY_LEN] = slice.try_into().expect("exact 32-byte dir entry");
    DenseChunkDirEntry::decode(arr)
}

#[inline]
fn read_tf_window_offsets(bytes: &[u8]) -> [u32; DENSE_WINDOWS_PER_CHUNK] {
    [
        u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
        u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]),
        u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]),
        u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]),
    ]
}

fn validate_chunk_tf_header(
    data: &[u8],
    tf_offset: u64,
    chunk_tf_rel: u64,
    next_tf_rel: u64,
) -> Result<(), PostingsError> {
    let span = next_tf_rel
        .checked_sub(chunk_tf_rel)
        .ok_or(PostingsError::CorruptBlock {
            reason: "DENSE_BITSET chunk tf span underflow",
        })?;
    if span < DENSE_CHUNK_TF_HEADER_LEN as u64 {
        return Err(PostingsError::CorruptBlock {
            reason: "truncated DENSE_BITSET chunk tf window offset header",
        });
    }
    let start = (tf_offset + chunk_tf_rel) as usize;
    let offsets = read_tf_window_offsets(&data[start..start + DENSE_CHUNK_TF_HEADER_LEN]);
    let payload_len = span - DENSE_CHUNK_TF_HEADER_LEN as u64;
    if offsets[0] != 0
        || offsets[0] > offsets[1]
        || offsets[1] > offsets[2]
        || offsets[2] > offsets[3]
        || u64::from(offsets[3]) > payload_len
    {
        return Err(PostingsError::CorruptBlock {
            reason: "invalid DENSE_BITSET chunk window_tf_offsets",
        });
    }
    Ok(())
}

#[inline]
fn count_chunk_ones(data: &[u8], start: usize) -> u32 {
    let chunk_bytes = &data[start..start + DENSE_CHUNK_BYTES];
    #[cfg(target_endian = "little")]
    if let Ok(words) = pulp::bytemuck::try_cast_slice::<u8, u64>(chunk_bytes) {
        return words.iter().map(|w| w.count_ones()).sum();
    }
    let mut sum = 0_u32;
    for i in 0..DENSE_CHUNK_WORDS {
        let s = i * 8;
        let w = u64::from_le_bytes([
            chunk_bytes[s],
            chunk_bytes[s + 1],
            chunk_bytes[s + 2],
            chunk_bytes[s + 3],
            chunk_bytes[s + 4],
            chunk_bytes[s + 5],
            chunk_bytes[s + 6],
            chunk_bytes[s + 7],
        ]);
        sum += w.count_ones();
    }
    sum
}

fn first_doc_in_chunk(data: &[u8], chunks_offset: u64, entry: DenseChunkDirEntry) -> u32 {
    let base = entry.chunk_id << DENSE_CHUNK_SHIFT;
    if entry.is_all_set() {
        return base;
    }
    let start = (chunks_offset + entry.bitset_rel_offset) as usize;
    let chunk_bytes = &data[start..start + DENSE_CHUNK_BYTES];
    for wi in 0..DENSE_CHUNK_WORDS {
        let s = wi * 8;
        let w = u64::from_le_bytes([
            chunk_bytes[s],
            chunk_bytes[s + 1],
            chunk_bytes[s + 2],
            chunk_bytes[s + 3],
            chunk_bytes[s + 4],
            chunk_bytes[s + 5],
            chunk_bytes[s + 6],
            chunk_bytes[s + 7],
        ]);
        if w != 0 {
            return base | ((wi as u32) * 64 + w.trailing_zeros());
        }
    }
    NO_MORE_DOCS
}

fn last_doc_in_chunk(data: &[u8], chunks_offset: u64, entry: DenseChunkDirEntry) -> u32 {
    let base = entry.chunk_id << DENSE_CHUNK_SHIFT;
    if entry.is_all_set() {
        return base | (DENSE_CHUNK_DOCS as u32 - 1);
    }
    let start = (chunks_offset + entry.bitset_rel_offset) as usize;
    let chunk_bytes = &data[start..start + DENSE_CHUNK_BYTES];
    for wi in (0..DENSE_CHUNK_WORDS).rev() {
        let s = wi * 8;
        let w = u64::from_le_bytes([
            chunk_bytes[s],
            chunk_bytes[s + 1],
            chunk_bytes[s + 2],
            chunk_bytes[s + 3],
            chunk_bytes[s + 4],
            chunk_bytes[s + 5],
            chunk_bytes[s + 6],
            chunk_bytes[s + 7],
        ]);
        if w != 0 {
            return base | ((wi as u32) * 64 + (63 - w.leading_zeros()));
        }
    }
    NO_MORE_DOCS
}

#[inline]
fn decode_window_words_le(win_bytes: &[u8]) -> [u64; DENSE_WINDOW_WORDS] {
    #[cfg(target_endian = "little")]
    if let Ok(words) = pulp::bytemuck::try_cast_slice::<u8, u64>(win_bytes) {
        let arr: &[u64; DENSE_WINDOW_WORDS] = words.try_into().expect("128 bytes is 16 u64 words");
        return *arr;
    }
    let mut out = [0_u64; DENSE_WINDOW_WORDS];
    for (i, dst) in out.iter_mut().enumerate() {
        let s = i * 8;
        *dst = u64::from_le_bytes([
            win_bytes[s],
            win_bytes[s + 1],
            win_bytes[s + 2],
            win_bytes[s + 3],
            win_bytes[s + 4],
            win_bytes[s + 5],
            win_bytes[s + 6],
            win_bytes[s + 7],
        ]);
    }
    out
}

#[inline]
fn intersect_window_bytes_simd(
    arch: Arch,
    win_bytes: &[u8],
    in_out_mask: &mut [u64; DENSE_WINDOW_WORDS],
) -> u32 {
    #[cfg(target_endian = "little")]
    if let Ok(words) = pulp::bytemuck::try_cast_slice::<u8, u64>(win_bytes) {
        let term: &[u64; DENSE_WINDOW_WORDS] = words.try_into().expect("128 bytes is 16 u64 words");
        return arch.dispatch(AndInPlaceMask1024Kernel {
            in_out: in_out_mask,
            term,
        });
    }
    let term = decode_window_words_le(win_bytes);
    arch.dispatch(AndInPlaceMask1024Kernel {
        in_out: in_out_mask,
        term: &term,
    })
}

#[inline]
fn union_window_bytes_simd(
    arch: Arch,
    win_bytes: &[u8],
    in_out_mask: &mut [u64; DENSE_WINDOW_WORDS],
) -> u32 {
    #[cfg(target_endian = "little")]
    if let Ok(words) = pulp::bytemuck::try_cast_slice::<u8, u64>(win_bytes) {
        let term: &[u64; DENSE_WINDOW_WORDS] = words.try_into().expect("128 bytes is 16 u64 words");
        return arch.dispatch(OrInPlaceMask1024Kernel {
            in_out: in_out_mask,
            term,
        });
    }
    let term = decode_window_words_le(win_bytes);
    arch.dispatch(OrInPlaceMask1024Kernel {
        in_out: in_out_mask,
        term: &term,
    })
}

#[inline]
fn popcount_mask_1024(mask: &[u64; DENSE_WINDOW_WORDS]) -> u32 {
    mask.iter().map(|w| w.count_ones()).sum()
}

#[inline]
fn count_window_passed(
    words: &[u64; DENSE_WINDOW_WORDS],
    start_word_and_pending: Option<(usize, u64)>,
    end_word_and_bit: Option<(usize, u32)>,
) -> u64 {
    let (sw, first_word) = match start_word_and_pending {
        Some((w, pending)) => (w, pending),
        None => (0, words[0]),
    };
    let (ew, end_mask) = match end_word_and_bit {
        Some((w, bit)) => (w, (1_u64 << bit) - 1),
        None => (DENSE_WINDOW_WORDS - 1, u64::MAX),
    };
    if sw > ew {
        return 0;
    }
    if sw == ew {
        return u64::from((first_word & end_mask).count_ones());
    }
    let mut count = u64::from(first_word.count_ones());
    for &w in &words[(sw + 1)..ew] {
        count += u64::from(w.count_ones());
    }
    count += u64::from((words[ew] & end_mask).count_ones());
    count
}

#[inline]
fn build_word_prefix_counts(
    words: &[u64; DENSE_WINDOW_WORDS],
    prefix_counts: &mut [u16; DENSE_WINDOW_WORDS],
) -> usize {
    let mut acc = 0_u16;
    for (slot, &w) in prefix_counts.iter_mut().zip(words.iter()) {
        *slot = acc;
        acc += w.count_ones() as u16;
    }
    acc as usize
}

#[inline]
fn scatter_ones(mask: &[u64; DENSE_WINDOW_WORDS], out_tfs: &mut [u32; DENSE_WINDOW_DOCS]) {
    for (wi, &word) in mask.iter().enumerate() {
        let mut m = word;
        let base_out = wi * 64;
        while m != 0 {
            let bit = m.trailing_zeros();
            m &= m - 1;
            out_tfs[base_out + bit as usize] = 1;
        }
    }
}

/// Computes `in_out[i] &= term[i]` via safe `pulp::Simd` and returns `popcount(in_out)`.
struct AndInPlaceMask1024Kernel<'a> {
    in_out: &'a mut [u64; DENSE_WINDOW_WORDS],
    term: &'a [u64; DENSE_WINDOW_WORDS],
}

impl WithSimd for AndInPlaceMask1024Kernel<'_> {
    type Output = u32;

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) -> Self::Output {
        let (io_head, io_tail) = S::as_mut_simd_u64s(self.in_out);
        let (t_head, t_tail) = S::as_simd_u64s(self.term);
        for (dst, &tv) in io_head.iter_mut().zip(t_head) {
            *dst = simd.and_u64s(*dst, tv);
        }
        for (dst, &tv) in io_tail.iter_mut().zip(t_tail) {
            *dst &= tv;
        }
        popcount_mask_1024(self.in_out)
    }
}

/// Computes `in_out[i] |= term[i]` via safe `pulp::Simd` and returns `popcount(in_out)`.
struct OrInPlaceMask1024Kernel<'a> {
    in_out: &'a mut [u64; DENSE_WINDOW_WORDS],
    term: &'a [u64; DENSE_WINDOW_WORDS],
}

impl WithSimd for OrInPlaceMask1024Kernel<'_> {
    type Output = u32;

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) -> Self::Output {
        let (io_head, io_tail) = S::as_mut_simd_u64s(self.in_out);
        let (t_head, t_tail) = S::as_simd_u64s(self.term);
        for (dst, &tv) in io_head.iter_mut().zip(t_head) {
            *dst = simd.or_u64s(*dst, tv);
        }
        for (dst, &tv) in io_tail.iter_mut().zip(t_tail) {
            *dst |= tv;
        }
        popcount_mask_1024(self.in_out)
    }
}

/// Computes `out[i] = a[i] & b[i]` via safe `pulp::Simd` and returns `popcount(out)`.
struct AndOutMask1024Kernel<'a> {
    a: &'a [u64; DENSE_WINDOW_WORDS],
    b: &'a [u64; DENSE_WINDOW_WORDS],
    out: &'a mut [u64; DENSE_WINDOW_WORDS],
}

impl WithSimd for AndOutMask1024Kernel<'_> {
    type Output = u32;

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) -> Self::Output {
        let (a_head, a_tail) = S::as_simd_u64s(self.a);
        let (b_head, b_tail) = S::as_simd_u64s(self.b);
        let (out_head, out_tail) = S::as_mut_simd_u64s(self.out);
        for ((dst, &av), &bv) in out_head.iter_mut().zip(a_head).zip(b_head) {
            *dst = simd.and_u64s(av, bv);
        }
        for ((dst, &av), &bv) in out_tail.iter_mut().zip(a_tail).zip(b_tail) {
            *dst = av & bv;
        }
        popcount_mask_1024(self.out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dense_bitset_header_and_dir_round_trip() {
        let header = DenseBitsetHeader {
            magic: DENSE_BITSET_MAGIC,
            version: DENSE_BITSET_FORMAT_VERSION,
            flags: DENSE_FLAG_HAS_FREQS | DENSE_FLAG_ALL_TF_ONE,
            reserved_flags: 0,
            doc_freq: 4096,
            chunk_count: 1,
            total_term_freq: 4096,
            first_doc_id: 0,
            last_doc_id: 4095,
            chunks_offset: 128,
            tf_offset: 0,
            total_bytes: 128,
            reserved: [0; 4],
            header_crc32: 0,
        }
        .with_computed_crc();
        let raw_hdr = header.to_le_bytes();
        assert_eq!(DenseBitsetHeader::decode(&raw_hdr), Ok(header));
        assert!(header.has_freqs());
        assert!(header.all_tf_one());
        assert!(!header.has_tf_stream());

        let entry = DenseChunkDirEntry {
            chunk_id: 7,
            chunk_doc_count: 4096,
            chunk_flags: DENSE_CHUNK_FLAG_ALL_SET,
            bitset_rel_offset: 0,
            tf_rel_offset: 0,
            chunk_max_tf: 1,
            chunk_min_norm: 12,
            reserved: [0; 3],
        };
        let raw_dir = entry.to_le_bytes();
        assert_eq!(DenseChunkDirEntry::decode(&raw_dir), Ok(entry));
        assert!(entry.is_all_set());
    }

    #[test]
    fn dense_bitset_config_selection_thresholds() {
        let cfg = DenseBitsetConfig::default();
        assert_eq!(cfg.chunk_min_docs, DEFAULT_DENSE_CHUNK_MIN_DOCS);
        assert_eq!(cfg.min_doc_freq, DEFAULT_DENSE_MIN_DOC_FREQ);
        assert!(!cfg.should_use_dense_bitset(&[], 1000));

        let below: Vec<PostingInput> = (0..511).map(|i| PostingInput::new(i, 1, 10)).collect();
        assert!(!cfg.should_use_dense_bitset(&below, 4096));

        let exact: Vec<PostingInput> = (0..512).map(|i| PostingInput::new(i, 1, 10)).collect();
        assert!(cfg.should_use_dense_bitset(&exact, 4096));

        // 512 docs spread across two chunks meet the 256/chunk threshold, across three do not.
        let spread = |per_chunk: u32| -> Vec<PostingInput> {
            (0..512)
                .map(|i| PostingInput::new((i / per_chunk) * 4096 + i % per_chunk, 1, 10))
                .collect()
        };
        assert!(cfg.should_use_dense_bitset(&spread(256), 8192));
        assert!(!cfg.should_use_dense_bitset(&spread(171), 12_288));

        // Optional segment density filter.
        let dense_cfg = cfg.with_min_segment_density(0.25);
        assert!(!dense_cfg.should_use_dense_bitset(&exact, 4096));
        assert!(dense_cfg.should_use_dense_bitset(&exact, 2048));

        // chunk_min_docs == 0 forces dense when min_doc_freq & density pass.
        let force_cfg = DenseBitsetConfig::new()
            .with_chunk_min_docs(0)
            .with_min_doc_freq(1);
        assert!(force_cfg.should_use_dense_bitset(&[PostingInput::new(0, 1, 0)], 10));
    }

    #[test]
    fn dense_bitset_bit63_and_extreme_doc_ids_unit() {
        let postings = [
            PostingInput::new(0, 1, 20),
            PostingInput::new(63, 7, 15),
            PostingInput::new(64, 1, 10),
            PostingInput::new(1023, 3, 8),
            PostingInput::new(1024, 2, 7),
            PostingInput::new(MAX_DOC_ID, 5, 1),
        ];
        let (header, bytes) = encode_dense_bitset(&postings, true).expect("encode");
        assert_eq!(header.chunk_count, 2);
        assert_eq!(header.first_doc_id, 0);
        assert_eq!(header.last_doc_id, MAX_DOC_ID);
        assert_eq!(bytes.len(), header.total_bytes as usize);

        let reader = DenseBitsetReader::open(&bytes).expect("open");
        assert!(!reader.has_contiguous_chunks());
        for p in postings {
            assert!(reader.contains(p.doc_id));
        }
        assert!(!reader.contains(1));
        assert!(!reader.contains(MAX_DOC_ID - 1));

        let mut cursor = reader.cursor();
        assert_eq!(cursor.doc(), NO_MORE_DOCS);
        assert_eq!(cursor.freq(), 0);
        for p in postings {
            assert_eq!(cursor.next_doc(), p.doc_id);
            assert_eq!(cursor.freq(), p.freq);
        }
        assert_eq!(cursor.next_doc(), NO_MORE_DOCS);
        assert_eq!(cursor.freq(), 0);
        assert_eq!(cursor.error(), None);
    }

    #[test]
    fn open_validated_matches_full_open_and_rejects_corrupt_chunk() {
        let mut postings = Vec::new();
        for chunk in [0_u32, 1, 2, 5] {
            for i in (0_u32..256).step_by(3) {
                let doc_id = (chunk << DENSE_CHUNK_SHIFT) + i;
                let freq = ((chunk * 13 + i) % 11) + 1;
                postings.push(PostingInput::new(doc_id, freq, 10));
            }
        }
        let (header, bytes) = encode_dense_bitset(&postings, true).expect("encode");

        let full = DenseBitsetReader::open(&bytes).expect("full open");
        let fast = DenseBitsetReader::open_validated(&bytes).expect("validated open");
        assert_eq!(fast.header(), full.header());
        assert_eq!(fast.chunk_count(), full.chunk_count());
        assert_eq!(fast.has_contiguous_chunks(), full.has_contiguous_chunks());
        assert!(!fast.has_contiguous_chunks());

        let mut c_full = full.cursor();
        let mut c_fast = fast.cursor();
        for p in &postings {
            assert_eq!(c_full.next_doc(), p.doc_id);
            assert_eq!(c_fast.next_doc(), p.doc_id);
            assert_eq!(c_fast.freq(), c_full.freq());
            assert_eq!(c_fast.freq(), p.freq);
        }
        assert_eq!(c_fast.next_doc(), NO_MORE_DOCS);

        // Corrupt a single bit inside chunk 0's bitset payload without touching the header.
        let mut bad = bytes.clone();
        bad[header.chunks_offset as usize] ^= 0x02;
        assert!(DenseBitsetReader::open(&bad).is_err());

        // Contiguous chunk container reports has_contiguous_chunks() == true on validated open.
        let contig: Vec<_> = (0_u32..3)
            .flat_map(|c| {
                (0_u32..200)
                    .map(move |i| PostingInput::new((c << DENSE_CHUNK_SHIFT) + i, (i % 7) + 1, 5))
            })
            .collect();
        let (_, cbytes) = encode_dense_bitset(&contig, true).expect("encode contig");
        let cfull = DenseBitsetReader::open(&cbytes).expect("full contig");
        let cfast = DenseBitsetReader::open_validated(&cbytes).expect("validated contig");
        assert!(cfull.has_contiguous_chunks());
        assert!(cfast.has_contiguous_chunks());
    }

    #[test]
    fn lazy_tf_cursor_matches_expected_tfs_for_random_docs() {
        let mut postings = Vec::new();
        let mut doc = 0_u32;
        let mut state = 0x9E37_79B9_7F4A_7C15_u64;
        for _ in 0..3000 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let gap = ((state >> 33) % 7) as u32 + 1;
            doc += gap;
            let freq = ((state >> 48) % 23) as u32 + 1;
            postings.push(PostingInput::new(doc, freq, 12));
        }
        let (_, bytes) = encode_dense_bitset(&postings, true).expect("encode");
        let reader = DenseBitsetReader::open(&bytes).expect("open");

        // Iterate without reading freq(): tf_cache stays empty.
        let mut skip_cursor = reader.cursor();
        for p in &postings {
            assert_eq!(skip_cursor.next_doc(), p.doc_id);
        }
        assert!(skip_cursor.tf_cache.borrow().is_none());

        // Read freq() only on pseudo-random subset of docs and verify exact values.
        let mut cursor = reader.cursor();
        for (i, p) in postings.iter().enumerate() {
            assert_eq!(cursor.next_doc(), p.doc_id);
            if i % 17 == 0 || i % 53 == 0 {
                assert_eq!(cursor.freq(), p.freq);
                // Repeat freq() on the same doc returns the cached value.
                assert_eq!(cursor.freq(), p.freq);
            }
        }
        assert_eq!(cursor.next_doc(), NO_MORE_DOCS);
        assert_eq!(cursor.freq(), 0);
        assert_eq!(cursor.error(), None);
    }

    #[test]
    fn lazy_tf_decode_error_is_recorded_on_cursor() {
        let postings: Vec<_> = (0_u32..200)
            .map(|i| PostingInput::new(i, (i % 7) + 2, 10))
            .collect();
        let (header, mut bytes) = encode_dense_bitset(&postings, true).expect("encode");
        assert!(header.has_tf_stream());

        // Corrupt chunk 0, window 0's first BP128 block tag byte without altering the header.
        let entry = read_dir_entry_unchecked(&bytes, 0);
        let tf_start = (header.tf_offset + entry.tf_rel_offset) as usize;
        let payload_start = tf_start + DENSE_CHUNK_TF_HEADER_LEN;
        let offsets = read_tf_window_offsets(&bytes[tf_start..payload_start]);
        let tag_pos = payload_start + offsets[0] as usize;
        bytes[tag_pos] = MAX_BIT_WIDTH + 1;

        let reader = DenseBitsetReader::open_validated(&bytes).expect("validated open");
        let mut cursor = reader.cursor();
        assert_eq!(cursor.error(), None);
        assert_eq!(cursor.next_doc(), 0);
        assert_eq!(cursor.freq(), 0);
        assert!(matches!(
            cursor.error(),
            Some(PostingsError::CorruptBlock { .. })
        ));
    }

    #[test]
    fn advance_summing_tf_matches_naive_loop_with_and_without_tf_stream() {
        // Multi-chunk postings covering ALL_SET chunk 0, sparse chunk 1, and gap to chunk 3.
        let mut postings = Vec::new();
        let mut state = 0xD1B5_4A32_D192_ED03_u64;
        for doc in 0..DENSE_CHUNK_DOCS as u32 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let freq = ((state >> 48) % 19) as u32 + 1;
            postings.push(PostingInput::new(doc, freq, 10));
        }
        let mut doc = DENSE_CHUNK_DOCS as u32;
        while doc < (DENSE_CHUNK_DOCS * 2) as u32 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let gap = ((state >> 33) % 5) as u32 + 1;
            doc += gap;
            if doc >= (DENSE_CHUNK_DOCS * 2) as u32 {
                break;
            }
            let freq = ((state >> 48) % 13) as u32 + 1;
            postings.push(PostingInput::new(doc, freq, 12));
        }
        doc = (DENSE_CHUNK_DOCS * 3 + 500) as u32;
        for i in 0..1200_u32 {
            let freq = (i % 11) + 1;
            postings.push(PostingInput::new(doc + i * 2, freq, 8));
        }

        let naive_advance_summing = |cursor: &mut DenseBitsetCursor<'_>, target: u32| {
            let mut sum = 0_u64;
            loop {
                let d = cursor.next_doc();
                if d == NO_MORE_DOCS || d >= target {
                    return (d, sum);
                }
                sum += u64::from(cursor.freq());
            }
        };

        for has_freqs in [false, true] {
            let (_, bytes) = encode_dense_bitset(&postings, has_freqs).expect("encode");
            let reader = DenseBitsetReader::open(&bytes).expect("open");

            let mut fast = reader.cursor();
            let mut naive = reader.cursor();
            let targets = [
                0,
                1,
                63,
                64,
                65,
                1024,
                1024, // target <= current_doc
                2050,
                4095,
                4096,
                5500,
                9000, // inside empty chunk 2
                13000,
                14000,
                15000,
                NO_MORE_DOCS,
            ];
            for target in targets {
                let got = fast.advance_summing_tf(target);
                let expected = naive_advance_summing(&mut naive, target);
                assert_eq!(got, expected, "has_freqs={has_freqs}, target={target}");
                assert_eq!(fast.doc(), naive.doc());
                assert_eq!(fast.freq(), naive.freq());
                assert_eq!(fast.error(), None);
            }
            assert_eq!(fast.advance_summing_tf(0), (NO_MORE_DOCS, 0));

            // Random stepping sequence from BeforeStart through NO_MORE_DOCS.
            let mut fast = reader.cursor();
            let mut naive = reader.cursor();
            let mut cur_target = 0_u32;
            let last = reader.header().last_doc_id;
            while cur_target <= last.saturating_add(500) {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let step = ((state >> 32) % 2500) as u32 + 1;
                cur_target = cur_target.saturating_add(step);
                let got = fast.advance_summing_tf(cur_target);
                let expected = naive_advance_summing(&mut naive, cur_target);
                assert_eq!(got, expected, "has_freqs={has_freqs}, rand={cur_target}");
                assert_eq!(fast.doc(), naive.doc());
                assert_eq!(fast.freq(), naive.freq());
                assert_eq!(fast.error(), None);
            }
        }
    }

    #[test]
    fn far_seeks_across_gapped_chunks_match_naive_iteration() {
        // 60 chunk slots with every third one empty so the directory is gapped; a few postings
        // per present chunk keeps the container above the dense threshold irrelevant here.
        let mut postings = Vec::new();
        let mut state = 0x9E37_79B9_7F4A_7C15_u64;
        for chunk in 0..60_u32 {
            if chunk % 3 == 2 {
                continue;
            }
            for i in 0..40_u32 {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let off = ((state >> 33) % 4000) as u32;
                let doc = chunk * DENSE_CHUNK_DOCS as u32 + off + i % 3;
                if postings
                    .last()
                    .is_none_or(|p: &PostingInput| p.doc_id < doc)
                {
                    postings.push(PostingInput::new(doc, (i % 5) + 1, 9));
                }
            }
        }
        let docs: Vec<u32> = postings.iter().map(|p| p.doc_id).collect();
        let last = *docs.last().expect("non-empty");
        for has_freqs in [false, true] {
            let (_, bytes) = encode_dense_bitset(&postings, has_freqs).expect("encode");
            let reader = DenseBitsetReader::open(&bytes).expect("open");
            assert!(!reader.has_contiguous_chunks());
            let expected_tf = |from_exclusive: Option<u32>, target: u32| -> u64 {
                postings
                    .iter()
                    .filter(|p| from_exclusive.is_none_or(|f| p.doc_id > f) && p.doc_id < target)
                    .map(|p| if has_freqs { u64::from(p.freq) } else { 1 })
                    .sum()
            };

            // Far target straight from BeforeStart.
            for target in [0_u32, 9_000, 100_000, 200_001, last, last + 1] {
                let mut c = reader.cursor();
                let (doc, tf) = c.advance_summing_tf(target);
                let want = docs.iter().copied().find(|&d| d >= target);
                assert_eq!(doc, want.unwrap_or(NO_MORE_DOCS), "target={target}");
                assert_eq!(tf, expected_tf(None, target), "target={target}");
            }

            // Repeated forward seeks of growing distance from a positioned cursor.
            let mut adv = reader.cursor();
            let mut sum = reader.cursor();
            let mut target = 1_u32;
            let mut prev_doc: Option<u32> = None;
            while target <= last + 10 {
                let want = docs
                    .iter()
                    .copied()
                    .find(|&d| d >= target)
                    .unwrap_or(NO_MORE_DOCS);
                let got = adv.advance(target);
                if prev_doc.is_none_or(|p| target > p) {
                    assert_eq!(got, want, "advance target={target}");
                }
                let (d, tf) = sum.advance_summing_tf(target);
                if prev_doc.is_none_or(|p| target > p) {
                    assert_eq!(d, want, "summing target={target}");
                    assert_eq!(tf, expected_tf(prev_doc, target), "tf target={target}");
                }
                prev_doc = Some(d);
                if d == NO_MORE_DOCS {
                    break;
                }
                target = target.saturating_mul(2).saturating_add(7);
            }
        }
    }

    #[test]
    fn advance_summing_tf_records_decode_error() {
        let postings: Vec<_> = (0_u32..1200)
            .map(|i| PostingInput::new(i, (i % 7) + 2, 10))
            .collect();
        let (header, mut bytes) = encode_dense_bitset(&postings, true).expect("encode");
        let entry = read_dir_entry_unchecked(&bytes, 0);
        let tf_start = (header.tf_offset + entry.tf_rel_offset) as usize;
        let payload_start = tf_start + DENSE_CHUNK_TF_HEADER_LEN;
        let offsets = read_tf_window_offsets(&bytes[tf_start..payload_start]);
        let tag_pos = payload_start + offsets[0] as usize;
        bytes[tag_pos] = MAX_BIT_WIDTH + 1;

        let reader = DenseBitsetReader::open_validated(&bytes).expect("validated open");
        let mut cursor = reader.cursor();
        let (doc, _) = cursor.advance_summing_tf(500);
        assert_eq!(doc, NO_MORE_DOCS);
        assert!(matches!(
            cursor.error(),
            Some(PostingsError::CorruptBlock { .. })
        ));
    }
}
