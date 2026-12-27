//! Section 10 `ID_PRIMARY_INDEX` deterministic encoder and zero-copy reader.
//!
//! # Binary Layout (strictly Little-Endian)
//! ```text
//! [0..64]                              IdPrimaryIndexHeader (64B)
//! [64 .. id_offsets_offset]            64B-aligned 512-bit Split-Block Bloom blocks
//! [id_offsets_offset .. id_bytes_off]  (entry_count + 1) × u64 LE offsets (0B when empty)
//! [id_bytes_off .. id_bytes_end]       Contiguous UTF-8 `_id` bytes sorted lexicographically
//! [id_bytes_end .. entries_offset]     0..7 zero padding bytes (8B alignment)
//! [entries_offset .. EOF]              entry_count × 32B IdEntry records
//! ```
//!
//! `QIDIDX02` sections replace the offsets/entries arrays with a block directory and
//! delta-varint entry blocks (Zstd or raw). Format version 3 stores log2 of the entries per block
//! in the header `flags` byte; format version 2 always uses 4096-entry blocks. Format version 4
//! appends an 8-byte-aligned `doc_id -> entry_idx` table and a 16-byte trailer
//! `[doc_table_offset: u64 LE, doc_count: u32 LE, mode: u32 LE]`.
//!
//! Because `.qseg` sections start on 4096-byte page boundaries and `bloom_offset == 64`,
//! memory-mapped `.qseg` files guarantee hardware 64-byte cache-line alignment for the Bloom
//! filter block array with zero copying.

use std::cmp::Ordering;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

use quorix_common::{
    BreakerKind, CircuitBreakerRegistry, PrimaryTerm, QuorixError, QuorixResult, SegmentUlid, SeqNo,
};

use crate::id_index::IdIndexError;
use crate::id_index::bloom::{
    BLOOM_BLOCK_BITS, BLOOM_BLOCK_BYTES, DEFAULT_BLOOM_BITS_PER_KEY, SplitBlockBloomBuilder,
    SplitBlockBloomView,
};
use crate::postings::{decode_varint_u32, decode_varint_u64, encode_varint_u32, encode_varint_u64};
use crate::qseg::{
    MAX_QSEG_DOC_COUNT, QsegReader, QsegWriter, SECTION_COPY_BUF_BYTES, SectionFile, SectionKind,
    TempFileGuard, temp_section_path,
};

/// 8-byte magic header identifying Section 10 `ID_PRIMARY_INDEX` v1.
pub const ID_PRIMARY_INDEX_MAGIC: [u8; 8] = *b"QIDIDX01";

/// 8-byte magic header identifying Section 10 `ID_PRIMARY_INDEX` v2 (block Zstd-3 + delta varints).
pub const ID_PRIMARY_INDEX_V2_MAGIC: [u8; 8] = *b"QIDIDX02";

/// Current wire format version for Section 10 `ID_PRIMARY_INDEX` v1.
pub const ID_PRIMARY_INDEX_FORMAT_VERSION: u16 = 1;

/// Wire format version for Section 10 `ID_PRIMARY_INDEX` v2.
pub const ID_PRIMARY_INDEX_V2_FORMAT_VERSION: u16 = 2;

/// Wire format version for `QIDIDX02` sections whose header carries the block size
/// (`flags` = log2 of the entries per block) and which may store incompressible blocks raw.
pub const ID_PRIMARY_INDEX_V2_SIZED_FORMAT_VERSION: u16 = 3;

/// Wire format version for `QIDIDX02` sections that append an inline `doc_id -> entry_idx` table
/// and a 16-byte trailer so document-to-`_id` lookup needs no `.idtab` sidecar.
pub const ID_PRIMARY_INDEX_V2_DOC_TABLE_FORMAT_VERSION: u16 = 4;

/// Fixed byte length of the `QIDIDX02` v4 trailer:
/// `[doc_table_offset: u64 LE, doc_count: u32 LE, mode: u32 LE]`.
pub const ID_PRIMARY_INDEX_V2_DOC_TABLE_TRAILER_LEN: usize = 16;

/// `QIDIDX02` v4 doc-table encoding: `doc_count × u32 LE` (`u32::MAX` = absent).
const DOC_TABLE_MODE_U32: u32 = 0;

/// `QIDIDX02` v4 doc-table encoding: zero payload bytes (`entry_idx == doc_id` for all docs).
const DOC_TABLE_MODE_IDENTITY: u32 = 1;

/// `QIDIDX02` v4 doc-table encoding: `doc_count × i16 LE` signed delta added to `doc_id`
/// (`i16::MIN` = absent).
const DOC_TABLE_MODE_DELTA_I16: u32 = 2;

const DOC_TABLE_ABSENT_U32: u32 = u32::MAX;
const DOC_TABLE_ABSENT_I16: i16 = i16::MIN;

/// Documents covered per streaming pass when writing a v4 doc table from `winners.tmp`
/// (4 MiB for `i16`, 8 MiB for `u32`).
const DOC_TABLE_PASS_DOCS: usize = 2 * 1024 * 1024;

/// Selects the smallest v4 doc-table encoding that can represent all observed entries.
#[inline]
fn classify_doc_table_mode(
    entry_count: usize,
    doc_count: u32,
    all_identity: bool,
    all_i16_delta: bool,
) -> u32 {
    if all_identity && doc_count as usize == entry_count {
        DOC_TABLE_MODE_IDENTITY
    } else if all_i16_delta {
        DOC_TABLE_MODE_DELTA_I16
    } else {
        DOC_TABLE_MODE_U32
    }
}

/// Byte length of the v4 doc-table payload (excluding the 16-byte trailer).
#[inline]
fn doc_table_payload_len(doc_count: u32, mode: u32) -> Option<u64> {
    match mode {
        DOC_TABLE_MODE_IDENTITY => Some(0),
        DOC_TABLE_MODE_DELTA_I16 => u64::from(doc_count).checked_mul(2),
        DOC_TABLE_MODE_U32 => u64::from(doc_count).checked_mul(4),
        _ => None,
    }
}

/// Updates the streaming v4 doc-table mode flags for one `(entry_idx, doc_id)` pair.
#[inline]
fn update_doc_table_stats(
    entry_idx: usize,
    doc_id: u32,
    max_doc_id: &mut u32,
    all_identity: &mut bool,
    all_i16_delta: &mut bool,
) {
    if doc_id > *max_doc_id {
        *max_doc_id = doc_id;
    }
    if *all_identity && doc_id as usize != entry_idx {
        *all_identity = false;
    }
    if *all_i16_delta {
        let delta = (entry_idx as i64) - i64::from(doc_id);
        if !(-32_767..=32_767).contains(&delta) {
            *all_i16_delta = false;
        }
    }
}

/// Number of entries per block in newly written `QIDIDX02` sections.
pub const ID_PRIMARY_INDEX_V2_BLOCK_ENTRIES: usize = 256;

/// Number of entries per block in `QIDIDX02` sections of format version 2, whose header has no
/// block size field.
pub const ID_PRIMARY_INDEX_V2_LEGACY_BLOCK_ENTRIES: usize = 4096;

/// Largest accepted log2 of the entries per block in a sized `QIDIDX02` header.
const ID_PRIMARY_INDEX_V2_MAX_BLOCK_SHIFT: u8 = 16;

/// Upper bound of the raw (varint) bytes of one entry: 5 + 4 * 10.
const V2_MAX_RAW_BYTES_PER_ENTRY: usize = 45;

/// Fixed byte length of each `QIDIDX02` block directory entry (`5 × u32`).
pub const ID_PRIMARY_INDEX_V2_DIR_ENTRY_LEN: usize = 20;

/// Zstd compression level used for `QIDIDX02` entry/length blocks.
pub const ID_PRIMARY_INDEX_V2_ZSTD_LEVEL: i32 = 1;

#[inline]
fn zigzag_encode_i64(v: i64) -> u64 {
    ((v << 1) ^ (v >> 63)) as u64
}

#[inline]
fn zigzag_decode_i64(v: u64) -> i64 {
    ((v >> 1) as i64) ^ (-((v & 1) as i64))
}

/// Fixed byte length of [`IdPrimaryIndexHeader`].
pub const ID_PRIMARY_INDEX_HEADER_LEN: usize = 64;

/// Fixed wire byte length of each encoded [`IdEntry`].
pub const ID_ENTRY_WIRE_LEN: usize = 32;

/// Primary-index metadata record mapped from each document `_id`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IdEntry {
    /// Segment-local document ordinal (`<= i32::MAX`).
    pub doc_id: u32,
    /// OpenSearch document version.
    pub version: u64,
    /// OpenSearch shard operation sequence number.
    pub seq_no: SeqNo,
    /// Shard primary term at the time of the operation.
    pub primary_term: PrimaryTerm,
}

impl IdEntry {
    /// Constructs a validated [`IdEntry`] enforcing `doc_id <= i32::MAX`.
    pub fn new(
        doc_id: u32,
        version: u64,
        seq_no: SeqNo,
        primary_term: PrimaryTerm,
    ) -> Result<Self, IdIndexError> {
        if doc_id > MAX_QSEG_DOC_COUNT {
            return Err(IdIndexError::DocIdExceedsLimit { doc_id });
        }
        Ok(Self {
            doc_id,
            version,
            seq_no,
            primary_term,
        })
    }

    /// Encodes this entry into its canonical 32-byte Little-Endian wire representation.
    #[must_use]
    pub fn to_le_bytes(&self) -> [u8; ID_ENTRY_WIRE_LEN] {
        let mut out = [0u8; ID_ENTRY_WIRE_LEN];
        out[0..4].copy_from_slice(&self.doc_id.to_le_bytes());
        // Bytes 4..8 are reserved zero.
        out[8..16].copy_from_slice(&self.version.to_le_bytes());
        out[16..24].copy_from_slice(&self.seq_no.as_i64().to_le_bytes());
        out[24..32].copy_from_slice(&self.primary_term.as_u64().to_le_bytes());
        out
    }

    /// Decodes and validates a 32-byte Little-Endian entry record.
    pub fn decode(bytes: &[u8; ID_ENTRY_WIRE_LEN]) -> Result<Self, IdIndexError> {
        let doc_id = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        if doc_id > MAX_QSEG_DOC_COUNT {
            return Err(IdIndexError::CorruptSection {
                reason: format!("entry doc_id ({doc_id}) exceeds i32::MAX ({MAX_QSEG_DOC_COUNT})"),
            });
        }
        let reserved = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
        if reserved != 0 {
            return Err(IdIndexError::CorruptSection {
                reason: format!("entry reserved bytes must be zero, found {reserved:#010x}"),
            });
        }
        let version = u64::from_le_bytes([
            bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15],
        ]);
        let seq_no_raw = i64::from_le_bytes([
            bytes[16], bytes[17], bytes[18], bytes[19], bytes[20], bytes[21], bytes[22], bytes[23],
        ]);
        let seq_no = SeqNo::from_raw(seq_no_raw).map_err(|err| IdIndexError::CorruptSection {
            reason: format!("invalid entry seq_no: {err}"),
        })?;
        let primary_term = PrimaryTerm::new(u64::from_le_bytes([
            bytes[24], bytes[25], bytes[26], bytes[27], bytes[28], bytes[29], bytes[30], bytes[31],
        ]));
        Ok(Self {
            doc_id,
            version,
            seq_no,
            primary_term,
        })
    }
}

/// Diagnostic lookup outcome exposing whether the Bloom filter rejected the probe before search.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IdLookupResult {
    /// Matching [`IdEntry`] when found in the sorted `_id` table.
    pub entry: Option<IdEntry>,
    /// `true` when the lookup terminated early at the Bloom filter (or empty index).
    pub bloom_rejected: bool,
    /// Number of sorted-table binary search comparisons performed (`0` on Bloom rejection).
    pub binary_search_probes: u32,
}

/// 64-byte Little-Endian header stored at offset `0` of Section 10 `ID_PRIMARY_INDEX`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IdPrimaryIndexHeader {
    /// Magic identifier (`*b"QIDIDX01"`).
    pub magic: [u8; 8],
    /// Wire format version ([`ID_PRIMARY_INDEX_FORMAT_VERSION`]).
    pub format_version: u16,
    /// Target bits per key for the Split-Block Bloom Filter (`>= 1`, default `16`).
    pub bloom_bits_per_key: u8,
    /// Flags byte. `0` except in `QIDIDX02` format versions 3 and 4, where it holds log2 of the
    /// entries per block (`1..=16`).
    pub flags: u8,
    /// Number of unique sorted `_id` entries (`<= i32::MAX`).
    pub entry_count: u32,
    /// Number of 64-byte Split-Block Bloom blocks.
    pub bloom_block_count: u32,
    /// Reserved zero word for forward compatibility.
    pub reserved: u32,
    /// Start offset of the Bloom block array (always `64`, 64B-aligned).
    pub bloom_offset: u64,
    /// Start offset of the `(entry_count + 1)` Little-Endian `u64` offset array (64B-aligned).
    pub id_offsets_offset: u64,
    /// Start offset of the contiguous sorted UTF-8 `_id` byte blob.
    pub id_bytes_offset: u64,
    /// Byte length of the contiguous UTF-8 `_id` byte blob.
    pub id_bytes_len: u64,
    /// Start offset of the parallel `entry_count × 32B` [`IdEntry`] array (8B-aligned).
    pub entries_offset: u64,
}

impl IdPrimaryIndexHeader {
    /// Entries per block of a `QIDIDX02` section (only meaningful for the `QIDIDX02` magic).
    #[inline]
    #[must_use]
    pub fn v2_block_entries(&self) -> usize {
        if self.format_version >= ID_PRIMARY_INDEX_V2_SIZED_FORMAT_VERSION {
            1usize << self.flags
        } else {
            ID_PRIMARY_INDEX_V2_LEGACY_BLOCK_ENTRIES
        }
    }

    /// `true` when a `QIDIDX02` block whose `comp_len` equals its `raw_len` is stored raw.
    #[inline]
    fn v2_has_raw_blocks(&self) -> bool {
        self.format_version >= ID_PRIMARY_INDEX_V2_SIZED_FORMAT_VERSION
    }

    /// `true` when the section carries an inline `doc_id -> entry_idx` table (`QIDIDX02` v4).
    #[inline]
    #[must_use]
    pub fn v2_has_doc_table(&self) -> bool {
        self.magic == ID_PRIMARY_INDEX_V2_MAGIC
            && self.format_version == ID_PRIMARY_INDEX_V2_DOC_TABLE_FORMAT_VERSION
    }

    /// Serializes this header into its exact 64-byte Little-Endian wire representation.
    #[must_use]
    pub fn to_le_bytes(&self) -> [u8; ID_PRIMARY_INDEX_HEADER_LEN] {
        let mut out = [0u8; ID_PRIMARY_INDEX_HEADER_LEN];
        out[0..8].copy_from_slice(&self.magic);
        out[8..10].copy_from_slice(&self.format_version.to_le_bytes());
        out[10] = self.bloom_bits_per_key;
        out[11] = self.flags;
        out[12..16].copy_from_slice(&self.entry_count.to_le_bytes());
        out[16..20].copy_from_slice(&self.bloom_block_count.to_le_bytes());
        out[20..24].copy_from_slice(&self.reserved.to_le_bytes());
        out[24..32].copy_from_slice(&self.bloom_offset.to_le_bytes());
        out[32..40].copy_from_slice(&self.id_offsets_offset.to_le_bytes());
        out[40..48].copy_from_slice(&self.id_bytes_offset.to_le_bytes());
        out[48..56].copy_from_slice(&self.id_bytes_len.to_le_bytes());
        out[56..64].copy_from_slice(&self.entries_offset.to_le_bytes());
        out
    }

    /// Parses and validates a 64-byte Little-Endian Section 10 header (`QIDIDX01` or `QIDIDX02`).
    pub fn decode(bytes: &[u8; ID_PRIMARY_INDEX_HEADER_LEN]) -> Result<Self, IdIndexError> {
        let magic: [u8; 8] = bytes[0..8].try_into().expect("exact 8-byte magic slice");
        let format_version = u16::from_le_bytes([bytes[8], bytes[9]]);
        let is_v1 =
            magic == ID_PRIMARY_INDEX_MAGIC && format_version == ID_PRIMARY_INDEX_FORMAT_VERSION;
        let is_v2_sized = magic == ID_PRIMARY_INDEX_V2_MAGIC
            && (format_version == ID_PRIMARY_INDEX_V2_SIZED_FORMAT_VERSION
                || format_version == ID_PRIMARY_INDEX_V2_DOC_TABLE_FORMAT_VERSION);
        let is_v2 = (magic == ID_PRIMARY_INDEX_V2_MAGIC
            && format_version == ID_PRIMARY_INDEX_V2_FORMAT_VERSION)
            || is_v2_sized;
        if !is_v1 && !is_v2 {
            if magic != ID_PRIMARY_INDEX_MAGIC && magic != ID_PRIMARY_INDEX_V2_MAGIC {
                return Err(IdIndexError::CorruptSection {
                    reason: format!("invalid magic {magic:02x?}"),
                });
            }
            return Err(IdIndexError::CorruptSection {
                reason: format!(
                    "unsupported format_version {format_version}: the segment was written by a \
                     newer version of Quorix"
                ),
            });
        }
        let bloom_bits_per_key = bytes[10];
        if bloom_bits_per_key == 0 {
            return Err(IdIndexError::CorruptSection {
                reason: "bloom_bits_per_key must be >= 1".to_owned(),
            });
        }
        let flags = bytes[11];
        if is_v2_sized {
            if flags == 0 || flags > ID_PRIMARY_INDEX_V2_MAX_BLOCK_SHIFT {
                return Err(IdIndexError::CorruptSection {
                    reason: format!(
                        "QIDIDX02 block size shift {flags} outside 1..={ID_PRIMARY_INDEX_V2_MAX_BLOCK_SHIFT}"
                    ),
                });
            }
        } else if flags != 0 {
            return Err(IdIndexError::CorruptSection {
                reason: format!("non-zero header flags {flags:#04x}"),
            });
        }
        let entry_count = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
        if entry_count > MAX_QSEG_DOC_COUNT {
            return Err(IdIndexError::CorruptSection {
                reason: format!(
                    "header entry_count ({entry_count}) exceeds i32::MAX ({MAX_QSEG_DOC_COUNT})"
                ),
            });
        }
        let bloom_block_count = u32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
        let reserved = u32::from_le_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]);
        if is_v1 && reserved != 0 {
            return Err(IdIndexError::CorruptSection {
                reason: format!("non-zero header reserved field {reserved:#010x}"),
            });
        }
        let bloom_offset = u64::from_le_bytes([
            bytes[24], bytes[25], bytes[26], bytes[27], bytes[28], bytes[29], bytes[30], bytes[31],
        ]);
        let id_offsets_offset = u64::from_le_bytes([
            bytes[32], bytes[33], bytes[34], bytes[35], bytes[36], bytes[37], bytes[38], bytes[39],
        ]);
        let id_bytes_offset = u64::from_le_bytes([
            bytes[40], bytes[41], bytes[42], bytes[43], bytes[44], bytes[45], bytes[46], bytes[47],
        ]);
        let id_bytes_len = u64::from_le_bytes([
            bytes[48], bytes[49], bytes[50], bytes[51], bytes[52], bytes[53], bytes[54], bytes[55],
        ]);
        let entries_offset = u64::from_le_bytes([
            bytes[56], bytes[57], bytes[58], bytes[59], bytes[60], bytes[61], bytes[62], bytes[63],
        ]);

        Ok(Self {
            magic,
            format_version,
            bloom_bits_per_key,
            flags,
            entry_count,
            bloom_block_count,
            reserved,
            bloom_offset,
            id_offsets_offset,
            id_bytes_offset,
            id_bytes_len,
            entries_offset,
        })
    }
}

/// Computes the expected Bloom block count for `entry_count` and `bits_per_key`.
fn expected_bloom_blocks(entry_count: u32, bits_per_key: u8) -> Result<u32, IdIndexError> {
    if entry_count == 0 {
        return Ok(0);
    }
    let total_bits = u64::from(entry_count)
        .checked_mul(u64::from(bits_per_key))
        .ok_or(IdIndexError::LayoutOverflow {
            reason: "Bloom total_bits overflowed u64",
        })?;
    let blocks = total_bits.div_ceil(BLOOM_BLOCK_BITS as u64);
    u32::try_from(blocks).map_err(|_| IdIndexError::LayoutOverflow {
        reason: "Bloom block count exceeds u32::MAX",
    })
}

/// Deterministic builder for Section 10 `ID_PRIMARY_INDEX`.
#[derive(Debug, Clone)]
pub struct IdPrimaryIndexWriter {
    bloom_bits_per_key: u8,
    entries: Vec<(String, IdEntry)>,
}

impl Default for IdPrimaryIndexWriter {
    fn default() -> Self {
        Self::new()
    }
}

impl IdPrimaryIndexWriter {
    /// Creates an empty writer configured with [`DEFAULT_BLOOM_BITS_PER_KEY`] (`16`).
    #[must_use]
    pub fn new() -> Self {
        Self {
            bloom_bits_per_key: DEFAULT_BLOOM_BITS_PER_KEY,
            entries: Vec::new(),
        }
    }

    /// Creates an empty writer pre-sized for `capacity` entries at `16` bits/key.
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            bloom_bits_per_key: DEFAULT_BLOOM_BITS_PER_KEY,
            entries: Vec::with_capacity(capacity),
        }
    }

    /// Overrides the Split-Block Bloom Filter `bits_per_key` (must be `>= 1`).
    pub fn with_bloom_bits_per_key(mut self, bits_per_key: u8) -> Result<Self, IdIndexError> {
        if bits_per_key == 0 {
            return Err(IdIndexError::InvalidBitsPerKey { bits_per_key });
        }
        self.bloom_bits_per_key = bits_per_key;
        Ok(self)
    }

    /// Returns the number of entries buffered in this writer.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` when no entries have been added yet.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Inserts an `(id, IdEntry)` pair, validating `entry.doc_id <= i32::MAX`.
    ///
    /// Duplicate `_id`s are rejected deterministically during encoding.
    pub fn add(
        &mut self,
        id: impl Into<String>,
        entry: IdEntry,
    ) -> Result<&mut Self, IdIndexError> {
        if entry.doc_id > MAX_QSEG_DOC_COUNT {
            return Err(IdIndexError::DocIdExceedsLimit {
                doc_id: entry.doc_id,
            });
        }
        self.entries.push((id.into(), entry));
        Ok(self)
    }

    /// Encodes a deterministic Little-Endian Section 10 payload without consuming the writer.
    pub fn encode(&self) -> Result<Vec<u8>, IdIndexError> {
        self.encode_with_doc_table(true)
    }

    /// Encodes a deterministic Little-Endian Section 10 payload; when `write_doc_table` is
    /// `false`, emits `QIDIDX02` version 3 so pre-1.1.0 nodes can read the segment.
    pub fn encode_with_doc_table(&self, write_doc_table: bool) -> Result<Vec<u8>, IdIndexError> {
        if self.entries.len() > MAX_QSEG_DOC_COUNT as usize {
            return Err(IdIndexError::LayoutOverflow {
                reason: "entry count exceeds i32::MAX",
            });
        }
        let mut order: Vec<usize> = (0..self.entries.len()).collect();
        order.sort_unstable_by(|&a, &b| {
            self.entries[a]
                .0
                .as_bytes()
                .cmp(self.entries[b].0.as_bytes())
        });
        self.encode_sorted_order(&order, write_doc_table)
    }

    /// Consumes the writer and encodes a deterministic Little-Endian Section 10 payload.
    pub fn finish(mut self) -> Result<Vec<u8>, IdIndexError> {
        if self.entries.len() > MAX_QSEG_DOC_COUNT as usize {
            return Err(IdIndexError::LayoutOverflow {
                reason: "entry count exceeds i32::MAX",
            });
        }
        self.entries
            .sort_unstable_by(|a, b| a.0.as_bytes().cmp(b.0.as_bytes()));
        let order: Vec<usize> = (0..self.entries.len()).collect();
        self.encode_sorted_order(&order, true)
    }

    /// Encodes Section 10 and registers it directly on `writer` as
    /// [`SectionKind::IdPrimaryIndex`], returning the encoded byte length.
    pub fn write_to_qseg(&self, writer: &mut QsegWriter) -> Result<usize, IdIndexError> {
        self.write_to_qseg_with_doc_table(writer, true)
    }

    /// Encodes Section 10 (v4 when `write_doc_table` is `true`, v3 otherwise) and registers it
    /// on `writer` as [`SectionKind::IdPrimaryIndex`], returning the encoded byte length.
    pub fn write_to_qseg_with_doc_table(
        &self,
        writer: &mut QsegWriter,
        write_doc_table: bool,
    ) -> Result<usize, IdIndexError> {
        let payload = self.encode_with_doc_table(write_doc_table)?;
        let len = payload.len();
        writer.add_section(SectionKind::IdPrimaryIndex, payload)?;
        Ok(len)
    }

    fn encode_sorted_order(
        &self,
        order: &[usize],
        write_doc_table: bool,
    ) -> Result<Vec<u8>, IdIndexError> {
        let src = OrderedEntries {
            entries: &self.entries,
            order,
        };
        encode_sorted_source(&src, self.bloom_bits_per_key, write_doc_table)
    }

    #[allow(dead_code)]
    fn encode_v1(&self) -> Result<Vec<u8>, IdIndexError> {
        if self.entries.len() > MAX_QSEG_DOC_COUNT as usize {
            return Err(IdIndexError::LayoutOverflow {
                reason: "entry count exceeds i32::MAX",
            });
        }
        let mut order: Vec<usize> = (0..self.entries.len()).collect();
        order.sort_unstable_by(|&a, &b| {
            self.entries[a]
                .0
                .as_bytes()
                .cmp(self.entries[b].0.as_bytes())
        });
        let src = OrderedEntries {
            entries: &self.entries,
            order: &order,
        };
        encode_sorted_v1(&src, self.bloom_bits_per_key)
    }
}

/// Entries of a Section 10 table addressed by rank in ascending `_id` byte order.
trait SortedIdSource {
    fn count(&self) -> usize;
    fn id(&self, rank: usize) -> &str;
    fn entry(&self, rank: usize) -> IdEntry;
}

/// Unsorted writer entries viewed through a permutation that sorts them by `_id`.
struct OrderedEntries<'a> {
    entries: &'a [(String, IdEntry)],
    order: &'a [usize],
}

impl SortedIdSource for OrderedEntries<'_> {
    fn count(&self) -> usize {
        self.order.len()
    }

    fn id(&self, rank: usize) -> &str {
        self.entries[self.order[rank]].0.as_str()
    }

    fn entry(&self, rank: usize) -> IdEntry {
        self.entries[self.order[rank]].1
    }
}

fn encode_sorted_source<S: SortedIdSource + ?Sized>(
    src: &S,
    bloom_bits_per_key: u8,
    write_doc_table: bool,
) -> Result<Vec<u8>, IdIndexError> {
    if src.count() == 0 {
        return encode_sorted_v1(src, bloom_bits_per_key);
    }
    encode_sorted_v2_layout(src, bloom_bits_per_key, false, write_doc_table)
}

/// Table of `(_id, entry)` pairs appended in strictly ascending `_id` byte order.
///
/// Holds the ids in one contiguous arena instead of one `String` per entry, and encodes to the
/// same Section 10 bytes [`IdPrimaryIndexWriter`] produces for the same entries.
#[derive(Debug, Clone, Default)]
pub struct SortedIdTable {
    arena: String,
    ends: Vec<usize>,
    entries: Vec<IdEntry>,
}

impl SortedIdTable {
    /// Creates an empty table pre-sized for `entries` entries of about `id_bytes` bytes in total.
    #[must_use]
    pub fn with_capacity(entries: usize, id_bytes: usize) -> Self {
        Self {
            arena: String::with_capacity(id_bytes),
            ends: Vec::with_capacity(entries),
            entries: Vec::with_capacity(entries),
        }
    }

    /// Returns the number of entries.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` when the table holds no entries.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Appends `(id, entry)`; `id` must sort strictly after the previous `_id`.
    pub fn push(&mut self, id: &str, entry: IdEntry) -> Result<(), IdIndexError> {
        if entry.doc_id > MAX_QSEG_DOC_COUNT {
            return Err(IdIndexError::DocIdExceedsLimit {
                doc_id: entry.doc_id,
            });
        }
        if let Some(prev) = self.ids_last() {
            match prev.as_bytes().cmp(id.as_bytes()) {
                Ordering::Less => {}
                Ordering::Equal => return Err(IdIndexError::DuplicateId { id: id.to_owned() }),
                Ordering::Greater => {
                    return Err(IdIndexError::CorruptSection {
                        reason: format!("sorted id table received out-of-order _id {id:?}"),
                    });
                }
            }
        }
        self.arena.push_str(id);
        self.ends.push(self.arena.len());
        self.entries.push(entry);
        Ok(())
    }

    /// Returns the `_id` and entry at `rank`.
    #[must_use]
    pub fn get(&self, rank: usize) -> Option<(&str, IdEntry)> {
        let entry = *self.entries.get(rank)?;
        Some((SortedIdSource::id(self, rank), entry))
    }

    /// Iterates `(_id, entry)` pairs in ascending `_id` order.
    pub fn iter(&self) -> impl Iterator<Item = (&str, IdEntry)> + '_ {
        (0..self.entries.len()).map(|rank| (SortedIdSource::id(self, rank), self.entries[rank]))
    }

    fn ids_last(&self) -> Option<&str> {
        let rank = self.entries.len().checked_sub(1)?;
        Some(SortedIdSource::id(self, rank))
    }

    /// Encodes the table as a Section 10 payload with the given Bloom `bits_per_key`.
    pub fn encode(&self, bloom_bits_per_key: u8) -> Result<Vec<u8>, IdIndexError> {
        self.encode_with_doc_table(bloom_bits_per_key, true)
    }

    /// Encodes the table as a Section 10 payload (`QIDIDX02` v4 when `write_doc_table` is `true`,
    /// v3 otherwise).
    pub fn encode_with_doc_table(
        &self,
        bloom_bits_per_key: u8,
        write_doc_table: bool,
    ) -> Result<Vec<u8>, IdIndexError> {
        if bloom_bits_per_key == 0 {
            return Err(IdIndexError::InvalidBitsPerKey {
                bits_per_key: bloom_bits_per_key,
            });
        }
        if self.entries.len() > MAX_QSEG_DOC_COUNT as usize {
            return Err(IdIndexError::LayoutOverflow {
                reason: "entry count exceeds i32::MAX",
            });
        }
        encode_sorted_source(self, bloom_bits_per_key, write_doc_table)
    }

    /// Encodes the table and registers it on `writer` as [`SectionKind::IdPrimaryIndex`],
    /// returning the encoded byte length.
    pub fn write_to_qseg(
        &self,
        bloom_bits_per_key: u8,
        writer: &mut QsegWriter,
    ) -> Result<usize, IdIndexError> {
        self.write_to_qseg_with_doc_table(bloom_bits_per_key, writer, true)
    }

    /// Encodes the table (v4 when `write_doc_table` is `true`, v3 otherwise) and registers it
    /// on `writer` as [`SectionKind::IdPrimaryIndex`], returning the encoded byte length.
    pub fn write_to_qseg_with_doc_table(
        &self,
        bloom_bits_per_key: u8,
        writer: &mut QsegWriter,
        write_doc_table: bool,
    ) -> Result<usize, IdIndexError> {
        let payload = self.encode_with_doc_table(bloom_bits_per_key, write_doc_table)?;
        let len = payload.len();
        writer.add_section(SectionKind::IdPrimaryIndex, payload)?;
        Ok(len)
    }
}

impl SortedIdSource for SortedIdTable {
    fn count(&self) -> usize {
        self.entries.len()
    }

    fn id(&self, rank: usize) -> &str {
        let start = if rank == 0 { 0 } else { self.ends[rank - 1] };
        &self.arena[start..self.ends[rank]]
    }

    fn entry(&self, rank: usize) -> IdEntry {
        self.entries[rank]
    }
}

/// Encodes `QIDIDX02`; `legacy` selects format version 2 (4096-entry blocks, always Zstd).
/// When `!legacy && write_doc_table`, emits format version 4 with an inline `doc_id -> entry_idx`
/// table and 16-byte trailer.
fn encode_sorted_v2_layout<S: SortedIdSource + ?Sized>(
    src: &S,
    bloom_bits_per_key: u8,
    legacy: bool,
    write_doc_table: bool,
) -> Result<Vec<u8>, IdIndexError> {
    let emit_doc_table = !legacy && write_doc_table;
    let block_entries = if legacy {
        ID_PRIMARY_INDEX_V2_LEGACY_BLOCK_ENTRIES
    } else {
        ID_PRIMARY_INDEX_V2_BLOCK_ENTRIES
    };
    let count = src.count();
    let entry_count = u32::try_from(count).map_err(|_| IdIndexError::LayoutOverflow {
        reason: "entry count exceeds u32::MAX",
    })?;

    let mut id_bytes_len = 0u64;
    let mut prev_id: Option<&str> = None;
    let mut max_doc_id = 0u32;
    let mut all_identity = true;
    let mut all_i16_delta = true;
    for idx in 0..count {
        let id = src.id(idx);
        if let Some(prev) = prev_id
            && prev.as_bytes() == id.as_bytes()
        {
            return Err(IdIndexError::DuplicateId { id: id.to_owned() });
        }
        prev_id = Some(id);
        id_bytes_len =
            id_bytes_len
                .checked_add(id.len() as u64)
                .ok_or(IdIndexError::LayoutOverflow {
                    reason: "total _id byte length overflowed u64",
                })?;
        if emit_doc_table {
            update_doc_table_stats(
                idx,
                src.entry(idx).doc_id,
                &mut max_doc_id,
                &mut all_identity,
                &mut all_i16_delta,
            );
        }
    }
    if id_bytes_len > u64::from(u32::MAX) {
        // Fall back to v1 if raw _id bytes exceed u32 offset range.
        return encode_sorted_v1(src, bloom_bits_per_key);
    }

    let mut bloom = SplitBlockBloomBuilder::try_with_expected_keys(count, bloom_bits_per_key)?;
    for idx in 0..count {
        bloom.insert(src.id(idx));
    }
    let bloom_block_count =
        u32::try_from(bloom.block_count()).map_err(|_| IdIndexError::LayoutOverflow {
            reason: "Bloom block count exceeds u32::MAX",
        })?;
    let bloom_bytes_len = u64::from(bloom_block_count)
        .checked_mul(BLOOM_BLOCK_BYTES as u64)
        .ok_or(IdIndexError::LayoutOverflow {
            reason: "Bloom byte length overflowed u64",
        })?;

    let block_count = count.div_ceil(block_entries);
    let block_count_u32 = u32::try_from(block_count).map_err(|_| IdIndexError::LayoutOverflow {
        reason: "block count exceeds u32::MAX",
    })?;
    let dir_bytes_len = (block_count as u64)
        .checked_mul(ID_PRIMARY_INDEX_V2_DIR_ENTRY_LEN as u64)
        .ok_or(IdIndexError::LayoutOverflow {
            reason: "block directory byte length overflowed u64",
        })?;

    // Build compressed entry/id_len blocks and directory.
    let mut dir_entries: Vec<[u32; 5]> = Vec::with_capacity(block_count);
    let mut comp_buf: Vec<u8> = Vec::new();
    let mut raw_buf: Vec<u8> = Vec::new();
    let mut frame_buf: Vec<u8> = Vec::new();
    let mut cur_id_off: u32 = 0;
    // One compression context for all blocks; the reader needs neither frame content size nor
    // checksum (the directory carries `raw_len`).
    let zstd_err = |err: std::io::Error| IdIndexError::CorruptSection {
        reason: format!("QIDIDX02 Zstd compression failed: {err}"),
    };
    let mut compressor =
        zstd::bulk::Compressor::new(ID_PRIMARY_INDEX_V2_ZSTD_LEVEL).map_err(zstd_err)?;
    compressor
        .set_parameter(zstd::zstd_safe::CParameter::ContentSizeFlag(false))
        .map_err(zstd_err)?;
    compressor
        .set_parameter(zstd::zstd_safe::CParameter::ChecksumFlag(false))
        .map_err(zstd_err)?;

    for chunk_start in (0..count).step_by(block_entries) {
        let chunk_end = (chunk_start + block_entries).min(count);
        let first_id = src.id(chunk_start);
        let first_id_off = cur_id_off;
        let first_id_len =
            u32::try_from(first_id.len()).map_err(|_| IdIndexError::LayoutOverflow {
                reason: "_id length exceeds u32::MAX",
            })?;

        raw_buf.clear();
        let mut prev_doc_id = 0i64;
        let mut prev_version = 0u64;
        let mut prev_seq_no = 0i64;
        let mut prev_term = 0u64;
        for (i, idx) in (chunk_start..chunk_end).enumerate() {
            let id = src.id(idx);
            let entry = src.entry(idx);
            let id_len_u32 = u32::try_from(id.len()).map_err(|_| IdIndexError::LayoutOverflow {
                reason: "_id length exceeds u32::MAX",
            })?;
            cur_id_off =
                cur_id_off
                    .checked_add(id_len_u32)
                    .ok_or(IdIndexError::LayoutOverflow {
                        reason: "_id byte offset exceeds u32::MAX",
                    })?;
            encode_varint_u32(id_len_u32, &mut raw_buf);
            let doc_id_i64 = i64::from(entry.doc_id);
            let ver = entry.version;
            let seq = entry.seq_no.as_i64();
            let term = entry.primary_term.as_u64();
            if i == 0 {
                encode_varint_u32(entry.doc_id, &mut raw_buf);
                encode_varint_u64(ver, &mut raw_buf);
                encode_varint_u64(seq as u64, &mut raw_buf);
                encode_varint_u64(term, &mut raw_buf);
            } else {
                encode_varint_u64(zigzag_encode_i64(doc_id_i64 - prev_doc_id), &mut raw_buf);
                encode_varint_u64(
                    zigzag_encode_i64(ver.wrapping_sub(prev_version) as i64),
                    &mut raw_buf,
                );
                encode_varint_u64(
                    zigzag_encode_i64(seq.wrapping_sub(prev_seq_no)),
                    &mut raw_buf,
                );
                encode_varint_u64(
                    zigzag_encode_i64(term.wrapping_sub(prev_term) as i64),
                    &mut raw_buf,
                );
            }
            prev_doc_id = doc_id_i64;
            prev_version = ver;
            prev_seq_no = seq;
            prev_term = term;
        }

        let raw_len = u32::try_from(raw_buf.len()).map_err(|_| IdIndexError::LayoutOverflow {
            reason: "compressed block raw length exceeds u32::MAX",
        })?;
        frame_buf.clear();
        frame_buf.reserve(zstd::zstd_safe::compress_bound(raw_buf.len()));
        compressor
            .compress_to_buffer(&raw_buf, &mut frame_buf)
            .map_err(zstd_err)?;
        // A block that Zstd shrinks by less than 10 % is stored raw (`comp_len == raw_len`),
        // which spares the reader a decompression.
        let compressed: &[u8] = if !legacy && frame_buf.len() as u64 * 10 > u64::from(raw_len) * 9 {
            &raw_buf
        } else {
            &frame_buf
        };
        let comp_off = u32::try_from(comp_buf.len()).map_err(|_| IdIndexError::LayoutOverflow {
            reason: "compressed payload exceeds u32::MAX",
        })?;
        let comp_len =
            u32::try_from(compressed.len()).map_err(|_| IdIndexError::LayoutOverflow {
                reason: "compressed block length exceeds u32::MAX",
            })?;
        comp_buf.extend_from_slice(compressed);
        dir_entries.push([first_id_off, first_id_len, comp_off, comp_len, raw_len]);
    }

    let bloom_offset = ID_PRIMARY_INDEX_HEADER_LEN as u64;
    let dir_offset =
        bloom_offset
            .checked_add(bloom_bytes_len)
            .ok_or(IdIndexError::LayoutOverflow {
                reason: "dir_offset overflow",
            })?;
    let id_bytes_offset =
        dir_offset
            .checked_add(dir_bytes_len)
            .ok_or(IdIndexError::LayoutOverflow {
                reason: "id_bytes_offset overflow",
            })?;
    let id_bytes_end =
        id_bytes_offset
            .checked_add(id_bytes_len)
            .ok_or(IdIndexError::LayoutOverflow {
                reason: "id_bytes_end overflow",
            })?;
    let entries_offset =
        id_bytes_end
            .checked_next_multiple_of(8)
            .ok_or(IdIndexError::LayoutOverflow {
                reason: "entries_offset alignment overflow",
            })?;
    let comp_end =
        entries_offset
            .checked_add(comp_buf.len() as u64)
            .ok_or(IdIndexError::LayoutOverflow {
                reason: "section compressed blocks overflow",
            })?;
    let doc_table_meta = if emit_doc_table {
        let doc_count = max_doc_id
            .checked_add(1)
            .ok_or(IdIndexError::LayoutOverflow {
                reason: "doc_table doc_count overflow",
            })?;
        let mode = classify_doc_table_mode(count, doc_count, all_identity, all_i16_delta);
        let dt_offset =
            comp_end
                .checked_next_multiple_of(8)
                .ok_or(IdIndexError::LayoutOverflow {
                    reason: "doc_table offset alignment overflow",
                })?;
        let payload_len =
            doc_table_payload_len(doc_count, mode).ok_or(IdIndexError::LayoutOverflow {
                reason: "doc_table byte length overflow",
            })?;
        let end = dt_offset
            .checked_add(payload_len)
            .and_then(|v| v.checked_add(ID_PRIMARY_INDEX_V2_DOC_TABLE_TRAILER_LEN as u64))
            .ok_or(IdIndexError::LayoutOverflow {
                reason: "doc_table total byte length overflow",
            })?;
        Some((doc_count, mode, dt_offset, end))
    } else {
        None
    };
    let total_len = doc_table_meta.map_or(comp_end, |(_, _, _, end)| end);
    let total_len_usize = usize::try_from(total_len).map_err(|_| IdIndexError::LayoutOverflow {
        reason: "section total byte length exceeds usize",
    })?;

    let header = IdPrimaryIndexHeader {
        magic: ID_PRIMARY_INDEX_V2_MAGIC,
        format_version: if legacy {
            ID_PRIMARY_INDEX_V2_FORMAT_VERSION
        } else if emit_doc_table {
            ID_PRIMARY_INDEX_V2_DOC_TABLE_FORMAT_VERSION
        } else {
            ID_PRIMARY_INDEX_V2_SIZED_FORMAT_VERSION
        },
        bloom_bits_per_key,
        flags: if legacy {
            0
        } else {
            block_entries.trailing_zeros() as u8
        },
        entry_count,
        bloom_block_count,
        reserved: block_count_u32,
        bloom_offset,
        id_offsets_offset: dir_offset,
        id_bytes_offset,
        id_bytes_len,
        entries_offset,
    };

    let mut out = Vec::with_capacity(total_len_usize);
    out.extend_from_slice(&header.to_le_bytes());
    bloom.encode_blocks_into(&mut out);
    debug_assert_eq!(out.len() as u64, dir_offset);

    for rec in dir_entries {
        for field in rec {
            out.extend_from_slice(&field.to_le_bytes());
        }
    }
    debug_assert_eq!(out.len() as u64, id_bytes_offset);

    for idx in 0..count {
        out.extend_from_slice(src.id(idx).as_bytes());
    }
    debug_assert_eq!(out.len() as u64, id_bytes_end);

    let pad_len = (entries_offset - id_bytes_end) as usize;
    out.resize(out.len() + pad_len, 0u8);
    debug_assert_eq!(out.len() as u64, entries_offset);

    out.extend_from_slice(&comp_buf);
    if let Some((doc_count, mode, dt_offset, _)) = doc_table_meta {
        let dt_pad = (dt_offset - comp_end) as usize;
        out.resize(out.len() + dt_pad, 0u8);
        debug_assert_eq!(out.len() as u64, dt_offset);
        match mode {
            DOC_TABLE_MODE_IDENTITY => {}
            DOC_TABLE_MODE_DELTA_I16 => {
                let mut deltas = vec![DOC_TABLE_ABSENT_I16; doc_count as usize];
                for idx in 0..count {
                    let doc_id = src.entry(idx).doc_id;
                    deltas[doc_id as usize] = ((idx as i64) - i64::from(doc_id)) as i16;
                }
                for d in deltas {
                    out.extend_from_slice(&d.to_le_bytes());
                }
            }
            DOC_TABLE_MODE_U32 => {
                let mut slots = vec![DOC_TABLE_ABSENT_U32; doc_count as usize];
                for idx in 0..count {
                    slots[src.entry(idx).doc_id as usize] = idx as u32;
                }
                for s in slots {
                    out.extend_from_slice(&s.to_le_bytes());
                }
            }
            _ => unreachable!("classified doc table mode"),
        }
        out.extend_from_slice(&dt_offset.to_le_bytes());
        out.extend_from_slice(&doc_count.to_le_bytes());
        out.extend_from_slice(&mode.to_le_bytes());
    }
    debug_assert_eq!(out.len(), total_len_usize);
    Ok(out)
}

/// Encodes a sorted `winners.tmp` file written by `merge_id_primary_index` into a temporary
/// `QIDIDX02` [`SectionFile`] without holding all `_id` strings or entries in RAM.
///
/// Each record in `winners_path` has layout:
/// `[id_len: u32 LE][id_bytes: id_len][doc_id: u32 LE][version: u64 LE][seq_no: i64 LE][primary_term: u64 LE]`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_id_winners_to_section_file(
    winners_path: &Path,
    count: usize,
    id_bytes_len: u64,
    bloom_bits_per_key: u8,
    dir: &Path,
    ulid: SegmentUlid,
    breakers: Option<&CircuitBreakerRegistry>,
    write_doc_table: bool,
) -> QuorixResult<SectionFile> {
    encode_id_winners_impl(
        winners_path,
        count,
        id_bytes_len,
        bloom_bits_per_key,
        dir,
        ulid,
        breakers,
        write_doc_table,
        None,
    )
}

/// Like [`encode_id_winners_to_section_file`], except each record carries `(seg_idx: u32 LE,
/// old_doc: u32 LE)` instead of a final `doc_id`, which is remapped inline through `remaps`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_id_winners_to_section_file_with_remaps(
    winners_path: &Path,
    count: usize,
    id_bytes_len: u64,
    bloom_bits_per_key: u8,
    dir: &Path,
    ulid: SegmentUlid,
    breakers: Option<&CircuitBreakerRegistry>,
    write_doc_table: bool,
    remaps: &[Vec<u32>],
) -> QuorixResult<SectionFile> {
    encode_id_winners_impl(
        winners_path,
        count,
        id_bytes_len,
        bloom_bits_per_key,
        dir,
        ulid,
        breakers,
        write_doc_table,
        Some(remaps),
    )
}

#[allow(clippy::too_many_arguments)]
fn encode_id_winners_impl(
    winners_path: &Path,
    count: usize,
    id_bytes_len: u64,
    bloom_bits_per_key: u8,
    dir: &Path,
    ulid: SegmentUlid,
    breakers: Option<&CircuitBreakerRegistry>,
    write_doc_table: bool,
    remaps: Option<&[Vec<u32>]>,
) -> QuorixResult<SectionFile> {
    if bloom_bits_per_key == 0 {
        return Err(IdIndexError::InvalidBitsPerKey {
            bits_per_key: bloom_bits_per_key,
        }
        .into());
    }
    if count > MAX_QSEG_DOC_COUNT as usize {
        return Err(IdIndexError::LayoutOverflow {
            reason: "entry count exceeds i32::MAX",
        }
        .into());
    }
    let io_err = |err: std::io::Error| QuorixError::Io {
        reason: err.to_string(),
        caused_by: None,
    };
    let out_guard = TempFileGuard::new(temp_section_path(dir, ulid, "id_index"));
    if count == 0 {
        let empty = encode_sorted_v1(&SortedIdTable::with_capacity(0, 0), bloom_bits_per_key)?;
        let mut out = File::create(out_guard.path()).map_err(io_err)?;
        out.write_all(&empty).map_err(io_err)?;
        out.flush().map_err(io_err)?;
        return Ok(SectionFile::new(out_guard, empty.len() as u64, None));
    }

    let bloom_blocks = count
        .saturating_mul(usize::from(bloom_bits_per_key))
        .div_ceil(BLOOM_BLOCK_BITS)
        .max(1);
    let bloom_bytes_est = (bloom_blocks as u64).saturating_mul(BLOOM_BLOCK_BYTES as u64);
    let _bloom_res = match breakers {
        Some(reg) => Some(reg.reserve(BreakerKind::Fielddata, bloom_bytes_est)?),
        None => None,
    };
    let mut bloom = SplitBlockBloomBuilder::try_with_expected_keys(count, bloom_bits_per_key)?;
    let bloom_block_count =
        u32::try_from(bloom.block_count()).map_err(|_| IdIndexError::LayoutOverflow {
            reason: "Bloom block count exceeds u32::MAX",
        })?;
    let bloom_bytes_len = u64::from(bloom_block_count)
        .checked_mul(BLOOM_BLOCK_BYTES as u64)
        .ok_or(IdIndexError::LayoutOverflow {
            reason: "Bloom byte length overflowed u64",
        })?;

    let read_winner = |reader: &mut BufReader<File>,
                       id_buf: &mut Vec<u8>|
     -> QuorixResult<IdEntry> {
        let mut len_buf = [0u8; 4];
        reader.read_exact(&mut len_buf).map_err(io_err)?;
        let id_len = u32::from_le_bytes(len_buf) as usize;
        id_buf.resize(id_len, 0u8);
        reader.read_exact(id_buf).map_err(io_err)?;
        if let Some(per_seg_remaps) = remaps {
            let mut meta = [0u8; 32];
            reader.read_exact(&mut meta).map_err(io_err)?;
            let seg_idx = u32::from_le_bytes(meta[0..4].try_into().expect("4B")) as usize;
            let old_doc = u32::from_le_bytes(meta[4..8].try_into().expect("4B")) as usize;
            let doc_id = per_seg_remaps
                .get(seg_idx)
                .and_then(|r| r.get(old_doc))
                .copied()
                .ok_or_else(|| IdIndexError::CorruptSection {
                    reason: format!(
                        "pre-merged ID entry ({seg_idx}, {old_doc}) out of remap range"
                    ),
                })?;
            if doc_id == u32::MAX {
                return Err(IdIndexError::CorruptSection {
                    reason: format!(
                        "pre-merged ID entry ({seg_idx}, {old_doc}) mapped to deleted doc"
                    ),
                }
                .into());
            }
            Ok(IdEntry {
                doc_id,
                version: u64::from_le_bytes(meta[8..16].try_into().expect("8B")),
                seq_no: SeqNo::from_raw(i64::from_le_bytes(meta[16..24].try_into().expect("8B")))?,
                primary_term: PrimaryTerm::new(u64::from_le_bytes(
                    meta[24..32].try_into().expect("8B"),
                )),
            })
        } else {
            let mut meta = [0u8; 28];
            reader.read_exact(&mut meta).map_err(io_err)?;
            Ok(IdEntry {
                doc_id: u32::from_le_bytes(meta[0..4].try_into().expect("4B")),
                version: u64::from_le_bytes(meta[4..12].try_into().expect("8B")),
                seq_no: SeqNo::from_raw(i64::from_le_bytes(meta[12..20].try_into().expect("8B")))?,
                primary_term: PrimaryTerm::new(u64::from_le_bytes(
                    meta[20..28].try_into().expect("8B"),
                )),
            })
        }
    };

    let mut copy_buf = vec![0u8; SECTION_COPY_BUF_BYTES];
    let copy_file = |path: &Path, dst: &mut BufWriter<File>, buf: &mut [u8]| -> QuorixResult<u64> {
        let mut src = File::open(path).map_err(io_err)?;
        let mut total = 0u64;
        loop {
            let n = src.read(buf).map_err(io_err)?;
            if n == 0 {
                break;
            }
            dst.write_all(&buf[..n]).map_err(io_err)?;
            total = total.saturating_add(n as u64);
        }
        Ok(total)
    };

    // Fallback to v1 if raw `_id` bytes exceed u32 offset range of QIDIDX02.
    if id_bytes_len > u64::from(u32::MAX) {
        let offs_guard = TempFileGuard::new(temp_section_path(dir, ulid, "id_offs"));
        let bytes_guard = TempFileGuard::new(temp_section_path(dir, ulid, "id_bytes"));
        let entries_guard = TempFileGuard::new(temp_section_path(dir, ulid, "id_ents"));
        let mut offs_out = BufWriter::with_capacity(
            SECTION_COPY_BUF_BYTES,
            File::create(offs_guard.path()).map_err(io_err)?,
        );
        let mut bytes_out = BufWriter::with_capacity(
            SECTION_COPY_BUF_BYTES,
            File::create(bytes_guard.path()).map_err(io_err)?,
        );
        let mut entries_out = BufWriter::with_capacity(
            SECTION_COPY_BUF_BYTES,
            File::create(entries_guard.path()).map_err(io_err)?,
        );
        let mut src = BufReader::with_capacity(
            SECTION_COPY_BUF_BYTES,
            File::open(winners_path).map_err(io_err)?,
        );
        let mut id_buf = Vec::new();
        let mut off = 0u64;
        for _ in 0..count {
            let entry = read_winner(&mut src, &mut id_buf)?;
            let id_str =
                std::str::from_utf8(&id_buf).map_err(|_| IdIndexError::CorruptSection {
                    reason: "non-UTF8 _id in merge winners spill".to_owned(),
                })?;
            bloom.insert(id_str);
            offs_out.write_all(&off.to_le_bytes()).map_err(io_err)?;
            bytes_out.write_all(&id_buf).map_err(io_err)?;
            off = off.saturating_add(id_buf.len() as u64);
            entries_out
                .write_all(&entry.to_le_bytes())
                .map_err(io_err)?;
        }
        offs_out.write_all(&off.to_le_bytes()).map_err(io_err)?;
        offs_out.flush().map_err(io_err)?;
        bytes_out.flush().map_err(io_err)?;
        entries_out.flush().map_err(io_err)?;
        drop((offs_out, bytes_out, entries_out, src));

        let bloom_offset = ID_PRIMARY_INDEX_HEADER_LEN as u64;
        let id_offsets_offset = bloom_offset + bloom_bytes_len;
        let id_bytes_offset = id_offsets_offset + ((count as u64) + 1) * 8;
        let id_bytes_end = id_bytes_offset + off;
        let entries_offset = id_bytes_end.next_multiple_of(8);
        let pad_len = (entries_offset - id_bytes_end) as usize;
        let header = IdPrimaryIndexHeader {
            magic: ID_PRIMARY_INDEX_MAGIC,
            format_version: ID_PRIMARY_INDEX_FORMAT_VERSION,
            bloom_bits_per_key,
            flags: 0,
            entry_count: count as u32,
            bloom_block_count,
            reserved: 0,
            bloom_offset,
            id_offsets_offset,
            id_bytes_offset,
            id_bytes_len: off,
            entries_offset,
        };
        let mut out = BufWriter::with_capacity(
            SECTION_COPY_BUF_BYTES,
            File::create(out_guard.path()).map_err(io_err)?,
        );
        out.write_all(&header.to_le_bytes()).map_err(io_err)?;
        bloom.write_blocks_to(&mut out).map_err(io_err)?;
        drop(bloom);
        copy_file(offs_guard.path(), &mut out, &mut copy_buf)?;
        drop(offs_guard);
        copy_file(bytes_guard.path(), &mut out, &mut copy_buf)?;
        drop(bytes_guard);
        if pad_len > 0 {
            out.write_all(&vec![0u8; pad_len]).map_err(io_err)?;
        }
        let ents_len = copy_file(entries_guard.path(), &mut out, &mut copy_buf)?;
        drop(entries_guard);
        out.flush().map_err(io_err)?;
        return Ok(SectionFile::new(out_guard, entries_offset + ents_len, None));
    }

    let block_entries = ID_PRIMARY_INDEX_V2_BLOCK_ENTRIES;
    let block_count = count.div_ceil(block_entries);
    let block_count_u32 = u32::try_from(block_count).map_err(|_| IdIndexError::LayoutOverflow {
        reason: "block count exceeds u32::MAX",
    })?;
    let dir_bytes_len = (block_count as u64)
        .checked_mul(ID_PRIMARY_INDEX_V2_DIR_ENTRY_LEN as u64)
        .ok_or(IdIndexError::LayoutOverflow {
            reason: "block directory byte length overflowed u64",
        })?;

    let dir_guard = TempFileGuard::new(temp_section_path(dir, ulid, "id_dir"));
    let bytes_guard = TempFileGuard::new(temp_section_path(dir, ulid, "id_bytes"));
    let comp_guard = TempFileGuard::new(temp_section_path(dir, ulid, "id_comp"));
    let mut dir_out = BufWriter::with_capacity(
        SECTION_COPY_BUF_BYTES,
        File::create(dir_guard.path()).map_err(io_err)?,
    );
    let mut bytes_out = BufWriter::with_capacity(
        SECTION_COPY_BUF_BYTES,
        File::create(bytes_guard.path()).map_err(io_err)?,
    );
    let mut comp_out = BufWriter::with_capacity(
        SECTION_COPY_BUF_BYTES,
        File::create(comp_guard.path()).map_err(io_err)?,
    );

    let zstd_err = |err: std::io::Error| IdIndexError::CorruptSection {
        reason: format!("QIDIDX02 Zstd compression failed: {err}"),
    };
    let mut compressor =
        zstd::bulk::Compressor::new(ID_PRIMARY_INDEX_V2_ZSTD_LEVEL).map_err(zstd_err)?;
    compressor
        .set_parameter(zstd::zstd_safe::CParameter::ContentSizeFlag(false))
        .map_err(zstd_err)?;
    compressor
        .set_parameter(zstd::zstd_safe::CParameter::ChecksumFlag(false))
        .map_err(zstd_err)?;

    let mut src = BufReader::with_capacity(
        SECTION_COPY_BUF_BYTES,
        File::open(winners_path).map_err(io_err)?,
    );
    let mut id_buf = Vec::new();
    let mut raw_buf = Vec::new();
    let mut frame_buf = Vec::new();
    let mut cur_id_off: u32 = 0;
    let mut comp_written: u64 = 0;
    let mut entry_idx = 0usize;
    let mut max_doc_id = 0u32;
    let mut all_identity = true;
    let mut all_i16_delta = true;
    let mut dt_buckets: Vec<Option<(BufWriter<File>, TempFileGuard)>> = Vec::new();
    let mut dt_inline: Vec<(u32, u32)> = Vec::new();
    let use_dt_buckets = write_doc_table && count > 65_536;
    if write_doc_table && !use_dt_buckets {
        dt_inline.reserve(count);
    }

    for chunk_start in (0..count).step_by(block_entries) {
        let chunk_len = (chunk_start + block_entries).min(count) - chunk_start;
        let first_id_off = cur_id_off;
        let mut first_id_len: u32 = 0;
        raw_buf.clear();
        let mut prev_doc_id = 0i64;
        let mut prev_version = 0u64;
        let mut prev_seq_no = 0i64;
        let mut prev_term = 0u64;

        for i in 0..chunk_len {
            let entry = read_winner(&mut src, &mut id_buf)?;
            if write_doc_table {
                update_doc_table_stats(
                    entry_idx,
                    entry.doc_id,
                    &mut max_doc_id,
                    &mut all_identity,
                    &mut all_i16_delta,
                );
                if use_dt_buckets {
                    let b = entry.doc_id as usize / DOC_TABLE_PASS_DOCS;
                    if dt_buckets.len() <= b {
                        dt_buckets.resize_with(b + 1, || None);
                    }
                    let (bw, _) = match &mut dt_buckets[b] {
                        Some(pair) => pair,
                        slot @ None => {
                            let g = TempFileGuard::new(temp_section_path(
                                dir,
                                ulid,
                                &format!("id_dt_{b}"),
                            ));
                            let f = File::create(g.path()).map_err(io_err)?;
                            slot.insert((BufWriter::with_capacity(64 * 1024, f), g))
                        }
                    };
                    let mut pair = [0u8; 8];
                    pair[0..4].copy_from_slice(&entry.doc_id.to_le_bytes());
                    pair[4..8].copy_from_slice(&(entry_idx as u32).to_le_bytes());
                    bw.write_all(&pair).map_err(io_err)?;
                } else {
                    dt_inline.push((entry.doc_id, entry_idx as u32));
                }
            }
            entry_idx += 1;
            let id_str =
                std::str::from_utf8(&id_buf).map_err(|_| IdIndexError::CorruptSection {
                    reason: "non-UTF8 _id in merge winners spill".to_owned(),
                })?;
            bloom.insert(id_str);
            bytes_out.write_all(&id_buf).map_err(io_err)?;
            let id_len_u32 =
                u32::try_from(id_buf.len()).map_err(|_| IdIndexError::LayoutOverflow {
                    reason: "_id length exceeds u32::MAX",
                })?;
            if i == 0 {
                first_id_len = id_len_u32;
            }
            cur_id_off =
                cur_id_off
                    .checked_add(id_len_u32)
                    .ok_or(IdIndexError::LayoutOverflow {
                        reason: "_id byte offset exceeds u32::MAX",
                    })?;
            encode_varint_u32(id_len_u32, &mut raw_buf);
            let doc_id_i64 = i64::from(entry.doc_id);
            let ver = entry.version;
            let seq = entry.seq_no.as_i64();
            let term = entry.primary_term.as_u64();
            if i == 0 {
                encode_varint_u32(entry.doc_id, &mut raw_buf);
                encode_varint_u64(ver, &mut raw_buf);
                encode_varint_u64(seq as u64, &mut raw_buf);
                encode_varint_u64(term, &mut raw_buf);
            } else {
                encode_varint_u64(zigzag_encode_i64(doc_id_i64 - prev_doc_id), &mut raw_buf);
                encode_varint_u64(
                    zigzag_encode_i64(ver.wrapping_sub(prev_version) as i64),
                    &mut raw_buf,
                );
                encode_varint_u64(
                    zigzag_encode_i64(seq.wrapping_sub(prev_seq_no)),
                    &mut raw_buf,
                );
                encode_varint_u64(
                    zigzag_encode_i64(term.wrapping_sub(prev_term) as i64),
                    &mut raw_buf,
                );
            }
            prev_doc_id = doc_id_i64;
            prev_version = ver;
            prev_seq_no = seq;
            prev_term = term;
        }

        let raw_len = u32::try_from(raw_buf.len()).map_err(|_| IdIndexError::LayoutOverflow {
            reason: "compressed block raw length exceeds u32::MAX",
        })?;
        frame_buf.clear();
        frame_buf.reserve(zstd::zstd_safe::compress_bound(raw_buf.len()));
        compressor
            .compress_to_buffer(&raw_buf, &mut frame_buf)
            .map_err(zstd_err)?;
        let compressed: &[u8] = if frame_buf.len() as u64 * 10 > u64::from(raw_len) * 9 {
            &raw_buf
        } else {
            &frame_buf
        };
        let comp_off = u32::try_from(comp_written).map_err(|_| IdIndexError::LayoutOverflow {
            reason: "compressed payload exceeds u32::MAX",
        })?;
        let comp_len =
            u32::try_from(compressed.len()).map_err(|_| IdIndexError::LayoutOverflow {
                reason: "compressed block length exceeds u32::MAX",
            })?;
        comp_out.write_all(compressed).map_err(io_err)?;
        comp_written = comp_written.saturating_add(compressed.len() as u64);
        for field in [first_id_off, first_id_len, comp_off, comp_len, raw_len] {
            dir_out.write_all(&field.to_le_bytes()).map_err(io_err)?;
        }
    }
    dir_out.flush().map_err(io_err)?;
    bytes_out.flush().map_err(io_err)?;
    comp_out.flush().map_err(io_err)?;
    drop((dir_out, bytes_out, comp_out, src));
    let dt_bucket_guards: Vec<Option<TempFileGuard>> = dt_buckets
        .into_iter()
        .map(|opt| {
            opt.map(|(mut bw, guard)| {
                bw.flush().map_err(io_err)?;
                drop(bw);
                Ok::<TempFileGuard, QuorixError>(guard)
            })
            .transpose()
        })
        .collect::<QuorixResult<_>>()?;

    let bloom_offset = ID_PRIMARY_INDEX_HEADER_LEN as u64;
    let dir_offset =
        bloom_offset
            .checked_add(bloom_bytes_len)
            .ok_or(IdIndexError::LayoutOverflow {
                reason: "dir_offset overflow",
            })?;
    let id_bytes_offset =
        dir_offset
            .checked_add(dir_bytes_len)
            .ok_or(IdIndexError::LayoutOverflow {
                reason: "id_bytes_offset overflow",
            })?;
    let id_bytes_end =
        id_bytes_offset
            .checked_add(id_bytes_len)
            .ok_or(IdIndexError::LayoutOverflow {
                reason: "id_bytes_end overflow",
            })?;
    let entries_offset =
        id_bytes_end
            .checked_next_multiple_of(8)
            .ok_or(IdIndexError::LayoutOverflow {
                reason: "entries_offset alignment overflow",
            })?;
    let comp_end =
        entries_offset
            .checked_add(comp_written)
            .ok_or(IdIndexError::LayoutOverflow {
                reason: "section compressed blocks overflow",
            })?;
    let doc_table_meta = if write_doc_table {
        let doc_count = max_doc_id
            .checked_add(1)
            .ok_or(IdIndexError::LayoutOverflow {
                reason: "doc_table doc_count overflow",
            })?;
        let mode = classify_doc_table_mode(count, doc_count, all_identity, all_i16_delta);
        let dt_offset =
            comp_end
                .checked_next_multiple_of(8)
                .ok_or(IdIndexError::LayoutOverflow {
                    reason: "doc_table offset alignment overflow",
                })?;
        let payload_len =
            doc_table_payload_len(doc_count, mode).ok_or(IdIndexError::LayoutOverflow {
                reason: "doc_table byte length overflow",
            })?;
        let end = dt_offset
            .checked_add(payload_len)
            .and_then(|v| v.checked_add(ID_PRIMARY_INDEX_V2_DOC_TABLE_TRAILER_LEN as u64))
            .ok_or(IdIndexError::LayoutOverflow {
                reason: "doc_table total byte length overflow",
            })?;
        Some((doc_count, mode, dt_offset, end))
    } else {
        None
    };
    let total_len = doc_table_meta.map_or(comp_end, |(_, _, _, end)| end);

    let header = IdPrimaryIndexHeader {
        magic: ID_PRIMARY_INDEX_V2_MAGIC,
        format_version: if write_doc_table {
            ID_PRIMARY_INDEX_V2_DOC_TABLE_FORMAT_VERSION
        } else {
            ID_PRIMARY_INDEX_V2_SIZED_FORMAT_VERSION
        },
        bloom_bits_per_key,
        flags: block_entries.trailing_zeros() as u8,
        entry_count: count as u32,
        bloom_block_count,
        reserved: block_count_u32,
        bloom_offset,
        id_offsets_offset: dir_offset,
        id_bytes_offset,
        id_bytes_len,
        entries_offset,
    };
    let mut out = BufWriter::with_capacity(
        SECTION_COPY_BUF_BYTES,
        File::create(out_guard.path()).map_err(io_err)?,
    );
    out.write_all(&header.to_le_bytes()).map_err(io_err)?;
    bloom.write_blocks_to(&mut out).map_err(io_err)?;
    drop(bloom);
    copy_file(dir_guard.path(), &mut out, &mut copy_buf)?;
    drop(dir_guard);
    copy_file(bytes_guard.path(), &mut out, &mut copy_buf)?;
    drop(bytes_guard);
    let pad_len = (entries_offset - id_bytes_end) as usize;
    if pad_len > 0 {
        out.write_all(&vec![0u8; pad_len]).map_err(io_err)?;
    }
    let copied_comp = copy_file(comp_guard.path(), &mut out, &mut copy_buf)?;
    drop(comp_guard);
    if copied_comp != comp_written {
        return Err(QuorixError::Io {
            reason: format!(
                "id index compressed spill changed size: expected {comp_written}, read {copied_comp}"
            ),
            caused_by: None,
        });
    }
    if let Some((doc_count, mode, dt_offset, _)) = doc_table_meta {
        let dt_pad = (dt_offset - comp_end) as usize;
        if dt_pad > 0 {
            out.write_all(&vec![0u8; dt_pad]).map_err(io_err)?;
        }
        let doc_count_usize = doc_count as usize;
        let pass_cap = doc_count_usize.min(DOC_TABLE_PASS_DOCS);
        let mut emit_buf = Vec::new();
        let mut read_bucket_pairs =
            |b: usize, f: &mut dyn FnMut(usize, usize)| -> QuorixResult<()> {
                if !use_dt_buckets {
                    let base = b * DOC_TABLE_PASS_DOCS;
                    let end = (base + DOC_TABLE_PASS_DOCS).min(doc_count_usize);
                    for &(d, idx) in &dt_inline {
                        let d_us = d as usize;
                        if d_us >= base && d_us < end {
                            f(d_us - base, idx as usize);
                        }
                    }
                    return Ok(());
                }
                let Some(Some(guard)) = dt_bucket_guards.get(b) else {
                    return Ok(());
                };
                let base = b * DOC_TABLE_PASS_DOCS;
                let mut reader = BufReader::with_capacity(
                    SECTION_COPY_BUF_BYTES,
                    File::open(guard.path()).map_err(io_err)?,
                );
                loop {
                    let n = reader.read(&mut copy_buf).map_err(io_err)?;
                    if n == 0 {
                        break;
                    }
                    let mut filled = n;
                    let rem = filled % 8;
                    if rem != 0 {
                        let need = 8 - rem;
                        reader
                            .read_exact(&mut copy_buf[filled..filled + need])
                            .map_err(io_err)?;
                        filled += need;
                    }
                    for rec in copy_buf[..filled].as_chunks::<8>().0 {
                        let d = u32::from_le_bytes(rec[0..4].try_into().expect("4B")) as usize;
                        let idx = u32::from_le_bytes(rec[4..8].try_into().expect("4B")) as usize;
                        f(d - base, idx);
                    }
                }
                Ok(())
            };
        match mode {
            DOC_TABLE_MODE_IDENTITY => {}
            DOC_TABLE_MODE_DELTA_I16 => {
                let mut deltas = vec![DOC_TABLE_ABSENT_I16; pass_cap];
                emit_buf.reserve(pass_cap * 2);
                for (b, base) in (0..doc_count_usize)
                    .step_by(DOC_TABLE_PASS_DOCS)
                    .enumerate()
                {
                    let window_len = (base + DOC_TABLE_PASS_DOCS).min(doc_count_usize) - base;
                    deltas[..window_len].fill(DOC_TABLE_ABSENT_I16);
                    read_bucket_pairs(b, &mut |local_d, idx| {
                        let d = base + local_d;
                        deltas[local_d] = ((idx as i64) - (d as i64)) as i16;
                    })?;
                    emit_buf.clear();
                    for &delta in &deltas[..window_len] {
                        emit_buf.extend_from_slice(&delta.to_le_bytes());
                    }
                    out.write_all(&emit_buf).map_err(io_err)?;
                }
            }
            DOC_TABLE_MODE_U32 => {
                let mut slots = vec![DOC_TABLE_ABSENT_U32; pass_cap];
                emit_buf.reserve(pass_cap * 4);
                for (b, base) in (0..doc_count_usize)
                    .step_by(DOC_TABLE_PASS_DOCS)
                    .enumerate()
                {
                    let window_len = (base + DOC_TABLE_PASS_DOCS).min(doc_count_usize) - base;
                    slots[..window_len].fill(DOC_TABLE_ABSENT_U32);
                    read_bucket_pairs(b, &mut |local_d, idx| {
                        slots[local_d] = idx as u32;
                    })?;
                    emit_buf.clear();
                    for &slot in &slots[..window_len] {
                        emit_buf.extend_from_slice(&slot.to_le_bytes());
                    }
                    out.write_all(&emit_buf).map_err(io_err)?;
                }
            }
            _ => unreachable!("classified doc table mode"),
        }
        drop(dt_bucket_guards);
        drop(dt_inline);
        out.write_all(&dt_offset.to_le_bytes()).map_err(io_err)?;
        out.write_all(&doc_count.to_le_bytes()).map_err(io_err)?;
        out.write_all(&mode.to_le_bytes()).map_err(io_err)?;
    }
    out.flush().map_err(io_err)?;
    Ok(SectionFile::new(out_guard, total_len, None))
}

fn encode_sorted_v1<S: SortedIdSource + ?Sized>(
    src: &S,
    bloom_bits_per_key: u8,
) -> Result<Vec<u8>, IdIndexError> {
    let count = src.count();
    let entry_count = u32::try_from(count).map_err(|_| IdIndexError::LayoutOverflow {
        reason: "entry count exceeds u32::MAX",
    })?;

    let mut id_bytes_len = 0u64;
    let mut prev_id: Option<&str> = None;
    for idx in 0..count {
        let id = src.id(idx);
        if let Some(prev) = prev_id
            && prev.as_bytes() == id.as_bytes()
        {
            return Err(IdIndexError::DuplicateId { id: id.to_owned() });
        }
        prev_id = Some(id);
        id_bytes_len =
            id_bytes_len
                .checked_add(id.len() as u64)
                .ok_or(IdIndexError::LayoutOverflow {
                    reason: "total _id byte length overflowed u64",
                })?;
    }

    let mut bloom = SplitBlockBloomBuilder::try_with_expected_keys(count, bloom_bits_per_key)?;
    for idx in 0..count {
        bloom.insert(src.id(idx));
    }
    let bloom_block_count =
        u32::try_from(bloom.block_count()).map_err(|_| IdIndexError::LayoutOverflow {
            reason: "Bloom block count exceeds u32::MAX",
        })?;
    let bloom_bytes_len = u64::from(bloom_block_count)
        .checked_mul(BLOOM_BLOCK_BYTES as u64)
        .ok_or(IdIndexError::LayoutOverflow {
            reason: "Bloom byte length overflowed u64",
        })?;

    let bloom_offset = ID_PRIMARY_INDEX_HEADER_LEN as u64;
    let id_offsets_offset =
        bloom_offset
            .checked_add(bloom_bytes_len)
            .ok_or(IdIndexError::LayoutOverflow {
                reason: "id_offsets_offset overflow",
            })?;
    let offsets_bytes_len = if entry_count == 0 {
        0u64
    } else {
        (u64::from(entry_count) + 1)
            .checked_mul(8)
            .ok_or(IdIndexError::LayoutOverflow {
                reason: "offset table byte length overflow",
            })?
    };
    let id_bytes_offset =
        id_offsets_offset
            .checked_add(offsets_bytes_len)
            .ok_or(IdIndexError::LayoutOverflow {
                reason: "id_bytes_offset overflow",
            })?;
    let id_bytes_end =
        id_bytes_offset
            .checked_add(id_bytes_len)
            .ok_or(IdIndexError::LayoutOverflow {
                reason: "id_bytes_end overflow",
            })?;
    let entries_offset =
        id_bytes_end
            .checked_next_multiple_of(8)
            .ok_or(IdIndexError::LayoutOverflow {
                reason: "entries_offset alignment overflow",
            })?;
    let entries_bytes_len = u64::from(entry_count)
        .checked_mul(ID_ENTRY_WIRE_LEN as u64)
        .ok_or(IdIndexError::LayoutOverflow {
            reason: "entries byte length overflow",
        })?;
    let total_len =
        entries_offset
            .checked_add(entries_bytes_len)
            .ok_or(IdIndexError::LayoutOverflow {
                reason: "section total byte length overflow",
            })?;
    let total_len_usize = usize::try_from(total_len).map_err(|_| IdIndexError::LayoutOverflow {
        reason: "section total byte length exceeds usize",
    })?;

    let header = IdPrimaryIndexHeader {
        magic: ID_PRIMARY_INDEX_MAGIC,
        format_version: ID_PRIMARY_INDEX_FORMAT_VERSION,
        bloom_bits_per_key,
        flags: 0,
        entry_count,
        bloom_block_count,
        reserved: 0,
        bloom_offset,
        id_offsets_offset,
        id_bytes_offset,
        id_bytes_len,
        entries_offset,
    };

    let mut out = Vec::with_capacity(total_len_usize);
    out.extend_from_slice(&header.to_le_bytes());
    bloom.encode_blocks_into(&mut out);
    debug_assert_eq!(out.len() as u64, id_offsets_offset);

    if entry_count > 0 {
        let mut cursor = 0u64;
        out.extend_from_slice(&cursor.to_le_bytes());
        for idx in 0..count {
            cursor += src.id(idx).len() as u64;
            out.extend_from_slice(&cursor.to_le_bytes());
        }
        debug_assert_eq!(cursor, id_bytes_len);
    }
    debug_assert_eq!(out.len() as u64, id_bytes_offset);

    for idx in 0..count {
        out.extend_from_slice(src.id(idx).as_bytes());
    }
    debug_assert_eq!(out.len() as u64, id_bytes_end);

    let pad_len = (entries_offset - id_bytes_end) as usize;
    out.resize(out.len() + pad_len, 0u8);
    debug_assert_eq!(out.len() as u64, entries_offset);

    for idx in 0..count {
        out.extend_from_slice(&src.entry(idx).to_le_bytes());
    }
    debug_assert_eq!(out.len(), total_len_usize);

    Ok(out)
}

/// Decompressed blocks larger than this are not kept in the per-thread scratch buffer.
const V2_SCRATCH_MAX_RETAINED: usize = 1 << 20;

/// Reused per-thread zstd context and output buffer for point lookups into `QIDIDX02` blocks.
struct V2BlockScratch {
    ctx: zstd::zstd_safe::DCtx<'static>,
    raw: Vec<u8>,
}

/// Maximum number of decoded `QIDIDX02` v4 `_id` span blocks cached per thread (16 × ~2 KiB).
const V2_DOC_SPAN_CACHE_SLOTS: usize = 16;

/// Largest block entry count retained in the per-thread span cache.
const V2_DOC_SPAN_CACHE_MAX_ENTRIES: usize = 1024;

struct V2DocSpanCacheSlot {
    ulid: SegmentUlid,
    block_idx: usize,
    last_used: u64,
    spans: Vec<(u32, u32)>,
}

struct V2DocSpanCache {
    clock: u64,
    slots: Vec<V2DocSpanCacheSlot>,
}

impl V2DocSpanCache {
    fn new() -> Self {
        Self {
            clock: 0,
            slots: Vec::with_capacity(V2_DOC_SPAN_CACHE_SLOTS),
        }
    }

    fn lookup(
        &mut self,
        ulid: SegmentUlid,
        block_idx: usize,
        local_idx: usize,
    ) -> Option<(u32, u32)> {
        let slot = self
            .slots
            .iter_mut()
            .find(|s| s.ulid == ulid && s.block_idx == block_idx)?;
        self.clock = self.clock.wrapping_add(1);
        slot.last_used = self.clock;
        slot.spans.get(local_idx).copied()
    }

    fn insert(&mut self, ulid: SegmentUlid, block_idx: usize, spans: Vec<(u32, u32)>) {
        self.clock = self.clock.wrapping_add(1);
        if self.slots.len() < V2_DOC_SPAN_CACHE_SLOTS {
            self.slots.push(V2DocSpanCacheSlot {
                ulid,
                block_idx,
                last_used: self.clock,
                spans,
            });
            return;
        }
        let victim = self
            .slots
            .iter()
            .enumerate()
            .min_by_key(|(_, s)| s.last_used)
            .map_or(0, |(idx, _)| idx);
        self.slots[victim] = V2DocSpanCacheSlot {
            ulid,
            block_idx,
            last_used: self.clock,
            spans,
        };
    }
}

thread_local! {
    static V2_BLOCK_SCRATCH: std::cell::RefCell<V2BlockScratch> =
        std::cell::RefCell::new(V2BlockScratch {
            ctx: zstd::zstd_safe::DCtx::create(),
            raw: Vec::new(),
        });
    static V2_DOC_SPAN_CACHE: std::cell::RefCell<V2DocSpanCache> =
        std::cell::RefCell::new(V2DocSpanCache::new());
    #[cfg(test)]
    static V2_DOC_BLOCK_DECODES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Zero-copy view of the `QIDIDX02` v4 inline `doc_id -> entry_idx` table.
#[derive(Debug, Clone, Copy)]
struct DocTableView<'a> {
    bytes: &'a [u8],
    doc_count: u32,
    mode: u32,
}

impl DocTableView<'_> {
    #[inline]
    fn entry_index(&self, doc_id: u32, entry_count: u32) -> Option<u32> {
        if doc_id >= self.doc_count {
            return None;
        }
        match self.mode {
            DOC_TABLE_MODE_IDENTITY => (doc_id < entry_count).then_some(doc_id),
            DOC_TABLE_MODE_DELTA_I16 => {
                let start = (doc_id as usize).checked_mul(2)?;
                let pair = self.bytes.get(start..start + 2)?;
                let delta = i16::from_le_bytes([pair[0], pair[1]]);
                if delta == DOC_TABLE_ABSENT_I16 {
                    return None;
                }
                let idx = i64::from(doc_id) + i64::from(delta);
                u32::try_from(idx).ok().filter(|&i| i < entry_count)
            }
            DOC_TABLE_MODE_U32 => {
                let start = (doc_id as usize).checked_mul(4)?;
                let quad = self.bytes.get(start..start + 4)?;
                let idx = u32::from_le_bytes([quad[0], quad[1], quad[2], quad[3]]);
                (idx != DOC_TABLE_ABSENT_U32 && idx < entry_count).then_some(idx)
            }
            _ => None,
        }
    }
}

#[inline]
fn read_v2_u32(raw: &[u8], pos: &mut usize, what: &str) -> Result<u32, IdIndexError> {
    if let Some(&b) = raw.get(*pos)
        && b < 0x80
    {
        *pos += 1;
        return Ok(u32::from(b));
    }
    let (v, used) = decode_varint_u32(raw.get(*pos..).unwrap_or(&[])).map_err(|err| {
        IdIndexError::CorruptSection {
            reason: format!("QIDIDX02 {what} varint decode error: {err}"),
        }
    })?;
    *pos += used;
    Ok(v)
}

#[inline]
fn read_v2_u64(raw: &[u8], pos: &mut usize, what: &str) -> Result<u64, IdIndexError> {
    if let Some(&b) = raw.get(*pos)
        && b < 0x80
    {
        *pos += 1;
        return Ok(u64::from(b));
    }
    let (v, used) = decode_varint_u64(raw.get(*pos..).unwrap_or(&[])).map_err(|err| {
        IdIndexError::CorruptSection {
            reason: format!("QIDIDX02 {what} varint decode error: {err}"),
        }
    })?;
    *pos += used;
    Ok(v)
}

/// Zero-copy reader over a Section 10 `ID_PRIMARY_INDEX` byte slice (`QIDIDX01` or `QIDIDX02`).
#[derive(Debug, Clone, Copy)]
pub struct IdPrimaryIndexReader<'a> {
    header: IdPrimaryIndexHeader,
    bloom: SplitBlockBloomView<'a>,
    /// In v1: `(entry_count + 1) × u64` offset table.
    /// In v2: `block_count × 20B` directory table.
    id_offsets: &'a [u8],
    id_bytes: &'a [u8],
    /// In v1: `entry_count × 32B` `IdEntry` records.
    /// In v2/v3/v4: Zstd or raw entry/length blocks (doc table excluded on v4).
    entries: &'a [u8],
    /// Inline `doc_id -> entry_idx` table present only on `QIDIDX02` format version 4.
    doc_table: Option<DocTableView<'a>>,
    is_v2: bool,
}

impl<'a> IdPrimaryIndexReader<'a> {
    /// Opens and validates a Section 10 byte slice in O(1) time without copying or allocating.
    pub fn open(bytes: &'a [u8]) -> Result<Self, IdIndexError> {
        let header_arr: &[u8; ID_PRIMARY_INDEX_HEADER_LEN] = bytes
            .get(..ID_PRIMARY_INDEX_HEADER_LEN)
            .and_then(|s| s.try_into().ok())
            .ok_or_else(|| IdIndexError::CorruptSection {
                reason: format!(
                    "section length ({}) smaller than header ({ID_PRIMARY_INDEX_HEADER_LEN})",
                    bytes.len()
                ),
            })?;
        let header = IdPrimaryIndexHeader::decode(header_arr)?;
        let is_v2 = header.magic == ID_PRIMARY_INDEX_V2_MAGIC;

        let expected_blocks = expected_bloom_blocks(header.entry_count, header.bloom_bits_per_key)?;
        if header.bloom_block_count != expected_blocks {
            return Err(IdIndexError::CorruptSection {
                reason: format!(
                    "bloom_block_count ({}) does not match expected ({expected_blocks})",
                    header.bloom_block_count
                ),
            });
        }

        let expected_bloom_offset = ID_PRIMARY_INDEX_HEADER_LEN as u64;
        if header.bloom_offset != expected_bloom_offset {
            return Err(IdIndexError::CorruptSection {
                reason: format!(
                    "bloom_offset ({}) must equal {expected_bloom_offset}",
                    header.bloom_offset
                ),
            });
        }

        let bloom_bytes_len = u64::from(header.bloom_block_count)
            .checked_mul(BLOOM_BLOCK_BYTES as u64)
            .ok_or_else(|| IdIndexError::CorruptSection {
                reason: "bloom byte length overflow".to_owned(),
            })?;
        let expected_offsets_offset = header
            .bloom_offset
            .checked_add(bloom_bytes_len)
            .ok_or_else(|| IdIndexError::CorruptSection {
                reason: "id_offsets_offset overflow".to_owned(),
            })?;
        if header.id_offsets_offset != expected_offsets_offset {
            return Err(IdIndexError::CorruptSection {
                reason: format!(
                    "id_offsets_offset ({}) must equal {expected_offsets_offset}",
                    header.id_offsets_offset
                ),
            });
        }

        if is_v2 {
            let expected_block_count =
                (header.entry_count as usize).div_ceil(header.v2_block_entries()) as u32;
            if header.reserved != expected_block_count {
                return Err(IdIndexError::CorruptSection {
                    reason: format!(
                        "QIDIDX02 block_count ({}) does not match expected ({expected_block_count})",
                        header.reserved
                    ),
                });
            }
            let dir_bytes_len = u64::from(header.reserved)
                .checked_mul(ID_PRIMARY_INDEX_V2_DIR_ENTRY_LEN as u64)
                .ok_or_else(|| IdIndexError::CorruptSection {
                    reason: "QIDIDX02 dir length overflow".to_owned(),
                })?;
            let expected_id_bytes_offset = header
                .id_offsets_offset
                .checked_add(dir_bytes_len)
                .ok_or_else(|| IdIndexError::CorruptSection {
                    reason: "id_bytes_offset overflow".to_owned(),
                })?;
            if header.id_bytes_offset != expected_id_bytes_offset {
                return Err(IdIndexError::CorruptSection {
                    reason: format!(
                        "id_bytes_offset ({}) must equal {expected_id_bytes_offset}",
                        header.id_bytes_offset
                    ),
                });
            }
            let id_bytes_end = header
                .id_bytes_offset
                .checked_add(header.id_bytes_len)
                .ok_or_else(|| IdIndexError::CorruptSection {
                    reason: "id_bytes_end overflow".to_owned(),
                })?;
            let expected_entries_offset =
                id_bytes_end.checked_next_multiple_of(8).ok_or_else(|| {
                    IdIndexError::CorruptSection {
                        reason: "entries_offset alignment overflow".to_owned(),
                    }
                })?;
            if header.entries_offset != expected_entries_offset {
                return Err(IdIndexError::CorruptSection {
                    reason: format!(
                        "entries_offset ({}) must equal {expected_entries_offset}",
                        header.entries_offset
                    ),
                });
            }
            if expected_entries_offset > bytes.len() as u64 {
                return Err(IdIndexError::CorruptSection {
                    reason: format!(
                        "QIDIDX02 section truncated: entries_offset ({expected_entries_offset}) > len ({})",
                        bytes.len()
                    ),
                });
            }
            let bloom_start = header.bloom_offset as usize;
            let dir_start = header.id_offsets_offset as usize;
            let id_bytes_start = header.id_bytes_offset as usize;
            let id_bytes_end_usize = id_bytes_end as usize;
            let entries_start = header.entries_offset as usize;
            if bytes[id_bytes_end_usize..entries_start]
                .iter()
                .any(|&b| b != 0)
            {
                return Err(IdIndexError::CorruptSection {
                    reason: "non-zero alignment padding between _id bytes and compressed blocks"
                        .to_owned(),
                });
            }
            let bloom = SplitBlockBloomView::from_bytes(
                &bytes[bloom_start..dir_start],
                header.bloom_bits_per_key,
            )?;
            let (entries, doc_table) = if header.v2_has_doc_table() {
                let min_len = entries_start
                    .checked_add(ID_PRIMARY_INDEX_V2_DOC_TABLE_TRAILER_LEN)
                    .ok_or_else(|| IdIndexError::CorruptSection {
                        reason: "QIDIDX02 v4 trailer length overflow".to_owned(),
                    })?;
                if bytes.len() < min_len {
                    return Err(IdIndexError::CorruptSection {
                        reason: format!(
                            "QIDIDX02 v4 section truncated: len ({}) < min ({min_len})",
                            bytes.len()
                        ),
                    });
                }
                let trailer_start = bytes.len() - ID_PRIMARY_INDEX_V2_DOC_TABLE_TRAILER_LEN;
                let tr = &bytes[trailer_start..];
                let dt_offset =
                    u64::from_le_bytes(tr[0..8].try_into().expect("exact 8-byte trailer offset"));
                let doc_count =
                    u32::from_le_bytes(tr[8..12].try_into().expect("exact 4-byte doc count"));
                let mode =
                    u32::from_le_bytes(tr[12..16].try_into().expect("exact 4-byte doc table mode"));
                if dt_offset < expected_entries_offset || !dt_offset.is_multiple_of(8) {
                    return Err(IdIndexError::CorruptSection {
                        reason: format!(
                            "QIDIDX02 v4 invalid doc_table_offset {dt_offset} (entries_offset={expected_entries_offset})"
                        ),
                    });
                }
                let payload_len = doc_table_payload_len(doc_count, mode).ok_or_else(|| {
                    IdIndexError::CorruptSection {
                        reason: format!("QIDIDX02 v4 unknown doc_table mode {mode}"),
                    }
                })?;
                if mode == DOC_TABLE_MODE_IDENTITY && doc_count != header.entry_count {
                    return Err(IdIndexError::CorruptSection {
                        reason: format!(
                            "QIDIDX02 v4 identity doc_count ({doc_count}) != entry_count ({})",
                            header.entry_count
                        ),
                    });
                }
                let expected_trailer_start =
                    dt_offset.checked_add(payload_len).ok_or_else(|| {
                        IdIndexError::CorruptSection {
                            reason: "QIDIDX02 v4 doc_table end overflow".to_owned(),
                        }
                    })?;
                if expected_trailer_start != trailer_start as u64 {
                    return Err(IdIndexError::CorruptSection {
                        reason: format!(
                            "QIDIDX02 v4 doc_table length mismatch: expected trailer at {expected_trailer_start}, found {trailer_start}"
                        ),
                    });
                }
                let dt_start = dt_offset as usize;
                (
                    &bytes[entries_start..dt_start],
                    Some(DocTableView {
                        bytes: &bytes[dt_start..trailer_start],
                        doc_count,
                        mode,
                    }),
                )
            } else {
                (&bytes[entries_start..], None)
            };
            return Ok(Self {
                header,
                bloom,
                id_offsets: &bytes[dir_start..id_bytes_start],
                id_bytes: &bytes[id_bytes_start..id_bytes_end_usize],
                entries,
                doc_table,
                is_v2: true,
            });
        }

        let offsets_bytes_len = if header.entry_count == 0 {
            0u64
        } else {
            (u64::from(header.entry_count) + 1)
                .checked_mul(8)
                .ok_or_else(|| IdIndexError::CorruptSection {
                    reason: "offsets table length overflow".to_owned(),
                })?
        };
        let expected_id_bytes_offset = header
            .id_offsets_offset
            .checked_add(offsets_bytes_len)
            .ok_or_else(|| IdIndexError::CorruptSection {
                reason: "id_bytes_offset overflow".to_owned(),
            })?;
        if header.id_bytes_offset != expected_id_bytes_offset {
            return Err(IdIndexError::CorruptSection {
                reason: format!(
                    "id_bytes_offset ({}) must equal {expected_id_bytes_offset}",
                    header.id_bytes_offset
                ),
            });
        }

        let id_bytes_end = header
            .id_bytes_offset
            .checked_add(header.id_bytes_len)
            .ok_or_else(|| IdIndexError::CorruptSection {
                reason: "id_bytes_end overflow".to_owned(),
            })?;
        let expected_entries_offset =
            id_bytes_end.checked_next_multiple_of(8).ok_or_else(|| {
                IdIndexError::CorruptSection {
                    reason: "entries_offset alignment overflow".to_owned(),
                }
            })?;
        if header.entries_offset != expected_entries_offset {
            return Err(IdIndexError::CorruptSection {
                reason: format!(
                    "entries_offset ({}) must equal {expected_entries_offset}",
                    header.entries_offset
                ),
            });
        }

        let entries_bytes_len = u64::from(header.entry_count)
            .checked_mul(ID_ENTRY_WIRE_LEN as u64)
            .ok_or_else(|| IdIndexError::CorruptSection {
                reason: "entries byte length overflow".to_owned(),
            })?;
        let expected_total_len = header
            .entries_offset
            .checked_add(entries_bytes_len)
            .ok_or_else(|| IdIndexError::CorruptSection {
                reason: "total section length overflow".to_owned(),
            })?;
        if expected_total_len != bytes.len() as u64 {
            return Err(IdIndexError::CorruptSection {
                reason: format!(
                    "section length mismatch: header expects {expected_total_len} bytes, got {}",
                    bytes.len()
                ),
            });
        }

        if header.entry_count == 0 && header.id_bytes_len != 0 {
            return Err(IdIndexError::CorruptSection {
                reason: "empty section must have id_bytes_len == 0".to_owned(),
            });
        }

        let bloom_start = header.bloom_offset as usize;
        let offsets_start = header.id_offsets_offset as usize;
        let id_bytes_start = header.id_bytes_offset as usize;
        let id_bytes_end_usize = id_bytes_end as usize;
        let entries_start = header.entries_offset as usize;

        if bytes[id_bytes_end_usize..entries_start]
            .iter()
            .any(|&b| b != 0)
        {
            return Err(IdIndexError::CorruptSection {
                reason: "non-zero alignment padding between _id bytes and entries table".to_owned(),
            });
        }

        let bloom = SplitBlockBloomView::from_bytes(
            &bytes[bloom_start..offsets_start],
            header.bloom_bits_per_key,
        )?;
        let id_offsets = &bytes[offsets_start..id_bytes_start];
        let id_bytes = &bytes[id_bytes_start..id_bytes_end_usize];
        let entries = &bytes[entries_start..];

        let reader = Self {
            header,
            bloom,
            id_offsets,
            id_bytes,
            entries,
            doc_table: None,
            is_v2: false,
        };

        if header.entry_count > 0 {
            let first = reader.read_offset(0)?;
            let last = reader.read_offset(header.entry_count as usize)?;
            if first != 0 || last != header.id_bytes_len {
                return Err(IdIndexError::CorruptSection {
                    reason: format!(
                        "invalid boundary _id offsets (first={first}, last={last}, id_bytes_len={})",
                        header.id_bytes_len
                    ),
                });
            }
        }

        Ok(reader)
    }

    /// Opens Section 10 directly from a [`QsegReader`] without copying.
    pub fn from_qseg(reader: &'a QsegReader) -> Result<Self, IdIndexError> {
        let bytes = reader
            .section_bytes(SectionKind::IdPrimaryIndex)
            .ok_or(IdIndexError::SectionMissing)?;
        Self::open(bytes)
    }

    /// Returns the validated 64-byte section header.
    #[inline]
    #[must_use]
    pub const fn header(&self) -> &IdPrimaryIndexHeader {
        &self.header
    }

    /// Returns the number of indexed `_id` entries.
    #[inline]
    #[must_use]
    pub const fn entry_count(&self) -> u32 {
        self.header.entry_count
    }

    /// Returns `true` when this index contains zero entries.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.header.entry_count == 0
    }

    /// Returns the zero-copy Split-Block Bloom Filter view.
    #[inline]
    #[must_use]
    pub const fn bloom(&self) -> SplitBlockBloomView<'a> {
        self.bloom
    }

    /// Returns the contiguous UTF-8 `_id` byte slice for both `QIDIDX01` and `QIDIDX02`.
    #[inline]
    #[must_use]
    pub const fn id_bytes_slice(&self) -> &'a [u8] {
        self.id_bytes
    }

    /// Returns `true` when this section carries an inline `doc_id -> entry_idx` table
    /// (`QIDIDX02` format version 4), allowing `_id` lookup without an `.idtab` sidecar.
    #[inline]
    #[must_use]
    pub const fn has_doc_table(&self) -> bool {
        self.doc_table.is_some()
    }

    /// Looks up the sorted entry ordinal for `doc_id` from the inline v4 doc table.
    #[inline]
    #[must_use]
    pub fn entry_index_for_doc(&self, doc_id: u32) -> Option<u32> {
        self.doc_table?.entry_index(doc_id, self.header.entry_count)
    }

    /// Resolves `doc_id` to its `_id` slice using the inline v4 doc table and a small
    /// per-thread cache of decoded 256-entry block spans so repeated hits in one block decode
    /// it only once.
    #[must_use]
    pub fn id_for_doc_cached(&self, segment_ulid: SegmentUlid, doc_id: u32) -> Option<&'a str> {
        let entry_idx = self.entry_index_for_doc(doc_id)? as usize;
        let block_entries = self.header.v2_block_entries();
        let block_idx = entry_idx / block_entries;
        let local_idx = entry_idx % block_entries;
        let span = if block_entries <= V2_DOC_SPAN_CACHE_MAX_ENTRIES {
            let cached = V2_DOC_SPAN_CACHE
                .with(|cell| cell.borrow_mut().lookup(segment_ulid, block_idx, local_idx));
            if let Some(hit) = cached {
                hit
            } else {
                let mut spans = Vec::new();
                self.decode_v2_block_spans_into(block_idx, &mut spans)
                    .ok()?;
                let hit = spans.get(local_idx).copied()?;
                V2_DOC_SPAN_CACHE.with(|cell| {
                    cell.borrow_mut().insert(segment_ulid, block_idx, spans);
                });
                hit
            }
        } else {
            let mut spans = Vec::new();
            self.decode_v2_block_spans_into(block_idx, &mut spans)
                .ok()?;
            spans.get(local_idx).copied()?
        };
        let raw = self.id_bytes.get(span.0 as usize..span.1 as usize)?;
        std::str::from_utf8(raw).ok()
    }

    /// Resolves a batch of `doc_ids` via the inline v4 doc table, sorting lookups by block so
    /// each compressed 256-entry block is decoded at most once per call.
    ///
    /// Returns a vector of `None` values if this section has no inline v4 doc table.
    #[must_use]
    pub fn ids_for_docs(&self, segment_ulid: SegmentUlid, doc_ids: &[u32]) -> Vec<Option<&'a str>> {
        let mut out: Vec<Option<&'a str>> = vec![None; doc_ids.len()];
        if doc_ids.is_empty() || !self.has_doc_table() {
            return out;
        }
        let block_entries = self.header.v2_block_entries();
        if block_entries == 0 {
            return out;
        }
        let mut plan: Vec<(usize, usize, usize)> = Vec::with_capacity(doc_ids.len());
        for (pos, &doc_id) in doc_ids.iter().enumerate() {
            if let Some(entry_idx) = self.entry_index_for_doc(doc_id) {
                let ei = entry_idx as usize;
                plan.push((ei / block_entries, ei % block_entries, pos));
            }
        }
        if plan.is_empty() {
            return out;
        }
        plan.sort_unstable_by_key(|&(block_idx, local_idx, _)| (block_idx, local_idx));
        let use_cache = block_entries <= V2_DOC_SPAN_CACHE_MAX_ENTRIES;
        let mut scratch = Vec::new();
        let mut start = 0usize;
        while start < plan.len() {
            let block_idx = plan[start].0;
            let mut end = start + 1;
            while end < plan.len() && plan[end].0 == block_idx {
                end += 1;
            }
            let group = &plan[start..end];
            if use_cache {
                let hit_all = V2_DOC_SPAN_CACHE.with(|cell| {
                    let mut cache = cell.borrow_mut();
                    let Some(slot_idx) = cache
                        .slots
                        .iter()
                        .position(|s| s.ulid == segment_ulid && s.block_idx == block_idx)
                    else {
                        return false;
                    };
                    let next_clock = cache.clock.wrapping_add(1);
                    cache.clock = next_clock;
                    let slot = &mut cache.slots[slot_idx];
                    slot.last_used = next_clock;
                    for &(_, local_idx, pos) in group {
                        if let Some(&(s, e)) = slot.spans.get(local_idx)
                            && let Some(raw) = self.id_bytes.get(s as usize..e as usize)
                        {
                            out[pos] = std::str::from_utf8(raw).ok();
                        }
                    }
                    true
                });
                if !hit_all
                    && self
                        .decode_v2_block_spans_into(block_idx, &mut scratch)
                        .is_ok()
                {
                    for &(_, local_idx, pos) in group {
                        if let Some(&(s, e)) = scratch.get(local_idx)
                            && let Some(raw) = self.id_bytes.get(s as usize..e as usize)
                        {
                            out[pos] = std::str::from_utf8(raw).ok();
                        }
                    }
                    let spans = std::mem::take(&mut scratch);
                    V2_DOC_SPAN_CACHE.with(|cell| {
                        cell.borrow_mut().insert(segment_ulid, block_idx, spans);
                    });
                }
            } else if self
                .decode_v2_block_spans_into(block_idx, &mut scratch)
                .is_ok()
            {
                for &(_, local_idx, pos) in group {
                    if let Some(&(s, e)) = scratch.get(local_idx)
                        && let Some(raw) = self.id_bytes.get(s as usize..e as usize)
                    {
                        out[pos] = std::str::from_utf8(raw).ok();
                    }
                }
            }
            start = end;
        }
        out
    }

    /// Decodes only the `(start, end)` `_id` byte spans of block `block_idx` for doc-table
    /// lookups (skips `IdEntry` construction and `SeqNo` validation).
    fn decode_v2_block_spans_into(
        &self,
        block_idx: usize,
        out: &mut Vec<(u32, u32)>,
    ) -> Result<(), IdIndexError> {
        #[cfg(test)]
        V2_DOC_BLOCK_DECODES.with(|c| c.set(c.get() + 1));
        self.with_v2_block_raw(block_idx, |raw, first_id_off, count| {
            out.clear();
            out.reserve(count);
            let mut pos = 0usize;
            let mut id_cursor = first_id_off;
            for i in 0..count {
                let id_len = read_v2_u32(raw, &mut pos, "id_len")?;
                if i == 0 {
                    let _ = read_v2_u32(raw, &mut pos, "doc_id")?;
                    let _ = read_v2_u64(raw, &mut pos, "version")?;
                    let _ = read_v2_u64(raw, &mut pos, "seq_no")?;
                    let _ = read_v2_u64(raw, &mut pos, "term")?;
                } else {
                    let _ = read_v2_u64(raw, &mut pos, "doc_id delta")?;
                    let _ = read_v2_u64(raw, &mut pos, "version delta")?;
                    let _ = read_v2_u64(raw, &mut pos, "seq_no delta")?;
                    let _ = read_v2_u64(raw, &mut pos, "term delta")?;
                }
                let id_end =
                    id_cursor
                        .checked_add(id_len)
                        .ok_or_else(|| IdIndexError::CorruptSection {
                            reason: "QIDIDX02 _id cursor overflow".to_owned(),
                        })?;
                if id_end as usize > self.id_bytes.len() {
                    return Err(IdIndexError::CorruptSection {
                        reason: format!(
                            "QIDIDX02 _id slice [{id_cursor}..{id_end}) exceeds id_bytes len {}",
                            self.id_bytes.len()
                        ),
                    });
                }
                out.push((id_cursor, id_end));
                id_cursor = id_end;
            }
            if pos != raw.len() {
                return Err(IdIndexError::CorruptSection {
                    reason: format!(
                        "QIDIDX02 trailing bytes in decoded block {block_idx}: {pos} != {}",
                        raw.len()
                    ),
                });
            }
            Ok(())
        })
    }

    /// Builds an O(1) `doc_id -> (byte_offset, byte_len)` table relative to
    /// [`Self::id_bytes_slice`] in a single sequential pass without allocating `String`s.
    pub fn build_doc_id_offset_table(
        &self,
        max_doc: u32,
    ) -> Result<Box<[(u32, u32)]>, IdIndexError> {
        let mut table = vec![(0u32, 0u32); max_doc as usize];
        if self.is_v2 {
            let block_count = self.header.reserved as usize;
            let mut block = Vec::new();
            for block_idx in 0..block_count {
                self.decode_v2_block_into(block_idx, &mut block)?;
                for &(start, end, entry) in &block {
                    if let Some(slot) = table.get_mut(entry.doc_id as usize) {
                        *slot = (start, end.saturating_sub(start));
                    }
                }
            }
        } else {
            let entry_count = self.header.entry_count as usize;
            for idx in 0..entry_count {
                let start = self.read_offset(idx)?;
                let end = self.read_offset(idx + 1)?;
                if start > end || end > self.id_bytes.len() as u64 {
                    return Err(IdIndexError::CorruptSection {
                        reason: format!(
                            "non-monotonic or out-of-bounds _id offsets at index {idx}: [{start}..{end}) vs len {}",
                            self.id_bytes.len()
                        ),
                    });
                }
                let entry = self.entry_at(idx)?;
                let start_u32 = u32::try_from(start).map_err(|_| IdIndexError::LayoutOverflow {
                    reason: "_id byte offset exceeds u32::MAX",
                })?;
                let len_u32 =
                    u32::try_from(end - start).map_err(|_| IdIndexError::LayoutOverflow {
                        reason: "_id length exceeds u32::MAX",
                    })?;
                if let Some(slot) = table.get_mut(entry.doc_id as usize) {
                    *slot = (start_u32, len_u32);
                }
            }
        }
        Ok(table.into_boxed_slice())
    }

    /// Populates `window` for document IDs in `[base_doc, base_doc + window.len())` in a single
    /// sequential scan over the `_id` table without allocating per-document buffers.
    pub(crate) fn fill_doc_id_offset_window(
        &self,
        base_doc: u32,
        window: &mut [(u32, u32)],
    ) -> Result<(), IdIndexError> {
        let end_doc = base_doc.saturating_add(window.len() as u32);
        if self.is_v2 {
            let block_count = self.header.reserved as usize;
            let mut block = Vec::new();
            for block_idx in 0..block_count {
                self.decode_v2_block_into(block_idx, &mut block)?;
                for &(start, end, entry) in &block {
                    if entry.doc_id >= base_doc && entry.doc_id < end_doc {
                        window[(entry.doc_id - base_doc) as usize] =
                            (start, end.saturating_sub(start));
                    }
                }
            }
        } else {
            let entry_count = self.header.entry_count as usize;
            for idx in 0..entry_count {
                let start = self.read_offset(idx)?;
                let end = self.read_offset(idx + 1)?;
                if start > end || end > self.id_bytes.len() as u64 {
                    return Err(IdIndexError::CorruptSection {
                        reason: format!(
                            "non-monotonic or out-of-bounds _id offsets at index {idx}: [{start}..{end}) vs len {}",
                            self.id_bytes.len()
                        ),
                    });
                }
                let entry = self.entry_at(idx)?;
                if entry.doc_id >= base_doc && entry.doc_id < end_doc {
                    let start_u32 =
                        u32::try_from(start).map_err(|_| IdIndexError::LayoutOverflow {
                            reason: "_id byte offset exceeds u32::MAX",
                        })?;
                    let len_u32 =
                        u32::try_from(end - start).map_err(|_| IdIndexError::LayoutOverflow {
                            reason: "_id length exceeds u32::MAX",
                        })?;
                    window[(entry.doc_id - base_doc) as usize] = (start_u32, len_u32);
                }
            }
        }
        Ok(())
    }

    /// Resolves a `(byte_offset, byte_len)` pair from [`Self::build_doc_id_offset_table`]
    /// to a zero-copy `&str` slice inside [`Self::id_bytes_slice`].
    #[inline]
    #[must_use]
    pub fn id_from_offset(&self, offset: u32, len: u32) -> Option<&'a str> {
        if len == 0 {
            return None;
        }
        let start = offset as usize;
        let end = start.checked_add(len as usize)?;
        std::str::from_utf8(self.id_bytes_slice().get(start..end)?).ok()
    }

    /// Looks up `id`, probing the Bloom filter first and binary searching the sorted `_id` table
    /// only on a Bloom hit. Never panics on malformed bytes.
    #[inline]
    #[must_use]
    pub fn lookup(&self, id: &str) -> Option<IdEntry> {
        self.lookup_with_stats(id).entry
    }

    /// Looks up `id` and reports whether the Bloom filter rejected the probe plus binary-search
    /// comparison count. Never panics on malformed bytes.
    #[must_use]
    pub fn lookup_with_stats(&self, id: &str) -> IdLookupResult {
        if self.header.entry_count == 0 || !self.bloom.might_contain(id) {
            return IdLookupResult {
                entry: None,
                bloom_rejected: true,
                binary_search_probes: 0,
            };
        }

        if self.is_v2 {
            let (entry, probes) = self.lookup_v2_with_probes(id);
            return IdLookupResult {
                entry: entry.ok().flatten(),
                bloom_rejected: false,
                binary_search_probes: probes,
            };
        }

        let target = id.as_bytes();
        let mut lo = 0usize;
        let mut hi = self.header.entry_count as usize;
        let mut probes = 0u32;

        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            probes = probes.saturating_add(1);
            let Ok(candidate) = self.id_bytes_at(mid) else {
                return IdLookupResult {
                    entry: None,
                    bloom_rejected: false,
                    binary_search_probes: probes,
                };
            };
            match candidate.cmp(target) {
                Ordering::Less => lo = mid + 1,
                Ordering::Greater => hi = mid,
                Ordering::Equal => {
                    return IdLookupResult {
                        entry: self.entry_at(mid).ok(),
                        bloom_rejected: false,
                        binary_search_probes: probes,
                    };
                }
            }
        }

        IdLookupResult {
            entry: None,
            bloom_rejected: false,
            binary_search_probes: probes,
        }
    }

    /// Fallible variant of [`Self::lookup`] that surfaces section corruption errors encountered
    /// during binary search or entry decoding.
    pub fn try_lookup(&self, id: &str) -> Result<Option<IdEntry>, IdIndexError> {
        if self.header.entry_count == 0 || !self.bloom.might_contain(id) {
            return Ok(None);
        }

        if self.is_v2 {
            return self.lookup_v2_with_probes(id).0;
        }

        let target = id.as_bytes();
        let mut lo = 0usize;
        let mut hi = self.header.entry_count as usize;

        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let candidate = self.id_bytes_at(mid)?;
            match candidate.cmp(target) {
                Ordering::Less => lo = mid + 1,
                Ordering::Greater => hi = mid,
                Ordering::Equal => return self.entry_at(mid).map(Some),
            }
        }
        Ok(None)
    }

    /// Returns the `idx`-th sorted `(_id, IdEntry)` pair.
    pub fn get_by_index(&self, idx: usize) -> Result<(&'a str, IdEntry), IdIndexError> {
        if idx >= self.header.entry_count as usize {
            return Err(IdIndexError::CorruptSection {
                reason: format!(
                    "entry index {idx} out of bounds (entry_count={})",
                    self.header.entry_count
                ),
            });
        }
        if self.is_v2 {
            let block_entries = self.header.v2_block_entries();
            let block_idx = idx / block_entries;
            let local_idx = idx % block_entries;
            let mut block = Vec::new();
            self.decode_v2_block_into(block_idx, &mut block)?;
            let Some(&(start, end, entry)) = block.get(local_idx) else {
                return Err(IdIndexError::CorruptSection {
                    reason: format!("QIDIDX02 block {block_idx} missing local entry {local_idx}"),
                });
            };
            let raw_id = self
                .id_bytes
                .get(start as usize..end as usize)
                .ok_or_else(|| IdIndexError::CorruptSection {
                    reason: format!("QIDIDX02 _id range out of bounds [{start}..{end})"),
                })?;
            let id = std::str::from_utf8(raw_id).map_err(|err| IdIndexError::CorruptSection {
                reason: format!("invalid UTF-8 in _id at index {idx}: {err}"),
            })?;
            return Ok((id, entry));
        }
        let raw_id = self.id_bytes_at(idx)?;
        let id = std::str::from_utf8(raw_id).map_err(|err| IdIndexError::CorruptSection {
            reason: format!("invalid UTF-8 in _id at index {idx}: {err}"),
        })?;
        let entry = self.entry_at(idx)?;
        Ok((id, entry))
    }

    /// Iterates over all sorted `(_id, IdEntry)` pairs in this section.
    #[must_use]
    pub const fn iter(&self) -> IdPrimaryIndexIter<'a> {
        IdPrimaryIndexIter {
            reader: *self,
            index: 0,
            cached_v2_block: None,
        }
    }

    /// Performs a full scan validating monotonic offsets, valid UTF-8, strict lexicographic
    /// ordering, Bloom membership of every `_id`, and valid decoding of every [`IdEntry`].
    pub fn verify_integrity(&self) -> Result<(), IdIndexError> {
        let mut prev_id: Option<&'a str> = None;
        for (idx, item) in self.iter().enumerate() {
            let (id, _entry) = item?;
            if let Some(prev) = prev_id
                && prev.as_bytes() >= id.as_bytes()
            {
                return Err(IdIndexError::CorruptSection {
                    reason: format!(
                        "_id table not strictly sorted at index {idx}: '{prev}' >= '{id}'"
                    ),
                });
            }
            if !self.bloom.might_contain(id) {
                return Err(IdIndexError::CorruptSection {
                    reason: format!("indexed _id '{id}' missing from Split-Block Bloom filter"),
                });
            }
            prev_id = Some(id);
        }
        Ok(())
    }

    fn v2_dir_entry(&self, block_idx: usize) -> Result<[u32; 5], IdIndexError> {
        let start = block_idx
            .checked_mul(ID_PRIMARY_INDEX_V2_DIR_ENTRY_LEN)
            .ok_or_else(|| IdIndexError::CorruptSection {
                reason: "QIDIDX02 dir index overflow".to_owned(),
            })?;
        let s = self
            .id_offsets
            .get(start..start + ID_PRIMARY_INDEX_V2_DIR_ENTRY_LEN)
            .ok_or_else(|| IdIndexError::CorruptSection {
                reason: format!("QIDIDX02 dir entry {block_idx} out of bounds"),
            })?;
        Ok([
            u32::from_le_bytes([s[0], s[1], s[2], s[3]]),
            u32::from_le_bytes([s[4], s[5], s[6], s[7]]),
            u32::from_le_bytes([s[8], s[9], s[10], s[11]]),
            u32::from_le_bytes([s[12], s[13], s[14], s[15]]),
            u32::from_le_bytes([s[16], s[17], s[18], s[19]]),
        ])
    }

    /// Decodes block `block_idx` into `out` (cleared first), reusing its allocation.
    fn decode_v2_block_into(
        &self,
        block_idx: usize,
        out: &mut Vec<(u32, u32, IdEntry)>,
    ) -> Result<(), IdIndexError> {
        self.with_v2_block_raw(block_idx, |raw, first_id_off, count| {
            self.decode_v2_raw_block(block_idx, raw, first_id_off, count, out)
        })
    }

    /// Resolves block `block_idx` to its raw (decompressed) bytes, the byte offset of its first
    /// `_id` and its entry count, and hands them to `f`. Raw-stored blocks are passed through
    /// without a copy; others are decompressed into a reused per-thread buffer. `f` must not
    /// call back into this function.
    fn with_v2_block_raw<R>(
        &self,
        block_idx: usize,
        f: impl FnOnce(&[u8], u32, usize) -> Result<R, IdIndexError>,
    ) -> Result<R, IdIndexError> {
        let [first_id_off, _first_id_len, comp_off, comp_len, raw_len] =
            self.v2_dir_entry(block_idx)?;
        let c_start = comp_off as usize;
        let c_end =
            c_start
                .checked_add(comp_len as usize)
                .ok_or_else(|| IdIndexError::CorruptSection {
                    reason: "QIDIDX02 compressed block offset overflow".to_owned(),
                })?;
        let comp =
            self.entries
                .get(c_start..c_end)
                .ok_or_else(|| IdIndexError::CorruptSection {
                    reason: format!("QIDIDX02 compressed block {block_idx} out of bounds"),
                })?;
        let block_entries = self.header.v2_block_entries();
        let block_start = block_idx * block_entries;
        let block_end = (block_start + block_entries).min(self.header.entry_count as usize);
        let count = block_end.saturating_sub(block_start);
        if raw_len as usize > count * V2_MAX_RAW_BYTES_PER_ENTRY {
            return Err(IdIndexError::CorruptSection {
                reason: format!(
                    "QIDIDX02 block {block_idx} raw length {raw_len} exceeds the bound for {count} entries"
                ),
            });
        }
        if self.header.v2_has_raw_blocks() && comp_len == raw_len {
            return f(comp, first_id_off, count);
        }
        V2_BLOCK_SCRATCH.with(|cell| {
            let mut guard = cell.borrow_mut();
            let scratch = &mut *guard;
            scratch.raw.clear();
            scratch.raw.reserve(raw_len as usize);
            if let Err(code) = scratch.ctx.decompress(&mut scratch.raw, comp) {
                // A context that failed is replaced rather than reused.
                scratch.ctx = zstd::zstd_safe::DCtx::create();
                scratch.raw.clear();
                return Err(IdIndexError::CorruptSection {
                    reason: format!(
                        "QIDIDX02 Zstd decompression failed: {}",
                        zstd::zstd_safe::get_error_name(code)
                    ),
                });
            }
            let result = f(&scratch.raw, first_id_off, count);
            if scratch.raw.capacity() > V2_SCRATCH_MAX_RETAINED {
                scratch.raw = Vec::new();
            }
            result
        })
    }

    fn decode_v2_raw_block(
        &self,
        block_idx: usize,
        raw: &[u8],
        first_id_off: u32,
        count: usize,
        out: &mut Vec<(u32, u32, IdEntry)>,
    ) -> Result<(), IdIndexError> {
        out.clear();
        out.reserve(count);
        let mut pos = 0usize;
        let mut id_cursor = first_id_off;
        let mut prev_doc_id = 0i64;
        let mut prev_version = 0u64;
        let mut prev_seq_no = 0i64;
        let mut prev_term = 0u64;

        for i in 0..count {
            let (id_len, u0) =
                decode_varint_u32(&raw[pos..]).map_err(|err| IdIndexError::CorruptSection {
                    reason: format!("QIDIDX02 id_len varint decode error: {err}"),
                })?;
            pos += u0;
            let (doc_id, version, seq_no_raw, term) = if i == 0 {
                let (d, u1) =
                    decode_varint_u32(&raw[pos..]).map_err(|err| IdIndexError::CorruptSection {
                        reason: format!("QIDIDX02 doc_id decode error: {err}"),
                    })?;
                pos += u1;
                let (v, u2) =
                    decode_varint_u64(&raw[pos..]).map_err(|err| IdIndexError::CorruptSection {
                        reason: format!("QIDIDX02 version decode error: {err}"),
                    })?;
                pos += u2;
                let (s, u3) =
                    decode_varint_u64(&raw[pos..]).map_err(|err| IdIndexError::CorruptSection {
                        reason: format!("QIDIDX02 seq_no decode error: {err}"),
                    })?;
                pos += u3;
                let (t, u4) =
                    decode_varint_u64(&raw[pos..]).map_err(|err| IdIndexError::CorruptSection {
                        reason: format!("QIDIDX02 term decode error: {err}"),
                    })?;
                pos += u4;
                (d, v, s as i64, t)
            } else {
                let (dd, u1) =
                    decode_varint_u64(&raw[pos..]).map_err(|err| IdIndexError::CorruptSection {
                        reason: format!("QIDIDX02 doc_id delta decode error: {err}"),
                    })?;
                pos += u1;
                let (dv, u2) =
                    decode_varint_u64(&raw[pos..]).map_err(|err| IdIndexError::CorruptSection {
                        reason: format!("QIDIDX02 version delta decode error: {err}"),
                    })?;
                pos += u2;
                let (ds, u3) =
                    decode_varint_u64(&raw[pos..]).map_err(|err| IdIndexError::CorruptSection {
                        reason: format!("QIDIDX02 seq_no delta decode error: {err}"),
                    })?;
                pos += u3;
                let (dt, u4) =
                    decode_varint_u64(&raw[pos..]).map_err(|err| IdIndexError::CorruptSection {
                        reason: format!("QIDIDX02 term delta decode error: {err}"),
                    })?;
                pos += u4;
                let d_i64 = prev_doc_id.wrapping_add(zigzag_decode_i64(dd));
                let d = u32::try_from(d_i64).map_err(|_| IdIndexError::CorruptSection {
                    reason: format!("QIDIDX02 decoded doc_id out of u32 range: {d_i64}"),
                })?;
                let v = prev_version.wrapping_add(zigzag_decode_i64(dv) as u64);
                let s = prev_seq_no.wrapping_add(zigzag_decode_i64(ds));
                let t = prev_term.wrapping_add(zigzag_decode_i64(dt) as u64);
                (d, v, s, t)
            };

            prev_doc_id = i64::from(doc_id);
            prev_version = version;
            prev_seq_no = seq_no_raw;
            prev_term = term;

            let id_end =
                id_cursor
                    .checked_add(id_len)
                    .ok_or_else(|| IdIndexError::CorruptSection {
                        reason: "QIDIDX02 _id cursor overflow".to_owned(),
                    })?;
            if id_end as usize > self.id_bytes.len() {
                return Err(IdIndexError::CorruptSection {
                    reason: format!(
                        "QIDIDX02 _id slice [{id_cursor}..{id_end}) exceeds id_bytes len {}",
                        self.id_bytes.len()
                    ),
                });
            }
            let seq_no =
                SeqNo::from_raw(seq_no_raw).map_err(|err| IdIndexError::CorruptSection {
                    reason: format!("QIDIDX02 invalid seq_no: {err}"),
                })?;
            let entry = IdEntry::new(doc_id, version, seq_no, PrimaryTerm::new(term))?;
            out.push((id_cursor, id_end, entry));
            id_cursor = id_end;
        }
        if pos != raw.len() {
            return Err(IdIndexError::CorruptSection {
                reason: format!(
                    "QIDIDX02 trailing bytes in decoded block {block_idx}: {pos} != {}",
                    raw.len()
                ),
            });
        }
        Ok(())
    }

    /// Searches the block directory on the first `_id` of every block, then walks only the
    /// matching block (see [`Self::find_in_v2_block`]).
    fn lookup_v2_with_probes(&self, id: &str) -> (Result<Option<IdEntry>, IdIndexError>, u32) {
        let block_count = self.header.reserved as usize;
        if block_count == 0 {
            return (Ok(None), 0);
        }
        let target = id.as_bytes();
        let mut lo = 0usize;
        let mut hi = block_count;
        let mut probes = 0u32;

        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            probes = probes.saturating_add(1);
            let [first_off, first_len, _, _, _] = match self.v2_dir_entry(mid) {
                Ok(e) => e,
                Err(err) => return (Err(err), probes),
            };
            let s = first_off as usize;
            let Some(e) = s.checked_add(first_len as usize) else {
                return (
                    Err(IdIndexError::CorruptSection {
                        reason: "QIDIDX02 first_id offset overflow".to_owned(),
                    }),
                    probes,
                );
            };
            let Some(first_id) = self.id_bytes.get(s..e) else {
                return (
                    Err(IdIndexError::CorruptSection {
                        reason: "QIDIDX02 first_id slice out of bounds".to_owned(),
                    }),
                    probes,
                );
            };
            match first_id.cmp(target) {
                Ordering::Less => lo = mid + 1,
                Ordering::Greater => hi = mid,
                Ordering::Equal => {
                    return match self.find_in_v2_block(mid, target) {
                        Ok((entry, walked)) => (Ok(entry), probes.saturating_add(walked)),
                        Err(err) => (Err(err), probes),
                    };
                }
            }
        }
        if lo == 0 {
            return (Ok(None), probes);
        }
        match self.find_in_v2_block(lo - 1, target) {
            Ok((entry, walked)) => (Ok(entry), probes.saturating_add(walked)),
            Err(err) => (Err(err), probes),
        }
    }

    /// Resolves block `block_idx` to its raw bytes (a reused per-thread buffer unless stored raw)
    /// and walks its entries in order (the delta chain forces a sequential walk), comparing each `_id` in place. Stops at
    /// the match or at the first greater `_id`, and builds only the matching [`IdEntry`].
    /// Returns the entry and the number of entries compared.
    fn find_in_v2_block(
        &self,
        block_idx: usize,
        target: &[u8],
    ) -> Result<(Option<IdEntry>, u32), IdIndexError> {
        self.with_v2_block_raw(block_idx, |raw, first_id_off, count| {
            self.walk_v2_block(raw, first_id_off, count, block_idx, target)
        })
    }

    fn walk_v2_block(
        &self,
        raw: &[u8],
        first_id_off: u32,
        count: usize,
        block_idx: usize,
        target: &[u8],
    ) -> Result<(Option<IdEntry>, u32), IdIndexError> {
        let mut pos = 0usize;
        let mut id_cursor = first_id_off;
        let mut doc_id = 0i64;
        let mut version = 0u64;
        let mut seq_no_raw = 0i64;
        let mut term = 0u64;
        let mut walked = 0u32;

        for i in 0..count {
            let id_len = read_v2_u32(raw, &mut pos, "id_len")?;
            if i == 0 {
                let d = read_v2_u32(raw, &mut pos, "doc_id")?;
                doc_id = i64::from(d);
                version = read_v2_u64(raw, &mut pos, "version")?;
                seq_no_raw = read_v2_u64(raw, &mut pos, "seq_no")? as i64;
                term = read_v2_u64(raw, &mut pos, "term")?;
            } else {
                let dd = read_v2_u64(raw, &mut pos, "doc_id delta")?;
                let dv = read_v2_u64(raw, &mut pos, "version delta")?;
                let ds = read_v2_u64(raw, &mut pos, "seq_no delta")?;
                let dt = read_v2_u64(raw, &mut pos, "term delta")?;
                doc_id = doc_id.wrapping_add(zigzag_decode_i64(dd));
                version = version.wrapping_add(zigzag_decode_i64(dv) as u64);
                seq_no_raw = seq_no_raw.wrapping_add(zigzag_decode_i64(ds));
                term = term.wrapping_add(zigzag_decode_i64(dt) as u64);
            }

            let id_end =
                id_cursor
                    .checked_add(id_len)
                    .ok_or_else(|| IdIndexError::CorruptSection {
                        reason: "QIDIDX02 _id cursor overflow".to_owned(),
                    })?;
            let Some(cand) = self.id_bytes.get(id_cursor as usize..id_end as usize) else {
                return Err(IdIndexError::CorruptSection {
                    reason: format!(
                        "QIDIDX02 _id slice [{id_cursor}..{id_end}) exceeds id_bytes len {}",
                        self.id_bytes.len()
                    ),
                });
            };
            walked = walked.saturating_add(1);

            let ord = if cand.len() == target.len() {
                cand.cmp(target)
            } else {
                // Lexicographic order: compare the common prefix, then the lengths.
                let n = cand.len().min(target.len());
                cand[..n]
                    .cmp(&target[..n])
                    .then(cand.len().cmp(&target.len()))
            };
            match ord {
                Ordering::Less => {}
                Ordering::Greater => return Ok((None, walked)),
                Ordering::Equal => {
                    let doc_id =
                        u32::try_from(doc_id).map_err(|_| IdIndexError::CorruptSection {
                            reason: format!("QIDIDX02 decoded doc_id out of u32 range: {doc_id}"),
                        })?;
                    let seq_no = SeqNo::from_raw(seq_no_raw).map_err(|err| {
                        IdIndexError::CorruptSection {
                            reason: format!("QIDIDX02 invalid seq_no: {err}"),
                        }
                    })?;
                    let entry = IdEntry::new(doc_id, version, seq_no, PrimaryTerm::new(term))?;
                    return Ok((Some(entry), walked));
                }
            }
            id_cursor = id_end;
        }
        if pos != raw.len() {
            return Err(IdIndexError::CorruptSection {
                reason: format!(
                    "QIDIDX02 trailing bytes in decoded block {block_idx}: {pos} != {}",
                    raw.len()
                ),
            });
        }
        Ok((None, walked))
    }

    fn read_offset(&self, idx: usize) -> Result<u64, IdIndexError> {
        let start = idx
            .checked_mul(8)
            .ok_or_else(|| IdIndexError::CorruptSection {
                reason: "offset table byte index overflow".to_owned(),
            })?;
        let slice =
            self.id_offsets
                .get(start..start + 8)
                .ok_or_else(|| IdIndexError::CorruptSection {
                    reason: format!("offset index {idx} out of bounds"),
                })?;
        let arr: [u8; 8] = slice.try_into().expect("exact 8-byte offset slice");
        Ok(u64::from_le_bytes(arr))
    }

    fn id_bytes_at(&self, idx: usize) -> Result<&'a [u8], IdIndexError> {
        if idx >= self.header.entry_count as usize {
            return Err(IdIndexError::CorruptSection {
                reason: format!("_id index {idx} out of bounds"),
            });
        }
        let start = self.read_offset(idx)?;
        let end = self.read_offset(idx + 1)?;
        if start > end || end > self.id_bytes.len() as u64 {
            return Err(IdIndexError::CorruptSection {
                reason: format!(
                    "non-monotonic or out-of-bounds _id offsets at index {idx}: [{start}..{end}) vs len {}",
                    self.id_bytes.len()
                ),
            });
        }
        Ok(&self.id_bytes[start as usize..end as usize])
    }

    fn entry_at(&self, idx: usize) -> Result<IdEntry, IdIndexError> {
        let start =
            idx.checked_mul(ID_ENTRY_WIRE_LEN)
                .ok_or_else(|| IdIndexError::CorruptSection {
                    reason: "entry byte index overflow".to_owned(),
                })?;
        let slice = self
            .entries
            .get(start..start + ID_ENTRY_WIRE_LEN)
            .ok_or_else(|| IdIndexError::CorruptSection {
                reason: format!("entry index {idx} out of bounds"),
            })?;
        let arr: &[u8; ID_ENTRY_WIRE_LEN] = slice.try_into().expect("exact 32-byte entry slice");
        IdEntry::decode(arr)
    }
}

type DecodedV2Block = Vec<(u32, u32, IdEntry)>;

/// Iterator yielding sorted `(_id, IdEntry)` entries from [`IdPrimaryIndexReader`].
#[derive(Debug, Clone)]
pub struct IdPrimaryIndexIter<'a> {
    reader: IdPrimaryIndexReader<'a>,
    index: usize,
    cached_v2_block: Option<(usize, DecodedV2Block)>,
}

impl<'a> Iterator for IdPrimaryIndexIter<'a> {
    type Item = Result<(&'a str, IdEntry), IdIndexError>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.index >= self.reader.entry_count() as usize {
            return None;
        }
        let idx = self.index;
        self.index += 1;
        if self.reader.is_v2 {
            let block_entries = self.reader.header.v2_block_entries();
            let block_idx = idx / block_entries;
            let local_idx = idx % block_entries;
            let needs_load = self
                .cached_v2_block
                .as_ref()
                .is_none_or(|(b, _)| *b != block_idx);
            if needs_load {
                // Reuse the previous block's allocation.
                let mut block = self
                    .cached_v2_block
                    .take()
                    .map(|(_, b)| b)
                    .unwrap_or_default();
                if let Err(err) = self.reader.decode_v2_block_into(block_idx, &mut block) {
                    return Some(Err(err));
                }
                self.cached_v2_block = Some((block_idx, block));
            }
            let block = &self.cached_v2_block.as_ref().expect("loaded").1;
            let Some(&(start, end, entry)) = block.get(local_idx) else {
                return Some(Err(IdIndexError::CorruptSection {
                    reason: format!("QIDIDX02 block {block_idx} missing local entry {local_idx}"),
                }));
            };
            let Some(raw_id) = self.reader.id_bytes.get(start as usize..end as usize) else {
                return Some(Err(IdIndexError::CorruptSection {
                    reason: format!("QIDIDX02 _id range out of bounds [{start}..{end})"),
                }));
            };
            let id = match std::str::from_utf8(raw_id) {
                Ok(s) => s,
                Err(err) => {
                    return Some(Err(IdIndexError::CorruptSection {
                        reason: format!("invalid UTF-8 in _id at index {idx}: {err}"),
                    }));
                }
            };
            return Some(Ok((id, entry)));
        }
        Some(self.reader.get_by_index(idx))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let remaining = (self.reader.entry_count() as usize).saturating_sub(self.index);
        (remaining, Some(remaining))
    }
}

impl ExactSizeIterator for IdPrimaryIndexIter<'_> {}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(doc_id: u32, version: u64, seq_no: u64, term: u64) -> IdEntry {
        IdEntry::new(
            doc_id,
            version,
            SeqNo::new(seq_no).expect("valid seq_no"),
            PrimaryTerm::new(term),
        )
        .expect("valid entry")
    }

    #[test]
    fn empty_section_round_trip() {
        let writer = IdPrimaryIndexWriter::new();
        assert!(writer.is_empty());
        assert_eq!(writer.len(), 0);

        let bytes = writer.finish().expect("encode empty");
        assert_eq!(bytes.len(), ID_PRIMARY_INDEX_HEADER_LEN);

        let reader = IdPrimaryIndexReader::open(&bytes).expect("open empty");
        assert!(reader.is_empty());
        assert_eq!(reader.entry_count(), 0);
        assert_eq!(
            reader.header().bloom_bits_per_key,
            DEFAULT_BLOOM_BITS_PER_KEY
        );
        assert_eq!(reader.iter().len(), 0);
        assert!(reader.iter().next().is_none());
        reader.verify_integrity().expect("empty integrity");

        let res = reader.lookup_with_stats("missing");
        assert_eq!(res.entry, None);
        assert!(res.bloom_rejected);
        assert_eq!(res.binary_search_probes, 0);
        assert_eq!(reader.try_lookup("missing").expect("try_lookup"), None);
    }

    #[test]
    fn multi_block_point_lookup_matches_sequential_decode() {
        let n = ID_PRIMARY_INDEX_V2_BLOCK_ENTRIES * 2 + 123;
        let mut w = IdPrimaryIndexWriter::with_capacity(n);
        for i in 0..n {
            let id = if i % 3 == 0 {
                format!("k{i:07}")
            } else {
                format!("k{i:07}-{}", "x".repeat(i % 40))
            };
            w.add(
                &id,
                entry(
                    i as u32,
                    (i as u64 % 7) + 1,
                    (i as u64 * 3) % 1000 + 1,
                    (i as u64 % 3) + 1,
                ),
            )
            .expect("add");
        }
        let bytes = w.finish().expect("encode");
        let reader = IdPrimaryIndexReader::open(&bytes).expect("open");
        let mut seen = 0usize;
        for item in reader.iter() {
            let (id, expected) = item.expect("iter entry");
            assert_eq!(reader.try_lookup(id).expect("try_lookup"), Some(expected));
            assert_eq!(reader.lookup(id), Some(expected));
            // A prefix of an existing id and a longer variant must both miss.
            let longer = format!("{id}\u{1}");
            assert_eq!(reader.try_lookup(&longer).expect("longer"), None);
            seen += 1;
        }
        assert_eq!(seen, n);
        assert_eq!(reader.try_lookup("").expect("empty"), None);
        assert_eq!(reader.try_lookup("zzzz").expect("past end"), None);
        assert_eq!(reader.try_lookup("a").expect("before start"), None);
    }

    fn numbered_table(n: usize, id_of: impl Fn(usize) -> String) -> SortedIdTable {
        let mut table = SortedIdTable::with_capacity(n, n * 16);
        for i in 0..n {
            table
                .push(
                    &id_of(i),
                    entry(i as u32, (i as u64 % 5) + 1, i as u64 + 1, 1),
                )
                .expect("push");
        }
        table
    }

    fn assert_reader_matches(bytes: &[u8], n: usize, id_of: impl Fn(usize) -> String) {
        let reader = IdPrimaryIndexReader::open(bytes).expect("open");
        assert_eq!(reader.entry_count() as usize, n);
        reader.verify_integrity().expect("integrity");
        let expected_of = |i: usize| entry(i as u32, (i as u64 % 5) + 1, i as u64 + 1, 1);
        // Every random access unpacks a whole block: probe both sides of the block edges and a
        // spread of ids, the walk below compares the rest.
        let block = reader.header().v2_block_entries();
        for i in
            (0..n).filter(|i| i % block == 0 || (i + 1) % block == 0 || i % 61 == 0 || i + 1 == n)
        {
            let id = id_of(i);
            let expected = expected_of(i);
            assert_eq!(reader.try_lookup(&id).expect("lookup"), Some(expected));
            assert_eq!(
                reader.get_by_index(i).expect("by index"),
                (id.as_str(), expected)
            );
        }
        let iterated = reader.iter().collect::<Result<Vec<_>, _>>().expect("iter");
        assert_eq!(iterated.len(), n);
        for (i, (id, found)) in iterated.iter().enumerate() {
            assert_eq!((id.to_string(), *found), (id_of(i), expected_of(i)));
        }
        let offsets = reader.build_doc_id_offset_table(n as u32).expect("offsets");
        assert_eq!(offsets.len(), n);
    }

    #[test]
    fn new_sections_carry_block_size_in_header() {
        let n = ID_PRIMARY_INDEX_V2_BLOCK_ENTRIES * 3 + 7;
        let bytes = numbered_table(n, |i| format!("id-{i:08}"))
            .encode(DEFAULT_BLOOM_BITS_PER_KEY)
            .expect("encode");
        let reader = IdPrimaryIndexReader::open(&bytes).expect("open");
        assert_eq!(
            reader.header().format_version,
            ID_PRIMARY_INDEX_V2_DOC_TABLE_FORMAT_VERSION
        );
        assert!(reader.has_doc_table());
        assert_eq!(
            reader.header().v2_block_entries(),
            ID_PRIMARY_INDEX_V2_BLOCK_ENTRIES
        );
        assert_eq!(reader.header().reserved, 4);
        assert_reader_matches(&bytes, n, |i| format!("id-{i:08}"));

        let v3_bytes = numbered_table(n, |i| format!("id-{i:08}"))
            .encode_with_doc_table(DEFAULT_BLOOM_BITS_PER_KEY, false)
            .expect("encode v3");
        let v3_reader = IdPrimaryIndexReader::open(&v3_bytes).expect("open v3");
        assert_eq!(
            v3_reader.header().format_version,
            ID_PRIMARY_INDEX_V2_SIZED_FORMAT_VERSION
        );
        assert!(!v3_reader.has_doc_table());
        assert_reader_matches(&v3_bytes, n, |i| format!("id-{i:08}"));
    }

    #[test]
    fn legacy_4096_entry_sections_stay_readable() {
        let n = ID_PRIMARY_INDEX_V2_LEGACY_BLOCK_ENTRIES + 500;
        let table = numbered_table(n, |i| format!("id-{i:08}"));
        let bytes = encode_sorted_v2_layout(&table, DEFAULT_BLOOM_BITS_PER_KEY, true, false)
            .expect("encode legacy");
        let reader = IdPrimaryIndexReader::open(&bytes).expect("open");
        assert_eq!(
            reader.header().format_version,
            ID_PRIMARY_INDEX_V2_FORMAT_VERSION
        );
        assert!(!reader.has_doc_table());
        assert_eq!(reader.header().v2_block_entries(), 4096);
        assert_eq!(reader.header().reserved, 2);
        assert_reader_matches(&bytes, n, |i| format!("id-{i:08}"));
    }

    #[test]
    fn incompressible_blocks_are_stored_raw() {
        // The block stream holds only lengths and entry deltas, so full-range pseudo-random
        // versions, seq_nos and terms leave Zstd almost nothing to remove.
        let mix = |x: u64| {
            let mut z = x.wrapping_mul(0x9E37_79B9_7F4A_7C15);
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };
        let id_of = |i: usize| format!("{:016x}", (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let n = 600usize;
        let mut ids: Vec<(String, usize)> = (0..n).map(|i| (id_of(i), i)).collect();
        ids.sort();
        let mut table = SortedIdTable::with_capacity(n, n * 16);
        for (id, i) in &ids {
            table
                .push(
                    id,
                    entry(
                        *i as u32,
                        mix(*i as u64 * 3 + 1),
                        mix(*i as u64 * 3 + 2) >> 1,
                        mix(*i as u64 * 3 + 3),
                    ),
                )
                .expect("push");
        }
        let bytes = table.encode(DEFAULT_BLOOM_BITS_PER_KEY).expect("encode");
        let reader = IdPrimaryIndexReader::open(&bytes).expect("open");
        let raw_blocks = (0..reader.header().reserved as usize)
            .filter(|&b| {
                let d = reader.v2_dir_entry(b).expect("dir");
                d[3] == d[4]
            })
            .count();
        assert!(raw_blocks >= 1, "expected at least one raw block");
        for (id, i) in &ids {
            let found = reader.try_lookup(id).expect("lookup").expect("present");
            assert_eq!(found.doc_id, *i as u32);
        }
        reader.verify_integrity().expect("integrity");
    }

    #[test]
    fn rejects_invalid_block_size_and_absurd_raw_length() {
        let n = 300usize;
        let bytes = numbered_table(n, |i| format!("id-{i:08}"))
            .encode(DEFAULT_BLOOM_BITS_PER_KEY)
            .expect("encode");
        for bad_shift in [0u8, ID_PRIMARY_INDEX_V2_MAX_BLOCK_SHIFT + 1, 255] {
            let mut tampered = bytes.clone();
            tampered[11] = bad_shift;
            assert!(matches!(
                IdPrimaryIndexReader::open(&tampered),
                Err(IdIndexError::CorruptSection { .. })
            ));
        }
        // A different valid shift changes the expected block count and is rejected.
        let mut other_shift = bytes.clone();
        other_shift[11] = 12;
        assert!(matches!(
            IdPrimaryIndexReader::open(&other_shift),
            Err(IdIndexError::CorruptSection { .. })
        ));
        // A directory raw_len beyond the per-entry bound is corruption, not an allocation.
        let reader = IdPrimaryIndexReader::open(&bytes).expect("open");
        let dir_start = reader.header().id_offsets_offset as usize;
        let mut huge = bytes.clone();
        huge[dir_start + 16..dir_start + 20].copy_from_slice(&u32::MAX.to_le_bytes());
        let huge_reader = IdPrimaryIndexReader::open(&huge).expect("open");
        assert!(matches!(
            huge_reader.get_by_index(0),
            Err(IdIndexError::CorruptSection { .. })
        ));
    }

    #[test]
    fn deterministic_encoding_and_lookup_recall() {
        let mut w1 = IdPrimaryIndexWriter::with_capacity(5);
        w1.add("zeta", entry(4, 1, 40, 2)).expect("add");
        w1.add("alpha", entry(0, 3, 10, 1)).expect("add");
        w1.add("é-unicode-✨", entry(3, 2, 30, 1)).expect("add");
        w1.add("beta", entry(1, 5, 20, 2)).expect("add");
        w1.add("a", entry(2, 1, 25, 1)).expect("add");

        let mut w2 = IdPrimaryIndexWriter::new()
            .with_bloom_bits_per_key(DEFAULT_BLOOM_BITS_PER_KEY)
            .expect("valid bpk");
        w2.add("a", entry(2, 1, 25, 1)).expect("add");
        w2.add("beta", entry(1, 5, 20, 2)).expect("add");
        w2.add("alpha", entry(0, 3, 10, 1)).expect("add");
        w2.add("zeta", entry(4, 1, 40, 2)).expect("add");
        w2.add("é-unicode-✨", entry(3, 2, 30, 1)).expect("add");

        let b1 = w1.encode().expect("encode w1");
        let b2 = w2.finish().expect("finish w2");
        assert_eq!(b1, b2, "encoding must be independent of insertion order");
        assert_eq!(w1.len(), 5);

        let reader = IdPrimaryIndexReader::open(&b1).expect("open");
        assert_eq!(reader.entry_count(), 5);
        reader.verify_integrity().expect("integrity");

        let collected: Vec<(&str, IdEntry)> = reader
            .iter()
            .collect::<Result<Vec<_>, _>>()
            .expect("iter ok");
        let ids: Vec<&str> = collected.iter().map(|&(id, _)| id).collect();
        assert_eq!(ids, vec!["a", "alpha", "beta", "zeta", "é-unicode-✨"]);

        for (id, expected) in collected {
            let stats = reader.lookup_with_stats(id);
            assert!(!stats.bloom_rejected);
            assert!(stats.binary_search_probes >= 1);
            assert_eq!(stats.entry, Some(expected));
            assert_eq!(reader.lookup(id), Some(expected));
            assert_eq!(reader.try_lookup(id).expect("try_lookup"), Some(expected));
        }
    }

    #[test]
    fn rejects_duplicates_invalid_doc_id_and_corruption() {
        assert_eq!(
            IdEntry::new(
                MAX_QSEG_DOC_COUNT + 1,
                1,
                SeqNo::new(0).expect("seq"),
                PrimaryTerm::INITIAL,
            ),
            Err(IdIndexError::DocIdExceedsLimit {
                doc_id: MAX_QSEG_DOC_COUNT + 1,
            })
        );
        assert_eq!(
            IdPrimaryIndexWriter::new()
                .with_bloom_bits_per_key(0)
                .unwrap_err(),
            IdIndexError::InvalidBitsPerKey { bits_per_key: 0 }
        );

        let mut dup = IdPrimaryIndexWriter::new();
        dup.add("same", entry(0, 1, 1, 1)).expect("first");
        dup.add("same", entry(1, 2, 2, 1)).expect("second");
        assert_eq!(
            dup.encode().expect_err("duplicate id"),
            IdIndexError::DuplicateId {
                id: "same".to_owned(),
            }
        );

        let mut writer = IdPrimaryIndexWriter::new();
        writer.add("a", entry(0, 1, 1, 1)).expect("add a");
        writer.add("b", entry(1, 1, 2, 1)).expect("add b");
        let valid = writer.encode_v1().expect("encode v1");

        // Truncated header.
        assert!(matches!(
            IdPrimaryIndexReader::open(&valid[..10]),
            Err(IdIndexError::CorruptSection { .. })
        ));

        // Corrupt magic.
        let mut bad_magic = valid.clone();
        bad_magic[0] ^= 0xFF;
        assert!(matches!(
            IdPrimaryIndexReader::open(&bad_magic),
            Err(IdIndexError::CorruptSection { .. })
        ));

        // Corrupt alignment padding byte between _id bytes ("ab" = 2B) and entries_offset.
        let reader = IdPrimaryIndexReader::open(&valid).expect("open valid");
        let pad_pos = (reader.header().id_bytes_offset + reader.header().id_bytes_len) as usize;
        assert!(pad_pos < reader.header().entries_offset as usize);
        let mut bad_pad = valid.clone();
        bad_pad[pad_pos] = 1;
        assert!(matches!(
            IdPrimaryIndexReader::open(&bad_pad),
            Err(IdIndexError::CorruptSection { .. })
        ));

        // Corrupt entry reserved bytes.
        let mut bad_entry = valid.clone();
        let entry_reserved_pos = reader.header().entries_offset as usize + 4;
        bad_entry[entry_reserved_pos] = 1;
        let bad_reader = IdPrimaryIndexReader::open(&bad_entry).expect("open checks O(1) header");
        assert!(matches!(
            bad_reader.try_lookup("a"),
            Err(IdIndexError::CorruptSection { .. })
        ));
        assert!(matches!(
            bad_reader.verify_integrity(),
            Err(IdIndexError::CorruptSection { .. })
        ));
        assert_eq!(bad_reader.lookup("a"), None);

        // Corrupt sort order triggers verify_integrity failure.
        let id_start = reader.header().id_bytes_offset as usize;
        let mut swapped = valid;
        swapped.swap(id_start, id_start + 1);
        let swapped_reader = IdPrimaryIndexReader::open(&swapped).expect("open swapped");
        assert!(matches!(
            swapped_reader.verify_integrity(),
            Err(IdIndexError::CorruptSection { .. })
        ));
    }

    fn write_winners_file(path: &Path, table: &SortedIdTable) -> u64 {
        let mut out = BufWriter::new(File::create(path).expect("create winners"));
        let mut id_bytes = 0u64;
        for (id, entry) in table.iter() {
            out.write_all(&(id.len() as u32).to_le_bytes())
                .expect("len");
            out.write_all(id.as_bytes()).expect("id");
            out.write_all(&entry.doc_id.to_le_bytes()).expect("doc_id");
            out.write_all(&entry.version.to_le_bytes())
                .expect("version");
            out.write_all(&entry.seq_no.as_i64().to_le_bytes())
                .expect("seq_no");
            out.write_all(&entry.primary_term.as_u64().to_le_bytes())
                .expect("term");
            id_bytes += id.len() as u64;
        }
        out.flush().expect("flush");
        id_bytes
    }

    #[test]
    fn v4_doc_table_modes_streaming_parity_and_unknown_version_rejection() {
        let tmp_dir = std::env::temp_dir().join(format!(
            "quorix-id-v4-test-{}-{}",
            std::process::id(),
            crate::qseg::SectionKind::IdPrimaryIndex as u8
        ));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).expect("mkdir");
        let ulid = SegmentUlid::from_bytes([0x41; 16]);

        // 1. Identity mode (0B payload): entry_idx == doc_id for every doc.
        let id_table = numbered_table(300, |i| format!("id-{i:08}"));
        let id_v4 = id_table
            .encode_with_doc_table(DEFAULT_BLOOM_BITS_PER_KEY, true)
            .expect("encode identity");
        let id_v3 = id_table
            .encode_with_doc_table(DEFAULT_BLOOM_BITS_PER_KEY, false)
            .expect("encode v3");
        let id_reader = IdPrimaryIndexReader::open(&id_v4).expect("open identity");
        assert_eq!(
            id_reader.doc_table.expect("dt").mode,
            DOC_TABLE_MODE_IDENTITY
        );
        let id_pad = ((id_v3.len() as u64).next_multiple_of(8) - id_v3.len() as u64) as usize;
        assert_eq!(
            id_v4.len(),
            id_v3.len() + id_pad + ID_PRIMARY_INDEX_V2_DOC_TABLE_TRAILER_LEN
        );
        for i in 0..300u32 {
            assert_eq!(
                id_reader.id_for_doc_cached(ulid, i),
                Some(format!("id-{i:08}").as_str())
            );
        }
        assert_eq!(id_reader.id_for_doc_cached(ulid, 300), None);

        // 2. Delta i16 mode (2B/doc): small reordering + missing doc gaps (nested/deleted docs).
        let mut delta_table = SortedIdTable::with_capacity(6, 64);
        let delta_pairs = [
            ("a", 1u32),
            ("b", 0u32),
            ("c", 4u32),
            ("d", 3u32),
            ("e", 6u32),
        ];
        for (idx, &(id, doc_id)) in delta_pairs.iter().enumerate() {
            delta_table
                .push(id, entry(doc_id, 1, idx as u64 + 1, 1))
                .expect("push delta");
        }
        let delta_v4 = delta_table
            .encode_with_doc_table(DEFAULT_BLOOM_BITS_PER_KEY, true)
            .expect("encode delta");
        let delta_ulid = SegmentUlid::from_bytes([0x42; 16]);
        let delta_reader = IdPrimaryIndexReader::open(&delta_v4).expect("open delta");
        assert_eq!(
            delta_reader.doc_table.expect("dt").mode,
            DOC_TABLE_MODE_DELTA_I16
        );
        for &(id, doc_id) in &delta_pairs {
            assert_eq!(delta_reader.id_for_doc_cached(delta_ulid, doc_id), Some(id));
        }
        assert_eq!(delta_reader.id_for_doc_cached(delta_ulid, 2), None);
        assert_eq!(delta_reader.id_for_doc_cached(delta_ulid, 5), None);
        assert_eq!(delta_reader.id_for_doc_cached(delta_ulid, 7), None);

        // 3. U32 mode (4B/doc): delta exceeds i16 range.
        let mut u32_table = SortedIdTable::with_capacity(2, 16);
        u32_table.push("a", entry(40_000, 1, 1, 1)).expect("push a");
        u32_table.push("b", entry(0, 1, 2, 1)).expect("push b");
        let u32_v4 = u32_table
            .encode_with_doc_table(DEFAULT_BLOOM_BITS_PER_KEY, true)
            .expect("encode u32");
        let u32_ulid = SegmentUlid::from_bytes([0x43; 16]);
        let u32_reader = IdPrimaryIndexReader::open(&u32_v4).expect("open u32");
        assert_eq!(u32_reader.doc_table.expect("dt").mode, DOC_TABLE_MODE_U32);
        assert_eq!(u32_reader.id_for_doc_cached(u32_ulid, 40_000), Some("a"));
        assert_eq!(u32_reader.id_for_doc_cached(u32_ulid, 0), Some("b"));
        assert_eq!(u32_reader.id_for_doc_cached(u32_ulid, 1), None);

        // Streaming winners encoder matches in-memory bytes identically across all 3 modes + v3.
        for (name, table, write_dt, expected) in [
            ("identity", &id_table, true, &id_v4),
            ("identity_v3", &id_table, false, &id_v3),
            ("delta", &delta_table, true, &delta_v4),
            ("u32", &u32_table, true, &u32_v4),
        ] {
            let wp = tmp_dir.join(format!("{name}.winners"));
            let id_bytes_len = write_winners_file(&wp, table);
            let sec = encode_id_winners_to_section_file(
                &wp,
                table.len(),
                id_bytes_len,
                DEFAULT_BLOOM_BITS_PER_KEY,
                &tmp_dir,
                ulid,
                None,
                write_dt,
            )
            .expect("stream encode");
            let streamed = std::fs::read(sec.path()).expect("read streamed");
            assert_eq!(&streamed, expected, "streaming mismatch for {name}");
        }

        // Unknown format version 5 is rejected with a clear message.
        let mut v5 = id_v4.clone();
        v5[8..10].copy_from_slice(&5u16.to_le_bytes());
        let err = IdPrimaryIndexReader::open(&v5).expect_err("reject v5");
        assert!(
            err.to_string().contains("unsupported format_version 5"),
            "unexpected error: {err}"
        );

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn v4_doc_table_decodes_each_block_once_across_interleaved_hits() {
        let n = ID_PRIMARY_INDEX_V2_BLOCK_ENTRIES * 2 + 17;
        let table = numbered_table(n, |i| format!("doc-{i:08}"));
        let bytes = table
            .encode_with_doc_table(DEFAULT_BLOOM_BITS_PER_KEY, true)
            .expect("encode");
        let ulid = SegmentUlid::from_bytes([0x99; 16]);
        let reader = IdPrimaryIndexReader::open(&bytes).expect("open");

        let before = V2_DOC_BLOCK_DECODES.with(std::cell::Cell::get);
        assert_eq!(reader.id_for_doc_cached(ulid, 5), Some("doc-00000005"));
        assert_eq!(reader.id_for_doc_cached(ulid, 200), Some("doc-00000200"));
        assert_eq!(
            reader.id_for_doc_cached(ulid, ID_PRIMARY_INDEX_V2_BLOCK_ENTRIES as u32 + 10),
            Some("doc-00000266")
        );
        // Re-hit block 0 after touching block 1: still cached, no extra decode.
        assert_eq!(reader.id_for_doc_cached(ulid, 42), Some("doc-00000042"));
        let after = V2_DOC_BLOCK_DECODES.with(std::cell::Cell::get);
        assert_eq!(after - before, 2, "expected 1 decode per touched block");
    }

    #[test]
    fn bucketed_v4_doc_table_with_remaps_round_trips() {
        let count = 70_000usize;
        let tmp_dir = std::env::temp_dir().join(format!(
            "quorix-id-bucketed-v4-{}-{}",
            std::process::id(),
            count
        ));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).expect("mkdir");
        let winners_path = tmp_dir.join("winners_remapped.tmp");
        let ulid = SegmentUlid::from_bytes([0x57; 16]);
        let mut out = BufWriter::new(File::create(&winners_path).expect("create winners"));
        let mut id_bytes = 0u64;
        // Reverse order forces DOC_TABLE_MODE_U32 across > 65,536 entries (bucketed path).
        let remap: Vec<u32> = (0..count).map(|i| (count - 1 - i) as u32).collect();
        for i in 0..count {
            let id = format!("id-{i:06}");
            out.write_all(&(id.len() as u32).to_le_bytes())
                .expect("len");
            out.write_all(id.as_bytes()).expect("id");
            out.write_all(&0u32.to_le_bytes()).expect("seg_idx");
            out.write_all(&(i as u32).to_le_bytes()).expect("old_doc");
            out.write_all(&1u64.to_le_bytes()).expect("version");
            out.write_all(&(i as i64 + 1).to_le_bytes())
                .expect("seq_no");
            out.write_all(&1u64.to_le_bytes()).expect("term");
            id_bytes += id.len() as u64;
        }
        out.flush().expect("flush");
        drop(out);
        let section = encode_id_winners_to_section_file_with_remaps(
            &winners_path,
            count,
            id_bytes,
            DEFAULT_BLOOM_BITS_PER_KEY,
            &tmp_dir,
            ulid,
            None,
            true,
            &[remap],
        )
        .expect("encode bucketed");
        let bytes = std::fs::read(section.path()).expect("read section");
        let reader = IdPrimaryIndexReader::open(&bytes).expect("open");
        assert_eq!(reader.doc_table.expect("dt").mode, DOC_TABLE_MODE_U32);
        for &i in &[0usize, 1, 255, 256, 65_535, 65_536, count - 1] {
            let expected_id = format!("id-{i:06}");
            let expected_doc = (count - 1 - i) as u32;
            assert_eq!(
                reader.lookup(&expected_id).expect("lookup").doc_id,
                expected_doc
            );
            assert_eq!(
                reader.id_for_doc_cached(ulid, expected_doc),
                Some(expected_id.as_str())
            );
        }
        let _ = std::fs::remove_dir_all(&tmp_dir);
    }
}
