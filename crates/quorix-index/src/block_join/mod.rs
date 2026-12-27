//! Section 9 (`BLOCK_JOIN_META`) binary encoder/decoder, multi-level `parent_bitset`
//! persistence, zero-copy [`ParentBitset`] navigation, and fail-closed [`ScopedBlockJoin`]
//!.
//!
//! # Binary Layout (strictly Little-Endian)
//! ```text
//! [0..64]                      BlockJoinHeader (64B, magic="QBJ1", CRC32C over 0..60)
//! [64..64 + level_count * 16]  LevelDirEntry[level_count] (16B each)
//! [sort_spec_offset..+len]     Optional IndexSortSpec LE binary payload
//! [bitset_offset (64B aligned)] Packed LE u64 words for each nesting level
//!                              (padded to 64B cache-line boundary, zeroed tail/padding bits)
//! [EOF - 8..EOF]               XXH3-64 LE checksum over bytes [0..EOF - 8]
//! ```
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`, zero `unsafe` blocks).

use std::borrow::Cow;
use std::error::Error;
use std::fmt;
use std::ops::RangeInclusive;

use pulp::bytemuck;
use quorix_common::{
    BitsetView, EffectiveLiveDocs, FixedBitset, ParentBitset, QuorixError, words_for_bits,
};
use quorix_storage::crc32c;
use xxhash_rust::xxh3::xxh3_64;

use crate::index_sort::IndexSortSpec;
use crate::qseg::{MAX_QSEG_DOC_COUNT, QsegReader, QsegWriter, SectionKind};

/// 4-byte magic identifier starting every Section 9 (`BLOCK_JOIN_META`) payload (`*b"QBJ1"`).
pub const BLOCK_JOIN_MAGIC: [u8; 4] = *b"QBJ1";

/// Active binary format version for Section 9 (`BLOCK_JOIN_META`).
pub const BLOCK_JOIN_FORMAT_VERSION: u16 = 1;

/// Fixed byte length of the Section 9 header (`64 B`).
pub const BLOCK_JOIN_HEADER_LEN: usize = 64;

/// Fixed byte length of each level directory entry (`16 B`).
pub const BLOCK_JOIN_LEVEL_ENTRY_LEN: usize = 16;

/// Fixed byte length of the trailing `XXH3-64` checksum (`8 B`).
pub const BLOCK_JOIN_TRAILER_LEN: usize = 8;

/// Cache-line byte alignment for persisted `parent_bitset` arrays (`64 B`).
pub const BLOCK_JOIN_BITSET_ALIGN: usize = 64;

/// Alignment in `u64` words for persisted `parent_bitset` arrays (`8` words = `64 B`).
pub const BLOCK_JOIN_BITSET_ALIGN_WORDS: usize = BLOCK_JOIN_BITSET_ALIGN / 8;

/// Header flag indicating an optional [`IndexSortSpec`] payload is embedded.
pub const BLOCK_JOIN_FLAG_HAS_SORT_SPEC: u16 = 1 << 0;

/// Bitmask covering all recognized Section 9 header flags.
pub const BLOCK_JOIN_KNOWN_FLAGS_MASK: u16 = BLOCK_JOIN_FLAG_HAS_SORT_SPEC;

const HEADER_CRC_PREFIX_LEN: usize = 60;

#[inline]
const fn tail_word_mask(len_bits: u32) -> u64 {
    let rem = len_bits & 63;
    if rem == 0 {
        u64::MAX
    } else {
        (1u64 << rem) - 1
    }
}

/// Returns the 64B-aligned byte length for a `parent_bitset` with `doc_count` bits.
#[must_use]
pub const fn aligned_bitset_bytes(doc_count: u32) -> usize {
    let words = words_for_bits(doc_count);
    words.next_multiple_of(BLOCK_JOIN_BITSET_ALIGN_WORDS) * 8
}

/// Structured errors returned by Section 9 (`BLOCK_JOIN_META`) encoding and decoding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BlockJoinError {
    /// Input buffer ended before header, directory, payload, or trailer completed.
    Truncated {
        /// Expected minimum length in bytes.
        expected: usize,
        /// Actual length available in bytes.
        available: usize,
    },
    /// Magic bytes did not match [`BLOCK_JOIN_MAGIC`].
    BadMagic {
        /// Observed 4-byte magic prefix.
        found: [u8; 4],
    },
    /// Unsupported binary format version.
    UnsupportedVersion {
        /// Observed version.
        version: u16,
    },
    /// Header contained unknown flag bits.
    UnknownFlags {
        /// Raw flags field.
        flags: u16,
    },
    /// Header reserved bytes contained non-zero data.
    NonZeroReserved,
    /// Header CRC32C mismatch over bytes `0..60`.
    HeaderCrcMismatch {
        /// Stored CRC32C digest.
        expected: u32,
        /// Computed CRC32C digest.
        actual: u32,
    },
    /// Trailing XXH3-64 mismatch over bytes `0..EOF - 8`.
    TrailerChecksumMismatch {
        /// Stored XXH3-64 digest.
        expected: u64,
        /// Computed XXH3-64 digest.
        actual: u64,
    },
    /// `total_len` field disagreed with the actual slice length.
    LengthMismatch {
        /// Stored `total_len`.
        header_len: u32,
        /// Actual byte slice length.
        actual_len: usize,
    },
    /// `doc_count` exceeded `i32::MAX` or disagreed with the owning `.qseg`.
    InvalidDocCount {
        /// Diagnostic detail.
        reason: String,
    },
    /// Level directory entry had invalid alignment, bounds, or level index.
    InvalidLevelEntry {
        /// Level index in directory.
        level: usize,
        /// Diagnostic detail.
        reason: String,
    },
    /// Persisted `parent_bitset` had non-zero tail bits `>= doc_count`.
    NonZeroTailBits {
        /// Level index.
        level: usize,
        /// Masked invalid high bits.
        dirty_bits: u64,
    },
    /// Persisted `parent_bitset` had non-zero alignment padding words.
    NonZeroPaddingWord {
        /// Level index.
        level: usize,
        /// Padding word index.
        word_idx: usize,
        /// Observed non-zero word.
        value: u64,
    },
    /// Stored `parent_count` disagreed with bitset popcount.
    ParentCountMismatch {
        /// Level index.
        level: usize,
        /// Stored count.
        expected: u32,
        /// Actual popcount.
        actual: u32,
    },
    /// Block-Join structural invariant violation during construction.
    InvalidBlock {
        /// Diagnostic detail.
        reason: String,
    },
    /// Embedded `IndexSortSpec` failed validation or decoding.
    InvalidSortSpec {
        /// Diagnostic detail.
        reason: String,
    },
    /// Section 9 was missing from the `.qseg` bundle.
    MissingSection,
}

impl fmt::Display for BlockJoinError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Truncated {
                expected,
                available,
            } => write!(
                f,
                "truncated BLOCK_JOIN_META: expected {expected} bytes, got {available}"
            ),
            Self::BadMagic { found } => write!(f, "invalid BLOCK_JOIN_META magic {found:02x?}"),
            Self::UnsupportedVersion { version } => {
                write!(f, "unsupported BLOCK_JOIN_META version {version}")
            }
            Self::UnknownFlags { flags } => {
                write!(f, "unknown BLOCK_JOIN_META flags {flags:#06x}")
            }
            Self::NonZeroReserved => f.write_str("non-zero reserved bytes in BLOCK_JOIN_META"),
            Self::HeaderCrcMismatch { expected, actual } => write!(
                f,
                "BLOCK_JOIN_META header CRC32C mismatch: stored {expected:#010x}, computed {actual:#010x}"
            ),
            Self::TrailerChecksumMismatch { expected, actual } => write!(
                f,
                "BLOCK_JOIN_META XXH3-64 mismatch: stored {expected:#018x}, computed {actual:#018x}"
            ),
            Self::LengthMismatch {
                header_len,
                actual_len,
            } => write!(
                f,
                "BLOCK_JOIN_META length mismatch: header={header_len}, actual={actual_len}"
            ),
            Self::InvalidDocCount { reason } => {
                write!(f, "invalid BLOCK_JOIN_META doc_count: {reason}")
            }
            Self::InvalidLevelEntry { level, reason } => {
                write!(f, "invalid BLOCK_JOIN_META level {level}: {reason}")
            }
            Self::NonZeroTailBits { level, dirty_bits } => write!(
                f,
                "BLOCK_JOIN_META level {level} has non-zero tail bits {dirty_bits:#018x}"
            ),
            Self::NonZeroPaddingWord {
                level,
                word_idx,
                value,
            } => write!(
                f,
                "BLOCK_JOIN_META level {level} has non-zero padding word {word_idx}: {value:#018x}"
            ),
            Self::ParentCountMismatch {
                level,
                expected,
                actual,
            } => write!(
                f,
                "BLOCK_JOIN_META level {level} parent_count mismatch: stored {expected}, actual {actual}"
            ),
            Self::InvalidBlock { reason } => write!(f, "invalid block-join block: {reason}"),
            Self::InvalidSortSpec { reason } => {
                write!(f, "invalid BLOCK_JOIN_META sort spec: {reason}")
            }
            Self::MissingSection => f.write_str(".qseg section 'BLOCK_JOIN_META' is missing"),
        }
    }
}

impl Error for BlockJoinError {}

impl From<BlockJoinError> for QuorixError {
    fn from(err: BlockJoinError) -> Self {
        match err {
            BlockJoinError::InvalidBlock { .. } => Self::IllegalArgument {
                reason: err.to_string(),
            },
            other => Self::StorageCorruption {
                reason: other.to_string(),
                caused_by: None,
            },
        }
    }
}

/// A single contiguous Block-Join group `[first_child_doc .. parent_doc, parent_doc]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockJoinBlock {
    /// First child document ID (or `parent_doc` when the parent has zero children).
    pub first_child_doc: u32,
    /// Root parent document ID (strictly `>= first_child_doc`).
    pub parent_doc: u32,
}

impl BlockJoinBlock {
    /// Constructs a validated [`BlockJoinBlock`] ensuring `parent_doc >= first_child_doc`.
    pub fn new(first_child_doc: u32, parent_doc: u32) -> Result<Self, BlockJoinError> {
        if parent_doc < first_child_doc {
            return Err(BlockJoinError::InvalidBlock {
                reason: format!(
                    "parent_doc ({parent_doc}) must be >= first_child_doc ({first_child_doc})"
                ),
            });
        }
        Ok(Self {
            first_child_doc,
            parent_doc,
        })
    }

    /// Number of child documents immediately preceding `parent_doc`.
    #[must_use]
    #[inline]
    pub const fn child_count(&self) -> u32 {
        self.parent_doc - self.first_child_doc
    }

    /// Returns the inclusive child range `[first_child_doc ..= parent_doc - 1]`, or `None` if the
    /// parent has zero children.
    #[must_use]
    pub const fn children_range(&self) -> Option<RangeInclusive<u32>> {
        if self.first_child_doc == self.parent_doc {
            None
        } else {
            Some(self.first_child_doc..=(self.parent_doc - 1))
        }
    }

    /// Returns the full atomic range `[first_child_doc ..= parent_doc]`.
    #[must_use]
    pub const fn block_range(&self) -> RangeInclusive<u32> {
        self.first_child_doc..=self.parent_doc
    }
}

/// Builder for Section 9 (`BLOCK_JOIN_META`) payloads supporting multi-level nested
/// `parent_bitset`s and optional [`IndexSortSpec`] metadata.
#[derive(Debug, Clone)]
pub struct BlockJoinWriter {
    doc_count: u32,
    levels: Vec<FixedBitset>,
    sort_spec: Option<IndexSortSpec>,
}

impl BlockJoinWriter {
    /// Creates a [`BlockJoinWriter`] from contiguous non-overlapping root [`BlockJoinBlock`]s
    /// covering the exact range `[0..doc_count)`.
    pub fn from_blocks(doc_count: u32, blocks: &[BlockJoinBlock]) -> Result<Self, BlockJoinError> {
        if doc_count > MAX_QSEG_DOC_COUNT {
            return Err(BlockJoinError::InvalidDocCount {
                reason: format!("doc_count ({doc_count}) exceeds i32::MAX ({MAX_QSEG_DOC_COUNT})"),
            });
        }
        let mut expected_start = 0u32;
        let mut root_bits = FixedBitset::new_empty(doc_count);

        for (idx, block) in blocks.iter().enumerate() {
            if block.parent_doc < block.first_child_doc {
                return Err(BlockJoinError::InvalidBlock {
                    reason: format!(
                        "block {idx}: parent_doc ({}) < first_child_doc ({})",
                        block.parent_doc, block.first_child_doc
                    ),
                });
            }
            if block.first_child_doc != expected_start {
                return Err(BlockJoinError::InvalidBlock {
                    reason: format!(
                        "block {idx}: expected contiguous start {expected_start}, got {}",
                        block.first_child_doc
                    ),
                });
            }
            if block.parent_doc >= doc_count {
                return Err(BlockJoinError::InvalidBlock {
                    reason: format!(
                        "block {idx}: parent_doc ({}) >= doc_count ({doc_count})",
                        block.parent_doc
                    ),
                });
            }
            root_bits.set(block.parent_doc);
            expected_start = block.parent_doc + 1;
        }

        if expected_start != doc_count {
            return Err(BlockJoinError::InvalidBlock {
                reason: format!(
                    "blocks cover [0..{expected_start}), expected full [0..{doc_count})"
                ),
            });
        }

        Ok(Self {
            doc_count,
            levels: vec![root_bits],
            sort_spec: None,
        })
    }

    /// Creates a [`BlockJoinWriter`] directly from a validated root-level `parent_bitset`.
    ///
    /// When `doc_count > 0`, the final document `doc_count - 1` must be marked as a parent so
    /// every trailing child belongs to a root parent.
    pub fn from_root_bitset(root_parents: FixedBitset) -> Result<Self, BlockJoinError> {
        let doc_count = root_parents.len_bits();
        if doc_count > MAX_QSEG_DOC_COUNT {
            return Err(BlockJoinError::InvalidDocCount {
                reason: format!("doc_count ({doc_count}) exceeds i32::MAX ({MAX_QSEG_DOC_COUNT})"),
            });
        }
        if doc_count > 0 && !root_parents.contains(doc_count - 1) {
            return Err(BlockJoinError::InvalidBlock {
                reason: format!(
                    "final document {} must be marked as a root parent in level 0 parent_bitset",
                    doc_count - 1
                ),
            });
        }
        Ok(Self {
            doc_count,
            levels: vec![root_parents],
            sort_spec: None,
        })
    }

    /// Appends an additional nesting level (`level >= 1`) marking parent boundaries for a nested
    /// child schema.
    pub fn add_nested_level(&mut self, parent_docs: &[u32]) -> Result<usize, BlockJoinError> {
        let mut bitset = FixedBitset::new_empty(self.doc_count);
        for &doc_id in parent_docs {
            if doc_id >= self.doc_count {
                return Err(BlockJoinError::InvalidBlock {
                    reason: format!(
                        "nested level {} parent_doc {doc_id} >= doc_count {}",
                        self.levels.len(),
                        self.doc_count
                    ),
                });
            }
            bitset.set(doc_id);
        }
        self.add_nested_level_bitset(bitset)
    }

    /// Appends an additional nesting level from a pre-built [`FixedBitset`].
    pub fn add_nested_level_bitset(
        &mut self,
        parent_bitset: FixedBitset,
    ) -> Result<usize, BlockJoinError> {
        if parent_bitset.len_bits() != self.doc_count {
            return Err(BlockJoinError::InvalidBlock {
                reason: format!(
                    "nested level {} len ({}) != doc_count ({})",
                    self.levels.len(),
                    parent_bitset.len_bits(),
                    self.doc_count
                ),
            });
        }
        if self.doc_count > 0 && !parent_bitset.contains(self.doc_count - 1) {
            return Err(BlockJoinError::InvalidBlock {
                reason: format!(
                    "nested level {} must mark final document {} as boundary parent",
                    self.levels.len(),
                    self.doc_count - 1
                ),
            });
        }
        let level_idx = self.levels.len();
        self.levels.push(parent_bitset);
        Ok(level_idx)
    }

    /// Attaches an optional [`IndexSortSpec`] persisted inside Section 9.
    pub fn set_index_sort_spec(
        &mut self,
        spec: IndexSortSpec,
    ) -> Result<&mut Self, BlockJoinError> {
        spec.validate()
            .map_err(|err| BlockJoinError::InvalidSortSpec {
                reason: err.to_string(),
            })?;
        self.sort_spec = if spec.is_empty() { None } else { Some(spec) };
        Ok(self)
    }

    /// Encodes the complete Section 9 (`QBJ1`) binary payload with CRC32C header checksum,
    /// 64B-aligned `parent_bitset` arrays, and trailing `XXH3-64` checksum.
    pub fn encode(&self) -> Result<Vec<u8>, BlockJoinError> {
        let level_count =
            u16::try_from(self.levels.len()).map_err(|_| BlockJoinError::InvalidBlock {
                reason: "nesting level count exceeds u16::MAX".to_owned(),
            })?;
        let levels_offset = BLOCK_JOIN_HEADER_LEN;
        let dir_bytes = (self.levels.len())
            .checked_mul(BLOCK_JOIN_LEVEL_ENTRY_LEN)
            .ok_or_else(|| BlockJoinError::InvalidBlock {
                reason: "level directory size overflow".to_owned(),
            })?;

        let sort_bytes = match &self.sort_spec {
            Some(spec) => spec
                .encode_binary()
                .map_err(|err| BlockJoinError::InvalidSortSpec {
                    reason: err.to_string(),
                })?,
            None => Vec::new(),
        };

        let sort_spec_offset = if sort_bytes.is_empty() {
            0usize
        } else {
            levels_offset + dir_bytes
        };
        let sort_spec_len = sort_bytes.len();
        let flags = if sort_bytes.is_empty() {
            0u16
        } else {
            BLOCK_JOIN_FLAG_HAS_SORT_SPEC
        };

        let first_bitset_offset =
            (levels_offset + dir_bytes + sort_spec_len).next_multiple_of(BLOCK_JOIN_BITSET_ALIGN);
        let bitset_stride = aligned_bitset_bytes(self.doc_count);
        let total_len =
            first_bitset_offset + self.levels.len() * bitset_stride + BLOCK_JOIN_TRAILER_LEN;
        let total_len_u32 = u32::try_from(total_len).map_err(|_| BlockJoinError::InvalidBlock {
            reason: "BLOCK_JOIN_META payload exceeds u32::MAX bytes".to_owned(),
        })?;

        let mut out = vec![0u8; total_len];

        // Header [0..64]
        out[0..4].copy_from_slice(&BLOCK_JOIN_MAGIC);
        out[4..6].copy_from_slice(&BLOCK_JOIN_FORMAT_VERSION.to_le_bytes());
        out[6..8].copy_from_slice(&flags.to_le_bytes());
        out[8..12].copy_from_slice(&self.doc_count.to_le_bytes());
        out[12..14].copy_from_slice(&level_count.to_le_bytes());
        // reserved0 [14..16] stays 0
        out[16..20].copy_from_slice(&(sort_spec_offset as u32).to_le_bytes());
        out[20..24].copy_from_slice(&(sort_spec_len as u32).to_le_bytes());
        out[24..28].copy_from_slice(&(levels_offset as u32).to_le_bytes());
        out[28..32].copy_from_slice(&total_len_u32.to_le_bytes());
        // reserved1 [32..60] stays 0
        let header_crc = crc32c(&out[..HEADER_CRC_PREFIX_LEN]);
        out[60..64].copy_from_slice(&header_crc.to_le_bytes());

        // Optional IndexSortSpec
        if !sort_bytes.is_empty() {
            out[sort_spec_offset..sort_spec_offset + sort_spec_len].copy_from_slice(&sort_bytes);
        }

        // Level directory + 64B-aligned packed u64 words
        let logical_words = words_for_bits(self.doc_count);
        for (level_idx, bitset) in self.levels.iter().enumerate() {
            let bitset_offset = first_bitset_offset + level_idx * bitset_stride;
            let parent_count = bitset.count_ones();
            let entry_off = levels_offset + level_idx * BLOCK_JOIN_LEVEL_ENTRY_LEN;
            out[entry_off..entry_off + 4].copy_from_slice(&(level_idx as u32).to_le_bytes());
            out[entry_off + 4..entry_off + 8]
                .copy_from_slice(&(logical_words as u32).to_le_bytes());
            out[entry_off + 8..entry_off + 12]
                .copy_from_slice(&(bitset_offset as u32).to_le_bytes());
            out[entry_off + 12..entry_off + 16].copy_from_slice(&parent_count.to_le_bytes());

            for (w_idx, &word) in bitset.as_words().iter().enumerate() {
                let pos = bitset_offset + w_idx * 8;
                out[pos..pos + 8].copy_from_slice(&word.to_le_bytes());
            }
        }

        // Trailing XXH3-64 checksum over [0..EOF - 8]
        let payload_end = total_len - BLOCK_JOIN_TRAILER_LEN;
        let checksum = xxh3_64(&out[..payload_end]);
        out[payload_end..].copy_from_slice(&checksum.to_le_bytes());
        Ok(out)
    }

    /// Encodes and attaches this Section 9 payload to `qseg_writer`.
    ///
    /// Also sets `qseg_writer`'s footer `index_sort_spec` if one was configured on this writer.
    pub fn write_to_qseg(&self, qseg_writer: &mut QsegWriter) -> Result<(), BlockJoinError> {
        let payload = self.encode()?;
        qseg_writer
            .add_section(SectionKind::BlockJoinMeta, payload)
            .map_err(|err| BlockJoinError::InvalidBlock {
                reason: err.to_string(),
            })?;
        if let Some(ref spec) = self.sort_spec {
            qseg_writer.set_index_sort_spec(spec.to_proto());
        }
        Ok(())
    }
}

/// Decoded per-level word slice: zero-copy borrowed when the backing bytes are 8B-aligned on
/// Little-Endian hosts, with a safe owned fallback for unaligned test buffers.
#[derive(Debug, Clone)]
enum LevelWords<'a> {
    Borrowed(&'a [u64]),
    Owned(Vec<u64>),
}

impl LevelWords<'_> {
    #[inline]
    fn as_slice(&self) -> &[u64] {
        match self {
            Self::Borrowed(s) => s,
            Self::Owned(v) => v.as_slice(),
        }
    }

    #[inline]
    const fn is_zero_copy(&self) -> bool {
        matches!(self, Self::Borrowed(_))
    }
}

/// Validated reader over a Section 9 (`BLOCK_JOIN_META`) binary payload.
#[derive(Debug, Clone)]
pub struct BlockJoinReader<'a> {
    doc_count: u32,
    levels: Vec<LevelWords<'a>>,
    level_offsets: Vec<usize>,
    sort_spec: Option<IndexSortSpec>,
}

impl<'a> BlockJoinReader<'a> {
    /// Decodes and fully validates a Section 9 (`QBJ1`) payload.
    pub fn open(bytes: &'a [u8]) -> Result<Self, BlockJoinError> {
        let min_len = BLOCK_JOIN_HEADER_LEN + BLOCK_JOIN_TRAILER_LEN;
        if bytes.len() < min_len {
            return Err(BlockJoinError::Truncated {
                expected: min_len,
                available: bytes.len(),
            });
        }

        let magic: [u8; 4] = bytes[0..4].try_into().expect("4-byte magic");
        if magic != BLOCK_JOIN_MAGIC {
            return Err(BlockJoinError::BadMagic { found: magic });
        }

        let version = u16::from_le_bytes([bytes[4], bytes[5]]);
        if version != BLOCK_JOIN_FORMAT_VERSION {
            return Err(BlockJoinError::UnsupportedVersion { version });
        }

        let stored_crc = u32::from_le_bytes([bytes[60], bytes[61], bytes[62], bytes[63]]);
        let actual_crc = crc32c(&bytes[..HEADER_CRC_PREFIX_LEN]);
        if stored_crc != actual_crc {
            return Err(BlockJoinError::HeaderCrcMismatch {
                expected: stored_crc,
                actual: actual_crc,
            });
        }

        let flags = u16::from_le_bytes([bytes[6], bytes[7]]);
        if (flags & !BLOCK_JOIN_KNOWN_FLAGS_MASK) != 0 {
            return Err(BlockJoinError::UnknownFlags { flags });
        }

        if bytes[14..16] != [0u8; 2] || bytes[32..60].iter().any(|&b| b != 0) {
            return Err(BlockJoinError::NonZeroReserved);
        }

        let doc_count = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
        if doc_count > MAX_QSEG_DOC_COUNT {
            return Err(BlockJoinError::InvalidDocCount {
                reason: format!("doc_count ({doc_count}) exceeds i32::MAX ({MAX_QSEG_DOC_COUNT})"),
            });
        }
        let level_count = u16::from_le_bytes([bytes[12], bytes[13]]) as usize;
        let sort_spec_offset =
            u32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]) as usize;
        let sort_spec_len =
            u32::from_le_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]) as usize;
        let levels_offset =
            u32::from_le_bytes([bytes[24], bytes[25], bytes[26], bytes[27]]) as usize;
        let header_total_len = u32::from_le_bytes([bytes[28], bytes[29], bytes[30], bytes[31]]);

        if header_total_len as usize != bytes.len() {
            return Err(BlockJoinError::LengthMismatch {
                header_len: header_total_len,
                actual_len: bytes.len(),
            });
        }

        let payload_end = bytes.len() - BLOCK_JOIN_TRAILER_LEN;
        let stored_xxh3 = u64::from_le_bytes(
            bytes[payload_end..]
                .try_into()
                .expect("8-byte trailer checksum"),
        );
        let actual_xxh3 = xxh3_64(&bytes[..payload_end]);
        if stored_xxh3 != actual_xxh3 {
            return Err(BlockJoinError::TrailerChecksumMismatch {
                expected: stored_xxh3,
                actual: actual_xxh3,
            });
        }

        if levels_offset != BLOCK_JOIN_HEADER_LEN {
            return Err(BlockJoinError::InvalidLevelEntry {
                level: 0,
                reason: format!(
                    "expected levels_offset={BLOCK_JOIN_HEADER_LEN}, got {levels_offset}"
                ),
            });
        }
        let dir_end = levels_offset + level_count * BLOCK_JOIN_LEVEL_ENTRY_LEN;
        if dir_end > payload_end {
            return Err(BlockJoinError::Truncated {
                expected: dir_end + BLOCK_JOIN_TRAILER_LEN,
                available: bytes.len(),
            });
        }

        let sort_spec = if (flags & BLOCK_JOIN_FLAG_HAS_SORT_SPEC) != 0 {
            let end = sort_spec_offset.checked_add(sort_spec_len).ok_or_else(|| {
                BlockJoinError::InvalidSortSpec {
                    reason: "sort_spec bounds overflow".to_owned(),
                }
            })?;
            if sort_spec_offset < dir_end || end > payload_end || sort_spec_len == 0 {
                return Err(BlockJoinError::InvalidSortSpec {
                    reason: format!(
                        "invalid sort_spec bounds offset={sort_spec_offset}, len={sort_spec_len}"
                    ),
                });
            }
            let spec =
                IndexSortSpec::decode_binary(&bytes[sort_spec_offset..end]).map_err(|err| {
                    BlockJoinError::InvalidSortSpec {
                        reason: err.to_string(),
                    }
                })?;
            Some(spec)
        } else {
            if sort_spec_offset != 0 || sort_spec_len != 0 {
                return Err(BlockJoinError::InvalidSortSpec {
                    reason: "sort_spec offset/len must be 0 when HAS_SORT_SPEC flag is unset"
                        .to_owned(),
                });
            }
            None
        };

        let expected_logical_words = words_for_bits(doc_count);
        let expected_stride = aligned_bitset_bytes(doc_count);
        let aligned_words_count = expected_stride / 8;

        let mut levels = Vec::with_capacity(level_count);
        let mut level_offsets = Vec::with_capacity(level_count);
        let tail_mask = tail_word_mask(doc_count);

        for level_idx in 0..level_count {
            let e_off = levels_offset + level_idx * BLOCK_JOIN_LEVEL_ENTRY_LEN;
            let entry_level = u32::from_le_bytes([
                bytes[e_off],
                bytes[e_off + 1],
                bytes[e_off + 2],
                bytes[e_off + 3],
            ]) as usize;
            let word_count = u32::from_le_bytes([
                bytes[e_off + 4],
                bytes[e_off + 5],
                bytes[e_off + 6],
                bytes[e_off + 7],
            ]) as usize;
            let bitset_offset = u32::from_le_bytes([
                bytes[e_off + 8],
                bytes[e_off + 9],
                bytes[e_off + 10],
                bytes[e_off + 11],
            ]) as usize;
            let stored_parent_count = u32::from_le_bytes([
                bytes[e_off + 12],
                bytes[e_off + 13],
                bytes[e_off + 14],
                bytes[e_off + 15],
            ]);

            if entry_level != level_idx {
                return Err(BlockJoinError::InvalidLevelEntry {
                    level: level_idx,
                    reason: format!("expected level_index {level_idx}, got {entry_level}"),
                });
            }
            if word_count != expected_logical_words {
                return Err(BlockJoinError::InvalidLevelEntry {
                    level: level_idx,
                    reason: format!(
                        "expected {expected_logical_words} logical words, got {word_count}"
                    ),
                });
            }
            if !bitset_offset.is_multiple_of(BLOCK_JOIN_BITSET_ALIGN) {
                return Err(BlockJoinError::InvalidLevelEntry {
                    level: level_idx,
                    reason: format!(
                        "bitset_offset {bitset_offset} is not {BLOCK_JOIN_BITSET_ALIGN}B aligned"
                    ),
                });
            }
            let end = bitset_offset + expected_stride;
            if bitset_offset < dir_end || end > payload_end {
                return Err(BlockJoinError::InvalidLevelEntry {
                    level: level_idx,
                    reason: format!(
                        "bitset span [{bitset_offset}..{end}) out of bounds [dir_end={dir_end}, payload_end={payload_end})"
                    ),
                });
            }

            let raw_slice = &bytes[bitset_offset..end];

            // Validate zeroed tail bits and zeroed 64B alignment padding words.
            let mut popcount = 0u32;
            for w_idx in 0..aligned_words_count {
                let p = w_idx * 8;
                let w = u64::from_le_bytes(raw_slice[p..p + 8].try_into().expect("8B word"));
                if w_idx < expected_logical_words {
                    if w_idx + 1 == expected_logical_words {
                        let dirty = w & !tail_mask;
                        if dirty != 0 {
                            return Err(BlockJoinError::NonZeroTailBits {
                                level: level_idx,
                                dirty_bits: dirty,
                            });
                        }
                    }
                    popcount += w.count_ones();
                } else if w != 0 {
                    return Err(BlockJoinError::NonZeroPaddingWord {
                        level: level_idx,
                        word_idx: w_idx,
                        value: w,
                    });
                }
            }

            if popcount != stored_parent_count {
                return Err(BlockJoinError::ParentCountMismatch {
                    level: level_idx,
                    expected: stored_parent_count,
                    actual: popcount,
                });
            }

            // Use zero-copy borrow when target is LE and slice is 8B-aligned.
            let level_words = if cfg!(target_endian = "little") {
                match bytemuck::try_cast_slice::<u8, u64>(&raw_slice[..expected_logical_words * 8])
                {
                    Ok(borrowed) => LevelWords::Borrowed(borrowed),
                    Err(_) => {
                        LevelWords::Owned(decode_words_owned(raw_slice, expected_logical_words))
                    }
                }
            } else {
                LevelWords::Owned(decode_words_owned(raw_slice, expected_logical_words))
            };

            levels.push(level_words);
            level_offsets.push(bitset_offset);
        }

        Ok(Self {
            doc_count,
            levels,
            level_offsets,
            sort_spec,
        })
    }

    /// Opens Section 9 (`BLOCK_JOIN_META`) from a [`QsegReader`], validating `doc_count` parity.
    pub fn open_from_qseg(qseg: &'a QsegReader) -> Result<Self, BlockJoinError> {
        let bytes = qseg
            .section_bytes(SectionKind::BlockJoinMeta)
            .ok_or(BlockJoinError::MissingSection)?;
        let reader = Self::open(bytes)?;
        if reader.doc_count != qseg.doc_count() {
            return Err(BlockJoinError::InvalidDocCount {
                reason: format!(
                    "section doc_count ({}) != segment doc_count ({})",
                    reader.doc_count,
                    qseg.doc_count()
                ),
            });
        }
        Ok(reader)
    }

    /// Total document count covered by this Section 9 metadata.
    #[must_use]
    #[inline]
    pub const fn doc_count(&self) -> u32 {
        self.doc_count
    }

    /// Number of persisted nesting levels (`>= 1` for non-empty Block-Join segments).
    #[must_use]
    #[inline]
    pub fn level_count(&self) -> usize {
        self.levels.len()
    }

    /// Byte offset of `level`'s 64B-aligned `parent_bitset` inside the section payload.
    #[must_use]
    #[inline]
    pub fn level_bitset_offset(&self, level: usize) -> Option<usize> {
        self.level_offsets.get(level).copied()
    }

    /// Returns `true` if `level`'s `parent_bitset` words are borrowed zero-copy.
    #[must_use]
    #[inline]
    pub fn is_level_zero_copy(&self, level: usize) -> bool {
        self.levels.get(level).is_some_and(LevelWords::is_zero_copy)
    }

    /// Returns the optional [`IndexSortSpec`] persisted inside Section 9.
    #[must_use]
    #[inline]
    pub const fn index_sort_spec(&self) -> Option<&IndexSortSpec> {
        self.sort_spec.as_ref()
    }

    /// Returns a [`ParentBitset`] view for `level` (`0` = root parents).
    #[must_use]
    pub fn parent_bitset(&self, level: usize) -> Option<ParentBitset<'_>> {
        let words = self.levels.get(level)?.as_slice();
        ParentBitset::from_words(words, self.doc_count).ok()
    }

    /// O(1) `tzcnt` lookup returning the owning parent `doc_id >= child_doc` at `level`.
    #[must_use]
    #[inline]
    pub fn next_parent(&self, level: usize, child_doc: u32) -> Option<u32> {
        self.parent_bitset(level)?.parent_of(child_doc)
    }

    /// Returns the inclusive child range for `parent_doc` at `level`, or `None` if not a parent
    /// or if it has zero children.
    #[must_use]
    #[inline]
    pub fn child_range(&self, level: usize, parent_doc: u32) -> Option<RangeInclusive<u32>> {
        self.parent_bitset(level)?.children_range(parent_doc)
    }

    /// Returns the full atomic block range `[prev_parent + 1 ..= parent_doc]` at `level`.
    #[must_use]
    #[inline]
    pub fn block_range(&self, level: usize, parent_doc: u32) -> Option<RangeInclusive<u32>> {
        self.parent_bitset(level)?.block_range(parent_doc)
    }
}

fn decode_words_owned(raw_slice: &[u8], count: usize) -> Vec<u64> {
    let mut words = Vec::with_capacity(count);
    for w_idx in 0..count {
        let p = w_idx * 8;
        words.push(u64::from_le_bytes(
            raw_slice[p..p + 8].try_into().expect("8B word"),
        ));
    }
    words
}

/// Fail-closed scoped view over Section 9 (`BLOCK_JOIN_META`) enforcing
/// `EffectiveLiveDocs = live_docs & dls` on every parent/child visibility query
///.
#[derive(Debug, Clone)]
pub struct ScopedBlockJoin<'a> {
    reader: BlockJoinReader<'a>,
    live_docs: EffectiveLiveDocs<'a>,
}

impl<'a> ScopedBlockJoin<'a> {
    #[inline]
    pub(crate) const fn new(reader: BlockJoinReader<'a>, live_docs: EffectiveLiveDocs<'a>) -> Self {
        Self { reader, live_docs }
    }

    /// Returns the effective live-doc mask (`live_docs & dls_bitset`) bound to this view.
    #[inline]
    #[must_use]
    pub fn effective_live_docs(&self) -> EffectiveLiveDocs<'a> {
        self.live_docs.clone()
    }

    /// Number of persisted nesting levels (`0` = root parents).
    #[inline]
    #[must_use]
    pub fn level_count(&self) -> usize {
        self.reader.level_count()
    }

    /// Returns the optional [`IndexSortSpec`] persisted inside Section 9.
    #[inline]
    #[must_use]
    pub const fn index_sort_spec(&self) -> Option<&IndexSortSpec> {
        self.reader.index_sort_spec()
    }

    /// Returns the structural [`ParentBitset`] for `level` (`0` = root parents).
    #[inline]
    #[must_use]
    pub fn parent_bitset(&self, level: usize) -> Option<ParentBitset<'_>> {
        self.reader.parent_bitset(level)
    }

    /// Returns `true` if `parent_doc` is a parent bit at `level` AND visible under
    /// `EffectiveLiveDocs`.
    #[must_use]
    pub fn is_parent_live(&self, level: usize, parent_doc: u32) -> bool {
        self.reader
            .parent_bitset(level)
            .is_some_and(|pb| pb.is_parent(parent_doc) && self.live_docs.is_live(parent_doc))
    }

    /// Finds the owning parent `doc_id >= child_doc` at `level`, failing closed (`None`) if
    /// either `child_doc` or its owning parent is tombstoned or excluded by DLS.
    #[must_use]
    pub fn next_live_parent(&self, level: usize, child_doc: u32) -> Option<u32> {
        if !self.live_docs.is_live(child_doc) {
            return None;
        }
        let parent = self.reader.next_parent(level, child_doc)?;
        self.live_docs.is_live(parent).then_some(parent)
    }

    /// Returns the inclusive child range for a live/permitted `parent_doc` at `level`.
    /// Returns `None` if the parent is tombstoned, excluded by DLS, not a parent, or childless.
    #[must_use]
    pub fn child_range(&self, level: usize, parent_doc: u32) -> Option<RangeInclusive<u32>> {
        if !self.is_parent_live(level, parent_doc) {
            return None;
        }
        self.reader.child_range(level, parent_doc)
    }

    /// Returns all live, DLS-permitted child docIDs belonging to `parent_doc` at `level`.
    /// Returns an empty `Vec` if the parent itself is deleted or denied by DLS.
    #[must_use]
    pub fn live_children(&self, level: usize, parent_doc: u32) -> Vec<u32> {
        let Some(range) = self.child_range(level, parent_doc) else {
            return Vec::new();
        };
        range
            .filter(|&child| self.live_docs.is_live(child))
            .collect()
    }

    /// Returns a zero-copy clone of the raw payload words as `Cow<[u64]>` for diagnostics.
    #[must_use]
    pub fn level_words_cow(&self, level: usize) -> Option<Cow<'_, [u64]>> {
        Some(match self.reader.levels.get(level)? {
            LevelWords::Borrowed(s) => Cow::Borrowed(s),
            LevelWords::Owned(v) => Cow::Borrowed(v.as_slice()),
        })
    }
}
