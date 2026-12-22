//! Overflow-proof 2-level relative-offset Block-Max WAND (BMW) skip-list.
//!
//! Layout:
//! - **Level 1 (every `32` blocks = `4,096` postings):** stores `last_doc_id: u32`,
//!   `l0_offset: u64`, 64-bit `posting_base_offset: u64` (so segments `> 4 GiB` never overflow),
//!   and the merged Pareto [`ImpactFrontier`] (`superblock_impacts`).
//! - **Level 0 (every posting block):** stores `last_doc_id: u32`, 32-bit
//!   `rel_block_offset: u32` relative to its parent L1 entry's `posting_base_offset: u64`, and the
//!   block's Pareto [`ImpactFrontier`].
//!
//! Opening a [`SkipListReader`] eagerly decodes only the 25-byte header and compact L1 table; L0
//! superblocks are decoded lazily on demand and cached one superblock at a time.

use core::fmt;

use quorix_common::QuorixError;

use crate::postings::bp128::BLOCK_LEN;
use crate::postings::impacts::{Impact, ImpactError, ImpactFrontier};
use crate::postings::varint::{VarintError, decode_varint_u32, encode_varint_u32};
use crate::qseg::MAX_QSEG_DOC_COUNT;

/// Number of posting blocks grouped under each Level-1 superblock (`32 * 128 = 4,096` postings).
pub const L1_SUPERBLOCK_BLOCKS: usize = 32;

/// Nominal posting count per full Level-1 superblock (`32 * 128 = 4,096`).
pub const L1_SUPERBLOCK_DOCS: usize = L1_SUPERBLOCK_BLOCKS * BLOCK_LEN;

/// Wire format version for the 2-level BMW skip-list header.
pub const SKIP_FORMAT_VERSION: u8 = 1;

/// Fixed byte length of the Little-Endian skip-list header (`1 + 4 + 4 + 8 + 8`).
pub const SKIP_HEADER_LEN: usize = 25;

/// Level-1 superblock skip entry covering up to [`L1_SUPERBLOCK_BLOCKS`] posting blocks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct L1SkipEntry {
    /// Last (maximum) docID present in this superblock.
    pub last_doc_id: u32,
    /// Byte offset of this superblock's L0 group from the start of the skip-list buffer.
    pub l0_offset: u64,
    /// Absolute 64-bit posting section offset of the first block in this superblock.
    pub posting_base_offset: u64,
    /// Merged Pareto impact frontier dominating all child L0 blocks in this superblock.
    pub superblock_impacts: ImpactFrontier,
}

/// Level-0 skip entry describing a single posting block (`SIMD_BP128` or trailing `VINT_TAIL`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct L0SkipEntry {
    /// Last (maximum) docID present in this posting block.
    pub last_doc_id: u32,
    /// Byte offset relative to the parent [`L1SkipEntry::posting_base_offset`].
    pub rel_block_offset: u32,
    /// Pareto impact frontier dominating all `(tf, norm)` pairs in this posting block.
    pub impacts: ImpactFrontier,
}

/// Resolved Level-0 skip window returned by [`SkipListReader::advance_shallow`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SkipWindow<'a> {
    /// Inclusive upper-bound docID of this block (`last_doc_id`).
    pub up_to: u32,
    /// Zero-based global block index within the term's posting list.
    pub block_index: usize,
    /// Resolved 64-bit absolute posting offset (`posting_base_offset + rel_block_offset`).
    pub absolute_posting_offset: u64,
    /// Borrowed Pareto impact slice for this block.
    pub impacts: &'a [Impact],
}

/// Coarse Level-1 superblock window returned without decoding any Level-0 entries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SuperblockWindow<'a> {
    /// Inclusive upper-bound docID of this superblock (`last_doc_id`).
    pub up_to: u32,
    /// Zero-based Level-1 superblock index.
    pub superblock_index: usize,
    /// Absolute 64-bit posting offset of the first block in this superblock.
    pub posting_base_offset: u64,
    /// Borrowed superblock Pareto impact slice.
    pub impacts: &'a [Impact],
}

/// Input record describing one encoded posting block passed to [`encode_skip_list`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SkipBlockRecord {
    /// Last (maximum) docID present in this posting block (`<= i32::MAX`).
    pub last_doc_id: u32,
    /// Absolute 64-bit posting offset of this block (including any `virtual_base_offset`).
    pub absolute_posting_offset: u64,
    /// Canonical Pareto impact frontier for this block.
    pub impacts: ImpactFrontier,
}

/// Errors produced by skip-list encoding, decoding, or offset resolution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SkipListError {
    /// Attempted to encode an empty slice of block records.
    EmptyBlocks,
    /// Header version byte did not match [`SKIP_FORMAT_VERSION`].
    UnsupportedVersion {
        /// Version byte observed.
        version: u8,
    },
    /// Skip-list input slice was truncated or shorter than recorded length.
    UnexpectedEof,
    /// Header fields violated bounds or internal consistency checks.
    CorruptHeader {
        /// Human-readable reason.
        reason: &'static str,
    },
    /// Encoded block or superblock count exceeded `u32::MAX`.
    CountOverflow,
    /// A block's `last_doc_id` exceeded `i32::MAX` or was not strictly ascending.
    InvalidDocOrder,
    /// Posting offsets were not strictly ascending.
    InvalidPostingOffsetOrder,
    /// L0 relative offset exceeded `u32::MAX` relative to its parent L1 `posting_base_offset`.
    RelativeOffsetOverflow,
    /// `posting_base_offset + rel_block_offset` overflowed `u64`.
    AbsoluteOffsetOverflow,
    /// Resolved absolute posting offset fell below `virtual_base_offset` or exceeded `usize::MAX`.
    InvalidVirtualOffset {
        /// Absolute offset requested.
        absolute_offset: u64,
        /// Configured virtual base offset.
        virtual_base_offset: u64,
    },
    /// Nested varint decoding failure.
    Varint(VarintError),
    /// Nested impact frontier decoding failure.
    Impact(ImpactError),
    /// L1 or L0 entry violated invariants (order, trailing bytes, or Pareto dominance).
    CorruptEntry {
        /// Human-readable reason.
        reason: &'static str,
    },
}

impl fmt::Display for SkipListError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyBlocks => f.write_str("skip list requires at least one block record"),
            Self::UnsupportedVersion { version } => {
                write!(f, "unsupported skip-list format version {version}")
            }
            Self::UnexpectedEof => f.write_str("unexpected EOF while decoding skip list"),
            Self::CorruptHeader { reason } => write!(f, "corrupt skip-list header: {reason}"),
            Self::CountOverflow => f.write_str("skip-list block count overflowed u32"),
            Self::InvalidDocOrder => f.write_str(
                "skip-list last_doc_id values must be strictly ascending and <= i32::MAX",
            ),
            Self::InvalidPostingOffsetOrder => {
                f.write_str("skip-list posting offsets must be strictly ascending")
            }
            Self::RelativeOffsetOverflow => {
                f.write_str("L0 rel_block_offset exceeded u32::MAX within a superblock")
            }
            Self::AbsoluteOffsetOverflow => {
                f.write_str("posting_base_offset + rel_block_offset overflowed u64")
            }
            Self::InvalidVirtualOffset {
                absolute_offset,
                virtual_base_offset,
            } => write!(
                f,
                "posting offset {absolute_offset} is invalid for virtual_base_offset {virtual_base_offset}"
            ),
            Self::Varint(err) => write!(f, "skip-list varint error: {err}"),
            Self::Impact(err) => write!(f, "skip-list impact error: {err}"),
            Self::CorruptEntry { reason } => write!(f, "corrupt skip-list entry: {reason}"),
        }
    }
}

impl std::error::Error for SkipListError {}

impl From<VarintError> for SkipListError {
    fn from(err: VarintError) -> Self {
        Self::Varint(err)
    }
}

impl From<ImpactError> for SkipListError {
    fn from(err: ImpactError) -> Self {
        Self::Impact(err)
    }
}

impl From<SkipListError> for QuorixError {
    fn from(err: SkipListError) -> Self {
        match err {
            SkipListError::EmptyBlocks | SkipListError::CountOverflow => Self::IllegalArgument {
                reason: err.to_string(),
            },
            other => Self::StorageCorruption {
                reason: other.to_string(),
                caused_by: None,
            },
        }
    }
}

/// Encodes a 2-level overflow-proof BMW skip-list for `blocks` into `out`.
///
/// Validates all records before appending to `out`. Returns the exact number of bytes written.
pub fn encode_skip_list(
    blocks: &[SkipBlockRecord],
    out: &mut Vec<u8>,
) -> Result<usize, SkipListError> {
    if blocks.is_empty() {
        return Err(SkipListError::EmptyBlocks);
    }
    let total_blocks = u32::try_from(blocks.len()).map_err(|_| SkipListError::CountOverflow)?;

    let mut prev_doc: Option<u32> = None;
    let mut prev_offset: Option<u64> = None;
    for block in blocks {
        if block.last_doc_id > MAX_QSEG_DOC_COUNT {
            return Err(SkipListError::InvalidDocOrder);
        }
        if prev_doc.is_some_and(|p| block.last_doc_id <= p) {
            return Err(SkipListError::InvalidDocOrder);
        }
        if prev_offset.is_some_and(|p| block.absolute_posting_offset <= p) {
            return Err(SkipListError::InvalidPostingOffsetOrder);
        }
        if !block.impacts.verify_invariants() {
            return Err(SkipListError::CorruptEntry {
                reason: "input block impact frontier violated canonical invariants",
            });
        }
        prev_doc = Some(block.last_doc_id);
        prev_offset = Some(block.absolute_posting_offset);
    }

    let l1_count_usize = blocks.len().div_ceil(L1_SUPERBLOCK_BLOCKS);
    let l1_count = u32::try_from(l1_count_usize).map_err(|_| SkipListError::CountOverflow)?;

    let mut l1_entries = Vec::with_capacity(l1_count_usize);
    let mut l0_rel_offsets = Vec::with_capacity(l1_count_usize);
    let mut l0_buf = Vec::new();

    for chunk in blocks.chunks(L1_SUPERBLOCK_BLOCKS) {
        let posting_base_offset = chunk[0].absolute_posting_offset;
        let last_doc_id = chunk[chunk.len() - 1].last_doc_id;
        let l0_rel_offset = l0_buf.len() as u64;
        let mut superblock_impacts = ImpactFrontier::new();

        let mut prev_l0_doc = 0_u32;
        let mut prev_l0_rel = 0_u32;
        for (local_idx, block) in chunk.iter().enumerate() {
            let rel_u64 = block.absolute_posting_offset - posting_base_offset;
            let rel_block_offset =
                u32::try_from(rel_u64).map_err(|_| SkipListError::RelativeOffsetOverflow)?;
            if local_idx == 0 {
                encode_varint_u32(block.last_doc_id, &mut l0_buf);
                encode_varint_u32(rel_block_offset, &mut l0_buf);
            } else {
                encode_varint_u32(block.last_doc_id - prev_l0_doc, &mut l0_buf);
                encode_varint_u32(rel_block_offset - prev_l0_rel, &mut l0_buf);
            }
            block.impacts.encode(&mut l0_buf);
            superblock_impacts.merge(&block.impacts);
            prev_l0_doc = block.last_doc_id;
            prev_l0_rel = rel_block_offset;
        }

        l0_rel_offsets.push(l0_rel_offset);
        l1_entries.push(L1SkipEntry {
            last_doc_id,
            l0_offset: 0, // filled once exact L1 byte size is known
            posting_base_offset,
            superblock_impacts,
        });
    }

    let mut l1_len = 0_u64;
    for entry in &l1_entries {
        l1_len = l1_len
            .checked_add(4 + 8 + 8 + entry.superblock_impacts.encoded_len() as u64)
            .ok_or(SkipListError::AbsoluteOffsetOverflow)?;
    }

    let l0_region_offset = (SKIP_HEADER_LEN as u64)
        .checked_add(l1_len)
        .ok_or(SkipListError::AbsoluteOffsetOverflow)?;
    let skip_total_len = l0_region_offset
        .checked_add(l0_buf.len() as u64)
        .ok_or(SkipListError::AbsoluteOffsetOverflow)?;

    for (entry, rel_off) in l1_entries.iter_mut().zip(l0_rel_offsets) {
        entry.l0_offset = l0_region_offset
            .checked_add(rel_off)
            .ok_or(SkipListError::AbsoluteOffsetOverflow)?;
    }

    let start = out.len();
    let total_usize =
        usize::try_from(skip_total_len).map_err(|_| SkipListError::AbsoluteOffsetOverflow)?;
    out.reserve(total_usize);

    out.push(SKIP_FORMAT_VERSION);
    out.extend_from_slice(&l1_count.to_le_bytes());
    out.extend_from_slice(&total_blocks.to_le_bytes());
    out.extend_from_slice(&l0_region_offset.to_le_bytes());
    out.extend_from_slice(&skip_total_len.to_le_bytes());

    for entry in &l1_entries {
        out.extend_from_slice(&entry.last_doc_id.to_le_bytes());
        out.extend_from_slice(&entry.l0_offset.to_le_bytes());
        out.extend_from_slice(&entry.posting_base_offset.to_le_bytes());
        entry.superblock_impacts.encode(out);
    }

    out.extend_from_slice(&l0_buf);
    debug_assert_eq!(out.len() - start, total_usize);
    Ok(out.len() - start)
}

/// Zero-copy 2-level BMW skip-list reader with lazy single-superblock L0 decoding cache.
#[derive(Debug, Clone)]
pub struct SkipListReader<'a> {
    data: &'a [u8],
    virtual_base_offset: u64,
    total_blocks: usize,
    l1_entries: Vec<L1SkipEntry>,
    cached_l1_idx: Option<usize>,
    cached_l0: Vec<L0SkipEntry>,
    l0_decode_count: usize,
}

impl<'a> SkipListReader<'a> {
    /// Opens a skip-list buffer anchored at `virtual_base_offset = 0`.
    pub fn open(bytes: &'a [u8]) -> Result<Self, SkipListError> {
        Self::open_with_virtual_base(bytes, 0)
    }

    /// Opens a skip-list buffer whose section bytes start at `virtual_base_offset`.
    ///
    /// Eagerly parses and validates only the header and Level-1 table. Level-0 superblocks are
    /// decoded lazily when [`Self::advance_shallow`] or [`Self::l0_entries_for_superblock`] is
    /// called.
    pub fn open_with_virtual_base(
        bytes: &'a [u8],
        virtual_base_offset: u64,
    ) -> Result<Self, SkipListError> {
        if bytes.len() < SKIP_HEADER_LEN {
            return Err(SkipListError::UnexpectedEof);
        }

        let version = bytes[0];
        if version != SKIP_FORMAT_VERSION {
            return Err(SkipListError::UnsupportedVersion { version });
        }

        let l1_count = u32::from_le_bytes(bytes[1..5].try_into().expect("exact l1_count slice"));
        let total_blocks_u32 =
            u32::from_le_bytes(bytes[5..9].try_into().expect("exact total_blocks slice"));
        let l0_region_offset = u64::from_le_bytes(
            bytes[9..17]
                .try_into()
                .expect("exact l0_region_offset slice"),
        );
        let skip_total_len = u64::from_le_bytes(
            bytes[17..25]
                .try_into()
                .expect("exact skip_total_len slice"),
        );

        if l1_count == 0 || total_blocks_u32 == 0 {
            return Err(SkipListError::CorruptHeader {
                reason: "l1_count and total_blocks must be >= 1",
            });
        }
        let total_blocks =
            usize::try_from(total_blocks_u32).map_err(|_| SkipListError::CorruptHeader {
                reason: "total_blocks exceeds usize",
            })?;
        let expected_l1_count = total_blocks.div_ceil(L1_SUPERBLOCK_BLOCKS);
        if l1_count as usize != expected_l1_count {
            return Err(SkipListError::CorruptHeader {
                reason: "l1_count does not match ceil(total_blocks / 32)",
            });
        }

        if l0_region_offset < SKIP_HEADER_LEN as u64 || skip_total_len < l0_region_offset {
            return Err(SkipListError::CorruptHeader {
                reason: "invalid l0_region_offset or skip_total_len",
            });
        }
        let total_len_usize =
            usize::try_from(skip_total_len).map_err(|_| SkipListError::CorruptHeader {
                reason: "skip_total_len exceeds usize",
            })?;
        if bytes.len() < total_len_usize {
            return Err(SkipListError::UnexpectedEof);
        }
        let data = &bytes[..total_len_usize];

        let mut pos = SKIP_HEADER_LEN;
        let l0_region_usize =
            usize::try_from(l0_region_offset).map_err(|_| SkipListError::CorruptHeader {
                reason: "l0_region_offset exceeds usize",
            })?;
        let mut l1_entries = Vec::with_capacity(expected_l1_count);
        let mut prev_doc: Option<u32> = None;
        let mut prev_l0_off: Option<u64> = None;
        let mut prev_base_off: Option<u64> = None;

        for idx in 0..expected_l1_count {
            if pos + 20 > l0_region_usize {
                return Err(SkipListError::CorruptEntry {
                    reason: "L1 entry extends past l0_region_offset",
                });
            }
            let last_doc_id =
                u32::from_le_bytes(data[pos..pos + 4].try_into().expect("exact last_doc_id"));
            let l0_offset =
                u64::from_le_bytes(data[pos + 4..pos + 12].try_into().expect("exact l0_offset"));
            let posting_base_offset = u64::from_le_bytes(
                data[pos + 12..pos + 20]
                    .try_into()
                    .expect("exact posting_base_offset"),
            );
            pos += 20;

            if last_doc_id > MAX_QSEG_DOC_COUNT {
                return Err(SkipListError::InvalidDocOrder);
            }
            if prev_doc.is_some_and(|p| last_doc_id <= p) {
                return Err(SkipListError::InvalidDocOrder);
            }
            if idx == 0 {
                if l0_offset != l0_region_offset {
                    return Err(SkipListError::CorruptEntry {
                        reason: "first L1 entry l0_offset must equal l0_region_offset",
                    });
                }
            } else if prev_l0_off.is_some_and(|p| l0_offset <= p) {
                return Err(SkipListError::CorruptEntry {
                    reason: "L1 l0_offset values must be strictly ascending",
                });
            }
            if l0_offset >= skip_total_len {
                return Err(SkipListError::CorruptEntry {
                    reason: "L1 l0_offset must be strictly less than skip_total_len",
                });
            }
            if posting_base_offset < virtual_base_offset {
                return Err(SkipListError::InvalidVirtualOffset {
                    absolute_offset: posting_base_offset,
                    virtual_base_offset,
                });
            }
            if prev_base_off.is_some_and(|p| posting_base_offset <= p) {
                return Err(SkipListError::InvalidPostingOffsetOrder);
            }

            let (superblock_impacts, used) = ImpactFrontier::decode(&data[pos..l0_region_usize])?;
            pos += used;

            prev_doc = Some(last_doc_id);
            prev_l0_off = Some(l0_offset);
            prev_base_off = Some(posting_base_offset);

            l1_entries.push(L1SkipEntry {
                last_doc_id,
                l0_offset,
                posting_base_offset,
                superblock_impacts,
            });
        }

        if pos != l0_region_usize {
            return Err(SkipListError::CorruptHeader {
                reason: "L1 entries did not consume exact l0_region_offset prefix",
            });
        }

        Ok(Self {
            data,
            virtual_base_offset,
            total_blocks,
            l1_entries,
            cached_l1_idx: None,
            cached_l0: Vec::new(),
            l0_decode_count: 0,
        })
    }

    /// Returns the configured virtual base offset.
    #[must_use]
    #[inline]
    pub const fn virtual_base_offset(&self) -> u64 {
        self.virtual_base_offset
    }

    /// Converts an absolute 64-bit posting offset into a local slice offset.
    pub fn local_posting_offset(
        &self,
        absolute_posting_offset: u64,
    ) -> Result<usize, SkipListError> {
        let local = absolute_posting_offset
            .checked_sub(self.virtual_base_offset)
            .ok_or(SkipListError::InvalidVirtualOffset {
                absolute_offset: absolute_posting_offset,
                virtual_base_offset: self.virtual_base_offset,
            })?;
        usize::try_from(local).map_err(|_| SkipListError::InvalidVirtualOffset {
            absolute_offset: absolute_posting_offset,
            virtual_base_offset: self.virtual_base_offset,
        })
    }

    /// Returns all parsed Level-1 superblock entries.
    #[must_use]
    #[inline]
    pub fn l1_entries(&self) -> &[L1SkipEntry] {
        &self.l1_entries
    }

    /// Returns the total number of posting blocks covered by this skip list.
    #[must_use]
    #[inline]
    pub const fn total_blocks(&self) -> usize {
        self.total_blocks
    }

    /// Returns the maximum docID covered by this skip list.
    #[must_use]
    #[inline]
    pub fn max_doc_id(&self) -> u32 {
        self.l1_entries[self.l1_entries.len() - 1].last_doc_id
    }

    /// Returns the exact encoded byte length of this skip list.
    #[must_use]
    #[inline]
    pub const fn encoded_len(&self) -> usize {
        self.data.len()
    }

    /// Returns how many times an L0 superblock group has been decoded from wire bytes.
    #[must_use]
    #[inline]
    pub const fn decoded_l0_superblock_count(&self) -> usize {
        self.l0_decode_count
    }

    /// Returns the coarse Level-1 superblock window containing `target` without decoding any L0 data.
    #[must_use]
    #[inline]
    pub fn superblock_window_for(&self, target: u32) -> Option<SuperblockWindow<'_>> {
        let idx = self
            .l1_entries
            .partition_point(|entry| entry.last_doc_id < target);
        let entry = self.l1_entries.get(idx)?;
        Some(SuperblockWindow {
            up_to: entry.last_doc_id,
            superblock_index: idx,
            posting_base_offset: entry.posting_base_offset,
            impacts: entry.superblock_impacts.as_slice(),
        })
    }

    /// Returns the coarse Level-1 Pareto impact frontier containing `target` without decoding L0.
    #[must_use]
    #[inline]
    pub fn superblock_impacts_for(&self, target: u32) -> Option<&[Impact]> {
        self.superblock_window_for(target).map(|w| w.impacts)
    }

    /// Advances shallowly to the first block whose `last_doc_id >= target`.
    ///
    /// Decodes at most the single matching L0 superblock and caches it for subsequent queries.
    pub fn advance_shallow(
        &mut self,
        target: u32,
    ) -> Result<Option<SkipWindow<'_>>, SkipListError> {
        let l1_idx = self
            .l1_entries
            .partition_point(|entry| entry.last_doc_id < target);
        if l1_idx >= self.l1_entries.len() {
            return Ok(None);
        }
        self.ensure_l0_loaded(l1_idx)?;
        let local_idx = self
            .cached_l0
            .partition_point(|entry| entry.last_doc_id < target);
        if local_idx >= self.cached_l0.len() {
            return Err(SkipListError::CorruptEntry {
                reason: "L0 group missing docID covered by parent L1 last_doc_id",
            });
        }
        self.build_window(l1_idx, local_idx).map(Some)
    }

    /// Returns the resolved [`SkipWindow`] for an explicit global `block_index`.
    pub fn window_for_block(
        &mut self,
        block_index: usize,
    ) -> Result<Option<SkipWindow<'_>>, SkipListError> {
        if block_index >= self.total_blocks {
            return Ok(None);
        }
        let l1_idx = block_index / L1_SUPERBLOCK_BLOCKS;
        let local_idx = block_index % L1_SUPERBLOCK_BLOCKS;
        self.ensure_l0_loaded(l1_idx)?;
        self.build_window(l1_idx, local_idx).map(Some)
    }

    /// Returns the D1 base docID preceding `block_index` (`0` for block `0`).
    pub fn base_doc_id_for_block(&mut self, block_index: usize) -> Result<u32, SkipListError> {
        if block_index >= self.total_blocks {
            return Err(SkipListError::CorruptEntry {
                reason: "block_index out of bounds",
            });
        }
        if block_index == 0 {
            return Ok(0);
        }
        let l1_idx = block_index / L1_SUPERBLOCK_BLOCKS;
        let local_idx = block_index % L1_SUPERBLOCK_BLOCKS;
        if local_idx == 0 {
            return Ok(self.l1_entries[l1_idx - 1].last_doc_id);
        }
        self.ensure_l0_loaded(l1_idx)?;
        Ok(self.cached_l0[local_idx - 1].last_doc_id)
    }

    /// Decodes (if needed) and returns the L0 entries for Level-1 superblock `l1_idx`.
    pub fn l0_entries_for_superblock(
        &mut self,
        l1_idx: usize,
    ) -> Result<&[L0SkipEntry], SkipListError> {
        if l1_idx >= self.l1_entries.len() {
            return Err(SkipListError::CorruptEntry {
                reason: "l1_idx out of bounds",
            });
        }
        self.ensure_l0_loaded(l1_idx)?;
        Ok(&self.cached_l0)
    }

    #[inline]
    pub(crate) fn cached_l0_impacts(&self, l1_idx: usize, local_idx: usize) -> Option<&[Impact]> {
        if self.cached_l1_idx == Some(l1_idx) {
            self.cached_l0
                .get(local_idx)
                .map(|entry| entry.impacts.as_slice())
        } else {
            None
        }
    }

    #[inline]
    pub(crate) fn cached_l0_block_bounds(
        &self,
        l1_idx: usize,
        local_idx: usize,
    ) -> Option<(u32, u32, &[Impact])> {
        if self.cached_l1_idx != Some(l1_idx) {
            return None;
        }
        let entry = self.cached_l0.get(local_idx)?;
        let min_doc = if local_idx > 0 {
            self.cached_l0[local_idx - 1].last_doc_id.saturating_add(1)
        } else if l1_idx > 0 {
            self.l1_entries[l1_idx - 1].last_doc_id.saturating_add(1)
        } else {
            0
        };
        Some((min_doc, entry.last_doc_id, entry.impacts.as_slice()))
    }

    fn build_window(
        &self,
        l1_idx: usize,
        local_idx: usize,
    ) -> Result<SkipWindow<'_>, SkipListError> {
        let l1 = &self.l1_entries[l1_idx];
        let l0 = &self.cached_l0[local_idx];
        let absolute_posting_offset = l1
            .posting_base_offset
            .checked_add(u64::from(l0.rel_block_offset))
            .ok_or(SkipListError::AbsoluteOffsetOverflow)?;
        Ok(SkipWindow {
            up_to: l0.last_doc_id,
            block_index: l1_idx * L1_SUPERBLOCK_BLOCKS + local_idx,
            absolute_posting_offset,
            impacts: l0.impacts.as_slice(),
        })
    }

    fn ensure_l0_loaded(&mut self, l1_idx: usize) -> Result<(), SkipListError> {
        if self.cached_l1_idx == Some(l1_idx) {
            return Ok(());
        }

        let l1 = &self.l1_entries[l1_idx];
        let start = l1.l0_offset as usize;
        let end = if l1_idx + 1 < self.l1_entries.len() {
            self.l1_entries[l1_idx + 1].l0_offset as usize
        } else {
            self.data.len()
        };
        if start >= end || end > self.data.len() {
            return Err(SkipListError::CorruptEntry {
                reason: "invalid L0 superblock byte span",
            });
        }

        let group_count = if l1_idx + 1 < self.l1_entries.len() {
            L1_SUPERBLOCK_BLOCKS
        } else {
            self.total_blocks - l1_idx * L1_SUPERBLOCK_BLOCKS
        };
        let min_doc_exclusive = (l1_idx > 0).then(|| self.l1_entries[l1_idx - 1].last_doc_id);
        let group_bytes = &self.data[start..end];

        let mut decoded = Vec::with_capacity(group_count);
        let mut pos = 0usize;
        let mut prev_doc = 0_u32;
        let mut prev_rel = 0_u32;

        for local_idx in 0..group_count {
            let (raw_doc, used) = decode_varint_u32(&group_bytes[pos..])?;
            pos += used;
            let (raw_rel, used) = decode_varint_u32(&group_bytes[pos..])?;
            pos += used;
            let (impacts, used) = ImpactFrontier::decode(&group_bytes[pos..])?;
            pos += used;

            let (last_doc_id, rel_block_offset) = if local_idx == 0 {
                if raw_rel != 0 {
                    return Err(SkipListError::CorruptEntry {
                        reason: "first L0 entry rel_block_offset must be 0",
                    });
                }
                if min_doc_exclusive.is_some_and(|p| raw_doc <= p) {
                    return Err(SkipListError::InvalidDocOrder);
                }
                (raw_doc, 0)
            } else {
                if raw_doc == 0 {
                    return Err(SkipListError::InvalidDocOrder);
                }
                if raw_rel == 0 {
                    return Err(SkipListError::InvalidPostingOffsetOrder);
                }
                let doc = prev_doc
                    .checked_add(raw_doc)
                    .ok_or(SkipListError::InvalidDocOrder)?;
                let rel = prev_rel
                    .checked_add(raw_rel)
                    .ok_or(SkipListError::RelativeOffsetOverflow)?;
                (doc, rel)
            };

            if last_doc_id > MAX_QSEG_DOC_COUNT {
                return Err(SkipListError::InvalidDocOrder);
            }
            let abs_off = l1
                .posting_base_offset
                .checked_add(u64::from(rel_block_offset))
                .ok_or(SkipListError::AbsoluteOffsetOverflow)?;
            if l1_idx + 1 < self.l1_entries.len()
                && abs_off >= self.l1_entries[l1_idx + 1].posting_base_offset
            {
                return Err(SkipListError::InvalidPostingOffsetOrder);
            }

            if !impacts
                .as_slice()
                .iter()
                .all(|i| l1.superblock_impacts.dominates(i.freq, i.norm))
            {
                return Err(SkipListError::CorruptEntry {
                    reason: "L0 impact frontier is not dominated by parent L1 superblock frontier",
                });
            }

            prev_doc = last_doc_id;
            prev_rel = rel_block_offset;
            decoded.push(L0SkipEntry {
                last_doc_id,
                rel_block_offset,
                impacts,
            });
        }

        if pos != group_bytes.len() {
            return Err(SkipListError::CorruptEntry {
                reason: "trailing bytes in L0 superblock group",
            });
        }
        if prev_doc != l1.last_doc_id {
            return Err(SkipListError::CorruptEntry {
                reason: "last L0 last_doc_id disagrees with parent L1 last_doc_id",
            });
        }

        self.cached_l0 = decoded;
        self.cached_l1_idx = Some(l1_idx);
        self.l0_decode_count += 1;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_blocks(count: usize, virtual_base: u64) -> Vec<SkipBlockRecord> {
        let mut out = Vec::with_capacity(count);
        let mut doc = 0_u32;
        let mut offset = virtual_base;
        for i in 0..count {
            doc += 128 + (i as u32 % 13);
            let mut impacts = ImpactFrontier::new();
            impacts.push((i as u32 % 11) + 1, (i % 64) as u8);
            impacts.push((i as u32 % 19) + 12, ((i % 64) + 120) as u8);
            out.push(SkipBlockRecord {
                last_doc_id: doc,
                absolute_posting_offset: offset,
                impacts,
            });
            offset += 256 + (i as u64 % 5) * 64;
        }
        out
    }

    #[test]
    fn superblock_boundaries_and_virtual_5gib_offset() {
        const FIVE_GIB: u64 = 5 * 1024 * 1024 * 1024;

        for count in [1usize, 31, 32, 33, 100] {
            let blocks = make_blocks(count, FIVE_GIB);
            let mut buf = Vec::new();
            let written = encode_skip_list(&blocks, &mut buf).expect("encode");
            assert_eq!(written, buf.len());

            let mut reader =
                SkipListReader::open_with_virtual_base(&buf, FIVE_GIB).expect("open 5GiB");
            assert_eq!(reader.total_blocks(), count);
            assert_eq!(
                reader.l1_entries().len(),
                count.div_ceil(L1_SUPERBLOCK_BLOCKS)
            );
            assert_eq!(reader.max_doc_id(), blocks[count - 1].last_doc_id);
            assert_eq!(reader.encoded_len(), written);
            assert_eq!(reader.virtual_base_offset(), FIVE_GIB);
            assert_eq!(reader.decoded_l0_superblock_count(), 0);

            // L1 coarse pruning must never decode any L0 superblock.
            for (i, blk) in blocks.iter().enumerate() {
                let sb = reader
                    .superblock_window_for(blk.last_doc_id)
                    .expect("superblock exists");
                assert_eq!(sb.superblock_index, i / L1_SUPERBLOCK_BLOCKS);
                assert!(sb.posting_base_offset >= FIVE_GIB);
                assert!(reader.superblock_impacts_for(blk.last_doc_id).is_some());
            }
            assert!(
                reader
                    .superblock_impacts_for(blocks[count - 1].last_doc_id + 1)
                    .is_none()
            );
            assert_eq!(reader.decoded_l0_superblock_count(), 0);

            // Verify every block resolves exact 64-bit posting offset, base docID, and impacts.
            for (i, blk) in blocks.iter().enumerate() {
                let w = reader
                    .advance_shallow(blk.last_doc_id)
                    .expect("advance_shallow")
                    .expect("window");
                assert_eq!(w.block_index, i);
                assert_eq!(w.up_to, blk.last_doc_id);
                assert_eq!(w.absolute_posting_offset, blk.absolute_posting_offset);
                assert_eq!(w.impacts, blk.impacts.as_slice());
                let abs_off = w.absolute_posting_offset;

                let local = reader.local_posting_offset(abs_off).expect("local offset");
                assert_eq!(local as u64, blk.absolute_posting_offset - FIVE_GIB);

                let base = reader.base_doc_id_for_block(i).expect("base doc");
                let expected_base = if i == 0 { 0 } else { blocks[i - 1].last_doc_id };
                assert_eq!(base, expected_base);

                let l0_idx = i / L1_SUPERBLOCK_BLOCKS;
                let local_idx = i % L1_SUPERBLOCK_BLOCKS;
                assert_eq!(
                    reader.cached_l0_impacts(l0_idx, local_idx),
                    Some(blk.impacts.as_slice())
                );
            }
            assert!(
                reader
                    .advance_shallow(blocks[count - 1].last_doc_id + 1)
                    .expect("past eof")
                    .is_none()
            );
            assert!(reader.window_for_block(count).expect("oob").is_none());
            let entries = reader.l0_entries_for_superblock(0).expect("l0[0]");
            assert_eq!(entries.len(), count.min(L1_SUPERBLOCK_BLOCKS));
            assert_eq!(entries[0].rel_block_offset, 0);
        }
    }

    #[test]
    fn rejects_invalid_inputs_and_corrupted_skip_lists() {
        let mut buf = Vec::new();
        assert_eq!(
            encode_skip_list(&[], &mut buf),
            Err(SkipListError::EmptyBlocks)
        );

        let mut bad_docs = make_blocks(2, 0);
        bad_docs[1].last_doc_id = bad_docs[0].last_doc_id;
        assert_eq!(
            encode_skip_list(&bad_docs, &mut buf),
            Err(SkipListError::InvalidDocOrder)
        );

        let mut bad_offs = make_blocks(2, 0);
        bad_offs[1].absolute_posting_offset = bad_offs[0].absolute_posting_offset;
        assert_eq!(
            encode_skip_list(&bad_offs, &mut buf),
            Err(SkipListError::InvalidPostingOffsetOrder)
        );

        let mut huge_rel = make_blocks(2, 0);
        huge_rel[1].absolute_posting_offset = u64::from(u32::MAX) + 1;
        assert_eq!(
            encode_skip_list(&huge_rel, &mut buf),
            Err(SkipListError::RelativeOffsetOverflow)
        );

        let blocks = make_blocks(33, 64);
        encode_skip_list(&blocks, &mut buf).expect("encode valid");

        // Bad version.
        let mut bad_ver = buf.clone();
        bad_ver[0] = 99;
        assert_eq!(
            SkipListReader::open_with_virtual_base(&bad_ver, 64).unwrap_err(),
            SkipListError::UnsupportedVersion { version: 99 }
        );

        // Truncated header.
        assert_eq!(
            SkipListReader::open(&buf[..10]).unwrap_err(),
            SkipListError::UnexpectedEof
        );

        // Truncated payload.
        assert_eq!(
            SkipListReader::open_with_virtual_base(&buf[..buf.len() - 1], 64).unwrap_err(),
            SkipListError::UnexpectedEof
        );

        // Virtual base mismatch (posting_base_offset < virtual_base_offset).
        assert!(matches!(
            SkipListReader::open_with_virtual_base(&buf, 128),
            Err(SkipListError::InvalidVirtualOffset { .. })
        ));

        // Corrupt trailing byte inside L0 group.
        let mut with_extra = buf.clone();
        with_extra.push(0xFF);
        let new_len = (with_extra.len() as u64).to_le_bytes();
        with_extra[17..25].copy_from_slice(&new_len);
        let mut reader =
            SkipListReader::open_with_virtual_base(&with_extra, 64).expect("header valid");
        assert_eq!(
            reader.l0_entries_for_superblock(1),
            Err(SkipListError::CorruptEntry {
                reason: "trailing bytes in L0 superblock group",
            })
        );

        assert!(matches!(
            QuorixError::from(SkipListError::EmptyBlocks),
            QuorixError::IllegalArgument { .. }
        ));
        assert!(matches!(
            QuorixError::from(SkipListError::UnexpectedEof),
            QuorixError::StorageCorruption { .. }
        ));
    }
}
