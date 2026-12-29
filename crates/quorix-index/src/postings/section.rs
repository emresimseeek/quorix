//! `.qseg` Section 2 (`POSTINGS`) writer, zero-copy reader, and skip-list accelerated cursor
//!.
//!
//! Format summary:
//! - Posting lists with `< 128` entries are stored as a single compact `VINT_TAIL` (`0b10`) block
//!   with zero skip-list overhead.
//! - Posting lists with `>= 128` entries store 64B-aligned `SIMD_BP128` (`0b00`) blocks (with
//!   64-byte header, 64B-aligned packed docIDs, and optional 64B-aligned packed `tf`s omitted in
//!   0 bytes when `all_tf_one` or `!has_freqs`), an optional trailing `VINT_TAIL` block, and a
//!   2-level overflow-proof relative-offset BMW skip-list covering every block.

use core::fmt;
use hashbrown::HashSet;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::sync::{OnceLock, RwLock};
use xxhash_rust::xxh3::Xxh3;

use quorix_common::QuorixError;

use crate::postings::bp128::{
    BLOCK_LEN, Bp128Codec, Bp128Error, MAX_BIT_WIDTH, MAX_ENCODED_BYTES, encoded_bytes,
};
use crate::postings::dense_bitset::{
    DenseBitsetConfig, DenseBitsetCursor, DenseBitsetReader, encode_dense_bitset_into,
};
use crate::postings::impacts::{Impact, ImpactError, ImpactFrontier};
use crate::postings::skip_list::{
    L1_SUPERBLOCK_BLOCKS, SkipBlockRecord, SkipListError, SkipListReader, encode_skip_list,
};
use crate::postings::sparse_weight::{BLOCK_TAG_SPARSE_WEIGHT, SparseWeightQuant};
use crate::postings::varint::{
    BLOCK_FLAG_ALL_TF_ONE, BLOCK_FLAG_HAS_FREQS, BLOCK_TAG_MASK, VarintError, decode_vint_tail,
    encode_vint_tail,
};
use crate::qseg::{MAX_QSEG_DOC_COUNT, QsegReader, SectionKind};

/// Block container tag for 128-doc `SIMD-BP128` posting blocks.
pub const BLOCK_TAG_SIMD_BP128: u8 = 0b00;

/// Block container tag for trailing `< 128` postings.
pub const BLOCK_TAG_VINT_TAIL: u8 = crate::postings::varint::BLOCK_TAG_VINT_TAIL;

/// Term container mode for standard `SIMD-BP128` + `VINT_TAIL` postings lists.
pub const CONTAINER_MODE_POSTINGS: u8 = 0;

/// Reserved term container mode for dense 4096-docID chunk bitsets.
pub const CONTAINER_MODE_DENSE_BITSET: u8 = 1;

/// Cache-line byte alignment for hot `SIMD-BP128` block headers and packed arrays (`64 B`).
pub const POSTINGS_BLOCK_ALIGN: usize = 64;

/// Fixed byte length of a `SIMD-BP128` block header (`64 B`, keeping docIDs 64B-aligned).
pub const SIMD_BLOCK_HEADER_LEN: usize = 64;

/// Sentinel returned by [`PostingsCursor`] when exhausted (`u32::MAX`).
pub const NO_MORE_DOCS: u32 = u32::MAX;

/// Maximum valid docID in a `.qseg` segment (`i32::MAX as u32`).
pub const MAX_DOC_ID: u32 = MAX_QSEG_DOC_COUNT;

/// Reserved upper bits in a `SIMD-BP128` block header flags byte (must be zero).
const SIMD_BLOCK_RESERVED_MASK: u8 = 0xF0;

/// Single validated posting input entry consumed by [`PostingsSectionWriter::write_term`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PostingInput {
    /// Strictly ascending document ID (`<= i32::MAX`).
    pub doc_id: u32,
    /// Term frequency (`>= 1`).
    pub freq: u32,
    /// Unsigned 1-byte Lucene norm (`0` = shortest doc = highest BM25 score).
    pub norm: u8,
}

impl PostingInput {
    /// Constructs a new [`PostingInput`].
    #[must_use]
    #[inline]
    pub const fn new(doc_id: u32, freq: u32, norm: u8) -> Self {
        Self { doc_id, freq, norm }
    }
}

/// Single sparse weighted posting input consumed by [`PostingsSectionWriter::write_sparse_term`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SparsePostingInput {
    /// Strictly ascending document ID (`<= i32::MAX`).
    pub doc_id: u32,
    /// Strictly positive finite weight (`> 0.0`).
    pub weight: f32,
}

impl SparsePostingInput {
    /// Constructs a new [`SparsePostingInput`].
    #[must_use]
    #[inline]
    pub const fn new(doc_id: u32, weight: f32) -> Self {
        Self { doc_id, weight }
    }
}

/// Term dictionary metadata pointing into `.qseg` Section 2 (`POSTINGS`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TermPostingMeta {
    /// Absolute 64-bit byte offset of the first posting block (includes `virtual_base_offset`).
    pub posting_offset: u64,
    /// Absolute 64-bit byte offset of the 2-level BMW skip-list (`0` when `doc_freq < 128`).
    pub skip_offset: u64,
    /// Number of documents containing the term (`>= 1`).
    pub doc_freq: u32,
    /// Sum of effective term frequencies across all postings (`doc_freq` when `!has_freqs`).
    pub total_term_freq: u64,
    /// Whether per-document term frequencies were stored for this term.
    pub has_freqs: bool,
    /// Container mode (`CONTAINER_MODE_POSTINGS` = `0`, `CONTAINER_MODE_DENSE_BITSET` = `1`).
    pub container_mode: u8,
}

impl TermPostingMeta {
    /// Returns `true` when this term includes a 2-level BMW skip list (`CONTAINER_MODE_POSTINGS`
    /// or `SPARSE_WEIGHT` and `doc_freq >= 128`).
    #[must_use]
    #[inline]
    pub const fn has_skip_list(&self) -> bool {
        (self.container_mode == CONTAINER_MODE_POSTINGS || self.is_sparse_weight())
            && self.doc_freq as usize >= BLOCK_LEN
    }

    /// Returns `true` when this term uses quantized `SPARSE_WEIGHT` blocks (`Byte1` or `Byte2`).
    #[must_use]
    #[inline]
    pub const fn is_sparse_weight(&self) -> bool {
        SparseWeightQuant::from_container_mode(self.container_mode).is_some()
    }

    /// Returns the [`SparseWeightQuant`] mode when this term uses `SPARSE_WEIGHT` blocks.
    #[must_use]
    #[inline]
    pub const fn sparse_quant(&self) -> Option<SparseWeightQuant> {
        SparseWeightQuant::from_container_mode(self.container_mode)
    }

    /// Returns `true` when this term uses the 4096-docID chunk `DENSE_BITSET` container mode.
    #[must_use]
    #[inline]
    pub const fn is_dense_bitset(&self) -> bool {
        self.container_mode == CONTAINER_MODE_DENSE_BITSET
    }

    /// Returns the number of full 128-doc `SIMD-BP128` blocks.
    #[must_use]
    #[inline]
    pub const fn full_block_count(&self) -> usize {
        (self.doc_freq as usize) / BLOCK_LEN
    }

    /// Returns the number of postings in the trailing `VINT_TAIL` (`0..128`).
    #[must_use]
    #[inline]
    pub const fn tail_len(&self) -> usize {
        (self.doc_freq as usize) % BLOCK_LEN
    }

    /// Returns the total number of posting blocks (full `SIMD-BP128` blocks + optional tail).
    #[must_use]
    #[inline]
    pub const fn total_block_count(&self) -> usize {
        (self.doc_freq as usize).div_ceil(BLOCK_LEN)
    }
}

/// Errors produced by postings section encoding, opening, or decoding operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PostingsError {
    /// Caller supplied an empty postings slice.
    EmptyPostings,
    /// `doc_freq` was zero or exceeded representable segment doc count.
    InvalidDocCount {
        /// Invalid document frequency.
        doc_freq: u32,
    },
    /// `doc_id` exceeded [`MAX_DOC_ID`].
    DocIdOutOfRange {
        /// Offending document ID.
        doc_id: u32,
    },
    /// Postings `doc_id` values were not strictly ascending.
    NonMonotonicDocIds,
    /// Term frequency was zero (must be `>= 1`).
    InvalidFrequency {
        /// Offending frequency.
        freq: u32,
    },
    /// Checked arithmetic overflowed while computing layout offsets or `total_term_freq`.
    LayoutOverflow {
        /// Short diagnostic description.
        reason: &'static str,
    },
    /// Attempted to open a cursor with an unsupported container mode.
    UnsupportedContainerMode {
        /// Container mode byte observed.
        mode: u8,
    },
    /// `.qseg` bundle did not contain Section 2 (`POSTINGS`).
    MissingPostingsSection,
    /// Posting or skip offset fell outside section bounds or violated `virtual_base_offset`.
    OffsetOutOfBounds {
        /// Invalid offset requested.
        offset: u64,
        /// Configured virtual base offset.
        virtual_base_offset: u64,
        /// Section payload byte length.
        section_len: usize,
    },
    /// Encoded `SIMD-BP128` block header or payload was malformed.
    CorruptBlock {
        /// Short diagnostic description.
        reason: &'static str,
    },
    /// `SIMD-BP128` codec error.
    Bp128(Bp128Error),
    /// Varint or `VINT_TAIL` codec error.
    Varint(VarintError),
    /// Impact frontier decoding error.
    Impact(ImpactError),
    /// 2-level skip-list error.
    SkipList(SkipListError),
    /// Disk I/O error while streaming Section 2 to a temporary file.
    Io {
        /// Underlying OS error description.
        reason: String,
    },
}

impl fmt::Display for PostingsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyPostings => f.write_str("postings list must not be empty"),
            Self::InvalidDocCount { doc_freq } => {
                write!(
                    f,
                    "invalid postings doc_freq {doc_freq}; expected 1..={}",
                    MAX_DOC_ID + 1
                )
            }
            Self::DocIdOutOfRange { doc_id } => {
                write!(
                    f,
                    "posting doc_id {doc_id} exceeds MAX_DOC_ID ({MAX_DOC_ID})"
                )
            }
            Self::NonMonotonicDocIds => f.write_str("posting doc_ids must be strictly ascending"),
            Self::InvalidFrequency { freq } => {
                write!(f, "invalid posting freq {freq}; expected >= 1")
            }
            Self::LayoutOverflow { reason } => write!(f, "postings layout overflow: {reason}"),
            Self::UnsupportedContainerMode { mode } => {
                write!(f, "unsupported postings container_mode {mode}")
            }
            Self::MissingPostingsSection => {
                f.write_str(".qseg bundle is missing Section 2 (POSTINGS)")
            }
            Self::OffsetOutOfBounds {
                offset,
                virtual_base_offset,
                section_len,
            } => write!(
                f,
                "postings offset {offset} out of bounds (virtual_base={virtual_base_offset}, len={section_len})"
            ),
            Self::CorruptBlock { reason } => write!(f, "corrupt posting block: {reason}"),
            Self::Bp128(err) => write!(f, "BP128 error: {err}"),
            Self::Varint(err) => write!(f, "varint error: {err}"),
            Self::Impact(err) => write!(f, "impact error: {err}"),
            Self::SkipList(err) => write!(f, "skip-list error: {err}"),
            Self::Io { reason } => write!(f, "postings I/O error: {reason}"),
        }
    }
}

impl std::error::Error for PostingsError {}

impl From<Bp128Error> for PostingsError {
    fn from(err: Bp128Error) -> Self {
        Self::Bp128(err)
    }
}

impl From<VarintError> for PostingsError {
    fn from(err: VarintError) -> Self {
        Self::Varint(err)
    }
}

impl From<ImpactError> for PostingsError {
    fn from(err: ImpactError) -> Self {
        Self::Impact(err)
    }
}

impl From<SkipListError> for PostingsError {
    fn from(err: SkipListError) -> Self {
        Self::SkipList(err)
    }
}

impl From<PostingsError> for QuorixError {
    fn from(err: PostingsError) -> Self {
        match err {
            PostingsError::EmptyPostings
            | PostingsError::InvalidDocCount { .. }
            | PostingsError::DocIdOutOfRange { .. }
            | PostingsError::NonMonotonicDocIds
            | PostingsError::InvalidFrequency { .. }
            | PostingsError::LayoutOverflow { .. }
            | PostingsError::UnsupportedContainerMode { .. }
            | PostingsError::MissingPostingsSection => Self::IllegalArgument {
                reason: err.to_string(),
            },
            PostingsError::OffsetOutOfBounds { .. } | PostingsError::CorruptBlock { .. } => {
                Self::StorageCorruption {
                    reason: err.to_string(),
                    caused_by: None,
                }
            }
            PostingsError::Bp128(e) => Self::from(e),
            PostingsError::Varint(e) => Self::from(e),
            PostingsError::Impact(e) => Self::from(e),
            PostingsError::SkipList(e) => Self::from(e),
            PostingsError::Io { reason } => Self::Io {
                reason,
                caused_by: None,
            },
        }
    }
}

struct PostingsSpill {
    out: BufWriter<File>,
    guard: crate::qseg::TempFileGuard,
    hasher: Xxh3,
}

impl std::fmt::Debug for PostingsSpill {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PostingsSpill")
            .field("path", &self.guard.path())
            .finish()
    }
}

/// Builder that emits raw `.qseg` Section 2 (`POSTINGS`) bytes ready for `QsegWriter::add_section`.
#[derive(Debug)]
pub struct PostingsSectionWriter {
    buf: Vec<u8>,
    flushed_len: u64,
    spill: Option<PostingsSpill>,
    codec: Bp128Codec,
    virtual_base_offset: u64,
    tail_docs: Vec<u32>,
    tail_freqs: Vec<u32>,
}

impl Default for PostingsSectionWriter {
    fn default() -> Self {
        Self::new()
    }
}

impl PostingsSectionWriter {
    /// Creates a new writer using runtime SIMD dispatch and `virtual_base_offset = 0`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            buf: Vec::new(),
            flushed_len: 0,
            spill: None,
            codec: Bp128Codec::new(),
            virtual_base_offset: 0,
            tail_docs: Vec::new(),
            tail_freqs: Vec::new(),
        }
    }

    /// Creates a file-backed Section 2 writer streaming each term straight to `guard`.
    pub fn with_spill_file(guard: crate::qseg::TempFileGuard) -> Result<Self, PostingsError> {
        let file = File::create(guard.path()).map_err(|err| PostingsError::Io {
            reason: err.to_string(),
        })?;
        Ok(Self {
            buf: Vec::new(),
            flushed_len: 0,
            spill: Some(PostingsSpill {
                out: BufWriter::with_capacity(crate::qseg::SECTION_COPY_BUF_BYTES, file),
                guard,
                hasher: Xxh3::new(),
            }),
            codec: Bp128Codec::new(),
            virtual_base_offset: 0,
            tail_docs: Vec::new(),
            tail_freqs: Vec::new(),
        })
    }

    /// Creates a new writer using an explicit [`Bp128Codec`] and `virtual_base_offset = 0`.
    #[must_use]
    pub fn with_codec(codec: Bp128Codec) -> Self {
        Self {
            buf: Vec::new(),
            flushed_len: 0,
            spill: None,
            codec,
            virtual_base_offset: 0,
            tail_docs: Vec::new(),
            tail_freqs: Vec::new(),
        }
    }

    /// Creates a new writer anchored at `virtual_base_offset` (e.g., `> 4 GiB` in tests).
    #[must_use]
    pub fn with_virtual_base_offset(virtual_base_offset: u64) -> Self {
        Self {
            buf: Vec::new(),
            flushed_len: 0,
            spill: None,
            codec: Bp128Codec::new(),
            virtual_base_offset,
            tail_docs: Vec::new(),
            tail_freqs: Vec::new(),
        }
    }

    /// Creates a new writer with an explicit [`Bp128Codec`] and `virtual_base_offset`.
    #[must_use]
    pub fn with_codec_and_virtual_base_offset(codec: Bp128Codec, virtual_base_offset: u64) -> Self {
        Self {
            buf: Vec::new(),
            flushed_len: 0,
            spill: None,
            codec,
            virtual_base_offset,
            tail_docs: Vec::new(),
            tail_freqs: Vec::new(),
        }
    }

    /// Encodes one term's posting list into Section 2 and returns its [`TermPostingMeta`].
    ///
    /// Validates all inputs before mutating the section buffer.
    pub fn write_term(
        &mut self,
        postings: &[PostingInput],
        has_freqs: bool,
    ) -> Result<TermPostingMeta, PostingsError> {
        let (doc_freq, total_term_freq) = validate_postings(postings, has_freqs)?;
        self.write_term_validated(postings, has_freqs, doc_freq, total_term_freq)
    }

    fn write_term_validated(
        &mut self,
        postings: &[PostingInput],
        has_freqs: bool,
        doc_freq: u32,
        total_term_freq: u64,
    ) -> Result<TermPostingMeta, PostingsError> {
        // Single compact VINT_TAIL for short lists (< 128 postings) with no skip list.
        if postings.len() < BLOCK_LEN {
            let posting_offset = self.current_abs_offset()?;
            self.tail_docs.clear();
            self.tail_docs.extend(postings.iter().map(|p| p.doc_id));
            let freqs = if has_freqs {
                self.tail_freqs.clear();
                self.tail_freqs.extend(postings.iter().map(|p| p.freq));
                Some(self.tail_freqs.as_slice())
            } else {
                None
            };
            encode_vint_tail(0, &self.tail_docs, freqs, &mut self.buf)?;
            self.flush_term_if_spilled()?;
            return Ok(TermPostingMeta {
                posting_offset,
                skip_offset: 0,
                doc_freq,
                total_term_freq,
                has_freqs,
                container_mode: CONTAINER_MODE_POSTINGS,
            });
        }

        // Full 128-doc SIMD-BP128 blocks + optional VINT_TAIL + 2-level BMW skip list.
        let num_blocks = postings.len().div_ceil(BLOCK_LEN);
        let mut skip_records = Vec::with_capacity(num_blocks);
        let mut first_posting_offset = None;
        let mut base_doc_id = 0_u32;

        let mut doc_block = [0_u32; BLOCK_LEN];
        let mut tf_block = [0_u32; BLOCK_LEN];
        let mut doc_packed = [0_u8; MAX_ENCODED_BYTES];
        let mut tf_packed = [0_u8; MAX_ENCODED_BYTES];

        for chunk in postings.chunks(BLOCK_LEN) {
            let mut impacts = ImpactFrontier::new();
            for p in chunk {
                let eff_freq = if has_freqs { p.freq } else { 1 };
                impacts.push(eff_freq, p.norm);
            }
            let last_doc_id = chunk[chunk.len() - 1].doc_id;

            let block_abs_offset = if chunk.len() == BLOCK_LEN {
                self.align_to_cache_line()?;
                let abs_off = self.current_abs_offset()?;

                for (i, p) in chunk.iter().enumerate() {
                    doc_block[i] = p.doc_id;
                    tf_block[i] = if has_freqs { p.freq } else { 1 };
                }

                let (doc_bw, doc_len) =
                    self.codec
                        .pack_doc_ids(base_doc_id, &doc_block, &mut doc_packed)?;
                let (tf_bw, tf_len, all_tf_one) = if has_freqs {
                    let (hdr, len) = self.codec.pack_tfs(&tf_block, &mut tf_packed)?;
                    (hdr.bit_width, len, hdr.all_tf_one)
                } else {
                    (0, 0, true)
                };

                let mut header = [0_u8; SIMD_BLOCK_HEADER_LEN];
                let mut flags = BLOCK_TAG_SIMD_BP128;
                if has_freqs {
                    flags |= BLOCK_FLAG_HAS_FREQS;
                }
                if all_tf_one {
                    flags |= BLOCK_FLAG_ALL_TF_ONE;
                }
                header[0] = flags;
                header[1] = doc_bw;
                header[2] = tf_bw;

                self.buf.extend_from_slice(&header);
                self.buf.extend_from_slice(&doc_packed[..doc_len]);
                if has_freqs && !all_tf_one {
                    self.align_to_cache_line()?;
                    self.buf.extend_from_slice(&tf_packed[..tf_len]);
                }
                abs_off
            } else {
                let abs_off = self.current_abs_offset()?;
                self.tail_docs.clear();
                self.tail_docs.extend(chunk.iter().map(|p| p.doc_id));
                let freqs = if has_freqs {
                    self.tail_freqs.clear();
                    self.tail_freqs.extend(chunk.iter().map(|p| p.freq));
                    Some(self.tail_freqs.as_slice())
                } else {
                    None
                };
                encode_vint_tail(base_doc_id, &self.tail_docs, freqs, &mut self.buf)?;
                abs_off
            };

            if first_posting_offset.is_none() {
                first_posting_offset = Some(block_abs_offset);
            }
            skip_records.push(SkipBlockRecord {
                last_doc_id,
                absolute_posting_offset: block_abs_offset,
                impacts,
            });
            base_doc_id = last_doc_id;
        }

        let skip_offset = self.current_abs_offset()?;
        encode_skip_list(&skip_records, &mut self.buf)?;
        self.flush_term_if_spilled()?;

        Ok(TermPostingMeta {
            posting_offset: first_posting_offset.expect("at least one block emitted"),
            skip_offset,
            doc_freq,
            total_term_freq,
            has_freqs,
            container_mode: CONTAINER_MODE_POSTINGS,
        })
    }

    /// Starts streaming one term's postings straight into Section 2 without buffering all
    /// postings in a `Vec`.
    ///
    /// Call [`PostingsTermStream::push`] in strictly ascending `doc_id` order and finish with
    /// [`PostingsTermStream::finish`]. Dropping the stream before finishing rolls back any bytes
    /// written for the incomplete term.
    #[must_use]
    pub fn begin_term(&mut self, has_freqs: bool) -> PostingsTermStream<'_> {
        let start_buf_len = self.buf.len();
        PostingsTermStream {
            writer: self,
            has_freqs,
            start_buf_len,
            doc_block: [0_u32; BLOCK_LEN],
            tf_block: [0_u32; BLOCK_LEN],
            impacts: ImpactFrontier::new(),
            blk_len: 0,
            full_blocks: 0,
            base_doc_id: 0,
            prev_doc_id: None,
            doc_freq: 0,
            total_term_freq: 0,
            first_posting_offset: None,
            skip_records: Vec::new(),
            finished: false,
        }
    }

    /// Encodes one term as a 64B-aligned 4096-docID chunk `DENSE_BITSET` container
    /// (`CONTAINER_MODE_DENSE_BITSET = 1`) into Section 2 and returns its [`TermPostingMeta`].
    ///
    /// Validates all inputs before aligning or mutating the section buffer.
    pub fn write_term_dense_bitset(
        &mut self,
        postings: &[PostingInput],
        has_freqs: bool,
    ) -> Result<TermPostingMeta, PostingsError> {
        let _ = validate_postings(postings, has_freqs)?;
        self.write_term_dense_bitset_validated(postings, has_freqs)
    }

    fn write_term_dense_bitset_validated(
        &mut self,
        postings: &[PostingInput],
        has_freqs: bool,
    ) -> Result<TermPostingMeta, PostingsError> {
        self.align_to_cache_line()?;
        let posting_offset = self.current_abs_offset()?;
        let (header, _) = encode_dense_bitset_into(postings, has_freqs, self.codec, &mut self.buf)?;
        self.flush_term_if_spilled()?;
        Ok(TermPostingMeta {
            posting_offset,
            skip_offset: 0,
            doc_freq: header.doc_freq,
            total_term_freq: header.total_term_freq,
            has_freqs,
            container_mode: CONTAINER_MODE_DENSE_BITSET,
        })
    }

    /// Validates `postings` and selects `DENSE_BITSET` vs `SIMD-BP128` + `VINT_TAIL` according to
    /// `config` and `segment_doc_count`.
    pub fn write_term_auto(
        &mut self,
        postings: &[PostingInput],
        has_freqs: bool,
        segment_doc_count: u32,
        config: DenseBitsetConfig,
    ) -> Result<TermPostingMeta, PostingsError> {
        let (doc_freq, total_term_freq) = validate_postings(postings, has_freqs)?;
        if config.should_use_dense_bitset(postings, segment_doc_count) {
            self.write_term_dense_bitset_validated(postings, has_freqs)
        } else {
            self.write_term_validated(postings, has_freqs, doc_freq, total_term_freq)
        }
    }

    /// Encodes one sparse weighted term's posting list into Section 2 using `SPARSE_WEIGHT`
    /// (`BLOCK_TAG_SPARSE_WEIGHT = 0b01`) blocks with 1-byte (`Byte1`) or 2-byte (`Byte2`)
    /// quantized positive float weights and L0/L1 BMW skip-list `max_weight` impacts.
    ///
    /// Validates all docIDs (strictly ascending, `<= i32::MAX`) and weights (finite, `> 0.0`)
    /// before mutating the section buffer.
    pub fn write_sparse_term(
        &mut self,
        postings: &[SparsePostingInput],
        quant: SparseWeightQuant,
    ) -> Result<TermPostingMeta, QuorixError> {
        if postings.is_empty() {
            return Err(PostingsError::EmptyPostings.into());
        }
        let doc_freq = u32::try_from(postings.len())
            .map_err(|_| PostingsError::InvalidDocCount { doc_freq: u32::MAX })?;
        let mut prev_doc: Option<u32> = None;
        let mut codes = Vec::with_capacity(postings.len());
        for p in postings {
            if p.doc_id > MAX_DOC_ID {
                return Err(PostingsError::DocIdOutOfRange { doc_id: p.doc_id }.into());
            }
            if let Some(prev) = prev_doc
                && p.doc_id <= prev
            {
                return Err(PostingsError::NonMonotonicDocIds.into());
            }
            codes.push(quant.quantize_code(p.weight)?);
            prev_doc = Some(p.doc_id);
        }

        // Single compact SPARSE_WEIGHT tail block for short lists (< 128 postings).
        if postings.len() < BLOCK_LEN {
            let posting_offset = self.align_and_write_sparse_block(0, postings, &codes, quant)?;
            return Ok(TermPostingMeta {
                posting_offset,
                skip_offset: 0,
                doc_freq,
                total_term_freq: u64::from(doc_freq),
                has_freqs: true,
                container_mode: quant.container_mode(),
            });
        }

        let num_blocks = postings.len().div_ceil(BLOCK_LEN);
        let mut skip_records = Vec::with_capacity(num_blocks);
        let mut first_posting_offset = None;
        let mut base_doc_id = 0_u32;

        for (chunk_idx, chunk) in postings.chunks(BLOCK_LEN).enumerate() {
            let code_start = chunk_idx * BLOCK_LEN;
            let code_chunk = &codes[code_start..code_start + chunk.len()];
            let max_code = code_chunk.iter().copied().max().unwrap_or(0);
            let mut impacts = ImpactFrontier::new();
            impacts.push(max_code, 0);
            let last_doc_id = chunk[chunk.len() - 1].doc_id;

            let block_abs_offset =
                self.align_and_write_sparse_block(base_doc_id, chunk, code_chunk, quant)?;
            if first_posting_offset.is_none() {
                first_posting_offset = Some(block_abs_offset);
            }
            skip_records.push(SkipBlockRecord {
                last_doc_id,
                absolute_posting_offset: block_abs_offset,
                impacts,
            });
            base_doc_id = last_doc_id;
        }

        let skip_offset = self.current_abs_offset()?;
        encode_skip_list(&skip_records, &mut self.buf).map_err(PostingsError::from)?;

        Ok(TermPostingMeta {
            posting_offset: first_posting_offset.expect("at least one sparse block emitted"),
            skip_offset,
            doc_freq,
            total_term_freq: u64::from(doc_freq),
            has_freqs: true,
            container_mode: quant.container_mode(),
        })
    }

    fn align_and_write_sparse_block(
        &mut self,
        base_doc_id: u32,
        chunk: &[SparsePostingInput],
        codes: &[u32],
        quant: SparseWeightQuant,
    ) -> Result<u64, PostingsError> {
        let count = chunk.len();
        debug_assert!((1..=BLOCK_LEN).contains(&count));
        debug_assert_eq!(count, codes.len());

        let max_code = codes.iter().copied().max().unwrap_or(0);
        let max_weight = quant.dequantize_code(max_code);

        self.align_to_cache_line()?;
        let abs_off = self.current_abs_offset()?;

        if count == BLOCK_LEN {
            let mut doc_block = [0_u32; BLOCK_LEN];
            let mut doc_packed = [0_u8; MAX_ENCODED_BYTES];
            for (i, p) in chunk.iter().enumerate() {
                doc_block[i] = p.doc_id;
            }
            let (doc_bw, doc_len) =
                self.codec
                    .pack_doc_ids(base_doc_id, &doc_block, &mut doc_packed)?;
            let weight_len = count * quant.bytes_per_weight();

            let mut header = [0_u8; SIMD_BLOCK_HEADER_LEN];
            header[0] = BLOCK_TAG_SPARSE_WEIGHT | quant.header_flag();
            header[1] = doc_bw;
            header[2] = count as u8;
            header[3] = 0;
            header[4..8].copy_from_slice(&max_weight.to_le_bytes());
            header[8..12].copy_from_slice(&(doc_len as u32).to_le_bytes());
            header[12..16].copy_from_slice(&(weight_len as u32).to_le_bytes());

            self.buf.extend_from_slice(&header);
            self.buf.extend_from_slice(&doc_packed[..doc_len]);
            quant.encode_codes(codes, &mut self.buf);
        } else {
            let tail_docs: Vec<u32> = chunk.iter().map(|p| p.doc_id).collect();
            let mut doc_bytes = Vec::new();
            encode_vint_tail(base_doc_id, &tail_docs, None, &mut doc_bytes)?;
            let doc_len = doc_bytes.len();
            let weight_len = count * quant.bytes_per_weight();

            let mut header = [0_u8; SIMD_BLOCK_HEADER_LEN];
            header[0] = BLOCK_TAG_SPARSE_WEIGHT | quant.header_flag();
            header[1] = 0;
            header[2] = count as u8;
            header[3] = 1; // tail block marker
            header[4..8].copy_from_slice(&max_weight.to_le_bytes());
            header[8..12].copy_from_slice(&(doc_len as u32).to_le_bytes());
            header[12..16].copy_from_slice(&(weight_len as u32).to_le_bytes());

            self.buf.extend_from_slice(&header);
            self.buf.extend_from_slice(&doc_bytes);
            quant.encode_codes(codes, &mut self.buf);
        }

        Ok(abs_off)
    }

    /// Borrows the raw Section 2 bytes accumulated so far.
    #[must_use]
    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        &self.buf
    }

    /// Returns the number of bytes written into the section buffer so far.
    #[must_use]
    #[inline]
    pub fn len(&self) -> usize {
        self.buf.len()
    }

    /// Returns `true` if no bytes have been written yet.
    #[must_use]
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.buf.is_empty()
    }

    /// Returns the configured virtual base offset.
    #[must_use]
    #[inline]
    pub const fn virtual_base_offset(&self) -> u64 {
        self.virtual_base_offset
    }

    /// Consumes this writer and returns the raw Section 2 payload bytes.
    #[must_use]
    pub fn finish(self) -> Vec<u8> {
        debug_assert!(
            self.spill.is_none(),
            "use finish_into_qseg for spilled writers"
        );
        self.buf
    }

    /// Finalizes Section 2 into `qseg`, streaming directly from the spill file when file-backed.
    pub fn finish_into_qseg(
        mut self,
        qseg: &mut crate::qseg::QsegWriter,
    ) -> Result<(), crate::qseg::QsegError> {
        if self.spill.is_some() {
            self.flush_term_if_spilled()
                .map_err(|err| crate::qseg::QsegError::Io {
                    reason: err.to_string(),
                })?;
            let mut spill = self.spill.take().expect("spill active");
            spill
                .out
                .flush()
                .map_err(|err| crate::qseg::QsegError::Io {
                    reason: err.to_string(),
                })?;
            let digest = spill.hasher.digest();
            let file = crate::qseg::SectionFile::new(spill.guard, self.flushed_len, Some(digest));
            qseg.add_section_file(crate::qseg::SectionKind::Postings, file)?;
            return Ok(());
        }
        qseg.add_section(crate::qseg::SectionKind::Postings, self.buf)?;
        Ok(())
    }

    fn flush_term_if_spilled(&mut self) -> Result<(), PostingsError> {
        if let Some(spill) = self.spill.as_mut()
            && !self.buf.is_empty()
        {
            spill
                .out
                .write_all(&self.buf)
                .map_err(|err| PostingsError::Io {
                    reason: err.to_string(),
                })?;
            spill.hasher.update(&self.buf);
            self.flushed_len = self.flushed_len.saturating_add(self.buf.len() as u64);
            self.buf.clear();
        }
        Ok(())
    }

    fn current_abs_offset(&self) -> Result<u64, PostingsError> {
        self.virtual_base_offset
            .checked_add(self.flushed_len)
            .and_then(|v| v.checked_add(self.buf.len() as u64))
            .ok_or(PostingsError::LayoutOverflow {
                reason: "section absolute offset overflowed u64",
            })
    }

    fn align_to_cache_line(&mut self) -> Result<(), PostingsError> {
        let abs = self.current_abs_offset()?;
        let aligned = abs
            .checked_next_multiple_of(POSTINGS_BLOCK_ALIGN as u64)
            .ok_or(PostingsError::LayoutOverflow {
                reason: "cache-line alignment overflowed u64",
            })?;
        let pad = usize::try_from(aligned - abs).map_err(|_| PostingsError::LayoutOverflow {
            reason: "padding length exceeds usize",
        })?;
        if pad > 0 {
            self.buf.resize(self.buf.len() + pad, 0);
        }
        Ok(())
    }
}

const MAX_VALIDATED_DENSE_CACHE: usize = 65_536;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct DenseValidatedKey {
    segment_id: u128,
    data_ptr: usize,
    data_len: usize,
    posting_offset: u64,
    header_crc32: u32,
}

fn validated_dense_cache() -> &'static RwLock<HashSet<DenseValidatedKey>> {
    static CACHE: OnceLock<RwLock<HashSet<DenseValidatedKey>>> = OnceLock::new();
    CACHE.get_or_init(|| RwLock::new(HashSet::new()))
}

/// Zero-copy reader over `.qseg` Section 2 (`POSTINGS`) bytes.
#[derive(Debug, Clone, Copy)]
pub struct PostingsSectionReader<'a> {
    data: &'a [u8],
    codec: Bp128Codec,
    virtual_base_offset: u64,
    segment_id: Option<u128>,
}

impl<'a> PostingsSectionReader<'a> {
    /// Opens a postings reader over `data` anchored at `virtual_base_offset = 0`.
    #[must_use]
    pub fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            codec: Bp128Codec::new(),
            virtual_base_offset: 0,
            segment_id: None,
        }
    }

    /// Opens a postings reader over `data` anchored at `virtual_base_offset`.
    #[must_use]
    pub fn with_virtual_base_offset(data: &'a [u8], virtual_base_offset: u64) -> Self {
        Self {
            data,
            codec: Bp128Codec::new(),
            virtual_base_offset,
            segment_id: None,
        }
    }

    /// Opens a postings reader using an explicit [`Bp128Codec`].
    #[must_use]
    pub fn with_codec(data: &'a [u8], codec: Bp128Codec) -> Self {
        Self {
            data,
            codec,
            virtual_base_offset: 0,
            segment_id: None,
        }
    }

    /// Opens a postings reader using an explicit [`Bp128Codec`] and `virtual_base_offset`.
    #[must_use]
    pub fn with_codec_and_virtual_base_offset(
        data: &'a [u8],
        codec: Bp128Codec,
        virtual_base_offset: u64,
    ) -> Self {
        Self {
            data,
            codec,
            virtual_base_offset,
            segment_id: None,
        }
    }

    /// Borrows Section 2 (`POSTINGS`) directly from an open [`QsegReader`] without copying.
    pub fn from_qseg(qseg: &'a QsegReader) -> Result<Self, PostingsError> {
        let data = qseg
            .section_bytes(SectionKind::Postings)
            .ok_or(PostingsError::MissingPostingsSection)?;
        Ok(Self {
            data,
            codec: Bp128Codec::new(),
            virtual_base_offset: 0,
            segment_id: Some(u128::from_be_bytes(qseg.segment_ulid().to_bytes())),
        })
    }

    #[cfg(test)]
    pub(crate) const fn with_segment_id(mut self, segment_id: u128) -> Self {
        self.segment_id = Some(segment_id);
        self
    }

    /// Borrows the raw Section 2 bytes.
    #[must_use]
    #[inline]
    pub const fn as_bytes(&self) -> &'a [u8] {
        self.data
    }

    /// Returns the configured virtual base offset.
    #[must_use]
    #[inline]
    pub const fn virtual_base_offset(&self) -> u64 {
        self.virtual_base_offset
    }

    /// Opens the 2-level BMW [`SkipListReader`] for a term with `doc_freq >= 128`.
    pub fn open_skip_list(
        &self,
        meta: TermPostingMeta,
    ) -> Result<SkipListReader<'a>, PostingsError> {
        if meta.container_mode != CONTAINER_MODE_POSTINGS && !meta.is_sparse_weight() {
            return Err(PostingsError::UnsupportedContainerMode {
                mode: meta.container_mode,
            });
        }
        if !meta.has_skip_list() {
            return Err(PostingsError::InvalidDocCount {
                doc_freq: meta.doc_freq,
            });
        }
        let skip_start = self.local_offset(meta.skip_offset)?;
        let reader = SkipListReader::open_with_virtual_base(
            &self.data[skip_start..],
            self.virtual_base_offset,
        )?;
        Ok(reader)
    }

    /// Opens a zero-copy [`DenseBitsetReader`] for a `CONTAINER_MODE_DENSE_BITSET` term.
    pub fn open_dense_bitset(
        &self,
        meta: TermPostingMeta,
    ) -> Result<DenseBitsetReader<'a>, PostingsError> {
        if meta.container_mode != CONTAINER_MODE_DENSE_BITSET {
            return Err(PostingsError::UnsupportedContainerMode {
                mode: meta.container_mode,
            });
        }
        if meta.doc_freq == 0 || meta.doc_freq > MAX_DOC_ID + 1 {
            return Err(PostingsError::InvalidDocCount {
                doc_freq: meta.doc_freq,
            });
        }
        if !meta
            .posting_offset
            .is_multiple_of(POSTINGS_BLOCK_ALIGN as u64)
        {
            return Err(PostingsError::CorruptBlock {
                reason: "DENSE_BITSET posting_offset is not 64B-aligned",
            });
        }
        if meta.skip_offset != 0 {
            return Err(PostingsError::CorruptBlock {
                reason: "DENSE_BITSET TermPostingMeta skip_offset must be 0",
            });
        }
        let start = self.local_offset(meta.posting_offset)?;
        let reader = if let (Some(segment_id), Some(crc_bytes)) = (
            self.segment_id,
            start
                .checked_add(64)
                .and_then(|end| self.data.get(start + 60..end)),
        ) {
            let key = DenseValidatedKey {
                segment_id,
                data_ptr: self.data.as_ptr().addr(),
                data_len: self.data.len(),
                posting_offset: meta.posting_offset,
                header_crc32: u32::from_le_bytes([
                    crc_bytes[0],
                    crc_bytes[1],
                    crc_bytes[2],
                    crc_bytes[3],
                ]),
            };
            let cache = validated_dense_cache();
            let already_validated = cache
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .contains(&key);
            if already_validated {
                DenseBitsetReader::open_validated_with_codec(&self.data[start..], self.codec)?
            } else {
                let reader = DenseBitsetReader::open_with_codec(&self.data[start..], self.codec)?;
                let mut guard = cache.write().unwrap_or_else(|e| e.into_inner());
                if guard.len() >= MAX_VALIDATED_DENSE_CACHE {
                    guard.clear();
                }
                guard.insert(key);
                reader
            }
        } else {
            DenseBitsetReader::open_with_codec(&self.data[start..], self.codec)?
        };
        let header = reader.header();
        if header.doc_freq != meta.doc_freq
            || header.total_term_freq != meta.total_term_freq
            || header.has_freqs() != meta.has_freqs
        {
            return Err(PostingsError::CorruptBlock {
                reason: "DENSE_BITSET header disagrees with TermPostingMeta",
            });
        }
        Ok(reader)
    }

    /// Opens a [`DenseBitsetCursor`] positioned before the first docID for a `DENSE_BITSET` term.
    pub fn open_dense_cursor(
        &self,
        meta: TermPostingMeta,
    ) -> Result<DenseBitsetCursor<'a>, PostingsError> {
        Ok(self.open_dense_bitset(meta)?.cursor())
    }

    /// Opens a skip-list accelerated [`SparsePostingsCursor`] for a `SPARSE_WEIGHT` term.
    pub fn open_sparse_cursor(
        &self,
        meta: TermPostingMeta,
    ) -> Result<SparsePostingsCursor<'a>, PostingsError> {
        let Some(quant) = meta.sparse_quant() else {
            return Err(PostingsError::UnsupportedContainerMode {
                mode: meta.container_mode,
            });
        };
        if meta.doc_freq == 0 || meta.doc_freq > MAX_DOC_ID + 1 {
            return Err(PostingsError::InvalidDocCount {
                doc_freq: meta.doc_freq,
            });
        }
        let posting_start = self.local_offset(meta.posting_offset)?;
        if posting_start >= self.data.len() {
            return Err(PostingsError::OffsetOutOfBounds {
                offset: meta.posting_offset,
                virtual_base_offset: self.virtual_base_offset,
                section_len: self.data.len(),
            });
        }
        let skip = if meta.has_skip_list() {
            Some(self.open_skip_list(meta)?)
        } else {
            if meta.skip_offset != 0 {
                return Err(PostingsError::CorruptBlock {
                    reason: "short SPARSE_WEIGHT term must have skip_offset == 0",
                });
            }
            None
        };
        Ok(SparsePostingsCursor::new(
            self.data,
            self.codec,
            self.virtual_base_offset,
            meta,
            quant,
            skip,
        ))
    }

    /// Visits every `(doc_id, freq)` block of a term using caller-owned `[u32; BLOCK_LEN]`
    /// buffers, avoiding the per-term `Box<PostingsCursor>` allocation and 1 KiB buffer copy for
    /// short `VINT_TAIL` lists (`doc_freq < 128`).
    pub fn visit_term_postings(
        &self,
        meta: TermPostingMeta,
        doc_buf: &mut [u32; BLOCK_LEN],
        tf_buf: &mut [u32; BLOCK_LEN],
        mut f: impl FnMut(&[u32], &[u32]) -> quorix_common::QuorixResult<()>,
    ) -> quorix_common::QuorixResult<()> {
        match meta.container_mode {
            CONTAINER_MODE_POSTINGS if !meta.has_skip_list() => {
                if meta.doc_freq == 0 || meta.doc_freq > MAX_DOC_ID + 1 {
                    return Err(PostingsError::InvalidDocCount {
                        doc_freq: meta.doc_freq,
                    }
                    .into());
                }
                let start = self.local_offset(meta.posting_offset)?;
                let decoded = decode_vint_tail(0, &self.data[start..], doc_buf, tf_buf)?;
                if decoded.count != meta.doc_freq as usize {
                    return Err(PostingsError::CorruptBlock {
                        reason: "VINT_TAIL count disagrees with term doc_freq",
                    }
                    .into());
                }
                if decoded.has_freqs != meta.has_freqs {
                    return Err(PostingsError::CorruptBlock {
                        reason: "VINT_TAIL has_freqs flag disagrees with term metadata",
                    }
                    .into());
                }
                f(&doc_buf[..decoded.count], &tf_buf[..decoded.count])
            }
            CONTAINER_MODE_POSTINGS => {
                let mut cursor = self.open_cursor(meta)?;
                loop {
                    let n = cursor.decode_current_block(doc_buf, tf_buf);
                    if n == 0 {
                        break;
                    }
                    f(&doc_buf[..n], &tf_buf[..n])?;
                }
                if let Some(err) = cursor.error() {
                    return Err(err.clone().into());
                }
                Ok(())
            }
            CONTAINER_MODE_DENSE_BITSET => {
                let mut cursor = self.open_dense_cursor(meta)?;
                let mut len = 0usize;
                loop {
                    let doc = cursor.next_doc();
                    if doc == NO_MORE_DOCS {
                        break;
                    }
                    doc_buf[len] = doc;
                    tf_buf[len] = cursor.freq();
                    len += 1;
                    if len == BLOCK_LEN {
                        f(&doc_buf[..len], &tf_buf[..len])?;
                        len = 0;
                    }
                }
                if len > 0 {
                    f(&doc_buf[..len], &tf_buf[..len])?;
                }
                if let Some(err) = cursor.error() {
                    return Err(err.clone().into());
                }
                Ok(())
            }
            mode => Err(PostingsError::UnsupportedContainerMode { mode }.into()),
        }
    }

    /// Opens a unified [`TermPostingCursor`] dispatching on `meta.container_mode`.
    pub fn open_term_cursor(
        &self,
        meta: TermPostingMeta,
    ) -> Result<TermPostingCursor<'a>, PostingsError> {
        match meta.container_mode {
            CONTAINER_MODE_POSTINGS => Ok(TermPostingCursor::Postings(Box::new(
                self.open_cursor(meta)?,
            ))),
            CONTAINER_MODE_DENSE_BITSET => Ok(TermPostingCursor::DenseBitset(Box::new(
                self.open_dense_cursor(meta)?,
            ))),
            mode => Err(PostingsError::UnsupportedContainerMode { mode }),
        }
    }

    /// Opens a skip-list accelerated [`PostingsCursor`] positioned before the first docID.
    pub fn open_cursor(&self, meta: TermPostingMeta) -> Result<PostingsCursor<'a>, PostingsError> {
        if meta.container_mode != CONTAINER_MODE_POSTINGS {
            return Err(PostingsError::UnsupportedContainerMode {
                mode: meta.container_mode,
            });
        }
        if meta.doc_freq == 0 || meta.doc_freq > MAX_DOC_ID + 1 {
            return Err(PostingsError::InvalidDocCount {
                doc_freq: meta.doc_freq,
            });
        }

        let _ = self.local_offset(meta.posting_offset)?;

        let mut doc_buf = [0_u32; BLOCK_LEN];
        let mut tf_buf = [0_u32; BLOCK_LEN];

        if meta.has_skip_list() {
            let skip_start = self.local_offset(meta.skip_offset)?;
            let skip_reader = SkipListReader::open_with_virtual_base(
                &self.data[skip_start..],
                self.virtual_base_offset,
            )?;
            let expected_blocks = meta.total_block_count();
            if skip_reader.total_blocks() != expected_blocks {
                return Err(PostingsError::CorruptBlock {
                    reason: "skip-list total_blocks disagrees with term doc_freq",
                });
            }
            if skip_reader.l1_entries()[0].posting_base_offset != meta.posting_offset {
                return Err(PostingsError::CorruptBlock {
                    reason: "skip-list first posting_base_offset disagrees with term posting_offset",
                });
            }
            Ok(PostingsCursor {
                data: self.data,
                codec: self.codec,
                virtual_base_offset: self.virtual_base_offset,
                meta,
                skip_list: Some(skip_reader),
                total_blocks: expected_blocks,
                tail_fallback_impact: [Impact::new(1, 0)],
                position: CursorState::BeforeStart,
                current_doc: NO_MORE_DOCS,
                current_freq: 0,
                doc_buf,
                tf_buf,
                decoded_block_idx: None,
                block_len: 0,
                idx_in_block: 0,
                active_block_idx: None,
                bulk_consumed_block: None,
                shallow_state: ShallowState::Initial,
                decoded_block_count: 0,
                last_error: None,
            })
        } else {
            let start = self.local_offset(meta.posting_offset)?;
            let decoded = decode_vint_tail(0, &self.data[start..], &mut doc_buf, &mut tf_buf)?;
            if decoded.count != meta.doc_freq as usize {
                return Err(PostingsError::CorruptBlock {
                    reason: "VINT_TAIL count disagrees with term doc_freq",
                });
            }
            if decoded.has_freqs != meta.has_freqs {
                return Err(PostingsError::CorruptBlock {
                    reason: "VINT_TAIL has_freqs flag disagrees with term metadata",
                });
            }
            let max_tf = tf_buf[..decoded.count].iter().copied().max().unwrap_or(1);
            Ok(PostingsCursor {
                data: self.data,
                codec: self.codec,
                virtual_base_offset: self.virtual_base_offset,
                meta,
                skip_list: None,
                total_blocks: 1,
                tail_fallback_impact: [Impact::new(max_tf, 0)],
                position: CursorState::BeforeStart,
                current_doc: NO_MORE_DOCS,
                current_freq: 0,
                doc_buf,
                tf_buf,
                decoded_block_idx: Some(0),
                block_len: decoded.count,
                idx_in_block: 0,
                active_block_idx: None,
                bulk_consumed_block: None,
                shallow_state: ShallowState::Initial,
                decoded_block_count: 1,
                last_error: None,
            })
        }
    }

    fn local_offset(&self, absolute_offset: u64) -> Result<usize, PostingsError> {
        let local = absolute_offset
            .checked_sub(self.virtual_base_offset)
            .ok_or(PostingsError::OffsetOutOfBounds {
                offset: absolute_offset,
                virtual_base_offset: self.virtual_base_offset,
                section_len: self.data.len(),
            })?;
        let idx = usize::try_from(local).map_err(|_| PostingsError::OffsetOutOfBounds {
            offset: absolute_offset,
            virtual_base_offset: self.virtual_base_offset,
            section_len: self.data.len(),
        })?;
        if idx >= self.data.len() {
            return Err(PostingsError::OffsetOutOfBounds {
                offset: absolute_offset,
                virtual_base_offset: self.virtual_base_offset,
                section_len: self.data.len(),
            });
        }
        Ok(idx)
    }
}

/// Streaming single-term encoder for [`PostingsSectionWriter`].
///
/// Produces byte-for-byte identical output to [`PostingsSectionWriter::write_term`] while holding
/// only one 128-doc block on the stack plus one [`SkipBlockRecord`] per full block.
pub struct PostingsTermStream<'a> {
    writer: &'a mut PostingsSectionWriter,
    has_freqs: bool,
    start_buf_len: usize,
    doc_block: [u32; BLOCK_LEN],
    tf_block: [u32; BLOCK_LEN],
    impacts: ImpactFrontier,
    blk_len: usize,
    full_blocks: usize,
    base_doc_id: u32,
    prev_doc_id: Option<u32>,
    doc_freq: u32,
    total_term_freq: u64,
    first_posting_offset: Option<u64>,
    skip_records: Vec<SkipBlockRecord>,
    finished: bool,
}

impl PostingsTermStream<'_> {
    /// Appends one posting in strictly ascending `doc_id` order.
    pub fn push(&mut self, doc_id: u32, freq: u32, norm: u8) -> Result<(), PostingsError> {
        if doc_id > MAX_DOC_ID {
            return Err(PostingsError::DocIdOutOfRange { doc_id });
        }
        if self.prev_doc_id.is_some_and(|prev| doc_id <= prev) {
            return Err(PostingsError::NonMonotonicDocIds);
        }
        if freq == 0 {
            return Err(PostingsError::InvalidFrequency { freq });
        }
        let next_df = self
            .doc_freq
            .checked_add(1)
            .filter(|&df| df <= MAX_DOC_ID + 1)
            .ok_or(PostingsError::InvalidDocCount {
                doc_freq: self.doc_freq,
            })?;
        let eff_freq = if self.has_freqs { freq } else { 1 };
        let next_ttf = self
            .total_term_freq
            .checked_add(u64::from(eff_freq))
            .ok_or(PostingsError::LayoutOverflow {
                reason: "total_term_freq overflowed u64",
            })?;

        self.prev_doc_id = Some(doc_id);
        self.doc_freq = next_df;
        self.total_term_freq = next_ttf;
        self.doc_block[self.blk_len] = doc_id;
        self.tf_block[self.blk_len] = eff_freq;
        self.impacts.push(eff_freq, norm);
        self.blk_len += 1;

        if self.blk_len == BLOCK_LEN {
            self.flush_full_block()?;
        }
        Ok(())
    }

    fn flush_full_block(&mut self) -> Result<(), PostingsError> {
        self.writer.align_to_cache_line()?;
        let abs_off = self.writer.current_abs_offset()?;
        let mut doc_packed = [0_u8; MAX_ENCODED_BYTES];
        let mut tf_packed = [0_u8; MAX_ENCODED_BYTES];
        let (doc_bw, doc_len) =
            self.writer
                .codec
                .pack_doc_ids(self.base_doc_id, &self.doc_block, &mut doc_packed)?;
        let (tf_bw, tf_len, all_tf_one) = if self.has_freqs {
            let (hdr, len) = self.writer.codec.pack_tfs(&self.tf_block, &mut tf_packed)?;
            (hdr.bit_width, len, hdr.all_tf_one)
        } else {
            (0, 0, true)
        };

        let mut header = [0_u8; SIMD_BLOCK_HEADER_LEN];
        let mut flags = BLOCK_TAG_SIMD_BP128;
        if self.has_freqs {
            flags |= BLOCK_FLAG_HAS_FREQS;
        }
        if all_tf_one {
            flags |= BLOCK_FLAG_ALL_TF_ONE;
        }
        header[0] = flags;
        header[1] = doc_bw;
        header[2] = tf_bw;

        self.writer.buf.extend_from_slice(&header);
        self.writer.buf.extend_from_slice(&doc_packed[..doc_len]);
        if self.has_freqs && !all_tf_one {
            self.writer.align_to_cache_line()?;
            self.writer.buf.extend_from_slice(&tf_packed[..tf_len]);
        }

        let last_doc_id = self.doc_block[BLOCK_LEN - 1];
        if self.first_posting_offset.is_none() {
            self.first_posting_offset = Some(abs_off);
        }
        self.skip_records.push(SkipBlockRecord {
            last_doc_id,
            absolute_posting_offset: abs_off,
            impacts: std::mem::replace(&mut self.impacts, ImpactFrontier::new()),
        });
        self.base_doc_id = last_doc_id;
        self.blk_len = 0;
        self.full_blocks += 1;
        Ok(())
    }

    /// Finalizes the term's posting blocks and optional skip list, returning [`TermPostingMeta`].
    pub fn finish(mut self) -> Result<TermPostingMeta, PostingsError> {
        if self.doc_freq == 0 {
            return Err(PostingsError::EmptyPostings);
        }
        if self.full_blocks == 0 {
            let posting_offset = self.writer.current_abs_offset()?;
            encode_vint_tail(
                0,
                &self.doc_block[..self.blk_len],
                self.has_freqs.then_some(&self.tf_block[..self.blk_len]),
                &mut self.writer.buf,
            )?;
            self.writer.flush_term_if_spilled()?;
            self.finished = true;
            return Ok(TermPostingMeta {
                posting_offset,
                skip_offset: 0,
                doc_freq: self.doc_freq,
                total_term_freq: self.total_term_freq,
                has_freqs: self.has_freqs,
                container_mode: CONTAINER_MODE_POSTINGS,
            });
        }

        if self.blk_len > 0 {
            let abs_off = self.writer.current_abs_offset()?;
            encode_vint_tail(
                self.base_doc_id,
                &self.doc_block[..self.blk_len],
                self.has_freqs.then_some(&self.tf_block[..self.blk_len]),
                &mut self.writer.buf,
            )?;
            let last_doc_id = self.doc_block[self.blk_len - 1];
            self.skip_records.push(SkipBlockRecord {
                last_doc_id,
                absolute_posting_offset: abs_off,
                impacts: std::mem::replace(&mut self.impacts, ImpactFrontier::new()),
            });
        }

        let skip_offset = self.writer.current_abs_offset()?;
        encode_skip_list(&self.skip_records, &mut self.writer.buf)?;
        self.writer.flush_term_if_spilled()?;
        self.finished = true;
        Ok(TermPostingMeta {
            posting_offset: self
                .first_posting_offset
                .expect("at least one full block emitted"),
            skip_offset,
            doc_freq: self.doc_freq,
            total_term_freq: self.total_term_freq,
            has_freqs: self.has_freqs,
            container_mode: CONTAINER_MODE_POSTINGS,
        })
    }
}

impl Drop for PostingsTermStream<'_> {
    fn drop(&mut self) {
        if !self.finished {
            self.writer.buf.truncate(self.start_buf_len);
        }
    }
}

fn validate_postings(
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

/// Unified cursor over either a `SIMD-BP128` + `VINT_TAIL` posting list or a `DENSE_BITSET`
/// container.
#[derive(Debug)]
pub enum TermPostingCursor<'a> {
    /// Standard `CONTAINER_MODE_POSTINGS` cursor (boxed to keep enum size compact).
    Postings(Box<PostingsCursor<'a>>),
    /// Dense 4096-docID chunk `CONTAINER_MODE_DENSE_BITSET` cursor (boxed to keep enum size compact).
    DenseBitset(Box<DenseBitsetCursor<'a>>),
}

impl TermPostingCursor<'_> {
    /// Returns the current document ID, or [`NO_MORE_DOCS`] before start or after exhaustion.
    #[must_use]
    #[inline]
    pub const fn doc(&self) -> u32 {
        match self {
            Self::Postings(cursor) => cursor.doc(),
            Self::DenseBitset(cursor) => cursor.doc(),
        }
    }

    /// Returns the current term frequency, or `0` before start or after exhaustion.
    #[must_use]
    #[inline]
    pub fn freq(&self) -> u32 {
        match self {
            Self::Postings(cursor) => cursor.freq(),
            Self::DenseBitset(cursor) => cursor.freq(),
        }
    }

    /// Advances to the next matching document, returning [`NO_MORE_DOCS`] at EOF.
    #[inline]
    pub fn next_doc(&mut self) -> u32 {
        match self {
            Self::Postings(cursor) => cursor.next_doc(),
            Self::DenseBitset(cursor) => cursor.next_doc(),
        }
    }

    /// Advances to the first matching document with `doc_id >= target`.
    #[inline]
    pub fn advance(&mut self, target: u32) -> u32 {
        match self {
            Self::Postings(cursor) => cursor.advance(target),
            Self::DenseBitset(cursor) => cursor.advance(target),
        }
    }

    /// Advances past all matching documents with `doc_id < target`, returning
    /// `(first_doc >= target (or NO_MORE_DOCS), sum of tf of every passed doc)`.
    ///
    /// Strictly equivalent to repeatedly calling [`Self::next_doc`] while `doc < target` and
    /// summing [`Self::freq`] of each passed document (excluding both the starting current
    /// document and the returned document).
    #[inline]
    pub fn advance_summing_tf(&mut self, target: u32) -> (u32, u64) {
        match self {
            Self::DenseBitset(cursor) => cursor.advance_summing_tf(target),
            Self::Postings(cursor) => {
                let mut skipped_tf = 0_u64;
                loop {
                    let doc = cursor.next_doc();
                    if doc == NO_MORE_DOCS || doc >= target {
                        return (doc, skipped_tf);
                    }
                    skipped_tf = skipped_tf.saturating_add(u64::from(cursor.freq()));
                }
            }
        }
    }

    /// Returns the first deferred decoding error encountered during iteration, if any.
    #[must_use]
    #[inline]
    pub fn error(&self) -> Option<&PostingsError> {
        match self {
            Self::Postings(cursor) => cursor.error(),
            Self::DenseBitset(cursor) => cursor.error(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CursorState {
    BeforeStart,
    AtDoc,
    Exhausted,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ShallowState {
    Initial,
    AtWindow {
        l1_idx: usize,
        local_idx: usize,
        block_index: usize,
        up_to: u32,
    },
    Exhausted,
}

/// Skip-list accelerated postings iterator supporting BMW shallow pruning and bulk 128-doc SIMD decode.
#[derive(Debug)]
pub struct PostingsCursor<'a> {
    data: &'a [u8],
    codec: Bp128Codec,
    virtual_base_offset: u64,
    meta: TermPostingMeta,
    skip_list: Option<SkipListReader<'a>>,
    total_blocks: usize,
    tail_fallback_impact: [Impact; 1],
    position: CursorState,
    current_doc: u32,
    current_freq: u32,
    doc_buf: [u32; BLOCK_LEN],
    tf_buf: [u32; BLOCK_LEN],
    decoded_block_idx: Option<usize>,
    block_len: usize,
    idx_in_block: usize,
    active_block_idx: Option<usize>,
    bulk_consumed_block: Option<usize>,
    shallow_state: ShallowState,
    decoded_block_count: usize,
    last_error: Option<PostingsError>,
}

impl<'a> PostingsCursor<'a> {
    /// Returns the current document ID, or [`NO_MORE_DOCS`] before start or after exhaustion.
    #[must_use]
    #[inline]
    pub const fn doc(&self) -> u32 {
        match self.position {
            CursorState::AtDoc => self.current_doc,
            CursorState::BeforeStart | CursorState::Exhausted => NO_MORE_DOCS,
        }
    }

    /// Returns the current term frequency, or `0` before start or after exhaustion.
    #[must_use]
    #[inline]
    pub const fn freq(&self) -> u32 {
        match self.position {
            CursorState::AtDoc => self.current_freq,
            CursorState::BeforeStart | CursorState::Exhausted => 0,
        }
    }

    /// Returns the term metadata backing this cursor.
    #[must_use]
    #[inline]
    pub const fn meta(&self) -> TermPostingMeta {
        self.meta
    }

    /// Returns the number of posting blocks decoded from Section 2 so far.
    #[must_use]
    #[inline]
    pub const fn decoded_block_count(&self) -> usize {
        self.decoded_block_count
    }

    /// Returns the total number of posting blocks in this term's posting list.
    #[must_use]
    #[inline]
    pub const fn total_blocks(&self) -> usize {
        self.total_blocks
    }

    /// Returns the first deferred decoding error encountered during iteration, if any.
    #[must_use]
    #[inline]
    pub const fn error(&self) -> Option<&PostingsError> {
        self.last_error.as_ref()
    }

    /// Advances to the next document in strictly ascending order, returning [`NO_MORE_DOCS`] at EOF.
    pub fn next_doc(&mut self) -> u32 {
        match self.position {
            CursorState::Exhausted => NO_MORE_DOCS,
            CursorState::BeforeStart => {
                if self.bulk_consumed_block.is_some() {
                    let next_block = self.bulk_consumed_block.expect("checked Some") + 1;
                    self.load_first_doc_of_block(next_block)
                } else {
                    self.load_first_doc_of_block(0)
                }
            }
            CursorState::AtDoc => {
                if self.bulk_consumed_block == self.active_block_idx
                    && self.active_block_idx.is_some()
                {
                    let next_block = self.active_block_idx.expect("checked Some") + 1;
                    return self.load_first_doc_of_block(next_block);
                }
                if self.decoded_block_idx == self.active_block_idx
                    && self.idx_in_block + 1 < self.block_len
                {
                    self.idx_in_block += 1;
                    self.current_doc = self.doc_buf[self.idx_in_block];
                    self.current_freq = self.tf_buf[self.idx_in_block];
                    return self.current_doc;
                }
                let next_block = self.active_block_idx.map_or(0, |idx| idx + 1);
                self.load_first_doc_of_block(next_block)
            }
        }
    }

    /// Advances to the first posting with `doc_id >= target`, returning [`NO_MORE_DOCS`] past EOF.
    ///
    /// Forward-only: when positioned at `doc >= target`, returns the current docID unchanged.
    pub fn advance(&mut self, target: u32) -> u32 {
        if self.position == CursorState::Exhausted {
            return NO_MORE_DOCS;
        }
        if target == NO_MORE_DOCS {
            return self.exhaust();
        }
        if self.position == CursorState::AtDoc && target <= self.current_doc {
            return self.current_doc;
        }

        // Fast path: target lies inside the currently decoded block buffer.
        if self.position == CursorState::AtDoc
            && self.decoded_block_idx == self.active_block_idx
            && self.block_len > 0
            && target <= self.doc_buf[self.block_len - 1]
        {
            let search_start = self.idx_in_block + 1;
            let rel = self.doc_buf[search_start..self.block_len].partition_point(|&d| d < target);
            let idx = search_start + rel;
            if idx < self.block_len {
                self.idx_in_block = idx;
                self.current_doc = self.doc_buf[idx];
                self.current_freq = self.tf_buf[idx];
                self.bulk_consumed_block = None;
                return self.current_doc;
            }
            return self.exhaust();
        }

        // Tail-only term (< 128 postings): buffer is already decoded on open.
        if self.skip_list.is_none() {
            let search_start = if self.position == CursorState::AtDoc {
                self.idx_in_block + 1
            } else {
                0
            };
            if search_start >= self.block_len {
                return self.exhaust();
            }
            let rel = self.doc_buf[search_start..self.block_len].partition_point(|&d| d < target);
            let idx = search_start + rel;
            if idx >= self.block_len {
                return self.exhaust();
            }
            self.idx_in_block = idx;
            self.current_doc = self.doc_buf[idx];
            self.current_freq = self.tf_buf[idx];
            self.active_block_idx = Some(0);
            self.bulk_consumed_block = None;
            self.position = CursorState::AtDoc;
            let tail_last = self.doc_buf[self.block_len - 1];
            self.shallow_state = ShallowState::AtWindow {
                l1_idx: 0,
                local_idx: 0,
                block_index: 0,
                up_to: tail_last,
            };
            return self.current_doc;
        }

        // Skip-list accelerated jump straight to target block.
        let (block_index, up_to, abs_offset, base_doc_id) = {
            let skip = self.skip_list.as_mut().expect("skip_list present");
            let window = match skip.advance_shallow(target) {
                Ok(Some(w)) => w,
                Ok(None) => return self.exhaust(),
                Err(err) => return self.fail(PostingsError::from(err)),
            };
            let b_idx = window.block_index;
            let u = window.up_to;
            let off = window.absolute_posting_offset;
            let base = match skip.base_doc_id_for_block(b_idx) {
                Ok(b) => b,
                Err(err) => return self.fail(PostingsError::from(err)),
            };
            (b_idx, u, off, base)
        };

        self.set_shallow_window(block_index, up_to);

        if self.decoded_block_idx != Some(block_index) {
            let mut doc_tmp = [0_u32; BLOCK_LEN];
            let mut tf_tmp = [0_u32; BLOCK_LEN];
            let n = match self.decode_block_into(
                block_index,
                abs_offset,
                base_doc_id,
                &mut doc_tmp,
                &mut tf_tmp,
            ) {
                Ok(n) => n,
                Err(err) => return self.fail(err),
            };
            self.doc_buf = doc_tmp;
            self.tf_buf = tf_tmp;
            self.block_len = n;
            self.decoded_block_idx = Some(block_index);
            self.decoded_block_count += 1;
        }

        let idx = self.doc_buf[..self.block_len].partition_point(|&d| d < target);
        if idx >= self.block_len {
            return self.fail(PostingsError::CorruptBlock {
                reason: "target within skip window was absent from decoded posting block",
            });
        }
        self.idx_in_block = idx;
        self.current_doc = self.doc_buf[idx];
        self.current_freq = self.tf_buf[idx];
        self.active_block_idx = Some(block_index);
        self.bulk_consumed_block = None;
        self.position = CursorState::AtDoc;
        self.current_doc
    }

    /// Moves the shallow skip window to the block containing `target` without decoding postings.
    ///
    /// Returns the inclusive upper-bound docID (`up_to`) for that block, or [`NO_MORE_DOCS`] past EOF.
    pub fn advance_shallow(&mut self, target: u32) -> u32 {
        if self.position == CursorState::Exhausted || target == NO_MORE_DOCS {
            self.shallow_state = ShallowState::Exhausted;
            return NO_MORE_DOCS;
        }
        let eff_target = if self.position == CursorState::AtDoc {
            target.max(self.current_doc)
        } else {
            target
        };

        let Some(skip) = self.skip_list.as_mut() else {
            if self.block_len == 0 {
                self.shallow_state = ShallowState::Exhausted;
                return NO_MORE_DOCS;
            }
            let tail_last = self.doc_buf[self.block_len - 1];
            if eff_target <= tail_last {
                self.shallow_state = ShallowState::AtWindow {
                    l1_idx: 0,
                    local_idx: 0,
                    block_index: 0,
                    up_to: tail_last,
                };
                return tail_last;
            }
            self.shallow_state = ShallowState::Exhausted;
            return NO_MORE_DOCS;
        };

        match skip.advance_shallow(eff_target) {
            Ok(Some(window)) => {
                let block_index = window.block_index;
                let up_to = window.up_to;
                self.set_shallow_window(block_index, up_to);
                up_to
            }
            Ok(None) => {
                self.shallow_state = ShallowState::Exhausted;
                NO_MORE_DOCS
            }
            Err(err) => self.fail(PostingsError::from(err)),
        }
    }

    /// Returns the Pareto impact frontier for the current shallow window (or L1 superblock 0
    /// prior to the first `advance_shallow` call).
    #[must_use]
    pub fn impacts(&self) -> &[Impact] {
        if self.position == CursorState::Exhausted {
            return &[];
        }
        match (&self.skip_list, self.shallow_state) {
            (_, ShallowState::Exhausted) => &[],
            (None, _) => &self.tail_fallback_impact,
            (Some(skip), ShallowState::Initial) => skip
                .l1_entries()
                .first()
                .map_or(&[], |entry| entry.superblock_impacts.as_slice()),
            (
                Some(skip),
                ShallowState::AtWindow {
                    l1_idx, local_idx, ..
                },
            ) => skip
                .cached_l0_impacts(l1_idx, local_idx)
                .unwrap_or_else(|| {
                    skip.l1_entries()
                        .get(l1_idx)
                        .map_or(&[], |entry| entry.superblock_impacts.as_slice())
                }),
        }
    }

    /// Returns `(superblock_up_to, superblock_impacts)` for coarse L1 pruning before L0 decode.
    #[must_use]
    pub fn superblock_impacts(&self, target: u32) -> Option<(u32, &[Impact])> {
        if self.position == CursorState::Exhausted || target == NO_MORE_DOCS {
            return None;
        }
        if let Some(skip) = self.skip_list.as_ref() {
            let win = skip.superblock_window_for(target)?;
            return Some((win.up_to, win.impacts));
        }
        let tail_last = *self.doc_buf[..self.block_len].last()?;
        (target <= tail_last).then_some((tail_last, &self.tail_fallback_impact))
    }

    /// Calls `f` with a sound set of Pareto [`Impact`]s covering all postings in
    /// `[from_doc, up_to]` (inclusive).
    pub fn for_each_impact_in_range(&self, from_doc: u32, up_to: u32, mut f: impl FnMut(Impact)) {
        if self.position == CursorState::Exhausted || from_doc > up_to || from_doc == NO_MORE_DOCS {
            return;
        }
        if let Some(skip) = self.skip_list.as_ref() {
            if let ShallowState::AtWindow {
                l1_idx,
                local_idx,
                up_to: shallow_up_to,
                ..
            } = self.shallow_state
                && up_to <= shallow_up_to
                && let Some((block_min_doc, block_last_doc, impacts)) =
                    skip.cached_l0_block_bounds(l1_idx, local_idx)
                && from_doc >= block_min_doc
                && up_to <= block_last_doc
            {
                for impact in impacts {
                    f(*impact);
                }
                return;
            }
            let l1 = skip.l1_entries();
            let start = l1.partition_point(|entry| entry.last_doc_id < from_doc);
            for entry in &l1[start..] {
                for impact in entry.superblock_impacts.as_slice() {
                    f(*impact);
                }
                if entry.last_doc_id >= up_to {
                    break;
                }
            }
        } else if self.block_len > 0
            && from_doc <= self.doc_buf[self.block_len - 1]
            && up_to >= self.doc_buf[0]
        {
            f(self.tail_fallback_impact[0]);
        }
    }

    /// Bulk-decodes the next target posting block directly into `doc_out` and `tf_out`.
    ///
    /// Supports pure bulk loops, `advance_shallow` + bulk decode (zero intermediate copy), and
    /// `advance` + bulk decode. Returns the number of postings decoded (`0` when exhausted).
    pub fn decode_current_block(
        &mut self,
        doc_out: &mut [u32; BLOCK_LEN],
        tf_out: &mut [u32; BLOCK_LEN],
    ) -> usize {
        if self.position == CursorState::Exhausted || self.shallow_state == ShallowState::Exhausted
        {
            return 0;
        }

        let target_block = match (self.position, self.shallow_state) {
            (CursorState::AtDoc, ShallowState::AtWindow { block_index, .. })
                if Some(block_index) != self.bulk_consumed_block
                    && Some(block_index) >= self.active_block_idx =>
            {
                block_index
            }
            (CursorState::AtDoc, _) => match self.bulk_consumed_block {
                Some(consumed) => consumed + 1,
                None => self.active_block_idx.unwrap_or(0),
            },
            (CursorState::BeforeStart, ShallowState::AtWindow { block_index, .. }) => {
                match self.bulk_consumed_block {
                    Some(consumed) if block_index == consumed => consumed + 1,
                    Some(consumed) if block_index < consumed => consumed + 1,
                    _ => block_index,
                }
            }
            (CursorState::BeforeStart, _) => self.bulk_consumed_block.map_or(0, |c| c + 1),
            (CursorState::Exhausted, _) => return 0,
        };

        if target_block >= self.total_blocks {
            self.exhaust();
            return 0;
        }

        let count = if self.decoded_block_idx == Some(target_block) {
            let n = self.block_len;
            doc_out[..n].copy_from_slice(&self.doc_buf[..n]);
            tf_out[..n].copy_from_slice(&self.tf_buf[..n]);
            if let Some(skip) = self.skip_list.as_mut() {
                if let Ok(Some(w)) = skip.window_for_block(target_block) {
                    let up_to = w.up_to;
                    self.set_shallow_window(target_block, up_to);
                }
            } else if n > 0 {
                self.shallow_state = ShallowState::AtWindow {
                    l1_idx: 0,
                    local_idx: 0,
                    block_index: 0,
                    up_to: doc_out[n - 1],
                };
            }
            n
        } else {
            let (up_to, abs_offset, base_doc_id) = {
                let Some(skip) = self.skip_list.as_mut() else {
                    self.fail(PostingsError::CorruptBlock {
                        reason: "tail-only cursor unexpectedly missed cached block 0",
                    });
                    return 0;
                };
                let window = match skip.window_for_block(target_block) {
                    Ok(Some(w)) => w,
                    Ok(None) => {
                        self.exhaust();
                        return 0;
                    }
                    Err(err) => {
                        self.fail(PostingsError::from(err));
                        return 0;
                    }
                };
                let u = window.up_to;
                let off = window.absolute_posting_offset;
                let base = match skip.base_doc_id_for_block(target_block) {
                    Ok(b) => b,
                    Err(err) => {
                        self.fail(PostingsError::from(err));
                        return 0;
                    }
                };
                (u, off, base)
            };

            let n = match self.decode_block_into(
                target_block,
                abs_offset,
                base_doc_id,
                doc_out,
                tf_out,
            ) {
                Ok(n) => n,
                Err(err) => {
                    self.fail(err);
                    return 0;
                }
            };
            self.decoded_block_count += 1;
            self.set_shallow_window(target_block, up_to);
            self.decoded_block_idx = None;
            n
        };

        self.bulk_consumed_block = Some(target_block);
        self.active_block_idx = Some(target_block);
        if count > 0 {
            self.position = CursorState::AtDoc;
            self.current_doc = doc_out[count - 1];
            self.current_freq = tf_out[count - 1];
        }
        count
    }

    fn load_first_doc_of_block(&mut self, block_index: usize) -> u32 {
        if block_index >= self.total_blocks {
            return self.exhaust();
        }
        if self.decoded_block_idx != Some(block_index) {
            let (up_to, abs_offset, base_doc_id) = {
                let Some(skip) = self.skip_list.as_mut() else {
                    return self.fail(PostingsError::CorruptBlock {
                        reason: "tail-only cursor unexpectedly missed cached block 0",
                    });
                };
                let window = match skip.window_for_block(block_index) {
                    Ok(Some(w)) => w,
                    Ok(None) => return self.exhaust(),
                    Err(err) => return self.fail(PostingsError::from(err)),
                };
                let u = window.up_to;
                let off = window.absolute_posting_offset;
                let base = match skip.base_doc_id_for_block(block_index) {
                    Ok(b) => b,
                    Err(err) => return self.fail(PostingsError::from(err)),
                };
                (u, off, base)
            };

            let mut doc_tmp = [0_u32; BLOCK_LEN];
            let mut tf_tmp = [0_u32; BLOCK_LEN];
            let n = match self.decode_block_into(
                block_index,
                abs_offset,
                base_doc_id,
                &mut doc_tmp,
                &mut tf_tmp,
            ) {
                Ok(n) => n,
                Err(err) => return self.fail(err),
            };
            self.doc_buf = doc_tmp;
            self.tf_buf = tf_tmp;
            self.block_len = n;
            self.decoded_block_idx = Some(block_index);
            self.decoded_block_count += 1;
            self.set_shallow_window(block_index, up_to);
        } else if self.skip_list.is_none() && self.block_len > 0 {
            self.shallow_state = ShallowState::AtWindow {
                l1_idx: 0,
                local_idx: 0,
                block_index: 0,
                up_to: self.doc_buf[self.block_len - 1],
            };
        }

        if self.block_len == 0 {
            return self.exhaust();
        }
        self.idx_in_block = 0;
        self.current_doc = self.doc_buf[0];
        self.current_freq = self.tf_buf[0];
        self.active_block_idx = Some(block_index);
        self.bulk_consumed_block = None;
        self.position = CursorState::AtDoc;
        self.current_doc
    }

    fn decode_block_into(
        &self,
        block_index: usize,
        abs_offset: u64,
        base_doc_id: u32,
        doc_out: &mut [u32; BLOCK_LEN],
        tf_out: &mut [u32; BLOCK_LEN],
    ) -> Result<usize, PostingsError> {
        let local_offset = self.local_offset(abs_offset)?;
        let expected_len = if block_index < self.meta.full_block_count() {
            BLOCK_LEN
        } else {
            self.meta.tail_len()
        };

        if expected_len == BLOCK_LEN {
            if !abs_offset.is_multiple_of(POSTINGS_BLOCK_ALIGN as u64) {
                return Err(PostingsError::CorruptBlock {
                    reason: "SIMD-BP128 block offset is not 64B-aligned",
                });
            }
            let header_end = local_offset.checked_add(SIMD_BLOCK_HEADER_LEN).ok_or(
                PostingsError::LayoutOverflow {
                    reason: "SIMD block header end overflow",
                },
            )?;
            if header_end > self.data.len() {
                return Err(PostingsError::CorruptBlock {
                    reason: "truncated SIMD-BP128 block header",
                });
            }
            let header = &self.data[local_offset..header_end];
            let flags = header[0];
            if (flags & SIMD_BLOCK_RESERVED_MASK) != 0 {
                return Err(PostingsError::CorruptBlock {
                    reason: "non-zero reserved bits in SIMD-BP128 block header",
                });
            }
            if (flags & BLOCK_TAG_MASK) != BLOCK_TAG_SIMD_BP128 {
                return Err(PostingsError::CorruptBlock {
                    reason: "expected BLOCK_TAG_SIMD_BP128 header tag",
                });
            }
            if header[3..SIMD_BLOCK_HEADER_LEN].iter().any(|&b| b != 0) {
                return Err(PostingsError::CorruptBlock {
                    reason: "non-zero reserved header bytes in SIMD-BP128 block",
                });
            }
            let has_freqs = (flags & BLOCK_FLAG_HAS_FREQS) != 0;
            let all_tf_one = (flags & BLOCK_FLAG_ALL_TF_ONE) != 0;
            if has_freqs != self.meta.has_freqs {
                return Err(PostingsError::CorruptBlock {
                    reason: "SIMD-BP128 has_freqs flag disagrees with term metadata",
                });
            }
            if !has_freqs && !all_tf_one {
                return Err(PostingsError::CorruptBlock {
                    reason: "SIMD-BP128 block without freqs must set ALL_TF_ONE",
                });
            }

            let doc_bw = header[1];
            let tf_bw = header[2];
            if doc_bw > MAX_BIT_WIDTH || tf_bw > MAX_BIT_WIDTH {
                return Err(PostingsError::CorruptBlock {
                    reason: "SIMD-BP128 bit width exceeds 32",
                });
            }
            if all_tf_one && tf_bw != 0 {
                return Err(PostingsError::CorruptBlock {
                    reason: "SIMD-BP128 ALL_TF_ONE block must have tf_bit_width == 0",
                });
            }

            let doc_len = encoded_bytes(doc_bw);
            let doc_end = header_end
                .checked_add(doc_len)
                .ok_or(PostingsError::LayoutOverflow {
                    reason: "SIMD doc payload end overflow",
                })?;
            if doc_end > self.data.len() {
                return Err(PostingsError::CorruptBlock {
                    reason: "truncated SIMD-BP128 docID payload",
                });
            }
            self.codec.unpack_doc_ids(
                base_doc_id,
                doc_bw,
                &self.data[header_end..doc_end],
                doc_out,
            )?;

            if has_freqs && !all_tf_one {
                let doc_end_abs = self.virtual_base_offset.checked_add(doc_end as u64).ok_or(
                    PostingsError::LayoutOverflow {
                        reason: "tf alignment absolute offset overflow",
                    },
                )?;
                let tf_abs = doc_end_abs
                    .checked_next_multiple_of(POSTINGS_BLOCK_ALIGN as u64)
                    .ok_or(PostingsError::LayoutOverflow {
                        reason: "tf alignment overflow",
                    })?;
                let tf_start = self.local_offset(tf_abs)?;
                let tf_len = encoded_bytes(tf_bw);
                let tf_end = tf_start
                    .checked_add(tf_len)
                    .ok_or(PostingsError::LayoutOverflow {
                        reason: "SIMD tf payload end overflow",
                    })?;
                if tf_end > self.data.len() {
                    return Err(PostingsError::CorruptBlock {
                        reason: "truncated SIMD-BP128 tf payload",
                    });
                }
                self.codec
                    .unpack_raw(tf_bw, &self.data[tf_start..tf_end], tf_out)?;
            } else {
                tf_out.fill(1);
            }

            Ok(BLOCK_LEN)
        } else {
            let decoded =
                decode_vint_tail(base_doc_id, &self.data[local_offset..], doc_out, tf_out)?;
            if decoded.count != expected_len {
                return Err(PostingsError::CorruptBlock {
                    reason: "trailing VINT_TAIL count disagrees with term metadata",
                });
            }
            if decoded.has_freqs != self.meta.has_freqs {
                return Err(PostingsError::CorruptBlock {
                    reason: "trailing VINT_TAIL has_freqs disagrees with term metadata",
                });
            }
            Ok(decoded.count)
        }
    }

    fn local_offset(&self, absolute_offset: u64) -> Result<usize, PostingsError> {
        let local = absolute_offset
            .checked_sub(self.virtual_base_offset)
            .ok_or(PostingsError::OffsetOutOfBounds {
                offset: absolute_offset,
                virtual_base_offset: self.virtual_base_offset,
                section_len: self.data.len(),
            })?;
        let idx = usize::try_from(local).map_err(|_| PostingsError::OffsetOutOfBounds {
            offset: absolute_offset,
            virtual_base_offset: self.virtual_base_offset,
            section_len: self.data.len(),
        })?;
        if idx >= self.data.len() {
            return Err(PostingsError::OffsetOutOfBounds {
                offset: absolute_offset,
                virtual_base_offset: self.virtual_base_offset,
                section_len: self.data.len(),
            });
        }
        Ok(idx)
    }

    #[inline]
    fn set_shallow_window(&mut self, block_index: usize, up_to: u32) {
        self.shallow_state = ShallowState::AtWindow {
            l1_idx: block_index / L1_SUPERBLOCK_BLOCKS,
            local_idx: block_index % L1_SUPERBLOCK_BLOCKS,
            block_index,
            up_to,
        };
    }

    #[inline]
    fn exhaust(&mut self) -> u32 {
        self.position = CursorState::Exhausted;
        self.shallow_state = ShallowState::Exhausted;
        self.current_doc = NO_MORE_DOCS;
        self.current_freq = 0;
        NO_MORE_DOCS
    }

    #[inline]
    fn fail(&mut self, err: PostingsError) -> u32 {
        if self.last_error.is_none() {
            self.last_error = Some(err);
        }
        self.exhaust()
    }
}

/// Skip-list accelerated postings iterator over `SPARSE_WEIGHT` (1B / 2B quantized positive float
/// weight) posting blocks.
#[derive(Debug)]
pub struct SparsePostingsCursor<'a> {
    data: &'a [u8],
    codec: Bp128Codec,
    virtual_base_offset: u64,
    meta: TermPostingMeta,
    quant: SparseWeightQuant,
    skip: Option<SkipListReader<'a>>,
    state: CursorState,
    shallow_state: ShallowState,
    doc_buf: [u32; BLOCK_LEN],
    code_buf: [u32; BLOCK_LEN],
    block_len: usize,
    block_idx: usize,
    block_cursor: usize,
    loaded_block_index: Option<usize>,
    loaded_block_max_weight: f32,
    current_doc: u32,
    current_code: u32,
    decoded_blocks: usize,
    last_error: Option<PostingsError>,
}

impl<'a> SparsePostingsCursor<'a> {
    fn new(
        data: &'a [u8],
        codec: Bp128Codec,
        virtual_base_offset: u64,
        meta: TermPostingMeta,
        quant: SparseWeightQuant,
        skip: Option<SkipListReader<'a>>,
    ) -> Self {
        Self {
            data,
            codec,
            virtual_base_offset,
            meta,
            quant,
            skip,
            state: CursorState::BeforeStart,
            shallow_state: ShallowState::Initial,
            doc_buf: [0_u32; BLOCK_LEN],
            code_buf: [0_u32; BLOCK_LEN],
            block_len: 0,
            block_idx: 0,
            block_cursor: 0,
            loaded_block_index: None,
            loaded_block_max_weight: 0.0,
            current_doc: NO_MORE_DOCS,
            current_code: 0,
            decoded_blocks: 0,
            last_error: None,
        }
    }

    /// Returns the term metadata backing this cursor.
    #[must_use]
    #[inline]
    pub const fn meta(&self) -> TermPostingMeta {
        self.meta
    }

    /// Returns the quantization mode (`Byte1` or `Byte2`).
    #[must_use]
    #[inline]
    pub const fn quant(&self) -> SparseWeightQuant {
        self.quant
    }

    /// Returns the current document ID, or [`NO_MORE_DOCS`] before start or after exhaustion.
    #[must_use]
    #[inline]
    pub const fn doc(&self) -> u32 {
        self.current_doc
    }

    /// Returns the current quantized weight code, or `0` before start or after exhaustion.
    #[must_use]
    #[inline]
    pub const fn weight_code(&self) -> u32 {
        self.current_code
    }

    /// Returns the current dequantized positive `f32` weight, or `0.0` before start or exhausted.
    #[must_use]
    #[inline]
    pub fn weight(&self) -> f32 {
        if self.state != CursorState::AtDoc {
            0.0
        } else {
            self.quant.dequantize_code(self.current_code)
        }
    }

    /// Returns the total number of posting blocks decoded so far.
    #[must_use]
    #[inline]
    pub const fn decoded_block_count(&self) -> usize {
        self.decoded_blocks
    }

    /// Returns the total number of posting blocks in this term list.
    #[must_use]
    #[inline]
    pub const fn total_blocks(&self) -> usize {
        self.meta.total_block_count()
    }

    /// Returns the first deferred decoding error encountered during iteration, if any.
    #[must_use]
    #[inline]
    pub const fn error(&self) -> Option<&PostingsError> {
        self.last_error.as_ref()
    }

    /// Advances to the next document in ascending docID order, returning [`NO_MORE_DOCS`] at EOF.
    pub fn next_doc(&mut self) -> u32 {
        match self.state {
            CursorState::Exhausted => return NO_MORE_DOCS,
            CursorState::BeforeStart => return self.advance(0),
            CursorState::AtDoc => {}
        }

        if self.block_cursor + 1 < self.block_len {
            self.block_cursor += 1;
            self.current_doc = self.doc_buf[self.block_cursor];
            self.current_code = self.code_buf[self.block_cursor];
            return self.current_doc;
        }

        let Some(ref skip) = self.skip else {
            return self.exhaust();
        };
        let next_block = self.block_idx + 1;
        if next_block >= skip.total_blocks() {
            return self.exhaust();
        }
        let next_target = self.current_doc.saturating_add(1);
        self.advance(next_target)
    }

    /// Advances to the first posting with `doc_id >= target`, returning [`NO_MORE_DOCS`] at EOF.
    pub fn advance(&mut self, target: u32) -> u32 {
        if self.state == CursorState::Exhausted {
            return NO_MORE_DOCS;
        }
        if self.state == CursorState::AtDoc && self.current_doc >= target {
            return self.current_doc;
        }

        // Fast path: check remaining entries in the currently loaded block.
        if self.loaded_block_index.is_some()
            && self.block_cursor < self.block_len
            && self.doc_buf[self.block_len - 1] >= target
        {
            let slice = &self.doc_buf[self.block_cursor..self.block_len];
            let rel = slice.partition_point(|&d| d < target);
            if rel < slice.len() {
                self.block_cursor += rel;
                self.current_doc = self.doc_buf[self.block_cursor];
                self.current_code = self.code_buf[self.block_cursor];
                self.state = CursorState::AtDoc;
                return self.current_doc;
            }
        }

        // Short list without skip list: single block at meta.posting_offset.
        if self.skip.is_none() {
            if self.loaded_block_index.is_none() && !self.load_block(0, 0, self.meta.posting_offset)
            {
                return NO_MORE_DOCS;
            }
            let rel = self.doc_buf[..self.block_len].partition_point(|&d| d < target);
            if rel >= self.block_len {
                return self.exhaust();
            }
            self.block_idx = 0;
            self.block_cursor = rel;
            self.current_doc = self.doc_buf[rel];
            self.current_code = self.code_buf[rel];
            self.state = CursorState::AtDoc;
            return self.current_doc;
        }

        // Skip-list accelerated jump to target block.
        let (block_idx, base_doc_id, abs_offset) = {
            let skip = self.skip.as_mut().expect("checked is_some");
            let window = match skip.advance_shallow(target) {
                Ok(Some(w)) => w,
                Ok(None) => return self.exhaust(),
                Err(err) => return self.fail(PostingsError::from(err)),
            };
            let b_idx = window.block_index;
            let abs_off = window.absolute_posting_offset;
            let up_to = window.up_to;
            let prev_last = match skip.base_doc_id_for_block(b_idx) {
                Ok(d) => d,
                Err(err) => return self.fail(PostingsError::from(err)),
            };
            self.shallow_state = ShallowState::AtWindow {
                l1_idx: b_idx / L1_SUPERBLOCK_BLOCKS,
                local_idx: b_idx % L1_SUPERBLOCK_BLOCKS,
                block_index: b_idx,
                up_to,
            };
            (b_idx, prev_last, abs_off)
        };

        if self.loaded_block_index != Some(block_idx)
            && !self.load_block(block_idx, base_doc_id, abs_offset)
        {
            return NO_MORE_DOCS;
        }
        let rel = self.doc_buf[..self.block_len].partition_point(|&d| d < target);
        if rel >= self.block_len {
            return self.exhaust();
        }
        self.block_idx = block_idx;
        self.block_cursor = rel;
        self.current_doc = self.doc_buf[rel];
        self.current_code = self.code_buf[rel];
        self.state = CursorState::AtDoc;
        self.current_doc
    }

    /// Advances shallow skip-list metadata to cover `target` without decoding any posting block.
    ///
    /// Returns the inclusive `up_to` docID boundary of the covering block, or [`NO_MORE_DOCS`] if
    /// no postings exist at or after `target`.
    pub fn advance_shallow(&mut self, target: u32) -> u32 {
        if self.state == CursorState::Exhausted {
            return NO_MORE_DOCS;
        }
        let Some(ref mut skip) = self.skip else {
            // Single block: decode once if needed to know its last docID.
            if self.loaded_block_index.is_none() && !self.load_block(0, 0, self.meta.posting_offset)
            {
                return NO_MORE_DOCS;
            }
            if self.block_len == 0 || self.doc_buf[self.block_len - 1] < target {
                self.shallow_state = ShallowState::Exhausted;
                return NO_MORE_DOCS;
            }
            let up_to = self.doc_buf[self.block_len - 1];
            self.shallow_state = ShallowState::AtWindow {
                l1_idx: 0,
                local_idx: 0,
                block_index: 0,
                up_to,
            };
            return up_to;
        };

        match skip.advance_shallow(target) {
            Ok(Some(window)) => {
                self.shallow_state = ShallowState::AtWindow {
                    l1_idx: window.block_index / L1_SUPERBLOCK_BLOCKS,
                    local_idx: window.block_index % L1_SUPERBLOCK_BLOCKS,
                    block_index: window.block_index,
                    up_to: window.up_to,
                };
                window.up_to
            }
            Ok(None) => {
                self.shallow_state = ShallowState::Exhausted;
                NO_MORE_DOCS
            }
            Err(err) => self.fail(PostingsError::from(err)),
        }
    }

    /// Returns the Pareto impacts for the current shallow block window (or empty slice).
    #[must_use]
    pub fn impacts(&self) -> &[Impact] {
        let Some(ref skip) = self.skip else {
            return &[];
        };
        let ShallowState::AtWindow {
            l1_idx, local_idx, ..
        } = self.shallow_state
        else {
            return &[];
        };
        skip.cached_l0_impacts(l1_idx, local_idx).unwrap_or(&[])
    }

    /// Visits all Pareto block upper-bound impacts overlapping `[from_doc, up_to]` without
    /// decoding posting blocks.
    pub fn for_each_impact_in_range(&self, from_doc: u32, up_to: u32, mut f: impl FnMut(Impact)) {
        if self.state == CursorState::Exhausted || from_doc > up_to || from_doc == NO_MORE_DOCS {
            return;
        }
        if let Some(ref skip) = self.skip {
            if let ShallowState::AtWindow {
                l1_idx,
                local_idx,
                up_to: shallow_up_to,
                ..
            } = self.shallow_state
                && up_to <= shallow_up_to
                && let Some((block_min_doc, block_last_doc, impacts)) =
                    skip.cached_l0_block_bounds(l1_idx, local_idx)
                && from_doc >= block_min_doc
                && up_to <= block_last_doc
            {
                for impact in impacts {
                    f(*impact);
                }
                return;
            }
            let l1 = skip.l1_entries();
            let start = l1.partition_point(|entry| entry.last_doc_id < from_doc);
            for entry in &l1[start..] {
                for impact in entry.superblock_impacts.as_slice() {
                    f(*impact);
                }
                if entry.last_doc_id >= up_to {
                    break;
                }
            }
        } else if self.loaded_block_index.is_some() && self.block_len > 0 {
            let last_doc = self.doc_buf[self.block_len - 1];
            if last_doc >= from_doc && self.doc_buf[0] <= up_to {
                let max_code = self.code_buf[..self.block_len]
                    .iter()
                    .copied()
                    .max()
                    .unwrap_or(0);
                f(Impact::new(max_code, 0));
            }
        }
    }

    /// Returns the sound upper-bound weight for all postings in `[from_doc, up_to]`, or `None` if
    /// no posting block overlaps `[from_doc, up_to]`.
    #[must_use]
    pub fn max_weight_in_range(&self, from_doc: u32, up_to: u32) -> Option<f32> {
        if self.skip.is_none() {
            if self.loaded_block_index.is_some() && self.block_len > 0 {
                let last_doc = self.doc_buf[self.block_len - 1];
                if last_doc >= from_doc && self.doc_buf[0] <= up_to {
                    return Some(self.loaded_block_max_weight);
                }
                return None;
            }
            // Read only the 64-byte header to obtain exact block max_weight without decoding payload.
            let start = usize::try_from(
                self.meta
                    .posting_offset
                    .checked_sub(self.virtual_base_offset)?,
            )
            .ok()?;
            let header = self.data.get(start..start + SIMD_BLOCK_HEADER_LEN)?;
            let max_w = f32::from_le_bytes([header[4], header[5], header[6], header[7]]);
            return Some(max_w);
        }

        let mut best_code: Option<u32> = None;
        self.for_each_impact_in_range(from_doc, up_to, |imp| {
            best_code = Some(best_code.map_or(imp.freq, |b| b.max(imp.freq)));
        });
        best_code.map(|c| self.quant.dequantize_code(c))
    }

    /// Returns the sound upper-bound weight for the current shallow window without decoding.
    #[must_use]
    pub fn shallow_max_weight(&self) -> Option<f32> {
        if self.skip.is_none() {
            return self.max_weight_in_range(0, NO_MORE_DOCS);
        }
        let impacts = self.impacts();
        if impacts.is_empty() {
            return None;
        }
        let max_code = impacts.iter().map(|i| i.freq).max()?;
        Some(self.quant.dequantize_code(max_code))
    }

    fn load_block(&mut self, block_idx: usize, base_doc_id: u32, abs_offset: u64) -> bool {
        let Some(rel_off) = abs_offset.checked_sub(self.virtual_base_offset) else {
            self.fail(PostingsError::OffsetOutOfBounds {
                offset: abs_offset,
                virtual_base_offset: self.virtual_base_offset,
                section_len: self.data.len(),
            });
            return false;
        };
        let Ok(start) = usize::try_from(rel_off) else {
            self.fail(PostingsError::OffsetOutOfBounds {
                offset: abs_offset,
                virtual_base_offset: self.virtual_base_offset,
                section_len: self.data.len(),
            });
            return false;
        };
        let Some(header) = self.data.get(start..start + SIMD_BLOCK_HEADER_LEN) else {
            self.fail(PostingsError::CorruptBlock {
                reason: "truncated SPARSE_WEIGHT block header",
            });
            return false;
        };
        let flags = header[0];
        if (flags & BLOCK_TAG_MASK) != BLOCK_TAG_SPARSE_WEIGHT
            || (flags & self.quant.header_flag()) == 0
        {
            self.fail(PostingsError::CorruptBlock {
                reason: "SPARSE_WEIGHT block tag/quant mismatch",
            });
            return false;
        }
        let doc_bw = header[1];
        let count = header[2] as usize;
        let is_tail = header[3] != 0;
        let max_weight = f32::from_le_bytes([header[4], header[5], header[6], header[7]]);
        let doc_len = u32::from_le_bytes([header[8], header[9], header[10], header[11]]) as usize;
        let weight_len =
            u32::from_le_bytes([header[12], header[13], header[14], header[15]]) as usize;

        if count == 0 || count > BLOCK_LEN {
            self.fail(PostingsError::CorruptBlock {
                reason: "SPARSE_WEIGHT block count out of range",
            });
            return false;
        }

        let doc_start = start + SIMD_BLOCK_HEADER_LEN;
        let Some(doc_end) = doc_start.checked_add(doc_len) else {
            self.fail(PostingsError::CorruptBlock {
                reason: "SPARSE_WEIGHT doc payload overflow",
            });
            return false;
        };
        let Some(weight_end) = doc_end.checked_add(weight_len) else {
            self.fail(PostingsError::CorruptBlock {
                reason: "SPARSE_WEIGHT weight payload overflow",
            });
            return false;
        };
        let Some(doc_slice) = self.data.get(doc_start..doc_end) else {
            self.fail(PostingsError::CorruptBlock {
                reason: "truncated SPARSE_WEIGHT doc payload",
            });
            return false;
        };
        let Some(weight_slice) = self.data.get(doc_end..weight_end) else {
            self.fail(PostingsError::CorruptBlock {
                reason: "truncated SPARSE_WEIGHT weight payload",
            });
            return false;
        };

        if is_tail {
            let mut tf_tmp = [0_u32; BLOCK_LEN];
            match decode_vint_tail(base_doc_id, doc_slice, &mut self.doc_buf, &mut tf_tmp) {
                Ok(decoded) => {
                    if decoded.count != count {
                        self.fail(PostingsError::CorruptBlock {
                            reason: "SPARSE_WEIGHT tail doc count mismatch",
                        });
                        return false;
                    }
                }
                Err(err) => {
                    self.fail(PostingsError::from(err));
                    return false;
                }
            }
        } else {
            if count != BLOCK_LEN {
                self.fail(PostingsError::CorruptBlock {
                    reason: "SPARSE_WEIGHT full block must contain 128 docs",
                });
                return false;
            }
            if let Err(err) =
                self.codec
                    .unpack_doc_ids(base_doc_id, doc_bw, doc_slice, &mut self.doc_buf)
            {
                self.fail(PostingsError::from(err));
                return false;
            }
        }

        if self
            .quant
            .decode_codes(weight_slice, count, &mut self.code_buf)
            .is_err()
        {
            self.fail(PostingsError::CorruptBlock {
                reason: "truncated or malformed SPARSE_WEIGHT codes",
            });
            return false;
        }

        self.block_len = count;
        self.block_idx = block_idx;
        self.block_cursor = 0;
        self.loaded_block_index = Some(block_idx);
        self.loaded_block_max_weight = max_weight;
        self.decoded_blocks += 1;
        true
    }

    #[inline]
    fn exhaust(&mut self) -> u32 {
        self.state = CursorState::Exhausted;
        self.shallow_state = ShallowState::Exhausted;
        self.current_doc = NO_MORE_DOCS;
        self.current_code = 0;
        NO_MORE_DOCS
    }

    #[inline]
    fn fail(&mut self, err: PostingsError) -> u32 {
        if self.last_error.is_none() {
            self.last_error = Some(err);
        }
        self.exhaust()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seq_postings(count: usize, tf_fn: impl Fn(usize) -> u32) -> Vec<PostingInput> {
        (0..count)
            .map(|i| PostingInput::new((i as u32) * 2, tf_fn(i), (i % 256) as u8))
            .collect()
    }

    #[test]
    fn writer_validates_inputs_atomically() {
        let mut writer = PostingsSectionWriter::new();
        assert_eq!(
            writer.write_term(&[], true),
            Err(PostingsError::EmptyPostings)
        );
        assert_eq!(
            writer.write_term(&[PostingInput::new(MAX_DOC_ID + 1, 1, 10)], true),
            Err(PostingsError::DocIdOutOfRange {
                doc_id: MAX_DOC_ID + 1
            })
        );
        assert_eq!(
            writer.write_term(
                &[PostingInput::new(5, 1, 1), PostingInput::new(5, 1, 1)],
                true
            ),
            Err(PostingsError::NonMonotonicDocIds)
        );
        assert_eq!(
            writer.write_term(&[PostingInput::new(0, 0, 1)], true),
            Err(PostingsError::InvalidFrequency { freq: 0 })
        );
        assert!(writer.is_empty());

        // Valid write succeeds cleanly with doc_id = 0 and doc_id = MAX_DOC_ID.
        let meta = writer
            .write_term(
                &[
                    PostingInput::new(0, 1, 0),
                    PostingInput::new(MAX_DOC_ID, 3, 255),
                ],
                true,
            )
            .expect("write extremes");
        assert_eq!(meta.doc_freq, 2);
        assert_eq!(meta.total_term_freq, 4);
        assert!(!meta.has_skip_list());
        assert_eq!(meta.skip_offset, 0);
        assert_eq!(meta.total_block_count(), 1);
        assert_eq!(meta.full_block_count(), 0);
        assert_eq!(meta.tail_len(), 2);

        let reader = PostingsSectionReader::new(writer.as_bytes());
        let mut cursor = reader.open_cursor(meta).expect("open cursor");
        assert_eq!(cursor.doc(), NO_MORE_DOCS);
        assert_eq!(cursor.freq(), 0);
        assert_eq!(cursor.next_doc(), 0);
        assert_eq!(cursor.freq(), 1);
        assert_eq!(cursor.next_doc(), MAX_DOC_ID);
        assert_eq!(cursor.freq(), 3);
        assert_eq!(cursor.next_doc(), NO_MORE_DOCS);
        assert_eq!(cursor.freq(), 0);
        assert_eq!(cursor.error(), None);
    }

    #[test]
    fn all_tf_one_blocks_omit_tf_bytes_and_align_64b() {
        let postings = seq_postings(256, |_| 1);
        let var_postings = seq_postings(256, |i| (i as u32 % 17) + 1);

        let mut w_ones = PostingsSectionWriter::new();
        let meta_ones = w_ones.write_term(&postings, true).expect("write ones");
        assert_eq!(meta_ones.posting_offset % POSTINGS_BLOCK_ALIGN as u64, 0);
        assert_eq!(meta_ones.total_term_freq, 256);

        let mut w_var = PostingsSectionWriter::new();
        let meta_var = w_var.write_term(&var_postings, true).expect("write var");
        assert!(w_ones.len() < w_var.len());

        let r_ones = PostingsSectionReader::new(w_ones.as_bytes());
        let skip = r_ones.open_skip_list(meta_ones).expect("skip");
        assert_eq!(skip.l1_entries().len(), 1);
        let mut c = r_ones.open_cursor(meta_ones).expect("cursor");
        assert_eq!(c.advance_shallow(0), postings[127].doc_id);
        assert_eq!(c.decoded_block_count(), 0);
        assert_eq!(
            c.advance_shallow(postings[128].doc_id),
            postings[255].doc_id
        );
        assert_eq!(c.decoded_block_count(), 0);

        let mut doc_out = [0_u32; BLOCK_LEN];
        let mut tf_out = [0_u32; BLOCK_LEN];
        let mut c_bulk = r_ones.open_cursor(meta_ones).expect("bulk cursor");
        let n1 = c_bulk.decode_current_block(&mut doc_out, &mut tf_out);
        assert_eq!(n1, 128);
        assert!(tf_out.iter().all(|&t| t == 1));
        assert_eq!(doc_out[0], postings[0].doc_id);
        let n2 = c_bulk.decode_current_block(&mut doc_out, &mut tf_out);
        assert_eq!(n2, 128);
        assert_eq!(doc_out[127], postings[255].doc_id);
        assert_eq!(c_bulk.decode_current_block(&mut doc_out, &mut tf_out), 0);
        assert_eq!(c_bulk.error(), None);

        // Unsupported container mode rejected cleanly.
        let mut bad_meta = meta_ones;
        bad_meta.container_mode = CONTAINER_MODE_DENSE_BITSET;
        assert_eq!(
            r_ones.open_cursor(bad_meta).unwrap_err(),
            PostingsError::UnsupportedContainerMode {
                mode: CONTAINER_MODE_DENSE_BITSET
            }
        );

        let _ = meta_var;
    }

    #[test]
    fn corrupt_simd_block_fails_closed_without_panicking() {
        let postings = seq_postings(130, |i| (i as u32 % 5) + 1);
        let mut writer = PostingsSectionWriter::new();
        let meta = writer.write_term(&postings, true).expect("write");
        let mut bytes = writer.finish();
        // Flip a reserved bit in block 0 header byte 0.
        bytes[meta.posting_offset as usize] |= 0x10;

        let reader = PostingsSectionReader::new(&bytes);
        let mut cursor = reader.open_cursor(meta).expect("open cursor");
        assert_eq!(cursor.next_doc(), NO_MORE_DOCS);
        assert!(matches!(
            cursor.error(),
            Some(PostingsError::CorruptBlock { .. })
        ));
    }

    #[test]
    fn open_dense_bitset_caches_validated_offset_and_rejects_corrupt_first_open() {
        let postings: Vec<_> = (0_u32..512)
            .step_by(2)
            .map(|doc_id| PostingInput::new(doc_id, (doc_id % 9) + 1, 8))
            .collect();
        let mut writer = PostingsSectionWriter::new();
        let meta = writer
            .write_term_dense_bitset(&postings, true)
            .expect("write dense");
        let bytes = writer.finish();

        let seg_id = 0xDEAD_BEEF_CAFE_BABE_1234_5678_9ABC_DEF0_u128;
        let reader = PostingsSectionReader::new(&bytes).with_segment_id(seg_id);

        // First open performs full validation and populates cache.
        let r1 = reader.open_dense_bitset(meta).expect("first open");
        // Second open hits validated fast path and yields identical results.
        let r2 = reader.open_dense_bitset(meta).expect("second open");
        assert_eq!(r1.header(), r2.header());
        assert_eq!(r1.has_contiguous_chunks(), r2.has_contiguous_chunks());

        let mut c1 = r1.cursor();
        let mut c2 = r2.cursor();
        for p in &postings {
            assert_eq!(c1.next_doc(), p.doc_id);
            assert_eq!(c2.next_doc(), p.doc_id);
            assert_eq!(c2.freq(), c1.freq());
            assert_eq!(c2.freq(), p.freq);
        }

        // First open of a corrupted chunk must still error.
        let mut bad_bytes = bytes.clone();
        let chunks_off = r1.header().chunks_offset as usize;
        bad_bytes[meta.posting_offset as usize + chunks_off] ^= 0x01;
        let bad_seg_id = seg_id.wrapping_add(1);
        let bad_reader = PostingsSectionReader::new(&bad_bytes).with_segment_id(bad_seg_id);
        assert!(bad_reader.open_dense_bitset(meta).is_err());
    }
}
