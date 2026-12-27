//! Section 7 `STORED_FIELDS` block encoder and `.qseg` integration writer
//!.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`).

use std::fs::File;
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use quorix_common::SegmentUlid;
use xxhash_rust::xxh3::xxh3_64;

use crate::postings::{encode_varint_u32, encoded_varint_u32_len};
use crate::qseg::{
    MAX_QSEG_DOC_COUNT, QsegError, QsegWriter, SECTION_COPY_BUF_BYTES, SectionFile, SectionKind,
    SectionPart, TempFileGuard, temp_section_path,
};
use crate::stored_fields::format::{
    BLOCK_INDEX_ENTRY_LEN, BlockIndexEntry, DEFAULT_LZ4_DICT_BLOCK_TARGET_BYTES,
    DEFAULT_LZ4_DICT_BYTES, DEFAULT_LZ4_DICT_MIN_RAW_BYTES, DEFAULT_LZ4_DICT_TRAINING_BYTES,
    DEFAULT_MAX_UNCOMPRESSED_BLOCK_BYTES, DEFAULT_STORED_BLOCK_TARGET_BYTES,
    DEFAULT_ZSTD_DICT_BLOCK_TARGET_BYTES, DEFAULT_ZSTD_DICT_BYTES, DEFAULT_ZSTD_DICT_MAX_SAMPLES,
    DEFAULT_ZSTD_DICT_MIN_RAW_BYTES, DEFAULT_ZSTD_DICT_TRAINING_BYTES, DEFAULT_ZSTD_LEVEL,
    FLUSH_ZSTD_DICT_LEVEL, FORCE_MERGE_ZSTD_DICT_LEVEL, MAX_ZSTD_DICT_BYTES, MERGE_ZSTD_DICT_LEVEL,
    MIN_MAX_UNCOMPRESSED_BLOCK_BYTES, SOURCE_CODEC_ABSENT, SOURCE_CODEC_RAW_UTF8,
    STORED_FIELDS_HEADER_LEN, StoredCompressionCodec, StoredFieldsError, StoredFieldsHeader,
    ZSTD_DICT_FAST_TRAINING_BYTES, ZSTD_DICT_HEADER_LEN, ZSTD_DICT_SAMPLE_CHUNK_BYTES,
    encode_zstd_dict_header,
};
use crate::stored_fields::shared_dict::SharedStoredDict;
use crate::thread_budget::{ThreadBudget, ThreadPermits};

/// Raw blocks compressed per worker before a parallel batch is dispatched.
///
/// Bounds the number of blocks held uncompressed while a thread budget is attached to
/// `STAGED_BLOCKS_PER_WORKER * (helper_threads + 1)` blocks (about 2.5 MiB at 80 KiB blocks and
/// four workers).
const STAGED_BLOCKS_PER_WORKER: usize = 8;

/// Configuration governing block sizing, compression codec, and safety limits when writing
/// Section 7 (`STORED_FIELDS`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StoredFieldsConfig {
    /// Block compression codec (defaults to [`StoredCompressionCodec::Lz4`]).
    pub compression: StoredCompressionCodec,
    /// Target uncompressed block payload size in bytes (defaults to `64 KiB`).
    pub target_block_bytes: usize,
    /// Zstd compression level when `compression` is `Zstd` or `ZstdDict` (defaults to `3`).
    pub zstd_level: i32,
    /// Maximum permitted uncompressed block size in bytes (defaults to `128 MiB`).
    pub max_uncompressed_block_bytes: usize,
    /// Target trained dictionary size when `compression == ZstdDict` (defaults to `64 KiB`).
    pub zstd_dict_bytes: usize,
    /// Maximum number of raw-block sample chunks collected for Zstd dictionary training (`2000`).
    pub zstd_dict_max_samples: usize,
    /// Minimum total raw uncompressed bytes required to train a dictionary (`256 KiB`).
    /// Smaller inputs fall back transparently to plain [`StoredCompressionCodec::Zstd`].
    pub zstd_dict_min_raw_bytes: usize,
    /// Maximum raw block bytes buffered before training the dictionary and streaming compression (`8 MiB`).
    pub zstd_dict_training_bytes: usize,
    /// Maximum shared dictionary size when `compression == Lz4Dict` (defaults to `64 KiB`).
    pub lz4_dict_bytes: usize,
    /// Minimum raw payload bytes before an `Lz4Dict` writer builds a dictionary (`256 KiB`).
    /// Smaller inputs are stored as plain [`StoredCompressionCodec::Lz4`] blocks.
    pub lz4_dict_min_raw_bytes: usize,
    /// Raw payload bytes an `Lz4Dict` writer buffers before it builds its dictionary (`1 MiB`).
    pub lz4_dict_training_bytes: usize,
    /// Whether a merge writing a `ZstdDict` section adopts the dictionary of its largest source
    /// segment instead of training a new one, provided that source holds at least half of the
    /// raw bytes being merged (`false`: always train a fresh dictionary).
    pub zstd_dict_reuse_source: bool,
}

impl Default for StoredFieldsConfig {
    fn default() -> Self {
        Self {
            compression: StoredCompressionCodec::Lz4,
            target_block_bytes: DEFAULT_STORED_BLOCK_TARGET_BYTES,
            zstd_level: DEFAULT_ZSTD_LEVEL,
            max_uncompressed_block_bytes: DEFAULT_MAX_UNCOMPRESSED_BLOCK_BYTES,
            zstd_dict_bytes: DEFAULT_ZSTD_DICT_BYTES,
            zstd_dict_max_samples: DEFAULT_ZSTD_DICT_MAX_SAMPLES,
            zstd_dict_min_raw_bytes: DEFAULT_ZSTD_DICT_MIN_RAW_BYTES,
            zstd_dict_training_bytes: DEFAULT_ZSTD_DICT_TRAINING_BYTES,
            lz4_dict_bytes: DEFAULT_LZ4_DICT_BYTES,
            lz4_dict_min_raw_bytes: DEFAULT_LZ4_DICT_MIN_RAW_BYTES,
            lz4_dict_training_bytes: DEFAULT_LZ4_DICT_TRAINING_BYTES,
            zstd_dict_reuse_source: false,
        }
    }
}

impl StoredFieldsConfig {
    /// Configuration of the default flush and background-merge codec: LZ4 blocks of `16 KiB`
    /// sharing one dictionary per segment (plain `16 KiB` LZ4 blocks when the segment is too
    /// small for the dictionary to pay).
    #[must_use]
    pub fn lz4_dict() -> Self {
        Self::default()
            .with_compression(StoredCompressionCodec::Lz4Dict)
            .with_target_block_bytes(DEFAULT_LZ4_DICT_BLOCK_TARGET_BYTES)
    }

    /// Configuration of flush-time `ZstdDict` sections: level 1, `80 KiB` blocks and a dictionary
    /// trained on `1 MiB` of samples.
    #[must_use]
    pub fn zstd_dict_flush() -> Self {
        Self::zstd_dict_with(FLUSH_ZSTD_DICT_LEVEL, ZSTD_DICT_FAST_TRAINING_BYTES)
    }

    /// Configuration of background-merge `ZstdDict` sections: level 1, `80 KiB` blocks, a
    /// dictionary trained on `1 MiB` of samples spread over the sources, and reuse of the
    /// dictionary of a dominant source.
    #[must_use]
    pub fn zstd_dict_merge() -> Self {
        Self::zstd_dict_with(MERGE_ZSTD_DICT_LEVEL, ZSTD_DICT_FAST_TRAINING_BYTES)
            .with_zstd_dict_reuse_source(true)
    }

    /// Configuration of force-merge `ZstdDict` sections: level 3, `80 KiB` blocks, `1 MiB`
    /// dictionary training, and reuse of a dominant source dictionary when its blocks are
    /// already close in size to level 3.
    #[must_use]
    pub fn zstd_dict_force_merge() -> Self {
        Self::zstd_dict_with(FORCE_MERGE_ZSTD_DICT_LEVEL, ZSTD_DICT_FAST_TRAINING_BYTES)
            .with_zstd_dict_reuse_source(true)
    }

    fn zstd_dict_with(level: i32, training_bytes: usize) -> Self {
        Self::default()
            .with_compression(StoredCompressionCodec::ZstdDict)
            .with_zstd_level(level)
            .with_target_block_bytes(DEFAULT_ZSTD_DICT_BLOCK_TARGET_BYTES)
            .with_zstd_dict_training_bytes(training_bytes)
    }

    /// Overrides whether a merge may adopt the dictionary of a dominant source segment.
    #[must_use]
    pub const fn with_zstd_dict_reuse_source(mut self, zstd_dict_reuse_source: bool) -> Self {
        self.zstd_dict_reuse_source = zstd_dict_reuse_source;
        self
    }

    /// Overrides the maximum shared LZ4 dictionary size in bytes.
    #[must_use]
    pub const fn with_lz4_dict_bytes(mut self, lz4_dict_bytes: usize) -> Self {
        self.lz4_dict_bytes = lz4_dict_bytes;
        self
    }

    /// Overrides the minimum raw bytes required before an LZ4 dictionary is built.
    #[must_use]
    pub const fn with_lz4_dict_min_raw_bytes(mut self, lz4_dict_min_raw_bytes: usize) -> Self {
        self.lz4_dict_min_raw_bytes = lz4_dict_min_raw_bytes;
        self
    }

    /// Overrides the raw bytes buffered before the LZ4 dictionary is built.
    #[must_use]
    pub const fn with_lz4_dict_training_bytes(mut self, lz4_dict_training_bytes: usize) -> Self {
        self.lz4_dict_training_bytes = lz4_dict_training_bytes;
        self
    }

    /// Overrides the block compression codec.
    #[must_use]
    pub const fn with_compression(mut self, compression: StoredCompressionCodec) -> Self {
        self.compression = compression;
        self
    }

    /// Overrides the target uncompressed block size in bytes.
    #[must_use]
    pub const fn with_target_block_bytes(mut self, target_block_bytes: usize) -> Self {
        self.target_block_bytes = target_block_bytes;
        self
    }

    /// Overrides the Zstd compression level.
    #[must_use]
    pub const fn with_zstd_level(mut self, zstd_level: i32) -> Self {
        self.zstd_level = zstd_level;
        self
    }

    /// Overrides the maximum uncompressed block size in bytes.
    #[must_use]
    pub const fn with_max_uncompressed_block_bytes(
        mut self,
        max_uncompressed_block_bytes: usize,
    ) -> Self {
        self.max_uncompressed_block_bytes = max_uncompressed_block_bytes;
        self
    }

    /// Overrides the target trained Zstd dictionary size in bytes.
    #[must_use]
    pub const fn with_zstd_dict_bytes(mut self, zstd_dict_bytes: usize) -> Self {
        self.zstd_dict_bytes = zstd_dict_bytes;
        self
    }

    /// Overrides the maximum number of samples collected for Zstd dictionary training.
    #[must_use]
    pub const fn with_zstd_dict_max_samples(mut self, zstd_dict_max_samples: usize) -> Self {
        self.zstd_dict_max_samples = zstd_dict_max_samples;
        self
    }

    /// Overrides the minimum raw bytes required before training a Zstd dictionary.
    #[must_use]
    pub const fn with_zstd_dict_min_raw_bytes(mut self, zstd_dict_min_raw_bytes: usize) -> Self {
        self.zstd_dict_min_raw_bytes = zstd_dict_min_raw_bytes;
        self
    }

    /// Overrides the maximum raw bytes buffered before training the Zstd dictionary.
    #[must_use]
    pub const fn with_zstd_dict_training_bytes(mut self, zstd_dict_training_bytes: usize) -> Self {
        self.zstd_dict_training_bytes = zstd_dict_training_bytes;
        self
    }

    /// Validates configuration invariants before creating a writer.
    pub fn validate(&self) -> Result<(), StoredFieldsError> {
        if self.target_block_bytes == 0 {
            return Err(StoredFieldsError::InvalidConfig {
                reason: "target_block_bytes must be > 0".to_owned(),
            });
        }
        if self.max_uncompressed_block_bytes < MIN_MAX_UNCOMPRESSED_BLOCK_BYTES {
            return Err(StoredFieldsError::InvalidConfig {
                reason: format!(
                    "max_uncompressed_block_bytes ({}) must be >= {MIN_MAX_UNCOMPRESSED_BLOCK_BYTES}",
                    self.max_uncompressed_block_bytes
                ),
            });
        }
        if self.max_uncompressed_block_bytes > u32::MAX as usize {
            return Err(StoredFieldsError::InvalidConfig {
                reason: format!(
                    "max_uncompressed_block_bytes ({}) must be <= u32::MAX ({})",
                    self.max_uncompressed_block_bytes,
                    u32::MAX
                ),
            });
        }
        if self.compression == StoredCompressionCodec::Lz4Dict
            && (self.lz4_dict_bytes == 0 || self.lz4_dict_bytes > DEFAULT_LZ4_DICT_BYTES)
        {
            return Err(StoredFieldsError::InvalidConfig {
                reason: format!(
                    "lz4_dict_bytes ({}) must be in 1..={DEFAULT_LZ4_DICT_BYTES}",
                    self.lz4_dict_bytes
                ),
            });
        }
        if self.compression == StoredCompressionCodec::ZstdDict {
            if self.zstd_dict_bytes == 0 || self.zstd_dict_bytes > MAX_ZSTD_DICT_BYTES {
                return Err(StoredFieldsError::InvalidConfig {
                    reason: format!(
                        "zstd_dict_bytes ({}) must be in 1..={MAX_ZSTD_DICT_BYTES}",
                        self.zstd_dict_bytes
                    ),
                });
            }
            if self.zstd_dict_max_samples == 0 {
                return Err(StoredFieldsError::InvalidConfig {
                    reason: "zstd_dict_max_samples must be > 0".to_owned(),
                });
            }
        }
        Ok(())
    }
}

struct CompletedBlock {
    first_doc_id: u32,
    doc_count: u32,
    uncompressed_len: u32,
    compressed: Vec<u8>,
    block_xxh3_64: u64,
}

struct PendingRawBlock {
    first_doc_id: u32,
    doc_count: u32,
    /// Per-record lengths (one per document, each >= 1).
    record_lengths: Vec<u32>,
    /// Concatenated record bytes (`[tag, payload...]` for each doc), with no length/offset header.
    payload: Vec<u8>,
}

/// Encoded raw block (`[offset table or LEB128 lengths][records]`) awaiting compression.
struct StagedBlock {
    first_doc_id: u32,
    doc_count: u32,
    uncompressed_len: u32,
    raw: Vec<u8>,
}

/// Active compression state for [`StoredCompressionCodec::ZstdDict`].
enum ZstdDictState {
    /// Collecting up to `zstd_dict_training_bytes` of record payloads before training.
    Collecting {
        buffered_raw_bytes: usize,
        raw_blocks: Vec<PendingRawBlock>,
    },
    /// Trained dictionary ready; reuses a single `Compressor<'static>` for all blocks.
    Trained {
        dict: Arc<[u8]>,
        /// The digested shard dictionary when adopted from a [`StoredDictCache`](crate::stored_fields::StoredDictCache).
        shared: Option<Arc<SharedStoredDict>>,
        compressor: zstd::bulk::Compressor<'static>,
    },
    /// Training was skipped (tiny input) or failed; fell back to plain `StoredCompressionCodec::Zstd`.
    FallbackPlainZstd,
}

/// Active state for [`StoredCompressionCodec::Lz4Dict`].
enum Lz4DictState {
    /// Buffering up to `lz4_dict_training_bytes` of record payloads before the dictionary is built.
    Collecting {
        buffered_raw_bytes: usize,
        raw_blocks: Vec<PendingRawBlock>,
    },
    /// Dictionary built; every further block is compressed with it.
    Trained { dict: Vec<u8> },
    /// No dictionary (small segment, or it does not pay); blocks are plain LZ4.
    NoDict,
}

/// Block bytes of a finished stored-fields section, excluding header, index and dictionary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StoredSectionStats {
    /// Sum of the uncompressed block lengths.
    pub raw_bytes: u64,
    /// Sum of the compressed block lengths.
    pub compressed_bytes: u64,
}

struct StoredSpill {
    blocks_out: BufWriter<File>,
    blocks_guard: TempFileGuard,
    index_out: BufWriter<File>,
    index_guard: TempFileGuard,
    out_path: PathBuf,
    block_count: u32,
    data_bytes: u64,
    raw_bytes: u64,
    copy_buf: Vec<u8>,
}

/// Sequential writer producing a Section 7 (`STORED_FIELDS`) binary payload.
pub struct StoredFieldsWriter {
    config: StoredFieldsConfig,
    total_doc_count: u32,
    pending_first_doc_id: u32,
    pending_offsets: Vec<u32>,
    pending_payload: Vec<u8>,
    completed_blocks: Vec<CompletedBlock>,
    spill: Option<StoredSpill>,
    zstd_dict_state: Option<ZstdDictState>,
    lz4_dict_state: Option<Lz4DictState>,
    /// Optional budget of helper threads used to compress Zstd blocks concurrently.
    thread_budget: Option<Arc<ThreadBudget>>,
    /// Encoded blocks waiting for the next parallel compression batch (in document order).
    staged: Vec<StagedBlock>,
    /// Extra dictionary compressors for helper threads, created on first use and reused.
    helper_compressors: Vec<zstd::bulk::Compressor<'static>>,
}

impl StoredFieldsWriter {
    /// Creates a new writer after validating `config`.
    pub fn new(config: StoredFieldsConfig) -> Result<Self, StoredFieldsError> {
        config.validate()?;
        let zstd_dict_state = (config.compression == StoredCompressionCodec::ZstdDict).then_some(
            ZstdDictState::Collecting {
                buffered_raw_bytes: 0,
                raw_blocks: Vec::new(),
            },
        );
        Ok(Self {
            config,
            total_doc_count: 0,
            pending_first_doc_id: 0,
            pending_offsets: vec![0],
            pending_payload: Vec::new(),
            completed_blocks: Vec::new(),
            spill: None,
            zstd_dict_state,
            lz4_dict_state: (config.compression == StoredCompressionCodec::Lz4Dict).then_some(
                Lz4DictState::Collecting {
                    buffered_raw_bytes: 0,
                    raw_blocks: Vec::new(),
                },
            ),
            thread_budget: None,
            staged: Vec::new(),
            helper_compressors: Vec::new(),
        })
    }

    /// Streams compressed blocks and block-index entries to temporary `*.tmp` files inside `dir`
    /// so heap usage stays bounded by one parallel compression batch plus the dictionary.
    pub fn with_spill_dir(
        config: StoredFieldsConfig,
        dir: &Path,
        ulid: SegmentUlid,
    ) -> Result<Self, StoredFieldsError> {
        let mut writer = Self::new(config)?;
        let blocks_path = temp_section_path(dir, ulid, "stored_blk");
        let index_path = temp_section_path(dir, ulid, "stored_idx");
        let blocks_file = File::create(&blocks_path).map_err(|err| StoredFieldsError::Io {
            reason: err.to_string(),
        })?;
        let index_file = File::create(&index_path).map_err(|err| StoredFieldsError::Io {
            reason: err.to_string(),
        })?;
        writer.spill = Some(StoredSpill {
            blocks_out: BufWriter::with_capacity(SECTION_COPY_BUF_BYTES, blocks_file),
            blocks_guard: TempFileGuard::new(blocks_path),
            index_out: BufWriter::with_capacity(SECTION_COPY_BUF_BYTES, index_file),
            index_guard: TempFileGuard::new(index_path),
            out_path: temp_section_path(dir, ulid, "stored"),
            block_count: 0,
            data_bytes: 0,
            raw_bytes: 0,
            copy_buf: vec![0u8; SECTION_COPY_BUF_BYTES],
        });
        Ok(writer)
    }

    fn completed_len(&self) -> u32 {
        self.spill
            .as_ref()
            .map_or(self.completed_blocks.len() as u32, |s| s.block_count)
    }

    fn push_completed_block(&mut self, blk: CompletedBlock) -> Result<(), StoredFieldsError> {
        if let Some(spill) = self.spill.as_mut() {
            let compressed_len = u32::try_from(blk.compressed.len()).map_err(|_| {
                StoredFieldsError::LayoutOverflow {
                    reason: "compressed block length exceeds u32::MAX",
                }
            })?;
            let next_count =
                spill
                    .block_count
                    .checked_add(1)
                    .ok_or(StoredFieldsError::LayoutOverflow {
                        reason: "block_count exceeds u32::MAX",
                    })?;
            let entry = BlockIndexEntry {
                first_doc_id: blk.first_doc_id,
                doc_count: blk.doc_count,
                // Relative offset from the start of the blocks region; shifted at finalize.
                block_offset: spill.data_bytes,
                compressed_len,
                uncompressed_len: blk.uncompressed_len,
                block_xxh3_64: blk.block_xxh3_64,
            };
            spill
                .blocks_out
                .write_all(&blk.compressed)
                .map_err(|err| StoredFieldsError::Io {
                    reason: err.to_string(),
                })?;
            spill
                .index_out
                .write_all(&entry.to_le_bytes())
                .map_err(|err| StoredFieldsError::Io {
                    reason: err.to_string(),
                })?;
            spill.data_bytes = spill
                .data_bytes
                .checked_add(u64::from(compressed_len))
                .ok_or(StoredFieldsError::LayoutOverflow {
                    reason: "compressed data size overflow",
                })?;
            spill.raw_bytes = spill
                .raw_bytes
                .saturating_add(u64::from(blk.uncompressed_len));
            spill.block_count = next_count;
            return Ok(());
        }
        self.completed_blocks.push(blk);
        Ok(())
    }

    /// Attaches a [`ThreadBudget`] so Zstd and dictionary-Zstd blocks are compressed on up to
    /// `helper_threads + 1` threads, with one compressor per worker and a bounded number of
    /// blocks in flight. Blocks are written in document order and each block is compressed with
    /// the same parameters as in the single-threaded path, so the produced bytes do not depend
    /// on the budget.
    pub fn set_thread_budget(&mut self, budget: Arc<ThreadBudget>) {
        self.thread_budget = Some(budget);
    }

    /// Starts the writer in the trained state with an existing dictionary instead of training
    /// one from the first blocks, so already compressed blocks that share it can be appended
    /// with [`Self::append_compressed_block`].
    ///
    /// Requires `compression == ZstdDict` and an empty writer.
    pub fn adopt_zstd_dictionary(&mut self, dict: &[u8]) -> Result<(), StoredFieldsError> {
        let untouched = self.total_doc_count == 0
            && matches!(
                self.zstd_dict_state,
                Some(ZstdDictState::Collecting { ref raw_blocks, .. }) if raw_blocks.is_empty()
            );
        if self.config.compression != StoredCompressionCodec::ZstdDict
            || !untouched
            || dict.is_empty()
        {
            return Err(StoredFieldsError::InvalidConfig {
                reason: "adopting a zstd dictionary needs an empty ZstdDict writer and a \
                         non-empty dictionary"
                    .to_owned(),
            });
        }
        let shared = SharedStoredDict::new(dict.to_vec(), self.config.zstd_level)
            .ok()
            .map(Arc::new);
        let compressor = match &shared {
            Some(s) => s.compressor(),
            None => zstd::bulk::Compressor::with_dictionary(self.config.zstd_level, dict),
        }
        .map_err(|err| StoredFieldsError::CompressionFailed {
            codec: StoredCompressionCodec::ZstdDict,
            reason: err.to_string(),
        })?;
        self.zstd_dict_state = Some(ZstdDictState::Trained {
            dict: match &shared {
                Some(s) => Arc::clone(s.bytes()),
                None => Arc::from(dict),
            },
            shared,
            compressor,
        });
        Ok(())
    }

    /// Like [`Self::adopt_zstd_dictionary`] with a dictionary that is already digested, so no
    /// dictionary is copied or digested for this writer or its helper compressors.
    ///
    /// The dictionary level must equal the writer's `zstd_level`.
    pub fn adopt_shared_dictionary(
        &mut self,
        dict: &Arc<SharedStoredDict>,
    ) -> Result<(), StoredFieldsError> {
        let untouched = self.total_doc_count == 0
            && matches!(
                self.zstd_dict_state,
                Some(ZstdDictState::Collecting { ref raw_blocks, .. }) if raw_blocks.is_empty()
            );
        if self.config.compression != StoredCompressionCodec::ZstdDict
            || !untouched
            || dict.level() != self.config.zstd_level
        {
            return Err(StoredFieldsError::InvalidConfig {
                reason: "adopting a shared zstd dictionary needs an empty ZstdDict writer of \
                         the dictionary's level"
                    .to_owned(),
            });
        }
        let compressor = dict
            .compressor()
            .map_err(|err| StoredFieldsError::CompressionFailed {
                codec: StoredCompressionCodec::ZstdDict,
                reason: err.to_string(),
            })?;
        self.zstd_dict_state = Some(ZstdDictState::Trained {
            dict: Arc::clone(dict.bytes()),
            shared: Some(Arc::clone(dict)),
            compressor,
        });
        Ok(())
    }

    /// Appends one block that is already compressed with the adopted dictionary, unchanged.
    ///
    /// The pending block and any staged blocks are written first, so document order is kept.
    /// `block_xxh3_64` must be the XXH3-64 of `compressed`. Only valid after
    /// [`Self::adopt_zstd_dictionary`].
    pub fn append_compressed_block(
        &mut self,
        doc_count: u32,
        uncompressed_len: u32,
        compressed: &[u8],
        block_xxh3_64: u64,
    ) -> Result<(), StoredFieldsError> {
        if !matches!(self.zstd_dict_state, Some(ZstdDictState::Trained { .. })) {
            return Err(StoredFieldsError::InvalidConfig {
                reason: "compressed blocks can only be appended after adopting a dictionary"
                    .to_owned(),
            });
        }
        if doc_count == 0
            || compressed.is_empty()
            || uncompressed_len as usize > self.config.max_uncompressed_block_bytes
        {
            return Err(StoredFieldsError::InvalidConfig {
                reason: "compressed block must hold documents and fit the uncompressed limit"
                    .to_owned(),
            });
        }
        let new_total = self
            .total_doc_count
            .checked_add(doc_count)
            .filter(|&total| total <= MAX_QSEG_DOC_COUNT)
            .ok_or(StoredFieldsError::DocCountExceedsLimit {
                doc_count: self.total_doc_count.saturating_add(doc_count),
            })?;
        self.flush_pending_block()?;
        self.compress_staged()?;
        self.push_completed_block(CompletedBlock {
            first_doc_id: self.total_doc_count,
            doc_count,
            uncompressed_len,
            compressed: compressed.to_vec(),
            block_xxh3_64,
        })?;
        self.total_doc_count = new_total;
        self.pending_first_doc_id = new_total;
        Ok(())
    }

    /// Appends a run of encoded records (`[tag, payload...]` each) in one call.
    ///
    /// Record `i` is `payload[offsets[i]..offsets[i + 1]]`. Block boundaries, size limits and
    /// errors are exactly those of appending the records one by one with
    /// [`Self::append_raw_utf8`] / [`Self::append_missing`], but each output block is filled
    /// with a single contiguous copy.
    pub fn append_encoded_records(
        &mut self,
        payload: &[u8],
        offsets: &[u32],
    ) -> Result<(), StoredFieldsError> {
        let record_count = offsets.len().saturating_sub(1);
        if record_count == 0 {
            return Ok(());
        }
        let max_bytes = self.config.max_uncompressed_block_bytes;
        let target_bytes = self.config.target_block_bytes;
        let mut copied = 0usize;
        let mut pending_docs = self.pending_doc_count();
        let mut pending_bytes = self.pending_payload.len();

        for i in 0..record_count {
            let record = offsets[i] as usize..offsets[i + 1] as usize;
            let Some(rec) = payload.get(record) else {
                return Err(StoredFieldsError::LayoutOverflow {
                    reason: "encoded record offsets outside the payload",
                });
            };
            let Some(&tag) = rec.first() else {
                return Err(StoredFieldsError::LayoutOverflow {
                    reason: "encoded record is empty",
                });
            };
            match tag {
                SOURCE_CODEC_ABSENT if rec.len() != 1 => {
                    return Err(StoredFieldsError::CorruptBlockPayload {
                        block_idx: 0,
                        reason: format!(
                            "absent source tag 0x00 carries {} trailing bytes",
                            rec.len() - 1
                        ),
                    });
                }
                SOURCE_CODEC_ABSENT | SOURCE_CODEC_RAW_UTF8 => {}
                other => return Err(StoredFieldsError::UnsupportedSourceCodec { tag: other }),
            }
            if self.total_doc_count >= MAX_QSEG_DOC_COUNT {
                return Err(StoredFieldsError::DocCountExceedsLimit {
                    doc_count: self.total_doc_count.saturating_add(1),
                });
            }

            let doc_encoded_len = rec.len();
            let single_doc_block_bytes =
                8usize
                    .checked_add(doc_encoded_len)
                    .ok_or(StoredFieldsError::DocumentTooLarge {
                        doc_bytes: doc_encoded_len - 1,
                        max_block_bytes: max_bytes,
                    })?;
            if single_doc_block_bytes > max_bytes || single_doc_block_bytes > u32::MAX as usize {
                return Err(StoredFieldsError::DocumentTooLarge {
                    doc_bytes: doc_encoded_len - 1,
                    max_block_bytes: max_bytes,
                });
            }

            if pending_docs > 0 {
                let projected_block_bytes = pending_docs
                    .checked_add(2)
                    .and_then(|n| n.checked_mul(4))
                    .and_then(|tbl| tbl.checked_add(pending_bytes))
                    .and_then(|cur| cur.checked_add(doc_encoded_len));
                let must_flush = match projected_block_bytes {
                    None => true,
                    Some(total) => {
                        total > max_bytes
                            || total > u32::MAX as usize
                            || single_doc_block_bytes >= target_bytes
                    }
                };
                if must_flush {
                    self.copy_record_run(payload, offsets, copied, i)?;
                    self.flush_pending_block()?;
                    pending_docs = 0;
                    pending_bytes = 0;
                    copied = i;
                }
            }

            pending_docs += 1;
            pending_bytes += doc_encoded_len;
            self.total_doc_count += 1;

            if (pending_docs + 1) * 4 + pending_bytes >= target_bytes {
                self.copy_record_run(payload, offsets, copied, i + 1)?;
                self.flush_pending_block()?;
                pending_docs = 0;
                pending_bytes = 0;
                copied = i + 1;
            }
        }
        self.copy_record_run(payload, offsets, copied, record_count)
    }

    /// Copies records `from..to` of an encoded run into the pending block.
    fn copy_record_run(
        &mut self,
        payload: &[u8],
        offsets: &[u32],
        from: usize,
        to: usize,
    ) -> Result<(), StoredFieldsError> {
        if from >= to {
            return Ok(());
        }
        let run_start = offsets[from] as usize;
        let run_end = offsets[to] as usize;
        let base = self.pending_payload.len();
        self.pending_payload
            .extend_from_slice(&payload[run_start..run_end]);
        self.pending_offsets.reserve(to - from);
        for &end in &offsets[from + 1..=to] {
            let offset = u32::try_from(base + (end as usize - run_start)).map_err(|_| {
                StoredFieldsError::LayoutOverflow {
                    reason: "block payload offset exceeds u32::MAX",
                }
            })?;
            self.pending_offsets.push(offset);
        }
        Ok(())
    }

    /// Creates a writer with [`StoredFieldsConfig::default`] (LZ4, 64 KiB target blocks, 128 MiB cap).
    #[must_use]
    pub fn with_defaults() -> Self {
        Self::new(StoredFieldsConfig::default()).expect("default StoredFieldsConfig is valid")
    }

    /// Appends a present raw UTF-8 JSON `_source` payload tagged with `0x01`, returning its `doc_id`.
    pub fn append_raw_utf8(&mut self, raw_json: &[u8]) -> Result<u32, StoredFieldsError> {
        self.append_entry(SOURCE_CODEC_RAW_UTF8, raw_json)
    }

    /// Appends an absent (`None`) `_source` marker tagged with `0x00`, returning its `doc_id`.
    pub fn append_missing(&mut self) -> Result<u32, StoredFieldsError> {
        self.append_entry(SOURCE_CODEC_ABSENT, &[])
    }

    /// Returns the total number of documents appended so far.
    #[must_use]
    pub const fn doc_count(&self) -> u32 {
        self.total_doc_count
    }

    /// Returns the exact number of blocks that [`Self::finish`] will emit (including any pending block).
    #[must_use]
    pub fn block_count(&self) -> u32 {
        let pending = u32::from(self.pending_doc_count() > 0);
        let buffered = match (self.zstd_dict_state.as_ref(), self.lz4_dict_state.as_ref()) {
            (Some(ZstdDictState::Collecting { raw_blocks, .. }), _)
            | (_, Some(Lz4DictState::Collecting { raw_blocks, .. })) => raw_blocks.len() as u32,
            _ => 0,
        };
        self.completed_len() + self.staged.len() as u32 + buffered + pending
    }

    /// Returns the configured [`StoredCompressionCodec`].
    #[must_use]
    pub const fn compression(&self) -> StoredCompressionCodec {
        self.config.compression
    }

    /// Returns a copy of this writer's [`StoredFieldsConfig`].
    #[must_use]
    pub const fn config(&self) -> StoredFieldsConfig {
        self.config
    }

    /// Flushes any trailing pending block and serializes the complete Section 7 payload.
    ///
    /// An empty writer (`doc_count == 0`) produces a valid 40-byte header with `block_count == 0`.
    pub fn finish(self) -> Result<Vec<u8>, StoredFieldsError> {
        self.finish_with_stats().map(|(section, _)| section)
    }

    /// Like [`Self::finish`], also returning the raw and compressed block bytes written.
    pub fn finish_with_stats(mut self) -> Result<(Vec<u8>, StoredSectionStats), StoredFieldsError> {
        if self.pending_doc_count() > 0 {
            self.flush_pending_block()?;
        }

        if matches!(self.zstd_dict_state, Some(ZstdDictState::Collecting { .. })) {
            self.finalize_zstd_dict_and_drain()?;
        }
        if matches!(self.lz4_dict_state, Some(Lz4DictState::Collecting { .. })) {
            self.finalize_lz4_dict_and_drain()?;
        }
        self.compress_staged()?;

        let (effective_codec, dict_slice): (StoredCompressionCodec, Option<&[u8]>) =
            match (self.zstd_dict_state.as_ref(), self.lz4_dict_state.as_ref()) {
                (Some(ZstdDictState::Trained { dict, .. }), _)
                    if !self.completed_blocks.is_empty() =>
                {
                    (StoredCompressionCodec::ZstdDict, Some(&dict[..]))
                }
                (Some(ZstdDictState::FallbackPlainZstd), _) => (StoredCompressionCodec::Zstd, None),
                (_, Some(Lz4DictState::Trained { dict })) if !self.completed_blocks.is_empty() => {
                    (StoredCompressionCodec::Lz4Dict, Some(dict.as_slice()))
                }
                (_, Some(Lz4DictState::Trained { .. } | Lz4DictState::NoDict)) => {
                    (StoredCompressionCodec::Lz4, None)
                }
                _ => (self.config.compression, None),
            };

        let block_count = u32::try_from(self.completed_blocks.len()).map_err(|_| {
            StoredFieldsError::LayoutOverflow {
                reason: "block_count exceeds u32::MAX",
            }
        })?;
        let header = StoredFieldsHeader::new(effective_codec, self.total_doc_count, block_count)?;

        let dict_section_len = dict_slice
            .map(|d| {
                ZSTD_DICT_HEADER_LEN
                    .checked_add(d.len())
                    .ok_or(StoredFieldsError::LayoutOverflow {
                        reason: "zstd dictionary section length overflow",
                    })
            })
            .transpose()?
            .unwrap_or(0);

        let data_bytes: usize = self
            .completed_blocks
            .iter()
            .try_fold(0usize, |acc, blk| acc.checked_add(blk.compressed.len()))
            .ok_or(StoredFieldsError::LayoutOverflow {
                reason: "compressed data size overflow",
            })?;
        let data_offset_usize =
            usize::try_from(header.data_offset).map_err(|_| StoredFieldsError::LayoutOverflow {
                reason: "data_offset exceeds usize",
            })?;
        let total_len = data_offset_usize
            .checked_add(dict_section_len)
            .and_then(|n| n.checked_add(data_bytes))
            .ok_or(StoredFieldsError::LayoutOverflow {
                reason: "section payload length overflow",
            })?;

        let mut out = Vec::with_capacity(total_len);
        out.extend_from_slice(&header.to_le_bytes());

        let mut block_offset = header
            .data_offset
            .checked_add(dict_section_len as u64)
            .ok_or(StoredFieldsError::LayoutOverflow {
                reason: "first block_offset overflow",
            })?;
        for blk in &self.completed_blocks {
            let compressed_len = u32::try_from(blk.compressed.len()).map_err(|_| {
                StoredFieldsError::LayoutOverflow {
                    reason: "compressed block length exceeds u32::MAX",
                }
            })?;
            let entry = BlockIndexEntry {
                first_doc_id: blk.first_doc_id,
                doc_count: blk.doc_count,
                block_offset,
                compressed_len,
                uncompressed_len: blk.uncompressed_len,
                block_xxh3_64: blk.block_xxh3_64,
            };
            out.extend_from_slice(&entry.to_le_bytes());
            block_offset = block_offset.checked_add(u64::from(compressed_len)).ok_or(
                StoredFieldsError::LayoutOverflow {
                    reason: "block_offset overflow",
                },
            )?;
        }

        debug_assert_eq!(
            out.len(),
            STORED_FIELDS_HEADER_LEN + self.completed_blocks.len() * BLOCK_INDEX_ENTRY_LEN
        );

        if let Some(dict) = dict_slice {
            let dict_len =
                u32::try_from(dict.len()).map_err(|_| StoredFieldsError::LayoutOverflow {
                    reason: "zstd dictionary length exceeds u32::MAX",
                })?;
            let dict_hash = xxh3_64(dict);
            out.extend_from_slice(&encode_zstd_dict_header(dict_len, dict_hash));
            out.extend_from_slice(dict);
        }

        for blk in &self.completed_blocks {
            out.extend_from_slice(&blk.compressed);
        }

        debug_assert_eq!(out.len(), total_len);
        let stats = StoredSectionStats {
            raw_bytes: self
                .completed_blocks
                .iter()
                .map(|blk| u64::from(blk.uncompressed_len))
                .sum(),
            compressed_bytes: data_bytes as u64,
        };
        Ok((out, stats))
    }

    /// Finalizes a file-backed Section 7 writer into a temporary [`SectionFile`].
    pub fn finish_to_section_file(
        mut self,
    ) -> Result<(SectionFile, StoredSectionStats), StoredFieldsError> {
        if self.pending_doc_count() > 0 {
            self.flush_pending_block()?;
        }
        if matches!(self.zstd_dict_state, Some(ZstdDictState::Collecting { .. })) {
            self.finalize_zstd_dict_and_drain()?;
        }
        if matches!(self.lz4_dict_state, Some(Lz4DictState::Collecting { .. })) {
            self.finalize_lz4_dict_and_drain()?;
        }
        self.compress_staged()?;

        let mut spill = self.spill.take().ok_or(StoredFieldsError::Io {
            reason: "stored fields writer is not file-backed".to_owned(),
        })?;
        spill
            .blocks_out
            .flush()
            .map_err(|err| StoredFieldsError::Io {
                reason: err.to_string(),
            })?;
        spill
            .index_out
            .flush()
            .map_err(|err| StoredFieldsError::Io {
                reason: err.to_string(),
            })?;
        drop(spill.blocks_out);
        drop(spill.index_out);

        let has_blocks = spill.block_count > 0;
        let (effective_codec, dict_slice): (StoredCompressionCodec, Option<&[u8]>) =
            match (self.zstd_dict_state.as_ref(), self.lz4_dict_state.as_ref()) {
                (Some(ZstdDictState::Trained { dict, .. }), _) if has_blocks => {
                    (StoredCompressionCodec::ZstdDict, Some(&dict[..]))
                }
                (Some(ZstdDictState::FallbackPlainZstd), _) => (StoredCompressionCodec::Zstd, None),
                (_, Some(Lz4DictState::Trained { dict })) if has_blocks => {
                    (StoredCompressionCodec::Lz4Dict, Some(dict.as_slice()))
                }
                (_, Some(Lz4DictState::Trained { .. } | Lz4DictState::NoDict)) => {
                    (StoredCompressionCodec::Lz4, None)
                }
                _ => (self.config.compression, None),
            };
        let header =
            StoredFieldsHeader::new(effective_codec, self.total_doc_count, spill.block_count)?;
        let dict_section_len = dict_slice
            .map(|d| {
                ZSTD_DICT_HEADER_LEN
                    .checked_add(d.len())
                    .ok_or(StoredFieldsError::LayoutOverflow {
                        reason: "zstd dictionary section length overflow",
                    })
            })
            .transpose()?
            .unwrap_or(0);
        let base_block_offset = header
            .data_offset
            .checked_add(dict_section_len as u64)
            .ok_or(StoredFieldsError::LayoutOverflow {
                reason: "first block_offset overflow",
            })?;
        let total_len = base_block_offset.checked_add(spill.data_bytes).ok_or(
            StoredFieldsError::LayoutOverflow {
                reason: "section payload length overflow",
            },
        )?;

        let out_guard = TempFileGuard::new(spill.out_path);
        let out_file = File::create(out_guard.path()).map_err(|err| StoredFieldsError::Io {
            reason: err.to_string(),
        })?;
        let mut out = BufWriter::with_capacity(SECTION_COPY_BUF_BYTES, out_file);
        out.write_all(&header.to_le_bytes())
            .map_err(|err| StoredFieldsError::Io {
                reason: err.to_string(),
            })?;

        let mut idx_src =
            File::open(spill.index_guard.path()).map_err(|err| StoredFieldsError::Io {
                reason: err.to_string(),
            })?;
        let mut entry_buf = [0u8; BLOCK_INDEX_ENTRY_LEN];
        for _ in 0..spill.block_count {
            std::io::Read::read_exact(&mut idx_src, &mut entry_buf).map_err(|err| {
                StoredFieldsError::Io {
                    reason: err.to_string(),
                }
            })?;
            let rel = u64::from_le_bytes(entry_buf[8..16].try_into().expect("8 bytes"));
            let abs =
                base_block_offset
                    .checked_add(rel)
                    .ok_or(StoredFieldsError::LayoutOverflow {
                        reason: "block_offset overflow",
                    })?;
            entry_buf[8..16].copy_from_slice(&abs.to_le_bytes());
            out.write_all(&entry_buf)
                .map_err(|err| StoredFieldsError::Io {
                    reason: err.to_string(),
                })?;
        }
        drop(idx_src);
        drop(spill.index_guard);

        if let Some(dict) = dict_slice {
            let dict_len =
                u32::try_from(dict.len()).map_err(|_| StoredFieldsError::LayoutOverflow {
                    reason: "zstd dictionary length exceeds u32::MAX",
                })?;
            let dict_hash = xxh3_64(dict);
            out.write_all(&encode_zstd_dict_header(dict_len, dict_hash))
                .map_err(|err| StoredFieldsError::Io {
                    reason: err.to_string(),
                })?;
            out.write_all(dict).map_err(|err| StoredFieldsError::Io {
                reason: err.to_string(),
            })?;
        }

        let mut blk_src =
            File::open(spill.blocks_guard.path()).map_err(|err| StoredFieldsError::Io {
                reason: err.to_string(),
            })?;
        let mut copied = 0u64;
        loop {
            let n = blk_src
                .read(&mut spill.copy_buf)
                .map_err(|err| StoredFieldsError::Io {
                    reason: err.to_string(),
                })?;
            if n == 0 {
                break;
            }
            out.write_all(&spill.copy_buf[..n])
                .map_err(|err| StoredFieldsError::Io {
                    reason: err.to_string(),
                })?;
            copied = copied.saturating_add(n as u64);
        }
        if copied != spill.data_bytes {
            return Err(StoredFieldsError::Io {
                reason: format!(
                    "stored blocks spill changed size: expected {}, read {copied}",
                    spill.data_bytes
                ),
            });
        }
        drop(blk_src);
        drop(spill.blocks_guard);
        out.flush().map_err(|err| StoredFieldsError::Io {
            reason: err.to_string(),
        })?;
        let stats = StoredSectionStats {
            raw_bytes: spill.raw_bytes,
            compressed_bytes: spill.data_bytes,
        };
        Ok((SectionFile::new(out_guard, total_len, None), stats))
    }

    /// Finalizes a file-backed writer without writing an extra combined `stored.tmp` when the
    /// block index fits comfortably in memory (`<= 65_536` blocks, `<= 2 MiB`).
    pub fn finish_to_section_parts(
        mut self,
    ) -> Result<(Vec<SectionPart>, StoredSectionStats), StoredFieldsError> {
        const INLINE_INDEX_MAX_BLOCKS: u32 = 65_536;
        if self.pending_doc_count() > 0 {
            self.flush_pending_block()?;
        }
        if matches!(self.zstd_dict_state, Some(ZstdDictState::Collecting { .. })) {
            self.finalize_zstd_dict_and_drain()?;
        }
        if matches!(self.lz4_dict_state, Some(Lz4DictState::Collecting { .. })) {
            self.finalize_lz4_dict_and_drain()?;
        }
        self.compress_staged()?;

        let block_count = self.spill.as_ref().map_or(0, |s| s.block_count);
        if block_count > INLINE_INDEX_MAX_BLOCKS {
            let (file, stats) = self.finish_to_section_file()?;
            return Ok((vec![SectionPart::File(file)], stats));
        }

        let mut spill = self.spill.take().ok_or(StoredFieldsError::Io {
            reason: "stored fields writer is not file-backed".to_owned(),
        })?;
        spill
            .blocks_out
            .flush()
            .map_err(|err| StoredFieldsError::Io {
                reason: err.to_string(),
            })?;
        spill
            .index_out
            .flush()
            .map_err(|err| StoredFieldsError::Io {
                reason: err.to_string(),
            })?;
        drop(spill.blocks_out);
        drop(spill.index_out);

        let has_blocks = spill.block_count > 0;
        let (effective_codec, dict_slice): (StoredCompressionCodec, Option<&[u8]>) =
            match (self.zstd_dict_state.as_ref(), self.lz4_dict_state.as_ref()) {
                (Some(ZstdDictState::Trained { dict, .. }), _) if has_blocks => {
                    (StoredCompressionCodec::ZstdDict, Some(&dict[..]))
                }
                (Some(ZstdDictState::FallbackPlainZstd), _) => (StoredCompressionCodec::Zstd, None),
                (_, Some(Lz4DictState::Trained { dict })) if has_blocks => {
                    (StoredCompressionCodec::Lz4Dict, Some(dict.as_slice()))
                }
                (_, Some(Lz4DictState::Trained { .. } | Lz4DictState::NoDict)) => {
                    (StoredCompressionCodec::Lz4, None)
                }
                _ => (self.config.compression, None),
            };
        let header =
            StoredFieldsHeader::new(effective_codec, self.total_doc_count, spill.block_count)?;
        let dict_section_len = dict_slice
            .map(|d| {
                ZSTD_DICT_HEADER_LEN
                    .checked_add(d.len())
                    .ok_or(StoredFieldsError::LayoutOverflow {
                        reason: "zstd dictionary section length overflow",
                    })
            })
            .transpose()?
            .unwrap_or(0);
        let base_block_offset = header
            .data_offset
            .checked_add(dict_section_len as u64)
            .ok_or(StoredFieldsError::LayoutOverflow {
                reason: "first block_offset overflow",
            })?;
        let prefix_len =
            usize::try_from(base_block_offset).map_err(|_| StoredFieldsError::LayoutOverflow {
                reason: "stored fields prefix length overflowed usize",
            })?;
        let mut prefix = Vec::with_capacity(prefix_len);
        prefix.extend_from_slice(&header.to_le_bytes());

        let mut idx_src =
            File::open(spill.index_guard.path()).map_err(|err| StoredFieldsError::Io {
                reason: err.to_string(),
            })?;
        let mut entry_buf = [0u8; BLOCK_INDEX_ENTRY_LEN];
        for _ in 0..spill.block_count {
            std::io::Read::read_exact(&mut idx_src, &mut entry_buf).map_err(|err| {
                StoredFieldsError::Io {
                    reason: err.to_string(),
                }
            })?;
            let rel = u64::from_le_bytes(entry_buf[8..16].try_into().expect("8 bytes"));
            let abs =
                base_block_offset
                    .checked_add(rel)
                    .ok_or(StoredFieldsError::LayoutOverflow {
                        reason: "block_offset overflow",
                    })?;
            entry_buf[8..16].copy_from_slice(&abs.to_le_bytes());
            prefix.extend_from_slice(&entry_buf);
        }
        drop(idx_src);
        drop(spill.index_guard);

        if let Some(dict) = dict_slice {
            let dict_len =
                u32::try_from(dict.len()).map_err(|_| StoredFieldsError::LayoutOverflow {
                    reason: "zstd dictionary length exceeds u32::MAX",
                })?;
            let dict_hash = xxh3_64(dict);
            prefix.extend_from_slice(&encode_zstd_dict_header(dict_len, dict_hash));
            prefix.extend_from_slice(dict);
        }

        let stats = StoredSectionStats {
            raw_bytes: spill.raw_bytes,
            compressed_bytes: spill.data_bytes,
        };
        let parts = if spill.data_bytes == 0 {
            drop(spill.blocks_guard);
            vec![SectionPart::Memory(prefix)]
        } else {
            vec![
                SectionPart::Memory(prefix),
                SectionPart::File(SectionFile::new(spill.blocks_guard, spill.data_bytes, None)),
            ]
        };
        Ok((parts, stats))
    }

    /// Finalizes Section 7 and registers it on `qseg` without mutating `QsegWriter` source flags.
    ///
    /// Returns the total document count written into the section.
    pub fn finish_into_qseg(self, qseg: &mut QsegWriter) -> Result<u32, QsegError> {
        let doc_count = self.doc_count();
        if self.spill.is_some() {
            let (parts, _) = self
                .finish_to_section_parts()
                .map_err(|err| QsegError::Io {
                    reason: err.to_string(),
                })?;
            qseg.add_section_parts(SectionKind::StoredFields, parts)?;
            return Ok(doc_count);
        }
        let payload = self.finish().map_err(|err| QsegError::InvalidArgument {
            reason: err.to_string(),
        })?;
        qseg.add_section(SectionKind::StoredFields, payload)?;
        Ok(doc_count)
    }

    #[inline]
    fn pending_doc_count(&self) -> usize {
        self.pending_offsets.len() - 1
    }

    fn append_entry(&mut self, tag: u8, payload: &[u8]) -> Result<u32, StoredFieldsError> {
        if self.total_doc_count >= MAX_QSEG_DOC_COUNT {
            return Err(StoredFieldsError::DocCountExceedsLimit {
                doc_count: self.total_doc_count.saturating_add(1),
            });
        }

        let max_bytes = self.config.max_uncompressed_block_bytes;
        let doc_encoded_len =
            1usize
                .checked_add(payload.len())
                .ok_or(StoredFieldsError::DocumentTooLarge {
                    doc_bytes: payload.len(),
                    max_block_bytes: max_bytes,
                })?;
        // Single-doc block layout: (1 + 1) * 4 = 8B offset table + [tag, payload...].
        let single_doc_block_bytes =
            8usize
                .checked_add(doc_encoded_len)
                .ok_or(StoredFieldsError::DocumentTooLarge {
                    doc_bytes: payload.len(),
                    max_block_bytes: max_bytes,
                })?;
        if single_doc_block_bytes > max_bytes || single_doc_block_bytes > u32::MAX as usize {
            return Err(StoredFieldsError::DocumentTooLarge {
                doc_bytes: payload.len(),
                max_block_bytes: max_bytes,
            });
        }

        let pending_docs = self.pending_doc_count();
        if pending_docs > 0 {
            let projected_block_bytes = pending_docs
                .checked_add(2)
                .and_then(|n| n.checked_mul(4))
                .and_then(|tbl| tbl.checked_add(self.pending_payload.len()))
                .and_then(|cur| cur.checked_add(doc_encoded_len));
            let must_flush = match projected_block_bytes {
                None => true,
                Some(total) => {
                    total > max_bytes
                        || total > u32::MAX as usize
                        || single_doc_block_bytes >= self.config.target_block_bytes
                }
            };
            if must_flush {
                self.flush_pending_block()?;
            }
        }

        self.pending_payload.reserve(doc_encoded_len);
        self.pending_payload.push(tag);
        self.pending_payload.extend_from_slice(payload);
        let new_offset = u32::try_from(self.pending_payload.len()).map_err(|_| {
            StoredFieldsError::LayoutOverflow {
                reason: "block payload offset exceeds u32::MAX",
            }
        })?;
        self.pending_offsets.push(new_offset);

        let doc_id = self.total_doc_count;
        self.total_doc_count += 1;

        let accumulated_block_bytes = self.pending_offsets.len() * 4 + self.pending_payload.len();
        if accumulated_block_bytes >= self.config.target_block_bytes {
            self.flush_pending_block()?;
        }

        Ok(doc_id)
    }

    fn flush_pending_block(&mut self) -> Result<(), StoredFieldsError> {
        let doc_count_usize = self.pending_doc_count();
        if doc_count_usize == 0 {
            return Ok(());
        }

        let doc_count =
            u32::try_from(doc_count_usize).map_err(|_| StoredFieldsError::LayoutOverflow {
                reason: "block doc_count exceeds u32::MAX",
            })?;
        let first_doc_id = self.pending_first_doc_id;
        self.pending_first_doc_id = self.total_doc_count;

        if self.config.compression == StoredCompressionCodec::Lz4Dict {
            return self.flush_pending_lz4_dict_block(first_doc_id, doc_count);
        }

        if self.config.compression == StoredCompressionCodec::ZstdDict {
            let record_lengths: Vec<u32> = self
                .pending_offsets
                .windows(2)
                .map(|w| w[1] - w[0])
                .collect();
            let payload = std::mem::take(&mut self.pending_payload);
            self.pending_offsets.clear();
            self.pending_offsets.push(0);

            let should_train = match self.zstd_dict_state.as_mut() {
                Some(ZstdDictState::Collecting {
                    buffered_raw_bytes,
                    raw_blocks,
                }) => {
                    *buffered_raw_bytes = buffered_raw_bytes.saturating_add(payload.len());
                    let reached_limit = *buffered_raw_bytes >= self.config.zstd_dict_training_bytes;
                    raw_blocks.push(PendingRawBlock {
                        first_doc_id,
                        doc_count,
                        record_lengths,
                        payload,
                    });
                    reached_limit
                }
                Some(ZstdDictState::Trained { .. }) => {
                    let (raw, uncompressed_len) =
                        encode_varint_lengths_block(&record_lengths, &payload)?;
                    self.submit_raw_block(StagedBlock {
                        first_doc_id,
                        doc_count,
                        uncompressed_len,
                        raw,
                    })?;
                    false
                }
                Some(ZstdDictState::FallbackPlainZstd) | None => {
                    let (raw, uncompressed_len) =
                        encode_offset_table_block(&record_lengths, &payload)?;
                    self.submit_raw_block(StagedBlock {
                        first_doc_id,
                        doc_count,
                        uncompressed_len,
                        raw,
                    })?;
                    false
                }
            };
            if should_train {
                self.finalize_zstd_dict_and_drain()?;
            }
            return Ok(());
        }

        let table_bytes =
            self.pending_offsets
                .len()
                .checked_mul(4)
                .ok_or(StoredFieldsError::LayoutOverflow {
                    reason: "block offset table length overflow",
                })?;
        let raw_len = table_bytes.checked_add(self.pending_payload.len()).ok_or(
            StoredFieldsError::LayoutOverflow {
                reason: "raw block length overflow",
            },
        )?;
        let uncompressed_len =
            u32::try_from(raw_len).map_err(|_| StoredFieldsError::LayoutOverflow {
                reason: "uncompressed block length exceeds u32::MAX",
            })?;

        let mut raw = Vec::with_capacity(raw_len);
        for &offset in &self.pending_offsets {
            raw.extend_from_slice(&offset.to_le_bytes());
        }
        raw.extend_from_slice(&self.pending_payload);

        self.pending_offsets.clear();
        self.pending_offsets.push(0);
        self.pending_payload.clear();

        match self.config.compression {
            StoredCompressionCodec::None => {
                let block_xxh3_64 = xxh3_64(&raw);
                self.push_completed_block(CompletedBlock {
                    first_doc_id,
                    doc_count,
                    uncompressed_len,
                    compressed: raw,
                    block_xxh3_64,
                })?;
            }
            StoredCompressionCodec::Lz4 => {
                let compressed = lz4_flex::block::compress(&raw);
                let block_xxh3_64 = xxh3_64(&compressed);
                self.push_completed_block(CompletedBlock {
                    first_doc_id,
                    doc_count,
                    uncompressed_len,
                    compressed,
                    block_xxh3_64,
                })?;
            }
            StoredCompressionCodec::Zstd => {
                self.submit_raw_block(StagedBlock {
                    first_doc_id,
                    doc_count,
                    uncompressed_len,
                    raw,
                })?;
            }
            StoredCompressionCodec::ZstdDict | StoredCompressionCodec::Lz4Dict => {
                unreachable!("handled above")
            }
        }
        Ok(())
    }

    /// Moves the pending block into the `Lz4Dict` pipeline: buffered while the dictionary is
    /// being collected, compressed right away afterwards.
    fn flush_pending_lz4_dict_block(
        &mut self,
        first_doc_id: u32,
        doc_count: u32,
    ) -> Result<(), StoredFieldsError> {
        let record_lengths: Vec<u32> = self
            .pending_offsets
            .windows(2)
            .map(|w| w[1] - w[0])
            .collect();
        let payload = std::mem::take(&mut self.pending_payload);
        self.pending_offsets.clear();
        self.pending_offsets.push(0);

        let training_bytes = self.config.lz4_dict_training_bytes;
        match self.lz4_dict_state.as_mut() {
            Some(Lz4DictState::Collecting {
                buffered_raw_bytes,
                raw_blocks,
            }) => {
                *buffered_raw_bytes = buffered_raw_bytes.saturating_add(payload.len());
                let reached_limit = *buffered_raw_bytes >= training_bytes;
                raw_blocks.push(PendingRawBlock {
                    first_doc_id,
                    doc_count,
                    record_lengths,
                    payload,
                });
                if reached_limit {
                    self.finalize_lz4_dict_and_drain()?;
                }
            }
            Some(Lz4DictState::Trained { dict }) => {
                let (raw, uncompressed_len) = encode_offset_table_block(&record_lengths, &payload)?;
                let compressed = lz4_flex::block::compress_with_dict(&raw, dict);
                self.push_completed_block(completed_lz4_block(
                    first_doc_id,
                    doc_count,
                    uncompressed_len,
                    compressed,
                ))?;
            }
            Some(Lz4DictState::NoDict) | None => {
                let (raw, uncompressed_len) = encode_offset_table_block(&record_lengths, &payload)?;
                let compressed = lz4_flex::block::compress(&raw);
                self.push_completed_block(completed_lz4_block(
                    first_doc_id,
                    doc_count,
                    uncompressed_len,
                    compressed,
                ))?;
            }
        }
        Ok(())
    }

    /// Builds the shared LZ4 dictionary from the buffered blocks (when the segment is large
    /// enough and the dictionary pays on held-out blocks), then compresses every buffered block.
    fn finalize_lz4_dict_and_drain(&mut self) -> Result<(), StoredFieldsError> {
        let Some(Lz4DictState::Collecting {
            buffered_raw_bytes,
            raw_blocks,
        }) = self.lz4_dict_state.take()
        else {
            return Ok(());
        };

        let dict = if buffered_raw_bytes >= self.config.lz4_dict_min_raw_bytes {
            build_lz4_dictionary(&raw_blocks, buffered_raw_bytes, self.config.lz4_dict_bytes)
        } else {
            None
        };

        let mut blocks = Vec::with_capacity(raw_blocks.len());
        for blk in raw_blocks {
            let (raw, uncompressed_len) =
                encode_offset_table_block(&blk.record_lengths, &blk.payload)?;
            drop(blk.payload);
            blocks.push((blk.first_doc_id, blk.doc_count, uncompressed_len, raw));
        }
        let dict = dict.filter(|dict| lz4_dictionary_pays(&blocks, dict));

        if self.spill.is_none() {
            self.completed_blocks.reserve(blocks.len());
        }
        for (first_doc_id, doc_count, uncompressed_len, raw) in blocks {
            let compressed = match dict.as_deref() {
                Some(dict) => lz4_flex::block::compress_with_dict(&raw, dict),
                None => lz4_flex::block::compress(&raw),
            };
            self.push_completed_block(completed_lz4_block(
                first_doc_id,
                doc_count,
                uncompressed_len,
                compressed,
            ))?;
        }
        self.lz4_dict_state = Some(match dict {
            Some(dict) => Lz4DictState::Trained { dict },
            None => Lz4DictState::NoDict,
        });
        Ok(())
    }

    fn finalize_zstd_dict_and_drain(&mut self) -> Result<(), StoredFieldsError> {
        let Some(ZstdDictState::Collecting {
            buffered_raw_bytes,
            raw_blocks,
        }) = self.zstd_dict_state.take()
        else {
            return Ok(());
        };

        let samples = if buffered_raw_bytes >= self.config.zstd_dict_min_raw_bytes {
            collect_payload_samples(
                &raw_blocks,
                self.config.zstd_dict_max_samples,
                ZSTD_DICT_SAMPLE_CHUNK_BYTES,
            )
        } else {
            Vec::new()
        };

        let trained = if !samples.is_empty() {
            match zstd::dict::from_samples(&samples, self.config.zstd_dict_bytes) {
                Ok(dict) if !dict.is_empty() => {
                    zstd::bulk::Compressor::with_dictionary(self.config.zstd_level, &dict)
                        .ok()
                        .map(|compressor| (dict, compressor))
                }
                _ => None,
            }
        } else {
            None
        };
        drop(samples);

        // The state is installed before the buffered blocks are re-submitted so that
        // `submit_raw_block` compresses them with the matching dictionary or plain Zstd.
        let with_dict = trained.is_some();
        self.zstd_dict_state = Some(match trained {
            Some((dict, compressor)) => ZstdDictState::Trained {
                dict: Arc::from(dict),
                shared: None,
                compressor,
            },
            None => ZstdDictState::FallbackPlainZstd,
        });
        if self.spill.is_none() {
            self.completed_blocks.reserve(raw_blocks.len());
        }
        for blk in raw_blocks {
            let (raw, uncompressed_len) = if with_dict {
                encode_varint_lengths_block(&blk.record_lengths, &blk.payload)?
            } else {
                encode_offset_table_block(&blk.record_lengths, &blk.payload)?
            };
            self.submit_raw_block(StagedBlock {
                first_doc_id: blk.first_doc_id,
                doc_count: blk.doc_count,
                uncompressed_len,
                raw,
            })?;
        }
        Ok(())
    }

    /// Number of staged blocks that triggers a parallel batch, or `None` when compression is
    /// done inline (no budget attached or no helper threads available).
    fn stage_threshold(&self) -> Option<usize> {
        self.thread_budget
            .as_ref()
            .map(|budget| budget.helper_threads())
            .filter(|&helpers| helpers > 0)
            .map(|helpers| STAGED_BLOCKS_PER_WORKER * (helpers + 1))
    }

    /// Compresses `blk` now, or stages it for the next parallel batch.
    ///
    /// The codec follows the writer state: the trained dictionary when present, plain Zstd at
    /// `zstd_level` otherwise.
    fn submit_raw_block(&mut self, blk: StagedBlock) -> Result<(), StoredFieldsError> {
        if let Some(threshold) = self.stage_threshold() {
            self.staged.push(blk);
            if self.staged.len() >= threshold {
                self.compress_staged()?;
            }
            return Ok(());
        }
        let level = self.config.zstd_level;
        let shrink = self.spill.is_none();
        let done = match self.zstd_dict_state.as_mut() {
            Some(ZstdDictState::Trained { compressor, .. }) => {
                compress_dict_block(compressor, &blk, shrink)?
            }
            _ => compress_plain_block(level, &blk)?,
        };
        self.push_completed_block(done)?;
        Ok(())
    }

    /// Compresses every staged block, spreading them over the calling thread and the helper
    /// threads the budget grants right now, and appends the results in staging order.
    fn compress_staged(&mut self) -> Result<(), StoredFieldsError> {
        if self.staged.is_empty() {
            return Ok(());
        }
        let staged = std::mem::take(&mut self.staged);
        let level = self.config.zstd_level;
        let shrink = self.spill.is_none();
        let permits: Option<ThreadPermits<'_>> = self
            .thread_budget
            .as_deref()
            .map(|budget| budget.try_acquire(staged.len() - 1));
        let helpers = permits.as_ref().map_or(0, ThreadPermits::count);

        let blocks = match self.zstd_dict_state.as_mut() {
            Some(ZstdDictState::Trained {
                dict,
                shared,
                compressor,
            }) => {
                while self.helper_compressors.len() < helpers {
                    let extra = match shared {
                        Some(shared) => shared.compressor(),
                        None => zstd::bulk::Compressor::with_dictionary(level, dict),
                    }
                    .map_err(|err| StoredFieldsError::CompressionFailed {
                        codec: StoredCompressionCodec::ZstdDict,
                        reason: err.to_string(),
                    })?;
                    self.helper_compressors.push(extra);
                }
                compress_in_parallel(
                    &staged,
                    compressor,
                    &mut self.helper_compressors[..helpers],
                    StoredCompressionCodec::ZstdDict,
                    |c, blk| compress_dict_block(c, blk, shrink),
                )?
            }
            _ => {
                let mut workers = vec![(); helpers];
                compress_in_parallel(
                    &staged,
                    &mut (),
                    &mut workers,
                    StoredCompressionCodec::Zstd,
                    |(), blk| compress_plain_block(level, blk),
                )?
            }
        };
        drop(permits);
        for blk in blocks {
            self.push_completed_block(blk)?;
        }
        Ok(())
    }
}

/// Compresses `blk` with a dictionary compressor (the `ZstdDict` block codec).
fn compress_dict_block(
    compressor: &mut zstd::bulk::Compressor<'static>,
    blk: &StagedBlock,
    shrink: bool,
) -> Result<CompletedBlock, StoredFieldsError> {
    let mut compressed =
        compressor
            .compress(&blk.raw)
            .map_err(|err| StoredFieldsError::CompressionFailed {
                codec: StoredCompressionCodec::ZstdDict,
                reason: err.to_string(),
            })?;
    if shrink {
        compressed.shrink_to_fit();
    }
    let block_xxh3_64 = xxh3_64(&compressed);
    Ok(CompletedBlock {
        first_doc_id: blk.first_doc_id,
        doc_count: blk.doc_count,
        uncompressed_len: blk.uncompressed_len,
        compressed,
        block_xxh3_64,
    })
}

/// Compresses `blk` with plain Zstd at `level` (the `Zstd` block codec).
fn compress_plain_block(
    level: i32,
    blk: &StagedBlock,
) -> Result<CompletedBlock, StoredFieldsError> {
    let compressed = zstd::bulk::compress(&blk.raw, level).map_err(|err| {
        StoredFieldsError::CompressionFailed {
            codec: StoredCompressionCodec::Zstd,
            reason: err.to_string(),
        }
    })?;
    let block_xxh3_64 = xxh3_64(&compressed);
    Ok(CompletedBlock {
        first_doc_id: blk.first_doc_id,
        doc_count: blk.doc_count,
        uncompressed_len: blk.uncompressed_len,
        compressed,
        block_xxh3_64,
    })
}

/// Compresses `staged` on the calling thread (with `main`) and one scoped thread per entry of
/// `helpers`, giving each worker a contiguous run of blocks, and returns the results in the
/// order of `staged`.
fn compress_in_parallel<W: Send>(
    staged: &[StagedBlock],
    main: &mut W,
    helpers: &mut [W],
    codec: StoredCompressionCodec,
    compress: impl Fn(&mut W, &StagedBlock) -> Result<CompletedBlock, StoredFieldsError> + Sync,
) -> Result<Vec<CompletedBlock>, StoredFieldsError> {
    let run_chunk =
        |worker: &mut W, chunk: &[StagedBlock]| -> Result<Vec<CompletedBlock>, StoredFieldsError> {
            chunk.iter().map(|blk| compress(worker, blk)).collect()
        };
    if helpers.is_empty() || staged.len() < 2 {
        return run_chunk(main, staged);
    }
    let chunk_len = staged.len().div_ceil(helpers.len() + 1);
    let mut chunks = staged.chunks(chunk_len);
    let first = chunks.next().unwrap_or(&[]);
    let run_chunk = &run_chunk;
    std::thread::scope(|scope| {
        let handles: Vec<_> = chunks
            .zip(helpers.iter_mut())
            .map(|(chunk, worker)| {
                scope.spawn(move || {
                    let res = run_chunk(worker, chunk);
                    quorix_common::memory_trim::collect_now();
                    res
                })
            })
            .collect();
        let mut out = run_chunk(main, first);
        for handle in handles {
            let part = handle.join().unwrap_or_else(|_| {
                Err(StoredFieldsError::CompressionFailed {
                    codec,
                    reason: "block compression worker panicked".to_owned(),
                })
            });
            out = match (out, part) {
                (Ok(mut acc), Ok(more)) => {
                    acc.extend(more);
                    Ok(acc)
                }
                (Err(err), _) | (Ok(_), Err(err)) => Err(err),
            };
        }
        out
    })
}

/// Encodes a `ZstdDict` block as `[LEB128 u32 record lengths][concatenated record payloads]`.
fn encode_varint_lengths_block(
    record_lengths: &[u32],
    payload: &[u8],
) -> Result<(Vec<u8>, u32), StoredFieldsError> {
    let lengths_bytes: usize = record_lengths
        .iter()
        .map(|&len| encoded_varint_u32_len(len))
        .sum();
    let raw_len =
        lengths_bytes
            .checked_add(payload.len())
            .ok_or(StoredFieldsError::LayoutOverflow {
                reason: "varint raw block length overflow",
            })?;
    let uncompressed_len =
        u32::try_from(raw_len).map_err(|_| StoredFieldsError::LayoutOverflow {
            reason: "uncompressed block length exceeds u32::MAX",
        })?;
    let mut raw = Vec::with_capacity(raw_len);
    for &len in record_lengths {
        encode_varint_u32(len, &mut raw);
    }
    raw.extend_from_slice(payload);
    debug_assert_eq!(raw.len(), raw_len);
    Ok((raw, uncompressed_len))
}

/// Encodes a standard block as `[(doc_count + 1) * u32 LE offsets][concatenated record payloads]`.
fn encode_offset_table_block(
    record_lengths: &[u32],
    payload: &[u8],
) -> Result<(Vec<u8>, u32), StoredFieldsError> {
    let table_bytes = record_lengths
        .len()
        .checked_add(1)
        .and_then(|n| n.checked_mul(4))
        .ok_or(StoredFieldsError::LayoutOverflow {
            reason: "block offset table length overflow",
        })?;
    let raw_len =
        table_bytes
            .checked_add(payload.len())
            .ok_or(StoredFieldsError::LayoutOverflow {
                reason: "raw block length overflow",
            })?;
    let uncompressed_len =
        u32::try_from(raw_len).map_err(|_| StoredFieldsError::LayoutOverflow {
            reason: "uncompressed block length exceeds u32::MAX",
        })?;
    let mut raw = Vec::with_capacity(raw_len);
    let mut offset = 0u32;
    raw.extend_from_slice(&offset.to_le_bytes());
    for &len in record_lengths {
        offset = offset
            .checked_add(len)
            .ok_or(StoredFieldsError::LayoutOverflow {
                reason: "block payload offset exceeds u32::MAX",
            })?;
        raw.extend_from_slice(&offset.to_le_bytes());
    }
    raw.extend_from_slice(payload);
    debug_assert_eq!(raw.len(), raw_len);
    Ok((raw, uncompressed_len))
}

/// Wraps one LZ4-compressed block with its XXH3-64 checksum.
fn completed_lz4_block(
    first_doc_id: u32,
    doc_count: u32,
    uncompressed_len: u32,
    compressed: Vec<u8>,
) -> CompletedBlock {
    let block_xxh3_64 = xxh3_64(&compressed);
    CompletedBlock {
        first_doc_id,
        doc_count,
        uncompressed_len,
        compressed,
        block_xxh3_64,
    }
}

/// Bytes of one dictionary sample (whole or cut documents).
const LZ4_DICT_SAMPLE_BYTES: usize = 2 * 1024;

/// Number of held-out blocks the dictionary is evaluated on.
const LZ4_DICT_EVAL_BLOCKS: usize = 8;

/// Builds a shared LZ4 dictionary of at most `max_dict_bytes` (and at most `raw_bytes / 16`) from
/// evenly spaced samples of the record payloads of the even-numbered `raw_blocks`; the
/// odd-numbered blocks stay out of the dictionary so that [`lz4_dictionary_pays`] can judge it on
/// data it was not copied from. Returns `None` when the budget is below `4 KiB` or fewer than
/// two blocks exist.
fn build_lz4_dictionary(
    raw_blocks: &[PendingRawBlock],
    raw_bytes: usize,
    max_dict_bytes: usize,
) -> Option<Vec<u8>> {
    const MIN_DICT_BYTES: usize = 4 * 1024;
    let dict_bytes = max_dict_bytes.min(raw_bytes / 16);
    if dict_bytes < MIN_DICT_BYTES || raw_blocks.len() < 2 {
        return None;
    }
    let sources: Vec<&[u8]> = raw_blocks
        .iter()
        .step_by(2)
        .map(|blk| blk.payload.as_slice())
        .collect();
    let total: usize = sources.iter().map(|payload| payload.len()).sum();
    if total == 0 {
        return None;
    }
    let dict_bytes = dict_bytes.min(total);
    let sample_len = LZ4_DICT_SAMPLE_BYTES.min(dict_bytes);
    let samples = dict_bytes / sample_len;
    let max_start = total - sample_len;

    let mut dict = Vec::with_capacity(samples * sample_len);
    for i in 0..samples {
        let start = if samples <= 1 {
            0
        } else {
            (i as u128 * max_start as u128 / (samples as u128 - 1)) as usize
        };
        copy_concatenated(&sources, start, sample_len, &mut dict);
    }
    (!dict.is_empty()).then_some(dict)
}

/// Appends `len` bytes starting at `start` of the concatenation of `sources` to `out`.
fn copy_concatenated(sources: &[&[u8]], start: usize, len: usize, out: &mut Vec<u8>) {
    let mut skip = start;
    let mut remaining = len;
    for src in sources {
        if skip >= src.len() {
            skip -= src.len();
            continue;
        }
        let take = (src.len() - skip).min(remaining);
        out.extend_from_slice(&src[skip..skip + take]);
        remaining -= take;
        skip = 0;
        if remaining == 0 {
            break;
        }
    }
}

/// Returns whether `dict` saves more bytes than it occupies (`dict` plus its 12-byte header),
/// estimated on up to [`LZ4_DICT_EVAL_BLOCKS`] odd-numbered blocks (those the dictionary was not
/// sampled from) and scaled to all buffered blocks.
fn lz4_dictionary_pays(blocks: &[(u32, u32, u32, Vec<u8>)], dict: &[u8]) -> bool {
    let held_out: Vec<&Vec<u8>> = blocks.iter().skip(1).step_by(2).map(|b| &b.3).collect();
    if held_out.is_empty() {
        return false;
    }
    let picked = held_out.len().min(LZ4_DICT_EVAL_BLOCKS);
    let (mut raw_sum, mut plain_sum, mut dict_sum) = (0u64, 0u64, 0u64);
    for i in 0..picked {
        let raw = held_out[i * held_out.len() / picked];
        raw_sum += raw.len() as u64;
        plain_sum += lz4_flex::block::compress(raw).len() as u64;
        dict_sum += lz4_flex::block::compress_with_dict(raw, dict).len() as u64;
    }
    let total_raw: u64 = blocks.iter().map(|b| b.3.len() as u64).sum();
    if raw_sum == 0 || dict_sum >= plain_sum {
        return false;
    }
    let estimated_saving =
        u128::from(plain_sum - dict_sum) * u128::from(total_raw) / u128::from(raw_sum);
    estimated_saving > (dict.len() + ZSTD_DICT_HEADER_LEN) as u128
}

/// Extracts up to `max_samples` slices of `chunk_bytes` from concatenated record payloads only
/// (excluding length/offset tables), evenly stride-sampled across all buffered blocks.
fn collect_payload_samples(
    raw_blocks: &[PendingRawBlock],
    max_samples: usize,
    chunk_bytes: usize,
) -> Vec<Vec<u8>> {
    if max_samples == 0 || chunk_bytes == 0 || raw_blocks.is_empty() {
        return Vec::new();
    }
    let total_bytes: usize = raw_blocks.iter().map(|b| b.payload.len()).sum();
    if total_bytes == 0 {
        return Vec::new();
    }
    let sample_len = chunk_bytes.min(total_bytes);
    let num_samples = max_samples.min(total_bytes.div_ceil(sample_len));
    if num_samples == 0 {
        return Vec::new();
    }
    let max_start = total_bytes.saturating_sub(sample_len);

    let mut samples = Vec::with_capacity(num_samples);
    let mut cur_block = 0usize;
    let mut cur_offset = 0usize;
    let mut cur_global = 0usize;

    for i in 0..num_samples {
        let target_start = if num_samples <= 1 || max_start == 0 {
            0
        } else {
            ((i as u128) * (max_start as u128) / ((num_samples - 1) as u128)) as usize
        };

        let mut skip = target_start.saturating_sub(cur_global);
        while skip > 0 && cur_block < raw_blocks.len() {
            let avail = raw_blocks[cur_block].payload.len() - cur_offset;
            if skip < avail {
                cur_offset += skip;
                cur_global += skip;
                skip = 0;
            } else {
                skip -= avail;
                cur_global += avail;
                cur_offset = 0;
                cur_block += 1;
            }
        }

        let mut sample = Vec::with_capacity(sample_len);
        let mut copy_block = cur_block;
        let mut copy_offset = cur_offset;
        let mut remaining = sample_len;
        while remaining > 0 && copy_block < raw_blocks.len() {
            let src = &raw_blocks[copy_block].payload[copy_offset..];
            if src.is_empty() {
                copy_block += 1;
                copy_offset = 0;
                continue;
            }
            let take = remaining.min(src.len());
            sample.extend_from_slice(&src[..take]);
            remaining -= take;
            copy_offset += take;
            if copy_offset >= raw_blocks[copy_block].payload.len() {
                copy_block += 1;
                copy_offset = 0;
            }
        }
        if !sample.is_empty() {
            samples.push(sample);
        }
    }
    samples
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stored_fields_config_validation() {
        assert!(StoredFieldsConfig::default().validate().is_ok());
        assert!(matches!(
            StoredFieldsWriter::new(StoredFieldsConfig::default().with_target_block_bytes(0)),
            Err(StoredFieldsError::InvalidConfig { .. })
        ));
        assert!(matches!(
            StoredFieldsWriter::new(
                StoredFieldsConfig::default().with_max_uncompressed_block_bytes(7)
            ),
            Err(StoredFieldsError::InvalidConfig { .. })
        ));
        let mut writer = StoredFieldsWriter::new(
            StoredFieldsConfig::default().with_max_uncompressed_block_bytes(16),
        )
        .expect("valid config");
        // Single-doc block = 8 + 1 + 8 = 17 > 16.
        assert!(matches!(
            writer.append_raw_utf8(b"12345678"),
            Err(StoredFieldsError::DocumentTooLarge {
                doc_bytes: 8,
                max_block_bytes: 16
            })
        ));
    }

    #[test]
    fn default_cap_accepts_documents_above_sixteen_mib() {
        let mut record = vec![SOURCE_CODEC_RAW_UTF8];
        record.resize(1 + 17 * 1024 * 1024, b'a');
        let offsets = [0u32, record.len() as u32];
        let mut writer = StoredFieldsWriter::with_defaults();
        writer
            .append_encoded_records(&record, &offsets)
            .expect("17 MiB record fits the default cap");
        assert_eq!(writer.doc_count(), 1);
    }

    #[test]
    fn stored_fields_empty_writer_emits_valid_40b_header() {
        let writer = StoredFieldsWriter::with_defaults();
        assert_eq!(writer.doc_count(), 0);
        assert_eq!(writer.block_count(), 0);
        assert_eq!(writer.compression(), StoredCompressionCodec::Lz4);
        let bytes = writer.finish().expect("finish empty");
        assert_eq!(bytes.len(), STORED_FIELDS_HEADER_LEN);
        let header = StoredFieldsHeader::decode_slice(&bytes, bytes.len() as u64).expect("header");
        assert_eq!(header.doc_count, 0);
        assert_eq!(header.block_count, 0);
        assert_eq!(header.data_offset, STORED_FIELDS_HEADER_LEN as u64);
    }

    #[test]
    fn stored_fields_oversized_doc_gets_isolated_block() {
        let cfg = StoredFieldsConfig::default()
            .with_target_block_bytes(64)
            .with_max_uncompressed_block_bytes(4096);
        let mut writer = StoredFieldsWriter::new(cfg).expect("writer");
        assert_eq!(writer.append_raw_utf8(b"{\"a\":1}").expect("d0"), 0);
        assert_eq!(writer.block_count(), 1);
        let big = vec![b'x'; 200];
        assert_eq!(writer.append_raw_utf8(&big).expect("d1"), 1);
        // d0 flushed into block 0; big doc flushed into its own block 1.
        assert_eq!(writer.block_count(), 2);
        assert_eq!(writer.append_missing().expect("d2"), 2);
        assert_eq!(writer.block_count(), 3);
        let bytes = writer.finish().expect("finish");
        let header =
            StoredFieldsHeader::decode_slice(&bytes[..40], bytes.len() as u64).expect("hdr");
        assert_eq!(header.doc_count, 3);
        assert_eq!(header.block_count, 3);
    }

    #[test]
    fn collect_payload_samples_strides_across_all_blocks_without_lengths() {
        let blocks = vec![
            PendingRawBlock {
                first_doc_id: 0,
                doc_count: 1,
                record_lengths: vec![4],
                payload: vec![b'A'; 4],
            },
            PendingRawBlock {
                first_doc_id: 1,
                doc_count: 1,
                record_lengths: vec![4],
                payload: vec![b'B'; 4],
            },
            PendingRawBlock {
                first_doc_id: 2,
                doc_count: 1,
                record_lengths: vec![4],
                payload: vec![b'C'; 4],
            },
            PendingRawBlock {
                first_doc_id: 3,
                doc_count: 1,
                record_lengths: vec![4],
                payload: vec![b'D'; 4],
            },
        ];
        let samples = collect_payload_samples(&blocks, 2, 4);
        assert_eq!(samples.len(), 2);
        assert_eq!(samples[0], vec![b'A'; 4]);
        assert_eq!(samples[1], vec![b'D'; 4]);

        let mid_samples = collect_payload_samples(&blocks, 3, 4);
        assert_eq!(mid_samples.len(), 3);
        assert_eq!(mid_samples[0], vec![b'A'; 4]);
        assert_eq!(mid_samples[1], vec![b'B', b'B', b'C', b'C']);
        assert_eq!(mid_samples[2], vec![b'D'; 4]);
    }

    fn pending_block(first_doc_id: u32, payload: Vec<u8>) -> PendingRawBlock {
        PendingRawBlock {
            first_doc_id,
            doc_count: 1,
            record_lengths: vec![payload.len() as u32],
            payload,
        }
    }

    #[test]
    fn lz4_dict_config_validation_and_defaults() {
        let config = StoredFieldsConfig::lz4_dict();
        assert_eq!(config.compression, StoredCompressionCodec::Lz4Dict);
        assert_eq!(
            config.target_block_bytes,
            DEFAULT_LZ4_DICT_BLOCK_TARGET_BYTES
        );
        assert!(config.validate().is_ok());
        assert!(matches!(
            StoredFieldsConfig::lz4_dict()
                .with_lz4_dict_bytes(0)
                .validate(),
            Err(StoredFieldsError::InvalidConfig { .. })
        ));
        assert!(matches!(
            StoredFieldsConfig::lz4_dict()
                .with_lz4_dict_bytes(DEFAULT_LZ4_DICT_BYTES + 1)
                .validate(),
            Err(StoredFieldsError::InvalidConfig { .. })
        ));
        assert_eq!(
            StoredFieldsConfig::default().compression,
            StoredCompressionCodec::Lz4
        );
    }

    #[test]
    fn copy_concatenated_spans_sources() {
        let sources: [&[u8]; 3] = [b"abcd", b"efgh", b"ijkl"];
        let mut out = Vec::new();
        copy_concatenated(&sources, 2, 8, &mut out);
        assert_eq!(out, b"cdefghij");
        out.clear();
        copy_concatenated(&sources, 9, 10, &mut out);
        assert_eq!(out, b"jkl");
        out.clear();
        copy_concatenated(&sources, 0, 4, &mut out);
        assert_eq!(out, b"abcd");
    }

    #[test]
    fn lz4_dictionary_is_bounded_and_skips_held_out_blocks() {
        let blocks: Vec<PendingRawBlock> = (0..32u32)
            .map(|i| {
                let fill = if i % 2 == 0 { b'E' } else { b'O' };
                pending_block(i, vec![fill; 32 * 1024])
            })
            .collect();
        let raw_bytes = 32 * 32 * 1024;
        let dict = build_lz4_dictionary(&blocks, raw_bytes, 64 * 1024).expect("dictionary");
        assert!(dict.len() <= 64 * 1024);
        assert!(dict.len() <= raw_bytes / 16);
        assert!(dict.iter().all(|&b| b == b'E'), "odd blocks must stay out");

        let small = build_lz4_dictionary(&blocks, raw_bytes, 64 * 1024).map(|d| d.len());
        assert_eq!(small, Some(64 * 1024));
        // Budget below 4 KiB, or a single block, builds nothing.
        assert!(build_lz4_dictionary(&blocks, 32 * 1024, 64 * 1024).is_none());
        assert!(build_lz4_dictionary(&blocks[..1], raw_bytes, 64 * 1024).is_none());
        assert!(build_lz4_dictionary(&[], raw_bytes, 64 * 1024).is_none());
    }

    #[test]
    fn lz4_dictionary_pays_only_when_it_saves_more_than_it_costs() {
        // Blocks that repeat one 4 KiB pattern: a dictionary holding the pattern saves almost
        // everything, an unrelated dictionary saves nothing.
        let mut state = 0x1234_5678_u64;
        let mut noise = |len: usize| -> Vec<u8> {
            (0..len)
                .map(|_| {
                    state = state
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    (state >> 56) as u8
                })
                .collect()
        };
        let pattern = noise(4096);
        let blocks: Vec<(u32, u32, u32, Vec<u8>)> = (0..16u32)
            .map(|i| {
                let mut raw = pattern.clone();
                raw.extend_from_slice(&noise(64));
                (i, 1, raw.len() as u32, raw)
            })
            .collect();
        assert!(lz4_dictionary_pays(&blocks, &pattern));
        assert!(!lz4_dictionary_pays(&blocks, &noise(4096)));
        assert!(!lz4_dictionary_pays(&blocks[..1], &pattern));
    }

    #[test]
    fn lz4_dict_writer_without_documents_is_plain_lz4() {
        let bytes = StoredFieldsWriter::new(StoredFieldsConfig::lz4_dict())
            .expect("writer")
            .finish()
            .expect("finish");
        let header = StoredFieldsHeader::decode_slice(
            &bytes[..STORED_FIELDS_HEADER_LEN],
            bytes.len() as u64,
        )
        .expect("header");
        assert_eq!(header.compression_codec(), Ok(StoredCompressionCodec::Lz4));
        assert_eq!(header.block_count, 0);
    }

    #[test]
    fn lz4_dict_writer_rejects_adopted_zstd_dictionaries() {
        let mut writer = StoredFieldsWriter::new(StoredFieldsConfig::lz4_dict()).expect("writer");
        assert!(matches!(
            writer.adopt_zstd_dictionary(b"dictionary"),
            Err(StoredFieldsError::InvalidConfig { .. })
        ));
    }
}
