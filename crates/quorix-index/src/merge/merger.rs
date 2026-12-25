//! Multi-section `.qseg` compaction, `PoolKind::Merge` CPU offloading, atomic
//! [`ShardMergeCoordinator`], [`DelAwareSegmentVerifier`], and startup orphan cleanup
//!.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`, zero `unsafe` blocks).

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};
use std::time::{Duration, Instant};

use quorix_common::{
    BitsetView, BoundedCpuPool, BoxFuture, CoarseMap, FieldId, FixedBitset, PoolKind, QuorixError,
    QuorixResult, SegmentUlid, ThreadPoolRegistry,
};
use quorix_storage::{
    AlignedBufPool, CommitMeta, CommitReport, QsegHeaderTrailerVerifier, SegmentCorruption,
    SegmentFileRef, SegmentIntegrityVerifier, SegmentPinSet, ShardCommitManager, StorageIo,
    WalSegmentPool, is_orphan_temp_filename, is_segment_artifact_filename,
};
use tokio::sync::oneshot;

use crate::bkd::{
    BKD_INNER_HEADER_LEN, BKD_INNER_NODE_LEN, BKD_KEY_BYTES_1D, BKD_LEAF_ALIGN,
    BKD_LEAF_HEADER_LEN, BkdError, BkdFieldBuilder, BkdKeyKind, BkdLeafHeader, BkdNdFieldBuilder,
    BkdNdKeyKind, BkdSectionReader, BkdSectionWriter, decode_date_millis_key, decode_f64_key,
    decode_i64_key, decode_u64_key,
};
use crate::block_join::{BlockJoinReader, BlockJoinWriter};
use crate::doc_values::{
    ColumnKind, DocValuesSectionReader, DocValuesSectionWriter, SortedKeywordColumnReader,
    decode_doc_values_bytes,
};
use crate::dwpt::flush::decode_norms_bytes;
use crate::dwpt::{
    BYTE4_TO_INT_LUT, NORMS_DIR_ENTRY_LEN as DWPT_NORMS_DIR_ENTRY_LEN,
    NORMS_HEADER_LEN as DWPT_NORMS_HEADER_LEN, NormsSectionReader as DwptNormsSectionReader,
    QsfzSectionReader as DwptQsfzSectionReader,
    STORED_FIELDS_LZ4_MAGIC as DWPT_STORED_FIELDS_LZ4_MAGIC,
    STORED_FIELDS_SECTION_MAGIC as DWPT_STORED_FIELDS_MAGIC,
    STORED_FIELDS_ZSTD_MAGIC as DWPT_STORED_FIELDS_ZSTD_MAGIC,
    StoredFieldsSectionReader as DwptStoredFieldsSectionReader,
};
use crate::id_index::{
    DEFAULT_BLOOM_BITS_PER_KEY, IdEntry, IdPrimaryIndexIter, IdPrimaryIndexReader, SortedIdTable,
};
use crate::index_sort::{
    IndexSortSpec, SortKeyValue, SortedMergeUnit, compare_sort_key_slices, kway_merge_sorted_units,
};
use crate::merge::delete_queue::{DELETED_DOC_ID, DocIdRemap, MergeDeleteQueue, MergeId};
use crate::merge::dv_merge::{ColumnInputs, DocOrder, merge_keyword_column, merge_numeric_column};
use crate::merge::kway::KWayHeap;
use crate::merge::live_docs::{DelError, LiveDocs};
use crate::merge::policy::{MergeCandidate, SegmentMergeInfo, TieredMergePolicy};
use crate::norms_positions::{
    IndexOptions, NormsReader, NormsWriter, PositionOccurrence, PositionsSectionReader,
    PositionsSectionWriter, decode_positions_bytes,
};
use crate::postings::{
    BLOCK_LEN, Bp128Codec, DenseBitsetConfig, NO_MORE_DOCS, PostingInput, PostingsSectionReader,
    PostingsSectionWriter, decode_varint_u32,
};
use crate::qseg::{
    CODEC_FLAG_SORTED, FieldBm25Stats, FieldInfoEntry, FieldInfosProto, FieldMinMaxStats,
    MAX_QSEG_DOC_COUNT, QsegReader, QsegWriter, SectionKind, qseg_filename,
};
use crate::star_tree::{StarTreeBuilder, StarTreeConfig, StarTreeDimValue, StarTreeDimensionKind};
use crate::stored_fields::format::{
    BLOCK_INDEX_ENTRY_LEN, BlockIndexEntry, DecodedBlock, SOURCE_CODEC_ABSENT,
    SOURCE_CODEC_RAW_UTF8, STORED_FIELDS_HEADER_LEN as QSTF_HEADER_LEN,
    STORED_FIELDS_MAGIC as QSTF_MAGIC, StoredCompressionCodec, StoredFieldsHeader,
    ZSTD_DICT_SAMPLE_CHUNK_BYTES, validate_block_index, validate_zstd_dict_blob,
};
use crate::stored_fields::lz4_block::Lz4Scratch;
use crate::stored_fields::{StoredFieldsConfig, StoredFieldsWriter};
use crate::term_dict::{
    TermDictConfig, TermDictIter, TermDictSectionReader, TermDictSectionWriter, TermMeta,
};
use crate::thread_budget::ThreadBudget;

const STACK_BP128_BLOCKS: usize = 4;

/// Threads one background merge may use, so merges running during bulk ingest leave the CPU to
/// the indexing threads.
pub const BACKGROUND_MERGE_PARALLELISM: usize = 1;

/// Configuration governing how [`compact_segments`] re-encodes merged `.qseg` sections.
#[derive(Debug, Clone)]
pub struct CompactionOptions {
    /// Section 7 (`STORED_FIELDS`) block codec and sizing configuration.
    pub stored_fields_config: StoredFieldsConfig,
    /// Section 1 (`TERM_DICT_FST`) BlockTree suffix-block sizing.
    pub term_dict_config: TermDictConfig,
    /// Section 2 (`POSTINGS`) threshold controlling `DENSE_BITSET` vs `SIMD-BP128`.
    pub dense_bitset_config: DenseBitsetConfig,
    /// Section 10 (`ID_PRIMARY_INDEX`) Split-Block Bloom Filter bits per key.
    pub id_bloom_bits_per_key: u8,
    /// Optional Section 11 (`STAR_TREE`) configuration rebuilt over live docs during compaction.
    pub star_tree_config: Option<StarTreeConfig>,
    /// Maximum number of threads one compaction may use, the calling thread included.
    ///
    /// With `1` every section is merged in order on the calling thread. With more, independent
    /// sections run concurrently and Zstd stored-field blocks are compressed in parallel; the
    /// produced `.qseg` bytes are the same for every value.
    pub merge_parallelism: usize,
    /// Flag that cancels the compaction when set: the merge stops between terms, blocks and
    /// columns with [`QuorixError::TaskCancelled`] and produces no output. `None` never cancels.
    pub cancel: Option<Arc<AtomicBool>>,
}

impl Default for CompactionOptions {
    fn default() -> Self {
        Self {
            stored_fields_config: StoredFieldsConfig::zstd_dict_merge(),
            term_dict_config: TermDictConfig::default(),
            dense_bitset_config: DenseBitsetConfig::default(),
            id_bloom_bits_per_key: DEFAULT_BLOOM_BITS_PER_KEY,
            star_tree_config: None,
            merge_parallelism: BACKGROUND_MERGE_PARALLELISM,
            cancel: None,
        }
    }
}

impl CompactionOptions {
    /// Returns compaction options tuned for explicit `_forcemerge` operations:
    /// shared-dictionary Zstd level 6 with 8 KiB target blocks and a freshly trained dictionary
    /// to minimize on-disk stored-fields size while keeping point-lookup decompression bounded.
    ///
    /// Background merges use [`Self::default`] (shared-dictionary Zstd level 3, 8 KiB blocks,
    /// one thread, dictionary of a dominant source reused) so routine merge CPU stays low.
    ///
    /// The merge may use every core available to the process (`available_parallelism`, which
    /// honours the Linux cgroup CPU quota).
    #[must_use]
    pub fn for_force_merge() -> Self {
        Self {
            stored_fields_config: StoredFieldsConfig::zstd_dict_force_merge(),
            merge_parallelism: std::thread::available_parallelism()
                .map_or(1, std::num::NonZeroUsize::get),
            ..Self::default()
        }
    }

    /// Returns these options with the compaction cancelled whenever `cancel` is set.
    #[must_use]
    pub fn with_cancel(mut self, cancel: Arc<AtomicBool>) -> Self {
        self.cancel = Some(cancel);
        self
    }

    /// Whether the cancel flag is set.
    #[must_use]
    #[inline]
    pub fn is_cancelled(&self) -> bool {
        self.cancel
            .as_ref()
            .is_some_and(|flag| flag.load(AtomicOrdering::Relaxed))
    }

    /// Fails with [`QuorixError::TaskCancelled`] when the cancel flag is set.
    #[inline]
    pub fn check_cancelled(&self) -> QuorixResult<()> {
        if self.is_cancelled() {
            return Err(QuorixError::TaskCancelled {
                reason: "segment merge cancelled".to_owned(),
            });
        }
        Ok(())
    }

    /// Returns these options with the compaction limited to `merge_parallelism` threads.
    #[must_use]
    pub const fn with_merge_parallelism(mut self, merge_parallelism: usize) -> Self {
        self.merge_parallelism = merge_parallelism;
        self
    }

    /// Validates all nested compaction configuration values.
    pub fn validate(&self) -> QuorixResult<()> {
        self.stored_fields_config
            .validate()
            .map_err(QuorixError::from)?;
        self.term_dict_config
            .validate()
            .map_err(QuorixError::from)?;
        if self.merge_parallelism == 0 {
            return Err(QuorixError::IllegalArgument {
                reason: "CompactionOptions merge_parallelism must be >= 1".to_owned(),
            });
        }
        if self.id_bloom_bits_per_key == 0 {
            return Err(QuorixError::IllegalArgument {
                reason: "CompactionOptions id_bloom_bits_per_key must be >= 1".to_owned(),
            });
        }
        if let Some(ref st) = self.star_tree_config {
            st.validate().map_err(QuorixError::from)?;
        }
        Ok(())
    }
}

/// Snapshot of one immutable `.qseg` bundle paired with its point-in-time [`LiveDocs`].
#[derive(Debug, Clone)]
pub struct MergeSegmentInput {
    /// Open zero-copy reader over the immutable source `.qseg` bundle.
    pub qseg: Arc<QsegReader>,
    /// Point-in-time tombstone snapshot captured when the merge starts.
    pub live_docs: LiveDocs,
}

impl MergeSegmentInput {
    /// Constructs a validated [`MergeSegmentInput`] ensuring ULID and `doc_count` match.
    pub fn new(qseg: Arc<QsegReader>, live_docs: LiveDocs) -> QuorixResult<Self> {
        if qseg.segment_ulid() != live_docs.segment_ulid() {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "MergeSegmentInput ULID mismatch: qseg={}, live_docs={}",
                    qseg.segment_ulid(),
                    live_docs.segment_ulid()
                ),
            });
        }
        if qseg.doc_count() != live_docs.doc_count() {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "MergeSegmentInput doc_count mismatch for {}: qseg={}, live_docs={}",
                    qseg.segment_ulid(),
                    qseg.doc_count(),
                    live_docs.doc_count()
                ),
            });
        }
        Ok(Self { qseg, live_docs })
    }
}

/// Outcome returned by [`compact_segments`] and [`compact_segments_on_pool`].
#[derive(Debug)]
pub enum CompactionResult {
    /// At least one document survived compaction; `writer` holds the merged `.qseg` bundle.
    Merged {
        /// Serialized-ready `.qseg` builder containing all merged sections.
        writer: QsegWriter,
        /// O(1) `(old_seg_ulid, old_doc_id) -> new_doc_id` remap for [`MergeDeleteQueue`].
        remap: DocIdRemap,
        /// Total document count across all input segments prior to compaction.
        input_doc_count: u32,
        /// Live document count written into the merged `.qseg` bundle (`>= 1`).
        live_doc_count: u32,
        /// Deleted documents reclaimed by this compaction (`input_doc_count - live_doc_count`).
        reclaimed_deletes: u32,
        /// Wall time spent in each section merge (boxed to keep the variant small).
        timings: Box<MergeSectionTimings>,
    },
    /// Every document across all inputs was deleted; no output `.qseg` file should be created.
    AllDeleted {
        /// Reserved output ULID recorded on the [`DocIdRemap`].
        output_ulid: SegmentUlid,
        /// O(1) remap mapping every source document to [`DELETED_DOC_ID`].
        remap: DocIdRemap,
        /// Total document count across all input segments prior to compaction.
        input_doc_count: u32,
        /// Deleted documents reclaimed (equals `input_doc_count`).
        reclaimed_deletes: u32,
    },
}

/// Handle referencing the isolated [`PoolKind::Merge`] CPU pool.
#[derive(Clone)]
pub enum MergePoolHandle {
    /// Direct reference to a [`BoundedCpuPool`] verified to have `PoolKind::Merge`.
    Pool(Arc<BoundedCpuPool>),
    /// Reference to a full [`ThreadPoolRegistry`], always dispatching onto `PoolKind::Merge`.
    Registry(Arc<ThreadPoolRegistry>),
}

impl fmt::Debug for MergePoolHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Pool(pool) => f
                .debug_struct("MergePoolHandle::Pool")
                .field("kind", &pool.kind())
                .finish(),
            Self::Registry(_) => f.write_str("MergePoolHandle::Registry(PoolKind::Merge)"),
        }
    }
}

impl MergePoolHandle {
    /// Wraps a [`BoundedCpuPool`], rejecting any pool whose kind is not [`PoolKind::Merge`].
    pub fn from_pool(pool: Arc<BoundedCpuPool>) -> QuorixResult<Self> {
        if pool.kind() != PoolKind::Merge {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "expected PoolKind::Merge thread pool, got PoolKind::{:?}",
                    pool.kind()
                ),
            });
        }
        Ok(Self::Pool(pool))
    }

    /// Wraps a [`ThreadPoolRegistry`] and dispatches merges onto [`PoolKind::Merge`].
    #[must_use]
    pub fn from_registry(registry: Arc<ThreadPoolRegistry>) -> Self {
        Self::Registry(registry)
    }

    /// Borrows the underlying [`BoundedCpuPool`] (`PoolKind::Merge`).
    #[must_use]
    pub fn as_pool(&self) -> &BoundedCpuPool {
        match self {
            Self::Pool(pool) => pool.as_ref(),
            Self::Registry(registry) => registry.pool(PoolKind::Merge),
        }
    }
}

/// Offloads [`compact_segments`] onto `merge_pool` ([`PoolKind::Merge`]) so async Tokio I/O
/// workers never block during CPU-intensive segment compaction.
pub async fn compact_segments_on_pool(
    merge_pool: &MergePoolHandle,
    inputs: Vec<MergeSegmentInput>,
    output_ulid: SegmentUlid,
    options: CompactionOptions,
) -> QuorixResult<CompactionResult> {
    let pool = merge_pool.as_pool();
    if pool.kind() != PoolKind::Merge {
        return Err(QuorixError::IllegalArgument {
            reason: format!(
                "expected PoolKind::Merge thread pool, got PoolKind::{:?}",
                pool.kind()
            ),
        });
    }

    let (tx, rx) = oneshot::channel();
    pool.try_spawn(move || {
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            compact_segments(&inputs, output_ulid, &options)
        }))
        .unwrap_or_else(|_| {
            Err(QuorixError::Internal {
                reason: "segment compaction task panicked on merge CPU pool".to_owned(),
                caused_by: None,
            })
        });
        let _ = tx.send(outcome);
    })?;

    rx.await.map_err(|_| QuorixError::Internal {
        reason: "merge CPU pool worker dropped compaction result channel".to_owned(),
        caused_by: None,
    })?
}

/// Compacts multiple immutable `.qseg` bundles and snapshot [`LiveDocs`] into a single merged
/// [`QsegWriter`] plus an O(1) [`DocIdRemap`].
///
/// Merges all sections present across `inputs`:
/// - Section 0: `FIELD_INFOS`
/// - Section 1: `TERM_DICT_FST`
/// - Section 2: `POSTINGS` (`SIMD-BP128` + `VINT_TAIL` + `DENSE_BITSET`)
/// - Section 3: `POSITIONS_OFFSETS` (skipping deleted occurrences in O(1))
/// - Section 4: `DOC_VALUES` (all 6 `ColumnKind`s, single & multi-valued)
/// - Section 5: `BKD_POINTS` (`I64`, `U64`, `F64`, `DateMillis`)
/// - Section 7: `STORED_FIELDS` (both `QSTF` and `QSRC`, emitted canonically via `QSTF`)
/// - Section 8: `NORMS` (both 64B-aligned `NormsWriter` and `dwpt` `QNRM` formats)
/// - Section 10: `ID_PRIMARY_INDEX` (fresh Split-Block Bloom + sorted table)
/// - Footer BM25 and min/max statistics.
pub fn compact_segments(
    inputs: &[MergeSegmentInput],
    output_ulid: SegmentUlid,
    options: &CompactionOptions,
) -> QuorixResult<CompactionResult> {
    options.validate()?;
    options.check_cancelled()?;
    if inputs.is_empty() {
        return Err(QuorixError::IllegalArgument {
            reason: "cannot compact zero input segments".to_owned(),
        });
    }

    let mut seen_ulids = BTreeSet::new();
    let mut input_doc_count: u64 = 0;
    let mut any_block_join = false;
    let mut max_bj_levels = 0usize;

    for input in inputs {
        let ulid = input.qseg.segment_ulid();
        if ulid != input.live_docs.segment_ulid() {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "input ULID mismatch: qseg={ulid}, live_docs={}",
                    input.live_docs.segment_ulid()
                ),
            });
        }
        if input.qseg.doc_count() != input.live_docs.doc_count() {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "input doc_count mismatch for {ulid}: qseg={}, live_docs={}",
                    input.qseg.doc_count(),
                    input.live_docs.doc_count()
                ),
            });
        }
        if !seen_ulids.insert(ulid) {
            return Err(QuorixError::IllegalArgument {
                reason: format!("duplicate input segment {ulid} passed to compact_segments"),
            });
        }
        if input
            .qseg
            .section_entry(SectionKind::BlockJoinMeta)
            .is_some()
        {
            let bj = BlockJoinReader::open_from_qseg(&input.qseg)?;
            any_block_join = true;
            max_bj_levels = max_bj_levels.max(bj.level_count());
        }
        input_doc_count = input_doc_count
            .checked_add(u64::from(input.qseg.doc_count()))
            .ok_or_else(|| QuorixError::IllegalArgument {
                reason: "input_doc_count overflowed u64".to_owned(),
            })?;
    }

    let deduped_inputs = dedup_live_docs_across_inputs(inputs, options)?;
    let inputs = deduped_inputs.as_deref().unwrap_or(inputs);

    let mut total_live_u64: u64 = 0;
    let mut per_seg_remaps: Vec<Vec<u32>> = Vec::with_capacity(inputs.len());
    let mut merged_bj_levels: Vec<Vec<u32>> = if any_block_join {
        vec![Vec::new(); max_bj_levels]
    } else {
        Vec::new()
    };

    for input in inputs {
        let seg_docs = input.qseg.doc_count();
        let mut seg_map = vec![DELETED_DOC_ID; seg_docs as usize];

        if any_block_join
            && input
                .qseg
                .section_entry(SectionKind::BlockJoinMeta)
                .is_some()
        {
            let bj = BlockJoinReader::open_from_qseg(&input.qseg)?;
            let root_pb = bj
                .parent_bitset(0)
                .ok_or_else(|| QuorixError::StorageCorruption {
                    reason: "BLOCK_JOIN_META missing level 0 parent_bitset".to_owned(),
                    caused_by: None,
                })?;

            // Walk contiguous root blocks atomically: if the root parent is deleted, drop the
            // entire block so zero orphaned child documents can survive compaction.
            let mut cursor = 0u32;
            while cursor < seg_docs {
                let Some(parent) = root_pb.next_set_bit(cursor) else {
                    return Err(QuorixError::StorageCorruption {
                        reason: format!(
                            "BLOCK_JOIN_META missing root parent terminating docs {cursor}..{seg_docs}"
                        ),
                        caused_by: None,
                    });
                };
                if input.live_docs.is_live(parent) {
                    let mut block_live_children = Vec::new();
                    for child in cursor..parent {
                        if input.live_docs.is_live(child) {
                            block_live_children.push(child);
                        }
                    }
                    let needed = block_live_children.len() as u64 + 1;
                    if total_live_u64 + needed > u64::from(MAX_QSEG_DOC_COUNT) {
                        return Err(QuorixError::IllegalArgument {
                            reason: format!(
                                "merged live_doc_count exceeds i32::MAX ({MAX_QSEG_DOC_COUNT})"
                            ),
                        });
                    }
                    for child in block_live_children {
                        let new_doc = total_live_u64 as u32;
                        seg_map[child as usize] = new_doc;
                        for (lvl, parent_list) in merged_bj_levels.iter_mut().enumerate().skip(1) {
                            // A segment with fewer levels has no document deeper than its own last level.
                            if bj.parent_bitset(lvl).is_none_or(|pb| pb.is_parent(child)) {
                                parent_list.push(new_doc);
                            }
                        }
                        total_live_u64 += 1;
                    }
                    let new_parent = total_live_u64 as u32;
                    seg_map[parent as usize] = new_parent;
                    for parent_list in &mut merged_bj_levels {
                        parent_list.push(new_parent);
                    }
                    total_live_u64 += 1;
                }
                cursor = parent + 1;
            }
        } else {
            for (old_doc, slot) in seg_map.iter_mut().enumerate() {
                if input.live_docs.is_live(old_doc as u32) {
                    if total_live_u64 >= u64::from(MAX_QSEG_DOC_COUNT) {
                        return Err(QuorixError::IllegalArgument {
                            reason: format!(
                                "merged live_doc_count exceeds i32::MAX ({MAX_QSEG_DOC_COUNT})"
                            ),
                        });
                    }
                    let new_doc = total_live_u64 as u32;
                    *slot = new_doc;
                    if any_block_join {
                        for parent_list in &mut merged_bj_levels {
                            parent_list.push(new_doc);
                        }
                    }
                    total_live_u64 += 1;
                }
            }
        }

        per_seg_remaps.push(seg_map);
    }

    let merged_block_join = any_block_join.then_some(merged_bj_levels);
    compact_segments_with_remaps(
        inputs,
        output_ulid,
        options,
        input_doc_count,
        total_live_u64 as u32,
        per_seg_remaps,
        merged_block_join,
        None,
    )
}

/// Performs an `O(N log K)` k-way sorted merge over pre-sorted input segments using a
/// [`BinaryHeap`], producing an already-sorted merged `.qseg` (`CODEC_FLAG_SORTED` +
/// `footer.index_sort_spec`) without full re-sorting.
///
/// When input segments carry Section 9 (`BLOCK_JOIN_META`), each contiguous
/// `[child_0..child_{m-1}, parent]` block is merged atomically using the **root parent's** sort
/// key, and dead-parent blocks are dropped completely so zero orphaned children can survive.
pub fn compact_segments_sorted(
    inputs: &[MergeSegmentInput],
    output_ulid: SegmentUlid,
    sort_spec: &IndexSortSpec,
    per_seg_keys: &[Vec<Vec<SortKeyValue>>],
    options: &CompactionOptions,
) -> QuorixResult<CompactionResult> {
    options.validate()?;
    sort_spec.validate()?;
    if inputs.is_empty() {
        return Err(QuorixError::IllegalArgument {
            reason: "cannot compact zero input segments".to_owned(),
        });
    }
    if per_seg_keys.len() != inputs.len() {
        return Err(QuorixError::IllegalArgument {
            reason: format!(
                "per_seg_keys length ({}) does not match inputs length ({})",
                per_seg_keys.len(),
                inputs.len()
            ),
        });
    }

    let mut seen_ulids = BTreeSet::new();
    let mut input_doc_count: u64 = 0;
    let mut any_block_join = false;
    let mut max_bj_levels = 0usize;

    for (seg_idx, input) in inputs.iter().enumerate() {
        let ulid = input.qseg.segment_ulid();
        if ulid != input.live_docs.segment_ulid() {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "input ULID mismatch: qseg={ulid}, live_docs={}",
                    input.live_docs.segment_ulid()
                ),
            });
        }
        if input.qseg.doc_count() != input.live_docs.doc_count() {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "input doc_count mismatch for {ulid}: qseg={}, live_docs={}",
                    input.qseg.doc_count(),
                    input.live_docs.doc_count()
                ),
            });
        }
        if !seen_ulids.insert(ulid) {
            return Err(QuorixError::IllegalArgument {
                reason: format!("duplicate input segment {ulid} passed to compact_segments_sorted"),
            });
        }
        if per_seg_keys[seg_idx].len() != input.qseg.doc_count() as usize {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "per_seg_keys[{seg_idx}] len ({}) != segment doc_count ({})",
                    per_seg_keys[seg_idx].len(),
                    input.qseg.doc_count()
                ),
            });
        }
        if input
            .qseg
            .section_entry(SectionKind::BlockJoinMeta)
            .is_some()
        {
            let bj = BlockJoinReader::open_from_qseg(&input.qseg)?;
            any_block_join = true;
            max_bj_levels = max_bj_levels.max(bj.level_count());
        }
        input_doc_count = input_doc_count
            .checked_add(u64::from(input.qseg.doc_count()))
            .ok_or_else(|| QuorixError::IllegalArgument {
                reason: "input_doc_count overflowed u64".to_owned(),
            })?;
    }

    let deduped_inputs = dedup_live_docs_across_inputs(inputs, options)?;
    let inputs = deduped_inputs.as_deref().unwrap_or(inputs);

    let mut streams: Vec<Vec<SortedMergeUnit>> = Vec::with_capacity(inputs.len());
    let mut bj_readers: Vec<Option<BlockJoinReader<'_>>> = Vec::with_capacity(inputs.len());

    for (seg_idx, input) in inputs.iter().enumerate() {
        let seg_docs = input.qseg.doc_count();
        let mut units = Vec::new();

        if any_block_join
            && input
                .qseg
                .section_entry(SectionKind::BlockJoinMeta)
                .is_some()
        {
            let bj = BlockJoinReader::open_from_qseg(&input.qseg)?;
            let root_pb = bj
                .parent_bitset(0)
                .ok_or_else(|| QuorixError::StorageCorruption {
                    reason: "BLOCK_JOIN_META missing level 0 parent_bitset".to_owned(),
                    caused_by: None,
                })?;
            let mut cursor = 0u32;
            while cursor < seg_docs {
                let Some(parent) = root_pb.next_set_bit(cursor) else {
                    return Err(QuorixError::StorageCorruption {
                        reason: format!(
                            "BLOCK_JOIN_META missing root parent terminating docs {cursor}..{seg_docs}"
                        ),
                        caused_by: None,
                    });
                };
                if input.live_docs.is_live(parent) {
                    units.push(SortedMergeUnit {
                        segment_idx: seg_idx,
                        first_old_doc: cursor,
                        last_old_doc: parent,
                        key: per_seg_keys[seg_idx][parent as usize].clone(),
                    });
                }
                cursor = parent + 1;
            }
            bj_readers.push(Some(bj));
        } else {
            for old_doc in 0..seg_docs {
                if input.live_docs.is_live(old_doc) {
                    units.push(SortedMergeUnit {
                        segment_idx: seg_idx,
                        first_old_doc: old_doc,
                        last_old_doc: old_doc,
                        key: per_seg_keys[seg_idx][old_doc as usize].clone(),
                    });
                }
            }
            bj_readers.push(None);
        }
        // A segment flushed before it was sorted arrives in arrival order; the sort is stable,
        // so an already sorted input keeps its order.
        units.sort_by(|a, b| compare_sort_key_slices(&a.key, &b.key, sort_spec));
        streams.push(units);
    }

    let ordered_units = kway_merge_sorted_units(streams, sort_spec)?;
    let mut per_seg_remaps: Vec<Vec<u32>> = inputs
        .iter()
        .map(|inp| vec![DELETED_DOC_ID; inp.qseg.doc_count() as usize])
        .collect();
    let mut merged_bj_levels: Vec<Vec<u32>> = if any_block_join {
        vec![Vec::new(); max_bj_levels]
    } else {
        Vec::new()
    };

    let mut total_live_u64 = 0u64;
    for unit in ordered_units {
        let input = &inputs[unit.segment_idx];
        let seg_map = &mut per_seg_remaps[unit.segment_idx];
        if let Some(ref bj) = bj_readers[unit.segment_idx] {
            for old_doc in unit.first_old_doc..unit.last_old_doc {
                if input.live_docs.is_live(old_doc) {
                    if total_live_u64 >= u64::from(MAX_QSEG_DOC_COUNT) {
                        return Err(QuorixError::IllegalArgument {
                            reason: format!(
                                "merged live_doc_count exceeds i32::MAX ({MAX_QSEG_DOC_COUNT})"
                            ),
                        });
                    }
                    let new_doc = total_live_u64 as u32;
                    seg_map[old_doc as usize] = new_doc;
                    for (lvl, parent_list) in merged_bj_levels.iter_mut().enumerate().skip(1) {
                        // A segment with fewer levels has no document deeper than its last level.
                        if bj.parent_bitset(lvl).is_none_or(|pb| pb.is_parent(old_doc)) {
                            parent_list.push(new_doc);
                        }
                    }
                    total_live_u64 += 1;
                }
            }
            if total_live_u64 >= u64::from(MAX_QSEG_DOC_COUNT) {
                return Err(QuorixError::IllegalArgument {
                    reason: format!(
                        "merged live_doc_count exceeds i32::MAX ({MAX_QSEG_DOC_COUNT})"
                    ),
                });
            }
            let new_parent = total_live_u64 as u32;
            seg_map[unit.last_old_doc as usize] = new_parent;
            for parent_list in &mut merged_bj_levels {
                parent_list.push(new_parent);
            }
            total_live_u64 += 1;
        } else {
            if total_live_u64 >= u64::from(MAX_QSEG_DOC_COUNT) {
                return Err(QuorixError::IllegalArgument {
                    reason: format!(
                        "merged live_doc_count exceeds i32::MAX ({MAX_QSEG_DOC_COUNT})"
                    ),
                });
            }
            let new_doc = total_live_u64 as u32;
            seg_map[unit.last_old_doc as usize] = new_doc;
            if any_block_join {
                for parent_list in &mut merged_bj_levels {
                    parent_list.push(new_doc);
                }
            }
            total_live_u64 += 1;
        }
    }

    let merged_block_join = any_block_join.then_some(merged_bj_levels);
    compact_segments_with_remaps(
        inputs,
        output_ulid,
        options,
        input_doc_count,
        total_live_u64 as u32,
        per_seg_remaps,
        merged_block_join,
        Some(sort_spec),
    )
}

/// Wall-clock time spent in each section merge of one segment compaction.
///
/// Sections run concurrently when [`CompactionOptions::merge_parallelism`] is above `1`, so
/// the entries overlap and their sum can exceed [`Self::total`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MergeSectionTimings {
    /// Threads the merge was allowed to use (calling thread included).
    pub parallelism: usize,
    /// Section 8 (`NORMS`).
    pub norms: Duration,
    /// Sections 1 + 2 + 3 (`TERM_DICT_FST`, `POSTINGS`, `POSITIONS_OFFSETS`).
    pub inverted: Duration,
    /// Section 4 (`DOC_VALUES`).
    pub doc_values: Duration,
    /// Section 5 (`BKD_POINTS`).
    pub bkd: Duration,
    /// Section 7 (`STORED_FIELDS`).
    pub stored_fields: Duration,
    /// Section 9 (`BLOCK_JOIN_META`).
    pub block_join: Duration,
    /// Section 10 (`ID_PRIMARY_INDEX`).
    pub id_index: Duration,
    /// Section 11 (`STAR_TREE`).
    pub star_tree: Duration,
    /// Wall time from the start of the first section to the end of the last one.
    pub sections_wall: Duration,
    /// Wall time of the whole compaction including `FIELD_INFOS` and footer assembly.
    pub total: Duration,
}

impl fmt::Display for MergeSectionTimings {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let ms = |d: Duration| d.as_secs_f64() * 1_000.0;
        write!(
            f,
            "parallelism={} norms_ms={:.1} inverted_ms={:.1} doc_values_ms={:.1} bkd_ms={:.1} \
             stored_fields_ms={:.1} block_join_ms={:.1} id_index_ms={:.1} star_tree_ms={:.1} \
             sections_wall_ms={:.1} total_ms={:.1}",
            self.parallelism,
            ms(self.norms),
            ms(self.inverted),
            ms(self.doc_values),
            ms(self.bkd),
            ms(self.stored_fields),
            ms(self.block_join),
            ms(self.id_index),
            ms(self.star_tree),
            ms(self.sections_wall),
            ms(self.total),
        )
    }
}

/// Returns `true` when `QUORIX_LOG_LEVEL` selects `debug` or `trace`.
fn debug_logging_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("QUORIX_LOG_LEVEL")
            .is_ok_and(|v| v.eq_ignore_ascii_case("debug") || v.eq_ignore_ascii_case("trace"))
    })
}

/// Runs `jobs` on the calling thread plus the helper threads `budget` grants, in queue order.
///
/// A helper thread holds its permit until the queue is empty, so permits freed by finished
/// sections can be taken by sections that fan out later (stored-field block compression).
/// Without helpers the jobs run in order on the calling thread.
fn run_section_jobs<'a>(budget: &ThreadBudget, jobs: Vec<Box<dyn FnOnce() + Send + 'a>>) {
    if jobs.len() < 2 || budget.helper_threads() == 0 {
        for job in jobs {
            job();
        }
        return;
    }
    let helpers_wanted = jobs.len() - 1;
    let queue = Mutex::new(VecDeque::from(jobs));
    let work = || {
        loop {
            let next = queue
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .pop_front();
            match next {
                Some(job) => job(),
                None => break,
            }
        }
    };
    std::thread::scope(|scope| {
        for _ in 0..helpers_wanted {
            let permit = budget.try_acquire(1);
            if permit.count() == 0 {
                break;
            }
            let work = &work;
            scope.spawn(move || {
                let _permit = permit;
                work();
            });
        }
        work();
    });
}

/// Runs `body` unless an earlier section already failed, records its error flag and stores the
/// outcome with the elapsed wall time in `slot`.
fn run_section<T>(
    failed: &AtomicBool,
    slot: &mut Option<QuorixResult<(T, Duration)>>,
    body: impl FnOnce() -> QuorixResult<T>,
) {
    if failed.load(AtomicOrdering::Acquire) {
        return;
    }
    let started = Instant::now();
    let outcome = body().map(|value| (value, started.elapsed()));
    if outcome.is_err() {
        failed.store(true, AtomicOrdering::Release);
    }
    *slot = Some(outcome);
}

/// Removes and returns the error stored in `slot`, if any.
fn take_section_error<T>(slot: &mut Option<QuorixResult<T>>) -> Option<QuorixError> {
    match slot.take() {
        Some(Err(err)) => Some(err),
        other => {
            *slot = other;
            None
        }
    }
}

/// Folds the footer min/max statistics of `other` into `into`, per field and per value kind.
///
/// Equivalent to having recorded the values of both maps into one map.
fn merge_min_max_stats(
    into: &mut BTreeMap<u32, FieldMinMaxStats>,
    other: BTreeMap<u32, FieldMinMaxStats>,
) {
    for (field_id, stat) in other {
        let Some(entry) = into.get_mut(&field_id) else {
            into.insert(field_id, stat);
            continue;
        };
        entry.min_i64 = match (entry.min_i64, stat.min_i64) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        };
        entry.max_i64 = match (entry.max_i64, stat.max_i64) {
            (Some(a), Some(b)) => Some(a.max(b)),
            (a, b) => a.or(b),
        };
        entry.min_u64 = match (entry.min_u64, stat.min_u64) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        };
        entry.max_u64 = match (entry.max_u64, stat.max_u64) {
            (Some(a), Some(b)) => Some(a.max(b)),
            (a, b) => a.or(b),
        };
        entry.min_f64 = match (entry.min_f64, stat.min_f64) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        };
        entry.max_f64 = match (entry.max_f64, stat.max_f64) {
            (Some(a), Some(b)) => Some(a.max(b)),
            (a, b) => a.or(b),
        };
        if let Some(v) = stat.min_bytes
            && entry.min_bytes.as_deref().is_none_or(|m| v.as_slice() < m)
        {
            entry.min_bytes = Some(v);
        }
        if let Some(v) = stat.max_bytes
            && entry.max_bytes.as_deref().is_none_or(|m| v.as_slice() > m)
        {
            entry.max_bytes = Some(v);
        }
        entry.doc_count = entry.doc_count.max(stat.doc_count);
    }
}

/// Output of the norms + inverted-index chain.
struct InvertedOutput {
    writer: QsegWriter,
    norms_by_field: BTreeMap<u32, Vec<u8>>,
    bm25_stats: Option<Vec<FieldBm25Stats>>,
    norms_elapsed: Duration,
}

/// Output of the doc-values merge (and, when configured, the star-tree rebuild that follows it
/// because it reads the field infos doc values may promote).
struct DocValuesOutput {
    writer: QsegWriter,
    star_tree_writer: QsegWriter,
    field_infos: Option<FieldInfosProto>,
    min_max: BTreeMap<u32, FieldMinMaxStats>,
    star_tree_elapsed: Duration,
}

/// Output of the BKD merge.
struct BkdOutput {
    writer: QsegWriter,
    min_max: BTreeMap<u32, FieldMinMaxStats>,
}

/// Output of the `_id` index merge.
struct IdsOutput {
    writer: QsegWriter,
}

/// Output of the stored-fields merge.
struct StoredOutput {
    writer: QsegWriter,
    /// Codec of the written section, `None` when no section was produced.
    produced: Option<StoredCompressionCodec>,
}

#[allow(clippy::too_many_arguments)]
fn compact_segments_with_remaps(
    inputs: &[MergeSegmentInput],
    output_ulid: SegmentUlid,
    options: &CompactionOptions,
    input_doc_count: u64,
    live_doc_count: u32,
    per_seg_remaps: Vec<Vec<u32>>,
    merged_block_join: Option<Vec<Vec<u32>>>,
    sort_spec: Option<&IndexSortSpec>,
) -> QuorixResult<CompactionResult> {
    let started = Instant::now();
    let input_doc_count_u32 = u32::try_from(input_doc_count).unwrap_or(u32::MAX);
    let reclaimed_deletes = input_doc_count.saturating_sub(u64::from(live_doc_count)) as u32;
    let mappings: Vec<(SegmentUlid, Vec<u32>)> = inputs
        .iter()
        .zip(per_seg_remaps.iter())
        .map(|(inp, map)| (inp.qseg.segment_ulid(), map.clone()))
        .collect();

    let remap = DocIdRemap::new(output_ulid, live_doc_count, mappings)?;
    if live_doc_count == 0 {
        return Ok(CompactionResult::AllDeleted {
            output_ulid,
            remap,
            input_doc_count: input_doc_count_u32,
            reclaimed_deletes,
        });
    }

    let mut qseg_writer = QsegWriter::new(output_ulid, live_doc_count)?;
    if let Some(spec) = sort_spec
        && !spec.is_empty()
    {
        qseg_writer.set_codec_flags(CODEC_FLAG_SORTED);
        qseg_writer.set_index_sort_spec(spec.to_proto());
    }

    // Section 0: FIELD_INFOS (merged now, written after DOC_VALUES in case multi_valued promotes).
    let mut merged_field_infos = merge_field_infos(inputs)?;
    let dropped_hidden_fields =
        drop_incomplete_hidden_fields(inputs, &per_seg_remaps, &mut merged_field_infos)?;

    let parallelism = options.merge_parallelism.max(1);
    let budget = Arc::new(ThreadBudget::from_parallelism(parallelism));
    let per_seg_remaps = per_seg_remaps.as_slice();
    let sections_started = Instant::now();

    // The sections only read the inputs and the remaps, and each fills a private writer, so
    // they can run concurrently. Their payloads are appended to `qseg_writer` below in the
    // fixed section order, which keeps the produced file independent of scheduling.
    let failed = AtomicBool::new(false);
    let mut inverted_slot: Option<QuorixResult<(InvertedOutput, Duration)>> = None;
    let mut doc_values_slot: Option<QuorixResult<(DocValuesOutput, Duration)>> = None;
    let mut bkd_slot: Option<QuorixResult<(BkdOutput, Duration)>> = None;
    let mut stored_slot: Option<QuorixResult<(StoredOutput, Duration)>> = None;
    let mut ids_slot: Option<QuorixResult<(IdsOutput, Duration)>> = None;
    {
        let (failed, budget_ref, field_infos) = (&failed, &*budget, &merged_field_infos);
        let dropped_hidden_ref = &dropped_hidden_fields;
        let legacy_shape_fields = collect_legacy_shape_fields(inputs)?;
        let jobs: Vec<Box<dyn FnOnce() + Send + '_>> = vec![
            Box::new(|| {
                run_section(failed, &mut stored_slot, || {
                    options.check_cancelled()?;
                    let mut writer = QsegWriter::new(output_ulid, live_doc_count)?;
                    let produced = merge_stored_fields_section(
                        inputs,
                        per_seg_remaps,
                        live_doc_count,
                        options,
                        &budget,
                        &mut writer,
                    )?;
                    Ok(StoredOutput { writer, produced })
                });
            }),
            Box::new(|| {
                run_section(failed, &mut inverted_slot, || {
                    options.check_cancelled()?;
                    let mut writer = QsegWriter::new(output_ulid, live_doc_count)?;
                    let norms_started = Instant::now();
                    let norms_by_field = merge_norms_section(
                        inputs,
                        per_seg_remaps,
                        live_doc_count,
                        dropped_hidden_ref,
                        &mut writer,
                    )?;
                    let norms_elapsed = norms_started.elapsed();
                    let bm25_stats = merge_inverted_sections(
                        inputs,
                        per_seg_remaps,
                        live_doc_count,
                        &norms_by_field,
                        dropped_hidden_ref,
                        options,
                        &mut writer,
                    )?;
                    Ok(InvertedOutput {
                        writer,
                        norms_by_field,
                        bm25_stats,
                        norms_elapsed,
                    })
                });
            }),
            Box::new(|| {
                run_section(failed, &mut doc_values_slot, || {
                    options.check_cancelled()?;
                    let mut field_infos = field_infos.clone();
                    let mut min_max = BTreeMap::new();
                    let mut writer = QsegWriter::new(output_ulid, live_doc_count)?;
                    merge_doc_values_section(
                        inputs,
                        per_seg_remaps,
                        live_doc_count,
                        &legacy_shape_fields,
                        field_infos.as_mut(),
                        &mut min_max,
                        options,
                        &mut writer,
                    )?;
                    let mut star_tree_writer = QsegWriter::new(output_ulid, live_doc_count)?;
                    let star_tree_started = Instant::now();
                    if let Some(st_config) = options.star_tree_config.as_ref() {
                        merge_star_tree_section(
                            inputs,
                            field_infos.as_ref(),
                            st_config,
                            &mut star_tree_writer,
                        )?;
                    }
                    Ok(DocValuesOutput {
                        writer,
                        star_tree_writer,
                        field_infos,
                        min_max,
                        star_tree_elapsed: star_tree_started.elapsed(),
                    })
                });
            }),
            Box::new(|| {
                run_section(failed, &mut ids_slot, || {
                    options.check_cancelled()?;
                    let mut writer = QsegWriter::new(output_ulid, live_doc_count)?;
                    merge_id_primary_index(inputs, per_seg_remaps, options, &mut writer)?;
                    Ok(IdsOutput { writer })
                });
            }),
            Box::new(|| {
                run_section(failed, &mut bkd_slot, || {
                    options.check_cancelled()?;
                    let mut min_max = BTreeMap::new();
                    let mut writer = QsegWriter::new(output_ulid, live_doc_count)?;
                    merge_bkd_section(
                        inputs,
                        per_seg_remaps,
                        live_doc_count,
                        budget_ref,
                        &mut min_max,
                        options,
                        &mut writer,
                    )?;
                    Ok(BkdOutput { writer, min_max })
                });
            }),
        ];
        run_section_jobs(budget_ref, jobs);
    }
    let sections_wall = sections_started.elapsed();
    options.check_cancelled()?;

    // Report the first failure in section order, whatever order the sections ran in. A slot is
    // empty only when a failure elsewhere stopped its section from starting.
    let first_error = [
        take_section_error(&mut inverted_slot),
        take_section_error(&mut doc_values_slot),
        take_section_error(&mut bkd_slot),
        take_section_error(&mut stored_slot),
        take_section_error(&mut ids_slot),
    ]
    .into_iter()
    .flatten()
    .next();
    if let Some(err) = first_error {
        return Err(err);
    }
    let (inverted, inverted_elapsed) = inverted_slot
        .and_then(Result::ok)
        .expect("inverted section completed");
    let (doc_values, doc_values_elapsed) = doc_values_slot
        .and_then(Result::ok)
        .expect("doc values section completed");
    let (bkd, bkd_elapsed) = bkd_slot
        .and_then(Result::ok)
        .expect("bkd section completed");
    let (stored, stored_elapsed) = stored_slot
        .and_then(Result::ok)
        .expect("stored fields section completed");
    let (ids, ids_elapsed) = ids_slot
        .and_then(Result::ok)
        .expect("id index section completed");

    let InvertedOutput {
        writer: inverted_writer,
        norms_by_field: merged_norms_by_field,
        bm25_stats: term_dict_bm25_stats,
        norms_elapsed,
    } = inverted;
    let DocValuesOutput {
        writer: doc_values_writer,
        star_tree_writer,
        field_infos: merged_field_infos,
        min_max: mut merged_min_max,
        star_tree_elapsed,
    } = doc_values;
    merge_min_max_stats(&mut merged_min_max, bkd.min_max);

    // Sections 8, 1, 2, 3: NORMS, TERM_DICT_FST, POSTINGS, POSITIONS_OFFSETS.
    qseg_writer.append_sections_from(inverted_writer)?;
    // Section 4: DOC_VALUES (all 6 ColumnKinds, single & multi-valued).
    qseg_writer.append_sections_from(doc_values_writer)?;
    // Section 5: BKD_POINTS (1D I64, U64, F64, DateMillis).
    qseg_writer.append_sections_from(bkd.writer)?;
    // Section 7: STORED_FIELDS (handles both QSTF and QSRC, emits canonical QSTF).
    qseg_writer.append_sections_from(stored.writer)?;
    if let Some(codec) = stored.produced {
        qseg_writer.set_codec_flags(codec.qseg_codec_flag());
    }

    // Section 9: BLOCK_JOIN_META (preserves contiguous blocks & multi-level nested bitsets).
    let block_join_started = Instant::now();
    if let Some(levels) = merged_block_join {
        let mut root_bits = FixedBitset::new_empty(live_doc_count);
        for &p in &levels[0] {
            root_bits.set(p);
        }
        let mut bj_writer = BlockJoinWriter::from_root_bitset(root_bits)?;
        for nested_parents in levels.iter().skip(1) {
            bj_writer.add_nested_level(nested_parents)?;
        }
        if let Some(spec) = sort_spec
            && !spec.is_empty()
        {
            bj_writer.set_index_sort_spec(spec.clone())?;
        }
        bj_writer.write_to_qseg(&mut qseg_writer)?;
    }
    let block_join_elapsed = block_join_started.elapsed();

    // Section 10: ID_PRIMARY_INDEX (fresh Split-Block Bloom + sorted table).
    let IdsOutput { writer: ids_writer } = ids;
    qseg_writer.append_sections_from(ids_writer)?;
    // Section 11: STAR_TREE (rebuilt over live documents when configured).
    qseg_writer.append_sections_from(star_tree_writer)?;

    // Emit finalized Section 0 (FIELD_INFOS) after all promotions.
    if let Some(infos) = merged_field_infos.as_ref() {
        qseg_writer.add_field_infos(infos)?;
    }

    // Footer BM25 stats: prefer exact stats from TERM_DICT_FST, otherwise recompute from norms/inputs.
    let bm25_stats = if let Some(stats) = term_dict_bm25_stats {
        stats
    } else {
        compute_fallback_bm25_stats(inputs, &merged_norms_by_field, reclaimed_deletes == 0)
    };
    qseg_writer.set_field_stats(bm25_stats);

    // Footer min/max stats: exact live values from DV/BKD, falling back to input footer stats.
    if merged_min_max.is_empty() {
        let fallback_mm = merge_fallback_min_max(inputs);
        qseg_writer.set_min_max_stats(fallback_mm);
    } else {
        qseg_writer.set_min_max_stats(merged_min_max.into_values().collect());
    }

    let timings = MergeSectionTimings {
        parallelism,
        norms: norms_elapsed,
        inverted: inverted_elapsed.saturating_sub(norms_elapsed),
        doc_values: doc_values_elapsed.saturating_sub(star_tree_elapsed),
        bkd: bkd_elapsed,
        stored_fields: stored_elapsed,
        block_join: block_join_elapsed,
        id_index: ids_elapsed,
        star_tree: star_tree_elapsed,
        sections_wall,
        total: started.elapsed(),
    };
    if debug_logging_enabled() {
        eprintln!(
            "level=DEBUG component=merge event=section_timings segment={output_ulid} \
             live_docs={live_doc_count} {timings}"
        );
    }

    Ok(CompactionResult::Merged {
        writer: qseg_writer,
        remap,
        input_doc_count: input_doc_count_u32,
        live_doc_count,
        reclaimed_deletes,
        timings: Box::new(timings),
    })
}

/// Drops hidden text subfields (`._index_phrase`, `._index_prefix`) when any input segment
/// with live documents contains the parent field but lacks the hidden subfield. Without this,
/// merging a 1.0.0 segment with a newer segment would hide old documents from phrase queries.
fn drop_incomplete_hidden_fields(
    inputs: &[MergeSegmentInput],
    per_seg_remaps: &[Vec<u32>],
    merged_field_infos: &mut Option<FieldInfosProto>,
) -> QuorixResult<BTreeSet<u32>> {
    let mut dropped = BTreeSet::new();
    let Some(proto) = merged_field_infos.as_mut() else {
        return Ok(dropped);
    };
    let hidden: Vec<(u32, String, String)> = proto
        .fields
        .iter()
        .filter_map(|f| {
            let parent = f
                .name
                .strip_suffix(crate::mapping::FAST_PHRASE_SUFFIX)
                .or_else(|| f.name.strip_suffix(crate::mapping::INDEX_PREFIX_SUFFIX))?;
            Some((f.field_id, f.name.clone(), parent.to_owned()))
        })
        .collect();
    if hidden.is_empty() {
        return Ok(dropped);
    }

    let input_names: Vec<Option<BTreeSet<String>>> = inputs
        .iter()
        .enumerate()
        .map(|(idx, input)| {
            let has_live = per_seg_remaps
                .get(idx)
                .is_some_and(|r| r.iter().any(|&d| d != DELETED_DOC_ID));
            if !has_live {
                return Ok(None);
            }
            let names = input
                .qseg
                .read_field_infos()?
                .map(|p| p.fields.into_iter().map(|f| f.name).collect());
            Ok(names)
        })
        .collect::<QuorixResult<_>>()?;

    for (fid, hidden_name, parent_name) in hidden {
        let incomplete = input_names.iter().any(|opt| {
            opt.as_ref()
                .is_some_and(|names| names.contains(&parent_name) && !names.contains(&hidden_name))
        });
        if incomplete {
            dropped.insert(fid);
        }
    }
    if !dropped.is_empty() {
        proto.fields.retain(|f| !dropped.contains(&f.field_id));
    }
    Ok(dropped)
}

fn merge_field_infos(inputs: &[MergeSegmentInput]) -> QuorixResult<Option<FieldInfosProto>> {
    let mut any_present = false;
    let mut max_schema_version = 0u32;
    let mut fields: BTreeMap<u32, FieldInfoEntry> = BTreeMap::new();

    for input in inputs {
        let Some(proto) = input.qseg.read_field_infos()? else {
            continue;
        };
        any_present = true;
        max_schema_version = max_schema_version.max(proto.schema_version);
        for entry in proto.fields {
            if let Some(existing) = fields.get_mut(&entry.field_id) {
                if existing.name != entry.name || existing.field_type != entry.field_type {
                    return Err(QuorixError::StorageCorruption {
                        reason: format!(
                            "incompatible FIELD_INFOS schema for field_id {}: ({}, {}) vs ({}, {})",
                            entry.field_id,
                            existing.name,
                            existing.field_type,
                            entry.name,
                            entry.field_type
                        ),
                        caused_by: None,
                    });
                }
                if existing.indexed && entry.indexed {
                    existing.has_positions &= entry.has_positions;
                    existing.has_offsets &= entry.has_offsets;
                } else if entry.indexed {
                    existing.has_positions = entry.has_positions;
                    existing.has_offsets = entry.has_offsets;
                }
                existing.multi_valued |= entry.multi_valued;
                existing.indexed |= entry.indexed;
                existing.doc_values |= entry.doc_values;
                existing.stored |= entry.stored;
                existing.norms |= entry.norms;
                if existing.analyzer.is_none() {
                    existing.analyzer = entry.analyzer;
                }
                if existing.similarity.is_none() {
                    existing.similarity = entry.similarity;
                }
            } else {
                fields.insert(entry.field_id, entry);
            }
        }
    }

    if !any_present {
        return Ok(None);
    }

    Ok(Some(FieldInfosProto {
        fields: fields.into_values().collect(),
        schema_version: max_schema_version,
    }))
}

enum CompatNorms<'a> {
    V1(NormsReader<'a>),
    Dwpt {
        reader: DwptNormsSectionReader<'a>,
        raw_bytes: &'a [u8],
    },
}

impl<'a> CompatNorms<'a> {
    fn open(bytes: &'a [u8], expected_doc_count: u32) -> QuorixResult<Self> {
        let v1_err = match NormsReader::open(bytes) {
            Ok(reader) => {
                if reader.doc_count() != expected_doc_count {
                    return Err(QuorixError::StorageCorruption {
                        reason: format!(
                            "NORMS v1 doc_count ({}) does not match segment doc_count ({expected_doc_count})",
                            reader.doc_count()
                        ),
                        caused_by: None,
                    });
                }
                return Ok(Self::V1(reader));
            }
            Err(err) => err,
        };

        match DwptNormsSectionReader::open(bytes) {
            Ok(reader) => {
                if reader.doc_count() != expected_doc_count {
                    return Err(QuorixError::StorageCorruption {
                        reason: format!(
                            "DWPT NORMS doc_count ({}) does not match segment doc_count ({expected_doc_count})",
                            reader.doc_count()
                        ),
                        caused_by: None,
                    });
                }
                Ok(Self::Dwpt {
                    reader,
                    raw_bytes: bytes,
                })
            }
            Err(dwpt_err) => Err(QuorixError::StorageCorruption {
                reason: format!(
                    "failed to decode NORMS section as either NormsReader ({v1_err}) or DWPT NormsSectionReader ({dwpt_err})"
                ),
                caused_by: None,
            }),
        }
    }

    fn field_ids(&self) -> Vec<u32> {
        match self {
            Self::V1(reader) => (0..reader.field_count() as usize)
                .filter_map(|idx| reader.entry_at(idx).map(|e| e.field_id))
                .collect(),
            Self::Dwpt { reader, raw_bytes } => (0..usize::from(reader.field_count()))
                .filter_map(|idx| {
                    let base = DWPT_NORMS_HEADER_LEN + idx * DWPT_NORMS_DIR_ENTRY_LEN;
                    let raw: [u8; 4] = raw_bytes.get(base..base + 4)?.try_into().ok()?;
                    Some(u32::from_le_bytes(raw))
                })
                .collect(),
        }
    }

    fn norms_for_field(&self, field_id: FieldId) -> Option<&'a [u8]> {
        match self {
            Self::V1(reader) => reader.norms_slice(field_id),
            Self::Dwpt { reader, .. } => reader.norms_for_field(field_id),
        }
    }
}

fn merge_norms_section(
    inputs: &[MergeSegmentInput],
    per_seg_remaps: &[Vec<u32>],
    live_doc_count: u32,
    dropped_fields: &BTreeSet<u32>,
    qseg_writer: &mut QsegWriter,
) -> QuorixResult<BTreeMap<u32, Vec<u8>>> {
    let mut raw_payloads: Vec<Option<std::borrow::Cow<'_, [u8]>>> =
        Vec::with_capacity(inputs.len());
    for input in inputs {
        if input.qseg.section_entry(SectionKind::Norms).is_none() {
            raw_payloads.push(None);
            continue;
        }
        let payload = input.qseg.verify_section(SectionKind::Norms)?;
        raw_payloads.push(Some(decode_norms_bytes(payload)?));
    }

    let mut readers: Vec<Option<CompatNorms<'_>>> = Vec::with_capacity(inputs.len());
    let mut any_present = false;
    let mut all_fields = BTreeSet::new();

    for (input, payload_opt) in inputs.iter().zip(raw_payloads.iter()) {
        let Some(payload) = payload_opt.as_deref() else {
            readers.push(None);
            continue;
        };
        let compat = CompatNorms::open(payload, input.qseg.doc_count())?;
        for fid in compat.field_ids() {
            if !dropped_fields.contains(&fid) {
                all_fields.insert(fid);
            }
        }
        readers.push(Some(compat));
        any_present = true;
    }

    if !any_present {
        return Ok(BTreeMap::new());
    }

    let mut norms_writer = NormsWriter::new(live_doc_count)?;
    let mut merged_norms_by_field = BTreeMap::new();

    for field_id in all_fields {
        let mut merged = vec![0u8; live_doc_count as usize];
        for (seg_idx, compat_opt) in readers.iter().enumerate() {
            let Some(compat) = compat_opt else {
                continue;
            };
            let Some(src_norms) = compat.norms_for_field(FieldId::new(field_id)) else {
                continue;
            };
            let remap = &per_seg_remaps[seg_idx];
            for (old_doc, &new_doc) in remap.iter().enumerate() {
                if new_doc != DELETED_DOC_ID {
                    merged[new_doc as usize] = src_norms[old_doc];
                }
            }
        }
        norms_writer.add_field(FieldId::new(field_id), merged.clone())?;
        merged_norms_by_field.insert(field_id, merged);
    }

    norms_writer.finish_into_qseg(qseg_writer)?;
    Ok(merged_norms_by_field)
}

/// Current term of one input in the term merge; `meta` is `None` once the input is exhausted.
#[derive(Default)]
struct TermHead {
    term: Vec<u8>,
    meta: Option<TermMeta>,
}

/// Moves `head` to the next term of `iter`, copying the term into the head's own buffer.
fn advance_term_head(iter: &mut TermDictIter<'_>, head: &mut TermHead) -> QuorixResult<bool> {
    if let Some((term, meta)) = iter.next_ref()? {
        head.term.clear();
        head.term.extend_from_slice(term);
        head.meta = Some(meta);
        Ok(true)
    } else {
        head.meta = None;
        Ok(false)
    }
}

/// Terms merged between two looks at the cancel flag.
const CANCEL_CHECK_TERMS: usize = 256;

fn merge_inverted_sections(
    inputs: &[MergeSegmentInput],
    per_seg_remaps: &[Vec<u32>],
    live_doc_count: u32,
    merged_norms_by_field: &BTreeMap<u32, Vec<u8>>,
    dropped_fields: &BTreeSet<u32>,
    options: &CompactionOptions,
    qseg_writer: &mut QsegWriter,
) -> QuorixResult<Option<Vec<FieldBm25Stats>>> {
    let mut pos_payloads: Vec<Option<std::borrow::Cow<'_, [u8]>>> =
        Vec::with_capacity(inputs.len());
    for input in inputs {
        if input
            .qseg
            .section_entry(SectionKind::PositionsOffsets)
            .is_some()
        {
            let pos_bytes = input.qseg.verify_section(SectionKind::PositionsOffsets)?;
            pos_payloads.push(Some(decode_positions_bytes(pos_bytes)?));
        } else {
            pos_payloads.push(None);
        }
    }

    let mut dict_readers: Vec<Option<TermDictSectionReader<'_>>> = Vec::with_capacity(inputs.len());
    let mut postings_readers: Vec<Option<PostingsSectionReader<'_>>> =
        Vec::with_capacity(inputs.len());
    let mut pos_readers: Vec<Option<PositionsSectionReader<'_>>> = Vec::with_capacity(inputs.len());

    let mut any_term_dict = false;
    let mut any_positions_section = false;
    let mut all_fields = BTreeSet::new();

    for (input, pos_payload_opt) in inputs.iter().zip(pos_payloads.iter()) {
        if input.qseg.section_entry(SectionKind::TermDictFst).is_none() {
            dict_readers.push(None);
            postings_readers.push(None);
            pos_readers.push(None);
            continue;
        }
        any_term_dict = true;
        let dict_bytes = input.qseg.verify_section(SectionKind::TermDictFst)?;
        let dict_reader = TermDictSectionReader::open(dict_bytes)?;
        for entry in dict_reader.directory() {
            if !dropped_fields.contains(&entry.field_id) {
                all_fields.insert(entry.field_id);
            }
        }

        let postings_bytes = input.qseg.verify_section(SectionKind::Postings)?;
        let postings_reader = PostingsSectionReader::new(postings_bytes);

        let pos_reader = if let Some(pos_bytes) = pos_payload_opt.as_deref() {
            any_positions_section = true;
            Some(PositionsSectionReader::open(pos_bytes)?)
        } else {
            None
        };

        dict_readers.push(Some(dict_reader));
        postings_readers.push(Some(postings_reader));
        pos_readers.push(pos_reader);
    }

    if !any_term_dict {
        return Ok(None);
    }

    let mut term_dict_writer = TermDictSectionWriter::with_config(options.term_dict_config)?;
    let mut postings_writer = PostingsSectionWriter::new();
    let mut positions_writer = PositionsSectionWriter::new();

    let mut merged_postings: Vec<PostingInput> = Vec::new();
    let mut occ_scratch: Vec<PositionOccurrence> = Vec::new();
    let mut flat_occs: Vec<PositionOccurrence> = Vec::new();
    let mut doc_occ_spans: Vec<(u32, usize, usize)> = Vec::new();
    let mut popped: Vec<(usize, TermMeta)> = Vec::new();

    // An input without deleted documents maps old doc `d` to `base + d`: no per-posting lookup.
    let rebase: Vec<Option<u32>> = per_seg_remaps
        .iter()
        .map(|remap| {
            let base = *remap.first()?;
            remap
                .iter()
                .enumerate()
                .all(|(old_doc, &new_doc)| {
                    new_doc != DELETED_DOC_ID
                        && u64::from(new_doc) == u64::from(base) + old_doc as u64
                })
                .then_some(base)
        })
        .collect();

    // An index sort interleaves the inputs: postings are then collected out of order.
    let reordered = matches!(
        DocOrder::build(per_seg_remaps, live_doc_count)?,
        DocOrder::Explicit(_)
    );

    // Per-input term heads and the merge heap are reused by every field: the term bytes of a
    // head live in one buffer per input instead of one allocation per advanced term.
    let mut heads: Vec<TermHead> = (0..inputs.len()).map(|_| TermHead::default()).collect();
    let mut heap = KWayHeap::with_capacity(inputs.len());
    let mut current_term: Vec<u8> = Vec::new();
    let head_cmp = |heads: &[TermHead], a: usize, b: usize| heads[a].term.cmp(&heads[b].term);

    let mut terms_since_cancel_check = 0usize;
    for field_id in all_fields {
        options.check_cancelled()?;
        let mut iters: Vec<Option<TermDictIter<'_>>> = Vec::with_capacity(inputs.len());
        heap.clear();

        for (seg_idx, dict_opt) in dict_readers.iter().enumerate() {
            let Some(dict_reader) = dict_opt else {
                iters.push(None);
                continue;
            };
            let Some(field_reader) = dict_reader.field(field_id)? else {
                iters.push(None);
                continue;
            };
            let mut iter = field_reader.iter_all();
            if advance_term_head(&mut iter, &mut heads[seg_idx])? {
                heap.push(seg_idx, &|a, b| head_cmp(&heads, a, b));
                iters.push(Some(iter));
            } else {
                iters.push(None);
            }
        }

        let field_norms: &[u8] = merged_norms_by_field
            .get(&field_id)
            .map_or(&[][..], Vec::as_slice);
        let mut field_docs_seen = FixedBitset::new_empty(live_doc_count);
        // The field's document count is only known after its last term; it is set before finish.
        let mut field_writer = term_dict_writer.begin_field(field_id, 0)?;
        let mut emitted_terms = false;

        while let Some(first) = heap.top() {
            terms_since_cancel_check += 1;
            if terms_since_cancel_check >= CANCEL_CHECK_TERMS {
                terms_since_cancel_check = 0;
                options.check_cancelled()?;
            }
            current_term.clear();
            current_term.extend_from_slice(&heads[first].term);
            popped.clear();

            // Take every input positioned at this term and advance it past the term.
            while let Some(source) = heap.top() {
                if heads[source].term != current_term {
                    break;
                }
                let meta = heads[source].meta.ok_or_else(|| QuorixError::Internal {
                    reason: "term merge heap holds an exhausted input".to_owned(),
                    caused_by: None,
                })?;
                popped.push((source, meta));
                let advanced = match iters[source].as_mut() {
                    Some(iter) => advance_term_head(iter, &mut heads[source])?,
                    None => false,
                };
                if advanced {
                    heap.top_changed(&|a, b| head_cmp(&heads, a, b));
                } else {
                    heap.pop_top(&|a, b| head_cmp(&heads, a, b));
                }
            }

            let has_freqs = popped.iter().any(|(_, m)| m.has_freqs());
            let all_have_positions = popped.iter().all(|(_, m)| m.has_positions());
            let all_have_offsets = popped.iter().all(|(_, m)| m.has_offsets());
            let index_options = if all_have_offsets {
                IndexOptions::Offsets
            } else if all_have_positions {
                IndexOptions::Positions
            } else if has_freqs {
                IndexOptions::Freqs
            } else {
                IndexOptions::Docs
            };

            merged_postings.clear();
            flat_occs.clear();
            doc_occ_spans.clear();

            for &(seg_idx, term_meta) in &popped {
                let postings_reader = postings_readers[seg_idx]
                    .as_ref()
                    .expect("term dict segment has postings section");
                let mut cursor =
                    postings_reader.open_term_cursor(term_meta.to_term_posting_meta())?;
                let mut pos_reader = if term_meta.has_positions() {
                    let section = pos_readers[seg_idx].as_ref().ok_or_else(|| {
                        QuorixError::StorageCorruption {
                            reason: format!(
                                "segment {} term references positions without POSITIONS_OFFSETS section",
                                inputs[seg_idx].qseg.segment_ulid()
                            ),
                            caused_by: None,
                        }
                    })?;
                    Some(section.open_term(&term_meta.to_term_positions_meta())?)
                } else {
                    None
                };

                let remap = &per_seg_remaps[seg_idx];
                let seg_rebase = rebase[seg_idx];
                loop {
                    let old_doc = cursor.next_doc();
                    if old_doc == NO_MORE_DOCS {
                        break;
                    }
                    let freq = cursor.freq();
                    let new_doc = match seg_rebase {
                        Some(base) if (old_doc as usize) < remap.len() => base + old_doc,
                        _ => remap[old_doc as usize],
                    };
                    if new_doc == DELETED_DOC_ID {
                        if let Some(pr) = pos_reader.as_mut() {
                            pr.skip_occurrences(u64::from(freq))?;
                        }
                        continue;
                    }

                    let norm = field_norms.get(new_doc as usize).copied().unwrap_or(0);
                    merged_postings.push(PostingInput::new(new_doc, freq, norm));
                    field_docs_seen.set(new_doc);

                    if let Some(pr) = pos_reader.as_mut() {
                        if index_options.has_positions() {
                            pr.collect_doc_occurrences(freq, &mut occ_scratch)?;
                            let start = flat_occs.len();
                            if index_options == IndexOptions::Offsets {
                                flat_occs.extend_from_slice(&occ_scratch);
                            } else {
                                flat_occs.extend(
                                    occ_scratch
                                        .iter()
                                        .map(|occ| PositionOccurrence::position_only(occ.position)),
                                );
                            }
                            doc_occ_spans.push((new_doc, start, flat_occs.len()));
                        } else {
                            pr.skip_occurrences(u64::from(freq))?;
                        }
                    }
                }
                if let Some(err) = cursor.error() {
                    return Err(err.clone().into());
                }
            }

            if merged_postings.is_empty() {
                continue;
            }

            if reordered {
                merged_postings.sort_unstable_by_key(|posting| posting.doc_id);
                doc_occ_spans.sort_unstable_by_key(|&(doc_id, _, _)| doc_id);
            }

            let posting_meta = postings_writer.write_term_auto(
                &merged_postings,
                has_freqs,
                live_doc_count,
                options.dense_bitset_config,
            )?;
            let mut merged_meta = TermMeta::from(&posting_meta);

            if index_options.has_positions() {
                let pos_meta = positions_writer.write_term(
                    index_options,
                    doc_occ_spans
                        .iter()
                        .map(|&(doc_id, start, end)| (doc_id, &flat_occs[start..end])),
                )?;
                merged_meta = merged_meta.with_positions_meta(&pos_meta)?;
            }

            field_writer.add_term(&current_term, merged_meta)?;
            emitted_terms = true;
        }

        field_writer.set_doc_count(if emitted_terms {
            u64::from(field_docs_seen.count_ones())
        } else {
            0
        });
        field_writer.finish()?;
    }

    let term_dict_summary = term_dict_writer.finish_into_qseg(qseg_writer)?;
    qseg_writer.add_section(SectionKind::Postings, postings_writer.finish())?;
    if any_positions_section || !positions_writer.is_empty() {
        positions_writer.finish_into_qseg(qseg_writer)?;
    }

    Ok(Some(term_dict_summary.field_bm25_stats()))
}

#[derive(Clone, Copy)]
struct DvFieldMergePlan {
    column_kind: ColumnKind,
    multi_valued: bool,
}

fn collect_legacy_shape_fields(
    inputs: &[MergeSegmentInput],
) -> QuorixResult<std::collections::BTreeSet<u32>> {
    let mut fields = std::collections::BTreeSet::new();
    for input in inputs {
        if input.qseg.section_entry(SectionKind::BkdPoints).is_none() {
            continue;
        }
        let payload = input.qseg.verify_section(SectionKind::BkdPoints)?;
        let reader = BkdSectionReader::open(payload)?;
        for entry in reader.field_entries() {
            if matches!(
                BkdNdKeyKind::try_from_u8(entry.key_kind),
                Ok(BkdNdKeyKind::GeoShape | BkdNdKeyKind::XyShape)
            ) {
                fields.insert(entry.field_id);
            }
        }
    }
    Ok(fields)
}

#[allow(clippy::too_many_arguments)]
fn merge_doc_values_section(
    inputs: &[MergeSegmentInput],
    per_seg_remaps: &[Vec<u32>],
    live_doc_count: u32,
    skip_fields: &std::collections::BTreeSet<u32>,
    mut merged_field_infos: Option<&mut FieldInfosProto>,
    merged_min_max: &mut BTreeMap<u32, FieldMinMaxStats>,
    options: &CompactionOptions,
    qseg_writer: &mut QsegWriter,
) -> QuorixResult<()> {
    let mut dv_payloads: Vec<Option<std::borrow::Cow<'_, [u8]>>> = Vec::with_capacity(inputs.len());
    for input in inputs {
        if input.qseg.section_entry(SectionKind::DocValues).is_none() {
            dv_payloads.push(None);
            continue;
        }
        let payload = input.qseg.verify_section(SectionKind::DocValues)?;
        dv_payloads.push(Some(decode_doc_values_bytes(payload)?));
    }

    let mut readers: Vec<Option<DocValuesSectionReader<'_>>> = Vec::with_capacity(inputs.len());
    let mut plans: BTreeMap<u32, DvFieldMergePlan> = BTreeMap::new();

    for (input, payload_opt) in inputs.iter().zip(dv_payloads.iter()) {
        let Some(payload) = payload_opt.as_deref() else {
            readers.push(None);
            continue;
        };
        let reader = DocValuesSectionReader::open(payload)?;
        if reader.doc_count() != input.qseg.doc_count() {
            return Err(QuorixError::StorageCorruption {
                reason: format!(
                    "DOC_VALUES doc_count ({}) does not match segment doc_count ({})",
                    reader.doc_count(),
                    input.qseg.doc_count()
                ),
                caused_by: None,
            });
        }
        for entry in reader.directory() {
            // Internal shape text columns from 1.0.0 segments are dropped once converted to
            // 28-byte BKD triangles during merge.
            if skip_fields.contains(&entry.field_id) {
                continue;
            }
            let kind = entry.kind()?;
            let multi = entry.is_multi_valued();
            if let Some(plan) = plans.get_mut(&entry.field_id) {
                if plan.column_kind != kind {
                    return Err(QuorixError::StorageCorruption {
                        reason: format!(
                            "incompatible DOC_VALUES ColumnKind for field_id {}: {} vs {kind}",
                            entry.field_id, plan.column_kind
                        ),
                        caused_by: None,
                    });
                }
                plan.multi_valued |= multi;
            } else {
                plans.insert(
                    entry.field_id,
                    DvFieldMergePlan {
                        column_kind: kind,
                        multi_valued: multi,
                    },
                );
            }
        }
        readers.push(Some(reader));
    }

    if plans.is_empty() {
        return Ok(());
    }

    let mut dv_writer = DocValuesSectionWriter::new(live_doc_count)?;
    let order = DocOrder::build(per_seg_remaps, live_doc_count)?;
    let column_inputs = ColumnInputs {
        readers: &readers,
        remaps: per_seg_remaps,
        order: &order,
    };

    for (field_id_raw, plan) in plans {
        options.check_cancelled()?;
        let field_id = FieldId::new(field_id_raw);
        if let Some(infos) = merged_field_infos.as_deref_mut()
            && let Some(info) = infos.fields.iter_mut().find(|f| f.field_id == field_id_raw)
        {
            info.doc_values = true;
            info.multi_valued |= plan.multi_valued;
        }

        let multi = plan.multi_valued;
        match plan.column_kind {
            ColumnKind::NumericI64 | ColumnKind::DateMillis => {
                let out = merge_numeric_column::<i64>(&dv_writer, &column_inputs, field_id, multi)?;
                dv_writer.add_streamed_column(field_id, plan.column_kind, multi, out.stream)?;
                if out.doc_count > 0 {
                    record_i64_min_max(
                        merged_min_max,
                        field_id_raw,
                        out.range.map(|r| r.0),
                        out.range.map(|r| r.1),
                        out.doc_count,
                    );
                }
            }
            ColumnKind::NumericU64 => {
                let out = merge_numeric_column::<u64>(&dv_writer, &column_inputs, field_id, multi)?;
                dv_writer.add_streamed_column(field_id, plan.column_kind, multi, out.stream)?;
                if out.doc_count > 0 {
                    record_u64_min_max(
                        merged_min_max,
                        field_id_raw,
                        out.range.map(|r| r.0),
                        out.range.map(|r| r.1),
                        out.doc_count,
                    );
                }
            }
            ColumnKind::NumericF64 => {
                let out = merge_numeric_column::<f64>(&dv_writer, &column_inputs, field_id, multi)?;
                dv_writer.add_streamed_column(field_id, plan.column_kind, multi, out.stream)?;
                if out.doc_count > 0 {
                    record_f64_min_max(
                        merged_min_max,
                        field_id_raw,
                        out.range.map(|r| r.0),
                        out.range.map(|r| r.1),
                        out.doc_count,
                    );
                }
            }
            ColumnKind::Boolean => {
                let out =
                    merge_numeric_column::<bool>(&dv_writer, &column_inputs, field_id, multi)?;
                dv_writer.add_streamed_column(field_id, plan.column_kind, multi, out.stream)?;
            }
            ColumnKind::SortedKeyword => {
                let out = merge_keyword_column(&mut dv_writer, &column_inputs, field_id, multi)?;
                if out.doc_count > 0 {
                    let (min_b, max_b) = out.range.unzip();
                    record_bytes_min_max(merged_min_max, field_id_raw, min_b, max_b, out.doc_count);
                }
            }
        }
    }

    dv_writer.write_to_qseg(qseg_writer)?;
    Ok(())
}

/// One BKD field merged over every input: the rebuilt builder plus the live key range.
struct MergedBkdField {
    field_id: u32,
    key_kind: BkdKeyKind,
    builder: BkdFieldBuilder,
    key_range: Option<([u8; BKD_KEY_BYTES_1D], [u8; BKD_KEY_BYTES_1D])>,
    live_doc_count: u64,
}

fn merge_bkd_section(
    inputs: &[MergeSegmentInput],
    per_seg_remaps: &[Vec<u32>],
    live_doc_count: u32,
    budget: &ThreadBudget,
    merged_min_max: &mut BTreeMap<u32, FieldMinMaxStats>,
    options: &CompactionOptions,
    qseg_writer: &mut QsegWriter,
) -> QuorixResult<()> {
    let mut section_bytes_per_seg: Vec<Option<&[u8]>> = Vec::with_capacity(inputs.len());
    let mut readers: Vec<Option<BkdSectionReader<'_>>> = Vec::with_capacity(inputs.len());
    let mut field_kinds: BTreeMap<u32, BkdKeyKind> = BTreeMap::new();
    let mut nd_kinds: BTreeMap<u32, u8> = BTreeMap::new();

    for input in inputs {
        if input.qseg.section_entry(SectionKind::BkdPoints).is_none() {
            section_bytes_per_seg.push(None);
            readers.push(None);
            continue;
        }
        let payload = input.qseg.verify_section(SectionKind::BkdPoints)?;
        let reader = BkdSectionReader::open(payload)?;
        for entry in reader.field_entries() {
            if let Ok(nd_kind) = BkdNdKeyKind::try_from_u8(entry.key_kind) {
                // Always emit the 28-byte triangle marker when merging 1.0.0 shape fields
                // (old+new and old+old).
                let target_kind = match nd_kind {
                    BkdNdKeyKind::GeoShape => BkdNdKeyKind::GeoShapeTri.as_u8(),
                    BkdNdKeyKind::XyShape => BkdNdKeyKind::XyShapeTri.as_u8(),
                    other => other.as_u8(),
                };
                let existing = nd_kinds.entry(entry.field_id).or_insert(target_kind);
                if *existing != target_kind {
                    return Err(QuorixError::StorageCorruption {
                        reason: format!(
                            "incompatible BKD key_kind for field_id {}: {} vs {}",
                            entry.field_id, *existing, target_kind
                        ),
                        caused_by: None,
                    });
                }
                continue;
            }
            let kind = entry.key_kind()?;
            if let Some(&existing_kind) = field_kinds.get(&entry.field_id) {
                if existing_kind != kind {
                    return Err(QuorixError::StorageCorruption {
                        reason: format!(
                            "incompatible BKD key_kind for field_id {}: {existing_kind} vs {kind}",
                            entry.field_id
                        ),
                        caused_by: None,
                    });
                }
            } else {
                field_kinds.insert(entry.field_id, kind);
            }
        }
        section_bytes_per_seg.push(Some(payload));
        readers.push(Some(reader));
    }

    if field_kinds.is_empty() && nd_kinds.is_empty() {
        return Ok(());
    }

    // Fields are independent: merge them concurrently, then register them in field-id order.
    let fields: Vec<(u32, BkdKeyKind)> = field_kinds.into_iter().collect();
    let merged_fields = budget.map_ordered(&fields, |&(field_id, key_kind)| {
        options.check_cancelled()?;
        merge_bkd_field(
            field_id,
            key_kind,
            &readers,
            &section_bytes_per_seg,
            per_seg_remaps,
            live_doc_count,
        )
    })?;

    let mut bkd_writer = BkdSectionWriter::new();
    for field in merged_fields {
        if let Some((lo, hi)) = field.key_range {
            let doc_cnt = field.live_doc_count;
            let field_id_raw = field.field_id;
            match field.key_kind {
                BkdKeyKind::I64 => record_i64_min_max(
                    merged_min_max,
                    field_id_raw,
                    Some(decode_i64_key(lo)),
                    Some(decode_i64_key(hi)),
                    doc_cnt,
                ),
                BkdKeyKind::DateMillis => record_i64_min_max(
                    merged_min_max,
                    field_id_raw,
                    Some(decode_date_millis_key(lo)),
                    Some(decode_date_millis_key(hi)),
                    doc_cnt,
                ),
                BkdKeyKind::U64 => record_u64_min_max(
                    merged_min_max,
                    field_id_raw,
                    Some(decode_u64_key(lo)),
                    Some(decode_u64_key(hi)),
                    doc_cnt,
                ),
                BkdKeyKind::F64 => record_f64_min_max(
                    merged_min_max,
                    field_id_raw,
                    Some(decode_f64_key(lo)),
                    Some(decode_f64_key(hi)),
                    doc_cnt,
                ),
            }
        }
        bkd_writer.add_field_builder(field.builder)?;
    }
    for (&field_id, &kind) in &nd_kinds {
        let builder = merge_bkd_nd_field(field_id, kind, inputs, &readers, per_seg_remaps)?;
        if !builder.is_empty() {
            bkd_writer.add_nd_field_builder(builder)?;
        }
    }

    let bkd_payload = bkd_writer.finish()?;
    qseg_writer.add_section(SectionKind::BkdPoints, bkd_payload)?;
    Ok(())
}

/// Merges every live point of a multi-dimensional field (`geo_point`, `geo_shape`, `ip`, ...).
/// Legacy 1.0.0 `GeoShape`/`XyShape` segments are converted once from their internal doc-values
/// text column into 28-byte `GeoShapeTri`/`XyShapeTri` entries.
fn merge_bkd_nd_field(
    field_id_raw: u32,
    kind: u8,
    inputs: &[MergeSegmentInput],
    readers: &[Option<BkdSectionReader<'_>>],
    per_seg_remaps: &[Vec<u32>],
) -> QuorixResult<BkdNdFieldBuilder> {
    let field_id = FieldId::new(field_id_raw);
    let mut builder = BkdNdFieldBuilder::new(field_id, BkdNdKeyKind::try_from_u8(kind)?)?;
    let mut refused_shape_docs = 0u64;
    for (seg_idx, reader) in readers.iter().enumerate() {
        let Some(reader) = reader else {
            continue;
        };
        if !reader
            .field_entries()
            .iter()
            .any(|e| e.field_id == field_id_raw)
        {
            continue;
        }
        let Some(nd) = reader.nd_field_unverified(field_id)? else {
            continue;
        };
        let remap = &per_seg_remaps[seg_idx];
        if matches!(
            nd.key_kind(),
            BkdNdKeyKind::GeoShape | BkdNdKeyKind::XyShape
        ) {
            let cartesian = nd.key_kind() == BkdNdKeyKind::XyShape;
            let coder = if cartesian {
                crate::lucene_shape::Coder::XY
            } else {
                crate::lucene_shape::Coder::GEO
            };
            let input = &inputs[seg_idx];
            if input.qseg.section_entry(SectionKind::DocValues).is_none() {
                return Err(QuorixError::StorageCorruption {
                    reason: format!(
                        "legacy shape field_id {field_id_raw} cannot be converted: DOC_VALUES section missing"
                    ),
                    caused_by: None,
                });
            }
            let dv_raw = input.qseg.verify_section(SectionKind::DocValues)?;
            let dv_bytes = decode_doc_values_bytes(dv_raw)?;
            let dv_reader = DocValuesSectionReader::open(&dv_bytes)?;
            let Some(entry) = dv_reader
                .directory()
                .iter()
                .find(|e| e.field_id == field_id_raw)
            else {
                return Err(QuorixError::StorageCorruption {
                    reason: format!(
                        "legacy shape field_id {field_id_raw} cannot be converted: keyword column missing from DOC_VALUES"
                    ),
                    caused_by: None,
                });
            };
            if entry.kind()? != ColumnKind::SortedKeyword {
                return Err(QuorixError::StorageCorruption {
                    reason: format!(
                        "legacy shape field_id {field_id_raw} cannot be converted: expected SortedKeyword column, got {:?}",
                        entry.kind()?
                    ),
                    caused_by: None,
                });
            }
            let start = entry.data_offset as usize;
            let end = (entry.data_offset + entry.data_len) as usize;
            let kw = SortedKeywordColumnReader::open_with_codec(
                field_id,
                dv_reader.doc_count(),
                entry.is_multi_valued(),
                entry.block_count,
                entry.data_offset,
                entry.data_len,
                &dv_bytes[start..end],
                Bp128Codec::new(),
            )?;
            let mut ords = Vec::new();
            let mut text = Vec::new();
            for (old_doc, &new_doc) in remap.iter().enumerate() {
                if new_doc == DELETED_DOC_ID {
                    continue;
                }
                ords.clear();
                kw.doc_ordinals(old_doc as u32, &mut ords)?;
                if ords.is_empty() {
                    continue;
                }
                let mut doc_refused = false;
                for &ord in &ords {
                    text.clear();
                    kw.dict().decode_ord_into(ord, &mut text)?;
                    let Ok(s) = std::str::from_utf8(&text) else {
                        doc_refused = true;
                        continue;
                    };
                    let Some(parts) = crate::lucene_shape::parts_of_stored(s, cartesian) else {
                        doc_refused = true;
                        continue;
                    };
                    let Ok(tris) = crate::lucene_shape::triangles_of(&parts, coder) else {
                        doc_refused = true;
                        continue;
                    };
                    for tri in tris {
                        let enc = crate::lucene_shape::encode_triangle(&tri);
                        builder.add_raw_key_28(new_doc, enc)?;
                    }
                }
                if doc_refused {
                    refused_shape_docs += 1;
                }
            }
            continue;
        }
        nd.for_each_point(|old_doc, key| {
            let new_doc = *remap
                .get(old_doc as usize)
                .ok_or_else(|| BkdError::CorruptLeaf {
                    reason: format!("BKD leaf doc_id {old_doc} out of range"),
                })?;
            if new_doc == DELETED_DOC_ID {
                return Ok(());
            }
            if let Ok(key8) = <[u8; 8]>::try_from(key) {
                builder.add_raw_key_8(new_doc, key8)
            } else if let Ok(key16) = <[u8; 16]>::try_from(key) {
                builder.add_raw_key_16(new_doc, key16)
            } else if let Ok(key28) = <[u8; 28]>::try_from(key) {
                builder.add_raw_key_28(new_doc, key28)
            } else {
                Err(BkdError::CorruptLeaf {
                    reason: format!("unexpected ND key width {}", key.len()),
                })
            }
        })?;
    }
    if refused_shape_docs > 0 {
        eprintln!(
            "quorix merge: skipped {refused_shape_docs} legacy shape document(s) on field_id {field_id_raw} whose stored geometry could not be tessellated"
        );
    }
    Ok(builder)
}

/// Live points of one input's BKD field, read leaf by leaf in `(key, new doc)` order.
struct BkdLeafStream<'a> {
    inner_bytes: &'a [u8],
    leaves_bytes: &'a [u8],
    table_base: usize,
    leaf_count: usize,
    next_leaf: usize,
    remap: &'a [u32],
    /// Live points of the current leaf, sorted by `(key, new doc)`.
    points: Vec<(u64, u32)>,
    pos: usize,
}

impl BkdLeafStream<'_> {
    fn head(&self) -> (u64, u32) {
        self.points[self.pos]
    }

    /// Loads the next leaf that holds a live point; `false` once the field is exhausted.
    fn load_next_leaf(&mut self, codec: &Bp128Codec, docs: &mut Vec<u32>) -> QuorixResult<bool> {
        self.points.clear();
        self.pos = 0;
        while self.points.is_empty() && self.next_leaf < self.leaf_count {
            let leaf_idx = self.next_leaf;
            self.next_leaf += 1;
            let start_units =
                read_u32_le(self.inner_bytes, self.table_base + leaf_idx * 4) as usize;
            let leaf_start = start_units * BKD_LEAF_ALIGN;
            let leaf_end = if leaf_idx + 1 < self.leaf_count {
                (read_u32_le(self.inner_bytes, self.table_base + (leaf_idx + 1) * 4) as usize)
                    * BKD_LEAF_ALIGN
            } else {
                self.leaves_bytes.len()
            };
            let leaf_bytes = &self.leaves_bytes[leaf_start..leaf_end];
            let header = BkdLeafHeader::decode_slice(leaf_bytes)?;

            decode_bkd_leaf_docs(codec, header, leaf_bytes, docs)?;
            let cpl = usize::from(header.common_prefix_len);
            let suffix_len = BKD_KEY_BYTES_1D - cpl;
            let doc_end = BKD_LEAF_HEADER_LEN + header.doc_stream_len as usize;
            let prefix_end = doc_end + cpl;
            let prefix = &leaf_bytes[doc_end..prefix_end];
            let suffixes = &leaf_bytes[prefix_end..prefix_end + docs.len() * suffix_len];

            for (i, &old_doc) in docs.iter().enumerate() {
                let new_doc = *self.remap.get(old_doc as usize).ok_or_else(|| {
                    QuorixError::StorageCorruption {
                        reason: format!("BKD leaf doc_id {old_doc} out of range"),
                        caused_by: None,
                    }
                })?;
                if new_doc == DELETED_DOC_ID {
                    continue;
                }
                let mut key = [0u8; BKD_KEY_BYTES_1D];
                key[..cpl].copy_from_slice(prefix);
                if suffix_len > 0 {
                    key[cpl..].copy_from_slice(&suffixes[i * suffix_len..(i + 1) * suffix_len]);
                }
                self.points.push((u64::from_be_bytes(key), new_doc));
            }
            // A leaf stores its points ordered by doc id; the merge needs key order.
            self.points.sort_unstable();
        }
        Ok(!self.points.is_empty())
    }
}

/// Merges every live point of `field_id_raw` from all inputs into one builder.
///
/// The leaves of an input follow each other in key order, so a k-way merge of the per-input
/// leaf streams yields the points already sorted and the builder does not sort again.
fn merge_bkd_field(
    field_id_raw: u32,
    key_kind: BkdKeyKind,
    readers: &[Option<BkdSectionReader<'_>>],
    section_bytes_per_seg: &[Option<&[u8]>],
    per_seg_remaps: &[Vec<u32>],
    live_doc_count: u32,
) -> QuorixResult<MergedBkdField> {
    let codec = Bp128Codec::new();
    let mut docs_buf: Vec<u32> = Vec::new();
    let field_id = FieldId::new(field_id_raw);
    let mut live_doc_seen = FixedBitset::new_empty(live_doc_count);

    let mut streams: Vec<BkdLeafStream<'_>> = Vec::new();
    let mut point_bound = 0usize;
    for (seg_idx, reader_opt) in readers.iter().enumerate() {
        let Some(reader) = reader_opt else {
            continue;
        };
        let Some(entry) = reader
            .field_entries()
            .iter()
            .find(|e| e.field_id == field_id_raw)
            .copied()
        else {
            continue;
        };
        // Validates the inner tree; the section checksum was verified when the section opened.
        let _validated = reader.field_unverified(field_id)?;
        if entry.point_count == 0 {
            continue;
        }
        let section_bytes = section_bytes_per_seg[seg_idx].expect("BKD section bytes present");
        let inner_start = entry.inner_offset as usize;
        let inner_end = inner_start + entry.inner_len as usize;
        let leaves_start = entry.leaves_offset as usize;
        let leaves_end = leaves_start + entry.leaves_len as usize;
        let inner_bytes = &section_bytes[inner_start..inner_end];
        let leaves_bytes = &section_bytes[leaves_start..leaves_end];
        let leaf_count = u32::from_le_bytes([
            inner_bytes[0],
            inner_bytes[1],
            inner_bytes[2],
            inner_bytes[3],
        ]) as usize;
        point_bound = point_bound.saturating_add(entry.point_count as usize);
        streams.push(BkdLeafStream {
            inner_bytes,
            leaves_bytes,
            table_base: BKD_INNER_HEADER_LEN + (leaf_count - 1) * BKD_INNER_NODE_LEN,
            leaf_count,
            next_leaf: 0,
            remap: &per_seg_remaps[seg_idx],
            points: Vec::new(),
            pos: 0,
        });
    }

    let stream_cmp = |streams: &[BkdLeafStream<'_>], a: usize, b: usize| {
        streams[a].head().cmp(&streams[b].head())
    };
    let mut heap = KWayHeap::with_capacity(streams.len());
    for source in 0..streams.len() {
        if streams[source].load_next_leaf(&codec, &mut docs_buf)? {
            heap.push(source, &|a, b| stream_cmp(&streams, a, b));
        }
    }

    let mut merged: Vec<(u64, u32)> = Vec::with_capacity(point_bound);
    let mut sorted = true;
    while let Some(source) = heap.top() {
        let point = streams[source].head();
        if merged.last().is_some_and(|&prev| prev > point) {
            sorted = false;
        }
        merged.push(point);
        live_doc_seen.set(point.1);
        let stream = &mut streams[source];
        stream.pos += 1;
        if stream.pos < stream.points.len() || stream.load_next_leaf(&codec, &mut docs_buf)? {
            heap.top_changed(&|a, b| stream_cmp(&streams, a, b));
        } else {
            heap.pop_top(&|a, b| stream_cmp(&streams, a, b));
        }
    }
    drop(streams);

    let key_range = if sorted {
        merged
            .first()
            .zip(merged.last())
            .map(|(lo, hi)| (lo.0, hi.0))
    } else {
        merged
            .iter()
            .map(|p| p.0)
            .min()
            .zip(merged.iter().map(|p| p.0).max())
    }
    .map(|(lo, hi)| (lo.to_be_bytes(), hi.to_be_bytes()));
    let distinct_docs = live_doc_seen.count_ones();
    let builder =
        BkdFieldBuilder::from_points(field_id, key_kind, merged, sorted, Some(distinct_docs))?;

    Ok(MergedBkdField {
        field_id: field_id_raw,
        key_kind,
        builder,
        key_range,
        live_doc_count: u64::from(distinct_docs),
    })
}

fn decode_bkd_leaf_docs(
    codec: &Bp128Codec,
    header: BkdLeafHeader,
    leaf_bytes: &[u8],
    out_docs: &mut Vec<u32>,
) -> QuorixResult<()> {
    let n = usize::from(header.point_count);
    let doc_end = BKD_LEAF_HEADER_LEN + header.doc_stream_len as usize;
    let doc_stream = leaf_bytes
        .get(BKD_LEAF_HEADER_LEN..doc_end)
        .ok_or_else(|| QuorixError::StorageCorruption {
            reason: "truncated BKD leaf doc_stream".to_owned(),
            caused_by: None,
        })?;
    let num_full = n / BLOCK_LEN;
    let rem = n % BLOCK_LEN;
    if doc_stream.len() < num_full {
        return Err(QuorixError::StorageCorruption {
            reason: "BKD leaf doc_stream shorter than BP128 bit_width bytes".to_owned(),
            caused_by: None,
        });
    }
    let bit_widths = &doc_stream[..num_full];
    let packed = &doc_stream[num_full..];

    out_docs.clear();
    out_docs.reserve(n);

    let mut prev_doc = header.min_doc_id;
    let mut consumed = 0usize;
    if num_full > 0 {
        if num_full <= STACK_BP128_BLOCKS {
            let mut stack_blocks = [[0u32; BLOCK_LEN]; STACK_BP128_BLOCKS];
            consumed = codec.unpack_doc_ids_batch(
                header.min_doc_id,
                bit_widths,
                packed,
                &mut stack_blocks[..num_full],
            )?;
            for block in &stack_blocks[..num_full] {
                out_docs.extend_from_slice(block);
            }
            prev_doc = stack_blocks[num_full - 1][BLOCK_LEN - 1];
        } else {
            let mut heap_blocks = vec![[0u32; BLOCK_LEN]; num_full];
            consumed = codec.unpack_doc_ids_batch(
                header.min_doc_id,
                bit_widths,
                packed,
                &mut heap_blocks,
            )?;
            for block in &heap_blocks {
                out_docs.extend_from_slice(block);
            }
            prev_doc = heap_blocks[num_full - 1][BLOCK_LEN - 1];
        }
    }

    let mut pos = consumed;
    for _ in 0..rem {
        let (delta, used) = decode_varint_u32(&packed[pos..])?;
        pos += used;
        let doc_id = prev_doc
            .checked_add(delta)
            .ok_or_else(|| QuorixError::StorageCorruption {
                reason: "BKD leaf varint doc_id overflow".to_owned(),
                caused_by: None,
            })?;
        out_docs.push(doc_id);
        prev_doc = doc_id;
    }

    if pos != packed.len() || out_docs[0] != header.min_doc_id || prev_doc != header.max_doc_id {
        return Err(QuorixError::StorageCorruption {
            reason: "corrupt BKD leaf doc_stream bounds or trailing bytes".to_owned(),
            caused_by: None,
        });
    }
    Ok(())
}

/// Parsed and validated QSTF section: header, block index and the optional shared dictionary.
struct QstfView<'a> {
    codec: StoredCompressionCodec,
    entries: Vec<BlockIndexEntry>,
    dict_bytes: Option<&'a [u8]>,
}

/// One input segment's stored-fields section, classified by its on-disk layout.
enum StoredSource<'a> {
    /// The segment has no stored-fields section; every live doc gets an absent record.
    Missing,
    /// Canonical `QSTF` section (merged segments).
    Qstf(QstfView<'a>, &'a [u8]),
    /// Block-compressed flush-time `QSFZ` (LZ4) or `QSF2` (Zstd) section.
    Qsfz(&'a [u8]),
    /// Uncompressed flush-time DWPT section.
    DwptRaw(&'a [u8]),
}

fn parse_qstf_section<'a>(
    payload: &'a [u8],
    expected_doc_count: u32,
    max_uncompressed_block_bytes: usize,
) -> QuorixResult<QstfView<'a>> {
    let header_slice =
        payload
            .get(..QSTF_HEADER_LEN)
            .ok_or_else(|| QuorixError::StorageCorruption {
                reason: "truncated QSTF STORED_FIELDS header".to_owned(),
                caused_by: None,
            })?;
    let header = StoredFieldsHeader::decode_slice(header_slice, payload.len() as u64)?;
    if header.doc_count != expected_doc_count {
        return Err(QuorixError::StorageCorruption {
            reason: format!(
                "QSTF STORED_FIELDS doc_count ({}) does not match segment doc_count ({expected_doc_count})",
                header.doc_count
            ),
            caused_by: None,
        });
    }
    let codec = header.compression_codec()?;
    let block_count = header.block_count as usize;
    let index_start = header.block_index_offset as usize;
    let mut entries = Vec::with_capacity(block_count);
    for idx in 0..block_count {
        let start = index_start + idx * BLOCK_INDEX_ENTRY_LEN;
        let arr: &[u8; BLOCK_INDEX_ENTRY_LEN] = payload
            .get(start..start + BLOCK_INDEX_ENTRY_LEN)
            .and_then(|s| s.try_into().ok())
            .ok_or_else(|| QuorixError::StorageCorruption {
                reason: "truncated QSTF block index entry".to_owned(),
                caused_by: None,
            })?;
        entries.push(BlockIndexEntry::decode(arr));
    }
    validate_block_index(
        &header,
        &entries,
        payload.len() as u64,
        max_uncompressed_block_bytes,
    )?;
    let dict_bytes = if codec.has_dictionary() && !entries.is_empty() {
        Some(validate_zstd_dict_blob(
            payload,
            header.data_offset,
            &entries,
        )?)
    } else {
        None
    };
    Ok(QstfView {
        codec,
        entries,
        dict_bytes,
    })
}

/// Estimated live raw bytes of every input's stored-fields section (`0` when it has none).
///
/// Canonical sections count their uncompressed block lengths, other layouts their payload
/// length; the total is scaled by the fraction of live documents.
fn stored_source_weights(sources: &[StoredSource<'_>], per_seg_remaps: &[Vec<u32>]) -> Vec<u64> {
    sources
        .iter()
        .zip(per_seg_remaps)
        .map(|(source, remap)| {
            let raw: u64 = match source {
                StoredSource::Missing => 0,
                StoredSource::Qstf(view, _) => view
                    .entries
                    .iter()
                    .map(|entry| u64::from(entry.uncompressed_len))
                    .sum(),
                StoredSource::Qsfz(payload) | StoredSource::DwptRaw(payload) => {
                    payload.len() as u64
                }
            };
            let live = remap.iter().filter(|&&d| d != DELETED_DOC_ID).count() as u128;
            let docs = remap.len().max(1) as u128;
            (u128::from(raw) * live / docs) as u64
        })
        .collect()
}

/// Returns the dictionary shared by the most live raw bytes among the `ZstdDict` sources when
/// those sources hold at least half of all raw bytes, so the output can copy their compressed
/// blocks. Sources are grouped by byte-identical dictionaries.
fn shared_source_dictionary<'a>(
    sources: &[StoredSource<'a>],
    weights: &[u64],
    total_weight: u64,
) -> Option<&'a [u8]> {
    let mut groups: Vec<(&'a [u8], u128)> = Vec::new();
    for (source, &weight) in sources.iter().zip(weights) {
        let StoredSource::Qstf(view, _) = source else {
            continue;
        };
        let (StoredCompressionCodec::ZstdDict, Some(dict)) = (view.codec, view.dict_bytes) else {
            continue;
        };
        match groups.iter_mut().find(|(known, _)| *known == dict) {
            Some((_, group_weight)) => *group_weight += u128::from(weight),
            None => groups.push((dict, u128::from(weight))),
        }
    }
    let (dict, weight) = groups.into_iter().max_by_key(|&(_, weight)| weight)?;
    (weight > 0 && weight * 2 >= u128::from(total_weight)).then_some(dict)
}

/// Decompresses one `QSTF` block into an owned buffer (checksum verified).
fn decompress_qstf_block_owned(
    view: &QstfView<'_>,
    payload: &[u8],
    block_idx: usize,
    zstd_dec: &mut Option<zstd::bulk::Decompressor<'static>>,
    lz4: &mut Lz4Scratch,
) -> QuorixResult<Vec<u8>> {
    let corrupt = |reason: String| QuorixError::StorageCorruption {
        reason,
        caused_by: None,
    };
    let entry = &view.entries[block_idx];
    let start = entry.block_offset as usize;
    let compressed = &payload[start..start + entry.compressed_len as usize];
    let actual_hash = xxhash_rust::xxh3::xxh3_64(compressed);
    if actual_hash != entry.block_xxh3_64 {
        return Err(corrupt(format!(
            "QSTF block {block_idx} XXH3-64 mismatch: stored {:#018x}, computed {actual_hash:#018x}",
            entry.block_xxh3_64
        )));
    }
    let expected = entry.uncompressed_len as usize;
    let raw = match view.codec {
        StoredCompressionCodec::None => compressed.to_vec(),
        StoredCompressionCodec::Lz4 => lz4
            .decompress(compressed, expected, None)
            .map_err(|err| {
                corrupt(format!(
                    "QSTF block {block_idx} lz4 decompress failed: {err}"
                ))
            })?
            .to_vec(),
        StoredCompressionCodec::Lz4Dict => lz4
            .decompress(compressed, expected, view.dict_bytes)
            .map_err(|err| {
                corrupt(format!(
                    "QSTF block {block_idx} lz4_dict decompress failed: {err}"
                ))
            })?
            .to_vec(),
        StoredCompressionCodec::Zstd => {
            zstd::bulk::decompress(compressed, expected).map_err(|err| {
                corrupt(format!(
                    "QSTF block {block_idx} Zstd decompress failed: {err}"
                ))
            })?
        }
        StoredCompressionCodec::ZstdDict => {
            if zstd_dec.is_none() {
                let dict = view
                    .dict_bytes
                    .ok_or_else(|| corrupt("missing zstd dictionary".to_owned()))?;
                *zstd_dec = Some(zstd::bulk::Decompressor::with_dictionary(dict).map_err(
                    |err| corrupt(format!("failed to load QSTF zstd dictionary: {err}")),
                )?);
            }
            let dec = zstd_dec.as_mut().expect("decompressor created above");
            dec.decompress(compressed, expected).map_err(|err| {
                corrupt(format!(
                    "QSTF block {block_idx} ZstdDict decompress failed: {err}"
                ))
            })?
        }
    };
    if raw.len() != expected {
        return Err(corrupt(format!(
            "QSTF block {block_idx} decompressed length mismatch"
        )));
    }
    Ok(raw)
}

/// Appends dictionary training samples taken from blocks spread evenly over one `QSTF` source,
/// about `share_bytes` of record payload in `ZSTD_DICT_SAMPLE_CHUNK_BYTES` chunks.
fn sample_qstf_source(
    view: &QstfView<'_>,
    payload: &[u8],
    remap: &[u32],
    share_bytes: usize,
    max_samples: usize,
    samples: &mut Vec<Vec<u8>>,
    options: &CompactionOptions,
) -> QuorixResult<()> {
    let live_blocks: Vec<usize> = view
        .entries
        .iter()
        .enumerate()
        .filter(|(_, entry)| {
            let start = entry.first_doc_id as usize;
            remap[start..start + entry.doc_count as usize]
                .iter()
                .any(|&d| d != DELETED_DOC_ID)
        })
        .map(|(idx, _)| idx)
        .collect();
    if live_blocks.is_empty() {
        return Ok(());
    }
    let total_raw: usize = live_blocks
        .iter()
        .map(|&idx| view.entries[idx].uncompressed_len as usize)
        .sum();
    let avg_block = (total_raw / live_blocks.len()).max(1);
    let wanted = (share_bytes / avg_block).clamp(1, live_blocks.len());
    let mut zstd_dec = None;
    let mut lz4 = Lz4Scratch::take();
    for k in 0..wanted {
        if samples.len() >= max_samples {
            break;
        }
        options.check_cancelled()?;
        let block_idx = live_blocks[k * live_blocks.len() / wanted];
        let raw = decompress_qstf_block_owned(view, payload, block_idx, &mut zstd_dec, &mut lz4)?;
        let entry = &view.entries[block_idx];
        let decoded = DecodedBlock::parse_for_codec(&raw, entry.doc_count, block_idx, view.codec)?;
        let (records, _) = decoded.encoded_records(block_idx)?;
        for chunk in records.chunks(ZSTD_DICT_SAMPLE_CHUNK_BYTES) {
            if samples.len() >= max_samples {
                break;
            }
            samples.push(chunk.to_vec());
        }
    }
    Ok(())
}

/// Trains a dictionary on samples spread evenly over the canonical sources (each contributing
/// in proportion to its live raw bytes), or `None` when there is nothing to sample or the
/// trainer rejects the samples.
fn train_merge_dictionary(
    config: &StoredFieldsConfig,
    sources: &[StoredSource<'_>],
    per_seg_remaps: &[Vec<u32>],
    weights: &[u64],
    total_weight: u64,
    options: &CompactionOptions,
) -> QuorixResult<Option<Vec<u8>>> {
    let mut samples: Vec<Vec<u8>> = Vec::new();
    for (idx, source) in sources.iter().enumerate() {
        let StoredSource::Qstf(view, payload) = source else {
            continue;
        };
        if weights[idx] == 0 {
            continue;
        }
        let share = (config.zstd_dict_training_bytes as u128 * u128::from(weights[idx])
            / u128::from(total_weight.max(1))) as usize;
        sample_qstf_source(
            view,
            payload,
            &per_seg_remaps[idx],
            share.max(ZSTD_DICT_SAMPLE_CHUNK_BYTES),
            config.zstd_dict_max_samples,
            &mut samples,
            options,
        )?;
    }
    if samples.is_empty() {
        return Ok(None);
    }
    Ok(zstd::dict::from_samples(&samples, config.zstd_dict_bytes)
        .ok()
        .filter(|dict| !dict.is_empty()))
}

/// Merges Section 7 into `qseg_writer`; returns the codec of the written section, if any.
///
/// Live documents are appended in the order of their new ids. When that is the input order, whole
/// decoded blocks are appended as record
/// runs and blocks whose documents are all deleted are skipped without decompression. A
/// `ZstdDict` output uses the dictionary shared by at least half of the raw bytes when the
/// config allows it (see [`StoredFieldsConfig::zstd_dict_reuse_source`]), otherwise a
/// dictionary trained on samples spread over the sources. Blocks of sources holding the
/// output's dictionary are copied compressed and unchanged (checksum verified, never
/// decompressed) when all their documents are live and they are not undersized; blocks with
/// deleted documents and undersized blocks are decoded and re-encoded with their neighbours. A background-merge config whose live raw
/// bytes are below the dictionary minimum writes plain LZ4 blocks instead. Zstd block
/// compression runs on the helper threads `budget` grants.
fn merge_stored_fields_section(
    inputs: &[MergeSegmentInput],
    per_seg_remaps: &[Vec<u32>],
    live_doc_count: u32,
    options: &CompactionOptions,
    budget: &Arc<ThreadBudget>,
    qseg_writer: &mut QsegWriter,
) -> QuorixResult<Option<StoredCompressionCodec>> {
    let any_present = inputs.iter().any(|input| {
        input
            .qseg
            .section_entry(SectionKind::StoredFields)
            .is_some()
    });
    if !any_present {
        return Ok(None);
    }

    let max_block_bytes = options.stored_fields_config.max_uncompressed_block_bytes;
    let mut sources: Vec<StoredSource<'_>> = Vec::with_capacity(inputs.len());
    for input in inputs {
        if input
            .qseg
            .section_entry(SectionKind::StoredFields)
            .is_none()
        {
            sources.push(StoredSource::Missing);
            continue;
        }
        let payload = input.qseg.verify_section(SectionKind::StoredFields)?;
        if payload.len() < 4 {
            return Err(QuorixError::StorageCorruption {
                reason: format!(
                    "STORED_FIELDS section too short ({} bytes) in segment {}",
                    payload.len(),
                    input.qseg.segment_ulid()
                ),
                caused_by: None,
            });
        }
        let magic: [u8; 4] = payload[0..4].try_into().expect("exact 4-byte magic");
        if magic == QSTF_MAGIC {
            let view = parse_qstf_section(payload, input.qseg.doc_count(), max_block_bytes)?;
            sources.push(StoredSource::Qstf(view, payload));
        } else if magic == DWPT_STORED_FIELDS_LZ4_MAGIC || magic == DWPT_STORED_FIELDS_ZSTD_MAGIC {
            sources.push(StoredSource::Qsfz(payload));
        } else if magic == DWPT_STORED_FIELDS_MAGIC {
            sources.push(StoredSource::DwptRaw(payload));
        } else {
            return Err(QuorixError::StorageCorruption {
                reason: format!(
                    "unrecognized STORED_FIELDS magic {magic:02x?} in segment {}",
                    input.qseg.segment_ulid()
                ),
                caused_by: None,
            });
        }
    }

    let weights = stored_source_weights(&sources, per_seg_remaps);
    let total_weight: u64 = weights.iter().sum();
    let mut config = options.stored_fields_config;
    if config.compression == StoredCompressionCodec::ZstdDict
        && config.zstd_dict_reuse_source
        && total_weight < config.zstd_dict_min_raw_bytes as u64
    {
        config = StoredFieldsConfig::lz4_dict()
            .with_max_uncompressed_block_bytes(config.max_uncompressed_block_bytes);
    }
    let mut writer = StoredFieldsWriter::new(config)?;
    writer.set_thread_budget(Arc::clone(budget));
    let output_dict: Option<std::borrow::Cow<'_, [u8]>> =
        if config.compression == StoredCompressionCodec::ZstdDict {
            let reused = config
                .zstd_dict_reuse_source
                .then(|| shared_source_dictionary(&sources, &weights, total_weight))
                .flatten();
            let dict = match reused {
                Some(dict) => Some(std::borrow::Cow::Borrowed(dict)),
                None if total_weight >= config.zstd_dict_min_raw_bytes as u64 => {
                    train_merge_dictionary(
                        &config,
                        &sources,
                        per_seg_remaps,
                        &weights,
                        total_weight,
                        options,
                    )?
                    .map(std::borrow::Cow::Owned)
                }
                None => None,
            };
            if let Some(dict) = &dict {
                writer.adopt_zstd_dictionary(dict)?;
            }
            dict
        } else {
            None
        };

    if let DocOrder::Explicit(order) = DocOrder::build(per_seg_remaps, live_doc_count)? {
        append_docs_in_order(
            &order,
            inputs,
            &sources,
            per_seg_remaps,
            options,
            &mut writer,
        )?;
        writer.finish_into_qseg(qseg_writer)?;
        return Ok(Some(config.compression));
    }

    for (seg_idx, (input, source)) in inputs.iter().zip(sources.iter()).enumerate() {
        options.check_cancelled()?;
        let remap = &per_seg_remaps[seg_idx];
        let seg_doc_count = input.qseg.doc_count();
        match source {
            StoredSource::Missing => {
                for &new_doc in remap {
                    if new_doc != DELETED_DOC_ID {
                        let _ = writer.append_missing()?;
                    }
                }
            }
            StoredSource::Qstf(view, payload) => {
                let copy_blocks = view.codec == StoredCompressionCodec::ZstdDict
                    && output_dict
                        .as_deref()
                        .is_some_and(|dict| view.dict_bytes == Some(dict));
                append_qstf_live_docs(view, payload, remap, copy_blocks, options, &mut writer)?;
            }
            StoredSource::Qsfz(payload) => {
                append_qsfz_live_docs(
                    payload,
                    seg_doc_count,
                    remap,
                    input.qseg.segment_ulid(),
                    &mut writer,
                )?;
            }
            StoredSource::DwptRaw(payload) => {
                append_dwpt_live_docs(
                    payload,
                    seg_doc_count,
                    remap,
                    input.qseg.segment_ulid(),
                    &mut writer,
                )?;
            }
        }
    }

    writer.finish_into_qseg(qseg_writer)?;
    Ok(Some(config.compression))
}

/// One decoded stored-fields block: record `i` is `records[offsets[i]..offsets[i + 1]]` and
/// belongs to old document `first_doc + i`.
struct RecordBlock {
    first_doc: u32,
    records: Vec<u8>,
    offsets: Vec<u32>,
}

/// Stored-fields section of one input, read by document.
struct RecordSource<'a> {
    section: RecordSection<'a>,
    /// Whether the documents of this input keep their relative order.
    ascending: bool,
    /// Decoded blocks. An ascending input needs only its current block. Any other input is a
    /// segment being flushed, whose size the indexing buffer bounds.
    blocks: BTreeMap<u32, RecordBlock>,
}

enum RecordSection<'a> {
    Missing,
    Qstf(
        &'a QstfView<'a>,
        &'a [u8],
        Option<zstd::bulk::Decompressor<'static>>,
    ),
    Qsfz(DwptQsfzSectionReader<'a>),
    DwptRaw(DwptStoredFieldsSectionReader<'a>),
}

impl<'a> RecordSource<'a> {
    fn open(
        source: &'a StoredSource<'a>,
        input: &MergeSegmentInput,
        remap: &[u32],
    ) -> QuorixResult<Self> {
        let expected = input.qseg.doc_count();
        let check = |found: u32| {
            if found == expected {
                return Ok(());
            }
            Err(QuorixError::StorageCorruption {
                reason: format!(
                    "STORED_FIELDS doc_count ({found}) does not match segment doc_count ({expected})"
                ),
                caused_by: None,
            })
        };
        let section = match source {
            StoredSource::Missing => RecordSection::Missing,
            StoredSource::Qstf(view, payload) => RecordSection::Qstf(view, payload, None),
            StoredSource::Qsfz(payload) => {
                let reader = DwptQsfzSectionReader::open(payload)?;
                check(reader.doc_count())?;
                RecordSection::Qsfz(reader)
            }
            StoredSource::DwptRaw(payload) => {
                let reader = DwptStoredFieldsSectionReader::open(payload)?;
                check(reader.doc_count())?;
                RecordSection::DwptRaw(reader)
            }
        };
        let live = remap.iter().filter(|&&d| d != DELETED_DOC_ID);
        let ascending = live.is_sorted();
        Ok(Self {
            section,
            ascending,
            blocks: BTreeMap::new(),
        })
    }

    /// Decoded block holding `doc`, or `None` when the section has no blocks.
    fn block(
        &mut self,
        doc: u32,
        segment_ulid: SegmentUlid,
        lz4: &mut Lz4Scratch,
    ) -> QuorixResult<Option<&RecordBlock>> {
        let missing = || QuorixError::StorageCorruption {
            reason: format!("missing STORED_FIELDS block for doc {doc} in segment {segment_ulid}"),
            caused_by: None,
        };
        let block_idx = match &self.section {
            RecordSection::Missing | RecordSection::DwptRaw(_) => return Ok(None),
            RecordSection::Qstf(view, ..) => view
                .entries
                .partition_point(|entry| entry.first_doc_id <= doc)
                .checked_sub(1)
                .and_then(|idx| u32::try_from(idx).ok())
                .ok_or_else(missing)?,
            RecordSection::Qsfz(reader) => reader.find_block_for_doc(doc).ok_or_else(missing)?,
        };
        if !self.blocks.contains_key(&block_idx) {
            let block = match &mut self.section {
                RecordSection::Qstf(view, payload, zstd_dec) => {
                    let idx = block_idx as usize;
                    let entry = &view.entries[idx];
                    let raw = decompress_qstf_block_owned(view, payload, idx, zstd_dec, lz4)?;
                    let decoded =
                        DecodedBlock::parse_for_codec(&raw, entry.doc_count, idx, view.codec)?;
                    let (records, offsets) = decoded.encoded_records(idx)?;
                    RecordBlock {
                        first_doc: entry.first_doc_id,
                        records: records.to_vec(),
                        offsets: offsets.to_vec(),
                    }
                }
                RecordSection::Qsfz(reader) => {
                    let (first_doc, end_doc, raw) = reader.decompress_block(block_idx)?;
                    let (records, offsets) = qsfz_block_records(
                        &raw,
                        (end_doc - first_doc) as usize,
                        segment_ulid,
                        first_doc as usize,
                    )?;
                    RecordBlock {
                        first_doc,
                        records: records.to_vec(),
                        offsets,
                    }
                }
                RecordSection::Missing | RecordSection::DwptRaw(_) => return Ok(None),
            };
            if self.ascending {
                self.blocks.clear();
            }
            self.blocks.insert(block_idx, block);
        }
        Ok(self.blocks.get(&block_idx))
    }
}

/// Appends the stored fields of `order` (`(input, old doc)` of every new document), for merges
/// that interleave or reorder documents.
fn append_docs_in_order(
    order: &[(u32, u32)],
    inputs: &[MergeSegmentInput],
    sources: &[StoredSource<'_>],
    per_seg_remaps: &[Vec<u32>],
    options: &CompactionOptions,
    writer: &mut StoredFieldsWriter,
) -> QuorixResult<()> {
    const CANCEL_CHECK_DOCS: usize = 4096;
    let mut records = inputs
        .iter()
        .zip(sources)
        .zip(per_seg_remaps)
        .map(|((input, source), remap)| RecordSource::open(source, input, remap))
        .collect::<QuorixResult<Vec<_>>>()?;
    let mut lz4 = Lz4Scratch::take();
    let mut next = 0usize;
    let mut next_check = 0usize;
    while let Some(&(seg, doc)) = order.get(next) {
        if next >= next_check {
            options.check_cancelled()?;
            next_check = next + CANCEL_CHECK_DOCS;
        }
        let segment_ulid = inputs[seg as usize].qseg.segment_ulid();
        let source = &mut records[seg as usize];
        if let RecordSection::DwptRaw(reader) = &source.section {
            append_dwpt_record(reader, doc, segment_ulid, writer)?;
            next += 1;
            continue;
        }
        let Some(block) = source.block(doc, segment_ulid, &mut lz4)? else {
            let _ = writer.append_missing()?;
            next += 1;
            continue;
        };
        let local = (doc - block.first_doc) as usize;
        let in_block = (block.offsets.len() - 1).saturating_sub(local);
        if in_block == 0 {
            return Err(QuorixError::StorageCorruption {
                reason: format!(
                    "missing STORED_FIELDS record for doc {doc} in segment {segment_ulid}"
                ),
                caused_by: None,
            });
        }
        // Neighbours that stay neighbours are copied in one run.
        let run = order[next..]
            .iter()
            .take(in_block)
            .zip(doc..)
            .take_while(|&(&entry, old)| entry == (seg, old))
            .count();
        writer.append_encoded_records(&block.records, &block.offsets[local..=local + run])?;
        next += run;
    }
    Ok(())
}

/// Appends the live documents of an uncompressed DWPT stored-fields section one by one.
fn append_dwpt_live_docs(
    payload: &[u8],
    seg_doc_count: u32,
    remap: &[u32],
    segment_ulid: SegmentUlid,
    writer: &mut StoredFieldsWriter,
) -> QuorixResult<()> {
    let reader = DwptStoredFieldsSectionReader::open(payload)?;
    if reader.doc_count() != seg_doc_count {
        return Err(QuorixError::StorageCorruption {
            reason: format!(
                "DWPT STORED_FIELDS doc_count ({}) does not match segment doc_count ({seg_doc_count})",
                reader.doc_count()
            ),
            caused_by: None,
        });
    }
    for (old_doc, &new_doc) in remap.iter().enumerate() {
        if new_doc == DELETED_DOC_ID {
            continue;
        }
        append_dwpt_record(&reader, old_doc as u32, segment_ulid, writer)?;
    }
    Ok(())
}

/// Appends the record of one document of an uncompressed DWPT stored-fields section.
fn append_dwpt_record(
    reader: &DwptStoredFieldsSectionReader<'_>,
    old_doc: u32,
    segment_ulid: SegmentUlid,
    writer: &mut StoredFieldsWriter,
) -> QuorixResult<()> {
    let Some((codec_tag, body)) = reader.source_record(old_doc) else {
        return Err(QuorixError::StorageCorruption {
            reason: format!(
                "missing DWPT STORED_FIELDS record for doc {old_doc} in segment {segment_ulid}"
            ),
            caused_by: None,
        });
    };
    match codec_tag {
        SOURCE_CODEC_RAW_UTF8 => {
            let _ = writer.append_raw_utf8(body)?;
        }
        SOURCE_CODEC_ABSENT => {
            if !body.is_empty() {
                return Err(QuorixError::StorageCorruption {
                    reason: "absent DWPT _source tag 0x00 carries trailing bytes".to_owned(),
                    caused_by: None,
                });
            }
            let _ = writer.append_missing()?;
        }
        other => {
            return Err(QuorixError::StorageCorruption {
                reason: format!(
                    "unsupported DWPT _source codec tag {other:#04x} for doc {old_doc}"
                ),
                caused_by: None,
            });
        }
    }
    Ok(())
}

/// Appends the live documents of one decoded block, one maximal run of live documents at a
/// time. Record `i` of the block is old document `first_doc + i`.
fn append_live_runs(
    payload: &[u8],
    offsets: &[u32],
    first_doc: usize,
    remap: &[u32],
    writer: &mut StoredFieldsWriter,
) -> QuorixResult<()> {
    let doc_count = offsets.len() - 1;
    let mut local = 0usize;
    while local < doc_count {
        if remap[first_doc + local] == DELETED_DOC_ID {
            local += 1;
            continue;
        }
        let run_start = local;
        while local < doc_count && remap[first_doc + local] != DELETED_DOC_ID {
            local += 1;
        }
        writer.append_encoded_records(payload, &offsets[run_start..=local])?;
    }
    Ok(())
}

/// Appends the live documents of a block-compressed flush-time `QSFZ`/`QSF2` section.
fn append_qsfz_live_docs(
    payload: &[u8],
    seg_doc_count: u32,
    remap: &[u32],
    segment_ulid: SegmentUlid,
    writer: &mut StoredFieldsWriter,
) -> QuorixResult<()> {
    let reader = DwptQsfzSectionReader::open(payload)?;
    if reader.doc_count() != seg_doc_count {
        return Err(QuorixError::StorageCorruption {
            reason: format!(
                "QSFZ STORED_FIELDS doc_count ({}) does not match segment doc_count ({seg_doc_count})",
                reader.doc_count()
            ),
            caused_by: None,
        });
    }
    let mut next_doc = 0u32;
    for block_idx in 0..reader.block_count() {
        let (first_doc, end_doc) = reader.block_doc_range(block_idx)?;
        if first_doc != next_doc {
            return Err(QuorixError::StorageCorruption {
                reason: format!(
                    "missing QSFZ STORED_FIELDS block for doc {next_doc} in segment {segment_ulid}"
                ),
                caused_by: None,
            });
        }
        next_doc = end_doc;
        let docs = first_doc as usize..end_doc as usize;
        if remap[docs.clone()].iter().all(|&d| d == DELETED_DOC_ID) {
            continue;
        }
        let (_, _, raw) = reader.decompress_block(block_idx)?;
        let (records, offsets) = qsfz_block_records(&raw, docs.len(), segment_ulid, docs.start)?;
        append_live_runs(records, &offsets, docs.start, remap, writer)?;
    }
    if next_doc != seg_doc_count {
        return Err(QuorixError::StorageCorruption {
            reason: format!(
                "missing QSFZ STORED_FIELDS block for doc {next_doc} in segment {segment_ulid}"
            ),
            caused_by: None,
        });
    }
    Ok(())
}

/// Splits a decompressed `QSFZ` block (`[(docs + 1) * u32 LE offsets][records]`) into its
/// records and boundaries, checking that boundaries ascend inside the records and that every
/// record is non-empty.
fn qsfz_block_records(
    raw: &[u8],
    block_docs: usize,
    segment_ulid: SegmentUlid,
    first_doc: usize,
) -> QuorixResult<(&[u8], Vec<u32>)> {
    let corrupt = |reason: String| QuorixError::StorageCorruption {
        reason,
        caused_by: None,
    };
    let table_len = (block_docs + 1) * 4;
    if table_len > raw.len() {
        return Err(corrupt(
            "QSFZ block offset table exceeds decompressed block".to_owned(),
        ));
    }
    let records = &raw[table_len..];
    let mut offsets = Vec::with_capacity(block_docs + 1);
    for i in 0..=block_docs {
        offsets.push(read_u32_le(raw, i * 4));
    }
    for (i, pair) in offsets.windows(2).enumerate() {
        if pair[1] <= pair[0] || pair[1] as usize > records.len() {
            return Err(corrupt(format!(
                "missing QSFZ STORED_FIELDS record for doc {} in segment {segment_ulid}",
                first_doc + i
            )));
        }
    }
    Ok((records, offsets))
}

/// Appends the live documents of a canonical `QSTF` section, block by block.
///
/// With `copy_blocks`, blocks whose documents are all live are copied compressed and unchanged
/// (the writer was started with this section family's shared dictionary).
fn append_qstf_live_docs(
    view: &QstfView<'_>,
    payload: &[u8],
    remap: &[u32],
    copy_blocks: bool,
    options: &CompactionOptions,
    writer: &mut StoredFieldsWriter,
) -> QuorixResult<()> {
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum BlockAction {
        Skip,
        Copy,
        Decode,
    }

    let codec = view.codec;
    let entries = &view.entries;
    // Undersized blocks (partially filled tails of earlier flushes or merges) are re-encoded
    // with the documents around them instead of being copied, so they do not pile up.
    let undersized_bytes = writer.config().target_block_bytes / 2;
    let actions: Vec<BlockAction> = entries
        .iter()
        .map(|entry| {
            let start = entry.first_doc_id as usize;
            let docs = &remap[start..start + entry.doc_count as usize];
            let live = docs.iter().filter(|&&d| d != DELETED_DOC_ID).count();
            if live == 0 {
                BlockAction::Skip
            } else if copy_blocks
                && live == docs.len()
                && entry.uncompressed_len as usize >= undersized_bytes
            {
                BlockAction::Copy
            } else {
                BlockAction::Decode
            }
        })
        .collect();

    let zstd_dict = match view.dict_bytes {
        Some(dict_bytes)
            if codec == StoredCompressionCodec::ZstdDict
                && actions.contains(&BlockAction::Decode) =>
        {
            Some(
                zstd::dict::DecoderDictionary::try_copy(dict_bytes).map_err(|err| {
                    QuorixError::StorageCorruption {
                        reason: format!("failed to load QSTF zstd dictionary: {err}"),
                        caused_by: None,
                    }
                })?,
            )
        }
        _ => None,
    };
    let mut dict_decompressor = match zstd_dict.as_ref() {
        Some(ddict) => Some(
            zstd::bulk::Decompressor::with_prepared_dictionary(ddict).map_err(|err| {
                QuorixError::StorageCorruption {
                    reason: format!("failed to initialize QSTF zstd dict decompressor: {err}"),
                    caused_by: None,
                }
            })?,
        ),
        None => None,
    };

    let mut lz4_scratch = Lz4Scratch::take();
    for (block_idx, (entry, action)) in entries.iter().zip(actions.iter()).enumerate() {
        if *action == BlockAction::Skip {
            continue;
        }
        options.check_cancelled()?;
        let block_start_doc = entry.first_doc_id as usize;

        let start = entry.block_offset as usize;
        let end = start + entry.compressed_len as usize;
        let compressed = &payload[start..end];
        let actual_hash = xxhash_rust::xxh3::xxh3_64(compressed);
        if actual_hash != entry.block_xxh3_64 {
            return Err(QuorixError::StorageCorruption {
                reason: format!(
                    "QSTF block {block_idx} XXH3-64 mismatch: stored {:#018x}, computed {actual_hash:#018x}",
                    entry.block_xxh3_64
                ),
                caused_by: None,
            });
        }
        if *action == BlockAction::Copy {
            writer.append_compressed_block(
                entry.doc_count,
                entry.uncompressed_len,
                compressed,
                entry.block_xxh3_64,
            )?;
            continue;
        }

        let expected_uncompressed = entry.uncompressed_len as usize;
        let decompressed: std::borrow::Cow<'_, [u8]> = match codec {
            StoredCompressionCodec::None => {
                if compressed.len() != expected_uncompressed {
                    return Err(QuorixError::StorageCorruption {
                        reason: format!("QSTF block {block_idx} uncompressed length mismatch"),
                        caused_by: None,
                    });
                }
                std::borrow::Cow::Borrowed(compressed)
            }
            StoredCompressionCodec::Lz4 | StoredCompressionCodec::Lz4Dict => {
                let dict = (codec == StoredCompressionCodec::Lz4Dict)
                    .then_some(view.dict_bytes)
                    .flatten();
                let raw = lz4_scratch
                    .decompress(compressed, expected_uncompressed, dict)
                    .map_err(|err| QuorixError::StorageCorruption {
                        reason: format!("QSTF block {block_idx} {codec} decompress failed: {err}"),
                        caused_by: None,
                    })?;
                std::borrow::Cow::Borrowed(raw)
            }
            StoredCompressionCodec::Zstd => {
                let raw =
                    zstd::bulk::decompress(compressed, expected_uncompressed).map_err(|err| {
                        QuorixError::StorageCorruption {
                            reason: format!("QSTF block {block_idx} Zstd decompress failed: {err}"),
                            caused_by: None,
                        }
                    })?;
                if raw.len() != expected_uncompressed {
                    return Err(QuorixError::StorageCorruption {
                        reason: format!("QSTF block {block_idx} Zstd output length mismatch"),
                        caused_by: None,
                    });
                }
                std::borrow::Cow::Owned(raw)
            }
            StoredCompressionCodec::ZstdDict => {
                let dec =
                    dict_decompressor
                        .as_mut()
                        .ok_or_else(|| QuorixError::StorageCorruption {
                            reason: "missing zstd dictionary decompressor".to_owned(),
                            caused_by: None,
                        })?;
                let raw = dec
                    .decompress(compressed, expected_uncompressed)
                    .map_err(|err| QuorixError::StorageCorruption {
                        reason: format!("QSTF block {block_idx} ZstdDict decompress failed: {err}"),
                        caused_by: None,
                    })?;
                if raw.len() != expected_uncompressed {
                    return Err(QuorixError::StorageCorruption {
                        reason: format!("QSTF block {block_idx} ZstdDict output length mismatch"),
                        caused_by: None,
                    });
                }
                std::borrow::Cow::Owned(raw)
            }
        };

        let decoded = DecodedBlock::parse_for_codec(
            decompressed.as_ref(),
            entry.doc_count,
            block_idx,
            codec,
        )?;
        let (records, offsets) = decoded.encoded_records(block_idx)?;
        append_live_runs(records, &offsets, block_start_doc, remap, writer)?;
    }

    Ok(())
}

type IdHead<'a> = Option<(&'a str, IdEntry)>;

fn id_head_bytes<'h>(heads: &'h [IdHead<'_>], source: usize) -> &'h [u8] {
    heads[source].map_or(&[][..], |(id, _)| id.as_bytes())
}

/// Drops older live copies of any `_id` that appears live in more than one input segment,
/// using the exact winner ordering of [`merge_id_primary_index`], so a merge never leaves
/// nameless orphan documents behind without an `ID_PRIMARY_INDEX` entry. Returns `None` when
/// no duplicate exists.
fn dedup_live_docs_across_inputs(
    inputs: &[MergeSegmentInput],
    options: &CompactionOptions,
) -> QuorixResult<Option<Vec<MergeSegmentInput>>> {
    if inputs.len() <= 1 {
        return Ok(None);
    }
    let with_ids = inputs
        .iter()
        .filter(|input| {
            input
                .qseg
                .section_entry(SectionKind::IdPrimaryIndex)
                .is_some()
        })
        .count();
    if with_ids < 2 {
        return Ok(None);
    }

    let mut readers: Vec<Option<IdPrimaryIndexReader<'_>>> = Vec::with_capacity(inputs.len());
    for input in inputs {
        if input
            .qseg
            .section_entry(SectionKind::IdPrimaryIndex)
            .is_none()
        {
            readers.push(None);
            continue;
        }
        let payload = input.qseg.verify_section(SectionKind::IdPrimaryIndex)?;
        readers.push(Some(IdPrimaryIndexReader::open(payload)?));
    }

    let mut iters: Vec<Option<IdPrimaryIndexIter<'_>>> = readers
        .iter()
        .map(|r| r.as_ref().map(IdPrimaryIndexReader::iter))
        .collect();
    let mut heads: Vec<IdHead<'_>> = vec![None; iters.len()];
    let mut heap = KWayHeap::with_capacity(iters.len());
    for source in 0..iters.len() {
        if let Some(iter) = iters[source].as_mut()
            && let Some(item) = iter.next()
        {
            heads[source] = Some(item?);
            heap.push(source, &|a, b| {
                id_head_bytes(&heads, a).cmp(id_head_bytes(&heads, b))
            });
        }
    }

    let mut adjusted: Option<Vec<MergeSegmentInput>> = None;
    let mut group: Vec<(usize, IdEntry)> = Vec::new();
    let mut visited = 0usize;
    while let Some(first) = heap.top() {
        if visited.is_multiple_of(CANCEL_CHECK_TERMS) {
            options.check_cancelled()?;
        }
        visited = visited.wrapping_add(1);
        let Some((id, _)) = heads[first] else {
            return Err(QuorixError::Internal {
                reason: "ID_PRIMARY_INDEX dedup heap holds an exhausted input".to_owned(),
                caused_by: None,
            });
        };
        group.clear();
        while let Some(source) = heap.top() {
            let Some((head_id, entry)) = heads[source] else {
                break;
            };
            if head_id != id {
                break;
            }
            if inputs[source].live_docs.is_live(entry.doc_id) {
                group.push((source, entry));
            }
            let next = iters[source].as_mut().and_then(Iterator::next);
            match next {
                Some(item) => {
                    heads[source] = Some(item?);
                    heap.top_changed(&|a, b| {
                        id_head_bytes(&heads, a).cmp(id_head_bytes(&heads, b))
                    });
                }
                None => {
                    heads[source] = None;
                    heap.pop_top(&|a, b| id_head_bytes(&heads, a).cmp(id_head_bytes(&heads, b)));
                }
            }
        }
        if group.len() <= 1 {
            continue;
        }
        let Some(best_idx) = group
            .iter()
            .enumerate()
            .max_by_key(|(_, (source, e))| (e.seq_no, e.version, *source, e.doc_id))
            .map(|(idx, _)| idx)
        else {
            continue;
        };
        let cloned = adjusted.get_or_insert_with(|| inputs.to_vec());
        for (idx, &(source, entry)) in group.iter().enumerate() {
            if idx != best_idx {
                let _ = cloned[source].live_docs.delete(entry.doc_id)?;
            }
        }
    }
    Ok(adjusted)
}

fn merge_id_primary_index(
    inputs: &[MergeSegmentInput],
    per_seg_remaps: &[Vec<u32>],
    options: &CompactionOptions,
    qseg_writer: &mut QsegWriter,
) -> QuorixResult<()> {
    let any_present = inputs.iter().any(|input| {
        input
            .qseg
            .section_entry(SectionKind::IdPrimaryIndex)
            .is_some()
    });
    if !any_present {
        return Ok(());
    }

    let mut readers: Vec<Option<IdPrimaryIndexReader<'_>>> = Vec::with_capacity(inputs.len());
    let mut entry_bound = 0usize;
    let mut id_bytes_bound = 0usize;
    for input in inputs {
        if input
            .qseg
            .section_entry(SectionKind::IdPrimaryIndex)
            .is_none()
        {
            readers.push(None);
            continue;
        }
        let payload = input.qseg.verify_section(SectionKind::IdPrimaryIndex)?;
        let reader = IdPrimaryIndexReader::open(payload)?;
        entry_bound += reader.entry_count() as usize;
        id_bytes_bound += usize::try_from(reader.header().id_bytes_len).unwrap_or(0);
        readers.push(Some(reader));
    }

    // Every input table is sorted by `_id`, so a k-way merge visits each id once and yields the
    // merged table in order without building a map of ids.
    let mut iters: Vec<Option<IdPrimaryIndexIter<'_>>> = readers
        .iter()
        .map(|r| r.as_ref().map(IdPrimaryIndexReader::iter))
        .collect();
    let mut heads: Vec<IdHead<'_>> = vec![None; iters.len()];
    let mut heap = KWayHeap::with_capacity(iters.len());
    for source in 0..iters.len() {
        if let Some(iter) = iters[source].as_mut()
            && let Some(item) = iter.next()
        {
            heads[source] = Some(item?);
            heap.push(source, &|a, b| {
                id_head_bytes(&heads, a).cmp(id_head_bytes(&heads, b))
            });
        }
    }

    let mut winners = SortedIdTable::with_capacity(entry_bound, id_bytes_bound);
    let mut group: Vec<(usize, IdEntry)> = Vec::new();
    while let Some(first) = heap.top() {
        if winners.len().is_multiple_of(CANCEL_CHECK_TERMS) {
            options.check_cancelled()?;
        }
        let Some((id, _)) = heads[first] else {
            return Err(QuorixError::Internal {
                reason: "ID_PRIMARY_INDEX merge heap holds an exhausted input".to_owned(),
                caused_by: None,
            });
        };
        group.clear();
        while let Some(source) = heap.top() {
            let Some((head_id, entry)) = heads[source] else {
                break;
            };
            if head_id != id {
                break;
            }
            let new_doc = *per_seg_remaps[source]
                .get(entry.doc_id as usize)
                .ok_or_else(|| QuorixError::StorageCorruption {
                    reason: format!(
                        "ID_PRIMARY_INDEX doc_id {} out of range for segment {}",
                        entry.doc_id,
                        inputs[source].qseg.segment_ulid()
                    ),
                    caused_by: None,
                })?;
            if new_doc != DELETED_DOC_ID {
                group.push((
                    source,
                    IdEntry {
                        doc_id: new_doc,
                        ..entry
                    },
                ));
            }
            let next = iters[source].as_mut().and_then(Iterator::next);
            match next {
                Some(item) => {
                    heads[source] = Some(item?);
                    heap.top_changed(&|a, b| {
                        id_head_bytes(&heads, a).cmp(id_head_bytes(&heads, b))
                    });
                }
                None => {
                    heads[source] = None;
                    heap.pop_top(&|a, b| id_head_bytes(&heads, a).cmp(id_head_bytes(&heads, b)));
                }
            }
        }

        // The newest entry wins; ties fall to the later input, then the later document.
        let Some(best) = group
            .iter()
            .enumerate()
            .max_by_key(|(_, (source, e))| (e.seq_no, e.version, *source, e.doc_id))
            .map(|(idx, _)| idx)
        else {
            continue;
        };
        winners.push(id, group[best].1)?;
    }

    winners.write_to_qseg(options.id_bloom_bits_per_key, qseg_writer)?;
    Ok(())
}

fn compute_fallback_bm25_stats(
    inputs: &[MergeSegmentInput],
    merged_norms_by_field: &BTreeMap<u32, Vec<u8>>,
    no_deletes: bool,
) -> Vec<FieldBm25Stats> {
    let mut summed: BTreeMap<u32, FieldBm25Stats> = BTreeMap::new();
    for input in inputs {
        for stat in &input.qseg.footer().field_stats {
            let entry = summed.entry(stat.field_id).or_insert(FieldBm25Stats {
                field_id: stat.field_id,
                doc_count: 0,
                sum_total_term_freq: 0,
                sum_doc_freq: 0,
            });
            entry.doc_count = entry.doc_count.saturating_add(stat.doc_count);
            entry.sum_total_term_freq = entry
                .sum_total_term_freq
                .saturating_add(stat.sum_total_term_freq);
            entry.sum_doc_freq = entry.sum_doc_freq.saturating_add(stat.sum_doc_freq);
        }
    }

    if !no_deletes {
        for (&field_id, norms) in merged_norms_by_field {
            let mut doc_count = 0u64;
            let mut sum_ttf = 0u64;
            for &norm in norms {
                let len = u64::from(BYTE4_TO_INT_LUT[usize::from(norm)]);
                if len > 0 {
                    doc_count += 1;
                    sum_ttf = sum_ttf.saturating_add(len);
                }
            }
            let entry = summed.entry(field_id).or_insert(FieldBm25Stats {
                field_id,
                doc_count: 0,
                sum_total_term_freq: 0,
                sum_doc_freq: 0,
            });
            entry.doc_count = doc_count;
            entry.sum_total_term_freq = sum_ttf;
            entry.sum_doc_freq = entry.sum_doc_freq.min(sum_ttf);
        }
    }

    summed.into_values().collect()
}

fn merge_star_tree_section(
    inputs: &[MergeSegmentInput],
    merged_field_infos: Option<&FieldInfosProto>,
    config: &StarTreeConfig,
    qseg_writer: &mut QsegWriter,
) -> QuorixResult<()> {
    let Some(infos) = merged_field_infos else {
        return Err(QuorixError::IllegalArgument {
            reason: "cannot rebuild STAR_TREE during compaction without FIELD_INFOS".to_owned(),
        });
    };

    let mut dim_field_ids = Vec::with_capacity(config.ordered_dimensions.len());
    let mut dim_kinds = Vec::with_capacity(config.ordered_dimensions.len());
    for dim in &config.ordered_dimensions {
        let entry =
            infos
                .field_by_name(&dim.field)
                .ok_or_else(|| QuorixError::IllegalArgument {
                    reason: format!(
                        "STAR_TREE dimension field '{}' not found in merged FIELD_INFOS",
                        dim.field
                    ),
                })?;
        let kind = dim
            .dimension_kind()
            .ok_or_else(|| QuorixError::IllegalArgument {
                reason: format!("STAR_TREE dimension '{}' has invalid kind", dim.field),
            })?;
        dim_field_ids.push(FieldId::new(entry.field_id));
        dim_kinds.push(kind);
    }

    let mut metric_field_ids = Vec::with_capacity(config.metrics.len());
    for metric in &config.metrics {
        let entry =
            infos
                .field_by_name(&metric.field)
                .ok_or_else(|| QuorixError::IllegalArgument {
                    reason: format!(
                        "STAR_TREE metric field '{}' not found in merged FIELD_INFOS",
                        metric.field
                    ),
                })?;
        metric_field_ids.push(FieldId::new(entry.field_id));
    }

    let mut builder = StarTreeBuilder::new(config.clone()).map_err(QuorixError::from)?;
    let mut row_dims = Vec::with_capacity(dim_field_ids.len());
    let mut row_metrics = Vec::with_capacity(metric_field_ids.len());

    for input in inputs {
        let Some(dv_payload) = input.qseg.section_bytes(SectionKind::DocValues) else {
            continue;
        };
        let dv = DocValuesSectionReader::open(dv_payload)?;
        let seg_docs = input.qseg.doc_count();

        let mut kw_cols: Vec<Option<SortedKeywordColumnReader<'_>>> = Vec::new();
        let mut num_cols = Vec::new();
        for (&fid, &kind) in dim_field_ids.iter().zip(dim_kinds.iter()) {
            match kind {
                StarTreeDimensionKind::Keyword => {
                    kw_cols.push(Some(dv.sorted_keyword_column(fid)?));
                    num_cols.push(None);
                }
                StarTreeDimensionKind::Numeric | StarTreeDimensionKind::Date => {
                    kw_cols.push(None);
                    num_cols.push(Some(dv.open_numeric_column(fid)?));
                }
            }
        }
        let mut metric_cols = Vec::with_capacity(metric_field_ids.len());
        for &fid in &metric_field_ids {
            metric_cols.push(dv.open_numeric_column(fid)?);
        }

        let mut ords_buf = Vec::new();
        for old_doc in 0..seg_docs {
            if !input.live_docs.is_live(old_doc) {
                continue;
            }
            row_dims.clear();
            let mut complete = true;
            for (d_idx, &kind) in dim_kinds.iter().enumerate() {
                match kind {
                    StarTreeDimensionKind::Keyword => {
                        let col = kw_cols[d_idx].as_ref().expect("keyword col");
                        col.doc_ordinals(old_doc, &mut ords_buf)?;
                        if let Some(&ord) = ords_buf.first() {
                            let bytes = col.dict().get_term_owned(ord)?;
                            let s = String::from_utf8(bytes).map_err(|_| {
                                QuorixError::StorageCorruption {
                                    reason: "non-UTF8 keyword value in STAR_TREE rebuild"
                                        .to_owned(),
                                    caused_by: None,
                                }
                            })?;
                            row_dims.push(StarTreeDimValue::Keyword(s));
                        } else {
                            complete = false;
                            break;
                        }
                    }
                    StarTreeDimensionKind::Numeric => {
                        let col = num_cols[d_idx].as_ref().expect("numeric col");
                        let v = match col.column_kind() {
                            ColumnKind::NumericI64 | ColumnKind::DateMillis => {
                                col.iter_doc_values_i64(old_doc)?.next()
                            }
                            ColumnKind::NumericU64 => col
                                .iter_doc_values_u64(old_doc)?
                                .next()
                                .and_then(|x| i64::try_from(x).ok()),
                            ColumnKind::Boolean => {
                                col.iter_doc_values_bool(old_doc)?.next().map(i64::from)
                            }
                            _ => None,
                        };
                        if let Some(val) = v {
                            row_dims.push(StarTreeDimValue::Numeric(val));
                        } else {
                            complete = false;
                            break;
                        }
                    }
                    StarTreeDimensionKind::Date => {
                        let col = num_cols[d_idx].as_ref().expect("date col");
                        let v = col.iter_doc_values_i64(old_doc)?.next();
                        if let Some(val) = v {
                            row_dims.push(StarTreeDimValue::Date(val));
                        } else {
                            complete = false;
                            break;
                        }
                    }
                }
            }
            if !complete {
                continue;
            }
            row_metrics.clear();
            for col in &metric_cols {
                let val = match col.column_kind() {
                    ColumnKind::NumericF64 => col.iter_doc_values_f64(old_doc)?.next(),
                    ColumnKind::NumericI64 | ColumnKind::DateMillis => {
                        col.iter_doc_values_i64(old_doc)?.next().map(|v| v as f64)
                    }
                    ColumnKind::NumericU64 => {
                        col.iter_doc_values_u64(old_doc)?.next().map(|v| v as f64)
                    }
                    _ => None,
                };
                row_metrics.push(val);
            }
            builder
                .push_row(&row_dims, &row_metrics)
                .map_err(QuorixError::from)?;
        }
    }

    let built = builder.finish().map_err(QuorixError::from)?;
    built.write_to_qseg(qseg_writer).map_err(QuorixError::from)
}

fn merge_fallback_min_max(inputs: &[MergeSegmentInput]) -> Vec<FieldMinMaxStats> {
    let mut merged: BTreeMap<u32, FieldMinMaxStats> = BTreeMap::new();
    for input in inputs {
        for stat in &input.qseg.footer().min_max_stats {
            let Some(entry) = merged.get_mut(&stat.field_id) else {
                merged.insert(stat.field_id, stat.clone());
                continue;
            };
            entry.doc_count = entry.doc_count.saturating_add(stat.doc_count);
            if let Some(v) = stat.min_i64 {
                entry.min_i64 = Some(entry.min_i64.map_or(v, |m| m.min(v)));
            }
            if let Some(v) = stat.max_i64 {
                entry.max_i64 = Some(entry.max_i64.map_or(v, |m| m.max(v)));
            }
            if let Some(v) = stat.min_u64 {
                entry.min_u64 = Some(entry.min_u64.map_or(v, |m| m.min(v)));
            }
            if let Some(v) = stat.max_u64 {
                entry.max_u64 = Some(entry.max_u64.map_or(v, |m| m.max(v)));
            }
            if let Some(v) = stat.min_f64
                && !v.is_nan()
            {
                entry.min_f64 = Some(entry.min_f64.map_or(v, |m| m.min(v)));
            }
            if let Some(v) = stat.max_f64
                && !v.is_nan()
            {
                entry.max_f64 = Some(entry.max_f64.map_or(v, |m| m.max(v)));
            }
            if let Some(v) = stat.min_bytes.as_deref()
                && entry.min_bytes.as_deref().is_none_or(|m| v < m)
            {
                entry.min_bytes = Some(v.to_vec());
            }
            if let Some(v) = stat.max_bytes.as_deref()
                && entry.max_bytes.as_deref().is_none_or(|m| v > m)
            {
                entry.max_bytes = Some(v.to_vec());
            }
        }
    }
    merged.into_values().collect()
}

fn record_i64_min_max(
    map: &mut BTreeMap<u32, FieldMinMaxStats>,
    field_id: u32,
    min_v: Option<i64>,
    max_v: Option<i64>,
    doc_cnt: u64,
) {
    let entry = map.entry(field_id).or_insert(FieldMinMaxStats {
        field_id,
        min_i64: None,
        max_i64: None,
        min_u64: None,
        max_u64: None,
        min_f64: None,
        max_f64: None,
        min_bytes: None,
        max_bytes: None,
        doc_count: 0,
    });
    if let Some(v) = min_v {
        entry.min_i64 = Some(entry.min_i64.map_or(v, |m| m.min(v)));
    }
    if let Some(v) = max_v {
        entry.max_i64 = Some(entry.max_i64.map_or(v, |m| m.max(v)));
    }
    entry.doc_count = entry.doc_count.max(doc_cnt);
}

fn record_u64_min_max(
    map: &mut BTreeMap<u32, FieldMinMaxStats>,
    field_id: u32,
    min_v: Option<u64>,
    max_v: Option<u64>,
    doc_cnt: u64,
) {
    let entry = map.entry(field_id).or_insert(FieldMinMaxStats {
        field_id,
        min_i64: None,
        max_i64: None,
        min_u64: None,
        max_u64: None,
        min_f64: None,
        max_f64: None,
        min_bytes: None,
        max_bytes: None,
        doc_count: 0,
    });
    if let Some(v) = min_v {
        entry.min_u64 = Some(entry.min_u64.map_or(v, |m| m.min(v)));
    }
    if let Some(v) = max_v {
        entry.max_u64 = Some(entry.max_u64.map_or(v, |m| m.max(v)));
    }
    entry.doc_count = entry.doc_count.max(doc_cnt);
}

fn record_f64_min_max(
    map: &mut BTreeMap<u32, FieldMinMaxStats>,
    field_id: u32,
    min_v: Option<f64>,
    max_v: Option<f64>,
    doc_cnt: u64,
) {
    let entry = map.entry(field_id).or_insert(FieldMinMaxStats {
        field_id,
        min_i64: None,
        max_i64: None,
        min_u64: None,
        max_u64: None,
        min_f64: None,
        max_f64: None,
        min_bytes: None,
        max_bytes: None,
        doc_count: 0,
    });
    if let Some(v) = min_v {
        entry.min_f64 = Some(entry.min_f64.map_or(v, |m| m.min(v)));
    }
    if let Some(v) = max_v {
        entry.max_f64 = Some(entry.max_f64.map_or(v, |m| m.max(v)));
    }
    entry.doc_count = entry.doc_count.max(doc_cnt);
}

fn record_bytes_min_max(
    map: &mut BTreeMap<u32, FieldMinMaxStats>,
    field_id: u32,
    min_b: Option<Vec<u8>>,
    max_b: Option<Vec<u8>>,
    doc_cnt: u64,
) {
    let entry = map.entry(field_id).or_insert(FieldMinMaxStats {
        field_id,
        min_i64: None,
        max_i64: None,
        min_u64: None,
        max_u64: None,
        min_f64: None,
        max_f64: None,
        min_bytes: None,
        max_bytes: None,
        doc_count: 0,
    });
    if let Some(v) = min_b
        && entry.min_bytes.as_deref().is_none_or(|m| v.as_slice() < m)
    {
        entry.min_bytes = Some(v);
    }
    if let Some(v) = max_b
        && entry.max_bytes.as_deref().is_none_or(|m| v.as_slice() > m)
    {
        entry.max_bytes = Some(v);
    }
    entry.doc_count = entry.doc_count.max(doc_cnt);
}

#[inline]
fn read_u32_le(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
    ])
}

/// Outcome returned by [`ShardMergeCoordinator::apply_delete`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeleteApplyOutcome {
    /// Cleared a live document bit (and queued the delete if its segment is actively merging).
    Deleted {
        /// Segment on which the delete landed after following any completed merge remaps.
        resolved_segment: SegmentUlid,
        /// Document ordinal within `resolved_segment`.
        resolved_doc_id: u32,
        /// `true` if `resolved_segment` is actively merging and the delete was queued.
        queued_for_merge: bool,
    },
    /// Document was already deleted on its active segment (or already dropped by compaction).
    AlreadyDeleted,
}

/// Read-only snapshot of an active segment tracked by [`ShardMergeCoordinator`].
#[derive(Debug, Clone)]
pub struct ActiveSegmentSnapshot {
    /// Open zero-copy reader over the immutable `.qseg` bundle.
    pub qseg: Arc<QsegReader>,
    /// Point-in-time [`LiveDocs`] snapshot.
    pub live_docs: LiveDocs,
    /// Latest committed [`SegmentFileRef`].
    pub file_ref: SegmentFileRef,
    /// `true` when in-memory deletions have not yet been persisted to `.del`.
    pub dirty_del: bool,
}

/// Report returned by [`ShardMergeCoordinator::execute_merge`].
#[derive(Debug, Clone)]
pub struct MergeExecutionReport {
    /// Merge identifier assigned in [`MergeDeleteQueue`].
    pub merge_id: MergeId,
    /// Source segments compacted.
    pub source_segments: Vec<SegmentUlid>,
    /// Output segment ULID (`None` when all docs were deleted and the segment was dropped).
    pub output_segment: Option<SegmentUlid>,
    /// Total documents across source segments before compaction.
    pub input_doc_count: u32,
    /// Surviving live documents after compaction and queued concurrent deletes.
    pub final_live_doc_count: u32,
    /// Concurrent queued deletes applied via [`DocIdRemap`] before cutover.
    pub pre_commit_queued_deletes_applied: usize,
    /// Late concurrent deletes applied via [`DocIdRemap`] during atomic cutover.
    pub late_queued_deletes_applied: usize,
    /// Durable commit report for the primary merge commit.
    pub commit_report: CommitReport,
    /// Optional follow-up commit report when late deletes arrived during `commit_next`.
    pub late_del_commit_report: Option<CommitReport>,
    /// Per-section wall timers of the compaction (`None` when all documents were deleted).
    pub section_timings: Option<MergeSectionTimings>,
}

struct ActiveSegment {
    qseg: Arc<QsegReader>,
    live_docs: LiveDocs,
    file_ref: SegmentFileRef,
    dirty_del: bool,
}

struct CoordinatorState {
    active_segments: BTreeMap<SegmentUlid, ActiveSegment>,
    retired_remaps: CoarseMap<SegmentUlid, Arc<DocIdRemap>>,
    last_commit: CommitMeta,
}

impl CoordinatorState {
    fn follow_remap(
        &self,
        mut seg: SegmentUlid,
        mut doc_id: u32,
    ) -> QuorixResult<Option<(SegmentUlid, u32)>> {
        for _ in 0..=self.retired_remaps.len() {
            if self.active_segments.contains_key(&seg) {
                return Ok(Some((seg, doc_id)));
            }
            let Some(remap) = self.retired_remaps.get(&seg) else {
                return Err(QuorixError::ResourceNotFound {
                    resource_type: "segment".to_owned(),
                    resource_id: seg.to_string(),
                    reason: format!("segment {seg} is neither active nor in retired_remaps"),
                });
            };
            let Some(next_doc) = remap.map(seg, doc_id) else {
                return Err(QuorixError::IllegalArgument {
                    reason: format!("doc_id {doc_id} out of range for retired segment {seg}"),
                });
            };
            if next_doc == DELETED_DOC_ID {
                return Ok(None);
            }
            seg = remap.output_segment();
            doc_id = next_doc;
        }
        Err(QuorixError::Internal {
            reason: "retired_remaps cycle detected while resolving delete target".to_owned(),
            caused_by: None,
        })
    }
}

struct AbortMergeGuard<'a> {
    queue: &'a MergeDeleteQueue,
    merge_id: Option<MergeId>,
}

impl Drop for AbortMergeGuard<'_> {
    fn drop(&mut self) {
        if let Some(merge_id) = self.merge_id.take() {
            let _ = self.queue.abort_merge(merge_id);
        }
    }
}

/// Coordinates concurrent deletes, background `PoolKind::Merge` compaction, staged `.qseg`/`.del`
/// persistence, and 6-step atomic `commit_<gen>.qmeta` publication for a single shard.
pub struct ShardMergeCoordinator<S: StorageIo> {
    io: Arc<S>,
    buf_pool: Arc<AlignedBufPool>,
    shard_dir: PathBuf,
    commit_manager: ShardCommitManager<S>,
    merge_pool: MergePoolHandle,
    policy: TieredMergePolicy,
    compaction_options: CompactionOptions,
    delete_queue: Arc<MergeDeleteQueue>,
    commit_lock: tokio::sync::Mutex<()>,
    state: Mutex<CoordinatorState>,
}

impl<S: StorageIo> ShardMergeCoordinator<S> {
    /// Opens a coordinator from an existing recovered [`CommitMeta`], loading every active `.qseg`
    /// bundle and optional `.del` tombstone file from `io`.
    #[allow(clippy::too_many_arguments)]
    pub async fn from_commit_meta(
        io: Arc<S>,
        buf_pool: Arc<AlignedBufPool>,
        shard_dir: PathBuf,
        commit_meta: CommitMeta,
        merge_pool: MergePoolHandle,
        policy: TieredMergePolicy,
        compaction_options: CompactionOptions,
    ) -> QuorixResult<Self> {
        compaction_options.validate()?;
        let mut active_segments = BTreeMap::new();

        for seg_ref in &commit_meta.segments {
            let ulid = seg_ref.ulid()?;
            let qseg_path = shard_dir.join(&seg_ref.qseg_filename);
            let qseg = Arc::new(QsegReader::open_from_storage(io.as_ref(), &qseg_path).await?);
            if qseg.segment_ulid() != ulid || qseg.doc_count() != seg_ref.doc_count {
                return Err(QuorixError::StorageCorruption {
                    reason: format!(
                        "segment {ulid} metadata disagrees with commit_meta entry '{}'",
                        seg_ref.qseg_filename
                    ),
                    caused_by: None,
                });
            }

            let live_docs = if let Some(del_name) = &seg_ref.del_filename {
                let del_path = shard_dir.join(del_name);
                let (ld, header) =
                    LiveDocs::read_from_storage(io.as_ref(), &buf_pool, &del_path).await?;
                if header.ulid() != ulid
                    || header.doc_count != seg_ref.doc_count
                    || header.del_gen != seg_ref.del_gen
                    || ld.live_doc_count() != seg_ref.live_doc_count
                {
                    return Err(DelError::MetadataMismatch {
                        field: "commit_meta",
                        reason: format!(
                            ".del '{del_name}' disagrees with commit_meta for segment {ulid}"
                        ),
                    }
                    .into());
                }
                ld
            } else {
                if seg_ref.live_doc_count != seg_ref.doc_count {
                    return Err(QuorixError::StorageCorruption {
                        reason: format!(
                            "segment {ulid} has live_doc_count={} < doc_count={} without .del file",
                            seg_ref.live_doc_count, seg_ref.doc_count
                        ),
                        caused_by: None,
                    });
                }
                LiveDocs::new_all_live(ulid, seg_ref.doc_count)?
            };

            active_segments.insert(
                ulid,
                ActiveSegment {
                    qseg,
                    live_docs,
                    file_ref: seg_ref.clone(),
                    dirty_del: false,
                },
            );
        }

        let initial_gen = (commit_meta.commit_gen > 0).then_some(commit_meta.commit_gen);
        let commit_manager = ShardCommitManager::new(
            Arc::clone(&io),
            Arc::clone(&buf_pool),
            shard_dir.clone(),
            commit_meta.shard_uuid,
            initial_gen,
        );

        Ok(Self {
            io,
            buf_pool,
            shard_dir,
            commit_manager,
            merge_pool,
            policy,
            compaction_options,
            delete_queue: Arc::new(MergeDeleteQueue::new()),
            commit_lock: tokio::sync::Mutex::new(()),
            state: Mutex::new(CoordinatorState {
                active_segments,
                retired_remaps: CoarseMap::new(),
                last_commit: commit_meta,
            }),
        })
    }

    /// Returns the shared [`MergeDeleteQueue`].
    #[must_use]
    pub fn delete_queue(&self) -> &Arc<MergeDeleteQueue> {
        &self.delete_queue
    }

    /// Returns the latest committed [`CommitMeta`] snapshot.
    #[must_use]
    pub fn current_commit_meta(&self) -> CommitMeta {
        self.state
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .last_commit
            .clone()
    }

    /// Returns point-in-time snapshots of all currently active segments.
    #[must_use]
    pub fn snapshot_active_segments(&self) -> Vec<ActiveSegmentSnapshot> {
        let guard = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        guard
            .active_segments
            .values()
            .map(|seg| ActiveSegmentSnapshot {
                qseg: Arc::clone(&seg.qseg),
                live_docs: seg.live_docs.clone(),
                file_ref: seg.file_ref.clone(),
                dirty_del: seg.dirty_del,
            })
            .collect()
    }

    /// Returns deterministic, non-overlapping merge candidates excluding active merges.
    pub fn find_merges(&self) -> QuorixResult<Vec<MergeCandidate>> {
        let infos: Vec<SegmentMergeInfo> = {
            let guard = self.state.lock().unwrap_or_else(PoisonError::into_inner);
            guard
                .active_segments
                .values()
                .map(|seg| SegmentMergeInfo {
                    segment_ulid: seg.qseg.segment_ulid(),
                    size_bytes: seg.file_ref.qseg_size_bytes,
                    doc_count: seg.live_docs.doc_count(),
                    deleted_count: seg.live_docs.deleted_count(),
                })
                .collect()
        };
        self.policy
            .find_merges_with_queue(&infos, &self.delete_queue)
    }

    /// Applies a concurrent delete for `(seg_ulid, doc_id)` without blocking on compaction or I/O.
    ///
    /// If `seg_ulid` has already been merged away since the caller looked it up, follows the
    /// O(1) `retired_remaps` chain with zero `_id` re-lookup. If the resolved segment is currently
    /// undergoing an active merge, records the delete in [`MergeDeleteQueue`].
    pub fn apply_delete(
        &self,
        seg_ulid: SegmentUlid,
        doc_id: u32,
    ) -> QuorixResult<DeleteApplyOutcome> {
        let mut guard = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let Some((resolved_seg, resolved_doc)) = guard.follow_remap(seg_ulid, doc_id)? else {
            return Ok(DeleteApplyOutcome::AlreadyDeleted);
        };
        let active = guard
            .active_segments
            .get_mut(&resolved_seg)
            .expect("follow_remap verified segment is active");
        let newly_deleted = active.live_docs.delete(resolved_doc)?;
        if !newly_deleted {
            return Ok(DeleteApplyOutcome::AlreadyDeleted);
        }
        active.dirty_del = true;
        let queued_for_merge = self.delete_queue.record_delete(resolved_seg, resolved_doc);
        Ok(DeleteApplyOutcome::Deleted {
            resolved_segment: resolved_seg,
            resolved_doc_id: resolved_doc,
            queued_for_merge,
        })
    }

    /// Persists `.del` files for all active segments with dirty in-memory deletes and commits
    /// them atomically via [`ShardCommitManager::commit_next`].
    pub async fn flush_pending_deletes(
        &self,
        wal_pool: Option<&WalSegmentPool<S>>,
        pins: &dyn SegmentPinSet,
    ) -> QuorixResult<Option<CommitReport>> {
        let _commit_guard = self.commit_lock.lock().await;
        let dirty_snapshots: Vec<(SegmentUlid, LiveDocs)> = {
            let guard = self.state.lock().unwrap_or_else(PoisonError::into_inner);
            guard
                .active_segments
                .iter()
                .filter(|(_, seg)| seg.dirty_del)
                .map(|(&ulid, seg)| (ulid, seg.live_docs.clone()))
                .collect()
        };
        if dirty_snapshots.is_empty() {
            return Ok(None);
        }

        let mut new_data_files = Vec::with_capacity(dirty_snapshots.len());
        let mut staged_updates: Vec<(SegmentUlid, u64, String, u32)> =
            Vec::with_capacity(dirty_snapshots.len());

        for (ulid, mut ld) in dirty_snapshots {
            let next_del_gen = ld.advance_del_gen()?;
            let summary = ld
                .write_to_storage(self.io.as_ref(), &self.buf_pool, &self.shard_dir)
                .await?;
            new_data_files.push(summary.path);
            staged_updates.push((ulid, next_del_gen, summary.filename, ld.live_doc_count()));
        }

        let next_meta = {
            let guard = self.state.lock().unwrap_or_else(PoisonError::into_inner);
            let mut next_segments = guard.last_commit.segments.clone();
            for &(ulid, del_gen, ref fname, live_cnt) in &staged_updates {
                if let Some(entry) = next_segments
                    .iter_mut()
                    .find(|s| s.ulid().ok() == Some(ulid))
                {
                    entry.del_filename = Some(fname.clone());
                    entry.del_gen = del_gen;
                    entry.live_doc_count = live_cnt;
                }
            }
            let next_gen = self
                .commit_manager
                .current_gen()
                .unwrap_or(0)
                .max(guard.last_commit.commit_gen)
                + 1;
            CommitMeta::new(
                next_gen,
                guard.last_commit.shard_uuid,
                guard.last_commit.primary_term,
                guard.last_commit.local_checkpoint,
                guard.last_commit.max_seq_no,
                guard.last_commit.min_wal_gen,
                next_segments,
            )
        };

        let report = self
            .commit_manager
            .commit_next(&next_meta, &new_data_files, wal_pool, pins)
            .await?;

        {
            let mut guard = self.state.lock().unwrap_or_else(PoisonError::into_inner);
            for (ulid, del_gen, fname, _) in staged_updates {
                if let Some(seg) = guard.active_segments.get_mut(&ulid) {
                    seg.live_docs.set_del_gen(del_gen);
                    seg.file_ref.del_filename = Some(fname);
                    seg.file_ref.del_gen = del_gen;
                    seg.file_ref.live_doc_count = seg.live_docs.live_doc_count();
                    if seg.live_docs.deleted_count()
                        == next_meta
                            .segments
                            .iter()
                            .find(|s| s.ulid().ok() == Some(ulid))
                            .map_or(seg.live_docs.deleted_count(), |r| {
                                r.doc_count - r.live_doc_count
                            })
                    {
                        seg.dirty_del = false;
                    }
                }
            }
            guard.last_commit = next_meta;
        }

        Ok(Some(report))
    }

    /// Executes a full crash-safe merge for `source_segments` into `output_ulid`:
    /// 1. Registers `source_segments` in [`MergeDeleteQueue`] (rejects double-merge).
    /// 2. Snapshots `(QsegReader, LiveDocs)` and compacts on [`PoolKind::Merge`].
    /// 3. Stages `.qseg.tmp` -> `fsync` -> `atomic_rename` -> `fsync_dir` (skipped if all-deleted).
    /// 4. Under commit lock, drains queued deletes via O(1) [`DocIdRemap`], stages `.del` if needed,
    ///    and commits atomically via [`ShardCommitManager::commit_next`].
    /// 5. Performs atomic cutover draining any late deletes that arrived during `commit_next` (and
    ///    persists a follow-up `.del` / drop commit if any late deletes landed).
    ///
    /// On any error or future cancellation, aborts cleanly via [`MergeDeleteQueue::abort_merge`]
    /// leaving prior active segments and deletes completely untouched.
    pub async fn execute_merge(
        &self,
        source_segments: &[SegmentUlid],
        output_ulid: SegmentUlid,
        wal_pool: Option<&WalSegmentPool<S>>,
        pins: &dyn SegmentPinSet,
    ) -> QuorixResult<MergeExecutionReport> {
        let merge_id = self.delete_queue.register_merge(source_segments)?;
        let mut abort_guard = AbortMergeGuard {
            queue: &self.delete_queue,
            merge_id: Some(merge_id),
        };

        // Snapshot source segments under brief sync lock; never hold lock across compaction or I/O.
        let inputs: Vec<MergeSegmentInput> = {
            let guard = self.state.lock().unwrap_or_else(PoisonError::into_inner);
            let mut list = Vec::with_capacity(source_segments.len());
            for &ulid in source_segments {
                let seg = guard.active_segments.get(&ulid).ok_or_else(|| {
                    QuorixError::ResourceNotFound {
                        resource_type: "segment".to_owned(),
                        resource_id: ulid.to_string(),
                        reason: format!("source segment {ulid} is not active"),
                    }
                })?;
                list.push(MergeSegmentInput::new(
                    Arc::clone(&seg.qseg),
                    seg.live_docs.clone(),
                )?);
            }
            list
        };

        // Offload CPU compaction onto PoolKind::Merge.
        let compaction = compact_segments_on_pool(
            &self.merge_pool,
            inputs,
            output_ulid,
            self.compaction_options.clone(),
        )
        .await?;

        let (remap, input_doc_count, staged_qseg, section_timings) = match compaction {
            CompactionResult::AllDeleted {
                remap,
                input_doc_count,
                ..
            } => (remap, input_doc_count, None, None),
            CompactionResult::Merged {
                writer,
                remap,
                input_doc_count,
                live_doc_count,
                timings,
                ..
            } => {
                let final_name = qseg_filename(output_ulid);
                let tmp_path = self.shard_dir.join(format!("{final_name}.tmp"));
                let final_path = self.shard_dir.join(&final_name);

                // Stage `.qseg.tmp` (write_to_storage calls fsync) -> rename -> fsync_dir.
                let summary = writer
                    .write_to_storage(self.io.as_ref(), &self.buf_pool, &tmp_path)
                    .await?;
                self.io.atomic_rename(&tmp_path, &final_path).await?;
                self.io.fsync_dir(&self.shard_dir).await?;

                let qseg_reader =
                    Arc::new(QsegReader::open_from_storage(self.io.as_ref(), &final_path).await?);
                let mut file_ref = summary.to_segment_file_ref_with_live_docs(live_doc_count)?;
                file_ref.qseg_filename = final_name;
                let merged_live = LiveDocs::new_all_live(output_ulid, live_doc_count)?;
                (
                    remap,
                    input_doc_count,
                    Some((final_path, file_ref, qseg_reader, merged_live)),
                    Some(*timings),
                )
            }
        };

        // Serialize publication under commit_lock.
        let _commit_guard = self.commit_lock.lock().await;
        let source_set: BTreeSet<SegmentUlid> = source_segments.iter().copied().collect();

        let (
            commit_report,
            next_meta,
            pre_commit_applied,
            late_applied,
            late_del_commit_report,
            output_segment,
            final_live_doc_count,
        ) = match staged_qseg {
            None => {
                let mut empty_live = LiveDocs::new_all_live(output_ulid, 0)?;
                let pre =
                    self.delete_queue
                        .drain_pending_and_apply(merge_id, &remap, &mut empty_live)?;
                let next_meta =
                    build_next_commit_meta(&self.state, &self.commit_manager, &source_set, None);
                let report = self
                    .commit_manager
                    .commit_next(&next_meta, &[], wal_pool, pins)
                    .await?;

                let late = {
                    let mut guard = self.state.lock().unwrap_or_else(PoisonError::into_inner);
                    let late =
                        self.delete_queue
                            .drain_and_apply(merge_id, &remap, &mut empty_live)?;
                    abort_guard.merge_id = None;
                    let shared_remap = Arc::new(remap);
                    for &ulid in source_segments {
                        guard.active_segments.remove(&ulid);
                        guard.retired_remaps.insert(ulid, Arc::clone(&shared_remap));
                    }
                    guard.last_commit = next_meta.clone();
                    late
                };

                (
                    report,
                    next_meta,
                    pre.newly_deleted,
                    late.newly_deleted,
                    None,
                    None,
                    0u32,
                )
            }
            Some((qseg_path, mut file_ref, qseg_reader, mut merged_live)) => {
                let pre = self.delete_queue.drain_pending_and_apply(
                    merge_id,
                    &remap,
                    &mut merged_live,
                )?;
                let mut new_data_files = vec![qseg_path];

                let output_ref_opt = if merged_live.live_doc_count() == 0 {
                    None
                } else {
                    if merged_live.has_deletions() {
                        merged_live.set_del_gen(1);
                        let del_summary = merged_live
                            .write_to_storage(self.io.as_ref(), &self.buf_pool, &self.shard_dir)
                            .await?;
                        file_ref.del_filename = Some(del_summary.filename);
                        file_ref.del_gen = del_summary.del_gen;
                        file_ref.live_doc_count = merged_live.live_doc_count();
                        new_data_files.push(del_summary.path);
                    }
                    Some(file_ref.clone())
                };

                let next_meta = build_next_commit_meta(
                    &self.state,
                    &self.commit_manager,
                    &source_set,
                    output_ref_opt,
                );
                let report = self
                    .commit_manager
                    .commit_next(&next_meta, &new_data_files, wal_pool, pins)
                    .await?;

                // Atomic cutover: drain remaining late deletes and swap active segments together.
                let (late, needs_followup) = {
                    let mut guard = self.state.lock().unwrap_or_else(PoisonError::into_inner);
                    let late =
                        self.delete_queue
                            .drain_and_apply(merge_id, &remap, &mut merged_live)?;
                    abort_guard.merge_id = None;
                    let shared_remap = Arc::new(remap);
                    for &ulid in source_segments {
                        guard.active_segments.remove(&ulid);
                        guard.retired_remaps.insert(ulid, Arc::clone(&shared_remap));
                    }
                    let followup = late.newly_deleted > 0;
                    if next_meta
                        .segments
                        .iter()
                        .any(|s| s.ulid().ok() == Some(output_ulid))
                    {
                        guard.active_segments.insert(
                            output_ulid,
                            ActiveSegment {
                                qseg: Arc::clone(&qseg_reader),
                                live_docs: merged_live.clone(),
                                file_ref: file_ref.clone(),
                                dirty_del: followup,
                            },
                        );
                    }
                    guard.last_commit = next_meta.clone();
                    (late, followup)
                };

                let late_report = if needs_followup {
                    let mut followup_files = Vec::new();
                    let followup_seg_opt = if merged_live.live_doc_count() == 0 {
                        None
                    } else {
                        let next_del_gen = merged_live.advance_del_gen()?;
                        let del_summary = merged_live
                            .write_to_storage(self.io.as_ref(), &self.buf_pool, &self.shard_dir)
                            .await?;
                        file_ref.del_filename = Some(del_summary.filename);
                        file_ref.del_gen = next_del_gen;
                        file_ref.live_doc_count = merged_live.live_doc_count();
                        followup_files.push(del_summary.path);
                        Some(file_ref.clone())
                    };
                    let mut drop_set = BTreeSet::new();
                    drop_set.insert(output_ulid);
                    let followup_meta = build_next_commit_meta(
                        &self.state,
                        &self.commit_manager,
                        &drop_set,
                        followup_seg_opt.clone(),
                    );
                    let rep = self
                        .commit_manager
                        .commit_next(&followup_meta, &followup_files, wal_pool, pins)
                        .await?;
                    {
                        let mut guard = self.state.lock().unwrap_or_else(PoisonError::into_inner);
                        if followup_seg_opt.is_none() {
                            guard.active_segments.remove(&output_ulid);
                        } else if let Some(seg) = guard.active_segments.get_mut(&output_ulid) {
                            seg.live_docs.set_del_gen(file_ref.del_gen);
                            seg.file_ref = file_ref.clone();
                            seg.dirty_del = false;
                        }
                        guard.last_commit = followup_meta;
                    }
                    Some(rep)
                } else {
                    None
                };

                let final_live = merged_live.live_doc_count();
                let out_seg = (final_live > 0).then_some(output_ulid);
                (
                    report,
                    next_meta,
                    pre.newly_deleted,
                    late.newly_deleted,
                    late_report,
                    out_seg,
                    final_live,
                )
            }
        };

        let _ = next_meta;
        Ok(MergeExecutionReport {
            merge_id,
            source_segments: source_segments.to_vec(),
            output_segment,
            input_doc_count,
            final_live_doc_count,
            pre_commit_queued_deletes_applied: pre_commit_applied,
            late_queued_deletes_applied: late_applied,
            commit_report,
            late_del_commit_report,
            section_timings,
        })
    }
}

fn build_next_commit_meta<S: StorageIo>(
    state: &Mutex<CoordinatorState>,
    commit_manager: &ShardCommitManager<S>,
    remove_set: &BTreeSet<SegmentUlid>,
    add_seg: Option<SegmentFileRef>,
) -> CommitMeta {
    let guard = state.lock().unwrap_or_else(PoisonError::into_inner);
    let mut segments: Vec<SegmentFileRef> = guard
        .last_commit
        .segments
        .iter()
        .filter(|s| s.ulid().is_ok_and(|u| !remove_set.contains(&u)))
        .cloned()
        .collect();
    if let Some(new_seg) = add_seg {
        segments.push(new_seg);
    }
    let next_gen = commit_manager
        .current_gen()
        .unwrap_or(0)
        .max(guard.last_commit.commit_gen)
        + 1;
    CommitMeta::new(
        next_gen,
        guard.last_commit.shard_uuid,
        guard.last_commit.primary_term,
        guard.last_commit.local_checkpoint,
        guard.last_commit.max_seq_no,
        guard.last_commit.min_wal_gen,
        segments,
    )
}

/// [`SegmentIntegrityVerifier`] wrapping [`QsegHeaderTrailerVerifier`] and additionally
/// verifying every referenced `.del` file's header CRC32C, `XXH3-64` trailer, payload invariants,
/// and exact `live_doc_count` agreement.
#[derive(Debug, Clone)]
pub struct DelAwareSegmentVerifier {
    buf_pool: Arc<AlignedBufPool>,
    inner: QsegHeaderTrailerVerifier,
}

impl DelAwareSegmentVerifier {
    /// Creates a new verifier backed by `buf_pool`.
    #[must_use]
    pub fn new(buf_pool: Arc<AlignedBufPool>) -> Self {
        let inner = QsegHeaderTrailerVerifier::new(Arc::clone(&buf_pool));
        Self { buf_pool, inner }
    }

    async fn verify_inner<S: StorageIo>(
        &self,
        io: &S,
        shard_dir: &Path,
        seg: &SegmentFileRef,
    ) -> Result<(), SegmentCorruption> {
        self.inner.verify_segment(io, shard_dir, seg).await?;
        let expected_ulid =
            seg.ulid()
                .map_err(|err| SegmentCorruption::MissingOrUnreadableFile {
                    filename: seg.qseg_filename.clone(),
                    reason: err.to_string(),
                })?;

        if let Some(del_name) = &seg.del_filename {
            let del_path = shard_dir.join(del_name);
            let (live_docs, header) = LiveDocs::read_from_storage(io, &self.buf_pool, &del_path)
                .await
                .map_err(|err| SegmentCorruption::MissingAuxiliaryFile {
                    filename: del_name.clone(),
                    reason: err.to_string(),
                })?;
            if header.ulid() != expected_ulid
                || header.doc_count != seg.doc_count
                || header.del_gen != seg.del_gen
                || live_docs.live_doc_count() != seg.live_doc_count
            {
                return Err(SegmentCorruption::MissingAuxiliaryFile {
                    filename: del_name.clone(),
                    reason: format!(
                        ".del metadata mismatch: header=(ulid={}, doc_count={}, del_gen={}, live={}), commit=(ulid={}, doc_count={}, del_gen={}, live={})",
                        header.ulid(),
                        header.doc_count,
                        header.del_gen,
                        live_docs.live_doc_count(),
                        expected_ulid,
                        seg.doc_count,
                        seg.del_gen,
                        seg.live_doc_count
                    ),
                });
            }
        } else if seg.live_doc_count != seg.doc_count {
            return Err(SegmentCorruption::MissingAuxiliaryFile {
                filename: seg.qseg_filename.clone(),
                reason: format!(
                    "segment live_doc_count ({}) < doc_count ({}) without referenced .del file",
                    seg.live_doc_count, seg.doc_count
                ),
            });
        }

        Ok(())
    }
}

impl<S: StorageIo> SegmentIntegrityVerifier<S> for DelAwareSegmentVerifier {
    fn verify_segment<'a>(
        &'a self,
        io: &'a S,
        shard_dir: &'a Path,
        seg: &'a SegmentFileRef,
    ) -> BoxFuture<'a, Result<(), SegmentCorruption>> {
        Box::pin(self.verify_inner(io, shard_dir, seg))
    }
}

/// Summary returned by [`cleanup_orphaned_merge_artifacts`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct OrphanCleanupReport {
    /// Unreferenced `.qseg`/`.qvec`/`.del`/`*.tmp` files removed during startup cleanup.
    pub removed_files: Vec<PathBuf>,
    /// Unreferenced segment artifacts retained because `pins.is_pinned` returned `true`.
    pub skipped_pinned_files: Vec<PathBuf>,
    /// `true` when `fsync_dir(shard_dir)` was executed after removals.
    pub dir_fsynced: bool,
}

/// Removes unreferenced `.qseg`, `.qvec`, `.del`, and `*.tmp` merge artifacts left in `shard_dir`
/// after a crash, respecting [`SegmentPinSet`] leases and issuing `fsync_dir(shard_dir)`.
///
/// Designed to run on shard startup immediately after `quorix_storage::recover_shard`.
pub async fn cleanup_orphaned_merge_artifacts<S: StorageIo>(
    io: &S,
    shard_dir: &Path,
    commit_meta: Option<&CommitMeta>,
    pins: &dyn SegmentPinSet,
) -> QuorixResult<OrphanCleanupReport> {
    let referenced = commit_meta.map_or_else(BTreeSet::new, CommitMeta::referenced_filenames);
    let mut entries = io.read_dir(shard_dir).await?;
    entries.sort();

    let mut report = OrphanCleanupReport::default();
    for path in entries {
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if is_orphan_temp_filename(name) {
            io.remove_file(&path).await?;
            report.removed_files.push(path);
            continue;
        }
        if !is_segment_artifact_filename(name) || referenced.contains(name) {
            continue;
        }
        if pins.is_pinned(name) {
            report.skipped_pinned_files.push(path);
        } else {
            io.remove_file(&path).await?;
            report.removed_files.push(path);
        }
    }

    if !report.removed_files.is_empty() {
        io.fsync_dir(shard_dir).await?;
        report.dir_fsynced = true;
    }

    Ok(report)
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicUsize;

    use super::*;

    fn empty_stat(field_id: u32) -> FieldMinMaxStats {
        FieldMinMaxStats {
            field_id,
            min_i64: None,
            max_i64: None,
            min_u64: None,
            max_u64: None,
            min_f64: None,
            max_f64: None,
            min_bytes: None,
            max_bytes: None,
            doc_count: 0,
        }
    }

    #[test]
    fn merge_options_default_to_one_thread_and_force_merge_uses_the_cores() {
        let defaults = CompactionOptions::default();
        assert_eq!(defaults.merge_parallelism, BACKGROUND_MERGE_PARALLELISM);
        assert!(defaults.validate().is_ok());

        let force = CompactionOptions::for_force_merge();
        assert!(force.merge_parallelism >= 1);
        assert!(force.validate().is_ok());

        let zero = CompactionOptions::default().with_merge_parallelism(0);
        assert!(matches!(
            zero.validate(),
            Err(QuorixError::IllegalArgument { .. })
        ));
        assert_eq!(
            CompactionOptions::default()
                .with_merge_parallelism(3)
                .merge_parallelism,
            3
        );
    }

    #[test]
    fn a_set_cancel_flag_stops_a_compaction_before_it_reads_anything() {
        let flag = Arc::new(AtomicBool::new(false));
        let options = CompactionOptions::default().with_cancel(Arc::clone(&flag));
        assert!(!options.is_cancelled());
        assert!(options.check_cancelled().is_ok());
        // Without inputs an uncancelled compaction fails on its arguments.
        let ulid = SegmentUlid::from_bytes([7u8; 16]);
        assert!(matches!(
            compact_segments(&[], ulid, &options),
            Err(QuorixError::IllegalArgument { .. })
        ));

        flag.store(true, AtomicOrdering::Release);
        assert!(options.is_cancelled());
        assert!(matches!(
            options.check_cancelled(),
            Err(QuorixError::TaskCancelled { .. })
        ));
        assert!(matches!(
            compact_segments(&[], ulid, &options),
            Err(QuorixError::TaskCancelled { .. })
        ));
        // Options without a flag are never cancelled.
        assert!(!CompactionOptions::default().is_cancelled());
    }

    #[test]
    fn min_max_stats_fold_equals_recording_into_one_map() {
        let mut dv = BTreeMap::new();
        record_i64_min_max(&mut dv, 1, Some(5), Some(9), 3);
        record_f64_min_max(&mut dv, 2, Some(f64::NAN), Some(1.5), 7);
        record_bytes_min_max(&mut dv, 3, Some(b"m".to_vec()), Some(b"p".to_vec()), 2);
        let mut bkd = BTreeMap::new();
        record_i64_min_max(&mut bkd, 1, Some(-4), Some(6), 11);
        record_f64_min_max(&mut bkd, 2, Some(0.5), Some(f64::NAN), 4);
        record_u64_min_max(&mut bkd, 4, Some(8), Some(80), 5);
        record_bytes_min_max(&mut bkd, 3, Some(b"a".to_vec()), Some(b"z".to_vec()), 9);

        let mut expected = BTreeMap::new();
        record_i64_min_max(&mut expected, 1, Some(5), Some(9), 3);
        record_i64_min_max(&mut expected, 1, Some(-4), Some(6), 11);
        record_f64_min_max(&mut expected, 2, Some(f64::NAN), Some(1.5), 7);
        record_f64_min_max(&mut expected, 2, Some(0.5), Some(f64::NAN), 4);
        record_bytes_min_max(
            &mut expected,
            3,
            Some(b"m".to_vec()),
            Some(b"p".to_vec()),
            2,
        );
        record_bytes_min_max(
            &mut expected,
            3,
            Some(b"a".to_vec()),
            Some(b"z".to_vec()),
            9,
        );
        record_u64_min_max(&mut expected, 4, Some(8), Some(80), 5);

        merge_min_max_stats(&mut dv, bkd);
        assert_eq!(dv, expected);
        assert_eq!(dv[&1].min_i64, Some(-4));
        assert_eq!(dv[&1].max_i64, Some(9));
        assert_eq!(dv[&1].doc_count, 11);
        assert_eq!(dv[&2].min_f64, Some(0.5));
        assert_eq!(dv[&3].min_bytes.as_deref(), Some(&b"a"[..]));
        assert_eq!(dv[&3].max_bytes.as_deref(), Some(&b"z"[..]));

        let mut into = BTreeMap::from([(9, empty_stat(9))]);
        merge_min_max_stats(&mut into, BTreeMap::new());
        assert_eq!(into.len(), 1);
    }

    #[test]
    fn section_jobs_run_once_each_within_the_thread_budget() {
        for parallelism in [1usize, 2, 4] {
            let budget = ThreadBudget::from_parallelism(parallelism);
            let ran = AtomicUsize::new(0);
            let live = AtomicUsize::new(0);
            let peak = AtomicUsize::new(0);
            let jobs: Vec<Box<dyn FnOnce() + Send + '_>> = (0..9)
                .map(|_| {
                    let (ran, live, peak) = (&ran, &live, &peak);
                    Box::new(move || {
                        let now = live.fetch_add(1, AtomicOrdering::AcqRel) + 1;
                        peak.fetch_max(now, AtomicOrdering::AcqRel);
                        std::thread::sleep(Duration::from_millis(2));
                        live.fetch_sub(1, AtomicOrdering::AcqRel);
                        ran.fetch_add(1, AtomicOrdering::AcqRel);
                    }) as Box<dyn FnOnce() + Send + '_>
                })
                .collect();
            run_section_jobs(&budget, jobs);
            assert_eq!(ran.load(AtomicOrdering::Acquire), 9);
            assert!(peak.load(AtomicOrdering::Acquire) <= parallelism);
            assert_eq!(budget.available(), budget.helper_threads());
        }
    }

    #[test]
    fn failed_section_stops_later_sections_and_reports_its_error() {
        let failed = AtomicBool::new(false);
        let mut first: Option<QuorixResult<(u32, Duration)>> = None;
        let mut second: Option<QuorixResult<(u32, Duration)>> = None;
        run_section(&failed, &mut first, || {
            Err(QuorixError::IllegalArgument {
                reason: "boom".to_owned(),
            })
        });
        run_section(&failed, &mut second, || Ok(7));
        assert!(second.is_none(), "a section after a failure must not start");
        assert!(matches!(
            take_section_error(&mut first),
            Some(QuorixError::IllegalArgument { .. })
        ));
        assert!(take_section_error(&mut second).is_none());
    }

    #[test]
    fn section_timings_display_lists_every_section() {
        let timings = MergeSectionTimings {
            parallelism: 4,
            stored_fields: Duration::from_millis(1500),
            ..MergeSectionTimings::default()
        };
        let text = timings.to_string();
        assert!(text.contains("parallelism=4"));
        assert!(text.contains("stored_fields_ms=1500.0"));
        for key in [
            "norms_ms",
            "inverted_ms",
            "doc_values_ms",
            "bkd_ms",
            "block_join_ms",
            "id_index_ms",
            "star_tree_ms",
            "sections_wall_ms",
            "total_ms",
        ] {
            assert!(text.contains(key), "missing {key} in {text}");
        }
    }
}
