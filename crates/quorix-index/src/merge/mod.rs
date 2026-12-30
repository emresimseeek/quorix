//! `.del` tombstones, [`MergeDeleteQueue`], [`TieredMergePolicy`], multi-section `.qseg`
//! compaction, [`ShardMergeCoordinator`], and startup orphan cleanup.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`, zero `unsafe` blocks).

#![deny(unsafe_code)]

pub mod delete_queue;
mod dv_merge;
mod kway;
pub mod live_docs;
pub mod merger;
pub mod policy;
#[cfg(test)]
mod policy_sim;

pub use delete_queue::{
    DELETED_DOC_ID, DocIdRemap, DrainApplyReport, MergeDeleteQueue, MergeDeleteQueueStats, MergeId,
};
pub use live_docs::{
    DEL_DENSE_ALIGN_BYTES, DEL_DENSE_ALIGN_WORDS, DEL_FILENAME_PREFIX, DEL_FILENAME_SUFFIX,
    DEL_FORMAT_VERSION, DEL_HEADER_LEN, DEL_MAGIC, DEL_MIN_FILE_LEN, DEL_SPARSE_THRESHOLD_DENOM,
    DEL_TEMP_FILENAME_SUFFIX, DEL_TRAILER_LEN, DelEncoding, DelError, DelHeader, DelWriteSummary,
    LiveDocs, MAX_DEL_FILE_BYTES, del_filename, del_temp_filename, dense_payload_bytes,
    parse_del_filename, select_del_encoding,
};
pub use merger::{
    ActiveSegmentSnapshot, BACKGROUND_MERGE_PARALLELISM, CompactionOptions, CompactionResult,
    DelAwareSegmentVerifier, DeleteApplyOutcome, MergeExecutionReport, MergePoolHandle,
    MergeSectionTimings, MergeSegmentInput, OrphanCleanupReport, ShardMergeCoordinator,
    cleanup_orphaned_merge_artifacts, compact_segments, compact_segments_on_pool,
    compact_segments_sorted,
};
pub use policy::{
    BACKGROUND_MAX_MERGED_SEGMENT_BYTES, BACKGROUND_SEGMENTS_PER_TIER, DEFAULT_DELETES_PCT_ALLOWED,
    DEFAULT_FLOOR_SEGMENT_BYTES, DEFAULT_LARGE_VECTOR_RECLAIM_RATIO, DEFAULT_MAX_MERGE_AT_ONCE,
    DEFAULT_MAX_MERGED_SEGMENT_BYTES, DEFAULT_RECLAIM_DELETES_WEIGHT, DEFAULT_SEGMENTS_PER_TIER,
    DEFAULT_SMALL_VECTOR_RECLAIM_RATIO, LARGE_VECTOR_SEGMENT_THRESHOLD,
    MAX_LARGE_VECTOR_RECLAIM_RATIO, MIN_BACKGROUND_MAX_MERGED_SEGMENT_BYTES,
    MIN_LARGE_VECTOR_RECLAIM_RATIO, MergeCandidate, SegmentMergeInfo, TieredMergeConfig,
    TieredMergePolicy, VectorDeleteReclaimPolicy, background_max_merged_segment_bytes,
};
