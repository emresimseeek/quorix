//! Storage abstraction, [`AlignedBuf`] pool, dual-backed [`MmapSlice`], and [`StorageIo`] traits.

pub mod aligned_buf;
pub mod cache;
pub mod commit;
pub mod mmap_slice;
pub mod object_retry;
pub mod object_store_client;
pub mod reactor;
pub mod sim;
pub mod sim_object_store;
pub mod traits;
pub mod wal;

pub use aligned_buf::{
    AlignedBuf, AlignedBufPool, DEFAULT_PER_CLASS_CAPACITY, PAGE_SIZE, PoolStats, SIZE_CLASSES,
};
pub use cache::{
    AdmissionConfig, CacheClearTarget, CacheStats, DEFAULT_CACHE_SHARDS, DEFAULT_DISK_CACHE_BYTES,
    DEFAULT_MIN_HITS_TO_ADMIT, DEFAULT_SKETCH_ROWS, DEFAULT_SKETCH_WIDTH,
    FILTER_CACHE_KEY_ENCODED_LEN, FilterCacheConfig, FilterCacheKey, FrequencyAdmission,
    QuorixHybridCache, QuorixHybridCacheConfig, REQUEST_CACHE_KEY_ENCODED_LEN, RequestCacheConfig,
    RequestCacheKey, SegmentFilterCache, ShardRequestCache, decode_roaring_bitmap,
    encode_roaring_bitmap, hash_index_name,
};
pub use commit::{
    COMMIT_META_FORMAT_VERSION, COMMIT_META_HEADER_LEN, COMMIT_META_MAGIC, COMMIT_META_MIN_LEN,
    COMMIT_META_PREFIX, COMMIT_META_SUFFIX, COMMIT_META_TEMP_SUFFIX, COMMIT_META_TRAILER_LEN,
    CommitDecodeError, CommitError, CommitMeta, CommitMetaProto, CommitReport,
    DEFAULT_RETAIN_PREVIOUS_COMMITS, MAX_COMMIT_META_FILE_BYTES, MAX_COMMIT_META_PAYLOAD_BYTES,
    MAX_QSEG_FOOTER_LEN, NoPinnedSegments, ORPHAN_TEMP_SUFFIX, QSEG_FORMAT_VERSION,
    QSEG_HEADER_LEN, QSEG_MAGIC, QSEG_MIN_FILE_LEN, QSEG_TRAILER_LEN, QSEG_TRAILER_MAGIC,
    QsegHeaderTrailerVerifier, RecoveredShardState, SEGMENT_SIDECAR_SUFFIXES, SegmentCorruption,
    SegmentFileRef, SegmentIntegrityVerifier, SegmentPinSet, ShardCommitManager,
    ShardRecoveryError, commit_meta_filename, commit_meta_temp_filename, decode_commit_meta,
    encode_commit_meta, is_orphan_temp_filename, is_segment_artifact_filename,
    parse_commit_meta_filename, recover_shard, segment_sidecar_owner,
};
#[cfg(unix)]
pub use mmap_slice::advise_raw_fd;
pub use mmap_slice::{
    DiskSpace, FileAdvice, MmapSlice, ReadAdvice, advise_fd_range, available_disk_bytes,
    disk_space, fullest_volume_disk_space, sample_volume_disk_spaces,
};
pub use object_retry::{
    ObjectCancelToken, ObjectRetryPolicy, ObjectRetryStats, RetryingObjectStore,
};
pub use object_store_client::{
    CloudObjectStore, ObjectMeta, ObjectStoreBackendConfig, ObjectStoreError, PutCasMode,
    PutObjectResult, QuorixObjectStore,
};
#[cfg(unix)]
pub use reactor::{BlockingFile, BlockingStorageIo};
pub use reactor::{
    InFlightSlab, ReactorConfig, ReactorStats, ReactorStatsSnapshot, SlabFull, UringInitError,
    io_error_to_quorix, is_uring_unavailable,
};
#[cfg(target_os = "linux")]
pub use reactor::{LinuxUringFile, LinuxUringStorageIo};
#[cfg(any(target_os = "linux", target_os = "macos"))]
pub use reactor::{NativeFile, NativeStorageIo, StorageBackendKind};
pub use sim::{
    InodeId, PowerLossReport, SIM_PAGE_SIZE, SIM_SECTOR_SIZE, SIM_SECTORS_PER_PAGE, SimFaultConfig,
    SimFaultKind, SimFaultOp, SimFaultRule, SimFile, SimStorageIo, SimStorageStats,
};
pub use sim_object_store::{
    SimObjectFaultConfig, SimObjectFaultOp, SimObjectStore, SimObjectStoreStats,
};
pub use traits::{OpenFlags, RandomReadWrite, StorageIo, SyncMode};
pub use wal::{
    AcquiredWalSegment, CONT_FLAGS_MASK, ContinuationKind, DEFAULT_MAX_BATCH_OPS,
    DEFAULT_MAX_BATCH_PAYLOAD_BYTES, DEFAULT_MAX_FRAME_BYTES, DEFAULT_MAX_RECYCLED_SEGMENTS,
    DEFAULT_QUEUE_CAPACITY, DEFAULT_WAL_SEGMENT_SIZE, DecodedFrame, EncodedWalFrame, FLAG_COMP,
    FLAG_CONT_END, FLAG_CONT_MID, FLAG_CONT_START, FLAG_NONE, GroupCommitConfig, GroupCommitStats,
    GroupCommitWal, KNOWN_FLAGS_MASK, MAX_CONTINUATION_PAYLOAD_BYTES, MIN_WAL_RECORD_LEN,
    PlannedWalFrame, ReplayedEntry, RetireStats, SOURCE_CODEC_RAW_UTF8, SegmentReplayReport,
    TruncationReason, WAL_ALLOC_TEMP_PREFIX, WAL_ALLOC_TEMP_SUFFIX, WAL_BLOCK_SIZE,
    WAL_FRAME_HEADER_LEN, WAL_MAGIC, WAL_RECYCLE_PREFIX, WAL_SEGMENT_PREFIX, WAL_SEGMENT_SUFFIX,
    WAL_TRAILER_LEN, WalCodecError, WalCommitReceipt, WalCommitWaiter, WalFrameContext,
    WalFrameHeader, WalFrameLayout, WalFrameMeta, WalOpType, WalPoolStats, WalRecord,
    WalReplayError, WalReplayOptions, WalReplayReader, WalReplayResult, WalSegmentPool,
    WalSegmentPoolConfig, WalSource, WalTornTail, WalTruncation, WalWriteCursor, WalWriter, crc32c,
    crc32c_update, decode_frame, decode_records, encode_frame_into_aligned_buf,
    encode_frame_into_slice, encode_frame_to_vec, encode_records, find_seq_hole, frame_xxh3_64,
    is_wal_alloc_temp_filename, parse_wal_recycle_filename, parse_wal_segment_filename,
    replay_options_for_commit, replay_slices, replay_wal_dir, wal_alloc_temp_filename,
    wal_recycle_filename, wal_segment_filename, zero_torn_tails,
};

/// Canonical crate identifier for diagnostics and workspace checks.
pub const CRATE_NAME: &str = "quorix-storage";

/// Direct internal DAG dependencies enforced by `cargo xtask check-dag`.
pub const UPSTREAM_CRATES: &[&str] = &[quorix_common::CRATE_NAME];
