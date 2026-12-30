//! 4KB sector-aligned `O_DIRECT` WAL frame codec, CRC32C, contextual `XXH3-64`, replay reader,
//! recycled segment pool, and lock-free MPSC group-commit writer.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`).

#![deny(unsafe_code)]

pub mod codec;
pub mod crc32c;
pub mod group_commit;
pub mod reader;
pub mod segment_pool;
#[cfg(test)]
pub(crate) mod test_io;

pub use codec::{
    CONT_FLAGS_MASK, ContinuationKind, DEFAULT_WAL_SEGMENT_SIZE, DecodedFrame, EncodedWalFrame,
    FLAG_COMP, FLAG_CONT_END, FLAG_CONT_MID, FLAG_CONT_START, FLAG_NONE, KNOWN_FLAGS_MASK,
    MAX_CONTINUATION_PAYLOAD_BYTES, MIN_WAL_RECORD_LEN, PlannedWalFrame, SOURCE_CODEC_RAW_UTF8,
    WAL_BLOCK_SIZE, WAL_FRAME_HEADER_LEN, WAL_MAGIC, WAL_TRAILER_LEN, WalCodecError,
    WalFrameContext, WalFrameHeader, WalFrameLayout, WalFrameMeta, WalOpType, WalRecord, WalSource,
    WalWriteCursor, decode_frame, decode_records, encode_frame_into_aligned_buf,
    encode_frame_into_slice, encode_frame_to_vec, encode_records, frame_xxh3_64,
};
pub use crc32c::{crc32c, crc32c_update};
pub use group_commit::{
    DEFAULT_MAX_BATCH_OPS, DEFAULT_MAX_BATCH_PAYLOAD_BYTES, DEFAULT_MAX_FRAME_BYTES,
    DEFAULT_QUEUE_CAPACITY, GroupCommitConfig, GroupCommitStats, GroupCommitWal, WalCommitReceipt,
    WalCommitWaiter, WalWriter,
};
pub use reader::{
    ReplayedEntry, SegmentReplayReport, TruncationReason, WalReplayError, WalReplayOptions,
    WalReplayReader, WalReplayResult, WalTornTail, WalTruncation, find_seq_hole,
    replay_options_for_commit, replay_slices,
};
pub use segment_pool::{
    AcquiredWalSegment, DEFAULT_MAX_RECYCLED_SEGMENTS, RetireStats, WAL_ALLOC_TEMP_PREFIX,
    WAL_ALLOC_TEMP_SUFFIX, WAL_RECYCLE_PREFIX, WAL_SEGMENT_PREFIX, WAL_SEGMENT_SUFFIX,
    WalPoolStats, WalSegmentPool, WalSegmentPoolConfig, is_wal_alloc_temp_filename,
    parse_wal_recycle_filename, parse_wal_segment_filename, replay_wal_dir,
    wal_alloc_temp_filename, wal_recycle_filename, wal_segment_filename, zero_torn_tails,
};
