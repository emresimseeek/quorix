//! Per-thread lock-free DWPT indexing buffer, 80% auto-flush controller, Lucene 10 `SmallFloat`
//! length norms, `.qseg` v1.2 flush sink, and sharded `LiveVersionMap`.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`).

pub mod buffer;
pub mod flush;
pub mod norms;
pub mod pool;
pub mod version_map;

pub use buffer::{
    BkdPointBuffer, DocValuesColumn, DwptBuffer, DwptDocument, DwptFieldKind, DwptFieldValue,
    FieldBuffer, FielddataFilter, KeywordDocValues, NestedChild, NumericDocValues,
    SaytSubfieldConfig, StoredSourceArena, TermDecodeEvent, TermDictArena, TermEntry,
    TextFieldOptions,
};
pub use flush::{
    DwptFlushSink, FlushedBatchCallback, FlushedBatchSource, FlushedSegmentInfo,
    NORMS_DIR_ENTRY_LEN, NORMS_HEADER_LEN, NORMS_SECTION_MAGIC, NORMS_SECTION_VERSION,
    NormsSectionReader, QsegFlushSink, QsfzSectionReader, STORED_FIELDS_HEADER_LEN,
    STORED_FIELDS_LZ4_BLOCK_TARGET_BYTES, STORED_FIELDS_LZ4_DIR_ENTRY_LEN,
    STORED_FIELDS_LZ4_HEADER_LEN, STORED_FIELDS_LZ4_MAGIC, STORED_FIELDS_LZ4_VERSION,
    STORED_FIELDS_SECTION_MAGIC, STORED_FIELDS_SECTION_VERSION,
    STORED_FIELDS_ZSTD_BLOCK_TARGET_BYTES, STORED_FIELDS_ZSTD_LEVEL, STORED_FIELDS_ZSTD_MAGIC,
    StoredFieldsSectionReader, build_qseg_writer, decode_norms_bytes, encode_norms_section,
    encode_stored_fields_lz4, encode_stored_fields_qstf, encode_stored_fields_qstf_shared,
    encode_stored_fields_section, encode_stored_fields_zstd, maybe_compress_norms_zstd,
};
pub use norms::{
    BYTE4_TO_INT_LUT, SMALL_FLOAT_MAX_INT4, SMALL_FLOAT_NUM_FREE_VALUES, byte4_to_int, int_to_byte4,
};
pub use pool::{
    DEFAULT_FLUSH_THRESHOLD_RATIO, DEFAULT_MAX_ACTIVE_DWPTS, DwptPool, DwptPoolConfig,
    DwptPoolStats, IndexOpResult, NodeFlushPermit, NodeWriteBudget, ReplicatedStamp,
    ResolvedRealtimeRead, WriteScope,
};
pub use version_map::{
    CommittedWrite, ConcurrencyCheck, DEFAULT_VERSION_MAP_SHARDS, DeleteOpResult, DeleteResultKind,
    DocOpType, FLUSH_DOC_BATCH, IndexResultKind, LiveVersionEntry, LiveVersionMap,
    MAX_VERSION_MAP_SHARDS, PublishedIdLookup, PublishedVersion, SegmentSwap, TombstoneRef,
    VersionMapCounts, VersionType,
};
