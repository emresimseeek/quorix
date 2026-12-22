//! Section 7 `STORED_FIELDS`: codec-tagged LZ4/Zstd compressed `_source` blocks and async
//! batched `fetch_stored_sources`.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`). Never uses `mmap`.

pub mod format;
pub(crate) mod lz4_block;
pub mod reader;
pub mod shared_dict;
pub mod writer;
pub(crate) mod zstd_ctx;

pub use format::{
    BLOCK_INDEX_ENTRY_LEN, BlockIndexEntry, DEFAULT_LZ4_DICT_BLOCK_TARGET_BYTES,
    DEFAULT_LZ4_DICT_BYTES, DEFAULT_LZ4_DICT_MIN_RAW_BYTES, DEFAULT_LZ4_DICT_TRAINING_BYTES,
    DEFAULT_MAX_UNCOMPRESSED_BLOCK_BYTES, DEFAULT_STORED_BLOCK_TARGET_BYTES,
    DEFAULT_ZSTD_DICT_BLOCK_TARGET_BYTES, DEFAULT_ZSTD_DICT_BYTES, DEFAULT_ZSTD_DICT_LEVEL,
    DEFAULT_ZSTD_DICT_MAX_SAMPLES, DEFAULT_ZSTD_DICT_MIN_RAW_BYTES,
    DEFAULT_ZSTD_DICT_TRAINING_BYTES, DEFAULT_ZSTD_LEVEL, FLUSH_ZSTD_DICT_LEVEL,
    MAX_ZSTD_DICT_BYTES, MERGE_ZSTD_DICT_LEVEL, SOURCE_CODEC_ABSENT, SOURCE_CODEC_RAW_UTF8,
    STORED_FIELDS_FORMAT_VERSION, STORED_FIELDS_HEADER_LEN, STORED_FIELDS_MAGIC, SourceCodecTag,
    StoredCompressionCodec, StoredFieldsError, StoredFieldsHeader, ZSTD_DICT_HEADER_LEN,
};
pub use reader::{
    StoredFetchStats, StoredFieldsIndex, StoredFieldsReader, for_each_source_in_section,
};
pub use shared_dict::{
    DRIFT_FACTOR, DictLease, SharedStoredDict, StoredDictCache, TrainTicket,
    section_zstd_dictionary,
};
pub use writer::{StoredFieldsConfig, StoredFieldsWriter, StoredSectionStats};
