//! Section 4 (`DOC_VALUES`) 64B-aligned columnar numeric, date, and boolean Doc Values
//!.
//!
//! # Container Layout (`QDV1`)
//! - Fixed 32B Little-Endian [`DocValuesSectionHeader`] with CRC32C over bytes `0..24`.
//! - Sorted 40B [`FieldColumnDirEntry`] directory keyed by `field_id` (reserving
//!   [`ColumnKind::SortedKeyword`] = `10`).
//! - 64B-aligned column payloads split into 4096-doc blocks (`4 × 1024-doc` micro-batches).
//! - Per-block presence tracking: `ALL_PRESENT` (0 B), `ALL_MISSING` (0 B), or 64B-aligned
//!   512B `BITMAP` (`[u64; 64]`).
//! - Single-valued blocks store dense `block_docs`-entry arrays with placeholder missing slots
//!   masked by `BITMAP`, enabling O(1) lookup and branchless 1024-doc SIMD range evaluation over
//!   `GCD_FOR_BP` quotients without prefix-popcount indirection.
//! - Multi-valued blocks (`FIELD_INFOS.multi_valued == true`) store `SIMD-BP128` per-doc value
//!   counts plus 64B-aligned 4096-value flat sub-blocks encoded with the same 4 codecs
//!   (`CONST`, `GCD_FOR_BP`, `TABLE_DICT`, `RAW_64B`).
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`).

pub mod format;
pub mod numeric;
pub mod presence;
pub mod reader;
pub mod sorted_keyword;
pub mod writer;

pub use format::{
    BP128_CHUNKS_PER_BLOCK, ColumnKind, DOC_VALUES_ALIGN, DOC_VALUES_BLOCK_DOCS,
    DOC_VALUES_FORMAT_VERSION, DOC_VALUES_HEADER_LEN, DOC_VALUES_MAGIC, DocValuesError,
    DocValuesSectionHeader, FIELD_COLUMN_DIR_ENTRY_LEN, FieldColumnDirEntry,
    MULTI_VALUED_BLOCK_HEADER_LEN, MultiValuedBlockHeader, NUMERIC_BLOCK_HEADER_LEN,
    NumericBlockHeader, NumericEncoding, PRESENCE_BITMAP_BYTES, PRESENCE_BITMAP_WORDS,
    SUB_BATCHES_PER_BLOCK, TABLE_DICT_MAX_LEN, padded_offset_table_bytes, table_dict_max_bit_width,
};
pub use numeric::{
    compute_i64_gcd_quotient_bounds, compute_u64_gcd_quotient_bounds, gcd_u64, gcd_u128,
};
pub use presence::{PresenceBitmap, PresenceKind, PresenceSlice, valid_doc_mask_1024};
pub use reader::{
    DocValuesIter, DocValuesSectionReader, NumericColumnReader, NumericWindowBounds,
    TwoBucketCounts, WindowRangeRelation, decode_doc_values_bytes,
};
pub use sorted_keyword::{
    FRONT_CODE_BLOCK_SIZE, FRONT_CODED_DICT_FORMAT_VERSION, FRONT_CODED_DICT_HEADER_LEN,
    FRONT_CODED_DICT_MAGIC, FrontCodedDict, FrontCodedDictHeader, ORDINAL_BLOCK_HEADER_LEN,
    OrdinalBlockHeader, OrdinalEncoding, SORTED_KEYWORD_FORMAT_VERSION, SORTED_KEYWORD_HEADER_LEN,
    SORTED_KEYWORD_MAGIC, SortedKeywordColumnHeader, SortedKeywordColumnReader,
    SortedKeywordDictIter, encode_front_coded_dict,
};
pub use sorted_keyword::{FrontCodedDictBuilder, KeywordDictionary, MISSING_KEYWORD_ORDINAL};
pub use writer::{
    ColumnBlockStream, ColumnWriteStats, DOC_VALUES_ZSTD_HEADER_LEN, DOC_VALUES_ZSTD_LEVEL,
    DOC_VALUES_ZSTD_MAGIC, DOC_VALUES_ZSTD_VERSION, DocValuesSectionWriter, DocValuesWriteSummary,
    maybe_compress_doc_values_zstd,
};
