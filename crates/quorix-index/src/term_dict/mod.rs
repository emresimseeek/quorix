//! Section 1 (`TERM_DICT_FST`) prefix FST and 64B-aligned BlockTree suffix blocks
//!.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`).

pub mod format;
pub mod reader;
pub mod writer;

pub use format::{
    DEFAULT_MAX_BLOCK_TERMS, DEFAULT_MIN_BLOCK_TERMS, FieldTermStats, KNOWN_TERM_FLAGS_MASK,
    TERM_DICT_BLOCK_ALIGN, TERM_DICT_DIR_ENTRY_LEN, TERM_DICT_FORMAT_VERSION, TERM_DICT_HEADER_LEN,
    TERM_DICT_MAGIC, TERM_FLAG_HAS_FREQS, TERM_FLAG_HAS_OFFSETS, TERM_FLAG_HAS_POSITIONS,
    TermDictConfig, TermDictError, TermDictFieldDirEntry, TermDictHeader, TermMeta,
};
pub use reader::{
    DEFAULT_QTD2_CHUNK_CACHE_BYTES, FieldTermDictReader, TermDictCaches, TermDictIter,
    TermDictSectionReader,
};
pub use writer::{
    FieldWriteSummary, TermDictFieldWriter, TermDictSectionWriter, TermDictWriteSummary,
};
