//! `O_DIRECT`-only `.qvec` file format with fixed 4KB sector FP16/FP32 packing
//!.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`, zero `unsafe` blocks).

pub mod format;
pub mod reader;
pub mod writer;

pub use format::{
    MAX_QVEC_FOOTER_LEN, QVEC_EMPTY_NEIGHBOR, QVEC_FIELD_META_LEN, QVEC_FOOTER_HEADER_LEN,
    QVEC_FOOTER_MAGIC, QVEC_FORMAT_VERSION, QVEC_HEADER_LEN, QVEC_MAGIC, QVEC_MAX_DOC_ID,
    QVEC_MIN_FILE_LEN, QVEC_SECTOR_SIZE, QVEC_TRAILER_LEN, QVEC_TRAILER_MAGIC, QvecFieldMeta,
    QvecFooter, QvecFormatError, QvecHeader, QvecNodeRecord, QvecSectorLayout, QvecTrailer,
    QvecVectorEncoding,
};
pub use reader::{QvecReadBatchStats, QvecReader};
pub use writer::{QvecFieldInput, QvecWriteSummary, QvecWriter};
