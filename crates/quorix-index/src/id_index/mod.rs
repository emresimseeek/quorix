//! Section 10 `ID_PRIMARY_INDEX` SIMD Split-Block Bloom Filter, striped `docIdLock`,
//! and URL-safe Base64 `FlakeID` auto-ID fast-path.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`).

pub mod bloom;
pub mod doc_lock;
pub mod flake_id;
pub mod section;

use std::error::Error;
use std::fmt;

use quorix_common::QuorixError;

use crate::qseg::{MAX_QSEG_DOC_COUNT, QsegError};

pub use bloom::{
    AtomicSummaryBloom, BLOOM_BLOCK_BITS, BLOOM_BLOCK_BYTES, BloomBlock,
    DEFAULT_BLOOM_BITS_PER_KEY, SBBF_SALT, SplitBlockBloomBuilder, SplitBlockBloomFilter,
    SplitBlockBloomView, hash_doc_id,
};
pub use doc_lock::{
    DEFAULT_DOC_LOCK_STRIPES, DocIdLockGuard, DocIdLockTable, DocIdMultiLockGuard,
    MAX_DOC_LOCK_STRIPES,
};
pub use flake_id::{
    DocumentId, FLAKE_ID_BYTES, FLAKE_ID_ENCODED_LEN, FlakeId, FlakeIdGenerator, IdWritePath,
    IdWriteResolution,
};
pub use section::{
    ID_ENTRY_WIRE_LEN, ID_PRIMARY_INDEX_FORMAT_VERSION, ID_PRIMARY_INDEX_HEADER_LEN,
    ID_PRIMARY_INDEX_MAGIC, IdEntry, IdLookupResult, IdPrimaryIndexHeader, IdPrimaryIndexIter,
    IdPrimaryIndexReader, IdPrimaryIndexWriter, SortedIdTable,
};
pub(crate) use section::{
    encode_id_winners_to_section_file, encode_id_winners_to_section_file_with_remaps,
};

/// Structured errors returned by `ID_PRIMARY_INDEX`, Bloom filter, `docIdLock`, and `FlakeId`
/// operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IdIndexError {
    /// Requested Bloom filter `bits_per_key` was zero.
    InvalidBitsPerKey {
        /// Invalid bits-per-key value supplied by the caller.
        bits_per_key: u8,
    },
    /// Requested `docIdLock` stripe count was zero, not a power of two, or exceeded `max`.
    InvalidStripeCount {
        /// Requested number of stripes.
        requested: usize,
        /// Maximum allowed number of stripes.
        max: usize,
    },
    /// Document ordinal exceeded [`MAX_QSEG_DOC_COUNT`] (`i32::MAX`).
    DocIdExceedsLimit {
        /// Invalid document ordinal.
        doc_id: u32,
    },
    /// Supplied document `_id` was empty.
    EmptyDocumentId,
    /// Two entries in [`IdPrimaryIndexWriter`] shared the same `_id`.
    DuplicateId {
        /// Conflicting `_id` string.
        id: String,
    },
    /// Checked integer arithmetic overflowed while computing a Bloom or Section 10 layout.
    LayoutOverflow {
        /// Short description of the overflowing calculation.
        reason: &'static str,
    },
    /// Input string failed canonical 20-character URL-safe Base64 `FlakeId` validation.
    InvalidFlakeId {
        /// Human-readable validation failure description.
        reason: String,
    },
    /// Segment did not contain Section 10 ([`crate::qseg::SectionKind::IdPrimaryIndex`]).
    SectionMissing,
    /// Error propagated from `.qseg` writer/reader operations.
    Qseg(QsegError),
    /// Serialized Bloom filter byte length was not a multiple of [`BLOOM_BLOCK_BYTES`].
    InvalidBloomBytes {
        /// Actual byte length observed.
        len: usize,
        /// Required block size in bytes (`64`).
        block_bytes: usize,
    },
    /// Section 10 binary layout, header, offsets, padding, or entry payload was malformed.
    CorruptSection {
        /// Human-readable corruption description.
        reason: String,
    },
}

impl fmt::Display for IdIndexError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidBitsPerKey { bits_per_key } => {
                write!(
                    f,
                    "invalid Bloom bits_per_key ({bits_per_key}): must be >= 1"
                )
            }
            Self::InvalidStripeCount { requested, max } => write!(
                f,
                "invalid docIdLock stripe count ({requested}): must be a power of two in 1..={max}"
            ),
            Self::DocIdExceedsLimit { doc_id } => write!(
                f,
                "doc_id ({doc_id}) exceeds i32::MAX ({MAX_QSEG_DOC_COUNT})"
            ),
            Self::EmptyDocumentId => f.write_str("if _id is specified it must not be empty"),
            Self::DuplicateId { id } => {
                write!(f, "duplicate document _id '{id}' in ID_PRIMARY_INDEX")
            }
            Self::LayoutOverflow { reason } => write!(f, "ID_PRIMARY_INDEX overflow: {reason}"),
            Self::InvalidFlakeId { reason } => write!(f, "invalid FlakeId: {reason}"),
            Self::SectionMissing => {
                f.write_str(".qseg section 'ID_PRIMARY_INDEX' is not present in bundle")
            }
            Self::Qseg(err) => err.fmt(f),
            Self::InvalidBloomBytes { len, block_bytes } => write!(
                f,
                "invalid Bloom filter byte length ({len}): must be a multiple of {block_bytes}"
            ),
            Self::CorruptSection { reason } => write!(f, "corrupt ID_PRIMARY_INDEX: {reason}"),
        }
    }
}

impl Error for IdIndexError {}

impl From<QsegError> for IdIndexError {
    fn from(err: QsegError) -> Self {
        Self::Qseg(err)
    }
}

impl From<IdIndexError> for QuorixError {
    fn from(err: IdIndexError) -> Self {
        match err {
            IdIndexError::InvalidBitsPerKey { .. }
            | IdIndexError::InvalidStripeCount { .. }
            | IdIndexError::DocIdExceedsLimit { .. }
            | IdIndexError::EmptyDocumentId
            | IdIndexError::DuplicateId { .. }
            | IdIndexError::LayoutOverflow { .. }
            | IdIndexError::InvalidFlakeId { .. }
            | IdIndexError::SectionMissing => Self::IllegalArgument {
                reason: err.to_string(),
            },
            IdIndexError::Qseg(qseg_err) => Self::from(qseg_err),
            IdIndexError::InvalidBloomBytes { .. } | IdIndexError::CorruptSection { .. } => {
                Self::StorageCorruption {
                    reason: err.to_string(),
                    caused_by: None,
                }
            }
        }
    }
}
