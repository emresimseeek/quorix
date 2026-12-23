//! `dyn`-compatible [`SegmentReader`] trait, strictly scoped FGAC reader views,
//! [`QsegSegmentReader`], and lock-free `ArcSwap` point-in-time snapshots with
//! [`SegmentPinSet`](quorix_storage::SegmentPinSet) protection.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`, zero `unsafe` blocks).

mod scoped;
mod segment;
mod seq_no_column;
mod snapshot;

pub use scoped::{
    ScopedBkdNdReader, ScopedBkdReader, ScopedDenseBitset, ScopedDocValues, ScopedIdIndex,
    ScopedIdIndexIter, ScopedPositions, ScopedPositionsReader, ScopedPostingCursor, ScopedPostings,
    ScopedSparsePostingCursor, ScopedStarTree, ScopedTermDict, ScopedTermDictIter,
    ScopedVectorReader, ValueMask,
};
pub use segment::{DlsBitsetProvider, QsegSegmentReader, SegmentReader};
pub use snapshot::{
    ShardReaderManager, ShardReaderPinSet, ShardReaderSnapshot, SnapshotGuard, SnapshotSegment,
};
