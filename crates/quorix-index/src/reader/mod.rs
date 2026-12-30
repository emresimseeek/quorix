//! `dyn`-compatible [`SegmentReader`] trait, strictly scoped FGAC reader views,
//! [`QsegSegmentReader`], and lock-free `ArcSwap` point-in-time snapshots with
//! [`SegmentPinSet`](quorix_storage::SegmentPinSet) protection.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`, zero `unsafe` blocks).

mod memory_column;
mod overlay;
mod scoped;
mod segment;
mod seq_no_column;
mod snapshot;

pub use memory_column::MemoryColumn;
pub use overlay::{OverlayColumn, OverlaySegment};
pub use scoped::{
    MaskedDict, MaskedDictCache, ScopedBkdNdReader, ScopedBkdReader, ScopedDenseBitset,
    ScopedDocValues, ScopedIdIndex, ScopedIdIndexIter, ScopedPositions, ScopedPositionsReader,
    ScopedPostingCursor, ScopedPostings, ScopedSparsePostingCursor, ScopedStarTree, ScopedTermDict,
    ScopedTermDictIter, ScopedVectorReader, ValueMask,
};
pub use segment::{DlsBitsetProvider, QsegSegmentReader, SegmentReader};
pub use snapshot::{
    ShardReaderManager, ShardReaderPinSet, ShardReaderSnapshot, SnapshotGuard, SnapshotSegment,
};
