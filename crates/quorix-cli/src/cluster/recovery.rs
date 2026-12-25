//! Recovery of a copy: the source on the primary and the driver on the node that recovers.
//!
//! - The source ([`RecoveryService`], in `recovery_source`) pins a commit, serves its files, and
//!   after a check of the checkpoints with writes blocked for a moment commits `CopyStarted`.
//!   Sources are released on success, failure, a term change and after [`SOURCE_IDLE_EXPIRY`]
//!   without a call.
//! - The driver ([`RecoveryDriver`], in `recovery_driver`) recovers every copy that the state
//!   wants on this node: at most `cluster.routing.allocation.node_concurrent_recoveries` at a
//!   time, none while `cluster.routing.allocation.enable` forbids it, throttled by
//!   `indices.recovery.max_bytes_per_sec`. Every error drops the new directory and starts again
//!   after a backoff from [`BACKOFF_MIN`] to [`BACKOFF_MAX`] while the state still wants the copy
//!   here. A copy whose install failed after the directory swap has no shard in the engine and is
//!   started again the same way.
//! - [`RecoveryDriver::progress`] is what `_cat/recovery` and `_recovery` read for the copies
//!   that recover on this node.

use std::time::Duration;

use quorix_common::IndexUuid;

pub use super::recovery_driver::RecoveryDriver;
pub use super::recovery_source::RecoveryService;

/// A source that sees no call for this long is released.
pub const SOURCE_IDLE_EXPIRY: Duration = Duration::from_secs(300);
/// Shortest wait before a failed recovery starts again.
pub const BACKOFF_MIN: Duration = Duration::from_secs(1);
/// Longest wait before a failed recovery starts again.
pub const BACKOFF_MAX: Duration = Duration::from_secs(60);

/// Settings of recoveries on this node.
#[derive(Debug, Clone)]
pub struct RecoverySettings {
    /// `cluster.routing.allocation.node_concurrent_recoveries` (default 2).
    pub node_concurrent_recoveries: usize,
    /// `indices.recovery.max_bytes_per_sec` (default 40 MiB); `None` is unlimited (`0` or `-1`).
    pub max_bytes_per_sec: Option<u64>,
    /// Bytes of one `recovery.read`.
    pub chunk_bytes: u32,
    /// Files fetched at the same time by one recovery.
    pub parallel_files: usize,
}

impl Default for RecoverySettings {
    fn default() -> Self {
        Self {
            node_concurrent_recoveries: 2,
            max_bytes_per_sec: Some(40 * 1024 * 1024),
            chunk_bytes: super::repl_wire::MAX_READ_BYTES,
            parallel_files: 2,
        }
    }
}

/// Where a recovery is, for `_cat/recovery` and `_recovery`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RecoveryStageKind {
    /// Waiting for a free slot or for the backoff.
    Queued,
    /// Asking the primary to start.
    Init,
    /// Fetching files.
    Files,
    /// Applying the buffered operations and checking with the primary.
    Translog,
    /// Finishing.
    Finalize,
    /// Done.
    Done,
}

/// Progress of one recovery.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecoveryProgress {
    /// Index being recovered.
    pub uuid: IndexUuid,
    /// Shard unit being recovered (`0` for a whole index).
    pub shard: u32,
    /// Index name.
    pub index: String,
    /// Stage.
    pub stage: RecoveryStageKind,
    /// Files to fetch.
    pub files_total: u64,
    /// Files fetched.
    pub files_done: u64,
    /// Bytes to fetch.
    pub bytes_total: u64,
    /// Bytes fetched.
    pub bytes_done: u64,
    /// Number of tries so far.
    pub attempt: u32,
}
