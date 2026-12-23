//! Engine-level writes that this node cannot run because it is not the primary of the index.
//!
//! A single write of the engine (by-query, reindex, an ingest pipeline that sends a document
//! elsewhere) goes through the replication hook, which refuses it on a node that is not the
//! active primary. The refusal comes before anything was executed, so the write may be given to
//! the node that is the primary, with the same preconditions.

use std::sync::Arc;

use quorix_common::{QuorixError, QuorixResult, ReplicationFault};

use crate::engine::{SingleNodeEngine, WriteOptions, WriteOutcome};

/// One write that the engine hands to another node.
#[derive(Debug, Clone, Copy)]
pub struct RemoteWrite<'a> {
    /// Index, alias or data stream the caller wrote to.
    pub index: &'a str,
    /// Document id; `None` for a generated one.
    pub id: Option<&'a str>,
    /// Source of an index or create; `None` for a delete.
    pub source: Option<&'a [u8]>,
    /// Options of the write.
    pub opts: &'a WriteOptions,
}

/// Runs a [`RemoteWrite`] on the primary of its index.
pub trait RemoteWriter: Send + Sync {
    /// Sends the write and waits for the answer. Called on an engine thread, outside all locks.
    fn write(&self, write: &RemoteWrite<'_>) -> QuorixResult<WriteOutcome>;
}

/// `true` for the refusal of a node that is not the primary or holds no copy: nothing was
/// executed.
pub(crate) fn not_executed(err: &QuorixError) -> bool {
    matches!(
        err,
        QuorixError::Replication {
            fault: ReplicationFault::NotPrimary,
            ..
        } | QuorixError::NoLocalCopy { .. }
    )
}

impl SingleNodeEngine {
    /// Installs the writer that sends writes to the primary. May be called once.
    pub fn set_remote_writer(&self, writer: Arc<dyn RemoteWriter>) -> QuorixResult<()> {
        self.remote_writer
            .set(writer)
            .map_err(|_| QuorixError::IllegalState {
                reason: "a remote writer is installed already".to_owned(),
            })
    }

    /// Gives a write that this node refused as non-primary to the node that is the primary.
    /// Any other outcome, and a write that carries an ingest pipeline of its own (the wire
    /// message has none), is returned as it is.
    pub(crate) fn reroute_refused(
        &self,
        outcome: QuorixResult<WriteOutcome>,
        write: &RemoteWrite<'_>,
    ) -> QuorixResult<WriteOutcome> {
        match (&outcome, self.remote_writer.get()) {
            (Err(err), Some(writer)) if not_executed(err) && write.opts.pipeline.is_none() => {
                writer.write(write)
            }
            _ => outcome,
        }
    }
}
