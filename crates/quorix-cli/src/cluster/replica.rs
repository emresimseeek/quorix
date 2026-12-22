//! The copy side of replication.
//!
//! [`ReplicaService`] answers the calls that another node makes to a copy it holds:
//!
//! - `replica.apply`: wait until the applied state has `state_version` (bounded by the deadline
//!   of the call), refuse lower terms (`FaultKind::StalePrimaryTerm` with both terms), then
//!   apply on a blocking thread. During recovery the engine buffers the operations and the answer
//!   has `buffered = true` and checkpoints of `-1`, which is no acknowledgement of an in-sync
//!   copy. A missing mapping waits for the next state and repeats within the deadline. The
//!   global checkpoint of the request is set after the apply. Applying is bounded: a fixed
//!   number of batches at a time, and the bytes of the batches that this node holds count
//!   against the in-flight request breaker.
//! - `replica.checkpoints` (promotion): raise the term, which waits for the applies that run,
//!   and answer with the checkpoints.
//! - `replica.ops` (promotion and recovery): the operations above a sequence number, in pages of
//!   `max_bytes`; `OpsNotRetained` as a fault.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use quorix_common::{
    BreakerKind, IndexUuid, MemoryReservation, QuorixError, QuorixResult, ReplicationFault,
};
use quorix_http::{ReplicatedOp, SingleNodeEngine};
use tokio::sync::Semaphore;
use tokio::time::Instant;

use super::core::ClusterCore;
use super::repl_wire::{
    ApplyReply, ApplyRequest, CheckpointsReply, CheckpointsRequest, IndexRef, OpsReply,
    OpsRequest, ops_from_wire, ops_to_wire,
};
use super::replica_apply::{
    ApplyJob, EngineApplier, apply_with_state, wait_for_version,
};

/// Largest page of `replica.ops` whatever the caller asks for.
const MAX_OPS_PAGE_BYTES: u64 = 32 * 1024 * 1024;

/// Limits of the copy side.
#[derive(Debug, Clone)]
pub struct ReplicaLimits {
    /// Batches that are applied at the same time on this node.
    pub concurrent_applies: usize,
    /// Bytes of batches that this node holds while they wait for a state or a free slot or are
    /// applied.
    pub waiting_bytes: usize,
}

impl Default for ReplicaLimits {
    fn default() -> Self {
        Self {
            concurrent_applies: 4,
            waiting_bytes: 128 * 1024 * 1024,
        }
    }
}

/// Bytes a batch holds: counted against the limit of the service and against the breaker of
/// in-flight requests, and given back when dropped.
struct Held {
    counter: Arc<AtomicUsize>,
    bytes: usize,
    _reservation: MemoryReservation,
}

impl Drop for Held {
    fn drop(&mut self) {
        self.counter.fetch_sub(self.bytes, Ordering::AcqRel);
    }
}

/// Answers the calls to the copies of this node.
pub struct ReplicaService {
    pub core: Arc<ClusterCore>,
    pub engine: Arc<SingleNodeEngine>,
    pub limits: ReplicaLimits,
    slots: Arc<Semaphore>,
    held: Arc<AtomicUsize>,
    applier: Arc<EngineApplier>,
}

fn bad_request(reason: impl Into<String>) -> QuorixError {
    QuorixError::IllegalArgument {
        reason: reason.into(),
    }
}

fn index_uuid(index: Option<&IndexRef>) -> QuorixResult<IndexUuid> {
    index
        .ok_or_else(|| bad_request("the message names no index"))?
        .uuid()
        .map_err(|err| bad_request(err.to_string()))
}

/// Cuts `ops` (in sequence order) into a page of at most `max_bytes` (one operation at least)
/// and says whether operations are left.
fn page_of(mut ops: Vec<ReplicatedOp>, max_bytes: u64) -> (Vec<ReplicatedOp>, bool) {
    let limit = usize::try_from(max_bytes.clamp(1, MAX_OPS_PAGE_BYTES)).unwrap_or(usize::MAX);
    let mut bytes = 0usize;
    let mut keep = 0usize;
    for op in &ops {
        let size = op.heap_bytes();
        if keep > 0 && bytes.saturating_add(size) > limit {
            break;
        }
        bytes = bytes.saturating_add(size);
        keep += 1;
    }
    let more = keep < ops.len();
    ops.truncate(keep);
    (ops, more)
}

impl ReplicaService {
    /// Creates the service.
    #[must_use]
    pub fn new(
        core: Arc<ClusterCore>,
        engine: Arc<SingleNodeEngine>,
        limits: ReplicaLimits,
    ) -> Arc<Self> {
        let slots = Arc::new(Semaphore::new(limits.concurrent_applies.max(1)));
        let applier = Arc::new(EngineApplier {
            engine: Arc::clone(&engine),
        });
        Arc::new(Self {
            core,
            engine,
            limits,
            slots,
            held: Arc::new(AtomicUsize::new(0)),
            applier,
        })
    }

    /// Counts `bytes` of a batch that waits or is applied. A batch that does not fit is refused:
    /// the primary then treats the copy as failed instead of letting memory grow.
    fn hold(&self, bytes: usize) -> QuorixResult<Held> {
        let before = self.held.fetch_add(bytes, Ordering::AcqRel);
        if before.saturating_add(bytes) > self.limits.waiting_bytes {
            self.held.fetch_sub(bytes, Ordering::AcqRel);
            return Err(QuorixError::RejectedExecution {
                reason: format!(
                    "this node holds {before} bytes of replicated operations already; the limit is {}",
                    self.limits.waiting_bytes
                ),
            });
        }
        let reservation = self
            .engine
            .shared_breakers()
            .reserve(BreakerKind::InFlightRequests, bytes as u64);
        match reservation {
            Ok(reservation) => Ok(Held {
                counter: Arc::clone(&self.held),
                bytes,
                _reservation: reservation,
            }),
            Err(err) => {
                self.held.fetch_sub(bytes, Ordering::AcqRel);
                Err(err)
            }
        }
    }

    /// Refuses operations of a term below the one the copy knows, before any waiting.
    fn refuse_stale(&self, uuid: &IndexUuid, term: u64) -> QuorixResult<()> {
        match self.engine.checkpoints(uuid) {
            Ok(known) if known.primary_term > term => Err(QuorixError::Replication {
                fault: ReplicationFault::StalePrimaryTerm {
                    known: known.primary_term,
                    got: term,
                },
                reason: format!(
                    "operations of primary term [{term}] reached a copy that knows term [{}]",
                    known.primary_term
                ),
            }),
            _ => Ok(()),
        }
    }

    /// `replica.apply`.
    pub async fn apply(
        &self,
        request: ApplyRequest,
        deadline: Instant,
    ) -> QuorixResult<ApplyReply> {
        let uuid = index_uuid(request.index.as_ref())?;
        let ops = ops_from_wire(request.ops).map_err(|err| bad_request(err.to_string()))?;
        let bytes: usize = ops.iter().map(ReplicatedOp::heap_bytes).sum();
        let _held = self.hold(bytes)?;
        wait_for_version(&self.core, request.state_version, deadline).await?;
        self.refuse_stale(&uuid, request.primary_term)?;
        let mut versions = self.core.raft.subscribe_state_version();
        let applied = apply_with_state(
            &self.applier,
            &mut versions,
            Some(&self.slots),
            ApplyJob {
                uuid,
                term: request.primary_term,
                ops,
                refresh: request.refresh,
                global_checkpoint: request.global_checkpoint,
            },
            deadline,
        )
        .await?;
        Ok(ApplyReply {
            local_checkpoint: applied.checkpoints.local_checkpoint,
            max_seq_no: applied.checkpoints.max_seq_no,
            buffered: applied.buffered,
            known_term: applied.known_term,
            fault: None,
        })
    }

    /// `replica.checkpoints`.
    pub async fn checkpoints(
        &self,
        request: CheckpointsRequest,
        deadline: Instant,
    ) -> QuorixResult<CheckpointsReply> {
        let uuid = index_uuid(request.index.as_ref())?;
        wait_for_version(&self.core, request.state_version, deadline).await?;
        self.refuse_stale(&uuid, request.primary_term)?;
        let engine = Arc::clone(&self.engine);
        let term = request.primary_term;
        // Raising the term waits for the applies that run; that must not block a worker.
        tokio::task::spawn_blocking(move || {
            engine.set_primary_term(&uuid, term)?;
            let now = engine.checkpoints(&uuid)?;
            Ok(CheckpointsReply {
                local_checkpoint: now.local,
                global_checkpoint: now.global,
                max_seq_no: now.max_seq_no,
                known_term: now.primary_term,
                fault: None,
            })
        })
        .await
        .map_err(|err| QuorixError::Internal {
            reason: format!("answering the checkpoints of a copy failed: {err}"),
            caused_by: None,
        })?
    }

    /// `replica.ops`.
    pub async fn ops(&self, request: OpsRequest, _deadline: Instant) -> QuorixResult<OpsReply> {
        let uuid = index_uuid(request.index.as_ref())?;
        self.refuse_stale(&uuid, request.primary_term)?;
        let engine = Arc::clone(&self.engine);
        let above = request.above_seq_no;
        let max_bytes = request.max_bytes;
        tokio::task::spawn_blocking(move || {
            let all = engine.ops_above(&uuid, above)?;
            let (page, more) = page_of(all, max_bytes);
            Ok(OpsReply {
                ops: ops_to_wire(&page),
                more,
                fault: None,
            })
        })
        .await
        .map_err(|err| QuorixError::Internal {
            reason: format!("answering the operations of a copy failed: {err}"),
            caused_by: None,
        })?
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn op(seq: u64) -> ReplicatedOp {
        ReplicatedOp::no_op(seq, 1)
    }

    #[test]
    fn a_page_holds_at_least_one_operation() {
        let ops = vec![op(1), op(2), op(3)];
        let (page, more) = page_of(ops, 1);
        assert_eq!(page.len(), 1);
        assert!(more);
    }

    #[test]
    fn a_page_that_fits_everything_has_no_more() {
        let ops = vec![op(1), op(2), op(3)];
        let (page, more) = page_of(ops.clone(), u64::MAX);
        assert_eq!(page, ops);
        assert!(!more);
    }

    #[test]
    fn a_page_keeps_the_order_and_cuts_at_the_limit() {
        let ops: Vec<ReplicatedOp> = (0..10).map(op).collect();
        let each = ops[0].heap_bytes() as u64;
        let (page, more) = page_of(ops, each * 4);
        let seqs: Vec<u64> = page.iter().map(|o| o.seq_no).collect();
        assert_eq!(seqs, vec![0, 1, 2, 3]);
        assert!(more);
    }

    #[test]
    fn no_operations_make_an_empty_page_without_more() {
        let (page, more) = page_of(Vec::new(), 10);
        assert!(page.is_empty());
        assert!(!more);
    }
}
