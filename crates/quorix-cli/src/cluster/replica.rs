//! The copy side of replication.
//!
//! Filled by person B. [`ReplicaService`] answers the calls that another node makes to a copy
//! it holds:
//!
//! - `replica.apply`: wait until the applied state has `state_version` (bounded by the deadline
//!   of the call), refuse lower terms (`FaultKind::StalePrimaryTerm` with both terms), then
//!   `Engine::apply_replicated_ops` on a blocking thread. During recovery the engine buffers the
//!   operations and the answer has `buffered = true` and checkpoints of `-1`.
//!   `MappingMissing`: wait for the next state and repeat within the deadline. Set the global
//!   checkpoint from the request. Applying is bounded: a fixed number of batches at a time, and
//!   the bytes of waiting batches count against the request circuit breaker.
//! - `replica.checkpoints` (promotion): raise the term with `set_primary_term` (which waits
//!   for the applies that run), answer with the checkpoints.
//! - `replica.ops` (promotion): the operations above a sequence number from `ops_above`, in
//!   pages of `max_bytes`; `OpsNotRetained` as a fault.

use std::sync::Arc;

use quorix_common::QuorixResult;
use quorix_http::SingleNodeEngine;
use tokio::time::Instant;

use super::core::ClusterCore;
use super::repl_wire::{
    ApplyReply, ApplyRequest, CheckpointsReply, CheckpointsRequest, OpsReply, OpsRequest,
    not_implemented,
};

/// Limits of the copy side.
#[derive(Debug, Clone)]
pub struct ReplicaLimits {
    /// Batches that are applied at the same time on this node.
    pub concurrent_applies: usize,
    /// Bytes of batches that wait for a state or for a free slot.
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

/// Answers the calls to the copies of this node.
pub struct ReplicaService {
    pub core: Arc<ClusterCore>,
    pub engine: Arc<SingleNodeEngine>,
    pub limits: ReplicaLimits,
}

impl ReplicaService {
    /// Creates the service.
    #[must_use]
    pub fn new(
        core: Arc<ClusterCore>,
        engine: Arc<SingleNodeEngine>,
        limits: ReplicaLimits,
    ) -> Arc<Self> {
        Arc::new(Self {
            core,
            engine,
            limits,
        })
    }

    /// `replica.apply`.
    pub async fn apply(
        &self,
        _request: ApplyRequest,
        _deadline: Instant,
    ) -> QuorixResult<ApplyReply> {
        Err(not_implemented("applying replicated operations"))
    }

    /// `replica.checkpoints`.
    pub async fn checkpoints(
        &self,
        _request: CheckpointsRequest,
        _deadline: Instant,
    ) -> QuorixResult<CheckpointsReply> {
        Err(not_implemented("answering the checkpoints of a copy"))
    }

    /// `replica.ops`.
    pub async fn ops(&self, _request: OpsRequest, _deadline: Instant) -> QuorixResult<OpsReply> {
        Err(not_implemented("answering the operations of a copy"))
    }
}
