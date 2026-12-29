//! The metadata store of the engine on a clustered node.
//!
//! Reads come from the local copy of the Raft state. A change is committed by the leader, which
//! this node reaches through [`NodeCallDeltaForwarder`](super::calls::NodeCallDeltaForwarder)
//! when it does not lead itself; the call returns when the local state contains the change.

use std::sync::Arc;
use std::time::{Duration, Instant};

use openraft::type_config::async_runtime::WatchReceiver;
use quorix_common::{
    ApplyOutcome, BoxFuture, ClusterState, ClusterStateDelta, LeaderStamp, MetadataStore,
    QuorixError, QuorixResult,
};
use quorix_http::SyncMetadataStore;
use tokio::runtime::{Handle, RuntimeFlavor};
use tokio::sync::watch;

use super::core::ClusterCore;

/// Longest wait of this node for its own state to contain a committed change.
const LOCAL_CATCH_UP: Duration = Duration::from_secs(10);

/// [`MetadataStore`] and [`SyncMetadataStore`] of a clustered node.
pub struct ClusterStore {
    core: Arc<ClusterCore>,
    runtime: Handle,
}

impl ClusterStore {
    /// Creates the store; must be called inside the runtime of the node.
    #[must_use]
    pub fn new(core: Arc<ClusterCore>) -> Self {
        Self {
            core,
            runtime: Handle::current(),
        }
    }

    async fn commit(&self, delta: ClusterStateDelta) -> QuorixResult<ApplyOutcome> {
        self.commit_inner(delta, true, None, None).await
    }

    async fn commit_inner(
        &self,
        delta: ClusterStateDelta,
        forward: bool,
        expected_leader: Option<LeaderStamp>,
        deadline: Option<Instant>,
    ) -> QuorixResult<ApplyOutcome> {
        let custom_outcome = expected_leader.is_some() || deadline.is_some();
        let effective_deadline =
            deadline.unwrap_or_else(|| Instant::now() + self.core.settings.manager_timeout);
        super::membership::wait_for_placement_v1(&self.core, &delta, effective_deadline).await?;
        let outcome = if forward {
            let remaining = effective_deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return Err(QuorixError::ClusterManagerNotDiscovered {
                    reason: "placement version 1 is not committed yet; index creation timed out"
                        .to_owned(),
                });
            }
            self.core
                .raft
                .apply_delta_at_leader(delta, &self.core.forwarder, remaining)
                .await?
        } else if custom_outcome {
            self.core
                .raft
                .apply_delta_for_leader_until(delta, expected_leader, deadline)
                .await?
        } else {
            self.core.raft.apply_delta(delta).await?
        };
        let catch_up = match deadline {
            Some(limit) => {
                let remaining = limit.saturating_duration_since(Instant::now());
                if remaining.is_zero() {
                    return Err(QuorixError::ServiceUnavailable {
                        reason: "committed change did not catch up before deadline".to_owned(),
                    });
                }
                remaining.min(LOCAL_CATCH_UP)
            }
            None => LOCAL_CATCH_UP,
        };
        // The change is committed; a reader on this node expects to see it.
        match self
            .core
            .raft
            .wait_for_state_version(outcome.state_version, catch_up)
            .await
        {
            Ok(()) => Ok(outcome),
            Err(QuorixError::Timeout { reason }) if custom_outcome => {
                Err(QuorixError::ServiceUnavailable { reason })
            }
            Err(err) => Err(err),
        }
    }
}

impl MetadataStore for ClusterStore {
    fn current_state(&self) -> Arc<ClusterState> {
        self.core.raft.current_state()
    }

    fn last_leader_contact_ms(&self) -> u64 {
        self.core.raft.last_leader_contact_ms()
    }

    fn is_caught_up(&self) -> bool {
        self.core.is_caught_up()
    }

    fn wait_for_security_epoch(
        &self,
        epoch: u64,
        timeout: Duration,
    ) -> BoxFuture<'_, QuorixResult<()>> {
        self.core.raft.wait_for_security_epoch(epoch, timeout)
    }

    fn apply_delta(&self, delta: ClusterStateDelta) -> BoxFuture<'_, QuorixResult<ApplyOutcome>> {
        Box::pin(self.commit(delta))
    }

    fn subscribe(&self) -> watch::Receiver<u64> {
        self.core.raft.subscribe()
    }

    fn wait_for_state_version(
        &self,
        version: u64,
        timeout: Duration,
    ) -> BoxFuture<'_, QuorixResult<()>> {
        self.core.raft.wait_for_state_version(version, timeout)
    }
}

impl SyncMetadataStore for ClusterStore {
    fn apply_delta_sync(&self, delta: ClusterStateDelta) -> QuorixResult<ApplyOutcome> {
        self.run_commit(delta, true, None, None)
    }

    fn apply_delta_sync_local_leader(
        &self,
        delta: ClusterStateDelta,
    ) -> QuorixResult<ApplyOutcome> {
        self.run_commit(delta, false, None, None)
    }

    fn apply_delta_sync_local_leader_with_stamp(
        &self,
        delta: ClusterStateDelta,
        expected_leader: Option<LeaderStamp>,
    ) -> QuorixResult<ApplyOutcome> {
        self.run_commit(delta, false, expected_leader, None)
    }

    fn apply_delta_sync_local_leader_with_stamp_until(
        &self,
        delta: ClusterStateDelta,
        expected_leader: Option<LeaderStamp>,
        deadline: Option<Instant>,
    ) -> QuorixResult<ApplyOutcome> {
        self.run_commit(delta, false, expected_leader, deadline)
    }

    fn wait_caught_up(&self) -> QuorixResult<()> {
        self.wait_caught_up_stamp().map(|_| ())
    }

    fn wait_caught_up_stamp(&self) -> QuorixResult<Option<LeaderStamp>> {
        self.wait_caught_up_stamp_until(None)
    }

    fn wait_caught_up_stamp_until(
        &self,
        deadline: Option<Instant>,
    ) -> QuorixResult<Option<LeaderStamp>> {
        self.run_future(self.wait_caught_up_stamp_async_until(deadline))
    }

    fn leader_fence(&self) -> QuorixResult<()> {
        self.leader_fence_until(None)
    }

    fn leader_fence_until(&self, deadline: Option<Instant>) -> QuorixResult<()> {
        self.run_future(self.core.raft.leader_fence_until(deadline))
    }
}

impl ClusterStore {
    fn run_commit(
        &self,
        delta: ClusterStateDelta,
        forward: bool,
        expected_leader: Option<LeaderStamp>,
        deadline: Option<Instant>,
    ) -> QuorixResult<ApplyOutcome> {
        self.run_future(self.commit_inner(delta, forward, expected_leader, deadline))
    }

    fn run_future<F: std::future::Future>(&self, fut: F) -> F::Output {
        // A worker thread of the runtime gives its place to others while it waits; a thread
        // outside the runtime or of the blocking pool just waits. Neither can deadlock the
        // commit, which runs on other workers.
        if self.runtime.runtime_flavor() == RuntimeFlavor::MultiThread {
            tokio::task::block_in_place(|| self.runtime.block_on(fut))
        } else {
            self.runtime.block_on(fut)
        }
    }

    async fn wait_caught_up_stamp_async_until(
        &self,
        deadline: Option<Instant>,
    ) -> QuorixResult<Option<LeaderStamp>> {
        let mut metrics = self.core.raft.raft().metrics();
        let default_limit = tokio::time::Instant::now() + LOCAL_CATCH_UP;
        let deadline = deadline.map_or(default_limit, |limit| {
            let remaining = limit.saturating_duration_since(Instant::now());
            (tokio::time::Instant::now() + remaining).min(default_limit)
        });
        loop {
            let stamp = {
                let m = metrics.borrow_watched();
                let runs_as_leader = m.running_state.is_ok()
                    && m.state == openraft::ServerState::Leader
                    && m.current_leader == Some(self.core.raft_id);
                let leader_id = m.vote.leader_id();
                if !runs_as_leader
                    || !m.vote.is_committed()
                    || leader_id.node_id != self.core.raft_id
                {
                    return Err(QuorixError::NotLeader {
                        leader_raft_id: m.current_leader,
                        leader_control_addr: None,
                        reason: "this node is not the current cluster leader".to_owned(),
                    });
                }
                let term = leader_id.term;
                let caught_up = m
                    .last_applied
                    .as_ref()
                    .is_some_and(|id| id.committed_leader_id().term == term);
                caught_up.then_some(LeaderStamp {
                    term,
                    node_id: self.core.raft_id,
                })
            };
            if let Some(stamp) = stamp {
                return Ok(Some(stamp));
            }
            let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
            if remaining.is_zero() {
                return Err(QuorixError::ServiceUnavailable {
                    reason: "leader has not yet applied committed entries from prior terms"
                        .to_owned(),
                });
            }
            if tokio::time::timeout(remaining, metrics.changed())
                .await
                .is_err()
            {
                return Err(QuorixError::ServiceUnavailable {
                    reason: "leader has not yet applied committed entries from prior terms"
                        .to_owned(),
                });
            }
        }
    }
}
