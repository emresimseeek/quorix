//! The metadata store of the engine on a clustered node.
//!
//! Reads come from the local copy of the Raft state. A change is committed by the leader, which
//! this node reaches through [`NodeCallDeltaForwarder`](super::calls::NodeCallDeltaForwarder)
//! when it does not lead itself; the call returns when the local state contains the change.

use std::sync::Arc;
use std::time::Duration;

use quorix_common::{
    ApplyOutcome, BoxFuture, ClusterState, ClusterStateDelta, MetadataStore, QuorixResult,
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
        self.commit_inner(delta, true).await
    }

    async fn commit_inner(
        &self,
        delta: ClusterStateDelta,
        forward: bool,
    ) -> QuorixResult<ApplyOutcome> {
        let outcome = if forward {
            self.core
                .raft
                .apply_delta_at_leader(
                    delta,
                    &self.core.forwarder,
                    self.core.settings.manager_timeout,
                )
                .await?
        } else {
            self.core.raft.apply_delta(delta).await?
        };
        // The change is committed; a reader on this node expects to see it.
        self.core
            .raft
            .wait_for_state_version(outcome.state_version, LOCAL_CATCH_UP)
            .await?;
        Ok(outcome)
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
        self.run_commit(delta, true)
    }

    fn apply_delta_sync_local_leader(
        &self,
        delta: ClusterStateDelta,
    ) -> QuorixResult<ApplyOutcome> {
        self.run_commit(delta, false)
    }
}

impl ClusterStore {
    fn run_commit(&self, delta: ClusterStateDelta, forward: bool) -> QuorixResult<ApplyOutcome> {
        // A worker thread of the runtime gives its place to others while it waits; a thread
        // outside the runtime or of the blocking pool just waits. Neither can deadlock the
        // commit, which runs on other workers.
        if self.runtime.runtime_flavor() == RuntimeFlavor::MultiThread {
            tokio::task::block_in_place(|| self.runtime.block_on(self.commit_inner(delta, forward)))
        } else {
            self.runtime.block_on(self.commit_inner(delta, forward))
        }
    }
}
