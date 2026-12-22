//! Promotion of a node to primary.
//!
//! Filled by person A. When the applied state names this node primary for a term above the one
//! it serves (a failover, a planned hand-over, or a restart of the primary: the tracker is
//! gone), the primary does not write before the promotion ended:
//!
//! 1. `Engine::set_primary_term(term)`. It takes the operation permit alone, so a batch of the
//!    old primary that passed its term check is applied before it returns and every later one
//!    is refused.
//! 2. Ask every other in-sync copy for its checkpoints (`replica.checkpoints`; the answer also
//!    raises the term of the copy) and for its operations above the global checkpoint
//!    (`replica.ops`). A copy that does not answer in time is failed with `CopyFailed`; so is a
//!    copy that answers with `OpsNotRetained` (it recovers from files).
//! 3. Apply here what is missing (`apply_replicated_ops`), then `fill_gaps` (also after a
//!    restart of a primary without other copies: its own holes would keep the checkpoints
//!    back), and send every copy what it lacks; wait for the answers.
//! 4. `ShardTracker::activate`. A planned hand-over ends the old primary when it applies the
//!    state: its tracker becomes `Idle`, writes in flight fail with the typed error, and are
//!    routed again only when they were not executed; an executed but unacknowledged write gets
//!    an error text that says so.

use std::sync::Arc;

use quorix_common::{NodeId, QuorixResult};
use quorix_http::SingleNodeEngine;
use tokio::runtime::Handle;

use super::core::ClusterCore;
use super::replicator::{ReplicationSettings, Replicator};
use super::repl_wire::not_implemented;
use super::tracker::{ShardTracker, StateEffect, Trackers};

/// What a promotion did.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PromotionOutcome {
    /// Term the node serves now.
    pub term: u64,
    /// Copies that were failed because they did not answer or could not catch up.
    pub failed_copies: Vec<NodeId>,
    /// Operations that were sent to copies that lacked them.
    pub operations_resent: usize,
    /// Global checkpoint after the promotion.
    pub global_checkpoint: i64,
}

/// Runs the promotions of this node.
pub struct Promoter {
    pub core: Arc<ClusterCore>,
    pub engine: Arc<SingleNodeEngine>,
    pub trackers: Arc<Trackers>,
    pub replicator: Arc<Replicator>,
    pub runtime: Handle,
    pub settings: ReplicationSettings,
}

impl Promoter {
    /// Creates the promoter.
    #[must_use]
    pub fn new(
        core: Arc<ClusterCore>,
        engine: Arc<SingleNodeEngine>,
        replicator: Arc<Replicator>,
        runtime: Handle,
        settings: ReplicationSettings,
    ) -> Arc<Self> {
        let trackers = Arc::clone(replicator.trackers());
        Arc::new(Self {
            core,
            engine,
            trackers,
            replicator,
            runtime,
            settings,
        })
    }

    /// Reacts to what a new state meant for each tracker: starts a promotion task for every
    /// [`StateEffect::NeedsPromotion`] (a task for an index runs once at a time; a newer term
    /// replaces it), and ends the writes of an index with [`StateEffect::Deposed`]. Called by
    /// the follower of the cluster state after the engine applied the state.
    pub fn on_effects(self: &Arc<Self>, _effects: Vec<(Arc<ShardTracker>, StateEffect)>) {}

    /// Runs the promotion of `tracker` for `term` and activates the tracker at its end.
    pub async fn promote(
        &self,
        _tracker: &Arc<ShardTracker>,
        _term: u64,
    ) -> QuorixResult<PromotionOutcome> {
        Err(not_implemented("the promotion to primary"))
    }
}
