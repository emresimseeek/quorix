//! The primary's side of a move: once the state lists the new copy as in sync, the primary
//! holds its writes, checks that the copy has every operation and commits `MoveFinished`,
//! which drops the old copy and, when that is the primary itself, hands the primary over.
//!
//! A write can miss the new copy at no point: it is in the in-sync set, so every write needs
//! it, also after a result of the commit that is unknown. A primary that lost the race is
//! refused by the new term.

use std::sync::Arc;
use std::time::Duration;

use quorix_common::{ClusterStateDelta, CopyMove, NodeId, QuorixError, QuorixResult};
use tokio::time::Instant;

use super::engine_port::ShardEngineOps;
use super::recovery_source::wait_for_no_writes;
use super::repl_calls::call_checkpoints;
use super::repl_wire::{CheckpointsRequest, index_ref_for_placement};
use super::replicator::Replicator;
use super::tracker::ShardTracker;

/// Longest the writes are held for one attempt.
const HOLD_LIMIT: Duration = Duration::from_secs(10);
const RETRY_FIRST: Duration = Duration::from_millis(100);
const RETRY_LONGEST: Duration = Duration::from_secs(5);

impl Replicator {
    /// Finishes the moves of the index that are ready, one after the other, in a task of its
    /// own. Called after every state that the tracker applied.
    pub fn spawn_move_finish(self: &Arc<Self>, tracker: &Arc<ShardTracker>) {
        if self.ready_move(tracker).is_none() || !tracker.claim_move() {
            return;
        }
        let this = Arc::clone(self);
        let tracker = Arc::clone(tracker);
        self.runtime.spawn(async move {
            let mut pause = RETRY_FIRST;
            while let Some((term, step)) = this.ready_move(&tracker) {
                match this.finish_move(&tracker, term, &step).await {
                    Ok(()) => pause = RETRY_FIRST,
                    Err(err) => {
                        this.core.logger.warn(
                            "allocation",
                            "move_not_finished",
                            &[("index", tracker.name()), ("error", &err.to_string())],
                        );
                        tokio::time::sleep(pause).await;
                        pause = (pause * 2).min(RETRY_LONGEST);
                    }
                }
            }
            tracker.release_move();
            // A state that was applied right before the release found the claim taken.
            this.spawn_move_finish(&tracker);
        });
    }

    /// A move of the shard whose new copy this primary counts as in sync.
    fn ready_move(&self, tracker: &ShardTracker) -> Option<(u64, CopyMove)> {
        let state = self.core.state();
        let key = tracker.key();
        let alloc = state.index_by_uuid(&key.uuid)?.unit_allocation(key.shard)?;
        let me = &self.core.node_id;
        if alloc.primary.as_ref() != Some(me) || !tracker.serves_term(alloc.primary_term) {
            return None;
        }
        let counted = |node: &NodeId| {
            node == me
                || tracker
                    .in_sync_copies()
                    .iter()
                    .any(|(copy, _)| copy == node)
        };
        alloc
            .moves
            .iter()
            .find(|step| alloc.is_in_sync(&step.to) && counted(&step.to))
            .map(|step| (alloc.primary_term, step.clone()))
    }

    async fn finish_move(
        &self,
        tracker: &Arc<ShardTracker>,
        term: u64,
        step: &CopyMove,
    ) -> QuorixResult<()> {
        let behind = |reason: &str| QuorixError::IllegalState {
            reason: format!("the move of [{}] cannot end: {reason}", tracker.name()),
        };
        let key = tracker.key();
        let block = tracker.block_writes();
        let limit = Instant::now() + HOLD_LIMIT;
        if !wait_for_no_writes(tracker, limit).await {
            return Err(behind("writes are still in flight"));
        }
        if step.to != self.core.node_id {
            let needed = self.engine.shard_checkpoints(key)?.local;
            let request = CheckpointsRequest {
                index: Some(index_ref_for_placement(
                    key,
                    tracker.name(),
                    self.core.state().placement_version,
                )?),
                primary_term: term,
                state_version: 0,
                sender: self.core.node_id.to_string(),
            };
            let timeout = limit.saturating_duration_since(Instant::now());
            let reply = call_checkpoints(&self.core.network, &step.to, &request, timeout)
                .await
                .map_err(|_| behind("the new copy does not answer"))?;
            if reply.local_checkpoint < needed {
                return Err(behind("the new copy lacks operations"));
            }
        }
        let delta = ClusterStateDelta::MoveFinished {
            index_uuid: key.uuid,
            shard: key.shard,
            primary_term: term,
            source: step.from.clone(),
            target: step.to.clone(),
        };
        let timeout = limit.saturating_duration_since(Instant::now());
        let outcome = self
            .core
            .raft
            .apply_delta_at_leader(delta, &self.core.forwarder, timeout)
            .await?;
        // No write runs before this node knows the result, unless that takes too long.
        let mut changes = tracker.subscribe();
        while tracker.serves_term(term) && tracker.state_version() < outcome.state_version {
            if !matches!(
                tokio::time::timeout_at(limit, changes.changed()).await,
                Ok(Ok(()))
            ) {
                break;
            }
        }
        drop(block);
        Ok(())
    }
}
