//! Fails copies that the state lists in sync although they missed an acknowledged operation.
//!
//! A recovering copy can be cancelled (a write did not reach it) after the primary committed
//! `CopyStarted` and before the tracker applied that state. The state then lists a copy in sync
//! that lacks an operation. The tracker remembers such a copy; this task commits `CopyFailed`
//! for it, so it recovers from files again.

use std::sync::Arc;

use quorix_common::NodeId;
use tokio::time::Instant;

use super::replicator::Replicator;
use super::tracker::ShardTracker;

impl Replicator {
    /// Commits `CopyFailed` for every copy the tracker found in sync after losing an operation.
    /// A commit that fails suspends the tracker, like any other failure that cannot be recorded.
    pub fn spawn_stale_failures(self: &Arc<Self>, tracker: &Arc<ShardTracker>) {
        if self.core.is_shutting_down() {
            return;
        }
        for node in tracker.take_pending_failures() {
            let this = Arc::clone(self);
            let tracker = Arc::clone(tracker);
            self.runtime.spawn(async move {
                let term = tracker.term();
                let deadline = Instant::now() + this.settings.write_timeout;
                loop {
                    match this
                        .commit_copy_failed_at(tracker.key(), &node, term, deadline)
                        .await
                    {
                        Ok(version) => {
                            if tracker.failure_committed(&node, version)
                                || !tracker.serves_term(term)
                                || !self_lists_in_sync(&this, &tracker, &node)
                            {
                                break;
                            }
                        }
                        Err(_) => {
                            if tracker.serves_term(term) {
                                tracker.suspend();
                            }
                            break;
                        }
                    }
                }
            });
        }
    }
}

fn self_lists_in_sync(replicator: &Replicator, tracker: &ShardTracker, node: &NodeId) -> bool {
    let key = tracker.key();
    replicator
        .core
        .state()
        .index_by_uuid(&key.uuid)
        .and_then(|meta| meta.unit_allocation(key.shard))
        .is_some_and(|alloc| alloc.in_sync.contains(node))
}
