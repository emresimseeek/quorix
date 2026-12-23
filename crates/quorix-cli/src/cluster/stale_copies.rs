//! Fails copies that the state lists in sync although they missed an acknowledged operation.
//!
//! A recovering copy can be cancelled (a write did not reach it) after the primary committed
//! `CopyStarted` and before the tracker applied that state. The state then lists a copy in sync
//! that lacks an operation. The tracker remembers such a copy; this task commits `CopyFailed`
//! for it, so it recovers from files again.

use std::sync::Arc;

use tokio::time::Instant;

use super::replicator::Replicator;
use super::tracker::ShardTracker;

impl Replicator {
    /// Commits `CopyFailed` for every copy the tracker found in sync after losing an operation.
    /// A commit that fails suspends the tracker, like any other failure that cannot be recorded.
    pub fn spawn_stale_failures(self: &Arc<Self>, tracker: &Arc<ShardTracker>) {
        for node in tracker.take_pending_failures() {
            let this = Arc::clone(self);
            let tracker = Arc::clone(tracker);
            self.runtime.spawn(async move {
                let term = tracker.term();
                let deadline = Instant::now() + this.settings.write_timeout;
                match this
                    .commit_copy_failed_at(tracker.uuid(), &node, term, deadline)
                    .await
                {
                    Ok(version) => tracker.failure_committed(&node, version),
                    Err(_) => tracker.suspend(),
                }
            });
        }
    }
}
