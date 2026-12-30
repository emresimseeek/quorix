//! Tells the copies about a global checkpoint that no write carried to them.
//!
//! The global checkpoint rises when the answers of a write arrive, so the write that raised it
//! could not carry it. The next write does; when none follows, one small task per index sends
//! it alone. The task ends as soon as the copies have the value: there is no timer.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicI64, Ordering};

use quorix_common::{NodeId, QuorixError};
use tokio::task::JoinSet;
use tokio::time::Instant;

use super::apply_frames::{ApplyHead, send_frames};
use super::copy_outcomes::{CopyReport, settle};
use super::engine_port::ShardEngineOps;
use super::repl_wire::index_ref_for_placement;
use super::replicator::{Replicator, wait_for_term_or};
use super::tracker::{NO_CHECKPOINT, ShardTracker};

/// What is known about the global checkpoint that the copies of one index have been sent.
#[derive(Debug)]
pub struct ShardSync {
    sent: AtomicI64,
    running: AtomicBool,
}

impl ShardSync {
    /// A record that has sent nothing yet.
    #[must_use]
    pub fn new() -> Self {
        Self {
            sent: AtomicI64::new(NO_CHECKPOINT),
            running: AtomicBool::new(false),
        }
    }

    /// The highest global checkpoint that every in-sync copy was sent.
    #[must_use]
    pub fn sent(&self) -> i64 {
        self.sent.load(Ordering::Acquire)
    }

    /// Notes that every in-sync copy was sent `value`.
    pub fn note_sent(&self, value: i64) {
        self.sent.fetch_max(value, Ordering::AcqRel);
    }

    /// Takes the right to run the task; `false` when it runs already.
    fn claim(&self) -> bool {
        !self.running.swap(true, Ordering::AcqRel)
    }

    fn release(&self) {
        self.running.store(false, Ordering::Release);
    }
}

impl Default for ShardSync {
    fn default() -> Self {
        Self::new()
    }
}

impl Replicator {
    pub(super) fn sync_for(&self, tracker: &ShardTracker) -> Arc<ShardSync> {
        let mut syncs = self.syncs.lock().unwrap_or_else(|p| p.into_inner());
        let key = tracker.key();
        if let Some(found) = syncs.get(&key) {
            return Arc::clone(found);
        }
        // Units that are gone leave their record behind; clear them when a new one comes.
        syncs.retain(|k, _| self.trackers.get(k).is_some());
        let sync = Arc::new(ShardSync::new());
        syncs.insert(key, Arc::clone(&sync));
        sync
    }

    /// Sends the global checkpoint alone to the copies when some of them lack it. One small
    /// task per index with an outstanding difference; it ends when the copies have the value.
    pub fn spawn_checkpoint_sync(self: &Arc<Self>, tracker: &Arc<ShardTracker>) {
        let sync = self.sync_for(tracker);
        if !tracker.has_unsent_checkpoint(sync.sent()) || !sync.claim() {
            return;
        }
        let this = Arc::clone(self);
        let tracker = Arc::clone(tracker);
        self.runtime.spawn(async move {
            this.run_checkpoint_sync(&tracker, &sync).await;
        });
    }

    async fn run_checkpoint_sync(&self, tracker: &Arc<ShardTracker>, sync: &ShardSync) {
        loop {
            if !self.send_checkpoint(tracker, sync).await {
                // A copy did not answer: the next write fails it. Nothing is retried here.
                sync.release();
                return;
            }
            if tracker.has_unsent_checkpoint(sync.sent()) {
                continue;
            }
            sync.release();
            // The value may have risen between the check and the release.
            if tracker.has_unsent_checkpoint(sync.sent()) && sync.claim() {
                continue;
            }
            return;
        }
    }

    /// One round: sends the global checkpoint to the in-sync copies. Returns `false` when it
    /// could not reach all of them, or this node is no longer the primary.
    async fn send_checkpoint(&self, tracker: &Arc<ShardTracker>, sync: &ShardSync) -> bool {
        let Some(targets) = tracker.active_targets() else {
            return false;
        };
        if targets.global_checkpoint <= sync.sent() {
            return true;
        }
        let Ok(index) = index_ref_for_placement(
            tracker.key(),
            tracker.name(),
            self.core.state().placement_version,
        ) else {
            return false;
        };
        let head = Arc::new(ApplyHead {
            index,
            primary_term: targets.term,
            state_version: targets.state_version,
            global_checkpoint: targets.global_checkpoint,
            refresh: false,
            sender: self.core.node_id.to_string(),
            resync: false,
        });
        let mut set = JoinSet::new();
        for node in &targets.in_sync {
            let (network, head, node) = (
                Arc::clone(&self.core.network),
                Arc::clone(&head),
                node.clone(),
            );
            let timeout = self.settings.copy_call_timeout;
            set.spawn_on(
                async move {
                    let result = send_frames(&network, &node, &head, &[], timeout).await;
                    CopyReport {
                        node,
                        in_sync: true,
                        joining: false,
                        result,
                    }
                },
                &self.runtime,
            );
        }
        let mut reports = Vec::new();
        while let Some(joined) = set.join_next().await {
            match joined {
                Ok(report) => reports.push(report),
                Err(_) => return false,
            }
        }
        if self.core.is_shutting_down() {
            return false;
        }
        let lagging = lagging_below_global(&reports, targets.global_checkpoint);
        let verdict = settle(tracker, reports);
        if verdict.higher_term.is_some() {
            tracker.suspend();
            return false;
        }
        if !lagging.is_empty() {
            let mut changes = tracker.subscribe();
            let deadline = Instant::now() + self.settings.write_timeout;
            let key = tracker.key();
            for (node, error) in lagging {
                self.core.logger.warn(
                    "replication",
                    "copy_failed",
                    &[
                        ("index", tracker.name()),
                        ("node", node.as_str()),
                        ("error", &error.to_string()),
                    ],
                );
                let version = match wait_for_term_or(
                    tracker,
                    targets.term,
                    tracker.name(),
                    &mut changes,
                    self.commit_copy_failed_at(key, &node, targets.term, deadline),
                )
                .await
                {
                    Ok(version) => version,
                    Err(err) => {
                        if tracker.serves_term(targets.term) {
                            tracker.suspend();
                            self.core.logger.warn(
                                "replication",
                                "copy_failure_not_committed",
                                &[("index", tracker.name()), ("error", &err.to_string())],
                            );
                        }
                        return false;
                    }
                };
                tracker.mark_failed(&node, version);
            }
            return false;
        }
        if !verdict.failed.is_empty() {
            return false;
        }
        self.raise_engine_global(tracker).await;
        sync.note_sent(targets.global_checkpoint);
        true
    }

    /// Gives the engine of this node the global checkpoint of the tracker.
    pub(super) async fn raise_engine_global(&self, tracker: &ShardTracker) {
        if tracker.phase() != super::tracker::Phase::Active {
            return;
        }
        let global = tracker.global_checkpoint();
        if global < 0 {
            return;
        }
        let engine = Arc::clone(&self.engine);
        let key = tracker.key();
        let _ =
            tokio::task::spawn_blocking(move || engine.shard_set_global_checkpoint(key, global))
                .await;
    }
}

fn lagging_below_global(reports: &[CopyReport], global: i64) -> Vec<(NodeId, QuorixError)> {
    if global < 0 {
        return Vec::new();
    }
    reports
        .iter()
        .filter(|report| report.in_sync)
        .filter_map(|report| match &report.result {
            Ok(reply) if !reply.buffered && reply.local_checkpoint < global => Some((
                report.node.clone(),
                QuorixError::ServiceUnavailable {
                    reason: format!(
                        "copy local checkpoint [{}] is behind primary global checkpoint [{global}]",
                        reply.local_checkpoint
                    ),
                },
            )),
            _ => None,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cluster::repl_wire::ApplyReply;

    #[test]
    fn the_sent_value_only_rises_and_one_task_runs_at_a_time() {
        let sync = ShardSync::new();
        assert_eq!(sync.sent(), NO_CHECKPOINT);
        sync.note_sent(5);
        sync.note_sent(3);
        assert_eq!(sync.sent(), 5);
        assert!(sync.claim());
        assert!(!sync.claim());
        sync.release();
        assert!(sync.claim());
    }

    #[test]
    fn lagging_in_sync_copy_below_global_checkpoint_is_flagged() {
        let node = |s: &str| NodeId::new(s).expect("node id");
        let reply = |local: i64, buffered: bool| {
            Ok(ApplyReply {
                local_checkpoint: local,
                buffered,
                ..ApplyReply::default()
            })
        };
        let reports = vec![
            CopyReport {
                node: node("behind"),
                in_sync: true,
                joining: false,
                result: reply(10, false),
            },
            CopyReport {
                node: node("equal"),
                in_sync: true,
                joining: false,
                result: reply(12, false),
            },
            CopyReport {
                node: node("buffering"),
                in_sync: true,
                joining: false,
                result: reply(-1, true),
            },
            CopyReport {
                node: node("recovering"),
                in_sync: false,
                joining: false,
                result: reply(5, false),
            },
        ];
        assert!(lagging_below_global(&reports, -1).is_empty());
        let flagged = lagging_below_global(&reports, 12);
        assert_eq!(flagged.len(), 1);
        assert_eq!(flagged[0].0, node("behind"));
    }
}
