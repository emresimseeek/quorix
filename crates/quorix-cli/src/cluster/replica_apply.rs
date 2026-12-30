//! Applying replicated operations on a copy, shared by the service that answers the primary and
//! by the recovery that catches up.
//!
//! The engine refuses a batch whose fields the mapping of the copy lacks, and a node may be
//! asked before its engine followed the latest cluster state. Both are cured by the state, so the
//! batch waits for it (bounded by the deadline of the call) and is tried again.

use std::sync::Arc;

use quorix_common::{QuorixError, QuorixResult, ReplicationFault, ShardKey};
use quorix_http::{ReplicaCheckpoints, ReplicatedOp, SingleNodeEngine};
use tokio::sync::{Semaphore, watch};
use tokio::time::{Instant, timeout_at};

use super::core::ClusterCore;
use super::engine_port::ShardEngineOps;

/// What an apply did on the copy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Applied {
    /// Checkpoints after the apply; `-1` for both when the copy only buffered.
    pub checkpoints: ReplicaCheckpoints,
    /// The copy is in recovery and kept the operations without applying them.
    pub buffered: bool,
    /// Primary term the copy knows afterwards.
    pub known_term: u64,
}

/// One batch to apply.
pub struct ApplyJob {
    /// Shard unit of the copy.
    pub key: ShardKey,
    /// Term of the primary that sent the operations.
    pub term: u64,
    /// The operations.
    pub ops: Vec<ReplicatedOp>,
    /// Refresh when done.
    pub refresh: bool,
    /// Global checkpoint of the primary, negative for none.
    pub global_checkpoint: i64,
    /// `true` for promotion resend / resync batches.
    pub resync: bool,
}

/// A copy that is recovered answers with these checkpoints for operations it only buffered.
fn is_buffer_answer(checkpoints: &ReplicaCheckpoints) -> bool {
    checkpoints.local_checkpoint == -1 && checkpoints.max_seq_no == -1
}

fn timeout_error(what: &str) -> QuorixError {
    QuorixError::Timeout {
        reason: format!("timed out while {what}"),
    }
}

/// Waits until the cluster state that this node applied has `version`.
pub async fn wait_for_version(
    core: &ClusterCore,
    version: u64,
    deadline: Instant,
) -> QuorixResult<()> {
    if version == 0 {
        return Ok(());
    }
    let mut versions = core.raft.subscribe_state_version();
    match timeout_at(deadline, versions.wait_for(|seen| *seen >= version)).await {
        Ok(Ok(_)) => Ok(()),
        Ok(Err(_)) => Err(QuorixError::ServiceUnavailable {
            reason: "the node is shutting down".to_owned(),
        }),
        Err(_) => Err(timeout_error(&format!(
            "waiting for cluster state version [{version}]"
        ))),
    }
}

/// What the retry loop needs from the node; a trait so the loop is tested without a node.
pub trait Applier: Send + Sync + 'static {
    /// Applies the batch once, on a blocking thread, and reports the outcome.
    fn apply_once(&self, job: ApplyJob) -> QuorixResult<Applied>;
    /// Brings the engine to the cluster state the node has.
    fn follow_state(&self);
}

/// The engine of the node.
pub struct EngineApplier {
    /// The engine.
    pub engine: Arc<SingleNodeEngine>,
}

impl Applier for EngineApplier {
    fn apply_once(&self, job: ApplyJob) -> QuorixResult<Applied> {
        let ApplyJob {
            key,
            term,
            ops,
            refresh,
            global_checkpoint,
            resync,
        } = job;
        let had_ops = !ops.is_empty();
        let empty_for_recovery = !had_ops && self.engine.shard_is_recovering(key);
        let checkpoints = self
            .engine
            .shard_apply_replicated_ops(key, term, ops, refresh, resync)?;
        let buffered = empty_for_recovery || (had_ops && is_buffer_answer(&checkpoints));
        if buffered {
            return Ok(Applied {
                checkpoints,
                buffered,
                known_term: term,
            });
        }
        if global_checkpoint >= 0 {
            // Only trims what is kept for a promotion; the next batch carries the value again.
            let _ = self
                .engine
                .shard_set_global_checkpoint(key, global_checkpoint);
        }
        let known_term = self
            .engine
            .shard_checkpoints(key)
            .map_or(term, |known| known.primary_term);
        Ok(Applied {
            checkpoints,
            buffered,
            known_term,
        })
    }

    fn follow_state(&self) {
        // Errors of single parts are tried again with the next state; the caller decides by
        // the result of its own retry.
        let _ = self.engine.apply_cluster_state();
    }
}

fn is_mapping_missing(err: &QuorixError) -> bool {
    matches!(
        err,
        QuorixError::Replication {
            fault: ReplicationFault::MappingMissing,
            ..
        }
    )
}

/// Work that runs on a blocking thread and may fail until the engine follows the cluster state.
pub type Work<T> = Arc<dyn Fn() -> QuorixResult<T> + Send + Sync>;

/// Runs `work` on a blocking thread, taking a slot from `slots` for every try.
///
/// A missing mapping waits for the next cluster state and tries again until `deadline`; a copy
/// that the engine does not hold yet is tried once more after `follow` brought the engine to the
/// state of the node.
pub async fn blocking_with_state<T: Send + 'static>(
    versions: &mut watch::Receiver<u64>,
    slots: Option<&Arc<Semaphore>>,
    deadline: Instant,
    work: Work<T>,
    follow: Arc<dyn Fn() + Send + Sync>,
) -> QuorixResult<T> {
    let mut synced_at: Option<u64> = None;
    let mut retried_missing_copy = false;
    loop {
        let permit = match slots {
            Some(slots) => {
                let acquired = timeout_at(deadline, Arc::clone(slots).acquire_owned())
                    .await
                    .map_err(|_| timeout_error("waiting for a free slot to apply operations"))?;
                Some(acquired.map_err(|_| QuorixError::ServiceUnavailable {
                    reason: "the node is shutting down".to_owned(),
                })?)
            }
            None => None,
        };
        let attempt = Arc::clone(&work);
        let result = tokio::task::spawn_blocking(move || {
            let _slot = permit;
            attempt()
        })
        .await
        .map_err(|err| QuorixError::Internal {
            reason: format!("a blocking step of the copy failed: {err}"),
            caused_by: None,
        })?;
        let err = match result {
            Ok(done) => return Ok(done),
            Err(err) if is_mapping_missing(&err) => err,
            Err(err @ QuorixError::NoLocalCopy { .. }) if !retried_missing_copy => {
                retried_missing_copy = true;
                err
            }
            Err(err) => return Err(err),
        };
        let current = *versions.borrow_and_update();
        if synced_at != Some(current) {
            synced_at = Some(current);
            let follow = Arc::clone(&follow);
            let _ = tokio::task::spawn_blocking(move || follow()).await;
            continue;
        }
        match timeout_at(deadline, versions.changed()).await {
            Ok(Ok(())) => {}
            Ok(Err(_)) | Err(_) => return Err(err),
        }
    }
}

/// Applies `job` with `applier` (see [`blocking_with_state`]).
pub async fn apply_with_state<A: Applier>(
    applier: &Arc<A>,
    versions: &mut watch::Receiver<u64>,
    slots: Option<&Arc<Semaphore>>,
    job: ApplyJob,
    deadline: Instant,
) -> QuorixResult<Applied> {
    let job = Arc::new(job);
    let worker = Arc::clone(applier);
    let work: Work<Applied> = Arc::new(move || {
        worker.apply_once(ApplyJob {
            key: job.key,
            term: job.term,
            ops: job.ops.clone(),
            refresh: job.refresh,
            global_checkpoint: job.global_checkpoint,
            resync: job.resync,
        })
    });
    let follower = Arc::clone(applier);
    let follow: Arc<dyn Fn() + Send + Sync> = Arc::new(move || follower.follow_state());
    blocking_with_state(versions, slots, deadline, work, follow).await
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;
    use std::sync::Mutex;
    use std::time::Duration;

    use quorix_common::{IndexUuid, OsRng};

    use super::*;

    fn missing() -> QuorixError {
        QuorixError::Replication {
            fault: ReplicationFault::MappingMissing,
            reason: "field".to_owned(),
        }
    }

    fn job() -> ApplyJob {
        ApplyJob {
            key: ShardKey::whole(IndexUuid::generate(&mut OsRng::new())),
            term: 1,
            ops: vec![ReplicatedOp::no_op(0, 1)],
            refresh: false,
            global_checkpoint: -1,
            resync: false,
        }
    }

    fn done() -> Applied {
        Applied {
            checkpoints: ReplicaCheckpoints {
                local_checkpoint: 0,
                max_seq_no: 0,
            },
            buffered: false,
            known_term: 1,
        }
    }

    /// Answers from a script and counts how often the state was followed.
    struct Scripted {
        answers: Mutex<VecDeque<QuorixResult<Applied>>>,
        followed: Mutex<u32>,
        /// Called on every `follow_state`, to play what the cluster does meanwhile.
        on_follow: Box<dyn Fn() + Send + Sync>,
    }

    impl Applier for Scripted {
        fn apply_once(&self, _job: ApplyJob) -> QuorixResult<Applied> {
            self.answers
                .lock()
                .unwrap()
                .pop_front()
                .expect("a scripted answer")
        }

        fn follow_state(&self) {
            *self.followed.lock().unwrap() += 1;
            (self.on_follow)();
        }
    }

    fn scripted(
        answers: Vec<QuorixResult<Applied>>,
        on_follow: impl Fn() + Send + Sync + 'static,
    ) -> Arc<Scripted> {
        Arc::new(Scripted {
            answers: Mutex::new(answers.into()),
            followed: Mutex::new(0),
            on_follow: Box::new(on_follow),
        })
    }

    fn far() -> Instant {
        Instant::now() + Duration::from_secs(60)
    }

    #[tokio::test]
    async fn a_missing_mapping_is_cured_by_following_the_state_once() {
        let (_tx, mut rx) = watch::channel(5u64);
        let applier = scripted(vec![Err(missing()), Ok(done())], || {});
        let applied = apply_with_state(&applier, &mut rx, None, job(), far())
            .await
            .expect("applied");
        assert_eq!(applied, done());
        assert_eq!(*applier.followed.lock().unwrap(), 1);
    }

    #[tokio::test]
    async fn a_newer_state_is_followed_again_before_the_next_try() {
        let (tx, mut rx) = watch::channel(5u64);
        // The first follow brings a newer state, as the leader does while a write waits.
        let applier = scripted(
            vec![Err(missing()), Err(missing()), Ok(done())],
            move || {
                tx.send_replace(6);
            },
        );
        let applied = apply_with_state(&applier, &mut rx, None, job(), far())
            .await
            .expect("applied");
        assert_eq!(applied, done());
        assert_eq!(*applier.followed.lock().unwrap(), 2);
    }

    #[tokio::test]
    async fn another_error_ends_the_loop_at_once() {
        let (_tx, mut rx) = watch::channel(5u64);
        let stale = QuorixError::Replication {
            fault: ReplicationFault::StalePrimaryTerm { known: 3, got: 2 },
            reason: "old".to_owned(),
        };
        let applier = scripted(vec![Err(stale.clone())], || {});
        let err = apply_with_state(&applier, &mut rx, None, job(), far())
            .await
            .expect_err("refused");
        assert_eq!(err, stale);
        assert_eq!(*applier.followed.lock().unwrap(), 0);
    }

    #[tokio::test]
    async fn a_copy_the_engine_lacks_is_retried_only_once() {
        let (_tx, mut rx) = watch::channel(5u64);
        let lacks = || QuorixError::NoLocalCopy {
            index: "i".to_owned(),
        };
        let applier = scripted(vec![Err(lacks()), Err(lacks())], || {});
        let err = apply_with_state(&applier, &mut rx, None, job(), far())
            .await
            .expect_err("no copy");
        assert_eq!(err, lacks());
        assert_eq!(*applier.followed.lock().unwrap(), 1);
    }

    #[tokio::test]
    async fn the_slot_goes_back_after_every_try() {
        let (_tx, mut rx) = watch::channel(5u64);
        let slots = Arc::new(Semaphore::new(1));
        let applier = scripted(vec![Err(missing()), Ok(done())], || {});
        apply_with_state(&applier, &mut rx, Some(&slots), job(), far())
            .await
            .expect("applied");
        assert_eq!(slots.available_permits(), 1);
    }

    #[test]
    fn a_buffer_answer_has_no_checkpoints() {
        assert!(is_buffer_answer(&ReplicaCheckpoints {
            local_checkpoint: -1,
            max_seq_no: -1
        }));
        assert!(!is_buffer_answer(&ReplicaCheckpoints {
            local_checkpoint: -1,
            max_seq_no: 0
        }));
    }
}
