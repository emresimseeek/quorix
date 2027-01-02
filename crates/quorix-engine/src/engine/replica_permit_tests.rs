//! The check of the primary term and the apply of a batch are one step: a raise of the term
//! waits for the applies that run, and a batch of the old term is refused after it.

use std::sync::Arc;

use super::replica::Applied;
use super::*;
use quorix_common::ReplicationFault;

fn op(seq_no: u64, term: u64) -> ReplicatedOp {
    ReplicatedOp {
        seq_no,
        primary_term: term,
        version: 1,
        id: format!("d{seq_no}"),
        kind: OpKind::Index {
            source: Bytes::from_static(br#"{"n":1}"#),
            routing: None,
        },
    }
}

fn is_stale(err: &QuorixError) -> bool {
    matches!(
        err,
        QuorixError::Replication {
            fault: ReplicationFault::StalePrimaryTerm { .. },
            ..
        }
    )
}

#[test]
fn a_batch_of_the_old_term_is_refused_after_the_raise() {
    let engine = SingleNodeEngine::new().expect("engine");
    let uuid = engine
        .create_index(
            "idx",
            br#"{"mappings":{"properties":{"n":{"type":"long"}}}}"#,
        )
        .expect("index")
        .uuid;
    engine
        .apply_replicated_ops(&uuid, 1, vec![op(0, 1)], false)
        .expect("old primary");
    engine.set_primary_term(&uuid, 2).expect("raise");
    let err = engine
        .apply_replicated_ops(&uuid, 1, vec![op(1, 1)], false)
        .expect_err("refused");
    assert!(is_stale(&err));
    assert_eq!(engine.checkpoints(&uuid).expect("cp").max_seq_no, 0);
}

#[test]
fn the_raise_waits_for_a_batch_that_passed_the_check() {
    let engine = SingleNodeEngine::new().expect("engine");
    let uuid = engine
        .create_index(
            "idx",
            br#"{"mappings":{"properties":{"n":{"type":"long"}}}}"#,
        )
        .expect("index")
        .uuid;
    let shard = engine.shard_by_key(ShardKey::whole(uuid)).expect("shard");
    // A batch of the old term is between its check and its end.
    let applying = shard.repl.permits.acquire_shared();
    let raiser = {
        let engine = Arc::clone(&engine);
        std::thread::spawn(move || engine.set_primary_term(&uuid, 2))
    };
    // The raise is registered and blocked; the term has not changed.
    let guard = std::time::Instant::now();
    while !shard.repl.permits.exclusive_is_waiting() {
        assert!(
            guard.elapsed() < std::time::Duration::from_secs(60),
            "no raise"
        );
        std::thread::yield_now();
    }
    assert_eq!(shard.repl.term(), 1);
    // A new batch queues behind the raise and then sees the new term.
    drop(applying);
    assert_eq!(raiser.join().expect("thread").expect("raise"), 2);
    let err = engine
        .apply_replicated_ops(&uuid, 1, vec![op(0, 1)], false)
        .expect_err("refused");
    assert!(is_stale(&err));
}

#[test]
fn a_late_duplicate_does_not_bring_back_a_deleted_document_after_its_tombstone_is_gone() {
    let engine = SingleNodeEngine::new().expect("engine");
    let uuid = engine
        .create_index(
            "idx",
            br#"{"mappings":{"properties":{"n":{"type":"long"}}}}"#,
        )
        .expect("index")
        .uuid;
    let index_op = ReplicatedOp {
        id: "x".to_owned(),
        ..op(0, 1)
    };
    let delete_op = ReplicatedOp {
        seq_no: 1,
        id: "x".to_owned(),
        kind: OpKind::Delete,
        ..op(1, 1)
    };
    engine
        .apply_replicated_ops(&uuid, 1, vec![index_op.clone()], true)
        .expect("index");
    engine
        .apply_replicated_ops(&uuid, 1, vec![delete_op], true)
        .expect("delete");
    let shard = engine.shard_by_key(ShardKey::whole(uuid)).expect("shard");
    let vmap = shard.pool.live_version_map();
    // The tombstone is forgotten, as `index.gc_deletes` does after its time.
    assert_eq!(vmap.prune_deleted_at(u64::MAX / 2, 0), 1);
    assert!(vmap.get_or_published("x").is_none());
    engine
        .apply_replicated_ops(&uuid, 1, vec![index_op], true)
        .expect("late duplicate");
    assert!(
        engine
            .get_doc("idx", "x", true, false)
            .expect("get")
            .is_none()
    );
}

#[test]
fn a_delete_that_settles_late_keeps_the_source_of_a_newer_write() {
    let engine = SingleNodeEngine::new().expect("engine");
    let uuid = engine
        .create_index(
            "idx",
            br#"{"mappings":{"properties":{"n":{"type":"long"}}}}"#,
        )
        .expect("index")
        .uuid;
    let shard = engine.shard_by_key(ShardKey::whole(uuid)).expect("shard");
    // The batch with the delete has changed the version map and waits for the shard lock.
    shard
        .pool
        .apply_replicated_delete(
            "d1",
            PrimaryTerm::new(1),
            ReplicatedStamp {
                seq_no: SeqNo::from_raw(0).expect("seq"),
                version: Some(1),
            },
            0,
            None,
        )
        .expect("delete")
        .expect("applied");
    // Another batch writes the document again and ends first.
    engine
        .apply_replicated_ops(&uuid, 1, vec![op(1, 1)], false)
        .expect("newer write");
    engine.settle_applied(
        &shard,
        &[Applied {
            seq_no: 0,
            id: "d1".to_owned(),
            is_delete: true,
            stale: false,
            flushed: false,
            source: None,
            routing: None,
        }],
    );
    let doc = engine
        .get_doc("idx", "d1", true, false)
        .expect("get")
        .expect("the newer document");
    assert_eq!(doc.seq_no, 1);
}

struct DetachOnBegin {
    engine: Arc<SingleNodeEngine>,
    uuid: IndexUuid,
}

impl crate::replication::ReplicationHook for DetachOnBegin {
    fn begin_write(
        &self,
        _uuid: &IndexUuid,
        _index: &str,
        _wait_for_active_shards: Option<&str>,
    ) -> QuorixResult<crate::replication::WritePermit> {
        self.engine
            .detach_unit_zero(self.uuid)
            .expect("detach unit zero");
        Ok(crate::replication::WritePermit {
            term: 2,
            guard: Box::new(()),
        })
    }

    fn replicate(&self, _batch: OpBatch) -> QuorixResult<crate::replication::ShardAck> {
        panic!("detached shard must never replicate");
    }
}

#[test]
fn a_detached_shard_refuses_a_write_that_waited_for_a_permit() {
    let engine = SingleNodeEngine::new().expect("engine");
    let uuid = engine
        .create_index(
            "idx",
            br#"{"mappings":{"properties":{"n":{"type":"long"}}}}"#,
        )
        .expect("index")
        .uuid;
    let shard = engine.shard_by_key(ShardKey::whole(uuid)).expect("shard");
    engine
        .set_replication_hook(Arc::new(DetachOnBegin {
            engine: Arc::clone(&engine),
            uuid,
        }))
        .expect("set hook");

    let mut batch = WriteBatch::default();
    let err = engine
        .begin_primary_write(&mut batch, &shard, &WriteOptions::default())
        .expect_err("detached shard must refuse writes");
    assert!(matches!(
        err,
        QuorixError::Replication {
            fault: ReplicationFault::NotPrimary,
            ..
        }
    ));
    assert!(shard.is_detached());
    assert!(batch.permits.is_empty());
    assert_eq!(shard.pool.live_version_map().max_seq_no().as_i64(), -1);

    // Calling again after detach also refuses without calling the hook.
    let err2 = engine
        .begin_primary_write(&mut batch, &shard, &WriteOptions::default())
        .expect_err("still detached");
    assert!(matches!(
        err2,
        QuorixError::Replication {
            fault: ReplicationFault::NotPrimary,
            ..
        }
    ));
}

#[test]
fn quiesce_detaches_and_abandon_recovery_clears_detached() {
    let engine = SingleNodeEngine::new().expect("engine");
    let uuid = engine
        .create_index(
            "rec_idx",
            br#"{"mappings":{"properties":{"n":{"type":"long"}}}}"#,
        )
        .expect("index")
        .uuid;
    let key = ShardKey::whole(uuid);
    let shard = engine.shard_by_key(key).expect("shard");
    super::recovery::quiesce(&shard);
    assert!(shard.is_detached());
    assert!(shard.merges_stopped.load(Ordering::Acquire));

    let mut batch = WriteBatch::default();
    let err = engine
        .begin_primary_write(&mut batch, &shard, &WriteOptions::default())
        .expect_err("quiesced shard must refuse waiting writer");
    assert!(matches!(
        err,
        QuorixError::Replication {
            fault: ReplicationFault::NotPrimary,
            ..
        }
    ));

    engine.recoveries.lock().expect("lock").insert(
        key,
        super::recovery::RecoveryEntry::for_test(Arc::clone(&shard)),
    );
    engine.abandon_recovery(key, true);
    assert!(!shard.is_detached());
    assert!(!shard.merges_stopped.load(Ordering::Acquire));
}

type RecordedTimeouts = std::sync::Mutex<Vec<(ShardKey, Option<std::time::Duration>)>>;

struct RecordingTimeoutHook {
    timeouts: Arc<RecordedTimeouts>,
    fail_second: Option<ShardKey>,
    replicated: Arc<std::sync::Mutex<Vec<(ShardKey, bool)>>>,
    first_dropped: Option<Arc<std::sync::atomic::AtomicBool>>,
}

impl crate::replication::ReplicationHook for RecordingTimeoutHook {
    fn begin_write(
        &self,
        _uuid: &IndexUuid,
        _index: &str,
        _wait_for_active_shards: Option<&str>,
    ) -> QuorixResult<crate::replication::WritePermit> {
        Ok(crate::replication::WritePermit {
            term: 1,
            guard: Box::new(()),
        })
    }

    fn begin_write_shard(
        &self,
        key: ShardKey,
        index: &str,
        _wait_for_active_shards: Option<&str>,
        timeout: Option<std::time::Duration>,
    ) -> QuorixResult<crate::replication::WritePermit> {
        self.timeouts.lock().expect("lock").push((key, timeout));
        if self.fail_second == Some(key) {
            return Err(QuorixError::UnavailableShards {
                index: index.to_owned(),
                index_uuid: Some(key.uuid.to_string()),
                shard: Some(ShardId::new(key.shard)),
                reason:
                    "primary shard is not active (state: Promoting); timeout while waiting for it"
                        .to_owned(),
            });
        }
        Ok(crate::replication::WritePermit {
            term: 1,
            guard: Box::new(()),
        })
    }

    fn replicate(&self, batch: OpBatch) -> QuorixResult<crate::replication::ShardAck> {
        let dropped = self
            .first_dropped
            .as_ref()
            .is_some_and(|flag| flag.load(Ordering::Acquire));
        self.replicated
            .lock()
            .expect("lock")
            .push((batch.key, dropped));
        Ok(crate::replication::ShardAck::single())
    }
}

struct DropFlag(Arc<std::sync::atomic::AtomicBool>);

impl Drop for DropFlag {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Release);
    }
}

#[derive(Default)]
struct FlushAndWaitHook {
    events: Arc<std::sync::Mutex<Vec<String>>>,
    timeouts: Arc<RecordedTimeouts>,
    clock: Option<Arc<std::sync::Mutex<Instant>>>,
    advance_on_replicate: Option<std::time::Duration>,
    permits_live: Arc<std::sync::atomic::AtomicUsize>,
    fail_keys: Arc<std::sync::Mutex<std::collections::BTreeSet<ShardKey>>>,
    fail_once_zero: Arc<std::sync::Mutex<std::collections::BTreeSet<ShardKey>>>,
}

struct LivePermitGuard(Arc<std::sync::atomic::AtomicUsize>);

impl Drop for LivePermitGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

impl crate::replication::ReplicationHook for FlushAndWaitHook {
    fn begin_write(
        &self,
        _uuid: &IndexUuid,
        _index: &str,
        _wait_for_active_shards: Option<&str>,
    ) -> QuorixResult<crate::replication::WritePermit> {
        Ok(crate::replication::WritePermit {
            term: 1,
            guard: Box::new(()),
        })
    }

    fn begin_write_shard(
        &self,
        key: ShardKey,
        index: &str,
        _wait_for_active_shards: Option<&str>,
        timeout: Option<std::time::Duration>,
    ) -> QuorixResult<crate::replication::WritePermit> {
        let held = self.permits_live.load(Ordering::Acquire);
        self.timeouts.lock().expect("lock").push((key, timeout));
        self.events
            .lock()
            .expect("lock")
            .push(format!("begin:{index}:{timeout:?}:held={held}"));
        let refuse_zero = timeout == Some(std::time::Duration::ZERO)
            && self.fail_once_zero.lock().expect("lock").remove(&key);
        if refuse_zero || self.fail_keys.lock().expect("lock").contains(&key) {
            return Err(QuorixError::UnavailableShards {
                index: index.to_owned(),
                index_uuid: Some(key.uuid.to_string()),
                shard: Some(ShardId::new(key.shard)),
                reason:
                    "primary shard is not active (state: Promoting); timeout while waiting for it"
                        .to_owned(),
            });
        }
        self.permits_live.fetch_add(1, Ordering::AcqRel);
        Ok(crate::replication::WritePermit {
            term: 1,
            guard: Box::new(LivePermitGuard(Arc::clone(&self.permits_live))),
        })
    }

    fn replicate(&self, batch: OpBatch) -> QuorixResult<crate::replication::ShardAck> {
        if let (Some(clock), Some(step)) = (&self.clock, self.advance_on_replicate) {
            let mut now = clock.lock().expect("clock");
            *now += step;
        }
        self.events
            .lock()
            .expect("lock")
            .push(format!("replicate:{}", batch.index));
        Ok(crate::replication::ShardAck::single())
    }
}

#[test]
fn a_blocked_second_shard_flushes_and_releases_the_first_before_waiting() {
    let engine = SingleNodeEngine::new().expect("engine");
    let a = engine
        .create_index(
            "idx_a",
            br#"{"mappings":{"properties":{"n":{"type":"long"}}}}"#,
        )
        .expect("idx_a")
        .uuid;
    let b = engine
        .create_index(
            "idx_b",
            br#"{"mappings":{"properties":{"n":{"type":"long"}}}}"#,
        )
        .expect("idx_b")
        .uuid;
    let key_a = ShardKey::whole(a);
    let key_b = ShardKey::whole(b);
    let shard_a = engine.shard_by_key(key_a).expect("shard a");
    let shard_b = engine.shard_by_key(key_b).expect("shard b");
    let hook = Arc::new(FlushAndWaitHook {
        fail_once_zero: Arc::new(std::sync::Mutex::new([key_b].into_iter().collect())),
        ..Default::default()
    });
    engine
        .set_replication_hook(Arc::clone(&hook) as Arc<dyn crate::replication::ReplicationHook>)
        .expect("set hook");

    let t0 = Instant::now();
    let clock = || t0;
    let mut batch = WriteBatch {
        timeout: Some(std::time::Duration::from_secs(12)),
        ..Default::default()
    };
    engine
        .begin_primary_write_with_clock(&mut batch, &shard_a, &WriteOptions::default(), &clock)
        .expect("first shard permit");
    batch
        .ops
        .insert(key_a, ("idx_a".to_owned(), vec![op(0, 1)]));
    engine
        .begin_primary_write_with_clock(
            &mut batch,
            &shard_b,
            &WriteOptions {
                timeout: Some(std::time::Duration::from_secs(30)),
                ..Default::default()
            },
            &clock,
        )
        .expect("second shard waits after first is flushed and released");

    assert_eq!(batch.flushes.len(), 1);
    assert!(batch.flushes[0].acks.get(&key_a).is_some_and(Result::is_ok));
    assert!(!batch.permits.contains_key(&key_a));
    assert!(batch.permits.contains_key(&key_b));
    assert_eq!(batch.timeout, Some(std::time::Duration::from_secs(30)));
    let events = hook.events.lock().expect("lock").clone();
    assert_eq!(
        events,
        vec![
            "begin:idx_a:Some(12s):held=0",
            "begin:idx_b:Some(0ns):held=1",
            "replicate:idx_a",
            "begin:idx_b:Some(12s):held=0",
        ]
    );
}

#[test]
fn multiple_closed_shards_share_one_request_deadline() {
    let engine = SingleNodeEngine::new().expect("engine");
    let a = engine
        .create_index("a", br#"{"mappings":{"properties":{"n":{"type":"long"}}}}"#)
        .expect("a")
        .uuid;
    let b = engine
        .create_index("b", br#"{"mappings":{"properties":{"n":{"type":"long"}}}}"#)
        .expect("b")
        .uuid;
    let c = engine
        .create_index("c", br#"{"mappings":{"properties":{"n":{"type":"long"}}}}"#)
        .expect("c")
        .uuid;
    let key_a = ShardKey::whole(a);
    let key_b = ShardKey::whole(b);
    let key_c = ShardKey::whole(c);
    let shard_a = engine.shard_by_key(key_a).expect("shard a");
    let shard_b = engine.shard_by_key(key_b).expect("shard b");
    let shard_c = engine.shard_by_key(key_c).expect("shard c");
    let t0 = Instant::now();
    let clock = Arc::new(std::sync::Mutex::new(t0));
    let hook = Arc::new(FlushAndWaitHook {
        clock: Some(Arc::clone(&clock)),
        advance_on_replicate: Some(std::time::Duration::from_secs(5)),
        fail_keys: Arc::new(std::sync::Mutex::new([key_b, key_c].into_iter().collect())),
        ..Default::default()
    });
    engine
        .set_replication_hook(Arc::clone(&hook) as Arc<dyn crate::replication::ReplicationHook>)
        .expect("set hook");

    let now = || *clock.lock().expect("clock");
    let mut batch = WriteBatch {
        timeout: Some(std::time::Duration::from_secs(60)),
        ..Default::default()
    };
    engine
        .begin_primary_write_with_clock(&mut batch, &shard_a, &WriteOptions::default(), &now)
        .expect("a ok");
    batch.ops.insert(key_a, ("a".to_owned(), vec![op(0, 1)]));

    // 20s elapsed before B; flushing A advances the clock another 5s, so B gets only 35s.
    *clock.lock().expect("clock") = t0 + std::time::Duration::from_secs(20);
    let err_b = engine
        .begin_primary_write_with_clock(&mut batch, &shard_b, &WriteOptions::default(), &now)
        .expect_err("b stays closed");
    assert!(matches!(err_b, QuorixError::UnavailableShards { .. }));
    assert_eq!(batch.flushes.len(), 1);
    assert!(batch.permits.is_empty());

    // Item-level timeout caps wait when smaller than remaining request budget (20s left vs 10s).
    *clock.lock().expect("clock") = t0 + std::time::Duration::from_secs(40);
    let err_c1 = engine
        .begin_primary_write_with_clock(
            &mut batch,
            &shard_c,
            &WriteOptions {
                timeout: Some(std::time::Duration::from_secs(10)),
                ..Default::default()
            },
            &now,
        )
        .expect_err("c stays closed");
    assert!(matches!(err_c1, QuorixError::UnavailableShards { .. }));

    // Once the shared deadline is exhausted, a fresh permit check gets 0ns immediately and a
    // second closed shard while holding a permit skips waiting and extra flushing.
    *clock.lock().expect("clock") = t0 + std::time::Duration::from_secs(60);
    let err_c2 = engine
        .begin_primary_write_with_clock(&mut batch, &shard_c, &WriteOptions::default(), &now)
        .expect_err("c expired");
    assert!(matches!(err_c2, QuorixError::UnavailableShards { .. }));

    hook.fail_keys.lock().expect("lock").remove(&key_a);
    engine
        .begin_primary_write_with_clock(&mut batch, &shard_a, &WriteOptions::default(), &now)
        .expect("a open at deadline");
    let err_c3 = engine
        .begin_primary_write_with_clock(&mut batch, &shard_c, &WriteOptions::default(), &now)
        .expect_err("c expired while holding a");
    assert!(matches!(err_c3, QuorixError::UnavailableShards { .. }));
    assert_eq!(batch.flushes.len(), 1);
    assert!(batch.permits.contains_key(&key_a));

    assert_eq!(
        *hook.timeouts.lock().expect("lock"),
        vec![
            (key_a, Some(std::time::Duration::from_secs(60))),
            (key_b, Some(std::time::Duration::ZERO)),
            (key_b, Some(std::time::Duration::from_secs(35))),
            (key_c, Some(std::time::Duration::from_secs(10))),
            (key_c, Some(std::time::Duration::ZERO)),
            (key_a, Some(std::time::Duration::ZERO)),
            (key_c, Some(std::time::Duration::ZERO)),
        ]
    );
}

#[test]
fn replicate_batch_drops_each_shards_permit_as_soon_as_it_finishes() {
    let engine = SingleNodeEngine::new().expect("engine");
    let a = engine
        .create_index("a", br#"{"mappings":{"properties":{"n":{"type":"long"}}}}"#)
        .expect("a")
        .uuid;
    let b = engine
        .create_index("b", br#"{"mappings":{"properties":{"n":{"type":"long"}}}}"#)
        .expect("b")
        .uuid;
    let (low, high) = if ShardKey::whole(a) < ShardKey::whole(b) {
        (ShardKey::whole(a), ShardKey::whole(b))
    } else {
        (ShardKey::whole(b), ShardKey::whole(a))
    };
    let low_dropped = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let high_dropped = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let replicated = Arc::new(std::sync::Mutex::new(Vec::new()));
    engine
        .set_replication_hook(Arc::new(RecordingTimeoutHook {
            timeouts: Arc::new(std::sync::Mutex::new(Vec::new())),
            fail_second: None,
            replicated: Arc::clone(&replicated),
            first_dropped: Some(Arc::clone(&low_dropped)),
        }))
        .expect("set hook");

    let mut batch = WriteBatch::default();
    batch.permits.insert(
        low,
        crate::replication::WritePermit {
            term: 1,
            guard: Box::new(DropFlag(Arc::clone(&low_dropped))),
        },
    );
    batch.permits.insert(
        high,
        crate::replication::WritePermit {
            term: 1,
            guard: Box::new(DropFlag(Arc::clone(&high_dropped))),
        },
    );
    drop(engine.replicate_batch(batch));
    assert_eq!(
        *replicated.lock().expect("lock"),
        vec![(low, false), (high, true)]
    );
    assert!(low_dropped.load(Ordering::Acquire));
    assert!(high_dropped.load(Ordering::Acquire));
}

struct NoopPermitHook {
    mode: std::sync::Mutex<NoopHookMode>,
    timeouts: std::sync::Mutex<Vec<(ShardKey, Option<std::time::Duration>)>>,
    replicated: std::sync::Mutex<Vec<(ShardKey, usize, usize)>>,
    permits_live: Arc<std::sync::atomic::AtomicUsize>,
}

enum NoopHookMode {
    Unavailable,
    NotPrimary,
    Open,
}

impl crate::replication::ReplicationHook for NoopPermitHook {
    fn begin_write(
        &self,
        _uuid: &IndexUuid,
        _index: &str,
        _wait_for_active_shards: Option<&str>,
    ) -> QuorixResult<crate::replication::WritePermit> {
        Ok(crate::replication::WritePermit {
            term: 1,
            guard: Box::new(()),
        })
    }

    fn begin_write_shard(
        &self,
        key: ShardKey,
        index: &str,
        _wait_for_active_shards: Option<&str>,
        timeout: Option<std::time::Duration>,
    ) -> QuorixResult<crate::replication::WritePermit> {
        self.timeouts.lock().expect("lock").push((key, timeout));
        match *self.mode.lock().expect("mode") {
            NoopHookMode::Unavailable => Err(QuorixError::UnavailableShards {
                index: index.to_owned(),
                index_uuid: Some(key.uuid.to_string()),
                shard: Some(ShardId::new(key.shard)),
                reason: "promoting".to_owned(),
            }),
            NoopHookMode::NotPrimary => Err(QuorixError::Replication {
                fault: ReplicationFault::NotPrimary,
                reason: "not primary".to_owned(),
            }),
            NoopHookMode::Open => {
                self.permits_live.fetch_add(1, Ordering::AcqRel);
                Ok(crate::replication::WritePermit {
                    term: 1,
                    guard: Box::new(LivePermitGuard(Arc::clone(&self.permits_live))),
                })
            }
        }
    }

    fn replicate(&self, batch: OpBatch) -> QuorixResult<crate::replication::ShardAck> {
        let held = self.permits_live.load(Ordering::Acquire);
        self.replicated
            .lock()
            .expect("lock")
            .push((batch.key, batch.ops.len(), held));
        Ok(crate::replication::ShardAck::single())
    }
}

#[test]
fn pending_noops_acquire_non_blocking_permit_and_respect_faults() {
    let engine = SingleNodeEngine::new().expect("engine");
    let uuid = engine
        .create_index(
            "idx",
            br#"{"mappings":{"properties":{"n":{"type":"long"}}}}"#,
        )
        .expect("idx")
        .uuid;
    let key = ShardKey::whole(uuid);
    let shard = engine.shard_by_key(key).expect("shard");
    let permits_live = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let hook = Arc::new(NoopPermitHook {
        mode: std::sync::Mutex::new(NoopHookMode::Unavailable),
        timeouts: std::sync::Mutex::new(Vec::new()),
        replicated: std::sync::Mutex::new(Vec::new()),
        permits_live: Arc::clone(&permits_live),
    });
    engine
        .set_replication_hook(Arc::clone(&hook) as Arc<dyn crate::replication::ReplicationHook>)
        .expect("set hook");

    let noop = |seq_no| ReplicatedOp {
        seq_no,
        primary_term: 1,
        version: 0,
        id: String::new(),
        kind: OpKind::NoOp,
    };

    // Blocked/promoting shard leaves the queued no-op untouched.
    shard.repl.lock_noops().push(noop(0));
    engine.pending_noops.fetch_add(1, Ordering::AcqRel);
    drop(engine.replicate_batch(WriteBatch::default()));
    assert_eq!(shard.repl.lock_noops().len(), 1);
    assert_eq!(engine.pending_noops.load(Ordering::Acquire), 1);
    assert!(hook.replicated.lock().expect("lock").is_empty());

    // Open shard acquires a non-blocking permit, replicates the no-op under it, and releases it.
    *hook.mode.lock().expect("mode") = NoopHookMode::Open;
    drop(engine.replicate_batch(WriteBatch::default()));
    assert!(shard.repl.lock_noops().is_empty());
    assert_eq!(engine.pending_noops.load(Ordering::Acquire), 0);
    assert_eq!(*hook.replicated.lock().expect("lock"), vec![(key, 1, 1)]);
    assert_eq!(permits_live.load(Ordering::Acquire), 0);

    // Losing primary drops queued no-ops and decrements pending_noops without replicating.
    *hook.mode.lock().expect("mode") = NoopHookMode::NotPrimary;
    shard.repl.lock_noops().push(noop(1));
    engine.pending_noops.fetch_add(1, Ordering::AcqRel);
    drop(engine.replicate_batch(WriteBatch::default()));
    assert!(shard.repl.lock_noops().is_empty());
    assert_eq!(engine.pending_noops.load(Ordering::Acquire), 0);
    assert_eq!(hook.replicated.lock().expect("lock").len(), 1);
    assert_eq!(
        *hook.timeouts.lock().expect("lock"),
        vec![
            (key, Some(std::time::Duration::ZERO)),
            (key, Some(std::time::Duration::ZERO)),
            (key, Some(std::time::Duration::ZERO)),
        ]
    );
}

struct ClusteredMock;

impl crate::cluster_service::ClusterService for ClusteredMock {
    fn local_node_id(&self) -> quorix_common::NodeId {
        quorix_common::NodeId::new("n1").expect("node id")
    }
    fn cluster_manager(&self) -> Option<quorix_common::NodeId> {
        None
    }
    fn is_clustered(&self) -> bool {
        true
    }
    fn node_http(
        &self,
        _node: &quorix_common::NodeId,
        _request: crate::cluster_service::NodeHttpRequest,
    ) -> quorix_common::BoxFuture<'_, QuorixResult<crate::cluster_service::NodeHttpResponse>> {
        Box::pin(std::future::ready(Err(QuorixError::IllegalState {
            reason: "unused in test".to_owned(),
        })))
    }
}

#[test]
fn finish_recovery_without_global_checkpoint_drops_ops_on_standalone_node() {
    let engine = SingleNodeEngine::new().expect("engine");
    let uuid = engine
        .create_index(
            "standalone",
            br#"{"mappings":{"properties":{"n":{"type":"long"}}}}"#,
        )
        .expect("index")
        .uuid;
    engine
        .finish_unit_recovery(
            "standalone",
            0,
            -1,
            2,
            None,
            vec![op(0, 1), op(1, 2), op(2, 2)],
            false,
        )
        .expect("recover standalone");
    assert_eq!(engine.untracked_retained_budget.used_bytes(), 0);
    assert!(matches!(
        engine.ops_above(&uuid, -1),
        Err(QuorixError::Replication {
            fault: ReplicationFault::OpsNotRetained,
            ..
        })
    ));
}

#[test]
fn finish_recovery_without_global_checkpoint_keeps_logged_ops_and_forgets_through_hole() {
    struct NoopHook;
    impl crate::replication::ReplicationHook for NoopHook {
        fn begin_write(
            &self,
            _uuid: &IndexUuid,
            _index: &str,
            _wait_for_active_shards: Option<&str>,
        ) -> QuorixResult<crate::replication::WritePermit> {
            Ok(crate::replication::WritePermit {
                term: 1,
                guard: Box::new(()),
            })
        }
        fn replicate(&self, _batch: crate::replication::OpBatch) -> QuorixResult<ShardAck> {
            Ok(ShardAck::single())
        }
    }

    let engine = SingleNodeEngine::new().expect("engine");
    engine.set_cluster(Arc::new(ClusteredMock));
    let clean = engine
        .create_index(
            "clean",
            br#"{"mappings":{"properties":{"n":{"type":"long"}}}}"#,
        )
        .expect("clean index")
        .uuid;
    let holed = engine
        .create_index(
            "holed",
            br#"{"mappings":{"properties":{"n":{"type":"long"}}}}"#,
        )
        .expect("holed index")
        .uuid;

    // Without a global checkpoint, contiguous logged operations are kept with their real terms,
    // the global checkpoint stays unset (-1), and installing the replication hook keeps them.
    engine
        .finish_unit_recovery(
            "clean",
            0,
            -1,
            2,
            None,
            vec![op(0, 1), op(1, 2), op(2, 2)],
            false,
        )
        .expect("recover clean");
    // A committed seq missing from the WAL (seq 1) forces forgetting through that hole.
    engine
        .finish_unit_recovery("holed", 0, 2, 2, None, vec![op(0, 1), op(2, 2)], false)
        .expect("recover holed");

    engine
        .set_replication_hook(Arc::new(NoopHook))
        .expect("set hook");

    assert_eq!(engine.checkpoints(&clean).expect("clean cp").global, -1);
    let kept = engine.ops_above(&clean, -1).expect("clean ops above -1");
    assert_eq!(
        kept.iter()
            .map(|o| (o.seq_no, o.primary_term))
            .collect::<Vec<_>>(),
        vec![(0, 1), (1, 2), (2, 2)]
    );

    assert_eq!(engine.checkpoints(&holed).expect("holed cp").global, -1);
    assert!(matches!(
        engine.ops_above(&holed, 0),
        Err(QuorixError::Replication {
            fault: ReplicationFault::OpsNotRetained,
            ..
        })
    ));
    let after_hole = engine.ops_above(&holed, 1).expect("holed ops above 1");
    assert_eq!(
        after_hole
            .iter()
            .map(|o| (o.seq_no, o.primary_term))
            .collect::<Vec<_>>(),
        vec![(2, 2)]
    );
}

#[test]
fn untracked_recovery_budget_caps_node_and_releases_on_checkpoint_close_and_delete() {
    let engine = SingleNodeEngine::new().expect("engine");
    engine.set_cluster(Arc::new(ClusteredMock));
    let ops = vec![op(0, 1), op(1, 2)];
    let shard_bytes: usize = ops.iter().map(ReplicatedOp::heap_bytes).sum();
    // Allow exactly two shards at once; the third must forget through top.
    engine
        .untracked_retained_budget
        .set_max_for_test(shard_bytes * 2);

    let u1 = engine
        .create_index(
            "u1",
            br#"{"mappings":{"properties":{"n":{"type":"long"}}}}"#,
        )
        .expect("u1")
        .uuid;
    let u2 = engine
        .create_index(
            "u2",
            br#"{"mappings":{"properties":{"n":{"type":"long"}}}}"#,
        )
        .expect("u2")
        .uuid;
    let u3 = engine
        .create_index(
            "u3",
            br#"{"mappings":{"properties":{"n":{"type":"long"}}}}"#,
        )
        .expect("u3")
        .uuid;

    engine
        .finish_unit_recovery("u1", 0, -1, 2, None, ops.clone(), false)
        .expect("recover u1");
    engine
        .finish_unit_recovery("u2", 0, -1, 2, None, ops.clone(), false)
        .expect("recover u2");
    engine
        .finish_unit_recovery("u3", 0, -1, 2, None, ops, false)
        .expect("recover u3");

    assert_eq!(
        engine.untracked_retained_budget.used_bytes(),
        shard_bytes * 2
    );
    assert_eq!(engine.ops_above(&u1, -1).expect("u1 ops").len(), 2);
    assert_eq!(engine.ops_above(&u2, -1).expect("u2 ops").len(), 2);
    assert!(matches!(
        engine.ops_above(&u3, -1),
        Err(QuorixError::Replication {
            fault: ReplicationFault::OpsNotRetained,
            ..
        })
    ));

    // Advancing global_checkpoint releases the covered op on u1.
    engine
        .set_global_checkpoint(&u1, 0)
        .expect("raise global checkpoint on u1");
    assert_eq!(
        engine.untracked_retained_budget.used_bytes(),
        shard_bytes * 2 - op(0, 1).heap_bytes()
    );
    // Closing u1 releases its remaining op.
    engine.close_index("u1").expect("close u1");
    assert_eq!(engine.untracked_retained_budget.used_bytes(), shard_bytes);
    // Deleting u2 drops its shard and releases the rest of the budget.
    engine.delete_index("u2").expect("delete u2");
    assert_eq!(engine.untracked_retained_budget.used_bytes(), 0);
}

#[test]
fn finish_recovery_accepts_legacy_copy_to_records_under_strict_and_bad_target() {
    let engine = SingleNodeEngine::new().expect("engine");
    let uuid = engine
        .create_index(
            "legacy_ct",
            br#"{
                "mappings": {
                    "dynamic": "strict",
                    "properties": {
                        "kw_num": { "type": "keyword", "copy_to": "num_dst" },
                        "num_dst": { "type": "long" },
                        "src": { "type": "keyword", "copy_to": "unmapped_dst" }
                    }
                }
            }"#,
        )
        .expect("index")
        .uuid;

    // Live primary writes still enforce target-type coercion and strict dynamic mapping.
    assert!(matches!(
        engine.index_doc(
            "legacy_ct",
            Some("bad_live"),
            br#"{"kw_num":"not_a_number"}"#,
            &WriteOptions::default(),
        ),
        Err(QuorixError::MapperParsing { .. })
    ));
    assert!(matches!(
        engine.index_doc(
            "legacy_ct",
            Some("strict_live"),
            br#"{"src":"hello"}"#,
            &WriteOptions::default(),
        ),
        Err(QuorixError::StrictDynamicMapping { .. })
    ));

    // Records acknowledged by an older release replay cleanly on startup recovery.
    let legacy_ops = vec![
        ReplicatedOp {
            seq_no: 0,
            primary_term: 1,
            version: 1,
            id: "old_bad".to_owned(),
            kind: OpKind::Index {
                source: Bytes::from_static(br#"{"kw_num":"not_a_number"}"#),
                routing: None,
            },
        },
        ReplicatedOp {
            seq_no: 1,
            primary_term: 1,
            version: 1,
            id: "old_strict".to_owned(),
            kind: OpKind::Index {
                source: Bytes::from_static(br#"{"src":"hello"}"#),
                routing: None,
            },
        },
    ];
    engine
        .finish_unit_recovery("legacy_ct", 0, -1, 1, None, legacy_ops, false)
        .expect("recover legacy copy_to records");
    for id in ["old_bad", "old_strict"] {
        assert!(
            engine
                .get_doc("legacy_ct", id, true, false)
                .expect("get recovered doc")
                .is_some(),
            "recovered document {id} missing"
        );
    }

    // Replica apply uses the same lenient path and does not leave the replica blocked.
    engine
        .apply_replicated_ops(
            &uuid,
            1,
            vec![ReplicatedOp {
                seq_no: 2,
                primary_term: 1,
                version: 1,
                id: "rep_bad".to_owned(),
                kind: OpKind::Index {
                    source: Bytes::from_static(br#"{"kw_num":"still_not_a_number"}"#),
                    routing: None,
                },
            }],
            true,
        )
        .expect("replica apply legacy copy_to record");
    assert!(
        engine
            .get_doc("legacy_ct", "rep_bad", true, false)
            .expect("get replicated doc")
            .is_some()
    );

    // Resize copy (`_split`/`_shrink`/`_clone` via `resize_copy_target`) also uses the lenient
    // path so documents acknowledged before stricter `copy_to` checks can still be copied.
    let resize_target_uuid = engine
        .create_index(
            "legacy_ct_copy",
            br#"{
                "mappings": {
                    "dynamic": "strict",
                    "properties": {
                        "kw_num": { "type": "keyword", "copy_to": "num_dst" },
                        "num_dst": { "type": "long" },
                        "src": { "type": "keyword", "copy_to": "unmapped_dst" }
                    }
                }
            }"#,
        )
        .expect("resize target index")
        .uuid;
    engine
        .index_doc(
            "legacy_ct_copy",
            Some("resize_bad"),
            br#"{"kw_num":"not_a_number"}"#,
            &WriteOptions {
                resize_copy_target: Some(resize_target_uuid),
                ..WriteOptions::default()
            },
        )
        .expect("resize copy bad mapped copy_to");
    engine
        .index_doc(
            "legacy_ct_copy",
            Some("resize_strict"),
            br#"{"src":"hello"}"#,
            &WriteOptions {
                resize_copy_target: Some(resize_target_uuid),
                ..WriteOptions::default()
            },
        )
        .expect("resize copy strict unmapped copy_to");
    for id in ["resize_bad", "resize_strict"] {
        assert!(
            engine
                .get_doc("legacy_ct_copy", id, true, false)
                .expect("get copied doc")
                .is_some(),
            "copied document {id} missing"
        );
    }
}
