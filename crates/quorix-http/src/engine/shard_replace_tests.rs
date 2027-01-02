//! Deterministic regression tests for shard replacement, detach, and reopen races (F1, F2, F5).

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex};

use super::*;
use crate::replication::{OpBatch, ReplicationHook, ShardAck, WritePermit};

struct HookState {
    wal_calls: AtomicUsize,
    batch_calls: AtomicUsize,
    wal_in_flight: AtomicBool,
    commit_in_flight: AtomicBool,
    reopen_overlapped_commit: AtomicBool,
    reopen_overlapped_wal: AtomicBool,
    on_commit_entered: Mutex<Option<mpsc::Sender<()>>>,
    on_commit_release: Mutex<Option<mpsc::Receiver<()>>>,
    commit_release_tx: Mutex<Option<mpsc::Sender<()>>>,
    on_wal_entered: Mutex<Option<mpsc::Sender<()>>>,
    on_wal_release: Mutex<Option<mpsc::Receiver<()>>>,
    wal_release_tx: Mutex<Option<mpsc::Sender<()>>>,
    reopen_segments: Mutex<Vec<SegmentUlid>>,
    pending_async_errors: Mutex<BTreeMap<ShardKey, QuorixError>>,
}

impl HookState {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            wal_calls: AtomicUsize::new(0),
            batch_calls: AtomicUsize::new(0),
            wal_in_flight: AtomicBool::new(false),
            commit_in_flight: AtomicBool::new(false),
            reopen_overlapped_commit: AtomicBool::new(false),
            reopen_overlapped_wal: AtomicBool::new(false),
            on_commit_entered: Mutex::new(None),
            on_commit_release: Mutex::new(None),
            commit_release_tx: Mutex::new(None),
            on_wal_entered: Mutex::new(None),
            on_wal_release: Mutex::new(None),
            wal_release_tx: Mutex::new(None),
            reopen_segments: Mutex::new(Vec::new()),
            pending_async_errors: Mutex::new(BTreeMap::new()),
        })
    }

    fn arm_commit_pause(&self) -> (mpsc::Receiver<()>, mpsc::Sender<()>) {
        let (entered_tx, entered_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        *self.on_commit_entered.lock().unwrap() = Some(entered_tx);
        *self.on_commit_release.lock().unwrap() = Some(release_rx);
        *self.commit_release_tx.lock().unwrap() = Some(release_tx.clone());
        (entered_rx, release_tx)
    }

    fn arm_wal_pause(&self) -> (mpsc::Receiver<()>, mpsc::Sender<()>) {
        let (entered_tx, entered_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        *self.on_wal_entered.lock().unwrap() = Some(entered_tx);
        *self.on_wal_release.lock().unwrap() = Some(release_rx);
        *self.wal_release_tx.lock().unwrap() = Some(release_tx.clone());
        (entered_rx, release_tx)
    }

    fn release_commit(&self) {
        if let Some(tx) = self.commit_release_tx.lock().unwrap().take() {
            let _ = tx.send(());
        }
    }

    fn release_wal(&self) {
        if let Some(tx) = self.wal_release_tx.lock().unwrap().take() {
            let _ = tx.send(());
        }
    }
}

struct HookPersistence {
    state: Arc<HookState>,
}

impl NodePersistence for HookPersistence {
    fn on_index_created(&self, _index: &str, _key: ShardKey) -> QuorixResult<()> {
        Ok(())
    }

    fn on_index_deleted(&self, _index: &str, _key: ShardKey) -> QuorixResult<()> {
        Ok(())
    }

    fn on_wal_record(
        &self,
        _index: &str,
        _key: ShardKey,
        _expected_epoch: u64,
        _op: &WalOp<'_>,
    ) -> QuorixResult<()> {
        self.state.wal_calls.fetch_add(1, Ordering::AcqRel);
        let entered = self.state.on_wal_entered.lock().unwrap().take();
        let release = self.state.on_wal_release.lock().unwrap().take();
        if let (Some(entered), Some(release)) = (entered, release) {
            self.state.wal_in_flight.store(true, Ordering::Release);
            let _ = entered.send(());
            let _ = release.recv();
            self.state.wal_in_flight.store(false, Ordering::Release);
        }
        Ok(())
    }

    fn on_wal_records_batch(
        &self,
        _index: &str,
        _key: ShardKey,
        _expected_epoch: u64,
        _primary_term: u64,
        records: Vec<WalBatchEntry>,
    ) -> QuorixResult<()> {
        self.state
            .batch_calls
            .fetch_add(records.len(), Ordering::AcqRel);
        Ok(())
    }

    fn take_async_wal_errors(&self) -> BTreeMap<ShardKey, QuorixError> {
        std::mem::take(&mut *self.state.pending_async_errors.lock().unwrap())
    }

    fn on_segment_flushed(
        &self,
        _index: &str,
        _key: ShardKey,
        _expected_epoch: u64,
        _ulid: SegmentUlid,
        _doc_count: u32,
        _qseg_bytes: &[u8],
        _file_xxh3_128: u128,
        _active_segments: &[(SegmentUlid, u32, u64, u128)],
        _max_seq_no: u64,
        _primary_term: u64,
    ) -> QuorixResult<()> {
        Ok(())
    }

    fn on_segments_flushed_with_outcome(
        &self,
        _index: &str,
        _key: ShardKey,
        _expected_epoch: u64,
        _segs: &[(SegmentUlid, u32, &[u8], u128)],
        _active_segments: &[(SegmentUlid, u32, u64, u128)],
        _max_seq_no: u64,
        _primary_term: u64,
    ) -> QuorixResult<CommitOutcome> {
        let entered = self.state.on_commit_entered.lock().unwrap().take();
        let release = self.state.on_commit_release.lock().unwrap().take();
        if let (Some(entered), Some(release)) = (entered, release) {
            self.state.commit_in_flight.store(true, Ordering::Release);
            let _ = entered.send(());
            let _ = release.recv();
            self.state.commit_in_flight.store(false, Ordering::Release);
        }
        Ok(CommitOutcome::Committed)
    }

    fn reopen_shard_data(
        &self,
        index: &str,
        key: ShardKey,
    ) -> Option<QuorixResult<RecoveredIndexData>> {
        if self.state.commit_in_flight.load(Ordering::Acquire) {
            self.state
                .reopen_overlapped_commit
                .store(true, Ordering::Release);
            self.state.release_commit();
        }
        if self.state.wal_in_flight.load(Ordering::Acquire) {
            self.state
                .reopen_overlapped_wal
                .store(true, Ordering::Release);
            self.state.release_wal();
        }
        let segs = self.state.reopen_segments.lock().unwrap().clone();
        Some(Ok(RecoveredIndexData {
            name: index.to_owned(),
            uuid: key.uuid,
            shard: key.shard,
            shard_dir: PathBuf::new(),
            segment_paths: segs
                .into_iter()
                .map(|u| (u, PathBuf::from(u.to_string()), 0, 0))
                .collect(),
            live_docs: BTreeMap::new(),
            committed_max_seq_no: -1,
            primary_term: 1,
            global_checkpoint: None,
            wal_records: Vec::new(),
        }))
    }
}

struct CountingFailHook {
    fail_calls: Arc<AtomicUsize>,
}

impl ReplicationHook for CountingFailHook {
    fn begin_write(
        &self,
        _uuid: &IndexUuid,
        _index: &str,
        _wait_for_active_shards: Option<&str>,
    ) -> QuorixResult<WritePermit> {
        Ok(WritePermit {
            term: 1,
            guard: Box::new(()),
        })
    }

    fn replicate(&self, _batch: OpBatch) -> QuorixResult<ShardAck> {
        Ok(ShardAck::single())
    }

    fn fail_primary_shard(&self, _key: ShardKey, _index: &str, _err: &QuorixError) {
        self.fail_calls.fetch_add(1, Ordering::AcqRel);
    }
}

fn test_engine(state: Arc<HookState>) -> Arc<SingleNodeEngine> {
    let store = Arc::new(LocalWalMetadataStore::in_memory(
        fresh_uuid(),
        "shard-replace-test",
    ));
    let pools = Arc::new(ThreadPoolRegistry::with_default_for_cores(2).expect("pools"));
    let persistence: Arc<dyn NodePersistence> = Arc::new(HookPersistence { state });
    SingleNodeEngine::with_store_and_persistence(store, pools, 2 * 1024 * 1024, Some(persistence))
        .expect("engine")
}

fn empty_rec(name: &str, uuid: IndexUuid) -> RecoveredIndexData {
    RecoveredIndexData {
        name: name.to_owned(),
        uuid,
        shard: 0,
        shard_dir: PathBuf::new(),
        segment_paths: Vec::new(),
        live_docs: BTreeMap::new(),
        committed_max_seq_no: -1,
        primary_term: 1,
        global_checkpoint: None,
        wal_records: Vec::new(),
    }
}

#[test]
fn f1_race_a_reopen_waits_for_inflight_refresh_commit() {
    let state = HookState::new();
    let engine = test_engine(Arc::clone(&state));
    let uuid = engine
        .create_index(
            "s",
            br#"{"settings":{"number_of_replicas":0,"refresh_interval":"-1"},"mappings":{"properties":{"n":{"type":"long"}}}}"#,
        )
        .expect("create")
        .uuid;
    let key = ShardKey::whole(uuid);
    let shard = engine.shard_by_key(key).expect("shard");
    engine
        .index_doc("s", Some("d1"), br#"{"n":1}"#, &WriteOptions::default())
        .expect("index");

    let (commit_entered, _release_tx) = state.arm_commit_pause();
    let err = QuorixError::Io {
        reason: "injected wal failure".to_owned(),
        caused_by: None,
    };

    std::thread::scope(|scope| {
        let flush = scope.spawn(|| engine.flush_index("s"));
        commit_entered.recv().expect("commit entered");
        shard.mark_wal_failed(&err);
        let reopen = scope.spawn(|| engine.reopen_one_wal_failed_shard(key));

        while !reopen.is_finished() && shard.refresh_waiters.load(Ordering::Acquire) == 0 {
            std::thread::yield_now();
        }
        let overlapped = state.reopen_overlapped_commit.load(Ordering::Acquire);
        state.release_commit();

        flush.join().expect("flush thread").expect("flush");
        let _ = reopen.join().expect("reopen thread");
        assert!(
            !overlapped,
            "reopen_one_wal_failed_shard entered reopen_shard_data while a refresh commit held refresh_lock"
        );
    });
}

#[test]
fn f1_race_b_detached_shard_refuses_single_doc_write_and_delete() {
    let state = HookState::new();
    let engine = test_engine(Arc::clone(&state));
    let uuid = engine
        .create_index(
            "s",
            br#"{"settings":{"number_of_replicas":0,"refresh_interval":"-1"},"mappings":{"properties":{"n":{"type":"long"}}}}"#,
        )
        .expect("create")
        .uuid;
    let key = ShardKey::whole(uuid);
    let shard = engine.shard_by_key(key).expect("shard");
    shard.detach();

    let calls_before = state.wal_calls.load(Ordering::Acquire);
    let write_res = engine.write_releasing_for_mapping(
        &shard,
        false,
        None,
        Some("late-doc"),
        None,
        false,
        br#"{"n":1}"#,
        None,
        false,
        ConcurrencyCheck::None,
        true,
    );
    assert!(
        write_res.is_err(),
        "detached shard must refuse write_releasing_for_mapping"
    );

    {
        let mut guard = SingleNodeEngine::lock(&shard);
        let del_res = engine.delete_locked_inner(
            &shard,
            &mut guard,
            "late-doc",
            ConcurrencyCheck::None,
            true,
        );
        assert!(
            del_res.is_err(),
            "detached shard must refuse delete_locked_inner"
        );
    }

    assert_eq!(
        state.wal_calls.load(Ordering::Acquire),
        calls_before,
        "detached shard must never call on_wal_record"
    );

    // Also verify reopen waits for an in-flight on_wal_record holding shard.state.
    let state2 = HookState::new();
    let engine2 = test_engine(Arc::clone(&state2));
    let uuid2 = engine2
        .create_index(
            "s2",
            br#"{"settings":{"number_of_replicas":0,"refresh_interval":"-1"},"mappings":{"properties":{"n":{"type":"long"}}}}"#,
        )
        .expect("create")
        .uuid;
    let key2 = ShardKey::whole(uuid2);
    let shard2 = engine2.shard_by_key(key2).expect("shard");
    let (wal_entered, _wal_release) = state2.arm_wal_pause();
    let err = QuorixError::Io {
        reason: "injected wal failure".to_owned(),
        caused_by: None,
    };

    std::thread::scope(|scope| {
        let writer = scope
            .spawn(|| engine2.index_doc("s2", Some("d1"), br#"{"n":1}"#, &WriteOptions::default()));
        wal_entered.recv().expect("wal entered");
        shard2.mark_wal_failed(&err);
        let reopen = scope.spawn(|| engine2.reopen_one_wal_failed_shard(key2));

        // Spin until reopen finishes (bug) or we see reopen blocked on state (cannot finish while
        // wal_in_flight holds state). Before the fix, reopen finishes immediately and sets
        // reopen_overlapped_wal.
        while !reopen.is_finished() && shard2.state_waiters.load(Ordering::Acquire) == 0 {
            std::thread::yield_now();
        }
        let overlapped = state2.reopen_overlapped_wal.load(Ordering::Acquire);
        state2.release_wal();
        writer.join().expect("writer thread").expect("writer");
        let _ = reopen.join().expect("reopen thread");
        assert!(
            !overlapped,
            "reopen_one_wal_failed_shard entered reopen_shard_data while on_wal_record was running"
        );
    });
}

#[test]
fn f2_quiesce_waits_for_inflight_refresh_commit() {
    let state = HookState::new();
    let engine = test_engine(Arc::clone(&state));
    let uuid = engine
        .create_index(
            "s",
            br#"{"settings":{"number_of_replicas":0,"refresh_interval":"-1"},"mappings":{"properties":{"n":{"type":"long"}}}}"#,
        )
        .expect("create")
        .uuid;
    let key = ShardKey::whole(uuid);
    let shard = engine.shard_by_key(key).expect("shard");
    engine
        .index_doc("s", Some("d1"), br#"{"n":1}"#, &WriteOptions::default())
        .expect("index");

    let (commit_entered, _release_tx) = state.arm_commit_pause();
    let quiesce_overlapped = AtomicBool::new(false);

    std::thread::scope(|scope| {
        let flush = scope.spawn(|| engine.flush_index("s"));
        commit_entered.recv().expect("commit entered");

        let quiesce_t = scope.spawn(|| {
            super::recovery::quiesce(&shard);
            if state.commit_in_flight.load(Ordering::Acquire) {
                quiesce_overlapped.store(true, Ordering::Release);
                state.release_commit();
            }
        });

        while !quiesce_t.is_finished() && shard.refresh_waiters.load(Ordering::Acquire) == 0 {
            std::thread::yield_now();
        }
        let overlapped = quiesce_overlapped.load(Ordering::Acquire);
        state.release_commit();

        flush.join().expect("flush thread").expect("flush");
        quiesce_t.join().expect("quiesce thread");
        assert!(
            !overlapped,
            "quiesce returned while an in-flight refresh commit still held refresh_lock"
        );
    });
}

#[test]
fn f5_flush_partial_batch_keeps_wal_instances_and_does_not_poison_replacement() {
    let state = HookState::new();
    let engine = test_engine(Arc::clone(&state));
    let fail_calls = Arc::new(AtomicUsize::new(0));
    engine
        .set_replication_hook(Arc::new(CountingFailHook {
            fail_calls: Arc::clone(&fail_calls),
        }))
        .expect("hook");
    let uuid = engine
        .create_index(
            "p",
            br#"{"settings":{"number_of_replicas":0,"refresh_interval":"-1"},"mappings":{"properties":{"n":{"type":"long"}}}}"#,
        )
        .expect("create")
        .uuid;
    let key = ShardKey::whole(uuid);

    // Queue a deferred WAL op against the old shard instance, then replace the shard.
    let mut batch = WriteBatch::default();
    engine
        .index_doc_canonical_by_name_with_wal_batch(
            "p",
            Some("old-doc"),
            br#"{"n":1}"#,
            &WriteOptions::default(),
            Some(&mut batch),
        )
        .expect("queued");
    engine
        .replace_recovered_shard(
            empty_rec("p", uuid),
            |_| unreachable!("no segs"),
            false,
            None,
        )
        .expect("replace");
    let replacement = engine.shard_by_key(key).expect("replacement");
    replacement.repl.lock_retained().insert(ReplicatedOp {
        seq_no: 0,
        primary_term: 1,
        version: 1,
        id: "new-doc".to_owned(),
        kind: OpKind::Index {
            source: Bytes::from_static(br#"{"n":2}"#),
            routing: None,
        },
    });

    engine
        .flush_partial_batch(&mut batch)
        .expect("flush_partial_batch");
    let flushed = batch.flushes.pop().expect("flush outcome");
    assert!(
        flushed.wal_errors.contains_key(&key),
        "flush_partial_batch must preserve wal_instances and reject stale shard batch"
    );
    assert_eq!(
        state.batch_calls.load(Ordering::Acquire),
        0,
        "stale partial batch must never append into replacement shard WAL"
    );
    assert!(
        !replacement.is_wal_failed(),
        "stale-instance rejection must never mark the replacement shard wal_failed"
    );
    assert_eq!(
        fail_calls.load(Ordering::Acquire),
        0,
        "stale-instance rejection must never call fail_primary_shard on the replacement shard"
    );
    assert!(
        !replacement
            .repl
            .lock_retained()
            .above(-1)
            .expect("retained")
            .is_empty(),
        "stale-instance rejection must not prune the replacement shard's retained ops"
    );
}

#[test]
fn async_wal_evicted_other_shard_is_marked_failed_while_caller_continues() {
    struct RecordingFailHook {
        failed: Arc<Mutex<Vec<ShardKey>>>,
    }

    impl ReplicationHook for RecordingFailHook {
        fn begin_write(
            &self,
            _uuid: &IndexUuid,
            _index: &str,
            _wait_for_active_shards: Option<&str>,
        ) -> QuorixResult<WritePermit> {
            Ok(WritePermit {
                term: 1,
                guard: Box::new(()),
            })
        }

        fn replicate(&self, _batch: OpBatch) -> QuorixResult<ShardAck> {
            Ok(ShardAck::single())
        }

        fn fail_primary_shard(&self, key: ShardKey, _index: &str, _err: &QuorixError) {
            self.failed.lock().unwrap().push(key);
        }
    }

    let state = HookState::new();
    let engine = test_engine(Arc::clone(&state));
    let failed = Arc::new(Mutex::new(Vec::new()));
    engine
        .set_replication_hook(Arc::new(RecordingFailHook {
            failed: Arc::clone(&failed),
        }))
        .expect("set replication hook");

    let uuid_a = engine
        .create_index(
            "idx_a",
            br#"{"settings":{"number_of_replicas":0,"refresh_interval":"-1","index.translog.durability":"async"},"mappings":{"properties":{"n":{"type":"long"}}}}"#,
        )
        .expect("create a")
        .uuid;
    let uuid_b = engine
        .create_index(
            "idx_b",
            br#"{"settings":{"number_of_replicas":0,"refresh_interval":"-1","index.translog.durability":"async"},"mappings":{"properties":{"n":{"type":"long"}}}}"#,
        )
        .expect("create b")
        .uuid;
    let key_a = ShardKey::whole(uuid_a);
    let key_b = ShardKey::whole(uuid_b);

    // Simulate shard B failing while shard A forces eviction at the async queue byte limit:
    // A's own write-through returns Ok, while B's error surfaces via take_async_wal_errors.
    state.pending_async_errors.lock().unwrap().insert(
        key_b,
        QuorixError::ServiceUnavailable {
            reason: "injected shard B async WAL failure".to_owned(),
        },
    );

    let mut batch = WriteBatch::default();
    engine
        .index_doc_with_wal_batch(
            "idx_a",
            Some("a1"),
            br#"{"n":1}"#,
            &WriteOptions::default(),
            &mut batch,
        )
        .expect("index a1");
    let flushed = engine.flush_wal_batch(batch).expect("flush a");
    assert!(
        flushed.wal_errors.is_empty(),
        "shard A must continue when evicted shard B fails: {:?}",
        flushed.wal_errors
    );
    let shard_a = engine.shard_by_key(key_a).expect("shard a");
    let shard_b = engine.shard_by_key(key_b).expect("shard b");
    assert!(!shard_a.is_wal_failed(), "shard A must stay healthy");
    assert!(
        shard_b.is_wal_failed(),
        "evicted shard B must be marked wal_failed"
    );
    assert_eq!(
        *failed.lock().unwrap(),
        vec![key_b],
        "fail_primary_shard must be called for B only"
    );
}

#[test]
fn p3_f1_burned_seq_no_uses_shard_handle_epoch_and_build_rejects_missing_epoch() {
    struct EpochRecordingPersistence {
        epoch: AtomicU64,
        wal_epochs: Mutex<Vec<u64>>,
        order: Mutex<Vec<&'static str>>,
    }

    impl NodePersistence for EpochRecordingPersistence {
        fn on_index_created(&self, _index: &str, _key: ShardKey) -> QuorixResult<()> {
            self.order.lock().unwrap().push("on_index_created");
            Ok(())
        }

        fn on_index_deleted(&self, _index: &str, _key: ShardKey) -> QuorixResult<()> {
            Ok(())
        }

        fn shard_handle_epoch(&self, _key: ShardKey) -> Option<u64> {
            self.order.lock().unwrap().push("shard_handle_epoch");
            let e = self.epoch.load(Ordering::Acquire);
            (e != 0).then_some(e)
        }

        fn on_wal_record(
            &self,
            _index: &str,
            _key: ShardKey,
            expected_epoch: u64,
            _op: &WalOp<'_>,
        ) -> QuorixResult<()> {
            self.wal_epochs.lock().unwrap().push(expected_epoch);
            let current = self.epoch.load(Ordering::Acquire);
            if expected_epoch != current {
                return Err(QuorixError::ServiceUnavailable {
                    reason: format!("stale epoch {expected_epoch}, current {current}"),
                });
            }
            Ok(())
        }

        fn on_segment_flushed(
            &self,
            _index: &str,
            _key: ShardKey,
            _expected_epoch: u64,
            _ulid: SegmentUlid,
            _doc_count: u32,
            _qseg_bytes: &[u8],
            _file_xxh3_128: u128,
            _active_segments: &[(SegmentUlid, u32, u64, u128)],
            _max_seq_no: u64,
            _primary_term: u64,
        ) -> QuorixResult<()> {
            Ok(())
        }
    }

    let p = Arc::new(EpochRecordingPersistence {
        epoch: AtomicU64::new(7),
        wal_epochs: Mutex::new(Vec::new()),
        order: Mutex::new(Vec::new()),
    });
    let store = Arc::new(LocalWalMetadataStore::in_memory(
        fresh_uuid(),
        "p3-epoch-test",
    ));
    let pools = Arc::new(ThreadPoolRegistry::with_default_for_cores(2).expect("pools"));
    let engine = SingleNodeEngine::with_store_and_persistence(
        store,
        pools,
        2 * 1024 * 1024,
        Some(Arc::clone(&p) as Arc<dyn NodePersistence>),
    )
    .expect("engine");
    let uuid = engine
        .create_index(
            "e",
            br#"{"settings":{"number_of_replicas":0,"refresh_interval":"-1"},"mappings":{"properties":{"n":{"type":"long"}}}}"#,
        )
        .expect("create")
        .uuid;
    let key = ShardKey::whole(uuid);
    let shard = engine.shard_by_key(key).expect("shard");
    assert_eq!(shard.persistence_epoch(), 7);

    // 1. A burned sequence number must carry the shard's exact handle epoch (7), never 0.
    // Force a burned sequence number by failing a write after seq assignment (e.g. version conflict
    // on a created doc is noop; insert via pre-wal failure).
    p.epoch.store(8, Ordering::Release);
    let err = engine
        .index_doc("e", Some("d1"), br#"{"n":1}"#, &WriteOptions::default())
        .expect_err("stale shard epoch must be refused");
    assert!(matches!(err, QuorixError::ServiceUnavailable { .. }));
    let epochs = p.wal_epochs.lock().unwrap().clone();
    assert!(!epochs.is_empty(), "expected on_wal_record call");
    assert!(
        epochs.iter().all(|&e| e == 7),
        "old shard instance must always pass its own epoch 7, got {epochs:?}"
    );

    // 2. build_shard_unit must refuse to build a shard when no open persistence epoch exists.
    let meta = SingleNodeEngine::lock(&shard).metadata.clone();
    p.epoch.store(0, Ordering::Release);
    let build_err = engine
        .build_shard_unit("e", key, meta, &[])
        .err()
        .expect("missing persistence epoch must fail build_shard_unit");
    assert!(
        matches!(build_err, QuorixError::IllegalState { .. }),
        "expected IllegalState, got {build_err:?}"
    );

    // 3. create_local_unit must call on_index_created strictly before shard_handle_epoch.
    p.epoch.store(9, Ordering::Release);
    p.order.lock().unwrap().clear();
    let mut meta2 = (*SingleNodeEngine::lock(&shard).metadata).clone();
    meta2.uuid = fresh_uuid();
    meta2.name = "e2".to_owned();
    let meta2 = Arc::new(meta2);
    engine
        .create_local_unit(&meta2, 0)
        .expect("create_local_unit");
    let order = p.order.lock().unwrap().clone();
    assert_eq!(
        order.first().copied(),
        Some("on_index_created"),
        "create_local_unit must call on_index_created before reading shard_handle_epoch: {order:?}"
    );
}
