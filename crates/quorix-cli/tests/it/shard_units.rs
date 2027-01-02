//! Persistence tests for shard-keyed storage: opening the 1.0.x `<uuid>/0` layout, running
//! three shard units with bulk/update/delete/routing/restart, and surviving a WAL crash between
//! two units under `SimStorageIo`.

#![deny(unsafe_code)]
#![cfg(not(miri))]

use std::path::{Path, PathBuf};
use std::sync::Arc;

use quorix_cli::{DEFAULT_WAL_SEGMENT_BYTES, DiskNodePersistence, stripe_shard_dir};
use quorix_common::{
    IndexUuid, LocalWalMetadataStore, PrimaryTerm, SecurityContext, SeqNo, ShardKey, ShardMath,
    ThreadPoolRegistry,
};
use quorix_http::{
    DEFAULT_INDEXING_BUFFER_BYTES, NodePersistence, SingleNodeEngine, UpdateRequest, WalOp,
    WalOpKind, WriteOptions, WriteResult,
};
use quorix_storage::{
    AlignedBufPool, CommitMeta, GroupCommitConfig, GroupCommitWal, NativeStorageIo,
    QsegHeaderTrailerVerifier, SimFaultKind, SimFaultOp, SimFaultRule, SimStorageIo, StorageIo,
    WalOpType, WalRecord, WalReplayOptions, WalSegmentPool, WalSegmentPoolConfig, WalSource,
    WalWriter, commit_meta_filename, encode_commit_meta, recover_shard,
};

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let dir = std::env::temp_dir().join(format!(
            "quorix-shard-units-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn id_for_unit(math: ShardMath, wanted: u32, prefix: &str) -> String {
    for i in 0..10_000 {
        let candidate = format!("{prefix}-{i}");
        if math.doc_shard(&candidate, None) == wanted {
            return candidate;
        }
    }
    panic!("no id found for unit {wanted}");
}

fn open_persistence(data_dir: &Path) -> Arc<DiskNodePersistence> {
    let io = Arc::new(NativeStorageIo::default_new().expect("native io"));
    Arc::new(DiskNodePersistence::new(
        io,
        AlignedBufPool::new(),
        tokio::runtime::Handle::current(),
        vec![data_dir.to_path_buf()],
        DEFAULT_WAL_SEGMENT_BYTES,
    ))
}

fn open_engine(meta_path: &Path, persistence: &Arc<DiskNodePersistence>) -> Arc<SingleNodeEngine> {
    let store = Arc::new(
        LocalWalMetadataStore::open(meta_path, IndexUuid::from_bytes([0x44; 16]), "shard-test")
            .expect("metadata store"),
    );
    let pools = Arc::new(ThreadPoolRegistry::with_default_for_cores(2).expect("pools"));
    quorix_http::engine_with_store_and_persistence(
        store,
        pools,
        DEFAULT_INDEXING_BUFFER_BYTES,
        Some(Arc::clone(persistence) as Arc<dyn NodePersistence>),
    )
    .expect("engine")
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn opens_legacy_whole_index_layout_at_shard_zero() {
    let dir = TempDir::new("legacy-layout");
    let uuid = IndexUuid::from_bytes([0x31; 16]);
    let legacy_dir = dir
        .path()
        .join("nodes")
        .join("0")
        .join("indices")
        .join(uuid.to_hyphenated_string())
        .join("0");
    let wal_dir = legacy_dir.join("wal");
    std::fs::create_dir_all(&wal_dir).expect("create legacy dirs");

    // Write a 1.0.x commit manifest and one WAL record above it at `<uuid>/0`.
    let commit = CommitMeta::new(
        1,
        *uuid.as_bytes(),
        PrimaryTerm::new(2),
        SeqNo::new(4).expect("seq 4"),
        SeqNo::new(4).expect("local 4"),
        1,
        Vec::new(),
    );
    std::fs::write(
        legacy_dir.join(commit_meta_filename(1)),
        encode_commit_meta(&commit).expect("encode commit"),
    )
    .expect("write commit");

    let io = Arc::new(NativeStorageIo::default_new().expect("native io"));
    let buf_pool = AlignedBufPool::new();
    let wal_pool = Arc::new(
        WalSegmentPool::new(
            Arc::clone(&io),
            buf_pool,
            wal_dir,
            WalSegmentPoolConfig::default()
                .with_segment_size(1024 * 1024)
                .with_max_recycled_segments(1),
        )
        .expect("wal pool"),
    );
    let wal_cfg = GroupCommitConfig::new(*uuid.as_bytes())
        .with_initial_wal_gen(1)
        .with_initial_lsn(1)
        .with_initial_offset(0)
        .with_segment_size(1024 * 1024);
    let wal = GroupCommitWal::open(wal_pool, wal_cfg)
        .await
        .expect("open wal");
    let rec = WalRecord {
        op_type: WalOpType::Index,
        seq_no: SeqNo::new(5).expect("seq 5"),
        primary_term: PrimaryTerm::new(2),
        version: (1u64 << 63) | 7,
        routing: Some("tenant-a".to_owned()),
        id: "legacy-doc".to_owned(),
        source_codec: 0,
        source: WalSource::from(br#"{"ok":true}"#.to_vec()),
    };
    wal.append(2, rec).await.expect("append");
    wal.shutdown().await.expect("shutdown wal");

    let persistence = open_persistence(dir.path());
    let key = ShardKey::whole(uuid);
    assert!(persistence.has_local_copy("logs", key).expect("has copy"));
    let rec = persistence.recover_index("logs", key).expect("recover");
    assert_eq!(rec.shard, 0);
    assert_eq!(rec.shard_dir, legacy_dir);
    assert_eq!(rec.committed_max_seq_no, 4);
    assert_eq!(rec.primary_term, 2);
    assert_eq!(rec.wal_records.len(), 1);
    assert_eq!(rec.wal_records[0].id, "legacy-doc");
    assert_eq!(rec.wal_records[0].seq_no, 5);
    assert_eq!(rec.wal_records[0].version, 7);

    // Writing a new record uses the same `<uuid>/0` directory.
    let epoch = persistence.shard_handle_epoch(key).expect("open epoch");
    persistence
        .on_wal_record(
            "logs",
            key,
            epoch,
            &WalOp {
                seq_no: 6,
                primary_term: 2,
                version: 1,
                kind: WalOpKind::Delete,
                routing: None,
                id: "legacy-doc",
                source: &[],
            },
        )
        .expect("append after recovery");
    persistence.shutdown_all_wals().expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn three_units_persist_bulk_update_delete_routing_across_restart() {
    let dir = TempDir::new("three-units");
    let data_dir = dir.path().join("data");
    let meta_path = dir.path().join("meta.qwal");
    std::fs::create_dir_all(&data_dir).expect("create data dir");

    let sec = SecurityContext::unrestricted();
    let (uuid, id_u0, id_u1, id_u2, r_u0, r_u2, auto_id) = {
        let persistence = open_persistence(&data_dir);
        let engine = open_engine(&meta_path, &persistence);
        engine.enable_multi_shard_for_test("events");
        let meta = engine
            .create_index(
                "events",
                br#"{"settings":{"number_of_shards":3,"number_of_replicas":0},"mappings":{"properties":{"tag":{"type":"keyword"}}}}"#,
            )
            .expect("create index");
        let uuid = meta.uuid;
        for u in 0..3 {
            let shard_dir = stripe_shard_dir(
                std::slice::from_ref(&data_dir),
                "events",
                ShardKey::new(uuid, u),
            );
            assert!(
                shard_dir.is_dir(),
                "expected unit directory {}",
                shard_dir.display()
            );
            assert!(shard_dir.join("wal").is_dir());
        }

        let math = ShardMath {
            routing_num_shards: meta.settings.routing_num_shards,
            routing_factor: meta.settings.routing_factor,
            partition_size: 1,
        };
        let id_u0 = id_for_unit(math, 0, "u0");
        let id_u1 = id_for_unit(math, 1, "u1");
        let id_u2 = id_for_unit(math, 2, "u2");
        let r_u0 = id_for_unit(math, 0, "r0");
        let r_u2 = id_for_unit(math, 2, "r2");

        engine
            .index_doc(
                "events",
                Some(&id_u0),
                br#"{"tag":"zero"}"#,
                &WriteOptions::default(),
            )
            .expect("u0");
        engine
            .index_doc(
                "events",
                Some(&id_u1),
                br#"{"tag":"one"}"#,
                &WriteOptions::default(),
            )
            .expect("u1");
        engine
            .index_doc(
                "events",
                Some(&id_u2),
                br#"{"tag":"two"}"#,
                &WriteOptions::default(),
            )
            .expect("u2");
        let auto_out = engine
            .index_doc(
                "events",
                None,
                br#"{"tag":"auto"}"#,
                &WriteOptions::default(),
            )
            .expect("auto");

        // Same _id under two routings targeting different units.
        let opts_r0 = WriteOptions {
            routing: Some(r_u0.clone()),
            ..Default::default()
        };
        let opts_r2 = WriteOptions {
            routing: Some(r_u2.clone()),
            ..Default::default()
        };
        engine
            .index_doc("events", Some("dup"), br#"{"tag":"from-zero"}"#, &opts_r0)
            .expect("dup r0");
        engine
            .index_doc("events", Some("dup"), br#"{"tag":"from-two"}"#, &opts_r2)
            .expect("dup r2");

        // Update on unit 1 discovers a dynamic field that must reach all three units.
        engine
            .update_doc(
                "events",
                &id_u1,
                &UpdateRequest {
                    doc: Some(quorix_http::Bytes::from_static(br#"{"note":"updated"}"#)),
                    ..Default::default()
                },
                &WriteOptions::default(),
            )
            .expect("update u1");

        // Flush segments, then apply a trailing WAL-only delete and wrong-routing delete.
        engine.flush_index("events").expect("flush");
        let wrong = engine
            .delete_doc("events", &id_u0, &opts_r2)
            .expect("wrong route delete");
        assert_eq!(wrong.result, WriteResult::NotFound);
        let deleted = engine
            .delete_doc("events", &id_u0, &WriteOptions::default())
            .expect("delete u0");
        assert_eq!(deleted.result, WriteResult::Deleted);

        let fields = engine
            .unit_mapping_fields_for_test("events")
            .expect("fields");
        assert_eq!(fields.len(), 3);
        assert!(fields.iter().all(|list| list.iter().any(|f| f == "note")));

        persistence.shutdown_all_wals().expect("shutdown");
        (uuid, id_u0, id_u1, id_u2, r_u0, r_u2, auto_out.id)
    };

    // Restart with a fresh persistence handle and engine, recovering all three units.
    let persistence = open_persistence(&data_dir);
    let engine = open_engine(&meta_path, &persistence);
    engine.enable_multi_shard_for_test("events");
    for u in 0..3 {
        let key = ShardKey::new(uuid, u);
        let rec = persistence
            .recover_index("events", key)
            .expect("recover unit");
        assert_eq!(rec.shard, u);
        engine
            .restore_unit_from_storage(&rec.name, key, rec.segment_paths, rec.live_docs, |path| {
                persistence.open_qseg_mmap(path)
            })
            .expect("restore unit");
        engine
            .finish_unit_recovery(
                &rec.name,
                u,
                rec.committed_max_seq_no,
                rec.primary_term,
                rec.global_checkpoint,
                rec.wal_records,
                true,
            )
            .expect("finish unit recovery");
    }
    engine.refresh_index("events").expect("refresh");

    assert!(
        engine
            .get_doc_with_routing("events", &id_u0, None, true, false, &sec)
            .expect("get u0")
            .is_none(),
        "deleted doc must stay deleted after restart"
    );
    let got_u1 = engine
        .get_doc_with_routing("events", &id_u1, None, true, false, &sec)
        .expect("get u1")
        .expect("u1 exists");
    assert!(
        std::str::from_utf8(&got_u1.source)
            .expect("utf8")
            .contains("updated")
    );
    assert!(
        engine
            .get_doc_with_routing("events", &id_u2, None, true, false, &sec)
            .expect("get u2")
            .is_some()
    );
    assert!(
        engine
            .get_doc_with_routing("events", &auto_id, None, true, false, &sec)
            .expect("get auto")
            .is_some()
    );
    let dup0 = engine
        .get_doc_with_routing("events", "dup", Some(&r_u0), true, false, &sec)
        .expect("get dup r0")
        .expect("dup r0 exists");
    let dup2 = engine
        .get_doc_with_routing("events", "dup", Some(&r_u2), true, false, &sec)
        .expect("get dup r2")
        .expect("dup r2 exists");
    assert!(
        std::str::from_utf8(&dup0.source)
            .expect("utf8")
            .contains("from-zero")
    );
    assert!(
        std::str::from_utf8(&dup2.source)
            .expect("utf8")
            .contains("from-two")
    );

    persistence.shutdown_all_wals().expect("shutdown");
}

#[tokio::test]
async fn crash_between_wal_of_two_units_recovers_only_committed_unit() {
    let sim = Arc::new(SimStorageIo::new());
    let buf_pool = AlignedBufPool::new();
    let shard_uuid = [0x55u8; 16];
    let base = PathBuf::from("/data/nodes/0/indices/idx");
    let dir0 = base.join("0");
    let wal0 = dir0.join("wal");
    let dir1 = base.join("1");
    let wal1 = dir1.join("wal");
    sim.create_dir_all(&wal0).expect("mkdir wal0");
    sim.create_dir_all(&wal1).expect("mkdir wal1");
    sim.fsync_dir(&base).await.expect("sync base");
    sim.fsync_dir(&dir0).await.expect("sync dir0");
    sim.fsync_dir(&wal0).await.expect("sync wal0");
    sim.fsync_dir(&dir1).await.expect("sync dir1");
    sim.fsync_dir(&wal1).await.expect("sync wal1");

    let seg_size = 1024 * 1024;
    let pool0 = Arc::new(
        WalSegmentPool::new(
            Arc::clone(&sim),
            Arc::clone(&buf_pool),
            wal0.clone(),
            WalSegmentPoolConfig::default()
                .with_segment_size(seg_size)
                .with_max_recycled_segments(1),
        )
        .expect("pool0"),
    );
    let pool1 = Arc::new(
        WalSegmentPool::new(
            Arc::clone(&sim),
            Arc::clone(&buf_pool),
            wal1.clone(),
            WalSegmentPoolConfig::default()
                .with_segment_size(seg_size)
                .with_max_recycled_segments(1),
        )
        .expect("pool1"),
    );
    let cfg = GroupCommitConfig::new(shard_uuid)
        .with_initial_wal_gen(1)
        .with_initial_lsn(1)
        .with_initial_offset(0)
        .with_segment_size(seg_size);
    let mut writer0 = WalWriter::open(pool0, cfg).await.expect("writer0");
    let mut writer1 = WalWriter::open(pool1, cfg).await.expect("writer1");

    let rec = |seq: u64, id: &str| WalRecord {
        op_type: WalOpType::Index,
        seq_no: SeqNo::new(seq).expect("seq"),
        primary_term: PrimaryTerm::new(1),
        version: (1u64 << 63) | 1,
        routing: None,
        id: id.to_owned(),
        source_codec: 0,
        source: WalSource::from(br#"{"v":1}"#.to_vec()),
    };

    // Unit 0 commits durably before unit 1 faults mid-append.
    writer0
        .append_records(1, &[rec(0, "a"), rec(1, "b")])
        .await
        .expect("unit 0 commit");
    sim.inject_fault(
        SimFaultRule::one_shot(SimFaultOp::WriteAt, SimFaultKind::Io).with_path_filter("/1/wal/"),
    );
    let err = writer1
        .append_records(1, &[rec(0, "c")])
        .await
        .expect_err("unit 1 write must fail");
    assert!(matches!(err, quorix_common::QuorixError::Io { .. }));

    let _report = sim.simulate_power_loss(42);
    let verifier = QsegHeaderTrailerVerifier::new(Arc::clone(&buf_pool));
    let state0 = recover_shard(
        sim.as_ref(),
        &buf_pool,
        &dir0,
        &wal0,
        shard_uuid,
        &verifier,
        WalReplayOptions::default(),
    )
    .await
    .expect("recover unit 0");
    let state1 = recover_shard(
        sim.as_ref(),
        &buf_pool,
        &dir1,
        &wal1,
        shard_uuid,
        &verifier,
        WalReplayOptions::default(),
    )
    .await
    .expect("recover unit 1");

    let ids0: Vec<&str> = state0
        .wal_replay
        .entries
        .iter()
        .flat_map(|e| e.records.iter())
        .map(|r| r.id.as_str())
        .collect();
    let ids1: Vec<&str> = state1
        .wal_replay
        .entries
        .iter()
        .flat_map(|e| e.records.iter())
        .map(|r| r.id.as_str())
        .collect();
    assert_eq!(ids0, vec!["a", "b"]);
    assert!(
        ids1.is_empty(),
        "crashed unit 1 append must not replay: {ids1:?}"
    );
}
