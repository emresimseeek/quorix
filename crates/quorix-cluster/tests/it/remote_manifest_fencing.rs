//! Integration tests:
//! `shards/<uuid>/root_manifest.pb` `If-Match` CAS fencing, zombie-primary `412` barrier,
//! term-based orphan blob GC, concurrent failover races, and retry safety.

#![deny(unsafe_code)]

use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use quorix_cluster::{
    FencedPrimaryHandle, ManifestError, RemoteManifestManager, RemoteRootManifest,
    RemoteSegmentEntry, RemoteTranslogPointer, root_manifest_key, run_term_gc, segment_object_key,
    translog_object_key,
};
use quorix_common::{BoxFuture, QuorixClock, SimClock};
use quorix_storage::{
    ObjectMeta, ObjectRetryPolicy, ObjectStoreError, PutCasMode, PutObjectResult,
    QuorixObjectStore, RetryingObjectStore, SimObjectFaultOp, SimObjectStore,
};
use tokio::sync::Barrier;

fn deterministic_bytes(seed: u8, len: usize) -> Vec<u8> {
    (0..len)
        .map(|index| seed.wrapping_add(((index * 31) ^ (index >> 4)) as u8))
        .collect()
}

fn base_manifest(shard_uuid: &str, writer_node_id: &str, primary_term: u64) -> RemoteRootManifest {
    RemoteRootManifest {
        shard_uuid: shard_uuid.to_owned(),
        primary_term,
        segment_gen: 0,
        max_seq_no: -1,
        mapping_version: 0,
        writer_node_id: writer_node_id.to_owned(),
        segments: Vec::new(),
        translogs: Vec::new(),
        updated_at_ms: 1_700_000_000_000,
    }
}

async fn upload_blob(store: &dyn QuorixObjectStore, key: &str, data: &[u8]) {
    store
        .put_bytes(key, data.to_vec(), PutCasMode::Overwrite)
        .await
        .expect("upload blob");
}

async fn read_blob(store: &dyn QuorixObjectStore, key: &str) -> Vec<u8> {
    store.get_bytes(key).await.expect("read blob").0
}

#[tokio::test]
async fn zombie_primary_412_fences_and_preserves_authoritative_manifest() {
    let clock = Arc::new(SimClock::new(1_700_000_000_000));
    let store = Arc::new(SimObjectStore::with_seed(clock, 11));
    let manager = Arc::new(RemoteManifestManager::new(
        Arc::clone(&store) as Arc<dyn QuorixObjectStore>
    ));
    let shard = "5f3a1c2e-0000-4000-8000-000000000149";

    let term1_data = deterministic_bytes(1, 256);
    let term1_key = segment_object_key(shard, 1, "seg-0001.qseg");
    upload_blob(store.as_ref(), &term1_key, &term1_data).await;
    let term1_entry = RemoteSegmentEntry::from_bytes(shard, 1, 1, "seg-0001.qseg", &term1_data);
    assert!(term1_entry.verify_blob(&term1_data));

    let mut manifest_t1 = base_manifest(shard, "node-p1", 1);
    manifest_t1.segment_gen = 1;
    manifest_t1.max_seq_no = 10;
    manifest_t1.segments.push(term1_entry.clone());

    let bootstrap_lease = manager
        .bootstrap_manifest(&manifest_t1)
        .await
        .expect("bootstrap term 1");
    assert_eq!(bootstrap_lease.manifest.primary_term, 1);
    assert!(!bootstrap_lease.e_tag.is_empty());

    let p1 = FencedPrimaryHandle::new(Arc::clone(&manager), bootstrap_lease);
    let mut manifest_t1_next = manifest_t1.clone();
    manifest_t1_next.segment_gen = 2;
    manifest_t1_next.max_seq_no = 12;
    manifest_t1_next.updated_at_ms += 25;
    let p1_lease = p1
        .commit_manifest(&manifest_t1_next)
        .await
        .expect("healthy P1 commit");
    assert!(!p1.is_fenced());
    assert_eq!(p1_lease.manifest.segment_gen, 2);
    assert_eq!(p1.primary_term(), 1);

    // Network partition isolates P1; P2 takes over term 2.
    let p2_takeover = manager
        .failover_takeover(shard, "node-p2", 1_700_000_001_000)
        .await
        .expect("P2 failover takeover");
    assert_eq!(p2_takeover.manifest.primary_term, 2);
    assert_eq!(p2_takeover.manifest.writer_node_id, "node-p2");
    assert_eq!(p2_takeover.manifest.updated_at_ms, 1_700_000_001_000);
    assert_ne!(p2_takeover.e_tag, p1_lease.e_tag);

    let term2_data = deterministic_bytes(2, 384);
    let term2_key = segment_object_key(shard, 2, "seg-0002.qseg");
    upload_blob(store.as_ref(), &term2_key, &term2_data).await;
    let term2_entry = RemoteSegmentEntry::from_bytes(shard, 2, 3, "seg-0002.qseg", &term2_data);

    let mut p2_manifest = p2_takeover.manifest.clone();
    p2_manifest.segment_gen = 3;
    p2_manifest.max_seq_no = 20;
    p2_manifest.updated_at_ms += 250;
    p2_manifest.segments.push(term2_entry);
    let p2_lease = manager
        .commit_manifest(&p2_takeover, &p2_manifest)
        .await
        .expect("P2 commits term 2 state");
    assert_eq!(p2_lease.manifest.primary_term, 2);
    assert_ne!(p2_lease.e_tag, p2_takeover.e_tag);

    let root_key = root_manifest_key(shard);
    let authoritative_before = read_blob(store.as_ref(), &root_key).await;
    let authoritative_meta_before = store.head(&root_key).await.expect("authoritative head");
    assert_eq!(
        authoritative_meta_before.e_tag.as_deref(),
        Some(p2_lease.e_tag.as_str())
    );

    // Zombie P1 attempts 10 commits with its stale term-1 e_tag.
    let puts_before = store.stats().puts;
    for attempt in 0..10u64 {
        let mut stale = manifest_t1_next.clone();
        stale.segment_gen = 100 + attempt;
        stale.max_seq_no = 50 + attempt as i64;
        stale.updated_at_ms += 500 + attempt;

        let error = p1
            .commit_manifest(&stale)
            .await
            .expect_err("zombie P1 commit must be fenced");
        match &error {
            ManifestError::FencedByPreconditionFailed {
                shard_uuid,
                stale_etag,
                primary_term,
            } => {
                assert_eq!(shard_uuid, shard);
                assert_eq!(stale_etag, &p1_lease.e_tag);
                assert_eq!(*primary_term, 1);
            }
            other => panic!("expected 412 fence error, got {other:?}"),
        }
        assert_eq!(error.status_code(), Some(412));
        assert!(error.is_fenced());
        assert!(p1.is_fenced());
        assert_eq!(p1.primary_term(), 1);
    }
    let puts_after = store.stats().puts;
    assert_eq!(
        puts_after - puts_before,
        1,
        "only the first zombie commit may reach the object store"
    );
    assert!(
        p1.fenced_reason()
            .as_deref()
            .is_some_and(|reason| reason.contains("412"))
    );

    // Authoritative term-2 root manifest is byte-for-byte untouched.
    let authoritative_after = read_blob(store.as_ref(), &root_key).await;
    assert_eq!(authoritative_before, authoritative_after);
    let authoritative_meta_after = store.head(&root_key).await.expect("authoritative head");
    assert_eq!(
        authoritative_meta_after.e_tag,
        authoritative_meta_before.e_tag
    );
    let (loaded, loaded_etag) = manager
        .load_manifest(shard)
        .await
        .expect("load final manifest");
    assert_eq!(loaded, p2_manifest);
    assert_eq!(loaded_etag, p2_lease.e_tag);

    let task = p1
        .take_term_gc_task()
        .expect("fenced P1 emits term GC task");
    assert_eq!(task.shard_uuid, shard);
    assert_eq!(task.superseded_term, 1);
    assert!(task.reason.contains("412"));
    assert!(p1.take_term_gc_task().is_none());
    assert_eq!(p1.pending_term_gc_tasks(), 0);
}

#[tokio::test]
async fn term_gc_deletes_only_superseded_unreferenced_blobs() {
    let clock = Arc::new(SimClock::new(1_700_000_000_000));
    let store = Arc::new(SimObjectStore::with_seed(clock, 22));
    let manager = Arc::new(RemoteManifestManager::new(
        Arc::clone(&store) as Arc<dyn QuorixObjectStore>
    ));
    let shard = "5f3a1c2e-0000-4000-8000-000000000150";

    let shared_data = deterministic_bytes(3, 128);
    let shared_key = segment_object_key(shard, 1, "shared-0001.qseg");
    upload_blob(store.as_ref(), &shared_key, &shared_data).await;

    let orphan_seg_data = deterministic_bytes(4, 222);
    let orphan_seg_key = segment_object_key(shard, 1, "orphan-0001.qseg");
    upload_blob(store.as_ref(), &orphan_seg_key, &orphan_seg_data).await;

    let orphan_wal_data = deterministic_bytes(5, 333);
    let orphan_wal_key = translog_object_key(shard, 1, 1);
    upload_blob(store.as_ref(), &orphan_wal_key, &orphan_wal_data).await;

    let shared_entry =
        RemoteSegmentEntry::from_bytes(shard, 1, 1, "shared-0001.qseg", &shared_data);
    let mut manifest_t1 = base_manifest(shard, "node-p1", 1);
    manifest_t1.segment_gen = 1;
    manifest_t1.max_seq_no = 4;
    manifest_t1.segments.push(shared_entry.clone());
    let lease_t1 = manager
        .bootstrap_manifest(&manifest_t1)
        .await
        .expect("bootstrap term 1");

    // P2 takes over term 2 and uploads new term-2 blobs.
    let lease_t2 = manager
        .failover_takeover(shard, "node-p2", 1_700_000_002_000)
        .await
        .expect("P2 takeover to term 2");
    assert_eq!(lease_t2.manifest.primary_term, 2);

    let new_seg_data = deterministic_bytes(6, 444);
    let new_seg_key = segment_object_key(shard, 2, "new-0002.qseg");
    upload_blob(store.as_ref(), &new_seg_key, &new_seg_data).await;
    let new_entry = RemoteSegmentEntry::from_bytes(shard, 2, 2, "new-0002.qseg", &new_seg_data);

    let new_wal_data = deterministic_bytes(7, 555);
    let new_wal_key = translog_object_key(shard, 2, 1);
    upload_blob(store.as_ref(), &new_wal_key, &new_wal_data).await;
    let new_translog = RemoteTranslogPointer::from_bytes(shard, 2, 1, 0, 5, &new_wal_data);
    assert!(new_translog.verify_blob(&new_wal_data));

    // Future-term blob must be preserved even though it is not referenced yet.
    let future_data = deterministic_bytes(8, 111);
    let future_key = segment_object_key(shard, 3, "future-0003.qseg");
    upload_blob(store.as_ref(), &future_key, &future_data).await;

    let mut manifest_t2 = lease_t2.manifest.clone();
    manifest_t2.segment_gen = 2;
    manifest_t2.max_seq_no = 5;
    manifest_t2.updated_at_ms += 400;
    manifest_t2.segments = vec![shared_entry, new_entry];
    manifest_t2.translogs = vec![new_translog];
    let committed_t2 = manager
        .commit_manifest(&lease_t2, &manifest_t2)
        .await
        .expect("commit term 2 manifest");

    let root_key = root_manifest_key(shard);
    let root_before = read_blob(store.as_ref(), &root_key).await;

    let report = run_term_gc(store.as_ref(), shard)
        .await
        .expect("run term GC");
    assert_eq!(report.scanned_objects, 6);
    assert_eq!(report.deleted_objects, 2);
    assert_eq!(report.preserved_active_objects, 3);
    assert_eq!(
        report.deleted_bytes,
        (orphan_seg_data.len() + orphan_wal_data.len()) as u64
    );

    assert!(store.head(&orphan_seg_key).await.is_err());
    assert!(store.head(&orphan_wal_key).await.is_err());
    assert_eq!(read_blob(store.as_ref(), &shared_key).await, shared_data);
    assert_eq!(read_blob(store.as_ref(), &new_seg_key).await, new_seg_data);
    assert_eq!(read_blob(store.as_ref(), &new_wal_key).await, new_wal_data);
    assert_eq!(read_blob(store.as_ref(), &future_key).await, future_data);
    assert_eq!(read_blob(store.as_ref(), &root_key).await, root_before);

    let (loaded, loaded_etag) = manager.load_manifest(shard).await.expect("load manifest");
    assert_eq!(loaded, manifest_t2);
    assert_eq!(loaded_etag, committed_t2.e_tag);

    // Second GC pass is idempotent and deletes nothing.
    let report2 = manager.run_term_gc(shard).await.expect("second term GC");
    assert_eq!(report2.scanned_objects, 4);
    assert_eq!(report2.deleted_objects, 0);
    assert_eq!(report2.preserved_active_objects, 3);
    assert_eq!(report2.deleted_bytes, 0);

    // The superseded P1 lease remains fenced even after GC.
    let mut stale = manifest_t1;
    stale.segment_gen = 9;
    let error = manager
        .commit_manifest(&lease_t1, &stale)
        .await
        .expect_err("stale term-1 CAS must fail");
    assert!(matches!(
        error,
        ManifestError::FencedByPreconditionFailed {
            primary_term: 1,
            ..
        }
    ));
}

#[derive(Debug)]
struct RaceBarrierStore {
    inner: Arc<SimObjectStore>,
    barrier: Arc<Barrier>,
    barrier_remaining: AtomicUsize,
}

impl QuorixObjectStore for RaceBarrierStore {
    fn put_bytes<'a>(
        &'a self,
        path: &str,
        data: Vec<u8>,
        mode: PutCasMode,
    ) -> BoxFuture<'a, Result<PutObjectResult, ObjectStoreError>> {
        let path = path.to_owned();
        Box::pin(async move { self.inner.put_bytes(&path, data, mode).await })
    }

    fn put_multipart<'a>(
        &'a self,
        path: &str,
        chunks: Vec<Vec<u8>>,
        mode: PutCasMode,
    ) -> BoxFuture<'a, Result<PutObjectResult, ObjectStoreError>> {
        let path = path.to_owned();
        Box::pin(async move { self.inner.put_multipart(&path, chunks, mode).await })
    }

    fn get_bytes<'a>(
        &'a self,
        path: &str,
    ) -> BoxFuture<'a, Result<(Vec<u8>, ObjectMeta), ObjectStoreError>> {
        let path = path.to_owned();
        let synchronize = path.ends_with("root_manifest.pb")
            && self
                .barrier_remaining
                .try_update(Ordering::SeqCst, Ordering::SeqCst, |n| n.checked_sub(1))
                .is_ok();
        Box::pin(async move {
            let result = self.inner.get_bytes(&path).await;
            if synchronize {
                self.barrier.wait().await;
            }
            result
        })
    }

    fn get_range<'a>(
        &'a self,
        path: &str,
        range: Range<u64>,
    ) -> BoxFuture<'a, Result<Vec<u8>, ObjectStoreError>> {
        let path = path.to_owned();
        Box::pin(async move { self.inner.get_range(&path, range).await })
    }

    fn head<'a>(&'a self, path: &str) -> BoxFuture<'a, Result<ObjectMeta, ObjectStoreError>> {
        let path = path.to_owned();
        Box::pin(async move { self.inner.head(&path).await })
    }

    fn list_prefix<'a>(
        &'a self,
        prefix: &str,
    ) -> BoxFuture<'a, Result<Vec<ObjectMeta>, ObjectStoreError>> {
        let prefix = prefix.to_owned();
        Box::pin(async move { self.inner.list_prefix(&prefix).await })
    }

    fn delete<'a>(&'a self, path: &str) -> BoxFuture<'a, Result<(), ObjectStoreError>> {
        let path = path.to_owned();
        Box::pin(async move { self.inner.delete(&path).await })
    }
}

#[tokio::test]
async fn concurrent_failover_cas_race_has_exactly_one_winner() {
    let clock = Arc::new(SimClock::new(1_700_000_000_000));
    let inner = Arc::new(SimObjectStore::with_seed(clock, 33));
    let race_store = Arc::new(RaceBarrierStore {
        inner: Arc::clone(&inner),
        barrier: Arc::new(Barrier::new(2)),
        barrier_remaining: AtomicUsize::new(2),
    });
    let manager = Arc::new(RemoteManifestManager::new(
        Arc::clone(&race_store) as Arc<dyn QuorixObjectStore>
    ));
    let shard = "5f3a1c2e-0000-4000-8000-000000000151";

    let manifest_t1 = base_manifest(shard, "node-p1", 1);
    let _lease_t1 = manager
        .bootstrap_manifest(&manifest_t1)
        .await
        .expect("bootstrap term 1");

    let (p2_result, p3_result) = tokio::join!(
        manager.failover_takeover(shard, "node-p2", 1_700_000_003_000),
        manager.failover_takeover(shard, "node-p3", 1_700_000_004_000),
    );

    let mut winners = Vec::new();
    let mut losers = 0usize;
    for result in [p2_result, p3_result] {
        match result {
            Ok(lease) => {
                assert_eq!(lease.manifest.primary_term, 2);
                winners.push(lease);
            }
            Err(ManifestError::FencedByPreconditionFailed {
                shard_uuid,
                primary_term,
                stale_etag,
            }) => {
                assert_eq!(shard_uuid, shard);
                assert_eq!(primary_term, 1);
                assert!(!stale_etag.is_empty());
                losers += 1;
            }
            Err(other) => panic!("unexpected failover error: {other:?}"),
        }
    }
    assert_eq!(winners.len(), 1, "exactly one candidate must win term 2");
    assert_eq!(losers, 1, "exactly one candidate must lose with 412");
    let winner = winners.first().expect("winner");
    assert!(matches!(
        winner.manifest.writer_node_id.as_str(),
        "node-p2" | "node-p3"
    ));

    let (final_manifest, final_etag) = manager.load_manifest(shard).await.expect("load final");
    assert_eq!(final_manifest.primary_term, 2);
    assert_eq!(final_manifest, winner.manifest);
    assert_eq!(final_etag, winner.e_tag);
    assert_eq!(inner.stats().cas_conflicts, 1);
}

#[tokio::test]
async fn retrying_store_retries_503_but_never_412_and_fences_zombie_primary() {
    let clock: Arc<dyn QuorixClock> = Arc::new(SimClock::new(1_700_000_000_000));
    let sim = Arc::new(SimObjectStore::with_seed(Arc::clone(&clock), 44));
    let policy = ObjectRetryPolicy::new(5, 1, 2, 5_000);
    let retrying = Arc::new(RetryingObjectStore::new(
        Arc::clone(&sim) as Arc<dyn QuorixObjectStore>,
        policy,
        Arc::clone(&clock),
        44,
    ));
    let manager = Arc::new(RemoteManifestManager::new(
        Arc::clone(&retrying) as Arc<dyn QuorixObjectStore>
    ));
    let shard = "5f3a1c2e-0000-4000-8000-000000000152";

    let manifest_t1 = base_manifest(shard, "node-p1", 1);
    sim.inject_next_fault(
        SimObjectFaultOp::Put,
        ObjectStoreError::Throttled503 {
            path: root_manifest_key(shard),
        },
    );
    let lease_t1 = manager
        .bootstrap_manifest(&manifest_t1)
        .await
        .expect("bootstrap succeeds after transient 503 retry");
    assert_eq!(retrying.stats().retries, 1);
    assert_eq!(retrying.stats().attempts, 2);

    let zombie = FencedPrimaryHandle::new(Arc::clone(&manager), lease_t1.clone());

    // P2 takes over term 2, rotating the root manifest e_tag.
    let lease_t2 = manager
        .failover_takeover(shard, "node-p2", 1_700_000_005_000)
        .await
        .expect("P2 takeover");
    assert_eq!(lease_t2.manifest.primary_term, 2);

    let retries_before = retrying.stats().retries;
    let attempts_before = retrying.stats().attempts;
    let failures_before = retrying.stats().failures;

    let mut stale = manifest_t1.clone();
    stale.segment_gen = 7;
    let error = zombie
        .commit_manifest(&stale)
        .await
        .expect_err("zombie commit must fail with 412");
    assert!(matches!(
        error,
        ManifestError::FencedByPreconditionFailed {
            primary_term: 1,
            ..
        }
    ));
    assert!(zombie.is_fenced());
    assert_eq!(
        retrying.stats().retries,
        retries_before,
        "412 PreconditionFailed must never be retried"
    );
    assert_eq!(
        retrying.stats().attempts - attempts_before,
        1,
        "412 must complete in a single attempt"
    );
    assert_eq!(retrying.stats().failures, failures_before + 1);

    // Subsequent local commits are refused without touching the retrying store.
    let attempts_after_fence = retrying.stats().attempts;
    for _ in 0..3 {
        let error = zombie
            .commit_manifest(&stale)
            .await
            .expect_err("fenced zombie stays refused");
        assert!(matches!(
            error,
            ManifestError::FencedByPreconditionFailed {
                primary_term: 1,
                ..
            }
        ));
    }
    assert_eq!(retrying.stats().attempts, attempts_after_fence);
    assert!(zombie.take_term_gc_task().is_some());

    let (final_manifest, final_etag) = manager.load_manifest(shard).await.expect("final load");
    assert_eq!(final_manifest, lease_t2.manifest);
    assert_eq!(final_etag, lease_t2.e_tag);
}

#[test]
fn manifest_protobuf_decode_and_checksum_integrity_are_validated_without_panics() {
    let shard = "5f3a1c2e-0000-4000-8000-000000000153";
    let payload = deterministic_bytes(9, 512);
    let entry = RemoteSegmentEntry::from_bytes(shard, 1, 1, "seg-0001.qseg", &payload);
    assert!(entry.verify_blob(&payload));

    let mut tampered = payload.clone();
    tampered[17] ^= 0xff;
    assert!(!entry.verify_blob(&tampered));

    let wal_payload = deterministic_bytes(10, 300);
    let pointer = RemoteTranslogPointer::from_bytes(shard, 1, 1, 0, 9, &wal_payload);
    assert!(pointer.verify_blob(&wal_payload));
    let mut tampered_wal = wal_payload.clone();
    tampered_wal.pop();
    assert!(!pointer.verify_blob(&tampered_wal));

    let mut manifest = base_manifest(shard, "node-p1", 1);
    manifest.segment_gen = 1;
    manifest.max_seq_no = 9;
    manifest.segments.push(entry);
    manifest.translogs.push(pointer);

    let encoded = manifest.encode_pb();
    let decoded = RemoteRootManifest::decode_pb(&encoded).expect("decode valid manifest");
    assert_eq!(decoded, manifest);

    assert!(RemoteRootManifest::decode_pb(&[]).is_err());
    assert!(RemoteRootManifest::decode_pb(&[0xff; 64]).is_err());
    assert!(RemoteRootManifest::decode_pb(&[0x0a, 0xff]).is_err());

    // Structurally valid Protobuf with a shard UUID that disagrees with canonical entry keys.
    let mut mismatched = manifest;
    mismatched.shard_uuid = "other-shard-uuid".to_owned();
    let error =
        RemoteRootManifest::decode_pb(&mismatched.encode_pb()).expect_err("validation must fail");
    assert!(matches!(
        error,
        quorix_cluster::ManifestDecodeError::Validation(_)
    ));
}
