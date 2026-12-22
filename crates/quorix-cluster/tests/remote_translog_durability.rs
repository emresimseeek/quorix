//! Integration tests: RPO=0 remote translog durability matrix and cold replay.
//!
//! Covers:
//! 1. `replicas == 0` + `durability: request` synchronous group-commit S3 + manifest CAS
//!    (`RPO = 0`) with cold failover replay solely from `SimObjectStore`.
//! 2. `replicas >= 1` + `durability: request` local-quorum immediate ACK with background batch
//!    archival reducing S3 PUTs by `>= 50x`.
//! 3. `durability: async` periodic interval flush and `async_batch_max_bytes` threshold flush.
//! 4. Corrupted remote `.qwal` blob `XXH3-128` detection and zombie-primary `412` fencing that
//!    stops further uploads.

#![deny(unsafe_code)]

use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::Arc;
use std::time::{Duration, Instant};

use quorix_cluster::{
    BulkWalOpInput, EffectiveRemoteDurabilityPath, FencedPrimaryHandle, RemoteManifestManager,
    RemoteRootManifest, RemoteTranslogConfig, RemoteTranslogError, RemoteTranslogOpKind,
    RemoteTranslogUploader, TranslogDurabilityMode, replay_remote_translogs,
};
use quorix_common::{BoxFuture, SimClock};
use quorix_storage::{
    ObjectMeta, ObjectStoreError, PutCasMode, PutObjectResult, QuorixObjectStore, SimObjectStore,
};

const SHARD_RPO0: &str = "5f3a1c2e-0000-4000-8000-000000000150";
const SHARD_BATCHED: &str = "5f3a1c2e-0000-4000-8000-000000000151";
const SHARD_ASYNC_PERIODIC: &str = "5f3a1c2e-0000-4000-8000-000000000152";
const SHARD_ASYNC_THRESHOLD: &str = "5f3a1c2e-0000-4000-8000-000000000153";
const SHARD_CORRUPT: &str = "5f3a1c2e-0000-4000-8000-000000000154";
const SHARD_ZOMBIE: &str = "5f3a1c2e-0000-4000-8000-000000000155";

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

async fn bootstrap(
    store: &Arc<dyn QuorixObjectStore>,
    shard_uuid: &str,
    writer_node_id: &str,
    primary_term: u64,
) -> (Arc<RemoteManifestManager>, FencedPrimaryHandle) {
    let manager = Arc::new(RemoteManifestManager::new(Arc::clone(store)));
    let manifest = base_manifest(shard_uuid, writer_node_id, primary_term);
    let lease = manager
        .bootstrap_manifest(&manifest)
        .await
        .expect("bootstrap root manifest");
    let handle = FencedPrimaryHandle::new(Arc::clone(&manager), lease);
    (manager, handle)
}

#[tokio::test]
async fn replicas_zero_request_durability_achieves_rpo_zero_cold_failover() {
    let clock = Arc::new(SimClock::new(1_700_000_000_000));
    let sim = Arc::new(SimObjectStore::with_seed(clock, 150));
    let store: Arc<dyn QuorixObjectStore> = Arc::clone(&sim) as Arc<dyn QuorixObjectStore>;
    let (manager, handle) = bootstrap(&store, SHARD_RPO0, "node-p1", 1).await;

    let config = RemoteTranslogConfig::new(TranslogDurabilityMode::Request, 0)
        .with_sync_group_commit_window_ms(10);
    assert_eq!(
        config.effective_path(),
        EffectiveRemoteDurabilityPath::SyncGroupCommitS3
    );
    let uploader = Arc::new(
        RemoteTranslogUploader::new(Arc::clone(&store), handle, config).expect("create uploader"),
    );
    assert_eq!(
        uploader.effective_path(),
        EffectiveRemoteDurabilityPath::SyncGroupCommitS3
    );

    // 100 concurrent callers coalesce through the synchronous group-commit window. Each caller
    // must observe S3 PUT + root_manifest.pb CAS commit before returning an acknowledged write.
    let mut tasks = Vec::with_capacity(100);
    for index in 0..100i64 {
        let uploader = Arc::clone(&uploader);
        let manager = Arc::clone(&manager);
        let store = Arc::clone(&store);
        tasks.push(tokio::spawn(async move {
            let doc_id = format!("doc-{index}");
            let payload = format!("{{\"doc\":{index},\"payload\":\"exact-{index}\"}}").into_bytes();
            let ack = uploader
                .append(BulkWalOpInput::index(doc_id.clone(), payload.clone()), 7)
                .await
                .expect("group-committed append must succeed");
            assert!(
                ack.durable,
                "replicas==0 request durability must await S3 PUT + manifest CAS before ACK"
            );
            assert_eq!(ack.primary_term, 1);
            assert_eq!(ack.path, EffectiveRemoteDurabilityPath::SyncGroupCommitS3);

            // The authoritative manifest observed immediately after ACK must already cover this
            // sequence number and reference the uploaded blob object.
            let (manifest, _) = manager
                .load_manifest(SHARD_RPO0)
                .await
                .expect("load manifest after ACK");
            assert!(
                manifest.max_seq_no >= ack.seq_no,
                "root_manifest.pb CAS must commit before the write is acknowledged"
            );
            let pointer = manifest
                .translogs
                .iter()
                .find(|pointer| {
                    pointer.min_seq_no <= ack.seq_no && pointer.max_seq_no >= ack.seq_no
                })
                .expect("manifests must reference a translog pointer covering the acked seq_no");
            let meta = store
                .head(&pointer.object_key)
                .await
                .expect("remote translog blob must exist before ACK");
            assert_eq!(meta.size, pointer.length_bytes);
            (ack.seq_no, ack.primary_term, doc_id, payload)
        }));
    }

    let mut acked_seq_nos = Vec::with_capacity(100);
    let mut expected_payloads = BTreeMap::new();
    for task in tasks {
        let (seq_no, primary_term, doc_id, payload) = task.await.expect("ingest task");
        assert_eq!(primary_term, 1);
        acked_seq_nos.push(seq_no);
        expected_payloads.insert(doc_id, payload);
    }
    acked_seq_nos.sort_unstable();
    assert_eq!(acked_seq_nos, (0..100i64).collect::<Vec<_>>());

    let stats = uploader.stats();
    assert_eq!(stats.total_ops_uploaded, 100);
    assert_eq!(stats.s3_put_count, stats.sync_group_commits);
    assert!(stats.sync_group_commits >= 1);
    assert!(
        stats.sync_group_commits < 100,
        "concurrent callers must coalesce into fewer S3 PUTs, got {}",
        stats.sync_group_commits
    );
    assert_eq!(stats.async_batches, 0);

    // Completely destroy the sole local node state.
    drop(uploader);
    let fresh_manager = RemoteManifestManager::new(Arc::clone(&store));
    let (authoritative, _) = fresh_manager
        .load_manifest(SHARD_RPO0)
        .await
        .expect("fresh manager loads authoritative manifest");
    assert_eq!(authoritative.primary_term, 1);
    assert_eq!(authoritative.max_seq_no, 99);
    assert_eq!(
        authoritative.translogs.len(),
        stats.sync_group_commits as usize
    );

    // Cold-recover a brand-new node solely from SimObjectStore.
    let replay = replay_remote_translogs(store.as_ref(), SHARD_RPO0, -1)
        .await
        .expect("cold replay from object store");
    assert_eq!(replay.primary_term, 1);
    assert_eq!(replay.blobs_read, stats.sync_group_commits as usize);
    assert_eq!(replay.replayed_ops.len(), 100);
    assert_eq!(replay.min_seq_no, 0);
    assert_eq!(replay.max_seq_no, 99);
    for (expected_seq_no, record) in replay.replayed_ops.iter().enumerate() {
        assert_eq!(record.seq_no, expected_seq_no as i64);
        assert_eq!(record.primary_term, 1);
        assert_eq!(record.mapping_version, 7);
        assert_eq!(record.op_kind, RemoteTranslogOpKind::Index);
        let expected = expected_payloads
            .get(&record.doc_id)
            .expect("recovered doc_id must have been acknowledged");
        assert_eq!(
            &record.payload, expected,
            "exact payload must survive cold replay"
        );
    }
    assert_eq!(replay.replayed_ops.len(), 100, "RPO = 0: 100/100 recovered");
}

/// Object store wrapper adding a deterministic PUT latency so tests can prove writes do not
/// block on S3 PUTs.
#[derive(Debug)]
struct DelayedPutStore {
    inner: Arc<SimObjectStore>,
    put_delay: Duration,
}

impl DelayedPutStore {
    fn new(inner: Arc<SimObjectStore>, put_delay: Duration) -> Self {
        Self { inner, put_delay }
    }
}

impl QuorixObjectStore for DelayedPutStore {
    fn put_bytes<'a>(
        &'a self,
        path: &str,
        data: Vec<u8>,
        mode: PutCasMode,
    ) -> BoxFuture<'a, Result<PutObjectResult, ObjectStoreError>> {
        let path = path.to_owned();
        Box::pin(async move {
            tokio::time::sleep(self.put_delay).await;
            self.inner.put_bytes(&path, data, mode).await
        })
    }

    fn put_multipart<'a>(
        &'a self,
        path: &str,
        chunks: Vec<Vec<u8>>,
        mode: PutCasMode,
    ) -> BoxFuture<'a, Result<PutObjectResult, ObjectStoreError>> {
        let path = path.to_owned();
        Box::pin(async move {
            tokio::time::sleep(self.put_delay).await;
            self.inner.put_multipart(&path, chunks, mode).await
        })
    }

    fn get_bytes<'a>(
        &'a self,
        path: &str,
    ) -> BoxFuture<'a, Result<(Vec<u8>, ObjectMeta), ObjectStoreError>> {
        let path = path.to_owned();
        Box::pin(async move { self.inner.get_bytes(&path).await })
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
async fn replicas_ge_one_request_durability_archives_in_background_batches() {
    let clock = Arc::new(SimClock::new(1_700_000_000_000));
    let sim = Arc::new(SimObjectStore::with_seed(clock, 151));
    // Every S3 PUT is artificially slowed to 25ms; buffered append path must not await it.
    let delayed: Arc<dyn QuorixObjectStore> = Arc::new(DelayedPutStore::new(
        Arc::clone(&sim),
        Duration::from_millis(25),
    ));
    let (_manager, handle) = bootstrap(&delayed, SHARD_BATCHED, "node-p1", 1).await;

    let config = RemoteTranslogConfig::new(TranslogDurabilityMode::Request, 1)
        .with_async_batch_interval_ms(1_000)
        .with_async_batch_max_bytes(4 * 1024 * 1024);
    assert_eq!(
        config.effective_path(),
        EffectiveRemoteDurabilityPath::LocalQuorumAndAsyncArchive
    );
    let uploader =
        RemoteTranslogUploader::new(Arc::clone(&delayed), handle, config).expect("create uploader");
    assert_eq!(
        uploader.effective_path(),
        EffectiveRemoteDurabilityPath::LocalQuorumAndAsyncArchive
    );
    assert!(uploader.background_archiver_active());

    let puts_before_ingest = sim.stats().puts;
    let mut expected_payloads = BTreeMap::new();
    for batch in 0..10i64 {
        let mut ops = Vec::with_capacity(50);
        for offset in 0..50i64 {
            let index = batch * 50 + offset;
            let doc_id = format!("batched-doc-{index}");
            let payload = format!("{{\"batch\":{batch},\"offset\":{offset}}}").into_bytes();
            expected_payloads.insert(doc_id.clone(), payload.clone());
            ops.push(BulkWalOpInput::index(doc_id, payload));
        }
        let started = Instant::now();
        let acks = uploader
            .append_ops(ops, 3)
            .await
            .expect("buffered append batch");
        let elapsed = started.elapsed();
        assert!(
            elapsed < Duration::from_millis(5),
            "batch {batch} write latency {elapsed:?} must be sub-5ms and not block on S3 PUT"
        );
        assert_eq!(acks.len(), 50);
        for ack in acks {
            assert!(!ack.durable);
            assert_eq!(
                ack.path,
                EffectiveRemoteDurabilityPath::LocalQuorumAndAsyncArchive
            );
        }
    }
    assert_eq!(
        sim.stats().puts,
        puts_before_ingest,
        "ingestion must not issue any S3 PUT before background archival"
    );
    assert_eq!(uploader.stats().s3_put_count, 0);

    // Archive all 500 operations durably in one background-style batch.
    let flush = uploader
        .flush()
        .await
        .expect("flush pending remote translog")
        .expect("pending batch flushed");
    assert_eq!(flush.ops_uploaded, 500);
    assert_eq!(flush.min_seq_no, 0);
    assert_eq!(flush.max_seq_no, 499);

    let stats = uploader.stats();
    assert_eq!(stats.s3_put_count, 1);
    assert_eq!(
        stats.s3_put_count, stats.async_batches,
        "each async batch is one translog S3 PUT"
    );
    assert_eq!(stats.sync_group_commits, 0);
    assert_eq!(stats.total_ops_uploaded, 500);
    assert!(stats.total_uploaded_bytes >= flush.bytes_uploaded);
    assert!(stats.max_upload_latency_us >= stats.last_upload_latency_us);
    let put_reduction_ratio = 500 / stats.s3_put_count;
    assert!(
        put_reduction_ratio >= 50 && stats.s3_put_count <= 10,
        "expected >= 50x PUT reduction for 500 ops, got {} PUTs ({put_reduction_ratio}x)",
        stats.s3_put_count
    );
    assert!(
        sim.stats().puts < puts_before_ingest + 100,
        "batching must not translate into per-operation S3 PUTs"
    );

    let replay = replay_remote_translogs(&*delayed, SHARD_BATCHED, -1)
        .await
        .expect("replay archived batch");
    assert_eq!(replay.replayed_ops.len(), 500);
    assert_eq!(replay.blobs_read, 1);
    assert_eq!(replay.min_seq_no, 0);
    assert_eq!(replay.max_seq_no, 499);
    for (expected_seq_no, record) in replay.replayed_ops.iter().enumerate() {
        assert_eq!(record.seq_no, expected_seq_no as i64);
        assert_eq!(
            record.payload,
            *expected_payloads
                .get(&record.doc_id)
                .expect("doc_id must have been written")
        );
    }
}

#[tokio::test]
async fn async_durability_periodic_and_size_threshold_batches_upload_cleanly() {
    let clock = Arc::new(SimClock::new(1_700_000_000_000));
    let sim = Arc::new(SimObjectStore::with_seed(clock, 152));
    let store: Arc<dyn QuorixObjectStore> = Arc::clone(&sim) as Arc<dyn QuorixObjectStore>;

    // --- Periodic background flush (50ms interval). ---
    let (_, periodic_handle) = bootstrap(&store, SHARD_ASYNC_PERIODIC, "node-p1", 1).await;
    let periodic_config = RemoteTranslogConfig::new(TranslogDurabilityMode::Async, 1)
        .with_async_batch_interval_ms(50)
        .with_async_batch_max_bytes(4 * 1024 * 1024);
    assert_eq!(
        periodic_config.effective_path(),
        EffectiveRemoteDurabilityPath::AsyncBatchUpload
    );
    let periodic_uploader =
        RemoteTranslogUploader::new(Arc::clone(&store), periodic_handle, periodic_config)
            .expect("periodic uploader");
    assert_eq!(
        periodic_uploader.effective_path(),
        EffectiveRemoteDurabilityPath::AsyncBatchUpload
    );

    let mut periodic_ops = Vec::new();
    for index in 0..5u32 {
        periodic_ops.push(BulkWalOpInput::index(
            format!("periodic-{index}"),
            format!("{{\"n\":{index}}}").into_bytes(),
        ));
    }
    let acks = periodic_uploader
        .append_ops(periodic_ops, 2)
        .await
        .expect("async append");
    assert_eq!(acks.len(), 5);
    assert!(acks.iter().all(|ack| !ack.durable));
    assert_eq!(
        periodic_uploader.stats().async_batches,
        0,
        "below-threshold writes stay buffered until the periodic tick"
    );

    let stats = tokio::time::timeout(Duration::from_secs(2), async {
        loop {
            let stats = periodic_uploader.stats();
            if stats.async_batches >= 1 {
                break stats;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("periodic background flush must complete");
    assert_eq!(stats.async_batches, 1);
    assert_eq!(stats.s3_put_count, 1);
    assert_eq!(stats.total_ops_uploaded, 5);
    assert!(stats.total_uploaded_bytes > 0);
    assert_eq!(stats.sync_group_commits, 0);

    let periodic_replay = replay_remote_translogs(store.as_ref(), SHARD_ASYNC_PERIODIC, -1)
        .await
        .expect("replay periodic batch");
    assert_eq!(periodic_replay.replayed_ops.len(), 5);
    assert_eq!(periodic_replay.min_seq_no, 0);
    assert_eq!(periodic_replay.max_seq_no, 4);
    drop(periodic_uploader);

    // --- 4 MiB-style max-bytes threshold flush (scaled down to 512 bytes). ---
    let (_, threshold_handle) = bootstrap(&store, SHARD_ASYNC_THRESHOLD, "node-p1", 1).await;
    let threshold_config = RemoteTranslogConfig::new(TranslogDurabilityMode::Async, 0)
        .with_async_batch_interval_ms(1_000)
        .with_async_batch_max_bytes(512);
    let threshold_uploader =
        RemoteTranslogUploader::new(Arc::clone(&store), threshold_handle, threshold_config)
            .expect("threshold uploader");
    assert_eq!(
        threshold_uploader.effective_path(),
        EffectiveRemoteDurabilityPath::AsyncBatchUpload
    );
    let large_payload = vec![b'x'; 600];
    let ack = threshold_uploader
        .append(
            BulkWalOpInput::index("threshold-doc", large_payload.clone()),
            5,
        )
        .await
        .expect("threshold append");
    assert!(
        ack.durable,
        "reaching async_batch_max_bytes must trigger an immediate batch upload"
    );
    let threshold_stats = threshold_uploader.stats();
    assert_eq!(threshold_stats.async_batches, 1);
    assert_eq!(threshold_stats.s3_put_count, 1);
    assert_eq!(threshold_stats.total_ops_uploaded, 1);
    assert_eq!(threshold_stats.sync_group_commits, 0);

    let threshold_replay = replay_remote_translogs(store.as_ref(), SHARD_ASYNC_THRESHOLD, -1)
        .await
        .expect("replay threshold batch");
    assert_eq!(threshold_replay.replayed_ops.len(), 1);
    assert_eq!(threshold_replay.replayed_ops[0].doc_id, "threshold-doc");
    assert_eq!(threshold_replay.replayed_ops[0].payload, large_payload);
    assert_eq!(threshold_replay.replayed_ops[0].mapping_version, 5);
}

#[tokio::test]
async fn corrupted_remote_blob_is_detected_and_zombie_primary_412_stops_uploading() {
    let clock = Arc::new(SimClock::new(1_700_000_000_000));
    let sim = Arc::new(SimObjectStore::with_seed(clock, 153));
    let store: Arc<dyn QuorixObjectStore> = Arc::clone(&sim) as Arc<dyn QuorixObjectStore>;

    // --- Corrupted remote translog blob detection. ---
    let (corrupt_manager, corrupt_handle) = bootstrap(&store, SHARD_CORRUPT, "node-p1", 1).await;
    let corrupt_config = RemoteTranslogConfig::new(TranslogDurabilityMode::Request, 0);
    let corrupt_uploader =
        RemoteTranslogUploader::new(Arc::clone(&store), corrupt_handle, corrupt_config.clone())
            .expect("corrupt test uploader");
    for index in 0..3u32 {
        let ack = corrupt_uploader
            .append(
                BulkWalOpInput::index(
                    format!("corrupt-{index}"),
                    format!("{{\"v\":{index}}}").into_bytes(),
                ),
                1,
            )
            .await
            .expect("append");
        assert!(ack.durable);
    }
    let (manifest, _) = corrupt_manager
        .load_manifest(SHARD_CORRUPT)
        .await
        .expect("load corrupt shard manifest");
    let pointer = manifest
        .translogs
        .first()
        .expect("at least one translog pointer")
        .clone();
    let (mut blob_bytes, _) = store
        .get_bytes(&pointer.object_key)
        .await
        .expect("read remote qwal blob");
    let flip_index = blob_bytes.len() / 2;
    blob_bytes[flip_index] ^= 0xff;
    store
        .put_bytes(&pointer.object_key, blob_bytes, PutCasMode::Overwrite)
        .await
        .expect("overwrite corrupted blob");

    let error = replay_remote_translogs(store.as_ref(), SHARD_CORRUPT, -1)
        .await
        .expect_err("corrupted remote translog must fail replay loudly");
    match &error {
        RemoteTranslogError::Corruption { path, reason } => {
            assert_eq!(path, &pointer.object_key);
            assert!(
                reason.contains("XXH3-128"),
                "corruption reason must mention XXH3-128, got: {reason}"
            );
        }
        other => panic!("expected corruption error, got {other:?}"),
    }
    assert!(!error.is_fenced());

    // --- Zombie primary 412 fence stops uploading. ---
    let (zombie_manager, zombie_lease_handle) = bootstrap(&store, SHARD_ZOMBIE, "node-p1", 1).await;
    let zombie_uploader = RemoteTranslogUploader::new(
        Arc::clone(&store),
        zombie_lease_handle,
        RemoteTranslogConfig::new(TranslogDurabilityMode::Request, 0),
    )
    .expect("zombie uploader");

    // Another node takes over term 2, rotating the root manifest e_tag.
    let term2_lease = zombie_manager
        .failover_takeover(SHARD_ZOMBIE, "node-p2", 1_700_000_005_000)
        .await
        .expect("P2 failover takeover");
    assert_eq!(term2_lease.manifest.primary_term, 2);

    let puts_before_zombie = sim.stats().puts;
    let error = zombie_uploader
        .append(BulkWalOpInput::index("zombie-0", b"{}".to_vec()), 1)
        .await
        .expect_err("zombie primary translog manifest commit must be fenced with 412");
    assert!(error.is_fenced(), "expected 412 fence error, got {error:?}");
    assert_eq!(error.status_code(), Some(412));
    assert!(zombie_uploader.is_fenced());
    assert_eq!(zombie_uploader.stats().s3_put_count, 1);
    let puts_after_fence = sim.stats().puts;
    assert!(
        puts_after_fence > puts_before_zombie,
        "zombie's first attempt uploads its blob then fails the manifest CAS"
    );

    // Further attempts must be refused locally without any S3 PUT.
    for attempt in 1..=3u32 {
        let error = zombie_uploader
            .append(
                BulkWalOpInput::index(format!("zombie-{attempt}"), b"{}".to_vec()),
                1,
            )
            .await
            .expect_err("fenced zombie must stop uploading");
        assert!(error.is_fenced());
        assert_eq!(error.status_code(), Some(412));
        assert_eq!(sim.stats().puts, puts_after_fence);
        assert_eq!(zombie_uploader.stats().s3_put_count, 1);
    }

    // Authoritative term-2 root manifest remains untouched by the zombie.
    let (authoritative, authoritative_etag) = zombie_manager
        .load_manifest(SHARD_ZOMBIE)
        .await
        .expect("load authoritative manifest");
    assert_eq!(authoritative, term2_lease.manifest);
    assert_eq!(authoritative_etag, term2_lease.e_tag);
    assert!(authoritative.translogs.is_empty());
    assert_eq!(authoritative.primary_term, 2);
}
