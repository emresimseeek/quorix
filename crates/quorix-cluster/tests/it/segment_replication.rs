//! Integration tests for default Segment Replication:
//! checkpoints, incremental diff, mapping version barrier, corrupted chunk retry,
//! stale term/gen rejection, and durable `commit_<gen>.qmeta` persistence on `SimStorageIo`.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Duration;

use quorix_cluster::{
    PrimaryCheckpointPublisher, ReplicaPullConfig, ReplicaPullCoordinator, ReplicaPullOutcome,
    ReplicationStage, SegmentFileServer, compute_segment_file_spec,
};
use quorix_common::{BoxFuture, NodeId, QuorixError, QuorixResult};
use quorix_raft::MappingVersionBarrier;
use quorix_storage::{
    AlignedBufPool, OpenFlags, PAGE_SIZE, RandomReadWrite, SimStorageIo, StorageIo, SyncMode,
    commit_meta_filename, decode_commit_meta,
};
use quorix_transport::{
    BulkWalBatch, PeerCapabilities, QuicServerHandler, QuorixNetwork, SEGMENT_CHUNK_BYTES,
    SearchStreamReceiver, SegmentChunkStream, SegmentFetchRequest, TransportFrame,
    TransportSearchRequest,
};

async fn write_bytes(
    io: &SimStorageIo,
    pool: &Arc<AlignedBufPool>,
    path: &Path,
    data: &[u8],
) -> QuorixResult<()> {
    let file = io.open_buffered(path, OpenFlags::create_truncate()).await?;
    let mut buf = pool.acquire(SEGMENT_CHUNK_BYTES.max(PAGE_SIZE));
    let mut offset = 0usize;
    while offset < data.len() {
        let take = (data.len() - offset).min(buf.cap());
        buf.copy_from_slice(&data[offset..offset + take]);
        let (res, returned) = file.write_at(offset as u64, buf, SyncMode::None).await;
        buf = returned;
        let wrote = res?;
        assert!(wrote > 0, "expected non-zero write");
        offset += wrote;
    }
    file.fsync().await?;
    Ok(())
}

async fn read_bytes(io: &SimStorageIo, pool: &Arc<AlignedBufPool>, path: &Path) -> Vec<u8> {
    let file = io
        .open_buffered(path, OpenFlags::read_only())
        .await
        .expect("open_buffered");
    let len = file.len().await.expect("len") as usize;
    let mut out = vec![0u8; len];
    let mut buf = pool.acquire(SEGMENT_CHUNK_BYTES.max(PAGE_SIZE));
    let mut offset = 0usize;
    while offset < len {
        let want = (len - offset).min(buf.cap());
        buf.clear();
        let (res, returned) = file.read_at(offset as u64, want, buf).await;
        buf = returned;
        let got = res.expect("read_at");
        assert!(got > 0, "unexpected EOF");
        out[offset..offset + got].copy_from_slice(&buf.as_slice()[..got]);
        offset += got;
    }
    out
}

fn deterministic_bytes(seed: u8, len: usize) -> Vec<u8> {
    (0..len)
        .map(|i| seed.wrapping_add((i.wrapping_mul(37) ^ (i >> 5)) as u8))
        .collect()
}

/// Loopback `QuorixNetwork` backed directly by a [`SegmentFileServer`].
struct LoopbackSegmentNetwork {
    server: Arc<SegmentFileServer<SimStorageIo>>,
    fetch_calls: AtomicUsize,
    fetched_files: std::sync::Mutex<Vec<String>>,
    corrupt_chunk_once_for: Option<String>,
    corrupted_chunk_index: u32,
    did_corrupt: AtomicBool,
}

impl LoopbackSegmentNetwork {
    fn new(server: Arc<SegmentFileServer<SimStorageIo>>) -> Self {
        Self {
            server,
            fetch_calls: AtomicUsize::new(0),
            fetched_files: std::sync::Mutex::new(Vec::new()),
            corrupt_chunk_once_for: None,
            corrupted_chunk_index: 1,
            did_corrupt: AtomicBool::new(false),
        }
    }

    fn with_single_byte_corruption(mut self, file_name: &str, chunk_index: u32) -> Self {
        self.corrupt_chunk_once_for = Some(file_name.to_owned());
        self.corrupted_chunk_index = chunk_index;
        self
    }

    fn take_fetched_files(&self) -> Vec<String> {
        std::mem::take(
            &mut *self
                .fetched_files
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
        )
    }

    fn fetch_call_count(&self) -> usize {
        self.fetch_calls.load(Ordering::SeqCst)
    }
}

impl QuorixNetwork for LoopbackSegmentNetwork {
    fn peer_capabilities(&self, peer: NodeId) -> BoxFuture<'_, QuorixResult<PeerCapabilities>> {
        Box::pin(async move {
            Ok(PeerCapabilities {
                node_id: peer,
                cluster_name: "quorix-test".to_owned(),
                version: "0.1.0".to_owned(),
                capabilities: vec!["segment_repl".to_owned()],
                min_wire_version: 1,
                max_wire_version: 1,
                min_schema_version: 1,
                max_schema_version: 1,
                negotiated_wire_version: 1,
                feature_bits: 0,
                negotiated_features: 0,
                node_version: 1,
                min_cluster_version: 1,
                max_cluster_version: 1,
                node_roles: vec!["data".to_owned()],
            })
        })
    }

    fn send_control(
        &self,
        _peer: NodeId,
        _frame: TransportFrame,
    ) -> BoxFuture<'_, QuorixResult<TransportFrame>> {
        Box::pin(async move {
            Err(QuorixError::IllegalArgument {
                reason: "control RPC unused in segment replication test".to_owned(),
            })
        })
    }

    fn send_bulk_wal(
        &self,
        _peer: NodeId,
        _batch: BulkWalBatch,
    ) -> BoxFuture<'_, QuorixResult<TransportFrame>> {
        Box::pin(async move {
            Err(QuorixError::IllegalArgument {
                reason: "bulk WAL unused in segment replication test".to_owned(),
            })
        })
    }

    fn open_search_stream(
        &self,
        _peer: NodeId,
        _req: TransportSearchRequest,
    ) -> BoxFuture<'_, QuorixResult<SearchStreamReceiver>> {
        Box::pin(async move {
            Err(QuorixError::IllegalArgument {
                reason: "search stream unused in segment replication test".to_owned(),
            })
        })
    }

    fn fetch_segment_chunks(
        &self,
        _peer: NodeId,
        req: SegmentFetchRequest,
    ) -> BoxFuture<'_, QuorixResult<SegmentChunkStream>> {
        self.fetch_calls.fetch_add(1, Ordering::SeqCst);
        self.fetched_files
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(req.file_name.clone());

        let should_corrupt = self
            .corrupt_chunk_once_for
            .as_deref()
            .is_some_and(|target| target == req.file_name)
            && !self.did_corrupt.swap(true, Ordering::SeqCst);
        let corrupt_idx = self.corrupted_chunk_index;
        let server = Arc::clone(&self.server);

        Box::pin(async move {
            let peer_addr = "127.0.0.1:9300".parse().expect("socket addr");
            let mut chunks = server.handle_segment_fetch(peer_addr, req, 0).await?;
            if should_corrupt
                && let Some(chunk) = chunks.get_mut(corrupt_idx as usize)
                && let Some(byte) = chunk.payload.first_mut()
            {
                *byte ^= 0xFF;
            }
            let (tx, rx) = tokio::sync::mpsc::channel(chunks.len().max(1));
            for chunk in chunks {
                let _ = tx.send(Ok(chunk)).await;
            }
            Ok(rx)
        })
    }
}

#[tokio::test]
async fn incremental_multi_gen_segment_replication_syncs_and_prunes() {
    let primary_io = Arc::new(SimStorageIo::new());
    let replica_io = Arc::new(SimStorageIo::new());
    let pool = Arc::new(AlignedBufPool::new());
    let primary_dir = PathBuf::from("/primary/orders/0");
    let replica_dir = PathBuf::from("/replica/orders/0");
    primary_io
        .create_dir_all(&primary_dir)
        .expect("primary dir");
    replica_io
        .create_dir_all(&replica_dir)
        .expect("replica dir");
    let shard_uuid = [7u8; 16];

    let publisher = Arc::new(PrimaryCheckpointPublisher::new(
        Arc::clone(&primary_io),
        Arc::clone(&pool),
        primary_dir.clone(),
        "orders",
        0,
        1,
    ));
    let server = Arc::new(SegmentFileServer::new());
    server.register(Arc::clone(&publisher));

    let network = Arc::new(LoopbackSegmentNetwork::new(server));
    let barrier = MappingVersionBarrier::new();
    barrier.record_version("orders", 1);

    let replica = ReplicaPullCoordinator::new(
        Arc::clone(&replica_io),
        Arc::clone(&pool),
        replica_dir.clone(),
        "orders",
        0,
        shard_uuid,
        NodeId::new("primary-1").expect("node id"),
        Arc::clone(&network) as Arc<dyn QuorixNetwork>,
        barrier,
        ReplicaPullConfig::default(),
    );

    // Gen 1: seg_01.qseg (150 KiB => 3 chunks of 64/64/22 KiB)
    let seg_01 = deterministic_bytes(0x11, 150 * 1024);
    write_bytes(
        &primary_io,
        &pool,
        &primary_dir.join("seg_01.qseg"),
        &seg_01,
    )
    .await
    .expect("write seg_01");
    let cp1 = publisher
        .publish_checkpoint(&["seg_01.qseg".to_owned()], 10, 10, 1)
        .await
        .expect("publish cp1");

    let out1 = replica.pull_and_apply(&cp1).await.expect("apply cp1");
    match out1 {
        ReplicaPullOutcome::Applied {
            segment_gen,
            fetched_files,
            skipped_files,
            bytes_fetched,
            commit_path,
            ..
        } => {
            assert_eq!(segment_gen, 1);
            assert_eq!(fetched_files, vec!["seg_01.qseg"]);
            assert!(skipped_files.is_empty());
            assert_eq!(bytes_fetched, seg_01.len() as u64);
            assert_eq!(commit_path, replica_dir.join(commit_meta_filename(1)));
        }
        other => panic!("expected Applied, got {other:?}"),
    }
    assert_eq!(network.take_fetched_files(), vec!["seg_01.qseg"]);

    // Gen 2: seg_01.qseg unchanged + new seg_01.del + new seg_02.qseg
    let del_01 = deterministic_bytes(0x22, 4 * 1024);
    let seg_02 = deterministic_bytes(0x33, 80 * 1024);
    write_bytes(&primary_io, &pool, &primary_dir.join("seg_01.del"), &del_01)
        .await
        .expect("write del_01");
    write_bytes(
        &primary_io,
        &pool,
        &primary_dir.join("seg_02.qseg"),
        &seg_02,
    )
    .await
    .expect("write seg_02");
    let cp2 = publisher
        .publish_checkpoint(
            &[
                "seg_01.qseg".to_owned(),
                "seg_01.del".to_owned(),
                "seg_02.qseg".to_owned(),
            ],
            25,
            24,
            1,
        )
        .await
        .expect("publish cp2");

    let out2 = replica.pull_and_apply(&cp2).await.expect("apply cp2");
    match out2 {
        ReplicaPullOutcome::Applied {
            segment_gen,
            fetched_files,
            skipped_files,
            bytes_fetched,
            ..
        } => {
            assert_eq!(segment_gen, 2);
            assert_eq!(fetched_files, vec!["seg_01.del", "seg_02.qseg"]);
            assert_eq!(skipped_files, vec!["seg_01.qseg"]);
            assert_eq!(bytes_fetched, (del_01.len() + seg_02.len()) as u64);
        }
        other => panic!("expected Applied, got {other:?}"),
    }
    assert_eq!(
        network.take_fetched_files(),
        vec!["seg_01.del", "seg_02.qseg"]
    );

    // Gen 3: merge replaces seg_01.* + seg_02.qseg with seg_03.qseg; old files must be pruned.
    let seg_03 = deterministic_bytes(0x44, 192 * 1024);
    write_bytes(
        &primary_io,
        &pool,
        &primary_dir.join("seg_03.qseg"),
        &seg_03,
    )
    .await
    .expect("write seg_03");
    let cp3 = publisher
        .publish_checkpoint(&["seg_03.qseg".to_owned()], 40, 40, 1)
        .await
        .expect("publish cp3");

    let out3 = replica.pull_and_apply(&cp3).await.expect("apply cp3");
    match out3 {
        ReplicaPullOutcome::Applied {
            segment_gen,
            fetched_files,
            pruned_files,
            commit_path,
            ..
        } => {
            assert_eq!(segment_gen, 3);
            assert_eq!(fetched_files, vec!["seg_03.qseg"]);
            assert_eq!(
                pruned_files,
                vec!["seg_01.del", "seg_01.qseg", "seg_02.qseg"]
            );
            let meta_bytes = read_bytes(&replica_io, &pool, &commit_path).await;
            let meta = decode_commit_meta(&meta_bytes).expect("decode commit_meta");
            assert_eq!(meta.commit_gen, 3);
            assert_eq!(meta.primary_term.as_u64(), 1);
            assert_eq!(meta.max_seq_no.as_i64(), 40);
            assert_eq!(meta.local_checkpoint.as_i64(), 40);
            assert_eq!(meta.segments.len(), 1);
            assert_eq!(meta.segments[0].qseg_filename, "seg_03.qseg");
        }
        other => panic!("expected Applied, got {other:?}"),
    }

    // Verify whole-file XXH3-128 parity on disk.
    let primary_spec = compute_segment_file_spec(&*primary_io, &pool, &primary_dir, "seg_03.qseg")
        .await
        .expect("primary spec");
    let replica_spec = compute_segment_file_spec(&*replica_io, &pool, &replica_dir, "seg_03.qseg")
        .await
        .expect("replica spec");
    assert_eq!(primary_spec, replica_spec);

    // Verify live /_cat/segment_replication row.
    let row = replica.stats().snapshot();
    assert_eq!(row.index, "orders");
    assert_eq!(row.shard, 0);
    assert_eq!(row.stage, ReplicationStage::Done);
    assert_eq!(row.bytes_behind, 0);
    assert_eq!(row.files_behind, 0);
    assert_eq!(row.checkpoints_behind, 0);
    assert_eq!(row.primary_checkpoint, 3);
    assert_eq!(row.replica_checkpoint, 3);
    assert_eq!(row.replica_indexing_ops, 0);
    assert_eq!(row.corrupted_chunk_retries, 0);
}

#[tokio::test]
async fn mapping_version_barrier_holds_commit_until_schema_catches_up() {
    let primary_io = Arc::new(SimStorageIo::new());
    let replica_io = Arc::new(SimStorageIo::new());
    let pool = Arc::new(AlignedBufPool::new());
    let primary_dir = PathBuf::from("/primary/events/0");
    let replica_dir = PathBuf::from("/replica/events/0");
    primary_io
        .create_dir_all(&primary_dir)
        .expect("primary dir");
    replica_io
        .create_dir_all(&replica_dir)
        .expect("replica dir");

    let publisher = Arc::new(PrimaryCheckpointPublisher::new(
        Arc::clone(&primary_io),
        Arc::clone(&pool),
        primary_dir.clone(),
        "events",
        0,
        1,
    ));
    let data = deterministic_bytes(0x55, 32 * 1024);
    write_bytes(&primary_io, &pool, &primary_dir.join("seg_01.qseg"), &data)
        .await
        .expect("write seg_01");
    let cp = publisher
        .publish_checkpoint(&["seg_01.qseg".to_owned()], 5, 5, 5)
        .await
        .expect("publish cp");

    let server = Arc::new(SegmentFileServer::new());
    server.register(publisher);
    let network = Arc::new(LoopbackSegmentNetwork::new(server));

    let barrier = MappingVersionBarrier::new();
    barrier.record_version("events", 3);

    let replica = Arc::new(ReplicaPullCoordinator::new(
        Arc::clone(&replica_io),
        Arc::clone(&pool),
        replica_dir,
        "events",
        0,
        [9u8; 16],
        NodeId::new("primary-1").expect("node id"),
        network,
        barrier.clone(),
        ReplicaPullConfig {
            mapping_barrier_timeout: Duration::from_secs(3600),
            ..ReplicaPullConfig::default()
        },
    ));

    let replica_task = Arc::clone(&replica);
    let cp_task = cp.clone();
    let handle = tokio::spawn(async move { replica_task.pull_and_apply(&cp_task).await });

    // Wait until the replica is suspended at WAITING_FOR_MAPPING; it has not committed yet.
    tokio::time::timeout(Duration::from_secs(30), async {
        while replica.stats().snapshot().stage != ReplicationStage::WaitingForMapping {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("replica reached WAITING_FOR_MAPPING");
    assert_eq!(
        replica.stats().snapshot().stage,
        ReplicationStage::WaitingForMapping
    );
    assert!(replica.live_checkpoint().await.is_none());

    // Advance mapping version to 5 -> replica should unblock and commit immediately.
    barrier.record_version("events", 5);
    let outcome = handle
        .await
        .expect("join")
        .expect("pull should succeed after barrier");
    match outcome {
        ReplicaPullOutcome::Applied {
            mapping_version,
            segment_gen,
            ..
        } => {
            assert_eq!(mapping_version, 5);
            assert_eq!(segment_gen, 1);
        }
        other => panic!("expected Applied, got {other:?}"),
    }
    assert_eq!(replica.stats().snapshot().stage, ReplicationStage::Done);
    assert_eq!(replica.stats().snapshot().replica_indexing_ops, 0);
}

#[tokio::test]
async fn corrupted_chunk_is_rejected_and_cleanly_retried() {
    let primary_io = Arc::new(SimStorageIo::new());
    let replica_io = Arc::new(SimStorageIo::new());
    let pool = Arc::new(AlignedBufPool::new());
    let primary_dir = PathBuf::from("/primary/logs/0");
    let replica_dir = PathBuf::from("/replica/logs/0");
    primary_io
        .create_dir_all(&primary_dir)
        .expect("primary dir");
    replica_io
        .create_dir_all(&replica_dir)
        .expect("replica dir");

    let publisher = Arc::new(PrimaryCheckpointPublisher::new(
        Arc::clone(&primary_io),
        Arc::clone(&pool),
        primary_dir.clone(),
        "logs",
        0,
        1,
    ));
    // 140 KiB => 3 chunks; fault injector corrupts chunk index 1 (chunk #2) on attempt 1.
    let seg_data = deterministic_bytes(0x7A, 140 * 1024);
    write_bytes(
        &primary_io,
        &pool,
        &primary_dir.join("seg_01.qseg"),
        &seg_data,
    )
    .await
    .expect("write seg_01");
    let cp = publisher
        .publish_checkpoint(&["seg_01.qseg".to_owned()], 12, 12, 1)
        .await
        .expect("publish cp");

    let server = Arc::new(SegmentFileServer::new());
    server.register(publisher);
    let network =
        Arc::new(LoopbackSegmentNetwork::new(server).with_single_byte_corruption("seg_01.qseg", 1));
    let barrier = MappingVersionBarrier::new();
    barrier.record_version("logs", 1);

    let replica = ReplicaPullCoordinator::new(
        Arc::clone(&replica_io),
        Arc::clone(&pool),
        replica_dir.clone(),
        "logs",
        0,
        [3u8; 16],
        NodeId::new("primary-1").expect("node id"),
        Arc::clone(&network) as Arc<dyn QuorixNetwork>,
        barrier,
        ReplicaPullConfig::default(),
    );

    let outcome = replica
        .pull_and_apply(&cp)
        .await
        .expect("retry should succeed");
    match outcome {
        ReplicaPullOutcome::Applied {
            corrupted_chunk_retries,
            fetched_files,
            ..
        } => {
            assert_eq!(fetched_files, vec!["seg_01.qseg"]);
            assert!(corrupted_chunk_retries >= 1);
        }
        other => panic!("expected Applied, got {other:?}"),
    }
    assert_eq!(network.fetch_call_count(), 2);

    // Ensure no orphan .repl.tmp remains and on-disk XXH3-128 matches primary bit-for-bit.
    let entries = replica_io.read_dir(&replica_dir).await.expect("read_dir");
    assert!(
        !entries
            .iter()
            .any(|p| p.to_string_lossy().ends_with(".repl.tmp"))
    );

    let primary_spec = compute_segment_file_spec(&*primary_io, &pool, &primary_dir, "seg_01.qseg")
        .await
        .expect("primary spec");
    let replica_spec = compute_segment_file_spec(&*replica_io, &pool, &replica_dir, "seg_01.qseg")
        .await
        .expect("replica spec");
    assert_eq!(primary_spec.file_xxh3_128, replica_spec.file_xxh3_128);
    assert!(replica.stats().snapshot().corrupted_chunk_retries >= 1);
    assert_eq!(replica.stats().snapshot().replica_indexing_ops, 0);
}

#[tokio::test]
async fn stale_term_and_generation_checkpoints_are_ignored() {
    let primary_io = Arc::new(SimStorageIo::new());
    let replica_io = Arc::new(SimStorageIo::new());
    let pool = Arc::new(AlignedBufPool::new());
    let primary_dir = PathBuf::from("/primary/metrics/0");
    let replica_dir = PathBuf::from("/replica/metrics/0");
    primary_io
        .create_dir_all(&primary_dir)
        .expect("primary dir");
    replica_io
        .create_dir_all(&replica_dir)
        .expect("replica dir");

    let publisher = Arc::new(PrimaryCheckpointPublisher::new(
        Arc::clone(&primary_io),
        Arc::clone(&pool),
        primary_dir.clone(),
        "metrics",
        0,
        2,
    ));
    let data = deterministic_bytes(0x99, 16 * 1024);
    write_bytes(&primary_io, &pool, &primary_dir.join("seg_01.qseg"), &data)
        .await
        .expect("write seg_01");
    let cp_term2_gen1 = publisher
        .publish_checkpoint(&["seg_01.qseg".to_owned()], 5, 5, 1)
        .await
        .expect("cp1");
    let cp_term2_gen2 = publisher
        .publish_checkpoint(&["seg_01.qseg".to_owned()], 8, 8, 1)
        .await
        .expect("cp2");

    let server = Arc::new(SegmentFileServer::new());
    server.register(publisher);
    let network = Arc::new(LoopbackSegmentNetwork::new(server));
    let barrier = MappingVersionBarrier::new();
    barrier.record_version("metrics", 1);

    let replica = ReplicaPullCoordinator::new(
        Arc::clone(&replica_io),
        Arc::clone(&pool),
        replica_dir,
        "metrics",
        0,
        [5u8; 16],
        NodeId::new("primary-1").expect("node id"),
        Arc::clone(&network) as Arc<dyn QuorixNetwork>,
        barrier,
        ReplicaPullConfig::default(),
    );

    assert!(matches!(
        replica.pull_and_apply(&cp_term2_gen2).await.expect("apply"),
        ReplicaPullOutcome::Applied {
            primary_term: 2,
            segment_gen: 2,
            ..
        }
    ));
    let calls_after_apply = network.fetch_call_count();

    // Same term, older gen.
    assert_eq!(
        replica
            .pull_and_apply(&cp_term2_gen1)
            .await
            .expect("stale gen"),
        ReplicaPullOutcome::IgnoredStale {
            local_term: 2,
            local_gen: 2,
            checkpoint_term: 2,
            checkpoint_gen: 1,
        }
    );

    // Same term, same gen.
    assert_eq!(
        replica
            .pull_and_apply(&cp_term2_gen2)
            .await
            .expect("duplicate gen"),
        ReplicaPullOutcome::IgnoredStale {
            local_term: 2,
            local_gen: 2,
            checkpoint_term: 2,
            checkpoint_gen: 2,
        }
    );

    // Lower term, higher gen.
    let mut lower_term_cp = cp_term2_gen2.clone();
    lower_term_cp.primary_term = 1;
    lower_term_cp.segment_gen = 99;
    assert_eq!(
        replica
            .pull_and_apply(&lower_term_cp)
            .await
            .expect("stale term"),
        ReplicaPullOutcome::IgnoredStale {
            local_term: 2,
            local_gen: 2,
            checkpoint_term: 1,
            checkpoint_gen: 99,
        }
    );

    assert_eq!(replica.live_term_gen().await, (2, 2));
    assert_eq!(network.fetch_call_count(), calls_after_apply);
}
