//! Integration tests for Primary Segment Pinning Leases:
//! chunk-progress renewal past 10x stall_timeout_ms, concurrent aggressive merges,
//! High/Flood disk watermark eviction + replica reconnect recovery, and multi-replica shared pinning.

use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Duration;

use quorix_cluster::{
    DiskWatermarkConfig, DiskWatermarkState, LeaseState, PrimaryCheckpointPublisher,
    ReplicaPullConfig, ReplicaPullCoordinator, ReplicaPullOutcome, SegmentFileServer,
    SegmentPinningLeaseManager, is_lease_evicted_error,
};
use quorix_common::{BoxFuture, NodeId, QuorixResult};
use quorix_raft::MappingVersionBarrier;
use quorix_storage::{
    AlignedBufPool, OpenFlags, PAGE_SIZE, RandomReadWrite, SimStorageIo, StorageIo, SyncMode,
};
use quorix_transport::{
    BulkWalBatch, PeerCapabilities, QuicServerHandler, QuorixNetwork, SEGMENT_CHUNK_BYTES,
    SearchStreamReceiver, SegmentChunkStream, SegmentFetchRequest, TransportFrame,
    TransportSearchRequest,
};
use xxhash_rust::xxh3::xxh3_128;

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

fn deterministic_bytes(seed: u8, len: usize) -> Vec<u8> {
    (0..len)
        .map(|i| seed.wrapping_add((i.wrapping_mul(31) ^ (i >> 4)) as u8))
        .collect()
}

fn replica_addr(port: u16) -> SocketAddr {
    SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), port)
}

struct LoopbackPinningNetwork {
    server: Arc<SegmentFileServer<SimStorageIo>>,
    peer_addr: SocketAddr,
    refreshed_after_evict: AtomicBool,
    fetch_attempts: AtomicUsize,
}

impl LoopbackPinningNetwork {
    fn new(server: Arc<SegmentFileServer<SimStorageIo>>, peer_addr: SocketAddr) -> Self {
        Self {
            server,
            peer_addr,
            refreshed_after_evict: AtomicBool::new(false),
            fetch_attempts: AtomicUsize::new(0),
        }
    }
}

impl QuorixNetwork for LoopbackPinningNetwork {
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
        frame: TransportFrame,
    ) -> BoxFuture<'_, QuorixResult<TransportFrame>> {
        Box::pin(async move { self.server.handle_control(self.peer_addr, frame).await })
    }

    fn send_bulk_wal(
        &self,
        _peer: NodeId,
        batch: BulkWalBatch,
    ) -> BoxFuture<'_, QuorixResult<TransportFrame>> {
        Box::pin(async move { self.server.handle_bulk_wal(self.peer_addr, 1, batch).await })
    }

    fn open_search_stream(
        &self,
        _peer: NodeId,
        req: TransportSearchRequest,
    ) -> BoxFuture<'_, QuorixResult<SearchStreamReceiver>> {
        Box::pin(async move {
            let hits = self
                .server
                .handle_search_stream(self.peer_addr, req)
                .await?;
            let (tx, rx) = tokio::sync::mpsc::channel(hits.len().max(1));
            for h in hits {
                let _ = tx.send(Ok(h)).await;
            }
            Ok(rx)
        })
    }

    fn fetch_segment_chunks(
        &self,
        _peer: NodeId,
        req: SegmentFetchRequest,
    ) -> BoxFuture<'_, QuorixResult<SegmentChunkStream>> {
        let server = Arc::clone(&self.server);
        let peer_addr = self.peer_addr;
        self.fetch_attempts.fetch_add(1, Ordering::SeqCst);
        Box::pin(async move {
            let chunks = server.handle_segment_fetch(peer_addr, req, 1).await?;
            let (tx, rx) = tokio::sync::mpsc::channel(chunks.len().max(1));
            for chunk in chunks {
                let _ = tx.send(Ok(chunk)).await;
            }
            Ok(rx)
        })
    }
}

#[tokio::test]
async fn concurrent_merges_and_chunk_renewals_preserve_active_lease_until_release() {
    let primary_io = Arc::new(SimStorageIo::new());
    let pool = Arc::new(AlignedBufPool::new());
    let primary_dir = PathBuf::from("/primary/shard0");
    primary_io.create_dir_all(&primary_dir).unwrap();

    // Multi-chunk gen 1 files (~3.2 chunks each at 64 KiB)
    let qseg_g1 = deterministic_bytes(0x11, SEGMENT_CHUNK_BYTES * 3 + 4096);
    let qvec_g1 = deterministic_bytes(0x22, SEGMENT_CHUNK_BYTES * 3 + 1024);
    let g1_qseg_name = "seg_g1.qseg".to_owned();
    let g1_qvec_name = "seg_g1.qvec".to_owned();
    write_bytes(
        &primary_io,
        &pool,
        &primary_dir.join(&g1_qseg_name),
        &qseg_g1,
    )
    .await
    .unwrap();
    write_bytes(
        &primary_io,
        &pool,
        &primary_dir.join(&g1_qvec_name),
        &qvec_g1,
    )
    .await
    .unwrap();

    let stall_timeout_ms = 1_000u64;
    let lease_mgr = Arc::new(SegmentPinningLeaseManager::new(
        stall_timeout_ms,
        DiskWatermarkConfig::default(),
    ));
    let publisher = Arc::new(
        PrimaryCheckpointPublisher::new(
            Arc::clone(&primary_io),
            Arc::clone(&pool),
            primary_dir.clone(),
            "orders",
            0,
            1,
        )
        .with_lease_manager(Arc::clone(&lease_mgr)),
    );

    let cp_g1 = publisher
        .publish_checkpoint(&[g1_qseg_name.clone(), g1_qvec_name.clone()], 10, 10, 1)
        .await
        .unwrap();
    let expected_qseg_xxh3 = xxh3_128(&qseg_g1);
    let expected_qvec_xxh3 = xxh3_128(&qvec_g1);

    let lease_id = lease_mgr
        .acquire_lease(
            NodeId::new("replica-1").unwrap(),
            cp_g1.segment_gen,
            vec![g1_qseg_name.clone(), g1_qvec_name.clone()],
            0,
        )
        .unwrap();

    // Simulate aggressive merges gen 1 -> gen 2 -> gen 3 -> gen 4 while replica streams
    // gen 1 slowly across > 10x stall_timeout_ms, renewing on every 64 KiB chunk.
    let mut now_ms = 0u64;
    let mut transferred_qseg = Vec::new();
    let mut transferred_qvec = Vec::new();
    let mut prev_files = vec![g1_qseg_name.clone(), g1_qvec_name.clone()];

    for merge_gen in 2..=4u64 {
        let new_qseg = format!("seg_g{merge_gen}.qseg");
        write_bytes(
            &primary_io,
            &pool,
            &primary_dir.join(&new_qseg),
            &deterministic_bytes(merge_gen as u8, 8192),
        )
        .await
        .unwrap();
        let _ = publisher
            .publish_checkpoint(
                std::slice::from_ref(&new_qseg),
                merge_gen * 10,
                merge_gen * 10,
                1,
            )
            .await
            .unwrap();
        lease_mgr.mark_obsolete_files(prev_files.clone());
        prev_files = vec![new_qseg];

        // Replica makes chunk progress before stall_timeout_ms elapses.
        for _ in 0..5 {
            now_ms += 800; // accumulates well past 10x stall_timeout_ms by loop end (12_000ms)
            lease_mgr
                .record_chunk_progress(lease_id, SEGMENT_CHUNK_BYTES as u64, now_ms)
                .unwrap();

            // Under Low watermark, healthy renewing lease MUST survive.
            let evicted = lease_mgr.evaluate_watermarks_and_reclaim(0.50, now_ms);
            assert!(evicted.is_empty(), "active renewing lease must not expire");

            let report = lease_mgr
                .reclaim_unpinned_files(&*primary_io, &primary_dir)
                .await
                .unwrap();
            assert!(
                !report.reclaimed_files.contains(&g1_qseg_name)
                    && !report.reclaimed_files.contains(&g1_qvec_name),
                "gen 1 files must never be deleted while pinned"
            );
            assert!(report.still_pinned.contains(&g1_qseg_name));
            assert!(report.still_pinned.contains(&g1_qvec_name));
        }
    }

    assert!(
        now_ms > stall_timeout_ms * 10,
        "elapsed time {now_ms}ms should exceed 10x stall_timeout_ms ({})",
        stall_timeout_ms * 10
    );
    assert_eq!(
        lease_mgr.get_lease(lease_id).unwrap().state,
        LeaseState::Active
    );

    // Complete reading gen 1 files via publisher chunk server with lease renewal.
    let qseg_chunks = publisher
        .serve_segment_fetch_with_lease(
            &SegmentFetchRequest {
                index: "orders".to_owned(),
                shard_id: 0,
                segment_id: "seg_g1".to_owned(),
                file_name: g1_qseg_name.clone(),
                offset: 0,
                length: 0,
            },
            lease_id,
        )
        .await
        .unwrap();
    for c in qseg_chunks {
        transferred_qseg.extend_from_slice(&c.payload);
    }

    let qvec_chunks = publisher
        .serve_segment_fetch_with_lease(
            &SegmentFetchRequest {
                index: "orders".to_owned(),
                shard_id: 0,
                segment_id: "seg_g1".to_owned(),
                file_name: g1_qvec_name.clone(),
                offset: 0,
                length: 0,
            },
            lease_id,
        )
        .await
        .unwrap();
    for c in qvec_chunks {
        transferred_qvec.extend_from_slice(&c.payload);
    }

    assert_eq!(xxh3_128(&transferred_qseg), expected_qseg_xxh3);
    assert_eq!(xxh3_128(&transferred_qvec), expected_qvec_xxh3);

    // Release lease -> gen 1 files are reclaimed immediately.
    lease_mgr.release_lease(lease_id);
    let reclaim = lease_mgr
        .reclaim_unpinned_files(&*primary_io, &primary_dir)
        .await
        .unwrap();
    assert!(reclaim.reclaimed_files.contains(&g1_qseg_name));
    assert!(reclaim.reclaimed_files.contains(&g1_qvec_name));
    // Only the newly unpinned gen 1 files remain to reclaim here; gen 2 and gen 3 were
    // already reclaimed during earlier merge cycles while gen 1 stayed pinned.
    assert_eq!(
        reclaim.reclaimed_bytes,
        (qseg_g1.len() + qvec_g1.len()) as u64
    );
    assert!(
        primary_io
            .open_buffered(&primary_dir.join(&g1_qseg_name), OpenFlags::read_only())
            .await
            .is_err(),
        "gen 1 qseg should be deleted after lease release"
    );

    let stats = lease_mgr.stats();
    assert_eq!(
        stats.reclaimed_bytes,
        (qseg_g1.len() + qvec_g1.len() + 8192 * 2) as u64
    );
    assert_eq!(stats.active_leases, 0);
    assert_eq!(stats.pinned_files, 0);
    assert!(stats.chunk_renewals >= 20);
    assert_eq!(stats.watermark_evictions, 0);
    assert_eq!(stats.stall_evictions, 0);
}

#[tokio::test]
async fn stalled_replica_evicted_under_high_watermark_and_recovers_to_latest_checkpoint() {
    let primary_io = Arc::new(SimStorageIo::new());
    let replica_io = Arc::new(SimStorageIo::new());
    let pool = Arc::new(AlignedBufPool::new());
    let primary_dir = PathBuf::from("/primary/shard0");
    let replica_dir = PathBuf::from("/replica/shard0");
    primary_io.create_dir_all(&primary_dir).unwrap();
    replica_io.create_dir_all(&replica_dir).unwrap();

    // Primary publishes gen 1
    let g1_name = "seg_g1.qseg".to_owned();
    let g1_data = deterministic_bytes(0x33, SEGMENT_CHUNK_BYTES * 2 + 512);
    write_bytes(&primary_io, &pool, &primary_dir.join(&g1_name), &g1_data)
        .await
        .unwrap();

    let lease_mgr = Arc::new(SegmentPinningLeaseManager::new(
        5_000,
        DiskWatermarkConfig::default(),
    ));
    let publisher = Arc::new(
        PrimaryCheckpointPublisher::new(
            Arc::clone(&primary_io),
            Arc::clone(&pool),
            primary_dir.clone(),
            "logs",
            0,
            1,
        )
        .with_lease_manager(Arc::clone(&lease_mgr)),
    );
    let cp_g1 = publisher
        .publish_checkpoint(std::slice::from_ref(&g1_name), 10, 10, 1)
        .await
        .unwrap();

    let server = Arc::new(SegmentFileServer::with_lease_manager(Arc::clone(
        &lease_mgr,
    )));
    server.register(Arc::clone(&publisher));

    let peer_addr = replica_addr(9001);
    let lease_id = lease_mgr
        .acquire_lease(
            NodeId::new("replica-stalled").unwrap(),
            cp_g1.segment_gen,
            vec![g1_name.clone()],
            1_000,
        )
        .unwrap();
    server.bind_peer_lease("logs", 0, peer_addr, lease_id);

    // Primary merges gen 1 -> gen 2 and marks gen 1 obsolete
    let g2_name = "seg_g2.qseg".to_owned();
    let g2_data = deterministic_bytes(0x44, SEGMENT_CHUNK_BYTES + 256);
    write_bytes(&primary_io, &pool, &primary_dir.join(&g2_name), &g2_data)
        .await
        .unwrap();
    let cp_g2 = publisher
        .publish_checkpoint(std::slice::from_ref(&g2_name), 20, 20, 1)
        .await
        .unwrap();
    lease_mgr.mark_obsolete_files(vec![g1_name.clone()]);

    // While stalled at Low watermark (0.80) and before timeout, file stays pinned.
    assert!(
        lease_mgr
            .evaluate_watermarks_and_reclaim(0.80, 2_000)
            .is_empty()
    );
    assert!(lease_mgr.is_file_pinned(&g1_name));

    // Disk usage crosses High watermark (0.91) while replica is stalled (t = 10_000).
    assert_eq!(lease_mgr.watermark_state(0.91), DiskWatermarkState::High);
    let evicted = lease_mgr.evaluate_watermarks_and_reclaim(0.91, 10_000);
    assert_eq!(evicted, vec![lease_id]);
    assert_eq!(
        lease_mgr.get_lease(lease_id).unwrap().state,
        LeaseState::EvictedWatermark
    );
    assert!(lease_mgr.stats().watermark_evictions >= 1);

    // Primary reclaims obsolete gen 1 disk space cleanly.
    let report = lease_mgr
        .reclaim_unpinned_files(&*primary_io, &primary_dir)
        .await
        .unwrap();
    assert_eq!(report.reclaimed_files, vec![g1_name.clone()]);
    assert_eq!(report.reclaimed_bytes, g1_data.len() as u64);
    assert!(
        primary_io
            .open_buffered(&primary_dir.join(&g1_name), OpenFlags::read_only())
            .await
            .is_err()
    );

    // Replica tries to continue fetching gen 1 with evicted lease -> gets LeaseEvicted error.
    let evicted_err = server
        .handle_segment_fetch(
            peer_addr,
            SegmentFetchRequest {
                index: "logs".to_owned(),
                shard_id: 0,
                segment_id: "seg_g1".to_owned(),
                file_name: g1_name.clone(),
                offset: 0,
                length: 0,
            },
            1,
        )
        .await
        .unwrap_err();
    assert!(
        is_lease_evicted_error(&evicted_err),
        "expected LeaseEvicted error, got: {evicted_err:?}"
    );

    // Replica reconnects via ReplicaPullCoordinator::pull_and_apply_with_refresh,
    // receives LeaseEvicted on gen 1, refreshes to gen 2 with a fresh lease, and converges cleanly.
    let net = Arc::new(LoopbackPinningNetwork::new(Arc::clone(&server), peer_addr));
    let barrier = MappingVersionBarrier::new();
    barrier.record_version("logs", 1);
    let coordinator = ReplicaPullCoordinator::new(
        Arc::clone(&replica_io),
        Arc::clone(&pool),
        replica_dir.clone(),
        "logs",
        0,
        [1u8; 16],
        NodeId::new("primary-1").unwrap(),
        net.clone(),
        barrier,
        ReplicaPullConfig {
            mapping_barrier_timeout: Duration::from_secs(30),
            max_retries: 3,
            max_chunk_bytes: SEGMENT_CHUNK_BYTES,
            prune_obsolete_files: true,
        },
    );

    let outcome = coordinator
        .pull_and_apply_with_refresh(&cp_g1, || {
            let lm = Arc::clone(&lease_mgr);
            let srv = Arc::clone(&server);
            let cp = cp_g2.clone();
            let g2 = g2_name.clone();
            let net_flag = Arc::clone(&net);
            async move {
                net_flag.refreshed_after_evict.store(true, Ordering::SeqCst);
                let new_lease = lm
                    .acquire_lease(
                        NodeId::new("replica-stalled").unwrap(),
                        cp.segment_gen,
                        vec![g2],
                        10_500,
                    )
                    .unwrap();
                srv.bind_peer_lease("logs", 0, peer_addr, new_lease);
                Ok(cp)
            }
        })
        .await
        .unwrap();

    assert!(net.refreshed_after_evict.load(Ordering::SeqCst));
    match outcome {
        ReplicaPullOutcome::Applied {
            segment_gen,
            fetched_files,
            bytes_fetched,
            ..
        } => {
            assert_eq!(segment_gen, cp_g2.segment_gen);
            assert_eq!(fetched_files, vec![g2_name]);
            assert_eq!(bytes_fetched, g2_data.len() as u64);
        }
        other => panic!("expected Applied outcome, got {other:?}"),
    }

    // Flood watermark (0.96) immediately evicts even an active non-stalled lease.
    assert_eq!(lease_mgr.watermark_state(0.96), DiskWatermarkState::Flood);
    let flood_evicted = lease_mgr.evaluate_watermarks_and_reclaim(0.96, 10_600);
    assert_eq!(flood_evicted.len(), 1);
    assert_eq!(lease_mgr.stats().active_leases, 0);
}

#[tokio::test]
async fn multi_replica_shared_pinning_unlocks_deletion_only_when_last_lease_releases() {
    let primary_io = Arc::new(SimStorageIo::new());
    let pool = Arc::new(AlignedBufPool::new());
    let primary_dir = PathBuf::from("/primary/shard0");
    primary_io.create_dir_all(&primary_dir).unwrap();

    let shared_name = "shared_g1.qseg".to_owned();
    let payload = deterministic_bytes(0x55, 16_384);
    write_bytes(
        &primary_io,
        &pool,
        &primary_dir.join(&shared_name),
        &payload,
    )
    .await
    .unwrap();

    let lease_mgr = SegmentPinningLeaseManager::default();
    let l1 = lease_mgr
        .acquire_lease(
            NodeId::new("replica-a").unwrap(),
            1,
            vec![shared_name.clone()],
            0,
        )
        .unwrap();
    let l2 = lease_mgr
        .acquire_lease(
            NodeId::new("replica-b").unwrap(),
            1,
            vec![shared_name.clone()],
            0,
        )
        .unwrap();
    assert_eq!(lease_mgr.pin_refcount(&shared_name), 2);

    lease_mgr.mark_obsolete_files(vec![shared_name.clone()]);
    let r0 = lease_mgr
        .reclaim_unpinned_files(&*primary_io, &primary_dir)
        .await
        .unwrap();
    assert!(r0.reclaimed_files.is_empty());
    assert_eq!(r0.still_pinned, vec![shared_name.clone()]);

    // Releasing replica A keeps the file pinned for replica B.
    lease_mgr.release_lease(l1);
    assert_eq!(lease_mgr.pin_refcount(&shared_name), 1);
    let r1 = lease_mgr
        .reclaim_unpinned_files(&*primary_io, &primary_dir)
        .await
        .unwrap();
    assert!(r1.reclaimed_files.is_empty());
    assert_eq!(r1.still_pinned, vec![shared_name.clone()]);

    // Releasing replica B unlocks deletion immediately.
    lease_mgr.release_lease(l2);
    assert_eq!(lease_mgr.pin_refcount(&shared_name), 0);
    let r2 = lease_mgr
        .reclaim_unpinned_files(&*primary_io, &primary_dir)
        .await
        .unwrap();
    assert_eq!(r2.reclaimed_files, vec![shared_name.clone()]);
    assert_eq!(r2.reclaimed_bytes, payload.len() as u64);
    assert_eq!(lease_mgr.stats().deferred_deletions_pending, 0);
    assert_eq!(lease_mgr.stats().reclaimed_files, 1);
    assert_eq!(lease_mgr.stats().reclaimed_bytes, payload.len() as u64);
}
