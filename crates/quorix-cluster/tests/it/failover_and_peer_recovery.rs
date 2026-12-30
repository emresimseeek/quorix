//! Integration tests:
//! - Primary failover state machine, deterministic in-sync selection, stale-term fencing, and
//!   zero-data-loss WAL replay promotion
//! - Lagging/new replica peer recovery with stale-term segment discard, pinning lease lifecycle,
//!   missing `.qseg` fetch, tail WAL replay, and `Initializing -> Started` promotion
//! - Corrupted local `.qseg` detection, quarantine, and clean full peer recovery

#![deny(unsafe_code)]

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use quorix_cluster::{
    BulkWalOpInput, DiskWatermarkConfig, FailoverMetadataHook, PeerRecoveryCoordinator,
    PeerRecoveryParams, PeerRecoveryStage, PrimaryCheckpointPublisher, PrimaryFailoverCoordinator,
    PrimaryWriteConfig, PrimaryWriteCoordinator, ReplicaCandidate, ReplicaPullConfig,
    ReplicaPullCoordinator, ReplicaWalReceiver, ReplicaWalReceiverConfig, SegmentFileServer,
    SegmentPinningLeaseManager, ShardAllocationState, ShardIntegrityVerifier,
    StandaloneFailoverMetadataHook, WaitForActiveShards, compute_segment_file_spec,
    fence_stale_term, promote_replica_to_primary,
};
use quorix_common::{BoxFuture, NodeId, PrimaryTerm, QuorixError, QuorixResult, SeqNo};
use quorix_raft::{MappingVersionBarrier, NodeFailureAction};
use quorix_storage::{
    AlignedBufPool, GroupCommitConfig, OpenFlags, PAGE_SIZE, RandomReadWrite,
    SOURCE_CODEC_RAW_UTF8, SimStorageIo, StorageIo, SyncMode, WalRecord, WalSegmentPool,
    WalSegmentPoolConfig, WalWriter,
};
use quorix_transport::{
    BulkWalBatch, PeerCapabilities, QuicServerHandler, QuorixNetwork, SEGMENT_CHUNK_BYTES,
    SearchStreamReceiver, SegmentChunkStream, SegmentFetchRequest, TransportFrame,
    TransportSearchRequest,
};

const TEST_SEGMENT_SIZE: u64 = 64 * 1024;
const TEST_MAX_FRAME_BYTES: usize = 16 * 1024;

fn node_id(name: &str) -> NodeId {
    NodeId::new(name).expect("valid NodeId")
}

async fn open_sim_wal(
    io: Arc<SimStorageIo>,
    dir: &Path,
    shard_uuid: [u8; 16],
) -> Arc<tokio::sync::Mutex<WalWriter<SimStorageIo>>> {
    io.create_dir_all(dir).expect("create wal dir");
    let buf_pool = AlignedBufPool::new();
    let pool_cfg = WalSegmentPoolConfig {
        segment_size: TEST_SEGMENT_SIZE,
        max_recycled_segments: 2,
    };
    let pool =
        Arc::new(WalSegmentPool::new(io, buf_pool, dir.to_path_buf(), pool_cfg).expect("wal pool"));
    let gc_cfg = GroupCommitConfig::new(shard_uuid)
        .with_segment_size(TEST_SEGMENT_SIZE)
        .with_max_frame_bytes(TEST_MAX_FRAME_BYTES);
    let writer = WalWriter::open(pool, gc_cfg).await.expect("open WalWriter");
    Arc::new(tokio::sync::Mutex::new(writer))
}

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
        assert!(wrote > 0);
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
        assert!(got > 0);
        out[offset..offset + got].copy_from_slice(&buf.as_slice()[..got]);
        offset += got;
    }
    out
}

fn deterministic_bytes(seed: u8, len: usize) -> Vec<u8> {
    (0..len)
        .map(|i| seed.wrapping_add((i.wrapping_mul(31) ^ (i >> 4)) as u8))
        .collect()
}

/// Loopback `QuorixNetwork` routing `send_bulk_wal` to registered `ReplicaWalReceiver`s and
/// `fetch_segment_chunks` to an optional `SegmentFileServer`.
struct LoopbackClusterNetwork {
    receivers: Mutex<BTreeMap<NodeId, Arc<ReplicaWalReceiver<SimStorageIo>>>>,
    segment_server: Option<Arc<SegmentFileServer<SimStorageIo>>>,
}

impl LoopbackClusterNetwork {
    fn new(segment_server: Option<Arc<SegmentFileServer<SimStorageIo>>>) -> Self {
        Self {
            receivers: Mutex::new(BTreeMap::new()),
            segment_server,
        }
    }

    fn register_receiver(&self, node: NodeId, receiver: Arc<ReplicaWalReceiver<SimStorageIo>>) {
        self.receivers
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(node, receiver);
    }
}

impl QuorixNetwork for LoopbackClusterNetwork {
    fn peer_capabilities(&self, peer: NodeId) -> BoxFuture<'_, QuorixResult<PeerCapabilities>> {
        Box::pin(async move {
            Ok(PeerCapabilities {
                node_id: peer,
                cluster_name: "quorix-test".to_owned(),
                version: "0.1.0".to_owned(),
                capabilities: vec!["wal-repl".to_owned(), "segment-repl".to_owned()],
                min_wire_version: 1,
                max_wire_version: 2,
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
                reason: "control RPC unused in failover test".to_owned(),
            })
        })
    }

    fn send_bulk_wal(
        &self,
        peer: NodeId,
        batch: BulkWalBatch,
    ) -> BoxFuture<'_, QuorixResult<TransportFrame>> {
        let receiver = self
            .receivers
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&peer)
            .cloned();
        Box::pin(async move {
            let rx = receiver.ok_or_else(|| QuorixError::ServiceUnavailable {
                reason: format!("replica '{peer}' unreachable"),
            })?;
            rx.receive_bulk_wal(0, batch).await
        })
    }

    fn open_search_stream(
        &self,
        _peer: NodeId,
        _request: TransportSearchRequest,
    ) -> BoxFuture<'_, QuorixResult<SearchStreamReceiver>> {
        Box::pin(async move {
            Err(QuorixError::ServiceUnavailable {
                reason: "search not used in failover test".to_owned(),
            })
        })
    }

    fn fetch_segment_chunks(
        &self,
        _peer: NodeId,
        request: SegmentFetchRequest,
    ) -> BoxFuture<'_, QuorixResult<SegmentChunkStream>> {
        let server = self.segment_server.clone();
        Box::pin(async move {
            let srv = server.ok_or_else(|| QuorixError::ServiceUnavailable {
                reason: "segment server not configured".to_owned(),
            })?;
            let peer_addr = "127.0.0.1:9300".parse().expect("socket addr");
            let chunks = srv.handle_segment_fetch(peer_addr, request, 0).await?;
            let (tx, rx) = tokio::sync::mpsc::channel(chunks.len().max(1));
            for chunk in chunks {
                let _ = tx.send(Ok(chunk)).await;
            }
            Ok(rx)
        })
    }
}

#[tokio::test]
async fn primary_failover_promotes_highest_in_sync_replica_with_zero_data_loss() {
    let io = Arc::new(SimStorageIo::new());
    let buf_pool = AlignedBufPool::new();
    let shard_uuid = [0x11; 16];
    let index = "logs-failover";
    let shard_id = 0u32;

    let n1 = node_id("n1");
    let n2 = node_id("n2");
    let n3 = node_id("n3");
    let n4 = node_id("n4"); // non-in-sync bystander with higher seq_no

    let wal_n1 = open_sim_wal(Arc::clone(&io), Path::new("/n1/wal"), shard_uuid).await;
    let wal_n2 = open_sim_wal(Arc::clone(&io), Path::new("/n2/wal"), shard_uuid).await;
    let wal_n3 = open_sim_wal(Arc::clone(&io), Path::new("/n3/wal"), shard_uuid).await;

    let barrier = MappingVersionBarrier::new();
    let rx_n2 = Arc::new(
        ReplicaWalReceiver::new(
            ReplicaWalReceiverConfig::new(index, shard_id),
            Arc::clone(&wal_n2),
            barrier.clone(),
            None,
        )
        .expect("rx_n2"),
    );
    let rx_n3 = Arc::new(
        ReplicaWalReceiver::new(
            ReplicaWalReceiverConfig::new(index, shard_id),
            Arc::clone(&wal_n3),
            barrier.clone(),
            None,
        )
        .expect("rx_n3"),
    );

    let net = Arc::new(LoopbackClusterNetwork::new(None));
    net.register_receiver(n2.clone(), Arc::clone(&rx_n2));
    net.register_receiver(n3.clone(), Arc::clone(&rx_n3));

    let mut primary_cfg = PrimaryWriteConfig::new(index, shard_id);
    primary_cfg.primary_term = 1;
    primary_cfg.number_of_replicas = 2;
    primary_cfg.wait_for_active_shards = WaitForActiveShards::All;

    let primary = PrimaryWriteCoordinator::new(
        primary_cfg.clone(),
        Arc::clone(&wal_n1),
        Arc::clone(&net) as Arc<dyn QuorixNetwork>,
        [n2.clone(), n3.clone()],
    );

    // 1. Ingest 5 acknowledged writes across primary n1 + replicas n2 and n3 (seq_no 0..=4).
    let ops: Vec<BulkWalOpInput> = (0..5)
        .map(|i| BulkWalOpInput::index(format!("doc-{i}"), format!(r#"{{"i":{i}}}"#).into_bytes()))
        .collect();
    let ack = primary.write_batch(ops).await.expect("initial bulk batch");
    assert_eq!(ack.primary_term, 1);
    assert_eq!(ack.seq_no, 4);

    // Advance replica n3 slightly ahead with seq_no 5 (mid-bulk write that reached n3 before n1 died).
    {
        let mut w3 = wal_n3.lock().await;
        w3.append_records(
            1,
            &[WalRecord {
                op_type: quorix_storage::WalOpType::Index,
                seq_no: SeqNo::new(5).expect("seq 5"),
                primary_term: PrimaryTerm::new(1),
                version: 1,
                routing: None,
                id: "doc-5".to_owned(),
                source_codec: SOURCE_CODEC_RAW_UTF8,
                source: br#"{"i":5}"#.to_vec().into(),
            }],
        )
        .await
        .expect("append seq 5 on n3");
    }

    // Also inject a divergent future-term record (term 99) on n3 that must be skipped during replay.
    {
        let mut w3 = wal_n3.lock().await;
        w3.append_records(
            99,
            &[WalRecord {
                op_type: quorix_storage::WalOpType::Index,
                seq_no: SeqNo::new(999).expect("seq 999"),
                primary_term: PrimaryTerm::new(99),
                version: 1,
                routing: None,
                id: "divergent-op".to_owned(),
                source_codec: SOURCE_CODEC_RAW_UTF8,
                source: br#"{"bad":true}"#.to_vec().into(),
            }],
        )
        .await
        .expect("append divergent op on n3");
    }

    // 2. Kill primary n1 -> trigger failover via NodeFailureAction.
    let hook = Arc::new(StandaloneFailoverMetadataHook::new());
    let failover = PrimaryFailoverCoordinator::new(
        index,
        shard_id,
        Arc::clone(&hook) as Arc<dyn FailoverMetadataHook>,
    );

    let candidates = vec![
        ReplicaCandidate {
            node_id: n2.clone(),
            allocation_id: "alloc-n2".to_owned(),
            in_sync: true,
            primary_term: 1,
            max_seq_no: 4,
            local_checkpoint: 4,
        },
        ReplicaCandidate {
            node_id: n3.clone(),
            allocation_id: "alloc-n3".to_owned(),
            in_sync: true,
            primary_term: 1,
            max_seq_no: 5,
            local_checkpoint: 5,
        },
        ReplicaCandidate {
            node_id: n4.clone(),
            allocation_id: "alloc-n4".to_owned(),
            in_sync: false,
            primary_term: 5,
            max_seq_no: 500,
            local_checkpoint: 500,
        },
    ];

    // Verify no-in-sync failover fails with UnavailableShards.
    let empty_err = failover
        .trigger_failover(&n1, 1, &candidates[2..])
        .await
        .expect_err("must reject when no in-sync replica exists");
    assert!(matches!(empty_err, QuorixError::UnavailableShards { .. }));

    let action = NodeFailureAction::TriggerPrimaryFailover { failed_node_id: 1 };
    let decision = failover
        .handle_node_failure_action(&action, &n1, 1, 1, &candidates)
        .await
        .expect("failover ok")
        .expect("decision emitted");

    assert_eq!(decision.old_primary, n1);
    assert_eq!(decision.new_primary, n3);
    assert_eq!(decision.old_term, 1);
    assert_eq!(decision.new_term, 2);
    assert_eq!(decision.expected_min_seq_no, 5);
    assert_eq!(hook.last_decision(index, shard_id), Some(decision.clone()));

    // 3. Promote n3 and replay local WAL above flushed_checkpoint = -1.
    let mut replayed_ids = Vec::new();
    let (new_primary, report) = promote_replica_to_primary(
        quorix_cluster::PromoteReplicaParams {
            index_name: index.to_owned(),
            shard_id,
            shard_uuid,
            decision: &decision,
            flushed_checkpoint: -1,
            min_wal_gen: 0,
            wal_dir: Path::new("/n3/wal"),
            io: Arc::clone(&io),
            buf_pool,
            wal: Arc::clone(&wal_n3),
            network: Arc::clone(&net) as Arc<dyn QuorixNetwork>,
            write_config: primary_cfg,
            in_sync_replicas: vec![n2.clone(), n3.clone()],
        },
        |rec| {
            replayed_ids.push((rec.seq_no.as_i64(), rec.id.clone()));
            Ok(())
        },
    )
    .await
    .expect("promote n3");

    assert_eq!(report.new_term, 2);
    assert_eq!(report.fenced_old_term, 1);
    assert_eq!(report.replayed_ops, 6);
    assert_eq!(report.start_seq_no, 0);
    assert_eq!(report.end_seq_no, 5);
    assert_eq!(report.local_checkpoint, 5);
    assert_eq!(report.global_checkpoint, 5);
    assert_eq!(
        replayed_ids,
        (0..=5)
            .map(|i| (i as i64, format!("doc-{i}")))
            .collect::<Vec<_>>()
    );

    // 4. Verify stale old-term messages are fenced with VersionConflict.
    let fence_err = new_primary
        .check_term_fence(1)
        .expect_err("old term must be fenced");
    assert!(matches!(fence_err, QuorixError::VersionConflict { .. }));
    assert!(matches!(
        fence_stale_term(index, shard_id, 1, new_primary.primary_term()),
        Err(QuorixError::VersionConflict { .. })
    ));

    // 5. Subsequent writes seamlessly succeed on the new primary at term 2 starting at seq_no 6.
    let next_ack = new_primary
        .write_batch_with_wait(
            vec![BulkWalOpInput::index(
                "doc-6".to_owned(),
                br#"{"i":6}"#.to_vec(),
            )],
            WaitForActiveShards::Count(2),
        )
        .await
        .expect("write on promoted primary");
    assert_eq!(next_ack.primary_term, 2);
    assert_eq!(next_ack.seq_no, 6);
}

#[tokio::test]
async fn lagging_replica_peer_recovery_discards_stale_pulls_under_lease_and_replays_tail_wal() {
    let io = Arc::new(SimStorageIo::new());
    let buf_pool = AlignedBufPool::new();
    let shard_uuid = [0x22; 16];
    let index = "logs-peer-recovery";
    let shard_id = 0u32;

    let primary_node = node_id("n1");
    let replica_node = node_id("n2");
    let primary_dir = PathBuf::from("/primary/shard0");
    let replica_dir = PathBuf::from("/replica/shard0");
    let primary_wal_dir = PathBuf::from("/primary/wal");

    io.create_dir_all(&primary_dir).expect("primary dir");
    io.create_dir_all(&replica_dir).expect("replica dir");

    // Primary has segment seg_0001.qseg representing checkpoint seq_no 2.
    let qseg_bytes = deterministic_bytes(0x42, 4096 + 512);
    write_bytes(
        io.as_ref(),
        &buf_pool,
        &primary_dir.join("seg_0001.qseg"),
        &qseg_bytes,
    )
    .await
    .expect("write primary qseg");

    let publisher = Arc::new(PrimaryCheckpointPublisher::new(
        Arc::clone(&io),
        Arc::clone(&buf_pool),
        primary_dir.clone(),
        index,
        shard_id,
        2,
    ));
    let checkpoint = publisher
        .publish_checkpoint(&["seg_0001.qseg".to_owned()], 2, 2, 0)
        .await
        .expect("publish checkpoint");

    // Primary also has tail WAL ops seq_no 3 and 4 above checkpoint seq_no 2.
    let wal_primary = open_sim_wal(Arc::clone(&io), &primary_wal_dir, shard_uuid).await;
    {
        let mut w = wal_primary.lock().await;
        w.append_records(
            2,
            &[
                WalRecord {
                    op_type: quorix_storage::WalOpType::Index,
                    seq_no: SeqNo::new(3).expect("seq 3"),
                    primary_term: PrimaryTerm::new(2),
                    version: 1,
                    routing: None,
                    id: "tail-3".to_owned(),
                    source_codec: SOURCE_CODEC_RAW_UTF8,
                    source: br#"{"tail":3}"#.to_vec().into(),
                },
                WalRecord {
                    op_type: quorix_storage::WalOpType::Index,
                    seq_no: SeqNo::new(4).expect("seq 4"),
                    primary_term: PrimaryTerm::new(2),
                    version: 1,
                    routing: None,
                    id: "tail-4".to_owned(),
                    source_codec: SOURCE_CODEC_RAW_UTF8,
                    source: br#"{"tail":4}"#.to_vec().into(),
                },
            ],
        )
        .await
        .expect("append tail wal");
    }

    // Replica has a stale-term file from term 1.
    let stale_path = replica_dir.join("stale_term1.qseg");
    write_bytes(io.as_ref(), &buf_pool, &stale_path, b"stale-term-bytes")
        .await
        .expect("write stale file");

    let lease_mgr = Arc::new(SegmentPinningLeaseManager::new(
        30_000,
        DiskWatermarkConfig::default(),
    ));
    let seg_server = Arc::new(SegmentFileServer::new());
    seg_server.register(Arc::clone(&publisher));
    let net = Arc::new(LoopbackClusterNetwork::new(Some(seg_server)));
    let barrier = MappingVersionBarrier::new();
    let pull = Arc::new(ReplicaPullCoordinator::new(
        Arc::clone(&io),
        Arc::clone(&buf_pool),
        replica_dir.clone(),
        index,
        shard_id,
        shard_uuid,
        primary_node,
        Arc::clone(&net) as Arc<dyn QuorixNetwork>,
        barrier,
        ReplicaPullConfig::default(),
    ));

    let recovery = PeerRecoveryCoordinator::new(
        Arc::clone(&io),
        Arc::clone(&buf_pool),
        replica_dir.clone(),
        ShardIntegrityVerifier::new(),
        Arc::clone(&lease_mgr),
        pull,
    );

    let mut replayed = Vec::new();
    let mut joined_in_sync = Vec::new();
    let report = recovery
        .recover(
            PeerRecoveryParams {
                replica_node_id: replica_node.clone(),
                shard_uuid,
                local_term: 1,
                stale_term_files: vec!["stale_term1.qseg".to_owned()],
                primary_checkpoint: checkpoint,
                primary_max_seq_no: 4,
                tail_wal_dir: Some(&primary_wal_dir),
                min_wal_gen: 0,
            },
            |rec| {
                replayed.push(rec.id.clone());
                Ok(())
            },
            |node, term, seq| {
                joined_in_sync.push((node.clone(), term, seq));
                Ok(())
            },
        )
        .await
        .expect("peer recovery ok");

    assert!(!report.quarantined);
    assert_eq!(report.final_state, ShardAllocationState::Started);
    assert_eq!(report.final_term, 2);
    assert_eq!(report.final_seq_no, 4);
    assert_eq!(report.discarded_stale_files, vec!["stale_term1.qseg"]);
    assert_eq!(report.fetched_files, vec!["seg_0001.qseg"]);
    assert_eq!(report.replayed_wal_ops, 2);
    assert_eq!(replayed, vec!["tail-3", "tail-4"]);
    assert_eq!(joined_in_sync, vec![(replica_node, 2, 4)]);
    assert_eq!(
        report.stage_history,
        vec![
            PeerRecoveryStage::Init,
            PeerRecoveryStage::VerifyLocalIntegrity,
            PeerRecoveryStage::DiscardStaleTermSegments,
            PeerRecoveryStage::FetchSegments,
            PeerRecoveryStage::ReplayTailWal,
            PeerRecoveryStage::FinalizeInSync,
        ]
    );
    // Lease must have been released after pull completed.
    assert_eq!(lease_mgr.stats().active_leases, 0);
    // Stale file must no longer exist on replica disk.
    let entries = io.read_dir(&replica_dir).await.expect("read replica dir");
    assert!(
        !entries
            .iter()
            .any(|p| p.file_name().and_then(|n| n.to_str()) == Some("stale_term1.qseg"))
    );
}

#[tokio::test]
async fn corrupted_local_qseg_is_quarantined_and_rebuilt_via_full_peer_recovery() {
    let io = Arc::new(SimStorageIo::new());
    let buf_pool = AlignedBufPool::new();
    let shard_uuid = [0x33; 16];
    let index = "logs-quarantine";
    let shard_id = 0u32;

    let primary_node = node_id("n1");
    let replica_node = node_id("n2");
    let primary_dir = PathBuf::from("/primary/shard0");
    let replica_dir = PathBuf::from("/replica/shard0");

    io.create_dir_all(&primary_dir).expect("primary dir");
    io.create_dir_all(&replica_dir).expect("replica dir");

    let qseg_bytes = deterministic_bytes(0x77, 8192);
    write_bytes(
        io.as_ref(),
        &buf_pool,
        &primary_dir.join("seg_0001.qseg"),
        &qseg_bytes,
    )
    .await
    .expect("write primary qseg");

    let expected_spec =
        compute_segment_file_spec(io.as_ref(), &buf_pool, &primary_dir, "seg_0001.qseg")
            .await
            .expect("primary spec");

    let publisher = Arc::new(PrimaryCheckpointPublisher::new(
        Arc::clone(&io),
        Arc::clone(&buf_pool),
        primary_dir.clone(),
        index,
        shard_id,
        1,
    ));
    let checkpoint = publisher
        .publish_checkpoint(&["seg_0001.qseg".to_owned()], 10, 10, 0)
        .await
        .expect("publish checkpoint");

    let lease_mgr = Arc::new(SegmentPinningLeaseManager::new(
        30_000,
        DiskWatermarkConfig::default(),
    ));
    let seg_server = Arc::new(SegmentFileServer::new());
    seg_server.register(Arc::clone(&publisher));
    let net = Arc::new(LoopbackClusterNetwork::new(Some(seg_server)));
    let barrier = MappingVersionBarrier::new();

    // First sync brings replica to a healthy committed state.
    let initial_pull = Arc::new(ReplicaPullCoordinator::new(
        Arc::clone(&io),
        Arc::clone(&buf_pool),
        replica_dir.clone(),
        index,
        shard_id,
        shard_uuid,
        primary_node.clone(),
        Arc::clone(&net) as Arc<dyn QuorixNetwork>,
        barrier.clone(),
        ReplicaPullConfig::default(),
    ));
    initial_pull
        .pull_and_apply(&checkpoint)
        .await
        .expect("initial pull");

    // Flip bytes inside replica's local `.qseg` file on disk to simulate silent bitrot.
    let replica_qseg_path = replica_dir.join("seg_0001.qseg");
    let mut corrupted = read_bytes(io.as_ref(), &buf_pool, &replica_qseg_path).await;
    corrupted[128] ^= 0xFF;
    corrupted[129] ^= 0xAA;
    write_bytes(io.as_ref(), &buf_pool, &replica_qseg_path, &corrupted)
        .await
        .expect("write corrupted qseg");

    // Restart: new PeerRecoveryCoordinator verifies local integrity -> quarantines -> full rebuild.
    let restart_pull = Arc::new(ReplicaPullCoordinator::new(
        Arc::clone(&io),
        Arc::clone(&buf_pool),
        replica_dir.clone(),
        index,
        shard_id,
        shard_uuid,
        primary_node,
        Arc::clone(&net) as Arc<dyn QuorixNetwork>,
        barrier,
        ReplicaPullConfig::default(),
    ));
    let recovery = PeerRecoveryCoordinator::new(
        Arc::clone(&io),
        Arc::clone(&buf_pool),
        replica_dir.clone(),
        ShardIntegrityVerifier::new(),
        Arc::clone(&lease_mgr),
        restart_pull,
    );

    let report = recovery
        .recover(
            PeerRecoveryParams {
                replica_node_id: replica_node,
                shard_uuid,
                local_term: 0,
                stale_term_files: Vec::new(),
                primary_checkpoint: checkpoint,
                primary_max_seq_no: 10,
                tail_wal_dir: None,
                min_wal_gen: 0,
            },
            |_rec| Ok(()),
            |_node, _term, _seq| Ok(()),
        )
        .await
        .expect("recovery after quarantine");

    assert!(report.quarantined);
    assert!(
        report
            .stage_history
            .contains(&PeerRecoveryStage::QuarantineCorrupt)
    );
    let qrec = report.quarantine_record.expect("quarantine record");
    assert_eq!(qrec.corrupted_file, "seg_0001.qseg");
    assert_eq!(qrec.expected_hash, Some(expected_spec.file_xxh3_128));
    assert_ne!(qrec.actual_hash, Some(expected_spec.file_xxh3_128));
    assert_eq!(report.fetched_files, vec!["seg_0001.qseg"]);
    assert_eq!(report.final_state, ShardAllocationState::Started);
    assert_eq!(report.final_seq_no, 10);

    // Recovered file on disk must match primary's exact XXH3-128 and bytes.
    let recovered_spec =
        compute_segment_file_spec(io.as_ref(), &buf_pool, &replica_dir, "seg_0001.qseg")
            .await
            .expect("recovered spec");
    assert_eq!(recovered_spec.file_xxh3_128, expected_spec.file_xxh3_128);
    assert_eq!(
        read_bytes(io.as_ref(), &buf_pool, &replica_qseg_path).await,
        qseg_bytes
    );
}

#[tokio::test]
async fn failover_refuses_when_wal_ends_below_expected_min_seq_no() {
    let io = Arc::new(SimStorageIo::new());
    let buf_pool = AlignedBufPool::new();
    let wal_dir = PathBuf::from("/failover-short-wal");
    let shard_uuid = [0xF1; 16];
    let wal = open_sim_wal(Arc::clone(&io), &wal_dir, shard_uuid).await;
    {
        let mut w = wal.lock().await;
        for seq in 11..=12u64 {
            let rec = WalRecord::index(
                SeqNo::new(seq).expect("seq"),
                PrimaryTerm::INITIAL,
                1,
                None,
                format!("d-{seq}"),
                b"{}".to_vec(),
            );
            w.append_records(1, &[rec]).await.expect("append");
        }
    }

    let net = Arc::new(LoopbackClusterNetwork {
        receivers: Mutex::new(BTreeMap::new()),
        segment_server: None,
    });
    let short_decision = quorix_cluster::FailoverDecision {
        old_primary: node_id("n1"),
        new_primary: node_id("n2"),
        allocation_id: "alloc-2".to_owned(),
        old_term: 1,
        new_term: 2,
        expected_min_seq_no: 14,
    };
    let err = match promote_replica_to_primary(
        quorix_cluster::PromoteReplicaParams {
            index_name: "logs".to_owned(),
            shard_id: 0,
            shard_uuid,
            decision: &short_decision,
            flushed_checkpoint: 10,
            min_wal_gen: 1,
            wal_dir: &wal_dir,
            io: Arc::clone(&io),
            buf_pool: Arc::clone(&buf_pool),
            wal: Arc::clone(&wal),
            network: Arc::clone(&net) as Arc<dyn QuorixNetwork>,
            write_config: PrimaryWriteConfig::new("logs", 0),
            in_sync_replicas: Vec::new(),
        },
        |_rec| Ok(()),
    )
    .await
    {
        Ok(_) => panic!("must refuse promotion when WAL ends below expected_min_seq_no"),
        Err(err) => err,
    };
    match err {
        QuorixError::StorageCorruption { reason, .. } => {
            assert!(
                reason.contains("12") && reason.contains("14") && reason.contains("13..=14"),
                "expected missing range in error, got: {reason}"
            );
        }
        other => panic!("expected StorageCorruption, got: {other:?}"),
    }

    // Matching expected_min_seq_no succeeds cleanly.
    let ok_decision = quorix_cluster::FailoverDecision {
        expected_min_seq_no: 12,
        ..short_decision
    };
    let (_coord, report) = promote_replica_to_primary(
        quorix_cluster::PromoteReplicaParams {
            index_name: "logs".to_owned(),
            shard_id: 0,
            shard_uuid,
            decision: &ok_decision,
            flushed_checkpoint: 10,
            min_wal_gen: 1,
            wal_dir: &wal_dir,
            io,
            buf_pool,
            wal,
            network: net,
            write_config: PrimaryWriteConfig::new("logs", 0),
            in_sync_replicas: Vec::new(),
        },
        |_rec| Ok(()),
    )
    .await
    .expect("promotion succeeds when WAL reaches expected_min_seq_no");
    assert_eq!(report.end_seq_no, 12);
    assert_eq!(report.local_checkpoint, 12);
}
