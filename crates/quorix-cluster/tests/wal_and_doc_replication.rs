//! Integration tests:
//! - Quorum durability barrier (parallel local primary WAL fsync + replica WAL fsync)
//! - `wait_for_active_shards = All` fail-fast on unavailable replica
//! - Replica failure eviction (`FailedReplicaAction`) preserving primary durability
//! - `SEGMENT` vs `DOCUMENT` read-after-refresh parity (docs, counts, `_seq_no`/`_primary_term`,
//!   search hits, and `replica_indexing_ops`)
//! - Replica stale `primary_term` rejection and `MappingVersionBarrier` wait

#![deny(unsafe_code)]

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use quorix_cluster::{
    BulkWalOpInput, DwptReplicaApplier, PrimaryCheckpointPublisher, PrimaryWriteConfig,
    PrimaryWriteCoordinator, ReplicaEvictionKind, ReplicaPullConfig, ReplicaPullCoordinator,
    ReplicaPullOutcome, ReplicaWalAck, ReplicaWalReceiver, ReplicaWalReceiverConfig,
    ReplicatedFieldSpec, ReplicationType, SegmentFileServer, ShardCheckpoints, WaitForActiveShards,
};
use quorix_common::{
    BoxFuture, FieldId, NodeId, PrimaryTerm, QuorixClock, QuorixError, QuorixResult, ShardId,
    SimClock, SimRng,
};
use quorix_index::{
    ConcurrencyCheck, DocOpType, DocumentId, DwptDocument, DwptFieldKind, DwptFieldValue,
    DwptFlushSink, DwptPool, DwptPoolConfig, IdPrimaryIndexReader, QsegFlushSink, QsegReader,
    StoredFieldsSectionReader,
};
use quorix_raft::MappingVersionBarrier;
use quorix_storage::{
    AlignedBufPool, GroupCommitConfig, MmapSlice, OpenFlags, PAGE_SIZE, RandomReadWrite,
    SOURCE_CODEC_RAW_UTF8, SimStorageIo, StorageIo, SyncMode, WalSegmentPool, WalSegmentPoolConfig,
    WalWriter,
};
use quorix_transport::{
    BulkWalBatch, PeerCapabilities, QuicServerHandler, QuorixNetwork, SEGMENT_CHUNK_BYTES,
    SearchStreamReceiver, SegmentChunkStream, SegmentFetchRequest, TransportFrame,
    TransportSearchRequest,
};

const TEST_SEGMENT_SIZE: u64 = 64 * 1024;
const TEST_MAX_FRAME_BYTES: usize = 16 * 1024;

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

fn node_id(name: &str) -> NodeId {
    NodeId::new(name).expect("valid NodeId")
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

fn make_sim_dwpt_pool(index_name: &str, shard_id: u32) -> (Arc<DwptPool>, Arc<QsegFlushSink>) {
    let sink = Arc::new(QsegFlushSink::in_memory());
    let clock: Arc<dyn QuorixClock> = Arc::new(SimClock::new(1_700_000_000_000));
    let config = DwptPoolConfig::new(index_name, ShardId::new(shard_id), 256 * 1024)
        .with_flush_threshold_ratio(0.95)
        .with_max_active_dwpts(2)
        .with_doc_lock_stripes(16)
        .with_version_map_shards(8);
    let pool = Arc::new(
        DwptPool::with_clock_and_rng(
            config,
            Arc::clone(&sink) as Arc<dyn DwptFlushSink>,
            clock,
            Box::new(SimRng::from_seed(11)),
            Box::new(SimRng::from_seed(22)),
        )
        .expect("create DwptPool"),
    );
    (pool, sink)
}

/// Test loopback `QuorixNetwork` routing Plane 2 `send_bulk_wal` to a [`ReplicaWalReceiver`]
/// with optional fsync delay, failure injection, and global checkpoint propagation.
struct LoopbackWalNetwork {
    receivers: Mutex<BTreeMap<NodeId, Arc<ReplicaWalReceiver<SimStorageIo>>>>,
    mapping_version: AtomicU64,
    global_checkpoint: Mutex<i64>,
    replica_delay: Mutex<Option<Duration>>,
    replica_fsync_finished: Arc<AtomicBool>,
    fail_peer: Mutex<Option<NodeId>>,
    wal_calls: AtomicUsize,
}

impl LoopbackWalNetwork {
    fn new(replica_fsync_finished: Arc<AtomicBool>) -> Self {
        Self {
            receivers: Mutex::new(BTreeMap::new()),
            mapping_version: AtomicU64::new(0),
            global_checkpoint: Mutex::new(-1),
            replica_delay: Mutex::new(None),
            replica_fsync_finished,
            fail_peer: Mutex::new(None),
            wal_calls: AtomicUsize::new(0),
        }
    }

    fn register(&self, node_id: NodeId, receiver: Arc<ReplicaWalReceiver<SimStorageIo>>) {
        self.receivers
            .lock()
            .expect("lock receivers")
            .insert(node_id, receiver);
    }

    fn set_replica_delay(&self, delay: Option<Duration>) {
        *self.replica_delay.lock().expect("lock delay") = delay;
    }

    fn set_fail_peer(&self, peer: Option<NodeId>) {
        *self.fail_peer.lock().expect("lock fail_peer") = peer;
    }

    fn set_mapping_version(&self, version: u64) {
        self.mapping_version.store(version, Ordering::Release);
    }

    fn set_global_checkpoint(&self, gcp: i64) {
        *self.global_checkpoint.lock().expect("lock gcp") = gcp;
    }

    fn wal_calls(&self) -> usize {
        self.wal_calls.load(Ordering::Acquire)
    }
}

impl QuorixNetwork for LoopbackWalNetwork {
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
                negotiated_wire_version: 2,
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
        Box::pin(async move { Ok(frame) })
    }

    fn send_bulk_wal(
        &self,
        peer: NodeId,
        batch: BulkWalBatch,
    ) -> BoxFuture<'_, QuorixResult<TransportFrame>> {
        self.wal_calls.fetch_add(1, Ordering::AcqRel);
        let fail = self.fail_peer.lock().expect("lock fail_peer").as_ref() == Some(&peer);
        let delay = *self.replica_delay.lock().expect("lock delay");
        let mapping_ver = self.mapping_version.load(Ordering::Acquire);
        let gcp = *self.global_checkpoint.lock().expect("lock gcp");
        let receiver = self
            .receivers
            .lock()
            .expect("lock receivers")
            .get(&peer)
            .cloned();
        let finished_flag = Arc::clone(&self.replica_fsync_finished);

        Box::pin(async move {
            if fail {
                return Err(QuorixError::ServiceUnavailable {
                    reason: format!("simulated replica {peer} WAL failure"),
                });
            }
            if let Some(d) = delay {
                tokio::time::sleep(d).await;
            }
            let receiver = receiver.ok_or_else(|| QuorixError::ResourceNotFound {
                resource_type: "replica".to_owned(),
                resource_id: peer.to_string(),
                reason: "replica not registered in loopback network".to_owned(),
            })?;
            let frame = receiver.receive_batch(mapping_ver, gcp, batch).await?;
            finished_flag.store(true, Ordering::Release);
            Ok(frame)
        })
    }

    fn open_search_stream(
        &self,
        _peer: NodeId,
        _req: TransportSearchRequest,
    ) -> BoxFuture<'_, QuorixResult<SearchStreamReceiver>> {
        Box::pin(async move {
            Err(QuorixError::IllegalArgument {
                reason: "not implemented in WAL loopback".to_owned(),
            })
        })
    }

    fn fetch_segment_chunks(
        &self,
        _peer: NodeId,
        _req: SegmentFetchRequest,
    ) -> BoxFuture<'_, QuorixResult<SegmentChunkStream>> {
        Box::pin(async move {
            Err(QuorixError::IllegalArgument {
                reason: "not implemented in WAL loopback".to_owned(),
            })
        })
    }
}

/// Loopback `QuorixNetwork` backed by [`SegmentFileServer`] for `SEGMENT` parity verification.
struct LoopbackSegmentNetwork {
    server: Arc<SegmentFileServer<SimStorageIo>>,
}

impl QuorixNetwork for LoopbackSegmentNetwork {
    fn peer_capabilities(&self, peer: NodeId) -> BoxFuture<'_, QuorixResult<PeerCapabilities>> {
        Box::pin(async move {
            Ok(PeerCapabilities {
                node_id: peer,
                cluster_name: "quorix-test".to_owned(),
                version: "0.1.0".to_owned(),
                capabilities: vec!["segment-repl".to_owned()],
                min_wire_version: 1,
                max_wire_version: 2,
                min_schema_version: 1,
                max_schema_version: 1,
                negotiated_wire_version: 2,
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
        Box::pin(async move { Ok(frame) })
    }

    fn send_bulk_wal(
        &self,
        _peer: NodeId,
        _batch: BulkWalBatch,
    ) -> BoxFuture<'_, QuorixResult<TransportFrame>> {
        Box::pin(async move {
            Err(QuorixError::IllegalArgument {
                reason: "bulk wal not supported on segment loopback".to_owned(),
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
                reason: "search stream not supported on segment loopback".to_owned(),
            })
        })
    }

    fn fetch_segment_chunks(
        &self,
        _peer: NodeId,
        req: SegmentFetchRequest,
    ) -> BoxFuture<'_, QuorixResult<SegmentChunkStream>> {
        let server = Arc::clone(&self.server);
        Box::pin(async move {
            let peer_addr = "127.0.0.1:9300".parse().expect("socket addr");
            let chunks = server.handle_segment_fetch(peer_addr, req, 1).await?;
            let (tx, rx) = tokio::sync::mpsc::channel(chunks.len().max(1));
            for chunk in chunks {
                tx.send(Ok(chunk)).await.expect("send chunk");
            }
            Ok(rx)
        })
    }
}

/// Reads all live (non-deleted) documents across a slice of immutable `.qseg` bundles,
/// returning `doc_id -> raw_utf8_source` applying latest-wins semantics by `(primary_term, seq_no)`.
fn collect_visible_docs_from_qsegs(slices: Vec<MmapSlice>) -> BTreeMap<String, (u64, i64, String)> {
    let mut docs: BTreeMap<String, (u64, i64, String)> = BTreeMap::new();
    for slice in slices {
        let reader = QsegReader::open_slice(slice).expect("open QsegReader");
        let id_reader =
            IdPrimaryIndexReader::from_qseg(&reader).expect("open IdPrimaryIndexReader");
        let stored_reader =
            StoredFieldsSectionReader::from_qseg(&reader).expect("open StoredFields");
        for item in id_reader.iter() {
            let (id_str, entry) = item.expect("decode id entry");
            let (codec, body) = stored_reader
                .source_record(entry.doc_id)
                .expect("read stored source");
            assert_eq!(codec, SOURCE_CODEC_RAW_UTF8);
            let source = std::str::from_utf8(body)
                .expect("valid UTF-8 _source")
                .to_owned();
            let seq = entry.seq_no.as_i64();
            let term = entry.primary_term.as_u64();
            let replace = match docs.get(id_str) {
                None => true,
                Some(&(prev_term, prev_seq, _)) => (term, seq) >= (prev_term, prev_seq),
            };
            if replace {
                docs.insert(id_str.to_owned(), (term, seq, source));
            }
        }
    }
    docs
}

fn search_term_in_docs(docs: &BTreeMap<String, (u64, i64, String)>, term: &str) -> Vec<String> {
    docs.iter()
        .filter(|(_, (_, _, src))| src.contains(term))
        .map(|(id, _)| id.clone())
        .collect()
}

#[test]
fn settings_parsers_and_checkpoint_out_of_order_completion() {
    assert_eq!(ReplicationType::default(), ReplicationType::Segment);
    assert_eq!(
        ReplicationType::from_setting_str("segment").expect("parse segment"),
        ReplicationType::Segment
    );
    assert_eq!(
        ReplicationType::from_setting_str(" DOCUMENT ").expect("parse document"),
        ReplicationType::Document
    );
    assert!(ReplicationType::validate_setting("INVALID").is_err());

    assert_eq!(
        WaitForActiveShards::default(),
        WaitForActiveShards::Count(1)
    );
    assert_eq!(
        WaitForActiveShards::from_setting_str("all").expect("parse all"),
        WaitForActiveShards::All
    );
    assert_eq!(
        WaitForActiveShards::from_setting_str("2").expect("parse 2"),
        WaitForActiveShards::Count(2)
    );
    assert!(WaitForActiveShards::from_setting_str("0").is_err());

    let mut cp = ShardCheckpoints::new(3);
    assert_eq!(cp.primary_term(), 3);
    assert_eq!(cp.max_seq_no(), -1);
    assert_eq!(cp.local_checkpoint(), -1);
    assert_eq!(cp.global_checkpoint(), -1);

    let (_, s0) = cp.assign_seq_no();
    let (_, s1) = cp.assign_seq_no();
    let (_, s2) = cp.assign_seq_no();
    assert_eq!((s0, s1, s2), (0, 1, 2));

    // Complete out of order: 2, 0 -> local advances to 0; then 1 -> jumps to 2.
    cp.mark_completed(2);
    assert_eq!(cp.local_checkpoint(), -1);
    assert_eq!(cp.pending_out_of_order_len(), 1);

    cp.mark_completed(0);
    assert_eq!(cp.local_checkpoint(), 0);
    assert_eq!(cp.pending_out_of_order_len(), 1);

    cp.mark_completed(1);
    assert_eq!(cp.local_checkpoint(), 2);
    assert_eq!(cp.pending_out_of_order_len(), 0);

    let r1 = node_id("node-2");
    cp.record_replica_checkpoint(r1.clone(), 1);
    assert_eq!(cp.recompute_global_checkpoint(std::slice::from_ref(&r1)), 1);

    // Monotonic non-decreasing even if replica reports an older checkpoint.
    cp.record_replica_checkpoint(r1.clone(), 0);
    assert_eq!(cp.recompute_global_checkpoint(std::slice::from_ref(&r1)), 1);

    cp.record_replica_checkpoint(r1.clone(), 2);
    assert_eq!(cp.recompute_global_checkpoint(std::slice::from_ref(&r1)), 2);
}

#[tokio::test]
async fn quorum_durability_barrier_waits_for_both_primary_and_replica_wal_fsync() {
    let io = Arc::new(SimStorageIo::new());
    let primary_wal = open_sim_wal(Arc::clone(&io), Path::new("/wal-p"), [1u8; 16]).await;
    let replica_wal = open_sim_wal(Arc::clone(&io), Path::new("/wal-r"), [2u8; 16]).await;

    let replica_id = node_id("node-2");
    let barrier = MappingVersionBarrier::new();
    barrier.record_version("orders", 1);

    let receiver = Arc::new(
        ReplicaWalReceiver::new(
            ReplicaWalReceiverConfig {
                index_name: "orders".to_owned(),
                shard_id: 0,
                initial_term: 1,
                replication_type: ReplicationType::Segment,
                mapping_barrier_timeout: Duration::from_secs(5),
            },
            replica_wal,
            barrier,
            None,
        )
        .expect("replica receiver"),
    );

    let replica_fsync_finished = Arc::new(AtomicBool::new(false));
    let network = Arc::new(LoopbackWalNetwork::new(Arc::clone(&replica_fsync_finished)));
    network.register(replica_id.clone(), Arc::clone(&receiver));
    network.set_mapping_version(1);
    network.set_replica_delay(Some(Duration::from_millis(80)));

    let coordinator = Arc::new(PrimaryWriteCoordinator::new(
        PrimaryWriteConfig {
            index_name: "orders".to_owned(),
            shard_id: 0,
            primary_term: 1,
            number_of_replicas: 1,
            replication_type: ReplicationType::Segment,
            wait_for_active_shards: WaitForActiveShards::All,
            replica_timeout: Duration::from_secs(5),
        },
        primary_wal,
        Arc::clone(&network) as Arc<dyn QuorixNetwork>,
        [replica_id],
    ));

    let started = std::time::Instant::now();
    let ack1 = coordinator
        .write_batch(vec![
            BulkWalOpInput::index("d1", br#"{"title":"alpha"}"#.to_vec()),
            BulkWalOpInput::index("d2", br#"{"title":"beta"}"#.to_vec()),
        ])
        .await
        .expect("batch 1 ack");
    let elapsed = started.elapsed();

    assert!(
        replica_fsync_finished.load(Ordering::Acquire),
        "primary write MUST NOT return before replica WAL fsync finishes"
    );
    assert!(
        elapsed >= Duration::from_millis(60),
        "expected quorum barrier to wait for replica fsync delay, elapsed={elapsed:?}"
    );
    assert_eq!(ack1.primary_term, 1);
    assert_eq!(ack1.seq_no, 1);
    assert_eq!(ack1.local_checkpoint, 1);
    assert_eq!(ack1.global_checkpoint, 1);
    assert_eq!(ack1.successful_shards, 2);
    assert_eq!(ack1.failed_shards, 0);
    assert_eq!(receiver.replica_indexing_ops(), 0);

    // Second batch propagates global_checkpoint to replica and advances checkpoints.
    network.set_replica_delay(None);
    network.set_global_checkpoint(ack1.global_checkpoint);
    let ack2 = coordinator
        .write_batch(vec![BulkWalOpInput::index(
            "d3",
            br#"{"title":"gamma"}"#.to_vec(),
        )])
        .await
        .expect("batch 2 ack");
    assert_eq!(ack2.seq_no, 2);
    assert_eq!(ack2.local_checkpoint, 2);
    assert_eq!(ack2.global_checkpoint, 2);
    assert_eq!(receiver.checkpoints().local_checkpoint(), 2);
    assert_eq!(receiver.checkpoints().global_checkpoint(), 1);
    assert_eq!(network.wal_calls(), 2);
}

#[tokio::test]
async fn wait_for_active_shards_all_fails_fast_when_replica_unavailable() {
    let io = Arc::new(SimStorageIo::new());
    let primary_wal = open_sim_wal(Arc::clone(&io), Path::new("/wal-p"), [3u8; 16]).await;
    let replica_fsync_finished = Arc::new(AtomicBool::new(false));
    let network = Arc::new(LoopbackWalNetwork::new(replica_fsync_finished));

    // number_of_replicas = 1, but 0 in-sync replicas registered.
    let coordinator = PrimaryWriteCoordinator::new(
        PrimaryWriteConfig {
            index_name: "metrics".to_owned(),
            shard_id: 0,
            primary_term: 2,
            number_of_replicas: 1,
            replication_type: ReplicationType::Segment,
            wait_for_active_shards: WaitForActiveShards::All,
            replica_timeout: Duration::from_secs(5),
        },
        primary_wal,
        Arc::clone(&network) as Arc<dyn QuorixNetwork>,
        [],
    );

    let err = coordinator
        .write_batch(vec![BulkWalOpInput::index("m1", br#"{"v":1}"#.to_vec())])
        .await
        .expect_err("expected UnavailableShards when replica missing");
    assert!(
        matches!(err, QuorixError::UnavailableShards { .. }),
        "unexpected error variant: {err:?}"
    );
    assert_eq!(coordinator.checkpoints().max_seq_no(), -1);
    assert_eq!(coordinator.checkpoints().local_checkpoint(), -1);
    assert_eq!(network.wal_calls(), 0);
}

#[tokio::test]
async fn replica_failure_emits_eviction_action_and_preserves_primary_durability() {
    let io = Arc::new(SimStorageIo::new());
    let primary_wal = open_sim_wal(Arc::clone(&io), Path::new("/wal-p"), [4u8; 16]).await;
    let replica_id = node_id("node-9");
    let replica_fsync_finished = Arc::new(AtomicBool::new(false));
    let network = Arc::new(LoopbackWalNetwork::new(replica_fsync_finished));
    network.set_fail_peer(Some(replica_id.clone()));

    let coordinator = PrimaryWriteCoordinator::new(
        PrimaryWriteConfig {
            index_name: "events".to_owned(),
            shard_id: 0,
            primary_term: 1,
            number_of_replicas: 1,
            replication_type: ReplicationType::Segment,
            wait_for_active_shards: WaitForActiveShards::Count(1),
            replica_timeout: Duration::from_secs(2),
        },
        primary_wal,
        Arc::clone(&network) as Arc<dyn QuorixNetwork>,
        [replica_id.clone()],
    );

    let ack = coordinator
        .write_batch(vec![BulkWalOpInput::index(
            "e1",
            br#"{"ok":true}"#.to_vec(),
        )])
        .await
        .expect("primary durability should succeed despite replica failure");

    assert_eq!(ack.successful_shards, 1);
    assert_eq!(ack.failed_shards, 1);
    assert_eq!(ack.failed_replicas.len(), 1);
    assert_eq!(ack.failed_replicas[0].node_id, replica_id);
    assert_eq!(
        ack.failed_replicas[0].action,
        ReplicaEvictionKind::MarkOutOfSync
    );
    assert!(coordinator.in_sync_replicas().is_empty());
    assert_eq!(ack.local_checkpoint, 0);
    assert_eq!(ack.global_checkpoint, 0);
    assert_eq!(coordinator.drain_eviction_actions().len(), 1);
}

#[tokio::test]
async fn replica_rejects_stale_term_and_waits_on_mapping_version_barrier() {
    let io = Arc::new(SimStorageIo::new());
    let replica_wal = open_sim_wal(Arc::clone(&io), Path::new("/wal-r"), [5u8; 16]).await;
    let barrier = MappingVersionBarrier::new();
    barrier.record_version("users", 1);

    let receiver = Arc::new(
        ReplicaWalReceiver::new(
            ReplicaWalReceiverConfig {
                index_name: "users".to_owned(),
                shard_id: 0,
                initial_term: 5,
                replication_type: ReplicationType::Segment,
                mapping_barrier_timeout: Duration::from_secs(3),
            },
            replica_wal,
            barrier.clone(),
            None,
        )
        .expect("replica receiver"),
    );

    // 1. Stale primary_term < current_term is rejected with VersionConflict.
    let stale_batch = BulkWalBatch {
        index: "users".to_owned(),
        shard_id: 0,
        primary_term: 4,
        seq_no_start: 0,
        operations: vec![quorix_transport::BulkWalOp {
            kind: quorix_transport::BulkWalOpKind::Index,
            doc_id: "u1".to_owned(),
            source: br#"{"name":"alice"}"#.to_vec(),
            seq_no: 0,
            primary_term: 4,
        }],
    };
    let stale_err = receiver
        .receive_batch(1, -1, stale_batch)
        .await
        .expect_err("stale term must be rejected");
    assert!(
        matches!(stale_err, QuorixError::VersionConflict { .. }),
        "expected VersionConflict, got {stale_err:?}"
    );
    assert_eq!(receiver.checkpoints().local_checkpoint(), -1);

    // 2. Batch requiring mapping_version = 2 blocks until barrier advances to >= 2.
    let barrier_writer = barrier.clone();
    let recv_clone = Arc::clone(&receiver);
    let task = tokio::spawn(async move {
        let batch = BulkWalBatch {
            index: "users".to_owned(),
            shard_id: 0,
            primary_term: 5,
            seq_no_start: 0,
            operations: vec![quorix_transport::BulkWalOp {
                kind: quorix_transport::BulkWalOpKind::Index,
                doc_id: "u2".to_owned(),
                source: br#"{"name":"bob"}"#.to_vec(),
                seq_no: 0,
                primary_term: 5,
            }],
        };
        recv_clone.receive_batch(2, 0, batch).await
    });

    tokio::time::sleep(Duration::from_millis(40)).await;
    assert!(
        !task.is_finished(),
        "replica must wait on MappingVersionBarrier before applying batch"
    );

    barrier_writer.record_version("users", 2);
    let frame = task
        .await
        .expect("join task")
        .expect("replica ack after barrier catchup");
    let ack = ReplicaWalAck::from_response_frame(&frame).expect("decode ack");
    assert_eq!(ack.primary_term, 5);
    assert_eq!(ack.acked_seq_no, 0);
    assert_eq!(ack.local_checkpoint, 0);
    assert_eq!(ack.global_checkpoint, 0);
}

#[tokio::test]
async fn segment_vs_document_mode_read_after_refresh_parity() {
    let index_name = "articles";
    let schema = vec![
        ReplicatedFieldSpec::new(FieldId::new(0), "title", DwptFieldKind::Text),
        ReplicatedFieldSpec::new(FieldId::new(1), "category", DwptFieldKind::Keyword),
        ReplicatedFieldSpec::new(FieldId::new(2), "views", DwptFieldKind::Long),
    ];

    // Identical workload: 3 inserts, 1 update (overwrite doc-2), 1 delete (doc-1).
    let ops = vec![
        BulkWalOpInput::index(
            "doc-1",
            br#"{"title":"rust search engine","category":"systems","views":10}"#.to_vec(),
        ),
        BulkWalOpInput::index(
            "doc-2",
            br#"{"title":"vector similarity","category":"ml","views":20}"#.to_vec(),
        ),
        BulkWalOpInput::index(
            "doc-3",
            br#"{"title":"rust wal replication","category":"distributed","views":30}"#.to_vec(),
        ),
        BulkWalOpInput::update(
            "doc-2",
            br#"{"title":"vector diskann rust","category":"ml","views":99}"#.to_vec(),
        ),
        BulkWalOpInput::delete("doc-1"),
    ];

    // --- Shared primary DWPT indexing ---
    let (primary_dwpt, primary_sink) = make_sim_dwpt_pool(index_name, 0);
    let term = PrimaryTerm::new(1);
    for op in &ops {
        match op.kind {
            quorix_transport::BulkWalOpKind::Delete => {
                let _ = primary_dwpt
                    .delete_document(&op.doc_id, term, ConcurrencyCheck::None)
                    .expect("primary delete");
            }
            _ => {
                let src_str = std::str::from_utf8(&op.source).expect("utf8");
                // Minimal inline extraction matching the fixed test workload.
                let title = src_str
                    .split("\"title\":\"")
                    .nth(1)
                    .and_then(|s| s.split('"').next())
                    .expect("title");
                let category = src_str
                    .split("\"category\":\"")
                    .nth(1)
                    .and_then(|s| s.split('"').next())
                    .expect("category");
                let views: i64 = src_str
                    .split("\"views\":")
                    .nth(1)
                    .and_then(|s| s.split('}').next())
                    .expect("views")
                    .parse()
                    .expect("views i64");
                let fields = [
                    (FieldId::new(0), "title", DwptFieldValue::Text(title)),
                    (
                        FieldId::new(1),
                        "category",
                        DwptFieldValue::Keyword(category),
                    ),
                    (FieldId::new(2), "views", DwptFieldValue::Long(views)),
                ];
                let doc = DwptDocument {
                    id: DocumentId::user_provided(op.doc_id.as_str()).expect("doc id"),
                    op_type: DocOpType::Index,
                    concurrency: ConcurrencyCheck::None,
                    primary_term: term,
                    fields: &fields,
                    raw_source: &op.source,
                };
                let _ = primary_dwpt.index_document(&doc).expect("primary index");
            }
        }
    }
    let _ = primary_dwpt.refresh().expect("primary refresh");

    let primary_slices: Vec<MmapSlice> = primary_sink
        .flushed_ulids()
        .into_iter()
        .filter_map(|ulid| primary_sink.flushed_slice(ulid))
        .collect();
    assert!(!primary_slices.is_empty());

    // Build visible doc set from primary taking LiveVersionMap deletes into account.
    let primary_raw_bytes: Vec<Arc<[u8]>> = primary_slices
        .iter()
        .map(|s| Arc::from(s.as_slice()))
        .collect();
    let mut primary_docs = collect_visible_docs_from_qsegs(primary_slices);
    primary_docs.remove("doc-1");

    // --- Mode A: SEGMENT replication (WAL durably replicated, replica_indexing_ops == 0, segment pulled) ---
    let io_seg = Arc::new(SimStorageIo::new());
    let buf_pool = AlignedBufPool::new();
    let p_dir = PathBuf::from("/seg-primary");
    let r_dir = PathBuf::from("/seg-replica");
    let p_wal_seg = open_sim_wal(Arc::clone(&io_seg), Path::new("/seg-wal-p"), [10u8; 16]).await;
    let r_wal_seg = open_sim_wal(Arc::clone(&io_seg), Path::new("/seg-wal-r"), [11u8; 16]).await;

    let seg_barrier = MappingVersionBarrier::new();
    seg_barrier.record_version(index_name, 1);

    let seg_replica_wal_recv = Arc::new(
        ReplicaWalReceiver::new(
            ReplicaWalReceiverConfig {
                index_name: index_name.to_owned(),
                shard_id: 0,
                initial_term: 1,
                replication_type: ReplicationType::Segment,
                mapping_barrier_timeout: Duration::from_secs(5),
            },
            r_wal_seg,
            seg_barrier.clone(),
            None,
        )
        .expect("segment mode replica receiver"),
    );

    let seg_wal_net = Arc::new(LoopbackWalNetwork::new(Arc::new(AtomicBool::new(false))));
    seg_wal_net.register(node_id("node-2"), Arc::clone(&seg_replica_wal_recv));
    seg_wal_net.set_mapping_version(1);

    let seg_coordinator = PrimaryWriteCoordinator::new(
        PrimaryWriteConfig {
            index_name: index_name.to_owned(),
            shard_id: 0,
            primary_term: 1,
            number_of_replicas: 1,
            replication_type: ReplicationType::Segment,
            wait_for_active_shards: WaitForActiveShards::All,
            replica_timeout: Duration::from_secs(5),
        },
        p_wal_seg,
        Arc::clone(&seg_wal_net) as Arc<dyn QuorixNetwork>,
        [node_id("node-2")],
    );
    let seg_ack = seg_coordinator
        .write_batch(ops.clone())
        .await
        .expect("seg write");
    assert_eq!(seg_ack.seq_no, 4);
    assert_eq!(seg_ack.local_checkpoint, 4);
    assert_eq!(seg_ack.global_checkpoint, 4);
    assert_eq!(
        seg_replica_wal_recv.replica_indexing_ops(),
        0,
        "SEGMENT mode MUST execute 0 local indexing ops on replica"
    );

    // Pull the flushed primary .qseg file into the SEGMENT replica.
    io_seg.create_dir_all(&p_dir).expect("create p_dir");
    io_seg.create_dir_all(&r_dir).expect("create r_dir");
    let mut file_names = Vec::new();
    for (idx, raw) in primary_raw_bytes.iter().enumerate() {
        let fname = format!("01ARZ3NDEKTSV4RRFFQ69G5FA{idx}.qseg");
        let p_path = p_dir.join(&fname);
        write_bytes(&io_seg, &buf_pool, &p_path, raw)
            .await
            .expect("write primary qseg");
        file_names.push(fname);
    }
    let publisher = Arc::new(PrimaryCheckpointPublisher::new(
        Arc::clone(&io_seg),
        Arc::clone(&buf_pool),
        p_dir.clone(),
        index_name,
        0,
        1,
    ));
    let checkpoint = publisher
        .publish_checkpoint(&file_names, 4, 4, 1)
        .await
        .expect("publish checkpoint");
    let server = Arc::new(SegmentFileServer::new());
    server.register(publisher);
    let seg_pull_net = Arc::new(LoopbackSegmentNetwork { server });
    let puller = ReplicaPullCoordinator::new(
        Arc::clone(&io_seg),
        Arc::clone(&buf_pool),
        r_dir.clone(),
        index_name,
        0,
        [10u8; 16],
        node_id("node-1"),
        Arc::clone(&seg_pull_net) as Arc<dyn QuorixNetwork>,
        seg_barrier,
        ReplicaPullConfig::default(),
    );
    let pull_outcome = puller
        .pull_and_apply(&checkpoint)
        .await
        .expect("segment pull");
    assert!(matches!(pull_outcome, ReplicaPullOutcome::Applied { .. }));

    let mut seg_replica_slices = Vec::new();
    for fname in &file_names {
        let bytes = read_bytes(&io_seg, &buf_pool, &r_dir.join(fname)).await;
        seg_replica_slices.push(MmapSlice::from_memory(Arc::from(bytes)));
    }
    let mut seg_replica_docs = collect_visible_docs_from_qsegs(seg_replica_slices);
    seg_replica_docs.remove("doc-1");

    // --- Mode B: DOCUMENT replication (WAL replicated AND replica indexes locally via DWPT) ---
    let io_doc = Arc::new(SimStorageIo::new());
    let p_wal_doc = open_sim_wal(Arc::clone(&io_doc), Path::new("/doc-wal-p"), [20u8; 16]).await;
    let r_wal_doc = open_sim_wal(Arc::clone(&io_doc), Path::new("/doc-wal-r"), [21u8; 16]).await;
    let doc_barrier = MappingVersionBarrier::new();
    doc_barrier.record_version(index_name, 1);

    let (replica_dwpt, replica_sink) = make_sim_dwpt_pool(index_name, 0);
    let applier = Arc::new(DwptReplicaApplier::new(Arc::clone(&replica_dwpt), schema));
    let doc_replica_recv = Arc::new(
        ReplicaWalReceiver::new(
            ReplicaWalReceiverConfig {
                index_name: index_name.to_owned(),
                shard_id: 0,
                initial_term: 1,
                replication_type: ReplicationType::Document,
                mapping_barrier_timeout: Duration::from_secs(5),
            },
            r_wal_doc,
            doc_barrier,
            Some(Arc::clone(&applier) as Arc<dyn quorix_cluster::ReplicaDocApplier>),
        )
        .expect("document mode replica receiver"),
    );

    let doc_wal_net = Arc::new(LoopbackWalNetwork::new(Arc::new(AtomicBool::new(false))));
    doc_wal_net.register(node_id("node-2"), Arc::clone(&doc_replica_recv));
    doc_wal_net.set_mapping_version(1);

    let doc_coordinator = PrimaryWriteCoordinator::new(
        PrimaryWriteConfig {
            index_name: index_name.to_owned(),
            shard_id: 0,
            primary_term: 1,
            number_of_replicas: 1,
            replication_type: ReplicationType::Document,
            wait_for_active_shards: WaitForActiveShards::All,
            replica_timeout: Duration::from_secs(5),
        },
        p_wal_doc,
        Arc::clone(&doc_wal_net) as Arc<dyn QuorixNetwork>,
        [node_id("node-2")],
    );
    let doc_ack = doc_coordinator.write_batch(ops).await.expect("doc write");
    assert_eq!(doc_ack.primary_term, seg_ack.primary_term);
    assert_eq!(doc_ack.seq_no, seg_ack.seq_no);
    assert_eq!(doc_ack.local_checkpoint, seg_ack.local_checkpoint);
    assert_eq!(doc_ack.global_checkpoint, seg_ack.global_checkpoint);
    assert!(
        doc_replica_recv.replica_indexing_ops() > 0,
        "DOCUMENT mode MUST increment replica_indexing_ops"
    );
    assert_eq!(doc_replica_recv.replica_indexing_ops(), 5);
    assert_eq!(applier.stats().docs_indexed, 3);
    assert_eq!(applier.stats().docs_updated, 1);
    assert_eq!(applier.stats().docs_deleted, 1);

    doc_replica_recv.refresh_local().expect("replica refresh");
    let doc_replica_slices: Vec<MmapSlice> = replica_sink
        .flushed_ulids()
        .into_iter()
        .filter_map(|ulid| replica_sink.flushed_slice(ulid))
        .collect();
    let mut doc_replica_docs = collect_visible_docs_from_qsegs(doc_replica_slices);
    doc_replica_docs.remove("doc-1");

    // Verify exact parity across Primary, SEGMENT Replica, and DOCUMENT Replica.
    assert_eq!(primary_docs.len(), 2);
    assert_eq!(seg_replica_docs, primary_docs);
    assert_eq!(doc_replica_docs, primary_docs);

    let p_hits = search_term_in_docs(&primary_docs, "rust");
    let seg_hits = search_term_in_docs(&seg_replica_docs, "rust");
    let doc_hits = search_term_in_docs(&doc_replica_docs, "rust");
    assert_eq!(p_hits, vec!["doc-2".to_owned(), "doc-3".to_owned()]);
    assert_eq!(seg_hits, p_hits);
    assert_eq!(doc_hits, p_hits);

    // Verify _seq_no and _primary_term parity on primary and DOCUMENT replica live version maps.
    assert_eq!(
        replica_dwpt.live_version_map().local_checkpoint(),
        primary_dwpt.live_version_map().local_checkpoint()
    );
    assert_eq!(
        doc_replica_recv.checkpoints().max_seq_no(),
        seg_replica_wal_recv.checkpoints().max_seq_no()
    );
    assert_eq!(
        doc_replica_recv.checkpoints().primary_term(),
        seg_replica_wal_recv.checkpoints().primary_term()
    );
}
