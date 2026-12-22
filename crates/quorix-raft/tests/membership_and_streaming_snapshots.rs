//! Integration tests:
//! - Learner-first Voter promotion & direct Voter rejection
//! - Graceful leader `step_down()` handoff latency
//! - Streaming index-chunk (`QSC1`) OpenRaft snapshots with incremental XXH3 verification
//! - Corrupted chunk & trailer rejection
//! - Bootstrap discovery & double-bootstrap protection

use std::collections::{BTreeMap, BTreeSet};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use openraft::type_config::alias::{CommittedLeaderIdOf, StoredMembershipOf};
use openraft::type_config::async_runtime::WatchReceiver;
use openraft::vote::RaftLeaderId;
use openraft::{Config, LogId, Membership, SnapshotPolicy};
use quorix_common::{
    ClusterStateDelta, IndexMapping, IndexMetadata, IndexSettings, IndexUuid, MetadataStore,
    PrimaryTerm, ShardId, ShardRouting, ShardState,
};
use quorix_raft::{
    BootstrapAction, ClusterBootstrapConfig, DEFAULT_INDICES_PER_CHUNK, LocalClusterRouter,
    OpenRaftMetadataStore, QuorixRaftNode, QuorixRaftTypeConfig, SNAPSHOT_FILENAME,
    SerializableClusterState, SnapshotChunk, SnapshotChunkReceiver, SnapshotChunkSender,
    SnapshotStreamConfig, bootstrap_cluster_node, ensure_fresh_for_bootstrap,
};
use quorix_storage::{
    AlignedBuf, OpenFlags, PAGE_SIZE, RandomReadWrite, SimStorageIo, StorageIo, SyncMode,
};

const PEAK_BUFFER_LIMIT_BYTES: usize = 32 * 1024 * 1024;

type ClusterNode = (
    Arc<OpenRaftMetadataStore<SimStorageIo>>,
    Arc<SimStorageIo>,
    PathBuf,
);

fn test_raft_config(cluster_name: &str) -> Arc<Config> {
    Arc::new(
        Config {
            cluster_name: cluster_name.to_owned(),
            heartbeat_interval: 40,
            // No test here waits for an election, so a busy machine must not start one: the node that
            // initializes the cluster is elected at once and stays the leader.
            election_timeout_min: 30_000,
            election_timeout_max: 60_000,
            snapshot_policy: SnapshotPolicy::LogsSinceLast(200),
            max_in_snapshot_log_to_keep: 0,
            purge_batch_size: 1,
            ..Default::default()
        }
        .validate()
        .expect("valid raft config"),
    )
}

fn uuid_from_u64(v: u64) -> IndexUuid {
    let mut bytes = [0u8; 16];
    bytes[..8].copy_from_slice(&v.to_le_bytes());
    IndexUuid::from_bytes(bytes)
}

fn make_compact_index(i: u64) -> IndexMetadata {
    let uuid = uuid_from_u64(i + 1);
    let name = format!("idx-{i:05}");
    let shard = ShardRouting {
        index_uuid: uuid,
        shard_id: ShardId::new(0),
        primary: true,
        node_id: None,
        state: ShardState::Started,
        primary_term: PrimaryTerm::new(1),
    };
    IndexMetadata {
        uuid,
        name,
        settings: IndexSettings::default(),
        mapping: IndexMapping::default(),
        shards: Arc::from([shard]),
        allocation: Default::default(),
    }
}

fn make_create_index_delta(i: u64) -> ClusterStateDelta {
    let meta = make_compact_index(i);
    ClusterStateDelta::CreateIndex {
        uuid: meta.uuid,
        name: meta.name,
        settings: meta.settings,
        mapping: meta.mapping,
        shards: meta.shards.to_vec(),
    }
}

fn make_cluster_state(
    cluster_uuid: IndexUuid,
    cluster_name: &str,
    count: usize,
) -> SerializableClusterState {
    let mut indices: Vec<IndexMetadata> = (0..count as u64).map(make_compact_index).collect();
    indices.sort_by(|a, b| a.uuid.as_bytes().cmp(b.uuid.as_bytes()));
    SerializableClusterState {
        cluster_uuid,
        cluster_name: cluster_name.to_owned(),
        state_version: count as u64,
        cluster_version: 1,
        security_epoch: 7,
        indices,
        component_templates: BTreeMap::new(),
        index_templates: BTreeMap::new(),
        legacy_templates: BTreeMap::new(),
        aliases: BTreeMap::new(),
        data_streams: BTreeMap::new(),
        ingest_pipelines: BTreeMap::new(),
        custom: BTreeMap::new(),
        nodes: Vec::new(),
        data_order: Vec::new(),
    }
}

async fn write_sim_file(storage: &SimStorageIo, path: &Path, data: &[u8]) {
    let file = storage
        .open_buffered(path, OpenFlags::create_truncate())
        .await
        .expect("open_buffered");
    let mut buf = AlignedBuf::new_unpooled(data.len().next_multiple_of(PAGE_SIZE));
    buf.write_from_slice(data).expect("write_from_slice");
    let (res, _) = file.write_at(0, buf, SyncMode::None).await;
    res.expect("write_at");
    file.fsync().await.expect("fsync");
}

async fn boot_node(
    router: &LocalClusterRouter<SimStorageIo>,
    storage: Arc<SimStorageIo>,
    dir: PathBuf,
    node_id: u64,
    cluster_uuid: IndexUuid,
    cluster_name: &str,
    config: Arc<Config>,
) -> ClusterNode {
    storage.create_dir_all(&dir).expect("create_dir_all");
    let store = Arc::new(
        OpenRaftMetadataStore::open(
            Arc::clone(&storage),
            dir.clone(),
            node_id,
            cluster_uuid,
            cluster_name,
            config,
            router.factory(),
        )
        .await
        .expect("open OpenRaftMetadataStore"),
    );
    router
        .register(node_id, store.raft().clone(), store.leader_contact_handle())
        .await;
    (store, storage, dir)
}

async fn boot_three_node_cluster(
    cluster_uuid: IndexUuid,
    cluster_name: &str,
) -> (LocalClusterRouter<SimStorageIo>, Vec<ClusterNode>, usize) {
    let router = LocalClusterRouter::new();
    let config = test_raft_config(cluster_name);
    let mut nodes = Vec::new();
    let mut membership = BTreeMap::new();

    for id in 1u64..=3 {
        let storage = Arc::new(SimStorageIo::new());
        let dir = PathBuf::from(format!("/raft-node-{id}"));
        let node = boot_node(
            &router,
            storage,
            dir,
            id,
            cluster_uuid,
            cluster_name,
            Arc::clone(&config),
        )
        .await;
        membership.insert(
            id,
            QuorixRaftNode::new(
                id,
                format!("127.0.0.1:{}", 9300 + id),
                format!("127.0.0.1:{}", 9400 + id),
            ),
        );
        nodes.push(node);
    }

    nodes[0]
        .0
        .raft()
        .initialize(membership)
        .await
        .expect("initialize 3-node cluster");

    let leader_idx = wait_for_leader(&nodes, Duration::from_secs(60)).await;
    (router, nodes, leader_idx)
}

async fn wait_for_leader(nodes: &[ClusterNode], timeout: Duration) -> usize {
    let deadline = Instant::now() + timeout;
    loop {
        for (idx, (store, _, _)) in nodes.iter().enumerate() {
            let m = store.raft().metrics().borrow_watched().clone();
            if m.state == openraft::ServerState::Leader
                && m.current_leader == Some(store.node_id())
                && m.last_applied.is_some()
            {
                return idx;
            }
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for leader election"
        );
        tokio::time::sleep(Duration::from_millis(15)).await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn learner_first_join_with_5000_index_streaming_snapshot() {
    let cluster_uuid = uuid_from_u64(0xC105_7E20);
    let cluster_name = "stream-5000";
    let router = LocalClusterRouter::new();
    let config = test_raft_config(cluster_name);

    // Pre-build a valid 5,000-index QSC1 streaming snapshot representing a committed 3-node state.
    let mut member_map = BTreeMap::new();
    for id in 1u64..=3 {
        member_map.insert(
            id,
            QuorixRaftNode::new(
                id,
                format!("127.0.0.1:{}", 9300 + id),
                format!("127.0.0.1:{}", 9400 + id),
            ),
        );
    }
    let last_log = LogId::new(CommittedLeaderIdOf::<QuorixRaftTypeConfig>::new(1, 1), 10);
    let membership =
        Membership::new(vec![BTreeSet::from([1, 2, 3])], member_map).expect("valid membership");
    let stored_membership =
        StoredMembershipOf::<QuorixRaftTypeConfig>::new(Some(last_log), membership);
    let cluster_state = make_cluster_state(cluster_uuid, cluster_name, 5_000);
    let empty_kv = BTreeMap::new();

    let mut sender = SnapshotChunkSender::from_parts(
        "seed-5000".to_owned(),
        Some(last_log),
        &stored_membership,
        &empty_kv,
        5_000,
        Some(&cluster_state),
        SnapshotStreamConfig::default(),
    )
    .expect("create SnapshotChunkSender");
    let (snapshot_bytes, send_stats) = sender
        .encode_all_framed()
        .expect("encode 5,000-index chunked snapshot");

    assert_eq!(send_stats.total_indices, 5_000);
    assert_eq!(
        send_stats.total_chunks,
        5_000u64.div_ceil(DEFAULT_INDICES_PER_CHUNK as u64)
    );
    assert!(
        send_stats.peak_buffer_bytes < PEAK_BUFFER_LIMIT_BYTES,
        "sender peak buffer {} bytes exceeded 32 MiB",
        send_stats.peak_buffer_bytes
    );

    // Boot 3-node cluster seeded from the 5,000-index chunked snapshot.
    let mut nodes = Vec::new();
    for id in 1u64..=3 {
        let storage = Arc::new(SimStorageIo::new());
        let dir = PathBuf::from(format!("/raft-5k-node-{id}"));
        storage.create_dir_all(&dir).expect("create_dir_all");
        write_sim_file(
            storage.as_ref(),
            &dir.join(SNAPSHOT_FILENAME),
            &snapshot_bytes,
        )
        .await;
        let node = boot_node(
            &router,
            storage,
            dir,
            id,
            cluster_uuid,
            cluster_name,
            Arc::clone(&config),
        )
        .await;
        nodes.push(node);
    }

    // The nodes start from a snapshot, so nobody initializes the cluster and gets elected. Node 1
    // wrote the log of term 1 but has no stored vote, it could not lead that term again.
    nodes[1]
        .0
        .raft()
        .trigger()
        .elect(false)
        .await
        .expect("start an election");
    let leader_idx = wait_for_leader(&nodes, Duration::from_secs(60)).await;
    let leader = Arc::clone(&nodes[leader_idx].0);
    assert_eq!(leader.current_state().index_count(), 5_000);

    // Verify direct Voter addition without Learner catch-up is rejected.
    let direct_err = leader
        .promote_voter_strict(4, 64)
        .await
        .expect_err("direct un-caught-up Voter promotion must be rejected");
    assert!(
        direct_err.to_string().contains("Learner first"),
        "unexpected error: {direct_err}"
    );

    // Trigger snapshot on the leader so the leader has a fresh QSC1 snapshot ready to stream.
    leader
        .trigger_snapshot()
        .await
        .expect("leader trigger_snapshot");

    // Boot 4th Cluster Manager node (completely empty state).
    let node4_storage = Arc::new(SimStorageIo::new());
    let node4_dir = PathBuf::from("/raft-5k-node-4");
    let node4 = boot_node(
        &router,
        node4_storage,
        node4_dir,
        4,
        cluster_uuid,
        cluster_name,
        Arc::clone(&config),
    )
    .await;
    let node4_info = QuorixRaftNode::new(4, "127.0.0.1:9304", "127.0.0.1:9404");

    let initial_term = leader.raft().metrics().borrow_watched().current_term;

    // Join node 4 using strict Learner-first promotion.
    let join_outcome = leader
        .join_cluster_manager(4, node4_info, Duration::from_secs(10))
        .await
        .expect("join 4th node as Learner then promote to Voter");

    assert!(join_outcome.promoted_to_voter);
    assert_eq!(join_outcome.node_id, 4);
    assert_eq!(join_outcome.final_voters, BTreeSet::from([1, 2, 3, 4]));

    // Ensure zero election stalls during Learner-first promotion.
    let after_metrics = leader.raft().metrics().borrow_watched().clone();
    assert_eq!(
        after_metrics.current_leader,
        Some(leader.node_id()),
        "leader should not stall or lose leadership during Learner-first promotion"
    );
    assert_eq!(after_metrics.current_term, initial_term);

    // Wait briefly for node 4 state machine publication and verify exact 5,000-index parity.
    let deadline = Instant::now() + Duration::from_secs(60);
    while node4.0.current_state().index_count() != 5_000 {
        assert!(
            Instant::now() < deadline,
            "node 4 did not serve 5,000 indices"
        );
        tokio::time::sleep(Duration::from_millis(15)).await;
    }

    let leader_state = leader.current_state();
    let node4_state = node4.0.current_state();
    assert_eq!(node4_state.index_count(), 5_000);
    assert_eq!(node4_state.state_version, leader_state.state_version);
    assert_eq!(node4_state.security_epoch, leader_state.security_epoch);

    let recv_stats = node4
        .0
        .last_snapshot_stats()
        .await
        .expect("node 4 must record streaming snapshot stats");
    assert_eq!(recv_stats.total_indices, 5_000);
    assert_eq!(
        recv_stats.total_chunks,
        5_000u64.div_ceil(DEFAULT_INDICES_PER_CHUNK as u64)
    );
    assert!(
        recv_stats.peak_buffer_bytes < PEAK_BUFFER_LIMIT_BYTES,
        "receiver peak buffer {} bytes exceeded 32 MiB",
        recv_stats.peak_buffer_bytes
    );

    println!(
        "5,000-index streaming snapshot stats: chunks={}, wire_bytes={}, sender_peak_bytes={}, receiver_peak_bytes={}",
        recv_stats.total_chunks,
        recv_stats.total_wire_bytes,
        send_stats.peak_buffer_bytes,
        recv_stats.peak_buffer_bytes
    );
}

#[test]
fn corrupted_snapshot_chunk_and_trailer_are_rejected() {
    let cluster_uuid = uuid_from_u64(0xBADC_0DE1);
    let last_log = LogId::new(CommittedLeaderIdOf::<QuorixRaftTypeConfig>::new(1, 1), 3);
    let membership = StoredMembershipOf::<QuorixRaftTypeConfig>::default();
    let state = make_cluster_state(cluster_uuid, "corrupt-test", 600);
    let kv = BTreeMap::new();

    let mut sender = SnapshotChunkSender::from_parts(
        "corrupt-snap".to_owned(),
        Some(last_log),
        &membership,
        &kv,
        600,
        Some(&state),
        SnapshotStreamConfig::default(),
    )
    .expect("create sender");

    let mut chunks = Vec::new();
    while let Some(c) = sender.next_chunk().expect("next_chunk") {
        chunks.push(c);
    }
    assert!(
        chunks.len() >= 4,
        "expected header + >=2 index chunks + trailer"
    );

    // 1. Corrupt a byte inside a middle SnapshotIndexChunk.
    let mut bad_middle = chunks.clone();
    if let SnapshotChunk::Index(ref mut idx_chunk) = bad_middle[1] {
        idx_chunk.indices[0][0] ^= 0xFF;
    } else {
        panic!("expected Index chunk at position 1");
    }
    let mut recv = SnapshotChunkReceiver::new(SnapshotStreamConfig::default()).expect("receiver");
    let mut middle_err = None;
    for c in bad_middle {
        if let Err(err) = recv.push_chunk(c) {
            middle_err = Some(err);
            break;
        }
    }
    let err = middle_err.expect("corrupted middle chunk must be rejected");
    assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    assert!(
        err.to_string().contains("XXH3 mismatch"),
        "unexpected error message: {err}"
    );

    // 2. Corrupt the trailer stream XXH3 checksum.
    let mut bad_trailer = chunks;
    if let Some(SnapshotChunk::Trailer(trailer)) = bad_trailer.last_mut() {
        trailer.stream_xxh3_64 ^= 0x1;
    } else {
        panic!("expected Trailer chunk at end");
    }
    let mut recv = SnapshotChunkReceiver::new(SnapshotStreamConfig::default()).expect("receiver");
    let mut trailer_err = None;
    for c in bad_trailer {
        if let Err(err) = recv.push_chunk(c) {
            trailer_err = Some(err);
            break;
        }
    }
    let err = trailer_err.expect("corrupted trailer checksum must be rejected");
    assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    assert!(
        err.to_string().contains("trailer"),
        "unexpected error message: {err}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn graceful_leader_step_down_hands_off_cleanly() {
    let cluster_uuid = uuid_from_u64(0x57E9_D001);
    let (_router, nodes, leader_idx) = boot_three_node_cluster(cluster_uuid, "step-down").await;
    let old_leader = Arc::clone(&nodes[leader_idx].0);

    // Commit one write so all peers have active replication logs.
    old_leader
        .apply_delta(make_create_index_delta(0))
        .await
        .expect("create initial index");

    let outcome = old_leader
        .graceful_step_down(Duration::from_secs(30))
        .await
        .expect("graceful_step_down should succeed");

    assert_eq!(outcome.previous_leader_id, old_leader.node_id());
    assert_ne!(outcome.new_leader_id, old_leader.node_id());
    assert!(
        outcome.handoff_latency < Duration::from_millis(500),
        "leader handoff took too long: {:?}",
        outcome.handoff_latency
    );

    println!(
        "graceful_step_down handoff: {} -> {} in {:.2} ms",
        outcome.previous_leader_id,
        outcome.new_leader_id,
        outcome.handoff_latency.as_secs_f64() * 1000.0
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn bootstrap_discovery_initializes_once_and_refuses_double_bootstrap() {
    // Validation checks.
    let empty_mgr = ClusterBootstrapConfig::new(vec!["127.0.0.1:9401".to_owned()], vec![]);
    assert!(empty_mgr.validate().is_err());

    let empty_seed = ClusterBootstrapConfig::new(vec![], vec!["cm-1".to_owned()]);
    assert!(empty_seed.validate().is_err());

    let dup_mgr = ClusterBootstrapConfig::new(
        vec!["127.0.0.1:9401".to_owned()],
        vec!["cm-1".to_owned(), "cm-1".to_owned()],
    );
    assert!(dup_mgr.validate().is_err());

    let bootstrap_cfg = ClusterBootstrapConfig::new(
        vec![
            "127.0.0.1:9401".to_owned(),
            "127.0.0.1:9402".to_owned(),
            "127.0.0.1:9403".to_owned(),
        ],
        vec!["cm-2".to_owned(), "cm-1".to_owned(), "cm-3".to_owned()],
    );
    bootstrap_cfg.validate().expect("valid bootstrap config");
    assert_eq!(bootstrap_cfg.bootstrap_initiator(), Some("cm-1"));

    let cluster_uuid = uuid_from_u64(0xB007_5749);
    let cluster_name = "bootstrap-test";
    let router = LocalClusterRouter::new();
    let raft_cfg = test_raft_config(cluster_name);

    let mut nodes = Vec::new();
    let mut initial_members = BTreeMap::new();
    for id in 1u64..=3 {
        let storage = Arc::new(SimStorageIo::new());
        let dir = PathBuf::from(format!("/bootstrap-node-{id}"));
        let node = boot_node(
            &router,
            storage,
            dir,
            id,
            cluster_uuid,
            cluster_name,
            Arc::clone(&raft_cfg),
        )
        .await;
        initial_members.insert(
            id,
            QuorixRaftNode::new(
                id,
                format!("127.0.0.1:{}", 9300 + id),
                format!("127.0.0.1:{}", 9400 + id),
            ),
        );
        nodes.push(node);
    }

    // Non-seed node does not initialize the cluster.
    let action2 = bootstrap_cluster_node(
        &nodes[1].0,
        nodes[1].1.as_ref(),
        &nodes[1].2,
        &bootstrap_cfg,
        "cm-2",
        initial_members.clone(),
    )
    .await
    .expect("non-seed bootstrap check");
    assert_eq!(
        action2,
        BootstrapAction::AwaitSeedOrJoinAsLearner {
            initiator_node: "cm-1".to_owned(),
        }
    );

    // Deterministic seed node initializes the fresh 3-node cluster.
    let action1 = bootstrap_cluster_node(
        &nodes[0].0,
        nodes[0].1.as_ref(),
        &nodes[0].2,
        &bootstrap_cfg,
        "cm-1",
        initial_members.clone(),
    )
    .await
    .expect("seed bootstrap initialization");
    assert_eq!(
        action1,
        BootstrapAction::InitializedCluster {
            initial_voters: BTreeSet::from([1, 2, 3]),
        }
    );

    let leader_idx = wait_for_leader(&nodes, Duration::from_secs(60)).await;
    nodes[leader_idx]
        .0
        .apply_delta(make_create_index_delta(42))
        .await
        .expect("write after bootstrap");

    // Re-running bootstrap on a node with durable Raft state is a restart, not a second init.
    let again = bootstrap_cluster_node(
        &nodes[0].0,
        nodes[0].1.as_ref(),
        &nodes[0].2,
        &bootstrap_cfg,
        "cm-1",
        initial_members.clone(),
    )
    .await
    .expect("bootstrap rerun");
    assert_eq!(again, BootstrapAction::RecoveredExistingState);

    // The explicit freshness check still refuses.
    let double_err = ensure_fresh_for_bootstrap(nodes[0].1.as_ref(), &nodes[0].2)
        .await
        .expect_err("must refuse double-bootstrap when durable state exists");
    assert!(
        double_err.to_string().contains("double-bootstrap"),
        "unexpected error: {double_err}"
    );
}
