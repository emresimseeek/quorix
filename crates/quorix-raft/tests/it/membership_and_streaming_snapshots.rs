//! Integration tests:
//! - Learner-first Voter promotion & direct Voter rejection
//! - Graceful leader `step_down()` handoff
//! - Streaming index-chunk (`QSC1`) OpenRaft snapshots with incremental XXH3 verification
//! - Corrupted chunk & trailer rejection
//! - Bootstrap discovery & double-bootstrap protection

use std::collections::{BTreeMap, BTreeSet};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use openraft::type_config::alias::{CommittedLeaderIdOf, StoredMembershipOf};
use openraft::type_config::async_runtime::WatchReceiver;
use openraft::vote::RaftLeaderId;
use openraft::{Config, LogId, Membership, SnapshotPolicy};
use quorix_common::{
    ClusterStateDelta, IndexAllocation, IndexMapping, IndexMetadata, IndexSettings, IndexUuid,
    MetadataStore, PrimaryTerm, ShardId, ShardRouting, ShardState,
};
use quorix_raft::{
    BootstrapAction, ClusterBootstrapConfig, DEFAULT_INDICES_PER_CHUNK, QuorixRaftNode,
    QuorixRaftStateMachine, QuorixRaftTypeConfig, SNAPSHOT_FILENAME, SerializableClusterState,
    SnapshotChunk, SnapshotChunkReceiver, SnapshotChunkSender, SnapshotStreamConfig,
    bootstrap_cluster_node, check_snapshot_placement_version, ensure_fresh_for_bootstrap,
};
use quorix_storage::{
    AlignedBuf, OpenFlags, PAGE_SIZE, RandomReadWrite, SimStorageIo, StorageIo, SyncMode,
};

use crate::support::{
    HANG_LIMIT, Router, base_config, boot_three_node_cluster_with, elect, last_log_index,
    open_node, raft_config, uuid_from_u64, wait_applied,
};

const PEAK_BUFFER_LIMIT_BYTES: usize = 32 * 1024 * 1024;

pub(crate) fn snapshot_config(cluster_name: &str) -> Arc<Config> {
    raft_config(Config {
        snapshot_policy: SnapshotPolicy::LogsSinceLast(200),
        max_in_snapshot_log_to_keep: 0,
        purge_batch_size: 1,
        ..base_config(cluster_name)
    })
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
        shard_allocations: Vec::new(),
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
        primary_terms: Vec::new(),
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
        placement_version: 0,
    }
}

pub(crate) async fn write_sim_file(storage: &SimStorageIo, path: &Path, data: &[u8]) {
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

#[test]
fn a_snapshot_with_a_placement_version_has_the_other_magic_and_reads_back() {
    let mut cluster_state = make_cluster_state(uuid_from_u64(7), "placed", 3);
    for (version, magic) in [(0, b"QSC1"), (1, b"QSC2"), (2, b"QSC2")] {
        cluster_state.placement_version = version;
        let (bytes, _) = SnapshotChunkSender::from_parts(
            "placed".to_owned(),
            None,
            &StoredMembershipOf::<QuorixRaftTypeConfig>::default(),
            &BTreeMap::new(),
            1,
            Some(&cluster_state),
            SnapshotStreamConfig::default(),
        )
        .expect("sender")
        .encode_all_framed()
        .expect("encodes");
        assert_eq!(&bytes[..4], magic);
        let (read, _) =
            SnapshotChunkReceiver::decode_framed_stream(&bytes, SnapshotStreamConfig::default())
                .expect("reads");
        assert_eq!(
            read.cluster_state.map(|state| state.placement_version),
            Some(version)
        );
    }
}

#[tokio::test]
async fn a_snapshot_of_a_later_placement_version_is_not_opened() {
    let mut cluster_state = make_cluster_state(uuid_from_u64(8), "later", 1);
    cluster_state.placement_version =
        quorix_common::reported_placement_version(quorix_common::SPLIT_INDICES_ENABLED) + 1;
    let (bytes, _) = SnapshotChunkSender::from_parts(
        "later".to_owned(),
        None,
        &StoredMembershipOf::<QuorixRaftTypeConfig>::default(),
        &BTreeMap::new(),
        1,
        Some(&cluster_state),
        SnapshotStreamConfig::default(),
    )
    .expect("sender")
    .encode_all_framed()
    .expect("encodes");
    let storage = Arc::new(SimStorageIo::new());
    let dir = PathBuf::from("/later");
    storage.create_dir_all(&dir).expect("create_dir_all");
    write_sim_file(storage.as_ref(), &dir.join(SNAPSHOT_FILENAME), &bytes).await;
    let refused = QuorixRaftStateMachine::open(storage, dir)
        .await
        .err()
        .expect("refused");
    assert!(
        refused.to_string().contains("placement version"),
        "{refused}"
    );
}

#[tokio::test]
async fn a_snapshot_with_marker_two_is_refused_by_a_binary_that_knows_one() {
    let mut cluster_state = make_cluster_state(uuid_from_u64(9), "shards", 1);
    cluster_state.placement_version = quorix_common::SHARD_PLACEMENT_VERSION;
    cluster_state.indices[0].settings = IndexSettings::new(2, 0);
    cluster_state.indices[0].shard_allocations = vec![IndexAllocation {
        primary_term: 3,
        ..IndexAllocation::default()
    }];
    let (bytes, _) = SnapshotChunkSender::from_parts(
        "shards".to_owned(),
        None,
        &StoredMembershipOf::<QuorixRaftTypeConfig>::default(),
        &BTreeMap::new(),
        1,
        Some(&cluster_state),
        SnapshotStreamConfig::default(),
    )
    .expect("sender")
    .encode_all_framed()
    .expect("encodes");

    let refused = check_snapshot_placement_version(&bytes, quorix_common::PLACEMENT_VERSION)
        .expect_err("marker 2 must be refused when max known is 1");
    assert!(
        refused.to_string().contains("placement version [2]"),
        "{refused}"
    );
    assert!(refused.to_string().contains("[1]"), "{refused}");

    let storage = Arc::new(SimStorageIo::new());
    let dir = PathBuf::from("/shards-v2");
    storage.create_dir_all(&dir).expect("create_dir_all");
    write_sim_file(storage.as_ref(), &dir.join(SNAPSHOT_FILENAME), &bytes).await;

    // A binary limited to placement version 1 refuses marker 2.
    let refused_open = QuorixRaftStateMachine::open_with_max_placement_version(
        Arc::clone(&storage),
        dir.clone(),
        uuid_from_u64(9),
        "shards",
        quorix_common::PLACEMENT_VERSION,
    )
    .await
    .err()
    .expect("limit-1 binary must refuse marker 2");
    assert!(
        refused_open.to_string().contains("placement version [2]"),
        "{refused_open}"
    );

    // Default open supports placement version 2, so it opens marker 2 and preserves shard_allocations.
    let opened = QuorixRaftStateMachine::open(Arc::clone(&storage), dir.clone())
        .await
        .expect("default binary opens marker 2")
        .current_state();
    assert_eq!(
        opened.placement_version,
        quorix_common::SHARD_PLACEMENT_VERSION
    );
    let idx = opened.index_by_name("idx-00000").expect("index");
    assert_eq!(idx.shard_allocations.len(), 1);
    assert_eq!(idx.shard_allocations[0].primary_term, 3);

    // A marker above the explicit limit (3 > 2) is refused too.
    cluster_state.placement_version = quorix_common::SHARD_PLACEMENT_VERSION + 1;
    let (v3_bytes, _) = SnapshotChunkSender::from_parts(
        "shards-v3".to_owned(),
        None,
        &StoredMembershipOf::<QuorixRaftTypeConfig>::default(),
        &BTreeMap::new(),
        1,
        Some(&cluster_state),
        SnapshotStreamConfig::default(),
    )
    .expect("sender")
    .encode_all_framed()
    .expect("encodes");
    let v3_dir = PathBuf::from("/shards-v3");
    storage.create_dir_all(&v3_dir).expect("create_dir_all");
    write_sim_file(storage.as_ref(), &v3_dir.join(SNAPSHOT_FILENAME), &v3_bytes).await;
    let refused_v3 = QuorixRaftStateMachine::open_with_max_placement_version(
        storage,
        v3_dir,
        uuid_from_u64(9),
        "shards-v3",
        quorix_common::SHARD_PLACEMENT_VERSION,
    )
    .await
    .err()
    .expect("limit 2 must refuse marker 3");
    assert!(
        refused_v3.to_string().contains("placement version [3]"),
        "{refused_v3}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn learner_first_join_with_5000_index_streaming_snapshot() {
    let cluster_uuid = uuid_from_u64(0xC105_7E20);
    let cluster_name = "stream-5000";
    let router = Router::new();
    let config = snapshot_config(cluster_name);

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
        let node = open_node(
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
    elect(&nodes[1].0).await;
    let leader_idx = 1;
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
    let node4 = open_node(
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
        .join_cluster_manager(4, node4_info, HANG_LIMIT)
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

    // Node 4 applies everything the leader has, then serves the exact 5,000-index state.
    wait_applied([&node4.0], last_log_index(&leader)).await;
    assert_eq!(node4.0.current_state().index_count(), 5_000);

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
    let (_router, nodes, leader_idx) =
        boot_three_node_cluster_with(cluster_uuid, "step-down", snapshot_config("step-down")).await;
    let old_leader = Arc::clone(&nodes[leader_idx].0);

    // Commit one write so all peers have active replication logs.
    old_leader
        .apply_delta(make_create_index_delta(0))
        .await
        .expect("create initial index");

    let outcome = old_leader
        .graceful_step_down(HANG_LIMIT)
        .await
        .expect("graceful_step_down should succeed");

    assert_eq!(outcome.previous_leader_id, old_leader.node_id());
    assert_ne!(outcome.new_leader_id, old_leader.node_id());
    // The peer that took over accepts writes.
    let new_leader = nodes
        .iter()
        .find(|(store, _, _)| store.node_id() == outcome.new_leader_id)
        .expect("new leader is one of the nodes");
    // Waiting for `current_leader` alone only checks that the vote is committed; OpenRaft rejects
    // `client_write` with an empty `ForwardToLeader` (`LeaseExpired`) until a quorum acknowledges
    // the leader.
    new_leader
        .0
        .raft()
        .wait(Some(HANG_LIMIT))
        .leader_with_quorum_acked(None, "the new leader has a quorum-acknowledged lease")
        .await
        .expect("the new leader takes over");
    new_leader
        .0
        .apply_delta(make_create_index_delta(1))
        .await
        .expect("write through the new leader");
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
    let router = Router::new();
    let raft_cfg = snapshot_config(cluster_name);

    let mut nodes = Vec::new();
    let mut initial_members = BTreeMap::new();
    for id in 1u64..=3 {
        let storage = Arc::new(SimStorageIo::new());
        let dir = PathBuf::from(format!("/bootstrap-node-{id}"));
        let node = open_node(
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

    elect(&nodes[0].0).await;
    let leader_idx = 0;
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

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn large_header_and_index_mapping_snapshot_restart_and_replicate() {
    use openraft::storage::{RaftSnapshotBuilder, RaftStateMachine};
    use quorix_raft::snapshot_stream::MAX_SINGLE_FRAME_BYTES;

    let cluster_uuid = uuid_from_u64(0xF4_51A9);
    let cluster_name = "large-snap-test";
    let five_mib = 5 * 1024 * 1024;
    let big_value = "a".repeat(five_mib);

    // 1. 5 MiB header (via cluster state `custom` map): build, open existing snapshot, restart,
    //    and replicate to a follower state machine.
    let dir_hdr = PathBuf::from("/f4-header");
    let storage_hdr = Arc::new(SimStorageIo::new());
    storage_hdr
        .create_dir_all(&dir_hdr)
        .expect("create_dir_all");
    let mut leader_hdr = QuorixRaftStateMachine::open_with_cluster(
        Arc::clone(&storage_hdr),
        dir_hdr.clone(),
        cluster_uuid,
        cluster_name,
    )
    .await
    .expect("open leader hdr");

    let mut hdr_state = make_cluster_state(cluster_uuid, cluster_name, 1);
    hdr_state
        .custom
        .insert("large_policy".to_owned(), big_value.clone());
    let hdr_log = LogId::new(CommittedLeaderIdOf::<QuorixRaftTypeConfig>::new(1, 1), 10);
    let (hdr_bytes, _) = SnapshotChunkSender::from_parts(
        "f4-hdr-old".to_owned(),
        Some(hdr_log),
        &StoredMembershipOf::<QuorixRaftTypeConfig>::default(),
        &BTreeMap::new(),
        10,
        Some(&hdr_state),
        SnapshotStreamConfig::default(),
    )
    .expect("sender for 5 MiB header")
    .encode_all_framed()
    .expect("encode 5 MiB header");
    assert!(hdr_bytes.len() > five_mib);

    // Persist directly to simulate an old 1.3.0 data directory whose header exceeded 2 MiB.
    storage_hdr
        .create_dir_all(&dir_hdr)
        .expect("create_dir_all");
    write_sim_file(
        storage_hdr.as_ref(),
        &dir_hdr.join(SNAPSHOT_FILENAME),
        &hdr_bytes,
    )
    .await;
    let mut reopened_hdr = QuorixRaftStateMachine::open_with_cluster(
        Arc::clone(&storage_hdr),
        dir_hdr.clone(),
        cluster_uuid,
        cluster_name,
    )
    .await
    .expect("reopen old 5 MiB header snapshot");
    assert_eq!(
        reopened_hdr
            .current_state()
            .custom
            .get("large_policy")
            .map(|s| s.as_str()),
        Some(big_value.as_str())
    );
    // Rebuild (exercises decode-before-replace) and replicate to a follower.
    let built_hdr = reopened_hdr
        .get_snapshot_builder()
        .await
        .build_snapshot()
        .await
        .expect("build 5 MiB header snapshot");
    let follower_hdr_storage = Arc::new(SimStorageIo::new());
    let follower_hdr_dir = PathBuf::from("/f4-hdr-follower");
    follower_hdr_storage
        .create_dir_all(&follower_hdr_dir)
        .expect("create_dir_all");
    let mut follower_hdr = QuorixRaftStateMachine::open_with_cluster(
        follower_hdr_storage,
        follower_hdr_dir,
        cluster_uuid,
        cluster_name,
    )
    .await
    .expect("open follower hdr");
    follower_hdr
        .install_snapshot(&built_hdr.meta, built_hdr.snapshot)
        .await
        .expect("follower installs 5 MiB header snapshot");
    assert_eq!(
        follower_hdr
            .current_state()
            .custom
            .get("large_policy")
            .map(|s| s.as_str()),
        Some(big_value.as_str())
    );
    let _ = &mut leader_hdr;

    // 2. Single index with a 5 MiB mapping: build, restart, and replicate to a follower.
    let mut idx_state = make_cluster_state(cluster_uuid, cluster_name, 1);
    let big_meta_json = format!(r#"{{"pad":"{}"}}"#, "m".repeat(five_mib));
    idx_state.indices[0].mapping = IndexMapping {
        meta_json: Some(big_meta_json.clone()),
        ..IndexMapping::default()
    };
    let idx_log = LogId::new(CommittedLeaderIdOf::<QuorixRaftTypeConfig>::new(1, 1), 11);
    let (idx_bytes, _) = SnapshotChunkSender::from_parts(
        "f4-idx".to_owned(),
        Some(idx_log),
        &StoredMembershipOf::<QuorixRaftTypeConfig>::default(),
        &BTreeMap::new(),
        11,
        Some(&idx_state),
        SnapshotStreamConfig::default(),
    )
    .expect("sender for 5 MiB index")
    .encode_all_framed()
    .expect("encode 5 MiB index");
    assert!(idx_bytes.len() > five_mib);

    let dir_idx = PathBuf::from("/f4-index");
    let storage_idx = Arc::new(SimStorageIo::new());
    storage_idx
        .create_dir_all(&dir_idx)
        .expect("create_dir_all");
    let mut leader_idx = QuorixRaftStateMachine::open_with_cluster(
        Arc::clone(&storage_idx),
        dir_idx.clone(),
        cluster_uuid,
        cluster_name,
    )
    .await
    .expect("open leader idx");
    leader_idx
        .install_snapshot(
            &openraft::storage::SnapshotMeta {
                last_log_id: Some(idx_log),
                last_membership: StoredMembershipOf::<QuorixRaftTypeConfig>::default(),
            },
            io::Cursor::new(idx_bytes),
        )
        .await
        .expect("install 5 MiB index snapshot");
    let built_idx = leader_idx
        .get_snapshot_builder()
        .await
        .build_snapshot()
        .await
        .expect("build 5 MiB index snapshot");
    let reopened_idx = QuorixRaftStateMachine::open_with_cluster(
        Arc::clone(&storage_idx),
        dir_idx,
        cluster_uuid,
        cluster_name,
    )
    .await
    .expect("reopen 5 MiB index snapshot");
    assert_eq!(
        reopened_idx
            .current_state()
            .indices
            .values()
            .next()
            .and_then(|m| m.mapping.meta_json.as_deref()),
        Some(big_meta_json.as_str())
    );
    let follower_idx_storage = Arc::new(SimStorageIo::new());
    let follower_idx_dir = PathBuf::from("/f4-idx-follower");
    follower_idx_storage
        .create_dir_all(&follower_idx_dir)
        .expect("create_dir_all");
    let mut follower_idx = QuorixRaftStateMachine::open_with_cluster(
        follower_idx_storage,
        follower_idx_dir,
        cluster_uuid,
        cluster_name,
    )
    .await
    .expect("open follower idx");
    follower_idx
        .install_snapshot(&built_idx.meta, built_idx.snapshot)
        .await
        .expect("follower installs 5 MiB index snapshot");
    assert_eq!(
        follower_idx
            .current_state()
            .indices
            .values()
            .next()
            .and_then(|m| m.mapping.meta_json.as_deref()),
        Some(big_meta_json.as_str())
    );

    // 3. Untrusted header.total_indices = u64::MAX must not OOM or abort.
    let fake_header = quorix_raft::SnapshotHeaderChunk {
        snapshot_id: "bogus".to_owned(),
        last_log_id: b"null".to_vec(),
        effective_membership: serde_json::to_vec(
            &StoredMembershipOf::<QuorixRaftTypeConfig>::default(),
        )
        .unwrap(),
        total_indices: u64::MAX,
        total_chunks: 0,
        sm_version: 0,
        kv_data: serde_json::to_vec(&BTreeMap::<String, Vec<u8>>::new()).unwrap(),
        has_cluster_state: false,
        cluster_uuid: Vec::new(),
        cluster_name: String::new(),
        state_version: 0,
        cluster_version: 0,
        security_epoch: 0,
        component_templates: Vec::new(),
        index_templates: Vec::new(),
        legacy_templates: Vec::new(),
        aliases: Vec::new(),
        data_streams: Vec::new(),
        ingest_pipelines: Vec::new(),
        custom: Vec::new(),
        nodes: Vec::new(),
        data_order: Vec::new(),
        placement_version: 0,
    };
    let mut recv = SnapshotChunkReceiver::new(SnapshotStreamConfig::default()).expect("receiver");
    recv.push_chunk(SnapshotChunk::Header(Box::new(fake_header)))
        .expect("header accepted without huge preallocation");
    let err = recv.finish().expect_err("truncated stream must fail");
    assert_eq!(err.kind(), io::ErrorKind::InvalidData);

    // 4. Writer rejects a header above MAX_SINGLE_FRAME_BYTES with the same limit as the reader.
    let mut too_big_state = make_cluster_state(cluster_uuid, cluster_name, 0);
    too_big_state
        .custom
        .insert("huge".to_owned(), "x".repeat(MAX_SINGLE_FRAME_BYTES));
    let err = SnapshotChunkSender::from_parts(
        "too-big".to_owned(),
        None,
        &StoredMembershipOf::<QuorixRaftTypeConfig>::default(),
        &BTreeMap::new(),
        1,
        Some(&too_big_state),
        SnapshotStreamConfig::default(),
    )
    .expect("sender")
    .next_chunk()
    .expect_err("oversized header must be rejected on write");
    assert_eq!(err.kind(), io::ErrorKind::InvalidData);
}
