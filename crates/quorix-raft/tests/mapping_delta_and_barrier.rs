//! Integration tests for canonical doc-group-atomic `PutMappingDelta` and the Plane 2
//! `mapping_version` replica barrier.

use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use openraft::Config;
use openraft::type_config::async_runtime::WatchReceiver;
use quorix_common::{
    ClusterStateDelta, FieldType, IndexMapping, IndexSettings, IndexUuid, MetadataStore,
    QuorixError,
};
use quorix_raft::{
    CanonicalPutMappingDelta, DocMappingGroup, FieldMappingEntry, GroupApplyOutcome,
    LocalClusterRouter, OpenRaftMetadataStore, Plane2ReplicaWalApplier, Plane2WalFrame,
    QuorixRaftNode, RaftCommand,
};
use quorix_storage::SimStorageIo;

fn test_raft_config(cluster_name: &str) -> Arc<Config> {
    Arc::new(
        Config {
            cluster_name: cluster_name.to_owned(),
            heartbeat_interval: 50,
            // No test here waits for an election, so a busy machine must not start one: the node that
            // initializes the cluster is elected at once and stays the leader.
            election_timeout_min: 30_000,
            election_timeout_max: 60_000,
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

type ClusterNode = (
    Arc<OpenRaftMetadataStore<SimStorageIo>>,
    Arc<SimStorageIo>,
    PathBuf,
);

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
        let dir = PathBuf::from(format!("/raft-mapping-node-{id}"));
        storage.create_dir_all(&dir).expect("create_dir_all");

        let store = Arc::new(
            OpenRaftMetadataStore::open(
                Arc::clone(&storage),
                dir.clone(),
                id,
                cluster_uuid,
                cluster_name,
                Arc::clone(&config),
                router.factory(),
            )
            .await
            .expect("open OpenRaftMetadataStore"),
        );
        router
            .register(id, store.raft().clone(), store.leader_contact_handle())
            .await;
        membership.insert(
            id,
            QuorixRaftNode::new(
                id,
                format!("127.0.0.1:{}", 19300 + id),
                format!("127.0.0.1:{}", 19400 + id),
            ),
        );
        nodes.push((store, storage, dir));
    }

    nodes[0]
        .0
        .raft()
        .initialize(membership)
        .await
        .expect("initialize 3-node cluster");

    let leader_idx = wait_for_leader(&nodes, Duration::from_secs(5)).await;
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
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

async fn wait_for_index_mapping_version(
    nodes: &[ClusterNode],
    index_name: &str,
    expected_version: u64,
    timeout: Duration,
) {
    for (store, _, _) in nodes {
        let observed = store
            .wait_for_mapping_version(index_name, expected_version, timeout)
            .await
            .unwrap_or_else(|err| {
                panic!(
                    "node {} failed waiting for {index_name} mapping_version >= {expected_version}: {err}",
                    store.node_id()
                )
            });
        assert!(observed >= expected_version);
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn bulk_atomic_partial_apply_leaks_zero_phantom_fields_across_three_nodes() {
    let (_router, nodes, leader_idx) =
        boot_three_node_cluster(uuid_from_u64(3101), "bulk-cluster").await;
    let leader = Arc::clone(&nodes[leader_idx].0);

    let index_name = "events-2026";
    let idx_uuid = uuid_from_u64(1);
    leader
        .apply_delta(ClusterStateDelta::CreateIndex {
            uuid: idx_uuid,
            name: index_name.to_owned(),
            settings: IndexSettings::default(),
            mapping: IndexMapping::default(),
            shards: Vec::new(),
        })
        .await
        .expect("CreateIndex");

    // Seed `status` as `long` so doc-bad conflicts with the committed schema.
    let seed = CanonicalPutMappingDelta::new(
        index_name,
        vec![
            DocMappingGroup::new(
                "seed-doc",
                0,
                vec![FieldMappingEntry::new("status", "long")],
            )
            .expect("seed group"),
        ],
    )
    .expect("seed delta");
    let seed_result = leader.apply_mapping_groups(seed).await.expect("seed apply");
    assert_eq!(seed_result.new_mapping_version, 2);

    // Submit 11 groups: 10 valid docs + 1 bad doc with 3 brand-new fields AND 1 conflicting field.
    let mut groups = Vec::with_capacity(11);
    for i in 0..5u32 {
        groups.push(
            DocMappingGroup::new(
                format!("valid-{i}"),
                i,
                vec![FieldMappingEntry::new(
                    format!("valid_field_{i}"),
                    "keyword",
                )],
            )
            .expect("valid group"),
        );
    }
    groups.push(
        DocMappingGroup::new(
            "doc-conflict",
            5,
            vec![
                FieldMappingEntry::new("phantom_alpha", "text"),
                FieldMappingEntry::new("phantom_beta", "double"),
                FieldMappingEntry::new("phantom_gamma", "boolean"),
                FieldMappingEntry::new("status", "text"), // conflicts with committed `long`
            ],
        )
        .expect("conflict group"),
    );
    for i in 6..11u32 {
        groups.push(
            DocMappingGroup::new(
                format!("valid-{i}"),
                i,
                vec![FieldMappingEntry::new(format!("valid_field_{i}"), "long")],
            )
            .expect("valid group"),
        );
    }

    let delta = CanonicalPutMappingDelta::new(index_name, groups).expect("canonical delta");
    let batch_result = leader
        .apply_mapping_groups(delta)
        .await
        .expect("apply 11 groups");

    let committed_count = batch_result
        .outcomes
        .iter()
        .filter(|o| matches!(o, GroupApplyOutcome::Committed { .. }))
        .count();
    let rejected_count = batch_result
        .outcomes
        .iter()
        .filter(
            |o| matches!(o, GroupApplyOutcome::Rejected { doc_id, .. } if doc_id == "doc-conflict"),
        )
        .count();

    assert_eq!(batch_result.outcomes.len(), 11);
    assert_eq!(committed_count, 10);
    assert_eq!(rejected_count, 1);
    // Initial version (1) + seed (1) + 10 committed groups = 12.
    assert_eq!(batch_result.new_mapping_version, 12);

    wait_for_index_mapping_version(&nodes, index_name, 12, Duration::from_secs(5)).await;

    let mut expected_fields: Vec<String> = (0..5)
        .map(|i| format!("valid_field_{i}"))
        .chain((6..11).map(|i| format!("valid_field_{i}")))
        .chain(std::iter::once("status".to_owned()))
        .collect();
    expected_fields.sort();

    for (store, _, _) in &nodes {
        let state = store.current_state();
        let meta = state
            .indices_by_name
            .get(index_name)
            .and_then(|uuid| state.indices.get(uuid))
            .expect("index exists on replica");

        assert_eq!(meta.mapping.version, 12);
        assert_eq!(
            meta.mapping.fields.get("status").map(|f| f.field_type),
            Some(FieldType::Long)
        );
        // Zero phantom fields leaked from the rejected doc!
        for phantom in ["phantom_alpha", "phantom_beta", "phantom_gamma"] {
            assert!(
                !meta.mapping.fields.contains_key(phantom),
                "phantom field '{phantom}' leaked on node {}",
                store.node_id()
            );
        }
        let mut actual_fields: Vec<String> = meta.mapping.fields.keys().cloned().collect();
        actual_fields.sort();
        assert_eq!(actual_fields, expected_fields);
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn total_fields_limit_rejects_overflowing_group_atomically() {
    let (_router, nodes, leader_idx) =
        boot_three_node_cluster(uuid_from_u64(3102), "limit-cluster").await;
    let leader = Arc::clone(&nodes[leader_idx].0);

    let index_name = "capped-index";
    let settings = IndexSettings {
        total_fields_limit: 5,
        ..IndexSettings::default()
    };
    leader
        .apply_delta(ClusterStateDelta::CreateIndex {
            uuid: uuid_from_u64(2),
            name: index_name.to_owned(),
            settings,
            mapping: IndexMapping::default(),
            shards: Vec::new(),
        })
        .await
        .expect("CreateIndex");

    // Seed 2 fields (total = 2 / 5).
    let seed = CanonicalPutMappingDelta::new(
        index_name,
        vec![
            DocMappingGroup::new(
                "seed",
                0,
                vec![
                    FieldMappingEntry::new("base_a", "keyword"),
                    FieldMappingEntry::new("base_b", "long"),
                ],
            )
            .expect("seed group"),
        ],
    )
    .expect("seed delta");
    leader.apply_mapping_groups(seed).await.expect("seed");

    // Group 0 adds 4 fields (would reach 6 > 5 -> rejected atomically!).
    // Group 1 adds 2 fields (reaches 4 <= 5 -> commits!).
    let delta = CanonicalPutMappingDelta::new(
        index_name,
        vec![
            DocMappingGroup::new(
                "too-big",
                0,
                vec![
                    FieldMappingEntry::new("over_1", "keyword"),
                    FieldMappingEntry::new("over_2", "keyword"),
                    FieldMappingEntry::new("over_3", "keyword"),
                    FieldMappingEntry::new("over_4", "keyword"),
                ],
            )
            .expect("too-big group"),
            DocMappingGroup::new(
                "fits-cleanly",
                1,
                vec![
                    FieldMappingEntry::new("fit_1", "text"),
                    FieldMappingEntry::new("fit_2", "boolean"),
                ],
            )
            .expect("fits group"),
        ],
    )
    .expect("delta");

    let result = leader.apply_mapping_groups(delta).await.expect("apply");
    assert_eq!(result.outcomes.len(), 2);
    assert!(matches!(
        &result.outcomes[0],
        GroupApplyOutcome::Rejected { doc_id, reason, .. }
            if doc_id == "too-big" && reason.contains("limit of total fields [5] has been exceeded")
    ));
    assert!(matches!(
        &result.outcomes[1],
        GroupApplyOutcome::Committed { doc_id, fields_added: 2, .. }
            if doc_id == "fits-cleanly"
    ));
    assert_eq!(result.new_mapping_version, 3);

    wait_for_index_mapping_version(&nodes, index_name, 3, Duration::from_secs(5)).await;

    for (store, _, _) in &nodes {
        let state = store.current_state();
        let meta = state
            .indices_by_name
            .get(index_name)
            .and_then(|uuid| state.indices.get(uuid))
            .expect("index exists");
        assert_eq!(meta.mapping.total_field_count(), 4);
        for leaked in ["over_1", "over_2", "over_3", "over_4"] {
            assert!(!meta.mapping.fields.contains_key(leaked));
        }
        assert!(meta.mapping.fields.contains_key("fit_1"));
        assert!(meta.mapping.fields.contains_key("fit_2"));
    }
}

#[test]
fn canonical_put_mapping_delta_is_byte_identical_across_input_orderings() {
    let mut map_a: HashMap<&str, &str> = HashMap::new();
    map_a.insert("zeta", "text");
    map_a.insert("alpha", "keyword");
    map_a.insert("mu", "long");

    let attrs_a = vec![("ignore_above", "256"), ("doc_values", "true")];
    let attrs_b = vec![("doc_values", "true"), ("ignore_above", "256")];

    let group_1a = DocMappingGroup::new(
        "doc-1",
        0,
        vec![
            FieldMappingEntry::new("zeta", "text"),
            FieldMappingEntry::new("alpha", "keyword").with_attributes(attrs_a),
            FieldMappingEntry::new("mu", "long"),
            // Exact duplicate should be deduplicated cleanly.
            FieldMappingEntry::new("mu", "long"),
        ],
    )
    .expect("group 1a");
    let group_2a = DocMappingGroup::from_field_map("doc-2", 1, map_a).expect("group 2a");

    let group_1b = DocMappingGroup::new(
        "doc-1",
        0,
        vec![
            FieldMappingEntry::new("mu", "long"),
            FieldMappingEntry::new("alpha", "keyword").with_attributes(attrs_b),
            FieldMappingEntry::new("zeta", "text"),
        ],
    )
    .expect("group 1b");
    let group_2b = DocMappingGroup::new(
        "doc-2",
        1,
        vec![
            FieldMappingEntry::new("alpha", "keyword"),
            FieldMappingEntry::new("mu", "long"),
            FieldMappingEntry::new("zeta", "text"),
        ],
    )
    .expect("group 2b");

    // Deliberately reversed group insertion order.
    let delta_a =
        CanonicalPutMappingDelta::new("orders", vec![group_2a, group_1a]).expect("delta_a");
    let delta_b =
        CanonicalPutMappingDelta::new("orders", vec![group_1b, group_2b]).expect("delta_b");

    let bytes_a = delta_a.encode_proto();
    let bytes_b = delta_b.encode_proto();
    assert_eq!(
        bytes_a, bytes_b,
        "canonical protobuf bytes must be bit-identical"
    );

    let decoded = CanonicalPutMappingDelta::decode_proto(&bytes_a).expect("decode_proto");
    assert_eq!(decoded, delta_a);

    // RaftCommand protobuf round-trip for PutMappingGroups.
    let cmd = RaftCommand::PutMappingGroups(delta_a);
    let cmd_bytes = cmd.encode_proto();
    let cmd_decoded = RaftCommand::decode_proto(&cmd_bytes).expect("decode RaftCommand");
    assert_eq!(cmd_decoded, cmd);

    // Intra-group conflicting field types are rejected cleanly at construction time.
    let err = DocMappingGroup::new(
        "bad-doc",
        0,
        vec![
            FieldMappingEntry::new("price", "long"),
            FieldMappingEntry::new("price", "text"),
        ],
    )
    .expect_err("intra-group conflict must be rejected");
    assert!(
        matches!(err, QuorixError::IllegalArgument { .. }),
        "expected IllegalArgument, got {err:?}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn plane2_wal_frame_waits_on_mapping_version_barrier_and_times_out_when_missing() {
    let (_router, nodes, leader_idx) =
        boot_three_node_cluster(uuid_from_u64(3103), "barrier-cluster").await;
    let leader = Arc::clone(&nodes[leader_idx].0);
    let follower_idx = (leader_idx + 1) % nodes.len();
    let follower = Arc::clone(&nodes[follower_idx].0);

    let index_name = "metrics";
    leader
        .apply_delta(ClusterStateDelta::CreateIndex {
            uuid: uuid_from_u64(3),
            name: index_name.to_owned(),
            settings: IndexSettings::default(),
            mapping: IndexMapping::default(),
            shards: Vec::new(),
        })
        .await
        .expect("CreateIndex");

    // Ensure follower has seen initial index (mapping_version = 1).
    follower
        .wait_for_mapping_version(index_name, 1, Duration::from_secs(5))
        .await
        .expect("follower sees v1");

    // Deliver a Plane 2 WAL frame tagged with mapping_version = 2 BEFORE leader commits it.
    let mut frame_fields = BTreeMap::new();
    frame_fields.insert("cpu_pct".to_owned(), "double".to_owned());
    frame_fields.insert("host".to_owned(), "keyword".to_owned());
    let frame = Plane2WalFrame {
        index_name: index_name.to_owned(),
        doc_id: "wal-doc-42".to_owned(),
        required_mapping_version: 2,
        fields: frame_fields,
    };

    let applier = Plane2ReplicaWalApplier::new(Arc::clone(&follower));
    let mut apply_task =
        tokio::spawn(async move { applier.apply_frame(&frame, Duration::from_secs(5)).await });

    // Confirm the replica pauses cleanly instead of failing immediately with schema errors.
    tokio::time::sleep(Duration::from_millis(80)).await;
    assert!(
        !apply_task.is_finished(),
        "Plane 2 WAL frame must wait until Raft replicates mapping_version = 2"
    );

    // Commit the mapping change on the leader.
    let delta = CanonicalPutMappingDelta::new(
        index_name,
        vec![
            DocMappingGroup::new(
                "schema-v2",
                0,
                vec![
                    FieldMappingEntry::new("cpu_pct", "double"),
                    FieldMappingEntry::new("host", "keyword"),
                ],
            )
            .expect("group"),
        ],
    )
    .expect("delta");
    let res = leader.apply_mapping_groups(delta).await.expect("commit v2");
    assert_eq!(res.new_mapping_version, 2);

    // Replica must unblock and validate the frame with zero schema errors.
    let receipt = tokio::time::timeout(Duration::from_secs(5), &mut apply_task)
        .await
        .expect("task completes promptly")
        .expect("task join ok")
        .expect("Plane 2 WAL frame applies cleanly");
    assert_eq!(receipt.applied_mapping_version, 2);
    assert_eq!(receipt.verified_fields, 2);
    assert_eq!(receipt.doc_id, "wal-doc-42");

    // Verify timeout when a higher mapping_version never arrives.
    let err = follower
        .wait_for_mapping_version(index_name, 999, Duration::from_millis(80))
        .await
        .expect_err("must time out waiting for missing mapping_version");
    assert!(
        matches!(err, QuorixError::Timeout { .. }),
        "expected QuorixError::Timeout, got {err:?}"
    );
}
