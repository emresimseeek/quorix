//! Integration tests for [`OpenRaftMetadataStore`], coarse CoW [`CowClusterState`],
//! multi-node replication, `wait_for_security_epoch`, snapshot restart recovery, and the
//! 10,000-index CoW clone micro-benchmark.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use openraft::Config;
use openraft::type_config::async_runtime::WatchReceiver;
use quorix_common::{
    AliasAction, AliasDefinition, ClusterState, ClusterStateDelta, ComponentTemplate,
    DataStreamMetadata, DocMappingGroup, FieldMapping, FieldType, IndexMapping, IndexMetadata,
    IndexSettings, IndexSettingsUpdate, IndexTemplate, IndexUuid, IngestPipelineMetadata,
    LegacyIndexTemplate, MetadataStore, PutMappingDelta, ShardId, ShardRouting, ShardState,
    TemplateBody,
};
use quorix_raft::{CowClusterState, LocalClusterRouter, OpenRaftMetadataStore, QuorixRaftNode};
use quorix_storage::SimStorageIo;

fn test_raft_config(cluster_name: &str) -> Arc<Config> {
    Arc::new(
        Config {
            cluster_name: cluster_name.to_owned(),
            heartbeat_interval: 50,
            election_timeout_min: 150,
            election_timeout_max: 300,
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
        let dir = PathBuf::from(format!("/raft-node-{id}"));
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
                format!("127.0.0.1:{}", 9300 + id),
                format!("127.0.0.1:{}", 9400 + id),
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

async fn wait_for_state_version(nodes: &[ClusterNode], expected_version: u64, timeout: Duration) {
    let deadline = Instant::now() + timeout;
    loop {
        let all_caught_up = nodes
            .iter()
            .all(|(store, _, _)| store.current_state().state_version >= expected_version);
        if all_caught_up {
            return;
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for all nodes to reach state_version >= {expected_version}"
        );
        tokio::time::sleep(Duration::from_millis(15)).await;
    }
}

fn assert_cluster_states_equal(a: &ClusterState, b: &ClusterState) {
    assert_eq!(a.cluster_uuid, b.cluster_uuid);
    assert_eq!(a.cluster_name, b.cluster_name);
    assert_eq!(a.state_version, b.state_version);
    assert_eq!(a.cluster_version, b.cluster_version);
    assert_eq!(a.security_epoch, b.security_epoch);
    assert_eq!(a.indices, b.indices);
    assert_eq!(a.indices_by_name, b.indices_by_name);
    assert_eq!(a.component_templates, b.component_templates);
    assert_eq!(a.index_templates, b.index_templates);
    assert_eq!(a.legacy_templates, b.legacy_templates);
    assert_eq!(a.aliases, b.aliases);
    assert_eq!(a.data_streams, b.data_streams);
    assert_eq!(a.ingest_pipelines, b.ingest_pipelines);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn three_node_cluster_replicates_all_deltas_and_converges() {
    let cluster_uuid = uuid_from_u64(42);
    let (_router, nodes, leader_idx) =
        boot_three_node_cluster(cluster_uuid, "quorix-raft-test").await;

    let leader_dyn: Arc<dyn MetadataStore> =
        Arc::clone(&nodes[leader_idx].0) as Arc<dyn MetadataStore>;
    let follower_idx = (leader_idx + 1) % nodes.len();
    let follower_dyn: Arc<dyn MetadataStore> =
        Arc::clone(&nodes[follower_idx].0) as Arc<dyn MetadataStore>;

    // 1. Follower rejects writes with leader redirect info.
    let err = follower_dyn
        .apply_delta(ClusterStateDelta::AdvanceSecurityEpoch { new_epoch: None })
        .await
        .expect_err("follower must reject direct write");
    assert!(
        err.to_string().contains("not Raft leader"),
        "expected leader redirect error, got: {err}"
    );

    // 2. CreateIndex
    let idx_uuid = uuid_from_u64(100);
    let outcome = leader_dyn
        .apply_delta(ClusterStateDelta::CreateIndex {
            uuid: idx_uuid,
            name: "logs-main".to_owned(),
            settings: IndexSettings::default(),
            mapping: IndexMapping::default(),
            shards: Vec::new(),
        })
        .await
        .expect("CreateIndex");
    assert_eq!(outcome.state_version, 1);

    // 3. PutMappingDelta (one accepted group, one conflicting group rejected atomically)
    let valid_field = FieldMapping::new("message", FieldType::Text);
    let conflict_field = FieldMapping::new("message", FieldType::Long);
    let map_outcome = leader_dyn
        .apply_delta(ClusterStateDelta::PutMappingDelta(PutMappingDelta::new(
            idx_uuid,
            vec![
                DocMappingGroup::new(1, vec![valid_field]),
                DocMappingGroup::new(2, vec![conflict_field]),
            ],
        )))
        .await
        .expect("PutMappingDelta");
    assert_eq!(map_outcome.mapping_version, Some(2));
    assert_eq!(map_outcome.rejected_groups.len(), 1);
    assert_eq!(map_outcome.rejected_groups[0].doc_group_id, 2);

    // 4. UpdateSettings (replica count reconciliation)
    let settings_outcome = leader_dyn
        .apply_delta(ClusterStateDelta::UpdateSettings {
            index_uuid: idx_uuid,
            update: IndexSettingsUpdate {
                number_of_replicas: Some(2),
                refresh_interval_ms: Some(2500),
                ..Default::default()
            },
        })
        .await
        .expect("UpdateSettings");
    assert_eq!(settings_outcome.state_version, 3);

    // 5. Component, Composable Index, and Legacy Templates
    leader_dyn
        .apply_delta(ClusterStateDelta::PutComponentTemplate(ComponentTemplate {
            name: "comp-base".to_owned(),
            template: TemplateBody::default(),
            version: Some(1),
            meta_json: None,
            allow_auto_create: Some(true),
        }))
        .await
        .expect("PutComponentTemplate");
    leader_dyn
        .apply_delta(ClusterStateDelta::PutIndexTemplate(IndexTemplate {
            name: "tpl-logs".to_owned(),
            index_patterns: vec!["logs-*".to_owned()],
            composed_of: vec!["comp-base".to_owned()],
            priority: 100,
            template: TemplateBody::default(),
            data_stream: None,
            allow_auto_create: Some(true),
            version: Some(1),
            meta_json: None,
        }))
        .await
        .expect("PutIndexTemplate");
    leader_dyn
        .apply_delta(ClusterStateDelta::PutLegacyTemplate(LegacyIndexTemplate {
            name: "legacy-logs".to_owned(),
            index_patterns: vec!["old-logs-*".to_owned()],
            order: 1,
            settings_json: None,
            mappings_json: None,
            aliases: BTreeMap::new(),
            version: Some(1),
        }))
        .await
        .expect("PutLegacyTemplate");

    // 6. Aliases
    leader_dyn
        .apply_delta(ClusterStateDelta::UpdateAliases {
            actions: vec![AliasAction::Add {
                index: "logs-main".to_owned(),
                alias: "logs-active".to_owned(),
                definition: AliasDefinition {
                    is_write_index: Some(true),
                    ..Default::default()
                },
            }],
        })
        .await
        .expect("UpdateAliases");

    // 7. DataStream create + rollover
    let ds_backing_1 = uuid_from_u64(201);
    let ds_backing_2 = uuid_from_u64(202);
    leader_dyn
        .apply_delta(ClusterStateDelta::CreateDataStream {
            data_stream: DataStreamMetadata {
                name: "ds-metrics".to_owned(),
                timestamp_field: "@timestamp".to_owned(),
                generation: 1,
                backing_indices: vec![".ds-ds-metrics-2026.12.20-000001".to_owned()],
                template: "tpl-logs".to_owned(),
                hidden: false,
                allow_custom_routing: false,
                created_at_ms: 0,
            },
            backing_uuid: ds_backing_1,
            settings: IndexSettings::default(),
            mapping: IndexMapping::default(),
            shards: Vec::new(),
        })
        .await
        .expect("CreateDataStream");
    leader_dyn
        .apply_delta(ClusterStateDelta::RolloverDataStream {
            name: "ds-metrics".to_owned(),
            expected_generation: 1,
            new_backing_index: ".ds-ds-metrics-2026.12.20-000002".to_owned(),
            new_backing_uuid: ds_backing_2,
            settings: IndexSettings::default(),
            mapping: IndexMapping::default(),
            shards: Vec::new(),
        })
        .await
        .expect("RolloverDataStream");

    // 8. Ingest Pipeline
    leader_dyn
        .apply_delta(ClusterStateDelta::PutIngestPipeline(
            IngestPipelineMetadata {
                id: "pipe-default".to_owned(),
                description: Some("default pipeline".to_owned()),
                version: Some(1),
                definition_json: r#"{"processors":[]}"#.to_owned(),
            },
        ))
        .await
        .expect("PutIngestPipeline");

    // 9. Security epoch + cluster_version
    let epoch_outcome = leader_dyn
        .apply_delta(ClusterStateDelta::AdvanceSecurityEpoch { new_epoch: Some(5) })
        .await
        .expect("AdvanceSecurityEpoch");
    assert_eq!(epoch_outcome.security_epoch, 5);

    let cv_version = nodes[leader_idx]
        .0
        .set_cluster_version(3)
        .await
        .expect("set_cluster_version");
    assert_eq!(cv_version, 12);

    // 10. Deletes (verify replicated state reflects clean removals too)
    leader_dyn
        .apply_delta(ClusterStateDelta::DeleteIngestPipeline {
            id: "pipe-default".to_owned(),
        })
        .await
        .expect("DeleteIngestPipeline");
    leader_dyn
        .apply_delta(ClusterStateDelta::DeleteDataStream {
            name: "ds-metrics".to_owned(),
        })
        .await
        .expect("DeleteDataStream");
    leader_dyn
        .apply_delta(ClusterStateDelta::DeleteIndexTemplate {
            name: "tpl-logs".to_owned(),
        })
        .await
        .expect("DeleteIndexTemplate");
    leader_dyn
        .apply_delta(ClusterStateDelta::DeleteComponentTemplate {
            name: "comp-base".to_owned(),
        })
        .await
        .expect("DeleteComponentTemplate");
    leader_dyn
        .apply_delta(ClusterStateDelta::DeleteLegacyTemplate {
            name: "legacy-logs".to_owned(),
        })
        .await
        .expect("DeleteLegacyTemplate");

    let target_version = leader_dyn.current_state().state_version;
    wait_for_state_version(&nodes, target_version, Duration::from_secs(5)).await;

    let leader_state = leader_dyn.current_state();
    assert_eq!(leader_state.cluster_version, 3);
    assert_eq!(leader_state.security_epoch, 5);
    assert!(leader_state.index_by_name("logs-main").is_some());
    assert!(leader_state.alias("logs-active").is_some());
    assert!(leader_state.data_stream("ds-metrics").is_none());
    assert!(leader_state.ingest_pipeline("pipe-default").is_none());

    for (store, _, _) in &nodes {
        let state = store.current_state();
        assert_cluster_states_equal(&leader_state, &state);
        assert!(
            store.last_leader_contact_ms() > 0,
            "node {} should have fresh last_leader_contact_ms",
            store.node_id()
        );
    }

    // Delete the remaining index and verify convergence.
    leader_dyn
        .apply_delta(ClusterStateDelta::DeleteIndex {
            index_uuid: idx_uuid,
        })
        .await
        .expect("DeleteIndex");
    let final_version = leader_dyn.current_state().state_version;
    wait_for_state_version(&nodes, final_version, Duration::from_secs(5)).await;
    for (store, _, _) in &nodes {
        assert_eq!(store.current_state().index_count(), 0);
        assert!(store.current_state().alias("logs-active").is_none());
    }

    for (store, _, _) in nodes {
        let _ = store.raft().shutdown().await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn follower_wait_for_security_epoch_wakes_on_replication() {
    let (_router, nodes, leader_idx) =
        boot_three_node_cluster(uuid_from_u64(99), "quorix-epoch-test").await;
    let follower_idx = (leader_idx + 1) % nodes.len();

    let follower_dyn: Arc<dyn MetadataStore> =
        Arc::clone(&nodes[follower_idx].0) as Arc<dyn MetadataStore>;
    let leader_dyn: Arc<dyn MetadataStore> =
        Arc::clone(&nodes[leader_idx].0) as Arc<dyn MetadataStore>;

    let start_epoch = follower_dyn.current_state().security_epoch;
    let target_epoch = start_epoch + 1;

    let waiter = {
        let follower_dyn = Arc::clone(&follower_dyn);
        tokio::spawn(async move {
            let started = Instant::now();
            follower_dyn
                .wait_for_security_epoch(target_epoch, Duration::from_secs(5))
                .await
                .expect("wait_for_security_epoch should wake on replication");
            started.elapsed()
        })
    };

    tokio::time::sleep(Duration::from_millis(60)).await;
    leader_dyn
        .apply_delta(ClusterStateDelta::AdvanceSecurityEpoch {
            new_epoch: Some(target_epoch),
        })
        .await
        .expect("AdvanceSecurityEpoch on leader");

    let elapsed = waiter.await.expect("waiter task join");
    assert!(
        elapsed < Duration::from_secs(2),
        "follower waiter took too long to wake: {elapsed:?}"
    );
    assert!(follower_dyn.current_state().security_epoch >= target_epoch);

    let timeout_err = follower_dyn
        .wait_for_security_epoch(target_epoch + 100, Duration::from_millis(50))
        .await
        .expect_err("unreachable epoch should time out");
    assert!(timeout_err.to_string().contains("timed out"));

    for (store, _, _) in nodes {
        let _ = store.raft().shutdown().await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn snapshot_and_reopen_preserves_cluster_state() {
    let cluster_uuid = uuid_from_u64(777);
    let storage = Arc::new(SimStorageIo::new());
    let dir = PathBuf::from("/raft-snap-restart");
    storage.create_dir_all(&dir).expect("create_dir_all");
    let config = test_raft_config("quorix-snap-test");
    let router = LocalClusterRouter::new();

    let store = OpenRaftMetadataStore::open(
        Arc::clone(&storage),
        dir.clone(),
        1,
        cluster_uuid,
        "quorix-snap-test",
        Arc::clone(&config),
        router.factory(),
    )
    .await
    .expect("open single-node store");
    router
        .register(1, store.raft().clone(), store.leader_contact_handle())
        .await;

    let mut membership = BTreeMap::new();
    membership.insert(
        1u64,
        QuorixRaftNode::new(1, "127.0.0.1:9301", "127.0.0.1:9401"),
    );
    store
        .raft()
        .initialize(membership)
        .await
        .expect("initialize single-node cluster");

    // Wait for self-election.
    let deadline = Instant::now() + Duration::from_secs(3);
    while store.raft().metrics().borrow_watched().current_leader != Some(1) {
        assert!(Instant::now() < deadline, "single node did not elect self");
        tokio::time::sleep(Duration::from_millis(15)).await;
    }

    let idx_uuid = uuid_from_u64(888);
    store
        .apply_delta(ClusterStateDelta::CreateIndex {
            uuid: idx_uuid,
            name: "metrics-snap".to_owned(),
            settings: IndexSettings::default(),
            mapping: IndexMapping::default(),
            shards: Vec::new(),
        })
        .await
        .expect("CreateIndex");
    store
        .apply_delta(ClusterStateDelta::AdvanceSecurityEpoch { new_epoch: Some(9) })
        .await
        .expect("AdvanceSecurityEpoch");
    store
        .set_cluster_version(4)
        .await
        .expect("set_cluster_version");

    let before = store.current_state();
    store.trigger_snapshot().await.expect("trigger_snapshot");
    let _ = store.raft().shutdown().await;
    router.unregister(1).await;

    // Reopen fresh instance from the same durable directory.
    let reopened = OpenRaftMetadataStore::open(
        Arc::clone(&storage),
        dir,
        1,
        cluster_uuid,
        "quorix-snap-test",
        config,
        router.factory(),
    )
    .await
    .expect("reopen OpenRaftMetadataStore");

    let after = reopened.current_state();
    assert_cluster_states_equal(&before, &after);
    assert_eq!(after.security_epoch, 9);
    assert_eq!(after.cluster_version, 4);
    assert!(after.index_by_name("metrics-snap").is_some());

    let _ = reopened.raft().shutdown().await;
}

#[test]
fn cow_clone_10k_indices_performance() {
    let mut base = CowClusterState::empty(uuid_from_u64(1), "quorix-cow-bench");
    let total_indices = 10_000usize;

    for i in 0..total_indices {
        let uuid = uuid_from_u64(i as u64 + 1);
        let name = format!("index-{i:05}");
        let meta = Arc::new(IndexMetadata {
            uuid,
            name,
            settings: IndexSettings::default(),
            mapping: IndexMapping::default(),
            shards: Arc::from([ShardRouting {
                index_uuid: uuid,
                shard_id: ShardId::new(0),
                primary: true,
                node_id: None,
                state: ShardState::Unassigned,
                primary_term: quorix_common::PrimaryTerm::UNASSIGNED,
            }]),
        });
        base.insert_index_cow(meta);
    }
    assert_eq!(base.index_count(), total_indices);

    // Pre-build the replacement metadata so we measure the CoW clone + map update itself.
    let target_uuid = uuid_from_u64(4242);
    let updated_meta = Arc::new(IndexMetadata {
        uuid: target_uuid,
        name: "index-04241".to_owned(),
        settings: IndexSettings {
            number_of_replicas: 2,
            ..Default::default()
        },
        mapping: IndexMapping::default(),
        shards: Arc::from([ShardRouting {
            index_uuid: target_uuid,
            shard_id: ShardId::new(0),
            primary: true,
            node_id: None,
            state: ShardState::Unassigned,
            primary_term: quorix_common::PrimaryTerm::UNASSIGNED,
        }]),
    });

    // Keep `base` shared so `insert_index_cow` is forced to clone the 10K-entry hashbrown map.
    let mut best_us = u128::MAX;
    let mut updated = base.clone();
    for _ in 0..5 {
        let start = Instant::now();
        let mut candidate = base.clone();
        candidate.insert_index_cow(Arc::clone(&updated_meta));
        let elapsed_us = start.elapsed().as_micros();
        best_us = best_us.min(elapsed_us);
        updated = candidate;
    }
    println!("10,000-index CoW clone + 1-index update best elapsed: {best_us} us");

    assert_eq!(base.index_count(), total_indices);
    assert_eq!(updated.index_count(), total_indices);
    assert_eq!(
        base.indices
            .get(&target_uuid)
            .expect("base idx")
            .settings
            .number_of_replicas,
        1
    );
    assert_eq!(
        updated
            .indices
            .get(&target_uuid)
            .expect("updated idx")
            .settings
            .number_of_replicas,
        2
    );

    #[cfg(not(debug_assertions))]
    assert!(
        best_us < 100,
        "10K-index CoW update exceeded 100 us release budget: {best_us} us"
    );
    #[cfg(debug_assertions)]
    assert!(
        best_us < 20_000,
        "10K-index CoW update exceeded debug sanity bound: {best_us} us"
    );
}
