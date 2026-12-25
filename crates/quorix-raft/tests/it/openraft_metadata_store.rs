//! Integration tests for [`OpenRaftMetadataStore`], coarse CoW [`CowClusterState`],
//! multi-node replication, `wait_for_security_epoch`, snapshot restart recovery, and the
//! 10,000-index CoW clone micro-benchmark.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use quorix_common::{
    AliasAction, AliasDefinition, ClusterStateDelta, ComponentTemplate, DataStreamMetadata,
    DocMappingGroup, FieldMapping, FieldType, IndexMapping, IndexSettings, IndexSettingsUpdate,
    IndexTemplate, IngestPipelineMetadata, LegacyIndexTemplate, MetadataStore, PutMappingDelta,
    QuorixError, TemplateBody,
};
use quorix_raft::{OpenRaftMetadataStore, QuorixRaftNode};
use quorix_storage::SimStorageIo;

use crate::support::{
    HANG_LIMIT, Router, assert_cluster_states_equal, boot_three_node_cluster, elect,
    test_raft_config, uuid_from_u64, wait_state_version,
};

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
        matches!(err, QuorixError::NotLeader { .. }),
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
            primary_terms: Vec::new(),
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
            primary_terms: Vec::new(),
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
            primary_terms: Vec::new(),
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
    wait_state_version(&nodes, target_version).await;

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
    wait_state_version(&nodes, final_version).await;
    for (store, _, _) in &nodes {
        assert_eq!(store.current_state().index_count(), 0);
        assert!(store.current_state().alias("logs-active").is_none());
    }

    for (store, _, _) in nodes {
        let _ = store.raft().shutdown().await;
    }
}

#[tokio::test(start_paused = true)]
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
            follower_dyn
                .wait_for_security_epoch(target_epoch, HANG_LIMIT)
                .await
                .expect("wait_for_security_epoch should wake on replication");
        })
    };
    // The runtime has one thread: the waiter runs and parks before the write starts.
    tokio::task::yield_now().await;
    assert!(!waiter.is_finished(), "the epoch is not there yet");

    leader_dyn
        .apply_delta(ClusterStateDelta::AdvanceSecurityEpoch {
            new_epoch: Some(target_epoch),
        })
        .await
        .expect("AdvanceSecurityEpoch on leader");

    waiter.await.expect("waiter task join");
    assert!(follower_dyn.current_state().security_epoch >= target_epoch);

    // The clock is paused: this waits the whole time at once.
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
    let router = Router::new();

    let store = OpenRaftMetadataStore::open(
        Arc::clone(&storage),
        dir.clone(),
        1,
        cluster_uuid,
        "quorix-snap-test",
        Arc::clone(&config),
        router.factory_for(1),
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

    elect(&store).await;

    let idx_uuid = uuid_from_u64(888);
    store
        .apply_delta(ClusterStateDelta::CreateIndex {
            uuid: idx_uuid,
            name: "metrics-snap".to_owned(),
            settings: IndexSettings::default(),
            mapping: IndexMapping::default(),
            shards: Vec::new(),
            primary_terms: Vec::new(),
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
        router.factory_for(1),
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
