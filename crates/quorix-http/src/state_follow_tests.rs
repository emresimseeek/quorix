//! Two engines over one metadata store: one writes, the other follows.

use std::sync::Arc;

use quorix_common::{
    ClusterStateDelta, LocalWalMetadataStore, MetadataStore, NodeId, QuorixError,
    ThreadPoolRegistry,
};
use serde_json::json;

use crate::cluster_service::{StandaloneCluster, unknown_node};
use crate::engine::{
    DEFAULT_INDEXING_BUFFER_BYTES, EngineMetadataStore, SingleNodeEngine, WriteOptions, fresh_uuid,
};
use crate::scripts_handler::StoredScriptRecord;

const PIPELINE: &str =
    r#"{"request_processors":[{"filter_query":{"filter":{"term":{"category":"tech"}}}}]}"#;

struct Pair {
    a: Arc<SingleNodeEngine>,
    b: Arc<SingleNodeEngine>,
    id_a: NodeId,
    id_b: NodeId,
}

fn engine_on(store: &Arc<LocalWalMetadataStore>, id: &NodeId) -> Arc<SingleNodeEngine> {
    let pools = Arc::new(ThreadPoolRegistry::with_default_for_cores(2).expect("pools"));
    let engine = crate::engine_with_engine_store_and_persistence(
        EngineMetadataStore::from_local(Arc::clone(store)),
        pools,
        DEFAULT_INDEXING_BUFFER_BYTES,
        None,
    )
    .expect("engine");
    engine.set_cluster(Arc::new(StandaloneCluster::new(id.clone())));
    engine
}

fn pair() -> Pair {
    let store = Arc::new(LocalWalMetadataStore::in_memory(fresh_uuid(), "follow"));
    let id_a: NodeId = "node-a".parse().expect("node id");
    let id_b: NodeId = "node-b".parse().expect("node id");
    for id in [&id_a, &id_b] {
        let node = (*unknown_node(id.clone())).clone();
        store
            .apply_delta_sync(ClusterStateDelta::NodeJoined { node })
            .expect("join");
    }
    Pair {
        a: engine_on(&store, &id_a),
        b: engine_on(&store, &id_b),
        id_a,
        id_b,
    }
}

impl Pair {
    /// The engines of the node that holds the primary and of the other node.
    fn by_primary(&self, index: &str) -> (&Arc<SingleNodeEngine>, &Arc<SingleNodeEngine>) {
        let primary = self
            .a
            .index_metadata_from_state(index)
            .expect("metadata")
            .allocation
            .primary
            .clone();
        if primary.as_ref() == Some(&self.id_a) {
            (&self.a, &self.b)
        } else {
            assert_eq!(primary.as_ref(), Some(&self.id_b));
            (&self.b, &self.a)
        }
    }
}

fn script(id: &str) -> StoredScriptRecord {
    StoredScriptRecord {
        id: id.to_owned(),
        lang: "painless".to_owned(),
        source: "doc['x'].value * 2".to_owned(),
        context: None,
        options: std::collections::BTreeMap::new(),
    }
}

const TWO_COPIES: &[u8] = br#"{"settings":{"number_of_replicas":1}}"#;

#[test]
fn a_node_without_a_copy_serves_metadata_and_refuses_documents() {
    let p = pair();
    p.a.create_index("logs", TWO_COPIES).expect("create");
    let (primary, other) = p.by_primary("logs");
    other.apply_cluster_state().expect("follow");

    let uuid = primary.get_index_metadata("logs").expect("meta").uuid;
    assert!(primary.has_local_copy(uuid));
    assert!(!other.has_local_copy(uuid));
    assert_eq!(
        other.pending_recoveries(),
        vec![(uuid, "logs".to_owned(), 1)]
    );
    assert!(primary.pending_recoveries().is_empty());

    assert!(other.exists_index("logs"));
    assert_eq!(other.list_indices().len(), 1);
    assert!(matches!(
        other.shard("logs"),
        Err(QuorixError::NoLocalCopy { .. })
    ));
    assert!(matches!(
        other.shard("missing"),
        Err(QuorixError::IndexNotFound { .. })
    ));
    assert!(matches!(
        other.index_doc("logs", None, br#"{"a":1}"#, &WriteOptions::default()),
        Err(QuorixError::NoLocalCopy { .. })
    ));
    let meta = other.index_metadata_from_state("logs").expect("metadata");
    assert_eq!(meta.settings.number_of_replicas, 1);
    assert_eq!(meta.allocation.in_sync.len(), 1);
    assert_eq!(meta.allocation.recovering.len(), 1);
}

/// Another request (here: another engine) created the index; its copy is not open here yet.
#[test]
fn a_write_to_an_index_that_was_just_created_opens_its_copy() {
    let p = pair();
    for index in ["one", "two"] {
        p.a.create_index(index, b"").expect("create");
    }
    let new_on_b: Vec<&str> = ["one", "two"]
        .into_iter()
        .filter(|index| Arc::ptr_eq(p.by_primary(index).0, &p.b))
        .collect();
    assert!(!new_on_b.is_empty(), "primaries are spread");
    for index in new_on_b {
        assert!(matches!(
            p.b.shard(index),
            Err(QuorixError::NoLocalCopy { .. })
        ));
        p.b.index_doc(index, None, br#"{"a":1}"#, &WriteOptions::default())
            .expect("write");
    }
}

#[test]
fn metadata_changes_from_the_node_without_a_copy_reach_the_copy() {
    let p = pair();
    p.a.create_index("logs", TWO_COPIES).expect("create");
    let (primary, other) = p.by_primary("logs");

    other
        .update_mapping("logs", br#"{"properties":{"title":{"type":"keyword"}}}"#)
        .expect("mapping");
    other
        .update_settings(
            "logs",
            quorix_common::IndexSettingsUpdate {
                refresh_interval_ms: Some(5_000),
                ..quorix_common::IndexSettingsUpdate::default()
            },
        )
        .expect("settings");
    other
        .update_aliases(vec![quorix_common::AliasAction::Add {
            index: "logs".to_owned(),
            alias: "all-logs".to_owned(),
            definition: quorix_common::AliasDefinition::default(),
        }])
        .expect("alias");

    primary.apply_cluster_state().expect("follow");
    let shard = primary.shard("logs").expect("shard");
    {
        let guard = SingleNodeEngine::lock(&shard);
        assert!(guard.metadata.mapping.get_field_path("title").is_some());
        assert_eq!(guard.metadata.settings.refresh_interval_ms, 5_000);
    }
    assert!(primary.shard("all-logs").is_ok());
    assert!(matches!(
        other.shard("all-logs"),
        Err(QuorixError::NoLocalCopy { .. })
    ));
}

#[test]
fn deleting_an_index_removes_the_local_copy() {
    let p = pair();
    p.a.create_index("logs", TWO_COPIES).expect("create");
    let (primary, other) = p.by_primary("logs");
    let uuid = primary.get_index_metadata("logs").expect("meta").uuid;

    other.delete_index("logs").expect("delete");
    assert!(primary.has_local_copy(uuid), "not followed yet");
    primary.apply_cluster_state().expect("follow");
    assert!(!primary.has_local_copy(uuid));
    assert!(!primary.exists_index("logs"));
    assert!(matches!(
        primary.shard("logs"),
        Err(QuorixError::IndexNotFound { .. })
    ));
}

#[test]
fn a_node_that_left_keeps_its_copy_until_the_state_places_it_elsewhere() {
    let p = pair();
    p.a.create_index("logs", TWO_COPIES).expect("create");
    let (primary, other) = p.by_primary("logs");
    let meta = primary.get_index_metadata("logs").expect("meta");
    let (uuid, term) = (meta.uuid, meta.allocation.primary_term);
    let (me, peer) = if Arc::ptr_eq(primary, &p.a) {
        (&p.id_a, &p.id_b)
    } else {
        (&p.id_b, &p.id_a)
    };
    let commit = |delta| {
        other
            .metadata_store()
            .apply_delta_sync(delta)
            .expect("delta");
    };
    commit(ClusterStateDelta::CopyStarted {
        index_uuid: uuid,
        shard: 0,
        node_id: peer.clone(),
        primary_term: term,
        recovery_id: None,
    });
    commit(ClusterStateDelta::NodeLeft {
        node_id: me.clone(),
    });
    primary.apply_cluster_state().expect("follow");
    assert!(
        primary.has_local_copy(uuid),
        "the leaving node still flushes it"
    );

    // Back with a copy that is not wanted any more: now it goes.
    other
        .update_settings(
            "logs",
            quorix_common::IndexSettingsUpdate {
                number_of_replicas: Some(0),
                ..quorix_common::IndexSettingsUpdate::default()
            },
        )
        .expect("settings");
    let node = (*unknown_node(me.clone())).clone();
    commit(ClusterStateDelta::NodeJoined { node });
    let meta = primary.index_metadata_from_state("logs").expect("meta");
    let listed = meta.allocation.in_sync.contains(me) || meta.allocation.recovering.contains(me);
    primary.apply_cluster_state().expect("follow");
    assert_eq!(primary.has_local_copy(uuid), listed);
}

#[test]
fn a_new_index_with_one_copy_is_created_only_on_its_primary() {
    let p = pair();
    p.b.create_index("solo", br#"{"settings":{"number_of_replicas":0}}"#)
        .expect("create");
    p.a.apply_cluster_state().expect("follow");
    let uuid = p.a.get_index_metadata("solo").expect("meta").uuid;
    let (primary, other) = p.by_primary("solo");
    assert!(primary.has_local_copy(uuid));
    assert!(!other.has_local_copy(uuid));
    assert!(other.pending_recoveries().is_empty());
}

#[test]
fn documents_of_the_state_reach_the_other_node() {
    let p = pair();
    p.a.put_stored_script(script("s1")).expect("script");
    p.a.put_search_pipeline(
        quorix_search::SearchPipelineDefinition::parse("p1", PIPELINE.as_bytes()).expect("parse"),
    )
    .expect("pipeline");
    p.a.try_update_cluster_settings(
        &[("search.max_buckets".to_owned(), Some("1234".to_owned()))],
        &[(
            "indices.query.bool.max_clause_count".to_owned(),
            Some("77".to_owned()),
        )],
    )
    .expect("settings");
    p.a.security_config_store()
        .upsert_resource(
            "internalusers",
            "bob",
            json!({"password": "Bob-Passw0rd!"}),
            "t",
        )
        .expect("user");
    p.a.apply_cluster_state().expect("own follow");

    assert!(p.b.get_stored_script("s1").is_none());
    p.b.apply_cluster_state().expect("follow");
    assert!(p.b.get_stored_script("s1").is_some());
    assert!(p.b.get_search_pipeline("p1").is_some());
    let settings = p.b.cluster_settings();
    assert_eq!(
        settings
            .persistent
            .get("search.max_buckets")
            .map(String::as_str),
        Some("\"1234\"")
    );
    assert_eq!(
        settings
            .transient
            .get("indices.query.bool.max_clause_count")
            .map(String::as_str),
        Some("\"77\"")
    );
    assert!(
        p.b.security_config_store()
            .get_raw("internalusers")
            .get("bob")
            .is_some()
    );

    assert!(p.a.delete_stored_script("s1").expect("delete"));
    p.a.delete_search_pipeline("p1").expect("delete");
    p.b.apply_cluster_state().expect("follow");
    assert!(p.b.get_stored_script("s1").is_none());
    assert!(p.b.get_search_pipeline("p1").is_none());
}

#[test]
fn settings_are_changed_from_the_state_not_from_memory() {
    let p = pair();
    p.a.try_update_cluster_settings(
        &[("search.max_buckets".to_owned(), Some("10".to_owned()))],
        &[],
    )
    .expect("first");
    // The other node did not follow yet: its change must not undo the first one.
    p.b.try_update_cluster_settings(
        &[(
            "indices.query.bool.max_clause_count".to_owned(),
            Some("20".to_owned()),
        )],
        &[],
    )
    .expect("second");
    let settings = p.b.cluster_settings();
    assert_eq!(settings.persistent.len(), 2);
}

#[test]
fn transient_settings_do_not_survive_a_restart_of_a_lone_node() {
    let store = Arc::new(LocalWalMetadataStore::in_memory(fresh_uuid(), "lone"));
    let pools = || Arc::new(ThreadPoolRegistry::with_default_for_cores(2).expect("pools"));
    let first = crate::engine_with_store_and_persistence(
        Arc::clone(&store),
        pools(),
        DEFAULT_INDEXING_BUFFER_BYTES,
        None,
    )
    .expect("engine");
    first
        .try_update_cluster_settings(
            &[],
            &[(
                "indices.query.bool.max_clause_count".to_owned(),
                Some("5".to_owned()),
            )],
        )
        .expect("transient");
    assert_eq!(first.cluster_settings().transient.len(), 1);
    let second = crate::engine_with_store_and_persistence(
        store,
        pools(),
        DEFAULT_INDEXING_BUFFER_BYTES,
        None,
    )
    .expect("engine");
    assert!(second.cluster_settings().transient.is_empty());
}

#[test]
fn parallel_dynamic_mappings_meet_a_following_node_without_deadlock() {
    let p = pair();
    p.a.create_index("grow", b"").expect("create");
    let (primary, other) = p.by_primary("grow");
    let writers = 4;
    let docs = 6;
    std::thread::scope(|scope| {
        for w in 0..writers {
            let primary = Arc::clone(primary);
            scope.spawn(move || {
                for d in 0..docs {
                    let source = format!(r#"{{"f_{w}_{d}":{d}}}"#);
                    primary
                        .index_doc("grow", None, source.as_bytes(), &WriteOptions::default())
                        .expect("write");
                }
            });
        }
        let follower = Arc::clone(primary);
        scope.spawn(move || {
            for _ in 0..50 {
                follower.apply_cluster_state().expect("follow");
            }
        });
    });
    other.apply_cluster_state().expect("follow");
    let meta = other.get_index_metadata("grow").expect("meta");
    for w in 0..writers {
        for d in 0..docs {
            assert!(meta.mapping.get_field_path(&format!("f_{w}_{d}")).is_some());
        }
    }
}

#[test]
fn k_nn_models_follow_the_state() {
    let p = pair();
    let model = crate::knn_handler::KnnModelRecord {
        model_id: "m1".to_owned(),
        state: "created".to_owned(),
        description: String::new(),
        space_type: "l2".to_owned(),
        dimension: 8,
        method_name: "ivf".to_owned(),
        engine: "quorix".to_owned(),
        training_index: "train".to_owned(),
        training_field: "vec".to_owned(),
        timestamp_ms: 7,
        model_blob_size_in_bytes: 0,
    };
    p.a.register_knn_model(model.clone()).expect("register");
    assert!(p.b.register_knn_model(model.clone()).is_err());
    p.b.apply_cluster_state().expect("follow");
    assert_eq!(p.b.get_knn_model("m1").expect("model"), model);
    p.b.delete_knn_model("m1").expect("delete");
    p.a.apply_cluster_state().expect("follow");
    assert!(p.a.get_knn_model("m1").is_err());
}

#[test]
fn converting_layout_does_not_create_empty_units_or_start_recoveries() {
    let store = Arc::new(LocalWalMetadataStore::in_memory(fresh_uuid(), "conv"));
    let id_a: NodeId = "node-a".parse().expect("node id");
    let id_b: NodeId = "node-b".parse().expect("node id");
    let make_node = |id: &NodeId| {
        let mut node = (*unknown_node(id.clone())).clone();
        node.placement_version = quorix_common::SHARD_PLACEMENT_VERSION;
        node.process_id = format!("{id}-1");
        node
    };
    for id in [&id_a, &id_b] {
        store
            .apply_delta_sync(ClusterStateDelta::NodeJoined {
                node: make_node(id),
            })
            .expect("join");
    }
    store
        .apply_delta_sync(ClusterStateDelta::SetPlacementVersion {
            version: 1,
            nodes: vec![id_a.clone(), id_b.clone()],
        })
        .expect("v1");
    for id in [&id_a, &id_b] {
        store
            .apply_delta_sync(ClusterStateDelta::NodeJoined {
                node: make_node(id),
            })
            .expect("rejoin");
    }
    store
        .apply_delta_sync(ClusterStateDelta::SetPlacementVersion {
            version: quorix_common::SHARD_PLACEMENT_VERSION,
            nodes: vec![id_a.clone(), id_b.clone()],
        })
        .expect("v2");
    let a = engine_on(&store, &id_a);
    let b = engine_on(&store, &id_b);

    // Case 1: single-copy term-1 index (replicas=0).
    let uuid1 = fresh_uuid();
    store
        .apply_delta_sync(ClusterStateDelta::CreateIndex {
            uuid: uuid1,
            name: "solo".to_owned(),
            settings: quorix_common::IndexSettings::new(2, 0),
            mapping: quorix_common::IndexMapping::default(),
            shards: Vec::new(),
            primary_terms: Vec::new(),
        })
        .expect("create solo");
    let solo_meta = store
        .current_state()
        .index_by_uuid(&uuid1)
        .cloned()
        .expect("solo");
    let solo_primary = solo_meta.allocation.primary.clone().expect("primary");
    let solo_engine = if solo_primary == id_a { &a } else { &b };
    solo_engine.apply_cluster_state().expect("open unit 0");
    assert!(solo_engine.has_local_shard(quorix_common::ShardKey::new(uuid1, 0)));
    store
        .apply_delta_sync(ClusterStateDelta::ConvertLayout {
            index_uuid: uuid1,
            primary_term: solo_meta.allocation.primary_term,
        })
        .expect("convert solo");
    solo_engine.apply_cluster_state().expect("follow convert");
    assert!(solo_engine.has_local_shard(quorix_common::ShardKey::new(uuid1, 0)));
    assert!(!solo_engine.has_local_shard(quorix_common::ShardKey::new(uuid1, 1)));
    assert!(solo_engine.pending_shard_recoveries().is_empty());

    // Case 2: two-copy index (replicas=1); neither primary nor replica queues recoveries while converting.
    let uuid2 = fresh_uuid();
    store
        .apply_delta_sync(ClusterStateDelta::CreateIndex {
            uuid: uuid2,
            name: "pair".to_owned(),
            settings: quorix_common::IndexSettings::new(2, 1),
            mapping: quorix_common::IndexMapping::default(),
            shards: Vec::new(),
            primary_terms: Vec::new(),
        })
        .expect("create pair");
    let pair_meta = store
        .current_state()
        .index_by_uuid(&uuid2)
        .cloned()
        .expect("pair");
    let pair_primary = pair_meta.allocation.primary.clone().expect("primary");
    let replica = if pair_primary == id_a {
        id_b.clone()
    } else {
        id_a.clone()
    };
    let rec_id = pair_meta.allocation.recovery_ids.get(&replica).copied();
    store
        .apply_delta_sync(ClusterStateDelta::CopyStarted {
            index_uuid: uuid2,
            shard: 0,
            node_id: replica.clone(),
            primary_term: pair_meta.allocation.primary_term,
            recovery_id: rec_id,
        })
        .expect("copy started");
    a.apply_cluster_state().expect("follow a");
    b.apply_cluster_state().expect("follow b");
    store
        .apply_delta_sync(ClusterStateDelta::ConvertLayout {
            index_uuid: uuid2,
            primary_term: pair_meta.allocation.primary_term,
        })
        .expect("convert pair");
    a.apply_cluster_state().expect("follow a convert");
    b.apply_cluster_state().expect("follow b convert");
    for engine in [&a, &b] {
        assert!(!engine.has_local_shard(quorix_common::ShardKey::new(uuid2, 1)));
        assert!(engine.pending_shard_recoveries().is_empty());
    }
}

#[test]
fn empty_primary_wipes_old_copy_and_returning_node_is_discarded_before_new_writes() {
    let store = Arc::new(LocalWalMetadataStore::in_memory(fresh_uuid(), "hist"));
    let id_a: NodeId = "node-a".parse().expect("node a");
    let id_b: NodeId = "node-b".parse().expect("node b");
    for (id, name) in [(&id_a, "a"), (&id_b, "b")] {
        store
            .apply_delta_sync(ClusterStateDelta::NodeJoined {
                node: quorix_common::ClusterNode {
                    id: id.clone(),
                    raft_id: quorix_common::ClusterNode::raft_id_for(id),
                    name: name.to_owned(),
                    control_addr: "127.0.0.1:1".to_owned(),
                    data_addr: "127.0.0.1:2".to_owned(),
                    http_addr: "127.0.0.1:3".to_owned(),
                    roles: vec!["data".to_owned(), "cluster_manager".to_owned()],
                    version: "1.0.7".to_owned(),
                    attributes: std::collections::BTreeMap::new(),
                    present: true,
                    placement_version: quorix_common::HISTORY_PLACEMENT_VERSION,
                    process_id: format!("p-{name}"),
                },
            })
            .expect("join");
    }
    store
        .apply_delta_sync(ClusterStateDelta::SetPlacementVersion {
            version: quorix_common::PLACEMENT_VERSION,
            nodes: vec![id_a.clone(), id_b.clone()],
        })
        .expect("v1");
    for (id, name) in [(&id_a, "a"), (&id_b, "b")] {
        store
            .apply_delta_sync(ClusterStateDelta::NodeJoined {
                node: quorix_common::ClusterNode {
                    id: id.clone(),
                    raft_id: quorix_common::ClusterNode::raft_id_for(id),
                    name: name.to_owned(),
                    control_addr: "127.0.0.1:1".to_owned(),
                    data_addr: "127.0.0.1:2".to_owned(),
                    http_addr: "127.0.0.1:3".to_owned(),
                    roles: vec!["data".to_owned(), "cluster_manager".to_owned()],
                    version: "1.0.7".to_owned(),
                    attributes: std::collections::BTreeMap::new(),
                    present: true,
                    placement_version: quorix_common::HISTORY_PLACEMENT_VERSION,
                    process_id: format!("p-{name}-v3"),
                },
            })
            .expect("re-announce v3");
    }
    store
        .apply_delta_sync(ClusterStateDelta::SetPlacementVersion {
            version: quorix_common::HISTORY_PLACEMENT_VERSION,
            nodes: vec![id_a.clone(), id_b.clone()],
        })
        .expect("v3");

    let a = engine_on(&store, &id_a);
    let b = engine_on(&store, &id_b);

    let uuid = fresh_uuid();
    store
        .apply_delta_sync(ClusterStateDelta::CreateIndex {
            uuid,
            name: "hist".to_owned(),
            settings: quorix_common::IndexSettings::new(1, 1),
            mapping: quorix_common::IndexMapping::default(),
            shards: Vec::new(),
            primary_terms: Vec::new(),
        })
        .expect("create");
    let meta = store
        .current_state()
        .index_by_uuid(&uuid)
        .cloned()
        .expect("meta");
    let p_id = meta.allocation.primary.clone().expect("p");
    let (old_p, old_p_id, new_p, new_p_id) = if p_id == id_a {
        (&a, id_a.clone(), &b, id_b.clone())
    } else {
        (&b, id_b.clone(), &a, id_a.clone())
    };
    old_p.apply_cluster_state().expect("old_p follows");
    // Write multiple docs so old_p holds higher sequence numbers than the future empty primary.
    let opts = WriteOptions::default();
    for i in 0..5 {
        old_p
            .index_doc_here(
                "hist",
                Some(&format!("old-{i}")),
                br#"{"gen":"old"}"#,
                &opts,
            )
            .expect("old write");
    }
    old_p.refresh_index("hist").expect("refresh old");

    // Mark old_p absent so the shard has no primary.
    store
        .apply_delta_sync(ClusterStateDelta::NodeLeft {
            node_id: old_p_id.clone(),
        })
        .expect("old left");
    // Force an empty primary on new_p (leaving old_p absent).
    store
        .apply_delta_sync(ClusterStateDelta::AllocatePrimary {
            index_uuid: uuid,
            shard: 0,
            node_id: new_p_id.clone(),
            empty: true,
            accept_data_loss: true,
            defer_replicas: false,
        })
        .expect("empty primary");
    new_p
        .apply_cluster_state()
        .expect("new_p initializes empty");
    let new_term = store
        .current_state()
        .index_by_uuid(&uuid)
        .expect("meta")
        .allocation
        .primary_term;
    assert_eq!(new_p.checkpoints(&uuid).expect("cp").primary_term, new_term);
    assert_eq!(new_p.checkpoints(&uuid).expect("cp").max_seq_no, -1);

    // old_p returns while new_p has not written anything yet (and old_p is put into `recovering`).
    store
        .apply_delta_sync(ClusterStateDelta::NodeJoined {
            node: quorix_common::ClusterNode {
                id: old_p_id.clone(),
                raft_id: quorix_common::ClusterNode::raft_id_for(&old_p_id),
                name: old_p_id.as_str().to_owned(),
                control_addr: "127.0.0.1:1".to_owned(),
                data_addr: "127.0.0.1:2".to_owned(),
                http_addr: "127.0.0.1:3".to_owned(),
                roles: vec!["data".to_owned(), "cluster_manager".to_owned()],
                version: "1.0.7".to_owned(),
                attributes: std::collections::BTreeMap::new(),
                present: true,
                placement_version: quorix_common::HISTORY_PLACEMENT_VERSION,
                process_id: "p-returned".to_owned(),
            },
        })
        .expect("old_p returns");
    old_p
        .apply_cluster_state()
        .expect("old_p applies new lineage");
    assert!(
        !old_p.has_local_copy(uuid),
        "returning old primary must drop its stale local shard even when scheduled as recovering"
    );

    // Write a single new doc on new_p (seq_no = 0 < old_p's seq_no = 4).
    new_p
        .index_doc_here("hist", Some("new-0"), br#"{"gen":"new"}"#, &opts)
        .expect("new write");
    new_p.refresh_index("hist").expect("refresh new");
    assert!(
        new_p
            .get_doc("hist", "old-0", true, false)
            .expect("get")
            .is_none()
    );
    assert!(
        new_p
            .get_doc("hist", "new-0", true, false)
            .expect("get")
            .is_some()
    );
}

#[test]
fn stale_and_moved_copies_are_never_deleted_before_caught_up_or_on_history_error() {
    use std::collections::BTreeMap;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::Duration;

    use quorix_common::{
        ApplyOutcome, BoxFuture, ClusterNode, ClusterState, SegmentUlid, ShardKey,
    };

    use crate::engine::{NodePersistence, SyncMetadataStore, WalOp};

    struct GatedStore {
        inner: Arc<LocalWalMetadataStore>,
        caught_up: AtomicBool,
    }

    impl MetadataStore for GatedStore {
        fn current_state(&self) -> Arc<ClusterState> {
            self.inner.current_state()
        }

        fn last_leader_contact_ms(&self) -> u64 {
            self.inner.last_leader_contact_ms()
        }

        fn is_caught_up(&self) -> bool {
            self.caught_up.load(Ordering::Acquire)
        }

        fn wait_for_security_epoch(
            &self,
            epoch: u64,
            timeout: Duration,
        ) -> BoxFuture<'_, quorix_common::QuorixResult<()>> {
            self.inner.wait_for_security_epoch(epoch, timeout)
        }

        fn apply_delta(
            &self,
            delta: ClusterStateDelta,
        ) -> BoxFuture<'_, quorix_common::QuorixResult<ApplyOutcome>> {
            self.inner.apply_delta(delta)
        }

        fn subscribe(&self) -> tokio::sync::watch::Receiver<u64> {
            self.inner.subscribe()
        }

        fn wait_for_state_version(
            &self,
            version: u64,
            timeout: Duration,
        ) -> BoxFuture<'_, quorix_common::QuorixResult<()>> {
            self.inner.wait_for_state_version(version, timeout)
        }
    }

    impl SyncMetadataStore for GatedStore {
        fn apply_delta_sync(
            &self,
            delta: ClusterStateDelta,
        ) -> quorix_common::QuorixResult<ApplyOutcome> {
            self.inner.apply_delta_sync(delta)
        }
    }

    struct TrackingPersistence {
        history: Mutex<BTreeMap<ShardKey, quorix_common::QuorixResult<Option<u64>>>>,
        discarded: Mutex<Vec<ShardKey>>,
        deleted: Mutex<Vec<ShardKey>>,
        reset: Mutex<Vec<(ShardKey, u64)>>,
    }

    impl NodePersistence for TrackingPersistence {
        fn on_index_created(
            &self,
            _index: &str,
            _key: ShardKey,
        ) -> quorix_common::QuorixResult<()> {
            Ok(())
        }

        fn on_index_deleted(&self, _index: &str, key: ShardKey) -> quorix_common::QuorixResult<()> {
            self.deleted.lock().unwrap().push(key);
            Ok(())
        }

        fn on_wal_record(
            &self,
            _index: &str,
            _key: ShardKey,
            _expected_epoch: u64,
            _op: &WalOp<'_>,
        ) -> quorix_common::QuorixResult<()> {
            Ok(())
        }

        fn on_segment_flushed(
            &self,
            _index: &str,
            _key: ShardKey,
            _expected_epoch: u64,
            _ulid: SegmentUlid,
            _doc_count: u32,
            _qseg_bytes: &[u8],
            _file_xxh3_128: u128,
            _active_segments: &[(SegmentUlid, u32, u64, u128)],
            _max_seq_no: u64,
            _primary_term: u64,
        ) -> quorix_common::QuorixResult<()> {
            Ok(())
        }

        fn local_history_id(
            &self,
            _index: &str,
            key: ShardKey,
        ) -> quorix_common::QuorixResult<Option<u64>> {
            self.history
                .lock()
                .unwrap()
                .get(&key)
                .cloned()
                .unwrap_or(Ok(Some(0)))
        }

        fn set_local_history_id(
            &self,
            _index: &str,
            key: ShardKey,
            history_id: u64,
        ) -> quorix_common::QuorixResult<()> {
            self.history
                .lock()
                .unwrap()
                .insert(key, Ok(Some(history_id)));
            Ok(())
        }

        fn reset_empty_shard(
            &self,
            _index: &str,
            key: ShardKey,
            history_id: u64,
        ) -> quorix_common::QuorixResult<()> {
            self.reset.lock().unwrap().push((key, history_id));
            self.history
                .lock()
                .unwrap()
                .insert(key, Ok(Some(history_id)));
            Ok(())
        }

        fn discard_stale_disk_copy(
            &self,
            _index: &str,
            key: ShardKey,
        ) -> quorix_common::QuorixResult<()> {
            self.discarded.lock().unwrap().push(key);
            Ok(())
        }
    }

    let raw_store = Arc::new(LocalWalMetadataStore::in_memory(fresh_uuid(), "safe"));
    let gated = Arc::new(GatedStore {
        inner: Arc::clone(&raw_store),
        caught_up: AtomicBool::new(true),
    });
    let id_a: NodeId = "node-a".parse().expect("node id");
    let id_b: NodeId = "node-b".parse().expect("node id");
    for id in [&id_a, &id_b] {
        raw_store
            .apply_delta_sync(ClusterStateDelta::NodeJoined {
                node: ClusterNode {
                    id: id.clone(),
                    raft_id: ClusterNode::raft_id_for(id),
                    name: id.as_str().to_owned(),
                    control_addr: "127.0.0.1:1".to_owned(),
                    data_addr: "127.0.0.1:2".to_owned(),
                    http_addr: "127.0.0.1:3".to_owned(),
                    roles: vec!["data".to_owned(), "cluster_manager".to_owned()],
                    version: "1.0.7".to_owned(),
                    attributes: BTreeMap::new(),
                    present: true,
                    placement_version: quorix_common::HISTORY_PLACEMENT_VERSION,
                    process_id: format!("p-{id}"),
                },
            })
            .expect("join");
    }
    raw_store
        .apply_delta_sync(ClusterStateDelta::SetPlacementVersion {
            version: quorix_common::PLACEMENT_VERSION,
            nodes: vec![id_a.clone(), id_b.clone()],
        })
        .expect("v1");
    for id in [&id_a, &id_b] {
        raw_store
            .apply_delta_sync(ClusterStateDelta::NodeJoined {
                node: ClusterNode {
                    id: id.clone(),
                    raft_id: ClusterNode::raft_id_for(id),
                    name: id.as_str().to_owned(),
                    control_addr: "127.0.0.1:1".to_owned(),
                    data_addr: "127.0.0.1:2".to_owned(),
                    http_addr: "127.0.0.1:3".to_owned(),
                    roles: vec!["data".to_owned(), "cluster_manager".to_owned()],
                    version: "1.0.7".to_owned(),
                    attributes: BTreeMap::new(),
                    present: true,
                    placement_version: quorix_common::HISTORY_PLACEMENT_VERSION,
                    process_id: format!("p-{id}-v3"),
                },
            })
            .expect("re-announce v3");
    }
    raw_store
        .apply_delta_sync(ClusterStateDelta::SetPlacementVersion {
            version: quorix_common::HISTORY_PLACEMENT_VERSION,
            nodes: vec![id_a.clone(), id_b.clone()],
        })
        .expect("v3");

    let uuid = fresh_uuid();
    raw_store
        .apply_delta_sync(ClusterStateDelta::CreateIndex {
            uuid,
            name: "safe".to_owned(),
            settings: quorix_common::IndexSettings::new(1, 1),
            mapping: quorix_common::IndexMapping::default(),
            shards: Vec::new(),
            primary_terms: Vec::new(),
        })
        .expect("create");
    let key0 = ShardKey::new(uuid, 0);
    let primary_id = raw_store
        .current_state()
        .index_by_uuid(&uuid)
        .expect("meta")
        .allocation
        .primary
        .clone()
        .expect("primary");
    let other_id = if primary_id == id_a {
        id_b.clone()
    } else {
        id_a.clone()
    };

    let pers = Arc::new(TrackingPersistence {
        history: Mutex::new(BTreeMap::new()),
        discarded: Mutex::new(Vec::new()),
        deleted: Mutex::new(Vec::new()),
        reset: Mutex::new(Vec::new()),
    });
    let pools = Arc::new(ThreadPoolRegistry::with_default_for_cores(2).expect("pools"));
    let engine = crate::engine_with_engine_store_and_persistence(
        EngineMetadataStore::from_sync(Arc::clone(&gated) as Arc<dyn SyncMetadataStore>),
        pools,
        DEFAULT_INDEXING_BUFFER_BYTES,
        Some(Arc::clone(&pers) as Arc<dyn NodePersistence>),
    )
    .expect("engine");
    struct PeerHistoryCluster {
        me: NodeId,
        answer: Mutex<quorix_common::QuorixResult<crate::cluster_service::ShardHistoryInfo>>,
    }

    impl crate::cluster_service::ClusterService for PeerHistoryCluster {
        fn local_node_id(&self) -> NodeId {
            self.me.clone()
        }
        fn cluster_manager(&self) -> Option<NodeId> {
            Some(self.me.clone())
        }
        fn is_clustered(&self) -> bool {
            true
        }
        fn node_http(
            &self,
            node: &NodeId,
            _request: crate::cluster_service::NodeHttpRequest,
        ) -> BoxFuture<'_, quorix_common::QuorixResult<crate::cluster_service::NodeHttpResponse>>
        {
            let reason = format!("unused node_http to {node}");
            Box::pin(std::future::ready(Err(QuorixError::IllegalState {
                reason,
            })))
        }
        fn shard_history_blocking(
            &self,
            _node: &NodeId,
            _index_uuid: quorix_common::IndexUuid,
            _index_name: &str,
            _shard: u32,
            _timeout: std::time::Duration,
        ) -> quorix_common::QuorixResult<crate::cluster_service::ShardHistoryInfo> {
            self.answer.lock().unwrap().clone()
        }
    }

    let peer_cluster = Arc::new(PeerHistoryCluster {
        me: primary_id.clone(),
        answer: Mutex::new(Err(QuorixError::ServiceUnavailable {
            reason: "peer unreachable".to_owned(),
        })),
    });
    engine
        .set_cluster(Arc::clone(&peer_cluster) as Arc<dyn crate::cluster_service::ClusterService>);
    engine.apply_cluster_state().expect("initial follow");
    assert!(engine.has_local_copy(uuid));

    // Simulate a node that restarted with a newer state (primary replaced on other_id with
    // history_id > 0) before catching up to the leader.
    raw_store
        .apply_delta_sync(ClusterStateDelta::NodeLeft {
            node_id: primary_id.clone(),
        })
        .expect("leave");
    raw_store
        .apply_delta_sync(ClusterStateDelta::AllocatePrimary {
            index_uuid: uuid,
            shard: 0,
            node_id: other_id.clone(),
            empty: true,
            accept_data_loss: true,
            defer_replicas: false,
        })
        .expect("empty primary on other");
    let new_history_id = raw_store
        .current_state()
        .index_by_uuid(&uuid)
        .expect("meta")
        .allocation
        .history_id;
    assert!(new_history_id > 0);
    raw_store
        .apply_delta_sync(ClusterStateDelta::NodeJoined {
            node: ClusterNode {
                id: primary_id.clone(),
                raft_id: ClusterNode::raft_id_for(&primary_id),
                name: primary_id.as_str().to_owned(),
                control_addr: "127.0.0.1:1".to_owned(),
                data_addr: "127.0.0.1:2".to_owned(),
                http_addr: "127.0.0.1:3".to_owned(),
                roles: vec!["data".to_owned(), "cluster_manager".to_owned()],
                version: "1.0.7".to_owned(),
                attributes: BTreeMap::new(),
                present: true,
                placement_version: quorix_common::HISTORY_PLACEMENT_VERSION,
                process_id: "p-returned".to_owned(),
            },
        })
        .expect("return");

    gated.caught_up.store(false, Ordering::Release);
    engine
        .apply_cluster_state()
        .expect("deferred while not caught up");
    assert!(
        !engine.has_local_copy(uuid),
        "stale unit must still be detached from memory"
    );
    assert!(
        pers.discarded.lock().unwrap().is_empty(),
        "must not discard disk copy before caught up"
    );
    assert!(
        pers.deleted.lock().unwrap().is_empty(),
        "must not delete disk copy before caught up"
    );

    // If local_history_id returns Err even after catching up, fail closed and keep disk files.
    pers.history.lock().unwrap().insert(
        key0,
        Err(QuorixError::Io {
            reason: "simulated marker read failure".to_owned(),
            caused_by: None,
        }),
    );
    gated.caught_up.store(true, Ordering::Release);
    let err = engine
        .apply_cluster_state()
        .expect_err("history read error must surface");
    assert!(err.to_string().contains("simulated marker read failure"));
    assert!(
        pers.discarded.lock().unwrap().is_empty(),
        "must fail closed and keep disk copy when HISTORY_ID cannot be read"
    );

    // Caught up with mismatched HISTORY_ID, but peer does not confirm (unreachable, closed, or
    // still on the old history): files must stay on disk and deferred_history_ops must stay true.
    pers.history.lock().unwrap().insert(key0, Ok(Some(0)));
    for reply in [
        Err(QuorixError::ServiceUnavailable {
            reason: "peer unreachable".to_owned(),
        }),
        Ok(crate::cluster_service::ShardHistoryInfo {
            has_data: true,
            is_open: false,
            history_id: Some(new_history_id),
        }),
        Ok(crate::cluster_service::ShardHistoryInfo {
            has_data: true,
            is_open: true,
            history_id: Some(0),
        }),
    ] {
        *peer_cluster.answer.lock().unwrap() = reply;
        engine
            .apply_cluster_state()
            .expect("unconfirmed peer defers cleanup");
        assert!(
            pers.discarded.lock().unwrap().is_empty(),
            "must keep stale disk copy until a present in-sync peer confirms the new history is open"
        );
        assert!(engine.has_deferred_history_ops());
    }

    // Once the present in-sync peer confirms it has the shard open under the new history_id, the
    // returning node discards its stale copy at the exact same state_version.
    *peer_cluster.answer.lock().unwrap() = Ok(crate::cluster_service::ShardHistoryInfo {
        has_data: true,
        is_open: true,
        history_id: Some(new_history_id),
    });
    engine
        .apply_cluster_state()
        .expect("cleanup runs after peer confirms history");
    assert_eq!(*pers.discarded.lock().unwrap(), vec![key0]);
    assert!(pers.reset.lock().unwrap().is_empty());
    assert!(!engine.has_deferred_history_ops());
}

#[test]
fn stale_state_keeps_files_until_caught_up_then_removes_moved_and_deleted_copies() {
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::Duration;

    use quorix_common::{
        ApplyOutcome, BoxFuture, ClusterNode, ClusterState, IndexUuid, SegmentUlid, ShardKey,
    };

    use crate::engine::{NodePersistence, SyncMetadataStore, WalOp};

    struct GatedStore {
        inner: Arc<LocalWalMetadataStore>,
        caught_up: AtomicBool,
    }

    impl MetadataStore for GatedStore {
        fn current_state(&self) -> Arc<ClusterState> {
            self.inner.current_state()
        }

        fn last_leader_contact_ms(&self) -> u64 {
            self.inner.last_leader_contact_ms()
        }

        fn is_caught_up(&self) -> bool {
            self.caught_up.load(Ordering::Acquire)
        }

        fn wait_for_security_epoch(
            &self,
            epoch: u64,
            timeout: Duration,
        ) -> BoxFuture<'_, quorix_common::QuorixResult<()>> {
            self.inner.wait_for_security_epoch(epoch, timeout)
        }

        fn apply_delta(
            &self,
            delta: ClusterStateDelta,
        ) -> BoxFuture<'_, quorix_common::QuorixResult<ApplyOutcome>> {
            self.inner.apply_delta(delta)
        }

        fn subscribe(&self) -> tokio::sync::watch::Receiver<u64> {
            self.inner.subscribe()
        }

        fn wait_for_state_version(
            &self,
            version: u64,
            timeout: Duration,
        ) -> BoxFuture<'_, quorix_common::QuorixResult<()>> {
            self.inner.wait_for_state_version(version, timeout)
        }
    }

    impl SyncMetadataStore for GatedStore {
        fn apply_delta_sync(
            &self,
            delta: ClusterStateDelta,
        ) -> quorix_common::QuorixResult<ApplyOutcome> {
            self.inner.apply_delta_sync(delta)
        }
    }

    struct DeleteTracker {
        deleted: Mutex<Vec<ShardKey>>,
    }

    impl NodePersistence for DeleteTracker {
        fn on_index_created(
            &self,
            _index: &str,
            _key: ShardKey,
        ) -> quorix_common::QuorixResult<()> {
            Ok(())
        }

        fn on_index_deleted(&self, _index: &str, key: ShardKey) -> quorix_common::QuorixResult<()> {
            self.deleted.lock().unwrap().push(key);
            Ok(())
        }

        fn on_wal_record(
            &self,
            _index: &str,
            _key: ShardKey,
            _expected_epoch: u64,
            _op: &WalOp<'_>,
        ) -> quorix_common::QuorixResult<()> {
            Ok(())
        }

        fn on_segment_flushed(
            &self,
            _index: &str,
            _key: ShardKey,
            _expected_epoch: u64,
            _ulid: SegmentUlid,
            _doc_count: u32,
            _qseg_bytes: &[u8],
            _file_xxh3_128: u128,
            _active_segments: &[(SegmentUlid, u32, u64, u128)],
            _max_seq_no: u64,
            _primary_term: u64,
        ) -> quorix_common::QuorixResult<()> {
            Ok(())
        }
    }

    let make_node = |id: &NodeId, present: bool| ClusterNode {
        id: id.clone(),
        raft_id: ClusterNode::raft_id_for(id),
        name: id.as_str().to_owned(),
        control_addr: "127.0.0.1:1".to_owned(),
        data_addr: "127.0.0.1:2".to_owned(),
        http_addr: "127.0.0.1:3".to_owned(),
        roles: vec!["data".to_owned(), "cluster_manager".to_owned()],
        version: "1.0.6".to_owned(),
        attributes: std::collections::BTreeMap::new(),
        present,
        placement_version: quorix_common::PLACEMENT_VERSION,
        process_id: format!("p-{id}"),
    };

    let raw = Arc::new(LocalWalMetadataStore::in_memory(fresh_uuid(), "stale106"));
    let gated = Arc::new(GatedStore {
        inner: Arc::clone(&raw),
        caught_up: AtomicBool::new(true),
    });
    let id_a: NodeId = "node-a".parse().expect("id");
    let id_b: NodeId = "node-b".parse().expect("id");
    for id in [&id_a, &id_b] {
        raw.apply_delta_sync(ClusterStateDelta::NodeJoined {
            node: make_node(id, true),
        })
        .expect("join");
    }
    raw.apply_delta_sync(ClusterStateDelta::SetPlacementVersion {
        version: quorix_common::PLACEMENT_VERSION,
        nodes: vec![id_a.clone(), id_b.clone()],
    })
    .expect("v1");

    let uuid = fresh_uuid();
    raw.apply_delta_sync(ClusterStateDelta::CreateIndex {
        uuid,
        name: "moved".to_owned(),
        settings: quorix_common::IndexSettings::new(1, 0),
        mapping: quorix_common::IndexMapping::default(),
        shards: Vec::new(),
        primary_terms: Vec::new(),
    })
    .expect("create");
    let key0 = ShardKey::new(uuid, 0);
    let primary = raw
        .current_state()
        .index_by_uuid(&uuid)
        .expect("meta")
        .allocation
        .primary
        .clone()
        .expect("primary");
    let other = if primary == id_a {
        id_b.clone()
    } else {
        id_a.clone()
    };

    let tracker = Arc::new(DeleteTracker {
        deleted: Mutex::new(Vec::new()),
    });
    let pools = Arc::new(ThreadPoolRegistry::with_default_for_cores(2).expect("pools"));
    let engine = crate::engine_with_engine_store_and_persistence(
        EngineMetadataStore::from_sync(Arc::clone(&gated) as Arc<dyn SyncMetadataStore>),
        pools,
        DEFAULT_INDEXING_BUFFER_BYTES,
        Some(Arc::clone(&tracker) as Arc<dyn NodePersistence>),
    )
    .expect("engine");
    engine.set_cluster(Arc::new(StandaloneCluster::new(primary.clone())));
    engine.apply_cluster_state().expect("initial follow");
    assert!(engine.has_local_copy(uuid));

    // Move the copy to `other`, finish the move, then simulate restarting with that old state
    // before catching up.
    let complete_move = |idx: IndexUuid, from: &NodeId, to: &NodeId| {
        let meta = raw
            .current_state()
            .index_by_uuid(&idx)
            .cloned()
            .expect("meta");
        raw.apply_delta_sync(ClusterStateDelta::MoveCopy {
            index_uuid: idx,
            shard: 0,
            from_node: from.clone(),
            to_node: to.clone(),
        })
        .expect("move");
        let rec_id = raw
            .current_state()
            .index_by_uuid(&idx)
            .and_then(|m| m.allocation.recovery_ids.get(to).copied());
        raw.apply_delta_sync(ClusterStateDelta::CopyStarted {
            index_uuid: idx,
            shard: 0,
            node_id: to.clone(),
            primary_term: meta.allocation.primary_term,
            recovery_id: rec_id,
        })
        .expect("copy started");
        raw.apply_delta_sync(ClusterStateDelta::MoveFinished {
            index_uuid: idx,
            shard: 0,
            source: from.clone(),
            target: to.clone(),
            primary_term: meta.allocation.primary_term,
        })
        .expect("move finished");
    };
    complete_move(uuid, &primary, &other);

    gated.caught_up.store(false, Ordering::Release);
    engine
        .apply_cluster_state()
        .expect("deferred while not caught up");
    assert!(
        !engine.has_local_copy(uuid),
        "copy must be detached from memory"
    );
    assert!(
        tracker.deleted.lock().unwrap().is_empty(),
        "must not delete moved copy before caught up"
    );

    // Once caught up with the exact same state_version still saying moved away, files are deleted.
    gated.caught_up.store(true, Ordering::Release);
    engine
        .apply_cluster_state()
        .expect("cleanup runs after caught up");
    assert_eq!(*tracker.deleted.lock().unwrap(), vec![key0]);

    // Also verify an index missing from the state (e.g. old snapshot) is never deleted before
    // catch-up, and is deleted once caught up with the same state_version.
    let uuid_del = fresh_uuid();
    raw.apply_delta_sync(ClusterStateDelta::CreateIndex {
        uuid: uuid_del,
        name: "gone".to_owned(),
        settings: quorix_common::IndexSettings::new(1, 0),
        mapping: quorix_common::IndexMapping::default(),
        shards: Vec::new(),
        primary_terms: Vec::new(),
    })
    .expect("create gone");
    let gone_primary = raw
        .current_state()
        .index_by_uuid(&uuid_del)
        .expect("meta")
        .allocation
        .primary
        .clone()
        .expect("primary");
    engine.set_cluster(Arc::new(StandaloneCluster::new(gone_primary)));
    engine.apply_cluster_state().expect("follow gone");
    assert!(engine.has_local_copy(uuid_del));

    raw.apply_delta_sync(ClusterStateDelta::DeleteIndex {
        index_uuid: uuid_del,
    })
    .expect("delete gone");
    tracker.deleted.lock().unwrap().clear();
    gated.caught_up.store(false, Ordering::Release);
    engine
        .apply_cluster_state()
        .expect("deferred delete while not caught up");
    assert!(!engine.has_local_copy(uuid_del));
    assert!(
        tracker.deleted.lock().unwrap().is_empty(),
        "must not delete unknown index before caught up"
    );

    gated.caught_up.store(true, Ordering::Release);
    engine
        .apply_cluster_state()
        .expect("cleanup deleted index after caught up");
    assert_eq!(
        *tracker.deleted.lock().unwrap(),
        vec![ShardKey::new(uuid_del, 0)]
    );
    // Moved away and back before catching up: files are never deleted.
    let uuid_back = fresh_uuid();
    raw.apply_delta_sync(ClusterStateDelta::CreateIndex {
        uuid: uuid_back,
        name: "back".to_owned(),
        settings: quorix_common::IndexSettings::new(1, 0),
        mapping: quorix_common::IndexMapping::default(),
        shards: Vec::new(),
        primary_terms: Vec::new(),
    })
    .expect("create back");
    let back_p = raw
        .current_state()
        .index_by_uuid(&uuid_back)
        .expect("meta")
        .allocation
        .primary
        .clone()
        .expect("primary");
    let back_other = if back_p == id_a {
        id_b.clone()
    } else {
        id_a.clone()
    };
    engine.set_cluster(Arc::new(StandaloneCluster::new(back_p.clone())));
    engine.apply_cluster_state().expect("follow back");
    assert!(engine.has_local_copy(uuid_back));

    complete_move(uuid_back, &back_p, &back_other);

    tracker.deleted.lock().unwrap().clear();
    gated.caught_up.store(false, Ordering::Release);
    engine
        .apply_cluster_state()
        .expect("old state before catch-up");
    assert!(
        tracker.deleted.lock().unwrap().is_empty(),
        "old moved-away state must not delete files"
    );

    complete_move(uuid_back, &back_other, &back_p);

    gated.caught_up.store(true, Ordering::Release);
    engine
        .apply_cluster_state()
        .expect("caught up with copy moved back");
    assert!(
        tracker.deleted.lock().unwrap().is_empty(),
        "files must survive when copy moved away and back before catch-up"
    );
}

#[test]
fn plugin_state_follows_last_raft_entry_after_two_local_writes() {
    use std::sync::Mutex;

    use quorix_common::{ApplyOutcome, BoxFuture, ClusterState};

    use crate::engine::SyncMetadataStore;

    // Exposes a selectable committed snapshot while forwarding writes to the underlying store,
    // letting the test deliver state K (S_616) and then state K+1 (S_745) to `apply_cluster_state`
    // after both writes have already completed locally.
    struct StepStore {
        inner: Arc<LocalWalMetadataStore>,
        view: Mutex<Arc<ClusterState>>,
    }

    impl MetadataStore for StepStore {
        fn current_state(&self) -> Arc<ClusterState> {
            Arc::clone(&self.view.lock().unwrap())
        }

        fn last_leader_contact_ms(&self) -> u64 {
            self.inner.last_leader_contact_ms()
        }

        fn is_caught_up(&self) -> bool {
            true
        }

        fn wait_for_security_epoch(
            &self,
            epoch: u64,
            timeout: std::time::Duration,
        ) -> BoxFuture<'_, quorix_common::QuorixResult<()>> {
            self.inner.wait_for_security_epoch(epoch, timeout)
        }

        fn apply_delta(
            &self,
            delta: ClusterStateDelta,
        ) -> BoxFuture<'_, quorix_common::QuorixResult<ApplyOutcome>> {
            self.inner.apply_delta(delta)
        }

        fn subscribe(&self) -> tokio::sync::watch::Receiver<u64> {
            self.inner.subscribe()
        }

        fn wait_for_state_version(
            &self,
            version: u64,
            timeout: std::time::Duration,
        ) -> BoxFuture<'_, quorix_common::QuorixResult<()>> {
            self.inner.wait_for_state_version(version, timeout)
        }
    }

    impl SyncMetadataStore for StepStore {
        fn apply_delta_sync(
            &self,
            delta: ClusterStateDelta,
        ) -> quorix_common::QuorixResult<ApplyOutcome> {
            self.inner.apply_delta_sync(delta)
        }
    }

    let raw = Arc::new(LocalWalMetadataStore::in_memory(
        fresh_uuid(),
        "plugin-order",
    ));
    let step = Arc::new(StepStore {
        inner: Arc::clone(&raw),
        view: Mutex::new(raw.current_state()),
    });
    let pools = Arc::new(ThreadPoolRegistry::with_default_for_cores(2).expect("pools"));
    let engine = crate::engine_with_engine_store_and_persistence(
        EngineMetadataStore::from_sync(Arc::clone(&step) as Arc<dyn SyncMetadataStore>),
        pools,
        DEFAULT_INDEXING_BUFFER_BYTES,
        None,
    )
    .expect("engine");
    let id_a: NodeId = "node-a".parse().expect("id");
    engine.set_cluster(Arc::new(StandaloneCluster::new(id_a)));

    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("rt");
    let admin = quorix_common::SecurityContext::unrestricted();
    let put_transform = |desc: &str| {
        let body = json!({"transform": {
            "description": desc, "source_index": "src", "target_index": "dst",
            "schedule": {"interval": {"period": 1, "unit": "Minutes"}},
            "enabled": true, "continuous": false, "page_size": 100,
            "data_selection_query": {"match_all": {}},
            "groups": [{"terms": {"source_field": "host.keyword", "target_field": "host"}}],
            "aggregations": [{"sum": {"source_field": "v", "target_field": "total"}}]}}
        );
        let req = quorix_plugins::PluginRequest {
            method: "PUT".to_owned(),
            path: "/_plugins/_transform/per_host".to_owned(),
            query: std::collections::BTreeMap::new(),
            headers: std::collections::BTreeMap::new(),
            body: body.to_string().into_bytes(),
            path_params: std::collections::BTreeMap::new(),
        };
        rt.block_on(engine.plugin_registry().dispatch(req, &admin))
            .expect("route matched")
            .expect("dispatch ok")
    };
    let get_description = || -> String {
        let req = quorix_plugins::PluginRequest {
            method: "GET".to_owned(),
            path: "/_plugins/_transform/per_host".to_owned(),
            query: std::collections::BTreeMap::new(),
            headers: std::collections::BTreeMap::new(),
            body: Vec::new(),
            path_params: std::collections::BTreeMap::new(),
        };
        let resp = rt
            .block_on(engine.plugin_registry().dispatch(req, &admin))
            .expect("route matched")
            .expect("get ok");
        let val: serde_json::Value = serde_json::from_slice(&resp.body).expect("json");
        val["transform"]["description"]
            .as_str()
            .unwrap_or_default()
            .to_owned()
    };

    // Commit S_1 (state K) and S_2 (state K+1) before the follower observes either state.
    assert_eq!(put_transform("s-616").status, 201);
    let state_k = raw.current_state();
    assert_eq!(put_transform("s-745").status, 200);
    let state_k1 = raw.current_state();

    *step.view.lock().unwrap() = state_k;
    engine.apply_cluster_state().expect("apply state K");
    *step.view.lock().unwrap() = state_k1;
    engine.apply_cluster_state().expect("apply state K+1");
    assert_eq!(
        get_description(),
        "s-745",
        "node must end with state K+1 instead of reverting to K and skipping K+1"
    );

    // A newer remote commit at K+2 must still be applied.
    let remote_raw = raw
        .current_state()
        .custom_value("plugin_state", "rollup")
        .expect("rollup state")
        .replace("s-745", "s-999");
    raw.apply_delta_sync(ClusterStateDelta::PutCustom {
        kind: "plugin_state".to_owned(),
        id: "rollup".to_owned(),
        value: remote_raw,
    })
    .expect("remote write K+2");
    *step.view.lock().unwrap() = raw.current_state();
    engine.apply_cluster_state().expect("apply state K+2");
    assert_eq!(get_description(), "s-999");
}

#[test]
fn security_config_follows_last_committed_entry_after_two_local_writes() {
    use std::sync::Mutex;

    use quorix_common::{ApplyOutcome, BoxFuture, ClusterState};

    use crate::engine::SyncMetadataStore;

    struct StepStore {
        inner: Arc<LocalWalMetadataStore>,
        view: Mutex<Arc<ClusterState>>,
    }

    impl MetadataStore for StepStore {
        fn current_state(&self) -> Arc<ClusterState> {
            Arc::clone(&self.view.lock().unwrap())
        }

        fn last_leader_contact_ms(&self) -> u64 {
            self.inner.last_leader_contact_ms()
        }

        fn is_caught_up(&self) -> bool {
            true
        }

        fn wait_for_security_epoch(
            &self,
            epoch: u64,
            timeout: std::time::Duration,
        ) -> BoxFuture<'_, quorix_common::QuorixResult<()>> {
            self.inner.wait_for_security_epoch(epoch, timeout)
        }

        fn apply_delta(
            &self,
            delta: ClusterStateDelta,
        ) -> BoxFuture<'_, quorix_common::QuorixResult<ApplyOutcome>> {
            self.inner.apply_delta(delta)
        }

        fn subscribe(&self) -> tokio::sync::watch::Receiver<u64> {
            self.inner.subscribe()
        }

        fn wait_for_state_version(
            &self,
            version: u64,
            timeout: std::time::Duration,
        ) -> BoxFuture<'_, quorix_common::QuorixResult<()>> {
            self.inner.wait_for_state_version(version, timeout)
        }
    }

    impl SyncMetadataStore for StepStore {
        fn apply_delta_sync(
            &self,
            delta: ClusterStateDelta,
        ) -> quorix_common::QuorixResult<ApplyOutcome> {
            self.inner.apply_delta_sync(delta)
        }
    }

    let raw = Arc::new(LocalWalMetadataStore::in_memory(fresh_uuid(), "sec-order"));
    let step = Arc::new(StepStore {
        inner: Arc::clone(&raw),
        view: Mutex::new(raw.current_state()),
    });
    let pools = Arc::new(ThreadPoolRegistry::with_default_for_cores(2).expect("pools"));
    let engine = crate::engine_with_engine_store_and_persistence(
        EngineMetadataStore::from_sync(Arc::clone(&step) as Arc<dyn SyncMetadataStore>),
        pools,
        DEFAULT_INDEXING_BUFFER_BYTES,
        None,
    )
    .expect("engine");
    let id_a: NodeId = "node-a".parse().expect("id");
    engine.set_cluster(Arc::new(StandaloneCluster::new(id_a)));

    engine
        .security_config_store
        .upsert_resource("roles", "r1", json!({"description": "v1"}), "admin")
        .expect("write v1");
    let state_k = raw.current_state();
    *step.view.lock().unwrap() = Arc::clone(&state_k);

    engine
        .security_config_store
        .upsert_resource("roles", "r1", json!({"description": "v2"}), "admin")
        .expect("write v2");
    let state_k1 = raw.current_state();
    *step.view.lock().unwrap() = Arc::clone(&state_k1);

    *step.view.lock().unwrap() = state_k;
    engine.apply_cluster_state().expect("apply state K");
    *step.view.lock().unwrap() = state_k1;
    engine.apply_cluster_state().expect("apply state K+1");

    let roles = engine.security_config_store.get_raw("roles");
    assert_eq!(
        roles["r1"]["description"], "v2",
        "node must keep the last committed security configuration"
    );

    let mut remote_doc: serde_json::Value = serde_json::from_str(
        raw.current_state()
            .custom_value("security", "roles")
            .expect("roles doc"),
    )
    .expect("json");
    remote_doc["epoch"] = json!(remote_doc["epoch"].as_u64().unwrap_or(0) + 1);
    remote_doc["value"]["r1"]["description"] = json!("v3");
    raw.apply_delta_sync(ClusterStateDelta::PutCustom {
        kind: "security".to_owned(),
        id: "roles".to_owned(),
        value: remote_doc.to_string(),
    })
    .expect("remote write K+2");
    *step.view.lock().unwrap() = raw.current_state();
    engine.apply_cluster_state().expect("apply state K+2");
    assert_eq!(
        engine.security_config_store.get_raw("roles")["r1"]["description"],
        "v3"
    );
}

#[test]
fn custom_state_subsystems_follow_last_committed_entry_after_two_local_writes() {
    use std::sync::Mutex;

    use quorix_common::{ApplyOutcome, BoxFuture, ClusterState};

    use crate::durable_state::{
        KIND_DATASOURCE, KIND_ML_STATE, KIND_SNAPSHOT_REPOSITORY, KIND_SQL_SETTINGS,
        SQL_SETTINGS_ID,
    };
    use crate::engine::SyncMetadataStore;

    struct StepStore {
        inner: Arc<LocalWalMetadataStore>,
        view: Mutex<Arc<ClusterState>>,
    }

    impl MetadataStore for StepStore {
        fn current_state(&self) -> Arc<ClusterState> {
            Arc::clone(&self.view.lock().unwrap())
        }

        fn last_leader_contact_ms(&self) -> u64 {
            self.inner.last_leader_contact_ms()
        }

        fn is_caught_up(&self) -> bool {
            true
        }

        fn wait_for_security_epoch(
            &self,
            epoch: u64,
            timeout: std::time::Duration,
        ) -> BoxFuture<'_, quorix_common::QuorixResult<()>> {
            self.inner.wait_for_security_epoch(epoch, timeout)
        }

        fn apply_delta(
            &self,
            delta: ClusterStateDelta,
        ) -> BoxFuture<'_, quorix_common::QuorixResult<ApplyOutcome>> {
            self.inner.apply_delta(delta)
        }

        fn subscribe(&self) -> tokio::sync::watch::Receiver<u64> {
            self.inner.subscribe()
        }

        fn wait_for_state_version(
            &self,
            version: u64,
            timeout: std::time::Duration,
        ) -> BoxFuture<'_, quorix_common::QuorixResult<()>> {
            self.inner.wait_for_state_version(version, timeout)
        }
    }

    impl SyncMetadataStore for StepStore {
        fn apply_delta_sync(
            &self,
            delta: ClusterStateDelta,
        ) -> quorix_common::QuorixResult<ApplyOutcome> {
            self.inner.apply_delta_sync(delta)
        }
    }

    let raw = Arc::new(LocalWalMetadataStore::in_memory(
        fresh_uuid(),
        "custom-order",
    ));
    let step = Arc::new(StepStore {
        inner: Arc::clone(&raw),
        view: Mutex::new(raw.current_state()),
    });
    let pools = Arc::new(ThreadPoolRegistry::with_default_for_cores(2).expect("pools"));
    let engine = crate::engine_with_engine_store_and_persistence(
        EngineMetadataStore::from_sync(Arc::clone(&step) as Arc<dyn SyncMetadataStore>),
        pools,
        DEFAULT_INDEXING_BUFFER_BYTES,
        None,
    )
    .expect("engine");
    let id_a: NodeId = "node-a".parse().expect("id");
    engine.set_cluster(Arc::new(StandaloneCluster::new(id_a)));

    let ml_doc = |label: &str| -> String {
        let mut root: serde_json::Value =
            serde_json::from_str(&engine.ml_state().export_json()).expect("ml json");
        root["model_groups"]["g1"] = json!({"name": label});
        root.to_string()
    };
    let ds_write = |desc: &str| {
        let rec = crate::sql_ppl_handler::parse_datasource_record(&json!({
            "name": "ds1",
            "connector": "OPENSEARCH",
            "description": desc,
        }))
        .expect("datasource");
        engine.sql_ppl_service.datasources.upsert(rec.clone());
        engine
            .persist_own_custom(KIND_DATASOURCE, "ds1", rec.to_stored_json().to_string())
            .expect("persist ds");
    };
    let repo_doc = |base: &str| -> String {
        json!({"type": "sim", "settings": {"base_path": base}}).to_string()
    };
    let repo_write = |base: &str| {
        let doc = repo_doc(base);
        engine
            .snapshot_engine
            .repositories()
            .create_from_json("repo1", doc.as_bytes())
            .expect("repo create");
        engine
            .persist_own_custom(KIND_SNAPSHOT_REPOSITORY, "repo1", doc)
            .expect("persist repo");
    };

    let ml_v1 = ml_doc("v1");
    engine.ml_state().import_json(&ml_v1).expect("ml v1");
    engine
        .persist_own_custom(KIND_ML_STATE, "all", ml_v1)
        .expect("persist ml v1");
    *step.view.lock().unwrap() = raw.current_state();
    let sql_v1 = engine
        .sql_ppl_service
        .update_settings(&json!({"plugins.query.size_limit": 11}))
        .to_json()
        .to_string();
    engine
        .persist_own_custom(KIND_SQL_SETTINGS, SQL_SETTINGS_ID, sql_v1)
        .expect("persist sql v1");
    *step.view.lock().unwrap() = raw.current_state();
    ds_write("v1");
    *step.view.lock().unwrap() = raw.current_state();
    repo_write("v1");
    let state_v1 = raw.current_state();
    *step.view.lock().unwrap() = Arc::clone(&state_v1);

    let ml_v2 = ml_doc("v2");
    engine.ml_state().import_json(&ml_v2).expect("ml v2");
    engine
        .persist_own_custom(KIND_ML_STATE, "all", ml_v2)
        .expect("persist ml v2");
    *step.view.lock().unwrap() = raw.current_state();
    let sql_v2 = engine
        .sql_ppl_service
        .update_settings(&json!({"plugins.query.size_limit": 22}))
        .to_json()
        .to_string();
    engine
        .persist_own_custom(KIND_SQL_SETTINGS, SQL_SETTINGS_ID, sql_v2)
        .expect("persist sql v2");
    *step.view.lock().unwrap() = raw.current_state();
    ds_write("v2");
    *step.view.lock().unwrap() = raw.current_state();
    repo_write("v2");
    let state_v2 = raw.current_state();
    *step.view.lock().unwrap() = Arc::clone(&state_v2);

    *step.view.lock().unwrap() = Arc::clone(&state_v1);
    engine.apply_cluster_state().expect("apply v1");
    *step.view.lock().unwrap() = state_v2;
    engine.apply_cluster_state().expect("apply v2");

    let ml_now: serde_json::Value =
        serde_json::from_str(&engine.ml_state().export_json()).expect("ml now");
    assert_eq!(ml_now["model_groups"]["g1"]["name"], "v2");
    assert_eq!(engine.sql_ppl_service.settings().query_size_limit, 22);
    assert_eq!(
        engine
            .sql_ppl_service
            .datasources
            .get("ds1")
            .expect("ds1")
            .description
            .as_deref(),
        Some("v2")
    );
    assert_eq!(
        engine
            .snapshot_engine
            .repositories()
            .get("repo1")
            .expect("repo1")
            .base_path,
        "v2"
    );

    // Remote v3 commits must still be applied.
    raw.apply_delta_sync(ClusterStateDelta::PutCustom {
        kind: KIND_ML_STATE.to_owned(),
        id: "all".to_owned(),
        value: ml_doc("v3"),
    })
    .expect("remote ml v3");
    raw.apply_delta_sync(ClusterStateDelta::PutCustom {
        kind: KIND_SQL_SETTINGS.to_owned(),
        id: SQL_SETTINGS_ID.to_owned(),
        value: json!({"plugins.query.size_limit": 33}).to_string(),
    })
    .expect("remote sql v3");
    let ds_v3 = crate::sql_ppl_handler::parse_datasource_record(&json!({
        "name": "ds1",
        "connector": "OPENSEARCH",
        "description": "v3",
    }))
    .expect("ds v3");
    raw.apply_delta_sync(ClusterStateDelta::PutCustom {
        kind: KIND_DATASOURCE.to_owned(),
        id: "ds1".to_owned(),
        value: ds_v3.to_stored_json().to_string(),
    })
    .expect("remote ds v3");
    raw.apply_delta_sync(ClusterStateDelta::PutCustom {
        kind: KIND_SNAPSHOT_REPOSITORY.to_owned(),
        id: "repo1".to_owned(),
        value: repo_doc("v3"),
    })
    .expect("remote repo v3");

    *step.view.lock().unwrap() = raw.current_state();
    engine.apply_cluster_state().expect("apply v3");

    let ml_after: serde_json::Value =
        serde_json::from_str(&engine.ml_state().export_json()).expect("ml after");
    assert_eq!(ml_after["model_groups"]["g1"]["name"], "v3");
    assert_eq!(engine.sql_ppl_service.settings().query_size_limit, 33);
    assert_eq!(
        engine
            .sql_ppl_service
            .datasources
            .get("ds1")
            .expect("ds1 after")
            .description
            .as_deref(),
        Some("v3")
    );
    assert_eq!(
        engine
            .snapshot_engine
            .repositories()
            .get("repo1")
            .expect("repo1 after")
            .base_path,
        "v3"
    );

    // Local delete followed by a stale state where both exist must keep both entries deleted.
    engine.sql_ppl_service.datasources.delete("ds1");
    engine
        .remove_own_custom(KIND_DATASOURCE, "ds1")
        .expect("remove ds1");
    engine
        .snapshot_engine
        .repositories()
        .delete("repo1")
        .expect("remove repo1 local");
    engine
        .remove_own_custom(KIND_SNAPSHOT_REPOSITORY, "repo1")
        .expect("remove repo1");
    let state_deleted = raw.current_state();

    *step.view.lock().unwrap() = Arc::clone(&state_v1);
    engine.apply_cluster_state().expect("apply stale v1");
    assert!(engine.sql_ppl_service.datasources.get("ds1").is_none());
    assert!(engine.snapshot_engine.repositories().get("repo1").is_err());

    *step.view.lock().unwrap() = state_deleted;
    engine.apply_cluster_state().expect("apply deleted");
    assert!(engine.sql_ppl_service.datasources.get("ds1").is_none());
    assert!(engine.snapshot_engine.repositories().get("repo1").is_err());
}

#[test]
fn equal_value_newer_state_advances_version_and_blocks_older_follow() {
    use crate::durable_state::{
        KIND_DATASOURCE, KIND_ML_STATE, KIND_PLUGIN_STATE, KIND_SECURITY, KIND_SNAPSHOT_REPOSITORY,
        KIND_SQL_SETTINGS, SQL_SETTINGS_ID,
    };
    use crate::engine::SyncMetadataStore;

    let raw = Arc::new(LocalWalMetadataStore::in_memory(
        fresh_uuid(),
        "parallel-follow",
    ));
    let pools = Arc::new(ThreadPoolRegistry::with_default_for_cores(2).expect("pools"));
    let engine = crate::engine_with_engine_store_and_persistence(
        EngineMetadataStore::from_sync(Arc::clone(&raw) as Arc<dyn SyncMetadataStore>),
        pools,
        DEFAULT_INDEXING_BUFFER_BYTES,
        None,
    )
    .expect("engine");
    let id_a: NodeId = "node-a".parse().expect("id");
    engine.set_cluster(Arc::new(StandaloneCluster::new(id_a)));

    let sec_v1 = r#"{"epoch":1,"value":{"r1":{"description":"none"}}}"#.to_owned();
    let sec_v2 = r#"{"epoch":1,"value":{"r1":{"description":"granted"}}}"#.to_owned();
    let ml_v1 = {
        let mut root: serde_json::Value =
            serde_json::from_str(&engine.ml_state().export_json()).expect("ml json");
        root["model_groups"]["g1"] = json!({"name": "v1"});
        root.to_string()
    };
    let ml_v2 = {
        let mut root: serde_json::Value =
            serde_json::from_str(&engine.ml_state().export_json()).expect("ml json");
        root["model_groups"]["g1"] = json!({"name": "v2"});
        root.to_string()
    };
    let sql_v1 = json!({"plugins.query.size_limit": 11}).to_string();
    let sql_v2 = json!({"plugins.query.size_limit": 22}).to_string();
    let ds_v1 = crate::sql_ppl_handler::parse_datasource_record(&json!({
        "name": "ds1", "connector": "OPENSEARCH", "description": "v1",
    }))
    .expect("ds v1")
    .to_stored_json()
    .to_string();
    let ds_v2 = crate::sql_ppl_handler::parse_datasource_record(&json!({
        "name": "ds1", "connector": "OPENSEARCH", "description": "v2",
    }))
    .expect("ds v2")
    .to_stored_json()
    .to_string();
    let repo_v1 = json!({"type": "sim", "settings": {"base_path": "v1"}}).to_string();
    let repo_v2 = json!({"type": "sim", "settings": {"base_path": "v2"}}).to_string();

    let policy_json = |desc: &str| {
        json!({"policy": {
            "description": desc,
            "default_state": "init",
            "states": [{"name": "init", "actions": [], "transitions": []}],
        }})
        .to_string()
    };
    let ism_state_of = |desc: &str| -> String {
        use quorix_plugins::PluginRouter;
        let reg =
            quorix_plugins::IsmPluginRouter::new(quorix_plugins::IsmEngine::in_memory_default());
        let parsed = quorix_plugins::ism::engine::parse_policy_json(
            policy_json(desc).as_bytes(),
            Some("p1"),
            0,
        )
        .expect("parse");
        reg.engine().create_policy("p1", parsed).expect("create");
        reg.export_state().expect("export")
    };
    let ism_v1 = ism_state_of("v1");
    let ism_v2 = ism_state_of("v2");

    let put_all = |sec: &str, ml: &str, sql: &str, ds: &str, repo: &str, ism: &str| {
        for (kind, id, value) in [
            (KIND_SECURITY, "roles", sec),
            (KIND_ML_STATE, "all", ml),
            (KIND_SQL_SETTINGS, SQL_SETTINGS_ID, sql),
            (KIND_DATASOURCE, "ds1", ds),
            (KIND_SNAPSHOT_REPOSITORY, "repo1", repo),
            (KIND_PLUGIN_STATE, "ism", ism),
        ] {
            raw.apply_delta_sync(ClusterStateDelta::PutCustom {
                kind: kind.to_owned(),
                id: id.to_owned(),
                value: value.to_owned(),
            })
            .expect("put custom");
        }
        raw.current_state()
    };

    // V1 holds the baseline values; V2 changes every key; V3 restores the exact V1 values.
    let state_v1 = put_all(&sec_v1, &ml_v1, &sql_v1, &ds_v1, &repo_v1, &ism_v1);
    let (res, deferred) = engine.follow_custom(&state_v1, None);
    res.expect("follow v1");
    assert!(!deferred);

    let state_v2 = put_all(&sec_v2, &ml_v2, &sql_v2, &ds_v2, &repo_v2, &ism_v2);
    // Simulate a node that has applied V2 locally (recorded versions above state_v1) while
    // `prev` is still V1, then receives V3 restoring the exact V1 payload.
    let (res, deferred) = engine.follow_custom(&state_v2, Some(&state_v1));
    res.expect("follow v2");
    assert!(!deferred);
    let state_v3 = put_all(&sec_v1, &ml_v1, &sql_v1, &ds_v1, &repo_v1, &ism_v1);
    assert!(state_v3.state_version > state_v2.state_version);

    let (res, deferred) = engine.follow_custom(&state_v3, Some(&state_v1));
    res.expect("follow v3");
    assert!(!deferred);

    // Delayed V2 arriving after V3 must stay ignored because V3 advanced every recorded version.
    let (res, deferred) = engine.follow_custom(&state_v2, Some(&state_v1));
    res.expect("ignore stale v2");
    assert!(!deferred);

    assert_eq!(
        engine.security_config_store.get_raw("roles")["r1"]["description"],
        "none",
        "stale V2 must not overwrite equal-value V3 security entry"
    );
    let ml_after: serde_json::Value =
        serde_json::from_str(&engine.ml_state().export_json()).expect("ml after");
    assert_eq!(ml_after["model_groups"]["g1"]["name"], "v1");
    assert_eq!(engine.sql_ppl_service.settings().query_size_limit, 11);
    assert_eq!(
        engine
            .sql_ppl_service
            .datasources
            .get("ds1")
            .expect("ds1")
            .description
            .as_deref(),
        Some("v1")
    );
    assert_eq!(
        engine
            .snapshot_engine
            .repositories()
            .get("repo1")
            .expect("repo1")
            .base_path,
        "v1"
    );
    let ism_after = engine
        .ism_engine()
        .get_policy("p1")
        .expect("ism p1")
        .description;
    assert_eq!(ism_after, "v1");
}

#[test]
fn stale_transform_and_rollup_rounds_do_not_overwrite_recreated_job() {
    use crate::replication::{OpBatch, ReplicationHook, ShardAck, WritePermit};
    use std::sync::atomic::{AtomicBool, Ordering};

    struct RecreateOnWriteHook {
        transform_done: AtomicBool,
        rollup_done: AtomicBool,
        engine: Arc<SingleNodeEngine>,
        transform_body: String,
        rollup_body: String,
    }

    impl ReplicationHook for RecreateOnWriteHook {
        fn begin_write(
            &self,
            _uuid: &quorix_common::IndexUuid,
            index: &str,
            _wait: Option<&str>,
        ) -> quorix_common::QuorixResult<WritePermit> {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .expect("rt");
            let admin = quorix_common::SecurityContext::unrestricted();
            let call = |method: &str, path: &str, body: &str| {
                let req = quorix_plugins::PluginRequest {
                    method: method.to_owned(),
                    path: path.to_owned(),
                    query: std::collections::BTreeMap::new(),
                    headers: std::collections::BTreeMap::new(),
                    body: body.as_bytes().to_vec(),
                    path_params: std::collections::BTreeMap::new(),
                };
                let resp = rt
                    .block_on(self.engine.plugin_registry().dispatch(req, &admin))
                    .expect("route")
                    .expect("ok");
                assert!(resp.status < 300, "{method} {path} -> {}", resp.status);
            };
            if index == "dst_t" && !self.transform_done.swap(true, Ordering::AcqRel) {
                call("DELETE", "/_plugins/_transform/t1", "");
                call("PUT", "/_plugins/_transform/t1", &self.transform_body);
                call("POST", "/_plugins/_transform/t1/_start", "");
                let backend =
                    crate::ism_live_backend::ism_backend(&self.engine).expect("ism backend");
                let jobs = backend.jobs().expect("jobs");
                let cp = quorix_plugins::TransformCheckpoint {
                    transform_id: "t1".to_owned(),
                    pages_completed: 99,
                    ..quorix_plugins::TransformCheckpoint::default()
                };
                jobs.rollups.transform_engine().store_checkpoint("t1", cp);
            }
            if index == "dst_r" && !self.rollup_done.swap(true, Ordering::AcqRel) {
                call("DELETE", "/_plugins/_rollup/jobs/r1", "");
                call("PUT", "/_plugins/_rollup/jobs/r1", &self.rollup_body);
                call("POST", "/_plugins/_rollup/jobs/r1/_start", "");
                let backend =
                    crate::ism_live_backend::ism_backend(&self.engine).expect("ism backend");
                let jobs = backend.jobs().expect("jobs");
                let cp = quorix_plugins::RollupCheckpoint {
                    executions: 99,
                    ..quorix_plugins::RollupCheckpoint::default()
                };
                jobs.rollups.rollup_engine().store_checkpoint("r1", cp);
            }
            Ok(WritePermit {
                term: 1,
                guard: Box::new(()),
            })
        }

        fn replicate(&self, _batch: OpBatch) -> quorix_common::QuorixResult<ShardAck> {
            Ok(ShardAck::single())
        }
    }

    let engine = crate::new_engine().expect("engine");
    engine.set_cluster(Arc::new(StandaloneCluster::new("node-a".parse().unwrap())));
    engine
        .create_index("src", br#"{"mappings":{"properties":{"host":{"type":"keyword"},"v":{"type":"long"},"ts":{"type":"date"}}}}"#)
        .expect("src");
    engine.create_index("dst_t", br#"{}"#).expect("dst_t");
    engine.create_index("dst_r", br#"{}"#).expect("dst_r");
    engine
        .index_doc(
            "src",
            Some("1"),
            br#"{"host":"a","v":10,"ts":1000}"#,
            &WriteOptions::default(),
        )
        .expect("doc");
    engine.refresh_index("src").expect("refresh");

    let transform_body = |desc: &str| {
        json!({"transform": {
            "description": desc, "source_index": "src", "target_index": "dst_t",
            "schedule": {"interval": {"period": 1, "unit": "Minutes"}},
            "enabled": true, "continuous": false, "page_size": 10,
            "data_selection_query": {"match_all": {}},
            "groups": [{"terms": {"source_field": "host", "target_field": "host"}}],
            "aggregations": [{"sum": {"source_field": "v", "target_field": "total"}}]
        }})
        .to_string()
    };
    let rollup_body = |desc: &str| {
        json!({"job": {
            "enabled": true, "description": desc, "schedule": "*/1 * * * *",
            "source_index": "src", "target_index": "dst_r",
            "page_size": 10, "delay": 0, "continuous": false,
            "dimensions": [{"terms": {"source_field": "host", "target_field": "host"}}],
            "metrics": [{"source_field": "v", "target_field": "sum_v", "metrics": [{"sum": {}}]}]
        }})
        .to_string()
    };

    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("rt");
    let admin = quorix_common::SecurityContext::unrestricted();
    for (method, path, body) in [
        ("PUT", "/_plugins/_transform/t1", transform_body("v1")),
        ("POST", "/_plugins/_transform/t1/_start", String::new()),
        ("PUT", "/_plugins/_rollup/jobs/r1", rollup_body("v1")),
        ("POST", "/_plugins/_rollup/jobs/r1/_start", String::new()),
    ] {
        let req = quorix_plugins::PluginRequest {
            method: method.to_owned(),
            path: path.to_owned(),
            query: std::collections::BTreeMap::new(),
            headers: std::collections::BTreeMap::new(),
            body: body.into_bytes(),
            path_params: std::collections::BTreeMap::new(),
        };
        let resp = rt
            .block_on(engine.plugin_registry().dispatch(req, &admin))
            .expect("route")
            .expect("ok");
        assert!(resp.status < 300, "{method} {path} -> {}", resp.status);
    }

    engine
        .set_replication_hook(Arc::new(RecreateOnWriteHook {
            transform_done: AtomicBool::new(false),
            rollup_done: AtomicBool::new(false),
            engine: Arc::clone(&engine),
            transform_body: transform_body("recreated"),
            rollup_body: rollup_body("recreated"),
        }))
        .expect("hook");

    crate::transform_runner::run_due(&engine, 10_000);
    crate::rollup_runner::run_due(&engine, 10_000);

    let backend = crate::ism_live_backend::ism_backend(&engine).expect("ism backend");
    let jobs = backend.jobs().expect("jobs");
    let t1 = jobs.rollups.transform_engine().get_job("t1").expect("t1");
    let t1_cp = jobs
        .rollups
        .transform_engine()
        .checkpoint_of("t1")
        .expect("t1 cp");
    assert_eq!(t1.description, "recreated");
    assert!(
        t1.enabled,
        "old transform round must not disable recreated job"
    );
    assert_eq!(
        t1_cp.pages_completed, 99,
        "old transform round must not overwrite recreated job checkpoint"
    );

    let r1 = jobs.rollups.rollup_engine().get_job("r1").expect("r1");
    let r1_cp = jobs
        .rollups
        .rollup_engine()
        .checkpoint_of("r1")
        .expect("r1 cp");
    assert_eq!(r1.description, "recreated");
    assert!(
        r1.enabled,
        "old rollup round must not disable recreated job"
    );
    assert!(
        !r1_cp.finished,
        "old rollup round must not finish recreated job"
    );
    assert_eq!(
        r1_cp.executions, 99,
        "old rollup round must not overwrite recreated job checkpoint"
    );
}

#[test]
fn stale_detector_rounds_do_not_overwrite_recreated_detector() {
    use quorix_plugins::ad::rcf::ImputationMethod;
    use quorix_plugins::{
        AdEngine, AdResultStore, AnomalyDetector, AnomalyResultRecord, DetectionDateRange,
        FeatureAttribute,
    };
    use std::sync::atomic::{AtomicBool, Ordering};

    struct RecreateOnStore {
        ad: Arc<AdEngine>,
        rt_done: Arc<AtomicBool>,
        hist_done: Arc<AtomicBool>,
    }

    fn make_detector(id: &str, name: &str, range: Option<DetectionDateRange>) -> AnomalyDetector {
        AnomalyDetector {
            detector_id: id.to_owned(),
            name: name.to_owned(),
            description: "d".to_owned(),
            indices: vec!["metrics".to_owned()],
            time_field: "@timestamp".to_owned(),
            category_field: Vec::new(),
            features: vec![FeatureAttribute {
                feature_id: "f1".to_owned(),
                feature_name: "cpu".to_owned(),
                feature_enabled: true,
                field: "cpu".to_owned(),
                aggregation_query: None,
            }],
            detection_interval_minutes: 1,
            window_delay_minutes: 0,
            shingle_size: 4,
            imputation: ImputationMethod::Zero,
            result_index: None,
            detection_date_range: range,
            last_update_time_ms: 0,
            schema_version: 1,
            seq_no: 0,
            primary_term: 1,
            running: false,
            filter_query: None,
            enabled_time_ms: Some(0),
            creator: None,
        }
    }

    impl AdResultStore for RecreateOnStore {
        fn store(&self, record: &AnomalyResultRecord) {
            if record.detector_id == "d-rt" && !self.rt_done.swap(true, Ordering::AcqRel) {
                self.ad.delete_detector("d-rt").expect("delete d-rt");
                self.ad
                    .create_detector(make_detector("d-rt", "d-rt-new", None))
                    .expect("recreate d-rt");
                self.ad.start_detector("d-rt", None).expect("start d-rt");
            }
            if record.detector_id == "d-hist" && !self.hist_done.swap(true, Ordering::AcqRel) {
                self.ad.delete_detector("d-hist").expect("delete d-hist");
                self.ad
                    .create_detector(make_detector("d-hist", "d-hist-new", None))
                    .expect("recreate d-hist");
                self.ad
                    .start_detector("d-hist", None)
                    .expect("start d-hist");
            }
        }
    }

    let engine = crate::new_engine().expect("engine");
    engine.set_cluster(Arc::new(StandaloneCluster::new("node-a".parse().unwrap())));
    engine
        .create_index(
            "metrics",
            br#"{"mappings":{"properties":{"@timestamp":{"type":"date"},"cpu":{"type":"double"}}}}"#,
        )
        .expect("metrics");
    for ts in [30_000_u64, 90_000, 150_000] {
        engine
            .index_doc(
                "metrics",
                Some(&ts.to_string()),
                format!(r#"{{"@timestamp":{ts},"cpu":42.0}}"#).as_bytes(),
                &WriteOptions::default(),
            )
            .expect("metric");
    }
    engine.refresh_index("metrics").expect("refresh");

    let ad = crate::alerting_jobs::job_hooks(&engine)
        .expect("job hooks")
        .ad()
        .expect("ad")
        .clone();
    let rt_done = Arc::new(AtomicBool::new(false));
    let hist_done = Arc::new(AtomicBool::new(false));
    ad.set_result_store(Arc::new(RecreateOnStore {
        ad: Arc::clone(&ad),
        rt_done: Arc::clone(&rt_done),
        hist_done: Arc::clone(&hist_done),
    }));

    ad.create_detector(make_detector("d-rt", "d-rt", None))
        .expect("create d-rt");
    ad.start_detector("d-rt", None).expect("start d-rt");
    let anchor = ad
        .get_detector("d-rt")
        .expect("d-rt")
        .enabled_time_ms
        .expect("enabled_time_ms");
    for ts in [anchor + 30_000, anchor + 90_000] {
        engine
            .index_doc(
                "metrics",
                Some(&ts.to_string()),
                format!(r#"{{"@timestamp":{ts},"cpu":42.0}}"#).as_bytes(),
                &WriteOptions::default(),
            )
            .expect("rt metric");
    }
    engine.refresh_index("metrics").expect("refresh rt");

    ad.create_detector(make_detector(
        "d-hist",
        "d-hist",
        Some(DetectionDateRange {
            start_time_ms: 0,
            end_time_ms: 180_000,
        }),
    ))
    .expect("create d-hist");
    ad.start_detector(
        "d-hist",
        Some(DetectionDateRange {
            start_time_ms: 0,
            end_time_ms: 180_000,
        }),
    )
    .expect("start d-hist");

    crate::detector_jobs::run_due(&engine, anchor + 2 * 60_000);
    assert!(rt_done.load(Ordering::Acquire), "rt recreation hook fired");
    assert!(
        hist_done.load(Ordering::Acquire),
        "hist recreation hook fired"
    );

    let rt_job = ad
        .realtime_job_snapshots()
        .into_iter()
        .find(|j| j.job.detector.detector_id == "d-rt")
        .expect("recreated d-rt");
    assert_eq!(
        rt_job.job.last_window_end_ms, None,
        "old realtime round must not advance recreated detector window"
    );
    let hist_new = ad.get_detector("d-hist").expect("recreated d-hist");
    assert!(
        hist_new.running,
        "old historical task must not stop recreated detector"
    );
}

#[test]
fn custom_key_write_forwards_leader_stamp_and_handles_not_leader() {
    use crate::durable_state::{KIND_SQL_SETTINGS, SQL_SETTINGS_ID};
    use crate::engine::SyncMetadataStore;
    use quorix_common::{BoxFuture, LeaderStamp};
    use std::sync::Mutex;

    struct StampedStore {
        inner: Arc<LocalWalMetadataStore>,
        stamp: LeaderStamp,
        seen_stamp: Mutex<Option<LeaderStamp>>,
        reject: bool,
    }

    impl MetadataStore for StampedStore {
        fn current_state(&self) -> Arc<quorix_common::ClusterState> {
            self.inner.current_state()
        }

        fn last_leader_contact_ms(&self) -> u64 {
            self.inner.last_leader_contact_ms()
        }

        fn wait_for_security_epoch(
            &self,
            epoch: u64,
            timeout: std::time::Duration,
        ) -> BoxFuture<'_, quorix_common::QuorixResult<()>> {
            self.inner.wait_for_security_epoch(epoch, timeout)
        }

        fn apply_delta(
            &self,
            delta: ClusterStateDelta,
        ) -> BoxFuture<'_, quorix_common::QuorixResult<quorix_common::ApplyOutcome>> {
            self.inner.apply_delta(delta)
        }
    }

    impl SyncMetadataStore for StampedStore {
        fn apply_delta_sync(
            &self,
            delta: ClusterStateDelta,
        ) -> quorix_common::QuorixResult<quorix_common::ApplyOutcome> {
            self.inner.apply_delta_sync(delta)
        }

        fn wait_caught_up_stamp(&self) -> quorix_common::QuorixResult<Option<LeaderStamp>> {
            Ok(Some(self.stamp))
        }

        fn apply_delta_sync_local_leader_with_stamp(
            &self,
            delta: ClusterStateDelta,
            expected_leader: Option<LeaderStamp>,
        ) -> quorix_common::QuorixResult<quorix_common::ApplyOutcome> {
            *self.seen_stamp.lock().unwrap() = expected_leader;
            if self.reject {
                return Err(QuorixError::NotLeader {
                    leader_raft_id: Some(self.stamp.node_id),
                    leader_control_addr: None,
                    reason: "term changed".to_owned(),
                });
            }
            self.inner.apply_delta_sync(delta)
        }
    }

    let raw = Arc::new(LocalWalMetadataStore::in_memory(
        fresh_uuid(),
        "custom-stamp",
    ));
    raw.apply_delta_sync(ClusterStateDelta::PutCustom {
        kind: KIND_SQL_SETTINGS.to_owned(),
        id: SQL_SETTINGS_ID.to_owned(),
        value: json!({"plugins.query.size_limit": 11}).to_string(),
    })
    .expect("seed v1");
    let stamp = LeaderStamp {
        term: 5,
        node_id: 1,
    };
    let store = Arc::new(StampedStore {
        inner: raw,
        stamp,
        seen_stamp: Mutex::new(None),
        reject: true,
    });
    let pools = Arc::new(ThreadPoolRegistry::with_default_for_cores(2).expect("pools"));
    let engine = crate::engine_with_engine_store_and_persistence(
        EngineMetadataStore::from_sync(Arc::clone(&store) as Arc<dyn SyncMetadataStore>),
        pools,
        DEFAULT_INDEXING_BUFFER_BYTES,
        None,
    )
    .expect("engine");
    engine.set_cluster(Arc::new(StandaloneCluster::new("node-a".parse().unwrap())));

    let err = engine
        .run_custom_write_sync(
            KIND_SQL_SETTINGS,
            SQL_SETTINGS_ID,
            || {
                let updated = engine
                    .sql_ppl_service
                    .update_settings(&json!({"plugins.query.size_limit": 99}));
                Ok(((), Some(updated.to_json().to_string())))
            },
            |raw| engine.apply_sql_settings_raw(raw),
        )
        .expect_err("stale stamp must fail");
    assert!(matches!(err, QuorixError::NotLeader { .. }));
    assert_eq!(*store.seen_stamp.lock().unwrap(), Some(stamp));
    assert_eq!(engine.sql_ppl_service.settings().query_size_limit, 11);
}

#[test]
fn concurrent_apply_cluster_state_serializes_custom_follow_and_prunes_deleted_keys() {
    use crate::durable_state::KIND_DATASOURCE;
    use crate::engine::SyncMetadataStore;
    use quorix_common::{ApplyOutcome, BoxFuture, ClusterState};
    use std::sync::{Barrier, Mutex};

    struct SharedViewStore {
        inner: Arc<LocalWalMetadataStore>,
        view: Mutex<Arc<ClusterState>>,
    }

    impl MetadataStore for SharedViewStore {
        fn current_state(&self) -> Arc<ClusterState> {
            Arc::clone(&self.view.lock().unwrap())
        }

        fn last_leader_contact_ms(&self) -> u64 {
            self.inner.last_leader_contact_ms()
        }

        fn wait_for_security_epoch(
            &self,
            epoch: u64,
            timeout: std::time::Duration,
        ) -> BoxFuture<'_, quorix_common::QuorixResult<()>> {
            self.inner.wait_for_security_epoch(epoch, timeout)
        }

        fn apply_delta(
            &self,
            delta: ClusterStateDelta,
        ) -> BoxFuture<'_, quorix_common::QuorixResult<ApplyOutcome>> {
            self.inner.apply_delta(delta)
        }
    }

    impl SyncMetadataStore for SharedViewStore {
        fn apply_delta_sync(
            &self,
            delta: ClusterStateDelta,
        ) -> quorix_common::QuorixResult<ApplyOutcome> {
            self.inner.apply_delta_sync(delta)
        }
    }

    let raw = Arc::new(LocalWalMetadataStore::in_memory(
        fresh_uuid(),
        "prune-follow",
    ));
    let ds_json = |desc: &str| {
        crate::sql_ppl_handler::parse_datasource_record(&json!({
            "name": "ds-temp",
            "connector": "OPENSEARCH",
            "description": desc,
        }))
        .expect("ds")
        .to_stored_json()
        .to_string()
    };
    let store = Arc::new(SharedViewStore {
        inner: Arc::clone(&raw),
        view: Mutex::new(raw.current_state()),
    });
    let pools = Arc::new(ThreadPoolRegistry::with_default_for_cores(2).expect("pools"));
    let engine = crate::engine_with_engine_store_and_persistence(
        EngineMetadataStore::from_sync(Arc::clone(&store) as Arc<dyn SyncMetadataStore>),
        pools,
        DEFAULT_INDEXING_BUFFER_BYTES,
        None,
    )
    .expect("engine");
    engine.set_cluster(Arc::new(StandaloneCluster::new("node-a".parse().unwrap())));

    // Create -> follow -> delete -> follow must prune the deleted key entry from CustomKeyGates.
    raw.apply_delta_sync(ClusterStateDelta::PutCustom {
        kind: KIND_DATASOURCE.to_owned(),
        id: "ds-temp".to_owned(),
        value: ds_json("v1"),
    })
    .expect("put ds");
    *store.view.lock().unwrap() = raw.current_state();
    engine.apply_cluster_state().expect("follow put");
    assert_eq!(engine.follow.custom_gates.tracked_key_count(), 1);
    assert!(engine.sql_ppl_service.datasources.get("ds-temp").is_some());

    // Two concurrent followers converge cleanly after deletion without leaving a stale record.
    raw.apply_delta_sync(ClusterStateDelta::DeleteCustom {
        kind: KIND_DATASOURCE.to_owned(),
        id: "ds-temp".to_owned(),
    })
    .expect("del ds");
    *store.view.lock().unwrap() = raw.current_state();
    let barrier = Arc::new(Barrier::new(2));
    let mut handles = Vec::new();
    for _ in 0..2 {
        let eng = Arc::clone(&engine);
        let b = Arc::clone(&barrier);
        handles.push(std::thread::spawn(move || {
            b.wait();
            eng.apply_cluster_state()
        }));
    }
    for h in handles {
        h.join().expect("join").expect("apply ok");
    }
    assert!(engine.sql_ppl_service.datasources.get("ds-temp").is_none());
    assert_eq!(
        engine.follow.custom_gates.tracked_key_count(),
        0,
        "deleted custom key gate record must be pruned after ordered follow advances"
    );
}

#[test]
fn sql_settings_are_loaded_on_restart_before_seeding_custom_state() {
    use crate::durable_state::{KIND_SQL_SETTINGS, SQL_SETTINGS_ID};

    let store = Arc::new(LocalWalMetadataStore::in_memory(
        fresh_uuid(),
        "sql-restart",
    ));
    store
        .apply_delta_sync(ClusterStateDelta::PutCustom {
            kind: KIND_SQL_SETTINGS.to_owned(),
            id: SQL_SETTINGS_ID.to_owned(),
            value: json!({"plugins.query.size_limit": 77}).to_string(),
        })
        .expect("write sql settings");

    let pools = Arc::new(ThreadPoolRegistry::with_default_for_cores(2).expect("pools"));
    let restarted = crate::engine_with_engine_store_and_persistence(
        EngineMetadataStore::from_local(Arc::clone(&store)),
        pools,
        DEFAULT_INDEXING_BUFFER_BYTES,
        None,
    )
    .expect("restarted engine");
    restarted.set_cluster(Arc::new(StandaloneCluster::new("node-a".parse().unwrap())));
    restarted.apply_cluster_state().expect("follow");

    assert_eq!(
        restarted.sql_ppl_service.settings().query_size_limit,
        77,
        "SQL/PPL settings must be loaded from committed state on restart"
    );
}

#[test]
fn uncommitted_first_sql_settings_put_restores_defaults_and_returns_503_on_timeout() {
    use crate::durable_state::{KIND_SQL_SETTINGS, SQL_SETTINGS_ID};
    use crate::engine::SyncMetadataStore;
    use quorix_common::BoxFuture;

    struct TimeoutOnceStore {
        inner: Arc<LocalWalMetadataStore>,
    }

    impl MetadataStore for TimeoutOnceStore {
        fn current_state(&self) -> Arc<quorix_common::ClusterState> {
            self.inner.current_state()
        }

        fn last_leader_contact_ms(&self) -> u64 {
            self.inner.last_leader_contact_ms()
        }

        fn wait_for_security_epoch(
            &self,
            epoch: u64,
            timeout: std::time::Duration,
        ) -> BoxFuture<'_, quorix_common::QuorixResult<()>> {
            self.inner.wait_for_security_epoch(epoch, timeout)
        }

        fn apply_delta(
            &self,
            delta: ClusterStateDelta,
        ) -> BoxFuture<'_, quorix_common::QuorixResult<quorix_common::ApplyOutcome>> {
            self.inner.apply_delta(delta)
        }
    }

    impl SyncMetadataStore for TimeoutOnceStore {
        fn apply_delta_sync(
            &self,
            _delta: ClusterStateDelta,
        ) -> quorix_common::QuorixResult<quorix_common::ApplyOutcome> {
            Err(QuorixError::Timeout {
                reason: "simulated unknown outcome".to_owned(),
            })
        }
    }

    let raw = Arc::new(LocalWalMetadataStore::in_memory(
        fresh_uuid(),
        "sql-rollback",
    ));
    let pools = Arc::new(ThreadPoolRegistry::with_default_for_cores(2).expect("pools"));
    let engine = crate::engine_with_engine_store_and_persistence(
        EngineMetadataStore::from_sync(Arc::new(TimeoutOnceStore { inner: raw })),
        pools,
        DEFAULT_INDEXING_BUFFER_BYTES,
        None,
    )
    .expect("engine");
    engine.set_cluster(Arc::new(StandaloneCluster::new("node-a".parse().unwrap())));

    let err = engine
        .run_custom_write_sync(
            KIND_SQL_SETTINGS,
            SQL_SETTINGS_ID,
            || {
                let updated = engine
                    .sql_ppl_service
                    .update_settings(&json!({"plugins.query.size_limit": 999}));
                Ok(((), Some(updated.to_json().to_string())))
            },
            |raw| engine.apply_sql_settings_raw(raw),
        )
        .expect_err("timeout must fail");
    assert_eq!(
        err.status_code(),
        503,
        "unknown custom document outcome must return 503, got {err:?}"
    );
    assert_eq!(
        engine.sql_ppl_service.settings().query_size_limit,
        200,
        "failed first SQL settings PUT must restore default value"
    );
}

#[test]
fn detector_result_store_uses_deterministic_doc_id() {
    use quorix_plugins::{AdResultStore, AnomalyResultRecord};

    let engine = crate::new_engine().expect("engine");
    engine.set_cluster(Arc::new(StandaloneCluster::new("node-a".parse().unwrap())));
    engine
        .create_index(".opendistro-anomaly-results", br#"{}"#)
        .expect("result index");
    let store = crate::detector_jobs::IndexResultStore::new(Arc::downgrade(
        &crate::alerting_jobs::job_hooks(&engine).expect("job hooks"),
    ));
    let record = AnomalyResultRecord {
        detector_id: "d1".to_owned(),
        task_id: Some("t1".to_owned()),
        stream_id: "t1".to_owned(),
        entity: Some("host-a".to_owned()),
        entity_key: None,
        result_index: ".opendistro-anomaly-results".to_owned(),
        data_start_time_ms: 60_000,
        data_end_time_ms: 120_000,
        anomaly_score: 0.5,
        anomaly_grade: 0.2,
        confidence: 0.8,
        feature_values: vec![1.0],
        expected_values: vec![0.5],
        attribution: vec![1.0],
        feature_meta: Vec::new(),
        category_fields: Vec::new(),
    };
    store.store(&record);
    store.store(&record);
    engine
        .refresh_index(".opendistro-anomaly-results")
        .expect("refresh");
    let stats = engine
        .index_stats(".opendistro-anomaly-results")
        .expect("stats");
    assert_eq!(
        stats.docs_count, 1,
        "repeated result write for the same window must overwrite instead of duplicating"
    );
}

#[test]
fn detector_recreated_mid_window_keeps_clean_memory_state() {
    use quorix_plugins::ad::rcf::ImputationMethod;
    use quorix_plugins::{
        AdEngine, AdResultStore, AnomalyDetector, AnomalyResultRecord, DetectionDateRange,
        FeatureAttribute,
    };
    use std::sync::atomic::{AtomicBool, Ordering};

    struct CountStore {
        stored: Arc<std::sync::atomic::AtomicUsize>,
    }

    impl AdResultStore for CountStore {
        fn store(&self, _record: &AnomalyResultRecord) {
            self.stored.fetch_add(1, Ordering::AcqRel);
        }
    }

    fn make_detector(id: &str, name: &str, range: Option<DetectionDateRange>) -> AnomalyDetector {
        AnomalyDetector {
            detector_id: id.to_owned(),
            name: name.to_owned(),
            description: "d".to_owned(),
            indices: vec!["metrics".to_owned()],
            time_field: "@timestamp".to_owned(),
            category_field: Vec::new(),
            features: vec![FeatureAttribute {
                feature_id: "f1".to_owned(),
                feature_name: "cpu".to_owned(),
                feature_enabled: true,
                field: "cpu".to_owned(),
                aggregation_query: None,
            }],
            detection_interval_minutes: 1,
            window_delay_minutes: 0,
            shingle_size: 4,
            imputation: ImputationMethod::Zero,
            result_index: None,
            detection_date_range: range,
            last_update_time_ms: 0,
            schema_version: 1,
            seq_no: 0,
            primary_term: 1,
            running: false,
            filter_query: None,
            enabled_time_ms: Some(0),
            creator: None,
        }
    }

    // Hook fires during search by using a detector with a non-empty filter replaced via a
    // result store check: also verify that recreating before ingest never increments the new
    // detector's results_written or writes to result_store.
    let engine = crate::new_engine().expect("engine");
    engine.set_cluster(Arc::new(StandaloneCluster::new("node-a".parse().unwrap())));
    engine
        .create_index(
            "metrics",
            br#"{"mappings":{"properties":{"@timestamp":{"type":"date"},"cpu":{"type":"double"}}}}"#,
        )
        .expect("metrics");
    let ad = crate::alerting_jobs::job_hooks(&engine)
        .expect("job hooks")
        .ad()
        .expect("ad")
        .clone();
    let stored = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let _fired = AtomicBool::new(false);
    ad.set_result_store(Arc::new(CountStore {
        stored: Arc::clone(&stored),
    }));
    ad.create_detector(make_detector("d-race", "d-race", None))
        .expect("create");
    ad.start_detector("d-race", None).expect("start");
    let anchor = ad
        .get_detector("d-race")
        .expect("get")
        .enabled_time_ms
        .expect("enabled");
    engine
        .index_doc(
            "metrics",
            Some("1"),
            format!(r#"{{"@timestamp":{},"cpu":42.0}}"#, anchor + 90_000).as_bytes(),
            &WriteOptions::default(),
        )
        .expect("doc");
    engine.refresh_index("metrics").expect("refresh");

    // Capture the old job snapshot, then delete, recreate and start the same detector id before
    // the worker runs.
    let old_jobs = ad.realtime_job_snapshots();
    assert_eq!(old_jobs.len(), 1);
    ad.delete_detector("d-race").expect("delete old");
    ad.create_detector(make_detector("d-race", "d-race-new", None))
        .expect("create new");
    let new_task = ad.start_detector("d-race", None).expect("start new");

    crate::detector_jobs::run_realtime(&engine, &ad, &old_jobs[0], anchor + 2 * 60_000);
    let _ = AdEngine::get_task;
    assert_eq!(
        stored.load(Ordering::Acquire),
        0,
        "stale realtime snapshot must not write results for recreated detector"
    );
    assert_eq!(
        ad.get_task(&new_task.task_id)
            .expect("new task")
            .results_written,
        0,
        "stale realtime snapshot must not increment new detector results_written"
    );
}

#[test]
fn invalid_security_document_keeps_previous_state_counts_error_and_recovers() {
    use crate::durable_state::KIND_SECURITY;

    let store = Arc::new(LocalWalMetadataStore::in_memory(
        fresh_uuid(),
        "sec-invalid",
    ));
    let pools = Arc::new(ThreadPoolRegistry::with_default_for_cores(2).expect("pools"));
    let engine = crate::engine_with_engine_store_and_persistence(
        EngineMetadataStore::from_local(Arc::clone(&store)),
        pools,
        DEFAULT_INDEXING_BUFFER_BYTES,
        None,
    )
    .expect("engine");
    engine.set_cluster(Arc::new(StandaloneCluster::new("node-a".parse().unwrap())));
    engine
        .security_config_store()
        .upsert_resource("roles", "reader_v1", json!({"description": "v1"}), "admin")
        .expect("initial role");
    let initial_failures = engine.security_config_apply_failures();

    // Commit a malformed security envelope; applying must fail, keep the previous role,
    // increment the failure counter, and expose it in Prometheus metrics.
    store
        .apply_delta_sync(ClusterStateDelta::PutCustom {
            kind: KIND_SECURITY.to_owned(),
            id: "roles".to_owned(),
            value: "{not-json".to_owned(),
        })
        .expect("commit malformed");
    assert!(engine.apply_cluster_state().is_err());
    assert!(engine.has_deferred_history_ops());
    assert!(
        engine
            .security_config_store()
            .get_resource("roles", "reader_v1")
            .is_some(),
        "previous role must remain in force when incoming document fails to apply"
    );
    assert_eq!(
        engine.security_config_apply_failures(),
        initial_failures + 1
    );
    let breakers = quorix_common::CircuitBreakerRegistry::from_budget(
        &quorix_common::MemoryBudget::from_total_bytes(
            64 * 1024 * 1024,
            quorix_common::MemoryProfile::Balanced,
        ),
    );
    let prom = crate::metrics_handler::render_prometheus_metrics(
        "c",
        "n",
        &breakers,
        &crate::metrics_handler::HttpMetrics::new(),
        Some(&engine),
        false,
    );
    assert!(
        prom.contains("quorix_security_config_apply_failures_total{cluster=\"c\",node=\"n\"} 1"),
        "expected failure counter in prometheus output, got: {prom}"
    );

    // Replace with a valid document; deferred follow must succeed and apply the new role.
    let valid_envelope = json!({
        "epoch": 2,
        "value": {
            "reader_v2": {"description": "v2"}
        }
    })
    .to_string();
    store
        .apply_delta_sync(ClusterStateDelta::PutCustom {
            kind: KIND_SECURITY.to_owned(),
            id: "roles".to_owned(),
            value: valid_envelope,
        })
        .expect("commit valid");
    engine.apply_cluster_state().expect("recovery apply");
    assert!(
        engine
            .security_config_store()
            .get_resource("roles", "reader_v2")
            .is_some(),
        "valid replacement document must be applied on retry"
    );
    assert_eq!(
        engine.security_config_apply_failures(),
        initial_failures + 1
    );
}

#[test]
fn transform_and_rollup_snapshot_pairs_job_and_generation_atomically() {
    use quorix_plugins::rollups::{RollupEngine, RollupJob, TransformEngine, TransformJob};

    let sec = quorix_common::SecurityContext::unrestricted();
    let transforms = TransformEngine::in_memory_default();
    let t_body = quorix_plugins::rollups::parse_json(
        r#"{"transform":{"description":"t","source_index":"src","target_index":"dst","schedule":{"interval":{"period":1,"unit":"Minutes"}},"enabled":true,"continuous":false,"page_size":10,"data_selection_query":{"match_all":{}},"groups":[{"terms":{"source_field":"host","target_field":"host"}}],"aggregations":[{"sum":{"source_field":"v","target_field":"total"}}]}}"#,
    )
    .expect("transform body");
    let t_job =
        TransformJob::from_json_with_id(&t_body, Some("t1"), &sec, 1000).expect("parse transform");
    transforms
        .put_job(Some("t1"), t_job, None, None)
        .expect("create t1");
    let t_snaps = transforms.list_job_snapshots();
    assert_eq!(t_snaps.len(), 1);
    assert_eq!(t_snaps[0].0.id, "t1");
    assert_eq!(t_snaps[0].1, transforms.job_generation("t1"));
    assert_eq!(
        t_snaps[0].2,
        transforms.checkpoint_of("t1").unwrap_or_default()
    );

    let rollups = RollupEngine::in_memory_default();
    let r_body = quorix_plugins::rollups::parse_json(
        r#"{"job":{"enabled":true,"description":"r","schedule":"*/1 * * * *","source_index":"src","target_index":"dst","page_size":10,"delay":0,"continuous":false,"dimensions":[{"terms":{"source_field":"host","target_field":"host"}}],"metrics":[{"source_field":"v","target_field":"sum_v","metrics":[{"sum":{}}]}]}}"#,
    )
    .expect("rollup body");
    let r_job =
        RollupJob::from_json_with_id(&r_body, Some("r1"), &sec, 1000).expect("parse rollup");
    rollups
        .put_job(Some("r1"), r_job, None, None)
        .expect("create r1");
    let r_snaps = rollups.list_job_snapshots();
    assert_eq!(r_snaps.len(), 1);
    assert_eq!(r_snaps[0].0.id, "r1");
    assert_eq!(r_snaps[0].1, rollups.job_generation("r1"));
    assert_eq!(
        r_snaps[0].2,
        rollups.checkpoint_of("r1").unwrap_or_default()
    );
}

#[test]
fn historical_detector_update_rejects_old_window_and_uses_real_task_id() {
    use quorix_plugins::ad::rcf::ImputationMethod;
    use quorix_plugins::{AdEngine, AnomalyDetector, DetectionDateRange, FeatureAttribute};

    let make = || AnomalyDetector {
        detector_id: "dh".to_owned(),
        name: "dh".to_owned(),
        description: "v1".to_owned(),
        indices: vec!["metrics".to_owned()],
        time_field: "@timestamp".to_owned(),
        category_field: Vec::new(),
        features: vec![FeatureAttribute {
            feature_id: "f1".to_owned(),
            feature_name: "cpu".to_owned(),
            feature_enabled: true,
            field: "cpu".to_owned(),
            aggregation_query: None,
        }],
        detection_interval_minutes: 1,
        window_delay_minutes: 0,
        shingle_size: 4,
        imputation: ImputationMethod::Zero,
        result_index: None,
        detection_date_range: Some(DetectionDateRange {
            start_time_ms: 0,
            end_time_ms: 120_000,
        }),
        last_update_time_ms: 0,
        schema_version: 1,
        seq_no: 0,
        primary_term: 1,
        running: false,
        filter_query: None,
        enabled_time_ms: Some(0),
        creator: None,
    };

    let ad = AdEngine::new_in_memory();
    ad.create_detector(make()).expect("create");
    let task1 = ad
        .start_detector(
            "dh",
            Some(DetectionDateRange {
                start_time_ms: 0,
                end_time_ms: 120_000,
            }),
        )
        .expect("start task1");
    let snap1 = ad
        .historical_job_snapshots()
        .into_iter()
        .find(|s| s.task.task_id == task1.task_id)
        .expect("snap1");

    // Starting a second task makes task2 latest while task1 is still running.
    let task2 = ad
        .start_detector(
            "dh",
            Some(DetectionDateRange {
                start_time_ms: 0,
                end_time_ms: 120_000,
            }),
        )
        .expect("start task2");

    let (meta1, models1, _, skipped1) = ad
        .prepare_batch_models("dh", Some(&task1.task_id), true, &snap1.stamp, &[])
        .expect("task1 still valid before detector update");
    let batch1 = ad.score_owned_batch(
        meta1,
        models1,
        task1.current_piece_ms,
        60_000,
        120_000,
        &[(
            0,
            60_000,
            vec![quorix_plugins::EntityObservation {
                key: "__single_entity__".to_owned(),
                display: None,
                values: vec![10.0],
            }],
        )],
        skipped1,
        None,
    );
    assert_eq!(batch1.records.len(), 1);
    assert_eq!(
        batch1.records[0].task_id.as_deref(),
        Some(task1.task_id.as_str()),
        "result must carry real task_id, not latest task"
    );
    assert!(ad.commit_owned_batch(batch1, None));
    assert_eq!(
        ad.get_task(&task1.task_id).expect("t1").results_written,
        1,
        "task1 results_written must increment"
    );
    assert_eq!(
        ad.get_task(&task2.task_id).expect("t2").results_written,
        0,
        "task2 must not receive task1 results"
    );

    // Updating a detector while a historical task is running is refused as in OpenSearch 3.10.1;
    // once stopped, updating bumps seq_no and rejects the stale snapshot.
    let mut updated = ad.get_detector("dh").expect("get");
    updated.description = "v2".to_owned();
    assert_eq!(
        ad.update_detector("dh", updated.clone()).unwrap_err(),
        "Historical is running"
    );
    ad.stop_detector("dh").expect("stop before update");
    ad.update_detector("dh", updated).expect("update");
    let after_update = ad.prepare_batch_models("dh", Some(&task2.task_id), true, &snap1.stamp, &[]);
    assert!(
        after_update.is_none(),
        "old historical snapshot must be rejected after detector seq_no update"
    );
}

#[test]
fn multi_entity_comma_values_produce_distinct_results_and_model_keys() {
    use quorix_plugins::ad::rcf::ImputationMethod;
    use quorix_plugins::{AnomalyDetector, FeatureAttribute};

    let engine = crate::new_engine().expect("engine");
    engine.set_cluster(Arc::new(StandaloneCluster::new("node-a".parse().unwrap())));
    engine
        .create_index(
            "metrics",
            br#"{"mappings":{"properties":{"@timestamp":{"type":"date"},"c0":{"type":"keyword"},"c1":{"type":"keyword"},"cpu":{"type":"double"}}}}"#,
        )
        .expect("metrics");
    engine
        .create_index(".opendistro-anomaly-results", br#"{}"#)
        .expect("results");
    let ad = crate::alerting_jobs::job_hooks(&engine)
        .expect("job hooks")
        .ad()
        .expect("ad")
        .clone();
    let detector = AnomalyDetector {
        detector_id: "d-comma".to_owned(),
        name: "d-comma".to_owned(),
        description: "d".to_owned(),
        indices: vec!["metrics".to_owned()],
        time_field: "@timestamp".to_owned(),
        category_field: vec!["c0".to_owned(), "c1".to_owned()],
        features: vec![FeatureAttribute {
            feature_id: "f1".to_owned(),
            feature_name: "cpu".to_owned(),
            feature_enabled: true,
            field: "cpu".to_owned(),
            aggregation_query: None,
        }],
        detection_interval_minutes: 1,
        window_delay_minutes: 0,
        shingle_size: 4,
        imputation: ImputationMethod::Zero,
        result_index: None,
        detection_date_range: None,
        last_update_time_ms: 0,
        schema_version: 1,
        seq_no: 0,
        primary_term: 1,
        running: false,
        filter_query: None,
        enabled_time_ms: Some(0),
        creator: None,
    };
    ad.create_detector(detector).expect("create");
    ad.start_detector("d-comma", None).expect("start");
    let anchor = ad
        .get_detector("d-comma")
        .expect("get")
        .enabled_time_ms
        .expect("anchor");
    engine
        .index_doc(
            "metrics",
            Some("1"),
            format!(
                r#"{{"@timestamp":{},"c0":"a,b","c1":"c","cpu":10.0}}"#,
                anchor + 90_000
            )
            .as_bytes(),
            &WriteOptions::default(),
        )
        .expect("doc1");
    engine
        .index_doc(
            "metrics",
            Some("2"),
            format!(
                r#"{{"@timestamp":{},"c0":"a","c1":"b,c","cpu":20.0}}"#,
                anchor + 90_000
            )
            .as_bytes(),
            &WriteOptions::default(),
        )
        .expect("doc2");
    engine.refresh_index("metrics").expect("refresh metrics");

    let snaps = ad.realtime_job_snapshots();
    assert_eq!(snaps.len(), 1);
    crate::detector_jobs::run_realtime(&engine, &ad, &snaps[0], anchor + 2 * 60_000);
    engine
        .refresh_index(".opendistro-anomaly-results")
        .expect("refresh results");
    let stats = engine
        .index_stats(".opendistro-anomaly-results")
        .expect("stats");
    assert_eq!(
        stats.docs_count, 2,
        "distinct multi-entity values containing commas must produce two separate result docs"
    );
}

#[test]
fn sql_settings_removal_restores_defaults_and_io_returns_503() {
    use crate::durable_state::{KIND_SQL_SETTINGS, SQL_SETTINGS_ID};
    use crate::engine::SyncMetadataStore;
    use quorix_common::BoxFuture;

    let store = Arc::new(LocalWalMetadataStore::in_memory(
        fresh_uuid(),
        "sql-removed",
    ));
    let pools = Arc::new(ThreadPoolRegistry::with_default_for_cores(2).expect("pools"));
    let engine = crate::engine_with_engine_store_and_persistence(
        EngineMetadataStore::from_local(Arc::clone(&store)),
        pools,
        DEFAULT_INDEXING_BUFFER_BYTES,
        None,
    )
    .expect("engine");
    engine.set_cluster(Arc::new(StandaloneCluster::new("node-a".parse().unwrap())));

    store
        .apply_delta_sync(ClusterStateDelta::PutCustom {
            kind: KIND_SQL_SETTINGS.to_owned(),
            id: SQL_SETTINGS_ID.to_owned(),
            value: json!({"plugins.query.size_limit": 42}).to_string(),
        })
        .expect("put");
    engine.apply_cluster_state().expect("follow put");
    assert_eq!(engine.sql_ppl_service.settings().query_size_limit, 42);

    store
        .apply_delta_sync(ClusterStateDelta::DeleteCustom {
            kind: KIND_SQL_SETTINGS.to_owned(),
            id: SQL_SETTINGS_ID.to_owned(),
        })
        .expect("delete");
    engine.apply_cluster_state().expect("follow delete");
    assert_eq!(
        engine.sql_ppl_service.settings().query_size_limit,
        200,
        "removing sql_settings document must restore defaults"
    );

    // Failed apply must return Err, keep previous value, and not advance the key version.
    store
        .apply_delta_sync(ClusterStateDelta::PutCustom {
            kind: KIND_SQL_SETTINGS.to_owned(),
            id: SQL_SETTINGS_ID.to_owned(),
            value: "{not-json".to_owned(),
        })
        .expect("put malformed");
    assert!(engine.apply_cluster_state().is_err());
    assert_eq!(engine.sql_ppl_service.settings().query_size_limit, 200);
    assert!(
        engine.apply_cluster_state().is_err(),
        "failed apply must not advance the recorded version"
    );

    // Io error during commit must surface as 503.
    struct IoStore(Arc<LocalWalMetadataStore>);
    impl MetadataStore for IoStore {
        fn current_state(&self) -> Arc<quorix_common::ClusterState> {
            self.0.current_state()
        }
        fn last_leader_contact_ms(&self) -> u64 {
            self.0.last_leader_contact_ms()
        }
        fn wait_for_security_epoch(
            &self,
            epoch: u64,
            timeout: std::time::Duration,
        ) -> BoxFuture<'_, quorix_common::QuorixResult<()>> {
            self.0.wait_for_security_epoch(epoch, timeout)
        }
        fn apply_delta(
            &self,
            delta: ClusterStateDelta,
        ) -> BoxFuture<'_, quorix_common::QuorixResult<quorix_common::ApplyOutcome>> {
            self.0.apply_delta(delta)
        }
    }
    impl SyncMetadataStore for IoStore {
        fn apply_delta_sync(
            &self,
            _delta: ClusterStateDelta,
        ) -> quorix_common::QuorixResult<quorix_common::ApplyOutcome> {
            Err(QuorixError::Io {
                reason: "simulated io error".to_owned(),
                caused_by: None,
            })
        }
    }
    let io_store = Arc::new(LocalWalMetadataStore::in_memory(fresh_uuid(), "sql-io"));
    let pools2 = Arc::new(ThreadPoolRegistry::with_default_for_cores(2).expect("pools2"));
    let engine2 = crate::engine_with_engine_store_and_persistence(
        EngineMetadataStore::from_sync(Arc::new(IoStore(io_store))),
        pools2,
        DEFAULT_INDEXING_BUFFER_BYTES,
        None,
    )
    .expect("engine2");
    engine2.set_cluster(Arc::new(StandaloneCluster::new("node-a".parse().unwrap())));
    let err = crate::sql_ppl_handler::update_sql_settings_value(
        &engine2,
        &json!({"plugins.query.size_limit": 55}),
    )
    .expect_err("io must fail");
    assert_eq!(
        err.status_code(),
        503,
        "unknown Io outcome must return 503, got {err:?}"
    );
}

#[test]
fn sql_settings_put_keeps_previous_value_until_commit_succeeds() {
    use crate::engine::SyncMetadataStore;
    use quorix_common::{ApplyOutcome, BoxFuture};
    use std::sync::Mutex;

    struct InspectStore {
        inner: Arc<LocalWalMetadataStore>,
        engine: Mutex<Option<Arc<SingleNodeEngine>>>,
        seen_during_commit: Mutex<Option<usize>>,
    }
    impl MetadataStore for InspectStore {
        fn current_state(&self) -> Arc<quorix_common::ClusterState> {
            self.inner.current_state()
        }
        fn last_leader_contact_ms(&self) -> u64 {
            self.inner.last_leader_contact_ms()
        }
        fn wait_for_security_epoch(
            &self,
            epoch: u64,
            timeout: std::time::Duration,
        ) -> BoxFuture<'_, quorix_common::QuorixResult<()>> {
            self.inner.wait_for_security_epoch(epoch, timeout)
        }
        fn apply_delta(
            &self,
            delta: ClusterStateDelta,
        ) -> BoxFuture<'_, quorix_common::QuorixResult<ApplyOutcome>> {
            self.inner.apply_delta(delta)
        }
    }
    impl SyncMetadataStore for InspectStore {
        fn apply_delta_sync(
            &self,
            delta: ClusterStateDelta,
        ) -> quorix_common::QuorixResult<ApplyOutcome> {
            if let Some(eng) = self.engine.lock().unwrap().as_ref() {
                *self.seen_during_commit.lock().unwrap() =
                    Some(eng.sql_ppl_service.settings().query_size_limit);
            }
            self.inner.apply_delta_sync(delta)
        }
    }

    let raw = Arc::new(LocalWalMetadataStore::in_memory(fresh_uuid(), "sql-atomic"));
    let store = Arc::new(InspectStore {
        inner: raw,
        engine: Mutex::new(None),
        seen_during_commit: Mutex::new(None),
    });
    let pools = Arc::new(ThreadPoolRegistry::with_default_for_cores(2).expect("pools"));
    let engine = crate::engine_with_engine_store_and_persistence(
        EngineMetadataStore::from_sync(Arc::clone(&store) as Arc<dyn SyncMetadataStore>),
        pools,
        DEFAULT_INDEXING_BUFFER_BYTES,
        None,
    )
    .expect("engine");
    engine.set_cluster(Arc::new(StandaloneCluster::new("node-a".parse().unwrap())));
    *store.engine.lock().unwrap() = Some(Arc::clone(&engine));

    crate::sql_ppl_handler::update_sql_settings_value(
        &engine,
        &json!({"plugins.query.size_limit": 88}),
    )
    .expect("put ok");
    assert_eq!(
        *store.seen_during_commit.lock().unwrap(),
        Some(200),
        "live SQL settings must not change before commit succeeds"
    );
    assert_eq!(
        engine.sql_ppl_service.settings().query_size_limit,
        88,
        "live SQL settings must reflect committed value afterwards"
    );
}

#[test]
fn job_gate_long_rollup_does_not_block_put() {
    use crate::cluster_service::{ClusterService, NodeHttpRequest, NodeHttpResponse};
    use quorix_common::{
        BoxFuture, IndexMapping, IndexSettings, QuorixResult, ShardRouting, ShardState,
    };
    use std::sync::atomic::{AtomicBool, Ordering};

    struct BlockingSearchCluster {
        local: NodeId,
        entered: std::sync::mpsc::Sender<()>,
        release: std::sync::Mutex<std::sync::mpsc::Receiver<()>>,
        once: AtomicBool,
    }
    impl ClusterService for BlockingSearchCluster {
        fn is_clustered(&self) -> bool {
            true
        }
        fn local_node_id(&self) -> NodeId {
            self.local.clone()
        }
        fn cluster_manager(&self) -> Option<NodeId> {
            Some(self.local.clone())
        }
        fn node_http(
            &self,
            _node: &NodeId,
            req: NodeHttpRequest,
        ) -> BoxFuture<'_, QuorixResult<NodeHttpResponse>> {
            let resp = self.job_http(None, req);
            Box::pin(async move { resp })
        }
        fn job_http(
            &self,
            _node: Option<&NodeId>,
            req: NodeHttpRequest,
        ) -> QuorixResult<NodeHttpResponse> {
            if req.path.contains("_search") && !self.once.swap(true, Ordering::AcqRel) {
                let _ = self.entered.send(());
                let _ = self
                    .release
                    .lock()
                    .unwrap()
                    .recv_timeout(std::time::Duration::from_secs(10));
            }
            Ok(NodeHttpResponse {
                status: 200,
                headers: Vec::new(),
                body: br#"{"took":1,"hits":{"total":{"value":0},"hits":[]},"aggregations":{"r1":{"buckets":[]}}}"#.to_vec().into(),
            })
        }
    }

    let store = Arc::new(LocalWalMetadataStore::in_memory(fresh_uuid(), "jg-rollup"));
    let node_a: NodeId = "node-a".parse().unwrap();
    let node_b: NodeId = "node-b".parse().unwrap();
    store
        .apply_delta_sync(ClusterStateDelta::NodeJoined {
            node: (*crate::cluster_service::unknown_node(node_a.clone())).clone(),
        })
        .unwrap();
    store
        .apply_delta_sync(ClusterStateDelta::NodeJoined {
            node: (*crate::cluster_service::unknown_node(node_b.clone())).clone(),
        })
        .unwrap();
    let src_uuid = fresh_uuid();
    store
        .apply_delta_sync(ClusterStateDelta::CreateIndex {
            uuid: src_uuid,
            name: "rsrc".to_owned(),
            settings: IndexSettings::new(1, 0),
            mapping: IndexMapping::default(),
            shards: vec![ShardRouting {
                index_uuid: src_uuid,
                shard_id: 0.into(),
                primary: true,
                node_id: Some(node_b.clone()),
                state: ShardState::Started,
                primary_term: 1.into(),
            }],
            primary_terms: Vec::new(),
        })
        .unwrap();
    let tgt_uuid = fresh_uuid();
    store
        .apply_delta_sync(ClusterStateDelta::CreateIndex {
            uuid: tgt_uuid,
            name: "rtgt1".to_owned(),
            settings: IndexSettings::new(1, 0),
            mapping: IndexMapping::default(),
            shards: vec![ShardRouting {
                index_uuid: tgt_uuid,
                shard_id: 0.into(),
                primary: true,
                node_id: Some(node_b.clone()),
                state: ShardState::Started,
                primary_term: 1.into(),
            }],
            primary_terms: Vec::new(),
        })
        .unwrap();
    let primary = store
        .current_state()
        .index_by_name("rsrc")
        .and_then(|m| m.allocation.primary.clone());
    let local = if primary.as_ref() == Some(&node_a) {
        node_b
    } else {
        node_a
    };
    let (entered_tx, entered_rx) = std::sync::mpsc::channel();
    let (release_tx, release_rx) = std::sync::mpsc::channel();
    let pools = Arc::new(ThreadPoolRegistry::with_default_for_cores(2).expect("pools"));
    let engine = crate::engine_with_engine_store_and_persistence(
        EngineMetadataStore::from_local(Arc::clone(&store)),
        pools,
        DEFAULT_INDEXING_BUFFER_BYTES,
        None,
    )
    .expect("engine");
    engine.set_cluster(Arc::new(BlockingSearchCluster {
        local,
        entered: entered_tx,
        release: std::sync::Mutex::new(release_rx),
        once: AtomicBool::new(false),
    }));
    engine.apply_cluster_state().unwrap();
    assert!(
        !crate::job_access::is_local(&engine, "rsrc", crate::job_access::Access::Read),
        "rsrc must be remote so search routes through BlockingSearchCluster"
    );

    let rollup_body = |target: &str| {
        json!({
            "rollup": {
                "enabled": true,
                "description": "long rollup",
                "schedule": {"interval": {"period": 1, "unit": "Minutes", "start_time": 0}},
                "page_size": 100,
                "delay": 0,
                "continuous": false,
                "source_index": "rsrc",
                "target_index": target,
                "dimensions": [{"terms": {"source_field": "host", "target_field": "host"}}],
                "metrics": []
            }
        })
        .to_string()
    };
    let admin = quorix_common::SecurityContext::unrestricted();
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let r1 = rt
        .block_on(engine.plugin_registry().dispatch(
            quorix_plugins::PluginRequest {
                method: "PUT".to_owned(),
                path: "/_plugins/_rollup/jobs/r1".to_owned(),
                query: std::collections::BTreeMap::new(),
                path_params: std::collections::BTreeMap::new(),
                body: rollup_body("rtgt1").into_bytes(),
                headers: std::collections::BTreeMap::new(),
            },
            &admin,
        ))
        .expect("route r1")
        .expect("r1 ok");
    assert!(
        r1.status == 200 || r1.status == 201,
        "{}",
        String::from_utf8_lossy(&r1.body)
    );
    let start = rt
        .block_on(engine.plugin_registry().dispatch(
            quorix_plugins::PluginRequest {
                method: "POST".to_owned(),
                path: "/_plugins/_rollup/jobs/r1/_start".to_owned(),
                query: std::collections::BTreeMap::new(),
                path_params: std::collections::BTreeMap::new(),
                body: Vec::new(),
                headers: std::collections::BTreeMap::new(),
            },
            &admin,
        ))
        .expect("route start")
        .expect("start ok");
    assert!(
        start.status < 300,
        "start failed: {} {}",
        start.status,
        String::from_utf8_lossy(&start.body)
    );

    let e_bg = Arc::clone(&engine);
    let bg = std::thread::spawn(move || crate::rollup_runner::run_due(&e_bg, 60_000));
    entered_rx
        .recv_timeout(std::time::Duration::from_secs(5))
        .expect("rollup search entered");

    let r2 = rt
        .block_on(async {
            tokio::time::timeout(
                std::time::Duration::from_secs(5),
                engine.plugin_registry().dispatch(
                    quorix_plugins::PluginRequest {
                        method: "PUT".to_owned(),
                        path: "/_plugins/_rollup/jobs/r2".to_owned(),
                        query: std::collections::BTreeMap::new(),
                        path_params: std::collections::BTreeMap::new(),
                        body: rollup_body("rtgt2").into_bytes(),
                        headers: std::collections::BTreeMap::new(),
                    },
                    &admin,
                ),
            )
            .await
        })
        .expect("PUT of second rollup must not block on long rollup search")
        .expect("route r2")
        .expect("r2 ok");
    assert!(
        r2.status == 200 || r2.status == 201,
        "{}",
        String::from_utf8_lossy(&r2.body)
    );

    let _ = release_tx.send(());
    bg.join().unwrap();
}
