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
    let engine = SingleNodeEngine::with_engine_store_and_persistence(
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
    let first = SingleNodeEngine::with_store_and_persistence(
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
    let second = SingleNodeEngine::with_store_and_persistence(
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
            _op: &WalOp<'_>,
        ) -> quorix_common::QuorixResult<()> {
            Ok(())
        }

        fn on_segment_flushed(
            &self,
            _index: &str,
            _key: ShardKey,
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
    let engine = SingleNodeEngine::with_engine_store_and_persistence(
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
            _op: &WalOp<'_>,
        ) -> quorix_common::QuorixResult<()> {
            Ok(())
        }

        fn on_segment_flushed(
            &self,
            _index: &str,
            _key: ShardKey,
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
    let engine = SingleNodeEngine::with_engine_store_and_persistence(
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
    let engine = SingleNodeEngine::with_engine_store_and_persistence(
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
