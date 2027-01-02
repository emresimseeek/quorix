//! Tests for issue #172 v2: paged `composite` replay parity, strict `_mget`, corrupt checkpoint
//! handling, `create_only` results, best-effort checkpointing, pre-allocation breaker, historical
//! interruption, guarded orphan sweep, 1.1.1 identity migration, and seeded random-fault reopen.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use quorix_common::{
    BoxFuture, BreakerLimits, CircuitBreakerRegistry, ClusterStateDelta, IndexMapping,
    IndexSettings, LocalWalMetadataStore, MetadataStore, NodeId, QuorixResult, SecurityContext,
    ThreadPoolRegistry,
};
use quorix_plugins::{
    AdCheckpointStore, AdEngine, AdPluginRouter, AdResultStore, AnomalyDetector,
    AnomalyResultRecord, CHECKPOINT_SCHEMA_VERSION, CheckpointSaveOutcome, CheckpointWriteItem,
    DetectionDateRange, FeatureAttribute, ImputationMethod, LoadedCheckpoint, PluginRequest,
    PluginRouter, RandomCutForest, SplitMix64, TaskState, config_fingerprint,
    deterministic_checkpoint_id,
};
use serde_json::{Value, json};

use crate::cluster_service::{
    ClusterService, NodeHttpRequest, NodeHttpResponse, StandaloneCluster, unknown_node,
};
use crate::detector_jobs::{
    IndexCheckpointStore, IndexResultStore, cleanup_old_checkpoints, collect_window_observations,
    deterministic_result_id, replay_missing_entities, run_historical, run_realtime,
    search_partial_error,
};
use crate::durable_state::KIND_PLUGIN_STATE;
use crate::engine::{
    DEFAULT_INDEXING_BUFFER_BYTES, EngineMetadataStore, SingleNodeEngine, WriteOptions,
};

const CHECKPOINT_INDEX: &str = ".opendistro-anomaly-checkpoints";
const RESULT_INDEX: &str = ".opendistro-anomaly-results";
const MINUTE_MS: u64 = 60_000;
const DAY_MS: u64 = 24 * 60 * 60 * 1000;

fn new_store() -> Arc<LocalWalMetadataStore> {
    let store = Arc::new(LocalWalMetadataStore::in_memory(
        quorix_common::IndexUuid::from_bytes([0x42; 16]),
        "ad-v2",
    ));
    let id: NodeId = "node-a".parse().expect("node id");
    let node = (*unknown_node(id)).clone();
    store
        .apply_delta_sync(ClusterStateDelta::NodeJoined { node })
        .expect("join");
    store
}

fn open_engine(
    store: &Arc<LocalWalMetadataStore>,
    cluster: Arc<dyn ClusterService>,
) -> Arc<SingleNodeEngine> {
    let pools = Arc::new(ThreadPoolRegistry::with_default_for_cores(2).expect("pools"));
    let engine = crate::engine_with_engine_store_and_persistence(
        EngineMetadataStore::from_local(Arc::clone(store)),
        pools,
        DEFAULT_INDEXING_BUFFER_BYTES,
        None,
    )
    .expect("engine");
    engine.set_cluster(cluster);
    engine.apply_cluster_state().expect("apply state");
    engine
}

/// Copies live docs of `indices` from `from` into `to` (simulating WAL/segment recovery across
/// an engine reopen on top of the shared `LocalWalMetadataStore`).
fn reopen_with_docs(
    old: Arc<SingleNodeEngine>,
    store: &Arc<LocalWalMetadataStore>,
    indices: &[&str],
) -> Arc<SingleNodeEngine> {
    let mut saved: BTreeMap<String, Vec<(String, Vec<u8>)>> = BTreeMap::new();
    let sec = SecurityContext::unrestricted();
    for &idx in indices {
        if let Ok(resp) = crate::alerting_jobs::search_value(
            &old,
            idx,
            &json!({"size": 10_000, "query": {"match_all": {}}}).to_string(),
            &sec,
        ) {
            let docs = resp
                .pointer("/hits/hits")
                .and_then(Value::as_array)
                .map(|hits| {
                    hits.iter()
                        .filter_map(|h| {
                            let id = h.get("_id")?.as_str()?.to_owned();
                            let src = h.get("_source")?.to_string().into_bytes();
                            Some((id, src))
                        })
                        .collect()
                })
                .unwrap_or_default();
            saved.insert(idx.to_owned(), docs);
        }
    }
    drop(old);
    let fresh = open_engine(
        store,
        Arc::new(StandaloneCluster::new("node-a".parse().unwrap())),
    );
    for (idx, docs) in saved {
        for (id, src) in docs {
            let _ = fresh.index_doc(&idx, Some(&id), &src, &WriteOptions::default());
        }
        let _ = fresh.refresh_index(&idx);
    }
    fresh
}

fn make_detector(
    id: &str,
    name: &str,
    cats: Vec<&str>,
    shingle: usize,
    range: Option<DetectionDateRange>,
) -> AnomalyDetector {
    AnomalyDetector {
        detector_id: id.to_owned(),
        name: name.to_owned(),
        description: "v2".to_owned(),
        indices: vec!["metrics".to_owned()],
        time_field: "@timestamp".to_owned(),
        category_field: cats.into_iter().map(str::to_owned).collect(),
        features: vec![
            FeatureAttribute {
                feature_id: "f1".to_owned(),
                feature_name: "cpu".to_owned(),
                feature_enabled: true,
                field: "cpu".to_owned(),
                aggregation_query: None,
            },
            FeatureAttribute {
                feature_id: "f2".to_owned(),
                feature_name: "mem".to_owned(),
                feature_enabled: true,
                field: "mem".to_owned(),
                aggregation_query: None,
            },
        ],
        detection_interval_minutes: 1,
        window_delay_minutes: 0,
        shingle_size: shingle,
        imputation: ImputationMethod::Zero,
        result_index: None,
        detection_date_range: range,
        last_update_time_ms: 0,
        schema_version: 1,
        seq_no: 0,
        primary_term: 1,
        running: false,
        filter_query: None,
        enabled_time_ms: None,
        creator: None,
    }
}

fn create_metrics_index(engine: &SingleNodeEngine) {
    engine
        .create_index(
            "metrics",
            br#"{"mappings":{"properties":{
                "@timestamp":{"type":"date"},
                "host":{"type":"keyword"},
                "cpu":{"type":"double"},
                "mem":{"type":"double"}
            }}}"#,
        )
        .expect("metrics index");
    engine
        .create_index(RESULT_INDEX, br#"{}"#)
        .expect("result index");
}

fn index_metric(engine: &SingleNodeEngine, id: &str, body: Value) {
    engine
        .index_doc(
            "metrics",
            Some(id),
            body.to_string().as_bytes(),
            &WriteOptions::default(),
        )
        .expect("index metric");
}

fn all_results(engine: &SingleNodeEngine) -> BTreeMap<String, (f64, f64, f64)> {
    let sec = SecurityContext::unrestricted();
    let resp = crate::alerting_jobs::search_value(
        engine,
        RESULT_INDEX,
        &json!({"size": 10_000, "query": {"match_all": {}}}).to_string(),
        &sec,
    )
    .expect("search results");
    resp.pointer("/hits/hits")
        .and_then(Value::as_array)
        .map_or(&[][..], Vec::as_slice)
        .iter()
        .map(|h| {
            let id = h["_id"].as_str().unwrap_or("").to_owned();
            let s = &h["_source"];
            (
                id,
                (
                    s["anomaly_score"].as_f64().unwrap_or(0.0),
                    s["anomaly_grade"].as_f64().unwrap_or(0.0),
                    s["confidence"].as_f64().unwrap_or(0.0),
                ),
            )
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Test 1: paged date_histogram replay parity + real reopen rebuild
// ---------------------------------------------------------------------------
#[test]
fn ad_v2_replay_matches_window_query_and_rebuilds_after_reopen() {
    let store = new_store();
    let engine = open_engine(
        &store,
        Arc::new(StandaloneCluster::new("node-a".parse().unwrap())),
    );
    create_metrics_index(&engine);
    let ad = crate::alerting_jobs::job_hooks(&engine)
        .expect("job hooks")
        .ad()
        .expect("ad")
        .clone();
    let det = make_detector("d-replay", "d-replay", vec!["host"], 4, None);
    ad.create_detector(det).expect("create");
    ad.start_detector("d-replay", None).expect("start");
    // Non-zero anchor offset (anchor % 60_000 != 0).
    let anchor = ad
        .get_detector("d-replay")
        .unwrap()
        .enabled_time_ms
        .unwrap()
        + 17_000;
    let state_json = ad.export_state().replace(
        &format!(
            "\"enabled_time_ms\":{}",
            ad.get_detector("d-replay")
                .unwrap()
                .enabled_time_ms
                .unwrap()
        ),
        &format!("\"enabled_time_ms\":{anchor}"),
    );
    ad.import_state(&state_json).expect("set offset anchor");
    let det = ad.get_detector("d-replay").unwrap();

    // Multi-value host field, exact borders (gte/lt), partial missing features, all-missing row.
    index_metric(
        &engine,
        "b1",
        json!({"@timestamp": anchor, "host": ["a", "b"], "cpu": 10.0, "mem": 50.0}),
    );
    index_metric(
        &engine,
        "b2",
        json!({"@timestamp": anchor + MINUTE_MS - 1, "host": "a", "cpu": 20.0}),
    );
    index_metric(
        &engine,
        "b3",
        json!({"@timestamp": anchor + MINUTE_MS, "host": "a", "cpu": 30.0, "mem": 70.0}),
    );
    index_metric(
        &engine,
        "b4",
        json!({"@timestamp": anchor + MINUTE_MS + 5, "host": "c"}),
    );
    for w in 2..12u64 {
        let ts = anchor + w * MINUTE_MS + 1_000;
        index_metric(
            &engine,
            &format!("w{w}-a"),
            json!({"@timestamp": ts, "host": "a", "cpu": 10.0 + w as f64, "mem": 40.0}),
        );
        index_metric(
            &engine,
            &format!("w{w}-b"),
            json!({"@timestamp": ts, "host": "b", "cpu": 20.0 + w as f64, "mem": 60.0}),
        );
    }
    engine.refresh_index("metrics").expect("refresh");

    // Verify per-window replay features match collect_window_observations identically:
    // feed windows 0..3 via replay into prep_r and via collect_window_observations into prep_n,
    // then score window 4 on both and compare scores/grades/confidences bit-for-bit.
    let all_keys = [
        "[\"a\"]".to_owned(),
        "[\"b\"]".to_owned(),
        "[\"c\"]".to_owned(),
    ];
    let decode = |s: &str| quorix_security::base64_decode(s).map_err(str::to_owned);
    let (meta_r, _, _, _) = ad
        .prepare_batch_models(
            "d-replay",
            None,
            false,
            &ad.realtime_job_snapshots()[0].stamp,
            &[],
        )
        .unwrap();
    let (mut prep_r, _, _) = ad.prepare_entities_from_checkpoints(
        &meta_r,
        all_keys.iter().cloned().map(|k| (k, None)).collect(),
        decode,
    );
    let (mut prep_n, _, _) = ad.prepare_entities_from_checkpoints(
        &meta_r,
        all_keys.iter().cloned().map(|k| (k, None)).collect(),
        decode,
    );
    let mut n_by_key: BTreeMap<String, usize> = BTreeMap::new();
    for (i, k) in all_keys.iter().enumerate() {
        n_by_key.insert(k.clone(), i);
    }
    for w in 0..4u64 {
        let (obs, _) = collect_window_observations(
            &engine,
            &det,
            anchor + w * MINUTE_MS,
            anchor + (w + 1) * MINUTE_MS,
        )
        .expect("normal window obs");
        for o in obs {
            if let Some(&i) = n_by_key.get(&o.key) {
                prep_n[i]
                    .learn_replay_window(anchor + (w + 1) * MINUTE_MS, &o.values)
                    .unwrap();
            }
        }
    }
    let end = anchor + 5 * MINUTE_MS;
    replay_missing_entities(&engine, &det, anchor, MINUTE_MS, end, &mut prep_r, 2000, 64)
        .expect("replay");
    for i in 0..all_keys.len() {
        assert_eq!(
            prep_r[i].last_window_end_ms(),
            prep_n[i].last_window_end_ms(),
            "replay cursor mismatch for {}",
            all_keys[i]
        );
    }
    let (obs_w4, _) = collect_window_observations(
        &engine,
        &det,
        anchor + 4 * MINUTE_MS,
        anchor + 5 * MINUTE_MS,
    )
    .expect("w4");
    let batch_r = ad.score_owned_batch(
        meta_r.clone(),
        prep_r,
        None,
        anchor + 5 * MINUTE_MS,
        0,
        &[(
            anchor + 4 * MINUTE_MS,
            anchor + 5 * MINUTE_MS,
            obs_w4.clone(),
        )],
        0,
        None,
    );
    let rec_r = batch_r.records.clone();
    assert!(ad.commit_owned_batch(batch_r, None));
    // Fresh detector with identical config/anchor to score prep_n on window 4.
    let ad_ref = AdEngine::new_in_memory();
    ad_ref.create_detector(det.clone()).unwrap();
    ad_ref.start_detector("d-replay", None).unwrap();
    let (meta_n, _, _, _) = ad_ref
        .prepare_batch_models(
            "d-replay",
            None,
            false,
            &ad_ref.realtime_job_snapshots()[0].stamp,
            &[],
        )
        .unwrap();
    let batch_n = ad_ref.score_owned_batch(
        meta_n,
        prep_n,
        None,
        anchor + 5 * MINUTE_MS,
        0,
        &[(anchor + 4 * MINUTE_MS, anchor + 5 * MINUTE_MS, obs_w4)],
        0,
        None,
    );
    let rec_n = batch_n.records.clone();
    assert!(ad_ref.commit_owned_batch(batch_n, None));
    assert_eq!(rec_r.len(), rec_n.len());
    for (a, b) in rec_r.iter().zip(&rec_n) {
        assert_eq!(a.entity_key, b.entity_key);
        assert!(
            (a.anomaly_score - b.anomaly_score).abs() < 1e-12
                && (a.anomaly_grade - b.anomaly_grade).abs() < 1e-12
                && (a.confidence - b.confidence).abs() < 1e-12,
            "replay features differed from normal window query for {:?}",
            a.entity_key
        );
    }
    // Reset d-replay back to fresh state for the reopen check below.
    ad.stop_detector("d-replay").unwrap();
    ad.start_detector("d-replay", None).unwrap();
    let sj = ad.export_state().replace(
        &format!(
            "\"enabled_time_ms\":{}",
            ad.get_detector("d-replay")
                .unwrap()
                .enabled_time_ms
                .unwrap()
        ),
        &format!("\"enabled_time_ms\":{anchor}"),
    );
    ad.import_state(&sj).unwrap();

    // Run 6 windows, persist state + checkpoints, reopen engine, run 6 more windows.
    for w in 1..=6u64 {
        let snap = ad.realtime_job_snapshots()[0].clone();
        assert!(run_realtime(&engine, &ad, &snap, anchor + w * MINUTE_MS));
    }
    // Force a checkpoint save so reopen loads a checkpoint AND replays newer windows only.
    let items = ad.collect_due_checkpoints(Some("d-replay"), 25, 0, anchor + 6 * MINUTE_MS, true);
    let cp_store = ad.checkpoint_store().expect("cp store");
    let outcomes = cp_store.save_batch(&items);
    ad.apply_checkpoint_outcomes(&items, &outcomes, anchor + 6 * MINUTE_MS);
    engine.refresh_index(CHECKPOINT_INDEX).expect("refresh cp");
    engine
        .plugin_registry()
        .persist_all_plugin_state()
        .expect("persist");

    let reopened = reopen_with_docs(engine, &store, &["metrics", RESULT_INDEX, CHECKPOINT_INDEX]);
    let ad2 = crate::alerting_jobs::job_hooks(&reopened)
        .expect("job hooks")
        .ad()
        .expect("ad2")
        .clone();
    assert_eq!(
        ad2.detector_total_updates("d-replay").unwrap_or(0),
        0,
        "fresh cache after reopen"
    );
    for w in 7..=12u64 {
        let snap = ad2.realtime_job_snapshots()[0].clone();
        assert!(run_realtime(&reopened, &ad2, &snap, anchor + w * MINUTE_MS));
    }
    assert!(
        ad2.detector_total_updates("d-replay").unwrap_or(0) >= 6,
        "reopened detector must retain learned observations via checkpoint + replay"
    );
}

// ---------------------------------------------------------------------------
// Test 2: strict remote _mget errors vs corrupt/incompatible checkpoint
// ---------------------------------------------------------------------------
struct FakeMgetCluster {
    inner: StandaloneCluster,
    body: Mutex<String>,
    status: Mutex<u16>,
}

impl ClusterService for FakeMgetCluster {
    fn is_clustered(&self) -> bool {
        true
    }
    fn local_node_id(&self) -> NodeId {
        self.inner.local_node_id()
    }
    fn cluster_manager(&self) -> Option<NodeId> {
        Some(self.inner.local_node_id())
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
        _req: NodeHttpRequest,
    ) -> QuorixResult<NodeHttpResponse> {
        Ok(NodeHttpResponse {
            status: *self.status.lock().unwrap(),
            headers: Vec::new(),
            body: self.body.lock().unwrap().clone().into_bytes().into(),
        })
    }
}

#[test]
fn ad_v2_strict_mget_errors_and_corrupt_checkpoint_as_missing() {
    let store = new_store();
    let cluster = Arc::new(FakeMgetCluster {
        inner: StandaloneCluster::new("node-b".parse().unwrap()),
        body: Mutex::new(
            r#"{"docs":[{"_id":"k1","error":{"status":503,"reason":"unavailable"}}]}"#.to_owned(),
        ),
        status: Mutex::new(200),
    });
    let engine = open_engine(&store, cluster.clone());
    // Put CHECKPOINT_INDEX primary on node-b so is_local returns false and remote _mget runs.
    let node_b_id: NodeId = "node-b".parse().unwrap();
    let remote_node = (*unknown_node(node_b_id.clone())).clone();
    store
        .apply_delta_sync(ClusterStateDelta::NodeJoined { node: remote_node })
        .expect("join b");
    let cp_uuid = quorix_common::IndexUuid::from_bytes([0x99; 16]);
    store
        .apply_delta_sync(ClusterStateDelta::CreateIndex {
            uuid: cp_uuid,
            name: CHECKPOINT_INDEX.to_owned(),
            settings: IndexSettings::new(1, 0),
            mapping: IndexMapping::default(),
            shards: vec![quorix_common::ShardRouting {
                index_uuid: cp_uuid,
                shard_id: 0.into(),
                primary: true,
                node_id: Some(node_b_id),
                state: quorix_common::ShardState::Started,
                primary_term: 1.into(),
            }],
            primary_terms: Vec::new(),
        })
        .expect("create remote cp index");
    engine
        .apply_cluster_state()
        .expect("follow remote cp index");
    assert!(
        !crate::job_access::is_local(&engine, CHECKPOINT_INDEX, crate::job_access::Access::Read),
        "CHECKPOINT_INDEX must be remote"
    );
    let cp_store = IndexCheckpointStore::new(Arc::downgrade(
        &crate::alerting_jobs::job_hooks(&engine).expect("job hooks"),
    ));
    // Corrupt/wrong-schema/wrong-fingerprint/wrong-identity checkpoints count as missing and get overwritten.
    let ad = crate::alerting_jobs::job_hooks(&engine)
        .expect("job hooks")
        .ad()
        .expect("ad")
        .clone();
    let det = make_detector("d-bad", "d-bad", vec!["host"], 4, None);
    ad.create_detector(det.clone()).unwrap();
    ad.start_detector("d-bad", None).unwrap();
    let (meta, _, _, _) = ad
        .prepare_batch_models(
            "d-bad",
            None,
            false,
            &ad.realtime_job_snapshots()[0].stamp,
            &[],
        )
        .unwrap();
    let fp = meta.config_fingerprint.clone();
    let loaded = vec![
        (
            "bad-decode".to_owned(),
            Some(LoadedCheckpoint {
                detector_id: meta.detector_id.clone(),
                instance_id: meta.instance_id.clone(),
                stream_id: meta.stream_id.clone(),
                entity_key: "bad-decode".to_owned(),
                model_b64: "!!!not-base64!!!".to_owned(),
                last_window_end_ms: 100,
                schema_version: CHECKPOINT_SCHEMA_VERSION,
                config_fingerprint: fp.clone(),
            }),
        ),
        (
            "bad-schema".to_owned(),
            Some(LoadedCheckpoint {
                detector_id: meta.detector_id.clone(),
                instance_id: meta.instance_id.clone(),
                stream_id: meta.stream_id.clone(),
                entity_key: "bad-schema".to_owned(),
                model_b64: String::new(),
                last_window_end_ms: 100,
                schema_version: 99,
                config_fingerprint: fp.clone(),
            }),
        ),
        (
            "bad-fp".to_owned(),
            Some(LoadedCheckpoint {
                detector_id: meta.detector_id.clone(),
                instance_id: meta.instance_id.clone(),
                stream_id: meta.stream_id.clone(),
                entity_key: "bad-fp".to_owned(),
                model_b64: String::new(),
                last_window_end_ms: 100,
                schema_version: CHECKPOINT_SCHEMA_VERSION,
                config_fingerprint: "other".to_owned(),
            }),
        ),
        (
            "bad-id".to_owned(),
            Some(LoadedCheckpoint {
                detector_id: "other-det".to_owned(),
                instance_id: meta.instance_id.clone(),
                stream_id: meta.stream_id.clone(),
                entity_key: "bad-id".to_owned(),
                model_b64: String::new(),
                last_window_end_ms: 100,
                schema_version: CHECKPOINT_SCHEMA_VERSION,
                config_fingerprint: fp.clone(),
            }),
        ),
    ];
    let (prep, bad, _) = ad.prepare_entities_from_checkpoints(&meta, loaded, |s| {
        quorix_security::base64_decode(s).map_err(str::to_owned)
    });
    assert_eq!(prep.len(), 4);
    assert_eq!(
        bad.len(),
        4,
        "all four bad checkpoints must be logged as missing"
    );

    // Verify remote _mget HTTP 200 item 503 and short docs array return Err.
    let err1 = cp_store.mget(&["k1".to_owned()]).unwrap_err();
    assert!(
        err1.contains("item error") && err1.contains("503"),
        "got: {err1}"
    );
    *cluster.body.lock().unwrap() = r#"{"docs":[]}"#.to_owned();
    let err2 = cp_store.mget(&["k1".to_owned()]).unwrap_err();
    assert!(err2.contains("length mismatch"), "got: {err2}");

    // End-to-end local overwrite check: corrupt/wrong-schema/wrong-fp docs on disk are replaced.
    let lstore = new_store();
    let lengine = open_engine(
        &lstore,
        Arc::new(StandaloneCluster::new("node-a".parse().unwrap())),
    );
    create_metrics_index(&lengine);
    lengine.create_index(CHECKPOINT_INDEX, br#"{"mappings":{"dynamic":false,"properties":{"detector_id":{"type":"keyword"},"detector_instance_id":{"type":"keyword"},"stream_id":{"type":"keyword"},"entity_key":{"type":"keyword"},"config_fingerprint":{"type":"keyword"},"last_window_end_ms":{"type":"long"},"updated_time_ms":{"type":"long"},"schema_version":{"type":"integer"},"model_b64":{"type":"keyword","index":false}}}}"#).unwrap();
    let lad = crate::alerting_jobs::job_hooks(&lengine)
        .expect("job hooks")
        .ad()
        .expect("ad")
        .clone();
    lad.create_detector(make_detector("d-ov", "d-ov", vec!["host"], 4, None))
        .unwrap();
    lad.start_detector("d-ov", None).unwrap();
    let ldet = lad.get_detector("d-ov").unwrap();
    let anchor = ldet.enabled_time_ms.unwrap();
    let (inst, stream) = lad.detector_identity("d-ov").unwrap();
    let lfp = config_fingerprint(&ldet);
    let keys = [
        (
            "[\"a\"]",
            json!({"detector_id": "d-ov", "detector_instance_id": inst, "stream_id": stream, "entity_key": "[\"a\"]", "config_fingerprint": lfp, "last_window_end_ms": 0, "updated_time_ms": 0, "schema_version": CHECKPOINT_SCHEMA_VERSION, "model_b64": "!!!junk!!!"}),
        ),
        (
            "[\"b\"]",
            json!({"detector_id": "d-ov", "detector_instance_id": inst, "stream_id": stream, "entity_key": "[\"b\"]", "config_fingerprint": lfp, "last_window_end_ms": 0, "updated_time_ms": 0, "schema_version": 99, "model_b64": ""}),
        ),
        (
            "[\"c\"]",
            json!({"detector_id": "d-ov", "detector_instance_id": inst, "stream_id": stream, "entity_key": "[\"c\"]", "config_fingerprint": "wrong-fp", "last_window_end_ms": 0, "updated_time_ms": 0, "schema_version": CHECKPOINT_SCHEMA_VERSION, "model_b64": ""}),
        ),
    ];
    let mut initial_seqs = Vec::new();
    for (ek, doc) in &keys {
        let id = deterministic_checkpoint_id("d-ov", &inst, &stream, ek);
        let w = lengine
            .index_doc(
                CHECKPOINT_INDEX,
                Some(&id),
                doc.to_string().as_bytes(),
                &WriteOptions::default(),
            )
            .unwrap();
        initial_seqs.push((id, w.seq_no));
        index_metric(
            &lengine,
            &format!("m-{ek}"),
            json!({"@timestamp": anchor + 1000, "host": ek.trim_matches(|c| c == '[' || c == ']' || c == '"'), "cpu": 10.0, "mem": 20.0}),
        );
    }
    lengine.refresh_index(CHECKPOINT_INDEX).unwrap();
    lengine.refresh_index("metrics").unwrap();
    let snap = lad.realtime_job_snapshots()[0].clone();
    assert!(run_realtime(&lengine, &lad, &snap, anchor + MINUTE_MS));
    let items = lad.collect_due_checkpoints(Some("d-ov"), 25, 0, anchor + MINUTE_MS, true);
    let outcomes = lad.checkpoint_store().unwrap().save_batch(&items);
    assert!(
        outcomes
            .iter()
            .all(|o| matches!(o, CheckpointSaveOutcome::Saved)),
        "bad checkpoints must be overwritten cleanly: {outcomes:?}"
    );
    lad.apply_checkpoint_outcomes(&items, &outcomes, anchor + MINUTE_MS);
    lengine.refresh_index(CHECKPOINT_INDEX).unwrap();
    let mut after_seqs = Vec::new();
    for (id, old_seq) in &initial_seqs {
        let doc = lengine
            .get_doc(CHECKPOINT_INDEX, id, true, false)
            .unwrap()
            .expect("replaced checkpoint");
        assert!(doc.seq_no > *old_seq, "seq_no must advance on overwrite");
        let v: Value = serde_json::from_slice(&doc.source).unwrap();
        assert_eq!(
            v["schema_version"].as_u64(),
            Some(CHECKPOINT_SCHEMA_VERSION as u64)
        );
        assert_eq!(v["config_fingerprint"].as_str(), Some(lfp.as_str()));
        let bytes = quorix_security::base64_decode(v["model_b64"].as_str().unwrap()).unwrap();
        RandomCutForest::from_checkpoint_bytes(&bytes)
            .expect("overwritten checkpoint must decode cleanly");
        after_seqs.push((id.clone(), doc.seq_no));
    }
    // Reopening and running a second round loads the valid overwritten checkpoints without rewriting.
    let reopened = reopen_with_docs(
        lengine,
        &lstore,
        &["metrics", RESULT_INDEX, CHECKPOINT_INDEX],
    );
    let lad2 = crate::alerting_jobs::job_hooks(&reopened)
        .expect("job hooks")
        .ad()
        .unwrap()
        .clone();
    let before_seqs: Vec<(String, i64)> = after_seqs
        .iter()
        .map(|(id, _)| {
            let d = reopened
                .get_doc(CHECKPOINT_INDEX, id, true, false)
                .unwrap()
                .unwrap();
            (id.clone(), d.seq_no)
        })
        .collect();
    let snap2 = lad2.realtime_job_snapshots()[0].clone();
    index_metric(
        &reopened,
        "w2-a",
        json!({"@timestamp": anchor + MINUTE_MS + 1000, "host": "a", "cpu": 11.0, "mem": 21.0}),
    );
    reopened.refresh_index("metrics").unwrap();
    assert!(run_realtime(
        &reopened,
        &lad2,
        &snap2,
        anchor + 2 * MINUTE_MS
    ));
    let b_seq_same = reopened
        .get_doc(CHECKPOINT_INDEX, &before_seqs[1].0, true, false)
        .unwrap()
        .unwrap()
        .seq_no
        == before_seqs[1].1;
    let c_seq_same = reopened
        .get_doc(CHECKPOINT_INDEX, &before_seqs[2].0, true, false)
        .unwrap()
        .unwrap()
        .seq_no
        == before_seqs[2].1;
    assert!(
        b_seq_same && c_seq_same,
        "untouched replaced checkpoints must not be rewritten (overwrite loop ends)"
    );
    let a_doc = reopened
        .get_doc(CHECKPOINT_INDEX, &before_seqs[0].0, true, false)
        .unwrap()
        .unwrap();
    let a_val: Value = serde_json::from_slice(&a_doc.source).unwrap();
    let a_bytes = quorix_security::base64_decode(a_val["model_b64"].as_str().unwrap()).unwrap();
    RandomCutForest::from_checkpoint_bytes(&a_bytes).expect("a remains valid after round 2");
}

// ---------------------------------------------------------------------------
// Test 3: create_only results with stream_id
// ---------------------------------------------------------------------------
#[test]
fn ad_v2_create_only_results_with_stream_id() {
    let store = new_store();
    let engine = open_engine(
        &store,
        Arc::new(StandaloneCluster::new("node-a".parse().unwrap())),
    );
    create_metrics_index(&engine);
    let rstore = IndexResultStore::new(Arc::downgrade(
        &crate::alerting_jobs::job_hooks(&engine).expect("job hooks"),
    ));
    let r1 = AnomalyResultRecord {
        detector_id: "d1".to_owned(),
        task_id: None,
        stream_id: "stream-a".to_owned(),
        entity: Some("h1".to_owned()),
        entity_key: Some("[\"h1\"]".to_owned()),
        result_index: RESULT_INDEX.to_owned(),
        data_start_time_ms: 0,
        data_end_time_ms: MINUTE_MS,
        anomaly_score: 999.0,
        anomaly_grade: 0.9,
        confidence: 1.0,
        feature_values: vec![1.0],
        expected_values: vec![1.0],
        attribution: vec![1.0],
        feature_meta: Vec::new(),
        category_fields: Vec::new(),
    };
    let mut r1_overwrite = r1.clone();
    r1_overwrite.anomaly_score = 0.0;
    let mut r2 = r1.clone();
    r2.stream_id = "stream-b".to_owned();

    assert_ne!(
        deterministic_result_id(&r1),
        deterministic_result_id(&r2),
        "stream_id must scope deterministic result _id even when task_id is None"
    );
    rstore
        .store_batch(std::slice::from_ref(&r1))
        .expect("first create");
    rstore
        .store_batch(&[r1_overwrite])
        .expect("409 counts as done");
    engine.refresh_index(RESULT_INDEX).expect("refresh");
    let got = engine
        .get_doc(RESULT_INDEX, &deterministic_result_id(&r1), true, false)
        .expect("get")
        .expect("doc exists");
    let val: Value = serde_json::from_slice(&got.source).expect("json");
    assert_eq!(
        val["anomaly_score"].as_f64(),
        Some(999.0),
        "create_only must never overwrite"
    );
}

// ---------------------------------------------------------------------------
// Test 4: failing checkpoint store never stalls RT; breaker reserves before alloc
// ---------------------------------------------------------------------------
struct AlwaysFailCpStore;
impl AdCheckpointStore for AlwaysFailCpStore {
    fn mget(&self, ids: &[String]) -> Result<Vec<Option<LoadedCheckpoint>>, String> {
        Ok(vec![None; ids.len()])
    }
    fn save_batch(&self, items: &[CheckpointWriteItem]) -> Vec<CheckpointSaveOutcome> {
        vec![CheckpointSaveOutcome::Failed("read-only index".to_owned()); items.len()]
    }
}

#[test]
fn ad_v2_checkpoint_failure_never_stalls_rt_and_breaker_reserves_before_alloc() {
    let store = new_store();
    let engine = open_engine(
        &store,
        Arc::new(StandaloneCluster::new("node-a".parse().unwrap())),
    );
    create_metrics_index(&engine);
    let ad = crate::alerting_jobs::job_hooks(&engine)
        .expect("job hooks")
        .ad()
        .expect("ad")
        .clone();
    ad.set_checkpoint_store(Arc::new(AlwaysFailCpStore));
    ad.create_detector(make_detector("d-ro", "d-ro", vec!["host"], 4, None))
        .unwrap();
    ad.start_detector("d-ro", None).unwrap();
    let anchor = ad.get_detector("d-ro").unwrap().enabled_time_ms.unwrap();
    index_metric(
        &engine,
        "1",
        json!({"@timestamp": anchor + 1000, "host": "h1", "cpu": 5.0, "mem": 10.0}),
    );
    index_metric(
        &engine,
        "2",
        json!({"@timestamp": anchor + MINUTE_MS + 1000, "host": "h1", "cpu": 6.0, "mem": 11.0}),
    );
    engine.refresh_index("metrics").unwrap();
    engine.plugin_registry().persist_all_plugin_state().unwrap();

    for w in 1..=2u64 {
        let snap = ad.realtime_job_snapshots()[0].clone();
        assert!(run_realtime(&engine, &ad, &snap, anchor + w * MINUTE_MS));
    }
    engine.refresh_index(RESULT_INDEX).unwrap();
    assert_eq!(
        all_results(&engine).len(),
        2,
        "checkpoint failure must never stall RT results"
    );
    assert!(
        ad.detector_checkpoint_status("d-ro").1.is_some(),
        "failed save must record last_checkpoint_error"
    );

    // Pre-allocation breaker refusal test.
    let tiny = Arc::new(CircuitBreakerRegistry::from_limits(BreakerLimits {
        parent: 128,
        request: 128,
        in_flight_requests: 128,
        fielddata: 128,
        knn: 128,
        script: 128,
    }));
    let tight = AdEngine::with_dependencies(tiny, None, 128, 2);
    let det = make_detector("d-tiny", "d-tiny", vec!["host"], 4, None);
    tight.create_detector(det).unwrap();
    tight.start_detector("d-tiny", None).unwrap();
    let (tmeta, _, _, _) = tight
        .prepare_batch_models(
            "d-tiny",
            None,
            false,
            &tight.realtime_job_snapshots()[0].stamp,
            &[],
        )
        .unwrap();
    let (prep, _, refused) =
        tight.prepare_entities_from_checkpoints(&tmeta, vec![("h1".to_owned(), None)], |s| {
            quorix_security::base64_decode(s).map_err(str::to_owned)
        });
    assert!(prep.is_empty(), "refused entity gets no model");
    assert_eq!(refused, vec!["h1".to_owned()]);
}

// ---------------------------------------------------------------------------
// Test 5: historical task interrupted by reopen ends as STOPPED
// ---------------------------------------------------------------------------
#[test]
fn ad_v2_historical_interruption_stops_task_on_reopen() {
    let store = new_store();
    let engine = open_engine(
        &store,
        Arc::new(StandaloneCluster::new("node-a".parse().unwrap())),
    );
    create_metrics_index(&engine);
    let ad = crate::alerting_jobs::job_hooks(&engine)
        .expect("job hooks")
        .ad()
        .expect("ad")
        .clone();
    let range = DetectionDateRange {
        start_time_ms: 0,
        end_time_ms: 10 * MINUTE_MS,
    };
    ad.create_detector(make_detector("d-hist", "d-hist", vec![], 4, Some(range)))
        .unwrap();
    let task = ad.start_detector("d-hist", Some(range)).unwrap();
    assert_eq!(task.state, TaskState::Running);
    engine
        .plugin_registry()
        .persist_all_plugin_state()
        .expect("persist");

    let reopened = reopen_with_docs(engine, &store, &["metrics", RESULT_INDEX]);
    let ad2 = crate::alerting_jobs::job_hooks(&reopened)
        .expect("job hooks")
        .ad()
        .expect("ad2")
        .clone();
    let after = ad2.get_task(&task.task_id).expect("task exists");
    assert_eq!(
        after.state,
        TaskState::Stopped,
        "interrupted historical task must be STOPPED"
    );
    assert!(after.execution_end_time_ms.is_some());
}

// ---------------------------------------------------------------------------
// Test 6: OpenSearch 3.10 TTL cleanup (7d) and delete-by-detector cleanup
// ---------------------------------------------------------------------------
#[test]
fn ad_v2_ttl_and_delete_by_detector_cleanup() {
    let store = new_store();
    let engine = open_engine(
        &store,
        Arc::new(StandaloneCluster::new("node-a".parse().unwrap())),
    );
    create_metrics_index(&engine);
    let ad = crate::alerting_jobs::job_hooks(&engine)
        .expect("job hooks")
        .ad()
        .expect("ad")
        .clone();
    ad.create_detector(make_detector("d-sw", "d-sw", vec!["host"], 4, None))
        .unwrap();
    ad.create_detector(make_detector("d-keep", "d-keep", vec!["host"], 4, None))
        .unwrap();
    let now = 10 * DAY_MS;
    let old_ts = now - 8 * DAY_MS;
    let recent_ts = now - 2 * DAY_MS;
    engine.create_index(CHECKPOINT_INDEX, br#"{"mappings":{"dynamic":false,"properties":{"detector_id":{"type":"keyword"},"updated_time_ms":{"type":"long"}}}}"#).unwrap();
    let put = |id: &str, det: &str, ts: u64| {
        engine
            .index_doc(
                CHECKPOINT_INDEX,
                Some(id),
                json!({"detector_id": det, "updated_time_ms": ts})
                    .to_string()
                    .as_bytes(),
                &WriteOptions::default(),
            )
            .unwrap();
    };
    put("recent-sw", "d-sw", recent_ts);
    put("expired-keep", "d-keep", old_ts);
    put("recent-keep", "d-keep", recent_ts);
    engine.refresh_index(CHECKPOINT_INDEX).unwrap();

    cleanup_old_checkpoints(&engine, now);
    engine.refresh_index(CHECKPOINT_INDEX).unwrap();
    assert!(
        engine
            .get_doc(CHECKPOINT_INDEX, "expired-keep", true, false)
            .unwrap()
            .is_none(),
        "checkpoint older than 7d must be removed by TTL cleanup"
    );
    assert!(
        engine
            .get_doc(CHECKPOINT_INDEX, "recent-keep", true, false)
            .unwrap()
            .is_some()
    );
    assert!(
        engine
            .get_doc(CHECKPOINT_INDEX, "recent-sw", true, false)
            .unwrap()
            .is_some()
    );

    ad.delete_detector("d-sw").unwrap();
    ad.delete_detector_checkpoints("d-sw");
    engine.refresh_index(CHECKPOINT_INDEX).unwrap();
    assert!(
        engine
            .get_doc(CHECKPOINT_INDEX, "recent-sw", true, false)
            .unwrap()
            .is_none(),
        "deleting a detector removes its checkpoints"
    );
    assert!(
        engine
            .get_doc(CHECKPOINT_INDEX, "recent-keep", true, false)
            .unwrap()
            .is_some()
    );
}

// ---------------------------------------------------------------------------
// Test 7: running PUT 400 status_exception + 1.1.1 identity persistence
// ---------------------------------------------------------------------------
#[test]
fn ad_v2_running_update_refused_and_111_identity_persisted() {
    let store = new_store();
    let engine = open_engine(
        &store,
        Arc::new(StandaloneCluster::new("node-a".parse().unwrap())),
    );
    let ad = crate::alerting_jobs::job_hooks(&engine)
        .expect("job hooks")
        .ad()
        .expect("ad")
        .clone();
    let router = AdPluginRouter::new(Arc::clone(&ad));
    ad.create_detector(make_detector("d-run", "d-run", vec![], 4, None))
        .unwrap();
    ad.start_detector("d-run", None).unwrap();
    let body = json!({
        "name": "d-run",
        "time_field": "@timestamp",
        "indices": ["metrics"],
        "feature_attributes": [{"feature_name": "cpu", "feature_enabled": true, "aggregation_query": {"cpu": {"avg": {"field": "cpu"}}}}],
        "detection_interval": {"period": {"interval": 1, "unit": "Minutes"}}
    });
    let mut path_params = BTreeMap::new();
    path_params.insert("detector_id".to_owned(), "d-run".to_owned());
    let req = PluginRequest {
        method: "PUT".to_owned(),
        path: "/_plugins/_anomaly_detection/detectors/d-run".to_owned(),
        query: BTreeMap::new(),
        path_params,
        body: body.to_string().into_bytes(),
        headers: BTreeMap::new(),
    };
    let rt = tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap();
    let resp = rt
        .block_on(router.handle(req, &SecurityContext::unrestricted()))
        .expect("plugin response");
    assert_eq!(resp.status, 400);
    let parsed: Value = serde_json::from_slice(&resp.body).unwrap();
    assert_eq!(parsed["error"]["type"].as_str(), Some("status_exception"));
    assert_eq!(
        parsed["error"]["reason"].as_str(),
        Some("Job is running: d-run")
    );

    // Simulate 1.1.1 state without detector_instances / detector_streams.
    // run_realtime must persist identity automatically BEFORE running any window,
    // and when persistence fails, no window/result/checkpoint runs and _profile shows the error.
    let mut legacy: Value = serde_json::from_str(&ad.export_state()).unwrap();
    legacy.as_object_mut().unwrap().remove("detector_instances");
    legacy.as_object_mut().unwrap().remove("detector_streams");
    ad.import_state(&legacy.to_string()).unwrap();
    assert!(!ad.is_identity_persisted("d-run"));
    create_metrics_index(&engine);
    let anchor = ad.get_detector("d-run").unwrap().enabled_time_ms.unwrap();
    index_metric(
        &engine,
        "p1",
        json!({"@timestamp": anchor + 1000, "cpu": 10.0, "mem": 20.0}),
    );
    engine.refresh_index("metrics").unwrap();
    // Hold plugin job gate so persist_all_plugin_state_with_timeout fails.
    let reg = engine.plugin_registry().clone();
    let (tx, rx) = std::sync::mpsc::channel();
    let (rel_tx, rel_rx) = std::sync::mpsc::channel();
    let holder = std::thread::spawn(move || {
        let _ = reg.run_plugin_job_step("anomaly-detection", || {
            let _ = tx.send(());
            let _ = rel_rx.recv_timeout(std::time::Duration::from_secs(10));
        });
    });
    rx.recv_timeout(std::time::Duration::from_secs(5))
        .expect("holder entered gate");
    let snap = ad.realtime_job_snapshots()[0].clone();
    let failed = run_realtime(&engine, &ad, &snap, anchor + MINUTE_MS);
    let _ = rel_tx.send(());
    holder.join().unwrap();
    // Wait: run_realtime holds plugin gate up to 5s then fails before window/result/checkpoint.
    assert!(!failed, "identity persist failure must abort the round");
    assert!(
        ad.detector_checkpoint_status("d-run").1.is_some(),
        "identity persist failure must appear in _profile last_checkpoint_error"
    );
    engine.refresh_index(RESULT_INDEX).unwrap();
    assert_eq!(all_results(&engine).len(), 0, "no result before identity");
    // Now gate is free; run_realtime automatically persists identity and runs the window.
    let snap = ad.realtime_job_snapshots()[0].clone();
    assert!(run_realtime(&engine, &ad, &snap, anchor + MINUTE_MS));
    assert!(ad.is_identity_persisted("d-run"));
    let state_snap = store.current_state();
    let persisted = state_snap.custom_entries(KIND_PLUGIN_STATE);
    let raw = persisted
        .iter()
        .find(|(k, _)| *k == "anomaly-detection")
        .unwrap()
        .1;
    let pv: Value = serde_json::from_str(raw).unwrap();
    assert!(pv["detector_instances"]["d-run"].is_string());
    assert!(pv["detector_streams"]["d-run"].is_string());
}

// ---------------------------------------------------------------------------
// Test 8: seeded random faults + real reopen match clean run
// ---------------------------------------------------------------------------
struct FaultyCpStore {
    inner: IndexCheckpointStore,
    fail_mget: AtomicBool,
    fail_save: AtomicBool,
    conflict_save: AtomicBool,
}
impl AdCheckpointStore for FaultyCpStore {
    fn mget(&self, ids: &[String]) -> Result<Vec<Option<LoadedCheckpoint>>, String> {
        if self.fail_mget.swap(false, Ordering::AcqRel) {
            return Err("injected mget 503".to_owned());
        }
        self.inner.mget(ids)
    }
    fn save_batch(&self, items: &[CheckpointWriteItem]) -> Vec<CheckpointSaveOutcome> {
        if self.fail_save.swap(false, Ordering::AcqRel)
            || self.conflict_save.swap(false, Ordering::AcqRel)
        {
            return vec![
                CheckpointSaveOutcome::Failed("injected save error".to_owned());
                items.len()
            ];
        }
        self.inner.save_batch(items)
    }
}

struct FaultyResultStore {
    inner: IndexResultStore,
    fail_next: AtomicBool,
}
impl AdResultStore for FaultyResultStore {
    fn store(&self, record: &AnomalyResultRecord) {
        self.inner.store(record);
    }
    fn store_batch(&self, records: &[AnomalyResultRecord]) -> Result<(), String> {
        if self.fail_next.swap(false, Ordering::AcqRel) {
            return Err("injected bulk item 503".to_owned());
        }
        self.inner.store_batch(records)
    }
}

fn seed_dataset(engine: &SingleNodeEngine, anchor: u64) {
    create_metrics_index(engine);
    for w in 0..18u64 {
        let ts = anchor + w * MINUTE_MS + 10_000;
        let spike = if w == 15 { 500.0 } else { 0.0 };
        index_metric(
            engine,
            &format!("w{w}-a"),
            json!({"@timestamp": ts, "host": "a", "cpu": 10.0 + (w % 3) as f64 + spike, "mem": 40.0}),
        );
        index_metric(
            engine,
            &format!("w{w}-b"),
            json!({"@timestamp": ts, "host": "b", "cpu": 20.0 + (w % 2) as f64, "mem": 60.0}),
        );
        if w % 3 == 0 {
            index_metric(
                engine,
                &format!("w{w}-s"),
                json!({"@timestamp": ts, "host": "sparse", "cpu": 5.0, "mem": 15.0}),
            );
        }
    }
    engine.refresh_index("metrics").unwrap();
}

#[test]
fn ad_v2_seeded_random_faults_and_real_reopen_match_clean_run() {
    // Clean run.
    let clean_store = new_store();
    let clean_engine = open_engine(
        &clean_store,
        Arc::new(StandaloneCluster::new("node-a".parse().unwrap())),
    );
    let clean_ad = crate::alerting_jobs::job_hooks(&clean_engine)
        .expect("job hooks")
        .ad()
        .expect("ad")
        .clone();
    clean_ad
        .create_detector(make_detector("d-cmp", "d-cmp", vec!["host"], 4, None))
        .unwrap();
    clean_ad.start_detector("d-cmp", None).unwrap();
    let anchor = clean_ad
        .get_detector("d-cmp")
        .unwrap()
        .enabled_time_ms
        .unwrap();
    seed_dataset(&clean_engine, anchor);
    for w in 1..=18u64 {
        let snap = clean_ad.realtime_job_snapshots()[0].clone();
        assert!(run_realtime(
            &clean_engine,
            &clean_ad,
            &snap,
            anchor + w * MINUTE_MS
        ));
    }
    clean_engine.refresh_index(RESULT_INDEX).unwrap();
    let clean_res = all_results(&clean_engine);

    // Faulted run with deterministic SplitMix64 faults + real engine reopen.
    let fault_store = new_store();
    let mut engine = open_engine(
        &fault_store,
        Arc::new(StandaloneCluster::new("node-a".parse().unwrap())),
    );
    let ad = crate::alerting_jobs::job_hooks(&engine)
        .expect("job hooks")
        .ad()
        .expect("ad")
        .clone();
    ad.create_detector(make_detector("d-cmp", "d-cmp", vec!["host"], 4, None))
        .unwrap();
    ad.start_detector("d-cmp", None).unwrap();
    let state_fixed = ad.export_state().replace(
        &format!(
            "\"enabled_time_ms\":{}",
            ad.get_detector("d-cmp").unwrap().enabled_time_ms.unwrap()
        ),
        &format!("\"enabled_time_ms\":{anchor}"),
    );
    ad.import_state(&state_fixed).unwrap();
    // Force identical stream_id so result _id comparison is exact.
    let clean_state: Value = serde_json::from_str(&clean_ad.export_state()).unwrap();
    let clean_stream = clean_state["detector_streams"]["d-cmp"].as_str().unwrap();
    let mut fault_state: Value = serde_json::from_str(&ad.export_state()).unwrap();
    fault_state["detector_streams"]["d-cmp"] = json!(clean_stream);
    ad.import_state(&fault_state.to_string()).unwrap();
    seed_dataset(&engine, anchor);
    engine.plugin_registry().persist_all_plugin_state().unwrap();

    let mut rng = SplitMix64::new(0x1720_0002_CAFE_BABE);
    for w in 1..=18u64 {
        let mut retries = 0;
        loop {
            let ad_cur = crate::alerting_jobs::job_hooks(&engine)
                .expect("job hooks")
                .ad()
                .expect("ad")
                .clone();
            let cp = Arc::new(FaultyCpStore {
                inner: IndexCheckpointStore::new(Arc::downgrade(
                    &crate::alerting_jobs::job_hooks(&engine).expect("job hooks"),
                )),
                fail_mget: AtomicBool::new(retries == 0 && rng.next_usize(5) == 0),
                fail_save: AtomicBool::new(rng.next_usize(4) == 0),
                conflict_save: AtomicBool::new(rng.next_usize(4) == 0),
            });
            let rs = Arc::new(FaultyResultStore {
                inner: IndexResultStore::new(Arc::downgrade(
                    &crate::alerting_jobs::job_hooks(&engine).expect("job hooks"),
                )),
                fail_next: AtomicBool::new(retries == 0 && rng.next_usize(5) == 0),
            });
            ad_cur.set_checkpoint_store(cp);
            ad_cur.set_result_store(rs);
            let snap = ad_cur.realtime_job_snapshots()[0].clone();
            let ok = run_realtime(&engine, &ad_cur, &snap, anchor + w * MINUTE_MS);
            if ok {
                break;
            }
            retries += 1;
            assert!(retries <= 5, "window {w} failed to recover");
        }
        if w % 4 == 0 {
            let ad_cur = crate::alerting_jobs::job_hooks(&engine)
                .expect("job hooks")
                .ad()
                .expect("ad")
                .clone();
            let items =
                ad_cur.collect_due_checkpoints(Some("d-cmp"), 25, 0, anchor + w * MINUTE_MS, true);
            if !items.is_empty() {
                let s = IndexCheckpointStore::new(Arc::downgrade(
                    &crate::alerting_jobs::job_hooks(&engine).expect("job hooks"),
                ));
                let out = s.save_batch(&items);
                ad_cur.apply_checkpoint_outcomes(&items, &out, anchor + w * MINUTE_MS);
            }
            engine.refresh_index(CHECKPOINT_INDEX).ok();
            engine.refresh_index(RESULT_INDEX).ok();
            engine.plugin_registry().persist_all_plugin_state().unwrap();
            engine = reopen_with_docs(
                engine,
                &fault_store,
                &["metrics", RESULT_INDEX, CHECKPOINT_INDEX],
            );
        }
    }
    engine.refresh_index(RESULT_INDEX).unwrap();
    let fault_res = all_results(&engine);
    assert_eq!(
        fault_res.len(),
        clean_res.len(),
        "result count must match clean run"
    );
    for (id, (cs, cg, cc)) in &clean_res {
        let (fs, fg, fc) = fault_res.get(id).expect("missing result id in fault run");
        assert!(
            (cs - fs).abs() < 1e-9 && (cg - fg).abs() < 1e-9 && (cc - fc).abs() < 1e-9,
            "mismatch at {id}"
        );
    }
}

// ---------------------------------------------------------------------------
// Blocker 1: restart inside one interval never learns W twice
// ---------------------------------------------------------------------------
#[test]
fn ad_v2_blocker1_no_double_learn_inside_same_interval() {
    let store = new_store();
    let engine = open_engine(
        &store,
        Arc::new(StandaloneCluster::new("node-a".parse().unwrap())),
    );
    create_metrics_index(&engine);
    let ad = crate::alerting_jobs::job_hooks(&engine)
        .expect("job hooks")
        .ad()
        .expect("ad")
        .clone();
    let det = make_detector("d-b1", "d-b1", vec!["host"], 4, None);
    ad.create_detector(det).unwrap();
    ad.start_detector("d-b1", None).unwrap();
    let anchor = ad.get_detector("d-b1").unwrap().enabled_time_ms.unwrap();
    let det = ad.get_detector("d-b1").unwrap();
    index_metric(
        &engine,
        "m1",
        json!({"@timestamp": anchor + 1000, "host": "h1", "cpu": 10.0, "mem": 20.0}),
    );
    engine.refresh_index("metrics").unwrap();
    let snap = ad.realtime_job_snapshots()[0].clone();
    assert!(run_realtime(&engine, &ad, &snap, anchor + MINUTE_MS));
    let before_updates = ad.detector_total_updates("d-b1").unwrap();
    assert_eq!(before_updates, 1);

    let items = ad.collect_due_checkpoints(Some("d-b1"), 25, 0, anchor + MINUTE_MS, true);
    let cp_store = ad.checkpoint_store().unwrap();
    let outcomes = cp_store.save_batch(&items);
    ad.apply_checkpoint_outcomes(&items, &outcomes, anchor + MINUTE_MS);
    engine.refresh_index(CHECKPOINT_INDEX).unwrap();
    engine.plugin_registry().persist_all_plugin_state().unwrap();

    // Simulate crash/reopen BEFORE last_window_end_ms moved: fresh engine loads checkpoint whose
    // own cursor is already == anchor + MINUTE_MS, so window 1 is skipped instead of learned twice.
    let reopened = reopen_with_docs(engine, &store, &["metrics", RESULT_INDEX, CHECKPOINT_INDEX]);
    let ad2 = crate::alerting_jobs::job_hooks(&reopened)
        .expect("job hooks")
        .ad()
        .unwrap()
        .clone();
    let snap2 = ad2.realtime_job_snapshots()[0].clone();
    assert!(run_realtime(&reopened, &ad2, &snap2, anchor + MINUTE_MS));
    assert_eq!(
        ad2.detector_total_updates("d-b1").unwrap(),
        1,
        "entity already covering window end must not be learned twice"
    );
    let _ = det;
}

// ---------------------------------------------------------------------------
// Blocker 3 / Decision 5: partial search responses are used and reported
// ---------------------------------------------------------------------------
#[test]
fn ad_v2_blocker3_partial_search_response_reported() {
    assert!(
        search_partial_error(
            &json!({"_shards": {"failed": 0}, "timed_out": false, "terminated_early": false})
        )
        .is_none()
    );
    assert!(search_partial_error(&json!({"_shards": {"failed": 1}})).is_some());
    assert!(search_partial_error(&json!({"timed_out": true})).is_some());
    assert!(search_partial_error(&json!({"terminated_early": true})).is_some());
}

// ---------------------------------------------------------------------------
// Blocker 4: historical writes results first, retries, then FAILED
// ---------------------------------------------------------------------------
struct CountingFailResultStore {
    calls: std::sync::atomic::AtomicUsize,
}
impl AdResultStore for CountingFailResultStore {
    fn store(&self, _record: &AnomalyResultRecord) {}
    fn store_batch(&self, _records: &[AnomalyResultRecord]) -> Result<(), String> {
        self.calls.fetch_add(1, Ordering::AcqRel);
        Err("bulk write 503".to_owned())
    }
}

#[test]
fn ad_v2_blocker4_historical_results_first_retry_then_failed() {
    let store = new_store();
    let engine = open_engine(
        &store,
        Arc::new(StandaloneCluster::new("node-a".parse().unwrap())),
    );
    create_metrics_index(&engine);
    let ad = crate::alerting_jobs::job_hooks(&engine)
        .expect("job hooks")
        .ad()
        .unwrap()
        .clone();
    let base = 1_700_000_000_000u64;
    let range = DetectionDateRange {
        start_time_ms: base,
        end_time_ms: base + MINUTE_MS,
    };
    ad.create_detector(make_detector("d-hfail", "d-hfail", vec![], 4, Some(range)))
        .unwrap();
    index_metric(
        &engine,
        "h1",
        json!({"@timestamp": base + 1000, "cpu": 10.0, "mem": 20.0}),
    );
    engine.refresh_index("metrics").unwrap();
    let rs = Arc::new(CountingFailResultStore {
        calls: std::sync::atomic::AtomicUsize::new(0),
    });
    ad.set_result_store(rs.clone());
    let task = ad.start_detector("d-hfail", Some(range)).unwrap();
    let snap = ad.historical_job_snapshots()[0].clone();
    // F2: retries in place at most 3 times inside the same run, then ends FAILED through the gate.
    run_historical(&engine, &ad, &snap);
    assert_eq!(rs.calls.load(Ordering::Acquire), 3);
    let cur = ad.get_task(&task.task_id).unwrap();
    assert_eq!(
        cur.state,
        TaskState::Failed,
        "must end FAILED, never Finished"
    );
    assert!(
        cur.error
            .as_deref()
            .unwrap_or("")
            .contains("bulk write 503"),
        "error text must be preserved: {:?}",
        cur.error
    );
    assert_eq!(ad.stats().total_windows_processed, 0);
    // Restart while the bulk failed: FAILED state was committed through the gate and survives reopen.
    let reopened = reopen_with_docs(engine, &store, &["metrics", RESULT_INDEX]);
    let after = crate::alerting_jobs::job_hooks(&reopened)
        .expect("job hooks")
        .ad()
        .unwrap()
        .get_task(&task.task_id)
        .expect("task survives reopen");
    assert_eq!(after.state, TaskState::Failed);
}

// ---------------------------------------------------------------------------
// Blocker 5: concurrent RT and historical keep separate caches and latest_task_id
// ---------------------------------------------------------------------------
#[test]
fn ad_v2_blocker5_concurrent_rt_and_historical_isolated() {
    let ad = AdEngine::new_in_memory();
    ad.create_detector(make_detector("d-both", "d-both", vec![], 4, None))
        .unwrap();
    let rt_task = ad.start_detector("d-both", None).unwrap();
    let range = DetectionDateRange {
        start_time_ms: 0,
        end_time_ms: 2 * MINUTE_MS,
    };
    let hist_task = ad.start_detector("d-both", Some(range)).unwrap();
    assert_ne!(rt_task.task_id, hist_task.task_id);
    assert!(ad.get_task(&rt_task.task_id).unwrap().is_latest);
    assert!(ad.get_task(&hist_task.task_id).unwrap().is_latest);
    assert_eq!(
        ad.detector_run_stamp("d-both").unwrap().latest_task_id,
        Some(rt_task.task_id.clone())
    );
    // Score historical window; RT cache must stay untouched (0 updates).
    let hsnap = ad.historical_job_snapshots()[0].clone();
    let obs = vec![quorix_plugins::EntityObservation {
        key: "__single_entity__".to_owned(),
        display: None,
        values: vec![10.0, 20.0],
    }];
    let (hmeta, hmodels, _, hskip) = ad
        .prepare_batch_models("d-both", Some(&hist_task.task_id), true, &hsnap.stamp, &[])
        .unwrap();
    let hbatch = ad.score_owned_batch(
        hmeta,
        hmodels,
        None,
        MINUTE_MS,
        2 * MINUTE_MS,
        &[(0, MINUTE_MS, obs)],
        hskip,
        None,
    );
    assert_eq!(hbatch.records.len(), 1);
    assert_eq!(
        hbatch.records[0].task_id.as_deref(),
        Some(hist_task.task_id.as_str())
    );
    assert_eq!(ad.detector_total_updates("d-both").unwrap_or(0), 0);
}

// ---------------------------------------------------------------------------
// Blocker 8: growth refusal drops model; oversized base64 rejected before decode
// ---------------------------------------------------------------------------
#[test]
fn ad_v2_blocker8_growth_refusal_drops_model_and_oversized_b64_skipped() {
    let det = make_detector("d-grow", "d-grow", vec![], 4, None);
    let init = RandomCutForest::estimated_initial_bytes(&det.rcf_config());
    let limit = (init + 32) as u64;
    let brk = Arc::new(CircuitBreakerRegistry::from_limits(BreakerLimits {
        parent: limit,
        request: limit,
        in_flight_requests: limit,
        fielddata: limit,
        knn: limit,
        script: limit,
    }));
    let ad = AdEngine::with_dependencies(brk, None, limit as usize, 4);
    ad.create_detector(det.clone()).unwrap();
    ad.start_detector("d-grow", None).unwrap();
    let snap_g = ad.realtime_job_snapshots()[0].clone();
    let (meta_g, mut models_g, missing_g, skip_g) = ad
        .prepare_batch_models(
            "d-grow",
            None,
            false,
            &snap_g.stamp,
            &["__single_entity__".to_owned()],
        )
        .unwrap();
    let (prep_g, _, _) = ad.prepare_entities_from_checkpoints(
        &meta_g,
        missing_g.into_iter().map(|k| (k, None)).collect(),
        |s| quorix_security::base64_decode(s).map_err(str::to_owned),
    );
    models_g.extend(prep_g);
    let grow_windows: Vec<_> = (0..200u64)
        .map(|i| {
            (
                i * MINUTE_MS,
                (i + 1) * MINUTE_MS,
                vec![quorix_plugins::EntityObservation {
                    key: "__single_entity__".to_owned(),
                    display: None,
                    values: vec![i as f64, (i * 2) as f64],
                }],
            )
        })
        .collect();
    let grow_batch = ad.score_owned_batch(
        meta_g.clone(),
        models_g,
        None,
        200 * MINUTE_MS,
        0,
        &grow_windows,
        skip_g,
        None,
    );
    assert!(
        grow_batch.skipped >= 1 && grow_batch.models.is_empty(),
        "growth beyond breaker must refuse and drop the model"
    );
    assert!(ad.commit_owned_batch(grow_batch, None));
    assert_eq!(
        ad.detector_tracked_bytes("d-grow"),
        Some(0),
        "dropped model must leave exact 0 tracked bytes"
    );

    // Oversized base64 string must never reach decode closure.
    let max_b64 = RandomCutForest::max_checkpoint_base64_len(&det.rcf_config());
    let decode_called = std::sync::atomic::AtomicBool::new(false);
    let (_prep, bad, _) = ad.prepare_entities_from_checkpoints(
        &meta_g,
        vec![(
            "e1".to_owned(),
            Some(LoadedCheckpoint {
                detector_id: meta_g.detector_id.clone(),
                instance_id: meta_g.instance_id.clone(),
                stream_id: meta_g.stream_id.clone(),
                entity_key: "e1".to_owned(),
                model_b64: "A".repeat(max_b64 + 1),
                last_window_end_ms: 100,
                schema_version: CHECKPOINT_SCHEMA_VERSION,
                config_fingerprint: meta_g.config_fingerprint.clone(),
            }),
        )],
        |_| {
            decode_called.store(true, Ordering::Release);
            Err("should not be called".to_owned())
        },
    );
    assert!(!decode_called.load(Ordering::Acquire));
    assert_eq!(bad.len(), 1);
}

// ---------------------------------------------------------------------------
// Blocker 9: observed-only filter, foreign pairs discarded, page budget shortens K
// ---------------------------------------------------------------------------
#[test]
fn ad_v2_blocker9_replay_filters_observed_discards_foreign_pairs_and_shortens_k() {
    let store = new_store();
    let engine = open_engine(
        &store,
        Arc::new(StandaloneCluster::new("node-a".parse().unwrap())),
    );
    engine
        .create_index(
            "metrics",
            br#"{"mappings":{"properties":{
                "@timestamp":{"type":"date"},
                "host":{"type":"keyword"},
                "region":{"type":"keyword"},
                "cpu":{"type":"double"},
                "mem":{"type":"double"}
            }}}"#,
        )
        .unwrap();
    engine.create_index(RESULT_INDEX, br#"{}"#).unwrap();
    let ad = crate::alerting_jobs::job_hooks(&engine)
        .expect("job hooks")
        .ad()
        .unwrap()
        .clone();
    let det = make_detector("d-b9", "d-b9", vec!["host", "region"], 4, None);
    ad.create_detector(det).unwrap();
    ad.start_detector("d-b9", None).unwrap();
    let anchor = ad.get_detector("d-b9").unwrap().enabled_time_ms.unwrap();
    let det = ad.get_detector("d-b9").unwrap();

    // Windows 0..6: real pairs (h0, r0), (h1, r1) plus foreign pairs (h0, r1), (h1, r0),
    // and >1,000 extra entities in window 0.
    for w in 0..7u64 {
        let ts = anchor + w * MINUTE_MS + 1000;
        for (id, h, r, cpu) in [
            ("p0", "h0", "r0", 10.0),
            ("p1", "h1", "r1", 20.0),
            ("f0", "h0", "r1", 999.0),
            ("f1", "h1", "r0", 999.0),
        ] {
            index_metric(
                &engine,
                &format!("w{w}-{id}"),
                json!({"@timestamp": ts, "host": h, "region": r, "cpu": cpu, "mem": 50.0}),
            );
        }
    }
    for e in 0..1020usize {
        index_metric(
            &engine,
            &format!("extra-{e}"),
            json!({"@timestamp": anchor + 1000, "host": format!("x{e}"), "region": "rx", "cpu": 1.0, "mem": 1.0}),
        );
    }
    engine.refresh_index("metrics").unwrap();

    let wanted = vec![
        ("[\"h0\",\"r0\"]".to_owned(), None),
        ("[\"h1\",\"r1\"]".to_owned(), None),
    ];
    let (meta9, _, _, _) = ad
        .prepare_batch_models(
            "d-b9",
            None,
            false,
            &ad.realtime_job_snapshots()[0].stamp,
            &[],
        )
        .unwrap();
    let (mut prep, _, _) = ad.prepare_entities_from_checkpoints(&meta9, wanted, |s| {
        quorix_security::base64_decode(s).map_err(str::to_owned)
    });
    // Tiny budget (page_size=3, max_pages=2 => max 5 buckets without overflow) forces K to shrink
    // past the 4 buckets per window (2 real + 2 foreign pairs under per-field terms) and keep K=1.
    replay_missing_entities(
        &engine,
        &det,
        anchor,
        MINUTE_MS,
        anchor + 7 * MINUTE_MS,
        &mut prep,
        3,
        2,
    )
    .expect("shortened replay succeeds");
    for p in &prep {
        assert_eq!(
            p.last_window_end_ms(),
            Some(anchor + 6 * MINUTE_MS),
            "shortened replay must cover the newest completed window"
        );
    }
}

// ---------------------------------------------------------------------------
// Blocker 10: random and extreme bytes decoder loop
// ---------------------------------------------------------------------------
#[test]
fn ad_v2_blocker10_decoder_random_and_extreme_bytes_never_panic() {
    let det = make_detector("d-fuzz", "d-fuzz", vec![], 4, None);
    let cfg = det.rcf_config();
    let mut forest = RandomCutForest::new(cfg.clone()).unwrap();
    for i in 0..10u64 {
        forest.process(&[i as f64, (i * 3) as f64]);
    }
    let valid = forest.to_checkpoint_bytes();
    let mut cases: Vec<Vec<u8>> = vec![
        Vec::new(),
        vec![0xff; 64],
        vec![0x00; 64],
        valid[..valid.len() / 2].to_vec(),
    ];
    // Extreme shingle_count and observations/baseline_updates mutations.
    let mut bad_shingle = valid.clone();
    if bad_shingle.len() > 24 {
        bad_shingle[20..24].copy_from_slice(&u32::MAX.to_le_bytes());
    }
    cases.push(bad_shingle);
    let mut rng = SplitMix64::new(0xBADB_EEF0_1720_0010);
    for _ in 0..128 {
        let len = rng.next_usize(256);
        let mut buf = Vec::with_capacity(len);
        for _ in 0..len {
            buf.push((rng.next_u64() & 0xff) as u8);
        }
        cases.push(buf);
    }
    for _ in 0..64 {
        let mut mutated = valid.clone();
        let idx = rng.next_usize(mutated.len());
        mutated[idx] ^= (rng.next_u64() & 0xff) as u8;
        cases.push(mutated);
    }
    for raw in cases {
        if let Ok(mut decoded) = RandomCutForest::from_checkpoint_bytes(&raw) {
            for i in 0..1000u64 {
                let _ = decoded.process(&[i as f64 * 0.1, (i % 7) as f64]);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// F5 + SHOULD: _stop flushes dirty checkpoints outside gate; oldest saved first
// ---------------------------------------------------------------------------
#[test]
fn ad_v2_should_stop_flushes_outside_gate_and_oldest_first() {
    let store = new_store();
    let engine = open_engine(
        &store,
        Arc::new(StandaloneCluster::new("node-a".parse().unwrap())),
    );
    create_metrics_index(&engine);
    let ad = crate::alerting_jobs::job_hooks(&engine)
        .expect("job hooks")
        .ad()
        .unwrap()
        .clone();
    ad.create_detector(make_detector("d-sh", "d-sh", vec!["host"], 4, None))
        .unwrap();
    ad.start_detector("d-sh", None).unwrap();
    let missing = ad.missing_persisted_identities();
    engine.plugin_registry().persist_all_plugin_state().unwrap();
    ad.mark_identities_persisted(&missing);
    let score_rt = |w_start: u64, vals: &[(String, f64, f64)]| {
        let snap = ad.realtime_job_snapshots()[0].clone();
        let keys: Vec<String> = vals.iter().map(|(k, _, _)| k.clone()).collect();
        let (meta, mut models, missing, skip) = ad
            .prepare_batch_models("d-sh", None, false, &snap.stamp, &keys)
            .unwrap();
        let (prep, _, _) = ad.prepare_entities_from_checkpoints(
            &meta,
            missing.into_iter().map(|k| (k, None)).collect(),
            |s| quorix_security::base64_decode(s).map_err(str::to_owned),
        );
        models.extend(prep);
        let obs = vals
            .iter()
            .map(|(k, a, b)| quorix_plugins::EntityObservation {
                key: k.clone(),
                display: Some(k.clone()),
                values: vec![*a, *b],
            })
            .collect();
        let batch = ad.score_owned_batch(
            meta,
            models,
            None,
            w_start + MINUTE_MS,
            0,
            &[(w_start, w_start + MINUTE_MS, obs)],
            skip,
            None,
        );
        assert!(ad.commit_owned_batch(batch, None));
    };
    score_rt(0, &[("a".to_owned(), 1.0, 2.0), ("b".to_owned(), 3.0, 4.0)]);
    let first = ad.collect_due_checkpoints(Some("d-sh"), 1, 0, 100, true);
    assert_eq!(first.len(), 1);
    let first_key = first[0].entity_key.clone();
    let outcomes = ad.checkpoint_store().unwrap().save_batch(&first);
    ad.apply_checkpoint_outcomes(&first, &outcomes, 100);
    score_rt(
        MINUTE_MS,
        &[("a".to_owned(), 1.5, 2.5), ("b".to_owned(), 3.5, 4.5)],
    );
    let second = ad.collect_due_checkpoints(Some("d-sh"), 1, 0, 200, true);
    assert_ne!(
        second[0].entity_key, first_key,
        "never/oldest saved entity must be picked first"
    );

    // _stop through registered router flips state under gate, then flushes dirty models best-effort.
    let stop_req = PluginRequest {
        method: "POST".to_owned(),
        path: "/_plugins/_anomaly_detection/detectors/d-sh/_stop".to_owned(),
        query: BTreeMap::new(),
        path_params: BTreeMap::new(),
        headers: BTreeMap::new(),
        body: Vec::new(),
    };
    let rt = tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap();
    let resp = rt
        .block_on(
            engine
                .plugin_registry()
                .dispatch(stop_req, &SecurityContext::unrestricted()),
        )
        .expect("route matched")
        .expect("plugin response");
    assert_eq!(resp.status, 200);
    engine.refresh_index(CHECKPOINT_INDEX).unwrap();
    let (new_inst, new_stream) = ad.detector_identity("d-sh").unwrap();
    let id_a = deterministic_checkpoint_id("d-sh", &new_inst, &new_stream, "a");
    let id_b = deterministic_checkpoint_id("d-sh", &new_inst, &new_stream, "b");
    assert!(
        engine
            .get_doc(CHECKPOINT_INDEX, &id_a, true, false)
            .unwrap()
            .is_some()
            && engine
                .get_doc(CHECKPOINT_INDEX, &id_b, true, false)
                .unwrap()
                .is_some(),
        "_stop must flush dirty checkpoints outside the gate"
    );
}

// ---------------------------------------------------------------------------
// F1–F6 required regression tests
// ---------------------------------------------------------------------------
#[test]
fn ad_v2_rt_write_fails_three_times_then_next_window_succeeds() {
    let store = new_store();
    let engine = open_engine(
        &store,
        Arc::new(StandaloneCluster::new("node-a".parse().unwrap())),
    );
    create_metrics_index(&engine);
    let ad = crate::alerting_jobs::job_hooks(&engine)
        .expect("job hooks")
        .ad()
        .unwrap()
        .clone();
    ad.create_detector(make_detector("d-f2rt", "d-f2rt", vec![], 4, None))
        .unwrap();
    let rt_task = ad.start_detector("d-f2rt", None).unwrap();
    let anchor = ad.get_detector("d-f2rt").unwrap().enabled_time_ms.unwrap();
    for w in 0..2u64 {
        index_metric(
            &engine,
            &format!("w{w}"),
            json!({"@timestamp": anchor + w * MINUTE_MS + 1000, "cpu": 10.0 + w as f64, "mem": 20.0}),
        );
    }
    engine.refresh_index("metrics").unwrap();

    struct FailNTimes {
        remaining: std::sync::atomic::AtomicUsize,
        inner: IndexResultStore,
    }
    impl AdResultStore for FailNTimes {
        fn store(&self, r: &AnomalyResultRecord) {
            self.inner.store(r);
        }
        fn store_batch(&self, records: &[AnomalyResultRecord]) -> Result<(), String> {
            let left = self.remaining.load(Ordering::Acquire);
            if left > 0 {
                self.remaining.fetch_sub(1, Ordering::AcqRel);
                return Err("bulk 503".to_owned());
            }
            self.inner.store_batch(records)
        }
    }
    let rs = Arc::new(FailNTimes {
        remaining: std::sync::atomic::AtomicUsize::new(3),
        inner: IndexResultStore::new(Arc::downgrade(
            &crate::alerting_jobs::job_hooks(&engine).expect("job hooks"),
        )),
    });
    ad.set_result_store(rs.clone());
    let snap0 = ad.realtime_job_snapshots()[0].clone();
    assert!(!run_realtime(&engine, &ad, &snap0, anchor + MINUTE_MS));
    assert_eq!(rs.remaining.load(Ordering::Acquire), 0);
    let t_after = ad.get_task(&rt_task.task_id).unwrap();
    assert!(t_after.error.as_deref().unwrap_or("").contains("bulk 503"));
    assert_eq!(t_after.results_written, 0);
    // Checkpoint must not be ahead of the unacknowledged failed window.
    assert!(
        ad.collect_due_checkpoints(Some("d-f2rt"), 25, 0, anchor + MINUTE_MS, true)
            .is_empty(),
        "dirty flag must stay false after failed result write"
    );
    // Next window succeeds cleanly and clears error.
    let snap1 = ad.realtime_job_snapshots()[0].clone();
    assert!(run_realtime(&engine, &ad, &snap1, anchor + 2 * MINUTE_MS));
    assert_eq!(ad.get_task(&rt_task.task_id).unwrap().results_written, 1);
    assert!(ad.get_task(&rt_task.task_id).unwrap().error.is_none());
}

#[test]
fn ad_v2_stop_and_change_between_score_and_commit_and_delete_clears_memory() {
    let ad = AdEngine::new_in_memory();
    ad.create_detector(make_detector("d-f1", "d-f1", vec!["host"], 4, None))
        .unwrap();
    ad.start_detector("d-f1", None).unwrap();
    let snap = ad.realtime_job_snapshots()[0].clone();
    let (meta, mut models, missing, skipped) = ad
        .prepare_batch_models("d-f1", None, false, &snap.stamp, &["[\"h1\"]".to_owned()])
        .unwrap();
    let (prep, _, _) = ad.prepare_entities_from_checkpoints(
        &meta,
        missing.into_iter().map(|k| (k, None)).collect(),
        |s| quorix_security::base64_decode(s).map_err(str::to_owned),
    );
    models.extend(prep);
    let batch = ad.score_owned_batch(
        meta,
        models,
        None,
        MINUTE_MS,
        0,
        &[(
            0,
            MINUTE_MS,
            vec![quorix_plugins::EntityObservation {
                key: "[\"h1\"]".to_owned(),
                display: Some("h1".to_owned()),
                values: vec![10.0, 20.0],
            }],
        )],
        skipped,
        None,
    );
    // Stop and update detector between scoring and commit.
    ad.stop_detector("d-f1").unwrap();
    let mut updated = ad.get_detector("d-f1").unwrap();
    updated.features[0].feature_name = "cpu_renamed".to_owned();
    ad.update_detector("d-f1", updated).unwrap();
    // Written result document keeps immutable feature name captured before update.
    let doc = ad.result_document(&batch.records[0]).to_json_string();
    assert!(doc.contains("\"cpu\""), "got: {doc}");
    assert!(!doc.contains("cpu_renamed"), "got: {doc}");
    // Commit rejects stale batch.
    assert!(!ad.commit_owned_batch(batch, None));

    // Delete during historical run leaves no task or cache state in memory.
    let range = DetectionDateRange {
        start_time_ms: 0,
        end_time_ms: 5 * MINUTE_MS,
    };
    let htask = ad.start_detector("d-f1", Some(range)).unwrap();
    let hsnap = ad.historical_job_snapshots()[0].clone();
    let (hmeta, hmodels, _, hskip) = ad
        .prepare_batch_models("d-f1", Some(&htask.task_id), true, &hsnap.stamp, &[])
        .unwrap();
    let hbatch = ad.score_owned_batch(
        hmeta,
        hmodels,
        None,
        MINUTE_MS,
        5 * MINUTE_MS,
        &[],
        hskip,
        None,
    );
    ad.delete_detector("d-f1").unwrap();
    assert!(ad.get_task(&htask.task_id).is_none());
    assert!(ad.historical_job_snapshots().is_empty());
    assert!(!ad.commit_owned_batch(hbatch, None));
}

#[test]
fn ad_v2_unreadable_checkpoint_triggers_replay_instead_of_stopping() {
    let store = new_store();
    let engine = open_engine(
        &store,
        Arc::new(StandaloneCluster::new("node-a".parse().unwrap())),
    );
    create_metrics_index(&engine);
    let ad = crate::alerting_jobs::job_hooks(&engine)
        .expect("job hooks")
        .ad()
        .unwrap()
        .clone();
    ad.create_detector(make_detector("d-f3", "d-f3", vec!["host"], 4, None))
        .unwrap();
    ad.start_detector("d-f3", None).unwrap();
    let anchor = ad.get_detector("d-f3").unwrap().enabled_time_ms.unwrap();
    for w in 0..4u64 {
        index_metric(
            &engine,
            &format!("f3-{w}"),
            json!({"@timestamp": anchor + w * MINUTE_MS + 1000, "host": "h1", "cpu": 10.0 + w as f64, "mem": 20.0}),
        );
    }
    engine.refresh_index("metrics").unwrap();
    let faulty = Arc::new(FaultyCpStore {
        inner: IndexCheckpointStore::new(Arc::downgrade(
            &crate::alerting_jobs::job_hooks(&engine).expect("job hooks"),
        )),
        fail_mget: AtomicBool::new(true),
        fail_save: AtomicBool::new(false),
        conflict_save: AtomicBool::new(false),
    });
    ad.set_checkpoint_store(faulty);
    let snap = ad.realtime_job_snapshots()[0].clone();
    assert!(
        run_realtime(&engine, &ad, &snap, anchor + 4 * MINUTE_MS),
        "failed _mget must fall back to replay and finish the window"
    );
    assert!(ad.detector_total_updates("d-f3").unwrap_or(0) >= 4);
}

#[test]
fn ad_v2_refused_entity_in_replay_dropped_immediately() {
    let store = new_store();
    let engine = open_engine(
        &store,
        Arc::new(StandaloneCluster::new("node-a".parse().unwrap())),
    );
    create_metrics_index(&engine);
    let ad = crate::alerting_jobs::job_hooks(&engine)
        .expect("job hooks")
        .ad()
        .unwrap()
        .clone();
    ad.create_detector(make_detector("d-f4", "d-f4", vec!["host"], 4, None))
        .unwrap();
    ad.start_detector("d-f4", None).unwrap();
    let det = ad.get_detector("d-f4").unwrap();
    let anchor = det.enabled_time_ms.unwrap();
    for w in 0..5u64 {
        for (h, cpu) in [("a", 10.0 + w as f64), ("b", 20.0 + w as f64)] {
            index_metric(
                &engine,
                &format!("f4-{w}-{h}"),
                json!({"@timestamp": anchor + w * MINUTE_MS + 1000, "host": h, "cpu": cpu, "mem": 30.0}),
            );
        }
    }
    engine.refresh_index("metrics").unwrap();
    let (meta, _, _, _) = ad
        .prepare_batch_models(
            "d-f4",
            None,
            false,
            &ad.realtime_job_snapshots()[0].stamp,
            &[],
        )
        .unwrap();
    let (_prep, _, _) = ad.prepare_entities_from_checkpoints(
        &meta,
        vec![("[\"a\"]".to_owned(), None), ("[\"b\"]".to_owned(), None)],
        |s| quorix_security::base64_decode(s).map_err(str::to_owned),
    );
    // Also verify a real breaker refusal during replay drops only the refused entity.
    let init_bytes = RandomCutForest::estimated_initial_bytes(&det.rcf_config()) as u64;
    let tight_limit = init_bytes * 2 + 16;
    let tiny = Arc::new(CircuitBreakerRegistry::from_limits(BreakerLimits {
        parent: tight_limit,
        request: tight_limit,
        in_flight_requests: tight_limit,
        fielddata: tight_limit,
        knn: tight_limit,
        script: tight_limit,
    }));
    let tight_ad = AdEngine::with_dependencies(tiny, None, tight_limit as usize, 4);
    tight_ad.create_detector(det.clone()).unwrap();
    tight_ad.start_detector("d-f4", None).unwrap();
    let (tmeta, _, _, _) = tight_ad
        .prepare_batch_models(
            "d-f4",
            None,
            false,
            &tight_ad.realtime_job_snapshots()[0].stamp,
            &[],
        )
        .unwrap();
    let (mut tprep, _, _) = tight_ad.prepare_entities_from_checkpoints(
        &tmeta,
        vec![("[\"a\"]".to_owned(), None), ("[\"b\"]".to_owned(), None)],
        |s| quorix_security::base64_decode(s).map_err(str::to_owned),
    );
    assert_eq!(tprep.len(), 2);
    let (trefused, _) = replay_missing_entities(
        &engine,
        &det,
        anchor,
        MINUTE_MS,
        anchor + 5 * MINUTE_MS,
        &mut tprep,
        2000,
        64,
    )
    .expect("replay continues when an entity is refused");
    assert!(
        trefused >= 1,
        "at least one entity must be refused and dropped during replay"
    );
    assert_eq!(tprep.len() + trefused, 2);
}

// ---------------------------------------------------------------------------
// Review 4 regressions (points 1, 2, 3, 5, 6, 7)
// ---------------------------------------------------------------------------
#[test]
fn ad_v2_review4_historical_refusal_warning_and_rt_isolation() {
    // Point 1: refused entity in a historical batch is never re-allocated on later windows.
    let det = make_detector("d-r4-ref", "d-r4-ref", vec!["host"], 4, None);
    let init = RandomCutForest::estimated_initial_bytes(&det.rcf_config()) as u64;
    let brk = Arc::new(CircuitBreakerRegistry::from_limits(BreakerLimits {
        parent: init + 16,
        request: init + 16,
        in_flight_requests: init + 16,
        fielddata: init + 16,
        knn: init + 16,
        script: init + 16,
    }));
    let tight = AdEngine::with_dependencies(brk, None, (init + 16) as usize, 4);
    tight.create_detector(det).unwrap();
    let range = DetectionDateRange {
        start_time_ms: 0,
        end_time_ms: 3 * MINUTE_MS,
    };
    let htask = tight.start_detector("d-r4-ref", Some(range)).unwrap();
    let hsnap = tight.historical_job_snapshots()[0].clone();
    let (hmeta, hmodels, _, hskip) = tight
        .prepare_batch_models("d-r4-ref", Some(&htask.task_id), true, &hsnap.stamp, &[])
        .unwrap();
    let windows: Vec<_> = (0..3u64)
        .map(|w| {
            (
                w * MINUTE_MS,
                (w + 1) * MINUTE_MS,
                vec![
                    quorix_plugins::EntityObservation {
                        key: "[\"a\"]".to_owned(),
                        display: Some("a".to_owned()),
                        values: vec![10.0 + w as f64, 20.0],
                    },
                    quorix_plugins::EntityObservation {
                        key: "[\"b\"]".to_owned(),
                        display: Some("b".to_owned()),
                        values: vec![30.0 + w as f64, 40.0],
                    },
                ],
            )
        })
        .collect();
    let hbatch = tight.score_owned_batch(
        hmeta,
        hmodels,
        None,
        3 * MINUTE_MS,
        3 * MINUTE_MS,
        &windows,
        hskip,
        None,
    );
    assert!(
        hbatch
            .records
            .iter()
            .all(|r| r.entity_key.as_deref() != Some("[\"b\"]")),
        "refused entity b must never be re-allocated and scored on later windows"
    );

    // Points 2 & 3: RT commits between historical prepare & commit do not invalidate historical;
    // first historical warning stays even after a clean batch finishes the task.
    let ad = AdEngine::new_in_memory();
    ad.create_detector(make_detector("d-r4-iso", "d-r4-iso", vec![], 4, None))
        .unwrap();
    ad.start_detector("d-r4-iso", None).unwrap();
    let range2 = DetectionDateRange {
        start_time_ms: 0,
        end_time_ms: 2 * MINUTE_MS,
    };
    let ht = ad.start_detector("d-r4-iso", Some(range2)).unwrap();
    let hs = ad.historical_job_snapshots()[0].clone();
    let (hm1, hmod1, _, hsk1) = ad
        .prepare_batch_models("d-r4-iso", Some(&ht.task_id), true, &hs.stamp, &[])
        .unwrap();
    // Commit an RT window in between.
    let rts = ad.realtime_job_snapshots()[0].clone();
    let (rm, mut rmod, rmiss, rsk) = ad
        .prepare_batch_models(
            "d-r4-iso",
            None,
            false,
            &rts.stamp,
            &["__single_entity__".to_owned()],
        )
        .unwrap();
    let (rprep, _, _) = ad.prepare_entities_from_checkpoints(
        &rm,
        rmiss.into_iter().map(|k| (k, None)).collect(),
        |s| quorix_security::base64_decode(s).map_err(str::to_owned),
    );
    rmod.extend(rprep);
    let rbatch = ad.score_owned_batch(
        rm,
        rmod,
        None,
        MINUTE_MS,
        0,
        &[(
            0,
            MINUTE_MS,
            vec![quorix_plugins::EntityObservation {
                key: "__single_entity__".to_owned(),
                display: None,
                values: vec![1.0, 2.0],
            }],
        )],
        rsk,
        None,
    );
    assert!(ad.commit_owned_batch(rbatch, None));

    // Historical batch 1 with a partial warning still commits despite RT cursor advancing.
    let hb1 = ad.score_owned_batch(
        hm1,
        hmod1,
        None,
        MINUTE_MS,
        2 * MINUTE_MS,
        &[],
        hsk1,
        Some("partial shard failure".to_owned()),
    );
    assert!(
        ad.commit_owned_batch(hb1, None),
        "RT commit must not invalidate historical batch"
    );
    // Clean historical batch 2 finishes task and preserves the first warning.
    let hs2 = ad.historical_job_snapshots()[0].clone();
    let (hm2, hmod2, _, hsk2) = ad
        .prepare_batch_models("d-r4-iso", Some(&ht.task_id), true, &hs2.stamp, &[])
        .unwrap();
    let hb2 = ad.score_owned_batch(
        hm2,
        hmod2,
        Some(MINUTE_MS),
        2 * MINUTE_MS,
        2 * MINUTE_MS,
        &[],
        hsk2,
        None,
    );
    assert!(ad.commit_owned_batch(hb2, None));
    let done = ad.get_task(&ht.task_id).unwrap();
    assert_eq!(done.state, TaskState::Finished);
    assert_eq!(done.error.as_deref(), Some("partial shard failure"));
}

#[test]
fn ad_v2_review4_checkpoint_external_gte_long_ttl_and_shared_eviction() {
    let store = new_store();
    let engine = open_engine(
        &store,
        Arc::new(StandaloneCluster::new("node-a".parse().unwrap())),
    );
    create_metrics_index(&engine);
    let ad = crate::alerting_jobs::job_hooks(&engine)
        .expect("job hooks")
        .ad()
        .unwrap()
        .clone();
    let mut long_det = make_detector("d-r4-long", "d-r4-long", vec![], 4, None);
    long_det.detection_interval_minutes = 8 * 24 * 60; // 8 days
    ad.create_detector(long_det).unwrap();
    ad.start_detector("d-r4-long", None).unwrap();
    let (inst, stream) = ad.detector_identity("d-r4-long").unwrap();
    let doc_id = deterministic_checkpoint_id("d-r4-long", &inst, &stream, "e1");
    let cp_store = ad.checkpoint_store().unwrap();

    // Point 5: strict external keeps the first model for equal or older last_window_end_ms without error.
    let mk_item = |end_ms: u64, updated_ms: u64| CheckpointWriteItem {
        doc_id: doc_id.clone(),
        detector_id: "d-r4-long".to_owned(),
        instance_id: inst.clone(),
        stream_id: stream.clone(),
        entity_key: "e1".to_owned(),
        config_fingerprint: "fp".to_owned(),
        last_window_end_ms: end_ms,
        updated_time_ms: updated_ms,
        model_bytes: vec![1, 2, 3],
    };
    let now = 100 * DAY_MS;
    let out_new = cp_store.save_batch(&[mk_item(now, now - 10 * DAY_MS)]);
    assert!(matches!(out_new[0], CheckpointSaveOutcome::Saved));
    let out_eq = cp_store.save_batch(&[mk_item(now, now)]);
    assert!(matches!(out_eq[0], CheckpointSaveOutcome::Saved));
    let out_old = cp_store.save_batch(&[mk_item(now - MINUTE_MS, now)]);
    assert!(matches!(out_old[0], CheckpointSaveOutcome::Saved));
    engine.refresh_index(CHECKPOINT_INDEX).unwrap();
    let stored = engine
        .get_doc(CHECKPOINT_INDEX, &doc_id, true, false)
        .unwrap()
        .expect("checkpoint doc");
    let val: Value = serde_json::from_slice(&stored.source).unwrap();
    assert_eq!(
        val["last_window_end_ms"].as_u64(),
        Some(now),
        "older late flush must not overwrite newer last_window_end_ms"
    );
    assert_eq!(
        val["updated_time_ms"].as_u64(),
        Some(now - 10 * DAY_MS),
        "equal window end must keep the first stored model"
    );

    // Point 6: retention is max(7d, 3 * slowest interval) = 24d, so a 10-day-old doc survives.
    cleanup_old_checkpoints(&engine, now);
    engine.refresh_index(CHECKPOINT_INDEX).unwrap();
    assert!(
        engine
            .get_doc(CHECKPOINT_INDEX, &doc_id, true, false)
            .unwrap()
            .is_some(),
        "8-day-interval detector checkpoint must survive 10 days (TTL >= 3 * interval)"
    );

    // Point 7: shared memory bound evicts the older RT entry when a newer historical entry arrives.
    let brk = Arc::new(CircuitBreakerRegistry::from_limits(BreakerLimits {
        parent: 64 * 1024 * 1024,
        request: 64 * 1024 * 1024,
        in_flight_requests: 64 * 1024 * 1024,
        fielddata: 64 * 1024 * 1024,
        knn: 64 * 1024 * 1024,
        script: 64 * 1024 * 1024,
    }));
    let small = AdEngine::with_dependencies(brk, None, 64 * 1024 * 1024, 1);
    small
        .create_detector(make_detector("d-ev", "d-ev", vec!["host"], 4, None))
        .unwrap();
    small.start_detector("d-ev", None).unwrap();
    let rs = small.realtime_job_snapshots()[0].clone();
    let (rm, mut rmod, rmiss, rsk) = small
        .prepare_batch_models("d-ev", None, false, &rs.stamp, &["[\"rt\"]".to_owned()])
        .unwrap();
    let (rprep, _, _) = small.prepare_entities_from_checkpoints(
        &rm,
        rmiss.into_iter().map(|k| (k, None)).collect(),
        |s| quorix_security::base64_decode(s).map_err(str::to_owned),
    );
    rmod.extend(rprep);
    let rb = small.score_owned_batch(rm, rmod, None, MINUTE_MS, 0, &[], rsk, None);
    assert!(small.commit_owned_batch(rb, None));
    assert_eq!(small.detector_total_updates("d-ev").unwrap_or(0), 0);
    let ht = small
        .start_detector(
            "d-ev",
            Some(DetectionDateRange {
                start_time_ms: 0,
                end_time_ms: 2 * MINUTE_MS,
            }),
        )
        .unwrap();
    let hs = small.historical_job_snapshots()[0].clone();
    let (hm, hmod, _, hsk) = small
        .prepare_batch_models("d-ev", Some(&ht.task_id), true, &hs.stamp, &[])
        .unwrap();
    let hb = small.score_owned_batch(
        hm,
        hmod,
        None,
        MINUTE_MS,
        2 * MINUTE_MS,
        &[(
            0,
            MINUTE_MS,
            vec![quorix_plugins::EntityObservation {
                key: "[\"h\"]".to_owned(),
                display: Some("h".to_owned()),
                values: vec![1.0, 2.0],
            }],
        )],
        hsk,
        None,
    );
    assert!(small.commit_owned_batch(hb, None));
    // With max_hot_entities = 1, older RT entry must be evicted so newer historical entry survives.
    let rs2 = small.realtime_job_snapshots()[0].clone();
    let (_, hot_after, missing_after, _) = small
        .prepare_batch_models("d-ev", None, false, &rs2.stamp, &["[\"rt\"]".to_owned()])
        .unwrap();
    assert!(hot_after.is_empty() && missing_after == vec!["[\"rt\"]".to_owned()]);
}
