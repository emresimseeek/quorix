//! Integration tests for pure-Rust Streaming Random Cut Forest (RCF) Anomaly Detection,
//! bounded multi-entity memory/checkpointing, and all 30 OpenSearch 3.10.1 REST endpoints.

#![cfg(feature = "plugin-ad")]
#![deny(unsafe_code)]

use std::collections::BTreeMap;
use std::future::Future;
use std::sync::Arc;
use std::task::{Context, Poll, Waker};

use quorix_common::{Principal, SecurityContext};
use quorix_plugins::ad::parse_json;
use quorix_plugins::{
    AD_API_OPERATIONS, AdEngine, AdPluginRouter, DEFAULT_MULTI_ENTITY_MEMORY_CAP_BYTES,
    DetectionDateRange, OFFICIAL_PLUGIN_COUNT, PluginRegistry, PluginRequest, PluginResponse,
    RandomCutForest, RcfConfig, TaskState,
};

fn block_on<F: Future>(future: F) -> F::Output {
    let waker = Waker::noop();
    let mut cx = Context::from_waker(waker);
    let mut fut = std::pin::pin!(future);
    loop {
        match fut.as_mut().poll(&mut cx) {
            Poll::Ready(val) => return val,
            Poll::Pending => std::thread::yield_now(),
        }
    }
}

fn sec_with_role(username: &str, role: &str) -> SecurityContext {
    let mut principal = Principal::new(username);
    principal.roles.push(role.to_owned());
    let mut sec = SecurityContext::unrestricted();
    sec.principal = principal;
    sec
}

fn admin_sec() -> SecurityContext {
    sec_with_role("ad-admin", "anomaly_full_access")
}

fn unauth_sec() -> SecurityContext {
    sec_with_role("no-role-user", "unrelated_role")
}

fn reader_sec() -> SecurityContext {
    sec_with_role("ad-reader", "anomaly_read_access")
}

fn sample_detector_body(name: &str, multi_entity: bool) -> Vec<u8> {
    let cat = if multi_entity {
        r#","category_field":["host"]"#
    } else {
        ""
    };
    format!(
        r#"{{
            "name": "{name}",
            "description": "Integration test detector",
            "time_field": "@timestamp",
            "indices": ["metrics-*"],
            "feature_attributes": [
                {{"feature_id": "f1", "feature_name": "cpu_pct", "feature_enabled": true, "field": "cpu_pct"}}
            ],
            "detection_interval": {{"period": {{"interval": 1, "unit": "Minutes"}}}},
            "window_delay": {{"period": {{"interval": 1, "unit": "Minutes"}}}},
            "shingle_size": 8{cat}
        }}"#
    )
    .into_bytes()
}

fn make_req(method: &str, path: &str, body: Vec<u8>) -> PluginRequest {
    PluginRequest {
        method: method.to_owned(),
        path: path.to_owned(),
        query: BTreeMap::new(),
        headers: BTreeMap::new(),
        body,
        path_params: BTreeMap::new(),
    }
}

fn instantiate_path(pattern: &str, detector_id: &str, task_id: &str) -> String {
    pattern
        .replace("{detector_id}", detector_id)
        .replace("{task_id}", task_id)
        .replace("{validation_type}", "model")
        .replace("{suggest_type}", "parameters")
        .replace("{types}", "state,models")
        .replace("{result_index}", ".opendistro-anomaly-results")
        .replace("{stat}", "ad_detector_count")
        .replace("{node_id}", "node-1")
}

#[test]
fn all_ad_api_operations_dispatch_without_501() {
    assert!(
        AD_API_OPERATIONS.len() >= 28,
        "expected >= 28 AD operations, got {}",
        AD_API_OPERATIONS.len()
    );

    let registry = PluginRegistry::with_compiled_plugins();
    if cfg!(feature = "all-plugins") {
        assert_eq!(registry.plugin_count(), OFFICIAL_PLUGIN_COUNT);
    }

    let sec = admin_sec();
    // Pre-create one detector and one task so path-parameterized GET/POST/PUT/DELETE routes
    // exercise real handlers cleanly.
    let created = block_on(registry.dispatch(
        make_req(
            "POST",
            "/_plugins/_anomaly_detection/detectors",
            sample_detector_body("route-check-det", false),
        ),
        &sec,
    ))
    .expect("create route matched")
    .expect("create ok");
    assert_eq!(created.status, 201);
    let created_json = parse_json(std::str::from_utf8(&created.body).unwrap()).unwrap();
    let detector_id = created_json.get_str("_id").unwrap().to_owned();

    let started = block_on(registry.dispatch(
        make_req(
            "POST",
            &format!("/_plugins/_anomaly_detection/detectors/{detector_id}/_start"),
            Vec::new(),
        ),
        &sec,
    ))
    .expect("start route matched")
    .expect("start ok");
    assert_eq!(started.status, 200);
    let started_json = parse_json(std::str::from_utf8(&started.body).unwrap()).unwrap();
    let task_id = started_json.get_str("task_id").unwrap().to_owned();

    // Verify every operation in AD_API_OPERATIONS dispatches without returning 501.
    for &(method, pattern) in AD_API_OPERATIONS {
        // Avoid deleting our fixture detector/task until last; test those with dedicated calls.
        let path = if method == "DELETE" && pattern.ends_with("/{detector_id}") {
            instantiate_path(pattern, "missing-det", &task_id)
        } else if method == "DELETE" && pattern.ends_with("/{task_id}") {
            instantiate_path(pattern, &detector_id, "missing-task")
        } else {
            instantiate_path(pattern, &detector_id, &task_id)
        };
        let body = match (method, pattern) {
            ("POST", "/_plugins/_anomaly_detection/detectors") => {
                sample_detector_body("route-extra-det", false)
            }
            ("PUT", _)
            | ("POST", "/_plugins/_anomaly_detection/detectors/_validate")
            | ("POST", "/_plugins/_anomaly_detection/detectors/_validate/{validation_type}")
            | ("POST", "/_plugins/_anomaly_detection/detectors/_preview") => {
                sample_detector_body("route-check-det", false)
            }
            _ => Vec::new(),
        };
        let resp: PluginResponse = block_on(registry.dispatch(make_req(method, &path, body), &sec))
            .unwrap_or_else(|| panic!("route ({method}, {pattern}) failed to match"))
            .unwrap_or_else(|e| panic!("route ({method}, {pattern}) errored: {e}"));
        assert_ne!(
            resp.status, 501,
            "route ({method}, {pattern}) returned 501 Not Implemented"
        );
    }
}

#[test]
fn security_context_enforces_403_for_unauthorized_and_allows_reader_on_reads() {
    let router = AdPluginRouter::default();
    let registry = PluginRegistry::new();
    registry.register(Arc::new(router));

    let denied = block_on(registry.dispatch(
        make_req("GET", "/_plugins/_anomaly_detection/stats", Vec::new()),
        &unauth_sec(),
    ))
    .unwrap()
    .unwrap();
    assert_eq!(denied.status, 403);

    let read_ok = block_on(registry.dispatch(
        make_req("GET", "/_plugins/_anomaly_detection/stats", Vec::new()),
        &reader_sec(),
    ))
    .unwrap()
    .unwrap();
    assert_eq!(read_ok.status, 200);

    let write_denied = block_on(registry.dispatch(
        make_req(
            "POST",
            "/_plugins/_anomaly_detection/detectors",
            sample_detector_body("reader-blocked", false),
        ),
        &reader_sec(),
    ))
    .unwrap()
    .unwrap();
    assert_eq!(write_denied.status, 403);
}

#[test]
fn rcf_finds_spikes_with_few_false_alarms() {
    let mut spike_forest = RandomCutForest::new(RcfConfig::single_entity(1)).unwrap();
    let mut normal_eval = 0usize;
    let mut normal_fp = 0usize;
    let mut spike_hits = 0usize;
    let mut spike_total = 0usize;

    for i in 0..420 {
        let noise = ((i as f64 * 1.37).sin() * 0.4) + ((i as f64 * 2.91).cos() * 0.3);
        let is_spike = i == 180 || i == 260 || i == 340;
        let val = if is_spike { 55.0 } else { 10.0 + noise };
        let res = spike_forest.process(&[val]);
        if i >= 60 {
            let in_shingle_echo = [180usize, 260, 340].iter().any(|&s| i > s && i < s + 8);
            if is_spike {
                spike_total += 1;
                if res.is_anomaly && res.anomaly_grade > 0.0 && res.confidence >= 0.9 {
                    spike_hits += 1;
                }
            } else if !in_shingle_echo {
                normal_eval += 1;
                if res.is_anomaly {
                    normal_fp += 1;
                }
            }
        }
    }
    let spike_fpr = normal_fp as f64 / normal_eval as f64;
    eprintln!(
        "RCF spike test: hits={spike_hits}/{spike_total}, fpr={:.2}% ({normal_fp}/{normal_eval})",
        spike_fpr * 100.0
    );
    assert_eq!(
        spike_hits, spike_total,
        "expected all injected spikes detected"
    );
    assert!(
        spike_fpr < 0.05,
        "expected false-positive rate < 5%, got {:.2}%",
        spike_fpr * 100.0
    );
}

#[test]
fn rcf_finds_level_shifts() {
    let mut shift_forest = RandomCutForest::new(RcfConfig::single_entity(1)).unwrap();
    let mut shift_detected = false;
    for i in 0..220 {
        let noise = (i as f64 * 0.83).sin() * 0.3;
        let val = if i < 140 { 20.0 + noise } else { 42.0 + noise };
        let res = shift_forest.process(&[val]);
        if (140..155).contains(&i) && res.is_anomaly {
            shift_detected = true;
        }
    }
    assert!(shift_detected, "expected level shift to be detected");
}

#[test]
fn rcf_finds_anomalies_in_seasonal_data_with_few_false_alarms() {
    let mut seasonal_forest = RandomCutForest::new(RcfConfig::single_entity(1)).unwrap();
    let period = 16.0;
    let mut seasonal_detected = false;
    let mut seasonal_fp = 0usize;
    let mut seasonal_normal = 0usize;
    for i in 0..320 {
        let base = 50.0 + 10.0 * (2.0 * std::f64::consts::PI * (i as f64) / period).sin();
        let is_anom = i == 220 || i == 221;
        let val = if is_anom { base + 25.0 } else { base };
        let res = seasonal_forest.process(&[val]);
        if i >= 80 {
            if is_anom {
                if res.is_anomaly {
                    seasonal_detected = true;
                }
            } else if !(220..=225).contains(&i) {
                seasonal_normal += 1;
                if res.is_anomaly {
                    seasonal_fp += 1;
                }
            }
        }
    }
    let seasonal_fpr = seasonal_fp as f64 / seasonal_normal as f64;
    eprintln!(
        "RCF seasonal test: detected={seasonal_detected}, fpr={:.2}% ({seasonal_fp}/{seasonal_normal})",
        seasonal_fpr * 100.0
    );
    assert!(
        seasonal_detected,
        "expected seasonal sine-wave anomaly to be detected"
    );
    assert!(
        seasonal_fpr < 0.05,
        "expected seasonal FPR < 5%, got {:.2}%",
        seasonal_fpr * 100.0
    );
}

#[test]
fn many_entities_stay_under_their_memory_share_and_checkpoint_restores_continuity() {
    let engine = AdEngine::new_in_memory();
    let det_json =
        parse_json(std::str::from_utf8(&sample_detector_body("hc-many", true)).unwrap()).unwrap();
    let mut det = quorix_plugins::parse_detector_json(&det_json, None).unwrap();
    det.shingle_size = 4;
    let created = engine.create_detector(det).unwrap();
    let _task = engine.start_detector(&created.detector_id, None).unwrap();

    // Feed 1,000 distinct entities through the unified prepare -> score -> commit pipeline.
    let stamp = engine.detector_run_stamp(&created.detector_id).unwrap();
    let entity_keys: Vec<String> = (0..1_000usize).map(|i| format!("host-{i:05}")).collect();
    let (meta, mut models, missing, skipped) = engine
        .prepare_batch_models(&created.detector_id, None, false, &stamp, &entity_keys)
        .unwrap();
    let (prep, _, _) = engine.prepare_entities_from_checkpoints(
        &meta,
        missing.into_iter().map(|k| (k, None)).collect(),
        |_| Err("unused".to_owned()),
    );
    models.extend(prep);
    let windows: Vec<_> = (0..6u64)
        .map(|step| {
            let obs = (0..1_000usize)
                .map(|entity_idx| {
                    let base = 10.0 + (entity_idx % 5) as f64;
                    quorix_plugins::EntityObservation {
                        key: entity_keys[entity_idx].clone(),
                        display: Some(entity_keys[entity_idx].clone()),
                        values: vec![base + (step as f64 * 0.05)],
                    }
                })
                .collect();
            (step * 60_000, (step + 1) * 60_000, obs)
        })
        .collect();
    let batch =
        engine.score_owned_batch(meta, models, None, 6 * 60_000, 0, &windows, skipped, None);
    assert!(engine.commit_owned_batch(batch, None));

    let tracked = engine
        .detector_tracked_bytes(&created.detector_id)
        .expect("detector tracked bytes present");
    eprintln!(
        "multi-entity tracked memory: {} bytes ({:.2} MiB)",
        tracked,
        tracked as f64 / (1024.0 * 1024.0)
    );
    assert!(
        tracked < DEFAULT_MULTI_ENTITY_MEMORY_CAP_BYTES / 10,
        "1,000 entities exceeded a tenth of the cap: {tracked} bytes"
    );

    // Checkpoint a single-entity forest and verify continuity across simulated restart.
    let mut live = RandomCutForest::new(RcfConfig::single_entity(1)).unwrap();
    for i in 0..120 {
        let noise = (i as f64 * 0.91).sin() * 0.25;
        let _ = live.process(&[15.0 + noise]);
    }
    let cp_bytes = live.to_checkpoint_bytes();
    let mut restored = RandomCutForest::from_checkpoint_bytes(&cp_bytes).unwrap();
    assert_eq!(restored.observations(), live.observations());

    let live_spike = live.process(&[65.0]);
    let restored_spike = restored.process(&[65.0]);
    assert!(restored_spike.is_anomaly);
    assert!(
        (live_spike.anomaly_score - restored_spike.anomaly_score).abs() < 1e-6,
        "checkpoint continuity mismatch: live={} restored={}",
        live_spike.anomaly_score,
        restored_spike.anomaly_score
    );

    // Corrupted checksum must fail closed.
    let mut bad = cp_bytes.clone();
    bad[0] ^= 0xFF;
    assert!(RandomCutForest::from_checkpoint_bytes(&bad).is_err());
}

#[test]
fn rest_lifecycle_and_historical_batch_task_run() {
    let engine = Arc::new(AdEngine::new_in_memory());
    let router = Arc::new(AdPluginRouter::new(Arc::clone(&engine)));
    let registry = PluginRegistry::new();
    registry.register(router);
    let sec = admin_sec();

    // 1. Validate
    let val_resp = block_on(registry.dispatch(
        make_req(
            "POST",
            "/_plugins/_anomaly_detection/detectors/_validate",
            sample_detector_body("lifecycle-det", false),
        ),
        &sec,
    ))
    .unwrap()
    .unwrap();
    assert_eq!(val_resp.status, 200);
    let val_json = parse_json(std::str::from_utf8(&val_resp.body).unwrap()).unwrap();
    assert_eq!(val_json.get("valid").and_then(|v| v.as_bool()), Some(true));

    // 2. Create
    let create_resp = block_on(registry.dispatch(
        make_req(
            "POST",
            "/_plugins/_anomaly_detection/detectors",
            sample_detector_body("lifecycle-det", false),
        ),
        &sec,
    ))
    .unwrap()
    .unwrap();
    assert_eq!(create_resp.status, 201);
    let created = parse_json(std::str::from_utf8(&create_resp.body).unwrap()).unwrap();
    let id = created.get_str("_id").unwrap().to_owned();

    // 3. Preview
    let prev_resp = block_on(registry.dispatch(
        make_req(
            "POST",
            &format!("/_plugins/_anomaly_detection/detectors/{id}/_preview"),
            Vec::new(),
        ),
        &sec,
    ))
    .unwrap()
    .unwrap();
    assert_eq!(prev_resp.status, 200);

    // 4. Start
    let start_resp = block_on(registry.dispatch(
        make_req(
            "POST",
            &format!("/_plugins/_anomaly_detection/detectors/{id}/_start"),
            Vec::new(),
        ),
        &sec,
    ))
    .unwrap()
    .unwrap();
    assert_eq!(start_resp.status, 200);

    // 5. Score windows with an obvious spike through the unified pipeline
    let rt_stamp = engine.detector_run_stamp(&id).unwrap();
    let (rt_meta, mut rt_models, rt_missing, rt_skip) = engine
        .prepare_batch_models(
            &id,
            None,
            false,
            &rt_stamp,
            &["__single_entity__".to_owned()],
        )
        .unwrap();
    let (rt_prep, _, _) = engine.prepare_entities_from_checkpoints(
        &rt_meta,
        rt_missing.into_iter().map(|k| (k, None)).collect(),
        |_| Err("unused".to_owned()),
    );
    rt_models.extend(rt_prep);
    let rt_windows: Vec<_> = (0..80u64)
        .map(|i| {
            let v = if i == 75 {
                90.0
            } else {
                10.0 + (i as f64 * 0.1).sin()
            };
            (
                i * 60_000,
                (i + 1) * 60_000,
                vec![quorix_plugins::EntityObservation {
                    key: "__single_entity__".to_owned(),
                    display: None,
                    values: vec![v],
                }],
            )
        })
        .collect();
    let rt_batch = engine.score_owned_batch(
        rt_meta,
        rt_models,
        None,
        80 * 60_000,
        0,
        &rt_windows,
        rt_skip,
        None,
    );
    assert!(engine.commit_owned_batch(rt_batch, None));

    // 6. Search results
    let res_resp = block_on(registry.dispatch(
        make_req(
            "POST",
            "/_plugins/_anomaly_detection/detectors/results/_search",
            format!(r#"{{"detector_id":"{id}","size":10}}"#).into_bytes(),
        ),
        &sec,
    ))
    .unwrap()
    .unwrap();
    assert_eq!(res_resp.status, 200);
    let res_json = parse_json(std::str::from_utf8(&res_resp.body).unwrap()).unwrap();
    let total = res_json
        .get("hits")
        .and_then(|h| h.get("total"))
        .and_then(|t| t.get("value"))
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    assert!(total > 0);

    // 7. Profile & Stats
    let prof_resp = block_on(registry.dispatch(
        make_req(
            "GET",
            &format!("/_plugins/_anomaly_detection/detectors/{id}/_profile"),
            Vec::new(),
        ),
        &sec,
    ))
    .unwrap()
    .unwrap();
    assert_eq!(prof_resp.status, 200);
    let prof_json = parse_json(std::str::from_utf8(&prof_resp.body).unwrap()).unwrap();
    assert_eq!(prof_json.get_str("state"), Some("RUNNING"));

    let stats_resp = block_on(registry.dispatch(
        make_req("GET", "/_plugins/_anomaly_detection/stats", Vec::new()),
        &sec,
    ))
    .unwrap()
    .unwrap();
    assert_eq!(stats_resp.status, 200);

    // 8. Stop
    let stop_resp = block_on(registry.dispatch(
        make_req(
            "POST",
            &format!("/_plugins/_anomaly_detection/detectors/{id}/_stop"),
            Vec::new(),
        ),
        &sec,
    ))
    .unwrap()
    .unwrap();
    assert_eq!(stop_resp.status, 200);

    // 9. Historical batch run through the unified pipeline
    let range = DetectionDateRange {
        start_time_ms: 0,
        end_time_ms: 20_000,
    };
    let h_started = engine.start_detector(&id, Some(range)).unwrap();
    let h_snap = engine.historical_job_snapshots()[0].clone();
    let (h_meta, h_models, _, h_skip) = engine
        .prepare_batch_models(&id, Some(&h_started.task_id), true, &h_snap.stamp, &[])
        .unwrap();
    let h_windows: Vec<_> = (0..10u64)
        .map(|i| {
            let ts = 1_000 + i * 1_000;
            (
                ts,
                ts + 60_000,
                vec![quorix_plugins::EntityObservation {
                    key: "__single_entity__".to_owned(),
                    display: None,
                    values: vec![12.0 + i as f64 * 0.1],
                }],
            )
        })
        .collect();
    let h_batch = engine.score_owned_batch(
        h_meta, h_models, None, 20_000, 20_000, &h_windows, h_skip, None,
    );
    assert!(engine.commit_owned_batch(h_batch, None));
    let hist_task = engine.get_task(&h_started.task_id).unwrap();
    assert_eq!(hist_task.state, TaskState::Finished);
    assert_eq!(hist_task.results_written, 10);

    // 10. Delete
    let del_resp = block_on(registry.dispatch(
        make_req(
            "DELETE",
            &format!("/_plugins/_anomaly_detection/detectors/{id}"),
            Vec::new(),
        ),
        &sec,
    ))
    .unwrap()
    .unwrap();
    assert_eq!(del_resp.status, 200);
}
