//! Export/import round trips of durable plugin state (ISM policies and managed indices,
//! notification configs including secrets) and registry-level persistence semantics.

use std::sync::{Arc, Mutex};

use quorix_common::{QuorixError, SecurityContext};
use quorix_ml::{AeadAlgorithm, MockKmsProvider};
use quorix_plugins::notifications::{NotificationConfigStore, NotificationsSsrfPolicy};
use quorix_plugins::{
    IsmEngine, IsmPluginRouter, IsmPolicy, IsmState, PluginRegistry, PluginRequest, PluginStateSink,
};

fn request(method: &str, path: &str, body: &str) -> PluginRequest {
    PluginRequest {
        method: method.to_owned(),
        path: path.to_owned(),
        body: body.as_bytes().to_vec(),
        ..PluginRequest::default()
    }
}

const POLICY: &str = r#"{"policy":{"description":"d","default_state":"a","schema_version":21,
    "states":[{"name":"a","actions":[],"transitions":[]}],"ism_template":[]}}"#;

#[test]
fn ism_state_round_trips_and_invalid_input_changes_nothing() {
    let source = IsmEngine::in_memory_default();
    let mut policy = IsmPolicy::new("p1", "a");
    policy.states.push(IsmState::new("a"));
    source.put_policy("p1", policy, None, None).unwrap();
    let state = source.export_state();

    let restored = IsmEngine::in_memory_default();
    restored.import_state(&state).unwrap();
    let policy = restored.get_policy("p1").expect("policy restored");
    assert_eq!(policy.default_state, "a");
    assert_eq!(policy.seq_no, source.get_policy("p1").unwrap().seq_no);
    assert_eq!(restored.export_state(), state, "round trip is stable");

    assert!(restored.import_state("{broken").is_err());
    assert!(restored.import_state("{\"policies\":[]}").is_err());
    assert!(
        restored.get_policy("p1").is_some(),
        "failed import must not clear state"
    );
}

#[test]
fn notification_secrets_survive_export_import_under_a_new_key() {
    let make = || {
        Arc::new(NotificationConfigStore::new(
            Arc::new(MockKmsProvider::new("test-kek", AeadAlgorithm::Aes256Gcm).unwrap()),
            NotificationsSsrfPolicy::for_tests(),
            Arc::new(quorix_common::SystemClock::new()),
        ))
    };
    let first = make();
    let payload = quorix_plugins::notifications::parse_json(
        r#"{"config_id":"wh-1","config":{"name":"Ops","config_type":"webhook",
            "webhook":{"url":"http://127.0.0.1:9/hook","method":"POST","auth_token":"super-secret-token"}}}"#,
    )
    .unwrap();
    first.create_from_json(&payload).unwrap();
    let exported = first.export_state().unwrap();

    let second = make();
    second.import_state(&exported).unwrap();
    let cfg = second.get("wh-1").expect("restored");
    assert_eq!(cfg.name, "Ops");
    let secret = second.decrypt_secret(&cfg, "auth_token").unwrap().unwrap();
    assert_eq!(secret.as_str().unwrap(), "super-secret-token");

    assert!(second.import_state("{\"configs\":\"x\"}").is_err());
    assert!(
        second.get("wh-1").is_some(),
        "failed import must not clear state"
    );
}

struct RecordingSink {
    fail: Mutex<bool>,
    writes: Mutex<Vec<(String, String)>>,
}

impl PluginStateSink for RecordingSink {
    fn persist(&self, plugin: &str, state: &str) -> Result<(), QuorixError> {
        if *self.fail.lock().unwrap() {
            return Err(QuorixError::Io {
                reason: "disk full".to_owned(),
                caused_by: None,
            });
        }
        self.writes
            .lock()
            .unwrap()
            .push((plugin.to_owned(), state.to_owned()));
        Ok(())
    }
}

fn block_on<F: std::future::Future>(future: F) -> F::Output {
    let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
    let mut fut = std::pin::pin!(future);
    loop {
        if let std::task::Poll::Ready(val) = fut.as_mut().poll(&mut cx) {
            return val;
        }
        std::thread::yield_now();
    }
}

#[test]
fn mutations_persist_before_ack_and_failures_roll_back() {
    block_on(mutations_persist_before_ack_and_failures_roll_back_impl());
}

async fn mutations_persist_before_ack_and_failures_roll_back_impl() {
    let registry = PluginRegistry::new();
    let ism = IsmPluginRouter::new(IsmEngine::in_memory_default());
    let engine = ism.engine();
    registry.register(Arc::new(ism));
    let sink = Arc::new(RecordingSink {
        fail: Mutex::new(false),
        writes: Mutex::new(Vec::new()),
    });
    registry.set_state_sink(Arc::clone(&sink) as Arc<dyn PluginStateSink>);
    let sec = SecurityContext::unrestricted();

    // Reads never write.
    registry
        .dispatch(request("GET", "/_plugins/_ism/policies", ""), &sec)
        .await
        .unwrap()
        .unwrap();
    assert!(sink.writes.lock().unwrap().is_empty());

    registry
        .dispatch(request("PUT", "/_plugins/_ism/policies/p1", POLICY), &sec)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(sink.writes.lock().unwrap().len(), 1);
    assert_eq!(engine.list_policies().len(), 1);

    *sink.fail.lock().unwrap() = true;
    let result = registry
        .dispatch(request("PUT", "/_plugins/_ism/policies/p2", POLICY), &sec)
        .await
        .unwrap();
    assert!(
        result.is_err(),
        "failed durable write must surface as an error"
    );
    assert_eq!(
        engine.list_policies().len(),
        1,
        "memory rolled back to the durable state"
    );
}

#[derive(Default)]
struct LatestSink {
    latest: Mutex<std::collections::BTreeMap<String, String>>,
}

impl PluginStateSink for LatestSink {
    fn persist(&self, plugin: &str, state: &str) -> Result<(), QuorixError> {
        self.latest
            .lock()
            .unwrap()
            .insert(plugin.to_owned(), state.to_owned());
        Ok(())
    }
}

const MONITOR: &str = r#"{"name":"m","type":"query_level_monitor","indices":["logs-app"],
    "query":{"query":{"match_all":{}}},"schedule_interval_ms":30000,
    "triggers":[{"id":"t1","name":"any","severity":2,
      "condition":{"threshold":{"metric":"doc_count","operator":">","value":0}},
      "actions":[{"id":"a1","name":"n","destination_id":"d","subject_template":"s",
        "message_template":"m","throttle_enabled":false}]}]}"#;

const WORKFLOW: &str = r#"{"name":"wf","monitor_ids":["m1"],"condition":"all","triggers":[]}"#;

const DETECTOR: &str = r#"{"name":"det","description":"d","time_field":"@timestamp",
    "indices":["metrics-*"],
    "feature_attributes":[{"feature_id":"f1","feature_name":"cpu","feature_enabled":true,"field":"cpu"}],
    "detection_interval":{"period":{"interval":2,"unit":"Minutes"}},
    "window_delay":{"period":{"interval":1,"unit":"Minutes"}},"shingle_size":8}"#;

const ROLLUP: &str = r#"{"job":{"enabled":true,"description":"d","schedule":"*/5 * * * *","source_index":"logs-*",
    "target_index":"logs-rollup","page_size":500,"delay":0,"continuous":true,
    "dimensions":[
      {"date_histogram":{"source_field":"@timestamp","target_field":"ts","fixed_interval":"1h"}},
      {"terms":{"source_field":"service","target_field":"service"}}],
    "metrics":[{"source_field":"latency","target_field":"avg_latency","metrics":[{"avg":{}},{"max":{}}]}]}}"#;

const TRANSFORM: &str = r#"{"transform":{"enabled":true,"description":"d","continuous":true,"schedule":"*/5 * * * *",
    "source_index":"logs-*","target_index":"logs-transform","page_size":100,
    "data_selection_query":{"match_all":{}},
    "groups":[{"terms":{"source_field":"service","target_field":"service"}}],
    "aggregations":[{"sum":{"source_field":"amount","target_field":"total"}},
      {"scripted_metric":{"expression":"doc['amount'].value * 2","target_field":"double"}}]}}"#;

const FEATURESET: &str = r#"{"featureset":{"name":"fs1","features":[
    {"name":"title_match","params":["q"],"template":{"match":{"title":"{{q}}"}}},
    {"name":"pop","params":[],"template":{"field_value_factor":{"field":"pop"}}}]}}"#;

const MODEL: &str = r#"{"name":"xgb1","model":{"type":"model/xgboost+json","definition":
    "[{\"nodeid\":0,\"split\":\"pop\",\"split_condition\":5.0,\"yes\":1,\"no\":2,\"missing\":1,\"children\":[{\"nodeid\":1,\"leaf\":0.5},{\"nodeid\":2,\"leaf\":10.0}]}]"}}"#;

async fn send(
    registry: &PluginRegistry,
    sec: &SecurityContext,
    method: &str,
    path: &str,
    body: &str,
) -> String {
    let resp = registry
        .dispatch(request(method, path, body), sec)
        .await
        .unwrap_or_else(|| panic!("no route for {method} {path}"))
        .unwrap_or_else(|err| panic!("{method} {path}: {err}"));
    assert!(
        resp.status < 300,
        "{method} {path} answered {}",
        resp.status
    );
    String::from_utf8(resp.body).unwrap()
}

#[test]
fn definitions_of_all_five_plugins_come_back_after_a_restart() {
    block_on(async {
        let first = PluginRegistry::with_compiled_plugins();
        let sink = Arc::new(LatestSink::default());
        first.set_state_sink(Arc::clone(&sink) as Arc<dyn PluginStateSink>);
        let admin = SecurityContext::unrestricted();
        let alice = SecurityContext::new(
            quorix_common::Principal::new("alice"),
            quorix_common::Tenant::Global,
            1,
        );

        send(
            &first,
            &alice,
            "PUT",
            "/_plugins/_alerting/monitors/m1",
            MONITOR,
        )
        .await;
        send(
            &first,
            &admin,
            "PUT",
            "/_plugins/_alerting/workflows/wf1",
            WORKFLOW,
        )
        .await;
        let created = send(
            &first,
            &admin,
            "POST",
            "/_plugins/_anomaly_detection/detectors",
            DETECTOR,
        )
        .await;
        let detector_id = quorix_plugins::ad::parse_json(&created)
            .unwrap()
            .get_str("_id")
            .unwrap()
            .to_owned();
        let start = format!("/_plugins/_anomaly_detection/detectors/{detector_id}/_start");
        send(&first, &admin, "POST", &start, "").await;
        send(&first, &admin, "PUT", "/_plugins/_rollup/jobs/r1", ROLLUP).await;
        send(
            &first,
            &admin,
            "POST",
            "/_plugins/_rollup/jobs/r1/_start",
            "",
        )
        .await;
        send(&first, &admin, "PUT", "/_plugins/_transform/t1", TRANSFORM).await;
        send(&first, &admin, "PUT", "/_ltr/movies", "").await;
        send(
            &first,
            &admin,
            "PUT",
            "/_ltr/movies/_featureset/fs1",
            FEATURESET,
        )
        .await;
        send(
            &first,
            &admin,
            "POST",
            "/_ltr/movies/_featureset/fs1/_createmodel",
            MODEL,
        )
        .await;

        let reads = [
            "/_plugins/_alerting/monitors/m1".to_owned(),
            "/_plugins/_alerting/workflows/wf1".to_owned(),
            format!("/_plugins/_anomaly_detection/detectors/{detector_id}"),
            "/_plugins/_rollup/jobs/r1".to_owned(),
            "/_plugins/_transform/t1".to_owned(),
            "/_ltr/movies/_featureset/fs1".to_owned(),
            "/_ltr/movies/_model/xgb1".to_owned(),
        ];
        let mut before = Vec::new();
        for path in &reads {
            before.push(send(&first, &admin, "GET", path, "").await);
        }

        let second = PluginRegistry::with_compiled_plugins();
        let written = sink.latest.lock().unwrap().clone();
        for plugin in ["alerting", "anomaly-detection", "rollup", "ltr"] {
            let state = written
                .get(plugin)
                .unwrap_or_else(|| panic!("plugin [{plugin}] wrote no state"));
            second.restore_plugin_state(plugin, state).unwrap();
        }
        for (path, expected) in reads.iter().zip(&before) {
            let after = send(&second, &admin, "GET", path, "").await;
            assert_eq!(&after, expected, "{path} differs after the restart");
        }
        let detector = send(
            &second,
            &admin,
            "GET",
            &format!("/_plugins/_anomaly_detection/detectors/{detector_id}"),
            "",
        )
        .await;
        assert!(detector.contains("\"detection_interval\""));
    });
}

#[test]
fn invalid_state_of_a_plugin_changes_nothing() {
    block_on(async {
        let registry = PluginRegistry::with_compiled_plugins();
        let admin = SecurityContext::unrestricted();
        send(
            &registry,
            &admin,
            "PUT",
            "/_plugins/_rollup/jobs/r1",
            ROLLUP,
        )
        .await;
        for plugin in ["alerting", "anomaly-detection", "rollup", "ltr"] {
            assert!(registry.restore_plugin_state(plugin, "{broken").is_err());
        }
        let job = send(&registry, &admin, "GET", "/_plugins/_rollup/jobs/r1", "").await;
        assert!(job.contains("logs-rollup"));
    });
}

#[test]
fn unreadable_ism_and_sm_policies_are_kept_raw_and_fail_only_on_use() {
    block_on(async {
        let ism = quorix_plugins::ism::IsmEngine::in_memory_default();
        let raw_ism = r#"{"policies":[{"seq_no":0,"primary_term":1,"policy":{"policy_id":"future-ism","description":"d","default_state":"a","states":[{"name":"a","actions":[{"future_action":{}}],"transitions":[]}]}}],"managed":[]}"#;
        ism.import_state(raw_ism).expect("keep unreadable ism raw");
        assert!(ism.get_policy("future-ism").is_none());
        assert!(ism.unreadable_policy_error("future-ism").is_some());
        assert!(ism.export_state().contains("future_action"));
        assert!(ism.remove_unreadable_policy("future-ism"));
        assert!(!ism.export_state().contains("future_action"));

        let sm = quorix_plugins::snapshot::sm::SmEngine::default();
        let raw_sm = r#"{"policies":[{"name":"future-sm","seq_no":0,"primary_term":1,"last_updated":1,"enabled_time":0,"prefix":"future-sm","body":"{\"description\":\"missing repo\"}","history":[],"deleted_count":0}]}"#;
        sm.import_state(raw_sm).expect("keep unreadable sm raw");
        assert!(sm.get_policy("future-sm").is_err());
        assert!(sm.export_state().contains("future-sm"));
        assert!(sm.export_state().contains("missing repo"));
    });
}
