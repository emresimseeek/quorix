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

#[test]
fn failed_plugin_commit_does_not_roll_back_concurrent_acknowledged_write() {
    use std::sync::{Condvar, mpsc};
    use std::time::Duration;

    struct GatedSink {
        entered: mpsc::Sender<()>,
        release: (Mutex<bool>, Condvar),
        committed: Mutex<(u64, Option<String>)>,
        fail_first: Mutex<bool>,
    }

    impl PluginStateSink for GatedSink {
        fn persist(&self, plugin: &str, state: &str) -> Result<(), quorix_common::QuorixError> {
            self.persist_versioned(plugin, state).map(|_| ())
        }

        fn persist_versioned(
            &self,
            _plugin: &str,
            state: &str,
        ) -> Result<Option<u64>, quorix_common::QuorixError> {
            let mut fail_first = self.fail_first.lock().unwrap();
            if *fail_first {
                *fail_first = false;
                drop(fail_first);
                let _ = self.entered.send(());
                let (lock, cv) = &self.release;
                let mut ready = lock.lock().unwrap();
                while !*ready {
                    ready = cv.wait(ready).unwrap();
                }
                return Err(quorix_common::QuorixError::NotLeader {
                    leader_raft_id: None,
                    leader_control_addr: None,
                    reason: "leadership changed".to_owned(),
                });
            }
            drop(fail_first);
            let mut guard = self.committed.lock().unwrap();
            guard.0 += 1;
            guard.1 = Some(state.to_owned());
            Ok(Some(guard.0))
        }

        fn committed_snapshot(&self, _plugin: &str) -> Option<(u64, Option<String>)> {
            Some(self.committed.lock().unwrap().clone())
        }
    }

    let registry = Arc::new(PluginRegistry::new());
    let ism = IsmPluginRouter::new(IsmEngine::in_memory_default());
    let engine = ism.engine();
    registry.register(Arc::new(ism));
    let (entered_tx, entered_rx) = mpsc::channel();
    let sink = Arc::new(GatedSink {
        entered: entered_tx,
        release: (Mutex::new(false), Condvar::new()),
        committed: Mutex::new((0, None)),
        fail_first: Mutex::new(true),
    });
    registry.set_state_sink(Arc::clone(&sink) as Arc<dyn PluginStateSink>);

    let reg_a = Arc::clone(&registry);
    let handle_a = std::thread::spawn(move || {
        block_on(async move {
            reg_a
                .dispatch(
                    request("PUT", "/_plugins/_ism/policies/p1", POLICY),
                    &SecurityContext::unrestricted(),
                )
                .await
                .unwrap()
        })
    });
    entered_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("request A entered persist");

    let reg_b = Arc::clone(&registry);
    let handle_b = std::thread::spawn(move || {
        block_on(async move {
            reg_b
                .dispatch(
                    request("PUT", "/_plugins/_ism/policies/p2", POLICY),
                    &SecurityContext::unrestricted(),
                )
                .await
                .unwrap()
        })
    });
    assert!(
        registry.wait_for_gate_waiter("ism", 1, Duration::from_secs(5)),
        "request B must be waiting at the ism gate before releasing A"
    );
    {
        let (lock, cv) = &sink.release;
        *lock.lock().unwrap() = true;
        cv.notify_all();
    }

    assert!(handle_a.join().expect("thread A").is_err());
    let res_b = handle_b.join().expect("thread B");
    assert!(res_b.is_ok(), "request B must succeed: {res_b:?}");

    let ids: Vec<String> = engine
        .list_policies()
        .into_iter()
        .map(|p| p.policy_id)
        .collect();
    assert_eq!(ids, vec!["p2".to_owned()], "p2 must remain in memory");
    let committed = sink
        .committed
        .lock()
        .unwrap()
        .1
        .clone()
        .expect("p2 committed");
    assert!(
        committed.contains("\"p2\"") && !committed.contains("\"p1\""),
        "committed state must hold p2 and not p1: {committed}"
    );
}

#[test]
fn slow_commit_does_not_block_other_plugin_timeout_fences_and_jobs_share_gate() {
    use std::sync::{Condvar, mpsc};
    use std::time::Duration;

    struct MultiSink {
        ism_entered: mpsc::Sender<()>,
        ism_release: (Mutex<bool>, Condvar),
        block_ism: Mutex<bool>,
        fail_timeout: Mutex<bool>,
        fences: Mutex<u64>,
        committed: Mutex<std::collections::BTreeMap<String, (u64, String)>>,
        next_ver: Mutex<u64>,
    }

    impl PluginStateSink for MultiSink {
        fn persist(&self, plugin: &str, state: &str) -> Result<(), quorix_common::QuorixError> {
            self.persist_versioned(plugin, state).map(|_| ())
        }

        fn persist_versioned(
            &self,
            plugin: &str,
            state: &str,
        ) -> Result<Option<u64>, quorix_common::QuorixError> {
            if plugin == "ism" {
                let mut block = self.block_ism.lock().unwrap();
                if *block {
                    *block = false;
                    drop(block);
                    let _ = self.ism_entered.send(());
                    let (lock, cv) = &self.ism_release;
                    let mut go = lock.lock().unwrap();
                    while !*go {
                        go = cv.wait(go).unwrap();
                    }
                }
                let mut timeout = self.fail_timeout.lock().unwrap();
                if *timeout {
                    *timeout = false;
                    return Err(quorix_common::QuorixError::Timeout {
                        reason: "outcome unknown".to_owned(),
                    });
                }
            }
            let mut ver = self.next_ver.lock().unwrap();
            *ver += 1;
            let state_version = *ver;
            self.committed
                .lock()
                .unwrap()
                .insert(plugin.to_owned(), (state_version, state.to_owned()));
            Ok(Some(state_version))
        }

        fn leader_fence(&self) -> Result<(), quorix_common::QuorixError> {
            *self.fences.lock().unwrap() += 1;
            Ok(())
        }

        fn committed_snapshot(&self, plugin: &str) -> Option<(u64, Option<String>)> {
            let map = self.committed.lock().unwrap();
            map.get(plugin).map(|(v, s)| (*v, Some(s.clone())))
        }
    }

    let registry = Arc::new(PluginRegistry::new());
    let ism = IsmPluginRouter::new(IsmEngine::in_memory_default());
    let ism_engine = ism.engine();
    let rollups = quorix_plugins::RollupsTransformsPluginRouter::in_memory_default();
    registry.register(Arc::new(ism));
    registry.register(Arc::new(rollups));
    let (entered_tx, entered_rx) = mpsc::channel();
    let sink = Arc::new(MultiSink {
        ism_entered: entered_tx,
        ism_release: (Mutex::new(false), Condvar::new()),
        block_ism: Mutex::new(true),
        fail_timeout: Mutex::new(false),
        fences: Mutex::new(0),
        committed: Mutex::new(std::collections::BTreeMap::new()),
        next_ver: Mutex::new(0),
    });
    registry.set_state_sink(Arc::clone(&sink) as Arc<dyn PluginStateSink>);

    // Block plugin `ism` inside persist_versioned.
    let reg_ism = Arc::clone(&registry);
    let ism_handle = std::thread::spawn(move || {
        block_on(async move {
            reg_ism
                .dispatch(
                    request("PUT", "/_plugins/_ism/policies/p1", POLICY),
                    &SecurityContext::unrestricted(),
                )
                .await
                .unwrap()
        })
    });
    entered_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("ism entered persist");

    // Unrelated plugin `rollup` commits while `ism` is blocked.
    let t_body = r#"{"transform":{"description":"d","source_index":"s","target_index":"t","schedule":{"interval":{"period":1,"unit":"Minutes"}},"enabled":false,"continuous":false,"page_size":100,"data_selection_query":{"match_all":{}},"groups":[{"terms":{"source_field":"h.keyword","target_field":"h"}}],"aggregations":[{"sum":{"source_field":"v","target_field":"total"}}]}}"#;
    let rollup_res = block_on(async {
        registry
            .dispatch(
                request("PUT", "/_plugins/_transform/t1", t_body),
                &SecurityContext::unrestricted(),
            )
            .await
            .unwrap()
    });
    assert!(rollup_res.is_ok(), "rollup must not wait on ism commit");

    {
        let (lock, cv) = &sink.ism_release;
        *lock.lock().unwrap() = true;
        cv.notify_all();
    }
    assert!(ism_handle.join().expect("ism thread").is_ok());

    // Job step persists under the `ism` gate before releasing it, and re-entrant follow defers.
    registry
        .run_plugin_job_step("ism", || {
            let deferred = registry
                .restore_plugin_state_at_or_defer("ism", "{}", Some(99))
                .expect("defer ok");
            assert!(
                !deferred,
                "re-entrant follow must defer instead of blocking"
            );
            let policy = quorix_plugins::ism::engine::parse_policy_json(
                POLICY.as_bytes(),
                Some("job-p1"),
                0,
            )
            .expect("parse policy");
            ism_engine
                .create_policy("job-p1", policy)
                .expect("create job-p1");
        })
        .expect("job step ok");
    let committed_after_job = sink
        .committed
        .lock()
        .unwrap()
        .get("ism")
        .expect("ism committed")
        .1
        .clone();
    assert!(committed_after_job.contains("\"job-p1\""));

    // Unknown commit outcome sets needs_fence; next writer fences before committing.
    *sink.fail_timeout.lock().unwrap() = true;
    let err = block_on(async {
        registry
            .dispatch(
                request("PUT", "/_plugins/_ism/policies/p2", POLICY),
                &SecurityContext::unrestricted(),
            )
            .await
            .unwrap()
    })
    .expect_err("timeout must error");
    assert!(matches!(
        err,
        quorix_common::QuorixError::ServiceUnavailable { .. }
    ));
    assert_eq!(err.status_code(), 503);
    assert_eq!(*sink.fences.lock().unwrap(), 0);
    // Job progress written before the failed HTTP commit must survive rollback.
    assert!(
        ism_engine
            .list_policies()
            .iter()
            .any(|p| p.policy_id == "job-p1")
    );

    let after = block_on(async {
        registry
            .dispatch(
                request("PUT", "/_plugins/_ism/policies/p3", POLICY),
                &SecurityContext::unrestricted(),
            )
            .await
            .unwrap()
    });
    assert!(after.is_ok());
    assert_eq!(*sink.fences.lock().unwrap(), 1);
}

#[test]
fn plugin_leader_stamp_equal_value_version_and_bounded_persist_all() {
    use quorix_common::LeaderStamp;
    use quorix_plugins::PluginRouter;
    use std::sync::mpsc;
    use std::time::Duration;

    struct StampedSink {
        stamp: LeaderStamp,
        seen_stamp: Mutex<Option<LeaderStamp>>,
        reject_not_leader: Mutex<bool>,
        fail_timeout: Mutex<bool>,
        fences: Mutex<u64>,
        committed: Mutex<(u64, Option<String>)>,
    }

    impl PluginStateSink for StampedSink {
        fn persist(&self, _plugin: &str, _state: &str) -> Result<(), QuorixError> {
            panic!("must call persist_versioned_with_leader");
        }

        fn persist_versioned_with_leader(
            &self,
            _plugin: &str,
            state: &str,
            expected_leader: Option<LeaderStamp>,
        ) -> Result<Option<u64>, QuorixError> {
            *self.seen_stamp.lock().unwrap() = expected_leader;
            if *self.reject_not_leader.lock().unwrap() {
                return Err(QuorixError::NotLeader {
                    leader_raft_id: Some(self.stamp.node_id),
                    leader_control_addr: None,
                    reason: "term changed".to_owned(),
                });
            }
            if *self.fail_timeout.lock().unwrap() {
                *self.fail_timeout.lock().unwrap() = false;
                return Err(QuorixError::Timeout {
                    reason: "simulated timeout".to_owned(),
                });
            }
            let mut committed = self.committed.lock().unwrap();
            committed.0 += 1;
            committed.1 = Some(state.to_owned());
            Ok(Some(committed.0))
        }

        fn wait_caught_up_stamp(&self) -> Result<Option<LeaderStamp>, QuorixError> {
            Ok(Some(self.stamp))
        }

        fn leader_fence(&self) -> Result<(), QuorixError> {
            *self.fences.lock().unwrap() += 1;
            Ok(())
        }

        fn committed_snapshot(&self, _plugin: &str) -> Option<(u64, Option<String>)> {
            Some(self.committed.lock().unwrap().clone())
        }
    }

    let policy_with = |desc: &str| {
        format!(
            r#"{{"policy":{{"description":"{desc}","default_state":"init","states":[{{"name":"init","actions":[],"transitions":[]}}]}}}}"#
        )
    };
    let make_state = |desc: &str| {
        let reg = IsmPluginRouter::new(IsmEngine::in_memory_default());
        let parsed = quorix_plugins::ism::engine::parse_policy_json(
            policy_with(desc).as_bytes(),
            Some("p1"),
            0,
        )
        .expect("parse");
        reg.engine().create_policy("p1", parsed).expect("create");
        reg.export_state().expect("export")
    };
    let state_v1 = make_state("v1");
    let state_v2 = make_state("v2");

    let stamp = LeaderStamp {
        term: 4,
        node_id: 1,
    };
    let sink = Arc::new(StampedSink {
        stamp,
        seen_stamp: Mutex::new(None),
        reject_not_leader: Mutex::new(false),
        fail_timeout: Mutex::new(false),
        fences: Mutex::new(0),
        committed: Mutex::new((1, Some(state_v1.clone()))),
    });

    let registry = Arc::new(PluginRegistry::new());
    let ism = IsmPluginRouter::new(IsmEngine::in_memory_default());
    let engine = ism.engine();
    registry.register(Arc::new(ism));
    registry.set_state_sink(Arc::clone(&sink) as Arc<dyn PluginStateSink>);

    // Equal-value v3 advances version so delayed v2 cannot overwrite v3.
    registry
        .restore_plugin_state_at("ism", &state_v1, Some(1))
        .expect("v1");
    registry
        .restore_plugin_state_at("ism", &state_v1, Some(3))
        .expect("v3 equal to v1");
    registry
        .restore_plugin_state_at("ism", &state_v2, Some(2))
        .expect("ignore stale v2");
    assert_eq!(engine.get_policy("p1").expect("p1").description, "v1");

    // Stale term rejection forwards LeaderStamp and does not arm needs_fence.
    *sink.reject_not_leader.lock().unwrap() = true;
    let err = block_on(async {
        registry
            .dispatch(
                request("PUT", "/_plugins/_ism/policies/p2", POLICY),
                &SecurityContext::unrestricted(),
            )
            .await
            .unwrap()
    })
    .expect_err("not leader must fail");
    assert!(matches!(err, QuorixError::NotLeader { .. }));
    assert_eq!(*sink.seen_stamp.lock().unwrap(), Some(stamp));
    assert!(engine.get_policy("p2").is_none());
    *sink.reject_not_leader.lock().unwrap() = false;
    assert_eq!(*sink.fences.lock().unwrap(), 0);

    // Bounded persist_all times out instead of hanging while a job holds the gate.
    let (entered_tx, entered_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    let reg_holder = Arc::clone(&registry);
    let holder = std::thread::spawn(move || {
        reg_holder
            .run_plugin_job_step("ism", || {
                let _ = entered_tx.send(());
                let _ = release_rx.recv_timeout(Duration::from_secs(5));
            })
            .expect("holder ok");
    });
    entered_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("holder acquired gate");
    let timeout_err = registry
        .persist_all_plugin_state_with_timeout(Duration::from_millis(50))
        .expect_err("must time out while gate is held");
    assert!(matches!(
        timeout_err,
        QuorixError::ServiceUnavailable { .. }
    ));
    let _ = release_tx.send(());
    holder.join().expect("join holder");

    // After an unknown commit error, bounded persist_all runs leader_fence before persisting.
    *sink.fail_timeout.lock().unwrap() = true;
    let err = block_on(async {
        registry
            .dispatch(
                request("PUT", "/_plugins/_ism/policies/p3", POLICY),
                &SecurityContext::unrestricted(),
            )
            .await
            .unwrap()
    })
    .expect_err("timeout error");
    assert!(matches!(err, QuorixError::ServiceUnavailable { .. }));
    assert_eq!(*sink.fences.lock().unwrap(), 0);

    registry
        .persist_all_plugin_state_with_timeout(Duration::from_secs(2))
        .expect("fenced persist_all");
    assert_eq!(*sink.fences.lock().unwrap(), 1);
}

#[test]
fn persist_all_plugin_state_with_timeout_passes_shared_deadline_to_sink() {
    struct DeadlineSink {
        seen_deadlines: Mutex<Vec<std::time::Instant>>,
    }

    impl PluginStateSink for DeadlineSink {
        fn persist(&self, _plugin: &str, _state: &str) -> Result<(), QuorixError> {
            Ok(())
        }

        fn wait_caught_up_stamp_until(
            &self,
            deadline: Option<std::time::Instant>,
        ) -> Result<Option<quorix_common::LeaderStamp>, QuorixError> {
            self.seen_deadlines
                .lock()
                .unwrap()
                .push(deadline.expect("bounded persist must pass deadline to catch-up"));
            Ok(None)
        }

        fn leader_fence_until(
            &self,
            deadline: Option<std::time::Instant>,
        ) -> Result<(), QuorixError> {
            self.seen_deadlines
                .lock()
                .unwrap()
                .push(deadline.expect("bounded persist must pass deadline to fence"));
            Ok(())
        }

        fn persist_versioned_with_leader_until(
            &self,
            _plugin: &str,
            _state: &str,
            _expected_leader: Option<quorix_common::LeaderStamp>,
            deadline: Option<std::time::Instant>,
        ) -> Result<Option<u64>, QuorixError> {
            self.seen_deadlines
                .lock()
                .unwrap()
                .push(deadline.expect("bounded persist must pass deadline to write"));
            Ok(Some(2))
        }
    }

    let sink = Arc::new(DeadlineSink {
        seen_deadlines: Mutex::new(Vec::new()),
    });
    let registry = PluginRegistry::new();
    let ism = IsmPluginRouter::new(IsmEngine::in_memory_default());
    let engine = ism.engine();
    registry.register(Arc::new(ism));
    registry.set_state_sink(Arc::clone(&sink) as Arc<dyn PluginStateSink>);
    let policy =
        quorix_plugins::ism::engine::parse_policy_json(POLICY.as_bytes(), Some("p-deadline"), 0)
            .expect("parse policy");
    engine
        .create_policy("p-deadline", policy)
        .expect("create policy");

    let before = std::time::Instant::now();
    registry
        .persist_all_plugin_state_with_timeout(std::time::Duration::from_secs(3))
        .expect("persist_all ok");
    let after = std::time::Instant::now();
    let seen = sink.seen_deadlines.lock().unwrap();
    assert!(
        seen.len() >= 2,
        "expected catch-up and write to receive the shared deadline, got {seen:?}"
    );
    let first = seen[0];
    assert!(
        seen.iter().all(|d| *d == first),
        "all steps must share one deadline: {seen:?}"
    );
    assert!(first >= before + std::time::Duration::from_secs(3));
    assert!(first <= after + std::time::Duration::from_secs(3));
}

#[test]
fn io_commit_error_returns_503_service_unavailable() {
    let registry = PluginRegistry::new();
    let ism = IsmPluginRouter::new(IsmEngine::in_memory_default());
    registry.register(Arc::new(ism));
    let sink = Arc::new(RecordingSink {
        fail: Mutex::new(true),
        writes: Mutex::new(Vec::new()),
    });
    registry.set_state_sink(Arc::clone(&sink) as Arc<dyn PluginStateSink>);
    let err = block_on(async {
        registry
            .dispatch(
                request("PUT", "/_plugins/_ism/policies/p-io", POLICY),
                &SecurityContext::unrestricted(),
            )
            .await
            .unwrap()
    })
    .expect_err("io failure must error");
    assert_eq!(
        err.status_code(),
        503,
        "unknown Io outcome must return 503, got {err:?}"
    );
}
