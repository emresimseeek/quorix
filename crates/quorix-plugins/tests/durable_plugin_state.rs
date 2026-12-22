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
