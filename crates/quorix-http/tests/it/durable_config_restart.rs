//! Durable configuration (stored scripts, search pipelines, persistent cluster settings,
//! security configuration, plugin state) across engine restarts on one metadata WAL.

#![deny(unsafe_code)]
#![cfg(not(miri))]

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use quorix_common::{
    ApplyOutcome, BoxFuture, ClusterState, ClusterStateDelta, IndexUuid, LocalWalMetadataStore,
    MetadataStore, QuorixError, QuorixResult, SecurityContext, ThreadPoolRegistry,
};
use quorix_http::scripts_handler::StoredScriptRecord;
use quorix_http::{
    DEFAULT_INDEXING_BUFFER_BYTES, EngineMetadataStore, SingleNodeEngine, SyncMetadataStore,
};
use quorix_plugins::PluginRequest;
use quorix_search::SearchPipelineDefinition;
use serde_json::json;

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let path = std::env::temp_dir().join(format!(
            "quorix-durable-cfg-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&path).unwrap();
        Self(path)
    }

    fn wal(&self) -> PathBuf {
        self.0.join("metadata.qwal")
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

const UUID: [u8; 16] = [5u8; 16];

fn open_engine(wal: &Path) -> QuorixResult<Arc<SingleNodeEngine>> {
    let store = Arc::new(LocalWalMetadataStore::open(
        wal,
        IndexUuid::from_bytes(UUID),
        "durable-cfg",
    )?);
    let pools = Arc::new(ThreadPoolRegistry::with_default_for_cores(2).expect("pools"));
    quorix_http::engine_with_store_and_persistence(
        store,
        pools,
        DEFAULT_INDEXING_BUFFER_BYTES,
        None,
    )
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

const PIPELINE: &str =
    r#"{"request_processors":[{"filter_query":{"filter":{"term":{"category":"tech"}}}}]}"#;

fn plugin_request(method: &str, path: &str, body: &str) -> PluginRequest {
    PluginRequest {
        method: method.to_owned(),
        path: path.to_owned(),
        body: body.as_bytes().to_vec(),
        ..PluginRequest::default()
    }
}

#[tokio::test]
async fn config_survives_restart() {
    let dir = TempDir::new("restart");
    {
        let engine = open_engine(&dir.wal()).unwrap();
        engine.put_stored_script(script("s1")).unwrap();
        engine.put_stored_script(script("s2")).unwrap();
        assert!(engine.delete_stored_script("s2").unwrap());
        engine
            .put_search_pipeline(
                SearchPipelineDefinition::parse("p1", PIPELINE.as_bytes()).unwrap(),
            )
            .unwrap();
        engine
            .try_update_cluster_settings(
                &[("search.max_buckets".to_owned(), Some("1234".to_owned()))],
                &[(
                    "indices.query.bool.max_clause_count".to_owned(),
                    Some("77".to_owned()),
                )],
            )
            .unwrap();
        engine
            .security_config_store()
            .upsert_resource(
                "internalusers",
                "bob",
                json!({"password": "Bob-Passw0rd!"}),
                "t",
            )
            .unwrap();
        engine
            .security_config_store()
            .upsert_resource("roles", "ro", json!({"cluster_permissions": ["read"]}), "t")
            .unwrap();
    }

    let engine = open_engine(&dir.wal()).unwrap();
    assert_eq!(
        engine.get_stored_script("s1").unwrap().source,
        "doc['x'].value * 2"
    );
    assert!(engine.get_stored_script("s2").is_none());
    assert!(engine.get_search_pipeline("p1").is_some());
    let settings = engine.cluster_settings();
    assert_eq!(
        settings
            .persistent
            .get("search.max_buckets")
            .map(String::as_str),
        Some("\"1234\"")
    );
    assert!(
        settings.transient.is_empty(),
        "transient settings must stay non-durable"
    );
    assert_eq!(engine.max_buckets(), 1234);

    let security = engine.security_config_store();
    assert!(security.contains_resource("internalusers", "bob"));
    assert!(security.contains_resource("roles", "ro"));
    assert!(security.get_raw("internalusers")["bob"]["hash"].is_string());
    assert!(
        security.current_security_epoch() >= 2,
        "epoch must survive restarts"
    );
}

#[tokio::test]
async fn bootstrap_admin_is_durable_and_never_overwritten() {
    let dir = TempDir::new("bootstrap");
    let hash = {
        let engine = open_engine(&dir.wal()).unwrap();
        assert!(engine.has_no_internal_users());
        assert!(engine.bootstrap_initial_admin("Str0ng!Passw0rd").unwrap());
        engine.security_config_store().get_raw("internalusers")["admin"]["hash"].clone()
    };
    let engine = open_engine(&dir.wal()).unwrap();
    assert!(!engine.has_no_internal_users());
    assert!(!engine.bootstrap_initial_admin("An0ther!Passw0rd").unwrap());
    assert_eq!(
        engine.security_config_store().get_raw("internalusers")["admin"]["hash"],
        hash
    );
    let mapping = engine
        .security_config_store()
        .get_resource("rolesmapping", "all_access")
        .expect("all_access mapping persisted");
    assert!(
        mapping["backend_roles"]
            .as_array()
            .unwrap()
            .contains(&json!("admin"))
    );
}

#[tokio::test]
async fn weak_bootstrap_password_is_rejected() {
    let dir = TempDir::new("weak");
    let engine = open_engine(&dir.wal()).unwrap();
    let err = engine.bootstrap_initial_admin("weak").unwrap_err();
    assert!(err.to_string().contains("too weak"), "{err}");
    assert!(engine.has_no_internal_users());
}

#[tokio::test]
async fn corrupt_persisted_documents_fail_startup() {
    for (kind, id, value) in [
        ("cluster_settings", "persistent", "[1,2]"),
        ("security", "internalusers", "{not json"),
        (
            "security",
            "roles",
            "{\"epoch\":1,\"value\":\"not an object\"}",
        ),
        ("plugin_state", "ism", "{broken"),
        ("ml_state", "all", "{broken"),
    ] {
        let dir = TempDir::new("corrupt");
        {
            let store =
                LocalWalMetadataStore::open(dir.wal(), IndexUuid::from_bytes(UUID), "durable-cfg")
                    .unwrap();
            store
                .apply_delta_sync(ClusterStateDelta::PutCustom {
                    kind: kind.to_owned(),
                    id: id.to_owned(),
                    value: value.to_owned(),
                })
                .unwrap();
        }
        let err = open_engine(&dir.wal()).expect_err(kind);
        assert!(
            matches!(err, QuorixError::StorageCorruption { .. }),
            "{kind}: {err:?}"
        );
        assert!(!err.to_string().is_empty(), "{kind}: error needs a message");
    }
}

#[tokio::test]
async fn unreadable_definitions_survive_startup_and_fail_on_use() {
    let future_pipeline = r#"{"response_processors":[{"rerank":{"future_kind":{"x":1}}}]}"#;
    let dir = TempDir::new("unreadable-defs");
    {
        let store =
            LocalWalMetadataStore::open(dir.wal(), IndexUuid::from_bytes(UUID), "durable-cfg")
                .unwrap();
        for (kind, id, value) in [
            ("stored_script", "bad-script", "{not json"),
            ("search_pipeline", "future-pipe", future_pipeline),
            (
                "knn_model",
                "future-model",
                "{\"model_id\":\"future-model\"}",
            ),
            ("query_datasource", "future-ds", "{\"name\":\"future-ds\"}"),
            (
                "snapshot_repository",
                "future-repo",
                "{\"type\":\"future_store\",\"settings\":{}}",
            ),
            ("plugin_state", "no-such-plugin", "{\"raw\":true}"),
        ] {
            store
                .apply_delta_sync(ClusterStateDelta::PutCustom {
                    kind: kind.to_owned(),
                    id: id.to_owned(),
                    value: value.to_owned(),
                })
                .unwrap();
        }
    }
    let engine = open_engine(&dir.wal()).expect("startup must keep unreadable definitions raw");
    engine
        .restore_snapshot_repositories()
        .expect("unreadable snapshot repo must stay raw");
    let state = engine.metadata_store().current_state();
    assert_eq!(
        state.custom_value("search_pipeline", "future-pipe"),
        Some(future_pipeline)
    );
    assert_eq!(
        state.custom_value("stored_script", "bad-script"),
        Some("{not json")
    );
    assert_eq!(
        state.custom_value("plugin_state", "no-such-plugin"),
        Some("{\"raw\":true}")
    );
    assert!(engine.try_get_search_pipeline("future-pipe").is_err());
    assert!(engine.try_get_stored_script("bad-script").is_err());
    assert!(engine.get_knn_model("future-model").is_err());
    assert!(
        engine
            .unreadable_snapshot_repo_error("future-repo")
            .is_some()
    );
    assert_eq!(
        engine.list_unreadable_search_pipelines(),
        vec![("future-pipe".to_owned(), future_pipeline.to_owned())]
    );
    // Deleting still cleans them up.
    engine.delete_search_pipeline("future-pipe").unwrap();
    assert!(
        engine
            .metadata_store()
            .current_state()
            .custom_value("search_pipeline", "future-pipe")
            .is_none()
    );
}

#[tokio::test]
async fn persistent_cluster_settings_survive_and_unreadable_ones_are_archived() {
    let dir = TempDir::new("archive");
    {
        let engine = open_engine(&dir.wal()).unwrap();
        engine
            .try_update_cluster_settings(
                &[
                    (
                        "action.destructive_requires_name".to_owned(),
                        Some("true".to_owned()),
                    ),
                    (
                        "search.default_search_timeout".to_owned(),
                        Some("\"5s\"".to_owned()),
                    ),
                ],
                &[(
                    "search.max_open_scroll_context".to_owned(),
                    Some("3".to_owned()),
                )],
            )
            .unwrap();
        // A setting that this version cannot read, as an older version could have left it.
        let state = engine.metadata_store().current_state();
        let mut stored: std::collections::BTreeMap<String, String> = serde_json::from_str(
            state
                .custom_value("cluster_settings", "persistent")
                .unwrap(),
        )
        .unwrap();
        stored.insert("retired.setting".to_owned(), "\"x\"".to_owned());
        engine
            .metadata_store()
            .apply_delta_sync(ClusterStateDelta::PutCustom {
                kind: "cluster_settings".to_owned(),
                id: "persistent".to_owned(),
                value: serde_json::to_string(&stored).unwrap(),
            })
            .unwrap();
    }

    let engine = open_engine(&dir.wal()).unwrap();
    let settings = engine.cluster_settings();
    let persistent: Vec<(&str, &str)> = settings
        .persistent
        .iter()
        .map(|(k, v)| (k.as_str(), v.as_str()))
        .collect();
    assert_eq!(
        persistent,
        [
            ("action.destructive_requires_name", "\"true\""),
            ("archived.retired.setting", "\"x\""),
            ("search.default_search_timeout", "\"5s\""),
        ]
    );
    assert!(settings.transient.is_empty());
}

/// Metadata store wrapper whose custom-state writes can be made to fail.
struct FlakyStore {
    inner: Arc<LocalWalMetadataStore>,
    fail: AtomicBool,
}

impl MetadataStore for FlakyStore {
    fn current_state(&self) -> Arc<ClusterState> {
        self.inner.current_state()
    }

    fn last_leader_contact_ms(&self) -> u64 {
        self.inner.last_leader_contact_ms()
    }

    fn wait_for_security_epoch(
        &self,
        epoch: u64,
        timeout: Duration,
    ) -> BoxFuture<'_, QuorixResult<()>> {
        self.inner.wait_for_security_epoch(epoch, timeout)
    }

    fn apply_delta(&self, delta: ClusterStateDelta) -> BoxFuture<'_, QuorixResult<ApplyOutcome>> {
        self.inner.apply_delta(delta)
    }
}

impl SyncMetadataStore for FlakyStore {
    fn apply_delta_sync(&self, delta: ClusterStateDelta) -> QuorixResult<ApplyOutcome> {
        let custom = matches!(
            delta,
            ClusterStateDelta::PutCustom { .. } | ClusterStateDelta::DeleteCustom { .. }
        );
        if custom && self.fail.load(Ordering::SeqCst) {
            return Err(QuorixError::Io {
                reason: "injected write failure".to_owned(),
                caused_by: None,
            });
        }
        self.inner.apply_delta_sync(delta)
    }
}

#[tokio::test]
async fn failed_write_returns_error_and_leaves_memory_unchanged() {
    let dir = TempDir::new("flaky");
    let flaky = Arc::new(FlakyStore {
        inner: Arc::new(
            LocalWalMetadataStore::open(dir.wal(), IndexUuid::from_bytes(UUID), "durable-cfg")
                .unwrap(),
        ),
        fail: AtomicBool::new(false),
    });
    let pools = Arc::new(ThreadPoolRegistry::with_default_for_cores(2).expect("pools"));
    let engine = quorix_http::engine_with_engine_store_and_persistence(
        EngineMetadataStore::from_sync(Arc::clone(&flaky) as Arc<dyn SyncMetadataStore>),
        pools,
        DEFAULT_INDEXING_BUFFER_BYTES,
        None,
    )
    .unwrap();
    engine.put_stored_script(script("keep")).unwrap();
    engine
        .try_update_cluster_settings(
            &[("search.max_buckets".to_owned(), Some("500".to_owned()))],
            &[],
        )
        .unwrap();
    engine
        .security_config_store()
        .upsert_resource("roles", "keep", json!({}), "t")
        .unwrap();
    let epoch = engine.security_config_store().current_security_epoch();

    flaky.fail.store(true, Ordering::SeqCst);
    assert!(engine.put_stored_script(script("lost")).is_err());
    assert!(engine.get_stored_script("lost").is_none());
    assert!(engine.delete_stored_script("keep").is_err());
    assert!(engine.get_stored_script("keep").is_some());
    assert!(
        engine
            .put_search_pipeline(SearchPipelineDefinition::parse("p", PIPELINE.as_bytes()).unwrap())
            .is_err()
    );
    assert!(engine.get_search_pipeline("p").is_none());
    assert!(
        engine
            .try_update_cluster_settings(
                &[("search.max_buckets".to_owned(), Some("900".to_owned()))],
                &[],
            )
            .is_err()
    );
    assert_eq!(engine.max_buckets(), 500);
    assert!(
        engine
            .security_config_store()
            .upsert_resource("roles", "lost", json!({}), "t")
            .is_err()
    );
    assert!(
        !engine
            .security_config_store()
            .contains_resource("roles", "lost")
    );
    assert_eq!(
        engine.security_config_store().current_security_epoch(),
        epoch
    );
}

#[tokio::test]
async fn ism_policy_survives_restart_via_plugin_state() {
    let dir = TempDir::new("ism");
    let policy = r#"{"policy":{"description":"d","default_state":"a","schema_version":21,
        "states":[{"name":"a","actions":[],"transitions":[]}],"ism_template":[]}}"#;
    {
        let engine = open_engine(&dir.wal()).unwrap();
        let sec = SecurityContext::unrestricted();
        let resp = engine
            .plugin_registry()
            .dispatch(
                plugin_request("PUT", "/_plugins/_ism/policies/p1", policy),
                &sec,
            )
            .await
            .expect("route")
            .expect("handler");
        assert!(resp.status < 300, "put policy: {}", resp.status);
    }
    let engine = open_engine(&dir.wal()).unwrap();
    let sec = SecurityContext::unrestricted();
    let resp = engine
        .plugin_registry()
        .dispatch(
            plugin_request("GET", "/_plugins/_ism/policies/p1", ""),
            &sec,
        )
        .await
        .expect("route")
        .expect("handler");
    assert_eq!(resp.status, 200, "policy must be restored");
}

const PLUGIN_DEFINITIONS: [(&str, &str, &str); 5] = [
    (
        "PUT",
        "/_plugins/_alerting/monitors/m1",
        r#"{"name":"m","type":"query_level_monitor","indices":["logs"],
            "query":{"query":{"match_all":{}}},"triggers":[]}"#,
    ),
    (
        "POST",
        "/_plugins/_anomaly_detection/detectors",
        r#"{"name":"det","time_field":"@timestamp","indices":["metrics-*"],
            "feature_attributes":[{"feature_id":"f1","feature_name":"cpu","feature_enabled":true,"field":"cpu"}],
            "detection_interval":{"period":{"interval":1,"unit":"Minutes"}},
            "window_delay":{"period":{"interval":1,"unit":"Minutes"}},"shingle_size":8}"#,
    ),
    (
        "PUT",
        "/_plugins/_rollup/jobs/r1",
        r#"{"job":{"description":"d","enabled":true,"schedule":"*/5 * * * *","source_index":"logs-*",
            "target_index":"logs-rollup","page_size":500,"delay":0,"continuous":true,
            "dimensions":[{"terms":{"source_field":"service","target_field":"service"}}],
            "metrics":[{"source_field":"latency","target_field":"avg_latency","metrics":[{"avg":{}}]}]}}"#,
    ),
    (
        "PUT",
        "/_plugins/_transform/t1",
        r#"{"transform":{"description":"d","enabled":true,"continuous":true,"schedule":"*/5 * * * *",
            "source_index":"logs-*","target_index":"logs-transform","page_size":100,
            "data_selection_query":{"match_all":{}},
            "groups":[{"terms":{"source_field":"service","target_field":"service"}}],
            "aggregations":[{"sum":{"source_field":"amount","target_field":"total"}}]}}"#,
    ),
    (
        "PUT",
        "/_ltr/_featureset/fs1",
        r#"{"featureset":{"name":"fs1","features":[
            {"name":"pop","params":[],"template":{"field_value_factor":{"field":"pop"}}}]}}"#,
    ),
];

async fn plugin_call(engine: &SingleNodeEngine, method: &str, path: &str, body: &str) -> String {
    let sec = SecurityContext::unrestricted();
    let resp = engine
        .plugin_registry()
        .dispatch(plugin_request(method, path, body), &sec)
        .await
        .expect("route")
        .expect("handler");
    assert!(resp.status < 300, "{method} {path}: {}", resp.status);
    String::from_utf8(resp.body).unwrap()
}

#[tokio::test]
async fn alerting_ad_rollup_transform_and_ltr_definitions_survive_restart() {
    let dir = TempDir::new("plugins-restart");
    let reads = [
        "/_plugins/_alerting/monitors/m1",
        "/_plugins/_rollup/jobs/r1",
        "/_plugins/_transform/t1",
        "/_ltr/_featureset/fs1",
    ];
    let mut before = Vec::new();
    let detector_id;
    {
        let engine = open_engine(&dir.wal()).unwrap();
        plugin_call(&engine, "PUT", "/_ltr", "").await;
        let mut created = String::new();
        for (method, path, body) in PLUGIN_DEFINITIONS {
            let answer = plugin_call(&engine, method, path, body).await;
            if path.ends_with("/detectors") {
                created = answer;
            }
        }
        detector_id = serde_json::from_str::<serde_json::Value>(&created).unwrap()["_id"]
            .as_str()
            .unwrap()
            .to_owned();
        for path in reads {
            before.push(plugin_call(&engine, "GET", path, "").await);
        }
        before.push(
            plugin_call(
                &engine,
                "GET",
                &format!("/_plugins/_anomaly_detection/detectors/{detector_id}"),
                "",
            )
            .await,
        );
    }
    let engine = open_engine(&dir.wal()).unwrap();
    let mut paths: Vec<String> = reads.iter().map(|p| (*p).to_owned()).collect();
    paths.push(format!(
        "/_plugins/_anomaly_detection/detectors/{detector_id}"
    ));
    for (path, expected) in paths.iter().zip(&before) {
        assert_eq!(
            &plugin_call(&engine, "GET", path, "").await,
            expected,
            "{path} after restart"
        );
    }
}
