//! HTTP checks for index setting value validation (#92): create, update, template, and
//! reopening an index whose stored settings contain an invalid value.

#![deny(unsafe_code)]
#![cfg(not(miri))]

use hyper::{Method, StatusCode};
use quorix_common::{
    ClusterStateDelta, IndexSettingsUpdate, IndexUuid, LocalWalMetadataStore, MetadataStore,
    ThreadPoolRegistry,
};
use quorix_http::{DEFAULT_INDEXING_BUFFER_BYTES, SingleNodeEngine};
use serde_json::{Value, json};
use std::sync::Arc;

use crate::search_review::node;

async fn send(
    n: &crate::search_review::Node,
    method: Method,
    path: &str,
    body: Value,
) -> (StatusCode, Value) {
    let text = if body.is_null() {
        String::new()
    } else {
        body.to_string()
    };
    n.call(method.as_str(), path, &text).await
}

#[tokio::test]
async fn create_update_and_template_validate_setting_values() {
    let n = node().await;

    let cases = [
        (
            json!({"settings": {"number_of_shards": 0}}),
            "illegal_argument_exception",
            "must be >= 1",
        ),
        (
            json!({"settings": {"number_of_shards": 1025}}),
            "illegal_argument_exception",
            "must be <= 1024",
        ),
        (
            json!({"settings": {"number_of_shards": 1.5}}),
            "illegal_argument_exception",
            "Failed to parse value [1.5] for setting [index.number_of_shards]",
        ),
        (
            json!({"settings": {"number_of_replicas": -1}}),
            "illegal_argument_exception",
            "must be >= 0",
        ),
        (
            json!({"settings": {"number_of_replicas": "x"}}),
            "illegal_argument_exception",
            "Failed to parse value [x] for setting [index.number_of_replicas]",
        ),
        (
            json!({"settings": {"refresh_interval": "5"}}),
            "illegal_argument_exception",
            "unit is missing or unrecognized",
        ),
        (
            json!({"settings": {"codec": "foo"}}),
            "illegal_argument_exception",
            "unknown value for [index.codec]",
        ),
        (
            json!({"settings": {"codec": "default", "codec.compression_level": 3}}),
            "illegal_argument_exception",
            "Compression level cannot be set for the default codec.",
        ),
        (
            json!({"settings": {"codec": "zstd", "codec.compression_level": 10}}),
            "illegal_argument_exception",
            "must be <= 6",
        ),
        (
            json!({"settings": {"auto_expand_replicas": "2-1"}}),
            "illegal_argument_exception",
            "minReplicas must be =< maxReplicas",
        ),
        (
            json!({"settings": {"translog.sync_interval": "50ms"}}),
            "illegal_argument_exception",
            "must be >= [100ms]",
        ),
        (
            json!({"settings": {"soft_deletes.enabled": false}}),
            "illegal_argument_exception",
            "soft-deletes disabled",
        ),
        (
            json!({"settings": {"store.type": "foo"}}),
            "illegal_argument_exception",
            "Unknown store type [foo]",
        ),
        (
            json!({"settings": {"uuid": "x"}}),
            "validation_exception",
            "private index setting [index.uuid] can not be set explicitly",
        ),
        (
            json!({"settings": {"version.created": 5}}),
            "illegal_argument_exception",
            "Failed to parse value [5] for setting [index.version.created]",
        ),
        (
            json!({"settings": {"version.created": 137317927}}),
            "illegal_argument_exception",
            "private index setting [index.version.created] can not be set explicitly",
        ),
        (
            json!({"settings": {"history.uuid": "x"}}),
            "validation_exception",
            "private index setting [index.history.uuid] can not be set explicitly",
        ),
        (
            json!({"settings": {"tiering.state": "x"}}),
            "validation_exception",
            "private index setting [index.tiering.state] can not be set explicitly",
        ),
        (
            json!({"settings": {"provided_name": "x"}}),
            "settings_exception",
            "unknown setting [index.provided_name]",
        ),
        (
            json!({"settings": {"analysis": {"normalizer": {"a": {"tokenizer": "standard"}}}}}),
            "illegal_argument_exception",
            "Custom normalizer [a] cannot configure a tokenizer",
        ),
    ];

    for (i, (body, want_type, want_reason)) in cases.iter().enumerate() {
        let path = format!("/sv_bad_{i}");
        let (status, resp) = send(&n, Method::PUT, &path, body.clone()).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body}: {resp}");
        assert_eq!(
            resp["error"]["type"].as_str(),
            Some(*want_type),
            "{body}: {resp}"
        );
        let reason = resp["error"]["reason"].as_str().unwrap_or_default();
        assert!(
            reason.contains(want_reason),
            "{body}: expected {want_reason:?} in {reason:?}"
        );
    }

    // Empty analyzer object is accepted at creation.
    let (status, resp) = send(
        &n,
        Method::PUT,
        "/sv_empty_analyzer",
        json!({"settings": {"analysis": {"analyzer": {"a": {}}}}}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{resp}");

    // Valid index for update checks.
    let (status, resp) = send(
        &n,
        Method::PUT,
        "/sv_upd",
        json!({"settings": {"number_of_replicas": 0}}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{resp}");

    // Bad value on a static setting fails with the value error, not non-dynamic.
    let (status, resp) = send(
        &n,
        Method::PUT,
        "/sv_upd/_settings",
        json!({"number_of_shards": 0}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{resp}");
    assert_eq!(
        resp["error"]["type"].as_str(),
        Some("illegal_argument_exception"),
        "{resp}"
    );
    assert!(
        resp["error"]["reason"]
            .as_str()
            .unwrap_or_default()
            .contains("must be >= 1"),
        "{resp}"
    );

    // Valid value on a static setting fails as non-dynamic on an open index.
    let (status, resp) = send(
        &n,
        Method::PUT,
        "/sv_upd/_settings",
        json!({"number_of_shards": 2}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{resp}");
    assert_eq!(
        resp["error"]["type"].as_str(),
        Some("illegal_argument_exception"),
        "{resp}"
    );
    assert!(
        resp["error"]["reason"]
            .as_str()
            .unwrap_or_default()
            .contains("Can't update non dynamic settings"),
        "{resp}"
    );

    // Another static setting with a bad value also fails value validation first.
    let (status, resp) = send(
        &n,
        Method::PUT,
        "/sv_upd/_settings",
        json!({"number_of_routing_shards": 0}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{resp}");
    assert_eq!(
        resp["error"]["type"].as_str(),
        Some("illegal_argument_exception"),
        "{resp}"
    );
    assert!(
        resp["error"]["reason"]
            .as_str()
            .unwrap_or_default()
            .contains("must be >= 1"),
        "{resp}"
    );

    // Empty update object is refused with no settings to update.
    let (status, resp) = send(
        &n,
        Method::PUT,
        "/sv_upd/_settings",
        json!({"analysis": {"analyzer": {"a": {}}}}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{resp}");
    assert!(
        resp["error"]["reason"]
            .as_str()
            .unwrap_or_default()
            .contains("no settings to update"),
        "{resp}"
    );

    // Templates validate values too.
    let (status, resp) = send(
        &n,
        Method::PUT,
        "/_index_template/sv_tpl",
        json!({
            "index_patterns": ["sv_tpl_*"],
            "template": {"settings": {"index.refresh_interval": "5"}}
        }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{resp}");
    assert!(
        resp["error"]["reason"]
            .as_str()
            .unwrap_or_default()
            .contains("unit is missing or unrecognized"),
        "{resp}"
    );
}

#[tokio::test]
async fn reopen_index_with_bad_stored_setting_succeeds() {
    let dir = std::env::temp_dir().join(format!(
        "quorix-setting-values-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("time")
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).expect("mkdir");
    let wal = dir.join("metadata.qwal");
    let cluster_uuid = IndexUuid::from_bytes([7u8; 16]);

    let index_uuid = {
        let store = Arc::new(
            LocalWalMetadataStore::open(&wal, cluster_uuid, "setting-values").expect("open wal"),
        );
        let pools = Arc::new(ThreadPoolRegistry::with_default_for_cores(2).expect("pools"));
        let engine = SingleNodeEngine::with_store_and_persistence(
            Arc::clone(&store),
            pools,
            DEFAULT_INDEXING_BUFFER_BYTES,
            None,
        )
        .expect("engine");
        engine
            .create_index("legacy", br#"{"settings":{"number_of_replicas":0}}"#)
            .expect("create");
        let uuid = store
            .current_state()
            .indices
            .values()
            .find(|m| m.name == "legacy")
            .expect("legacy index")
            .uuid;
        let mut update = IndexSettingsUpdate::default();
        update.extra.insert(
            "index.codec".to_owned(),
            Some("not_a_real_codec".to_owned()),
        );
        update.extra.insert(
            "index.translog.sync_interval".to_owned(),
            Some("50ms".to_owned()),
        );
        store
            .apply_delta(ClusterStateDelta::UpdateSettings {
                index_uuid: uuid,
                update,
            })
            .await
            .expect("persist bad stored settings");
        uuid
    };

    let reopened_store = Arc::new(
        LocalWalMetadataStore::open(&wal, cluster_uuid, "setting-values").expect("reopen wal"),
    );
    let pools = Arc::new(ThreadPoolRegistry::with_default_for_cores(2).expect("pools"));
    let reopened = SingleNodeEngine::with_store_and_persistence(
        Arc::clone(&reopened_store),
        pools,
        DEFAULT_INDEXING_BUFFER_BYTES,
        None,
    )
    .expect("reopen with bad stored setting");
    let meta = reopened_store
        .current_state()
        .indices
        .values()
        .find(|m| m.uuid == index_uuid)
        .expect("legacy present")
        .clone();
    assert_eq!(
        meta.settings.extra.get("index.codec").map(String::as_str),
        Some("not_a_real_codec")
    );
    assert_eq!(meta.name, "legacy");
    drop(reopened);
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn upgraded_102_indices_templates_and_clone_keep_working() {
    use quorix_common::{
        FieldMapping, FieldType, IndexMapping, IndexSettings, IndexTemplate, TemplateBody,
    };

    let dir = std::env::temp_dir().join(format!(
        "quorix-upgrade-102-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("time")
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).expect("mkdir");
    let wal = dir.join("metadata.qwal");
    let cluster_uuid = IndexUuid::from_bytes([9u8; 16]);
    let store =
        Arc::new(LocalWalMetadataStore::open(&wal, cluster_uuid, "upgrade-102").expect("open wal"));

    // Seed stored 1.0.2 state directly without going through the HTTP API.
    let mut legacy_settings = IndexSettings::new(1, 0);
    legacy_settings.refresh_interval_ms = 5;
    legacy_settings.extra.insert(
        "__quorix_analysis".to_owned(),
        r#"{"normalizer":{"nz":{"filter":["lowercase"],"tokenizer":"standard"}}}"#.to_owned(),
    );
    legacy_settings
        .extra
        .insert("__quorix_normalizer.nz".to_owned(), "lowercase".to_owned());
    legacy_settings
        .extra
        .insert("index.codec".to_owned(), "foo".to_owned());
    legacy_settings
        .extra
        .insert("index.priority".to_owned(), "-1".to_owned());
    legacy_settings
        .extra
        .insert("index.translog.sync_interval".to_owned(), "50ms".to_owned());
    legacy_settings
        .extra
        .insert("index.store.type".to_owned(), "foo".to_owned());

    let mut legacy_mapping = IndexMapping::new();
    let mut bad_int = FieldMapping::new("n", FieldType::Integer);
    bad_int.null_value = Some("x".to_owned());
    legacy_mapping.fields.insert("n".to_owned(), bad_int);
    let mut bad_byte = FieldMapping::new("b", FieldType::Byte);
    bad_byte.null_value = Some("300".to_owned());
    legacy_mapping.fields.insert("b".to_owned(), bad_byte);
    let mut kw = FieldMapping::new("k", FieldType::Keyword);
    let mut meta = std::collections::BTreeMap::new();
    meta.insert("__quorix_normalizer".to_owned(), "nope".to_owned());
    kw.meta = Some(meta);
    legacy_mapping.fields.insert("k".to_owned(), kw);

    store
        .apply_delta(ClusterStateDelta::CreateIndex {
            uuid: IndexUuid::from_bytes([11u8; 16]),
            name: "old_idx".to_owned(),
            settings: legacy_settings,
            mapping: legacy_mapping,
            shards: Vec::new(),
            primary_terms: Vec::new(),
        })
        .await
        .expect("seed old_idx");

    store
        .apply_delta(ClusterStateDelta::PutIndexTemplate(IndexTemplate {
            name: "t".to_owned(),
            index_patterns: vec!["log-*".to_owned()],
            priority: 0,
            composed_of: Vec::new(),
            template: TemplateBody {
                settings_json: Some(
                    r#"{"codec":"foo","number_of_replicas":0,"refresh_interval":"5"}"#.to_owned(),
                ),
                mappings_json: Some(
                    r#"{"properties":{"k":{"type":"keyword","normalizer":"nope"},"n":{"type":"integer","null_value":"x"}}}"#.to_owned(),
                ),
                aliases: std::collections::BTreeMap::new(),
            },
            version: None,
            meta_json: None,
            data_stream: None,
            allow_auto_create: None,
        }))
        .await
        .expect("seed composable template");

    store
        .apply_delta(ClusterStateDelta::PutLegacyTemplate(
            quorix_common::LegacyIndexTemplate {
                name: "old".to_owned(),
                index_patterns: vec!["old-*".to_owned()],
                order: 0,
                settings_json: Some(
                    r#"{"priority":-1,"number_of_replicas":0,"refresh_interval":"1"}"#.to_owned(),
                ),
                mappings_json: Some(
                    r#"{"properties":{"n":{"type":"byte","null_value":300}}}"#.to_owned(),
                ),
                aliases: std::collections::BTreeMap::new(),
                version: None,
            },
        ))
        .await
        .expect("seed legacy template");

    let pools = Arc::new(ThreadPoolRegistry::with_default_for_cores(2).expect("pools"));
    let engine = SingleNodeEngine::with_store_and_persistence(
        Arc::clone(&store),
        pools,
        DEFAULT_INDEXING_BUFFER_BYTES,
        None,
    )
    .expect("engine starts with 1.0.2 stored state");

    // Creating indices from stored 1.0.2 templates keeps working and parses `"5"` as 5 ms.
    let log2 = engine.create_index("log-2", b"").expect("create log-2");
    assert_eq!(log2.settings.refresh_interval_ms, 5);
    let old2 = engine.create_index("old-2", b"").expect("create old-2");
    assert_eq!(old2.settings.refresh_interval_ms, 1);

    // Unrelated mapping and setting updates on old_idx succeed.
    engine
        .update_mapping("old_idx", br#"{"properties":{"neu":{"type":"keyword"}}}"#)
        .expect("update mapping beside bad fields");
    let mut upd = IndexSettingsUpdate::default();
    upd.extra.insert(
        "index.max_result_window".to_owned(),
        Some("20000".to_owned()),
    );
    engine
        .update_settings("old_idx", upd)
        .expect("update max_result_window");

    // Clone copies stored metadata without re-validating old values.
    let mut block_write = IndexSettingsUpdate::default();
    block_write
        .extra
        .insert("index.blocks.write".to_owned(), Some("true".to_owned()));
    engine
        .update_settings("old_idx", block_write)
        .expect("block write");
    engine
        .clone_index("old_idx", "old_clone", b"")
        .expect("clone old_idx");

    drop(engine);
    let _ = std::fs::remove_dir_all(&dir);
}
