//! Integration tests for data stream backing index naming, rollover condition evaluation,
//! target expansion across backing indices, and WAL restart recovery.

#![deny(unsafe_code)]
#![cfg(not(miri))]

use std::sync::Arc;

use quorix_common::{
    ClusterStateDelta, DataStreamMetadata, DataStreamSpec, IndexMapping, IndexSettings,
    IndexTemplate, IndexUuid, LocalWalMetadataStore, MetadataStore, QuorixError, TemplateBody,
};
use quorix_index::{
    RolloverConditions, RolloverIndexStats, TargetOptions, evaluate_rollover_conditions,
    format_backing_index_name, format_rollover_alias_index_name, parse_byte_size,
    parse_duration_ms, resolve_targets, validate_data_stream_template,
};

#[test]
fn backing_index_naming_uses_six_digit_generation() {
    // 2026-12-19T00:00:00Z = 1_797_638_400_000 ms
    let ts_ms = 1_797_638_400_000_i64;
    assert_eq!(
        format_backing_index_name("logs-app", ts_ms, 1),
        ".ds-logs-app-000001"
    );
    assert_eq!(
        format_backing_index_name("logs-app", ts_ms, 42),
        ".ds-logs-app-000042"
    );
    assert_eq!(
        format_backing_index_name("metrics", 0, 1),
        ".ds-metrics-000001"
    );
    assert_eq!(
        format_rollover_alias_index_name("logs-000001").expect("increment"),
        "logs-000002"
    );
    assert_eq!(
        format_rollover_alias_index_name("logs-999999").expect("increment"),
        "logs-1000000"
    );
    assert!(format_rollover_alias_index_name("logs-no-digits").is_err());
}

#[test]
fn rollover_conditions_evaluate_all_thresholds() {
    let conditions = RolloverConditions {
        max_age: Some(("1h".to_owned(), parse_duration_ms("1h").expect("1h"))),
        max_docs: Some(100),
        max_size: Some(("1mb".to_owned(), parse_byte_size("1mb").expect("1mb"))),
        max_primary_shard_size: Some((
            "512kb".to_owned(),
            parse_byte_size("512kb").expect("512kb"),
        )),
    };

    let below = RolloverIndexStats {
        age_ms: 10_000,
        docs: 50,
        size_bytes: 100_000,
        max_primary_shard_size_bytes: 100_000,
    };
    let res_below = evaluate_rollover_conditions(&conditions, &below);
    assert!(!res_below.should_rollover);
    assert_eq!(res_below.conditions.get("[max_age: 1h]"), Some(&false));
    assert_eq!(res_below.conditions.get("[max_docs: 100]"), Some(&false));
    assert_eq!(res_below.conditions.get("[max_size: 1mb]"), Some(&false));
    assert_eq!(
        res_below.conditions.get("[max_primary_shard_size: 512kb]"),
        Some(&false)
    );

    let hit_docs = RolloverIndexStats { docs: 100, ..below };
    let res_docs = evaluate_rollover_conditions(&conditions, &hit_docs);
    assert!(res_docs.should_rollover);
    assert_eq!(res_docs.conditions.get("[max_docs: 100]"), Some(&true));

    let hit_shard = RolloverIndexStats {
        max_primary_shard_size_bytes: 512 * 1024,
        ..below
    };
    let res_shard = evaluate_rollover_conditions(&conditions, &hit_shard);
    assert!(res_shard.should_rollover);
    assert_eq!(
        res_shard.conditions.get("[max_primary_shard_size: 512kb]"),
        Some(&true)
    );

    let empty = RolloverConditions::default();
    assert!(evaluate_rollover_conditions(&empty, &below).should_rollover);
}

#[test]
fn template_validation_requires_composable_data_stream_block() {
    let store = LocalWalMetadataStore::in_memory(IndexUuid::from_bytes([1u8; 16]), "ds-test");
    let err = validate_data_stream_template(&store.current_state(), "logs-missing")
        .expect_err("missing template");
    assert_eq!(err.status_code(), 400);
    assert_eq!(err.error_type(), "illegal_argument_exception");

    store
        .apply_delta_sync(ClusterStateDelta::PutIndexTemplate(IndexTemplate {
            name: "plain-tpl".to_owned(),
            index_patterns: vec!["plain-*".to_owned()],
            priority: 100,
            composed_of: Vec::new(),
            template: TemplateBody::default(),
            version: None,
            meta_json: None,
            allow_auto_create: None,
            data_stream: None,
        }))
        .expect("put plain tpl");
    let err = validate_data_stream_template(&store.current_state(), "plain-1")
        .expect_err("template lacks data_stream");
    assert_eq!(err.status_code(), 400);

    store
        .apply_delta_sync(ClusterStateDelta::PutIndexTemplate(IndexTemplate {
            name: "ds-tpl".to_owned(),
            index_patterns: vec!["logs-*".to_owned()],
            priority: 200,
            composed_of: Vec::new(),
            template: TemplateBody::default(),
            version: None,
            meta_json: None,
            allow_auto_create: None,
            data_stream: Some(DataStreamSpec {
                hidden: false,
                allow_custom_routing: false,
                timestamp_field: Some("@timestamp".to_owned()),
            }),
        }))
        .expect("put ds tpl");
    let (resolved, spec) =
        validate_data_stream_template(&store.current_state(), "logs-prod").expect("valid ds tpl");
    assert_eq!(resolved.source_name.as_deref(), Some("ds-tpl"));
    assert_eq!(spec.timestamp_field.as_deref(), Some("@timestamp"));
}

#[test]
fn target_expansion_and_wal_restart_recovery() {
    let dir = std::env::temp_dir().join(format!("quorix-ds-wal-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir");
    let wal_path = dir.join("meta.wal");
    let uuid = IndexUuid::from_bytes([7u8; 16]);

    let backing_1 = ".ds-logs-app-000001".to_owned();
    let backing_2 = ".ds-logs-app-000002".to_owned();

    {
        let store = LocalWalMetadataStore::open(&wal_path, uuid, "ds-wal").expect("open wal");
        let ds_meta = DataStreamMetadata {
            name: "logs-app".to_owned(),
            timestamp_field: "@timestamp".to_owned(),
            generation: 1,
            backing_indices: vec![backing_1.clone()],
            template: "ds-tpl".to_owned(),
            hidden: false,
            allow_custom_routing: false,
            created_at_ms: 1_797_638_400_000,
        };
        store
            .apply_delta_sync(ClusterStateDelta::CreateDataStream {
                data_stream: ds_meta,
                backing_uuid: IndexUuid::from_bytes([10u8; 16]),
                settings: IndexSettings::new(1, 0),
                mapping: IndexMapping::new(),
                shards: Vec::new(),
                primary_terms: Vec::new(),
            })
            .expect("create ds");

        // Stale generation rollover rejected.
        let stale = store
            .apply_delta_sync(ClusterStateDelta::RolloverDataStream {
                name: "logs-app".to_owned(),
                expected_generation: 99,
                new_backing_index: backing_2.clone(),
                new_backing_uuid: IndexUuid::from_bytes([11u8; 16]),
                settings: IndexSettings::new(1, 0),
                mapping: IndexMapping::new(),
                shards: Vec::new(),
                primary_terms: Vec::new(),
            })
            .expect_err("stale gen");
        assert!(stale.is_retryable());
        assert_eq!(stale.status_code(), 409);
        assert!(matches!(stale, QuorixError::StaleWriteIndex { .. }));

        // Cannot directly delete active write backing index.
        let del_err = store
            .apply_delta_sync(ClusterStateDelta::DeleteIndex {
                index_uuid: IndexUuid::from_bytes([10u8; 16]),
            })
            .expect_err("forbid delete write backing index");
        assert_eq!(del_err.status_code(), 400);

        // Valid rollover advances generation to 2.
        store
            .apply_delta_sync(ClusterStateDelta::RolloverDataStream {
                name: "logs-app".to_owned(),
                expected_generation: 1,
                new_backing_index: backing_2.clone(),
                new_backing_uuid: IndexUuid::from_bytes([11u8; 16]),
                settings: IndexSettings::new(1, 0),
                mapping: IndexMapping::new(),
                shards: Vec::new(),
                primary_terms: Vec::new(),
            })
            .expect("rollover ds");
    }

    // Reopen WAL and verify exact recovery + target expansion.
    let reopened =
        Arc::new(LocalWalMetadataStore::open(&wal_path, uuid, "ds-wal").expect("reopen"));
    let state = reopened.current_state();
    let ds = state.data_stream("logs-app").expect("ds recovered");
    assert_eq!(ds.generation, 2);
    assert_eq!(
        ds.backing_indices,
        vec![backing_1.clone(), backing_2.clone()]
    );

    let exact = resolve_targets(&state, Some("logs-app"), TargetOptions::default())
        .expect("exact ds resolve");
    assert_eq!(exact.indices, vec![backing_1.clone(), backing_2.clone()]);

    let wild = resolve_targets(&state, Some("logs-*"), TargetOptions::default())
        .expect("wildcard ds resolve");
    assert_eq!(wild.indices, vec![backing_1, backing_2]);
    let _ = std::fs::remove_dir_all(&dir);
}
