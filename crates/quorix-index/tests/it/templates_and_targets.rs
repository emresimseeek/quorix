//! Tests for composable `_index_template`, `_component_template`, legacy `_template`
//! precedence/merging and deterministic target resolution.

#![deny(unsafe_code)]

use std::collections::BTreeMap;

use quorix_common::{
    AliasAction, AliasDefinition, ClusterStateDelta, ComponentTemplate, DataStreamSpec,
    IndexSettings, IndexTemplate, IndexUuid, LegacyIndexTemplate, LocalWalMetadataStore,
    QuorixError, TemplateBody, patterns_overlap, wildcard_match,
};
use quorix_index::{
    TargetOptions, merge_create_index_body, resolve_delete_targets, resolve_targets,
    resolve_template,
};
use serde_json::{Value, json};

fn make_store() -> LocalWalMetadataStore {
    LocalWalMetadataStore::in_memory(IndexUuid::from_bytes([7u8; 16]), "test-cluster")
}

#[test]
fn wildcard_and_overlap_are_exact() {
    assert!(wildcard_match("logs-*", "logs-2026-01"));
    assert!(wildcard_match("*", "anything"));
    assert!(wildcard_match("a*b*c", "axxxbyyyc"));
    assert!(!wildcard_match("logs-*", "metrics-2026"));

    assert!(patterns_overlap("logs-*", "logs-2026-*"));
    assert!(patterns_overlap("a*b", "*b"));
    assert!(patterns_overlap("logs-*", "*-app"));
    assert!(!patterns_overlap("logs-*", "metrics-*"));
    assert!(!patterns_overlap("a*x", "a*y"));
}

#[test]
fn component_composed_of_order_and_inline_override() {
    let store = make_store();
    store
        .apply_delta_sync(ClusterStateDelta::PutComponentTemplate(ComponentTemplate {
            name: "comp-base".to_owned(),
            template: TemplateBody {
                settings_json: Some(
                    json!({"number_of_shards": 2, "refresh_interval": "5s"}).to_string(),
                ),
                mappings_json: Some(
                    json!({"properties": {"host": {"type": "keyword"}, "msg": {"type": "text"}}})
                        .to_string(),
                ),
                aliases: BTreeMap::from([("all-logs".to_owned(), AliasDefinition::default())]),
            },
            version: Some(1),
            meta_json: None,
            allow_auto_create: Some(true),
        }))
        .unwrap();

    store
        .apply_delta_sync(ClusterStateDelta::PutComponentTemplate(ComponentTemplate {
            name: "comp-override".to_owned(),
            template: TemplateBody {
                settings_json: Some(json!({"number_of_shards": 4}).to_string()),
                mappings_json: Some(
                    json!({"properties": {"level": {"type": "keyword"}}}).to_string(),
                ),
                aliases: BTreeMap::new(),
            },
            version: Some(2),
            meta_json: None,
            allow_auto_create: None,
        }))
        .unwrap();

    store
        .apply_delta_sync(ClusterStateDelta::PutIndexTemplate(IndexTemplate {
            name: "logs-tpl".to_owned(),
            index_patterns: vec!["logs-*".to_owned()],
            priority: 100,
            composed_of: vec!["comp-base".to_owned(), "comp-override".to_owned()],
            template: TemplateBody {
                settings_json: Some(json!({"refresh_interval": "1s"}).to_string()),
                mappings_json: Some(
                    json!({"properties": {"service": {"type": "keyword"}}}).to_string(),
                ),
                aliases: BTreeMap::new(),
            },
            version: Some(3),
            meta_json: Some(json!({"owner": "platform"}).to_string()),
            allow_auto_create: Some(false),
            data_stream: Some(DataStreamSpec {
                hidden: true,
                allow_custom_routing: false,
                timestamp_field: Some("@timestamp".to_owned()),
            }),
        }))
        .unwrap();

    let state = store.metadata_store_state();
    let resolved = resolve_template(&state, "logs-2026").expect("should match");
    assert_eq!(resolved.source_name.as_deref(), Some("logs-tpl"));
    assert!(!resolved.allow_auto_create);
    assert!(resolved.data_stream.as_ref().unwrap().hidden);

    let settings: Value = serde_json::from_str(resolved.settings_json.as_deref().unwrap()).unwrap();
    assert_eq!(settings["number_of_shards"], 4); // comp-override beat comp-base
    assert_eq!(settings["refresh_interval"], "1s"); // inline beat comp-base

    let mappings: Value = serde_json::from_str(resolved.mappings_json.as_deref().unwrap()).unwrap();
    assert_eq!(mappings["properties"]["host"]["type"], "keyword");
    assert_eq!(mappings["properties"]["level"]["type"], "keyword");
    assert_eq!(mappings["properties"]["service"]["type"], "keyword");

    // Explicit create body overrides resolved template values.
    let merged =
        merge_create_index_body(&resolved, br#"{"settings":{"number_of_shards":1}}"#).unwrap();
    let merged_val: Value = serde_json::from_slice(&merged).unwrap();
    assert_eq!(merged_val["settings"]["number_of_shards"], 1);
    assert_eq!(merged_val["settings"]["refresh_interval"], "1s");
}

#[test]
fn delete_component_in_use_and_same_priority_overlap_rejected() {
    let store = make_store();
    store
        .apply_delta_sync(ClusterStateDelta::PutComponentTemplate(ComponentTemplate {
            name: "shared".to_owned(),
            template: TemplateBody::default(),
            version: None,
            meta_json: None,
            allow_auto_create: None,
        }))
        .unwrap();

    // Missing component template rejected.
    let missing_err = store
        .apply_delta_sync(ClusterStateDelta::PutIndexTemplate(IndexTemplate {
            name: "bad".to_owned(),
            index_patterns: vec!["x-*".to_owned()],
            priority: 1,
            composed_of: vec!["does-not-exist".to_owned()],
            template: TemplateBody::default(),
            version: None,
            meta_json: None,
            allow_auto_create: None,
            data_stream: None,
        }))
        .unwrap_err();
    assert!(matches!(missing_err, QuorixError::IllegalArgument { .. }));

    // Valid composable template referencing `shared`.
    store
        .apply_delta_sync(ClusterStateDelta::PutIndexTemplate(IndexTemplate {
            name: "tpl-a".to_owned(),
            index_patterns: vec!["logs-*".to_owned()],
            priority: 50,
            composed_of: vec!["shared".to_owned()],
            template: TemplateBody::default(),
            version: None,
            meta_json: None,
            allow_auto_create: None,
            data_stream: None,
        }))
        .unwrap();

    // Deleting `shared` while in use must fail.
    let del_err = store
        .apply_delta_sync(ClusterStateDelta::DeleteComponentTemplate {
            name: "shared".to_owned(),
        })
        .unwrap_err();
    assert!(matches!(del_err, QuorixError::IllegalArgument { .. }));

    // Overlapping pattern with same priority must fail.
    let overlap_err = store
        .apply_delta_sync(ClusterStateDelta::PutIndexTemplate(IndexTemplate {
            name: "tpl-b".to_owned(),
            index_patterns: vec!["logs-2026-*".to_owned()],
            priority: 50,
            composed_of: vec![],
            template: TemplateBody::default(),
            version: None,
            meta_json: None,
            allow_auto_create: None,
            data_stream: None,
        }))
        .unwrap_err();
    assert!(matches!(overlap_err, QuorixError::IllegalArgument { .. }));

    // Updating the same template name with the same priority succeeds.
    store
        .apply_delta_sync(ClusterStateDelta::PutIndexTemplate(IndexTemplate {
            name: "tpl-a".to_owned(),
            index_patterns: vec!["logs-*".to_owned()],
            priority: 50,
            composed_of: vec!["shared".to_owned()],
            template: TemplateBody {
                settings_json: Some(json!({"number_of_replicas": 0}).to_string()),
                ..TemplateBody::default()
            },
            version: Some(2),
            meta_json: None,
            allow_auto_create: None,
            data_stream: None,
        }))
        .unwrap();
}

#[test]
fn legacy_fallback_merges_by_ascending_order_and_loses_to_composable() {
    let store = make_store();
    store
        .apply_delta_sync(ClusterStateDelta::PutLegacyTemplate(LegacyIndexTemplate {
            name: "legacy-low".to_owned(),
            index_patterns: vec!["app-*".to_owned()],
            order: 1,
            settings_json: Some(
                json!({"number_of_shards": 2, "number_of_replicas": 2}).to_string(),
            ),
            mappings_json: None,
            aliases: BTreeMap::new(),
            version: None,
        }))
        .unwrap();
    store
        .apply_delta_sync(ClusterStateDelta::PutLegacyTemplate(LegacyIndexTemplate {
            name: "legacy-high".to_owned(),
            index_patterns: vec!["app-api-*".to_owned()],
            order: 10,
            settings_json: Some(json!({"number_of_replicas": 0}).to_string()),
            mappings_json: None,
            aliases: BTreeMap::new(),
            version: None,
        }))
        .unwrap();

    let state = store.metadata_store_state();
    let resolved = resolve_template(&state, "app-api-v1").unwrap();
    assert!(resolved.source_name.is_none());
    assert_eq!(resolved.matched_legacy, vec!["legacy-low", "legacy-high"]);
    let settings: Value = serde_json::from_str(resolved.settings_json.as_deref().unwrap()).unwrap();
    assert_eq!(settings["number_of_shards"], 2);
    assert_eq!(settings["number_of_replicas"], 0);

    // Add a composable template; it MUST win exclusively over legacy templates.
    store
        .apply_delta_sync(ClusterStateDelta::PutIndexTemplate(IndexTemplate {
            name: "composable-app".to_owned(),
            index_patterns: vec!["app-*".to_owned()],
            priority: 1,
            composed_of: vec![],
            template: TemplateBody {
                settings_json: Some(json!({"number_of_shards": 5}).to_string()),
                ..TemplateBody::default()
            },
            version: None,
            meta_json: None,
            allow_auto_create: None,
            data_stream: None,
        }))
        .unwrap();

    let state = store.metadata_store_state();
    let resolved = resolve_template(&state, "app-api-v1").unwrap();
    assert_eq!(resolved.source_name.as_deref(), Some("composable-app"));
    assert!(resolved.matched_legacy.is_empty());
    let settings: Value = serde_json::from_str(resolved.settings_json.as_deref().unwrap()).unwrap();
    assert_eq!(settings["number_of_shards"], 5);
    assert!(settings.get("number_of_replicas").is_none());
}

#[test]
fn target_resolution_handles_wildcards_exclusions_meta_and_aliases() {
    let store = make_store();
    for (i, name) in ["logs-a", "logs-b", "secret-1", "metrics-1"]
        .iter()
        .enumerate()
    {
        store
            .apply_delta_sync(ClusterStateDelta::CreateIndex {
                uuid: IndexUuid::from_bytes([i as u8 + 10; 16]),
                name: (*name).to_owned(),
                settings: IndexSettings::new(1, 0),
                mapping: Default::default(),
                shards: Vec::new(),
            })
            .unwrap();
    }
    store
        .apply_delta_sync(ClusterStateDelta::UpdateAliases {
            actions: vec![
                AliasAction::Add {
                    index: "logs-a".to_owned(),
                    alias: "prod-logs".to_owned(),
                    definition: AliasDefinition {
                        filter: Some(r#"{"term":{"env":"prod"}}"#.to_owned()),
                        ..AliasDefinition::default()
                    },
                },
                AliasAction::Add {
                    index: "logs-b".to_owned(),
                    alias: "prod-logs".to_owned(),
                    definition: AliasDefinition {
                        filter: Some(r#"{"term":{"env":"eu"}}"#.to_owned()),
                        ..AliasDefinition::default()
                    },
                },
            ],
        })
        .unwrap();

    let state = store.metadata_store_state();

    let all = resolve_targets(&state, Some("_all"), TargetOptions::default()).unwrap();
    assert_eq!(
        all.indices,
        vec!["logs-a", "logs-b", "metrics-1", "secret-1"]
    );

    let none = resolve_targets(&state, Some("_none"), TargetOptions::default()).unwrap();
    assert!(none.indices.is_empty());

    let excluded = resolve_targets(&state, Some("*,-secret-*"), TargetOptions::default()).unwrap();
    assert_eq!(excluded.indices, vec!["logs-a", "logs-b", "metrics-1"]);

    let alias = resolve_targets(&state, Some("prod-logs"), TargetOptions::default()).unwrap();
    assert_eq!(alias.indices, vec!["logs-a", "logs-b"]);
    assert_eq!(
        alias.filters_for("logs-a"),
        &[r#"{"term":{"env":"prod"}}"#.to_owned()]
    );
    assert_eq!(
        alias.filters_for("logs-b"),
        &[r#"{"term":{"env":"eu"}}"#.to_owned()]
    );

    let missing_err = resolve_targets(&state, Some("missing"), TargetOptions::default());
    assert!(matches!(
        missing_err,
        Err(QuorixError::IndexNotFound { .. })
    ));

    let ignored = resolve_targets(
        &state,
        Some("missing,logs-a"),
        TargetOptions {
            ignore_unavailable: true,
            allow_no_indices: true,
        },
    )
    .unwrap();
    assert_eq!(ignored.indices, vec!["logs-a"]);

    check_delete_targets(&state);

    let no_match_err = resolve_targets(
        &state,
        Some("nope-*"),
        TargetOptions {
            ignore_unavailable: false,
            allow_no_indices: false,
        },
    );
    assert!(matches!(
        no_match_err,
        Err(QuorixError::IndexNotFound { .. })
    ));
}

/// A request that deletes indices never reaches an index through an alias.
fn check_delete_targets(state: &quorix_common::ClusterState) {
    let options = |ignore_unavailable, allow_no_indices| TargetOptions {
        ignore_unavailable,
        allow_no_indices,
    };
    let deleted = |expr, opts| resolve_delete_targets(state, expr, opts);
    let default = options(false, true);

    for expr in ["prod-logs", "metrics-1,prod-logs"] {
        let err = deleted(expr, default).expect_err("alias").to_string();
        assert!(err.contains("[prod-logs] matches an alias"), "{err}");
    }
    let ignored = deleted("prod-logs,metrics-1", options(true, true)).expect("ignored");
    assert_eq!(ignored, ["metrics-1"]);
    assert!(deleted("prod-*", default).expect("pattern").is_empty());
    assert!(deleted("prod-*,metrics-1", options(false, false)).is_err());
    assert!(deleted("missing,metrics-1", default).is_err());
    let rest = deleted("*,-logs-*", default).expect("exclusion");
    assert_eq!(rest, ["metrics-1", "secret-1"]);
}

trait StoreStateExt {
    fn metadata_store_state(&self) -> std::sync::Arc<quorix_common::ClusterState>;
}

impl StoreStateExt for LocalWalMetadataStore {
    fn metadata_store_state(&self) -> std::sync::Arc<quorix_common::ClusterState> {
        quorix_common::MetadataStore::current_state(self)
    }
}
