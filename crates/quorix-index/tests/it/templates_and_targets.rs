//! Tests for composable `_index_template`, `_component_template`, legacy `_template`
//! precedence/merging and deterministic target resolution.

#![deny(unsafe_code)]

use std::collections::BTreeMap;

use quorix_common::{
    AliasAction, AliasDefinition, ClusterStateDelta, ComponentTemplate, DataStreamSpec,
    IndexSettings, IndexTemplate, IndexUuid, LegacyIndexTemplate, LocalWalMetadataStore,
    MetadataStore, QuorixError, TemplateBody, patterns_overlap, wildcard_match,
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
    assert_eq!(settings["index"]["number_of_shards"], 4); // comp-override beat comp-base
    assert_eq!(settings["index"]["refresh_interval"], "1s"); // inline beat comp-base

    let mappings: Value = serde_json::from_str(resolved.mappings_json.as_deref().unwrap()).unwrap();
    assert_eq!(mappings["properties"]["host"]["type"], "keyword");
    assert_eq!(mappings["properties"]["level"]["type"], "keyword");
    assert_eq!(mappings["properties"]["service"]["type"], "keyword");

    // Explicit create body overrides resolved template values.
    let merged =
        merge_create_index_body(&resolved, br#"{"settings":{"number_of_shards":1}}"#).unwrap();
    let merged_val: Value = serde_json::from_slice(&merged).unwrap();
    assert_eq!(merged_val["settings"]["index"]["number_of_shards"], 1);
    assert_eq!(merged_val["settings"]["index"]["refresh_interval"], "1s");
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
    assert_eq!(settings["index"]["number_of_shards"], 2);
    assert_eq!(settings["index"]["number_of_replicas"], 0);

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
    assert_eq!(settings["index"]["number_of_shards"], 5);
    assert!(settings["index"].get("number_of_replicas").is_none());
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
                primary_terms: Vec::new(),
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

fn indices_store(names: &[&str], hidden: &[&str]) -> LocalWalMetadataStore {
    let store = make_store();
    for (i, name) in names.iter().enumerate() {
        let mut settings = IndexSettings::new(1, 0);
        if hidden.contains(name) {
            settings
                .extra
                .insert("index.hidden".to_owned(), "true".to_owned());
        }
        store
            .apply_delta_sync(ClusterStateDelta::CreateIndex {
                uuid: IndexUuid::from_bytes([i as u8 + 40; 16]),
                name: (*name).to_owned(),
                settings,
                mapping: Default::default(),
                shards: Vec::new(),
                primary_terms: Vec::new(),
            })
            .unwrap();
    }
    store
}

#[test]
fn expand_wildcards_hides_hidden_indices_unless_asked() {
    let store = indices_store(&["logs-1", "logs-2", ".logs-hidden"], &[".logs-hidden"]);
    let state = store.current_state();
    let open = quorix_index::IndicesOptions::strict_expand_open();
    let all = quorix_index::IndicesOptions {
        expand_hidden: true,
        ..open
    };

    let names = |expr: &str, opts| quorix_index::resolve_indices_with(&state, Some(expr), &opts);
    assert_eq!(names("*", open).unwrap(), ["logs-1", "logs-2"]);
    assert_eq!(
        names("*", all).unwrap(),
        [".logs-hidden", "logs-1", "logs-2"]
    );
    // A dotted pattern reaches the hidden index; a name given as is always does.
    assert_eq!(names(".logs-*", open).unwrap(), [".logs-hidden"]);
    assert_eq!(names(".logs-hidden", open).unwrap(), [".logs-hidden"]);
}

#[test]
fn wildcard_exclusion_and_missing_names_follow_the_options() {
    let store = indices_store(&["a1", "a2", "b1"], &[]);
    let state = store.current_state();
    let strict = quorix_index::IndicesOptions::strict_expand_open();
    let lenient = quorix_index::IndicesOptions {
        ignore_unavailable: true,
        ..strict
    };

    assert_eq!(
        quorix_index::resolve_indices_with(&state, Some("a*,-a2"), &strict).unwrap(),
        ["a1"]
    );
    assert!(quorix_index::resolve_indices_with(&state, Some("a1,missing"), &strict).is_err());
    assert_eq!(
        quorix_index::resolve_indices_with(&state, Some("a1,missing"), &lenient).unwrap(),
        ["a1"]
    );
    let none = quorix_index::IndicesOptions {
        allow_no_indices: false,
        ..strict
    };
    assert!(quorix_index::resolve_indices_with(&state, Some("zzz*"), &none).is_err());
    assert!(
        quorix_index::resolve_indices_with(&state, Some("zzz*"), &strict)
            .unwrap()
            .is_empty()
    );
}

#[test]
fn index_settings_flatten_and_nest_round_trip() {
    let nested = json!({"index": {"merge": {"scheduler": {"max_merge_count": 4}}}, "number_of_replicas": "0"});
    let flat = quorix_index::flatten_index_settings(nested.as_object().unwrap());
    assert_eq!(flat["index.merge.scheduler.max_merge_count"], json!(4));
    assert_eq!(flat["index.number_of_replicas"], json!("0"));
    let back = quorix_index::nest_settings(&flat);
    assert_eq!(
        back["index"]["merge"]["scheduler"]["max_merge_count"],
        json!(4)
    );
}

#[test]
fn template_patterns_overlap_by_their_shortest_name() {
    let set = |p: &[&str]| p.iter().map(|s| (*s).to_owned()).collect::<Vec<_>>();
    assert!(quorix_common::patterns_actually_overlap(
        &set(&["foo*"]),
        &set(&["foo-*"])
    ));
    assert!(quorix_common::patterns_actually_overlap(
        &set(&["bar-*"]),
        &set(&["*"])
    ));
    assert!(!quorix_common::patterns_actually_overlap(
        &set(&["logs-*"]),
        &set(&["metrics-*"])
    ));
}

#[test]
fn all_in_a_list_expands_and_takes_exclusions() {
    let store = indices_store(&["a1", "a2", "b1"], &[]);
    let state = store.current_state();
    let strict = quorix_index::IndicesOptions::strict_expand_open();
    assert_eq!(
        quorix_index::resolve_indices_with(&state, Some("_all,-a*"), &strict).unwrap(),
        ["b1"]
    );
    assert_eq!(
        quorix_index::resolve_indices_with(&state, Some("a1,_all"), &strict).unwrap(),
        ["a1", "a2", "b1"]
    );
}

#[test]
fn aliases_with_bad_names_are_refused_and_upper_case_is_fine() {
    let store = indices_store(&["a1"], &[]);
    let add = |alias: &str| {
        store.apply_delta_sync(ClusterStateDelta::UpdateAliases {
            actions: vec![AliasAction::Add {
                index: "a1".to_owned(),
                alias: alias.to_owned(),
                definition: AliasDefinition::default(),
            }],
        })
    };
    assert!(add("Upper").is_ok());
    for bad in ["_x", "-x", "a,b", "a b", "a#b", "a:b", "wild*", "a/b", ""] {
        assert!(add(bad).is_err(), "alias name [{bad}] must be refused");
    }
}

#[test]
fn a_template_used_by_a_data_stream_cannot_be_deleted() {
    let store = make_store();
    let template = |name: &str, patterns: &[&str], data_stream: Option<DataStreamSpec>| {
        ClusterStateDelta::PutIndexTemplate(IndexTemplate {
            name: name.to_owned(),
            index_patterns: patterns.iter().map(|p| (*p).to_owned()).collect(),
            priority: 200,
            composed_of: Vec::new(),
            template: TemplateBody::default(),
            version: None,
            meta_json: None,
            allow_auto_create: None,
            data_stream,
        })
    };
    store
        .apply_delta_sync(template(
            "ds-template",
            &["ds-*"],
            Some(DataStreamSpec::default()),
        ))
        .unwrap();
    store
        .apply_delta_sync(ClusterStateDelta::CreateDataStream {
            data_stream: quorix_common::DataStreamMetadata {
                name: "ds-one".to_owned(),
                timestamp_field: "@timestamp".to_owned(),
                generation: 1,
                backing_indices: vec![".ds-ds-one-000001".to_owned()],
                template: "ds-template".to_owned(),
                hidden: false,
                allow_custom_routing: false,
                created_at_ms: 0,
            },
            backing_uuid: IndexUuid::from_bytes([10u8; 16]),
            settings: IndexSettings::new(1, 0),
            mapping: Default::default(),
            shards: Vec::new(),
            primary_terms: Vec::new(),
        })
        .unwrap();
    let delete = ClusterStateDelta::DeleteIndexTemplate {
        name: "ds-template".to_owned(),
    };
    let err = store.apply_delta_sync(delete).unwrap_err();
    assert!(
        err.to_string()
            .contains("in use by a data streams [ds-one]")
    );

    // A template without patterns is accepted, as OpenSearch does.
    store
        .apply_delta_sync(template("empty", &[], None))
        .unwrap();
}

#[test]
fn dynamic_templates_merge_v2_and_v1_order() {
    let store = make_store();
    store
        .apply_delta_sync(ClusterStateDelta::PutComponentTemplate(ComponentTemplate {
            name: "c1".to_owned(),
            template: TemplateBody {
                settings_json: None,
                mappings_json: Some(
                    json!({"dynamic_templates": [
                        {"a": {"match": "a1*", "mapping": {"type": "keyword"}}},
                        {"b": {"match": "b1*", "mapping": {"type": "text"}}}
                    ]})
                    .to_string(),
                ),
                aliases: BTreeMap::new(),
            },
            version: None,
            meta_json: None,
            allow_auto_create: None,
        }))
        .unwrap();
    store
        .apply_delta_sync(ClusterStateDelta::PutComponentTemplate(ComponentTemplate {
            name: "c2".to_owned(),
            template: TemplateBody {
                settings_json: None,
                mappings_json: Some(
                    json!({"dynamic_templates": [
                        {"b": {"match": "b2*", "mapping": {"type": "long"}}},
                        {"c": {"match": "c1*", "mapping": {"type": "date"}}}
                    ]})
                    .to_string(),
                ),
                aliases: BTreeMap::new(),
            },
            version: None,
            meta_json: None,
            allow_auto_create: None,
        }))
        .unwrap();
    store
        .apply_delta_sync(ClusterStateDelta::PutIndexTemplate(IndexTemplate {
            name: "v2".to_owned(),
            index_patterns: vec!["v2-*".to_owned()],
            priority: 100,
            composed_of: vec!["c1".to_owned(), "c2".to_owned()],
            template: TemplateBody {
                settings_json: None,
                mappings_json: Some(
                    json!({"dynamic_templates": [
                        {"a": {"match": "a2*", "mapping": {"type": "boolean"}}},
                        {"d": {"match": "d1*", "mapping": {"type": "object", "dynamic": true}}}
                    ]})
                    .to_string(),
                ),
                aliases: BTreeMap::new(),
            },
            version: None,
            meta_json: None,
            allow_auto_create: None,
            data_stream: None,
        }))
        .unwrap();

    let state = store.metadata_store_state();
    let v2 = resolve_template(&state, "v2-idx").expect("v2 match");
    let merged_bytes = merge_create_index_body(
        &v2,
        br#"{"mappings":{"dynamic_templates":[{"c":{"match":"c2*","mapping":{"type":"double"}}},{"e":{"match":"e1*","mapping":{"type":"integer"}}}]}}"#,
    )
    .unwrap();
    let merged: Value = serde_json::from_slice(&merged_bytes).unwrap();
    assert_eq!(
        merged["mappings"]["dynamic_templates"],
        json!([
            {"a": {"match": "a2*", "mapping": {"type": "boolean"}}},
            {"b": {"match": "b2*", "mapping": {"type": "long"}}},
            {"c": {"match": "c2*", "mapping": {"type": "double"}}},
            {"d": {"match": "d1*", "mapping": {"type": "object", "dynamic": true}}},
            {"e": {"match": "e1*", "mapping": {"type": "integer"}}}
        ])
    );
    let empty_req =
        merge_create_index_body(&v2, br#"{"mappings":{"dynamic_templates":[]}}"#).unwrap();
    let empty_val: Value = serde_json::from_slice(&empty_req).unwrap();
    assert_eq!(
        empty_val["mappings"]["dynamic_templates"]
            .as_array()
            .unwrap()
            .len(),
        4
    );

    // Legacy v1 templates merge descending by order with mergeDefaults; request stays first.
    store
        .apply_delta_sync(ClusterStateDelta::PutLegacyTemplate(LegacyIndexTemplate {
            name: "leg-low".to_owned(),
            index_patterns: vec!["v1-*".to_owned()],
            order: 1,
            settings_json: None,
            mappings_json: Some(
                json!({"dynamic_templates": [
                    {"a": {"match": "a1*", "unmatch": "au*", "mapping": {"type": "keyword", "ignore_above": 64}}},
                    {"b": {"match": "b1*", "mapping": {"type": "text"}}}
                ]})
                .to_string(),
            ),
            aliases: BTreeMap::new(),
            version: None,
        }))
        .unwrap();
    store
        .apply_delta_sync(ClusterStateDelta::PutLegacyTemplate(LegacyIndexTemplate {
            name: "leg-high".to_owned(),
            index_patterns: vec!["v1-*".to_owned()],
            order: 10,
            settings_json: None,
            mappings_json: Some(
                json!({"dynamic_templates": [
                    {"b": {"match": "b2*", "mapping": {"type": "long"}}},
                    {"c": {"match": "c1*", "mapping": {"type": "date"}}}
                ]})
                .to_string(),
            ),
            aliases: BTreeMap::new(),
            version: None,
        }))
        .unwrap();

    let state = store.metadata_store_state();
    let v1 = resolve_template(&state, "v1-idx").expect("v1 match");
    let v1_bytes = merge_create_index_body(
        &v1,
        br#"{"mappings":{"dynamic_templates":[{"a":{"match":"a_req*","mapping":{"type":"boolean"}}},{"d":{"match":"d1*","mapping":{"type":"double"}}}]}}"#,
    )
    .unwrap();
    let v1_val: Value = serde_json::from_slice(&v1_bytes).unwrap();
    assert_eq!(
        v1_val["mappings"]["dynamic_templates"],
        json!([
            {"a": {"match": "a_req*", "unmatch": "au*", "mapping": {"type": "boolean", "ignore_above": 64}}},
            {"d": {"match": "d1*", "mapping": {"type": "double"}}},
            {"b": {"match": "b2*", "mapping": {"type": "long"}}},
            {"c": {"match": "c1*", "mapping": {"type": "date"}}}
        ])
    );
}
