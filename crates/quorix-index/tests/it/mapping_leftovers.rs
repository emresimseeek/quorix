//! Tests for `disable_objects` (#43) and percolator unmapped field checks (#42).

use quorix_common::{IndexSettings, IndexUuid};
use quorix_index::{
    MappingEngine, parse_mapping_body, parse_put_mapping_delta, render_mapping_json,
};

#[test]
fn disable_objects_keeps_flat_fields_side_by_side_and_renders() {
    let mapping = parse_mapping_body(
        "flat",
        br#"{
            "disable_objects": true,
            "properties": {
                "a": { "type": "keyword" },
                "a.b": { "type": "keyword" }
            }
        }"#,
    )
    .expect("create mapping");
    assert!(mapping.disable_objects);
    assert!(mapping.fields.contains_key("a"));
    assert!(mapping.fields.contains_key("a.b"));
    assert!(mapping.get_field_path("a").is_some());
    assert!(mapping.get_field_path("a.b").is_some());

    let rendered = render_mapping_json(&mapping).expect("render");
    let json: serde_json::Value = serde_json::from_str(&rendered).expect("render json");
    assert_eq!(json["disable_objects"], true);
    assert!(json["properties"]["a"].is_object());
    assert!(json["properties"]["a.b"].is_object());
}

#[test]
fn disable_objects_rejects_nested_object_child_and_mutation() {
    let err = parse_mapping_body(
        "flat",
        br#"{
            "disable_objects": true,
            "properties": {
                "nested_obj": { "properties": { "x": { "type": "keyword" } } }
            }
        }"#,
    )
    .expect_err("nested object child must be rejected");
    assert!(
        err.to_string().contains(
            "Cannot add nested object field [nested_obj] when disable_objects is enabled"
        )
    );

    let mapping = parse_mapping_body(
        "flat",
        br#"{ "disable_objects": true, "properties": { "a": { "type": "keyword" } } }"#,
    )
    .expect("create mapping");
    let err = parse_put_mapping_delta(
        "flat",
        IndexUuid::from_bytes([0x43; 16]),
        &mapping,
        br#"{ "disable_objects": false }"#,
    )
    .expect_err("disable_objects must be immutable");
    assert!(
        err.to_string()
            .contains("Cannot update parameter [disable_objects] from [true] to [false]")
    );
}

#[test]
fn percolator_rejects_unmapped_fields_unless_setting_enabled() {
    let mapping = parse_mapping_body(
        "perc",
        br#"{
            "properties": {
                "query": { "type": "percolator" },
                "title": { "type": "text" }
            }
        }"#,
    )
    .expect("create mapping");
    let engine = MappingEngine::new();
    let doc = br#"{ "query": { "match": { "missing_field": "hello" } } }"#;

    let default_settings = IndexSettings::new(1, 0);
    let err = engine
        .prepare_document_with_settings("perc", &mapping, &default_settings, 0, doc)
        .expect_err("unmapped field must be rejected");
    let err_json = err.to_envelope().to_json_string().expect("error json");
    assert!(
        err_json.contains("No field mapping can be found for the field with name [missing_field]"),
        "got {err_json}"
    );

    let mut relaxed = IndexSettings::new(1, 0);
    relaxed.extra.insert(
        "index.percolator.map_unmapped_fields_as_text".to_owned(),
        "true".to_owned(),
    );
    engine
        .prepare_document_with_settings("perc", &mapping, &relaxed, 0, doc)
        .expect("allowed when map_unmapped_fields_as_text is true");

    // Replay / replicated write skips percolator validation even when the setting is off.
    MappingEngine::new()
        .with_validate_percolator(false)
        .prepare_document_with_settings("perc", &mapping, &default_settings, 0, doc)
        .expect("replayed record with unmapped percolator field must open");

    // Subfields of a flat_object are accepted by percolator validation.
    let flat_mapping = parse_mapping_body(
        "perc_flat",
        br#"{
            "properties": {
                "query": { "type": "percolator" },
                "labels": { "type": "flat_object" }
            }
        }"#,
    )
    .expect("create flat mapping");
    let flat_doc = br#"{ "query": { "term": { "labels.env": "prod" } } }"#;
    engine
        .prepare_document_with_settings("perc_flat", &flat_mapping, &default_settings, 0, flat_doc)
        .expect("flat_object subfield is accepted in percolator query");
}

#[test]
fn disable_objects_document_indexing_stages_flat_leaves() {
    let engine = MappingEngine::new();
    let settings = IndexSettings::new(1, 0);

    // Root disable_objects with dotted keys and real nested JSON objects.
    let root_mapping =
        parse_mapping_body("flat_root", br#"{ "disable_objects": true }"#).expect("root mapping");
    let prep = engine
        .prepare_document_with_settings(
            "flat_root",
            &root_mapping,
            &settings,
            0,
            br#"{ "a": "one", "a.b": "two", "nested": { "x": 1, "y": { "z": 2 } } }"#,
        )
        .expect("index doc with root disable_objects");
    let delta = prep.discovered_delta.expect("dynamic delta");
    let names: Vec<&str> = delta.fields.iter().map(|f| f.name.as_str()).collect();
    assert!(names.contains(&"a"), "got {names:?}");
    assert!(names.contains(&"a.b"), "got {names:?}");
    assert!(names.contains(&"nested.x"), "got {names:?}");
    assert!(names.contains(&"nested.y.z"), "got {names:?}");
    assert!(
        !names.contains(&"nested"),
        "must not stage intermediate object: {names:?}"
    );

    // Object-level disable_objects with strict and false dynamic modes.
    let strict_mapping = parse_mapping_body(
        "flat_strict",
        br#"{
            "properties": {
                "meta": {
                    "type": "object",
                    "disable_objects": true,
                    "dynamic": "strict",
                    "properties": {
                        "k.v": { "type": "keyword" }
                    }
                }
            }
        }"#,
    )
    .expect("strict mapping");
    engine
        .prepare_document_with_settings(
            "flat_strict",
            &strict_mapping,
            &settings,
            0,
            br#"{ "meta": { "k": { "v": "ok" } } }"#,
        )
        .expect("mapped flat leaf accepted under strict");
    engine
        .prepare_document_with_settings(
            "flat_strict",
            &strict_mapping,
            &settings,
            0,
            br#"{ "meta": { "other": { "x": 1 } } }"#,
        )
        .expect_err("unmapped flat leaf rejected under strict");
}

#[test]
fn disable_objects_survives_template_merges() {
    use quorix_common::{
        ClusterStateDelta, ComponentTemplate, IndexTemplate, LegacyIndexTemplate,
        LocalWalMetadataStore, MetadataStore, TemplateBody,
    };
    use quorix_index::{merge_create_index_body, parse_create_index_mapping, resolve_template};

    let store = LocalWalMetadataStore::in_memory(IndexUuid::from_bytes([0x41; 16]), "cluster-a");

    store
        .apply_delta_sync(ClusterStateDelta::PutComponentTemplate(ComponentTemplate {
            name: "flat-base".to_owned(),
            template: TemplateBody {
                settings_json: None,
                mappings_json: Some(
                    r#"{"disable_objects":true,"properties":{"a.b":{"type":"keyword"}}}"#
                        .to_owned(),
                ),
                aliases: Default::default(),
            },
            version: None,
            meta_json: None,
            allow_auto_create: None,
        }))
        .expect("put component template");

    store
        .apply_delta_sync(ClusterStateDelta::PutIndexTemplate(IndexTemplate {
            name: "comp-idx".to_owned(),
            index_patterns: vec!["flat-*".to_owned()],
            composed_of: vec!["flat-base".to_owned()],
            priority: 10,
            version: None,
            allow_auto_create: None,
            template: TemplateBody {
                settings_json: None,
                mappings_json: Some(r#"{"properties":{"c.d":{"type":"long"}}}"#.to_owned()),
                aliases: Default::default(),
            },
            data_stream: None,
            meta_json: None,
        }))
        .expect("put composable template");

    store
        .apply_delta_sync(ClusterStateDelta::PutLegacyTemplate(LegacyIndexTemplate {
            name: "legacy-low".to_owned(),
            index_patterns: vec!["leg-*".to_owned()],
            order: 1,
            version: None,
            settings_json: None,
            mappings_json: Some(
                r#"{"disable_objects":true,"properties":{"x.y":{"type":"keyword"}}}"#.to_owned(),
            ),
            aliases: Default::default(),
        }))
        .expect("put legacy low");

    store
        .apply_delta_sync(ClusterStateDelta::PutLegacyTemplate(LegacyIndexTemplate {
            name: "legacy-high".to_owned(),
            index_patterns: vec!["leg-*".to_owned()],
            order: 2,
            version: None,
            settings_json: None,
            mappings_json: Some(r#"{"properties":{"z.w":{"type":"long"}}}"#.to_owned()),
            aliases: Default::default(),
        }))
        .expect("put legacy high");

    let state = store.current_state();

    let comp_resolved = resolve_template(&state, "flat-1").expect("resolve composable");
    let comp_body = merge_create_index_body(
        &comp_resolved,
        br#"{"mappings":{"properties":{"e.f":{"type":"keyword"}}}}"#,
    )
    .expect("merge composable body");
    let comp_mapping =
        parse_create_index_mapping("flat-1", &comp_body).expect("parse composable mapping");
    assert!(comp_mapping.disable_objects);
    assert!(comp_mapping.fields.contains_key("a.b"));
    assert!(comp_mapping.fields.contains_key("c.d"));
    assert!(comp_mapping.fields.contains_key("e.f"));

    let leg_resolved = resolve_template(&state, "leg-1").expect("resolve legacy");
    let leg_body = merge_create_index_body(&leg_resolved, b"{}").expect("merge legacy body");
    let leg_mapping = parse_create_index_mapping("leg-1", &leg_body).expect("parse legacy mapping");
    assert!(leg_mapping.disable_objects);
    assert!(leg_mapping.fields.contains_key("x.y"));
    assert!(leg_mapping.fields.contains_key("z.w"));
}

#[test]
fn disable_objects_survives_metadata_reload_and_put_mapping() {
    use quorix_common::{ClusterStateDelta, LocalWalMetadataStore, MetadataStore};

    let dir = std::env::temp_dir().join(format!(
        "quorix-disable-objects-reload-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    let cluster_uuid = IndexUuid::from_bytes([0x42; 16]);
    let uuid = IndexUuid::from_bytes([0x44; 16]);
    {
        let store =
            LocalWalMetadataStore::open(&dir, cluster_uuid, "cluster-b").expect("open store");
        let mapping = parse_mapping_body(
            "flat-reload",
            br#"{ "disable_objects": true, "properties": { "a.b": { "type": "keyword" } } }"#,
        )
        .expect("parse mapping");
        store
            .apply_delta_sync(ClusterStateDelta::CreateIndex {
                uuid,
                name: "flat-reload".to_owned(),
                settings: IndexSettings::new(1, 0),
                mapping,
                shards: Vec::new(),
                primary_terms: Vec::new(),
            })
            .expect("create index");
        let existing = store
            .current_state()
            .index_by_uuid(&uuid)
            .expect("index")
            .mapping
            .clone();
        let delta = parse_put_mapping_delta(
            "flat-reload",
            uuid,
            &existing,
            br#"{ "properties": { "c.d": { "type": "long" } } }"#,
        )
        .expect("put mapping delta");
        store
            .apply_delta_sync(ClusterStateDelta::PutMappingDelta(delta))
            .expect("apply put mapping");
    }

    let reopened =
        LocalWalMetadataStore::open(&dir, cluster_uuid, "cluster-b").expect("reopen store");
    let state = reopened.current_state();
    let meta = state.index_by_uuid(&uuid).expect("reloaded index");
    assert!(meta.mapping.disable_objects);
    assert!(meta.mapping.fields.contains_key("a.b"));
    assert!(meta.mapping.fields.contains_key("c.d"));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn mapping_flags_written_as_text_are_read() {
    let body = br#"{"mappings":{"date_detection":"false","properties":{
        "k":{"type":"keyword","doc_values":"false","store":"true"},
        "d":{"type":"date","ignore_malformed":"true"},
        "n":{"type":"integer","coerce":"false"}}}}"#;
    quorix_index::parse_create_index_mapping("i", body).expect("text flags");
    for value in [r#""False""#, r#""yes""#, "0"] {
        let body = format!(
            r#"{{"mappings":{{"properties":{{"k":{{"type":"keyword","doc_values":{value}}}}}}}}}"#
        );
        quorix_index::parse_create_index_mapping("i", body.as_bytes()).expect_err(value);
    }
}
