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
    assert!(
        err.to_string()
            .contains("No field mapping can be found for the field with name [missing_field]")
    );

    let mut relaxed = IndexSettings::new(1, 0);
    relaxed.extra.insert(
        "index.percolator.map_unmapped_fields_as_text".to_owned(),
        "true".to_owned(),
    );
    engine
        .prepare_document_with_settings("perc", &mapping, &relaxed, 0, doc)
        .expect("allowed when map_unmapped_fields_as_text is true");
}
