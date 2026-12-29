//! Regression tests for mapping schema, readback, compatibility, and error types (#103).

#![deny(unsafe_code)]

use quorix_common::{FieldType, IndexMapping, IndexUuid, QuorixError};
use quorix_index::{
    parse_create_index_mapping, parse_create_index_mapping_lenient, parse_mapping_body,
    parse_put_mapping_delta, parse_put_mapping_delta_with_knn, render_mapping_json,
    validate_similarity_settings,
};
use std::collections::BTreeMap;

#[test]
fn root_metadata_round_trip_and_legacy_serde_bytes() {
    let plain = parse_mapping_body("idx", br#"{"properties":{"k":{"type":"keyword"}}}"#).unwrap();
    let plain_bytes = serde_json::to_vec(&plain).unwrap();
    let plain_text = std::str::from_utf8(&plain_bytes).unwrap();
    for absent in [
        "dynamic_templates_explicit",
        "source_includes",
        "source_excludes",
        "field_names_enabled",
        "meta_json",
    ] {
        assert!(
            !plain_text.contains(absent),
            "unexpected {absent} in {plain_text}"
        );
    }

    let legacy_json = br#"{"version":1,"dynamic":"true","fields":{}}"#;
    let loaded: IndexMapping = serde_json::from_slice(legacy_json).unwrap();
    assert!(loaded.source_enabled);
    assert!(loaded.field_names_enabled);
    assert!(loaded.source_includes.is_empty());
    assert!(loaded.source_excludes.is_empty());
    assert!(!loaded.dynamic_templates_explicit);
    assert!(loaded.meta_json.is_none());

    let m = parse_create_index_mapping(
        "idx",
        br#"{
            "mappings": {
                "_source": {"includes": ["a*"], "excludes": ["b"]},
                "_field_names": {"enabled": false},
                "_meta": {"a": [1, {"b": null}]},
                "properties": {"k": {"type": "keyword"}}
            }
        }"#,
    )
    .unwrap();
    let rendered = render_mapping_json(&m).unwrap();
    let val: serde_json::Value = serde_json::from_str(&rendered).unwrap();
    assert_eq!(
        val["_source"],
        serde_json::json!({"includes": ["a*"], "excludes": ["b"]})
    );
    assert_eq!(val["_field_names"], serde_json::json!({"enabled": false}));
    assert_eq!(val["_meta"], serde_json::json!({"a": [1, {"b": null}]}));

    let re_json = serde_json::to_vec(&m).unwrap();
    let re_loaded: IndexMapping = serde_json::from_slice(&re_json).unwrap();
    assert_eq!(re_loaded, m);
}

#[test]
fn dynamic_templates_explicit_empty_placeholder_and_replace_on_update() {
    let empty = parse_mapping_body("idx", br#"{"dynamic_templates":[]}"#).unwrap();
    let rendered_empty = render_mapping_json(&empty).unwrap();
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&rendered_empty).unwrap()["dynamic_templates"],
        serde_json::json!([])
    );

    let tpl = parse_mapping_body(
        "idx",
        br#"{"dynamic_templates":[{"a":{"match_mapping_type":"string","mapping":{"type":"{dynamic_type}","analyzer":"{name}"}}}]}"#,
    )
    .unwrap();
    let rendered_tpl = render_mapping_json(&tpl).unwrap();
    let v: serde_json::Value = serde_json::from_str(&rendered_tpl).unwrap();
    assert_eq!(
        v["dynamic_templates"][0]["a"]["mapping"]["analyzer"],
        "{name}"
    );

    let uuid = IndexUuid::from_bytes([7; 16]);
    let delta = parse_put_mapping_delta("idx", uuid, &tpl, br#"{"dynamic_templates":[]}"#).unwrap();
    let root = delta.root.as_ref().expect("root update");
    assert_eq!(root.dynamic_templates.as_deref(), Some(&[][..]));
    assert_eq!(root.dynamic_templates_explicit, Some(true));
    let raw = delta.to_canonical_bytes().unwrap();
    let decoded = quorix_common::PutMappingDelta::from_canonical_bytes(&raw).unwrap();
    assert_eq!(decoded.root.unwrap().dynamic_templates_explicit, Some(true));
}

#[test]
fn field_names_locale_and_restricted_types() {
    let trailing = parse_mapping_body("idx", br#"{"properties":{"a.":{"type":"keyword"}}}"#)
        .expect("trailing dot stripped");
    assert_eq!(trailing.fields["a"].field_type, FieldType::Keyword);
    assert!(!trailing.fields.contains_key("a."));

    let nested_trailing = parse_mapping_body(
        "idx",
        br#"{"properties":{"a.b.":{"type":"keyword"},"c.":{"type":"object","properties":{"d..":{"type":"long"}}}}}"#,
    )
    .expect("nested trailing dots stripped");
    assert_eq!(
        nested_trailing.fields["a"].sub_fields["b"].field_type,
        FieldType::Keyword
    );
    assert_eq!(
        nested_trailing.fields["c"].sub_fields["d"].field_type,
        FieldType::Long
    );

    let from_tpl = quorix_index::parse_create_index_mapping_from_template(
        "idx",
        br#"{"mappings":{"properties":{"a.":{"type":"keyword"},"d":{"type":"derived"}}}}"#,
    )
    .expect("template trailing dot stripped while keeping legacy type");
    assert_eq!(from_tpl.fields["a"].field_type, FieldType::Keyword);
    assert_eq!(from_tpl.fields["d"].field_type, FieldType::Derived);

    for bad in [
        r#"{"properties":{".a":{"type":"keyword"}}}"#,
        r#"{"properties":{"a..b":{"type":"keyword"}}}"#,
    ] {
        match parse_mapping_body("idx", bad.as_bytes()).unwrap_err() {
            QuorixError::MapperParsing { reason, .. } => {
                assert_eq!(
                    reason,
                    "Failed to parse mapping [_doc]: name cannot be empty string"
                );
            }
            other => panic!("expected mapper_parsing_exception for {bad}, got {other:?}"),
        }
    }
    for dots_only in [".", ".."] {
        let body = format!(r#"{{"properties":{{"{dots_only}":{{"type":"keyword"}}}}}}"#);
        match parse_mapping_body("idx", body.as_bytes()).unwrap_err() {
            QuorixError::MapperParsing { reason, .. } => {
                assert_eq!(reason, format!("Invalid field name {dots_only}"));
            }
            other => panic!("expected Invalid field name for {dots_only}, got {other:?}"),
        }
    }

    let empty_base = parse_mapping_body("idx", br#"{}"#).unwrap();
    let uuid = IndexUuid::from_bytes([2; 16]);
    let put_ok = parse_put_mapping_delta(
        "idx",
        uuid,
        &empty_base,
        br#"{"properties":{"a.":{"type":"keyword"}}}"#,
    )
    .expect("put mapping strips trailing dot");
    assert_eq!(put_ok.groups[0].fields[0].name, "a");
    for bad in [
        r#"{"properties":{".a":{"type":"keyword"}}}"#,
        r#"{"properties":{"a..b":{"type":"keyword"}}}"#,
    ] {
        match parse_put_mapping_delta("idx", uuid, &empty_base, bad.as_bytes()).unwrap_err() {
            QuorixError::IllegalArgument { reason } => {
                assert_eq!(reason, "name cannot be empty string");
            }
            other => panic!("expected illegal_argument_exception for {bad}, got {other:?}"),
        }
    }

    let dyn_engine = quorix_index::MappingEngine::new();
    let dyn_doc = dyn_engine
        .prepare_document("idx", &empty_base, 0, br#"{"a.":1,"b.c.":2,"e..":3}"#)
        .expect("dynamic trailing dot");
    let delta = dyn_doc.discovered_delta.expect("discovered fields");
    assert!(
        delta
            .fields
            .iter()
            .any(|f| f.name == "a" && f.field_type == FieldType::Long)
    );
    assert!(
        delta
            .fields
            .iter()
            .any(|f| f.name == "e" && f.field_type == FieldType::Long)
    );
    let b = delta
        .fields
        .iter()
        .find(|f| f.name == "b")
        .expect("object b");
    assert_eq!(b.sub_fields["c"].field_type, FieldType::Long);
    for bad in [r#"{".a":1}"#, r#"{"a..b":1}"#] {
        match dyn_engine
            .prepare_document("idx", &empty_base, 0, bad.as_bytes())
            .unwrap_err()
        {
            QuorixError::MapperParsing {
                caused_by: Some(cause),
                ..
            } => {
                assert_eq!(cause.error_type, "illegal_argument_exception");
                assert!(
                    cause.reason.contains("makes object resolution ambiguous"),
                    "{}",
                    cause.reason
                );
            }
            other => panic!("expected ambiguous dot error for {bad}, got {other:?}"),
        }
    }
    match dyn_engine
        .prepare_document("idx", &empty_base, 0, br#"{".":1}"#)
        .unwrap_err()
    {
        QuorixError::MapperParsing {
            caused_by: Some(cause),
            ..
        } => assert_eq!(
            cause.reason,
            "field name cannot contain only the character [.]"
        ),
        other => panic!("expected dots-only error, got {other:?}"),
    }

    let mf = parse_mapping_body(
        "idx",
        br#"{"properties":{"a":{"type":"text","fields":{"":{"type":"keyword"}}}}}"#,
    )
    .unwrap();
    assert!(mf.fields["a"].sub_fields.contains_key(""));

    assert!(
        parse_mapping_body(
            "idx",
            br#"{"properties":{"d":{"type":"date","locale":"xx_YY"}}}"#
        )
        .is_err()
    );
    let ok_date = parse_mapping_body(
        "idx",
        br#"{"properties":{"d":{"type":"date","locale":"de_DE","print_format":"yyyy","skip_list":true},"tc":{"type":"token_count","analyzer":"standard","enable_position_increments":false,"skip_list":true}}}"#,
    )
    .unwrap();
    let v: serde_json::Value =
        serde_json::from_str(&render_mapping_json(&ok_date).unwrap()).unwrap();
    assert_eq!(v["properties"]["d"]["locale"], "de_DE");
    assert_eq!(v["properties"]["d"]["print_format"], "yyyy");
    assert_eq!(v["properties"]["d"]["skip_list"], true);
    assert_eq!(v["properties"]["tc"]["enable_position_increments"], false);
    assert_eq!(v["properties"]["tc"]["skip_list"], true);

    assert!(parse_mapping_body("idx", br#"{"properties":{"a":{"type":"derived"}}}"#).is_err());
    let sv_no_method =
        parse_mapping_body("idx", br#"{"properties":{"a":{"type":"sparse_vector"}}}"#).unwrap_err();
    assert!(
        sv_no_method
            .formatted_reason()
            .contains("[sparse_vector] requires [method] parameter"),
        "{sv_no_method:?}"
    );
    let sv = parse_create_index_mapping(
        "idx",
        br#"{
            "settings":{"index.sparse":true},
            "mappings":{"properties":{
                "a":{"type":"sparse_vector","method":{"name":"seismic","parameters":{"approximate_threshold":1}}},
                "b":{"type":"sparse_vector","method":{"name":"seismic"},"index":false,"doc_values":true,"store":true,"meta":{"k":"v"},"copy_to":"c","fields":{"raw":{"type":"keyword"}}},
                "n":{"type":"sparse_vector","method":{"name":"seismic","parameters":null}}
            }}
        }"#,
    )
    .unwrap();
    let sv_json: serde_json::Value =
        serde_json::from_str(&render_mapping_json(&sv).unwrap()).unwrap();
    assert_eq!(
        sv_json["properties"]["a"],
        serde_json::json!({"type":"sparse_vector","method":{"name":"seismic","parameters":{"approximate_threshold":1}}})
    );
    assert_eq!(
        sv_json["properties"]["b"],
        serde_json::json!({"type":"sparse_vector","method":{"name":"seismic","parameters":{}},"copy_to":["c"],"fields":{"raw":{"type":"keyword"}}})
    );
    assert_eq!(
        sv_json["properties"]["n"]["method"],
        serde_json::json!({"name":"seismic","parameters":null})
    );
    let sv_uuid = IndexUuid::from_bytes([7; 16]);
    assert!(
        parse_put_mapping_delta(
            "idx",
            sv_uuid,
            &sv,
            br#"{"properties":{"a":{"type":"sparse_vector","method":{"name":"seismic","parameters":{"approximate_threshold":1}}}}}"#,
        )
        .is_ok()
    );
    assert!(
        parse_put_mapping_delta(
            "idx",
            sv_uuid,
            &sv,
            br#"{"properties":{"a":{"type":"sparse_vector","method":{"name":"seismic","parameters":{"approximate_threshold":2}}}}}"#,
        )
        .is_err()
    );
    for bad in [
        r#"{"properties":{"a":{"type":"sparse_vector","term_vector":"yes","method":{"name":"seismic"}}}}"#,
        r#"{"properties":{"a":{"type":"sparse_vector","null_value":"x","method":{"name":"seismic"}}}}"#,
        r#"{"properties":{"a":{"type":"sparse_vector","method":{}}}}"#,
        r#"{"properties":{"a":{"type":"sparse_vector","method":"seismic"}}}"#,
        r#"{"properties":{"a":{"type":"sparse_vector","method":{"name":"bogus"}}}}"#,
        r#"{"properties":{"a":{"type":"sparse_vector","method":{"name":"seismic","foo":1}}}}"#,
        r#"{"properties":{"a":{"type":"sparse_vector","method":{"name":"seismic","engine":"faiss"}}}}"#,
        r#"{"properties":{"a":{"type":"sparse_vector","method":{"name":"seismic","engine":"native"}}}}"#,
        r#"{"properties":{"a":{"type":"sparse_vector","method":{"name":"seismic","parameters":{"bogus":1}}}}}"#,
        r#"{"properties":{"a":{"type":"sparse_vector","method":{"name":"seismic","parameters":{"approximate_threshold":-1}}}}}"#,
        r#"{"properties":{"a":{"type":"sparse_vector","method":{"name":"seismic","parameters":{"approximate_threshold":1.5}}}}}"#,
        r#"{"properties":{"a":{"type":"sparse_vector","method":{"name":"seismic","parameters":{"approximate_threshold":"10"}}}}}"#,
        r#"{"properties":{"a":{"type":"sparse_vector","method":{"name":"seismic","parameters":{"forward_index":"per_block"}}}}}"#,
        r#"{"properties":{"a":{"type":"sparse_vector","method":{"name":"seismic","parameters":{"clustering_batch_size":2}}}}}"#,
    ] {
        assert!(
            parse_mapping_body("idx", bad.as_bytes()).is_err(),
            "expected error for {bad}"
        );
    }

    assert!(
        parse_mapping_body(
            "idx",
            br#"{"properties":{"d1":{"type":"date","locale":"und"},"d2":{"type":"date","locale":"eng"},"tc":{"type":"token_count","analyzer":"standard","null_value":0},"xy":{"type":"xy_point","null_value":[1,2]}}}"#,
        )
        .is_ok()
    );
    for bad_loc in ["xx", "abcd"] {
        let body = format!(r#"{{"properties":{{"d":{{"type":"date","locale":"{bad_loc}"}}}}}}"#);
        assert!(parse_mapping_body("idx", body.as_bytes()).is_err());
    }

    let legacy = parse_create_index_mapping_lenient(
        "idx",
        br#"{"mappings":{"properties":{"d":{"type":"derived"},"s":{"type":"sparse_vector"}}}}"#,
    )
    .unwrap();
    assert_eq!(legacy.fields["d"].field_type, FieldType::Derived);
    assert_eq!(legacy.fields["s"].field_type, FieldType::SparseVector);
    let legacy_rendered: serde_json::Value =
        serde_json::from_str(&render_mapping_json(&legacy).unwrap()).unwrap();
    assert!(legacy_rendered["properties"].get("d").is_none());
    assert!(legacy_rendered["properties"]["s"].get("method").is_none());

    let no_script = parse_mapping_body("idx", br#"{"derived":{"d":{"type":"keyword"}}}"#).unwrap();
    assert_eq!(no_script.fields["d"].field_type, FieldType::Derived);
    let no_script_rendered: serde_json::Value =
        serde_json::from_str(&render_mapping_json(&no_script).unwrap()).unwrap();
    assert_eq!(no_script_rendered["derived"]["d"]["type"], "keyword");

    match parse_mapping_body("idx", br#"{"properties":{"s":{"type":"semantic"}}}"#).unwrap_err() {
        QuorixError::IllegalArgument { .. } => {}
        other => panic!("expected illegal_argument_exception, got {other:?}"),
    }
}

#[test]
fn semantic_mapping_validation_and_readback() {
    let m = parse_create_index_mapping(
        "idx",
        br#"{"mappings":{"properties":{
            "d":{"type":"semantic","model_id":"m1","search_model_id":"m2","dense_embedding_config":{"method":{"name":"hnsw","engine":"lucene"}}},
            "s":{"type":"semantic","model_id":"sp1","raw_field_type":"keyword","semantic_info_field_name":"s_info","chunking":[{"algorithm":"fixed_token_length","parameters":{"token_limit":4,"overlap_rate":0.25}},{"algorithm":"delimiter","parameters":{"delimiter":"|"}}],"sparse_encoding_config":{"prune_type":"top_k","prune_ratio":5},"skip_existing_embedding":false}
        }}}"#,
    )
    .unwrap();
    let v: serde_json::Value = serde_json::from_str(&render_mapping_json(&m).unwrap()).unwrap();
    assert_eq!(v["properties"]["d"]["type"], "semantic");
    assert_eq!(v["properties"]["d"]["raw_field_type"], "text");
    assert_eq!(v["properties"]["d"]["model_id"], "m1");
    assert_eq!(v["properties"]["d"]["search_model_id"], "m2");
    assert!(v["properties"]["d"].get("meta").is_none());
    assert_eq!(v["properties"]["s"]["raw_field_type"], "keyword");
    assert_eq!(v["properties"]["s"]["semantic_info_field_name"], "s_info");
    assert_eq!(v["properties"]["s"]["skip_existing_embedding"], false);
    assert_eq!(
        v["properties"]["s"]["sparse_encoding_config"]["prune_type"],
        "top_k"
    );

    // Reject missing/invalid semantic params.
    for bad in [
        r#"{"mappings":{"properties":{"a":{"type":"semantic","model_id":""}}}}"#,
        r#"{"mappings":{"properties":{"a":{"type":"semantic","model_id":123}}}}"#,
        r#"{"mappings":{"properties":{"a":{"type":"semantic","model_id":"m1","raw_field_type":"long"}}}}"#,
        r#"{"mappings":{"properties":{"a":{"type":"semantic","model_id":"m1","semantic_info_field_name":"bad.name"}}}}"#,
        r#"{"mappings":{"properties":{"a":{"type":"semantic","model_id":"m1","semantic_info_field_name":""}}}}"#,
        r#"{"mappings":{"properties":{"a":{"type":"semantic","model_id":"m1","search_model_id":"s1","semantic_field_search_analyzer":"standard"}}}}"#,
        r#"{"mappings":{"properties":{"a":{"type":"semantic","model_selection":{"language_option":"FRENCH","model_type":"DENSE"}}}}}"#,
        r#"{"mappings":{"properties":{"a":{"type":"semantic","model_selection":{"language_option":"ENGLISH","model_type":"HYBRID"}}}}}"#,
        r#"{"mappings":{"properties":{"a":{"type":"semantic","model_selection":{"language_option":"ENGLISH","extra":1}}}}}"#,
        r#"{"mappings":{"properties":{"a":{"type":"semantic","model_selection":"dense"}}}}"#,
        r#"{"mappings":{"properties":{"a":{"type":"semantic","model_id":"m1","skip_existing_embedding":"yes"}}}}"#,
        r#"{"mappings":{"properties":{"a":{"type":"semantic","model_id":"m1","chunking":[{"algorithm":"fixed_char_length","parameters":{"char_limit":0}}]}}}}"#,
        r#"{"mappings":{"properties":{"a":{"type":"semantic","model_id":"m1","chunking":[{"algorithm":"fixed_char_length","parameters":{"char_limit":5,"overlap_rate":0.6}}]}}}}"#,
        r#"{"mappings":{"properties":{"a":{"type":"semantic","model_id":"m1","chunking":[{"algorithm":"fixed_char_length","parameters":{"char_limit":5,"max_chunk_limit":0}}]}}}}"#,
        r#"{"mappings":{"properties":{"a":{"type":"semantic","model_id":"m1","dense_embedding_config":{"dimension":4}}}}}"#,
        r#"{"mappings":{"properties":{"a":{"type":"semantic","model_id":"m1","dense_embedding_config":{"data_type":"byte"}}}}}"#,
        r#"{"mappings":{"properties":{"a":{"type":"semantic","model_id":"m1","dense_embedding_config":{"space_type":"l2"}}}}}"#,
        r#"{"mappings":{"properties":{"a":{"type":"semantic","model_id":"m1","dense_embedding_config":{"method":{"space_type":"l2"}}}}}}"#,
        r#"{"mappings":{"properties":{"a":{"type":"semantic","model_id":"m1","sparse_encoding_config":{"prune_type":"top_k"}}}}}"#,
        r#"{"mappings":{"properties":{"a":{"type":"semantic","model_id":"m1","sparse_encoding_config":{"prune_ratio":0.2}}}}}"#,
        r#"{"mappings":{"properties":{"a":{"type":"semantic","model_id":"m1","sparse_encoding_config":{"prune_type":"none","prune_ratio":0.2}}}}}"#,
        r#"{"mappings":{"properties":{"a":{"type":"semantic","model_id":"m1","sparse_encoding_config":{"prune_type":"max_ratio","prune_ratio":1.0}}}}}"#,
        r#"{"mappings":{"properties":{"a":{"type":"semantic","model_id":"m1","sparse_encoding_config":{"extra":1}}}}}"#,
        r#"{"mappings":{"properties":{"a":{"type":"text","model_id":"m1"}}}}"#,
        r#"{"mappings":{"properties":{"a":{"type":"text","fields":{"sub":{"type":"semantic","model_id":"m1"}}}}}}"#,
    ] {
        assert!(
            parse_create_index_mapping("idx", bad.as_bytes()).is_err(),
            "expected error for {bad}"
        );
    }

    // Invalid skip_existing_embedding returns mapper_parsing_exception like OpenSearch 3.10.1.
    match parse_create_index_mapping(
        "idx",
        br#"{"mappings":{"properties":{"a":{"type":"semantic","model_id":"m1","skip_existing_embedding":"yes"}}}}"#,
    )
    .unwrap_err()
    {
        QuorixError::MapperParsing { reason, .. } => {
            assert!(
                reason.contains("Failed to parse value [yes] as only [true] or [false] are allowed."),
                "{reason}"
            );
        }
        other => panic!("expected mapper_parsing_exception, got {other:?}"),
    }

    // model_selection, skip_existing_embedding: true, and fixed_char_length parse and render back.
    let m_new = parse_create_index_mapping(
        "idx",
        br#"{"mappings":{"properties":{
            "ms":{"type":"semantic","model_id":"m1","model_selection":{"language_option":"english","model_type":"dense"},"skip_existing_embedding":true,"chunking":[{"algorithm":"fixed_char_length","parameters":{"char_limit":10,"overlap_rate":0.2,"max_chunk_limit":-1}}]},
            "ms_def":{"type":"semantic","model_selection":{}}
        }}}"#,
    )
    .unwrap();
    let v_new: serde_json::Value =
        serde_json::from_str(&render_mapping_json(&m_new).unwrap()).unwrap();
    assert_eq!(
        v_new["properties"]["ms"]["model_selection"],
        serde_json::json!({"language_option": "ENGLISH", "model_type": "DENSE"})
    );
    assert_eq!(v_new["properties"]["ms"]["skip_existing_embedding"], true);
    assert_eq!(
        v_new["properties"]["ms"]["chunking"][0]["algorithm"],
        "fixed_char_length"
    );
    assert_eq!(
        v_new["properties"]["ms_def"]["model_selection"],
        serde_json::json!({"language_option": "ENGLISH", "model_type": "SPARSE"})
    );

    // Updating model_id explicitly without model_selection clears stale model_selection.
    let delta = parse_put_mapping_delta_with_knn(
        "idx",
        IndexUuid::from_bytes([12; 16]),
        &m_new,
        br#"{"properties":{"ms_def":{"type":"semantic","model_id":"m2"}}}"#,
        true,
    )
    .unwrap();
    let mut updated = m_new.clone();
    for g in delta.groups {
        for f in g.fields {
            updated.fields.insert(f.name.clone(), f);
        }
    }
    let v_upd: serde_json::Value =
        serde_json::from_str(&render_mapping_json(&updated).unwrap()).unwrap();
    assert_eq!(v_upd["properties"]["ms_def"]["model_id"], "m2");
    assert!(
        v_upd["properties"]["ms_def"]
            .get("model_selection")
            .is_none(),
        "stale model_selection must be cleared on explicit model_id change: {v_upd}"
    );

    // Immutable parameters reject updates; model_id and search_model_id allow updates.
    let uuid = IndexUuid::from_bytes([11; 16]);
    for bad_update in [
        r#"{"properties":{"d":{"type":"semantic","model_id":"m1","raw_field_type":"keyword"}}}"#,
        r#"{"properties":{"d":{"type":"semantic","model_id":"m1","semantic_info_field_name":"other"}}}"#,
        r#"{"properties":{"d":{"type":"semantic","model_id":"m1","chunking":true}}}"#,
    ] {
        assert!(
            parse_put_mapping_delta_with_knn("idx", uuid, &m, bad_update.as_bytes(), true).is_err(),
            "expected immutable conflict for {bad_update}"
        );
    }
    assert!(
        parse_put_mapping_delta_with_knn(
            "idx",
            uuid,
            &m,
            br#"{"properties":{"d":{"type":"semantic","model_id":"m9","search_model_id":"m10"}}}"#,
            true,
        )
        .is_ok()
    );
}

#[test]
fn knn_readback_and_flat_validation() {
    assert!(
        parse_create_index_mapping(
            "idx",
            br#"{"mappings":{"properties":{"v":{"type":"knn_vector","dimension":20000}}}}"#
        )
        .is_ok()
    );
    for bad in [
        r#"{"mappings":{"properties":{"v":{"type":"knn_vector","dimension":3,"compression_level":"32x"}}}}"#,
        r#"{"mappings":{"properties":{"v":{"type":"knn_vector","dimension":3,"mode":"on_disk"}}}}"#,
        r#"{"mappings":{"properties":{"v":{"type":"knn_vector","dimension":3,"method":{"name":"hnsw","engine":"lucene","space_type":"l2","parameters":{"m":16,"ef_construction":100}}}}}}"#,
    ] {
        assert!(
            parse_create_index_mapping("idx", bad.as_bytes()).is_err(),
            "{bad}"
        );
    }

    let uuid = IndexUuid::from_bytes([9; 16]);
    let base = parse_mapping_body("idx", br#"{}"#).unwrap();
    assert!(
        parse_put_mapping_delta_with_knn(
            "idx",
            uuid,
            &base,
            br#"{"properties":{"v":{"type":"knn_vector","dimension":3,"mode":"on_disk"}}}"#,
            true,
        )
        .is_ok()
    );

    let m = parse_create_index_mapping(
        "idx",
        br#"{"mappings":{"properties":{
            "p":{"type":"knn_vector","dimension":3,"index":false},
            "b":{"type":"knn_vector","dimension":3,"data_type":"byte"},
            "bin":{"type":"knn_vector","dimension":8,"data_type":"binary"},
            "s":{"type":"knn_vector","dimension":3,"space_type":"l2"}
        }}}"#,
    )
    .unwrap();
    let v: serde_json::Value = serde_json::from_str(&render_mapping_json(&m).unwrap()).unwrap();
    assert!(v["properties"]["p"].get("space_type").is_none());
    assert!(v["properties"]["p"].get("index").is_none());
    assert_eq!(v["properties"]["p"]["doc_values"], true);
    assert_eq!(v["properties"]["b"]["data_type"], "BYTE");
    assert_eq!(v["properties"]["bin"]["data_type"], "BINARY");
    assert_eq!(v["properties"]["s"]["space_type"], "l2");
    assert_eq!(v["properties"]["s"]["doc_values"], true);
}

#[test]
fn readback_defaults_null_coercion_and_error_types() {
    let m = parse_mapping_body(
        "idx",
        br#"{"properties":{
            "ver":{"type":"version"},
            "c":{"type":"completion","doc_values":false,"index":false,"store":true},
            "dr":{"type":"date_range","doc_values":false},
            "gp":{"type":"geo_point","index":false,"null_value":"x"},
            "gp2":{"type":"geo_point","null_value":"1,2"},
            "gp3":{"type":"geo_point","null_value":{"lat":1,"lon":2}},
            "rf":{"type":"rank_feature","index":false,"store":true},
            "rfs":{"type":"rank_features","index":false,"store":true},
            "wc":{"type":"wildcard","index":false,"store":true},
            "t1":{"type":"text","search_analyzer":"keyword"},
            "t2":{"type":"text","search_quote_analyzer":"keyword"},
            "b":{"type":"boolean","null_value":"true"},
            "i":{"type":"integer","null_value":"5"},
            "k":{"type":"keyword","null_value":5,"ignore_above":-1}
        }}"#,
    )
    .unwrap();
    let v: serde_json::Value = serde_json::from_str(&render_mapping_json(&m).unwrap()).unwrap();
    assert_eq!(v["properties"]["ver"]["index"], true);
    assert!(v["properties"]["c"].get("doc_values").is_none());
    assert!(v["properties"]["c"].get("index").is_none());
    assert!(v["properties"]["c"].get("store").is_none());
    assert_eq!(v["properties"]["dr"]["doc_values"], false);
    assert!(v["properties"]["gp"].get("index").is_none());
    assert_eq!(
        v["properties"]["gp"]["null_value"],
        serde_json::json!({"lat": 0.0, "lon": 135.0})
    );
    assert_eq!(
        v["properties"]["gp2"]["null_value"],
        serde_json::json!({"lat": 1.0, "lon": 2.0})
    );
    assert_eq!(
        v["properties"]["gp3"]["null_value"],
        serde_json::json!({"lat": 1.0, "lon": 2.0})
    );
    assert!(v["properties"]["rf"].get("index").is_none());
    assert!(v["properties"]["rf"].get("store").is_none());
    assert!(v["properties"]["rfs"].get("index").is_none());
    assert!(v["properties"]["rfs"].get("store").is_none());
    assert!(v["properties"]["wc"].get("index").is_none());
    assert!(v["properties"]["wc"].get("store").is_none());
    assert_eq!(v["properties"]["t1"]["analyzer"], "default");
    assert_eq!(v["properties"]["t2"]["analyzer"], "default");
    assert_eq!(v["properties"]["b"]["null_value"], true);
    assert_eq!(v["properties"]["i"]["null_value"], 5);
    assert_eq!(v["properties"]["k"]["null_value"], "5");
    assert_eq!(v["properties"]["k"]["ignore_above"], -1);

    let err_empty =
        parse_put_mapping_delta("idx", IndexUuid::from_bytes([1; 16]), &m, b"").unwrap_err();
    assert!(matches!(err_empty, QuorixError::ParseException { .. }));
    let err_dyn = parse_put_mapping_delta(
        "idx",
        IndexUuid::from_bytes([1; 16]),
        &m,
        br#"{"dynamic":"nope"}"#,
    )
    .unwrap_err();
    let dyn_env = err_dyn.to_envelope().error;
    assert_eq!(dyn_env.error_type, "illegal_argument_exception");
    assert_eq!(
        dyn_env.reason,
        "Could not convert [dynamic.dynamic] to boolean"
    );
    assert_eq!(
        dyn_env
            .caused_by
            .as_deref()
            .map(|c| (c.error_type.as_str(), c.reason.as_str())),
        Some((
            "illegal_argument_exception",
            "Failed to parse value [nope] as only [true] or [false] are allowed."
        ))
    );
    let err_props = parse_put_mapping_delta(
        "idx",
        IndexUuid::from_bytes([1; 16]),
        &m,
        br#"{"properties":5}"#,
    )
    .unwrap_err();
    assert!(matches!(err_props, QuorixError::ParseException { .. }));
    let err_obj_prop = parse_create_index_mapping(
        "idx",
        br#"{"mappings":{"properties":{"a":{"type":"object","properties":{"b":5}}}}}"#,
    )
    .unwrap_err();
    assert!(matches!(err_obj_prop, QuorixError::IllegalArgument { .. }));
    let err_routing =
        parse_create_index_mapping("idx", br#"{"mappings":{"_routing":{"required":"x"}}}"#)
            .unwrap_err();
    assert!(matches!(err_routing, QuorixError::MapperParsing { .. }));
    let err_dot = parse_create_index_mapping(
        "idx",
        br#"{"mappings":{"properties":{"a":{"type":"keyword"},"a.b":{"type":"keyword"}}}}"#,
    )
    .unwrap_err();
    assert!(matches!(err_dot, QuorixError::MapperParsing { .. }));

    let mut sim = BTreeMap::new();
    sim.insert("index.similarity.s.type".to_owned(), "BM25".to_owned());
    sim.insert("index.similarity.s.k1".to_owned(), "x".to_owned());
    match validate_similarity_settings(&sim).unwrap_err() {
        QuorixError::Typed {
            caused_by: Some(cause),
            ..
        } => assert_eq!(cause.error_type, "number_format_exception"),
        other => panic!("expected number_format_exception cause, got {other:?}"),
    }
}

#[test]
fn lenient_mapping_opens_10x_derived_sparse_knn_trailing_dot_and_null_meta() {
    let stored = br#"{
        "mappings": {
            "properties": {
                "d": { "type": "derived" },
                "s": { "type": "sparse_vector" },
                "v": {
                    "type": "knn_vector",
                    "dimension": 20000,
                    "mode": "on_disk",
                    "method": { "name": "hnsw", "engine": "lucene", "space_type": "l2" }
                },
                "legacy_dot.": { "type": "keyword" },
                "ratio": {
                    "type": "double",
                    "null_value": 2.5,
                    "meta": { "__quorix_null_value_type": "float" }
                }
            }
        }
    }"#;
    let m = parse_create_index_mapping_lenient("legacy10x", stored).expect("lenient open");
    assert_eq!(m.fields["d"].field_type, FieldType::Derived);
    assert_eq!(m.fields["s"].field_type, FieldType::SparseVector);
    assert_eq!(m.fields["v"].field_type, FieldType::KnnVector);
    assert_eq!(m.fields["legacy_dot."].field_type, FieldType::Keyword);
    assert_eq!(
        m.get_field_path("legacy_dot.").map(|f| f.field_type),
        Some(FieldType::Keyword)
    );
    let engine = quorix_index::MappingEngine::new();
    let prepared = engine
        .prepare_document("legacy10x", &m, 0, br#"{"legacy_dot.":"v"}"#)
        .expect("legacy field remains writable");
    assert!(prepared.discovered_delta.is_none());
    assert!(
        prepared
            .fields
            .iter()
            .any(|f| f.field_name == "legacy_dot.")
    );
    assert_eq!(m.fields["ratio"].null_value.as_deref(), Some("2.5"));
    assert!(m.fields["ratio"].meta.is_none());

    let rendered = render_mapping_json(&m).expect("render");
    let v: serde_json::Value = serde_json::from_str(&rendered).expect("json");
    assert_eq!(v["properties"]["legacy_dot."]["type"], "keyword");
    assert_eq!(v["properties"]["ratio"]["null_value"], 2.5);
    assert!(v["properties"]["ratio"].get("meta").is_none());
}
