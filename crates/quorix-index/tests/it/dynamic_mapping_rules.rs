//! Comprehensive tests for dynamic mapping rules:
//! `dynamic_templates`, `date_detection`, `dynamic_date_formats`, `numeric_detection`,
//! arbitrary multi-fields, `copy_to` (single/multi-target & cycle-safe), `ignore_above`,
//! `ignore_malformed`, `coerce`, `null_value`, `index.mapping.depth.limit`, and canonical
//! sorted `PutMappingDelta` serialization.

#![deny(unsafe_code)]

use std::borrow::Cow;

use quorix_common::{
    DocMappingGroup, FieldMapping, FieldType, IndexSettings, IndexUuid, PutMappingDelta,
    QuorixError,
};
use quorix_index::{MappedValue, MappingEngine, parse_mapping_body, render_mapping_json};

#[test]
fn logstash_ecs_dynamic_templates_first_match_and_placeholders() {
    let mapping_json = r#"{
        "dynamic_templates": [
            {
                "strings_ignore_secret": {
                    "match_mapping_type": "string",
                    "match_pattern": "regex",
                    "match": "^secret_.*",
                    "mapping": {
                        "type": "keyword",
                        "index": false,
                        "doc_values": false
                    }
                }
            },
            {
                "labels_as_keyword": {
                    "path_match": "labels.*",
                    "path_unmatch": "labels.note",
                    "match_mapping_type": "string",
                    "mapping": {
                        "type": "keyword",
                        "ignore_above": 128,
                        "copy_to": "{name}_all"
                    }
                }
            },
            {
                "strings_as_text_with_raw": {
                    "match_mapping_type": "string",
                    "unmatch": "*_id",
                    "mapping": {
                        "type": "text",
                        "analyzer": "standard",
                        "fields": {
                            "raw": {
                                "type": "keyword",
                                "ignore_above": 64
                            }
                        }
                    }
                }
            },
            {
                "dynamic_type_inherit": {
                    "match_mapping_type": "*",
                    "mapping": {
                        "type": "{dynamic_type}"
                    }
                }
            }
        ]
    }"#;

    let mapping = parse_mapping_body("ecs-logs", mapping_json.as_bytes()).expect("parse templates");
    assert_eq!(mapping.dynamic_templates.len(), 4);

    // Round-trip render & reparse preserves templates including `{dynamic_type}`
    let rendered = render_mapping_json(&mapping).expect("render");
    assert!(rendered.contains("\"{dynamic_type}\""));
    let reparsed = parse_mapping_body("ecs-logs", rendered.as_bytes()).expect("reparse");
    assert_eq!(reparsed.dynamic_templates, mapping.dynamic_templates);

    let doc = br#"{
        "secret_token": "abc-123",
        "labels": {
            "env": "prod",
            "note": "hello world"
        },
        "user_id": "u-99",
        "count": 42
    }"#;

    let engine = MappingEngine::new();
    let prep = engine
        .prepare_document("ecs-logs", &mapping, 0, doc)
        .expect("prepare");
    let group = prep.discovered_delta.expect("delta");

    let by_name = |name: &str| group.fields.iter().find(|f| f.name == name);

    // 1. Regex first-match wins: `secret_token` -> keyword, index: false
    let secret = by_name("secret_token").expect("secret_token");
    assert_eq!(secret.field_type, FieldType::Keyword);
    assert!(!secret.indexed);
    assert!(
        !prep.fields.iter().any(|f| f.field_name == "secret_token"),
        "index: false should not emit term"
    );

    // 2. path_match + path_unmatch + `{name}` substitution in `copy_to`
    let labels = by_name("labels").expect("labels");
    let env = labels.sub_fields.get("env").expect("labels.env");
    assert_eq!(env.field_type, FieldType::Keyword);
    assert_eq!(env.ignore_above, Some(128));
    assert_eq!(env.copy_to, vec!["env_all".to_owned()]);
    // Unmapped `env_all` is dynamically registered through `strings_as_text_with_raw`,
    // matching OpenSearch 3.10.1.
    let env_all = by_name("env_all").expect("env_all");
    assert_eq!(env_all.field_type, FieldType::Text);
    assert_eq!(
        env_all.sub_fields.get("raw").map(|f| f.field_type),
        Some(FieldType::Keyword)
    );
    assert!(
        prep.fields
            .iter()
            .any(|f| f.field_name == "env_all"
                && f.value == MappedValue::Text(Cow::Borrowed("prod")))
    );
    assert!(
        prep.fields.iter().any(|f| f.field_name == "env_all.raw"
            && f.value == MappedValue::Keyword(Cow::Borrowed("prod")))
    );

    // `labels.note` excluded by `path_unmatch`, falls through to `strings_as_text_with_raw`
    let note = labels.sub_fields.get("note").expect("labels.note");
    assert_eq!(note.field_type, FieldType::Text);
    assert!(note.sub_fields.contains_key("raw"));

    // 3. `user_id` excluded by `unmatch: *_id`, falls through to `{dynamic_type}` -> Text
    let user_id = by_name("user_id").expect("user_id");
    assert_eq!(user_id.field_type, FieldType::Text);

    // 4. `count` matches `{dynamic_type}` -> Long
    let count = by_name("count").expect("count");
    assert_eq!(count.field_type, FieldType::Long);
}

#[test]
fn date_detection_custom_formats_and_numeric_detection() {
    let engine = MappingEngine::new();

    // date_detection: false keeps ISO date as text+keyword
    let no_date_mapping = parse_mapping_body(
        "logs",
        br#"{"date_detection": false, "numeric_detection": true}"#,
    )
    .expect("parse");
    let prep = engine
        .prepare_document(
            "logs",
            &no_date_mapping,
            0,
            br#"{"ts": "2026-12-19T00:00:00Z", "num_i": "123", "num_f": "4.5"}"#,
        )
        .expect("prepare");
    let delta = prep.discovered_delta.expect("delta");
    let ts = delta.fields.iter().find(|f| f.name == "ts").expect("ts");
    assert_eq!(ts.field_type, FieldType::Text);
    let num_i = delta
        .fields
        .iter()
        .find(|f| f.name == "num_i")
        .expect("num_i");
    assert_eq!(num_i.field_type, FieldType::Long);
    let num_f = delta
        .fields
        .iter()
        .find(|f| f.name == "num_f")
        .expect("num_f");
    assert_eq!(num_f.field_type, FieldType::Float);

    // Custom dynamic_date_formats
    let custom_date_mapping = parse_mapping_body(
        "logs",
        br#"{"dynamic_date_formats": ["MM/dd/yyyy", "yyyyMMdd"]}"#,
    )
    .expect("parse");
    let prep2 = engine
        .prepare_document(
            "logs",
            &custom_date_mapping,
            0,
            br#"{"us_date": "12/19/2026", "compact": "20261219", "iso": "2026-12-19"}"#,
        )
        .expect("prepare");
    let d2 = prep2.discovered_delta.expect("delta");
    assert_eq!(
        d2.fields
            .iter()
            .find(|f| f.name == "us_date")
            .map(|f| f.field_type),
        Some(FieldType::Date)
    );
    assert_eq!(
        d2.fields
            .iter()
            .find(|f| f.name == "compact")
            .map(|f| f.field_type),
        Some(FieldType::Date)
    );
    assert_eq!(
        d2.fields
            .iter()
            .find(|f| f.name == "iso")
            .map(|f| f.field_type),
        Some(FieldType::Text)
    );
}

#[test]
fn multi_fields_copy_to_single_multi_and_cycle_safe() {
    let mapping = parse_mapping_body(
        "users",
        br#"{
            "properties": {
                "first_name": {
                    "type": "text",
                    "copy_to": "full_name",
                    "fields": {
                        "raw": { "type": "keyword", "ignore_above": 10 },
                        "search": { "type": "text", "analyzer": "standard" }
                    }
                },
                "last_name": {
                    "type": "text",
                    "copy_to": ["full_name", "display_name"]
                },
                "loop_a": { "type": "keyword", "copy_to": "loop_b" },
                "loop_b": { "type": "keyword", "copy_to": "loop_a" },
                "full_name": { "type": "text" },
                "display_name": { "type": "keyword" }
            }
        }"#,
    )
    .expect("parse");

    let doc = br#"{
        "first_name": "Ada",
        "last_name": "Lovelace",
        "loop_a": "x",
        "loop_b": "y"
    }"#;
    let prep = MappingEngine::new()
        .prepare_document("users", &mapping, 0, doc)
        .expect("prepare");

    let full_name_vals: Vec<_> = prep
        .fields
        .iter()
        .filter(|f| f.field_name == "full_name")
        .map(|f| &f.value)
        .collect();
    assert_eq!(
        full_name_vals,
        vec![
            &MappedValue::Text(Cow::Borrowed("Ada")),
            &MappedValue::Text(Cow::Borrowed("Lovelace")),
        ]
    );
    assert!(prep.fields.iter().any(|f| {
        f.field_name == "display_name" && f.value == MappedValue::Keyword(Cow::Borrowed("Lovelace"))
    }));
    assert!(prep.fields.iter().any(|f| f.field_name == "first_name.raw"));
    assert!(
        prep.fields
            .iter()
            .any(|f| f.field_name == "first_name.search")
    );

    // Cycle terminates with one copy each.
    let loop_a_count = prep
        .fields
        .iter()
        .filter(|f| f.field_name == "loop_a")
        .count();
    let loop_b_count = prep
        .fields
        .iter()
        .filter(|f| f.field_name == "loop_b")
        .count();
    assert_eq!(loop_a_count, 2);
    assert_eq!(loop_b_count, 2);
}

#[test]
fn ignore_malformed_coerce_ignore_above_and_null_value() {
    let mapping = parse_mapping_body(
        "events",
        br#"{
            "properties": {
                "count": { "type": "long" },
                "strict_count": { "type": "long", "coerce": false },
                "ip": { "type": "ip" },
                "geo": { "type": "geo_point" },
                "flag": { "type": "boolean" },
                "blob": { "type": "binary" },
                "when": { "type": "date" },
                "tag": { "type": "keyword", "ignore_above": 5, "null_value": "MISSING" },
                "ok": { "type": "keyword" }
            }
        }"#,
    )
    .expect("parse");

    let engine = MappingEngine::new();

    // Index default ignore_malformed: true skips all malformed fields while keeping valid sibling `ok`.
    let mut permissive = IndexSettings::new(1, 0);
    permissive.ignore_malformed = true;
    let bad_doc = br#"{
        "count": "not-a-num",
        "strict_count": "42",
        "ip": "999.999.999.999",
        "geo": "95.0,10.0",
        "flag": "maybe",
        "blob": "!!!not-base64!!!",
        "when": "not-a-date",
        "tag": "toolongvalue",
        "ok": "kept"
    }"#;
    let prep = engine
        .prepare_document_with_settings("events", &mapping, &permissive, 0, bad_doc)
        .expect("permissive prepare");
    let non_ignored: Vec<_> = prep
        .fields
        .iter()
        .filter(|f| f.field_name != "_ignored")
        .collect();
    // A latitude outside of the range wraps around instead of being left out.
    let kept: Vec<_> = non_ignored
        .iter()
        .map(|f| (f.field_name.as_str(), f.value.clone()))
        .collect();
    assert_eq!(
        kept,
        [
            ("geo", MappedValue::Keyword(Cow::Borrowed("85,-170"))),
            ("ok", MappedValue::Keyword(Cow::Borrowed("kept"))),
        ]
    );
    let mut ignored: Vec<_> = prep
        .fields
        .iter()
        .filter(|f| f.field_name == "_ignored")
        .map(|f| match &f.value {
            MappedValue::Keyword(s) => s.as_ref(),
            other => panic!("expected keyword _ignored value, got {other:?}"),
        })
        .collect();
    ignored.sort_unstable();
    assert_eq!(ignored, vec!["count", "flag", "ip", "strict_count", "when"]);

    // Index default coerce: false rejects "42" -> long when ignore_malformed is false.
    let mut strict_coerce = IndexSettings::new(1, 0);
    strict_coerce.coerce = false;
    let err = engine
        .prepare_document_with_settings(
            "events",
            &mapping,
            &strict_coerce,
            0,
            br#"{"count": "42"}"#,
        )
        .expect_err("coerce: false must reject string-to-long");
    let QuorixError::MapperParsing {
        caused_by: Some(cause),
        ..
    } = err
    else {
        panic!("unexpected error {err}");
    };
    assert_eq!(cause.reason, "Long value passed as String");

    // Explicit null triggers null_value substitution.
    let null_prep = engine
        .prepare_document("events", &mapping, 0, br#"{"tag": null, "ok": "yes"}"#)
        .expect("null_value");
    assert!(null_prep.fields.iter().any(|f| {
        f.field_name == "tag" && f.value == MappedValue::Keyword(Cow::Borrowed("MISSING"))
    }));
}

#[test]
fn mapping_depth_limit_and_canonical_put_mapping_delta() {
    let mapping = parse_mapping_body("deep", br#"{}"#).expect("parse");
    let mut settings = IndexSettings::new(1, 0);
    settings.mapping_depth_limit = 3;

    let engine = MappingEngine::new();
    // Depth 3 succeeds: a (1) -> b (2) -> c (3)
    assert!(
        engine
            .prepare_document_with_settings(
                "deep",
                &mapping,
                &settings,
                0,
                br#"{"a":{"b":{"c":1}}}"#,
            )
            .is_ok()
    );
    // Depth 4 fails: a (1) -> b (2) -> c (3) -> d (4)
    let err = engine
        .prepare_document_with_settings(
            "deep",
            &mapping,
            &settings,
            0,
            br#"{"a":{"b":{"c":{"d":1}}}}"#,
        )
        .expect_err("depth 4 must exceed limit 3");
    assert!(err.to_string().contains("depth [3]"));

    // Canonical sorted PutMappingDelta bytes independent of input order.
    let uuid = IndexUuid::from_bytes([7u8; 16]);
    let f_z = FieldMapping::new("z_field", FieldType::Keyword).with_copy_to(vec!["all".to_owned()]);
    let f_a = FieldMapping::new("a_field", FieldType::Long).with_ignore_malformed(true);

    let d1 = PutMappingDelta::new(
        uuid,
        vec![DocMappingGroup::new(0, vec![f_z.clone(), f_a.clone()])],
    );
    let d2 = PutMappingDelta::new(uuid, vec![DocMappingGroup::new(0, vec![f_a, f_z])]);
    assert_eq!(
        d1.to_canonical_bytes().expect("bytes1"),
        d2.to_canonical_bytes().expect("bytes2")
    );
}

#[test]
fn null_value_accepts_numbers_strings_and_booleans_and_keeps_the_sent_json_type() {
    let body = br#"{
        "properties": {
            "price": { "type": "double", "null_value": 0.1 },
            "qty": { "type": "long", "null_value": 7 },
            "flag": { "type": "boolean", "null_value": true },
            "tag": { "type": "keyword", "null_value": "NONE" },
            "ratio": { "type": "double", "null_value": "2.5" },
            "whole": { "type": "double", "null_value": 1.0 },
            "plain": { "type": "keyword" }
        }
    }"#;
    let mapping = parse_mapping_body("typed_null", body).expect("numeric null_value must parse");

    let rendered = render_mapping_json(&mapping).expect("render");
    let json: serde_json::Value = serde_json::from_str(&rendered).expect("rendered json");
    let props = json
        .get("properties")
        .or_else(|| json.pointer("/mappings/properties"))
        .expect("properties");
    assert_eq!(props["price"]["null_value"], serde_json::json!(0.1));
    assert!(props["price"]["null_value"].is_f64());
    assert_eq!(props["qty"]["null_value"], serde_json::json!(7));
    assert!(props["qty"]["null_value"].is_i64());
    assert_eq!(props["flag"]["null_value"], serde_json::json!(true));
    assert_eq!(props["tag"]["null_value"], serde_json::json!("NONE"));
    // Numeric fields coerce string null_value to the field's numeric type.
    assert_eq!(props["ratio"]["null_value"], serde_json::json!(2.5));
    // A float sent as `1.0` stays a float; an integer sent as `1` stays an integer.
    assert!(props["whole"]["null_value"].is_f64());
    assert_eq!(props["whole"]["null_value"].to_string(), "1.0");
    assert!(props["plain"].get("null_value").is_none());
    // The reserved bookkeeping key never leaks into user-visible `meta`.
    assert!(props["price"].get("meta").is_none());
    assert_eq!(
        parse_mapping_body("typed_null", rendered.as_bytes()).expect("reparse"),
        mapping
    );

    // Explicit JSON null is replaced by the typed value.
    let engine = MappingEngine::new();
    let prep = engine
        .prepare_document(
            "typed_null",
            &mapping,
            0,
            br#"{"price": null, "qty": null, "flag": null, "ratio": null}"#,
        )
        .expect("null substitution");
    let value_of = |name: &str| {
        prep.fields
            .iter()
            .find(|f| f.field_name == name)
            .map(|f| f.value.clone())
    };
    assert_eq!(value_of("price"), Some(MappedValue::Double(0.1)));
    assert_eq!(value_of("qty"), Some(MappedValue::Long(7)));
    assert_eq!(value_of("flag"), Some(MappedValue::Boolean(true)));
    assert_eq!(value_of("ratio"), Some(MappedValue::Double(2.5)));
}

#[test]
fn dynamic_template_raw_mapping_and_object_rejection() {
    let mapping = parse_mapping_body(
        "items",
        br#"{
            "dynamic_templates": [
                {"copy_text": {"path_match": "extra.*", "mapping": {"type": "keyword", "copy_to": "all_text"}}},
                {"objects": {"path_match": "extra.*", "match_mapping_type": "object", "mapping": {"type": "object", "dynamic": true, "properties": {"*": {"type": "keyword", "ignore_above": 256}}}}}
            ],
            "properties": {
                "all_text": {"type": "text"},
                "extra": {"type": "object", "dynamic": true}
            }
        }"#,
    )
    .expect("parse mapping");
    let rendered: serde_json::Value =
        serde_json::from_str(&render_mapping_json(&mapping).expect("render")).unwrap();
    assert_eq!(
        rendered["dynamic_templates"][0]["copy_text"]["mapping"],
        serde_json::json!({"copy_to": "all_text", "type": "keyword"})
    );
    assert_eq!(
        rendered["dynamic_templates"][1]["objects"]["mapping"],
        serde_json::json!({
            "dynamic": true,
            "properties": {"*": {"ignore_above": 256, "type": "keyword"}},
            "type": "object"
        })
    );

    // An object value matching the leading keyword template fails without staging the field.
    let engine = MappingEngine::new();
    let err = engine
        .prepare_document(
            "items",
            &mapping,
            0,
            br#"{"extra":{"address":{"city":"Rome","floor":3}}}"#,
        )
        .unwrap_err();
    match err {
        QuorixError::MapperParsing {
            reason, caused_by, ..
        } => {
            assert_eq!(
                reason,
                "failed to parse field [extra.address] of type [keyword]. Preview of field's value: '{city=Rome, floor=3}'"
            );
            let cause = caused_by.expect("caused_by");
            assert_eq!(cause.error_type, "illegal_state_exception");
            assert_eq!(cause.reason, "Can't get text on a START_OBJECT at 1:1");
        }
        other => panic!("unexpected error: {other:?}"),
    }
    assert!(mapping.get_field_path("extra.address").is_none());

    // Pre-existing serialized DynamicTemplate without raw_mapping_json still renders.
    let mut legacy = mapping.clone();
    legacy.dynamic_templates[1].raw_mapping_json = None;
    let legacy_rendered: serde_json::Value =
        serde_json::from_str(&render_mapping_json(&legacy).expect("legacy render")).unwrap();
    assert_eq!(
        legacy_rendered["dynamic_templates"][1]["objects"]["mapping"]["dynamic"],
        "true"
    );
}

#[test]
fn analyzer_search_analyzer_and_quote_readback_rules() {
    let mapping = parse_mapping_body(
        "idx",
        br#"{"properties":{
            "f_eq": {"type": "text", "analyzer": "a1", "search_analyzer": "a1"},
            "f_eq_all": {"type": "text", "analyzer": "a1", "search_analyzer": "a1", "search_quote_analyzer": "a1"},
            "f_sq_diff": {"type": "text", "analyzer": "a1", "search_analyzer": "a1", "search_quote_analyzer": "a2"},
            "f_sa_sq_eq": {"type": "text", "analyzer": "a1", "search_analyzer": "a2", "search_quote_analyzer": "a2"},
            "f_sa_diff_sq_a": {"type": "text", "analyzer": "a1", "search_analyzer": "a2", "search_quote_analyzer": "a1"},
            "f_def_eq": {"type": "text", "analyzer": "default", "search_analyzer": "default"},
            "f_def_sa": {"type": "text", "search_analyzer": "default"},
            "f_def_sq": {"type": "text", "search_quote_analyzer": "default"},
            "f_no_a_sq": {"type": "text", "search_quote_analyzer": "a1"},
            "f_no_a_sa_sq_eq": {"type": "text", "search_analyzer": "a1", "search_quote_analyzer": "a1"},
            "g_none": {"type": "text"},
            "g_a_a1_sa_a1": {"type": "text", "analyzer": "a1", "search_analyzer": "a1"},
            "g_a_a1_sa_defs": {"type": "text", "analyzer": "a1", "search_analyzer": "default_search"},
            "g_sa_def": {"type": "text", "search_analyzer": "default"}
        }}"#,
    )
    .expect("parse mapping");
    let v: serde_json::Value =
        serde_json::from_str(&render_mapping_json(&mapping).unwrap()).unwrap();
    let p = &v["properties"];
    assert_eq!(
        p["f_eq"],
        serde_json::json!({"type": "text", "analyzer": "a1"})
    );
    assert_eq!(
        p["f_eq_all"],
        serde_json::json!({"type": "text", "analyzer": "a1"})
    );
    assert_eq!(
        p["f_sq_diff"],
        serde_json::json!({"type": "text", "analyzer": "a1", "search_analyzer": "a1", "search_quote_analyzer": "a2"})
    );
    assert_eq!(
        p["f_sa_sq_eq"],
        serde_json::json!({"type": "text", "analyzer": "a1", "search_analyzer": "a2"})
    );
    assert_eq!(
        p["f_sa_diff_sq_a"],
        serde_json::json!({"type": "text", "analyzer": "a1", "search_analyzer": "a2", "search_quote_analyzer": "a1"})
    );
    assert_eq!(p["f_def_eq"], serde_json::json!({"type": "text"}));
    assert_eq!(p["f_def_sa"], serde_json::json!({"type": "text"}));
    assert_eq!(p["f_def_sq"], serde_json::json!({"type": "text"}));
    assert_eq!(
        p["f_no_a_sq"],
        serde_json::json!({"type": "text", "analyzer": "default", "search_analyzer": "default", "search_quote_analyzer": "a1"})
    );
    assert_eq!(
        p["f_no_a_sa_sq_eq"],
        serde_json::json!({"type": "text", "analyzer": "default", "search_analyzer": "a1"})
    );

    let v_ds: serde_json::Value = serde_json::from_str(
        &quorix_index::render_mapping_json_with_analyzers(&mapping, true, false).unwrap(),
    )
    .unwrap();
    let pd = &v_ds["properties"];
    assert_eq!(
        pd["g_none"],
        serde_json::json!({"type": "text", "analyzer": "default"})
    );
    assert_eq!(
        pd["g_a_a1_sa_a1"],
        serde_json::json!({"type": "text", "analyzer": "a1", "search_analyzer": "a1"})
    );
    assert_eq!(
        pd["g_a_a1_sa_defs"],
        serde_json::json!({"type": "text", "analyzer": "a1"})
    );
    assert_eq!(
        pd["g_sa_def"],
        serde_json::json!({"type": "text", "search_analyzer": "default"})
    );
}

#[test]
fn copy_to_validates_target_type_and_respects_dynamic_mode() {
    for mode in ["true", "false", "strict"] {
        let body = format!(
            r#"{{"dynamic":{},"properties":{{"kw_num":{{"type":"keyword","copy_to":"num_dst"}},"num_dst":{{"type":"long"}}}}}}"#,
            if mode == "strict" {
                "\"strict\"".to_owned()
            } else {
                mode.to_owned()
            }
        );
        let mapping = parse_mapping_body("idx", body.as_bytes()).expect("parse");
        let bad = MappingEngine::new().prepare_document(
            "idx",
            &mapping,
            0,
            br#"{"kw_num":"not_a_number"}"#,
        );
        assert!(
            matches!(bad, Err(QuorixError::MapperParsing { .. })),
            "mode={mode}: expected mapper_parsing_exception, got {bad:?}"
        );
        let ok = MappingEngine::new()
            .prepare_document("idx", &mapping, 0, br#"{"kw_num":"123"}"#)
            .expect("coerce numeric copy_to");
        assert!(
            ok.fields
                .iter()
                .any(|f| f.field_name == "num_dst" && f.value == MappedValue::Long(123)),
            "mode={mode}: expected coerced long 123 in {:?}",
            ok.fields
        );
    }

    // Unmapped target under dynamic: true -> registered as text + .keyword.
    let dyn_true = parse_mapping_body(
        "idx",
        br#"{"dynamic":true,"properties":{"src":{"type":"keyword","copy_to":"unmapped_dst"}}}"#,
    )
    .expect("parse");
    let prep = MappingEngine::new()
        .prepare_document("idx", &dyn_true, 0, br#"{"src":"hello"}"#)
        .expect("dynamic true copy_to");
    let added = prep
        .discovered_delta
        .expect("delta")
        .fields
        .into_iter()
        .find(|f| f.name == "unmapped_dst")
        .expect("unmapped_dst registered");
    assert_eq!(added.field_type, FieldType::Text);
    assert_eq!(
        added.sub_fields.get("keyword").map(|f| f.field_type),
        Some(FieldType::Keyword)
    );
    assert!(
        prep.fields.iter().any(|f| f.field_name == "unmapped_dst"
            && f.value == MappedValue::Text(Cow::Borrowed("hello")))
    );
    assert!(
        prep.fields
            .iter()
            .any(|f| f.field_name == "unmapped_dst.keyword"
                && f.value == MappedValue::Keyword(Cow::Borrowed("hello")))
    );

    // Unmapped target under dynamic: false -> ignored, not registered.
    let dyn_false = parse_mapping_body(
        "idx",
        br#"{"dynamic":false,"properties":{"src":{"type":"keyword","copy_to":"unmapped_dst"}}}"#,
    )
    .expect("parse");
    let prep = MappingEngine::new()
        .prepare_document("idx", &dyn_false, 0, br#"{"src":"hello"}"#)
        .expect("dynamic false copy_to");
    assert!(prep.discovered_delta.is_none());
    assert!(!prep.fields.iter().any(|f| f.field_name == "unmapped_dst"));

    // Unmapped target under dynamic: strict -> strict_dynamic_mapping_exception.
    let dyn_strict = parse_mapping_body(
        "idx",
        br#"{"dynamic":"strict","properties":{"src":{"type":"keyword","copy_to":"unmapped_dst"}}}"#,
    )
    .expect("parse");
    let err = MappingEngine::new().prepare_document("idx", &dyn_strict, 0, br#"{"src":"hello"}"#);
    assert!(
        matches!(err, Err(QuorixError::StrictDynamicMapping { .. })),
        "expected strict_dynamic_mapping_exception, got {err:?}"
    );
}

#[test]
fn render_mapping_echoes_explicit_dynamic_true_and_omits_default_date_format() {
    let implicit = parse_mapping_body(
        "idx",
        br#"{"properties":{"dt":{"type":"date"},"dt_def":{"type":"date","format":"strict_date_optional_time||epoch_millis"},"dt_custom":{"type":"date","format":"yyyy-MM-dd"}}}"#,
    )
    .expect("parse implicit");
    let v: serde_json::Value =
        serde_json::from_str(&quorix_index::render_mapping_json(&implicit).unwrap()).unwrap();
    assert!(v.get("dynamic").is_none(), "implicit dynamic: {v}");
    assert_eq!(v["properties"]["dt"], serde_json::json!({"type": "date"}));
    assert_eq!(
        v["properties"]["dt_def"],
        serde_json::json!({"type": "date"})
    );
    assert_eq!(
        v["properties"]["dt_custom"],
        serde_json::json!({"type": "date", "format": "yyyy-MM-dd"})
    );

    let explicit = parse_mapping_body(
        "idx",
        br#"{"dynamic":true,"properties":{"dt":{"type":"date"}}}"#,
    )
    .expect("parse explicit");
    let ve: serde_json::Value =
        serde_json::from_str(&quorix_index::render_mapping_json(&explicit).unwrap()).unwrap();
    assert_eq!(ve["dynamic"], serde_json::json!("true"));

    let created_explicit = quorix_index::parse_create_index_mapping(
        "idx",
        br#"{"mappings":{"dynamic":true,"properties":{"dt":{"type":"date"}}}}"#,
    )
    .expect("parse create index explicit");
    let vc: serde_json::Value =
        serde_json::from_str(&quorix_index::render_mapping_json(&created_explicit).unwrap())
            .unwrap();
    assert_eq!(vc["dynamic"], serde_json::json!("true"));

    // Updating dynamic from false to true via PUT /_mapping keeps dynamic: "true".
    let base = parse_mapping_body("idx", br#"{"dynamic":false}"#).expect("parse base");
    let delta = quorix_index::parse_put_mapping_delta(
        "idx",
        IndexUuid::from_bytes([1; 16]),
        &base,
        br#"{"dynamic":true}"#,
    )
    .expect("delta");
    let root = delta.root.expect("root update");
    assert_eq!(root.dynamic, Some(quorix_common::DynamicMappingMode::True));
    assert_eq!(root.dynamic_explicit, Some(true));
}
