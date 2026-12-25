//! Comprehensive tests for mapping field types, parameters, validation rules,
//! `flat_object` field-limit invariance, and specialized codecs.

#![deny(unsafe_code)]

use std::cmp::Ordering;

use quorix_common::{FieldType, IndexUuid};
use quorix_index::{
    MappedValue, MappingEngine, compare_semver, decode_base64_rfc4648, encode_scaled_float,
    encode_version_sortable, extract_wildcard_trigrams, generate_search_as_you_type_tokens,
    parse_date_nanos, parse_mapping_body, parse_put_mapping_delta, render_mapping_json,
    resolve_field_alias, validate_base64_rfc4648,
};

#[test]
fn all_field_types_parse_and_render_round_trip() {
    let mapping_json = r#"{
        "properties": {
            "f_text": { "type": "text", "analyzer": "standard" },
            "f_keyword": { "type": "keyword", "ignore_above": 128 },
            "f_constant": { "type": "constant_keyword", "value": "prod" },
            "f_wildcard": { "type": "wildcard" },
            "f_match_only": { "type": "match_only_text" },
            "f_completion": { "type": "completion" },
            "f_sayt": { "type": "search_as_you_type" },
            "f_token_count": { "type": "token_count", "analyzer": "standard" },
            "f_byte": { "type": "byte" },
            "f_short": { "type": "short" },
            "f_integer": { "type": "integer" },
            "f_long": { "type": "long" },
            "f_unsigned_long": { "type": "unsigned_long" },
            "f_half_float": { "type": "half_float" },
            "f_float": { "type": "float" },
            "f_double": { "type": "double" },
            "f_scaled_float": { "type": "scaled_float", "scaling_factor": 100.0 },
            "f_boolean": { "type": "boolean" },
            "f_date": { "type": "date" },
            "f_date_nanos": { "type": "date_nanos" },
            "f_int_range": { "type": "integer_range" },
            "f_float_range": { "type": "float_range" },
            "f_long_range": { "type": "long_range" },
            "f_double_range": { "type": "double_range" },
            "f_date_range": { "type": "date_range" },
            "f_ip_range": { "type": "ip_range" },
            "f_object": { "type": "object", "properties": { "sub": { "type": "keyword" } } },
            "f_flat": { "type": "flat_object" },
            "f_nested": { "type": "nested" },
            "f_join": { "type": "join" },
            "f_alias": { "type": "alias", "path": "f_keyword" },
            "f_ip": { "type": "ip" },
            "f_geo_point": { "type": "geo_point" },
            "f_geo_shape": { "type": "geo_shape" },
            "f_xy_point": { "type": "xy_point" },
            "f_xy_shape": { "type": "xy_shape" },
            "f_knn": { "type": "knn_vector", "dimension": 4 },
            "f_sparse": { "type": "sparse_vector" },
            "f_rank_feature": { "type": "rank_feature" },
            "f_rank_features": { "type": "rank_features" },
            "f_derived": { "type": "derived" },
            "f_percolator": { "type": "percolator" },
            "f_binary": { "type": "binary", "doc_values": true, "store": true },
            "f_version": { "type": "version", "meta": { "owner": "platform" } }
        }
    }"#;

    let mapping = parse_mapping_body("mapping", mapping_json.as_bytes()).expect("parse all types");
    assert_eq!(mapping.fields["f_flat"].field_type, FieldType::FlatObject);
    assert_eq!(
        mapping.fields["f_constant"].constant_value.as_deref(),
        Some("prod")
    );
    assert_eq!(mapping.fields["f_scaled_float"].scaling_factor, Some(100.0));
    assert_eq!(
        mapping.fields["f_alias"].alias_path.as_deref(),
        Some("f_keyword")
    );
    assert_eq!(
        mapping.fields["f_version"]
            .meta
            .as_ref()
            .and_then(|m| m.get("owner"))
            .map(String::as_str),
        Some("platform")
    );

    let rendered = render_mapping_json(&mapping).expect("render");
    let reparsed = parse_mapping_body("mapping", rendered.as_bytes()).expect("reparse");
    assert_eq!(reparsed.fields.len(), mapping.fields.len());
    assert!(rendered.contains("\"flat_object\""));
    assert!(!rendered.contains("\"flattened\""));
}

#[test]
fn strict_mapping_validation_rules() {
    // scaled_float requires positive finite scaling_factor
    assert!(parse_mapping_body("idx", br#"{"properties":{"p":{"type":"scaled_float"}}}"#).is_err());
    assert!(
        parse_mapping_body(
            "idx",
            br#"{"properties":{"p":{"type":"scaled_float","scaling_factor":-1.0}}}"#
        )
        .is_err()
    );
    assert!(
        parse_mapping_body(
            "idx",
            br#"{"properties":{"p":{"type":"scaled_float","scaling_factor":0.0}}}"#
        )
        .is_err()
    );

    // constant_keyword requires value
    assert!(
        parse_mapping_body(
            "idx",
            br#"{"properties":{"env":{"type":"constant_keyword"}}}"#
        )
        .is_err()
    );

    // binary rejects index: true
    assert!(
        parse_mapping_body(
            "idx",
            br#"{"properties":{"blob":{"type":"binary","index":true}}}"#
        )
        .is_err()
    );

    // alias requires path targeting real concrete field and rejects alias-to-alias chains
    assert!(parse_mapping_body("idx", br#"{"properties":{"a":{"type":"alias"}}}"#).is_err());
    assert!(
        parse_mapping_body(
            "idx",
            br#"{"properties":{"a":{"type":"alias","path":"missing"}}}"#
        )
        .is_err()
    );
    assert!(
        parse_mapping_body(
            "idx",
            br#"{"properties":{"k":{"type":"keyword"},"a1":{"type":"alias","path":"k"},"a2":{"type":"alias","path":"a1"}}}"#
        )
        .is_err()
    );

    // Reject OpenSearch-wrong name "flattened"
    assert!(parse_mapping_body("idx", br#"{"properties":{"f":{"type":"flattened"}}}"#).is_err());

    // PutMappingDelta accepts adding valid alias to existing concrete field
    let base = parse_mapping_body("idx", br#"{"properties":{"k":{"type":"keyword"}}}"#).unwrap();
    let delta = parse_put_mapping_delta(
        "idx",
        IndexUuid::from_bytes([1u8; 16]),
        &base,
        br#"{"properties":{"k_alias":{"type":"alias","path":"k"}}}"#,
    )
    .expect("valid alias delta");
    assert_eq!(delta.groups.len(), 1);
}

#[test]
fn flat_object_flattens_nested_payload_without_dynamic_fields() {
    let mapping = parse_mapping_body(
        "flat_idx",
        br#"{"properties":{"labels":{"type":"flat_object"}}}"#,
    )
    .expect("mapping");
    let engine = MappingEngine::new();

    let mut pairs = Vec::new();
    for i in 0..200 {
        pairs.push(format!(r#""k{i}":{{"nested":"val_{i}"}}"#));
    }
    let doc = format!(r#"{{"labels":{{{}}}}}"#, pairs.join(","));

    let prepared = engine
        .prepare_document("flat_idx", &mapping, 0, doc.as_bytes())
        .expect("prepare");

    // Zero new FieldMapping entries created!
    assert!(
        prepared.discovered_delta.is_none(),
        "flat_object must never create dynamic FieldMapping entries"
    );
    // Both root `labels` and nested `labels.k42.nested` emitted as Keyword
    assert!(
        prepared
            .fields
            .iter()
            .any(|f| f.field_name == "labels" && f.value == MappedValue::Keyword("val_42".into()))
    );
    assert!(
        prepared
            .fields
            .iter()
            .any(|f| f.field_name == "labels.k42.nested"
                && f.value == MappedValue::Keyword("val_42".into()))
    );
}

#[test]
fn specialized_codecs_and_unsigned_long_precision() {
    // SemVer ordering
    assert_eq!(compare_semver("1.9.0", "1.10.0"), Some(Ordering::Less));
    assert_eq!(
        compare_semver("2.0.0-alpha", "2.0.0-beta"),
        Some(Ordering::Less)
    );
    assert_eq!(compare_semver("2.0.0-beta", "2.0.0"), Some(Ordering::Less));
    assert_eq!(
        compare_semver("1.0.0-alpha.2", "1.0.0-alpha.10"),
        Some(Ordering::Less)
    );
    assert!(encode_version_sortable("not-a-version").is_none());

    // Base64 strict validation
    assert!(validate_base64_rfc4648("SGVsbG8="));
    assert_eq!(
        decode_base64_rfc4648("SGVsbG8=").as_deref(),
        Some(b"Hello".as_slice())
    );
    assert!(!validate_base64_rfc4648("not!base64"));
    assert!(!validate_base64_rfc4648("SGVsbG8")); // unpadded
    assert!(!validate_base64_rfc4648("SGVsbG9=")); // non-zero trailing pad bits

    // Wildcard trigrams
    assert_eq!(
        extract_wildcard_trigrams("rust"),
        vec!["rus".to_owned(), "ust".to_owned()]
    );
    assert_eq!(extract_wildcard_trigrams("go"), vec!["go".to_owned()]);

    // search_as_you_type sub-tokens
    let sayt = generate_search_as_you_type_tokens("Quick Brown Fox", 3);
    assert_eq!(sayt.shingles[0], vec!["quick brown", "brown fox"]);
    assert_eq!(sayt.shingles[1], vec!["quick brown fox"]);
    assert!(sayt.index_prefixes.contains(&"q".to_owned()));
    assert!(sayt.index_prefixes.contains(&"quick b".to_owned()));
    // The last words form shorter shingles that are prefixed too.
    assert!(sayt.index_prefixes.contains(&"fo".to_owned()));
    assert!(sayt.index_prefixes.contains(&"brown fo".to_owned()));
    assert_eq!(
        generate_search_as_you_type_tokens("a b c d", 2)
            .shingles
            .len(),
        1
    );

    // scaled_float
    assert_eq!(encode_scaled_float(12.345, 100.0), Some(1235));
    assert_eq!(encode_scaled_float(-0.5, 10.0), Some(-5));
    assert_eq!(encode_scaled_float(f64::NAN, 100.0), None);
    assert_eq!(encode_scaled_float(1.0, 0.0), None);
    // Java Math.round semantics: ties toward positive infinity.
    assert_eq!(encode_scaled_float(-0.005, 100.0), Some(0));
    assert_eq!(encode_scaled_float(-0.015, 100.0), Some(-1));
    assert_eq!(encode_scaled_float(-0.125, 100.0), Some(-12));
    assert_eq!(encode_scaled_float(0.125, 100.0), Some(13));
    // Overflowing scaled values saturate instead of failing.
    assert_eq!(encode_scaled_float(1e300, 100.0), Some(i64::MAX));
    assert_eq!(encode_scaled_float(-1e300, 100.0), Some(i64::MIN));
    assert_eq!(encode_scaled_float(f64::MAX, f64::MAX), Some(i64::MAX));

    // date_nanos
    assert_eq!(
        parse_date_nanos("1970-01-01T00:00:01.123456789Z"),
        Some(1_123_456_789)
    );
    assert_eq!(
        parse_date_nanos("1700000000000000123"),
        Some(1_700_000_000_000_000_123)
    );

    // unsigned_long u64::MAX exact preservation via MappingEngine
    let mapping = parse_mapping_body(
        "num_idx",
        br#"{
            "properties": {
                "u64_val": { "type": "unsigned_long" },
                "price": { "type": "scaled_float", "scaling_factor": 100 },
                "small_b": { "type": "byte" },
                "small_s": { "type": "short" },
                "tc": { "type": "token_count", "analyzer": "standard" },
                "ver": { "type": "version" },
                "blob": { "type": "binary", "doc_values": true },
                "env": { "type": "constant_keyword", "value": "prod" },
                "rng": { "type": "integer_range" },
                "target": { "type": "keyword" },
                "alias_t": { "type": "alias", "path": "target" },
                "raw_obj": { "type": "object", "enabled": false }
            }
        }"#,
    )
    .expect("mapping");

    let engine = MappingEngine::new();
    let doc = br#"{
        "u64_val": 18446744073709551615,
        "price": 19.99,
        "small_b": 127,
        "small_s": 32000,
        "tc": "one two three four",
        "ver": "1.10.0",
        "blob": "SGVsbG8=",
        "env": "prod",
        "rng": { "gte": 10, "lt": 20 },
        "target": "hit",
        "raw_obj": { "ignored_a": 1, "ignored_b": "x" }
    }"#;
    let prepared = engine
        .prepare_document("num_idx", &mapping, 0, doc)
        .expect("prepare");

    assert!(
        prepared
            .fields
            .iter()
            .any(|f| f.field_name == "u64_val" && f.value == MappedValue::UnsignedLong(u64::MAX))
    );
    assert!(
        prepared
            .fields
            .iter()
            .any(|f| f.field_name == "price" && f.value == MappedValue::Long(1999))
    );
    assert!(
        prepared
            .fields
            .iter()
            .any(|f| f.field_name == "small_b" && f.value == MappedValue::Long(127))
    );
    assert!(
        prepared
            .fields
            .iter()
            .any(|f| f.field_name == "small_s" && f.value == MappedValue::Long(32000))
    );
    assert!(
        prepared
            .fields
            .iter()
            .any(|f| f.field_name == "tc" && f.value == MappedValue::Long(4))
    );
    assert!(
        prepared
            .fields
            .iter()
            .any(|f| f.field_name == "rng" && f.value == MappedValue::Keyword("[10,20)".into()))
    );
    // enabled: false produces no indexed fields under raw_obj
    assert!(
        !prepared
            .fields
            .iter()
            .any(|f| f.field_name.starts_with("raw_obj"))
    );

    // alias resolution helper
    assert_eq!(resolve_field_alias(&mapping, "alias_t").unwrap(), "target");
    assert_eq!(resolve_field_alias(&mapping, "target").unwrap(), "target");

    // binary rejects invalid Base64
    let bad_blob = br#"{"blob":"not!valid!base64"}"#;
    assert!(
        engine
            .prepare_document("num_idx", &mapping, 0, bad_blob)
            .is_err()
    );
}

fn completion_terms(prepared: &quorix_index::PreparedDocument<'_>, field: &str) -> Vec<String> {
    prepared
        .fields
        .iter()
        .filter(|f| f.field_name == field)
        .filter_map(|f| match &f.value {
            MappedValue::Keyword(k) => Some(k.to_string()),
            _ => None,
        })
        .collect()
}

#[test]
fn completion_multi_fields_take_the_inputs_of_their_parent() {
    let mapping = parse_mapping_body(
        "cm_idx",
        br#"{"properties":{
            "s":{"type":"completion","fields":{
                "raw":{"type":"keyword"},
                "sub":{"type":"completion"}}},
            "geo":{"type":"geo_point","fields":{"hash":{"type":"completion"}}}}}"#,
    )
    .expect("mapping");
    let engine = MappingEngine::new();

    let doc = br#"{"s":{"input":"bar","weight":2}}"#;
    let prepared = engine
        .prepare_document("cm_idx", &mapping, 0, doc)
        .expect("prepare");
    let sub = completion_terms(&prepared, "s.sub");
    assert_eq!(sub.len(), 1);
    let decoded = quorix_index::decode_completion_term(&sub[0]);
    assert_eq!((decoded.input, decoded.weight), ("bar", 2));
    // A keyword multi-field takes plain strings only.
    assert!(completion_terms(&prepared, "s.raw").is_empty());

    let prepared = engine
        .prepare_document("cm_idx", &mapping, 0, br#"{"s":"baz"}"#)
        .expect("prepare");
    assert_eq!(completion_terms(&prepared, "s.raw"), ["baz"]);

    let prepared = engine
        .prepare_document("cm_idx", &mapping, 0, br#"{"geo":"hgm4psywmkn7"}"#)
        .expect("prepare");
    let hash = completion_terms(&prepared, "geo.hash");
    assert_eq!(
        quorix_index::decode_completion_term(&hash[0]).input,
        "hgm4psywmkn7"
    );
}

#[test]
fn completion_inputs_weights_and_contexts_are_indexed_as_terms() {
    let mapping = parse_mapping_body(
        "c_idx",
        br#"{"properties":{
            "cw":{"type":"completion"},
            "cat":{"type":"keyword"},
            "c":{"type":"completion","contexts":[
                {"name":"p","type":"category"},
                {"name":"from_doc","type":"category","path":"cat"},
                {"name":"g","type":"geo","precision":4}]}}}"#,
    )
    .expect("mapping");
    let engine = MappingEngine::new();

    let doc = br#"{"cw":[{"input":["fox 1","dog 1"],"weight":"9"},"plain"]}"#;
    let prepared = engine
        .prepare_document("c_idx", &mapping, 0, doc)
        .expect("prepare");
    let terms = completion_terms(&prepared, "cw");
    assert_eq!(terms.len(), 3);
    assert!(terms.contains(&"plain".to_owned()));
    let decoded = quorix_index::decode_completion_term(&terms[0]);
    assert_eq!(decoded.weight, 9);

    let doc = br#"{"cat":"k","c":{"input":"fox","weight":3,"contexts":{"p":["a"],"g":{"lat":41.0,"lon":29.0}}}}"#;
    let prepared = engine
        .prepare_document("c_idx", &mapping, 0, doc)
        .expect("prepare");
    let terms = completion_terms(&prepared, "c");
    let decoded = quorix_index::decode_completion_term(&terms[0]);
    assert_eq!(decoded.input, "fox");
    assert_eq!(decoded.weight, 3);
    assert!(decoded.contexts.contains(&("p", "a")));
    assert!(decoded.contexts.contains(&("from_doc", "k")));
    assert!(
        decoded
            .contexts
            .iter()
            .any(|(n, v)| *n == "g" && v.len() == 4)
    );

    // A context-enabled field needs at least one context.
    let err = engine
        .prepare_document("c_idx", &mapping, 0, br#"{"c":"fox"}"#)
        .expect_err("contexts are mandatory");
    assert!(err.to_string().contains("Contexts are mandatory"));
}

#[test]
fn completion_plain_string_replaces_an_earlier_object_of_the_same_input() {
    let mapping = parse_mapping_body(
        "c_idx",
        br#"{"properties":{"cw":{"type":"completion","max_input_length":4}}}"#,
    )
    .expect("mapping");
    let engine = MappingEngine::new();
    let weight_of = |doc: &[u8]| {
        let prepared = engine
            .prepare_document("c_idx", &mapping, 0, doc)
            .expect("prepare");
        let terms = completion_terms(&prepared, "cw");
        assert_eq!(terms.len(), 1);
        let decoded = quorix_index::decode_completion_term(&terms[0]);
        (decoded.input.to_owned(), decoded.weight)
    };
    assert_eq!(
        weight_of(br#"{"cw":[{"input":"fox","weight":5},"fox"]}"#),
        ("fox".to_owned(), 1)
    );
    assert_eq!(
        weight_of(br#"{"cw":["fox",{"input":"fox","weight":5}]}"#),
        ("fox".to_owned(), 5)
    );
    // Inputs are told apart before they are cut to the maximum length (in UTF-16 units).
    assert_eq!(
        weight_of(br#"{"cw":[{"input":"a\ud83d\ude00\ud83d\ude00","weight":2}]}"#),
        ("a\u{1F600}\u{1F600}".to_owned(), 2)
    );
}

#[test]
fn completion_mapping_renders_default_parameters_and_contexts() {
    let mapping = parse_mapping_body(
        "c_idx",
        br#"{"properties":{
            "a":{"type":"completion"},
            "b":{"type":"completion","preserve_separators":false,"max_input_length":10,
                 "contexts":[{"name":"p","type":"category","path":"x"},{"name":"g","type":"geo"}]}}}"#,
    )
    .expect("mapping");
    let json: serde_json::Value =
        serde_json::from_str(&render_mapping_json(&mapping).expect("render")).expect("json");
    let a = &json["properties"]["a"];
    assert_eq!(a["analyzer"], "simple");
    assert_eq!(a["preserve_separators"], true);
    assert_eq!(a["preserve_position_increments"], true);
    assert_eq!(a["max_input_length"], 50);
    let b = &json["properties"]["b"];
    assert_eq!(b["preserve_separators"], false);
    assert_eq!(b["max_input_length"], 10);
    assert_eq!(b["contexts"][0]["path"], "x");
    assert_eq!(b["contexts"][1]["precision"], 6);
}
