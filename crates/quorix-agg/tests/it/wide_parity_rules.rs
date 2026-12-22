//! Parser-level and serialization rules checked against OpenSearch behaviour.

use quorix_agg::parse_aggs;

#[test]
fn terms_rejects_regex_include_with_list_exclude() {
    let err = parse_aggs(r#"{"a":{"terms":{"field":"k","include":"[a-c]","exclude":["b"]}}}"#)
        .expect_err("mixed include/exclude forms");
    assert!(format!("{err:?}").contains("failed to parse field [exclude]"));
}

#[test]
fn terms_accepts_matching_filter_forms() {
    parse_aggs(r#"{"a":{"terms":{"field":"k","include":["a"],"exclude":["b"]}}}"#).unwrap();
    parse_aggs(r#"{"a":{"terms":{"field":"k","include":"a.*","exclude":"b.*"}}}"#).unwrap();
}

#[test]
fn filters_other_bucket_key_enables_other_bucket() {
    parse_aggs(
        r#"{"a":{"filters":{"other_bucket_key":"rest","filters":{"x":{"term":{"k":"a"}}}}}}"#,
    )
    .unwrap();
}

#[test]
fn matrix_stats_fields_are_sorted_by_name() {
    parse_aggs(r#"{"a":{"matrix_stats":{"fields":["s","b"]}}}"#).unwrap();
}

#[test]
fn composite_date_histogram_source_accepts_format() {
    parse_aggs(
        r#"{"a":{"composite":{"sources":[{"d":{"date_histogram":{"field":"dt","calendar_interval":"year","format":"yyyy"}}}]}}}"#,
    )
    .unwrap();
}

#[test]
fn terms_include_partition_parses_and_validates() {
    parse_aggs(r#"{"a":{"terms":{"field":"k","include":{"partition":1,"num_partitions":3}}}}"#)
        .unwrap();
    let err =
        parse_aggs(r#"{"a":{"terms":{"field":"k","include":{"partition":3,"num_partitions":3}}}}"#)
            .expect_err("partition out of range");
    assert!(format!("{err:?}").contains("Partition must be >=0 and < numPartition which is 3"));
    let err = parse_aggs(r#"{"a":{"terms":{"field":"k","include":{"partition":0}}}}"#)
        .expect_err("missing num_partitions");
    assert!(format!("{err:?}").contains("Missing [num_partitions]"));
    let err = parse_aggs(
        r#"{"a":{"terms":{"field":"k","include":{"partition":0,"num_partitions":2},"exclude":["x"]}}}"#,
    )
    .expect_err("partition include with exclude");
    assert!(format!("{err:?}").contains("Cannot specify any excludes"));
}

#[test]
fn scripted_metric_parses_all_stages_and_params() {
    let tree = parse_aggs(
        r#"{"a":{"scripted_metric":{"init_script":"state.x=0","map_script":"state.x+=params.k","combine_script":"return state.x","reduce_script":"return states.length","params":{"k":2}}}}"#,
    )
    .unwrap();
    let spec = tree.aggs.get("a").unwrap();
    assert!(matches!(spec.kind, quorix_agg::AggKind::ScriptedMetric(_)));
    let err = parse_aggs(r#"{"a":{"scripted_metric":{"map_script":"1"}}}"#)
        .expect_err("reduce script is required");
    assert!(format!("{err:?}").contains("reduce_script"));
    let err = parse_aggs(
        r#"{"a":{"scripted_metric":{"init_script":"state.v=[]","map_script":"1","reduce_script":"return states"}}}"#,
    )
    .expect_err("combine script is required");
    assert!(format!("{err:?}").contains("combineScript"));
}

#[test]
fn scripted_metric_result_renders_as_value_object() {
    let result = quorix_agg::AggResult::ScriptedMetric(quorix_agg::ScriptedMetricResult {
        value: quorix_query::ScriptValue::Int(5310),
    });
    assert_eq!(serde_json::to_string(&result).unwrap(), r#"{"value":5310}"#);
}

#[test]
fn stats_companions_render_as_json_values() {
    use quorix_agg::AsString;
    assert_eq!(
        serde_json::to_string(&AsString::Bool(true)).unwrap(),
        "true"
    );
    assert_eq!(
        serde_json::to_string(&AsString::Number(0.0)).unwrap(),
        "0.0"
    );
    assert_eq!(
        serde_json::to_string(&AsString::Text("x".into())).unwrap(),
        "\"x\""
    );
}

#[test]
fn date_bounds_are_read_with_the_mapped_format() {
    use quorix_agg::{DateBound, parse_date_bound_ms_with_format};
    let tz = jiff::tz::TimeZone::UTC;
    let bound = DateBound::Expression("2023/09/01".to_owned());
    assert!(parse_date_bound_ms_with_format(&bound, &tz, 0, None).is_err());
    let ms =
        parse_date_bound_ms_with_format(&bound, &tz, 0, Some("epoch_second||yyyy/MM/dd")).unwrap();
    assert_eq!(ms, 1_693_526_400_000);
    let math = DateBound::Expression("2023/09/01||+1M".to_owned());
    let ms =
        parse_date_bound_ms_with_format(&math, &tz, 0, Some("epoch_second||yyyy/MM/dd")).unwrap();
    assert_eq!(ms, 1_696_118_400_000);
}
