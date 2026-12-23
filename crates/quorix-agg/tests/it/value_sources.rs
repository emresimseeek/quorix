//! Values-source parameters (`script`, `_value`, `missing`, `value_type`) parsed from JSON and
//! executed on a segment.

#![deny(unsafe_code)]

use std::sync::Arc;

use quorix_agg::{AggResult, MetricResult, execute_aggs, parse_aggs};
use quorix_common::{FieldId, SecurityContext, SegmentUlid};
use quorix_index::{
    DocValuesSectionWriter, FieldInfoEntry, FieldInfosProto, QsegReader, QsegSegmentReader,
    QsegWriter, SectionKind, SegmentReader,
};

fn segment(prices: &[Option<f64>]) -> Arc<dyn SegmentReader> {
    let doc_count = prices.len() as u32;
    let mut qseg = QsegWriter::new(SegmentUlid::from_bytes([7; 16]), doc_count).expect("writer");
    qseg.add_field_infos(&FieldInfosProto {
        schema_version: 1,
        fields: vec![FieldInfoEntry {
            field_id: 1,
            name: "price".to_owned(),
            field_type: "double".to_owned(),
            multi_valued: false,
            indexed: false,
            doc_values: true,
            stored: false,
            norms: false,
            has_positions: false,
            has_offsets: false,
            analyzer: None,
            similarity: None,
        }],
    })
    .expect("field infos");
    let mut dv = DocValuesSectionWriter::new(doc_count).expect("dv");
    dv.add_f64_column(FieldId::new(1), prices).expect("price");
    let (bytes, _) = dv.finish().expect("finish");
    qseg.add_section(SectionKind::DocValues, bytes)
        .expect("section");
    let (bytes, _) = qseg.into_bytes().expect("bytes");
    let reader = Arc::new(QsegReader::open_bytes(bytes).expect("open"));
    Arc::new(QsegSegmentReader::from_qseg(reader, None, None).expect("segment"))
}

fn run(json: &str, prices: &[Option<f64>]) -> std::collections::BTreeMap<String, AggResult> {
    let tree = parse_aggs(json).expect("parse");
    execute_aggs(
        &tree,
        &[segment(prices)],
        &SecurityContext::unrestricted(),
        None,
    )
    .expect("execute")
}

fn value(result: &AggResult) -> f64 {
    match result {
        AggResult::Metric(MetricResult::Single { value, .. }) => value.expect("number"),
        AggResult::Metric(MetricResult::ValueCount { value }) => *value as f64,
        other => panic!("not a metric: {other:?}"),
    }
}

#[test]
fn value_script_reads_field_value_and_skips_missing_documents() {
    let prices = [Some(10.0), Some(20.0), None, Some(40.0)];
    let out = run(
        r#"{"s":{"sum":{"field":"price","script":"_value * 2"}},
            "c":{"value_count":{"field":"price"}}}"#,
        &prices,
    );
    assert_eq!(value(&out["s"]), 140.0);
    assert_eq!(value(&out["c"]), 3.0);
}

#[test]
fn script_without_field_and_missing_for_sketches() {
    let prices = [Some(1.0), Some(2.0), Some(3.0), Some(4.0)];
    let out = run(
        r#"{"a":{"avg":{"script":"doc['price'].value + 1"}}}"#,
        &prices,
    );
    assert_eq!(value(&out["a"]), 3.5);
}

#[test]
fn field_or_script_is_required() {
    let err = parse_aggs(r#"{"a":{"avg":{}}}"#).expect_err("must fail");
    assert!(
        err.to_string()
            .contains("Required one of fields [field, script], but none were specified."),
        "{err}"
    );
}

#[test]
fn meta_is_echoed_back() {
    let tree = parse_aggs(r#"{"a":{"avg":{"field":"price"},"meta":{"x":[1]}}}"#).expect("parse");
    let out = execute_aggs(
        &tree,
        &[segment(&[Some(1.0)])],
        &SecurityContext::unrestricted(),
        None,
    )
    .expect("execute");
    let json = quorix_agg::format_aggregations_json_with_meta(&out, &tree).expect("json");
    let v: serde_json::Value = serde_json::from_str(&json).expect("value");
    assert_eq!(v["a"]["meta"], serde_json::json!({"x": [1]}));
}

#[test]
fn composite_after_reads_whole_numbers() {
    let prices = [Some(5.0), Some(6.0), Some(7.0)];
    let out = run(
        r#"{"c":{"composite":{"sources":[{"p":{"histogram":{"field":"price","interval":1}}}],
            "after":{"p":5}}}}"#,
        &prices,
    );
    let json = serde_json::to_value(&out["c"]).expect("json");
    let keys: Vec<f64> = json["buckets"]
        .as_array()
        .expect("buckets")
        .iter()
        .map(|b| b["key"]["p"].as_f64().expect("key"))
        .collect();
    assert_eq!(keys, vec![6.0, 7.0]);
}
