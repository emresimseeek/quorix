//! Behaviors of single aggregations that used to differ from OpenSearch.

use std::sync::Arc;

use quorix_agg::{execute_aggs, format_aggregations_json, parse_aggs};
use quorix_common::{FieldId, SecurityContext, SegmentUlid};
use quorix_index::{
    DocValuesSectionWriter, FieldInfoEntry, FieldInfosProto, QsegReader, QsegSegmentReader,
    QsegWriter, SectionKind, SegmentReader,
};

fn field_entry(field_id: u32, name: &str, field_type: &str, multi: bool) -> FieldInfoEntry {
    FieldInfoEntry {
        field_id,
        name: name.to_owned(),
        field_type: field_type.to_owned(),
        indexed: false,
        stored: false,
        doc_values: true,
        multi_valued: multi,
        norms: false,
        has_positions: false,
        has_offsets: false,
        analyzer: None,
        similarity: None,
    }
}

/// A segment with a multi-valued number `n` and date `d`.
fn multi_segment(numbers: &[&[f64]], dates: &[&[i64]]) -> Arc<dyn SegmentReader> {
    let docs = numbers.len() as u32;
    let ulid = SegmentUlid::from_bytes(7_u128.to_le_bytes());
    let mut qseg = QsegWriter::new(ulid, docs).expect("qseg writer");
    qseg.add_field_infos(&FieldInfosProto {
        schema_version: 1,
        fields: vec![
            field_entry(1, "n", "double", true),
            field_entry(2, "d", "date", true),
        ],
    })
    .expect("field infos");
    let mut dv = DocValuesSectionWriter::new(docs).expect("dv writer");
    dv.add_multi_f64_column(FieldId::new(1), numbers)
        .expect("n");
    dv.add_multi_date_millis_column(FieldId::new(2), dates)
        .expect("d");
    let (dv_bytes, _) = dv.finish().expect("finish dv");
    qseg.add_section(SectionKind::DocValues, dv_bytes)
        .expect("add dv");
    let (raw, _) = qseg.into_bytes().expect("finish qseg");
    let reader = Arc::new(QsegReader::open_bytes(raw).expect("open qseg"));
    Arc::new(QsegSegmentReader::from_qseg(reader, None, None).expect("segment"))
}

fn run(segments: &[Arc<dyn SegmentReader>], aggs: &str) -> String {
    let tree = parse_aggs(aggs).expect("parse");
    let results =
        execute_aggs(&tree, segments, &SecurityContext::unrestricted(), None).expect("execute");
    format_aggregations_json(&results).expect("json")
}

#[test]
fn several_values_of_one_document_count_it_once_in_a_bucket() {
    const DAY: i64 = 86_400_000;
    let seg = multi_segment(&[&[1.0, 2.0, 11.0, 3.0], &[4.0]], &[&[0, 1, DAY, 2], &[3]]);
    let out = run(
        &[seg],
        r#"{
            "n": {"histogram": {"field": "n", "interval": 10}},
            "fixed": {"date_histogram": {"field": "d", "fixed_interval": "1d"}},
            "calendar": {"date_histogram": {"field": "d", "calendar_interval": "month"}},
            "local": {"date_histogram": {"field": "d", "calendar_interval": "day", "time_zone": "+01:00"}}
        }"#,
    );
    let out: serde_json::Value = serde_json::from_str(&out).expect("valid json");
    let counts = |name: &str| -> Vec<u64> {
        out[name]["buckets"]
            .as_array()
            .expect("buckets")
            .iter()
            .map(|b| b["doc_count"].as_u64().expect("count"))
            .collect()
    };
    assert_eq!(counts("n"), [2, 1]);
    assert_eq!(counts("fixed"), [2, 1]);
    assert_eq!(counts("calendar"), [2]);
    assert_eq!(counts("local"), [2, 1]);
}

#[test]
fn variable_width_histogram_runs_sub_aggregations_on_the_documents_of_a_bucket() {
    let seg = multi_segment(&[&[1.0], &[100.0], &[2.0]], &[&[0], &[1], &[2]]);
    let out = run(
        std::slice::from_ref(&seg),
        r#"{"v": {"variable_width_histogram": {"field": "n", "buckets": 2},
                  "aggs": {"s": {"sum": {"field": "n"}}}}}"#,
    );
    let out: serde_json::Value = serde_json::from_str(&out).expect("valid json");
    assert_eq!(out["v"]["buckets"][0]["s"]["value"], 3.0);
    assert_eq!(out["v"]["buckets"][1]["s"]["value"], 100.0);
}

#[test]
fn variable_width_histogram_is_refused_below_several_buckets() {
    let seg = multi_segment(&[&[1.0]], &[&[0]]);
    let vwh = r#"{"v": {"variable_width_histogram": {"field": "n"}}}"#;
    let below = |parent: &str| {
        let tree = parse_aggs(&format!(r#"{{"p": {{{parent}, "aggs": {vwh}}}}}"#)).expect("parse");
        execute_aggs(
            &tree,
            std::slice::from_ref(&seg),
            &SecurityContext::unrestricted(),
            None,
        )
        .map(drop)
    };
    assert!(below(r#""filter": {"match_all": {}}"#).is_ok());
    assert!(below(r#""range": {"field": "n", "ranges": [{"to": 5}]}"#).is_ok());
    let refused = below(r#""histogram": {"field": "n", "interval": 1}"#)
        .expect_err("refused")
        .to_string();
    assert!(
        refused.contains("collects more than a single bucket"),
        "{refused}"
    );
}

#[test]
fn holt_winters_smooths_a_window_that_holds_two_seasons() {
    let numbers: Vec<[f64; 1]> = (0..8).map(|i| [f64::from(i)]).collect();
    let numbers: Vec<&[f64]> = numbers.iter().map(<[f64; 1]>::as_slice).collect();
    let dates: Vec<&[i64]> = vec![&[0]; 8];
    let seg = multi_segment(&numbers, &dates);
    let out = run(
        &[seg],
        r#"{"h": {"histogram": {"field": "n", "interval": 1}, "aggs": {
            "s": {"sum": {"field": "n"}},
            "avg": {"moving_avg": {"buckets_path": "s", "model": "holt_winters", "window": 6,
                                   "settings": {"period": 2}}},
            "fn": {"moving_fn": {"buckets_path": "s", "window": 6,
                "script": "values.length < 4 ? Double.NaN : MovingFunctions.holtWinters(values, 0.3, 0.1, 0.3, 2, false)"}}
        }}}"#,
    );
    let out: serde_json::Value = serde_json::from_str(&out).expect("valid json");
    let buckets = out["h"]["buckets"].as_array().expect("buckets");
    for (i, bucket) in buckets.iter().enumerate() {
        // The window ends before the bucket, so four values are there from the fifth bucket on.
        assert_eq!(bucket["avg"].is_object(), i >= 4, "bucket {i}: {bucket}");
        if i >= 4 {
            assert!(bucket["avg"]["value"].is_number(), "{bucket}");
            assert_eq!(bucket["avg"]["value"], bucket["fn"]["value"]);
        }
    }
}

#[test]
fn a_text_or_a_list_as_buckets_path_names_the_variables() {
    let seg = multi_segment(&[&[1.0], &[2.0]], &[&[0], &[0]]);
    let out = run(
        &[seg],
        r#"{"h": {"histogram": {"field": "n", "interval": 10}, "aggs": {
            "s": {"sum": {"field": "n"}},
            "one": {"bucket_script": {"buckets_path": "s", "script": "params._value * 2"}},
            "two": {"bucket_script": {"buckets_path": ["s", "_count"],
                                      "script": "params._value0 + params._value1"}}
        }}}"#,
    );
    let out: serde_json::Value = serde_json::from_str(&out).expect("valid json");
    assert_eq!(out["h"]["buckets"][0]["one"]["value"], 6.0);
    assert_eq!(out["h"]["buckets"][0]["two"]["value"], 5.0);
}
