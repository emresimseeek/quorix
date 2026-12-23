//! Comprehensive unit and integration tests for sketch aggregations:
//! `cardinality` (HyperLogLog++), `percentiles`, and `percentile_ranks` (T-Digest & HDR).

use std::sync::Arc;

use quorix_agg::{
    AggKind, AggResult, DEFAULT_CARDINALITY_PRECISION_THRESHOLD, DEFAULT_PERCENTILES, HdrHistogram,
    HllPlusPlus, MetricAggSpec, MetricResult, PercentileMethod, PercentilesResult, TDigest,
    TermsCollectMode, execute_aggs, format_aggregations_json, parse_aggs, should_use_breadth_first,
};
use quorix_common::{
    BreakerKind, BreakerLimits, CircuitBreakerRegistry, FieldId, QuorixError, SecurityContext,
    SegmentUlid,
};
use quorix_index::{
    DocValuesSectionWriter, FieldInfoEntry, FieldInfosProto, QsegReader, QsegSegmentReader,
    QsegWriter, SectionKind, SegmentReader,
};

fn field_entry(field_id: u32, name: &str, field_type: &str, multi_valued: bool) -> FieldInfoEntry {
    FieldInfoEntry {
        field_id,
        name: name.to_owned(),
        field_type: field_type.to_owned(),
        indexed: false,
        stored: false,
        doc_values: true,
        multi_valued,
        norms: false,
        has_positions: false,
        has_offsets: false,
        analyzer: None,
        similarity: None,
    }
}

fn build_mixed_segment(
    ulid_seed: u128,
    users: Vec<Option<&str>>,
    categories: Vec<Option<&str>>,
    latencies: Vec<Option<f64>>,
    codes: Vec<Option<i64>>,
    flags: Vec<Option<bool>>,
    multi_scores: Vec<Vec<f64>>,
) -> Arc<dyn SegmentReader> {
    let doc_count = users.len() as u32;
    let ulid = SegmentUlid::from_bytes(ulid_seed.to_le_bytes());
    let mut qseg = QsegWriter::new(ulid, doc_count).expect("qseg writer");
    let field_infos = FieldInfosProto {
        schema_version: 1,
        fields: vec![
            field_entry(1, "user_id", "keyword", false),
            field_entry(2, "category", "keyword", false),
            field_entry(3, "latency", "double", false),
            field_entry(4, "code", "long", false),
            field_entry(5, "ok", "boolean", false),
            field_entry(6, "scores", "double", true),
        ],
    };
    qseg.add_field_infos(&field_infos).expect("field infos");

    let mut dv = DocValuesSectionWriter::new(doc_count).expect("dv writer");
    let user_bytes: Vec<Option<&[u8]>> = users.into_iter().map(|o| o.map(str::as_bytes)).collect();
    dv.add_sorted_keyword_column(FieldId::new(1), &user_bytes)
        .expect("user_id col");
    let cat_bytes: Vec<Option<&[u8]>> = categories
        .into_iter()
        .map(|o| o.map(str::as_bytes))
        .collect();
    dv.add_sorted_keyword_column(FieldId::new(2), &cat_bytes)
        .expect("category col");
    dv.add_f64_column(FieldId::new(3), &latencies)
        .expect("latency col");
    dv.add_i64_column(FieldId::new(4), &codes)
        .expect("code col");
    dv.add_bool_column(FieldId::new(5), &flags).expect("ok col");
    dv.add_multi_f64_column(FieldId::new(6), &multi_scores)
        .expect("scores col");

    let (dv_bytes, _) = dv.finish().expect("dv finish");
    qseg.add_section(SectionKind::DocValues, dv_bytes)
        .expect("add dv section");
    let (raw, _) = qseg.into_bytes().expect("qseg finish");
    let reader = Arc::new(QsegReader::open_bytes(raw).expect("open qseg"));
    Arc::new(QsegSegmentReader::from_qseg(reader, None, None).expect("from_qseg"))
}

fn build_user_segment(ulid_seed: u128, users: &[String]) -> Arc<dyn SegmentReader> {
    let doc_count = users.len() as u32;
    let ulid = SegmentUlid::from_bytes(ulid_seed.to_le_bytes());
    let mut qseg = QsegWriter::new(ulid, doc_count).expect("qseg writer");
    let field_infos = FieldInfosProto {
        schema_version: 1,
        fields: vec![field_entry(1, "user_id", "keyword", false)],
    };
    qseg.add_field_infos(&field_infos).expect("field infos");
    let mut dv = DocValuesSectionWriter::new(doc_count).expect("dv writer");
    let user_bytes: Vec<Option<&[u8]>> = users.iter().map(|s| Some(s.as_bytes())).collect();
    dv.add_sorted_keyword_column(FieldId::new(1), &user_bytes)
        .expect("user_id col");
    let (dv_bytes, _) = dv.finish().expect("dv finish");
    qseg.add_section(SectionKind::DocValues, dv_bytes)
        .expect("add dv section");
    let (raw, _) = qseg.into_bytes().expect("qseg finish");
    let reader = Arc::new(QsegReader::open_bytes(raw).expect("open qseg"));
    Arc::new(QsegSegmentReader::from_qseg(reader, None, None).expect("from_qseg"))
}

fn build_latency_segment(ulid_seed: u128, values: Vec<Option<f64>>) -> Arc<dyn SegmentReader> {
    let doc_count = values.len() as u32;
    let ulid = SegmentUlid::from_bytes(ulid_seed.to_le_bytes());
    let mut qseg = QsegWriter::new(ulid, doc_count).expect("qseg writer");
    let field_infos = FieldInfosProto {
        schema_version: 1,
        fields: vec![field_entry(1, "latency", "double", false)],
    };
    qseg.add_field_infos(&field_infos).expect("field infos");
    let mut dv = DocValuesSectionWriter::new(doc_count).expect("dv writer");
    dv.add_f64_column(FieldId::new(1), &values)
        .expect("latency col");
    let (dv_bytes, _) = dv.finish().expect("dv finish");
    qseg.add_section(SectionKind::DocValues, dv_bytes)
        .expect("add dv section");
    let (raw, _) = qseg.into_bytes().expect("qseg finish");
    let reader = Arc::new(QsegReader::open_bytes(raw).expect("open qseg"));
    Arc::new(QsegSegmentReader::from_qseg(reader, None, None).expect("from_qseg"))
}

fn extract_cardinality(res: &AggResult) -> u64 {
    match res {
        AggResult::Metric(MetricResult::Cardinality { value }) => *value,
        other => panic!("expected Cardinality result, got {other:?}"),
    }
}

fn extract_percentiles(res: &AggResult) -> &PercentilesResult {
    match res {
        AggResult::Metric(MetricResult::Percentiles(p)) => p,
        other => panic!("expected Percentiles result, got {other:?}"),
    }
}

fn get_keyed_val(p: &PercentilesResult, key: &str) -> Option<f64> {
    match p {
        PercentilesResult::Keyed { values, .. } => *values.get(key).expect("missing key"),
        other => panic!("expected keyed PercentilesResult, got {other:?}"),
    }
}

// ---------------------------------------------------------------------------
// Parser tests
// ---------------------------------------------------------------------------

#[test]
fn parser_defaults_and_clamping() {
    let tree = parse_aggs(
        r#"{
            "c_default": { "cardinality": { "field": "user_id" } },
            "c_low": { "cardinality": { "field": "user_id", "precision_threshold": 0 } },
            "c_high": { "cardinality": { "field": "user_id", "precision_threshold": 999999 } },
            "p_default": { "percentiles": { "field": "latency" } },
            "p_hdr": {
                "percentiles": {
                    "field": "latency",
                    "percents": [50, 99.9],
                    "keyed": false,
                    "hdr": { "number_of_significant_value_digits": 4 }
                }
            },
            "pr_td": {
                "percentile_ranks": {
                    "field": "latency",
                    "values": [10, 50, 100],
                    "tdigest": { "compression": 200 }
                }
            }
        }"#,
    )
    .expect("parse valid sketch aggs");

    match &tree.get("c_default").unwrap().kind {
        AggKind::Metric(MetricAggSpec::Cardinality(s)) => {
            assert_eq!(
                s.precision_threshold,
                DEFAULT_CARDINALITY_PRECISION_THRESHOLD
            );
        }
        other => panic!("unexpected {other:?}"),
    }
    match &tree.get("c_low").unwrap().kind {
        AggKind::Metric(MetricAggSpec::Cardinality(s)) => assert_eq!(s.precision_threshold, 1),
        other => panic!("unexpected {other:?}"),
    }
    match &tree.get("c_high").unwrap().kind {
        AggKind::Metric(MetricAggSpec::Cardinality(s)) => assert_eq!(s.precision_threshold, 40_000),
        other => panic!("unexpected {other:?}"),
    }
    match &tree.get("p_default").unwrap().kind {
        AggKind::Metric(MetricAggSpec::Percentiles(s)) => {
            assert_eq!(s.percents, DEFAULT_PERCENTILES);
            assert!(s.keyed);
            assert_eq!(s.method, PercentileMethod::TDigest { compression: 100.0 });
        }
        other => panic!("unexpected {other:?}"),
    }
    match &tree.get("p_hdr").unwrap().kind {
        AggKind::Metric(MetricAggSpec::Percentiles(s)) => {
            assert!(!s.keyed);
            assert_eq!(
                s.method,
                PercentileMethod::Hdr {
                    number_of_significant_value_digits: 4
                }
            );
        }
        other => panic!("unexpected {other:?}"),
    }
    match &tree.get("pr_td").unwrap().kind {
        AggKind::Metric(MetricAggSpec::PercentileRanks(s)) => {
            assert_eq!(s.values, vec![10.0, 50.0, 100.0]);
            assert_eq!(s.method, PercentileMethod::TDigest { compression: 200.0 });
        }
        other => panic!("unexpected {other:?}"),
    }
}

#[test]
fn parser_rejects_invalid_sketch_options() {
    // Both tdigest and hdr.
    assert!(
        parse_aggs(r#"{ "p": { "percentiles": { "field": "x", "tdigest": {}, "hdr": {} } } }"#)
            .is_err()
    );
    // HDR digits out of range.
    assert!(
        parse_aggs(
            r#"{ "p": { "percentiles": { "field": "x", "hdr": { "number_of_significant_value_digits": 6 } } } }"#
        )
        .is_err()
    );
    // Zero digits are a valid setting.
    assert!(
        parse_aggs(
            r#"{ "p": { "percentiles": { "field": "x", "hdr": { "number_of_significant_value_digits": 0 } } } }"#
        )
        .is_ok()
    );
    // Negative compression.
    assert!(
        parse_aggs(
            r#"{ "p": { "percentiles": { "field": "x", "tdigest": { "compression": -1 } } } }"#
        )
        .is_err()
    );
    // Missing values in percentile_ranks.
    assert!(parse_aggs(r#"{ "pr": { "percentile_ranks": { "field": "x" } } }"#).is_err());
    // Out-of-range percent.
    assert!(
        parse_aggs(r#"{ "p": { "percentiles": { "field": "x", "percents": [101] } } }"#).is_err()
    );
}

// ---------------------------------------------------------------------------
// Cardinality (HyperLogLog++) tests
// ---------------------------------------------------------------------------

#[test]
fn hll_sparse_to_dense_and_associative_merge() {
    let mut a = HllPlusPlus::new(512);
    let mut b = HllPlusPlus::new(512);
    let mut c = HllPlusPlus::new(512);

    // Sparse exact.
    for i in 0..200_u64 {
        a.insert_bytes(format!("u-{i}").as_bytes());
    }
    assert!(a.is_sparse());
    assert_eq!(a.estimate(), 200);

    // Overlapping sparse merge.
    for i in 100..300_u64 {
        b.insert_bytes(format!("u-{i}").as_bytes());
    }
    assert!(b.is_sparse());
    let mut ab = a.clone();
    ab.merge(&b);
    assert!(ab.is_sparse());
    assert_eq!(ab.estimate(), 300);

    // Push c into dense mode (10_000 distincts > 512 threshold).
    for i in 200..10_200_u64 {
        c.insert_bytes(format!("u-{i}").as_bytes());
    }
    c.compact_sparse_and_maybe_promote();
    assert!(c.is_dense());

    // Sparse + Dense vs Dense + Sparse parity.
    let mut s_plus_d = a.clone();
    s_plus_d.merge(&c);
    let mut d_plus_s = c.clone();
    d_plus_s.merge(&a);
    assert_eq!(s_plus_d.estimate(), d_plus_s.estimate());

    let est = s_plus_d.estimate() as f64;
    let truth = 10_200.0;
    let rel_err = (est - truth).abs() / truth;
    assert!(
        rel_err < 0.08,
        "expected < 8% error at p=9, got est={est}, truth={truth}, rel_err={rel_err:.4}"
    );
}

#[test]
fn cardinality_exact_low_high_scale_and_missing_multi_segment() {
    // Low-cardinality exact + heavy duplicates (ordinal dedup fast-path).
    let mut users_s1 = Vec::new();
    let mut users_s2 = Vec::new();
    for i in 0..500 {
        users_s1.push(Some(match i % 5 {
            0 => "alice",
            1 => "bob",
            2 => "carol",
            3 => "dave",
            _ => "eve",
        }));
    }
    for i in 0..500 {
        users_s2.push(if i % 10 == 0 {
            None
        } else if i % 2 == 0 {
            Some("alice")
        } else {
            Some("frank")
        });
    }
    let seg1 = build_mixed_segment(
        1,
        users_s1,
        vec![Some("cat"); 500],
        vec![Some(10.0); 500],
        vec![Some(200); 500],
        vec![Some(true); 500],
        vec![vec![1.0]; 500],
    );
    let seg2 = build_mixed_segment(
        2,
        users_s2,
        vec![Some("cat"); 500],
        vec![Some(20.0); 500],
        vec![Some(404); 500],
        vec![Some(false); 500],
        vec![vec![2.0]; 500],
    );
    let segments = vec![seg1, seg2];
    let sec = SecurityContext::unrestricted();

    let tree = parse_aggs(
        r#"{
            "uniq_users": { "cardinality": { "field": "user_id" } },
            "uniq_users_missing": { "cardinality": { "field": "user_id", "missing": "N/A" } },
            "uniq_codes": { "cardinality": { "field": "code" } },
            "uniq_flags": { "cardinality": { "field": "ok" } }
        }"#,
    )
    .expect("parse");

    let res = execute_aggs(&tree, &segments, &sec, None).expect("exec");
    assert_eq!(extract_cardinality(&res["uniq_users"]), 6);
    assert_eq!(extract_cardinality(&res["uniq_users_missing"]), 7);
    assert_eq!(extract_cardinality(&res["uniq_codes"]), 2);
    assert_eq!(extract_cardinality(&res["uniq_flags"]), 2);

    // 60,000 distinct values across 3 segments (with overlap) using HLL++ dense mode.
    let seg_a_users: Vec<String> = (0..25_000).map(|i| format!("user-{i:06}")).collect();
    let seg_b_users: Vec<String> = (20_000..45_000).map(|i| format!("user-{i:06}")).collect();
    let seg_c_users: Vec<String> = (40_000..60_000).map(|i| format!("user-{i:06}")).collect();
    let big_segments = vec![
        build_user_segment(10, &seg_a_users),
        build_user_segment(11, &seg_b_users),
        build_user_segment(12, &seg_c_users),
    ];
    let big_tree = parse_aggs(
        r#"{ "uniq": { "cardinality": { "field": "user_id", "precision_threshold": 16000 } } }"#,
    )
    .expect("parse");
    let big_res = execute_aggs(&big_tree, &big_segments, &sec, None).expect("exec");
    let est = extract_cardinality(&big_res["uniq"]) as f64;
    let truth = 60_000.0;
    let rel_err = (est - truth).abs() / truth;
    assert!(
        rel_err < 0.02,
        "expected < 2% error on 60K distincts, got est={est}, truth={truth}, rel_err={rel_err:.4}"
    );
}

#[test]
fn cardinality_empty_and_fls_denied() {
    let sec = SecurityContext::unrestricted();
    let tree = parse_aggs(r#"{ "u": { "cardinality": { "field": "user_id" } } }"#).expect("parse");
    let empty_res = execute_aggs(&tree, &[], &sec, None).expect("empty exec");
    assert_eq!(extract_cardinality(&empty_res["u"]), 0);

    let seg = build_mixed_segment(
        20,
        vec![Some("u1"), Some("u2"), Some("u3")],
        vec![Some("a"), Some("a"), Some("b")],
        vec![Some(10.0), Some(20.0), Some(30.0)],
        vec![Some(1), Some(2), Some(3)],
        vec![Some(true), Some(false), Some(true)],
        vec![vec![1.0], vec![2.0], vec![3.0]],
    );
    let fls_sec = sec.with_fls(quorix_common::FlsPolicy::Exclude(vec![
        "user_id".to_owned(),
    ]));
    let fls_res = execute_aggs(&tree, &[seg], &fls_sec, None).expect("fls exec");
    assert_eq!(extract_cardinality(&fls_res["u"]), 0);
}

// ---------------------------------------------------------------------------
// Percentiles & Percentile Ranks (TDigest & HDR) tests
// ---------------------------------------------------------------------------

#[test]
fn tdigest_and_hdr_accuracy_uniform_skewed_bimodal_multi_segment() {
    // 1. Uniform [1..=10_000] split across 2 segments.
    let s1_vals: Vec<Option<f64>> = (1..=5_000).map(|i| Some(i as f64)).collect();
    let s2_vals: Vec<Option<f64>> = (5_001..=10_000).map(|i| Some(i as f64)).collect();
    let uniform_segs = vec![
        build_latency_segment(30, s1_vals),
        build_latency_segment(31, s2_vals),
    ];
    let sec = SecurityContext::unrestricted();

    let tree = parse_aggs(
        r#"{
            "p_td": {
                "percentiles": {
                    "field": "latency",
                    "percents": [1, 25, 50, 75, 95, 99],
                    "tdigest": { "compression": 200 }
                }
            },
            "p_hdr": {
                "percentiles": {
                    "field": "latency",
                    "percents": [1, 25, 50, 75, 95, 99],
                    "hdr": { "number_of_significant_value_digits": 3 }
                }
            },
            "pr_td": {
                "percentile_ranks": {
                    "field": "latency",
                    "values": [2500, 5000, 7500, 9500],
                    "tdigest": { "compression": 200 }
                }
            },
            "pr_hdr": {
                "percentile_ranks": {
                    "field": "latency",
                    "values": [2500, 5000, 7500, 9500],
                    "hdr": { "number_of_significant_value_digits": 3 }
                }
            }
        }"#,
    )
    .expect("parse");

    let res = execute_aggs(&tree, &uniform_segs, &sec, None).expect("exec");
    let p_td = extract_percentiles(&res["p_td"]);
    let p_hdr = extract_percentiles(&res["p_hdr"]);
    let pr_td = extract_percentiles(&res["pr_td"]);
    let pr_hdr = extract_percentiles(&res["pr_hdr"]);

    for (key, expected) in [
        ("25.0", 2500.0),
        ("50.0", 5000.0),
        ("75.0", 7500.0),
        ("95.0", 9500.0),
        ("99.0", 9900.0),
    ] {
        let td_v = get_keyed_val(p_td, key).expect("td val");
        let hdr_v = get_keyed_val(p_hdr, key).expect("hdr val");
        assert!(
            ((td_v - expected).abs() / expected) < 0.01,
            "tdigest p{key} mismatch: got {td_v}, expected {expected}"
        );
        assert!(
            ((hdr_v - expected).abs() / expected) < 0.01,
            "hdr p{key} mismatch: got {hdr_v}, expected {expected}"
        );
    }

    for (key, expected) in [
        ("2500.0", 25.0),
        ("5000.0", 50.0),
        ("7500.0", 75.0),
        ("9500.0", 95.0),
    ] {
        let td_r = get_keyed_val(pr_td, key).expect("td rank");
        let hdr_r = get_keyed_val(pr_hdr, key).expect("hdr rank");
        assert!(
            (td_r - expected).abs() < 1.0,
            "tdigest rank({key}) mismatch: got {td_r}, expected {expected}"
        );
        assert!(
            (hdr_r - expected).abs() < 1.0,
            "hdr rank({key}) mismatch: got {hdr_r}, expected {expected}"
        );
    }

    // 2. Bimodal distribution with negative & fractional values.
    let mut td = TDigest::new(200.0);
    let mut hdr = HdrHistogram::new(3);
    for i in 0..2_000 {
        let v = if i < 1_000 {
            -50.0 + (i as f64) * 0.01
        } else {
            1_000.0 + ((i - 1_000) as f64) * 0.5
        };
        td.push(v);
        hdr.record(v);
    }
    let td_p25 = td.quantile(25.0).unwrap();
    let hdr_p25 = hdr.quantile(25.0).unwrap();
    let td_p75 = td.quantile(75.0).unwrap();
    let hdr_p75 = hdr.quantile(75.0).unwrap();
    assert!((td_p25 - (-45.0)).abs() < 0.5, "td_p25={td_p25}");
    assert!((hdr_p25 - (-45.0)).abs() < 0.5, "hdr_p25={hdr_p25}");
    assert!((td_p75 - 1_250.0).abs() < 5.0, "td_p75={td_p75}");
    assert!((hdr_p75 - 1_250.0).abs() < 5.0, "hdr_p75={hdr_p75}");
}

#[test]
fn tdigest_and_hdr_associative_merge_and_skewed() {
    let mut td_all = TDigest::new(100.0);
    let mut td_a = TDigest::new(100.0);
    let mut td_b = TDigest::new(100.0);

    let mut hdr_all = HdrHistogram::new(3);
    let mut hdr_a = HdrHistogram::new(3);
    let mut hdr_b = HdrHistogram::new(3);

    for i in 1..=10_000 {
        // Skewed exponential-like distribution.
        let v = (i as f64 / 100.0).powi(2);
        td_all.push(v);
        hdr_all.record(v);
        if i % 2 == 0 {
            td_a.push(v);
            hdr_a.record(v);
        } else {
            td_b.push(v);
            hdr_b.record(v);
        }
    }

    td_a.merge(&td_b);
    hdr_a.merge(&hdr_b);

    for p in [50.0, 90.0, 99.0] {
        let e_all = td_all.quantile(p).unwrap();
        let e_merge = td_a.quantile(p).unwrap();
        assert!(
            ((e_all - e_merge).abs() / e_all.max(1.0)) < 0.02,
            "tdigest merge drift at p{p}: all={e_all}, merged={e_merge}"
        );
        // HDR histogram merge is exact.
        assert_eq!(hdr_all.quantile(p), hdr_a.quantile(p));
    }
}

#[test]
fn percentiles_keyed_vs_unkeyed_empty_null_and_multi_valued() {
    let sec = SecurityContext::unrestricted();
    let tree = parse_aggs(
        r#"{
            "p_keyed": { "percentiles": { "field": "scores", "percents": [50, 90], "keyed": true } },
            "p_unkeyed": { "percentiles": { "field": "scores", "percents": [50, 90], "keyed": false } },
            "pr_unkeyed": { "percentile_ranks": { "field": "scores", "values": [20, 80], "keyed": false } }
        }"#,
    )
    .expect("parse");

    // Empty set -> JSON nulls.
    let empty_res = execute_aggs(&tree, &[], &sec, None).expect("empty");
    let empty_json = format_aggregations_json(&empty_res).expect("json");
    assert!(empty_json.contains(r#""50.0":null"#), "got {empty_json}");
    assert!(
        empty_json.contains(r#"{"key":50.0,"value":null}"#),
        "got {empty_json}"
    );

    // Multi-valued numeric Doc Values.
    let seg = build_mixed_segment(
        40,
        vec![Some("u1"), Some("u2")],
        vec![Some("a"), Some("a")],
        vec![Some(1.0), Some(2.0)],
        vec![Some(1), Some(2)],
        vec![Some(true), Some(true)],
        vec![vec![10.0, 20.0, 30.0], vec![70.0, 80.0, 90.0]],
    );
    let res = execute_aggs(&tree, &[seg], &sec, None).expect("exec");
    let json = format_aggregations_json(&res).expect("json");
    assert!(json.contains(r#""p_keyed":{"values":{"#), "got {json}");
    assert!(
        json.contains(r#""p_unkeyed":{"values":[{"key":50.0,"value":"#),
        "got {json}"
    );
    assert!(
        json.contains(r#""pr_unkeyed":{"values":[{"key":20.0,"value":"#),
        "got {json}"
    );
}

#[test]
fn terms_auto_collect_mode_switches_to_breadth_first_for_sketches() {
    for sub in [
        r#"{ "u": { "cardinality": { "field": "user_id" } } }"#,
        r#"{ "p": { "percentiles": { "field": "latency" } } }"#,
        r#"{ "pr": { "percentile_ranks": { "field": "latency", "values": [10] } } }"#,
    ] {
        let json =
            format!(r#"{{ "cats": {{ "terms": {{ "field": "category" }}, "aggs": {sub} }} }}"#);
        let tree = parse_aggs(&json).expect("parse");
        let spec_node = tree.get("cats").unwrap();
        let AggKind::Terms(ref tspec) = spec_node.kind else {
            panic!("expected terms");
        };
        assert_eq!(tspec.collect_mode, TermsCollectMode::Auto);
        assert!(
            should_use_breadth_first(tspec, &spec_node.sub_aggs),
            "Auto should select BreadthFirst for {sub}"
        );
    }

    // End-to-end nested execution inside terms buckets.
    let seg = build_mixed_segment(
        50,
        vec![Some("u1"), Some("u2"), Some("u1"), Some("u3"), Some("u4")],
        vec![Some("a"), Some("a"), Some("a"), Some("b"), Some("b")],
        vec![Some(10.0), Some(20.0), Some(30.0), Some(100.0), Some(200.0)],
        vec![Some(1), Some(1), Some(2), Some(3), Some(4)],
        vec![Some(true); 5],
        vec![vec![1.0]; 5],
    );
    let sec = SecurityContext::unrestricted();
    let tree = parse_aggs(
        r#"{
            "cats": {
                "terms": { "field": "category" },
                "aggs": {
                    "uniq_users": { "cardinality": { "field": "user_id" } },
                    "p50": { "percentiles": { "field": "latency", "percents": [50] } },
                    "rank": { "percentile_ranks": { "field": "latency", "values": [25] } }
                }
            }
        }"#,
    )
    .expect("parse");
    let res = execute_aggs(&tree, &[seg], &sec, None).expect("exec");
    let AggResult::Terms(ref terms_res) = res["cats"] else {
        panic!("expected terms result");
    };
    assert_eq!(terms_res.buckets.len(), 2);
    // Bucket "a" has 3 docs, 2 unique users (u1, u2), p50 ~= 20.0.
    let bucket_a = &terms_res.buckets[0];
    assert_eq!(bucket_a.doc_count, 3);
    assert_eq!(extract_cardinality(&bucket_a.sub_aggs["uniq_users"]), 2);
    let a_p50 = get_keyed_val(extract_percentiles(&bucket_a.sub_aggs["p50"]), "50.0").unwrap();
    assert!((a_p50 - 20.0).abs() < 1.0, "a_p50={a_p50}");
    // Bucket "b" has 2 docs, 2 unique users (u3, u4); OpenSearch 3.10.1 TDigest reports p50 = 200.0.
    let bucket_b = &terms_res.buckets[1];
    assert_eq!(bucket_b.doc_count, 2);
    assert_eq!(extract_cardinality(&bucket_b.sub_aggs["uniq_users"]), 2);
    let b_p50 = get_keyed_val(extract_percentiles(&bucket_b.sub_aggs["p50"]), "50.0").unwrap();
    assert!((b_p50 - 200.0).abs() < 10.0, "b_p50={b_p50}");
}

#[test]
fn sketch_circuit_breaker_and_fls_denial() {
    let seg = build_latency_segment(60, (0..500).map(|i| Some(i as f64)).collect());
    let sec = SecurityContext::unrestricted();

    let tree = parse_aggs(
        r#"{ "p": { "percentiles": { "field": "latency", "hdr": { "number_of_significant_value_digits": 4 } } } }"#,
    )
    .expect("parse");

    // Tiny request breaker must trip with CircuitBreaking (429).
    let limits = BreakerLimits {
        parent: 1_000_000,
        fielddata: 1_000_000,
        request: 1_024,
        in_flight_requests: 1_000_000,
        knn: 1_000_000,
        script: 1_000_000,
    };
    let breaker = CircuitBreakerRegistry::from_limits(limits);
    let err = execute_aggs(&tree, std::slice::from_ref(&seg), &sec, Some(&breaker))
        .expect_err("must trip");
    assert!(
        matches!(err, QuorixError::CircuitBreaking { .. }),
        "expected CircuitBreaking error, got {err:?}"
    );
    // RAII guard must release all reserved bytes on error.
    assert_eq!(breaker.estimated_bytes(BreakerKind::Request), 0);

    // Fail-closed FLS denial returns empty null percentiles.
    let fls_sec = sec.with_fls(quorix_common::FlsPolicy::Exclude(vec![
        "latency".to_owned(),
    ]));
    let fls_res = execute_aggs(&tree, &[seg], &fls_sec, None).expect("fls exec");
    let p = extract_percentiles(&fls_res["p"]);
    assert_eq!(get_keyed_val(p, "50.0"), None);
}
