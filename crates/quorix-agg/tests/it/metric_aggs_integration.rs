//! Integration tests SIMD metric aggregations against real
//! `.qseg` segments via `SegmentReader`'s fail-closed scoped Doc Values API.

use std::sync::Arc;

use quorix_agg::{
    AggKind, AggResult, MetricAggSpec, MetricResult, UPSTREAM_CRATES, WelfordState, execute_aggs,
    execute_aggs_with_masks, format_aggregations_json, parse_aggs, simd_min_max_f64_with_arch,
    simd_sum_f64_with_arch, simd_weighted_sum_f64_with_arch,
};
use quorix_common::{
    BreakerKind, BreakerLimits, CircuitBreakerRegistry, DlsFilter, FieldId, FixedBitset, FlsPolicy,
    QuorixError, SecurityContext, SegmentUlid,
};
use quorix_index::{
    DlsBitsetProvider, DocValuesSectionWriter, FieldInfoEntry, FieldInfosProto, QsegReader,
    QsegSegmentReader, QsegWriter, SectionKind, SegmentReader,
};
use quorix_query::SelectionMask;

const EPS: f64 = 1e-9;

fn assert_rel_close(actual: f64, expected: f64, tol: f64, label: &str) {
    let denom = expected.abs().max(1.0);
    let err = (actual - expected).abs() / denom;
    assert!(
        err <= tol,
        "{label}: actual={actual:.15e}, expected={expected:.15e}, rel_err={err:.3e} > tol={tol:.3e}"
    );
}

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

struct TestSegmentBuilder {
    ulid_seed: u128,
    doc_count: u32,
    price: Vec<Option<f64>>,
    weight: Vec<Option<f64>>,
    qty: Vec<Option<i64>>,
    tags_num: Vec<Vec<i64>>,
    offset_vals: Vec<f64>,
    ts: Vec<Option<i64>>,
    flags: Vec<Option<bool>>,
}

impl TestSegmentBuilder {
    fn build(self) -> Arc<dyn SegmentReader> {
        let ulid = SegmentUlid::from_bytes(self.ulid_seed.to_le_bytes());
        let mut qseg = QsegWriter::new(ulid, self.doc_count).expect("qseg writer");
        let field_infos = FieldInfosProto {
            schema_version: 1,
            fields: vec![
                field_entry(1, "price", "double", false),
                field_entry(2, "weight", "double", false),
                field_entry(3, "qty", "long", false),
                field_entry(4, "tags_num", "long", true),
                field_entry(5, "offset_val", "double", false),
                field_entry(6, "ts", "date", false),
                field_entry(7, "flag", "boolean", false),
            ],
        };
        qseg.add_field_infos(&field_infos).expect("field infos");

        let mut dv = DocValuesSectionWriter::new(self.doc_count).expect("dv writer");
        dv.add_f64_column(FieldId::new(1), &self.price)
            .expect("price col");
        dv.add_f64_column(FieldId::new(2), &self.weight)
            .expect("weight col");
        dv.add_i64_column(FieldId::new(3), &self.qty)
            .expect("qty col");
        dv.add_multi_i64_column(FieldId::new(4), &self.tags_num)
            .expect("tags_num col");
        dv.add_dense_f64_column(FieldId::new(5), &self.offset_vals)
            .expect("offset_val col");
        dv.add_date_millis_column(FieldId::new(6), &self.ts)
            .expect("ts col");
        dv.add_bool_column(FieldId::new(7), &self.flags)
            .expect("flag col");

        let (dv_bytes, _) = dv.finish().expect("dv finish");
        qseg.add_section(SectionKind::DocValues, dv_bytes)
            .expect("add dv section");
        let (raw, _) = qseg.into_bytes().expect("qseg finish");
        let reader = Arc::new(QsegReader::open_bytes(raw).expect("open qseg"));
        Arc::new(QsegSegmentReader::from_qseg(reader, None, None).expect("from_qseg"))
    }
}

struct StaticDlsProvider {
    allowed: Arc<FixedBitset>,
}

impl DlsBitsetProvider for StaticDlsProvider {
    fn dls_bitset(
        &self,
        _segment_ulid: SegmentUlid,
        _sec: &SecurityContext,
    ) -> Option<Arc<FixedBitset>> {
        Some(Arc::clone(&self.allowed))
    }
}

fn build_dls_segment(
    ulid_seed: u128,
    prices: Vec<Option<f64>>,
    allow_fn: impl Fn(u32) -> bool,
) -> Arc<dyn SegmentReader> {
    let doc_count = prices.len() as u32;
    let ulid = SegmentUlid::from_bytes(ulid_seed.to_le_bytes());
    let mut qseg = QsegWriter::new(ulid, doc_count).expect("qseg writer");
    qseg.add_field_infos(&FieldInfosProto {
        schema_version: 1,
        fields: vec![field_entry(1, "price", "double", false)],
    })
    .expect("field infos");
    let mut dv = DocValuesSectionWriter::new(doc_count).expect("dv writer");
    dv.add_f64_column(FieldId::new(1), &prices)
        .expect("price col");
    let (dv_bytes, _) = dv.finish().expect("dv finish");
    qseg.add_section(SectionKind::DocValues, dv_bytes)
        .expect("add dv");
    let (raw, _) = qseg.into_bytes().expect("qseg finish");
    let reader = Arc::new(QsegReader::open_bytes(raw).expect("open qseg"));
    let mut bs = FixedBitset::new_empty(doc_count);
    for d in 0..doc_count {
        if allow_fn(d) {
            bs.set(d);
        }
    }
    let provider: Arc<dyn DlsBitsetProvider> = Arc::new(StaticDlsProvider {
        allowed: Arc::new(bs),
    });
    Arc::new(QsegSegmentReader::from_qseg(reader, None, Some(provider)).expect("from_qseg dls"))
}

#[test]
fn dag_invariant_upstream_crates() {
    assert!(UPSTREAM_CRATES.contains(&"quorix-common"));
    assert!(UPSTREAM_CRATES.contains(&"quorix-index"));
    assert!(UPSTREAM_CRATES.contains(&"quorix-query"));
    assert!(UPSTREAM_CRATES.contains(&"quorix-painless"));
}

#[test]
fn zero_dom_parser_parses_all_8_metrics_and_nested_aggs() {
    let json = r#"{
        "a_avg": { "avg": { "field": "price", "missing": 0, "format": "0.00" } },
        "a_sum": { "sum": { "field": "price" } },
        "a_min": { "min": { "field": "price" } },
        "a_max": { "max": { "field": "price" } },
        "a_cnt": { "value_count": { "field": "price" } },
        "a_stats": { "stats": { "field": "price", "value_type": "double" } },
        "a_ext": {
            "extended_stats": { "field": "price", "sigma": 3.0 },
            "aggs": {
                "nested_sum": { "sum": { "field": "qty" } }
            }
        },
        "a_wavg": {
            "weighted_avg": {
                "value": { "field": "price", "missing": 10.0 },
                "weight": { "field": "weight", "missing": 1.0 },
                "format": "0.0"
            },
            "aggregations": {
                "nested_min": { "min": { "field": "qty" } }
            }
        }
    }"#;

    let tree = parse_aggs(json).expect("parse all 8 metrics");
    assert_eq!(tree.len(), 8);

    let ext = tree.get("a_ext").expect("a_ext");
    assert_eq!(ext.sub_aggs.len(), 1);
    assert!(matches!(
        ext.kind,
        AggKind::Metric(MetricAggSpec::ExtendedStats(ref s)) if (s.sigma - 3.0).abs() < EPS
    ));

    let wavg = tree.get("a_wavg").expect("a_wavg");
    assert_eq!(wavg.sub_aggs.len(), 1);
    assert!(matches!(
        wavg.kind,
        AggKind::Metric(MetricAggSpec::WeightedAvg(ref s))
            if s.value.field == "price"
                && s.value.missing == Some(10.0)
                && s.weight.field == "weight"
                && s.weight.missing == Some(1.0)
    ));

    let bad = parse_aggs("{\n  \"x\": { \"bogus\": { \"field\": \"p\" } }\n}").unwrap_err();
    assert!(
        matches!(&bad, QuorixError::Parsing { reason, .. } if reason == "Unknown aggregation type [bogus]"),
        "{bad:?}"
    );

    let missing_field = parse_aggs(r#"{"x": {"avg": {}}}"#).unwrap_err();
    assert!(
        matches!(&missing_field, QuorixError::IllegalArgument { reason, .. }
            if reason == "Required one of fields [field, script], but none were specified. "),
        "{missing_field:?}"
    );

    let neg_sigma =
        parse_aggs(r#"{"x": {"extended_stats": {"field": "p", "sigma": -1}}}"#).unwrap_err();
    assert!(matches!(neg_sigma, QuorixError::Parsing { .. }));
}

#[test]
fn simd_kernels_match_scalar_reference() {
    let values: Vec<f64> = (0..1025).map(|i| (i as f64) * 0.37 - 100.0).collect();
    let weights: Vec<f64> = (0..1025).map(|i| ((i % 7) + 1) as f64 * 0.5).collect();

    let scalar_sum = simd_sum_f64_with_arch(&values, pulp::Arch::Scalar);
    let simd_sum = simd_sum_f64_with_arch(&values, quorix_agg::default_simd_arch());
    assert_rel_close(simd_sum, scalar_sum, 1e-12, "simd_sum");

    let scalar_mm = simd_min_max_f64_with_arch(&values, pulp::Arch::Scalar).unwrap();
    let simd_mm = simd_min_max_f64_with_arch(&values, quorix_agg::default_simd_arch()).unwrap();
    assert_eq!(simd_mm, scalar_mm);

    let (sws, swt) = simd_weighted_sum_f64_with_arch(&values, &weights, pulp::Arch::Scalar);
    let (vws, vwt) =
        simd_weighted_sum_f64_with_arch(&values, &weights, quorix_agg::default_simd_arch());
    assert_rel_close(vws, sws, 1e-12, "simd_weighted_sum");
    assert_rel_close(vwt, swt, 1e-12, "simd_weight_sum");
}

#[test]
fn all_8_metrics_across_multiple_real_qseg_segments() {
    let seg1 = TestSegmentBuilder {
        ulid_seed: 1,
        doc_count: 5,
        price: vec![Some(10.0), Some(20.0), None, Some(40.0), Some(50.0)],
        weight: vec![Some(1.0), Some(2.0), Some(5.0), Some(3.0), None],
        qty: vec![Some(1), Some(2), Some(3), Some(4), Some(5)],
        tags_num: vec![vec![1, 2], vec![3], vec![], vec![4, 5, 6], vec![7]],
        offset_vals: vec![1e4 + 1.0, 1e4 + 2.0, 1e4 + 3.0, 1e4 + 4.0, 1e4 + 5.0],
        ts: vec![Some(1_000), Some(2_000), None, Some(4_000), Some(5_000)],
        flags: vec![Some(true), Some(false), Some(true), None, Some(true)],
    }
    .build();

    let seg2 = TestSegmentBuilder {
        ulid_seed: 2,
        doc_count: 4,
        price: vec![Some(60.0), Some(70.0), Some(80.0), None],
        weight: vec![Some(2.0), Some(1.0), Some(4.0), Some(10.0)],
        qty: vec![Some(10), Some(20), Some(30), Some(40)],
        tags_num: vec![vec![8], vec![], vec![9, 10], vec![11]],
        offset_vals: vec![1e4 + 6.0, 1e4 + 7.0, 1e4 + 8.0, 1e4 + 9.0],
        ts: vec![Some(6_000), Some(7_000), Some(8_000), Some(9_000)],
        flags: vec![Some(false), Some(false), Some(true), Some(true)],
    }
    .build();

    let query = r#"{
        "p_avg": { "avg": { "field": "price", "format": "0.00" } },
        "p_avg_missing": { "avg": { "field": "price", "missing": 0.0 } },
        "p_sum": { "sum": { "field": "price" } },
        "p_min": { "min": { "field": "price" } },
        "p_max": { "max": { "field": "price" } },
        "p_cnt": { "value_count": { "field": "price" } },
        "p_stats": { "stats": { "field": "price" } },
        "p_ext": { "extended_stats": { "field": "offset_val", "sigma": 2.0 } },
        "p_wavg": {
            "weighted_avg": {
                "value": { "field": "price" },
                "weight": { "field": "weight" }
            }
        },
        "p_wavg_missing": {
            "weighted_avg": {
                "value": { "field": "price", "missing": 5.0 },
                "weight": { "field": "weight", "missing": 1.0 }
            }
        },
        "mv_stats": { "stats": { "field": "tags_num" } },
        "mv_missing_cnt": { "value_count": { "field": "tags_num", "missing": 0 } }
    }"#;

    let tree = parse_aggs(query).expect("parse aggs");
    let sec = SecurityContext::unrestricted();
    let res = execute_aggs(&tree, &[seg1, seg2], &sec, None).expect("execute_aggs");

    // Non-null prices: [10, 20, 40, 50, 60, 70, 80] => n=7, sum=330, avg=330/7
    assert_eq!(
        res["p_cnt"],
        AggResult::Metric(MetricResult::ValueCount { value: 7 })
    );
    match &res["p_avg"] {
        AggResult::Metric(MetricResult::Single {
            value: Some(v),
            value_as_string: Some(_),
        }) => assert_rel_close(*v, 330.0 / 7.0, EPS, "p_avg"),
        other => panic!("unexpected p_avg: {other:?}"),
    }
    match &res["p_avg_missing"] {
        AggResult::Metric(MetricResult::Single { value: Some(v), .. }) => {
            assert_rel_close(*v, 330.0 / 9.0, EPS, "p_avg_missing");
        }
        other => panic!("unexpected p_avg_missing: {other:?}"),
    }
    assert_eq!(
        res["p_sum"],
        AggResult::Metric(MetricResult::Single {
            value: Some(330.0),
            value_as_string: None
        })
    );
    assert_eq!(
        res["p_min"],
        AggResult::Metric(MetricResult::Single {
            value: Some(10.0),
            value_as_string: None
        })
    );
    assert_eq!(
        res["p_max"],
        AggResult::Metric(MetricResult::Single {
            value: Some(80.0),
            value_as_string: None
        })
    );

    match &res["p_stats"] {
        AggResult::Metric(MetricResult::Stats {
            count,
            min,
            max,
            avg,
            sum,
            ..
        }) => {
            assert_eq!(*count, 7);
            assert_eq!(*min, Some(10.0));
            assert_eq!(*max, Some(80.0));
            assert_rel_close(avg.unwrap(), 330.0 / 7.0, EPS, "p_stats.avg");
            assert_rel_close(*sum, 330.0, EPS, "p_stats.sum");
        }
        other => panic!("unexpected p_stats: {other:?}"),
    }

    // Large offset Chan/Welford numerical stability check: 1e4 + {1..=9}
    // Exact variance_population = 60 / 9 = 20/3, variance_sampling = 60 / 8 = 7.5
    match &res["p_ext"] {
        AggResult::Metric(MetricResult::ExtendedStats(ext)) => {
            let exp_mean = 1e4 + 5.0;
            let exp_var_pop: f64 = 20.0 / 3.0;
            let exp_var_samp: f64 = 7.5;
            let exp_sd_pop = exp_var_pop.sqrt();
            let exp_sd_samp = exp_var_samp.sqrt();
            assert_eq!(ext.count, 9);
            assert_rel_close(ext.avg.unwrap(), exp_mean, EPS, "ext.avg");
            assert_rel_close(ext.variance.unwrap(), exp_var_pop, EPS, "ext.variance");
            assert_rel_close(
                ext.variance_population.unwrap(),
                exp_var_pop,
                EPS,
                "ext.var_pop",
            );
            assert_rel_close(
                ext.variance_sampling.unwrap(),
                exp_var_samp,
                EPS,
                "ext.var_samp",
            );
            assert_rel_close(ext.std_deviation.unwrap(), exp_sd_pop, EPS, "ext.sd_pop");
            assert_rel_close(
                ext.std_deviation_sampling.unwrap(),
                exp_sd_samp,
                EPS,
                "ext.sd_samp",
            );
            assert_rel_close(
                ext.std_deviation_bounds.upper.unwrap(),
                exp_mean + 2.0 * exp_sd_pop,
                EPS,
                "ext.upper",
            );
            assert_rel_close(
                ext.std_deviation_bounds.lower_sampling.unwrap(),
                exp_mean - 2.0 * exp_sd_samp,
                EPS,
                "ext.lower_samp",
            );
        }
        other => panic!("unexpected p_ext: {other:?}"),
    }

    // Pairs with both present: (10,1),(20,2),(40,3),(60,2),(70,1),(80,4)
    // ws = 10 + 40 + 120 + 120 + 70 + 320 = 680, w = 13
    match &res["p_wavg"] {
        AggResult::Metric(MetricResult::Single { value: Some(v), .. }) => {
            assert_rel_close(*v, 680.0 / 13.0, EPS, "p_wavg");
        }
        other => panic!("unexpected p_wavg: {other:?}"),
    }

    // With missing (v=5, w=1): adds (5,5), (50,1), (5,10) => ws = 680 + 25 + 50 + 50 = 805, w = 29
    match &res["p_wavg_missing"] {
        AggResult::Metric(MetricResult::Single { value: Some(v), .. }) => {
            assert_rel_close(*v, 805.0 / 29.0, EPS, "p_wavg_missing");
        }
        other => panic!("unexpected p_wavg_missing: {other:?}"),
    }

    // Multi-valued tags_num: 1..=11 => count=11, sum=66, avg=6, min=1, max=11
    match &res["mv_stats"] {
        AggResult::Metric(MetricResult::Stats {
            count,
            min,
            max,
            avg,
            sum,
            ..
        }) => {
            assert_eq!(*count, 11);
            assert_eq!(*min, Some(1.0));
            assert_eq!(*max, Some(11.0));
            assert_rel_close(avg.unwrap(), 6.0, EPS, "mv_stats.avg");
            assert_rel_close(*sum, 66.0, EPS, "mv_stats.sum");
        }
        other => panic!("unexpected mv_stats: {other:?}"),
    }
    // Two docs had empty tags_num => 11 + 2 = 13
    assert_eq!(
        res["mv_missing_cnt"],
        AggResult::Metric(MetricResult::ValueCount { value: 13 })
    );

    let json = format_aggregations_json(&res).expect("serialize aggregations json");
    let parsed: serde_json::Value = serde_json::from_str(&json).expect("valid json");
    assert_eq!(parsed["p_cnt"]["value"], 7);
    assert_eq!(parsed["p_sum"]["value"], 330.0);
    assert!(parsed["p_avg"]["value_as_string"].is_string());
}

#[test]
fn empty_set_produces_exact_opensearch_null_shapes() {
    let seg = TestSegmentBuilder {
        ulid_seed: 10,
        doc_count: 3,
        price: vec![None, None, None],
        weight: vec![Some(0.0), Some(0.0), Some(0.0)],
        qty: vec![None, None, None],
        tags_num: vec![vec![], vec![], vec![]],
        offset_vals: vec![0.0, 0.0, 0.0],
        ts: vec![None, None, None],
        flags: vec![None, None, None],
    }
    .build();

    let tree = parse_aggs(
        r#"{
            "avg": { "avg": { "field": "price" } },
            "sum": { "sum": { "field": "price" } },
            "min": { "min": { "field": "price" } },
            "max": { "max": { "field": "price" } },
            "cnt": { "value_count": { "field": "price" } },
            "stats": { "stats": { "field": "price" } },
            "ext": { "extended_stats": { "field": "price" } },
            "wavg": { "weighted_avg": { "value": { "field": "price" }, "weight": { "field": "weight" } } }
        }"#,
    )
    .expect("parse");

    let res = execute_aggs(&tree, &[seg], &SecurityContext::unrestricted(), None).expect("exec");
    let v: serde_json::Value =
        serde_json::from_str(&format_aggregations_json(&res).unwrap()).unwrap();

    assert!(v["avg"]["value"].is_null());
    assert_eq!(v["sum"]["value"], 0.0);
    assert!(v["min"]["value"].is_null());
    assert!(v["max"]["value"].is_null());
    assert_eq!(v["cnt"]["value"], 0);
    assert_eq!(v["stats"]["count"], 0);
    assert!(v["stats"]["min"].is_null());
    assert!(v["stats"]["max"].is_null());
    assert!(v["stats"]["avg"].is_null());
    assert_eq!(v["stats"]["sum"], 0.0);
    assert_eq!(v["ext"]["count"], 0);
    assert_eq!(v["ext"]["sum"], 0.0);
    assert!(v["ext"]["sum_of_squares"].is_null());
    assert!(v["ext"]["variance"].is_null());
    assert!(v["ext"]["variance_population"].is_null());
    assert!(v["ext"]["variance_sampling"].is_null());
    assert!(v["ext"]["std_deviation"].is_null());
    assert!(v["ext"]["std_deviation_bounds"]["upper"].is_null());
    assert!(v["ext"]["std_deviation_bounds"]["lower_sampling"].is_null());
    assert!(v["wavg"]["value"].is_null());
}

#[test]
fn welford_parallel_merge_stability_on_large_offsets() {
    let mut w1 = WelfordState::new();
    let mut w2 = WelfordState::new();
    for i in 0..500 {
        w1.push(1e4 + (i as f64));
    }
    for i in 500..1000 {
        w2.push(1e4 + (i as f64));
    }
    w1.merge(&w2);
    // Exact variance of 0..1000: (n^2 - 1) / 12
    let exp_var_pop = (1000.0_f64 * 1000.0 - 1.0) / 12.0;
    let exp_var_samp = exp_var_pop * 1000.0 / 999.0;
    assert_rel_close(
        w1.variance_population().unwrap(),
        exp_var_pop,
        1e-10,
        "var_pop",
    );
    assert_rel_close(
        w1.variance_sampling().unwrap(),
        exp_var_samp,
        1e-10,
        "var_samp",
    );
}

#[test]
fn circuit_breaker_trips_on_low_limit_and_releases_on_drop() {
    let seg = TestSegmentBuilder {
        ulid_seed: 20,
        doc_count: 10,
        price: (0..10).map(|i| Some(i as f64)).collect(),
        weight: (0..10).map(|_| Some(1.0)).collect(),
        qty: (0..10).map(|i| Some(i as i64)).collect(),
        tags_num: (0..10).map(|_| vec![]).collect(),
        offset_vals: (0..10).map(|i| i as f64).collect(),
        ts: (0..10).map(|i| Some(i as i64)).collect(),
        flags: (0..10).map(|_| Some(true)).collect(),
    }
    .build();

    let tree = parse_aggs(r#"{"s": {"stats": {"field": "price"}}}"#).unwrap();

    // Low limit trips BreakerKind::Request with HTTP 429.
    let low_limits = BreakerLimits {
        parent: 256,
        request: 128,
        in_flight_requests: 256,
        fielddata: 256,
        knn: 256,
        script: 256,
    };
    let low_breaker = CircuitBreakerRegistry::with_batch_size(low_limits, 0);
    let err = execute_aggs(
        &tree,
        std::slice::from_ref(&seg),
        &SecurityContext::unrestricted(),
        Some(&low_breaker),
    )
    .unwrap_err();
    assert!(matches!(err, QuorixError::CircuitBreaking { .. }));
    assert_eq!(err.status_code(), 429);
    assert_eq!(low_breaker.tripped_count(BreakerKind::Request), 1);
    assert_eq!(low_breaker.estimated_bytes(BreakerKind::Request), 0);

    // Sufficient limit succeeds and releases all reserved bytes on return.
    let ok_limits = BreakerLimits {
        parent: 1024 * 1024,
        request: 1024 * 1024,
        in_flight_requests: 1024 * 1024,
        fielddata: 1024 * 1024,
        knn: 1024 * 1024,
        script: 1024 * 1024,
    };
    let ok_breaker = CircuitBreakerRegistry::with_batch_size(ok_limits, 0);
    let _res = execute_aggs(
        &tree,
        &[seg],
        &SecurityContext::unrestricted(),
        Some(&ok_breaker),
    )
    .expect("within limit");
    assert_eq!(ok_breaker.estimated_bytes(BreakerKind::Request), 0);
    assert_eq!(ok_breaker.estimated_bytes(BreakerKind::Parent), 0);
}

#[test]
fn fls_denial_and_dls_filtering_fail_closed() {
    let seg = build_dls_segment(
        30,
        vec![Some(10.0), Some(20.0), Some(30.0), Some(40.0), Some(50.0)],
        |d| d % 2 == 0, // only docs 0, 2, 4 visible => 10, 30, 50
    );
    let tree = parse_aggs(r#"{"s": {"stats": {"field": "price"}}}"#).unwrap();

    // FLS exclude denies access to `price` => empty stats (zero leak).
    let fls_sec =
        SecurityContext::unrestricted().with_fls(FlsPolicy::Exclude(vec!["price".to_owned()]));
    let fls_res = execute_aggs(&tree, std::slice::from_ref(&seg), &fls_sec, None).unwrap();
    match &fls_res["s"] {
        AggResult::Metric(MetricResult::Stats {
            count, sum, avg, ..
        }) => {
            assert_eq!(*count, 0);
            assert_eq!(*sum, 0.0);
            assert!(avg.is_none());
        }
        other => panic!("unexpected fls_res: {other:?}"),
    }

    // DLS restricts to even docs (10, 30, 50) => count=3, sum=90, avg=30.
    let dls_sec = SecurityContext::unrestricted().with_dls(DlsFilter::Predicate {
        expr_hash: 1,
        raw_query_json: r#"{"term":{"even":true}}"#.to_owned(),
        has_user_substitution: false,
    });
    let dls_res = execute_aggs(&tree, std::slice::from_ref(&seg), &dls_sec, None).unwrap();
    match &dls_res["s"] {
        AggResult::Metric(MetricResult::Stats {
            count,
            min,
            max,
            avg,
            sum,
            ..
        }) => {
            assert_eq!(*count, 3);
            assert_eq!(*min, Some(10.0));
            assert_eq!(*max, Some(50.0));
            assert_rel_close(avg.unwrap(), 30.0, EPS, "dls.avg");
            assert_rel_close(*sum, 90.0, EPS, "dls.sum");
        }
        other => panic!("unexpected dls_res: {other:?}"),
    }

    // SelectionMask further filters to doc 0 and doc 2 => 10, 30.
    let mask_res = execute_aggs_with_masks(
        &tree,
        &[seg],
        &dls_sec,
        None,
        |_seg_idx, _base_doc, mask: &mut SelectionMask| {
            mask.set(0);
            mask.set(1); // DLS-excluded!
            mask.set(2);
        },
    )
    .unwrap();
    match &mask_res["s"] {
        AggResult::Metric(MetricResult::Stats { count, sum, .. }) => {
            assert_eq!(*count, 2);
            assert_rel_close(*sum, 40.0, EPS, "mask_dls.sum");
        }
        other => panic!("unexpected mask_res: {other:?}"),
    }
}
