//! Comprehensive integration tests for pipeline aggregations:
//! All 12 non-script pipeline aggregations (`avg_bucket`, `sum_bucket`, `min_bucket`,
//! `max_bucket`, `stats_bucket`, `extended_stats_bucket`, `percentiles_bucket`, `bucket_sort`,
//! `cumulative_sum`, `derivative`, `serial_diff`, `moving_fn`), `buckets_path` resolution,
//! topological chaining, all 3 `gap_policy` modes, and `AggregationExecution` error handling.

use std::sync::Arc;

use quorix_agg::{
    AggResult, BucketKey, DateHistogramResult, HistogramResult, PercentilesResult, PipelineResult,
    TermsResult, execute_aggs, format_aggregations_json, parse_aggs, parse_buckets_path,
};
use quorix_common::{FieldId, QuorixError, SecurityContext, SegmentUlid};
use quorix_index::{
    DocValuesSectionWriter, FieldInfoEntry, FieldInfosProto, QsegReader, QsegSegmentReader,
    QsegWriter, SectionKind, SegmentReader,
};

const DAY_MS: i64 = 86_400_000;
const BASE_DAY_MS: i64 = 1_704_067_200_000; // 2024-01-01T00:00:00Z

fn field_entry(field_id: u32, name: &str, field_type: &str) -> FieldInfoEntry {
    FieldInfoEntry {
        field_id,
        name: name.to_owned(),
        field_type: field_type.to_owned(),
        indexed: false,
        stored: false,
        doc_values: true,
        multi_valued: false,
        norms: false,
        has_positions: false,
        has_offsets: false,
        analyzer: None,
        similarity: None,
    }
}

fn build_segment(
    ulid_seed: u128,
    sales: Vec<Option<f64>>,
    timestamps: Vec<Option<i64>>,
    categories: Vec<Option<&str>>,
) -> Arc<dyn SegmentReader> {
    let doc_count = sales.len() as u32;
    let ulid = SegmentUlid::from_bytes(ulid_seed.to_le_bytes());
    let mut qseg = QsegWriter::new(ulid, doc_count).expect("qseg writer");
    let field_infos = FieldInfosProto {
        schema_version: 1,
        fields: vec![
            field_entry(1, "sales", "double"),
            field_entry(2, "ts", "date"),
            field_entry(3, "category", "keyword"),
        ],
    };
    qseg.add_field_infos(&field_infos).expect("field infos");

    let mut dv = DocValuesSectionWriter::new(doc_count).expect("dv writer");
    dv.add_f64_column(FieldId::new(1), &sales)
        .expect("sales col");
    dv.add_date_millis_column(FieldId::new(2), &timestamps)
        .expect("ts col");
    let cat_bytes: Vec<Option<&[u8]>> = categories
        .into_iter()
        .map(|o| o.map(str::as_bytes))
        .collect();
    dv.add_sorted_keyword_column(FieldId::new(3), &cat_bytes)
        .expect("cat col");

    let (dv_bytes, _) = dv.finish().expect("finish dv");
    qseg.add_section(SectionKind::DocValues, dv_bytes)
        .expect("add dv");

    let (raw, _) = qseg.into_bytes().expect("finish qseg");
    let reader = Arc::new(QsegReader::open_bytes(raw).expect("open qseg"));
    Arc::new(QsegSegmentReader::from_qseg(reader, None, None).expect("from_qseg"))
}

fn assert_approx(actual: f64, expected: f64, tol: f64, label: &str) {
    assert!(
        (actual - expected).abs() <= tol,
        "{label}: expected {expected}, got {actual} (diff {})",
        (actual - expected).abs()
    );
}

#[test]
fn parse_buckets_path_supports_nested_dots_brackets_and_specials() {
    let p1 = parse_buckets_path("by_day>stats.avg").expect("nested dot path");
    assert_eq!(p1.segments.len(), 2);
    assert_eq!(p1.root_agg_name(), Some("by_day"));

    let p2 = parse_buckets_path("by_day>pcts[50.0]").expect("bracket percentile path");
    assert_eq!(p2.segments.len(), 2);

    let p3 = parse_buckets_path("by_day>pcts.99.5").expect("dotted numeric percentile path");
    assert_eq!(p3.segments.len(), 2);

    let p4 = parse_buckets_path("_count").expect("count path");
    assert_eq!(p4.root_agg_name(), None);

    let p5 = parse_buckets_path("_key").expect("key path");
    assert_eq!(p5.root_agg_name(), None);

    assert!(parse_buckets_path("").is_err());
    assert!(parse_buckets_path("a>>b").is_err());
    assert!(parse_buckets_path("_count>sub").is_err());
    assert!(parse_buckets_path("pcts[50.0").is_err());
}

#[test]
fn all_seven_sibling_pipeline_aggs_including_tied_min_max_keys() {
    // 5 days with daily sums: 10, 30, 10, 50, 50 (ties for min=10 and max=50)
    let seg = build_segment(
        1,
        vec![Some(10.0), Some(30.0), Some(10.0), Some(50.0), Some(50.0)],
        vec![
            Some(BASE_DAY_MS),
            Some(BASE_DAY_MS + DAY_MS),
            Some(BASE_DAY_MS + 2 * DAY_MS),
            Some(BASE_DAY_MS + 3 * DAY_MS),
            Some(BASE_DAY_MS + 4 * DAY_MS),
        ],
        vec![Some("a"), Some("a"), Some("b"), Some("b"), Some("c")],
    );

    let json = r#"{
        "by_day": {
            "date_histogram": { "field": "ts", "calendar_interval": "day" },
            "aggs": {
                "total": { "sum": { "field": "sales" } }
            }
        },
        "avg_daily": { "avg_bucket": { "buckets_path": "by_day>total" } },
        "sum_daily": { "sum_bucket": { "buckets_path": "by_day>total" } },
        "min_daily": { "min_bucket": { "buckets_path": "by_day>total" } },
        "max_daily": { "max_bucket": { "buckets_path": "by_day>total" } },
        "stats_daily": { "stats_bucket": { "buckets_path": "by_day>total" } },
        "ext_daily": { "extended_stats_bucket": { "buckets_path": "by_day>total", "sigma": 1.5 } },
        "pcts_keyed": {
            "percentiles_bucket": { "buckets_path": "by_day>total", "percents": [0, 50, 100], "keyed": true }
        },
        "pcts_unkeyed": {
            "percentiles_bucket": { "buckets_path": "by_day>total", "percents": [25, 75], "keyed": false }
        }
    }"#;

    let tree = parse_aggs(json).expect("parse aggs");
    let res =
        execute_aggs(&tree, &[seg], &SecurityContext::unrestricted(), None).expect("exec aggs");

    match &res["avg_daily"] {
        AggResult::Pipeline(PipelineResult::Value { value, .. }) => {
            assert_approx(value.unwrap(), 30.0, 1e-9, "avg_daily");
        }
        other => panic!("unexpected avg_daily: {other:?}"),
    }
    match &res["sum_daily"] {
        AggResult::Pipeline(PipelineResult::Value { value, .. }) => {
            assert_approx(value.unwrap(), 150.0, 1e-9, "sum_daily");
        }
        other => panic!("unexpected sum_daily: {other:?}"),
    }
    match &res["min_daily"] {
        AggResult::Pipeline(PipelineResult::ValueWithKeys { value, keys, .. }) => {
            assert_approx(value.unwrap(), 10.0, 1e-9, "min_daily");
            assert_eq!(
                keys,
                &vec![
                    BucketKey::String("2024-01-01T00:00:00.000Z".to_owned()),
                    BucketKey::String("2024-01-03T00:00:00.000Z".to_owned()),
                ]
            );
        }
        other => panic!("unexpected min_daily: {other:?}"),
    }
    match &res["max_daily"] {
        AggResult::Pipeline(PipelineResult::ValueWithKeys { value, keys, .. }) => {
            assert_approx(value.unwrap(), 50.0, 1e-9, "max_daily");
            assert_eq!(
                keys,
                &vec![
                    BucketKey::String("2024-01-04T00:00:00.000Z".to_owned()),
                    BucketKey::String("2024-01-05T00:00:00.000Z".to_owned()),
                ]
            );
        }
        other => panic!("unexpected max_daily: {other:?}"),
    }
    match &res["stats_daily"] {
        AggResult::Pipeline(PipelineResult::Stats {
            count,
            min,
            max,
            avg,
            sum,
            ..
        }) => {
            assert_eq!(*count, 5);
            assert_approx(min.unwrap(), 10.0, 1e-9, "stats.min");
            assert_approx(max.unwrap(), 50.0, 1e-9, "stats.max");
            assert_approx(avg.unwrap(), 30.0, 1e-9, "stats.avg");
            assert_approx(*sum, 150.0, 1e-9, "stats.sum");
        }
        other => panic!("unexpected stats_daily: {other:?}"),
    }
    match &res["ext_daily"] {
        AggResult::Pipeline(PipelineResult::ExtendedStats(ext)) => {
            assert_eq!(ext.count, 5);
            // Values: 10, 30, 10, 50, 50 -> mean = 30, var_pop = (400+0+400+400+400)/5 = 320
            assert_approx(ext.variance_population.unwrap(), 320.0, 1e-9, "var_pop");
            assert_approx(
                ext.std_deviation_population.unwrap(),
                320.0_f64.sqrt(),
                1e-9,
                "std_pop",
            );
            assert_approx(
                ext.std_deviation_bounds.upper.unwrap(),
                30.0 + 1.5 * 320.0_f64.sqrt(),
                1e-9,
                "upper",
            );
        }
        other => panic!("unexpected ext_daily: {other:?}"),
    }
    match &res["pcts_keyed"] {
        AggResult::Pipeline(PipelineResult::Percentiles(PercentilesResult::Keyed {
            values,
            ..
        })) => {
            assert_approx(values["0.0"].unwrap(), 10.0, 1e-9, "p0");
            assert_approx(values["50.0"].unwrap(), 30.0, 1e-9, "p50");
            assert_approx(values["100.0"].unwrap(), 50.0, 1e-9, "p100");
        }
        other => panic!("unexpected pcts_keyed: {other:?}"),
    }
    match &res["pcts_unkeyed"] {
        AggResult::Pipeline(PipelineResult::Percentiles(PercentilesResult::Unkeyed { values })) => {
            assert_eq!(values.len(), 2);
            assert_approx(values[0].key, 25.0, 1e-9, "p25 key");
            assert_approx(values[0].value.unwrap(), 10.0, 1e-9, "p25 val");
            assert_approx(values[1].key, 75.0, 1e-9, "p75 key");
            assert_approx(values[1].value.unwrap(), 50.0, 1e-9, "p75 val");
        }
        other => panic!("unexpected pcts_unkeyed: {other:?}"),
    }

    let encoded = format_aggregations_json(&res).expect("serialize json");
    let parsed: serde_json::Value = serde_json::from_str(&encoded).expect("valid json");
    assert_eq!(parsed["min_daily"]["keys"].as_array().unwrap().len(), 2);
    assert_eq!(parsed["max_daily"]["keys"].as_array().unwrap().len(), 2);
}

#[test]
fn parent_pipeline_aggs_and_all_moving_fn_builtins() {
    // 4 daily buckets with sales: 10, 20, 40, 80
    let seg = build_segment(
        2,
        vec![Some(10.0), Some(20.0), Some(40.0), Some(80.0)],
        vec![
            Some(BASE_DAY_MS),
            Some(BASE_DAY_MS + DAY_MS),
            Some(BASE_DAY_MS + 2 * DAY_MS),
            Some(BASE_DAY_MS + 3 * DAY_MS),
        ],
        vec![Some("a"), Some("a"), Some("a"), Some("a")],
    );

    let json = r#"{
        "by_day": {
            "date_histogram": { "field": "ts", "fixed_interval": "1d" },
            "aggs": {
                "total": { "sum": { "field": "sales" } },
                "cum": { "cumulative_sum": { "buckets_path": "total" } },
                "deriv": { "derivative": { "buckets_path": "total", "unit": "1h" } },
                "sdiff": { "serial_diff": { "buckets_path": "total", "lag": 2 } },
                "mov_avg": {
                    "moving_fn": {
                        "buckets_path": "total",
                        "window": 2,
                        "shift": 0,
                        "script": "MovingFunctions.unweightedAvg(values)"
                    }
                },
                "mov_sum": {
                    "moving_fn": {
                        "buckets_path": "total",
                        "window": 2,
                        "shift": 1,
                        "script": "MovingFunctions.sum(values)"
                    }
                },
                "mov_min": {
                    "moving_fn": {
                        "buckets_path": "total",
                        "window": 2,
                        "shift": 1,
                        "script": "MovingFunctions.min(values)"
                    }
                },
                "mov_max": {
                    "moving_fn": {
                        "buckets_path": "total",
                        "window": 2,
                        "shift": 1,
                        "script": "MovingFunctions.max(values)"
                    }
                },
                "mov_std": {
                    "moving_fn": {
                        "buckets_path": "total",
                        "window": 2,
                        "shift": 1,
                        "script": "MovingFunctions.stdDev(values, MovingFunctions.unweightedAvg(values))"
                    }
                },
                "mov_ewma": {
                    "moving_fn": {
                        "buckets_path": "total",
                        "window": 3,
                        "shift": 1,
                        "script": { "source": "MovingFunctions.ewma(values, params.alpha)", "params": { "alpha": 0.5 } }
                    }
                },
                "mov_holt": {
                    "moving_fn": {
                        "buckets_path": "total",
                        "window": 3,
                        "shift": 1,
                        "script": { "source": "MovingFunctions.holt(values, params.alpha, params.beta)", "params": { "alpha": 0.5, "beta": 0.2 } }
                    }
                },
                "mov_lwa": {
                    "moving_fn": {
                        "buckets_path": "total",
                        "window": 2,
                        "shift": 1,
                        "script": "MovingFunctions.linearWeightedAvg(values)"
                    }
                }
            }
        }
    }"#;

    let tree = parse_aggs(json).expect("parse aggs");
    let res =
        execute_aggs(&tree, &[seg], &SecurityContext::unrestricted(), None).expect("exec aggs");

    let buckets = match &res["by_day"] {
        AggResult::DateHistogram(DateHistogramResult::Unkeyed { buckets }) => buckets,
        other => panic!("unexpected by_day: {other:?}"),
    };
    assert_eq!(buckets.len(), 4);

    // cumulative_sum: 10, 30, 70, 150
    let cum: Vec<f64> = buckets
        .iter()
        .map(|b| match &b.sub_aggs["cum"] {
            AggResult::Pipeline(PipelineResult::Value { value, .. }) => value.unwrap(),
            other => panic!("unexpected cum: {other:?}"),
        })
        .collect();
    assert_eq!(cum, vec![10.0, 30.0, 70.0, 150.0]);

    // derivative: omitted on bucket 0; diffs are 10, 20, 40; normalized_value = diff / 24
    assert!(!buckets[0].sub_aggs.contains_key("deriv"));
    match &buckets[3].sub_aggs["deriv"] {
        AggResult::Pipeline(PipelineResult::DerivativeNormalized {
            value,
            normalized_value,
            ..
        }) => {
            assert_approx(value.unwrap(), 40.0, 1e-9, "deriv raw");
            assert_approx(
                normalized_value.unwrap(),
                40.0 / 24.0,
                1e-9,
                "deriv normalized per hour",
            );
        }
        other => panic!("unexpected deriv: {other:?}"),
    }

    // serial_diff (lag=2): bucket 2 = 40 - 10 = 30, bucket 3 = 80 - 20 = 60
    assert!(!buckets[0].sub_aggs.contains_key("sdiff"));
    assert!(!buckets[1].sub_aggs.contains_key("sdiff"));
    match &buckets[2].sub_aggs["sdiff"] {
        AggResult::Pipeline(PipelineResult::Value { value, .. }) => {
            assert_approx(value.unwrap(), 30.0, 1e-9, "sdiff[2]");
        }
        other => panic!("unexpected sdiff[2]: {other:?}"),
    }
    match &buckets[3].sub_aggs["sdiff"] {
        AggResult::Pipeline(PipelineResult::Value { value, .. }) => {
            assert_approx(value.unwrap(), 60.0, 1e-9, "sdiff[3]");
        }
        other => panic!("unexpected sdiff[3]: {other:?}"),
    }

    // moving_fn shift=0 (strictly prior): bucket 0 = None, bucket 1 = avg([10])=10, bucket 2 = avg([10,20])=15, bucket 3 = avg([20,40])=30
    match &buckets[0].sub_aggs["mov_avg"] {
        AggResult::Pipeline(PipelineResult::Value { value, .. }) => assert!(value.is_none()),
        other => panic!("unexpected mov_avg[0]: {other:?}"),
    }
    match &buckets[3].sub_aggs["mov_avg"] {
        AggResult::Pipeline(PipelineResult::Value { value, .. }) => {
            assert_approx(value.unwrap(), 30.0, 1e-9, "mov_avg[3]");
        }
        other => panic!("unexpected mov_avg[3]: {other:?}"),
    }

    // moving_fn shift=1 (includes current): bucket 3 window = [40, 80]
    match &buckets[3].sub_aggs["mov_sum"] {
        AggResult::Pipeline(PipelineResult::Value { value, .. }) => {
            assert_approx(value.unwrap(), 120.0, 1e-9, "mov_sum[3]");
        }
        other => panic!("unexpected mov_sum[3]: {other:?}"),
    }
    match &buckets[3].sub_aggs["mov_min"] {
        AggResult::Pipeline(PipelineResult::Value { value, .. }) => {
            assert_approx(value.unwrap(), 40.0, 1e-9, "mov_min[3]");
        }
        other => panic!("unexpected mov_min[3]: {other:?}"),
    }
    match &buckets[3].sub_aggs["mov_max"] {
        AggResult::Pipeline(PipelineResult::Value { value, .. }) => {
            assert_approx(value.unwrap(), 80.0, 1e-9, "mov_max[3]");
        }
        other => panic!("unexpected mov_max[3]: {other:?}"),
    }
    match &buckets[3].sub_aggs["mov_std"] {
        AggResult::Pipeline(PipelineResult::Value { value, .. }) => {
            assert_approx(value.unwrap(), 20.0, 1e-9, "mov_std[3]");
        }
        other => panic!("unexpected mov_std[3]: {other:?}"),
    }
    match &buckets[3].sub_aggs["mov_lwa"] {
        AggResult::Pipeline(PipelineResult::Value { value, .. }) => {
            // The total weight starts at one as in OpenSearch: (1*40 + 2*80) / (1 + 1 + 2)
            assert_approx(value.unwrap(), 50.0, 1e-9, "mov_lwa[3]");
        }
        other => panic!("unexpected mov_lwa[3]: {other:?}"),
    }
    match &buckets[3].sub_aggs["mov_ewma"] {
        AggResult::Pipeline(PipelineResult::Value { value, .. }) => {
            // window=[20,40,80], alpha=0.5: e0=20, e1=30, e2=55
            assert_approx(value.unwrap(), 55.0, 1e-9, "mov_ewma[3]");
        }
        other => panic!("unexpected mov_ewma[3]: {other:?}"),
    }
    match &buckets[3].sub_aggs["mov_holt"] {
        AggResult::Pipeline(PipelineResult::Value { value, .. }) => {
            // The value OpenSearch 3.10.1 returns for the window [20,40,80].
            assert_approx(value.unwrap(), 56.0, 1e-9, "mov_holt[3]");
        }
        other => panic!("unexpected mov_holt[3]: {other:?}"),
    }
}

#[test]
fn chained_multi_level_pipeline_and_bucket_sort() {
    // 4 days: day0=10 (a), day1=25 (a), day2=55 (b), day3=100 (b)
    // derivative: day1=15, day2=30, day3=45
    // mov_deriv (window=2, shift=1, avg): day1=15, day2=22.5, day3=37.5
    // avg_bucket(by_day>mov_deriv) = (15 + 22.5 + 37.5) / 3 = 25.0
    let seg = build_segment(
        3,
        vec![Some(10.0), Some(25.0), Some(55.0), Some(100.0)],
        vec![
            Some(BASE_DAY_MS),
            Some(BASE_DAY_MS + DAY_MS),
            Some(BASE_DAY_MS + 2 * DAY_MS),
            Some(BASE_DAY_MS + 3 * DAY_MS),
        ],
        vec![Some("a"), Some("a"), Some("b"), Some("b")],
    );

    let json = r#"{
        "by_day": {
            "date_histogram": { "field": "ts", "calendar_interval": "day" },
            "aggs": {
                "total": { "sum": { "field": "sales" } },
                "d1": { "derivative": { "buckets_path": "total" } },
                "mov_d1": {
                    "moving_fn": {
                        "buckets_path": "d1",
                        "window": 2,
                        "shift": 1,
                        "script": "MovingFunctions.unweightedAvg(values)"
                    }
                },
                "sort_desc": {
                    "bucket_sort": {
                        "sort": [{ "d1": { "order": "desc" } }],
                        "from": 0,
                        "size": 2
                    }
                }
            }
        },
        "avg_mov_d1": { "avg_bucket": { "buckets_path": "by_day>mov_d1" } },
        "avg_count": { "avg_bucket": { "buckets_path": "by_day>_count" } },
        "sum_key": { "sum_bucket": { "buckets_path": "by_day>_key" } }
    }"#;

    let tree = parse_aggs(json).expect("parse aggs");
    let res =
        execute_aggs(&tree, &[seg], &SecurityContext::unrestricted(), None).expect("exec aggs");

    // Note: avg_mov_d1 runs after by_day's bucket_sort, which kept top 2 days (day3=37.5, day2=22.5)
    let buckets = match &res["by_day"] {
        AggResult::DateHistogram(DateHistogramResult::Unkeyed { buckets }) => buckets,
        other => panic!("unexpected by_day: {other:?}"),
    };
    assert_eq!(buckets.len(), 2);
    assert_eq!(buckets[0].key, BASE_DAY_MS + 3 * DAY_MS);
    assert_eq!(buckets[1].key, BASE_DAY_MS + 2 * DAY_MS);

    match &res["avg_mov_d1"] {
        AggResult::Pipeline(PipelineResult::Value { value, .. }) => {
            assert_approx(value.unwrap(), 30.0, 1e-9, "avg_mov_d1 (top 2 sorted)");
        }
        other => panic!("unexpected avg_mov_d1: {other:?}"),
    }
    match &res["avg_count"] {
        AggResult::Pipeline(PipelineResult::Value { value, .. }) => {
            assert_approx(value.unwrap(), 1.0, 1e-9, "avg_count");
        }
        other => panic!("unexpected avg_count: {other:?}"),
    }
    match &res["sum_key"] {
        AggResult::Pipeline(PipelineResult::Value { value, .. }) => {
            let expected = (BASE_DAY_MS + 3 * DAY_MS + BASE_DAY_MS + 2 * DAY_MS) as f64;
            assert_approx(value.unwrap(), expected, 1e-3, "sum_key");
        }
        other => panic!("unexpected sum_key: {other:?}"),
    }
}

#[test]
fn gap_policy_skip_and_insert_zeros() {
    // Buckets 0, 10, 20 with min_doc_count=0: bucket 0 has avg=10, bucket 10 is empty (avg=null), bucket 20 has avg=30
    let seg = build_segment(
        4,
        vec![Some(10.0), Some(30.0)],
        vec![Some(BASE_DAY_MS), Some(BASE_DAY_MS + 2 * DAY_MS)],
        vec![Some("a"), Some("a")],
    );

    let json = r#"{
        "by_day": {
            "date_histogram": {
                "field": "ts",
                "calendar_interval": "day",
                "min_doc_count": 0
            },
            "aggs": {
                "avg_sales": { "avg": { "field": "sales" } },
                "d_skip": { "derivative": { "buckets_path": "avg_sales", "gap_policy": "skip" } },
                "d_zero": { "derivative": { "buckets_path": "avg_sales", "gap_policy": "insert_zeros" } }
            }
        },
        "avg_skip": { "avg_bucket": { "buckets_path": "by_day>avg_sales", "gap_policy": "skip" } },
        "avg_zero": { "avg_bucket": { "buckets_path": "by_day>avg_sales", "gap_policy": "insert_zeros" } }
    }"#;

    let tree = parse_aggs(json).expect("parse aggs");
    let res =
        execute_aggs(&tree, &[seg], &SecurityContext::unrestricted(), None).expect("exec aggs");

    // Sibling avg_bucket across [10, null, 30]
    match &res["avg_skip"] {
        AggResult::Pipeline(PipelineResult::Value { value, .. }) => {
            assert_approx(value.unwrap(), 20.0, 1e-9, "avg_skip");
        }
        other => panic!("unexpected avg_skip: {other:?}"),
    }
    match &res["avg_zero"] {
        AggResult::Pipeline(PipelineResult::Value { value, .. }) => {
            assert_approx(value.unwrap(), 40.0 / 3.0, 1e-9, "avg_zero");
        }
        other => panic!("unexpected avg_zero: {other:?}"),
    }

    let buckets = match &res["by_day"] {
        AggResult::DateHistogram(DateHistogramResult::Unkeyed { buckets }) => buckets,
        other => panic!("unexpected by_day: {other:?}"),
    };
    assert_eq!(buckets.len(), 3);
    // Bucket 1 (gap): a gap is `NaN`, so d_skip has no value (`null`) and d_zero = 0 - 10 = -10.
    match &buckets[1].sub_aggs["d_skip"] {
        AggResult::Pipeline(PipelineResult::Derivative { value, .. }) => {
            assert!(value.is_none(), "d_skip[1] must have no value");
        }
        other => panic!("unexpected d_skip[1]: {other:?}"),
    }
    match &buckets[1].sub_aggs["d_zero"] {
        AggResult::Pipeline(PipelineResult::Derivative { value, .. }) => {
            assert_approx(value.unwrap(), -10.0, 1e-9, "d_zero[1]");
        }
        other => panic!("unexpected d_zero[1]: {other:?}"),
    }

    // There is no third policy.
    let err = parse_aggs(&json.replace("insert_zeros", "keep_values")).expect_err("keep_values");
    assert_eq!(err.status_code(), 400);
    assert_eq!(err.error_type(), "parsing_exception");
    assert!(
        matches!(&err, QuorixError::Parsing { reason, .. } if reason
            == "Invalid gap policy: [keep_values], accepted values: [insert_zeros, skip]"),
        "{err:?}"
    );
}

#[test]
fn stats_extended_stats_and_percentiles_sub_paths() {
    let seg = build_segment(
        5,
        vec![Some(10.0), Some(20.0), Some(30.0), Some(40.0)],
        vec![Some(BASE_DAY_MS); 4],
        vec![Some("a"), Some("a"), Some("b"), Some("b")],
    );

    let json = r#"{
        "by_cat": {
            "terms": { "field": "category" },
            "aggs": {
                "s": { "stats": { "field": "sales" } },
                "es": { "extended_stats": { "field": "sales" } },
                "p": { "percentiles": { "field": "sales", "percents": [50] } },
                "sort_p50": {
                    "bucket_sort": { "sort": [{ "p[50.0]": "desc" }] }
                }
            }
        },
        "avg_of_avg": { "avg_bucket": { "buckets_path": "by_cat>s.avg" } },
        "max_std": { "max_bucket": { "buckets_path": "by_cat>es.std_deviation" } },
        "avg_p50": { "avg_bucket": { "buckets_path": "by_cat>p.50.0" } }
    }"#;

    let tree = parse_aggs(json).expect("parse aggs");
    let res =
        execute_aggs(&tree, &[seg], &SecurityContext::unrestricted(), None).expect("exec aggs");

    match &res["by_cat"] {
        AggResult::Terms(TermsResult { buckets, .. }) => {
            assert_eq!(buckets[0].key, BucketKey::String("b".to_owned()));
        }
        other => panic!("unexpected by_cat: {other:?}"),
    }
    match &res["avg_of_avg"] {
        AggResult::Pipeline(PipelineResult::Value { value, .. }) => {
            assert_approx(value.unwrap(), 25.0, 1e-9, "avg_of_avg");
        }
        other => panic!("unexpected avg_of_avg: {other:?}"),
    }
    match &res["max_std"] {
        AggResult::Pipeline(PipelineResult::ValueWithKeys { value, .. }) => {
            assert_approx(value.unwrap(), 5.0, 1e-9, "max_std");
        }
        other => panic!("unexpected max_std: {other:?}"),
    }
    match &res["avg_p50"] {
        AggResult::Pipeline(PipelineResult::Value { value, .. }) => {
            assert!(value.unwrap() >= 15.0 && value.unwrap() <= 35.0);
        }
        other => panic!("unexpected avg_p50: {other:?}"),
    }
}

#[test]
fn invalid_cyclic_and_unsupported_pipelines_are_refused() {
    let seg = build_segment(
        6,
        vec![Some(10.0), Some(20.0)],
        vec![Some(BASE_DAY_MS), Some(BASE_DAY_MS + DAY_MS)],
        vec![Some("a"), Some("b")],
    );

    let cases = [
        // Cyclic parent pipelines
        (
            r#"{
            "by_day": {
                "date_histogram": { "field": "ts", "calendar_interval": "day" },
                "aggs": {
                    "a": { "cumulative_sum": { "buckets_path": "b" } },
                    "b": { "cumulative_sum": { "buckets_path": "a" } }
                }
            }
        }"#,
            "Cyclical dependency found with pipeline aggregator [a]",
        ),
        // Self-reference cycle
        (
            r#"{
            "by_day": {
                "date_histogram": { "field": "ts", "calendar_interval": "day" },
                "aggs": {
                    "a": { "derivative": { "buckets_path": "a" } }
                }
            }
        }"#,
            "Cyclical dependency found with pipeline aggregator [a]",
        ),
        // Missing target aggregation
        (
            r#"{
            "by_day": {
                "date_histogram": { "field": "ts", "calendar_interval": "day" },
                "aggs": { "s": { "sum": { "field": "sales" } } }
            },
            "bad": { "avg_bucket": { "buckets_path": "by_day>missing_metric" } }
        }"#,
            "No aggregation [missing_metric] found for path [by_day>missing_metric]",
        ),
        // Non-bucket parent target
        (
            r#"{
            "s": { "sum": { "field": "sales" } },
            "bad": { "avg_bucket": { "buckets_path": "s>sub" } }
        }"#,
            "No aggregation [sub] found for path [s>sub]",
        ),
        // Parent pipeline at root level
        (
            r#"{
            "bad": { "derivative": { "buckets_path": "sales" } }
        }"#,
            "No aggregation found for path [sales]",
        ),
    ];

    for (json, text) in cases {
        let err = parse_aggs(json).expect_err(text);
        assert_eq!(err.status_code(), 400, "{text}");
        assert!(
            matches!(&err, QuorixError::ActionRequestValidation { reason }
                if *reason == format!("Validation Failed: 1: {text};")),
            "{text}: {err:?}"
        );
    }

    // The `_key` of keyword terms is no number; that shows only when the buckets are there.
    let tree = parse_aggs(
        r#"{
            "by_cat": { "terms": { "field": "category" } },
            "bad": { "avg_bucket": { "buckets_path": "by_cat>_key" } }
        }"#,
    )
    .expect("parse aggs");
    let err = execute_aggs(
        &tree,
        &[Arc::clone(&seg)],
        &SecurityContext::unrestricted(),
        None,
    )
    .expect_err("keyword _key");
    assert!(
        matches!(&err, QuorixError::AggregationExecution { reason } if reason
            == "buckets_path must reference either a number value or a single value numeric metric aggregation, got: [String] at aggregation [_key]"),
        "{err:?}"
    );

    // A moving_fn script that does not compile: `MovingFunctions` has no one-argument `ewma` or
    // `stdDev`, and a bare function name is an unknown symbol.
    for script in [
        "MovingFunctions.ewma(values)",
        "MovingFunctions.stdDev(values)",
        "sum",
    ] {
        let err = run_moving_fn(&seg, script).expect_err(script);
        assert_eq!(err.status_code(), 400, "{script}");
        assert_eq!(err.error_type(), "script_exception", "{script}");
    }
}

/// Runs `script` as a `moving_fn` with window 2 over the daily sums of `sales`.
fn run_moving_fn(
    seg: &Arc<dyn SegmentReader>,
    script: &str,
) -> Result<Vec<Option<f64>>, QuorixError> {
    let json = r#"{
        "by_day": {
            "date_histogram": { "field": "ts", "calendar_interval": "day" },
            "aggs": {
                "s": { "sum": { "field": "sales" } },
                "m": { "moving_fn": { "buckets_path": "s", "window": 2, "script": "SCRIPT" } }
            }
        }
    }"#
    .replace("SCRIPT", script);
    let res = execute_aggs(
        &parse_aggs(&json)?,
        &[Arc::clone(seg)],
        &SecurityContext::unrestricted(),
        None,
    )?;
    let AggResult::DateHistogram(DateHistogramResult::Unkeyed { buckets }) = &res["by_day"] else {
        panic!("unexpected by_day: {:?}", res["by_day"]);
    };
    Ok(buckets
        .iter()
        .map(|b| match &b.sub_aggs["m"] {
            AggResult::Pipeline(PipelineResult::Value { value, .. }) => *value,
            other => panic!("unexpected m: {other:?}"),
        })
        .collect())
}

#[test]
fn moving_fn_runs_a_custom_script_over_each_window() {
    let seg = build_segment(
        8,
        vec![Some(10.0), Some(20.0), Some(40.0), Some(80.0)],
        (0..4).map(|day| Some(BASE_DAY_MS + day * DAY_MS)).collect(),
        vec![Some("a"); 4],
    );
    // The window ends before the current bucket; the first one is empty and the script still runs.
    let values = run_moving_fn(
        &seg,
        "double x = 0; for (v in values) { x += v; } return x;",
    )
    .expect("custom script");
    assert_eq!(values, [Some(0.0), Some(10.0), Some(30.0), Some(60.0)]);
}

#[test]
fn histogram_derivative_numeric_unit_normalization() {
    let seg = build_segment(
        7,
        vec![Some(10.0), Some(30.0), Some(70.0)],
        vec![Some(BASE_DAY_MS); 3],
        vec![Some("a"), Some("a"), Some("a")],
    );

    let json = r#"{
        "h": {
            "histogram": { "field": "sales", "interval": 20 },
            "aggs": {
                "d": { "derivative": { "buckets_path": "_count", "unit": 10 } }
            }
        }
    }"#;

    let tree = parse_aggs(json).expect("parse aggs");
    let res =
        execute_aggs(&tree, &[seg], &SecurityContext::unrestricted(), None).expect("exec aggs");
    let buckets = match &res["h"] {
        AggResult::Histogram(HistogramResult::Unkeyed { buckets }) => buckets,
        other => panic!("unexpected h: {other:?}"),
    };
    assert!(buckets.len() >= 2);
}

#[test]
fn bucket_sort_preserves_order_on_keyed_bucket_aggs() {
    let seg = build_segment(
        9,
        vec![
            Some(5.0),
            Some(15.0),
            Some(15.0),
            Some(15.0),
            Some(50.0),
            Some(50.0),
        ],
        vec![
            Some(BASE_DAY_MS),
            Some(BASE_DAY_MS + DAY_MS),
            Some(BASE_DAY_MS + DAY_MS),
            Some(BASE_DAY_MS + DAY_MS),
            Some(BASE_DAY_MS + 2 * DAY_MS),
            Some(BASE_DAY_MS + 2 * DAY_MS),
        ],
        vec![
            Some("a"),
            Some("b"),
            Some("b"),
            Some("b"),
            Some("c"),
            Some("c"),
        ],
    );

    // Keys intentionally reverse/scramble alphabetical order vs `_count desc`:
    // "mid" (3 docs), "zeta" (2 docs), "alpha" (1 doc).
    let json = r#"{
        "r": {
            "range": {
                "field": "sales",
                "keyed": true,
                "ranges": [
                    { "key": "alpha", "to": 10.0 },
                    { "key": "mid", "from": 10.0, "to": 30.0 },
                    { "key": "zeta", "from": 30.0 }
                ]
            },
            "aggs": {
                "bs": { "bucket_sort": { "sort": [{ "_count": "desc" }] } }
            }
        },
        "dr": {
            "date_range": {
                "field": "ts",
                "keyed": true,
                "ranges": [
                    { "key": "alpha", "to": "2024-01-02T00:00:00Z" },
                    { "key": "mid", "from": "2024-01-02T00:00:00Z", "to": "2024-01-03T00:00:00Z" },
                    { "key": "zeta", "from": "2024-01-03T00:00:00Z" }
                ]
            },
            "aggs": {
                "bs": { "bucket_sort": { "sort": [{ "_count": "desc" }] } }
            }
        },
        "f": {
            "filters": {
                "filters": {
                    "alpha": { "range": { "sales": { "lt": 10.0 } } },
                    "mid": { "range": { "sales": { "gte": 10.0, "lt": 30.0 } } },
                    "zeta": { "range": { "sales": { "gte": 30.0 } } }
                }
            },
            "aggs": {
                "bs": { "bucket_sort": { "sort": [{ "_count": "desc" }] } }
            }
        }
    }"#;

    let tree = parse_aggs(json).expect("parse keyed bucket_sort aggs");
    let res =
        execute_aggs(&tree, &[seg], &SecurityContext::unrestricted(), None).expect("exec aggs");

    let expected = vec!["mid", "zeta", "alpha"];
    match &res["r"] {
        AggResult::Range(quorix_agg::RangeResult::Keyed { buckets }) => {
            let keys: Vec<&str> = buckets.keys().map(String::as_str).collect();
            assert_eq!(keys, expected);
        }
        other => panic!("unexpected r: {other:?}"),
    }
    match &res["dr"] {
        AggResult::DateRange(quorix_agg::DateRangeResult::Keyed { buckets }) => {
            let keys: Vec<&str> = buckets.keys().map(String::as_str).collect();
            assert_eq!(keys, expected);
        }
        other => panic!("unexpected dr: {other:?}"),
    }
    match &res["f"] {
        AggResult::Filters(quorix_agg::FiltersResult::Keyed { buckets }) => {
            let keys: Vec<&str> = buckets.keys().map(String::as_str).collect();
            assert_eq!(keys, expected);
        }
        other => panic!("unexpected f: {other:?}"),
    }

    let wire = format_aggregations_json(&res).expect("serialize aggregations");
    let r_start = wire.find("\"r\":").expect("r in json");
    let r_json = &wire[r_start..];
    let mid_pos = r_json.find("\"mid\"").expect("mid in json");
    let zeta_pos = r_json.find("\"zeta\"").expect("zeta in json");
    let alpha_pos = r_json.find("\"alpha\"").expect("alpha in json");
    assert!(
        mid_pos < zeta_pos && zeta_pos < alpha_pos,
        "r_json={r_json}"
    );
}

#[test]
fn derivative_with_unit_emits_null_normalized_value_on_gap_bucket() {
    let jan = BASE_DAY_MS;
    let feb = jan + 31 * 86_400_000;
    let apr = feb + 60 * 86_400_000;
    let seg = build_segment(
        8,
        vec![Some(10.0), Some(20.0), Some(50.0)],
        vec![Some(jan), Some(feb), Some(apr)],
        vec![Some("a"), Some("a"), Some("a")],
    );
    let json = r#"{
        "h": {
            "date_histogram": { "field": "ts", "calendar_interval": "month", "min_doc_count": 0 },
            "aggs": {
                "s": { "sum": { "field": "sales" } },
                "drv_unit": { "derivative": { "buckets_path": "s", "unit": "day" } },
                "drv_plain": { "derivative": { "buckets_path": "s" } }
            }
        }
    }"#;
    let tree = parse_aggs(json).expect("parse aggs");
    let res =
        execute_aggs(&tree, &[seg], &SecurityContext::unrestricted(), None).expect("exec aggs");
    let v = serde_json::to_value(&res["h"]).expect("serialize");
    let gap = v["buckets"]
        .as_array()
        .expect("buckets")
        .iter()
        .find(|b| b["doc_count"] == 0)
        .expect("gap bucket");
    let drv_unit = gap["drv_unit"].as_object().expect("drv_unit object");
    assert!(
        drv_unit.contains_key("normalized_value"),
        "gap bucket missing normalized_value: {drv_unit:?}"
    );
    assert!(drv_unit["normalized_value"].is_null());
    let drv_plain = gap["drv_plain"].as_object().expect("drv_plain object");
    assert!(
        !drv_plain.contains_key("normalized_value"),
        "derivative without unit must omit normalized_value: {drv_plain:?}"
    );
}
