//! Comprehensive integration tests for histogram and range aggregations:
//! `histogram`, `date_histogram`, `auto_date_histogram`, `range`, `date_range`, and `ip_range`.

use std::sync::Arc;

use quorix_agg::{
    AggResult, DateHistogramResult, DateRangeResult, HistogramResult, IpRangeResult, MetricResult,
    RangeResult, execute_aggs, format_aggregations_json, parse_aggs, parse_date_math_ms,
    resolve_time_zone,
};
use quorix_common::{
    BreakerKind, BreakerLimits, CircuitBreakerRegistry, FieldId, FlsPolicy, Principal,
    SecurityContext, SegmentUlid, Tenant,
};
use quorix_index::{
    DocValuesSectionWriter, FieldInfoEntry, FieldInfosProto, QsegReader, QsegSegmentReader,
    QsegWriter, SectionKind, SegmentReader,
};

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

fn build_test_segment(
    ulid_seed: u128,
    prices: Vec<Option<f64>>,
    timestamps: Vec<Option<i64>>,
    ips: Vec<Option<&str>>,
    categories: Vec<Option<&str>>,
) -> Arc<dyn SegmentReader> {
    let doc_count = prices.len() as u32;
    let ulid = SegmentUlid::from_bytes(ulid_seed.to_le_bytes());
    let mut qseg = QsegWriter::new(ulid, doc_count).expect("qseg writer");
    let field_infos = FieldInfosProto {
        schema_version: 1,
        fields: vec![
            field_entry(1, "price", "double"),
            field_entry(2, "ts", "date"),
            field_entry(3, "client_ip", "keyword"),
            field_entry(4, "category", "keyword"),
        ],
    };
    qseg.add_field_infos(&field_infos).expect("field infos");

    let mut dv = DocValuesSectionWriter::new(doc_count).expect("dv writer");
    dv.add_f64_column(FieldId::new(1), &prices)
        .expect("price col");
    dv.add_date_millis_column(FieldId::new(2), &timestamps)
        .expect("ts col");
    let ip_bytes: Vec<Option<&[u8]>> = ips.into_iter().map(|o| o.map(str::as_bytes)).collect();
    dv.add_sorted_keyword_column(FieldId::new(3), &ip_bytes)
        .expect("ip col");
    let cat_bytes: Vec<Option<&[u8]>> = categories
        .into_iter()
        .map(|o| o.map(str::as_bytes))
        .collect();
    dv.add_sorted_keyword_column(FieldId::new(4), &cat_bytes)
        .expect("cat col");

    let (dv_bytes, _) = dv.finish().expect("finish dv");
    qseg.add_section(SectionKind::DocValues, dv_bytes)
        .expect("add dv");

    let (raw, _) = qseg.into_bytes().expect("finish qseg");
    let reader = Arc::new(QsegReader::open_bytes(raw).expect("open qseg"));
    Arc::new(QsegSegmentReader::from_qseg(reader, None, None).expect("from_qseg"))
}

#[test]
fn histogram_dense_offset_bounds_min_doc_count_and_keyed() {
    let seg = build_test_segment(
        1,
        vec![
            Some(5.0),
            Some(12.0),
            Some(18.0),
            Some(35.0),
            Some(99.0),
            None,
        ],
        vec![None; 6],
        vec![None; 6],
        vec![
            Some("a"),
            Some("b"),
            Some("b"),
            Some("a"),
            Some("c"),
            Some("d"),
        ],
    );

    let json = r#"{
        "prices": {
            "histogram": {
                "field": "price",
                "interval": 10,
                "offset": 0,
                "min_doc_count": 0,
                "extended_bounds": { "min": 0, "max": 50 },
                "hard_bounds": { "min": 0, "max": 50 }
            },
            "aggs": {
                "avg_price": { "avg": { "field": "price" } }
            }
        },
        "prices_keyed": {
            "histogram": {
                "field": "price",
                "interval": 10,
                "min_doc_count": 1,
                "keyed": true
            }
        }
    }"#;

    let tree = parse_aggs(json).expect("parse");
    let res = execute_aggs(&tree, &[seg], &SecurityContext::unrestricted(), None).expect("exec");

    match &res["prices"] {
        AggResult::Histogram(HistogramResult::Unkeyed { buckets }) => {
            // hard_bounds excludes 99.0; buckets 0, 10, 20, 30, 40, 50 emitted
            assert_eq!(buckets.len(), 6);
            assert_eq!(buckets[0].key, 0.0);
            assert_eq!(buckets[0].doc_count, 1);
            assert_eq!(buckets[1].key, 10.0);
            assert_eq!(buckets[1].doc_count, 2);
            assert_eq!(buckets[2].doc_count, 0);
            assert_eq!(buckets[3].doc_count, 1);
            assert_eq!(buckets[4].doc_count, 0);
            assert_eq!(buckets[5].doc_count, 0);

            // Check nested sub-agg on bucket 10.0: avg(12, 18) = 15.0
            match &buckets[1].sub_aggs["avg_price"] {
                AggResult::Metric(MetricResult::Single { value, .. }) => {
                    assert_eq!(*value, Some(15.0));
                }
                other => panic!("unexpected sub-agg result: {other:?}"),
            }
        }
        other => panic!("unexpected result: {other:?}"),
    }

    match &res["prices_keyed"] {
        AggResult::Histogram(HistogramResult::Keyed { buckets }) => {
            assert_eq!(buckets["0.0"].doc_count, 1);
            assert_eq!(buckets["10.0"].doc_count, 2);
            assert_eq!(buckets["30.0"].doc_count, 1);
            assert_eq!(buckets["90.0"].doc_count, 1);
            assert!(!buckets.contains_key("20.0"));
        }
        other => panic!("unexpected result: {other:?}"),
    }

    let serialized = format_aggregations_json(&res).expect("json");
    assert!(serialized.contains("\"buckets\""));
    assert!(serialized.contains("\"avg_price\""));
}

#[test]
fn date_histogram_fixed_and_calendar_dst() {
    let utc = resolve_time_zone(None).unwrap();
    let t0 = parse_date_math_ms("2025-03-09T06:30:00Z", &utc, 0).unwrap(); // 01:30 EST
    let t1 = parse_date_math_ms("2025-03-09T07:30:00Z", &utc, 0).unwrap(); // 03:30 EDT (spring forward!)
    let t2 = parse_date_math_ms("2025-03-10T03:00:00Z", &utc, 0).unwrap(); // 2025-03-09 23:00 EDT
    let t3 = parse_date_math_ms("2025-03-10T04:00:00Z", &utc, 0).unwrap(); // 2025-03-10 00:00 EDT

    let seg = build_test_segment(
        2,
        vec![Some(10.0), Some(20.0), Some(30.0), Some(40.0)],
        vec![Some(t0), Some(t1), Some(t2), Some(t3)],
        vec![None; 4],
        vec![None; 4],
    );

    let json = r#"{
        "by_day_ny": {
            "date_histogram": {
                "field": "ts",
                "calendar_interval": "day",
                "time_zone": "America/New_York",
                "min_doc_count": 0
            },
            "aggs": {
                "sum_price": { "sum": { "field": "price" } }
            }
        },
        "by_day_ist": {
            "date_histogram": {
                "field": "ts",
                "calendar_interval": "1d",
                "time_zone": "Europe/Istanbul",
                "keyed": true
            }
        },
        "by_hour_fixed": {
            "date_histogram": {
                "field": "ts",
                "fixed_interval": "1h",
                "min_doc_count": 1
            }
        }
    }"#;

    let tree = parse_aggs(json).expect("parse");
    let res = execute_aggs(&tree, &[seg], &SecurityContext::unrestricted(), None).expect("exec");

    match &res["by_day_ny"] {
        AggResult::DateHistogram(DateHistogramResult::Unkeyed { buckets }) => {
            assert_eq!(buckets.len(), 2);
            // 2025-03-09 in NY has t0, t1, t2 (23h spring-forward day!)
            assert_eq!(buckets[0].key_as_string, "2025-03-09T00:00:00.000-05:00");
            assert_eq!(buckets[0].doc_count, 3);
            assert_eq!(buckets[1].key_as_string, "2025-03-10T00:00:00.000-04:00");
            assert_eq!(buckets[1].doc_count, 1);
            assert_eq!(buckets[1].key - buckets[0].key, 23 * 3_600_000);
            match &buckets[0].sub_aggs["sum_price"] {
                AggResult::Metric(MetricResult::Single { value, .. }) => {
                    assert_eq!(*value, Some(60.0));
                }
                other => panic!("unexpected sub-agg: {other:?}"),
            }
        }
        other => panic!("unexpected result: {other:?}"),
    }

    match &res["by_day_ist"] {
        AggResult::DateHistogram(DateHistogramResult::Keyed { buckets }) => {
            assert!(buckets.contains_key("2025-03-09T00:00:00.000+03:00"));
            assert!(buckets.contains_key("2025-03-10T00:00:00.000+03:00"));
            assert_eq!(buckets["2025-03-09T00:00:00.000+03:00"].doc_count, 2);
            assert_eq!(buckets["2025-03-10T00:00:00.000+03:00"].doc_count, 2);
        }
        other => panic!("unexpected result: {other:?}"),
    }

    match &res["by_hour_fixed"] {
        AggResult::DateHistogram(DateHistogramResult::Unkeyed { buckets }) => {
            assert_eq!(buckets.len(), 4);
        }
        other => panic!("unexpected result: {other:?}"),
    }
}

/// Windows whose stored range lies in one calendar bucket are counted from the mask alone; the
/// result must match per-document bucketing, including boundary milliseconds, missing values and
/// values before the precomputed year table.
#[test]
fn utc_calendar_histogram_counts_uniform_and_mixed_windows() {
    let utc = resolve_time_zone(None).unwrap();
    let ms = |s: &str| parse_date_math_ms(s, &utc, 0).unwrap();
    let uniform = ms("2020-03-15T12:00:00Z");
    let jan_end = ms("2021-01-31T23:59:59.999Z");
    let feb_start = ms("2021-02-01T00:00:00.000Z");
    let dec_end = ms("2022-12-31T23:59:59.999Z");
    let before_table = ms("1800-06-15T00:00:00Z");

    let mut timestamps: Vec<Option<i64>> = Vec::new();
    timestamps.extend(std::iter::repeat_n(Some(uniform), 1024));
    timestamps.extend((0..1024).map(|d| Some(if d % 2 == 0 { jan_end } else { feb_start })));
    let mut dec_docs = 0_u64;
    for d in 2048..3072_u32 {
        if d % 7 == 0 {
            timestamps.push(None);
        } else {
            timestamps.push(Some(dec_end));
            dec_docs += 1;
        }
    }
    timestamps.extend(std::iter::repeat_n(Some(before_table), 100));
    let doc_count = timestamps.len();
    let seg = build_test_segment(
        7,
        vec![Some(1.0); doc_count],
        timestamps,
        vec![None; doc_count],
        vec![None; doc_count],
    );

    let json = r#"{
        "month": { "date_histogram": { "field": "ts", "calendar_interval": "month", "min_doc_count": 1 } },
        "quarter": { "date_histogram": { "field": "ts", "calendar_interval": "quarter", "min_doc_count": 1 } },
        "year": { "date_histogram": { "field": "ts", "calendar_interval": "year", "min_doc_count": 1 } },
        "bounded": { "date_histogram": { "field": "ts", "calendar_interval": "month", "min_doc_count": 1,
            "hard_bounds": { "min": "2021-01-01T00:00:00Z", "max": "2021-01-31T23:59:59.999Z" } } }
    }"#;
    let tree = parse_aggs(json).expect("parse");
    let res = execute_aggs(&tree, &[seg], &SecurityContext::unrestricted(), None).expect("exec");

    let counts = |name: &str| -> Vec<(String, u64)> {
        match &res[name] {
            AggResult::DateHistogram(DateHistogramResult::Unkeyed { buckets }) => buckets
                .iter()
                .map(|b| (b.key_as_string.clone(), b.doc_count))
                .collect(),
            other => panic!("unexpected result: {other:?}"),
        }
    };
    assert_eq!(
        counts("month"),
        vec![
            ("1800-06-01T00:00:00.000Z".to_owned(), 100),
            ("2020-03-01T00:00:00.000Z".to_owned(), 1024),
            ("2021-01-01T00:00:00.000Z".to_owned(), 512),
            ("2021-02-01T00:00:00.000Z".to_owned(), 512),
            ("2022-12-01T00:00:00.000Z".to_owned(), dec_docs),
        ]
    );
    assert_eq!(
        counts("quarter"),
        vec![
            ("1800-04-01T00:00:00.000Z".to_owned(), 100),
            ("2020-01-01T00:00:00.000Z".to_owned(), 1024),
            ("2021-01-01T00:00:00.000Z".to_owned(), 1024),
            ("2022-10-01T00:00:00.000Z".to_owned(), dec_docs),
        ]
    );
    assert_eq!(
        counts("year"),
        vec![
            ("1800-01-01T00:00:00.000Z".to_owned(), 100),
            ("2020-01-01T00:00:00.000Z".to_owned(), 1024),
            ("2021-01-01T00:00:00.000Z".to_owned(), 1024),
            ("2022-01-01T00:00:00.000Z".to_owned(), dec_docs),
        ]
    );
    // Hard bounds keep only the January boundary documents; windows that straddle the bounds
    // are decoded and filtered per document.
    assert_eq!(
        counts("bounded"),
        vec![("2021-01-01T00:00:00.000Z".to_owned(), 512)]
    );
}

#[test]
fn auto_date_histogram_picks_interval_and_emits_field() {
    let utc = resolve_time_zone(None).unwrap();
    let base = parse_date_math_ms("2025-01-01T00:00:00Z", &utc, 0).unwrap();
    let ts: Vec<Option<i64>> = (0..10).map(|i| Some(base + i * 3_600_000)).collect();
    let seg = build_test_segment(3, vec![Some(1.0); 10], ts, vec![None; 10], vec![None; 10]);

    let json = r#"{
        "auto_ts": {
            "auto_date_histogram": {
                "field": "ts",
                "buckets": 4
            }
        }
    }"#;

    let tree = parse_aggs(json).expect("parse");
    let res = execute_aggs(&tree, &[seg], &SecurityContext::unrestricted(), None).expect("exec");

    match &res["auto_ts"] {
        AggResult::AutoDateHistogram(adh) => {
            assert!(!adh.buckets.is_empty());
            assert!(adh.buckets.len() <= 5);
            assert_eq!(adh.interval, "3h");
        }
        other => panic!("unexpected result: {other:?}"),
    }

    let serialized = format_aggregations_json(&res).expect("json");
    assert!(serialized.contains("\"interval\":\"3h\""));
}

#[test]
fn range_date_range_and_ip_range_with_sub_aggs() {
    let utc = resolve_time_zone(None).unwrap();
    let d1 = parse_date_math_ms("2025-01-10T00:00:00Z", &utc, 0).unwrap();
    let d2 = parse_date_math_ms("2025-02-05T00:00:00Z", &utc, 0).unwrap();
    let d3 = parse_date_math_ms("2025-03-15T00:00:00Z", &utc, 0).unwrap();

    let seg = build_test_segment(
        4,
        vec![Some(25.0), Some(150.0), Some(300.0)],
        vec![Some(d1), Some(d2), Some(d3)],
        vec![Some("10.0.0.5"), Some("192.168.1.42"), Some("2001:db8::1")],
        vec![Some("books"), Some("tech"), Some("tech")],
    );

    let json = r#"{
        "price_ranges": {
            "range": {
                "field": "price",
                "ranges": [
                    { "key": "cheap", "to": 100 },
                    { "key": "mid", "from": 100, "to": 250 },
                    { "key": "expensive", "from": 250 }
                ]
            },
            "aggs": {
                "cats": { "terms": { "field": "category", "size": 5 } }
            }
        },
        "dates": {
            "date_range": {
                "field": "ts",
                "ranges": [
                    { "key": "jan", "from": "2025-01-01", "to": "2025-01-01||+1M/d" },
                    { "key": "feb_plus", "from": "2025-02-01" }
                ],
                "keyed": true
            }
        },
        "ips": {
            "ip_range": {
                "field": "client_ip",
                "ranges": [
                    { "key": "corp_v4", "mask": "10.0.0.0/8" },
                    { "key": "lan_v4", "from": "192.168.1.0", "to": "192.168.2.0" },
                    { "key": "doc_v6", "mask": "2001:db8::/32" }
                ]
            }
        }
    }"#;

    let tree = parse_aggs(json).expect("parse");
    let res = execute_aggs(&tree, &[seg], &SecurityContext::unrestricted(), None).expect("exec");

    match &res["price_ranges"] {
        AggResult::Range(RangeResult::Unkeyed { buckets }) => {
            assert_eq!(buckets.len(), 3);
            assert_eq!(buckets[0].key.as_deref(), Some("cheap"));
            assert_eq!(buckets[0].doc_count, 1);
            assert_eq!(buckets[1].doc_count, 1);
            assert_eq!(buckets[2].doc_count, 1);
            assert!(buckets[0].sub_aggs.contains_key("cats"));
        }
        other => panic!("unexpected result: {other:?}"),
    }

    match &res["dates"] {
        AggResult::DateRange(DateRangeResult::Keyed { buckets }) => {
            assert_eq!(buckets["jan"].doc_count, 1);
            assert_eq!(buckets["feb_plus"].doc_count, 2);
            assert!(buckets["jan"].key.is_none());
            assert_eq!(
                buckets["jan"].from_as_string.as_deref(),
                Some("2025-01-01T00:00:00.000Z")
            );
            assert_eq!(
                buckets["jan"].to_as_string.as_deref(),
                Some("2025-02-01T00:00:00.000Z")
            );
        }
        other => panic!("unexpected result: {other:?}"),
    }

    match &res["ips"] {
        AggResult::IpRange(IpRangeResult::Unkeyed { buckets }) => {
            assert_eq!(buckets[0].key.as_deref(), Some("corp_v4"));
            assert_eq!(buckets[0].doc_count, 1);
            assert_eq!(buckets[1].key.as_deref(), Some("lan_v4"));
            assert_eq!(buckets[1].doc_count, 1);
            assert_eq!(buckets[2].key.as_deref(), Some("doc_v6"));
            assert_eq!(buckets[2].doc_count, 1);
        }
        other => panic!("unexpected result: {other:?}"),
    }
}

#[test]
fn circuit_breaker_and_fls_enforced() {
    let seg = build_test_segment(
        5,
        vec![Some(1.0), Some(1000.0), Some(2000.0)],
        vec![None; 3],
        vec![None; 3],
        vec![None; 3],
    );

    // Tiny breaker should trip when reserving dense histogram array.
    let limits = BreakerLimits {
        parent: 256,
        request: 64,
        in_flight_requests: 256,
        fielddata: 256,
        knn: 256,
        script: 256,
    };
    let breaker = CircuitBreakerRegistry::with_batch_size(limits, 0);
    let tree = parse_aggs(r#"{"h":{"histogram":{"field":"price","interval":1}}}"#).unwrap();
    let err = execute_aggs(
        &tree,
        &[Arc::clone(&seg)],
        &SecurityContext::unrestricted(),
        Some(&breaker),
    )
    .expect_err("expected circuit breaker trip");
    assert!(
        err.to_string().contains("circuit")
            || err.to_string().contains("429")
            || breaker.estimated_bytes(BreakerKind::Request) == 0
    );

    // FLS denying `price` returns empty buckets (fail-closed, never exposes values).
    let sec = SecurityContext::new(Principal::new("alice"), Tenant::Global, 1)
        .with_fls(FlsPolicy::Include(vec!["category".to_owned()]));
    let res = execute_aggs(&tree, &[seg], &sec, None).expect("fls ok");
    match &res["h"] {
        AggResult::Histogram(HistogramResult::Unkeyed { buckets }) => {
            assert!(buckets.is_empty());
        }
        other => panic!("unexpected: {other:?}"),
    }
}
