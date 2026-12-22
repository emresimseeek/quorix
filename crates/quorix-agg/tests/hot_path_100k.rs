//! 100,000-document hot-path performance regression tests for metric and histogram aggregations.
//!
//! Verifies exact `stats` / `date_histogram` results, plausible T-Digest percentiles, and
//! bounded execution time for:
//! - fused `stats` + `percentiles` over a filtered Document mask
//! - UTC calendar `date_histogram` (`calendar_interval: month`)

#![deny(unsafe_code)]

use std::sync::Arc;
use std::time::{Duration, Instant};

use quorix_agg::{
    AggResult, DateHistogramResult, MetricAggSpec, MetricResult, PercentilesResult, execute_aggs,
    execute_aggs_with_masks, parse_aggs,
};
use quorix_common::{FieldId, SecurityContext, SegmentUlid};
use quorix_index::{
    DocValuesSectionWriter, FieldInfoEntry, FieldInfosProto, QsegReader, QsegSegmentReader,
    QsegWriter, SectionKind, SegmentReader,
};
use quorix_query::SelectionMask;

#[cfg(miri)]
const DOCS: u32 = 256;
#[cfg(not(miri))]
const DOCS: u32 = 100_000;

const BASE_TS_MS: i64 = 1_735_689_600_000; // 2025-01-01T00:00:00Z
const DAY_MS: i64 = 86_400_000;
const MONTH_START_DAYS_2025: [i64; 12] = [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334];

fn price_of(d: u32) -> f64 {
    ((u64::from(d).wrapping_mul(37) % 10_000) as f64) / 4.0
}

fn ts_of(d: u32) -> i64 {
    let month = (d % 12) as usize;
    let hour = i64::from(d % 24);
    BASE_TS_MS + MONTH_START_DAYS_2025[month] * DAY_MS + hour * 3_600_000
}

fn build_segment() -> Arc<dyn SegmentReader> {
    let doc_count = DOCS;
    let id = SegmentUlid::from_bytes([0x42; 16]);
    let mut qseg = QsegWriter::new(id, doc_count).expect("qseg writer");
    qseg.add_field_infos(&FieldInfosProto {
        schema_version: 1,
        fields: vec![
            FieldInfoEntry {
                field_id: 1,
                name: "price".to_owned(),
                field_type: "double".to_owned(),
                multi_valued: false,
                indexed: false,
                stored: false,
                doc_values: true,
                norms: false,
                has_positions: false,
                has_offsets: false,
                analyzer: None,
                similarity: None,
            },
            FieldInfoEntry {
                field_id: 2,
                name: "ts".to_owned(),
                field_type: "date".to_owned(),
                multi_valued: false,
                indexed: false,
                stored: false,
                doc_values: true,
                norms: false,
                has_positions: false,
                has_offsets: false,
                analyzer: None,
                similarity: None,
            },
        ],
    })
    .expect("field infos");

    let prices: Vec<Option<f64>> = (0..doc_count).map(|d| Some(price_of(d))).collect();
    let timestamps: Vec<Option<i64>> = (0..doc_count).map(|d| Some(ts_of(d))).collect();
    let mut dv = DocValuesSectionWriter::new(doc_count).expect("dv writer");
    dv.add_f64_column(FieldId::new(1), &prices)
        .expect("price dv");
    dv.add_date_millis_column(FieldId::new(2), &timestamps)
        .expect("ts dv");
    let (dv_bytes, _) = dv.finish().expect("dv finish");
    qseg.add_section(SectionKind::DocValues, dv_bytes)
        .expect("add dv");
    let (raw, _) = qseg.into_bytes().expect("qseg bytes");
    let reader = Arc::new(QsegReader::open_bytes(raw).expect("open qseg"));
    Arc::new(QsegSegmentReader::from_qseg(reader, None, None).expect("segment reader"))
}

fn active_mask_fill(_seg_idx: usize, base_doc: u32, mask: &mut SelectionMask) {
    let end = base_doc.saturating_add(1024).min(DOCS);
    for d in base_doc..end {
        if d % 2 == 0 {
            mask.set((d - base_doc) as usize);
        }
    }
}

fn budget(debug_ms: u64, release_ms: u64) -> Duration {
    Duration::from_millis(if cfg!(debug_assertions) {
        debug_ms
    } else {
        release_ms
    })
}

#[test]
fn hundred_k_stats_percentiles_and_date_histogram_fast_and_exact() {
    let seg = build_segment();
    let sec = SecurityContext::unrestricted();
    let segments: Vec<Arc<dyn SegmentReader>> = vec![Arc::clone(&seg)];

    // 1. Filtered `stats` + `percentiles` sharing one Doc Values scan (even docs active).
    let tree = parse_aggs(
        r#"{
            "stats_price": {"stats": {"field": "price"}},
            "pct_price": {"percentiles": {"field": "price", "percents": [50]}}
        }"#,
    )
    .expect("parse metric aggs");
    let t = Instant::now();
    let results = execute_aggs_with_masks(&tree, &segments, &sec, None, active_mask_fill)
        .expect("execute metric aggs");
    let metric_elapsed = t.elapsed();

    let mut expected_values: Vec<f64> = Vec::new();
    let mut expected_sum = 0.0_f64;
    let mut expected_min = f64::INFINITY;
    let mut expected_max = f64::NEG_INFINITY;
    for d in (0..DOCS).step_by(2) {
        let v = price_of(d);
        expected_values.push(v);
        expected_sum += v;
        expected_min = expected_min.min(v);
        expected_max = expected_max.max(v);
    }
    let expected_count = expected_values.len() as u64;
    expected_values.sort_by(|a, b| a.total_cmp(b));
    let expected_median = expected_values[expected_values.len() / 2];

    match &results["stats_price"] {
        AggResult::Metric(MetricResult::Stats {
            count,
            min,
            max,
            avg,
            sum,
            ..
        }) => {
            assert_eq!(*count, expected_count);
            assert_eq!(*min, Some(expected_min));
            assert_eq!(*max, Some(expected_max));
            assert_eq!(*sum, expected_sum);
            assert_eq!(*avg, Some(expected_sum / expected_count as f64));
        }
        other => panic!("unexpected stats result: {other:?}"),
    }
    let p50 = match &results["pct_price"] {
        AggResult::Metric(MetricResult::Percentiles(PercentilesResult::Keyed { values })) => values
            .get("50.0")
            .copied()
            .flatten()
            .expect("percentile p50 present"),
        other => panic!("unexpected percentiles result: {other:?}"),
    };
    assert!(
        ((p50 - expected_median).abs() / expected_median.max(1.0)) < 0.02,
        "tdigest p50={p50}, expected≈{expected_median}"
    );

    // Sanity check parser produces the fused percentile spec shape used above.
    assert!(matches!(
        tree.get("pct_price").map(|n| &n.kind),
        Some(quorix_agg::AggKind::Metric(MetricAggSpec::Percentiles(_)))
    ));

    // 2. UTC calendar `date_histogram` month over 100k timestamps.
    let dh_tree =
        parse_aggs(r#"{"monthly":{"date_histogram":{"field":"ts","calendar_interval":"month"}}}"#)
            .expect("parse date_histogram");
    let t = Instant::now();
    let dh_results = execute_aggs(&dh_tree, &segments, &sec, None).expect("execute date_histogram");
    let dh_elapsed = t.elapsed();

    let buckets = match &dh_results["monthly"] {
        AggResult::DateHistogram(DateHistogramResult::Unkeyed { buckets }) => buckets,
        other => panic!("unexpected date_histogram result: {other:?}"),
    };
    assert_eq!(buckets.len(), 12);
    let mut total_count = 0_u64;
    for m in 0..12usize {
        let expected_key = BASE_TS_MS + MONTH_START_DAYS_2025[m] * DAY_MS;
        let expected_docs = (0..DOCS).filter(|d| (d % 12) as usize == m).count() as u64;
        assert_eq!(buckets[m].key, expected_key);
        assert_eq!(buckets[m].doc_count, expected_docs);
        assert!(buckets[m].key_as_string.starts_with("2025-"));
        total_count += buckets[m].doc_count;
    }
    assert_eq!(total_count, u64::from(DOCS));

    #[cfg(not(miri))]
    {
        assert!(
            metric_elapsed < budget(1_000, 40),
            "stats+percentiles on {DOCS} docs took {metric_elapsed:?}"
        );
        assert!(
            dh_elapsed < budget(300, 20),
            "date_histogram month on {DOCS} docs took {dh_elapsed:?}"
        );
    }
}
