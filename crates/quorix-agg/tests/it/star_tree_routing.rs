//! Integration tests proving `quorix-agg` routes eligible `match_all` metric,
//! `date_histogram`, and `terms` aggregations through Section 11 (`STAR_TREE`) and ALWAYS falls
//! back to the standard 1024-doc scan when deletions (`.del`), DLS, FLS, or field masking apply
//!.

use std::sync::Arc;

use quorix_agg::{
    AggResult, AggSpec, AggTree, CalendarInterval, DateHistogramResult, DateHistogramSpec,
    FieldMetricSpec, MetricAggSpec, MetricResult, TermsAggSpec, execute_aggs,
    execute_aggs_with_star_tree_stats,
};
use quorix_common::{
    DlsFilter, FieldId, FieldMaskingRule, FixedBitset, FlsPolicy, MaskingAlgorithm,
    SecurityContext, SegmentUlid,
};
use quorix_index::{
    DateCalendarGranularity, DlsBitsetProvider, DocValuesSectionWriter, FieldInfoEntry,
    FieldInfosProto, LiveDocs, QsegReader, QsegSegmentReader, QsegWriter, SectionKind,
    SegmentReader, StarTreeBuilder, StarTreeConfig, StarTreeDimValueRef, StarTreeDimensionSpec,
    StarTreeMetricSpec,
};

struct Row {
    status: &'static str,
    region: &'static str,
    ts_ms: i64,
    latency: f64,
}

fn sample_rows() -> Vec<Row> {
    let base_hour: i64 = 1_700_000_000_000 / 3_600_000 * 3_600_000;
    vec![
        Row {
            status: "200",
            region: "us-east",
            ts_ms: base_hour + 1_000,
            latency: 10.0,
        },
        Row {
            status: "200",
            region: "us-east",
            ts_ms: base_hour + 25_000,
            latency: 20.0,
        },
        Row {
            status: "200",
            region: "eu-west",
            ts_ms: base_hour + 3_600_000 + 5_000,
            latency: 30.0,
        },
        Row {
            status: "404",
            region: "us-east",
            ts_ms: base_hour + 3_600_000 + 15_000,
            latency: 5.0,
        },
        Row {
            status: "500",
            region: "ap-south",
            ts_ms: base_hour + 7_200_000 + 123,
            latency: 100.0,
        },
        Row {
            status: "500",
            region: "eu-west",
            ts_ms: base_hour + 7_200_000 + 456,
            latency: 50.0,
        },
    ]
}

fn build_segment(rows: &[Row], ulid: SegmentUlid, with_star_tree: bool) -> Arc<QsegReader> {
    let field_infos = FieldInfosProto {
        schema_version: 1,
        fields: vec![
            FieldInfoEntry {
                field_id: 1,
                name: "status".to_owned(),
                field_type: "keyword".to_owned(),
                doc_values: true,
                indexed: true,
                ..Default::default()
            },
            FieldInfoEntry {
                field_id: 2,
                name: "region".to_owned(),
                field_type: "keyword".to_owned(),
                doc_values: true,
                indexed: true,
                ..Default::default()
            },
            FieldInfoEntry {
                field_id: 3,
                name: "@timestamp".to_owned(),
                field_type: "date".to_owned(),
                doc_values: true,
                indexed: true,
                ..Default::default()
            },
            FieldInfoEntry {
                field_id: 4,
                name: "latency".to_owned(),
                field_type: "double".to_owned(),
                doc_values: true,
                indexed: true,
                ..Default::default()
            },
        ],
    };

    let mut dv_writer = DocValuesSectionWriter::new(rows.len() as u32).expect("dv writer");
    let statuses: Vec<Option<&[u8]>> = rows.iter().map(|r| Some(r.status.as_bytes())).collect();
    let regions: Vec<Option<&[u8]>> = rows.iter().map(|r| Some(r.region.as_bytes())).collect();
    let timestamps: Vec<Option<i64>> = rows.iter().map(|r| Some(r.ts_ms)).collect();
    let latencies: Vec<Option<f64>> = rows.iter().map(|r| Some(r.latency)).collect();

    dv_writer
        .add_sorted_keyword_column(FieldId::new(1), &statuses)
        .expect("status dv");
    dv_writer
        .add_sorted_keyword_column(FieldId::new(2), &regions)
        .expect("region dv");
    dv_writer
        .add_date_millis_column(FieldId::new(3), &timestamps)
        .expect("ts dv");
    dv_writer
        .add_f64_column(FieldId::new(4), &latencies)
        .expect("latency dv");

    let mut writer = QsegWriter::new(ulid, rows.len() as u32).expect("qseg writer");
    writer.add_field_infos(&field_infos).expect("field infos");
    writer
        .add_section(SectionKind::DocValues, dv_writer.finish().expect("dv").0)
        .expect("dv section");

    if with_star_tree {
        let config = StarTreeConfig::new(
            vec![
                StarTreeDimensionSpec::keyword("status"),
                StarTreeDimensionSpec::keyword("region"),
                StarTreeDimensionSpec::date("@timestamp", DateCalendarGranularity::Hour),
            ],
            vec![StarTreeMetricSpec::all_for("latency")],
        );
        let mut st_builder = StarTreeBuilder::new(config).expect("st builder");
        for row in rows {
            st_builder
                .push_row_borrowed(
                    &[
                        StarTreeDimValueRef::Keyword(row.status),
                        StarTreeDimValueRef::Keyword(row.region),
                        StarTreeDimValueRef::Date(row.ts_ms),
                    ],
                    &[Some(row.latency)],
                )
                .expect("push row");
        }
        st_builder
            .finish()
            .expect("finish st")
            .write_to_qseg(&mut writer)
            .expect("attach st");
    }

    let (bytes, _) = writer.into_bytes().expect("finish qseg");
    Arc::new(QsegReader::open_bytes(bytes).expect("open qseg"))
}

struct UsEastOnlyDls {
    mask: Arc<FixedBitset>,
}

impl DlsBitsetProvider for UsEastOnlyDls {
    fn dls_bitset(
        &self,
        _segment_ulid: SegmentUlid,
        _sec: &SecurityContext,
    ) -> Option<Arc<FixedBitset>> {
        Some(Arc::clone(&self.mask))
    }
}

fn build_test_agg_tree() -> AggTree {
    let mut tree = AggTree::new();
    tree.insert(
        "sum_latency",
        AggSpec::metric(MetricAggSpec::Sum(FieldMetricSpec::new("latency"))),
    );
    tree.insert(
        "min_latency",
        AggSpec::metric(MetricAggSpec::Min(FieldMetricSpec::new("latency"))),
    );
    tree.insert(
        "max_latency",
        AggSpec::metric(MetricAggSpec::Max(FieldMetricSpec::new("latency"))),
    );
    tree.insert(
        "avg_latency",
        AggSpec::metric(MetricAggSpec::Avg(FieldMetricSpec::new("latency"))),
    );
    tree.insert(
        "cnt_latency",
        AggSpec::metric(MetricAggSpec::ValueCount(FieldMetricSpec::new("latency"))),
    );
    tree.insert(
        "stats_latency",
        AggSpec::metric(MetricAggSpec::Stats(FieldMetricSpec::new("latency"))),
    );
    tree.insert("by_region", AggSpec::terms(TermsAggSpec::new("region")));
    tree.insert(
        "by_hour",
        AggSpec::date_histogram(DateHistogramSpec::calendar(
            "@timestamp",
            CalendarInterval::Hour,
        )),
    );
    tree
}

#[test]
fn star_tree_fast_path_matches_standard_scan_100_percent() {
    let rows = sample_rows();
    let ulid = SegmentUlid::from_bytes([21u8; 16]);
    let st_qseg = build_segment(&rows, ulid, true);
    let plain_qseg = build_segment(&rows, ulid, false);

    let st_seg: Arc<dyn SegmentReader> =
        Arc::new(QsegSegmentReader::from_qseg(st_qseg, None, None).expect("st seg"));
    let plain_seg: Arc<dyn SegmentReader> =
        Arc::new(QsegSegmentReader::from_qseg(plain_qseg, None, None).expect("plain seg"));

    let tree = build_test_agg_tree();
    let sec = SecurityContext::unrestricted();

    let (st_res, st_stats) =
        execute_aggs_with_star_tree_stats(&tree, &[st_seg], &sec, None).expect("st exec");
    let (plain_res, plain_stats) =
        execute_aggs_with_star_tree_stats(&tree, &[plain_seg], &sec, None).expect("plain exec");

    assert_eq!(st_stats.star_tree_segments_used, 1);
    assert_eq!(st_stats.fallback_segments_used, 0);
    assert!(st_stats.star_tree_nodes_visited > 0);

    assert_eq!(plain_stats.star_tree_segments_used, 0);
    assert_eq!(plain_stats.fallback_segments_used, 1);

    // Exact result parity for every metric, terms, and date_histogram aggregation!
    assert_eq!(st_res["sum_latency"], plain_res["sum_latency"]);
    assert_eq!(st_res["min_latency"], plain_res["min_latency"]);
    assert_eq!(st_res["max_latency"], plain_res["max_latency"]);
    assert_eq!(st_res["avg_latency"], plain_res["avg_latency"]);
    assert_eq!(st_res["cnt_latency"], plain_res["cnt_latency"]);
    assert_eq!(st_res["stats_latency"], plain_res["stats_latency"]);
    assert_eq!(st_res["by_region"], plain_res["by_region"]);
    match (&st_res["by_hour"], &plain_res["by_hour"]) {
        (
            AggResult::DateHistogram(DateHistogramResult::Unkeyed { buckets: sb }),
            AggResult::DateHistogram(DateHistogramResult::Unkeyed { buckets: pb }),
        ) => {
            assert_eq!(sb, pb);
        }
        other => panic!("unexpected date_histogram results: {other:?}"),
    }
}

#[test]
fn single_deleted_doc_forces_mandatory_fallback_and_exact_results() {
    let rows = sample_rows();
    let ulid = SegmentUlid::from_bytes([22u8; 16]);
    let st_qseg = build_segment(&rows, ulid, true);

    // Delete doc 4 (ap-south, latency 100.0)
    let mut live_docs = LiveDocs::new_all_live(ulid, rows.len() as u32).expect("live docs");
    live_docs.delete(4).expect("delete doc 4");
    assert_eq!(live_docs.deleted_count(), 1);

    let del_seg: Arc<dyn SegmentReader> = Arc::new(
        QsegSegmentReader::from_qseg(st_qseg, Some(Arc::new(live_docs)), None).expect("del seg"),
    );

    let tree = build_test_agg_tree();
    let sec = SecurityContext::unrestricted();
    assert!(del_seg.star_tree_default(&sec).is_none());

    let (res, stats) =
        execute_aggs_with_star_tree_stats(&tree, &[del_seg], &sec, None).expect("exec");
    assert_eq!(stats.star_tree_segments_used, 0);
    assert_eq!(stats.fallback_segments_used, 1);

    assert_eq!(
        res["sum_latency"],
        AggResult::Metric(MetricResult::Single {
            value: Some(115.0),
            value_as_string: None
        })
    );
    assert_eq!(
        res["cnt_latency"],
        AggResult::Metric(MetricResult::ValueCount { value: 5 })
    );
}

#[test]
fn dls_fls_and_masking_force_mandatory_fallback() {
    let rows = sample_rows();
    let ulid = SegmentUlid::from_bytes([23u8; 16]);
    let st_qseg = build_segment(&rows, ulid, true);

    // Allow only us-east docs (indices 0, 1, 3 -> sum 35.0)
    let mut dls_mask = FixedBitset::new_empty(rows.len() as u32);
    dls_mask.set(0);
    dls_mask.set(1);
    dls_mask.set(3);
    let dls_provider = Arc::new(UsEastOnlyDls {
        mask: Arc::new(dls_mask),
    });

    let seg: Arc<dyn SegmentReader> =
        Arc::new(QsegSegmentReader::from_qseg(st_qseg, None, Some(dls_provider)).expect("seg"));
    let tree = build_test_agg_tree();

    // 1. DLS active
    let dls_sec = SecurityContext::unrestricted().with_dls(DlsFilter::Predicate {
        expr_hash: 7,
        raw_query_json: r#"{"term":{"region":"us-east"}}"#.to_owned(),
        has_user_substitution: false,
    });
    assert!(seg.star_tree_default(&dls_sec).is_none());
    let (dls_res, dls_stats) =
        execute_aggs_with_star_tree_stats(&tree, &[Arc::clone(&seg)], &dls_sec, None)
            .expect("dls exec");
    assert_eq!(dls_stats.star_tree_segments_used, 0);
    assert_eq!(dls_stats.fallback_segments_used, 1);
    assert_eq!(
        dls_res["sum_latency"],
        AggResult::Metric(MetricResult::Single {
            value: Some(35.0),
            value_as_string: None
        })
    );

    // 2. FLS excluding a referenced metric
    let fls_sec =
        SecurityContext::unrestricted().with_fls(FlsPolicy::Exclude(vec!["latency".to_owned()]));
    assert!(seg.star_tree_default(&fls_sec).is_none());
    let (_, fls_stats) =
        execute_aggs_with_star_tree_stats(&tree, &[Arc::clone(&seg)], &fls_sec, None)
            .expect("fls exec");
    assert_eq!(fls_stats.star_tree_segments_used, 0);
    assert_eq!(fls_stats.fallback_segments_used, 1);

    // 3. Field masking on a referenced dimension
    let mask_sec = SecurityContext::unrestricted().with_masking_rule(FieldMaskingRule::new(
        "region",
        MaskingAlgorithm::Sha256Hash,
    ));
    assert!(seg.star_tree_default(&mask_sec).is_none());
    let (_, mask_stats) =
        execute_aggs_with_star_tree_stats(&tree, &[Arc::clone(&seg)], &mask_sec, None)
            .expect("mask exec");
    assert_eq!(mask_stats.star_tree_segments_used, 0);
    assert_eq!(mask_stats.fallback_segments_used, 1);

    // Standard execute_aggs also succeeds with unrestricted context.
    let ok = execute_aggs(&tree, &[seg], &SecurityContext::unrestricted(), None).expect("exec");
    assert_eq!(
        ok["sum_latency"],
        AggResult::Metric(MetricResult::Single {
            value: Some(215.0),
            value_as_string: None
        })
    );
}

#[test]
fn star_tree_matches_plain_agg_over_sparse_and_scripted_specs() {
    let base_hour: i64 = 1_700_000_000_000 / 3_600_000 * 3_600_000;
    let statuses = ["200", "201", "404", "500"];
    let regions = ["us-east", "eu-west", "ap-south"];
    let sec = SecurityContext::unrestricted();

    // Deterministic LCG seeded sweep over sparse timestamps (gaps of 0..6 hours) and multiple segments.
    let mut seed: u64 = 0x5EED_0A10_2027_0001;
    let mut next_u64 = || {
        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        seed
    };

    for trial in 0..12 {
        let seg_count = 1 + (next_u64() % 2) as usize;
        let mut st_segs: Vec<Arc<dyn SegmentReader>> = Vec::new();
        let mut plain_segs: Vec<Arc<dyn SegmentReader>> = Vec::new();
        for s in 0..seg_count {
            let n = 4 + (next_u64() % 10) as usize;
            let mut rows = Vec::with_capacity(n);
            let mut hour_cursor = (next_u64() % 3) as i64;
            for _ in 0..n {
                hour_cursor += (next_u64() % 5) as i64;
                rows.push(Row {
                    status: statuses[(next_u64() as usize) % statuses.len()],
                    region: regions[(next_u64() as usize) % regions.len()],
                    ts_ms: base_hour + hour_cursor * 3_600_000 + ((next_u64() % 3_000_000) as i64),
                    latency: ((next_u64() % 500) as f64) / 2.0,
                });
            }
            let ulid =
                SegmentUlid::from_bytes(((trial as u128) * 16 + s as u128 + 1).to_be_bytes());
            st_segs.push(Arc::new(
                QsegSegmentReader::from_qseg(build_segment(&rows, ulid, true), None, None)
                    .expect("st seg"),
            ));
            plain_segs.push(Arc::new(
                QsegSegmentReader::from_qseg(build_segment(&rows, ulid, false), None, None)
                    .expect("plain seg"),
            ));
        }

        // Sparse date_histogram with min_doc_count 0/1/2 and keyed false/true.
        for &min_doc_count in &[0_u64, 1, 2] {
            for &keyed in &[false, true] {
                let mut dh = DateHistogramSpec::calendar("@timestamp", CalendarInterval::Hour);
                dh.min_doc_count = min_doc_count;
                dh.keyed = keyed;
                let mut tree = AggTree::new();
                tree.insert("by_hour", AggSpec::date_histogram(dh));
                let (st_res, _) = execute_aggs_with_star_tree_stats(&tree, &st_segs, &sec, None)
                    .expect("st date_histogram");
                let plain_res =
                    execute_aggs(&tree, &plain_segs, &sec, None).expect("plain date_histogram");
                assert_eq!(
                    st_res, plain_res,
                    "trial {trial} min_doc_count={min_doc_count} keyed={keyed}"
                );
            }
        }

        // Terms with script must NOT skip script execution via star tree.
        let mut scripted_terms = TermsAggSpec::new("status");
        scripted_terms.script = Some(quorix_query::ScriptSpec::painless(
            "doc['status'].value + '_s'",
        ));
        let mut tree = AggTree::new();
        tree.insert("scripted_status", AggSpec::terms(scripted_terms));
        let (st_res, st_stats) =
            execute_aggs_with_star_tree_stats(&tree, &st_segs, &sec, None).expect("st scripted");
        let plain_res = execute_aggs(&tree, &plain_segs, &sec, None).expect("plain scripted");
        assert_eq!(
            st_stats.star_tree_segments_used, 0,
            "scripted terms must fall back"
        );
        assert_eq!(st_res, plain_res, "trial {trial} scripted terms");

        // Terms with shard_min_doc_count must match plain execution (fallback).
        let mut shard_min_terms = TermsAggSpec::new("region");
        shard_min_terms.shard_min_doc_count = Some(3);
        let mut tree = AggTree::new();
        tree.insert("region_smc", AggSpec::terms(shard_min_terms));
        let (st_res, st_stats) =
            execute_aggs_with_star_tree_stats(&tree, &st_segs, &sec, None).expect("st smc");
        let plain_res = execute_aggs(&tree, &plain_segs, &sec, None).expect("plain smc");
        assert_eq!(st_stats.star_tree_segments_used, 0);
        assert_eq!(st_res, plain_res, "trial {trial} shard_min_doc_count");

        // Spec with `meta` must preserve meta / match plain execution (fallback).
        let mut meta_spec = AggSpec::metric(MetricAggSpec::Sum(FieldMetricSpec::new("latency")));
        meta_spec.meta = Some(serde_json::json!({"owner": "test"}));
        let mut tree = AggTree::new();
        tree.insert("sum_meta", meta_spec);
        let (st_res, st_stats) =
            execute_aggs_with_star_tree_stats(&tree, &st_segs, &sec, None).expect("st meta");
        let plain_res = execute_aggs(&tree, &plain_segs, &sec, None).expect("plain meta");
        assert_eq!(st_stats.star_tree_segments_used, 0);
        assert_eq!(st_res, plain_res, "trial {trial} meta");
    }
}
