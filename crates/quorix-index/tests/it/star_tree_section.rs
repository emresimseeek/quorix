//! Integration tests for Section 11 (`STAR_TREE`) binary layout, 32-byte `StarTreeNode`,
//! 64B-aligned columnar metrics, `.qseg` round-trip, corruption detection, compaction rebuild,
//! and fail-closed `ScopedStarTree` gates.

use std::mem::size_of;
use std::sync::Arc;

use quorix_common::{
    DlsFilter, FieldId, FieldMaskingRule, FixedBitset, FlsPolicy, MaskingAlgorithm,
    SecurityContext, SegmentUlid,
};
use quorix_index::{
    CompactionOptions, DEFAULT_STAR_TREE_NAME, DateCalendarGranularity, DlsBitsetProvider,
    DocValuesSectionWriter, FieldInfoEntry, FieldInfosProto, LiveDocs, MergeSegmentInput,
    QsegReader, QsegSegmentReader, QsegWriter, STAR_TREE_ALIGN, STAR_TREE_NODE_LEN, SectionKind,
    SegmentReader, StarTreeBuilder, StarTreeConfig, StarTreeDimFilter, StarTreeDimValue,
    StarTreeDimValueRef, StarTreeDimensionSpec, StarTreeError, StarTreeMetricAgg,
    StarTreeMetricKind, StarTreeMetricSpec, StarTreeNode, StarTreeReader, compact_segments,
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
            latency: 10.5,
        },
        Row {
            status: "200",
            region: "us-east",
            ts_ms: base_hour + 25_000,
            latency: 20.5,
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
            latency: 99.5,
        },
        Row {
            status: "500",
            region: "eu-west",
            ts_ms: base_hour + 7_200_000 + 456,
            latency: 50.0,
        },
    ]
}

fn default_config() -> StarTreeConfig {
    StarTreeConfig::new(
        vec![
            StarTreeDimensionSpec::keyword("status"),
            StarTreeDimensionSpec::keyword("region"),
            StarTreeDimensionSpec::date("@timestamp", DateCalendarGranularity::Hour),
        ],
        vec![StarTreeMetricSpec::all_for("latency")],
    )
}

fn build_qseg_with_star_tree(
    rows: &[Row],
    ulid: SegmentUlid,
    config: StarTreeConfig,
) -> QsegReader {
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
        .expect("timestamp dv");
    dv_writer
        .add_f64_column(FieldId::new(4), &latencies)
        .expect("latency dv");

    let mut st_builder = StarTreeBuilder::new(config).expect("star tree builder");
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
    let st_out = st_builder.finish().expect("finish star tree");

    let mut writer = QsegWriter::new(ulid, rows.len() as u32).expect("qseg writer");
    writer.add_field_infos(&field_infos).expect("field infos");
    writer
        .add_section(
            SectionKind::DocValues,
            dv_writer.finish().expect("dv bytes").0,
        )
        .expect("dv section");
    st_out
        .write_to_qseg(&mut writer)
        .expect("star tree section");

    let (bytes, _summary) = writer.into_bytes().expect("finish qseg");
    QsegReader::open_bytes(bytes).expect("open qseg")
}

struct AllowMaskDls {
    allowed: Arc<FixedBitset>,
}

impl DlsBitsetProvider for AllowMaskDls {
    fn dls_bitset(
        &self,
        _segment_ulid: SegmentUlid,
        _sec: &SecurityContext,
    ) -> Option<Arc<FixedBitset>> {
        Some(Arc::clone(&self.allowed))
    }
}

#[test]
fn star_tree_node_is_32_bytes_and_metrics_are_64b_aligned() {
    assert_eq!(size_of::<StarTreeNode>(), 32);
    assert_eq!(STAR_TREE_NODE_LEN, 32);

    let rows = sample_rows();
    let qseg =
        build_qseg_with_star_tree(&rows, SegmentUlid::from_bytes([1u8; 16]), default_config());
    let reader = StarTreeReader::open_from_qseg(&qseg).expect("open Section 11");

    assert_eq!(reader.nodes_offset() % STAR_TREE_ALIGN, 0);
    assert_eq!(reader.metrics_offset() % STAR_TREE_ALIGN, 0);
    assert_eq!(reader.header().name, DEFAULT_STAR_TREE_NAME);
    assert_eq!(reader.header().base_doc_count, rows.len() as u64);
    assert_eq!(reader.header().max_leaf_docs, 10_000);
    assert!(reader.node_count() > 0);
    assert!(reader.agg_doc_count() > 0);

    // Node LE wire round-trip
    for i in 0..reader.node_count() {
        let node = reader.node_at(i).expect("valid node");
        let encoded = node.to_le_bytes();
        assert_eq!(StarTreeNode::from_le_bytes(&encoded), node);
    }
}

#[test]
fn star_tree_section_rejects_corruption() {
    let rows = sample_rows();
    let mut builder = StarTreeBuilder::new(default_config()).expect("builder");
    for row in &rows {
        builder
            .push_row(
                &[
                    StarTreeDimValue::Keyword(row.status.to_owned()),
                    StarTreeDimValue::Keyword(row.region.to_owned()),
                    StarTreeDimValue::Date(row.ts_ms),
                ],
                &[Some(row.latency)],
            )
            .expect("push row");
    }
    let payload = builder.finish().expect("finish").section_bytes;

    // 1. Valid open succeeds.
    assert!(StarTreeReader::open(&payload).is_ok());

    // 2. Flip magic byte -> BadMagic.
    let mut bad_magic = payload.clone();
    bad_magic[0] ^= 0xFF;
    assert!(matches!(
        StarTreeReader::open(&bad_magic),
        Err(StarTreeError::BadMagic { .. })
    ));

    // 3. Flip header field -> HeaderCrcMismatch.
    let mut bad_crc = payload.clone();
    bad_crc[12] ^= 0x01;
    assert!(matches!(
        StarTreeReader::open(&bad_crc),
        Err(StarTreeError::HeaderCrcMismatch { .. })
    ));

    // 4. Flip payload byte -> TrailerChecksumMismatch.
    let mut bad_xxh3 = payload.clone();
    let mid = bad_xxh3.len() / 2;
    bad_xxh3[mid] ^= 0x40;
    assert!(matches!(
        StarTreeReader::open(&bad_xxh3),
        Err(StarTreeError::TrailerChecksumMismatch { .. })
    ));

    // 5. Truncated payload -> Truncated.
    let truncated = &payload[..32];
    assert!(matches!(
        StarTreeReader::open(truncated),
        Err(StarTreeError::Truncated { .. })
    ));
}

#[test]
fn star_tree_global_filtered_star_node_and_group_by_parity() {
    let rows = sample_rows();
    let qseg =
        build_qseg_with_star_tree(&rows, SegmentUlid::from_bytes([2u8; 16]), default_config());
    let reader = StarTreeReader::open_from_qseg(&qseg).expect("open");

    // Global metric parity (O(1) root lookup)
    let (docs, agg, stats) = reader.eval_metric(Some("latency"), &[]).expect("global");
    assert_eq!(docs, rows.len() as u64);
    assert_eq!(stats.nodes_visited, 1);
    assert_eq!(stats.agg_docs_merged, 1);
    let expected_sum: f64 = rows.iter().map(|r| r.latency).sum();
    assert!((agg.sum - expected_sum).abs() < 1e-9);
    assert_eq!(agg.min, 5.0);
    assert_eq!(agg.max, 99.5);
    assert_eq!(agg.count, rows.len() as u64);

    // Filtered metric parity with STAR(*) skipping unconstrained dim 0 (`status`)
    let (eu_docs, eu_agg, eu_stats) = reader
        .eval_metric(
            Some("latency"),
            &[(1, StarTreeDimFilter::KeywordEq("eu-west"))],
        )
        .expect("eu-west");
    assert_eq!(eu_docs, 2);
    assert!((eu_agg.sum - 80.0).abs() < 1e-9);
    assert_eq!(eu_agg.min, 30.0);
    assert_eq!(eu_agg.max, 50.0);
    assert!(
        eu_stats.star_nodes_followed >= 1,
        "expected STAR(*) traversal when skipping unconstrained status dimension"
    );

    // Terms on `region`
    let (term_buckets, _t_stats) = reader
        .eval_terms("region", Some("latency"), &[])
        .expect("terms");
    assert_eq!(term_buckets.len(), 3);
    assert_eq!(term_buckets[0].key, "ap-south");
    assert_eq!(term_buckets[0].doc_count, 1);
    assert_eq!(term_buckets[1].key, "eu-west");
    assert_eq!(term_buckets[1].doc_count, 2);
    assert_eq!(term_buckets[2].key, "us-east");
    assert_eq!(term_buckets[2].doc_count, 3);

    // Date histogram on `@timestamp` (hourly)
    let (date_buckets, _d_stats) = reader
        .eval_date_histogram("@timestamp", Some("latency"), &[])
        .expect("date_histogram");
    assert_eq!(date_buckets.len(), 3);
    assert_eq!(date_buckets.iter().map(|b| b.doc_count).sum::<u64>(), 6);
    assert_eq!(
        date_buckets[0]
            .metric
            .unwrap_or(StarTreeMetricAgg::EMPTY)
            .sum,
        31.0
    );

    // Range filter on date dimension
    let first_hour = date_buckets[0].key_ms;
    let second_hour = date_buckets[1].key_ms;
    let (rng_docs, rng_agg, _) = reader
        .eval_metric(
            Some("latency"),
            &[(
                2,
                StarTreeDimFilter::NumericRange {
                    min: Some(first_hour),
                    max: Some(second_hour),
                },
            )],
        )
        .expect("date range");
    assert_eq!(rng_docs, 4);
    assert!((rng_agg.sum - 66.0).abs() < 1e-9);
}

#[test]
fn star_tree_mandatory_fail_closed_security_and_del_gates() {
    let rows = sample_rows();
    let ulid = SegmentUlid::from_bytes([3u8; 16]);
    let qseg = Arc::new(build_qseg_with_star_tree(&rows, ulid, default_config()));

    let mut allowed = FixedBitset::new_empty(rows.len() as u32);
    allowed.set(0);
    let dls_provider = Arc::new(AllowMaskDls {
        allowed: Arc::new(allowed),
    });

    let seg_reader = QsegSegmentReader::from_qseg(Arc::clone(&qseg), None, Some(dls_provider))
        .expect("segment reader");

    // 1. Unrestricted + 0 deletes -> allowed!
    let unsec = SecurityContext::unrestricted();
    let st = seg_reader
        .star_tree(DEFAULT_STAR_TREE_NAME, &unsec)
        .expect("unrestricted star_tree must be accessible");
    assert_eq!(st.name(), DEFAULT_STAR_TREE_NAME);
    assert!(seg_reader.star_tree_default(&unsec).is_some());
    assert!(seg_reader.star_tree("wrong_name", &unsec).is_none());

    // 2. Active DLS -> MUST return None!
    let dls_sec = SecurityContext::unrestricted().with_dls(DlsFilter::Predicate {
        expr_hash: 1,
        raw_query_json: r#"{"term":{"region":"us-east"}}"#.to_owned(),
        has_user_substitution: false,
    });
    assert!(
        seg_reader
            .star_tree(DEFAULT_STAR_TREE_NAME, &dls_sec)
            .is_none()
    );
    assert!(seg_reader.star_tree_default(&dls_sec).is_none());

    // 3. FLS excluding a referenced dimension -> MUST return None!
    let fls_dim =
        SecurityContext::unrestricted().with_fls(FlsPolicy::Exclude(vec!["region".to_owned()]));
    assert!(
        seg_reader
            .star_tree(DEFAULT_STAR_TREE_NAME, &fls_dim)
            .is_none()
    );
    assert!(seg_reader.star_tree_default(&fls_dim).is_none());

    // 4. FLS excluding a referenced metric -> MUST return None!
    let fls_metric =
        SecurityContext::unrestricted().with_fls(FlsPolicy::Exclude(vec!["latency".to_owned()]));
    assert!(
        seg_reader
            .star_tree(DEFAULT_STAR_TREE_NAME, &fls_metric)
            .is_none()
    );
    assert!(seg_reader.star_tree_default(&fls_metric).is_none());

    // 5. Masking rule on a referenced field -> MUST return None!
    let masked = SecurityContext::unrestricted()
        .with_masking_rule(FieldMaskingRule::new("status", MaskingAlgorithm::Redact));
    assert!(
        seg_reader
            .star_tree(DEFAULT_STAR_TREE_NAME, &masked)
            .is_none()
    );
    assert!(seg_reader.star_tree_default(&masked).is_none());

    // 6. Just 1 deleted doc in `.del` -> MUST return None even when unrestricted!
    let mut del_docs = LiveDocs::new_all_live(ulid, rows.len() as u32).expect("live docs");
    del_docs.delete(0).expect("delete doc 0");
    assert_eq!(del_docs.deleted_count(), 1);
    let del_reader = seg_reader.with_live_docs(Some(Arc::new(del_docs)));
    assert!(
        del_reader
            .star_tree(DEFAULT_STAR_TREE_NAME, &unsec)
            .is_none()
    );
    assert!(del_reader.star_tree_default(&unsec).is_none());
}

#[test]
fn star_tree_rebuilds_cleanly_during_compaction_excluding_deleted_docs() {
    let rows = sample_rows();
    let u1 = SegmentUlid::from_bytes([10u8; 16]);
    let u2 = SegmentUlid::from_bytes([11u8; 16]);
    let out_ulid = SegmentUlid::from_bytes([12u8; 16]);

    let seg1 = Arc::new(build_qseg_with_star_tree(&rows[..3], u1, default_config()));
    let seg2 = Arc::new(build_qseg_with_star_tree(&rows[3..], u2, default_config()));

    // Delete doc 0 from seg1 (latency 10.5)
    let mut live1 = LiveDocs::new_all_live(u1, 3).expect("live1");
    live1.delete(0).expect("delete doc 0");
    let live2 = LiveDocs::new_all_live(u2, 3).expect("live2");

    let options = CompactionOptions {
        star_tree_config: Some(StarTreeConfig::new(
            vec![
                StarTreeDimensionSpec::keyword("status"),
                StarTreeDimensionSpec::keyword("region"),
                StarTreeDimensionSpec::date("@timestamp", DateCalendarGranularity::Hour),
            ],
            vec![StarTreeMetricSpec::new(
                "latency",
                &[
                    StarTreeMetricKind::Count,
                    StarTreeMetricKind::Sum,
                    StarTreeMetricKind::Min,
                    StarTreeMetricKind::Max,
                    StarTreeMetricKind::Avg,
                    StarTreeMetricKind::ValueCount,
                ],
            )],
        )),
        ..Default::default()
    };

    let compacted = compact_segments(
        &[
            MergeSegmentInput {
                qseg: seg1,
                live_docs: live1,
            },
            MergeSegmentInput {
                qseg: seg2,
                live_docs: live2,
            },
        ],
        out_ulid,
        &options,
    )
    .expect("compact");

    let quorix_index::CompactionResult::Merged { writer, .. } = compacted else {
        panic!("expected merged segment");
    };
    let (merged_bytes, _) = writer.into_bytes().expect("finish merged");
    let merged_qseg = QsegReader::open_bytes(merged_bytes).expect("open merged");
    let st = StarTreeReader::open_from_qseg(&merged_qseg).expect("merged star_tree");

    let (docs, agg, _) = st.eval_metric(Some("latency"), &[]).expect("merged metric");
    assert_eq!(docs, 5);
    assert_eq!(agg.count, 5);
    let expected_sum: f64 = rows[1..].iter().map(|r| r.latency).sum();
    assert!((agg.sum - expected_sum).abs() < 1e-9);
}
