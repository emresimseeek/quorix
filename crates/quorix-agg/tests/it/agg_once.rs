//! Parity tests for large-data filtered aggregations.

use std::sync::Arc;

use quorix_agg::{
    MatchSource, SegmentMatches, execute_aggs_with_matches, format_aggregations_json, parse_aggs,
};
use quorix_common::{FieldId, SecurityContext, SegmentUlid};
use quorix_index::{
    BkdFieldBuilder, BkdKeyKind, BkdSectionWriter, DocValuesSectionWriter, FieldInfoEntry,
    FieldInfosProto, QsegReader, QsegSegmentReader, QsegWriter, SectionKind, SegmentReader,
};
use quorix_query::{
    AnalyzerRegistry, PreparedShardPlan, Query, QueryExecOptions, RangeBound, RangeQuery,
    RangeValue, execute_query_filter_match,
};

struct XorShift64(u64);

impl XorShift64 {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn next_usize(&mut self, bound: usize) -> usize {
        (self.next_u64() as usize) % bound
    }
}

const STATUS_WEIGHTS: &[(i64, usize)] = &[
    (200, 820),
    (304, 70),
    (301, 20),
    (302, 10),
    (404, 40),
    (400, 10),
    (401, 5),
    (403, 8),
    (429, 3),
    (500, 8),
    (502, 3),
    (503, 3),
];

fn build_status_pool(seed: u64) -> Vec<i64> {
    let mut pool = Vec::with_capacity(1000);
    for &(code, cnt) in STATUS_WEIGHTS {
        pool.extend(std::iter::repeat_n(code, cnt));
    }
    let mut rng = XorShift64(seed);
    for i in (1..pool.len()).rev() {
        let j = rng.next_usize(i + 1);
        pool.swap(i, j);
    }
    pool
}

fn range_query(lo_ms: i64, hi_ms: i64) -> Query {
    Query::Range(RangeQuery {
        field: "@timestamp".to_owned(),
        lower: RangeBound::Included(RangeValue::Int(lo_ms)),
        upper: RangeBound::Included(RangeValue::Int(hi_ms)),
        boost: 1.0,
        relation: quorix_query::RangeRelation::Intersects,
    })
}

#[test]
fn fast_range_and_fused_aggs_match_reference_across_edge_cases() {
    use quorix_agg::{execute_aggs_with_masks, execute_partial, finalize};
    use quorix_common::{BitsetView, DlsFilter, FixedBitset, FlsPolicy};
    use quorix_index::{DlsBitsetProvider, LiveDocs};
    use quorix_query::{SegmentFilterMatch, SelectionMask};

    // 3 segments with 5000 docs each:
    // - seg 0: sorted timestamps (covering DST transitions in America/New_York), missing values,
    //          TABLE_DICT status with missing values
    // - seg 1: unsorted timestamps, missing values, deletions
    // - seg 2: multi-valued timestamps & statuses (different doc values with duplicates)
    const DOCS: u32 = 5_000;
    let base_dst = 1_710_046_800_000_i64; // 2024-03-10T05:00:00Z (US spring-forward day)
    let fall_dst = 1_730_606_400_000_i64; // 2024-11-03T04:00:00Z (US fall-back day)
    let pool = build_status_pool(0xBEEF_1234);

    let build_single_seg = |seg_idx: u8, sorted: bool, with_missing: bool| -> Vec<u8> {
        let mut rng = XorShift64(0xCAFE_0000 + u64::from(seg_idx) * 733);
        let ulid = SegmentUlid::from_bytes([seg_idx + 50; 16]);
        let mut qseg = QsegWriter::new(ulid, DOCS).expect("qseg writer");
        qseg.add_field_infos(&FieldInfosProto {
            schema_version: 1,
            fields: vec![
                FieldInfoEntry {
                    field_id: 1,
                    name: "@timestamp".to_owned(),
                    field_type: "date".to_owned(),
                    multi_valued: false,
                    indexed: true,
                    doc_values: true,
                    stored: false,
                    norms: false,
                    has_positions: false,
                    has_offsets: false,
                    analyzer: None,
                    similarity: None,
                },
                FieldInfoEntry {
                    field_id: 2,
                    name: "status".to_owned(),
                    field_type: "integer".to_owned(),
                    multi_valued: false,
                    indexed: true,
                    doc_values: true,
                    stored: false,
                    norms: false,
                    has_positions: false,
                    has_offsets: false,
                    analyzer: None,
                    similarity: None,
                },
            ],
        })
        .expect("field infos");
        let mut timestamps = Vec::with_capacity(DOCS as usize);
        let mut statuses = Vec::with_capacity(DOCS as usize);
        let mut ts_bkd = BkdFieldBuilder::new(FieldId::new(1), BkdKeyKind::DateMillis);
        let mut status_bkd = BkdFieldBuilder::new(FieldId::new(2), BkdKeyKind::I64);
        for d in 0..DOCS {
            if with_missing && d % 17 == 0 {
                timestamps.push(None);
            } else {
                let ts = if sorted {
                    let origin = if d < DOCS / 2 {
                        base_dst
                    } else {
                        fall_dst - 3_600_000 * 100
                    };
                    origin + i64::from(d) * 30_000
                } else {
                    base_dst + (rng.next_u64() % (86_400_000 * 14)) as i64
                };
                timestamps.push(Some(ts));
                ts_bkd.add_date_millis(d, ts).expect("ts bkd");
            }
            if with_missing && d % 13 == 0 {
                statuses.push(None);
            } else {
                let st = pool[rng.next_usize(pool.len())];
                statuses.push(Some(st));
                status_bkd.add_i64(d, st).expect("status bkd");
            }
        }
        let mut dv = DocValuesSectionWriter::new(DOCS).expect("dv");
        dv.add_date_millis_column(FieldId::new(1), &timestamps)
            .expect("ts dv");
        dv.add_i64_column(FieldId::new(2), &statuses)
            .expect("status dv");
        dv.write_to_qseg(&mut qseg).expect("write dv");
        let mut bkd = BkdSectionWriter::new();
        bkd.add_field_builder(ts_bkd).expect("ts bkd");
        bkd.add_field_builder(status_bkd).expect("status bkd");
        qseg.add_section(SectionKind::BkdPoints, bkd.finish().expect("bkd finish"))
            .expect("add bkd");
        qseg.into_bytes().expect("bytes").0
    };

    let build_multi_seg = |seg_idx: u8| -> Vec<u8> {
        let mut rng = XorShift64(0xDEAD_0000 + u64::from(seg_idx) * 313);
        let ulid = SegmentUlid::from_bytes([seg_idx + 80; 16]);
        let mut qseg = QsegWriter::new(ulid, DOCS).expect("qseg writer");
        qseg.add_field_infos(&FieldInfosProto {
            schema_version: 1,
            fields: vec![
                FieldInfoEntry {
                    field_id: 1,
                    name: "@timestamp".to_owned(),
                    field_type: "date".to_owned(),
                    multi_valued: true,
                    indexed: true,
                    doc_values: true,
                    stored: false,
                    norms: false,
                    has_positions: false,
                    has_offsets: false,
                    analyzer: None,
                    similarity: None,
                },
                FieldInfoEntry {
                    field_id: 2,
                    name: "status".to_owned(),
                    field_type: "integer".to_owned(),
                    multi_valued: true,
                    indexed: true,
                    doc_values: true,
                    stored: false,
                    norms: false,
                    has_positions: false,
                    has_offsets: false,
                    analyzer: None,
                    similarity: None,
                },
            ],
        })
        .expect("field infos");
        let mut ts_rows = Vec::with_capacity(DOCS as usize);
        let mut st_rows = Vec::with_capacity(DOCS as usize);
        for d in 0..DOCS {
            if d % 11 == 0 {
                ts_rows.push(Vec::new());
                st_rows.push(Vec::new());
            } else {
                let ts0 = base_dst + (rng.next_u64() % (86_400_000 * 3)) as i64;
                ts_rows.push(vec![ts0, ts0, ts0 + 3_600_000]);
                let s0 = pool[rng.next_usize(pool.len())];
                let s1 = pool[rng.next_usize(pool.len())];
                st_rows.push(vec![s0, s0, s1]);
            }
        }
        let mut dv = DocValuesSectionWriter::new(DOCS).expect("dv");
        dv.add_multi_date_millis_column(FieldId::new(1), &ts_rows)
            .expect("ts multi dv");
        dv.add_multi_i64_column(FieldId::new(2), &st_rows)
            .expect("status multi dv");
        dv.write_to_qseg(&mut qseg).expect("write dv");
        qseg.into_bytes().expect("bytes").0
    };

    let raw0 = build_single_seg(0, true, false);
    let raw1 = build_single_seg(1, false, true);
    let raw2 = build_single_seg(2, true, true);
    let raw_mv = build_multi_seg(3);

    // Build deleted live docs for seg1.
    let mut live1 = LiveDocs::new_all_live(SegmentUlid::from_bytes([51; 16]), DOCS).expect("live");
    for d in (0..DOCS).step_by(9) {
        live1.delete(d).expect("delete");
    }
    let live1 = Arc::new(live1);

    // Build DLS provider hiding every 5th doc on seg0.
    let mut dls_bits = FixedBitset::new_all_set(DOCS);
    for d in (0..DOCS).step_by(5) {
        dls_bits.clear(d);
    }
    struct StaticDls(Arc<FixedBitset>);
    impl DlsBitsetProvider for StaticDls {
        fn dls_bitset(
            &self,
            _segment_ulid: SegmentUlid,
            _sec: &SecurityContext,
        ) -> Option<Arc<FixedBitset>> {
            Some(Arc::clone(&self.0))
        }
    }
    let dls_provider: Arc<dyn DlsBitsetProvider> = Arc::new(StaticDls(Arc::new(dls_bits)));

    let open_one =
        |raw: &Vec<u8>, live: Option<Arc<LiveDocs>>, dls: Option<Arc<dyn DlsBitsetProvider>>| {
            let reader = Arc::new(QsegReader::open_bytes(raw.clone()).expect("open"));
            Arc::new(QsegSegmentReader::from_qseg(reader, live, dls).expect("seg"))
                as Arc<dyn SegmentReader>
        };

    let clean_segs = vec![open_one(&raw0, None, None), open_one(&raw2, None, None)];
    let deleted_segs = vec![
        open_one(&raw0, None, Some(Arc::clone(&dls_provider))),
        open_one(&raw1, Some(Arc::clone(&live1)), None),
    ];
    let multi_segs = vec![open_one(&raw_mv, None, None), open_one(&raw0, None, None)];

    let sec_unrestricted = SecurityContext::unrestricted();
    let sec_dls = SecurityContext::unrestricted().with_dls(DlsFilter::Predicate {
        expr_hash: 1,
        raw_query_json: r#"{"term":{"status":200}}"#.to_owned(),
        has_user_substitution: false,
    });
    let sec_fls =
        SecurityContext::unrestricted().with_fls(FlsPolicy::Exclude(vec!["status".to_owned()]));

    let analyzers = AnalyzerRegistry::with_builtins();
    let opts = QueryExecOptions::default();

    // 1. Range filter match & fast_filter_count parity over 40 random ranges (clean + deleted + DLS).
    let mut rng = XorShift64(0x9999_AAAA);
    for (seg, sec) in [
        (&clean_segs[0], &sec_unrestricted),
        (&clean_segs[1], &sec_unrestricted),
        (&deleted_segs[0], &sec_dls),
        (&deleted_segs[1], &sec_unrestricted),
    ] {
        for i in 0..20 {
            let (lo, hi) = match i {
                0 => (0, 100),                                         // disjoint below
                1 => (i64::MAX - 100, i64::MAX),                       // disjoint above
                2 => (base_dst - 1_000_000, fall_dst + 1_000_000_000), // all inside
                _ => {
                    let a = base_dst + (rng.next_u64() % (86_400_000 * 6)) as i64;
                    let w = (rng.next_u64() % (86_400_000 * 4)) as i64;
                    (a, a + w)
                }
            };
            let q = range_query(lo, hi);
            let plan = PreparedShardPlan::prepare(&q, &[seg.as_ref()], sec, &analyzers, opts)
                .expect("plan");
            let mut win_bits = FixedBitset::new_empty(DOCS);
            let mut win_count = 0_u64;
            plan.eval_segment_windows(
                seg.as_ref(),
                sec,
                &analyzers,
                false,
                None,
                |base, mask, _| {
                    win_count += u64::from(mask.count_ones());
                    for rel in 0..1024 {
                        if mask.is_set(rel) {
                            win_bits.set(base + rel as u32);
                        }
                    }
                    Ok(())
                },
            )
            .expect("eval windows");

            let (fast_match, fast_stats) =
                execute_query_filter_match(&q, seg.as_ref(), sec, &analyzers, opts)
                    .expect("fast match");
            assert_eq!(
                fast_stats.docs_matched, win_count,
                "range i={i} lo={lo} hi={hi}"
            );
            if let Some(fc) = plan.fast_filter_count(seg.as_ref(), sec).expect("fc") {
                assert_eq!(fc, win_count, "fast_filter_count i={i}");
            }
            let live = seg.effective_live_docs(sec);
            match fast_match {
                SegmentFilterMatch::Empty => assert_eq!(win_count, 0),
                SegmentFilterMatch::All => assert_eq!(win_count, u64::from(live.count_ones())),
                SegmentFilterMatch::Bitset(bits) => {
                    for d in 0..DOCS {
                        let w = (d >> 6) as usize;
                        let bit = d & 63;
                        let actual = (bits.word(w) >> bit) & 1 != 0;
                        let expected = (win_bits.word(w) >> bit) & 1 != 0;
                        assert_eq!(actual, expected, "doc {d} mismatch");
                    }
                }
            }
        }
    }

    // 2. Compare fast MatchSource path vs closure-mask reference path across agg variants.
    let queries = [
        // Classic log_terms_histo (fused).
        r#"{
            "by_status":{"terms":{"field":"status","size":10}},
            "over_time":{"date_histogram":{"field":"@timestamp","fixed_interval":"1h"}}
        }"#,
        // Two histograms on same field (shared decoded window) + missing + offset + ext_bounds + min_doc_count:0.
        r#"{
            "by_status":{"terms":{"field":"status","size":20,"missing":999,"min_doc_count":0}},
            "h1":{"date_histogram":{"field":"@timestamp","fixed_interval":"1h","offset":"+15m","min_doc_count":0,"extended_bounds":{"min":"2024-03-10T04:00:00Z","max":"2024-03-10T10:00:00Z"}}},
            "h2":{"date_histogram":{"field":"@timestamp","fixed_interval":"2h","offset":"-10m"}}
        }"#,
        // Non-UTC DST time zone + calendar interval + hard_bounds.
        r#"{
            "by_status":{"terms":{"field":"status","size":10,"missing":0}},
            "ny_hour":{"date_histogram":{"field":"@timestamp","fixed_interval":"1h","time_zone":"America/New_York"}},
            "ny_day":{"date_histogram":{"field":"@timestamp","calendar_interval":"day","time_zone":"America/New_York","min_doc_count":0}},
            "bounded":{"date_histogram":{"field":"@timestamp","fixed_interval":"30m","hard_bounds":{"min":"2024-03-10T05:30:00Z","max":"2024-03-10T08:00:00Z"}}}
        }"#,
        // Sub-aggregations + filter/filters wrappers.
        r#"{
            "by_status":{"terms":{"field":"status","size":5},"aggs":{"over_time":{"date_histogram":{"field":"@timestamp","fixed_interval":"2h"}}}},
            "f":{"filter":{"range":{"@timestamp":{"gte":1710046800000}}},"aggs":{"st":{"terms":{"field":"status","size":10}},"h":{"date_histogram":{"field":"@timestamp","fixed_interval":"1h"}}}},
            "fs":{"filters":{"filters":{"a":{"range":{"status":{"gte":400}}},"b":{"range":{"status":{"lt":400}}}}},"aggs":{"st":{"terms":{"field":"status","size":10}}}}
        }"#,
    ];

    for (label, segs, sec) in [
        ("clean", &clean_segs, &sec_unrestricted),
        ("deleted_dls", &deleted_segs, &sec_dls),
        ("fls", &clean_segs, &sec_fls),
        ("multi", &multi_segs, &sec_unrestricted),
    ] {
        // Test MatchSource::all AND a partial bitset matching ~35% of docs.
        let mut pbits0 = FixedBitset::new_empty(DOCS);
        for d in 700..3000 {
            if d % 3 != 0 || (1024..2048).contains(&d) {
                pbits0.set(d);
            }
        }
        let mut pbits1 = FixedBitset::new_empty(DOCS);
        for d in 0..4096 {
            pbits1.set(d);
        }
        let sources = [
            ("all", MatchSource::all(segs.len())),
            (
                "partial",
                MatchSource::new(vec![
                    SegmentMatches::bitset(Arc::new(pbits0.clone())),
                    SegmentMatches::bitset(Arc::new(pbits1.clone())),
                ]),
            ),
        ];
        for (src_label, source) in sources {
            for (qi, json) in queries.iter().enumerate() {
                let tree = parse_aggs(json).expect("parse agg");
                let fast =
                    execute_aggs_with_matches(&tree, segs, sec, None, &source).expect("fast agg");
                let reference = execute_aggs_with_masks(
                    &tree,
                    segs,
                    sec,
                    None,
                    |seg_i, base, m: &mut SelectionMask| {
                        let mut c = source.segment(seg_i).expect("seg").cursor();
                        c.fill(base, DOCS, m);
                    },
                )
                .expect("ref agg");
                assert_eq!(
                    format_aggregations_json(&fast).expect("fast json"),
                    format_aggregations_json(&reference).expect("ref json"),
                    "mismatch label={label} src={src_label} q={qi}"
                );
            }
        }
    }

    // 3. Split-index partial reduce parity.
    let split_tree = parse_aggs(
        r#"{
            "by_status":{"terms":{"field":"status","size":10}},
            "over_time":{"date_histogram":{"field":"@timestamp","fixed_interval":"1h"}}
        }"#,
    )
    .expect("split tree");
    let source = MatchSource::all(clean_segs.len());
    let partial = execute_partial(
        &split_tree,
        &clean_segs,
        &sec_unrestricted,
        None,
        None,
        &[0, 1],
        &["logs-0".to_owned(), "logs-1".to_owned()],
        Some(&source),
        |_, _| 0.0,
    )
    .expect("partial");
    let reduced = finalize(partial, &split_tree, None, None).expect("finalize");
    let direct =
        execute_aggs_with_matches(&split_tree, &clean_segs, &sec_unrestricted, None, &source)
            .expect("direct");
    assert_eq!(
        format_aggregations_json(&reduced).expect("reduced json"),
        format_aggregations_json(&direct).expect("direct json"),
        "split reduce mismatch"
    );
}
