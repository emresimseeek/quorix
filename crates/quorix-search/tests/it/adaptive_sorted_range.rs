//! Correctness tests for adaptive cost-based sorted numeric/date range+filter execution:
//! covers frequent (ts-walk), rare (filter-first), correlated plan switch across duplicate-key
//! split boundaries, `_shard_doc` ties, `search_after` pagination, `track_total_hits`,
//! cross-shard shared bounds, deletions, and DLS.

#![deny(unsafe_code)]

use std::sync::Arc;

use quorix_common::{
    CancellationToken, DlsFilter, FieldId, FixedBitset, PoolConfig, PrimaryTerm, SecurityContext,
    SegmentUlid, SeqNo, ThreadPoolRegistry, ThreadPoolRegistryConfig,
};
use quorix_index::{
    BkdSectionWriter, DlsBitsetProvider, DocValuesSectionWriter, FieldInfoEntry, FieldInfosProto,
    IdEntry, IdPrimaryIndexWriter, LiveDocs, QsegReader, QsegSegmentReader, QsegWriter,
    SectionKind, SegmentReader, StoredFieldsWriter,
};
use quorix_query::{
    AnalyzerRegistry, BoolQuery, Query, RangeBound, RangeQuery, RangeValue, TermQuery, TermValue,
    TrackTotalHits,
};
use quorix_search::{
    LocalSearchCoordinator, SearchGroup, SearchRequest, SortOrder, SortSpec, SortValue,
};

fn ulid_from_seed(seed: u64) -> SegmentUlid {
    let mut bytes = [0u8; 16];
    bytes[..8].copy_from_slice(&seed.to_be_bytes());
    bytes[8..].copy_from_slice(&seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).to_be_bytes());
    SegmentUlid::from_bytes(bytes)
}

fn make_coordinator(threads: usize) -> LocalSearchCoordinator {
    let cfg = ThreadPoolRegistryConfig::default_for_cores(threads)
        .with_search(PoolConfig::new(threads, 64).expect("valid pool config"));
    LocalSearchCoordinator::new(Arc::new(
        ThreadPoolRegistry::new(cfg).expect("pool registry"),
    ))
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

fn build_log_segment(
    seed: u64,
    timestamps: &[Option<i64>],
    statuses: &[Option<i64>],
    deleted: &[u32],
    dls_hidden: &[u32],
) -> Arc<dyn SegmentReader> {
    let doc_count = timestamps.len() as u32;
    assert_eq!(doc_count as usize, statuses.len());
    let ulid = ulid_from_seed(seed);
    let mut qseg = QsegWriter::new(ulid, doc_count).expect("QsegWriter::new");
    let field_infos = FieldInfosProto {
        schema_version: 1,
        fields: vec![
            FieldInfoEntry {
                field_id: 1,
                name: "@timestamp".to_owned(),
                field_type: "date".to_owned(),
                multi_valued: false,
                indexed: false,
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
                indexed: false,
                doc_values: true,
                stored: false,
                norms: false,
                has_positions: false,
                has_offsets: false,
                analyzer: None,
                similarity: None,
            },
        ],
    };
    qseg.add_field_infos(&field_infos).expect("field infos");

    let mut dv = DocValuesSectionWriter::new(doc_count).expect("dv writer");
    dv.add_date_millis_column(FieldId::new(1), timestamps)
        .expect("ts dv");
    dv.add_i64_column(FieldId::new(2), statuses)
        .expect("status dv");
    dv.write_to_qseg(&mut qseg).expect("write dv");

    let present_i64 = |vals: &[Option<i64>]| -> Vec<(u32, i64)> {
        vals.iter()
            .enumerate()
            .filter_map(|(d, v)| v.map(|v| (d as u32, v)))
            .collect()
    };
    let mut bkd = BkdSectionWriter::with_max_points_in_leaf(64).expect("bkd writer");
    bkd.add_date_millis_field(FieldId::new(1), &present_i64(timestamps))
        .expect("bkd ts");
    bkd.add_i64_field(FieldId::new(2), &present_i64(statuses))
        .expect("bkd status");
    qseg.add_section(SectionKind::BkdPoints, bkd.finish().expect("bkd finish"))
        .expect("add bkd");

    let mut sf = StoredFieldsWriter::with_defaults();
    for d in 0..doc_count {
        sf.append_raw_utf8(format!(r#"{{"seg":{seed},"doc":{d}}}"#).as_bytes())
            .expect("append source");
    }
    sf.finish_into_qseg(&mut qseg).expect("write stored fields");

    let mut idw = IdPrimaryIndexWriter::new();
    for d in 0..doc_count {
        let entry = IdEntry::new(
            d,
            1,
            SeqNo::new(u64::from(d) + 1).expect("seq_no"),
            PrimaryTerm::new(1),
        )
        .expect("id entry");
        idw.add(format!("s{seed}-d{d}"), entry).expect("add id");
    }
    idw.write_to_qseg(&mut qseg).expect("write id index");

    let (bytes, _) = qseg.into_bytes().expect("into_bytes");
    let reader = Arc::new(QsegReader::open_bytes(bytes).expect("open_bytes"));
    let live_docs = if deleted.is_empty() {
        None
    } else {
        let mut ld = LiveDocs::new_all_live(ulid, doc_count).expect("live docs");
        for &d in deleted {
            let _ = ld.delete(d).expect("delete");
        }
        Some(Arc::new(ld))
    };
    let dls_provider: Option<Arc<dyn DlsBitsetProvider>> = if dls_hidden.is_empty() {
        None
    } else {
        let mut allowed = FixedBitset::new_all_set(doc_count);
        for &d in dls_hidden {
            allowed.clear(d);
        }
        Some(Arc::new(StaticDlsProvider {
            allowed: Arc::new(allowed),
        }))
    };
    Arc::new(QsegSegmentReader::from_qseg(reader, live_docs, dls_provider).expect("from_qseg"))
}

fn filter_query(lo: i64, hi: i64, status: i64) -> Query {
    Query::Bool(BoolQuery {
        must: Vec::new(),
        filter: vec![
            Query::Range(RangeQuery {
                field: "@timestamp".to_owned(),
                lower: RangeBound::Included(RangeValue::DateMillis(lo)),
                upper: RangeBound::Included(RangeValue::DateMillis(hi)),
                boost: 1.0,
                relation: quorix_query::RangeRelation::Intersects,
            }),
            Query::Term(TermQuery {
                field: "status".to_owned(),
                value: TermValue::Int(status),
                boost: 1.0,
                doc_freq: None,
            }),
        ],
        should: Vec::new(),
        must_not: Vec::new(),
        minimum_should_match: None,
        boost: 1.0,
    })
}

#[allow(clippy::too_many_arguments)]
fn assert_matches_reference(
    coord: &LocalSearchCoordinator,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    query: &Query,
    sort: &[SortSpec],
    size: usize,
    track_total_hits: TrackTotalHits,
    search_after: Option<Vec<SortValue>>,
    force_shard_doc: bool,
) -> Vec<Vec<SortValue>> {
    let analyzers = AnalyzerRegistry::default();
    let mut fast_req = SearchRequest::new("idx", query.clone());
    fast_req.size = size;
    fast_req.sort = sort.to_vec();
    fast_req.track_total_hits = track_total_hits;
    fast_req.search_after = search_after;
    // `track_scores: true` forces the exhaustive generic window evaluator as the oracle.
    let mut ref_req = fast_req.clone();
    ref_req.track_scores = true;
    let fast_groups = [SearchGroup {
        segments: 0..segments.len(),
        request: fast_req,
    }];
    let ref_groups = [SearchGroup {
        segments: 0..segments.len(),
        request: ref_req,
    }];
    let fast = coord
        .search_groups(
            segments,
            &fast_groups,
            &analyzers,
            sec,
            CancellationToken::new(),
            force_shard_doc,
        )
        .expect("adaptive search");
    let oracle = coord
        .search_groups(
            segments,
            &ref_groups,
            &analyzers,
            sec,
            CancellationToken::new(),
            force_shard_doc,
        )
        .expect("reference search");
    assert_eq!(fast.total_hits, oracle.total_hits, "total_hits mismatch");
    let fast_ids: Vec<&str> = fast.hits.iter().map(|h| h.id.as_str()).collect();
    let oracle_ids: Vec<&str> = oracle.hits.iter().map(|h| h.id.as_str()).collect();
    assert_eq!(fast_ids, oracle_ids, "hit ids/order mismatch");
    let fast_keys: Vec<Vec<SortValue>> = fast.hits.iter().map(|h| h.sort.clone()).collect();
    let oracle_keys: Vec<Vec<SortValue>> = oracle.hits.iter().map(|h| h.sort.clone()).collect();
    assert_eq!(fast_keys, oracle_keys, "sort keys mismatch");
    fast_keys
}

#[test]
fn adaptive_switch_preserves_hits_and_ties_across_split_boundary() {
    // Place correlated status=200 (~11.9%, triggers Plan 1 -> Plan 2 switch inside `tied_ts_1`)
    // and status=304 (~28.2%, triggers Plan 1 -> Plan 3 SIMD switch inside `tied_ts_2`) behind
    // high-timestamp docs with tied boundary runs spanning multiple 64-point BKD leaves.
    let n = 80_000_usize;
    let mut timestamps = Vec::with_capacity(n);
    let mut statuses = Vec::with_capacity(n);
    let tied_ts_1 = 1_700_000_200_000_i64;
    let tied_ts_2 = 1_700_000_100_000_i64;
    for d in 0..n {
        let ts = if d < 57_000 {
            1_700_000_000_000_i64 + (d as i64)
        } else if d < 58_000 {
            // 1,000 tied documents spanning 16 consecutive 64-point BKD leaves (Plan 1 -> Plan 3).
            tied_ts_2
        } else if d < 70_000 {
            tied_ts_2 + 1_000 + (d as i64)
        } else if d < 71_000 {
            // 1,000 tied documents spanning 16 consecutive 64-point BKD leaves (Plan 1 -> Plan 2).
            tied_ts_1
        } else {
            tied_ts_1 + 1_000 + (d as i64)
        };
        let status = if d < 9_500 {
            200
        } else if d < 32_000 {
            304
        } else if (57_000..57_950).contains(&d) && d % 60 == 0 {
            // 16 matching docs spread across the Plan 1 -> Plan 3 tied boundary (< cap 20).
            304
        } else if (70_000..70_950).contains(&d) && d % 60 == 0 {
            // 16 matching docs spread across the Plan 1 -> Plan 2 tied boundary (< cap 20).
            200
        } else if d == 75_000 {
            200
        } else if d == 75_001 {
            304
        } else if d == 70_500 || d == 70_600 {
            503
        } else {
            404
        };
        timestamps.push(Some(ts));
        statuses.push(Some(status));
    }
    let seg = build_log_segment(1, &timestamps, &statuses, &[], &[]);
    let coord = make_coordinator(2);
    let sec = SecurityContext::unrestricted();

    for order in [SortOrder::Desc, SortOrder::Asc] {
        let sort = [SortSpec::field("@timestamp").with_order(order)];
        for status in [200, 304, 503, 404] {
            let query = filter_query(1_700_000_000_000, 1_700_200_000_000, status);
            for tth in [
                TrackTotalHits::Accurate,
                TrackTotalHits::Count(20),
                TrackTotalHits::Count(0),
            ] {
                for size in [5, 15] {
                    let first_page = assert_matches_reference(
                        &coord,
                        std::slice::from_ref(&seg),
                        &sec,
                        &query,
                        &sort,
                        size,
                        tth,
                        None,
                        false,
                    );
                    if let Some(cursor) = first_page.last().cloned() {
                        let _ = assert_matches_reference(
                            &coord,
                            std::slice::from_ref(&seg),
                            &sec,
                            &query,
                            &sort,
                            size,
                            tth,
                            Some(cursor),
                            false,
                        );
                    }
                    let pit_page = assert_matches_reference(
                        &coord,
                        std::slice::from_ref(&seg),
                        &sec,
                        &query,
                        &sort,
                        size,
                        tth,
                        None,
                        true,
                    );
                    if let Some(cursor) = pit_page.last().cloned() {
                        let _ = assert_matches_reference(
                            &coord,
                            std::slice::from_ref(&seg),
                            &sec,
                            &query,
                            &sort,
                            size,
                            tth,
                            Some(cursor),
                            true,
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn cross_shard_skipping_deletes_and_dls_match_reference() {
    let make_data = |base_ts: i64| {
        let mut ts = Vec::with_capacity(1_024);
        let mut st = Vec::with_capacity(1_024);
        for d in 0..1_024_usize {
            if d % 37 == 0 {
                ts.push(None);
                st.push(Some(200));
            } else {
                ts.push(Some(base_ts + ((d as i64) % 40) * 1_000));
                st.push(Some(if d % 25 == 0 { 503 } else { 200 }));
            }
        }
        (ts, st)
    };
    let (ts0, st0) = make_data(1_700_000_000_000);
    let (ts1, st1) = make_data(1_700_000_010_000);
    let (ts2, st2) = make_data(1_700_500_000_000); // disjoint from range below
    let deleted: Vec<u32> = (0..1_024).filter(|d| d % 11 == 0).collect();
    let dls_hidden: Vec<u32> = (0..1_024).filter(|d| d % 7 == 0).collect();

    let seg0 = build_log_segment(10, &ts0, &st0, &deleted, &[]);
    let seg1 = build_log_segment(11, &ts1, &st1, &[], &dls_hidden);
    let seg2 = build_log_segment(12, &ts2, &st2, &[], &[]);
    let segments = vec![seg0, seg1, seg2];
    let coord = make_coordinator(2);
    let analyzers = AnalyzerRegistry::default();
    let sec = SecurityContext::unrestricted().with_dls(DlsFilter::Predicate {
        expr_hash: 42,
        raw_query_json: r#"{"term":{"status":200}}"#.into(),
        has_user_substitution: false,
    });

    for order in [SortOrder::Desc, SortOrder::Asc] {
        for status in [200, 503] {
            for tth in [TrackTotalHits::Accurate, TrackTotalHits::Count(20)] {
                let mut req = SearchRequest::new(
                    "idx",
                    filter_query(1_700_000_000_000, 1_700_000_060_000, status),
                );
                req.size = 15;
                req.sort = vec![SortSpec::field("@timestamp").with_order(order)];
                req.track_total_hits = tth;
                let mut oracle_req = req.clone();
                oracle_req.track_scores = true;
                let groups_fast = vec![
                    SearchGroup {
                        segments: 0..1,
                        request: req.clone(),
                    },
                    SearchGroup {
                        segments: 1..3,
                        request: req,
                    },
                ];
                let groups_oracle = vec![
                    SearchGroup {
                        segments: 0..1,
                        request: oracle_req.clone(),
                    },
                    SearchGroup {
                        segments: 1..3,
                        request: oracle_req,
                    },
                ];
                let fast = coord
                    .search_groups(
                        &segments,
                        &groups_fast,
                        &analyzers,
                        &sec,
                        CancellationToken::new(),
                        false,
                    )
                    .expect("groups fast");
                let oracle = coord
                    .search_groups(
                        &segments,
                        &groups_oracle,
                        &analyzers,
                        &sec,
                        CancellationToken::new(),
                        false,
                    )
                    .expect("groups oracle");
                assert_eq!(fast.total_hits, oracle.total_hits);
                let fast_ids: Vec<&str> = fast.hits.iter().map(|h| h.id.as_str()).collect();
                let oracle_ids: Vec<&str> = oracle.hits.iter().map(|h| h.id.as_str()).collect();
                assert_eq!(fast_ids, oracle_ids);
            }
        }
    }
}

#[test]
fn multi_age_segments_cursor_missing_deletes_and_total_hits_match_reference() {
    // Build three segments of different age with overlapping boundaries, ties across segments,
    // deleted docs, and missing values in both `@timestamp` and `status`.
    let make_seg = |base_ts: i64, count: usize, status_fn: &dyn Fn(usize) -> Option<i64>| {
        let mut ts = Vec::with_capacity(count);
        let mut st = Vec::with_capacity(count);
        for d in 0..count {
            let t = if d % 29 == 0 {
                None
            } else if d % 17 == 0 {
                // Shared boundary timestamp to force cross-segment ties.
                Some(1_700_050_000_000)
            } else {
                Some(base_ts + ((d as i64) % 120) * 1_000)
            };
            ts.push(t);
            st.push(status_fn(d));
        }
        (ts, st)
    };
    let (ts_old, st_old) = make_seg(1_700_000_000_000, 12_000, &|d| {
        if d % 41 == 0 {
            None
        } else if d % 20 == 0 {
            Some(404)
        } else {
            Some(200)
        }
    });
    let (ts_mid, st_mid) = make_seg(1_700_040_000_000, 12_000, &|d| {
        if d % 53 == 0 {
            None
        } else if d % 10 == 0 {
            Some(404)
        } else {
            Some(200)
        }
    });
    let (ts_new, st_new) = make_seg(1_700_080_000_000, 12_000, &|d| {
        if d % 47 == 0 {
            None
        } else if d % 33 == 0 {
            Some(404)
        } else {
            Some(200)
        }
    });
    // Fourth segment where every live doc has status=200 (exercises trivial-filter drop and
    // whole-cell BKD `count_range`).
    let ts_all: Vec<Option<i64>> = (0..6_000)
        .map(|d| Some(1_700_020_000_000 + (d as i64 % 50) * 1_000))
        .collect();
    let st_all: Vec<Option<i64>> = vec![Some(200); 6_000];

    let del_old: Vec<u32> = (0..12_000).filter(|d| d % 13 == 0).collect();
    let del_new: Vec<u32> = (0..12_000).filter(|d| d % 19 == 0).collect();
    let segments = vec![
        build_log_segment(101, &ts_old, &st_old, &del_old, &[]),
        build_log_segment(102, &ts_mid, &st_mid, &[], &[]),
        build_log_segment(103, &ts_new, &st_new, &del_new, &[]),
        build_log_segment(104, &ts_all, &st_all, &[], &[]),
    ];
    let coord = make_coordinator(2);
    let sec = SecurityContext::unrestricted();

    // Cover both filtered (`status=200/404`) and pure range (`extra_filters.is_empty()`).
    let range_only = Query::Range(RangeQuery {
        field: "@timestamp".to_owned(),
        lower: RangeBound::Included(RangeValue::DateMillis(1_700_000_000_000)),
        upper: RangeBound::Included(RangeValue::DateMillis(1_700_200_000_000)),
        boost: 1.0,
        relation: quorix_query::RangeRelation::Intersects,
    });
    let queries = [
        range_only,
        filter_query(1_700_000_000_000, 1_700_200_000_000, 200),
        filter_query(1_700_000_000_000, 1_700_200_000_000, 404),
    ];

    for query in &queries {
        for order in [SortOrder::Desc, SortOrder::Asc] {
            let sort = [SortSpec::field("@timestamp").with_order(order)];
            for tth in [
                TrackTotalHits::Accurate,
                TrackTotalHits::Count(0),
                TrackTotalHits::Count(15),
                TrackTotalHits::Count(10_000),
            ] {
                for force_shard_doc in [false, true] {
                    let mut cursor = None;
                    for _page in 0..3 {
                        let keys = assert_matches_reference(
                            &coord,
                            &segments,
                            &sec,
                            query,
                            &sort,
                            10,
                            tth,
                            cursor,
                            force_shard_doc,
                        );
                        cursor = keys.last().cloned();
                        if cursor.is_none() {
                            break;
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn randomized_leaf_boundary_and_shard_parity_matches_reference() {
    // Segment 0 matches the exact leaf-boundary early-exit case:
    // 1,024 docs (512-point BKD leaves): 500x1, 1x2, 20x3, 503x4; all but last have status=200.
    let mut ts0 = Vec::with_capacity(1024);
    let mut st0 = Vec::with_capacity(1024);
    for d in 0..1024usize {
        let ts = if d < 500 {
            1
        } else if d == 500 {
            2
        } else if d < 521 {
            3
        } else {
            4
        };
        ts0.push(Some(ts));
        st0.push(Some(if d == 1023 { 404 } else { 200 }));
    }

    // Segment 1: 1,536 docs (3 leaves) with ties spanning leaf boundaries, missing values, deletes.
    let mut ts1 = Vec::with_capacity(1536);
    let mut st1 = Vec::with_capacity(1536);
    let mut del1 = Vec::new();
    for d in 0..1536usize {
        let ts = if d < 500 {
            10 + (d as i64 % 5)
        } else if d < 530 {
            20
        } else if d < 1015 {
            21 + ((d - 530) as i64 / 4)
        } else if d < 1040 {
            200
        } else if d % 97 == 0 {
            // Keep missing values sparse so BKD stays active on most checks.
            ts1.push(None);
            st1.push(Some(200));
            continue;
        } else {
            210 + (d as i64 % 7)
        };
        let status = match d % 11 {
            0..=6 => Some(200),
            7..=8 => Some(301),
            9 => Some(404),
            _ => None,
        };
        ts1.push(Some(ts));
        st1.push(status);
        if d % 29 == 0 {
            del1.push(d as u32);
        }
    }

    // Segment 2: 600 docs, single status=200 (all-live).
    let ts2: Vec<Option<i64>> = (0..600).map(|d| Some((d % 25) as i64)).collect();
    let st2: Vec<Option<i64>> = vec![Some(200); 600];

    // Segment 3 (second shard): 1,024 docs with ties and deletes.
    let mut ts3 = Vec::with_capacity(1024);
    let mut st3 = Vec::with_capacity(1024);
    let mut del3 = Vec::new();
    for d in 0..1024usize {
        let ts = if d < 512 { 3 } else { 15 + (d as i64 % 8) };
        ts3.push(Some(ts));
        st3.push(Some(if d % 5 == 0 { 404 } else { 200 }));
        if d % 17 == 0 {
            del3.push(d as u32);
        }
    }

    let segs = [
        build_log_segment(201, &ts0, &st0, &[], &[]),
        build_log_segment(202, &ts1, &st1, &del1, &[]),
        build_log_segment(203, &ts2, &st2, &[], &[]),
        build_log_segment(204, &ts3, &st3, &del3, &[]),
    ];
    let coord = make_coordinator(2);
    let sec = SecurityContext::unrestricted();
    let analyzers = AnalyzerRegistry::default();

    // Direct regression check for the exact P1 leaf-boundary example.
    let p1_q = filter_query(2, 3, 200);
    let p1_sort = [SortSpec::field("@timestamp").with_order(SortOrder::Asc)];
    assert_matches_reference(
        &coord,
        &segs[0..1],
        &sec,
        &p1_q,
        &p1_sort,
        1,
        TrackTotalHits::Count(5),
        None,
        false,
    );

    // Deterministic xorshift64 over 2,500 cases including leaf-boundary borders.
    let mut state = 0x5EED_CAFE_1234_5678_u64;
    let mut next_u64 = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let borders: &[i64] = &[
        0, 1, 2, 3, 4, 5, 9, 10, 14, 19, 20, 21, 24, 25, 199, 200, 201, 209, 210, 216, 220,
    ];
    let statuses: &[i64] = &[200, 301, 404, 500];
    let tths = [
        TrackTotalHits::Count(0),
        TrackTotalHits::Count(1),
        TrackTotalHits::Count(3),
        TrackTotalHits::Count(5),
        TrackTotalHits::Count(10),
        TrackTotalHits::Count(15),
        TrackTotalHits::Count(25),
        TrackTotalHits::Count(10_000),
        TrackTotalHits::Accurate,
    ];

    for case in 0..2500usize {
        let a = borders[(next_u64() as usize) % borders.len()];
        let b = borders[(next_u64() as usize) % borders.len()];
        let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
        let use_filter = (next_u64() & 3) != 0;
        let query = if use_filter {
            let st = statuses[(next_u64() as usize) % statuses.len()];
            filter_query(lo, hi, st)
        } else {
            Query::Range(RangeQuery {
                field: "@timestamp".to_owned(),
                lower: RangeBound::Included(RangeValue::DateMillis(lo)),
                upper: RangeBound::Included(RangeValue::DateMillis(hi)),
                boost: 1.0,
                relation: quorix_query::RangeRelation::Intersects,
            })
        };
        let order = if (next_u64() & 1) == 0 {
            SortOrder::Asc
        } else {
            SortOrder::Desc
        };
        let sort = vec![SortSpec::field("@timestamp").with_order(order)];
        let size = ((next_u64() as usize) % 20) + 1;
        let tth = tths[(next_u64() as usize) % tths.len()];
        let force_shard_doc = (next_u64() & 1) == 1;
        let layout = (next_u64() as usize) % 3;

        let mut fast_req = SearchRequest::new("idx", query.clone());
        fast_req.size = size;
        fast_req.sort = sort;
        fast_req.track_total_hits = tth;
        let mut ref_req = fast_req.clone();
        ref_req.track_scores = true;

        let (slice, fast_groups, ref_groups): (&[_], Vec<SearchGroup>, Vec<SearchGroup>) =
            match layout {
                0 => (
                    &segs[0..1],
                    vec![SearchGroup {
                        segments: 0..1,
                        request: fast_req,
                    }],
                    vec![SearchGroup {
                        segments: 0..1,
                        request: ref_req,
                    }],
                ),
                1 => (
                    &segs[0..3],
                    vec![SearchGroup {
                        segments: 0..3,
                        request: fast_req,
                    }],
                    vec![SearchGroup {
                        segments: 0..3,
                        request: ref_req,
                    }],
                ),
                _ => (
                    &segs[0..4],
                    vec![
                        SearchGroup {
                            segments: 0..2,
                            request: fast_req.clone(),
                        },
                        SearchGroup {
                            segments: 2..4,
                            request: fast_req,
                        },
                    ],
                    vec![
                        SearchGroup {
                            segments: 0..2,
                            request: ref_req.clone(),
                        },
                        SearchGroup {
                            segments: 2..4,
                            request: ref_req,
                        },
                    ],
                ),
            };
        let fast = coord
            .search_groups(
                slice,
                &fast_groups,
                &analyzers,
                &sec,
                CancellationToken::new(),
                force_shard_doc,
            )
            .expect("fast search");
        let oracle = coord
            .search_groups(
                slice,
                &ref_groups,
                &analyzers,
                &sec,
                CancellationToken::new(),
                force_shard_doc,
            )
            .expect("oracle search");
        assert_eq!(
            fast.total_hits, oracle.total_hits,
            "case {case}: total_hits mismatch lo={lo} hi={hi} order={order:?} size={size} tth={tth:?} layout={layout}"
        );
        let fast_ids: Vec<&str> = fast.hits.iter().map(|h| h.id.as_str()).collect();
        let oracle_ids: Vec<&str> = oracle.hits.iter().map(|h| h.id.as_str()).collect();
        assert_eq!(
            fast_ids, oracle_ids,
            "case {case}: hit ids mismatch lo={lo} hi={hi} order={order:?} size={size} tth={tth:?} layout={layout}"
        );
        let fast_keys: Vec<&[SortValue]> = fast.hits.iter().map(|h| h.sort.as_slice()).collect();
        let oracle_keys: Vec<&[SortValue]> =
            oracle.hits.iter().map(|h| h.sort.as_slice()).collect();
        assert_eq!(
            fast_keys, oracle_keys,
            "case {case}: sort keys mismatch lo={lo} hi={hi} order={order:?} size={size} tth={tth:?} layout={layout}"
        );
    }
}

/// P2-F8 / Gap G1: sparse sort fields where an extra term filter matches exactly
/// `bkd_sort.point_count()` documents must never be dropped as matching the whole segment.
#[test]
fn p2_f8_sparse_sort_field_matches_exhaustive_oracle() {
    let coord = make_coordinator(2);
    let analyzers = AnalyzerRegistry::with_builtins();
    let sec = SecurityContext::unrestricted();

    // Direct counterexample from P2-F8: docs 0..50 have ts + status=1, docs 50..100 omit ts + status=2.
    let mut ts = Vec::with_capacity(100);
    let mut status = Vec::with_capacity(100);
    for i in 0..100_i64 {
        if i < 50 {
            ts.push(Some(1000 + i));
            status.push(Some(1));
        } else {
            ts.push(None);
            status.push(Some(2));
        }
    }
    let seg = build_log_segment(7001, &ts, &status, &[], &[]);
    let segs = [seg];
    let q = Query::Bool(BoolQuery {
        filter: vec![
            Query::Range(RangeQuery {
                field: "@timestamp".to_owned(),
                lower: RangeBound::Included(RangeValue::DateMillis(1000)),
                upper: RangeBound::Included(RangeValue::DateMillis(2000)),
                boost: 1.0,
                relation: quorix_query::RangeRelation::Intersects,
            }),
            Query::Term(TermQuery {
                field: "status".to_owned(),
                value: TermValue::Int(2),
                doc_freq: None,
                boost: 1.0,
            }),
        ],
        ..BoolQuery::default()
    });
    let mut fast_req = SearchRequest::new("logs", q.clone());
    fast_req.size = 20;
    fast_req.track_total_hits = TrackTotalHits::Accurate;
    fast_req.sort = vec![SortSpec::field("@timestamp").with_order(SortOrder::Asc)];
    let mut oracle_req = fast_req.clone();
    oracle_req.track_scores = true;
    let fast = coord
        .search(&segs, &fast_req, &analyzers, &sec, CancellationToken::new())
        .expect("fast");
    let oracle = coord
        .search(
            &segs,
            &oracle_req,
            &analyzers,
            &sec,
            CancellationToken::new(),
        )
        .expect("oracle");
    assert_eq!(
        fast.total_hits.value, 0,
        "no doc has both ts in range and status=2"
    );
    assert_eq!(fast.total_hits, oracle.total_hits);
    assert!(fast.hits.is_empty());

    // Seeded sweep across sparse sort columns, random term counts (often equaling point_count),
    // optional deletes, and DLS.
    let mut rng = 0x5eed_f800_0001_u64;
    let mut next = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };
    for case in 0..80_u32 {
        let doc_count = 60 + (next() % 140) as usize;
        let present_count = 10 + (next() % (doc_count as u64 - 15)) as usize;
        let mut ts_vals = Vec::with_capacity(doc_count);
        let mut st_vals = Vec::with_capacity(doc_count);
        for d in 0..doc_count {
            if d < present_count {
                ts_vals.push(Some(1000 + (next() % 500) as i64));
                st_vals.push(Some((next() % 3) as i64));
            } else {
                ts_vals.push(None);
                // Bias half the cases so status=2 has count == present_count.
                st_vals.push(Some(if case.is_multiple_of(2) {
                    2
                } else {
                    (next() % 4) as i64
                }));
            }
        }
        let deleted: Vec<u32> = if case % 4 == 0 {
            (0..doc_count as u32).filter(|d| d % 11 == 0).collect()
        } else {
            Vec::new()
        };
        let s = build_log_segment(7100 + u64::from(case), &ts_vals, &st_vals, &deleted, &[]);
        let slice = [s];
        let lo = 1000 + (next() % 200) as i64;
        let hi = lo + 100 + (next() % 400) as i64;
        let target_status = (next() % 4) as i64;
        let query = Query::Bool(BoolQuery {
            filter: vec![
                Query::Range(RangeQuery {
                    field: "@timestamp".to_owned(),
                    lower: RangeBound::Included(RangeValue::DateMillis(lo)),
                    upper: RangeBound::Included(RangeValue::DateMillis(hi)),
                    boost: 1.0,
                    relation: quorix_query::RangeRelation::Intersects,
                }),
                Query::Term(TermQuery {
                    field: "status".to_owned(),
                    value: TermValue::Int(target_status),
                    doc_freq: None,
                    boost: 1.0,
                }),
            ],
            ..BoolQuery::default()
        });
        let order = if case.is_multiple_of(2) {
            SortOrder::Asc
        } else {
            SortOrder::Desc
        };
        let mut req = SearchRequest::new("logs", query);
        req.size = 15;
        req.track_total_hits = TrackTotalHits::Accurate;
        req.sort = vec![
            SortSpec::field("@timestamp").with_order(order),
            SortSpec::doc_asc(),
        ];
        let mut ref_req = req.clone();
        ref_req.track_scores = true;
        let got = coord
            .search(&slice, &req, &analyzers, &sec, CancellationToken::new())
            .expect("fast");
        let exp = coord
            .search(&slice, &ref_req, &analyzers, &sec, CancellationToken::new())
            .expect("oracle");
        assert_eq!(got.total_hits, exp.total_hits, "case {case} total_hits");
        let gids: Vec<&str> = got.hits.iter().map(|h| h.id.as_str()).collect();
        let eids: Vec<&str> = exp.hits.iter().map(|h| h.id.as_str()).collect();
        assert_eq!(gids, eids, "case {case} ids");
    }
}
