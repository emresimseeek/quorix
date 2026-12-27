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
