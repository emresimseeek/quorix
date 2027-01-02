//! Parity and edge-case tests comparing tie-aware pruned numeric Top-K sorting against
//! the generic exhaustive sort path across codecs, missing modes, ties, deletions, DLS,
//! `size`, and `track_total_hits`.

#![deny(unsafe_code)]

use std::collections::BTreeMap;
use std::sync::Arc;

use quorix_common::{
    CancellationToken, DlsFilter, FieldId, FixedBitset, PoolConfig, PrimaryTerm, SecurityContext,
    SegmentUlid, SeqNo, ThreadPoolRegistry, ThreadPoolRegistryConfig,
};
use quorix_index::{
    BkdSectionWriter, DlsBitsetProvider, DocValuesSectionWriter, FieldBm25Stats, FieldInfoEntry,
    FieldInfosProto, IdEntry, IdPrimaryIndexWriter, LiveDocs, NormsWriter, NumericWindowBounds,
    PostingInput, PostingsSectionWriter, QsegReader, QsegSegmentReader, QsegWriter, SectionKind,
    SegmentReader, StoredFieldsWriter, TermDictSectionWriter, TermMeta, int_to_byte4,
};
use quorix_query::{
    AnalyzerRegistry, BoolQuery, MatchAllQuery, Query, RangeBound, RangeQuery, RangeValue,
    TermQuery, TermValue, TrackTotalHits,
};
use quorix_search::{
    LocalSearchCoordinator, SearchRequest, SortMissing, SortOrder, SortSpec, SortValue,
};

const DOCS_PER_SEG: u32 = 5_120; // 5 × 1024-doc windows (> 1 full 4096-doc block)

fn ulid_from_seed(seed: u64) -> SegmentUlid {
    let mut bytes = [0u8; 16];
    bytes[..8].copy_from_slice(&seed.to_be_bytes());
    bytes[8..].copy_from_slice(&seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).to_be_bytes());
    SegmentUlid::from_bytes(bytes)
}

fn make_coordinator(search_threads: usize) -> LocalSearchCoordinator {
    let cfg = ThreadPoolRegistryConfig::default_for_cores(search_threads)
        .with_search(PoolConfig::new(search_threads, 64).expect("valid pool config"));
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

fn build_numeric_segment(
    seed: u64,
    doc_count: u32,
    deleted: &[u32],
    dls_hidden: &[u32],
) -> Arc<dyn SegmentReader> {
    let ulid = ulid_from_seed(seed);
    let mut qseg = QsegWriter::new(ulid, doc_count).expect("QsegWriter::new");

    let mut postings_map: BTreeMap<String, Vec<PostingInput>> = BTreeMap::new();
    let mut norms = Vec::with_capacity(doc_count as usize);
    let norm_byte = int_to_byte4(1);
    for d in 0..doc_count {
        norms.push(norm_byte);
        let region = if (d + seed as u32).is_multiple_of(3) {
            "tr-istanbul"
        } else {
            "other"
        };
        postings_map
            .entry(region.to_owned())
            .or_default()
            .push(PostingInput::new(d, 1, norm_byte));
    }

    let field_infos = FieldInfosProto {
        schema_version: 1,
        fields: vec![
            FieldInfoEntry {
                field_id: 1,
                name: "region".to_owned(),
                field_type: "keyword".to_owned(),
                multi_valued: false,
                indexed: true,
                doc_values: false,
                stored: false,
                norms: true,
                has_positions: false,
                has_offsets: false,
                analyzer: None,
                similarity: None,
            },
            FieldInfoEntry {
                field_id: 2,
                name: "price_raw".to_owned(),
                field_type: "double".to_owned(),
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
                field_id: 3,
                name: "price_dict".to_owned(),
                field_type: "double".to_owned(),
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
                field_id: 4,
                name: "rank_i64".to_owned(),
                field_type: "long".to_owned(),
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
                field_id: 5,
                name: "count_u64".to_owned(),
                field_type: "unsigned_long".to_owned(),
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
                field_id: 6,
                name: "ts_date".to_owned(),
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
        ],
    };
    qseg.add_field_infos(&field_infos).expect("field infos");
    qseg.set_field_stats(vec![FieldBm25Stats {
        field_id: 1,
        doc_count: u64::from(doc_count),
        sum_total_term_freq: u64::from(doc_count),
        sum_doc_freq: postings_map.values().map(|v| v.len() as u64).sum(),
    }]);

    let mut pw = PostingsSectionWriter::new();
    let mut td = TermDictSectionWriter::new();
    let mut entries = Vec::new();
    for (term, list) in &postings_map {
        let pmeta = pw.write_term(list, true).expect("write postings");
        entries.push((term.as_bytes().to_vec(), TermMeta::from(&pmeta)));
    }
    td.write_field(
        1,
        u64::from(doc_count),
        entries.iter().map(|(k, m)| (k.as_slice(), *m)),
    )
    .expect("write term dict");
    let postings_bytes = pw.finish();
    let (td_bytes, _) = td.finish().expect("finish term dict");
    qseg.add_section(SectionKind::Postings, postings_bytes)
        .expect("add postings");
    qseg.add_section(SectionKind::TermDictFst, td_bytes)
        .expect("add term dict");

    let mut nw = NormsWriter::new(doc_count).expect("norms writer");
    nw.add_field(FieldId::new(1), norms).expect("add norms");
    nw.finish_into_qseg(&mut qseg).expect("write norms");

    let mut price_raw = Vec::with_capacity(doc_count as usize);
    let mut price_dict = Vec::with_capacity(doc_count as usize);
    let mut rank_i64 = Vec::with_capacity(doc_count as usize);
    let mut count_u64 = Vec::with_capacity(doc_count as usize);
    let mut ts_date = Vec::with_capacity(doc_count as usize);

    for d in 0..doc_count {
        let g = d.wrapping_add((seed as u32).wrapping_mul(17));
        // Window 2 (2048..3072) is all missing to exercise ALL_MISSING/missing bounds.
        if (2_048..3_072).contains(&d) {
            price_raw.push(None);
            price_dict.push(None);
            rank_i64.push(None);
            count_u64.push(None);
            ts_date.push(None);
            continue;
        }
        // Sparse missing values in other windows.
        let is_missing = g.is_multiple_of(31);
        if is_missing {
            price_raw.push(None);
            price_dict.push(None);
            rank_i64.push(None);
            count_u64.push(None);
            ts_date.push(None);
            continue;
        }

        // > 64 distinct values -> RAW_64B; includes negative values, -0.0, +0.0, and ties.
        let pr = match g % 503 {
            0 => -0.0_f64,
            1 => 0.0_f64,
            v => ((v as i32 - 200) as f64) * 0.25,
        };
        price_raw.push(Some(pr));

        // <= 12 distinct values -> TABLE_DICT; heavy ties across every window and block.
        let pd = ((g.wrapping_mul(7) % 12) as f64) * 10.5 - 30.0;
        price_dict.push(Some(pd));

        // Signed i64 with ties and negative values.
        let ri = i64::from((g.wrapping_mul(13)) % 250) * 10 - 1_000;
        rank_i64.push(Some(ri));

        // Large u64 values with ties.
        let cu = u64::from((g.wrapping_mul(29)) % 400).wrapping_add(1_000_000_000_000);
        count_u64.push(Some(cu));

        // DateMillis timestamps with ties.
        let ts = 1_700_000_000_000_i64 + i64::from((g.wrapping_mul(19)) % 180) * 86_400_000;
        ts_date.push(Some(ts));
    }

    let mut dv = DocValuesSectionWriter::new(doc_count).expect("dv writer");
    dv.add_f64_column(FieldId::new(2), &price_raw)
        .expect("price_raw");
    dv.add_f64_column(FieldId::new(3), &price_dict)
        .expect("price_dict");
    dv.add_i64_column(FieldId::new(4), &rank_i64)
        .expect("rank_i64");
    dv.add_u64_column(FieldId::new(5), &count_u64)
        .expect("count_u64");
    dv.add_date_millis_column(FieldId::new(6), &ts_date)
        .expect("ts_date");
    dv.write_to_qseg(&mut qseg).expect("write doc values");

    // One 1D tree per sortable column with small leaves so leaf boundaries and ties spanning
    // leaves are exercised by the value-order walk.
    let present = |vals: &[Option<f64>]| -> Vec<(u32, f64)> {
        vals.iter()
            .enumerate()
            .filter_map(|(d, v)| v.map(|v| (d as u32, v)))
            .collect()
    };
    let present_i64 = |vals: &[Option<i64>]| -> Vec<(u32, i64)> {
        vals.iter()
            .enumerate()
            .filter_map(|(d, v)| v.map(|v| (d as u32, v)))
            .collect()
    };
    let present_u64 = |vals: &[Option<u64>]| -> Vec<(u32, u64)> {
        vals.iter()
            .enumerate()
            .filter_map(|(d, v)| v.map(|v| (d as u32, v)))
            .collect()
    };
    let mut bkd = BkdSectionWriter::with_max_points_in_leaf(64).expect("bkd writer");
    bkd.add_f64_field(FieldId::new(2), &present(&price_raw))
        .expect("bkd price_raw");
    bkd.add_f64_field(FieldId::new(3), &present(&price_dict))
        .expect("bkd price_dict");
    bkd.add_i64_field(FieldId::new(4), &present_i64(&rank_i64))
        .expect("bkd rank_i64");
    bkd.add_u64_field(FieldId::new(5), &present_u64(&count_u64))
        .expect("bkd count_u64");
    bkd.add_date_millis_field(FieldId::new(6), &present_i64(&ts_date))
        .expect("bkd ts_date");
    qseg.add_section(SectionKind::BkdPoints, bkd.finish().expect("bkd finish"))
        .expect("add bkd");

    let mut sf = StoredFieldsWriter::with_defaults();
    for d in 0..doc_count {
        let src = format!(r#"{{"seg":{seed},"doc":{d}}}"#);
        sf.append_raw_utf8(src.as_bytes()).expect("append source");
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
        let mut ld = LiveDocs::new_all_live(ulid, doc_count).expect("new_all_live");
        for &doc_id in deleted {
            let _ = ld.delete(doc_id).expect("delete");
        }
        Some(Arc::new(ld))
    };

    let dls_provider: Option<Arc<dyn DlsBitsetProvider>> = if dls_hidden.is_empty() {
        None
    } else {
        let mut allowed = FixedBitset::new_all_set(doc_count);
        for &doc_id in dls_hidden {
            allowed.clear(doc_id);
        }
        Some(Arc::new(StaticDlsProvider {
            allowed: Arc::new(allowed),
        }))
    };

    Arc::new(QsegSegmentReader::from_qseg(reader, live_docs, dls_provider).expect("from_qseg"))
}

fn assert_sort_value_bits_eq(a: &SortValue, b: &SortValue, ctx: &str) {
    match (a, b) {
        (SortValue::F64(x), SortValue::F64(y)) => {
            assert_eq!(
                x.to_bits(),
                y.to_bits(),
                "{ctx}: f64 bit mismatch {x} vs {y}"
            );
        }
        _ => assert_eq!(a, b, "{ctx}: sort value mismatch"),
    }
}

fn run_parity_matrix(
    coord: &LocalSearchCoordinator,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    query: &Query,
    label: &str,
) {
    let analyzers = AnalyzerRegistry::with_builtins();
    let fields = [
        "price_raw",
        "price_dict",
        "rank_i64",
        "count_u64",
        "ts_date",
    ];
    let orders = [SortOrder::Desc, SortOrder::Asc];
    let missings = [SortMissing::Last, SortMissing::First];
    let sizes = [0_usize, 1, 20, 100];
    let track_modes = [
        TrackTotalHits::Count(0),
        TrackTotalHits::Count(10_000),
        TrackTotalHits::Accurate,
    ];

    for field in fields {
        for order in orders {
            for missing in &missings {
                for size in sizes {
                    for track in track_modes {
                        let ctx = format!(
                            "{label} field={field} order={order:?} missing={missing:?} size={size} track={track:?}"
                        );
                        let mut pruned_req = SearchRequest::new("idx", query.clone());
                        pruned_req.size = size;
                        pruned_req.track_total_hits = track;
                        pruned_req.sort = vec![
                            SortSpec::field(field)
                                .with_order(order)
                                .with_missing(missing.clone()),
                        ];

                        // Secondary `_doc ASC` bypasses the single-field primitive fast path,
                        // running the generic exhaustive extractor with identical tie-break order.
                        let mut exhaustive_req = pruned_req.clone();
                        exhaustive_req.sort.push(SortSpec::doc_asc());

                        let pruned = coord
                            .search(
                                segments,
                                &pruned_req,
                                &analyzers,
                                sec,
                                CancellationToken::new(),
                            )
                            .expect("pruned search");
                        let exhaustive = coord
                            .search(
                                segments,
                                &exhaustive_req,
                                &analyzers,
                                sec,
                                CancellationToken::new(),
                            )
                            .expect("exhaustive search");

                        assert_eq!(
                            pruned.total_hits, exhaustive.total_hits,
                            "{ctx}: total_hits"
                        );
                        assert_eq!(pruned.hits.len(), exhaustive.hits.len(), "{ctx}: hit count");
                        for (pos, (p, e)) in pruned.hits.iter().zip(&exhaustive.hits).enumerate() {
                            assert_eq!(p.id, e.id, "{ctx}: hit[{pos}] id");
                            assert_eq!(p.source, e.source, "{ctx}: hit[{pos}] source");
                            assert_sort_value_bits_eq(
                                &p.sort[0],
                                &e.sort[0],
                                &format!("{ctx}: hit[{pos}]"),
                            );
                        }
                    }
                }
            }
        }
    }
}

fn term_and_range_filter(lower: i64, upper: i64) -> Query {
    Query::Bool(BoolQuery {
        must: Vec::new(),
        filter: vec![
            Query::Term(TermQuery {
                doc_freq: None,
                field: "region".to_owned(),
                value: TermValue::String("tr-istanbul".to_owned()),
                boost: 1.0,
            }),
            Query::Range(RangeQuery {
                relation: quorix_query::RangeRelation::Intersects,
                field: "rank_i64".to_owned(),
                lower: RangeBound::Included(RangeValue::Int(lower)),
                upper: RangeBound::Included(RangeValue::Int(upper)),
                boost: 1.0,
            }),
        ],
        should: Vec::new(),
        must_not: Vec::new(),
        minimum_should_match: None,
        boost: 1.0,
    })
}

#[test]
fn bkd_walk_matches_exhaustive_for_filtered_shapes() {
    let coord = make_coordinator(4);
    let deleted: Vec<u32> = (0..DOCS_PER_SEG).filter(|d| d % 11 == 0).collect();
    let dls_hidden: Vec<u32> = (0..DOCS_PER_SEG).filter(|d| d % 7 == 0).collect();
    let single = [build_numeric_segment(
        1,
        DOCS_PER_SEG,
        &deleted,
        &dls_hidden,
    )];
    let multi = [
        build_numeric_segment(10, DOCS_PER_SEG, &deleted, &[]),
        build_numeric_segment(20, DOCS_PER_SEG, &[], &[]),
    ];
    let unrestricted = SecurityContext::unrestricted();
    let dls_sec = SecurityContext::unrestricted().with_dls(DlsFilter::Predicate {
        expr_hash: 99,
        raw_query_json: r#"{"term":{"region":"tr-istanbul"}}"#.into(),
        has_user_substitution: false,
    });
    // Wide range, narrow range (few matches, the walk gives up or ends with a short heap), and a
    // range that matches nothing.
    for (lo, hi, name) in [
        (-500, 500, "wide"),
        (-1_000, -980, "narrow"),
        (5_000, 6_000, "none"),
    ] {
        let query = term_and_range_filter(lo, hi);
        run_parity_matrix(
            &coord,
            &single,
            &unrestricted,
            &query,
            &format!("walk_single_{name}"),
        );
        run_parity_matrix(
            &coord,
            &single,
            &dls_sec,
            &query,
            &format!("walk_dls_{name}"),
        );
        run_parity_matrix(
            &coord,
            &multi,
            &unrestricted,
            &query,
            &format!("walk_multi_{name}"),
        );
    }
}

/// One segment of `doc_count` documents that all hold `value` in the `long` column `rank_i64`
/// (BKD tree plus doc values), with no postings.
fn build_constant_value_segment(seed: u64, doc_count: u32, value: i64) -> Arc<dyn SegmentReader> {
    let ulid = ulid_from_seed(seed);
    let mut qseg = QsegWriter::new(ulid, doc_count).expect("QsegWriter::new");
    qseg.add_field_infos(&FieldInfosProto {
        schema_version: 1,
        fields: vec![FieldInfoEntry {
            field_id: 4,
            name: "rank_i64".to_owned(),
            field_type: "long".to_owned(),
            multi_valued: false,
            indexed: false,
            doc_values: true,
            stored: false,
            norms: false,
            has_positions: false,
            has_offsets: false,
            analyzer: None,
            similarity: None,
        }],
    })
    .expect("field infos");

    let column = vec![Some(value); doc_count as usize];
    let mut dv = DocValuesSectionWriter::new(doc_count).expect("dv writer");
    dv.add_i64_column(FieldId::new(4), &column).expect("column");
    dv.write_to_qseg(&mut qseg).expect("write doc values");

    let points: Vec<(u32, i64)> = (0..doc_count).map(|d| (d, value)).collect();
    let mut bkd = BkdSectionWriter::with_max_points_in_leaf(64).expect("bkd writer");
    bkd.add_i64_field(FieldId::new(4), &points).expect("bkd");
    qseg.add_section(SectionKind::BkdPoints, bkd.finish().expect("bkd finish"))
        .expect("add bkd");

    let mut sf = StoredFieldsWriter::with_defaults();
    for d in 0..doc_count {
        let src = format!(r#"{{"seg":{seed},"doc":{d}}}"#);
        sf.append_raw_utf8(src.as_bytes()).expect("append source");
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
    Arc::new(QsegSegmentReader::from_qseg(reader, None, None).expect("from_qseg"))
}

/// Every document holds the same sort value, so the value-ordered BKD walk reads points in leaf
/// order and the tie order is the document order. Above the walk's point budget (8192) it gives
/// up and the window path runs; both must return the 10 lowest document ids.
#[test]
fn constant_sort_value_returns_lowest_doc_ids_with_and_without_walk_giving_up() {
    let coord = make_coordinator(2);
    let analyzers = AnalyzerRegistry::with_builtins();
    let sec = SecurityContext::unrestricted();
    // 4_000 documents stay inside the walk budget; 9_000 exceed it.
    for doc_count in [4_000_u32, 9_000] {
        let seed = u64::from(doc_count);
        let segments = [build_constant_value_segment(seed, doc_count, 7)];
        for order in [SortOrder::Asc, SortOrder::Desc] {
            let mut req = SearchRequest::new("idx", Query::MatchAll(MatchAllQuery { boost: 1.0 }));
            req.size = 10;
            req.track_total_hits = TrackTotalHits::Accurate;
            req.sort = vec![SortSpec::field("rank_i64").with_order(order)];
            let res = coord
                .search(&segments, &req, &analyzers, &sec, CancellationToken::new())
                .expect("search");
            let ids: Vec<&str> = res.hits.iter().map(|hit| hit.id.as_str()).collect();
            let expected: Vec<String> = (0..10).map(|d| format!("s{seed}-d{d}")).collect();
            assert_eq!(ids, expected, "docs={doc_count} order={order:?}");
            assert_eq!(
                res.total_hits.value,
                u64::from(doc_count),
                "docs={doc_count} order={order:?}: total"
            );
        }
    }
}

#[test]
fn pruned_matches_exhaustive_single_segment_with_deletions_and_dls() {
    let coord = make_coordinator(2);
    let deleted: Vec<u32> = (0..DOCS_PER_SEG).filter(|d| d % 11 == 0).collect();
    let dls_hidden: Vec<u32> = (0..DOCS_PER_SEG).filter(|d| d % 7 == 0).collect();
    let seg = build_numeric_segment(1, DOCS_PER_SEG, &deleted, &dls_hidden);
    let segments = [seg];

    let match_all = Query::MatchAll(MatchAllQuery { boost: 1.0 });
    let term_filter = Query::Term(TermQuery {
        doc_freq: None,
        field: "region".to_owned(),
        value: TermValue::String("tr-istanbul".to_owned()),
        boost: 1.0,
    });

    let unrestricted = SecurityContext::unrestricted();
    run_parity_matrix(&coord, &segments, &unrestricted, &match_all, "single_all");
    run_parity_matrix(
        &coord,
        &segments,
        &unrestricted,
        &term_filter,
        "single_term",
    );

    let dls_sec = SecurityContext::unrestricted().with_dls(DlsFilter::Predicate {
        expr_hash: 99,
        raw_query_json: r#"{"term":{"region":"tr-istanbul"}}"#.into(),
        has_user_substitution: false,
    });
    run_parity_matrix(&coord, &segments, &dls_sec, &match_all, "single_dls_all");
    run_parity_matrix(&coord, &segments, &dls_sec, &term_filter, "single_dls_term");
}

#[test]
fn pruned_matches_exhaustive_multi_segment_with_ties() {
    let coord = make_coordinator(4);
    let deleted0: Vec<u32> = (0..DOCS_PER_SEG).filter(|d| d % 13 == 0).collect();
    let deleted1: Vec<u32> = (0..DOCS_PER_SEG).filter(|d| d % 17 == 0).collect();
    let seg0 = build_numeric_segment(10, DOCS_PER_SEG, &deleted0, &[]);
    let seg1 = build_numeric_segment(20, DOCS_PER_SEG, &deleted1, &[]);
    let segments = [seg0, seg1];

    let term_filter = Query::Term(TermQuery {
        doc_freq: None,
        field: "region".to_owned(),
        value: TermValue::String("tr-istanbul".to_owned()),
        boost: 1.0,
    });
    let sec = SecurityContext::unrestricted();
    run_parity_matrix(&coord, &segments, &sec, &term_filter, "multi_term");
}

#[test]
fn fetch_works_inside_current_thread_tokio_runtime() {
    let rt = tokio::runtime::Builder::new_current_thread()
        .build()
        .expect("tokio runtime");
    let _guard = rt.enter();

    let coord = make_coordinator(2);
    let seg = build_numeric_segment(7, 1_200, &[], &[]);
    let segments = [seg];
    let analyzers = AnalyzerRegistry::with_builtins();
    let mut req = SearchRequest::new("idx", Query::MatchAll(MatchAllQuery { boost: 1.0 }));
    req.size = 20;
    req.sort = vec![SortSpec::field("price_raw").with_order(SortOrder::Desc)];
    let res = coord
        .search(
            &segments,
            &req,
            &analyzers,
            &SecurityContext::unrestricted(),
            CancellationToken::new(),
        )
        .expect("search inside tokio runtime");
    assert_eq!(res.hits.len(), 20);
    for hit in &res.hits {
        assert!(hit.source.is_some());
    }
}

#[test]
fn window_bounds_tie_break_and_missing_semantics() {
    let bounds = NumericWindowBounds::new(10, 100, false);
    // Desc: strictly worse / better / tied at base_doc.
    assert!(bounds.can_beat_bottom(true, false, 99, 0, 1024, 0, 500));
    assert!(!bounds.can_beat_bottom(true, false, 101, 0, 1024, 0, 500));
    assert!(bounds.can_beat_bottom(true, false, 100, 0, 1024, 0, 1025));
    assert!(!bounds.can_beat_bottom(true, false, 100, 0, 1024, 0, 1024));
    assert!(!bounds.can_beat_bottom(true, false, 100, 0, 1024, 0, 500));
    assert!(bounds.can_beat_bottom(true, false, 100, 0, 2048, 1, 0));
    assert!(!bounds.can_beat_bottom(true, false, 100, 1, 0, 0, 5000));

    // Asc: strictly worse / better / tied at base_doc.
    assert!(bounds.can_beat_bottom(false, false, 11, 0, 1024, 0, 500));
    assert!(!bounds.can_beat_bottom(false, false, 9, 0, 1024, 0, 500));
    assert!(bounds.can_beat_bottom(false, false, 10, 0, 1024, 0, 1025));
    assert!(!bounds.can_beat_bottom(false, false, 10, 0, 1024, 0, 1024));

    // Missing semantics.
    let with_missing = NumericWindowBounds::new(10, 50, true);
    assert!(with_missing.can_beat_bottom(true, true, 1000, 0, 4096, 0, 0));
    assert!(!with_missing.can_beat_bottom(true, false, 1000, 0, 4096, 0, 0));

    let all_missing = NumericWindowBounds::ALL_MISSING;
    assert!(all_missing.can_beat_bottom(true, true, 1000, 0, 0, 0, 0));
    assert!(!all_missing.can_beat_bottom(true, false, 0, 0, 0, 0, 0));
}

/// Multi-key sorts take the generic extractor. Its lead-key window bound must return exactly what
/// the same request returns with the bound disabled (`track_scores` forces score computation,
/// which turns the bound off), including lead-key ties broken by the second key.
#[test]
fn generic_lead_key_bound_matches_unbounded_generic_path() {
    let coord = make_coordinator(2);
    let analyzers = AnalyzerRegistry::with_builtins();
    let deleted0: Vec<u32> = (0..DOCS_PER_SEG).filter(|d| d % 13 == 0).collect();
    let seg0 = build_numeric_segment(30, DOCS_PER_SEG, &deleted0, &[]);
    let seg1 = build_numeric_segment(40, DOCS_PER_SEG, &[], &[]);
    let segments = [seg0, seg1];
    let sec = SecurityContext::unrestricted();
    let query = Query::MatchAll(MatchAllQuery { boost: 1.0 });

    for field in ["rank_i64", "count_u64", "ts_date"] {
        for order in [SortOrder::Desc, SortOrder::Asc] {
            for missing in [SortMissing::Last, SortMissing::First] {
                for size in [1_usize, 20, 100] {
                    let ctx =
                        format!("field={field} order={order:?} missing={missing:?} size={size}");
                    let mut bounded = SearchRequest::new("idx", query.clone());
                    bounded.size = size;
                    bounded.track_total_hits = TrackTotalHits::Accurate;
                    bounded.sort = vec![
                        SortSpec::field(field)
                            .with_order(order)
                            .with_missing(missing.clone()),
                        SortSpec::doc_asc(),
                    ];
                    let mut unbounded = bounded.clone();
                    unbounded.track_scores = true;

                    let a = coord
                        .search(
                            &segments,
                            &bounded,
                            &analyzers,
                            &sec,
                            CancellationToken::new(),
                        )
                        .expect("bounded search");
                    let b = coord
                        .search(
                            &segments,
                            &unbounded,
                            &analyzers,
                            &sec,
                            CancellationToken::new(),
                        )
                        .expect("unbounded search");
                    assert_eq!(a.total_hits, b.total_hits, "{ctx}: total_hits");
                    assert_eq!(a.hits.len(), b.hits.len(), "{ctx}: hit count");
                    for (pos, (x, y)) in a.hits.iter().zip(&b.hits).enumerate() {
                        assert_eq!(x.id, y.id, "{ctx}: hit[{pos}] id");
                        assert_sort_value_bits_eq(
                            &x.sort[0],
                            &y.sort[0],
                            &format!("{ctx}: hit[{pos}]"),
                        );
                    }
                }
            }
        }
    }
}

/// P2-F9 / Gap G5: multi-page `search_after` pagination across unmapped sort fields with
/// `unmapped_type`, `missing: _first/_last`, and tie-breakers must terminate and match a single
/// exhaustive query.
#[test]
fn p2_f9_search_after_pagination_parity_with_unmapped_and_missing() {
    let coord = make_coordinator(2);
    let analyzers = AnalyzerRegistry::with_builtins();
    let deleted0: Vec<u32> = (0..120).filter(|d| d % 13 == 0).collect();
    let seg0 = build_numeric_segment(81, 120, &deleted0, &[]);
    let seg1 = build_numeric_segment(82, 80, &[], &[3, 7, 11]);
    let segments = [seg0, seg1];
    let sec = SecurityContext::unrestricted();
    let query = Query::MatchAll(MatchAllQuery { boost: 1.0 });

    let unmapped_types = [
        "long",
        "integer",
        "double",
        "float",
        "half_float",
        "scaled_float",
        "unsigned_long",
        "date",
        "date_nanos",
        "boolean",
    ];
    for utype in unmapped_types {
        for order in [SortOrder::Asc, SortOrder::Desc] {
            for missing in [SortMissing::Last, SortMissing::First] {
                let mut spec = SortSpec::field("never_mapped_field")
                    .with_order(order)
                    .with_missing(missing.clone());
                spec.unmapped_type = Some(utype.to_owned());

                let mut full_req = SearchRequest::new("idx", query.clone());
                full_req.size = 500;
                full_req.track_total_hits = TrackTotalHits::Accurate;
                full_req.sort = vec![spec.clone(), SortSpec::doc_asc()];
                let full = coord
                    .search(
                        &segments,
                        &full_req,
                        &analyzers,
                        &sec,
                        CancellationToken::new(),
                    )
                    .expect("full search");
                let expected_ids: Vec<String> = full.hits.iter().map(|h| h.id.clone()).collect();
                assert!(!expected_ids.is_empty());

                let mut collected = Vec::new();
                let mut cursor: Option<Vec<SortValue>> = None;
                let max_pages = expected_ids.len() / 25 + 3;
                for page in 0..max_pages {
                    let mut page_req = full_req.clone();
                    page_req.size = 25;
                    page_req.search_after = cursor.clone();
                    let resp = coord
                        .search(
                            &segments,
                            &page_req,
                            &analyzers,
                            &sec,
                            CancellationToken::new(),
                        )
                        .expect("page search");
                    if resp.hits.is_empty() {
                        break;
                    }
                    cursor = resp.hits.last().map(|h| h.sort.clone());
                    collected.extend(resp.hits.into_iter().map(|h| h.id));
                    assert!(
                        page + 1 < max_pages,
                        "unmapped_type={utype} order={order:?} missing={missing:?}: pagination did not terminate"
                    );
                }
                assert_eq!(
                    collected, expected_ids,
                    "unmapped_type={utype} order={order:?} missing={missing:?}: pagination mismatch"
                );
            }
        }
    }
}
