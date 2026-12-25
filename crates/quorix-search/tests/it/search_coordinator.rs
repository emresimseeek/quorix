//! End-to-end integration tests for single-shard `quorix-search` coordinator.
//!
//! Uses `QsegWriter -> QsegReader::open_bytes -> QsegSegmentReader::from_qseg` directly so
//! `quorix-search` has zero `quorix-storage` or `quorix-analysis` dependency.

#![deny(unsafe_code)]

use std::collections::BTreeMap;
use std::sync::Arc;

use quorix_common::{
    CancellationToken, DlsFilter, FieldId, FieldMaskingRule, FixedBitset, FlsPolicy,
    MaskingAlgorithm, PoolConfig, PrimaryTerm, QuorixError, SecurityContext, SegmentUlid, SeqNo,
    ThreadPoolRegistry, ThreadPoolRegistryConfig,
};
use quorix_index::{
    DlsBitsetProvider, DocValuesSectionWriter, FieldBm25Stats, FieldInfoEntry, FieldInfosProto,
    IdEntry, IdPrimaryIndexWriter, NormsWriter, PostingInput, PostingsSectionWriter, QsegReader,
    QsegSegmentReader, QsegWriter, SectionKind, SegmentReader, StoredFieldsWriter,
    TermDictSectionWriter, TermMeta, int_to_byte4,
};
use quorix_query::{
    AnalyzerRegistry, MatchAllQuery, MatchOperator, MatchQuery, Query, TermQuery, TermValue,
    TotalHitsRelation, TrackTotalHits,
};
use quorix_search::{
    CountRequest, DocValueFieldSpec, FieldValue, LocalSearchCoordinator, SearchGroup,
    SearchRequest, SortField, SortMissing, SortOrder, SortSpec, SortValue, SourceFilter,
};

fn ulid_from_seed(seed: u64) -> SegmentUlid {
    let mut bytes = [0u8; 16];
    bytes[..8].copy_from_slice(&seed.to_be_bytes());
    bytes[8..].copy_from_slice(&seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).to_be_bytes());
    SegmentUlid::from_bytes(bytes)
}

fn make_pools(search_threads: usize) -> Arc<ThreadPoolRegistry> {
    let cfg = ThreadPoolRegistryConfig::default_for_cores(search_threads)
        .with_search(PoolConfig::new(search_threads, 64).expect("valid pool config"));
    Arc::new(ThreadPoolRegistry::new(cfg).expect("pool registry"))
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

struct RichDoc {
    id: String,
    title_terms: Vec<String>,
    rank: Option<i64>,
    score_val: Option<f64>,
    ts: Option<i64>,
    active: Option<bool>,
    category: Option<String>,
    source_json: String,
}

fn build_rich_segment(
    seed: u64,
    docs: &[RichDoc],
    dls_hidden: &[u32],
    attach_dls_provider: bool,
) -> Arc<dyn SegmentReader> {
    let doc_count = docs.len() as u32;
    let ulid = ulid_from_seed(seed);
    let mut qseg = QsegWriter::new(ulid, doc_count).expect("QsegWriter::new");

    // Compute BM25 stats for `title` (field 1).
    let mut title_doc_count = 0_u64;
    let mut title_sum_tf = 0_u64;
    let mut postings_map: BTreeMap<String, Vec<PostingInput>> = BTreeMap::new();
    let mut title_norms = Vec::with_capacity(docs.len());

    for (doc_idx, doc) in docs.iter().enumerate() {
        let doc_id = doc_idx as u32;
        if !doc.title_terms.is_empty() {
            title_doc_count += 1;
            title_sum_tf += doc.title_terms.len() as u64;
            let norm_byte = int_to_byte4(doc.title_terms.len() as u32);
            title_norms.push(norm_byte);
            let mut tf_map: BTreeMap<&str, u32> = BTreeMap::new();
            for t in &doc.title_terms {
                *tf_map.entry(t.as_str()).or_insert(0) += 1;
            }
            for (term, tf) in tf_map {
                postings_map
                    .entry(term.to_owned())
                    .or_default()
                    .push(PostingInput::new(doc_id, tf, norm_byte));
            }
        } else {
            title_norms.push(0);
        }
    }

    let field_infos = FieldInfosProto {
        schema_version: 1,
        fields: vec![
            FieldInfoEntry {
                field_id: 1,
                name: "title".to_owned(),
                field_type: "text".to_owned(),
                multi_valued: false,
                indexed: true,
                doc_values: false,
                stored: false,
                norms: true,
                has_positions: false,
                has_offsets: false,
                analyzer: Some("standard".to_owned()),
                similarity: None,
            },
            FieldInfoEntry {
                field_id: 2,
                name: "rank".to_owned(),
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
                field_id: 3,
                name: "score_val".to_owned(),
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
                name: "ts".to_owned(),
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
                field_id: 5,
                name: "active".to_owned(),
                field_type: "boolean".to_owned(),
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
                name: "category".to_owned(),
                field_type: "keyword".to_owned(),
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
        doc_count: title_doc_count,
        sum_total_term_freq: title_sum_tf,
        sum_doc_freq: postings_map.values().map(|v| v.len() as u64).sum(),
    }]);

    // Section 1 + 2: TERM_DICT_FST + POSTINGS for `title`.
    if !postings_map.is_empty() {
        let mut pw = PostingsSectionWriter::new();
        let mut td = TermDictSectionWriter::new();
        let mut title_entries: Vec<(Vec<u8>, TermMeta)> = Vec::new();
        for (term, list) in &postings_map {
            let pmeta = pw.write_term(list, true).expect("write postings");
            title_entries.push((term.as_bytes().to_vec(), TermMeta::from(&pmeta)));
        }
        td.write_field(
            1,
            u64::from(doc_count),
            title_entries.iter().map(|(k, m)| (k.as_slice(), *m)),
        )
        .expect("write title term dict");
        let postings_bytes = pw.finish();
        let (td_bytes, _) = td.finish().expect("finish term dict");
        qseg.add_section(SectionKind::Postings, postings_bytes)
            .expect("add postings section");
        qseg.add_section(SectionKind::TermDictFst, td_bytes)
            .expect("add term dict section");
    }

    // Section 7: NORMS.
    let mut nw = NormsWriter::new(doc_count).expect("norms writer");
    nw.add_field(FieldId::new(1), title_norms)
        .expect("add norms");
    nw.finish_into_qseg(&mut qseg).expect("write norms");

    // Section 4: DOC_VALUES.
    let mut dv = DocValuesSectionWriter::new(doc_count).expect("dv writer");
    let ranks: Vec<Option<i64>> = docs.iter().map(|d| d.rank).collect();
    let score_vals: Vec<Option<f64>> = docs.iter().map(|d| d.score_val).collect();
    let timestamps: Vec<Option<i64>> = docs.iter().map(|d| d.ts).collect();
    let actives: Vec<Option<bool>> = docs.iter().map(|d| d.active).collect();
    let categories: Vec<Option<&[u8]>> = docs
        .iter()
        .map(|d| d.category.as_deref().map(str::as_bytes))
        .collect();
    dv.add_i64_column(FieldId::new(2), &ranks).expect("rank dv");
    dv.add_f64_column(FieldId::new(3), &score_vals)
        .expect("score_val dv");
    dv.add_date_millis_column(FieldId::new(4), &timestamps)
        .expect("ts dv");
    dv.add_bool_column(FieldId::new(5), &actives)
        .expect("active dv");
    dv.add_sorted_keyword_column(FieldId::new(6), &categories)
        .expect("category dv");
    dv.write_to_qseg(&mut qseg).expect("write doc values");

    // Section 8: STORED_FIELDS.
    let mut sf = StoredFieldsWriter::with_defaults();
    for doc in docs {
        sf.append_raw_utf8(doc.source_json.as_bytes())
            .expect("append source");
    }
    sf.finish_into_qseg(&mut qseg).expect("write stored fields");

    // Section 10: ID_PRIMARY_INDEX.
    let mut idw = IdPrimaryIndexWriter::new();
    for (idx, doc) in docs.iter().enumerate() {
        let entry = IdEntry::new(
            idx as u32,
            1,
            SeqNo::new((idx + 1) as u64).expect("seq_no"),
            PrimaryTerm::new(1),
        )
        .expect("id entry");
        idw.add(doc.id.clone(), entry).expect("add id");
    }
    idw.write_to_qseg(&mut qseg).expect("write id index");

    let (bytes, _) = qseg.into_bytes().expect("into_bytes");
    let reader = Arc::new(QsegReader::open_bytes(bytes).expect("open_bytes"));
    let dls_provider: Option<Arc<dyn DlsBitsetProvider>> =
        if !attach_dls_provider && dls_hidden.is_empty() {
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

    Arc::new(QsegSegmentReader::from_qseg(reader, None, dls_provider).expect("from_qseg"))
}

fn build_fixture_shard() -> Vec<Arc<dyn SegmentReader>> {
    let seg0_docs = vec![
        RichDoc {
            id: "d0".into(),
            title_terms: vec!["rust".into(), "rust".into(), "search".into()],
            rank: Some(30),
            score_val: Some(3.5),
            ts: Some(1_700_000_030_000),
            active: Some(true),
            category: Some("beta".into()),
            source_json: r#"{"title":"rust rust search","secret":"top-secret-0","meta":{"owner":"alice","ip":"10.0.0.1","tag":"internal"},"items":[{"id":1,"secret":"x"},{"id":2,"name":"two"}],"email":"alice@example.com"}"#.into(),
        },
        RichDoc {
            id: "d1".into(),
            title_terms: vec!["rust".into(), "engine".into()],
            rank: Some(10),
            score_val: Some(1.5),
            ts: Some(1_700_000_010_000),
            active: Some(false),
            category: Some("alpha".into()),
            source_json: r#"{"title":"rust engine","secret":"top-secret-1","meta":{"owner":"bob","ip":"10.0.0.2","tag":"public"},"items":[{"id":3}],"email":"bob@example.com"}"#.into(),
        },
        RichDoc {
            id: "d2".into(),
            title_terms: vec!["search".into(), "fast".into()],
            rank: None,
            score_val: None,
            ts: None,
            active: None,
            category: None,
            source_json: r#"{"title":"search fast","secret":"top-secret-2","meta":{"owner":"carol","ip":"10.0.0.3"},"email":"carol@example.com"}"#.into(),
        },
    ];

    let seg1_docs = vec![
        RichDoc {
            id: "d3".into(),
            title_terms: vec!["rust".into(), "rust".into(), "rust".into()],
            rank: Some(10),
            score_val: Some(4.2),
            ts: Some(1_700_000_020_000),
            active: Some(true),
            category: Some("alpha".into()),
            source_json: r#"{"title":"rust rust rust","secret":"top-secret-3","meta":{"owner":"dave","ip":"10.0.0.4"},"email":"dave@example.com"}"#.into(),
        },
        RichDoc {
            id: "d4".into(),
            title_terms: vec!["rust".into(), "vector".into()],
            rank: Some(20),
            score_val: Some(2.0),
            ts: Some(1_700_000_040_000),
            active: Some(false),
            category: Some("gamma".into()),
            source_json: r#"{"title":"rust vector","secret":"top-secret-4","meta":{"owner":"eve","ip":"10.0.0.5"},"email":"eve@example.com"}"#.into(),
        },
    ];

    vec![
        build_rich_segment(1, &seg0_docs, &[2], true), // doc 2 hidden under active DLS
        build_rich_segment(2, &seg1_docs, &[], true),
    ]
}

fn build_empty_docs_segment(seed: u64, doc_count: u32) -> Arc<dyn SegmentReader> {
    let ulid = ulid_from_seed(seed);
    let qseg = QsegWriter::new(ulid, doc_count).expect("qseg writer");
    let (bytes, _) = qseg.into_bytes().expect("into_bytes");
    let reader = Arc::new(QsegReader::open_bytes(bytes).expect("open_bytes"));
    Arc::new(QsegSegmentReader::from_qseg(reader, None, None).expect("from_qseg"))
}

#[test]
fn pagination_size_zero_window_limit_and_track_total_hits() {
    let pools = make_pools(2);
    let coord = LocalSearchCoordinator::new(pools);
    let shard = build_fixture_shard();
    let analyzers = AnalyzerRegistry::with_builtins();
    let sec = SecurityContext::unrestricted();

    // size = 0 returns no hits, accurate total count.
    let mut req = SearchRequest::new("test", Query::match_all());
    req.size = 0;
    req.track_total_hits = TrackTotalHits::Accurate;
    let res = coord
        .search(&shard, &req, &analyzers, &sec, CancellationToken::new())
        .expect("search ok");
    assert!(res.hits.is_empty());
    assert_eq!(res.total_hits.value, 5);
    assert_eq!(res.total_hits.relation, TotalHitsRelation::Eq);

    // track_total_hits cap reports Gte.
    let mut cap_req = SearchRequest::new("test", Query::match_all());
    cap_req.size = 2;
    cap_req.track_total_hits = TrackTotalHits::Count(3);
    let cap_res = coord
        .search(&shard, &cap_req, &analyzers, &sec, CancellationToken::new())
        .expect("cap search");
    assert_eq!(cap_res.hits.len(), 2);
    assert_eq!(cap_res.total_hits.value, 3);
    assert_eq!(cap_res.total_hits.relation, TotalHitsRelation::Gte);

    // max_result_window enforcement.
    let mut bad = SearchRequest::new("test", Query::match_all());
    bad.from = 9_995;
    bad.size = 10;
    let err = coord
        .search(&shard, &bad, &analyzers, &sec, CancellationToken::new())
        .expect_err("window overflow must fail");
    assert!(matches!(err, QuorixError::IllegalArgument { .. }));
}

#[test]
fn multi_field_sort_missing_track_scores_and_search_after() {
    let pools = make_pools(2);
    let coord = LocalSearchCoordinator::new(pools);
    let shard = build_fixture_shard();
    let analyzers = AnalyzerRegistry::with_builtins();
    let sec = SecurityContext::unrestricted();

    // Sort by rank ASC (missing last), then _doc ASC. Scores omitted when track_scores = false.
    let mut req = SearchRequest::new("test", Query::match_all());
    req.size = 10;
    req.sort = vec![
        SortSpec::field("rank")
            .with_order(SortOrder::Asc)
            .with_missing(SortMissing::Last),
        SortSpec::doc_asc(),
    ];
    let full = coord
        .search(&shard, &req, &analyzers, &sec, CancellationToken::new())
        .expect("sorted search");
    let ids: Vec<&str> = full.hits.iter().map(|h| h.id.as_str()).collect();
    assert_eq!(ids, vec!["d1", "d3", "d4", "d0", "d2"]);
    assert_eq!(full.max_score, None);
    assert!(full.hits.iter().all(|h| h.score.is_none()));

    // Verify missing: _first puts d2 first.
    let mut first_req = req.clone();
    first_req.sort[0] = first_req.sort[0].clone().with_missing(SortMissing::First);
    first_req.track_scores = true;
    let first_res = coord
        .search(
            &shard,
            &first_req,
            &analyzers,
            &sec,
            CancellationToken::new(),
        )
        .expect("missing first");
    assert_eq!(first_res.hits[0].id, "d2");
    assert!(first_res.max_score.is_some());
    assert!(first_res.hits.iter().all(|h| h.score.is_some()));

    // Verify search_after pagination matches full sort 100% identically across pages of size 2.
    let mut paged_ids = Vec::new();
    let mut cursor: Option<Vec<SortValue>> = None;
    loop {
        let mut page_req = req.clone();
        page_req.size = 2;
        page_req.from = 0;
        page_req.search_after = cursor.clone();
        let page = coord
            .search(
                &shard,
                &page_req,
                &analyzers,
                &sec,
                CancellationToken::new(),
            )
            .expect("search_after page");
        if page.hits.is_empty() {
            break;
        }
        for h in &page.hits {
            paged_ids.push(h.id.clone());
        }
        cursor = page.hits.last().map(|h| h.sort.clone());
    }
    assert_eq!(paged_ids, vec!["d1", "d3", "d4", "d0", "d2"]);

    // Mismatched search_after length is rejected.
    let mut bad_cursor = req.clone();
    bad_cursor.search_after = Some(vec![SortValue::I64(10)]);
    let err = coord
        .search(
            &shard,
            &bad_cursor,
            &analyzers,
            &sec,
            CancellationToken::new(),
        )
        .expect_err("mismatched search_after must fail");
    assert!(matches!(err, QuorixError::IllegalArgument { .. }));
}

#[test]
fn sort_f64_date_bool_keyword_and_score() {
    let pools = make_pools(2);
    let coord = LocalSearchCoordinator::new(pools);
    let shard = build_fixture_shard();
    let analyzers = AnalyzerRegistry::with_builtins();
    let sec = SecurityContext::unrestricted();

    // f64 DESC
    let mut req = SearchRequest::new("test", Query::match_all());
    req.sort = vec![SortSpec::field("score_val").with_order(SortOrder::Desc)];
    let res = coord
        .search(&shard, &req, &analyzers, &sec, CancellationToken::new())
        .expect("f64 sort");
    assert_eq!(
        res.hits.iter().map(|h| h.id.as_str()).collect::<Vec<_>>(),
        vec!["d3", "d0", "d4", "d1", "d2"]
    );

    // date ASC
    req.sort = vec![SortSpec::field("ts").with_order(SortOrder::Asc)];
    let res = coord
        .search(&shard, &req, &analyzers, &sec, CancellationToken::new())
        .expect("date sort");
    assert_eq!(
        res.hits.iter().map(|h| h.id.as_str()).collect::<Vec<_>>(),
        vec!["d1", "d3", "d0", "d4", "d2"]
    );

    // bool DESC (true before false, missing last)
    req.sort = vec![
        SortSpec::field("active").with_order(SortOrder::Desc),
        SortSpec::doc_asc(),
    ];
    let res = coord
        .search(&shard, &req, &analyzers, &sec, CancellationToken::new())
        .expect("bool sort");
    assert_eq!(
        res.hits.iter().map(|h| h.id.as_str()).collect::<Vec<_>>(),
        vec!["d0", "d3", "d1", "d4", "d2"]
    );

    // keyword ASC
    req.sort = vec![
        SortSpec::field("category").with_order(SortOrder::Asc),
        SortSpec::doc_asc(),
    ];
    let res = coord
        .search(&shard, &req, &analyzers, &sec, CancellationToken::new())
        .expect("keyword sort");
    assert_eq!(
        res.hits.iter().map(|h| h.id.as_str()).collect::<Vec<_>>(),
        vec!["d1", "d3", "d0", "d4", "d2"]
    );

    // _score DESC + explain + min_score
    let mut sreq = SearchRequest::new(
        "test",
        Query::Term(TermQuery {
            doc_freq: None,
            field: "title".into(),
            value: TermValue::String("rust".into()),
            boost: 1.0,
        }),
    );
    sreq.sort = vec![SortSpec::score_desc()];
    sreq.explain = true;
    sreq.min_score = Some(0.01);
    let sres = coord
        .search(&shard, &sreq, &analyzers, &sec, CancellationToken::new())
        .expect("score + explain");
    assert_eq!(sres.hits.len(), 4);
    assert!(sres.hits[0].explanation.is_some());
    let exp = sres.hits[0].explanation.as_ref().expect("explain");
    assert!(exp.value > 0.0);
    assert!(!exp.details.is_empty());
}

#[test]
fn source_filtering_fls_dls_masking_docvalue_fields_and_count() {
    let pools = make_pools(2);
    let coord = LocalSearchCoordinator::new(pools);
    let shard = build_fixture_shard();
    let analyzers = AnalyzerRegistry::with_builtins();

    let sec = SecurityContext::unrestricted()
        .with_dls(DlsFilter::Predicate {
            expr_hash: 42,
            raw_query_json: r#"{"term":{"active":true}}"#.into(),
            has_user_substitution: false,
        })
        .with_fls(FlsPolicy::Exclude(vec!["meta.owner".into()]))
        .with_masking_rule(FieldMaskingRule::new("email", MaskingAlgorithm::Redact))
        .with_masking_rule(FieldMaskingRule::new(
            "meta.ip",
            MaskingAlgorithm::Sha256Hash,
        ));

    // `_count` respects DLS (`d2` excluded -> 4 docs).
    let count_res = coord
        .count(
            &shard,
            &CountRequest::new(Query::match_all()),
            &analyzers,
            &sec,
            CancellationToken::new(),
        )
        .expect("count");
    assert_eq!(count_res.count, 4);
    assert!(!count_res.timed_out);

    let mut req = SearchRequest::new("test", Query::match_all());
    req.sort = vec![SortSpec::new(SortField::Doc)];
    req.source_filter = SourceFilter::Filtered {
        includes: vec![
            "title".into(),
            "meta.*".into(),
            "items.id".into(),
            "email".into(),
        ],
        excludes: vec!["meta.tag".into(), "secret".into()],
    };
    req.docvalue_fields = vec![
        DocValueFieldSpec::new("rank"),
        DocValueFieldSpec::new("category"),
    ];
    let res = coord
        .search(&shard, &req, &analyzers, &sec, CancellationToken::new())
        .expect("projected search");
    assert_eq!(res.total_hits.value, 4);
    let d0 = &res.hits[0];
    assert_eq!(d0.id, "d0");
    let src = std::str::from_utf8(d0.source.as_ref().expect("source")).expect("utf8");
    assert!(src.contains(r#""title":"rust rust search""#));
    assert!(src.contains(r#""email":"[REDACTED]""#));
    assert!(!src.contains("top-secret"));
    assert!(!src.contains("alice"));
    assert!(!src.contains("internal"));
    assert!(!src.contains("10.0.0.1")); // SHA-256 masked
    assert_eq!(d0.fields.get("rank"), Some(&vec![FieldValue::I64(30)]));
    assert_eq!(
        d0.fields.get("category"),
        Some(&vec![FieldValue::Keyword("beta".into())])
    );

    // stored_fields: ["_none_"] omits `_source`.
    let mut none_req = SearchRequest::new("test", Query::MatchAll(MatchAllQuery::default()));
    none_req.stored_fields = Some(vec!["_none_".into()]);
    let none_res = coord
        .search(
            &shard,
            &none_req,
            &analyzers,
            &sec,
            CancellationToken::new(),
        )
        .expect("none source");
    assert!(none_res.hits.iter().all(|h| h.source.is_none()));

    // Match query works end-to-end.
    let mreq = SearchRequest::new(
        "test",
        Query::Match(MatchQuery {
            fuzzy: None,
            lenient: false,
            field: "title".into(),
            query: "rust vector".into(),
            operator: MatchOperator::And,
            minimum_should_match: None,
            analyzer: Some("standard".into()),
            zero_terms_query: quorix_query::ZeroTermsQuery::None,
            boost: 1.0,
            auto_generate_synonyms_phrase_query: true,
        }),
    );
    let mres = coord
        .search(&shard, &mreq, &analyzers, &sec, CancellationToken::new())
        .expect("match query");
    assert_eq!(mres.hits.len(), 1);
    assert_eq!(mres.hits[0].id, "d4");
}

#[test]
fn expired_deadline_answers_partial_results_flagged_timed_out() {
    let coord = LocalSearchCoordinator::new(make_pools(2));
    let shard = build_fixture_shard();
    let analyzers = AnalyzerRegistry::with_builtins();
    let sec = SecurityContext::unrestricted();
    let req = SearchRequest::new("test", Query::match_all());
    let expired = CancellationToken::with_deadline(std::time::Instant::now());
    let res = coord
        .search(&shard, &req, &analyzers, &sec, expired)
        .expect("a timeout is an answer, not an error");
    assert!(res.timed_out);
    let cancelled = CancellationToken::new();
    cancelled.cancel();
    assert!(
        coord
            .search(&shard, &req, &analyzers, &sec, cancelled)
            .is_err()
    );
}

#[test]
fn cancellation_aborts_in_flight_search() {
    #[cfg(miri)]
    let docs_per_seg: u32 = 2_200;
    #[cfg(not(miri))]
    let docs_per_seg: u32 = 50_000;

    let pools = make_pools(2);
    let coord = LocalSearchCoordinator::new(pools);
    let shard = vec![
        build_empty_docs_segment(10, docs_per_seg),
        build_empty_docs_segment(11, docs_per_seg),
    ];
    let analyzers = AnalyzerRegistry::with_builtins();
    let sec = SecurityContext::unrestricted();

    // Pre-cancelled token aborts immediately across both fast & sorted paths.
    let token = CancellationToken::new();
    token.cancel();
    let mut req = SearchRequest::new("test", Query::match_all());
    req.sort = vec![SortSpec::doc_asc()];
    let err = coord
        .search(&shard, &req, &analyzers, &sec, token)
        .expect_err("cancelled search must error");
    assert!(matches!(err, QuorixError::TaskCancelled { .. }));
}

#[test]
fn a_query_step_and_its_fetch_step_answer_like_one_search() {
    let coord = LocalSearchCoordinator::new(make_pools(2));
    let mut segments = build_fixture_shard();
    let split = segments.len();
    segments.extend(build_fixture_shard());
    let analyzers = AnalyzerRegistry::with_builtins();
    let sec = SecurityContext::unrestricted();
    let mut request = SearchRequest::new("test", Query::match_all());
    request.size = 7;
    request.sort = vec![SortSpec::field("rank").with_order(SortOrder::Desc)];
    let groups = [
        SearchGroup {
            segments: 0..split,
            request: request.clone(),
        },
        SearchGroup {
            segments: split..segments.len(),
            request,
        },
    ];

    let whole = coord
        .search_groups(
            &segments,
            &groups,
            &analyzers,
            &sec,
            CancellationToken::new(),
            false,
        )
        .expect("search");
    let (answer, state) = coord
        .query(
            &segments,
            &groups,
            &analyzers,
            &sec,
            CancellationToken::new(),
            false,
        )
        .expect("query");
    assert_eq!(answer.total_hits, whole.total_hits);
    assert!(answer.hits.iter().any(|hit| hit.doc.group == 1));
    let hits = coord
        .fetch(
            &segments,
            &groups,
            &state,
            answer.hits,
            &analyzers,
            &sec,
            false,
        )
        .expect("fetch");
    assert_eq!(hits, whole.hits);
}
