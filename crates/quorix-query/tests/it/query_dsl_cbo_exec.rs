//! Comprehensive tests Query DSL AST/parser, CBO optimizer, and vectorized
//! 1024-doc single/multi-segment execution.
//!
//! Uses `QsegWriter -> QsegReader::open_bytes -> QsegSegmentReader::from_qseg` directly so
//! `quorix-query` requires zero `quorix-storage` dependency.

#![deny(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use quorix_analysis::AnalyzerRegistry;
use quorix_common::{
    DlsFilter, FieldId, FixedBitset, FlsPolicy, PrimaryTerm, QuorixError, SecurityContext,
    SegmentUlid, SeqNo,
};
use quorix_index::{
    BkdFieldBuilder, BkdKeyKind, BkdSectionWriter, DlsBitsetProvider, DocValuesSectionWriter,
    FieldBm25Stats, FieldInfoEntry, FieldInfosProto, IdEntry, IdPrimaryIndexWriter, LiveDocs,
    NormsWriter, PostingInput, PostingsSectionWriter, QsegReader, QsegSegmentReader, QsegWriter,
    SectionKind, SegmentReader, TermDictSectionWriter, TermMeta, int_to_byte4,
    parse_strict_date_optional_time,
};
use quorix_query::{
    Bm25Params, MatchOperator, MinimumShouldMatch, Query, QueryExecOptions, RangeBound, RangeValue,
    ShardFieldStats, StaticQueryCostStats, TermBm25Stats, TermValue, TopKSearchOptions,
    TotalHitsRelation, TrackTotalHits, ZeroTermsQuery, execute_query_on_segment,
    execute_query_on_shard, execute_query_to_bitset, execute_top_k_on_shard, optimize_query,
    parse_minimum_should_match, parse_query_dsl, score_oracle_lucene10_f32,
};

#[cfg(miri)]
const TEST_DOC_COUNT: u32 = 40;
#[cfg(not(miri))]
const TEST_DOC_COUNT: u32 = 260;

fn ulid_from_seed(seed: u64) -> SegmentUlid {
    let mut bytes = [0u8; 16];
    bytes[..8].copy_from_slice(&seed.to_be_bytes());
    bytes[8..].copy_from_slice(&seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).to_be_bytes());
    SegmentUlid::from_bytes(bytes)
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

struct SegmentSpec {
    seed: u64,
    doc_count: u32,
    /// Per-doc tokenized terms for `title` (field 1, text).
    titles: Vec<Vec<String>>,
    /// Per-doc `status` keyword (field 2, keyword).
    statuses: Vec<String>,
    /// Per-doc optional `price` i64 (field 3, BKD + DocValues).
    prices: Vec<Option<i64>>,
    /// Per-doc `ts` epoch millis (field 4, BKD DateMillis).
    timestamps: Vec<i64>,
    /// Per-doc `id` string (Section 10 `ID_PRIMARY_INDEX`).
    ids: Vec<String>,
    /// Which terms in `title` should be forced into `DENSE_BITSET` container mode.
    dense_terms: BTreeSet<String>,
    /// Optional deleted doc IDs (`.del`).
    deleted: Vec<u32>,
    /// Optional DLS-hidden doc IDs.
    dls_hidden: Vec<u32>,
}

struct BuiltSegment {
    reader: QsegSegmentReader,
    title_norms: Vec<u8>,
    title_bm25: FieldBm25Stats,
    /// Term -> (doc_id -> tf)
    title_postings: BTreeMap<String, BTreeMap<u32, u32>>,
}

fn build_segment(spec: &SegmentSpec) -> BuiltSegment {
    let ulid = ulid_from_seed(spec.seed);
    let mut qseg = QsegWriter::new(ulid, spec.doc_count).expect("QsegWriter::new");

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
                similarity: Some("BM25".to_owned()),
            },
            FieldInfoEntry {
                field_id: 2,
                name: "status".to_owned(),
                field_type: "keyword".to_owned(),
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
                field_id: 3,
                name: "price".to_owned(),
                field_type: "long".to_owned(),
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
                field_id: 4,
                name: "ts".to_owned(),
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
        ],
    };
    qseg.add_field_infos(&field_infos).expect("add_field_infos");

    // Collect inverted postings & norms for field 1 (`title`) and field 2 (`status`).
    let mut title_map: BTreeMap<String, BTreeMap<u32, u32>> = BTreeMap::new();
    let mut status_map: BTreeMap<String, BTreeMap<u32, u32>> = BTreeMap::new();
    let mut title_norms_writer = NormsWriter::new(spec.doc_count).expect("NormsWriter::new");
    let mut title_norms = Vec::with_capacity(spec.doc_count as usize);
    let mut title_doc_count = 0_u64;
    let mut title_sum_ttf = 0_u64;

    for d in 0..spec.doc_count {
        let toks = &spec.titles[d as usize];
        let norm_byte = int_to_byte4(toks.len().max(1) as u32);
        title_norms.push(norm_byte);
        if !toks.is_empty() {
            title_doc_count += 1;
            title_sum_ttf += toks.len() as u64;
        }
        for tok in toks {
            *title_map
                .entry(tok.clone())
                .or_default()
                .entry(d)
                .or_insert(0) += 1;
        }
        let st = &spec.statuses[d as usize];
        if !st.is_empty() {
            status_map
                .entry(st.clone())
                .or_default()
                .entry(d)
                .or_insert(1);
        }
    }
    title_norms_writer
        .add_field(FieldId::new(1), title_norms.clone())
        .expect("add norms");

    let mut postings_writer = PostingsSectionWriter::new();
    let mut term_dict_writer = TermDictSectionWriter::new();

    // Field 1 (`title`) term dict + postings (with optional DENSE_BITSET).
    let mut title_entries: Vec<(Vec<u8>, TermMeta)> = Vec::new();
    for (term, doc_tfs) in &title_map {
        let postings: Vec<PostingInput> = doc_tfs
            .iter()
            .map(|(&doc_id, &tf)| PostingInput::new(doc_id, tf, title_norms[doc_id as usize]))
            .collect();
        let pmeta = if spec.dense_terms.contains(term) {
            postings_writer
                .write_term_dense_bitset(&postings, true)
                .expect("write_term_dense_bitset")
        } else {
            postings_writer
                .write_term(&postings, true)
                .expect("write_term")
        };
        title_entries.push((term.as_bytes().to_vec(), TermMeta::from(&pmeta)));
    }
    term_dict_writer
        .write_field(
            1,
            u64::from(spec.doc_count),
            title_entries.iter().map(|(k, m)| (k.as_slice(), *m)),
        )
        .expect("write title term dict");

    // Field 2 (`status`) term dict + postings.
    let mut status_entries: Vec<(Vec<u8>, TermMeta)> = Vec::new();
    for (term, doc_tfs) in &status_map {
        let postings: Vec<PostingInput> = doc_tfs
            .iter()
            .map(|(&doc_id, &tf)| PostingInput::new(doc_id, tf, 0))
            .collect();
        let pmeta = postings_writer
            .write_term(&postings, false)
            .expect("write status term");
        status_entries.push((term.as_bytes().to_vec(), TermMeta::from(&pmeta)));
    }
    term_dict_writer
        .write_field(
            2,
            u64::from(spec.doc_count),
            status_entries.iter().map(|(k, m)| (k.as_slice(), *m)),
        )
        .expect("write status term dict");

    let (term_dict_bytes, _) = term_dict_writer.finish().expect("finish term dict");
    let postings_bytes = postings_writer.finish();

    // Section 4 (`DOC_VALUES`): status (sorted keyword), price (optional i64), ts (date millis).
    let mut dv_writer = DocValuesSectionWriter::new(spec.doc_count).expect("dv writer");
    dv_writer
        .add_dense_sorted_keyword_column(FieldId::new(2), &spec.statuses)
        .expect("dv status");
    dv_writer
        .add_i64_column(FieldId::new(3), &spec.prices)
        .expect("dv price");
    dv_writer
        .add_dense_date_millis_column(FieldId::new(4), &spec.timestamps)
        .expect("dv ts");
    let (dv_bytes, _) = dv_writer.finish().expect("finish dv");

    // Section 5 (`BKD_POINTS`): price (i64) & ts (date millis).
    let mut price_bkd =
        BkdFieldBuilder::with_max_points_in_leaf(FieldId::new(3), BkdKeyKind::I64, 16)
            .expect("price bkd");
    for (d, price) in spec.prices.iter().enumerate() {
        if let Some(p) = price {
            price_bkd.add_i64(d as u32, *p).expect("add price");
        }
    }
    let mut ts_bkd =
        BkdFieldBuilder::with_max_points_in_leaf(FieldId::new(4), BkdKeyKind::DateMillis, 16)
            .expect("ts bkd");
    for (d, &ts) in spec.timestamps.iter().enumerate() {
        ts_bkd.add_date_millis(d as u32, ts).expect("add ts");
    }
    let mut bkd_writer = BkdSectionWriter::new();
    bkd_writer
        .add_field_builder(price_bkd)
        .expect("add price bkd");
    bkd_writer.add_field_builder(ts_bkd).expect("add ts bkd");
    let bkd_bytes = bkd_writer.finish().expect("finish bkd");

    // Section 10 (`ID_PRIMARY_INDEX`).
    let mut id_writer = IdPrimaryIndexWriter::new();
    for (d, id) in spec.ids.iter().enumerate() {
        let entry = IdEntry::new(
            d as u32,
            1,
            SeqNo::new(u64::from(d as u32) + 1).expect("seq_no"),
            PrimaryTerm::new(1),
        )
        .expect("id entry");
        id_writer.add(id.clone(), entry).expect("add id");
    }

    let title_bm25 = FieldBm25Stats {
        field_id: 1,
        doc_count: title_doc_count,
        sum_total_term_freq: title_sum_ttf,
        sum_doc_freq: title_map.values().map(|m| m.len() as u64).sum(),
    };
    qseg.set_field_stats(vec![title_bm25.clone()]);

    qseg.add_section(SectionKind::TermDictFst, term_dict_bytes)
        .expect("add TermDictFst");
    qseg.add_section(SectionKind::Postings, postings_bytes)
        .expect("add Postings");
    qseg.add_section(SectionKind::DocValues, dv_bytes)
        .expect("add DocValues");
    qseg.add_section(SectionKind::BkdPoints, bkd_bytes)
        .expect("add BkdPoints");
    title_norms_writer
        .finish_into_qseg(&mut qseg)
        .expect("add Norms");
    id_writer
        .write_to_qseg(&mut qseg)
        .expect("add IdPrimaryIndex");

    let (bundle, _) = qseg.into_bytes().expect("into_bytes");
    let qseg_reader = Arc::new(QsegReader::open_bytes(bundle).expect("QsegReader::open_bytes"));

    let live_docs = if spec.deleted.is_empty() {
        None
    } else {
        let mut live =
            LiveDocs::new_all_live(ulid, spec.doc_count).expect("LiveDocs::new_all_live");
        for &d in &spec.deleted {
            live.delete(d).expect("live.delete");
        }
        Some(Arc::new(live))
    };

    let dls_provider: Option<Arc<dyn DlsBitsetProvider>> = if spec.dls_hidden.is_empty() {
        None
    } else {
        let mut allowed = FixedBitset::new_all_set(spec.doc_count);
        for &d in &spec.dls_hidden {
            allowed.clear(d);
        }
        Some(Arc::new(StaticDlsProvider {
            allowed: Arc::new(allowed),
        }))
    };

    let reader =
        QsegSegmentReader::from_qseg(qseg_reader, live_docs, dls_provider).expect("from_qseg");

    BuiltSegment {
        reader,
        title_norms,
        title_bm25,
        title_postings: title_map,
    }
}

fn default_spec(seed: u64, doc_count: u32) -> SegmentSpec {
    let base_ts = parse_strict_date_optional_time("2025-01-01T00:00:00Z").unwrap();
    let mut titles = Vec::with_capacity(doc_count as usize);
    let mut statuses = Vec::with_capacity(doc_count as usize);
    let mut prices = Vec::with_capacity(doc_count as usize);
    let mut timestamps = Vec::with_capacity(doc_count as usize);
    let mut ids = Vec::with_capacity(doc_count as usize);

    for d in 0..doc_count {
        let mut toks = vec!["common".to_owned()];
        if d % 2 == 0 {
            toks.push("rust".to_owned());
        }
        if d % 5 == 0 {
            toks.push("engine".to_owned());
            toks.push("engine".to_owned()); // tf = 2
        }
        if d == 3 || d == 7 || d == doc_count - 1 {
            toks.push("rare".to_owned());
        }
        if d % 11 == 0 {
            toks.push("fast".to_owned());
        }
        titles.push(toks);

        let st = match d % 4 {
            0 => "published",
            1 => "draft",
            2 => "archived",
            _ => "pub_pending",
        };
        statuses.push(st.to_owned());

        // Leave every 7th doc missing price to verify `exists`.
        if d % 7 == 0 {
            prices.push(None);
        } else {
            prices.push(Some(i64::from(d) * 10));
        }

        timestamps.push(base_ts + i64::from(d) * 86_400_000);
        ids.push(format!("doc-{seed}-{d}"));
    }

    let mut dense_terms = BTreeSet::new();
    dense_terms.insert("common".to_owned());

    SegmentSpec {
        seed,
        doc_count,
        titles,
        statuses,
        prices,
        timestamps,
        ids,
        dense_terms,
        deleted: Vec::new(),
        dls_hidden: Vec::new(),
    }
}

// ============================================================================
// 1. Query DSL Parser & XContent Coercion Tests
// ============================================================================

#[test]
fn parses_all_ten_core_query_types() {
    assert!(matches!(
        parse_query_dsl(r#"{ "match_all": {} }"#).unwrap(),
        Query::MatchAll(q) if (q.boost - 1.0).abs() < 1e-6
    ));
    assert!(matches!(
        parse_query_dsl(r#"{ "match_all": { "boost": "2.5" } }"#).unwrap(),
        Query::MatchAll(q) if (q.boost - 2.5).abs() < 1e-6
    ));
    assert!(matches!(
        parse_query_dsl(r#"{ "match_none": {} }"#).unwrap(),
        Query::MatchNone(_)
    ));
    assert!(matches!(
        parse_query_dsl(r#"{ "term": { "status": "ok" } }"#).unwrap(),
        Query::Term(q) if q.field == "status" && q.value == TermValue::String("ok".into()) && q.boost == 1.0
    ));
    assert!(matches!(
        parse_query_dsl(r#"{ "term": { "count": { "value": 42, "boost": 3 } } }"#).unwrap(),
        Query::Term(q) if q.field == "count" && q.value == TermValue::Int(42) && (q.boost - 3.0).abs() < 1e-6
    ));
    assert!(matches!(
        parse_query_dsl(r#"{ "terms": { "status": ["a", "b"], "boost": 1.5 } }"#).unwrap(),
        Query::Terms(q) if q.field == "status" && q.values.len() == 2 && (q.boost - 1.5).abs() < 1e-6
    ));
    assert!(matches!(
        parse_query_dsl(r#"{ "ids": { "values": ["1", "2", 3] } }"#).unwrap(),
        Query::Ids(q) if q.values == vec!["1", "2", "3"]
    ));
    assert!(matches!(
        parse_query_dsl(r#"{ "exists": { "field": "price" } }"#).unwrap(),
        Query::Exists(q) if q.field == "price"
    ));
    assert!(matches!(
        parse_query_dsl(r#"{ "prefix": { "status": { "value": "pub", "boost": "1.25" } } }"#).unwrap(),
        Query::Prefix(q) if q.field == "status" && q.value == "pub" && (q.boost - 1.25).abs() < 1e-6
    ));
    assert!(matches!(
        parse_query_dsl(r#"{ "range": { "price": { "gte": 10, "lt": "100" } } }"#).unwrap(),
        Query::Range(q) if q.field == "price"
            && q.lower == RangeBound::Included(RangeValue::Int(10))
            && q.upper == RangeBound::Excluded(RangeValue::Int(100))
    ));
    assert!(matches!(
        parse_query_dsl(
            r#"{ "match": { "title": { "query": "rust engine", "operator": "and", "minimum_should_match": "75%", "analyzer": "standard", "zero_terms_query": "all", "boost": 2.0 } } }"#
        ).unwrap(),
        Query::Match(q) if q.field == "title"
            && q.operator == MatchOperator::And
            && q.zero_terms_query == ZeroTermsQuery::All
            && q.analyzer.as_deref() == Some("standard")
            && (q.boost - 2.0).abs() < 1e-6
    ));
    // Single-object coercion for bool clauses (not arrays).
    let bool_q = parse_query_dsl(
        r#"{ "bool": {
            "must": { "term": { "title": "rust" } },
            "filter": { "range": { "price": { "gte": 10 } } },
            "should": [
                { "term": { "status": "published" } },
                { "term": { "status": "draft" } }
            ],
            "must_not": { "term": { "status": "archived" } },
            "minimum_should_match": "1",
            "boost": "1.5"
        } }"#,
    )
    .unwrap();
    let Query::Bool(b) = bool_q else {
        panic!("expected Bool");
    };
    assert_eq!(b.must.len(), 1);
    assert_eq!(b.filter.len(), 1);
    assert_eq!(b.should.len(), 2);
    assert_eq!(b.must_not.len(), 1);
    assert_eq!(b.effective_minimum_should_match(), 1);
    assert!((b.boost - 1.5).abs() < 1e-6);
}

#[test]
fn parses_minimum_should_match_formats_and_dates() {
    assert_eq!(parse_minimum_should_match("2").unwrap().resolve(5), 2);
    assert_eq!(parse_minimum_should_match("-1").unwrap().resolve(5), 4);
    assert_eq!(parse_minimum_should_match("75%").unwrap().resolve(4), 3);
    assert_eq!(parse_minimum_should_match("-25%").unwrap().resolve(4), 3);

    let cond = parse_minimum_should_match("3<90%").unwrap();
    assert_eq!(cond.resolve(2), 2); // <= 3 -> default all required
    assert_eq!(cond.resolve(3), 3);
    assert_eq!(cond.resolve(10), 9); // > 3 -> 90% of 10 = 9

    let multi: MinimumShouldMatch = parse_minimum_should_match("2<-25% 9<-3").unwrap();
    assert_eq!(multi.resolve(2), 2);
    assert_eq!(multi.resolve(4), 3); // 4 - floor(4*0.25) = 3
    assert_eq!(multi.resolve(10), 7); // 10 - 3 = 7

    // Date parsing via `parse_strict_date_optional_time` / `parse_explicit_date_epoch_millis`.
    let q = parse_query_dsl(
        r#"{ "range": { "ts": { "gte": "2025-01-02T00:00:00Z", "lte": "1735862400000" } } }"#,
    )
    .unwrap();
    let Query::Range(rq) = q else {
        panic!("expected Range");
    };
    let expected_lo = parse_strict_date_optional_time("2025-01-02T00:00:00Z").unwrap();
    assert_eq!(
        rq.lower,
        RangeBound::Included(RangeValue::DateMillis(expected_lo))
    );
    assert_eq!(
        rq.upper,
        RangeBound::Included(RangeValue::Int(1_735_862_400_000))
    );
}

#[test]
fn rejects_unknown_and_malformed_queries_with_parsing_error() {
    let cases = [
        r#"{}"#,
        r#"{ "unknown_query": {} }"#,
        r#"{ "term": { "a": 1, "b": 2 } }"#,
        r#"{ "term": { "a": { "boost": 2.0 } } }"#,
        r#"{ "bool": { "must": [ { "term": { "a": "x" } } "bad" ] } }"#,
        r#"{ "match_all": { "boost": -1 } }"#,
        r#"{ "match_all": {} } trailing"#,
        r#"not json"#,
    ];
    for raw in cases {
        let err = parse_query_dsl(raw).expect_err(&format!("expected error for {raw}"));
        let expected_illegal = raw == "{}";
        if expected_illegal {
            assert!(
                matches!(err, QuorixError::IllegalArgument { .. }),
                "expected QuorixError::IllegalArgument for {raw}, got {err:?}"
            );
        } else {
            assert!(
                matches!(err, QuorixError::Parsing { .. }),
                "expected QuorixError::Parsing for {raw}, got {err:?}"
            );
        }
    }
}

// ============================================================================
// 2. CBO Optimizer Rewrite Tests
// ============================================================================

/// The scores of a boosted bool are summed on their own, so it is not inlined.
#[test]
fn cbo_keeps_a_boosted_required_bool_as_one_clause() {
    let raw = parse_query_dsl(
        r#"{ "bool": { "must": [
            { "bool": { "must": [
                { "term": { "title": "common" } },
                { "term": { "title": "rare" } }
            ], "boost": 2.0 } },
            { "term": { "title": "other" } }
        ] } }"#,
    )
    .unwrap();
    let mut stats = StaticQueryCostStats::new(1000);
    stats.insert_term_df("title", "common", 900);
    stats.insert_term_df("title", "rare", 3);
    stats.insert_term_df("title", "other", 500);
    let Query::Bool(b) = optimize_query(raw, &stats) else {
        panic!("expected a bool");
    };
    assert_eq!(b.must.len(), 2);
    let child = b
        .must
        .iter()
        .find_map(|c| match c {
            Query::Bool(child) => Some(child),
            _ => None,
        })
        .expect("the boosted bool is kept");
    assert_eq!(child.boost, 2.0);
    assert!(
        matches!(&child.must[0], Query::Term(t) if t.value == TermValue::String("rare".into()))
    );
}

#[test]
fn cbo_flattens_nested_bools_folds_constants_dedups_and_reorders() {
    let raw = parse_query_dsl(
        r#"{ "bool": {
            "must": [
                { "bool": {
                    "must": [
                        { "term": { "title": "common" } },
                        { "term": { "title": "rare" } }
                    ],
                    "filter": { "term": { "status": "published" } },
                    "must_not": { "term": { "status": "archived" } }
                } }
            ],
            "filter": [
                { "match_all": {} },
                { "term": { "status": "published" } },
                { "term": { "status": "published" } }
            ],
            "must_not": [
                { "match_none": {} },
                { "term": { "status": "archived" } },
                { "term": { "status": "archived" } },
                { "bool": {
                    "should": [
                        { "term": { "status": "draft" } }
                    ]
                } }
            ]
        } }"#,
    )
    .unwrap();

    let mut stats = StaticQueryCostStats::new(1000);
    stats.insert_term_df("title", "common", 900);
    stats.insert_term_df("title", "rare", 3);
    stats.insert_term_df("status", "published", 250);
    stats.insert_term_df("status", "archived", 50);
    stats.insert_term_df("status", "draft", 10);

    let opt = optimize_query(raw, &stats);
    let Query::Bool(b) = opt else {
        panic!("expected optimized Bool, got {opt:?}");
    };

    // Flattened + leader-reordered (`rare` df=3 before `common` df=900).
    assert_eq!(b.must.len(), 2);
    assert!(
        matches!(&b.must[0], Query::Term(t) if t.value == TermValue::String("rare".into()) && t.boost == 1.0)
    );
    assert!(
        matches!(&b.must[1], Query::Term(t) if t.value == TermValue::String("common".into()) && t.boost == 1.0)
    );

    // `match_all` folded out and duplicate `published` filter deduplicated.
    assert_eq!(b.filter.len(), 1);
    assert!(
        matches!(&b.filter[0], Query::Term(t) if t.value == TermValue::String("published".into()))
    );

    // `match_none` folded out, `archived` deduplicated, `draft` pushed down & ordered cheapest-first.
    assert_eq!(b.must_not.len(), 2);
    assert!(
        matches!(&b.must_not[0], Query::Term(t) if t.value == TermValue::String("draft".into()))
    );
    assert!(
        matches!(&b.must_not[1], Query::Term(t) if t.value == TermValue::String("archived".into()))
    );

    // Constant folding to `match_none`.
    let always_false = parse_query_dsl(
        r#"{ "bool": { "must": [ { "match_none": {} }, { "term": { "title": "common" } } ] } }"#,
    )
    .unwrap();
    assert!(optimize_query(always_false, &stats).is_match_none());

    let excluded_all =
        parse_query_dsl(r#"{ "bool": { "must_not": [ { "match_all": {} } ] } }"#).unwrap();
    assert!(optimize_query(excluded_all, &stats).is_match_none());
}

// ============================================================================
// 3. Single-Segment Execution over Real .qseg + tombstones + DLS/FLS
// ============================================================================

#[test]
fn executes_all_core_queries_with_exact_bm25_and_cbo_postings_reduction() {
    let mut spec = default_spec(100, TEST_DOC_COUNT);
    spec.deleted = vec![0, 5];
    spec.dls_hidden = vec![1, 7];
    let seg = build_segment(&spec);
    let analyzers = AnalyzerRegistry::with_builtins();
    let sec = SecurityContext::unrestricted();

    // 1. match_all respects .del (0, 5).
    let res = execute_query_on_segment(
        &parse_query_dsl(r#"{ "match_all": {} }"#).unwrap(),
        &seg.reader,
        &sec,
        &analyzers,
        QueryExecOptions::default(),
    )
    .unwrap();
    assert_eq!(res.hits.len() as u32, TEST_DOC_COUNT - 2);

    // 2. match_none returns 0 hits.
    let res = execute_query_on_segment(
        &parse_query_dsl(r#"{ "match_none": {} }"#).unwrap(),
        &seg.reader,
        &sec,
        &analyzers,
        QueryExecOptions::default(),
    )
    .unwrap();
    assert!(res.hits.is_empty());

    // 3. term on DENSE_BITSET (`common`) vs inverted postings (`rare`).
    let res_rare = execute_query_on_segment(
        &parse_query_dsl(r#"{ "term": { "title": "rare" } }"#).unwrap(),
        &seg.reader,
        &sec,
        &analyzers,
        QueryExecOptions::default(),
    )
    .unwrap();
    let rare_docs: BTreeSet<u32> = res_rare.hits.iter().map(|h| h.doc_id).collect();
    assert_eq!(rare_docs, BTreeSet::from([3, 7, TEST_DOC_COUNT - 1]));

    // Exact BM25 oracle parity (`< 1e-5`).
    let shard_field = ShardFieldStats::from_segment_stats([&seg.title_bm25]);
    let rare_df = seg.title_postings["rare"].len() as u64;
    let params = Bm25Params::default();
    let term_stats = TermBm25Stats::new(shard_field, rare_df, 1.0);
    for hit in &res_rare.hits {
        let tf = seg.title_postings["rare"][&hit.doc_id];
        let norm = seg.title_norms[hit.doc_id as usize];
        let expected = score_oracle_lucene10_f32(params, term_stats, tf, norm);
        assert!(
            (hit.score - expected).abs() < 1e-5,
            "doc {} score {} != expected {}",
            hit.doc_id,
            hit.score,
            expected
        );
    }

    // 4. terms query (constant score = boost).
    let res_terms = execute_query_on_segment(
        &parse_query_dsl(r#"{ "terms": { "status": ["published", "archived"], "boost": 2.0 } }"#)
            .unwrap(),
        &seg.reader,
        &sec,
        &analyzers,
        QueryExecOptions::default(),
    )
    .unwrap();
    assert!(!res_terms.hits.is_empty());
    assert!(
        res_terms
            .hits
            .iter()
            .all(|h| (h.score - 2.0).abs() < 1e-6 && h.doc_id % 2 == 0)
    );

    // 5. ids query (doc 0 is deleted, doc 3 and 7 are live).
    let res_ids = execute_query_on_segment(
        &parse_query_dsl(r#"{ "ids": { "values": ["doc-100-0", "doc-100-3", "doc-100-7"] } }"#)
            .unwrap(),
        &seg.reader,
        &sec,
        &analyzers,
        QueryExecOptions::default(),
    )
    .unwrap();
    let id_docs: BTreeSet<u32> = res_ids.hits.iter().map(|h| h.doc_id).collect();
    assert_eq!(id_docs, BTreeSet::from([3, 7]));

    // 6. exists query (`price` missing on multiples of 7; doc 0 & 5 deleted).
    let res_exists = execute_query_on_segment(
        &parse_query_dsl(r#"{ "exists": { "field": "price" } }"#).unwrap(),
        &seg.reader,
        &sec,
        &analyzers,
        QueryExecOptions::default(),
    )
    .unwrap();
    for d in 0..TEST_DOC_COUNT {
        let should_match = d != 0 && d != 5 && d % 7 != 0;
        let found = res_exists.hits.iter().any(|h| h.doc_id == d);
        assert_eq!(found, should_match, "exists mismatch for doc {d}");
    }

    // 7. prefix query (`status` starting with "pub" -> "published" & "pub_pending").
    let res_prefix = execute_query_on_segment(
        &parse_query_dsl(r#"{ "prefix": { "status": "pub" } }"#).unwrap(),
        &seg.reader,
        &sec,
        &analyzers,
        QueryExecOptions::default(),
    )
    .unwrap();
    for h in &res_prefix.hits {
        assert!(h.doc_id % 4 == 0 || h.doc_id % 4 == 3);
    }

    // 8. range query via 1D BKD (`price` in [20, 40]).
    let res_range = execute_query_on_segment(
        &parse_query_dsl(r#"{ "range": { "price": { "gte": 20, "lte": 40 } } }"#).unwrap(),
        &seg.reader,
        &sec,
        &analyzers,
        QueryExecOptions::default(),
    )
    .unwrap();
    let range_docs: BTreeSet<u32> = res_range.hits.iter().map(|h| h.doc_id).collect();
    assert_eq!(range_docs, BTreeSet::from([2, 3, 4]));
    assert!(res_range.stats.bkd_cells_visited > 0);

    // 9. range query via 1D BKD DateMillis.
    let res_date = execute_query_on_segment(
        &parse_query_dsl(
            r#"{ "range": { "ts": { "gte": "2025-01-03T00:00:00Z", "lt": "2025-01-05T00:00:00Z" } } }"#,
        )
        .unwrap(),
        &seg.reader,
        &sec,
        &analyzers,
        QueryExecOptions::default(),
    )
    .unwrap();
    let date_docs: BTreeSet<u32> = res_date.hits.iter().map(|h| h.doc_id).collect();
    assert_eq!(date_docs, BTreeSet::from([2, 3]));

    // 10. match query (AND operator + zero_terms_query).
    let res_match = execute_query_on_segment(
        &parse_query_dsl(
            r#"{ "match": { "title": { "query": "RUST ENGINE", "operator": "and" } } }"#,
        )
        .unwrap(),
        &seg.reader,
        &sec,
        &analyzers,
        QueryExecOptions::default(),
    )
    .unwrap();
    for h in &res_match.hits {
        assert!(h.doc_id % 10 == 0 && h.doc_id != 0);
    }

    let res_zero_all = execute_query_on_segment(
        &parse_query_dsl(
            r#"{ "match": { "title": { "query": "   ", "zero_terms_query": "all" } } }"#,
        )
        .unwrap(),
        &seg.reader,
        &sec,
        &analyzers,
        QueryExecOptions::default(),
    )
    .unwrap();
    assert_eq!(res_zero_all.hits.len() as u32, TEST_DOC_COUNT - 2);

    // 11. SecurityContext DLS hides docs 1 and 7; FLS denies disallowed field `title`.
    let mut dls_sec = SecurityContext::unrestricted();
    dls_sec.dls = DlsFilter::Predicate {
        expr_hash: 42,
        raw_query_json: r#"{"term":{"dls":"allow"}}"#.to_owned(),
        has_user_substitution: false,
    };
    let res_dls = execute_query_on_segment(
        &parse_query_dsl(r#"{ "term": { "title": "rare" } }"#).unwrap(),
        &seg.reader,
        &dls_sec,
        &analyzers,
        QueryExecOptions::default(),
    )
    .unwrap();
    let dls_docs: BTreeSet<u32> = res_dls.hits.iter().map(|h| h.doc_id).collect();
    assert_eq!(dls_docs, BTreeSet::from([3, TEST_DOC_COUNT - 1]));

    let mut fls_sec = SecurityContext::unrestricted();
    fls_sec.fls = FlsPolicy::Include(vec!["status".to_owned()]);
    let res_fls = execute_query_on_segment(
        &parse_query_dsl(r#"{ "term": { "title": "rare" } }"#).unwrap(),
        &seg.reader,
        &fls_sec,
        &analyzers,
        QueryExecOptions::default(),
    )
    .unwrap();
    assert!(res_fls.hits.is_empty());

    // 12. CBO leader-term reordering measurably reduces `visited_postings`!
    // Unoptimized order puts dense `rust` (50% of docs) BEFORE selective `rare` (3 docs).
    let conjunction = parse_query_dsl(
        r#"{ "bool": { "must": [
            { "term": { "title": "rust" } },
            { "term": { "title": "rare" } }
        ] } }"#,
    )
    .unwrap();
    let unopt = execute_query_on_segment(
        &conjunction,
        &seg.reader,
        &sec,
        &analyzers,
        QueryExecOptions {
            enable_cbo: false,
            ..Default::default()
        },
    )
    .unwrap();
    let opt = execute_query_on_segment(
        &conjunction,
        &seg.reader,
        &sec,
        &analyzers,
        QueryExecOptions {
            enable_cbo: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(unopt.hits, opt.hits);
    println!(
        "CBO visited_postings: unoptimized={} -> optimized={} (reduction={}x)",
        unopt.stats.visited_postings,
        opt.stats.visited_postings,
        unopt.stats.visited_postings as f64 / opt.stats.visited_postings.max(1) as f64
    );
    assert!(
        opt.stats.visited_postings < unopt.stats.visited_postings,
        "expected CBO visited_postings ({}) < unoptimized ({})",
        opt.stats.visited_postings,
        unopt.stats.visited_postings
    );
}

#[test]
fn multi_segment_shard_uses_shard_level_bm25_statistics() {
    let seg_a = build_segment(&default_spec(201, TEST_DOC_COUNT));
    let mut spec_b = default_spec(202, TEST_DOC_COUNT);
    // Give segment B extra occurrences of "engine" so shard df differs from each segment df.
    for d in 0..TEST_DOC_COUNT {
        if d % 3 == 0 {
            spec_b.titles[d as usize].push("engine".to_owned());
        }
    }
    let seg_b = build_segment(&spec_b);

    let analyzers = AnalyzerRegistry::with_builtins();
    let sec = SecurityContext::unrestricted();
    let segments: [&dyn SegmentReader; 2] = [&seg_a.reader, &seg_b.reader];

    let res = execute_query_on_shard(
        &parse_query_dsl(r#"{ "term": { "title": "engine" } }"#).unwrap(),
        &segments,
        &sec,
        &analyzers,
        QueryExecOptions::default(),
    )
    .unwrap();
    assert_eq!(res.stats.segments_searched, 2);
    assert!(!res.hits.is_empty());

    let shard_field = ShardFieldStats::from_segment_stats([&seg_a.title_bm25, &seg_b.title_bm25]);
    let shard_df =
        (seg_a.title_postings["engine"].len() + seg_b.title_postings["engine"].len()) as u64;
    let params = Bm25Params::default();
    let term_stats = TermBm25Stats::new(shard_field, shard_df, 1.0);

    for hit in &res.hits {
        let seg = if hit.segment_index == 0 {
            &seg_a
        } else {
            &seg_b
        };
        let tf = seg.title_postings["engine"][&hit.doc_id];
        let norm = seg.title_norms[hit.doc_id as usize];
        let expected = score_oracle_lucene10_f32(params, term_stats, tf, norm);
        assert!(
            (hit.score - expected).abs() < 1e-5,
            "seg {} doc {} score {} != shard oracle {}",
            hit.segment_index,
            hit.doc_id,
            hit.score,
            expected
        );
    }
}

// ============================================================================
// Bitset execution: `execute_query_to_bitset` must match the scoring executor's hit set
// ============================================================================

/// Query shapes covering the fast filter path, the unscored window path and the scoring fallback.
const BITSET_PARITY_QUERIES: &[&str] = &[
    r#"{ "match_all": {} }"#,
    r#"{ "match_none": {} }"#,
    r#"{ "term": { "title": "rare" } }"#,
    r#"{ "term": { "title": "common" } }"#,
    r#"{ "term": { "title": "absent-term" } }"#,
    r#"{ "term": { "no_such_field": "x" } }"#,
    r#"{ "term": { "status": "draft" } }"#,
    r#"{ "terms": { "status": ["draft", "archived"] } }"#,
    r#"{ "exists": { "field": "price" } }"#,
    r#"{ "range": { "price": { "gte": 100, "lt": 1500 } } }"#,
    r#"{ "range": { "price": { "gt": 0 } } }"#,
    r#"{ "range": { "price": { "lt": 100000 } } }"#,
    r#"{ "range": { "price": { "gte": 99999 } } }"#,
    r#"{ "range": { "ts": { "gte": "2025-01-03T00:00:00Z", "lte": "2025-01-20T00:00:00Z" } } }"#,
    r#"{ "range": { "no_such_field": { "gte": 1 } } }"#,
    r#"{ "constant_score": { "filter": { "range": { "price": { "gte": 50 } } } } }"#,
    r#"{ "bool": { "filter": [ { "range": { "price": { "gte": 50 } } } ] } }"#,
    r#"{ "bool": { "filter": [ { "range": { "price": { "gte": 50 } } }, { "term": { "title": "rust" } } ] } }"#,
    r#"{ "bool": { "filter": [ { "term": { "title": "common" } } ], "must_not": [ { "term": { "title": "rust" } } ] } }"#,
    r#"{ "bool": { "must_not": [ { "range": { "price": { "lt": 700 } } } ] } }"#,
    r#"{ "bool": { "must": [ { "term": { "title": "rust" } } ], "filter": [ { "term": { "status": "published" } } ] } }"#,
    r#"{ "bool": { "filter": [ { "term": { "title": "absent-term" } }, { "range": { "price": { "gte": "x" } } } ] } }"#,
    r#"{ "bool": {} }"#,
    r#"{ "bool": { "should": [ { "term": { "title": "rare" } }, { "term": { "title": "fast" } } ] } }"#,
    r#"{ "bool": { "filter": [ { "range": { "price": { "gte": 50 } } } ], "should": [ { "term": { "title": "fast" } } ], "minimum_should_match": 1 } }"#,
    r#"{ "match": { "title": { "query": "rust engine", "operator": "and" } } }"#,
    r#"{ "match": { "title": "rust fast" } }"#,
    r#"{ "function_score": { "query": { "match": { "title": "rust" } }, "min_score": 1.0 } }"#,
    r#"{ "function_score": { "query": { "match_all": {} }, "boost": 2.0 } }"#,
    r#"{ "pinned": { "ids": ["doc-1-3"], "organic": { "term": { "title": "rare" } } } }"#,
];

fn assert_bitset_matches_hits(seg: &BuiltSegment, sec: &SecurityContext, label: &str) {
    let analyzers = AnalyzerRegistry::with_builtins();
    for raw in BITSET_PARITY_QUERIES {
        let query = parse_query_dsl(raw).unwrap();
        let hits = execute_query_on_segment(
            &query,
            &seg.reader,
            sec,
            &analyzers,
            QueryExecOptions::default(),
        );
        let bits = execute_query_to_bitset(
            &query,
            &seg.reader,
            sec,
            &analyzers,
            QueryExecOptions::default(),
        );
        match (hits, bits) {
            (Ok(hits), Ok((bits, stats))) => {
                let expected: BTreeSet<u32> = hits.hits.iter().map(|h| h.doc_id).collect();
                let mut actual = BTreeSet::new();
                bits.for_each_set_bit(|d| {
                    actual.insert(d);
                });
                assert_eq!(actual, expected, "{label}: doc set differs for {raw}");
                assert_eq!(
                    stats.docs_matched,
                    expected.len() as u64,
                    "{label}: docs_matched differs for {raw}"
                );
                assert_eq!(stats.segments_searched, 1, "{label}: {raw}");
            }
            (Err(a), Err(b)) => {
                assert_eq!(
                    a.to_string(),
                    b.to_string(),
                    "{label}: error differs for {raw}"
                );
            }
            (a, b) => panic!(
                "{label}: outcome differs for {raw}: hits ok={}, bitset ok={}",
                a.is_ok(),
                b.is_ok()
            ),
        }
    }
}

#[test]
fn bitset_execution_matches_scored_hits_without_deletes() {
    let seg = build_segment(&default_spec(5_101, TEST_DOC_COUNT));
    assert_bitset_matches_hits(&seg, &SecurityContext::unrestricted(), "plain");
}

#[test]
fn bitset_execution_matches_scored_hits_with_deletes_and_dls() {
    let mut spec = default_spec(5_102, TEST_DOC_COUNT);
    spec.deleted = [0, 5, 10, 63, 64, TEST_DOC_COUNT - 1]
        .into_iter()
        .filter(|d| *d < TEST_DOC_COUNT)
        .collect();
    spec.dls_hidden = [1, 7, 20, 128]
        .into_iter()
        .filter(|d| *d < TEST_DOC_COUNT)
        .collect();
    let seg = build_segment(&spec);
    assert_bitset_matches_hits(&seg, &SecurityContext::unrestricted(), "deletes");

    let mut dls_sec = SecurityContext::unrestricted();
    dls_sec.dls = DlsFilter::Predicate {
        expr_hash: 7,
        raw_query_json: r#"{"term":{"dls":"allow"}}"#.to_owned(),
        has_user_substitution: false,
    };
    assert_bitset_matches_hits(&seg, &dls_sec, "dls");
}

#[cfg(not(miri))]
#[test]
fn bitset_execution_matches_scored_hits_across_window_boundaries() {
    // More than three 1024-doc windows with a partial tail window.
    let mut spec = default_spec(5_103, 3_100);
    spec.deleted = vec![1_023, 1_024, 2_047, 3_099];
    let seg = build_segment(&spec);
    assert_bitset_matches_hits(&seg, &SecurityContext::unrestricted(), "multi-window");
}

#[test]
fn lone_range_filter_reuses_the_cached_bitset_without_a_copy() {
    let seg = build_segment(&default_spec(5_104, TEST_DOC_COUNT));
    let analyzers = AnalyzerRegistry::with_builtins();
    let sec = SecurityContext::unrestricted();
    let query = parse_query_dsl(r#"{ "range": { "price": { "gte": 100 } } }"#).unwrap();
    let opts = QueryExecOptions::default();
    let (first, first_stats) =
        execute_query_to_bitset(&query, &seg.reader, &sec, &analyzers, opts).unwrap();
    let (second, _) = execute_query_to_bitset(&query, &seg.reader, &sec, &analyzers, opts).unwrap();
    assert!(Arc::ptr_eq(&first, &second));
    assert_eq!(first_stats.windows_evaluated, 0);

    // A deleted document forces a masked copy.
    let mut spec = default_spec(5_105, TEST_DOC_COUNT);
    spec.deleted = vec![11];
    let seg_del = build_segment(&spec);
    let (a, _) = execute_query_to_bitset(&query, &seg_del.reader, &sec, &analyzers, opts).unwrap();
    let (b, _) = execute_query_to_bitset(&query, &seg_del.reader, &sec, &analyzers, opts).unwrap();
    assert!(!Arc::ptr_eq(&a, &b));
    assert_eq!(a, b);
    assert!(!quorix_common::BitsetView::contains(a.as_ref(), 11));
}

// ============================================================================
// Bool queries with a scoring clause and filters
// ============================================================================

#[cfg(miri)]
const BOOL_FILTER_DOCS: u32 = 40;
#[cfg(not(miri))]
const BOOL_FILTER_DOCS: u32 = 3_100;

/// `(doc_id, score bits)` of every hit of `query`, in result order.
fn scored_hits(
    seg: &BuiltSegment,
    query: &Query,
    size: usize,
    track: TrackTotalHits,
) -> (Vec<(u32, u32)>, u64, TotalHitsRelation) {
    let analyzers = AnalyzerRegistry::with_builtins();
    let sec = SecurityContext::unrestricted();
    let refs: Vec<&dyn SegmentReader> = vec![&seg.reader];
    let mut opts = TopKSearchOptions::new(&analyzers, &sec);
    opts.size = size;
    opts.track_total_hits = track;
    let result = execute_top_k_on_shard(query, &refs, opts).unwrap();
    let hits = result
        .hits
        .iter()
        .map(|h| (h.doc_id, h.score.to_bits()))
        .collect();
    (hits, result.total_hits.value, result.total_hits.relation)
}

/// A range filter checked per surviving document must keep exactly the documents (and scores) of
/// the same query without the range for which the predicate holds.
#[test]
fn bool_range_filter_keeps_the_scores_of_the_documents_it_admits() {
    let plain = default_spec(5_201, BOOL_FILTER_DOCS);
    let mut deleted = default_spec(5_202, BOOL_FILTER_DOCS);
    deleted.deleted = vec![0, 11, 22, 33, 1_023, 1_024];
    deleted.deleted.retain(|d| *d < BOOL_FILTER_DOCS);
    // `fast` is on every 11th document and `published` on every 4th, so the required clauses are
    // far more selective than the wide ranges below and a verification plan is used.
    type Predicate = fn(i64) -> bool;
    let ranges: &[(&str, Predicate)] = &[
        (r#"{"gte": 0}"#, |p| p >= 0),
        (r#"{"gt": 0}"#, |p| p > 0),
        (r#"{"gte": 100, "lt": 2000}"#, |p| (100..2000).contains(&p)),
        (r#"{"gt": 100, "lte": 30000}"#, |p| p > 100 && p <= 30000),
        (r#"{"lte": 2000}"#, |p| p <= 2000),
        (r#"{"lt": 0}"#, |p| p < 0),
        (r#"{"gte": 5, "lte": 5}"#, |p| p == 5),
    ];
    for (label, spec) in [("plain", &plain), ("deletes", &deleted)] {
        let seg = build_segment(spec);
        let base = parse_query_dsl(
            r#"{ "bool": { "must": [ { "match": { "title": "fast" } } ],
                           "filter": [ { "term": { "status": "published" } } ] } }"#,
        )
        .unwrap();
        let (base_hits, ..) = scored_hits(&seg, &base, 10_000, TrackTotalHits::Accurate);
        assert!(!base_hits.is_empty(), "{label}: base query matches");
        for (range, keep) in ranges {
            let json = format!(
                r#"{{ "bool": {{ "must": [ {{ "match": {{ "title": "fast" }} }} ],
                       "filter": [ {{ "term": {{ "status": "published" }} }},
                                   {{ "range": {{ "price": {range} }} }} ] }} }}"#
            );
            let query = parse_query_dsl(&json).unwrap();
            let (hits, total, relation) =
                scored_hits(&seg, &query, 10_000, TrackTotalHits::Accurate);
            let expected: Vec<(u32, u32)> = base_hits
                .iter()
                .copied()
                .filter(|(doc, _)| spec.prices[*doc as usize].is_some_and(keep))
                .collect();
            assert_eq!(hits, expected, "{label}: hits differ for {range}");
            assert_eq!(total, expected.len() as u64, "{label}: total for {range}");
            assert_eq!(
                relation,
                TotalHitsRelation::Eq,
                "{label}: relation for {range}"
            );
        }
    }
}

/// Windows skipped through the impact bound of the single `must` clause, and the filter order,
/// must not change the page of hits or the total.
#[cfg(not(miri))]
#[test]
fn bool_window_pruning_keeps_hits_scores_and_total() {
    let mut spec = default_spec(5_203, 3_100);
    spec.deleted = vec![5, 1_030, 2_050];
    let seg = build_segment(&spec);
    let queries = [
        r#"{ "bool": { "must": [ { "match": { "title": "engine" } } ],
                       "filter": [ { "term": { "status": "published" } },
                                   { "range": { "price": { "gte": 0 } } } ] } }"#,
        r#"{ "bool": { "must": [ { "match": { "title": "common" } } ],
                       "filter": [ { "range": { "price": { "gt": 100 } } },
                                   { "term": { "title": "rust" } } ] } }"#,
        r#"{ "bool": { "must": [ { "match": { "title": "rust" } } ],
                       "must_not": [ { "term": { "status": "draft" } } ],
                       "filter": [ { "range": { "price": { "lt": 20000 } } } ],
                       "boost": 2.0 } }"#,
        r#"{ "bool": { "must": [ { "term": { "title": "rare" } } ],
                       "filter": [ { "range": { "price": { "gte": 0 } } } ] } }"#,
        r#"{ "bool": { "must": [ { "match": { "title": "rust engine" } } ],
                       "filter": [ { "term": { "status": "published" } } ] } }"#,
    ];
    for raw in queries {
        let query = parse_query_dsl(raw).unwrap();
        for cap in [5_u64, 20, 200] {
            let (exact_hits, exact_total, _) =
                scored_hits(&seg, &query, 10, TrackTotalHits::Accurate);
            let (hits, total, relation) = scored_hits(&seg, &query, 10, TrackTotalHits::Count(cap));
            assert_eq!(hits, exact_hits, "cap {cap}: page differs for {raw}");
            if exact_total > cap {
                assert_eq!(
                    (total, relation),
                    (cap, TotalHitsRelation::Gte),
                    "cap {cap}: total for {raw}"
                );
            } else {
                assert_eq!(
                    (total, relation),
                    (exact_total, TotalHitsRelation::Eq),
                    "cap {cap}: exact total for {raw}"
                );
            }
        }
    }
}
