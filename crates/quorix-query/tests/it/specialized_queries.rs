//! Comprehensive tests for specialized queries:
//! `more_like_this`, `pinned`, `distance_feature`, and `rank_feature` / `rank_features`.

#![deny(unsafe_code)]

use std::collections::BTreeMap;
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
    SectionKind, StoredCompressionCodec, StoredFieldsConfig, StoredFieldsWriter,
    TermDictSectionWriter, TermMeta, encode_geo_point, int_to_byte4,
};
use quorix_query::{
    DistanceFeatureQuery, DistanceOrigin, GeoPoint, QueryExecOptions, RankFeatureFunction,
    TopKSearchOptions, default_feature_pivot, distance_feature_score, distance_feature_upper_bound,
    eval_rank_feature_function, execute_query_on_segment, execute_top_k_on_segment,
    feature_code_score, mlt_tf_idf, parse_query_dsl, parse_source_fields, pinned_scores_above,
    rank_feature_bkd_upper_bound, rank_feature_score, rank_feature_upper_bound,
};

const BASE_TS: i64 = 1_735_689_600_000; // 2025-01-01T00:00:00Z
const DAY_MS: i64 = 86_400_000;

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

struct TestDoc {
    text: &'static str,
    terms: Vec<&'static str>,
    price: Option<i64>,
    ts_day: i64,
    loc: Option<(f64, f64)>,
    popularity: Option<f64>,
    feature_weight: Option<u32>,
}

fn build_segment(docs: &[TestDoc], deleted: &[u32], dls_hidden: &[u32]) -> QsegSegmentReader {
    let doc_count = docs.len() as u32;
    let ulid = ulid_from_seed(48_001);
    let mut qseg = QsegWriter::new(ulid, doc_count).expect("QsegWriter::new");

    let field = |field_id: u32, name: &str, field_type: &str, doc_values: bool| FieldInfoEntry {
        field_id,
        name: name.to_owned(),
        field_type: field_type.to_owned(),
        multi_valued: false,
        indexed: true,
        doc_values,
        stored: false,
        norms: false,
        has_positions: false,
        has_offsets: false,
        analyzer: None,
        similarity: None,
    };
    let mut title_info = field(1, "title", "text", false);
    title_info.norms = true;
    title_info.analyzer = Some("standard".to_owned());
    title_info.similarity = Some("BM25".to_owned());
    let field_infos = FieldInfosProto {
        schema_version: 1,
        fields: vec![
            title_info,
            field(2, "price", "long", true),
            field(3, "ts", "date", true),
            field(4, "location", "geo_point", true),
            field(5, "popularity", "double", true),
            field(6, "features", "rank_features", false),
        ],
    };
    qseg.add_field_infos(&field_infos).expect("add_field_infos");

    let mut title_map: BTreeMap<String, BTreeMap<u32, u32>> = BTreeMap::new();
    let mut title_norms = Vec::with_capacity(docs.len());
    let mut title_doc_count = 0_u64;
    let mut title_sum_ttf = 0_u64;
    let mut features_map: BTreeMap<u32, u32> = BTreeMap::new();
    for (d, doc) in docs.iter().enumerate() {
        let doc_id = d as u32;
        title_norms.push(int_to_byte4(doc.terms.len().max(1) as u32));
        if !doc.terms.is_empty() {
            title_doc_count += 1;
            title_sum_ttf += doc.terms.len() as u64;
        }
        for term in &doc.terms {
            *title_map
                .entry((*term).to_owned())
                .or_default()
                .entry(doc_id)
                .or_insert(0) += 1;
        }
        if let Some(weight) = doc.feature_weight {
            features_map.insert(doc_id, weight);
        }
    }
    let mut norms_writer = NormsWriter::new(doc_count).expect("NormsWriter::new");
    norms_writer
        .add_field(FieldId::new(1), title_norms)
        .expect("add field norms");

    let mut postings_writer = PostingsSectionWriter::new();
    let mut term_dict_writer = TermDictSectionWriter::new();
    let mut title_entries: Vec<(Vec<u8>, TermMeta)> = Vec::new();
    for (term, doc_tfs) in &title_map {
        let postings: Vec<PostingInput> = doc_tfs
            .iter()
            .map(|(&doc_id, &tf)| PostingInput::new(doc_id, tf, 0))
            .collect();
        let pmeta = postings_writer
            .write_term(&postings, true)
            .expect("write title term");
        title_entries.push((term.as_bytes().to_vec(), TermMeta::from(&pmeta)));
    }
    term_dict_writer
        .write_field(
            1,
            u64::from(doc_count),
            title_entries.iter().map(|(k, m)| (k.as_slice(), *m)),
        )
        .expect("write title term dict");

    if !features_map.is_empty() {
        let postings: Vec<PostingInput> = features_map
            .iter()
            .map(|(&doc_id, &weight)| {
                PostingInput::new(doc_id, quorix_index::encode_feature_code(weight as f32), 0)
            })
            .collect();
        let pmeta = postings_writer
            .write_term(&postings, true)
            .expect("write features term");
        let entries = [(b"tech".to_vec(), TermMeta::from(&pmeta))];
        term_dict_writer
            .write_field(
                6,
                u64::from(doc_count),
                entries.iter().map(|(k, m)| (k.as_slice(), *m)),
            )
            .expect("write features term dict");
    }
    let (term_dict_bytes, _) = term_dict_writer.finish().expect("finish term dict");
    let postings_bytes = postings_writer.finish();

    let prices: Vec<Option<i64>> = docs.iter().map(|d| d.price).collect();
    let timestamps: Vec<Option<i64>> = docs
        .iter()
        .map(|d| Some(BASE_TS + d.ts_day * DAY_MS))
        .collect();
    let locs: Vec<Option<u64>> = docs
        .iter()
        .map(|d| {
            d.loc
                .map(|(lat, lon)| u64::from_be_bytes(encode_geo_point(lat, lon).unwrap()))
        })
        .collect();
    let popularity: Vec<Option<f64>> = docs.iter().map(|d| d.popularity).collect();

    let mut dv_writer = DocValuesSectionWriter::new(doc_count).expect("dv writer");
    dv_writer
        .add_i64_column(FieldId::new(2), &prices)
        .expect("dv price");
    dv_writer
        .add_date_millis_column(FieldId::new(3), &timestamps)
        .expect("dv ts");
    dv_writer
        .add_u64_column(FieldId::new(4), &locs)
        .expect("dv location");
    dv_writer
        .add_f64_column(FieldId::new(5), &popularity)
        .expect("dv popularity");
    let (dv_bytes, _) = dv_writer.finish().expect("finish dv");

    let mut bkd_writer = BkdSectionWriter::new();
    let mut price_bkd = BkdFieldBuilder::with_max_points_in_leaf(
        FieldId::new(2),
        BkdKeyKind::I64,
        if cfg!(miri) { 8 } else { 16 },
    )
    .expect("price bkd");
    for (d, price) in prices.iter().enumerate() {
        if let Some(p) = price {
            price_bkd.add_i64(d as u32, *p).expect("add price");
        }
    }
    if !price_bkd.is_empty() {
        bkd_writer
            .add_field_builder(price_bkd)
            .expect("add price bkd");
    }
    let mut ts_bkd = BkdFieldBuilder::with_max_points_in_leaf(
        FieldId::new(3),
        BkdKeyKind::DateMillis,
        if cfg!(miri) { 8 } else { 16 },
    )
    .expect("ts bkd");
    for (d, ts) in timestamps.iter().enumerate() {
        if let Some(v) = ts {
            ts_bkd.add_date_millis(d as u32, *v).expect("add ts");
        }
    }
    if !ts_bkd.is_empty() {
        bkd_writer.add_field_builder(ts_bkd).expect("add ts bkd");
    }
    let mut pop_bkd = BkdFieldBuilder::with_max_points_in_leaf(
        FieldId::new(5),
        BkdKeyKind::F64,
        if cfg!(miri) { 8 } else { 16 },
    )
    .expect("pop bkd");
    for (d, pop) in popularity.iter().enumerate() {
        if let Some(v) = pop
            && v.is_finite()
        {
            pop_bkd.add_f64(d as u32, *v).expect("add pop");
        }
    }
    if !pop_bkd.is_empty() {
        bkd_writer.add_field_builder(pop_bkd).expect("add pop bkd");
    }
    let bkd_bytes = bkd_writer.finish().expect("finish bkd");

    let mut id_writer = IdPrimaryIndexWriter::new();
    for d in 0..doc_count {
        let entry = IdEntry::new(
            d,
            1,
            SeqNo::new(u64::from(d) + 1).expect("seq_no"),
            PrimaryTerm::new(1),
        )
        .expect("id entry");
        id_writer.add(format!("d{d}"), entry).expect("add id");
    }

    let title_bm25 = FieldBm25Stats {
        field_id: 1,
        doc_count: title_doc_count,
        sum_total_term_freq: title_sum_ttf,
        sum_doc_freq: title_map.values().map(|m| m.len() as u64).sum(),
    };
    qseg.set_field_stats(vec![title_bm25]);

    qseg.add_section(SectionKind::TermDictFst, term_dict_bytes)
        .expect("add TermDictFst");
    qseg.add_section(SectionKind::Postings, postings_bytes)
        .expect("add Postings");
    qseg.add_section(SectionKind::DocValues, dv_bytes)
        .expect("add DocValues");
    qseg.add_section(SectionKind::BkdPoints, bkd_bytes)
        .expect("add BkdPoints");
    norms_writer.finish_into_qseg(&mut qseg).expect("add Norms");
    id_writer
        .write_to_qseg(&mut qseg)
        .expect("add IdPrimaryIndex");

    let mut sf_writer = StoredFieldsWriter::new(
        StoredFieldsConfig::default().with_compression(StoredCompressionCodec::None),
    )
    .expect("StoredFieldsWriter::new");
    for doc in docs {
        let source = format!("{{\"title\":\"{}\",\"body\":\"{}\"}}", doc.text, doc.text);
        sf_writer
            .append_raw_utf8(source.as_bytes())
            .expect("append stored source");
    }
    sf_writer
        .finish_into_qseg(&mut qseg)
        .expect("finish stored fields");

    let (bundle, _) = qseg.into_bytes().expect("into_bytes");
    let qseg_reader = Arc::new(QsegReader::open_bytes(bundle).expect("open_bytes"));

    let live_docs = if deleted.is_empty() {
        None
    } else {
        let mut live = LiveDocs::new_all_live(ulid, doc_count).expect("LiveDocs::new_all_live");
        for &d in deleted {
            live.delete(d).expect("live.delete");
        }
        Some(Arc::new(live))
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
    QsegSegmentReader::from_qseg(qseg_reader, live_docs, dls_provider).expect("from_qseg")
}

fn doc(
    text: &'static str,
    terms: &[&'static str],
    price: Option<i64>,
    ts_day: i64,
    loc: Option<(f64, f64)>,
    popularity: Option<f64>,
    feature_weight: Option<u32>,
) -> TestDoc {
    TestDoc {
        text,
        terms: terms.to_vec(),
        price,
        ts_day,
        loc,
        popularity,
        feature_weight,
    }
}

fn mlt_docs() -> Vec<TestDoc> {
    vec![
        doc(
            "rust engine search fast",
            &["rust", "engine", "search", "fast"],
            Some(100),
            0,
            Some((40.7580, -73.9855)),
            Some(1.0),
            None,
        ),
        doc(
            "rust engine search",
            &["rust", "engine", "search"],
            Some(200),
            1,
            Some((40.7829, -73.9654)),
            Some(4.0),
            Some(4),
        ),
        doc(
            "rust database query",
            &["rust", "database", "query"],
            Some(300),
            2,
            Some((40.70, -73.95)),
            Some(9.0),
            Some(9),
        ),
        doc(
            "python cooking recipe",
            &["python", "cooking", "recipe"],
            Some(400),
            3,
            Some((41.0, -74.0)),
            Some(16.0),
            None,
        ),
        doc(
            "rust engine query",
            &["rust", "engine", "query"],
            Some(500),
            4,
            None,
            None,
            None,
        ),
        doc(
            "rust cooking recipe",
            &["rust", "cooking", "recipe"],
            None,
            5,
            None,
            Some(-5.0),
            None,
        ),
        doc(
            "rust engine search extra",
            &["rust", "engine", "search", "extra"],
            Some(600),
            6,
            None,
            Some(2.0),
            Some(2),
        ),
        doc("other", &["other"], Some(700), 7, None, Some(1.5), None),
    ]
}

fn analyzers() -> AnalyzerRegistry {
    AnalyzerRegistry::with_builtins()
}

fn dls_sec() -> SecurityContext {
    let mut sec = SecurityContext::unrestricted();
    sec.dls = DlsFilter::Predicate {
        expr_hash: 42,
        raw_query_json: r#"{"term":{"dls":"allow"}}"#.to_owned(),
        has_user_substitution: false,
    };
    sec
}

fn exec_docs(seg: &QsegSegmentReader, query_json: &str, sec: &SecurityContext) -> Vec<(u32, f32)> {
    let q = parse_query_dsl(query_json).expect("parse query");
    let res = execute_query_on_segment(&q, seg, sec, &analyzers(), QueryExecOptions::default())
        .expect("execute query");
    res.hits.into_iter().map(|h| (h.doc_id, h.score)).collect()
}

// ============================================================================
// 1. Parser & formula tests
// ============================================================================

#[test]
fn parses_all_specialized_query_families_and_rejects_invalid_parameters() {
    let mlt = parse_query_dsl(
        r#"{
            "more_like_this": {
                "fields": ["title", "body"],
                "like": ["rust engine", {"_index": "idx", "_id": "d0"}],
                "unlike": "cooking",
                "min_term_freq": 1,
                "max_query_terms": 12,
                "min_doc_freq": 1,
                "max_doc_freq": 1000,
                "min_word_length": 2,
                "max_word_length": 20,
                "stop_words": ["the", "a"],
                "minimum_should_match": "50%",
                "boost_terms": 1.5,
                "include": true,
                "analyzer": "standard",
                "boost": 2.0
            }
        }"#,
    )
    .expect("mlt parse");
    let quorix_query::Query::MoreLikeThis(q) = mlt else {
        panic!("expected MoreLikeThis");
    };
    assert_eq!(q.fields, vec!["title", "body"]);
    assert_eq!(q.like.len(), 2);
    assert_eq!(q.unlike.len(), 1);
    assert_eq!(q.max_query_terms, 12);
    assert_eq!(q.stop_words, vec!["the", "a"]);
    assert!(q.include);
    assert!((q.boost_terms - 1.5).abs() < 1e-6);

    let pinned = parse_query_dsl(
        r#"{
            "pinned": {
                "ids": ["d1", 2],
                "docs": [{"_index": "idx", "_id": "d3"}],
                "organic": {"match_all": {}},
                "boost": 1.5
            }
        }"#,
    )
    .expect("pinned parse");
    let quorix_query::Query::Pinned(q) = pinned else {
        panic!("expected Pinned");
    };
    assert_eq!(q.ids, vec!["d1", "2"]);
    assert_eq!(q.docs.len(), 1);
    assert_eq!(q.docs[0].id, "d3");
    assert_eq!(q.pinned_ids(), vec!["d1", "2", "d3"]);
    assert!((q.boost - 1.5).abs() < 1e-6);

    let df_num = parse_query_dsl(
        r#"{"distance_feature": {"field": "price", "pivot": 25, "origin": 100, "boost": 2.0}}"#,
    )
    .expect("df numeric parse");
    let quorix_query::Query::DistanceFeature(q) = df_num else {
        panic!("expected DistanceFeature");
    };
    assert_eq!(q.pivot, 25.0);
    assert_eq!(q.origin, DistanceOrigin::Number(100.0));
    assert!((q.boost - 2.0).abs() < 1e-6);

    let df_date = parse_query_dsl(
        r#"{"distance_feature": {"field": "ts", "pivot": "7d", "origin": "2025-01-08T00:00:00Z"}}"#,
    )
    .expect("df date parse");
    let quorix_query::Query::DistanceFeature(q) = df_date else {
        panic!("expected DistanceFeature");
    };
    assert_eq!(q.pivot, 7.0 * 86_400_000.0);
    assert!(matches!(q.origin, DistanceOrigin::DateMillis(_)));

    let df_geo = parse_query_dsl(
        r#"{"distance_feature": {"field": "location", "pivot": "10km", "origin": {"lat": 40.758, "lon": -73.9855}}}"#,
    )
    .expect("df geo parse");
    let quorix_query::Query::DistanceFeature(q) = df_geo else {
        panic!("expected DistanceFeature");
    };
    assert_eq!(q.pivot, 10_000.0);
    assert!(matches!(q.origin, DistanceOrigin::GeoPoint(p) if (p.lat - 40.758).abs() < 1e-9));

    let rf_sat = parse_query_dsl(
        r#"{"rank_feature": {"field": "popularity", "saturation": {"pivot": 8}, "boost": 1.5}}"#,
    )
    .expect("rank_feature saturation parse");
    let quorix_query::Query::RankFeature(q) = rf_sat else {
        panic!("expected RankFeature");
    };
    assert_eq!(q.function, RankFeatureFunction::Saturation { pivot: 8.0 });
    assert!((q.boost - 1.5).abs() < 1e-6);

    let rf_log = parse_query_dsl(
        r#"{"rank_feature": {"field": "popularity", "log": {"scaling_factor": 2}}}"#,
    )
    .expect("rank_feature log parse");
    assert!(matches!(
        rf_log,
        quorix_query::Query::RankFeature(q)
            if q.function == RankFeatureFunction::Log { scaling_factor: 2.0 }
    ));
    let rf_sig = parse_query_dsl(
        r#"{"rank_feature": {"field": "popularity", "sigmoid": {"pivot": 4, "exponent": 2}}}"#,
    )
    .expect("rank_feature sigmoid parse");
    assert!(matches!(
        rf_sig,
        quorix_query::Query::RankFeature(q)
            if q.function == RankFeatureFunction::Sigmoid { pivot: 4.0, exponent: 2.0 }
    ));
    let rf_lin = parse_query_dsl(r#"{"rank_feature": {"field": "popularity", "linear": {}}}"#)
        .expect("rank_feature linear parse");
    assert!(matches!(
        rf_lin,
        quorix_query::Query::RankFeature(q) if q.function == RankFeatureFunction::Linear
    ));
    let rfs = parse_query_dsl(
        r#"{"rank_features": {"field": "features", "feature": "tech", "saturation": {"pivot": 3}}}"#,
    )
    .expect("rank_features parse");
    assert!(matches!(
        rfs,
        quorix_query::Query::RankFeatures(q)
            if q.field == "features" && q.feature.as_deref() == Some("tech")
    ));

    // Invalid parameters must fail at parse time.
    let bad = [
        r#"{"distance_feature": {"field": "p", "pivot": 0, "origin": 1}}"#,
        r#"{"distance_feature": {"field": "p", "pivot": -5, "origin": 1}}"#,
        r#"{"distance_feature": {"field": "p", "origin": 1}}"#,
        r#"{"rank_feature": {"field": "p", "saturation": {"pivot": 0}}}"#,
        r#"{"rank_feature": {"field": "p", "log": {"scaling_factor": -1}}}"#,
        r#"{"rank_feature": {"field": "p", "sigmoid": {"pivot": 2}}}"#,
        r#"{"rank_feature": {"field": "p", "linear": {}, "log": {"scaling_factor": 2}}}"#,
        r#"{"rank_feature": {"saturation": {"pivot": 2}}}"#,
        r#"{"more_like_this": {"fields": ["title"]}}"#,
        r#"{"pinned": {"ids": ["d1"]}}"#,
        r#"{"pinned": {"ids": ["d1"], "organic": {"match_all": {}}, "bogus": 1}}"#,
    ];
    for raw in bad {
        let err = parse_query_dsl(raw).expect_err(&format!("expected error for {raw}"));
        assert!(
            matches!(err, QuorixError::Parsing { .. }),
            "expected Parsing error for {raw}, got {err:?}"
        );
    }
}

#[test]
fn formula_kernels_match_opensearch_spec() {
    // rank_feature formulas.
    assert!(
        (eval_rank_feature_function(RankFeatureFunction::Saturation { pivot: 3.0 }, 9.0).unwrap()
            - 0.75)
            .abs()
            < 1e-12
    );
    assert!(
        (eval_rank_feature_function(
            RankFeatureFunction::Log {
                scaling_factor: 2.0
            },
            4.0
        )
        .unwrap()
            - 6.0_f64.ln())
        .abs()
            < 1e-12
    );
    assert!(
        (eval_rank_feature_function(
            RankFeatureFunction::Sigmoid {
                pivot: 4.0,
                exponent: 2.0,
            },
            2.0,
        )
        .unwrap()
            - 0.2)
            .abs()
            < 1e-12
    );
    assert_eq!(
        eval_rank_feature_function(RankFeatureFunction::Linear, 5.0),
        Some(5.0)
    );
    assert_eq!(
        eval_rank_feature_function(RankFeatureFunction::Linear, 0.0),
        None
    );
    assert_eq!(
        eval_rank_feature_function(RankFeatureFunction::Saturation { pivot: 0.0 }, 1.0),
        None
    );
    for function in [
        RankFeatureFunction::Saturation { pivot: 8.0 },
        RankFeatureFunction::Log {
            scaling_factor: 1.0,
        },
        RankFeatureFunction::Sigmoid {
            pivot: 4.0,
            exponent: 3.0,
        },
        RankFeatureFunction::Linear,
    ] {
        let bound = rank_feature_upper_bound(function, 16.0, 2.0);
        for s in [0.1, 1.0, 4.0, 16.0] {
            let score = rank_feature_score(function, s, 2.0).unwrap();
            assert!(bound + 1e-6 >= score, "UB {bound} < score {score}");
        }
    }
    // distance_feature formula.
    assert!((distance_feature_score(2.0, 10.0, 10.0) - 1.0).abs() < 1e-6);
    assert!((distance_feature_score(2.0, 10.0, 0.0) - 2.0).abs() < 1e-6);
    assert!((distance_feature_upper_bound(3.5) - 3.5).abs() < 1e-6);
    // MLT TF-IDF decreases with document frequency and increases with term frequency.
    let rare = mlt_tf_idf(1, 2, 100);
    let common = mlt_tf_idf(1, 80, 100);
    assert!(rare > common);
    assert!(mlt_tf_idf(3, 2, 100) > rare);
    assert_eq!(mlt_tf_idf(0, 2, 100), 0.0);
    // Pinned scores are strictly decreasing and strictly above max organic.
    let scores = pinned_scores_above(1e30, 5);
    for w in scores.windows(2) {
        assert!(w[0] > w[1] && w[1] > 1e30);
    }
}

#[test]
fn source_field_extractor_streams_fields_without_dom() {
    let raw = br#"{
        "title": "rust engine",
        "ignored": {"nested": [1, 2, {"deep": true}]},
        "body": ["fast search", "zero dom"],
        "count": 42,
        "flag": true,
        "missing": null
    }"#;
    let fields = vec![
        "title".to_owned(),
        "body".to_owned(),
        "count".to_owned(),
        "flag".to_owned(),
    ];
    let out = parse_source_fields(raw, &fields).expect("parse source");
    assert_eq!(out["title"], vec!["rust engine"]);
    assert_eq!(out["body"], vec!["fast search", "zero dom"]);
    assert_eq!(out["count"], vec!["42"]);
    assert_eq!(out["flag"], vec!["true"]);
    assert!(!out.contains_key("missing"));
}

// ============================================================================
// 2. Query execution tests
// ============================================================================

#[test]
fn more_like_this_selects_tfidf_terms_excludes_unlike_and_handles_doc_refs() {
    let seg = build_segment(&mlt_docs(), &[], &[]);
    let sec = SecurityContext::unrestricted();

    // Text `like`: selects rust/engine/search; unlike `rust` drops that term from the selection,
    // so documents that only share `rust` no longer match (OpenSearch skips the unlike terms).
    let hits = exec_docs(
        &seg,
        r#"{
            "more_like_this": {
                "fields": ["title"],
                "like": ["rust engine search"],
                "unlike": ["rust"],
                "min_term_freq": 1,
                "max_query_terms": 5,
                "min_doc_freq": 2,
                "max_doc_freq": 100,
                "min_word_length": 2,
                "max_word_length": 20,
                "stop_words": ["the"],
                "boost_terms": 1.0
            }
        }"#,
        &sec,
    );
    let ids: Vec<u32> = hits.iter().map(|(d, _)| *d).collect();
    assert!(ids.contains(&0) && ids.contains(&1) && ids.contains(&4));
    assert!(ids.contains(&6), "doc 6 shares engine/search");
    assert!(!ids.contains(&3), "doc 3 has no matching terms");
    assert!(
        !ids.contains(&2) && !ids.contains(&5),
        "docs 2 and 5 only share `rust`"
    );

    // TF-IDF selection with max_query_terms=1 picks the rarest term (`search`, df=2).
    let hits_top1 = exec_docs(
        &seg,
        r#"{
            "more_like_this": {
                "fields": ["title"],
                "like": ["rust engine search"],
                "min_doc_freq": 1,
                "max_query_terms": 1
            }
        }"#,
        &sec,
    );
    let ids_top1: Vec<u32> = hits_top1.iter().map(|(d, _)| *d).collect();
    let mut sorted = ids_top1.clone();
    sorted.sort_unstable();
    assert_eq!(sorted, vec![0, 1, 6]);

    // Document reference `like`: extracts doc 0's stored `_source` field and excludes it by default.
    let hits_doc = exec_docs(
        &seg,
        r#"{
            "more_like_this": {
                "fields": ["title"],
                "like": [{"_index": "idx", "_id": "d0"}],
                "unlike": ["rust"],
                "min_doc_freq": 1,
                "max_query_terms": 5
            }
        }"#,
        &sec,
    );
    let ids_doc: Vec<u32> = hits_doc.iter().map(|(d, _)| *d).collect();
    assert!(
        !ids_doc.contains(&0),
        "include=false excludes input document"
    );
    assert!(ids_doc.contains(&1) && ids_doc.contains(&4));
    assert!(ids_doc.contains(&6));
    assert!(!ids_doc.contains(&5), "doc 5 only shares the skipped term");

    // include=true keeps the input document.
    let hits_inc = exec_docs(
        &seg,
        r#"{
            "more_like_this": {
                "fields": ["title"],
                "like": [{"_id": "d0"}],
                "unlike": ["cooking"],
                "include": true,
                "min_doc_freq": 1,
                "max_query_terms": 5
            }
        }"#,
        &sec,
    );
    let ids_inc: Vec<u32> = hits_inc.iter().map(|(d, _)| *d).collect();
    assert!(ids_inc.contains(&0));
}

#[test]
fn more_like_this_fails_closed_on_fls_and_hides_dls_documents() {
    let seg = build_segment(&mlt_docs(), &[], &[1]);
    let fls_sec =
        SecurityContext::unrestricted().with_fls(FlsPolicy::Exclude(vec!["title".to_owned()]));
    let err = execute_query_on_segment(
        &parse_query_dsl(
            r#"{"more_like_this": {"fields": ["title"], "like": [{"_id": "d0"}], "min_doc_freq": 1}}"#,
        )
        .unwrap(),
        &seg,
        &fls_sec,
        &analyzers(),
        QueryExecOptions::default(),
    )
    .expect_err("FLS must fail closed when fetching referenced documents");
    assert!(matches!(err, QuorixError::Forbidden { .. }), "got {err:?}");

    // DLS-hidden referenced document is invisible: no terms selected, no error leak.
    let hits = exec_docs(
        &seg,
        r#"{"more_like_this": {"fields": ["title"], "like": [{"_id": "d1"}], "min_doc_freq": 1}}"#,
        &dls_sec(),
    );
    assert!(hits.is_empty());
}

#[test]
fn more_like_this_over_two_fields_table() {
    let seg = build_segment(&mlt_docs(), &[], &[1]);
    let sec = SecurityContext::unrestricted();
    let cases = [
        (
            "shared term across both fields",
            r#"{"more_like_this": {"fields": ["title", "body"], "like": "rust programming", "min_doc_freq": 1, "min_term_freq": 1}}"#,
            true,
        ),
        (
            "disjoint terms require min_should_match",
            r#"{"more_like_this": {"fields": ["title", "body"], "like": "zzqqwwxx", "min_doc_freq": 1, "min_term_freq": 1}}"#,
            false,
        ),
    ];
    for (name, query, expect_hits) in cases {
        let hits = exec_docs(&seg, query, &sec);
        assert_eq!(!hits.is_empty(), expect_hits, "{name}: {hits:?}");
    }
}

#[test]
fn pinned_inside_other_queries_finds_its_ids_in_every_window() {
    // Four windows of 1,024 documents; only documents 0 and 2,000 match the organic query.
    let docs: Vec<TestDoc> = (0..4_000_u32)
        .map(|d| {
            let term = if d % 2_000 == 0 { "rare" } else { "common" };
            doc(term, &[term], None, 0, None, None, None)
        })
        .collect();
    let seg = build_segment(&docs, &[1_500], &[1_600]);
    let sec = dls_sec();
    // Not in document order, on both sides of a window border, one id twice, and ids that are
    // deleted, hidden or missing.
    let pinned = r#"{"pinned": {
        "ids": ["d3999", "d1024", "d1023", "d1500", "d1600", "nope", "d1024", "d2000"],
        "organic": {"term": {"title": "rare"}}
    }}"#;
    let score = quorix_query::pinned_rank_score;
    let expected = [
        (3_999, score(0)),
        (1_023, score(2)),
        (1_024, score(6)),
        (2_000, score(7)),
    ];
    for query in [
        format!(r#"{{"bool": {{"must": [{pinned}]}}}}"#),
        format!(r#"{{"bool": {{"should": [{pinned}]}}}}"#),
        format!(r#"{{"dis_max": {{"queries": [{pinned}]}}}}"#),
        format!(r#"{{"function_score": {{"query": {pinned}}}}}"#),
    ] {
        let hits = exec_docs(&seg, &query, &sec);
        assert_eq!(hits.len(), 5, "{query}: {hits:?}");
        assert_eq!(hits[..4], expected, "{query}");
        assert_eq!(hits[4].0, 0, "{query}: the organic hit comes last");
    }
    let filter = format!(r#"{{"bool": {{"filter": [{pinned}]}}}}"#);
    let mut found: Vec<u32> = exec_docs(&seg, &filter, &sec).iter().map(|h| h.0).collect();
    found.sort_unstable();
    assert_eq!(found, [0, 1_023, 1_024, 2_000, 3_999]);
}

#[test]
fn pinned_ranks_ids_in_exact_order_above_arbitrarily_large_organic_scores() {
    let seg = build_segment(&mlt_docs(), &[5], &[]);
    let sec = SecurityContext::unrestricted();
    // Organic matches only docs 0 and 1 (`search`) with a huge 1e30 score.
    let query_json = r#"{
        "pinned": {
            "ids": ["d4", "d5"],
            "docs": [{"_index": "idx", "_id": "d0"}],
            "organic": {
                "constant_score": {
                    "filter": {"term": {"title": "search"}},
                    "boost": 1e30
                }
            }
        }
    }"#;
    let hits = exec_docs(&seg, query_json, &sec);
    let ids: Vec<u32> = hits.iter().map(|(d, _)| *d).collect();
    assert_eq!(ids[0], 4, "first pinned id must be rank 1");
    assert_eq!(ids[1], 0, "second pinned id must be rank 2");
    assert!(!ids.contains(&5), "deleted pinned doc must be skipped");
    assert!(hits[0].1 > hits[1].1);
    assert!(hits[1].1 > 1e30_f32, "pinned score must exceed max organic");
    let organic: Vec<f32> = hits[2..].iter().map(|(_, s)| *s).collect();
    assert!(organic.iter().all(|&s| (s - 1e30_f32).abs() < 1e29));
    // doc 1 (organic `search` match) is present after pinned docs.
    assert!(ids.contains(&1));

    // Top-K path preserves the pinned rank guarantee.
    let q = parse_query_dsl(query_json).unwrap();
    let analyzers = analyzers();
    let mut opts = TopKSearchOptions::new(&analyzers, &sec);
    opts.size = 2;
    let topk = execute_top_k_on_segment(&q, &seg, opts).expect("top_k");
    assert_eq!(topk.hits.len(), 2);
    assert_eq!(topk.hits[0].doc_id, 4);
    assert_eq!(topk.hits[1].doc_id, 0);
    assert!(topk.hits[0].score > topk.hits[1].score);

    // DLS-hidden pinned doc is skipped while order of remaining pinned docs is preserved.
    let seg_dls = build_segment(&mlt_docs(), &[5], &[4]);
    let hits_dls = exec_docs(&seg_dls, query_json, &dls_sec());
    let ids_dls: Vec<u32> = hits_dls.iter().map(|(d, _)| *d).collect();
    assert!(!ids_dls.contains(&4));
    assert_eq!(ids_dls[0], 0);
}

#[test]
fn pinned_scale_stress() {
    let n: u32 = if cfg!(miri) { 16 } else { 200 };
    let mut docs = Vec::new();
    let texts: [&'static str; 4] = ["alpha", "beta", "gamma", "delta"];
    for i in 0..n {
        let text = texts[(i as usize) % texts.len()];
        docs.push(doc(
            text,
            &[text],
            Some(i64::from(i)),
            i64::from(i),
            None,
            Some(f64::from(i + 1)),
            None,
        ));
    }
    let seg = build_segment(&docs, &[], &[]);
    let sec = SecurityContext::unrestricted();
    let pinned_ids = format!(
        r#"{{"pinned": {{"ids": ["d{}", "d{}", "d{}"], "organic": {{"match_all": {{}}}}}}}}"#,
        n - 1,
        0,
        n / 2
    );
    let hits = exec_docs(&seg, &pinned_ids, &sec);
    assert_eq!(hits[0].0, n - 1);
    assert_eq!(hits[1].0, 0);
    assert_eq!(hits[2].0, n / 2);
    assert!(hits[0].1 > hits[1].1 && hits[1].1 > hits[2].1);
}

#[test]
fn distance_feature_numeric_date_geo_decay_and_bkd_pruning() {
    let seg = build_segment(&mlt_docs(), &[], &[]);
    let sec = SecurityContext::unrestricted();

    // Numeric reciprocal decay: pivot=100, origin=100, boost=2.
    let price_hits = exec_docs(
        &seg,
        r#"{"distance_feature": {"field": "price", "pivot": 100, "origin": 100, "boost": 2.0}}"#,
        &sec,
    );
    let by_doc: BTreeMap<u32, f32> = price_hits.iter().copied().collect();
    assert!((by_doc[&0] - 2.0).abs() < 1e-6);
    assert!((by_doc[&1] - 1.0).abs() < 1e-6);
    assert!((by_doc[&2] - 2.0 * 100.0 / 300.0).abs() < 1e-6);
    assert!((by_doc[&3] - 0.5).abs() < 1e-6);
    assert!(!by_doc.contains_key(&5), "missing price is not matched");

    // A date origin is parsed like the upper end of a range: without a fraction it names the end
    // of its second (OpenSearch rounds up), so the exact-millisecond form is used for exact decay.
    let rounded_hits = exec_docs(
        &seg,
        r#"{"distance_feature": {"field": "ts", "pivot": "1d", "origin": "2025-01-02T00:00:00Z"}}"#,
        &sec,
    );
    let rounded: BTreeMap<u32, f32> = rounded_hits.iter().copied().collect();
    let expected_rounded = (1.0 / (1.0 + 999.0 / 86_400_000.0)) as f32;
    assert!((rounded[&1] - expected_rounded).abs() < 1e-6);
    assert!(rounded[&1] < 1.0);

    // Date decay with 1d pivot centered at day 1.
    let date_hits = exec_docs(
        &seg,
        r#"{"distance_feature": {"field": "ts", "pivot": "1d", "origin": "2025-01-02T00:00:00.000Z"}}"#,
        &sec,
    );
    let by_doc: BTreeMap<u32, f32> = date_hits.iter().copied().collect();
    assert!((by_doc[&1] - 1.0).abs() < 1e-6);
    assert!((by_doc[&0] - 0.5).abs() < 1e-6);
    assert!((by_doc[&2] - 0.5).abs() < 1e-6);
    assert!((by_doc[&3] - 1.0 / 3.0).abs() < 1e-6);

    // Geo decay around Times Square (docs 0/1/2/3 have geo points; others do not).
    let origin = GeoPoint::new(40.7580, -73.9855);
    let pivot_m = 5_000.0_f64;
    let geo_q = quorix_query::Query::DistanceFeature(DistanceFeatureQuery {
        field: "location".to_owned(),
        pivot: pivot_m,
        origin: DistanceOrigin::GeoPoint(origin),
        boost: 1.0,
    });
    let geo_res = execute_query_on_segment(
        &geo_q,
        &seg,
        &sec,
        &analyzers(),
        QueryExecOptions::default(),
    )
    .expect("execute geo distance_feature");
    let by_doc: BTreeMap<u32, f32> = geo_res.hits.iter().map(|h| (h.doc_id, h.score)).collect();
    assert!(by_doc.contains_key(&0) && by_doc.contains_key(&1));
    assert!(!by_doc.contains_key(&4), "missing geo_point is not matched");
    let d1 = quorix_query::geo_distance_meters(
        origin,
        GeoPoint::new(40.7829, -73.9654),
        quorix_query::GeoDistanceType::Arc,
    );
    let expected1 = distance_feature_score(1.0, pivot_m, d1);
    assert!((by_doc[&1] - expected1).abs() < 1e-4);
    assert!(by_doc[&0] > by_doc[&1]);
}

#[test]
fn rank_feature_and_rank_features_formulas_and_positive_validation() {
    let seg = build_segment(&mlt_docs(), &[], &[]);
    let sec = SecurityContext::unrestricted();

    for (json, function) in [
        (
            r#"{"rank_feature": {"field": "popularity", "saturation": {"pivot": 3}}}"#,
            RankFeatureFunction::Saturation { pivot: 3.0 },
        ),
        (
            r#"{"rank_feature": {"field": "popularity", "log": {"scaling_factor": 2}}}"#,
            RankFeatureFunction::Log {
                scaling_factor: 2.0,
            },
        ),
        (
            r#"{"rank_feature": {"field": "popularity", "sigmoid": {"pivot": 4, "exponent": 2}}}"#,
            RankFeatureFunction::Sigmoid {
                pivot: 4.0,
                exponent: 2.0,
            },
        ),
        (
            r#"{"rank_feature": {"field": "popularity", "linear": {}}}"#,
            RankFeatureFunction::Linear,
        ),
    ] {
        let hits = exec_docs(&seg, json, &sec);
        let by_doc: BTreeMap<u32, f32> = hits.iter().copied().collect();
        // Doc 4 has missing popularity and doc 5 has a negative value (positive validation).
        assert!(!by_doc.contains_key(&4));
        assert!(!by_doc.contains_key(&5));
        for (doc_id, pop) in [
            (0u32, 1.0_f64),
            (1, 4.0),
            (2, 9.0),
            (3, 16.0),
            (6, 2.0),
            (7, 1.5),
        ] {
            let expected = eval_rank_feature_function(function, pop).unwrap() as f32;
            assert!(
                (by_doc[&doc_id] - expected).abs() < 1e-5,
                "doc {doc_id}: {} != {expected}",
                by_doc[&doc_id]
            );
        }
    }

    // `linear` + boost=2.
    let linear_hits = exec_docs(
        &seg,
        r#"{"rank_feature": {"field": "popularity", "linear": {}, "boost": 2.0}}"#,
        &sec,
    );
    let by_doc: BTreeMap<u32, f32> = linear_hits.iter().copied().collect();
    assert!((by_doc[&3] - 32.0).abs() < 1e-5);
    assert!(!by_doc.contains_key(&5));

    // `rank_features` sparse postings representation: `features.tech` weight = posting tf.
    let sparse_hits = exec_docs(
        &seg,
        r#"{"rank_features": {"field": "features.tech", "saturation": {"pivot": 3}}}"#,
        &sec,
    );
    let by_doc: BTreeMap<u32, f32> = sparse_hits.iter().copied().collect();
    assert_eq!(by_doc.len(), 3);
    assert!((by_doc[&1] - 4.0 / 7.0).abs() < 1e-5);
    assert!((by_doc[&2] - 9.0 / 12.0).abs() < 1e-5);
    assert!((by_doc[&6] - 2.0 / 5.0).abs() < 1e-5);

    let explicit_feature = exec_docs(
        &seg,
        r#"{"rank_features": {"field": "features", "feature": "tech", "linear": {}}}"#,
        &sec,
    );
    let by_doc: BTreeMap<u32, f32> = explicit_feature.iter().copied().collect();
    assert!((by_doc[&1] - 4.0).abs() < 1e-5);

    // Sound BKD upper bound covers the maximum rank_feature score.
    let saturation_bound = rank_feature_bkd_upper_bound(
        &seg,
        "popularity",
        RankFeatureFunction::Saturation { pivot: 3.0 },
        1.0,
        &sec,
    )
    .expect("BKD root max available");
    let max_actual = exec_docs(
        &seg,
        r#"{"rank_feature": {"field": "popularity", "saturation": {"pivot": 3}}}"#,
        &sec,
    )
    .iter()
    .map(|(_, s)| *s)
    .fold(0.0_f32, f32::max);
    assert!(saturation_bound >= max_actual);
}

#[test]
fn distance_feature_and_rank_feature_fail_closed_on_fls() {
    let seg = build_segment(&mlt_docs(), &[], &[]);
    let sec = SecurityContext::unrestricted().with_fls(FlsPolicy::Exclude(vec![
        "price".to_owned(),
        "popularity".to_owned(),
    ]));
    let df = exec_docs(
        &seg,
        r#"{"distance_feature": {"field": "price", "pivot": 100, "origin": 100}}"#,
        &sec,
    );
    assert!(df.is_empty());
    let rf = exec_docs(
        &seg,
        r#"{"rank_feature": {"field": "popularity", "linear": {}}}"#,
        &sec,
    );
    assert!(rf.is_empty());
}

// ============================================================================
// Lucene `FeatureField` parity
// ============================================================================

fn codes_1_to_10() -> Vec<u32> {
    (1..=10)
        .map(|v| quorix_index::encode_feature_code(v as f32))
        .collect()
}

#[test]
fn feature_scores_match_lucene_for_default_and_explicit_pivots() {
    let codes = codes_1_to_10();
    let pivot = default_feature_pivot(10, codes.iter().map(|c| u64::from(*c)).sum());
    assert_eq!(pivot, 4.546875);

    let default = RankFeatureFunction::Saturation { pivot };
    assert_eq!(feature_code_score(default, codes[9], 1.0), Some(0.6874329));
    assert_eq!(feature_code_score(default, codes[0], 1.0), Some(0.1802817));

    let pivot4 = RankFeatureFunction::Saturation { pivot: 4.0 };
    assert_eq!(feature_code_score(pivot4, codes[0], 1.0), Some(0.19999999));
    assert_eq!(feature_code_score(pivot4, codes[3], 1.0), Some(0.5));
    assert_eq!(feature_code_score(pivot4, codes[9], 1.0), Some(0.71428573));

    let log = RankFeatureFunction::Log {
        scaling_factor: 4.0,
    };
    assert_eq!(feature_code_score(log, codes[9], 1.0), Some(2.6390574));
    assert_eq!(feature_code_score(log, codes[0], 1.0), Some(1.609438));

    assert_eq!(
        feature_code_score(RankFeatureFunction::Linear, codes[9], 2.0),
        Some(20.0)
    );
    assert_eq!(
        feature_code_score(RankFeatureFunction::SaturationAuto, codes[9], 1.0),
        None
    );
    let sigmoid = RankFeatureFunction::Sigmoid {
        pivot: 4.0,
        exponent: 2.0,
    };
    let s = feature_code_score(sigmoid, codes[3], 1.0).expect("sigmoid");
    assert!((s - 0.5).abs() < 1e-6);
    // The bound of the unresolved default curve never undercuts a resolved score.
    assert!(rank_feature_upper_bound(RankFeatureFunction::SaturationAuto, 10.0, 1.5) >= 1.5);
}

#[test]
fn rank_features_without_pivot_use_the_stored_average_as_pivot() {
    let seg = build_segment(&mlt_docs(), &[], &[]);
    let sec = SecurityContext::unrestricted();
    let hits = exec_docs(
        &seg,
        r#"{"rank_features": {"field": "features.tech"}}"#,
        &sec,
    );
    let by_doc: BTreeMap<u32, f32> = hits.iter().copied().collect();
    assert_eq!(by_doc.len(), 3);

    let codes: Vec<u32> = [4.0_f32, 9.0, 2.0]
        .iter()
        .map(|w| quorix_index::encode_feature_code(*w))
        .collect();
    let pivot = default_feature_pivot(3, codes.iter().map(|c| u64::from(*c)).sum()) as f32;
    for (doc, weight) in [(1_u32, 4.0_f32), (2, 9.0), (6, 2.0)] {
        let expected = 1.0 - pivot / (weight + pivot);
        assert_eq!(by_doc[&doc], expected, "doc {doc}");
    }

    let explicit = exec_docs(
        &seg,
        r#"{"rank_features": {"field": "features", "feature": "tech", "saturation": {}}}"#,
        &sec,
    );
    assert_eq!(explicit.len(), 3);
}
