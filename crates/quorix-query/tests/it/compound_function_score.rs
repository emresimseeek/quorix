//! Comprehensive unit & integration tests for compound and function score queries:
//! `constant_score`, `boosting`, `dis_max`, and `function_score`
//! (`weight`, `random_score`, `field_value_factor`, `gauss`/`exp`/`linear` decay).

#![deny(unsafe_code)]

use std::collections::BTreeMap;
use std::sync::Arc;

use quorix_analysis::AnalyzerRegistry;
use quorix_common::{FieldId, FlsPolicy, SecurityContext, SegmentUlid};
use quorix_index::{
    DocValuesSectionWriter, FieldBm25Stats, FieldInfoEntry, FieldInfosProto, NormsWriter,
    PostingInput, PostingsSectionWriter, QsegReader, QsegSegmentReader, QsegWriter, SectionKind,
    TermDictSectionWriter, TermMeta, int_to_byte4,
};
use quorix_query::{
    BoostMode, DecayKind, FieldValueFactorModifier, Query, QueryExecOptions, ScoreMode,
    StaticQueryCostStats, TermValue, apply_fvf_modifier, eval_decay_score,
    execute_query_on_segment, optimize_query, parse_query_dsl, random_score_hash,
};

fn ulid_from_seed(seed: u64) -> SegmentUlid {
    let mut bytes = [0u8; 16];
    bytes[..8].copy_from_slice(&seed.to_be_bytes());
    bytes[8..].copy_from_slice(&seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).to_be_bytes());
    SegmentUlid::from_bytes(bytes)
}

struct TestDoc {
    title_terms: Vec<&'static str>,
    body_terms: Vec<&'static str>,
    tag: &'static str,
    likes: Option<f64>,
    multi_scores: Vec<f64>,
    ts_millis: Option<i64>,
    seq_no: Option<i64>,
}

fn build_test_segment(docs: &[TestDoc]) -> QsegSegmentReader {
    let doc_count = docs.len() as u32;
    let ulid = ulid_from_seed(46_001);
    let mut qseg = QsegWriter::new(ulid, doc_count).expect("QsegWriter::new");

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
                name: "body".to_owned(),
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
                field_id: 3,
                name: "tag".to_owned(),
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
                field_id: 4,
                name: "likes".to_owned(),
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
                field_id: 5,
                name: "multi_scores".to_owned(),
                field_type: "double".to_owned(),
                multi_valued: true,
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
                field_id: 7,
                name: "seq_no".to_owned(),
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
        ],
    };
    qseg.add_field_infos(&field_infos).expect("add_field_infos");

    let mut postings_writer = PostingsSectionWriter::new();
    let mut dict_writer = TermDictSectionWriter::new();
    let mut norms_writer = NormsWriter::new(doc_count).expect("NormsWriter::new");
    let mut bm25_stats = Vec::new();

    for (fid, extract) in [
        (
            1_u32,
            (|d: &TestDoc| &d.title_terms) as fn(&TestDoc) -> &Vec<&'static str>,
        ),
        (
            2_u32,
            (|d: &TestDoc| &d.body_terms) as fn(&TestDoc) -> &Vec<&'static str>,
        ),
    ] {
        let mut inverted: BTreeMap<&str, BTreeMap<u32, u32>> = BTreeMap::new();
        let mut field_norms = Vec::with_capacity(docs.len());
        let mut sum_tf = 0_u64;
        let mut field_doc_count = 0_u64;

        for (doc_id, doc) in docs.iter().enumerate() {
            let terms = extract(doc);
            if !terms.is_empty() {
                field_doc_count += 1;
            }
            sum_tf += terms.len() as u64;
            field_norms.push(int_to_byte4(terms.len().max(1) as u32));
            for &t in terms {
                *inverted
                    .entry(t)
                    .or_default()
                    .entry(doc_id as u32)
                    .or_insert(0) += 1;
            }
        }
        norms_writer
            .add_field(FieldId::new(fid), field_norms.clone())
            .expect("add_field norms");
        bm25_stats.push(FieldBm25Stats {
            field_id: fid,
            doc_count: field_doc_count,
            sum_total_term_freq: sum_tf,
            sum_doc_freq: inverted.values().map(|m| m.len() as u64).sum(),
        });

        let mut entries = Vec::new();
        for (term, doc_tfs) in inverted {
            let inputs: Vec<PostingInput> = doc_tfs
                .iter()
                .map(|(&doc_id, &tf)| PostingInput::new(doc_id, tf, field_norms[doc_id as usize]))
                .collect();
            let pmeta = postings_writer
                .write_term(&inputs, true)
                .expect("write_term");
            entries.push((term.as_bytes().to_vec(), TermMeta::from(&pmeta)));
        }
        dict_writer
            .write_field(
                fid,
                u64::from(doc_count),
                entries.iter().map(|(k, m)| (k.as_slice(), *m)),
            )
            .expect("write_field dict");
    }

    // Tag keyword field (fid 3).
    {
        let mut inverted: BTreeMap<&str, Vec<PostingInput>> = BTreeMap::new();
        for (doc_id, doc) in docs.iter().enumerate() {
            inverted
                .entry(doc.tag)
                .or_default()
                .push(PostingInput::new(doc_id as u32, 1, 0));
        }
        let mut entries = Vec::new();
        for (term, inputs) in inverted {
            let pmeta = postings_writer
                .write_term(&inputs, false)
                .expect("write_term tag");
            entries.push((term.as_bytes().to_vec(), TermMeta::from(&pmeta)));
        }
        dict_writer
            .write_field(
                3,
                u64::from(doc_count),
                entries.iter().map(|(k, m)| (k.as_slice(), *m)),
            )
            .expect("write_field tag dict");
    }

    // Doc Values columns.
    let mut dv_writer = DocValuesSectionWriter::new(doc_count).expect("dv writer");
    {
        let likes_vals: Vec<Option<f64>> = docs.iter().map(|d| d.likes).collect();
        dv_writer
            .add_f64_column(FieldId::new(4), &likes_vals)
            .expect("add_f64_column likes");
    }
    {
        let multi_vals: Vec<Vec<f64>> = docs.iter().map(|d| d.multi_scores.clone()).collect();
        dv_writer
            .add_multi_f64_column(FieldId::new(5), &multi_vals)
            .expect("add_multi_f64_column multi_scores");
    }
    {
        let ts_vals: Vec<Option<i64>> = docs.iter().map(|d| d.ts_millis).collect();
        dv_writer
            .add_date_millis_column(FieldId::new(6), &ts_vals)
            .expect("add_date_millis_column ts");
    }
    {
        let seq_vals: Vec<Option<i64>> = docs.iter().map(|d| d.seq_no).collect();
        dv_writer
            .add_i64_column(FieldId::new(7), &seq_vals)
            .expect("add_i64_column seq_no");
    }

    let (term_dict_bytes, _) = dict_writer.finish().expect("finish dict");
    let postings_bytes = postings_writer.finish();
    let (dv_bytes, _) = dv_writer.finish().expect("finish dv");

    qseg.add_section(SectionKind::TermDictFst, term_dict_bytes)
        .expect("add term dict");
    qseg.add_section(SectionKind::Postings, postings_bytes)
        .expect("add postings");
    norms_writer.finish_into_qseg(&mut qseg).expect("add norms");
    qseg.add_section(SectionKind::DocValues, dv_bytes)
        .expect("add doc values");
    qseg.set_field_stats(bm25_stats);

    let (bytes, _) = qseg.into_bytes().expect("into_bytes");
    let reader = Arc::new(QsegReader::open_bytes(bytes).expect("open_bytes"));
    QsegSegmentReader::from_qseg(reader, None, None).expect("from_qseg")
}

fn score_map(query: &Query, seg: &QsegSegmentReader, sec: &SecurityContext) -> BTreeMap<u32, f32> {
    let analyzers = AnalyzerRegistry::with_builtins();
    let res = execute_query_on_segment(query, seg, sec, &analyzers, QueryExecOptions::default())
        .expect("execute_query_on_segment");
    res.hits.into_iter().map(|h| (h.doc_id, h.score)).collect()
}

fn assert_close(actual: f32, expected: f32, label: &str) {
    let diff = (actual - expected).abs();
    assert!(
        diff < 1e-5,
        "{label}: expected {expected:.7}, got {actual:.7} (diff={diff:.7})"
    );
}

#[test]
fn dsl_parses_all_compound_and_function_score_variants() {
    let cs = parse_query_dsl(
        r#"{ "constant_score": { "filter": { "term": { "tag": "news" } }, "boost": 2.5 } }"#,
    )
    .expect("constant_score");
    assert!(matches!(cs, Query::ConstantScore(q) if (q.boost - 2.5).abs() < 1e-6));

    let boost = parse_query_dsl(
        r#"{
            "boosting": {
                "positive": { "match": { "title": "rust" } },
                "negative": { "term": { "tag": "spam" } },
                "negative_boost": 0.25,
                "boost": 1.5
            }
        }"#,
    )
    .expect("boosting");
    assert!(matches!(
        boost,
        Query::Boosting(q) if (q.negative_boost - 0.25).abs() < 1e-6 && (q.boost - 1.5).abs() < 1e-6
    ));

    let dm = parse_query_dsl(
        r#"{
            "dis_max": {
                "queries": [
                    { "term": { "title": "rust" } },
                    { "term": { "body": "rust" } }
                ],
                "tie_breaker": 0.3,
                "boost": 2.0
            }
        }"#,
    )
    .expect("dis_max");
    assert!(matches!(
        dm,
        Query::DisMax(q) if q.queries.len() == 2 && (q.tie_breaker - 0.3).abs() < 1e-6
    ));

    let fs_shorthand = parse_query_dsl(
        r#"{
            "function_score": {
                "query": { "match_all": {} },
                "field_value_factor": { "field": "likes", "factor": 1.2, "modifier": "sqrt", "missing": 1 },
                "boost_mode": "multiply",
                "score_mode": "sum",
                "max_boost": 10.0,
                "min_score": 0.5
            }
        }"#,
    )
    .expect("function_score shorthand");
    let Query::FunctionScore(fsq) = fs_shorthand else {
        panic!("expected FunctionScore");
    };
    assert_eq!(fsq.boost_mode, BoostMode::Multiply);
    assert_eq!(fsq.score_mode, ScoreMode::Sum);
    assert_eq!(fsq.max_boost, Some(10.0));
    assert_eq!(fsq.min_score, Some(0.5));
    assert_eq!(fsq.functions.len(), 1);

    let fs_array = parse_query_dsl(
        r#"{
            "function_score": {
                "functions": [
                    { "filter": { "term": { "tag": "vip" } }, "weight": 4.0 },
                    { "random_score": { "seed": 42, "field": "seq_no" } },
                    { "gauss": { "ts": { "origin": "2020-01-10", "scale": "10d", "offset": "2d", "decay": 0.5 }, "multi_value_mode": "max" } },
                    { "exp": { "likes": { "origin": 100, "scale": 20, "decay": 0.25 } } },
                    { "linear": { "likes": { "origin": 50, "scale": 10, "offset": 5 } } }
                ]
            }
        }"#,
    )
    .expect("function_score array");
    let Query::FunctionScore(fsq) = fs_array else {
        panic!("expected FunctionScore");
    };
    assert_eq!(fsq.functions.len(), 5);
}

#[test]
fn cbo_folds_and_recurses_into_compound_and_function_score() {
    let stats = StaticQueryCostStats::new(100);

    // constant_score(match_none) -> match_none
    let q = parse_query_dsl(
        r#"{ "constant_score": { "filter": { "match_none": {} }, "boost": 3.0 } }"#,
    )
    .unwrap();
    assert!(optimize_query(q, &stats).is_match_none());

    // constant_score(match_all) -> match_all(boost)
    let q =
        parse_query_dsl(r#"{ "constant_score": { "filter": { "match_all": {} }, "boost": 3.0 } }"#)
            .unwrap();
    assert!(
        matches!(optimize_query(q, &stats), Query::MatchAll(ma) if (ma.boost - 3.0).abs() < 1e-6)
    );

    // boosting(match_none, ...) -> match_none
    let q = parse_query_dsl(
        r#"{ "boosting": { "positive": { "match_none": {} }, "negative": { "term": { "tag": "x" } }, "negative_boost": 0.2 } }"#,
    )
    .unwrap();
    assert!(optimize_query(q, &stats).is_match_none());

    // boosting(pos, match_none) -> pos * boost
    let q = parse_query_dsl(
        r#"{ "boosting": { "positive": { "term": { "tag": "ok" } }, "negative": { "match_none": {} }, "negative_boost": 0.2, "boost": 2.0 } }"#,
    )
    .unwrap();
    assert!(matches!(
        optimize_query(q, &stats),
        Query::Term(t) if t.value == TermValue::String("ok".into()) && (t.boost - 2.0).abs() < 1e-6
    ));

    // dis_max drops match_none and unwraps singleton
    let q = parse_query_dsl(
        r#"{ "dis_max": { "queries": [ { "match_none": {} }, { "term": { "tag": "a" } } ], "tie_breaker": 0.5 } }"#,
    )
    .unwrap();
    assert!(matches!(
        optimize_query(q, &stats),
        Query::Term(t) if t.value == TermValue::String("a".into()) && t.boost == 1.0
    ));

    // A boosted singleton stays: its boost is merged with those around it when scores are planned.
    let q = parse_query_dsl(
        r#"{ "dis_max": { "queries": [ { "match_none": {} }, { "term": { "tag": "a" } } ], "tie_breaker": 0.5, "boost": 1.5 } }"#,
    )
    .unwrap();
    assert!(matches!(
        optimize_query(q, &stats),
        Query::DisMax(d) if d.queries.len() == 1 && d.boost == 1.5
    ));

    // function_score drops functions with match_none filter and strips match_all filter
    let q = parse_query_dsl(
        r#"{
            "function_score": {
                "query": { "match_all": {} },
                "functions": [
                    { "filter": { "match_none": {} }, "weight": 5.0 },
                    { "filter": { "match_all": {} }, "weight": 2.0 }
                ]
            }
        }"#,
    )
    .unwrap();
    let Query::FunctionScore(opt) = optimize_query(q, &stats) else {
        panic!("expected FunctionScore");
    };
    assert_eq!(opt.functions.len(), 1);
    assert!(opt.functions[0].filter.is_none());
    assert_eq!(opt.functions[0].weight, Some(2.0));
}

#[test]
fn constant_score_boosting_and_dis_max_exact_scoring() {
    let seg = build_test_segment(&[
        TestDoc {
            title_terms: vec!["rust", "search"],
            body_terms: vec!["rust", "fast"],
            tag: "good",
            likes: Some(10.0),
            multi_scores: vec![],
            ts_millis: None,
            seq_no: Some(1),
        },
        TestDoc {
            title_terms: vec!["rust"],
            body_terms: vec!["engine"],
            tag: "spam",
            likes: Some(20.0),
            multi_scores: vec![],
            ts_millis: None,
            seq_no: Some(2),
        },
        TestDoc {
            title_terms: vec!["java"],
            body_terms: vec!["rust"],
            tag: "good",
            likes: Some(30.0),
            multi_scores: vec![],
            ts_millis: None,
            seq_no: Some(3),
        },
    ]);
    let sec = SecurityContext::unrestricted();

    // 1. constant_score assigns exact boost
    let cs = parse_query_dsl(
        r#"{ "constant_score": { "filter": { "term": { "tag": "good" } }, "boost": 4.25 } }"#,
    )
    .unwrap();
    let cs_scores = score_map(&cs, &seg, &sec);
    assert_eq!(cs_scores.len(), 2);
    assert_close(cs_scores[&0], 4.25, "constant_score doc 0");
    assert_close(cs_scores[&2], 4.25, "constant_score doc 2");

    // 2. boosting demotes negative matches by negative_boost
    let pos_q = parse_query_dsl(r#"{ "match": { "title": "rust" } }"#).unwrap();
    let pos_scores = score_map(&pos_q, &seg, &sec);
    let boost_q = parse_query_dsl(
        r#"{
            "boosting": {
                "positive": { "match": { "title": "rust" } },
                "negative": { "term": { "tag": "spam" } },
                "negative_boost": 0.25,
                "boost": 1.5
            }
        }"#,
    )
    .unwrap();
    let boost_scores = score_map(&boost_q, &seg, &sec);
    assert_close(
        boost_scores[&0],
        pos_scores[&0] * 1.5,
        "boosting positive only",
    );
    assert_close(
        boost_scores[&1],
        pos_scores[&1] * 0.25 * 1.5,
        "boosting demoted",
    );

    // 3. dis_max exact max + tie_breaker * sum_of_others
    let t_scores = score_map(
        &parse_query_dsl(r#"{ "match": { "title": "rust" } }"#).unwrap(),
        &seg,
        &sec,
    );
    let b_scores = score_map(
        &parse_query_dsl(r#"{ "match": { "body": "rust" } }"#).unwrap(),
        &seg,
        &sec,
    );
    let dm_q = parse_query_dsl(
        r#"{
            "dis_max": {
                "queries": [
                    { "match": { "title": "rust" } },
                    { "match": { "body": "rust" } }
                ],
                "tie_breaker": 0.3,
                "boost": 2.0
            }
        }"#,
    )
    .unwrap();
    let dm_scores = score_map(&dm_q, &seg, &sec);
    let s0_max = t_scores[&0].max(b_scores[&0]);
    let s0_min = t_scores[&0].min(b_scores[&0]);
    assert_close(
        dm_scores[&0],
        (s0_max + 0.3 * s0_min) * 2.0,
        "dis_max doc 0",
    );
    assert_close(dm_scores[&1], t_scores[&1] * 2.0, "dis_max doc 1");
    assert_close(dm_scores[&2], b_scores[&2] * 2.0, "dis_max doc 2");
}

#[test]
fn function_score_modes_max_boost_and_min_score() {
    let seg = build_test_segment(&[
        TestDoc {
            title_terms: vec!["rust"],
            body_terms: vec![],
            tag: "vip",
            likes: Some(10.0),
            multi_scores: vec![],
            ts_millis: None,
            seq_no: Some(1),
        },
        TestDoc {
            title_terms: vec!["rust"],
            body_terms: vec![],
            tag: "regular",
            likes: Some(10.0),
            multi_scores: vec![],
            ts_millis: None,
            seq_no: Some(2),
        },
    ]);
    let sec = SecurityContext::unrestricted();

    // score_mode=sum, boost_mode=replace, two matching functions on doc 0 (weight 3 + 5 = 8)
    let q = parse_query_dsl(
        r#"{
            "function_score": {
                "query": { "match_all": { "boost": 2.0 } },
                "score_mode": "sum",
                "boost_mode": "replace",
                "functions": [
                    { "filter": { "term": { "tag": "vip" } }, "weight": 3.0 },
                    { "filter": { "term": { "tag": "vip" } }, "weight": 5.0 }
                ]
            }
        }"#,
    )
    .unwrap();
    let scores = score_map(&q, &seg, &sec);
    assert_close(scores[&0], 8.0, "sum+replace matching");
    // Doc 1 matched no function -> factor is 1.0, so boost_mode=replace gives 1.0.
    assert_close(
        scores[&1],
        1.0,
        "no function matched combines 1.0 with replace",
    );

    // max_boost clamps combined function score; min_score excludes low-scoring docs.
    let q_clamped = parse_query_dsl(
        r#"{
            "function_score": {
                "query": { "match_all": { "boost": 1.0 } },
                "score_mode": "multiply",
                "boost_mode": "multiply",
                "max_boost": 4.0,
                "min_score": 2.5,
                "functions": [
                    { "filter": { "term": { "tag": "vip" } }, "weight": 3.0 },
                    { "filter": { "term": { "tag": "vip" } }, "weight": 5.0 }
                ]
            }
        }"#,
    )
    .unwrap();
    let clamped = score_map(&q_clamped, &seg, &sec);
    assert_eq!(clamped.len(), 1);
    assert_close(clamped[&0], 4.0, "max_boost clamped to 4.0");
}

#[test]
fn field_value_factor_all_ten_modifiers_and_missing_handling() {
    let cases = [
        (FieldValueFactorModifier::None, 12.0_f64),
        (FieldValueFactorModifier::Log, 12.0_f64.log10()),
        (FieldValueFactorModifier::Log1p, 13.0_f64.log10()),
        (FieldValueFactorModifier::Log2p, 14.0_f64.log10()),
        (FieldValueFactorModifier::Ln, 12.0_f64.ln()),
        (FieldValueFactorModifier::Ln1p, 13.0_f64.ln()),
        (FieldValueFactorModifier::Ln2p, 14.0_f64.ln()),
        (FieldValueFactorModifier::Square, 144.0_f64),
        (FieldValueFactorModifier::Sqrt, 12.0_f64.sqrt()),
        (FieldValueFactorModifier::Reciprocal, 1.0_f64 / 12.0_f64),
    ];
    for (modifier, expected) in cases {
        let got = apply_fvf_modifier(12.0, modifier);
        assert!(
            (got - expected).abs() < 1e-12,
            "modifier {modifier:?}: expected {expected}, got {got}"
        );
    }
    // Non-finite sanitization.
    assert_eq!(apply_fvf_modifier(0.0, FieldValueFactorModifier::Log), 0.0);
    assert_eq!(
        apply_fvf_modifier(-1.0, FieldValueFactorModifier::Sqrt),
        0.0
    );
    assert_eq!(
        apply_fvf_modifier(0.0, FieldValueFactorModifier::Reciprocal),
        0.0
    );

    let seg = build_test_segment(&[
        TestDoc {
            title_terms: vec![],
            body_terms: vec![],
            tag: "a",
            likes: Some(10.0),
            multi_scores: vec![],
            ts_millis: None,
            seq_no: None,
        },
        TestDoc {
            title_terms: vec![],
            body_terms: vec![],
            tag: "b",
            likes: None,
            multi_scores: vec![],
            ts_millis: None,
            seq_no: None,
        },
    ]);
    let sec = SecurityContext::unrestricted();
    let q = parse_query_dsl(
        r#"{
            "function_score": {
                "query": { "match_all": {} },
                "boost_mode": "replace",
                "field_value_factor": {
                    "field": "likes",
                    "factor": 2.0,
                    "modifier": "log1p",
                    "missing": 4.0
                }
            }
        }"#,
    )
    .unwrap();
    let scores = score_map(&q, &seg, &sec);
    assert_close(
        scores[&0],
        (2.0_f64 * 10.0 + 1.0).log10() as f32,
        "fvf doc 0",
    );
    assert_close(
        scores[&1],
        (2.0_f64 * 4.0 + 1.0).log10() as f32,
        "fvf missing doc 1",
    );
}

#[test]
fn decay_gauss_exp_linear_exact_parity_and_multi_value_modes() {
    // At distance <= offset, score is exactly 1.0.
    assert_eq!(eval_decay_score(3.0, DecayKind::Gauss, 10.0, 5.0, 0.5), 1.0);
    assert_eq!(eval_decay_score(3.0, DecayKind::Exp, 10.0, 5.0, 0.5), 1.0);
    assert_eq!(
        eval_decay_score(3.0, DecayKind::Linear, 10.0, 5.0, 0.5),
        1.0
    );

    // At distance == offset + scale, score is exactly `decay`.
    for decay in [0.25_f64, 0.5, 0.75] {
        for kind in [DecayKind::Gauss, DecayKind::Exp, DecayKind::Linear] {
            let got = eval_decay_score(15.0, kind, 10.0, 5.0, decay);
            assert!(
                (got - decay).abs() < 1e-12,
                "{kind:?} at offset+scale with decay={decay}: got {got}"
            );
        }
    }

    // Linear decays strictly to 0.0 beyond s = scale / (1 - decay).
    assert_eq!(
        eval_decay_score(26.0, DecayKind::Linear, 10.0, 5.0, 0.5),
        0.0
    );

    // Multi-value Doc Values modes.
    let seg = build_test_segment(&[TestDoc {
        title_terms: vec![],
        body_terms: vec![],
        tag: "mv",
        likes: None,
        multi_scores: vec![10.0, 30.0], // distances from origin 0 are 10 and 30
        ts_millis: Some(1_577_836_800_000 + 10 * 86_400_000), // 2020-01-11
        seq_no: None,
    }]);
    let sec = SecurityContext::unrestricted();

    for (mode_str, expected_dist) in [
        ("min", 10.0_f64),
        ("max", 30.0_f64),
        ("avg", 20.0_f64),
        ("sum", 40.0_f64),
    ] {
        let json = format!(
            r#"{{
                "function_score": {{
                    "boost_mode": "replace",
                    "gauss": {{
                        "multi_scores": {{ "origin": 0, "scale": 10, "decay": 0.5 }},
                        "multi_value_mode": "{mode_str}"
                    }}
                }}
            }}"#
        );
        let q = parse_query_dsl(&json).unwrap();
        let scores = score_map(&q, &seg, &sec);
        let expected = eval_decay_score(expected_dist, DecayKind::Gauss, 10.0, 0.0, 0.5) as f32;
        assert_close(scores[&0], expected, mode_str);
    }

    // Date field decay with ISO date origin and duration scale/offset.
    let date_q = parse_query_dsl(
        r#"{
            "function_score": {
                "boost_mode": "replace",
                "exp": {
                    "ts": {
                        "origin": "2020-01-01",
                        "scale": "10d",
                        "offset": "2d",
                        "decay": 0.5
                    }
                }
            }
        }"#,
    )
    .unwrap();
    let date_scores = score_map(&date_q, &seg, &sec);
    let expected_date = eval_decay_score(
        10.0 * 86_400_000.0,
        DecayKind::Exp,
        10.0 * 86_400_000.0,
        2.0 * 86_400_000.0,
        0.5,
    ) as f32;
    assert_close(date_scores[&0], expected_date, "date exp decay");
}

#[test]
fn random_score_is_deterministic_strictly_open_unit_interval_and_seed_sensitive() {
    for i in 0_u64..1000 {
        let s = random_score_hash(42, i);
        assert!(s > 0.0 && s < 1.0, "random_score out of (0, 1): {s}");
        assert_eq!(s, random_score_hash(42, i));
    }

    let docs: Vec<TestDoc> = (0..10)
        .map(|i| TestDoc {
            title_terms: vec!["a"],
            body_terms: vec![],
            tag: "r",
            likes: None,
            multi_scores: vec![],
            ts_millis: None,
            seq_no: Some(100 + i),
        })
        .collect();
    let seg = build_test_segment(&docs);
    let sec = SecurityContext::unrestricted();

    let q1 = parse_query_dsl(
        r#"{ "function_score": { "boost_mode": "replace", "random_score": { "seed": 123, "field": "seq_no" } } }"#,
    )
    .unwrap();
    let q2 = parse_query_dsl(
        r#"{ "function_score": { "boost_mode": "replace", "random_score": { "seed": 999, "field": "seq_no" } } }"#,
    )
    .unwrap();

    let run1 = score_map(&q1, &seg, &sec);
    let run2 = score_map(&q1, &seg, &sec);
    let other_seed = score_map(&q2, &seg, &sec);
    assert_eq!(
        run1, run2,
        "random_score must be deterministic across calls"
    );
    assert_ne!(run1, other_seed, "different seeds must change scores");
    for &s in run1.values() {
        assert!(s > 0.0 && s < 1.0, "score must be in (0, 1), got {s}");
    }
}

#[test]
fn security_context_fls_fails_closed_on_function_score_fields() {
    let seg = build_test_segment(&[
        TestDoc {
            title_terms: vec!["doc"],
            body_terms: vec![],
            tag: "a",
            likes: Some(100.0),
            multi_scores: vec![50.0],
            ts_millis: Some(1_000_000),
            seq_no: Some(777),
        },
        TestDoc {
            title_terms: vec!["doc"],
            body_terms: vec![],
            tag: "b",
            likes: Some(1.0),
            multi_scores: vec![0.0],
            ts_millis: Some(0),
            seq_no: Some(888),
        },
    ]);

    // Deny `likes`, `multi_scores`, and `seq_no` via FLS.
    let mut restricted = SecurityContext::unrestricted();
    restricted.fls = FlsPolicy::Include(vec!["title".to_owned(), "tag".to_owned()]);

    // field_value_factor on denied field falls back to `missing` (no leak of 100 vs 1).
    let fvf_q = parse_query_dsl(
        r#"{
            "function_score": {
                "boost_mode": "replace",
                "field_value_factor": { "field": "likes", "modifier": "none", "missing": 5.0 }
            }
        }"#,
    )
    .unwrap();
    let fvf_scores = score_map(&fvf_q, &seg, &restricted);
    assert_close(fvf_scores[&0], 5.0, "FLS fvf doc 0 fallback");
    assert_close(fvf_scores[&1], 5.0, "FLS fvf doc 1 fallback");

    // decay on denied field returns neutral 1.0 (no leak of 50 vs 0).
    let decay_q = parse_query_dsl(
        r#"{
            "function_score": {
                "boost_mode": "replace",
                "gauss": { "multi_scores": { "origin": 0, "scale": 10 } }
            }
        }"#,
    )
    .unwrap();
    let decay_scores = score_map(&decay_q, &seg, &restricted);
    assert_close(decay_scores[&0], 1.0, "FLS decay doc 0 neutral");
    assert_close(decay_scores[&1], 1.0, "FLS decay doc 1 neutral");

    // random_score on a denied field scores every document alike instead of hashing its value.
    let rs_q = parse_query_dsl(
        r#"{
            "function_score": {
                "boost_mode": "replace",
                "random_score": { "seed": 42, "field": "seq_no" }
            }
        }"#,
    )
    .unwrap();
    let rs_scores = score_map(&rs_q, &seg, &restricted);
    assert!((rs_scores[&0] - rs_scores[&1]).abs() < f32::EPSILON);
    let open_scores = score_map(&rs_q, &seg, &SecurityContext::unrestricted());
    assert!((open_scores[&0] - open_scores[&1]).abs() > f32::EPSILON);
    assert!((open_scores[&0] - rs_scores[&0]).abs() > f32::EPSILON);
}
