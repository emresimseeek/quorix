//! Comprehensive unit & integration tests for multi-field queries:
//! `multi_match` (all 6 modes), `combined_fields` (Lucene 10 BM25F), `common` terms queries,
//! wildcard field expansion, per-field boost parsing, and `SecurityContext` FLS enforcement.

#![deny(unsafe_code)]

use std::collections::BTreeMap;
use std::sync::Arc;

use quorix_analysis::AnalyzerRegistry;
use quorix_common::{FieldId, FlsPolicy, SecurityContext, SegmentUlid};
use quorix_index::{
    FieldBm25Stats, FieldInfoEntry, FieldInfosProto, IndexOptions, NormsWriter, PositionOccurrence,
    PositionsSectionWriter, PostingInput, PostingsSectionWriter, QsegReader, QsegSegmentReader,
    QsegWriter, SectionKind, TermDictSectionWriter, TermMeta, byte4_to_int, int_to_byte4,
};
use quorix_query::{
    Bm25Params, MultiMatchType, Query, QueryExecOptions, combined_fields_score_oracle_f64,
    compute_avgdl, execute_query_on_segment, expand_fields, parse_field_boost_spec,
    parse_query_dsl, wildcard_match,
};

fn ulid_from_seed(seed: u64) -> SegmentUlid {
    let mut bytes = [0u8; 16];
    bytes[..8].copy_from_slice(&seed.to_be_bytes());
    bytes[8..].copy_from_slice(&seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).to_be_bytes());
    SegmentUlid::from_bytes(bytes)
}

#[derive(Default)]
struct MultiFieldDoc {
    title: &'static str,
    title_exact: &'static str,
    body: &'static str,
    first_name: &'static str,
    last_name: &'static str,
    secret_note: &'static str,
}

fn tokenize_simple(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|s| !s.is_empty())
        .map(str::to_lowercase)
        .collect()
}

fn add_text_field_data(
    field_id: FieldId,
    texts: &[&str],
    with_positions: bool,
    postings_writer: &mut PostingsSectionWriter,
    positions_writer: &mut PositionsSectionWriter,
    td_writer: &mut TermDictSectionWriter,
    norms_writer: &mut NormsWriter,
) -> FieldBm25Stats {
    let doc_count_total = texts.len() as u32;
    let mut terms: BTreeMap<String, BTreeMap<u32, Vec<PositionOccurrence>>> = BTreeMap::new();
    let mut norm_bytes: Vec<u8> = Vec::with_capacity(texts.len());
    let mut doc_count = 0_u64;
    let mut sum_ttf = 0_u64;

    for (doc_id, text) in texts.iter().enumerate() {
        let doc_id = doc_id as u32;
        let toks = tokenize_simple(text);
        if toks.is_empty() {
            norm_bytes.push(0);
            continue;
        }
        doc_count += 1;
        sum_ttf += toks.len() as u64;
        norm_bytes.push(int_to_byte4(toks.len() as u32));
        for (pos, tok) in toks.into_iter().enumerate() {
            terms
                .entry(tok)
                .or_default()
                .entry(doc_id)
                .or_default()
                .push(PositionOccurrence::position_only(pos as u32));
        }
    }

    let mut td_entries: Vec<(Vec<u8>, TermMeta)> = Vec::new();
    let mut sum_df = 0_u64;
    for (term, doc_map) in &terms {
        let mut posting_inputs = Vec::with_capacity(doc_map.len());
        let mut pos_inputs: Vec<(u32, Vec<PositionOccurrence>)> = Vec::with_capacity(doc_map.len());
        for (&doc_id, occs) in doc_map {
            let mut sorted = occs.clone();
            sorted.sort_by_key(|o| o.position);
            let tf = sorted.len() as u32;
            posting_inputs.push(PostingInput::new(doc_id, tf, norm_bytes[doc_id as usize]));
            pos_inputs.push((doc_id, sorted));
        }
        sum_df += posting_inputs.len() as u64;
        let p_meta = postings_writer
            .write_term(&posting_inputs, true)
            .expect("write_term postings");
        let term_meta = if with_positions {
            let pos_meta = positions_writer
                .write_term(
                    IndexOptions::Positions,
                    pos_inputs.iter().map(|(d, v)| (*d, v.as_slice())),
                )
                .expect("write_term positions");
            TermMeta::from(&p_meta)
                .with_positions_meta(&pos_meta)
                .expect("with_positions_meta")
        } else {
            TermMeta::from(&p_meta)
        };
        td_entries.push((term.as_bytes().to_vec(), term_meta));
    }

    td_writer
        .write_field(
            field_id.as_u32(),
            u64::from(doc_count_total),
            td_entries.iter().map(|(k, m)| (k.as_slice(), *m)),
        )
        .expect("write_field");
    norms_writer
        .add_field(field_id, norm_bytes)
        .expect("add_field norms");

    FieldBm25Stats {
        field_id: field_id.as_u32(),
        doc_count,
        sum_total_term_freq: sum_ttf,
        sum_doc_freq: sum_df,
    }
}

fn build_multi_field_segment(docs: &[MultiFieldDoc]) -> QsegSegmentReader {
    let doc_count = docs.len() as u32;
    let ulid = ulid_from_seed(43_001);
    let mut qseg = QsegWriter::new(ulid, doc_count).expect("QsegWriter::new");

    let field_infos = FieldInfosProto {
        schema_version: 1,
        fields: vec![
            FieldInfoEntry {
                field_id: 0,
                name: "title".to_owned(),
                field_type: "text".to_owned(),
                multi_valued: false,
                indexed: true,
                doc_values: false,
                stored: false,
                norms: true,
                has_positions: true,
                has_offsets: false,
                analyzer: Some("standard".to_owned()),
                similarity: Some("BM25".to_owned()),
            },
            FieldInfoEntry {
                field_id: 1,
                name: "title_exact".to_owned(),
                field_type: "text".to_owned(),
                multi_valued: false,
                indexed: true,
                doc_values: false,
                stored: false,
                norms: true,
                has_positions: true,
                has_offsets: false,
                analyzer: Some("whitespace".to_owned()),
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
                has_positions: true,
                has_offsets: false,
                analyzer: Some("standard".to_owned()),
                similarity: Some("BM25".to_owned()),
            },
            FieldInfoEntry {
                field_id: 3,
                name: "first_name".to_owned(),
                field_type: "text".to_owned(),
                multi_valued: false,
                indexed: true,
                doc_values: false,
                stored: false,
                norms: true,
                has_positions: true,
                has_offsets: false,
                analyzer: Some("standard".to_owned()),
                similarity: Some("BM25".to_owned()),
            },
            FieldInfoEntry {
                field_id: 4,
                name: "last_name".to_owned(),
                field_type: "text".to_owned(),
                multi_valued: false,
                indexed: true,
                doc_values: false,
                stored: false,
                norms: true,
                has_positions: true,
                has_offsets: false,
                analyzer: Some("standard".to_owned()),
                similarity: Some("BM25".to_owned()),
            },
            FieldInfoEntry {
                field_id: 5,
                name: "secret_note".to_owned(),
                field_type: "text".to_owned(),
                multi_valued: false,
                indexed: true,
                doc_values: false,
                stored: false,
                norms: true,
                has_positions: true,
                has_offsets: false,
                analyzer: Some("standard".to_owned()),
                similarity: Some("BM25".to_owned()),
            },
            FieldInfoEntry {
                field_id: 6,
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
        ],
    };
    qseg.add_field_infos(&field_infos).expect("add_field_infos");

    let mut postings_writer = PostingsSectionWriter::new();
    let mut positions_writer = PositionsSectionWriter::new();
    let mut td_writer = TermDictSectionWriter::new();
    let mut norms_writer = NormsWriter::new(doc_count).expect("norms_writer");

    let titles: Vec<&str> = docs.iter().map(|d| d.title).collect();
    let title_exacts: Vec<&str> = docs.iter().map(|d| d.title_exact).collect();
    let bodies: Vec<&str> = docs.iter().map(|d| d.body).collect();
    let firsts: Vec<&str> = docs.iter().map(|d| d.first_name).collect();
    let lasts: Vec<&str> = docs.iter().map(|d| d.last_name).collect();
    let secrets: Vec<&str> = docs.iter().map(|d| d.secret_note).collect();

    let bm25_stats = vec![
        add_text_field_data(
            FieldId::new(0),
            &titles,
            true,
            &mut postings_writer,
            &mut positions_writer,
            &mut td_writer,
            &mut norms_writer,
        ),
        add_text_field_data(
            FieldId::new(1),
            &title_exacts,
            true,
            &mut postings_writer,
            &mut positions_writer,
            &mut td_writer,
            &mut norms_writer,
        ),
        add_text_field_data(
            FieldId::new(2),
            &bodies,
            true,
            &mut postings_writer,
            &mut positions_writer,
            &mut td_writer,
            &mut norms_writer,
        ),
        add_text_field_data(
            FieldId::new(3),
            &firsts,
            true,
            &mut postings_writer,
            &mut positions_writer,
            &mut td_writer,
            &mut norms_writer,
        ),
        add_text_field_data(
            FieldId::new(4),
            &lasts,
            true,
            &mut postings_writer,
            &mut positions_writer,
            &mut td_writer,
            &mut norms_writer,
        ),
        add_text_field_data(
            FieldId::new(5),
            &secrets,
            true,
            &mut postings_writer,
            &mut positions_writer,
            &mut td_writer,
            &mut norms_writer,
        ),
    ];

    let (td_bytes, _) = td_writer.finish().expect("td finish");
    let postings_bytes = postings_writer.finish();
    let positions_bytes = positions_writer.finish().expect("positions finish");

    qseg.add_section(SectionKind::TermDictFst, td_bytes)
        .expect("add td");
    qseg.add_section(SectionKind::Postings, postings_bytes)
        .expect("add postings");
    qseg.add_section(SectionKind::PositionsOffsets, positions_bytes)
        .expect("add positions");
    norms_writer.finish_into_qseg(&mut qseg).expect("add norms");
    qseg.set_field_stats(bm25_stats);

    let (bytes, _) = qseg.into_bytes().expect("into_bytes");
    let reader = Arc::new(QsegReader::open_bytes(bytes).expect("open_bytes"));
    QsegSegmentReader::from_qseg(reader, None, None).expect("from_qseg")
}

#[test]
fn parse_field_boost_spec_valid_and_invalid() {
    let f = parse_field_boost_spec("title").unwrap();
    assert_eq!(f.pattern, "title");
    assert!((f.boost - 1.0).abs() < 1e-6);

    let f = parse_field_boost_spec("title^3.5").unwrap();
    assert_eq!(f.pattern, "title");
    assert!((f.boost - 3.5).abs() < 1e-6);

    let f = parse_field_boost_spec("title*^0").unwrap();
    assert_eq!(f.pattern, "title*");
    assert!((f.boost - 0.0).abs() < 1e-6);

    for bad in [
        "",
        "^2",
        "title^",
        "title^-1",
        "title^NaN",
        "title^inf",
        "title^abc",
    ] {
        assert!(
            parse_field_boost_spec(bad).is_err(),
            "expected error for [{bad}]"
        );
    }
}

#[test]
fn wildcard_match_handles_globs_utf8_and_redos() {
    assert!(wildcard_match("*", "title"));
    assert!(wildcard_match("title*", "title"));
    assert!(wildcard_match("title*", "title_exact"));
    assert!(!wildcard_match("title*", "body"));
    assert!(wildcard_match("*_name", "first_name"));
    assert!(wildcard_match("şifre*", "şifre_alanı"));
    assert!(!wildcard_match("şifre*x", "şifre_alanı"));
    let pat = "a*a*a*a*a*a*a*a*b";
    let txt = "a".repeat(64);
    assert!(!wildcard_match(pat, &txt));
}

#[test]
fn dsl_parser_supports_all_three_query_types_and_validates() {
    let q = parse_query_dsl(
        r#"{
            "multi_match": {
                "query": "quick brown fox",
                "fields": ["title^3", "body*"],
                "type": "cross_fields",
                "tie_breaker": 0.3,
                "operator": "and",
                "minimum_should_match": "2",
                "slop": 2,
                "max_expansions": 25,
                "analyzer": "standard",
                "zero_terms_query": "all",
                "boost": 1.5
            }
        }"#,
    )
    .unwrap();
    let Query::MultiMatch(mm) = q else {
        panic!("expected MultiMatch");
    };
    assert_eq!(mm.query_type, MultiMatchType::CrossFields);
    assert_eq!(mm.fields, vec!["title^3", "body*"]);
    assert!((mm.tie_breaker - 0.3).abs() < 1e-6);
    assert_eq!(mm.slop, 2);
    assert_eq!(mm.max_expansions, 25);
    assert!((mm.boost - 1.5).abs() < 1e-6);

    // Invalid field boost rejected eagerly at parse time.
    assert!(parse_query_dsl(r#"{"multi_match": {"query": "x", "fields": ["title^-2"]}}"#).is_err());
    assert!(
        parse_query_dsl(r#"{"combined_fields": {"query": "x", "fields": ["title^bad"]}}"#).is_err()
    );
    assert!(parse_query_dsl(r#"{"multi_match": {"query": "x", "type": "bogus_mode"}}"#).is_err());

    let cf = parse_query_dsl(
        r#"{
            "combined_fields": {
                "query": "database systems",
                "fields": ["title^2", "body"],
                "operator": "or",
                "auto_generate_synonyms_phrase_query": false,
                "boost": 2.0
            }
        }"#,
    )
    .unwrap();
    let Query::CombinedFields(cf) = cf else {
        panic!("expected CombinedFields");
    };
    assert!(!cf.auto_generate_synonyms_phrase_query);
    assert!((cf.boost - 2.0).abs() < 1e-6);

    let common = parse_query_dsl(
        r#"{
            "common": {
                "body": {
                    "query": "the quick fox",
                    "cutoff_frequency": 0.5,
                    "low_freq_operator": "and",
                    "high_freq_operator": "or",
                    "minimum_should_match": { "low_freq": 1, "high_freq": "50%" },
                    "boost": 1.25
                }
            }
        }"#,
    )
    .unwrap();
    let Query::CommonTerms(ct) = common else {
        panic!("expected CommonTerms");
    };
    assert_eq!(ct.field, "body");
    assert!((ct.cutoff_frequency - 0.5).abs() < 1e-9);
    assert!(ct.minimum_should_match.is_some());
}

#[test]
fn expand_fields_wildcards_max_boost_empty_and_fls() {
    let seg = build_multi_field_segment(&[MultiFieldDoc {
        title: "rust search",
        title_exact: "rust search",
        body: "fast engine",
        secret_note: "classified",
        ..MultiFieldDoc::default()
    }]);
    let sec = SecurityContext::unrestricted();

    // Wildcard expansion + duplicate keeps max boost.
    let expanded = expand_fields(
        &[
            "title^3".to_owned(),
            "title*^1".to_owned(),
            "nope*".to_owned(),
        ],
        &[&seg],
        &sec,
    )
    .unwrap();
    assert_eq!(expanded.len(), 2);
    assert_eq!(expanded[0].name, "title");
    assert!((expanded[0].boost - 3.0).abs() < 1e-6);
    assert_eq!(expanded[1].name, "title_exact");
    assert!((expanded[1].boost - 1.0).abs() < 1e-6);

    // Unmatched wildcard returns empty cleanly.
    let empty = expand_fields(&["zzz*".to_owned()], &[&seg], &sec).unwrap();
    assert!(empty.is_empty());

    // Empty specs expands to all searchable text/keyword fields (excludes `price` long field).
    let all_searchable = expand_fields(&[], &[&seg], &sec).unwrap();
    let names: Vec<&str> = all_searchable.iter().map(|f| f.name.as_str()).collect();
    assert!(names.contains(&"title"));
    assert!(names.contains(&"body"));
    assert!(names.contains(&"secret_note"));
    assert!(!names.contains(&"price"));

    // FLS excludes `secret_note` from wildcard and empty-fields expansion.
    let mut fls_sec = SecurityContext::unrestricted();
    fls_sec.fls = FlsPolicy::Exclude(vec!["secret_*".to_owned()]);
    let fls_expanded = expand_fields(&[], &[&seg], &fls_sec).unwrap();
    assert!(fls_expanded.iter().all(|f| f.name != "secret_note"));
}

#[test]
fn multi_match_all_six_modes_execute_accurately() {
    let docs = vec![
        MultiFieldDoc {
            title: "rust search engine",
            title_exact: "Rust Search",
            body: "vectorized bm25 query",
            first_name: "john",
            last_name: "smith",
            secret_note: "top secret alpha",
        },
        MultiFieldDoc {
            title: "distributed database",
            title_exact: "Distributed DB",
            body: "rust search storage wal",
            first_name: "john",
            last_name: "doe",
            secret_note: "ordinary note",
        },
        MultiFieldDoc {
            title: "rust and search",
            title_exact: "Rust And Search",
            body: "unrelated text here",
            first_name: "alice",
            last_name: "smith",
            secret_note: "ordinary note",
        },
    ];
    let seg = build_multi_field_segment(&docs);
    let sec = SecurityContext::unrestricted();
    let analyzers = AnalyzerRegistry::with_builtins();
    let opts = QueryExecOptions::default();

    // 1. best_fields with field boost and tie_breaker.
    let q_best = parse_query_dsl(
        r#"{"multi_match": {"query": "rust search", "fields": ["title^3", "body"], "type": "best_fields", "tie_breaker": 0.0}}"#,
    )
    .unwrap();
    let res_best = execute_query_on_segment(&q_best, &seg, &sec, &analyzers, opts).unwrap();
    assert_eq!(res_best.hits.len(), 3);
    assert_eq!(res_best.hits[0].doc_id, 0);

    // Increasing tie_breaker raises doc 0 (which matches in both title AND body).
    let q_best_tb = parse_query_dsl(
        r#"{"multi_match": {"query": "rust search", "fields": ["title^3", "body"], "type": "best_fields", "tie_breaker": 0.5}}"#,
    )
    .unwrap();
    let res_best_tb = execute_query_on_segment(&q_best_tb, &seg, &sec, &analyzers, opts).unwrap();
    assert_eq!(res_best_tb.hits[0].doc_id, 0);
    // Doc 1 matches "rust search" only in body so tie_breaker does not add extra score for doc 1.
    let d0_no_tb = res_best.hits.iter().find(|h| h.doc_id == 0).unwrap().score;
    let d0_tb = res_best_tb
        .hits
        .iter()
        .find(|h| h.doc_id == 0)
        .unwrap()
        .score;
    assert!(d0_tb >= d0_no_tb);

    // 2. most_fields sums matching field scores.
    let q_most = parse_query_dsl(
        r#"{"multi_match": {"query": "rust search", "fields": ["title", "body"], "type": "most_fields"}}"#,
    )
    .unwrap();
    let res_most = execute_query_on_segment(&q_most, &seg, &sec, &analyzers, opts).unwrap();
    assert_eq!(res_most.hits.len(), 3);

    // 3. cross_fields with operator: AND matches doc 0 ("john" in first_name + "smith" in last_name)!
    let q_cross = parse_query_dsl(
        r#"{"multi_match": {"query": "john smith", "fields": ["first_name", "last_name"], "type": "cross_fields", "operator": "and"}}"#,
    )
    .unwrap();
    let res_cross = execute_query_on_segment(&q_cross, &seg, &sec, &analyzers, opts).unwrap();
    assert_eq!(res_cross.hits.len(), 1);
    assert_eq!(res_cross.hits[0].doc_id, 0);

    // Contrast: best_fields with operator: AND matches zero docs because neither field alone has both terms.
    let q_best_and = parse_query_dsl(
        r#"{"multi_match": {"query": "john smith", "fields": ["first_name", "last_name"], "type": "best_fields", "operator": "and"}}"#,
    )
    .unwrap();
    let res_best_and = execute_query_on_segment(&q_best_and, &seg, &sec, &analyzers, opts).unwrap();
    assert!(res_best_and.hits.is_empty());

    // 4. phrase (exact & slop).
    let q_phrase = parse_query_dsl(
        r#"{"multi_match": {"query": "rust search", "fields": ["title", "body"], "type": "phrase"}}"#,
    )
    .unwrap();
    let res_phrase = execute_query_on_segment(&q_phrase, &seg, &sec, &analyzers, opts).unwrap();
    let ids: Vec<u32> = res_phrase.hits.iter().map(|h| h.doc_id).collect();
    assert_eq!(ids.len(), 2);
    assert!(ids.contains(&0) && ids.contains(&1));

    let q_phrase_slop = parse_query_dsl(
        r#"{"multi_match": {"query": "rust search", "fields": ["title", "body"], "type": "phrase", "slop": 1}}"#,
    )
    .unwrap();
    let res_phrase_slop =
        execute_query_on_segment(&q_phrase_slop, &seg, &sec, &analyzers, opts).unwrap();
    assert_eq!(res_phrase_slop.hits.len(), 3);

    // 5. phrase_prefix.
    let q_pp = parse_query_dsl(
        r#"{"multi_match": {"query": "rust sea", "fields": ["title", "body"], "type": "phrase_prefix"}}"#,
    )
    .unwrap();
    let res_pp = execute_query_on_segment(&q_pp, &seg, &sec, &analyzers, opts).unwrap();
    assert_eq!(res_pp.hits.len(), 2);

    // 6. bool_prefix.
    let q_bp = parse_query_dsl(
        r#"{"multi_match": {"query": "rust eng", "fields": ["title", "body"], "type": "bool_prefix", "operator": "and"}}"#,
    )
    .unwrap();
    let res_bp = execute_query_on_segment(&q_bp, &seg, &sec, &analyzers, opts).unwrap();
    assert_eq!(res_bp.hits.len(), 1);
    assert_eq!(res_bp.hits[0].doc_id, 0);

    // FLS hides `secret_note` from wildcard `multi_match`.
    let mut fls_sec = SecurityContext::unrestricted();
    fls_sec.fls = FlsPolicy::Exclude(vec!["secret_note".to_owned()]);
    let q_secret =
        parse_query_dsl(r#"{"multi_match": {"query": "top secret alpha", "fields": ["*"]}}"#)
            .unwrap();
    assert_eq!(
        execute_query_on_segment(&q_secret, &seg, &sec, &analyzers, opts)
            .unwrap()
            .hits
            .len(),
        1
    );
    assert!(
        execute_query_on_segment(&q_secret, &seg, &fls_sec, &analyzers, opts)
            .unwrap()
            .hits
            .is_empty()
    );
}

#[test]
fn combined_fields_bm25f_matches_reference_oracle() {
    let docs = vec![
        MultiFieldDoc {
            title: "rust search",
            body: "rust rust fast",
            ..MultiFieldDoc::default()
        },
        MultiFieldDoc {
            title: "database",
            body: "query storage index",
            ..MultiFieldDoc::default()
        },
        MultiFieldDoc {
            title: "engine",
            body: "rust vector hnsw",
            ..MultiFieldDoc::default()
        },
    ];
    let seg = build_multi_field_segment(&docs);
    let sec = SecurityContext::unrestricted();
    let analyzers = AnalyzerRegistry::with_builtins();
    let bm25 = Bm25Params::default();
    let opts = QueryExecOptions {
        bm25,
        enable_cbo: true,
        knn_checked: false,
    };

    let q = parse_query_dsl(
        r#"{"combined_fields": {"query": "rust", "fields": ["title^2", "body"], "boost": 1.5}}"#,
    )
    .unwrap();
    let res = execute_query_on_segment(&q, &seg, &sec, &analyzers, opts).unwrap();
    assert_eq!(res.hits.len(), 2);
    assert_eq!(res.hits[0].doc_id, 0);

    // Compute exact reference BM25F oracle for doc 0:
    // title lengths: [2, 1, 1] -> sum_ttf = 4, doc_count = 3
    // body  lengths: [3, 3, 3] -> sum_ttf = 9, doc_count = 3
    let avgdl_title = compute_avgdl(4, 3);
    let avgdl_body = compute_avgdl(9, 3);
    let w_title = 2.0_f64;
    let w_body = 1.0_f64;
    let pseudo_avgdl = w_title * avgdl_title + w_body * avgdl_body;
    // doc 0: tf_title=1, tf_body=2 -> pseudo_tf = 2*1 + 1*2 = 4.0
    let dl_title_0 = f64::from(byte4_to_int(int_to_byte4(2)));
    let dl_body_0 = f64::from(byte4_to_int(int_to_byte4(3)));
    let pseudo_dl_0 = w_title * dl_title_0 + w_body * dl_body_0;
    // combined_df = max(df_title=1, df_body=2) = 2
    let expected =
        combined_fields_score_oracle_f64(bm25, 3, 2, 4.0, pseudo_dl_0, pseudo_avgdl, 1.5);
    let actual = f64::from(res.hits[0].score);
    assert!(
        (actual - expected).abs() < 1e-5,
        "BM25F mismatch: actual={actual}, expected={expected}"
    );
}

#[test]
fn common_terms_partitions_low_and_high_frequency_terms() {
    // 5 docs: "the" appears in all 5 (df=5, rel=1.0); "rare" appears in 1 (df=1, rel=0.2);
    // "scarce" appears in 2 (df=2, rel=0.4).
    let docs = vec![
        MultiFieldDoc {
            body: "the rare scarce alpha",
            ..MultiFieldDoc::default()
        },
        MultiFieldDoc {
            body: "the scarce beta",
            ..MultiFieldDoc::default()
        },
        MultiFieldDoc {
            body: "the gamma",
            ..MultiFieldDoc::default()
        },
        MultiFieldDoc {
            body: "the delta",
            ..MultiFieldDoc::default()
        },
        MultiFieldDoc {
            body: "the epsilon",
            ..MultiFieldDoc::default()
        },
    ];
    let seg = build_multi_field_segment(&docs);
    let sec = SecurityContext::unrestricted();
    let analyzers = AnalyzerRegistry::with_builtins();
    let opts = QueryExecOptions::default();

    // Fractional cutoff 0.3: "rare" (df/5 = 0.2 <= 0.3) is low-freq (MUST); "the" (1.0 > 0.3) is high-freq (SHOULD).
    let q_rel =
        parse_query_dsl(r#"{"common": {"body": {"query": "the rare", "cutoff_frequency": 0.3}}}"#)
            .unwrap();
    let res_rel = execute_query_on_segment(&q_rel, &seg, &sec, &analyzers, opts).unwrap();
    assert_eq!(res_rel.hits.len(), 1);
    assert_eq!(res_rel.hits[0].doc_id, 0);

    // Absolute integer cutoff 2: "rare" (1 <= 2) & "scarce" (2 <= 2) are low-freq; with
    // low_freq_operator: "and", ONLY doc 0 (has both rare & scarce) matches.
    let q_abs = parse_query_dsl(
        r#"{"common": {"body": {"query": "the rare scarce", "cutoff_frequency": 2, "low_freq_operator": "and"}}}"#,
    )
    .unwrap();
    let res_abs = execute_query_on_segment(&q_abs, &seg, &sec, &analyzers, opts).unwrap();
    assert_eq!(res_abs.hits.len(), 1);
    assert_eq!(res_abs.hits[0].doc_id, 0);

    // All-high-freq fallback: cutoff 0.05 puts "the" in high-freq only -> matches all 5 docs.
    let q_all_high =
        parse_query_dsl(r#"{"common": {"body": {"query": "the", "cutoff_frequency": 0.05}}}"#)
            .unwrap();
    let res_all_high = execute_query_on_segment(&q_all_high, &seg, &sec, &analyzers, opts).unwrap();
    assert_eq!(res_all_high.hits.len(), 5);
}
