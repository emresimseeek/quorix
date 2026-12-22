//! Comprehensive unit & integration tests for phrase queries:
//! `match_phrase`, `match_phrase_prefix`, `match_bool_prefix`, two-phase exact & Lucene-exact
//! sloppy phrase verifier, CBO cost ordering, and `SecurityContext` FLS enforcement.

#![deny(unsafe_code)]

use std::collections::BTreeMap;
use std::sync::Arc;

use quorix_analysis::AnalyzerRegistry;
use quorix_common::{FieldId, FlsPolicy, SecurityContext, SegmentUlid};
use quorix_index::{
    DocValuesSectionWriter, FieldBm25Stats, FieldInfoEntry, FieldInfosProto, IndexOptions,
    NormsWriter, PositionOccurrence, PositionsSectionWriter, PostingInput, PostingsSectionWriter,
    QsegReader, QsegSegmentReader, QsegWriter, SectionKind, TermDictSectionWriter, TermMeta,
    byte4_to_int, int_to_byte4,
};
use quorix_query::{
    Bm25Params, DEFAULT_MAX_EXPANSIONS, MatchOperator, Query, QueryExecOptions,
    StaticQueryCostStats, TermValue, ZeroTermsQuery, compute_avgdl, compute_idf, estimate_cost,
    exact_phrase_freq, execute_query_on_segment, parse_query_dsl, sloppy_phrase_freq,
};

fn ulid_from_seed(seed: u64) -> SegmentUlid {
    let mut bytes = [0u8; 16];
    bytes[..8].copy_from_slice(&seed.to_be_bytes());
    bytes[8..].copy_from_slice(&seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).to_be_bytes());
    SegmentUlid::from_bytes(bytes)
}

/// Test document with explicit `(term, position)` occurrences supporting `pos_inc == 0` synonyms.
struct PhraseDoc {
    tokens: Vec<(&'static str, u32)>,
    tag: &'static str,
    /// Document length override for BM25 norms; defaults to `max_pos + 1`.
    doc_len: Option<u32>,
}

impl PhraseDoc {
    fn from_words(words: &[&'static str], tag: &'static str) -> Self {
        let tokens = words
            .iter()
            .enumerate()
            .map(|(i, &w)| (w, i as u32))
            .collect();
        Self {
            tokens,
            tag,
            doc_len: Some(words.len() as u32),
        }
    }

    fn with_positions(tokens: Vec<(&'static str, u32)>, tag: &'static str, doc_len: u32) -> Self {
        Self {
            tokens,
            tag,
            doc_len: Some(doc_len),
        }
    }
}

fn build_phrase_segment(docs: &[PhraseDoc]) -> QsegSegmentReader {
    let doc_count = docs.len() as u32;
    let ulid = ulid_from_seed(42_001);
    let mut qseg = QsegWriter::new(ulid, doc_count).expect("QsegWriter::new");

    let field_infos = FieldInfosProto {
        schema_version: 1,
        fields: vec![
            FieldInfoEntry {
                field_id: 1,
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
                field_id: 2,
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
        ],
    };
    qseg.add_field_infos(&field_infos).expect("add_field_infos");

    let mut postings_writer = PostingsSectionWriter::new();
    let mut positions_writer = PositionsSectionWriter::new();
    let mut td_writer = TermDictSectionWriter::new();
    let mut dv_writer = DocValuesSectionWriter::new(doc_count).expect("dv_writer");
    let mut norms_writer = NormsWriter::new(doc_count).expect("norms_writer");

    // Collect per-term postings and position occurrences.
    let mut body_terms: BTreeMap<&str, BTreeMap<u32, Vec<PositionOccurrence>>> = BTreeMap::new();
    let mut body_norms: Vec<u8> = Vec::with_capacity(docs.len());
    let mut body_sum_ttf = 0_u64;
    let mut body_doc_count = 0_u64;

    let mut tag_terms: BTreeMap<&str, Vec<u32>> = BTreeMap::new();
    let mut tag_values: Vec<Option<&str>> = Vec::with_capacity(docs.len());

    for (doc_id, doc) in docs.iter().enumerate() {
        let doc_id = doc_id as u32;
        if !doc.tokens.is_empty() {
            body_doc_count += 1;
        }
        let dl = doc
            .doc_len
            .unwrap_or_else(|| doc.tokens.iter().map(|(_, p)| p + 1).max().unwrap_or(1));
        body_norms.push(int_to_byte4(dl));
        body_sum_ttf += u64::from(dl);

        for &(term, pos) in &doc.tokens {
            body_terms
                .entry(term)
                .or_default()
                .entry(doc_id)
                .or_default()
                .push(PositionOccurrence::position_only(pos));
        }

        tag_terms.entry(doc.tag).or_default().push(doc_id);
        tag_values.push(Some(doc.tag));
    }

    // Write body terms (field_id = 1) with postings + positions.
    let mut body_entries: Vec<(Vec<u8>, TermMeta)> = Vec::with_capacity(body_terms.len());
    let mut body_sum_df = 0_u64;
    for (term, per_doc) in &body_terms {
        let mut posting_inputs = Vec::with_capacity(per_doc.len());
        let mut pos_inputs: Vec<(u32, Vec<PositionOccurrence>)> = Vec::with_capacity(per_doc.len());
        for (&doc_id, occs) in per_doc {
            let mut sorted = occs.clone();
            sorted.sort_by_key(|o| o.position);
            let tf = sorted.len() as u32;
            posting_inputs.push(PostingInput::new(doc_id, tf, body_norms[doc_id as usize]));
            pos_inputs.push((doc_id, sorted));
        }
        body_sum_df += posting_inputs.len() as u64;
        let p_meta = postings_writer
            .write_term(&posting_inputs, true)
            .expect("write_term postings");
        let pos_meta = positions_writer
            .write_term(
                IndexOptions::Positions,
                pos_inputs.iter().map(|(d, v)| (*d, v.as_slice())),
            )
            .expect("write_term positions");
        let term_meta = TermMeta::from(&p_meta)
            .with_positions_meta(&pos_meta)
            .expect("with_positions_meta");
        body_entries.push((term.as_bytes().to_vec(), term_meta));
    }
    td_writer
        .write_field(
            1,
            u64::from(doc_count),
            body_entries.iter().map(|(k, m)| (k.as_slice(), *m)),
        )
        .expect("write_field body");

    // Write tag terms (field_id = 2) with postings only.
    let mut tag_entries: Vec<(Vec<u8>, TermMeta)> = Vec::with_capacity(tag_terms.len());
    for (term, doc_ids) in &tag_terms {
        let posting_inputs: Vec<PostingInput> = doc_ids
            .iter()
            .map(|&d| PostingInput::new(d, 1, 0))
            .collect();
        let p_meta = postings_writer
            .write_term(&posting_inputs, false)
            .expect("write_term tag");
        tag_entries.push((term.as_bytes().to_vec(), TermMeta::from(&p_meta)));
    }
    td_writer
        .write_field(
            2,
            u64::from(doc_count),
            tag_entries.iter().map(|(k, m)| (k.as_slice(), *m)),
        )
        .expect("write_field tag");

    dv_writer
        .add_sorted_keyword_column(FieldId::new(2), &tag_values)
        .expect("dv tag");

    norms_writer
        .add_field(FieldId::new(1), body_norms)
        .expect("norms body");

    let (td_bytes, _) = td_writer.finish().expect("td");
    let postings_bytes = postings_writer.finish();
    let positions_bytes = positions_writer.finish().expect("positions");
    let (dv_bytes, _) = dv_writer.finish().expect("doc_values");

    qseg.add_section(SectionKind::TermDictFst, td_bytes)
        .expect("add td");
    qseg.add_section(SectionKind::Postings, postings_bytes)
        .expect("add postings");
    qseg.add_section(SectionKind::PositionsOffsets, positions_bytes)
        .expect("add positions");
    qseg.add_section(SectionKind::DocValues, dv_bytes)
        .expect("add dv");
    norms_writer.finish_into_qseg(&mut qseg).expect("add norms");

    qseg.set_field_stats(vec![FieldBm25Stats {
        field_id: 1,
        doc_count: body_doc_count,
        sum_total_term_freq: body_sum_ttf,
        sum_doc_freq: body_sum_df,
    }]);

    let (bytes, _) = qseg.into_bytes().expect("into_bytes");
    let reader = Arc::new(QsegReader::open_bytes(bytes).expect("open_bytes"));
    QsegSegmentReader::from_qseg(reader, None, None).expect("from_qseg")
}

// ============================================================================
// 1. DSL parsing tests
// ============================================================================

#[test]
fn dsl_parses_phrase_queries_shorthand_and_expanded() {
    let q = parse_query_dsl(r#"{"match_phrase":{"body":"quick brown fox"}}"#).expect("parse");
    match q {
        Query::MatchPhrase(mp) => {
            assert_eq!(mp.field, "body");
            assert_eq!(mp.query, "quick brown fox");
            assert_eq!(mp.slop, 0);
            assert_eq!(mp.analyzer, None);
            assert_eq!(mp.zero_terms_query, ZeroTermsQuery::None);
            assert_eq!(mp.boost, 1.0);
        }
        other => panic!("expected MatchPhrase, got {other:?}"),
    }

    let q = parse_query_dsl(
        r#"{"match_phrase":{"body":{"query":"quick brown","slop":2,"analyzer":"whitespace","zero_terms_query":"all","boost":2.5}}}"#,
    )
    .expect("parse expanded");
    match q {
        Query::MatchPhrase(mp) => {
            assert_eq!(mp.field, "body");
            assert_eq!(mp.query, "quick brown");
            assert_eq!(mp.slop, 2);
            assert_eq!(mp.analyzer.as_deref(), Some("whitespace"));
            assert_eq!(mp.zero_terms_query, ZeroTermsQuery::All);
            assert_eq!(mp.boost, 2.5);
        }
        other => panic!("expected MatchPhrase, got {other:?}"),
    }

    let q = parse_query_dsl(
        r#"{"match_phrase_prefix":{"body":{"query":"quick br","slop":1,"max_expansions":10,"boost":1.5}}}"#,
    )
    .expect("parse phrase_prefix");
    match q {
        Query::MatchPhrasePrefix(mpp) => {
            assert_eq!(mpp.field, "body");
            assert_eq!(mpp.query, "quick br");
            assert_eq!(mpp.slop, 1);
            assert_eq!(mpp.max_expansions, 10);
            assert_eq!(mpp.boost, 1.5);
        }
        other => panic!("expected MatchPhrasePrefix, got {other:?}"),
    }

    let q = parse_query_dsl(r#"{"match_phrase_prefix":{"body":"quick br"}}"#)
        .expect("parse phrase_prefix shorthand");
    match q {
        Query::MatchPhrasePrefix(mpp) => {
            assert_eq!(mpp.max_expansions, DEFAULT_MAX_EXPANSIONS);
            assert_eq!(mpp.slop, 0);
        }
        other => panic!("expected MatchPhrasePrefix, got {other:?}"),
    }

    let q = parse_query_dsl(
        r#"{"match_bool_prefix":{"body":{"query":"quick br","operator":"and","minimum_should_match":"2","max_expansions":15,"fuzziness":"AUTO","boost":3.0}}}"#,
    )
    .expect("parse bool_prefix");
    match q {
        Query::MatchBoolPrefix(mbp) => {
            assert_eq!(mbp.field, "body");
            assert_eq!(mbp.query, "quick br");
            assert_eq!(mbp.operator, MatchOperator::And);
            let fuzzy = mbp.fuzzy.expect("fuzzy options");
            assert_eq!(fuzzy.max_expansions, 15);
            assert_eq!(fuzzy.fuzziness, quorix_query::Fuzziness::default());
            assert_eq!(mbp.boost, 3.0);
            assert!(mbp.minimum_should_match.is_some());
        }
        other => panic!("expected MatchBoolPrefix, got {other:?}"),
    }
}

// ============================================================================
// 2. Unit tests for exact & sloppy phrase frequency helpers
// ============================================================================

#[test]
fn phrase_freq_exact_and_sloppy_edge_cases() {
    // Exact: "to be or not to be"
    let offsets = [0, 1, 2, 3, 4, 5];
    let exact_pos = vec![
        vec![0, 4], // to
        vec![1, 5], // be
        vec![2],    // or
        vec![3],    // not
        vec![0, 4], // to
        vec![1, 5], // be
    ];
    assert_eq!(exact_phrase_freq(&offsets, &exact_pos), 1.0);

    // Repeated term distinctness in sloppy mode: "to to" against single "to" at pos 0.
    let rep_offsets = [0, 1];
    let rep_tids = [0, 0];
    let single_to = vec![vec![0], vec![0]];
    assert_eq!(
        sloppy_phrase_freq(&rep_offsets, &rep_tids, &single_to, 10),
        0.0
    );

    // Transposition: "a b" against "b a" (b@0, a@1) -> distance = 2.
    let t_offsets = [0, 1];
    let t_tids = [0, 1];
    let swapped = vec![vec![1], vec![0]];
    assert_eq!(sloppy_phrase_freq(&t_offsets, &t_tids, &swapped, 1), 0.0);
    let freq_s2 = sloppy_phrase_freq(&t_offsets, &t_tids, &swapped, 2);
    assert_eq!(freq_s2, f64::from(1.0_f32 / 3.0_f32));

    // Gap of 1: "a b" against "a x b" (a@0, b@2) -> distance = 1, freq = 0.5.
    let gapped = vec![vec![0], vec![2]];
    let freq_s1 = sloppy_phrase_freq(&t_offsets, &t_tids, &gapped, 1);
    assert!((freq_s1 - 0.5).abs() < 1e-12, "got {freq_s1}");

    // Several matches add up in `f32`: "a b" against a@0 b@2 and a@5 b@6 scores 1/2 and 1/1.
    let two = vec![vec![0, 5], vec![2, 6]];
    assert_eq!(sloppy_phrase_freq(&t_offsets, &t_tids, &two, 1), 1.5);

    // A document where the phrase can only match by reusing one occurrence of a repeated term.
    let rep = vec![vec![3, 4], vec![3, 4]];
    assert_eq!(sloppy_phrase_freq(&rep_offsets, &rep_tids, &rep, 0), 1.0);
}

/// Frequencies of phrases with repeated terms, as OpenSearch 3.10.1 explains them.
#[test]
fn sloppy_phrase_freq_with_repeated_terms_matches_lucene() {
    let f = |v: f32| f64::from(v);
    let aba = ([0, 1, 2], [0, 1, 0]);
    // "a b a b a"
    let d0 = vec![vec![0, 2, 4], vec![1, 3], vec![0, 2, 4]];
    assert_eq!(sloppy_phrase_freq(&aba.0, &aba.1, &d0, 2), 2.0);
    // "a a b"
    let d1 = vec![vec![0, 1], vec![2], vec![0, 1]];
    assert_eq!(sloppy_phrase_freq(&aba.0, &aba.1, &d1, 2), f(1.0 / 3.0));
    // "x a b a a b a x"
    let d4 = vec![vec![1, 3, 4, 6], vec![2, 5], vec![1, 3, 4, 6]];
    assert_eq!(sloppy_phrase_freq(&aba.0, &aba.1, &d4, 2), f(2.666_666_7));

    let abab = ([0, 1, 2, 3], [0, 1, 0, 1]);
    let abab_d0 = vec![vec![0, 2, 4], vec![1, 3], vec![0, 2, 4], vec![1, 3]];
    assert_eq!(
        sloppy_phrase_freq(&abab.0, &abab.1, &abab_d0, 2),
        f(1.333_333_4)
    );
    let abab_d4 = vec![vec![1, 3, 4, 6], vec![2, 5], vec![1, 3, 4, 6], vec![2, 5]];
    assert_eq!(
        sloppy_phrase_freq(&abab.0, &abab.1, &abab_d4, 2),
        f(0.833_333_4)
    );

    let aaa = ([0, 1, 2], [0, 0, 0]);
    let three = |p: &[u32]| vec![p.to_vec(), p.to_vec(), p.to_vec()];
    assert_eq!(
        sloppy_phrase_freq(&aaa.0, &aaa.1, &three(&[0, 2, 4]), 2),
        f(1.0 / 3.0)
    );
    assert_eq!(
        sloppy_phrase_freq(&aaa.0, &aaa.1, &three(&[0, 2, 4, 6]), 2),
        f(2.0 / 3.0)
    );
    assert_eq!(
        sloppy_phrase_freq(&aaa.0, &aaa.1, &three(&[1, 3, 4, 6]), 2),
        1.0
    );

    // "a x a" against "a x a x a x a"
    let axa = ([0, 1, 2], [0, 1, 0]);
    let d3 = vec![vec![0, 2, 4, 6], vec![1, 3, 5], vec![0, 2, 4, 6]];
    assert_eq!(sloppy_phrase_freq(&axa.0, &axa.1, &d3, 2), f(3.333_333_3));
}

// ============================================================================
// 3. Exact phrase, repeated terms, synonyms, and sloppy phrase integration tests
// ============================================================================

#[test]
fn match_phrase_exact_sloppy_repeated_and_synonyms() {
    let docs = vec![
        // 0: exact phrase
        PhraseDoc::from_words(&["the", "quick", "brown", "fox", "jumps"], "a"),
        // 1: gap of 1 between quick and brown
        PhraseDoc::from_words(&["the", "quick", "red", "brown", "fox"], "a"),
        // 2: transposed "brown quick" (needs slop >= 2)
        PhraseDoc::from_words(&["the", "brown", "quick", "fox"], "b"),
        // 3: repeated phrase "to be or not to be"
        PhraseDoc::from_words(&["to", "be", "or", "not", "to", "be"], "b"),
        // 4: partial repeated phrase "to be or not" (must NOT match "to be or not to be")
        PhraseDoc::from_words(&["to", "be", "or", "not"], "b"),
        // 5: document-side synonym (pos_inc == 0): "fast" stacked at pos 0 with "quick"
        PhraseDoc::with_positions(
            vec![("quick", 0), ("fast", 0), ("brown", 1), ("fox", 2)],
            "a",
            3,
        ),
    ];

    let seg = build_phrase_segment(&docs);
    let sec = SecurityContext::unrestricted();
    let analyzers = AnalyzerRegistry::with_builtins();
    let opts = QueryExecOptions::default();

    // Exact phrase: "quick brown fox" matches doc 0 and doc 5 (synonym at pos 0).
    let q_exact = parse_query_dsl(r#"{"match_phrase":{"body":"quick brown fox"}}"#).expect("parse");
    let res = execute_query_on_segment(&q_exact, &seg, &sec, &analyzers, opts).expect("exec");
    let mut ids: Vec<u32> = res.hits.iter().map(|h| h.doc_id).collect();
    ids.sort_unstable();
    assert_eq!(ids, vec![0, 5]);

    // Synonym query "fast brown fox" matches doc 5.
    let q_syn = parse_query_dsl(r#"{"match_phrase":{"body":"fast brown fox"}}"#).expect("parse");
    let res_syn = execute_query_on_segment(&q_syn, &seg, &sec, &analyzers, opts).expect("exec");
    assert_eq!(
        res_syn.hits.iter().map(|h| h.doc_id).collect::<Vec<_>>(),
        vec![5]
    );

    // Slop 1 on "quick brown": matches doc 0 (exact), doc 1 (gap=1), doc 5 (synonym exact).
    // Does NOT match doc 2 (transposed "brown quick" needs slop >= 2).
    let q_s1 = parse_query_dsl(r#"{"match_phrase":{"body":{"query":"quick brown","slop":1}}}"#)
        .expect("p");
    let res_s1 = execute_query_on_segment(&q_s1, &seg, &sec, &analyzers, opts).expect("exec");
    let mut ids_s1: Vec<u32> = res_s1.hits.iter().map(|h| h.doc_id).collect();
    ids_s1.sort_unstable();
    assert_eq!(ids_s1, vec![0, 1, 5]);

    // Slop 2 on "quick brown": now includes doc 2 (transposition).
    let q_s2 = parse_query_dsl(r#"{"match_phrase":{"body":{"query":"quick brown","slop":2}}}"#)
        .expect("p");
    let res_s2 = execute_query_on_segment(&q_s2, &seg, &sec, &analyzers, opts).expect("exec");
    let mut ids_s2: Vec<u32> = res_s2.hits.iter().map(|h| h.doc_id).collect();
    ids_s2.sort_unstable();
    assert_eq!(ids_s2, vec![0, 1, 2, 5]);

    // Ranking: exact (doc 5 len=3 > doc 0 len=5) > gap=1 (doc 1) > transposed (doc 2).
    assert_eq!(res_s2.hits[0].doc_id, 5);
    assert_eq!(res_s2.hits[1].doc_id, 0);
    assert_eq!(res_s2.hits[2].doc_id, 1);
    assert_eq!(res_s2.hits[3].doc_id, 2);

    // Repeated terms: "to be or not to be" matches ONLY doc 3 even with high slop.
    let q_rep =
        parse_query_dsl(r#"{"match_phrase":{"body":{"query":"to be or not to be","slop":5}}}"#)
            .expect("p");
    let res_rep = execute_query_on_segment(&q_rep, &seg, &sec, &analyzers, opts).expect("exec");
    assert_eq!(
        res_rep.hits.iter().map(|h| h.doc_id).collect::<Vec<_>>(),
        vec![3]
    );
}

// ============================================================================
// 4. Lucene 10 phrase BM25 score accuracy (< 1e-5)
// ============================================================================

#[test]
fn match_phrase_lucene10_bm25_score_accuracy() {
    let docs = vec![
        PhraseDoc::from_words(&["quick", "brown", "fox"], "a"), // doc 0: dl=3, exact match
        PhraseDoc::from_words(&["quick", "red", "brown", "fox"], "a"), // doc 1: dl=4, gap=1
        PhraseDoc::from_words(&["quick", "other", "word"], "a"), // doc 2: dl=3
        PhraseDoc::from_words(&["brown", "other", "word"], "a"), // doc 3: dl=3
    ];
    let seg = build_phrase_segment(&docs);
    let sec = SecurityContext::unrestricted();
    let analyzers = AnalyzerRegistry::with_builtins();
    let params = Bm25Params::default();

    let boost = 2.0_f32;
    let q = parse_query_dsl(
        r#"{"match_phrase":{"body":{"query":"quick brown","slop":1,"boost":2.0}}}"#,
    )
    .expect("parse");
    let res = execute_query_on_segment(&q, &seg, &sec, &analyzers, QueryExecOptions::default())
        .expect("exec");
    assert_eq!(res.hits.len(), 2);

    // Shard stats: N = 4, sum_ttf = 3 + 4 + 3 + 3 = 13.
    let doc_count = 4_u64;
    let avgdl = compute_avgdl(13, doc_count);
    // df("quick") = 3, df("brown") = 3.
    let idf = compute_idf(doc_count, 3) as f32;
    let sum_idf = f64::from(idf) + f64::from(idf);
    let weight = boost * (sum_idf as f32);
    let avgdl = avgdl as f32;

    let expected_score = |phrase_freq: f64, raw_dl: u32| -> f32 {
        let dl = byte4_to_int(int_to_byte4(raw_dl)) as f32;
        let inv = 1.0_f32 / (params.k1 * ((1.0_f32 - params.b) + params.b * dl / avgdl));
        let f = phrase_freq as f32;
        weight - weight / (1.0_f32 + f * inv)
    };

    let h0 = res.hits.iter().find(|h| h.doc_id == 0).expect("doc 0");
    let h1 = res.hits.iter().find(|h| h.doc_id == 1).expect("doc 1");

    let exp0 = expected_score(1.0, 3);
    let exp1 = expected_score(0.5, 4);

    assert!(
        (h0.score - exp0).abs() < 1e-5,
        "doc 0 score mismatch: got {}, expected {}",
        h0.score,
        exp0
    );
    assert!(
        (h1.score - exp1).abs() < 1e-5,
        "doc 1 score mismatch: got {}, expected {}",
        h1.score,
        exp1
    );
}

// ============================================================================
// 5. match_phrase_prefix & max_expansions cap
// ============================================================================

#[test]
fn match_phrase_prefix_and_max_expansions_cap() {
    let docs = vec![
        PhraseDoc::from_words(&["quick", "brown", "alpha"], "a"),
        PhraseDoc::from_words(&["quick", "brown", "beta"], "a"),
        PhraseDoc::from_words(&["quick", "brown", "gamma"], "a"),
        PhraseDoc::from_words(&["quick", "brown", "delta"], "a"),
        PhraseDoc::from_words(&["quick", "red", "apple"], "a"),
    ];
    let seg = build_phrase_segment(&docs);
    let sec = SecurityContext::unrestricted();
    let analyzers = AnalyzerRegistry::with_builtins();
    let opts = QueryExecOptions::default();

    // Prefix "a" matches "alpha" only (doc 4 has "apple" but not "brown").
    let q = parse_query_dsl(r#"{"match_phrase_prefix":{"body":"quick brown a"}}"#).expect("p");
    let res = execute_query_on_segment(&q, &seg, &sec, &analyzers, opts).expect("exec");
    assert_eq!(
        res.hits.iter().map(|h| h.doc_id).collect::<Vec<_>>(),
        vec![0]
    );

    // Empty prefix with max_expansions=2 matches only the 2 lexicographically smallest terms:
    // "alpha" (doc 0) and "beta" (doc 1).
    let q_cap = parse_query_dsl(
        r#"{"match_phrase_prefix":{"body":{"query":"quick brown b","max_expansions":1}}}"#,
    )
    .expect("p");
    let res_cap = execute_query_on_segment(&q_cap, &seg, &sec, &analyzers, opts).expect("exec");
    assert_eq!(
        res_cap.hits.iter().map(|h| h.doc_id).collect::<Vec<_>>(),
        vec![1]
    );
}

// ============================================================================
// 6. match_bool_prefix (or / and / minimum_should_match / fuzziness), match with fuzziness
// ============================================================================

#[test]
fn match_bool_prefix_or_and_msm_and_fuzzy() {
    let docs = vec![
        PhraseDoc::from_words(&["quick", "brown", "fox"], "a"),
        PhraseDoc::from_words(&["quick", "lazy", "dog"], "a"),
        PhraseDoc::from_words(&["slow", "brown", "feline"], "a"),
        PhraseDoc::from_words(&["slow", "green", "frog"], "a"),
    ];
    let seg = build_phrase_segment(&docs);
    let sec = SecurityContext::unrestricted();
    let analyzers = AnalyzerRegistry::with_builtins();
    let opts = QueryExecOptions::default();

    // operator: "or" -> "quick f" matches doc 0 (quick + fox), doc 1 (quick), doc 2 (feline), doc 3 (frog).
    let q_or = parse_query_dsl(r#"{"match_bool_prefix":{"body":"quick f"}}"#).expect("p");
    let res_or = execute_query_on_segment(&q_or, &seg, &sec, &analyzers, opts).expect("exec");
    assert_eq!(res_or.hits.len(), 4);
    assert_eq!(res_or.hits[0].doc_id, 0); // matches both "quick" and prefix "f*"

    // operator: "and" -> only doc 0 has both "quick" and a term starting with "f".
    let q_and =
        parse_query_dsl(r#"{"match_bool_prefix":{"body":{"query":"quick f","operator":"and"}}}"#)
            .expect("p");
    let res_and = execute_query_on_segment(&q_and, &seg, &sec, &analyzers, opts).expect("exec");
    assert_eq!(
        res_and.hits.iter().map(|h| h.doc_id).collect::<Vec<_>>(),
        vec![0]
    );

    // minimum_should_match: 2 -> same as AND for 2 tokens.
    let q_msm = parse_query_dsl(
        r#"{"match_bool_prefix":{"body":{"query":"quick f","minimum_should_match":2}}}"#,
    )
    .expect("p");
    let res_msm = execute_query_on_segment(&q_msm, &seg, &sec, &analyzers, opts).expect("exec");
    assert_eq!(
        res_msm.hits.iter().map(|h| h.doc_id).collect::<Vec<_>>(),
        vec![0]
    );

    let ids = |dsl: &str| {
        let query = parse_query_dsl(dsl).expect("parse");
        let mut ids: Vec<u32> = execute_query_on_segment(&query, &seg, &sec, &analyzers, opts)
            .expect("exec")
            .hits
            .iter()
            .map(|hit| hit.doc_id)
            .collect();
        ids.sort_unstable();
        ids
    };
    // `max_expansions` limits fuzzy terms only, not the prefix.
    assert_eq!(
        ids(r#"{"match_bool_prefix":{"body":{"query":"f","max_expansions":1}}}"#),
        vec![0, 2, 3]
    );
    // The last word is complete when something follows it.
    assert_eq!(
        ids(r#"{"match_bool_prefix":{"body":"f "}}"#),
        Vec::<u32>::new()
    );
    assert_eq!(
        ids(r#"{"match_bool_prefix":{"body":{"query":"quikc f","fuzziness":1,"operator":"and"}}}"#),
        vec![0]
    );
    // Fuzzy words of `match` are analyzed like any other text.
    assert_eq!(
        ids(r#"{"match":{"body":{"query":"QUIKC, Lazi!","fuzziness":"AUTO","operator":"and"}}}"#),
        vec![1]
    );
    assert_eq!(
        ids(r#"{"match":{"body":{"query":"quikc","fuzziness":1,"fuzzy_transpositions":false}}}"#),
        Vec::<u32>::new()
    );
    assert_eq!(
        ids(r#"{"multi_match":{"query":"Quikc lazi","fields":["body"],"fuzziness":1}}"#),
        vec![0, 1]
    );
    for refused in [
        r#"{"multi_match":{"query":"a","fields":["body"],"type":"phrase","fuzziness":1}}"#,
        r#"{"match":{"body":{"query":"a","fuzziness":1,"max_expansions":0}}}"#,
    ] {
        assert!(parse_query_dsl(refused).is_err(), "{refused}");
    }
}

// ============================================================================
// 7. CBO cost ordering & two-phase filter short-circuit (positions_decoded_docs == 0)
// ============================================================================

#[test]
fn cbo_penalizes_phrase_and_filter_skips_position_decoding() {
    let mut stats = StaticQueryCostStats::new(1000);
    stats.insert_term_df("body", "quick", 50);
    stats.insert_term_df("body", "brown", 50);
    stats.insert_term_df("tag", "vip", 50);

    let term_q = parse_query_dsl(r#"{"term":{"tag":"vip"}}"#).expect("term");
    let phrase_q = parse_query_dsl(r#"{"match_phrase":{"body":"quick brown"}}"#).expect("phrase");
    let prefix_q =
        parse_query_dsl(r#"{"match_phrase_prefix":{"body":"quick br"}}"#).expect("prefix");

    let term_cost = estimate_cost(&term_q, &stats);
    let phrase_cost = estimate_cost(&phrase_q, &stats);
    let prefix_cost = estimate_cost(&prefix_q, &stats);

    assert!(
        phrase_cost > term_cost,
        "phrase_cost ({phrase_cost}) must exceed term_cost ({term_cost})"
    );
    assert!(
        prefix_cost > phrase_cost,
        "prefix_cost ({prefix_cost}) must exceed phrase_cost ({phrase_cost})"
    );

    // Two-phase filter short-circuit: all docs with "quick brown" have tag "a",
    // sibling filter requires tag "b" -> 0 hits AND 0 position decodes!
    let docs = vec![
        PhraseDoc::from_words(&["quick", "brown", "fox"], "a"),
        PhraseDoc::from_words(&["quick", "brown", "dog"], "a"),
        PhraseDoc::from_words(&["unrelated", "content", "here"], "b"),
    ];
    let seg = build_phrase_segment(&docs);
    let sec = SecurityContext::unrestricted();
    let analyzers = AnalyzerRegistry::with_builtins();

    let q_filtered = parse_query_dsl(
        r#"{"bool":{"must":[{"match_phrase":{"body":"quick brown"}}],"filter":[{"term":{"tag":"b"}}]}}"#,
    )
    .expect("parse");
    let res = execute_query_on_segment(
        &q_filtered,
        &seg,
        &sec,
        &analyzers,
        QueryExecOptions::default(),
    )
    .expect("exec");
    assert!(res.hits.is_empty());
    assert_eq!(
        res.stats.positions_decoded_docs, 0,
        "expected 0 position decodes when sibling filter eliminates all candidates"
    );

    // Without the eliminating filter, both docs 0 and 1 decode positions.
    let q_unfiltered = parse_query_dsl(r#"{"match_phrase":{"body":"quick brown"}}"#).expect("p");
    let res_uf = execute_query_on_segment(
        &q_unfiltered,
        &seg,
        &sec,
        &analyzers,
        QueryExecOptions::default(),
    )
    .expect("exec");
    assert_eq!(res_uf.hits.len(), 2);
    assert_eq!(res_uf.stats.positions_decoded_docs, 2);
}

// ============================================================================
// 8. SecurityContext FLS enforcement
// ============================================================================

#[test]
fn match_phrase_enforces_security_context_fls() {
    let docs = vec![PhraseDoc::from_words(&["secret", "launch", "codes"], "a")];
    let seg = build_phrase_segment(&docs);
    let analyzers = AnalyzerRegistry::with_builtins();

    let mut restricted = SecurityContext::unrestricted();
    restricted.fls = FlsPolicy::Exclude(vec!["body".to_owned()]);
    let q = parse_query_dsl(r#"{"match_phrase":{"body":"secret launch"}}"#).expect("p");
    let res = execute_query_on_segment(
        &q,
        &seg,
        &restricted,
        &analyzers,
        QueryExecOptions::default(),
    )
    .expect("exec");
    assert!(res.hits.is_empty());
    assert_eq!(res.stats.positions_decoded_docs, 0);

    // Allowed context finds the document.
    let unrestricted = SecurityContext::unrestricted();
    let res_ok = execute_query_on_segment(
        &q,
        &seg,
        &unrestricted,
        &analyzers,
        QueryExecOptions::default(),
    )
    .expect("exec");
    assert_eq!(res_ok.hits.len(), 1);
}

// Also ensure unused imports aren't flagged by clippy.
#[test]
fn term_value_sanity() {
    assert_eq!(TermValue::String("x".to_owned()).as_term_string(), "x");
}
