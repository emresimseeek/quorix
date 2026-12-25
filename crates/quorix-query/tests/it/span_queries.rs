//! Integration tests for all 9 OpenSearch span queries
//! (`span_term`, `span_near`, `span_or`, `span_not`, `span_first`, `span_multi`,
//! `span_containing`, `span_within`, `span_field_masking`), field-consistency validation,
//! Lucene 10 span BM25 scoring, alias rewriting, CBO, and fail-closed DLS/FLS.

#![deny(unsafe_code)]

use std::collections::BTreeMap;
use std::sync::Arc;

use quorix_analysis::AnalyzerRegistry;
use quorix_common::{
    DlsFilter, FieldId, FixedBitset, FlsPolicy, QuorixError, SecurityContext, SegmentUlid,
};
use quorix_index::{
    DlsBitsetProvider, DocValuesSectionWriter, FieldBm25Stats, FieldInfoEntry, FieldInfosProto,
    IndexOptions, NormsWriter, PositionOccurrence, PositionsSectionWriter, PostingInput,
    PostingsSectionWriter, QsegReader, QsegSegmentReader, QsegWriter, SectionKind,
    TermDictSectionWriter, TermMeta, int_to_byte4,
};
use quorix_query::{
    Query, QueryExecOptions, SpanQuery, StaticQueryCostStats, estimate_cost,
    execute_query_on_segment, parse_query_dsl,
};

fn ulid_from_seed(seed: u64) -> SegmentUlid {
    let mut bytes = [0u8; 16];
    bytes[..8].copy_from_slice(&seed.to_be_bytes());
    bytes[8..].copy_from_slice(&seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).to_be_bytes());
    SegmentUlid::from_bytes(bytes)
}

struct TestDoc {
    body: Vec<&'static str>,
    title: Vec<&'static str>,
    tag: &'static str,
}

impl TestDoc {
    #[allow(dead_code)]
    fn new(body: &[&'static str], title: &[&'static str], tag: &'static str) -> Self {
        Self {
            body: body.to_vec(),
            title: title.to_vec(),
            tag,
        }
    }
}

fn write_text_field(
    field_id: u32,
    doc_count: u32,
    field_docs: &[Vec<&'static str>],
    postings_writer: &mut PostingsSectionWriter,
    positions_writer: &mut PositionsSectionWriter,
    td_writer: &mut TermDictSectionWriter,
    norms_writer: &mut NormsWriter,
) -> FieldBm25Stats {
    let mut terms: BTreeMap<&str, BTreeMap<u32, Vec<PositionOccurrence>>> = BTreeMap::new();
    let mut norms: Vec<u8> = Vec::with_capacity(field_docs.len());
    let mut sum_ttf = 0_u64;
    let mut active_docs = 0_u64;

    for (doc_id, words) in field_docs.iter().enumerate() {
        let doc_id = doc_id as u32;
        if !words.is_empty() {
            active_docs += 1;
        }
        let dl = words.len().max(1) as u32;
        norms.push(int_to_byte4(dl));
        sum_ttf += words.len() as u64;
        for (pos, &word) in words.iter().enumerate() {
            terms
                .entry(word)
                .or_default()
                .entry(doc_id)
                .or_default()
                .push(PositionOccurrence::position_only(pos as u32));
        }
    }

    let mut entries: Vec<(Vec<u8>, TermMeta)> = Vec::with_capacity(terms.len());
    let mut sum_df = 0_u64;
    for (term, per_doc) in &terms {
        let mut posting_inputs = Vec::with_capacity(per_doc.len());
        let mut pos_inputs: Vec<(u32, Vec<PositionOccurrence>)> = Vec::with_capacity(per_doc.len());
        for (&doc_id, occs) in per_doc {
            let mut sorted = occs.clone();
            sorted.sort_by_key(|o| o.position);
            let tf = sorted.len() as u32;
            posting_inputs.push(PostingInput::new(doc_id, tf, norms[doc_id as usize]));
            pos_inputs.push((doc_id, sorted));
        }
        sum_df += posting_inputs.len() as u64;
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
        entries.push((term.as_bytes().to_vec(), term_meta));
    }

    td_writer
        .write_field(
            field_id,
            u64::from(doc_count),
            entries.iter().map(|(k, m)| (k.as_slice(), *m)),
        )
        .expect("write_field");
    norms_writer
        .add_field(FieldId::new(field_id), norms)
        .expect("norms");

    FieldBm25Stats {
        field_id,
        doc_count: active_docs,
        sum_total_term_freq: sum_ttf,
        sum_doc_freq: sum_df,
    }
}

struct StaticDlsProvider(Arc<FixedBitset>);

impl DlsBitsetProvider for StaticDlsProvider {
    fn dls_bitset(
        &self,
        _segment_ulid: SegmentUlid,
        _sec: &SecurityContext,
    ) -> Option<Arc<FixedBitset>> {
        Some(Arc::clone(&self.0))
    }
}

fn build_segment(docs: &[TestDoc]) -> QsegSegmentReader {
    build_segment_inner(docs, None)
}

fn build_segment_with_dls(docs: &[TestDoc], dls: FixedBitset) -> QsegSegmentReader {
    build_segment_inner(docs, Some(Arc::new(dls)))
}

fn build_segment_inner(docs: &[TestDoc], dls: Option<Arc<FixedBitset>>) -> QsegSegmentReader {
    let doc_count = docs.len() as u32;
    let mut qseg = QsegWriter::new(ulid_from_seed(47_001), doc_count).expect("QsegWriter::new");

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
        ],
    };
    qseg.add_field_infos(&field_infos).expect("add_field_infos");

    let mut postings_writer = PostingsSectionWriter::new();
    let mut positions_writer = PositionsSectionWriter::new();
    let mut td_writer = TermDictSectionWriter::new();
    let mut dv_writer = DocValuesSectionWriter::new(doc_count).expect("dv_writer");
    let mut norms_writer = NormsWriter::new(doc_count).expect("norms_writer");

    let body_docs: Vec<Vec<&'static str>> = docs.iter().map(|d| d.body.clone()).collect();
    let title_docs: Vec<Vec<&'static str>> = docs.iter().map(|d| d.title.clone()).collect();

    let body_stats = write_text_field(
        1,
        doc_count,
        &body_docs,
        &mut postings_writer,
        &mut positions_writer,
        &mut td_writer,
        &mut norms_writer,
    );
    let title_stats = write_text_field(
        2,
        doc_count,
        &title_docs,
        &mut postings_writer,
        &mut positions_writer,
        &mut td_writer,
        &mut norms_writer,
    );

    let mut tag_terms: BTreeMap<&str, Vec<u32>> = BTreeMap::new();
    let mut tag_values: Vec<Option<&str>> = Vec::with_capacity(docs.len());
    for (doc_id, doc) in docs.iter().enumerate() {
        tag_terms.entry(doc.tag).or_default().push(doc_id as u32);
        tag_values.push(Some(doc.tag));
    }
    let mut tag_entries: Vec<(Vec<u8>, TermMeta)> = Vec::with_capacity(tag_terms.len());
    for (term, doc_ids) in &tag_terms {
        let inputs: Vec<PostingInput> = doc_ids
            .iter()
            .map(|&d| PostingInput::new(d, 1, 0))
            .collect();
        let p_meta = postings_writer
            .write_term(&inputs, false)
            .expect("write_term tag");
        tag_entries.push((term.as_bytes().to_vec(), TermMeta::from(&p_meta)));
    }
    td_writer
        .write_field(
            3,
            u64::from(doc_count),
            tag_entries.iter().map(|(k, m)| (k.as_slice(), *m)),
        )
        .expect("write_field tag");
    dv_writer
        .add_sorted_keyword_column(FieldId::new(3), &tag_values)
        .expect("dv tag");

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
    qseg.set_field_stats(vec![body_stats, title_stats]);

    let (bytes, _) = qseg.into_bytes().expect("into_bytes");
    let reader = Arc::new(QsegReader::open_bytes(bytes).expect("open_bytes"));
    let dls_provider = dls.map(|b| Arc::new(StaticDlsProvider(b)) as Arc<dyn DlsBitsetProvider>);
    QsegSegmentReader::from_qseg(reader, None, dls_provider).expect("from_qseg")
}

fn doc(body: &'static str, title: &'static str, tag: &'static str) -> TestDoc {
    let b: Vec<&'static str> = body.split_whitespace().collect();
    let t: Vec<&'static str> = title.split_whitespace().collect();
    TestDoc {
        body: b,
        title: t,
        tag,
    }
}

fn corpus() -> QsegSegmentReader {
    build_segment(&[
        doc(
            "the quick brown fox jumps over the lazy dog",
            "animal story",
            "a",
        ),
        doc("quick red fox runs fast", "fast fox", "b"),
        doc(
            "lazy dog sleeps while quick brown fox watches",
            "dog tale",
            "c",
        ),
        doc("fox quick brown", "brown fox", "d"),
        doc("foxes and foxy friends", "friends", "e"),
        doc("quick quick quick fox", "quick", "f"),
    ])
}

fn run(seg: &QsegSegmentReader, dsl: &str) -> Vec<(u32, f32)> {
    let q = parse_query_dsl(dsl).expect("parse span DSL");
    let analyzers = AnalyzerRegistry::with_builtins();
    let sec = SecurityContext::unrestricted();
    let res = execute_query_on_segment(&q, seg, &sec, &analyzers, QueryExecOptions::default())
        .expect("execute span query");
    let mut hits: Vec<(u32, f32)> = res.hits.into_iter().map(|h| (h.doc_id, h.score)).collect();
    hits.sort_by_key(|h| h.0);
    hits
}

fn docs(seg: &QsegSegmentReader, dsl: &str) -> Vec<u32> {
    let hits = run(seg, dsl);
    for (d, s) in &hits {
        assert!(
            s.is_finite() && *s > 0.0,
            "doc {d} score {s} must be finite and positive"
        );
    }
    hits.into_iter().map(|h| h.0).collect()
}

fn parse_err(dsl: &str) -> QuorixError {
    parse_query_dsl(dsl).expect_err("expected parse failure")
}

fn near(clauses: &str, slop: u32, in_order: bool) -> String {
    format!(r#"{{"span_near":{{"clauses":[{clauses}],"slop":{slop},"in_order":{in_order}}}}}"#)
}

const QUICK: &str = r#"{"span_term":{"body":"quick"}}"#;
const BROWN: &str = r#"{"span_term":{"body":"brown"}}"#;
const FOX: &str = r#"{"span_term":{"body":"fox"}}"#;
const RED: &str = r#"{"span_term":{"body":"red"}}"#;
const DOG: &str = r#"{"span_term":{"body":"dog"}}"#;

// ---------------------------------------------------------------------------
// span_term
// ---------------------------------------------------------------------------

#[test]
fn span_term_shorthand_object_and_boost() {
    let seg = corpus();
    assert_eq!(docs(&seg, FOX), vec![0, 1, 2, 3, 5]);
    let plain = run(&seg, r#"{"span_term":{"body":{"value":"fox"}}}"#);
    let boosted = run(
        &seg,
        r#"{"span_term":{"body":{"value":"fox","boost":2.0}}}"#,
    );
    assert_eq!(plain.len(), boosted.len());
    for (p, b) in plain.iter().zip(&boosted) {
        assert!(
            (b.1 / p.1 - 2.0).abs() < 1e-4,
            "boost must scale score linearly"
        );
    }
    assert!(docs(&seg, r#"{"span_term":{"body":"missing"}}"#).is_empty());
    assert!(docs(&seg, r#"{"span_term":{"nofield":"fox"}}"#).is_empty());
}

#[test]
fn span_term_scores_match_term_query_bm25() {
    let seg = corpus();
    let span = run(&seg, QUICK);
    let term = run(&seg, r#"{"term":{"body":"quick"}}"#);
    assert_eq!(span.len(), term.len());
    for (s, t) in span.iter().zip(&term) {
        assert_eq!(s.0, t.0);
        assert!(
            (s.1 - t.1).abs() <= 1e-4 * t.1.abs().max(1.0),
            "span_term score {} must equal term BM25 {}",
            s.1,
            t.1
        );
    }
}

// ---------------------------------------------------------------------------
// span_near
// ---------------------------------------------------------------------------

#[test]
fn span_near_ordered_vs_unordered_and_slop() {
    let seg = corpus();
    let qb = format!("{QUICK},{BROWN}");
    let bq = format!("{BROWN},{QUICK}");
    assert_eq!(docs(&seg, &near(&qb, 0, true)), vec![0, 2, 3]);
    assert!(docs(&seg, &near(&bq, 0, true)).is_empty());
    assert_eq!(docs(&seg, &near(&bq, 0, false)), vec![0, 2, 3]);

    let qf = format!("{QUICK},{FOX}");
    assert_eq!(docs(&seg, &near(&qf, 0, true)), vec![5]);
    assert_eq!(docs(&seg, &near(&qf, 1, true)), vec![0, 1, 2, 5]);
    // Unordered additionally admits `fox quick` (doc 3: gap 0).
    assert_eq!(docs(&seg, &near(&qf, 0, false)), vec![3, 5]);
    assert_eq!(docs(&seg, &near(&qf, 1, false)), vec![0, 1, 2, 3, 5]);
}

#[test]
fn span_near_sloppier_matches_score_lower() {
    let seg = corpus();
    let qf = format!("{QUICK},{FOX}");
    let hits = run(&seg, &near(&qf, 5, true));
    let score = |d: u32| hits.iter().find(|h| h.0 == d).expect("doc hit").1;
    // doc 5 = exact match (freq 1.0, 4 tokens) > doc 1 = gap 1 (freq 0.5, 5 tokens).
    assert!(score(5) > score(1));
}

#[test]
fn span_near_nested_and_repeated_clauses() {
    let seg = corpus();
    let inner = near(&format!("{QUICK},{BROWN}"), 0, true);
    let outer = near(&format!("{inner},{FOX}"), 0, true);
    assert_eq!(docs(&seg, &outer), vec![0, 2]);

    // Same term twice (unordered) allows overlapping at the same position as in OpenSearch.
    assert_eq!(
        docs(&seg, &near(&format!("{QUICK},{QUICK}"), 0, false)),
        vec![0, 1, 2, 3, 5]
    );
    // Single-clause near behaves like the clause.
    assert_eq!(docs(&seg, &near(FOX, 0, true)), vec![0, 1, 2, 3, 5]);
}

#[test]
fn span_near_requires_clauses_and_defaults_slop_to_zero() {
    assert!(matches!(
        parse_err(r#"{"span_near":{"clauses":[],"slop":1}}"#),
        QuorixError::Parsing { .. } | QuorixError::IllegalArgument { .. }
    ));
    assert!(matches!(
        parse_err(r#"{"span_near":{"slop":1}}"#),
        QuorixError::Parsing { .. } | QuorixError::IllegalArgument { .. }
    ));

    let seg = corpus();
    let clauses = format!("{QUICK},{FOX}");
    let without_slop = format!(r#"{{"span_near":{{"clauses":[{clauses}]}}}}"#);
    // Only doc 5 has `quick fox` side by side; a larger slop also finds `quick brown fox`.
    assert_eq!(docs(&seg, &without_slop), vec![5]);
    assert_eq!(
        run(&seg, &without_slop),
        run(&seg, &near(&clauses, 0, true))
    );
    assert_eq!(docs(&seg, &near(&clauses, 1, true)), vec![0, 1, 2, 5]);
}

// ---------------------------------------------------------------------------
// span_or / span_first
// ---------------------------------------------------------------------------

#[test]
fn span_or_union() {
    let seg = corpus();
    let q = format!(r#"{{"span_or":{{"clauses":[{DOG},{RED}]}}}}"#);
    assert_eq!(docs(&seg, &q), vec![0, 1, 2]);
    let nested = near(
        &format!(r#"{{"span_or":{{"clauses":[{QUICK},{RED}]}}}},{FOX}"#),
        0,
        true,
    );
    // `quick fox` (doc 5) or `red fox` (never adjacent to `quick red`): doc 1 has `red fox`.
    assert_eq!(docs(&seg, &nested), vec![1, 5]);
}

#[test]
fn span_first_boundary() {
    let seg = corpus();
    let first = |end: u32| format!(r#"{{"span_first":{{"match":{FOX},"end":{end}}}}}"#);
    assert_eq!(docs(&seg, &first(4)), vec![0, 1, 3, 5]);
    assert_eq!(docs(&seg, &first(3)), vec![1, 3]);
    assert_eq!(docs(&seg, &first(1)), vec![3]);
    assert!(docs(&seg, &first(0)).is_empty());
    let wrapped = format!(
        r#"{{"span_first":{{"match":{},"end":3}}}}"#,
        near(&format!("{QUICK},{FOX}"), 1, true)
    );
    assert_eq!(docs(&seg, &wrapped), vec![1]);
}

// ---------------------------------------------------------------------------
// span_not
// ---------------------------------------------------------------------------

#[test]
fn span_not_overlap_pre_post_dist() {
    let seg = corpus();
    let near_qf = near(&format!("{QUICK},{FOX}"), 5, true);
    let q = format!(r#"{{"span_not":{{"include":{near_qf},"exclude":{RED}}}}}"#);
    assert_eq!(docs(&seg, &q), vec![0, 2, 5]);

    let not =
        |extra: &str| format!(r#"{{"span_not":{{"include":{FOX},"exclude":{BROWN}{extra}}}}}"#);
    assert_eq!(docs(&seg, &not("")), vec![0, 1, 2, 3, 5]);
    assert_eq!(docs(&seg, &not(r#","pre":1"#)), vec![1, 3, 5]);
    assert_eq!(docs(&seg, &not(r#","post":2"#)), vec![0, 1, 2, 5]);
    assert_eq!(docs(&seg, &not(r#","post":1"#)), vec![0, 1, 2, 3, 5]);
    assert_eq!(docs(&seg, &not(r#","dist":2"#)), vec![1, 5]);

    assert!(matches!(
        parse_err(&not(r#","dist":1,"pre":1"#)),
        QuorixError::IllegalArgument { .. }
    ));
}

// ---------------------------------------------------------------------------
// span_multi
// ---------------------------------------------------------------------------

#[test]
fn span_multi_prefix_wildcard_regexp_fuzzy() {
    let seg = corpus();
    let multi = |m: &str| format!(r#"{{"span_multi":{{"match":{m}}}}}"#);
    assert_eq!(
        docs(&seg, &multi(r#"{"prefix":{"body":"fox"}}"#)),
        vec![0, 1, 2, 3, 4, 5]
    );
    assert_eq!(
        docs(&seg, &multi(r#"{"wildcard":{"body":"fo?y"}}"#)),
        vec![4]
    );
    assert_eq!(
        docs(&seg, &multi(r#"{"regexp":{"body":"fox(es|y)"}}"#)),
        vec![4]
    );
    assert_eq!(
        docs(
            &seg,
            &multi(r#"{"fuzzy":{"body":{"value":"fax","fuzziness":1}}}"#)
        ),
        vec![0, 1, 2, 3, 5]
    );
    assert!(docs(&seg, &multi(r#"{"prefix":{"body":"zzz"}}"#)).is_empty());

    // Inside span_near: `quick` followed by any `fo*` term.
    let pre = multi(r#"{"prefix":{"body":"fo"}}"#);
    let n = |slop| near(&format!("{QUICK},{pre}"), slop, true);
    assert_eq!(docs(&seg, &n(0)), vec![5]);
    assert_eq!(docs(&seg, &n(2)), vec![0, 1, 2, 5]);

    assert!(matches!(
        parse_err(r#"{"span_multi":{"match":{"term":{"body":"fox"}}}}"#),
        QuorixError::IllegalArgument { .. }
    ));
}

// ---------------------------------------------------------------------------
// span_containing / span_within
// ---------------------------------------------------------------------------

#[test]
fn span_containing_and_within() {
    let seg = corpus();
    let big = near(&format!("{QUICK},{FOX}"), 5, true);
    let containing =
        |little: &str| format!(r#"{{"span_containing":{{"little":{little},"big":{big}}}}}"#);
    let within = |little: &str| format!(r#"{{"span_within":{{"little":{little},"big":{big}}}}}"#);
    assert_eq!(docs(&seg, &containing(BROWN)), vec![0, 2]);
    assert_eq!(docs(&seg, &within(BROWN)), vec![0, 2]);
    assert_eq!(docs(&seg, &containing(RED)), vec![1]);
    assert_eq!(docs(&seg, &within(RED)), vec![1]);
    // `dog` sits outside every quick..fox span in doc 0 but inside none in doc 2 either.
    assert!(docs(&seg, &containing(DOG)).is_empty());
    assert!(docs(&seg, &within(DOG)).is_empty());
    // `fox` ends every quick..fox span, so it is within; `jumps` (doc 0) is after the span.
    assert_eq!(docs(&seg, &within(FOX)), vec![0, 1, 2, 5]);
    assert!(docs(&seg, &within(r#"{"span_term":{"body":"jumps"}}"#)).is_empty());
}

// ---------------------------------------------------------------------------
// span_field_masking + field consistency
// ---------------------------------------------------------------------------

#[test]
fn span_field_masking_cross_field_and_unmasked_rejection() {
    let seg = corpus();
    let masked_fox =
        r#"{"span_field_masking":{"query":{"span_term":{"title":"fox"}},"field":"body"}}"#;
    // body `quick` immediately followed by title `fox` (positions compared across fields).
    assert_eq!(
        docs(&seg, &near(&format!("{QUICK},{masked_fox}"), 0, true)),
        vec![1]
    );
    // Unordered additionally matches doc 3 (`quick` and title `fox` both at position 1).
    assert_eq!(
        docs(&seg, &near(&format!("{QUICK},{masked_fox}"), 0, false)),
        vec![1, 3]
    );
    // Masking alone behaves like the wrapped query.
    assert_eq!(docs(&seg, masked_fox), vec![1, 3]);

    let unmasked = near(
        &format!(r#"{QUICK},{{"span_term":{{"title":"fox"}}}}"#),
        0,
        true,
    );
    let err = parse_err(&unmasked);
    match err {
        QuorixError::IllegalArgument { reason } => {
            assert!(reason.contains("Clauses must have same field"), "{reason}");
        }
        other => panic!("expected IllegalArgument, got {other:?}"),
    }
}

#[test]
fn field_mismatch_rejected_in_every_combinator() {
    let title_fox = r#"{"span_term":{"title":"fox"}}"#;
    for dsl in [
        format!(r#"{{"span_or":{{"clauses":[{QUICK},{title_fox}]}}}}"#),
        format!(r#"{{"span_not":{{"include":{QUICK},"exclude":{title_fox}}}}}"#),
        format!(r#"{{"span_containing":{{"little":{QUICK},"big":{title_fox}}}}}"#),
        format!(r#"{{"span_within":{{"little":{QUICK},"big":{title_fox}}}}}"#),
        format!(
            r#"{{"span_near":{{"clauses":[{QUICK},{{"span_first":{{"match":{title_fox},"end":3}}}}],"slop":1}}}}"#
        ),
    ] {
        let err = parse_err(&dsl);
        assert!(
            matches!(err, QuorixError::IllegalArgument { .. }),
            "{dsl} must be rejected with IllegalArgument, got {err:?}"
        );
        assert_eq!(err.error_type(), "illegal_argument_exception");
    }
}

#[test]
fn alias_rewriting_maps_leaves_and_masked_fields() {
    let q = parse_query_dsl(&near(
        &format!(
            r#"{QUICK},{{"span_field_masking":{{"query":{{"span_term":{{"title_alias":"fox"}}}},"field":"body_alias"}}}}"#
        ),
        0,
        true,
    ));
    // `body` + masked `body_alias` => unmasked mismatch before alias resolution.
    assert!(q.is_err());

    let q = parse_query_dsl(&near(
        r#"{"span_term":{"body_alias":"quick"}},{"span_field_masking":{"query":{"span_multi":{"match":{"prefix":{"title_alias":"fo"}}}},"field":"body_alias"}}"#,
        0,
        true,
    ))
    .expect("masked query parses");
    let Query::Span(span) = q else {
        panic!("expected span query");
    };
    let resolve = |f: &str| -> quorix_common::QuorixResult<String> {
        Ok(match f {
            "body_alias" => "body".to_owned(),
            "title_alias" => "title".to_owned(),
            other => other.to_owned(),
        })
    };
    let rewritten = span.try_map_fields(&resolve).expect("rewrite");
    assert_eq!(rewritten.field(), "body");
    let SpanQuery::Near(n) = &rewritten else {
        panic!("expected near");
    };
    let SpanQuery::Term(t) = &n.clauses[0] else {
        panic!("expected term");
    };
    assert_eq!(t.field, "body");
    let SpanQuery::FieldMasking(m) = &n.clauses[1] else {
        panic!("expected masking");
    };
    assert_eq!(m.field, "body");
    let SpanQuery::Multi(mq) = &*m.inner else {
        panic!("expected multi");
    };
    let Query::Prefix(p) = &*mq.inner else {
        panic!("expected prefix");
    };
    assert_eq!(p.field, "title");

    // Aliases collapsing two distinct logical fields into one stay valid; splitting is rejected.
    let split = |f: &str| -> quorix_common::QuorixResult<String> {
        Ok(if f == "body_alias" {
            "a".to_owned()
        } else {
            f.to_owned()
        })
    };
    let two = parse_query_dsl(r#"{"span_or":{"clauses":[{"span_term":{"body_alias":"x"}},{"span_term":{"body_alias":"y"}}]}}"#)
    .expect("parse");
    let Query::Span(two) = two else { panic!() };
    assert_eq!(two.try_map_fields(&split).expect("ok").field(), "a");
}

// ---------------------------------------------------------------------------
// Parsing, API surface, scoring, CBO, security
// ---------------------------------------------------------------------------

#[test]
fn parser_rejects_malformed_span_queries() {
    for dsl in [
        r#"{"span_term":{}}"#,
        r#"{"span_term":{"body":{"boost":1.0}}}"#,
        r#"{"span_term":{"body":"a","title":"b"}}"#,
        r#"{"span_first":{"match":{"span_term":{"body":"a"}}}}"#,
        r#"{"span_first":{"end":3}}"#,
        r#"{"span_not":{"include":{"span_term":{"body":"a"}}}}"#,
        r#"{"span_containing":{"little":{"span_term":{"body":"a"}}}}"#,
        r#"{"span_within":{"big":{"span_term":{"body":"a"}}}}"#,
        r#"{"span_field_masking":{"query":{"span_term":{"body":"a"}}}}"#,
        r#"{"span_field_masking":{"field":"x"}}"#,
        r#"{"span_or":{"clauses":[]}}"#,
        r#"{"span_or":{"clauses":[{"term":{"body":"a"}}]}}"#,
        r#"{"span_near":{"clauses":[{"span_term":{"body":"a"}}],"slop":1,"bogus":1}}"#,
    ] {
        assert!(parse_query_dsl(dsl).is_err(), "{dsl} must fail to parse");
    }
}

#[test]
fn boost_canonical_eq_and_nesting_limits() {
    let q = parse_query_dsl(&format!(
        r#"{{"span_or":{{"clauses":[{FOX},{DOG}],"boost":2.5}}}}"#
    ))
    .expect("parse");
    assert!((q.boost() - 2.5).abs() < f32::EPSILON);
    let doubled = q.clone().with_boost_multiplied(2.0);
    assert!((doubled.boost() - 5.0).abs() < f32::EPSILON);
    assert!(q.canonical_eq(&q.clone()));
    assert!(!q.canonical_eq(&doubled));

    // Deep nesting is rejected gracefully (no stack overflow).
    let mut deep = FOX.to_owned();
    for _ in 0..200 {
        deep = format!(r#"{{"span_first":{{"match":{deep},"end":10}}}}"#);
    }
    assert!(parse_query_dsl(&deep).is_err());
}

#[test]
fn nested_boost_refused_and_root_boost_scales() {
    let seg = corpus();
    let base = run(&seg, &near(&format!("{QUICK},{FOX}"), 5, true));
    let err = parse_query_dsl(&near(
        &format!(r#"{QUICK},{{"span_term":{{"body":{{"value":"fox","boost":9.0}}}}}}"#),
        5,
        true,
    ))
    .expect_err("nested boost must be refused");
    assert!(
        err.to_string()
            .contains("as a nested span clause can't have non-default boost value [9.0]"),
        "{err}"
    );
    let root = run(
        &seg,
        &format!(
            r#"{{"span_near":{{"clauses":[{QUICK},{FOX}],"slop":5,"in_order":true,"boost":3.0}}}}"#
        ),
    );
    for (b, r) in base.iter().zip(&root) {
        assert!((r.1 / b.1 - 3.0).abs() < 1e-4);
    }
}

#[test]
fn bm25_scores_positive_finite_and_idf_ordering() {
    let seg = corpus();
    // `red` (df=1) is rarer than `fox` (df=5): its single-term score must be higher on doc 1.
    let red = run(&seg, RED);
    let fox = run(&seg, FOX);
    let fox_d1 = fox.iter().find(|h| h.0 == 1).expect("fox doc1").1;
    assert!(red[0].1 > fox_d1);
    for dsl in [
        near(&format!("{QUICK},{BROWN}"), 3, false),
        format!(r#"{{"span_or":{{"clauses":[{QUICK},{DOG}]}}}}"#),
        format!(r#"{{"span_first":{{"match":{QUICK},"end":2}}}}"#),
    ] {
        for (d, s) in run(&seg, &dsl) {
            assert!(s.is_finite() && s > 0.0, "doc {d} score {s} for {dsl}");
        }
    }
}

#[test]
fn span_inside_bool_and_cbo_cost() {
    let seg = corpus();
    let q = format!(
        r#"{{"bool":{{"must":[{FOX}],"filter":[{}],"must_not":[{RED}]}}}}"#,
        near(&format!("{QUICK},{BROWN}"), 0, true)
    );
    assert_eq!(docs(&seg, &q), vec![0, 2, 3]);

    let span = parse_query_dsl(&near(&format!("{QUICK},{BROWN}"), 0, true)).expect("parse");
    let term = parse_query_dsl(r#"{"term":{"tag":"a"}}"#).expect("parse");
    let stats = StaticQueryCostStats::new(1_000);
    assert!(matches!(span, Query::Span(_)));
    assert!(estimate_cost(&span, &stats) > estimate_cost(&term, &stats));
}

#[test]
fn fls_and_dls_fail_closed() {
    let seg = corpus();
    let analyzers = AnalyzerRegistry::with_builtins();
    let q = parse_query_dsl(&near(&format!("{QUICK},{FOX}"), 5, true)).expect("parse");
    let fls = SecurityContext::unrestricted().with_fls(FlsPolicy::Exclude(vec!["body".to_owned()]));
    let res = execute_query_on_segment(&q, &seg, &fls, &analyzers, QueryExecOptions::default())
        .expect("execute");
    assert!(res.hits.is_empty(), "FLS-denied field must return 0 hits");

    let mut bits = FixedBitset::new_empty(6);
    bits.set(5);
    let dls_seg = build_segment_with_dls(
        &[
            doc("quick fox", "t", "a"),
            doc("quick fox", "t", "a"),
            doc("quick fox", "t", "a"),
            doc("quick fox", "t", "a"),
            doc("quick fox", "t", "a"),
            doc("quick fox", "t", "b"),
        ],
        bits,
    );
    let dls = SecurityContext::unrestricted().with_dls(DlsFilter::Predicate {
        expr_hash: 1,
        raw_query_json: r#"{"term":{"tag":"b"}}"#.to_owned(),
        has_user_substitution: false,
    });
    let res = execute_query_on_segment(&q, &dls_seg, &dls, &analyzers, QueryExecOptions::default())
        .expect("execute");
    assert_eq!(res.hits.len(), 1);
    assert_eq!(res.hits[0].doc_id, 5);
}

#[test]
fn field_masking_span_alias_security_and_scoring() {
    let masked_alias = parse_query_dsl(
        r#"{"field_masking_span":{"query":{"span_term":{"title":"fox"}},"field":"body","boost":2.0,"_name":"m1"}}"#,
    )
    .expect("parse field_masking_span");
    let masked_pref = parse_query_dsl(
        r#"{"span_field_masking":{"query":{"span_term":{"title":"fox"}},"field":"body","boost":2.0}}"#,
    )
    .expect("parse span_field_masking");
    let Query::Span(a) = &masked_alias else {
        panic!("expected span");
    };
    let Query::Span(b) = &masked_pref else {
        panic!("expected span");
    };
    assert_eq!(a.field(), "body");
    assert!(a.canonical_eq(b));
    assert!(
        parse_query_dsl(
            r#"{"field_masking_span":{"query":{"span_term":{"title":"fox"}},"field":"body","bad":1}}"#
        )
        .is_err()
    );

    // Corpus where `body` is longer than `title`, so norms of `body` produce a lower score than
    // norms of `title`.
    let seg = build_segment(&[
        TestDoc::new(&["a", "b", "c", "d", "e", "f", "g", "h"], &["fox"], "t1"),
        TestDoc::new(&["quick", "brown", "fox"], &["fox"], "t2"),
    ]);
    let analyzers = AnalyzerRegistry::with_builtins();
    let unrestricted = SecurityContext::unrestricted();
    let masked_q = parse_query_dsl(
        r#"{"field_masking_span":{"query":{"span_term":{"title":"fox"}},"field":"body"}}"#,
    )
    .expect("parse masked");
    let raw_q = parse_query_dsl(r#"{"span_term":{"title":"fox"}}"#).expect("parse raw");
    let masked_res = execute_query_on_segment(
        &masked_q,
        &seg,
        &unrestricted,
        &analyzers,
        QueryExecOptions::default(),
    )
    .expect("exec masked");
    let raw_res = execute_query_on_segment(
        &raw_q,
        &seg,
        &unrestricted,
        &analyzers,
        QueryExecOptions::default(),
    )
    .expect("exec raw");
    assert_eq!(masked_res.hits.len(), 2);
    // Doc 0 has longer `body` (8 vs 3), so masking as `body` ranks doc 1 above doc 0.
    let m0 = masked_res
        .hits
        .iter()
        .find(|h| h.doc_id == 0)
        .unwrap()
        .score;
    let m1 = masked_res
        .hits
        .iter()
        .find(|h| h.doc_id == 1)
        .unwrap()
        .score;
    assert!(
        m1 > m0,
        "expected masked body norms to rank doc 1 higher: {m0} vs {m1}"
    );
    let r0 = raw_res.hits.iter().find(|h| h.doc_id == 0).unwrap().score;
    assert_ne!(m0, r0, "masked score must use body norms, not title norms");

    // Denying either the inner field or the masked field returns no match.
    for denied in ["title", "body"] {
        let fls =
            SecurityContext::unrestricted().with_fls(FlsPolicy::Exclude(vec![denied.to_owned()]));
        let res = execute_query_on_segment(
            &masked_q,
            &seg,
            &fls,
            &analyzers,
            QueryExecOptions::default(),
        )
        .expect("exec fls");
        assert!(
            res.hits.is_empty(),
            "denying {denied} must return 0 hits for field_masking_span"
        );
    }
}

#[test]
fn repetitive_positions_do_not_blow_up() {
    // 4_000 alternating tokens: near(a, b) must stay linear-ish (debug build finishes quickly).
    let body: &'static str = Box::leak(
        (0..4_000)
            .map(|i| if i % 2 == 0 { "aa" } else { "bb" })
            .collect::<Vec<_>>()
            .join(" ")
            .into_boxed_str(),
    );
    let seg = build_segment(&[doc(body, "t", "a")]);
    let q = near(
        r#"{"span_term":{"body":"aa"}},{"span_term":{"body":"bb"}}"#,
        0,
        false,
    );
    assert_eq!(docs(&seg, &q), vec![0]);
}
