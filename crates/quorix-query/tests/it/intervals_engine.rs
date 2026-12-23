//! Comprehensive unit & integration tests for the intervals query engine:
//! Lucene 10 linear-time minimal-interval engine (`match`, `prefix`, `wildcard`, `fuzzy`,
//! `all_of`, `any_of`, all 8 relational `filter` rules, `use_field`, saturating scoring,
//! linear-time stress test, CBO ordering, and fail-closed FLS/DLS enforcement).

#![deny(unsafe_code)]

use std::collections::BTreeMap;
use std::sync::Arc;

use quorix_analysis::AnalyzerRegistry;
use quorix_common::{DlsFilter, FieldId, FixedBitset, FlsPolicy, SecurityContext, SegmentUlid};
use quorix_index::{
    DlsBitsetProvider, DocValuesSectionWriter, FieldBm25Stats, FieldInfoEntry, FieldInfosProto,
    IndexOptions, NormsWriter, PositionOccurrence, PositionsSectionWriter, PostingInput,
    PostingsSectionWriter, QsegReader, QsegSegmentReader, QsegWriter, SectionKind,
    TermDictSectionWriter, TermMeta, int_to_byte4,
};
use quorix_query::{
    DEFAULT_INTERVAL_K1, DisjunctionIntervalIterator, FilterRelation, FilteringIntervalIterator,
    Interval, IntervalIterator, OrderedIntervalIterator, Query, QueryExecOptions,
    StaticQueryCostStats, TermIntervalIterator, UnorderedIntervalIterator,
    accumulate_interval_freq, estimate_cost, execute_query_on_segment, parse_query_dsl,
    score_interval_freq,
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
    let mut qseg = QsegWriter::new(ulid_from_seed(45_001), doc_count).expect("QsegWriter::new");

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

fn collect_all(iter: &mut dyn IntervalIterator) -> Vec<Interval> {
    let mut out = Vec::new();
    while let Some(iv) = iter.next_interval() {
        out.push(iv);
    }
    // Verify strict monotonicity invariant on every iterator under test.
    for pair in out.windows(2) {
        assert!(
            pair[0].start < pair[1].start && pair[0].end < pair[1].end,
            "minimal interval invariant violated: {:?} followed by {:?}",
            pair[0],
            pair[1]
        );
    }
    out
}

fn run_dsl(seg: &QsegSegmentReader, dsl: &str, sec: &SecurityContext) -> Vec<(u32, f32)> {
    let q = parse_query_dsl(dsl).expect("parse intervals DSL");
    let analyzers = AnalyzerRegistry::with_builtins();
    let res = execute_query_on_segment(&q, seg, sec, &analyzers, QueryExecOptions::default())
        .expect("execute intervals");
    res.hits.into_iter().map(|h| (h.doc_id, h.score)).collect()
}

// ============================================================================
// 1. Minimal-Interval Iterator Unit Semantics
// ============================================================================

#[test]
fn ordered_and_unordered_iterators_minimize_properly() {
    // Ordered: [0,0], [2,2] and [4,4] => minimal [2,4] (gap=1).
    let a = Box::new(TermIntervalIterator::new(vec![0, 2]));
    let b = Box::new(TermIntervalIterator::new(vec![4]));
    let mut ordered = OrderedIntervalIterator::new(vec![a, b]);
    assert_eq!(collect_all(ordered.as_mut()), vec![Interval::new(2, 4, 1)]);

    // Unordered: [0,0], [1,1] and [2,2] => minimal [1,2] (gap=0), dropping dominated [0,2].
    let a = Box::new(TermIntervalIterator::new(vec![0, 1]));
    let b = Box::new(TermIntervalIterator::new(vec![2]));
    let mut unordered = UnorderedIntervalIterator::new(vec![a, b]);
    assert_eq!(
        collect_all(unordered.as_mut()),
        vec![Interval::new(1, 2, 0)]
    );

    // Unordered reversed order: b=[0], a=[1,3] => [0,1] (gap=0).
    let a = Box::new(TermIntervalIterator::new(vec![1, 3]));
    let b = Box::new(TermIntervalIterator::new(vec![0]));
    let mut unordered = UnorderedIntervalIterator::new(vec![a, b]);
    assert_eq!(
        collect_all(unordered.as_mut()),
        vec![Interval::new(0, 1, 0)]
    );
}

#[test]
fn disjunction_drops_dominated_intervals() {
    // [0,5] is dominated by [2,3]; [6,8] is dominated by [6,7].
    struct SliceIter {
        items: Vec<Interval>,
        i: usize,
    }
    impl IntervalIterator for SliceIter {
        fn next_interval(&mut self) -> Option<Interval> {
            let item = self.items.get(self.i).copied()?;
            self.i += 1;
            Some(item)
        }
    }
    let s1 = Box::new(SliceIter {
        items: vec![Interval::new(0, 5, 1), Interval::new(6, 7, 0)],
        i: 0,
    });
    let s2 = Box::new(SliceIter {
        items: vec![Interval::new(2, 3, 0), Interval::new(6, 8, 1)],
        i: 0,
    });
    let mut disj = DisjunctionIntervalIterator::new(vec![s1, s2]);
    assert_eq!(
        collect_all(disj.as_mut()),
        vec![Interval::new(2, 3, 0), Interval::new(6, 7, 0)]
    );
}

#[test]
fn all_eight_relational_filters_exact_boundaries() {
    struct SliceIter {
        items: Vec<Interval>,
        i: usize,
    }
    impl IntervalIterator for SliceIter {
        fn next_interval(&mut self) -> Option<Interval> {
            let item = self.items.get(self.i).copied()?;
            self.i += 1;
            Some(item)
        }
    }
    let make = |items: Vec<(i32, i32)>| -> Box<dyn IntervalIterator> {
        Box::new(SliceIter {
            items: items
                .into_iter()
                .map(|(s, e)| Interval::new(s, e, 0))
                .collect(),
            i: 0,
        })
    };

    let src = vec![(0, 1), (2, 3), (4, 5), (6, 8)];
    let flt = vec![(2, 3), (5, 7)];

    let run = |rel: FilterRelation| -> Vec<(i32, i32)> {
        let mut it = FilteringIntervalIterator::new(make(src.clone()), make(flt.clone()), rel);
        collect_all(it.as_mut())
            .into_iter()
            .map(|iv| (iv.start, iv.end))
            .collect()
    };

    assert_eq!(run(FilterRelation::After), vec![(4, 5), (6, 8)]);
    assert_eq!(run(FilterRelation::Before), vec![(0, 1), (2, 3)]);
    assert_eq!(run(FilterRelation::ContainedBy), vec![(2, 3)]);
    assert_eq!(run(FilterRelation::Containing), vec![(2, 3)]);
    assert_eq!(
        run(FilterRelation::NotContainedBy),
        vec![(0, 1), (4, 5), (6, 8)]
    );
    assert_eq!(
        run(FilterRelation::NotContaining),
        vec![(0, 1), (4, 5), (6, 8)]
    );
    assert_eq!(
        run(FilterRelation::Overlapping),
        vec![(2, 3), (4, 5), (6, 8)]
    );
    assert_eq!(run(FilterRelation::NotOverlapping), vec![(0, 1)]);

    // Empty filter: positive relations match nothing, negative relations keep everything.
    let run_empty = |rel: FilterRelation| -> Vec<(i32, i32)> {
        let mut it = FilteringIntervalIterator::new(make(src.clone()), make(vec![]), rel);
        collect_all(it.as_mut())
            .into_iter()
            .map(|iv| (iv.start, iv.end))
            .collect()
    };
    assert!(run_empty(FilterRelation::After).is_empty());
    assert!(run_empty(FilterRelation::Before).is_empty());
    assert!(run_empty(FilterRelation::ContainedBy).is_empty());
    assert!(run_empty(FilterRelation::Containing).is_empty());
    assert!(run_empty(FilterRelation::Overlapping).is_empty());
    assert_eq!(run_empty(FilterRelation::NotContainedBy), src);
    assert_eq!(run_empty(FilterRelation::NotContaining), src);
    assert_eq!(run_empty(FilterRelation::NotOverlapping), src);
}

// ============================================================================
// 2. DSL Parsing & End-to-End Execution (All 4 Leaves + Combinators + Filters)
// ============================================================================

#[test]
fn filter_script_decides_about_each_interval() {
    let seg = build_segment(&[
        TestDoc::new(&["quick", "fox"], &["alpha"], "a"),
        TestDoc::new(&["the", "quick", "fox"], &["beta"], "b"),
        TestDoc::new(&["the", "quick", "brown", "fox"], &["gamma"], "c"),
    ]);
    let sec = SecurityContext::unrestricted();
    let dsl = |script: &str| {
        r#"{"intervals":{"body":{"match":{"query":"quick fox","filter":{"script":{"source":"SCRIPT"}}}}}}"#
            .replace("SCRIPT", script)
    };
    let docs = |script: &str| -> Vec<u32> {
        let mut docs: Vec<u32> = run_dsl(&seg, &dsl(script), &sec)
            .into_iter()
            .map(|hit| hit.0)
            .collect();
        docs.sort_unstable();
        docs
    };
    assert_eq!(docs("true"), [0, 1, 2]);
    assert!(docs("false").is_empty());
    assert_eq!(docs("interval.start > 0"), [1, 2]);
    assert_eq!(docs("interval.end == 2"), [1]);
    assert_eq!(docs("interval.gaps == 0"), [0, 1]);

    // A script without a boolean answer is an error, not an empty result.
    let query = parse_query_dsl(&dsl("interval.start")).expect("parse");
    let err = execute_query_on_segment(
        &query,
        &seg,
        &sec,
        &AnalyzerRegistry::with_builtins(),
        QueryExecOptions::default(),
    )
    .expect_err("the script returns a number");
    assert_eq!(err.status_code(), 400, "{err:?}");
}

#[test]
fn leaf_sources_match_prefix_wildcard_fuzzy() {
    let seg = build_segment(&[
        TestDoc::new(&["the", "quick", "brown", "fox"], &["alpha"], "a"),
        TestDoc::new(&["a", "quicker", "brwon", "hound"], &["beta"], "b"),
        TestDoc::new(&["lazy", "dog", "sleeps"], &["gamma"], "c"),
    ]);
    let sec = SecurityContext::unrestricted();

    // `match` ordered with max_gaps=0
    let hits = run_dsl(
        &seg,
        r#"{"intervals":{"body":{"match":{"query":"quick brown","max_gaps":0,"ordered":true}}}}"#,
        &sec,
    );
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].0, 0);

    // `prefix`
    let hits = run_dsl(
        &seg,
        r#"{"intervals":{"body":{"prefix":{"prefix":"quick"}}}}"#,
        &sec,
    );
    assert_eq!(hits.len(), 2);
    assert_eq!(hits[0].0, 0);
    assert_eq!(hits[1].0, 1);

    // `wildcard`
    let hits = run_dsl(
        &seg,
        r#"{"intervals":{"body":{"wildcard":{"pattern":"q*er"}}}}"#,
        &sec,
    );
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].0, 1);

    // `fuzzy` (transposition brwon -> brown with fuzziness=AUTO)
    let hits = run_dsl(
        &seg,
        r#"{"intervals":{"body":{"fuzzy":{"term":"brown","fuzziness":"AUTO","transpositions":true}}}}"#,
        &sec,
    );
    assert_eq!(hits.len(), 2);
}

#[test]
fn all_of_any_of_use_field_and_filters_end_to_end() {
    let seg = build_segment(&[
        TestDoc::new(
            &["my", "favorite", "food", "is", "hot", "water"],
            &["recipe"],
            "a",
        ),
        TestDoc::new(
            &["my", "favorite", "food", "is", "cold", "water"],
            &["drink"],
            "b",
        ),
        TestDoc::new(
            &["hot", "water", "is", "my", "favorite", "food"],
            &["tea"],
            "c",
        ),
    ]);
    let sec = SecurityContext::unrestricted();

    // `all_of` ordered with `any_of` child: "my favorite food" before ("hot water" | "cold water")
    let dsl = r#"{
        "intervals": {
            "body": {
                "all_of": {
                    "ordered": true,
                    "max_gaps": 1,
                    "intervals": [
                        { "match": { "query": "my favorite food", "max_gaps": 0, "ordered": true } },
                        { "any_of": { "intervals": [
                            { "match": { "query": "hot water", "max_gaps": 0, "ordered": true } },
                            { "match": { "query": "cold water", "max_gaps": 0, "ordered": true } }
                        ]}}
                    ]
                }
            }
        }
    }"#;
    let hits = run_dsl(&seg, dsl, &sec);
    assert_eq!(hits.len(), 2);
    assert_eq!(hits[0].0, 0);
    assert_eq!(hits[1].0, 1);

    // `filter.not_containing`: match "my water" (unordered, max_gaps=-1) NOT containing "cold"
    let dsl_filter = r#"{
        "intervals": {
            "body": {
                "match": {
                    "query": "my water",
                    "ordered": false,
                    "filter": { "not_containing": { "match": "cold" } }
                }
            }
        }
    }"#;
    let hits = run_dsl(&seg, dsl_filter, &sec);
    assert_eq!(hits.len(), 2);
    // Doc 2 ("water is my", gap=1) is tighter than doc 0 ("my ... water", gap=4), so it ranks first.
    assert_eq!(hits[0].0, 2);
    assert_eq!(hits[1].0, 0);
    assert!(hits[0].1 > hits[1].1);

    // `use_field` overriding default field `body` -> `title`
    let hits = run_dsl(
        &seg,
        r#"{"intervals":{"body":{"match":{"query":"recipe","use_field":"title"}}}}"#,
        &sec,
    );
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].0, 0);
}

#[test]
fn saturating_score_is_monotonic_and_bounded_by_boost() {
    let seg = build_segment(&[
        TestDoc::new(&["alpha", "beta"], &[], "a"), // 1 exact match (gaps=0)
        TestDoc::new(&["alpha", "x", "beta"], &[], "a"), // 1 sloppy match (gaps=1)
        TestDoc::new(&["alpha", "beta", "alpha", "beta"], &[], "a"), // 2 exact matches
    ]);
    let sec = SecurityContext::unrestricted();

    let boost = 2.5_f32;
    let hits = run_dsl(
        &seg,
        &format!(
            r#"{{"intervals":{{"body":{{"match":{{"query":"alpha beta","ordered":true}},"boost":{boost}}}}}}}"#
        ),
        &sec,
    );
    assert_eq!(hits.len(), 3);
    let score_by_doc: BTreeMap<u32, f32> = hits.into_iter().collect();
    let s_exact1 = score_by_doc[&0];
    let s_sloppy1 = score_by_doc[&1];
    let s_exact2 = score_by_doc[&2];

    assert!(s_sloppy1 < s_exact1, "gap must reduce score");
    assert!(s_exact1 < s_exact2, "more matches must increase score");
    assert!(s_exact2 < boost, "score must stay strictly below boost");

    let expected_exact1 = score_interval_freq(1.0, boost, DEFAULT_INTERVAL_K1);
    assert!((s_exact1 - expected_exact1).abs() < 1e-6);
}

#[test]
fn deep_nested_all_of_any_of_stress_test_matches() {
    // 2000 repetitive alternating tokens with nested all_of / any_of.
    let n = 1000_u32;
    let mut a_pos = Vec::with_capacity(n as usize);
    let mut b_pos = Vec::with_capacity(n as usize);
    let mut c_pos = Vec::with_capacity(n as usize);
    for i in 0..n {
        a_pos.push(i * 3);
        b_pos.push(i * 3 + 1);
        c_pos.push(i * 3 + 2);
    }

    let ab = OrderedIntervalIterator::new(vec![
        Box::new(TermIntervalIterator::from_sorted_unique(a_pos.clone())),
        Box::new(TermIntervalIterator::from_sorted_unique(b_pos.clone())),
    ]);
    let bc = UnorderedIntervalIterator::new(vec![
        Box::new(TermIntervalIterator::from_sorted_unique(b_pos.clone())),
        Box::new(TermIntervalIterator::from_sorted_unique(c_pos.clone())),
    ]);
    let disj = DisjunctionIntervalIterator::new(vec![ab, bc]);
    let mut root = OrderedIntervalIterator::new(vec![
        disj,
        Box::new(TermIntervalIterator::from_sorted_unique(c_pos)),
    ]);
    let (matched, freq) = accumulate_interval_freq(root.as_mut());

    assert!(matched);
    assert!(freq > 0.0);
}

#[test]
fn fls_and_dls_fail_closed_and_cbo_penalizes_intervals() {
    let seg = build_segment(&[
        TestDoc::new(&["secret", "data"], &["pub"], "a"),
        TestDoc::new(&["secret", "data"], &["pub"], "b"),
    ]);

    // FLS denying `body` returns 0 hits.
    let fls_sec =
        SecurityContext::unrestricted().with_fls(FlsPolicy::Exclude(vec!["body".to_owned()]));
    let hits = run_dsl(
        &seg,
        r#"{"intervals":{"body":{"match":"secret data"}}}"#,
        &fls_sec,
    );
    assert!(hits.is_empty(), "FLS-denied field must return 0 hits");

    // DLS allowing only doc 1 excludes doc 0 (enforced via segment-scoped DLS bitset).
    let mut dls_bits = FixedBitset::new_empty(2);
    dls_bits.set(1);
    let dls_seg = build_segment_with_dls(
        &[
            TestDoc::new(&["secret", "data"], &["pub"], "a"),
            TestDoc::new(&["secret", "data"], &["pub"], "b"),
        ],
        dls_bits,
    );
    let dls_sec = SecurityContext::unrestricted().with_dls(DlsFilter::Predicate {
        expr_hash: 1,
        raw_query_json: r#"{"term":{"tag":"b"}}"#.to_owned(),
        has_user_substitution: false,
    });
    let hits = run_dsl(
        &dls_seg,
        r#"{"intervals":{"body":{"match":"secret data"}}}"#,
        &dls_sec,
    );
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].0, 1);

    // CBO cost estimate assigns higher cost to `intervals` than exact `term`.
    let q_int = parse_query_dsl(r#"{"intervals":{"body":{"match":"secret"}}}"#).expect("parse");
    let q_term = parse_query_dsl(r#"{"term":{"tag":"a"}}"#).expect("parse");
    let stats = StaticQueryCostStats::new(1_000);
    assert!(matches!(q_int, Query::Intervals(_)));
    assert!(estimate_cost(&q_int, &stats) > estimate_cost(&q_term, &stats));
}
