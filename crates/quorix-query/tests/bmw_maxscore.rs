//! Exact Top-K parity between Block-Max WAND, `MaxScoreBulkScorer` and the exhaustive
//! vectorized micro-batch engine.

#![deny(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use quorix_analysis::AnalyzerRegistry;
use quorix_common::{DlsFilter, FieldId, FixedBitset, SecurityContext, SegmentUlid};
use quorix_index::{
    DlsBitsetProvider, FieldBm25Stats, FieldInfoEntry, FieldInfosProto, LiveDocs, NormsWriter,
    PostingInput, PostingsSectionWriter, QsegReader, QsegSegmentReader, QsegWriter, SectionKind,
    SegmentReader, TermDictSectionWriter, TermMeta, int_to_byte4,
};
use quorix_query::{
    BMW_MAX_TERMS, DisjunctionStrategy, Query, TopKSearchOptions, TopKSearchResult,
    TotalHitsRelation, TrackTotalHits, execute_top_k_on_segment, execute_top_k_on_shard,
    parse_query_dsl,
};

#[cfg(miri)]
const BIG_DOCS: u32 = 320;
#[cfg(not(miri))]
const BIG_DOCS: u32 = 40_000;

#[cfg(miri)]
const SMALL_COUNT: u64 = 20;
#[cfg(not(miri))]
const SMALL_COUNT: u64 = 200;

struct Dls(Arc<FixedBitset>);
impl DlsBitsetProvider for Dls {
    fn dls_bitset(&self, _u: SegmentUlid, _s: &SecurityContext) -> Option<Arc<FixedBitset>> {
        Some(Arc::clone(&self.0))
    }
}

fn ulid(seed: u64) -> SegmentUlid {
    let mut b = [0u8; 16];
    b[..8].copy_from_slice(&seed.to_be_bytes());
    b[8..].copy_from_slice(&seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).to_be_bytes());
    SegmentUlid::from_bytes(b)
}

fn mix(mut x: u64) -> u64 {
    x ^= x >> 33;
    x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
    x ^= x >> 33;
    x = x.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    x ^ (x >> 33)
}

struct Spec {
    seed: u64,
    doc_count: u32,
    vocab: Vec<String>,
    /// Per doc: `(term_id, tf)` pairs.
    docs: Vec<Vec<(u32, u32)>>,
    doc_len: Vec<u32>,
    dense: BTreeSet<String>,
    deleted: Vec<u32>,
    hidden: Vec<u32>,
}

fn build(spec: &Spec) -> QsegSegmentReader {
    let id = ulid(spec.seed);
    let mut qseg = QsegWriter::new(id, spec.doc_count).unwrap();
    qseg.add_field_infos(&FieldInfosProto {
        schema_version: 1,
        fields: vec![FieldInfoEntry {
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
        }],
    })
    .unwrap();
    let mut by_term: BTreeMap<&str, Vec<(u32, u32)>> = BTreeMap::new();
    let mut norms = Vec::with_capacity(spec.doc_count as usize);
    let mut ttf = 0_u64;
    let mut dc = 0_u64;
    for d in 0..spec.doc_count {
        let len = spec.doc_len[d as usize].max(1);
        norms.push(int_to_byte4(len));
        if !spec.docs[d as usize].is_empty() {
            dc += 1;
            ttf += u64::from(len);
        }
        for &(t, tf) in &spec.docs[d as usize] {
            by_term
                .entry(spec.vocab[t as usize].as_str())
                .or_default()
                .push((d, tf));
        }
    }
    let mut nw = NormsWriter::new(spec.doc_count).unwrap();
    nw.add_field(FieldId::new(1), norms.clone()).unwrap();
    let mut pw = PostingsSectionWriter::new();
    let mut tw = TermDictSectionWriter::new();
    let mut entries: Vec<(Vec<u8>, TermMeta)> = Vec::new();
    for (term, list) in &by_term {
        let inputs: Vec<PostingInput> = list
            .iter()
            .map(|&(d, tf)| PostingInput::new(d, tf, norms[d as usize]))
            .collect();
        let meta = if spec.dense.contains(*term) {
            pw.write_term_dense_bitset(&inputs, true).unwrap()
        } else {
            pw.write_term(&inputs, true).unwrap()
        };
        entries.push((term.as_bytes().to_vec(), TermMeta::from(&meta)));
    }
    tw.write_field(
        1,
        u64::from(spec.doc_count),
        entries.iter().map(|(k, m)| (k.as_slice(), *m)),
    )
    .unwrap();
    let (td, _) = tw.finish().unwrap();
    qseg.set_field_stats(vec![FieldBm25Stats {
        field_id: 1,
        doc_count: dc,
        sum_total_term_freq: ttf,
        sum_doc_freq: by_term.values().map(|v| v.len() as u64).sum(),
    }]);
    qseg.add_section(SectionKind::TermDictFst, td).unwrap();
    qseg.add_section(SectionKind::Postings, pw.finish())
        .unwrap();
    nw.finish_into_qseg(&mut qseg).unwrap();
    let (bundle, _) = qseg.into_bytes().unwrap();
    let reader = Arc::new(QsegReader::open_bytes(bundle).unwrap());
    let live = if spec.deleted.is_empty() {
        None
    } else {
        let mut l = LiveDocs::new_all_live(id, spec.doc_count).unwrap();
        for &d in &spec.deleted {
            l.delete(d).unwrap();
        }
        Some(Arc::new(l))
    };
    let dls: Option<Arc<dyn DlsBitsetProvider>> = if spec.hidden.is_empty() {
        None
    } else {
        let mut allowed = FixedBitset::new_all_set(spec.doc_count);
        for &d in &spec.hidden {
            allowed.clear(d);
        }
        Some(Arc::new(Dls(Arc::new(allowed))))
    };
    QsegSegmentReader::from_qseg(reader, live, dls).unwrap()
}

/// Zipf-like corpus: term `j` appears in `~ 1/(j+1)` of the documents; clustered "hot" docs
/// carry high `tf` and short length so block maxima vary strongly across blocks.
fn corpus(seed: u64, doc_count: u32, n_terms: usize) -> Spec {
    let vocab: Vec<String> = (0..n_terms).map(|j| format!("t{j:02}")).collect();
    let mut docs = Vec::with_capacity(doc_count as usize);
    let mut doc_len = Vec::with_capacity(doc_count as usize);
    for d in 0..doc_count {
        let h = mix(seed ^ (u64::from(d) << 8));
        let hot = (d / 700) % 9 == 4 && h.is_multiple_of(3);
        let mut len = 8 + (h % 60) as u32;
        let mut row = Vec::new();
        let mut sum = 0_u32;
        for j in 0..n_terms {
            let hj = mix(h ^ ((j as u64 + 1) * 0x1234_5678_9abc));
            let p = 1 + (j as u64) * 2; // 1/(2j+1)
            if hj.is_multiple_of(p) || (hot && j < 6 && hj.is_multiple_of(2)) {
                let tf = if hot {
                    4 + (hj >> 8) as u32 % 6
                } else {
                    1 + (hj >> 8) as u32 % 3
                };
                row.push((j as u32, tf));
                sum += tf;
            }
        }
        if hot {
            len = len.min(14);
        }
        len = len.max(sum);
        doc_len.push(len);
        docs.push(row);
    }
    Spec {
        seed,
        doc_count,
        vocab,
        docs,
        doc_len,
        dense: BTreeSet::new(),
        deleted: Vec::new(),
        hidden: Vec::new(),
    }
}

fn should_query(terms: &[&str], msm: Option<usize>, boost: f32) -> Query {
    let clauses: Vec<String> = terms
        .iter()
        .enumerate()
        .map(|(i, t)| {
            let b = 1.0 + (i as f32) * 0.25;
            format!(r#"{{"term":{{"title":{{"value":"{t}","boost":{b}}}}}}}"#)
        })
        .collect();
    let msm = msm.map_or(String::new(), |m| format!(r#","minimum_should_match":{m}"#));
    let json = format!(
        r#"{{"bool":{{"should":[{}]{msm},"boost":{boost}}}}}"#,
        clauses.join(",")
    );
    parse_query_dsl(&json).unwrap()
}

#[allow(clippy::too_many_arguments)]
fn run(
    q: &Query,
    segs: &[&dyn SegmentReader],
    strat: Option<DisjunctionStrategy>,
    from: usize,
    size: usize,
    track: TrackTotalHits,
    an: &AnalyzerRegistry,
    sec: &SecurityContext,
) -> TopKSearchResult {
    let mut o = TopKSearchOptions::new(an, sec);
    o.from = from;
    o.size = size;
    o.track_total_hits = track;
    o.force_strategy = strat;
    execute_top_k_on_shard(q, segs, o).unwrap()
}

fn key(r: &TopKSearchResult) -> Vec<(usize, u32, u32)> {
    r.hits
        .iter()
        .map(|h| (h.segment_index, h.doc_id, h.score.to_bits()))
        .collect()
}

struct Env {
    an: AnalyzerRegistry,
    sec: SecurityContext,
}

fn env() -> Env {
    Env {
        an: AnalyzerRegistry::with_builtins(),
        sec: SecurityContext::unrestricted(),
    }
}

/// Asserts BMW / MaxScore / auto-routed results equal the exhaustive baseline.
fn assert_parity(q: &Query, segs: &[&dyn SegmentReader], track: TrackTotalHits, e: &Env) {
    #[cfg(miri)]
    let sizes = [10_usize, 0];
    #[cfg(not(miri))]
    let sizes = [10_usize, 100, 0];
    for size in sizes {
        let base = run(
            q,
            segs,
            Some(DisjunctionStrategy::Exhaustive),
            0,
            size,
            track,
            &e.an,
            &e.sec,
        );
        assert_eq!(base.strategy, DisjunctionStrategy::Exhaustive);
        for strat in [
            Some(DisjunctionStrategy::BlockMaxWand),
            Some(DisjunctionStrategy::MaxScoreBulk),
            None,
        ] {
            let got = run(q, segs, strat, 0, size, track, &e.an, &e.sec);
            assert_eq!(key(&got), key(&base), "hits strat={strat:?} size={size}");
            assert_eq!(
                got.total_hits, base.total_hits,
                "total_hits strat={strat:?} size={size}"
            );
            assert_eq!(
                got.max_score.map(f32::to_bits),
                base.max_score.map(f32::to_bits)
            );
            if track == TrackTotalHits::Accurate {
                assert_eq!(got.total_hits.relation, TotalHitsRelation::Eq);
                if let Some(s) = got.bmw_stats {
                    assert_eq!(s.blocks_skipped, 0);
                }
            }
        }
    }
}

#[test]
fn bmw_and_maxscore_match_exhaustive_single_segment() {
    let e = env();
    let mut spec = corpus(7, BIG_DOCS, 8);
    spec.dense.insert("t00".to_owned());
    let seg = build(&spec);
    let segs: [&dyn SegmentReader; 1] = [&seg];
    let queries = [
        should_query(&["t00", "t01", "t02"], None, 1.0),
        should_query(&["t01", "t02", "t03", "t05"], Some(2), 1.0),
        should_query(&["t02", "t03", "t04"], None, 2.5),
        should_query(&["t00", "t07"], Some(2), 0.5),
    ];
    #[cfg(miri)]
    let (queries, tracks) = (
        &queries[..2],
        vec![TrackTotalHits::Count(SMALL_COUNT), TrackTotalHits::Accurate],
    );
    #[cfg(not(miri))]
    let (queries, tracks) = (
        &queries[..],
        vec![
            TrackTotalHits::DEFAULT,
            TrackTotalHits::Count(SMALL_COUNT),
            TrackTotalHits::Accurate,
        ],
    );
    for q in queries {
        for &track in &tracks {
            assert_parity(q, &segs, track, &e);
        }
    }
}

#[test]
fn match_and_term_queries_route_and_match() {
    let e = env();
    let spec = corpus(11, BIG_DOCS, 8);
    let seg = build(&spec);
    let segs: [&dyn SegmentReader; 1] = [&seg];
    for json in [
        r#"{"match":{"title":"t01 t02 t03"}}"#,
        r#"{"match":{"title":{"query":"t00 t03 t04 t05","minimum_should_match":2,"boost":1.7}}}"#,
        r#"{"term":{"title":"t01"}}"#,
        r#"{"term":{"title":{"value":"t02","boost":3.0}}}"#,
    ] {
        let q = parse_query_dsl(json).unwrap();
        for track in [TrackTotalHits::Count(SMALL_COUNT), TrackTotalHits::Accurate] {
            assert_parity(&q, &segs, track, &e);
        }
    }
    let r = execute_top_k_on_segment(
        &parse_query_dsl(r#"{"match":{"title":"t01 t02 t03"}}"#).unwrap(),
        &seg,
        TopKSearchOptions::new(&e.an, &e.sec),
    )
    .unwrap();
    assert_eq!(r.strategy, DisjunctionStrategy::BlockMaxWand);
}

#[test]
fn deletes_and_dls_are_respected() {
    let mut e = env();
    e.sec.dls = DlsFilter::Predicate {
        expr_hash: 42,
        raw_query_json: r#"{"term":{"dls":"allow"}}"#.to_owned(),
        has_user_substitution: false,
    };
    let mut spec = corpus(19, BIG_DOCS, 8);
    spec.deleted = (0..BIG_DOCS).filter(|d| d % 7 == 3).collect();
    spec.hidden = (0..BIG_DOCS).filter(|d| d % 11 == 5 || *d < 40).collect();
    spec.dense.insert("t01".to_owned());
    let seg = build(&spec);
    let segs: [&dyn SegmentReader; 1] = [&seg];
    let q = should_query(&["t01", "t02", "t03"], None, 1.0);
    assert_parity(&q, &segs, TrackTotalHits::Count(SMALL_COUNT), &e);
    assert_parity(&q, &segs, TrackTotalHits::Accurate, &e);
    let r = run(
        &q,
        &segs,
        None,
        0,
        BIG_DOCS as usize,
        TrackTotalHits::Accurate,
        &e.an,
        &e.sec,
    );
    for h in &r.hits {
        assert_ne!(h.doc_id % 7, 3);
        assert!(h.doc_id % 11 != 5 && h.doc_id >= 40);
    }
}

#[test]
fn exact_score_ties_use_deterministic_order() {
    let e = env();
    let n = BIG_DOCS.min(4_000);
    let docs: Vec<Vec<(u32, u32)>> = (0..n)
        .map(|d| {
            if d % 3 == 0 {
                vec![(0, 2), (1, 1)]
            } else {
                vec![(0, 2)]
            }
        })
        .collect();
    let spec = Spec {
        seed: 3,
        doc_count: n,
        vocab: vec!["t00".into(), "t01".into()],
        docs,
        doc_len: vec![10; n as usize],
        dense: BTreeSet::new(),
        deleted: Vec::new(),
        hidden: Vec::new(),
    };
    let a = build(&spec);
    let mut spec_b = spec;
    spec_b.seed = 4;
    let b = build(&spec_b);
    let segs: [&dyn SegmentReader; 2] = [&a, &b];
    let q = should_query(&["t00", "t01"], None, 1.0);
    assert_parity(&q, &segs, TrackTotalHits::Count(SMALL_COUNT / 4), &e);
    let r = run(
        &q,
        &segs,
        Some(DisjunctionStrategy::BlockMaxWand),
        0,
        10,
        TrackTotalHits::Count(SMALL_COUNT / 4),
        &e.an,
        &e.sec,
    );
    let order: Vec<(usize, u32)> = r.hits.iter().map(|h| (h.segment_index, h.doc_id)).collect();
    // Highest-scoring docs are `d % 3 == 0`; ties resolve by (segment, doc) ascending.
    assert_eq!(order[0], (0, 0));
    assert_eq!(order[1], (0, 3));
}

#[test]
fn multi_segment_threshold_sharing_prunes_later_segments() {
    let e = env();
    let mut hi = corpus(31, BIG_DOCS, 6);
    // Segment 0: strong, short docs for the queried terms.
    for d in 0..hi.doc_count as usize {
        if d % 2 == 0 {
            hi.docs[d] = vec![(0, 9), (1, 9), (2, 9)];
            hi.doc_len[d] = 28;
        }
    }
    let mut lo = corpus(32, BIG_DOCS, 6);
    for len in &mut lo.doc_len {
        *len = (*len).max(150);
    }
    let s0 = build(&hi);
    let s1 = build(&lo);
    let segs: [&dyn SegmentReader; 2] = [&s0, &s1];
    let q = should_query(&["t00", "t01", "t02"], None, 1.0);
    assert_parity(&q, &segs, TrackTotalHits::Count(SMALL_COUNT), &e);
    assert_parity(&q, &segs, TrackTotalHits::Accurate, &e);
    let r = run(
        &q,
        &segs,
        Some(DisjunctionStrategy::BlockMaxWand),
        0,
        10,
        TrackTotalHits::Count(SMALL_COUNT),
        &e.an,
        &e.sec,
    );
    assert_eq!(r.total_hits.relation, TotalHitsRelation::Gte);
    assert_eq!(r.total_hits.value, SMALL_COUNT);
    let st = r.bmw_stats.unwrap();
    assert!(st.blocks_skipped > 0 || st.windows_skipped > 0, "{st:?}");
    assert!(r.hits.iter().all(|h| h.segment_index == 0));
}

#[test]
fn many_term_disjunction_routes_to_maxscore_and_matches() {
    let e = env();
    let spec = corpus(41, BIG_DOCS, if cfg!(miri) { 17 } else { 20 });
    let seg = build(&spec);
    let segs: [&dyn SegmentReader; 1] = [&seg];
    let names: Vec<String> = (0..16).map(|j| format!("t{j:02}")).collect();
    let refs: Vec<&str> = names.iter().map(String::as_str).collect();
    assert!(refs.len() > BMW_MAX_TERMS);
    for msm in [None, Some(2)] {
        let q = should_query(&refs, msm, 1.0);
        let auto = run(
            &q,
            &segs,
            None,
            0,
            10,
            TrackTotalHits::Count(SMALL_COUNT),
            &e.an,
            &e.sec,
        );
        assert_eq!(auto.strategy, DisjunctionStrategy::MaxScoreBulk);
        assert_parity(&q, &segs, TrackTotalHits::Count(SMALL_COUNT), &e);
        assert_parity(&q, &segs, TrackTotalHits::Accurate, &e);
    }
    let acc = run(
        &should_query(&refs, None, 1.0),
        &segs,
        None,
        0,
        10,
        TrackTotalHits::Accurate,
        &e.an,
        &e.sec,
    );
    assert_eq!(acc.strategy, DisjunctionStrategy::Exhaustive);
    assert_eq!(acc.total_hits.relation, TotalHitsRelation::Eq);
}

#[test]
fn accurate_disables_pruning_and_counts_exactly() {
    let e = env();
    let spec = corpus(51, BIG_DOCS, 6);
    let seg = build(&spec);
    let segs: [&dyn SegmentReader; 1] = [&seg];
    let q = should_query(&["t00", "t01", "t02"], None, 1.0);
    let expected = spec
        .docs
        .iter()
        .filter(|row| row.iter().any(|&(t, _)| t <= 2))
        .count() as u64;
    for strat in [
        DisjunctionStrategy::BlockMaxWand,
        DisjunctionStrategy::MaxScoreBulk,
        DisjunctionStrategy::Exhaustive,
    ] {
        let r = run(
            &q,
            &segs,
            Some(strat),
            0,
            10,
            TrackTotalHits::Accurate,
            &e.an,
            &e.sec,
        );
        assert_eq!(r.total_hits.value, expected, "{strat:?}");
        assert_eq!(r.total_hits.relation, TotalHitsRelation::Eq);
        if let Some(s) = r.bmw_stats {
            assert_eq!(s.blocks_skipped, 0);
            assert_eq!(s.windows_skipped, 0);
        }
        if let Some(s) = r.max_score_stats {
            assert_eq!(s.windows_skipped, 0);
        }
    }
    // `from` + `size` paging.
    let page = run(
        &q,
        &segs,
        None,
        5,
        5,
        TrackTotalHits::Accurate,
        &e.an,
        &e.sec,
    );
    let all = run(
        &q,
        &segs,
        None,
        0,
        10,
        TrackTotalHits::Accurate,
        &e.an,
        &e.sec,
    );
    assert_eq!(key(&page), key(&all)[5..10].to_vec());
}

#[test]
fn non_disjunction_shapes_fall_back_to_exhaustive() {
    let e = env();
    let spec = corpus(61, BIG_DOCS, 6);
    let seg = build(&spec);
    let q = parse_query_dsl(
        r#"{"bool":{"must":[{"term":{"title":"t00"}}],"should":[{"term":{"title":"t01"}}]}}"#,
    )
    .unwrap();
    let r = execute_top_k_on_segment(&q, &seg, TopKSearchOptions::new(&e.an, &e.sec)).unwrap();
    assert_eq!(r.strategy, DisjunctionStrategy::Exhaustive);
    assert_eq!(r.exec_stats.segments_searched, 1);
}

struct MultiFieldSpec {
    seed: u64,
    doc_count: u32,
    title_vocab: Vec<String>,
    desc_vocab: Vec<String>,
    title_docs: Vec<Vec<(u32, u32)>>,
    desc_docs: Vec<Vec<(u32, u32)>>,
    title_len: Vec<u32>,
    desc_len: Vec<u32>,
    title_dense: BTreeSet<String>,
    desc_dense: BTreeSet<String>,
    deleted: Vec<u32>,
    hidden: Vec<u32>,
}

fn build_multi_field(spec: &MultiFieldSpec) -> QsegSegmentReader {
    let id = ulid(spec.seed);
    let mut qseg = QsegWriter::new(id, spec.doc_count).unwrap();
    qseg.add_field_infos(&FieldInfosProto {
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
                name: "description".to_owned(),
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
        ],
    })
    .unwrap();

    let mut nw = NormsWriter::new(spec.doc_count).unwrap();
    let mut pw = PostingsSectionWriter::new();
    let mut tw = TermDictSectionWriter::new();
    let mut stats = Vec::with_capacity(2);

    for (field_id, vocab, docs, lens, dense) in [
        (
            1_u32,
            &spec.title_vocab,
            &spec.title_docs,
            &spec.title_len,
            &spec.title_dense,
        ),
        (
            2_u32,
            &spec.desc_vocab,
            &spec.desc_docs,
            &spec.desc_len,
            &spec.desc_dense,
        ),
    ] {
        let mut by_term: BTreeMap<&str, Vec<(u32, u32)>> = BTreeMap::new();
        let mut norms = Vec::with_capacity(spec.doc_count as usize);
        let mut ttf = 0_u64;
        let mut dc = 0_u64;
        for d in 0..spec.doc_count {
            let len = lens[d as usize].max(1);
            norms.push(int_to_byte4(len));
            if !docs[d as usize].is_empty() {
                dc += 1;
                ttf += u64::from(len);
            }
            for &(t, tf) in &docs[d as usize] {
                by_term
                    .entry(vocab[t as usize].as_str())
                    .or_default()
                    .push((d, tf));
            }
        }
        nw.add_field(FieldId::new(field_id), norms.clone()).unwrap();
        let mut entries: Vec<(Vec<u8>, TermMeta)> = Vec::new();
        for (term, list) in &by_term {
            let inputs: Vec<PostingInput> = list
                .iter()
                .map(|&(d, tf)| PostingInput::new(d, tf, norms[d as usize]))
                .collect();
            let meta = if dense.contains(*term) {
                pw.write_term_dense_bitset(&inputs, true).unwrap()
            } else {
                pw.write_term(&inputs, true).unwrap()
            };
            entries.push((term.as_bytes().to_vec(), TermMeta::from(&meta)));
        }
        tw.write_field(
            field_id,
            u64::from(spec.doc_count),
            entries.iter().map(|(k, m)| (k.as_slice(), *m)),
        )
        .unwrap();
        stats.push(FieldBm25Stats {
            field_id,
            doc_count: dc,
            sum_total_term_freq: ttf,
            sum_doc_freq: by_term.values().map(|v| v.len() as u64).sum(),
        });
    }

    let (td, _) = tw.finish().unwrap();
    qseg.set_field_stats(stats);
    qseg.add_section(SectionKind::TermDictFst, td).unwrap();
    qseg.add_section(SectionKind::Postings, pw.finish())
        .unwrap();
    nw.finish_into_qseg(&mut qseg).unwrap();
    let (bundle, _) = qseg.into_bytes().unwrap();
    let reader = Arc::new(QsegReader::open_bytes(bundle).unwrap());
    let live = if spec.deleted.is_empty() {
        None
    } else {
        let mut l = LiveDocs::new_all_live(id, spec.doc_count).unwrap();
        for &d in &spec.deleted {
            l.delete(d).unwrap();
        }
        Some(Arc::new(l))
    };
    let dls: Option<Arc<dyn DlsBitsetProvider>> = if spec.hidden.is_empty() {
        None
    } else {
        let mut allowed = FixedBitset::new_all_set(spec.doc_count);
        for &d in &spec.hidden {
            allowed.clear(d);
        }
        Some(Arc::new(Dls(Arc::new(allowed))))
    };
    QsegSegmentReader::from_qseg(reader, live, dls).unwrap()
}

fn dls_env() -> Env {
    let mut e = env();
    e.sec.dls = DlsFilter::Predicate {
        expr_hash: 99,
        raw_query_json: r#"{"term":{"dls":"tenant_a"}}"#.to_owned(),
        has_user_substitution: false,
    };
    e
}

fn tied_single_field_spec(seed: u64, doc_count: u32, with_deletes_dls: bool, dense: bool) -> Spec {
    let vocab = vec!["espresso".into(), "machine".into(), "grinder".into()];
    let mut docs = Vec::with_capacity(doc_count as usize);
    let mut doc_len = Vec::with_capacity(doc_count as usize);
    for d in 0..doc_count {
        // Every matching doc shares identical (tf, norm) so scores tie exactly across all windows.
        let row = match d % 10 {
            0..=2 => vec![(0, 1), (1, 1)],
            3 => vec![(0, 1), (1, 1), (2, 1)],
            4 => vec![(0, 1)],
            _ => Vec::new(),
        };
        doc_len.push(6);
        docs.push(row);
    }
    let mut dense_set = BTreeSet::new();
    if dense {
        dense_set.insert("espresso".to_owned());
        dense_set.insert("machine".to_owned());
    }
    let deleted = if with_deletes_dls {
        (0..doc_count).filter(|d| d % 13 == 0).collect()
    } else {
        Vec::new()
    };
    let hidden = if with_deletes_dls {
        (0..doc_count).filter(|d| d % 17 == 1 || *d < 15).collect()
    } else {
        Vec::new()
    };
    Spec {
        seed,
        doc_count,
        vocab,
        docs,
        doc_len,
        dense: dense_set,
        deleted,
        hidden,
    }
}

#[test]
fn tie_aware_pruning_skips_tied_windows_and_matches_exhaustive() {
    let tracks = [
        TrackTotalHits::Count(1), // track_total_hits: false
        TrackTotalHits::Count(5),
        TrackTotalHits::DEFAULT, // Count(10_000)
        TrackTotalHits::Accurate,
    ];
    #[cfg(miri)]
    let sizes = [1_usize, 10];
    #[cfg(not(miri))]
    let sizes = [1_usize, 10, 100];

    for (with_dls, dense) in [(false, false), (true, false), (false, true)] {
        let seg = build(&tied_single_field_spec(71, BIG_DOCS, with_dls, dense));
        let segs: [&dyn SegmentReader; 1] = [&seg];
        let e = if with_dls { dls_env() } else { env() };
        let q_match = parse_query_dsl(r#"{"match":{"title":"espresso machine"}}"#).unwrap();
        let q_bmw = parse_query_dsl(
            r#"{"bool":{"should":[{"term":{"title":"espresso"}},{"term":{"title":"machine"}},{"term":{"title":"grinder"}}]}}"#,
        )
        .unwrap();

        for (q, expected_default) in [
            (&q_match, DisjunctionStrategy::MaxScoreBulk),
            (&q_bmw, DisjunctionStrategy::BlockMaxWand),
        ] {
            for &track in &tracks {
                for &k in &sizes {
                    let base = run(
                        q,
                        &segs,
                        Some(DisjunctionStrategy::Exhaustive),
                        0,
                        k,
                        track,
                        &e.an,
                        &e.sec,
                    );
                    let got = run(q, &segs, None, 0, k, track, &e.an, &e.sec);
                    assert_eq!(
                        key(&got),
                        key(&base),
                        "hits parity dls={with_dls} dense={dense} k={k} track={track:?}"
                    );
                    assert_eq!(
                        got.total_hits, base.total_hits,
                        "total parity dls={with_dls} dense={dense} k={k} track={track:?}"
                    );
                    assert_eq!(
                        got.max_score.map(f32::to_bits),
                        base.max_score.map(f32::to_bits)
                    );
                    if track == TrackTotalHits::Accurate {
                        assert_eq!(got.strategy, DisjunctionStrategy::Exhaustive);
                    } else {
                        assert_eq!(got.strategy, expected_default);
                    }
                    #[cfg(not(miri))]
                    if matches!(track, TrackTotalHits::Count(1) | TrackTotalHits::Count(5))
                        || (track == TrackTotalHits::DEFAULT && !with_dls)
                    {
                        if let Some(st) = got.max_score_stats {
                            assert!(
                                st.windows_skipped > 0,
                                "expected tied MaxScore windows skipped for dls={with_dls} dense={dense} k={k} track={track:?}: {st:?}"
                            );
                        }
                        if let Some(st) = got.bmw_stats {
                            assert!(
                                st.windows_skipped > 0 || st.blocks_skipped > 0,
                                "expected tied BMW skips for dls={with_dls} dense={dense} k={k} track={track:?}: {st:?}"
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn dismax_and_multi_match_best_fields_match_exhaustive_and_skip() {
    let tracks = [
        TrackTotalHits::Count(1), // track_total_hits: false
        TrackTotalHits::Count(5),
        TrackTotalHits::DEFAULT, // Count(10_000)
        TrackTotalHits::Accurate,
    ];
    #[cfg(miri)]
    let sizes = [1_usize, 10];
    #[cfg(not(miri))]
    let sizes = [1_usize, 10, 100];

    for with_dls in [false, true] {
        let mut title_docs = Vec::with_capacity(BIG_DOCS as usize);
        let mut desc_docs = Vec::with_capacity(BIG_DOCS as usize);
        let mut title_len = Vec::with_capacity(BIG_DOCS as usize);
        let mut desc_len = Vec::with_capacity(BIG_DOCS as usize);
        for d in 0..BIG_DOCS {
            // Identical (tf, norm) across most matching docs to produce heavy score ties.
            let t_row = match d % 8 {
                0..=2 => vec![(0, 1), (1, 1), (2, 1)],
                3 => vec![(0, 1)],
                4 => vec![(2, 1)],
                _ => Vec::new(),
            };
            let d_row = match d % 6 {
                0..=2 => vec![(0, 1), (1, 1), (2, 1)],
                3 => vec![(1, 1)],
                _ => Vec::new(),
            };
            title_docs.push(t_row);
            desc_docs.push(d_row);
            title_len.push(5);
            desc_len.push(12);
        }
        let spec = MultiFieldSpec {
            seed: if with_dls { 82 } else { 81 },
            doc_count: BIG_DOCS,
            title_vocab: vec!["ceramic".into(), "barista".into(), "brewing".into()],
            desc_vocab: vec!["ceramic".into(), "barista".into(), "brewing".into()],
            title_docs,
            desc_docs,
            title_len,
            desc_len,
            title_dense: BTreeSet::from(["ceramic".to_owned()]),
            desc_dense: BTreeSet::new(),
            deleted: if with_dls {
                (0..BIG_DOCS).filter(|d| d % 11 == 2).collect()
            } else {
                Vec::new()
            },
            hidden: if with_dls {
                (0..BIG_DOCS).filter(|d| d % 19 == 3 || *d < 12).collect()
            } else {
                Vec::new()
            },
        };
        let seg = build_multi_field(&spec);
        let segs: [&dyn SegmentReader; 1] = [&seg];
        let e = if with_dls { dls_env() } else { env() };
        let queries = [
            r#"{"multi_match":{"query":"ceramic barista brewing","type":"best_fields","fields":["title^2","description"],"tie_breaker":0.0}}"#,
            r#"{"multi_match":{"query":"ceramic barista brewing","type":"best_fields","fields":["title^2","description"],"tie_breaker":0.3}}"#,
            r#"{"dis_max":{"tie_breaker":0.3,"boost":1.5,"queries":[{"match":{"title":{"query":"ceramic barista","boost":2.0}}},{"match":{"description":{"query":"ceramic brewing","boost":1.0}}}]}}"#,
            r#"{"dis_max":{"tie_breaker":0.25,"queries":[{"match":{"title":{"query":"ceramic barista brewing","minimum_should_match":2}}},{"match":{"description":{"query":"ceramic barista brewing","minimum_should_match":2}}}]}}"#,
        ];
        for json in queries {
            let q = parse_query_dsl(json).unwrap();
            for &track in &tracks {
                for &k in &sizes {
                    let base = run(
                        &q,
                        &segs,
                        Some(DisjunctionStrategy::Exhaustive),
                        0,
                        k,
                        track,
                        &e.an,
                        &e.sec,
                    );
                    let got = run(&q, &segs, None, 0, k, track, &e.an, &e.sec);
                    assert_eq!(
                        key(&got),
                        key(&base),
                        "dismax hits parity dls={with_dls} k={k} track={track:?} q={json}"
                    );
                    assert_eq!(
                        got.total_hits, base.total_hits,
                        "dismax total parity dls={with_dls} k={k} track={track:?} q={json}"
                    );
                    assert_eq!(
                        got.max_score.map(f32::to_bits),
                        base.max_score.map(f32::to_bits)
                    );
                    if track == TrackTotalHits::Accurate {
                        assert_eq!(got.strategy, DisjunctionStrategy::Exhaustive);
                    } else {
                        assert_eq!(got.strategy, DisjunctionStrategy::MaxScoreBulk);
                        #[cfg(not(miri))]
                        if matches!(track, TrackTotalHits::Count(1) | TrackTotalHits::Count(5))
                            || (track == TrackTotalHits::DEFAULT && !with_dls)
                        {
                            let st = got.max_score_stats.expect("dismax stats");
                            assert!(
                                st.windows_skipped > 0,
                                "expected tied DisMax windows skipped for dls={with_dls} k={k} track={track:?} q={json}: {st:?}"
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn match_all_and_constant_score_early_termination_parity() {
    let tracks = [
        TrackTotalHits::Count(1), // track_total_hits: false
        TrackTotalHits::Count(5),
        TrackTotalHits::DEFAULT, // Count(10_000)
        TrackTotalHits::Accurate,
    ];
    #[cfg(miri)]
    let sizes = [0_usize, 1, 10];
    #[cfg(not(miri))]
    let sizes = [0_usize, 1, 10, 100];

    let mut s0_spec = corpus(91, BIG_DOCS, 4);
    s0_spec.deleted = (0..BIG_DOCS).filter(|d| d % 7 == 0).collect();
    s0_spec.hidden = (0..BIG_DOCS).filter(|d| d % 11 == 3 || *d < 10).collect();
    let s0 = build(&s0_spec);

    let s1_spec = corpus(92, BIG_DOCS / 2, 4);
    let s1 = build(&s1_spec);

    let single: [&dyn SegmentReader; 1] = [&s0];
    let shard: [&dyn SegmentReader; 2] = [&s0, &s1];

    let queries = [
        r#"{"match_all":{}}"#,
        r#"{"match_all":{"boost":2.5}}"#,
        r#"{"constant_score":{"filter":{"match_all":{}},"boost":1.7}}"#,
        r#"{"constant_score":{"filter":{"term":{"title":"t00"}},"boost":3.0}}"#,
    ];

    for with_dls in [false, true] {
        let e = if with_dls { dls_env() } else { env() };
        for segs in [&single[..], &shard[..]] {
            for json in queries {
                let q = parse_query_dsl(json).unwrap();
                for &track in &tracks {
                    for &k in &sizes {
                        let base = run(
                            &q,
                            segs,
                            Some(DisjunctionStrategy::Exhaustive),
                            0,
                            k,
                            track,
                            &e.an,
                            &e.sec,
                        );
                        let got = run(&q, segs, None, 0, k, track, &e.an, &e.sec);
                        assert_eq!(
                            key(&got),
                            key(&base),
                            "const hits parity dls={with_dls} n_seg={} k={k} track={track:?} q={json}",
                            segs.len()
                        );
                        assert_eq!(
                            got.total_hits,
                            base.total_hits,
                            "const total parity dls={with_dls} n_seg={} k={k} track={track:?} q={json}",
                            segs.len()
                        );
                        assert_eq!(
                            got.max_score.map(f32::to_bits),
                            base.max_score.map(f32::to_bits)
                        );
                        if with_dls {
                            for h in &got.hits {
                                if h.segment_index == 0 {
                                    assert_ne!(h.doc_id % 7, 0);
                                    assert!(h.doc_id % 11 != 3 && h.doc_id >= 10);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Every document carries `t00` with the same weak score, every fifth one also `t01`, and the
/// documents of `spike_window` (1024-doc window index) carry strong, short `t00` postings.
fn spike_spec(seed: u64, doc_count: u32, spike_window: u32, dense: bool) -> Spec {
    let mut docs = Vec::with_capacity(doc_count as usize);
    let mut doc_len = Vec::with_capacity(doc_count as usize);
    for d in 0..doc_count {
        let in_spike = d / 1024 == spike_window && d % 3 != 0;
        let mut row = if in_spike { vec![(0, 8)] } else { vec![(0, 1)] };
        if d % 5 == 0 {
            row.push((1, 1));
        }
        docs.push(row);
        doc_len.push(if in_spike { 9 } else { 30 });
    }
    Spec {
        seed,
        doc_count,
        vocab: vec!["t00".into(), "t01".into()],
        docs,
        doc_len,
        dense: if dense {
            BTreeSet::from(["t00".to_owned()])
        } else {
            BTreeSet::new()
        },
        deleted: Vec::new(),
        hidden: Vec::new(),
    }
}

fn assert_driver_parity(
    q: &Query,
    segs: &[&dyn SegmentReader],
    e: &Env,
    tracks: &[TrackTotalHits],
    ctx: &str,
) -> Vec<TopKSearchResult> {
    let mut proven_results = Vec::new();
    for &track in tracks {
        for k in [1_usize, 10, 100] {
            let base = run(
                q,
                segs,
                Some(DisjunctionStrategy::Exhaustive),
                0,
                k,
                track,
                &e.an,
                &e.sec,
            );
            for strat in [
                Some(DisjunctionStrategy::MaxScoreBulk),
                Some(DisjunctionStrategy::BlockMaxWand),
                None,
            ] {
                let got = run(q, segs, strat, 0, k, track, &e.an, &e.sec);
                assert_eq!(
                    key(&got),
                    key(&base),
                    "hits {ctx} track={track:?} k={k} strat={strat:?}"
                );
                assert_eq!(
                    got.total_hits, base.total_hits,
                    "total {ctx} track={track:?} k={k} strat={strat:?}"
                );
                assert_eq!(
                    got.max_score.map(f32::to_bits),
                    base.max_score.map(f32::to_bits),
                    "max_score {ctx} track={track:?} k={k} strat={strat:?}"
                );
                if strat == Some(DisjunctionStrategy::MaxScoreBulk) {
                    proven_results.push(got);
                }
            }
        }
    }
    proven_results
}

#[test]
fn proven_total_best_first_seeding_matches_exhaustive_and_skips_windows() {
    let e = env();
    let docs = BIG_DOCS.max(24 * 1024);
    let queries = [
        should_query(&["t00", "t01"], None, 1.0),
        should_query(&["t00", "t01"], None, 1.75),
        should_query(&["t00", "t01", "t00"], None, 1.0),
        parse_query_dsl(r#"{"match":{"title":"t00 t01"}}"#).unwrap(),
        parse_query_dsl(r#"{"term":{"title":"t00"}}"#).unwrap(),
    ];
    let tracks = [
        TrackTotalHits::Count(1),
        TrackTotalHits::Count(50),
        TrackTotalHits::DEFAULT,
    ];
    for (dense, deletes) in [(false, false), (true, false), (false, true), (true, true)] {
        let mut spec = spike_spec(91, docs, 20, dense);
        if deletes {
            spec.deleted = (0..docs).filter(|d| d % 9 == 4).collect();
        }
        let seg = build(&spec);
        let segs: [&dyn SegmentReader; 1] = [&seg];
        for (qi, q) in queries.iter().enumerate() {
            let ctx = format!("single dense={dense} deletes={deletes} q={qi}");
            let results = assert_driver_parity(q, &segs, &e, &tracks, &ctx);
            #[cfg(not(miri))]
            if !deletes && qi != 2 {
                // The strong window is scored first, so almost every other window is skipped.
                for r in results.iter().filter(|r| r.hits.len() == 10) {
                    if r.total_hits.value == 50 {
                        let st = r.max_score_stats.expect("MaxScore stats");
                        assert!(
                            st.windows_skipped > 0 && st.windows_evaluated <= 6,
                            "{ctx}: {st:?}"
                        );
                    }
                }
            }
            #[cfg(miri)]
            let _ = results;
        }
    }
}

#[test]
fn proven_total_multi_segment_shared_threshold_matches_exhaustive() {
    let e = env();
    let docs = BIG_DOCS.max(24 * 1024);
    let q = should_query(&["t00", "t01"], None, 1.0);
    let q_term = parse_query_dsl(r#"{"term":{"title":"t00"}}"#).unwrap();
    let tracks = [TrackTotalHits::Count(1), TrackTotalHits::Count(50)];
    let a = build(&spike_spec(92, docs, 20, false));
    let mut weak = spike_spec(93, docs, 3, true);
    weak.deleted = (0..docs).filter(|d| d % 7 == 2).collect();
    let b = build(&weak);
    let order_ab: [&dyn SegmentReader; 2] = [&a, &b];
    let order_ba: [&dyn SegmentReader; 2] = [&b, &a];
    for (name, segs) in [("ab", &order_ab), ("ba", &order_ba)] {
        for (qi, query) in [&q, &q_term].into_iter().enumerate() {
            let ctx = format!("segments={name} q={qi}");
            assert_driver_parity(query, segs, &e, &tracks, &ctx);
        }
    }
}

#[test]
fn total_not_provably_above_cap_keeps_exact_count() {
    let e = env();
    let n = 4_096_u32;
    // `t00` is posted by 300 documents of which 150 are deleted: 150 live hits, cap 200.
    let docs: Vec<Vec<(u32, u32)>> = (0..n)
        .map(|d| {
            if d < 300 {
                vec![(0, 1 + d % 3)]
            } else {
                Vec::new()
            }
        })
        .collect();
    let mut spec = Spec {
        seed: 94,
        doc_count: n,
        vocab: vec!["t00".into()],
        docs,
        doc_len: vec![12; n as usize],
        dense: BTreeSet::new(),
        deleted: (0..300).filter(|d| d % 2 == 0).collect(),
        hidden: Vec::new(),
    };
    let seg = build(&spec);
    let segs: [&dyn SegmentReader; 1] = [&seg];
    let q = should_query(&["t00"], None, 1.0);
    for strat in [
        Some(DisjunctionStrategy::MaxScoreBulk),
        Some(DisjunctionStrategy::BlockMaxWand),
        None,
    ] {
        let r = run(
            &q,
            &segs,
            strat,
            0,
            10,
            TrackTotalHits::Count(200),
            &e.an,
            &e.sec,
        );
        assert_eq!(r.total_hits.value, 150, "strat={strat:?}");
        assert_eq!(
            r.total_hits.relation,
            TotalHitsRelation::Eq,
            "strat={strat:?}"
        );
    }
    // Without deletions the same term is provably above the cap even though few documents
    // are collected: the total is reported as `(cap, gte)`.
    spec.deleted.clear();
    spec.seed = 95;
    let seg = build(&spec);
    let segs: [&dyn SegmentReader; 1] = [&seg];
    for strat in [
        Some(DisjunctionStrategy::MaxScoreBulk),
        Some(DisjunctionStrategy::BlockMaxWand),
        Some(DisjunctionStrategy::Exhaustive),
    ] {
        let r = run(
            &q,
            &segs,
            strat,
            0,
            10,
            TrackTotalHits::Count(200),
            &e.an,
            &e.sec,
        );
        assert_eq!(r.total_hits.value, 200, "strat={strat:?}");
        assert_eq!(
            r.total_hits.relation,
            TotalHitsRelation::Gte,
            "strat={strat:?}"
        );
        let rest = run(
            &q,
            &segs,
            strat,
            0,
            10,
            TrackTotalHits::Count(300),
            &e.an,
            &e.sec,
        );
        assert_eq!(rest.total_hits.value, 300, "strat={strat:?}");
        assert_eq!(
            rest.total_hits.relation,
            TotalHitsRelation::Eq,
            "strat={strat:?}"
        );
    }
}

#[test]
fn proven_total_dismax_seeding_matches_exhaustive() {
    let e = env();
    let docs = BIG_DOCS.max(24 * 1024);
    let mut title_docs = Vec::with_capacity(docs as usize);
    let mut desc_docs = Vec::with_capacity(docs as usize);
    let mut title_len = Vec::with_capacity(docs as usize);
    let mut desc_len = Vec::with_capacity(docs as usize);
    for d in 0..docs {
        let spike = d / 1024 == 17 && d % 4 != 0;
        title_docs.push(match (spike, d % 6) {
            (true, _) => vec![(0, 7), (1, 3)],
            (false, 0..=3) => vec![(0, 1)],
            _ => vec![(1, 1)],
        });
        desc_docs.push(match d % 5 {
            0 => vec![(0, 2), (2, 1)],
            1 | 2 => vec![(2, 1)],
            _ => Vec::new(),
        });
        title_len.push(if spike { 6 } else { 20 });
        desc_len.push(40);
    }
    for dense in [false, true] {
        let spec = MultiFieldSpec {
            seed: if dense { 96 } else { 97 },
            doc_count: docs,
            title_vocab: vec!["ceramic".into(), "barista".into()],
            desc_vocab: vec!["ceramic".into(), "barista".into(), "brewing".into()],
            title_docs: title_docs.clone(),
            desc_docs: desc_docs.clone(),
            title_len: title_len.clone(),
            desc_len: desc_len.clone(),
            title_dense: if dense {
                BTreeSet::from(["ceramic".to_owned()])
            } else {
                BTreeSet::new()
            },
            desc_dense: BTreeSet::new(),
            deleted: if dense {
                (0..docs).filter(|d| d % 10 == 3).collect()
            } else {
                Vec::new()
            },
            hidden: Vec::new(),
        };
        let seg = build_multi_field(&spec);
        let segs: [&dyn SegmentReader; 1] = [&seg];
        for json in [
            r#"{"multi_match":{"query":"ceramic barista brewing","type":"best_fields","fields":["title^2","description"],"tie_breaker":0.3}}"#,
            r#"{"multi_match":{"query":"ceramic barista","type":"best_fields","fields":["title^2","description"],"tie_breaker":0.0}}"#,
            r#"{"dis_max":{"tie_breaker":0.2,"boost":1.5,"queries":[{"match":{"title":"ceramic barista"}},{"match":{"description":"ceramic brewing"}}]}}"#,
        ] {
            let q = parse_query_dsl(json).unwrap();
            for track in [TrackTotalHits::Count(1), TrackTotalHits::Count(50)] {
                for k in [1_usize, 10, 100] {
                    let base = run(
                        &q,
                        &segs,
                        Some(DisjunctionStrategy::Exhaustive),
                        0,
                        k,
                        track,
                        &e.an,
                        &e.sec,
                    );
                    let got = run(&q, &segs, None, 0, k, track, &e.an, &e.sec);
                    assert_eq!(key(&got), key(&base), "hits dense={dense} k={k} {json}");
                    assert_eq!(
                        got.total_hits, base.total_hits,
                        "total dense={dense} k={k} {json}"
                    );
                    assert_eq!(
                        got.max_score.map(f32::to_bits),
                        base.max_score.map(f32::to_bits)
                    );
                    #[cfg(not(miri))]
                    if track == TrackTotalHits::Count(50) && k == 10 {
                        let st = got.max_score_stats.expect("dismax stats");
                        assert!(st.windows_skipped > 0, "dense={dense} {json}: {st:?}");
                    }
                }
            }
        }
    }
}

/// Caps below, inside and above the number of matching documents of the frequent-term corpora.
fn counting_tracks() -> [TrackTotalHits; 6] {
    [
        TrackTotalHits::Count(5),
        TrackTotalHits::Count(SMALL_COUNT),
        TrackTotalHits::Count(9_000),
        TrackTotalHits::Count(50_000),
        TrackTotalHits::DEFAULT,
        TrackTotalHits::Accurate,
    ]
}

/// Three frequent terms (about 14 %, 17 % and 9 % of the documents) of which few documents carry
/// several; documents `d % 42 == 0` in some windows score far above the rest.
fn frequent_terms_spec(seed: u64, doc_count: u32, dense: &[&str], deleted: bool) -> Spec {
    let mut docs = Vec::with_capacity(doc_count as usize);
    let mut doc_len = Vec::with_capacity(doc_count as usize);
    for d in 0..doc_count {
        let h = mix(seed ^ (u64::from(d) << 8));
        let hot = (d / 1024) % 5 == 2 && d % 42 == 0;
        let mut row = Vec::new();
        let mut sum = 0_u32;
        if d % 7 == 0 {
            let tf = if hot { 7 } else { 1 + (h % 3) as u32 };
            row.push((0, tf));
            sum += tf;
        }
        if d % 6 == 0 {
            let tf = if hot { 6 } else { 1 + ((h >> 4) % 4) as u32 };
            row.push((1, tf));
            sum += tf;
        }
        if d % 11 == 0 {
            let tf = 1 + ((h >> 8) % 2) as u32;
            row.push((2, tf));
            sum += tf;
        }
        let len = if hot {
            14
        } else {
            20 + ((h >> 12) % 17) as u32
        };
        doc_len.push(len.max(sum));
        docs.push(row);
    }
    Spec {
        seed,
        doc_count,
        vocab: vec!["t00".into(), "t01".into(), "t02".into()],
        docs,
        doc_len,
        dense: dense.iter().map(|t| (*t).to_owned()).collect(),
        deleted: if deleted {
            (0..doc_count).filter(|d| d % 13 == 0).collect()
        } else {
            Vec::new()
        },
        hidden: Vec::new(),
    }
}

#[test]
fn frequent_clause_combinations_match_exhaustive_for_every_total_mode() {
    let e = env();
    let tracks = counting_tracks();
    let variants: [(&[&str], bool); 4] = [
        (&[], false),
        (&["t00"], false),
        (&["t00", "t01", "t02"], false),
        (&["t01"], true),
    ];
    for (i, (dense, deleted)) in variants.into_iter().enumerate() {
        let spec = frequent_terms_spec(300 + i as u64, BIG_DOCS, dense, deleted);
        let seg = build(&spec);
        let segs: [&dyn SegmentReader; 1] = [&seg];
        let queries = [
            should_query(&["t00", "t01"], None, 1.0),
            should_query(&["t00", "t01", "t02"], None, 1.0),
            should_query(&["t00", "t01", "t02"], Some(2), 1.5),
            should_query(&["t01", "t02"], Some(2), 1.0),
        ];
        for (qi, q) in queries.iter().enumerate() {
            assert_driver_parity(q, &segs, &e, &tracks, &format!("variant={i} query={qi}"));
        }
    }
}

#[test]
fn counting_phase_keeps_totals_exact_below_the_cap() {
    let e = env();
    let spec = frequent_terms_spec(310, BIG_DOCS, &["t00"], true);
    let seg = build(&spec);
    let segs: [&dyn SegmentReader; 1] = [&seg];
    let q = should_query(&["t00", "t01"], None, 1.0);
    let deleted: BTreeSet<u32> = spec.deleted.iter().copied().collect();
    let expected = (0..BIG_DOCS)
        .filter(|d| (d % 7 == 0 || d % 6 == 0) && !deleted.contains(d))
        .count() as u64;
    for track in [
        TrackTotalHits::Count(expected + 1),
        TrackTotalHits::Count(expected),
        TrackTotalHits::Count(expected + 5_000),
        TrackTotalHits::Accurate,
    ] {
        let exceeded = matches!(track, TrackTotalHits::Count(cap) if cap < expected);
        for k in [1_usize, 10, 100] {
            let r = run(
                &q,
                &segs,
                Some(DisjunctionStrategy::MaxScoreBulk),
                0,
                k,
                track,
                &e.an,
                &e.sec,
            );
            assert_eq!(r.total_hits.value, expected, "track={track:?} k={k}");
            assert_eq!(
                r.total_hits.relation,
                if exceeded {
                    TotalHitsRelation::Gte
                } else {
                    TotalHitsRelation::Eq
                },
                "track={track:?} k={k}"
            );
        }
    }
}

#[test]
fn multi_segment_counting_matches_exhaustive() {
    let e = env();
    let specs = [
        frequent_terms_spec(320, BIG_DOCS, &["t00"], false),
        frequent_terms_spec(321, BIG_DOCS / 2, &[], true),
        frequent_terms_spec(322, BIG_DOCS, &["t01"], false),
    ];
    let segments: Vec<QsegSegmentReader> = specs.iter().map(build).collect();
    let segs: Vec<&dyn SegmentReader> = segments.iter().map(|s| s as &dyn SegmentReader).collect();
    let q = should_query(&["t00", "t01"], None, 1.0);
    assert_driver_parity(&q, &segs, &e, &counting_tracks(), "multi segment");
}

#[test]
fn frequent_term_dismax_matches_exhaustive_for_every_total_mode() {
    let e = env();
    let n = BIG_DOCS;
    let mut title_docs = Vec::with_capacity(n as usize);
    let mut desc_docs = Vec::with_capacity(n as usize);
    let mut title_len = Vec::with_capacity(n as usize);
    let mut desc_len = Vec::with_capacity(n as usize);
    for d in 0..n {
        let h = mix(0x51ed ^ (u64::from(d) << 8));
        let hot = (d / 1024) % 4 == 1 && d % 30 == 0;
        let mut t_row = Vec::new();
        let mut t_sum = 0_u32;
        for (term, period) in [(0_u32, 7_u32), (1, 6), (2, 11)] {
            if d % period == 0 {
                let tf = if hot {
                    5
                } else {
                    1 + ((h >> (term * 4)) % 3) as u32
                };
                t_row.push((term, tf));
                t_sum += tf;
            }
        }
        let mut d_row = Vec::new();
        let mut d_sum = 0_u32;
        for (term, period) in [(0_u32, 5_u32), (1, 9), (2, 13)] {
            if d % period == 0 {
                let tf = 1 + ((h >> (term * 4 + 2)) % 2) as u32;
                d_row.push((term, tf));
                d_sum += tf;
            }
        }
        title_len.push((6 + ((h >> 20) % 5) as u32).max(t_sum));
        desc_len.push((18 + ((h >> 24) % 20) as u32).max(d_sum));
        title_docs.push(t_row);
        desc_docs.push(d_row);
    }
    let queries = [
        r#"{"multi_match":{"query":"alpha beta","type":"best_fields","fields":["title^2","description"]}}"#,
        r#"{"multi_match":{"query":"alpha beta gamma","type":"best_fields","fields":["title^2","description"],"tie_breaker":0.0}}"#,
        r#"{"multi_match":{"query":"alpha beta gamma","type":"best_fields","fields":["title^2","description"],"tie_breaker":0.3}}"#,
        r#"{"dis_max":{"tie_breaker":0.0,"queries":[{"match":{"title":{"query":"alpha beta gamma","minimum_should_match":2}}},{"match":{"description":{"query":"alpha beta gamma","minimum_should_match":2}}}]}}"#,
        r#"{"dis_max":{"tie_breaker":0.2,"boost":1.5,"queries":[{"match":{"title":{"query":"alpha beta","boost":2.0}}},{"match":{"description":{"query":"beta gamma"}}}]}}"#,
    ];
    for (variant, (title_dense, desc_dense)) in [
        (BTreeSet::new(), BTreeSet::new()),
        (
            BTreeSet::from(["alpha".to_owned(), "beta".to_owned()]),
            BTreeSet::new(),
        ),
        (
            BTreeSet::from(["alpha".to_owned()]),
            BTreeSet::from(["alpha".to_owned(), "beta".to_owned()]),
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let spec = MultiFieldSpec {
            seed: 400 + variant as u64,
            doc_count: n,
            title_vocab: vec!["alpha".into(), "beta".into(), "gamma".into()],
            desc_vocab: vec!["alpha".into(), "beta".into(), "gamma".into()],
            title_docs: title_docs.clone(),
            desc_docs: desc_docs.clone(),
            title_len: title_len.clone(),
            desc_len: desc_len.clone(),
            title_dense,
            desc_dense,
            deleted: (0..n).filter(|d| d % 17 == 3).collect(),
            hidden: Vec::new(),
        };
        let seg = build_multi_field(&spec);
        let segs: [&dyn SegmentReader; 1] = [&seg];
        for json in queries {
            let q = parse_query_dsl(json).unwrap();
            for track in counting_tracks() {
                for k in [1_usize, 10, 100] {
                    let base = run(
                        &q,
                        &segs,
                        Some(DisjunctionStrategy::Exhaustive),
                        0,
                        k,
                        track,
                        &e.an,
                        &e.sec,
                    );
                    for strat in [None, Some(DisjunctionStrategy::MaxScoreBulk)] {
                        let got = run(&q, &segs, strat, 0, k, track, &e.an, &e.sec);
                        let ctx = format!("variant={variant} k={k} track={track:?} q={json}");
                        assert_eq!(key(&got), key(&base), "hits {ctx}");
                        assert_eq!(got.total_hits, base.total_hits, "total {ctx}");
                        assert_eq!(
                            got.max_score.map(f32::to_bits),
                            base.max_score.map(f32::to_bits),
                            "max_score {ctx}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn must_and_should_groups_keep_their_hits_when_windows_are_skipped() {
    let e = env();
    let seg = build(&frequent_terms_spec(320, BIG_DOCS, &["t01"], true));
    let segs: [&dyn SegmentReader; 1] = [&seg];
    for json in [
        r#"{"bool":{"must":[{"term":{"title":"t00"}}],"should":[{"term":{"title":"t01"}},{"term":{"title":"t02"}}]}}"#,
        r#"{"bool":{"must":[{"term":{"title":"t00"}},{"term":{"title":"t01"}}],"should":[{"term":{"title":"t02"}},{"match":{"title":"t00 t01 t02"}}],"boost":1.7}}"#,
        r#"{"bool":{"must":[{"match":{"title":"t00 t01 t02"}},{"term":{"title":"t01"}},{"term":{"title":"t00"}}],"should":[{"term":{"title":"t00"}},{"term":{"title":"t01"}},{"term":{"title":"t02"}}]}}"#,
    ] {
        let q = parse_query_dsl(json).unwrap();
        for size in [1_usize, 10, 100] {
            let all = run(
                &q,
                &segs,
                None,
                0,
                size,
                TrackTotalHits::Accurate,
                &e.an,
                &e.sec,
            );
            let skipping = run(
                &q,
                &segs,
                None,
                0,
                size,
                TrackTotalHits::Count(SMALL_COUNT),
                &e.an,
                &e.sec,
            );
            assert_eq!(key(&skipping), key(&all), "{json} size={size}");
        }
    }
}
