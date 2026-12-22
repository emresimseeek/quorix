//! 500K-document acceptance gate for Block-Max WAND / `MaxScoreBulkScorer`.
//!
//! Builds a realistic multi-block `.qseg` (Zipfian doc lengths, varied `tf`, clustered
//! high-impact docs), then verifies exact Top-10/Top-100 parity against exhaustive scoring and
//! asserts the pruning / `track_total_hits` contracts. Exits non-zero if any gate fails.

#![deny(unsafe_code)]

use std::collections::BTreeMap;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Instant;

use quorix_analysis::AnalyzerRegistry;
use quorix_common::{FieldId, SecurityContext, SegmentUlid};
use quorix_index::{
    FieldBm25Stats, FieldInfoEntry, FieldInfosProto, NormsWriter, PostingInput,
    PostingsSectionWriter, QsegReader, QsegSegmentReader, QsegWriter, SectionKind, SegmentReader,
    TermDictSectionWriter, TermMeta, int_to_byte4,
};
use quorix_query::{
    DisjunctionStrategy, Query, TopKSearchOptions, TopKSearchResult, TotalHitsRelation,
    TrackTotalHits, execute_top_k_on_shard, parse_query_dsl,
};

const DOCS: u32 = 500_000;
const VOCAB: usize = 24;

fn mix(mut x: u64) -> u64 {
    x ^= x >> 33;
    x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
    x ^= x >> 33;
    x = x.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    x ^ (x >> 33)
}

fn build() -> QsegSegmentReader {
    let id = SegmentUlid::from_bytes([0x94; 16]);
    let mut qseg = QsegWriter::new(id, DOCS).expect("QsegWriter::new");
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
    .expect("field infos");

    let vocab: Vec<String> = (0..VOCAB).map(|j| format!("w{j:02}")).collect();
    let mut lists: Vec<Vec<(u32, u32)>> = vec![Vec::new(); VOCAB];
    let mut norms = Vec::with_capacity(DOCS as usize);
    let mut ttf = 0_u64;
    for d in 0..DOCS {
        let h = mix(0xBEEF ^ u64::from(d));
        // Zipfian-ish document length: many short docs, a long heavy tail.
        let u = ((h >> 11) as f64) / ((1_u64 << 53) as f64);
        let mut len = (6.0 + 8.0 / (u + 0.02)).min(2_000.0) as u32;
        // Clustered high-impact regions: short docs with strongly repeated query terms.
        let hot = (d / 4_096) % 23 == 7 && h.is_multiple_of(5);
        if hot {
            len = len.min(18);
        }
        let mut sum = 0_u32;
        let mut row: Vec<(u32, u32)> = Vec::new();
        for j in 0..VOCAB {
            let hj = mix(h ^ ((j as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)));
            // Term j appears in ~1/(3 + 3j) of the docs; terms 0..3 are the query terms.
            let p = 3 + 3 * j as u64;
            if hj.is_multiple_of(p) || (hot && j < 3 && hj.is_multiple_of(2)) {
                let tf = if hot {
                    5 + ((hj >> 9) % 6) as u32
                } else {
                    1 + ((hj >> 9) % 4) as u32
                };
                row.push((j as u32, tf));
                sum += tf;
            }
        }
        len = len.max(sum).max(1);
        norms.push(int_to_byte4(len));
        ttf += u64::from(len);
        for (j, tf) in row {
            lists[j as usize].push((d, tf));
        }
    }
    let mut nw = NormsWriter::new(DOCS).expect("norms");
    nw.add_field(FieldId::new(1), norms.clone())
        .expect("add norms");
    let mut pw = PostingsSectionWriter::new();
    let mut tw = TermDictSectionWriter::new();
    let mut entries: BTreeMap<Vec<u8>, TermMeta> = BTreeMap::new();
    let mut sum_df = 0_u64;
    for (j, list) in lists.iter().enumerate() {
        sum_df += list.len() as u64;
        let inputs: Vec<PostingInput> = list
            .iter()
            .map(|&(d, tf)| PostingInput::new(d, tf, norms[d as usize]))
            .collect();
        let meta = pw.write_term(&inputs, true).expect("write_term");
        entries.insert(vocab[j].as_bytes().to_vec(), TermMeta::from(&meta));
    }
    tw.write_field(
        1,
        u64::from(DOCS),
        entries.iter().map(|(k, m)| (k.as_slice(), *m)),
    )
    .expect("term dict");
    let (td, _) = tw.finish().expect("finish dict");
    qseg.set_field_stats(vec![FieldBm25Stats {
        field_id: 1,
        doc_count: u64::from(DOCS),
        sum_total_term_freq: ttf,
        sum_doc_freq: sum_df,
    }]);
    qseg.add_section(SectionKind::TermDictFst, td)
        .expect("dict");
    qseg.add_section(SectionKind::Postings, pw.finish())
        .expect("postings");
    nw.finish_into_qseg(&mut qseg).expect("norms section");
    let (bundle, _) = qseg.into_bytes().expect("bytes");
    let reader = Arc::new(QsegReader::open_bytes(bundle).expect("open"));
    QsegSegmentReader::from_qseg(reader, None, None).expect("segment reader")
}

fn should(terms: &[usize]) -> Query {
    let clauses: Vec<String> = terms
        .iter()
        .map(|j| format!(r#"{{"term":{{"title":"w{j:02}"}}}}"#))
        .collect();
    parse_query_dsl(&format!(
        r#"{{"bool":{{"should":[{}]}}}}"#,
        clauses.join(",")
    ))
    .expect("query")
}

struct Gate {
    failures: Vec<String>,
}

impl Gate {
    fn check(&mut self, ok: bool, msg: impl Into<String>) {
        let msg = msg.into();
        println!("  [{}] {msg}", if ok { "PASS" } else { "FAIL" });
        if !ok {
            self.failures.push(msg);
        }
    }
}

fn run(
    q: &Query,
    seg: &dyn SegmentReader,
    an: &AnalyzerRegistry,
    sec: &SecurityContext,
    strat: Option<DisjunctionStrategy>,
    size: usize,
    track: TrackTotalHits,
) -> (TopKSearchResult, f64) {
    let mut o = TopKSearchOptions::new(an, sec);
    o.size = size;
    o.track_total_hits = track;
    o.force_strategy = strat;
    let t = Instant::now();
    let r = execute_top_k_on_shard(q, &[seg], o).expect("execute");
    (r, t.elapsed().as_secs_f64() * 1e3)
}

fn ids(r: &TopKSearchResult) -> Vec<(u32, u32)> {
    r.hits
        .iter()
        .map(|h| (h.doc_id, h.score.to_bits()))
        .collect()
}

fn main() -> ExitCode {
    let t0 = Instant::now();
    let seg = build();
    println!(
        "built {DOCS}-doc multi-block corpus ({VOCAB} terms) in {:.0} ms",
        t0.elapsed().as_secs_f64() * 1e3
    );
    let an = AnalyzerRegistry::default();
    let sec = SecurityContext::unrestricted();
    let mut gate = Gate {
        failures: Vec::new(),
    };

    let q3 = should(&[0, 1, 2]);
    let q12: Query = should(&(0..12).collect::<Vec<_>>());
    let q16: Query = should(&(0..16).collect::<Vec<_>>());
    let dflt = TrackTotalHits::DEFAULT;
    let seg_ref: &dyn SegmentReader = &seg;

    for size in [10_usize, 100] {
        println!("== size = {size} ==");
        for (name, q, strats) in [
            (
                "3-term",
                &q3,
                vec![
                    DisjunctionStrategy::BlockMaxWand,
                    DisjunctionStrategy::MaxScoreBulk,
                ],
            ),
            ("12-term", &q12, vec![DisjunctionStrategy::BlockMaxWand]),
            ("16-term", &q16, vec![DisjunctionStrategy::MaxScoreBulk]),
        ] {
            let (base, base_ms) = run(
                q,
                seg_ref,
                &an,
                &sec,
                Some(DisjunctionStrategy::Exhaustive),
                size,
                dflt,
            );
            println!(
                "{name} exhaustive: {base_ms:.1} ms, total_hits={:?}",
                base.total_hits
            );
            for s in strats {
                let (r, ms) = run(q, seg_ref, &an, &sec, Some(s), size, dflt);
                gate.check(
                    ids(&r) == ids(&base),
                    format!("{name} {s:?} Top-{size} identical (doc_id, score) vs exhaustive"),
                );
                gate.check(
                    r.total_hits == base.total_hits,
                    format!("{name} {s:?} total_hits == exhaustive ({:?})", r.total_hits),
                );
                if let Some(st) = r.bmw_stats {
                    let pct = 100.0 * st.blocks_skipped as f64 / st.total_blocks.max(1) as f64;
                    println!(
                        "  {name} BMW: {ms:.1} ms docs={DOCS} decoded={} skipped={} total={} skip={pct:.1}% scored={} windows_skipped={} probes={}",
                        st.decoded_blocks,
                        st.blocks_skipped,
                        st.total_blocks,
                        st.docs_scored,
                        st.windows_skipped,
                        st.shallow_probes
                    );
                    if name == "3-term" && size == 10 {
                        gate.check(
                            pct >= 70.0,
                            format!("3-term BMW skips >= 70% blocks ({pct:.1}%)"),
                        );
                        gate.check(
                            r.total_hits.relation == TotalHitsRelation::Gte,
                            "3-term BMW relation == gte at default track_total_hits",
                        );
                    }
                }
                if let Some(st) = r.max_score_stats {
                    let pct = 100.0 * st.blocks_skipped as f64 / st.total_blocks.max(1) as f64;
                    println!(
                        "  {name} MaxScore: {ms:.1} ms docs={DOCS} decoded={} skipped={} total={} skip={pct:.1}% windows_eval={} windows_skipped={} essential={} non_essential={}",
                        st.decoded_blocks,
                        st.blocks_skipped,
                        st.total_blocks,
                        st.windows_evaluated,
                        st.windows_skipped,
                        st.essential_clauses_eval,
                        st.non_essential_clauses_eval
                    );
                }
            }
        }
    }

    println!("== track_total_hits: true ==");
    let mut expected_total = None;
    for s in [
        DisjunctionStrategy::Exhaustive,
        DisjunctionStrategy::BlockMaxWand,
        DisjunctionStrategy::MaxScoreBulk,
    ] {
        let (r, ms) = run(
            &q3,
            seg_ref,
            &an,
            &sec,
            Some(s),
            10,
            TrackTotalHits::Accurate,
        );
        println!(
            "  {s:?}: {ms:.1} ms exact total_hits={}",
            r.total_hits.value
        );
        gate.check(
            r.total_hits.relation == TotalHitsRelation::Eq,
            format!("Accurate {s:?} relation == eq"),
        );
        let exp = *expected_total.get_or_insert(r.total_hits.value);
        gate.check(
            r.total_hits.value == exp,
            format!("Accurate {s:?} exact total_hits == {exp}"),
        );
        if let Some(st) = r.bmw_stats {
            gate.check(st.blocks_skipped == 0, "Accurate BMW blocks_skipped == 0");
            println!(
                "  decoded={} skipped={} total={}",
                st.decoded_blocks, st.blocks_skipped, st.total_blocks
            );
        }
        if let Some(st) = r.max_score_stats {
            gate.check(
                st.blocks_skipped == 0,
                "Accurate MaxScore blocks_skipped == 0",
            );
        }
    }
    let (auto, _) = run(&q3, seg_ref, &an, &sec, None, 10, TrackTotalHits::Accurate);
    gate.check(
        auto.strategy == DisjunctionStrategy::Exhaustive,
        "Accurate auto-routing falls back to exhaustive",
    );

    println!("total elapsed {:.1} s", t0.elapsed().as_secs_f64());
    if gate.failures.is_empty() {
        println!("bmw_500k_parity: ALL GATES PASSED");
        ExitCode::SUCCESS
    } else {
        eprintln!("bmw_500k_parity: {} gate(s) FAILED", gate.failures.len());
        for f in &gate.failures {
            eprintln!("  - {f}");
        }
        ExitCode::FAILURE
    }
}
