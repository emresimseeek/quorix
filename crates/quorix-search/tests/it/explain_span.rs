//! Unit tests for span query explanations across multiple segments and DFS statistics.

#![deny(unsafe_code)]

use std::collections::BTreeMap;
use std::sync::Arc;

use quorix_common::{CancellationToken, FieldId, SecurityContext, SegmentUlid};
use quorix_index::{
    FieldBm25Stats, FieldInfoEntry, FieldInfosProto, IndexOptions, NormsWriter, PositionOccurrence,
    PositionsSectionWriter, PostingInput, PostingsSectionWriter, QsegReader, QsegSegmentReader,
    QsegWriter, SectionKind, SegmentReader, TermDictSectionWriter, TermMeta, int_to_byte4,
};
use quorix_query::{
    AnalyzerRegistry, PreparedShardPlan, compute_avgdl, compute_idf, parse_query_dsl,
};
use quorix_search::explain_hit;

fn ulid(seed: u64) -> SegmentUlid {
    let mut bytes = [0u8; 16];
    bytes[..8].copy_from_slice(&seed.to_be_bytes());
    SegmentUlid::from_bytes(bytes)
}

fn write_text_field(
    field_id: u32,
    doc_count: u32,
    field_docs: &[&[&'static str]],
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
            let tf = occs.len() as u32;
            posting_inputs.push(PostingInput::new(doc_id, tf, norms[doc_id as usize]));
            pos_inputs.push((doc_id, occs.clone()));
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

fn segment(
    seed: u64,
    body_docs: &[&[&'static str]],
    title_docs: &[&[&'static str]],
) -> Arc<dyn SegmentReader> {
    let doc_count = body_docs.len() as u32;
    let mut qseg = QsegWriter::new(ulid(seed), doc_count).expect("QsegWriter::new");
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
        ],
    };
    qseg.add_field_infos(&field_infos).expect("add_field_infos");

    let mut postings_writer = PostingsSectionWriter::new();
    let mut positions_writer = PositionsSectionWriter::new();
    let mut td_writer = TermDictSectionWriter::new();
    let mut norms_writer = NormsWriter::new(doc_count).expect("norms_writer");

    let body_stats = write_text_field(
        1,
        doc_count,
        body_docs,
        &mut postings_writer,
        &mut positions_writer,
        &mut td_writer,
        &mut norms_writer,
    );
    let title_stats = write_text_field(
        2,
        doc_count,
        title_docs,
        &mut postings_writer,
        &mut positions_writer,
        &mut td_writer,
        &mut norms_writer,
    );

    let (td_bytes, _) = td_writer.finish().expect("td");
    let postings_bytes = postings_writer.finish();
    let positions_bytes = positions_writer.finish().expect("positions");

    qseg.add_section(SectionKind::TermDictFst, td_bytes)
        .expect("add td");
    qseg.add_section(SectionKind::Postings, postings_bytes)
        .expect("add postings");
    qseg.add_section(SectionKind::PositionsOffsets, positions_bytes)
        .expect("add positions");
    norms_writer.finish_into_qseg(&mut qseg).expect("add norms");
    qseg.set_field_stats(vec![body_stats, title_stats]);

    let (bytes, _) = qseg.into_bytes().expect("into_bytes");
    let reader = Arc::new(QsegReader::open_bytes(bytes).expect("open_bytes"));
    Arc::new(QsegSegmentReader::from_qseg(reader, None, None).expect("from_qseg"))
}

fn expected_bm25(doc_count: u64, doc_freq: u64, sum_ttf: i64, dl: u32, boost: f32) -> f32 {
    let idf = compute_idf(doc_count, doc_freq) as f32;
    let avgdl = compute_avgdl(sum_ttf, doc_count) as f32;
    let weight = boost * idf;
    let inv = 1.0_f32 / (1.2_f32 * (0.25_f32 + 0.75_f32 * dl as f32 / avgdl));
    weight - weight / (1.0_f32 + inv)
}

fn score_doc_0(
    plan: &PreparedShardPlan,
    seg: &dyn SegmentReader,
    sec: &SecurityContext,
    analyzers: &AnalyzerRegistry,
) -> f32 {
    let mut found = None;
    plan.eval_segment_window_range_public(
        seg,
        0,
        0,
        1,
        sec,
        analyzers,
        &CancellationToken::new(),
        true,
        |_base, mask, scores| {
            if mask.is_set(0) {
                found = Some(scores.0[0]);
            }
            Ok(())
        },
    )
    .expect("eval");
    found.expect("doc 0 must match")
}

#[test]
fn span_explain_uses_shard_and_dfs_stats_for_masked_and_unmasked_queries() {
    let seg0 = segment(94_001, &[&["quick", "fox"]], &[&["fox"]]);
    let seg1 = segment(
        94_002,
        &[
            &["brown", "dog", "runs", "fast"],
            &["lazy", "cat", "sleeps", "well", "tonight"],
        ],
        &[&["fox", "tail"], &["cat"]],
    );
    let extra = segment(
        94_003,
        &[&["fox", "bird", "tree", "sky", "sun", "wind", "rain"]],
        &[&["bird"]],
    );

    let sec = SecurityContext::unrestricted();
    let analyzers = AnalyzerRegistry::with_builtins();
    let shard = [seg0.as_ref(), seg1.as_ref()];
    let dfs = [seg0.as_ref(), seg1.as_ref(), extra.as_ref()];

    let masked = parse_query_dsl(
        r#"{"field_masking_span":{"query":{"span_term":{"title":"fox"}},"field":"body","boost":2.0}}"#,
    )
    .expect("parse masked");
    let unmasked = parse_query_dsl(r#"{"span_term":{"body":{"value":"fox","boost":1.5}}}"#)
        .expect("parse unmasked");

    // Shard stats: body (N=3, ttf=11), title df("fox")=2, body df("fox")=1.
    // DFS stats: body (N=4, ttf=18), title df("fox")=2, body df("fox")=2.
    for (label, query, stats, expected) in [
        (
            "masked shard",
            &masked,
            shard.as_slice(),
            expected_bm25(3, 2, 11, 2, 2.0),
        ),
        (
            "unmasked shard",
            &unmasked,
            shard.as_slice(),
            expected_bm25(3, 1, 11, 2, 1.5),
        ),
        (
            "masked dfs",
            &masked,
            dfs.as_slice(),
            expected_bm25(4, 2, 18, 2, 2.0),
        ),
        (
            "unmasked dfs",
            &unmasked,
            dfs.as_slice(),
            expected_bm25(4, 2, 18, 2, 1.5),
        ),
    ] {
        let plan = PreparedShardPlan::prepare_unfolded(
            query,
            &shard,
            stats,
            &sec,
            &analyzers,
            Default::default(),
        )
        .expect("prepare");
        let score = score_doc_0(&plan, seg0.as_ref(), &sec, &analyzers);
        let exp = explain_hit(&plan, seg0.as_ref(), 0, score, &sec, &analyzers);
        assert_eq!(exp.value, score, "{label}");
        assert_eq!(exp.details[0].value, score, "{label}: {exp:?}");
        assert!(
            (score - expected).abs() < 1e-6,
            "{label}: {score} vs {expected}"
        );
    }
}
