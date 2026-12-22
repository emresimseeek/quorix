//! Integration tests for `neural_sparse` Query DSL parsing/serialization,
//! `model_id` encoder hook, `max_token_score` capping, and two-phase sparse Block-Max WAND
//! exact top-K parity + `>= 60%` block skip rate over a multi-block Zipfian corpus.

use std::sync::Arc;

use quorix_common::{FieldId, FlsPolicy, QuorixError, QuorixResult, SecurityContext, SegmentUlid};
use quorix_index::{
    FieldInfoEntry, FieldInfosProto, PostingsSectionWriter, QsegReader, QsegSegmentReader,
    QsegWriter, SectionKind, SparsePostingInput, SparseWeightQuant, TermDictSectionWriter,
    dequantize_weight_f16, dequantize_weight_u8, quantize_weight_f16, quantize_weight_u8,
};
use quorix_query::{
    NeuralSparseEncoder, NeuralSparseQuery, Query, TopKCollector, TrackTotalHits,
    execute_neural_sparse_on_segment, parse_query_dsl, resolve_query_tokens,
};

fn build_corpus_segment(
    doc_count: u32,
    terms: &[(&str, Vec<SparsePostingInput>)],
    quant: SparseWeightQuant,
) -> (QsegSegmentReader, FieldId) {
    let fid = FieldId::new(0);
    let mut postings_writer = PostingsSectionWriter::new();
    let mut td_writer = TermDictSectionWriter::new();

    let mut sorted: Vec<&(&str, Vec<SparsePostingInput>)> = terms.iter().collect();
    sorted.sort_by_key(|(t, _)| *t);

    {
        let mut field_td = td_writer
            .begin_field(fid.as_u32(), u64::from(doc_count))
            .expect("td field writer");
        for (tok, postings) in sorted {
            let meta = postings_writer
                .write_sparse_term(postings, quant)
                .expect("write sparse term");
            field_td
                .add_posting_term(tok.as_bytes(), &meta)
                .expect("add term");
        }
        field_td.finish().expect("finish field");
    }
    let (td_bytes, _summary) = td_writer.finish().expect("td");

    let field_infos = FieldInfosProto {
        fields: vec![FieldInfoEntry {
            field_id: fid.as_u32(),
            name: "passage_embedding".to_owned(),
            field_type: "sparse_vector".to_owned(),
            multi_valued: false,
            indexed: true,
            doc_values: false,
            stored: false,
            norms: false,
            has_positions: false,
            has_offsets: false,
            analyzer: None,
            similarity: None,
        }],
        schema_version: 1,
    };

    let mut writer =
        QsegWriter::new(SegmentUlid::from_bytes([0x71; 16]), doc_count).expect("qseg writer");
    writer.add_field_infos(&field_infos).expect("field infos");
    writer
        .add_section(SectionKind::Postings, postings_writer.finish())
        .expect("postings");
    writer
        .add_section(SectionKind::TermDictFst, td_bytes)
        .expect("term dict");
    let (bytes, _summary) = writer.into_bytes().expect("finish qseg");
    let qseg = Arc::new(QsegReader::open_bytes(bytes).expect("open qseg"));
    (
        QsegSegmentReader::from_qseg(qseg, None, None).expect("segment reader"),
        fid,
    )
}

fn quantized_weight(w: f32, quant: SparseWeightQuant) -> f32 {
    match quant {
        SparseWeightQuant::Byte1 => dequantize_weight_u8(quantize_weight_u8(w)),
        SparseWeightQuant::Byte2 => dequantize_weight_f16(quantize_weight_f16(w)),
    }
}

#[test]
fn neural_sparse_dsl_parse_serialize_round_trip_and_validation() {
    let json = r#"{
        "neural_sparse": {
            "passage_embedding": {
                "query_tokens": { "rust": 2.5, "search": 1.25 },
                "max_token_score": 3.0,
                "method_parameters": { "top_n": 16, "heap_factor": 1.0 },
                "boost": 1.5,
                "_name": "ns_clause"
            }
        }
    }"#;
    let parsed = parse_query_dsl(json).expect("parse neural_sparse");
    let Query::NeuralSparse(ref q) = parsed else {
        panic!("expected Query::NeuralSparse");
    };
    assert_eq!(q.field, "passage_embedding");
    assert_eq!(q.query_tokens.len(), 2);
    assert_eq!(q.max_token_score, Some(3.0));
    assert_eq!(q.method_parameters.as_ref().unwrap().top_n, Some(16));
    assert_eq!(q.boost, 1.5);
    assert_eq!(q.name.as_deref(), Some("ns_clause"));

    // Canonical serialization round-trip preserves exact AST.
    let serialized = q.to_json_string();
    let reparsed = parse_query_dsl(&serialized).expect("reparse serialized");
    assert!(parsed.canonical_eq(&reparsed));

    // Reject invalid weights and empty clauses.
    for bad in [
        r#"{"neural_sparse":{"f":{"query_tokens":{"a":0.0}}}}"#,
        r#"{"neural_sparse":{"f":{"query_tokens":{"a":-1.0}}}}"#,
        r#"{"neural_sparse":{"f":{"max_token_score":0.0}}}"#,
        r#"{"neural_sparse":{"f":{"method_parameters":{"top_n":0}}}}"#,
        r#"{"neural_sparse":{"f":{}}}"#,
    ] {
        assert!(parse_query_dsl(bad).is_err(), "expected error for {bad}");
    }
}

#[test]
fn neural_sparse_model_id_hook_and_top_n_pruning() {
    struct MockEncoder;
    impl NeuralSparseEncoder for MockEncoder {
        fn encode(&self, model_id: &str, query_text: &str) -> QuorixResult<Vec<(String, f32)>> {
            assert_eq!(model_id, "splade-v3");
            assert_eq!(query_text, "fast search");
            Ok(vec![
                ("fast".to_owned(), 2.0),
                ("search".to_owned(), 3.0),
                ("index".to_owned(), 0.5),
            ])
        }
    }

    let q = NeuralSparseQuery {
        field: "passage_embedding".to_owned(),
        model_id: Some("splade-v3".to_owned()),
        query_text: Some("fast search".to_owned()),
        method_parameters: Some(quorix_query::NeuralSparseMethodParams {
            top_n: Some(2),
            heap_factor: None,
        }),
        ..NeuralSparseQuery::default()
    };

    // Missing hook returns clean IllegalArgument.
    let err = resolve_query_tokens(&q, None).unwrap_err();
    assert!(matches!(err, QuorixError::IllegalArgument { .. }));

    // Registered hook resolves tokens and applies top_n=2 pruning.
    let (tokens, pruned) = resolve_query_tokens(&q, Some(&MockEncoder)).expect("resolve");
    assert_eq!(pruned, 1);
    assert_eq!(tokens.len(), 2);
    assert_eq!(tokens[0].0, "search");
    assert_eq!(tokens[1].0, "fast");
}

#[test]
fn neural_sparse_bmw_exact_top_k_parity_and_60pct_block_skip_rate() {
    const DOCS: u32 = 2560; // 20 full 128-doc BP128 blocks per term
    const TOP_K: usize = 10;

    // Skewed Zipfian-like distribution: most blocks have small background weights (~0.05..0.15)
    // while a few planted high-weight documents in sparse blocks dominate the top-K heap.
    let terms_spec: &[(&str, f32, u32)] = &[
        ("rust", 2.4, 3),
        ("search", 1.9, 5),
        ("vector", 1.5, 7),
        ("sparse", 1.2, 11),
    ];

    for quant in [SparseWeightQuant::Byte1, SparseWeightQuant::Byte2] {
        let mut postings_by_term: Vec<(&str, Vec<SparsePostingInput>)> = Vec::new();
        let mut brute_scores = vec![0.0_f32; DOCS as usize];

        for &(tok, qw, prime) in terms_spec {
            let mut list = Vec::with_capacity(DOCS as usize);
            for d in 0..DOCS {
                let block = d / 128;
                // Realistic skewed Zipfian distribution: strong docs appear across early blocks
                // (filling the top-K heap) plus a couple of sparse spikes later in the segment;
                // the remaining ~80% of blocks hold low background weights.
                let raw_w = if (block == 0 && d % 128 < 6)
                    || (block == 1 && d % 128 < 4)
                    || (block == 2 && d % 128 == 10)
                    || (block == 3 && d % 128 == 25)
                    || (block == 8 && d % 128 == 42 && tok == "rust")
                    || (block == 15 && d % 128 == 7 && tok == "search")
                {
                    2.5 + ((d + prime) % 7) as f32 * 0.4
                } else {
                    0.05 + ((d * prime) % 10) as f32 * 0.01
                };
                list.push(SparsePostingInput::new(d, raw_w));
                brute_scores[d as usize] += quantized_weight(raw_w, quant) * qw;
            }
            postings_by_term.push((tok, list));
        }

        let (reader, _fid) = build_corpus_segment(DOCS, &postings_by_term, quant);
        let sec = SecurityContext::unrestricted();

        let q = NeuralSparseQuery {
            field: "passage_embedding".to_owned(),
            query_tokens: terms_spec
                .iter()
                .map(|&(t, w, _)| (t.to_owned(), w))
                .collect(),
            ..NeuralSparseQuery::default()
        };

        let mut collector = TopKCollector::new(TOP_K, TrackTotalHits::Count(TOP_K as u64));
        let stats = execute_neural_sparse_on_segment(&q, &reader, &sec, 0, &mut collector, None)
            .expect("execute neural_sparse BMW");

        // Compute brute-force exact top-K.
        let mut expected: Vec<(u32, f32)> = brute_scores
            .iter()
            .enumerate()
            .map(|(d, &s)| (d as u32, s))
            .collect();
        expected.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        expected.truncate(TOP_K);

        let result = collector.finish();
        assert_eq!(result.hits.len(), TOP_K);
        for (i, (hit, &(exp_doc, exp_score))) in result.hits.iter().zip(&expected).enumerate() {
            assert_eq!(
                hit.doc_id, exp_doc,
                "quant={quant:?} rank {i} doc mismatch: got {}, expected {exp_doc}",
                hit.doc_id
            );
            assert!(
                (hit.score - exp_score).abs() < 1e-4,
                "quant={quant:?} rank {i} score mismatch: got {}, expected {exp_score}",
                hit.score
            );
        }

        // Verify >= 60% block skip rate across the 80 total blocks (4 terms * 20 blocks).
        assert_eq!(stats.total_blocks, 80);
        assert!(
            stats.skip_rate() >= 0.60,
            "quant={quant:?} expected >= 60% block skip rate, got {:.2}% ({}/{})",
            stats.skip_rate() * 100.0,
            stats.blocks_skipped,
            stats.total_blocks
        );

        // Verify max_token_score capping parity against brute-force.
        let cap = 2.0_f32;
        let q_capped = NeuralSparseQuery {
            max_token_score: Some(cap),
            ..q.clone()
        };
        let mut cap_brute = vec![0.0_f32; DOCS as usize];
        for (tok, list) in &postings_by_term {
            let qw = terms_spec.iter().find(|&&(t, _, _)| t == *tok).unwrap().1;
            for inp in list {
                cap_brute[inp.doc_id as usize] +=
                    (quantized_weight(inp.weight, quant) * qw).min(cap);
            }
        }
        let mut cap_expected: Vec<(u32, f32)> = cap_brute
            .iter()
            .enumerate()
            .map(|(d, &s)| (d as u32, s))
            .collect();
        cap_expected.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        cap_expected.truncate(TOP_K);

        let mut cap_col = TopKCollector::new(TOP_K, TrackTotalHits::Count(TOP_K as u64));
        execute_neural_sparse_on_segment(&q_capped, &reader, &sec, 0, &mut cap_col, None)
            .expect("capped BMW");
        let cap_res = cap_col.finish();
        for (hit, &(exp_doc, exp_score)) in cap_res.hits.iter().zip(&cap_expected) {
            assert_eq!(hit.doc_id, exp_doc);
            assert!((hit.score - exp_score).abs() < 1e-4);
        }

        // Verify FLS fail-closed: excluded field returns 0 hits.
        let denied = SecurityContext::unrestricted()
            .with_fls(FlsPolicy::Exclude(vec!["passage_embedding".to_owned()]));
        let mut denied_col = TopKCollector::new(TOP_K, TrackTotalHits::Count(TOP_K as u64));
        execute_neural_sparse_on_segment(&q, &reader, &denied, 0, &mut denied_col, None)
            .expect("denied BMW");
        assert!(denied_col.finish().hits.is_empty());
    }
}
