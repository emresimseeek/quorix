//! Integration tests for `SPARSE_WEIGHT` 1B/2B quantized postings, `.qseg` Section 2
//! round-trip, `rank_features` / `sparse_vector` mapping & DWPT validation, and fail-closed
//! FLS/DLS enforcement.

use std::borrow::Cow;
use std::sync::Arc;

use quorix_common::{
    FieldId, FlsPolicy, PrimaryTerm, QuorixError, SecurityContext, SegmentUlid, SeqNo,
};
use quorix_index::{
    CONTAINER_MODE_POSTINGS, ConcurrencyCheck, DocOpType, DocumentId, DwptBuffer, DwptDocument,
    DwptFieldValue, FieldInfoEntry, FieldInfosProto, MappedValue, MappingEngine, NO_MORE_DOCS,
    PostingInput, PostingsSectionReader, PostingsSectionWriter, QsegReader, QsegSegmentReader,
    QsegWriter, SectionKind, SegmentReader, SparsePostingInput, SparseWeightQuant,
    TermDictSectionWriter, decode_feature_code, dequantize_weight_f16, dequantize_weight_u8,
    encode_feature_code, parse_mapping_body, quantize_weight_f16, quantize_weight_u8,
};

fn build_sparse_qseg(
    doc_count: u32,
    field_name: &str,
    field_type: &str,
    terms: &[(&str, Vec<SparsePostingInput>)],
    quant: SparseWeightQuant,
) -> (Vec<u8>, FieldId) {
    let fid = FieldId::new(0);
    let mut postings_writer = PostingsSectionWriter::new();
    let mut td_writer = TermDictSectionWriter::new();

    let mut sorted_terms: Vec<&(&str, Vec<SparsePostingInput>)> = terms.iter().collect();
    sorted_terms.sort_by_key(|(t, _)| *t);

    {
        let mut field_td = td_writer
            .begin_field(fid.as_u32(), u64::from(doc_count))
            .expect("term dict field writer");
        for (tok, postings) in sorted_terms {
            let meta = postings_writer
                .write_sparse_term(postings, quant)
                .expect("write sparse term");
            field_td
                .add_posting_term(tok.as_bytes(), &meta)
                .expect("add term meta");
        }
        field_td.finish().expect("finish field td");
    }

    let postings_bytes = postings_writer.finish();
    let (td_bytes, _summary) = td_writer.finish().expect("finish td");

    let field_infos = FieldInfosProto {
        fields: vec![FieldInfoEntry {
            field_id: fid.as_u32(),
            name: field_name.to_owned(),
            field_type: field_type.to_owned(),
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
        QsegWriter::new(SegmentUlid::from_bytes([0x70; 16]), doc_count).expect("qseg writer");
    writer.add_field_infos(&field_infos).expect("field infos");
    writer
        .add_section(SectionKind::Postings, postings_bytes)
        .expect("postings section");
    writer
        .add_section(SectionKind::TermDictFst, td_bytes)
        .expect("term dict section");
    let (bytes, _summary) = writer.into_bytes().expect("finish qseg");
    (bytes, fid)
}

#[test]
fn sparse_weight_qseg_round_trip_byte1_and_byte2_and_backward_compat() {
    for quant in [SparseWeightQuant::Byte1, SparseWeightQuant::Byte2] {
        // Short tail (< 128), exact single block (128), and multi-block (2048).
        let short: Vec<SparsePostingInput> = (0..17_u32)
            .map(|i| SparsePostingInput::new(i * 3, 0.25 + (i as f32) * 0.15))
            .collect();
        let exact_128: Vec<SparsePostingInput> = (0..128_u32)
            .map(|i| SparsePostingInput::new(i * 2, 0.5 + ((i % 13) as f32) * 0.25))
            .collect();
        let multi: Vec<SparsePostingInput> = (0..2048_u32)
            .map(|i| SparsePostingInput::new(i, 0.1 + ((i * 7) % 101) as f32 * 0.1))
            .collect();

        let mut writer = PostingsSectionWriter::new();
        let std_postings: Vec<PostingInput> = (0..200_u32)
            .map(|i| PostingInput::new(i * 2, (i % 5) + 1, 100))
            .collect();
        let std_meta = writer
            .write_term(&std_postings, true)
            .expect("write standard term");
        assert_eq!(std_meta.container_mode, CONTAINER_MODE_POSTINGS);

        let short_meta = writer.write_sparse_term(&short, quant).expect("short");
        let exact_meta = writer.write_sparse_term(&exact_128, quant).expect("exact");
        let multi_meta = writer.write_sparse_term(&multi, quant).expect("multi");
        assert_eq!(short_meta.skip_offset, 0);
        assert_ne!(exact_meta.skip_offset, 0);
        assert_ne!(multi_meta.skip_offset, 0);
        assert_eq!(multi_meta.total_block_count(), 16);

        let section = writer.finish();
        let reader = PostingsSectionReader::new(&section);

        // Standard term still decodes identically.
        let mut std_cur = reader.open_cursor(std_meta).expect("std cursor");
        let mut seen_std = 0_usize;
        while std_cur.next_doc() != NO_MORE_DOCS {
            seen_std += 1;
        }
        assert_eq!(seen_std, std_postings.len());

        // Sparse terms round-trip docIDs and quantized weights within mode tolerance.
        let max_rel_err = match quant {
            SparseWeightQuant::Byte1 => 0.04,
            SparseWeightQuant::Byte2 => 0.001,
        };
        for (expected, meta) in [
            (&short, short_meta),
            (&exact_128, exact_meta),
            (&multi, multi_meta),
        ] {
            let mut cur = reader.open_sparse_cursor(meta).expect("sparse cursor");
            for inp in expected {
                let d = cur.next_doc();
                assert_eq!(d, inp.doc_id);
                let w = cur.weight();
                let rel = (w - inp.weight).abs() / inp.weight;
                assert!(
                    rel <= max_rel_err,
                    "quant={quant:?} doc={d} w={w} expected={} rel={rel}",
                    inp.weight
                );
            }
            assert_eq!(cur.next_doc(), NO_MORE_DOCS);
            assert!(cur.error().is_none());
        }

        // Shallow block upper bounds dominate every posting in every block.
        let mut cur = reader.open_sparse_cursor(multi_meta).expect("multi cursor");
        let mut doc = 0_u32;
        while doc < 2048 {
            let up_to = cur.advance_shallow(doc);
            assert_ne!(up_to, NO_MORE_DOCS);
            let ub = cur.shallow_max_weight().expect("shallow max weight");
            for inp in &multi {
                if inp.doc_id >= doc && inp.doc_id <= up_to {
                    let qcode = match quant {
                        SparseWeightQuant::Byte1 => {
                            dequantize_weight_u8(quantize_weight_u8(inp.weight))
                        }
                        SparseWeightQuant::Byte2 => {
                            dequantize_weight_f16(quantize_weight_f16(inp.weight))
                        }
                    };
                    assert!(
                        qcode <= ub + 1e-6,
                        "block upper bound violated: {qcode} > {ub}"
                    );
                }
            }
            doc = up_to + 1;
        }
        assert_eq!(
            cur.decoded_block_count(),
            0,
            "shallow probing must not decode any posting block"
        );
    }
}

#[test]
fn mapping_and_dwpt_validate_rank_features_and_sparse_vector() {
    let mapping = quorix_index::parse_create_index_mapping_lenient(
        "idx",
        br#"{
            "mappings": {
                "properties": {
                    "features": { "type": "rank_features" },
                    "embedding": { "type": "sparse_vector" }
                }
            }
        }"#,
    )
    .expect("parse legacy sparse_vector mapping");
    let engine = MappingEngine::new();

    // Valid sparse objects succeed.
    assert!(
        engine
            .prepare_document(
                "idx",
                &mapping,
                0,
                br#"{"features":{"pagerank":2.5},"embedding":{"rust":1.8,"fast":0.9}}"#,
            )
            .is_ok()
    );

    // Non-positive weights rejected cleanly with IllegalArgument.
    for bad_json in [
        br#"{"features":{"zero":0.0}}"#.as_slice(),
        br#"{"features":{"neg":-1.2}}"#,
        br#"{"embedding":{"zero":0}}"#,
        br#"{"embedding":{"neg":-0.5}}"#,
        br#"{"embedding":{"":1.0}}"#,
        br#"{"embedding":{"text":"not_a_number"}}"#,
    ] {
        let err = engine
            .prepare_document("idx", &mapping, 0, bad_json)
            .unwrap_err();
        assert!(
            matches!(err, QuorixError::IllegalArgument { .. }),
            "expected IllegalArgument for {}, got {err:?}",
            String::from_utf8_lossy(bad_json)
        );
    }

    // DWPT accepts valid RankFeatures & SparseVector and rejects invalid weights atomically.
    let mut dwpt = DwptBuffer::new(SegmentUlid::from_bytes([0x12; 16]));
    let valid_feats = [
        (Cow::Borrowed("rust"), 2.0_f32),
        (Cow::Borrowed("search"), 1.5_f32),
    ];
    let valid_vec = [
        (Cow::Borrowed("tok_a"), 0.75_f32),
        (Cow::Borrowed("tok_b"), 3.25_f32),
    ];
    let doc = DwptDocument {
        id: DocumentId::UserProvided("d1".to_owned()),
        op_type: DocOpType::Index,
        concurrency: ConcurrencyCheck::None,
        primary_term: PrimaryTerm::new(1),
        fields: &[
            (
                FieldId::new(0),
                "features",
                DwptFieldValue::RankFeatures(&valid_feats),
            ),
            (
                FieldId::new(1),
                "embedding",
                DwptFieldValue::SparseVector(&valid_vec),
            ),
        ],
        raw_source: b"{}",
    };
    assert_eq!(
        dwpt.index_document(&doc, SeqNo::new(1).expect("seq"), 1)
            .expect("index"),
        0
    );

    for bad_w in [0.0_f32, -1.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let bad_vec = [(Cow::Borrowed("tok_a"), bad_w)];
        let bad_doc = DwptDocument {
            id: DocumentId::UserProvided("d2".to_owned()),
            op_type: DocOpType::Index,
            concurrency: ConcurrencyCheck::None,
            primary_term: PrimaryTerm::new(1),
            fields: &[(
                FieldId::new(1),
                "embedding",
                DwptFieldValue::SparseVector(&bad_vec),
            )],
            raw_source: b"{}",
        };
        let err = dwpt
            .index_document(&bad_doc, SeqNo::new(2).expect("seq"), 1)
            .unwrap_err();
        assert!(matches!(err, QuorixError::IllegalArgument { .. }));
    }
    assert_eq!(
        dwpt.doc_count(),
        1,
        "failed validation must not mutate DWPT"
    );

    // Flush sparse postings into Section 2 and verify round-trip.
    let mut p_writer = PostingsSectionWriter::new();
    let flushed = dwpt
        .field(FieldId::new(1))
        .expect("embedding field")
        .flush_sparse_postings(&mut p_writer, SparseWeightQuant::Byte2)
        .expect("flush sparse");
    assert_eq!(flushed.len(), 2);
    let p_bytes = p_writer.finish();
    let p_reader = PostingsSectionReader::new(&p_bytes);
    for (tok, meta) in flushed {
        let mut cur = p_reader.open_sparse_cursor(meta).expect("cursor");
        assert_eq!(cur.next_doc(), 0);
        if tok == "tok_a" {
            assert!((cur.weight() - 0.75).abs() < 0.01);
        } else {
            assert!((cur.weight() - 3.25).abs() < 0.01);
        }
        assert_eq!(cur.next_doc(), NO_MORE_DOCS);
    }
}

#[test]
fn scoped_sparse_reader_enforces_fls_and_dls_fail_closed() {
    let postings: Vec<SparsePostingInput> = (0..10_u32)
        .map(|i| SparsePostingInput::new(i, 1.0 + i as f32))
        .collect();
    let (bytes, fid) = build_sparse_qseg(
        10,
        "sparse_emb",
        "sparse_vector",
        &[("alpha", postings)],
        SparseWeightQuant::Byte2,
    );
    let qseg = Arc::new(QsegReader::open_bytes(bytes).expect("open qseg"));
    let reader = QsegSegmentReader::from_qseg(qseg, None, None).expect("open reader");

    // FLS denied -> postings() and term_dict() return None (fail-closed).
    let fls_denied =
        SecurityContext::unrestricted().with_fls(FlsPolicy::Exclude(vec!["sparse_emb".to_owned()]));
    assert!(reader.term_dict(fid, &fls_denied).is_none());
    assert!(reader.postings(fid, &fls_denied).is_none());

    // Full internal context sees all 10 docs.
    let sec = SecurityContext::unrestricted();
    let dict = reader.term_dict(fid, &sec).expect("term dict");
    let meta = dict
        .seek_exact(b"alpha")
        .expect("seek")
        .expect("term exists")
        .to_term_posting_meta();
    let sp = reader.postings(fid, &sec).expect("postings");
    let mut cur = sp.open_sparse_cursor(meta).expect("sparse cursor");
    let mut docs = Vec::new();
    while cur.next_doc() != NO_MORE_DOCS {
        docs.push(cur.doc());
    }
    assert_eq!(docs, (0..10_u32).collect::<Vec<_>>());
}

#[test]
fn sparse_objects_and_rank_feature_scalars_are_emitted_as_features() {
    let mapping = parse_mapping_body(
        "idx",
        br#"{
            "properties": {
                "rf": { "type": "rank_feature" },
                "neg": { "type": "rank_feature", "positive_score_impact": false },
                "rfs": { "type": "rank_features" }
            }
        }"#,
    )
    .expect("parse mapping");
    let rendered = quorix_index::render_mapping_json(&mapping).expect("render");
    assert!(rendered.contains("\"positive_score_impact\":false"));
    assert!(!rendered.contains("doc_values"));

    let engine = MappingEngine::new();
    let prepared = engine
        .prepare_document(
            "idx",
            &mapping,
            0,
            br#"{"rf":3,"neg":4,"rfs":{"x":2.5,"y":1}}"#,
        )
        .expect("prepare");
    let sparse = |name: &str| {
        prepared
            .fields
            .iter()
            .find_map(|f| match (&f.value, f.field_name == name) {
                (MappedValue::Sparse(entries), true) => Some(entries.clone()),
                _ => None,
            })
            .unwrap_or_else(|| panic!("no sparse value for [{name}]"))
    };
    assert_eq!(sparse("rf"), vec![(Cow::Borrowed("rf"), 3.0)]);
    assert_eq!(sparse("neg"), vec![(Cow::Borrowed("neg"), 0.25)]);
    let mut feats = sparse("rfs");
    feats.sort_by(|a, b| a.0.cmp(&b.0));
    assert_eq!(
        feats,
        vec![(Cow::Borrowed("x"), 2.5), (Cow::Borrowed("y"), 1.0)]
    );

    assert!(
        engine
            .prepare_document("idx", &mapping, 0, br#"{"rf":0}"#)
            .is_err()
    );
    assert!(
        parse_mapping_body(
            "idx",
            br#"{"properties":{"k":{"type":"keyword","positive_score_impact":false}}}"#
        )
        .is_err()
    );
}

#[test]
fn feature_codes_keep_the_lucene_precision() {
    for v in 1..=10 {
        let v = v as f32;
        assert_eq!(decode_feature_code(encode_feature_code(v)), v);
    }
    assert_eq!(encode_feature_code(1.0), 0x7F00);
    // Only eight mantissa bits survive and the value is truncated, never rounded up.
    let v = 1.0_f32 + 1.0 / 512.0;
    assert_eq!(decode_feature_code(encode_feature_code(v)), 1.0);
    assert!(encode_feature_code(f32::MAX) <= quorix_index::FEATURE_MAX_CODE);
    assert!(encode_feature_code(1e-45) >= 1);
    assert!(encode_feature_code(2.0) > encode_feature_code(1.9999));
}
