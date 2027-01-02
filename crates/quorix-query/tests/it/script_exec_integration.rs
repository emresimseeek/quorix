//! Integration tests for `script_score`, `script` filter query,
//! `function_score.script_score`, Tier-1 Cranelift JIT auto-promotion (`> 1_000` docs),
//! vector similarity scoring, and fail-closed `SecurityContext` FLS/DLS enforcement.

#![deny(unsafe_code)]

use std::sync::Arc;

use quorix_analysis::AnalyzerRegistry;
use quorix_common::{FieldId, FlsPolicy, SecurityContext, SegmentUlid};
use quorix_index::{
    DocValuesSectionWriter, FieldInfoEntry, FieldInfosProto, QsegReader, QsegSegmentReader,
    QsegWriter, SectionKind,
};
use quorix_painless::ScriptContext;
use quorix_query::{
    CompiledSearchScript, Query, QueryExecOptions, ScriptParam, ScriptSpec, SegmentDocValuesBridge,
    execute_query_on_segment, parse_query_dsl,
};

fn ulid_from_seed(seed: u64) -> SegmentUlid {
    let mut bytes = [0u8; 16];
    bytes[..8].copy_from_slice(&seed.to_be_bytes());
    bytes[8..].copy_from_slice(&seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).to_be_bytes());
    SegmentUlid::from_bytes(bytes)
}

struct DocRow {
    weight: f64,
    secret: f64,
    tag: &'static str,
    embedding: Vec<f64>,
}

fn build_segment(rows: &[DocRow]) -> QsegSegmentReader {
    let doc_count = rows.len() as u32;
    let mut qseg = QsegWriter::new(ulid_from_seed(203_001), doc_count).expect("QsegWriter::new");

    let field_infos = FieldInfosProto {
        schema_version: 1,
        fields: vec![
            FieldInfoEntry {
                field_id: 1,
                name: "weight".to_owned(),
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
                field_id: 2,
                name: "secret".to_owned(),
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
                field_id: 3,
                name: "tag".to_owned(),
                field_type: "keyword".to_owned(),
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
                field_id: 4,
                name: "embedding".to_owned(),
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
        ],
    };
    qseg.add_field_infos(&field_infos).expect("add_field_infos");

    let mut dv = DocValuesSectionWriter::new(doc_count).expect("dv writer");
    let weights: Vec<Option<f64>> = rows.iter().map(|r| Some(r.weight)).collect();
    dv.add_f64_column(FieldId::new(1), &weights)
        .expect("add weight");

    let secrets: Vec<Option<f64>> = rows.iter().map(|r| Some(r.secret)).collect();
    dv.add_f64_column(FieldId::new(2), &secrets)
        .expect("add secret");

    let tags: Vec<Option<&[u8]>> = rows.iter().map(|r| Some(r.tag.as_bytes())).collect();
    dv.add_sorted_keyword_column(FieldId::new(3), &tags)
        .expect("add tag");

    let emb_entries: Vec<Vec<f64>> = rows.iter().map(|r| r.embedding.clone()).collect();
    if emb_entries.iter().any(|v| !v.is_empty()) {
        dv.add_multi_f64_column(FieldId::new(4), &emb_entries)
            .expect("add embedding");
    }

    let (dv_bytes, _) = dv.finish().expect("finish dv");
    qseg.add_section(SectionKind::DocValues, dv_bytes)
        .expect("add DocValues");

    let (bytes, _) = qseg.into_bytes().expect("into_bytes");
    let reader = Arc::new(QsegReader::open_bytes(bytes).expect("open_bytes"));
    QsegSegmentReader::from_qseg(reader, None, None).expect("from_qseg")
}

#[test]
fn script_score_query_evaluates_score_doc_and_params() {
    let seg = build_segment(&[
        DocRow {
            weight: 2.0,
            secret: 99.0,
            tag: "a",
            embedding: vec![1.0, 0.0],
        },
        DocRow {
            weight: 5.0,
            secret: 99.0,
            tag: "b",
            embedding: vec![0.0, 1.0],
        },
    ]);
    let dsl = r#"{
        "script_score": {
            "query": { "match_all": {} },
            "script": {
                "source": "_score * doc['weight'].value + params.offset",
                "params": { "offset": 1.5 }
            }
        }
    }"#;
    let query: Query = parse_query_dsl(dsl).expect("parse script_score");
    let res = execute_query_on_segment(
        &query,
        &seg,
        &SecurityContext::unrestricted(),
        &AnalyzerRegistry::with_builtins(),
        QueryExecOptions::default(),
    )
    .expect("execute");

    assert_eq!(res.hits.len(), 2);
    assert!((res.hits[0].score - 6.5).abs() < 1e-4);
    assert!((res.hits[1].score - 3.5).abs() < 1e-4);
}

#[test]
fn script_score_vector_cosine_and_dot_product() {
    let seg = build_segment(&[
        DocRow {
            weight: 1.0,
            secret: 0.0,
            tag: "aligned",
            embedding: vec![1.0, 0.0],
        },
        DocRow {
            weight: 1.0,
            secret: 0.0,
            tag: "orthogonal",
            embedding: vec![0.0, 1.0],
        },
    ]);
    let dsl = r#"{
        "script_score": {
            "query": { "match_all": {} },
            "script": {
                "source": "cosineSimilarity(params.query_value, doc['embedding']) + 1.0",
                "params": { "query_value": [1.0, 0.0] }
            }
        }
    }"#;
    let query = parse_query_dsl(dsl).expect("parse cosine script_score");
    let res = execute_query_on_segment(
        &query,
        &seg,
        &SecurityContext::unrestricted(),
        &AnalyzerRegistry::with_builtins(),
        QueryExecOptions::default(),
    )
    .expect("execute cosine");

    assert_eq!(res.hits.len(), 2);
    assert_eq!(res.hits[0].doc_id, 0);
    assert!((res.hits[0].score - 2.0).abs() < 1e-4);
    assert_eq!(res.hits[1].doc_id, 1);
    assert!((res.hits[1].score - 1.0).abs() < 1e-4);
}

#[test]
fn script_score_rejects_negative_score() {
    let seg = build_segment(&[DocRow {
        weight: -5.0,
        secret: 0.0,
        tag: "neg",
        embedding: vec![1.0, 0.0],
    }]);
    let dsl = r#"{
        "script_score": {
            "query": { "match_all": {} },
            "script": { "source": "doc['weight'].value" }
        }
    }"#;
    let query = parse_query_dsl(dsl).expect("parse");
    let err = execute_query_on_segment(
        &query,
        &seg,
        &SecurityContext::unrestricted(),
        &AnalyzerRegistry::with_builtins(),
        QueryExecOptions::default(),
    )
    .expect_err("negative score must be rejected");
    assert!(err.to_string().contains("negative"));
}

#[test]
fn script_filter_query_and_function_score_script_score() {
    let seg = build_segment(&[
        DocRow {
            weight: 1.0,
            secret: 0.0,
            tag: "low",
            embedding: vec![1.0, 0.0],
        },
        DocRow {
            weight: 10.0,
            secret: 0.0,
            tag: "high",
            embedding: vec![0.0, 1.0],
        },
    ]);

    let filter_dsl = r#"{
        "script": {
            "script": {
                "source": "doc['weight'].value >= params.min_w",
                "params": { "min_w": 5.0 }
            }
        }
    }"#;
    let fq = parse_query_dsl(filter_dsl).expect("parse script filter");
    let fres = execute_query_on_segment(
        &fq,
        &seg,
        &SecurityContext::unrestricted(),
        &AnalyzerRegistry::with_builtins(),
        QueryExecOptions::default(),
    )
    .expect("exec filter");
    assert_eq!(fres.hits.len(), 1);
    assert_eq!(fres.hits[0].doc_id, 1);

    let fs_dsl = r#"{
        "function_score": {
            "query": { "match_all": {} },
            "functions": [
                {
                    "script_score": {
                        "script": { "source": "doc['weight'].value * 3.0" }
                    }
                }
            ]
        }
    }"#;
    let fsq = parse_query_dsl(fs_dsl).expect("parse function_score");
    let fsres = execute_query_on_segment(
        &fsq,
        &seg,
        &SecurityContext::unrestricted(),
        &AnalyzerRegistry::with_builtins(),
        QueryExecOptions::default(),
    )
    .expect("exec function_score");
    assert_eq!(fsres.hits.len(), 2);
    assert!((fsres.hits[0].score - 30.0).abs() < 1e-4);
    assert!((fsres.hits[1].score - 3.0).abs() < 1e-4);
}

#[test]
fn tier1_cranelift_auto_promotion_over_1000_docs_matches_tier0() {
    let rows: Vec<DocRow> = (0..1_010)
        .map(|i| DocRow {
            weight: (i % 17) as f64 + 1.0,
            secret: 42.0,
            tag: "bulk",
            embedding: Vec::new(),
        })
        .collect();
    let seg = build_segment(&rows);
    let sec = SecurityContext::unrestricted();
    let spec = ScriptSpec::painless(
        // A plain calculation needs no compilation; a local that changes does.
        "double sum = params.offset; sum += _score * doc['weight'].value; return sum",
    )
    .with_param("offset", ScriptParam::Float(2.5));

    let mut tier0 = CompiledSearchScript::compile(&spec, ScriptContext::Score).expect("t0");
    let mut tier1 =
        CompiledSearchScript::compile_for_segment(&spec, ScriptContext::Score, rows.len() as u64)
            .expect("t1");
    let mut bridge = SegmentDocValuesBridge::new(&seg, &sec, tier0.referenced_fields());

    for doc_id in 0..rows.len() as u32 {
        assert!(bridge.load_doc(doc_id));
        let s0 = tier0
            .eval_score_on_bridge(&bridge, &sec, 1.5, false)
            .expect("eval t0");
        let s1 = tier1
            .eval_score_on_bridge(&bridge, &sec, 1.5, false)
            .expect("eval t1");
        assert!(
            (s0 - s1).abs() < 1e-9,
            "mismatch at doc {doc_id}: {s0} vs {s1}"
        );
    }
    assert!(!tier0.used_tier1());
    assert!(
        tier1.used_tier1(),
        "expected Tier-1 Cranelift auto-promotion when live_doc_count > 1_000"
    );
}

#[test]
fn security_context_fls_and_dls_fail_closed() {
    let seg = build_segment(&[
        DocRow {
            weight: 2.0,
            secret: 100.0,
            tag: "ok",
            embedding: Vec::new(),
        },
        DocRow {
            weight: 9.0,
            secret: 200.0,
            tag: "hidden",
            embedding: Vec::new(),
        },
    ]);

    // FLS: deny `secret` field.
    let fls = FlsPolicy::Exclude(vec!["secret".to_owned()]);
    let fls_sec = SecurityContext::unrestricted().with_fls(fls);
    let mut fls_script = CompiledSearchScript::compile(
        &ScriptSpec::painless("doc['secret'].size() == 0"),
        ScriptContext::Filter,
    )
    .expect("compile fls");
    let mut fls_bridge =
        SegmentDocValuesBridge::new(&seg, &fls_sec, fls_script.referenced_fields());
    assert!(fls_bridge.load_doc(0));
    assert!(
        fls_script
            .eval_filter_on_bridge(&fls_bridge, &fls_sec)
            .expect("eval fls"),
        "FLS-denied field must appear empty to scripts"
    );

    // DLS: allow only doc 0 by attaching a live-doc/DLS mask to the segment reader.
    let dls_seg = {
        let mut qseg = QsegWriter::new(ulid_from_seed(203_002), 2).expect("QsegWriter::new");
        let field_infos = FieldInfosProto {
            schema_version: 1,
            fields: vec![FieldInfoEntry {
                field_id: 1,
                name: "weight".to_owned(),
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
            }],
        };
        qseg.add_field_infos(&field_infos).expect("add_field_infos");
        let mut dv = DocValuesSectionWriter::new(2).expect("dv writer");
        dv.add_f64_column(FieldId::new(1), &[Some(2.0), Some(9.0)])
            .expect("add weight");
        let (dv_bytes, _) = dv.finish().expect("finish dv");
        qseg.add_section(SectionKind::DocValues, dv_bytes)
            .expect("add DocValues");
        let (bytes, _) = qseg.into_bytes().expect("into_bytes");
        let reader = Arc::new(QsegReader::open_bytes(bytes).expect("open_bytes"));
        let mut dls_bm =
            quorix_index::LiveDocs::new_all_live(ulid_from_seed(203_002), 2).expect("live_docs");
        dls_bm.delete(1).expect("delete");
        QsegSegmentReader::from_qseg(reader, Some(Arc::new(dls_bm)), None).expect("from_qseg")
    };
    let dls_sec = SecurityContext::unrestricted();
    let dls_script = CompiledSearchScript::compile(
        &ScriptSpec::painless("doc['weight'].value"),
        ScriptContext::Score,
    )
    .expect("compile dls");
    let mut dls_bridge =
        SegmentDocValuesBridge::new(&dls_seg, &dls_sec, dls_script.referenced_fields());
    assert!(dls_bridge.load_doc(0));
    assert!(
        !dls_bridge.load_doc(1),
        "DLS-excluded doc must not be loaded"
    );
}

#[test]
fn search_and_update_scripts_map_cancel_to_task_cancelled() {
    let cancel = quorix_common::CancellationToken::new();
    cancel.cancel();

    let mut filter = CompiledSearchScript::compile(
        &ScriptSpec::painless(
            "long s = 1; for (int i = 0; i < 999999; i++) { s = (s * 31 + i) % 1000003; } return s >= 0",
        ),
        ScriptContext::Filter,
    )
    .expect("compile filter");
    filter.set_cancel(Some(&cancel));
    let err = filter
        .eval_with_params(&[], None)
        .expect_err("cancelled tier0 filter");
    assert!(
        matches!(err, quorix_common::QuorixError::TaskCancelled { .. }),
        "expected TaskCancelled, got {err:?}"
    );
    filter.maybe_promote_tier1(2_000);
    let err = filter
        .eval_with_params(&[], None)
        .expect_err("cancelled tier1 filter");
    assert!(
        matches!(err, quorix_common::QuorixError::TaskCancelled { .. }),
        "expected TaskCancelled, got {err:?}"
    );

    let mut mutator = quorix_query::CompiledSourceMutator::compile_update(&ScriptSpec::painless(
        "long s = 1; for (int i = 0; i < 999999; i++) { s = (s * 31 + i) % 1000003; } ctx._source.s = s;",
    ))
    .expect("compile update");
    mutator.set_cancel(Some(&cancel));
    let err = mutator
        .apply_by_query(&quorix_query::ByQueryDoc {
            index: "items",
            id: "1",
            version: 1,
            routing: None,
            source_json: br#"{}"#,
        })
        .expect_err("cancelled update");
    assert!(
        matches!(err, quorix_common::QuorixError::TaskCancelled { .. }),
        "expected TaskCancelled, got {err:?}"
    );
}
