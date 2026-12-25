//! Unit and integration tests for `quorix_search::pipeline`:
//! - Pipeline parsing & strict validation (unknown processors, invalid techniques, bad weights)
//! - `request_processors`: `filter_query`, `sort`, `oversample`, `set_size`
//! - `phase_results_processors`: `normalization-processor` (Min-Max, L2, Z-Score) &
//!   `score-ranker-processor` (RRF)
//! - `response_processors`: `rename_field`, `truncate_hits`, `collapse`
//! - `ignore_failure` and `PipelineExecutionTelemetry`.

#![deny(unsafe_code)]

use std::collections::BTreeMap;

use bytes::Bytes;
use quorix_query::{
    CombinationTechnique, HybridFusionConfig, NormalizationTechnique, Query, TotalHits,
    TotalHitsRelation, parse_query_dsl,
};
use quorix_search::{
    PipelineExecutionTelemetry, PipelineStage, SearchHitDocument, SearchPipelineDefinition,
    SearchRequest, SearchResponse, SortField, SortOrder,
};

fn make_hit(id: &str, score: f32, source: &str) -> SearchHitDocument {
    SearchHitDocument {
        index: "items".to_owned(),
        id: id.to_owned(),
        score: Some(score),
        segment_index: 0,
        doc_id: 0,
        source: Some(Bytes::from(source.to_owned())),
        full_source: None,
        sort: Vec::new(),
        fields: BTreeMap::new(),
        explanation: None,
    }
}

fn make_response(hits: Vec<SearchHitDocument>) -> SearchResponse {
    let max_score = hits.iter().filter_map(|h| h.score).reduce(f32::max);
    let len = hits.len() as u64;
    SearchResponse {
        took_ms: 1,
        timed_out: false,
        total_hits: TotalHits {
            value: len,
            relation: TotalHitsRelation::Eq,
        },
        max_score,
        hits,
        rag_answer: None,
    }
}

#[test]
fn parses_and_executes_normalization_and_rrf_phase_processors() {
    let norm_def = SearchPipelineDefinition::parse(
        "norm-pipe",
        br#"{
            "description": "Min-Max weighted",
            "version": 1,
            "phase_results_processors": [
                {
                    "normalization-processor": {
                        "tag": "norm1",
                        "normalization": { "technique": "min_max" },
                        "combination": {
                            "technique": "arithmetic_mean",
                            "parameters": { "weights": [0.7, 0.3] }
                        }
                    }
                }
            ]
        }"#,
    )
    .expect("parse norm");

    let q = parse_query_dsl(r#"{"match_all":{}}"#).expect("query");
    let mut req = SearchRequest::new("items", q.clone());
    let mut tel = PipelineExecutionTelemetry::new(&norm_def.id);
    norm_def
        .execute_phase_results_processors(&mut req, Some(&mut tel))
        .expect("exec norm");
    assert_eq!(
        req.hybrid_fusion,
        Some(HybridFusionConfig::NormalizationAndCombination {
            normalization: NormalizationTechnique::MinMax,
            combination: CombinationTechnique::ArithmeticMean {
                weights: Some(vec![0.7, 0.3]),
            },
            lower_bounds: None,
            upper_bounds: None,
            rrf_rank_constant: None,
        })
    );
    assert_eq!(tel.processor_results.len(), 1);
    assert_eq!(
        tel.processor_results[0].stage,
        PipelineStage::PhaseResultsProcessors
    );
    assert_eq!(tel.processor_results[0].tag.as_deref(), Some("norm1"));
    assert_eq!(tel.processor_results[0].status, "success");

    let rrf_def = SearchPipelineDefinition::parse(
        "rrf-pipe",
        br#"{
            "phase_results_processors": [
                {
                    "score-ranker-processor": {
                        "combination": {
                            "technique": "rrf",
                            "rank_constant": 60,
                            "parameters": {
                                "weights": [0.6, 0.4]
                            }
                        }
                    }
                }
            ]
        }"#,
    )
    .expect("parse rrf");
    let mut req2 = SearchRequest::new("items", q);
    rrf_def
        .execute_phase_results_processors(&mut req2, None)
        .expect("exec rrf");
    match req2.hybrid_fusion {
        Some(HybridFusionConfig::Rrf(p)) => {
            assert_eq!(p.rank_constant, 60);
            assert_eq!(p.window_size, None);
            assert_eq!(p.weights, Some(vec![0.6, 0.4]));
        }
        other => panic!("expected RRF config, got {other:?}"),
    }
}

#[test]
fn rejects_invalid_pipeline_configs() {
    // Empty id
    assert!(SearchPipelineDefinition::parse("", b"{}").is_err());
    // Unknown processor
    assert!(
        SearchPipelineDefinition::parse(
            "bad-req",
            br#"{"request_processors":[{"bogus_proc":{}}]}"#
        )
        .is_err()
    );
    // Invalid normalization technique
    assert!(
        SearchPipelineDefinition::parse(
            "bad-norm",
            br#"{"phase_results_processors":[{"normalization-processor":{"normalization":{"technique":"softmax"}}}]}"#
        )
        .is_err()
    );
    // Invalid score-ranker combination technique
    assert!(
        SearchPipelineDefinition::parse(
            "bad-rrf",
            br#"{"phase_results_processors":[{"score-ranker-processor":{"combination":{"technique":"borda"}}}]}"#
        )
        .is_err()
    );
    // Zero rank_constant
    assert!(
        SearchPipelineDefinition::parse(
            "bad-k",
            br#"{"phase_results_processors":[{"score-ranker-processor":{"combination":{"technique":"rrf","rank_constant":0}}}]}"#
        )
        .is_err()
    );
    // rank_constant inside parameters is rejected by OpenSearch 3.10.1
    assert!(
        SearchPipelineDefinition::parse(
            "bad-k-nested",
            br#"{"phase_results_processors":[{"score-ranker-processor":{"combination":{"technique":"rrf","parameters":{"rank_constant":10}}}}]}"#
        )
        .is_err()
    );
    // Negative weight
    assert!(
        SearchPipelineDefinition::parse(
            "bad-w",
            br#"{"phase_results_processors":[{"normalization-processor":{"combination":{"technique":"arithmetic_mean","parameters":{"weights":[-0.2,1.2]}}}}]}"#
        )
        .is_err()
    );
    // Missing field in rename_field
    assert!(
        SearchPipelineDefinition::parse(
            "bad-rename",
            br#"{"response_processors":[{"rename_field":{"field":"","target_field":"b"}}]}"#
        )
        .is_err()
    );
    // Unknown top-level field
    assert!(SearchPipelineDefinition::parse("bad-top", br#"{"bogus":1}"#).is_err());
}

#[test]
fn executes_request_processors_filter_sort_oversample() {
    let def = SearchPipelineDefinition::parse(
        "req-pipe",
        br#"{
            "request_processors": [
                {
                    "filter_query": {
                        "tag": "f1",
                        "filter": { "term": { "category": "books" } }
                    }
                },
                {
                    "sort": {
                        "sort": [{ "price": "asc" }]
                    }
                },
                {
                    "oversample": {
                        "factor": 2.5
                    }
                }
            ]
        }"#,
    )
    .expect("parse req-pipe");

    let q = parse_query_dsl(r#"{"match":{"title":"rust"}}"#).expect("query");
    let mut req = SearchRequest::new("books", q);
    req.size = 4;
    let mut tel = PipelineExecutionTelemetry::new(&def.id);
    def.execute_request_processors(&mut req, Some(&mut tel))
        .expect("exec");

    match &req.query {
        Query::Bool(b) => {
            assert_eq!(b.must.len(), 1);
            assert_eq!(b.filter.len(), 1);
        }
        other => panic!("expected Bool wrapper, got {other:?}"),
    }
    assert_eq!(req.sort.len(), 1);
    assert_eq!(req.sort[0].field, SortField::Field("price".to_owned()));
    assert_eq!(req.sort[0].order, SortOrder::Asc);
    assert_eq!(req.size, 10);
    assert_eq!(tel.processor_results.len(), 3);
}

#[test]
fn executes_response_processors_rename_collapse_truncate_and_ignore_failure() {
    let def = SearchPipelineDefinition::parse(
        "resp-pipe",
        br#"{
            "response_processors": [
                {
                    "rename_field": {
                        "tag": "rn",
                        "field": "title",
                        "target_field": "heading",
                        "ignore_missing": false,
                        "ignore_failure": true
                    }
                },
                {
                    "collapse": {
                        "tag": "col",
                        "field": "group"
                    }
                },
                {
                    "truncate_hits": {
                        "tag": "tr",
                        "size": 2
                    }
                }
            ]
        }"#,
    )
    .expect("parse resp-pipe");

    let mut resp = make_response(vec![
        make_hit("1", 2.0, r#"{"title":"a1","group":"A"}"#),
        make_hit("2", 5.0, r#"{"title":"a2","group":"A"}"#),
        make_hit("3", 4.0, r#"{"title":"b1","group":"B"}"#),
        make_hit("4", 1.0, r#"{"title":"c1","group":"C"}"#),
    ]);

    let mut tel = PipelineExecutionTelemetry::new(&def.id);
    def.execute_response_processors(&mut resp, Some(&mut tel))
        .expect("exec resp");

    // Collapsed group A keeps doc 2 (score 5.0), group B keeps doc 3 (4.0), group C doc 4 (1.0),
    // then truncated to size 2 -> [doc 2, doc 3].
    assert_eq!(resp.hits.len(), 2);
    assert_eq!(resp.hits[0].id, "2");
    assert_eq!(resp.hits[1].id, "3");
    let src0 = std::str::from_utf8(resp.hits[0].source.as_ref().expect("src")).expect("utf8");
    assert!(src0.contains("\"heading\":\"a2\""), "got {src0}");
    assert!(!src0.contains("\"title\""), "got {src0}");

    // When `title` is missing and `ignore_missing: false`, `ignore_failure: true` records it.
    let mut missing_resp = make_response(vec![make_hit("x", 1.0, r#"{"group":"Z"}"#)]);
    let mut tel2 = PipelineExecutionTelemetry::new(&def.id);
    def.execute_response_processors(&mut missing_resp, Some(&mut tel2))
        .expect("ignore_failure swallows error");
    assert_eq!(tel2.processor_results[0].status, "ignored_failure");
    assert!(tel2.processor_results[0].error.is_some());
}

struct RecordingRerankProvider {
    seen: std::sync::Mutex<Vec<(String, String, Vec<String>)>>,
    scores: Vec<f32>,
}

impl quorix_search::NeuralInferenceProvider for RecordingRerankProvider {
    fn embed_dense(
        &self,
        _model_id: &str,
        _texts: &[String],
    ) -> quorix_common::QuorixResult<Vec<Vec<f32>>> {
        unimplemented!()
    }
    fn embed_text_image(
        &self,
        _model_id: &str,
        _text: Option<&str>,
        _image_b64: Option<&str>,
    ) -> quorix_common::QuorixResult<Vec<f32>> {
        unimplemented!()
    }
    fn encode_sparse(
        &self,
        _model_id: &str,
        _texts: &[String],
    ) -> quorix_common::QuorixResult<Vec<std::collections::HashMap<String, f32>>> {
        unimplemented!()
    }
    fn rerank(
        &self,
        model_id: &str,
        query: &str,
        documents: &[String],
    ) -> quorix_common::QuorixResult<Vec<f32>> {
        self.seen
            .lock()
            .unwrap()
            .push((model_id.to_owned(), query.to_owned(), documents.to_vec()));
        Ok(self.scores.clone())
    }
    fn generate_rag(
        &self,
        _model_id: &str,
        _prompt: &str,
        _context_docs: &[String],
    ) -> quorix_common::QuorixResult<String> {
        unimplemented!()
    }
}

#[test]
fn rerank_pipeline_creation_errors_match_opensearch() {
    let cases: &[(&str, u16, &str, &str)] = &[
        (
            r#"{"response_processors":[{"rerank":{"context":{"document_fields":["t"]}}}]}"#,
            400,
            "illegal_argument_exception",
            "No rerank type found. Possible rerank types are: [ml_opensearch, by_field]",
        ),
        (
            r#"{"response_processors":[{"rerank":{"ml_opensearch":{"model_id":"m"},"by_field":{"target_field":"r"},"context":{"document_fields":["t"]}}}]}"#,
            400,
            "illegal_argument_exception",
            "Multiple rerank types found: [by_field, ml_opensearch]. Only one is permitted.",
        ),
        (
            r#"{"response_processors":[{"rerank":{"ml_opensearch":{"model_id":"m"}}}]}"#,
            400,
            "parsing_exception",
            "[context] required property is missing",
        ),
        (
            r#"{"response_processors":[{"rerank":{"ml_opensearch":{"model_id":"m"},"context":{"foo":["t"]}}}]}"#,
            400,
            "illegal_argument_exception",
            "unrecognized context field: foo",
        ),
        (
            r#"{"response_processors":[{"rerank":{"ml_opensearch":{"model_id":"m"},"context":{"document_fields":"t"}}}]}"#,
            400,
            "illegal_argument_exception",
            "document_fields must be a list of field names",
        ),
        (
            r#"{"response_processors":[{"rerank":{"ml_opensearch":{"model_id":"m"},"context":{"document_fields":[]}}}]}"#,
            400,
            "illegal_argument_exception",
            "document_fields must be nonempty",
        ),
        (
            r#"{"response_processors":[{"rerank":{"ml_opensearch":{"model_id":"m"},"context":{"document_fields":[123]}}}]}"#,
            500,
            "class_cast_exception",
            "java.lang.Integer",
        ),
        (
            r#"{"response_processors":[{"rerank":{"ml_opensearch":{},"context":{"document_fields":["t"]}}}]}"#,
            400,
            "parsing_exception",
            "[model_id] required property is missing",
        ),
        (
            r#"{"response_processors":[{"rerank":{"by_field":{}}}]}"#,
            400,
            "parsing_exception",
            "[target_field] required property is missing",
        ),
        (
            r#"{"response_processors":[{"rerank":{"by_field":{"target_field":"r"},"context":{"bad":1}}}]}"#,
            400,
            "parsing_exception",
            "processor [rerank] doesn't support one or more provided configuration parameters: [context]",
        ),
        (
            r#"{"response_processors":[{"rerank":{"model_id":"m","context":{"document_fields":["t"]}}}]}"#,
            400,
            "illegal_argument_exception",
            "No rerank type found. Possible rerank types are: [ml_opensearch, by_field]",
        ),
    ];
    for (json, exp_status, exp_type, exp_substr) in cases {
        let err = SearchPipelineDefinition::parse("p", json.as_bytes()).expect_err(json);
        assert_eq!(err.status_code(), *exp_status, "case {json}: {err}");
        assert_eq!(err.error_type(), *exp_type, "case {json}: {err}");
        assert!(
            err.to_string().contains(exp_substr),
            "case {json}: expected {exp_substr:?} in {err}"
        );
    }

    // 51 document fields rejected; empty context accepted at creation time.
    let too_many = (0..51)
        .map(|i| format!("\"f{i}\""))
        .collect::<Vec<_>>()
        .join(",");
    let body = format!(
        r#"{{"response_processors":[{{"rerank":{{"ml_opensearch":{{"model_id":"m"}},"context":{{"document_fields":[{too_many}]}}}}}}]}}"#
    );
    let err = SearchPipelineDefinition::parse("p", body.as_bytes()).expect_err("51 fields");
    assert_eq!(err.status_code(), 400);
    assert!(
        err.to_string()
            .contains("plugins.neural_search.reranker_max_document_fields")
    );

    SearchPipelineDefinition::parse(
        "empty-ctx",
        br#"{"response_processors":[{"rerank":{"ml_opensearch":{"model_id":"m"},"context":{}}}]}"#,
    )
    .expect("empty context allowed at creation time");
}

#[test]
fn rerank_ml_query_context_and_doc_formatting_match_opensearch() {
    let pipe = SearchPipelineDefinition::parse(
        "ml-rr",
        br#"{"response_processors":[{"rerank":{"ml_opensearch":{"model_id":"m1"},"context":{"document_fields":["title","body","tags","nums","obj"]}}}]}"#,
    )
    .expect("parse");

    let provider = RecordingRerankProvider {
        seen: std::sync::Mutex::new(Vec::new()),
        scores: vec![0.1, 0.7],
    };

    let base_req = || {
        SearchRequest::new(
            "idx",
            Query::MatchAll(quorix_query::MatchAllQuery::default()),
        )
    };
    let hits = || {
        make_response(vec![
            make_hit(
                "1",
                1.0,
                r#"{"title":"alpha","body":"one","tags":["a","b"],"nums":[1,2],"obj":{"k":"v"}}"#,
            ),
            make_hit("2", 0.5, r#"{"title":"beta"}"#),
        ])
    };

    // No ext -> 500 null_pointer_exception (no fallback to query text).
    let mut r = hits();
    let err = pipe
        .execute_response_processors_with_neural(&mut r, Some(&base_req()), Some(&provider), None)
        .expect_err("missing ext");
    assert_eq!(err.status_code(), 500);
    assert_eq!(err.error_type(), "null_pointer_exception");

    // ext errors: missing query_context, not map, neither, both, bad/too-long/too-deep/ext path.
    let long_path = "a".repeat(1001);
    let deep_path = (0..21).map(|_| "a").collect::<Vec<_>>().join(".");
    let err_cases = vec![
        (
            r#"{}"#,
            r#"{"query":{"match_all":{}}}"#,
            400,
            "must specify query_context",
        ),
        (
            r#"{"query_context":"hi"}"#,
            r#"{"query":{"match_all":{}}}"#,
            400,
            "query_context must be a map",
        ),
        (
            r#"{"query_context":{}}"#,
            r#"{"query":{"match_all":{}}}"#,
            400,
            "Must specify either \"query_text\" or \"query_text_path\"",
        ),
        (
            r#"{"query_context":{"query_text":"a","query_text_path":"query.match.title.query"}}"#,
            r#"{"query":{"match":{"title":"alpha"}}}"#,
            400,
            "Cannot specify both \"query_text\" and \"query_text_path\"",
        ),
        (
            r#"{"query_context":{"query_text_path":"query.missing"}}"#,
            r#"{"query":{"match_all":{}}}"#,
            400,
            "query_text_path must point to a string field",
        ),
        (
            r#"{"query_context":{"query_text_path":"query.match.title.boost"}}"#,
            r#"{"query":{"match":{"title":{"query":"alpha","boost":2.0}}}}"#,
            400,
            "query_text_path must point to a string field",
        ),
        (
            r#"{"query_context":{"query_text_path":""}}"#,
            r#"{"query":{"match_all":{}}}"#,
            400,
            "query_text_path must point to a string field",
        ),
        (
            r#"{"query_context":{"query_text_path":"ext.rerank.query_context.query_text_path"}}"#,
            r#"{"query":{"match_all":{}},"ext":{"rerank":{"query_context":{"query_text_path":"ext.rerank.query_context.query_text_path"}}}}"#,
            400,
            "query_text_path must point to a string field",
        ),
    ];
    for (ext, src, status, substr) in err_cases {
        let mut req = base_req();
        req.pipeline_source.rerank_ext_json = Some(ext.to_owned());
        req.pipeline_source.search_source_json = Some(src.to_owned());
        let mut resp = hits();
        let err = pipe
            .execute_response_processors_with_neural(&mut resp, Some(&req), Some(&provider), None)
            .expect_err(ext);
        assert_eq!(err.status_code(), status, "{ext}: {err}");
        assert!(err.to_string().contains(substr), "{ext}: {err}");
    }
    for (bad_path, substr) in [
        (long_path, "maximum path length of 1000 characters"),
        (deep_path, "maximum path length of 20 nested fields"),
    ] {
        let mut req = base_req();
        req.pipeline_source.rerank_ext_json = Some(format!(
            r#"{{"query_context":{{"query_text_path":"{bad_path}"}}}}"#
        ));
        req.pipeline_source.search_source_json = Some(r#"{"query":{"match_all":{}}}"#.to_owned());
        let mut resp = hits();
        let err = pipe
            .execute_response_processors_with_neural(&mut resp, Some(&req), Some(&provider), None)
            .expect_err("bad path");
        assert_eq!(err.status_code(), 400);
        assert!(err.to_string().contains(substr), "{err}");
    }

    // Valid query_text: concatenates fields without separator, double-wraps string lists,
    // joins numeric lists with space, formats objects as {k=v}.
    let mut req = base_req();
    req.pipeline_source.rerank_ext_json =
        Some(r#"{"query_context":{"query_text":"my query"}}"#.to_owned());
    let mut resp = hits();
    pipe.execute_response_processors_with_neural(&mut resp, Some(&req), Some(&provider), None)
        .expect("valid rerank");
    assert_eq!(resp.hits[0].id, "2");
    assert_eq!(resp.max_score, Some(0.7));
    {
        let seen = provider.seen.lock().unwrap();
        assert_eq!(seen.len(), 1);
        assert_eq!(seen[0].1, "my query");
        assert_eq!(seen[0].2, vec!["alphaone[a, b]1 2{k=v}", "beta"]);
    }

    // Valid query_text_path on shorthand match clause & bool.must.0.
    provider.seen.lock().unwrap().clear();
    let mut req = base_req();
    req.pipeline_source.rerank_ext_json = Some(
        r#"{"query_context":{"query_text_path":"query.bool.must.0.match.title.query"}}"#.to_owned(),
    );
    req.pipeline_source.search_source_json =
        Some(r#"{"query":{"bool":{"must":[{"match":{"title":"from path"}}]}}}"#.to_owned());
    let mut resp = hits();
    pipe.execute_response_processors_with_neural(&mut resp, Some(&req), Some(&provider), None)
        .expect("valid query_text_path");
    assert_eq!(provider.seen.lock().unwrap()[0].1, "from path");

    // Zero hits with valid ext skips provider call.
    provider.seen.lock().unwrap().clear();
    let mut empty = make_response(vec![]);
    empty.total_hits.value = 0;
    empty.max_score = None;
    pipe.execute_response_processors_with_neural(&mut empty, Some(&req), Some(&provider), None)
        .expect("zero hits ok");
    assert!(provider.seen.lock().unwrap().is_empty());

    // Zero hits with missing ext still fails with NPE.
    let mut empty_no_ext = make_response(vec![]);
    empty_no_ext.total_hits.value = 0;
    let err = pipe
        .execute_response_processors_with_neural(
            &mut empty_no_ext,
            Some(&base_req()),
            Some(&provider),
            None,
        )
        .expect_err("zero hits missing ext");
    assert_eq!(err.status_code(), 500);
    assert_eq!(err.error_type(), "null_pointer_exception");

    // size: 0 with total_hits > 0 fails with "No text documents were provided".
    let mut size0 = make_response(vec![]);
    size0.total_hits.value = 3;
    let err = pipe
        .execute_response_processors_with_neural(&mut size0, Some(&req), Some(&provider), None)
        .expect_err("size 0 with hits");
    assert_eq!(err.status_code(), 400);
    assert!(err.to_string().contains("No text documents were provided"));

    // Empty context: {} fails at search time with 500 illegal_state_exception.
    let empty_ctx_pipe = SearchPipelineDefinition::parse(
        "empty-ctx",
        br#"{"response_processors":[{"rerank":{"ml_opensearch":{"model_id":"m1"},"context":{}}}]}"#,
    )
    .expect("parse");
    let mut resp = hits();
    let err = empty_ctx_pipe
        .execute_response_processors_with_neural(&mut resp, Some(&req), Some(&provider), None)
        .expect_err("missing document_fields at search time");
    assert_eq!(err.status_code(), 500);
    assert_eq!(err.error_type(), "illegal_state_exception");
    assert!(err.to_string().contains("context.document_fields"));
}

#[test]
fn rerank_by_field_reorders_mutates_and_validates() {
    let pipe = SearchPipelineDefinition::parse(
        "bf",
        br#"{"response_processors":[{"rerank":{"by_field":{"target_field":"nested.s","remove_target_field":true,"keep_previous_score":true,"previous_score_field":"old_s"}}}]}"#,
    )
    .expect("parse");

    let mut resp = make_response(vec![
        make_hit("1", 1.0, r#"{"title":"a","nested":{"s":2.5}}"#),
        make_hit("2", 2.0, r#"{"title":"b","nested":{"s":9}}"#),
        make_hit(
            "3",
            1.5,
            r#"{"title":"c","nested":{"s":"4.5","keep":true}}"#,
        ),
    ]);
    pipe.execute_response_processors(&mut resp, None)
        .expect("by_field ok");
    let ids: Vec<&str> = resp.hits.iter().map(|h| h.id.as_str()).collect();
    assert_eq!(ids, vec!["2", "3", "1"]);
    assert_eq!(resp.max_score, Some(9.0));
    let src0 = std::str::from_utf8(resp.hits[0].source.as_ref().unwrap()).unwrap();
    assert!(src0.contains("\"old_s\":2.0"), "{src0}");
    assert!(!src0.contains("\"nested\""), "empty parent removed: {src0}");
    let src1 = std::str::from_utf8(resp.hits[1].source.as_ref().unwrap()).unwrap();
    assert!(
        src1.contains("\"keep\":true") && !src1.contains("\"s\":"),
        "{src1}"
    );

    // Validation errors: no _source, missing field, non-numeric field.
    let mut no_src = make_response(vec![SearchHitDocument {
        index: "idx".to_owned(),
        id: "1".to_owned(),
        score: Some(1.0),
        segment_index: 0,
        doc_id: 0,
        source: None,
        full_source: None,
        sort: Vec::new(),
        fields: std::collections::BTreeMap::new(),
        explanation: None,
    }]);
    let err = pipe
        .execute_response_processors(&mut no_src, None)
        .expect_err("no source");
    assert_eq!(err.status_code(), 400);
    assert!(
        err.to_string()
            .contains("There is no source field to be able to perform rerank on hit [1]")
    );

    let mut missing = make_response(vec![make_hit("3", 1.0, r#"{"title":"x"}"#)]);
    let err = pipe
        .execute_response_processors(&mut missing, None)
        .expect_err("missing field");
    assert_eq!(err.status_code(), 400);
    assert!(
        err.to_string()
            .contains("The field to rerank by is not found at hit [3]")
    );

    let mut non_num = make_response(vec![make_hit("1", 1.0, r#"{"nested":{"s":"nope"}}"#)]);
    let err = pipe
        .execute_response_processors(&mut non_num, None)
        .expect_err("non-numeric");
    assert_eq!(err.status_code(), 400);
    assert!(err.to_string().contains(
        "The field mapping to rerank by [nope] is not Numerical, instead of type [String]"
    ));
}

#[test]
fn search_pipeline_canonicalize_for_107_and_requires_108_reason() {
    use sonic_rs::JsonValueTrait;
    let mut norm = SearchPipelineDefinition::parse(
        "n",
        br#"{"phase_results_processors":[{"normalization-processor":{"normalization":{"parameters":{"lower_bounds":[{"mode":"clip","min_score":"0.25"},{"mode":"ignore","min_score":null}]}},"combination":{}}}]}"#,
    )
    .expect("parse");
    assert_eq!(norm.requires_108_reason(), None);
    norm.canonicalize_for_107();
    let v: sonic_rs::Value = sonic_rs::from_str(&norm.definition_json).expect("json");
    let np = &v["phase_results_processors"][0]["normalization-processor"];
    assert_eq!(np["normalization"]["technique"].as_str(), Some("min_max"));
    assert_eq!(
        np["combination"]["technique"].as_str(),
        Some("arithmetic_mean")
    );
    assert_eq!(
        np["normalization"]["parameters"]["lower_bounds"][0]["min_score"].as_f64(),
        Some(0.25)
    );
    assert_eq!(
        np["normalization"]["parameters"]["lower_bounds"][1]["min_score"].as_f64(),
        Some(0.0)
    );

    let mut sr = SearchPipelineDefinition::parse(
        "s",
        br#"{"phase_results_processors":[{"score-ranker-processor":{"combination":{"rank_constant":"45"}}}]}"#,
    )
    .expect("parse");
    assert_eq!(sr.requires_108_reason(), None);
    sr.canonicalize_for_107();
    let sv: sonic_rs::Value = sonic_rs::from_str(&sr.definition_json).expect("json");
    let comb = &sv["phase_results_processors"][0]["score-ranker-processor"]["combination"];
    assert_eq!(comb["technique"].as_str(), Some("rrf"));
    assert_eq!(comb["rank_constant"].as_u64(), Some(45));

    for (id, body, want_some) in [
        (
            "bf",
            br#"{"response_processors":[{"rerank":{"by_field":{"target_field":"n","keep_previous_score":true}}}]}"#.as_slice(),
            true,
        ),
        (
            "empty-ml",
            br#"{"response_processors":[{"rerank":{"ml_opensearch":{"model_id":" "},"context":{"document_fields":["t"]}}}]}"#.as_slice(),
            true,
        ),
        (
            "rrf-norm",
            br#"{"phase_results_processors":[{"normalization-processor":{"normalization":{"technique":"rrf"},"combination":{"technique":"arithmetic_mean"}}}]}"#.as_slice(),
            true,
        ),
        (
            "z-bad",
            br#"{"phase_results_processors":[{"normalization-processor":{"normalization":{"technique":"z_score","parameters":{"lower_bounds":[{"min_score":"bad"}]}}}}]}"#.as_slice(),
            true,
        ),
        (
            "ok-ml",
            br#"{"response_processors":[{"rerank":{"ml_opensearch":{"model_id":"m1"},"context":{}}}]}"#.as_slice(),
            false,
        ),
        (
            "ok-z",
            br#"{"phase_results_processors":[{"normalization-processor":{"normalization":{"technique":"z_score"},"combination":{"technique":"arithmetic_mean"}}}]}"#.as_slice(),
            false,
        ),
    ] {
        let pipe = SearchPipelineDefinition::parse(id, body).expect(id);
        assert_eq!(pipe.requires_108_reason().is_some(), want_some, "{id}");
    }
}
