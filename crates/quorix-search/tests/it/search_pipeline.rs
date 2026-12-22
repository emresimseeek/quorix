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
            lower_bound: None,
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
                            "parameters": {
                                "rank_constant": 60,
                                "window_size": 25,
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
            assert_eq!(p.window_size, Some(25));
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
            br#"{"phase_results_processors":[{"score-ranker-processor":{"combination":{"technique":"rrf","parameters":{"rank_constant":0}}}}]}"#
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
