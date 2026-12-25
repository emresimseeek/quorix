//! Integration tests for OpenSearch 3.10 `hybrid` Query DSL parsing, validation,
//! CBO optimization, and highlighter term extraction.

#![deny(unsafe_code)]

use quorix_analysis::AnalyzerRegistry;
use quorix_common::QuorixError;
use quorix_query::{
    EmptyCostStats, Query, contains_hybrid, extract_query_terms, extract_spans_by_reanalysis,
    optimize_query, parse_query_dsl,
};

#[test]
fn parse_valid_hybrid_queries_1_to_5() {
    let q1 = parse_query_dsl(
        r#"{
            "hybrid": {
                "queries": [
                    { "match": { "title": "rust" } }
                ],
                "pagination_depth": 50,
                "filter": { "term": { "category": "tech" } },
                "boost": 1.0,
                "_name": "main_hybrid"
            }
        }"#,
    )
    .expect("parse 1-subquery hybrid");
    match &q1 {
        Query::Hybrid(h) => {
            assert_eq!(h.queries.len(), 1);
            assert_eq!(h.pagination_depth, Some(50));
            assert!(h.filter.is_some());
            assert_eq!(h.boost, 1.0);
            assert_eq!(h.name.as_deref(), Some("main_hybrid"));
            assert!(contains_hybrid(&q1));
        }
        other => panic!("expected Hybrid, got {other:?}"),
    }

    let q5 = parse_query_dsl(
        r#"{
            "hybrid": {
                "queries": [
                    { "term": { "a": "1" } },
                    { "term": { "a": "2" } },
                    { "term": { "a": "3" } },
                    { "term": { "a": "4" } },
                    { "term": { "a": "5" } }
                ]
            }
        }"#,
    )
    .expect("parse 5-subquery hybrid");
    assert!(matches!(q5, Query::Hybrid(h) if h.queries.len() == 5));
}

#[test]
fn reject_invalid_hybrid_queries() {
    // 0 sub-queries
    let err = parse_query_dsl(r#"{ "hybrid": { "queries": [] } }"#).unwrap_err();
    assert!(matches!(err, QuorixError::IllegalArgument { .. }));

    // 6 sub-queries (> 5 max)
    let err = parse_query_dsl(
        r#"{
            "hybrid": {
                "queries": [
                    { "match_all": {} },
                    { "match_all": {} },
                    { "match_all": {} },
                    { "match_all": {} },
                    { "match_all": {} },
                    { "match_all": {} }
                ]
            }
        }"#,
    )
    .unwrap_err();
    assert!(matches!(err, QuorixError::IllegalArgument { .. }));

    // Direct nested hybrid
    let err = parse_query_dsl(
        r#"{
            "hybrid": {
                "queries": [
                    { "hybrid": { "queries": [{ "match_all": {} }] } }
                ]
            }
        }"#,
    )
    .unwrap_err();
    assert!(matches!(err, QuorixError::IllegalArgument { .. }));

    // Indirect nested hybrid inside bool.must
    let err = parse_query_dsl(
        r#"{
            "hybrid": {
                "queries": [
                    { "bool": { "must": [{ "hybrid": { "queries": [{ "match_all": {} }] } }] } }
                ]
            }
        }"#,
    )
    .unwrap_err();
    assert!(matches!(err, QuorixError::IllegalArgument { .. }));

    // Nested hybrid inside filter
    let err = parse_query_dsl(
        r#"{
            "hybrid": {
                "queries": [{ "match_all": {} }],
                "filter": { "hybrid": { "queries": [{ "match_all": {} }] } }
            }
        }"#,
    )
    .unwrap_err();
    assert!(matches!(err, QuorixError::IllegalArgument { .. }));

    // pagination_depth: 0
    let err = parse_query_dsl(
        r#"{
            "hybrid": {
                "queries": [{ "match_all": {} }],
                "pagination_depth": 0
            }
        }"#,
    )
    .unwrap_err();
    assert!(matches!(err, QuorixError::IllegalArgument { .. }));

    // Non-default boost is rejected by OpenSearch 3.10.1 HybridQueryBuilder
    let err =
        parse_query_dsl(r#"{ "hybrid": { "queries": [{ "match_all": {} }], "boost": 2.0 } }"#)
            .unwrap_err();
    assert!(matches!(err, QuorixError::Parsing { .. }));
    assert!(
        err.to_string()
            .contains("[hybrid] query does not support [boost]")
    );

    // Unknown parameter
    assert!(
        parse_query_dsl(r#"{ "hybrid": { "queries": [{ "match_all": {} }], "bogus": true } }"#)
            .is_err()
    );
}

#[test]
fn hybrid_canonical_eq_and_boost_multiply() {
    let a = parse_query_dsl(
        r#"{ "hybrid": { "queries": [{ "term": { "tag": "x" } }], "boost": 1.0 } }"#,
    )
    .expect("a");
    let b = parse_query_dsl(
        r#"{ "hybrid": { "queries": [{ "term": { "tag": "x" } }], "boost": 1.0 } }"#,
    )
    .expect("b");
    assert!(a.canonical_eq(&b));

    let boosted = a.with_boost_multiplied(2.0);
    assert_eq!(boosted.boost(), 2.0);
}

#[test]
fn hybrid_cbo_and_highlight_term_extraction() {
    let q = parse_query_dsl(
        r#"{
            "hybrid": {
                "queries": [
                    { "match": { "body": "search engine" } },
                    { "term": { "body": "rust" } }
                ],
                "filter": { "terms": { "tag": [] } }
            }
        }"#,
    )
    .expect("parse");

    // Highlighter extracts terms from all scoring sub-queries.
    let analyzers = AnalyzerRegistry::with_builtins();
    let terms = extract_query_terms(&q, "body", true, &analyzers, "standard");
    let spans = extract_spans_by_reanalysis("rust search engine", &terms, &analyzers, "standard");
    assert_eq!(spans.len(), 3);

    // Empty `terms` filter optimizes to `match_none`, collapsing the hybrid query.
    let optimized = optimize_query(q, &EmptyCostStats);
    assert!(optimized.is_match_none());
}
