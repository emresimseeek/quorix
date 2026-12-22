//! Unit and rewrite tests for OpenSearch 3.10.1 `neural` query DSL, validation,
//! `DeterministicMockEmbeddingProvider`, and recursive `neural` -> `knn` rewriting.

#![deny(unsafe_code)]

use quorix_query::{
    DEFAULT_NEURAL_K, DeterministicMockEmbeddingProvider, EmbeddingProvider, Query,
    parse_query_dsl, rewrite_neural_queries,
};

#[test]
fn parse_neural_text_full_fields() {
    let q = parse_query_dsl(
        r#"{
            "neural": {
                "embedding": {
                    "query_text": "hello rust search",
                    "model_id": "model-v1",
                    "k": 5,
                    "filter": { "term": { "category": "docs" } },
                    "method_parameters": {
                        "ef_search": 64,
                        "nprobes": 8,
                        "expand_nested_docs": true
                    },
                    "boost": 1.5,
                    "_name": "my_neural"
                }
            }
        }"#,
    )
    .expect("valid neural query");

    let Query::Neural(n) = q else {
        panic!("expected Query::Neural");
    };
    assert_eq!(n.field, "embedding");
    assert_eq!(n.query_text.as_deref(), Some("hello rust search"));
    assert_eq!(n.query_image, None);
    assert_eq!(n.model_id.as_deref(), Some("model-v1"));
    assert_eq!(n.k, Some(5));
    assert_eq!(n.min_score, None);
    assert_eq!(n.max_distance, None);
    assert!(matches!(n.filter.as_deref(), Some(Query::Term(_))));
    let mp = n.method_parameters.expect("method_parameters");
    assert_eq!(mp.ef_search, Some(64));
    assert_eq!(mp.nprobes, Some(8));
    assert_eq!(mp.expand_nested_docs, Some(true));
    assert!((n.boost - 1.5).abs() < 1e-6);
    assert_eq!(n.name.as_deref(), Some("my_neural"));
}

#[test]
fn parse_neural_image_min_score_and_max_distance() {
    let img = parse_query_dsl(
        r#"{
            "neural": {
                "image_vec": {
                    "query_image": "aGVsbG8=",
                    "min_score": 0.75
                }
            }
        }"#,
    )
    .expect("image neural query with min_score");
    let Query::Neural(n) = img else {
        panic!("expected Query::Neural");
    };
    assert_eq!(n.query_text, None);
    assert_eq!(n.query_image.as_deref(), Some("aGVsbG8="));
    assert_eq!(n.k, None);
    assert_eq!(n.min_score, Some(0.75));

    let rad = parse_query_dsl(
        r#"{
            "neural": {
                "image_vec": {
                    "query_text": "cat",
                    "query_image": "aGVsbG8=",
                    "max_distance": 1.25
                }
            }
        }"#,
    )
    .expect("multimodal neural query with max_distance");
    let Query::Neural(r) = rad else {
        panic!("expected Query::Neural");
    };
    assert_eq!(r.max_distance, Some(1.25));
}

#[test]
fn parse_neural_validation_errors() {
    // Missing both query_text and query_image
    assert!(parse_query_dsl(r#"{"neural":{"vec":{"k":5}}}"#).is_err());

    // Multiple of k / min_score / max_distance
    assert!(
        parse_query_dsl(r#"{"neural":{"vec":{"query_text":"a","k":5,"min_score":0.5}}}"#).is_err()
    );
    assert!(
        parse_query_dsl(r#"{"neural":{"vec":{"query_text":"a","k":5,"max_distance":1.0}}}"#)
            .is_err()
    );
    assert!(
        parse_query_dsl(
            r#"{"neural":{"vec":{"query_text":"a","min_score":0.5,"max_distance":1.0}}}"#
        )
        .is_err()
    );

    // k == 0
    assert!(parse_query_dsl(r#"{"neural":{"vec":{"query_text":"a","k":0}}}"#).is_err());

    // Unknown parameter
    assert!(parse_query_dsl(r#"{"neural":{"vec":{"query_text":"a","bogus":1}}}"#).is_err());

    // Multiple target fields
    assert!(
        parse_query_dsl(r#"{"neural":{"v1":{"query_text":"a"},"v2":{"query_text":"b"}}}"#).is_err()
    );
}

#[test]
fn mock_provider_determinism_and_lookup() {
    let provider = DeterministicMockEmbeddingProvider::new(4)
        .with_text_embedding(Some("m1"), "exact", vec![1.0, 0.0, 0.0, 0.0])
        .with_image_embedding(None, "img1", vec![0.0, 1.0, 0.0, 0.0]);

    assert_eq!(
        provider.embed_text(Some("m1"), "exact").expect("lookup"),
        vec![1.0, 0.0, 0.0, 0.0]
    );
    assert_eq!(
        provider.embed_image(None, "img1").expect("image lookup"),
        vec![0.0, 1.0, 0.0, 0.0]
    );

    let a = provider.embed_text(Some("m1"), "fallback").expect("a");
    let b = provider.embed_text(Some("m1"), "fallback").expect("b");
    let c = provider.embed_text(Some("m2"), "fallback").expect("c");
    assert_eq!(a, b);
    assert_ne!(a, c);
    let norm: f32 = a.iter().map(|v| v * v).sum::<f32>().sqrt();
    assert!((norm - 1.0).abs() < 1e-5);
}

#[test]
fn rewrite_standalone_and_default_k() {
    let provider = DeterministicMockEmbeddingProvider::new(3).with_text_embedding(
        Some("m1"),
        "alpha",
        vec![0.0, 1.0, 0.0],
    );
    let parsed = parse_query_dsl(
        r#"{
            "neural": {
                "vec": {
                    "query_text": "alpha",
                    "model_id": "m1",
                    "method_parameters": { "ef_search": 40 },
                    "boost": 2.0
                }
            }
        }"#,
    )
    .expect("parse");

    let (rewritten, stats) = rewrite_neural_queries(&parsed, &provider).expect("rewrite");
    assert_eq!(stats.neural_queries_rewritten, 1);
    assert_eq!(stats.text_embeddings, 1);
    assert_eq!(stats.image_embeddings, 0);
    assert_eq!(stats.multimodal_embeddings, 0);

    let Query::Knn(knn) = rewritten else {
        panic!("expected Query::Knn");
    };
    assert_eq!(knn.field, "vec");
    assert_eq!(knn.vector, vec![0.0, 1.0, 0.0]);
    assert_eq!(knn.k, Some(DEFAULT_NEURAL_K));
    assert_eq!(knn.ef_search, Some(40));
    assert!((knn.boost - 2.0).abs() < 1e-6);
}

#[test]
fn rewrite_recursive_bool_nested_hybrid_and_filters() {
    let provider = DeterministicMockEmbeddingProvider::new(3)
        .with_text_embedding(None, "outer", vec![1.0, 0.0, 0.0])
        .with_text_embedding(None, "inner", vec![0.0, 1.0, 0.0])
        .with_image_embedding(None, "img", vec![0.0, 0.0, 1.0]);

    // Filtered neural with a neural clause inside its filter
    let filtered = parse_query_dsl(
        r#"{
            "neural": {
                "vec": {
                    "query_text": "outer",
                    "k": 3,
                    "filter": {
                        "bool": {
                            "must": [
                                { "neural": { "vec": { "query_text": "inner", "k": 2 } } }
                            ]
                        }
                    }
                }
            }
        }"#,
    )
    .expect("parse filtered neural");
    let (rewritten, stats) = rewrite_neural_queries(&filtered, &provider).expect("rewrite");
    assert_eq!(stats.neural_queries_rewritten, 2);
    assert_eq!(stats.text_embeddings, 2);
    let Query::Knn(knn) = rewritten else {
        panic!("expected outer Query::Knn");
    };
    assert_eq!(knn.vector, vec![1.0, 0.0, 0.0]);
    let Query::Bool(fbool) = knn.filter.as_deref().expect("filter") else {
        panic!("expected filter bool");
    };
    assert!(matches!(fbool.must[0], Query::Knn(_)));

    // Nested + neural
    let nested = parse_query_dsl(
        r#"{
            "nested": {
                "path": "chunks",
                "query": { "neural": { "chunks.vec": { "query_text": "inner", "k": 4 } } }
            }
        }"#,
    )
    .expect("parse nested");
    let (rewritten_nested, stats_nested) = rewrite_neural_queries(&nested, &provider).expect("rw");
    assert_eq!(stats_nested.neural_queries_rewritten, 1);
    let Query::Nested(nq) = rewritten_nested else {
        panic!("expected nested");
    };
    assert!(matches!(*nq.query, Query::Knn(_)));

    // Hybrid (match + neural)
    let hybrid = parse_query_dsl(
        r#"{
            "hybrid": {
                "queries": [
                    { "match": { "title": "rust" } },
                    { "neural": { "vec": { "query_image": "img", "k": 2 } } }
                ]
            }
        }"#,
    )
    .expect("parse hybrid");
    let (rewritten_hybrid, stats_hybrid) = rewrite_neural_queries(&hybrid, &provider).expect("rw");
    assert_eq!(stats_hybrid.neural_queries_rewritten, 1);
    assert_eq!(stats_hybrid.image_embeddings, 1);
    let Query::Hybrid(hq) = rewritten_hybrid else {
        panic!("expected hybrid");
    };
    assert!(matches!(hq.queries[0], Query::Match(_)));
    let Query::Knn(hk) = &hq.queries[1] else {
        panic!("expected rewritten knn inside hybrid");
    };
    assert_eq!(hk.vector, vec![0.0, 0.0, 1.0]);
    assert_eq!(hk.k, Some(2));
}
