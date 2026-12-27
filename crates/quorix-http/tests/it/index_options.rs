//! End-to-end checks for text `index_options` (`docs`, `freqs`, `positions`, `offsets`),
//! highlighting without stored offsets, `fvh` term-vector checks, `match_phrase`, and
//! `_termvectors`.

#![deny(unsafe_code)]
#![cfg(not(miri))]

use hyper::StatusCode;
use serde_json::json;

use crate::typed_leaf_queries::{Node, node};

const MAPPING: &str = r#"{
  "settings":{"number_of_shards":1,"number_of_replicas":0},
  "mappings":{"properties":{
    "d":{"type":"text","index_options":"docs"},
    "f":{"type":"text","index_options":"freqs"},
    "p":{"type":"text"},
    "o":{"type":"text","index_options":"offsets"},
    "dtv":{"type":"text","index_options":"docs","term_vector":"with_positions_offsets"},
    "p_extra":{"type":"text","analyzer":"standard"},
    "d_stop":{"type":"text","analyzer":"stop"}}}}"#;

async fn seeded() -> Node {
    let node = node().await;
    let (status, body) = node.call("PUT", "/idxopt", MAPPING).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let doc = json!({
        "d": "the quick brown fox jumps over the lazy dog",
        "f": "the quick brown fox jumps over the lazy dog",
        "p": "the quick brown fox jumps over the lazy dog",
        "o": "the quick brown fox jumps over the lazy dog",
        "dtv": "the quick brown fox jumps over the lazy dog",
        "p_extra": "the quick brown fox",
        "d_stop": "the quick brown fox"
    })
    .to_string();
    let (status, body) = node.call("PUT", "/idxopt/_doc/1", &doc).await;
    assert_eq!(status, StatusCode::CREATED, "{body}");
    let (status, body) = node.call("POST", "/idxopt/_refresh", "").await;
    assert_eq!(status, StatusCode::OK, "{body}");
    node
}

#[tokio::test]
async fn positions_default_and_offsets_match_for_highlight_phrase_and_termvectors() {
    let node = seeded().await;

    // Unified and plain highlighting return identical output with and without stored offsets.
    for hl_type in ["unified", "plain"] {
        let req = json!({
            "query": {
                "bool": {
                    "should": [
                        {"match_phrase": {"p": "quick brown"}},
                        {"match_phrase": {"o": "quick brown"}}
                    ]
                }
            },
            "highlight": {
                "type": hl_type,
                "fields": {
                    "p": {"number_of_fragments": 0},
                    "o": {"number_of_fragments": 0}
                }
            }
        })
        .to_string();
        let (status, body) = node.call("POST", "/idxopt/_search", &req).await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let hl = &body["hits"]["hits"][0]["highlight"];
        assert_eq!(hl["p"], hl["o"], "{hl_type}: {body}");
        assert_eq!(
            hl["p"],
            json!(["the <em>quick</em> <em>brown</em> fox jumps over the lazy dog"]),
            "{hl_type}: {body}"
        );
    }

    // `max_analyzer_offset` applies on positions-only fields and is ignored on offsets fields.
    let limit_req = json!({
        "query": {"match_all": {}},
        "highlight": {
            "require_field_match": false,
            "fields": {
                "p": {"type": "unified", "max_analyzer_offset": 8},
                "o": {"type": "unified", "max_analyzer_offset": 8}
            },
            "highlight_query": {
                "bool": {
                    "should": [
                        {"match": {"p": "lazy"}},
                        {"match": {"o": "lazy"}}
                    ]
                }
            }
        }
    })
    .to_string();
    let (status, body) = node.call("POST", "/idxopt/_search", &limit_req).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let hl = &body["hits"]["hits"][0]["highlight"];
    assert!(
        hl.get("p").is_none(),
        "expected p beyond limit omitted: {body}"
    );
    assert!(
        hl.get("o").is_some(),
        "expected o with stored offsets highlighted: {body}"
    );

    // FVH rejects positions-only field without term_vector offsets, and accepts `docs` with
    // `term_vector: with_positions_offsets`.
    let fvh_bad = json!({
        "query": {"match": {"p": "quick"}},
        "highlight": {"type": "fvh", "fields": {"p": {}}}
    })
    .to_string();
    let (status, body) = node.call("POST", "/idxopt/_search", &fvh_bad).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");

    let fvh_ok = json!({
        "query": {"match": {"dtv": "quick"}},
        "highlight": {"type": "fvh", "fields": {"dtv": {}}}
    })
    .to_string();
    let (status, body) = node.call("POST", "/idxopt/_search", &fvh_ok).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(
        body["hits"]["hits"][0]["highlight"]["dtv"],
        json!(["the <em>quick</em> brown fox jumps over the lazy dog"])
    );

    // `matched_fields` sharing or differing in analyzer highlights all matching terms.
    let matched_req = json!({
        "query": {"multi_match": {"query": "the quick", "fields": ["d_stop", "p_extra"]}},
        "highlight": {
            "fields": {
                "d_stop": {"type": "unified", "matched_fields": ["p_extra"]}
            }
        }
    })
    .to_string();
    let (status, body) = node.call("POST", "/idxopt/_search", &matched_req).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(
        body["hits"]["hits"][0]["highlight"]["d_stop"],
        json!(["<em>the</em> <em>quick</em> brown fox"])
    );

    // `_termvectors` still reports positions and offsets for a positions-only field.
    let (status, body) = node
        .call("POST", "/idxopt/_termvectors/1", r#"{"fields":["p"]}"#)
        .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(
        body["term_vectors"]["p"]["terms"]["quick"],
        json!({"term_freq": 1, "tokens": [{"position": 1, "start_offset": 4, "end_offset": 9}]})
    );

    node.shutdown().await;
}
