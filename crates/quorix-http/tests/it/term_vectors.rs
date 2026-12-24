//! `_termvectors` and `_mtermvectors` over a real server.
//!
//! Mapping, documents and expected answers follow OpenSearch 3.10.1.

#![deny(unsafe_code)]
#![cfg(not(miri))]

use hyper::StatusCode;
use serde_json::{Value, json};

use crate::typed_leaf_queries::{Node, node};

const MAPPING: &str = r#"{
  "settings":{"number_of_shards":1,"number_of_replicas":0},
  "mappings":{"properties":{
    "t":{"type":"text","fields":{"raw":{"type":"keyword"}}},
    "full":{"type":"text","term_vector":"with_positions_offsets"},
    "bare":{"type":"text","term_vector":"yes"},
    "k":{"type":"keyword"},
    "n":{"type":"integer"}}}}"#;

async fn seeded() -> Node {
    let node = node().await;
    let (status, answer) = node.call("PUT", "/tv", MAPPING).await;
    assert_eq!(status, StatusCode::OK, "{answer}");
    for (id, doc) in [
        (
            "1",
            r#"{"t":"The quick fox","full":["red red","blue"],"bare":"one two one","k":"Foo","n":5}"#,
        ),
        (
            "2",
            r#"{"t":["quick quick","dog"],"k":["Foo","Bar","Foo"]}"#,
        ),
        ("3", r#"{"t":"quick gone","k":"Foo"}"#),
    ] {
        let (status, answer) = node.call("PUT", &format!("/tv/_doc/{id}"), doc).await;
        assert_eq!(status, StatusCode::CREATED, "{answer}");
    }
    node.call("POST", "/tv/_refresh", "").await;
    node
}

fn fields(answer: &Value) -> Vec<&str> {
    let vectors = answer["term_vectors"].as_object().expect("term vectors");
    vectors.keys().map(String::as_str).collect()
}

#[tokio::test]
async fn the_mapping_decides_which_fields_and_parts_are_shown() {
    let node = seeded().await;

    // Without `fields` only those that store their term vectors, each with the stored parts.
    let (_, answer) = node.call("GET", "/tv/_termvectors/1", "").await;
    assert_eq!(fields(&answer), ["bare", "full"], "{answer}");
    let vectors = &answer["term_vectors"];
    assert_eq!(vectors["bare"]["terms"]["one"], json!({"term_freq": 2}));
    assert_eq!(
        vectors["full"]["terms"]["blue"],
        json!({"term_freq": 1, "tokens":
            [{"position": 102, "start_offset": 8, "end_offset": 12}]}),
        "{answer}"
    );

    // Fields that are asked for are analyzed again; numbers have no terms.
    let (_, answer) = node
        .call("POST", "/tv/_termvectors/1", r#"{"fields":["t*","k","n"]}"#)
        .await;
    assert_eq!(fields(&answer), ["k", "t", "t.raw"], "{answer}");
    assert_eq!(
        answer["term_vectors"]["t"]["terms"]["fox"],
        json!({"term_freq": 1, "tokens":
            [{"position": 2, "start_offset": 10, "end_offset": 13}]})
    );

    // The analyzer of the request replaces the one of the field.
    let (_, answer) = node
        .call(
            "POST",
            "/tv/_termvectors/1",
            r#"{"fields":["t"],"per_field_analyzer":{"t":"keyword"}}"#,
        )
        .await;
    assert_eq!(
        answer["term_vectors"]["t"]["terms"]["The quick fox"]["term_freq"], 1,
        "{answer}"
    );
    node.shutdown().await;
}

#[tokio::test]
async fn statistics_come_from_the_dictionary() {
    let node = seeded().await;
    let ask = r#"{"fields":["t","k"],"term_statistics":true}"#;
    let expect = |answer: &Value| {
        let vectors = &answer["term_vectors"];
        assert_eq!(
            vectors["t"]["field_statistics"],
            json!({"sum_doc_freq": 7, "doc_count": 3, "sum_ttf": 8}),
            "{answer}"
        );
        let quick = &vectors["t"]["terms"]["quick"];
        assert_eq!((&quick["doc_freq"], &quick["ttf"]), (&json!(3), &json!(4)));
        // A keyword field records no frequencies: a value counts once per document.
        assert_eq!(
            vectors["k"]["field_statistics"],
            json!({"sum_doc_freq": 4, "doc_count": 3, "sum_ttf": 4}),
            "{answer}"
        );
        let foo = &vectors["k"]["terms"]["Foo"];
        assert_eq!((&foo["doc_freq"], &foo["ttf"]), (&json!(3), &json!(3)));
    };
    let (_, answer) = node.call("POST", "/tv/_termvectors/1", ask).await;
    expect(&answer);

    // A deleted document counts until a merge, one that was not refreshed does not count yet.
    node.call("DELETE", "/tv/_doc/3", "").await;
    node.call("PUT", "/tv/_doc/4", r#"{"t":"quick new","k":"Foo"}"#)
        .await;
    let (_, answer) = node.call("POST", "/tv/_termvectors/1", ask).await;
    expect(&answer);
    let (_, answer) = node.call("GET", "/tv/_termvectors/4?fields=t", "").await;
    assert_eq!(answer["found"], true, "{answer}");
    let (_, answer) = node
        .call("GET", "/tv/_termvectors/4?fields=t&realtime=false", "")
        .await;
    assert_eq!(answer["found"], false, "{answer}");
    node.shutdown().await;
}

#[tokio::test]
async fn a_document_of_the_request_is_compared_with_the_index() {
    let node = seeded().await;
    let (status, answer) = node
        .call(
            "POST",
            "/tv/_termvectors",
            r#"{"doc":{"t":"quick zebra"},"term_statistics":true}"#,
        )
        .await;
    assert_eq!(status, StatusCode::OK, "{answer}");
    assert_eq!(answer["_version"], 0, "{answer}");
    let terms = &answer["term_vectors"]["t"]["terms"];
    assert_eq!(terms["quick"]["doc_freq"], 3, "{answer}");
    assert_eq!(terms["zebra"]["doc_freq"], 0, "{answer}");

    // Neither the fields nor the document may end up in the mapping.
    let (_, before) = node.call("GET", "/tv/_mapping", "").await;
    node.call("POST", "/tv/_termvectors", r#"{"doc":{"new":"field"}}"#)
        .await;
    let (_, after) = node.call("GET", "/tv/_mapping", "").await;
    assert_eq!(before, after);

    let (status, answer) = node
        .call("POST", "/tv/_termvectors", r#"{"fields":["t"]}"#)
        .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{answer}");
    node.shutdown().await;
}

#[tokio::test]
async fn a_failure_of_one_document_does_not_stop_the_others() {
    let node = seeded().await;
    let (status, answer) = node
        .call(
            "POST",
            "/_mtermvectors",
            r#"{"docs":[{"_index":"nope","_id":"1"},{"_index":"tv","_id":"1"},
                        {"_index":"tv","_id":"77"}]}"#,
        )
        .await;
    assert_eq!(status, StatusCode::OK, "{answer}");
    let docs = &answer["docs"];
    assert_eq!(docs[0]["error"]["type"], "index_not_found_exception");
    assert_eq!(docs[1]["found"], true, "{answer}");
    assert_eq!(docs[2]["found"], false, "{answer}");
    node.shutdown().await;
}
