//! What the administrative APIs refuse, over a real `QuorixHttpServer`: templates from which no
//! index can be created, commands and questions about shards that do not fit, unknown paths.
//!
//! Expected answers were recorded from OpenSearch 3.10.1.

#![deny(unsafe_code)]
#![cfg(not(miri))]

use serde_json::{Value, json};

use crate::search_review::{Node, node};

async fn send(node: &Node, method: &str, path: &str, body: &Value) -> (u16, Value) {
    let text = if body.is_null() {
        String::new()
    } else {
        body.to_string()
    };
    let (status, answer) = node.call(method, path, &text).await;
    (status.as_u16(), answer)
}

/// Sends a request that must be refused and gives back type and reason of the error.
async fn refused(
    node: &Node,
    status: u16,
    method: &str,
    path: &str,
    body: Value,
) -> (String, String) {
    let (found, answer) = send(node, method, path, &body).await;
    assert_eq!(found, status, "{path} {body}: {answer}");
    let text = |key: &str| answer["error"][key].as_str().unwrap_or_default().to_owned();
    (text("type"), text("reason"))
}

#[tokio::test]
async fn templates_without_a_possible_index_are_refused() {
    let node = node().await;
    let unfit = [
        json!({"mappings": {"properties": {"a": {"type": "nope"}}}}),
        json!({"mappings": {"foo": 1}}),
        json!({"mappings": {"properties": {"a": {"type": "text", "analyzer": "nope"}}}}),
        json!({"settings": {"number_of_shards": "x"}}),
        json!({"settings": {"index.number_of_replicas": -3}}),
        json!({"aliases": {"A,b": {}}}),
    ];
    for template in &unfit {
        refused(
            &node,
            400,
            "PUT",
            "/_component_template/c",
            json!({"template": template}),
        )
        .await;
        let composed = json!({"index_patterns": ["q*"], "template": template});
        refused(&node, 400, "PUT", "/_index_template/t", composed).await;
        let mut legacy = template.clone();
        legacy["index_patterns"] = json!(["q*"]);
        refused(&node, 400, "PUT", "/_template/l", legacy).await;
    }
    for path in [
        "/_component_template/c",
        "/_index_template/t",
        "/_template/l",
    ] {
        assert_eq!(
            send(&node, "GET", path, &Value::Null).await.0,
            404,
            "{path}"
        );
    }

    let (kind, _) = refused(
        &node,
        400,
        "PUT",
        "/_component_template/c",
        json!({"template": {"foo": 1}}),
    )
    .await;
    assert_eq!(kind, "x_content_parse_exception");

    // The analyzer of a component comes with the component, and the template sees it.
    let component = json!({"template": {
        "settings": {"analysis": {"analyzer": {"own": {"type": "whitespace"}}}},
        "mappings": {"properties": {"a": {"type": "text", "analyzer": "own"}}}
    }});
    let path = "/_component_template/c";
    assert_eq!(send(&node, "PUT", path, &component).await.0, 200);
    let (_, reason) = refused(
        &node,
        400,
        "PUT",
        "/_component_template/c?create=true",
        component,
    )
    .await;
    assert_eq!(reason, "component template [c] already exists");
    let composed = json!({
        "index_patterns": ["q*"],
        "composed_of": ["c"],
        "template": {"mappings": {"properties": {"b": {"type": "text", "analyzer": "own"}}}}
    });
    assert_eq!(
        send(&node, "PUT", "/_index_template/t", &composed).await.0,
        200
    );
    assert_eq!(send(&node, "PUT", "/q1", &Value::Null).await.0, 200);
}

#[tokio::test]
async fn shard_questions_and_commands_must_fit() {
    let node = node().await;
    assert_eq!(send(&node, "PUT", "/a", &Value::Null).await.0, 200);

    let explain = "/_cluster/allocation/explain";
    let (kind, reason) = refused(&node, 400, "POST", explain, json!({"index": "a"})).await;
    assert_eq!(kind, "action_request_validation_exception");
    assert_eq!(
        reason,
        "Validation Failed: 1: shard must be specified;2: primary must be specified;"
    );
    let (kind, _) = refused(&node, 400, "POST", explain, json!({"foo": 1})).await;
    assert_eq!(kind, "x_content_parse_exception");
    let shard = |index: &str, shard: u32| json!({"index": index, "shard": shard, "primary": true});
    let (kind, _) = refused(&node, 404, "POST", explain, shard("nope", 0)).await;
    assert_eq!(kind, "index_not_found_exception");
    let (kind, _) = refused(&node, 404, "POST", explain, shard("a", 9)).await;
    assert_eq!(kind, "shard_not_found_exception");
    assert_eq!(send(&node, "POST", explain, &shard("a", 0)).await.0, 200);

    let cancel =
        |node: &str| json!({"commands": [{"cancel": {"index": "a", "shard": 0, "node": node}}]});
    let reroute = "/_cluster/reroute";
    let (_, reason) = refused(&node, 400, "POST", reroute, cancel("x")).await;
    assert_eq!(reason, "failed to resolve [x], no matching nodes");
    // A command that is not carried out is never acknowledged; `explain` says why.
    refused(&node, 400, "POST", reroute, cancel("_local")).await;
    let (status, answer) = send(
        &node,
        "POST",
        "/_cluster/reroute?explain=true",
        &cancel("_local"),
    )
    .await;
    assert_eq!(status, 200, "{answer}");
    assert_eq!(answer["explanations"][0]["decisions"][0]["decision"], "NO");

    for path in ["/_cat/nope", "/_cluster/nope", "/_nope/x/y"] {
        let (status, answer) = send(&node, "GET", path, &Value::Null).await;
        assert_eq!(status, 400);
        assert_eq!(
            answer["error"],
            format!("no handler found for uri [{path}] and method [GET]")
        );
    }
    let (kind, _) = refused(&node, 400, "GET", "/_nope", Value::Null).await;
    assert_eq!(kind, "invalid_index_name_exception");
}
