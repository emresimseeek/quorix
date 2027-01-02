//! What the document and index APIs accept, refuse and answer, over a real `QuorixHttpServer`:
//! values that do not fit a field, closed and blocked indices, updates that contradict
//! themselves, and searches over a filtered alias.
//!
//! Expected answers were recorded from OpenSearch 3.10.1.

#![deny(unsafe_code)]
#![cfg(not(miri))]

use hyper::{Method, StatusCode};
use serde_json::{Value, json};

use crate::search_review::{Node, node};

struct Client(Node);

impl Client {
    async fn start() -> Self {
        Self(node().await)
    }

    async fn send(&self, method: Method, path: &str, body: Value) -> (StatusCode, Value) {
        let text = if body.is_null() {
            String::new()
        } else {
            body.to_string()
        };
        self.0.call(method.as_str(), path, &text).await
    }

    /// Sends a request that must be refused and gives back type and reason of the error.
    async fn refused(
        &self,
        status: u16,
        method: Method,
        path: &str,
        body: Value,
    ) -> (String, String, Value) {
        let (found, answer) = self.send(method, path, body).await;
        assert_eq!(found.as_u16(), status, "{path}: {answer}");
        let error = &answer["error"];
        let text = |key: &str| error[key].as_str().unwrap_or_default().to_owned();
        (text("type"), text("reason"), error.clone())
    }
}

#[tokio::test]
async fn values_that_do_not_fit_are_refused_like_in_opensearch() {
    let node = Client::start().await;
    let (status, answer) = node
        .send(
            Method::PUT,
            "/a",
            json!({"mappings": {"properties": {
                "n": {"type": "integer", "null_value": 5},
                "k": {"type": "integer", "fields": {"raw": {"type": "keyword"}}},
                "strict": {"type": "integer", "coerce": false},
                "p": {"type": "geo_point"},
                "b": {"type": "binary"},
                "r": {"type": "integer_range"},
                "c": {"type": "constant_keyword", "value": "z"},
                "d": {"type": "date"}
            }}}),
        )
        .await;
    assert_eq!(status, StatusCode::OK, "{answer}");

    // An empty string is a missing value, so `null_value` stands for it.
    let accepted = json!({"n": "", "k": "", "p": null, "b": "not base64", "c": "z"});
    let (status, answer) = node
        .send(Method::PUT, "/a/_doc/1?refresh=true", accepted)
        .await;
    assert_eq!(status, StatusCode::CREATED, "{answer}");
    for (query, hits) in [
        (json!({"term": {"n": 5}}), 1),
        (json!({"exists": {"field": "k"}}), 0),
        (json!({"term": {"k.raw": ""}}), 1),
        (json!({"exists": {"field": "p"}}), 0),
    ] {
        let (_, answer) = node
            .send(Method::POST, "/a/_count", json!({"query": query}))
            .await;
        assert_eq!(answer["count"], hits, "{query}: {answer}");
    }

    let cases = [
        (
            json!({"n": "xx"}),
            "[n] of type [integer]",
            "xx",
            "number_format_exception",
            "For input string: \"xx\"",
        ),
        (
            json!({"n": {"a": 1, "b": ["c"]}}),
            "[n] of type [integer]",
            "{a=1, b=[c]}",
            "input_coercion_exception",
            "Current token (START_OBJECT) not numeric, cannot use numeric value accessors",
        ),
        (
            json!({"strict": ""}),
            "[strict] of type [integer]",
            "",
            "illegal_argument_exception",
            "Integer value passed as String",
        ),
        (
            json!({"r": 5}),
            "[r] of type [integer_range]",
            "5",
            "mapper_parsing_exception",
            "error parsing field [r], expected an object but got r",
        ),
        (
            json!({"c": null}),
            "[c] of type [constant_keyword]",
            "null",
            "illegal_argument_exception",
            "constant keyword field [c] must have a value",
        ),
        (
            json!({"d": "x"}),
            "[d] of type [date]",
            "x",
            "illegal_argument_exception",
            "failed to parse date field [x] with format [strict_date_optional_time||epoch_millis]",
        ),
    ];
    for (doc, field, preview, cause, cause_reason) in cases {
        let (kind, reason, error) = node
            .refused(400, Method::PUT, "/a/_doc/7", doc.clone())
            .await;
        assert_eq!(kind, "mapper_parsing_exception", "{doc}");
        assert_eq!(
            reason,
            format!(
                "failed to parse field {field} in document with id '7'. Preview of field's value: '{preview}'"
            )
        );
        assert_eq!(error["caused_by"]["type"], cause, "{doc}");
        assert_eq!(error["caused_by"]["reason"], cause_reason, "{doc}");
        assert_eq!(error["index"], Value::Null, "{doc}");
    }
    node.0.shutdown().await;
}

#[tokio::test]
async fn closed_and_blocked_indices_say_why() {
    let node = Client::start().await;
    node.send(Method::PUT, "/a/_doc/1", json!({"n": 1})).await;
    for (block, status, reason) in [
        ("read_only", 403, "FORBIDDEN/5/index read-only (api)"),
        ("write", 403, "FORBIDDEN/8/index write (api)"),
        (
            "read_only_allow_delete",
            429,
            "TOO_MANY_REQUESTS/12/disk usage exceeded flood-stage watermark, index has read-only-allow-delete block",
        ),
    ] {
        let setting = format!("index.blocks.{block}");
        node.send(
            Method::PUT,
            "/a/_settings",
            json!({ setting.as_str(): true }),
        )
        .await;
        let (kind, found, error) = node
            .refused(status, Method::PUT, "/a/_doc/2", json!({"n": 1}))
            .await;
        assert_eq!(kind, "cluster_block_exception");
        assert_eq!(found, format!("index [a] blocked by: [{reason}];"));
        assert_eq!(error["index"], Value::Null);
        node.send(
            Method::PUT,
            "/a/_settings",
            json!({ setting.as_str(): null }),
        )
        .await;
    }

    node.send(Method::POST, "/a/_close", Value::Null).await;
    for (method, path, body) in [
        (Method::GET, "/a/_doc/1", Value::Null),
        (Method::GET, "/a/_source/1", Value::Null),
        (Method::PUT, "/a/_doc/1", json!({"n": 1})),
        (Method::GET, "/a/_search", Value::Null),
        (Method::GET, "/a/_stats", Value::Null),
        (Method::GET, "/a/_analyze", json!({"text": "a"})),
    ] {
        let (kind, reason, error) = node.refused(400, method, path, body).await;
        assert_eq!(
            (kind.as_str(), reason.as_str()),
            ("index_closed_exception", "closed")
        );
        assert_eq!(error["index"], "a", "{path}");
        assert!(error["index_uuid"].is_string(), "{path}: {error}");
    }
    let (status, answer) = node
        .send(
            Method::POST,
            "/_mget",
            json!({"docs": [{"_index": "a", "_id": "1"}]}),
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(answer["docs"][0]["error"]["type"], "index_closed_exception");
    node.0.shutdown().await;
}

#[tokio::test]
async fn bulk_reports_closed_and_write_blocked_indices_per_item() {
    let node = Client::start().await;
    for (path, body) in [
        ("/open", json!({})),
        (
            "/closed-real",
            json!({"aliases": {"closed-alias": {"is_write_index": true}}}),
        ),
        ("/wblock", json!({"settings": {"index.blocks.write": true}})),
        (
            "/roblock",
            json!({"settings": {"index.blocks.read_only": true}}),
        ),
        (
            "/roadblock",
            json!({"settings": {"index.blocks.read_only_allow_delete": true}}),
        ),
    ] {
        let (st, resp) = node.send(Method::PUT, path, body).await;
        assert_eq!(st, StatusCode::OK, "{path}: {resp}");
    }
    let (st, resp) = node
        .send(Method::POST, "/closed-real/_close", Value::Null)
        .await;
    assert_eq!(st, StatusCode::OK, "{resp}");

    let payload = [
        r#"{"index":{"_index":"open","_id":"1"}}"#,
        r#"{"a":1}"#,
        r#"{"index":{"_index":"closed-alias","_id":"2"}}"#,
        r#"{"a":2}"#,
        r#"{"index":{"_index":"wblock","_id":"3"}}"#,
        r#"{"a":3}"#,
        r#"{"index":{"_index":"roblock","_id":"4"}}"#,
        r#"{"a":4}"#,
        r#"{"index":{"_index":"roadblock","_id":"5"}}"#,
        r#"{"a":5}"#,
    ]
    .join("\n")
        + "\n";
    let (status, body) = node.0.call("POST", "/_bulk", &payload).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["errors"], json!(true), "{body}");
    assert_eq!(body["items"][0]["index"]["status"], json!(201));
    let closed = &body["items"][1]["index"];
    assert_eq!(closed["_index"], json!("closed-alias"));
    assert_eq!(closed["status"], json!(400));
    assert_eq!(closed["error"]["type"], json!("index_closed_exception"));
    assert_eq!(closed["error"]["index"], json!("closed-real"));
    assert_eq!(body["items"][2]["index"]["status"], json!(403));
    assert_eq!(
        body["items"][2]["index"]["error"]["type"],
        json!("cluster_block_exception")
    );
    assert_eq!(body["items"][3]["index"]["status"], json!(403));
    assert_eq!(
        body["items"][3]["index"]["error"]["type"],
        json!("cluster_block_exception")
    );
    assert_eq!(body["items"][4]["index"]["status"], json!(429));
    assert_eq!(
        body["items"][4]["index"]["error"]["type"],
        json!("cluster_block_exception")
    );
    let (get_st, get_body) = node.send(Method::GET, "/open/_doc/1", Value::Null).await;
    assert_eq!(get_st, StatusCode::OK, "{get_body}");
    node.0.shutdown().await;
}

#[tokio::test]
async fn contradicting_requests_are_refused() {
    let node = Client::start().await;
    node.send(
        Method::PUT,
        "/a",
        json!({"aliases": {"other": {}}, "mappings": {"properties": {"n": {"type": "integer"}}}}),
    )
    .await;
    node.send(Method::PUT, "/a/_doc/1", json!({"n": 1})).await;
    let noop = "ctx.op = 'none'";
    let conditional = "/a/_update/1?if_seq_no=0&if_primary_term=1";
    let cases = [
        (
            Method::POST,
            "/a/_update/1",
            json!({"doc": {}, "script": noop}),
            "Validation Failed: 1: can't provide both script and doc;",
        ),
        (
            Method::POST,
            "/a/_update/1",
            json!({"doc_as_upsert": true, "script": noop}),
            "Validation Failed: 1: doc must be specified if doc_as_upsert is enabled;",
        ),
        (
            Method::POST,
            conditional,
            json!({"doc": {}, "doc_as_upsert": true}),
            "Validation Failed: 1: compare and write operations can not be used with upsert;",
        ),
        (
            Method::POST,
            "/a/_update/1?if_seq_no=0&if_primary_term=1&retry_on_conflict=3",
            json!({"doc": {}}),
            "Validation Failed: 1: compare and write operations can not be retried;",
        ),
        (
            Method::POST,
            "/_aliases",
            json!({"actions": []}),
            "No action specified",
        ),
        (
            Method::PUT,
            "/b",
            json!({"foo": 1}),
            "unknown key [foo] for create index",
        ),
        (
            Method::PUT,
            "/b",
            json!({"mappings": {"foo": 1}}),
            "Failed to parse mapping [_doc]: Root mapping definition has unsupported parameters:  [foo : 1]",
        ),
        (
            Method::PUT,
            "/b",
            json!({"mappings": {"properties": {"x": {"type": "foo"}}}}),
            "Failed to parse mapping [_doc]: No handler for type [foo] declared on field [x]",
        ),
        (
            Method::PUT,
            "/a/_mapping",
            json!({"properties": {"x": {"type": "foo"}}}),
            "No handler for type [foo] declared on field [x]",
        ),
        (
            Method::PUT,
            "/other",
            Value::Null,
            "Invalid index name [other], already exists as alias",
        ),
        (
            Method::PUT,
            "/other/_alias/x",
            Value::Null,
            "The provided expression [other] matches an alias, specify the corresponding concrete indices instead.",
        ),
        (
            Method::PUT,
            "/_template/t",
            json!({"index_patterns": ["t*"], "foo": 1}),
            "unknown key [foo] in the template ",
        ),
    ];
    for (method, path, body, reason) in cases {
        let (_, found, _) = node.refused(400, method, path, body).await;
        assert_eq!(found, reason, "{path}");
    }
    node.0.shutdown().await;
}

/// The request cache must not hand the answer of an index to an alias that filters it.
#[tokio::test]
async fn a_filtered_alias_has_its_own_cached_answers() {
    let node = Client::start().await;
    node.send(
        Method::PUT,
        "/a",
        json!({
            "mappings": {"properties": {"k": {"type": "keyword"}}},
            "aliases": {
                "only_x": {"filter": {"term": {"k": "x"}}},
                "only_y": {"filter": {"term": {"k": "y"}}}
            }
        }),
    )
    .await;
    for (id, k) in [("1", "x"), ("2", "y"), ("3", "y")] {
        let path = format!("/a/_doc/{id}?refresh=true");
        node.send(Method::PUT, &path, json!({"k": k})).await;
    }
    let body = json!({"size": 0, "aggs": {"k": {"terms": {"field": "k"}}}});
    for _ in 0..2 {
        for (name, total) in [("a", 3), ("only_x", 1), ("only_y", 2)] {
            let path = format!("/{name}/_search");
            let (_, answer) = node.send(Method::POST, &path, body.clone()).await;
            assert_eq!(answer["hits"]["total"]["value"], total, "{name}: {answer}");
        }
    }
    node.0.shutdown().await;
}

#[tokio::test]
async fn update_unknown_field_and_mget_unknown_field_error_types() {
    let node = Client::start().await;
    node.send(Method::PUT, "/et/_doc/1?refresh=true", json!({"a": 1}))
        .await;

    // Single _update with an unknown field returns x_content_parse_exception.
    let (kind, _, error) = node
        .refused(
            400,
            Method::POST,
            "/et/_update/1",
            json!({"retry_on_conflict": 1}),
        )
        .await;
    assert_eq!(kind, "x_content_parse_exception");
    assert_eq!(error["root_cause"][0]["type"], "x_content_parse_exception");

    // _bulk with an unknown update field and an invalid create version returns
    // x_content_parse_exception (parse precedes request validation).
    let bulk_body = concat!(
        r#"{"create":{"_index":"et","_id":"c1","version":1,"version_type":"external"}}"#,
        "\n",
        r#"{"a":1}"#,
        "\n",
        r#"{"update":{"_index":"et","_id":"1"}}"#,
        "\n",
        r#"{"unknown_key":1}"#,
        "\n",
    );
    let (st, body) = node.0.call("POST", "/_bulk", bulk_body).await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "{body}");
    assert_eq!(body["error"]["type"], "x_content_parse_exception");
    assert_eq!(
        body["error"]["root_cause"][0]["type"],
        "x_content_parse_exception"
    );

    // _mget with an unknown item field returns parse_exception.
    let (kind, _, error) = node
        .refused(
            400,
            Method::POST,
            "/et/_mget",
            json!({"docs": [{"_id": "1", "_routing": "r1"}]}),
        )
        .await;
    assert_eq!(kind, "parse_exception");
    assert_eq!(error["root_cause"][0]["type"], "parse_exception");

    // _reindex with an unknown dest field returns x_content_parse_exception with caused_by.
    let (kind, reason, error) = node
        .refused(
            400,
            Method::POST,
            "/_reindex",
            json!({"source": {"index": "et"}, "dest": {"index": "et2", "require_alias": true}}),
        )
        .await;
    assert_eq!(kind, "x_content_parse_exception");
    assert_eq!(reason, "[reindex] failed to parse field [dest]");
    assert_eq!(error["root_cause"][0]["type"], "x_content_parse_exception");
    assert_eq!(error["caused_by"]["type"], "x_content_parse_exception");
    assert_eq!(
        error["caused_by"]["reason"],
        "[dest] unknown field [require_alias]"
    );

    node.0.shutdown().await;
}
