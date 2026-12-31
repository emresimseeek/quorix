//! Requests that the Java clients of OpenSearch send, and options that have to hold beside them.
//!
//! Expected answers were recorded from OpenSearch 3.10.1.

#![deny(unsafe_code)]
#![cfg(not(miri))]

use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};

use crate::search_review::{Node, node};

async fn send(node: &Node, method: &str, path: &str, body: Value) -> (u16, Value) {
    let text = if body.is_null() {
        String::new()
    } else {
        body.to_string()
    };
    let (status, answer) = node.call(method, path, &text).await;
    (status.as_u16(), answer)
}

async fn ok(node: &Node, method: &str, path: &str, body: Value) -> Value {
    let (status, answer) = send(node, method, path, body).await;
    assert!(
        status == 200 || status == 201,
        "{method} {path}: {status} {answer}"
    );
    answer
}

#[tokio::test]
async fn a_lone_star_deletes_nothing_without_an_error() {
    let node = node().await;
    let kinds = [
        "_template",
        "_index_template",
        "_component_template",
        "_ingest/pipeline",
        "_search/pipeline",
    ];
    for kind in kinds {
        ok(&node, "DELETE", &format!("/{kind}/*"), Value::Null).await;
    }
    // Every other pattern that finds nothing stays an error.
    for kind in &kinds[..3] {
        let (status, answer) = send(&node, "DELETE", &format!("/{kind}/none*"), Value::Null).await;
        assert_eq!(status, 404, "{kind}: {answer}");
    }
    let pipeline = json!({"request_processors": []});
    ok(&node, "PUT", "/_search/pipeline/one", pipeline).await;
    ok(&node, "DELETE", "/_search/pipeline/*", Value::Null).await;
    let (status, _) = send(&node, "GET", "/_search/pipeline/one", Value::Null).await;
    assert_eq!(status, 404);
}

#[tokio::test]
async fn the_defaults_of_the_java_client_are_read() {
    let node = node().await;
    ok(&node, "PUT", "/t/_doc/1", json!({"n": 1})).await;

    let item = json!({"_index": "t", "_id": "1", "routing": null, "stored_fields": null,
        "version": -3, "version_type": "internal", "_source": null});
    let got = ok(&node, "POST", "/_mget", json!({"docs": [item]})).await;
    assert_eq!(got["docs"][0]["_source"]["n"], 1, "{got}");

    ok(&node, "PUT", "/t/_create/2?version=-4", json!({})).await;
    ok(&node, "PUT", "/t/_doc/3?version=-4", json!({})).await;
    ok(&node, "PUT", "/t/_doc/1?version=-3", json!({"n": 1})).await;
    // `-4` says the document must not exist, and no write may go through against that.
    for (method, path) in [
        ("PUT", "/t/_create/1?version=-4"),
        ("PUT", "/t/_doc/1?version=-4"),
    ] {
        let (status, answer) = send(&node, method, path, json!({})).await;
        assert_eq!(status, 409, "{path}: {answer}");
    }
    let (status, _) = send(&node, "DELETE", "/t/_doc/1?version=-4", Value::Null).await;
    assert_ne!(status, 200);
    ok(&node, "GET", "/t/_doc/1", Value::Null).await;

    ok(
        &node,
        "POST",
        "/t/_forcemerge?max_num_segments=-1",
        Value::Null,
    )
    .await;

    let upsert = json!({"doc": {"n": 1}});
    ok(&node, "POST", "/t/_update/up?doc_as_upsert=true", upsert).await;

    // The condition of an update stands in the body.
    let stale = json!({"doc": {"n": 2}, "if_seq_no": 99, "if_primary_term": 1});
    let (status, answer) = send(&node, "POST", "/t/_update/1", stale.clone()).await;
    assert_eq!(status, 409, "{answer}");
    let line = format!("{{\"update\":{{\"_index\":\"t\",\"_id\":\"1\"}}}}\n{stale}\n");
    let (_, answer) = node.call("POST", "/_bulk", &line).await;
    assert_eq!(answer["items"][0]["update"]["status"], 409, "{answer}");
    let now = ok(&node, "GET", "/t/_doc/1", Value::Null).await;
    assert_eq!(now["_source"]["n"], 1, "{now}");
}

#[tokio::test]
async fn reindex_with_require_alias_writes_only_through_an_alias() {
    let node = node().await;
    ok(&node, "PUT", "/src/_doc/1?refresh=true", json!({})).await;
    ok(&node, "PUT", "/dest", Value::Null).await;
    ok(&node, "PUT", "/target", json!({"aliases": {"al": {}}})).await;
    let copy = |dest: &str| json!({"source": {"index": "src"}, "dest": {"index": dest}});
    for name in ["dest", "new"] {
        let path = "/_reindex?require_alias=true&refresh=true";
        let (status, answer) = send(&node, "POST", path, copy(name)).await;
        assert_eq!(status, 404, "{name}: {answer}");
    }
    assert_eq!(
        ok(&node, "GET", "/dest/_count", Value::Null).await["count"],
        0
    );
    let made = ok(&node, "POST", "/_reindex?require_alias=true", copy("al")).await;
    assert_eq!(made["created"], 1, "{made}");
}

#[tokio::test]
async fn explain_applies_the_alias_filter_and_returns_stored_fields() {
    let node = node().await;
    let body = json!({"mappings": {"properties": {"k": {"type": "keyword", "store": true}}},
        "aliases": {"only_b": {"filter": {"term": {"k": "b"}}}}});
    ok(&node, "PUT", "/i", body).await;
    ok(&node, "PUT", "/i/_doc/1?refresh=true", json!({"k": "a"})).await;
    let all = json!({"query": {"match_all": {}}});
    let hidden = ok(&node, "GET", "/only_b/_explain/1", all.clone()).await;
    assert_eq!(hidden["matched"], false, "{hidden}");
    let direct = ok(&node, "GET", "/i/_explain/1", all.clone()).await;
    assert_eq!(direct["matched"], true, "{direct}");

    let stored = ok(&node, "GET", "/i/_explain/1?stored_fields=k", all.clone()).await;
    assert_eq!(stored["get"]["fields"]["k"][0], "a", "{stored}");
    assert!(stored["get"]["_source"].is_null(), "{stored}");
    let none = ok(&node, "GET", "/i/_explain/1?_source=false", all).await;
    assert!(none["get"].is_null(), "{none}");
}

#[tokio::test]
async fn resized_indices_get_the_aliases_of_the_request() {
    let node = node().await;
    let source = json!({"settings": {"number_of_shards": 4, "index.blocks.write": true}});
    ok(&node, "PUT", "/src", source).await;
    for (op, shards) in [("_shrink", 2), ("_clone", 4), ("_split", 8)] {
        let body = json!({"settings": {"index.number_of_shards": shards},
            "aliases": {format!("al{op}"): {"is_write_index": true}}});
        ok(&node, "PUT", &format!("/src/{op}/t{op}"), body).await;
        let got = ok(&node, "GET", &format!("/t{op}/_alias"), Value::Null).await;
        let alias = &got[format!("t{op}")]["aliases"][format!("al{op}")];
        assert_eq!(alias["is_write_index"], true, "{op}: {got}");
    }
    // An alias that cannot be added leaves no target behind.
    for alias in [
        json!({"src": {}}),
        json!({"Bad Name": {}}),
        json!({"al_clone": {"is_write_index": true}}),
    ] {
        let (status, answer) =
            send(&node, "PUT", "/src/_clone/no", json!({"aliases": alias})).await;
        assert!(status >= 400, "{answer}");
        let (status, _) = send(&node, "GET", "/no", Value::Null).await;
        assert_eq!(status, 404, "{answer}");
    }
}

#[tokio::test]
async fn missing_unsigned_longs_sort_at_the_end_of_their_range() {
    let node = node().await;
    ok(
        &node,
        "PUT",
        "/i",
        json!({"mappings": {"properties": {"r": {"type": "unsigned_long"}}}}),
    )
    .await;
    let big = 18_446_744_073_709_551_610_u64;
    ok(&node, "PUT", "/i/_doc/big", json!({"r": big})).await;
    ok(&node, "PUT", "/i/_doc/none", json!({})).await;
    ok(&node, "PUT", "/i/_doc/zero?refresh=true", json!({"r": 0})).await;
    let sorted = |order: &str, missing: &str| json!({"sort": [{"r": {"order": order, "missing": missing}}], "_source": false});
    for (order, missing, value) in [
        ("asc", "_last", u64::MAX),
        ("desc", "_last", 0),
        ("asc", "_first", 0),
        ("desc", "_first", u64::MAX),
    ] {
        let got = ok(&node, "POST", "/i/_search", sorted(order, missing)).await;
        let hits = got["hits"]["hits"].as_array().expect("hits");
        let none = hits.iter().find(|h| h["_id"] == "none").expect("none");
        assert_eq!(
            none["sort"][0].as_u64(),
            Some(value),
            "{order} {missing}: {got}"
        );
        // Paging one hit at a time goes through every document.
        let mut seen = vec![hits[0]["_id"].clone()];
        let mut after = hits[0]["sort"].clone();
        for _ in 0..2 {
            let mut body = sorted(order, missing);
            body["search_after"] = after.clone();
            body["size"] = json!(1);
            let page = ok(&node, "POST", "/i/_search", body).await;
            let Some(hit) = page["hits"]["hits"].get(0) else {
                break;
            };
            seen.push(hit["_id"].clone());
            after = hit["sort"].clone();
        }
        // Equal values tie, and `search_after` passes a tie over, as OpenSearch does.
        let tie = (value == 0) as usize;
        assert_eq!(seen.len(), 3 - tie, "{order} {missing}: {seen:?}");
    }
    let got = ok(
        &node,
        "POST",
        "/i/_search",
        json!({"sort": [{"r": "asc"}], "search_after": [i64::MAX]}),
    )
    .await;
    assert_eq!(
        got["hits"]["hits"].as_array().map(Vec::len),
        Some(2),
        "{got}"
    );
}

#[tokio::test]
async fn validate_refuses_what_a_search_cannot_build() {
    let node = node().await;
    ok(
        &node,
        "PUT",
        "/i",
        json!({"mappings": {"properties": {
        "n": {"type": "integer"}, "d": {"type": "date"}}}}),
    )
    .await;
    // Not refreshed: what the mapping refuses is refused before the document is searchable.
    ok(
        &node,
        "PUT",
        "/i/_doc/1",
        json!({"n": 1, "d": "2020-01-01"}),
    )
    .await;
    for (query, valid) in [
        (
            json!({"query_string": {"query": "n:foo", "lenient": false}}),
            false,
        ),
        (
            json!({"query_string": {"query": "n:foo", "lenient": true}}),
            true,
        ),
        (json!({"range": {"d": {"gte": "xx"}}}), false),
        (json!({"range": {"d": {"gte": "2020-01-01"}}}), true),
    ] {
        let body = json!({"query": query});
        let got = ok(&node, "POST", "/i/_validate/query?explain=true", body).await;
        assert_eq!(got["valid"], valid, "{query}: {got}");
    }
}

#[tokio::test]
async fn repositories_can_be_deleted_by_pattern() {
    let node = node().await;
    ok(&node, "DELETE", "/_snapshot/*", Value::Null).await;
    let (status, answer) = send(&node, "DELETE", "/_snapshot/none*", Value::Null).await;
    assert_eq!(status, 404, "{answer}");
    let repo = json!({"type": "s3", "settings": {"bucket": "b"}});
    ok(&node, "PUT", "/_snapshot/one?verify=false", repo).await;
    ok(&node, "DELETE", "/_snapshot/o*", Value::Null).await;
    let (status, answer) = send(&node, "GET", "/_snapshot/one", Value::Null).await;
    assert_eq!(status, 404, "{answer}");
}

#[tokio::test]
async fn a_created_document_is_named_in_the_location_header() {
    let node = node().await;
    let mut stream = tokio::net::TcpStream::connect(node.addr())
        .await
        .expect("connect");
    let request = "PUT /i/_doc/a%20b?routing=r HTTP/1.1\r\nHost: a\r\nConnection: close\r\n\
        Content-Type: application/json\r\nContent-Length: 2\r\n\r\n{}";
    stream.write_all(request.as_bytes()).await.expect("write");
    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).await.expect("read");
    let answer = String::from_utf8_lossy(&raw).to_ascii_lowercase();
    assert!(
        answer.contains("\r\nlocation: /i/_doc/a%20b?routing=r\r\n"),
        "{answer}"
    );
}
