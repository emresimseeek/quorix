//! Searches over several indices with different mappings, and point in time and scroll searches
//! with the options of a normal search, over a real `QuorixHttpServer`.
//!
//! Expected answers were recorded from OpenSearch 3.10.1.

#![deny(unsafe_code)]
#![cfg(not(miri))]

use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::pin::pin;
use std::sync::Arc;
use std::time::Duration;

use hyper::body::{Body, Bytes, Incoming};
use hyper::header::CONTENT_TYPE;
use hyper::{Method, Request, StatusCode};
use hyper_util::rt::TokioIo;
use quorix_common::{BreakerLimits, CircuitBreakerRegistry};
use quorix_http::{
    FullBytesBody, HttpServerConfig, QuorixHttpServer, ServerHandle, SingleNodeEngine,
    UnifiedHttpHandler,
};
use serde_json::{Value, json};
use tokio::net::TcpStream;

async fn read_response_bytes(body: Incoming) -> Bytes {
    let mut out = Vec::new();
    let mut body = pin!(body);
    while let Some(frame_res) = std::future::poll_fn(|cx| body.as_mut().poll_frame(cx)).await {
        let frame = frame_res.expect("response body frame");
        if let Ok(chunk) = frame.into_data() {
            out.extend_from_slice(&chunk);
        }
    }
    Bytes::from(out)
}

struct Node {
    addr: SocketAddr,
    handle: Option<ServerHandle>,
}

fn breakers() -> CircuitBreakerRegistry {
    let limit = 256 * 1024 * 1024;
    CircuitBreakerRegistry::with_batch_size(
        BreakerLimits {
            parent: limit,
            request: limit,
            in_flight_requests: limit,
            fielddata: limit,
            knn: limit,
            script: limit,
        },
        0,
    )
}

async fn node() -> Node {
    let config = HttpServerConfig::default()
        .with_bind_addr(SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0))
        .with_header_read_timeout(Duration::from_secs(5));
    let info = config.handshake.clone();
    let server = QuorixHttpServer::bind(config, breakers())
        .await
        .expect("bind");
    let addr = server.local_addr();
    let engine = SingleNodeEngine::new().expect("engine");
    let handler = Arc::new(UnifiedHttpHandler::new(engine, info));
    let handle = server.start(handler);
    Node {
        addr,
        handle: Some(handle),
    }
}

impl Node {
    async fn call(&self, method: &str, path: &str, body: &str) -> (StatusCode, Value) {
        let ndjson = path.contains("_bulk");
        let req = Request::builder()
            .method(Method::from_bytes(method.as_bytes()).expect("method"))
            .uri(format!("http://{}{path}", self.addr))
            .header(
                CONTENT_TYPE,
                if ndjson {
                    "application/x-ndjson"
                } else {
                    "application/json"
                },
            )
            .body(FullBytesBody::new(Bytes::copy_from_slice(body.as_bytes())))
            .expect("request");
        let stream = TcpStream::connect(self.addr).await.expect("connect");
        let (mut sender, conn) = hyper::client::conn::http1::handshake(TokioIo::new(stream))
            .await
            .expect("handshake");
        let conn_task = tokio::spawn(async move {
            let _ = conn.await;
        });
        let resp = sender.send_request(req).await.expect("response");
        let status = resp.status();
        let bytes = read_response_bytes(resp.into_body()).await;
        drop(sender);
        let _ = conn_task.await;
        let value = serde_json::from_slice(&bytes).unwrap_or_else(|e| {
            panic!(
                "response is not JSON ({e}): {}",
                String::from_utf8_lossy(&bytes)
            )
        });
        (status, value)
    }

    async fn shutdown(mut self) {
        if let Some(handle) = self.handle.take() {
            handle.shutdown_and_wait().await.expect("shutdown");
        }
    }
}

/// Two indices that differ in the scaling factor of `sf`, the value of `ck` and the type of `code`.
async fn two_indices(node: &Node) {
    for (index, factor, constant, code) in [("a1", 100, "X", "keyword"), ("b1", 10, "Y", "integer")]
    {
        let mapping = json!({
            "settings": {"number_of_shards": 1, "number_of_replicas": 0},
            "mappings": {"properties": {
                "t": {"type": "text"},
                "n": {"type": "integer"},
                "sf": {"type": "scaled_float", "scaling_factor": factor},
                "kn": {"type": "keyword", "normalizer": "lowercase"},
                "ck": {"type": "constant_keyword", "value": constant},
                "code": {"type": code},
                "al": {"type": "alias", "path": "n"},
                "ne": {"type": "nested", "properties": {"k": {"type": "keyword"}}},
            }}
        });
        let (status, body) = node
            .call("PUT", &format!("/{index}"), &mapping.to_string())
            .await;
        assert_eq!(status, StatusCode::OK, "{body}");
    }
    let mut bulk = String::new();
    for i in 0..10 {
        let index = if i < 5 { "a1" } else { "b1" };
        let doc = json!({
            "t": if i % 2 == 0 { "quick fox" } else { "lazy dog" },
            "n": i,
            "sf": f64::from(i) * 0.5,
            "kn": if i % 2 == 0 { "Foo" } else { "BAR" },
            "code": i.to_string(),
            "ne": [{"k": "x"}, {"k": "y"}],
        });
        bulk.push_str(&format!(
            "{{\"index\":{{\"_index\":\"{index}\",\"_id\":\"{i}\"}}}}\n{doc}\n"
        ));
    }
    let (status, body) = node.call("POST", "/_bulk?refresh=true", &bulk).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["errors"], false, "{body}");
}

fn ids(response: &Value) -> Vec<&str> {
    response["hits"]["hits"]
        .as_array()
        .unwrap_or_else(|| panic!("no hits: {response}"))
        .iter()
        .filter_map(|h| h["_id"].as_str())
        .collect()
}

#[tokio::test(flavor = "multi_thread")]
async fn every_index_uses_its_own_mapping() {
    let node = node().await;
    two_indices(&node).await;
    let cases = [
        // Inner nested documents are not hits.
        (
            json!({"match_all": {}}),
            &["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"][..],
        ),
        (
            json!({"range": {"sf": {"gte": 1.5, "lte": 3.0}}}),
            &["3", "4", "5", "6"][..],
        ),
        (
            json!({"term": {"kn": "FOO"}}),
            &["0", "2", "4", "6", "8"][..],
        ),
        (json!({"term": {"ck": "Y"}}), &["5", "6", "7", "8", "9"][..]),
        (json!({"terms": {"code": ["3", "7"]}}), &["3", "7"][..]),
        (
            json!({"range": {"al": {"gte": 4, "lt": 6}}}),
            &["4", "5"][..],
        ),
    ];
    for (query, expected) in cases {
        let body = json!({"size": 20, "query": query, "sort": ["n"]}).to_string();
        let (status, found) = node.call("POST", "/a1,b1/_search", &body).await;
        assert_eq!(status, StatusCode::OK, "{found}");
        assert_eq!(ids(&found), expected, "{query}");
        assert_eq!(found["hits"]["total"]["value"], expected.len(), "{query}");
        let count = json!({"query": query}).to_string();
        let (_, counted) = node.call("POST", "/a1,b1/_count", &count).await;
        assert_eq!(counted["count"], expected.len(), "{query}");
    }

    // Term statistics stay per index, so a search over both gives the scores of single searches.
    let body = json!({"size": 20, "query": {"match": {"t": "fox"}}}).to_string();
    let (_, both) = node.call("POST", "/a1,b1/_search", &body).await;
    for hit in both["hits"]["hits"].as_array().expect("hits") {
        let index = hit["_index"].as_str().expect("index");
        let (_, single) = node.call("POST", &format!("/{index}/_search"), &body).await;
        let same = single["hits"]["hits"]
            .as_array()
            .expect("hits")
            .iter()
            .find(|h| h["_id"] == hit["_id"])
            .expect("hit of the single search");
        assert_eq!(hit["_score"], same["_score"]);
    }

    // `indices_boost` decides the order across indices.
    let boosted = json!({
        "size": 1, "query": {"term": {"kn": "foo"}}, "indices_boost": [{"b1": 3.0}]
    });
    let (_, found) = node
        .call("POST", "/a1,b1/_search", &boosted.to_string())
        .await;
    assert_eq!(found["hits"]["hits"][0]["_index"], "b1", "{found}");
    node.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn point_in_time_search_supports_all_options() {
    let node = node().await;
    two_indices(&node).await;
    let (_, pit) = node
        .call("POST", "/a1,b1/_search/point_in_time?keep_alive=1m", "")
        .await;
    let pit = json!({"id": pit["pit_id"], "keep_alive": "1m"});
    // Later changes stay invisible.
    node.call("DELETE", "/a1/_doc/0?refresh=true", "").await;
    let body = json!({
        "pit": pit, "size": 3, "query": {"match": {"t": "fox"}}, "sort": ["n"],
        "aggs": {"m": {"max": {"field": "n"}}},
        "highlight": {"fields": {"t": {}}}, "version": true
    });
    let (status, found) = node.call("POST", "/_search", &body.to_string()).await;
    assert_eq!(status, StatusCode::OK, "{found}");
    assert_eq!(ids(&found), ["0", "2", "4"]);
    assert_eq!(found["hits"]["hits"][0]["_index"], "a1");
    assert_eq!(found["hits"]["hits"][0]["_version"], 1);
    assert_eq!(found["hits"]["hits"][0]["sort"], json!([0]));
    assert_eq!(
        found["hits"]["hits"][0]["highlight"]["t"][0],
        "quick <em>fox</em>"
    );
    assert_eq!(found["aggregations"]["m"]["value"], 8.0);

    let rescored = json!({
        "pit": pit, "query": {"match_all": {}},
        "rescore": {"window_size": 10, "query": {"rescore_query": {"term": {"n": 3}}}}
    });
    let (_, found) = node.call("POST", "/_search", &rescored.to_string()).await;
    assert_eq!(found["hits"]["hits"][0]["_id"], "3", "{found}");
    assert_eq!(found["hits"]["max_score"], 2.0);

    let body = json!({"pit": pit}).to_string();
    let (status, _) = node.call("POST", "/a1/_search", &body).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    node.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn scroll_pages_keep_the_options_of_the_first_page() {
    let node = node().await;
    two_indices(&node).await;
    let body = json!({
        "size": 2, "query": {"match": {"t": "fox"}}, "sort": ["n"],
        "aggs": {"m": {"max": {"field": "n"}}},
        "highlight": {"fields": {"t": {}}}, "version": true
    });
    let (status, mut page) = node
        .call("POST", "/a1,b1/_search?scroll=1m", &body.to_string())
        .await;
    assert_eq!(status, StatusCode::OK, "{page}");
    assert_eq!(page["aggregations"]["m"]["value"], 8.0);
    let mut seen = Vec::new();
    for _ in 0..4 {
        assert_eq!(page["hits"]["total"]["value"], 5);
        for hit in page["hits"]["hits"].as_array().expect("hits") {
            assert_eq!(hit["highlight"]["t"][0], "quick <em>fox</em>");
            assert_eq!(hit["_version"], 1);
            assert_eq!(hit["sort"].as_array().map(Vec::len), Some(1));
        }
        seen.extend(ids(&page).into_iter().map(str::to_owned));
        let next = json!({"scroll": "1m", "scroll_id": page["_scroll_id"]}).to_string();
        page = node.call("POST", "/_search/scroll", &next).await.1;
        assert!(page.get("aggregations").is_none(), "{page}");
    }
    assert_eq!(seen, ["0", "2", "4", "6", "8"]);

    for (body, status) in [
        (json!({"from": 1}), StatusCode::BAD_REQUEST),
        (json!({"size": 0}), StatusCode::BAD_REQUEST),
        (
            json!({"collapse": {"field": "kn"}}),
            StatusCode::INTERNAL_SERVER_ERROR,
        ),
    ] {
        let (found, answer) = node
            .call("POST", "/a1/_search?scroll=1m", &body.to_string())
            .await;
        assert_eq!(found, status, "{body}: {answer}");
    }
    node.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn slices_split_a_scroll_without_overlap() {
    let node = node().await;
    let (status, _) = node
        .call(
            "PUT",
            "/s1",
            r#"{"mappings":{"properties":{"n":{"type":"integer"},"t":{"type":"text"}}}}"#,
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    let bulk: String = (0..10)
        .map(|i| format!("{{\"index\":{{\"_id\":\"{i}\"}}}}\n{{\"n\":{i}}}\n"))
        .collect();
    node.call("POST", "/s1/_bulk?refresh=true", &bulk).await;
    let sliced = |slice: Value| json!({"size": 20, "sort": ["n"], "slice": slice}).to_string();
    for (slice, expected) in [
        (
            json!({"id": 0, "max": 2}),
            &["3", "4", "5", "6", "7", "8", "9"][..],
        ),
        (json!({"id": 1, "max": 2}), &["0", "1", "2"][..]),
        (
            json!({"id": 0, "max": 2, "field": "n"}),
            &["0", "3", "4", "5", "6", "7", "9"][..],
        ),
        (
            json!({"id": 1, "max": 2, "field": "n"}),
            &["1", "2", "8"][..],
        ),
    ] {
        let (status, found) = node
            .call("POST", "/s1/_search?scroll=1m", &sliced(slice.clone()))
            .await;
        assert_eq!(status, StatusCode::OK, "{found}");
        assert_eq!(ids(&found), expected, "{slice}");
    }
    for (slice, scroll, status) in [
        (json!({"id": 2, "max": 2}), true, StatusCode::BAD_REQUEST),
        (json!({"id": 0, "max": 2000}), true, StatusCode::BAD_REQUEST),
        (
            json!({"id": 0, "max": 2, "field": "t"}),
            true,
            StatusCode::BAD_REQUEST,
        ),
        (
            json!({"id": 0, "max": 2}),
            false,
            StatusCode::INTERNAL_SERVER_ERROR,
        ),
    ] {
        let path = if scroll {
            "/s1/_search?scroll=1m"
        } else {
            "/s1/_search"
        };
        let (found, answer) = node.call("POST", path, &sliced(slice.clone())).await;
        assert_eq!(found, status, "{slice}: {answer}");
    }
    node.shutdown().await;
}

#[tokio::test]
async fn aggregations_use_the_scores_of_the_whole_shard() {
    let n = node().await;
    let mapping = r#"{"mappings":{"properties":{"t":{"type":"text"},"k":{"type":"keyword"},
        "n":{"type":"integer"}}}}"#;
    let (st, v) = n.call("PUT", "/scored", mapping).await;
    assert_eq!(st, StatusCode::OK, "{v}");
    // Every refresh writes another segment, so the word statistics differ between them.
    let docs = [
        ("a", "x x x"),
        ("a", "x x"),
        ("b", "x"),
        ("b", "x x x x"),
        ("c", "x y"),
        ("c", "x y z z"),
        ("d", "y"),
    ];
    for (i, (key, text)) in docs.iter().enumerate() {
        let body = format!(r#"{{"n":{i},"k":"{key}","t":"{text}"}}"#);
        let path = format!("/scored/_doc/{i}?refresh=true");
        let (st, v) = n.call("PUT", &path, &body).await;
        assert_eq!(st, StatusCode::CREATED, "{v}");
    }
    let body = r#"{"size":"10","query":{"match":{"t":"x"}},"aggs":{
        "best":{"top_hits":{"size":10}},
        "sample":{"sampler":{"shard_size":2},"aggs":{"n":{"terms":{"field":"n"}}}},
        "mixed":{"diversified_sampler":{"field":"k","shard_size":3},
            "aggs":{"n":{"terms":{"field":"n"}}}}}}"#;
    let (st, v) = n.call("POST", "/scored/_search", body).await;
    assert_eq!(st, StatusCode::OK, "{v}");
    assert_eq!(ids(&v)[..3], ["3", "0", "1"], "{v}");
    let scores = |hits: &Value| -> Vec<(Value, Value)> {
        hits.as_array()
            .expect("hits")
            .iter()
            .map(|h| (h["_id"].clone(), h["_score"].clone()))
            .collect()
    };
    let aggs = &v["aggregations"];
    assert_eq!(
        scores(&aggs["best"]["hits"]["hits"]),
        scores(&v["hits"]["hits"])
    );
    let numbers = |agg: &Value| -> Vec<u64> {
        let mut out: Vec<u64> = agg["n"]["buckets"]
            .as_array()
            .expect("buckets")
            .iter()
            .map(|b| b["key"].as_u64().expect("key"))
            .collect();
        out.sort_unstable();
        out
    };
    assert_eq!(numbers(&aggs["sample"]), [0, 3], "{aggs}");
    assert_eq!(numbers(&aggs["mixed"]), [0, 3, 4], "{aggs}");
    n.shutdown().await;
}

#[tokio::test]
async fn integer_options_are_read_like_java_numbers() {
    let n = node().await;
    two_indices(&n).await;
    for (value, hits) in [("\"1\"", 1), ("1.9", 1), ("\" 1.5 \"", 1), ("0.5", 0)] {
        let body = format!(r#"{{"size":{value}}}"#);
        let (st, v) = n.call("POST", "/_search", &body).await;
        assert_eq!(st, StatusCode::OK, "{value}: {v}");
        assert_eq!(ids(&v).len(), hits, "{value}");
    }
    for (value, kind, reason) in [
        ("\"\"", "number_format_exception", "empty String"),
        (
            "\"x\"",
            "number_format_exception",
            "For input string: \"x\"",
        ),
        (
            "-1",
            "illegal_argument_exception",
            "[size] parameter cannot be negative, found [-1]",
        ),
        (
            "\"3000000000\"",
            "illegal_argument_exception",
            "Value [3000000000] is out of range for an integer",
        ),
        (
            "3000000000",
            "input_coercion_exception",
            "Numeric value (3000000000) out of range of `int` (-2147483648 - 2147483647)",
        ),
        (
            "null",
            "parsing_exception",
            "Unknown key for a VALUE_NULL in [size].",
        ),
    ] {
        let body = format!(r#"{{"size":{value}}}"#);
        let (st, v) = n.call("POST", "/_search", &body).await;
        assert_eq!(st, StatusCode::BAD_REQUEST, "{value}: {v}");
        assert_eq!(v["error"]["type"], kind, "{value}");
        assert_eq!(v["error"]["reason"], reason, "{value}");
    }
    n.shutdown().await;
}
