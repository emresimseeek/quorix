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
        .call("POST", "/a1,b1/_search/point_in_time?keep_alive=12h", "")
        .await;
    let pit = json!({"id": pit["pit_id"], "keep_alive": "12h"});
    // Later changes stay invisible.
    node.call("DELETE", "/a1/_doc/0?refresh=true", "").await;
    let body = json!({
        "pit": pit, "size": 3, "query": {"match": {"t": "fox"}}, "sort": ["n"],
        "aggs": {"m": {"max": {"field": "n"}}},
        "highlight": {"fields": {"t": {}}}, "version": true
    });
    let (status, found) = node.call("POST", "/_search", &body.to_string()).await;
    assert_eq!(status, StatusCode::OK, "{found}");
    assert_eq!(found["pit_id"], pit["id"]);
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
        .call("POST", "/a1,b1/_search?scroll=12h", &body.to_string())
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
        let next = json!({"scroll": "12h", "scroll_id": page["_scroll_id"]}).to_string();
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
            .call("POST", "/a1/_search?scroll=12h", &body.to_string())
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
            .call("POST", "/s1/_search?scroll=12h", &sliced(slice.clone()))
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
            "/s1/_search?scroll=12h"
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

/// `ga` maps `loc` as `geo_point`, `gb` and `gc` do not map it.
async fn geo_indices(n: &Node) {
    for (index, mapping) in [
        (
            "ga",
            r#"{"properties":{"loc":{"type":"geo_point"},"tag":{"type":"keyword"}}}"#,
        ),
        ("gb", r#"{"properties":{"tag":{"type":"keyword"}}}"#),
        ("gc", r#"{"properties":{"tag":{"type":"keyword"}}}"#),
    ] {
        let body = format!(r#"{{"mappings":{mapping}}}"#);
        let (st, v) = n.call("PUT", &format!("/{index}"), &body).await;
        assert_eq!(st, StatusCode::OK, "{v}");
        let doc = if index == "ga" {
            r#"{"loc":{"lat":41.0,"lon":29.0},"tag":"a"}"#
        } else {
            r#"{"tag":"b"}"#
        };
        let (st, v) = n
            .call("PUT", &format!("/{index}/_doc/1?refresh=true"), doc)
            .await;
        assert_eq!(st, StatusCode::CREATED, "{v}");
    }
}

const GEO_QUERY: &str = r#"{"query":{"geo_distance":{"distance":"1km","loc":"41,29"}}}"#;

#[tokio::test(flavor = "multi_thread")]
async fn a_failing_index_leaves_the_results_of_the_others() {
    let n = node().await;
    geo_indices(&n).await;
    let (st, v) = n.call("POST", "/ga,gb/_search", GEO_QUERY).await;
    assert_eq!(st, StatusCode::OK, "{v}");
    assert_eq!(ids(&v), ["1"], "{v}");
    assert_eq!(v["hits"]["hits"][0]["_index"], "ga");
    let shards = &v["_shards"];
    assert_eq!(shards["total"], 2, "{v}");
    assert_eq!(shards["successful"], 1, "{v}");
    assert_eq!(shards["failed"], 1, "{v}");
    let failure = &shards["failures"][0];
    assert_eq!(shards["failures"].as_array().map(Vec::len), Some(1));
    assert_eq!(failure["shard"], 0);
    assert_eq!(failure["index"], "gb");
    assert!(failure["node"].is_string(), "{failure}");
    assert_eq!(failure["reason"]["type"], "query_shard_exception");
    assert_eq!(
        failure["reason"]["reason"],
        "failed to find geo field [loc]"
    );
    assert_eq!(failure["reason"]["index"], "gb");
    assert!(failure["reason"]["index_uuid"].is_string(), "{failure}");

    // The count leaves the failing index out in the same way.
    let (st, v) = n
        .call(
            "POST",
            "/ga,gb/_count",
            r#"{"query":{"geo_distance":{"distance":"1km","loc":"41,29"}}}"#,
        )
        .await;
    assert_eq!(st, StatusCode::OK, "{v}");
    assert_eq!(v["count"], 1);
    assert_eq!(v["_shards"]["failed"], 1, "{v}");
    assert_eq!(v["_shards"]["failures"][0]["index"], "gb");
    n.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn partial_results_can_be_refused() {
    let n = node().await;
    geo_indices(&n).await;
    let (st, v) = n
        .call(
            "POST",
            "/ga,gb/_search?allow_partial_search_results=false",
            GEO_QUERY,
        )
        .await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "{v}");
    let error = &v["error"];
    assert_eq!(error["type"], "search_phase_execution_exception");
    assert_eq!(error["reason"], "Partial shards failure");
    assert_eq!(error["phase"], "query");
    assert_eq!(error["grouped"], true);
    assert_eq!(error["failed_shards"][0]["index"], "gb");
    assert_eq!(error["caused_by"]["type"], "query_shard_exception");
    n.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_search_fails_when_every_index_fails() {
    let n = node().await;
    geo_indices(&n).await;
    let (st, v) = n.call("POST", "/gb,gc/_search", GEO_QUERY).await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "{v}");
    let error = &v["error"];
    assert_eq!(error["type"], "search_phase_execution_exception");
    assert_eq!(error["reason"], "all shards failed");
    assert_eq!(error["phase"], "query");
    assert_eq!(error["grouped"], true);
    let roots = error["root_cause"].as_array().expect("root causes");
    assert_eq!(roots.len(), 2, "{v}");
    for (root, index) in roots.iter().zip(["gb", "gc"]) {
        assert_eq!(root["type"], "query_shard_exception");
        assert_eq!(root["reason"], "failed to find geo field [loc]");
        assert_eq!(root["index"], index);
        assert!(root["index_uuid"].is_string(), "{root}");
    }
    let failed = error["failed_shards"].as_array().expect("failed shards");
    assert_eq!(failed.len(), 2);
    assert_eq!(failed[1]["reason"]["index"], "gc");
    assert_eq!(error["caused_by"]["type"], "query_shard_exception");
    assert_eq!(error["caused_by"]["index"], "gb");
    assert_eq!(v["status"], 400);

    // A request that is wrong for the whole search stays what it is.
    let (st, v) = n
        .call("POST", "/ga,gb/_search", r#"{"query":{"bogus":{}}}"#)
        .await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "{v}");
    assert_ne!(v["error"]["type"], "search_phase_execution_exception");
    n.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn limits_of_one_index_fail_only_that_index() {
    let n = node().await;
    for (index, limit) in [("la", 2), ("lb", 10)] {
        let body = format!(r#"{{"settings":{{"index.max_terms_count":"{limit}"}}}}"#);
        let (st, v) = n.call("PUT", &format!("/{index}"), &body).await;
        assert_eq!(st, StatusCode::OK, "{v}");
        let (st, v) = n
            .call(
                "PUT",
                &format!("/{index}/_doc/1?refresh=true"),
                r#"{"k":"a"}"#,
            )
            .await;
        assert_eq!(st, StatusCode::CREATED, "{v}");
    }
    let body = r#"{"query":{"terms":{"k":["a","b","c"]}}}"#;
    let (st, v) = n.call("POST", "/la,lb/_search", body).await;
    assert_eq!(st, StatusCode::OK, "{v}");
    assert_eq!(v["hits"]["hits"][0]["_index"], "lb");
    let failure = &v["_shards"]["failures"][0];
    assert_eq!(failure["index"], "la");
    assert_eq!(failure["reason"]["type"], "query_shard_exception");
    assert_eq!(
        failure["reason"]["reason"],
        "failed to create query: The number of terms [3] used in the Terms Query request has \
         exceeded the allowed maximum of [2]. This maximum can be set by changing the \
         [index.max_terms_count] index level setting."
    );
    assert_eq!(
        failure["reason"]["caused_by"]["type"],
        "illegal_argument_exception"
    );
    n.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn dfs_query_then_fetch_scores_with_the_statistics_of_all_indices() {
    let n = node().await;
    let mapping = r#"{"mappings":{"properties":{"t":{"type":"text"}}}}"#;
    for (index, texts) in [
        ("sa", vec!["fox", "dog", "dog", "dog"]),
        ("sb", vec!["fox", "dog"]),
    ] {
        let (st, v) = n.call("PUT", &format!("/{index}"), mapping).await;
        assert_eq!(st, StatusCode::OK, "{v}");
        for (i, text) in texts.iter().enumerate() {
            let body = format!(r#"{{"t":"{text}"}}"#);
            let path = format!("/{index}/_doc/{i}?refresh=true");
            let (st, v) = n.call("PUT", &path, &body).await;
            assert_eq!(st, StatusCode::CREATED, "{v}");
        }
    }
    let body = r#"{"query":{"match":{"t":"fox"}}}"#;
    let scores = |v: &Value| -> Vec<f64> {
        v["hits"]["hits"]
            .as_array()
            .expect("hits")
            .iter()
            .map(|h| h["_score"].as_f64().expect("score"))
            .collect()
    };
    let (st, plain) = n.call("POST", "/sa,sb/_search", body).await;
    assert_eq!(st, StatusCode::OK, "{plain}");
    let plain = scores(&plain);
    assert_eq!(plain.len(), 2);
    assert!((plain[0] - plain[1]).abs() > 1e-6, "{plain:?}");
    let (st, dfs) = n
        .call(
            "POST",
            "/sa,sb/_search?search_type=dfs_query_then_fetch",
            body,
        )
        .await;
    assert_eq!(st, StatusCode::OK, "{dfs}");
    let dfs = scores(&dfs);
    assert_eq!(dfs.len(), 2);
    assert!((dfs[0] - dfs[1]).abs() < 1e-6, "{dfs:?}");
    let (st, v) = n
        .call("POST", "/sa,sb/_search?search_type=nope", body)
        .await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "{v}");
    assert_eq!(v["error"]["reason"], "No search type for [nope]");
    n.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn keyword_indices_take_no_part_in_the_statistics_of_a_text_field() {
    let n = node().await;
    let text = [
        "red", "red", "red", "blue", "blue", "blue", "blue", "blue", "blue", "blue", "red blue",
    ];
    let keyword = [
        "red", "red", "red", "red", "red", "green", "green", "green", "green", "blue red",
        "blue red",
    ];
    for (index, kind, values) in [("ka", "text", text), ("kb", "keyword", keyword)] {
        let mapping = format!(r#"{{"mappings":{{"properties":{{"m":{{"type":"{kind}"}}}}}}}}"#);
        let (st, v) = n.call("PUT", &format!("/{index}"), &mapping).await;
        assert_eq!(st, StatusCode::OK, "{v}");
        let bulk: String = (0..)
            .zip(values)
            .map(|(i, value)| {
                format!("{{\"index\":{{\"_id\":\"{index}{i}\"}}}}\n{{\"m\":\"{value}\"}}\n")
            })
            .collect();
        let path = format!("/{index}/_bulk?refresh=true");
        let (st, v) = n.call("POST", &path, &bulk).await;
        assert_eq!(st, StatusCode::OK, "{v}");
    }
    // Scores recorded from OpenSearch 3.10.1.
    for (query, expected) in [
        (
            json!({"match": {"m": "red"}}),
            [("ka0", 0.4616), ("ka10", 0.3325), ("kb0", 1.0)].as_slice(),
        ),
        (
            json!({"match": {"m": "red blue"}}),
            &[("ka0", 0.4616), ("ka10", 0.4494), ("ka3", 0.1623)],
        ),
        (
            json!({"match_phrase": {"m": "red blue"}}),
            &[("ka10", 0.4494)],
        ),
        // The shard of `kb` has no positions and fails, but only after the statistics.
        (json!({"span_term": {"m": "red"}}), &[("ka0", 0.4092)]),
    ] {
        let body = json!({"size": 30, "_source": false, "query": query}).to_string();
        let path = "/ka,kb/_search?search_type=dfs_query_then_fetch";
        let (st, v) = n.call("POST", path, &body).await;
        assert_eq!(st, StatusCode::OK, "{v}");
        let hits = v["hits"]["hits"].as_array().expect("hits");
        for (id, score) in expected {
            let hit = hits.iter().find(|h| h["_id"] == *id).expect(id);
            let got = hit["_score"].as_f64().expect("score");
            assert!((got - score).abs() < 1e-4, "{query} {id}: {got} vs {score}");
        }
    }
    n.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn samplers_keep_their_documents_per_index() {
    let n = node().await;
    two_indices(&n).await;
    let body = r#"{"size":0,"aggs":{
        "s":{"sampler":{"shard_size":1}},
        "d":{"diversified_sampler":{"field":"n","shard_size":1}}}}"#;
    let (st, v) = n.call("POST", "/a1,b1/_search", body).await;
    assert_eq!(st, StatusCode::OK, "{v}");
    assert_eq!(v["aggregations"]["s"]["doc_count"], 2, "{v}");
    assert_eq!(v["aggregations"]["d"]["doc_count"], 2, "{v}");
    n.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn min_doc_count_of_terms_applies_to_the_counts_of_all_indices() {
    let n = node().await;
    let mapping = r#"{"mappings":{"properties":{"k":{"type":"keyword"}}}}"#;
    for (index, keys) in [("ma", vec!["x", "y"]), ("mb", vec!["x", "z", "z"])] {
        let (st, v) = n.call("PUT", &format!("/{index}"), mapping).await;
        assert_eq!(st, StatusCode::OK, "{v}");
        for (i, key) in keys.iter().enumerate() {
            let path = format!("/{index}/_doc/{i}?refresh=true");
            let (st, v) = n.call("PUT", &path, &format!(r#"{{"k":"{key}"}}"#)).await;
            assert_eq!(st, StatusCode::CREATED, "{v}");
        }
    }
    let body = r#"{"size":0,"aggs":{"t":{"terms":{"field":"k","min_doc_count":2}}}}"#;
    let (st, v) = n.call("POST", "/ma,mb/_search", body).await;
    assert_eq!(st, StatusCode::OK, "{v}");
    let buckets: Vec<(String, i64)> = v["aggregations"]["t"]["buckets"]
        .as_array()
        .expect("buckets")
        .iter()
        .map(|b| {
            (
                b["key"].as_str().expect("key").to_owned(),
                b["doc_count"].as_i64().expect("count"),
            )
        })
        .collect();
    assert_eq!(buckets, [("x".to_owned(), 2), ("z".to_owned(), 2)], "{v}");
    n.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn sorts_and_buckets_compare_values_across_indices() {
    let n = node().await;
    two_indices(&n).await;
    // The scaling factors differ, so the stored numbers are not comparable.
    let body = json!({"size": 20, "sort": [{"sf": "desc"}], "_source": false}).to_string();
    let (st, v) = n.call("POST", "/a1,b1/_search", &body).await;
    assert_eq!(st, StatusCode::OK, "{v}");
    assert_eq!(
        ids(&v),
        ["9", "8", "7", "6", "5", "4", "3", "2", "1", "0"],
        "{v}"
    );
    // A constant keyword sorts and counts by its value.
    let body =
        json!({"size": 20, "sort": [{"ck": "desc"}, {"n": "asc"}], "_source": false}).to_string();
    let (st, v) = n.call("POST", "/a1,b1/_search", &body).await;
    assert_eq!(st, StatusCode::OK, "{v}");
    assert_eq!(v["hits"]["hits"][0]["sort"][0], "Y", "{v}");
    assert_eq!(
        ids(&v),
        ["5", "6", "7", "8", "9", "0", "1", "2", "3", "4"],
        "{v}"
    );
    let body = r#"{"size":0,"aggs":{"c":{"terms":{"field":"ck"}}}}"#;
    let (st, v) = n.call("POST", "/a1,b1/_search", body).await;
    assert_eq!(st, StatusCode::OK, "{v}");
    assert_eq!(
        v["aggregations"]["c"]["buckets"],
        json!([{"key": "X", "doc_count": 5}, {"key": "Y", "doc_count": 5}]),
        "{v}"
    );
    n.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn an_invalid_ip_term_fails_on_every_index() {
    let n = node().await;
    for index in ["ip1", "ip2"] {
        let mapping = r#"{"mappings":{"properties":{"ip":{"type":"ip"}}}}"#;
        let (st, v) = n.call("PUT", &format!("/{index}"), mapping).await;
        assert_eq!(st, StatusCode::OK, "{v}");
    }
    let body = r#"{"query":{"term":{"ip":"zz"}}}"#;
    let (st, v) = n.call("POST", "/ip1,ip2/_search", body).await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "{v}");
    assert_eq!(
        v["error"]["root_cause"][0]["reason"],
        "failed to create query: 'zz' is not an IP string literal.",
        "{v}"
    );
    n.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn the_date_format_of_a_range_replaces_the_format_of_the_field() {
    let n = node().await;
    let mapping = r#"{"mappings":{"properties":{"d":{"type":"date","format":"dd/MM/yyyy"}}}}"#;
    let (st, v) = n.call("PUT", "/dates", mapping).await;
    assert_eq!(st, StatusCode::OK, "{v}");
    let bulk = "{\"index\":{\"_id\":\"1\"}}\n{\"d\":\"05/01/2024\"}\n\
                {\"index\":{\"_id\":\"2\"}}\n{\"d\":\"20/01/2024\"}\n";
    let (st, v) = n.call("POST", "/dates/_bulk?refresh=true", bulk).await;
    assert_eq!(st, StatusCode::OK, "{v}");

    let range = |gte: &str, format: &str| {
        json!({"query": {"range": {"d": {"gte": gte, "format": format}}}}).to_string()
    };
    let (st, v) = n
        .call("POST", "/dates/_search", &range("2024-01-10", "yyyy-MM-dd"))
        .await;
    assert_eq!(st, StatusCode::OK, "{v}");
    assert_eq!(ids(&v), ["2"], "{v}");
    let (st, v) = n
        .call("POST", "/dates/_search", &range("05/01/2024", "yyyy-MM-dd"))
        .await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "{v}");
    let (st, v) = n
        .call("POST", "/dates/_search", &range("05/01/2024", "nope"))
        .await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "{v}");
    assert_eq!(
        v["error"]["reason"], "Invalid format: [nope]: Unknown pattern letter: o",
        "{v}"
    );
    n.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn terms_set_takes_stored_scripts_and_needs_exactly_one_minimum() {
    let n = node().await;
    let (st, v) = n
        .call(
            "PUT",
            "/_scripts/need",
            r#"{"script":{"lang":"painless","source":"params.k"}}"#,
        )
        .await;
    assert_eq!(st, StatusCode::OK, "{v}");
    let mapping =
        r#"{"mappings":{"properties":{"tags":{"type":"keyword"},"req":{"type":"integer"}}}}"#;
    let (st, v) = n.call("PUT", "/ts", mapping).await;
    assert_eq!(st, StatusCode::OK, "{v}");
    let bulk = "{\"index\":{\"_id\":\"1\"}}\n{\"tags\":[\"a\",\"b\"],\"req\":1}\n\
                {\"index\":{\"_id\":\"2\"}}\n{\"tags\":[\"a\"],\"req\":1}\n\
                {\"index\":{\"_id\":\"3\"}}\n{\"tags\":[\"a\",\"b\",\"c\"],\"req\":3}\n\
                {\"index\":{\"_id\":\"4\"}}\n{\"tags\":[\"c\",\"x\"],\"req\":1}\n";
    let (st, v) = n.call("POST", "/ts/_bulk?refresh=true", bulk).await;
    assert_eq!(st, StatusCode::OK, "{v}");

    let search = |set: Value| {
        json!({"sort": [{"req": "asc"}, "_id"], "_source": false, "query": {"terms_set": {"tags": set}}})
            .to_string()
    };
    let terms = json!(["a", "b", "c"]);
    let (st, v) = n
        .call(
            "POST",
            "/ts/_search",
            &search(json!({"terms": terms, "minimum_should_match_script": {"id": "need", "params": {"k": 2}}})),
        )
        .await;
    assert_eq!(st, StatusCode::OK, "{v}");
    assert_eq!(ids(&v), ["1", "3"], "{v}");

    let (st, v) = n
        .call(
            "POST",
            "/ts/_search",
            &search(json!({"terms": terms, "minimum_should_match_field": "req", "minimum_should_match_script": {"source": "1"}})),
        )
        .await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "{v}");
    assert_eq!(
        v["error"]["reason"],
        "A field has already been specified. Cannot specify both a field and script",
        "{v}"
    );

    let (st, v) = n
        .call("POST", "/ts/_search", &search(json!({"terms": terms})))
        .await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "{v}");
    assert_eq!(
        v["error"]["root_cause"][0]["reason"],
        "failed to create query: No minimum should match has been specified",
        "{v}"
    );
    n.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn fuzzy_terms_share_the_statistics_of_all_indices() {
    let n = node().await;
    let docs = [
        (
            "fa",
            [
                ("1", "quick brown fox"),
                ("2", "quick red fox"),
                ("3", "slow brown dog"),
                ("4", "quack duck"),
            ],
        ),
        (
            "fb",
            [
                ("11", "quick quack"),
                ("12", "lazy dog"),
                ("13", "quake zone"),
                ("14", "quick"),
            ],
        ),
    ];
    for (index, entries) in docs {
        let mapping = r#"{"settings":{"number_of_shards":1},"mappings":{"properties":{"t":{"type":"text"}}}}"#;
        let (st, v) = n.call("PUT", &format!("/{index}"), mapping).await;
        assert_eq!(st, StatusCode::OK, "{v}");
        let mut bulk = String::new();
        for (id, text) in entries {
            bulk.push_str(&format!(
                "{{\"index\":{{\"_id\":\"{id}\"}}}}\n{{\"t\":\"{text}\"}}\n"
            ));
        }
        let (st, v) = n
            .call("POST", &format!("/{index}/_bulk?refresh=true"), &bulk)
            .await;
        assert_eq!(st, StatusCode::OK, "{v}");
    }
    let body = json!({"_source": false, "sort": ["_score", {"_id": "asc"}], "track_scores": true,
        "query": {"match": {"t": {"query": "quack", "fuzziness": 1}}}})
    .to_string();
    let (st, v) = n
        .call(
            "POST",
            "/fa,fb/_search?search_type=dfs_query_then_fetch",
            &body,
        )
        .await;
    assert_eq!(st, StatusCode::OK, "{v}");
    // Scores recorded from OpenSearch 3.10.1.
    let expected = [
        ("11", 0.594_126_1),
        ("4", 0.330_070_08),
        ("14", 0.326_186_9),
        ("1", 0.221_807_12),
        ("2", 0.221_807_12),
    ];
    let hits = v["hits"]["hits"].as_array().expect("hits");
    assert_eq!(hits.len(), expected.len(), "{v}");
    for (hit, (id, score)) in hits.iter().zip(expected) {
        assert_eq!(hit["_id"], id, "{v}");
        let got = hit["_score"].as_f64().expect("score");
        assert!((got - score).abs() < 1e-6, "{id}: {got} vs {score}");
    }

    // A fractional or large fuzziness is cut to an edit distance of at most 2.
    for fuzziness in [json!(1.5), json!(3)] {
        let body = json!({"_source": false, "query": {"match": {"t": {"query": "quikc", "fuzziness": fuzziness}}}})
            .to_string();
        let (st, v) = n.call("POST", "/fa/_search", &body).await;
        assert_eq!(st, StatusCode::OK, "{v}");
    }
    n.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn text_that_is_no_value_of_the_field_fails_the_query() {
    let n = node().await;
    let mapping = r#"{"mappings":{"properties":{"n":{"type":"integer"},"b":{"type":"boolean"},
        "ip":{"type":"ip"}}}}"#;
    let (st, v) = n.call("PUT", "/typed", mapping).await;
    assert_eq!(st, StatusCode::OK, "{v}");
    // Messages recorded from OpenSearch 3.10.1.
    let cases = [
        (
            json!({"term": {"n": "zzz"}}),
            "failed to create query: For input string: \"zzz\"",
        ),
        (
            json!({"match": {"n": "zzz"}}),
            "failed to create query: For input string: \"zzz\"",
        ),
        (
            json!({"terms": {"n": ["1", "zzz"]}}),
            "failed to create query: For input string: \"zzz\"",
        ),
        (
            json!({"match_phrase": {"b": "zzz"}}),
            "failed to create query: Can't parse boolean value [zzz], expected [true] or [false]",
        ),
        (
            json!({"match": {"ip": "zzz"}}),
            "failed to create query: 'zzz' is not an IP string literal.",
        ),
    ];
    for (query, reason) in cases {
        let body = json!({"query": query}).to_string();
        let (st, v) = n.call("POST", "/typed/_search", &body).await;
        assert_eq!(st, StatusCode::BAD_REQUEST, "{v}");
        assert_eq!(v["error"]["root_cause"][0]["type"], "query_shard_exception");
        assert_eq!(v["error"]["root_cause"][0]["reason"], reason, "{v}");
    }
    // A lenient match leaves the field out instead.
    let body = r#"{"query":{"match":{"n":{"query":"zzz","lenient":true}}}}"#;
    let (st, v) = n.call("POST", "/typed/_search", body).await;
    assert_eq!(st, StatusCode::OK, "{v}");
    assert_eq!(v["hits"]["total"]["value"], 0);
    n.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_boolean_similarity_scores_phrases_with_the_boost_alone() {
    let n = node().await;
    for (index, similarity) in [("sim_bm25", "BM25"), ("sim_bool", "boolean")] {
        let mapping = format!(
            r#"{{"settings":{{"number_of_shards":1}},"mappings":{{"properties":{{"t":{{"type":"text","similarity":"{similarity}"}}}}}}}}"#
        );
        let (st, v) = n.call("PUT", &format!("/{index}"), &mapping).await;
        assert_eq!(st, StatusCode::OK, "{v}");
        let bulk = "{\"index\":{\"_id\":\"1\"}}\n{\"t\":\"delta delta\"}\n{\"index\":{\"_id\":\"2\"}}\n{\"t\":\"alpha beta\"}\n";
        let (st, v) = n
            .call("POST", &format!("/{index}/_bulk?refresh=true"), bulk)
            .await;
        assert_eq!(st, StatusCode::OK, "{v}");
    }
    for search_type in ["query_then_fetch", "dfs_query_then_fetch"] {
        let body = r#"{"query":{"match_phrase":{"t":"delta delta"}},"_source":false}"#;
        let path = format!("/sim_bm25,sim_bool/_search?search_type={search_type}");
        let (st, v) = n.call("POST", &path, body).await;
        assert_eq!(st, StatusCode::OK, "{v}");
        for hit in v["hits"]["hits"].as_array().expect("hits") {
            if hit["_index"] == "sim_bool" {
                assert_eq!(hit["_score"], 1.0, "{search_type}: {v}");
            }
        }
        assert_eq!(v["hits"]["total"]["value"], 2, "{v}");
    }
    n.shutdown().await;
}

#[tokio::test]
async fn every_top_hit_names_its_index_and_shows_its_own_document() {
    let n = node().await;
    let mappings = r#"{"settings":{"number_of_shards":1},"mappings":{"properties":{
        "n":{"type":"integer"},"who":{"type":"text","fields":{"raw":{"type":"keyword"}}},
        "c":{"type":"nested","properties":{"v":{"type":"integer"}}}}}}"#;
    for (name, who, rank) in [("th1", "first", 1), ("th2", "second", 2)] {
        let (st, v) = n.call("PUT", &format!("/{name}"), mappings).await;
        assert_eq!(st, StatusCode::OK, "{v}");
        // The same `_id` in both indices; only the second document is routed.
        let routing = if rank == 2 { "&routing=k" } else { "" };
        let doc = json!({"n": rank, "who": who, "c": [{"v": rank}]}).to_string();
        let path = format!("/{name}/_doc/1?refresh=true{routing}");
        let (st, v) = n.call("PUT", &path, &doc).await;
        assert_eq!(st, StatusCode::CREATED, "{v}");
    }
    let body = json!({"size": 0, "query": {"match": {"who": "first second"}}, "aggs": {
        "t": {"top_hits": {"sort": [{"n": "asc"}], "fields": ["who.raw"],
            "script_fields": {"ten": {"script": "doc['n'].value * 10"}},
            "highlight": {"fields": {"who": {}}}}},
        "c": {"nested": {"path": "c"}, "aggs": {"t": {"top_hits": {
            "sort": [{"c.v": "asc"}], "stored_fields": "_none_"}}}}
    }});
    let (st, out) = n.call("POST", "/th1,th2/_search", &body.to_string()).await;
    assert_eq!(st, StatusCode::OK, "{out}");
    let hits = &out["aggregations"]["t"]["hits"]["hits"];
    for (hit, (index, who, ten)) in [("th1", "first", 10), ("th2", "second", 20)]
        .into_iter()
        .enumerate()
        .map(|(i, expected)| (&hits[i], expected))
    {
        assert_eq!(hit["_index"], index, "{hits}");
        assert_eq!(hit["fields"]["who.raw"], json!([who]), "{hits}");
        assert_eq!(hit["fields"]["ten"], json!([ten]), "{hits}");
        assert_eq!(
            hit["highlight"]["who"],
            json!([format!("<em>{who}</em>")]),
            "{hits}"
        );
    }
    assert_eq!(hits[0].get("_routing"), None, "{hits}");
    assert_eq!(hits[1]["_routing"], "k", "{hits}");
    let nested = &out["aggregations"]["c"]["t"]["hits"]["hits"];
    assert_eq!(nested[1]["_index"], "th2", "{nested}");
    assert_eq!(nested[1]["_id"], "1", "{nested}");
    assert_eq!(nested[1].get("_routing"), None, "{nested}");
    n.shutdown().await;
}
