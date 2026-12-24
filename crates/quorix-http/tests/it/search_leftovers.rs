//! HTTP integration tests for search parity leftovers against OpenSearch 3.10.1.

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

async fn bulk(n: &Node, index: &str, docs: &[(&str, Value)]) {
    let mut body = String::new();
    for (id, src) in docs {
        body.push_str(&format!(
            "{{\"index\":{{\"_index\":\"{index}\",\"_id\":\"{id}\"}}}}\n{src}\n"
        ));
    }
    let (status, reply) = n.call("POST", "/_bulk?refresh=true", &body).await;
    assert_eq!(status, StatusCode::OK, "bulk: {reply}");
    assert_eq!(reply["errors"], false, "bulk: {reply}");
}

async fn put(n: &Node, index: &str, body: Value) {
    let (status, reply) = n.call("PUT", &format!("/{index}"), &body.to_string()).await;
    assert_eq!(status, StatusCode::OK, "create {index}: {reply}");
}

async fn search(n: &Node, path: &str, body: Value) -> (StatusCode, Value) {
    n.call("POST", path, &body.to_string()).await
}

#[tokio::test(flavor = "multi_thread")]
async fn can_match_skips_disjoint_indices_and_respects_aggs() {
    let n = node().await;
    let mapping = |kind: &str| {
        json!({
            "settings": {"number_of_shards": 1, "number_of_replicas": 0},
            "mappings": {
                "properties": {
                    "kind": {"type": "constant_keyword", "value": kind},
                    "ts": {"type": "date"}
                }
            }
        })
    };
    put(&n, "cm_a", mapping("alpha")).await;
    put(&n, "cm_b", mapping("beta")).await;
    bulk(&n, "cm_a", &[("1", json!({"ts": "2024-01-10"}))]).await;
    bulk(&n, "cm_b", &[("2", json!({"ts": "2025-01-10"}))]).await;

    // Constant keyword mismatch skips one index.
    let (status, reply) = search(
        &n,
        "/cm_a,cm_b/_search?pre_filter_shard_size=1",
        json!({"query": {"term": {"kind": "alpha"}}}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{reply}");
    assert_eq!(reply["_shards"]["total"], 2);
    assert_eq!(reply["_shards"]["skipped"], 1);
    assert_eq!(reply["hits"]["total"]["value"], 1);

    // Date range mismatch skips one index.
    let (status, reply) = search(
        &n,
        "/cm_a,cm_b/_search?pre_filter_shard_size=1",
        json!({"query": {"range": {"ts": {"gte": "2025-01-01"}}}}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{reply}");
    assert_eq!(reply["_shards"]["skipped"], 1);
    assert_eq!(reply["hits"]["total"]["value"], 1);

    // `global` agg prevents skipping.
    let (status, reply) = search(
        &n,
        "/cm_a,cm_b/_search?pre_filter_shard_size=1",
        json!({
            "size": 0,
            "query": {"term": {"kind": "alpha"}},
            "aggs": {"all": {"global": {}}}
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{reply}");
    assert_eq!(reply["_shards"]["skipped"], 0);
    assert_eq!(reply["aggregations"]["all"]["doc_count"], 2);

    // All disjoint keeps one shard so the empty result is returned.
    let (status, reply) = search(
        &n,
        "/cm_a,cm_b/_search?pre_filter_shard_size=1",
        json!({"query": {"term": {"kind": "gamma"}}}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{reply}");
    assert_eq!(reply["_shards"]["skipped"], 1);
    assert_eq!(reply["hits"]["total"]["value"], 0);

    n.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn can_match_keeps_indices_whose_values_the_statistics_do_not_show() {
    let n = node().await;
    for index in ["ck_a", "ck_b"] {
        put(
            &n,
            index,
            json!({
                "settings": {"number_of_shards": 1, "number_of_replicas": 0},
                "mappings": {
                    "properties": {
                        "n": {"type": "long"},
                        "ts": {"type": "date"},
                        "flat": {"type": "flat_object"}
                    },
                    "derived": {
                        "twice": {"type": "long", "script": "emit(doc['n'].value * 2)"}
                    }
                }
            }),
        )
        .await;
    }
    bulk(
        &n,
        "ck_a",
        &[("1", json!({"n": 1, "ts": "2024-01-10", "flat": {"k": "b"}}))],
    )
    .await;
    // The second document has no date.
    bulk(
        &n,
        "ck_b",
        &[
            ("2", json!({"n": 2, "ts": "2024-01-11", "flat": {"k": "c"}})),
            ("3", json!({"n": 3, "flat": {"k": "d"}})),
        ],
    )
    .await;
    for (query, total) in [
        (json!({"range": {"twice": {"gte": 2}}}), 3),
        (json!({"range": {"flat.k": {"gte": "a"}}}), 3),
        (json!({"range": {"_seq_no": {"gte": 0}}}), 3),
        (json!({"range": {"n": {"gte": 1}}}), 3),
        (json!({"range": {"ts": {"gte": "2024-01-11"}}}), 1),
    ] {
        let (status, reply) = search(
            &n,
            "/ck_a,ck_b/_search?pre_filter_shard_size=1",
            json!({"query": query}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{query}: {reply}");
        assert_eq!(reply["hits"]["total"]["value"], total, "{query}: {reply}");
    }

    // A document without the sort value comes after every date, also after a late cursor.
    let (status, reply) = search(
        &n,
        "/ck_a,ck_b/_search?pre_filter_shard_size=1",
        json!({"track_total_hits": false, "sort": [{"ts": "asc"}],
               "search_after": [1_800_000_000_000_i64]}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{reply}");
    assert_eq!(reply["hits"]["hits"][0]["_id"], "3", "{reply}");
    n.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn exists_wildcard_and_object_with_constant_keyword() {
    let n = node().await;
    put(
        &n,
        "ex1",
        json!({
            "settings": {"number_of_replicas": 0},
            "mappings": {
                "properties": {
                    "meta": {
                        "properties": {
                            "tag": {"type": "constant_keyword", "value": "v1"}
                        }
                    },
                    "note": {"type": "keyword"}
                }
            }
        }),
    )
    .await;
    bulk(&n, "ex1", &[("1", json!({"note": "hi"})), ("2", json!({}))]).await;

    let (status, reply) = search(
        &n,
        "/ex1/_search",
        json!({"query": {"exists": {"field": "meta"}}}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{reply}");
    assert_eq!(reply["hits"]["total"]["value"], 2);

    let (status, reply) = search(
        &n,
        "/ex1/_search",
        json!({"query": {"exists": {"field": "no*"}}}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{reply}");
    assert_eq!(reply["hits"]["total"]["value"], 1);

    n.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn constant_keyword_regexp_and_script_doc_access() {
    let n = node().await;
    put(
        &n,
        "ck1",
        json!({
            "settings": {"number_of_replicas": 0},
            "mappings": {
                "properties": {
                    "env": {"type": "constant_keyword", "value": "prod"}
                }
            }
        }),
    )
    .await;
    bulk(&n, "ck1", &[("1", json!({}))]).await;

    let (status, reply) = search(
        &n,
        "/ck1/_search",
        json!({"query": {"regexp": {"env": "pr.*"}}}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{reply}");
    assert_eq!(reply["hits"]["total"]["value"], 1);

    let (status, reply) = search(
        &n,
        "/ck1/_search",
        json!({"query": {"regexp": {"env": "dev.*"}}}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{reply}");
    assert_eq!(reply["hits"]["total"]["value"], 0);

    let (status, reply) = search(
        &n,
        "/ck1/_search",
        json!({
            "script_fields": {
                "e": {"script": {"source": "doc['env'].value"}}
            }
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{reply}");
    assert_eq!(reply["hits"]["hits"][0]["fields"]["e"][0], "prod");

    n.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn query_string_normalizer_and_sqs_date_alias() {
    let n = node().await;
    put(
        &n,
        "qs1",
        json!({
            "settings": {
                "number_of_replicas": 0,
                "analysis": {
                    "normalizer": {
                        "lower": {"type": "custom", "filter": ["lowercase"]}
                    }
                }
            },
            "mappings": {
                "properties": {
                    "code": {"type": "keyword", "normalizer": "lower"},
                    "ts": {"type": "date"},
                    "ts_alias": {"type": "alias", "path": "ts"}
                }
            }
        }),
    )
    .await;
    bulk(
        &n,
        "qs1",
        &[("1", json!({"code": "Alpha", "ts": "2024-06-15"}))],
    )
    .await;

    for expr in [
        "code:ALP*",
        "code:AL?HA",
        "code:ALPH~1",
        "code:[AA TO AZ]",
        "code:/ALP.*/",
    ] {
        let (status, reply) = search(
            &n,
            "/qs1/_search",
            json!({"query": {"query_string": {"query": expr}}}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{expr}: {reply}");
        assert_eq!(reply["hits"]["total"]["value"], 1, "{expr}: {reply}");
    }

    let (status, reply) = search(
        &n,
        "/qs1/_search",
        json!({
            "query": {
                "simple_query_string": {
                    "query": "2024-06-15",
                    "fields": ["ts_alias"]
                }
            }
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{reply}");
    assert_eq!(reply["hits"]["total"]["value"], 1);

    n.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn multi_match_slop_max_score_and_rank_feature() {
    let n = node().await;
    put(
        &n,
        "rf1",
        json!({
            "settings": {"number_of_replicas": 0},
            "mappings": {
                "properties": {
                    "title": {"type": "text"},
                    "body": {"type": "text"},
                    "rank": {"type": "rank_feature"}
                }
            }
        }),
    )
    .await;
    bulk(
        &n,
        "rf1",
        &[("1", json!({"title": "foo", "body": "foo", "rank": 2.0}))],
    )
    .await;

    // `match_phrase` rejects slop above i32::MAX.
    let (status, _) = search(
        &n,
        "/rf1/_search",
        json!({"query": {"match_phrase": {"title": {"query": "foo", "slop": 2147483648_i64}}}}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);

    // `size: 0` returns null `max_score`.
    let (status, reply) = search(
        &n,
        "/rf1/_search",
        json!({"size": 0, "query": {"match_all": {}}}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{reply}");
    assert!(reply["hits"]["max_score"].is_null(), "{reply}");

    // Sorting and aggregating on `rank_feature` fail with 400.
    let (status, reply) = search(&n, "/rf1/_search", json!({"sort": ["rank"]})).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{reply}");
    assert!(
        reply["error"]["root_cause"][0]["reason"]
            .as_str()
            .is_some_and(|r| r.contains("do not support sorting, scripting or aggregating")),
        "{reply}"
    );

    let (status, reply) = search(
        &n,
        "/rf1/_search",
        json!({"size": 0, "aggs": {"r": {"terms": {"field": "rank"}}}}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{reply}");

    // `multi_match` `most_fields` uses `tie_breaker`.
    let (status, reply_zero) = search(
        &n,
        "/rf1/_search",
        json!({
            "query": {
                "multi_match": {
                    "query": "foo",
                    "type": "most_fields",
                    "fields": ["title", "body"],
                    "tie_breaker": 0.0
                }
            }
        }),
    )
    .await;
    let (status_one, reply_one) = search(
        &n,
        "/rf1/_search",
        json!({
            "query": {
                "multi_match": {
                    "query": "foo",
                    "type": "most_fields",
                    "fields": ["title", "body"],
                    "tie_breaker": 1.0
                }
            }
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(status_one, StatusCode::OK);
    let s0 = reply_zero["hits"]["hits"][0]["_score"].as_f64().unwrap();
    let s1 = reply_one["hits"]["hits"][0]["_score"].as_f64().unwrap();
    assert!(s1 > s0, "tie_breaker=1.0 ({s1}) should exceed 0.0 ({s0})");

    n.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn by_query_and_reindex_validation() {
    let n = node().await;
    put(&n, "bq_src", json!({"settings": {"number_of_replicas": 0}})).await;
    bulk(&n, "bq_src", &[("1", json!({"a": 1}))]).await;

    let (status, reply) = n
        .call(
            "POST",
            "/bq_src/_delete_by_query",
            &json!({"max_docs": 0, "query": {"match_all": {}}}).to_string(),
        )
        .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{reply}");
    assert_eq!(reply["error"]["type"], "illegal_argument_exception");

    let (status, reply) = n
        .call(
            "POST",
            "/bq_src/_update_by_query?slices=5",
            &json!({"max_docs": 2, "query": {"match_all": {}}}).to_string(),
        )
        .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{reply}");
    assert_eq!(reply["error"]["type"], "illegal_argument_exception");

    let (status, reply) = n
        .call(
            "POST",
            "/_reindex?scroll_size=10",
            &json!({"source": {"index": "bq_src"}, "dest": {"index": "bq_dst"}}).to_string(),
        )
        .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{reply}");
    assert_eq!(reply["error"]["type"], "illegal_argument_exception");

    let (status, reply) = n
        .call(
            "POST",
            "/_reindex",
            &json!({"source": {"index": "bq_src", "size": 0}, "dest": {"index": "bq_dst"}})
                .to_string(),
        )
        .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{reply}");

    n.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn sort_numeric_type_missing_precision_and_search_after() {
    let n = node().await;
    put(
        &n,
        "nt1",
        json!({
            "settings": {"number_of_replicas": 0},
            "mappings": {
                "properties": {
                    "sf": {"type": "scaled_float", "scaling_factor": 100},
                    "i": {"type": "integer"},
                    "f": {"type": "float"},
                    "hf": {"type": "half_float"}
                }
            }
        }),
    )
    .await;
    bulk(
        &n,
        "nt1",
        &[
            ("1", json!({"sf": 0.9, "i": 10, "f": 1.9, "hf": 1.9})),
            ("2", json!({})),
            ("3", json!({"sf": 1.2, "i": 20, "f": 2.5, "hf": 2.5})),
        ],
    )
    .await;

    // `scaled_float` with `numeric_type: double` and `missing: 1` sorts between 0.9 and 1.2.
    let (status, reply) = search(
        &n,
        "/nt1/_search",
        json!({
            "sort": [{"sf": {"order": "asc", "numeric_type": "double", "missing": 1}}, "_id"]
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{reply}");
    let ids: Vec<&str> = reply["hits"]["hits"]
        .as_array()
        .unwrap()
        .iter()
        .map(|h| h["_id"].as_str().unwrap())
        .collect();
    assert_eq!(ids, vec!["1", "2", "3"]);
    assert_eq!(reply["hits"]["hits"][1]["sort"][0], json!(1.0));

    // `search_after` with the shown value continues at doc 3.
    let (status, after) = search(
        &n,
        "/nt1/_search",
        json!({
            "sort": [{"sf": {"order": "asc", "numeric_type": "double", "missing": 1}}, "_id"],
            "search_after": reply["hits"]["hits"][1]["sort"]
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{after}");
    assert_eq!(after["hits"]["hits"][0]["_id"], "3");

    // `integer` with `numeric_type: long` shows i64::MAX for missing.
    let (status, reply) = search(
        &n,
        "/nt1/_search",
        json!({"sort": [{"i": {"order": "asc", "numeric_type": "long"}}]}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{reply}");
    assert_eq!(
        reply["hits"]["hits"][2]["sort"][0].to_string(),
        "9223372036854775807"
    );

    // `float` with `numeric_type: double` keeps f32-widened-to-f64 precision.
    let (status, reply) = search(
        &n,
        "/nt1/_search",
        json!({"sort": [{"f": {"order": "asc", "numeric_type": "double"}}]}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{reply}");
    assert_eq!(
        reply["hits"]["hits"][0]["sort"][0].as_f64().unwrap(),
        f64::from(1.9_f32)
    );

    // `numeric_type: date_nanos` on non-date field returns 400 with OpenSearch message.
    let (status, reply) = search(
        &n,
        "/nt1/_search",
        json!({"sort": [{"i": {"numeric_type": "date_nanos"}}]}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{reply}");
    assert_eq!(
        reply["error"]["root_cause"][0]["reason"],
        "trying to convert a known date time formatter to a nanosecond one, wrong field used?"
    );

    n.shutdown().await;
}

/// Segments of every field type merge, and queries find the same documents afterwards.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn segments_with_every_field_type_merge() {
    let n = node().await;
    let range = |gte: Value, lte: Value| json!({"gte": gte, "lte": lte});
    // Type, extra mapping parameters, the values of two documents, a query that finds the first.
    let cases: Vec<(&str, Value, Value, Value, Value)> = vec![
        (
            "ip",
            json!({}),
            json!("10.0.0.1"),
            json!("192.168.1.9"),
            json!({"term": {"f": "10.0.0.0/8"}}),
        ),
        (
            "ip",
            json!({}),
            json!("2001:db8::1"),
            json!("10.0.0.1"),
            json!({"term": {"f": "2001:db8::/32"}}),
        ),
        (
            "geo_point",
            json!({}),
            json!({"lat": 41.0, "lon": 29.0}),
            json!({"lat": -33.0, "lon": 151.0}),
            json!({"geo_distance": {"distance": "10km", "f": {"lat": 41.0, "lon": 29.0}}}),
        ),
        (
            "geo_shape",
            json!({}),
            json!("POINT (10 10)"),
            json!("POLYGON ((50 50, 52 50, 52 52, 50 52, 50 50))"),
            json!({"geo_shape": {"f": {"shape": {"type": "envelope", "coordinates": [[9.0, 11.0], [11.0, 9.0]]}}}}),
        ),
        (
            "text",
            json!({}),
            json!("red fox"),
            json!("blue bird"),
            json!({"match": {"f": "fox"}}),
        ),
        (
            "keyword",
            json!({}),
            json!("a"),
            json!("b"),
            json!({"term": {"f": "a"}}),
        ),
        (
            "wildcard",
            json!({}),
            json!("alpha"),
            json!("beta"),
            json!({"wildcard": {"f": "al*"}}),
        ),
        (
            "long",
            json!({}),
            json!(1),
            json!(100),
            json!({"range": {"f": {"lt": 5}}}),
        ),
        (
            "unsigned_long",
            json!({}),
            json!(1),
            json!(100),
            json!({"range": {"f": {"lt": 5}}}),
        ),
        (
            "double",
            json!({}),
            json!(1.5),
            json!(100.5),
            json!({"range": {"f": {"lt": 5}}}),
        ),
        (
            "half_float",
            json!({}),
            json!(1.5),
            json!(100.5),
            json!({"range": {"f": {"lt": 5}}}),
        ),
        (
            "scaled_float",
            json!({"scaling_factor": 100}),
            json!(1.5),
            json!(100.5),
            json!({"range": {"f": {"lt": 5}}}),
        ),
        (
            "boolean",
            json!({}),
            json!(true),
            json!(false),
            json!({"term": {"f": true}}),
        ),
        (
            "date",
            json!({}),
            json!("2026-01-01"),
            json!("2027-01-01"),
            json!({"range": {"f": {"lt": "2026-06-01"}}}),
        ),
        (
            "date_nanos",
            json!({}),
            json!("2026-01-01T00:00:00.000000001Z"),
            json!("2027-01-01T00:00:00Z"),
            json!({"range": {"f": {"lt": "2026-06-01"}}}),
        ),
        (
            "integer_range",
            json!({}),
            range(json!(1), json!(5)),
            range(json!(50), json!(60)),
            json!({"term": {"f": 3}}),
        ),
        (
            "date_range",
            json!({}),
            range(json!("2026-01-01"), json!("2026-02-01")),
            range(json!("2027-01-01"), json!("2027-02-01")),
            json!({"range": {"f": {"lt": "2026-06-01"}}}),
        ),
        (
            "ip_range",
            json!({}),
            json!("10.0.0.0/8"),
            json!("192.168.0.0/16"),
            json!({"term": {"f": "10.1.1.1"}}),
        ),
        (
            "flat_object",
            json!({}),
            json!({"k": "x"}),
            json!({"k": "y"}),
            json!({"term": {"f.k": "x"}}),
        ),
        (
            "knn_vector",
            json!({"dimension": 2}),
            json!([1.0, 1.0]),
            json!([90.0, 90.0]),
            json!({"knn": {"f": {"vector": [1.0, 1.0], "k": 1}}}),
        ),
    ];
    for (i, (kind, extra, first, second, query)) in cases.into_iter().enumerate() {
        let index = format!("m{i}");
        let mut field = json!({"type": kind});
        for (key, value) in extra.as_object().expect("parameters") {
            field[key] = value.clone();
        }
        put(
            &n,
            &index,
            json!({
                "settings": {"number_of_shards": 1, "number_of_replicas": 0, "index.knn": kind == "knn_vector"},
                "mappings": {"properties": {"f": field}}
            }),
        )
        .await;
        // Every bulk request is one segment; document 1 is written twice, so one copy is deleted.
        bulk(&n, &index, &[("1", json!({"f": second.clone()}))]).await;
        bulk(&n, &index, &[("1", json!({"f": first}))]).await;
        bulk(&n, &index, &[("2", json!({"f": second})), ("3", json!({}))]).await;

        let path = format!("/{index}/_forcemerge?max_num_segments=1");
        let (status, reply) = n.call("POST", &path, "").await;
        assert_eq!(status, StatusCode::OK, "{kind}: {reply}");
        let (_, rows) = n
            .call("GET", &format!("/_cat/segments/{index}?format=json"), "")
            .await;
        assert_eq!(rows.as_array().map(Vec::len), Some(1), "{kind}: {rows}");
        let body = json!({"query": query}).to_string();
        let (status, reply) = n.call("POST", &format!("/{index}/_search"), &body).await;
        assert_eq!(status, StatusCode::OK, "{kind}: {reply}");
        let ids: Vec<&str> = reply["hits"]["hits"]
            .as_array()
            .expect("hits")
            .iter()
            .filter_map(|h| h["_id"].as_str())
            .collect();
        assert_eq!(ids, ["1"], "{kind}: {reply}");
    }
    n.shutdown().await;
}
