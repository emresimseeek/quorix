//! End-to-end HTTP tests for shard-level k-NN query rewriting (issue #196).
//!
//! Verifies multi-segment shards, multi-shard local indices, deleted documents, nested parent
//! capping (direct and `nested -> bool -> knn`), consistency across `_search`, `_count`, and
//! aggregations, and `explain` / `_explain` / `hybrid` / `rescore` agreement.

#![deny(unsafe_code)]
#![cfg(not(miri))]

use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::pin::pin;
use std::sync::Arc;
use std::time::Duration;

use hyper::body::{Body, Bytes, Incoming};
use hyper::header::{CONTENT_TYPE, HeaderValue};
use hyper::{Method, Request, StatusCode};
use hyper_util::rt::TokioIo;
use quorix_common::{BreakerLimits, CircuitBreakerRegistry};
use quorix_http::{
    FullBytesBody, HttpServerConfig, NodeHandshakeInfo, QuorixHttpServer, ServerHandle,
    SingleNodeEngine, UnifiedHttpHandler,
};
use serde_json::{Value, json};
use tokio::net::TcpStream;

async fn read_body(body: Incoming) -> Bytes {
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
    _engine: Arc<SingleNodeEngine>,
    _handle: ServerHandle,
}

impl Node {
    async fn start() -> Self {
        let engine = quorix_http::new_engine().expect("engine");
        let handler = Arc::new(UnifiedHttpHandler::new(
            Arc::clone(&engine),
            NodeHandshakeInfo::default(),
        ));
        let limit = 256 * 1024 * 1024;
        let breakers = CircuitBreakerRegistry::with_batch_size(
            BreakerLimits {
                parent: limit,
                request: limit,
                in_flight_requests: limit,
                fielddata: limit,
                knn: limit,
                script: limit,
            },
            0,
        );
        let cfg = HttpServerConfig::default()
            .with_bind_addr(SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0))
            .with_header_read_timeout(Duration::from_secs(5));
        let server = QuorixHttpServer::bind(cfg, breakers).await.expect("bind");
        let addr = server.local_addr();
        let handle = server.start(handler);
        Self {
            addr,
            _engine: engine,
            _handle: handle,
        }
    }

    async fn send(&self, method: Method, path: &str, body: Option<Value>) -> (StatusCode, Value) {
        let payload = body
            .map(|v| serde_json::to_vec(&v).expect("serialize body"))
            .unwrap_or_default();
        let stream = TcpStream::connect(self.addr).await.expect("connect");
        let (mut sender, conn) = hyper::client::conn::http1::handshake(TokioIo::new(stream))
            .await
            .expect("handshake");
        tokio::spawn(async move {
            let _ = conn.await;
        });
        let req = Request::builder()
            .method(method)
            .uri(format!("http://{}{path}", self.addr))
            .header(CONTENT_TYPE, HeaderValue::from_static("application/json"))
            .body(FullBytesBody::from(payload))
            .expect("request");
        let resp = sender.send_request(req).await.expect("send");
        let status = resp.status();
        let bytes = read_body(resp.into_body()).await;
        let val = if bytes.is_empty() {
            Value::Null
        } else {
            serde_json::from_slice(&bytes).expect("json body")
        };
        (status, val)
    }

    async fn put(&self, path: &str, body: Value) -> (StatusCode, Value) {
        self.send(Method::PUT, path, Some(body)).await
    }

    async fn post(&self, path: &str, body: Value) -> (StatusCode, Value) {
        self.send(Method::POST, path, Some(body)).await
    }

    async fn delete(&self, path: &str) -> (StatusCode, Value) {
        self.send(Method::DELETE, path, None).await
    }
}

async fn index_with_5_segments(node: &Node, idx: &str, engine_name: &str) {
    let (status, _) = node
        .put(
            &format!("/{idx}"),
            json!({
                "settings": {
                    "number_of_shards": 1,
                    "number_of_replicas": 0,
                    "index.knn": true,
                    "refresh_interval": -1
                },
                "mappings": {
                    "properties": {
                        "cat": { "type": "keyword" },
                        "v": {
                            "type": "knn_vector",
                            "dimension": 4,
                            "method": {
                                "name": "hnsw",
                                "space_type": "l2",
                                "engine": engine_name
                            }
                        }
                    }
                }
            }),
        )
        .await;
    assert_eq!(status, StatusCode::OK, "create {idx}");

    // 5 segments x 2 docs = 10 distinct vectors with strictly decreasing proximity to [1,0,0,0].
    let docs: &[(usize, &str, [f32; 4])] = &[
        (0, "a", [1.0, 0.0, 0.0, 0.0]),
        (1, "b", [0.9, 0.1, 0.0, 0.0]),
        (2, "a", [0.8, 0.2, 0.0, 0.0]),
        (3, "b", [0.7, 0.3, 0.0, 0.0]),
        (4, "a", [0.6, 0.4, 0.0, 0.0]),
        (5, "b", [0.5, 0.5, 0.0, 0.0]),
        (6, "a", [0.4, 0.6, 0.0, 0.0]),
        (7, "b", [0.3, 0.7, 0.0, 0.0]),
        (8, "a", [0.2, 0.8, 0.0, 0.0]),
        (9, "b", [0.1, 0.9, 0.0, 0.0]),
    ];
    for seg in 0..5 {
        for &(id, cat, v) in &docs[seg * 2..seg * 2 + 2] {
            let (st, _) = node
                .put(&format!("/{idx}/_doc/{id}"), json!({ "cat": cat, "v": v }))
                .await;
            assert_eq!(st, StatusCode::CREATED);
        }
        let (st, _) = node.post(&format!("/{idx}/_refresh"), json!({})).await;
        assert_eq!(st, StatusCode::OK);
    }
}

#[tokio::test]
async fn multi_segment_shard_caps_knn_in_all_forms_and_engines() {
    let node = Node::start().await;
    for engine_name in ["lucene", "faiss"] {
        let idx = format!("knn_5seg_{engine_name}");
        index_with_5_segments(&node, &idx, engine_name).await;
        let k = 4;
        let knn = json!({ "knn": { "v": { "vector": [1.0, 0.0, 0.0, 0.0], "k": k } } });
        let queries = vec![
            ("root", knn.clone()),
            ("bool_must", json!({ "bool": { "must": [knn.clone()] } })),
            (
                "bool_filter",
                json!({ "bool": { "filter": [knn.clone()] } }),
            ),
            (
                "constant_score",
                json!({ "constant_score": { "filter": knn.clone() } }),
            ),
            (
                "dis_max",
                json!({ "dis_max": { "queries": [knn.clone()] } }),
            ),
            (
                "function_score",
                json!({ "function_score": { "query": knn.clone() } }),
            ),
            (
                "boosting",
                json!({
                    "boosting": {
                        "positive": knn.clone(),
                        "negative": { "term": { "cat": "z" } },
                        "negative_boost": 0.5
                    }
                }),
            ),
        ];

        for (label, query) in queries {
            let (st, resp) = node
                .post(
                    &format!("/{idx}/_search"),
                    json!({ "size": 10, "query": query }),
                )
                .await;
            assert_eq!(st, StatusCode::OK, "{engine_name}/{label}: {resp}");
            let hits = resp["hits"]["hits"].as_array().expect("hits");
            let total = resp["hits"]["total"]["value"].as_u64().expect("total");
            assert_eq!(hits.len(), k, "{engine_name}/{label} hits");
            assert_eq!(total, k as u64, "{engine_name}/{label} total");

            let (st, count_resp) = node
                .post(&format!("/{idx}/_count"), json!({ "query": query }))
                .await;
            assert_eq!(st, StatusCode::OK, "{engine_name}/{label} count");
            assert_eq!(
                count_resp["count"].as_u64(),
                Some(k as u64),
                "{engine_name}/{label} count != total"
            );

            // size: 0 terms aggregation (unscored filter_cache path).
            let (st, agg_resp) = node
                .post(
                    &format!("/{idx}/_search"),
                    json!({
                        "size": 0,
                        "query": query,
                        "aggs": { "cats": { "terms": { "field": "cat" } } }
                    }),
                )
                .await;
            assert_eq!(st, StatusCode::OK, "{engine_name}/{label} agg");
            let agg_total: u64 = agg_resp["aggregations"]["cats"]["buckets"]
                .as_array()
                .expect("buckets")
                .iter()
                .filter_map(|b| b["doc_count"].as_u64())
                .sum();
            assert_eq!(agg_total, k as u64, "{engine_name}/{label} agg sum");
            assert_eq!(
                agg_resp["hits"]["total"]["value"].as_u64(),
                Some(k as u64),
                "{engine_name}/{label} agg total"
            );

            // Scored aggregation (top_hits sorted by _score) must also agree on exact IDs and scores.
            let (st, scored_agg) = node
                .post(
                    &format!("/{idx}/_search"),
                    json!({
                        "size": 0,
                        "query": query,
                        "aggs": {
                            "cats": {
                                "terms": { "field": "cat" },
                                "aggs": { "top": { "top_hits": { "size": 5 } } }
                            }
                        }
                    }),
                )
                .await;
            assert_eq!(st, StatusCode::OK, "{engine_name}/{label} scored agg");
            let mut scored_hits: Vec<(&str, f64)> = Vec::new();
            let mut scored_sum = 0_u64;
            for b in scored_agg["aggregations"]["cats"]["buckets"]
                .as_array()
                .expect("buckets")
            {
                scored_sum += b["doc_count"].as_u64().unwrap_or(0);
                for h in b["top"]["hits"]["hits"].as_array().unwrap() {
                    scored_hits.push((h["_id"].as_str().unwrap(), h["_score"].as_f64().unwrap()));
                }
            }
            assert_eq!(scored_sum, k as u64, "{engine_name}/{label} scored agg sum");
            let mut scored_ids: Vec<&str> = scored_hits.iter().map(|(id, _)| *id).collect();
            scored_ids.sort_unstable();
            assert_eq!(
                scored_ids,
                vec!["0", "1", "2", "3"],
                "{engine_name}/{label} scored agg ids"
            );
            for (id, score) in scored_hits {
                if label == "bool_filter" {
                    assert_eq!(score, 0.0, "{engine_name}/{label} doc {id} score={score}");
                } else if label == "constant_score" {
                    assert_eq!(score, 1.0, "{engine_name}/{label} doc {id} score={score}");
                } else {
                    assert!(score > 0.0, "{engine_name}/{label} doc {id} score={score}");
                }
            }
        }
    }
}

#[tokio::test]
async fn deleted_top_winner_is_replaced_and_count_matches_aggs() {
    let node = Node::start().await;
    let idx = "knn_deletes";
    index_with_5_segments(&node, idx, "lucene").await;

    let body = json!({
        "size": 10,
        "query": {
            "bool": {
                "must": [{ "knn": { "v": { "vector": [1.0, 0.0, 0.0, 0.0], "k": 3 } } }]
            }
        }
    });
    let (_, before) = node.post(&format!("/{idx}/_search"), body.clone()).await;
    let before_ids: Vec<&str> = before["hits"]["hits"]
        .as_array()
        .unwrap()
        .iter()
        .map(|h| h["_id"].as_str().unwrap())
        .collect();
    assert_eq!(before_ids, vec!["0", "1", "2"]);

    // Delete winner "0" and refresh; doc "3" must take its place and totals remain 3.
    let (st, _) = node.delete(&format!("/{idx}/_doc/0")).await;
    assert_eq!(st, StatusCode::OK);
    let (st, _) = node.post(&format!("/{idx}/_refresh"), json!({})).await;
    assert_eq!(st, StatusCode::OK);

    let (_, after) = node.post(&format!("/{idx}/_search"), body.clone()).await;
    let after_ids: Vec<&str> = after["hits"]["hits"]
        .as_array()
        .unwrap()
        .iter()
        .map(|h| h["_id"].as_str().unwrap())
        .collect();
    assert_eq!(after_ids, vec!["1", "2", "3"]);
    assert_eq!(after["hits"]["total"]["value"].as_u64(), Some(3));

    let (_, count_resp) = node
        .post(&format!("/{idx}/_count"), json!({ "query": body["query"] }))
        .await;
    assert_eq!(count_resp["count"].as_u64(), Some(3));
}

#[tokio::test]
async fn multi_shard_local_index_caps_per_shard_not_per_node() {
    let node = Node::start().await;
    let idx = "knn_2shards";
    let (st, _) = node
        .put(
            &format!("/{idx}"),
            json!({
                "settings": {
                    "number_of_shards": 2,
                    "number_of_replicas": 0,
                    "index.knn": true,
                    "refresh_interval": -1
                },
                "mappings": {
                    "properties": {
                        "cat": { "type": "keyword" },
                        "v": {
                            "type": "knn_vector",
                            "dimension": 4,
                            "method": { "name": "hnsw", "space_type": "l2", "engine": "lucene" }
                        }
                    }
                }
            }),
        )
        .await;
    assert_eq!(st, StatusCode::OK);

    // Put 4 docs on each routing key so both shards hold 4 docs across 2 segments.
    for seg in 0..2 {
        for routing in ["r0", "r1"] {
            for i in 0..2 {
                let id = format!("{routing}_{seg}_{i}");
                let x = 1.0 - (seg * 2 + i) as f32 * 0.1;
                let (st, _) = node
                    .put(
                        &format!("/{idx}/_doc/{id}?routing={routing}"),
                        json!({ "cat": routing, "v": [x, 1.0 - x, 0.0, 0.0] }),
                    )
                    .await;
                assert_eq!(st, StatusCode::CREATED);
            }
        }
        let (st, _) = node.post(&format!("/{idx}/_refresh"), json!({})).await;
        assert_eq!(st, StatusCode::OK);
    }

    let q = json!({
        "bool": { "must": [{ "knn": { "v": { "vector": [1.0, 0.0, 0.0, 0.0], "k": 3 } } }] }
    });
    let (st, search) = node
        .post(
            &format!("/{idx}/_search"),
            json!({ "size": 20, "query": q }),
        )
        .await;
    assert_eq!(st, StatusCode::OK);
    let total = search["hits"]["total"]["value"].as_u64().unwrap();
    // 2 shards x k=3 = 6 total hits (neither k*segments=12 nor node-wide k=3).
    assert_eq!(total, 6, "search total: {search}");
    assert_eq!(search["hits"]["hits"].as_array().unwrap().len(), 6);

    let (st, count_resp) = node
        .post(&format!("/{idx}/_count"), json!({ "query": q }))
        .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(count_resp["count"].as_u64(), Some(6));

    let (st, agg_resp) = node
        .post(
            &format!("/{idx}/_search"),
            json!({
                "size": 0,
                "query": q,
                "aggs": {
                    "cats": {
                        "terms": { "field": "cat" },
                        "aggs": { "top": { "top_hits": { "size": 5 } } }
                    }
                }
            }),
        )
        .await;
    assert_eq!(st, StatusCode::OK);
    let sum: u64 = agg_resp["aggregations"]["cats"]["buckets"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|b| b["doc_count"].as_u64())
        .sum();
    assert_eq!(sum, 6);
}

#[tokio::test]
async fn nested_direct_and_compound_knn_cap_parents_per_shard() {
    let node = Node::start().await;
    let idx = "knn_nested";
    let (st, _) = node
        .put(
            &format!("/{idx}"),
            json!({
                "settings": {
                    "number_of_shards": 1,
                    "number_of_replicas": 0,
                    "index.knn": true,
                    "refresh_interval": -1
                },
                "mappings": {
                    "properties": {
                        "items": {
                            "type": "nested",
                            "properties": {
                                "tag": { "type": "keyword" },
                                "v": {
                                    "type": "knn_vector",
                                    "dimension": 4,
                                    "method": { "name": "hnsw", "space_type": "l2", "engine": "lucene" }
                                }
                            }
                        }
                    }
                }
            }),
        )
        .await;
    assert_eq!(st, StatusCode::OK);

    // 4 segments x 2 parents = 8 parents, each with 2 children.
    for seg in 0..4 {
        for j in 0..2 {
            let p = seg * 2 + j;
            let x = 1.0 - p as f32 * 0.1;
            let (st, _) = node
                .put(
                    &format!("/{idx}/_doc/{p}"),
                    json!({
                        "items": [
                            { "tag": "ok", "v": [x, 1.0 - x, 0.0, 0.0] },
                            { "tag": "ok", "v": [0.0, 0.0, 1.0, 0.0] }
                        ]
                    }),
                )
                .await;
            assert_eq!(st, StatusCode::CREATED);
        }
        let (st, _) = node.post(&format!("/{idx}/_refresh"), json!({})).await;
        assert_eq!(st, StatusCode::OK);
    }

    let knn = json!({ "knn": { "items.v": { "vector": [1.0, 0.0, 0.0, 0.0], "k": 3 } } });
    for (label, inner) in [
        ("direct", knn.clone()),
        (
            "compound_bool",
            json!({
                "bool": {
                    "must": [knn],
                    "filter": [{ "term": { "items.tag": "ok" } }]
                }
            }),
        ),
    ] {
        let (st, resp) = node
            .post(
                &format!("/{idx}/_search"),
                json!({
                    "size": 10,
                    "query": {
                        "nested": {
                            "path": "items",
                            "query": inner,
                            "inner_hits": { "size": 2, "explain": true }
                        }
                    }
                }),
            )
            .await;
        assert_eq!(st, StatusCode::OK, "nested/{label}: {resp}");
        assert_eq!(
            resp["hits"]["hits"].as_array().unwrap().len(),
            3,
            "nested/{label} parent hits: {resp}"
        );
        assert_eq!(
            resp["hits"]["total"]["value"].as_u64(),
            Some(3),
            "nested/{label} total"
        );
    }
}

#[tokio::test]
async fn explain_agrees_with_hits_for_bool_hybrid_and_rescore() {
    let node = Node::start().await;
    let idx = "knn_explain";
    index_with_5_segments(&node, idx, "lucene").await;

    let q = json!({
        "bool": { "must": [{ "knn": { "v": { "vector": [1.0, 0.0, 0.0, 0.0], "k": 3 } } }] }
    });
    let (st, resp) = node
        .post(
            &format!("/{idx}/_search"),
            json!({ "size": 10, "explain": true, "query": q }),
        )
        .await;
    assert_eq!(st, StatusCode::OK, "{resp}");
    let hits = resp["hits"]["hits"].as_array().unwrap();
    assert_eq!(hits.len(), 3);
    for h in hits {
        let hs = h["_score"].as_f64().unwrap();
        let es = h["_explanation"]["value"].as_f64().unwrap();
        assert!((hs - es).abs() < 1e-4, "score mismatch: {hs} vs {es}");
    }

    // `_explain` on a winning doc matches, and on a non-winning doc says not matched.
    let (st, win_exp) = node
        .post(&format!("/{idx}/_explain/0"), json!({ "query": q }))
        .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(win_exp["matched"].as_bool(), Some(true));

    let (st, miss_exp) = node
        .post(&format!("/{idx}/_explain/9"), json!({ "query": q }))
        .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(miss_exp["matched"].as_bool(), Some(false));

    // Hybrid with shared filter + explain: only "a" docs can match, winning k-NN docs are included,
    // and every hit's explanation value matches its score.
    let (st, hyb) = node
        .post(
            &format!("/{idx}/_search"),
            json!({
                "size": 10,
                "explain": true,
                "query": {
                    "hybrid": {
                        "filter": { "term": { "cat": "a" } },
                        "queries": [
                            { "knn": { "v": { "vector": [1.0, 0.0, 0.0, 0.0], "k": 3 } } },
                            { "match_all": {} }
                        ]
                    }
                }
            }),
        )
        .await;
    assert_eq!(st, StatusCode::OK, "hybrid: {hyb}");
    let h_hits = hyb["hits"]["hits"].as_array().unwrap();
    let h_ids: Vec<&str> = h_hits.iter().map(|h| h["_id"].as_str().unwrap()).collect();
    assert!(
        h_ids.contains(&"0") && h_ids.contains(&"2") && h_ids.contains(&"4"),
        "hybrid must include top-3 filtered knn winners: {h_ids:?}"
    );
    for h in h_hits {
        assert_eq!(h["_source"]["cat"].as_str(), Some("a"));
        let hs = h["_score"].as_f64().unwrap();
        let es = h["_explanation"]["value"].as_f64().unwrap();
        assert!(
            (hs - es).abs() < 1e-4,
            "hybrid explain mismatch for {}: {hs} vs {es}",
            h["_id"]
        );
    }

    // Rescore with knn + explain must not fail or mismatch scores.
    let (st, res) = node
        .post(
            &format!("/{idx}/_search"),
            json!({
                "size": 10,
                "explain": true,
                "query": { "match_all": {} },
                "rescore": {
                    "window_size": 10,
                    "query": {
                        "rescore_query": {
                            "knn": { "v": { "vector": [1.0, 0.0, 0.0, 0.0], "k": 3 } }
                        }
                    }
                }
            }),
        )
        .await;
    assert_eq!(st, StatusCode::OK, "rescore: {res}");
    for h in res["hits"]["hits"].as_array().unwrap() {
        let hs = h["_score"].as_f64().unwrap();
        let es = h["_explanation"]["value"].as_f64().unwrap();
        assert!(
            (hs - es).abs() < 1e-4,
            "rescore explain mismatch: {hs} vs {es}"
        );
    }
}

#[tokio::test]
async fn multilevel_nested_knn_collects_correct_parent_scope() {
    let node = Node::start().await;
    let idx = "knn_nested_deep";
    let (st, _) = node
        .put(
            &format!("/{idx}"),
            json!({
                "settings": {
                    "number_of_shards": 1,
                    "number_of_replicas": 0,
                    "index.knn": true,
                    "refresh_interval": -1
                },
                "mappings": {
                    "properties": {
                        "a": {
                            "type": "nested",
                            "properties": {
                                "b": {
                                    "type": "nested",
                                    "properties": {
                                        "v": {
                                            "type": "knn_vector",
                                            "dimension": 4,
                                            "method": { "name": "hnsw", "space_type": "l2", "engine": "lucene" }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }),
        )
        .await;
    assert_eq!(st, StatusCode::OK);

    // Root 0 has two `a` middle parents, each holding one of the two globally nearest `a.b` children.
    // Root 1 has the 3rd-nearest child; Root 2 sits in a second segment with the 4th-nearest child.
    let docs = [
        (
            "0",
            json!({
                "a": [
                    { "b": [{ "v": [1.0, 0.0, 0.0, 0.0] }] },
                    { "b": [{ "v": [0.95, 0.05, 0.0, 0.0] }] }
                ]
            }),
        ),
        (
            "1",
            json!({ "a": [{ "b": [{ "v": [0.8, 0.2, 0.0, 0.0] }] }] }),
        ),
    ];
    for (id, body) in docs {
        let (st, _) = node.put(&format!("/{idx}/_doc/{id}"), body).await;
        assert_eq!(st, StatusCode::CREATED);
    }
    let (st, _) = node.post(&format!("/{idx}/_refresh"), json!({})).await;
    assert_eq!(st, StatusCode::OK);

    let (st, _) = node
        .put(
            &format!("/{idx}/_doc/2"),
            json!({ "a": [{ "b": [{ "v": [0.6, 0.4, 0.0, 0.0] }] }] }),
        )
        .await;
    assert_eq!(st, StatusCode::CREATED);
    let (st, _) = node.post(&format!("/{idx}/_refresh"), json!({})).await;
    assert_eq!(st, StatusCode::OK);

    let knn_ab = json!({ "knn": { "a.b.v": { "vector": [1.0, 0.0, 0.0, 0.0], "k": 2 } } });

    // (a) Single top-level `nested` with deep path `a.b`: parent filter is root docs, so k=2
    // must diversify across root docs and return BOTH root 0 and root 1.
    let (st, resp_a) = node
        .post(
            &format!("/{idx}/_search"),
            json!({
                "size": 10,
                "query": { "nested": { "path": "a.b", "query": knn_ab } }
            }),
        )
        .await;
    assert_eq!(st, StatusCode::OK, "deep nested (a): {resp_a}");
    let ids_a: Vec<&str> = resp_a["hits"]["hits"]
        .as_array()
        .unwrap()
        .iter()
        .map(|h| h["_id"].as_str().unwrap())
        .collect();
    assert_eq!(
        ids_a,
        vec!["0", "1"],
        "deep nested (a) must return 2 distinct roots"
    );

    // (b) `nested a` wrapping `nested a.b`: inner parent filter is immediate parent `a`, so k=2
    // takes the two `a` children of root 0 -> only root 0 matches.
    let (st, resp_b) = node
        .post(
            &format!("/{idx}/_search"),
            json!({
                "size": 10,
                "query": {
                    "nested": {
                        "path": "a",
                        "query": { "nested": { "path": "a.b", "query": knn_ab } }
                    }
                }
            }),
        )
        .await;
    assert_eq!(st, StatusCode::OK, "nested-in-nested (b): {resp_b}");
    let ids_b: Vec<&str> = resp_b["hits"]["hits"]
        .as_array()
        .unwrap()
        .iter()
        .map(|h| h["_id"].as_str().unwrap())
        .collect();
    assert_eq!(
        ids_b,
        vec!["0"],
        "nested-in-nested (b) diversifies over `a`, not root"
    );
}

#[tokio::test]
async fn terminate_after_preserves_knn_winners_unsorted_and_sorted() {
    let node = Node::start().await;
    let idx = "knn_term_after";
    index_with_5_segments(&node, idx, "lucene").await;

    let q = json!({
        "bool": { "must": [{ "knn": { "v": { "vector": [1.0, 0.0, 0.0, 0.0], "k": 4 } } }] }
    });

    // Unsorted terminate_after=2 stops early with 2 winning docs.
    let (st, resp) = node
        .post(
            &format!("/{idx}/_search"),
            json!({ "size": 10, "terminate_after": 2, "query": q }),
        )
        .await;
    assert_eq!(st, StatusCode::OK, "unsorted terminate_after: {resp}");
    assert_eq!(resp["terminated_early"].as_bool(), Some(true));
    assert_eq!(resp["hits"]["total"]["value"].as_u64(), Some(2));
    let ids: Vec<&str> = resp["hits"]["hits"]
        .as_array()
        .unwrap()
        .iter()
        .map(|h| h["_id"].as_str().unwrap())
        .collect();
    assert_eq!(ids, vec!["0", "1"]);

    // Sorted terminate_after=2 must keep winners from the first knn resolution (never lose them).
    let (st, sorted) = node
        .post(
            &format!("/{idx}/_search"),
            json!({
                "size": 10,
                "terminate_after": 2,
                "sort": [{ "cat": "asc" }, { "_id": "asc" }],
                "query": q
            }),
        )
        .await;
    assert_eq!(st, StatusCode::OK, "sorted terminate_after: {sorted}");
    assert_eq!(sorted["terminated_early"].as_bool(), Some(true));
    assert_eq!(sorted["hits"]["total"]["value"].as_u64(), Some(2));
    assert_eq!(sorted["hits"]["hits"].as_array().unwrap().len(), 2);
}

#[tokio::test]
async fn min_score_filters_aggregations_and_totals_for_match_all_and_knn() {
    let node = Node::start().await;
    let idx = "knn_min_score";
    index_with_5_segments(&node, idx, "lucene").await;

    // Plain match_all (boost 1.0) with min_score=2.0 -> 0 total, 0 agg buckets.
    let (st, ma) = node
        .post(
            &format!("/{idx}/_search"),
            json!({
                "size": 0,
                "min_score": 2.0,
                "query": { "match_all": {} },
                "aggs": { "cats": { "terms": { "field": "cat" } } }
            }),
        )
        .await;
    assert_eq!(st, StatusCode::OK, "match_all min_score: {ma}");
    assert_eq!(ma["hits"]["total"]["value"].as_u64(), Some(0));
    assert!(
        ma["aggregations"]["cats"]["buckets"]
            .as_array()
            .unwrap()
            .is_empty()
    );

    // bool -> knn with min_score=0.99: only doc "0" (score 1.0) passes; doc "1" (l2=0.02 -> ~0.98)
    // and others are dropped from hits, total, AND aggregations for both size:0 and size:10.
    let q = json!({
        "bool": { "must": [{ "knn": { "v": { "vector": [1.0, 0.0, 0.0, 0.0], "k": 4 } } }] }
    });
    for size in [0, 10] {
        let (st, resp) = node
            .post(
                &format!("/{idx}/_search"),
                json!({
                    "size": size,
                    "min_score": 0.99,
                    "query": q,
                    "aggs": { "cats": { "terms": { "field": "cat" } } }
                }),
            )
            .await;
        assert_eq!(st, StatusCode::OK, "knn min_score size={size}: {resp}");
        assert_eq!(
            resp["hits"]["total"]["value"].as_u64(),
            Some(1),
            "size={size}: {resp}"
        );
        let sum: u64 = resp["aggregations"]["cats"]["buckets"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|b| b["doc_count"].as_u64())
            .sum();
        assert_eq!(sum, 1, "agg sum size={size}: {resp}");
        if size > 0 {
            let ids: Vec<&str> = resp["hits"]["hits"]
                .as_array()
                .unwrap()
                .iter()
                .map(|h| h["_id"].as_str().unwrap())
                .collect();
            assert_eq!(ids, vec!["0"]);
        }
    }
}

#[tokio::test]
async fn matched_queries_scores_each_local_shard_unit_independently() {
    let node = Node::start().await;
    let idx = "knn_matched_2shards";
    let (st, _) = node
        .put(
            &format!("/{idx}"),
            json!({
                "settings": {
                    "number_of_shards": 2,
                    "number_of_replicas": 0,
                    "index.knn": true,
                    "refresh_interval": -1
                },
                "mappings": {
                    "properties": {
                        "cat": { "type": "keyword" },
                        "v": {
                            "type": "knn_vector",
                            "dimension": 4,
                            "method": { "name": "hnsw", "space_type": "l2", "engine": "lucene" }
                        }
                    }
                }
            }),
        )
        .await;
    assert_eq!(st, StatusCode::OK);

    for routing in ["r0", "r1"] {
        for i in 0..3 {
            let x = 1.0 - i as f32 * 0.1;
            let (st, _) = node
                .put(
                    &format!("/{idx}/_doc/{routing}_{i}?routing={routing}"),
                    json!({ "cat": routing, "v": [x, 1.0 - x, 0.0, 0.0] }),
                )
                .await;
            assert_eq!(st, StatusCode::CREATED);
        }
    }
    let (st, _) = node.post(&format!("/{idx}/_refresh"), json!({})).await;
    assert_eq!(st, StatusCode::OK);

    let (st, resp) = node
        .post(
            &format!("/{idx}/_search"),
            json!({
                "size": 10,
                "query": {
                    "bool": {
                        "must": [{
                            "knn": {
                                "v": {
                                    "vector": [1.0, 0.0, 0.0, 0.0],
                                    "k": 2,
                                    "_name": "vec_hit"
                                }
                            }
                        }]
                    }
                }
            }),
        )
        .await;
    assert_eq!(st, StatusCode::OK, "matched_queries: {resp}");
    let hits = resp["hits"]["hits"].as_array().unwrap();
    // 2 shards x k=2 = 4 hits, and every single winner must keep its matched_queries name.
    assert_eq!(hits.len(), 4, "{resp}");
    for h in hits {
        let names: Vec<&str> = h["matched_queries"]
            .as_array()
            .expect("matched_queries")
            .iter()
            .filter_map(|v| v.as_str())
            .collect();
        assert_eq!(names, vec!["vec_hit"], "hit missing matched_queries: {h}");
    }
}

#[tokio::test]
async fn distributed_nested_knn_inner_hits_across_two_nodes() {
    let data = Node::start().await;
    let coord = Node::start().await;
    let remote_addr = data.addr.to_string();
    coord
        ._engine
        .set_remote_cluster_allowlist(vec![remote_addr.clone()]);
    coord
        ._engine
        .register_static_remote_cluster(quorix_cluster::RemoteClusterConfig::new(
            "east",
            vec![remote_addr],
        ))
        .expect("register remote cluster");

    let idx = "knn_dist_nested";
    let (st, _) = data
        .put(
            &format!("/{idx}"),
            json!({
                "settings": {
                    "number_of_shards": 1,
                    "number_of_replicas": 0,
                    "index.knn": true,
                    "refresh_interval": -1
                },
                "mappings": {
                    "properties": {
                        "items": {
                            "type": "nested",
                            "properties": {
                                "tag": { "type": "keyword" },
                                "v": {
                                    "type": "knn_vector",
                                    "dimension": 4,
                                    "method": { "name": "hnsw", "space_type": "l2", "engine": "lucene" }
                                }
                            }
                        }
                    }
                }
            }),
        )
        .await;
    assert_eq!(st, StatusCode::OK);
    for seg in 0..3 {
        let x = 1.0 - seg as f32 * 0.1;
        let (st, _) = data
            .put(
                &format!("/{idx}/_doc/{seg}"),
                json!({
                    "items": [
                        { "tag": "ok", "v": [x, 1.0 - x, 0.0, 0.0] },
                        { "tag": "ok", "v": [0.0, 0.0, 1.0, 0.0] }
                    ]
                }),
            )
            .await;
        assert_eq!(st, StatusCode::CREATED);
        let (st, _) = data.post(&format!("/{idx}/_refresh"), json!({})).await;
        assert_eq!(st, StatusCode::OK);
    }

    let (st, resp) = coord
        .post(
            &format!("/east:{idx}/_search"),
            json!({
                "size": 10,
                "query": {
                    "nested": {
                        "path": "items",
                        "query": {
                            "bool": {
                                "must": [{ "knn": { "items.v": { "vector": [1.0, 0.0, 0.0, 0.0], "k": 2 } } }],
                                "filter": [{ "term": { "items.tag": "ok" } }]
                            }
                        },
                        "inner_hits": { "size": 2, "explain": true }
                    }
                }
            }),
        )
        .await;
    assert_eq!(
        st,
        StatusCode::OK,
        "distributed nested knn inner_hits: {resp}"
    );
    let hits = resp["hits"]["hits"].as_array().unwrap();
    assert_eq!(hits.len(), 2, "{resp}");
    for h in hits {
        let inner = h["inner_hits"]["items"]["hits"]["hits"].as_array().unwrap();
        assert_eq!(
            inner.len(),
            1,
            "default nested knn returns 1 winning child: {h}"
        );
        assert!(
            inner[0]["_explanation"].is_object(),
            "missing inner explain: {h}"
        );
    }

    // With expand_nested_docs: true, all matching sibling children are returned with scores.
    let (st, exp_resp) = coord
        .post(
            &format!("/east:{idx}/_search"),
            json!({
                "size": 10,
                "query": {
                    "nested": {
                        "path": "items",
                        "query": {
                            "bool": {
                                "must": [{
                                    "knn": {
                                        "items.v": {
                                            "vector": [1.0, 0.0, 0.0, 0.0],
                                            "k": 2,
                                            "expand_nested_docs": true
                                        }
                                    }
                                }],
                                "filter": [{ "term": { "items.tag": "ok" } }]
                            }
                        },
                        "inner_hits": { "size": 5 }
                    }
                }
            }),
        )
        .await;
    assert_eq!(
        st,
        StatusCode::OK,
        "expanded nested knn inner_hits: {exp_resp}"
    );
    let exp_hits = exp_resp["hits"]["hits"].as_array().unwrap();
    assert_eq!(exp_hits.len(), 2, "{exp_resp}");
    for h in exp_hits {
        let inner = h["inner_hits"]["items"]["hits"]["hits"].as_array().unwrap();
        assert_eq!(
            inner.len(),
            2,
            "expand_nested_docs must return both children: {h}"
        );
        assert!(inner[0]["_score"].as_f64().unwrap() >= inner[1]["_score"].as_f64().unwrap());
    }
}

#[tokio::test]
async fn post_filter_rewrites_alias_terms_lookup_and_index_with_and_without_knn() {
    let node = Node::start().await;
    // Lookup index for `terms` lookup in post_filter.
    let (st, _) = node
        .put(
            "/pf_lookup/_doc/allow?refresh=true",
            json!({ "allowed": ["a"] }),
        )
        .await;
    assert_eq!(st, StatusCode::CREATED);

    for idx in ["pf_a", "pf_b"] {
        let (st, _) = node
            .put(
                &format!("/{idx}"),
                json!({
                    "settings": { "number_of_shards": 1, "number_of_replicas": 0, "index.knn": true },
                    "mappings": {
                        "properties": {
                            "cat": { "type": "keyword" },
                            "cat_alias": { "type": "alias", "path": "cat" },
                            "v": {
                                "type": "knn_vector",
                                "dimension": 4,
                                "method": { "name": "hnsw", "space_type": "l2", "engine": "lucene" }
                            }
                        }
                    }
                }),
            )
            .await;
        assert_eq!(st, StatusCode::OK);
        for (id, cat, x) in [("0", "a", 1.0_f32), ("1", "b", 0.9_f32)] {
            let (st, _) = node
                .put(
                    &format!("/{idx}/_doc/{id}?refresh=true"),
                    json!({ "cat": cat, "v": [x, 1.0 - x, 0.0, 0.0] }),
                )
                .await;
            assert_eq!(st, StatusCode::CREATED);
        }
    }

    let pf = json!({
        "bool": {
            "filter": [
                { "term": { "cat_alias": "a" } },
                { "terms": { "cat_alias": { "index": "pf_lookup", "id": "allow", "path": "allowed" } } },
                { "term": { "_index": "pf_a" } }
            ]
        }
    });

    for (label, query) in [
        ("without_knn", json!({ "match_all": {} })),
        (
            "with_knn",
            json!({ "bool": { "must": [{ "knn": { "v": { "vector": [1.0, 0.0, 0.0, 0.0], "k": 2 } } }] } }),
        ),
    ] {
        let (st, resp) = node
            .post(
                "/pf_a,pf_b/_search",
                json!({
                    "size": 10,
                    "query": query,
                    "post_filter": pf,
                    "aggs": { "cats": { "terms": { "field": "cat" } } }
                }),
            )
            .await;
        assert_eq!(st, StatusCode::OK, "{label}: {resp}");
        let hits = resp["hits"]["hits"].as_array().unwrap();
        assert_eq!(hits.len(), 1, "{label}: {resp}");
        assert_eq!(hits[0]["_index"].as_str(), Some("pf_a"));
        assert_eq!(hits[0]["_id"].as_str(), Some("0"));
        let agg_sum: u64 = resp["aggregations"]["cats"]["buckets"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|b| b["doc_count"].as_u64())
            .sum();
        assert_eq!(
            agg_sum, 4,
            "{label} agg must stay unfiltered by post_filter: {resp}"
        );
    }
}

#[tokio::test]
async fn expand_nested_docs_respects_request_breaker_and_releases_on_error() {
    let node = Node::start().await;
    let idx = "knn_expand_breaker";
    let (st, _) = node
        .put(
            &format!("/{idx}"),
            json!({
                "settings": {
                    "number_of_shards": 1,
                    "number_of_replicas": 0,
                    "index.knn": true,
                    "refresh_interval": -1
                },
                "mappings": {
                    "properties": {
                        "items": {
                            "type": "nested",
                            "properties": {
                                "v": {
                                    "type": "knn_vector",
                                    "dimension": 4,
                                    "method": { "name": "hnsw", "space_type": "l2", "engine": "lucene" }
                                }
                            }
                        }
                    }
                }
            }),
        )
        .await;
    assert_eq!(st, StatusCode::OK);

    // 2 segments x 2 parents x 25 children = 100 child vectors (800 bytes just for expanded pairs).
    for seg in 0..2 {
        for p in 0..2 {
            let children: Vec<Value> = (0..25)
                .map(|c| {
                    let x = 1.0 - (p * 25 + c) as f32 * 0.01;
                    json!({ "v": [x, 1.0 - x, 0.0, 0.0] })
                })
                .collect();
            let (st, _) = node
                .put(
                    &format!("/{idx}/_doc/{seg}_{p}"),
                    json!({ "items": children }),
                )
                .await;
            assert_eq!(st, StatusCode::CREATED);
        }
        let (st, _) = node.post(&format!("/{idx}/_refresh"), json!({})).await;
        assert_eq!(st, StatusCode::OK);
    }

    // scratch_res for 2 segs x k=4 nested is 352 bytes (< 512), so the breaker trips inside
    // expand_winning_parents when 100 sibling children need 800 bytes.
    let tiny_limit = 512_u64;
    let breakers = CircuitBreakerRegistry::with_batch_size(
        BreakerLimits {
            parent: tiny_limit,
            request: tiny_limit,
            in_flight_requests: 64 * 1024 * 1024,
            fielddata: 64 * 1024 * 1024,
            knn: 64 * 1024 * 1024,
            script: 64 * 1024 * 1024,
        },
        0,
    );
    node._engine
        .try_set_breakers(breakers.clone())
        .expect("set breakers");
    let (st, resp) = node
        .post(
            &format!("/{idx}/_search"),
            json!({
                "size": 10,
                "query": {
                    "nested": {
                        "path": "items",
                        "query": {
                            "knn": {
                                "items.v": {
                                    "vector": [1.0, 0.0, 0.0, 0.0],
                                    "k": 4,
                                    "expand_nested_docs": true
                                }
                            }
                        }
                    }
                }
            }),
        )
        .await;
    assert_eq!(st, StatusCode::TOO_MANY_REQUESTS, "expected 429: {resp}");
    assert_eq!(
        resp["error"]["type"].as_str(),
        Some("circuit_breaking_exception"),
        "{resp}"
    );
    assert_eq!(
        breakers.estimated_bytes(quorix_common::BreakerKind::Request),
        0,
        "request breaker must return to 0 after error"
    );
}

#[tokio::test]
async fn prepared_search_matrix_local_and_distributed() {
    let data = Node::start().await;
    let coord = Node::start().await;
    let remote_addr = data.addr.to_string();
    coord
        ._engine
        .set_remote_cluster_allowlist(vec![remote_addr.clone()]);
    coord
        ._engine
        .register_static_remote_cluster(quorix_cluster::RemoteClusterConfig::new(
            "east",
            vec![remote_addr],
        ))
        .expect("register remote cluster");

    let idx = "knn_matrix";
    let (st, _) = data
        .put(
            &format!("/{idx}"),
            json!({
                "settings": {
                    "number_of_shards": 1,
                    "number_of_replicas": 0,
                    "index.knn": true,
                    "refresh_interval": -1
                },
                "mappings": {
                    "properties": {
                        "cat": { "type": "keyword" },
                        "cat_alias": { "type": "alias", "path": "cat" },
                        "v": {
                            "type": "knn_vector",
                            "dimension": 4,
                            "method": { "name": "hnsw", "space_type": "l2", "engine": "lucene" }
                        },
                        "items": {
                            "type": "nested",
                            "properties": {
                                "tag": { "type": "keyword" },
                                "v": {
                                    "type": "knn_vector",
                                    "dimension": 4,
                                    "method": { "name": "hnsw", "space_type": "l2", "engine": "lucene" }
                                }
                            }
                        }
                    }
                }
            }),
        )
        .await;
    assert_eq!(st, StatusCode::OK);

    // 5 segments x 2 docs = 10 docs: even IDs have cat="a", odd IDs have cat="b".
    for seg in 0..5 {
        for j in 0..2 {
            let id = seg * 2 + j;
            let cat = if id % 2 == 0 { "a" } else { "b" };
            let x = 1.0 - id as f32 * 0.1;
            let v = [x, 1.0 - x, 0.0, 0.0];
            let (st, _) = data
                .put(
                    &format!("/{idx}/_doc/{id}"),
                    json!({
                        "cat": cat,
                        "v": v,
                        "items": [
                            { "tag": "ok", "v": v },
                            { "tag": "ok", "v": [0.0, 0.0, 1.0, 0.0] }
                        ]
                    }),
                )
                .await;
            assert_eq!(st, StatusCode::CREATED);
        }
        let (st, _) = data.post(&format!("/{idx}/_refresh"), json!({})).await;
        assert_eq!(st, StatusCode::OK);
    }

    let alias_filtered = "knn_matrix_alias_a";
    let (st, _) = data
        .post(
            "/_aliases",
            json!({
                "actions": [{
                    "add": {
                        "index": idx,
                        "alias": alias_filtered,
                        "filter": { "term": { "cat": "a" } }
                    }
                }]
            }),
        )
        .await;
    assert_eq!(st, StatusCode::OK);

    let knn4 = json!({ "knn": { "v": { "vector": [1.0, 0.0, 0.0, 0.0], "k": 4 } } });
    let queries: Vec<(&str, Value, u64)> = vec![
        ("match", json!({ "term": { "cat": "a" } }), 0),
        ("knn", knn4.clone(), 1),
        ("bool_knn", json!({ "bool": { "must": [knn4.clone()] } }), 1),
        (
            "hybrid_knn",
            json!({ "hybrid": { "queries": [knn4, { "term": { "cat": "a" } }] } }),
            1,
        ),
        (
            "nested_knn",
            json!({
                "nested": {
                    "path": "items",
                    "query": { "knn": { "items.v": { "vector": [1.0, 0.0, 0.0, 0.0], "k": 4 } } }
                }
            }),
            1,
        ),
    ];
    let post_filters: Vec<(&str, Option<Value>, u64)> = vec![
        ("none", None, 0),
        ("term", Some(json!({ "term": { "cat": "a" } })), 0),
        (
            "knn",
            Some(json!({ "knn": { "v": { "vector": [1.0, 0.0, 0.0, 0.0], "k": 1 } } })),
            1,
        ),
        ("alias", Some(json!({ "term": { "cat_alias": "a" } })), 0),
    ];
    let aggs_opts = [false, true];
    let extract_buckets = |resp: &Value| -> std::collections::BTreeMap<String, u64> {
        resp["aggregations"]["cats"]["buckets"]
            .as_array()
            .expect("buckets")
            .iter()
            .map(|b| {
                (
                    b["key"].as_str().expect("key").to_owned(),
                    b["doc_count"].as_u64().expect("doc_count"),
                )
            })
            .collect()
    };

    for (mode, client, target, filtered_alias) in [
        ("local", &data, idx, false),
        ("remote", &coord, "east:knn_matrix", false),
        ("local_alias", &data, alias_filtered, true),
        ("remote_alias", &coord, "east:knn_matrix_alias_a", true),
    ] {
        let path = format!("/{target}/_search");
        for (q_name, query, q_knn_calls) in &queries {
            // Baseline aggregation counts without post_filter.
            let (st, base_resp) = client
                .post(
                    &path,
                    json!({
                        "size": 10,
                        "query": query,
                        "aggs": { "cats": { "terms": { "field": "cat" } } }
                    }),
                )
                .await;
            assert_eq!(st, StatusCode::OK, "baseline {mode}/{q_name}: {base_resp}");
            let base_buckets = extract_buckets(&base_resp);

            for (pf_name, pf, pf_knn_calls) in &post_filters {
                for &with_aggs in &aggs_opts {
                    // Exercise terminate_after on non-hybrid cells without post_filter/aggs duplication.
                    let ta_opts: &[Option<u64>] =
                        if !filtered_alias && *q_name != "hybrid_knn" && !with_aggs {
                            &[None, Some(2)]
                        } else {
                            &[None]
                        };
                    for &ta in ta_opts {
                        let mut body = json!({ "size": 10, "query": query });
                        if let Some(pf_val) = pf {
                            body["post_filter"] = pf_val.clone();
                        }
                        if with_aggs {
                            body["aggs"] = json!({ "cats": { "terms": { "field": "cat" } } });
                        }
                        if let Some(limit) = ta {
                            body["terminate_after"] = json!(limit);
                        }
                        let case =
                            format!("{mode}/{q_name}/pf={pf_name}/aggs={with_aggs}/ta={ta:?}");
                        let before = quorix_query::knn_rewrite::knn_rewrite_calls();
                        let (st, resp) = client.post(&path, body).await;
                        let calls = quorix_query::knn_rewrite::knn_rewrite_calls() - before;
                        assert_eq!(st, StatusCode::OK, "{case}: {resp}");

                        let hits = resp["hits"]["hits"].as_array().expect("hits");
                        let total = resp["hits"]["total"]["value"].as_u64().expect("total");
                        if ta.is_none() {
                            assert_eq!(
                                total,
                                hits.len() as u64,
                                "{case}: total != hits.len() ({resp})"
                            );
                            let mut hit_ids: Vec<&str> = hits
                                .iter()
                                .map(|h| h["_id"].as_str().expect("id"))
                                .collect();
                            hit_ids.sort_unstable();
                            let expected_ids: Vec<&str> = if filtered_alias {
                                match (*q_name, *pf_name) {
                                    ("match", "none" | "term" | "alias") => {
                                        vec!["0", "2", "4", "6", "8"]
                                    }
                                    ("match", "knn") => vec!["0"],
                                    (
                                        "knn" | "bool_knn" | "nested_knn",
                                        "none" | "term" | "alias",
                                    ) => {
                                        vec!["0", "2"]
                                    }
                                    ("knn" | "bool_knn" | "nested_knn", "knn") => vec!["0"],
                                    ("hybrid_knn", "none" | "term" | "alias") => {
                                        vec!["0", "2", "4", "6", "8"]
                                    }
                                    ("hybrid_knn", "knn") => vec!["0"],
                                    _ => unreachable!("{case}"),
                                }
                            } else {
                                match (*q_name, *pf_name) {
                                    ("match", "none" | "term" | "alias") => {
                                        vec!["0", "2", "4", "6", "8"]
                                    }
                                    ("match", "knn") => vec!["0"],
                                    ("knn" | "bool_knn" | "nested_knn", "none") => {
                                        vec!["0", "1", "2", "3"]
                                    }
                                    ("knn" | "bool_knn" | "nested_knn", "term" | "alias") => {
                                        vec!["0", "2"]
                                    }
                                    ("knn" | "bool_knn" | "nested_knn", "knn") => vec!["0"],
                                    ("hybrid_knn", "none") => {
                                        vec!["0", "1", "2", "3", "4", "6", "8"]
                                    }
                                    ("hybrid_knn", "term" | "alias") => {
                                        vec!["0", "2", "4", "6", "8"]
                                    }
                                    ("hybrid_knn", "knn") => vec!["0"],
                                    _ => unreachable!("{case}"),
                                }
                            };
                            assert_eq!(hit_ids, expected_ids, "{case}: unexpected hits ({resp})");
                        } else {
                            assert!(hits.len() <= 2, "{case}: too many hits ({resp})");
                        }
                        for h in hits {
                            let id = h["_id"].as_str().expect("id");
                            let cat = h["_source"]["cat"].as_str().expect("cat");
                            match *pf_name {
                                "term" | "alias" => {
                                    assert_eq!(cat, "a", "{case}: hit {id} failed post_filter");
                                }
                                "knn" => {
                                    assert_eq!(
                                        id, "0",
                                        "{case}: hit {id} failed knn k=1 post_filter"
                                    );
                                }
                                _ => {}
                            }
                        }
                        if with_aggs {
                            assert_eq!(
                                extract_buckets(&resp),
                                base_buckets,
                                "{case}: agg counts changed by post_filter ({resp})"
                            );
                        }
                        assert_eq!(
                            calls,
                            q_knn_calls + pf_knn_calls,
                            "{case}: expected {} knn rewrite calls, got {calls}",
                            q_knn_calls + pf_knn_calls
                        );
                    }
                }
            }
        }
    }
}

#[tokio::test]
async fn terminate_after_two_shards_keeps_post_filter() {
    let node = Node::start().await;
    let idx = "ta_2shards_pf";
    let (st, _) = node
        .put(
            &format!("/{idx}"),
            json!({
                "settings": { "number_of_shards": 2, "number_of_replicas": 0, "refresh_interval": -1 },
                "mappings": { "properties": { "cat": { "type": "keyword" } } }
            }),
        )
        .await;
    assert_eq!(st, StatusCode::OK);
    // First document on each shard is cat="b", second is cat="a".
    for routing in ["r0", "r1"] {
        for (id, cat) in [("b", "b"), ("a", "a")] {
            let (st, _) = node
                .put(
                    &format!("/{idx}/_doc/{routing}_{id}?routing={routing}"),
                    json!({ "cat": cat }),
                )
                .await;
            assert_eq!(st, StatusCode::CREATED);
        }
    }
    let (st, _) = node.post(&format!("/{idx}/_refresh"), json!({})).await;
    assert_eq!(st, StatusCode::OK);

    let (st, resp) = node
        .post(
            &format!("/{idx}/_search"),
            json!({
                "size": 10,
                "terminate_after": 1,
                "query": { "match_all": {} },
                "post_filter": { "term": { "cat": "a" } }
            }),
        )
        .await;
    assert_eq!(st, StatusCode::OK, "terminate_after + post_filter: {resp}");
    assert_eq!(resp["terminated_early"].as_bool(), Some(true), "{resp}");
    assert_eq!(
        resp["hits"]["hits"].as_array().expect("hits").len(),
        0,
        "post_filter must still exclude cat=b after terminate_after cap: {resp}"
    );
}

#[tokio::test]
async fn root_knn_excludes_child_vectors_with_non_knn_nested_field() {
    let node = Node::start().await;
    let idx = "knn_root_vs_float_nested";
    let (st, _) = node
        .put(
            &format!("/{idx}"),
            json!({
                "settings": { "number_of_shards": 1, "number_of_replicas": 0, "index.knn": true, "refresh_interval": -1 },
                "mappings": {
                    "properties": {
                        "v": {
                            "type": "knn_vector",
                            "dimension": 4,
                            "method": { "name": "hnsw", "space_type": "l2", "engine": "lucene" }
                        },
                        "items": {
                            "type": "nested",
                            "properties": {
                                "v": { "type": "float" }
                            }
                        }
                    }
                }
            }),
        )
        .await;
    assert_eq!(st, StatusCode::OK);
    for seg in 0..2 {
        let x = 1.0 - seg as f32 * 0.4;
        let (st, _) = node
            .put(
                &format!("/{idx}/_doc/{seg}"),
                json!({
                    "v": [x, 1.0 - x, 0.0, 0.0],
                    "items": [{ "v": [1.0, 0.0, 0.0, 0.0] }]
                }),
            )
            .await;
        assert_eq!(st, StatusCode::CREATED);
        let (st, _) = node.post(&format!("/{idx}/_refresh"), json!({})).await;
        assert_eq!(st, StatusCode::OK);
    }

    for phase in ["after_flush", "after_forcemerge"] {
        if phase == "after_forcemerge" {
            let (st, _) = node
                .post(&format!("/{idx}/_forcemerge?max_num_segments=1"), json!({}))
                .await;
            assert_eq!(st, StatusCode::OK);
        }
        let (st, resp) = node
            .post(
                &format!("/{idx}/_search"),
                json!({ "size": 1, "query": { "knn": { "v": { "vector": [1.0, 0.0, 0.0, 0.0], "k": 1 } } } }),
            )
            .await;
        assert_eq!(st, StatusCode::OK, "{phase}: {resp}");
        let hits = resp["hits"]["hits"].as_array().expect("hits");
        assert_eq!(hits.len(), 1, "{phase}: {resp}");
        assert_eq!(hits[0]["_id"].as_str(), Some("0"), "{phase}: {resp}");
    }
}

#[tokio::test]
async fn suggest_only_remote_skips_query_rewrite() {
    let data = Node::start().await;
    let coord = Node::start().await;
    let remote_addr = data.addr.to_string();
    coord
        ._engine
        .set_remote_cluster_allowlist(vec![remote_addr.clone()]);
    coord
        ._engine
        .register_static_remote_cluster(quorix_cluster::RemoteClusterConfig::new(
            "east",
            vec![remote_addr],
        ))
        .expect("register remote cluster");
    let idx = "suggest_remote_idx";
    let (st, _) = data
        .put(
            &format!("/{idx}/_doc/0?refresh=true"),
            json!({ "title": "hello world" }),
        )
        .await;
    assert_eq!(st, StatusCode::CREATED);

    let before = quorix_query::knn_rewrite::knn_rewrite_calls();
    let (st, resp) = coord
        .post(
            &format!("/east:{idx}/_search"),
            json!({
                "suggest": {
                    "s": { "text": "helo", "term": { "field": "title" } }
                }
            }),
        )
        .await;
    assert_eq!(st, StatusCode::OK, "suggest_only remote: {resp}");
    assert_eq!(quorix_query::knn_rewrite::knn_rewrite_calls() - before, 0);
}
