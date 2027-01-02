//! Aggregation behaviors that need a whole index: range fields, joins across segments and the
//! order of keyed histograms.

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

struct Reply {
    status: StatusCode,
    body: Bytes,
}

impl Reply {
    fn json(&self) -> Value {
        serde_json::from_slice(&self.body).unwrap_or_else(|e| {
            panic!(
                "response is not JSON ({e}): {}",
                String::from_utf8_lossy(&self.body)
            )
        })
    }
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
    async fn send(&self, method: &str, path: &str, body: &str) -> Reply {
        let req = Request::builder()
            .method(Method::from_bytes(method.as_bytes()).expect("method"))
            .uri(format!("http://{}{path}", self.addr))
            .header(CONTENT_TYPE, "application/json")
            .body(FullBytesBody::new(Bytes::copy_from_slice(body.as_bytes())))
            .expect("request");
        let stream = TcpStream::connect(self.addr).await.expect("connect");
        let (mut sender, conn) = hyper::client::conn::http1::handshake(TokioIo::new(stream))
            .await
            .expect("handshake");
        let conn_task = tokio::spawn(async move {
            let _ = conn.await;
        });
        let resp = sender.send_request(req).await.expect("send");
        let status = resp.status();
        let body = read_response_bytes(resp.into_body()).await;
        drop(sender);
        let _ = conn_task.await;
        Reply { status, body }
    }

    async fn shutdown(mut self) {
        if let Some(handle) = self.handle.take() {
            let _ = handle.shutdown_and_wait().await;
        }
    }
}

/// A one-shard index with these mappings; every batch of documents becomes its own segment.
async fn index(n: &Node, mappings: Value, batches: &[&[(&str, Value)]]) {
    let body = json!({
        "settings": {"index.number_of_shards": 1, "index.number_of_replicas": 0},
        "mappings": {"properties": mappings}
    });
    let r = n.send("PUT", "/idx", &body.to_string()).await;
    assert_eq!(r.status, StatusCode::OK, "create: {}", r.json());
    for batch in batches {
        for (id, doc) in *batch {
            let path = format!("/idx/_doc/{id}?routing=1");
            let r = n.send("PUT", &path, &doc.to_string()).await;
            assert_eq!(r.status, StatusCode::CREATED, "index: {}", r.json());
        }
        let r = n.send("POST", "/idx/_refresh", "").await;
        assert_eq!(r.status, StatusCode::OK);
    }
}

async fn search(n: &Node, body: Value) -> Value {
    let r = n.send("POST", "/idx/_search", &body.to_string()).await;
    assert_eq!(r.status, StatusCode::OK, "search: {}", r.json());
    r.json()
}

#[tokio::test]
async fn value_count_and_cardinality_take_the_ranges_of_a_document_as_one_value() {
    let n = node().await;
    index(
        &n,
        json!({"r": {"type": "integer_range"}}),
        &[
            &[(
                "1",
                json!({"r": [{"gte": 1, "lt": 12}, {"gte": 20, "lte": 30}]}),
            )],
            &[("2", json!({"r": {"gte": 1, "lte": 11}}))],
        ],
    )
    .await;
    let out = search(
        &n,
        json!({"size": 0, "aggs": {
            "count": {"value_count": {"field": "r"}},
            "distinct": {"cardinality": {"field": "r"}}
        }}),
    )
    .await;
    assert_eq!(out["aggregations"]["count"]["value"], 2);
    assert_eq!(out["aggregations"]["distinct"]["value"], 2);
    n.shutdown().await;
}

#[tokio::test]
async fn joins_in_filters_reach_relatives_in_other_segments() {
    let n = node().await;
    index(
        &n,
        json!({"j": {"type": "join", "relations": {"q": "a"}}, "t": {"type": "keyword"}}),
        &[
            &[("1", json!({"j": "q", "t": "parent"}))],
            &[(
                "2",
                json!({"j": {"name": "a", "parent": "1"}, "t": "child"}),
            )],
        ],
    )
    .await;
    let parents = json!({"has_child": {"type": "a", "query": {"match_all": {}}}});
    let children = json!({"has_parent": {"parent_type": "q", "query": {"match_all": {}}}});
    let out = search(
        &n,
        json!({"size": 0, "aggs": {
            "one": {"filter": parents},
            "named": {"filters": {"filters": {"p": parents, "c": children}}},
            "matrix": {"adjacency_matrix": {"filters": {"p": parents}}}
        }}),
    )
    .await;
    let aggs = &out["aggregations"];
    assert_eq!(aggs["one"]["doc_count"], 1);
    assert_eq!(aggs["named"]["buckets"]["p"]["doc_count"], 1);
    assert_eq!(aggs["named"]["buckets"]["c"]["doc_count"], 1);
    assert_eq!(aggs["matrix"]["buckets"][0]["doc_count"], 1);

    let out = search(
        &n,
        json!({"query": parents, "size": 0, "aggs": {"all": {"value_count": {"field": "t"}}}}),
    )
    .await;
    assert_eq!(out["hits"]["total"]["value"], 1);
    assert_eq!(out["aggregations"]["all"]["value"], 1);

    let out = search(&n, json!({"post_filter": children})).await;
    assert_eq!(out["hits"]["total"]["value"], 1);
    n.shutdown().await;
}

#[tokio::test]
async fn scripted_metric_takes_stored_and_inline_script_objects() {
    let n = node().await;
    index(
        &n,
        json!({"v": {"type": "integer"}}),
        &[&[("1", json!({"v": 3})), ("2", json!({"v": 4}))]],
    )
    .await;
    let r = n
        .send(
            "PUT",
            "/_scripts/add",
            r#"{"script":{"lang":"painless","source":"state.s.add(doc['v'].value * params.k)"}}"#,
        )
        .await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.json());
    let out = search(
        &n,
        json!({"size": 0, "aggs": {"m": {"scripted_metric": {
            "init_script": {"source": "state.s = []"},
            "map_script": {"id": "add", "params": {"k": 10}},
            "combine_script": {"source": "long t = 0; for (x in state.s) { t += x } return t"},
            "reduce_script": {"source": "long t = 0; for (x in states) { t += x } return t"}
        }}}}),
    )
    .await;
    assert_eq!(out["aggregations"]["m"]["value"], 70);
    n.shutdown().await;
}

#[tokio::test]
async fn top_hits_below_nested_shows_the_fields_of_the_nested_documents() {
    let n = node().await;
    index(
        &n,
        json!({"c": {"type": "nested", "properties": {
            "who": {"type": "keyword"}, "stars": {"type": "integer"}
        }}}),
        &[&[(
            "1",
            json!({"c": [{"who": "a", "stars": 1}, {"who": "b", "stars": 2}]}),
        )]],
    )
    .await;
    let out = search(
        &n,
        json!({"size": 0, "aggs": {"c": {"nested": {"path": "c"}, "aggs": {"top": {"top_hits": {
            "size": 5,
            "sort": [{"c.stars": "desc"}],
            "docvalue_fields": ["c.who"],
            "fields": ["c.stars"],
            "script_fields": {"twice": {"script": "doc['c.stars'].value * 2"}}
        }}}}}}),
    )
    .await;
    let hits = &out["aggregations"]["c"]["top"]["hits"]["hits"];
    assert_eq!(hits[0]["fields"]["c.who"], json!(["b"]), "{hits}");
    assert_eq!(hits[0]["fields"]["twice"], json!([4]), "{hits}");
    assert_eq!(hits[1]["fields"]["c.who"], json!(["a"]), "{hits}");
    n.shutdown().await;
}

#[tokio::test]
async fn date_statistics_refuse_a_number_format() {
    let n = node().await;
    index(
        &n,
        json!({"d": {"type": "date"}}),
        &[&[("1", json!({"d": "2024-01-01"}))]],
    )
    .await;
    for kind in ["stats", "percentiles"] {
        let mut stat = serde_json::Map::new();
        stat.insert(kind.to_owned(), json!({"field": "d", "format": "#.00"}));
        let body = json!({"size": 0, "aggs": {"s": stat}}).to_string();
        let out = n.send("POST", "/idx/_search", &body).await.json();
        assert!(
            out.to_string().contains("reserved character"),
            "{kind}: {out}"
        );
    }
    n.shutdown().await;
}

#[tokio::test]
async fn keyed_histograms_keep_the_order_of_the_request() {
    let n = node().await;
    index(
        &n,
        json!({"n": {"type": "long"}}),
        &[&[
            ("1", json!({"n": 0})),
            ("2", json!({"n": 2})),
            ("3", json!({"n": 4})),
        ]],
    )
    .await;
    // The text is read, since a parsed object has no order of its own.
    let keyed = json!({"field": "n", "interval": 2, "keyed": true, "order": {"_key": "desc"}});
    // `top_hits` makes the answer be read and written again.
    let top = json!({"t": {"top_hits": {"size": 1}}});
    // `typed_keys` renames the aggregations and `meta` adds to them after they were written.
    for (query, histogram) in [
        ("", json!({"histogram": keyed})),
        ("", json!({"histogram": keyed, "aggs": top})),
        ("?typed_keys=true", json!({"histogram": keyed, "aggs": top})),
        ("", json!({"histogram": keyed, "meta": {"m": 1}})),
    ] {
        let body = json!({"size": 0, "aggs": {"h": histogram}});
        let path = format!("/idx/_search{query}");
        let reply = n.send("POST", &path, &body.to_string()).await;
        let text = String::from_utf8_lossy(&reply.body).into_owned();
        let at = |key: &str| text.find(&format!("\"{key}\":{{")).expect("bucket");
        assert!(at("4.0") < at("2.0") && at("2.0") < at("0.0"), "{text}");
    }
    n.shutdown().await;
}

#[tokio::test]
async fn numeric_terms_keep_unmatched_values_with_min_doc_count_zero() {
    let n = node().await;
    index(
        &n,
        json!({"n": {"type": "long"}}),
        &[&[("1", json!({"n": 1})), ("2", json!({"n": 2}))]],
    )
    .await;
    let out = search(
        &n,
        json!({"size": 0, "aggs": {"w": {"filter": {"match_none": {}}, "aggs": {
            "t": {"terms": {"field": "n", "min_doc_count": 0}}
        }}}}),
    )
    .await;
    assert_eq!(
        out["aggregations"]["w"]["t"]["buckets"],
        json!([{"key": 1, "doc_count": 0}, {"key": 2, "doc_count": 0}])
    );
    n.shutdown().await;
}

#[tokio::test]
async fn an_empty_index_formats_and_refuses_as_its_mapping_says() {
    let n = node().await;
    index(
        &n,
        json!({
            "d": {"type": "date", "format": "yyyy-MM-dd"},
            "b": {"type": "boolean"},
            "k": {"type": "keyword"}
        }),
        &[],
    )
    .await;
    let out = search(
        &n,
        json!({"size": 0, "aggs": {
            "d": {"sum": {"field": "d"}},
            "b": {"sum": {"field": "b"}},
            "r": {"date_range": {"field": "d", "ranges": [{"to": "2024-03-01"}]}}
        }}),
    )
    .await;
    let aggs = &out["aggregations"];
    assert_eq!(aggs["d"]["value_as_string"], "1970-01-01", "{aggs}");
    assert_eq!(aggs["b"]["value_as_string"], "false", "{aggs}");
    assert_eq!(
        aggs["r"]["buckets"][0]["to_as_string"], "2024-03-01",
        "{aggs}"
    );

    for (body, reason) in [
        (
            json!({"avg": {"field": "k"}}),
            "Field [k] of type [keyword] is not supported for aggregation [avg]",
        ),
        (
            json!({"median_absolute_deviation": {"field": "d"}}),
            "Field [d] of type [date] is not supported for aggregation [median_absolute_deviation]",
        ),
        (
            json!({"missing": {"field": "nope"},
                "aggs": {"v": {"variable_width_histogram": {"field": "d", "buckets": 2}}}}),
            "[variable_width_histogram] cannot be nested",
        ),
    ] {
        let body = json!({"size": 0, "aggs": {"m": body}}).to_string();
        let r = n.send("POST", "/idx/_search", &body).await;
        assert_eq!(r.status, StatusCode::BAD_REQUEST, "{}", r.json());
        assert!(r.json().to_string().contains(reason), "{}", r.json());
    }

    let body = json!({"size": 0, "aggs": {"m": {"scripted_metric": {
        "map_script": {"id": "nobody"}, "combine_script": "1", "reduce_script": "1"
    }}}});
    let r = n.send("POST", "/idx/_search", &body.to_string()).await;
    assert_eq!(r.status, StatusCode::NOT_FOUND, "{}", r.json());
    assert_eq!(
        r.json()["error"]["root_cause"][0]["type"],
        "resource_not_found_exception"
    );
    n.shutdown().await;
}

#[tokio::test]
async fn a_document_counts_once_in_a_bucket_that_several_of_its_values_reach() {
    let n = node().await;
    index(
        &n,
        json!({
            "n": {"type": "integer"},
            "d": {"type": "date"},
            "ip": {"type": "ip"}
        }),
        &[&[(
            "1",
            json!({
                "n": [3, 3, 4, 20],
                "d": ["2026-01-01", "2026-01-02", "2026-03-01"],
                "ip": ["10.0.0.1", "10.0.0.2", "10.0.1.1"]
            }),
        )]],
    )
    .await;
    let out = search(
        &n,
        json!({"size": 0, "aggs": {
            "t": {"terms": {"field": "n", "order": {"_key": "asc"}}},
            "r": {"range": {"field": "n", "ranges": [{"to": 10}, {"from": 10}]}},
            "d": {"date_range": {"field": "d", "ranges": [{"to": "2026-02-01"}, {"from": "2026-02-01"}]}},
            "ip": {"ip_range": {"field": "ip", "ranges": [{"to": "10.0.1.0"}, {"from": "10.0.1.0"}]}}
        }}),
    )
    .await;
    for (agg, buckets) in [("t", 3), ("r", 2), ("d", 2), ("ip", 2)] {
        let counts: Vec<_> = out["aggregations"][agg]["buckets"]
            .as_array()
            .expect("buckets")
            .iter()
            .map(|b| b["doc_count"].as_u64())
            .collect();
        assert_eq!(counts, vec![Some(1); buckets], "{agg}: {out}");
    }
    n.shutdown().await;
}

#[tokio::test]
async fn top_hits_sort_by_the_mode_of_the_values() {
    let n = node().await;
    index(
        &n,
        json!({"n": {"type": "integer"}, "k": {"type": "keyword"}}),
        &[&[
            ("1", json!({"n": [1, 9]})),
            ("2", json!({"n": [4, 5]})),
            ("3", json!({"n": 7})),
        ]],
    )
    .await;
    for (sort, first, key) in [
        (json!({"n": "asc"}), "1", 1),
        (json!({"n": "desc"}), "1", 9),
        (json!({"n": {"order": "desc", "mode": "min"}}), "3", 7),
        (json!({"n": {"order": "asc", "mode": "max"}}), "2", 5),
        (json!({"n": {"order": "desc", "mode": "sum"}}), "1", 10),
        (json!({"n": {"order": "desc", "mode": "avg"}}), "3", 7),
        (json!({"n": {"order": "asc", "mode": "median"}}), "1", 5),
    ] {
        let out = search(
            &n,
            json!({"size": 0, "aggs": {"a": {"top_hits": {"size": 1, "sort": [sort]}}}}),
        )
        .await;
        let hit = &out["aggregations"]["a"]["hits"]["hits"][0];
        assert_eq!(hit["_id"], first, "{sort}: {hit}");
        assert_eq!(hit["sort"], json!([key]), "{sort}: {hit}");
    }
    for sort in [
        json!({"n": {"mode": "most"}}),
        json!({"k": {"mode": "sum"}}),
    ] {
        let body = json!({"aggs": {"a": {"top_hits": {"sort": [sort]}}}});
        let r = n.send("POST", "/idx/_search", &body.to_string()).await;
        assert_eq!(r.status, StatusCode::BAD_REQUEST, "{}", r.json());
    }
    n.shutdown().await;
}

#[tokio::test]
async fn field_types_without_numbers_are_refused_with_and_without_documents() {
    let n = node().await;
    index(
        &n,
        json!({
            "g": {"type": "geo_point"},
            "r": {"type": "integer_range"},
            "t": {"type": "text"},
            "k": {"type": "keyword"}
        }),
        &[],
    )
    .await;
    for (agg, reason) in [
        (json!({"terms": {"field": "g"}}), "aggregation [terms]"),
        (
            json!({"rare_terms": {"field": "r"}}),
            "aggregation [rare_terms]",
        ),
        (
            json!({"percentiles": {"field": "r"}}),
            "aggregation [percentiles]",
        ),
        (
            json!({"percentile_ranks": {"field": "g", "values": [1]}}),
            "aggregation [percentile_ranks]",
        ),
        (
            json!({"histogram": {"field": "g", "interval": 1}}),
            "aggregation [histogram]",
        ),
        (
            json!({"geo_bounds": {"field": "k"}}),
            "aggregation [geo_bounds]",
        ),
        (
            json!({"median_absolute_deviation": {"field": "t"}}),
            "Text fields are not optimised",
        ),
    ] {
        let body = json!({"size": 0, "aggs": {"m": agg}}).to_string();
        let r = n.send("POST", "/idx/_search", &body).await;
        assert_eq!(r.status, StatusCode::BAD_REQUEST, "{agg}: {}", r.json());
        assert!(r.json().to_string().contains(reason), "{}", r.json());
    }
    n.shutdown().await;
}

#[tokio::test]
async fn statistics_of_a_boolean_show_booleans() {
    let n = node().await;
    index(
        &n,
        json!({"b": {"type": "boolean"}}),
        &[&[("1", json!({"b": true})), ("2", json!({"b": true}))]],
    )
    .await;
    let out = search(
        &n,
        json!({"size": 0, "aggs": {
            "e": {"extended_stats": {"field": "b"}},
            "p": {"percentiles": {"field": "b", "percents": [50]}}
        }}),
    )
    .await;
    let aggs = &out["aggregations"];
    assert_eq!(aggs["e"]["avg_as_string"], true, "{aggs}");
    assert_eq!(aggs["e"]["sum_of_squares_as_string"], true, "{aggs}");
    assert_eq!(aggs["e"]["variance_as_string"], false, "{aggs}");
    assert_eq!(aggs["e"]["std_deviation_as_string"], "false", "{aggs}");
    assert_eq!(aggs["p"]["values"]["50.0_as_string"], "true", "{aggs}");
    n.shutdown().await;
}

#[tokio::test]
async fn a_source_clause_shows_the_source_beside_stored_fields() {
    let n = node().await;
    index(
        &n,
        json!({
            "t": {"type": "text", "store": true},
            "o": {"properties": {"k": {"type": "keyword", "store": true}}},
            "n": {"type": "integer"}
        }),
        &[&[("1", json!({"t": "red", "o": {"k": "a"}, "n": 1}))]],
    )
    .await;
    for (request, fields, source) in [
        (
            json!({"stored_fields": ["t"]}),
            json!({"t": ["red"]}),
            Value::Null,
        ),
        (
            json!({"stored_fields": ["t"], "_source": true}),
            json!({"t": ["red"]}),
            json!({"t": "red", "o": {"k": "a"}, "n": 1}),
        ),
        (
            json!({"stored_fields": ["t"], "_source": ["n"]}),
            json!({"t": ["red"]}),
            json!({"n": 1}),
        ),
        (
            json!({"stored_fields": ["*"]}),
            json!({"t": ["red"], "o.k": ["a"]}),
            Value::Null,
        ),
        (
            json!({"stored_fields": ["o.*"]}),
            json!({"o.k": ["a"]}),
            Value::Null,
        ),
    ] {
        let out = search(&n, request.clone()).await;
        let hit = &out["hits"]["hits"][0];
        assert_eq!(hit["fields"], fields, "{request}: {hit}");
        assert_eq!(hit["_source"], source, "{request}: {hit}");
        let out = search(&n, json!({"size": 0, "aggs": {"a": {"top_hits": request}}})).await;
        let hit = &out["aggregations"]["a"]["hits"]["hits"][0];
        assert_eq!(hit["fields"], fields, "top_hits {request}: {hit}");
        assert_eq!(hit["_source"], source, "top_hits {request}: {hit}");
    }
    n.shutdown().await;
}

#[tokio::test]
async fn multi_match_joins_fields_like_their_analyzers_and_tie_breaker_say() {
    let n = node().await;
    index(
        &n,
        json!({"t": {"type": "text"}, "u": {"type": "text"}, "k": {"type": "keyword"}}),
        &[&[
            ("1", json!({"t": "red", "u": "red", "k": "x"})),
            ("2", json!({"t": "blue", "u": "blue", "k": "red apple"})),
            ("3", json!({"t": "red apple", "u": "green", "k": "y"})),
        ]],
    )
    .await;
    // A keyword takes the whole text as one term, beside the text fields that share their terms.
    let out = search(
        &n,
        json!({"query": {"multi_match": {
            "query": "red apple", "type": "cross_fields", "operator": "and", "fields": ["t", "u", "k"]
        }}, "sort": ["_doc"]}),
    )
    .await;
    let ids: Vec<_> = out["hits"]["hits"]
        .as_array()
        .expect("hits")
        .iter()
        .map(|h| h["_id"].as_str().unwrap_or_default().to_owned())
        .collect();
    assert_eq!(ids, ["2", "3"], "{out}");

    for (tie_breaker, score) in [
        (None, 2.0),
        (Some(1.0), 2.0),
        (Some(0.5), 1.5),
        (Some(0.0), 1.0),
    ] {
        let mut multi_match = json!({
            "query": "re", "type": "bool_prefix", "fields": ["t", "u"]
        });
        if let Some(value) = tie_breaker {
            multi_match["tie_breaker"] = json!(value);
        }
        let out = search(
            &n,
            json!({"query": {"bool": {
                "must": {"multi_match": multi_match},
                "filter": {"ids": {"values": ["1"]}}
            }}}),
        )
        .await;
        assert_eq!(out["hits"]["max_score"], score, "{tie_breaker:?}: {out}");
    }
    n.shutdown().await;
}

#[tokio::test]
async fn filters_agg_uses_index_custom_analyzer() {
    let n = node().await;
    let body = json!({
        "settings": {
            "index.number_of_shards": 1,
            "index.number_of_replicas": 0,
            "analysis": {
                "analyzer": {
                    "turkish_custom": {
                        "type": "custom",
                        "tokenizer": "standard",
                        "filter": ["turkish_lower"]
                    }
                },
                "filter": {
                    "turkish_lower": {
                        "type": "lowercase",
                        "language": "turkish"
                    }
                }
            }
        },
        "mappings": {
            "properties": {
                "body": {"type": "text", "analyzer": "turkish_custom"}
            }
        }
    });
    let r = n.send("PUT", "/tr_idx", &body.to_string()).await;
    assert_eq!(r.status, StatusCode::OK, "create: {}", r.json());
    let r = n
        .send(
            "PUT",
            "/tr_idx/_doc/1?routing=1",
            &json!({"body": "\u{0130}stanbul"}).to_string(),
        )
        .await;
    assert_eq!(r.status, StatusCode::CREATED, "index: {}", r.json());
    let r = n.send("POST", "/tr_idx/_refresh", "").await;
    assert_eq!(r.status, StatusCode::OK);

    let r = n
        .send(
            "POST",
            "/tr_idx/_search",
            &json!({
                "query": {"match_all": {}},
                "aggs": {
                    "f": {
                        "filters": {
                            "filters": {
                                "tr": {"match": {"body": "\u{0130}stanbul"}}
                            }
                        }
                    }
                }
            })
            .to_string(),
        )
        .await;
    assert_eq!(r.status, StatusCode::OK, "search: {}", r.json());
    let out = r.json();
    assert_eq!(
        out["aggregations"]["f"]["buckets"]["tr"]["doc_count"], 1,
        "{out}"
    );
    n.shutdown().await;
}
