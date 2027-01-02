//! End-to-end HTTP integration tests:
//! stored scripts CRUD, `/ _scripts/painless/_execute` across all 4 contexts,
//! S3-FIFO cache/rate limiter behavior over HTTP (429 circuit_breaking_exception),
//! and dynamic `script.cache.max_size` / `script.max_compilations_rate` settings.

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

struct Node {
    addr: SocketAddr,
    conn: tokio::sync::Mutex<Option<hyper::client::conn::http1::SendRequest<FullBytesBody>>>,
    handle: Option<ServerHandle>,
    engine: Arc<SingleNodeEngine>,
}

impl Node {
    async fn start() -> Self {
        let engine = quorix_http::new_engine().expect("engine");
        let config = HttpServerConfig::default()
            .with_bind_addr(SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0))
            .with_header_read_timeout(Duration::from_secs(5));
        let info = config.handshake.clone();
        let server = QuorixHttpServer::bind(config, breakers())
            .await
            .expect("bind");
        let addr = server.local_addr();
        let handler = Arc::new(UnifiedHttpHandler::new(Arc::clone(&engine), info));
        let handle = server.start(handler);
        Self {
            addr,
            conn: tokio::sync::Mutex::new(None),
            handle: Some(handle),
            engine,
        }
    }

    async fn send(&self, method: Method, uri: &str, body: &str) -> (StatusCode, Value) {
        let mut conn = self.conn.lock().await;
        if let Some(sender) = conn.as_mut()
            && (sender.is_closed() || sender.ready().await.is_err())
        {
            *conn = None;
        }
        if conn.is_none() {
            let stream = TcpStream::connect(self.addr).await.expect("connect");
            let (sender, driver) = hyper::client::conn::http1::handshake(TokioIo::new(stream))
                .await
                .expect("handshake");
            tokio::spawn(async move {
                let _ = driver.await;
            });
            *conn = Some(sender);
        }
        let sender = conn.as_mut().expect("connection initialized");
        let mut req = Request::builder()
            .method(method)
            .uri(uri)
            .header("host", "127.0.0.1")
            .body(FullBytesBody::new(Bytes::from(body.to_owned())))
            .expect("request");
        if !body.is_empty() {
            req.headers_mut()
                .insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
        }
        let resp = sender.send_request(req).await.expect("send");
        let close = resp
            .headers()
            .get(hyper::header::CONNECTION)
            .is_some_and(|v| v.as_bytes().eq_ignore_ascii_case(b"close"));
        let status = resp.status();
        let bytes = read_response_bytes(resp.into_body()).await;
        if close {
            *conn = None;
        }
        let json: Value = serde_json::from_slice(&bytes)
            .unwrap_or_else(|e| panic!("invalid JSON from {uri} ({status}): {e}: {:?}", bytes));
        (status, json)
    }

    async fn shutdown(mut self) {
        *self.conn.lock().await = None;
        if let Some(handle) = self.handle.take() {
            handle.shutdown_and_wait().await.expect("shutdown");
        }
    }
}

#[tokio::test]
async fn stored_scripts_crud_and_validation() {
    let node = Node::start().await;

    // PUT create.
    let (status, json) = node
        .send(
            Method::PUT,
            "/_scripts/my-script",
            r#"{"script":{"lang":"painless","source":"return params.x + 1;"}}"#,
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(json, serde_json::json!({ "acknowledged": true }));

    // GET returns stored script.
    let (status, json) = node.send(Method::GET, "/_scripts/my-script", "").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        json,
        serde_json::json!({
            "_id": "my-script",
            "found": true,
            "script": {
                "lang": "painless",
                "source": "return params.x + 1;"
            }
        })
    );

    // POST updates stored script; legacy string script body is accepted.
    let (status, json) = node
        .send(
            Method::POST,
            "/_scripts/my-script",
            r#"{"script":"return 2 + 2;"}"#,
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(json["acknowledged"], true);

    let (status, json) = node.send(Method::GET, "/_scripts/my-script", "").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(json["script"]["source"], "return 2 + 2;");

    // PUT with explicit context.
    let (status, json) = node
        .send(
            Method::PUT,
            "/_scripts/my-script/score",
            r#"{"script":{"lang":"painless","source":"return _score + 1.0;"}}"#,
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(json["acknowledged"], true);

    let (status, json) = node.send(Method::GET, "/_scripts/my-script", "").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(json["script"]["source"], "return _score + 1.0;");

    // OpenSearch 3.10.1 accepts PUT /_scripts/{id} without compile-time Painless validation.
    let (status, json) = node
        .send(
            Method::PUT,
            "/_scripts/broken-script",
            r#"{"script":{"lang":"painless","source":"return 1 + ;"}}"#,
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(json["acknowledged"], true);

    let (status, json) = node.send(Method::GET, "/_scripts/broken-script", "").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(json["script"]["source"], "return 1 + ;");

    let (status, json) = node
        .send(Method::DELETE, "/_scripts/broken-script", "")
        .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(json["acknowledged"], true);

    // Unknown context returns 400.
    let (status, _json) = node
        .send(
            Method::PUT,
            "/_scripts/bad-context/unknown_context",
            r#"{"script":{"source":"return 1;"}}"#,
        )
        .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);

    // Missing script GET returns 404 `{_id, found:false}`.
    let (status, json) = node.send(Method::GET, "/_scripts/does-not-exist", "").await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    assert_eq!(
        json,
        serde_json::json!({ "_id": "does-not-exist", "found": false })
    );

    // DELETE succeeds once, then 404 resource_not_found_exception.
    let (status, json) = node.send(Method::DELETE, "/_scripts/my-script", "").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(json["acknowledged"], true);

    let (status, json) = node.send(Method::DELETE, "/_scripts/my-script", "").await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    assert_eq!(json["error"]["type"], "resource_not_found_exception");

    let (status, json) = node.send(Method::GET, "/_scripts/my-script", "").await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    assert_eq!(
        json,
        serde_json::json!({ "_id": "my-script", "found": false })
    );

    node.shutdown().await;
}

#[tokio::test]
async fn execute_painless_test_context_with_params() {
    let node = Node::start().await;
    let (status, json) = node
        .send(
            Method::POST,
            "/_scripts/painless/_execute",
            r#"{
                "script": {
                    "source": "return params.message;",
                    "params": {"message": "hello"}
                },
                "context": "painless_test"
            }"#,
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(json["result"], "hello");

    // GET route is also wired in the OpenAPI table.
    let (status, json) = node
        .send(
            Method::GET,
            "/_scripts/painless/_execute",
            r#"{
                "script": {"source": "return params.a + params.b;", "params": {"a": 2, "b": 3}}
            }"#,
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(json["result"], "5");

    node.shutdown().await;
}

#[tokio::test]
async fn execute_score_context_binds_score_and_params() {
    let node = Node::start().await;
    let (status, json) = node
        .send(
            Method::POST,
            "/_scripts/painless/_execute",
            r#"{
                "script": {
                    "source": "return _score + params.bonus;",
                    "params": {"bonus": 1.5}
                },
                "context": "score",
                "context_setup": {"index": "test", "_score": 2.5}
            }"#,
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    assert!(
        json["result"].is_f64(),
        "score result must serialize as a JSON float: {json}"
    );
    let score = json["result"]
        .as_f64()
        .expect("score result must be a float");
    assert!(
        (score - 4.0).abs() < 1e-6,
        "unexpected score result {score}"
    );
    node.shutdown().await;
}

#[tokio::test]
async fn execute_filter_context_returns_boolean_from_document() {
    let node = Node::start().await;
    let (status, json) = node
        .send(
            Method::POST,
            "/_scripts/painless/_execute",
            r#"{
                "script": {"source": "return doc['views'].value > 5;"},
                "context": "filter",
                "context_setup": {
                    "index": "test",
                    "document": {"views": 10}
                }
            }"#,
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(json["result"], true);

    let (status, json) = node
        .send(
            Method::POST,
            "/_scripts/painless/_execute",
            r#"{
                "script": {"source": "return doc['views'].value > 5;"},
                "context": "filter",
                "context_setup": {
                    "index": "test",
                    "document": {"views": 2}
                }
            }"#,
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(json["result"], false);

    node.shutdown().await;
}

#[tokio::test]
async fn execute_field_context_returns_array_from_document() {
    let node = Node::start().await;
    let (status, json) = node
        .send(
            Method::POST,
            "/_scripts/painless/_execute",
            r#"{
                "script": {"source": "return doc['price'].value * 2;"},
                "context": "field",
                "context_setup": {
                    "index": "test",
                    "document": {"price": 10.5}
                }
            }"#,
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    let result = json["result"]
        .as_array()
        .expect("field result must be array");
    assert_eq!(result.len(), 1);
    let value = result[0].as_f64().expect("numeric field result");
    assert!(
        (value - 21.0).abs() < 1e-6,
        "unexpected field result {value}"
    );

    node.shutdown().await;
}

#[tokio::test]
async fn execute_rate_limiter_returns_429_and_cached_hits_bypass_limit() {
    let node = Node::start().await;

    let (status, _json) = node
        .send(
            Method::PUT,
            "/_cluster/settings",
            r#"{"persistent":{"script.max_compilations_rate":"2/5m"}}"#,
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    let limit = node.engine.script_cache().rate_limit();
    assert_eq!(limit.max_compilations, 2);
    assert_eq!(limit.window, Duration::from_secs(300));

    for i in 0..2 {
        let body = format!(
            r#"{{"script":{{"source":"return {};"}},"context":"painless_test"}}"#,
            i + 1
        );
        let (status, json) = node
            .send(Method::POST, "/_scripts/painless/_execute", &body)
            .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(json["result"], format!("{}", i + 1));
    }

    // 3rd distinct uncached script within the window is rejected with 429.
    let (status, json) = node
        .send(
            Method::POST,
            "/_scripts/painless/_execute",
            r#"{"script":{"source":"return 3;"},"context":"painless_test"}"#,
        )
        .await;
    assert_eq!(status, StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(json["error"]["type"], "circuit_breaking_exception");
    assert_eq!(json["status"], 429);

    // Already-cached script still executes while the limiter is saturated.
    let (status, json) = node
        .send(
            Method::POST,
            "/_scripts/painless/_execute",
            r#"{"script":{"source":"return 1;"},"context":"painless_test"}"#,
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(json["result"], "1");

    let stats = node.engine.script_cache().stats();
    assert_eq!(stats.compilations, 2);
    assert_eq!(stats.compilation_limit_triggered, 1);
    assert_eq!(stats.hits, 1);

    // Resetting the rate setting restores compilation (and clearing/resetting window
    // is covered by unit tests with the injectable clock).
    let (status, _json) = node
        .send(
            Method::PUT,
            "/_cluster/settings",
            r#"{"persistent":{"script.max_compilations_rate":"use-context"}}"#,
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        node.engine.script_cache().rate_limit().max_compilations,
        150
    );

    // Invalid rate value is rejected with 400.
    let (status, json) = node
        .send(
            Method::PUT,
            "/_cluster/settings",
            r#"{"persistent":{"script.max_compilations_rate":"not-a-rate"}}"#,
        )
        .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(json["error"]["type"], "illegal_argument_exception");

    node.shutdown().await;
}

#[tokio::test]
async fn script_cache_max_size_is_a_static_setting() {
    let node = Node::start().await;

    let (status, json) = node
        .send(
            Method::PUT,
            "/_cluster/settings",
            r#"{"persistent":{"script.cache.max_size":2}}"#,
        )
        .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(json["error"]["type"], "settings_exception");
    assert_eq!(
        json["error"]["reason"],
        "persistent setting [script.cache.max_size], not dynamically updateable"
    );
    assert_eq!(
        node.engine.script_cache().config().max_size,
        quorix_search::quorix_painless::DEFAULT_SCRIPT_CACHE_MAX_SIZE
    );

    node.shutdown().await;
}

/// Scripts that are a plain calculation run without the interpreter. A loop around nothing in
/// front of the same script sends it to the interpreter, and both have to answer the same.
#[tokio::test]
async fn plain_scripts_answer_like_the_interpreter() {
    let node = Node::start().await;
    let mapping = json!({
        "settings": {"number_of_shards": 1, "number_of_replicas": 0},
        "mappings": {"properties": {
            "i": {"type": "integer"}, "l": {"type": "long"}, "u": {"type": "unsigned_long"},
            "f": {"type": "float"}, "d": {"type": "double"}, "b": {"type": "boolean"},
            "k": {"type": "keyword"}, "t": {"type": "date"}, "n": {"type": "date_nanos"},
            "ip": {"type": "ip"}, "g": {"type": "geo_point"},
        }}
    });
    let documents = [
        json!({"i": 7, "l": 9_007_199_254_740_993_i64, "u": 18_446_744_073_709_551_615_u64, "f": 0.1,
               "d": 2.5, "b": true, "k": "blue", "t": "2024-02-29T13:14:15.678Z",
               "n": "2024-02-29T13:14:15.123456789Z", "ip": "10.0.0.1", "g": "41.1,29.0"}),
        json!({"i": -3, "l": -5, "u": 3, "f": -2.75, "d": 0.0, "b": false, "k": "çğ😀",
               "t": "1969-12-31T23:59:59.999Z", "n": "1970-01-01T00:00:00Z", "ip": "::1", "g": "0,0"}),
        json!({"i": 0, "l": i64::MAX, "u": 0, "f": 3.0e10, "d": -1.0e300, "b": true, "k": "",
               "t": "2000-01-01", "n": "2000-01-01", "ip": "10.0.0.2", "g": "-10,-20"}),
    ];
    // Every document has one value per field in `whole`; `gaps` has missing and several values.
    for index in ["whole", "gaps"] {
        let (status, body) = node
            .send(Method::PUT, &format!("/{index}"), &mapping.to_string())
            .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        for (id, document) in documents.iter().enumerate() {
            node.send(
                Method::PUT,
                &format!("/{index}/_doc/{id}"),
                &document.to_string(),
            )
            .await;
        }
    }
    for (id, document) in [
        json!({}),
        json!({"i": [5, 2, 5], "l": [2, 1], "f": [1.5, 0.5], "d": [4.0, 3.0], "b": [true, false],
               "k": ["red", "blue", "red"], "t": ["2024-01-02", "2023-01-01"]}),
    ]
    .iter()
    .enumerate()
    {
        node.send(
            Method::PUT,
            &format!("/gaps/_doc/x{id}"),
            &document.to_string(),
        )
        .await;
    }
    node.send(Method::POST, "/_refresh", "").await;

    let mut sources: Vec<String> = Vec::new();
    let numbers = [
        "doc['i'].value",
        "doc['l'].value",
        "doc['f'].value",
        "doc['d'].value",
        "params.w",
        "params.x",
        "3",
        "7L",
        "0.1f",
        "2.5",
        "0",
        "0.0",
        "-1",
    ];
    for (at, left) in numbers.iter().enumerate() {
        for (step, op) in ["+", "-", "*", "/", "%", "<", "<=", ">", ">=", "==", "!="]
            .iter()
            .enumerate()
        {
            let right = numbers[(at + step * 5 + 1) % numbers.len()];
            sources.push(format!("{left} {op} {right}"));
        }
        for call in [
            "abs", "sqrt", "log", "log10", "log1p", "exp", "floor", "ceil",
        ] {
            sources.push(format!("Math.{call}({left})"));
        }
        let right = numbers[(at + 4) % numbers.len()];
        for call in ["max", "min", "pow"] {
            sources.push(format!("Math.{call}({left}, {right})"));
        }
        sources.push(format!("-({left})"));
        sources.push(format!("(int) ({left})"));
        sources.push(format!("(long) ({left})"));
        sources.push(format!("(float) ({left})"));
        sources.push(format!("(double) ({left})"));
        sources.push(format!("{left} > 1 ? {left} : {right}"));
    }
    for field in [
        "i", "l", "u", "f", "d", "b", "k", "t", "n", "ip", "g", "none",
    ] {
        for tail in ["value", "size()", "empty", "isEmpty()", "length"] {
            sources.push(format!("doc['{field}'].{tail}"));
        }
        sources.push(format!("doc['{field}'].size() == 0 ? 1 : 2"));
        sources.push(format!("doc['{field}'].value == doc['{field}'].value"));
        sources.push(format!("doc['{field}'].value == 'blue'"));
        sources.push(format!("doc['{field}'].value > 2"));
    }
    for date in ["doc['t'].value", "doc['n'].value"] {
        for tail in [
            "getYear()",
            "getMonthValue()",
            "getDayOfMonth()",
            "getDayOfYear()",
            "getHour()",
            "getMinute()",
            "getSecond()",
            "year",
            "monthValue",
            "dayOfMonth",
            "hour",
            "minute",
            "second",
            "dayOfYear",
            "toInstant().toEpochMilli()",
            "getDayOfWeek()",
            "nano",
        ] {
            sources.push(format!("{date}.{tail}"));
        }
    }
    sources.extend(
        [
            "doc['b'].value && doc['i'].value > 1",
            "doc['b'].value || doc['i'].value > 1",
            "!doc['b'].value",
            "doc['b'].value == params.y",
            "doc[params.name].value * 2",
            "doc['k'].value.length()",
            "doc['k'].value == params.s",
            "doc['k'].value != 'blue'",
            "doc['k'].value + 'x'",
            "doc.containsKey('i')",
            "params.missing",
            "params.w + params.missing",
            "doc['i'].size() == 0 || doc['d'].size() == 0 ? 0 : doc['i'].value * doc['d'].value",
            "int a = 5; long b = a * 2; return b + doc['i'].value",
            "int a = 2147483647; return a + 1",
            "long a = 9223372036854775807L; return a + 1",
            "float a = 0.1f; double b = a; return b + a",
            "double a = doc['d'].value; if (a > 1) { return a * 2 } else { return -a }",
            "def a = doc['i'].value; return a / 2",
            "def a = doc['i'].value; a = a + 1; return a",
            "if (doc['i'].value > 0) { return 1 } return 2.5",
            "if (doc['i'].value > 0) { return 1 }",
            "int a = 1; { int b = a + 1; a = b; } return a",
            "1 / 0",
            "1 % 0",
            "1.0 / 0",
            "5 / 2",
            "-5 / 2",
            "-5 % 3",
            "5 / 2.0",
            "1 == 1.0",
            "0.1f == 0.1",
            "0.1f + 0.2",
            "true == false",
            "'a' == 'a'",
            "null == null",
            "Math.max(1, 2)",
            "Math.max(1L, 2)",
            "Math.max(1, 2.0)",
            "Math.max(1f, 2)",
            "Math.min(0.0, -0.0)",
            "Math.abs(-2147483648)",
            "Math.abs(-1.5f)",
            "Math.pow(2, 0.5)",
            "Math.round(2.5)",
            "doc['i'].values.length",
            "doc['i'].get(0)",
        ]
        .map(str::to_owned),
    );

    let params = json!({"w": 3, "x": 1.5, "y": true, "s": "blue", "name": "i"});
    let script = |source: &str| json!({"source": source, "params": params});
    let mut answered = 0;
    for source in &sources {
        let slow = format!("for (int zz = 0; zz < 1; zz++) {{ }} {source}");
        for index in ["whole", "gaps"] {
            let mut answers = Vec::new();
            for source in [source, &slow] {
                let score = json!({"script_score": {"query": {"match_all": {}},
                                   "script": script(source)}});
                let filter = json!({"bool": {"filter": {"script": {"script": script(source)}}}});
                let field = json!({"v": {"script": script(source)}});
                for body in [
                    json!({"sort": ["_doc"], "script_fields": field}),
                    json!({"sort": ["_doc"], "track_scores": true, "query": score}),
                    json!({"sort": ["_doc"], "query": filter}),
                ] {
                    let (status, body) = node
                        .send(
                            Method::POST,
                            &format!("/{index}/_search"),
                            &body.to_string(),
                        )
                        .await;
                    let mut cause = &body["error"]["root_cause"][0];
                    if cause.is_null() {
                        cause = &body["error"];
                    }
                    answers.push((
                        status,
                        body["hits"]["hits"].clone(),
                        body["_shards"]["failures"][0]["reason"]["caused_by"]["reason"].clone(),
                        cause["type"].clone(),
                    ));
                }
            }
            let (plain, looped) = answers.split_at(3);
            assert_eq!(plain, looped, "{source} on {index}");
            answered += usize::from(plain[0].0 == StatusCode::OK);
        }
    }
    // Most scripts have a value for every document of the first index.
    assert!(
        answered > sources.len() * 2 / 3,
        "{answered} of {}",
        sources.len()
    );
    node.shutdown().await;
}
