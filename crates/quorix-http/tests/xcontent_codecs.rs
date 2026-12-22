//! Integration tests: CBOR, Smile (shared ring-buffers + fuzz),
//! DoS-capped YAML 1.2 codecs, and `Accept` / `Content-Type` / `?format=` negotiation.

#![deny(unsafe_code)]
#![cfg(not(miri))]

use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::pin::pin;
use std::sync::Arc;
use std::time::{Duration, Instant};

use hyper::body::{Body, Bytes, Incoming};
use hyper::header::{ACCEPT, CONTENT_TYPE, HeaderValue};
use hyper::{HeaderMap, Method, Request, StatusCode};
use hyper_util::rt::TokioIo;
use quorix_common::{BreakerLimits, CircuitBreakerRegistry, QuorixError};
use quorix_http::xcontent::base64::encode_base64;
use quorix_http::xcontent::smile::{
    FLAG_RAW_BINARY, FLAG_SHARED_PROPERTY_NAMES, FLAG_SHARED_STRING_VALUES, SMILE_HEADER_PREFIX,
};
use quorix_http::xcontent::yaml::{YAML_MAX_ALIAS_EXPANSIONS, decode_yaml_to_json};
use quorix_http::{
    CoreHttpHandler, FullBytesBody, HttpServerConfig, QuorixHttpServer, ServerHandle,
    SingleNodeEngine, XContentType, decode_to_json, encode_from_json, fuzz_smile_decoder,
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
    handle: Option<ServerHandle>,
}

struct Reply {
    status: StatusCode,
    headers: HeaderMap,
    body: Bytes,
}

impl Reply {
    fn content_type(&self) -> &str {
        self.headers
            .get(CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
    }

    fn json(&self) -> Value {
        serde_json::from_slice(&self.body).unwrap_or_else(|e| {
            panic!(
                "response is not JSON ({e}): {}",
                String::from_utf8_lossy(&self.body)
            )
        })
    }
}

async fn start_node() -> Node {
    let config = HttpServerConfig::default()
        .with_bind_addr(SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0))
        .with_header_read_timeout(Duration::from_secs(5));
    let info = config.handshake.clone();
    let server = QuorixHttpServer::bind(config, breakers())
        .await
        .expect("bind");
    let addr = server.local_addr();
    let engine = SingleNodeEngine::new().expect("engine");
    let handler = Arc::new(CoreHttpHandler::new(Arc::clone(&engine), info));
    let handle = server.start(handler);
    Node {
        addr,
        handle: Some(handle),
    }
}

impl Node {
    async fn send_raw(
        &self,
        method: &str,
        path: &str,
        body: Vec<u8>,
        content_type: Option<&str>,
        accept: Option<&str>,
    ) -> Reply {
        let mut builder = Request::builder()
            .method(method.parse::<Method>().expect("method"))
            .uri(path)
            .header("host", self.addr.to_string());
        if let Some(ct) = content_type {
            builder = builder.header(CONTENT_TYPE, HeaderValue::from_str(ct).expect("ct"));
        }
        if let Some(acc) = accept {
            builder = builder.header(ACCEPT, HeaderValue::from_str(acc).expect("accept"));
        }
        let req = builder.body(FullBytesBody::new(body)).expect("req");
        let stream = TcpStream::connect(self.addr).await.expect("connect");
        let (mut sender, conn) = hyper::client::conn::http1::handshake(TokioIo::new(stream))
            .await
            .expect("handshake");
        tokio::spawn(async move {
            let _ = conn.await;
        });
        let resp = sender.send_request(req).await.expect("send");
        let status = resp.status();
        let headers = resp.headers().clone();
        let body = read_response_bytes(resp.into_body()).await;
        Reply {
            status,
            headers,
            body,
        }
    }

    async fn shutdown(mut self) {
        if let Some(h) = self.handle.take() {
            h.shutdown_and_wait().await.expect("shutdown");
        }
    }
}

fn cbor_encode(val: &ciborium::Value) -> Vec<u8> {
    let mut out = Vec::new();
    ciborium::ser::into_writer(val, &mut out).expect("cbor encode");
    out
}

#[tokio::test]
async fn cbor_doc_bulk_and_search_round_trip() {
    let node = start_node().await;

    // PUT /docs/_doc/1 with CBOR payload containing a binary byte string.
    let raw_bytes = vec![0xDE, 0xAD, 0xBE, 0xEF];
    let doc = ciborium::Value::Map(vec![
        (
            ciborium::Value::Text("title".into()),
            ciborium::Value::Text("cbor rust search".into()),
        ),
        (
            ciborium::Value::Text("count".into()),
            ciborium::Value::Integer(42.into()),
        ),
        (
            ciborium::Value::Text("blob".into()),
            ciborium::Value::Bytes(raw_bytes.clone()),
        ),
    ]);
    let put_reply = node
        .send_raw(
            "PUT",
            "/docs/_doc/1?refresh=true",
            cbor_encode(&doc),
            Some("application/cbor"),
            None, // omitted Accept -> mirrors application/cbor
        )
        .await;
    assert_eq!(put_reply.status, StatusCode::CREATED);
    assert_eq!(put_reply.content_type(), "application/cbor");
    let put_json: Value =
        serde_json::from_slice(&decode_to_json(XContentType::Cbor, &put_reply.body).unwrap())
            .unwrap();
    assert_eq!(put_json["_id"], "1");
    assert_eq!(put_json["result"], "created");

    // Verify stored _source Base64-encoded the CBOR byte string.
    let get_reply = node
        .send_raw(
            "GET",
            "/docs/_doc/1",
            Vec::new(),
            None,
            Some("application/json"),
        )
        .await;
    assert_eq!(get_reply.status, StatusCode::OK);
    let got = get_reply.json();
    assert_eq!(got["_source"]["title"], "cbor rust search");
    assert_eq!(got["_source"]["count"], 42);
    assert_eq!(got["_source"]["blob"], encode_base64(&raw_bytes));

    // POST /docs/_bulk with concatenated CBOR action + doc stream.
    let mut bulk = Vec::new();
    bulk.extend_from_slice(&cbor_encode(&ciborium::Value::Map(vec![(
        ciborium::Value::Text("index".into()),
        ciborium::Value::Map(vec![(
            ciborium::Value::Text("_id".into()),
            ciborium::Value::Text("2".into()),
        )]),
    )])));
    bulk.extend_from_slice(&cbor_encode(&ciborium::Value::Map(vec![(
        ciborium::Value::Text("title".into()),
        ciborium::Value::Text("bulk cbor item".into()),
    )])));
    let bulk_reply = node
        .send_raw(
            "POST",
            "/docs/_bulk?refresh=true",
            bulk,
            Some("application/cbor"),
            Some("application/cbor"),
        )
        .await;
    assert_eq!(bulk_reply.status, StatusCode::OK);
    assert_eq!(bulk_reply.content_type(), "application/cbor");
    let bulk_json: Value =
        serde_json::from_slice(&decode_to_json(XContentType::Cbor, &bulk_reply.body).unwrap())
            .unwrap();
    assert_eq!(bulk_json["errors"], false);

    // POST /docs/_search with CBOR body and Accept: application/cbor.
    let query = json!({"query": {"match": {"title": "cbor"}}});
    let q_cbor = encode_from_json(XContentType::Cbor, query.to_string().as_bytes()).unwrap();
    let search_reply = node
        .send_raw(
            "POST",
            "/docs/_search",
            q_cbor,
            Some("application/cbor"),
            Some("application/cbor"),
        )
        .await;
    assert_eq!(search_reply.status, StatusCode::OK);
    assert_eq!(search_reply.content_type(), "application/cbor");
    let search_json: Value =
        serde_json::from_slice(&decode_to_json(XContentType::Cbor, &search_reply.body).unwrap())
            .unwrap();
    assert_eq!(search_json["hits"]["total"]["value"], 2);

    node.shutdown().await;
}

#[tokio::test]
async fn smile_ring_buffers_doc_bulk_and_search_round_trip() {
    let node = start_node().await;

    // Repeated property names and repeated string values exercise both shared ring buffers.
    let doc_json = json!({
        "title": "smile shared value",
        "kind": "shared",
        "items": [
            {"kind": "shared", "label": "smile shared value"},
            {"kind": "shared", "label": "smile shared value"},
            {"kind": "shared", "label": "other"}
        ],
        "count": 7,
        "ratio": 3.5,
        "ok": true,
        "nothing": null
    });
    let smile_doc =
        encode_from_json(XContentType::Smile, doc_json.to_string().as_bytes()).expect("smile enc");
    assert_eq!(&smile_doc[..3], &SMILE_HEADER_PREFIX);
    assert_eq!(
        smile_doc[3],
        FLAG_SHARED_PROPERTY_NAMES | FLAG_SHARED_STRING_VALUES
    );

    let put_reply = node
        .send_raw(
            "PUT",
            "/sidx/_doc/1?refresh=true",
            smile_doc,
            Some("application/smile"),
            None, // mirror application/smile
        )
        .await;
    assert_eq!(put_reply.status, StatusCode::CREATED);
    assert_eq!(put_reply.content_type(), "application/smile");
    let put_json: Value =
        serde_json::from_slice(&decode_to_json(XContentType::Smile, &put_reply.body).unwrap())
            .unwrap();
    assert_eq!(put_json["_id"], "1");

    // POST /sidx/_bulk with concatenated Smile frames.
    let mut bulk = Vec::new();
    bulk.extend_from_slice(
        &encode_from_json(XContentType::Smile, br#"{"index":{"_id":"2"}}"#).unwrap(),
    );
    bulk.extend_from_slice(
        &encode_from_json(
            XContentType::Smile,
            br#"{"title":"smile bulk doc","kind":"shared"}"#,
        )
        .unwrap(),
    );
    let bulk_reply = node
        .send_raw(
            "POST",
            "/sidx/_bulk?refresh=true",
            bulk,
            Some("application/smile"),
            Some("application/smile"),
        )
        .await;
    assert_eq!(bulk_reply.status, StatusCode::OK);
    assert_eq!(bulk_reply.content_type(), "application/smile");

    // Search via Smile and verify both docs returned in Smile format.
    let search_req = encode_from_json(
        XContentType::Smile,
        br#"{"query":{"match":{"kind":"shared"}}}"#,
    )
    .unwrap();
    let search_reply = node
        .send_raw(
            "POST",
            "/sidx/_search",
            search_req,
            Some("application/smile"),
            Some("application/smile"),
        )
        .await;
    assert_eq!(search_reply.status, StatusCode::OK);
    assert_eq!(search_reply.content_type(), "application/smile");
    let search_json: Value =
        serde_json::from_slice(&decode_to_json(XContentType::Smile, &search_reply.body).unwrap())
            .unwrap();
    assert_eq!(search_json["hits"]["total"]["value"], 2);

    // Smile 7-bit binary (0xE8) and raw binary (0xFD) decode to Base64 strings.
    let mut raw_bin_frame = Vec::new();
    raw_bin_frame.extend_from_slice(&SMILE_HEADER_PREFIX);
    raw_bin_frame.push(FLAG_SHARED_PROPERTY_NAMES | FLAG_SHARED_STRING_VALUES | FLAG_RAW_BINARY);
    raw_bin_frame.push(0xFA); // Start object
    raw_bin_frame.push(0x80 + 3); // 4-byte ASCII key "data"
    raw_bin_frame.extend_from_slice(b"data");
    raw_bin_frame.push(0xFD); // raw binary
    raw_bin_frame.push(0x80 | 3); // VInt length = 3
    raw_bin_frame.extend_from_slice(b"foo");
    raw_bin_frame.push(0xFB); // End object
    let decoded: Value =
        serde_json::from_slice(&decode_to_json(XContentType::Smile, &raw_bin_frame).unwrap())
            .unwrap();
    assert_eq!(decoded["data"], "Zm9v");

    node.shutdown().await;
}

#[tokio::test]
async fn yaml_doc_bulk_search_and_billion_laughs_dos() {
    let node = start_node().await;

    let yaml_doc = r#"
# sample comment
defaults: &def
  lang: rust
title: "yaml indexed doc"
tags:
  - alpha
  - beta
meta: *def
notes: |
  line one
  line two
"#;
    let put_reply = node
        .send_raw(
            "PUT",
            "/yidx/_doc/1?refresh=true",
            yaml_doc.as_bytes().to_vec(),
            Some("application/yaml"),
            None, // mirrors application/yaml
        )
        .await;
    assert_eq!(put_reply.status, StatusCode::CREATED);
    assert!(put_reply.content_type().starts_with("application/yaml"));
    let put_json: Value =
        serde_json::from_slice(&decode_to_json(XContentType::Yaml, &put_reply.body).unwrap())
            .unwrap();
    assert_eq!(put_json["_id"], "1");

    // Multi-document YAML bulk stream.
    let yaml_bulk = "index:\n  _id: \"2\"\n---\ntitle: yaml bulk doc\n";
    let bulk_reply = node
        .send_raw(
            "POST",
            "/yidx/_bulk?refresh=true",
            yaml_bulk.as_bytes().to_vec(),
            Some("application/yaml"),
            Some("application/json"),
        )
        .await;
    assert_eq!(bulk_reply.status, StatusCode::OK);
    assert_eq!(bulk_reply.json()["errors"], false);

    // Search returning YAML via ?format=yaml.
    let search_reply = node
        .send_raw(
            "GET",
            "/yidx/_search?format=yaml",
            Vec::new(),
            None,
            Some("application/json"),
        )
        .await;
    assert_eq!(search_reply.status, StatusCode::OK);
    assert!(search_reply.content_type().starts_with("application/yaml"));
    let search_json: Value =
        serde_json::from_slice(&decode_to_json(XContentType::Yaml, &search_reply.body).unwrap())
            .unwrap();
    assert_eq!(search_json["hits"]["total"]["value"], 2);

    // Billion-laughs exponential alias bomb MUST be rejected with HTTP 400 before it expands.
    // The guard is the alias expansion counter, so the check is deterministic: the bomb fails
    // with a parsing error naming the limit, exactly `YAML_MAX_ALIAS_EXPANSIONS` aliases are
    // still accepted and one more is not. If the cap stopped bounding the expansion, either
    // control would flip, and the extreme bomb below (9^12 naive expansions) would never finish.
    let bomb = "\
a: &a [\"lol\", \"lol\", \"lol\", \"lol\", \"lol\", \"lol\", \"lol\", \"lol\", \"lol\"]
b: &b [*a, *a, *a, *a, *a, *a, *a, *a, *a]
c: &c [*b, *b, *b, *b, *b, *b, *b, *b, *b]
d: &d [*c, *c, *c, *c, *c, *c, *c, *c, *c]
e: &e [*d, *d, *d, *d, *d, *d, *d, *d, *d]
";
    let limit = YAML_MAX_ALIAS_EXPANSIONS.to_string();
    let assert_alias_limit = |input: &str| match decode_yaml_to_json(input.as_bytes()) {
        Err(QuorixError::Parsing { reason, .. }) => {
            assert!(reason.contains("alias expansion limit"), "{reason}");
            assert!(reason.contains(&limit), "{reason}");
        }
        other => panic!(
            "expected an alias expansion limit error, got {:?}",
            other.map(|json| json.len())
        ),
    };
    assert_alias_limit(bomb);

    let aliases = |n: usize| format!("a: &a \"x\"\nb: [{}]\n", vec!["*a"; n].join(", "));
    let at_limit = decode_yaml_to_json(aliases(YAML_MAX_ALIAS_EXPANSIONS).as_bytes())
        .expect("exactly the maximum number of aliases is accepted");
    assert_eq!(
        at_limit.iter().filter(|&&b| b == b'x').count(),
        YAML_MAX_ALIAS_EXPANSIONS + 1,
        "every accepted alias is expanded exactly once"
    );
    assert_alias_limit(&aliases(YAML_MAX_ALIAS_EXPANSIONS + 1));

    let mut deep = String::from(
        "a0: &a0 [\"lol\", \"lol\", \"lol\", \"lol\", \"lol\", \"lol\", \"lol\", \"lol\", \"lol\"]\n",
    );
    for level in 1..=12 {
        let prev = level - 1;
        deep.push_str(&format!(
            "a{level}: &a{level} [{}]\n",
            vec![format!("*a{prev}"); 9].join(", ")
        ));
    }
    assert_alias_limit(&deep);

    let bomb_reply = node
        .send_raw(
            "PUT",
            "/yidx/_doc/bomb",
            bomb.as_bytes().to_vec(),
            Some("application/yaml"),
            Some("application/json"),
        )
        .await;
    assert_eq!(bomb_reply.status, StatusCode::BAD_REQUEST);

    node.shutdown().await;
}

#[tokio::test]
async fn content_negotiation_matrix_and_non_finite_floats() {
    let node = start_node().await;

    // Seed via JSON.
    let put = node
        .send_raw(
            "PUT",
            "/neg/_doc/1?refresh=true",
            br#"{"name":"quorix"}"#.to_vec(),
            Some("application/json"),
            None,
        )
        .await;
    assert_eq!(put.status, StatusCode::CREATED);

    // Accept quality weights choose Smile over YAML.
    let r1 = node
        .send_raw(
            "GET",
            "/neg/_doc/1",
            Vec::new(),
            None,
            Some("application/yaml;q=0.5, application/smile;q=0.9"),
        )
        .await;
    assert_eq!(r1.status, StatusCode::OK);
    assert_eq!(r1.content_type(), "application/smile");

    // ?format=cbor overrides Accept: application/yaml.
    let r2 = node
        .send_raw(
            "GET",
            "/neg/_doc/1?format=cbor",
            Vec::new(),
            None,
            Some("application/yaml"),
        )
        .await;
    assert_eq!(r2.status, StatusCode::OK);
    assert_eq!(r2.content_type(), "application/cbor");

    // Accept: */* mirrors request Content-Type (CBOR).
    let r3 = node
        .send_raw(
            "POST",
            "/neg/_search",
            encode_from_json(XContentType::Cbor, br#"{"query":{"match_all":{}}}"#).unwrap(),
            Some("application/cbor"),
            Some("*/*"),
        )
        .await;
    assert_eq!(r3.status, StatusCode::OK);
    assert_eq!(r3.content_type(), "application/cbor");

    // Non-finite IEEE-754 floats MUST be rejected with HTTP 400.
    for f in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let cbor_bad = cbor_encode(&ciborium::Value::Map(vec![(
            ciborium::Value::Text("x".into()),
            ciborium::Value::Float(f),
        )]));
        let resp = node
            .send_raw(
                "PUT",
                "/neg/_doc/bad_cbor",
                cbor_bad,
                Some("application/cbor"),
                Some("application/json"),
            )
            .await;
        assert_eq!(resp.status, StatusCode::BAD_REQUEST);

        // Smile f64 frame with non-finite IEEE-754 value.
        let mut smile_bad = Vec::new();
        smile_bad.extend_from_slice(&SMILE_HEADER_PREFIX);
        smile_bad.push(FLAG_SHARED_PROPERTY_NAMES | FLAG_SHARED_STRING_VALUES);
        smile_bad.push(0x29); // TOKEN_FLOAT64
        let bits = f.to_bits();
        smile_bad.push(((bits >> 63) & 0x01) as u8);
        for shift in [56, 49, 42, 35, 28, 21, 14, 7, 0] {
            smile_bad.push(((bits >> shift) & 0x7F) as u8);
        }
        assert!(decode_to_json(XContentType::Smile, &smile_bad).is_err());
    }

    // YAML .nan / .inf / -.inf rejected with HTTP 400.
    for bad in ["x: .nan\n", "x: .inf\n", "x: -.inf\n"] {
        assert!(decode_to_json(XContentType::Yaml, bad.as_bytes()).is_err());
    }

    node.shutdown().await;
}

#[test]
fn smile_fuzz_smoke_10k() {
    let executed = fuzz_smile_decoder(0x51A1_E000_0001_0000, 10_000);
    assert_eq!(executed, 10_000);
}

#[test]
#[ignore = "Run explicitly in --release mode for full 1M Smile fuzz verification"]
fn smile_fuzz_one_million() {
    let started = Instant::now();
    let executed = fuzz_smile_decoder(0x51A1_E000_0010_0000, 1_000_000);
    let elapsed = started.elapsed();
    assert_eq!(executed, 1_000_000);
    eprintln!("smile_fuzz_one_million: {executed} inputs, 0 panics, elapsed={elapsed:?}");
}
