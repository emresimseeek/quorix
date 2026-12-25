//! The explanation of a score and the text of a query, as `_explain` and `_validate/query` show
//! them.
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
use serde_json::Value;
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
    async fn call(&self, method: &str, path: &str, body: &str) -> Value {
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
        assert_eq!(status, StatusCode::OK, "{path}");
        let bytes = read_response_bytes(resp.into_body()).await;
        conn_task.abort();
        serde_json::from_slice(&bytes).expect("JSON")
    }

    async fn shutdown(mut self) {
        if let Some(handle) = self.handle.take() {
            handle.shutdown_handle().shutdown();
        }
    }
}

/// One line per part, two spaces per level. The formula below a `score(freq=...)` is left out
/// unless `formula` is set.
fn lines(part: &Value, level: usize, formula: bool, out: &mut String) {
    let text = part["description"].as_str().expect("description");
    out.push_str(&format!("{}{} {text}\n", "  ".repeat(level), part["value"]));
    if formula || !text.starts_with("score(freq=") {
        for detail in part["details"].as_array().expect("details") {
            lines(detail, level + 1, formula, out);
        }
    }
}

async fn filled(index: &str, mapping: &str, docs: &[&str]) -> Node {
    let node = node().await;
    node.call("PUT", &format!("/{index}"), mapping).await;
    let bulk: String = docs
        .iter()
        .enumerate()
        .map(|(i, doc)| format!("{{\"index\":{{\"_id\":\"{}\"}}}}\n{doc}\n", i + 1))
        .collect();
    let reply = node
        .call("POST", &format!("/{index}/_bulk?refresh=true"), &bulk)
        .await;
    assert_eq!(reply["errors"], false, "{reply}");
    node
}

async fn animals() -> Node {
    filled(
        "ex",
        r#"{"settings":{"number_of_shards":1},"mappings":{"properties":{
            "t":{"type":"text"},"u":{"type":"text"},"k":{"type":"keyword"},"n":{"type":"long"}}}}"#,
        &[
            r#"{"t":"red fox jumps","u":"red","k":"k1","n":1}"#,
            r#"{"t":"red red fox over the lazy dog","u":"green fox","k":"k2","n":5}"#,
            r#"{"t":"green tree","k":"k3"}"#,
        ],
    )
    .await
}

/// Checks each `(query, document, matches, explanation)`.
async fn check(node: &Node, formula: bool, cases: &[(&str, u32, bool, &str)]) {
    for (query, doc, matched, expected) in cases {
        let reply = node
            .call(
                "POST",
                &format!("/ex/_explain/{doc}"),
                &format!("{{\"query\":{query}}}"),
            )
            .await;
        assert_eq!(reply["matched"], *matched, "{query}");
        let mut found = String::new();
        lines(&reply["explanation"], 0, formula, &mut found);
        assert_eq!(found.trim_end(), *expected, "{query}");
        if *matched {
            let search = node
                .call(
                    "POST",
                    "/ex/_search",
                    &format!("{{\"size\":20,\"explain\":true,\"query\":{query}}}"),
                )
                .await;
            let id = doc.to_string();
            let hit = search["hits"]["hits"]
                .as_array()
                .expect("hits")
                .iter()
                .find(|h| h["_id"].as_str() == Some(id.as_str()))
                .unwrap_or_else(|| panic!("missing hit {doc} for {query}"));
            assert_eq!(hit["_explanation"]["value"], hit["_score"], "{query}");
        }
    }
}

#[tokio::test]
async fn formula_of_a_term_and_a_phrase() {
    let node = animals().await;
    let cases = [
        (
            r#"{"term": {"t": {"value": "red", "boost": 2}}}"#,
            1,
            true,
            r#"0.47595304 weight(t:red in 0) [PerFieldSimilarity], result of:
  0.47595304 score(freq=1.0), computed as boost * idf * tf from:
    2.0 boost
    0.47000363 idf, computed as log(1 + (N - n + 0.5) / (n + 0.5)) from:
      2 n, number of documents containing term
      3 N, total number of documents with field
    0.50632906 tf, computed as freq / (freq + k1 * (1 - b + b * dl / avgdl)) from:
      1.0 freq, occurrences of term within document
      1.2 k1, term saturation parameter
      0.75 b, length normalization parameter
      3.0 dl, length of field
      4.0 avgdl, average length of field"#,
        ),
        (
            r#"{"match_phrase": {"t": "red fox"}}"#,
            2,
            true,
            r#"0.326959 weight(t:"red fox" in 1) [PerFieldSimilarity], result of:
  0.326959 score(freq=1.0), computed as boost * idf * tf from:
    0.94000727 idf, sum of:
      0.47000363 idf, computed as log(1 + (N - n + 0.5) / (n + 0.5)) from:
        2 n, number of documents containing term
        3 N, total number of documents with field
      0.47000363 idf, computed as log(1 + (N - n + 0.5) / (n + 0.5)) from:
        2 n, number of documents containing term
        3 N, total number of documents with field
    0.34782606 tf, computed as freq / (freq + k1 * (1 - b + b * dl / avgdl)) from:
      1.0 phraseFreq=1.0
      1.2 k1, term saturation parameter
      0.75 b, length normalization parameter
      7.0 dl, length of field
      4.0 avgdl, average length of field"#,
        ),
    ];
    check(&node, true, &cases).await;
    node.shutdown().await;
}

#[tokio::test]
async fn clauses_name_what_matched_and_what_did_not() {
    let node = animals().await;
    let cases = [
        (
            r#"{"term": {"t": {"value": "tree"}}}"#,
            1,
            false,
            r#"0.0 no matching term"#,
        ),
        (
            r#"{"bool": {"must": [{"match": {"t": {"query": "red"}}}], "filter": [{"term": {"k": {"value": "k1"}}}]}}"#,
            1,
            true,
            r#"0.23797652 sum of:
  0.23797652 weight(t:red in 0) [PerFieldSimilarity], result of:
    0.23797652 score(freq=1.0), computed as boost * idf * tf from:
  0.0 match on required clause, product of:
    0.0 # clause
    1.0 k:k1"#,
        ),
        (
            r#"{"bool": {"must": [{"term": {"k": {"value": "k9"}}}], "should": [{"term": {"t": {"value": "red"}}}], "must_not": [{"term": {"n": {"value": 1}}}]}}"#,
            1,
            false,
            r#"0.0 Failure to meet condition(s) of required/prohibited clause(s)
  0.0 no match on required clause (ConstantScore(k:k9))
    0.0 ConstantScore(k:k9) doesn't match id 0
  0.0 match on prohibited clause (IndexOrDocValuesQuery(indexQuery=n:[1 TO 1], dvQuery=n:[1 TO 1]))
    1.0 IndexOrDocValuesQuery(indexQuery=n:[1 TO 1], dvQuery=n:[1 TO 1])
  0.23797652 weight(t:red in 0) [PerFieldSimilarity], result of:
    0.23797652 score(freq=1.0), computed as boost * idf * tf from:"#,
        ),
        (
            r#"{"bool": {"should": [{"term": {"k": {"value": "k1"}}}, {"term": {"t": {"value": "red"}}}, {"term": {"u": {"value": "lion"}}}], "minimum_should_match": 2}}"#,
            3,
            false,
            r#"0.0 No matching clauses
  0.0 no match on optional clause (ConstantScore(k:k1))
    0.0 ConstantScore(k:k1) doesn't match id 2
  0.0 no match on optional clause (t:red)
    0.0 no matching term
  0.0 no match on optional clause (u:lion)
    0.0 no matching term"#,
        ),
        (
            r#"{"constant_score": {"filter": {"term": {"t": {"value": "red"}}}, "boost": 1.7}}"#,
            2,
            true,
            r#"1.7 ConstantScore(t:red)^1.7"#,
        ),
        (
            r#"{"constant_score": {"filter": {"term": {"t": {"value": "red"}}}, "boost": 1.7}}"#,
            3,
            false,
            r#"0.0 ConstantScore(t:red) doesn't match id 2"#,
        ),
        (
            r#"{"dis_max": {"queries": [{"term": {"t": {"value": "red"}}}, {"term": {"k": {"value": "k1"}}}], "tie_breaker": 0.3}}"#,
            1,
            true,
            r#"1.071393 max plus 0.3 times others of:
  0.23797652 weight(t:red in 0) [PerFieldSimilarity], result of:
    0.23797652 score(freq=1.0), computed as boost * idf * tf from:
  1.0 ConstantScore(k:k1)"#,
        ),
        (
            r#"{"range": {"n": {"gte": 2, "boost": 2}}}"#,
            2,
            true,
            r#"2.0 n:[2 TO 9223372036854775807]^2.0"#,
        ),
        (r#"{"match_all": {}}"#, 3, true, r#"1.0 *:*"#),
        (
            r#"{"match_none": {}}"#,
            1,
            false,
            r#"0.0 User requested "match_none" query."#,
        ),
        (
            r#"{"span_near": {"clauses": [{"span_term": {"t": "red"}}, {"span_term": {"t": "fox"}}], "slop": 2, "in_order": true}}"#,
            1,
            true,
            r#"0.47595304 weight(spanNear([t:red, t:fox], 2, true) in 0) [PerFieldSimilarity], result of:
  0.47595304 score(freq=1.0), computed as boost * idf * tf from:"#,
        ),
    ];
    check(&node, false, &cases).await;
    node.shutdown().await;
}

#[tokio::test]
async fn functions_show_filters_weights_and_limits() {
    let node = animals().await;
    let cases = [
        (
            r#"{"function_score": {"query": {"match": {"t": {"query": "red"}}}, "field_value_factor": {"field": "n", "factor": 1.2, "modifier": "log1p"}}}"#,
            2,
            true,
            r#"0.20500602 function score, product of:
  0.24258251 weight(t:red in 1) [PerFieldSimilarity], result of:
    0.24258251 score(freq=2.0), computed as boost * idf * tf from:
  0.8450981 min of:
    0.8450981 field value function: log1p(doc['n'].value * factor=1.2)
    3.4028235e+38 maxBoost"#,
        ),
        (
            r#"{"function_score": {"query": {"match": {"t": {"query": "red"}}}, "functions": [{"filter": {"term": {"k": {"value": "k1"}}}, "weight": 2}, {"filter": {"term": {"k": {"value": "k2"}}}, "weight": 3}], "score_mode": "sum", "boost_mode": "sum", "max_boost": 4}}"#,
            1,
            true,
            r#"2.2379766 sum of
  0.23797652 weight(t:red in 0) [PerFieldSimilarity], result of:
    0.23797652 score(freq=1.0), computed as boost * idf * tf from:
  2.0 min of:
    2.0 function score, score mode [sum]
      2.0 function score, product of:
        1.0 match filter: ConstantScore(k:k1)
        2.0 product of:
          1.0 constant score 1.0 - no function provided
          2.0 weight
    4.0 maxBoost"#,
        ),
        (
            r#"{"function_score": {"query": {"match": {"t": {"query": "red"}}}, "weight": 3}}"#,
            3,
            false,
            r#"0.0 no matching term"#,
        ),
        (
            r#"{"function_score": {"query": {"match": {"t": {"query": "red"}}}, "weight": 3, "min_score": 20}}"#,
            1,
            false,
            r#"0.0 Score value is too low, expected at least 20.0 but got 0.71392953
  0.71392953 function score, product of:
    0.23797652 weight(t:red in 0) [PerFieldSimilarity], result of:
      0.23797652 score(freq=1.0), computed as boost * idf * tf from:
    3.0 min of:
      3.0 product of:
        1.0 constant score 1.0 - no function provided
        3.0 weight
      3.4028235e+38 maxBoost"#,
        ),
        (
            r#"{"script_score": {"query": {"match": {"t": {"query": "red"}}}, "script": {"source": "doc['n'].value + 2"}}}"#,
            2,
            true,
            r#"7.0 script score function, computed with script:"Script{type=inline, lang='painless', idOrCode='doc['n'].value + 2', options={}, params={}}""#,
        ),
    ];
    check(&node, false, &cases).await;
    node.shutdown().await;
}

#[tokio::test]
async fn nested_documents_explain_the_child_that_scores() {
    let node = filled(
        "ex",
        r#"{"settings":{"number_of_shards":1},"mappings":{"properties":{"k":{"type":"keyword"},
            "p":{"type":"nested","properties":{"c":{"type":"text"},"x":{"type":"long"}}}}}}"#,
        &[
            r#"{"k":"k1","p":[{"x":1,"c":"blue"},{"x":5,"c":"blue sky blue"}]}"#,
            r#"{"k":"k2","p":[{"x":9,"c":"sky"}]}"#,
        ],
    )
    .await;
    let cases = [
        (
            r#"{"nested": {"path": "p", "query": {"match": {"p.c": {"query": "blue"}}}}}"#,
            1,
            true,
            r#"0.24761724 Score based on 2 child docs in range from 0 to 1, using score mode Avg
  0.25543672 weight(p.c:blue in 0) [PerFieldSimilarity], result of:
    0.25543672 score(freq=1.0), computed as boost * idf * tf from:"#,
        ),
        (
            r#"{"nested": {"path": "p", "query": {"match": {"p.c": {"query": "blue"}}}}}"#,
            2,
            false,
            r#"0.0 Not a match"#,
        ),
        (
            r#"{"term": {"k": {"value": "k1"}}}"#,
            1,
            true,
            r#"1.0 ConstantScore(k:k1)"#,
        ),
    ];
    check(&node, false, &cases).await;
    node.shutdown().await;
}

#[tokio::test]
async fn validation_shows_the_text_of_the_query() {
    let node = animals().await;
    let cases = [
        (
            r#"{"match": {"t": {"query": "red fox"}}}"#,
            r#"t:red t:fox"#,
        ),
        (
            r#"{"bool": {"must": [{"term": {"t": {"value": "red"}}}], "must_not": [{"term": {"k": {"value": "k2"}}}], "should": [{"term": {"u": {"value": "fox", "boost": 2}}}]}}"#,
            r#"+t:red -ConstantScore(k:k2) (u:fox)^2.0"#,
        ),
        (
            r#"{"range": {"n": {"gt": 1}}}"#,
            r#"ApproximateScoreQuery(originalQuery=IndexOrDocValuesQuery(indexQuery=n:[2 TO 9223372036854775807], dvQuery=n:[2 TO 9223372036854775807]), approximationQuery=Approximate(n:[2 TO 9223372036854775807]))"#,
        ),
        (
            r#"{"dis_max": {"queries": [{"term": {"t": {"value": "red"}}}, {"term": {"u": {"value": "red"}}}], "tie_breaker": 0.5}}"#,
            r#"(t:red | u:red)~0.5"#,
        ),
        (r#"{"prefix": {"t": "fo"}}"#, r#"t:fo*"#),
    ];
    for (query, expected) in cases {
        let reply = node
            .call(
                "POST",
                "/ex/_validate/query?explain=true",
                &format!("{{\"query\":{query}}}"),
            )
            .await;
        assert_eq!(reply["explanations"][0]["explanation"], expected, "{query}");
    }
    node.shutdown().await;
}

#[tokio::test]
async fn field_masking_span_matches_and_validates() {
    let node = filled(
        "ex",
        r#"{"settings":{"number_of_shards":1},"mappings":{"properties":{
            "text":{"type":"text","fields":{"stems":{"type":"text","analyzer":"english"}}}}}}"#,
        &[r#"{"text":"quick brown foxes"}"#],
    )
    .await;
    let query = r#"{"span_near":{"slop":5,"in_order":false,"clauses":[{"span_term":{"text":"quick"}},{"field_masking_span":{"query":{"span_term":{"text.stems":"fox"}},"field":"text"}}]}}"#;
    let search = node
        .call("POST", "/ex/_search", &format!("{{\"query\":{query}}}"))
        .await;
    assert_eq!(search["hits"]["hits"].as_array().expect("hits").len(), 1);
    let validate = node
        .call(
            "POST",
            "/ex/_validate/query?explain=true",
            &format!("{{\"query\":{query}}}"),
        )
        .await;
    assert_eq!(
        validate["explanations"][0]["explanation"],
        "spanNear([text:quick, mask(text.stems:fox) as text], 5, false)"
    );
    node.shutdown().await;
}
