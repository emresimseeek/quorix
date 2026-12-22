//! `rank_feature` queries on `rank_feature` fields and `rank_features` keys over a real
//! `QuorixHttpServer`. Expected scores follow Lucene `FeatureField` arithmetic.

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
    async fn call(&self, method: &str, path: &str, body: &str) -> (StatusCode, Value) {
        let (status, value, _raw) = self.call_raw(method, path, body).await;
        (status, value)
    }

    /// Like [`Self::call`] but also returns the response text, which keeps number tokens exact
    /// (the default `serde_json` reader is not correctly rounded for every double).
    async fn call_raw(&self, method: &str, path: &str, body: &str) -> (StatusCode, Value, String) {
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
        (status, value, String::from_utf8_lossy(&bytes).into_owned())
    }

    async fn shutdown(mut self) {
        if let Some(handle) = self.handle.take() {
            handle.shutdown_and_wait().await.expect("shutdown");
        }
    }
}

const MAPPING: &str =
    r#"{"mappings":{"properties":{"rf":{"type":"rank_feature"},"rfs":{"type":"rank_features"}}}}"#;

async fn seeded(n: &Node) {
    let (st, r) = n.call("PUT", "/feat", MAPPING).await;
    assert_eq!(st, StatusCode::OK, "{r}");
    let mut body = String::new();
    for v in 1..=10 {
        body.push_str(&format!(
            "{{\"index\":{{\"_index\":\"feat\",\"_id\":\"{v}\"}}}}\n{{\"rf\":{v},\"rfs\":{{\"x\":{v}}}}}\n"
        ));
    }
    let (status, reply) = n.call("POST", "/_bulk?refresh=true", &body).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(reply["errors"], false, "bulk: {reply}");
}

async fn scores(n: &Node, query: &str) -> Vec<(String, f32)> {
    let body = format!(r#"{{"size":20,"query":{query}}}"#);
    let (status, value) = n.call("POST", "/feat/_search", &body).await;
    assert_eq!(status, StatusCode::OK, "{query}: {value}");
    value["hits"]["hits"]
        .as_array()
        .expect("hits")
        .iter()
        .map(|h| {
            (
                h["_id"].as_str().expect("id").to_owned(),
                h["_score"].as_f64().expect("score") as f32,
            )
        })
        .collect()
}

fn score_of(hits: &[(String, f32)], id: &str) -> f32 {
    hits.iter().find(|(i, _)| i == id).expect("hit").1
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn rank_feature_and_rank_features_keys_are_searchable_with_lucene_scores() {
    let n = node().await;
    seeded(&n).await;
    for field in ["rf", "rfs.x"] {
        let default = scores(&n, &format!(r#"{{"rank_feature":{{"field":"{field}"}}}}"#)).await;
        assert_eq!(default.len(), 10, "{field}");
        assert_eq!(score_of(&default, "10"), 0.6874329, "{field}");
        assert_eq!(score_of(&default, "1"), 0.1802817, "{field}");

        let pivot = scores(
            &n,
            &format!(r#"{{"rank_feature":{{"field":"{field}","saturation":{{"pivot":4}}}}}}"#),
        )
        .await;
        assert_eq!(score_of(&pivot, "10"), 0.71428573, "{field}");
        assert_eq!(score_of(&pivot, "1"), 0.19999999, "{field}");

        let log = scores(
            &n,
            &format!(r#"{{"rank_feature":{{"field":"{field}","log":{{"scaling_factor":4}}}}}}"#),
        )
        .await;
        assert_eq!(score_of(&log, "10"), 2.6390574, "{field}");
        assert_eq!(score_of(&log, "1"), 1.609438, "{field}");

        let nested = scores(
            &n,
            &format!(
                r#"{{"bool":{{"must":[{{"rank_feature":{{"field":"{field}","linear":{{}}}}}}],"filter":[{{"match_all":{{}}}}]}}}}"#
            ),
        )
        .await;
        assert_eq!(score_of(&nested, "7"), 7.0, "{field}");
    }
    n.shutdown().await;
}
