//! `term`, `terms` and `range` literals on floating point fields over a real `QuorixHttpServer`.
//!
//! The expected hit sets were recorded from OpenSearch 3.10.1: literals are converted once
//! (`Float.parseFloat` semantics, rounded to the field precision for `term`, widened to `float`
//! for `range`), non-finite or non-numeric literals fail the query, and `-0.0` sorts strictly
//! before `+0.0`.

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

const MAPPING: &str = r#"{"mappings":{"properties":{"f":{"type":"float"},"h":{"type":"half_float"},"d":{"type":"double"},"s":{"type":"scaled_float","scaling_factor":100}}}}"#;

const DOCS: [&str; 8] = [
    r#"{"f":0.1,"h":0.1,"d":0.1,"s":0.1}"#,
    r#"{"f":1999.98,"h":1.1,"d":1999.98,"s":19.99}"#,
    r#"{"f":16777216,"h":1000.3,"d":16777217,"s":1.005}"#,
    r#"{"f":-1.5,"h":65504,"d":-1.5,"s":-1.5}"#,
    r#"{"f":-0.0,"h":-0.0,"d":-0.0,"s":-0.0}"#,
    r#"{"f":0.0,"h":0.0,"d":0.0,"s":0.0}"#,
    r#"{"f":3.4028235e38,"h":2048.7,"d":1e300,"s":0.0149}"#,
    r#"{"f":16777218,"h":-1000.3,"d":1999.98,"s":0.015}"#,
];

/// `(query, expected)` where expected is the sorted hit ids or `ERR` for a 400.
const CASES: &[(&str, &str)] = &[
    (r#"{"term":{"f":0.1}}"#, r#"[0]"#),
    (r#"{"range":{"f":{"gt":0.1}}}"#, r#"[1,2,6,7]"#),
    (r#"{"range":{"f":{"gte":0.1}}}"#, r#"[0,1,2,6,7]"#),
    (r#"{"range":{"f":{"lt":0.1}}}"#, r#"[3,4,5]"#),
    (r#"{"range":{"f":{"lte":0.1}}}"#, r#"[0,3,4,5]"#),
    (r#"{"term":{"f":"0.1"}}"#, r#"[0]"#),
    (r#"{"range":{"f":{"gt":"0.1"}}}"#, r#"[1,2,6,7]"#),
    (r#"{"range":{"f":{"gte":"0.1"}}}"#, r#"[0,1,2,6,7]"#),
    (r#"{"range":{"f":{"lt":"0.1"}}}"#, r#"[3,4,5]"#),
    (r#"{"range":{"f":{"lte":"0.1"}}}"#, r#"[0,3,4,5]"#),
    (r#"{"term":{"f":1999.98}}"#, r#"[1]"#),
    (r#"{"range":{"f":{"gt":1999.98}}}"#, r#"[2,6,7]"#),
    (r#"{"range":{"f":{"gte":1999.98}}}"#, r#"[1,2,6,7]"#),
    (r#"{"range":{"f":{"lt":1999.98}}}"#, r#"[0,3,4,5]"#),
    (r#"{"range":{"f":{"lte":1999.98}}}"#, r#"[0,1,3,4,5]"#),
    (r#"{"term":{"f":"1999.98"}}"#, r#"[1]"#),
    (r#"{"range":{"f":{"gt":"1999.98"}}}"#, r#"[2,6,7]"#),
    (r#"{"range":{"f":{"gte":"1999.98"}}}"#, r#"[1,2,6,7]"#),
    (r#"{"range":{"f":{"lt":"1999.98"}}}"#, r#"[0,3,4,5]"#),
    (r#"{"range":{"f":{"lte":"1999.98"}}}"#, r#"[0,1,3,4,5]"#),
    (r#"{"term":{"f":1.1}}"#, r#"[]"#),
    (r#"{"range":{"f":{"gt":1.1}}}"#, r#"[1,2,6,7]"#),
    (r#"{"range":{"f":{"gte":1.1}}}"#, r#"[1,2,6,7]"#),
    (r#"{"range":{"f":{"lt":1.1}}}"#, r#"[0,3,4,5]"#),
    (r#"{"range":{"f":{"lte":1.1}}}"#, r#"[0,3,4,5]"#),
    (r#"{"term":{"f":1000.3}}"#, r#"[]"#),
    (r#"{"range":{"f":{"gt":1000.3}}}"#, r#"[1,2,6,7]"#),
    (r#"{"range":{"f":{"gte":1000.3}}}"#, r#"[1,2,6,7]"#),
    (r#"{"range":{"f":{"lt":1000.3}}}"#, r#"[0,3,4,5]"#),
    (r#"{"range":{"f":{"lte":1000.3}}}"#, r#"[0,3,4,5]"#),
    (r#"{"term":{"f":16777217}}"#, r#"[2]"#),
    (r#"{"range":{"f":{"gt":16777217}}}"#, r#"[6,7]"#),
    (r#"{"range":{"f":{"gte":16777217}}}"#, r#"[2,6,7]"#),
    (r#"{"range":{"f":{"lt":16777217}}}"#, r#"[0,1,3,4,5]"#),
    (r#"{"range":{"f":{"lte":16777217}}}"#, r#"[0,1,2,3,4,5]"#),
    (r#"{"term":{"f":16777218}}"#, r#"[7]"#),
    (r#"{"range":{"f":{"gt":16777218}}}"#, r#"[6]"#),
    (r#"{"range":{"f":{"gte":16777218}}}"#, r#"[6,7]"#),
    (r#"{"range":{"f":{"lt":16777218}}}"#, r#"[0,1,2,3,4,5]"#),
    (r#"{"range":{"f":{"lte":16777218}}}"#, r#"[0,1,2,3,4,5,7]"#),
    (r#"{"term":{"f":-0.0}}"#, r#"[4]"#),
    (r#"{"range":{"f":{"gt":-0.0}}}"#, r#"[0,1,2,5,6,7]"#),
    (r#"{"range":{"f":{"gte":-0.0}}}"#, r#"[0,1,2,4,5,6,7]"#),
    (r#"{"range":{"f":{"lt":-0.0}}}"#, r#"[3]"#),
    (r#"{"range":{"f":{"lte":-0.0}}}"#, r#"[3,4]"#),
    (r#"{"term":{"f":0.0}}"#, r#"[5]"#),
    (r#"{"range":{"f":{"gt":0.0}}}"#, r#"[0,1,2,6,7]"#),
    (r#"{"range":{"f":{"gte":0.0}}}"#, r#"[0,1,2,5,6,7]"#),
    (r#"{"range":{"f":{"lt":0.0}}}"#, r#"[3,4]"#),
    (r#"{"range":{"f":{"lte":0.0}}}"#, r#"[3,4,5]"#),
    (r#"{"term":{"f":"-0.0"}}"#, r#"[4]"#),
    (r#"{"range":{"f":{"gt":"-0.0"}}}"#, r#"[0,1,2,5,6,7]"#),
    (r#"{"range":{"f":{"gte":"-0.0"}}}"#, r#"[0,1,2,4,5,6,7]"#),
    (r#"{"range":{"f":{"lt":"-0.0"}}}"#, r#"[3]"#),
    (r#"{"range":{"f":{"lte":"-0.0"}}}"#, r#"[3,4]"#),
    (r#"{"term":{"f":3.4028235e38}}"#, r#"[6]"#),
    (r#"{"range":{"f":{"gt":3.4028235e38}}}"#, r#"[]"#),
    (r#"{"range":{"f":{"gte":3.4028235e38}}}"#, r#"[6]"#),
    (
        r#"{"range":{"f":{"lt":3.4028235e38}}}"#,
        r#"[0,1,2,3,4,5,7]"#,
    ),
    (
        r#"{"range":{"f":{"lte":3.4028235e38}}}"#,
        r#"[0,1,2,3,4,5,6,7]"#,
    ),
    (r#"{"term":{"f":3.5e38}}"#, r#"ERR"#),
    (r#"{"range":{"f":{"gt":3.5e38}}}"#, r#"ERR"#),
    (r#"{"range":{"f":{"gte":3.5e38}}}"#, r#"ERR"#),
    (r#"{"range":{"f":{"lt":3.5e38}}}"#, r#"ERR"#),
    (r#"{"range":{"f":{"lte":3.5e38}}}"#, r#"ERR"#),
    (r#"{"term":{"f":1e39}}"#, r#"ERR"#),
    (r#"{"range":{"f":{"gt":1e39}}}"#, r#"ERR"#),
    (r#"{"range":{"f":{"gte":1e39}}}"#, r#"ERR"#),
    (r#"{"range":{"f":{"lt":1e39}}}"#, r#"ERR"#),
    (r#"{"range":{"f":{"lte":1e39}}}"#, r#"ERR"#),
    (r#"{"term":{"f":-1e39}}"#, r#"ERR"#),
    (r#"{"range":{"f":{"gt":-1e39}}}"#, r#"ERR"#),
    (r#"{"range":{"f":{"gte":-1e39}}}"#, r#"ERR"#),
    (r#"{"range":{"f":{"lt":-1e39}}}"#, r#"ERR"#),
    (r#"{"range":{"f":{"lte":-1e39}}}"#, r#"ERR"#),
    (r#"{"term":{"f":65504}}"#, r#"[]"#),
    (r#"{"range":{"f":{"gt":65504}}}"#, r#"[2,6,7]"#),
    (r#"{"range":{"f":{"gte":65504}}}"#, r#"[2,6,7]"#),
    (r#"{"range":{"f":{"lt":65504}}}"#, r#"[0,1,3,4,5]"#),
    (r#"{"range":{"f":{"lte":65504}}}"#, r#"[0,1,3,4,5]"#),
    (r#"{"term":{"f":65520}}"#, r#"[]"#),
    (r#"{"range":{"f":{"gt":65520}}}"#, r#"[2,6,7]"#),
    (r#"{"range":{"f":{"gte":65520}}}"#, r#"[2,6,7]"#),
    (r#"{"range":{"f":{"lt":65520}}}"#, r#"[0,1,3,4,5]"#),
    (r#"{"range":{"f":{"lte":65520}}}"#, r#"[0,1,3,4,5]"#),
    (r#"{"term":{"f":19.99}}"#, r#"[]"#),
    (r#"{"range":{"f":{"gt":19.99}}}"#, r#"[1,2,6,7]"#),
    (r#"{"range":{"f":{"gte":19.99}}}"#, r#"[1,2,6,7]"#),
    (r#"{"range":{"f":{"lt":19.99}}}"#, r#"[0,3,4,5]"#),
    (r#"{"range":{"f":{"lte":19.99}}}"#, r#"[0,3,4,5]"#),
    (r#"{"term":{"f":1.005}}"#, r#"[]"#),
    (r#"{"range":{"f":{"gt":1.005}}}"#, r#"[1,2,6,7]"#),
    (r#"{"range":{"f":{"gte":1.005}}}"#, r#"[1,2,6,7]"#),
    (r#"{"range":{"f":{"lt":1.005}}}"#, r#"[0,3,4,5]"#),
    (r#"{"range":{"f":{"lte":1.005}}}"#, r#"[0,3,4,5]"#),
    (r#"{"term":{"f":0.015}}"#, r#"[]"#),
    (r#"{"range":{"f":{"gt":0.015}}}"#, r#"[0,1,2,6,7]"#),
    (r#"{"range":{"f":{"gte":0.015}}}"#, r#"[0,1,2,6,7]"#),
    (r#"{"range":{"f":{"lt":0.015}}}"#, r#"[3,4,5]"#),
    (r#"{"range":{"f":{"lte":0.015}}}"#, r#"[3,4,5]"#),
    (r#"{"term":{"f":-1.5}}"#, r#"[3]"#),
    (r#"{"range":{"f":{"gt":-1.5}}}"#, r#"[0,1,2,4,5,6,7]"#),
    (r#"{"range":{"f":{"gte":-1.5}}}"#, r#"[0,1,2,3,4,5,6,7]"#),
    (r#"{"range":{"f":{"lt":-1.5}}}"#, r#"[]"#),
    (r#"{"range":{"f":{"lte":-1.5}}}"#, r#"[3]"#),
    (r#"{"term":{"f":"abc"}}"#, r#"ERR"#),
    (r#"{"range":{"f":{"gt":"abc"}}}"#, r#"ERR"#),
    (r#"{"range":{"f":{"gte":"abc"}}}"#, r#"ERR"#),
    (r#"{"range":{"f":{"lt":"abc"}}}"#, r#"ERR"#),
    (r#"{"range":{"f":{"lte":"abc"}}}"#, r#"ERR"#),
    (r#"{"term":{"f":true}}"#, r#"ERR"#),
    (r#"{"range":{"f":{"gt":true}}}"#, r#"ERR"#),
    (r#"{"range":{"f":{"gte":true}}}"#, r#"ERR"#),
    (r#"{"range":{"f":{"lt":true}}}"#, r#"ERR"#),
    (r#"{"range":{"f":{"lte":true}}}"#, r#"ERR"#),
    (r#"{"term":{"f":" 0.1"}}"#, r#"[0]"#),
    (r#"{"range":{"f":{"gt":" 0.1"}}}"#, r#"[1,2,6,7]"#),
    (r#"{"range":{"f":{"gte":" 0.1"}}}"#, r#"[0,1,2,6,7]"#),
    (r#"{"range":{"f":{"lt":" 0.1"}}}"#, r#"[3,4,5]"#),
    (r#"{"range":{"f":{"lte":" 0.1"}}}"#, r#"[0,3,4,5]"#),
    (r#"{"terms":{"f":[0.1,"1999.98",1.1]}}"#, r#"[0,1]"#),
    (r#"{"terms":{"f":[0.1,3.5e38]}}"#, r#"ERR"#),
    (r#"{"bool":{"filter":[{"term":{"f":0.1}}]}}"#, r#"[0]"#),
    (
        r#"{"bool":{"must_not":[{"term":{"f":0.1}}]}}"#,
        r#"[1,2,3,4,5,6,7]"#,
    ),
    (
        r#"{"bool":{"filter":[{"range":{"f":{"gte":0.1,"lte":1999.98}}}]}}"#,
        r#"[0,1]"#,
    ),
    (
        r#"{"constant_score":{"filter":{"term":{"f":1999.98}}}}"#,
        r#"[1]"#,
    ),
    (r#"{"range":{"f":{"gt":0.1,"lt":1999.98}}}"#, r#"[]"#),
    (
        r#"{"range":{"f":{"gte":"0.1","lte":"1999.98"}}}"#,
        r#"[0,1]"#,
    ),
    (r#"{"match":{"f":0.1}}"#, r#"[0]"#),
    (r#"{"match":{"f":"1999.98"}}"#, r#"[1]"#),
    (r#"{"query_string":{"query":"f:0.1"}}"#, r#"[0]"#),
    (r#"{"query_string":{"query":"f:1.1"}}"#, r#"[]"#),
    (
        r#"{"query_string":{"query":"f:[0.1 TO 1999.98]"}}"#,
        r#"[0,1]"#,
    ),
    (
        r#"{"query_string":{"query":"f:{0.1 TO 1999.98}"}}"#,
        r#"[]"#,
    ),
    (r#"{"query_string":{"query":"f:>0.1"}}"#, r#"[1,2,6,7]"#),
    (r#"{"query_string":{"query":"f:<=0.1"}}"#, r#"[0,3,4,5]"#),
    (
        r#"{"simple_query_string":{"query":"0.1","fields":["f"]}}"#,
        r#"[0]"#,
    ),
    (r#"{"term":{"h":0.1}}"#, r#"[0]"#),
    (r#"{"range":{"h":{"gt":0.1}}}"#, r#"[1,2,3,6]"#),
    (r#"{"range":{"h":{"gte":0.1}}}"#, r#"[1,2,3,6]"#),
    (r#"{"range":{"h":{"lt":0.1}}}"#, r#"[0,4,5,7]"#),
    (r#"{"range":{"h":{"lte":0.1}}}"#, r#"[0,4,5,7]"#),
    (r#"{"term":{"h":"0.1"}}"#, r#"[0]"#),
    (r#"{"range":{"h":{"gt":"0.1"}}}"#, r#"[1,2,3,6]"#),
    (r#"{"range":{"h":{"gte":"0.1"}}}"#, r#"[1,2,3,6]"#),
    (r#"{"range":{"h":{"lt":"0.1"}}}"#, r#"[0,4,5,7]"#),
    (r#"{"range":{"h":{"lte":"0.1"}}}"#, r#"[0,4,5,7]"#),
    (r#"{"term":{"h":1999.98}}"#, r#"[]"#),
    (r#"{"range":{"h":{"gt":1999.98}}}"#, r#"[3,6]"#),
    (r#"{"range":{"h":{"gte":1999.98}}}"#, r#"[3,6]"#),
    (r#"{"range":{"h":{"lt":1999.98}}}"#, r#"[0,1,2,4,5,7]"#),
    (r#"{"range":{"h":{"lte":1999.98}}}"#, r#"[0,1,2,4,5,7]"#),
    (r#"{"term":{"h":"1999.98"}}"#, r#"[]"#),
    (r#"{"range":{"h":{"gt":"1999.98"}}}"#, r#"[3,6]"#),
    (r#"{"range":{"h":{"gte":"1999.98"}}}"#, r#"[3,6]"#),
    (r#"{"range":{"h":{"lt":"1999.98"}}}"#, r#"[0,1,2,4,5,7]"#),
    (r#"{"range":{"h":{"lte":"1999.98"}}}"#, r#"[0,1,2,4,5,7]"#),
    (r#"{"term":{"h":1.1}}"#, r#"[1]"#),
    (r#"{"range":{"h":{"gt":1.1}}}"#, r#"[2,3,6]"#),
    (r#"{"range":{"h":{"gte":1.1}}}"#, r#"[2,3,6]"#),
    (r#"{"range":{"h":{"lt":1.1}}}"#, r#"[0,1,4,5,7]"#),
    (r#"{"range":{"h":{"lte":1.1}}}"#, r#"[0,1,4,5,7]"#),
    (r#"{"term":{"h":1000.3}}"#, r#"[2]"#),
    (r#"{"range":{"h":{"gt":1000.3}}}"#, r#"[2,3,6]"#),
    (r#"{"range":{"h":{"gte":1000.3}}}"#, r#"[2,3,6]"#),
    (r#"{"range":{"h":{"lt":1000.3}}}"#, r#"[0,1,4,5,7]"#),
    (r#"{"range":{"h":{"lte":1000.3}}}"#, r#"[0,1,4,5,7]"#),
    (r#"{"term":{"h":16777217}}"#, r#"ERR"#),
    (r#"{"range":{"h":{"gt":16777217}}}"#, r#"ERR"#),
    (r#"{"range":{"h":{"gte":16777217}}}"#, r#"ERR"#),
    (r#"{"range":{"h":{"lt":16777217}}}"#, r#"ERR"#),
    (r#"{"range":{"h":{"lte":16777217}}}"#, r#"ERR"#),
    (r#"{"term":{"h":16777218}}"#, r#"ERR"#),
    (r#"{"range":{"h":{"gt":16777218}}}"#, r#"ERR"#),
    (r#"{"range":{"h":{"gte":16777218}}}"#, r#"ERR"#),
    (r#"{"range":{"h":{"lt":16777218}}}"#, r#"ERR"#),
    (r#"{"range":{"h":{"lte":16777218}}}"#, r#"ERR"#),
    (r#"{"term":{"h":-0.0}}"#, r#"[4]"#),
    (r#"{"range":{"h":{"gt":-0.0}}}"#, r#"[0,1,2,3,5,6]"#),
    (r#"{"range":{"h":{"gte":-0.0}}}"#, r#"[0,1,2,3,4,5,6]"#),
    (r#"{"range":{"h":{"lt":-0.0}}}"#, r#"[7]"#),
    (r#"{"range":{"h":{"lte":-0.0}}}"#, r#"[4,7]"#),
    (r#"{"term":{"h":0.0}}"#, r#"[5]"#),
    (r#"{"range":{"h":{"gt":0.0}}}"#, r#"[0,1,2,3,6]"#),
    (r#"{"range":{"h":{"gte":0.0}}}"#, r#"[0,1,2,3,5,6]"#),
    (r#"{"range":{"h":{"lt":0.0}}}"#, r#"[4,7]"#),
    (r#"{"range":{"h":{"lte":0.0}}}"#, r#"[4,5,7]"#),
    (r#"{"term":{"h":"-0.0"}}"#, r#"[4]"#),
    (r#"{"range":{"h":{"gt":"-0.0"}}}"#, r#"[0,1,2,3,5,6]"#),
    (r#"{"range":{"h":{"gte":"-0.0"}}}"#, r#"[0,1,2,3,4,5,6]"#),
    (r#"{"range":{"h":{"lt":"-0.0"}}}"#, r#"[7]"#),
    (r#"{"range":{"h":{"lte":"-0.0"}}}"#, r#"[4,7]"#),
    (r#"{"term":{"h":3.4028235e38}}"#, r#"ERR"#),
    (r#"{"range":{"h":{"gt":3.4028235e38}}}"#, r#"ERR"#),
    (r#"{"range":{"h":{"gte":3.4028235e38}}}"#, r#"ERR"#),
    (r#"{"range":{"h":{"lt":3.4028235e38}}}"#, r#"ERR"#),
    (r#"{"range":{"h":{"lte":3.4028235e38}}}"#, r#"ERR"#),
    (r#"{"term":{"h":3.5e38}}"#, r#"ERR"#),
    (r#"{"range":{"h":{"gt":3.5e38}}}"#, r#"ERR"#),
    (r#"{"range":{"h":{"gte":3.5e38}}}"#, r#"ERR"#),
    (r#"{"range":{"h":{"lt":3.5e38}}}"#, r#"ERR"#),
    (r#"{"range":{"h":{"lte":3.5e38}}}"#, r#"ERR"#),
    (r#"{"term":{"h":1e39}}"#, r#"ERR"#),
    (r#"{"range":{"h":{"gt":1e39}}}"#, r#"ERR"#),
    (r#"{"range":{"h":{"gte":1e39}}}"#, r#"ERR"#),
    (r#"{"range":{"h":{"lt":1e39}}}"#, r#"ERR"#),
    (r#"{"range":{"h":{"lte":1e39}}}"#, r#"ERR"#),
    (r#"{"term":{"h":-1e39}}"#, r#"ERR"#),
    (r#"{"range":{"h":{"gt":-1e39}}}"#, r#"ERR"#),
    (r#"{"range":{"h":{"gte":-1e39}}}"#, r#"ERR"#),
    (r#"{"range":{"h":{"lt":-1e39}}}"#, r#"ERR"#),
    (r#"{"range":{"h":{"lte":-1e39}}}"#, r#"ERR"#),
    (r#"{"term":{"h":65504}}"#, r#"[3]"#),
    (r#"{"range":{"h":{"gt":65504}}}"#, r#"[]"#),
    (r#"{"range":{"h":{"gte":65504}}}"#, r#"[3]"#),
    (r#"{"range":{"h":{"lt":65504}}}"#, r#"[0,1,2,4,5,6,7]"#),
    (r#"{"range":{"h":{"lte":65504}}}"#, r#"[0,1,2,3,4,5,6,7]"#),
    (r#"{"term":{"h":65520}}"#, r#"ERR"#),
    (r#"{"range":{"h":{"gt":65520}}}"#, r#"ERR"#),
    (r#"{"range":{"h":{"gte":65520}}}"#, r#"ERR"#),
    (r#"{"range":{"h":{"lt":65520}}}"#, r#"ERR"#),
    (r#"{"range":{"h":{"lte":65520}}}"#, r#"ERR"#),
    (r#"{"term":{"h":19.99}}"#, r#"[]"#),
    (r#"{"range":{"h":{"gt":19.99}}}"#, r#"[2,3,6]"#),
    (r#"{"range":{"h":{"gte":19.99}}}"#, r#"[2,3,6]"#),
    (r#"{"range":{"h":{"lt":19.99}}}"#, r#"[0,1,4,5,7]"#),
    (r#"{"range":{"h":{"lte":19.99}}}"#, r#"[0,1,4,5,7]"#),
    (r#"{"term":{"h":1.005}}"#, r#"[]"#),
    (r#"{"range":{"h":{"gt":1.005}}}"#, r#"[1,2,3,6]"#),
    (r#"{"range":{"h":{"gte":1.005}}}"#, r#"[1,2,3,6]"#),
    (r#"{"range":{"h":{"lt":1.005}}}"#, r#"[0,4,5,7]"#),
    (r#"{"range":{"h":{"lte":1.005}}}"#, r#"[0,4,5,7]"#),
    (r#"{"term":{"h":0.015}}"#, r#"[]"#),
    (r#"{"range":{"h":{"gt":0.015}}}"#, r#"[0,1,2,3,6]"#),
    (r#"{"range":{"h":{"gte":0.015}}}"#, r#"[0,1,2,3,6]"#),
    (r#"{"range":{"h":{"lt":0.015}}}"#, r#"[4,5,7]"#),
    (r#"{"range":{"h":{"lte":0.015}}}"#, r#"[4,5,7]"#),
    (r#"{"term":{"h":-1.5}}"#, r#"[]"#),
    (r#"{"range":{"h":{"gt":-1.5}}}"#, r#"[0,1,2,3,4,5,6]"#),
    (r#"{"range":{"h":{"gte":-1.5}}}"#, r#"[0,1,2,3,4,5,6]"#),
    (r#"{"range":{"h":{"lt":-1.5}}}"#, r#"[7]"#),
    (r#"{"range":{"h":{"lte":-1.5}}}"#, r#"[7]"#),
    (r#"{"term":{"h":"abc"}}"#, r#"ERR"#),
    (r#"{"range":{"h":{"gt":"abc"}}}"#, r#"ERR"#),
    (r#"{"range":{"h":{"gte":"abc"}}}"#, r#"ERR"#),
    (r#"{"range":{"h":{"lt":"abc"}}}"#, r#"ERR"#),
    (r#"{"range":{"h":{"lte":"abc"}}}"#, r#"ERR"#),
    (r#"{"term":{"h":true}}"#, r#"ERR"#),
    (r#"{"range":{"h":{"gt":true}}}"#, r#"ERR"#),
    (r#"{"range":{"h":{"gte":true}}}"#, r#"ERR"#),
    (r#"{"range":{"h":{"lt":true}}}"#, r#"ERR"#),
    (r#"{"range":{"h":{"lte":true}}}"#, r#"ERR"#),
    (r#"{"term":{"h":" 0.1"}}"#, r#"[0]"#),
    (r#"{"range":{"h":{"gt":" 0.1"}}}"#, r#"[1,2,3,6]"#),
    (r#"{"range":{"h":{"gte":" 0.1"}}}"#, r#"[1,2,3,6]"#),
    (r#"{"range":{"h":{"lt":" 0.1"}}}"#, r#"[0,4,5,7]"#),
    (r#"{"range":{"h":{"lte":" 0.1"}}}"#, r#"[0,4,5,7]"#),
    (r#"{"terms":{"h":[0.1,"1999.98",1.1]}}"#, r#"[0,1]"#),
    (r#"{"terms":{"h":[0.1,3.5e38]}}"#, r#"ERR"#),
    (r#"{"bool":{"filter":[{"term":{"h":0.1}}]}}"#, r#"[0]"#),
    (
        r#"{"bool":{"must_not":[{"term":{"h":0.1}}]}}"#,
        r#"[1,2,3,4,5,6,7]"#,
    ),
    (
        r#"{"bool":{"filter":[{"range":{"h":{"gte":0.1,"lte":1999.98}}}]}}"#,
        r#"[1,2]"#,
    ),
    (
        r#"{"constant_score":{"filter":{"term":{"h":1999.98}}}}"#,
        r#"[]"#,
    ),
    (r#"{"range":{"h":{"gt":0.1,"lt":1999.98}}}"#, r#"[1,2]"#),
    (
        r#"{"range":{"h":{"gte":"0.1","lte":"1999.98"}}}"#,
        r#"[1,2]"#,
    ),
    (r#"{"match":{"h":0.1}}"#, r#"[0]"#),
    (r#"{"match":{"h":"1999.98"}}"#, r#"[]"#),
    (r#"{"query_string":{"query":"h:0.1"}}"#, r#"[0]"#),
    (r#"{"query_string":{"query":"h:1.1"}}"#, r#"[1]"#),
    (
        r#"{"query_string":{"query":"h:[0.1 TO 1999.98]"}}"#,
        r#"[1,2]"#,
    ),
    (
        r#"{"query_string":{"query":"h:{0.1 TO 1999.98}"}}"#,
        r#"[1,2]"#,
    ),
    (r#"{"query_string":{"query":"h:>0.1"}}"#, r#"[1,2,3,6]"#),
    (r#"{"query_string":{"query":"h:<=0.1"}}"#, r#"[0,4,5,7]"#),
    (
        r#"{"simple_query_string":{"query":"0.1","fields":["h"]}}"#,
        r#"[0]"#,
    ),
    (r#"{"term":{"d":0.1}}"#, r#"[0]"#),
    (r#"{"range":{"d":{"gt":0.1}}}"#, r#"[1,2,6,7]"#),
    (r#"{"range":{"d":{"gte":0.1}}}"#, r#"[0,1,2,6,7]"#),
    (r#"{"range":{"d":{"lt":0.1}}}"#, r#"[3,4,5]"#),
    (r#"{"range":{"d":{"lte":0.1}}}"#, r#"[0,3,4,5]"#),
    (r#"{"term":{"d":"0.1"}}"#, r#"[0]"#),
    (r#"{"range":{"d":{"gt":"0.1"}}}"#, r#"[1,2,6,7]"#),
    (r#"{"range":{"d":{"gte":"0.1"}}}"#, r#"[0,1,2,6,7]"#),
    (r#"{"range":{"d":{"lt":"0.1"}}}"#, r#"[3,4,5]"#),
    (r#"{"range":{"d":{"lte":"0.1"}}}"#, r#"[0,3,4,5]"#),
    (r#"{"term":{"d":1999.98}}"#, r#"[1,7]"#),
    (r#"{"range":{"d":{"gt":1999.98}}}"#, r#"[2,6]"#),
    (r#"{"range":{"d":{"gte":1999.98}}}"#, r#"[1,2,6,7]"#),
    (r#"{"range":{"d":{"lt":1999.98}}}"#, r#"[0,3,4,5]"#),
    (r#"{"range":{"d":{"lte":1999.98}}}"#, r#"[0,1,3,4,5,7]"#),
    (r#"{"term":{"d":"1999.98"}}"#, r#"[1,7]"#),
    (r#"{"range":{"d":{"gt":"1999.98"}}}"#, r#"[2,6]"#),
    (r#"{"range":{"d":{"gte":"1999.98"}}}"#, r#"[1,2,6,7]"#),
    (r#"{"range":{"d":{"lt":"1999.98"}}}"#, r#"[0,3,4,5]"#),
    (r#"{"range":{"d":{"lte":"1999.98"}}}"#, r#"[0,1,3,4,5,7]"#),
    (r#"{"term":{"d":1.1}}"#, r#"[]"#),
    (r#"{"range":{"d":{"gt":1.1}}}"#, r#"[1,2,6,7]"#),
    (r#"{"range":{"d":{"gte":1.1}}}"#, r#"[1,2,6,7]"#),
    (r#"{"range":{"d":{"lt":1.1}}}"#, r#"[0,3,4,5]"#),
    (r#"{"range":{"d":{"lte":1.1}}}"#, r#"[0,3,4,5]"#),
    (r#"{"term":{"d":1000.3}}"#, r#"[]"#),
    (r#"{"range":{"d":{"gt":1000.3}}}"#, r#"[1,2,6,7]"#),
    (r#"{"range":{"d":{"gte":1000.3}}}"#, r#"[1,2,6,7]"#),
    (r#"{"range":{"d":{"lt":1000.3}}}"#, r#"[0,3,4,5]"#),
    (r#"{"range":{"d":{"lte":1000.3}}}"#, r#"[0,3,4,5]"#),
    (r#"{"term":{"d":16777217}}"#, r#"[2]"#),
    (r#"{"range":{"d":{"gt":16777217}}}"#, r#"[6]"#),
    (r#"{"range":{"d":{"gte":16777217}}}"#, r#"[2,6]"#),
    (r#"{"range":{"d":{"lt":16777217}}}"#, r#"[0,1,3,4,5,7]"#),
    (r#"{"range":{"d":{"lte":16777217}}}"#, r#"[0,1,2,3,4,5,7]"#),
    (r#"{"term":{"d":16777218}}"#, r#"[]"#),
    (r#"{"range":{"d":{"gt":16777218}}}"#, r#"[6]"#),
    (r#"{"range":{"d":{"gte":16777218}}}"#, r#"[6]"#),
    (r#"{"range":{"d":{"lt":16777218}}}"#, r#"[0,1,2,3,4,5,7]"#),
    (r#"{"range":{"d":{"lte":16777218}}}"#, r#"[0,1,2,3,4,5,7]"#),
    (r#"{"term":{"d":-0.0}}"#, r#"[4]"#),
    (r#"{"range":{"d":{"gt":-0.0}}}"#, r#"[0,1,2,5,6,7]"#),
    (r#"{"range":{"d":{"gte":-0.0}}}"#, r#"[0,1,2,4,5,6,7]"#),
    (r#"{"range":{"d":{"lt":-0.0}}}"#, r#"[3]"#),
    (r#"{"range":{"d":{"lte":-0.0}}}"#, r#"[3,4]"#),
    (r#"{"term":{"d":0.0}}"#, r#"[5]"#),
    (r#"{"range":{"d":{"gt":0.0}}}"#, r#"[0,1,2,6,7]"#),
    (r#"{"range":{"d":{"gte":0.0}}}"#, r#"[0,1,2,5,6,7]"#),
    (r#"{"range":{"d":{"lt":0.0}}}"#, r#"[3,4]"#),
    (r#"{"range":{"d":{"lte":0.0}}}"#, r#"[3,4,5]"#),
    (r#"{"term":{"d":"-0.0"}}"#, r#"[4]"#),
    (r#"{"range":{"d":{"gt":"-0.0"}}}"#, r#"[0,1,2,5,6,7]"#),
    (r#"{"range":{"d":{"gte":"-0.0"}}}"#, r#"[0,1,2,4,5,6,7]"#),
    (r#"{"range":{"d":{"lt":"-0.0"}}}"#, r#"[3]"#),
    (r#"{"range":{"d":{"lte":"-0.0"}}}"#, r#"[3,4]"#),
    (r#"{"term":{"d":3.4028235e38}}"#, r#"[]"#),
    (r#"{"range":{"d":{"gt":3.4028235e38}}}"#, r#"[6]"#),
    (r#"{"range":{"d":{"gte":3.4028235e38}}}"#, r#"[6]"#),
    (
        r#"{"range":{"d":{"lt":3.4028235e38}}}"#,
        r#"[0,1,2,3,4,5,7]"#,
    ),
    (
        r#"{"range":{"d":{"lte":3.4028235e38}}}"#,
        r#"[0,1,2,3,4,5,7]"#,
    ),
    (r#"{"term":{"d":3.5e38}}"#, r#"[]"#),
    (r#"{"range":{"d":{"gt":3.5e38}}}"#, r#"[6]"#),
    (r#"{"range":{"d":{"gte":3.5e38}}}"#, r#"[6]"#),
    (r#"{"range":{"d":{"lt":3.5e38}}}"#, r#"[0,1,2,3,4,5,7]"#),
    (r#"{"range":{"d":{"lte":3.5e38}}}"#, r#"[0,1,2,3,4,5,7]"#),
    (r#"{"term":{"d":1e39}}"#, r#"[]"#),
    (r#"{"range":{"d":{"gt":1e39}}}"#, r#"[6]"#),
    (r#"{"range":{"d":{"gte":1e39}}}"#, r#"[6]"#),
    (r#"{"range":{"d":{"lt":1e39}}}"#, r#"[0,1,2,3,4,5,7]"#),
    (r#"{"range":{"d":{"lte":1e39}}}"#, r#"[0,1,2,3,4,5,7]"#),
    (r#"{"term":{"d":-1e39}}"#, r#"[]"#),
    (r#"{"range":{"d":{"gt":-1e39}}}"#, r#"[0,1,2,3,4,5,6,7]"#),
    (r#"{"range":{"d":{"gte":-1e39}}}"#, r#"[0,1,2,3,4,5,6,7]"#),
    (r#"{"range":{"d":{"lt":-1e39}}}"#, r#"[]"#),
    (r#"{"range":{"d":{"lte":-1e39}}}"#, r#"[]"#),
    (r#"{"term":{"d":65504}}"#, r#"[]"#),
    (r#"{"range":{"d":{"gt":65504}}}"#, r#"[2,6]"#),
    (r#"{"range":{"d":{"gte":65504}}}"#, r#"[2,6]"#),
    (r#"{"range":{"d":{"lt":65504}}}"#, r#"[0,1,3,4,5,7]"#),
    (r#"{"range":{"d":{"lte":65504}}}"#, r#"[0,1,3,4,5,7]"#),
    (r#"{"term":{"d":65520}}"#, r#"[]"#),
    (r#"{"range":{"d":{"gt":65520}}}"#, r#"[2,6]"#),
    (r#"{"range":{"d":{"gte":65520}}}"#, r#"[2,6]"#),
    (r#"{"range":{"d":{"lt":65520}}}"#, r#"[0,1,3,4,5,7]"#),
    (r#"{"range":{"d":{"lte":65520}}}"#, r#"[0,1,3,4,5,7]"#),
    (r#"{"term":{"d":19.99}}"#, r#"[]"#),
    (r#"{"range":{"d":{"gt":19.99}}}"#, r#"[1,2,6,7]"#),
    (r#"{"range":{"d":{"gte":19.99}}}"#, r#"[1,2,6,7]"#),
    (r#"{"range":{"d":{"lt":19.99}}}"#, r#"[0,3,4,5]"#),
    (r#"{"range":{"d":{"lte":19.99}}}"#, r#"[0,3,4,5]"#),
    (r#"{"term":{"d":1.005}}"#, r#"[]"#),
    (r#"{"range":{"d":{"gt":1.005}}}"#, r#"[1,2,6,7]"#),
    (r#"{"range":{"d":{"gte":1.005}}}"#, r#"[1,2,6,7]"#),
    (r#"{"range":{"d":{"lt":1.005}}}"#, r#"[0,3,4,5]"#),
    (r#"{"range":{"d":{"lte":1.005}}}"#, r#"[0,3,4,5]"#),
    (r#"{"term":{"d":0.015}}"#, r#"[]"#),
    (r#"{"range":{"d":{"gt":0.015}}}"#, r#"[0,1,2,6,7]"#),
    (r#"{"range":{"d":{"gte":0.015}}}"#, r#"[0,1,2,6,7]"#),
    (r#"{"range":{"d":{"lt":0.015}}}"#, r#"[3,4,5]"#),
    (r#"{"range":{"d":{"lte":0.015}}}"#, r#"[3,4,5]"#),
    (r#"{"term":{"d":-1.5}}"#, r#"[3]"#),
    (r#"{"range":{"d":{"gt":-1.5}}}"#, r#"[0,1,2,4,5,6,7]"#),
    (r#"{"range":{"d":{"gte":-1.5}}}"#, r#"[0,1,2,3,4,5,6,7]"#),
    (r#"{"range":{"d":{"lt":-1.5}}}"#, r#"[]"#),
    (r#"{"range":{"d":{"lte":-1.5}}}"#, r#"[3]"#),
    (r#"{"term":{"d":"abc"}}"#, r#"ERR"#),
    (r#"{"range":{"d":{"gt":"abc"}}}"#, r#"ERR"#),
    (r#"{"range":{"d":{"gte":"abc"}}}"#, r#"ERR"#),
    (r#"{"range":{"d":{"lt":"abc"}}}"#, r#"ERR"#),
    (r#"{"range":{"d":{"lte":"abc"}}}"#, r#"ERR"#),
    (r#"{"term":{"d":true}}"#, r#"ERR"#),
    (r#"{"range":{"d":{"gt":true}}}"#, r#"ERR"#),
    (r#"{"range":{"d":{"gte":true}}}"#, r#"ERR"#),
    (r#"{"range":{"d":{"lt":true}}}"#, r#"ERR"#),
    (r#"{"range":{"d":{"lte":true}}}"#, r#"ERR"#),
    (r#"{"term":{"d":" 0.1"}}"#, r#"[0]"#),
    (r#"{"range":{"d":{"gt":" 0.1"}}}"#, r#"[1,2,6,7]"#),
    (r#"{"range":{"d":{"gte":" 0.1"}}}"#, r#"[0,1,2,6,7]"#),
    (r#"{"range":{"d":{"lt":" 0.1"}}}"#, r#"[3,4,5]"#),
    (r#"{"range":{"d":{"lte":" 0.1"}}}"#, r#"[0,3,4,5]"#),
    (r#"{"terms":{"d":[0.1,"1999.98",1.1]}}"#, r#"[0,1,7]"#),
    (r#"{"terms":{"d":[0.1,3.5e38]}}"#, r#"[0]"#),
    (r#"{"bool":{"filter":[{"term":{"d":0.1}}]}}"#, r#"[0]"#),
    (
        r#"{"bool":{"must_not":[{"term":{"d":0.1}}]}}"#,
        r#"[1,2,3,4,5,6,7]"#,
    ),
    (
        r#"{"bool":{"filter":[{"range":{"d":{"gte":0.1,"lte":1999.98}}}]}}"#,
        r#"[0,1,7]"#,
    ),
    (
        r#"{"constant_score":{"filter":{"term":{"d":1999.98}}}}"#,
        r#"[1,7]"#,
    ),
    (r#"{"range":{"d":{"gt":0.1,"lt":1999.98}}}"#, r#"[]"#),
    (
        r#"{"range":{"d":{"gte":"0.1","lte":"1999.98"}}}"#,
        r#"[0,1,7]"#,
    ),
    (r#"{"match":{"d":0.1}}"#, r#"[0]"#),
    (r#"{"match":{"d":"1999.98"}}"#, r#"[1,7]"#),
    (r#"{"query_string":{"query":"d:0.1"}}"#, r#"[0]"#),
    (r#"{"query_string":{"query":"d:1.1"}}"#, r#"[]"#),
    (
        r#"{"query_string":{"query":"d:[0.1 TO 1999.98]"}}"#,
        r#"[0,1,7]"#,
    ),
    (
        r#"{"query_string":{"query":"d:{0.1 TO 1999.98}"}}"#,
        r#"[]"#,
    ),
    (r#"{"query_string":{"query":"d:>0.1"}}"#, r#"[1,2,6,7]"#),
    (r#"{"query_string":{"query":"d:<=0.1"}}"#, r#"[0,3,4,5]"#),
    (
        r#"{"simple_query_string":{"query":"0.1","fields":["d"]}}"#,
        r#"[0]"#,
    ),
    (r#"{"term":{"s":0.1}}"#, r#"[0]"#),
    (r#"{"range":{"s":{"gt":0.1}}}"#, r#"[1,2]"#),
    (r#"{"range":{"s":{"gte":0.1}}}"#, r#"[0,1,2]"#),
    (r#"{"range":{"s":{"lt":0.1}}}"#, r#"[3,4,5,6,7]"#),
    (r#"{"range":{"s":{"lte":0.1}}}"#, r#"[0,3,4,5,6,7]"#),
    (r#"{"term":{"s":"0.1"}}"#, r#"[0]"#),
    (r#"{"range":{"s":{"gt":"0.1"}}}"#, r#"[1,2]"#),
    (r#"{"range":{"s":{"gte":"0.1"}}}"#, r#"[0,1,2]"#),
    (r#"{"range":{"s":{"lt":"0.1"}}}"#, r#"[3,4,5,6,7]"#),
    (r#"{"range":{"s":{"lte":"0.1"}}}"#, r#"[0,3,4,5,6,7]"#),
    (r#"{"term":{"s":1999.98}}"#, r#"[]"#),
    (r#"{"range":{"s":{"gt":1999.98}}}"#, r#"[]"#),
    (r#"{"range":{"s":{"gte":1999.98}}}"#, r#"[]"#),
    (r#"{"range":{"s":{"lt":1999.98}}}"#, r#"[0,1,2,3,4,5,6,7]"#),
    (r#"{"range":{"s":{"lte":1999.98}}}"#, r#"[0,1,2,3,4,5,6,7]"#),
    (r#"{"term":{"s":"1999.98"}}"#, r#"[]"#),
    (r#"{"range":{"s":{"gt":"1999.98"}}}"#, r#"[]"#),
    (r#"{"range":{"s":{"gte":"1999.98"}}}"#, r#"[]"#),
    (
        r#"{"range":{"s":{"lt":"1999.98"}}}"#,
        r#"[0,1,2,3,4,5,6,7]"#,
    ),
    (
        r#"{"range":{"s":{"lte":"1999.98"}}}"#,
        r#"[0,1,2,3,4,5,6,7]"#,
    ),
    (r#"{"term":{"s":1.1}}"#, r#"[]"#),
    (r#"{"range":{"s":{"gt":1.1}}}"#, r#"[1]"#),
    (r#"{"range":{"s":{"gte":1.1}}}"#, r#"[1]"#),
    (r#"{"range":{"s":{"lt":1.1}}}"#, r#"[0,2,3,4,5,6,7]"#),
    (r#"{"range":{"s":{"lte":1.1}}}"#, r#"[0,2,3,4,5,6,7]"#),
    (r#"{"term":{"s":1000.3}}"#, r#"[]"#),
    (r#"{"range":{"s":{"gt":1000.3}}}"#, r#"[]"#),
    (r#"{"range":{"s":{"gte":1000.3}}}"#, r#"[]"#),
    (r#"{"range":{"s":{"lt":1000.3}}}"#, r#"[0,1,2,3,4,5,6,7]"#),
    (r#"{"range":{"s":{"lte":1000.3}}}"#, r#"[0,1,2,3,4,5,6,7]"#),
    (r#"{"term":{"s":16777217}}"#, r#"[]"#),
    (r#"{"range":{"s":{"gt":16777217}}}"#, r#"[]"#),
    (r#"{"range":{"s":{"gte":16777217}}}"#, r#"[]"#),
    (r#"{"range":{"s":{"lt":16777217}}}"#, r#"[0,1,2,3,4,5,6,7]"#),
    (
        r#"{"range":{"s":{"lte":16777217}}}"#,
        r#"[0,1,2,3,4,5,6,7]"#,
    ),
    (r#"{"term":{"s":16777218}}"#, r#"[]"#),
    (r#"{"range":{"s":{"gt":16777218}}}"#, r#"[]"#),
    (r#"{"range":{"s":{"gte":16777218}}}"#, r#"[]"#),
    (r#"{"range":{"s":{"lt":16777218}}}"#, r#"[0,1,2,3,4,5,6,7]"#),
    (
        r#"{"range":{"s":{"lte":16777218}}}"#,
        r#"[0,1,2,3,4,5,6,7]"#,
    ),
    (r#"{"term":{"s":-0.0}}"#, r#"[4,5]"#),
    (r#"{"range":{"s":{"gt":-0.0}}}"#, r#"[0,1,2,6,7]"#),
    (r#"{"range":{"s":{"gte":-0.0}}}"#, r#"[0,1,2,4,5,6,7]"#),
    (r#"{"range":{"s":{"lt":-0.0}}}"#, r#"[3]"#),
    (r#"{"range":{"s":{"lte":-0.0}}}"#, r#"[3,4,5]"#),
    (r#"{"term":{"s":0.0}}"#, r#"[4,5]"#),
    (r#"{"range":{"s":{"gt":0.0}}}"#, r#"[0,1,2,6,7]"#),
    (r#"{"range":{"s":{"gte":0.0}}}"#, r#"[0,1,2,4,5,6,7]"#),
    (r#"{"range":{"s":{"lt":0.0}}}"#, r#"[3]"#),
    (r#"{"range":{"s":{"lte":0.0}}}"#, r#"[3,4,5]"#),
    (r#"{"term":{"s":"-0.0"}}"#, r#"[4,5]"#),
    (r#"{"range":{"s":{"gt":"-0.0"}}}"#, r#"[0,1,2,6,7]"#),
    (r#"{"range":{"s":{"gte":"-0.0"}}}"#, r#"[0,1,2,4,5,6,7]"#),
    (r#"{"range":{"s":{"lt":"-0.0"}}}"#, r#"[3]"#),
    (r#"{"range":{"s":{"lte":"-0.0"}}}"#, r#"[3,4,5]"#),
    (r#"{"term":{"s":3.4028235e38}}"#, r#"[]"#),
    (r#"{"range":{"s":{"gt":3.4028235e38}}}"#, r#"[]"#),
    (r#"{"range":{"s":{"gte":3.4028235e38}}}"#, r#"[]"#),
    (
        r#"{"range":{"s":{"lt":3.4028235e38}}}"#,
        r#"[0,1,2,3,4,5,6,7]"#,
    ),
    (
        r#"{"range":{"s":{"lte":3.4028235e38}}}"#,
        r#"[0,1,2,3,4,5,6,7]"#,
    ),
    (r#"{"term":{"s":3.5e38}}"#, r#"[]"#),
    (r#"{"range":{"s":{"gt":3.5e38}}}"#, r#"[]"#),
    (r#"{"range":{"s":{"gte":3.5e38}}}"#, r#"[]"#),
    (r#"{"range":{"s":{"lt":3.5e38}}}"#, r#"[0,1,2,3,4,5,6,7]"#),
    (r#"{"range":{"s":{"lte":3.5e38}}}"#, r#"[0,1,2,3,4,5,6,7]"#),
    (r#"{"term":{"s":1e39}}"#, r#"[]"#),
    (r#"{"range":{"s":{"gt":1e39}}}"#, r#"[]"#),
    (r#"{"range":{"s":{"gte":1e39}}}"#, r#"[]"#),
    (r#"{"range":{"s":{"lt":1e39}}}"#, r#"[0,1,2,3,4,5,6,7]"#),
    (r#"{"range":{"s":{"lte":1e39}}}"#, r#"[0,1,2,3,4,5,6,7]"#),
    (r#"{"term":{"s":-1e39}}"#, r#"[]"#),
    (r#"{"range":{"s":{"gt":-1e39}}}"#, r#"[0,1,2,3,4,5,6,7]"#),
    (r#"{"range":{"s":{"gte":-1e39}}}"#, r#"[0,1,2,3,4,5,6,7]"#),
    (r#"{"range":{"s":{"lt":-1e39}}}"#, r#"[]"#),
    (r#"{"range":{"s":{"lte":-1e39}}}"#, r#"[]"#),
    (r#"{"term":{"s":65504}}"#, r#"[]"#),
    (r#"{"range":{"s":{"gt":65504}}}"#, r#"[]"#),
    (r#"{"range":{"s":{"gte":65504}}}"#, r#"[]"#),
    (r#"{"range":{"s":{"lt":65504}}}"#, r#"[0,1,2,3,4,5,6,7]"#),
    (r#"{"range":{"s":{"lte":65504}}}"#, r#"[0,1,2,3,4,5,6,7]"#),
    (r#"{"term":{"s":65520}}"#, r#"[]"#),
    (r#"{"range":{"s":{"gt":65520}}}"#, r#"[]"#),
    (r#"{"range":{"s":{"gte":65520}}}"#, r#"[]"#),
    (r#"{"range":{"s":{"lt":65520}}}"#, r#"[0,1,2,3,4,5,6,7]"#),
    (r#"{"range":{"s":{"lte":65520}}}"#, r#"[0,1,2,3,4,5,6,7]"#),
    (r#"{"term":{"s":19.99}}"#, r#"[1]"#),
    (r#"{"range":{"s":{"gt":19.99}}}"#, r#"[]"#),
    (r#"{"range":{"s":{"gte":19.99}}}"#, r#"[1]"#),
    (r#"{"range":{"s":{"lt":19.99}}}"#, r#"[0,2,3,4,5,6,7]"#),
    (r#"{"range":{"s":{"lte":19.99}}}"#, r#"[0,1,2,3,4,5,6,7]"#),
    (r#"{"term":{"s":1.005}}"#, r#"[2]"#),
    (r#"{"range":{"s":{"gt":1.005}}}"#, r#"[1]"#),
    (r#"{"range":{"s":{"gte":1.005}}}"#, r#"[1,2]"#),
    (r#"{"range":{"s":{"lt":1.005}}}"#, r#"[0,3,4,5,6,7]"#),
    (r#"{"range":{"s":{"lte":1.005}}}"#, r#"[0,2,3,4,5,6,7]"#),
    (r#"{"term":{"s":0.015}}"#, r#"[7]"#),
    (r#"{"range":{"s":{"gt":0.015}}}"#, r#"[0,1,2]"#),
    (r#"{"range":{"s":{"gte":0.015}}}"#, r#"[0,1,2,7]"#),
    (r#"{"range":{"s":{"lt":0.015}}}"#, r#"[3,4,5,6]"#),
    (r#"{"range":{"s":{"lte":0.015}}}"#, r#"[3,4,5,6,7]"#),
    (r#"{"term":{"s":-1.5}}"#, r#"[3]"#),
    (r#"{"range":{"s":{"gt":-1.5}}}"#, r#"[0,1,2,4,5,6,7]"#),
    (r#"{"range":{"s":{"gte":-1.5}}}"#, r#"[0,1,2,3,4,5,6,7]"#),
    (r#"{"range":{"s":{"lt":-1.5}}}"#, r#"[]"#),
    (r#"{"range":{"s":{"lte":-1.5}}}"#, r#"[3]"#),
    (r#"{"term":{"s":"abc"}}"#, r#"ERR"#),
    (r#"{"range":{"s":{"gt":"abc"}}}"#, r#"ERR"#),
    (r#"{"range":{"s":{"gte":"abc"}}}"#, r#"ERR"#),
    (r#"{"range":{"s":{"lt":"abc"}}}"#, r#"ERR"#),
    (r#"{"range":{"s":{"lte":"abc"}}}"#, r#"ERR"#),
    (r#"{"term":{"s":true}}"#, r#"ERR"#),
    (r#"{"range":{"s":{"gt":true}}}"#, r#"ERR"#),
    (r#"{"range":{"s":{"gte":true}}}"#, r#"ERR"#),
    (r#"{"range":{"s":{"lt":true}}}"#, r#"ERR"#),
    (r#"{"range":{"s":{"lte":true}}}"#, r#"ERR"#),
    (r#"{"term":{"s":" 0.1"}}"#, r#"[0]"#),
    (r#"{"range":{"s":{"gt":" 0.1"}}}"#, r#"[1,2]"#),
    (r#"{"range":{"s":{"gte":" 0.1"}}}"#, r#"[0,1,2]"#),
    (r#"{"range":{"s":{"lt":" 0.1"}}}"#, r#"[3,4,5,6,7]"#),
    (r#"{"range":{"s":{"lte":" 0.1"}}}"#, r#"[0,3,4,5,6,7]"#),
    (r#"{"terms":{"s":[0.1,"1999.98",1.1]}}"#, r#"[0]"#),
    (r#"{"terms":{"s":[0.1,3.5e38]}}"#, r#"[0]"#),
    (r#"{"bool":{"filter":[{"term":{"s":0.1}}]}}"#, r#"[0]"#),
    (
        r#"{"bool":{"must_not":[{"term":{"s":0.1}}]}}"#,
        r#"[1,2,3,4,5,6,7]"#,
    ),
    (
        r#"{"bool":{"filter":[{"range":{"s":{"gte":0.1,"lte":1999.98}}}]}}"#,
        r#"[0,1,2]"#,
    ),
    (
        r#"{"constant_score":{"filter":{"term":{"s":1999.98}}}}"#,
        r#"[]"#,
    ),
    (r#"{"range":{"s":{"gt":0.1,"lt":1999.98}}}"#, r#"[1,2]"#),
    (
        r#"{"range":{"s":{"gte":"0.1","lte":"1999.98"}}}"#,
        r#"[0,1,2]"#,
    ),
];

/// `(filters aggregation, "a,b,c" doc counts)`.
const AGG_CASES: &[(&str, &str)] = &[
    (
        r#"{"filters":{"filters":{"a":{"term":{"f":0.1}},"b":{"range":{"f":{"gte":0.1,"lte":1999.98}}},"c":{"term":{"f":-0.0}}}}}"#,
        r#"1,2,1"#,
    ),
    (
        r#"{"filters":{"filters":{"a":{"term":{"h":0.1}},"b":{"range":{"h":{"gte":0.1,"lte":1999.98}}},"c":{"term":{"h":-0.0}}}}}"#,
        r#"1,2,1"#,
    ),
    (
        r#"{"filters":{"filters":{"a":{"term":{"d":0.1}},"b":{"range":{"d":{"gte":0.1,"lte":1999.98}}},"c":{"term":{"d":-0.0}}}}}"#,
        r#"1,3,1"#,
    ),
];

async fn seeded(n: &Node) {
    let (st, r) = n.call("PUT", "/nums", MAPPING).await;
    assert_eq!(st, StatusCode::OK, "{r}");
    let mut body = String::new();
    for (i, doc) in DOCS.iter().enumerate() {
        body.push_str(&format!(
            "{{\"index\":{{\"_index\":\"nums\",\"_id\":\"{i}\"}}}}\n{doc}\n"
        ));
    }
    let (status, reply) = n.call("POST", "/_bulk?refresh=true", &body).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(reply["errors"], false, "bulk: {reply}");
}

fn hit_ids(v: &Value) -> String {
    let mut ids: Vec<u32> = v["hits"]["hits"]
        .as_array()
        .expect("hits")
        .iter()
        .map(|h| h["_id"].as_str().expect("id").parse().expect("numeric id"))
        .collect();
    ids.sort_unstable();
    format!(
        "[{}]",
        ids.iter().map(u32::to_string).collect::<Vec<_>>().join(",")
    )
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn float_family_literals_match_opensearch() {
    let n = node().await;
    seeded(&n).await;
    let mut failures = Vec::new();
    for (query, expected) in CASES {
        let body = format!(r#"{{"size":20,"sort":["_doc"],"query":{query}}}"#);
        let (status, value) = n.call("POST", "/nums/_search", &body).await;
        let got = if status == StatusCode::OK {
            hit_ids(&value)
        } else {
            assert_eq!(status, StatusCode::BAD_REQUEST, "{query}: {value}");
            "ERR".to_owned()
        };
        if got != *expected {
            failures.push(format!("{query}: expected {expected}, got {got}"));
        }
    }
    n.shutdown().await;
    assert!(
        failures.is_empty(),
        "{} of {} cases differ from OpenSearch:\n{}",
        failures.len(),
        CASES.len(),
        failures.join("\n")
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn float_family_literals_in_filters_aggregation() {
    let n = node().await;
    seeded(&n).await;
    for (agg, expected) in AGG_CASES {
        let body = format!(r#"{{"size":0,"aggs":{{"x":{agg}}}}}"#);
        let (status, value) = n.call("POST", "/nums/_search", &body).await;
        assert_eq!(status, StatusCode::OK, "{agg}: {value}");
        let b = &value["aggregations"]["x"]["buckets"];
        let got = format!(
            "{},{},{}",
            b["a"]["doc_count"], b["b"]["doc_count"], b["c"]["doc_count"]
        );
        assert_eq!(got, *expected, "{agg}");
    }
    n.shutdown().await;
}

/// Bucket keys and counts of a numeric `range` aggregation, in response order.
async fn range_buckets(n: &Node, field: &str, ranges: &str) -> Vec<(String, u64)> {
    let body = format!(
        r#"{{"size":0,"aggs":{{"x":{{"range":{{"field":"{field}","ranges":{ranges}}}}}}}}}"#
    );
    let (status, value) = n.call("POST", "/nums/_search", &body).await;
    assert_eq!(status, StatusCode::OK, "{value}");
    value["aggregations"]["x"]["buckets"]
        .as_array()
        .expect("buckets")
        .iter()
        .map(|b| {
            (
                b["key"].as_str().expect("key").to_owned(),
                b["doc_count"].as_u64().expect("count"),
            )
        })
        .collect()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn range_aggregation_buckets_are_sorted_and_use_unrounded_bounds() {
    let n = node().await;
    seeded(&n).await;
    // Verified against OpenSearch 3.10.1: ranges are sorted by (from, to) whatever the request
    // order, and bounds are compared as doubles without rounding to the field precision.
    let unordered = r#"[{"from":1},{"to":5},{"from":0.1,"to":2},{"key":"x","from":-1,"to":0.1}]"#;
    let got = range_buckets(&n, "d", unordered).await;
    let keys: Vec<&str> = got.iter().map(|(k, _)| k.as_str()).collect();
    assert_eq!(keys, ["*-5.0", "x", "0.1-2.0", "1.0-*"]);
    let counts: Vec<u64> = got.iter().map(|(_, c)| *c).collect();
    assert_eq!(counts, [4, 2, 1, 4]);

    let boundaries = r#"[{"from":1999.98},{"to":0.1},{"from":0.1,"to":1999.98}]"#;
    for (field, expected) in [("f", [3, 2, 3]), ("h", [4, 2, 2]), ("d", [3, 1, 4])] {
        let got = range_buckets(&n, field, boundaries).await;
        let keys: Vec<&str> = got.iter().map(|(k, _)| k.as_str()).collect();
        assert_eq!(keys, ["*-0.1", "0.1-1999.98", "1999.98-*"], "{field}");
        let counts: Vec<u64> = got.iter().map(|(_, c)| *c).collect();
        assert_eq!(counts, expected, "{field}");
    }
    n.shutdown().await;
}
