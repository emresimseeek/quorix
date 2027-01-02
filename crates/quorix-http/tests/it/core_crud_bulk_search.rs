//! End-to-end acceptance tests: Core CRUD, `_bulk` (NDJSON +
//! `bulk_stream`), `_mget`, `_search`, `_msearch`, and `_count` over a real `QuorixHttpServer`
//! (`127.0.0.1:0`, HTTP/1.1 + HTTP/2 `h2c`) backed by `CoreHttpHandler` + `SingleNodeEngine`
//! (real `quorix-index` `.qseg` segments searched through `quorix-search`).

#![deny(unsafe_code)]
#![cfg(not(miri))]

use std::io::Read;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::pin::pin;
use std::sync::Arc;
use std::time::Duration;

use flate2::read::MultiGzDecoder;
use hyper::body::{Body, Bytes, Incoming};
use hyper::header::{ACCEPT_ENCODING, CONTENT_ENCODING, CONTENT_TYPE, HeaderName, HeaderValue};
use hyper::{HeaderMap, Method, Request, StatusCode, Version};
use hyper_util::rt::{TokioExecutor, TokioIo};
use quorix_common::{BreakerLimits, CircuitBreakerRegistry};
use quorix_http::{
    CoreHttpHandler, FullBytesBody, HttpServerConfig, QUORIX_CRATE_VERSION, QUORIX_VERSION_HEADER,
    QuorixHttpServer, ServerHandle, SingleNodeEngine,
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
    engine: Arc<SingleNodeEngine>,
    handle: Option<ServerHandle>,
}

struct Reply {
    status: StatusCode,
    headers: HeaderMap,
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
    let engine = quorix_http::new_engine().expect("engine");
    let handler = Arc::new(CoreHttpHandler::new(Arc::clone(&engine), info));
    let handle = server.start(handler);
    Node {
        addr,
        engine,
        handle: Some(handle),
    }
}

impl Node {
    async fn send(&self, method: &str, path: &str, body: &str, extra: &[(&str, &str)]) -> Reply {
        let ndjson = path.contains("_bulk") || path.contains("_msearch");
        let mut builder = Request::builder()
            .method(Method::from_bytes(method.as_bytes()).expect("method"))
            .uri(format!("http://{}{path}", self.addr))
            .header(
                CONTENT_TYPE,
                if ndjson {
                    "application/x-ndjson"
                } else {
                    "application/json"
                },
            );
        for (k, v) in extra {
            builder = builder.header(
                HeaderName::from_bytes(k.as_bytes()).expect("header name"),
                HeaderValue::from_str(v).expect("header value"),
            );
        }
        let req = builder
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
        let headers = resp.headers().clone();
        let body = read_response_bytes(resp.into_body()).await;
        drop(sender);
        let _ = conn_task.await;
        Reply {
            status,
            headers,
            body,
        }
    }

    async fn call(&self, method: &str, path: &str, body: &str) -> Reply {
        self.send(method, path, body, &[]).await
    }

    async fn call_h2(&self, method: &str, path: &str, body: &str) -> (Reply, Version) {
        let req = Request::builder()
            .method(Method::from_bytes(method.as_bytes()).expect("method"))
            .uri(format!("http://{}{path}", self.addr))
            .header(CONTENT_TYPE, "application/x-ndjson")
            .body(FullBytesBody::new(Bytes::copy_from_slice(body.as_bytes())))
            .expect("request");
        let stream = TcpStream::connect(self.addr).await.expect("connect h2");
        let (mut sender, conn) =
            hyper::client::conn::http2::handshake(TokioExecutor::new(), TokioIo::new(stream))
                .await
                .expect("h2 handshake");
        let conn_task = tokio::spawn(async move {
            let _ = conn.await;
        });
        let resp = sender.send_request(req).await.expect("h2 response");
        let status = resp.status();
        let headers = resp.headers().clone();
        let version = resp.version();
        let body = read_response_bytes(resp.into_body()).await;
        drop(sender);
        let _ = conn_task.await;
        (
            Reply {
                status,
                headers,
                body,
            },
            version,
        )
    }

    async fn shutdown(mut self) {
        if let Some(handle) = self.handle.take() {
            handle.shutdown_and_wait().await.expect("shutdown");
        }
    }
}

fn ids(hits: &Value) -> Vec<String> {
    hits["hits"]["hits"]
        .as_array()
        .expect("hits array")
        .iter()
        .map(|h| h["_id"].as_str().expect("_id").to_owned())
        .collect()
}

fn assert_json_headers(reply: &Reply) {
    assert_eq!(
        reply
            .headers
            .get(CONTENT_TYPE)
            .and_then(|v| v.to_str().ok()),
        Some("application/json; charset=UTF-8")
    );
    assert_eq!(
        reply
            .headers
            .get(HeaderName::from_static(QUORIX_VERSION_HEADER))
            .and_then(|v| v.to_str().ok()),
        Some(QUORIX_CRATE_VERSION)
    );
}

// ---------------------------------------------------------------------------------------------
// 1. Core operation groups
// ---------------------------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn info_index_create_get_exists_source_delete_flow() {
    let n = node().await;

    // info
    let info = n.call("GET", "/", "").await;
    assert_eq!(info.status, StatusCode::OK);
    assert_json_headers(&info);
    assert_eq!(info.json()["version"]["number"], "3.10.1");
    let head_info = n.call("HEAD", "/", "").await;
    assert_eq!(head_info.status, StatusCode::OK);
    assert!(head_info.body.is_empty());

    // index with explicit id: 201 then 200 with exact OpenSearch envelope.
    let created = n
        .call(
            "PUT",
            "/books/_doc/1",
            r#"{"title":"Rust in Action","year":2021}"#,
        )
        .await;
    assert_eq!(created.status, StatusCode::CREATED);
    assert_json_headers(&created);
    let body = created.json();
    assert_eq!(body["_index"], "books");
    assert_eq!(body["_id"], "1");
    assert_eq!(body["_version"], 1);
    assert_eq!(body["result"], "created");
    assert_eq!(
        body["_shards"],
        json!({"total":2,"successful":1,"failed":0})
    );
    assert_eq!(body["_seq_no"], 0);
    assert_eq!(body["_primary_term"], 1);

    let updated = n
        .call(
            "PUT",
            "/books/_doc/1",
            r#"{"title":"Rust in Action 2e","year":2024}"#,
        )
        .await;
    assert_eq!(updated.status, StatusCode::OK);
    let body = updated.json();
    assert_eq!(body["result"], "updated");
    assert_eq!(body["_version"], 2);
    assert_eq!(body["_seq_no"], 1);

    // index with auto-generated FlakeID.
    let auto = n.call("POST", "/books/_doc", r#"{"title":"Auto"}"#).await;
    assert_eq!(auto.status, StatusCode::CREATED);
    let auto_body = auto.json();
    let auto_id = auto_body["_id"].as_str().expect("auto id").to_owned();
    assert_eq!(auto_id.len(), 20, "FlakeID is a 20-char URL-safe base64 id");
    assert!(
        auto_id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
    );
    assert_eq!(auto_body["result"], "created");

    // create: 201 then 409 duplicate; op_type=create on _doc as well.
    let c1 = n
        .call("PUT", "/books/_create/2", r#"{"title":"Created"}"#)
        .await;
    assert_eq!(c1.status, StatusCode::CREATED);
    let c2 = n
        .call("PUT", "/books/_create/2", r#"{"title":"Dup"}"#)
        .await;
    assert_eq!(c2.status, StatusCode::CONFLICT);
    let err = c2.json();
    assert_eq!(err["status"], 409);
    assert_eq!(err["error"]["type"], "version_conflict_engine_exception");
    let c3 = n
        .call("PUT", "/books/_doc/2?op_type=create", r#"{"title":"Dup"}"#)
        .await;
    assert_eq!(c3.status, StatusCode::CONFLICT);
    let c4 = n
        .call("POST", "/books/_create/3", r#"{"title":"POST create"}"#)
        .await;
    assert_eq!(c4.status, StatusCode::CREATED);

    // get (real-time, no refresh yet) with full envelope.
    let got = n.call("GET", "/books/_doc/1", "").await;
    assert_eq!(got.status, StatusCode::OK);
    assert_json_headers(&got);
    let g = got.json();
    assert_eq!(g["found"], true);
    assert_eq!(g["_version"], 2);
    assert_eq!(g["_seq_no"], 1);
    assert_eq!(g["_primary_term"], 1);
    assert_eq!(
        g["_source"],
        json!({"title":"Rust in Action 2e","year":2024})
    );
    let filtered = n
        .call("GET", "/books/_doc/1?_source_includes=title", "")
        .await
        .json();
    assert_eq!(filtered["_source"], json!({"title":"Rust in Action 2e"}));
    let no_src = n
        .call("GET", "/books/_doc/1?_source=false", "")
        .await
        .json();
    assert!(no_src.get("_source").is_none());

    let missing = n.call("GET", "/books/_doc/nope", "").await;
    assert_eq!(missing.status, StatusCode::NOT_FOUND);
    assert_eq!(
        missing.json(),
        json!({"_index":"books","_id":"nope","found":false})
    );
    let no_index = n.call("GET", "/ghost/_doc/1", "").await;
    assert_eq!(no_index.status, StatusCode::NOT_FOUND);
    assert_eq!(
        no_index.json()["error"]["type"],
        "index_not_found_exception"
    );

    // exists (HEAD)
    let h200 = n.call("HEAD", "/books/_doc/1", "").await;
    assert_eq!(h200.status, StatusCode::OK);
    assert!(h200.body.is_empty());
    let h404 = n.call("HEAD", "/books/_doc/nope", "").await;
    assert_eq!(h404.status, StatusCode::NOT_FOUND);
    assert!(h404.body.is_empty());

    // get_source / exists_source
    let src = n.call("GET", "/books/_source/1", "").await;
    assert_eq!(src.status, StatusCode::OK);
    assert_eq!(src.json(), json!({"title":"Rust in Action 2e","year":2024}));
    let src_inc = n
        .call("GET", "/books/_source/1?_source_excludes=year", "")
        .await;
    assert_eq!(src_inc.json(), json!({"title":"Rust in Action 2e"}));
    let src_missing = n.call("GET", "/books/_source/nope", "").await;
    assert_eq!(src_missing.status, StatusCode::NOT_FOUND);
    assert_eq!(src_missing.json()["status"], 404);
    let hs200 = n.call("HEAD", "/books/_source/1", "").await;
    assert_eq!(hs200.status, StatusCode::OK);
    assert!(hs200.body.is_empty());
    let hs404 = n.call("HEAD", "/books/_source/nope", "").await;
    assert_eq!(hs404.status, StatusCode::NOT_FOUND);

    // delete: 200 deleted, then 404 not_found; version / seq_no advance.
    let del = n.call("DELETE", "/books/_doc/1", "").await;
    assert_eq!(del.status, StatusCode::OK);
    let d = del.json();
    assert_eq!(d["result"], "deleted");
    assert!(d["_version"].as_u64().expect("version") > 2);
    assert!(d["_seq_no"].as_u64().expect("seq") > 1);
    let del2 = n.call("DELETE", "/books/_doc/1", "").await;
    assert_eq!(del2.status, StatusCode::NOT_FOUND);
    assert_eq!(del2.json()["result"], "not_found");
    assert_eq!(
        n.call("GET", "/books/_doc/1", "").await.status,
        StatusCode::NOT_FOUND
    );

    // unimplemented non-Core route → structured 501.
    let cat = n.call("GET", "/_cat/health", "").await;
    assert_eq!(cat.status, StatusCode::NOT_IMPLEMENTED);
    assert_eq!(cat.json()["error"]["type"], "not_implemented_exception");

    n.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn optimistic_concurrency_and_external_versioning() {
    let n = node().await;
    let first = n.call("PUT", "/occ/_doc/1", r#"{"v":1}"#).await.json();
    let (seq, term) = (
        first["_seq_no"].as_i64().expect("seq"),
        first["_primary_term"].as_i64().expect("term"),
    );

    let stale = n
        .call(
            "PUT",
            &format!("/occ/_doc/1?if_seq_no={}&if_primary_term={term}", seq + 5),
            r#"{"v":2}"#,
        )
        .await;
    assert_eq!(stale.status, StatusCode::CONFLICT);
    assert_eq!(
        stale.json()["error"]["type"],
        "version_conflict_engine_exception"
    );

    let ok = n
        .call(
            "PUT",
            &format!("/occ/_doc/1?if_seq_no={seq}&if_primary_term={term}"),
            r#"{"v":2}"#,
        )
        .await;
    assert_eq!(ok.status, StatusCode::OK);

    let ext = n
        .call(
            "PUT",
            "/occ/_doc/e?version=7&version_type=external",
            r#"{"v":1}"#,
        )
        .await;
    assert_eq!(ext.status, StatusCode::CREATED);
    assert_eq!(ext.json()["_version"], 7);
    let older = n
        .call(
            "PUT",
            "/occ/_doc/e?version=3&version_type=external",
            r#"{"v":2}"#,
        )
        .await;
    assert_eq!(older.status, StatusCode::CONFLICT);
    let gte = n
        .call(
            "PUT",
            "/occ/_doc/e?version=7&version_type=external_gte",
            r#"{"v":3}"#,
        )
        .await;
    assert_eq!(gte.status, StatusCode::OK);
    n.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn update_partial_merge_upsert_doc_as_upsert_and_noop() {
    let n = node().await;
    n.call(
        "PUT",
        "/upd/_doc/1",
        r#"{"a":1,"nested":{"x":1,"y":2},"tags":["t"]}"#,
    )
    .await;

    let merged = n
        .call(
            "POST",
            "/upd/_update/1",
            r#"{"doc":{"nested":{"y":3},"b":true}}"#,
        )
        .await;
    assert_eq!(merged.status, StatusCode::OK);
    let m = merged.json();
    assert_eq!(m["result"], "updated");
    assert_eq!(m["_version"], 2);
    let src = n.call("GET", "/upd/_source/1", "").await.json();
    assert_eq!(
        src,
        json!({"a":1,"nested":{"x":1,"y":3},"tags":["t"],"b":true})
    );

    // identical merge → noop (version unchanged).
    let noop = n
        .call("POST", "/upd/_update/1", r#"{"doc":{"nested":{"y":3}}}"#)
        .await;
    assert_eq!(noop.status, StatusCode::OK);
    let nb = noop.json();
    assert_eq!(nb["result"], "noop");
    assert_eq!(nb["_version"], 2);
    // detect_noop=false forces a write.
    let forced = n
        .call(
            "POST",
            "/upd/_update/1",
            r#"{"doc":{"nested":{"y":3}},"detect_noop":false}"#,
        )
        .await
        .json();
    assert_eq!(forced["result"], "updated");

    // missing doc without upsert → 404 document_missing_exception.
    let miss = n
        .call("POST", "/upd/_update/zzz", r#"{"doc":{"a":1}}"#)
        .await;
    assert_eq!(miss.status, StatusCode::NOT_FOUND);
    assert_eq!(miss.json()["error"]["type"], "document_missing_exception");

    // upsert
    let ups = n
        .call(
            "POST",
            "/upd/_update/u1",
            r#"{"doc":{"a":2},"upsert":{"a":100,"seeded":true}}"#,
        )
        .await;
    assert_eq!(ups.status, StatusCode::CREATED);
    assert_eq!(ups.json()["result"], "created");
    assert_eq!(
        n.call("GET", "/upd/_source/u1", "").await.json(),
        json!({"a":100,"seeded":true})
    );
    // doc_as_upsert
    let dau = n
        .call(
            "POST",
            "/upd/_update/u2",
            r#"{"doc":{"a":5},"doc_as_upsert":true}"#,
        )
        .await;
    assert_eq!(dau.status, StatusCode::CREATED);
    assert_eq!(
        n.call("GET", "/upd/_source/u2", "").await.json(),
        json!({"a":5})
    );
    // _source in response
    let with_get = n
        .call("POST", "/upd/_update/u2?_source=true", r#"{"doc":{"a":6}}"#)
        .await
        .json();
    assert_eq!(with_get["get"]["found"], true);
    assert_eq!(with_get["get"]["_source"], json!({"a":6}));
    // retry_on_conflict accepted
    let retry = n
        .call(
            "POST",
            "/upd/_update/u2?retry_on_conflict=3",
            r#"{"doc":{"a":7}}"#,
        )
        .await;
    assert_eq!(retry.status, StatusCode::OK);
    n.shutdown().await;
}

// ---------------------------------------------------------------------------------------------
// 2. Mixed `_bulk` partial success
// ---------------------------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn mixed_bulk_partial_success_commits_every_valid_item() {
    let n = node().await;
    n.engine
        .create_index(
            "strict",
            br#"{"mappings":{"dynamic":"strict","properties":{"known":{"type":"long"}}}}"#,
        )
        .expect("create strict index");
    n.call("PUT", "/mixed/_doc/dup", r#"{"name":"seed","n":0}"#)
        .await;
    n.call("PUT", "/mixed/_doc/del", r#"{"name":"to-delete","n":0}"#)
        .await;

    let bulk = [
        r#"{"index":{"_index":"mixed","_id":"1"}}"#,
        r#"{"name":"alpha","n":1}"#,
        r#"{"create":{"_index":"mixed","_id":"dup"}}"#,
        r#"{"name":"clash","n":9}"#,
        r#"{"index":{"_index":"strict","_id":"s1"}}"#,
        r#"{"unknown_field":1}"#,
        r#"{"update":{"_index":"mixed","_id":"1"}}"#,
        r#"{"doc":{"n":2}}"#,
        r#"{"index":{"_index":"mixed","_id":"cas","if_seq_no":99,"if_primary_term":1}}"#,
        r#"{"name":"stale-cas"}"#,
        r#"{"index":{"_index":"mixed"}}"#,
        r#"{"name":"auto-id","n":3}"#,
        r#"{"index":{"_index":"mixed","_id":"bad-type"}}"#,
        r#"{"name":"oops","n":"not-a-number"}"#,
        r#"{"delete":{"_index":"mixed","_id":"del"}}"#,
        r#"{"delete":{"_index":"mixed","_id":"ghost"}}"#,
        r#"{"index":{"_index":"strict","_id":"s2"}}"#,
        r#"{"known":5}"#,
    ]
    .join("\n")
        + "\n";
    let reply = n.call("POST", "/_bulk?refresh=true", &bulk).await;
    assert_eq!(reply.status, StatusCode::OK);
    assert_json_headers(&reply);
    let body = reply.json();
    assert_eq!(body["errors"], true);
    assert!(body["took"].is_u64());
    let items = body["items"].as_array().expect("items");
    assert_eq!(items.len(), 10);

    let item = |i: usize, action: &str| items[i][action].clone();
    assert_eq!(item(0, "index")["status"], 201);
    assert_eq!(item(0, "index")["result"], "created");
    assert_eq!(item(1, "create")["status"], 409);
    assert_eq!(
        item(1, "create")["error"]["type"],
        "version_conflict_engine_exception"
    );
    assert_eq!(item(2, "index")["status"], 400);
    assert_eq!(
        item(2, "index")["error"]["type"],
        "strict_dynamic_mapping_exception"
    );
    assert_eq!(item(3, "update")["status"], 200);
    assert_eq!(item(3, "update")["result"], "updated");
    assert_eq!(item(4, "index")["status"], 409);
    assert_eq!(
        item(4, "index")["error"]["type"],
        "version_conflict_engine_exception"
    );
    assert_eq!(item(5, "index")["status"], 201);
    assert_eq!(item(5, "index")["_id"].as_str().expect("auto id").len(), 20);
    assert_eq!(item(6, "index")["status"], 400);
    assert_eq!(
        item(6, "index")["error"]["type"],
        "mapper_parsing_exception"
    );
    assert_eq!(item(7, "delete")["status"], 200);
    assert_eq!(item(7, "delete")["result"], "deleted");
    assert_eq!(item(8, "delete")["status"], 404);
    assert_eq!(item(8, "delete")["result"], "not_found");
    assert_eq!(item(9, "index")["status"], 201);

    // 100% of valid items are committed & searchable (refresh=true).
    let mixed = n.call("GET", "/mixed/_search?size=50", "").await.json();
    let mut found = ids(&mixed);
    found.sort();
    assert!(found.contains(&"1".to_owned()));
    assert!(found.contains(&"dup".to_owned()));
    assert!(
        !found.contains(&"del".to_owned()),
        "deleted doc must be hidden: {found:?}"
    );
    assert!(!found.contains(&"cas".to_owned()));
    assert!(!found.contains(&"bad-type".to_owned()));
    assert_eq!(found.len(), 3, "1, dup, auto-id: {found:?}");
    assert_eq!(
        n.call("GET", "/mixed/_source/dup", "").await.json(),
        json!({"name":"seed","n":0}),
        "conflicting create must not overwrite"
    );
    assert_eq!(
        n.call("GET", "/mixed/_source/1", "").await.json(),
        json!({"name":"alpha","n":2})
    );
    let strict = n.call("GET", "/strict/_search", "").await.json();
    assert_eq!(strict["hits"]["total"]["value"], 1);
    assert_eq!(strict["hits"]["hits"][0]["_id"], "s2");
    n.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn bulk_stream_over_http2_and_http1_with_default_index() {
    let n = node().await;
    let payload = concat!(
        "{\"index\":{\"_id\":\"a\"}}\n{\"k\":1}\n",
        "{\"create\":{\"_id\":\"b\"}}\n{\"k\":2}\n",
        "{\"index\":{\"_id\":\"a\"}}\n{\"k\":1,\"k\":3}\n",
    );
    let (reply, version) = n
        .call_h2("POST", "/streamed/_bulk/stream?refresh=wait_for", payload)
        .await;
    assert_eq!(version, Version::HTTP_2);
    assert_eq!(reply.status, StatusCode::OK);
    let body = reply.json();
    assert_eq!(body["errors"], false);
    assert_eq!(body["items"].as_array().expect("items").len(), 3);
    assert_eq!(body["items"][2]["index"]["result"], "updated");
    // last-key-wins dedup persisted canonically.
    assert_eq!(
        n.call("GET", "/streamed/_source/a", "").await.json(),
        json!({"k":3})
    );
    let count = n.call("GET", "/streamed/_count", "").await.json();
    assert_eq!(count["count"], 2);

    let h1 = n
        .call(
            "PUT",
            "/_bulk/stream",
            "{\"index\":{\"_index\":\"streamed\",\"_id\":\"c\"}}\n{\"k\":4}\n",
        )
        .await;
    assert_eq!(h1.status, StatusCode::OK);
    assert_eq!(h1.json()["items"][0]["index"]["status"], 201);

    // Empty bulk is a request-level 400; malformed document JSON returns HTTP 200 with per-item 400
    // (OpenSearch 3.10.1 behavior) and no side effects.
    let empty = n.call("POST", "/_bulk", "").await;
    assert_eq!(empty.status, StatusCode::BAD_REQUEST);
    let bad = n
        .call(
            "POST",
            "/streamed/_bulk",
            "{\"index\":{\"_id\":\"z\"}}\n{not json}\n",
        )
        .await;
    assert_eq!(bad.status, StatusCode::OK);
    let bad_json = bad.json();
    assert_eq!(bad_json["errors"], true);
    assert_eq!(bad_json["items"][0]["index"]["status"], 400);
    assert_eq!(
        n.call("GET", "/streamed/_doc/z", "").await.status,
        StatusCode::NOT_FOUND
    );
    n.shutdown().await;
}

// ---------------------------------------------------------------------------------------------
// 3. mget
// ---------------------------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn mget_docs_and_ids_with_per_doc_filtering_and_errors() {
    let n = node().await;
    n.call("PUT", "/m1/_doc/1", r#"{"a":1,"b":2}"#).await;
    n.call("PUT", "/m1/_doc/2", r#"{"a":3,"b":4}"#).await;
    n.call("PUT", "/m2/_doc/9", r#"{"z":9}"#).await;

    let by_ids = n
        .call("POST", "/m1/_mget", r#"{"ids":[1,"2","nope"]}"#)
        .await;
    assert_eq!(by_ids.status, StatusCode::OK);
    let b = by_ids.json();
    let docs = b["docs"].as_array().expect("docs");
    assert_eq!(docs.len(), 3);
    assert_eq!(docs[0]["found"], true);
    assert_eq!(docs[0]["_source"], json!({"a":1,"b":2}));
    assert_eq!(docs[2], json!({"_index":"m1","_id":"nope","found":false}));

    let mixed = n
        .call(
            "GET",
            "/_mget",
            r#"{"docs":[
                {"_index":"m1","_id":"1","_source":["a"]},
                {"_index":"m2","_id":"9"},
                {"_index":"m1","_id":"2","_source":false},
                {"_index":"ghost","_id":"1"}
            ]}"#,
        )
        .await;
    assert_eq!(mixed.status, StatusCode::OK);
    let docs = mixed.json()["docs"].as_array().expect("docs").clone();
    assert_eq!(docs[0]["_source"], json!({"a":1}));
    assert_eq!(docs[1]["_source"], json!({"z":9}));
    assert!(docs[2].get("_source").is_none());
    assert_eq!(docs[3]["error"]["type"], "index_not_found_exception");
    // Healthy docs unaffected by failing siblings.
    assert_eq!(docs[0]["found"], true);

    // A doc without an index fails the whole request.
    let no_index = n
        .call(
            "GET",
            "/_mget",
            r#"{"docs":[{"_index":"m1","_id":"1"},{"_index":"ghost","_id":"1"},{"_id":"1"}]}"#,
        )
        .await;
    assert_eq!(no_index.status, StatusCode::BAD_REQUEST);
    let error = &no_index.json()["error"];
    assert_eq!(error["type"], "action_request_validation_exception");
    assert_eq!(
        error["reason"],
        "Validation Failed: 1: index is missing for doc 2;"
    );
    n.shutdown().await;
}

// ---------------------------------------------------------------------------------------------
// 4. refresh visibility
// ---------------------------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn refresh_false_vs_true_real_time_get_vs_search_visibility() {
    let n = node().await;
    let w = n
        .call(
            "PUT",
            "/vis/_doc/1?refresh=false",
            r#"{"msg":"hello visibility"}"#,
        )
        .await;
    assert_eq!(w.status, StatusCode::CREATED);
    assert!(w.json().get("forced_refresh").is_none());

    // Real-time GET sees the unrefreshed doc; _search / _count do not.
    assert_eq!(
        n.call("GET", "/vis/_doc/1", "").await.status,
        StatusCode::OK
    );
    assert_eq!(
        n.call("GET", "/vis/_source/1", "").await.status,
        StatusCode::OK
    );
    assert_eq!(
        n.call("GET", "/vis/_doc/1?realtime=false", "").await.status,
        StatusCode::NOT_FOUND
    );
    let before = n.call("GET", "/vis/_search", "").await.json();
    assert_eq!(before["hits"]["total"]["value"], 0);
    assert_eq!(n.call("GET", "/vis/_count", "").await.json()["count"], 0);

    // refresh=true makes it searchable and reports forced_refresh.
    let w2 = n
        .call(
            "PUT",
            "/vis/_doc/2?refresh=true",
            r#"{"msg":"second visibility"}"#,
        )
        .await;
    assert_eq!(w2.json()["forced_refresh"], true);
    let after = n.call("GET", "/vis/_search", "").await.json();
    assert_eq!(
        after["hits"]["total"]["value"], 2,
        "refresh also exposes the earlier buffered doc"
    );
    assert_eq!(n.call("GET", "/vis/_count", "").await.json()["count"], 2);

    // Deletes are real-time for GET but only hidden from search after refresh.
    n.call("DELETE", "/vis/_doc/1", "").await;
    assert_eq!(
        n.call("GET", "/vis/_doc/1", "").await.status,
        StatusCode::NOT_FOUND
    );
    assert_eq!(n.call("GET", "/vis/_count", "").await.json()["count"], 2);
    n.engine.refresh_index("vis").expect("refresh");
    assert_eq!(n.call("GET", "/vis/_count", "").await.json()["count"], 1);

    // GET ?refresh=true refreshes first.
    n.call("PUT", "/vis/_doc/3", r#"{"msg":"third"}"#).await;
    assert_eq!(
        n.call("GET", "/vis/_doc/3?refresh=true", "").await.status,
        StatusCode::OK
    );
    assert_eq!(n.call("GET", "/vis/_count", "").await.json()["count"], 2);
    n.shutdown().await;
}

// ---------------------------------------------------------------------------------------------
// 5. _search / _msearch / _count against real flushed `.qseg` segments
// ---------------------------------------------------------------------------------------------

async fn seed_catalog(n: &Node) {
    let docs = [
        (
            "1",
            r#"{"title":"quick brown fox","tag":"animal","price":10,"rating":4.5,"in_stock":true,"ts":"2024-01-01T00:00:00Z"}"#,
        ),
        (
            "2",
            r#"{"title":"lazy brown dog","tag":"animal","price":20,"rating":3.5,"in_stock":false,"ts":"2024-02-01T00:00:00Z"}"#,
        ),
        (
            "3",
            r#"{"title":"quick red car","tag":"vehicle","price":30,"rating":2.5,"in_stock":true,"ts":"2024-03-01T00:00:00Z"}"#,
        ),
        (
            "4",
            r#"{"title":"slow blue car","tag":"vehicle","price":40,"rating":1.5,"in_stock":true,"ts":"2024-04-01T00:00:00Z"}"#,
        ),
        (
            "5",
            r#"{"title":"quick blue bird","tag":"animal","price":50,"rating":4.0,"in_stock":false,"ts":"2024-05-01T00:00:00Z"}"#,
        ),
        (
            "6",
            r#"{"title":"nothing here","tag":"misc","price":60,"rating":0.5,"in_stock":true,"ts":"2024-06-01T00:00:00Z"}"#,
        ),
    ];
    let mut bulk = String::new();
    for (id, src) in docs {
        bulk.push_str(&format!(
            "{{\"index\":{{\"_index\":\"catalog\",\"_id\":\"{id}\"}}}}\n{src}\n"
        ));
    }
    let reply = n.call("POST", "/_bulk?refresh=true", &bulk).await;
    assert_eq!(
        reply.json()["errors"],
        false,
        "seed: {}",
        String::from_utf8_lossy(&reply.body)
    );
}

async fn search(n: &Node, path: &str, body: &str) -> Value {
    let reply = n.call("POST", path, body).await;
    assert_eq!(
        reply.status,
        StatusCode::OK,
        "{path} {body} -> {}",
        String::from_utf8_lossy(&reply.body)
    );
    reply.json()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn search_queries_sort_paging_source_and_explain_over_real_segments() {
    let n = node().await;
    seed_catalog(&n).await;

    // envelope shape
    let all = search(&n, "/catalog/_search", "").await;
    assert!(all["took"].is_u64());
    assert_eq!(all["timed_out"], false);
    assert_eq!(
        all["_shards"],
        json!({"total":1,"successful":1,"skipped":0,"failed":0})
    );
    assert_eq!(all["hits"]["total"], json!({"value":6,"relation":"eq"}));
    assert_eq!(all["hits"]["hits"].as_array().expect("hits").len(), 6);
    assert_eq!(all["hits"]["hits"][0]["_index"], "catalog");

    // match
    let m = search(
        &n,
        "/catalog/_search",
        r#"{"query":{"match":{"title":"quick"}}}"#,
    )
    .await;
    let mut got = ids(&m);
    got.sort();
    assert_eq!(got, ["1", "3", "5"]);
    assert!(m["hits"]["max_score"].is_f64());
    assert!(m["hits"]["hits"][0]["_score"].is_f64());

    // term (text token + keyword sub-field)
    let t = search(
        &n,
        "/catalog/_search",
        r#"{"query":{"term":{"tag":"vehicle"}}}"#,
    )
    .await;
    assert_eq!(t["hits"]["total"]["value"], 2);
    let tk = search(
        &n,
        "/catalog/_search",
        r#"{"query":{"term":{"tag.keyword":"vehicle"}}}"#,
    )
    .await;
    assert_eq!(tk["hits"]["total"]["value"], 2);

    // range
    let r = search(
        &n,
        "/catalog/_search",
        r#"{"query":{"range":{"price":{"gte":20,"lt":50}}},"sort":[{"price":"asc"}]}"#,
    )
    .await;
    assert_eq!(ids(&r), ["2", "3", "4"]);

    // bool
    let b = search(
        &n,
        "/catalog/_search",
        r#"{"query":{"bool":{"must":[{"match":{"title":"quick"}}],"must_not":[{"term":{"tag":"vehicle"}}]}},"sort":["price"]}"#,
    )
    .await;
    assert_eq!(ids(&b), ["1", "5"]);

    // from / size / sort
    let page = search(
        &n,
        "/catalog/_search",
        r#"{"query":{"match_all":{}},"from":2,"size":2,"sort":[{"price":{"order":"asc"}}]}"#,
    )
    .await;
    assert_eq!(ids(&page), ["3", "4"]);
    assert_eq!(page["hits"]["hits"][0]["sort"], json!([30]));
    assert_eq!(page["hits"]["hits"][0]["_score"], Value::Null);
    let desc = search(
        &n,
        "/catalog/_search",
        r#"{"sort":[{"price":"desc"}],"size":2}"#,
    )
    .await;
    assert_eq!(ids(&desc), ["6", "5"]);

    // search_after
    let after = search(
        &n,
        "/catalog/_search",
        r#"{"sort":[{"price":"asc"}],"search_after":[30],"size":10}"#,
    )
    .await;
    assert_eq!(ids(&after), ["4", "5", "6"]);

    // URL parameters take precedence.
    let url = n
        .call(
            "GET",
            "/catalog/_search?q=tag:vehicle&size=1&sort=price:desc",
            "",
        )
        .await;
    assert_eq!(url.status, StatusCode::OK);
    let u = url.json();
    assert_eq!(ids(&u), ["4"]);
    assert_eq!(u["hits"]["total"]["value"], 2);

    // _source includes / excludes
    let src = search(
        &n,
        "/catalog/_search",
        r#"{"query":{"ids":{"values":["1"]}},"_source":{"includes":["title","pri*"],"excludes":["price"]}}"#,
    )
    .await;
    assert_eq!(
        src["hits"]["hits"][0]["_source"],
        json!({"title":"quick brown fox"})
    );
    let no_src = search(&n, "/catalog/_search", r#"{"size":1,"_source":false}"#).await;
    assert!(no_src["hits"]["hits"][0].get("_source").is_none());
    let url_src = n
        .call("GET", "/catalog/_search?size=1&_source_includes=tag", "")
        .await
        .json();
    assert_eq!(
        url_src["hits"]["hits"][0]["_source"]
            .as_object()
            .expect("source")
            .len(),
        1
    );

    // track_total_hits
    let tth_true = search(
        &n,
        "/catalog/_search",
        r#"{"size":0,"track_total_hits":true}"#,
    )
    .await;
    assert_eq!(
        tth_true["hits"]["total"],
        json!({"value":6,"relation":"eq"})
    );
    assert_eq!(tth_true["hits"]["hits"], json!([]));
    let tth_false = search(
        &n,
        "/catalog/_search",
        r#"{"size":0,"track_total_hits":false}"#,
    )
    .await;
    assert!(tth_false["hits"].get("total").is_none());
    let tth_n = search(&n, "/catalog/_search", r#"{"size":0,"track_total_hits":3}"#).await;
    assert_eq!(tth_n["hits"]["total"]["value"], 3);
    assert_eq!(tth_n["hits"]["total"]["relation"], "gte");

    // explain
    let ex = search(
        &n,
        "/catalog/_search",
        r#"{"query":{"match":{"title":"fox"}},"explain":true}"#,
    )
    .await;
    let expl = &ex["hits"]["hits"][0]["_explanation"];
    assert!(expl["value"].is_f64(), "explanation: {expl}");
    assert!(expl["description"].is_string());
    assert!(expl["details"].is_array());

    // timeout + min_score + track_scores + docvalue_fields accepted
    let misc = search(
        &n,
        "/catalog/_search",
        r#"{"query":{"match":{"title":"quick"}},"timeout":"12h","min_score":0.0001,"track_scores":true,"sort":["price"],"docvalue_fields":["price"]}"#,
    )
    .await;
    assert_eq!(misc["hits"]["total"]["value"], 3);
    assert!(misc["hits"]["hits"][0]["_score"].is_f64());
    assert_eq!(misc["hits"]["hits"][0]["fields"]["price"], json!([10]));

    // multi-index / wildcard / _all and missing-index handling.
    n.call(
        "PUT",
        "/catalog2/_doc/x?refresh=true",
        r#"{"title":"quick extra","price":1}"#,
    )
    .await;
    let multi = search(
        &n,
        "/catalog,catalog2/_search",
        r#"{"query":{"match":{"title":"quick"}},"size":50}"#,
    )
    .await;
    assert_eq!(multi["hits"]["total"]["value"], 4);
    assert_eq!(multi["_shards"]["total"], 2);
    let indices: std::collections::BTreeSet<String> = multi["hits"]["hits"]
        .as_array()
        .expect("hits")
        .iter()
        .map(|h| h["_index"].as_str().expect("idx").to_owned())
        .collect();
    assert_eq!(
        indices,
        ["catalog".to_owned(), "catalog2".to_owned()].into()
    );
    assert_eq!(
        search(&n, "/cat*/_search", "").await["hits"]["total"]["value"],
        7
    );
    assert_eq!(
        search(&n, "/_search", "").await["hits"]["total"]["value"],
        7
    );
    let gone = n.call("GET", "/missing-idx/_search", "").await;
    assert_eq!(gone.status, StatusCode::NOT_FOUND);
    assert_eq!(gone.json()["error"]["type"], "index_not_found_exception");
    let ignored = n
        .call("GET", "/missing-idx/_search?ignore_unavailable=true", "")
        .await;
    assert_eq!(ignored.status, StatusCode::OK);
    assert_eq!(ignored.json()["hits"]["total"]["value"], 0);

    // invalid DSL → 400 envelope.
    let bad = n
        .call(
            "POST",
            "/catalog/_search",
            r#"{"query":{"bogus_query":{}}}"#,
        )
        .await;
    assert_eq!(bad.status, StatusCode::BAD_REQUEST);
    n.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn count_and_msearch_isolate_per_search_errors() {
    let n = node().await;
    seed_catalog(&n).await;

    let c = n
        .call(
            "POST",
            "/catalog/_count",
            r#"{"query":{"range":{"price":{"gt":25}}}}"#,
        )
        .await;
    assert_eq!(c.status, StatusCode::OK);
    assert_json_headers(&c);
    assert_eq!(
        c.json(),
        json!({"count":4,"_shards":{"total":1,"successful":1,"skipped":0,"failed":0}})
    );
    assert_eq!(
        n.call("GET", "/catalog/_count?q=tag:animal", "")
            .await
            .json()["count"],
        3
    );
    assert_eq!(n.call("GET", "/_count", "").await.json()["count"], 6);

    let payload = [
        r#"{"index":"catalog"}"#,
        r#"{"query":{"match":{"title":"quick"}},"size":1,"sort":["price"]}"#,
        r#"{"index":"ghost"}"#,
        r#"{"query":{"match_all":{}}}"#,
        r#"{}"#,
        r#"{"query":{"term":{"tag":"misc"}}}"#,
    ]
    .join("\n")
        + "\n";
    let reply = n.call("POST", "/catalog/_msearch", &payload).await;
    assert_eq!(reply.status, StatusCode::OK);
    assert_json_headers(&reply);
    let body = reply.json();
    assert!(body["took"].is_u64());
    let responses = body["responses"].as_array().expect("responses");
    assert_eq!(responses.len(), 3);
    assert_eq!(responses[0]["status"], 200);
    assert_eq!(ids(&responses[0]), ["1"]);
    assert_eq!(responses[0]["hits"]["total"]["value"], 3);
    assert_eq!(responses[1]["status"], 404);
    assert_eq!(responses[1]["error"]["type"], "index_not_found_exception");
    assert_eq!(responses[2]["status"], 200);
    assert_eq!(responses[2]["hits"]["total"]["value"], 1);

    // Unknown query DSL fails the _msearch request with HTTP 400 (OpenSearch 3.10.1 behavior).
    let bad = n
        .call(
            "POST",
            "/catalog/_msearch",
            "{\"index\":\"catalog\"}\n{\"query\":{\"nope\":{}}}\n",
        )
        .await;
    assert_eq!(bad.status, StatusCode::BAD_REQUEST);
    assert!(bad.json()["error"]["type"].is_string());

    // `/_msearch` without a path index uses per-header indices.
    let reply = n
        .call(
            "GET",
            "/_msearch",
            "{\"index\":\"catalog\"}\n{\"size\":0}\n",
        )
        .await;
    assert_eq!(reply.json()["responses"][0]["hits"]["total"]["value"], 6);
    n.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn filter_path_pretty_and_compression_apply_to_core_responses() {
    let n = node().await;
    seed_catalog(&n).await;

    // filter_path
    let fp = n
        .call(
            "GET",
            "/catalog/_search?filter_path=hits.total.value,hits.hits._id&size=2&sort=price",
            "",
        )
        .await;
    assert_eq!(fp.status, StatusCode::OK);
    assert_eq!(
        fp.json(),
        json!({"hits":{"total":{"value":6},"hits":[{"_id":"1"},{"_id":"2"}]}})
    );
    let fp_bulk = n
        .call(
            "POST",
            "/_bulk?filter_path=items.*.status,errors",
            "{\"index\":{\"_index\":\"fp\",\"_id\":\"1\"}}\n{\"a\":1}\n",
        )
        .await
        .json();
    assert_eq!(
        fp_bulk,
        json!({"errors":false,"items":[{"index":{"status":201}}]})
    );

    // pretty
    let pretty = n.call("GET", "/catalog/_count?pretty", "").await;
    let text = String::from_utf8(pretty.body.to_vec()).expect("utf8");
    assert!(text.contains('\n') && text.contains("  \"count\" : 6") || text.contains("\"count\""));
    assert!(
        text.lines().count() > 3,
        "pretty output spans lines: {text}"
    );

    // gzip / zstd response compression.
    let gz = n
        .send(
            "GET",
            "/catalog/_search?size=0",
            "",
            &[(ACCEPT_ENCODING.as_str(), "gzip")],
        )
        .await;
    assert_eq!(
        gz.headers
            .get(CONTENT_ENCODING)
            .and_then(|v| v.to_str().ok()),
        Some("gzip")
    );
    let mut dec = MultiGzDecoder::new(&gz.body[..]);
    let mut plain = Vec::new();
    dec.read_to_end(&mut plain).expect("gunzip");
    let v: Value = serde_json::from_slice(&plain).expect("json");
    assert_eq!(v["hits"]["total"]["value"], 6);

    let zs = n
        .send(
            "GET",
            "/catalog/_search?size=0",
            "",
            &[(ACCEPT_ENCODING.as_str(), "zstd")],
        )
        .await;
    assert_eq!(
        zs.headers
            .get(CONTENT_ENCODING)
            .and_then(|v| v.to_str().ok()),
        Some("zstd")
    );
    let plain = zstd::stream::decode_all(&zs.body[..]).expect("unzstd");
    let v: Value = serde_json::from_slice(&plain).expect("json");
    assert_eq!(v["hits"]["total"]["value"], 6);

    // X-Opaque-Id echoed, ?source= body, and request-body gzip are preserved by the server.
    let opaque = n
        .send("GET", "/catalog/_count", "", &[("x-opaque-id", "trace-42")])
        .await;
    assert_eq!(
        opaque
            .headers
            .get("x-opaque-id")
            .and_then(|v| v.to_str().ok()),
        Some("trace-42")
    );
    let via_source = n
        .call(
            "GET",
            "/catalog/_count?source=%7B%22query%22%3A%7B%22term%22%3A%7B%22tag%22%3A%22misc%22%7D%7D%7D&source_content_type=application%2Fjson",
            "",
        )
        .await;
    assert_eq!(via_source.json()["count"], 1);
    n.shutdown().await;
}

#[tokio::test]
async fn min_score_applies_to_aggregations_and_size_zero_totals() {
    let n = node().await;
    for (id, cat, title) in [
        ("1", "a", "rust rust rust"),
        ("2", "b", "rust search engine indexing"),
        ("3", "b", "other unrelated words"),
    ] {
        let r = n
            .call(
                "PUT",
                &format!("/ms/_doc/{id}?refresh=true"),
                &json!({ "cat": cat, "title": title }).to_string(),
            )
            .await;
        assert_eq!(r.status, StatusCode::CREATED);
    }

    // match_all (score 1.0) with min_score=2.0 yields zero total and empty buckets at size:0.
    let ma = search(
        &n,
        "/ms/_search",
        r#"{"size":0,"min_score":2.0,"query":{"match_all":{}},"aggs":{"cats":{"terms":{"field":"cat.keyword"}}}}"#,
    )
    .await;
    assert_eq!(ma["hits"]["total"]["value"], 0, "{ma}");
    assert_eq!(ma["aggregations"]["cats"]["buckets"], json!([]));

    // Discover the highest score so only doc "1" clears min_score.
    let all = search(
        &n,
        "/ms/_search",
        r#"{"size":10,"query":{"match":{"title":"rust"}}}"#,
    )
    .await;
    let hits = all["hits"]["hits"].as_array().unwrap();
    assert_eq!(hits.len(), 2);
    let top_score = hits[0]["_score"].as_f64().unwrap();
    let low_score = hits[1]["_score"].as_f64().unwrap();
    let threshold = f64::midpoint(top_score, low_score);

    for size in [0, 10] {
        let resp = search(
            &n,
            "/ms/_search",
            &json!({
                "size": size,
                "min_score": threshold,
                "query": { "match": { "title": "rust" } },
                "aggs": { "cats": { "terms": { "field": "cat.keyword" } } }
            })
            .to_string(),
        )
        .await;
        assert_eq!(resp["hits"]["total"]["value"], 1, "size={size}: {resp}");
        let buckets = resp["aggregations"]["cats"]["buckets"].as_array().unwrap();
        assert_eq!(buckets.len(), 1, "size={size}: {resp}");
        assert_eq!(buckets[0]["key"], "a");
        assert_eq!(buckets[0]["doc_count"], 1);
    }
    n.shutdown().await;
}
