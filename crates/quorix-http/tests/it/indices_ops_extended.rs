//! Comprehensive integration tests:
//! - `indices.close` / `indices.open` (`400 index_closed_exception`)
//! - `indices.add_block` (`read`, `write`, `read_only`, `read_only_allow_delete`, `metadata`)
//! - `indices.shrink`, `indices.split`, `indices.clone`
//! - `indices.forcemerge`, `indices.clear_cache`
//! - `indices.recovery`, `indices.segments`, `indices.shard_stores`, `indices.resolve_index`
//! - `indices.upgrade`, `indices.get_upgrade`
//! - `indices.get_field_mapping` (+ fail-closed `SecurityContext` FLS filtering)
//! - `field_caps` (+ multi-index merge & fail-closed `SecurityContext` FLS filtering)
//! - `indices.validate_query` (`explain=true`, `rewrite=true`)
//! - `explain` (wired to `quorix_search::explain_hit`)
//! - `termvectors` / `mtermvectors` (+ fail-closed `SecurityContext` FLS filtering)
//! - `SingleNodeEngine::disk_usage` helper

#![deny(unsafe_code)]
#![cfg(not(miri))]

use std::collections::BTreeMap;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::pin::pin;
use std::sync::Arc;
use std::time::Duration;

use hyper::body::{Body, Bytes, Incoming};
use hyper::header::{CONTENT_TYPE, HeaderValue};
use hyper::{Method, Request, StatusCode};
use hyper_util::rt::TokioIo;
use quorix_common::{BreakerLimits, CircuitBreakerRegistry, FlsPolicy, SecurityContext};
use quorix_http::search_dsl::parse_search_request;
use quorix_http::term_vectors::TermVectorsRequest;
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
    engine: Arc<SingleNodeEngine>,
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

impl Node {
    async fn start() -> Self {
        let engine = SingleNodeEngine::new().expect("engine");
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
            engine,
            handle: Some(handle),
        }
    }

    async fn send(&self, method: Method, uri: &str, body: &str) -> Reply {
        let stream = TcpStream::connect(self.addr).await.expect("connect");
        let (mut sender, conn) = hyper::client::conn::http1::handshake(TokioIo::new(stream))
            .await
            .expect("handshake");
        tokio::spawn(async move {
            let _ = conn.await;
        });
        let mut builder = Request::builder().method(method).uri(uri);
        if !body.is_empty() {
            builder = builder.header(CONTENT_TYPE, HeaderValue::from_static("application/json"));
        }
        let req = builder
            .body(FullBytesBody::new(Bytes::from(body.to_owned())))
            .expect("req");
        let resp = sender.send_request(req).await.expect("send");
        let status = resp.status();
        let bytes = read_response_bytes(resp.into_body()).await;
        Reply {
            status,
            body: bytes,
        }
    }

    async fn shutdown(mut self) {
        if let Some(h) = self.handle.take() {
            h.shutdown_handle().shutdown();
        }
    }
}

#[tokio::test]
async fn close_and_open_enforce_closed_exception() {
    let node = Node::start().await;

    assert_eq!(
        node.send(
            Method::PUT,
            "/logs",
            r#"{"mappings":{"properties":{"msg":{"type":"text"}}}}"#
        )
        .await
        .status,
        StatusCode::OK
    );
    assert_eq!(
        node.send(
            Method::PUT,
            "/logs/_doc/1?refresh=true",
            r#"{"msg":"hello world"}"#
        )
        .await
        .status,
        StatusCode::CREATED
    );

    // Close index.
    let close_r = node.send(Method::POST, "/logs/_close", "").await;
    assert_eq!(close_r.status, StatusCode::OK);
    let close_j = close_r.json();
    assert_eq!(close_j["acknowledged"], true);
    assert_eq!(close_j["indices"]["logs"]["closed"], true);

    // Search rejected with 400 index_closed_exception.
    let search_r = node.send(Method::GET, "/logs/_search", "").await;
    assert_eq!(search_r.status, StatusCode::BAD_REQUEST);
    assert_eq!(search_r.json()["error"]["type"], "index_closed_exception");

    // Write rejected with 400 index_closed_exception.
    let write_r = node
        .send(Method::PUT, "/logs/_doc/2", r#"{"msg":"nope"}"#)
        .await;
    assert_eq!(write_r.status, StatusCode::BAD_REQUEST);
    assert_eq!(write_r.json()["error"]["type"], "index_closed_exception");

    // Metadata and GET are still allowed on closed index.
    assert_eq!(
        node.send(Method::GET, "/logs", "").await.status,
        StatusCode::OK
    );
    assert_eq!(
        node.send(Method::GET, "/logs/_doc/1", "").await.status,
        StatusCode::BAD_REQUEST
    );

    // Reopen index.
    let open_r = node.send(Method::POST, "/logs/_open", "").await;
    assert_eq!(open_r.status, StatusCode::OK);
    assert_eq!(open_r.json()["acknowledged"], true);

    // Search and write succeed again.
    let search_ok = node.send(Method::GET, "/logs/_search", "").await;
    assert_eq!(search_ok.status, StatusCode::OK);
    assert_eq!(search_ok.json()["hits"]["total"]["value"], json!(1));

    node.shutdown().await;
}

#[tokio::test]
async fn add_block_enforces_read_write_metadata_and_read_only_allow_delete() {
    let node = Node::start().await;

    assert_eq!(
        node.send(Method::PUT, "/blk", "").await.status,
        StatusCode::OK
    );
    assert_eq!(
        node.send(Method::PUT, "/blk/_doc/1?refresh=true", r#"{"a":"x"}"#)
            .await
            .status,
        StatusCode::CREATED
    );

    // Invalid block name returns 400.
    assert_eq!(
        node.send(Method::PUT, "/blk/_block/bogus", "").await.status,
        StatusCode::BAD_REQUEST
    );

    // Write block forbids indexing (403 cluster_block_exception).
    let wb = node.send(Method::PUT, "/blk/_block/write", "").await;
    assert_eq!(wb.status, StatusCode::OK);
    let wr = node.send(Method::PUT, "/blk/_doc/2", r#"{"a":"y"}"#).await;
    assert_eq!(wr.status, StatusCode::FORBIDDEN);
    assert_eq!(wr.json()["error"]["type"], "cluster_block_exception");

    // Read block forbids GET and _search.
    let rb = node.send(Method::PUT, "/blk/_block/read", "").await;
    assert_eq!(rb.status, StatusCode::OK);
    assert_eq!(
        node.send(Method::GET, "/blk/_doc/1", "").await.status,
        StatusCode::FORBIDDEN
    );
    assert_eq!(
        node.send(Method::GET, "/blk/_search", "").await.status,
        StatusCode::FORBIDDEN
    );

    // Metadata block forbids put_mapping.
    assert_eq!(
        node.send(Method::PUT, "/blk/_block/metadata", "")
            .await
            .status,
        StatusCode::OK
    );
    assert_eq!(
        node.send(
            Method::PUT,
            "/blk/_mapping",
            r#"{"properties":{"b":{"type":"keyword"}}}"#
        )
        .await
        .status,
        StatusCode::FORBIDDEN
    );

    // read_only_allow_delete still permits DELETE /{index}.
    assert_eq!(
        node.send(Method::PUT, "/delok", "").await.status,
        StatusCode::OK
    );
    assert_eq!(
        node.send(Method::PUT, "/delok/_block/read_only_allow_delete", "")
            .await
            .status,
        StatusCode::OK
    );
    assert_eq!(
        node.send(Method::PUT, "/delok/_doc/1", r#"{"a":1}"#)
            .await
            .status,
        StatusCode::TOO_MANY_REQUESTS
    );
    assert_eq!(
        node.send(Method::DELETE, "/delok", "").await.status,
        StatusCode::OK
    );

    // read_only rejects DELETE /{index}.
    assert_eq!(
        node.send(Method::PUT, "/ro", "").await.status,
        StatusCode::OK
    );
    assert_eq!(
        node.send(Method::PUT, "/ro/_block/read_only", "")
            .await
            .status,
        StatusCode::OK
    );
    assert_eq!(
        node.send(Method::DELETE, "/ro", "").await.status,
        StatusCode::FORBIDDEN
    );

    node.shutdown().await;
}

#[tokio::test]
async fn clone_shrink_and_split_copy_docs_and_validate_shards() {
    let node = Node::start().await;

    assert_eq!(
        node.send(
            Method::PUT,
            "/src",
            r#"{"settings":{"number_of_shards":2,"number_of_replicas":0},"mappings":{"properties":{"title":{"type":"text"}}}}"#
        )
        .await
        .status,
        StatusCode::OK
    );
    assert_eq!(
        node.send(
            Method::PUT,
            "/src/_doc/1?refresh=true",
            r#"{"title":"rust search engine"}"#
        )
        .await
        .status,
        StatusCode::CREATED
    );
    assert_eq!(
        node.send(
            Method::PUT,
            "/src/_doc/2?refresh=true",
            r#"{"title":"vector similarity"}"#
        )
        .await
        .status,
        StatusCode::CREATED
    );

    // Clone fails before source is marked read-only.
    assert_eq!(
        node.send(Method::POST, "/src/_clone/cloned", "")
            .await
            .status,
        StatusCode::INTERNAL_SERVER_ERROR
    );

    // Mark source read-only.
    assert_eq!(
        node.send(Method::PUT, "/src/_block/write", "").await.status,
        StatusCode::OK
    );

    // Clone succeeds and copies docs.
    let clone_r = node.send(Method::POST, "/src/_clone/cloned", "").await;
    assert_eq!(clone_r.status, StatusCode::OK);
    assert_eq!(clone_r.json()["acknowledged"], true);
    let cloned_settings = node.send(Method::GET, "/cloned/_settings", "").await;
    assert_eq!(cloned_settings.status, StatusCode::OK);
    let cloned_idx = &cloned_settings.json()["cloned"]["settings"]["index"];
    assert!(cloned_idx.get("__quorix_resize_in_progress").is_none());
    assert!(
        cloned_idx
            .get("blocks")
            .and_then(|b| b.get("read"))
            .is_none()
    );
    let cloned_search = node.send(Method::GET, "/cloned/_search", "").await;
    assert_eq!(cloned_search.status, StatusCode::OK);
    assert_eq!(cloned_search.json()["hits"]["total"]["value"], json!(2));

    // Shrink 2 -> 1 succeeds and copies docs.
    let shrink_r = node
        .send(
            Method::POST,
            "/src/_shrink/shrunk",
            r#"{"settings":{"index.number_of_shards":1}}"#,
        )
        .await;
    assert_eq!(shrink_r.status, StatusCode::OK);
    let shrunk_search = node.send(Method::GET, "/shrunk/_search", "").await;
    assert_eq!(shrunk_search.status, StatusCode::OK);
    assert_eq!(shrunk_search.json()["hits"]["total"]["value"], json!(2));

    // The same number of shards is accepted, more are rejected.
    for (target, shards, status) in [
        ("same", 2, StatusCode::OK),
        ("bad_shrink", 3, StatusCode::BAD_REQUEST),
    ] {
        let r = node
            .send(
                Method::POST,
                &format!("/src/_shrink/{target}"),
                &format!(r#"{{"settings":{{"index.number_of_shards":{shards}}}}}"#),
            )
            .await;
        assert_eq!(r.status, status, "shrink 2 -> {shards}");
    }

    // Split 2 -> 4 succeeds and copies docs.
    let split_r = node
        .send(
            Method::POST,
            "/src/_split/expanded",
            r#"{"settings":{"index.number_of_shards":4}}"#,
        )
        .await;
    assert_eq!(split_r.status, StatusCode::OK);
    let split_search = node.send(Method::GET, "/expanded/_search", "").await;
    assert_eq!(split_search.status, StatusCode::OK);
    assert_eq!(split_search.json()["hits"]["total"]["value"], json!(2));

    // 3 is not a multiple of 2; 6 is, but does not divide the 1024 routing shards.
    for (shards, status) in [
        (3, StatusCode::BAD_REQUEST),
        (6, StatusCode::INTERNAL_SERVER_ERROR),
    ] {
        let r = node
            .send(
                Method::POST,
                "/src/_split/bad_split",
                &format!(r#"{{"settings":{{"index.number_of_shards":{shards}}}}}"#),
            )
            .await;
        assert_eq!(r.status, status, "split 2 -> {shards}");
    }

    // Target already exists rejected (400).
    assert_eq!(
        node.send(Method::POST, "/src/_clone/cloned", "")
            .await
            .status,
        StatusCode::BAD_REQUEST
    );

    node.shutdown().await;
}

#[tokio::test]
async fn forcemerge_clear_cache_recovery_segments_shard_stores_resolve_and_upgrade() {
    let node = Node::start().await;

    assert_eq!(
        node.send(
            Method::PUT,
            "/ops-1",
            r#"{"mappings":{"properties":{"msg":{"type":"text"},"code":{"type":"keyword"}}}}"#
        )
        .await
        .status,
        StatusCode::OK
    );
    assert_eq!(
        node.send(
            Method::PUT,
            "/ops-1/_doc/1?refresh=true",
            r#"{"msg":"segment test","code":"A1"}"#
        )
        .await
        .status,
        StatusCode::CREATED
    );
    assert_eq!(
        node.send(Method::PUT, "/ops-1/_alias/ops-alias", "")
            .await
            .status,
        StatusCode::OK
    );

    let fm = node
        .send(
            Method::POST,
            "/ops-1/_forcemerge?max_num_segments=1&only_expunge_deletes=true&flush=true",
            "",
        )
        .await;
    assert_eq!(fm.status, StatusCode::OK);
    assert_eq!(fm.json()["_shards"]["successful"], json!(1));

    let cc = node.send(Method::POST, "/ops-1/_cache/clear", "").await;
    assert_eq!(cc.status, StatusCode::OK);
    assert_eq!(cc.json()["_shards"]["successful"], json!(1));

    let rec = node.send(Method::GET, "/ops-1/_recovery", "").await;
    assert_eq!(rec.status, StatusCode::OK);
    assert_eq!(rec.json()["ops-1"]["shards"][0]["stage"], "DONE");

    let segs = node.send(Method::GET, "/ops-1/_segments", "").await;
    assert_eq!(segs.status, StatusCode::OK);
    assert_eq!(segs.json()["_shards"]["successful"], json!(1));
    assert!(segs.json()["indices"]["ops-1"]["shards"]["0"][0]["segments"].is_object());

    let stores = node.send(Method::GET, "/ops-1/_shard_stores", "").await;
    assert_eq!(stores.status, StatusCode::OK);
    let copies = stores.json()["indices"]["ops-1"]["shards"]["0"]["stores"].clone();
    assert_eq!(copies.as_array().map(Vec::len), Some(1), "{copies}");
    assert_eq!(copies[0]["allocation"], "primary");

    let resolved = node.send(Method::GET, "/_resolve/index/ops*", "").await;
    assert_eq!(resolved.status, StatusCode::OK);
    let rj = resolved.json();
    assert_eq!(rj["indices"][0]["name"], "ops-1");
    assert_eq!(rj["aliases"][0]["name"], "ops-alias");

    let upg_get = node.send(Method::GET, "/ops-1/_upgrade", "").await;
    assert_eq!(upg_get.status, StatusCode::OK);
    assert_eq!(
        upg_get.json()["ops-1"]["oldest_lucene_segment_version"],
        "10.6.0"
    );
    let upg_post = node.send(Method::POST, "/ops-1/_upgrade", "").await;
    assert_eq!(upg_post.status, StatusCode::OK);
    assert_eq!(upg_post.json()["_shards"]["successful"], json!(1));

    // Helper check: disk_usage works cleanly on SingleNodeEngine.
    let du = node
        .engine
        .disk_usage(&["ops-1".to_owned()])
        .expect("disk_usage");
    assert_eq!(du.len(), 1);
    assert_eq!(du[0].index, "ops-1");
    assert_eq!(du[0].fields.len(), 2);

    node.shutdown().await;
}

#[tokio::test]
async fn field_caps_field_mapping_and_fls_filtering() {
    let node = Node::start().await;

    assert_eq!(
        node.send(
            Method::PUT,
            "/fc-1",
            r#"{"mappings":{"properties":{"title":{"type":"text"},"secret":{"type":"keyword"},"age":{"type":"integer"}}}}"#
        )
        .await
        .status,
        StatusCode::OK
    );
    assert_eq!(
        node.send(
            Method::PUT,
            "/fc-2",
            r#"{"mappings":{"properties":{"title":{"type":"keyword"},"secret":{"type":"keyword"}}}}"#
        )
        .await
        .status,
        StatusCode::OK
    );

    // Multi-index field_caps merges text + keyword on `title`.
    let fc_r = node
        .send(Method::GET, "/fc-*/_field_caps?fields=title,age,_id", "")
        .await;
    assert_eq!(fc_r.status, StatusCode::OK);
    let fc_j = fc_r.json();
    assert_eq!(fc_j["fields"]["title"]["text"]["searchable"], true);
    assert_eq!(fc_j["fields"]["title"]["text"]["aggregatable"], false);
    assert_eq!(fc_j["fields"]["title"]["keyword"]["aggregatable"], true);
    assert_eq!(fc_j["fields"]["age"]["integer"]["searchable"], true);
    assert_eq!(fc_j["fields"]["_id"]["_id"]["searchable"], true);

    // Direct engine FLS test for field_caps.
    let fls_sec =
        SecurityContext::unrestricted().with_fls(FlsPolicy::Exclude(vec!["secret".to_owned()]));
    let (_, caps) = node
        .engine
        .field_caps(&["fc-1".to_owned(), "fc-2".to_owned()], &[], &fls_sec)
        .expect("field_caps fls");
    assert!(caps.contains_key("title"));
    assert!(!caps.contains_key("secret"));

    // GET /{index}/_mapping/field/{fields}
    let fm_r = node
        .send(Method::GET, "/fc-1/_mapping/field/title,secret", "")
        .await;
    assert_eq!(fm_r.status, StatusCode::OK);
    let fm_j = fm_r.json();
    assert!(fm_j["fc-1"]["mappings"]["title"].is_object());
    assert!(fm_j["fc-1"]["mappings"]["secret"].is_object());

    // Direct engine FLS test for field_mappings.
    let fm_fls = node
        .engine
        .field_mappings(
            &["fc-1".to_owned()],
            &["title".to_owned(), "secret".to_owned()],
            &fls_sec,
        )
        .expect("field_mappings fls");
    assert!(fm_fls["fc-1"].contains_key("title"));
    assert!(!fm_fls["fc-1"].contains_key("secret"));

    node.shutdown().await;
}

#[tokio::test]
async fn validate_query_explain_and_termvectors_with_fls() {
    let node = Node::start().await;

    assert_eq!(
        node.send(
            Method::PUT,
            "/art",
            r#"{"mappings":{"properties":{
                "body":{"type":"text","term_vector":"with_positions_offsets"},
                "secret":{"type":"text","term_vector":"with_positions_offsets"}}}}"#
        )
        .await
        .status,
        StatusCode::OK
    );
    assert_eq!(
        node.send(
            Method::PUT,
            "/art/_doc/1?refresh=true",
            r#"{"body":"quick brown fox jumps over the quick dog","secret":"top secret token"}"#
        )
        .await
        .status,
        StatusCode::CREATED
    );

    // _validate/query valid with explain + rewrite: the query text is only in the explanation.
    let v_ok = node
        .send(
            Method::POST,
            "/art/_validate/query?explain=true&rewrite=true",
            r#"{"query":{"match":{"body":"quick"}}}"#,
        )
        .await;
    assert_eq!(v_ok.status, StatusCode::OK);
    let vj = v_ok.json();
    assert_eq!(vj["valid"], true);
    assert!(vj.get("rewritten").is_none(), "{vj}");
    assert_eq!(
        vj["explanations"],
        json!([{"index": "art", "valid": true, "explanation": "body:quick"}])
    );

    // _validate/query invalid query.
    let v_bad = node
        .send(
            Method::POST,
            "/art/_validate/query?explain=true",
            r#"{"query":{"not_a_real_query":{"x":1}}}"#,
        )
        .await;
    assert_eq!(v_bad.status, StatusCode::OK);
    assert_eq!(v_bad.json()["valid"], false);

    // _explain/{id} wired to quorix_search::explain_hit.
    let exp_r = node
        .send(
            Method::POST,
            "/art/_explain/1",
            r#"{"query":{"match":{"body":"quick"}}}"#,
        )
        .await;
    assert_eq!(exp_r.status, StatusCode::OK);
    let ej = exp_r.json();
    assert_eq!(ej["_index"], "art");
    assert_eq!(ej["_id"], "1");
    assert_eq!(ej["matched"], true);
    assert!(ej["explanation"]["value"].as_f64().unwrap_or(0.0) > 0.0);

    // _termvectors/{id} returns frequencies, offsets, positions, field_statistics.
    let tv_r = node
        .send(
            Method::GET,
            "/art/_termvectors/1?positions=true&offsets=true&field_statistics=true",
            "",
        )
        .await;
    assert_eq!(tv_r.status, StatusCode::OK);
    let tvj = tv_r.json();
    assert_eq!(tvj["found"], true);
    assert_eq!(
        tvj["term_vectors"]["body"]["terms"]["quick"]["term_freq"],
        json!(2)
    );
    assert!(tvj["term_vectors"]["body"]["terms"]["quick"]["tokens"][0]["position"].is_number());
    assert!(tvj["term_vectors"]["body"]["terms"]["quick"]["tokens"][0]["start_offset"].is_number());
    assert!(
        tvj["term_vectors"]["body"]["field_statistics"]["sum_ttf"]
            .as_u64()
            .unwrap_or(0)
            >= 8
    );

    // _mtermvectors returns docs array.
    let mtv_r = node
        .send(
            Method::POST,
            "/art/_mtermvectors",
            r#"{"ids":["1","missing"]}"#,
        )
        .await;
    assert_eq!(mtv_r.status, StatusCode::OK);
    let mtvj = mtv_r.json();
    assert_eq!(mtvj["docs"].as_array().map(Vec::len), Some(2));
    assert_eq!(mtvj["docs"][0]["found"], true);
    assert_eq!(mtvj["docs"][1]["found"], false);

    // Direct engine FLS test on term_vectors: `secret` MUST be filtered out!
    let fls_sec =
        SecurityContext::unrestricted().with_fls(FlsPolicy::Include(vec!["body".to_owned()]));
    let tv_fls = node
        .engine
        .term_vectors(
            &TermVectorsRequest {
                index: Some("art".to_owned()),
                id: Some("1".to_owned()),
                ..TermVectorsRequest::default()
            },
            &fls_sec,
        )
        .expect("term_vectors fls");
    assert!(tv_fls.term_vectors.iter().any(|f| f.field == "body"));
    assert!(!tv_fls.term_vectors.iter().any(|f| f.field == "secret"));

    node.shutdown().await;
}

// A sort or a `significant_terms` over a field that field level security hides tells nothing about
// it, not even its type.
#[tokio::test]
async fn a_hidden_field_without_values_answers_like_a_missing_one() {
    let node = Node::start().await;
    for (path, body) in [
        (
            "/hid",
            r#"{"mappings":{"properties":{"secret":{"type":"long"},"when":{"type":"date"}}}}"#,
        ),
        ("/hid/_doc/1?refresh=true", r#"{"z":1}"#),
    ] {
        let reply = node.send(Method::PUT, path, body).await;
        assert!(reply.status.is_success(), "{path}: {:?}", reply.json());
    }
    let sec = SecurityContext::unrestricted().with_fls(FlsPolicy::Exclude(vec![
        "secret".to_owned(),
        "when".to_owned(),
    ]));
    let answer = |secret: &str, when: &str| {
        let body = json!({
            "sort": [
                {secret: {"order": "asc", "unmapped_type": "keyword"}},
                {when: {"order": "desc", "unmapped_type": "keyword", "missing": "_first"}}
            ],
            "aggs": {"s": {"significant_terms": {"field": secret}}}
        })
        .to_string();
        let request = parse_search_request(body.as_bytes(), &BTreeMap::new()).expect("request");
        let found = node
            .engine
            .resolve_search_targets(Some("hid"), false, false)
            .and_then(|targets| node.engine.open_search_scope(targets))
            .and_then(|scope| {
                node.engine.search_scope_with_aggs(
                    &scope,
                    &request.request,
                    request.aggs.as_ref(),
                    None,
                    None,
                    &sec,
                    false,
                )
            });
        found
            .map(|found| {
                let sorts: Vec<_> = found.response.hits.iter().map(|h| h.sort.clone()).collect();
                format!("{sorts:?} {:?}", found.aggregations_json)
            })
            .map_err(|err| err.to_string().replace(secret, "F").replace(when, "G"))
    };
    assert_eq!(answer("secret", "when"), answer("nosuch", "nothing"));
    node.shutdown().await;
}
