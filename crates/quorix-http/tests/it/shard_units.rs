//! Multi-unit shard engine tests: bulk item order, auto-id routing, per-unit isolation,
//! dynamic mapping propagation across all units, and refresh/flush/forcemerge/stats loops.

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
use quorix_common::{BreakerLimits, CircuitBreakerRegistry, SecurityContext, ShardMath};
use quorix_http::{
    FullBytesBody, HttpServerConfig, QuorixHttpServer, ServerHandle, SingleNodeEngine,
    UnifiedHttpHandler,
};
use serde_json::Value;
use tokio::net::TcpStream;

struct Node {
    addr: SocketAddr,
    engine: Arc<SingleNodeEngine>,
    _handle: ServerHandle,
}

async fn read_body(body: Incoming) -> Bytes {
    let mut out = Vec::new();
    let mut body = pin!(body);
    while let Some(frame_res) = std::future::poll_fn(|cx| body.as_mut().poll_frame(cx)).await {
        let frame = frame_res.expect("body frame");
        if let Ok(chunk) = frame.into_data() {
            out.extend_from_slice(&chunk);
        }
    }
    Bytes::from(out)
}

async fn start_node() -> Node {
    let config = HttpServerConfig::default()
        .with_bind_addr(SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0))
        .with_header_read_timeout(Duration::from_secs(5));
    let info = config.handshake.clone();
    let limit = 64 * 1024 * 1024;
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
    let server = QuorixHttpServer::bind(config, breakers)
        .await
        .expect("bind");
    let addr = server.local_addr();
    let engine = quorix_http::new_engine().expect("engine");
    let handler = Arc::new(UnifiedHttpHandler::new(Arc::clone(&engine), info));
    let handle = server.start(handler);
    Node {
        addr,
        engine,
        _handle: handle,
    }
}

impl Node {
    async fn send(&self, method: &str, path: &str, body: &str) -> (StatusCode, Value) {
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
        let task = tokio::spawn(async move {
            let _ = conn.await;
        });
        let resp = sender.send_request(req).await.expect("response");
        let status = resp.status();
        let bytes = read_body(resp.into_body()).await;
        drop(sender);
        let _ = task.await;
        let json: Value = serde_json::from_slice(&bytes).unwrap_or_else(|err| {
            panic!("invalid json ({err}): {}", String::from_utf8_lossy(&bytes))
        });
        (status, json)
    }
}

fn id_for_unit(math: ShardMath, wanted: u32, prefix: &str) -> String {
    for i in 0..10_000 {
        let candidate = format!("{prefix}-{i}");
        if math.doc_shard(&candidate, None) == wanted {
            return candidate;
        }
    }
    panic!("no id found for unit {wanted}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn bulk_items_keep_request_order_and_propagate_mapping_across_three_units() {
    let node = start_node().await;
    node.engine.enable_multi_shard_for_test("orders");
    let (status, _) = node
        .send(
            "PUT",
            "/orders",
            r#"{"settings":{"number_of_shards":3,"number_of_replicas":0},"mappings":{"properties":{"name":{"type":"keyword"}}}}"#,
        )
        .await;
    assert_eq!(status, StatusCode::OK);

    let meta = node.engine.get_index_metadata("orders").expect("meta");
    let math = ShardMath {
        routing_num_shards: meta.settings.routing_num_shards,
        routing_factor: meta.settings.routing_factor,
        partition_size: 1,
    };
    let id_u0 = id_for_unit(math, 0, "u0");
    let id_u1 = id_for_unit(math, 1, "u1");
    let id_u2 = id_for_unit(math, 2, "u2");
    let r_u0 = id_for_unit(math, 0, "r0");
    let r_u2 = id_for_unit(math, 2, "r2");

    // Interleave units 2, 0, 1, auto-id, create conflict on unit 2, same _id with two routings,
    // a routed delete with the wrong routing, and an update adding a dynamic field.
    let bulk = format!(
        concat!(
            "{{\"index\":{{\"_id\":\"{u2}\"}}}}\n{{\"name\":\"first\"}}\n",
            "{{\"index\":{{\"_id\":\"{u0}\"}}}}\n{{\"name\":\"second\"}}\n",
            "{{\"index\":{{\"_id\":\"{u1}\"}}}}\n{{\"name\":\"third\"}}\n",
            "{{\"index\":{{}}}}\n{{\"name\":\"auto\"}}\n",
            "{{\"create\":{{\"_id\":\"{u2}\"}}}}\n{{\"name\":\"dup\"}}\n",
            "{{\"index\":{{\"_id\":\"shared\",\"routing\":\"{r0}\"}}}}\n{{\"name\":\"in-zero\"}}\n",
            "{{\"index\":{{\"_id\":\"shared\",\"routing\":\"{r2}\"}}}}\n{{\"name\":\"in-two\"}}\n",
            "{{\"delete\":{{\"_id\":\"{u0}\",\"routing\":\"{r2}\"}}}}\n",
            "{{\"update\":{{\"_id\":\"{u1}\"}}}}\n{{\"doc\":{{\"extra_tag\":\"synced\"}}}}\n",
        ),
        u0 = id_u0,
        u1 = id_u1,
        u2 = id_u2,
        r0 = r_u0,
        r2 = r_u2,
    );

    let (status, resp) = node.send("POST", "/orders/_bulk?refresh=true", &bulk).await;
    assert_eq!(status, StatusCode::OK);
    let items = resp["items"].as_array().expect("items array");
    assert_eq!(items.len(), 9);

    assert_eq!(items[0]["index"]["_id"], id_u2);
    assert_eq!(items[0]["index"]["status"], 201);
    assert_eq!(items[1]["index"]["_id"], id_u0);
    assert_eq!(items[1]["index"]["status"], 201);
    assert_eq!(items[2]["index"]["_id"], id_u1);
    assert_eq!(items[2]["index"]["status"], 201);
    let auto_id = items[3]["index"]["_id"].as_str().expect("auto id");
    assert!(!auto_id.is_empty());
    assert_eq!(items[3]["index"]["status"], 201);
    assert_eq!(items[4]["create"]["_id"], id_u2);
    assert_eq!(items[4]["create"]["status"], 409);
    assert_eq!(items[5]["index"]["_id"], "shared");
    assert_eq!(items[5]["index"]["status"], 201);
    assert_eq!(items[6]["index"]["_id"], "shared");
    assert_eq!(items[6]["index"]["status"], 201);
    assert_eq!(items[7]["delete"]["_id"], id_u0);
    assert_eq!(items[7]["delete"]["result"], "not_found");
    assert_eq!(items[8]["update"]["_id"], id_u1);
    assert_eq!(items[8]["update"]["status"], 200);

    // Same _id under two routings mapping to different units coexist independently.
    let (s0, g0) = node
        .send("GET", &format!("/orders/_doc/shared?routing={r_u0}"), "")
        .await;
    let (s2, g2) = node
        .send("GET", &format!("/orders/_doc/shared?routing={r_u2}"), "")
        .await;
    assert_eq!(s0, StatusCode::OK);
    assert_eq!(s2, StatusCode::OK);
    assert_eq!(g0["_source"]["name"], "in-zero");
    assert_eq!(g2["_source"]["name"], "in-two");

    // Auto id is readable without routing (it was routed using the generated id itself).
    let sec = SecurityContext::unrestricted();
    let got_auto = node
        .engine
        .get_doc_with_routing("orders", auto_id, None, true, false, &sec)
        .expect("get auto")
        .expect("auto doc exists");
    assert_eq!(got_auto.id, auto_id);

    // Dynamic mapping discovered during update on unit 1 reached all three units.
    let unit_fields = node
        .engine
        .unit_mapping_fields_for_test("orders")
        .expect("unit fields");
    assert_eq!(unit_fields.len(), 3);
    for fields in unit_fields {
        assert!(
            fields.iter().any(|f| f == "extra_tag"),
            "missing extra_tag in unit fields: {fields:?}"
        );
    }

    // All three units hold independent sequence number spaces and report combined stats.
    let seqs = node
        .engine
        .unit_max_seq_nos_for_test("orders")
        .expect("unit seqs");
    assert_eq!(seqs.len(), 3);
    assert!(
        seqs.iter().all(|&s| s >= 0),
        "expected writes on all 3 units: {seqs:?}"
    );
    let stats = node.engine.index_stats("orders").expect("stats");
    assert_eq!(stats.docs_count, 6);

    let (fm_status, fm) = node
        .send("POST", "/orders/_forcemerge?max_num_segments=1", "")
        .await;
    assert_eq!(fm_status, StatusCode::OK);
    assert_eq!(fm["_shards"]["total"], 3);
    assert_eq!(fm["_shards"]["successful"], 3);
}
