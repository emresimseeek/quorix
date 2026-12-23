//! End-to-end HTTP integration tests:
//! - all 11 `_plugins/_replication` (CCR) routes
//! - all 5 `_wlm/query_group` routes + `_wlm/stats` + `429 circuit_breaking_exception`
//! - CCS `_remote/info` and `GET /remote_a:logs-*/_search`
//! - remaining `_cluster` (`state`, `pending_tasks`, `voting_config_exclusions`,
//!   `decommission/awareness`, weighted routing) and `_nodes` (`hot_threads`, `usage`,
//!   `reload_secure_settings`) endpoints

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
use quorix_cluster::RemoteClusterConfig;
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
    engine: Arc<SingleNodeEngine>,
    handle: Option<ServerHandle>,
}

struct Reply {
    status: StatusCode,
    content_type: Option<String>,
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

    fn text(&self) -> String {
        String::from_utf8_lossy(&self.body).into_owned()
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
        let content_type = resp
            .headers()
            .get(CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .map(str::to_owned);
        let body = read_response_bytes(resp.into_body()).await;
        Reply {
            status,
            content_type,
            body,
        }
    }

    async fn get(&self, uri: &str) -> Reply {
        self.send(Method::GET, uri, "").await
    }

    async fn post(&self, uri: &str, body: &str) -> Reply {
        self.send(Method::POST, uri, body).await
    }

    async fn put(&self, uri: &str, body: &str) -> Reply {
        self.send(Method::PUT, uri, body).await
    }

    async fn delete(&self, uri: &str, body: &str) -> Reply {
        self.send(Method::DELETE, uri, body).await
    }

    async fn shutdown(mut self) {
        if let Some(h) = self.handle.take() {
            h.shutdown_handle().shutdown();
        }
    }
}

#[tokio::test]
async fn ccr_all_11_http_routes() {
    let node = Node::start().await;

    // 1. Create/update autofollow pattern.
    let resp = node
        .post(
            "/_plugins/_replication/_autofollow",
            r#"{"leader_alias":"leader_a","pattern":"logs-*"}"#,
        )
        .await;
    assert_eq!(resp.status, StatusCode::OK);
    assert_eq!(resp.json()["acknowledged"], true);

    // 2. Autofollow stats.
    let resp = node.get("/_plugins/_replication/autofollow_stats").await;
    assert_eq!(resp.status, StatusCode::OK);
    let stats = resp.json();
    assert_eq!(
        stats["autofollow_stats"].as_array().expect("array").len(),
        1
    );
    assert_eq!(stats["autofollow_stats"][0]["leader_alias"], "leader_a");
    assert_eq!(
        stats["autofollow_stats"][0]["num_success_start_replication"],
        0
    );

    // 3. Start follower.
    let resp = node
        .put(
            "/_plugins/_replication/logs-1/_start",
            r#"{"leader_alias":"leader_a","leader_index":"logs-1"}"#,
        )
        .await;
    assert_eq!(resp.status, StatusCode::OK);
    assert_eq!(resp.json()["status"], "SYNCING");

    let resp = node.get("/_plugins/_replication/autofollow_stats").await;
    assert_eq!(
        resp.json()["autofollow_stats"][0]["num_success_start_replication"],
        1
    );

    // 4. Status.
    let resp = node.get("/_plugins/_replication/logs-1/_status").await;
    assert_eq!(resp.status, StatusCode::OK);
    let status = resp.json();
    assert_eq!(status["status"], "SYNCING");
    assert_eq!(status["follower_index"], "logs-1");
    assert_eq!(status["leader_alias"], "leader_a");
    assert_eq!(status["leader_index"], "logs-1");

    // 5. Pause.
    let resp = node.post("/_plugins/_replication/logs-1/_pause", "").await;
    assert_eq!(resp.status, StatusCode::OK);
    assert_eq!(resp.json()["status"], "PAUSED");
    let status = node
        .get("/_plugins/_replication/logs-1/_status")
        .await
        .json();
    assert_eq!(status["status"], "PAUSED");

    // 6. Resume.
    let resp = node.post("/_plugins/_replication/logs-1/_resume", "").await;
    assert_eq!(resp.status, StatusCode::OK);
    assert_eq!(resp.json()["status"], "SYNCING");

    // 7. Update settings.
    let resp = node
        .put(
            "/_plugins/_replication/logs-1/_update",
            r#"{"settings":{"max_read_batch_size":512,"sync_interval":"250ms"}}"#,
        )
        .await;
    assert_eq!(resp.status, StatusCode::OK);
    let status = node
        .get("/_plugins/_replication/logs-1/_status")
        .await
        .json();
    assert_eq!(status["settings"]["max_read_batch_size"], "512");
    assert_eq!(status["settings"]["sync_interval"], "250ms");

    // 8. Leader stats.
    let resp = node.get("/_plugins/_replication/leader_stats").await;
    assert_eq!(resp.status, StatusCode::OK);
    let leader_stats = resp.json();
    assert_eq!(
        leader_stats["leader_stats"]
            .as_array()
            .expect("array")
            .len(),
        1
    );
    assert_eq!(leader_stats["leader_stats"][0]["leader_index"], "logs-1");
    assert_eq!(leader_stats["leader_stats"][0]["num_replicated_indices"], 1);

    // 9. Follower stats.
    let resp = node.get("/_plugins/_replication/follower_stats").await;
    assert_eq!(resp.status, StatusCode::OK);
    let follower_stats = resp.json();
    assert_eq!(
        follower_stats["follower_stats"][0]["follower_index"],
        "logs-1"
    );
    assert_eq!(follower_stats["follower_stats"][0]["status"], "SYNCING");

    // 10. Stop.
    let resp = node.post("/_plugins/_replication/logs-1/_stop", "").await;
    assert_eq!(resp.status, StatusCode::OK);
    assert_eq!(resp.json()["status"], "STOPPED");
    let follower_stats = node
        .get("/_plugins/_replication/follower_stats")
        .await
        .json();
    assert_eq!(follower_stats["follower_stats"][0]["status"], "STOPPED");

    // 11. Delete autofollow rule.
    let resp = node
        .delete(
            "/_plugins/_replication/_autofollow",
            r#"{"leader_alias":"leader_a","pattern":"logs-*"}"#,
        )
        .await;
    assert_eq!(resp.status, StatusCode::OK);
    assert_eq!(resp.json()["acknowledged"], true);
    let stats = node
        .get("/_plugins/_replication/autofollow_stats")
        .await
        .json();
    assert!(
        stats["autofollow_stats"]
            .as_array()
            .expect("array")
            .is_empty()
    );

    // Missing follower status returns 404.
    let resp = node.get("/_plugins/_replication/unknown/_status").await;
    assert_eq!(resp.status, StatusCode::NOT_FOUND);

    node.shutdown().await;
}

#[tokio::test]
async fn wlm_five_routes_stats_and_429_quota_rejection() {
    let node = Node::start().await;

    // Create group A (enforced) and group B.
    let resp = node
        .put(
            "/_wlm/query_group",
            r#"{"name":"wlm-a","resiliency_mode":"enforced","resource_limits":{"cpu":0.4,"memory":0.4}}"#,
        )
        .await;
    assert_eq!(resp.status, StatusCode::OK);
    assert_eq!(resp.json()["_id"], "wlm-a");

    let resp = node
        .put(
            "/_wlm/query_group",
            r#"{"name":"wlm-b","resiliency_mode":"soft","resource_limits":{"cpu":0.5,"memory":0.5}}"#,
        )
        .await;
    assert_eq!(resp.status, StatusCode::OK);

    // GET /_wlm/query_group lists both.
    let resp = node.get("/_wlm/query_group").await;
    assert_eq!(resp.status, StatusCode::OK);
    let groups = resp.json();
    assert_eq!(groups["query_groups"].as_array().expect("array").len(), 2);

    // GET /_wlm/query_group/{name}.
    let resp = node.get("/_wlm/query_group/wlm-a").await;
    assert_eq!(resp.status, StatusCode::OK);
    let group = resp.json();
    assert_eq!(group["name"], "wlm-a");
    assert_eq!(group["resiliency_mode"], "enforced");
    assert_eq!(group["resource_limits"]["cpu"], 0.4);

    // PUT /_wlm/query_group/{name} updates.
    let resp = node
        .put(
            "/_wlm/query_group/wlm-a",
            r#"{"resiliency_mode":"enforced","resource_limits":{"cpu":0.3,"memory":0.3}}"#,
        )
        .await;
    assert_eq!(resp.status, StatusCode::OK);
    assert_eq!(resp.json()["resource_limits"]["cpu"], 0.3);

    // GET /_wlm/stats and GET /_wlm/{node_id}/stats.
    let resp = node.get("/_wlm/stats").await;
    assert_eq!(resp.status, StatusCode::OK);
    let stats = resp.json();
    assert_eq!(
        stats["wlm_stats"][0]["query_groups"]
            .as_array()
            .expect("array")
            .len(),
        2
    );

    let resp = node.get("/_wlm/quorix-node-1/stats").await;
    assert_eq!(resp.status, StatusCode::OK);
    assert_eq!(resp.json()["wlm_stats"][0]["node_id"], "quorix-node-1");

    // Search with estimated WLM usage above group A's enforced CPU threshold -> 429.
    let resp = node
        .get("/_search?wlm_group=wlm-a&wlm_cpu=0.5&wlm_memory=0.01")
        .await;
    assert_eq!(resp.status, StatusCode::TOO_MANY_REQUESTS);
    let err = resp.json();
    assert_eq!(err["error"]["type"], "circuit_breaking_exception");

    // Under-limit search is admitted.
    let resp = node
        .get("/_search?wlm_group=wlm-a&wlm_cpu=0.1&wlm_memory=0.01")
        .await;
    assert_eq!(resp.status, StatusCode::OK);

    // Stats reflect the rejection and completion.
    let stats = node.get("/_wlm/stats").await.json();
    let groups = stats["wlm_stats"][0]["query_groups"]
        .as_array()
        .expect("array");
    let group_a = groups
        .iter()
        .find(|g| g["name"] == "wlm-a")
        .expect("group a stats");
    assert_eq!(group_a["total_rejections"], 1);
    assert_eq!(group_a["total_completions"], 1);

    // DELETE /_wlm/query_group/{name}.
    let resp = node.delete("/_wlm/query_group/wlm-b", "").await;
    assert_eq!(resp.status, StatusCode::OK);
    assert_eq!(resp.json()["acknowledged"], true);
    let resp = node.get("/_wlm/query_group/wlm-b").await;
    assert_eq!(resp.status, StatusCode::NOT_FOUND);

    node.shutdown().await;
}

#[tokio::test]
async fn ccs_remote_info_and_remote_search() {
    let node = Node::start().await;
    node.engine
        .remote_clusters()
        .register(
            RemoteClusterConfig::new("remote_a", vec!["127.0.0.1:9301".to_owned()])
                .with_mode("sniff")
                .with_skip_unavailable(true),
        )
        .expect("register remote");

    let resp = node.get("/_remote/info").await;
    assert_eq!(resp.status, StatusCode::OK);
    let info = resp.json();
    assert_eq!(info["remote_a"]["seeds"][0], "127.0.0.1:9301");
    assert_eq!(info["remote_a"]["mode"], "sniff");
    assert_eq!(info["remote_a"]["skip_unavailable"], true);
    assert_eq!(info["remote_a"]["connected"], true);

    // Create a matching local index so remote-prefixed search exercises resolution.
    let resp = node
        .put("/logs-1", r#"{"settings":{"number_of_shards":1}}"#)
        .await;
    assert_eq!(resp.status, StatusCode::OK);
    let resp = node
        .put("/logs-1/_doc/1?refresh=true", r#"{"msg":"hello remote"}"#)
        .await;
    assert_eq!(resp.status, StatusCode::CREATED);

    let resp = node.get("/remote_a:logs-*/_search").await;
    assert_eq!(resp.status, StatusCode::OK);
    let body = resp.json();
    assert_eq!(body["_clusters"]["total"], 1);
    assert_eq!(body["_clusters"]["successful"], 1);
    assert_eq!(body["_clusters"]["skipped"], 0);
    assert_eq!(body["hits"]["total"]["value"], 1);

    // Unknown remote alias fails with 400.
    let resp = node.get("/does_not_exist:logs-*/_search").await;
    assert_eq!(resp.status, StatusCode::BAD_REQUEST);
    assert_eq!(resp.json()["error"]["type"], "illegal_argument_exception");

    node.shutdown().await;
}

#[tokio::test]
async fn cluster_and_nodes_remaining_http_endpoints() {
    let node = Node::start().await;

    let resp = node
        .put(
            "/cluster-idx",
            r#"{"settings":{"number_of_shards":1,"number_of_replicas":0}}"#,
        )
        .await;
    assert_eq!(resp.status, StatusCode::OK);

    // GET /_cluster/state + filtered variants.
    let resp = node.get("/_cluster/state").await;
    assert_eq!(resp.status, StatusCode::OK);
    let state = resp.json();
    assert_eq!(state["cluster_name"], "quorix-cluster");
    assert!(state["metadata"]["indices"]["cluster-idx"].is_object());
    assert!(state["routing_table"]["indices"]["cluster-idx"].is_object());
    assert!(state["nodes"]["quorix-node-1"].is_object());

    let resp = node.get("/_cluster/state/metadata/cluster-idx").await;
    assert_eq!(resp.status, StatusCode::OK);
    let state = resp.json();
    assert!(state["metadata"]["indices"]["cluster-idx"].is_object());
    assert!(state.get("routing_table").is_none());

    // Only indices with a block are listed.
    let state = node.get("/_cluster/state/blocks").await.json();
    assert_eq!(state["blocks"], serde_json::json!({}));
    let resp = node
        .put(
            "/cluster-idx/_settings",
            r#"{"index.blocks.read_only":true}"#,
        )
        .await;
    assert_eq!(resp.status, StatusCode::OK);
    let state = node.get("/_cluster/state/blocks").await.json();
    assert_eq!(
        state["blocks"],
        serde_json::json!({"indices": {"cluster-idx": {"5": {
            "description": "index read-only (api)",
            "retryable": false,
            "levels": ["write", "metadata_write"],
        }}}})
    );
    let resp = node
        .put(
            "/cluster-idx/_settings",
            r#"{"index.blocks.read_only":null}"#,
        )
        .await;
    assert_eq!(resp.status, StatusCode::OK);

    // GET /_cluster/pending_tasks.
    let resp = node.get("/_cluster/pending_tasks").await;
    assert_eq!(resp.status, StatusCode::OK);
    let pending = resp.json();
    assert_eq!(pending["cluster_name"], "quorix-cluster");
    assert!(pending["tasks"].as_array().expect("tasks").is_empty());

    // POST + DELETE /_cluster/voting_config_exclusions.
    let resp = node
        .post(
            "/_cluster/voting_config_exclusions?node_names=node-a,node-b",
            "",
        )
        .await;
    assert_eq!(resp.status, StatusCode::OK);
    assert_eq!(resp.json()["acknowledged"], true);
    let state = node.get("/_cluster/state/metadata").await.json();
    assert_eq!(
        state["metadata"]["cluster_coordination"]["voting_config_exclusions"],
        serde_json::json!([
            {"node_id": "_absent_", "node_name": "node-a"},
            {"node_id": "_absent_", "node_name": "node-b"}
        ])
    );
    let resp = node
        .delete(
            "/_cluster/voting_config_exclusions?wait_for_removal=true",
            "",
        )
        .await;
    assert_eq!(resp.status, StatusCode::OK);
    let state = node.get("/_cluster/state/metadata").await.json();
    assert_eq!(
        state["metadata"]["cluster_coordination"]["voting_config_exclusions"],
        serde_json::json!([])
    );

    // PUT / GET / DELETE /_cluster/decommission/awareness/...
    let resp = node
        .put("/_cluster/decommission/awareness/zone/z1", "")
        .await;
    assert_eq!(resp.status, StatusCode::OK);
    assert_eq!(resp.json()["acknowledged"], true);
    let resp = node
        .get("/_cluster/decommission/awareness/zone/_status")
        .await;
    assert_eq!(resp.status, StatusCode::OK);
    let status = resp.json();
    assert_eq!(status["status"], "COMPLETED");
    assert_eq!(status["awareness_attribute_name"], "zone");
    assert_eq!(
        status["decommissioned_awareness_attributes"]["zone"][0],
        "z1"
    );
    let resp = node.delete("/_cluster/decommission/awareness", "").await;
    assert_eq!(resp.status, StatusCode::OK);
    assert_eq!(resp.json()["acknowledged"], true);
    let resp = node
        .get("/_cluster/decommission/awareness/zone/_status")
        .await;
    assert_eq!(resp.json()["status"], "NOT_STARTED");

    // Weighted routing round-trip.
    let resp = node
        .put(
            "/_cluster/routing/awareness/zone/weights",
            r#"{"node-a":2.0,"node-b":1.0}"#,
        )
        .await;
    assert_eq!(resp.status, StatusCode::OK);
    let resp = node.get("/_cluster/routing/awareness/zone/weights").await;
    assert_eq!(resp.status, StatusCode::OK);
    assert_eq!(resp.json()["zone"]["weights"]["node-a"], 2.0);
    let resp = node.delete("/_cluster/routing/awareness/weights", "").await;
    assert_eq!(resp.status, StatusCode::OK);

    // Nodes: hot_threads plain text.
    let resp = node.get("/_nodes/hot_threads").await;
    assert_eq!(resp.status, StatusCode::OK);
    assert!(
        resp.content_type
            .as_deref()
            .is_some_and(|ct| ct.starts_with("text/plain"))
    );
    let text = resp.text();
    assert!(text.contains("Hot threads at"));
    assert!(text.contains("quorix-node-1"));

    let resp = node.get("/_nodes/quorix-node-1/hot_threads").await;
    assert_eq!(resp.status, StatusCode::OK);
    assert!(resp.text().contains("Hot threads at"));

    // Nodes: usage.
    let resp = node.get("/_nodes/usage").await;
    assert_eq!(resp.status, StatusCode::OK);
    let usage = resp.json();
    assert_eq!(usage["_nodes"]["total"], 1);
    let node_usage = &usage["nodes"]["quorix-node-1"];
    assert!(node_usage["rest_usage"].is_object());
    assert!(node_usage["indices"].is_object());

    let resp = node.get("/_nodes/quorix-node-1/usage").await;
    assert_eq!(resp.status, StatusCode::OK);
    assert!(resp.json()["nodes"]["quorix-node-1"].is_object());

    let resp = node.get("/_nodes/quorix-node-1/usage/indices").await;
    assert_eq!(resp.status, StatusCode::OK);
    let usage = resp.json();
    assert!(usage["nodes"]["quorix-node-1"]["indices"].is_object());
    assert!(usage["nodes"]["quorix-node-1"].get("rest_usage").is_none());

    // Nodes: reload_secure_settings.
    let resp = node
        .post(
            "/_nodes/reload_secure_settings",
            r#"{"secure_settings_password":"secret"}"#,
        )
        .await;
    assert_eq!(resp.status, StatusCode::OK);
    let reload = resp.json();
    assert_eq!(reload["_nodes"]["successful"], 1);
    assert_eq!(reload["nodes"]["quorix-node-1"]["name"], "quorix-node-1");

    let resp = node
        .post("/_nodes/quorix-node-1/reload_secure_settings", "{}")
        .await;
    assert_eq!(resp.status, StatusCode::OK);
    assert_eq!(resp.json()["_nodes"]["successful"], 1);

    node.shutdown().await;
}
