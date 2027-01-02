//! HTTP integration tests:
//! - `GET /_dangling`
//! - `POST /_dangling/{uuid}?accept_data_loss=true` (and `400` without flag, `404` unknown)
//! - `DELETE /_dangling/{uuid}?accept_data_loss=true`
//! - `GET|POST /_cluster/allocation/explain`
//! - `POST /_cluster/reroute` (`dry_run=true`)
//! - `429 cluster_block_exception` on write when flood-stage `read_only_allow_delete` is active,
//!   and auto-clear restoring writes.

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
use quorix_cluster::DanglingIndexInfo;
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
        let body = read_response_bytes(resp.into_body()).await;
        Reply { status, body }
    }

    async fn shutdown(mut self) {
        if let Some(h) = self.handle.take() {
            h.shutdown_handle().shutdown();
        }
    }
}

#[tokio::test]
async fn dangling_indices_http_list_import_delete() {
    let node = Node::start().await;

    node.engine
        .dangling_indices()
        .register_dangling(DanglingIndexInfo {
            index_name: "dangling-a".to_owned(),
            index_uuid: "uuid-a".to_owned(),
            creation_date_millis: 1_700_000_000_000,
            node_ids: vec!["quorix-node-1".to_owned()],
        });
    node.engine
        .dangling_indices()
        .register_dangling(DanglingIndexInfo {
            index_name: "dangling-b".to_owned(),
            index_uuid: "uuid-b".to_owned(),
            creation_date_millis: 1_700_000_000_100,
            node_ids: vec!["quorix-node-1".to_owned()],
        });

    let list = node.send(Method::GET, "/_dangling", "").await;
    assert_eq!(list.status, StatusCode::OK);
    assert_eq!(list.json()["dangling_indices"].as_array().unwrap().len(), 2);

    // Without accept_data_loss=true -> 400 illegal_argument_exception.
    let bad_import = node.send(Method::POST, "/_dangling/uuid-a", "").await;
    assert_eq!(bad_import.status, StatusCode::BAD_REQUEST);
    assert_eq!(
        bad_import.json()["error"]["type"],
        "illegal_argument_exception"
    );

    // Unknown UUID -> 404.
    let missing = node
        .send(Method::POST, "/_dangling/missing?accept_data_loss=true", "")
        .await;
    assert_eq!(missing.status, StatusCode::NOT_FOUND);

    // Import succeeds and creates the index.
    let imported = node
        .send(Method::POST, "/_dangling/uuid-a?accept_data_loss=true", "")
        .await;
    assert_eq!(imported.status, StatusCode::OK);
    assert_eq!(imported.json()["acknowledged"], true);
    assert!(node.engine.exists_index("dangling-a"));

    // Delete succeeds and removes uuid-b.
    let deleted = node
        .send(
            Method::DELETE,
            "/_dangling/uuid-b?accept_data_loss=true",
            "",
        )
        .await;
    assert_eq!(deleted.status, StatusCode::OK);
    assert_eq!(deleted.json()["acknowledged"], true);

    let list_after = node.send(Method::GET, "/_dangling", "").await;
    assert_eq!(list_after.status, StatusCode::OK);
    assert_eq!(
        list_after.json()["dangling_indices"]
            .as_array()
            .unwrap()
            .len(),
        0
    );

    node.shutdown().await;
}

#[tokio::test]
async fn cluster_allocation_explain_and_reroute_http() {
    let node = Node::start().await;
    assert_eq!(
        node.send(Method::PUT, "/orders", "").await.status,
        StatusCode::OK
    );

    let explain = node
        .send(
            Method::GET,
            "/_cluster/allocation/explain",
            r#"{"index":"orders","shard":0,"primary":true}"#,
        )
        .await;
    assert_eq!(explain.status, StatusCode::OK);
    let ej = explain.json();
    assert_eq!(ej["index"], "orders");
    assert_eq!(ej["shard"], 0);
    assert_eq!(ej["primary"], true);
    // A started copy names its node and has no decisions about other nodes.
    assert_eq!(ej["current_state"], "started");
    assert_eq!(ej["current_node"]["name"], "quorix-node-1");
    assert_eq!(ej["can_remain_on_current_node"], "yes");
    assert!(ej.get("node_allocation_decisions").is_none());

    let explain = node
        .send(
            Method::GET,
            "/_cluster/allocation/explain",
            r#"{"index":"orders","shard":0,"primary":false}"#,
        )
        .await;
    assert_eq!(explain.status, StatusCode::OK);
    let ej = explain.json();
    assert_eq!(ej["current_state"], "unassigned");
    assert_eq!(ej["can_allocate"], "no");
    assert_eq!(
        ej["allocate_explanation"],
        "cannot allocate because allocation is not permitted to any of the nodes"
    );
    assert_eq!(
        ej["node_allocation_decisions"][0]["deciders"][0]["decider"],
        "same_shard"
    );
    assert!(ej["unassigned_info"]["reason"].is_string());
    assert!(ej["node_allocation_decisions"][0]["transport_address"].is_string());
    assert!(
        ej["node_allocation_decisions"]
            .as_array()
            .is_some_and(|a| !a.is_empty())
    );
    assert!(
        ej["node_allocation_decisions"][0]["deciders"]
            .as_array()
            .is_some_and(|d| !d.is_empty())
    );

    // A started copy is explained by whether it can stay and be moved.
    let started = node
        .send(
            Method::GET,
            "/_cluster/allocation/explain",
            r#"{"index":"orders","shard":0,"primary":true}"#,
        )
        .await
        .json();
    assert_eq!(started["current_state"], "started");
    assert_eq!(started["can_remain_on_current_node"], "yes");
    assert!(started["current_node"]["id"].is_string());
    assert!(started.get("can_allocate").is_none());

    let reroute = node
        .send(
            Method::POST,
            "/_cluster/reroute?dry_run=true",
            r#"{"commands":[]}"#,
        )
        .await;
    assert_eq!(reroute.status, StatusCode::OK);
    let rj = reroute.json();
    assert_eq!(rj["acknowledged"], true);
    assert!(rj["state"]["routing_table"]["indices"]["orders"].is_object());

    node.shutdown().await;
}

#[tokio::test]
async fn flood_stage_block_returns_429_and_clears_cleanly() {
    let node = Node::start().await;
    assert_eq!(
        node.send(Method::PUT, "/events", "").await.status,
        StatusCode::OK
    );

    // The block that the disk monitor sets at the flood stage.
    let set = node
        .send(
            Method::PUT,
            "/events/_settings",
            r#"{"index.blocks.read_only_allow_delete":true}"#,
        )
        .await;
    assert_eq!(set.status, StatusCode::OK);

    let blocked = node
        .send(Method::PUT, "/events/_doc/1", r#"{"msg":"hi"}"#)
        .await;
    assert_eq!(blocked.status, StatusCode::TOO_MANY_REQUESTS);
    let bj = blocked.json();
    assert_eq!(bj["status"], 429);
    assert_eq!(bj["error"]["type"], "cluster_block_exception");

    let cleared = node
        .send(
            Method::PUT,
            "/events/_settings",
            r#"{"index.blocks.read_only_allow_delete":null}"#,
        )
        .await;
    assert_eq!(cleared.status, StatusCode::OK);

    let ok_write = node
        .send(Method::PUT, "/events/_doc/1", r#"{"msg":"hi"}"#)
        .await;
    assert_eq!(ok_write.status, StatusCode::CREATED);

    node.shutdown().await;
}

#[tokio::test]
async fn cluster_reroute_allocate_commands_match_opensearch_contracts() {
    let node = Node::start().await;
    let local = node.engine.local_node();
    let node_id = local.id.to_string();
    node.engine
        .metadata_store()
        .apply_delta_sync(quorix_common::ClusterStateDelta::NodeJoined {
            node: quorix_common::ClusterNode {
                id: local.id.clone(),
                raft_id: quorix_common::ClusterNode::raft_id_for(&local.id),
                name: local.name.clone(),
                control_addr: "127.0.0.1:1".to_owned(),
                data_addr: "127.0.0.1:2".to_owned(),
                http_addr: node.addr.to_string(),
                roles: vec!["data".to_owned(), "cluster_manager".to_owned()],
                version: "1.0.7".to_owned(),
                attributes: std::collections::BTreeMap::new(),
                present: true,
                placement_version: quorix_common::HISTORY_PLACEMENT_VERSION,
                process_id: "p-local".to_owned(),
            },
        })
        .expect("join local node");
    assert_eq!(
        node.send(
            Method::PUT,
            "/orders",
            r#"{"settings":{"number_of_shards":2,"number_of_replicas":0}}"#,
        )
        .await
        .status,
        StatusCode::OK
    );

    // Unknown index -> 404 index_not_found_exception.
    let missing_idx = node
        .send(
            Method::POST,
            "/_cluster/reroute",
            &format!(
                r#"{{"commands":[{{"allocate_empty_primary":{{"index":"nope","shard":0,"node":"{node_id}","accept_data_loss":true}}}}]}}"#
            ),
        )
        .await;
    assert_eq!(missing_idx.status, StatusCode::NOT_FOUND);
    assert_eq!(
        missing_idx.json()["error"]["type"],
        "index_not_found_exception"
    );

    // Unknown shard -> 404 shard_not_found_exception.
    let missing_shard = node
        .send(
            Method::POST,
            "/_cluster/reroute",
            &format!(
                r#"{{"commands":[{{"allocate_replica":{{"index":"orders","shard":5,"node":"{node_id}"}}}}]}}"#
            ),
        )
        .await;
    assert_eq!(missing_shard.status, StatusCode::NOT_FOUND);
    assert_eq!(
        missing_shard.json()["error"]["type"],
        "shard_not_found_exception"
    );

    // Active primary refuses allocate_stale_primary and allocate_empty_primary with 400.
    for cmd in ["allocate_stale_primary", "allocate_empty_primary"] {
        let refused = node
            .send(
                Method::POST,
                "/_cluster/reroute",
                &format!(
                    r#"{{"commands":[{{"{cmd}":{{"index":"orders","shard":1,"node":"{node_id}","accept_data_loss":true}}}}]}}"#
                ),
            )
            .await;
        assert_eq!(
            refused.status,
            StatusCode::BAD_REQUEST,
            "{cmd}: {:?}",
            refused.body
        );
        assert!(
            refused.json()["error"]["reason"]
                .as_str()
                .is_some_and(|r| r.contains("primary [orders][1] is already assigned")),
            "{:?}",
            refused.body
        );
    }

    // explain=true returns HTTP 200 with NO decision instead of failing the request.
    let explained = node
        .send(
            Method::POST,
            "/_cluster/reroute?explain=true",
            &format!(
                r#"{{"commands":[{{"allocate_empty_primary":{{"index":"orders","shard":1,"node":"{node_id}"}}}}]}}"#
            ),
        )
        .await;
    assert_eq!(explained.status, StatusCode::OK, "{:?}", explained.body);
    let ej = explained.json();
    assert_eq!(ej["explanations"][0]["command"], "allocate_empty_primary");
    assert_eq!(
        ej["explanations"][0]["decisions"][0]["decider"],
        "allocate_empty_primary (allocation command)"
    );
    assert_eq!(ej["explanations"][0]["decisions"][0]["decision"], "NO");

    // Unknown node with explain=true also yields NO inside explanations.
    let bad_node_explain = node
        .send(
            Method::POST,
            "/_cluster/reroute?explain=true",
            r#"{"commands":[{"allocate_replica":{"index":"orders","shard":0,"node":"ghost"}}]}"#,
        )
        .await;
    assert_eq!(bad_node_explain.status, StatusCode::OK);
    assert_eq!(
        bad_node_explain.json()["explanations"][0]["decisions"][0]["decision"],
        "NO"
    );

    // allocate_stale_primary unknown node and shard out of range match OpenSearch 3.10.1 texts.
    let stale_unknown = node
        .send(
            Method::POST,
            "/_cluster/reroute",
            r#"{"commands":[{"allocate_stale_primary":{"index":"orders","shard":0,"node":"ghost","accept_data_loss":true}}]}"#,
        )
        .await;
    assert_eq!(stale_unknown.status, StatusCode::BAD_REQUEST);
    assert_eq!(
        stale_unknown.json()["error"]["reason"],
        "No data for shard [0] of index [orders] found on node [ghost]"
    );

    let stale_oob = node
        .send(
            Method::POST,
            "/_cluster/reroute",
            &format!(
                r#"{{"commands":[{{"allocate_stale_primary":{{"index":"orders","shard":5,"node":"{node_id}","accept_data_loss":true}}}}]}}"#
            ),
        )
        .await;
    assert_eq!(stale_oob.status, StatusCode::BAD_REQUEST);
    assert_eq!(
        stale_oob.json()["error"]["reason"],
        "No data for shard [5] of index [orders] found on any node"
    );

    node.shutdown().await;
}

#[tokio::test]
async fn allocate_stale_primary_probes_target_and_explain_clears_defer_replicas() {
    use quorix_common::{
        BoxFuture, ClusterNode, ClusterStateDelta, NodeId, QuorixError, QuorixResult,
    };
    use quorix_http::cluster_service::{
        ClusterService, NodeHttpRequest, NodeHttpResponse, ShardHistoryInfo,
    };
    use std::collections::HashMap;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct ProbeCluster {
        me: NodeId,
        replies: Mutex<HashMap<NodeId, QuorixResult<ShardHistoryInfo>>>,
        probes: AtomicUsize,
    }

    impl ClusterService for ProbeCluster {
        fn local_node_id(&self) -> NodeId {
            self.me.clone()
        }
        fn cluster_manager(&self) -> Option<NodeId> {
            Some(self.me.clone())
        }
        fn is_clustered(&self) -> bool {
            true
        }
        fn node_http(
            &self,
            node: &NodeId,
            _request: NodeHttpRequest,
        ) -> BoxFuture<'_, QuorixResult<NodeHttpResponse>> {
            let reason = format!("unused node_http to {node}");
            Box::pin(std::future::ready(Err(QuorixError::IllegalState {
                reason,
            })))
        }
        fn shard_history(
            &self,
            node: &NodeId,
            _index_uuid: quorix_common::IndexUuid,
            _index_name: &str,
            _shard: u32,
            _timeout: Duration,
        ) -> BoxFuture<'_, QuorixResult<ShardHistoryInfo>> {
            self.probes.fetch_add(1, Ordering::Relaxed);
            let res = self
                .replies
                .lock()
                .unwrap()
                .get(node)
                .cloned()
                .unwrap_or_else(|| {
                    Err(QuorixError::ServiceUnavailable {
                        reason: "unreachable".to_owned(),
                    })
                });
            Box::pin(std::future::ready(res))
        }
    }

    let node = Node::start().await;
    let me = node.engine.local_node().id.clone();
    let node_b = NodeId::new("node-b").expect("node-b");
    let node_c = NodeId::new("node-c").expect("node-c");
    let node_d = NodeId::new("node-d").expect("node-d");
    let node_e = NodeId::new("node-e").expect("node-e");
    let probe_cluster = Arc::new(ProbeCluster {
        me: me.clone(),
        replies: Mutex::new(HashMap::new()),
        probes: AtomicUsize::new(0),
    });
    node.engine
        .set_cluster(Arc::clone(&probe_cluster) as Arc<dyn ClusterService>);

    let mk_node = |id: &NodeId| ClusterNode {
        id: id.clone(),
        raft_id: ClusterNode::raft_id_for(id),
        name: id.to_string(),
        control_addr: "127.0.0.1:1".to_owned(),
        data_addr: "127.0.0.1:2".to_owned(),
        http_addr: "127.0.0.1:3".to_owned(),
        roles: vec!["data".to_owned(), "cluster_manager".to_owned()],
        version: "1.0.7".to_owned(),
        attributes: std::collections::BTreeMap::new(),
        present: true,
        placement_version: quorix_common::HISTORY_PLACEMENT_VERSION,
        process_id: id.to_string(),
    };
    let all_nodes = [
        me.clone(),
        node_b.clone(),
        node_c.clone(),
        node_d.clone(),
        node_e.clone(),
    ];
    let store = node.engine.metadata_store();
    for id in &all_nodes {
        store
            .apply_delta_sync(ClusterStateDelta::NodeJoined { node: mk_node(id) })
            .expect("join");
    }
    store
        .apply_delta_sync(ClusterStateDelta::SetPlacementVersion {
            version: 1,
            nodes: all_nodes.to_vec(),
        })
        .expect("v1");
    for id in &all_nodes {
        store
            .apply_delta_sync(ClusterStateDelta::NodeJoined { node: mk_node(id) })
            .expect("rejoin");
    }
    store
        .apply_delta_sync(ClusterStateDelta::SetPlacementVersion {
            version: quorix_common::HISTORY_PLACEMENT_VERSION,
            nodes: all_nodes.to_vec(),
        })
        .expect("v4");

    assert_eq!(
        node.send(
            Method::PUT,
            "/lost",
            r#"{"settings":{"number_of_shards":1,"number_of_replicas":1}}"#,
        )
        .await
        .status,
        StatusCode::OK
    );
    let orig_meta = store
        .current_state()
        .index_by_name("lost")
        .expect("lost")
        .clone();
    assert_eq!(orig_meta.allocation.in_sync.len(), 1);
    assert_eq!(orig_meta.allocation.recovering.len(), 1);
    let orig_replica = orig_meta.allocation.recovering[0].clone();
    store
        .apply_delta_sync(ClusterStateDelta::CopyStarted {
            index_uuid: orig_meta.uuid,
            shard: 0,
            node_id: orig_replica.clone(),
            primary_term: orig_meta.allocation.primary_term,
            recovery_id: orig_meta
                .allocation
                .recovery_ids
                .get(&orig_replica)
                .copied(),
        })
        .expect("replica recovered");
    let orig_in_sync = store
        .current_state()
        .index_by_name("lost")
        .expect("lost")
        .allocation
        .in_sync
        .clone();
    assert_eq!(orig_in_sync.len(), 2);
    let stale_not_in_sync = all_nodes
        .iter()
        .find(|n| **n != me && !orig_in_sync.contains(n))
        .expect("spare remote")
        .clone();
    let other_remote = all_nodes
        .iter()
        .find(|n| **n != stale_not_in_sync && !orig_in_sync.contains(n))
        .expect("other node")
        .clone();
    for holder in &orig_in_sync {
        store
            .apply_delta_sync(ClusterStateDelta::NodeLeft {
                node_id: holder.clone(),
            })
            .expect("holder left");
    }

    // accept_data_loss=false names the stale primary (not "empty primary").
    let no_loss = node
        .send(
            Method::POST,
            "/_cluster/reroute",
            &format!(
                r#"{{"commands":[{{"allocate_stale_primary":{{"index":"lost","shard":0,"node":"{stale_not_in_sync}"}}}}]}}"#
            ),
        )
        .await;
    assert_eq!(no_loss.status, StatusCode::BAD_REQUEST);
    assert!(
        no_loss.json()["error"]["reason"]
            .as_str()
            .is_some_and(|r| r.contains("allocating a stale primary for [lost][0]")),
        "{:?}",
        no_loss.body
    );

    // Target with no data is refused (both normal and dry_run=true) and dry_run probes too.
    probe_cluster.replies.lock().unwrap().insert(
        stale_not_in_sync.clone(),
        Ok(ShardHistoryInfo {
            has_data: false,
            is_open: false,
            history_id: None,
        }),
    );
    let before_probes = probe_cluster.probes.load(Ordering::Relaxed);
    let stale_body = format!(
        r#"{{"commands":[{{"allocate_stale_primary":{{"index":"lost","shard":0,"node":"{stale_not_in_sync}","accept_data_loss":true}}}}]}}"#
    );
    for path in ["/_cluster/reroute", "/_cluster/reroute?dry_run=true"] {
        let resp = node.send(Method::POST, path, &stale_body).await;
        assert_eq!(
            resp.status,
            StatusCode::BAD_REQUEST,
            "{path}: {:?}",
            resp.body
        );
        assert_eq!(
            resp.json()["error"]["reason"],
            format!("No data for shard [0] of index [lost] found on node [{stale_not_in_sync}]")
        );
    }
    assert!(probe_cluster.probes.load(Ordering::Relaxed) >= before_probes + 2);

    // Unreachable target is refused as well.
    probe_cluster.replies.lock().unwrap().insert(
        stale_not_in_sync.clone(),
        Err(QuorixError::ServiceUnavailable {
            reason: "down".to_owned(),
        }),
    );
    let down = node
        .send(Method::POST, "/_cluster/reroute", &stale_body)
        .await;
    assert_eq!(down.status, StatusCode::BAD_REQUEST);
    assert_eq!(
        down.json()["error"]["reason"],
        format!("No data for shard [0] of index [lost] found on node [{stale_not_in_sync}]")
    );

    // Target that really holds data on disk succeeds even though it is NOT in in_sync.
    probe_cluster.replies.lock().unwrap().insert(
        stale_not_in_sync.clone(),
        Ok(ShardHistoryInfo {
            has_data: true,
            is_open: false,
            history_id: Some(0),
        }),
    );
    let dry_ok = node
        .send(
            Method::POST,
            "/_cluster/reroute?dry_run=true&explain=true",
            &stale_body,
        )
        .await;
    assert_eq!(dry_ok.status, StatusCode::OK, "{:?}", dry_ok.body);
    assert!(
        store
            .current_state()
            .index_by_name("lost")
            .expect("lost")
            .allocation
            .primary
            .is_none(),
        "dry_run must not mutate cluster state"
    );

    let ok = node
        .send(Method::POST, "/_cluster/reroute", &stale_body)
        .await;
    assert_eq!(ok.status, StatusCode::OK, "{:?}", ok.body);
    assert_eq!(
        store
            .current_state()
            .index_by_name("lost")
            .expect("lost")
            .allocation
            .primary
            .as_ref(),
        Some(&stale_not_in_sync)
    );

    // With explain=true, a failing allocate_replica after allocate_empty_primary must not leave
    // replicas deferred/unassigned.
    store
        .apply_delta_sync(ClusterStateDelta::NodeLeft {
            node_id: stale_not_in_sync.clone(),
        })
        .expect("new primary left");
    let explained = node
        .send(
            Method::POST,
            "/_cluster/reroute?explain=true",
            &format!(
                r#"{{"commands":[{{"allocate_empty_primary":{{"index":"lost","shard":0,"node":"{other_remote}","accept_data_loss":true}}}},{{"allocate_replica":{{"index":"lost","shard":0,"node":"{other_remote}"}}}}]}}"#
            ),
        )
        .await;
    assert_eq!(explained.status, StatusCode::OK, "{:?}", explained.body);
    let ej = explained.json();
    assert_eq!(ej["explanations"][0]["decisions"][0]["decision"], "YES");
    assert_eq!(ej["explanations"][1]["decisions"][0]["decision"], "NO");
    let alloc = store
        .current_state()
        .index_by_name("lost")
        .expect("lost")
        .allocation
        .clone();
    assert_eq!(alloc.primary.as_ref(), Some(&other_remote));
    assert!(
        !alloc.recovering.is_empty(),
        "failed follow-up allocate_replica must not leave replicas deferred: {alloc:?}"
    );

    // Multi-command reroute with explain=false commits as a single state_version bump (RerouteBatch).
    let target_replica = all_nodes
        .iter()
        .find(|n| **n != other_remote && **n != stale_not_in_sync && !orig_in_sync.contains(n))
        .expect("replica target")
        .clone();
    store
        .apply_delta_sync(ClusterStateDelta::NodeLeft {
            node_id: other_remote.clone(),
        })
        .expect("primary left");
    let v_before = store.current_state().state_version;
    let batch_ok = node
        .send(
            Method::POST,
            "/_cluster/reroute",
            &format!(
                r#"{{"commands":[{{"allocate_empty_primary":{{"index":"lost","shard":0,"node":"{target_replica}","accept_data_loss":true}}}},{{"allocate_replica":{{"index":"lost","shard":0,"node":"{target_replica}"}}}}]}}"#
            ),
        )
        .await;
    assert_eq!(batch_ok.status, StatusCode::BAD_REQUEST);
    assert_eq!(
        store.current_state().state_version,
        v_before,
        "failed multi-command reroute must leave state_version unchanged"
    );

    // Rejoin a node that is not in in_sync so the shard stays unassigned while two present nodes
    // exist for primary + replica in one atomic batch (rejoining other_remote would auto-resume
    // it as primary because it is still in in_sync).
    let spare_replica = orig_in_sync[0].clone();
    store
        .apply_delta_sync(ClusterStateDelta::NodeJoined {
            node: mk_node(&spare_replica),
        })
        .expect("rejoin spare");
    let v_before_ok = store.current_state().state_version;
    let batch_apply = node
        .send(
            Method::POST,
            "/_cluster/reroute",
            &format!(
                r#"{{"commands":[{{"allocate_empty_primary":{{"index":"lost","shard":0,"node":"{target_replica}","accept_data_loss":true}}}},{{"allocate_replica":{{"index":"lost","shard":0,"node":"{spare_replica}"}}}}]}}"#
            ),
        )
        .await;
    assert_eq!(batch_apply.status, StatusCode::OK, "{:?}", batch_apply.body);
    let after = store.current_state();
    assert_eq!(
        after.state_version,
        v_before_ok + 1,
        "multi-command reroute must apply in a single state transition"
    );
    let after_alloc = &after.index_by_name("lost").expect("lost").allocation;
    assert_eq!(after_alloc.primary.as_ref(), Some(&target_replica));
    assert_eq!(after_alloc.recovering, vec![spare_replica]);

    node.shutdown().await;
}
