//! The `ClusterService` of a clustered node and the call that runs an HTTP request on a node.

use std::sync::Arc;

use quorix_common::{BoxFuture, NodeId, QuorixError, QuorixResult};
use quorix_http::cluster_service::{ClusterService, NodeHttpRequest, NodeHttpResponse};
use quorix_transport::{CallClass, NodeCallError};

use super::calls::{CallSpec, call_collect};
use super::core::ClusterCore;
use super::wire::{
    HttpCallHead, MAX_CONTROL_ANSWER, MAX_HTTP_ANSWER, METHOD_HTTP, METHOD_REPO_VERIFY,
    METHOD_SHARD_HISTORY, RepoVerifyRequest, ShardHistoryReply, ShardHistoryRequest, call_error,
    decode, decode_http_answer, encode, respond_bytes,
};

/// Runs `request` on `node`: here through the loopback server, elsewhere through a node call.
///
/// The error keeps `may_have_executed`, so the caller knows whether a retry is safe.
pub async fn call_node_http(
    core: &ClusterCore,
    node: &NodeId,
    request: NodeHttpRequest,
) -> Result<NodeHttpResponse, NodeCallError> {
    if *node == core.node_id {
        let Some(local) = core.local_http.get() else {
            return Err(NodeCallError::new(
                503,
                "node_not_connected_exception",
                "the HTTP server of the node is not ready",
                false,
            ));
        };
        core.wait_primaries_applied(tokio::time::Instant::now() + request.timeout)
            .await;
        return local.run(&request).await;
    }
    let head = HttpCallHead {
        method: request.method.clone(),
        path: request.path.clone(),
        headers: request.headers.clone(),
        state_version: core.state().state_version,
        node_identity: request.node_identity,
    };
    let header = encode(&head).map_err(|err| NodeCallError::from_quorix(&err, false))?;
    let answer = call_collect(
        &core.network,
        node,
        CallSpec {
            class: CallClass::Bulk,
            method: METHOD_HTTP,
            header,
            body: request.body.to_vec(),
            timeout: request.timeout,
        },
        MAX_HTTP_ANSWER,
    )
    .await?;
    let (head, body) = decode_http_answer(answer)?;
    Ok(NodeHttpResponse {
        status: head.status,
        headers: head.headers,
        body: body.into(),
    })
}

/// Whether the headers carry the marker that this node's own loopback client adds to every
/// request that comes from another node.
pub fn is_node_call(core: &ClusterCore, marker: Option<&str>) -> bool {
    let Some(local) = core.local_http.get() else {
        return false;
    };
    marker.is_some_and(|v| same_secret(v, local.secret()))
}

/// Compares two secrets without stopping at the first difference.
fn same_secret(a: &str, b: &str) -> bool {
    a.len() == b.len()
        && a.bytes()
            .zip(b.bytes())
            .fold(0u8, |diff, (x, y)| diff | (x ^ y))
            == 0
}

/// `ClusterService` backed by the cluster core.
pub struct CoreClusterService {
    core: Arc<ClusterCore>,
    /// Runtime that runs the requests of background jobs, which wait on their own threads.
    runtime: Option<tokio::runtime::Handle>,
}

impl CoreClusterService {
    /// Wraps the core; call it on the runtime of the node.
    #[must_use]
    pub fn new(core: Arc<ClusterCore>) -> Self {
        Self {
            core,
            runtime: tokio::runtime::Handle::try_current().ok(),
        }
    }
}

impl ClusterService for CoreClusterService {
    fn local_node_id(&self) -> NodeId {
        self.core.node_id.clone()
    }

    fn cluster_manager(&self) -> Option<NodeId> {
        self.core.leader_id()
    }

    fn holds_manager_lease(&self) -> bool {
        let lease = std::time::Duration::from_millis(
            self.core.settings.raft_timing.election_timeout_max_ms,
        );
        super::write_gate::check_lease(&self.core, lease).is_ok()
    }

    fn primary_open_reports(
        &self,
    ) -> std::collections::BTreeMap<NodeId, quorix_http::cluster_service::PrimaryOpenReport> {
        self.core.primary_open_reports()
    }

    fn primary_open_watch(&self) -> Option<tokio::sync::watch::Receiver<u64>> {
        Some(self.core.primary_open_watch())
    }

    fn coordination(&self) -> Option<quorix_http::cluster_service::Coordination> {
        let state = self.core.state();
        let mut voters: Vec<NodeId> = self
            .core
            .voters()
            .iter()
            .filter_map(|raft_id| state.node_by_raft_id(*raft_id).map(|node| node.id.clone()))
            .collect();
        if self.core.voters().contains(&self.core.raft_id) && !voters.contains(&self.core.node_id) {
            voters.push(self.core.node_id.clone());
        }
        voters.sort();
        Some(quorix_http::cluster_service::Coordination {
            term: self.core.metrics().current_term,
            voters,
        })
    }

    fn is_clustered(&self) -> bool {
        true
    }

    fn is_node_call(&self, marker: Option<&str>) -> bool {
        is_node_call(&self.core, marker)
    }

    fn node_http(
        &self,
        node: &NodeId,
        request: NodeHttpRequest,
    ) -> BoxFuture<'_, QuorixResult<NodeHttpResponse>> {
        let node = node.clone();
        Box::pin(async move {
            call_node_http(&self.core, &node, request)
                .await
                .map_err(|err| call_error(&err))
        })
    }

    fn verify_repository_node(
        &self,
        node: &NodeId,
        repository: &str,
        seed: &str,
        settings_json: Option<&str>,
    ) -> BoxFuture<'_, QuorixResult<()>> {
        let node = node.clone();
        let req = RepoVerifyRequest {
            repository: repository.to_owned(),
            seed: seed.to_owned(),
            settings_json: settings_json.map(str::to_owned),
        };
        Box::pin(async move {
            let body = encode(&req)?;
            let _ = call_collect(
                &self.core.network,
                &node,
                CallSpec {
                    class: CallClass::Control,
                    method: METHOD_REPO_VERIFY,
                    header: Vec::new(),
                    body,
                    timeout: std::time::Duration::from_secs(30),
                },
                MAX_CONTROL_ANSWER,
            )
            .await
            .map_err(|err| {
                if err.is_unsupported_method(METHOD_REPO_VERIFY) {
                    QuorixError::IllegalArgument {
                        reason: format!("node [{node}] does not support repository verification"),
                    }
                } else {
                    call_error(&err)
                }
            })?;
            Ok(())
        })
    }

    fn convert_shards(
        &self,
        index: &str,
        on_progress: quorix_http::cluster_service::ConvertProgress,
    ) -> BoxFuture<'_, QuorixResult<bool>> {
        let Some(hook) = self.core.convert_hook.get() else {
            return Box::pin(std::future::ready(Err(QuorixError::ServiceUnavailable {
                reason: "shard conversion coordinator is not ready yet".to_owned(),
            })));
        };
        hook(index.to_owned(), on_progress)
    }

    fn local_disk_volumes(&self) -> Option<Vec<quorix_common::VolumeDiskSpace>> {
        self.core.cached_disk_volumes()
    }

    fn shard_history(
        &self,
        node: &NodeId,
        index_uuid: quorix_common::IndexUuid,
        index_name: &str,
        shard: u32,
        timeout: std::time::Duration,
    ) -> BoxFuture<'_, QuorixResult<quorix_http::cluster_service::ShardHistoryInfo>> {
        let node = node.clone();
        let req = ShardHistoryRequest {
            index_uuid,
            index_name: index_name.to_owned(),
            shard,
        };
        Box::pin(async move {
            let body = encode(&req)?;
            let answer = call_collect(
                &self.core.network,
                &node,
                CallSpec {
                    class: CallClass::Control,
                    method: METHOD_SHARD_HISTORY,
                    header: Vec::new(),
                    body,
                    timeout,
                },
                MAX_CONTROL_ANSWER,
            )
            .await
            .map_err(|err| call_error(&err))?;
            let reply: ShardHistoryReply = decode(&answer).map_err(|err| call_error(&err))?;
            Ok(quorix_http::cluster_service::ShardHistoryInfo {
                has_data: reply.has_data,
                is_open: reply.is_open,
                history_id: reply.history_id,
            })
        })
    }

    fn shard_history_blocking(
        &self,
        node: &NodeId,
        index_uuid: quorix_common::IndexUuid,
        index_name: &str,
        shard: u32,
        timeout: std::time::Duration,
    ) -> QuorixResult<quorix_http::cluster_service::ShardHistoryInfo> {
        let Some(runtime) = &self.runtime else {
            return Err(QuorixError::ServiceUnavailable {
                reason: "the node has no runtime for shard history probes".to_owned(),
            });
        };
        let call = self.shard_history(node, index_uuid, index_name, shard, timeout);
        if tokio::runtime::Handle::try_current().is_ok() {
            tokio::task::block_in_place(|| runtime.block_on(call))
        } else {
            runtime.block_on(call)
        }
    }

    fn job_http(
        &self,
        node: Option<&NodeId>,
        request: NodeHttpRequest,
    ) -> QuorixResult<NodeHttpResponse> {
        let Some(runtime) = &self.runtime else {
            return Err(QuorixError::ServiceUnavailable {
                reason: "the node has no runtime for the request of a job".to_owned(),
            });
        };
        let call = async {
            match node {
                Some(node) => call_node_http(&self.core, node, request).await,
                None => {
                    let Some(local) = self.core.local_http.get() else {
                        return Err(NodeCallError::new(
                            503,
                            "node_not_connected_exception",
                            "the HTTP server of the node is not ready",
                            false,
                        ));
                    };
                    local
                        .run_routed(&request)
                        .await
                        .map_err(|err| NodeCallError::from_quorix(&err, true))
                }
            }
        };
        // Works from a thread of the blocking pool and from a plain thread.
        tokio::task::block_in_place(|| runtime.block_on(call)).map_err(|err| call_error(&err))
    }
}

/// Registers the handler for [`METHOD_REPO_VERIFY`] on `core`.
pub fn register_repo_verify(core: &Arc<ClusterCore>, engine: Arc<quorix_http::SingleNodeEngine>) {
    struct Handler {
        core: Arc<ClusterCore>,
        engine: Arc<quorix_http::SingleNodeEngine>,
    }

    impl super::core::NodeCallHandler for Handler {
        fn handle(
            &self,
            call: quorix_transport::NodeCallContext,
        ) -> BoxFuture<'_, Result<(), NodeCallError>> {
            Box::pin(async move {
                let bytes = call.body.collect(MAX_CONTROL_ANSWER).await?;
                let req: RepoVerifyRequest = decode(&bytes)?;
                let local = self.core.describe();
                let snap = self.engine.snapshot_engine();
                let res = match req.settings_json {
                    Some(json) => {
                        snap.verify_repository_settings_node(
                            &req.repository,
                            json.as_bytes(),
                            &req.seed,
                            local.id.as_str(),
                            &local.name,
                        )
                        .await
                    }
                    None => {
                        snap.verify_repository_node(
                            &req.repository,
                            &req.seed,
                            local.id.as_str(),
                            &local.name,
                        )
                        .await
                    }
                };
                if let Err(err) = res {
                    return Err(NodeCallError::new(
                        err.status_code(),
                        err.error_type(),
                        err.to_string(),
                        false,
                    ));
                }
                respond_bytes(&call.respond, b"").await
            })
        }
    }

    core.methods.register(
        METHOD_REPO_VERIFY,
        Arc::new(Handler {
            core: Arc::clone(core),
            engine,
        }),
    );
}

/// Registers the handler for [`METHOD_SHARD_HISTORY`] on `core`.
pub fn register_shard_history(core: &Arc<ClusterCore>, engine: Arc<quorix_http::SingleNodeEngine>) {
    struct Handler {
        engine: Arc<quorix_http::SingleNodeEngine>,
    }

    impl super::core::NodeCallHandler for Handler {
        fn handle(
            &self,
            call: quorix_transport::NodeCallContext,
        ) -> BoxFuture<'_, Result<(), NodeCallError>> {
            Box::pin(async move {
                let bytes = call.body.collect(MAX_CONTROL_ANSWER).await?;
                let req: ShardHistoryRequest = decode(&bytes)?;
                let info = self
                    .engine
                    .local_shard_history_info(req.index_uuid, &req.index_name, req.shard)
                    .map_err(|err| {
                        NodeCallError::new(
                            err.status_code(),
                            err.error_type(),
                            err.to_string(),
                            false,
                        )
                    })?;
                let body = encode(&ShardHistoryReply {
                    has_data: info.has_data,
                    is_open: info.is_open,
                    history_id: info.history_id,
                })
                .map_err(|err| NodeCallError::from_quorix(&err, false))?;
                respond_bytes(&call.respond, &body).await
            })
        }
    }

    core.methods
        .register(METHOD_SHARD_HISTORY, Arc::new(Handler { engine }));
}

/// Wires this node's live unopened-primary and shard-size checks into `core` so ping replies carry them.
pub fn register_open_report(core: &Arc<ClusterCore>, engine: Arc<quorix_http::SingleNodeEngine>) {
    let open_engine = Arc::clone(&engine);
    let _ = core
        .local_unopened_hook
        .set(Arc::new(move || open_engine.unopened_primaries()));
    let _ = core.local_shard_sizes_hook.set(Arc::new(move || {
        engine
            .local_shard_sizes()
            .into_iter()
            .map(|(index_uuid, shard, bytes)| super::wire::ShardSizeEntry {
                index_uuid,
                shard,
                bytes,
            })
            .collect()
    }));
    let _ = core.local_open_report();
}
