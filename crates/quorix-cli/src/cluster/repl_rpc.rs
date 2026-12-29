//! Receives the calls between copies and puts the parts of replication together.

use std::future::Future;
use std::sync::Arc;

use quorix_common::{BoxFuture, ClusterState, NodeId, QuorixResult};
use quorix_http::SingleNodeEngine;
use quorix_http::replication::ReplicationHook;
use quorix_transport::{NodeCallContext, NodeCallError};
use tokio::runtime::Handle;
use tokio::sync::watch;
use tokio::task::JoinHandle;
use tokio::time::Instant;

use super::call_limits::request_limit;
use super::core::{ClusterCore, NodeCallHandler};
use super::engine_port::EnginePort;
use super::promotion::Promoter;
use super::recovery::{RecoveryDriver, RecoveryService, RecoverySettings};
use super::remote_writes::RemoteWrites;
use super::repl_wire::{
    Answer, Fault, METHOD_RECOVERY_FINALIZE, METHOD_RECOVERY_READ, METHOD_RECOVERY_RELEASE,
    METHOD_RECOVERY_START, METHOD_REPLICA_APPLY, METHOD_REPLICA_CHECKPOINTS, METHOD_REPLICA_OPS,
    METHOD_WRITE_OPS, PREFIX_RECOVERY, PREFIX_REPLICA, PREFIX_WRITE, decode_message,
    encode_message, handler_failure,
};
use super::replica::{ReplicaLimits, ReplicaService};
use super::replicator::{ReplicationSettings, Replicator, WriteForwardService};
use super::state_loop::StateListener;
use super::tracker::Trackers;
use super::wire::respond_bytes;

/// Reads a request, runs `handler`, and sends the answer. A replication fault of the handler
/// becomes a fault inside the answer; any other error is an error of the call.
async fn serve<Q, A, F, Fut>(
    call: NodeCallContext,
    limit: usize,
    handler: F,
) -> Result<(), NodeCallError>
where
    Q: prost::Message + Default,
    A: Answer,
    F: FnOnce(Q, Instant, NodeId) -> Fut,
    Fut: Future<Output = QuorixResult<A>>,
{
    let NodeCallContext {
        body,
        respond,
        deadline,
        peer,
        ..
    } = call;
    let bytes = body.collect(limit).await?;
    let request: Q = decode_message(&bytes)?;
    let answer = match handler(request, deadline, peer.node_id).await {
        Ok(answer) => answer,
        Err(err) => match Fault::from_error(&err) {
            Some(fault) => A::faulted(fault),
            None => return Err(handler_failure(&err)),
        },
    };
    respond_bytes(&respond, &encode_message(&answer)).await
}

/// Routes the calls of the families `replica.`, `recovery.` and `write.` to their services.
pub struct ReplicationRpc {
    replica: Arc<ReplicaService>,
    recovery: Arc<RecoveryService>,
    writes: Arc<WriteForwardService>,
}

impl ReplicationRpc {
    /// Creates the router.
    #[must_use]
    pub fn new(
        replica: Arc<ReplicaService>,
        recovery: Arc<RecoveryService>,
        writes: Arc<WriteForwardService>,
    ) -> Arc<Self> {
        Arc::new(Self {
            replica,
            recovery,
            writes,
        })
    }
}

impl NodeCallHandler for ReplicationRpc {
    fn handle(&self, call: NodeCallContext) -> BoxFuture<'_, Result<(), NodeCallError>> {
        Box::pin(async move {
            let limit = request_limit(&call.method, self.replica.core.settings.max_request_body);
            match call.method.as_str() {
                METHOD_REPLICA_APPLY => {
                    serve(call, limit, |q, dl, _| self.replica.apply(q, dl)).await
                }
                METHOD_REPLICA_CHECKPOINTS => {
                    serve(call, limit, |q, dl, _| self.replica.checkpoints(q, dl)).await
                }
                METHOD_REPLICA_OPS => serve(call, limit, |q, dl, _| self.replica.ops(q, dl)).await,
                METHOD_RECOVERY_START => {
                    serve(call, limit, |q, dl, from| async move {
                        self.recovery.start(q, dl, &from).await
                    })
                    .await
                }
                METHOD_RECOVERY_READ => {
                    serve(call, limit, |q, dl, from| async move {
                        self.recovery.read(q, dl, &from).await
                    })
                    .await
                }
                METHOD_RECOVERY_FINALIZE => {
                    serve(call, limit, |q, dl, from| async move {
                        self.recovery.finalize(q, dl, &from).await
                    })
                    .await
                }
                METHOD_RECOVERY_RELEASE => {
                    serve(call, limit, |q, dl, from| async move {
                        self.recovery.release(q, dl, &from).await
                    })
                    .await
                }
                METHOD_WRITE_OPS => {
                    serve(
                        call,
                        limit,
                        |q: super::repl_wire::WriteOpsRequest, dl, _| async move {
                            if self.replica.core.is_shutting_down() {
                                let name = q.index.as_ref().map_or("", |index| index.name.as_str());
                                return Err(super::replicator::not_primary(name));
                            }
                            self.writes.write_ops(q, dl).await
                        },
                    )
                    .await
                }
                other => Err(NodeCallError::unsupported_method(other)),
            }
        })
    }
}

/// All parts of replication of one node.
pub struct Replication {
    /// Trackers of the indices this node is (or may become) primary of.
    pub trackers: Arc<Trackers>,
    /// The hook of the engine.
    pub replicator: Arc<Replicator>,
    /// The promotions.
    pub promoter: Arc<Promoter>,
    /// The copy side.
    pub replica: Arc<ReplicaService>,
    /// The source of recoveries.
    pub recovery_service: Arc<RecoveryService>,
    /// The driver that recovers copies here.
    pub recovery_driver: Arc<RecoveryDriver>,
    /// The service for writes that reach this node as non-primary senders.
    pub writes: Arc<WriteForwardService>,
    engine: Arc<SingleNodeEngine>,
    core: Arc<ClusterCore>,
    runtime: Handle,
}

impl Replication {
    /// Builds the parts. Nothing is registered, installed or started yet.
    #[must_use]
    pub fn build(
        core: Arc<ClusterCore>,
        engine: Arc<SingleNodeEngine>,
        port: Arc<dyn EnginePort>,
        runtime: Handle,
    ) -> Self {
        let trackers = Arc::new(Trackers::new(core.node_id.clone()));
        let settings = ReplicationSettings::for_core(&core);
        let replicator = Replicator::new(
            Arc::clone(&core),
            Arc::clone(&engine),
            Arc::clone(&trackers),
            runtime.clone(),
            settings.clone(),
        );
        let promoter = Promoter::new(
            Arc::clone(&core),
            Arc::clone(&engine),
            Arc::clone(&replicator),
            runtime.clone(),
            settings,
        );
        let replica = ReplicaService::new(
            Arc::clone(&core),
            Arc::clone(&engine),
            ReplicaLimits::default(),
        );
        let recovery_service = RecoveryService::new(
            Arc::clone(&core),
            Arc::clone(&engine),
            Arc::clone(&trackers),
        );
        let recovery_driver = RecoveryDriver::new(
            Arc::clone(&core),
            Arc::clone(&engine),
            port,
            RecoverySettings::default(),
        );
        let writes = WriteForwardService::new(Arc::clone(&engine), Arc::clone(&trackers));
        Self {
            trackers,
            replicator,
            promoter,
            replica,
            recovery_service,
            recovery_driver,
            writes,
            engine,
            core,
            runtime,
        }
    }

    /// Makes the node answer the calls of the families `replica.`, `recovery.` and `write.`.
    pub fn register_calls(&self) {
        let rpc: Arc<dyn NodeCallHandler> = ReplicationRpc::new(
            Arc::clone(&self.replica),
            Arc::clone(&self.recovery_service),
            Arc::clone(&self.writes),
        );
        for prefix in [PREFIX_REPLICA, PREFIX_RECOVERY, PREFIX_WRITE] {
            self.core.methods.register(prefix, Arc::clone(&rpc));
        }
    }

    /// Installs the hook into the engine and starts the driver of recoveries. After this the
    /// writes of this node's primaries are replicated, so call it only when the parts work.
    pub fn start(&self, shutdown: watch::Receiver<bool>) -> QuorixResult<JoinHandle<()>> {
        let hook: Arc<dyn ReplicationHook> = Arc::clone(&self.replicator) as _;
        self.engine.set_replication_hook(hook)?;
        self.engine.set_remote_writer(RemoteWrites::new(
            Arc::clone(&self.core),
            &self.writes,
            self.runtime.clone(),
        ))?;
        Ok(Arc::clone(&self.recovery_driver).spawn(shutdown))
    }
}

impl StateListener for Replication {
    fn state_applied(&self, state: &Arc<ClusterState>) {
        let effects = self.trackers.apply_state(state);
        self.promoter.on_effects(effects);
    }
}
