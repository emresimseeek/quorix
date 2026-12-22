//! Drop-in [`quorix_common::MetadataStore`] implementation backed by OpenRaft 0.10.2 and
//! lock-free [`ArcSwap<ClusterState>`].
//!
//! Includes [`LocalClusterNetworkFactory`], an in-process [`RaftNetworkFactory`] used by
//! multi-node integration tests without requiring real sockets.

use std::collections::BTreeMap;
use std::fmt;
use std::future::Future;
use std::io::{self, Cursor};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use arc_swap::ArcSwap;
use openraft::error::{
    ClientWriteError, RPCError, RaftError, ReplicationClosed, StreamingError, Unreachable,
};
use openraft::network::{RPCOption, RaftNetworkFactory, RaftNetworkV2};
use openraft::raft::{
    AppendEntriesRequest, AppendResult, SnapshotResponse, TransferLeaderRequest,
    TransferLeaderResponse, VoteRequest, VoteResponse,
};
use openraft::type_config::alias::{SnapshotOf, VoteOf};
use openraft::type_config::async_runtime::WatchReceiver;
use openraft::{Config, OptionalSend, Raft};
use quorix_common::{
    ApplyOutcome, BoxFuture, ClusterState, ClusterStateDelta, IndexUuid, MetadataStore,
    QuorixError, QuorixResult,
};
use quorix_storage::StorageIo;
use tokio::sync::{Mutex, RwLock, watch};

use crate::cow_state::{CLUSTER_STATE_DELTA_OP, RaftDeltaReply, SET_CLUSTER_VERSION_OP};
use crate::liveness::NodeRoleSet;
use crate::log_storage::QuorixRaftLogStorage;
use crate::mapping_barrier::MappingVersionBarrier;
use crate::mapping_delta::{CanonicalPutMappingDelta, PutMappingBatchResult};
use crate::secrets::{EncryptedSecretEnvelope, KeyEncryptionProvider, ZeroizingSecret};
use crate::secrets_store::{SecretRotateDekCommand, SecretStoreReply, filter_secrets_for_role};
use crate::snapshot_stream::SnapshotStreamStats;
use crate::state_machine::{QuorixRaftStateMachine, now_unix_ms};
use crate::types::{QuorixRaftNode, QuorixRaftTypeConfig, RaftCommand};

/// Concrete OpenRaft node handle type for a given [`StorageIo`] backend.
pub type QuorixRaftHandle<S> = Raft<QuorixRaftTypeConfig, QuorixRaftStateMachine<S>>;

/// OpenRaft-backed drop-in replacement for [`quorix_common::LocalWalMetadataStore`].
///
/// Readers call [`MetadataStore::current_state`] lock-free via `ArcSwap::load_full()` with no
/// guards held across `.await` points.
pub struct OpenRaftMetadataStore<S: StorageIo> {
    raft: QuorixRaftHandle<S>,
    state: Arc<ArcSwap<ClusterState>>,
    secrets: Arc<ArcSwap<BTreeMap<String, EncryptedSecretEnvelope>>>,
    security_epoch_rx: watch::Receiver<u64>,
    mapping_barrier: MappingVersionBarrier,
    last_leader_contact_ms: Arc<AtomicU64>,
    last_snapshot_stats: Arc<Mutex<Option<SnapshotStreamStats>>>,
    node_id: u64,
}

impl<S: StorageIo> fmt::Debug for OpenRaftMetadataStore<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let snapshot = self.state.load_full();
        f.debug_struct("OpenRaftMetadataStore")
            .field("node_id", &self.node_id)
            .field("cluster_name", &snapshot.cluster_name)
            .field("state_version", &snapshot.state_version)
            .field("cluster_version", &snapshot.cluster_version)
            .field("security_epoch", &snapshot.security_epoch)
            .field("index_count", &snapshot.index_count())
            .field(
                "last_leader_contact_ms",
                &self.last_leader_contact_ms.load(Ordering::Acquire),
            )
            .finish()
    }
}

impl<S: StorageIo> OpenRaftMetadataStore<S> {
    /// Wraps an already-constructed [`Raft`] handle and its backing [`QuorixRaftStateMachine`].
    #[must_use]
    pub fn from_parts(
        raft: QuorixRaftHandle<S>,
        state_machine: &QuorixRaftStateMachine<S>,
        node_id: u64,
    ) -> Self {
        Self {
            raft,
            state: state_machine.state_handle(),
            secrets: state_machine.secrets_handle(),
            security_epoch_rx: state_machine.subscribe_security_epoch(),
            mapping_barrier: state_machine.mapping_barrier(),
            last_leader_contact_ms: state_machine.leader_contact_handle(),
            last_snapshot_stats: state_machine.snapshot_stats_handle(),
            node_id,
        }
    }

    /// Opens durable log + state machine storage under `dir`, constructs an OpenRaft node, and
    /// returns an [`OpenRaftMetadataStore`].
    pub async fn open<N>(
        storage: Arc<S>,
        dir: PathBuf,
        node_id: u64,
        cluster_uuid: IndexUuid,
        cluster_name: impl Into<String>,
        config: Arc<Config>,
        network: N,
    ) -> io::Result<Self>
    where
        N: RaftNetworkFactory<QuorixRaftTypeConfig>,
        N::Network:
            openraft::network::NetSnapshot<QuorixRaftTypeConfig, SnapshotData = Cursor<Vec<u8>>>,
    {
        let log_store = QuorixRaftLogStorage::open(Arc::clone(&storage), dir.clone()).await?;
        // Replicated Raft state machines must apply deltas deterministically across all nodes,
        // so `local_node_id` is `None` (shard placement belongs in explicit `ShardRouting` entries).
        let sm = QuorixRaftStateMachine::open_with_cluster(
            storage,
            dir,
            cluster_uuid,
            cluster_name,
            None,
        )
        .await?;
        let state = sm.state_handle();
        let secrets = sm.secrets_handle();
        let security_epoch_rx = sm.subscribe_security_epoch();
        let mapping_barrier = sm.mapping_barrier();
        let last_leader_contact_ms = sm.leader_contact_handle();
        let last_snapshot_stats = sm.snapshot_stats_handle();

        let raft = Raft::new(node_id, config, network, log_store, sm)
            .await
            .map_err(|err| io::Error::other(format!("failed to start OpenRaft node: {err}")))?;

        Ok(Self {
            raft,
            state,
            secrets,
            security_epoch_rx,
            mapping_barrier,
            last_leader_contact_ms,
            last_snapshot_stats,
            node_id,
        })
    }

    /// Returns the logical Raft node ID.
    #[must_use]
    pub const fn node_id(&self) -> u64 {
        self.node_id
    }

    /// Returns the underlying OpenRaft handle.
    #[must_use]
    pub fn raft(&self) -> &QuorixRaftHandle<S> {
        &self.raft
    }

    /// Returns the shared atomic handle for leader-contact timestamps.
    #[must_use]
    pub fn leader_contact_handle(&self) -> Arc<AtomicU64> {
        Arc::clone(&self.last_leader_contact_ms)
    }

    /// Records fresh leader contact (for example, on heartbeat receipt).
    pub fn touch_leader_contact(&self) {
        self.last_leader_contact_ms
            .store(now_unix_ms(), Ordering::Release);
    }

    /// Returns the per-index Plane 2 `mapping_version` barrier handle.
    #[must_use]
    pub fn mapping_barrier(&self) -> &MappingVersionBarrier {
        &self.mapping_barrier
    }

    /// Waits cleanly (zero busy-polling) until the local replica commits at least
    /// `required_version` for `index_name`, returning the observed `mapping_version`.
    pub async fn wait_for_mapping_version(
        &self,
        index_name: &str,
        required_version: u64,
        timeout: Duration,
    ) -> QuorixResult<u64> {
        self.mapping_barrier
            .wait_for_version(index_name, required_version, timeout)
            .await
    }

    /// Submits a canonical doc-group-atomic [`CanonicalPutMappingDelta`] through OpenRaft
    /// consensus and returns the deterministic per-group apply outcomes.
    pub async fn apply_mapping_groups(
        &self,
        delta: CanonicalPutMappingDelta,
    ) -> QuorixResult<PutMappingBatchResult> {
        let index_name = delta.index_name.clone();
        let cmd = RaftCommand::PutMappingGroups(delta);
        let resp = self.write_command(cmd).await?;
        let bytes = resp.data.value.ok_or_else(|| QuorixError::Internal {
            reason: "missing PutMappingBatchResult payload in client_write response".to_owned(),
            caused_by: None,
        })?;
        let reply: Result<PutMappingBatchResult, String> =
            serde_json::from_slice(&bytes).map_err(|err| QuorixError::Internal {
                reason: format!("invalid PutMappingBatchResult response payload: {err}"),
                caused_by: None,
            })?;
        reply.map_err(|reason| {
            if reason.contains("not found") {
                QuorixError::IndexNotFound {
                    index: index_name,
                    index_uuid: None,
                }
            } else {
                QuorixError::IllegalArgument { reason }
            }
        })
    }

    /// Replicates a rolling-upgrade `cluster_version` update through OpenRaft consensus.
    pub fn set_cluster_version(&self, cluster_version: u32) -> BoxFuture<'_, QuorixResult<u64>> {
        Box::pin(async move {
            let payload =
                serde_json::to_vec(&cluster_version).map_err(|err| QuorixError::Internal {
                    reason: format!("failed to encode cluster_version: {err}"),
                    caused_by: None,
                })?;
            let cmd = RaftCommand::RawMetadata {
                op: SET_CLUSTER_VERSION_OP.to_owned(),
                payload,
            };
            let resp = self.write_command(cmd).await?;
            let bytes = resp.data.value.ok_or_else(|| QuorixError::Internal {
                reason: "missing state_version response for set_cluster_version".to_owned(),
                caused_by: None,
            })?;
            serde_json::from_slice(&bytes).map_err(|err| QuorixError::Internal {
                reason: format!("invalid state_version response payload: {err}"),
                caused_by: None,
            })
        })
    }

    /// Returns the most recent streaming snapshot statistics observed on this node.
    pub async fn last_snapshot_stats(&self) -> Option<SnapshotStreamStats> {
        *self.last_snapshot_stats.lock().await
    }

    /// Triggers an immediate Raft state-machine snapshot on this node.
    pub async fn trigger_snapshot(&self) -> QuorixResult<()> {
        self.raft
            .trigger()
            .snapshot()
            .await
            .map_err(|err| QuorixError::Internal {
                reason: format!("failed to trigger Raft snapshot: {err}"),
                caused_by: None,
            })
    }

    /// Commits a ciphertext-only [`EncryptedSecretEnvelope`] through OpenRaft consensus.
    ///
    /// Plaintext secret bytes never cross this boundary.
    pub async fn put_secret_envelope(
        &self,
        envelope: EncryptedSecretEnvelope,
    ) -> QuorixResult<u64> {
        envelope.validate()?;
        let resp = self
            .write_command(RaftCommand::PutSecretEnvelope(envelope))
            .await?;
        let reply = decode_secret_reply(resp.data.value)?;
        match reply {
            SecretStoreReply::Ok { version, .. } => Ok(version),
            SecretStoreReply::Err(reason) => Err(QuorixError::IllegalArgument { reason }),
        }
    }

    /// Re-wraps **only** the 32-byte DEK of `secret_name` under `kms.active_kek_id()` without
    /// decrypting or re-encrypting the secret payload ciphertext, then replicates the rotation
    /// through OpenRaft consensus.
    pub async fn rotate_secret_dek(
        &self,
        secret_name: &str,
        kms: &dyn KeyEncryptionProvider,
    ) -> QuorixResult<EncryptedSecretEnvelope> {
        let current = {
            let guard = self.secrets.load();
            guard
                .get(secret_name)
                .cloned()
                .ok_or_else(|| QuorixError::ResourceNotFound {
                    resource_type: "secret".to_owned(),
                    resource_id: secret_name.to_owned(),
                    reason: format!("secret [{secret_name}] not found"),
                })?
        };
        let rotated = current.rotate_kek(None, kms)?;
        let cmd = SecretRotateDekCommand {
            secret_name: current.secret_name,
            expected_version: Some(current.version),
            new_kek_id: rotated.kek_id,
            new_wrapped_dek: rotated.wrapped_dek,
        };
        let resp = self
            .write_command(RaftCommand::RotateSecretDek(cmd))
            .await?;
        let reply = decode_secret_reply(resp.data.value)?;
        match reply {
            SecretStoreReply::Ok {
                envelope: Some(env),
                ..
            } => Ok(env),
            SecretStoreReply::Ok { envelope: None, .. } => Err(QuorixError::Internal {
                reason: "missing rotated envelope in RotateSecretDek response".to_owned(),
                caused_by: None,
            }),
            SecretStoreReply::Err(reason) => Err(QuorixError::IllegalArgument { reason }),
        }
    }

    /// Deletes a secret envelope by name through OpenRaft consensus.
    pub async fn delete_secret(&self, secret_name: &str) -> QuorixResult<bool> {
        let resp = self
            .write_command(RaftCommand::DeleteSecret {
                secret_name: secret_name.to_owned(),
            })
            .await?;
        let reply = decode_secret_reply(resp.data.value)?;
        match reply {
            SecretStoreReply::Ok { existed, .. } => Ok(existed),
            SecretStoreReply::Err(reason) => Err(QuorixError::IllegalArgument { reason }),
        }
    }

    /// Returns **only** the secret envelopes whose `allowed_roles` intersect `caller_roles`.
    ///
    /// Secrets scoped to other node roles are never returned to unauthorized callers.
    #[must_use]
    pub fn list_secrets_for_role(&self, caller_roles: NodeRoleSet) -> Vec<EncryptedSecretEnvelope> {
        let guard = self.secrets.load();
        filter_secrets_for_role(&guard, caller_roles)
    }

    /// Returns a single secret envelope if it exists and `caller_roles` is authorized.
    pub fn get_secret_envelope_for_role(
        &self,
        secret_name: &str,
        caller_roles: NodeRoleSet,
    ) -> QuorixResult<EncryptedSecretEnvelope> {
        let guard = self.secrets.load();
        let envelope =
            guard
                .get(secret_name)
                .cloned()
                .ok_or_else(|| QuorixError::ResourceNotFound {
                    resource_type: "secret".to_owned(),
                    resource_id: secret_name.to_owned(),
                    reason: format!("secret [{secret_name}] not found"),
                })?;
        if !envelope.allowed_roles.allows_node(caller_roles) {
            return Err(QuorixError::Forbidden {
                reason: format!(
                    "caller roles are not authorized to access secret [{secret_name}] (allowed: {})",
                    envelope.allowed_roles
                ),
            });
        }
        Ok(envelope)
    }

    /// Enforces role-scoped access **before** unwrapping the DEK, then decrypts `secret_name`.
    ///
    /// Returns [`QuorixError::Forbidden`] for unauthorized node roles or tampered envelopes.
    pub fn decrypt_secret_for_role(
        &self,
        secret_name: &str,
        caller_roles: NodeRoleSet,
        kms: &dyn KeyEncryptionProvider,
    ) -> QuorixResult<ZeroizingSecret> {
        let envelope = self.get_secret_envelope_for_role(secret_name, caller_roles)?;
        envelope.decrypt(caller_roles, kms)
    }

    async fn write_command(
        &self,
        cmd: RaftCommand,
    ) -> QuorixResult<openraft::raft::ClientWriteResponse<QuorixRaftTypeConfig>> {
        match self.raft.client_write(cmd).await {
            Ok(resp) => {
                self.touch_leader_contact();
                Ok(resp)
            }
            Err(RaftError::APIError(ClientWriteError::ForwardToLeader(fwd))) => {
                let leader_info = match (&fwd.leader_id, &fwd.leader_node) {
                    (Some(id), Some(node)) => {
                        format!("leader_id={id}, control_addr={}", node.control_addr)
                    }
                    (Some(id), None) => format!("leader_id={id}"),
                    (None, _) => "leader unknown".to_owned(),
                };
                Err(QuorixError::ServiceUnavailable {
                    reason: format!(
                        "node {} is not Raft leader; forward write to leader ({leader_info})",
                        self.node_id
                    ),
                })
            }
            Err(err) => Err(QuorixError::ServiceUnavailable {
                reason: format!(
                    "OpenRaft client_write failed on node {}: {err}",
                    self.node_id
                ),
            }),
        }
    }
}

impl<S: StorageIo> MetadataStore for OpenRaftMetadataStore<S> {
    fn current_state(&self) -> Arc<ClusterState> {
        self.state.load_full()
    }

    fn last_leader_contact_ms(&self) -> u64 {
        let metrics = self.raft.metrics().borrow_watched().clone();
        if metrics.current_leader == Some(self.node_id) {
            self.touch_leader_contact();
        }
        self.last_leader_contact_ms.load(Ordering::Acquire)
    }

    fn wait_for_security_epoch(
        &self,
        epoch: u64,
        timeout: Duration,
    ) -> BoxFuture<'_, QuorixResult<()>> {
        let current_epoch = self.state.load_full().security_epoch;
        if current_epoch >= epoch {
            return Box::pin(std::future::ready(Ok(())));
        }
        if timeout.is_zero() {
            return Box::pin(std::future::ready(Err(epoch_timeout_error(
                epoch,
                current_epoch,
                timeout,
            ))));
        }

        let mut rx = self.security_epoch_rx.clone();
        let state = Arc::clone(&self.state);
        Box::pin(async move {
            let wait_res = tokio::time::timeout(timeout, rx.wait_for(|&e| e >= epoch)).await;
            match wait_res {
                Ok(Ok(_)) => Ok(()),
                Ok(Err(_)) => Err(QuorixError::ServiceUnavailable {
                    reason: "Raft metadata store shut down while waiting for security_epoch"
                        .to_owned(),
                }),
                Err(_) => {
                    let latest = state.load_full().security_epoch;
                    if latest >= epoch {
                        Ok(())
                    } else {
                        Err(epoch_timeout_error(epoch, latest, timeout))
                    }
                }
            }
        })
    }

    fn apply_delta(&self, delta: ClusterStateDelta) -> BoxFuture<'_, QuorixResult<ApplyOutcome>> {
        Box::pin(async move {
            let payload = serde_json::to_vec(&delta).map_err(|err| QuorixError::Internal {
                reason: format!("failed to serialize ClusterStateDelta: {err}"),
                caused_by: None,
            })?;
            let cmd = RaftCommand::RawMetadata {
                op: CLUSTER_STATE_DELTA_OP.to_owned(),
                payload,
            };
            let resp = self.write_command(cmd).await?;
            let reply_bytes = resp.data.value.ok_or_else(|| QuorixError::Internal {
                reason: "missing RaftDeltaReply payload in client_write response".to_owned(),
                caused_by: None,
            })?;
            let reply: RaftDeltaReply =
                serde_json::from_slice(&reply_bytes).map_err(|err| QuorixError::Internal {
                    reason: format!("invalid RaftDeltaReply payload: {err}"),
                    caused_by: None,
                })?;
            reply.into_result()
        })
    }
}

fn epoch_timeout_error(target_epoch: u64, current_epoch: u64, timeout: Duration) -> QuorixError {
    QuorixError::ServiceUnavailable {
        reason: format!(
            "timed out after {timeout:?} waiting for security_epoch {target_epoch} (current: {current_epoch})"
        ),
    }
}

struct LocalPeer<S: StorageIo> {
    raft: QuorixRaftHandle<S>,
    leader_contact_ms: Arc<AtomicU64>,
}

impl<S: StorageIo> Clone for LocalPeer<S> {
    fn clone(&self) -> Self {
        Self {
            raft: self.raft.clone(),
            leader_contact_ms: Arc::clone(&self.leader_contact_ms),
        }
    }
}

/// Shared in-process RPC router connecting multiple [`OpenRaftMetadataStore`] nodes for tests.
pub struct LocalClusterRouter<S: StorageIo> {
    peers: Arc<RwLock<BTreeMap<u64, LocalPeer<S>>>>,
}

impl<S: StorageIo> Clone for LocalClusterRouter<S> {
    fn clone(&self) -> Self {
        Self {
            peers: Arc::clone(&self.peers),
        }
    }
}

impl<S: StorageIo> Default for LocalClusterRouter<S> {
    fn default() -> Self {
        Self {
            peers: Arc::new(RwLock::new(BTreeMap::new())),
        }
    }
}

impl<S: StorageIo> LocalClusterRouter<S> {
    /// Creates an empty in-process Raft router.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers a node's [`Raft`] handle and leader-contact timestamp tracker.
    pub async fn register(
        &self,
        node_id: u64,
        raft: QuorixRaftHandle<S>,
        leader_contact_ms: Arc<AtomicU64>,
    ) {
        self.peers.write().await.insert(
            node_id,
            LocalPeer {
                raft,
                leader_contact_ms,
            },
        );
    }

    /// Removes a node from the router (useful for simulating restarts or partitions).
    pub async fn unregister(&self, node_id: u64) {
        self.peers.write().await.remove(&node_id);
    }

    /// Creates a [`LocalClusterNetworkFactory`] bound to this router.
    #[must_use]
    pub fn factory(&self) -> LocalClusterNetworkFactory<S> {
        LocalClusterNetworkFactory {
            router: self.clone(),
        }
    }

    async fn peer(&self, target: u64) -> Option<LocalPeer<S>> {
        self.peers.read().await.get(&target).cloned()
    }
}

/// In-process [`RaftNetworkFactory`] routing Raft RPCs through a [`LocalClusterRouter`].
pub struct LocalClusterNetworkFactory<S: StorageIo> {
    router: LocalClusterRouter<S>,
}

impl<S: StorageIo> Clone for LocalClusterNetworkFactory<S> {
    fn clone(&self) -> Self {
        Self {
            router: self.router.clone(),
        }
    }
}

impl<S: StorageIo> RaftNetworkFactory<QuorixRaftTypeConfig> for LocalClusterNetworkFactory<S> {
    type Network = LocalClusterNetwork<S>;

    async fn new_client(&mut self, target: u64, _node: &QuorixRaftNode) -> Self::Network {
        LocalClusterNetwork {
            router: self.router.clone(),
            target,
        }
    }
}

/// Single-target in-process [`RaftNetworkV2`] client.
pub struct LocalClusterNetwork<S: StorageIo> {
    router: LocalClusterRouter<S>,
    target: u64,
}

impl<S: StorageIo> RaftNetworkV2<QuorixRaftTypeConfig> for LocalClusterNetwork<S> {
    type SnapshotData = Cursor<Vec<u8>>;

    async fn append_entries(
        &mut self,
        rpc: AppendEntriesRequest<QuorixRaftTypeConfig>,
        _option: RPCOption,
    ) -> Result<AppendResult<QuorixRaftTypeConfig>, RPCError<QuorixRaftTypeConfig>> {
        let peer = self.router.peer(self.target).await.ok_or_else(|| {
            RPCError::Unreachable(Unreachable::new(&io::Error::new(
                io::ErrorKind::NotConnected,
                format!("peer {} not registered in LocalClusterRouter", self.target),
            )))
        })?;
        peer.leader_contact_ms
            .store(now_unix_ms(), Ordering::Release);
        peer.raft
            .append_entries(rpc)
            .await
            .map_err(|err| RPCError::Unreachable(Unreachable::new(&err)))
    }

    async fn vote(
        &mut self,
        rpc: VoteRequest<QuorixRaftTypeConfig>,
        _option: RPCOption,
    ) -> Result<VoteResponse<QuorixRaftTypeConfig>, RPCError<QuorixRaftTypeConfig>> {
        let peer = self.router.peer(self.target).await.ok_or_else(|| {
            RPCError::Unreachable(Unreachable::new(&io::Error::new(
                io::ErrorKind::NotConnected,
                format!("peer {} not registered in LocalClusterRouter", self.target),
            )))
        })?;
        peer.raft
            .vote(rpc)
            .await
            .map_err(|err| RPCError::Unreachable(Unreachable::new(&err)))
    }

    async fn pre_vote(
        &mut self,
        rpc: VoteRequest<QuorixRaftTypeConfig>,
        _option: RPCOption,
    ) -> Result<VoteResponse<QuorixRaftTypeConfig>, RPCError<QuorixRaftTypeConfig>> {
        let peer = self.router.peer(self.target).await.ok_or_else(|| {
            RPCError::Unreachable(Unreachable::new(&io::Error::new(
                io::ErrorKind::NotConnected,
                format!("peer {} not registered in LocalClusterRouter", self.target),
            )))
        })?;
        peer.raft
            .pre_vote(rpc)
            .await
            .map_err(|err| RPCError::Unreachable(Unreachable::new(&err)))
    }

    async fn transfer_leader(
        &mut self,
        req: TransferLeaderRequest<QuorixRaftTypeConfig>,
        _option: RPCOption,
    ) -> Result<TransferLeaderResponse<QuorixRaftTypeConfig>, RPCError<QuorixRaftTypeConfig>> {
        let peer = self.router.peer(self.target).await.ok_or_else(|| {
            RPCError::Unreachable(Unreachable::new(&io::Error::new(
                io::ErrorKind::NotConnected,
                format!("peer {} not registered in LocalClusterRouter", self.target),
            )))
        })?;
        peer.raft
            .handle_transfer_leader(req)
            .await
            .map_err(|err| RPCError::Unreachable(Unreachable::new(&err)))
    }

    async fn full_snapshot(
        &mut self,
        vote: VoteOf<QuorixRaftTypeConfig>,
        snapshot: SnapshotOf<QuorixRaftTypeConfig, Self::SnapshotData>,
        _cancel: impl Future<Output = ReplicationClosed> + OptionalSend + 'static,
        _option: RPCOption,
    ) -> Result<SnapshotResponse<QuorixRaftTypeConfig>, StreamingError<QuorixRaftTypeConfig>> {
        let peer = self.router.peer(self.target).await.ok_or_else(|| {
            StreamingError::Unreachable(Unreachable::new(&io::Error::new(
                io::ErrorKind::NotConnected,
                format!("peer {} not registered in LocalClusterRouter", self.target),
            )))
        })?;
        peer.leader_contact_ms
            .store(now_unix_ms(), Ordering::Release);
        peer.raft
            .install_full_snapshot(vote, snapshot)
            .await
            .map_err(|err| StreamingError::Unreachable(Unreachable::new(&err)))
    }
}

fn decode_secret_reply(value: Option<Vec<u8>>) -> QuorixResult<SecretStoreReply> {
    let bytes = value.ok_or_else(|| QuorixError::Internal {
        reason: "missing SecretStoreReply payload in client_write response".to_owned(),
        caused_by: None,
    })?;
    serde_json::from_slice(&bytes).map_err(|err| QuorixError::Internal {
        reason: format!("invalid SecretStoreReply response payload: {err}"),
        caused_by: None,
    })
}
