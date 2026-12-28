//! Drop-in [`quorix_common::MetadataStore`] implementation backed by OpenRaft 0.10.2 and
//! lock-free [`ArcSwap<ClusterState>`].
//!
//! Includes [`LocalClusterRouter`], an in-process [`RaftTransport`] used by multi-node tests: it
//! carries the same encoded messages as a real network, without sockets.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::io::{self, Cursor};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, PoisonError};
use std::time::{Duration, Instant};

use arc_swap::ArcSwap;
use openraft::error::{ClientWriteError, RaftError};
use openraft::impls::ProgressResponder;
use openraft::network::RaftNetworkFactory;
use openraft::type_config::alias::LeaderIdOf;
use openraft::type_config::async_runtime::WatchReceiver;
use openraft::vote::RaftLeaderId;
use openraft::{Config, Raft};
use quorix_common::{
    ApplyOutcome, BoxFuture, ClusterState, ClusterStateDelta, IndexUuid, LeaderStamp,
    MetadataStore, QuorixError, QuorixResult, SPLIT_INDICES_ENABLED,
};
use quorix_storage::StorageIo;
use tokio::sync::{Mutex, RwLock, watch};

use crate::liveness::NodeRoleSet;
use crate::log_storage::QuorixRaftLogStorage;
use crate::mapping_barrier::MappingVersionBarrier;
use crate::mapping_delta::{CanonicalPutMappingDelta, PutMappingBatchResult};
use crate::network::{RaftRpcKind, RaftRpcServer, RaftTransport, TransportNetworkFactory};
use crate::secrets::{EncryptedSecretEnvelope, KeyEncryptionProvider, ZeroizingSecret};
use crate::secrets_store::{SecretRotateDekCommand, SecretStoreReply, filter_secrets_for_role};
use crate::snapshot_stream::SnapshotStreamStats;
use crate::state_codec::{CLUSTER_STATE_DELTA_OP, RaftDeltaReply, SET_CLUSTER_VERSION_OP};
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
    state_version_rx: watch::Receiver<u64>,
    mapping_barrier: MappingVersionBarrier,
    last_leader_contact_ms: Arc<AtomicU64>,
    last_snapshot_stats: Arc<Mutex<Option<SnapshotStreamStats>>>,
    state_machine: QuorixRaftStateMachine<S>,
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
            state_version_rx: state_machine.subscribe_state_version(),
            mapping_barrier: state_machine.mapping_barrier(),
            last_leader_contact_ms: state_machine.leader_contact_handle(),
            last_snapshot_stats: state_machine.snapshot_stats_handle(),
            state_machine: state_machine.clone(),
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
        let sm =
            QuorixRaftStateMachine::open_with_cluster(storage, dir, cluster_uuid, cluster_name)
                .await?;
        let state = sm.state_handle();
        let secrets = sm.secrets_handle();
        let security_epoch_rx = sm.subscribe_security_epoch();
        let state_version_rx = sm.subscribe_state_version();
        let mapping_barrier = sm.mapping_barrier();
        let last_leader_contact_ms = sm.leader_contact_handle();
        let last_snapshot_stats = sm.snapshot_stats_handle();
        let state_machine = sm.clone();

        let raft = Raft::new(node_id, config, network, log_store, sm)
            .await
            .map_err(|err| io::Error::other(format!("failed to start OpenRaft node: {err}")))?;

        Ok(Self {
            raft,
            state,
            secrets,
            security_epoch_rx,
            state_version_rx,
            mapping_barrier,
            last_leader_contact_ms,
            last_snapshot_stats,
            state_machine,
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
            decode_delta_reply(resp.data.value).map(|outcome| outcome.state_version)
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

    /// Writes a snapshot that holds everything this node has applied and drops the log up to it.
    /// After a change that an older build must not read, its start on this data then fails.
    pub async fn seal_applied_state(&self) -> QuorixResult<()> {
        let failed = |err: String| QuorixError::Internal {
            reason: format!("failed to seal the applied state: {err}"),
            caused_by: None,
        };
        // Not from the metrics: they can be behind the state that the caller has seen.
        let target = self.state_machine.applied_index().await;
        let mut metrics = self.raft.metrics();
        loop {
            let held = metrics
                .borrow_watched()
                .snapshot
                .as_ref()
                .map_or(0, |id| id.index);
            if held >= target {
                break;
            }
            // A build that was running may end below the target, so it is asked again.
            self.trigger_snapshot().await?;
            metrics
                .changed()
                .await
                .map_err(|err| failed(err.to_string()))?;
        }
        self.raft
            .trigger()
            .purge_log(target)
            .await
            .map_err(|err| failed(err.to_string()))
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
        self.write_command_with_leader(cmd, None).await
    }

    async fn write_command_with_leader(
        &self,
        cmd: RaftCommand,
        expected_leader: Option<LeaderStamp>,
    ) -> QuorixResult<openraft::raft::ClientWriteResponse<QuorixRaftTypeConfig>> {
        self.write_command_with_leader_until(cmd, expected_leader, None)
            .await
    }

    async fn write_command_with_leader_until(
        &self,
        cmd: RaftCommand,
        expected_leader: Option<LeaderStamp>,
        deadline: Option<Instant>,
    ) -> QuorixResult<openraft::raft::ClientWriteResponse<QuorixRaftTypeConfig>> {
        let custom_outcome = expected_leader.is_some() || deadline.is_some();
        let wait_budget = match deadline {
            Some(limit) => {
                let remaining = limit.saturating_duration_since(Instant::now());
                if remaining.is_zero() {
                    return Err(QuorixError::ServiceUnavailable {
                        reason: format!(
                            "node {} had no remaining deadline before proposing write; its commit status is unknown",
                            self.node_id
                        ),
                    });
                }
                remaining.min(WRITE_DEADLINE)
            }
            None => WRITE_DEADLINE,
        };
        let written = if let Some(stamp) = expected_leader {
            let leader_id =
                LeaderIdOf::<QuorixRaftTypeConfig>::new(stamp.term, stamp.node_id).to_committed();
            let (responder, complete_rx) = ProgressResponder::complete_only();
            match tokio::time::timeout(wait_budget, async {
                if let Err(err) = self
                    .raft
                    .write(cmd)
                    .with_leader(leader_id)
                    .responder(responder)
                    .await
                {
                    return Some(Err(RaftError::Fatal(err)));
                }
                complete_rx
                    .await
                    .ok()
                    .map(|res| res.map_err(RaftError::APIError))
            })
            .await
            {
                Ok(Some(written)) => written,
                Ok(None) => {
                    return Err(QuorixError::ServiceUnavailable {
                        reason: format!(
                            "node {} closed the write response channel; its commit status is unknown",
                            self.node_id
                        ),
                    });
                }
                Err(_) => {
                    let reason = format!(
                        "node {} did not commit the write within {wait_budget:?}; its commit status is unknown",
                        self.node_id
                    );
                    return Err(QuorixError::ServiceUnavailable { reason });
                }
            }
        } else {
            match tokio::time::timeout(wait_budget, self.raft.client_write(cmd)).await {
                Ok(written) => written,
                Err(_) => {
                    let reason = format!(
                        "node {} did not commit the write within {wait_budget:?}; its commit status is unknown",
                        self.node_id
                    );
                    return Err(if custom_outcome {
                        QuorixError::ServiceUnavailable { reason }
                    } else {
                        QuorixError::Timeout { reason }
                    });
                }
            }
        };
        match written {
            Ok(resp) => {
                self.touch_leader_contact();
                Ok(resp)
            }
            // Rejected before anything was appended: safe to send to the leader.
            Err(RaftError::APIError(ClientWriteError::ForwardToLeader(fwd))) => {
                Err(self.not_leader(fwd.leader_id, fwd.leader_node.as_ref()))
            }
            Err(RaftError::APIError(ClientWriteError::LogEntryDiscarded(_))) => {
                Err(QuorixError::ServiceUnavailable {
                    reason: format!(
                        "node {} lost leadership while the write was pending; its commit status is unknown",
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

    /// Maps a failed membership change to a typed error.
    pub(crate) fn membership_error(
        &self,
        err: RaftError<QuorixRaftTypeConfig, ClientWriteError<QuorixRaftTypeConfig>>,
        context: String,
    ) -> QuorixError {
        match err {
            RaftError::APIError(ClientWriteError::ForwardToLeader(fwd)) => {
                self.not_leader(fwd.leader_id, fwd.leader_node.as_ref())
            }
            other => QuorixError::ServiceUnavailable {
                reason: format!("{context}: {other}"),
            },
        }
    }

    fn not_leader(&self, leader_id: Option<u64>, leader: Option<&QuorixRaftNode>) -> QuorixError {
        let reason = match leader_id {
            Some(id) if id != self.node_id => {
                format!(
                    "node {} is not the Raft leader, the leader is node {id}",
                    self.node_id
                )
            }
            _ => format!(
                "node {} is not the Raft leader and none is known",
                self.node_id
            ),
        };
        QuorixError::NotLeader {
            leader_raft_id: leader_id,
            leader_control_addr: leader.map(|n| n.control_addr.clone()),
            reason,
        }
    }

    /// Subscribes to the `state_version` of the applied state.
    #[must_use]
    pub fn subscribe_state_version(&self) -> watch::Receiver<u64> {
        self.state_version_rx.clone()
    }

    /// Applies `delta` through the leader: locally when this node leads, otherwise through
    /// `forwarder`, retrying with a short back-off while no leader is known, until `timeout`.
    ///
    /// Only a rejection before anything was appended ([`QuorixError::NotLeader`]) is retried
    /// for every delta. When the outcome of an attempt is unknown (leadership lost with the
    /// write pending, an unreachable or silent leader), the delta is sent again only if
    /// [`ClusterStateDelta::is_repeat_safe`]; otherwise the error is returned and the caller
    /// has to look at the state.
    pub async fn apply_delta_at_leader(
        &self,
        delta: ClusterStateDelta,
        forwarder: &dyn DeltaForwarder,
        timeout: Duration,
    ) -> QuorixResult<ApplyOutcome> {
        let deadline = Instant::now() + timeout;
        let mut pause = Duration::from_millis(20);
        let mut last: Option<QuorixError> = None;
        loop {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return Err(match last {
                    Some(QuorixError::NotLeader { reason, .. })
                    | Some(QuorixError::ClusterManagerNotDiscovered { reason }) => {
                        QuorixError::ClusterManagerNotDiscovered { reason }
                    }
                    Some(err) => err,
                    None => QuorixError::ClusterManagerNotDiscovered {
                        reason: format!("no cluster manager answered within {timeout:?}"),
                    },
                });
            }
            let attempt = match tokio::time::timeout(
                remaining,
                self.apply_once(&delta, forwarder, deadline),
            )
            .await
            {
                Ok(result) => result,
                Err(_) => Err(QuorixError::Timeout {
                    reason: format!(
                        "applying the cluster state change timed out after {timeout:?}; its outcome is unknown"
                    ),
                }),
            };
            match attempt {
                Ok(outcome) => return Ok(outcome),
                Err(
                    err @ (QuorixError::NotLeader { .. }
                    | QuorixError::ClusterManagerNotDiscovered { .. }),
                ) => {
                    last = Some(err);
                }
                Err(
                    err @ (QuorixError::ServiceUnavailable { .. }
                    | QuorixError::Timeout { .. }
                    | QuorixError::Io { .. }),
                ) if delta.is_repeat_safe() => {
                    last = Some(err);
                }
                Err(err) => return Err(err),
            }
            let nap = pause.min(deadline.saturating_duration_since(Instant::now()));
            tokio::time::sleep(nap).await;
            pause = (pause * 2).min(Duration::from_millis(400));
        }
    }

    async fn apply_once(
        &self,
        delta: &ClusterStateDelta,
        forwarder: &dyn DeltaForwarder,
        deadline: Instant,
    ) -> QuorixResult<ApplyOutcome> {
        match self.apply_delta(delta.clone()).await {
            Err(QuorixError::NotLeader {
                leader_raft_id: Some(leader),
                leader_control_addr,
                ..
            }) if leader != self.node_id => {
                forwarder
                    .forward(
                        leader,
                        leader_control_addr.as_deref(),
                        delta.clone(),
                        deadline,
                    )
                    .await
            }
            other => other,
        }
    }

    /// Commits `delta` directly on this leader, rejecting before append when `expected_leader`
    /// no longer matches RaftCore's current committed `(term, node_id)`.
    pub async fn apply_delta_for_leader(
        &self,
        delta: ClusterStateDelta,
        expected_leader: Option<LeaderStamp>,
    ) -> QuorixResult<ApplyOutcome> {
        self.apply_delta_for_leader_until(delta, expected_leader, None)
            .await
    }

    /// Like [`Self::apply_delta_for_leader`], capping the wait to `deadline` when provided.
    pub async fn apply_delta_for_leader_until(
        &self,
        delta: ClusterStateDelta,
        expected_leader: Option<LeaderStamp>,
        deadline: Option<Instant>,
    ) -> QuorixResult<ApplyOutcome> {
        let max_known = quorix_common::reported_placement_version(SPLIT_INDICES_ENABLED);
        if let Some(version) = delta.required_placement_version()
            && version > max_known
        {
            return Err(QuorixError::IllegalArgument {
                reason: format!("placement version [{version}] is not known to this node"),
            });
        }
        let payload = serde_json::to_vec(&delta).map_err(|err| QuorixError::Internal {
            reason: format!("failed to serialize ClusterStateDelta: {err}"),
            caused_by: None,
        })?;
        let cmd = RaftCommand::RawMetadata {
            op: CLUSTER_STATE_DELTA_OP.to_owned(),
            payload,
        };
        let resp = self
            .write_command_with_leader_until(cmd, expected_leader, deadline)
            .await?;
        decode_delta_reply(resp.data.value)
    }

    /// Commits and waits for an unconditional no-op entry (`SetClusterUuid` with the current
    /// UUID) directly on this leader so any earlier entry proposed in this term is settled
    /// (committed and applied or discarded) before a subsequent writer runs.
    pub async fn leader_fence(&self) -> QuorixResult<()> {
        self.leader_fence_until(None).await
    }

    /// Like [`Self::leader_fence`], capping the wait to `deadline` when provided.
    pub async fn leader_fence_until(&self, deadline: Option<Instant>) -> QuorixResult<()> {
        let cluster_uuid = self.current_state().cluster_uuid;
        if cluster_uuid.is_nil() {
            return Err(QuorixError::ServiceUnavailable {
                reason: "cluster uuid is not initialized; cannot run leader commit fence"
                    .to_owned(),
            });
        }
        let delta = ClusterStateDelta::SetClusterUuid { cluster_uuid };
        let payload = serde_json::to_vec(&delta).map_err(|err| QuorixError::Internal {
            reason: format!("failed to serialize leader fence delta: {err}"),
            caused_by: None,
        })?;
        let cmd = RaftCommand::RawMetadata {
            op: CLUSTER_STATE_DELTA_OP.to_owned(),
            payload,
        };
        let resp = self
            .write_command_with_leader_until(cmd, None, deadline)
            .await?;
        let _ = decode_delta_reply(resp.data.value)?;
        Ok(())
    }

    /// Handles a request of another node to join the Raft group (run on the leader).
    ///
    /// The node is added as a learner; `as_voter` also promotes it after it caught up. A call
    /// on a node that does not lead fails with [`QuorixError::NotLeader`]. Safe to repeat.
    pub async fn handle_join_request(
        &self,
        node: QuorixRaftNode,
        as_voter: bool,
        catchup_timeout: Duration,
    ) -> QuorixResult<()> {
        self.require_leader()?;
        if node.node_id == 0
            || node.rpc_addr.len() > MAX_JOIN_ADDR_LEN
            || node.control_addr.len() > MAX_JOIN_ADDR_LEN
        {
            return Err(QuorixError::IllegalArgument {
                reason: "join request has a zero node id or an address that is too long".to_owned(),
            });
        }
        let raft_id = node.node_id;
        // The catch-up inside the join waits for the new node; bound the whole call.
        let bound = catchup_timeout.saturating_add(Duration::from_secs(2));
        let join = async {
            if as_voter {
                self.join_cluster_manager(raft_id, node, catchup_timeout)
                    .await
                    .map(|_| ())
            } else {
                self.add_learner_only(raft_id, node).await
            }
        };
        tokio::time::timeout(bound, join).await.unwrap_or_else(|_| {
            Err(QuorixError::Timeout {
                reason: format!("node {raft_id} did not catch up within {bound:?}"),
            })
        })
    }

    /// Handles a request to remove a node from the Raft group (run on the leader). Safe to repeat.
    pub async fn handle_remove_request(&self, raft_id: u64) -> QuorixResult<()> {
        self.require_leader()?;
        tokio::time::timeout(WRITE_DEADLINE, self.remove_member(raft_id))
            .await
            .unwrap_or_else(|_| {
                Err(QuorixError::Timeout {
                    reason: format!("removing node {raft_id} did not finish in {WRITE_DEADLINE:?}"),
                })
            })
    }

    fn require_leader(&self) -> QuorixResult<()> {
        let metrics = self.raft.metrics().borrow_watched().clone();
        if metrics.current_leader == Some(self.node_id) {
            return Ok(());
        }
        let leader = metrics.current_leader.and_then(|id| {
            metrics
                .membership_config
                .membership()
                .get_node(&id)
                .cloned()
        });
        Err(self.not_leader(metrics.current_leader, leader.as_ref()))
    }
}

/// Longest a single write waits for its commit (no quorum, partitioned leader).
const WRITE_DEADLINE: Duration = Duration::from_secs(30);
/// Longest address text accepted from a joining node.
const MAX_JOIN_ADDR_LEN: usize = 1_024;

/// Sends a delta to the node that leads the Raft group (supplied by the caller, for example
/// over the node-to-node transport).
pub trait DeltaForwarder: Send + Sync {
    /// Applies `delta` on the leader and returns its outcome. Returns
    /// [`QuorixError::NotLeader`] when the target no longer leads and
    /// [`QuorixError::ServiceUnavailable`] when it cannot be reached.
    fn forward<'a>(
        &'a self,
        leader_raft_id: u64,
        leader_control_addr: Option<&'a str>,
        delta: ClusterStateDelta,
        deadline: Instant,
    ) -> BoxFuture<'a, QuorixResult<ApplyOutcome>>;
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
        Box::pin(self.apply_delta_for_leader(delta, None))
    }

    fn subscribe(&self) -> watch::Receiver<u64> {
        self.state_version_rx.clone()
    }
}

fn decode_delta_reply(value: Option<Vec<u8>>) -> QuorixResult<ApplyOutcome> {
    let bytes = value.ok_or_else(|| QuorixError::Internal {
        reason: "missing RaftDeltaReply payload in client_write response".to_owned(),
        caused_by: None,
    })?;
    let reply: RaftDeltaReply =
        serde_json::from_slice(&bytes).map_err(|err| QuorixError::Internal {
            reason: format!("invalid RaftDeltaReply payload: {err}"),
            caused_by: None,
        })?;
    reply.into_result()
}

fn epoch_timeout_error(target_epoch: u64, current_epoch: u64, timeout: Duration) -> QuorixError {
    QuorixError::ServiceUnavailable {
        reason: format!(
            "timed out after {timeout:?} waiting for security_epoch {target_epoch} (current: {current_epoch})"
        ),
    }
}

/// Links that drop messages, see [`LocalClusterRouter::cut`].
#[derive(Default)]
struct LinkFaults {
    /// Pairs `(low, high)` that cannot talk to each other.
    cut: BTreeSet<(u64, u64)>,
    isolated: BTreeSet<u64>,
}

impl LinkFaults {
    fn blocks(&self, from: u64, to: u64) -> bool {
        self.isolated.contains(&from)
            || self.isolated.contains(&to)
            || self.cut.contains(&(from.min(to), from.max(to)))
    }
}

/// Shared in-process router connecting multiple [`OpenRaftMetadataStore`] nodes for tests.
///
/// It is a [`RaftTransport`]: messages are encoded and decoded exactly as on a real network.
/// Links can be cut with [`cut`](Self::cut) and [`isolate`](Self::isolate); this applies to
/// the factories made by [`factory_for`](Self::factory_for), which know who sends.
pub struct LocalClusterRouter<S: StorageIo> {
    peers: Arc<RwLock<BTreeMap<u64, Arc<RaftRpcServer<S>>>>>,
    faults: Arc<std::sync::Mutex<LinkFaults>>,
}

impl<S: StorageIo> Clone for LocalClusterRouter<S> {
    fn clone(&self) -> Self {
        Self {
            peers: Arc::clone(&self.peers),
            faults: Arc::clone(&self.faults),
        }
    }
}

impl<S: StorageIo> Default for LocalClusterRouter<S> {
    fn default() -> Self {
        Self {
            peers: Arc::new(RwLock::new(BTreeMap::new())),
            faults: Arc::default(),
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
            Arc::new(RaftRpcServer::new(raft, leader_contact_ms)),
        );
    }

    /// Removes a node from the router (useful for simulating restarts or partitions).
    pub async fn unregister(&self, node_id: u64) {
        self.peers.write().await.remove(&node_id);
    }

    /// Creates a network factory that sends through this router. Its messages are not
    /// subject to [`cut`](Self::cut) and [`isolate`](Self::isolate).
    #[must_use]
    pub fn factory(&self) -> TransportNetworkFactory {
        TransportNetworkFactory::new(Arc::new(self.clone()))
    }

    /// Creates the network factory of node `from`; the router drops its messages on cut links.
    #[must_use]
    pub fn factory_for(&self, from: u64) -> TransportNetworkFactory {
        TransportNetworkFactory::new(Arc::new(NodeLink {
            router: self.clone(),
            from,
        }))
    }

    /// Drops every message between `a` and `b`, in both directions.
    pub fn cut(&self, a: u64, b: u64) {
        self.faults().cut.insert((a.min(b), a.max(b)));
    }

    /// Drops every message to and from `node`.
    pub fn isolate(&self, node: u64) {
        self.faults().isolated.insert(node);
    }

    /// Heals every cut and isolation.
    pub fn recover(&self) {
        *self.faults() = LinkFaults::default();
    }

    fn faults(&self) -> std::sync::MutexGuard<'_, LinkFaults> {
        self.faults.lock().unwrap_or_else(PoisonError::into_inner)
    }

    async fn deliver(
        &self,
        from: Option<u64>,
        target: &QuorixRaftNode,
        kind: RaftRpcKind,
        body: Vec<u8>,
        deadline: Instant,
    ) -> io::Result<Vec<u8>> {
        if from.is_some_and(|from| self.faults().blocks(from, target.node_id)) {
            return Err(io::Error::new(
                io::ErrorKind::NotConnected,
                format!("link to peer {} is cut", target.node_id),
            ));
        }
        let peer = self
            .peers
            .read()
            .await
            .get(&target.node_id)
            .cloned()
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::NotConnected,
                    format!(
                        "peer {} not registered in LocalClusterRouter",
                        target.node_id
                    ),
                )
            })?;
        let remaining = deadline.saturating_duration_since(Instant::now());
        tokio::time::timeout(remaining, peer.handle(kind, &body))
            .await
            .map_err(|_| io::Error::new(io::ErrorKind::TimedOut, "raft message timed out"))?
    }
}

impl<S: StorageIo> RaftTransport for LocalClusterRouter<S> {
    fn send<'a>(
        &'a self,
        target: &'a QuorixRaftNode,
        kind: RaftRpcKind,
        body: Vec<u8>,
        deadline: Instant,
    ) -> BoxFuture<'a, io::Result<Vec<u8>>> {
        Box::pin(self.deliver(None, target, kind, body, deadline))
    }
}

/// The sending side of one node on a [`LocalClusterRouter`].
struct NodeLink<S: StorageIo> {
    router: LocalClusterRouter<S>,
    from: u64,
}

impl<S: StorageIo> RaftTransport for NodeLink<S> {
    fn send<'a>(
        &'a self,
        target: &'a QuorixRaftNode,
        kind: RaftRpcKind,
        body: Vec<u8>,
        deadline: Instant,
    ) -> BoxFuture<'a, io::Result<Vec<u8>>> {
        Box::pin(
            self.router
                .deliver(Some(self.from), target, kind, body, deadline),
        )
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

#[cfg(test)]
mod link_fault_tests {
    use super::LinkFaults;

    #[test]
    fn cuts_work_in_both_directions_and_only_for_their_pair() {
        let mut faults = LinkFaults::default();
        faults.cut.insert((1, 2));
        assert!(faults.blocks(1, 2) && faults.blocks(2, 1));
        assert!(!faults.blocks(1, 3) && !faults.blocks(3, 2));
    }

    #[test]
    fn an_isolated_node_neither_sends_nor_receives() {
        let mut faults = LinkFaults::default();
        faults.isolated.insert(3);
        assert!(faults.blocks(3, 1) && faults.blocks(1, 3));
        assert!(!faults.blocks(1, 2));
    }
}
