//! Crash-safe OpenRaft [`RaftStateMachine`] and [`RaftSnapshotBuilder`] backed by [`StorageIo`].
//!
//! Snapshots are encoded inside a `QSNP`-framed envelope with a 64-bit XXH3 checksum and
//! persisted atomically to `snapshot.bin` via `snapshot.bin.tmp` -> `fsync(file)` ->
//! `atomic_rename` -> `fsync_dir(dir)`.
//!
//! Every committed [`quorix_common::ClusterStateDelta`] is applied deterministically to a coarse
//! CoW [`CowClusterState`], atomically published into [`ArcSwap<ClusterState>`], and broadcast to
//! `security_epoch` waiters via `tokio::sync::watch`.

use std::collections::BTreeMap;
use std::future::poll_fn;
use std::io::{self, Cursor};
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use arc_swap::ArcSwap;
use futures_core::Stream;
use openraft::storage::{EntryResponder, RaftSnapshotBuilder, RaftStateMachine};
use openraft::type_config::alias::{LogIdOf, SnapshotMetaOf, SnapshotOf, StoredMembershipOf};
use openraft::{EntryPayload, OptionalSend};
use quorix_common::{ClusterState, ClusterStateDelta, IndexUuid, NodeId};
use quorix_storage::StorageIo;
use serde::{Deserialize, Serialize};
use tokio::sync::{Mutex, watch};

use crate::codec::{decode_envelope, read_optional_file, write_atomic_file};
use crate::cow_state::{
    CLUSTER_STATE_DELTA_OP, CowClusterState, RaftDeltaReply, SET_CLUSTER_VERSION_OP,
    SerializableClusterState,
};
use crate::mapping_barrier::MappingVersionBarrier;
use crate::mapping_delta::apply_mapping_groups_to_cow;
use crate::secrets::EncryptedSecretEnvelope;
use crate::secrets_store::{
    apply_delete_secret, apply_put_secret, apply_rotate_secret_dek, extract_secrets_from_data,
};
use crate::snapshot_stream::{
    SnapshotChunkReceiver, SnapshotChunkSender, SnapshotStreamConfig, SnapshotStreamStats,
    is_chunked_snapshot,
};
use crate::types::{QuorixRaftTypeConfig, RaftCommand, RaftCommandResponse};

type QLogId = LogIdOf<QuorixRaftTypeConfig>;
type QMembership = StoredMembershipOf<QuorixRaftTypeConfig>;
type QSnapshotMeta = SnapshotMetaOf<QuorixRaftTypeConfig>;
type QSnapshot = SnapshotOf<QuorixRaftTypeConfig, Cursor<Vec<u8>>>;

/// File name for durable state-machine snapshot.
pub const SNAPSHOT_FILENAME: &str = "snapshot.bin";
const SNAPSHOT_TMP_FILENAME: &str = "snapshot.bin.tmp";
const SNAPSHOT_MAGIC: [u8; 4] = *b"QSNP";

/// Returns current Unix epoch time in milliseconds.
pub(crate) fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
        .unwrap_or(0)
}

/// Serializable snapshot payload stored inside the checksummed `QSNP` envelope.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct SnapshotPayload {
    snapshot_id: String,
    last_applied_log: Option<QLogId>,
    last_membership: QMembership,
    data: BTreeMap<String, Vec<u8>>,
    version: u64,
    #[serde(default)]
    cluster_state: Option<SerializableClusterState>,
}

impl SnapshotPayload {
    fn meta(&self) -> QSnapshotMeta {
        QSnapshotMeta {
            last_log_id: self.last_applied_log,
            last_membership: self.last_membership.clone(),
        }
    }
}

fn decode_snapshot_any(bytes: &[u8]) -> io::Result<(SnapshotPayload, Option<SnapshotStreamStats>)> {
    if is_chunked_snapshot(bytes) {
        let (decoded, stats) =
            SnapshotChunkReceiver::decode_framed_stream(bytes, SnapshotStreamConfig::default())?;
        let payload = SnapshotPayload {
            snapshot_id: decoded.snapshot_id,
            last_applied_log: decoded.last_applied_log,
            last_membership: decoded.last_membership,
            data: decoded.data,
            version: decoded.version,
            cluster_state: decoded.cluster_state,
        };
        Ok((payload, Some(stats)))
    } else {
        let payload = decode_snapshot_legacy(bytes)?;
        Ok((payload, None))
    }
}

fn decode_snapshot_legacy(bytes: &[u8]) -> io::Result<SnapshotPayload> {
    let json = decode_envelope(&SNAPSHOT_MAGIC, bytes)?;
    serde_json::from_slice(&json).map_err(|err| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("invalid snapshot payload: {err}"),
        )
    })
}

struct StateMachineInner {
    last_applied_log: Option<QLogId>,
    last_membership: QMembership,
    data: BTreeMap<String, Vec<u8>>,
    secrets: BTreeMap<String, EncryptedSecretEnvelope>,
    version: u64,
    snapshot_idx: u64,
    cow_state: CowClusterState,
    last_snapshot_stats: Option<SnapshotStreamStats>,
}

/// Crash-safe [`RaftStateMachine`] implementation backed by [`StorageIo`] and
/// [`ArcSwap<ClusterState>`].
pub struct QuorixRaftStateMachine<S: StorageIo> {
    storage: Arc<S>,
    dir: PathBuf,
    inner: Arc<Mutex<StateMachineInner>>,
    published_state: Arc<ArcSwap<ClusterState>>,
    published_secrets: Arc<ArcSwap<BTreeMap<String, EncryptedSecretEnvelope>>>,
    security_epoch_tx: watch::Sender<u64>,
    mapping_barrier: MappingVersionBarrier,
    last_leader_contact_ms: Arc<AtomicU64>,
    last_snapshot_stats: Arc<Mutex<Option<SnapshotStreamStats>>>,
    local_node_id: Option<NodeId>,
}

impl<S: StorageIo> Clone for QuorixRaftStateMachine<S> {
    fn clone(&self) -> Self {
        Self {
            storage: Arc::clone(&self.storage),
            dir: self.dir.clone(),
            inner: Arc::clone(&self.inner),
            published_state: Arc::clone(&self.published_state),
            published_secrets: Arc::clone(&self.published_secrets),
            security_epoch_tx: self.security_epoch_tx.clone(),
            mapping_barrier: self.mapping_barrier.clone(),
            last_leader_contact_ms: Arc::clone(&self.last_leader_contact_ms),
            last_snapshot_stats: Arc::clone(&self.last_snapshot_stats),
            local_node_id: self.local_node_id.clone(),
        }
    }
}

impl<S: StorageIo> QuorixRaftStateMachine<S> {
    /// Opens or recovers the state machine from `dir/snapshot.bin` if present, using a default
    /// empty cluster descriptor when no snapshot exists.
    ///
    /// Rejects corrupted snapshots with [`io::ErrorKind::InvalidData`].
    pub async fn open(storage: Arc<S>, dir: PathBuf) -> io::Result<Self> {
        Self::open_with_cluster(
            storage,
            dir,
            IndexUuid::from_bytes([0u8; 16]),
            "quorix",
            None,
        )
        .await
    }

    /// Opens or recovers the state machine with explicit cluster identity and optional local node ID.
    ///
    /// When `dir/snapshot.bin` contains a serialized [`SerializableClusterState`], it supersedes
    /// the initial empty state and is immediately published into [`ArcSwap<ClusterState>`].
    pub async fn open_with_cluster(
        storage: Arc<S>,
        dir: PathBuf,
        cluster_uuid: IndexUuid,
        cluster_name: impl Into<String>,
        local_node_id: Option<NodeId>,
    ) -> io::Result<Self> {
        let mut inner = StateMachineInner {
            last_applied_log: None,
            last_membership: QMembership::default(),
            data: BTreeMap::new(),
            secrets: BTreeMap::new(),
            version: 0,
            snapshot_idx: 0,
            cow_state: CowClusterState::empty(cluster_uuid, cluster_name),
            last_snapshot_stats: None,
        };
        if let Some(bytes) = read_optional_file(storage.as_ref(), &dir, SNAPSHOT_FILENAME).await? {
            let (payload, stats) = decode_snapshot_any(&bytes)?;
            inner.last_applied_log = payload.last_applied_log;
            inner.last_membership = payload.last_membership;
            inner.secrets = extract_secrets_from_data(&payload.data)?;
            inner.data = payload.data;
            inner.version = payload.version;
            inner.snapshot_idx = 1;
            inner.last_snapshot_stats = stats;
            if let Some(cluster_state) = payload.cluster_state {
                inner.cow_state = cluster_state.into_cow();
            }
        }

        let initial_cluster = Arc::new(inner.cow_state.to_cluster_state());
        let initial_secrets = Arc::new(inner.secrets.clone());
        let initial_epoch = initial_cluster.security_epoch;
        let initial_stats = inner.last_snapshot_stats;
        let mapping_barrier = MappingVersionBarrier::from_cluster_state(&initial_cluster);
        let published_state = Arc::new(ArcSwap::from(initial_cluster));
        let published_secrets = Arc::new(ArcSwap::from(initial_secrets));
        let (security_epoch_tx, _rx) = watch::channel(initial_epoch);
        let last_leader_contact_ms = Arc::new(AtomicU64::new(now_unix_ms()));
        let last_snapshot_stats = Arc::new(Mutex::new(initial_stats));

        Ok(Self {
            storage,
            dir,
            inner: Arc::new(Mutex::new(inner)),
            published_state,
            published_secrets,
            security_epoch_tx,
            mapping_barrier,
            last_leader_contact_ms,
            last_snapshot_stats,
            local_node_id,
        })
    }

    /// Returns a lock-free snapshot of the latest committed [`ClusterState`].
    #[must_use]
    pub fn current_state(&self) -> Arc<ClusterState> {
        self.published_state.load_full()
    }

    /// Returns the shared [`ArcSwap<ClusterState>`] handle backing this state machine.
    #[must_use]
    pub fn state_handle(&self) -> Arc<ArcSwap<ClusterState>> {
        Arc::clone(&self.published_state)
    }

    /// Returns the shared lock-free secret envelope map backing this state machine.
    #[must_use]
    pub fn secrets_handle(&self) -> Arc<ArcSwap<BTreeMap<String, EncryptedSecretEnvelope>>> {
        Arc::clone(&self.published_secrets)
    }

    /// Subscribes to monotonic `security_epoch` updates.
    #[must_use]
    pub fn subscribe_security_epoch(&self) -> watch::Receiver<u64> {
        self.security_epoch_tx.subscribe()
    }

    /// Returns a cloned handle to the per-index Plane 2 `mapping_version` barrier.
    #[must_use]
    pub fn mapping_barrier(&self) -> MappingVersionBarrier {
        self.mapping_barrier.clone()
    }

    /// Returns the shared atomic handle tracking the latest leader contact Unix ms timestamp.
    #[must_use]
    pub fn leader_contact_handle(&self) -> Arc<AtomicU64> {
        Arc::clone(&self.last_leader_contact_ms)
    }

    /// Returns the Unix epoch timestamp (ms) of the last leader contact observed by this node.
    #[must_use]
    pub fn last_leader_contact_ms(&self) -> u64 {
        self.last_leader_contact_ms.load(Ordering::Acquire)
    }

    /// Records fresh leader contact (e.g. heartbeat or AppendEntries RPC).
    pub fn touch_leader_contact(&self) {
        self.last_leader_contact_ms
            .store(now_unix_ms(), Ordering::Release);
    }

    /// Returns the shared handle tracking the most recent streaming snapshot statistics.
    #[must_use]
    pub fn snapshot_stats_handle(&self) -> Arc<Mutex<Option<SnapshotStreamStats>>> {
        Arc::clone(&self.last_snapshot_stats)
    }

    /// Returns the most recent streaming snapshot statistics recorded during build or install.
    pub async fn last_snapshot_stats(&self) -> Option<SnapshotStreamStats> {
        *self.last_snapshot_stats.lock().await
    }

    /// Returns a cheap pointer-cloned snapshot of the internal [`CowClusterState`].
    pub async fn cow_state(&self) -> CowClusterState {
        self.inner.lock().await.cow_state.clone()
    }

    /// Reads the current value associated with `key`, if present.
    pub async fn get(&self, key: &str) -> Option<Vec<u8>> {
        self.inner.lock().await.data.get(key).cloned()
    }

    /// Returns a cloned snapshot of all applied key/value entries.
    pub async fn all_entries(&self) -> BTreeMap<String, Vec<u8>> {
        self.inner.lock().await.data.clone()
    }

    /// Returns the monotonic state-machine version counter.
    pub async fn version(&self) -> u64 {
        self.inner.lock().await.version
    }

    fn publish_state(&self, cow: &CowClusterState, prev_epoch: u64) {
        let next = Arc::new(cow.to_cluster_state());
        let next_epoch = next.security_epoch;
        self.mapping_barrier.sync_from_state(&next);
        self.published_state.store(next);
        if next_epoch > prev_epoch {
            self.security_epoch_tx.send_replace(next_epoch);
        }
    }
}

/// Snapshot builder created by [`QuorixRaftStateMachine::get_snapshot_builder`].
pub struct QuorixRaftSnapshotBuilder<S: StorageIo> {
    storage: Arc<S>,
    dir: PathBuf,
    payload: SnapshotPayload,
    last_snapshot_stats: Arc<Mutex<Option<SnapshotStreamStats>>>,
}

impl<S: StorageIo> RaftSnapshotBuilder<QuorixRaftTypeConfig> for QuorixRaftSnapshotBuilder<S> {
    type SnapshotData = Cursor<Vec<u8>>;

    async fn build_snapshot(&mut self) -> Result<QSnapshot, io::Error> {
        let mut sender = SnapshotChunkSender::from_parts(
            self.payload.snapshot_id.clone(),
            self.payload.last_applied_log,
            &self.payload.last_membership,
            &self.payload.data,
            self.payload.version,
            self.payload.cluster_state.as_ref(),
            SnapshotStreamConfig::default(),
        )?;
        let (encoded, stats) = sender.encode_all_framed()?;
        write_atomic_file(
            self.storage.as_ref(),
            &self.dir,
            SNAPSHOT_FILENAME,
            SNAPSHOT_TMP_FILENAME,
            &encoded,
        )
        .await?;
        *self.last_snapshot_stats.lock().await = Some(stats);
        Ok(QSnapshot {
            meta: self.payload.meta(),
            snapshot: Cursor::new(encoded),
        })
    }
}

impl<S: StorageIo> RaftStateMachine<QuorixRaftTypeConfig> for QuorixRaftStateMachine<S> {
    type SnapshotData = Cursor<Vec<u8>>;
    type SnapshotBuilder = QuorixRaftSnapshotBuilder<S>;

    async fn applied_state(&mut self) -> Result<(Option<QLogId>, QMembership), io::Error> {
        let guard = self.inner.lock().await;
        Ok((guard.last_applied_log, guard.last_membership.clone()))
    }

    async fn apply<Strm>(&mut self, mut entries: Strm) -> Result<(), io::Error>
    where
        Strm: Stream<Item = Result<EntryResponder<QuorixRaftTypeConfig>, io::Error>>
            + Unpin
            + OptionalSend,
    {
        let mut guard = self.inner.lock().await;
        while let Some(item) = poll_fn(|cx| Pin::new(&mut entries).poll_next(cx)).await {
            let (entry, responder) = item?;
            guard.last_applied_log = Some(entry.log_id);
            self.touch_leader_contact();

            let response = match entry.payload {
                EntryPayload::Blank => RaftCommandResponse {
                    version: guard.version,
                    applied_key: None,
                    value: None,
                },
                EntryPayload::Normal(cmd) => {
                    guard.version = guard.version.saturating_add(1);
                    match cmd {
                        RaftCommand::Put { key, value } => {
                            let prev = guard.data.insert(key.clone(), value);
                            RaftCommandResponse {
                                version: guard.version,
                                applied_key: Some(key),
                                value: prev,
                            }
                        }
                        RaftCommand::Delete { key } => {
                            let prev = guard.data.remove(&key);
                            RaftCommandResponse {
                                version: guard.version,
                                applied_key: Some(key),
                                value: prev,
                            }
                        }
                        RaftCommand::RawMetadata { op, payload }
                            if op == CLUSTER_STATE_DELTA_OP =>
                        {
                            let reply = apply_cluster_state_delta(
                                &mut guard.cow_state,
                                &payload,
                                self.local_node_id.as_ref(),
                                self,
                            )?;
                            let encoded = serde_json::to_vec(&reply).map_err(|err| {
                                io::Error::new(
                                    io::ErrorKind::InvalidData,
                                    format!("failed to encode RaftDeltaReply: {err}"),
                                )
                            })?;
                            RaftCommandResponse {
                                version: guard.version,
                                applied_key: Some(op),
                                value: Some(encoded),
                            }
                        }
                        RaftCommand::RawMetadata { op, payload }
                            if op == SET_CLUSTER_VERSION_OP =>
                        {
                            let new_version: u32 =
                                serde_json::from_slice(&payload).map_err(|err| {
                                    io::Error::new(
                                        io::ErrorKind::InvalidData,
                                        format!("invalid cluster_version payload: {err}"),
                                    )
                                })?;
                            let prev_epoch = guard.cow_state.security_epoch;
                            let next = guard
                                .cow_state
                                .set_cluster_version(new_version)
                                .map_err(|err| io::Error::other(err.to_string()))?;
                            guard.cow_state = next;
                            self.publish_state(&guard.cow_state, prev_epoch);
                            let encoded = serde_json::to_vec(&guard.cow_state.state_version)
                                .map_err(|err| {
                                    io::Error::new(
                                        io::ErrorKind::InvalidData,
                                        format!("failed to encode state_version: {err}"),
                                    )
                                })?;
                            RaftCommandResponse {
                                version: guard.version,
                                applied_key: Some(op),
                                value: Some(encoded),
                            }
                        }
                        RaftCommand::RawMetadata { op, payload } => {
                            let prev = guard.data.insert(op.clone(), payload);
                            RaftCommandResponse {
                                version: guard.version,
                                applied_key: Some(op),
                                value: prev,
                            }
                        }
                        RaftCommand::PutMappingGroups(delta) => {
                            let index_name = delta.index_name.clone();
                            let prev_epoch = guard.cow_state.security_epoch;
                            let reply: Result<crate::mapping_delta::PutMappingBatchResult, String> =
                                match apply_mapping_groups_to_cow(&mut guard.cow_state, &delta) {
                                    Ok((batch_result, mutated)) => {
                                        if mutated {
                                            self.publish_state(&guard.cow_state, prev_epoch);
                                        }
                                        Ok(batch_result)
                                    }
                                    Err(err) => Err(err.to_string()),
                                };
                            let encoded = serde_json::to_vec(&reply).map_err(|err| {
                                io::Error::new(
                                    io::ErrorKind::InvalidData,
                                    format!("failed to encode PutMappingBatchResult: {err}"),
                                )
                            })?;
                            RaftCommandResponse {
                                version: guard.version,
                                applied_key: Some(index_name),
                                value: Some(encoded),
                            }
                        }
                        RaftCommand::PutSecretEnvelope(envelope) => {
                            let secret_name = envelope.secret_name.clone();
                            let sm_inner = &mut *guard;
                            let reply = apply_put_secret(
                                &mut sm_inner.data,
                                &mut sm_inner.secrets,
                                envelope,
                            )?;
                            self.published_secrets
                                .store(Arc::new(sm_inner.secrets.clone()));
                            let encoded = serde_json::to_vec(&reply).map_err(|err| {
                                io::Error::new(
                                    io::ErrorKind::InvalidData,
                                    format!("failed to encode SecretStoreReply: {err}"),
                                )
                            })?;
                            RaftCommandResponse {
                                version: guard.version,
                                applied_key: Some(secret_name),
                                value: Some(encoded),
                            }
                        }
                        RaftCommand::RotateSecretDek(cmd) => {
                            let secret_name = cmd.secret_name.clone();
                            let sm_inner = &mut *guard;
                            let reply = apply_rotate_secret_dek(
                                &mut sm_inner.data,
                                &mut sm_inner.secrets,
                                cmd,
                            )?;
                            self.published_secrets
                                .store(Arc::new(sm_inner.secrets.clone()));
                            let encoded = serde_json::to_vec(&reply).map_err(|err| {
                                io::Error::new(
                                    io::ErrorKind::InvalidData,
                                    format!("failed to encode SecretStoreReply: {err}"),
                                )
                            })?;
                            RaftCommandResponse {
                                version: guard.version,
                                applied_key: Some(secret_name),
                                value: Some(encoded),
                            }
                        }
                        RaftCommand::DeleteSecret { secret_name } => {
                            let sm_inner = &mut *guard;
                            let reply = apply_delete_secret(
                                &mut sm_inner.data,
                                &mut sm_inner.secrets,
                                &secret_name,
                            );
                            self.published_secrets
                                .store(Arc::new(sm_inner.secrets.clone()));
                            let encoded = serde_json::to_vec(&reply).map_err(|err| {
                                io::Error::new(
                                    io::ErrorKind::InvalidData,
                                    format!("failed to encode SecretStoreReply: {err}"),
                                )
                            })?;
                            RaftCommandResponse {
                                version: guard.version,
                                applied_key: Some(secret_name),
                                value: Some(encoded),
                            }
                        }
                    }
                }
                EntryPayload::Membership(membership) => {
                    guard.last_membership = QMembership::new(Some(entry.log_id), membership);
                    RaftCommandResponse {
                        version: guard.version,
                        applied_key: None,
                        value: None,
                    }
                }
            };

            if let Some(responder) = responder {
                responder.send(response);
            }
        }
        Ok(())
    }

    async fn get_snapshot_builder(&mut self) -> Self::SnapshotBuilder {
        let mut guard = self.inner.lock().await;
        guard.snapshot_idx = guard.snapshot_idx.saturating_add(1);
        let last_log = guard.last_applied_log;
        let snapshot_id = match last_log {
            Some(log_id) => format!(
                "{}-{}-{}",
                log_id.leader_id, log_id.index, guard.snapshot_idx
            ),
            None => format!("empty-{}", guard.snapshot_idx),
        };
        let payload = SnapshotPayload {
            snapshot_id,
            last_applied_log: last_log,
            last_membership: guard.last_membership.clone(),
            data: guard.data.clone(),
            version: guard.version,
            cluster_state: Some(SerializableClusterState::from_cow(&guard.cow_state)),
        };
        QuorixRaftSnapshotBuilder {
            storage: Arc::clone(&self.storage),
            dir: self.dir.clone(),
            payload,
            last_snapshot_stats: Arc::clone(&self.last_snapshot_stats),
        }
    }

    async fn install_snapshot(
        &mut self,
        meta: &QSnapshotMeta,
        snapshot: Self::SnapshotData,
    ) -> Result<(), io::Error> {
        let bytes = snapshot.into_inner();
        let (payload, stats) = decode_snapshot_any(&bytes)?;
        if payload.last_applied_log != meta.last_log_id
            || payload.last_membership != meta.last_membership
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "snapshot metadata does not match snapshot envelope payload",
            ));
        }

        write_atomic_file(
            self.storage.as_ref(),
            &self.dir,
            SNAPSHOT_FILENAME,
            SNAPSHOT_TMP_FILENAME,
            &bytes,
        )
        .await?;

        let mut guard = self.inner.lock().await;
        let prev_epoch = guard.cow_state.security_epoch;
        let extracted_secrets = extract_secrets_from_data(&payload.data)?;
        guard.last_applied_log = payload.last_applied_log;
        guard.last_membership = payload.last_membership;
        guard.data = payload.data;
        guard.secrets = extracted_secrets;
        self.published_secrets
            .store(Arc::new(guard.secrets.clone()));
        guard.version = payload.version;
        guard.snapshot_idx = guard.snapshot_idx.saturating_add(1);
        guard.last_snapshot_stats = stats;
        if let Some(cluster_state) = payload.cluster_state {
            guard.cow_state = cluster_state.into_cow();
            self.publish_state(&guard.cow_state, prev_epoch);
        }
        drop(guard);
        *self.last_snapshot_stats.lock().await = stats;
        self.touch_leader_contact();
        Ok(())
    }

    async fn get_current_snapshot(&mut self) -> Result<Option<QSnapshot>, io::Error> {
        let Some(bytes) =
            read_optional_file(self.storage.as_ref(), &self.dir, SNAPSHOT_FILENAME).await?
        else {
            return Ok(None);
        };
        let (payload, _stats) = decode_snapshot_any(&bytes)?;
        Ok(Some(QSnapshot {
            meta: payload.meta(),
            snapshot: Cursor::new(bytes),
        }))
    }
}

fn apply_cluster_state_delta<S: StorageIo>(
    cow_state: &mut CowClusterState,
    payload: &[u8],
    local_node_id: Option<&NodeId>,
    sm: &QuorixRaftStateMachine<S>,
) -> io::Result<RaftDeltaReply> {
    let delta: ClusterStateDelta = serde_json::from_slice(payload).map_err(|err| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("invalid ClusterStateDelta JSON payload: {err}"),
        )
    })?;
    let prev_epoch = cow_state.security_epoch;
    match cow_state.apply_delta(delta, local_node_id) {
        Ok(transition) => {
            if transition.mutated {
                *cow_state = transition.next_state;
                sm.publish_state(cow_state, prev_epoch);
            }
            Ok(RaftDeltaReply::Ok(transition.outcome))
        }
        Err(err) => Ok(RaftDeltaReply::from_error(&err)),
    }
}
