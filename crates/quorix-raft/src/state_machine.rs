//! Crash-safe OpenRaft [`RaftStateMachine`] and [`RaftSnapshotBuilder`] backed by [`StorageIo`].
//!
//! Snapshots are encoded inside a `QSNP`-framed envelope with a 64-bit XXH3 checksum and
//! persisted atomically to `snapshot.bin` via `snapshot.bin.tmp` -> `fsync(file)` ->
//! `atomic_rename` -> `fsync_dir(dir)`.
//!
//! Every committed [`quorix_common::ClusterStateDelta`] is applied deterministically with
//! [`ClusterState::apply_delta_pure`], atomically published into [`ArcSwap<ClusterState>`], and
//! announced to `security_epoch` and `state_version` waiters via `tokio::sync::watch`.

use std::collections::BTreeMap;
use std::future::poll_fn;
use std::io::{self, Cursor};
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use arc_swap::ArcSwap;
use futures_core::Stream;
use openraft::storage::{EntryResponder, RaftSnapshotBuilder, RaftStateMachine};
use openraft::type_config::alias::{LogIdOf, SnapshotMetaOf, SnapshotOf, StoredMembershipOf};
use openraft::{EntryPayload, OptionalSend};
use quorix_common::{
    ClusterState, ClusterStateDelta, IndexUuid, QuorixError, SPLIT_INDICES_ENABLED,
    reported_placement_version,
};
use quorix_storage::StorageIo;
use serde::{Deserialize, Serialize};
use tokio::sync::{Mutex, watch};

use crate::codec::{decode_envelope, read_optional_file, write_atomic_file};
use crate::mapping_barrier::MappingVersionBarrier;
use crate::mapping_delta::apply_mapping_groups;
use crate::secrets::EncryptedSecretEnvelope;
use crate::secrets_store::{
    apply_delete_secret, apply_put_secret, apply_rotate_secret_dek, extract_secrets_from_data,
};
use crate::snapshot_stream::{
    SnapshotChunkReceiver, SnapshotChunkSender, SnapshotStreamConfig, SnapshotStreamStats,
    is_chunked_snapshot,
};
use crate::state_codec::{
    CLUSTER_STATE_DELTA_OP, RaftDeltaReply, SET_CLUSTER_VERSION_OP, SerializableClusterState,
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

fn placement_version_refusal(version: u32, max_known: u32) -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        format!(
            "the cluster state has placement version [{version}], this node knows up to [{max_known}]; start it with the version the cluster runs"
        ),
    )
}

/// Rejects a cluster state carrying a placement version newer than `max_known`.
fn check_placement_version(version: u32, max_known: u32) -> io::Result<()> {
    if version > max_known {
        return Err(placement_version_refusal(version, max_known));
    }
    Ok(())
}

/// Refuses an unknown delta or one above `max_known` before it can touch `last_applied_log` or
/// any later entry.
fn check_delta_placement_version(payload: &[u8], max_known: u32) -> io::Result<()> {
    let delta: ClusterStateDelta = serde_json::from_slice(payload).map_err(|err| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "unknown or invalid ClusterStateDelta payload (stopping before advancing last_applied_log): {err}"
            ),
        )
    })?;
    if let Some(version) = delta.required_placement_version() {
        check_placement_version(version, max_known)?;
    }
    Ok(())
}

/// Decodes a snapshot's placement version and rejects it when newer than `max_known`.
pub fn check_snapshot_placement_version(bytes: &[u8], max_known: u32) -> io::Result<u32> {
    let (payload, _stats) = decode_snapshot_bytes(bytes)?;
    let version = payload
        .cluster_state
        .as_ref()
        .map_or(0, |state| state.placement_version);
    check_placement_version(version, max_known)?;
    Ok(version)
}

/// Reads a snapshot, and refuses one of a later version than `max_known`: this build would
/// compute other states or lack support for the stored layout.
fn decode_snapshot_any(
    bytes: &[u8],
    max_known: u32,
) -> io::Result<(SnapshotPayload, Option<SnapshotStreamStats>)> {
    let decoded = decode_snapshot_bytes(bytes)?;
    let version = decoded
        .0
        .cluster_state
        .as_ref()
        .map_or(0, |state| state.placement_version);
    check_placement_version(version, max_known)?;
    Ok(decoded)
}

fn decode_snapshot_bytes(
    bytes: &[u8],
) -> io::Result<(SnapshotPayload, Option<SnapshotStreamStats>)> {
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
    state: ClusterState,
    last_snapshot_stats: Option<SnapshotStreamStats>,
}

/// Crash-safe [`RaftStateMachine`] implementation backed by [`StorageIo`] and
/// [`ArcSwap<ClusterState>`].
pub struct QuorixRaftStateMachine<S: StorageIo> {
    storage: Arc<S>,
    dir: PathBuf,
    file: Arc<SnapshotFile>,
    inner: Arc<Mutex<StateMachineInner>>,
    published_state: Arc<ArcSwap<ClusterState>>,
    published_secrets: Arc<ArcSwap<BTreeMap<String, EncryptedSecretEnvelope>>>,
    security_epoch_tx: watch::Sender<u64>,
    state_version_tx: watch::Sender<u64>,
    mapping_barrier: MappingVersionBarrier,
    last_leader_contact_ms: Arc<AtomicU64>,
    last_snapshot_stats: Arc<Mutex<Option<SnapshotStreamStats>>>,
    max_placement_version: u32,
}

impl<S: StorageIo> Clone for QuorixRaftStateMachine<S> {
    fn clone(&self) -> Self {
        Self {
            storage: Arc::clone(&self.storage),
            dir: self.dir.clone(),
            file: Arc::clone(&self.file),
            inner: Arc::clone(&self.inner),
            published_state: Arc::clone(&self.published_state),
            published_secrets: Arc::clone(&self.published_secrets),
            security_epoch_tx: self.security_epoch_tx.clone(),
            state_version_tx: self.state_version_tx.clone(),
            mapping_barrier: self.mapping_barrier.clone(),
            last_leader_contact_ms: Arc::clone(&self.last_leader_contact_ms),
            last_snapshot_stats: Arc::clone(&self.last_snapshot_stats),
            max_placement_version: self.max_placement_version,
        }
    }
}

impl<S: StorageIo> QuorixRaftStateMachine<S> {
    /// Opens or recovers the state machine from `dir/snapshot.bin` if present, using a default
    /// empty cluster descriptor when no snapshot exists.
    ///
    /// Rejects corrupted snapshots with [`io::ErrorKind::InvalidData`].
    pub async fn open(storage: Arc<S>, dir: PathBuf) -> io::Result<Self> {
        Self::open_with_cluster(storage, dir, IndexUuid::from_bytes([0u8; 16]), "quorix").await
    }

    /// Opens or recovers the state machine with an explicit cluster identity.
    ///
    /// When `dir/snapshot.bin` contains a serialized [`SerializableClusterState`], it supersedes
    /// the initial empty state and is immediately published into [`ArcSwap<ClusterState>`].
    pub async fn open_with_cluster(
        storage: Arc<S>,
        dir: PathBuf,
        cluster_uuid: IndexUuid,
        cluster_name: impl Into<String>,
    ) -> io::Result<Self> {
        Self::open_with_max_placement_version(
            storage,
            dir,
            cluster_uuid,
            cluster_name,
            reported_placement_version(SPLIT_INDICES_ENABLED),
        )
        .await
    }

    /// Opens or recovers the state machine enforcing an explicit maximum placement version.
    pub async fn open_with_max_placement_version(
        storage: Arc<S>,
        dir: PathBuf,
        cluster_uuid: IndexUuid,
        cluster_name: impl Into<String>,
        max_placement_version: u32,
    ) -> io::Result<Self> {
        let mut inner = StateMachineInner {
            last_applied_log: None,
            last_membership: QMembership::default(),
            data: BTreeMap::new(),
            secrets: BTreeMap::new(),
            version: 0,
            snapshot_idx: 0,
            state: ClusterState::empty(cluster_uuid, cluster_name),
            last_snapshot_stats: None,
        };
        if let Some(bytes) = read_optional_file(storage.as_ref(), &dir, SNAPSHOT_FILENAME).await? {
            let (payload, stats) = decode_snapshot_any(&bytes, max_placement_version)?;
            inner.last_applied_log = payload.last_applied_log;
            inner.last_membership = payload.last_membership;
            inner.secrets = extract_secrets_from_data(&payload.data)?;
            inner.data = payload.data;
            inner.version = payload.version;
            inner.snapshot_idx = 1;
            inner.last_snapshot_stats = stats;
            if let Some(cluster_state) = payload.cluster_state {
                inner.state = cluster_state.into_state();
            }
        }

        let initial_cluster = Arc::new(inner.state.clone());
        let initial_secrets = Arc::new(inner.secrets.clone());
        let initial_epoch = initial_cluster.security_epoch;
        let initial_version = initial_cluster.state_version;
        let initial_stats = inner.last_snapshot_stats;
        let mapping_barrier = MappingVersionBarrier::from_cluster_state(&initial_cluster);
        let published_state = Arc::new(ArcSwap::from(initial_cluster));
        let published_secrets = Arc::new(ArcSwap::from(initial_secrets));
        let (security_epoch_tx, _rx) = watch::channel(initial_epoch);
        let (state_version_tx, _rx) = watch::channel(initial_version);
        let last_leader_contact_ms = Arc::new(AtomicU64::new(now_unix_ms()));
        let last_snapshot_stats = Arc::new(Mutex::new(initial_stats));

        Ok(Self {
            storage,
            dir,
            file: Arc::new(SnapshotFile {
                covers: Mutex::new(inner.last_applied_log),
            }),
            inner: Arc::new(Mutex::new(inner)),
            published_state,
            published_secrets,
            security_epoch_tx,
            state_version_tx,
            mapping_barrier,
            last_leader_contact_ms,
            last_snapshot_stats,
            max_placement_version,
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

    /// Subscribes to the `state_version` of the published state.
    #[must_use]
    pub fn subscribe_state_version(&self) -> watch::Receiver<u64> {
        self.state_version_tx.subscribe()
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

    /// Reads the current value associated with `key`, if present.
    pub async fn get(&self, key: &str) -> Option<Vec<u8>> {
        self.inner.lock().await.data.get(key).cloned()
    }

    /// Index of the last log entry this node has applied; a snapshot built from here on holds it.
    pub async fn applied_index(&self) -> u64 {
        let guard = self.inner.lock().await;
        guard.last_applied_log.as_ref().map_or(0, |id| id.index)
    }

    /// Returns a cloned snapshot of all applied key/value entries.
    pub async fn all_entries(&self) -> BTreeMap<String, Vec<u8>> {
        self.inner.lock().await.data.clone()
    }

    /// Returns the monotonic state-machine version counter.
    pub async fn version(&self) -> u64 {
        self.inner.lock().await.version
    }

    fn publish_state(&self, state: &ClusterState, prev_epoch: u64) {
        let next = Arc::new(state.clone());
        let next_epoch = next.security_epoch;
        let next_version = next.state_version;
        // Everybody who is woken up below must already see the new state.
        self.published_state.store(Arc::clone(&next));
        self.mapping_barrier.sync_from_state(&next);
        if next_epoch > prev_epoch {
            self.security_epoch_tx.send_replace(next_epoch);
        }
        self.state_version_tx.send_replace(next_version);
    }
}

/// `snapshot.bin`. A build runs beside the state machine worker, so it and the install of a
/// leader's snapshot can want to write the file at the same time, through the same temporary file.
struct SnapshotFile {
    /// The last entry the snapshot on disk covers. Held while the file is replaced.
    covers: Mutex<Option<QLogId>>,
}

impl SnapshotFile {
    /// Writes `bytes`, unless the file on disk covers more than `last_applied`: the log may
    /// already be purged up to there, and an older snapshot would leave a hole. Returns whether
    /// it wrote.
    async fn replace<S: StorageIo>(
        &self,
        storage: &S,
        dir: &Path,
        last_applied: Option<QLogId>,
        bytes: &[u8],
    ) -> io::Result<bool> {
        let mut covers = self.covers.lock().await;
        if last_applied < *covers {
            return Ok(false);
        }
        write_atomic_file(
            storage,
            dir,
            SNAPSHOT_FILENAME,
            SNAPSHOT_TMP_FILENAME,
            bytes,
        )
        .await?;
        *covers = last_applied;
        Ok(true)
    }
}

/// Snapshot builder created by [`QuorixRaftStateMachine::get_snapshot_builder`].
pub struct QuorixRaftSnapshotBuilder<S: StorageIo> {
    storage: Arc<S>,
    dir: PathBuf,
    file: Arc<SnapshotFile>,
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
        // Verify the encoded snapshot decodes once before writing snapshot.bin or returning it
        // to OpenRaft, which may purge raft_log.bin up to last_applied_log.
        let _ = decode_snapshot_bytes(&encoded)?;
        let wrote = self
            .file
            .replace(
                self.storage.as_ref(),
                &self.dir,
                self.payload.last_applied_log,
                &encoded,
            )
            .await?;
        if wrote {
            *self.last_snapshot_stats.lock().await = Some(stats);
        }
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
            // Fail closed before advancing `last_applied_log`, `version` or applying later entries.
            if let EntryPayload::Normal(RaftCommand::RawMetadata { op, payload }) = &entry.payload
                && op == CLUSTER_STATE_DELTA_OP
            {
                check_delta_placement_version(payload, self.max_placement_version)?;
            }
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
                            let reply =
                                self.apply_cluster_state_delta(&mut guard.state, &payload)?;
                            RaftCommandResponse {
                                version: guard.version,
                                applied_key: Some(op),
                                value: Some(encode_reply(&reply)?),
                            }
                        }
                        RaftCommand::RawMetadata { op, payload }
                            if op == SET_CLUSTER_VERSION_OP =>
                        {
                            let reply = self.apply_cluster_version(&mut guard.state, &payload);
                            RaftCommandResponse {
                                version: guard.version,
                                applied_key: Some(op),
                                value: Some(encode_reply(&reply)?),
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
                            let prev_epoch = guard.state.security_epoch;
                            let reply: Result<crate::mapping_delta::PutMappingBatchResult, String> =
                                match apply_mapping_groups(&guard.state, &delta) {
                                    Ok((batch_result, next)) => {
                                        if let Some(next) = next {
                                            guard.state = next;
                                            self.publish_state(&guard.state, prev_epoch);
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
            cluster_state: Some(SerializableClusterState::from_state(&guard.state)),
        };
        QuorixRaftSnapshotBuilder {
            storage: Arc::clone(&self.storage),
            dir: self.dir.clone(),
            file: Arc::clone(&self.file),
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
        let (payload, stats) = decode_snapshot_any(&bytes, self.max_placement_version)?;
        if payload.last_applied_log != meta.last_log_id
            || payload.last_membership != meta.last_membership
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "snapshot metadata does not match snapshot envelope payload",
            ));
        }

        self.file
            .replace(
                self.storage.as_ref(),
                &self.dir,
                payload.last_applied_log,
                &bytes,
            )
            .await?;

        let mut guard = self.inner.lock().await;
        let prev_epoch = guard.state.security_epoch;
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
            guard.state = cluster_state.into_state();
            self.publish_state(&guard.state, prev_epoch);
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
        let (payload, _stats) = decode_snapshot_any(&bytes, self.max_placement_version)?;
        Ok(Some(QSnapshot {
            meta: payload.meta(),
            snapshot: Cursor::new(bytes),
        }))
    }
}

fn encode_reply(reply: &RaftDeltaReply) -> io::Result<Vec<u8>> {
    serde_json::to_vec(reply).map_err(|err| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("failed to encode RaftDeltaReply: {err}"),
        )
    })
}

impl<S: StorageIo> QuorixRaftStateMachine<S> {
    /// Applies one replicated delta. A payload that does not decode, or a delta that is
    /// rejected, becomes the same error reply on every replica and never stops the state machine,
    /// except a `SetPlacementVersion`, `ConvertLayout`, or `ConversionReady` above
    /// `max_placement_version`, which fails closed.
    fn apply_cluster_state_delta(
        &self,
        state: &mut ClusterState,
        payload: &[u8],
    ) -> io::Result<RaftDeltaReply> {
        let delta: ClusterStateDelta = serde_json::from_slice(payload).map_err(|err| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unknown or invalid ClusterStateDelta payload: {err}"),
            )
        })?;
        if let Some(version) = delta.required_placement_version()
            && version > self.max_placement_version
        {
            return Err(placement_version_refusal(
                version,
                self.max_placement_version,
            ));
        }
        let prev_epoch = state.security_epoch;
        Ok(match state.apply_delta_pure(delta) {
            Ok(transition) => {
                if transition.mutated {
                    *state = transition.next_state;
                    self.publish_state(state, prev_epoch);
                }
                RaftDeltaReply::Ok(transition.outcome)
            }
            Err(err) => RaftDeltaReply::from_error(&err),
        })
    }

    fn apply_cluster_version(&self, state: &mut ClusterState, payload: &[u8]) -> RaftDeltaReply {
        let version: u32 = match serde_json::from_slice(payload) {
            Ok(version) => version,
            Err(err) => {
                return RaftDeltaReply::from_error(&QuorixError::IllegalArgument {
                    reason: format!("invalid cluster_version payload: {err}"),
                });
            }
        };
        let next_version = match state.state_version.checked_add(1) {
            Some(next) => next,
            None => {
                return RaftDeltaReply::from_error(&QuorixError::IllegalArgument {
                    reason: "ClusterState state_version overflow".to_owned(),
                });
            }
        };
        let prev_epoch = state.security_epoch;
        state.cluster_version = version;
        state.state_version = next_version;
        self.publish_state(state, prev_epoch);
        RaftDeltaReply::Ok(quorix_common::ApplyOutcome {
            state_version: next_version,
            mapping_version: None,
            security_epoch: state.security_epoch,
            rejected_groups: Vec::new(),
        })
    }
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;
    use std::task::{Context, Poll};

    use openraft::type_config::alias::{EntryOf, LeaderIdOf};
    use openraft::vote::RaftLeaderId;
    use quorix_common::PLACEMENT_VERSION;
    use quorix_storage::SimStorageIo;

    use super::*;

    struct VecStream(VecDeque<Result<EntryResponder<QuorixRaftTypeConfig>, io::Error>>);

    impl Stream for VecStream {
        type Item = Result<EntryResponder<QuorixRaftTypeConfig>, io::Error>;

        fn poll_next(mut self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
            Poll::Ready(self.0.pop_front())
        }
    }

    fn log_id(index: u64) -> QLogId {
        QLogId::new(
            LeaderIdOf::<QuorixRaftTypeConfig>::new(1, 1).to_committed(),
            index,
        )
    }

    fn put_entry(index: u64, key: &str) -> EntryResponder<QuorixRaftTypeConfig> {
        (
            EntryOf::<QuorixRaftTypeConfig> {
                log_id: log_id(index),
                payload: EntryPayload::Normal(RaftCommand::Put {
                    key: key.to_owned(),
                    value: vec![1],
                }),
            },
            None,
        )
    }

    fn placement_entry(index: u64, version: u32) -> EntryResponder<QuorixRaftTypeConfig> {
        let payload = serde_json::to_vec(&ClusterStateDelta::SetPlacementVersion {
            version,
            nodes: Vec::new(),
        })
        .expect("serialize delta");
        (
            EntryOf::<QuorixRaftTypeConfig> {
                log_id: log_id(index),
                payload: EntryPayload::Normal(RaftCommand::RawMetadata {
                    op: CLUSTER_STATE_DELTA_OP.to_owned(),
                    payload,
                }),
            },
            None,
        )
    }

    #[tokio::test]
    async fn unknown_placement_version_in_log_stops_before_advancing_or_applying_later_entries() {
        let storage = Arc::new(SimStorageIo::new());
        let dir = PathBuf::from("/sm-placement");
        storage.create_dir_all(&dir).expect("dir");
        let mut sm = QuorixRaftStateMachine::open(storage, dir)
            .await
            .expect("open");
        let max_known = reported_placement_version(SPLIT_INDICES_ENABLED);
        let entries = VecStream(VecDeque::from([
            Ok(put_entry(1, "before")),
            Ok(placement_entry(2, max_known + 1)),
            Ok(put_entry(3, "after")),
        ]));
        let err = sm.apply(entries).await.expect_err("must fail closed");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert_eq!(
            err.to_string(),
            placement_version_refusal(max_known + 1, max_known).to_string()
        );
        assert_eq!(sm.applied_index().await, 1);
        assert!(sm.get("before").await.is_some());
        assert!(sm.get("after").await.is_none());

        // An upgraded binary replaying from index 2 applies the version and later entries cleanly.
        let retry = VecStream(VecDeque::from([
            Ok(placement_entry(2, max_known)),
            Ok(put_entry(3, "after")),
        ]));
        sm.apply(retry).await.expect("replays after upgrade");
        assert_eq!(sm.applied_index().await, 3);
        assert!(sm.get("after").await.is_some());
    }

    fn delta_entry(index: u64, delta: &ClusterStateDelta) -> EntryResponder<QuorixRaftTypeConfig> {
        let payload = serde_json::to_vec(delta).expect("serialize delta");
        (
            EntryOf::<QuorixRaftTypeConfig> {
                log_id: log_id(index),
                payload: EntryPayload::Normal(RaftCommand::RawMetadata {
                    op: CLUSTER_STATE_DELTA_OP.to_owned(),
                    payload,
                }),
            },
            None,
        )
    }

    #[tokio::test]
    async fn convert_layout_and_conversion_ready_stop_older_node_before_advancing() {
        let uuid = IndexUuid::from_bytes([0x42; 16]);
        let node_a = quorix_common::NodeId::new("a").expect("node id");
        for delta in [
            ClusterStateDelta::ConvertLayout {
                index_uuid: uuid,
                primary_term: 1,
            },
            ClusterStateDelta::ConversionReady {
                index_uuid: uuid,
                node_id: node_a.clone(),
            },
            ClusterStateDelta::RollbackConvertLayout {
                index_uuid: uuid,
                primary_term: 1,
            },
            ClusterStateDelta::CreateSplitIndex {
                uuid,
                name: "split-idx".to_owned(),
                settings: quorix_common::IndexSettings::new(2, 0),
                mapping: quorix_common::IndexMapping::default(),
                primary_terms: Vec::new(),
            },
            ClusterStateDelta::CreateSplitDataStream {
                data_stream: quorix_common::DataStreamMetadata {
                    name: "logs".to_owned(),
                    timestamp_field: "@timestamp".to_owned(),
                    generation: 1,
                    backing_indices: vec![".ds-logs-000001".to_owned()],
                    template: "logs-tpl".to_owned(),
                    hidden: false,
                    allow_custom_routing: false,
                    created_at_ms: 0,
                },
                backing_uuid: uuid,
                settings: quorix_common::IndexSettings::new(2, 0),
                mapping: quorix_common::IndexMapping::default(),
                primary_terms: Vec::new(),
            },
            ClusterStateDelta::RolloverSplitDataStream {
                name: "logs".to_owned(),
                expected_generation: 1,
                new_backing_index: ".ds-logs-000002".to_owned(),
                new_backing_uuid: uuid,
                settings: quorix_common::IndexSettings::new(2, 0),
                mapping: quorix_common::IndexMapping::default(),
                primary_terms: Vec::new(),
            },
        ] {
            let storage = Arc::new(SimStorageIo::new());
            let dir = PathBuf::from("/sm-convert-old");
            storage.create_dir_all(&dir).expect("dir");
            let mut sm = QuorixRaftStateMachine::open_with_max_placement_version(
                storage,
                dir,
                IndexUuid::from_bytes([0x01; 16]),
                "test-cluster",
                PLACEMENT_VERSION,
            )
            .await
            .expect("open v1 state machine");
            let entries = VecStream(VecDeque::from([
                Ok(put_entry(1, "before")),
                Ok(delta_entry(2, &delta)),
                Ok(put_entry(3, "after")),
            ]));
            let err = sm.apply(entries).await.expect_err("must stop older node");
            assert_eq!(err.kind(), io::ErrorKind::InvalidData);
            assert_eq!(
                err.to_string(),
                placement_version_refusal(
                    quorix_common::SHARD_PLACEMENT_VERSION,
                    PLACEMENT_VERSION
                )
                .to_string()
            );
            assert_eq!(sm.applied_index().await, 1);
            assert!(sm.get("before").await.is_some());
            assert!(sm.get("after").await.is_none());
        }

        // A node limited to placement version 2 (older than 1.0.6) must refuse version-3 term deltas and snapshots.
        for delta in [
            ClusterStateDelta::CreateIndex {
                uuid,
                name: "term-idx".to_owned(),
                settings: quorix_common::IndexSettings::new(1, 0),
                mapping: quorix_common::IndexMapping::default(),
                shards: Vec::new(),
                primary_terms: vec![2],
            },
            ClusterStateDelta::CreateSplitIndex {
                uuid,
                name: "split-term".to_owned(),
                settings: quorix_common::IndexSettings::new(2, 0),
                mapping: quorix_common::IndexMapping::default(),
                primary_terms: vec![2, 1],
            },
            ClusterStateDelta::RaisePrimaryTerm {
                index_uuid: uuid,
                shard: 0,
                node_id: node_a,
                primary_term: 2,
            },
        ] {
            let storage = Arc::new(SimStorageIo::new());
            let dir = PathBuf::from("/sm-term-106");
            storage.create_dir_all(&dir).expect("dir");
            let mut sm = QuorixRaftStateMachine::open_with_max_placement_version(
                storage,
                dir,
                IndexUuid::from_bytes([0x01; 16]),
                "test-cluster",
                quorix_common::SHARD_PLACEMENT_VERSION,
            )
            .await
            .expect("open v2 state machine");
            let entries = VecStream(VecDeque::from([
                Ok(put_entry(1, "before")),
                Ok(delta_entry(2, &delta)),
                Ok(put_entry(3, "after")),
            ]));
            let err = sm.apply(entries).await.expect_err("must stop v2 node");
            assert_eq!(err.kind(), io::ErrorKind::InvalidData);
            assert_eq!(
                err.to_string(),
                placement_version_refusal(
                    quorix_common::PRIMARY_TERM_PLACEMENT_VERSION,
                    quorix_common::SHARD_PLACEMENT_VERSION
                )
                .to_string()
            );
            assert_eq!(sm.applied_index().await, 1);
        }

        let mut v3_state = ClusterState::empty(IndexUuid::from_bytes([0x01; 16]), "test-cluster");
        v3_state.placement_version = quorix_common::PRIMARY_TERM_PLACEMENT_VERSION;
        let payload = SnapshotPayload {
            snapshot_id: "s-v3".to_owned(),
            last_applied_log: None,
            last_membership: QMembership::default(),
            data: BTreeMap::new(),
            version: 1,
            cluster_state: Some(SerializableClusterState::from_state(&v3_state)),
        };
        let encoded = crate::codec::encode_envelope(
            &SNAPSHOT_MAGIC,
            &serde_json::to_vec(&payload).expect("encode v3 payload"),
        )
        .expect("encode v3 envelope");
        let err =
            check_snapshot_placement_version(&encoded, quorix_common::SHARD_PLACEMENT_VERSION)
                .expect_err("v2 node must refuse v3 snapshot");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    }

    #[tokio::test]
    async fn v2_state_machine_refuses_allocate_reroute_deltas() {
        let uuid = IndexUuid::from_bytes([0x55; 16]);
        let node = quorix_common::NodeId::new("a").expect("node");
        for (idx, delta) in [
            (
                1u8,
                ClusterStateDelta::AllocateReplica {
                    index_uuid: uuid,
                    shard: 0,
                    node_id: node.clone(),
                },
            ),
            (
                2u8,
                ClusterStateDelta::AllocatePrimary {
                    index_uuid: uuid,
                    shard: 0,
                    node_id: node.clone(),
                    empty: true,
                    accept_data_loss: true,
                    defer_replicas: false,
                },
            ),
            (
                3u8,
                ClusterStateDelta::RerouteBatch {
                    commands: vec![ClusterStateDelta::AllocateReplica {
                        index_uuid: uuid,
                        shard: 0,
                        node_id: node,
                    }],
                },
            ),
        ] {
            let storage = Arc::new(SimStorageIo::new());
            let dir = PathBuf::from(format!("/sm-alloc-v2-{idx}"));
            storage.create_dir_all(&dir).expect("dir");
            let mut sm = QuorixRaftStateMachine::open_with_max_placement_version(
                storage,
                dir,
                IndexUuid::from_bytes([0x01; 16]),
                "test-cluster",
                quorix_common::SHARD_PLACEMENT_VERSION,
            )
            .await
            .expect("open v2 sm");
            let entries = VecStream(VecDeque::from([
                Ok(put_entry(1, "before")),
                Ok(delta_entry(2, &delta)),
                Ok(put_entry(3, "after")),
            ]));
            let err = sm.apply(entries).await.expect_err("v2 must refuse delta");
            assert_eq!(err.kind(), io::ErrorKind::InvalidData);
            assert_eq!(sm.applied_index().await, 1);
        }
    }

    #[tokio::test]
    async fn v3_state_machine_refuses_allocate_reroute_deltas_and_v4_snapshot() {
        let uuid = IndexUuid::from_bytes([0x66; 16]);
        let node = quorix_common::NodeId::new("a").expect("node");
        for (idx, delta) in [
            (
                1u8,
                ClusterStateDelta::AllocateReplica {
                    index_uuid: uuid,
                    shard: 0,
                    node_id: node.clone(),
                },
            ),
            (
                2u8,
                ClusterStateDelta::AllocatePrimary {
                    index_uuid: uuid,
                    shard: 0,
                    node_id: node.clone(),
                    empty: true,
                    accept_data_loss: true,
                    defer_replicas: false,
                },
            ),
            (
                3u8,
                ClusterStateDelta::RerouteBatch {
                    commands: vec![ClusterStateDelta::AllocateReplica {
                        index_uuid: uuid,
                        shard: 0,
                        node_id: node,
                    }],
                },
            ),
        ] {
            let storage = Arc::new(SimStorageIo::new());
            let dir = PathBuf::from(format!("/sm-alloc-v3-{idx}"));
            storage.create_dir_all(&dir).expect("dir");
            let mut sm = QuorixRaftStateMachine::open_with_max_placement_version(
                storage,
                dir,
                IndexUuid::from_bytes([0x01; 16]),
                "test-cluster",
                quorix_common::PRIMARY_TERM_PLACEMENT_VERSION,
            )
            .await
            .expect("open v3 sm");
            let entries = VecStream(VecDeque::from([
                Ok(put_entry(1, "before")),
                Ok(delta_entry(2, &delta)),
                Ok(put_entry(3, "after")),
            ]));
            let err = sm.apply(entries).await.expect_err("v3 must refuse delta");
            assert_eq!(err.kind(), io::ErrorKind::InvalidData);
            assert_eq!(
                err.to_string(),
                placement_version_refusal(
                    quorix_common::HISTORY_PLACEMENT_VERSION,
                    quorix_common::PRIMARY_TERM_PLACEMENT_VERSION
                )
                .to_string()
            );
            assert_eq!(sm.applied_index().await, 1);
        }

        let mut v4_state = ClusterState::empty(IndexUuid::from_bytes([0x01; 16]), "test-cluster");
        v4_state.placement_version = quorix_common::HISTORY_PLACEMENT_VERSION;
        let payload = SnapshotPayload {
            snapshot_id: "s-v4".to_owned(),
            last_applied_log: None,
            last_membership: QMembership::default(),
            data: BTreeMap::new(),
            version: 1,
            cluster_state: Some(SerializableClusterState::from_state(&v4_state)),
        };
        let encoded = crate::codec::encode_envelope(
            &SNAPSHOT_MAGIC,
            &serde_json::to_vec(&payload).expect("encode v4 payload"),
        )
        .expect("encode v4 envelope");
        let err = check_snapshot_placement_version(
            &encoded,
            quorix_common::PRIMARY_TERM_PLACEMENT_VERSION,
        )
        .expect_err("1.0.6 node must refuse v4 snapshot");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    }

    #[tokio::test]
    async fn unknown_cluster_state_delta_stops_apply_without_advancing_log() {
        let storage = Arc::new(SimStorageIo::new());
        let dir = PathBuf::from("/sm-unknown-delta");
        storage.create_dir_all(&dir).expect("dir");
        let mut sm = QuorixRaftStateMachine::open(storage, dir)
            .await
            .expect("open state machine");
        let unknown: EntryResponder<QuorixRaftTypeConfig> = (
            EntryOf::<QuorixRaftTypeConfig> {
                log_id: log_id(2),
                payload: EntryPayload::Normal(RaftCommand::RawMetadata {
                    op: CLUSTER_STATE_DELTA_OP.to_owned(),
                    payload: br#"{"FutureDeltaFromNewerVersion":{"x":1}}"#.to_vec(),
                }),
            },
            None,
        );
        let entries = VecStream(VecDeque::from([
            Ok(put_entry(1, "before")),
            Ok(unknown),
            Ok(put_entry(3, "after")),
        ]));
        let err = sm
            .apply(entries)
            .await
            .expect_err("unknown delta must fail closed");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert_eq!(
            sm.applied_index().await,
            1,
            "last_applied_log must not advance past unknown delta"
        );
    }

    #[tokio::test]
    async fn v4_state_machine_refuses_create_resize_target() {
        let storage = Arc::new(SimStorageIo::new());
        let dir = PathBuf::from("/sm-v4-refuse-create-resize");
        storage.create_dir_all(&dir).expect("dir");
        let mut sm = QuorixRaftStateMachine::open_with_max_placement_version(
            storage,
            dir,
            IndexUuid::from_bytes([0x01; 16]),
            "test-cluster",
            quorix_common::HISTORY_PLACEMENT_VERSION,
        )
        .await
        .expect("open v4 state machine");
        let tgt_uuid = IndexUuid::from_bytes([0x22; 16]);
        let create = ClusterStateDelta::CreateResizeTarget {
            uuid: tgt_uuid,
            name: "tgt".to_owned(),
            settings: quorix_common::IndexSettings::new(1, 0),
            mapping: quorix_common::IndexMapping::default(),
            split: false,
            owner: quorix_common::ResizeOwner {
                target_uuid: tgt_uuid,
                source_uuid: IndexUuid::from_bytes([0x11; 16]),
                owner_node_id: quorix_common::NodeId::new("a").expect("node"),
                owner_process_id: "a-1".to_owned(),
                started_at_ms: 1,
            },
        };
        let entries = VecStream(VecDeque::from([
            Ok(put_entry(1, "before")),
            Ok(delta_entry(2, &create)),
            Ok(put_entry(3, "after")),
        ]));
        let err = sm
            .apply(entries)
            .await
            .expect_err("1.1.1 (v4) must refuse CreateResizeTarget requiring v5");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert_eq!(sm.applied_index().await, 1);
    }
}
