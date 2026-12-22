//! Tier-1 Raft DST conformance suite.

use std::collections::{BTreeMap, BTreeSet};
use std::future::Future;
use std::io::{self, Cursor};
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant};

use openraft::error::{RPCError, ReplicationClosed, StreamingError, Unreachable};
use openraft::network::{RPCOption, RaftNetworkFactory, RaftNetworkV2};
use openraft::raft::{
    AppendEntriesRequest, AppendResult, SnapshotResponse, TransferLeaderRequest,
    TransferLeaderResponse, VoteRequest, VoteResponse,
};
use openraft::type_config::alias::{SnapshotOf, VoteOf};
use openraft::type_config::async_runtime::WatchReceiver;
use openraft::{Config, OptionalSend, ServerState};
use quorix_common::{
    ClusterState, ClusterStateDelta, IndexMapping, IndexSettings, IndexUuid, MetadataStore,
    QuorixError,
};
use quorix_conformance::{RaftDstConfig, parse_seed_arg, run_raft_dst_seed, run_raft_dst_seeds};
use quorix_raft::{
    CanonicalPutMappingDelta, DocMappingGroup, FieldMappingEntry, LOG_FILENAME,
    OpenRaftMetadataStore, QuorixRaftHandle, QuorixRaftNode, QuorixRaftTypeConfig,
};
use quorix_storage::{
    AlignedBuf, OpenFlags, PAGE_SIZE, RandomReadWrite, SimStorageIo, StorageIo, SyncMode,
};
use quorix_transport::{RpcOpcode, TransportFrame, TurmoilSimLink};

#[test]
fn raft_dst_1000_seeds_linearizability_and_election_safety() {
    let config = RaftDstConfig::default();
    let started = Instant::now();
    let batch = run_raft_dst_seeds(0, 1_000, &config);
    let elapsed = started.elapsed();
    println!(
        "1000-seed Raft DST completed in {elapsed:?} ({} acknowledged proposals across {} seeds)",
        batch.total_acknowledged_proposals, batch.seed_count
    );
    assert_eq!(batch.seed_count, 1_000);
    assert_eq!(batch.election_safety_violations, 0);
    assert_eq!(batch.lost_acknowledged_writes, 0);
    assert_eq!(batch.converged_seeds, 1_000);
    assert!(batch.total_acknowledged_proposals >= 1_000);
    assert!(batch.total_torn_tail_recoveries >= 1_000);
    assert!(
        elapsed.as_secs() < 15,
        "1,000-seed DST exceeded 15s debug budget: {elapsed:?}"
    );
}

#[test]
fn raft_dst_same_seed_reproduces_bit_identically() {
    assert_eq!(parse_seed_arg(["--seed", "424242"]), Some(424_242));
    assert_eq!(parse_seed_arg(["--seed=77"]), Some(77));

    let config = RaftDstConfig::default();
    let seed = parse_seed_arg(["--seed", "424242"]).expect("seed parsed");
    let first = run_raft_dst_seed(seed, &config);
    let second = run_raft_dst_seed(seed, &config);

    assert_eq!(first.state_digest, second.state_digest);
    assert_eq!(first.fault_trace, second.fault_trace);
    assert_eq!(first.fault_trace_digest, second.fault_trace_digest);
    assert_eq!(first.term_leaders, second.term_leaders);
    assert_eq!(first, second);
    assert_eq!(first.acknowledged_proposals, second.acknowledged_proposals);
    assert_eq!(first.converged_nodes, 5);
}

type LiveStore = Arc<OpenRaftMetadataStore<SimStorageIo>>;

#[derive(Clone)]
struct NetworkPeer {
    raft: QuorixRaftHandle<SimStorageIo>,
    leader_contact_ms: Arc<AtomicU64>,
}

#[derive(Default)]
struct NetworkFaults {
    down: BTreeSet<u64>,
    blocked: BTreeSet<(u64, u64)>,
}

struct ClusterShared {
    peers: RwLock<BTreeMap<u64, NetworkPeer>>,
    faults: RwLock<NetworkFaults>,
}

impl ClusterShared {
    fn new() -> Self {
        Self {
            peers: RwLock::new(BTreeMap::new()),
            faults: RwLock::new(NetworkFaults::default()),
        }
    }
}

#[derive(Clone)]
struct PartitionedNetworkFactory {
    source: u64,
    shared: Arc<ClusterShared>,
}

impl PartitionedNetworkFactory {
    fn new(source: u64, shared: Arc<ClusterShared>) -> Self {
        Self { source, shared }
    }
}

struct PartitionedNetwork {
    source: u64,
    target: u64,
    shared: Arc<ClusterShared>,
}

impl PartitionedNetwork {
    fn route_check(&self, from: u64, to: u64) -> io::Result<()> {
        let faults = self
            .shared
            .faults
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if faults.down.contains(&from) || faults.down.contains(&to) {
            return Err(io::Error::new(
                io::ErrorKind::NotConnected,
                format!("simulated node down on route {from} -> {to}"),
            ));
        }
        if faults.blocked.contains(&(from, to)) {
            return Err(io::Error::new(
                io::ErrorKind::NotConnected,
                format!("simulated partition blocking route {from} -> {to}"),
            ));
        }
        Ok(())
    }

    fn request_guard(&self) -> io::Result<()> {
        self.route_check(self.source, self.target)
    }

    fn response_guard(&self) -> io::Result<()> {
        self.route_check(self.target, self.source)
    }

    fn peer(&self) -> io::Result<NetworkPeer> {
        self.shared
            .peers
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .get(&self.target)
            .cloned()
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::NotConnected,
                    format!("peer {} is not registered", self.target),
                )
            })
    }
}

fn rpc_unreachable(err: io::Error) -> RPCError<QuorixRaftTypeConfig> {
    RPCError::Unreachable(Unreachable::new(&err))
}

fn streaming_unreachable(err: io::Error) -> StreamingError<QuorixRaftTypeConfig> {
    StreamingError::Unreachable(Unreachable::new(&err))
}

impl RaftNetworkFactory<QuorixRaftTypeConfig> for PartitionedNetworkFactory {
    type Network = PartitionedNetwork;

    async fn new_client(&mut self, target: u64, _node: &QuorixRaftNode) -> Self::Network {
        PartitionedNetwork {
            source: self.source,
            target,
            shared: Arc::clone(&self.shared),
        }
    }
}

impl RaftNetworkV2<QuorixRaftTypeConfig> for PartitionedNetwork {
    type SnapshotData = Cursor<Vec<u8>>;

    async fn append_entries(
        &mut self,
        rpc: AppendEntriesRequest<QuorixRaftTypeConfig>,
        _option: RPCOption,
    ) -> Result<AppendResult<QuorixRaftTypeConfig>, RPCError<QuorixRaftTypeConfig>> {
        self.request_guard().map_err(rpc_unreachable)?;
        let peer = self.peer().map_err(rpc_unreachable)?;
        peer.leader_contact_ms.fetch_add(1, Ordering::Release);
        let result = peer
            .raft
            .append_entries(rpc)
            .await
            .map_err(|err| RPCError::Unreachable(Unreachable::new(&err)));
        self.response_guard().map_err(rpc_unreachable)?;
        result
    }

    async fn vote(
        &mut self,
        rpc: VoteRequest<QuorixRaftTypeConfig>,
        _option: RPCOption,
    ) -> Result<VoteResponse<QuorixRaftTypeConfig>, RPCError<QuorixRaftTypeConfig>> {
        self.request_guard().map_err(rpc_unreachable)?;
        let peer = self.peer().map_err(rpc_unreachable)?;
        let result = peer
            .raft
            .vote(rpc)
            .await
            .map_err(|err| RPCError::Unreachable(Unreachable::new(&err)));
        self.response_guard().map_err(rpc_unreachable)?;
        result
    }

    async fn pre_vote(
        &mut self,
        rpc: VoteRequest<QuorixRaftTypeConfig>,
        _option: RPCOption,
    ) -> Result<VoteResponse<QuorixRaftTypeConfig>, RPCError<QuorixRaftTypeConfig>> {
        self.request_guard().map_err(rpc_unreachable)?;
        let peer = self.peer().map_err(rpc_unreachable)?;
        let result = peer
            .raft
            .pre_vote(rpc)
            .await
            .map_err(|err| RPCError::Unreachable(Unreachable::new(&err)));
        self.response_guard().map_err(rpc_unreachable)?;
        result
    }

    async fn transfer_leader(
        &mut self,
        req: TransferLeaderRequest<QuorixRaftTypeConfig>,
        _option: RPCOption,
    ) -> Result<TransferLeaderResponse<QuorixRaftTypeConfig>, RPCError<QuorixRaftTypeConfig>> {
        self.request_guard().map_err(rpc_unreachable)?;
        let peer = self.peer().map_err(rpc_unreachable)?;
        let result = peer
            .raft
            .handle_transfer_leader(req)
            .await
            .map_err(|err| RPCError::Unreachable(Unreachable::new(&err)));
        self.response_guard().map_err(rpc_unreachable)?;
        result
    }

    async fn full_snapshot(
        &mut self,
        vote: VoteOf<QuorixRaftTypeConfig>,
        snapshot: SnapshotOf<QuorixRaftTypeConfig, Self::SnapshotData>,
        _cancel: impl Future<Output = ReplicationClosed> + OptionalSend + 'static,
        _option: RPCOption,
    ) -> Result<SnapshotResponse<QuorixRaftTypeConfig>, StreamingError<QuorixRaftTypeConfig>> {
        self.request_guard().map_err(streaming_unreachable)?;
        let peer = self.peer().map_err(streaming_unreachable)?;
        peer.leader_contact_ms.fetch_add(1, Ordering::Release);
        let result = peer
            .raft
            .install_full_snapshot(vote, snapshot)
            .await
            .map_err(|err| StreamingError::Unreachable(Unreachable::new(&err)));
        self.response_guard().map_err(streaming_unreachable)?;
        result
    }
}

struct LiveCluster {
    shared: Arc<ClusterShared>,
    slots: BTreeMap<u64, Arc<Mutex<Option<LiveStore>>>>,
    storages: BTreeMap<u64, (Arc<SimStorageIo>, PathBuf)>,
    config: Arc<Config>,
    cluster_uuid: IndexUuid,
    cluster_name: String,
}

impl LiveCluster {
    fn new(config: Arc<Config>, cluster_uuid: IndexUuid, cluster_name: &str) -> Self {
        let shared = Arc::new(ClusterShared::new());
        let mut slots = BTreeMap::new();
        for id in 1u64..=5 {
            slots.insert(id, Arc::new(Mutex::new(None)));
        }
        Self {
            shared,
            slots,
            storages: BTreeMap::new(),
            config,
            cluster_uuid,
            cluster_name: cluster_name.to_owned(),
        }
    }

    async fn boot_node(&mut self, id: u64) {
        let storage = Arc::new(SimStorageIo::new());
        let dir = PathBuf::from(format!("/raft-live-node-{id}"));
        storage
            .create_dir_all(&dir)
            .expect("create live simulated node directory");
        let factory = PartitionedNetworkFactory::new(id, Arc::clone(&self.shared));
        let store = Arc::new(
            OpenRaftMetadataStore::open(
                Arc::clone(&storage),
                dir.clone(),
                id,
                self.cluster_uuid,
                self.cluster_name.clone(),
                Arc::clone(&self.config),
                factory,
            )
            .await
            .expect("open live OpenRaftMetadataStore"),
        );
        self.register_peer(id, &store);
        self.storages.insert(id, (storage, dir));
        *self
            .slots
            .get(&id)
            .expect("slot exists")
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(Arc::clone(&store));
    }

    fn register_peer(&self, id: u64, store: &LiveStore) {
        self.shared
            .peers
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .insert(
                id,
                NetworkPeer {
                    raft: store.raft().clone(),
                    leader_contact_ms: store.leader_contact_handle(),
                },
            );
    }

    fn try_store(&self, id: u64) -> Option<LiveStore> {
        self.slots
            .get(&id)?
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }

    fn store(&self, id: u64) -> LiveStore {
        self.try_store(id)
            .unwrap_or_else(|| panic!("live node {id} is not running"))
    }

    fn all_stores(&self) -> Option<Vec<(u64, LiveStore)>> {
        let mut stores = Vec::with_capacity(5);
        for id in 1u64..=5 {
            stores.push((id, self.try_store(id)?));
        }
        Some(stores)
    }

    fn leader_store(&self) -> Option<(u64, LiveStore)> {
        for id in 1u64..=5 {
            if let Some(store) = self.try_store(id) {
                let metrics = store.raft().metrics().borrow_watched().clone();
                if metrics.state == ServerState::Leader
                    && metrics.current_leader == Some(id)
                    && metrics.last_applied.is_some()
                {
                    return Some((id, store));
                }
            }
        }
        None
    }

    async fn wait_for_leader(&self, excluded: &[u64], min_term: u64, timeout: Duration) -> u64 {
        let deadline = Instant::now() + timeout;
        loop {
            for id in 1u64..=5 {
                if excluded.contains(&id) {
                    continue;
                }
                let Some(store) = self.try_store(id) else {
                    continue;
                };
                let metrics = store.raft().metrics().borrow_watched().clone();
                if metrics.state == ServerState::Leader
                    && metrics.current_leader == Some(id)
                    && metrics.current_term >= min_term
                    && metrics.last_applied.is_some()
                {
                    return id;
                }
            }
            assert!(
                Instant::now() < deadline,
                "timed out waiting for live OpenRaft leader (excluded={excluded:?}, min_term={min_term})"
            );
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    }

    async fn wait_for_voter_count(&self, expected: usize, timeout: Duration) {
        let deadline = Instant::now() + timeout;
        loop {
            if let Some((_, leader)) = self.leader_store() {
                let metrics = leader.raft().metrics().borrow_watched().clone();
                let voter_count = metrics.membership_config.membership().voter_ids().count();
                if voter_count == expected {
                    return;
                }
            }
            assert!(
                Instant::now() < deadline,
                "timed out waiting for {expected} live Raft voters"
            );
            tokio::time::sleep(Duration::from_millis(15)).await;
        }
    }

    async fn wait_for_all_equal(&self, min_state_version: u64, timeout: Duration) {
        let deadline = Instant::now() + timeout;
        loop {
            if let Some(stores) = self.all_stores() {
                let states: Vec<Arc<ClusterState>> = stores
                    .iter()
                    .map(|(_, store)| store.current_state())
                    .collect();
                let first = &states[0];
                let all_equal = states
                    .iter()
                    .all(|state| cluster_states_equal(first, state));
                let min_version = states
                    .iter()
                    .map(|state| state.state_version)
                    .min()
                    .unwrap_or(0);
                if all_equal && min_version >= min_state_version {
                    return;
                }
            }
            assert!(
                Instant::now() < deadline,
                "timed out waiting for live OpenRaft state convergence at version >= {min_state_version}"
            );
            tokio::time::sleep(Duration::from_millis(15)).await;
        }
    }

    async fn promote_learner(&self, id: u64, timeout: Duration) {
        let deadline = Instant::now() + timeout;
        let node_info = QuorixRaftNode::new(
            id,
            format!("127.0.0.1:{}", 29300 + id),
            format!("127.0.0.1:{}", 29400 + id),
        );
        let leader_id = self.wait_for_leader(&[], 0, timeout).await;
        let leader = self.store(leader_id);
        let add_result =
            tokio::time::timeout(timeout, leader.raft().add_learner(id, node_info, true))
                .await
                .unwrap_or_else(|_| panic!("timed out adding learner {id}"))
                .unwrap_or_else(|err| panic!("add_learner({id}) failed: {err}"));

        let mut last_error = None;
        loop {
            let Some((_, current_leader)) = self.leader_store() else {
                assert!(
                    Instant::now() < deadline,
                    "timed out waiting for leader while promoting learner {id}: {last_error:?}"
                );
                tokio::time::sleep(Duration::from_millis(15)).await;
                continue;
            };
            match current_leader.promote_voter_strict(id, 64).await {
                Ok(voters) if voters.contains(&id) => {
                    println!(
                        "promoted learner {id} (add_catchup_ok=true, voters={voters:?}, add_log_id={:?})",
                        add_result.log_id
                    );
                    return;
                }
                Ok(voters) => {
                    last_error = Some(format!("voter set {voters:?} missing {id}"));
                }
                Err(err) => {
                    last_error = Some(err.to_string());
                }
            }
            assert!(
                Instant::now() < deadline,
                "timed out promoting learner {id}: {last_error:?}"
            );
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    }

    fn isolate_symmetric(&self, group: &[u64], rest: &[u64]) {
        let mut faults = self
            .shared
            .faults
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        for &a in group {
            for &b in rest {
                faults.blocked.insert((a, b));
                faults.blocked.insert((b, a));
            }
        }
    }

    fn heal_all(&self) {
        self.shared
            .faults
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .blocked
            .clear();
    }

    async fn crash_nodes_simultaneously(&self, ids: &[u64]) {
        {
            let mut faults = self
                .shared
                .faults
                .write()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let mut peers = self
                .shared
                .peers
                .write()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            for id in ids {
                faults.down.insert(*id);
                peers.remove(id);
            }
        }
        for id in ids {
            let store = self
                .slots
                .get(id)
                .expect("crash slot exists")
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .take();
            if let Some(store) = store {
                let _ = tokio::time::timeout(Duration::from_secs(2), store.raft().shutdown()).await;
            }
        }
    }

    async fn inject_torn_tail_and_power_loss(&self, id: u64, seed: u64) {
        let (storage, dir) = self
            .storages
            .get(&id)
            .cloned()
            .unwrap_or_else(|| panic!("storage for node {id} exists"));
        let path = dir.join(LOG_FILENAME);
        let file = storage
            .open_buffered(&path, OpenFlags::read_write_create())
            .await
            .expect("open live torn WAL tail");
        let end = file.len().await.expect("live WAL length");
        let mut junk = vec![b'Q', b'L', b'O', b'G', 0xFF, 0x00, 0x00, 0x00];
        let extra = 24 + (seed as usize % 37);
        junk.extend(std::iter::repeat_n(0xAB, extra));
        let mut buffer = AlignedBuf::new_unpooled(junk.len().next_multiple_of(PAGE_SIZE));
        buffer
            .write_from_slice(&junk)
            .expect("copy live torn WAL tail");
        let (result, _buffer) = file.write_at(end, buffer, SyncMode::None).await;
        result.expect("write live torn WAL tail");
        drop(file);
        let _report = storage.simulate_power_loss(seed);
    }

    async fn restart_node(&self, id: u64) {
        let (storage, dir) = self
            .storages
            .get(&id)
            .cloned()
            .unwrap_or_else(|| panic!("storage for node {id} exists"));
        let factory = PartitionedNetworkFactory::new(id, Arc::clone(&self.shared));
        let store = Arc::new(
            OpenRaftMetadataStore::open(
                storage,
                dir,
                id,
                self.cluster_uuid,
                self.cluster_name.clone(),
                Arc::clone(&self.config),
                factory,
            )
            .await
            .unwrap_or_else(|err| panic!("restart node {id} failed: {err}")),
        );
        self.register_peer(id, &store);
        *self
            .slots
            .get(&id)
            .expect("restart slot exists")
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(store);
        self.shared
            .faults
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .down
            .remove(&id);
    }

    async fn shutdown_all(&self) {
        for id in 1u64..=5 {
            let store = self
                .slots
                .get(&id)
                .expect("shutdown slot exists")
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .take();
            if let Some(store) = store {
                let _ = tokio::time::timeout(Duration::from_secs(2), store.raft().shutdown()).await;
            }
        }
    }
}

struct ElectionMonitor {
    stop: Arc<AtomicBool>,
    violation: Arc<Mutex<Option<String>>>,
    handle: tokio::task::JoinHandle<()>,
}

impl ElectionMonitor {
    fn start(shared: Arc<ClusterShared>) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let violation = Arc::new(Mutex::new(None));
        let stop_task = Arc::clone(&stop);
        let violation_task = Arc::clone(&violation);
        let handle = tokio::spawn(async move {
            let mut term_leaders: BTreeMap<u64, u64> = BTreeMap::new();
            loop {
                if stop_task.load(Ordering::Acquire) {
                    break;
                }
                let peers: Vec<(u64, QuorixRaftHandle<SimStorageIo>)> = {
                    let guard = shared
                        .peers
                        .read()
                        .unwrap_or_else(|poisoned| poisoned.into_inner());
                    guard
                        .iter()
                        .map(|(id, peer)| (*id, peer.raft.clone()))
                        .collect()
                };
                for (id, raft) in peers {
                    let metrics = raft.metrics().borrow_watched().clone();
                    if metrics.state == ServerState::Leader && metrics.current_leader == Some(id) {
                        if let Some(&existing) = term_leaders.get(&metrics.current_term) {
                            if existing != id {
                                *violation_task
                                    .lock()
                                    .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(
                                    format!(
                                        "election safety violated in term {}: node {} and node {} both claimed leadership",
                                        metrics.current_term, existing, id
                                    ),
                                );
                                return;
                            }
                        } else {
                            term_leaders.insert(metrics.current_term, id);
                        }
                    }
                }
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        });
        Self {
            stop,
            violation,
            handle,
        }
    }

    fn assert_safe(&self) {
        if let Some(message) = self
            .violation
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
        {
            panic!("{message}");
        }
    }

    async fn shutdown(self) {
        self.stop.store(true, Ordering::Release);
        let _ = self.handle.await;
    }
}

fn live_raft_config(cluster_name: &str) -> Arc<Config> {
    Arc::new(
        Config {
            cluster_name: cluster_name.to_owned(),
            heartbeat_interval: 60,
            election_timeout_min: 300,
            election_timeout_max: 600,
            ..Default::default()
        }
        .validate()
        .expect("valid live raft config"),
    )
}

fn uuid_from_u64(value: u64) -> IndexUuid {
    let mut bytes = [0u8; 16];
    bytes[..8].copy_from_slice(&value.to_le_bytes());
    IndexUuid::from_bytes(bytes)
}

fn cluster_states_equal(a: &ClusterState, b: &ClusterState) -> bool {
    a.cluster_uuid == b.cluster_uuid
        && a.cluster_name == b.cluster_name
        && a.state_version == b.state_version
        && a.cluster_version == b.cluster_version
        && a.security_epoch == b.security_epoch
        && a.indices == b.indices
        && a.indices_by_name == b.indices_by_name
        && a.component_templates == b.component_templates
        && a.index_templates == b.index_templates
        && a.legacy_templates == b.legacy_templates
        && a.aliases == b.aliases
        && a.data_streams == b.data_streams
        && a.ingest_pipelines == b.ingest_pipelines
}

fn make_mapping_delta(index_name: &str, field_name: &str) -> CanonicalPutMappingDelta {
    CanonicalPutMappingDelta::new(
        index_name,
        vec![
            DocMappingGroup::new(
                format!("doc-{field_name}"),
                0,
                vec![FieldMappingEntry::new(field_name, "keyword")],
            )
            .expect("valid canonical doc mapping group"),
        ],
    )
    .expect("valid canonical put mapping delta")
}

/// `true` for the typed-by-text rejection a follower returns when a proposal reaches it after
/// leadership moved. Nothing was proposed in that case, so the write may be retried safely.
fn is_not_leader_rejection(err: &QuorixError) -> bool {
    matches!(
        err,
        QuorixError::ServiceUnavailable { reason } if reason.contains("is not Raft leader")
    )
}

/// How long a client keeps re-resolving the leader after "not leader" rejections.
const LEADER_RETRY_BUDGET: Duration = Duration::from_secs(20);

/// Proposes every mapping field concurrently against the current leader, like a real client:
/// proposals rejected because leadership moved (a loaded machine can legitimately trigger an
/// election) are re-sent to the freshly resolved leader until `LEADER_RETRY_BUDGET` expires.
/// Any other error fails the test.
async fn apply_mappings_concurrently(
    cluster: &LiveCluster,
    excluded: &[u64],
    index_name: &str,
    fields: &[String],
) -> Vec<CanonicalPutMappingDelta> {
    let deadline = Instant::now() + LEADER_RETRY_BUDGET;
    let mut pending: Vec<String> = fields.to_vec();
    let mut committed = Vec::with_capacity(fields.len());
    loop {
        let leader_id = cluster
            .wait_for_leader(excluded, 0, Duration::from_secs(5))
            .await;
        let store = cluster.store(leader_id);
        let mut handles = Vec::with_capacity(pending.len());
        for field in &pending {
            let store = Arc::clone(&store);
            let delta = make_mapping_delta(index_name, field);
            let field = field.clone();
            handles.push((
                field,
                tokio::spawn(async move {
                    store
                        .apply_mapping_groups(delta.clone())
                        .await
                        .map(|result| {
                            assert!(
                                !result.outcomes.is_empty(),
                                "concurrent mapping delta produced no outcomes"
                            );
                            delta
                        })
                }),
            ));
        }
        let mut retry = Vec::new();
        for (field, handle) in handles {
            match handle.await.expect("concurrent mapping task join") {
                Ok(delta) => committed.push(delta),
                Err(err) if is_not_leader_rejection(&err) => retry.push(field),
                Err(err) => panic!("concurrent PutMappingGroups proposal must commit: {err}"),
            }
        }
        if retry.is_empty() {
            return committed;
        }
        assert!(
            Instant::now() < deadline,
            "no stable leader accepted {retry:?} within {LEADER_RETRY_BUDGET:?}"
        );
        pending = retry;
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn raft_dst_live_5node_openraft_partition_crash_and_learner_promotion() {
    let cluster_name = "live-5node";
    let cluster = {
        let mut cluster = LiveCluster::new(
            live_raft_config(cluster_name),
            uuid_from_u64(0x8701),
            cluster_name,
        );
        for id in 1u64..=5 {
            cluster.boot_node(id).await;
        }
        let mut membership = BTreeMap::new();
        for id in 1u64..=3 {
            membership.insert(
                id,
                QuorixRaftNode::new(
                    id,
                    format!("127.0.0.1:{}", 29300 + id),
                    format!("127.0.0.1:{}", 29400 + id),
                ),
            );
        }
        cluster
            .store(1)
            .raft()
            .initialize(membership)
            .await
            .expect("initialize 3-voter live cluster");
        cluster
    };

    let monitor = ElectionMonitor::start(Arc::clone(&cluster.shared));
    cluster.promote_learner(4, Duration::from_secs(6)).await;
    cluster.promote_learner(5, Duration::from_secs(6)).await;
    cluster
        .wait_for_voter_count(5, Duration::from_secs(6))
        .await;

    let index_name = "events-live";
    let create_deadline = Instant::now() + LEADER_RETRY_BUDGET;
    loop {
        let initial_leader_id = cluster
            .wait_for_leader(&[], 0, Duration::from_secs(5))
            .await;
        let result = cluster
            .store(initial_leader_id)
            .apply_delta(ClusterStateDelta::CreateIndex {
                uuid: uuid_from_u64(0x8702),
                name: index_name.to_owned(),
                settings: IndexSettings::default(),
                mapping: IndexMapping::default(),
                shards: Vec::new(),
            })
            .await;
        match result {
            Ok(_) => break,
            Err(err) if is_not_leader_rejection(&err) => {
                assert!(
                    Instant::now() < create_deadline,
                    "no stable leader accepted CreateIndex within {LEADER_RETRY_BUDGET:?}"
                );
                tokio::time::sleep(Duration::from_millis(25)).await;
            }
            Err(err) => panic!("CreateIndex on live 5-node cluster: {err}"),
        }
    }
    cluster.wait_for_all_equal(1, Duration::from_secs(5)).await;

    let mut acknowledged_fields: Vec<String> = Vec::new();
    let batch1: Vec<String> = (0..6).map(|i| format!("batch1_field_{i}")).collect();
    let _ = apply_mappings_concurrently(&cluster, &[], index_name, &batch1).await;
    acknowledged_fields.extend(batch1.iter().cloned());
    let expected_after_batch1 = 1 + acknowledged_fields.len() as u64;
    cluster
        .wait_for_all_equal(expected_after_batch1, Duration::from_secs(5))
        .await;
    monitor.assert_safe();

    // Minority leader isolation: isolate current leader together with one follower from the
    // remaining 3-node majority.
    let leader_id = cluster
        .wait_for_leader(&[], 0, Duration::from_secs(5))
        .await;
    let old_term = cluster
        .store(leader_id)
        .raft()
        .metrics()
        .borrow_watched()
        .current_term;
    let companion = if leader_id == 1 { 2 } else { 1 };
    let group = vec![leader_id, companion];
    let rest: Vec<u64> = (1u64..=5).filter(|id| !group.contains(id)).collect();
    cluster.isolate_symmetric(&group, &rest);

    let _majority_leader_id = cluster
        .wait_for_leader(&group, old_term + 1, Duration::from_secs(5))
        .await;
    let stale_field = "stale_minority_write";
    let stale_delta = make_mapping_delta(index_name, stale_field);
    let old_leader = cluster.store(leader_id);
    let stale_result = tokio::time::timeout(
        Duration::from_millis(300),
        old_leader.apply_mapping_groups(stale_delta),
    )
    .await;
    assert!(
        matches!(stale_result, Err(_) | Ok(Err(_))),
        "isolated minority leader must not acknowledge writes: {stale_result:?}"
    );

    let partition_batch: Vec<String> = (0..3).map(|i| format!("partition_field_{i}")).collect();
    let _ = apply_mappings_concurrently(&cluster, &group, index_name, &partition_batch).await;
    acknowledged_fields.extend(partition_batch.iter().cloned());
    let expected_after_partition = 1 + acknowledged_fields.len() as u64;
    monitor.assert_safe();

    cluster.heal_all();
    cluster
        .wait_for_all_equal(expected_after_partition, Duration::from_secs(8))
        .await;
    monitor.assert_safe();

    for id in 1u64..=5 {
        let state = cluster.store(id).current_state();
        let meta = state
            .index_by_name(index_name)
            .expect("index exists during partition convergence check");
        assert!(
            !meta.mapping.fields.contains_key(stale_field),
            "unacknowledged stale minority write leaked on node {id}"
        );
    }

    // Simultaneous 2-node crash (including the current leader) while a 3-node quorum stays
    // available, then restart both nodes after torn-WAL power-loss recovery.
    let crash_leader_id = cluster
        .wait_for_leader(&[], 0, Duration::from_secs(5))
        .await;
    let crash_follower = (1u64..=5)
        .find(|id| *id != crash_leader_id)
        .expect("another node to crash alongside leader");
    let crashed = vec![crash_leader_id, crash_follower];
    cluster.crash_nodes_simultaneously(&crashed).await;
    let _survivor_leader_id = cluster
        .wait_for_leader(&crashed, 0, Duration::from_secs(6))
        .await;
    let crash_batch: Vec<String> = (0..2).map(|i| format!("crash_field_{i}")).collect();
    let _ = apply_mappings_concurrently(&cluster, &crashed, index_name, &crash_batch).await;
    acknowledged_fields.extend(crash_batch.iter().cloned());
    monitor.assert_safe();

    for (offset, id) in crashed.iter().enumerate() {
        cluster
            .inject_torn_tail_and_power_loss(*id, 0x8700_1000 + offset as u64)
            .await;
    }
    for id in &crashed {
        cluster.restart_node(*id).await;
    }

    let expected_final_version = 1 + acknowledged_fields.len() as u64;
    cluster
        .wait_for_all_equal(expected_final_version, Duration::from_secs(10))
        .await;
    monitor.assert_safe();

    let final_leader_id = cluster
        .wait_for_leader(&[], 0, Duration::from_secs(5))
        .await;
    let final_leader = cluster.store(final_leader_id);
    let final_metrics = final_leader.raft().metrics().borrow_watched().clone();
    let final_voters: BTreeSet<u64> = final_metrics
        .membership_config
        .membership()
        .voter_ids()
        .collect();
    assert_eq!(final_voters, BTreeSet::from([1, 2, 3, 4, 5]));

    for id in 1u64..=5 {
        let state = cluster.store(id).current_state();
        assert_eq!(
            state.state_version, expected_final_version,
            "node {id} state_version did not converge"
        );
        let meta = state
            .index_by_name(index_name)
            .unwrap_or_else(|| panic!("node {id} missing index {index_name}"));
        assert_eq!(
            meta.mapping.version,
            1 + acknowledged_fields.len() as u64,
            "node {id} mapping_version mismatch"
        );
        for field in &acknowledged_fields {
            assert!(
                meta.mapping.fields.contains_key(field),
                "node {id} missing acknowledged field {field}"
            );
        }
        assert!(
            !meta.mapping.fields.contains_key(stale_field),
            "node {id} retained unacknowledged stale minority field"
        );
    }

    monitor.assert_safe();
    monitor.shutdown().await;
    cluster.shutdown_all().await;
}

const TURMOIL_PORT: u16 = 9300;

#[derive(Debug, Clone, PartialEq, Eq)]
struct TurmoilDstReport {
    seed: u64,
    digest: u64,
    sent: u64,
    received: u64,
    responses: u64,
    steps: u64,
}

struct WireCollector {
    digest: u64,
    sent: u64,
    received: u64,
    responses: u64,
}

impl WireCollector {
    fn new() -> Self {
        Self {
            digest: 0xcbf2_9ce4_8422_2325,
            sent: 0,
            received: 0,
            responses: 0,
        }
    }

    fn mix_bytes(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.digest ^= u64::from(byte);
            self.digest = self.digest.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }

    fn mix_u64(&mut self, value: u64) {
        self.mix_bytes(&value.to_le_bytes());
    }

    fn record(
        &mut self,
        event_kind: u64,
        from: u64,
        to: u64,
        seq: u64,
        opcode: RpcOpcode,
        payload: &[u8],
    ) {
        self.mix_u64(event_kind);
        self.mix_u64(from);
        self.mix_u64(to);
        self.mix_u64(seq);
        self.mix_u64(u64::from(opcode.as_u16()));
        self.mix_u64(payload.len() as u64);
        self.mix_bytes(payload);
        match event_kind {
            0 => self.sent = self.sent.saturating_add(1),
            1 => self.received = self.received.saturating_add(1),
            _ => self.responses = self.responses.saturating_add(1),
        }
    }
}

fn quorix_to_io(err: impl std::fmt::Display) -> io::Error {
    io::Error::other(err.to_string())
}

async fn run_turmoil_wire_node(
    id: u64,
    collector: Arc<Mutex<WireCollector>>,
) -> turmoil::Result<()> {
    let bind_addr = SocketAddr::new(IpAddr::V4(Ipv4Addr::UNSPECIFIED), TURMOIL_PORT);
    let placeholder = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), TURMOIL_PORT);
    let link = TurmoilSimLink::bind(bind_addr, placeholder)
        .await
        .map_err(quorix_to_io)?;
    let mut peers = Vec::new();
    for peer_id in 1u64..=5 {
        if peer_id == id {
            continue;
        }
        let host = format!("node-{peer_id}");
        let addr = SocketAddr::new(turmoil::lookup(host.as_str()), TURMOIL_PORT);
        peers.push((peer_id, addr));
    }

    let mut seq = 0u64;
    let mut send_interval = Box::pin(tokio::time::sleep(Duration::from_millis(35)));
    loop {
        tokio::select! {
            received = link.recv_frame_from() => {
                let (frame, from) = received.map_err(quorix_to_io)?;
                let payload = frame.payload;
                if payload.len() >= 25 {
                    let source_id = u64::from_le_bytes(payload[1..9].try_into().expect("node id"));
                    let seq = u64::from_le_bytes(payload[9..17].try_into().expect("seq"));
                    let term = u64::from_le_bytes(payload[17..25].try_into().expect("term"));
                    let request_kind = payload[0];
                    {
                        let mut log = collector.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
                        log.record(1, source_id, id, seq, frame.header.opcode, &payload);
                    }
                    if request_kind == 0 {
                        let mut response_payload = Vec::with_capacity(25);
                        response_payload.push(1);
                        response_payload.extend_from_slice(&id.to_le_bytes());
                        response_payload.extend_from_slice(&seq.to_le_bytes());
                        response_payload.extend_from_slice(&term.to_le_bytes());
                        let response = TransportFrame::new(frame.header.opcode, response_payload.clone());
                        let _ = link.send_frame_to(&response, from).await;
                        let mut log = collector.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
                        log.record(2, id, source_id, seq, frame.header.opcode, &response_payload);
                    }
                }
            }
            () = &mut send_interval => {
                seq = seq.saturating_add(1);
                let term = 1 + (seq % 5);
                for (peer_id, peer_addr) in &peers {
                    let opcode = match seq % 3 {
                        0 => RpcOpcode::Raft,
                        1 => RpcOpcode::Control,
                        _ => RpcOpcode::Raft,
                    };
                    let mut payload = Vec::with_capacity(25);
                    payload.push(0);
                    payload.extend_from_slice(&id.to_le_bytes());
                    payload.extend_from_slice(&seq.to_le_bytes());
                    payload.extend_from_slice(&term.to_le_bytes());
                    let frame = TransportFrame::new(opcode, payload.clone());
                    let _ = link.send_frame_to(&frame, *peer_addr).await;
                    let mut log = collector.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
                    log.record(0, id, *peer_id, seq, opcode, &payload);
                }
                send_interval.as_mut().reset(
                    tokio::time::Instant::now() + Duration::from_millis(35),
                );
            }
        }
    }
}

fn run_turmoil_wire_dst(seed: u64) -> TurmoilDstReport {
    let mut builder = turmoil::Builder::new();
    builder
        .rng_seed(seed)
        .tick_duration(Duration::from_millis(10))
        .min_message_latency(Duration::from_millis(1))
        .max_message_latency(Duration::from_millis(4));
    let mut sim = builder.build();
    let collector = Arc::new(Mutex::new(WireCollector::new()));
    for id in 1u64..=5 {
        let collector = Arc::clone(&collector);
        sim.host(format!("node-{id}"), move || {
            let collector = Arc::clone(&collector);
            async move { run_turmoil_wire_node(id, collector).await }
        });
    }

    let steps = 150u64;
    for step in 0..steps {
        if step == 25 {
            for a in [1u64, 2] {
                for b in [3u64, 4, 5] {
                    sim.partition(format!("node-{a}"), format!("node-{b}"));
                }
            }
        } else if step == 65 {
            for a in [1u64, 2] {
                for b in [3u64, 4, 5] {
                    sim.repair(format!("node-{a}"), format!("node-{b}"));
                }
            }
        } else if step == 90 {
            for b in [1u64, 2, 3, 4] {
                sim.partition_oneway("node-5", format!("node-{b}"));
            }
        } else if step == 120 {
            for b in [1u64, 2, 3, 4] {
                sim.repair_oneway("node-5", format!("node-{b}"));
            }
        }
        let _finished = sim.step().expect("turmoil step succeeds");
    }

    let log = collector
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    TurmoilDstReport {
        seed,
        digest: log.digest,
        sent: log.sent,
        received: log.received,
        responses: log.responses,
        steps,
    }
}

#[test]
fn raft_dst_turmoil_5node_consensus_wire_determinism() {
    let seed = 0x8700_5151;
    let first = run_turmoil_wire_dst(seed);
    let second = run_turmoil_wire_dst(seed);
    assert_eq!(first, second);
    assert_eq!(first.digest, second.digest);
    assert!(
        first.sent >= 100,
        "expected sustained wire traffic: {first:?}"
    );
    assert!(
        first.received > 0,
        "expected delivered wire frames: {first:?}"
    );
    assert!(first.responses > 0, "expected response frames: {first:?}");
}
