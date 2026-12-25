//! Shared helpers of the integration tests: booting nodes, starting elections and waiting.
//!
//! Nothing here depends on time. Elections never start by themselves (`enable_elect: false`),
//! the tests start them with `trigger().elect()`. The one limit, [`HANG_LIMIT`], only turns a
//! hang into a failure.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use openraft::type_config::async_runtime::WatchReceiver;
use openraft::{Config, RaftMetrics};
use quorix_common::{
    ClusterState, ClusterStateDelta, IndexMapping, IndexSettings, IndexUuid, MetadataStore,
};
use quorix_raft::{
    LocalClusterRouter, OpenRaftMetadataStore, QuorixRaftNode, QuorixRaftTypeConfig,
};
use quorix_storage::{SimStorageIo, StorageIo};

/// Longest any wait may last. It is no check, only a guard against a hang.
pub const HANG_LIMIT: Duration = Duration::from_secs(60);

/// Leader lease of [`base_config`]: a vote is refused for this long after the last heartbeat.
pub const LEASE: Duration = Duration::from_millis(60_000);

pub type Store = Arc<OpenRaftMetadataStore<SimStorageIo>>;
pub type Router = LocalClusterRouter<SimStorageIo>;
/// A node, its storage and its directory.
pub type ClusterNode = (Store, Arc<SimStorageIo>, PathBuf);

pub fn uuid_from_u64(v: u64) -> IndexUuid {
    let mut bytes = [0u8; 16];
    bytes[..8].copy_from_slice(&v.to_le_bytes());
    IndexUuid::from_bytes(bytes)
}

/// A config where nothing elects by itself. The election timeouts only set the leader lease.
pub fn base_config(cluster_name: &str) -> Config {
    Config {
        cluster_name: cluster_name.to_owned(),
        heartbeat_interval: 50,
        election_timeout_min: 30_000,
        election_timeout_max: 60_000,
        enable_elect: false,
        ..Default::default()
    }
}

pub fn raft_config(config: Config) -> Arc<Config> {
    Arc::new(config.validate().expect("valid raft config"))
}

pub fn test_raft_config(cluster_name: &str) -> Arc<Config> {
    raft_config(base_config(cluster_name))
}

pub fn raft_node(id: u64) -> QuorixRaftNode {
    QuorixRaftNode::new(
        id,
        format!("127.0.0.1:{}", 9300 + id),
        format!("127.0.0.1:{}", 9400 + id),
    )
}

/// Opens (or reopens, on the same storage) one node and registers it on the router.
pub async fn open_node(
    router: &Router,
    storage: Arc<SimStorageIo>,
    dir: PathBuf,
    node_id: u64,
    cluster_uuid: IndexUuid,
    cluster_name: &str,
    config: Arc<Config>,
) -> ClusterNode {
    storage.create_dir_all(&dir).expect("create_dir_all");
    let store = Arc::new(
        OpenRaftMetadataStore::open(
            Arc::clone(&storage),
            dir.clone(),
            node_id,
            cluster_uuid,
            cluster_name,
            config,
            router.factory_for(node_id),
        )
        .await
        .expect("open OpenRaftMetadataStore"),
    );
    router
        .register(node_id, store.raft().clone(), store.leader_contact_handle())
        .await;
    (store, storage, dir)
}

/// Opens a fresh node with its own storage in `/raft-node-<id>`.
pub async fn open_fresh_node(
    router: &Router,
    node_id: u64,
    cluster_uuid: IndexUuid,
    cluster_name: &str,
    config: Arc<Config>,
) -> ClusterNode {
    open_node(
        router,
        Arc::new(SimStorageIo::new()),
        PathBuf::from(format!("/raft-node-{node_id}")),
        node_id,
        cluster_uuid,
        cluster_name,
        config,
    )
    .await
}

/// True when the node leads and has applied an entry of its own term, which is the point
/// where a new leader accepts writes.
fn leads_with_own_term(m: &RaftMetrics<QuorixRaftTypeConfig>, id: u64) -> bool {
    m.state == openraft::ServerState::Leader
        && m.current_leader == Some(id)
        && m.last_applied.as_ref().is_some_and(|applied| {
            applied.leader_id.term == m.current_term && applied.leader_id.node_id == id
        })
}

/// Starts an election on `store` and waits until it leads and has applied an entry of its term.
pub async fn elect<S: StorageIo>(store: &OpenRaftMetadataStore<S>) {
    store
        .raft()
        .trigger()
        .elect(false)
        .await
        .expect("start an election");
    let id = store.node_id();
    store
        .raft()
        .wait(Some(HANG_LIMIT))
        .metrics(
            move |m| leads_with_own_term(m, id),
            "leader with an applied entry of its own term",
        )
        .await
        .unwrap_or_else(|err| panic!("node {id} did not become a working leader: {err}"));
}

/// Boots nodes 1, 2 and 3, initializes the cluster on node 1 and elects it.
pub async fn boot_three_node_cluster(
    cluster_uuid: IndexUuid,
    cluster_name: &str,
) -> (Router, Vec<ClusterNode>, usize) {
    boot_three_node_cluster_with(cluster_uuid, cluster_name, test_raft_config(cluster_name)).await
}

pub async fn boot_three_node_cluster_with(
    cluster_uuid: IndexUuid,
    cluster_name: &str,
    config: Arc<Config>,
) -> (Router, Vec<ClusterNode>, usize) {
    let router = Router::new();
    let mut nodes = Vec::new();
    let mut membership = BTreeMap::new();
    for id in 1u64..=3 {
        nodes.push(
            open_fresh_node(&router, id, cluster_uuid, cluster_name, Arc::clone(&config)).await,
        );
        membership.insert(id, raft_node(id));
    }
    nodes[0]
        .0
        .raft()
        .initialize(membership)
        .await
        .expect("initialize 3-node cluster");
    elect(&nodes[0].0).await;
    (router, nodes, 0)
}

/// Waits until `condition` holds. It returns `Err(state)` while it does not, and the last
/// state is in the panic message. It yields instead of sleeping, so use it only for a
/// condition that other tasks bring about without a timer, and prefer `Raft::wait`.
pub async fn wait_for<F, Fut>(what: &str, mut condition: F)
where
    F: FnMut() -> Fut,
    Fut: std::future::Future<Output = Result<(), String>>,
{
    let started = std::time::Instant::now();
    loop {
        let Err(state) = condition().await else {
            return;
        };
        assert!(
            started.elapsed() < HANG_LIMIT,
            "gave up waiting for {what}; last state: {state}"
        );
        tokio::task::yield_now().await;
    }
}

/// Waits until every given node has applied the log entry `index`.
pub async fn wait_applied<'a>(stores: impl IntoIterator<Item = &'a Store>, index: u64) {
    for store in stores {
        store
            .raft()
            .wait(Some(HANG_LIMIT))
            .applied_index_at_least(Some(index), "entry applied")
            .await
            .unwrap_or_else(|err| {
                panic!(
                    "node {} did not apply entry {index}: {err}",
                    store.node_id()
                )
            });
    }
}

/// Waits until every node has published `state_version` or later.
pub async fn wait_state_version(nodes: &[ClusterNode], version: u64) {
    for (store, _, _) in nodes {
        store
            .wait_for_state_version(version, HANG_LIMIT)
            .await
            .unwrap_or_else(|err| {
                panic!(
                    "node {} did not reach state_version {version}: {err}",
                    store.node_id()
                )
            });
    }
}

/// The index of the last log entry of `store`.
pub fn last_log_index(store: &Store) -> u64 {
    store
        .raft()
        .metrics()
        .borrow_watched()
        .last_log_index
        .expect("a log entry")
}

/// Waits until every node has applied everything `leader` has in its log.
pub async fn wait_caught_up(nodes: &[ClusterNode], leader: &Store) {
    wait_applied(
        nodes.iter().map(|(store, _, _)| store),
        last_log_index(leader),
    )
    .await;
}

pub fn create_index_delta(i: u64) -> ClusterStateDelta {
    ClusterStateDelta::CreateIndex {
        uuid: uuid_from_u64(0x1000 + i),
        name: format!("index-{i:04}"),
        settings: IndexSettings::default(),
        mapping: IndexMapping::default(),
        shards: Vec::new(),
        primary_terms: Vec::new(),
    }
}

pub fn assert_cluster_states_equal(a: &ClusterState, b: &ClusterState) {
    assert_eq!(a.cluster_uuid, b.cluster_uuid);
    assert_eq!(a.cluster_name, b.cluster_name);
    assert_eq!(a.state_version, b.state_version);
    assert_eq!(a.cluster_version, b.cluster_version);
    assert_eq!(a.security_epoch, b.security_epoch);
    assert_eq!(a.indices, b.indices);
    assert_eq!(a.indices_by_name, b.indices_by_name);
    assert_eq!(a.component_templates, b.component_templates);
    assert_eq!(a.index_templates, b.index_templates);
    assert_eq!(a.legacy_templates, b.legacy_templates);
    assert_eq!(a.aliases, b.aliases);
    assert_eq!(a.data_streams, b.data_streams);
    assert_eq!(a.ingest_pipelines, b.ingest_pipelines);
}

pub fn assert_all_states_equal(nodes: &[ClusterNode]) {
    let first = nodes[0].0.current_state();
    for (store, _, _) in &nodes[1..] {
        assert_cluster_states_equal(&first, &store.current_state());
    }
}

/// A small seeded generator (splitmix64) for the runs that choose who is cut off.
pub struct Seeded(u64);

impl Seeded {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    pub fn below(&mut self, bound: usize) -> usize {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        usize::try_from((z ^ (z >> 31)) % bound as u64).expect("fits")
    }
}
