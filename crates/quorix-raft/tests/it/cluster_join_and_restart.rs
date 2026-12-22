//! Raft ids that are hashes, join and removal through the leader, the typed "not the leader"
//! error, applying a delta through a forwarder, and a restart on the native storage backend.

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use openraft::type_config::async_runtime::WatchReceiver;
use quorix_common::{
    ApplyOutcome, ClusterNode, ClusterStateDelta, IndexUuid, MetadataStore, NodeId, QuorixError,
    QuorixResult,
};
use quorix_raft::{
    BootstrapAction, ClusterBootstrapConfig, DeltaForwarder, LocalClusterRouter,
    OpenRaftMetadataStore, QuorixRaftNode, RaftTimingConfig, bootstrap_cluster_node,
};
use quorix_storage::{NativeStorageIo, ReactorConfig, SimStorageIo};

const WAIT: Duration = Duration::from_secs(30);

fn cluster_node(name: &str) -> ClusterNode {
    let id = NodeId::new(name).expect("node id");
    ClusterNode {
        raft_id: ClusterNode::raft_id_for(&id),
        id,
        name: name.to_owned(),
        control_addr: format!("{name}:9300"),
        data_addr: format!("{name}:9301"),
        http_addr: format!("{name}:9200"),
        roles: vec!["data".to_owned(), "cluster_manager".to_owned()],
        version: "3.10.1".to_owned(),
        attributes: BTreeMap::new(),
        present: true,
    }
}

fn raft_node(node: &ClusterNode) -> QuorixRaftNode {
    QuorixRaftNode::new(
        node.raft_id,
        node.control_addr.clone(),
        node.data_addr.clone(),
    )
}

fn test_timing() -> RaftTimingConfig {
    RaftTimingConfig {
        heartbeat_ms: 50,
        // Elections are started by the tests, never by a busy machine.
        election_timeout_min_ms: 30_000,
        election_timeout_max_ms: 60_000,
    }
}

type Store = Arc<OpenRaftMetadataStore<SimStorageIo>>;

async fn open_sim(
    router: &LocalClusterRouter<SimStorageIo>,
    node: &ClusterNode,
    cluster_uuid: IndexUuid,
) -> Store {
    let storage = Arc::new(SimStorageIo::new());
    let dir = PathBuf::from(format!("/raft-{}", node.raft_id));
    storage.create_dir_all(&dir).expect("create_dir_all");
    let config = test_timing().to_config("join-test").expect("config");
    let store = Arc::new(
        OpenRaftMetadataStore::open(
            storage,
            dir,
            node.raft_id,
            cluster_uuid,
            "join-test",
            config,
            router.factory(),
        )
        .await
        .expect("open"),
    );
    router
        .register(
            node.raft_id,
            store.raft().clone(),
            store.leader_contact_handle(),
        )
        .await;
    store
}

async fn wait_for_leader(store: &Store, leader: u64) {
    store
        .raft()
        .wait(Some(WAIT))
        .current_leader(leader, "leader known")
        .await
        .expect("leader known");
}

struct DirectForwarder {
    stores: BTreeMap<u64, Store>,
}

impl DeltaForwarder for DirectForwarder {
    fn forward<'a>(
        &'a self,
        leader_raft_id: u64,
        _leader_control_addr: Option<&'a str>,
        delta: ClusterStateDelta,
        _deadline: Instant,
    ) -> futures_core::future::BoxFuture<'a, QuorixResult<ApplyOutcome>> {
        Box::pin(async move {
            let store = self.stores.get(&leader_raft_id).ok_or_else(|| {
                QuorixError::ServiceUnavailable {
                    reason: "unknown leader".to_owned(),
                }
            })?;
            store.apply_delta(delta).await
        })
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn join_promote_remove_and_forward_through_hashed_raft_ids() {
    let cluster_uuid = IndexUuid::from_bytes([3; 16]);
    let router = LocalClusterRouter::new();
    let nodes: Vec<ClusterNode> = ["alpha", "beta", "gamma", "delta"]
        .iter()
        .map(|name| cluster_node(name))
        .collect();
    assert!(nodes.iter().all(|n| n.raft_id > 4), "raft ids are hashes");

    let mut stores: BTreeMap<u64, Store> = BTreeMap::new();
    for node in &nodes {
        stores.insert(node.raft_id, open_sim(&router, node, cluster_uuid).await);
    }
    let initial: BTreeMap<u64, QuorixRaftNode> = nodes[..3]
        .iter()
        .map(|n| (n.raft_id, raft_node(n)))
        .collect();
    let first = &stores[&nodes[0].raft_id];
    first.raft().initialize(initial).await.expect("initialize");

    // Whoever won, find the leader and a follower.
    let leader_id = loop {
        let metrics = first.raft().metrics().borrow_watched().clone();
        if let Some(id) = metrics.current_leader {
            break id;
        }
        first
            .raft()
            .wait(Some(WAIT))
            .metrics(|m| m.current_leader.is_some(), "a leader")
            .await
            .expect("leader elected");
    };
    let leader = Arc::clone(&stores[&leader_id]);
    let follower_id = nodes[..3]
        .iter()
        .map(|n| n.raft_id)
        .find(|id| *id != leader_id)
        .expect("follower");
    let follower = Arc::clone(&stores[&follower_id]);
    wait_for_leader(&follower, leader_id).await;

    // A follower names the leader instead of failing with text.
    let refused = follower
        .handle_join_request(raft_node(&nodes[3]), true, Duration::from_secs(30))
        .await
        .expect_err("a follower cannot admit a node");
    assert!(
        matches!(refused, QuorixError::NotLeader { leader_raft_id: Some(id), .. } if id == leader_id),
        "unexpected error: {refused}"
    );

    // Join as a voter through the leader; repeating is safe.
    for _ in 0..2 {
        leader
            .handle_join_request(raft_node(&nodes[3]), true, Duration::from_secs(30))
            .await
            .expect("join");
    }
    let voters: BTreeSet<u64> = leader
        .raft()
        .metrics()
        .borrow_watched()
        .membership_config
        .membership()
        .voter_ids()
        .collect();
    assert_eq!(voters, nodes.iter().map(|n| n.raft_id).collect());

    // A write on the follower is forwarded to the leader and shows up everywhere.
    let forwarder = DirectForwarder {
        stores: stores.clone(),
    };
    let outcome = follower
        .apply_delta_at_leader(
            ClusterStateDelta::NodeJoined {
                node: nodes[0].clone(),
            },
            &forwarder,
            WAIT,
        )
        .await
        .expect("forwarded write");
    let version = outcome.state_version;
    for store in stores.values() {
        store
            .wait_for_state_version(version, WAIT)
            .await
            .expect("state version reached");
        assert!(store.current_state().node(&nodes[0].id).is_some());
    }

    // Remove the fourth node again; repeating is safe.
    for _ in 0..2 {
        leader
            .handle_remove_request(nodes[3].raft_id)
            .await
            .expect("remove");
    }
    let voters: BTreeSet<u64> = leader
        .raft()
        .metrics()
        .borrow_watched()
        .membership_config
        .membership()
        .voter_ids()
        .collect();
    assert_eq!(voters, nodes[..3].iter().map(|n| n.raft_id).collect());

    for store in stores.values() {
        let _ = store.raft().shutdown().await;
    }
}

struct TempDir(PathBuf);

impl TempDir {
    fn new(label: &str) -> Self {
        let path = std::env::temp_dir().join(format!("quorix-raft-{label}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).expect("create temp dir");
        Self(path)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn restart_on_native_storage_keeps_state_and_skips_bootstrap() {
    let dir = TempDir::new("restart");
    let storage = Arc::new(
        NativeStorageIo::new(ReactorConfig::default().with_worker_count(2)).expect("native io"),
    );
    let cluster_uuid = IndexUuid::from_bytes([5; 16]);
    let node = cluster_node("solo");
    let router: LocalClusterRouter<NativeStorageIo> = LocalClusterRouter::new();
    let config = test_timing().to_config("restart-test").expect("config");
    let bootstrap =
        ClusterBootstrapConfig::new(vec!["solo:9300".to_owned()], vec!["solo".to_owned()]);
    let members = BTreeMap::from([(node.raft_id, raft_node(&node))]);

    let open = || {
        OpenRaftMetadataStore::open(
            Arc::clone(&storage),
            dir.0.clone(),
            node.raft_id,
            cluster_uuid,
            "restart-test",
            Arc::clone(&config),
            router.factory(),
        )
    };

    let store = open().await.expect("open");
    let action = bootstrap_cluster_node(
        &store,
        storage.as_ref(),
        &dir.0,
        &bootstrap,
        "solo",
        members.clone(),
    )
    .await
    .expect("bootstrap");
    assert!(matches!(action, BootstrapAction::InitializedCluster { .. }));
    store
        .raft()
        .wait(Some(WAIT))
        .current_leader(node.raft_id, "single node leads")
        .await
        .expect("leader");
    let outcome = store
        .apply_delta(ClusterStateDelta::NodeJoined { node: node.clone() })
        .await
        .expect("apply");
    let version = outcome.state_version;
    store.raft().shutdown().await.expect("shutdown");
    drop(store);

    let reopened = open().await.expect("reopen");
    let action = bootstrap_cluster_node(
        &reopened,
        storage.as_ref(),
        &dir.0,
        &bootstrap,
        "solo",
        members,
    )
    .await
    .expect("bootstrap after restart");
    assert_eq!(action, BootstrapAction::RecoveredExistingState);
    reopened
        .raft()
        .trigger()
        .elect(false)
        .await
        .expect("start an election");
    reopened
        .raft()
        .wait(Some(WAIT))
        .current_leader(node.raft_id, "single node leads again")
        .await
        .expect("leader after restart");
    reopened
        .wait_for_state_version(version, WAIT)
        .await
        .expect("state replayed");
    assert!(reopened.current_state().node(&node.id).is_some());
    let _ = reopened.raft().shutdown().await;
}
