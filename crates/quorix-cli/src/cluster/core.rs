//! The running parts of a clustered node: transport, Raft, peers and the method table.

use std::collections::BTreeSet;
use std::net::{IpAddr, SocketAddr};
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, OnceLock, RwLock};

use openraft::RaftMetrics;
use openraft::type_config::async_runtime::WatchReceiver;
use quorix_common::{
    BoxFuture, ClusterNode, ClusterState, IndexUuid, NodeId, OsRng, QuorixError, QuorixResult,
};
use quorix_raft::{
    OpenRaftMetadataStore, QuorixRaftTypeConfig, RaftRpcServer, TransportNetworkFactory,
    has_durable_raft_state,
};
use quorix_storage::NativeStorageIo;
use quorix_transport::{
    AdaptiveTransport, NodeCallContext, NodeCallError, QuicConfig, QuicTlsConfig, TransportMode,
};
use tokio::sync::watch;

use super::calls::{NodeCallDeltaForwarder, NodeCallRaftTransport};
use super::loopback::LocalHttp;
use super::peers::PeerBook;
use super::server::NodeHandler;
use super::settings::{ClusterSettings, format_addr};
use super::wire::SharedNetwork;
use crate::logging::NodeLogger;

/// The Raft store of a node.
/// Most nodes remembered by [`ClusterCore::note_seeker`].
const MAX_SEEKERS: usize = 256;

pub type RaftStore = OpenRaftMetadataStore<NativeStorageIo>;

/// Receives the node calls of one method family (for example the replication of documents).
pub trait NodeCallHandler: Send + Sync {
    /// Runs the call; returning `Ok(())` ends the answer.
    fn handle(&self, call: NodeCallContext) -> BoxFuture<'_, Result<(), NodeCallError>>;
}

/// Decides about every call that reaches this node before a handler sees it: it may refuse the
/// call, or hold it until the caller's deadline ends the handler. No gate is set in production;
/// the tests of the cluster use it to cut and delay links on command.
pub trait CallGate: Send + Sync {
    /// Lets the call from `from` pass (`Ok`) or refuses it.
    fn admit<'a>(
        &'a self,
        from: &'a NodeId,
        method: &'a str,
    ) -> BoxFuture<'a, Result<(), NodeCallError>>;
}

/// Handlers of node calls by method prefix; the longest matching prefix wins.
#[derive(Default)]
pub struct MethodTable {
    handlers: RwLock<Vec<(String, Arc<dyn NodeCallHandler>)>>,
}

impl MethodTable {
    /// Routes every method that starts with `prefix` to `handler`.
    pub fn register(&self, prefix: impl Into<String>, handler: Arc<dyn NodeCallHandler>) {
        let mut handlers = self.handlers.write().unwrap_or_else(|p| p.into_inner());
        let prefix = prefix.into();
        handlers.retain(|(known, _)| *known != prefix);
        handlers.push((prefix, handler));
    }

    /// The handler for `method`, if any.
    #[must_use]
    pub fn find(&self, method: &str) -> Option<Arc<dyn NodeCallHandler>> {
        self.handlers
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .iter()
            .filter(|(prefix, _)| method.starts_with(prefix.as_str()))
            .max_by_key(|(prefix, _)| prefix.len())
            .map(|(_, handler)| Arc::clone(handler))
    }
}

/// Hook invoked by `CoreClusterService::convert_shards` to drive in-place shard conversion.
pub type ConvertHook = Arc<
    dyn Fn(
            String,
            quorix_http::cluster_service::ConvertProgress,
        ) -> BoxFuture<'static, QuorixResult<bool>>
        + Send
        + Sync,
>;

/// Everything a clustered node runs with.
pub struct ClusterCore {
    /// Settings of the node.
    pub settings: ClusterSettings,
    /// Id of this node.
    pub node_id: NodeId,
    /// Raft id of this node.
    pub raft_id: u64,
    /// The transport.
    pub transport: Arc<AdaptiveTransport>,
    /// The transport as the network boundary.
    pub network: SharedNetwork,
    /// Other nodes.
    pub peers: Arc<PeerBook>,
    /// The Raft store.
    pub raft: Arc<RaftStore>,
    /// Receiver of Raft messages.
    pub rpc: RaftRpcServer<NativeStorageIo>,
    /// Handlers of other method families.
    pub methods: MethodTable,
    /// Optional filter of incoming calls.
    pub gate: OnceLock<Arc<dyn CallGate>>,
    /// Client of the internal HTTP listener, set when the listener is bound.
    pub local_http: OnceLock<LocalHttp>,
    /// Drives in-place shard conversion on unit-0 primaries once registered at startup.
    pub convert_hook: OnceLock<ConvertHook>,
    /// Sends state changes to the leader.
    pub forwarder: NodeCallDeltaForwarder,
    /// Logger.
    pub logger: NodeLogger,
    /// Set when the node stops.
    pub shutting_down: AtomicBool,
    /// Set while the transient cluster settings of the stored state are still to be dropped: the
    /// node restarted and has not met a leader since. The first leader that finds it set drops
    /// them, as a full restart of the cluster does in OpenSearch.
    pub drop_transient: AtomicBool,
    /// Set when a leader has replicated to this node since the process started.
    pub heard_leader: AtomicBool,
    /// Counts `NodeReleased` proposals refused with `IllegalArgument` (sole copy still present).
    pub release_blocked_count: std::sync::atomic::AtomicU64,
    /// Serialises changes of the Raft membership.
    pub membership_lock: tokio::sync::Mutex<()>,
    /// The state directory of the node.
    pub state_dir: std::path::PathBuf,
    /// Data directories of the node (for reading standalone shard commits during takeover).
    pub path_data: Vec<std::path::PathBuf>,
    /// Uuid that this node gives to a cluster it founds.
    pub own_cluster_uuid: IndexUuid,
    base_node: ClusterNode,
    http_addr: OnceLock<String>,
    advertised_host: String,
    /// The state that the engine and the replication of this node follow; behind the Raft state
    /// while a change is applied.
    applied: watch::Sender<Option<Arc<ClusterState>>>,
    seekers: RwLock<std::collections::BTreeMap<NodeId, ClusterNode>>,
}

/// What [`ClusterCore::open`] needs from the node.
pub struct CoreInput {
    /// Settings.
    pub settings: ClusterSettings,
    /// Node id.
    pub node_id: NodeId,
    /// `_state` directory of the first data path.
    pub state_dir: std::path::PathBuf,
    /// Data directories of the node.
    pub path_data: Vec<std::path::PathBuf>,
    /// Storage backend for the Raft files.
    pub storage: Arc<NativeStorageIo>,
    /// Cluster uuid of this node's own state.
    pub cluster_uuid: IndexUuid,
    /// TLS of the transport.
    pub tls: QuicTlsConfig,
    /// Logger.
    pub logger: NodeLogger,
    /// Roles of the node as it announces them.
    pub roles: Vec<String>,
    /// Software version.
    pub version: String,
}

/// Result of opening the core: the core and whether Raft state existed on disk.
pub struct OpenedCore {
    /// The core.
    pub core: Arc<ClusterCore>,
    /// `true` when the node had Raft state on disk (it restarts inside its cluster).
    pub restarted: bool,
}

impl ClusterCore {
    /// Binds the transport and opens Raft on real files. Nothing is started yet.
    pub async fn open(input: CoreInput, handler: Arc<NodeHandler>) -> QuorixResult<OpenedCore> {
        let CoreInput {
            settings,
            node_id,
            state_dir,
            path_data,
            storage,
            cluster_uuid,
            tls,
            logger,
            roles,
            version,
        } = input;
        let raft_dir = state_dir.join("raft");
        std::fs::create_dir_all(&raft_dir)?;
        let restarted = has_durable_raft_state(storage.as_ref(), &raft_dir)
            .await
            .map_err(|err| QuorixError::Io {
                reason: format!(
                    "failed to inspect the raft state in {}: {err}",
                    raft_dir.display()
                ),
                caused_by: None,
            })?;

        let raft_id = ClusterNode::raft_id_for(&node_id);
        let mut voter_roles = Vec::new();
        if settings.is_voter() {
            voter_roles.push("voter".to_owned());
        }
        if roles.iter().any(|r| r == "data") {
            voter_roles.push("data".to_owned());
        }
        // A node that has no cluster yet must not claim a cluster uuid; the uuid of a restarted
        // node is the one of its stored state, read after Raft is open.
        let quic = QuicConfig::new(node_id.clone())
            .with_cluster_name(settings.cluster_name.clone())
            .with_node_name(settings.node_name.clone())
            .with_bind_ip(settings.bind_ip)
            .with_control_port(settings.control_port)
            .with_data_port(settings.data_port)
            .with_node_roles(voter_roles);
        let transport = AdaptiveTransport::bind(
            quic,
            tls,
            Arc::clone(&handler) as Arc<dyn quorix_transport::QuicServerHandler>,
            TransportMode::AutoFallback,
        )
        .await?;
        let network: SharedNetwork = Arc::clone(&transport) as SharedNetwork;
        let peers = PeerBook::new(Arc::clone(&transport), node_id.clone());

        let raft_transport = Arc::new(NodeCallRaftTransport::new(
            Arc::clone(&network),
            Arc::clone(&peers),
        ));
        let config = settings.raft_timing.to_config(&settings.cluster_name)?;
        let raft = OpenRaftMetadataStore::open(
            storage,
            raft_dir,
            raft_id,
            // Every replica starts from the same empty state. The founder names the cluster
            // through the log, so all nodes agree on the uuid.
            IndexUuid::NIL,
            settings.cluster_name.clone(),
            config,
            TransportNetworkFactory::new(raft_transport),
        )
        .await
        .map_err(|err| QuorixError::Io {
            reason: format!("failed to open the raft state: {err}"),
            caused_by: None,
        })?;
        let raft = Arc::new(raft);
        {
            use quorix_common::MetadataStore;
            let stored = raft.current_state().cluster_uuid;
            if !stored.is_nil() {
                transport.set_cluster_uuid(&stored.to_hyphenated_string());
            }
        }

        let control_port = transport.control_addr().port();
        let data_port = transport.data_addr().port();
        let advertised_host = advertised_host(&settings).await;
        let mut attributes = std::collections::BTreeMap::new();
        attributes.insert(
            quorix_common::ML_ENCRYPTED_CREDENTIALS_ATTR.to_owned(),
            "true".to_owned(),
        );
        attributes.insert(quorix_common::COMPAT_108_ATTR.to_owned(), "true".to_owned());
        attributes.insert(quorix_common::COMPAT_110_ATTR.to_owned(), "true".to_owned());
        let base_node = ClusterNode {
            id: node_id.clone(),
            raft_id,
            name: settings.node_name.clone(),
            control_addr: format_addr(&advertised_host, control_port),
            data_addr: format_addr(&advertised_host, data_port),
            http_addr: String::new(),
            roles,
            version,
            attributes,
            present: true,
            placement_version: quorix_common::reported_placement_version(
                quorix_common::SPLIT_INDICES_ENABLED,
            ),
            process_id: IndexUuid::generate(&mut OsRng::new()).to_hyphenated_string(),
        };
        let rpc = RaftRpcServer::new(raft.raft().clone(), raft.leader_contact_handle());
        let forwarder = NodeCallDeltaForwarder::new(Arc::clone(&network), Arc::clone(&peers));
        let core = Arc::new(Self {
            settings,
            node_id,
            raft_id,
            transport,
            network,
            peers,
            raft,
            rpc,
            methods: MethodTable::default(),
            gate: OnceLock::new(),
            local_http: OnceLock::new(),
            convert_hook: OnceLock::new(),
            forwarder,
            logger,
            shutting_down: AtomicBool::new(false),
            drop_transient: AtomicBool::new(restarted),
            heard_leader: AtomicBool::new(false),
            release_blocked_count: std::sync::atomic::AtomicU64::new(0),
            membership_lock: tokio::sync::Mutex::new(()),
            state_dir,
            path_data,
            own_cluster_uuid: cluster_uuid,
            base_node,
            http_addr: OnceLock::new(),
            applied: watch::channel(None).0,
            seekers: RwLock::new(std::collections::BTreeMap::new()),
            advertised_host,
        });
        handler.attach(Arc::clone(&core));
        Ok(OpenedCore { core, restarted })
    }

    /// Remembers a node that asked this node for the cluster, so that a founder also finds nodes
    /// that have it as their only seed.
    pub fn note_seeker(&self, node: ClusterNode) {
        let mut seekers = self.seekers.write().unwrap_or_else(|p| p.into_inner());
        if seekers.len() < MAX_SEEKERS || seekers.contains_key(&node.id) {
            seekers.insert(node.id.clone(), node);
        }
    }

    /// Nodes that asked for the cluster.
    #[must_use]
    pub fn seekers(&self) -> Vec<ClusterNode> {
        self.seekers
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .values()
            .cloned()
            .collect()
    }

    /// Announces the address of the HTTP server in the node description.
    pub fn set_http_addr(&self, bound: SocketAddr) {
        let _ = self
            .http_addr
            .set(format_addr(&self.advertised_host, bound.port()));
    }

    /// This node as it describes itself now.
    #[must_use]
    pub fn describe(&self) -> ClusterNode {
        let mut node = self.base_node.clone();
        node.http_addr = self.http_addr.get().cloned().unwrap_or_default();
        node
    }

    /// The applied cluster state.
    #[must_use]
    pub fn state(&self) -> Arc<ClusterState> {
        use quorix_common::MetadataStore;
        self.raft.current_state()
    }

    /// Notes that the engine and its listeners follow `state`.
    pub fn set_applied(&self, state: Arc<ClusterState>) {
        self.applied.send_replace(Some(state));
    }

    /// Last cluster state that the engine has applied.
    #[must_use]
    pub fn applied_state(&self) -> Option<Arc<ClusterState>> {
        self.applied.borrow().clone()
    }

    /// Waits until the engine took over every index whose primary the cluster state puts on this
    /// node. Between the commit of such a state and its application the engine refuses writes to
    /// the index, although every node sends them here. After `deadline` the caller goes on and
    /// the engine answers for itself.
    pub async fn wait_primaries_applied(&self, deadline: tokio::time::Instant) {
        let mut applied = self.applied.subscribe();
        let ready = applied.wait_for(|applied| {
            !primaries_missing(&self.state(), applied.as_deref(), &self.node_id)
        });
        let _ = tokio::time::timeout_at(deadline, ready).await;
    }

    /// Current Raft metrics.
    #[must_use]
    pub fn metrics(&self) -> RaftMetrics<QuorixRaftTypeConfig> {
        self.raft.raft().metrics().borrow_watched().clone()
    }

    /// `true` when this node has heard from a leader and applied everything it knows to be
    /// committed. A node that just restarted is not caught up: its state, and so its idea of
    /// which copies are in sync, may be old.
    #[must_use]
    pub fn is_caught_up(&self) -> bool {
        let metrics = self.metrics();
        if metrics.running_state.is_err() {
            return false;
        }
        // A restarted node still holds the leader of its last vote, so a leader is only
        // believed once it has replicated to this node since the start. The commit index it
        // reported counts, not the one of the local log: a node whose log is behind learns it
        // before it holds the entries.
        let leads = metrics.state == openraft::ServerState::Leader;
        if !leads && !self.heard_leader.load(std::sync::atomic::Ordering::Acquire) {
            return false;
        }
        if leads {
            // A new leader knows the commit index of its predecessors only after the first
            // entry of its own term is applied; before that its state may lag.
            return metrics
                .last_applied
                .as_ref()
                .is_some_and(|id| id.committed_leader_id().term == metrics.current_term);
        }
        let bound = metrics.cluster_committed.as_ref().map(|id| id.index);
        metrics.current_leader.is_some()
            && bound.is_some()
            && metrics.last_applied.as_ref().map(|id| id.index) >= bound
    }

    /// Raft id of the leader, when known.
    #[must_use]
    pub fn leader_raft_id(&self) -> Option<u64> {
        self.metrics().current_leader
    }

    /// `true` when this node leads.
    #[must_use]
    pub fn is_leader(&self) -> bool {
        self.leader_raft_id() == Some(self.raft_id)
    }

    /// The voters of the Raft group.
    #[must_use]
    pub fn voters(&self) -> BTreeSet<u64> {
        self.metrics()
            .membership_config
            .membership()
            .voter_ids()
            .collect()
    }

    /// Every member of the Raft group, voters and learners.
    #[must_use]
    pub fn raft_members(&self) -> BTreeSet<u64> {
        self.metrics()
            .membership_config
            .membership()
            .nodes()
            .map(|(id, _)| *id)
            .collect()
    }

    /// `true` when this node belongs to a Raft group.
    #[must_use]
    pub fn has_cluster(&self) -> bool {
        !self.voters().is_empty()
    }

    /// The node that leads, as the state or this node describes it.
    #[must_use]
    pub fn leader_node(&self) -> Option<ClusterNode> {
        let leader = self.leader_raft_id()?;
        if leader == self.raft_id {
            return Some(self.describe());
        }
        self.state()
            .node_by_raft_id(leader)
            .map(|node| (**node).clone())
    }

    /// Id of the node that leads.
    #[must_use]
    pub fn leader_id(&self) -> Option<NodeId> {
        self.leader_node().map(|node| node.id)
    }

    /// Cluster uuid of the applied state, hyphenated; empty while the cluster has none.
    #[must_use]
    pub fn cluster_uuid_text(&self) -> String {
        let uuid = self.state().cluster_uuid;
        if uuid.is_nil() {
            String::new()
        } else {
            uuid.to_hyphenated_string()
        }
    }

    /// `true` once shutdown started.
    #[must_use]
    pub fn is_shutting_down(&self) -> bool {
        self.shutting_down
            .load(std::sync::atomic::Ordering::Acquire)
    }
}

/// The host other nodes use for this node.
async fn advertised_host(settings: &ClusterSettings) -> String {
    if let Some(host) = &settings.publish_host {
        return host.clone();
    }
    if !settings.bind_ip.is_unspecified() {
        return settings.bind_ip.to_string();
    }
    // Bound to every interface without a publish host: use the address the OS would use to
    // reach the first seed host.
    for seed in &settings.seed_hosts {
        for target in seed.resolve().await {
            if let Some(ip) = outbound_ip(target) {
                return ip.to_string();
            }
        }
    }
    "127.0.0.1".to_owned()
}

fn outbound_ip(target: SocketAddr) -> Option<IpAddr> {
    let bind: SocketAddr = if target.is_ipv4() {
        "0.0.0.0:0".parse().ok()?
    } else {
        "[::]:0".parse().ok()?
    };
    let socket = std::net::UdpSocket::bind(bind).ok()?;
    socket.connect(target).ok()?;
    let ip = socket.local_addr().ok()?.ip();
    (!ip.is_unspecified()).then_some(ip)
}

/// `true` when `state` names `me` primary of a shard unit for which `applied` does not.
fn primaries_missing(state: &ClusterState, applied: Option<&ClusterState>, me: &NodeId) -> bool {
    if applied.is_some_and(|applied| applied.state_version >= state.state_version) {
        return false;
    }
    state.indices.values().any(|meta| {
        meta.unit_allocations().any(|(unit, alloc)| {
            alloc.primary.as_ref() == Some(me)
                && applied
                    .and_then(|applied| applied.index_by_uuid(&meta.uuid))
                    .and_then(|known| known.unit_allocation(unit))
                    .is_none_or(|known| known.primary.as_ref() != Some(me))
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use quorix_common::{ClusterStateDelta, IndexMapping, IndexSettings};

    #[test]
    fn a_primary_is_missing_until_the_engine_follows_the_state_that_names_it() {
        let me = NodeId::new("a").expect("node id");
        let node = ClusterNode {
            id: me.clone(),
            raft_id: 7,
            name: "a".to_owned(),
            control_addr: "a:9300".to_owned(),
            data_addr: "a:9301".to_owned(),
            http_addr: "a:9200".to_owned(),
            roles: vec!["data".to_owned(), "cluster_manager".to_owned()],
            version: "3.10.1".to_owned(),
            attributes: Default::default(),
            present: true,
            placement_version: 0,
            process_id: String::new(),
        };
        let step = |state: &ClusterState, delta| {
            state
                .apply_delta_pure(delta)
                .expect("delta applies")
                .next_state
        };
        let empty = ClusterState::empty(IndexUuid::from_bytes([1; 16]), "c");
        let joined = step(&empty, ClusterStateDelta::NodeJoined { node });
        let created = step(
            &joined,
            ClusterStateDelta::CreateIndex {
                uuid: IndexUuid::from_bytes([2; 16]),
                name: "logs".to_owned(),
                settings: IndexSettings::new(1, 0),
                mapping: IndexMapping::default(),
                shards: Vec::new(),
                primary_terms: Vec::new(),
            },
        );
        assert!(!primaries_missing(&joined, None, &me), "no index is here");
        assert!(primaries_missing(&created, None, &me));
        assert!(primaries_missing(&created, Some(&joined), &me));
        assert!(!primaries_missing(&created, Some(&created), &me));
        let other = NodeId::new("b").expect("node id");
        assert!(!primaries_missing(&created, Some(&joined), &other));
        // A change that takes the primary away does not hold writes back.
        let later = step(
            &created,
            ClusterStateDelta::NodeLeft {
                node_id: me.clone(),
            },
        );
        assert!(!primaries_missing(&later, Some(&created), &me));

        // Shard 1 primary on `me` counts even when shard 0 is on another node.
        let mut split = created.clone();
        let meta = std::sync::Arc::make_mut(
            std::sync::Arc::make_mut(&mut split.indices)
                .get_mut(&IndexUuid::from_bytes([2; 16]))
                .expect("index"),
        );
        meta.allocation.primary = Some(other.clone());
        meta.shard_allocations = vec![quorix_common::IndexAllocation {
            primary_term: 1,
            primary: Some(me.clone()),
            in_sync: vec![me.clone()],
            ..Default::default()
        }];
        split.state_version += 1;
        assert!(primaries_missing(&split, Some(&created), &me));
        assert!(!primaries_missing(&split, Some(&split), &me));
    }
}
