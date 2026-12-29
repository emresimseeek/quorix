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

/// Hook returning this node's unopened primary units grouped by index uuid (sorted shard lists).
pub type LocalUnopenedHook =
    Arc<dyn Fn() -> std::collections::BTreeMap<IndexUuid, Vec<u32>> + Send + Sync>;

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
    /// Returns this node's currently unopened primary units; registered at startup.
    pub local_unopened_hook: OnceLock<LocalUnopenedHook>,
    /// Ephemeral primary-open reports per node id (shared over `METHOD_PING`).
    primary_open: std::sync::Mutex<
        std::collections::BTreeMap<NodeId, quorix_http::cluster_service::PrimaryOpenReport>,
    >,
    /// Local monotonic sequence counter for this node's primary-open reports.
    primary_open_seq: std::sync::atomic::AtomicU64,
    /// Set when local shard open state changed; cleared when `local_open_report` rebuilds.
    local_open_dirty: std::sync::atomic::AtomicBool,
    /// Held while the local report is built, see [`Self::local_open_report`].
    local_open_rebuild: std::sync::Mutex<()>,
    /// Ticked when any node's primary-open report changes in a way that affects health/routing.
    primary_open_tx: watch::Sender<u64>,
    /// `(term, round)` of the last leader ping whose view replaced peer open reports.
    last_ping_epoch: std::sync::Mutex<(u64, u64)>,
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
        attributes.insert(
            quorix_common::COMPAT_SEMANTIC_OPTIONS_ATTR.to_owned(),
            "true".to_owned(),
        );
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
            local_unopened_hook: OnceLock::new(),
            primary_open: std::sync::Mutex::new(std::collections::BTreeMap::new()),
            primary_open_seq: std::sync::atomic::AtomicU64::new(0),
            local_open_dirty: std::sync::atomic::AtomicBool::new(true),
            local_open_rebuild: std::sync::Mutex::new(()),
            primary_open_tx: watch::channel(0_u64).0,
            last_ping_epoch: std::sync::Mutex::new((0, 0)),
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

    /// Marks the cached local primary-open report out of date and wakes health waiters.
    /// Rebuilding happens lazily on the next ping or health request so a burst of finished
    /// recoveries triggers at most one scan instead of one per recovery.
    pub fn mark_local_open_dirty(&self) {
        self.local_open_dirty
            .store(true, std::sync::atomic::Ordering::Release);
        self.primary_open_tx.send_modify(|v| *v = v.wrapping_add(1));
    }

    /// The local report after a scan, also when nothing marked it. Pings use it, so that a change
    /// that nobody marked is wrong for one round and not until the next mark.
    pub fn scan_local_open_report(&self) -> quorix_http::cluster_service::PrimaryOpenReport {
        self.local_open_dirty
            .store(true, std::sync::atomic::Ordering::Release);
        self.local_open_report()
    }

    /// Recomputes this node's ephemeral primary-open report when marked dirty (or not yet built),
    /// bumping `seq` and waking health waiters when the list changes.
    pub fn local_open_report(&self) -> quorix_http::cluster_service::PrimaryOpenReport {
        // One scan at a time: of two at once the older one could be stored last, and with the mark
        // already cleared its closed shards would stay in the report.
        let _rebuild = self
            .local_open_rebuild
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let has_cached = self
            .primary_open
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .contains_key(&self.node_id);
        if !take_dirty_for_rebuild(&self.local_open_dirty, has_cached) {
            return self
                .primary_open
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .get(&self.node_id)
                .cloned()
                .unwrap_or_default();
        }
        let raw = self
            .local_unopened_hook
            .get()
            .map_or_else(std::collections::BTreeMap::new, |hook| hook());
        let (unopened, truncated) = quorix_http::cluster_service::pack_unopened_primaries(
            raw,
            quorix_http::cluster_service::MAX_NODE_OPEN_REPORT_BYTES,
        );
        let pid = self.base_node.process_id.clone();
        let mut map = self.primary_open.lock().unwrap_or_else(|p| p.into_inner());
        let changed = map.get(&self.node_id).is_none_or(|prev| {
            prev.process_id != pid
                || prev.truncated != truncated
                || prev.unopened.as_ref() != Some(&unopened)
        });
        if changed {
            let seq = self
                .primary_open_seq
                .fetch_add(1, std::sync::atomic::Ordering::AcqRel)
                + 1;
            let report = quorix_http::cluster_service::PrimaryOpenReport {
                process_id: pid,
                seq,
                unopened: Some(unopened),
                truncated,
            };
            map.insert(self.node_id.clone(), report.clone());
            drop(map);
            self.primary_open_tx.send_modify(|v| *v = v.wrapping_add(1));
            report
        } else {
            map.get(&self.node_id).cloned().unwrap_or_default()
        }
    }

    /// Returns the last known primary-open report map across the cluster.
    pub fn primary_open_reports(
        &self,
    ) -> std::collections::BTreeMap<NodeId, quorix_http::cluster_service::PrimaryOpenReport> {
        let mut map = self
            .primary_open
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone();
        if self.local_unopened_hook.get().is_some() {
            let mine = self.local_open_report();
            map.insert(self.node_id.clone(), mine);
        }
        map
    }

    /// Watch receiver ticked whenever any node's primary-open report changes.
    pub fn primary_open_watch(&self) -> watch::Receiver<u64> {
        self.primary_open_tx.subscribe()
    }

    /// Merges a peer's primary-open report on the manager, ignoring older counters or late packets
    /// from a prior `process_id` of the same node.
    pub fn merge_open_report(
        &self,
        node_id: NodeId,
        incoming: quorix_http::cluster_service::PrimaryOpenReport,
    ) {
        if node_id == self.node_id || incoming.unopened.is_none() {
            return;
        }
        let current_pid = self
            .state()
            .node(&node_id)
            .map(|n| n.process_id.clone())
            .unwrap_or_default();
        let mut map = self.primary_open.lock().unwrap_or_else(|p| p.into_inner());
        let (accept, visible_change) = match map.get(&node_id) {
            Some(prev) => {
                if !should_accept_open_report(prev, &incoming, &current_pid) {
                    (false, false)
                } else {
                    (
                        true,
                        prev.process_id != incoming.process_id
                            || prev.truncated != incoming.truncated
                            || prev.unopened != incoming.unopened,
                    )
                }
            }
            None => (true, true),
        };
        if accept {
            map.insert(node_id, incoming);
            drop(map);
            if visible_change {
                self.primary_open_tx.send_modify(|v| *v = v.wrapping_add(1));
            }
        }
    }

    /// Drops the stored report of `node_id` (used when an older binary answers without a list).
    pub fn drop_open_report(&self, node_id: &NodeId) {
        if *node_id == self.node_id {
            return;
        }
        let removed = self
            .primary_open
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .remove(node_id)
            .is_some();
        if removed {
            self.primary_open_tx.send_modify(|v| *v = v.wrapping_add(1));
        }
    }

    /// Drops peer reports for nodes no longer in `keep` (always keeps this node's own entry).
    pub fn retain_open_reports(&self, keep: &std::collections::HashSet<&NodeId>) {
        let mut map = self.primary_open.lock().unwrap_or_else(|p| p.into_inner());
        let before = map.len();
        map.retain(|id, _| *id == self.node_id || keep.contains(id));
        let changed = map.len() != before;
        drop(map);
        if changed {
            self.primary_open_tx.send_modify(|v| *v = v.wrapping_add(1));
        }
    }

    /// Replaces the entire peer view with the snapshot sent by the current manager for
    /// `(term, round)`. Late pings from an earlier manager or round are ignored.
    pub fn replace_peer_open_reports(
        &self,
        term: u64,
        round: u64,
        reports: std::collections::BTreeMap<
            NodeId,
            quorix_http::cluster_service::PrimaryOpenReport,
        >,
    ) {
        let mut epoch = self
            .last_ping_epoch
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let mut map = self.primary_open.lock().unwrap_or_else(|p| p.into_inner());
        let changed =
            apply_replace_peer_reports(&self.node_id, &mut epoch, &mut map, term, round, reports);
        drop(map);
        drop(epoch);
        if changed {
            self.primary_open_tx.send_modify(|v| *v = v.wrapping_add(1));
        }
    }

    /// Clears all peer reports (preserving this node's own report) when the current manager sends
    /// no report list (older binary) or an unreadable/oversized ping body.
    pub fn clear_peer_open_reports(&self) {
        *self
            .last_ping_epoch
            .lock()
            .unwrap_or_else(|p| p.into_inner()) = (0, 0);
        let mut map = self.primary_open.lock().unwrap_or_else(|p| p.into_inner());
        let had_peers = map.keys().any(|id| *id != self.node_id);
        map.retain(|id, _| *id == self.node_id);
        drop(map);
        if had_peers {
            self.primary_open_tx.send_modify(|v| *v = v.wrapping_add(1));
        }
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

    /// `true` once shutdown started or this node's transport was stopped.
    #[must_use]
    pub fn is_shutting_down(&self) -> bool {
        self.shutting_down
            .load(std::sync::atomic::Ordering::Acquire)
            || self.transport.is_stopped()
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

fn apply_replace_peer_reports(
    self_id: &NodeId,
    epoch: &mut (u64, u64),
    map: &mut std::collections::BTreeMap<NodeId, quorix_http::cluster_service::PrimaryOpenReport>,
    term: u64,
    round: u64,
    reports: std::collections::BTreeMap<NodeId, quorix_http::cluster_service::PrimaryOpenReport>,
) -> bool {
    if (term, round) < *epoch {
        return false;
    }
    *epoch = (term, round);
    let mine = map.remove(self_id);
    let mut next: std::collections::BTreeMap<
        NodeId,
        quorix_http::cluster_service::PrimaryOpenReport,
    > = reports
        .into_iter()
        .filter(|(id, rep)| id != self_id && rep.unopened.is_some())
        .collect();
    let changed = !same_visible_reports(map, &next);
    if let Some(m) = mine {
        next.insert(self_id.clone(), m);
    }
    *map = next;
    changed
}

fn same_visible_reports(
    a: &std::collections::BTreeMap<NodeId, quorix_http::cluster_service::PrimaryOpenReport>,
    b: &std::collections::BTreeMap<NodeId, quorix_http::cluster_service::PrimaryOpenReport>,
) -> bool {
    a.len() == b.len()
        && a.iter().all(|(id, ra)| {
            b.get(id).is_some_and(|rb| {
                ra.process_id == rb.process_id
                    && ra.truncated == rb.truncated
                    && ra.unopened == rb.unopened
            })
        })
}

fn should_accept_open_report(
    prev: &quorix_http::cluster_service::PrimaryOpenReport,
    incoming: &quorix_http::cluster_service::PrimaryOpenReport,
    current_pid: &str,
) -> bool {
    if prev.process_id == incoming.process_id {
        // A trimmed report keeps the original seq, so a complete report at the same seq must
        // replace it; otherwise a follower promoted to manager stays stuck with the cut list.
        incoming.seq > prev.seq
            || (incoming.seq == prev.seq && prev.truncated && !incoming.truncated)
    } else {
        current_pid.is_empty() || prev.process_id != current_pid
    }
}

/// Evaluates whether a dirty flag should trigger a rebuild and clears it before scanning so a
/// concurrent mark during the scan stays visible for the next call.
fn take_dirty_for_rebuild(dirty: &std::sync::atomic::AtomicBool, has_cached: bool) -> bool {
    if has_cached && !dirty.load(std::sync::atomic::Ordering::Acquire) {
        return false;
    }
    dirty.store(false, std::sync::atomic::Ordering::Release);
    true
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

    #[test]
    fn open_report_merge_ignores_late_seq_old_pid_and_none() {
        use quorix_http::cluster_service::PrimaryOpenReport;

        let self_id = NodeId::new("a").expect("id");
        let peer_id = NodeId::new("b").expect("id");
        let mut peer = ClusterNode {
            id: peer_id.clone(),
            raft_id: ClusterNode::raft_id_for(&peer_id),
            name: "b".to_owned(),
            control_addr: "127.0.0.1:9301".to_owned(),
            data_addr: "127.0.0.1:9300".to_owned(),
            http_addr: "127.0.0.1:9200".to_owned(),
            roles: vec!["data".to_owned()],
            version: "1.2.1".to_owned(),
            attributes: Default::default(),
            present: true,
            placement_version: 4,
            process_id: "b-2".to_owned(),
        };
        let state = ClusterState::empty(IndexUuid::from_bytes([1; 16]), "c")
            .apply_delta_pure(ClusterStateDelta::NodeJoined { node: peer.clone() })
            .expect("join b-2")
            .next_state;
        let uuid = IndexUuid::from_bytes([9; 16]);
        let mut map = std::collections::BTreeMap::new();
        let merge = |map: &mut std::collections::BTreeMap<NodeId, PrimaryOpenReport>,
                     incoming: PrimaryOpenReport| {
            let current_pid = state
                .node(&peer_id)
                .map(|n| n.process_id.as_str())
                .unwrap_or("");
            if incoming.unopened.is_none() {
                return;
            }
            let accept = match map.get(&peer_id) {
                Some(prev) => should_accept_open_report(prev, &incoming, current_pid),
                None => true,
            };
            if accept && peer_id != self_id {
                map.insert(peer_id.clone(), incoming);
            }
        };

        // Ignore `None` from old binaries.
        merge(
            &mut map,
            PrimaryOpenReport {
                process_id: "b-2".to_owned(),
                seq: 1,
                unopened: None,
                truncated: false,
            },
        );
        assert!(map.is_empty());

        // Accept current process seq=2, ignore late seq=1, ignore late old process b-1.
        merge(
            &mut map,
            PrimaryOpenReport {
                process_id: "b-2".to_owned(),
                seq: 2,
                unopened: Some(std::collections::BTreeMap::from([(uuid, vec![0])])),
                truncated: false,
            },
        );
        merge(
            &mut map,
            PrimaryOpenReport {
                process_id: "b-2".to_owned(),
                seq: 1,
                unopened: Some(std::collections::BTreeMap::new()),
                truncated: false,
            },
        );
        merge(
            &mut map,
            PrimaryOpenReport {
                process_id: "b-1".to_owned(),
                seq: 99,
                unopened: Some(std::collections::BTreeMap::new()),
                truncated: false,
            },
        );
        assert_eq!(map[&peer_id].seq, 2);
        assert_eq!(map[&peer_id].process_id, "b-2");

        // Newer seq=3 with empty list wins.
        merge(
            &mut map,
            PrimaryOpenReport {
                process_id: "b-2".to_owned(),
                seq: 3,
                unopened: Some(std::collections::BTreeMap::new()),
                truncated: false,
            },
        );
        assert_eq!(
            map[&peer_id].unopened,
            Some(std::collections::BTreeMap::new())
        );
        peer.process_id = "b-3".to_owned();
        let _ = peer;
    }

    #[test]
    fn peer_view_replaces_drops_missing_nodes_and_ignores_stale_epochs() {
        use quorix_http::cluster_service::PrimaryOpenReport;

        let self_id = NodeId::new("a").expect("id");
        let b_id = NodeId::new("b").expect("id");
        let c_id = NodeId::new("c").expect("id");
        let uuid = IndexUuid::from_bytes([7; 16]);
        let mut epoch = (0u64, 0u64);
        let mut map = std::collections::BTreeMap::new();
        map.insert(
            self_id.clone(),
            PrimaryOpenReport {
                process_id: "a-1".to_owned(),
                seq: 1,
                unopened: Some(std::collections::BTreeMap::new()),
                truncated: false,
            },
        );

        let snap1 = std::collections::BTreeMap::from([(
            b_id.clone(),
            PrimaryOpenReport {
                process_id: "b-1".to_owned(),
                seq: 1,
                unopened: Some(std::collections::BTreeMap::from([(uuid, vec![0])])),
                truncated: false,
            },
        )]);
        assert!(apply_replace_peer_reports(
            &self_id,
            &mut epoch,
            &mut map,
            2,
            5,
            snap1.clone()
        ));
        assert!(map.contains_key(&b_id));
        assert!(map.contains_key(&self_id));

        // Stale round from same term and stale term are both ignored.
        assert!(!apply_replace_peer_reports(
            &self_id,
            &mut epoch,
            &mut map,
            2,
            4,
            std::collections::BTreeMap::new()
        ));
        assert!(!apply_replace_peer_reports(
            &self_id,
            &mut epoch,
            &mut map,
            1,
            99,
            std::collections::BTreeMap::new()
        ));
        assert!(map.contains_key(&b_id));

        // Newer snapshot without `b` (e.g. `b` downgraded to 1.1.2 and sent None) drops `b` while
        // preserving `self` and adding `c`.
        let snap2 = std::collections::BTreeMap::from([(
            c_id.clone(),
            PrimaryOpenReport {
                process_id: "c-1".to_owned(),
                seq: 1,
                unopened: Some(std::collections::BTreeMap::new()),
                truncated: false,
            },
        )]);
        assert!(apply_replace_peer_reports(
            &self_id, &mut epoch, &mut map, 2, 6, snap2
        ));
        assert!(!map.contains_key(&b_id), "removed peer must be dropped");
        assert!(map.contains_key(&c_id));
        assert!(map.contains_key(&self_id));

        // Newer term (even lower round) replaces cleanly; empty map clears all peers (1a).
        assert!(apply_replace_peer_reports(
            &self_id,
            &mut epoch,
            &mut map,
            3,
            1,
            std::collections::BTreeMap::new()
        ));
        assert!(!map.contains_key(&c_id));
        assert!(map.contains_key(&self_id));
    }

    #[test]
    fn cut_report_is_replaced_by_complete_report_with_same_seq() {
        use quorix_http::cluster_service::PrimaryOpenReport;
        let cut = PrimaryOpenReport {
            process_id: "p1".to_owned(),
            seq: 5,
            unopened: Some(std::collections::BTreeMap::new()),
            truncated: true,
        };
        let complete = PrimaryOpenReport {
            process_id: "p1".to_owned(),
            seq: 5,
            unopened: Some(std::collections::BTreeMap::new()),
            truncated: false,
        };
        assert!(
            should_accept_open_report(&cut, &complete, "p1"),
            "complete report at same seq must replace truncated report"
        );
        assert!(
            !should_accept_open_report(&complete, &cut, "p1"),
            "truncated report at same seq must not replace complete report"
        );
        assert!(!should_accept_open_report(&complete, &complete, "p1"));
    }

    #[test]
    fn dirty_open_report_rebuilds_once_after_many_finishes() {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
        let dirty = AtomicBool::new(true);
        let calls = AtomicUsize::new(0);
        let mut cached = false;
        let mut rebuild_if_needed = || {
            if take_dirty_for_rebuild(&dirty, cached) {
                calls.fetch_add(1, Ordering::Relaxed);
                cached = true;
            }
        };

        // Initial call builds once; repeated reads hit the cache.
        rebuild_if_needed();
        rebuild_if_needed();
        assert_eq!(calls.load(Ordering::Relaxed), 1);

        // Many finished recoveries only set the dirty flag without scanning.
        for _ in 0..10 {
            dirty.store(true, Ordering::Release);
        }
        assert_eq!(calls.load(Ordering::Relaxed), 1);

        // Next health/ping request rebuilds exactly once, then hits cache again.
        rebuild_if_needed();
        rebuild_if_needed();
        assert_eq!(calls.load(Ordering::Relaxed), 2);
    }
}
