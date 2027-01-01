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

/// Hook returning per-volume disk usage for this node's `path.data` directories (overridden in
/// tests). Returns `None` if any path cannot be probed.
pub type DiskProbeHook = Arc<dyn Fn() -> Option<Vec<quorix_common::VolumeDiskSpace>> + Send + Sync>;

/// Hook returning monotonic milliseconds for disk sample staleness checks (overridden in tests).
pub type ClockHook = Arc<dyn Fn() -> u64 + Send + Sync>;

/// Hook returning rounded per-shard store sizes for copies open on this node.
pub type LocalShardSizesHook = Arc<dyn Fn() -> Vec<super::wire::ShardSizeEntry> + Send + Sync>;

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
    /// Returns rounded per-shard store sizes for open local copies; registered at startup.
    pub local_shard_sizes_hook: OnceLock<LocalShardSizesHook>,
    /// Optional shard-size probe override (used by tests; checked before `local_shard_sizes_hook`).
    shard_sizes_probe: OnceLock<LocalShardSizesHook>,
    /// Optional disk usage probe override (used by tests to avoid host disk dependence).
    disk_probe: OnceLock<DiskProbeHook>,
    /// Optional monotonic clock override (used by tests to control staleness without sleeping).
    clock_hook: OnceLock<ClockHook>,
    /// Process start instant used by the default monotonic clock.
    start_instant: std::time::Instant,
    /// Cached background disk probe result `(volumes, sampled_at_ms)`. Never populated in ping.
    cached_disk: std::sync::Mutex<Option<(Vec<quorix_common::VolumeDiskSpace>, u64)>>,
    /// Cached background shard-size snapshot populated alongside the disk probe (ping takes no
    /// shard lock).
    cached_shard_sizes: std::sync::Mutex<Option<Vec<super::wire::ShardSizeEntry>>>,
    /// Ensures at most one `spawn_blocking` disk probe runs at a time.
    disk_probe_running: AtomicBool,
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
    /// Shared per-member `METHOD_APPLIED_WAIT` watchers keyed by `NodeId` (tagged with
    /// `process_id` so restarted processes never reuse an older process's progress).
    member_watchers:
        std::sync::Mutex<std::collections::BTreeMap<NodeId, (String, Arc<MemberWatcher>)>>,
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
            local_shard_sizes_hook: OnceLock::new(),
            shard_sizes_probe: OnceLock::new(),
            disk_probe: OnceLock::new(),
            clock_hook: OnceLock::new(),
            start_instant: std::time::Instant::now(),
            cached_disk: std::sync::Mutex::new(None),
            cached_shard_sizes: std::sync::Mutex::new(None),
            disk_probe_running: AtomicBool::new(false),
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
            member_watchers: std::sync::Mutex::new(std::collections::BTreeMap::new()),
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

    /// Monotonic timestamp in milliseconds (uses the injected test clock when installed).
    #[must_use]
    pub fn clock_now_ms(&self) -> u64 {
        if let Some(hook) = self.clock_hook.get() {
            return hook();
        }
        u64::try_from(self.start_instant.elapsed().as_millis()).unwrap_or(u64::MAX)
    }

    /// Overrides the monotonic clock used for disk sample age/staleness (used by tests).
    pub fn set_clock_hook(&self, hook: ClockHook) {
        let _ = self.clock_hook.set(hook);
    }

    /// Overrides how this node probes its disk volumes (used by tests).
    pub fn set_disk_probe(&self, hook: DiskProbeHook) {
        let _ = self.disk_probe.set(hook);
    }

    /// Overrides how this node reports rounded per-shard store sizes (used by tests).
    pub fn set_shard_sizes_probe(&self, hook: LocalShardSizesHook) {
        let _ = self.shard_sizes_probe.set(hook);
    }

    /// Returns rounded per-shard store sizes for open local copies, if wired.
    #[must_use]
    pub fn local_shard_sizes(&self) -> Option<Vec<super::wire::ShardSizeEntry>> {
        if let Some(hook) = self.shard_sizes_probe.get() {
            return Some(hook());
        }
        self.local_shard_sizes_hook.get().map(|hook| hook())
    }

    /// Returns the last background-snapshotted per-shard store sizes without taking any shard
    /// lock (used by `METHOD_PING` and the leader loop).
    #[must_use]
    pub fn cached_shard_sizes(&self) -> Option<Vec<super::wire::ShardSizeEntry>> {
        self.cached_shard_sizes
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone()
    }

    fn probe_disk_volumes(&self) -> Option<Vec<quorix_common::VolumeDiskSpace>> {
        if let Some(hook) = self.disk_probe.get() {
            return hook();
        }
        quorix_storage::sample_volume_disk_spaces(&self.path_data).map(|vols| {
            vols.into_iter()
                .map(|s| quorix_common::VolumeDiskSpace {
                    device_id: s.device_id,
                    total_bytes: s.total_bytes,
                    available_bytes: s.available_bytes,
                })
                .collect()
        })
    }

    /// Returns the last cached disk sample with its age without performing any I/O.
    #[must_use]
    pub fn cached_disk_sample(&self) -> Option<super::wire::DiskSample> {
        let guard = self.cached_disk.lock().unwrap_or_else(|p| p.into_inner());
        let (volumes, sampled_at_ms) = guard.as_ref()?;
        Some(super::wire::DiskSample {
            volumes: volumes.clone(),
            age_ms: self.clock_now_ms().saturating_sub(*sampled_at_ms),
        })
    }

    /// Returns the last cached volumes if still within `3 * disk_check_interval`, else `None`.
    #[must_use]
    pub fn cached_disk_volumes(&self) -> Option<Vec<quorix_common::VolumeDiskSpace>> {
        let sample = self.cached_disk_sample()?;
        let max_age_ms =
            u64::try_from(self.settings.disk_check_interval.as_millis()).unwrap_or(u64::MAX);
        (sample.age_ms <= max_age_ms.saturating_mul(3) && !sample.volumes.is_empty())
            .then_some(sample.volumes)
    }

    /// Starts one background `spawn_blocking` disk probe if none is already running.
    /// A stuck filesystem volume never blocks ping or spawns unbounded blocking threads.
    pub fn trigger_disk_probe(self: &Arc<Self>) {
        if self
            .disk_probe_running
            .compare_exchange(
                false,
                true,
                std::sync::atomic::Ordering::AcqRel,
                std::sync::atomic::Ordering::Relaxed,
            )
            .is_err()
        {
            return;
        }
        let core = Arc::clone(self);
        drop(tokio::task::spawn_blocking(move || {
            let result = core.probe_disk_volumes();
            let now_ms = core.clock_now_ms();
            let mut guard = core.cached_disk.lock().unwrap_or_else(|p| p.into_inner());
            *guard = result.filter(|v| !v.is_empty()).map(|v| (v, now_ms));
            drop(guard);
            let sizes = core.local_shard_sizes();
            *core
                .cached_shard_sizes
                .lock()
                .unwrap_or_else(|p| p.into_inner()) = sizes;
            core.disk_probe_running
                .store(false, std::sync::atomic::Ordering::Release);
        }));
    }

    /// Runs one disk probe and updates the cache before returning (used by tests and startup).
    pub async fn refresh_disk_now(self: &Arc<Self>) {
        if self
            .disk_probe_running
            .compare_exchange(
                false,
                true,
                std::sync::atomic::Ordering::AcqRel,
                std::sync::atomic::Ordering::Relaxed,
            )
            .is_err()
        {
            return;
        }
        let core = Arc::clone(self);
        let _ = tokio::task::spawn_blocking(move || {
            let result = core.probe_disk_volumes();
            let now_ms = core.clock_now_ms();
            let mut guard = core.cached_disk.lock().unwrap_or_else(|p| p.into_inner());
            *guard = result.filter(|v| !v.is_empty()).map(|v| (v, now_ms));
            drop(guard);
            let sizes = core.local_shard_sizes();
            *core
                .cached_shard_sizes
                .lock()
                .unwrap_or_else(|p| p.into_inner()) = sizes;
            core.disk_probe_running
                .store(false, std::sync::atomic::Ordering::Release);
        })
        .await;
    }

    /// Periodically triggers background disk probes until `shutdown` flips to `true`.
    pub fn spawn_disk_probe(
        self: &Arc<Self>,
        mut shutdown: watch::Receiver<bool>,
    ) -> tokio::task::JoinHandle<()> {
        let core = Arc::clone(self);
        let interval = core.settings.disk_check_interval;
        tokio::spawn(async move {
            core.trigger_disk_probe();
            let mut ticker = tokio::time::interval(interval);
            ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
            // Consume the immediate first tick since we already triggered above.
            ticker.tick().await;
            loop {
                tokio::select! {
                    _ = ticker.tick() => {
                        if core.is_shutting_down() {
                            break;
                        }
                        core.trigger_disk_probe();
                    }
                    _ = shutdown.changed() => {
                        if *shutdown.borrow() {
                            break;
                        }
                    }
                }
            }
        })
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

    /// Latest cluster state version applied by this node's engine (`0` before first apply).
    #[must_use]
    pub fn applied_state_version(&self) -> u64 {
        self.applied
            .borrow()
            .as_ref()
            .map_or(0, |s| s.state_version)
    }

    /// Records the latest engine-applied `state_version` reported by a peer process.
    pub fn record_member_applied(&self, node_id: &NodeId, process_id: &str, version: u64) {
        let mut map = self
            .member_watchers
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let w = match map.get(node_id) {
            Some((pid, existing)) if pid == process_id => Arc::clone(existing),
            _ if self
                .state()
                .nodes
                .get(node_id)
                .is_some_and(|n| n.process_id == process_id) =>
            {
                let w = Arc::new(MemberWatcher::new());
                map.insert(node_id.clone(), (process_id.to_owned(), Arc::clone(&w)));
                w
            }
            _ => return,
        };
        drop(map);
        w.record(version);
    }

    /// Removes watchers for nodes that left or restarted with a different process id.
    pub fn prune_member_watchers(&self, state: &ClusterState) {
        self.member_watchers
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .retain(|id, (pid, _)| {
                state
                    .nodes
                    .get(id)
                    .is_some_and(|n| n.present && n.process_id == *pid)
            });
    }

    fn arm_member_waiter(
        self: &Arc<Self>,
        node_id: &NodeId,
        process_id: &str,
        target: u64,
    ) -> Option<ArmedWaiter> {
        let watcher = {
            let mut map = self
                .member_watchers
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            match map.get(node_id) {
                Some((pid, w)) if pid == process_id => Arc::clone(w),
                _ => {
                    let w = Arc::new(MemberWatcher::new());
                    map.insert(node_id.clone(), (process_id.to_owned(), Arc::clone(&w)));
                    w
                }
            }
        };
        let rx = watcher.progress.subscribe();
        let (applied, unsup) = *rx.borrow();
        if unsup || applied >= target {
            return None;
        }
        let _guard = WaiterGuard::new(Arc::clone(&watcher));
        watcher.wanted.send_if_modified(|cur| {
            let grow = target > *cur;
            if grow {
                *cur = target;
            }
            grow
        });
        if watcher
            .running
            .compare_exchange(
                false,
                true,
                std::sync::atomic::Ordering::AcqRel,
                std::sync::atomic::Ordering::Acquire,
            )
            .is_ok()
        {
            tokio::spawn(run_member_watcher(
                Arc::clone(self),
                node_id.clone(),
                process_id.to_owned(),
                Arc::clone(&watcher),
            ));
        }
        Some(ArmedWaiter {
            process_id: process_id.to_owned(),
            _guard,
            rx,
        })
    }

    /// Reconciles `pending` and `verified` with currently present cluster members.
    fn sync_applied_waiters(
        self: &Arc<Self>,
        state: &ClusterState,
        target: u64,
        pending: &mut std::collections::BTreeMap<NodeId, ArmedWaiter>,
        verified: &mut std::collections::BTreeMap<NodeId, String>,
    ) {
        pending.retain(|id, armed| {
            state
                .nodes
                .get(id)
                .is_some_and(|n| n.present && n.process_id == armed.process_id)
        });
        verified.retain(|id, pid| {
            state
                .nodes
                .get(id)
                .is_some_and(|n| n.present && n.process_id == *pid)
        });
        for node in state.nodes.values() {
            if node.id == self.node_id
                || !node.present
                || pending.contains_key(&node.id)
                || verified.contains_key(&node.id)
            {
                continue;
            }
            match self.arm_member_waiter(&node.id, &node.process_id, target) {
                Some(armed) => {
                    pending.insert(node.id.clone(), armed);
                }
                None => {
                    verified.insert(node.id.clone(), node.process_id.clone());
                }
            }
        }
    }

    /// How many callers of [`Self::wait_members_applied`] wait for `node` right now. While there
    /// is none, no answer of a call that is open to that node counts any more.
    #[must_use]
    pub fn applied_waiters(&self, node: &NodeId) -> usize {
        self.member_watchers
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .get(node)
            .map_or(0, |(_, watcher)| {
                watcher.waiters.load(std::sync::atomic::Ordering::Acquire)
            })
    }

    /// Waits until this node's engine has applied at least `target_version`, or until `deadline`.
    pub async fn wait_local_applied(
        &self,
        target_version: u64,
        deadline: tokio::time::Instant,
    ) -> bool {
        let mut rx = self.applied.subscribe();
        if rx
            .borrow()
            .as_ref()
            .is_some_and(|s| s.state_version >= target_version)
        {
            return true;
        }
        if tokio::time::Instant::now() >= deadline {
            return false;
        }
        let ready = rx.wait_for(|state| {
            state
                .as_ref()
                .is_some_and(|s| s.state_version >= target_version)
        });
        matches!(tokio::time::timeout_at(deadline, ready).await, Ok(Ok(_)))
    }

    /// Waits until this node and every currently present cluster member's engine has applied
    /// `target_version`, or until `timeout` elapses. At most one `METHOD_APPLIED_WAIT` call is
    /// open per peer process while waiters exist. Departed members drop out immediately,
    /// restarted peers re-arm against their new process id, and peers lacking
    /// `METHOD_APPLIED_WAIT` are skipped.
    pub async fn wait_members_applied(
        self: &Arc<Self>,
        target_version: u64,
        timeout: std::time::Duration,
    ) -> bool {
        use quorix_common::MetadataStore;

        let deadline = tokio::time::Instant::now()
            .checked_add(timeout)
            .unwrap_or_else(|| {
                tokio::time::Instant::now() + std::time::Duration::from_secs(86_400)
            });
        // Subscribe before snapshotting members so no leave or restart is missed.
        let mut state_changes = self.raft.subscribe();
        let state = self.state();
        let has_others = state
            .nodes
            .values()
            .any(|n| n.id != self.node_id && n.present);
        if !has_others {
            return if timeout.is_zero() {
                self.applied_state_version() >= target_version
            } else {
                self.wait_local_applied(target_version, deadline).await
            };
        }
        if timeout.is_zero() {
            let map = self
                .member_watchers
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            return self.applied_state_version() >= target_version
                && state
                    .nodes
                    .values()
                    .filter(|n| n.id != self.node_id && n.present)
                    .all(|n| {
                        map.get(&n.id).is_some_and(|(pid, w)| {
                            let (applied, unsup) = *w.progress.borrow();
                            pid == &n.process_id && (unsup || applied >= target_version)
                        })
                    });
        }

        let mut verified = std::collections::BTreeMap::new();
        let mut pending = std::collections::BTreeMap::new();
        self.sync_applied_waiters(&state, target_version, &mut pending, &mut verified);
        if !self.wait_local_applied(target_version, deadline).await {
            return false;
        }
        loop {
            while let Some(head_id) = pending.keys().next().cloned() {
                let mut rx = pending[&head_id].rx.clone();
                let (applied, unsup) = *rx.borrow();
                if unsup || applied >= target_version {
                    if let Some(done) = pending.remove(&head_id) {
                        verified.insert(head_id, done.process_id);
                    }
                    continue;
                }
                tokio::select! {
                    res = rx.wait_for(|&(applied, unsup)| unsup || applied >= target_version) => {
                        if res.is_err() {
                            return false;
                        }
                        if let Some(done) = pending.remove(&head_id) {
                            verified.insert(head_id, done.process_id);
                        }
                    }
                    changed = state_changes.changed() => {
                        if changed.is_err() {
                            return false;
                        }
                        self.sync_applied_waiters(&self.state(), target_version, &mut pending, &mut verified);
                    }
                    () = tokio::time::sleep_until(deadline) => return false,
                }
            }
            // Re-check all current members and process ids before reporting success: a peer that
            // already answered may have restarted (and reopened HTTP before applying state).
            self.sync_applied_waiters(&self.state(), target_version, &mut pending, &mut verified);
            if pending.is_empty() {
                return true;
            }
        }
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

/// Shared per-`(node_id, process_id)` watcher keeping at most one open `METHOD_APPLIED_WAIT`
/// RPC while any caller waits for that member's engine to apply a state version.
struct MemberWatcher {
    /// `(applied_state_version, unsupported_method)`.
    progress: watch::Sender<(u64, bool)>,
    /// Highest `state_version` requested by any waiter for this peer process.
    wanted: watch::Sender<u64>,
    /// Active waiter count; when it drops to zero `idle_notify` stops the open poll.
    waiters: std::sync::atomic::AtomicUsize,
    idle_notify: tokio::sync::Notify,
    running: AtomicBool,
}

impl MemberWatcher {
    fn new() -> Self {
        Self {
            progress: watch::channel((0, false)).0,
            wanted: watch::channel(0).0,
            waiters: std::sync::atomic::AtomicUsize::new(0),
            idle_notify: tokio::sync::Notify::new(),
            running: AtomicBool::new(false),
        }
    }

    fn record(&self, version: u64) {
        self.progress.send_if_modified(|(cur, _)| {
            if version > *cur {
                *cur = version;
                true
            } else {
                false
            }
        });
    }

    fn mark_unsupported(&self, core: &ClusterCore, node_id: &NodeId) {
        let changed = self.progress.send_if_modified(|(_, unsup)| {
            if *unsup {
                false
            } else {
                *unsup = true;
                true
            }
        });
        if changed {
            core.logger.info(
                "cluster",
                "peer_without_applied_wait",
                &[("node", node_id.as_str())],
            );
        }
    }

    fn should_run(&self, core: &ClusterCore, node_id: &NodeId, process_id: &str) -> bool {
        if self.waiters.load(std::sync::atomic::Ordering::Acquire) == 0 {
            return false;
        }
        let (applied, unsupported) = *self.progress.borrow();
        if unsupported || applied >= *self.wanted.borrow() {
            return false;
        }
        core.state()
            .nodes
            .get(node_id)
            .is_some_and(|n| n.present && n.process_id == process_id)
    }
}

struct ArmedWaiter {
    process_id: String,
    _guard: WaiterGuard,
    rx: watch::Receiver<(u64, bool)>,
}

struct WaiterGuard(Arc<MemberWatcher>);

impl WaiterGuard {
    fn new(watcher: Arc<MemberWatcher>) -> Self {
        watcher
            .waiters
            .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        Self(watcher)
    }
}

impl Drop for WaiterGuard {
    fn drop(&mut self) {
        if self
            .0
            .waiters
            .fetch_sub(1, std::sync::atomic::Ordering::AcqRel)
            == 1
        {
            self.0.idle_notify.notify_waiters();
        }
    }
}

/// Long-poll window for a single shared `METHOD_APPLIED_WAIT` call.
const WATCHER_CALL_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(5);
/// Pause before retrying after a transient `METHOD_APPLIED_WAIT` RPC error.
const WATCHER_RETRY_PAUSE: std::time::Duration = std::time::Duration::from_millis(50);

async fn run_member_watcher(
    core: Arc<ClusterCore>,
    node_id: NodeId,
    process_id: String,
    watcher: Arc<MemberWatcher>,
) {
    use super::calls::{CallSpec, call_collect};
    use super::wire::{
        AppliedWaitReply, AppliedWaitRequest, MAX_CONTROL_ANSWER, METHOD_APPLIED_WAIT, decode,
        encode,
    };
    use quorix_transport::CallClass;

    loop {
        while watcher.should_run(&core, &node_id, &process_id) {
            let (cur_applied, _) = *watcher.progress.borrow();
            let target = *watcher.wanted.borrow();
            let timeout_ms = u64::try_from(WATCHER_CALL_TIMEOUT.as_millis()).unwrap_or(u64::MAX);
            let req = AppliedWaitRequest {
                state_version: target,
                after_version: cur_applied,
                timeout_ms,
            };
            let body = encode(&req).unwrap_or_default();
            let idle = watcher.idle_notify.notified();
            tokio::pin!(idle);
            idle.as_mut().enable();
            if watcher.waiters.load(std::sync::atomic::Ordering::Acquire) == 0 {
                break;
            }
            let call = call_collect(
                &core.network,
                &node_id,
                CallSpec {
                    class: CallClass::Control,
                    method: METHOD_APPLIED_WAIT,
                    header: Vec::new(),
                    body,
                    timeout: WATCHER_CALL_TIMEOUT,
                },
                MAX_CONTROL_ANSWER,
            );
            let outcome = tokio::select! {
                res = call => Some(res.and_then(|bytes| decode::<AppliedWaitReply>(&bytes))),
                () = idle => None,
            };
            let Some(outcome) = outcome else {
                continue;
            };
            match outcome {
                Ok(reply) => {
                    watcher.record(reply.applied_state_version);
                }
                Err(err) if err.is_unsupported_method(METHOD_APPLIED_WAIT) => {
                    watcher.mark_unsupported(&core, &node_id);
                    break;
                }
                Err(_) => {
                    let retry_idle = watcher.idle_notify.notified();
                    tokio::pin!(retry_idle);
                    retry_idle.as_mut().enable();
                    if watcher.waiters.load(std::sync::atomic::Ordering::Acquire) == 0 {
                        break;
                    }
                    tokio::select! {
                        () = tokio::time::sleep(WATCHER_RETRY_PAUSE) => {}
                        () = retry_idle => {}
                    }
                }
            }
        }
        watcher
            .running
            .store(false, std::sync::atomic::Ordering::Release);
        // Re-check after clearing `running` so a waiter that arrived right as the loop exited
        // never gets stranded without a running watcher.
        if watcher.should_run(&core, &node_id, &process_id)
            && watcher
                .running
                .compare_exchange(
                    false,
                    true,
                    std::sync::atomic::Ordering::AcqRel,
                    std::sync::atomic::Ordering::Acquire,
                )
                .is_ok()
        {
            continue;
        }
        break;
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
