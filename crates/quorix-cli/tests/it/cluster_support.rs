//! Shared parts of the tests with several nodes: nodes on real sockets and files in one
//! process, and a layer that cuts, holds and releases the calls between them on command.

use std::collections::BTreeMap;
use std::future::Future;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

use quorix_cli::cluster::core::CallGate;
use quorix_cli::config::FollowerCheckConfig;
use quorix_cli::{HttpReply, NodeConfig, QuorixNode, http_request};
use quorix_common::{BoxFuture, IndexAllocation, IndexUuid, NodeId};
use quorix_transport::NodeCallError;
use tokio::sync::watch;

/// Hang guard of every wait for a state.
pub const WAIT: Duration = Duration::from_secs(90);
/// Time given to a node to stop.
pub const GRACE: Duration = Duration::from_secs(10);

pub struct TempDir(pub PathBuf);

impl TempDir {
    pub fn new(label: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(1);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "quorix-cluster-test-{label}-{}-{id}",
            std::process::id()
        ));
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

/// Fixed ports of a node, so that a restarted node comes back on its addresses. A port of 0 is
/// replaced by a [`reserved_port`].
#[derive(Clone, Copy, Default)]
pub struct Ports {
    pub control: u16,
    pub data: u16,
}

pub fn config(name: &str, dir: &TempDir, seeds: Vec<String>, ports: Ports) -> NodeConfig {
    config_with_roles(name, dir, seeds, ports, &[])
}

/// Like [`config`]; a non-empty `roles` replaces the default node roles.
pub fn config_with_roles(
    name: &str,
    dir: &TempDir,
    seeds: Vec<String>,
    ports: Ports,
    roles: &[&str],
) -> NodeConfig {
    config_with(name, dir, seeds, ports, roles, false)
}

/// The disk of the computer that runs the tests must not decide their result. The tests of the
/// watermarks themselves (label `disk-wm...`) hand in their own samples and need the defaults.
fn watermarks_for(dir: &TempDir) -> quorix_cli::DiskWatermarks {
    if dir.0.to_string_lossy().contains("-disk-wm") {
        quorix_cli::DiskWatermarks::default()
    } else {
        quorix_cli::DiskWatermarks::disabled_for_tests()
    }
}

/// Like [`config_with_roles`]; `secure` turns security on, with certificates between the nodes.
pub fn config_with(
    name: &str,
    dir: &TempDir,
    seeds: Vec<String>,
    ports: Ports,
    roles: &[&str],
    secure: bool,
) -> NodeConfig {
    let fixed = |port: u16| if port == 0 { reserved_port() } else { port };
    let mut config = NodeConfig {
        cluster_name: "test-cluster".to_owned(),
        node_name: name.to_owned(),
        http_port: 0,
        transport_port: fixed(ports.data),
        transport_control_port: fixed(ports.control),
        path_data: vec![dir.0.join(name)],
        // One directory for the snapshots of all nodes, as a shared file system.
        path_repo: vec![dir.0.join("repos")],
        discovery_seed_hosts: seeds,
        initial_cluster_manager_nodes: vec!["a".to_owned(), "b".to_owned(), "c".to_owned()],
        follower_check: FollowerCheckConfig {
            interval: Duration::from_millis(200),
            timeout: Duration::from_secs(2),
            retry_count: 2,
        },
        node_left_delay: Duration::from_secs(600),
        disk_watermarks: watermarks_for(dir),
        ..NodeConfig::default()
    };
    if !roles.is_empty() {
        config.node_roles = roles.iter().map(|role| (*role).to_owned()).collect();
    }
    if secure {
        let tls = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("testdata/tls");
        config.security_enabled = true;
        config.http_tls_opt_out = true;
        config.transport_tls = Some(quorix_cli::config::TransportTlsConfig {
            cert_file: tls.join("tls.crt"),
            key_file: tls.join("tls.key"),
            ca_file: Some(tls.join("ca.crt")),
            server_name: "localhost".to_owned(),
            nodes_dn: Vec::new(),
            client_auth: true,
        });
    }
    config
}

/// Waits until `check` holds; gives up after [`WAIT`] (a hang guard, never part of a result).
pub async fn wait_for<F, Fut>(what: &str, mut check: F)
where
    F: FnMut() -> Fut,
    Fut: Future<Output = bool>,
{
    let deadline = tokio::time::Instant::now() + WAIT;
    while !check().await {
        assert!(
            tokio::time::Instant::now() < deadline,
            "gave up waiting for: {what}"
        );
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
}

pub fn ports_of(node: &QuorixNode) -> Ports {
    let core = node.cluster_core().expect("clustered node");
    Ports {
        control: core.transport.control_addr().port(),
        data: core.transport.data_addr().port(),
    }
}

pub fn seed_of(node: &QuorixNode) -> String {
    format!("127.0.0.1:{}", ports_of(node).control)
}

/// `true` when the node's own state lists `count` present nodes and a leader is known.
pub fn formed(node: &QuorixNode, count: usize) -> bool {
    let core = node.cluster_core().expect("clustered node");
    let state = core.state();
    core.leader_id().is_some() && state.nodes.values().filter(|n| n.present).count() == count
}

pub async fn start_cluster(dir: &TempDir) -> (QuorixNode, QuorixNode, QuorixNode) {
    start_cluster_with_roles(dir, &[]).await
}

/// Starts three nodes; node `a` gets `a_roles` when it is not empty.
pub async fn start_cluster_with_roles(
    dir: &TempDir,
    a_roles: &[&str],
) -> (QuorixNode, QuorixNode, QuorixNode) {
    start_cluster_with(dir, a_roles, false).await
}

/// Starts three nodes; node `a` gets `a_roles` when it is not empty.
pub async fn start_cluster_with(
    dir: &TempDir,
    a_roles: &[&str],
    secure: bool,
) -> (QuorixNode, QuorixNode, QuorixNode) {
    let a = QuorixNode::start(config_with(
        "a",
        dir,
        Vec::new(),
        Ports::default(),
        a_roles,
        secure,
    ))
    .await
    .expect("start a");
    let seed = seed_of(&a);
    let b = QuorixNode::start(config_with(
        "b",
        dir,
        vec![seed.clone()],
        Ports::default(),
        &[],
        secure,
    ))
    .await
    .expect("start b");
    let c = QuorixNode::start(config_with(
        "c",
        dir,
        vec![seed],
        Ports::default(),
        &[],
        secure,
    ))
    .await
    .expect("start c");
    (a, b, c)
}

pub async fn stop(node: QuorixNode) {
    node.shutdown_gracefully(GRACE).await.expect("shutdown");
}

pub fn addr(node: &QuorixNode) -> SocketAddr {
    node.local_addr()
}

/// A port that stays with this process until it ends, also while no node listens on it. It lies
/// below the range from which systems take the ports of outgoing connections, and a locked file
/// keeps the other test processes away, so a node can stop and come back on it.
pub fn reserved_port() -> u16 {
    static HELD: Mutex<Vec<std::fs::File>> = Mutex::new(Vec::new());
    let dir = std::env::temp_dir().join("quorix-test-ports");
    std::fs::create_dir_all(&dir).expect("create the directory of the port locks");
    let mut held = HELD.lock().unwrap_or_else(|p| p.into_inner());
    for port in 20_000..27_000 {
        let lock = std::fs::File::options()
            .create(true)
            .append(true)
            .open(dir.join(port.to_string()))
            .expect("open the lock of a port");
        if lock.try_lock().is_err() {
            continue;
        }
        let free = std::net::TcpListener::bind(("127.0.0.1", port)).is_ok()
            && std::net::UdpSocket::bind(("127.0.0.1", port)).is_ok();
        if free {
            held.push(lock);
            return port;
        }
    }
    panic!("no free port between 20000 and 27000");
}

// ---- the layer between the nodes -------------------------------------------------------------

/// What a rule does with the calls it matches.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    /// The receiver refuses the call at once, as a refused connection would.
    Cut,
    /// The receiver keeps the call until the rule is lifted or the caller's deadline ends it.
    Hold,
    /// The next call fails as if the connection broke in the middle; then the rule is gone.
    BreakOnce,
    /// The next call is kept until [`Net::lift_all`], while those after it pass.
    HoldNext,
}

struct Rule {
    from: NodeId,
    to: NodeId,
    prefix: String,
    kind: Kind,
}

#[derive(Default)]
struct NetState {
    rules: Vec<Rule>,
    /// Calls that wait on a [`Kind::Hold`] rule right now: sender, receiver, method.
    held: Vec<(NodeId, NodeId, String)>,
    /// How often every rule was lifted.
    lifted: u64,
}

/// The rules of all links. Every node asks it before it runs a call it received.
pub struct Net {
    state: Mutex<NetState>,
    changes: watch::Sender<u64>,
}

impl Net {
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(NetState::default()),
            changes: watch::channel(0).0,
        })
    }

    pub fn gate_for(self: &Arc<Self>, me: NodeId) -> Arc<dyn CallGate> {
        Arc::new(NodeGate {
            me,
            net: Arc::clone(self),
        })
    }

    fn lock(&self) -> MutexGuard<'_, NetState> {
        self.state.lock().unwrap_or_else(|p| p.into_inner())
    }

    fn changed(&self) {
        self.changes.send_modify(|v| *v += 1);
    }

    /// Applies `kind` to the calls from `from` to `to` whose method starts with `prefix`
    /// (an empty prefix matches every call).
    pub fn set(&self, from: &NodeId, to: &NodeId, prefix: &str, kind: Kind) {
        let mut state = self.lock();
        state
            .rules
            .retain(|r| !(r.from == *from && r.to == *to && r.prefix == prefix));
        state.rules.push(Rule {
            from: from.clone(),
            to: to.clone(),
            prefix: prefix.to_owned(),
            kind,
        });
        drop(state);
        self.changed();
    }

    /// Cuts every call between `a` and `b`, both ways.
    pub fn cut_both(&self, a: &NodeId, b: &NodeId) {
        self.set(a, b, "", Kind::Cut);
        self.set(b, a, "", Kind::Cut);
    }

    /// Lifts the rule of one link and prefix; held calls go on.
    pub fn lift(&self, from: &NodeId, to: &NodeId, prefix: &str) {
        self.lock()
            .rules
            .retain(|r| !(r.from == *from && r.to == *to && r.prefix == prefix));
        self.changed();
    }

    /// Lifts every rule.
    pub fn lift_all(&self) {
        let mut state = self.lock();
        state.rules.clear();
        state.lifted += 1;
        drop(state);
        self.changed();
    }

    fn lookup(&self, from: &NodeId, to: &NodeId, method: &str) -> Option<Kind> {
        self.lock()
            .rules
            .iter()
            .filter(|r| r.from == *from && r.to == *to && method.starts_with(&r.prefix))
            .max_by_key(|r| r.prefix.len())
            .map(|r| r.kind)
    }

    /// Takes away a rule that is for one call; `false` when another call was faster.
    fn take_once(&self, kind: Kind, from: &NodeId, to: &NodeId, method: &str) -> bool {
        let mut state = self.lock();
        let at = state.rules.iter().position(|r| {
            r.kind == kind && r.from == *from && r.to == *to && method.starts_with(&r.prefix)
        });
        at.map(|at| state.rules.remove(at)).is_some()
    }

    fn enter_hold(self: &Arc<Self>, from: &NodeId, to: &NodeId, method: &str) -> HoldGuard {
        let entry = (from.clone(), to.clone(), method.to_owned());
        self.lock().held.push(entry.clone());
        self.changed();
        HoldGuard {
            net: Arc::clone(self),
            entry,
        }
    }

    /// Waits until a call to `to` whose method starts with `prefix` is held, whoever sent it.
    pub async fn wait_held(&self, to: &NodeId, prefix: &str) {
        let mut rx = self.changes.subscribe();
        let deadline = tokio::time::Instant::now() + WAIT;
        loop {
            let seen = self
                .lock()
                .held
                .iter()
                .any(|(_, t, m)| t == to && m.starts_with(prefix));
            if seen {
                return;
            }
            let waited = tokio::time::timeout_at(deadline, rx.changed()).await;
            assert!(
                matches!(waited, Ok(Ok(()))),
                "gave up waiting for a held call to {to:?} ({prefix})"
            );
        }
    }
}

struct HoldGuard {
    net: Arc<Net>,
    entry: (NodeId, NodeId, String),
}

impl Drop for HoldGuard {
    fn drop(&mut self) {
        let mut state = self.net.lock();
        if let Some(at) = state.held.iter().position(|e| *e == self.entry) {
            state.held.remove(at);
        }
        drop(state);
        self.net.changed();
    }
}

struct NodeGate {
    me: NodeId,
    net: Arc<Net>,
}

impl CallGate for NodeGate {
    fn admit<'a>(
        &'a self,
        from: &'a NodeId,
        method: &'a str,
    ) -> BoxFuture<'a, Result<(), NodeCallError>> {
        Box::pin(async move {
            let mut rx = self.net.changes.subscribe();
            let mut hold = None;
            loop {
                match self.net.lookup(from, &self.me, method) {
                    None => return Ok(()),
                    Some(Kind::Cut) => {
                        return Err(NodeCallError::new(
                            503,
                            "node_not_connected_exception",
                            "the link is cut by the test",
                            false,
                        ));
                    }
                    Some(Kind::BreakOnce) => {
                        if self.net.take_once(Kind::BreakOnce, from, &self.me, method) {
                            return Err(NodeCallError::cut("the test broke the connection"));
                        }
                        continue;
                    }
                    Some(Kind::HoldNext) => {
                        let lifted = self.net.lock().lifted;
                        if !self.net.take_once(Kind::HoldNext, from, &self.me, method) {
                            continue;
                        }
                        let _held = self.net.enter_hold(from, &self.me, method);
                        while self.net.lock().lifted == lifted && rx.changed().await.is_ok() {}
                        return Ok(());
                    }
                    Some(Kind::Hold) => {
                        if hold.is_none() {
                            hold = Some(self.net.enter_hold(from, &self.me, method));
                        }
                    }
                }
                if rx.changed().await.is_err() {
                    return Ok(());
                }
            }
        })
    }
}

// ---- three nodes ------------------------------------------------------------------------------

pub const NAMES: [&str; 3] = ["a", "b", "c"];

struct Slot {
    secure: bool,
    roles: Vec<&'static str>,
    ports: Ports,
    id: NodeId,
    node: Option<QuorixNode>,
}

/// Three nodes that can be stopped, started again and cut from each other.
pub struct Cluster {
    pub dir: TempDir,
    pub net: Arc<Net>,
    slots: BTreeMap<&'static str, Slot>,
}

impl Cluster {
    /// Starts the three nodes and waits until each one sees all of them and a leader.
    pub async fn start(label: &str) -> Self {
        Self::start_with_roles(label, &[]).await
    }

    /// Like [`Self::start`], with node `a` limited to `a_roles` when that is not empty.
    pub async fn start_with_roles(label: &str, a_roles: &'static [&'static str]) -> Self {
        Self::start_with(label, a_roles, false).await
    }

    /// Like [`Self::start_with_roles`]; `secure` turns security on in every node.
    pub async fn start_with(label: &str, a_roles: &'static [&'static str], secure: bool) -> Self {
        let dir = TempDir::new(label);
        let net = Net::new();
        let (a, b, c) = start_cluster_with(&dir, a_roles, secure).await;
        let mut slots = BTreeMap::new();
        for (name, node) in [("a", a), ("b", b), ("c", c)] {
            let roles = if name == "a" {
                a_roles.to_vec()
            } else {
                Vec::new()
            };
            slots.insert(name, Self::slot(&net, node, secure, roles));
        }
        let cluster = Self { dir, net, slots };
        cluster.wait_formed().await;
        cluster
    }

    /// Starts the nodes a and b only; [`Self::add_third`] brings c later.
    pub async fn start_two(label: &str) -> Self {
        let dir = TempDir::new(label);
        let net = Net::new();
        // A cluster that starts with two nodes names those two, or it would wait for the third.
        let two = |name: &str, seeds: Vec<String>| {
            let mut config = config(name, &dir, seeds, Ports::default());
            config.initial_cluster_manager_nodes = vec!["a".to_owned(), "b".to_owned()];
            config
        };
        let a = QuorixNode::start(two("a", Vec::new()))
            .await
            .expect("start a");
        let seed = seed_of(&a);
        let b = QuorixNode::start(two("b", vec![seed]))
            .await
            .expect("start b");
        let mut slots = BTreeMap::new();
        for (name, node) in [("a", a), ("b", b)] {
            slots.insert(name, Self::slot(&net, node, false, Vec::new()));
        }
        slots.insert(
            "c",
            Slot {
                secure: false,
                roles: Vec::new(),
                ports: Ports::default(),
                id: NodeId::new("not-started").expect("id"),
                node: None,
            },
        );
        let cluster = Self { dir, net, slots };
        cluster.wait_formed().await;
        cluster
    }

    /// Starts the node c, a new node that joins the running cluster.
    pub async fn add_third(&mut self) {
        let seed = seed_of(self.node("a"));
        let node = QuorixNode::start(config("c", &self.dir, vec![seed], Ports::default()))
            .await
            .expect("start c");
        let slot = Self::slot(&self.net, node, false, Vec::new());
        self.slots.insert("c", slot);
        self.wait_formed().await;
    }

    fn slot(net: &Arc<Net>, node: QuorixNode, secure: bool, roles: Vec<&'static str>) -> Slot {
        let core = node.cluster_core().expect("clustered node");
        let id = core.node_id.clone();
        let gate: Arc<dyn CallGate> = Arc::new(NodeGate {
            me: id.clone(),
            net: Arc::clone(net),
        });
        let _ = core.gate.set(gate);
        // Pin every test cluster node to a fixed empty volume so results never depend on the host disk.
        core.set_disk_probe(Arc::new(|| {
            Some(vec![quorix_common::VolumeDiskSpace {
                device_id: 1,
                total_bytes: 100 << 30,
                available_bytes: 100 << 30,
            }])
        }));
        Slot {
            secure,
            roles,
            ports: ports_of(&node),
            id,
            node: Some(node),
        }
    }

    /// Waits until every running node sees all running nodes present and a leader, the
    /// cluster has its placement version and knows the process of every node. The last one
    /// raises terms, which must not happen in the middle of a test.
    pub async fn wait_formed(&self) {
        let count = self.alive().len();
        // Auto-raise stops at HISTORY_PLACEMENT_VERSION (4); version 5 is raised only at first resize.
        let wanted_placement = quorix_common::HISTORY_PLACEMENT_VERSION;
        wait_for("all running nodes present in every state", || async {
            self.alive().iter().all(|via| {
                let state = self.node(via).cluster_core().expect("core").state();
                formed(self.node(via), count)
                    && state.placement_version >= wanted_placement
                    && self.alive().iter().all(|name| {
                        let own = self.node(name).cluster_core().expect("core").describe();
                        state
                            .nodes
                            .get(&own.id)
                            .is_some_and(|known| known.process_id == own.process_id)
                    })
            })
        })
        .await;
    }

    pub fn node(&self, name: &str) -> &QuorixNode {
        self.slots[name].node.as_ref().expect("the node runs")
    }

    pub fn id(&self, name: &str) -> NodeId {
        self.slots[name].id.clone()
    }

    pub fn name_of(&self, id: &NodeId) -> &'static str {
        self.slots
            .iter()
            .find(|(_, slot)| slot.id == *id)
            .map(|(name, _)| name)
            .expect("a node of the cluster")
    }

    pub fn alive(&self) -> Vec<&'static str> {
        self.slots
            .iter()
            .filter(|(_, slot)| slot.node.is_some())
            .map(|(name, _)| *name)
            .collect()
    }

    /// Stops a node the orderly way.
    pub async fn stop(&mut self, name: &str) {
        let node = self.slots.get_mut(name).and_then(|s| s.node.take());
        stop(node.expect("the node runs")).await;
    }

    /// Starts a stopped node again on its old ports and files.
    pub async fn restart(&mut self, name: &str) {
        let seeds: Vec<String> = self
            .alive()
            .first()
            .map(|other| vec![seed_of(self.node(other))])
            .unwrap_or_default();
        let ports = self.slots[name].ports;
        let roles = self.slots[name].roles.clone();
        let secure = self.slots[name].secure;
        let node = QuorixNode::start(config_with(name, &self.dir, seeds, ports, &roles, secure))
            .await
            .expect("restart node");
        let core = node.cluster_core().expect("clustered node");
        assert_eq!(core.node_id, self.slots[name].id, "the node keeps its id");
        let gate: Arc<dyn CallGate> = Arc::new(NodeGate {
            me: core.node_id.clone(),
            net: Arc::clone(&self.net),
        });
        let _ = core.gate.set(gate);
        // Pin every test cluster node to a fixed empty volume so results never depend on the host disk.
        core.set_disk_probe(Arc::new(|| {
            Some(vec![quorix_common::VolumeDiskSpace {
                device_id: 1,
                total_bytes: 100 << 30,
                available_bytes: 100 << 30,
            }])
        }));
        self.slots.get_mut(name).expect("slot").node = Some(node);
    }

    pub async fn shutdown(mut self) {
        for name in NAMES.iter().rev() {
            if self.slots[name].node.is_some() {
                self.stop(name).await;
            }
        }
    }

    pub async fn http(&self, name: &str, method: &str, path: &str, body: &str) -> HttpReply {
        http_request(addr(self.node(name)), method, path, body)
            .await
            .expect("http request")
    }

    /// The index with its allocation as the node's own state shows it.
    pub fn allocation(&self, name: &str, index: &str) -> Option<(IndexUuid, IndexAllocation)> {
        let state = self.node(name).cluster_core()?.state();
        let meta = state.index_by_name(index)?;
        Some((meta.uuid, meta.allocation.clone()))
    }

    /// The node that is primary in the state of every running node, if they agree.
    pub fn agreed_primary(&self, index: &str) -> Option<&'static str> {
        let mut seen = None;
        for name in self.alive() {
            let (_, alloc) = self.allocation(name, index)?;
            let primary = self.name_of(alloc.primary.as_ref()?);
            if *seen.get_or_insert(primary) != primary {
                return None;
            }
        }
        seen
    }

    /// Waits until every running node's state lists `count` copies in sync, none recovering,
    /// and the same primary.
    pub async fn wait_in_sync(&self, index: &str, count: usize) -> &'static str {
        wait_for("the copies in sync everywhere", || async {
            self.agreed_primary(index).is_some()
                && self.alive().iter().all(|name| {
                    self.allocation(name, index).is_some_and(|(_, alloc)| {
                        alloc.in_sync.len() == count && alloc.recovering.is_empty()
                    })
                })
        })
        .await;
        self.agreed_primary(index).expect("a primary")
    }

    /// Creates an index with one shard.
    pub async fn create(&self, via: &str, index: &str, replicas: u32) {
        let body =
            format!(r#"{{"settings":{{"number_of_shards":1,"number_of_replicas":{replicas}}}}}"#);
        let reply = self.http(via, "PUT", &format!("/{index}"), &body).await;
        assert_eq!(reply.status, 200, "{}", reply.body);
    }

    /// Writes a document through `via`; `true` when the write was acknowledged.
    pub async fn put(&self, via: &str, index: &str, id: &str, body: &str) -> bool {
        let reply = self
            .http(via, "PUT", &format!("/{index}/_doc/{id}"), body)
            .await;
        reply.status == 200 || reply.status == 201
    }

    /// What the copy on `name` holds for `id`: version, sequence number, term and source.
    pub fn doc_on(&self, name: &str, index: &str, id: &str) -> Option<(u64, i64, u64, Vec<u8>)> {
        let engine = self.node(name).engine().expect("engine");
        let snap = engine.get_doc(index, id, true, false).ok()??;
        Some((
            snap.version,
            snap.seq_no,
            snap.primary_term,
            snap.source.to_vec(),
        ))
    }

    /// Checks that every listed node holds the same version of each id, or none of them holds
    /// it. Returns the number of ids that exist.
    pub fn assert_copies_equal(&self, nodes: &[&str], index: &str, ids: &[String]) -> usize {
        let mut existing = 0;
        for id in ids {
            let first = self.doc_on(nodes[0], index, id);
            for other in &nodes[1..] {
                assert_eq!(
                    self.doc_on(other, index, id),
                    first,
                    "[{id}] differs between {} and {other}",
                    nodes[0]
                );
            }
            existing += usize::from(first.is_some());
        }
        existing
    }

    /// Waits until the health of `index`, asked at `via`, has the colour `status`.
    pub async fn wait_health(&self, via: &str, index: &str, status: &str) {
        wait_for(&format!("health {status} of {index}"), || async {
            let reply = http_request(
                addr(self.node(via)),
                "GET",
                &format!("/_cluster/health/{index}"),
                "",
            )
            .await;
            reply
                .ok()
                .and_then(|r| r.json().ok())
                .is_some_and(|j| j["status"] == status)
        })
        .await;
    }
}
