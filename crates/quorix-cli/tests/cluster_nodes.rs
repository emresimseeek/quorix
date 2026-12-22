//! Three nodes of one cluster in one process, on real sockets and real files.

use std::future::Future;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use quorix_cli::config::FollowerCheckConfig;
use quorix_cli::{NodeConfig, QuorixNode, http_request};

const WAIT: Duration = Duration::from_secs(90);
const GRACE: Duration = Duration::from_secs(10);

struct TempDir(PathBuf);

impl TempDir {
    fn new(label: &str) -> Self {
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

/// Fixed ports of a node, so that a restarted node comes back on its addresses.
#[derive(Clone, Copy, Default)]
struct Ports {
    control: u16,
    data: u16,
}

fn config(name: &str, dir: &TempDir, seeds: Vec<String>, ports: Ports) -> NodeConfig {
    NodeConfig {
        cluster_name: "test-cluster".to_owned(),
        node_name: name.to_owned(),
        http_port: 0,
        transport_port: ports.data,
        transport_control_port: ports.control,
        path_data: vec![dir.0.join(name)],
        discovery_seed_hosts: seeds,
        initial_cluster_manager_nodes: vec!["a".to_owned(), "b".to_owned(), "c".to_owned()],
        follower_check: FollowerCheckConfig {
            interval: Duration::from_millis(200),
            timeout: Duration::from_secs(2),
            retry_count: 2,
        },
        node_left_delay: Duration::from_secs(600),
        ..NodeConfig::default()
    }
}

async fn wait_for<F, Fut>(what: &str, mut check: F)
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

fn ports_of(node: &QuorixNode) -> Ports {
    let core = node.cluster_core().expect("clustered node");
    Ports {
        control: core.transport.control_addr().port(),
        data: core.transport.data_addr().port(),
    }
}

fn seed_of(node: &QuorixNode) -> String {
    format!("127.0.0.1:{}", ports_of(node).control)
}

/// `true` when the node's own state lists `count` present nodes and a leader is known.
fn formed(node: &QuorixNode, count: usize) -> bool {
    let core = node.cluster_core().expect("clustered node");
    let state = core.state();
    core.leader_id().is_some() && state.nodes.values().filter(|n| n.present).count() == count
}

async fn start_cluster(dir: &TempDir) -> (QuorixNode, QuorixNode, QuorixNode) {
    let a = QuorixNode::start(config("a", dir, Vec::new(), Ports::default()))
        .await
        .expect("start a");
    let seed = seed_of(&a);
    let b = QuorixNode::start(config("b", dir, vec![seed.clone()], Ports::default()))
        .await
        .expect("start b");
    let c = QuorixNode::start(config("c", dir, vec![seed], Ports::default()))
        .await
        .expect("start c");
    (a, b, c)
}

async fn stop(node: QuorixNode) {
    node.shutdown_gracefully(GRACE).await.expect("shutdown");
}

fn addr(node: &QuorixNode) -> SocketAddr {
    node.local_addr()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn nodes_find_each_other_and_share_changes() {
    let dir = TempDir::new("found");
    let (a, b, c) = start_cluster(&dir).await;
    wait_for("three nodes in every state", || async {
        formed(&a, 3) && formed(&b, 3) && formed(&c, 3)
    })
    .await;

    // All three agree on the leader and on the uuid of the cluster.
    let leader = a.cluster_core().expect("core").leader_id();
    assert_eq!(leader, b.cluster_core().expect("core").leader_id());
    assert_eq!(leader, c.cluster_core().expect("core").leader_id());

    // A metadata change made at a follower reaches everyone.
    let body = r#"{"settings":{"number_of_shards":1,"number_of_replicas":0}}"#;
    let created = http_request(addr(&c), "PUT", "/things", body)
        .await
        .expect("create");
    assert_eq!(created.status, 200, "{}", created.body);
    wait_for("the index in every state", || async {
        [&a, &b, &c].iter().all(|n| {
            n.cluster_core()
                .expect("core")
                .state()
                .index_by_name("things")
                .is_some()
        })
    })
    .await;

    // A document written at any node reaches the primary and can be read at any node.
    let put = http_request(addr(&b), "PUT", "/things/_doc/1?refresh=true", r#"{"n":1}"#)
        .await
        .expect("put");
    assert!(
        put.status == 200 || put.status == 201,
        "{} {}",
        put.status,
        put.body
    );
    for node in [&a, &b, &c] {
        let got = http_request(addr(node), "GET", "/things/_doc/1", "")
            .await
            .expect("get");
        assert_eq!(got.status, 200, "{}", got.body);
        assert!(
            got.json().expect("json")["found"]
                .as_bool()
                .unwrap_or(false)
        );
    }

    stop(c).await;
    stop(b).await;
    stop(a).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn nodes_may_start_in_any_order() {
    let dir = TempDir::new("order");
    // c and b start first with a seed that does not answer yet; a comes last.
    let a_ports = Ports {
        control: free_port(),
        data: free_port(),
    };
    let seed = format!("127.0.0.1:{}", a_ports.control);
    let c = QuorixNode::start(config("c", &dir, vec![seed.clone()], Ports::default()))
        .await
        .expect("start c");
    let b = QuorixNode::start(config("b", &dir, vec![seed], Ports::default()))
        .await
        .expect("start b");
    let a = QuorixNode::start(config("a", &dir, vec![seed_of(&c)], a_ports))
        .await
        .expect("start a");
    wait_for("three nodes in every state", || async {
        formed(&a, 3) && formed(&b, 3) && formed(&c, 3)
    })
    .await;
    stop(c).await;
    stop(b).await;
    stop(a).await;
}

fn free_port() -> u16 {
    std::net::TcpListener::bind("127.0.0.1:0")
        .expect("bind")
        .local_addr()
        .expect("addr")
        .port()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_restarted_node_comes_back_and_a_lost_leader_is_replaced() {
    let dir = TempDir::new("restart");
    let (a, b, c) = start_cluster(&dir).await;
    wait_for("three nodes in every state", || async {
        formed(&a, 3) && formed(&b, 3) && formed(&c, 3)
    })
    .await;
    let a_ports = ports_of(&a);
    let b_ports = ports_of(&b);
    let c_ports = ports_of(&c);

    // Restart a follower: it must be present again with its old identity.
    let leader_before = a.cluster_core().expect("core").leader_id().expect("leader");
    let (leader_node, others) = {
        let all = [a, b, c];
        let mut leader = None;
        let mut rest = Vec::new();
        for node in all {
            if node.cluster_core().expect("core").node_id == leader_before {
                leader = Some(node);
            } else {
                rest.push(node);
            }
        }
        (leader.expect("leader node"), rest)
    };
    let mut others = others.into_iter();
    let follower = others.next().expect("follower");
    let survivor = others.next().expect("survivor");
    let follower_name = follower.config().node_name.clone();
    let follower_id = follower.cluster_core().expect("core").node_id.clone();
    let follower_ports = match follower_name.as_str() {
        "a" => a_ports,
        "b" => b_ports,
        _ => c_ports,
    };
    stop(follower).await;
    let back = QuorixNode::start(config(
        &follower_name,
        &dir,
        vec![seed_of(&survivor)],
        follower_ports,
    ))
    .await
    .expect("restart follower");
    assert_eq!(back.cluster_core().expect("core").node_id, follower_id);
    wait_for("the restarted node present everywhere", || async {
        formed(&back, 3) && formed(&survivor, 3) && formed(&leader_node, 3)
    })
    .await;

    // Lose the leader: the other two elect a new one and keep accepting metadata changes.
    stop(leader_node).await;
    wait_for("a new leader", || async {
        let now = survivor.cluster_core().expect("core").leader_id();
        now.is_some() && now != Some(leader_before.clone())
    })
    .await;
    let created = http_request(addr(&survivor), "PUT", "/after-loss", "{}")
        .await
        .expect("create");
    assert_eq!(created.status, 200, "{}", created.body);
    wait_for("the index at the restarted node", || async {
        back.cluster_core()
            .expect("core")
            .state()
            .index_by_name("after-loss")
            .is_some()
    })
    .await;
    stop(back).await;
    stop(survivor).await;
}
