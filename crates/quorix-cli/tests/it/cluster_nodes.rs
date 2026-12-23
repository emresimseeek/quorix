//! Three nodes of one cluster in one process, on real sockets and real files.

use quorix_cli::{QuorixNode, http_request};

use super::cluster_support::{
    Ports, TempDir, addr, config, formed, ports_of, reserved_port, seed_of, start_cluster, stop,
    wait_for,
};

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
        control: reserved_port(),
        data: reserved_port(),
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
