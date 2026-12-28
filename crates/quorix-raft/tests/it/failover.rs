//! Failover of the real `OpenRaftMetadataStore` on an in-process network with cut links.
//!
//! The clock is paused. A follower refuses to vote while the lease of the leader it follows
//! lasts, so after a leader is cut off the test moves the clock past the lease and starts the
//! election itself.

use std::collections::BTreeSet;
use std::sync::Arc;
use std::time::Duration;

use openraft::ServerState;
use openraft::type_config::async_runtime::WatchReceiver;
use quorix_common::{MetadataStore, QuorixError};

use crate::support::{
    ClusterNode, HANG_LIMIT, LEASE, Router, Seeded, Store, assert_all_states_equal,
    boot_three_node_cluster, boot_three_node_cluster_with, create_index_delta, elect,
    last_log_index, open_fresh_node, open_node, raft_node, test_raft_config, uuid_from_u64,
    wait_applied, wait_caught_up,
};

/// Moves the clock past the lease of a leader that was just cut off.
async fn let_lease_run_out() {
    tokio::time::advance(LEASE + Duration::from_millis(1)).await;
}

fn has_index(store: &Store, i: u64) -> bool {
    store
        .current_state()
        .index_by_name(&format!("index-{i:04}"))
        .is_some()
}

async fn wait_follows(store: &Store, leader_id: u64) {
    store
        .raft()
        .wait(Some(HANG_LIMIT))
        .metrics(
            move |m| m.state != ServerState::Leader && m.current_leader == Some(leader_id),
            "follows the new leader",
        )
        .await
        .unwrap_or_else(|err| {
            panic!(
                "node {} does not follow {leader_id}: {err}",
                store.node_id()
            )
        });
}

async fn stop(router: &Router, node: &ClusterNode) {
    node.0.raft().shutdown().await.expect("shutdown");
    router.unregister(node.0.node_id()).await;
}

#[tokio::test(start_paused = true)]
async fn isolated_leader_is_replaced_and_steps_back_after_recover() {
    let (router, mut nodes, _) = boot_three_node_cluster(uuid_from_u64(0xFA01), "failover").await;
    let old = Arc::clone(&nodes[0].0);
    let new = Arc::clone(&nodes[1].0);
    old.apply_delta(create_index_delta(0)).await.expect("write");
    wait_caught_up(&nodes, &old).await;

    router.isolate(old.node_id());
    let_lease_run_out().await;

    // Without a quorum acknowledgement the old leader refuses writes.
    let refused = old
        .apply_delta(create_index_delta(90))
        .await
        .expect_err("a leader cut off from its quorum must refuse");
    assert!(
        matches!(refused, QuorixError::NotLeader { .. }),
        "{refused}"
    );

    elect(&new).await;
    for i in 1..=2 {
        new.apply_delta(create_index_delta(i))
            .await
            .expect("write on the new leader");
    }
    wait_applied(nodes.iter().skip(1).map(|n| &n.0), last_log_index(&new)).await;
    assert!(old.current_state().state_version < new.current_state().state_version);

    router.recover();
    wait_follows(&old, new.node_id()).await;
    wait_caught_up(&nodes, &new).await;
    assert_all_states_equal(&nodes);
    assert!(!has_index(&old, 90));
    let refused = old
        .apply_delta(create_index_delta(91))
        .await
        .expect_err("the old leader is a follower now");
    assert!(
        matches!(refused, QuorixError::NotLeader { leader_raft_id: Some(id), .. } if id == new.node_id()),
        "{refused}"
    );
    for node in nodes.drain(..) {
        node.0.raft().shutdown().await.expect("shutdown");
    }
}

#[tokio::test(start_paused = true)]
async fn a_cut_link_holds_back_only_that_follower_until_recover() {
    let (router, nodes, _) = boot_three_node_cluster(uuid_from_u64(0xFA05), "cut-pair").await;
    let leader = Arc::clone(&nodes[0].0);
    leader
        .apply_delta(create_index_delta(0))
        .await
        .expect("write");
    wait_caught_up(&nodes, &leader).await;

    router.cut(2, 1);
    leader
        .apply_delta(create_index_delta(1))
        .await
        .expect("the leader still has node 3");
    wait_applied([&nodes[2].0], last_log_index(&leader)).await;
    assert!(has_index(&nodes[2].0, 1));
    assert!(
        !has_index(&nodes[1].0, 1),
        "node 2 got a message over a cut link"
    );

    router.recover();
    wait_caught_up(&nodes, &leader).await;
    assert_all_states_equal(&nodes);
    for node in nodes {
        node.0.raft().shutdown().await.expect("shutdown");
    }
}

#[tokio::test(start_paused = true)]
async fn minority_cannot_commit_and_loses_its_uncommitted_entries() {
    let (router, nodes, _) = boot_three_node_cluster(uuid_from_u64(0xFA02), "minority").await;
    let old = Arc::clone(&nodes[0].0);
    let new = Arc::clone(&nodes[1].0);
    old.apply_delta(create_index_delta(0)).await.expect("write");
    wait_caught_up(&nodes, &old).await;

    router.isolate(old.node_id());
    // The write is appended while the lease lasts, but nobody acknowledges it.
    let lost_index = last_log_index(&old) + 1;
    let lost = {
        let old = Arc::clone(&old);
        tokio::spawn(async move { old.apply_delta(create_index_delta(500)).await })
    };
    old.raft()
        .wait(Some(HANG_LIMIT))
        .log_index_at_least(Some(lost_index), "entry appended on the minority")
        .await
        .expect("appended");
    let_lease_run_out().await;
    let outcome = lost.await.expect("join");
    assert!(
        matches!(outcome, Err(QuorixError::Timeout { .. })),
        "a write without quorum has no answer: {outcome:?}"
    );
    let metrics = old.raft().metrics().borrow_watched().clone();
    assert_eq!(metrics.last_log_index, Some(lost_index));
    assert!(
        metrics
            .cluster_committed
            .is_none_or(|c| c.index < lost_index)
    );
    assert!(!has_index(&old, 500));

    // The majority carries on and replaces the entry.
    elect(&new).await;
    new.apply_delta(create_index_delta(1))
        .await
        .expect("write on the majority");
    wait_applied(nodes.iter().skip(1).map(|n| &n.0), last_log_index(&new)).await;

    router.recover();
    wait_follows(&old, new.node_id()).await;
    wait_caught_up(&nodes, &new).await;
    assert_all_states_equal(&nodes);
    for (store, _, _) in &nodes {
        assert!(
            !has_index(store, 500),
            "node {} kept the lost entry",
            store.node_id()
        );
        assert!(has_index(store, 1));
    }
    assert_eq!(last_log_index(&old), last_log_index(&new));
    for node in nodes {
        node.0.raft().shutdown().await.expect("shutdown");
    }
}

#[tokio::test(start_paused = true)]
async fn two_nodes_stop_and_return_from_disk_and_catch_up() {
    let uuid = uuid_from_u64(0xFA03);
    let config = test_raft_config("restart");
    let (router, mut nodes, _) =
        boot_three_node_cluster_with(uuid, "restart", Arc::clone(&config)).await;
    let leader = Arc::clone(&nodes[0].0);
    leader
        .apply_delta(create_index_delta(0))
        .await
        .expect("write");
    wait_caught_up(&nodes, &leader).await;

    // Node 2 stops while the others go on.
    stop(&router, &nodes[1]).await;
    for i in 1..=2 {
        leader
            .apply_delta(create_index_delta(i))
            .await
            .expect("write with node 3");
    }
    wait_applied([&nodes[2].0], last_log_index(&leader)).await;

    // Node 3 loses power: what was not synced is gone.
    stop(&router, &nodes[2]).await;
    let _ = nodes[2].1.simulate_power_loss(7);

    // Node 2 returns from its disk and becomes the second member of the quorum.
    let (_, storage, dir) = nodes[1].clone();
    nodes[1] = open_node(
        &router,
        storage,
        dir,
        2,
        uuid,
        "restart",
        Arc::clone(&config),
    )
    .await;
    leader
        .apply_delta(create_index_delta(3))
        .await
        .expect("write with node 2");
    wait_applied([&nodes[1].0], last_log_index(&leader)).await;
    assert!(has_index(&nodes[1].0, 2), "node 2 caught up what it missed");

    // Node 3 returns from the disk it had after the power loss.
    let (_, storage, dir) = nodes[2].clone();
    nodes[2] = open_node(&router, storage, dir, 3, uuid, "restart", config).await;
    leader
        .apply_delta(create_index_delta(4))
        .await
        .expect("write with all");
    wait_caught_up(&nodes, &leader).await;
    assert_all_states_equal(&nodes);
    for i in 0..=4 {
        assert!(has_index(&nodes[2].0, i), "node 3 lacks index {i}");
    }
    for node in nodes.drain(..) {
        node.0.raft().shutdown().await.expect("shutdown");
    }
}

const SEEDS: [u64; 6] = [1, 7, 42, 1337, 0x00C0_FFEE, 0xDEAD_BEEF];
const ROUNDS: u64 = 5;

/// Each round cuts one node off (the seed picks which), elects another when the leader was
/// cut off (the seed picks which), writes, heals and compares. A write that was
/// acknowledged must be on every node at the end of every round.
/// Returns how many times the leader was cut off, and how many times a follower.
async fn run_seed(seed: u64) -> (u32, u32) {
    let mut cut_leaders = 0;
    let mut cut_followers = 0;
    let mut refused_writes: Vec<u64> = Vec::new();
    let mut rng = Seeded::new(seed);
    let (router, nodes, _) =
        boot_three_node_cluster(uuid_from_u64(0xFA10 + seed), &format!("seed-{seed}")).await;
    let mut leader = 0usize;
    let mut acknowledged: Vec<u64> = Vec::new();
    let mut next_write = 0u64;

    for round in 0..ROUNDS {
        let victim = rng.below(3);
        router.isolate(nodes[victim].0.node_id());
        if victim == leader {
            cut_leaders += 1;
            let_lease_run_out().await;
            let others: Vec<usize> = (0..3).filter(|i| *i != victim).collect();
            let elected = others[rng.below(2)];
            let refused = nodes[victim]
                .0
                .apply_delta(create_index_delta(10_000 + round))
                .await;
            assert!(
                matches!(refused, Err(QuorixError::NotLeader { .. })),
                "seed {seed}: the cut off leader must refuse a write: {refused:?}"
            );
            refused_writes.push(10_000 + round);
            elect(&nodes[elected].0).await;
            leader = elected;
        } else {
            cut_followers += 1;
        }
        for _ in 0..2 {
            nodes[leader]
                .0
                .apply_delta(create_index_delta(next_write))
                .await
                .unwrap_or_else(|err| panic!("seed {seed} round {round}: write failed: {err}"));
            acknowledged.push(next_write);
            next_write += 1;
        }

        router.recover();
        let leader_id = nodes[leader].0.node_id();
        for (idx, (store, _, _)) in nodes.iter().enumerate() {
            if idx != leader {
                wait_follows(store, leader_id).await;
            }
        }
        wait_caught_up(&nodes, &nodes[leader].0).await;
        assert_all_states_equal(&nodes);
        let leaders: BTreeSet<u64> = nodes
            .iter()
            .filter(|(s, _, _)| s.raft().metrics().borrow_watched().state == ServerState::Leader)
            .map(|(s, _, _)| s.node_id())
            .collect();
        assert_eq!(
            leaders,
            BTreeSet::from([leader_id]),
            "seed {seed} round {round}"
        );
        for (store, _, _) in &nodes {
            for i in &acknowledged {
                assert!(
                    has_index(store, *i),
                    "seed {seed} round {round}: node {} lost acknowledged write {i}",
                    store.node_id()
                );
            }
            for i in &refused_writes {
                assert!(
                    !has_index(store, *i),
                    "seed {seed} round {round}: node {} has the refused write {i}",
                    store.node_id()
                );
            }
        }
    }
    for node in nodes {
        node.0.raft().shutdown().await.expect("shutdown");
    }
    (cut_leaders, cut_followers)
}

#[tokio::test(start_paused = true)]
async fn acknowledged_writes_survive_cut_links_and_elections_for_fixed_seeds() {
    let (mut cut_leaders, mut cut_followers) = (0, 0);
    for seed in SEEDS {
        let (leaders, followers) = run_seed(seed).await;
        cut_leaders += leaders;
        cut_followers += followers;
    }
    // The seeds must reach both cases, or the test proves less than it says.
    assert!(cut_leaders > 0, "no seed cut off a leader");
    assert!(cut_followers > 0, "no seed cut off a follower");
}

#[tokio::test(start_paused = true)]
async fn join_goes_through_while_a_follower_is_cut_off() {
    let uuid = uuid_from_u64(0xFA04);
    let config = test_raft_config("join-cut");
    let (router, mut nodes, _) =
        boot_three_node_cluster_with(uuid, "join-cut", Arc::clone(&config)).await;
    let leader = Arc::clone(&nodes[0].0);
    leader
        .apply_delta(create_index_delta(0))
        .await
        .expect("write");
    wait_caught_up(&nodes, &leader).await;

    router.isolate(3);
    nodes.push(open_fresh_node(&router, 4, uuid, "join-cut", config).await);
    leader
        .handle_join_request(raft_node(4), true, HANG_LIMIT)
        .await
        .expect("join with one follower cut off");
    leader
        .apply_delta(create_index_delta(1))
        .await
        .expect("write in the new membership");
    let reachable = [&nodes[0].0, &nodes[1].0, &nodes[3].0];
    wait_applied(reachable, last_log_index(&leader)).await;
    assert!(nodes[2].0.current_state().state_version < leader.current_state().state_version);

    router.recover();
    wait_caught_up(&nodes, &leader).await;
    assert_all_states_equal(&nodes);
    for (store, _, _) in &nodes {
        let voters: BTreeSet<u64> = store
            .raft()
            .metrics()
            .borrow_watched()
            .membership_config
            .membership()
            .voter_ids()
            .collect();
        assert_eq!(
            voters,
            BTreeSet::from([1, 2, 3, 4]),
            "node {}",
            store.node_id()
        );
    }
    for node in nodes {
        node.0.raft().shutdown().await.expect("shutdown");
    }
}

#[tokio::test(start_paused = true)]
async fn stale_leader_stamp_is_rejected_after_re_election_without_append() {
    use quorix_common::{ClusterStateDelta, LeaderStamp};

    let (router, nodes, _) = boot_three_node_cluster(uuid_from_u64(0xFA05), "aba-fence").await;
    let node_a = Arc::clone(&nodes[0].0);
    let node_b = Arc::clone(&nodes[1].0);
    wait_caught_up(&nodes, &node_a).await;

    let stamp_t1 = {
        let m = node_a.raft().metrics().borrow_watched().clone();
        assert!(m.vote.is_committed(), "committed vote");
        let leader = m.vote.leader_id();
        assert_eq!(leader.node_id, node_a.node_id());
        LeaderStamp {
            term: leader.term,
            node_id: node_a.node_id(),
        }
    };

    // Node B takes over and commits a change in a higher term.
    router.isolate(node_a.node_id());
    let_lease_run_out().await;
    elect(&node_b).await;
    node_b
        .apply_delta(ClusterStateDelta::PutCustom {
            kind: "plugin_state".to_owned(),
            id: "ism".to_owned(),
            value: "from-b".to_owned(),
        })
        .await
        .expect("b commit");
    wait_applied(nodes.iter().skip(1).map(|n| &n.0), last_log_index(&node_b)).await;

    // Node A reconnects, catches up, and regains leadership in an even higher term (A -> B -> A).
    router.recover();
    wait_follows(&node_a, node_b.node_id()).await;
    wait_caught_up(&nodes, &node_b).await;
    router.isolate(node_b.node_id());
    let_lease_run_out().await;
    elect(&node_a).await;
    router.recover();
    wait_caught_up(&nodes, &node_a).await;

    let term_t3 = {
        let m = node_a.raft().metrics().borrow_watched().clone();
        assert!(m.vote.is_committed(), "t3 vote committed");
        m.vote.leader_id().term
    };
    assert!(term_t3 > stamp_t1.term);
    let log_before = last_log_index(&node_a);

    let err = node_a
        .apply_delta_for_leader(
            ClusterStateDelta::PutCustom {
                kind: "plugin_state".to_owned(),
                id: "ism".to_owned(),
                value: "stale-from-a".to_owned(),
            },
            Some(stamp_t1),
        )
        .await
        .expect_err("stale term stamp must be rejected before append");
    assert!(matches!(err, QuorixError::NotLeader { .. }), "{err:?}");
    assert_eq!(
        last_log_index(&node_a),
        log_before,
        "rejected write must append nothing to the Raft log"
    );
    assert_eq!(
        node_a.current_state().custom_value("plugin_state", "ism"),
        Some("from-b")
    );
    assert_all_states_equal(&nodes);

    for node in nodes {
        node.0.raft().shutdown().await.expect("shutdown");
    }
}
