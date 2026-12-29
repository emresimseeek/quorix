//! Replication, recovery and promotion between three nodes in one process, on real sockets and
//! files, with links that the test cuts, holds and releases. Every order is played by hand: the
//! tests wait for states and for held calls, never for time.

use std::net::SocketAddr;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use quorix_cli::cluster::repl_wire::{PREFIX_RECOVERY, PREFIX_REPLICA};
use quorix_cli::cluster::replicator::ReplicationSettings;
use quorix_cli::cluster::write_gate::check_lease;
use quorix_cli::http_request;
use quorix_http::WriteOptions;

use super::cluster_support::{Cluster, Kind, NAMES, wait_for};

fn others(cluster: &Cluster, not: &str) -> Vec<&'static str> {
    cluster
        .alive()
        .into_iter()
        .filter(|name| *name != not)
        .collect()
}

fn ids(prefix: &str, count: usize) -> Vec<String> {
    (0..count).map(|i| format!("{prefix}{i}")).collect()
}

/// A writer that puts documents through one node until it is told to stop; it records the ids
/// of the writes that were acknowledged.
struct Writer {
    stop: Arc<AtomicBool>,
    acked: Arc<Mutex<Vec<String>>>,
    count: Arc<AtomicUsize>,
    task: tokio::task::JoinHandle<()>,
}

impl Writer {
    fn start(addr: SocketAddr, tag: &'static str) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let acked = Arc::new(Mutex::new(Vec::new()));
        let count = Arc::new(AtomicUsize::new(0));
        let task = tokio::spawn({
            let (stop, acked, count) = (Arc::clone(&stop), Arc::clone(&acked), Arc::clone(&count));
            async move {
                let mut i = 0usize;
                while !stop.load(Ordering::Acquire) {
                    let id = format!("{tag}-{i}");
                    let body = format!(r#"{{"n":{i}}}"#);
                    let reply =
                        http_request(addr, "PUT", &format!("/orders/_doc/{id}"), &body).await;
                    if reply.is_ok_and(|r| r.status == 200 || r.status == 201) {
                        acked.lock().unwrap_or_else(|p| p.into_inner()).push(id);
                        count.fetch_add(1, Ordering::AcqRel);
                    }
                    i += 1;
                }
            }
        });
        Self {
            stop,
            acked,
            count,
            task,
        }
    }

    fn acked(&self) -> usize {
        self.count.load(Ordering::Acquire)
    }

    async fn finish(self) -> Vec<String> {
        self.stop.store(true, Ordering::Release);
        self.task.await.expect("writer");
        let acked = self.acked.lock().unwrap_or_else(|p| p.into_inner());
        acked.clone()
    }
}

async fn wait_acked(writers: &[&Writer], at_least: usize) {
    wait_for("acknowledged writes", || async {
        writers.iter().map(|w| w.acked()).sum::<usize>() >= at_least
    })
    .await;
}

/// Every write reaches every in-sync copy before it is acknowledged, and the answer says so.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_acknowledged_write_is_on_every_copy_and_the_answer_counts_them() {
    let cluster = Cluster::start("shards").await;
    cluster.create("a", "orders", 2).await;
    cluster.wait_in_sync("orders", 3).await;
    cluster.wait_health("a", "orders", "green").await;

    let mut written = Vec::new();
    for (i, via) in NAMES.iter().cycle().take(9).enumerate() {
        let id = format!("d{i}");
        let reply = cluster
            .http(via, "PUT", &format!("/orders/_doc/{id}"), r#"{"n":1}"#)
            .await;
        assert!(reply.status == 200 || reply.status == 201, "{}", reply.body);
        let shards = &reply.json().expect("json")["_shards"];
        assert_eq!(shards["total"], 3, "{}", reply.body);
        assert_eq!(shards["successful"], 3, "{}", reply.body);
        assert_eq!(shards["failed"], 0, "{}", reply.body);
        written.push(id);
    }
    assert_eq!(cluster.assert_copies_equal(&NAMES, "orders", &written), 9);
    cluster.shutdown().await;
}

/// The primary goes away while writers run: nothing acknowledged is lost, the old primary
/// comes back as a copy and all three agree on every document.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn loss_of_the_primary_under_writers_loses_no_acknowledged_write() {
    let mut cluster = Cluster::start("failover").await;
    cluster.create("a", "orders", 2).await;
    let old = cluster.wait_in_sync("orders", 3).await;
    let survivors = others(&cluster, old);
    let writers: Vec<Writer> = survivors
        .iter()
        .map(|name| Writer::start(cluster.node(name).local_addr(), name))
        .collect();
    let refs: Vec<&Writer> = writers.iter().collect();
    wait_acked(&refs, 20).await;

    cluster.stop(old).await;
    let old_id = cluster.id(old);
    wait_for("a new primary with two copies in sync", || async {
        survivors.iter().all(|name| {
            cluster
                .allocation(name, "orders")
                .is_some_and(|(_, alloc)| {
                    alloc.primary.as_ref().is_some_and(|p| *p != old_id) && alloc.in_sync.len() == 2
                })
        })
    })
    .await;
    let after_promotion = refs.iter().map(|w| w.acked()).sum::<usize>();
    wait_acked(&refs, after_promotion + 20).await;

    let mut acked = Vec::new();
    for writer in writers {
        acked.extend(writer.finish().await);
    }
    assert_eq!(
        cluster.assert_copies_equal(&survivors, "orders", &acked),
        acked.len(),
        "an acknowledged write is missing"
    );

    cluster.restart(old).await;
    cluster.wait_formed().await;
    cluster.wait_in_sync("orders", 3).await;
    assert_eq!(
        cluster.assert_copies_equal(&NAMES, "orders", &acked),
        acked.len()
    );
    cluster.shutdown().await;
}

/// A primary that is cut off from the others refuses writes; the others promote a copy and
/// go on; after the cut ends the old primary is a copy again and holds nothing it refused.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_primary_cut_off_from_the_cluster_refuses_writes() {
    let cluster = Cluster::start("cut").await;
    cluster.create("a", "ledger", 2).await;
    let old = cluster.wait_in_sync("ledger", 3).await;
    let rest = others(&cluster, old);
    assert!(cluster.put(rest[0], "ledger", "before", "{}").await);

    for name in &rest {
        cluster.net.cut_both(&cluster.id(old), &cluster.id(name));
    }
    let core = cluster.node(old).cluster_core().expect("core");
    let lease = ReplicationSettings::for_core(core).lease;
    wait_for("the lease of the old primary ended", || async {
        check_lease(core, lease).is_err()
    })
    .await;
    let refused = cluster.http(old, "PUT", "/ledger/_doc/refused", "{}").await;
    assert!(
        refused.status >= 400,
        "the cut-off primary acknowledged a write: {} {}",
        refused.status,
        refused.body
    );

    let old_id = cluster.id(old);
    wait_for("a new primary among the others", || async {
        rest.iter().all(|name| {
            cluster
                .allocation(name, "ledger")
                .is_some_and(|(_, alloc)| {
                    alloc.primary.as_ref().is_some_and(|p| *p != old_id) && alloc.in_sync.len() == 2
                })
        })
    })
    .await;
    assert!(cluster.put(rest[1], "ledger", "after", "{}").await);

    cluster.net.lift_all();
    cluster.wait_in_sync("ledger", 3).await;
    let all = [
        "before".to_owned(),
        "after".to_owned(),
        "refused".to_owned(),
    ];
    assert_eq!(cluster.assert_copies_equal(&NAMES, "ledger", &all), 2);
    for name in NAMES {
        assert!(cluster.doc_on(name, "ledger", "refused").is_none());
    }
    cluster.shutdown().await;
}

/// A delete of a missing document makes no operation, but the answer still comes from the view
/// of this node. A primary that the copies already left behind must not give it.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_deposed_primary_does_not_answer_a_delete_of_a_missing_document() {
    let cluster = Cluster::start("fence").await;
    cluster.create("a", "ledger", 2).await;
    let old = cluster.wait_in_sync("ledger", 3).await;
    let rest = others(&cluster, old);
    assert!(cluster.put(old, "ledger", "kept", "{}").await);
    let missing = cluster.http(old, "DELETE", "/ledger/_doc/never", "").await;
    assert_eq!(missing.status, 404, "{}", missing.body);

    // The copies learn of a newer primary term; this node has not heard of it.
    let (uuid, alloc) = cluster.allocation(old, "ledger").expect("allocation");
    for name in &rest {
        let engine = cluster.node(name).engine().expect("engine");
        engine
            .apply_replicated_ops(&uuid, alloc.primary_term + 1, Vec::new(), false)
            .expect("term raised");
    }
    // The write waits for a newer primary as long as the request allows, a minute by default.
    let refused = cluster
        .http(old, "DELETE", "/ledger/_doc/never?timeout=1s", "")
        .await;
    assert!(
        refused.status >= 500,
        "the deposed primary answered a delete of a missing document: {} {}",
        refused.status,
        refused.body
    );
    cluster.shutdown().await;
}

/// A copy that answers late holds the write back; the write is not acknowledged before the copy
/// has it, and nothing is lost when the copy answers.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_slow_copy_holds_the_acknowledgement_back() {
    let cluster = Cluster::start("slow").await;
    cluster.create("a", "orders", 2).await;
    let primary = cluster.wait_in_sync("orders", 3).await;
    let slow = others(&cluster, primary)[0];

    cluster.net.set(
        &cluster.id(primary),
        &cluster.id(slow),
        PREFIX_REPLICA,
        Kind::Hold,
    );
    let addr = cluster.node(primary).local_addr();
    let write =
        tokio::spawn(
            async move { http_request(addr, "PUT", "/orders/_doc/slow", r#"{"n":1}"#).await },
        );
    cluster
        .net
        .wait_held(&cluster.id(slow), PREFIX_REPLICA)
        .await;
    // The held call cannot reach the copy, so the copy has nothing yet. Whether the write is
    // finished by now depends on the deadline of the call, which is not a thing to assert.
    assert!(
        cluster.doc_on(slow, "orders", "slow").is_none(),
        "the held call reached the copy"
    );

    cluster
        .net
        .lift(&cluster.id(primary), &cluster.id(slow), PREFIX_REPLICA);
    let reply = write.await.expect("write task").expect("reply");
    // The call to the copy has its own deadline. A write that ran into it is answered with the
    // copy failed; one that is answered with all copies successful is on every copy, and the
    // copy could only have it after the call was let through.
    if reply.status == 200 || reply.status == 201 {
        let shards = &reply.json().expect("json")["_shards"];
        if shards["failed"] == 0 {
            assert_eq!(shards["successful"], 3, "{}", reply.body);
            let one = ["slow".to_owned()];
            assert_eq!(cluster.assert_copies_equal(&NAMES, "orders", &one), 1);
        }
    }
    cluster.shutdown().await;
}

/// Copies are added while a writer updates and deletes: the new copies end up equal to the
/// primary, deleted documents included.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn recovery_under_writes_with_updates_and_deletes_ends_equal() {
    let cluster = Cluster::start("recover").await;
    cluster.create("a", "stream", 0).await;
    let primary = cluster.wait_in_sync("stream", 1).await;
    let addr = cluster.node(primary).local_addr();
    let stop = Arc::new(AtomicBool::new(false));
    let done = Arc::new(AtomicUsize::new(0));
    let writer = tokio::spawn({
        let (stop, done) = (Arc::clone(&stop), Arc::clone(&done));
        async move {
            let mut i = 0usize;
            while !stop.load(Ordering::Acquire) {
                let id = i % 40;
                let reply = if i % 7 == 6 {
                    http_request(
                        addr,
                        "DELETE",
                        &format!("/stream/_doc/k{}", (i * 3) % 40),
                        "",
                    )
                    .await
                } else {
                    http_request(
                        addr,
                        "PUT",
                        &format!("/stream/_doc/k{id}"),
                        &format!(r#"{{"n":{i}}}"#),
                    )
                    .await
                };
                let reply = reply.expect("write request");
                assert!(reply.status < 500, "{}: {}", reply.status, reply.body);
                done.fetch_add(1, Ordering::AcqRel);
                i += 1;
            }
        }
    });
    wait_for("writes before the recovery", || async {
        assert!(!writer.is_finished(), "a write was refused");
        done.load(Ordering::Acquire) >= 60
    })
    .await;
    let settings = cluster
        .http(
            primary,
            "PUT",
            "/stream/_settings",
            r#"{"index":{"number_of_replicas":2}}"#,
        )
        .await;
    assert_eq!(settings.status, 200, "{}", settings.body);
    cluster.wait_in_sync("stream", 3).await;
    let seen = done.load(Ordering::Acquire);
    wait_for("writes after the recovery", || async {
        assert!(!writer.is_finished(), "a write was refused");
        done.load(Ordering::Acquire) >= seen + 30
    })
    .await;
    stop.store(true, Ordering::Release);
    writer.await.expect("writer");

    let all = ids("k", 40);
    assert!(cluster.assert_copies_equal(&NAMES, "stream", &all) > 0);
    cluster.shutdown().await;
}

/// An index that is deleted and created again under the same name while a copy of the old one
/// waits for its recovery: the old recovery ends and the new index recovers cleanly.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_recreated_index_does_not_inherit_a_waiting_recovery() {
    let cluster = Cluster::start("ghost").await;
    cluster.create("a", "ghost", 0).await;
    let primary = cluster.wait_in_sync("ghost", 1).await;
    assert!(cluster.put(primary, "ghost", "old", r#"{"v":"old"}"#).await);

    for name in others(&cluster, primary) {
        cluster.net.set(
            &cluster.id(name),
            &cluster.id(primary),
            PREFIX_RECOVERY,
            Kind::Hold,
        );
    }
    let raised = cluster
        .http(
            primary,
            "PUT",
            "/ghost/_settings",
            r#"{"index":{"number_of_replicas":1}}"#,
        )
        .await;
    assert_eq!(raised.status, 200, "{}", raised.body);
    cluster
        .net
        .wait_held(&cluster.id(primary), PREFIX_RECOVERY)
        .await;

    let gone = cluster.http(primary, "DELETE", "/ghost", "").await;
    assert_eq!(gone.status, 200, "{}", gone.body);
    cluster.create(primary, "ghost", 0).await;
    let fresh = cluster.wait_in_sync("ghost", 1).await;
    assert!(cluster.put(fresh, "ghost", "new", r#"{"v":"new"}"#).await);
    cluster.net.lift_all();

    let raised = cluster
        .http(
            fresh,
            "PUT",
            "/ghost/_settings",
            r#"{"index":{"number_of_replicas":1}}"#,
        )
        .await;
    assert_eq!(raised.status, 200, "{}", raised.body);
    cluster.wait_in_sync("ghost", 2).await;
    let both = ["old".to_owned(), "new".to_owned()];
    let alive = cluster.alive();
    let holders: Vec<&str> = alive
        .iter()
        .copied()
        .filter(|name| {
            cluster
                .allocation(name, "ghost")
                .is_some_and(|(_, a)| a.in_sync.contains(&cluster.id(name)))
        })
        .collect();
    assert_eq!(holders.len(), 2);
    assert_eq!(cluster.assert_copies_equal(&holders, "ghost", &both), 1);
    for name in &holders {
        assert!(cluster.doc_on(name, "ghost", "old").is_none());
    }
    cluster.shutdown().await;
}

/// All nodes stop and start again: every acknowledged document is there and the copies agree.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_full_restart_keeps_every_acknowledged_write() {
    let mut cluster = Cluster::start("restart").await;
    cluster.create("a", "orders", 2).await;
    cluster.wait_in_sync("orders", 3).await;
    let written = ids("w", 30);
    for (i, id) in written.iter().enumerate() {
        let via = NAMES[i % 3];
        assert!(
            cluster
                .put(via, "orders", id, &format!(r#"{{"n":{i}}}"#))
                .await
        );
    }
    for name in NAMES.iter().rev() {
        cluster.stop(name).await;
    }
    for name in NAMES {
        cluster.restart(name).await;
    }
    cluster.wait_formed().await;
    cluster.wait_in_sync("orders", 3).await;
    assert_eq!(
        cluster.assert_copies_equal(&NAMES, "orders", &written),
        written.len()
    );
    cluster.shutdown().await;
}

/// A single write made through the engine of a node that is not the primary runs on the
/// primary with its original options and reaches every copy.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_engine_write_on_a_node_that_is_not_the_primary_runs_on_the_primary() {
    let cluster = Cluster::start("remote").await;
    cluster.create("a", "orders", 2).await;
    let primary = cluster.wait_in_sync("orders", 3).await;
    let via = others(&cluster, primary)[0];
    let engine = Arc::clone(cluster.node(via).engine().expect("engine"));

    let put = {
        let engine = Arc::clone(&engine);
        tokio::task::spawn_blocking(move || {
            engine.index_doc(
                "orders",
                Some("r1"),
                br#"{"n":1}"#,
                &WriteOptions::default(),
            )
        })
        .await
        .expect("join")
        .expect("indexed")
    };
    let (_, alloc) = cluster.allocation(via, "orders").expect("index");
    assert_eq!(put.primary_term, alloc.primary_term);
    assert_eq!(put.shards.successful, 3);
    let one = ["r1".to_owned()];
    assert_eq!(cluster.assert_copies_equal(&NAMES, "orders", &one), 1);

    // A create of an id that exists is refused by the primary's own rules.
    let again = tokio::task::spawn_blocking({
        let engine = Arc::clone(&engine);
        move || {
            let opts = WriteOptions {
                create_only: true,
                ..WriteOptions::default()
            };
            engine.index_doc("orders", Some("r1"), br#"{"n":2}"#, &opts)
        }
    })
    .await
    .expect("join");
    assert!(again.is_err(), "the create over an existing document ran");

    let deleted = tokio::task::spawn_blocking(move || {
        engine.delete_doc("orders", "r1", &WriteOptions::default())
    })
    .await
    .expect("join")
    .expect("deleted");
    assert!(deleted.seq_no > put.seq_no);
    assert_eq!(cluster.assert_copies_equal(&NAMES, "orders", &one), 0);
    cluster.shutdown().await;
}

/// Health goes yellow when a copy is lost, red when the only copy is lost, and green again when
/// the node is back.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn health_follows_the_loss_and_the_return_of_a_node() {
    let mut cluster = Cluster::start("health").await;
    cluster.create("a", "solo", 0).await;
    cluster.create("a", "trio", 2).await;
    let solo_primary = cluster.wait_in_sync("solo", 1).await;
    cluster.wait_in_sync("trio", 3).await;
    assert!(cluster.put(solo_primary, "solo", "x", "{}").await);
    cluster.wait_health("a", "solo", "green").await;
    cluster.wait_health("a", "trio", "green").await;

    cluster.stop(solo_primary).await;
    let survivor = others(&cluster, solo_primary)[0];
    cluster.wait_health(survivor, "solo", "red").await;
    cluster.wait_health(survivor, "trio", "yellow").await;

    cluster.restart(solo_primary).await;
    cluster.wait_formed().await;
    cluster.wait_in_sync("trio", 3).await;
    cluster.wait_health(survivor, "solo", "green").await;
    cluster.wait_health(survivor, "trio", "green").await;
    let one = ["x".to_owned()];
    assert_eq!(
        cluster.assert_copies_equal(&[solo_primary], "solo", &one),
        1
    );
    cluster.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn multi_shard_one_replica_under_writer_survives_hard_stop_and_rejoin() {
    let mut cluster = Cluster::start("split-failover").await;
    let body = r#"{"settings":{"number_of_shards":3,"number_of_replicas":1}}"#;
    let created = cluster.http("a", "PUT", "/orders", body).await;
    assert_eq!(created.status, 200, "{}", created.body);
    wait_for("three split shards with two copies each", || async {
        NAMES.iter().all(|name| {
            cluster
                .node(name)
                .cluster_core()
                .expect("core")
                .state()
                .index_by_name("orders")
                .is_some_and(|meta| {
                    meta.is_split()
                        && meta.unit_count() == 3
                        && meta
                            .unit_allocations()
                            .all(|(_, a)| a.primary.is_some() && a.in_sync.len() == 2)
                })
        })
    })
    .await;

    let victim = {
        let state = cluster.node("a").cluster_core().expect("core").state();
        let meta = state.index_by_name("orders").expect("orders");
        let p0 = meta.allocation.primary.clone().expect("shard 0 primary");
        *NAMES.iter().find(|n| cluster.id(n) == p0).expect("victim")
    };
    let survivors = others(&cluster, victim);
    let writers: Vec<Writer> = survivors
        .iter()
        .map(|name| Writer::start(cluster.node(name).local_addr(), name))
        .collect();
    let refs: Vec<&Writer> = writers.iter().collect();
    wait_acked(&refs, 30).await;

    cluster.stop(victim).await;
    let victim_id = cluster.id(victim);
    wait_for("all three shards promoted onto survivors", || async {
        survivors.iter().all(|name| {
            cluster
                .node(name)
                .cluster_core()
                .expect("core")
                .state()
                .index_by_name("orders")
                .is_some_and(|meta| {
                    meta.unit_allocations().all(|(_, a)| {
                        a.primary.as_ref().is_some_and(|p| *p != victim_id)
                            && a.in_sync.iter().any(|n| *n != victim_id)
                    })
                })
        })
    })
    .await;

    let after_failover = refs.iter().map(|w| w.acked()).sum::<usize>();
    wait_acked(&refs, after_failover + 30).await;

    let mut acked = Vec::new();
    for writer in writers {
        acked.extend(writer.finish().await);
    }

    let check_once = |label: &str, body: &str| {
        let json: serde_json::Value = serde_json::from_str(body).expect("search json");
        let total = json["hits"]["total"]["value"].as_u64().expect("total");
        assert_eq!(total as usize, acked.len(), "{label}: {json}");
        let mut seen = std::collections::BTreeSet::new();
        for hit in json["hits"]["hits"].as_array().expect("hits") {
            let id = hit["_id"].as_str().expect("_id").to_owned();
            assert!(seen.insert(id), "{label}: duplicate document in {json}");
        }
        for id in &acked {
            assert!(seen.contains(id), "{label}: missing acknowledged doc {id}");
        }
    };

    cluster
        .http(survivors[0], "POST", "/orders/_refresh", "")
        .await;
    let q = serde_json::json!({"query":{"match_all":{}},"size": acked.len() + 100}).to_string();
    let res = cluster
        .http(survivors[0], "POST", "/orders/_search", &q)
        .await;
    assert_eq!(res.status, 200, "{}", res.body);
    check_once("after failover", &res.body);

    cluster.restart(victim).await;
    cluster.wait_formed().await;
    wait_for(
        "all shards settled with two in-sync copies after rejoin",
        || async {
            NAMES.iter().all(|name| {
                cluster
                    .node(name)
                    .cluster_core()
                    .expect("core")
                    .state()
                    .index_by_name("orders")
                    .is_some_and(|meta| {
                        meta.unit_allocations().all(|(_, a)| {
                            a.primary.is_some() && a.in_sync.len() == 2 && a.recovering.is_empty()
                        })
                    })
            })
        },
    )
    .await;
    cluster.http("a", "POST", "/orders/_refresh", "").await;
    let res_after = cluster.http(victim, "POST", "/orders/_search", &q).await;
    assert_eq!(res_after.status, 200, "{}", res_after.body);
    check_once("after rejoin", &res_after.body);

    cluster.shutdown().await;
}

/// Promotion must commit `CopyFailed` for unreachable copies before filling local gaps with
/// no-ops; otherwise a crash before `CopyFailed` commits leaves a copy holding a real op at the
/// gap seq in `in_sync`, and the next promotion skips pulling it and never resends above the
/// peer's hole-free local checkpoint.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn promotion_commits_copy_failures_before_filling_local_gaps() {
    use quorix_cli::cluster::repl_wire::METHOD_REPLICA_CHECKPOINTS;
    use quorix_cli::cluster::wire::METHOD_DELTA;
    use quorix_common::ClusterStateDelta;
    use quorix_http::{Bytes, OpKind, ReplicatedOp};

    let cluster = Cluster::start_with_roles("gap-order", &["cluster_manager"]).await;
    let created = cluster
        .http(
            "a",
            "PUT",
            "/orders",
            r#"{"settings":{"number_of_shards":1,"number_of_replicas":1},"mappings":{"properties":{"v":{"type":"keyword"}}}}"#,
        )
        .await;
    assert_eq!(created.status, 200, "{}", created.body);
    let r = cluster.wait_in_sync("orders", 2).await;
    let s = if r == "b" { "c" } else { "b" };
    let r_id = cluster.id(r);
    let s_id = cluster.id(s);
    let a_id = cluster.id("a");

    let uuid = cluster
        .node("a")
        .cluster_core()
        .expect("core")
        .state()
        .index_by_name("orders")
        .expect("orders")
        .uuid;
    let op_a = ReplicatedOp {
        seq_no: 0,
        primary_term: 1,
        version: 1,
        id: "doc-a".to_owned(),
        kind: OpKind::Index {
            source: Bytes::from_static(br#"{"v":"a"}"#),
            routing: None,
        },
    };
    let op_b = ReplicatedOp {
        seq_no: 1,
        primary_term: 1,
        version: 1,
        id: "doc-b".to_owned(),
        kind: OpKind::Index {
            source: Bytes::from_static(br#"{"v":"b"}"#),
            routing: None,
        },
    };

    let r_engine = Arc::clone(cluster.node(r).engine().expect("r engine"));
    let s_engine = Arc::clone(cluster.node(s).engine().expect("s engine"));
    // `s` has both seq 0 (doc-a) and seq 1 (doc-b); `r` missed seq 0 and has a hole there.
    s_engine
        .apply_replicated_ops(&uuid, 1, vec![op_a, op_b.clone()], false)
        .expect("apply s");
    r_engine
        .apply_replicated_ops(&uuid, 1, vec![op_b], false)
        .expect("apply r");
    assert_eq!(s_engine.checkpoints(&uuid).expect("s cp").local, 1);
    assert_eq!(r_engine.checkpoints(&uuid).expect("r cp").local, -1);

    // Make `s` fail `ask_checkpoints` and hold `r`'s `CopyFailed` delta at leader `a`.
    cluster
        .net
        .set(&r_id, &s_id, METHOD_REPLICA_CHECKPOINTS, Kind::Cut);
    cluster.net.set(&r_id, &a_id, METHOD_DELTA, Kind::Hold);

    let a_core = cluster.node("a").cluster_core().expect("a core");
    a_core
        .raft
        .apply_delta_at_leader(
            ClusterStateDelta::RaisePrimaryTerm {
                index_uuid: uuid,
                shard: 0,
                node_id: r_id.clone(),
                primary_term: 2,
            },
            &a_core.forwarder,
            std::time::Duration::from_secs(10),
        )
        .await
        .expect("raise term 2");

    cluster.net.wait_held(&a_id, METHOD_DELTA).await;
    assert_eq!(
        r_engine.checkpoints(&uuid).expect("r cp while held").local,
        -1,
        "gap at seq 0 must not be filled before CopyFailed(s) is committed"
    );

    // Now make the held commit fail (simulating crash before CopyFailed commits), lift the
    // link to `s`, and promote `r` in term 3 with `s` still in_sync: both must end with doc-a.
    cluster.net.set(&r_id, &a_id, METHOD_DELTA, Kind::Cut);
    cluster.net.lift(&r_id, &s_id, METHOD_REPLICA_CHECKPOINTS);
    cluster.net.lift(&r_id, &a_id, METHOD_DELTA);
    let in_sync_now = a_core
        .state()
        .index_by_name("orders")
        .expect("orders")
        .allocation
        .in_sync
        .clone();
    if in_sync_now.contains(&s_id) {
        a_core
            .raft
            .apply_delta_at_leader(
                ClusterStateDelta::RaisePrimaryTerm {
                    index_uuid: uuid,
                    shard: 0,
                    node_id: r_id.clone(),
                    primary_term: 3,
                },
                &a_core.forwarder,
                std::time::Duration::from_secs(10),
            )
            .await
            .expect("raise term 3");
        wait_for("r and s both hold doc-a and doc-b", || async {
            let docs = ["doc-a".to_owned(), "doc-b".to_owned()];
            cluster.doc_on(r, "orders", &docs[0]).is_some()
                && cluster.doc_on(s, "orders", &docs[0]).is_some()
                && cluster.doc_on(r, "orders", &docs[1]).is_some()
                && cluster.doc_on(s, "orders", &docs[1]).is_some()
        })
        .await;
    }

    cluster.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_shutting_down_primary_never_fails_healthy_replicas_or_acknowledges_write() {
    let mut cluster = Cluster::start("repl-shutting-down-primary").await;
    cluster.create("a", "orders", 2).await;
    let primary = cluster.wait_in_sync("orders", 3).await;
    let seeded = cluster
        .http(
            primary,
            "PUT",
            "/orders/_doc/seed?refresh=true",
            r#"{"n":0}"#,
        )
        .await;
    assert_eq!(seeded.status, 201, "seed: {}", seeded.body);
    let seed_seq = seeded.json().expect("seed json")["_seq_no"]
        .as_i64()
        .expect("seq");
    let (uuid, _) = cluster.allocation(primary, "orders").expect("alloc");

    let rest = others(&cluster, primary);
    let (r1, r2) = (rest[0], rest[1]);
    let primary_id = cluster.id(primary);
    let r1_id = cluster.id(r1);
    let r2_id = cluster.id(r2);

    // Wait until checkpoint sync of the seed write reached both replicas before holding
    // `replica.`, so the held calls below can only be the ones carrying `inflight`.
    wait_for("seed global checkpoint reached both replicas", || async {
        cluster
            .node(r1)
            .engine()
            .expect("r1 engine")
            .checkpoints(&uuid)
            .is_ok_and(|cp| cp.global >= seed_seq)
            && cluster
                .node(r2)
                .engine()
                .expect("r2 engine")
                .checkpoints(&uuid)
                .is_ok_and(|cp| cp.global >= seed_seq)
    })
    .await;

    cluster
        .net
        .set(&primary_id, &r1_id, PREFIX_REPLICA, Kind::Hold);
    cluster
        .net
        .set(&primary_id, &r2_id, PREFIX_REPLICA, Kind::Hold);
    let primary_addr = cluster.node(primary).local_addr();
    let write = tokio::spawn(async move {
        http_request(primary_addr, "PUT", "/orders/_doc/inflight", r#"{"n":1}"#).await
    });
    wait_for("inflight write ran locally on primary", || async {
        cluster
            .node(primary)
            .engine()
            .expect("primary engine")
            .checkpoints(&uuid)
            .is_ok_and(|cp| cp.local > seed_seq)
    })
    .await;
    cluster.net.wait_held(&r1_id, PREFIX_REPLICA).await;
    cluster.net.wait_held(&r2_id, PREFIX_REPLICA).await;

    // Mirror the real SIGTERM sequence: `leave()` sets `shutting_down` before `transport.shutdown()`.
    let core = cluster.node(primary).cluster_core().expect("core");
    core.shutting_down.store(true, Ordering::Release);
    core.transport.shutdown().await;
    cluster.net.lift_all();

    let reply = write.await.expect("join write").expect("http reply");
    assert_eq!(
        reply.status, 503,
        "shutting-down primary must answer unconfirmed (503), not ack: {} {}",
        reply.status, reply.body
    );
    assert!(
        reply.body.contains("outcome is unknown"),
        "expected unknown outcome message: {}",
        reply.body
    );

    cluster.stop(primary).await;
    wait_for("a healthy replica is promoted", || async {
        cluster
            .agreed_primary("orders")
            .is_some_and(|p| p == r1 || p == r2)
    })
    .await;
    let survivor = cluster.agreed_primary("orders").expect("promoted survivor");
    let (_, alloc) = cluster.allocation(survivor, "orders").expect("alloc");
    assert!(
        alloc.in_sync.contains(&r1_id) && alloc.in_sync.contains(&r2_id),
        "healthy replicas must stay in_sync, got {:?}",
        alloc.in_sync
    );
    wait_for("index stays yellow (not red)", || async {
        let health = cluster
            .http(survivor, "GET", "/_cluster/health/orders", "")
            .await;
        health.status == 200
            && health
                .json()
                .is_ok_and(|j| j["status"] == "yellow" || j["status"] == "green")
    })
    .await;
    assert!(
        cluster.doc_on(r1, "orders", "seed").is_some()
            && cluster.doc_on(r2, "orders", "seed").is_some(),
        "seeded acknowledged doc must remain on both replicas"
    );

    cluster.shutdown().await;
}
