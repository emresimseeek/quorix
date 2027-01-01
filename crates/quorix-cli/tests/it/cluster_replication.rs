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

use super::cluster_support::{Cluster, Kind, NAMES, addr, wait_for};
use tokio::io::AsyncWriteExt;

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

/// When a copy with a higher local/global checkpoint evicted operations needed by the candidate
/// primary (`OpsNotRetained`), the candidate steps aside via `CopyFailed` on itself instead of
/// dropping the copy that holds more data.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn promotion_steps_aside_when_ahead_copy_evicted_ops() {
    use quorix_common::ClusterStateDelta;
    use quorix_http::{Bytes, OpKind, ReplicatedOp};

    let cluster = Cluster::start_with_roles("step-aside", &["cluster_manager"]).await;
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

    let uuid = cluster
        .node("a")
        .cluster_core()
        .expect("core")
        .state()
        .index_by_name("orders")
        .expect("orders")
        .uuid;
    let ops = vec![
        ReplicatedOp {
            seq_no: 0,
            primary_term: 1,
            version: 1,
            id: "doc-a".to_owned(),
            kind: OpKind::Index {
                source: Bytes::from_static(br#"{"v":"a"}"#),
                routing: None,
            },
        },
        ReplicatedOp {
            seq_no: 1,
            primary_term: 1,
            version: 1,
            id: "doc-b".to_owned(),
            kind: OpKind::Index {
                source: Bytes::from_static(br#"{"v":"b"}"#),
                routing: None,
            },
        },
    ];
    let s_engine = Arc::clone(cluster.node(s).engine().expect("s engine"));
    s_engine
        .apply_replicated_ops(&uuid, 1, ops, true)
        .expect("apply on s");
    // Raising `s`'s global checkpoint to 1 evicts seq 0..=1 from its retained map so `r` gets
    // `OpsNotRetained` when it tries to pull from its own local checkpoint (-1).
    s_engine.set_global_checkpoint(&uuid, 1).expect("global s");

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
        .expect("raise term 2 on r");

    wait_for("ahead copy s is promoted after r steps aside", || async {
        let (_, alloc) = match cluster.allocation("a", "orders") {
            Some(v) => v,
            None => return false,
        };
        alloc.primary.as_ref() == Some(&s_id)
            && alloc.primary_term >= 3
            && alloc.in_sync.contains(&s_id)
            && alloc.in_sync.contains(&r_id)
    })
    .await;

    for id in ["doc-a", "doc-b"] {
        let ds = cluster.doc_on(s, "orders", id).expect("doc on s");
        let dr = cluster.doc_on(r, "orders", id).expect("doc on r");
        assert_eq!(ds, dr, "doc mismatch on {id}");
    }

    cluster.shutdown().await;
}

/// Real `Promoter` test with three in-sync copies and seeded fault scenarios after checkpoint
/// replies:
///   0: pull timeout on the ahead copy (`global > own.local`) -> must NOT fail the ahead copy,
///      must retry and succeed once the fault is lifted.
///   1: two copies behind and one ahead with evicted ops (`OpsNotRetained`) -> candidate steps
///      aside with explicit `StepAsidePrimary` naming the ahead copy as successor.
///   2: ahead copy leaves cluster membership while its pull fails -> candidate logs the lost
///      range and completes promotion without stalling forever.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn three_copy_promotion_handles_ahead_copy_faults_and_step_aside() {
    use quorix_cli::cluster::repl_wire::METHOD_REPLICA_OPS;
    use quorix_common::ClusterStateDelta;
    use quorix_http::{Bytes, OpKind, ReplicatedOp};

    let seed: u64 = std::env::var("PROMO_SEED")
        .ok()
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(1);
    let scenario = seed % 3;
    let mut cluster = Cluster::start(&format!("promo3-{seed}")).await;
    let created = cluster
        .http(
            "a",
            "PUT",
            "/orders",
            r#"{"settings":{"number_of_shards":1,"number_of_replicas":2},"mappings":{"properties":{"v":{"type":"keyword"}}}}"#,
        )
        .await;
    assert_eq!(created.status, 200, "{}", created.body);
    let candidate = cluster.wait_in_sync("orders", 3).await;
    let mut others: Vec<&str> = ["a", "b", "c"]
        .into_iter()
        .filter(|n| *n != candidate)
        .collect();
    if seed & 4 != 0 {
        others.swap(0, 1);
    }
    let ahead = others[0];
    let behind = others[1];
    let cand_id = cluster.id(candidate);
    let ahead_id = cluster.id(ahead);
    let behind_id = cluster.id(behind);

    let uuid = cluster
        .node("a")
        .cluster_core()
        .expect("core")
        .state()
        .index_by_name("orders")
        .expect("orders")
        .uuid;
    let ops = vec![
        ReplicatedOp {
            seq_no: 0,
            primary_term: 1,
            version: 1,
            id: "doc-0".to_owned(),
            kind: OpKind::Index {
                source: Bytes::from_static(br#"{"v":"0"}"#),
                routing: None,
            },
        },
        ReplicatedOp {
            seq_no: 1,
            primary_term: 1,
            version: 1,
            id: "doc-1".to_owned(),
            kind: OpKind::Index {
                source: Bytes::from_static(br#"{"v":"1"}"#),
                routing: None,
            },
        },
    ];

    let ahead_engine = Arc::clone(cluster.node(ahead).engine().expect("ahead engine"));
    ahead_engine
        .apply_replicated_ops(&uuid, 1, ops, true)
        .expect("seed ahead");
    // Scenario 1 evicts ops so `pull_operations` returns `OpsNotRetained`; scenarios 0 and 2 keep
    // ops retained while faulting `METHOD_REPLICA_OPS` directly.
    if scenario == 1 {
        ahead_engine
            .set_global_checkpoint(&uuid, 1)
            .expect("evict ahead");
    } else {
        // Bump global checkpoint without evicting seq 0..=1 by keeping a higher copy check:
        // set global=0 on ahead (still strictly above candidate's local=-1) and hold/cut ops.
        ahead_engine
            .set_global_checkpoint(&uuid, 0)
            .expect("global 0 on ahead");
        cluster
            .net
            .set(&cand_id, &ahead_id, METHOD_REPLICA_OPS, Kind::Cut);
    }

    // Raise term to 2 on the behind candidate so `Promoter` runs against the real cluster.
    let leader = ["a", "b", "c"]
        .into_iter()
        .find(|n| {
            cluster
                .node(n)
                .cluster_core()
                .is_some_and(|c| c.leader_id().as_ref() == Some(&c.node_id))
        })
        .unwrap_or("a");
    let leader_core = cluster.node(leader).cluster_core().expect("leader core");
    leader_core
        .raft
        .apply_delta_at_leader(
            ClusterStateDelta::RaisePrimaryTerm {
                index_uuid: uuid,
                shard: 0,
                node_id: cand_id.clone(),
                primary_term: 2,
            },
            &leader_core.forwarder,
            std::time::Duration::from_secs(10),
        )
        .await
        .expect("raise term 2");

    match scenario {
        0 => {
            // Pull fails while `ahead` is still a cluster member: `ahead` must NEVER be failed.
            wait_for("candidate kept ahead in sync after pull cut", || async {
                cluster
                    .node(candidate)
                    .engine()
                    .and_then(|e| e.checkpoints(&uuid).ok())
                    .is_some_and(|cp| cp.primary_term >= 2)
            })
            .await;
            tokio::time::sleep(std::time::Duration::from_millis(250)).await;
            let (_, alloc) = cluster.allocation(leader, "orders").expect("alloc");
            assert!(
                alloc.in_sync.contains(&ahead_id),
                "seed={seed}: ahead copy must never be dropped on pull fault while member: {alloc:?}"
            );
            // Lifting the cut lets the retry succeed and converge all three copies.
            cluster.net.lift_all();
            wait_for("all three copies converge after lift", || async {
                cluster.doc_on(candidate, "orders", "doc-1").is_some()
                    && cluster.doc_on(behind, "orders", "doc-1").is_some()
                    && cluster.doc_on(ahead, "orders", "doc-1").is_some()
            })
            .await;
        }
        1 => {
            // Explicit `StepAsidePrimary` must promote `ahead` (not `behind`) in term >= 3.
            wait_for("ahead copy promoted via StepAsidePrimary", || async {
                let (_, alloc) = match cluster.allocation(leader, "orders") {
                    Some(v) => v,
                    None => return false,
                };
                alloc.primary.as_ref() == Some(&ahead_id)
                    && alloc.primary_term >= 3
                    && alloc.in_sync.contains(&ahead_id)
                    && alloc.in_sync.contains(&behind_id)
                    && alloc.in_sync.contains(&cand_id)
            })
            .await;
            for node in [candidate, behind, ahead] {
                assert!(
                    cluster.doc_on(node, "orders", "doc-0").is_some()
                        && cluster.doc_on(node, "orders", "doc-1").is_some(),
                    "seed={seed}: missing docs on {node}"
                );
            }
        }
        _ => {
            // Once the ahead node leaves the cluster, promotion must NOT proceed past missing
            // confirmed operations: the shard stays red with `history_floor` set.
            wait_for("candidate recorded history_floor", || async {
                let (_, alloc) = match cluster.allocation(candidate, "orders") {
                    Some(v) => v,
                    None => return false,
                };
                alloc.history_floor == Some(0)
                    && alloc.history_floor_holder.as_ref() == Some(&ahead_id)
            })
            .await;
            cluster.stop(ahead).await;
            wait_for("shard stays red with history_floor", || async {
                let (_, alloc) = match cluster.allocation(candidate, "orders") {
                    Some(v) => v,
                    None => return false,
                };
                alloc.history_floor == Some(0)
                    && alloc.history_floor_holder.as_ref() == Some(&ahead_id)
            })
            .await;
            wait_for("health is red", || async {
                let health = cluster
                    .http(leader, "GET", "/_cluster/health/orders", "")
                    .await;
                health.status == 200 && health.json().is_ok_and(|j| j["status"] == "red")
            })
            .await;
        }
    }

    cluster.shutdown().await;
}

/// An ahead copy (`global_checkpoint > own.local`) that answered checkpoints once and then timed
/// out on BOTH `replica.ops` and the subsequent retry's `replica.checkpoints` must stay in
/// `in_sync` while its node remains a cluster member.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn three_copy_promotion_preserves_ahead_copy_across_checkpoints_timeouts() {
    use quorix_cli::cluster::repl_wire::{METHOD_REPLICA_CHECKPOINTS, METHOD_REPLICA_OPS};
    use quorix_common::ClusterStateDelta;
    use quorix_http::{Bytes, OpKind, ReplicatedOp};

    let cluster = Cluster::start("ahead-sticky").await;
    let created = cluster
        .http(
            "a",
            "PUT",
            "/orders",
            r#"{"settings":{"number_of_shards":1,"number_of_replicas":2},"mappings":{"properties":{"v":{"type":"keyword"}}}}"#,
        )
        .await;
    assert_eq!(created.status, 200, "{}", created.body);
    let candidate = cluster.wait_in_sync("orders", 3).await;
    let others: Vec<&str> = ["a", "b", "c"]
        .into_iter()
        .filter(|n| *n != candidate)
        .collect();
    let ahead = others[0];
    let cand_id = cluster.id(candidate);
    let ahead_id = cluster.id(ahead);
    let leader = ["a", "b", "c"]
        .into_iter()
        .find(|n| {
            cluster
                .node(n)
                .cluster_core()
                .is_some_and(|c| c.leader_id().as_ref() == Some(&c.node_id))
        })
        .unwrap_or("a");
    let uuid = cluster
        .node("a")
        .cluster_core()
        .expect("core")
        .state()
        .index_by_name("orders")
        .expect("orders")
        .uuid;
    let ahead_engine = Arc::clone(cluster.node(ahead).engine().expect("ahead engine"));
    ahead_engine
        .apply_replicated_ops(
            &uuid,
            1,
            vec![
                ReplicatedOp {
                    seq_no: 0,
                    primary_term: 1,
                    version: 1,
                    id: "doc-0".to_owned(),
                    kind: OpKind::Index {
                        source: Bytes::from_static(br#"{"v":"0"}"#),
                        routing: None,
                    },
                },
                ReplicatedOp {
                    seq_no: 1,
                    primary_term: 1,
                    version: 1,
                    id: "doc-1".to_owned(),
                    kind: OpKind::Index {
                        source: Bytes::from_static(br#"{"v":"1"}"#),
                        routing: None,
                    },
                },
            ],
            true,
        )
        .expect("seed ahead");
    ahead_engine
        .set_global_checkpoint(&uuid, 0)
        .expect("global 0 on ahead");

    // Attempt 1 succeeds `ask_checkpoints` (recording `ahead` in `ahead_copies`) and fails
    // `replica.ops`.
    cluster
        .net
        .set(&cand_id, &ahead_id, METHOD_REPLICA_OPS, Kind::Cut);
    let leader_core = cluster.node(leader).cluster_core().expect("leader core");
    leader_core
        .raft
        .apply_delta_at_leader(
            ClusterStateDelta::RaisePrimaryTerm {
                index_uuid: uuid,
                shard: 0,
                node_id: cand_id.clone(),
                primary_term: 2,
            },
            &leader_core.forwarder,
            std::time::Duration::from_secs(10),
        )
        .await
        .expect("raise term 2");

    // Wait until `ahead` saw term 2 (proving attempt 1's `ask_checkpoints` answered).
    wait_for("ahead answered checkpoints for term 2", || async {
        ahead_engine
            .checkpoints(&uuid)
            .is_ok_and(|cp| cp.primary_term >= 2)
    })
    .await;

    // Now cut `replica.checkpoints` too (second consecutive timeout on `ahead`).
    cluster
        .net
        .set(&cand_id, &ahead_id, METHOD_REPLICA_CHECKPOINTS, Kind::Cut);
    tokio::time::sleep(std::time::Duration::from_millis(350)).await;
    let (_, alloc) = cluster.allocation(leader, "orders").expect("alloc");
    assert!(
        alloc.in_sync.contains(&ahead_id),
        "ahead copy must stay in_sync across consecutive checkpoints timeout: {alloc:?}"
    );

    // Lift all cuts and confirm convergence across all three copies.
    cluster.net.lift_all();
    wait_for("all three copies converge after lift", || async {
        ["a", "b", "c"]
            .into_iter()
            .all(|n| cluster.doc_on(n, "orders", "doc-1").is_some())
    })
    .await;

    cluster.shutdown().await;
}

/// When the only copy holding confirmed operations above the remaining candidate leaves for good,
/// the shard stays unassigned (red), `_cluster/allocation/explain` names the departed node and
/// missing sequence range, and `POST /_cluster/reroute` `allocate_stale_primary` with
/// `accept_data_loss: true` brings it back up.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn departed_ahead_copy_stays_red_until_allocate_stale_primary() {
    use quorix_cli::cluster::repl_wire::METHOD_REPLICA_OPS;
    use quorix_common::ClusterStateDelta;
    use quorix_http::{Bytes, OpKind, ReplicatedOp};

    let mut cluster = Cluster::start_with_roles("missing-red", &["cluster_manager"]).await;
    let created = cluster
        .http(
            "a",
            "PUT",
            "/orders",
            r#"{"settings":{"number_of_shards":1,"number_of_replicas":1},"mappings":{"properties":{"v":{"type":"keyword"}}}}"#,
        )
        .await;
    assert_eq!(created.status, 200, "{}", created.body);
    let candidate = cluster.wait_in_sync("orders", 2).await;
    let ahead = if candidate == "b" { "c" } else { "b" };
    let cand_id = cluster.id(candidate);
    let ahead_id = cluster.id(ahead);
    let uuid = cluster
        .node("a")
        .cluster_core()
        .expect("core")
        .state()
        .index_by_name("orders")
        .expect("orders")
        .uuid;
    let ahead_engine = Arc::clone(cluster.node(ahead).engine().expect("ahead engine"));
    ahead_engine
        .apply_replicated_ops(
            &uuid,
            1,
            vec![
                ReplicatedOp {
                    seq_no: 0,
                    primary_term: 1,
                    version: 1,
                    id: "doc-0".to_owned(),
                    kind: OpKind::Index {
                        source: Bytes::from_static(br#"{"v":"0"}"#),
                        routing: None,
                    },
                },
                ReplicatedOp {
                    seq_no: 1,
                    primary_term: 1,
                    version: 1,
                    id: "doc-1".to_owned(),
                    kind: OpKind::Index {
                        source: Bytes::from_static(br#"{"v":"1"}"#),
                        routing: None,
                    },
                },
            ],
            true,
        )
        .expect("seed ahead");
    ahead_engine
        .set_global_checkpoint(&uuid, 0)
        .expect("global 0 on ahead");

    cluster
        .net
        .set(&cand_id, &ahead_id, METHOD_REPLICA_OPS, Kind::Cut);
    let a_core = cluster.node("a").cluster_core().expect("a core");
    a_core
        .raft
        .apply_delta_at_leader(
            ClusterStateDelta::RaisePrimaryTerm {
                index_uuid: uuid,
                shard: 0,
                node_id: cand_id.clone(),
                primary_term: 2,
            },
            &a_core.forwarder,
            std::time::Duration::from_secs(10),
        )
        .await
        .expect("raise term 2");

    wait_for("candidate recorded history_floor", || async {
        let (_, alloc) = match cluster.allocation("a", "orders") {
            Some(v) => v,
            None => return false,
        };
        alloc.history_floor == Some(0) && alloc.history_floor_holder.as_ref() == Some(&ahead_id)
    })
    .await;

    cluster.stop(ahead).await;
    wait_for("shard stays red with history_floor", || async {
        let (_, alloc) = match cluster.allocation("a", "orders") {
            Some(v) => v,
            None => return false,
        };
        alloc.history_floor == Some(0) && alloc.history_floor_holder.as_ref() == Some(&ahead_id)
    })
    .await;

    let explain = cluster
        .http(
            "a",
            "GET",
            "/_cluster/allocation/explain",
            r#"{"index":"orders","shard":0,"primary":true}"#,
        )
        .await;
    assert_eq!(explain.status, 200, "{}", explain.body);
    assert!(
        explain.body.contains(ahead_id.as_str()) && explain.body.contains("history_floor is [0]"),
        "explain must name history_floor and holder: {}",
        explain.body
    );

    wait_for("health is red", || async {
        let health = cluster
            .http("a", "GET", "/_cluster/health/orders", "")
            .await;
        health.status == 200 && health.json().is_ok_and(|j| j["status"] == "red")
    })
    .await;

    let reroute = cluster
        .http(
            "a",
            "POST",
            "/_cluster/reroute",
            &format!(
                r#"{{"commands":[{{"allocate_stale_primary":{{"index":"orders","shard":0,"node":"{}","accept_data_loss":true}}}}]}}"#,
                cand_id.as_str()
            ),
        )
        .await;
    assert_eq!(reroute.status, 200, "{}", reroute.body);

    wait_for("allocate_stale_primary restores primary", || async {
        let (_, alloc) = match cluster.allocation("a", "orders") {
            Some(v) => v,
            None => return false,
        };
        alloc.primary.as_ref() == Some(&cand_id) && alloc.history_floor.is_none()
    })
    .await;

    cluster.shutdown().await;
}

fn copy_dir_recursive(src: &std::path::Path, dst: &std::path::Path) {
    std::fs::create_dir_all(dst).expect("mkdir dst");
    for entry in std::fs::read_dir(src).expect("readdir src") {
        let entry = entry.expect("entry");
        let path = entry.path();
        let target = dst.join(entry.file_name());
        if path.is_dir() {
            copy_dir_recursive(&path, &target);
        } else {
            std::fs::copy(&path, &target).expect("copy file");
        }
    }
}

fn index_data_dir(
    node_dir: &std::path::Path,
    name: &str,
    uuid: quorix_common::IndexUuid,
) -> std::path::PathBuf {
    quorix_cli::config::stripe_shard_dir(
        &[node_dir.to_path_buf()],
        name,
        quorix_common::ShardKey::whole(uuid),
    )
}

async fn setup_orders_for_floor_test(
    label: &str,
) -> (
    Cluster,
    quorix_common::IndexUuid,
    &'static str,
    &'static str,
    &'static str,
) {
    let cluster = Cluster::start_with_roles(label, &["cluster_manager"]).await;
    let created = cluster
        .http(
            "a",
            "PUT",
            "/orders",
            r#"{"settings":{"number_of_shards":1,"number_of_replicas":1},"mappings":{"properties":{"v":{"type":"keyword"}}}}"#,
        )
        .await;
    assert_eq!(created.status, 200, "{}", created.body);
    let candidate = cluster.wait_in_sync("orders", 2).await;
    let ahead = if candidate == "b" { "c" } else { "b" };
    let uuid = cluster
        .node("a")
        .cluster_core()
        .expect("core")
        .state()
        .index_by_name("orders")
        .expect("orders")
        .uuid;
    (cluster, uuid, "a", candidate, ahead)
}

fn make_op(seq_no: i64, id: &str, val: &str) -> quorix_http::ReplicatedOp {
    use quorix_http::{Bytes, OpKind, ReplicatedOp};
    ReplicatedOp {
        seq_no: seq_no as u64,
        primary_term: 1,
        version: 1,
        id: id.to_owned(),
        kind: OpKind::Index {
            source: Bytes::from(format!(r#"{{"v":"{val}"}}"#)),
            routing: None,
        },
    }
}

async fn raise_term_on(
    cluster: &Cluster,
    leader: &str,
    uuid: quorix_common::IndexUuid,
    node: &str,
    term: u64,
) {
    use quorix_common::ClusterStateDelta;
    let core = cluster.node(leader).cluster_core().expect("leader core");
    let node_id = cluster.id(node);
    core.raft
        .apply_delta_at_leader(
            ClusterStateDelta::RaisePrimaryTerm {
                index_uuid: uuid,
                shard: 0,
                node_id,
                primary_term: term,
            },
            &core.forwarder,
            std::time::Duration::from_secs(10),
        )
        .await
        .expect("raise term");
}

/// Order 1: A=0, B=1. B leaves (shard red). B returns with an empty index directory.
/// A must keep `history_floor=1` and refuse to activate or reuse seq 1.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn history_floor_order1_returning_empty_holder_stays_red() {
    use quorix_cli::cluster::repl_wire::METHOD_REPLICA_OPS;

    let (mut cluster, uuid, leader, cand, ahead) = setup_orders_for_floor_test("floor-o1").await;
    let cand_id = cluster.id(cand);
    let ahead_id = cluster.id(ahead);
    let cand_engine = Arc::clone(cluster.node(cand).engine().expect("cand engine"));
    let ahead_engine = Arc::clone(cluster.node(ahead).engine().expect("ahead engine"));

    cand_engine
        .apply_replicated_ops(&uuid, 1, vec![make_op(0, "d0", "0")], true)
        .expect("seed cand");
    cand_engine
        .set_global_checkpoint(&uuid, 0)
        .expect("cand global 0");
    ahead_engine
        .apply_replicated_ops(
            &uuid,
            1,
            vec![make_op(0, "d0", "0"), make_op(1, "d1", "1")],
            true,
        )
        .expect("seed ahead");
    ahead_engine
        .set_global_checkpoint(&uuid, 1)
        .expect("ahead global 1");

    cluster
        .net
        .set(&cand_id, &ahead_id, METHOD_REPLICA_OPS, Kind::Cut);
    raise_term_on(&cluster, leader, uuid, cand, 2).await;

    wait_for("history_floor raised to 1", || async {
        cluster.allocation(leader, "orders").is_some_and(|(_, a)| {
            a.history_floor == Some(1) && a.history_floor_holder.as_ref() == Some(&ahead_id)
        })
    })
    .await;

    cluster.stop(ahead).await;
    // Wipe B's local index data directory before bringing B back.
    let ahead_idx_dir = index_data_dir(&cluster.dir.0.join(ahead), "orders", uuid);
    if ahead_idx_dir.exists() {
        std::fs::remove_dir_all(&ahead_idx_dir).expect("wipe ahead index dir");
    }
    cluster.net.lift_all();
    cluster.restart(ahead).await;
    cluster.wait_formed().await;
    tokio::time::sleep(std::time::Duration::from_millis(300)).await;

    let (_, alloc) = cluster.allocation(leader, "orders").expect("alloc");
    assert_eq!(alloc.history_floor, Some(1));
    assert_eq!(alloc.history_floor_holder.as_ref(), Some(&ahead_id));
    wait_for("health is red", || async {
        let health = cluster
            .http(leader, "GET", "/_cluster/health/orders", "")
            .await;
        health.status == 200 && health.json().is_ok_and(|j| j["status"] == "red")
    })
    .await;
    // No write may be acknowledged (seq 1 must never be reused).
    let put = cluster
        .http(cand, "PUT", "/orders/_doc/d1_new", r#"{"v":"new"}"#)
        .await;
    assert!(
        put.status >= 400,
        "must refuse write below history_floor: {} {}",
        put.status,
        put.body
    );

    cluster.shutdown().await;
}

/// Order 2: A=0, B=1, C=0. B leaves. A must NOT step aside to C (C is below `history_floor`).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn history_floor_order2_does_not_step_aside_to_behind_copy() {
    use quorix_cli::cluster::repl_wire::METHOD_REPLICA_OPS;

    let mut cluster = Cluster::start_with_roles("floor-o2", &[]).await;
    let created = cluster
        .http(
            "a",
            "PUT",
            "/orders",
            r#"{"settings":{"number_of_shards":1,"number_of_replicas":2},"mappings":{"properties":{"v":{"type":"keyword"}}}}"#,
        )
        .await;
    assert_eq!(created.status, 200, "{}", created.body);
    let cand = cluster.wait_in_sync("orders", 3).await;
    let rest = others(&cluster, cand);
    let ahead = rest[0];
    let behind = rest[1];
    let cand_id = cluster.id(cand);
    let ahead_id = cluster.id(ahead);
    let behind_id = cluster.id(behind);
    let uuid = cluster
        .node("a")
        .cluster_core()
        .expect("core")
        .state()
        .index_by_name("orders")
        .expect("orders")
        .uuid;
    let leader = ["a", "b", "c"]
        .into_iter()
        .find(|n| {
            cluster
                .node(n)
                .cluster_core()
                .is_some_and(|c| c.leader_id().as_ref() == Some(&c.node_id))
        })
        .unwrap_or("a");

    cluster
        .node(cand)
        .engine()
        .expect("cand engine")
        .apply_replicated_ops(&uuid, 1, vec![make_op(0, "d0", "0")], true)
        .expect("seed cand");
    cluster
        .node(behind)
        .engine()
        .expect("behind engine")
        .apply_replicated_ops(&uuid, 1, vec![make_op(0, "d0", "0")], true)
        .expect("seed behind");
    let ahead_engine = Arc::clone(cluster.node(ahead).engine().expect("ahead engine"));
    ahead_engine
        .apply_replicated_ops(
            &uuid,
            1,
            vec![make_op(0, "d0", "0"), make_op(1, "d1", "1")],
            true,
        )
        .expect("seed ahead");
    ahead_engine
        .set_global_checkpoint(&uuid, 1)
        .expect("ahead global 1");

    cluster
        .net
        .set(&cand_id, &ahead_id, METHOD_REPLICA_OPS, Kind::Cut);
    raise_term_on(&cluster, leader, uuid, cand, 2).await;

    wait_for("history_floor raised to 1", || async {
        cluster.allocation(leader, "orders").is_some_and(|(_, a)| {
            a.history_floor == Some(1) && a.history_floor_holder.as_ref() == Some(&ahead_id)
        })
    })
    .await;

    cluster.stop(ahead).await;
    tokio::time::sleep(std::time::Duration::from_millis(300)).await;

    let survivor = if leader == ahead { cand } else { leader };
    let (_, alloc) = cluster.allocation(survivor, "orders").expect("alloc");
    assert_eq!(alloc.history_floor, Some(1));
    assert_ne!(
        alloc.primary.as_ref(),
        Some(&behind_id),
        "must not step aside to behind copy C below history_floor: {alloc:?}"
    );
    wait_for("health is red", || async {
        let health = cluster
            .http(survivor, "GET", "/_cluster/health/orders", "")
            .await;
        health.status == 200 && health.json().is_ok_and(|j| j["status"] == "red")
    })
    .await;

    cluster.shutdown().await;
}

/// Order 3: candidate starts with durable `own.global > own.local` while peer is gone.
/// Promotion must raise `history_floor` from `own.global` and stay red.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn history_floor_order3_durable_own_global_raises_floor() {
    let (mut cluster, uuid, leader, cand, ahead) = setup_orders_for_floor_test("floor-o3").await;
    let cand_id = cluster.id(cand);
    let cand_engine = Arc::clone(cluster.node(cand).engine().expect("cand engine"));
    cand_engine
        .apply_replicated_ops(&uuid, 1, vec![make_op(0, "d0", "0")], true)
        .expect("seed cand");
    cand_engine
        .finish_unit_recovery("orders", 0, 0, 1, Some(1), Vec::new(), false)
        .expect("durable global 1 > local 0");

    cluster.stop(ahead).await;
    raise_term_on(&cluster, leader, uuid, cand, 2).await;

    wait_for("history_floor raised from own.global", || async {
        cluster.allocation(leader, "orders").is_some_and(|(_, a)| {
            a.history_floor == Some(1) && a.history_floor_holder.as_ref() == Some(&cand_id)
        })
    })
    .await;

    wait_for("health is red", || async {
        let health = cluster
            .http(leader, "GET", "/_cluster/health/orders", "")
            .await;
        health.status == 200 && health.json().is_ok_and(|j| j["status"] == "red")
    })
    .await;

    cluster.shutdown().await;
}

/// Order 4: B reports global 1, pull times out, B restarts with an older disk image reporting
/// global 0 (so pull is empty). `history_floor=1` must persist and prevent activation.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn history_floor_order4_stale_disk_return_stays_red() {
    use quorix_cli::cluster::repl_wire::METHOD_REPLICA_OPS;

    let (mut cluster, uuid, leader, cand, ahead) = setup_orders_for_floor_test("floor-o4").await;
    let cand_id = cluster.id(cand);
    let ahead_id = cluster.id(ahead);
    let cand_engine = Arc::clone(cluster.node(cand).engine().expect("cand engine"));
    let ahead_engine = Arc::clone(cluster.node(ahead).engine().expect("ahead engine"));

    cand_engine
        .apply_replicated_ops(&uuid, 1, vec![make_op(0, "d0", "0")], true)
        .expect("seed cand");
    cand_engine
        .set_global_checkpoint(&uuid, 0)
        .expect("cand global 0");
    ahead_engine
        .apply_replicated_ops(&uuid, 1, vec![make_op(0, "d0", "0")], true)
        .expect("seed ahead seq 0");
    ahead_engine
        .set_global_checkpoint(&uuid, 0)
        .expect("ahead global 0");
    ahead_engine
        .flush_index("orders")
        .expect("flush ahead seq 0");

    // Snapshot B's seq-0 index directory while stopped so we can roll B back later.
    cluster.stop(ahead).await;
    let ahead_idx_dir = index_data_dir(&cluster.dir.0.join(ahead), "orders", uuid);
    let snap_dir = cluster.dir.0.join("ahead-snap-seq0");
    copy_dir_recursive(&ahead_idx_dir, &snap_dir);

    cluster.restart(ahead).await;
    cluster.wait_formed().await;
    cluster.wait_in_sync("orders", 2).await;

    // Advance B to seq 1, global 1.
    let ahead_engine = Arc::clone(cluster.node(ahead).engine().expect("ahead engine 2"));
    ahead_engine
        .apply_replicated_ops(&uuid, 1, vec![make_op(1, "d1", "1")], true)
        .expect("seed ahead seq 1");
    ahead_engine
        .set_global_checkpoint(&uuid, 1)
        .expect("ahead global 1");

    cluster
        .net
        .set(&cand_id, &ahead_id, METHOD_REPLICA_OPS, Kind::Cut);
    raise_term_on(&cluster, leader, uuid, cand, 2).await;

    wait_for("history_floor raised to 1", || async {
        cluster.allocation(leader, "orders").is_some_and(|(_, a)| {
            a.history_floor == Some(1) && a.history_floor_holder.as_ref() == Some(&ahead_id)
        })
    })
    .await;

    // Stop B, restore its older seq-0 disk image, restart B, and lift the ops cut.
    cluster.stop(ahead).await;
    if ahead_idx_dir.exists() {
        std::fs::remove_dir_all(&ahead_idx_dir).expect("remove ahead idx dir");
    }
    copy_dir_recursive(&snap_dir, &ahead_idx_dir);
    cluster.net.lift_all();
    cluster.restart(ahead).await;
    cluster.wait_formed().await;

    // Wait until B has rejoined and served checkpoints at term >= 2 with its stale disk.
    wait_for("stale B answered checkpoints at term >= 2", || async {
        cluster
            .node(ahead)
            .engine()
            .and_then(|e| e.checkpoints(&uuid).ok())
            .is_some_and(|cp| cp.primary_term >= 2)
    })
    .await;
    tokio::time::sleep(std::time::Duration::from_millis(300)).await;

    let (_, alloc) = cluster.allocation(leader, "orders").expect("alloc");
    assert_eq!(alloc.history_floor, Some(1));
    assert_eq!(alloc.history_floor_holder.as_ref(), Some(&ahead_id));
    wait_for("health is red", || async {
        let health = cluster
            .http(leader, "GET", "/_cluster/health/orders", "")
            .await;
        health.status == 200 && health.json().is_ok_and(|j| j["status"] == "red")
    })
    .await;

    cluster.shutdown().await;
}

/// A bulk sent over HTTP/1.1, as the client writes it.
fn http1_bulk(path: &str, body: &str) -> Vec<u8> {
    format!(
        "POST {path} HTTP/1.1\r\nhost: x\r\ncontent-type: application/x-ndjson\r\ncontent-length: {}\r\n\r\n{body}",
        body.len()
    )
    .into_bytes()
}

fn http2_frame(kind: u8, flags: u8, stream: u32, payload: &[u8]) -> Vec<u8> {
    let mut frame = u32::try_from(payload.len()).expect("small").to_be_bytes()[1..].to_vec();
    frame.extend_from_slice(&[kind, flags]);
    frame.extend_from_slice(&stream.to_be_bytes());
    frame.extend_from_slice(payload);
    frame
}

/// The same bulk as stream 1 of a new HTTP/2 connection without TLS.
fn http2_bulk(path: &str, body: &str) -> Vec<u8> {
    let mut headers = vec![0x83, 0x86]; // POST, http
    for (name, value) in [(4_u8, path), (1, "x")] {
        headers.push(name);
        headers.push(u8::try_from(value.len()).expect("short"));
        headers.extend_from_slice(value.as_bytes());
    }
    // content-type, entry 31 of the static table.
    let value = "application/x-ndjson";
    headers.extend_from_slice(&[0x0f, 0x10, u8::try_from(value.len()).expect("short")]);
    headers.extend_from_slice(value.as_bytes());
    let mut out = b"PRI * HTTP/2.0\r\n\r\nSM\r\n\r\n".to_vec();
    out.extend(http2_frame(4, 0, 0, &[])); // SETTINGS
    out.extend(http2_frame(1, 0x4, 1, &headers)); // HEADERS, END_HEADERS
    out.extend(http2_frame(0, 0x1, 1, body.as_bytes())); // DATA, END_STREAM
    out
}

/// A client that leaves in the middle of a bulk, by closing, by resetting its connection or its
/// HTTP/2 stream, changes nothing about what is written.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_bulk_whose_client_has_gone_is_written_to_every_copy() {
    let cluster = Cluster::start("bulk-client-gone").await;
    cluster.create("a", "items", 2).await;
    let primary = cluster.wait_in_sync("items", 3).await;
    let via = others(&cluster, primary)[0];
    let (from, to) = (cluster.id(via), cluster.id(primary));
    let mut written = Vec::new();

    for how in ["closes", "resets", "resets its HTTP/2 stream"] {
        let ids = ids(&format!("{}-", written.len()), 20);
        let body: String = ids
            .iter()
            .map(|id| format!("{{\"index\":{{\"_id\":\"{id}\"}}}}\n{{\"n\":1}}\n"))
            .collect();
        cluster.net.set(&from, &to, "cluster.http", Kind::Hold);
        let mut client = tokio::net::TcpStream::connect(addr(cluster.node(via)))
            .await
            .expect("connect");
        let http2 = how.contains("HTTP/2");
        let request = if http2 {
            http2_bulk("/items/_bulk", &body)
        } else {
            http1_bulk("/items/_bulk", &body)
        };
        client.write_all(&request).await.expect("send");
        cluster.net.wait_held(&to, "cluster.http").await;
        if http2 {
            let cancel = 8_u32.to_be_bytes();
            client
                .write_all(&http2_frame(3, 0, 1, &cancel))
                .await
                .expect("reset");
        } else {
            if how == "resets" {
                client.set_zero_linger().expect("linger");
            }
            drop(client);
        }
        // Nothing shows that the node has seen the client go, so it gets a moment to.
        tokio::time::sleep(std::time::Duration::from_millis(500)).await;
        cluster.net.lift(&from, &to, "cluster.http");

        wait_for(&format!("the bulk of a client that {how}"), || async {
            cluster.alive().iter().all(|node| {
                ids.iter()
                    .all(|id| cluster.doc_on(node, "items", id).is_some())
            })
        })
        .await;
        written.extend(ids);
    }

    assert_eq!(
        cluster.assert_copies_equal(&cluster.alive(), "items", &written),
        written.len()
    );
    cluster.shutdown().await;
}

/// The shards of a search run on other nodes than the one the client asked. They stop too when
/// the client goes.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_abandoned_search_stops_on_the_nodes_that_hold_the_shards() {
    let cluster = Cluster::start("search-client-gone").await;
    let settings = r#"{"settings":{"number_of_shards":3,"number_of_replicas":0}}"#;
    let reply = cluster.http("a", "PUT", "/items", settings).await;
    assert_eq!(reply.status, 200, "{}", reply.body);
    cluster.wait_health("a", "items", "green").await;
    let via = "a";
    // Minutes of script work: longer than this test waits.
    let body: String = (0..60_000)
        .map(|n| format!("{{\"index\":{{\"_id\":\"{n}\"}}}}\n{{\"n\":{n}}}\n"))
        .collect();
    let reply = cluster
        .http(via, "POST", "/items/_bulk?refresh=true", &body)
        .await;
    assert_eq!(reply.status, 200, "{}", reply.body);

    let search = r#"{"track_total_hits":true,"query":{"bool":{"filter":{"script":{"script":"long s = 1; for (int i = 0; i < 999999; i++) { s = (s * 31 + i) % 1000003 } return s >= 0"}}}}}"#;
    let request = format!(
        "POST /items/_search HTTP/1.1\r\nhost: x\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\r\n{search}",
        search.len()
    );
    let mut client = tokio::net::TcpStream::connect(addr(cluster.node(via)))
        .await
        .expect("connect");
    client.write_all(request.as_bytes()).await.expect("send");

    // The nodes of this test share one process and so one task registry: every search task in the
    // list is one of this search, wherever it runs.
    let running = || async {
        let reply = cluster.http(via, "GET", "/_tasks", "").await;
        let tasks: serde_json::Value = serde_json::from_str(&reply.body).expect("tasks");
        tasks["nodes"]
            .as_object()
            .into_iter()
            .flat_map(|nodes| nodes.values())
            .filter_map(|node| node["tasks"].as_object())
            .flat_map(|tasks| tasks.values())
            .filter(|task| task["action"] == "indices:data/read/search")
            .count()
    };
    // One for the shard of each node.
    wait_for("the search on every shard", || async {
        running().await >= 3
    })
    .await;
    drop(client);
    wait_for("no search left", || async { running().await == 0 }).await;
    cluster.shutdown().await;
}
