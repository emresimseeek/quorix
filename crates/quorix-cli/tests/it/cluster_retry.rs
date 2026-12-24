//! Writes whose connection to the primary breaks: they are repeated, and nothing is stored or
//! counted twice.

use quorix_cli::cluster::repl_wire::PREFIX_REPLICA;
use quorix_cli::http_request;

use super::cluster_support::{Cluster, Kind, NAMES};

const HTTP_CALLS: &str = "cluster.http";

fn other_than(name: &str) -> &'static str {
    NAMES
        .into_iter()
        .find(|n| *n != name)
        .expect("another node")
}

async fn count(cluster: &Cluster, via: &str, index: &str) -> u64 {
    cluster
        .http(via, "POST", &format!("/{index}/_refresh"), "")
        .await;
    let reply = cluster
        .http(via, "GET", &format!("/{index}/_count"), "")
        .await;
    reply.json().expect("json")["count"]
        .as_u64()
        .expect("count")
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_write_is_repeated_when_the_connection_to_the_primary_breaks() {
    let cluster = Cluster::start("retry").await;
    cluster.create("a", "orders", 2).await;
    let primary = cluster.wait_in_sync("orders", 3).await;
    let via = other_than(primary);
    let break_next = || {
        cluster.net.set(
            &cluster.id(via),
            &cluster.id(primary),
            HTTP_CALLS,
            Kind::BreakOnce,
        );
    };

    break_next();
    let reply = cluster
        .http(via, "POST", "/orders/_doc", r#"{"n":1}"#)
        .await;
    assert_eq!(reply.status, 201, "{}", reply.body);
    assert_eq!(count(&cluster, via, "orders").await, 1);

    break_next();
    let bulk = "{\"index\":{\"_index\":\"orders\"}}\n{\"n\":2}\n{\"create\":{\"_index\":\"orders\"}}\n{\"n\":3}\n{\"index\":{\"_index\":\"orders\",\"_id\":\"x\"}}\n{\"n\":4}\n";
    let reply = cluster.http(via, "POST", "/_bulk", bulk).await;
    let json = reply.json().expect("json");
    assert_eq!(json["errors"], false, "{}", reply.body);
    for (at, op) in ["index", "create", "index"].into_iter().enumerate() {
        assert_eq!(json["items"][at][op]["status"], 201, "{}", reply.body);
    }
    assert_eq!(count(&cluster, via, "orders").await, 4);

    // A script could count twice, so the client has to decide.
    break_next();
    let script = r#"{"script":"ctx._source.n += 1"}"#;
    let reply = cluster.http(via, "POST", "/orders/_update/x", script).await;
    assert!(reply.status >= 500, "{}", reply.body);
    let doc = cluster.http(via, "GET", "/orders/_doc/x", "").await;
    assert_eq!(doc.json().expect("json")["_source"]["n"], 4);
    cluster.shutdown().await;
}

/// The primary stops after one copy got the document and the other did not. Whichever becomes
/// the primary, the client gets its answer and the document exists once on every copy.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_document_that_had_arrived_is_not_stored_twice() {
    let mut cluster = Cluster::start("retry-stop").await;
    cluster.create("a", "orders", 2).await;
    let primary = cluster.wait_in_sync("orders", 3).await;
    let via = other_than(primary);
    cluster.net.set(
        &cluster.id(primary),
        &cluster.id(via),
        PREFIX_REPLICA,
        Kind::Hold,
    );
    let addr = cluster.node(via).local_addr();
    let write =
        tokio::spawn(async move { http_request(addr, "POST", "/orders/_doc", r#"{"n":1}"#).await });
    cluster
        .net
        .wait_held(&cluster.id(via), PREFIX_REPLICA)
        .await;
    cluster.stop(primary).await;
    cluster.net.lift_all();

    let reply = write.await.expect("write task").expect("reply");
    let json = reply.json().expect("json");
    assert_eq!(reply.status, 201, "{}", reply.body);
    assert_eq!(json["result"], "created");
    cluster.restart(primary).await;
    cluster.wait_in_sync("orders", 3).await;
    assert_eq!(count(&cluster, via, "orders").await, 1);
    let id = json["_id"].as_str().expect("id").to_owned();
    assert_eq!(cluster.assert_copies_equal(&NAMES, "orders", &[id]), 1);
    cluster.shutdown().await;
}
