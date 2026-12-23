//! Live 3-node HA multi-node boot, routing co-location, join query parity, and failover test.
//!
//! Boots two `data`+`cluster_manager` nodes and one lightweight `cluster_manager`-only
//! tiebreaker over mTLS QUIC + real OpenRaft quorum, replicates documents with
//! `number_of_replicas: 1`, compares parent-child `has_child` results against a single-node
//! cluster, kills one data node, and verifies zero data loss and continued writes.

#![deny(unsafe_code)]
#![cfg(not(miri))]

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use quorix_cli::{MultiNodeClusterHarness, NodeConfig, http_request};
use quorix_common::NodeId;
use quorix_transport::{QuorixNetwork, TlsPolicy};
use serde_json::{Value, json};

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(label: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(1);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("quorix-{label}-{}-{id}", std::process::id()));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

fn single_node_config(base: &Path, cluster_name: &str) -> NodeConfig {
    let data_dir = base.join("single").join("data");
    std::fs::create_dir_all(&data_dir).expect("create single data dir");
    NodeConfig {
        cluster_name: cluster_name.to_owned(),
        node_name: "single-node".to_owned(),
        node_roles: vec![
            "cluster_manager".to_owned(),
            "data".to_owned(),
            "ingest".to_owned(),
        ],
        network_host: "127.0.0.1".to_owned(),
        http_port: 0,
        transport_port: 0,
        transport_control_port: 0,
        path_data: vec![data_dir],
        initial_cluster_manager_nodes: vec!["single-node".to_owned()],
        ..NodeConfig::default()
    }
}

async fn put_doc(addr: std::net::SocketAddr, index: &str, id: &str, routing: &str, body: &str) {
    let resp = http_request(
        addr,
        "PUT",
        &format!("/{index}/_doc/{id}?routing={routing}"),
        body,
    )
    .await
    .expect("PUT doc request");
    assert!(
        resp.status == 200 || resp.status == 201,
        "PUT /{index}/_doc/{id} failed with {}: {}",
        resp.status,
        resp.body
    );
}

async fn create_join_index(addr: std::net::SocketAddr) -> Value {
    let create_body = json!({
        "settings": {
            "number_of_shards": 2,
            "number_of_replicas": 1
        },
        "mappings": {
            "properties": {
                "relation": { "type": "join", "relations": { "question": "answer" } },
                "title": { "type": "keyword" },
                "tag": { "type": "keyword" }
            }
        }
    })
    .to_string();
    let resp = http_request(addr, "PUT", "/ha_join", &create_body)
        .await
        .expect("PUT index");
    assert_eq!(resp.status, 200, "create index failed: {}", resp.body);
    resp.json().expect("create index json")
}

async fn seed_join_docs(addr: std::net::SocketAddr) {
    put_doc(
        addr,
        "ha_join",
        "q1",
        "q1",
        r#"{"relation":"question","title":"rust search","tag":"parent-a"}"#,
    )
    .await;
    put_doc(
        addr,
        "ha_join",
        "q2",
        "q2",
        r#"{"relation":"question","title":"lucene bm25","tag":"parent-b"}"#,
    )
    .await;
    put_doc(
        addr,
        "ha_join",
        "a1",
        "q1",
        r#"{"relation":{"name":"answer","parent":"q1"},"tag":"yes"}"#,
    )
    .await;
    put_doc(
        addr,
        "ha_join",
        "a2",
        "q2",
        r#"{"relation":{"name":"answer","parent":"q2"},"tag":"no"}"#,
    )
    .await;
    let refresh = http_request(addr, "POST", "/ha_join/_refresh", "")
        .await
        .expect("refresh");
    assert_eq!(refresh.status, 200, "refresh failed: {}", refresh.body);
}

fn hit_id_set(resp_body: &Value) -> Vec<String> {
    let mut ids: Vec<String> = resp_body["hits"]["hits"]
        .as_array()
        .expect("hits array")
        .iter()
        .map(|hit| hit["_id"].as_str().expect("hit _id").to_owned())
        .collect();
    ids.sort();
    ids
}

async fn has_child_search(addr: std::net::SocketAddr) -> Value {
    let query = json!({
        "query": {
            "has_child": {
                "type": "answer",
                "query": { "term": { "tag": "yes" } }
            }
        },
        "size": 10
    })
    .to_string();
    let resp = http_request(addr, "POST", "/ha_join/_search", &query)
        .await
        .expect("has_child search");
    assert_eq!(resp.status, 200, "search failed: {}", resp.body);
    resp.json().expect("search json")
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn three_node_ha_cluster_join_parity_failover_zero_data_loss() {
    let tmp = TempDir::new("ha-cluster");
    let harness = MultiNodeClusterHarness::boot_ha_cluster(tmp.path(), "ha-cluster")
        .await
        .expect("boot 3-node HA cluster");

    // 1. Role topology and OpenRaft quorum election.
    assert_eq!(harness.nodes().len(), 3);
    let data_nodes: Vec<u64> = harness.data_nodes().iter().map(|n| n.node_id).collect();
    let tiebreakers: Vec<u64> = harness
        .tiebreaker_nodes()
        .iter()
        .map(|n| n.node_id)
        .collect();
    assert_eq!(data_nodes, vec![1, 2]);
    assert_eq!(tiebreakers, vec![3]);
    let tiebreaker = harness.node(3).expect("node-3");
    assert!(tiebreaker.is_tiebreaker);
    assert!(tiebreaker.config().has_role("cluster_manager"));
    assert!(!tiebreaker.config().has_role("data"));
    assert!(!tiebreaker.holds_data_shards());
    assert!(tiebreaker.engine().is_none());

    let leader_id = harness
        .wait_for_leader(Duration::from_secs(60))
        .await
        .expect("OpenRaft leader elected");
    assert!(harness.node(leader_id).is_some(), "leader id in membership");
    // A follower learns the leader from a heartbeat: wait for it to see the leader.
    tokio::time::timeout(Duration::from_secs(60), async {
        while tiebreaker.current_leader().await != Some(leader_id) {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("tiebreaker must observe and vote in the OpenRaft quorum");

    // Real mTLS QUIC transport is live between nodes with strict TLS 1.3 / no 0-RTT policy.
    let node1 = harness.node(1).expect("node-1");
    let transport = node1.transport().expect("node-1 QUIC transport");
    assert_eq!(transport.tls_policy(), TlsPolicy::STRICT_TLS13_NO_0RTT);
    let peer2 = NodeId::new("quorix-node-2").expect("peer node id");
    let peer_caps = transport
        .peer_capabilities(peer2)
        .await
        .expect("mTLS QUIC Hello handshake with node-2");
    assert_eq!(peer_caps.cluster_name, "ha-cluster");
    assert!(peer_caps.node_roles.iter().any(|r| r == "data"));
    assert!(transport.transport_cert_report().generation >= 1);

    // 2. Boot a single-node cluster to compare has_child query results.
    let single_tmp = TempDir::new("single-node");
    let single = MultiNodeClusterHarness::boot(vec![single_node_config(
        single_tmp.path(),
        "single-cluster",
    )])
    .await
    .expect("boot single node");
    let single_addr = single.healthy_data_http_addr().expect("single http addr");
    create_join_index(single_addr).await;
    seed_join_docs(single_addr).await;
    let single_result = has_child_search(single_addr).await;
    eprintln!("single has_child={}", single_result);
    let single_ids = hit_id_set(&single_result);
    assert_eq!(single_ids, vec!["q1".to_owned()]);

    // 3. Create index and seed parent-child documents on the 3-node cluster.
    let primary_addr = harness
        .healthy_data_http_addr()
        .expect("healthy data node http addr");
    create_join_index(primary_addr).await;
    assert!(
        harness
            .wait_for_state_version(1, Duration::from_secs(60))
            .await
            .is_ok()
    );
    seed_join_docs(primary_addr).await;

    // Custom _routing co-location: parent and child with identical routing map to the same shard.
    let q1_shard = harness
        .node(1)
        .unwrap()
        .compute_shard_id("ha_join", "q1", Some("q1"))
        .expect("q1 shard");
    let a1_shard = harness
        .node(1)
        .unwrap()
        .compute_shard_id("ha_join", "a1", Some("q1"))
        .expect("a1 shard");
    let q2_shard = harness
        .node(2)
        .unwrap()
        .compute_shard_id("ha_join", "q2", Some("q2"))
        .expect("q2 shard");
    assert_eq!(q1_shard, a1_shard, "parent/child routing must co-locate");
    assert_eq!(
        q1_shard,
        harness
            .node(2)
            .unwrap()
            .compute_shard_id("ha_join", "a1", Some("q1"))
            .unwrap(),
        "all data nodes agree on deterministic Murmur3 shard routing"
    );
    assert_eq!(
        q2_shard,
        harness
            .node(2)
            .unwrap()
            .compute_shard_id("ha_join", "a2", Some("q2"))
            .unwrap()
    );

    // 4. 3-node has_child results match the single-node result exactly.
    let cluster_result = has_child_search(primary_addr).await;
    assert_eq!(hit_id_set(&cluster_result), single_ids);
    assert_eq!(
        cluster_result["hits"]["total"]["value"],
        single_result["hits"]["total"]["value"]
    );

    // Both data nodes have the replicated copy before failover.
    for node in harness.data_nodes() {
        // The copy arrives on the replica on its own: wait until it holds all documents.
        let resp = tokio::time::timeout(Duration::from_secs(60), async {
            loop {
                let resp = http_request(node.http_addr(), "GET", "/ha_join/_count", "")
                    .await
                    .expect("count on data node");
                if resp.status != 200 || resp.json().unwrap()["count"] == json!(4) {
                    break resp;
                }
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .unwrap_or_else(|_| panic!("data node {} missing replica docs", node.node_id));
        assert_eq!(resp.status, 200, "{}", resp.body);
        assert_eq!(resp.json().unwrap()["count"], json!(4));
    }

    // 5. Kill one data node: surviving data node + tiebreaker keep quorum (2/3 majority).
    let killed_id = data_nodes[0];
    harness
        .kill_node(killed_id)
        .await
        .expect("shutdown killed data node");
    assert!(!harness.node(killed_id).unwrap().is_alive());
    assert_eq!(harness.alive_count(), 2);
    assert!(tiebreaker.is_alive());

    let survivor = harness
        .data_nodes()
        .into_iter()
        .find(|n| n.is_alive())
        .expect("surviving data node");
    let survivor_addr = survivor.http_addr();

    // Election/leader observation automatically recovers on the surviving quorum.
    let observed_leader = harness
        .wait_for_leader_after_failover(Duration::from_secs(60))
        .await
        .expect("quorum elects/retains a leader after data node failure");
    assert!(harness.is_node_alive(observed_leader));

    // 6. Zero data loss: all indexed docs and has_child results remain on the survivor.
    let count_after = http_request(survivor_addr, "GET", "/ha_join/_count", "")
        .await
        .expect("count after failover");
    assert_eq!(count_after.status, 200, "{}", count_after.body);
    assert_eq!(count_after.json().unwrap()["count"], json!(4));
    for id in ["q1", "q2", "a1", "a2"] {
        let get = http_request(survivor_addr, "GET", &format!("/ha_join/_doc/{id}"), "")
            .await
            .expect("get after failover");
        assert_eq!(
            get.status, 200,
            "doc {id} lost after failover: {}",
            get.body
        );
    }
    let after_failover = has_child_search(survivor_addr).await;
    assert_eq!(hit_id_set(&after_failover), single_ids);

    // 7. Zero downtime writes: new parent + child docs accepted immediately on survivor.
    put_doc(
        survivor_addr,
        "ha_join",
        "q3",
        "q3",
        r#"{"relation":"question","title":"failover parent","tag":"parent-c"}"#,
    )
    .await;
    put_doc(
        survivor_addr,
        "ha_join",
        "a3",
        "q3",
        r#"{"relation":{"name":"answer","parent":"q3"},"tag":"yes"}"#,
    )
    .await;
    let refresh = http_request(survivor_addr, "POST", "/ha_join/_refresh", "")
        .await
        .expect("refresh after failover");
    assert_eq!(refresh.status, 200, "{}", refresh.body);

    let post_failover_search = has_child_search(survivor_addr).await;
    assert_eq!(
        hit_id_set(&post_failover_search),
        vec!["q1".to_owned(), "q3".to_owned()]
    );
    let total_after = http_request(survivor_addr, "GET", "/ha_join/_count", "")
        .await
        .expect("count after new writes");
    assert_eq!(total_after.json().unwrap()["count"], json!(6));

    // Tiebreaker continues to hold zero data shards throughout.
    assert!(!tiebreaker.holds_data_shards());
    assert!(tiebreaker.engine().is_none());

    single.shutdown().await.expect("shutdown single");
    harness.shutdown().await.expect("shutdown cluster");
}
