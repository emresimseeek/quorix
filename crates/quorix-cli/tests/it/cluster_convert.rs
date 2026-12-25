//! Three-node cluster test for in-place shard conversion: creates a legacy whole 3-shard index,
//! writes documents, runs `POST /conv/_convert_shards?wait_for_completion=true`, and counts every
//! acknowledged document across shards `0..3` on every node.

use quorix_common::{
    ClusterStateDelta, IndexMapping, IndexSettings, IndexUuid, SPLIT_INDICES_ENABLED,
};

use super::cluster_support::{Cluster, wait_for};

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn three_node_cluster_writes_converts_and_counts_every_acked_document() {
    const { assert!(SPLIT_INDICES_ENABLED, "split indices must be enabled") };
    let cluster = Cluster::start("convert").await;

    // Commit a legacy whole 3-shard index directly so conversion exercises a pre-upgrade index.
    let uuid = IndexUuid::from_bytes([0xC0; 16]);
    cluster
        .node("a")
        .engine()
        .expect("engine")
        .metadata_store()
        .apply_delta_sync(ClusterStateDelta::CreateIndex {
            uuid,
            name: "conv".to_owned(),
            settings: IndexSettings::new(3, 2),
            mapping: IndexMapping::default(),
            shards: Vec::new(),
            primary_terms: Vec::new(),
        })
        .expect("create legacy whole index");
    let _primary = cluster.wait_in_sync("conv", 3).await;
    assert!(
        !cluster
            .node("a")
            .cluster_core()
            .expect("core")
            .state()
            .index_by_uuid(&uuid)
            .expect("meta")
            .is_split(),
        "pre-conversion index must start as a whole unit"
    );

    let mut acked: Vec<String> = Vec::new();
    for n in 0..30u32 {
        let id = format!("doc-{n}");
        let body = format!(r#"{{"n":{n}}}"#);
        let ok = cluster.put("a", "conv", &id, &body).await;
        assert!(ok, "write [{id}] should be acknowledged");
        acked.push(id);
    }

    let conv = cluster
        .http(
            "a",
            "POST",
            "/conv/_convert_shards?wait_for_completion=true",
            "",
        )
        .await;
    assert_eq!(conv.status, 200, "{}", conv.body);
    assert!(conv.body.contains("\"acknowledged\":true"), "{}", conv.body);
    assert!(conv.body.contains("\"index\":\"conv\""), "{}", conv.body);
    wait_for("conv split and settled on every node", || async {
        cluster.alive().iter().all(|name| {
            cluster
                .node(name)
                .cluster_core()
                .expect("core")
                .state()
                .index_by_uuid(&uuid)
                .is_some_and(|m| {
                    m.is_split()
                        && m.unit_count() == 3
                        && m.unit_allocations().all(|(_, a)| !a.is_converting())
                })
        })
    })
    .await;
    let seen = cluster.assert_copies_equal(&["a", "b", "c"], "conv", &acked);
    assert_eq!(seen, acked.len());
    cluster.shutdown().await;
}
