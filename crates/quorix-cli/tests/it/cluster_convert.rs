//! Three-node cluster test for in-place shard conversion: writes documents, checks the
//! `_convert_shards` REST gate (and runs live conversion when `SPLIT_INDICES_ENABLED` is on),
//! converts each node's flushed copy on disk, and counts every acknowledged document across
//! shards `0..3` on every node.

use quorix_cli::split_files::{
    DiskShardLayout, LayoutAction, SplitOptions, inspect_index_layout, reconcile_disk_layout,
    split_shard_files,
};
use quorix_cli::stripe_shard_dir;
use quorix_common::{SPLIT_INDICES_ENABLED, ShardKey};

use super::cluster_support::{Cluster, wait_for};

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn three_node_cluster_writes_converts_and_counts_every_acked_document() {
    let mut cluster = Cluster::start("convert").await;
    let create_body = r#"{"settings":{"number_of_shards":3,"number_of_replicas":2}}"#;
    let created = cluster.http("a", "PUT", "/conv", create_body).await;
    assert_eq!(created.status, 200, "{}", created.body);
    let _primary = cluster.wait_in_sync("conv", 3).await;

    let mut acked: Vec<String> = Vec::new();
    for n in 0..30u32 {
        let id = format!("doc-{n}");
        let body = format!(r#"{{"n":{n}}}"#);
        let ok = cluster.put("a", "conv", &id, &body).await;
        assert!(ok, "write [{id}] should be acknowledged");
        acked.push(id);
    }

    let (uuid, _) = cluster.allocation("a", "conv").expect("conv allocation");
    let meta = cluster
        .node("a")
        .cluster_core()
        .expect("core")
        .state()
        .index_by_uuid(&uuid)
        .expect("meta")
        .clone();

    let conv = cluster
        .http(
            "a",
            "POST",
            "/conv/_convert_shards?wait_for_completion=true",
            "",
        )
        .await;
    if !SPLIT_INDICES_ENABLED {
        assert_eq!(
            conv.status, 400,
            "expected 400 while disabled: {}",
            conv.body
        );
    } else {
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
        return;
    }

    // While `SPLIT_INDICES_ENABLED` is false, flush and verify that converting every node's
    // closed unit-0 copy in place preserves every acknowledged document exactly once.
    for name in ["a", "b", "c"] {
        cluster
            .node(name)
            .engine()
            .expect("engine")
            .flush_index("conv")
            .expect("flush");
    }
    let math = meta.shard_math();
    let expected = acked.len() as u64;
    for name in ["a", "b", "c"] {
        cluster.stop(name).await;
        let data_dir = cluster.dir.0.join(name);
        let shard0 = stripe_shard_dir(&[data_dir], "conv", ShardKey::whole(uuid));
        let index_dir = shard0.parent().expect("index dir").to_path_buf();
        assert_eq!(
            inspect_index_layout(&index_dir).expect("inspect before"),
            DiskShardLayout::Whole
        );
        let report = split_shard_files(
            &shard0,
            SplitOptions {
                number_of_shards: 3,
                math,
                source_closed: true,
                expected_uuid: Some(uuid),
            },
        )
        .expect("split copy");
        assert_eq!(report.number_of_shards, 3);
        let total: u64 = report.shard_live_docs.iter().sum();
        assert_eq!(total, expected, "node {name} lost or duplicated docs");
        assert_eq!(
            inspect_index_layout(&index_dir).expect("inspect after"),
            DiskShardLayout::Split {
                recorded_shards: Some(3),
                highest_shard: 2
            }
        );
        // State is still whole, so startup must fail closed instead of reading shard 0 only.
        assert_eq!(
            reconcile_disk_layout(
                inspect_index_layout(&index_dir).expect("inspect"),
                &meta,
                &cluster.id(name)
            ),
            LayoutAction::RefuseSplitOnWhole
        );
    }
    cluster.shutdown().await;
}
