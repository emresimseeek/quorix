//! The disk watermarks of a node without a cluster (#247), with fake volume readings.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use quorix_cli::{NodeConfig, QuorixNode, http_request};
use quorix_common::VolumeDiskSpace;

struct TempDir(std::path::PathBuf);

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

async fn send(node: &QuorixNode, method: &str, path: &str, body: &str) -> (u16, String) {
    let reply = http_request(node.local_addr(), method, path, body)
        .await
        .expect("http");
    (reply.status, reply.body)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_node_alone_blocks_writes_at_flood_stage_and_releases_below_high() {
    let dir = TempDir(
        std::env::temp_dir().join(format!("quorix-single-watermarks-{}", std::process::id())),
    );
    let _ = std::fs::remove_dir_all(&dir.0);
    let node = QuorixNode::start(NodeConfig {
        path_data: vec![dir.0.clone()],
        network_host: "127.0.0.1".to_owned(),
        http_port: 0,
        ..NodeConfig::default()
    })
    .await
    .expect("start node");
    let used = Arc::new(AtomicU64::new(10));
    let probed = Arc::clone(&used);
    node.set_disk_probe(Arc::new(move || {
        let total = 100u64 << 30;
        Some(vec![VolumeDiskSpace {
            device_id: 1,
            total_bytes: total,
            available_bytes: total * (100 - probed.load(Ordering::Acquire)) / 100,
        }])
    }));
    let check = async |percent: u64| {
        used.store(percent, Ordering::Release);
        node.check_disk_watermarks_now().await;
    };

    // The node checks its real disk as soon as it runs. A round of our own behind it takes back
    // what a full disk of this machine has blocked.
    check(10).await;
    let (status, body) = send(&node, "PUT", "/events", "").await;
    assert_eq!(status, 200, "{body}");
    check(96).await;
    let (status, body) = send(&node, "PUT", "/events/_doc/1", r#"{"k":1}"#).await;
    assert_eq!(status, 429, "{body}");
    assert!(body.contains("cluster_block_exception"), "{body}");
    // At or above high on the only data node, no index is created either.
    let (status, body) = send(&node, "PUT", "/more", "").await;
    assert_eq!(status, 403, "{body}");
    assert!(body.contains("index_create_block_exception"), "{body}");

    // Between high and flood stage the block stays.
    check(92).await;
    let (status, body) = send(&node, "PUT", "/events/_doc/1", r#"{"k":1}"#).await;
    assert_eq!(status, 429, "{body}");

    check(80).await;
    let (status, body) = send(&node, "PUT", "/events/_doc/1", r#"{"k":1}"#).await;
    assert_eq!(status, 201, "{body}");
    let (status, body) = send(&node, "PUT", "/more", "").await;
    assert_eq!(status, 200, "{body}");

    // Turning the check off takes the block back.
    check(96).await;
    let (status, body) = send(
        &node,
        "PUT",
        "/_cluster/settings",
        r#"{"persistent":{"cluster.routing.allocation.disk.threshold_enabled":false}}"#,
    )
    .await;
    assert_eq!(status, 200, "{body}");
    check(96).await;
    let (status, body) = send(&node, "PUT", "/events/_doc/2", r#"{"k":2}"#).await;
    assert_eq!(status, 201, "{body}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_configuration_gives_the_watermarks_until_a_setting_replaces_them() {
    let dir = TempDir(std::env::temp_dir().join(format!(
        "quorix-single-watermarks-configured-{}",
        std::process::id()
    )));
    let _ = std::fs::remove_dir_all(&dir.0);
    let config = |flood: &str| {
        let mut config = NodeConfig {
            path_data: vec![dir.0.clone()],
            network_host: "127.0.0.1".to_owned(),
            http_port: 0,
            ..NodeConfig::default()
        };
        config.disk_watermarks.low = "70%".to_owned();
        config.disk_watermarks.high = "75%".to_owned();
        config.disk_watermarks.flood_stage = flood.to_owned();
        config
    };
    for wrong in ["much", "50%", "10gb"] {
        assert!(
            QuorixNode::start(config(wrong)).await.is_err(),
            "flood stage [{wrong}] is refused"
        );
    }
    let node = QuorixNode::start(config("80%")).await.expect("start node");
    let used = Arc::new(AtomicU64::new(10));
    let probed = Arc::clone(&used);
    node.set_disk_probe(Arc::new(move || {
        let total = 100u64 << 30;
        Some(vec![VolumeDiskSpace {
            device_id: 1,
            total_bytes: total,
            available_bytes: total * (100 - probed.load(Ordering::Acquire)) / 100,
        }])
    }));
    // As above: first take back what the real disk has blocked.
    node.check_disk_watermarks_now().await;

    let (status, body) = send(&node, "PUT", "/events", "").await;
    assert_eq!(status, 200, "{body}");
    used.store(82, Ordering::Release);
    node.check_disk_watermarks_now().await;
    let (status, body) = send(&node, "PUT", "/events/_doc/1", r#"{"k":1}"#).await;
    assert_eq!(status, 429, "{body}");

    let (status, body) = send(
        &node,
        "PUT",
        "/_cluster/settings",
        r#"{"persistent":{"cluster.routing.allocation.disk.watermark.high":"85%","cluster.routing.allocation.disk.watermark.flood_stage":"90%"}}"#,
    )
    .await;
    assert_eq!(status, 200, "{body}");
    node.check_disk_watermarks_now().await;
    let (status, body) = send(&node, "PUT", "/events/_doc/1", r#"{"k":1}"#).await;
    assert_eq!(status, 201, "{body}");
}
