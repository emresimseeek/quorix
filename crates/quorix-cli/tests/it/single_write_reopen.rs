//! A client that writes single documents gets its shard back after a failed log, as a `_bulk`
//! client does.

use std::fs::File;
use std::io;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::Duration;

use quorix_cli::{NodeConfig, QuorixNode, http_request};
use quorix_common::durability::{Observer, observe};

use crate::cluster_support::{TempDir, WAIT};

struct Disk {
    data: PathBuf,
    /// Syncs of log files of a shard still to fail: two close a log, the frame's and that of its
    /// removal.
    failing: AtomicU32,
}

fn is_shard_log(dir: &Path, inode: u64) -> bool {
    std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .any(|entry| {
            let path = entry.path();
            if path.is_dir() {
                return path.file_name().is_some_and(|name| name != "_state")
                    && is_shard_log(&path, inode);
            }
            path.extension().is_some_and(|ext| ext == "qwal")
                && path.metadata().is_ok_and(|meta| meta.ino() == inode)
        })
}

impl Observer for Disk {
    fn file_sync(&self, file: &File) -> io::Result<()> {
        if self.failing.load(Ordering::Acquire) > 0
            && is_shard_log(&self.data, file.metadata()?.ino())
        {
            self.failing.fetch_sub(1, Ordering::AcqRel);
            return Err(io::Error::from_raw_os_error(5));
        }
        file.sync_all()
    }

    fn dir_sync(&self, dir: &Path) -> io::Result<()> {
        File::open(dir)?.sync_all()
    }

    fn wal_segment_bytes(&self) -> u64 {
        16 * 1024
    }
}

async fn send(node: &QuorixNode, method: &str, path: &str, body: &str) -> u16 {
    tokio::time::timeout(WAIT, http_request(node.local_addr(), method, path, body))
        .await
        .expect("no answer")
        .expect("request")
        .status
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn single_writes_go_on_after_a_failed_log() {
    let dir = TempDir::new("single-write-reopen");
    let data = dir.0.canonicalize().expect("dir").join("data");
    std::fs::create_dir_all(&data).expect("data");
    let disk = Arc::new(Disk {
        data: data.clone(),
        failing: AtomicU32::new(0),
    });
    observe(Some(Arc::clone(&disk) as Arc<dyn Observer>));
    let node = QuorixNode::start(NodeConfig {
        path_data: vec![data],
        network_host: "127.0.0.1".to_owned(),
        http_port: 0,
        disk_watermarks: quorix_cli::DiskWatermarks::disabled_for_tests(),
        ..NodeConfig::default()
    })
    .await
    .expect("start");
    let body = r#"{"settings":{"number_of_replicas":0}}"#;
    assert_eq!(send(&node, "PUT", "/t", body).await, 200);
    let doc = r#"{"v":1}"#;
    assert_eq!(send(&node, "PUT", "/t/_doc/kept", doc).await, 201);

    // One failed sync: the frame is removed again and the log goes on, so does the shard.
    disk.failing.store(1, Ordering::Release);
    assert_eq!(send(&node, "PUT", "/t/_doc/refused", doc).await, 500);
    assert_eq!(send(&node, "PUT", "/t/_doc/next", doc).await, 201);

    // Once by an index request and once by a delete: nothing but these writes reaches the shard.
    for (method, path, sent) in [("PUT", "/t/_doc/lost", doc), ("DELETE", "/t/_doc/kept", "")] {
        disk.failing.store(2, Ordering::Release);
        assert_eq!(send(&node, method, path, sent).await, 503);
        let deadline = tokio::time::Instant::now() + WAIT;
        while send(&node, "PUT", "/t/_doc/after", doc).await >= 300 {
            assert!(
                tokio::time::Instant::now() < deadline,
                "the shard stays closed after a failed {method}"
            );
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    }
    assert_eq!(send(&node, "GET", "/t/_doc/kept", "").await, 200);
    node.shutdown_gracefully(Duration::from_secs(5))
        .await
        .expect("stop");
    observe(None);
}
