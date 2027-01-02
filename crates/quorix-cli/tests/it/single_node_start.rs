//! Single-node startup, lock, permission, disk-full, scale, and shutdown-during-merge tests.

#![deny(unsafe_code)]
#![cfg(not(miri))]

use std::fs::File;
use std::io;
use std::os::unix::fs::{MetadataExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

use quorix_cli::{NodeConfig, QuorixNode, http_request};
use quorix_common::durability::{Observer, observe};
use serde_json::Value;

use crate::cluster_support::{TempDir, addr, stop};
use crate::server_process;

fn config(data: PathBuf) -> NodeConfig {
    NodeConfig {
        node_name: "one".to_owned(),
        http_port: 0,
        transport_port: 0,
        transport_control_port: 0,
        path_data: vec![data],
        disk_watermarks: quorix_cli::DiskWatermarks::disabled_for_tests(),
        ..NodeConfig::default()
    }
}

async fn call(node: &QuorixNode, method: &str, path: &str, body: &str) -> (u16, Value) {
    let reply = http_request(addr(node), method, path, body)
        .await
        .expect("http request");
    let json = reply.json().unwrap_or(Value::String(reply.body));
    (reply.status, json)
}

fn is_root() -> bool {
    Command::new("id")
        .arg("-u")
        .output()
        .ok()
        .is_some_and(|out| String::from_utf8_lossy(&out.stdout).trim() == "0")
}

struct RestoreMode {
    path: PathBuf,
    mode: u32,
}

impl Drop for RestoreMode {
    fn drop(&mut self) {
        let _ = std::fs::set_permissions(&self.path, std::fs::Permissions::from_mode(self.mode));
    }
}

struct ResetObserver;

impl Drop for ResetObserver {
    fn drop(&mut self) {
        observe(None);
    }
}

fn write_config(dir: &Path, data: &Path) -> PathBuf {
    let cfg = dir.join("quorix.yml");
    std::fs::write(
        &cfg,
        format!(
            "cluster.name: single-start\n\
             node.name: one\n\
             network.host: 127.0.0.1\n\
             path.data: {}\n\
             plugins.security.disabled: true\n{}",
            data.display(),
            quorix_cli::config::TEST_DISK_WATERMARKS_YML
        ),
    )
    .expect("write config");
    cfg
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn second_process_is_refused_and_stale_lock_after_sigkill_starts() {
    let dir = TempDir::new("single-lock");
    let data = dir.0.join("data");
    let cfg = write_config(&dir.0, &data);

    let (mut first, port1) = server_process::start(&cfg);
    let addr1 = std::net::SocketAddr::from(([127, 0, 0, 1], port1));
    let put = http_request(addr1, "PUT", "/t/_doc/1?refresh=true", r#"{"kept":true}"#)
        .await
        .expect("put doc");
    assert_eq!(put.status, 201, "{}", put.body);
    let flush = http_request(addr1, "POST", "/t/_flush", "")
        .await
        .expect("flush");
    assert_eq!(flush.status, 200, "{}", flush.body);

    let second = Command::new(env!("CARGO_BIN_EXE_quorix"))
        .arg("-c")
        .arg(&cfg)
        .output()
        .expect("spawn second quorix");
    assert!(
        !second.status.success(),
        "second process on same path.data must fail"
    );
    let stderr = String::from_utf8_lossy(&second.stderr);
    assert!(
        stderr.contains("in use by another quorix process"),
        "unexpected stderr: {stderr}"
    );

    // Simulate a killed container leaving `node.lock` behind on the PVC.
    let _ = first.kill();
    let _ = first.wait();
    let lock_path = data.join("nodes/0/node.lock");
    assert!(
        lock_path.exists(),
        "node.lock remains on disk after SIGKILL"
    );

    let (mut third, port3) = server_process::start(&cfg);
    let addr3 = std::net::SocketAddr::from(([127, 0, 0, 1], port3));
    let got = http_request(addr3, "GET", "/t/_doc/1", "")
        .await
        .expect("get doc after stale lock restart");
    assert_eq!(got.status, 200, "{}", got.body);
    assert_eq!(got.json().expect("json")["found"], true, "{}", got.body);
    let _ = third.kill();
    let _ = third.wait();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn unwritable_data_dir_or_metadata_file_refuses_start() {
    if is_root() {
        return;
    }

    // Read-only data directory on first start.
    let ro_dir = TempDir::new("single-ro-dir");
    let data_ro = ro_dir.0.join("data");
    std::fs::create_dir_all(&data_ro).expect("create ro data dir");
    std::fs::set_permissions(&data_ro, std::fs::Permissions::from_mode(0o555)).expect("chmod 555");
    let _restore_dir = RestoreMode {
        path: data_ro.clone(),
        mode: 0o755,
    };
    let err = match QuorixNode::start(config(data_ro)).await {
        Ok(_) => panic!("read-only data dir must refuse start"),
        Err(err) => err,
    };
    assert!(
        err.to_string().to_ascii_lowercase().contains("permission")
            || err.to_string().contains("failed to"),
        "{err}"
    );
    drop(_restore_dir);

    // Read-only `metadata.qwal` on restart leaves its bytes untouched.
    let dir = TempDir::new("single-ro-meta");
    let data = dir.0.join("data");
    let node = QuorixNode::start(config(data.clone()))
        .await
        .expect("start");
    assert_eq!(
        call(&node, "PUT", "/t/_doc/1?refresh=true", r#"{"v":1}"#)
            .await
            .0,
        201
    );
    assert_eq!(call(&node, "POST", "/t/_flush", "").await.0, 200);
    stop(node).await;

    let meta_path = data.join("nodes/0/_state/metadata.qwal");
    let before = std::fs::read(&meta_path).expect("read metadata.qwal");
    std::fs::set_permissions(&meta_path, std::fs::Permissions::from_mode(0o444))
        .expect("chmod 444");
    let _restore_meta = RestoreMode {
        path: meta_path.clone(),
        mode: 0o600,
    };
    assert!(
        QuorixNode::start(config(data.clone())).await.is_err(),
        "read-only metadata.qwal must refuse start"
    );
    assert_eq!(
        std::fs::read(&meta_path).expect("read metadata.qwal after failure"),
        before,
        "failed start must not alter metadata.qwal"
    );
    drop(_restore_meta);

    let node = QuorixNode::start(config(data))
        .await
        .expect("restart after chmod 600");
    let (status, doc) = call(&node, "GET", "/t/_doc/1", "").await;
    assert_eq!(status, 200, "{doc}");
    assert_eq!(doc["found"], true, "{doc}");
    stop(node).await;
}

struct MetadataEnospcObserver {
    meta_inode: u64,
    fail: AtomicBool,
}

impl Observer for MetadataEnospcObserver {
    fn file_sync(&self, file: &File) -> io::Result<()> {
        if self.fail.load(Ordering::Acquire) && file.metadata()?.ino() == self.meta_inode {
            return Err(io::Error::from_raw_os_error(28));
        }
        file.sync_all()
    }

    fn dir_sync(&self, dir: &Path) -> io::Result<()> {
        File::open(dir)?.sync_all()
    }

    fn wal_segment_bytes(&self) -> u64 {
        quorix_cli::DEFAULT_WAL_SEGMENT_BYTES
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn enospc_during_start_preserves_data_and_recovers_once_space_returns() {
    let dir = TempDir::new("single-enospc-start");
    let data = dir.0.join("data");
    let node = QuorixNode::start(config(data.clone()))
        .await
        .expect("start");
    let settings = r#"{"settings":{"index.number_of_replicas":0}}"#;
    assert_eq!(call(&node, "PUT", "/t", settings).await.0, 200);
    assert_eq!(
        call(&node, "PUT", "/t/_doc/1?refresh=true", r#"{"ok":true}"#)
            .await
            .0,
        201
    );
    assert_eq!(call(&node, "POST", "/t/_flush", "").await.0, 200);
    stop(node).await;

    let meta_path = data.join("nodes/0/_state/metadata.qwal");
    let before = std::fs::read(&meta_path).expect("read metadata.qwal");
    let meta_inode = std::fs::metadata(&meta_path).expect("stat").ino();
    let observer = Arc::new(MetadataEnospcObserver {
        meta_inode,
        fail: AtomicBool::new(true),
    });
    observe(Some(Arc::clone(&observer) as Arc<dyn Observer>));
    let _reset = ResetObserver;

    let err = match QuorixNode::start(config(data.clone())).await {
        Ok(_) => panic!("ENOSPC on metadata.qwal sync must fail start cleanly"),
        Err(err) => err,
    };
    assert!(
        err.to_string().contains("No space left") || err.to_string().contains("os error 28"),
        "{err}"
    );
    assert_eq!(
        std::fs::read(&meta_path).expect("read metadata.qwal after ENOSPC"),
        before,
        "partial metadata WAL append must be rolled back on ENOSPC"
    );

    observer.fail.store(false, Ordering::Release);
    observe(None);

    let node = QuorixNode::start(config(data))
        .await
        .expect("start after space returns");
    let (_, health) = call(&node, "GET", "/_cluster/health", "").await;
    assert_eq!(health["status"], "green", "{health}");
    let (status, doc) = call(&node, "GET", "/t/_doc/1", "").await;
    assert_eq!(status, 200, "{doc}");
    assert_eq!(doc["found"], true, "{doc}");
    stop(node).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn fifty_indices_recover_before_serving_and_report_green() {
    let dir = TempDir::new("single-50-indices");
    let data = dir.0.join("data");
    let node = QuorixNode::start(config(data.clone()))
        .await
        .expect("start");
    let settings = r#"{"settings":{"index.number_of_replicas":0}}"#;
    for i in 0..50usize {
        let (status, body) = call(&node, "PUT", &format!("/idx-{i:02}"), settings).await;
        assert_eq!(status, 200, "create idx-{i:02}: {body}");
        let path = format!("/idx-{i:02}/_doc/1?refresh=true");
        let (status, body) = call(&node, "PUT", &path, r#"{"n":1}"#).await;
        assert_eq!(status, 201, "idx-{i:02}: {body}");
    }
    stop(node).await;

    let node = QuorixNode::start(config(data)).await.expect("restart");
    let ready = http_request(addr(&node), "GET", "/_quorix/ready", "")
        .await
        .expect("ready");
    assert_eq!(ready.status, 200, "{}", ready.body);
    let (_, health) = call(&node, "GET", "/_cluster/health", "").await;
    assert_eq!(health["status"], "green", "{health}");
    assert_eq!(health["active_primary_shards"], 50, "{health}");
    for i in [0usize, 24, 49] {
        let (status, doc) = call(&node, "GET", &format!("/idx-{i:02}/_doc/1"), "").await;
        assert_eq!(status, 200, "idx-{i:02}: {doc}");
        assert_eq!(doc["found"], true, "idx-{i:02}: {doc}");
    }
    stop(node).await;
}

fn on_merge_thread() -> bool {
    std::thread::current()
        .name()
        .is_some_and(|name| name.starts_with("quorix-compact"))
}

struct MergeHoldObserver {
    hold_next_merge: AtomicBool,
    entered: tokio::sync::watch::Sender<bool>,
    release: Arc<(Mutex<bool>, Condvar)>,
}

impl Observer for MergeHoldObserver {
    fn file_sync(&self, file: &File) -> io::Result<()> {
        if on_merge_thread() && self.hold_next_merge.swap(false, Ordering::AcqRel) {
            let _ = self.entered.send(true);
            let (lock, cv) = &*self.release;
            let mut go = lock.lock().unwrap_or_else(|p| p.into_inner());
            while !*go {
                go = cv.wait(go).unwrap_or_else(|p| p.into_inner());
            }
        }
        file.sync_all()
    }

    fn dir_sync(&self, dir: &Path) -> io::Result<()> {
        File::open(dir)?.sync_all()
    }

    fn wal_segment_bytes(&self) -> u64 {
        quorix_cli::DEFAULT_WAL_SEGMENT_BYTES
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn graceful_shutdown_during_held_merge_keeps_all_docs() {
    let dir = TempDir::new("single-shutdown-merge");
    let data = dir.0.join("data");
    let (entered_tx, mut entered_rx) = tokio::sync::watch::channel(false);
    let release = Arc::new((Mutex::new(false), Condvar::new()));
    let observer = Arc::new(MergeHoldObserver {
        hold_next_merge: AtomicBool::new(true),
        entered: entered_tx,
        release: Arc::clone(&release),
    });
    observe(Some(Arc::clone(&observer) as Arc<dyn Observer>));
    let _reset = ResetObserver;

    let node = QuorixNode::start(config(data.clone()))
        .await
        .expect("start");
    let settings = r#"{"settings":{"index.number_of_replicas":0,"index.refresh_interval":"-1"}}"#;
    assert_eq!(call(&node, "PUT", "/m", settings).await.0, 200);
    // Flush single-doc segments until a background compaction thread reaches `file_sync`.
    let mut written = 0u32;
    for i in 1..=20u32 {
        assert_eq!(
            call(&node, "PUT", &format!("/m/_doc/{i}"), r#"{"k":"v"}"#)
                .await
                .0,
            201
        );
        written = i;
        assert_eq!(call(&node, "POST", "/m/_flush", "").await.0, 200);
        if *entered_rx.borrow() {
            break;
        }
        tokio::task::yield_now().await;
    }
    if !*entered_rx.borrow() {
        tokio::time::timeout(Duration::from_secs(10), entered_rx.wait_for(|v| *v))
            .await
            .expect("background merge must enter file_sync")
            .expect("watch open");
    }

    // Shutdown must cancel the merge and finish cleanly without waiting on the held sync.
    node.shutdown_gracefully(Duration::from_secs(5))
        .await
        .expect("graceful shutdown during held merge");
    {
        let (lock, cv) = &*release;
        *lock.lock().unwrap_or_else(|p| p.into_inner()) = true;
        cv.notify_all();
    }
    observe(None);

    let node = QuorixNode::start(config(data)).await.expect("restart");
    let (_, health) = call(&node, "GET", "/_cluster/health/m", "").await;
    assert_eq!(health["status"], "green", "{health}");
    assert_eq!(call(&node, "POST", "/m/_refresh", "").await.0, 200);
    let (_, count) = call(&node, "GET", "/m/_count", "").await;
    assert_eq!(count["count"], written, "{count}");
    stop(node).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_watermarks_do_not_block_on_a_nearly_full_disk() {
    let dir = TempDir::new("single-test-watermarks");
    let node = QuorixNode::start(config(dir.0.join("data")))
        .await
        .expect("start");
    node.set_disk_probe(Arc::new(|| {
        let total = 100u64 << 30;
        // 99% used: past default 85%/90%/95% thresholds, well above the 1b test watermark.
        Some(vec![quorix_common::VolumeDiskSpace {
            device_id: 1,
            total_bytes: total,
            available_bytes: 1u64 << 30,
        }])
    }));
    node.check_disk_watermarks_now().await;

    let (status, body) = call(&node, "PUT", "/events", "").await;
    assert_eq!(status, 200, "create index must not be blocked: {body}");
    let (status, body) = call(&node, "PUT", "/events/_doc/1", r#"{"ok":true}"#).await;
    assert_eq!(status, 201, "write must not be blocked: {body}");
    stop(node).await;
}
