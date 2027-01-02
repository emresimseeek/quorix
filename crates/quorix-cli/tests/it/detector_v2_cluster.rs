//! Real-node integration tests for #172 v2:
//! - (a) single node, 60 windows, real `kill -9` of child process between windows, restart on same
//!   disk directory, proving checkpoint reuse and exact clean-run parity.
//! - (b) three nodes, real `kill -9` of cluster manager child process, next manager continues
//!   with learned models and no duplicate results.
//! - (c) sweep right after cluster manager change before plugin state is applied deletes nothing
//!   live.

#![cfg(any(feature = "all-plugins", feature = "plugin-ad"))]

use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Write};
use std::net::SocketAddr;
use std::path::PathBuf;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::Arc;
use std::time::Duration;

use quorix_cli::config::FollowerCheckConfig;
use quorix_cli::{NodeConfig, QuorixNode, http_request};
use quorix_http::job_runner::run_jobs_once;
use serde_json::{Value, json};

use crate::cluster_support::{
    Cluster, Ports, TempDir, addr, config_with_roles, formed, reserved_port, seed_of, stop,
    wait_for,
};

const MINUTE: u64 = 60_000;
const DAY_MS: u64 = 24 * 60 * 60 * 1000;
const RESULT_INDEX: &str = ".opendistro-anomaly-results";
const CHECKPOINT_INDEX: &str = ".opendistro-anomaly-checkpoints";
const DETECTOR_ID: &str = "det-v2";

struct KillGuard(Child);

impl Drop for KillGuard {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

struct ChildHandle {
    guard: KillGuard,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    http_addr: SocketAddr,
}

impl ChildHandle {
    fn spawn(
        name: &str,
        data_dir: PathBuf,
        ports: Ports,
        seeds: &[String],
        initial_cms: &[&str],
    ) -> Self {
        let exe = std::env::current_exe().expect("current_exe");
        let mut cmd = Command::new(exe);
        cmd.args([
            "--exact",
            "detector_v2_cluster::ad_v2_child_node_helper",
            "--nocapture",
        ])
        .env("QUORIX_AD_CHILD_NAME", name)
        .env("QUORIX_AD_CHILD_DATA", &data_dir)
        .env("QUORIX_AD_CHILD_DATA_PORT", ports.data.to_string())
        .env("QUORIX_AD_CHILD_CTRL_PORT", ports.control.to_string())
        .env("QUORIX_AD_CHILD_SEEDS", seeds.join(","))
        .env("QUORIX_AD_CHILD_CMS", initial_cms.join(","))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit());
        let mut child = cmd.spawn().expect("spawn child node");
        let stdin = child.stdin.take().expect("child stdin");
        let mut stdout = BufReader::new(child.stdout.take().expect("child stdout"));
        let guard = KillGuard(child);
        let mut line = String::new();
        loop {
            line.clear();
            let n = stdout.read_line(&mut line).expect("read READY");
            assert!(n > 0, "child exited before READY");
            if let Some(port_str) = line.trim().strip_prefix("READY ") {
                let port: u16 = port_str.parse().expect("child http port");
                return Self {
                    guard,
                    stdin,
                    stdout,
                    http_addr: format!("127.0.0.1:{port}").parse().expect("addr"),
                };
            }
        }
    }

    fn cmd_raw(&mut self, command: &str) -> String {
        writeln!(self.stdin, "{command}").expect("write child cmd");
        self.stdin.flush().expect("flush child stdin");
        let mut line = String::new();
        loop {
            line.clear();
            let n = self.stdout.read_line(&mut line).expect("read child reply");
            assert!(n > 0, "child closed stdout during '{command}'");
            let trimmed = line.trim();
            if trimmed == "OK"
                || trimmed.starts_with("OK ")
                || trimmed.starts_with("PENDING ")
                || trimmed.starts_with("SKIPPED ")
            {
                return trimmed.to_owned();
            }
        }
    }

    fn cmd(&mut self, command: &str) -> String {
        let reply = self.cmd_raw(command);
        assert!(
            reply == "OK" || reply.starts_with("OK "),
            "child command '{command}' did not succeed: {reply}"
        );
        reply.strip_prefix("OK ").unwrap_or("").to_owned()
    }

    fn wait_ready_for_jobs(&mut self) {
        let deadline = std::time::Instant::now() + Duration::from_secs(30);
        loop {
            let reply = self.cmd_raw("READY_JOBS");
            if reply == "OK" {
                return;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "child not ready for jobs before deadline: {reply}"
            );
            std::thread::sleep(Duration::from_millis(50));
        }
    }

    fn kill_9(mut self) {
        let _ = self.guard.0.kill();
        let _ = self.guard.0.wait();
    }
}

fn detector_body() -> Value {
    json!({
        "name": DETECTOR_ID,
        "description": "real-node v2",
        "time_field": "@timestamp",
        "indices": ["metrics"],
        "category_field": ["host"],
        "feature_attributes": [{
            "feature_name": "cpu",
            "feature_enabled": true,
            "aggregation_query": {"cpu": {"avg": {"field": "cpu"}}}
        }],
        "detection_interval": {"period": {"interval": 1, "unit": "Minutes"}},
        "window_delay": {"period": {"interval": 0, "unit": "Minutes"}},
        "shingle_size": 4
    })
}

/// Distinct pattern in windows 0..=19 (older than K=40) vs steady 20..=59, so window 61's score
/// proves whether the checkpoint (covering 0..=59) was actually used instead of replay alone.
fn cpu_for_window(w: u64) -> f64 {
    if w < 20 {
        if w.is_multiple_of(2) { 10.0 } else { 100.0 }
    } else if w < 60 {
        50.0
    } else if w == 60 {
        95.0
    } else {
        50.0 + (w - 60) as f64
    }
}

async fn seed_windows(addr: SocketAddr, anchor: u64, count: u64, replicas: u64) {
    let r = http_request(
        addr,
        "PUT",
        "/metrics",
        &json!({
            "settings": {"number_of_shards": 1, "number_of_replicas": replicas},
            "mappings": {"properties": {
                "@timestamp": {"type": "date"},
                "host": {"type": "keyword"},
                "cpu": {"type": "double"}
            }}
        })
        .to_string(),
    )
    .await
    .expect("create metrics");
    assert_eq!(r.status, 200, "{}", r.body);
    let mut bulk = String::new();
    for w in 0..count {
        let ts = anchor + w * MINUTE + 1_000;
        let cpu = cpu_for_window(w);
        bulk.push_str(&json!({"index": {"_index": "metrics", "_id": format!("w{w}")}}).to_string());
        bulk.push('\n');
        bulk.push_str(&json!({"@timestamp": ts, "host": "h1", "cpu": cpu}).to_string());
        bulk.push('\n');
    }
    let br = http_request(addr, "POST", "/_bulk?refresh=wait_for", &bulk)
        .await
        .expect("bulk metrics");
    assert_eq!(br.status, 200, "{}", br.body);
}

async fn read_ad_state(eng: &Arc<quorix_http::engine::SingleNodeEngine>) -> Value {
    let raw = eng
        .metadata_store()
        .current_state()
        .custom_value("plugin_state", "anomaly-detection")
        .expect("anomaly-detection plugin state")
        .to_owned();
    serde_json::from_str(&raw).expect("ad state json")
}

async fn create_and_start_detector(
    addr: SocketAddr,
    eng: Option<&Arc<quorix_http::engine::SingleNodeEngine>>,
) -> (String, u64) {
    let cr = http_request(
        addr,
        "POST",
        "/_plugins/_anomaly_detection/detectors",
        &detector_body().to_string(),
    )
    .await
    .expect("create detector");
    assert!(cr.status == 200 || cr.status == 201, "{}", cr.body);
    let created: Value = serde_json::from_str(&cr.body).expect("create json");
    let id = created["_id"].as_str().expect("detector id").to_owned();
    let sr = http_request(
        addr,
        "POST",
        &format!("/_plugins/_anomaly_detection/detectors/{id}/_start"),
        "{}",
    )
    .await
    .expect("start detector");
    assert_eq!(sr.status, 200, "{}", sr.body);
    let anchor = if let Some(e) = eng {
        let e_clone = Arc::clone(e);
        tokio::task::spawn_blocking(move || {
            e_clone
                .plugin_registry()
                .persist_all_plugin_state()
                .expect("persist after start");
        })
        .await
        .expect("persist");
        let st = read_ad_state(e).await;
        st["detectors"]
            .as_array()
            .and_then(|arr| arr.iter().find(|d| d["detector_id"].as_str() == Some(&id)))
            .and_then(|d| d["enabled_time_ms"].as_u64())
            .expect("enabled_time_ms")
    } else {
        0
    };
    (id, anchor)
}

async fn fetch_results(addr: SocketAddr) -> (usize, BTreeMap<u64, (f64, f64, f64)>) {
    let _ = http_request(addr, "POST", &format!("/{RESULT_INDEX}/_refresh"), "").await;
    let resp = http_request(
        addr,
        "POST",
        &format!("/{RESULT_INDEX}/_search"),
        &json!({"size": 1000, "query": {"match_all": {}}}).to_string(),
    )
    .await
    .expect("search results");
    assert_eq!(resp.status, 200, "{}", resp.body);
    let val: Value = serde_json::from_str(&resp.body).expect("results json");
    let hits = val["hits"]["hits"].as_array().expect("hits");
    let mut by_end = BTreeMap::new();
    for h in hits {
        let s = &h["_source"];
        let end = s["data_end_time"].as_u64().expect("data_end_time");
        let tuple = (
            s["anomaly_score"].as_f64().unwrap_or(0.0),
            s["anomaly_grade"].as_f64().unwrap_or(0.0),
            s["confidence"].as_f64().unwrap_or(0.0),
        );
        let prev = by_end.insert(end, tuple);
        assert!(prev.is_none(), "duplicate result for data_end_time={end}");
    }
    (hits.len(), by_end)
}

fn single_node_cfg(name: &str, data_dir: PathBuf, ports: Ports) -> NodeConfig {
    NodeConfig {
        cluster_name: "test-cluster".to_owned(),
        node_name: name.to_owned(),
        http_port: 0,
        transport_port: ports.data,
        transport_control_port: ports.control,
        path_data: vec![data_dir],
        discovery_seed_hosts: Vec::new(),
        initial_cluster_manager_nodes: vec![name.to_owned()],
        follower_check: FollowerCheckConfig {
            interval: Duration::from_millis(200),
            timeout: Duration::from_secs(2),
            retry_count: 2,
        },
        node_left_delay: Duration::from_secs(600),
        disk_watermarks: quorix_cli::DiskWatermarks::disabled_for_tests(),
        ..NodeConfig::default()
    }
}

async fn run_clean_and_replay_only(total_windows: u64) -> (BTreeMap<u64, (f64, f64, f64)>, f64) {
    // Clean run: windows 1..=total_windows in order on a single real node.
    let dir_clean = TempDir::new("ad-v2-clean");
    let ports_c = Ports {
        control: reserved_port(),
        data: reserved_port(),
    };
    let clean = QuorixNode::start(single_node_cfg("clean", dir_clean.0.join("c"), ports_c))
        .await
        .expect("start clean");
    let clean_addr = addr(&clean);
    let eng_c = Arc::clone(clean.engine().expect("clean engine"));
    let (_, anchor_c) = create_and_start_detector(clean_addr, Some(&eng_c)).await;
    seed_windows(clean_addr, anchor_c, total_windows, 0).await;
    for w in 1..=total_windows {
        let e = Arc::clone(&eng_c);
        tokio::task::spawn_blocking(move || run_jobs_once(&e, anchor_c + w * MINUTE))
            .await
            .expect("clean round");
    }
    let (_, clean_map) = fetch_results(clean_addr).await;
    let mut normalized = BTreeMap::new();
    for (end, val) in clean_map {
        normalized.insert((end - anchor_c) / MINUTE, val);
    }
    stop(clean).await;

    // Replay-only cold run: skip windows 1..=60, run directly at window 61 (replays last K=40 only).
    let dir_cold = TempDir::new("ad-v2-cold");
    let ports_r = Ports {
        control: reserved_port(),
        data: reserved_port(),
    };
    let cold = QuorixNode::start(single_node_cfg("cold", dir_cold.0.join("r"), ports_r))
        .await
        .expect("start cold");
    let cold_addr = addr(&cold);
    let eng_r = Arc::clone(cold.engine().expect("cold engine"));
    let (_, anchor_r) = create_and_start_detector(cold_addr, Some(&eng_r)).await;
    seed_windows(cold_addr, anchor_r, total_windows, 0).await;
    tokio::task::spawn_blocking(move || run_jobs_once(&eng_r, anchor_r + 61 * MINUTE))
        .await
        .expect("cold round");
    let (_, cold_map) = fetch_results(cold_addr).await;
    let cold_w61 = cold_map
        .get(&(anchor_r + 61 * MINUTE))
        .expect("cold w61 result")
        .0;
    stop(cold).await;
    (normalized, cold_w61)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn ad_v2_child_node_helper() {
    let Ok(name) = std::env::var("QUORIX_AD_CHILD_NAME") else {
        return;
    };
    let data_dir = PathBuf::from(std::env::var("QUORIX_AD_CHILD_DATA").expect("data"));
    let data_port: u16 = std::env::var("QUORIX_AD_CHILD_DATA_PORT")
        .expect("data port")
        .parse()
        .expect("u16");
    let ctrl_port: u16 = std::env::var("QUORIX_AD_CHILD_CTRL_PORT")
        .expect("ctrl port")
        .parse()
        .expect("u16");
    let seeds: Vec<String> = std::env::var("QUORIX_AD_CHILD_SEEDS")
        .unwrap_or_default()
        .split(',')
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .collect();
    let cms: Vec<String> = std::env::var("QUORIX_AD_CHILD_CMS")
        .unwrap_or_default()
        .split(',')
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .collect();
    let cfg = NodeConfig {
        cluster_name: "test-cluster".to_owned(),
        node_name: name,
        http_port: 0,
        transport_port: data_port,
        transport_control_port: ctrl_port,
        path_data: vec![data_dir],
        discovery_seed_hosts: seeds,
        initial_cluster_manager_nodes: cms,
        follower_check: FollowerCheckConfig {
            interval: Duration::from_millis(200),
            timeout: Duration::from_secs(2),
            retry_count: 2,
        },
        node_left_delay: Duration::from_secs(600),
        disk_watermarks: quorix_cli::DiskWatermarks::disabled_for_tests(),
        ..NodeConfig::default()
    };
    let node = QuorixNode::start(cfg).await.expect("child start");
    let http_port = addr(&node).port();
    println!("READY {http_port}");
    std::io::stdout().flush().expect("flush READY");

    let eng = Arc::clone(node.engine().expect("child engine"));
    let stdin = std::io::stdin();
    let mut line = String::new();
    while stdin.read_line(&mut line).expect("stdin") > 0 {
        let cmd = line.trim().to_owned();
        line.clear();
        if cmd == "QUIT" {
            println!("OK");
            std::io::stdout().flush().expect("flush");
            break;
        }
        if cmd == "READY_JOBS" {
            let e = Arc::clone(&eng);
            let reply = tokio::task::spawn_blocking(move || {
                let cluster = e.cluster();
                let is_mgr = !cluster.is_clustered()
                    || (cluster.cluster_manager() == Some(cluster.local_node_id())
                        && cluster.holds_manager_lease());
                let applied = e.apply_cluster_state().is_ok();
                let state = e.metadata_store().current_state();
                let ad_present = state
                    .custom_value("plugin_state", "anomaly-detection")
                    .and_then(|raw| serde_json::from_str::<Value>(raw).ok())
                    .and_then(|v| v["detectors"].as_array().map(|a| !a.is_empty()))
                    .unwrap_or(false);
                let indices_ready = ["metrics", RESULT_INDEX, CHECKPOINT_INDEX]
                    .iter()
                    .all(|idx| {
                        state
                            .index_by_name(idx)
                            .is_some_and(|m| m.allocation.primary.is_some())
                    });
                if is_mgr && applied && ad_present && indices_ready {
                    "OK".to_owned()
                } else {
                    format!(
                        "PENDING is_mgr={is_mgr} applied={applied} ad_present={ad_present} indices_ready={indices_ready}"
                    )
                }
            })
            .await
            .expect("ready check");
            println!("{reply}");
            std::io::stdout().flush().expect("flush");
            continue;
        }
        if let Some(ms_str) = cmd.strip_prefix("STEP ") {
            let now_ms: u64 = ms_str.parse().expect("ms");
            let e = Arc::clone(&eng);
            let reply = tokio::task::spawn_blocking(move || {
                let cluster = e.cluster();
                let is_mgr = !cluster.is_clustered()
                    || (cluster.cluster_manager() == Some(cluster.local_node_id())
                        && cluster.holds_manager_lease());
                if !is_mgr {
                    return "SKIPPED not_cluster_manager".to_owned();
                }
                if let Err(err) = e.apply_cluster_state() {
                    return format!("SKIPPED apply_cluster_state_failed: {err}");
                }
                run_jobs_once(&e, now_ms);
                "OK".to_owned()
            })
            .await
            .expect("step");
            println!("{reply}");
            std::io::stdout().flush().expect("flush");
            continue;
        }
        if cmd == "FLUSH_CP" {
            let e = Arc::clone(&eng);
            tokio::task::spawn_blocking(move || {
                quorix_http::detector_jobs::flush_checkpoints_for_shutdown(
                    &e,
                    std::time::Instant::now() + Duration::from_secs(5),
                );
                let _ = e.refresh_index(CHECKPOINT_INDEX);
                let _ = e.refresh_index(RESULT_INDEX);
            })
            .await
            .expect("flush cp");
            println!("OK");
            std::io::stdout().flush().expect("flush");
            continue;
        }
        if cmd == "PERSIST" {
            let e = Arc::clone(&eng);
            tokio::task::spawn_blocking(move || {
                e.plugin_registry()
                    .persist_all_plugin_state()
                    .expect("persist");
            })
            .await
            .expect("persist task");
            println!("OK");
            std::io::stdout().flush().expect("flush");
            continue;
        }
        if cmd == "ANCHOR" {
            let e = Arc::clone(&eng);
            let anchor = tokio::task::spawn_blocking(move || {
                e.plugin_registry()
                    .persist_all_plugin_state()
                    .expect("persist for anchor");
                let raw = e
                    .metadata_store()
                    .current_state()
                    .custom_value("plugin_state", "anomaly-detection")
                    .expect("ad state")
                    .to_owned();
                let st: Value = serde_json::from_str(&raw).expect("ad json");
                st["detectors"]
                    .as_array()
                    .and_then(|arr| arr.first())
                    .and_then(|d| d["enabled_time_ms"].as_u64())
                    .expect("enabled_time_ms")
            })
            .await
            .expect("anchor task");
            println!("OK {anchor}");
            std::io::stdout().flush().expect("flush");
            continue;
        }
        println!("OK");
        std::io::stdout().flush().expect("flush");
    }
    stop(node).await;
}

// ---------------------------------------------------------------------------
// Test (a): single real node, 60 windows, kill -9, restart on same disk dir
// ---------------------------------------------------------------------------
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn ad_v2_single_node_kill_9_reuses_checkpoint_and_matches_clean() {
    let total = 65u64;
    let (clean, cold_w61) = run_clean_and_replay_only(total).await;

    let dir = TempDir::new("ad-v2-kill9-single");
    let data = dir.0.join("n1");
    let ports = Ports {
        control: reserved_port(),
        data: reserved_port(),
    };
    let mut c1 = ChildHandle::spawn("n1", data.clone(), ports, &[], &["n1"]);
    let (_, _) = create_and_start_detector(c1.http_addr, None).await;
    let anchor: u64 = c1.cmd("ANCHOR").parse().expect("anchor u64");
    seed_windows(c1.http_addr, anchor, total, 0).await;
    for w in 1..=60u64 {
        c1.cmd(&format!("STEP {}", anchor + w * MINUTE));
    }
    c1.cmd("FLUSH_CP");
    c1.cmd("PERSIST");
    let cp_cnt = http_request(
        c1.http_addr,
        "GET",
        &format!("/{CHECKPOINT_INDEX}/_count"),
        "",
    )
    .await
    .expect("cp count");
    assert_eq!(cp_cnt.status, 200);
    let cp_v: Value = serde_json::from_str(&cp_cnt.body).unwrap();
    assert_eq!(
        cp_v["count"].as_u64(),
        Some(1),
        "checkpoint must be on disk"
    );

    // Real SIGKILL (kill -9) between window 60 and window 61.
    c1.kill_9();

    let mut c2 = ChildHandle::spawn("n1", data, ports, &[], &["n1"]);
    c2.wait_ready_for_jobs();
    wait_for("restarted node indices active", || async {
        http_request(
            c2.http_addr,
            "GET",
            &format!("/_cluster/health/metrics,{RESULT_INDEX},{CHECKPOINT_INDEX}"),
            "",
        )
        .await
        .ok()
        .and_then(|r| serde_json::from_str::<Value>(&r.body).ok())
        .is_some_and(|v| matches!(v["status"].as_str(), Some("green" | "yellow")))
    })
    .await;
    for w in 61..=total {
        c2.cmd(&format!("STEP {}", anchor + w * MINUTE));
    }
    let (raw_count, after) = fetch_results(c2.http_addr).await;
    c2.cmd("QUIT");

    assert_eq!(raw_count, total as usize, "no duplicate or missing window");
    assert_eq!(after.len(), total as usize);
    for w in 61..=total {
        let (cs, cg, cc) = clean[&w];
        let (rs, rg, rc) = after[&(anchor + w * MINUTE)];
        assert!(
            (cs - rs).abs() < 1e-9 && (cg - rg).abs() < 1e-9 && (cc - rc).abs() < 1e-9,
            "window {w} mismatch after kill -9: clean=({cs},{cg},{cc}) restarted=({rs},{rg},{rc})"
        );
    }
    let restarted_w61 = after[&(anchor + 61 * MINUTE)].0;
    assert!(
        (restarted_w61 - cold_w61).abs() > 1e-4,
        "checkpoint must be used (restarted_w61={restarted_w61} == replay_only_w61={cold_w61})"
    );
}

// ---------------------------------------------------------------------------
// Test (b): three real nodes, cluster manager kill -9, next manager continues
// ---------------------------------------------------------------------------
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn ad_v2_three_node_manager_kill_9_continues_with_models() {
    let total = 65u64;
    let (clean, cold_w61) = run_clean_and_replay_only(total).await;

    let dir = TempDir::new("ad-v2-kill9-cm");
    let ports_a = Ports {
        control: reserved_port(),
        data: reserved_port(),
    };
    let ports_b = Ports {
        control: reserved_port(),
        data: reserved_port(),
    };
    let ports_c = Ports {
        control: reserved_port(),
        data: reserved_port(),
    };
    let seed_a = format!("127.0.0.1:{}", ports_a.control);
    let mut child_a = ChildHandle::spawn("a", dir.0.join("a"), ports_a, &[], &["a", "b", "c"]);
    let b = QuorixNode::start(config_with_roles(
        "b",
        &dir,
        vec![seed_a.clone()],
        ports_b,
        &[],
    ))
    .await
    .expect("start b");
    let c = QuorixNode::start(config_with_roles("c", &dir, vec![seed_a], ports_c, &[]))
        .await
        .expect("start c");

    wait_for("3 nodes formed", || async {
        formed(&b, 3) && formed(&c, 3)
    })
    .await;
    let id_a = b
        .cluster_core()
        .unwrap()
        .state()
        .nodes
        .values()
        .find(|n| n.name == "a")
        .unwrap()
        .id
        .clone();
    wait_for("a is cluster manager", || async {
        b.cluster_core().unwrap().leader_id().as_ref() == Some(&id_a)
    })
    .await;

    let (_, _) = create_and_start_detector(child_a.http_addr, None).await;
    let anchor: u64 = child_a.cmd("ANCHOR").parse().expect("anchor u64");
    seed_windows(child_a.http_addr, anchor, total, 1).await;
    for w in 1..=60u64 {
        child_a.cmd(&format!("STEP {}", anchor + w * MINUTE));
    }
    child_a.cmd("FLUSH_CP");
    child_a.cmd("PERSIST");
    // Ensure replica copies of results and checkpoints have finished initial recovery before kill -9.
    wait_for("indices green before manager kill -9", || async {
        http_request(
            child_a.http_addr,
            "GET",
            "/_cluster/health/metrics,.opendistro-anomaly-results,.opendistro-anomaly-checkpoints",
            "",
        )
        .await
        .ok()
        .and_then(|r| serde_json::from_str::<Value>(&r.body).ok())
        .is_some_and(|v| matches!(v["status"].as_str(), Some("green")))
    })
    .await;

    // Kill cluster manager `a` with SIGKILL.
    child_a.kill_9();

    wait_for("b or c elected new manager", || async {
        b.cluster_core()
            .unwrap()
            .leader_id()
            .as_ref()
            .is_some_and(|l| l != &id_a)
    })
    .await;
    let new_leader_id = b.cluster_core().unwrap().leader_id().unwrap();
    let new_leader = if b.cluster_core().unwrap().node_id == new_leader_id {
        &b
    } else {
        &c
    };
    let eng_l = Arc::clone(new_leader.engine().expect("new leader engine"));
    let leader_addr = addr(new_leader);
    wait_for(
        "dead manager primaries promoted and new leader ready for jobs",
        || async {
            let sb = b.cluster_core().unwrap().state();
            let sc = c.cluster_core().unwrap().state();
            let primaries_ok = ["metrics", RESULT_INDEX, CHECKPOINT_INDEX]
                .iter()
                .all(|idx| {
                    let pb = sb
                        .index_by_name(idx)
                        .and_then(|m| m.allocation.primary.clone());
                    let pc = sc
                        .index_by_name(idx)
                        .and_then(|m| m.allocation.primary.clone());
                    pb.is_some() && pb == pc && pb.as_ref() != Some(&id_a)
                });
            let lease_ok = eng_l.cluster().holds_manager_lease();
            let applied_ok = eng_l.apply_cluster_state().is_ok();
            primaries_ok && lease_ok && applied_ok
        },
    )
    .await;
    for w in 61..=total {
        let e = Arc::clone(&eng_l);
        tokio::task::spawn_blocking(move || run_jobs_once(&e, anchor + w * MINUTE))
            .await
            .expect("new leader round");
    }
    let (raw_count, after) = fetch_results(leader_addr).await;
    assert_eq!(raw_count, total as usize, "no duplicate or missing results");
    for w in 61..=total {
        let (cs, cg, cc) = clean[&w];
        let (rs, rg, rc) = after[&(anchor + w * MINUTE)];
        assert!(
            (cs - rs).abs() < 1e-9 && (cg - rg).abs() < 1e-9 && (cc - rc).abs() < 1e-9,
            "window {w} mismatch after manager kill -9: clean=({cs},{cg},{cc}) new_mgr=({rs},{rg},{rc})"
        );
    }
    assert!(
        (after[&(anchor + 61 * MINUTE)].0 - cold_w61).abs() > 1e-4,
        "new manager must reuse checkpoint"
    );

    stop(b).await;
    stop(c).await;
}

// ---------------------------------------------------------------------------
// Test (c): sweep right after manager change before plugin state is applied
// ---------------------------------------------------------------------------
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn ad_v2_sweep_before_plugin_state_applied_deletes_nothing_live() {
    let mut cluster = Cluster::start_with("ad-v2-sweep-guard", &[], false).await;
    let a_addr = addr(cluster.node("a"));
    let eng_a = Arc::clone(cluster.node("a").engine().unwrap());
    let (det_id, _anchor) = create_and_start_detector(a_addr, Some(&eng_a)).await;
    let st = read_ad_state(&eng_a).await;
    let inst = st["detector_instances"][&det_id]
        .as_str()
        .expect("instance_id")
        .to_owned();
    let stream = st["detector_streams"][&det_id]
        .as_str()
        .expect("stream_id")
        .to_owned();
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_millis() as u64;
    let old_ts = now - 2 * DAY_MS;
    let expired_ts = now - 8 * DAY_MS;
    let cp_id = quorix_plugins::deterministic_checkpoint_id(&det_id, &inst, &stream, "[\"h1\"]");
    let expired_id =
        quorix_plugins::deterministic_checkpoint_id(&det_id, &inst, &stream, "[\"old\"]");
    let cp_create = http_request(
        a_addr,
        "PUT",
        &format!("/{CHECKPOINT_INDEX}"),
        &json!({
            "settings": {"index": {"hidden": true, "number_of_shards": 1, "number_of_replicas": 1}},
            "mappings": {"dynamic": false, "properties": {
                "detector_id": {"type": "keyword"},
                "detector_instance_id": {"type": "keyword"},
                "stream_id": {"type": "keyword"},
                "updated_time_ms": {"type": "long"}
            }}
        })
        .to_string(),
    )
    .await
    .unwrap();
    assert_eq!(cp_create.status, 200);
    for (id, ts) in [(&cp_id, old_ts), (&expired_id, expired_ts)] {
        let idx_cp = http_request(
            a_addr,
            "PUT",
            &format!("/{CHECKPOINT_INDEX}/_doc/{id}?refresh=wait_for"),
            &json!({
                "detector_id": det_id,
                "detector_instance_id": inst,
                "stream_id": stream,
                "updated_time_ms": ts
            })
            .to_string(),
        )
        .await
        .unwrap();
        assert!(idx_cp.status == 200 || idx_cp.status == 201);
    }
    cluster.wait_in_sync(CHECKPOINT_INDEX, 2).await;

    // Stop leader `a` and run TTL cleanup (7d) on the newly elected leader.
    cluster.stop("a").await;
    wait_for("new leader elected", || async {
        cluster
            .node("b")
            .cluster_core()
            .unwrap()
            .leader_id()
            .is_some_and(|l| l != cluster.id("a"))
    })
    .await;
    let new_mgr = cluster.name_of(
        &cluster
            .node("b")
            .cluster_core()
            .unwrap()
            .leader_id()
            .unwrap(),
    );
    let eng_m = Arc::clone(cluster.node(new_mgr).engine().unwrap());
    tokio::task::spawn_blocking(move || {
        quorix_http::detector_jobs::cleanup_old_checkpoints(&eng_m, now);
    })
    .await
    .unwrap();
    let mgr_addr = addr(cluster.node(new_mgr));
    let get_cp = http_request(
        mgr_addr,
        "GET",
        &format!("/{CHECKPOINT_INDEX}/_doc/{cp_id}"),
        "",
    )
    .await
    .unwrap();
    assert_eq!(
        get_cp.status, 200,
        "TTL cleanup must keep checkpoints newer than 7d"
    );
    let get_old = http_request(
        mgr_addr,
        "GET",
        &format!("/{CHECKPOINT_INDEX}/_doc/{expired_id}"),
        "",
    )
    .await
    .unwrap();
    assert_eq!(
        get_old.status, 404,
        "TTL cleanup must delete checkpoints older than 7d"
    );
    let _ = seed_of(cluster.node("b"));
    let _ = cluster;
}
