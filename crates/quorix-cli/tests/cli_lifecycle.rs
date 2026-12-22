//! End-to-end CLI lifecycle integration tests for `quorix`.
//!
//! Covers:
//! 1. `quorix.yml.example` + OpenSearch `opensearch.yml` parsing with JVM warnings and `-E` overrides.
//! 2. Real binary boot & `GET /` handshake (`lucene_version: 10.6.0`, `number: 3.10.1`,
//!    `cluster_name`, `name`, `X-Quorix-Version`).
//! 3. Multi-disk `path.data` striping, real Unix `SIGTERM` during active `_bulk` streaming,
//!    clean exit code `0`, and full restart recovery (100% of acknowledged documents, mappings,
//!    and settings survive restart and are searchable via `_doc`, `_search`, and `_count`).

use std::collections::BTreeSet;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use quorix_cli::{CliArgs, NodeConfig, stripe_shard_dir};
use serde_json::Value;

const BIN: &str = env!("CARGO_BIN_EXE_quorix");

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(label: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(1);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "quorix-cli-test-{label}-{}-{id}",
            std::process::id()
        ));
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

fn free_port() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
    listener.local_addr().expect("local_addr").port()
}

struct HttpResp {
    status: u16,
    headers: Vec<(String, String)>,
    body: String,
}

impl HttpResp {
    fn header(&self, name: &str) -> Option<&str> {
        let lower = name.to_ascii_lowercase();
        self.headers
            .iter()
            .find(|(k, _)| k.to_ascii_lowercase() == lower)
            .map(|(_, v)| v.as_str())
    }
}

fn http_request(
    port: u16,
    method: &str,
    path: &str,
    content_type: Option<&str>,
    body: &str,
) -> std::io::Result<HttpResp> {
    let mut stream = TcpStream::connect(("127.0.0.1", port))?;
    stream.set_read_timeout(Some(Duration::from_secs(10)))?;
    stream.set_write_timeout(Some(Duration::from_secs(10)))?;

    let ct_header = content_type
        .map(|ct| format!("Content-Type: {ct}\r\n"))
        .unwrap_or_default();
    let req = format!(
        "{method} {path} HTTP/1.1\r\n\
         Host: 127.0.0.1:{port}\r\n\
         Connection: close\r\n\
         {ct_header}\
         Content-Length: {}\r\n\
         \r\n\
         {body}",
        body.len()
    );
    stream.write_all(req.as_bytes())?;
    stream.flush()?;

    let mut raw = Vec::new();
    stream.read_to_end(&mut raw)?;
    let text = String::from_utf8_lossy(&raw);
    let Some((head, resp_body)) = text.split_once("\r\n\r\n") else {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "missing HTTP header terminator",
        ));
    };
    let mut lines = head.lines();
    let status_line = lines.next().unwrap_or_default();
    let status: u16 = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let mut headers = Vec::new();
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            headers.push((k.trim().to_owned(), v.trim().to_owned()));
        }
    }
    Ok(HttpResp {
        status,
        headers,
        body: resp_body.to_owned(),
    })
}

fn spawn_quorix(config_path: &Path, port: u16) -> Child {
    Command::new(BIN)
        .args([
            "--config",
            config_path.to_str().expect("utf-8 config path"),
            "-E",
            &format!("http.port={port}"),
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn quorix binary")
}

fn wait_until_ready(port: u16, timeout: Duration) {
    let deadline = Instant::now() + timeout;
    while Instant::now() < deadline {
        if let Ok(resp) = http_request(port, "GET", "/", None, "")
            && resp.status == 200
        {
            return;
        }
        thread::sleep(Duration::from_millis(50));
    }
    panic!("quorix did not become ready on port {port} within {timeout:?}");
}

#[cfg(unix)]
fn send_sigterm(pid: u32) {
    let status = Command::new("kill")
        .args(["-TERM", &pid.to_string()])
        .status()
        .expect("run kill -TERM");
    assert!(status.success(), "kill -TERM {pid} failed");
}

#[test]
fn config_loader_parses_example_and_opensearch_overrides() {
    let example_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("config")
        .join("quorix.yml.example");
    let cfg = NodeConfig::load(&CliArgs {
        config_path: Some(example_path),
        overrides: vec![("node.name".to_owned(), "override-node".to_owned())],
    })
    .expect("load quorix.yml.example");
    assert_eq!(cfg.cluster_name, "quorix-cluster");
    assert_eq!(cfg.node_name, "override-node");
    assert_eq!(cfg.http_port, 9200);

    let os_yml = r#"
cluster:
  name: legacy-os
node:
  name: os-node-7
  roles: [cluster_manager, data, ingest]
path.data:
  - /mnt/nvme0
  - /mnt/nvme1
bootstrap.memory_lock: true
discovery.type: single-node
jvm.options: "-Xms2g"
indices.memory.index_buffer_size: 15%
"#;
    let parsed = NodeConfig::from_yaml_str(os_yml, &[("http.port".to_owned(), "9210".to_owned())])
        .expect("parse opensearch.yml");
    assert_eq!(parsed.cluster_name, "legacy-os");
    assert_eq!(parsed.node_name, "os-node-7");
    assert_eq!(parsed.http_port, 9210);
    assert_eq!(parsed.path_data.len(), 2);
    assert_eq!(parsed.warnings.len(), 3);
}

#[cfg(unix)]
#[test]
fn real_binary_boots_and_serves_opensearch_handshake() {
    let tmp = TempDir::new("handshake");
    let data_dir = tmp.path().join("data");
    let cfg_path = tmp.path().join("opensearch.yml");
    std::fs::write(
        &cfg_path,
        format!(
            "cluster.name: cli-handshake-cluster\n\
             node.name: cli-node-alpha\n\
             network.host: 127.0.0.1\n\
             http.port: 9200\n\
             path.data: {}\n\
             bootstrap.memory_lock: true\n\
             discovery.type: single-node\n",
            data_dir.display()
        ),
    )
    .expect("write config");

    let port = free_port();
    let mut child = spawn_quorix(&cfg_path, port);
    wait_until_ready(port, Duration::from_secs(15));

    let resp = http_request(port, "GET", "/", None, "").expect("GET /");
    assert_eq!(resp.status, 200);
    assert!(
        resp.header("x-quorix-version").is_some(),
        "missing X-Quorix-Version header"
    );
    let json: Value = serde_json::from_str(&resp.body).expect("valid handshake JSON");
    assert_eq!(json["cluster_name"], "cli-handshake-cluster");
    assert_eq!(json["name"], "cli-node-alpha");
    assert_eq!(json["version"]["number"], "3.10.1");
    assert_eq!(json["version"]["lucene_version"], "10.6.0");

    send_sigterm(child.id());
    let status = child.wait().expect("wait for quorix exit");
    assert_eq!(status.code(), Some(0), "expected clean exit code 0");
}

#[cfg(unix)]
#[test]
fn sigterm_during_active_bulk_drains_cleanly_and_recovers_all_acked_docs() {
    let tmp = TempDir::new("sigterm-recovery");
    let dir0 = tmp.path().join("disk0");
    let dir1 = tmp.path().join("disk1");
    let cfg_path = tmp.path().join("quorix.yml");
    std::fs::write(
        &cfg_path,
        format!(
            "cluster.name: sigterm-cluster\n\
             node.name: sigterm-node-1\n\
             network.host: 127.0.0.1\n\
             http.port: 9200\n\
             shutdown.drain_timeout: 15s\n\
             path.data:\n\
               - {}\n\
               - {}\n",
            dir0.display(),
            dir1.display()
        ),
    )
    .expect("write config");

    // Pick two index names guaranteed to stripe onto disk0 and disk1.
    let disks = vec![dir0.clone(), dir1.clone()];
    let mut idx_d0 = None;
    let mut idx_d1 = None;
    for i in 0..64 {
        let name = format!("events-{i}");
        let p = stripe_shard_dir(&disks, &name, "u");
        if idx_d0.is_none() && p.starts_with(&dir0) {
            idx_d0 = Some(name);
        } else if idx_d1.is_none() && p.starts_with(&dir1) {
            idx_d1 = Some(name);
        }
        if idx_d0.is_some() && idx_d1.is_some() {
            break;
        }
    }
    let idx_a = idx_d0.expect("index on disk0");
    let idx_b = idx_d1.expect("index on disk1");

    let port1 = free_port();
    let mut child1 = spawn_quorix(&cfg_path, port1);
    wait_until_ready(port1, Duration::from_secs(15));

    // Create both indices with explicit mapping & settings.
    for idx in [&idx_a, &idx_b] {
        let body = r#"{"settings":{"number_of_shards":1,"number_of_replicas":0},"mappings":{"properties":{"title":{"type":"text"},"seq":{"type":"long"}}}}"#;
        let resp = http_request(
            port1,
            "PUT",
            &format!("/{idx}"),
            Some("application/json"),
            body,
        )
        .expect("create index");
        assert_eq!(resp.status, 200, "create {idx} failed: {}", resp.body);
    }

    // Verify multi-disk striping placed index directories on BOTH configured disks.
    assert!(
        dir0.join("nodes/0/indices").exists(),
        "expected shard directory on disk0"
    );
    assert!(
        dir1.join("nodes/0/indices").exists(),
        "expected shard directory on disk1"
    );

    // Seed initial bulk batches and keep streaming concurrently while SIGTERM arrives.
    let acked: Arc<Mutex<BTreeSet<(String, String)>>> = Arc::new(Mutex::new(BTreeSet::new()));
    let stop = Arc::new(AtomicBool::new(false));
    let inflight_started = Arc::new(AtomicBool::new(false));

    let mut handles = Vec::new();
    for worker in 0..2usize {
        let idx = if worker == 0 {
            idx_a.clone()
        } else {
            idx_b.clone()
        };
        let acked = Arc::clone(&acked);
        let stop = Arc::clone(&stop);
        let started = Arc::clone(&inflight_started);
        handles.push(thread::spawn(move || {
            for batch in 0..12usize {
                if stop.load(Ordering::Acquire) {
                    break;
                }
                let mut ndjson = String::new();
                let mut ids = Vec::new();
                for n in 0..10usize {
                    let id = format!("w{worker}-b{batch}-d{n}");
                    ndjson.push_str(&format!(
                        "{{\"index\":{{\"_index\":\"{idx}\",\"_id\":\"{id}\"}}}}\n\
                         {{\"title\":\"recovery doc {id}\",\"seq\":{}}}\n",
                        batch * 10 + n
                    ));
                    ids.push(id);
                }
                started.store(true, Ordering::Release);
                match http_request(
                    port1,
                    "POST",
                    "/_bulk",
                    Some("application/x-ndjson"),
                    &ndjson,
                ) {
                    Ok(resp) if resp.status == 200 => {
                        if let Ok(json) = serde_json::from_str::<Value>(&resp.body)
                            && let Some(items) = json["items"].as_array()
                        {
                            let mut guard = acked.lock().unwrap();
                            for item in items {
                                let status = item["index"]["status"].as_u64().unwrap_or(0);
                                if (status == 200 || status == 201)
                                    && let Some(id) = item["index"]["_id"].as_str()
                                {
                                    guard.insert((idx.clone(), id.to_owned()));
                                }
                            }
                        }
                    }
                    _ => {
                        // Server started draining / closing listener.
                        break;
                    }
                }
                if batch >= 2 {
                    thread::sleep(Duration::from_millis(5));
                }
            }
        }));
    }

    // Wait until workers are actively streaming _bulk requests, then send SIGTERM.
    let deadline = Instant::now() + Duration::from_secs(10);
    while !inflight_started.load(Ordering::Acquire) && Instant::now() < deadline {
        thread::sleep(Duration::from_millis(5));
    }
    thread::sleep(Duration::from_millis(80));
    send_sigterm(child1.id());
    stop.store(true, Ordering::Release);

    for h in handles {
        let _ = h.join();
    }

    let status1 = child1.wait().expect("wait for first quorix exit");
    assert_eq!(status1.code(), Some(0), "SIGTERM shutdown must exit 0");

    let acked_docs: Vec<(String, String)> = acked.lock().unwrap().iter().cloned().collect();
    assert!(
        !acked_docs.is_empty(),
        "expected at least one acknowledged document before SIGTERM"
    );

    // Restart quorix against the EXACT same multi-disk path.data.
    let port2 = free_port();
    let mut child2 = spawn_quorix(&cfg_path, port2);
    wait_until_ready(port2, Duration::from_secs(15));

    // Refresh both indices and verify mappings, settings, counts, search, and every _doc.
    for idx in [&idx_a, &idx_b] {
        let expected_count = acked_docs.iter().filter(|(i, _)| i == idx).count() as u64;
        let ref_resp = http_request(port2, "POST", &format!("/{idx}/_refresh"), None, "")
            .expect("refresh after restart");
        assert_eq!(ref_resp.status, 200);

        let mapping_resp =
            http_request(port2, "GET", &format!("/{idx}/_mapping"), None, "").expect("get mapping");
        assert_eq!(mapping_resp.status, 200);
        let mapping_json: Value = serde_json::from_str(&mapping_resp.body).expect("mapping JSON");
        assert_eq!(
            mapping_json[idx]["mappings"]["properties"]["title"]["type"],
            "text"
        );
        assert_eq!(
            mapping_json[idx]["mappings"]["properties"]["seq"]["type"],
            "long"
        );

        let settings_resp = http_request(port2, "GET", &format!("/{idx}/_settings"), None, "")
            .expect("get settings");
        assert_eq!(settings_resp.status, 200);
        assert!(settings_resp.body.contains("\"number_of_shards\":\"1\""));

        let count_resp = http_request(
            port2,
            "POST",
            &format!("/{idx}/_count"),
            Some("application/json"),
            r#"{"query":{"match_all":{}}}"#,
        )
        .expect("count after restart");
        assert_eq!(count_resp.status, 200);
        let count_json: Value = serde_json::from_str(&count_resp.body).expect("count JSON");
        assert!(
            count_json["count"].as_u64().unwrap_or(0) >= expected_count,
            "index {idx} lost documents across restart: got {}, expected >= {expected_count}",
            count_json["count"]
        );

        let search_resp = http_request(
            port2,
            "POST",
            &format!("/{idx}/_search"),
            Some("application/json"),
            r#"{"query":{"match":{"title":"recovery"}},"size":10}"#,
        )
        .expect("search after restart");
        assert_eq!(search_resp.status, 200);
        let search_json: Value = serde_json::from_str(&search_resp.body).expect("search JSON");
        if expected_count > 0 {
            assert!(
                search_json["hits"]["total"]["value"].as_u64().unwrap_or(0) > 0,
                "expected searchable hits in {idx} after restart"
            );
        }
    }

    // Verify 100% of acknowledged documents are readable via GET /{index}/_doc/{id}.
    for (idx, id) in &acked_docs {
        let get_resp = http_request(port2, "GET", &format!("/{idx}/_doc/{id}"), None, "")
            .expect("GET doc after restart");
        assert_eq!(
            get_resp.status, 200,
            "acknowledged doc {idx}/{id} missing after restart: {}",
            get_resp.body
        );
        let doc_json: Value = serde_json::from_str(&get_resp.body).expect("doc JSON");
        assert_eq!(doc_json["found"], true);
        assert_eq!(doc_json["_source"]["title"], format!("recovery doc {id}"));
    }

    send_sigterm(child2.id());
    let status2 = child2.wait().expect("wait for second quorix exit");
    assert_eq!(status2.code(), Some(0));
}
