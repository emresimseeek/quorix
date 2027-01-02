//! Process-kill restart tests verifying that replayed WAL operations are visible to the first
//! search without calling `_refresh`, that newly flushed replay segments are committed so a second
//! restart replays nothing and leaves no orphan segment files, that clean shards write no commit,
//! and that indices with `refresh_interval: -1` do not publish unflushed documents on deletes or
//! overwrites.

#![deny(unsafe_code)]
#![cfg(not(miri))]

use std::collections::{BTreeMap, BTreeSet};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use serde_json::{Value, json};

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(label: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(1);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "quorix-restart-refresh-{label}-{}-{id}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

struct ChildGuard(Child);

impl Drop for ChildGuard {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

struct HttpResp {
    status: u16,
    body: String,
}

impl HttpResp {
    fn json(&self) -> Value {
        serde_json::from_str(&self.body).unwrap_or_else(|err| {
            panic!(
                "invalid JSON response ({}): {err}: {}",
                self.status, self.body
            )
        })
    }
}

fn http_request(
    port: u16,
    method: &str,
    path: &str,
    content_type: &str,
    body: &str,
) -> std::io::Result<HttpResp> {
    let mut stream = TcpStream::connect(("127.0.0.1", port))?;
    stream.set_read_timeout(Some(Duration::from_secs(30)))?;
    stream.set_write_timeout(Some(Duration::from_secs(30)))?;
    let req = format!(
        "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\n\r\n{body}",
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
    let status = head
        .lines()
        .next()
        .and_then(|line| line.split_whitespace().nth(1))
        .and_then(|code| code.parse().ok())
        .unwrap_or(0);
    Ok(HttpResp {
        status,
        body: resp_body.to_owned(),
    })
}

fn json_req(port: u16, method: &str, path: &str, body: &str) -> HttpResp {
    http_request(port, method, path, "application/json", body).expect("http json request")
}

fn bulk(port: u16, lines: &[String]) {
    let mut payload = lines.join("\n");
    payload.push('\n');
    let resp = http_request(port, "POST", "/_bulk", "application/x-ndjson", &payload)
        .expect("bulk request");
    assert_eq!(resp.status, 200, "bulk failed: {}", resp.body);
    let body = resp.json();
    assert_eq!(body["errors"], false, "bulk returned item errors: {body}");
}

fn search_all(port: u16, target: &str, extra_query: &str) -> (u64, BTreeMap<String, Vec<i64>>) {
    let path = if extra_query.is_empty() {
        format!("/{target}/_search?request_cache=false")
    } else {
        format!("/{target}/_search?request_cache=false&{extra_query}")
    };
    let resp = json_req(
        port,
        "POST",
        &path,
        &json!({"size": 500, "track_total_hits": true, "query": {"match_all": {}}}).to_string(),
    );
    assert_eq!(resp.status, 200, "search {path} failed: {}", resp.body);
    let body = resp.json();
    let total = body["hits"]["total"]["value"]
        .as_u64()
        .expect("total hits value");
    let mut seen: BTreeMap<String, Vec<i64>> = BTreeMap::new();
    for hit in body["hits"]["hits"].as_array().expect("hits array") {
        let id = hit["_id"].as_str().expect("hit _id").to_owned();
        let n = hit["_source"]["n"].as_i64().expect("hit _source.n");
        seen.entry(id).or_default().push(n);
    }
    (total, seen)
}

fn assert_no_duplicates(target: &str, seen: &BTreeMap<String, Vec<i64>>) {
    for (id, values) in seen {
        assert_eq!(
            values.len(),
            1,
            "{target}: document [{id}] appeared {} times: {values:?}",
            values.len()
        );
    }
}

fn collect_commit_files(dir: &Path, root: &Path, out: &mut BTreeSet<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_commit_files(&path, root, out);
        } else if path
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.starts_with("commit_") && n.ends_with(".qmeta"))
        {
            out.insert(
                path.strip_prefix(root)
                    .expect("relative commit path")
                    .to_path_buf(),
            );
        }
    }
}

fn commit_files(root: &Path) -> BTreeSet<PathBuf> {
    let mut out = BTreeSet::new();
    collect_commit_files(root, root, &mut out);
    out
}

fn index_uuid(port: u16, index: &str) -> String {
    let resp = json_req(port, "GET", &format!("/{index}/_settings"), "");
    assert_eq!(resp.status, 200, "settings {index}: {}", resp.body);
    resp.json()[index]["settings"]["index"]["uuid"]
        .as_str()
        .expect("index uuid")
        .to_owned()
}

fn find_uncommitted_segments(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    let mut commits: Vec<PathBuf> = Vec::new();
    let mut segments: Vec<(String, PathBuf)> = Vec::new();
    let mut subdirs: Vec<PathBuf> = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            subdirs.push(path);
        } else if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
            if name.starts_with("commit_") && name.ends_with(".qmeta") {
                commits.push(path);
            } else if name.starts_with("seg_") && name.ends_with(".qseg") {
                segments.push((name.to_owned(), path));
            }
        }
    }
    if !segments.is_empty() {
        commits.sort();
        let Some(latest) = commits.last() else {
            for (_, seg) in segments {
                out.push(seg);
            }
            return;
        };
        let manifest = std::fs::read(latest).expect("read latest commit manifest");
        for (name, seg) in segments {
            let needle = name.as_bytes();
            if !manifest.windows(needle.len()).any(|w| w == needle) {
                out.push(seg);
            }
        }
    }
    for sub in subdirs {
        find_uncommitted_segments(&sub, out);
    }
}

fn assert_no_uncommitted_segments(root: &Path, label: &str) {
    let mut orphans = Vec::new();
    find_uncommitted_segments(root, &mut orphans);
    assert!(
        orphans.is_empty(),
        "{label}: found segment files not referenced by the latest commit: {orphans:?}"
    );
}

fn reserved_port() -> u16 {
    TcpListener::bind(("127.0.0.1", 0))
        .expect("bind ephemeral port")
        .local_addr()
        .expect("local addr")
        .port()
}

/// Starts the `quorix` binary and returns `(child, http_port, replayed_wal_records)` parsed from
/// the `recovery_complete` startup log line.
fn spawn_quorix(config_path: &Path) -> (ChildGuard, u16, u64) {
    let mut child = Command::new(env!("CARGO_BIN_EXE_quorix"))
        .args([
            "--config",
            config_path.to_str().expect("utf-8 config path"),
            "-E",
            "http.port=0",
        ])
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn quorix binary");
    let mut log = BufReader::new(child.stderr.take().expect("stderr")).lines();
    let mut seen = String::new();
    let mut wal_records = 0u64;
    let port = loop {
        let Some(Ok(line)) = log.next() else {
            panic!("the server ended before it listened:\n{seen}");
        };
        if line.contains("event=recovery_complete")
            && let Some(raw) = line
                .split(' ')
                .find_map(|field| field.strip_prefix("wal_records="))
        {
            wal_records = raw
                .parse()
                .unwrap_or_else(|_| panic!("invalid wal_records in: {line}"));
        }
        if line.contains("event=http_listening") {
            break line
                .split(' ')
                .find_map(|field| field.strip_prefix("addr="))
                .and_then(|addr| addr.rsplit(':').next())
                .and_then(|port| port.parse().ok())
                .unwrap_or_else(|| panic!("no address in: {line}"));
        }
        seen.push_str(&line);
        seen.push('\n');
    };
    std::thread::spawn(move || log.for_each(drop));
    (ChildGuard(child), port, wal_records)
}

fn wait_cluster_health(port: u16, expected_nodes: u64, expected_active: u64) {
    let deadline = Instant::now() + Duration::from_secs(60);
    loop {
        if let Ok(resp) = http_request(port, "GET", "/_cluster/health", "application/json", "")
            && resp.status == 200
        {
            let body = resp.json();
            if body["status"] == "green"
                && body["number_of_nodes"].as_u64() == Some(expected_nodes)
                && body["active_shards"].as_u64() == Some(expected_active)
            {
                return;
            }
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for green cluster health (nodes={expected_nodes}, active={expected_active})"
        );
        std::thread::sleep(Duration::from_millis(50));
    }
}

fn load_docs(port: u16, index: &str, count: usize, op: &str) {
    let mut lines = Vec::with_capacity(count * 2);
    for i in 0..count {
        lines.push(json!({op: {"_index": index, "_id": i.to_string()}}).to_string());
        if op == "create" {
            lines.push(
                json!({"@timestamp": format!("2026-12-26T00:00:{:02}Z", i % 60), "n": i})
                    .to_string(),
            );
        } else {
            lines.push(json!({"n": i}).to_string());
        }
    }
    bulk(port, &lines);
}

fn apply_mutations(port: u16, index: &str, delete_ids: &[usize]) {
    let mut lines = Vec::new();
    for id in delete_ids {
        lines.push(json!({"delete": {"_index": index, "_id": id.to_string()}}).to_string());
    }
    lines.push(json!({"index": {"_index": index, "_id": "1"}}).to_string());
    lines.push(json!({"n": 1001}).to_string());
    lines.push(json!({"index": {"_index": index, "_id": "1"}}).to_string());
    lines.push(json!({"n": 2001}).to_string());
    lines.push(json!({"index": {"_index": index, "_id": "new1"}}).to_string());
    lines.push(json!({"n": 5001}).to_string());
    lines.push(json!({"index": {"_index": index, "_id": "new2"}}).to_string());
    lines.push(json!({"n": 5002}).to_string());
    lines.push(json!({"delete": {"_index": index, "_id": "new2"}}).to_string());
    bulk(port, &lines);
}

fn assert_single_node_answers(port: u16, stage: &str) {
    let (nr_total, nr_seen) = search_all(port, "never_refreshed", "");
    assert_eq!(nr_total, 110, "{stage}: never_refreshed");
    assert_no_duplicates("never_refreshed", &nr_seen);
    assert!(!nr_seen.contains_key("0"));
    assert_eq!(nr_seen.get("1"), Some(&vec![2001]));

    let (ow_total, ow_seen) = search_all(port, "overwrite_never_refreshed", "");
    assert_eq!(ow_total, 10, "{stage}: overwrite_never_refreshed");
    assert_no_duplicates("overwrite_never_refreshed", &ow_seen);
    assert_eq!(ow_seen.get("3"), Some(&vec![300]));

    for name in ["refreshed", "flushed_then_ops", "split_ops"] {
        let (total, seen) = search_all(port, name, "");
        assert_eq!(total, 111, "{stage}: {name}");
        assert_no_duplicates(name, &seen);
        assert!(!seen.contains_key("0"), "{stage}: {name}: doc 0 reappeared");
        assert_eq!(
            seen.get("1"),
            Some(&vec![2001]),
            "{stage}: {name}: updated doc 1 must show only new version"
        );
        assert_eq!(
            seen.get("new1"),
            Some(&vec![5001]),
            "{stage}: {name}: missing new1"
        );
        assert!(
            !seen.contains_key("new2"),
            "{stage}: {name}: deleted new2 reappeared"
        );
    }

    let (ds_total, ds_seen) = search_all(port, "ds-logs", "");
    assert_eq!(ds_total, 25, "{stage}: ds-logs");
    assert_no_duplicates("ds-logs", &ds_seen);
    assert_eq!(ds_seen.get("tail-24"), Some(&vec![24]));

    let (clean_total, clean_seen) = search_all(port, "clean_flushed", "");
    assert_eq!(clean_total, 10, "{stage}: clean_flushed");
    assert_no_duplicates("clean_flushed", &clean_seen);
}

fn assert_replica_published_docs(
    port: u16,
    node_name: &str,
    expected_count: u64,
    expected_deleted: u64,
    expected_refreshes: u64,
    stage: &str,
) {
    let nodes_resp = json_req(
        port,
        "GET",
        "/_cat/nodes?full_id=true&h=id,name&format=json",
        "",
    );
    assert_eq!(nodes_resp.status, 200, "cat nodes: {}", nodes_resp.body);
    let node_id = nodes_resp
        .json()
        .as_array()
        .expect("nodes array")
        .iter()
        .find(|n| n["name"] == node_name)
        .and_then(|n| n["id"].as_str())
        .expect("replica node id")
        .to_owned();
    let stats_resp = json_req(port, "GET", "/orders/_stats?level=shards", "");
    assert_eq!(stats_resp.status, 200, "orders stats: {}", stats_resp.body);
    let stats = stats_resp.json();
    let shard = stats["indices"]["orders"]["shards"]["0"]
        .as_array()
        .expect("orders shard 0 stats")
        .iter()
        .find(|s| s["routing"]["node"] == node_id)
        .expect("replica shard stats entry");
    assert_eq!(
        shard["routing"]["primary"], false,
        "{stage}: {node_name} must remain a replica"
    );
    assert_eq!(
        shard["docs"]["count"].as_u64(),
        Some(expected_count),
        "{stage}: {node_name} published docs.count"
    );
    assert_eq!(
        shard["docs"]["deleted"].as_u64(),
        Some(expected_deleted),
        "{stage}: {node_name} published docs.deleted"
    );
    assert_eq!(
        shard["refresh"]["total"].as_u64(),
        Some(expected_refreshes),
        "{stage}: {node_name} refresh.total"
    );
}

fn assert_orders_mutated(port: u16, label: &str, stage: &str) {
    let (total, seen) = search_all(port, "orders", "preference=_only_local");
    assert_eq!(total, 55, "{stage}: {label} orders");
    assert_no_duplicates(&format!("{label}:orders"), &seen);
    assert!(
        !seen.contains_key("0"),
        "{stage}: {label}: doc 0 reappeared"
    );
    assert_eq!(
        seen.get("1"),
        Some(&vec![2001]),
        "{stage}: {label}: updated doc 1 must show only new version"
    );
    assert_eq!(
        seen.get("new1"),
        Some(&vec![5001]),
        "{stage}: {label}: missing new1"
    );
    assert!(
        !seen.contains_key("new2"),
        "{stage}: {label}: deleted new2 reappeared"
    );
}

fn write_cluster_node_cfg(
    dir: &Path,
    cluster_name: &str,
    name: &str,
    control: u16,
    data: u16,
    members: &str,
    seeds: &str,
) -> (PathBuf, PathBuf) {
    let data_dir = dir.join(name);
    let cfg_path = dir.join(format!("{name}.yml"));
    std::fs::write(
        &cfg_path,
        format!(
            "cluster.name: {cluster_name}\n\
             node.name: {name}\n\
             node.roles: [cluster_manager, data, ingest]\n\
             network.host: 127.0.0.1\n\
             transport.control_port: {control}\n\
             transport.port: {data}\n\
             cluster.initial_cluster_manager_nodes: {members}\n\
             discovery.seed_hosts: {seeds}\n\
             index.unassigned.node_left.delayed_timeout: 5m\n\
             path.data: {}\n\
             plugins.security.disabled: true\n{}",
            data_dir.display(),
            quorix_cli::config::TEST_DISK_WATERMARKS_YML
        ),
    )
    .expect("write node config");
    (cfg_path, data_dir)
}

#[test]
fn single_node_sigkill_restart_shows_replayed_ops_without_refresh() {
    let tmp = TempDir::new("single");
    let data_dir = tmp.path.join("data");
    let config_path = tmp.path.join("quorix.yml");
    std::fs::write(
        &config_path,
        format!(
            "cluster.name: restart-refresh-single\n\
             node.name: restart-refresh-node\n\
             node.roles: [cluster_manager, data, ingest]\n\
             network.host: 127.0.0.1\n\
             path.data: {}\n\
             plugins.security.disabled: true\n{}",
            data_dir.display(),
            quorix_cli::config::TEST_DISK_WATERMARKS_YML
        ),
    )
    .expect("write config");

    let (child1, port, _) = spawn_quorix(&config_path);

    let create = |name: &str, shards: u32| {
        let body = json!({
            "settings": {
                "number_of_shards": shards,
                "number_of_replicas": 0,
                "refresh_interval": "-1"
            },
            "mappings": {"properties": {"n": {"type": "integer"}}}
        });
        let resp = json_req(port, "PUT", &format!("/{name}"), &body.to_string());
        assert_eq!(resp.status, 200, "create {name}: {}", resp.body);
    };

    let deletes: Vec<usize> = (0..120).step_by(12).collect();

    create("never_refreshed", 1);
    load_docs(port, "never_refreshed", 120, "index");
    let mut nr_lines = Vec::new();
    for id in &deletes {
        nr_lines.push(
            json!({"delete": {"_index": "never_refreshed", "_id": id.to_string()}}).to_string(),
        );
    }
    nr_lines.push(json!({"index": {"_index": "never_refreshed", "_id": "1"}}).to_string());
    nr_lines.push(json!({"n": 1001}).to_string());
    nr_lines.push(json!({"index": {"_index": "never_refreshed", "_id": "1"}}).to_string());
    nr_lines.push(json!({"n": 2001}).to_string());
    bulk(port, &nr_lines);
    let (nr_before, _) = search_all(port, "never_refreshed", "");
    assert_eq!(
        nr_before, 0,
        "never_refreshed must stay empty before refresh"
    );

    create("overwrite_never_refreshed", 1);
    load_docs(port, "overwrite_never_refreshed", 10, "index");
    bulk(
        port,
        &[
            json!({"index": {"_index": "overwrite_never_refreshed", "_id": "3"}}).to_string(),
            json!({"n": 300}).to_string(),
        ],
    );
    let (ow_before, _) = search_all(port, "overwrite_never_refreshed", "");
    assert_eq!(
        ow_before, 0,
        "overwrite_never_refreshed must stay empty before refresh"
    );

    create("refreshed", 1);
    load_docs(port, "refreshed", 120, "index");
    assert_eq!(
        json_req(port, "POST", "/refreshed/_refresh", "").status,
        200
    );
    apply_mutations(port, "refreshed", &deletes);
    assert_eq!(
        json_req(port, "POST", "/refreshed/_refresh", "").status,
        200
    );
    let (ref_before, ref_seen) = search_all(port, "refreshed", "");
    assert_eq!(ref_before, 111);
    assert_eq!(ref_seen.get("1"), Some(&vec![2001]));

    create("flushed_then_ops", 1);
    load_docs(port, "flushed_then_ops", 120, "index");
    assert_eq!(
        json_req(port, "POST", "/flushed_then_ops/_flush", "").status,
        200
    );
    assert_eq!(
        json_req(port, "POST", "/flushed_then_ops/_refresh", "").status,
        200
    );
    apply_mutations(port, "flushed_then_ops", &deletes);
    let (fl_before, fl_seen) = search_all(port, "flushed_then_ops", "");
    assert_eq!(fl_before, 120);
    assert_eq!(fl_seen.get("1"), Some(&vec![1]));

    create("split_ops", 3);
    load_docs(port, "split_ops", 120, "index");
    assert_eq!(json_req(port, "POST", "/split_ops/_flush", "").status, 200);
    assert_eq!(
        json_req(port, "POST", "/split_ops/_refresh", "").status,
        200
    );
    apply_mutations(port, "split_ops", &deletes);

    let tpl = json!({
        "index_patterns": ["ds-logs"],
        "data_stream": {},
        "template": {
            "settings": {
                "number_of_shards": 1,
                "number_of_replicas": 0,
                "refresh_interval": "-1"
            },
            "mappings": {
                "properties": {
                    "@timestamp": {"type": "date"},
                    "n": {"type": "integer"}
                }
            }
        }
    });
    assert_eq!(
        json_req(
            port,
            "PUT",
            "/_index_template/ds-logs-tpl",
            &tpl.to_string()
        )
        .status,
        200
    );
    let ds_resp = json_req(port, "PUT", "/_data_stream/ds-logs", "");
    assert_eq!(ds_resp.status, 200, "create data stream: {}", ds_resp.body);
    load_docs(port, "ds-logs", 20, "create");
    assert_eq!(json_req(port, "POST", "/ds-logs/_flush", "").status, 200);
    assert_eq!(json_req(port, "POST", "/ds-logs/_refresh", "").status, 200);
    let mut ds_tail = Vec::new();
    for i in 20..25 {
        ds_tail
            .push(json!({"create": {"_index": "ds-logs", "_id": format!("tail-{i}")}}).to_string());
        ds_tail
            .push(json!({"@timestamp": format!("2026-12-26T00:01:{:02}Z", i), "n": i}).to_string());
    }
    bulk(port, &ds_tail);
    let (ds_before, _) = search_all(port, "ds-logs", "");
    assert_eq!(ds_before, 20);

    create("clean_flushed", 1);
    load_docs(port, "clean_flushed", 10, "index");
    assert_eq!(
        json_req(port, "POST", "/clean_flushed/_flush", "").status,
        200
    );
    assert_eq!(
        json_req(port, "POST", "/clean_flushed/_refresh", "").status,
        200
    );
    let clean_dir = data_dir
        .join("nodes")
        .join("0")
        .join("indices")
        .join(index_uuid(port, "clean_flushed"));
    let clean_commits_before = commit_files(&clean_dir);
    assert!(!clean_commits_before.is_empty());

    // First SIGKILL without flush or graceful shutdown.
    drop(child1);

    let (child2, port, wal2) = spawn_quorix(&config_path);
    assert!(wal2 > 0, "first restart must replay pending WAL records");
    assert_single_node_answers(port, "boot2");
    assert_no_uncommitted_segments(&data_dir, "boot2");
    assert_eq!(
        commit_files(&clean_dir),
        clean_commits_before,
        "clean shard must not write a new commit at startup"
    );
    let commits_after_b2 = commit_files(&data_dir);

    // Second SIGKILL with zero writes, refreshes, or flushes in between.
    drop(child2);

    let (child3, port, wal3) = spawn_quorix(&config_path);
    assert_eq!(
        wal3, 3,
        "boot3 should retain only the 3 delete-only WAL records on split_ops shard 0 (boot2={wal2})"
    );
    assert_single_node_answers(port, "boot3");
    assert_no_uncommitted_segments(&data_dir, "boot3");
    assert_eq!(
        commit_files(&data_dir),
        commits_after_b2,
        "boot3 must not write another commit manifest"
    );

    drop(child3);
}

#[test]
fn cluster_sigkill_restart_shows_replayed_ops_on_primary_and_replica_without_refresh() {
    let tmp = TempDir::new("cluster");
    let c1 = reserved_port();
    let d1 = reserved_port();
    let c2 = reserved_port();
    let d2 = reserved_port();
    let seeds = format!("[\"127.0.0.1:{c1}\", \"127.0.0.1:{c2}\"]");

    let (cfg1, data1) = write_cluster_node_cfg(
        &tmp.path,
        "restart-refresh-cluster",
        "n1",
        c1,
        d1,
        "[n1, n2]",
        &seeds,
    );
    let (cfg2, data2) = write_cluster_node_cfg(
        &tmp.path,
        "restart-refresh-cluster",
        "n2",
        c2,
        d2,
        "[n1, n2]",
        &seeds,
    );

    let (n1, p1, _) = spawn_quorix(&cfg1);
    let (n2, p2, _) = spawn_quorix(&cfg2);
    wait_cluster_health(p1, 2, 0);

    for name in ["orders", "never_refreshed_cluster"] {
        let body = json!({
            "settings": {
                "number_of_shards": 1,
                "number_of_replicas": 1,
                "refresh_interval": "-1"
            },
            "mappings": {"properties": {"n": {"type": "integer"}}}
        });
        let resp = json_req(p1, "PUT", &format!("/{name}"), &body.to_string());
        assert_eq!(resp.status, 200, "create {name}: {}", resp.body);
    }
    wait_cluster_health(p1, 2, 4);

    let shards_resp = json_req(p1, "GET", "/_cat/shards/orders?format=json", "");
    assert_eq!(shards_resp.status, 200, "{}", shards_resp.body);
    let roles: BTreeSet<String> = shards_resp
        .json()
        .as_array()
        .expect("shards array")
        .iter()
        .map(|s| s["prirep"].as_str().expect("prirep").to_owned())
        .collect();
    assert_eq!(roles, BTreeSet::from(["p".to_owned(), "r".to_owned()]));

    load_docs(p1, "orders", 60, "index");
    assert_eq!(json_req(p1, "POST", "/orders/_flush", "").status, 200);
    assert_eq!(json_req(p1, "POST", "/orders/_refresh", "").status, 200);
    for (label, port) in [("n1", p1), ("n2", p2)] {
        let (total, _) = search_all(port, "orders", "preference=_only_local");
        assert_eq!(total, 60, "{label} baseline orders");
    }

    let deletes: Vec<usize> = (0..60).step_by(10).collect();
    apply_mutations(p1, "orders", &deletes);
    for (label, port) in [("n1", p1), ("n2", p2)] {
        let (total, _) = search_all(port, "orders", "preference=_only_local");
        assert_eq!(
            total, 60,
            "{label} orders before kill must stay at baseline"
        );
    }

    load_docs(p1, "never_refreshed_cluster", 20, "index");
    bulk(
        p1,
        &[
            json!({"delete": {"_index": "never_refreshed_cluster", "_id": "0"}}).to_string(),
            json!({"delete": {"_index": "never_refreshed_cluster", "_id": "10"}}).to_string(),
            json!({"index": {"_index": "never_refreshed_cluster", "_id": "1"}}).to_string(),
            json!({"n": 1001}).to_string(),
        ],
    );
    for (label, port) in [("n1", p1), ("n2", p2)] {
        let (total, _) = search_all(port, "never_refreshed_cluster", "preference=_only_local");
        assert_eq!(
            total, 0,
            "{label} never_refreshed_cluster must stay empty before refresh"
        );
    }

    // SIGKILL both primary and replica without flush or graceful shutdown.
    drop(n1);
    drop(n2);

    let (n1, p1, wal1_b2) = spawn_quorix(&cfg1);
    let (n2, p2, wal2_b2) = spawn_quorix(&cfg2);
    wait_cluster_health(p1, 2, 4);
    wait_cluster_health(p2, 2, 4);
    assert!(
        wal1_b2 > 0 && wal2_b2 > 0,
        "both nodes must replay WAL on boot2"
    );

    for (label, port, data) in [("n1", p1, &data1), ("n2", p2, &data2)] {
        assert_orders_mutated(port, label, "boot2");
        let (nr_total, nr_seen) =
            search_all(port, "never_refreshed_cluster", "preference=_only_local");
        assert_eq!(nr_total, 18, "boot2: {label} never_refreshed_cluster");
        assert_no_duplicates(&format!("{label}:never_refreshed_cluster"), &nr_seen);
        assert!(!nr_seen.contains_key("0"));
        assert_eq!(nr_seen.get("1"), Some(&vec![1001]));
        assert_no_uncommitted_segments(data, &format!("{label}:boot2"));
    }

    let commits1_b2 = commit_files(&data1);
    let commits2_b2 = commit_files(&data2);

    // Kill both again with no writes in between: boot3 replays nothing uncovered and writes no
    // new commit manifests (retained ops above an older global_checkpoint may still sit in WAL).
    drop(n1);
    drop(n2);

    let (n1, p1, wal1_b3) = spawn_quorix(&cfg1);
    let (n2, p2, wal2_b3) = spawn_quorix(&cfg2);
    wait_cluster_health(p1, 2, 4);
    wait_cluster_health(p2, 2, 4);
    assert!(
        wal1_b3 <= wal1_b2,
        "n1 boot3 must not load more WAL records than boot2 ({wal1_b3} > {wal1_b2})"
    );
    assert!(
        wal2_b3 <= wal2_b2,
        "n2 boot3 must not load more WAL records than boot2 ({wal2_b3} > {wal2_b2})"
    );
    assert_eq!(
        commit_files(&data1),
        commits1_b2,
        "n1 boot3 must not write another commit after boot2 committed"
    );
    assert_eq!(
        commit_files(&data2),
        commits2_b2,
        "n2 boot3 must not write another commit after boot2 committed"
    );

    for (label, port, data) in [("n1", p1, &data1), ("n2", p2, &data2)] {
        assert_orders_mutated(port, label, "boot3");
        let (nr_total, nr_seen) =
            search_all(port, "never_refreshed_cluster", "preference=_only_local");
        assert_eq!(nr_total, 18, "boot3: {label} never_refreshed_cluster");
        assert_no_duplicates(&format!("{label}:never_refreshed_cluster"), &nr_seen);
        assert!(!nr_seen.contains_key("0"));
        assert_eq!(nr_seen.get("1"), Some(&vec![1001]));
        assert_no_uncommitted_segments(data, &format!("{label}:boot3"));
    }

    drop(n1);
    drop(n2);
}

#[test]
fn replica_only_sigkill_restarts_from_local_files_without_refresh() {
    let tmp = TempDir::new("replica-only");
    let c = [reserved_port(), reserved_port(), reserved_port()];
    let d = [reserved_port(), reserved_port(), reserved_port()];
    let seeds = format!(
        "[\"127.0.0.1:{}\", \"127.0.0.1:{}\", \"127.0.0.1:{}\"]",
        c[0], c[1], c[2]
    );
    let cfgs = [
        write_cluster_node_cfg(
            &tmp.path,
            "restart-refresh-replica",
            "n1",
            c[0],
            d[0],
            "[n1, n2, n3]",
            &seeds,
        ),
        write_cluster_node_cfg(
            &tmp.path,
            "restart-refresh-replica",
            "n2",
            c[1],
            d[1],
            "[n1, n2, n3]",
            &seeds,
        ),
        write_cluster_node_cfg(
            &tmp.path,
            "restart-refresh-replica",
            "n3",
            c[2],
            d[2],
            "[n1, n2, n3]",
            &seeds,
        ),
    ];

    let (guard1, p1, _) = spawn_quorix(&cfgs[0].0);
    let (guard2, p2, _) = spawn_quorix(&cfgs[1].0);
    let (guard3, p3, _) = spawn_quorix(&cfgs[2].0);
    wait_cluster_health(p1, 3, 0);

    let body = json!({
        "settings": {
            "number_of_shards": 1,
            "number_of_replicas": 2,
            "refresh_interval": "-1"
        },
        "mappings": {"properties": {"n": {"type": "integer"}}}
    });
    let resp = json_req(p1, "PUT", "/orders", &body.to_string());
    assert_eq!(resp.status, 200, "create orders: {}", resp.body);
    wait_cluster_health(p1, 3, 3);

    let shards_resp = json_req(p1, "GET", "/_cat/shards/orders?format=json", "");
    assert_eq!(shards_resp.status, 200, "{}", shards_resp.body);
    let shards = shards_resp.json();
    let shards = shards.as_array().expect("shards array");
    let primary_name = shards
        .iter()
        .find(|s| s["prirep"] == "p")
        .and_then(|s| s["node"].as_str())
        .expect("primary node")
        .to_owned();
    let replica_name = shards
        .iter()
        .find(|s| s["prirep"] == "r")
        .and_then(|s| s["node"].as_str())
        .expect("replica node")
        .to_owned();
    let idx_of = |name: &str| match name {
        "n1" => 0,
        "n2" => 1,
        "n3" => 2,
        other => panic!("unexpected node name {other}"),
    };
    let primary_idx = idx_of(&primary_name);
    let replica_idx = idx_of(&replica_name);
    let ports = [p1, p2, p3];
    let primary_port = ports[primary_idx];
    let primary_commits_before = commit_files(&cfgs[primary_idx].1);

    load_docs(primary_port, "orders", 60, "index");
    assert_eq!(
        json_req(primary_port, "POST", "/orders/_flush", "").status,
        200
    );
    assert_eq!(
        json_req(primary_port, "POST", "/orders/_refresh", "").status,
        200
    );
    let deletes: Vec<usize> = (0..60).step_by(10).collect();
    apply_mutations(primary_port, "orders", &deletes);
    for (idx, port) in ports.iter().enumerate() {
        let (total, _) = search_all(*port, "orders", "preference=_only_local");
        assert_eq!(total, 60, "n{} orders before replica kill", idx + 1);
    }

    // SIGKILL only the chosen replica while the primary and other replica stay up.
    let mut guards: [Option<ChildGuard>; 3] = [Some(guard1), Some(guard2), Some(guard3)];
    guards[replica_idx] = None;
    let primary_commits_after_writes = commit_files(&cfgs[primary_idx].1);
    assert!(primary_commits_after_writes.len() >= primary_commits_before.len());

    let (rep_guard, rep_port, rep_wal2) = spawn_quorix(&cfgs[replica_idx].0);
    guards[replica_idx] = Some(rep_guard);
    wait_cluster_health(primary_port, 3, 3);
    wait_cluster_health(rep_port, 3, 3);
    assert!(
        rep_wal2 > 0,
        "restarted replica must replay its own local WAL"
    );
    assert_eq!(
        commit_files(&cfgs[primary_idx].1),
        primary_commits_after_writes,
        "primary must not serve a peer recovery commit while replica opens locally"
    );
    // Verify via per-shard stats (which read PublishedReaders directly) because
    // `forward/mod.rs:1165` can forward `preference=_only_local` off a freshly rejoined node
    // before its leader lease catches up.
    assert_replica_published_docs(rep_port, &replica_name, 55, 8, 1, "replica_boot2");
    assert_no_uncommitted_segments(&cfgs[replica_idx].1, "replica_boot2");

    let replica_commits_b2 = commit_files(&cfgs[replica_idx].1);

    // Kill the replica a second time with no writes in between: boot3 commits nothing further
    // (retained ops above an older global_checkpoint may still sit in WAL).
    guards[replica_idx] = None;
    let (rep_guard, rep_port, rep_wal3) = spawn_quorix(&cfgs[replica_idx].0);
    guards[replica_idx] = Some(rep_guard);
    wait_cluster_health(primary_port, 3, 3);
    wait_cluster_health(rep_port, 3, 3);
    assert!(
        rep_wal3 <= rep_wal2,
        "replica boot3 must not load more WAL records than boot2 ({rep_wal3} > {rep_wal2})"
    );
    assert_eq!(
        commit_files(&cfgs[replica_idx].1),
        replica_commits_b2,
        "replica boot3 must not write another commit after boot2 committed"
    );
    assert_replica_published_docs(rep_port, &replica_name, 55, 8, 0, "replica_boot3");
    assert_no_uncommitted_segments(&cfgs[replica_idx].1, "replica_boot3");

    drop(guards);
}
