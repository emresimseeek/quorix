//! Double-crash WAL/segment recovery test (`H-2`).
//!
//! Boot 1 writes doc A and flushes it into a committed `.qseg` + `commit_*.qmeta` snapshot,
//! then is killed with SIGKILL. Boot 2 restores A, writes doc B (WAL-fsync only, no flush), and is
//! killed again. Boot 3 must recover BOTH A (from segments) and B (from the trailing WAL) and
//! continue assigning strictly increasing `_seq_no` values.

#![deny(unsafe_code)]
#![cfg(not(miri))]

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use serde_json::{Value, json};

const BIN: &str = env!("CARGO_BIN_EXE_quorix");

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(label: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(1);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "quorix-double-crash-{label}-{}-{id}",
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

fn free_port() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
    listener.local_addr().expect("local_addr").port()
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

fn http_request(port: u16, method: &str, path: &str, body: &str) -> std::io::Result<HttpResp> {
    let mut stream = TcpStream::connect(("127.0.0.1", port))?;
    stream.set_read_timeout(Some(Duration::from_secs(30)))?;
    stream.set_write_timeout(Some(Duration::from_secs(30)))?;
    let req = format!(
        "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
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

fn spawn_quorix(config_path: &Path, port: u16) -> ChildGuard {
    let child = Command::new(BIN)
        .args([
            "--config",
            config_path.to_str().expect("utf-8 config path"),
            "-E",
            &format!("http.port={port}"),
        ])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn quorix binary");
    ChildGuard(child)
}

fn wait_until_ready(port: u16, timeout: Duration) {
    let deadline = Instant::now() + timeout;
    while Instant::now() < deadline {
        if let Ok(resp) = http_request(port, "GET", "/", "")
            && resp.status == 200
        {
            return;
        }
        thread::sleep(Duration::from_millis(50));
    }
    panic!("quorix did not become ready on port {port} within {timeout:?}");
}

fn crash(child: ChildGuard) {
    // SIGKILL: no graceful flush / WAL shutdown must happen.
    drop(child);
}

#[test]
fn double_crash_preserves_flushed_and_wal_docs_with_monotonic_seq_no() {
    let tmp = TempDir::new("recovery");
    let data_dir = tmp.path.join("data");
    let config_path = tmp.path.join("quorix.yml");
    std::fs::write(
        &config_path,
        format!(
            "cluster.name: double-crash-cluster\n\
             node.name: double-crash-node\n\
             node.roles: [cluster_manager, data, ingest]\n\
             network.host: 127.0.0.1\n\
             path.data: {}\n\
             plugins.security.disabled: true\n",
            data_dir.display()
        ),
    )
    .expect("write config");

    let port = free_port();

    // Boot 1: write doc A and durably flush it into a committed segment.
    let child1 = spawn_quorix(&config_path, port);
    wait_until_ready(port, Duration::from_secs(60));
    let put_a = http_request(
        port,
        "PUT",
        "/crash/_doc/a?refresh=true",
        &json!({"msg": "doc A"}).to_string(),
    )
    .expect("PUT doc A");
    assert!(
        put_a.status == 200 || put_a.status == 201,
        "PUT doc A failed: {} {}",
        put_a.status,
        put_a.body
    );
    let seq_a = put_a.json()["_seq_no"].as_i64().expect("seq_no for A");
    let flush_a = http_request(port, "POST", "/crash/_flush", "").expect("flush");
    assert_eq!(flush_a.status, 200, "flush failed: {}", flush_a.body);
    crash(child1);

    // Boot 2: A is recovered from segments; write doc B only to the WAL (no flush), then crash.
    let child2 = spawn_quorix(&config_path, port);
    wait_until_ready(port, Duration::from_secs(60));
    let get_a = http_request(port, "GET", "/crash/_doc/a", "").expect("GET doc A boot2");
    assert_eq!(
        get_a.status, 200,
        "doc A missing after first crash: {}",
        get_a.body
    );
    assert_eq!(get_a.json()["_source"]["msg"], "doc A");

    let put_b = http_request(
        port,
        "PUT",
        "/crash/_doc/b",
        &json!({"msg": "doc B"}).to_string(),
    )
    .expect("PUT doc B");
    assert!(
        put_b.status == 200 || put_b.status == 201,
        "PUT doc B failed: {} {}",
        put_b.status,
        put_b.body
    );
    let seq_b = put_b.json()["_seq_no"].as_i64().expect("seq_no for B");
    assert!(
        seq_b > seq_a,
        "seq_no must advance after restart: A={seq_a}, B={seq_b}"
    );
    crash(child2);

    // Boot 3: both A (segment) and B (WAL replay) survive, and the next seq_no continues upward.
    let child3 = spawn_quorix(&config_path, port);
    wait_until_ready(port, Duration::from_secs(60));
    let get_a = http_request(port, "GET", "/crash/_doc/a", "").expect("GET doc A boot3");
    assert_eq!(
        get_a.status, 200,
        "doc A missing after second crash: {}",
        get_a.body
    );
    assert_eq!(get_a.json()["_source"]["msg"], "doc A");

    let get_b = http_request(port, "GET", "/crash/_doc/b", "").expect("GET doc B boot3");
    assert_eq!(
        get_b.status, 200,
        "doc B missing after second crash: {}",
        get_b.body
    );
    assert_eq!(get_b.json()["_source"]["msg"], "doc B");
    let replayed_seq_b = get_b.json()["_seq_no"].as_i64().expect("replayed seq_no B");
    assert!(
        replayed_seq_b > seq_a,
        "replayed B seq_no must stay above A: A={seq_a}, B={replayed_seq_b}"
    );

    let put_c = http_request(
        port,
        "PUT",
        "/crash/_doc/c?refresh=true",
        &json!({"msg": "doc C"}).to_string(),
    )
    .expect("PUT doc C");
    assert!(
        put_c.status == 200 || put_c.status == 201,
        "PUT doc C failed: {} {}",
        put_c.status,
        put_c.body
    );
    let seq_c = put_c.json()["_seq_no"].as_i64().expect("seq_no for C");
    assert!(
        seq_c > replayed_seq_b && seq_c > seq_b,
        "post-recovery seq_no must be strictly monotonic: A={seq_a}, B={seq_b}, replayedB={replayed_seq_b}, C={seq_c}"
    );

    let search = http_request(
        port,
        "POST",
        "/crash/_search",
        &json!({"query": {"match_all": {}}, "size": 10}).to_string(),
    )
    .expect("search after recovery");
    assert_eq!(search.status, 200, "{}", search.body);
    assert_eq!(search.json()["hits"]["total"]["value"], 3);

    crash(child3);
}

fn find_files_with_suffix(dir: &Path, suffix: &str, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            find_files_with_suffix(&path, suffix, out);
        } else if path
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.ends_with(suffix))
        {
            out.push(path);
        }
    }
}

/// Deletes and overwrites of published documents are persisted in a `.del` file by the flush
/// commit: after a crash the same documents are live, whether or not the WAL still holds the
/// delete records.
#[test]
fn flushed_deletes_survive_a_crash_with_the_same_document_count() {
    let tmp = TempDir::new("live-docs");
    let data_dir = tmp.path.join("data");
    let config_path = tmp.path.join("quorix.yml");
    std::fs::write(
        &config_path,
        format!(
            "cluster.name: live-docs-cluster\n\
             node.name: live-docs-node\n\
             node.roles: [cluster_manager, data, ingest]\n\
             network.host: 127.0.0.1\n\
             path.data: {}\n\
             plugins.security.disabled: true\n",
            data_dir.display()
        ),
    )
    .expect("write config");
    let port = free_port();

    let count = |port: u16| -> i64 {
        let resp = http_request(port, "GET", "/live/_count", "").expect("count");
        assert_eq!(resp.status, 200, "{}", resp.body);
        resp.json()["count"].as_i64().expect("count value")
    };

    // Boot 1: three documents in a segment, then a delete and an overwrite of published ones.
    let child1 = spawn_quorix(&config_path, port);
    wait_until_ready(port, Duration::from_secs(60));
    for id in ["a", "b", "c"] {
        let put = http_request(
            port,
            "PUT",
            &format!("/live/_doc/{id}?refresh=true"),
            &json!({"msg": format!("doc {id}")}).to_string(),
        )
        .expect("PUT doc");
        assert!(put.status == 200 || put.status == 201, "{}", put.body);
    }
    let flush = http_request(port, "POST", "/live/_flush", "").expect("flush");
    assert_eq!(flush.status, 200, "{}", flush.body);
    let del = http_request(port, "DELETE", "/live/_doc/b?refresh=true", "").expect("delete");
    assert_eq!(del.status, 200, "{}", del.body);
    let overwrite = http_request(
        port,
        "PUT",
        "/live/_doc/c?refresh=true",
        &json!({"msg": "doc c v2"}).to_string(),
    )
    .expect("overwrite");
    assert!(
        overwrite.status == 200 || overwrite.status == 201,
        "{}",
        overwrite.body
    );
    let flush = http_request(port, "POST", "/live/_flush", "").expect("flush deletes");
    assert_eq!(flush.status, 200, "{}", flush.body);
    let before = count(port);
    assert_eq!(before, 2);
    let mut del_files = Vec::new();
    find_files_with_suffix(&data_dir, ".del", &mut del_files);
    assert!(
        !del_files.is_empty(),
        "the flush commit wrote a live-docs file"
    );
    crash(child1);

    // Boot 2: the segments plus their live docs give the same count; the deleted document is
    // gone and the overwritten one has its new version.
    let child2 = spawn_quorix(&config_path, port);
    wait_until_ready(port, Duration::from_secs(60));
    assert_eq!(count(port), before);
    let get_b = http_request(port, "GET", "/live/_doc/b", "").expect("GET b");
    assert_eq!(get_b.status, 404, "{}", get_b.body);
    let get_c = http_request(port, "GET", "/live/_doc/c", "").expect("GET c");
    assert_eq!(get_c.status, 200, "{}", get_c.body);
    assert_eq!(get_c.json()["_source"]["msg"], "doc c v2");
    crash(child2);
}
