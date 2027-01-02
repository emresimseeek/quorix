//! Every kind of file of a shard damaged, cut short and missing: after the start either every
//! confirmed write is there or the shard is closed with a reason. Never fewer documents and green.

#![deny(unsafe_code)]
#![cfg(not(miri))]

use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::process::Child;

use quorix_cli::http_request;
use serde_json::{Value, json};

use crate::cluster_support::TempDir;
use crate::server_process;

struct Server(Child, SocketAddr);

impl Server {
    fn start(dir: &Path) -> Self {
        let config = dir.join("quorix.yml");
        std::fs::write(
            &config,
            format!(
                "network.host: 127.0.0.1\npath.data: {}\nplugins.security.disabled: true\n{}",
                dir.join("data").display(),
                quorix_cli::config::TEST_DISK_WATERMARKS_YML
            ),
        )
        .expect("write the config");
        let (child, port) = server_process::start(&config);
        Self(child, SocketAddr::from(([127, 0, 0, 1], port)))
    }

    async fn call(&self, method: &str, path: &str, body: &str) -> (u16, Value) {
        let reply = http_request(self.1, method, path, body)
            .await
            .expect("http request");
        (reply.status, reply.json().unwrap_or(Value::Null))
    }
}

impl Drop for Server {
    /// A kill: what was confirmed and not flushed is in the log only.
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn copy(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).expect("create");
    for entry in std::fs::read_dir(from).expect("read") {
        let entry = entry.expect("entry");
        let target = to.join(entry.file_name());
        if entry.path().is_dir() {
            copy(&entry.path(), &target);
        } else {
            std::fs::copy(entry.path(), target).expect("copy");
        }
    }
}

/// The last file of `dir`, by name, whose name has `prefix` and `suffix`.
fn last(dir: &Path, prefix: &str, suffix: &str) -> PathBuf {
    let mut found: Vec<PathBuf> = std::fs::read_dir(dir)
        .expect("read")
        .map(|entry| entry.expect("entry").path())
        .filter(|path| {
            let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
            name.starts_with(prefix) && name.ends_with(suffix)
        })
        .collect();
    found.sort();
    found
        .pop()
        .unwrap_or_else(|| panic!("no {prefix}*{suffix} in {}", dir.display()))
}

/// The bytes of a log up to the zeros it was made with.
fn used(bytes: &[u8]) -> usize {
    bytes.iter().rposition(|b| *b != 0).map_or(0, |at| at + 1)
}

fn overwrite(file: &Path, at: usize) {
    let mut bytes = std::fs::read(file).expect("read");
    let end = (at + 24).min(bytes.len());
    bytes[at..end].fill(b'X');
    std::fs::write(file, bytes).expect("write");
}

fn truncate(file: &Path, len: usize) {
    let mut bytes = std::fs::read(file).expect("read");
    bytes.truncate(len);
    std::fs::write(file, bytes).expect("write");
}

fn remove(path: &Path) {
    if path.is_dir() {
        std::fs::remove_dir_all(path).expect("remove");
    } else {
        std::fs::remove_file(path).expect("remove");
    }
}

#[derive(Clone, Copy, Debug)]
enum Harm {
    Damaged,
    CutShort,
    Missing,
}

/// Losses the node cannot see: nothing on disk says how far the log was confirmed, so a log
/// that ends early looks like one that a crash cut off in the middle of a write.
const NOT_SEEN: [&str; 5] = [
    "log middle, CutShort",
    "log middle, Missing",
    "log tail, Damaged",
    "log tail, CutShort",
    "log tail, Missing",
];

const KINDS: [&str; 7] = [
    "commit",
    "segment",
    "deletes",
    "log middle",
    "log tail",
    "directory",
    "swap directory",
];

fn harm(shard: &Path, kind: &str, harm: Harm) {
    let file = |path: PathBuf| match harm {
        Harm::Damaged => {
            let len = std::fs::metadata(&path).expect("stat").len() as usize;
            overwrite(&path, len / 2);
        }
        Harm::CutShort => {
            let len = std::fs::metadata(&path).expect("stat").len() as usize;
            truncate(&path, len / 2);
        }
        Harm::Missing => remove(&path),
    };
    let directory = |dir: &Path| match harm {
        // A file in its place, emptied, and gone.
        Harm::Damaged => {
            remove(dir);
            std::fs::write(dir, b"X").expect("write");
        }
        Harm::CutShort => {
            remove(dir);
            std::fs::create_dir(dir).expect("create");
        }
        Harm::Missing => remove(dir),
    };
    match kind {
        "commit" => file(last(shard, "commit_", ".qmeta")),
        "segment" => file(last(shard, "seg_", ".qseg")),
        "deletes" => file(last(shard, "seg_", ".del")),
        "log middle" | "log tail" => {
            let log = last(&shard.join("wal"), "wal_0", ".qwal");
            let len = used(&std::fs::read(&log).expect("read"));
            let at = if kind == "log middle" {
                len / 2
            } else {
                len.saturating_sub(40)
            };
            match harm {
                Harm::Damaged => overwrite(&log, at),
                Harm::CutShort => truncate(&log, at),
                Harm::Missing => remove(&log),
            }
        }
        "directory" => directory(shard),
        // A swap of directories that was interrupted after the old one was moved aside.
        _ => {
            let aside = shard.with_file_name("0.replaced");
            std::fs::rename(shard, &aside).expect("rename");
            directory(&aside);
        }
    }
}

/// Writes documents through flushes, a delete and a log tail, then kills the node.
async fn write(dir: &Path) -> PathBuf {
    let node = Server::start(dir);
    let settings = r#"{"settings":{"index.refresh_interval":"-1","index.number_of_replicas":0}}"#;
    assert_eq!(node.call("PUT", "/a", settings).await.0, 200);
    for id in 1..=8 {
        let (status, reply) = node
            .call("PUT", &format!("/a/_doc/{id}"), r#"{"t":"x"}"#)
            .await;
        assert_eq!(status, 201, "{reply}");
        if id == 3 || id == 6 {
            assert_eq!(node.call("POST", "/a/_flush", "").await.0, 200);
        }
        if id == 6 {
            assert_eq!(node.call("DELETE", "/a/_doc/2", "").await.0, 200);
            assert_eq!(node.call("POST", "/a/_flush", "").await.0, 200);
        }
    }
    let indices = dir.join("data/nodes/0/indices");
    let index = std::fs::read_dir(indices).expect("indices").next();
    index.expect("one index").expect("entry").path().join("0")
}

/// `None` when the node keeps the promise, else what it shows.
async fn broken(dir: &Path) -> Option<String> {
    let node = Server::start(dir);
    let (_, health) = node.call("GET", "/_cluster/health?timeout=1s", "").await;
    if health["status"] == "red" {
        let body = r#"{"index":"a","shard":0,"primary":true}"#;
        let (_, why) = node
            .call("POST", "/_cluster/allocation/explain", body)
            .await;
        // Another change of the cluster state must not put an empty shard in its place.
        node.call("PUT", "/b", "").await;
        let (_, now) = node.call("GET", "/_cluster/health/a?timeout=1s", "").await;
        if now["status"] != "red" {
            return Some(format!("no longer red after another index: {now}"));
        }
        return (!why["unassigned_info"]["details"].is_string())
            .then(|| format!("red without a reason: {why}"));
    }
    let mut wrong = Vec::new();
    for id in 1..=8 {
        let (status, _) = node.call("GET", &format!("/a/_doc/{id}"), "").await;
        let expected = if id == 2 { 404 } else { 200 };
        if status != expected {
            wrong.push(json!({ "id": id, "status": status }));
        }
    }
    let (_, count) = node.call("GET", "/a/_count", "").await;
    (!wrong.is_empty()).then(|| {
        format!(
            "{} with count {} and {wrong:?}",
            health["status"], count["count"]
        )
    })
}

#[tokio::test(flavor = "multi_thread")]
async fn no_harm_to_a_file_of_a_shard_loses_documents_silently() {
    let pristine = TempDir::new("matrix");
    let shard = write(&pristine.0).await;
    let relative = shard.strip_prefix(&pristine.0).expect("inside");
    let mut findings = Vec::new();
    for kind in KINDS {
        for way in [Harm::Damaged, Harm::CutShort, Harm::Missing] {
            let case = TempDir::new("matrix-case");
            copy(&pristine.0.join("data"), &case.0.join("data"));
            harm(&case.0.join(relative), kind, way);
            if let Some(shown) = broken(&case.0).await {
                findings.push((format!("{kind}, {way:?}"), shown));
            }
        }
    }
    let cases: Vec<&str> = findings.iter().map(|(case, _)| case.as_str()).collect();
    assert_eq!(cases, NOT_SEEN, "{findings:#?}");
}
