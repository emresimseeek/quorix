//! A simulated single node: the real server on real files and real HTTP, driven by one seeded
//! sequence of requests, kills, losses of power and disk faults.
//!
//! The rules: a confirmed write is there exactly once with its last content, a deleted document
//! does not come back, nothing healthy is refused, a snapshot that succeeded restores what it
//! held, and WAL files stay within a bound.
//!
//! `SIM_SEEDS` sets the number of seeds (64 in the normal run, thousands for a long one),
//! `SIM_START` the first one, `SIM_STEPS` the requests of a
//! seed. A failure prints its seed; the same seed gives the same requests and, as far as threads
//! allow, faults at the same syncs.
//!
//! What it cannot see: orders inside the server that no request and no sync separates, such as a
//! write that has its sequence number and is not yet buffered while a later one is applied. The
//! tests of the engine cover those, `merge_with_unpersistable_dirty_delete_persists_durable_carried_deletes`
//! among them; neither replaces the other.

pub mod disk;

use std::collections::BTreeMap;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use quorix_cli::{NodeConfig, QuorixNode, http_request};
use serde_json::{Value, json};

use self::disk::{Counters, Disk, Image, Rng};

const INDEX: &str = "t";
const IDS: u64 = 12;
const WAL_FILE_BYTES: u64 = 16 * 1024;
/// WAL files that may stay after a flush: those of the largest request and the one in use.
const WAL_FILES_AFTER_FLUSH: usize = 8;
/// Hang guard of a wait for a state.
const WAIT: Duration = Duration::from_secs(30);

/// What a document may hold: `None` is "not there".
type Content = Option<u64>;

#[derive(Default, Clone)]
struct Doc {
    confirmed: Content,
    /// Writes after the confirmed one, with whether each was answered with success.
    pending: Vec<(Content, bool)>,
}

impl Doc {
    /// What a reader of the running node may see.
    fn live(&self) -> Vec<Content> {
        match self.pending.iter().rposition(|(_, acked)| *acked) {
            Some(at) => self.pending[at..].iter().map(|(c, _)| *c).collect(),
            None => std::iter::once(self.confirmed)
                .chain(self.pending.iter().map(|(c, _)| *c))
                .collect(),
        }
    }

    /// What may be there after a crash.
    fn recovered(&self) -> Vec<Content> {
        std::iter::once(self.confirmed)
            .chain(self.pending.iter().map(|(c, _)| *c))
            .collect()
    }
}

struct TempDir(PathBuf);

impl TempDir {
    fn new(seed: u64) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(1);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "quorix-node-sim-{}-{seed}-{id}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).expect("create temp dir");
        // The server resolves links (`/var` on macOS), and the disk model compares paths.
        Self(path.canonicalize().expect("temp dir"))
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

struct Sim {
    seed: u64,
    rng: Rng,
    /// Removed when the run is dropped.
    _dir: TempDir,
    disk: Arc<Disk>,
    node: Option<(QuorixNode, SocketAddr)>,
    docs: Vec<Doc>,
    next_value: u64,
    asynchronous: bool,
    /// A fault is armed or has happened since the last start: a refusal can be its effect.
    faulted: bool,
    /// A write or sync of the disk may fail. The shard is then opened again, which may drop
    /// what asynchronous durability had not written yet, as after a crash.
    disk_fault: bool,
    snapshots: Vec<(String, BTreeMap<String, u64>)>,
    snapshot_count: u64,
    log: Vec<String>,
}

type Check = Result<(), String>;

impl Sim {
    fn new(seed: u64, dir: TempDir, disk: Arc<Disk>) -> Self {
        Self {
            seed,
            rng: Rng(seed),
            _dir: dir,
            disk,
            node: None,
            docs: vec![Doc::default(); IDS as usize],
            next_value: 0,
            asynchronous: false,
            faulted: false,
            disk_fault: false,
            snapshots: Vec::new(),
            snapshot_count: 0,
            log: Vec::new(),
        }
    }

    /// A merge runs on its own thread; gives it the time to reach the sync it is held at.
    async fn wait_for_held_merge(&self) {
        for _ in 0..50 {
            if self.disk.merge_segment.holds() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    }

    async fn create_index(&self) -> Check {
        let settings = r#"{"settings":{"number_of_shards":1,"number_of_replicas":0,"refresh_interval":"-1"},
            "mappings":{"properties":{"v":{"type":"long"},"pad":{"type":"keyword","index":false,"doc_values":false}}}}"#;
        let (status, body) = self.call("PUT", &format!("/{INDEX}"), settings).await;
        if status != 200 {
            return Err(format!("create index: {status} {body}"));
        }
        Ok(())
    }

    fn config(&self) -> NodeConfig {
        NodeConfig {
            cluster_name: "sim".to_owned(),
            node_name: "sim-node".to_owned(),
            path_data: vec![self.disk.root().join("data")],
            path_repo: vec![self.disk.root().join("repos")],
            network_host: "127.0.0.1".to_owned(),
            http_port: 0,
            disk_watermarks: quorix_cli::DiskWatermarks::disabled_for_tests(),
            ..NodeConfig::default()
        }
    }

    fn note(&mut self, line: String) {
        self.log.push(line);
    }

    async fn call(&self, method: &str, path: &str, body: &str) -> (u16, Value) {
        let Some((_, addr)) = &self.node else {
            return (0, Value::Null);
        };
        match tokio::time::timeout(WAIT, http_request(*addr, method, path, body)).await {
            Ok(Ok(reply)) => (reply.status, reply.json().unwrap_or(Value::Null)),
            Ok(Err(err)) => (0, json!({ "error": err.to_string() })),
            Err(_) => (0, json!({ "error": "no answer within the hang guard" })),
        }
    }

    fn power(&self) -> bool {
        !self.disk.power_is_off()
    }

    async fn start_once(&mut self) -> Result<(), String> {
        std::fs::create_dir_all(self.disk.root().join("repos")).map_err(|e| e.to_string())?;
        self.disk.doing("start");
        let node = QuorixNode::start(self.config())
            .await
            .map_err(|e| e.to_string())?;
        let addr = node.local_addr();
        self.node = Some((node, addr));
        Ok(())
    }

    async fn stop(&mut self) {
        if let Some((node, _)) = self.node.take() {
            // The directory is put back afterwards, so what the stop writes does not count.
            let _ = node.shutdown_gracefully(Duration::from_secs(10)).await;
        }
    }

    /// Stops the node, puts `image` in place and starts again, sometimes with a second fault
    /// during the recovery.
    async fn crash(&mut self, image: Image) -> Check {
        // A power cut that struck before the process was killed decides what is left.
        let image = self.disk.take_after_cut().unwrap_or(image);
        // An armed fault must not fire while the old node stops.
        self.disk.heal();
        self.stop().await;
        self.disk.restore(&image);
        let mut with_fault = self.rng.one_in(5);
        loop {
            if with_fault {
                if self.rng.one_in(4) {
                    self.disk.set_full(true);
                    self.note("full disk at start".to_owned());
                } else {
                    let at = 1 + self.rng.below(12);
                    self.disk.cut_in(at);
                    self.note(format!("power cut armed at sync {at} of the start"));
                }
            }
            let started = self.start_once().await;
            if let Some(image) = self.disk.take_after_cut() {
                self.note("power lost during the start".to_owned());
                self.disk.count("second_crash_during_start");
                self.stop().await;
                self.disk.restore(&image);
                with_fault = false;
                continue;
            }
            self.disk.heal();
            match started {
                Ok(()) => break,
                Err(err) if with_fault => {
                    self.note(format!("start refused under a fault: {err}"));
                    self.stop().await;
                    with_fault = false;
                }
                Err(err) => return Err(format!("a healthy node does not start: {err}")),
            }
        }
        self.faulted = false;
        self.disk_fault = false;
        self.wait_green().await?;
        self.verify(true).await
    }

    async fn wait_green(&mut self) -> Check {
        let deadline = tokio::time::Instant::now() + WAIT;
        loop {
            let (status, health) = self
                .call(
                    "GET",
                    "/_cluster/health?wait_for_status=green&timeout=1s",
                    "",
                )
                .await;
            if status == 200 && health["status"] == "green" {
                return Ok(());
            }
            if tokio::time::Instant::now() > deadline {
                return Err(format!("the node does not get green: {status} {health}"));
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    }

    async fn read(&mut self, index: &str) -> Result<BTreeMap<String, u64>, String> {
        let (status, body) = self.call("POST", &format!("/{index}/_refresh"), "").await;
        if status != 200 || body["_shards"]["failed"] != 0 {
            return Err(format!("refresh of {index} refused: {status} {body}"));
        }
        let (status, body) = self
            .call(
                "POST",
                &format!("/{index}/_search"),
                r#"{"size":100,"track_total_hits":true,"_source":["v"]}"#,
            )
            .await;
        if status != 200 || body["_shards"]["failed"] != 0 {
            return Err(format!("search of {index} refused: {status} {body}"));
        }
        let hits = body["hits"]["hits"].as_array().cloned().unwrap_or_default();
        let mut found = BTreeMap::new();
        for hit in &hits {
            let id = hit["_id"].as_str().unwrap_or_default().to_owned();
            let v = hit["_source"]["v"].as_u64().unwrap_or(u64::MAX);
            if found.insert(id.clone(), v).is_some() {
                return Err(format!("document {id} is there twice"));
            }
        }
        if body["hits"]["total"]["value"] != found.len() {
            return Err(format!(
                "{} hits, total {}",
                found.len(),
                body["hits"]["total"]
            ));
        }
        Ok(found)
    }

    async fn verify(&mut self, after_crash: bool) -> Check {
        let found = self.read(INDEX).await?;
        if !self.power() {
            return Ok(());
        }
        for (n, doc) in self.docs.iter_mut().enumerate() {
            let id = format!("d{n}");
            let seen = found.get(&id).copied();
            let allowed = if after_crash {
                doc.recovered()
            } else {
                doc.live()
            };
            if !allowed.contains(&seen) {
                return Err(format!(
                    "{id} holds {seen:?} {}, allowed {allowed:?} (confirmed {:?}, later {:?})",
                    if after_crash {
                        "after a crash"
                    } else {
                        "while running"
                    },
                    doc.confirmed,
                    doc.pending
                ));
            }
            if after_crash {
                doc.confirmed = seen;
                doc.pending.clear();
            }
        }
        Ok(())
    }

    async fn bulk(&mut self, large: bool) -> Check {
        self.bulk_of(large, 4).await
    }

    /// A bulk request in which one write in `one_delete_in` is a delete.
    async fn bulk_of(&mut self, large: bool, one_delete_in: u64) -> Check {
        if !large && self.rng.one_in(3) {
            return self.single_write(one_delete_in).await;
        }
        let (body, writes) = self.request(large, one_delete_in, (0, 1));
        self.disk.doing("write");
        let (status, reply) = self.call("POST", &format!("/{INDEX}/_bulk"), &body).await;
        self.record(status, &reply, writes)
    }

    /// Two or three clients write at once. Each has its own documents, so what each one was
    /// told stays true whatever order the server takes them in.
    async fn concurrent_bulks(&mut self) -> Check {
        let Some((_, addr)) = &self.node else {
            return Ok(());
        };
        let addr = *addr;
        let clients = 2 + self.rng.below(2);
        let requests: Vec<_> = (0..clients)
            .map(|client| self.request(false, 4, (client, clients)))
            .collect();
        self.disk.count("concurrent_writes");
        self.disk.doing("write");
        let running: Vec<_> = requests
            .into_iter()
            .map(|(body, writes)| {
                let reply = tokio::spawn(async move {
                    let path = format!("/{INDEX}/_bulk");
                    tokio::time::timeout(WAIT, http_request(addr, "POST", &path, &body)).await
                });
                (reply, writes)
            })
            .collect();
        for (reply, writes) in running {
            let (status, body) = match reply.await.map_err(|e| e.to_string())? {
                Ok(Ok(r)) => (r.status, r.json().unwrap_or(Value::Null)),
                _ => (0, Value::Null),
            };
            self.record(status, &body, writes)?;
        }
        Ok(())
    }

    /// The body of a bulk request of client `client` of `clients`, and what it writes.
    fn request(
        &mut self,
        large: bool,
        one_delete_in: u64,
        (client, clients): (u64, u64),
    ) -> (String, Vec<(usize, Content)>) {
        let count = if large {
            1 + self.rng.below(3)
        } else {
            1 + self.rng.below(5)
        };
        let mut body = String::new();
        let mut writes = Vec::new();
        for _ in 0..count {
            let n = client + clients * self.rng.below(IDS / clients);
            let delete = self.rng.one_in(one_delete_in);
            if delete {
                body.push_str(&format!("{{\"delete\":{{\"_id\":\"d{n}\"}}}}\n"));
                writes.push((n as usize, None));
            } else {
                self.next_value += 1;
                let pad = if large {
                    9_000 + self.rng.below(21_000)
                } else {
                    self.rng.below(200)
                };
                body.push_str(&format!(
                    "{{\"index\":{{\"_id\":\"d{n}\"}}}}\n{{\"v\":{},\"pad\":\"{}\"}}\n",
                    self.next_value,
                    "x".repeat(pad as usize)
                ));
                writes.push((n as usize, Some(self.next_value)));
            }
        }
        if large {
            self.disk.count("large_request");
        }
        if self.asynchronous {
            self.disk.count("asynchronous_write");
        }
        (body, writes)
    }

    /// One write by the API for single documents, which takes its own way to the log.
    async fn single_write(&mut self, one_delete_in: u64) -> Check {
        let n = self.rng.below(IDS);
        let content = if self.rng.one_in(one_delete_in) {
            None
        } else {
            self.next_value += 1;
            Some(self.next_value)
        };
        self.disk.count("single_write");
        self.disk.doing("write");
        let (status, reply) = self.write_one(n, content).await;
        let kind = if content.is_some() { "index" } else { "delete" };
        // As the items of a `_bulk` answer, which the model reads.
        let taken = matches!(status, 200 | 201) || reply["result"] == "not_found";
        let item = json!({kind: {"status": status, "result": reply["result"]}});
        let as_bulk = json!({"errors": !taken, "items": [item]});
        let status = if taken { 200 } else { status };
        self.record(status, &as_bulk, vec![(n as usize, content)])
    }

    async fn write_one(&self, n: u64, content: Content) -> (u16, Value) {
        let path = format!("/{INDEX}/_doc/d{n}");
        match content {
            Some(v) => self.call("PUT", &path, &format!("{{\"v\":{v}}}")).await,
            None => self.call("DELETE", &path, "").await,
        }
    }

    /// Takes the answer to a bulk request into the model.
    fn record(&mut self, status: u16, reply: &Value, writes: Vec<(usize, Content)>) -> Check {
        let power = self.power();
        let shown: Vec<String> = writes.iter().map(|(n, c)| format!("d{n}={c:?}")).collect();
        self.note(format!(
            "bulk {} -> {status} errors={} async={} power={power}",
            shown.join(" "),
            reply["errors"],
            self.asynchronous
        ));
        for (i, (n, content)) in writes.into_iter().enumerate() {
            let item = &reply["items"][i];
            let item = if content.is_some() {
                &item["index"]
            } else {
                &item["delete"]
            };
            let code = item["status"].as_u64().unwrap_or(0);
            let acked =
                status == 200 && (matches!(code, 200 | 201) || item["result"] == "not_found");
            if !acked && !self.faulted && power {
                return Err(format!("a healthy node refuses a write: {status} {reply}"));
            }
            if !acked {
                self.disk.count("refused_write");
            }
            let doc = &mut self.docs[n];
            if acked && power && !self.asynchronous {
                doc.confirmed = content;
                doc.pending.clear();
            } else {
                doc.pending
                    .push((content, acked && power && !self.disk_fault));
            }
        }
        Ok(())
    }

    async fn refresh(&mut self) -> Check {
        self.disk.doing("refresh");
        let (status, body) = self.call("POST", &format!("/{INDEX}/_refresh"), "").await;
        if status != 200 && !self.faulted && self.power() {
            return Err(format!("a healthy node refuses a refresh: {status} {body}"));
        }
        Ok(())
    }

    async fn flush(&mut self) -> Check {
        self.disk.doing("flush");
        let (status, body) = self.call("POST", &format!("/{INDEX}/_flush"), "").await;
        let done = status == 200 && body["_shards"]["failed"] == 0 && self.power();
        if !done {
            if !self.faulted && self.power() {
                return Err(format!("a healthy node refuses a flush: {status} {body}"));
            }
            return Ok(());
        }
        for doc in &mut self.docs {
            if let Some(at) = doc.pending.iter().rposition(|(_, acked)| *acked) {
                doc.confirmed = doc.pending[at].0;
                doc.pending.drain(..=at);
            }
        }
        if !self.faulted {
            // Only the log files of the shard that are in use: the metadata log and the files
            // kept for reuse are not part of the bound.
            let mut files = self.disk.image().files_with_extension("qwal");
            files.retain(|(name, _)| name.contains("/wal/") && !name.contains("recycle"));
            if files.len() > WAL_FILES_AFTER_FLUSH {
                return Err(format!(
                    "{} WAL files after a flush: {files:?}",
                    files.len()
                ));
            }
        }
        Ok(())
    }

    async fn merge(&mut self) -> Check {
        self.disk.doing("merge");
        let how = if self.rng.one_in(3) {
            "only_expunge_deletes=true"
        } else {
            "max_num_segments=1"
        };
        let path = format!("/{INDEX}/_forcemerge?{how}&flush={}", self.rng.one_in(2));
        let (status, body) = self.call("POST", &path, "").await;
        if (status != 200 || body["_shards"]["failed"] != 0) && !self.faulted && self.power() {
            return Err(format!("a healthy node refuses a merge: {status} {body}"));
        }
        Ok(())
    }

    async fn toggle_durability(&mut self) -> Check {
        let next = !self.asynchronous;
        let mode = if next { "async" } else { "request" };
        self.disk.doing("settings");
        let (status, body) = self
            .call(
                "PUT",
                &format!("/{INDEX}/_settings"),
                &format!(r#"{{"index.translog.durability":"{mode}"}}"#),
            )
            .await;
        if status == 200 && self.power() {
            self.asynchronous = next;
        } else if !self.faulted && self.power() {
            return Err(format!("a healthy node refuses a setting: {status} {body}"));
        } else {
            // The setting may or may not hold; count writes as not confirmed until a restart
            // tells.
            self.asynchronous = true;
        }
        Ok(())
    }

    async fn snapshot(&mut self) -> Check {
        self.disk.doing("snapshot");
        self.snapshot_count += 1;
        let name = format!("s{}", self.snapshot_count);
        let expected: Option<BTreeMap<String, u64>> =
            self.docs
                .iter()
                .enumerate()
                .try_fold(BTreeMap::new(), |mut all, (n, doc)| {
                    let [only] = doc.live()[..] else {
                        return None;
                    };
                    if let Some(v) = only {
                        all.insert(format!("d{n}"), v);
                    }
                    Some(all)
                });
        let faulted = self.faulted;
        if faulted {
            self.disk.count("snapshot_during_fault");
        }
        let (status, body) = self
            .call(
                "PUT",
                &format!("/_snapshot/r/{name}?wait_for_completion=true"),
                &format!(r#"{{"indices":"{INDEX}"}}"#),
            )
            .await;
        let success = status == 200 && body["snapshot"]["state"] == "SUCCESS";
        if success && self.power() {
            self.disk.count("snapshot_taken");
            if let Some(expected) = expected
                && !faulted
            {
                self.snapshots.push((name, expected));
            }
        } else if !faulted && self.power() {
            return Err(format!(
                "a healthy node refuses a snapshot: {status} {body}"
            ));
        }
        Ok(())
    }

    async fn restore_snapshot(&mut self) -> Check {
        if self.snapshots.is_empty() || self.faulted {
            return Ok(());
        }
        let at = self.rng.below(self.snapshots.len() as u64) as usize;
        let (name, expected) = self.snapshots[at].clone();
        self.disk.doing("restore");
        let target = format!("restored-{name}-{}", self.next_value);
        let body = format!(
            r#"{{"indices":"{INDEX}","rename_pattern":"^{INDEX}$","rename_replacement":"{target}"}}"#
        );
        let (status, reply) = self
            .call(
                "POST",
                &format!("/_snapshot/r/{name}/_restore?wait_for_completion=true"),
                &body,
            )
            .await;
        if !self.power() {
            return Ok(());
        }
        if status != 200 || reply["snapshot"]["shards"]["failed"] != 0 {
            return Err(format!(
                "snapshot {name} does not restore: {status} {reply}"
            ));
        }
        self.wait_green().await?;
        let found = self.read(&target).await?;
        if found != expected {
            return Err(format!(
                "snapshot {name} restores {found:?}, it held {expected:?}"
            ));
        }
        self.call("DELETE", &format!("/{target}"), "").await;
        self.disk.count("snapshot_restored");
        Ok(())
    }

    /// Writes until the node takes them again, once a disk fault is over.
    fn arm_disk_fault(&mut self) {
        self.faulted = true;
        self.disk_fault = true;
        for doc in &mut self.docs {
            for (_, acked) in &mut doc.pending {
                *acked = false;
            }
        }
    }

    async fn goes_on_without_restart(&mut self) -> Check {
        self.disk.heal();
        // A power cut that was armed earlier can have struck a thread of the node just now: the
        // node is then restarted by the caller, and nothing is taken until then.
        if !self.power() {
            return Ok(());
        }
        // A client of one kind only: the writes of the other must not be what opens the shard.
        let single = self.rng.one_in(2);
        let deadline = tokio::time::Instant::now() + WAIT;
        loop {
            self.disk.doing("write");
            self.next_value += 1;
            let v = self.next_value;
            let (status, reply) = if single {
                self.write_one(0, Some(v)).await
            } else {
                let body = format!("{{\"index\":{{\"_id\":\"d0\"}}}}\n{{\"v\":{v}}}\n");
                self.call("POST", &format!("/{INDEX}/_bulk"), &body).await
            };
            let taken = if single {
                matches!(status, 200 | 201)
            } else {
                status == 200 && reply["errors"] == false
            };
            if taken {
                let doc = &mut self.docs[0];
                if self.asynchronous {
                    doc.pending.push((Some(v), !self.disk_fault));
                } else {
                    doc.confirmed = Some(v);
                    doc.pending.clear();
                }
                break;
            }
            self.docs[0].pending.push((Some(v), false));
            if tokio::time::Instant::now() > deadline {
                return Err(format!(
                    "no write is taken after the disk fault is over: {status} {reply}"
                ));
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        self.faulted = false;
        self.disk_fault = false;
        self.verify(false).await
    }

    /// Writes and durability changes that arrive while a force merge is under way: the merge
    /// waits at the sync of its new segment until they are answered. A flush would wait for
    /// the merge.
    async fn requests_during_a_force_merge(&mut self) -> Check {
        let Some((_, addr)) = &self.node else {
            return Ok(());
        };
        let addr = *addr;
        // So that the first new segment is the one of the merge, not of its flush.
        self.flush().await?;
        if !self.power() {
            return Ok(());
        }
        self.disk.doing("merge");
        self.disk.segment.hold();
        let how = if self.rng.one_in(2) {
            "only_expunge_deletes=true"
        } else {
            "max_num_segments=1"
        };
        let path = format!("/{INDEX}/_forcemerge?{how}&flush={}", self.rng.one_in(2));
        let merge = tokio::spawn(async move {
            tokio::time::timeout(WAIT, http_request(addr, "POST", &path, "")).await
        });
        while !self.disk.segment.holds() && !merge.is_finished() {
            tokio::task::yield_now().await;
        }
        if self.disk.segment.holds() {
            self.disk.count("force_merge_held");
            for _ in 0..1 + self.rng.below(4) {
                if !self.power() {
                    break;
                }
                if self.rng.one_in(4) {
                    self.toggle_durability().await?;
                } else {
                    self.bulk_of(false, 2).await?;
                }
                self.disk.doing("merge");
            }
        }
        self.disk.segment.release();
        if self.disk.segment.ran_out() {
            return Err("requests waited for the held sync of a force merge".to_owned());
        }
        let reply = merge.await.map_err(|e| e.to_string())?;
        let done = matches!(&reply, Ok(Ok(r)) if r.status == 200);
        if !done && !self.faulted && self.power() {
            return Err(format!(
                "a healthy node refuses a merge with writes: {:?}",
                reply.map(|r| r.map(|r| (r.status, r.body)))
            ));
        }
        self.sometimes_die_after_a_merge().await
    }

    /// Flushes until a background merge starts, and lets writes, flushes and durability
    /// changes arrive while it waits at the sync of its new segment.
    async fn requests_during_a_background_merge(&mut self) -> Check {
        self.disk.merge_segment.hold();
        for _ in 0..16 {
            if self.disk.merge_segment.holds() || !self.power() {
                break;
            }
            self.bulk_of(false, 6).await?;
            self.flush().await?;
            self.wait_for_held_merge().await;
        }
        if self.disk.merge_segment.holds() {
            self.disk.count("background_merge_held");
            for _ in 0..1 + self.rng.below(6) {
                if !self.power() {
                    break;
                }
                match self.rng.below(7) {
                    0..=2 => self.bulk_of(false, 2).await?,
                    3 | 4 => {
                        self.disk.count("flush_during_merge");
                        self.flush().await?;
                    }
                    5 => self.refresh().await?,
                    _ => self.toggle_durability().await?,
                }
            }
        }
        // Sometimes the power goes right after the merge has committed.
        if self.disk.merge_segment.holds() && self.rng.one_in(2) {
            self.faulted = true;
            self.disk.cut_after_merge_commit();
        }
        self.disk.merge_segment.release();
        if self.disk.merge_segment.ran_out() {
            return Err("requests waited for the held sync of a background merge".to_owned());
        }
        self.sometimes_die_after_a_merge().await
    }

    /// Sometimes the process dies before anything else is flushed.
    async fn sometimes_die_after_a_merge(&mut self) -> Check {
        // The merge commits on its own after its segment is synced.
        for _ in 0..50 {
            if !self.disk.cuts_after_merge() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
        if self.power() && self.rng.one_in(3) {
            self.note("kill after the merge".to_owned());
            self.disk.count("kill_after_merge");
            // The merge commits on its own after its segment is synced.
            tokio::time::sleep(Duration::from_millis(5)).await;
            let image = self.disk.image();
            return self.crash(image).await;
        }
        Ok(())
    }

    async fn step(&mut self) -> Check {
        let pick = self.rng.below(25);
        self.note(format!("step {pick}"));
        match pick {
            0..=4 => self.bulk(false).await,
            5 | 6 => self.concurrent_bulks().await,
            7 | 8 => self.bulk(true).await,
            9 => self.refresh().await,
            10 => self.flush().await,
            11 => self.merge().await,
            12 => self.toggle_durability().await,
            13 => {
                self.note("kill".to_owned());
                self.disk.count("kill");
                let image = self.disk.image();
                self.crash(image).await
            }
            14 => {
                self.disk.doing("stop");
                self.disk.heal();
                self.stop().await;
                self.note("clean restart".to_owned());
                self.disk.count("clean_restart");
                let image = self.disk.image();
                self.crash(image).await
            }
            15 | 16 => {
                self.faulted = true;
                let at = 1 + self.rng.below(40);
                self.note(format!("power cut armed at sync {at}"));
                self.disk.cut_in(at);
                Ok(())
            }
            17 => {
                self.arm_disk_fault();
                let at = 1 + self.rng.below(12);
                self.note(format!("failed sync armed at sync {at}"));
                self.disk.fail_in(at);
                Ok(())
            }
            18 => {
                self.arm_disk_fault();
                self.disk.set_full(true);
                self.note("disk full".to_owned());
                match self.rng.below(4) {
                    0 => self.bulk(false).await?,
                    1 => self.flush().await?,
                    2 => self.merge().await?,
                    _ => self.snapshot().await?,
                }
                if self.power() {
                    // Reads go on.
                    let (status, body) = self.call("GET", &format!("/{INDEX}/_doc/d1"), "").await;
                    if !matches!(status, 200 | 404) {
                        return Err(format!("no read while the disk is full: {status} {body}"));
                    }
                    self.goes_on_without_restart().await?;
                }
                Ok(())
            }
            19 => self.snapshot().await,
            20 => self.restore_snapshot().await,
            22 | 23 => self.requests_during_a_force_merge().await,
            24 => self.requests_during_a_background_merge().await,
            _ => {
                self.note("check".to_owned());
                if self.faulted && self.power() {
                    self.goes_on_without_restart().await
                } else {
                    self.verify(false).await
                }
            }
        }
    }

    async fn run(&mut self, steps: u64) -> Check {
        self.start_once().await?;
        self.create_index().await?;
        let (status, body) = self
            .call(
                "PUT",
                "/_snapshot/r",
                // Relative to `path.repo`, which moves with every crash.
                &json!({"type": "fs", "settings": {"location": "r"}}).to_string(),
            )
            .await;
        if status != 200 {
            return Err(format!("register repository: {status} {body}"));
        }
        for _ in 0..steps {
            self.step().await?;
            if let Some(image) = self.disk.take_after_cut() {
                self.note("power lost".to_owned());
                self.crash(image).await?;
            }
        }
        self.disk.heal();
        if self.faulted {
            self.goes_on_without_restart().await?;
        }
        self.flush().await?;
        let image = self.disk.image();
        self.crash(image).await
    }
}

struct Run {
    failure: Option<String>,
    counters: Counters,
    trace: Vec<String>,
}

async fn run_seed(seed: u64, steps: u64) -> Run {
    let dir = TempDir::new(seed);
    let disk = Arc::new(Disk::new(dir.0.clone(), seed ^ 0xD15C, WAL_FILE_BYTES));
    quorix_common::durability::observe(Some(Arc::clone(&disk) as _));
    let mut sim = Sim::new(seed, dir, Arc::clone(&disk));
    let result = sim.run(steps).await;
    disk.heal();
    sim.stop().await;
    quorix_common::durability::observe(None);
    if env("SIM_TRACE", 0) == 1 {
        for line in disk.trace() {
            eprintln!("TRACE {line}");
        }
    }
    let failure = result.err().map(|why| {
        let from = sim.log.len().saturating_sub(25);
        format!(
            "seed {}: {why}\n    {}",
            sim.seed,
            sim.log[from..].join("\n    ")
        )
    });
    Run {
        failure,
        counters: disk.counters(),
        trace: disk.trace(),
    }
}

fn env(name: &str, default: u64) -> u64 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(default)
}

/// Runs the seeds whose rest by four is `part`, so that four processes can share the work.
async fn run_part(part: u64) {
    let (seeds, start, steps) = (
        env("SIM_SEEDS", 64),
        env("SIM_START", 0),
        env("SIM_STEPS", 30),
    );
    // Which of the two ways the server reaches the disk this run has tested.
    let io = quorix_storage::NativeStorageIo::new_with_blocking_workers(
        quorix_storage::ReactorConfig::default(),
        1,
    )
    .expect("storage io");
    eprintln!("NODE_SIM part={part} backend={:?}", io.backend_kind());
    drop(io);
    let mut failures = Vec::new();
    let mut counters = Counters::default();
    let mut done = 0;
    for seed in (start..start + seeds).filter(|seed| seed % 4 == part) {
        let run = run_seed(seed, steps).await;
        counters.add(&run.counters);
        done += 1;
        if let Some(failure) = run.failure {
            eprintln!("{failure}");
            failures.push(failure);
            if failures.len() as u64 >= env("SIM_FAILURES", 1) {
                break;
            }
        }
    }
    eprintln!(
        "NODE_SIM part={part} seeds={done} counters={:?}",
        counters.0
    );
    assert!(
        failures.is_empty(),
        "{} of {done} seeds failed; the first:\n{}",
        failures.len(),
        failures[0]
    );
}

/// The flush of a force merge is written without the shard lock: with its sync held, a write
/// and a get are answered.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn writes_and_gets_go_on_while_a_force_merge_flushes() {
    let dir = TempDir::new(2);
    let disk = Arc::new(Disk::new(dir.0.clone(), 2, WAL_FILE_BYTES));
    quorix_common::durability::observe(Some(Arc::clone(&disk) as _));
    let mut sim = Sim::new(2, dir, Arc::clone(&disk));
    sim.start_once().await.unwrap();
    sim.create_index().await.unwrap();
    let (status, _) = sim
        .call("PUT", &format!("/{INDEX}/_doc/buffered"), r#"{"v":1}"#)
        .await;
    assert_eq!(status, 201);
    let addr = sim.node.as_ref().unwrap().1;
    disk.segment.hold();
    let path = format!("/{INDEX}/_forcemerge?max_num_segments=1");
    let merge = tokio::spawn(async move { http_request(addr, "POST", &path, "").await });
    while !disk.segment.holds() && !merge.is_finished() {
        tokio::task::yield_now().await;
    }
    assert!(disk.segment.holds(), "the force merge wrote no segment");

    // Shorter than the limit of the gate: a request that waits for the held sync gets none.
    let guard = Duration::from_secs(5);
    let written = tokio::time::timeout(
        guard,
        http_request(addr, "PUT", &format!("/{INDEX}/_doc/during"), r#"{"v":2}"#),
    )
    .await;
    let read = tokio::time::timeout(
        guard,
        http_request(addr, "GET", &format!("/{INDEX}/_doc/buffered"), ""),
    )
    .await;
    let merge_waits = !merge.is_finished();
    disk.segment.release();
    let merged = merge.await.unwrap().unwrap();

    assert_eq!(
        written.expect("no write during the flush").unwrap().status,
        201
    );
    assert_eq!(read.expect("no get during the flush").unwrap().status, 200);
    assert!(merge_waits, "the force merge did not wait for its sync");
    assert_eq!(merged.status, 200, "{}", merged.body);
    let (_, _) = sim.call("POST", &format!("/{INDEX}/_refresh"), "").await;
    let (_, count) = sim.call("GET", &format!("/{INDEX}/_count"), "").await;
    assert_eq!(count["count"], 2, "{count}");
    sim.stop().await;
    quorix_common::durability::observe(None);
}

/// The commit of a flush, of a merge and of a write with `refresh=true` is written without the
/// shard lock: with its sync held, writes and gets are answered. What they change in a document
/// of the segment that is being committed holds, also after a restart.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn writes_and_gets_go_on_while_a_commit_is_synced() {
    let dir = TempDir::new(3);
    let disk = Arc::new(Disk::new(dir.0.clone(), 3, WAL_FILE_BYTES));
    quorix_common::durability::observe(Some(Arc::clone(&disk) as _));
    let mut sim = Sim::new(3, dir, Arc::clone(&disk));
    sim.start_once().await.unwrap();
    sim.create_index().await.unwrap();
    let flush = format!("/{INDEX}/_flush");
    let merge = format!("/{INDEX}/_forcemerge?max_num_segments=1&flush=false");
    let single = format!("/{INDEX}/_doc/asked?refresh=true");
    // Documents that the held commit is the first to name: one stays, one is deleted and one
    // updated while it is synced.
    let mut expected = BTreeMap::new();
    let held_steps = [
        ("flush", flush.clone()),
        ("refresh", single),
        ("merge", merge),
    ];
    for (step, path) in held_steps {
        let addr = sim.node.as_ref().unwrap().1;
        let [stays, gone, changed, new] =
            ["stays", "gone", "changed", "new"].map(|name| format!("/{INDEX}/_doc/{step}-{name}"));
        for doc in [&stays, &gone, &changed] {
            let (status, _) = sim.call("PUT", doc, r#"{"v":1}"#).await;
            assert_eq!(status, 201, "{doc}");
        }
        if step == "merge" {
            assert_eq!(
                http_request(addr, "POST", &flush, "").await.unwrap().status,
                200
            );
        }
        disk.commit.hold();
        let (method, body) = match step {
            "refresh" => ("PUT", r#"{"v":1}"#),
            _ => ("POST", ""),
        };
        let held = tokio::spawn(async move { http_request(addr, method, &path, body).await });
        while !disk.commit.holds() && !held.is_finished() {
            tokio::task::yield_now().await;
        }
        assert!(disk.commit.holds(), "the {step} wrote no commit");
        // Shorter than the limit of the gate: a request that waits for the held sync gets none.
        let guard = Duration::from_secs(5);
        let during = |method: &'static str, path: String, body: &'static str| async move {
            tokio::time::timeout(guard, http_request(addr, method, &path, body))
                .await
                .unwrap_or_else(|_| panic!("no answer to {method} {path} during the {step}"))
                .unwrap()
        };
        let read = during("GET", changed.clone(), "").await;
        assert_eq!(read.status, 200, "{step}: {}", read.body);
        assert!(
            read.body.contains(r#""_version":1"#),
            "{step}: {}",
            read.body
        );
        assert_eq!(
            during("DELETE", gone.clone(), "").await.status,
            200,
            "{step}"
        );
        assert_eq!(
            during("PUT", changed.clone(), r#"{"v":2}"#).await.status,
            200,
            "{step}"
        );
        assert_eq!(
            during("PUT", new.clone(), r#"{"v":2}"#).await.status,
            201,
            "{step}"
        );
        assert_eq!(during("GET", gone.clone(), "").await.status, 404, "{step}");
        let read = during("GET", changed.clone(), "").await;
        assert!(
            read.body.contains(r#""_version":2"#),
            "{step}: {}",
            read.body
        );
        assert!(!held.is_finished(), "the {step} did not wait for its sync");
        disk.commit.release();
        let done = held.await.unwrap().unwrap();
        assert!(done.status < 300, "{step}: {}", done.body);
        expected.extend([
            (stays, Some(1)),
            (gone, None),
            (changed, Some(2)),
            (new, Some(2)),
        ]);
    }
    for restarted in [false, true] {
        if restarted {
            sim.stop().await;
            sim.start_once().await.unwrap();
        }
        let (status, _) = sim.call("POST", &format!("/{INDEX}/_refresh"), "").await;
        assert_eq!(status, 200);
        for (doc, value) in &expected {
            let (status, found) = sim.call("GET", doc, "").await;
            assert_eq!(status == 200, value.is_some(), "{doc} {restarted}: {found}");
            if let Some(value) = value {
                assert_eq!(found["_source"]["v"], *value, "{doc} {restarted}: {found}");
            }
        }
        // Nine of the expected and the document written with `refresh=true`.
        let (_, count) = sim.call("GET", &format!("/{INDEX}/_count"), "").await;
        assert_eq!(count["count"], 10, "{restarted}: {count}");
    }
    sim.stop().await;
    quorix_common::durability::observe(None);
}

/// A commit that fails after writes have gone on beside it loses none of them: the deletes it
/// had taken are applied again by the next one.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn writes_beside_a_commit_that_fails_are_kept() {
    let dir = TempDir::new(4);
    let disk = Arc::new(Disk::new(dir.0.clone(), 4, WAL_FILE_BYTES));
    quorix_common::durability::observe(Some(Arc::clone(&disk) as _));
    let mut sim = Sim::new(4, dir, Arc::clone(&disk));
    sim.start_once().await.unwrap();
    sim.create_index().await.unwrap();
    let addr = sim.node.as_ref().unwrap().1;
    let flush = format!("/{INDEX}/_flush");
    let doc = |name: &str| format!("/{INDEX}/_doc/{name}");
    for name in ["old-gone", "old-changed"] {
        sim.call("PUT", &doc(name), r#"{"v":1}"#).await;
    }
    let (status, _) = sim.call("POST", &flush, "").await;
    assert_eq!(status, 200);
    // Deleted before the cut of the flush that fails, and documents it is to commit first.
    sim.call("DELETE", &doc("old-gone"), "").await;
    for name in ["new-gone", "new-changed"] {
        sim.call("PUT", &doc(name), r#"{"v":1}"#).await;
    }
    disk.commit.hold();
    let path = flush.clone();
    let held = tokio::spawn(async move { http_request(addr, "POST", &path, "").await });
    while !disk.commit.holds() && !held.is_finished() {
        tokio::task::yield_now().await;
    }
    assert!(disk.commit.holds(), "the flush wrote no commit");
    for name in ["old-changed", "new-changed"] {
        let (status, found) = sim.call("PUT", &doc(name), r#"{"v":2}"#).await;
        assert_eq!(status, 200, "{found}");
    }
    assert_eq!(sim.call("DELETE", &doc("new-gone"), "").await.0, 200);
    disk.commit.release_failing();
    let failed = held.await.unwrap().unwrap();
    assert!(
        failed.status != 200 || failed.body.contains(r#""failed":1"#),
        "{}: {}",
        failed.status,
        failed.body
    );
    // Without a restart and after one, before and after the flush that succeeds.
    for step in 0..3 {
        if step == 1 {
            let (status, found) = sim.call("POST", &flush, "").await;
            assert_eq!(status, 200, "{found}");
        } else if step == 2 {
            sim.stop().await;
            sim.start_once().await.unwrap();
        }
        sim.call("POST", &format!("/{INDEX}/_refresh"), "").await;
        for name in ["old-gone", "new-gone"] {
            let (status, found) = sim.call("GET", &doc(name), "").await;
            assert_eq!(status, 404, "step {step}: {found}");
        }
        for name in ["old-changed", "new-changed"] {
            let (_, found) = sim.call("GET", &doc(name), "").await;
            assert_eq!(found["_source"]["v"], 2, "step {step}: {found}");
        }
        let (_, count) = sim.call("GET", &format!("/{INDEX}/_count"), "").await;
        assert_eq!(count["count"], 2, "step {step}: {count}");
    }
    sim.stop().await;
    quorix_common::durability::observe(None);
}

/// A flush that fails leaves its documents buffered, and the flush of the force merge writes
/// them: with its sync held, the writes the merge is to meet go on all the same.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn writes_go_on_while_a_force_merge_writes_what_a_failed_flush_left() {
    let dir = TempDir::new(1);
    let disk = Arc::new(Disk::new(dir.0.clone(), 1, WAL_FILE_BYTES));
    quorix_common::durability::observe(Some(Arc::clone(&disk) as _));
    let mut sim = Sim::new(1, dir, Arc::clone(&disk));
    sim.start_once().await.unwrap();
    sim.create_index().await.unwrap();
    sim.bulk_of(false, u64::MAX).await.unwrap();
    sim.arm_disk_fault();
    disk.fail_in(1);
    let result = sim.requests_during_a_force_merge().await;
    disk.heal();
    sim.stop().await;
    quorix_common::durability::observe(None);
    assert_eq!(result, Ok(()));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn seeded_node_part_0() {
    run_part(0).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn seeded_node_part_1() {
    run_part(1).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn seeded_node_part_2() {
    run_part(2).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn seeded_node_part_3() {
    run_part(3).await;
}

/// Seeds that found a fault: 38, a snapshot repository that was not synced; 64, retired WAL
/// files that stayed after a restart.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn seeds_that_found_a_fault() {
    for seed in [38, 64] {
        if let Some(failure) = run_seed(seed, 30).await.failure {
            panic!("{failure}");
        }
    }
}

/// Prints how often the same seed gives the same syncs; run by hand with `SIM_SEEDS`.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "a measurement, not a test: it prints and cannot fail"]
async fn a_seed_repeats() {
    let (seeds, steps) = (env("SIM_SEEDS", 2), env("SIM_STEPS", 30));
    let mut same = 0;
    for seed in 0..seeds {
        let first = run_seed(seed, steps).await;
        let second = run_seed(seed, steps).await;
        if first.trace == second.trace && first.failure.is_some() == second.failure.is_some() {
            same += 1;
        } else {
            let at = first
                .trace
                .iter()
                .zip(&second.trace)
                .position(|(a, b)| a != b);
            eprintln!(
                "seed {seed} differs at {at:?}: {:?} vs {:?}",
                at.map(|i| &first.trace[i]),
                at.map(|i| &second.trace[i])
            );
        }
    }
    eprintln!("NODE_SIM repeated {same} of {seeds} seeds exactly");
}
