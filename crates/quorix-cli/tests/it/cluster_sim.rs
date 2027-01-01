//! Three simulated nodes: real servers on real files, each on its own modelled disk, driven by
//! one seeded sequence of requests, cut links, kills, losses of power and disk faults.
//!
//! The rules, checked after everything is healed: a confirmed write is on every copy exactly
//! once with its last content, the copies agree in version, sequence number, term and source,
//! and a confirmed change of the cluster state is on every node.
//!
//! `CLUSTER_SIM_SEEDS` sets the number of seeds (1 in the normal run), `CLUSTER_SIM_START` the
//! first one, `CLUSTER_SIM_STEPS` the steps of a seed. A seed gives the same choices, but not the
//! same run: three nodes, their threads and their links order their work on their own, so a
//! failure may take several runs of its seed to show again.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io;
use std::net::SocketAddr;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use quorix_cli::{NodeConfig, QuorixNode, http_request};
use quorix_common::NodeId;
use quorix_common::durability::{Observer, observe};
use serde_json::Value;

use crate::cluster_support::{
    Kind, NAMES, Net, Ports, TempDir, addr, config, formed, ports_of, seed_of,
};
use crate::node_sim::disk::{Disk, Image, Rng};

const INDEX: &str = "t";
const IDS: u64 = 12;
const WAL_FILE_BYTES: u64 = 16 * 1024;
/// Time a node gets to stop: what it does meanwhile does not count.
const STOP: Duration = Duration::from_secs(1);
/// Hang guard of one request.
const REQUEST: Duration = Duration::from_secs(60);
/// Hang guard of the wait for a healed cluster; reaching it is a finding.
const HEALED: Duration = Duration::from_secs(120);

/// What a document may hold: `None` is "not there".
type Content = Option<u64>;

#[derive(Default, Clone)]
struct Doc {
    confirmed: Content,
    /// Writes sent after the confirmed one; an unconfirmed one may be applied or not.
    pending: Vec<Content>,
}

impl Doc {
    fn allows(&self, seen: Content) -> bool {
        seen == self.confirmed || self.pending.contains(&seen)
    }
}

/// The observer is one for a process: a sync goes to the disk that holds the file.
struct Disks(Vec<Arc<Disk>>);

impl Observer for Disks {
    fn file_sync(&self, file: &File) -> io::Result<()> {
        match self.0.iter().find(|disk| disk.owns(file)) {
            Some(disk) => disk.file_sync(file),
            None => file.sync_all(),
        }
    }

    fn dir_sync(&self, dir: &Path) -> io::Result<()> {
        match self.0.iter().find(|disk| dir.starts_with(disk.root())) {
            Some(disk) => disk.dir_sync(dir),
            None => File::open(dir)?.sync_all(),
        }
    }

    fn wal_segment_bytes(&self) -> u64 {
        WAL_FILE_BYTES
    }
}

struct Member {
    name: &'static str,
    disk: Arc<Disk>,
    ports: Ports,
    id: Option<NodeId>,
    node: Option<QuorixNode>,
    /// What the node left behind; put in place when it starts again.
    left: Option<Image>,
}

struct Sim {
    dir: TempDir,
    net: Arc<Net>,
    members: Vec<Member>,
    rng: Rng,
    docs: Vec<Doc>,
    next_value: u64,
    /// Cluster state: fields and aliases that were confirmed, and indices that were confirmed
    /// to be there or to be gone.
    fields: BTreeSet<String>,
    aliases: BTreeSet<String>,
    indices: BTreeMap<String, bool>,
    next_name: u64,
    log: Vec<String>,
    counters: BTreeMap<&'static str, u64>,
}

impl Sim {
    fn count(&mut self, name: &'static str) {
        *self.counters.entry(name).or_default() += 1;
    }

    fn note(&mut self, line: String) {
        self.log.push(line);
    }

    fn config(&self, at: usize, seeds: Vec<String>) -> NodeConfig {
        let member = &self.members[at];
        let mut config = config(member.name, &self.dir, seeds, member.ports);
        config.path_data = vec![member.disk.root().join("data")];
        config
    }

    fn running(&self) -> Vec<usize> {
        (0..self.members.len())
            .filter(|at| self.members[*at].node.is_some())
            .collect()
    }

    fn id(&self, at: usize) -> NodeId {
        self.members[at].id.clone().expect("started before")
    }

    async fn start_node(&mut self, at: usize) -> Result<(), String> {
        if let Some(image) = self.members[at].left.take() {
            self.members[at].disk.restore(&image);
        }
        let seeds = self
            .running()
            .first()
            .map(|other| vec![seed_of(self.members[*other].node.as_ref().expect("runs"))])
            .unwrap_or_default();
        let node = QuorixNode::start(self.config(at, seeds))
            .await
            .map_err(|err| format!("{} does not start: {err}", self.members[at].name))?;
        let core = node.cluster_core().expect("clustered node");
        let _ = core.gate.set(self.net.gate_for(core.node_id.clone()));
        core.set_disk_probe(Arc::new(|| {
            Some(vec![quorix_common::VolumeDiskSpace {
                device_id: 1,
                total_bytes: 100 << 30,
                available_bytes: 100 << 30,
            }])
        }));
        let id = core.node_id.clone();
        let member = &mut self.members[at];
        member.ports = ports_of(&node);
        member.id = Some(id);
        member.node = Some(node);
        Ok(())
    }

    /// Takes the node off the network and then away; `image` is what it leaves on its disk.
    async fn kill(&mut self, at: usize, image: Image) {
        let id = self.id(at);
        for other in 0..self.members.len() {
            if other != at {
                self.net.cut_both(&id, &self.id(other));
            }
        }
        self.members[at].disk.heal();
        if let Some(node) = self.members[at].node.take() {
            // What it writes while it stops does not count: the image is taken already.
            let _ = node.shutdown_gracefully(STOP).await;
        }
        self.members[at].left = Some(image);
    }

    async fn revive(&mut self, at: usize) -> Result<(), String> {
        let id = self.id(at);
        for other in 0..self.members.len() {
            if other != at {
                let other = self.id(other);
                self.net.lift(&id, &other, "");
                self.net.lift(&other, &id, "");
            }
        }
        self.start_node(at).await
    }

    /// A request to the node `at`; `None` when it gave no answer.
    async fn call(&self, at: usize, method: &str, path: &str, body: &str) -> Option<(u16, Value)> {
        let to: SocketAddr = addr(self.members[at].node.as_ref()?);
        send(to, method, path, body).await
    }

    fn any_running(&mut self) -> usize {
        let running = self.running();
        running[self.rng.below(running.len() as u64) as usize]
    }

    async fn write(&mut self) {
        let via = self.any_running();
        let n = self.rng.below(IDS) as usize;
        let delete = self.rng.one_in(5);
        self.write_to(via, n, delete).await;
    }

    /// The method, path, body and content of a write of `d{n}`.
    fn request(&mut self, n: usize, delete: bool) -> (&'static str, String, String, Content) {
        let path = format!("/{INDEX}/_doc/d{n}?timeout=5s");
        if delete {
            return ("DELETE", path, String::new(), None);
        }
        self.next_value += 1;
        let body = format!(r#"{{"v":{}}}"#, self.next_value);
        ("PUT", path, body, Some(self.next_value))
    }

    async fn write_to(&mut self, via: usize, n: usize, delete: bool) {
        let (method, path, body, content) = self.request(n, delete);
        let reply = self.call(via, method, &path, &body).await;
        self.record(via, n, content, &reply);
    }

    fn record(&mut self, via: usize, n: usize, content: Content, reply: &Option<(u16, Value)>) {
        let acked = reply.as_ref().is_some_and(|(status, body)| {
            matches!(status, 200 | 201) || (content.is_none() && body["result"] == "not_found")
        });
        self.note(format!(
            "d{n}={content:?} via {} acked={acked}",
            self.members[via].name
        ));
        self.count(if acked {
            "confirmed_write"
        } else {
            "unconfirmed_write"
        });
        let doc = &mut self.docs[n];
        if acked {
            doc.confirmed = content;
            doc.pending.clear();
        } else {
            doc.pending.push(content);
        }
    }

    async fn change_state(&mut self) {
        let via = self.any_running();
        self.next_name += 1;
        let n = self.next_name;
        let pick = self.rng.below(4);
        let ok = |reply: &Option<(u16, Value)>| {
            reply
                .as_ref()
                .is_some_and(|(status, body)| *status == 200 && body["acknowledged"] == true)
        };
        match pick {
            0 => {
                let body = format!(r#"{{"properties":{{"f{n}":{{"type":"long"}}}}}}"#);
                let reply = self
                    .call(via, "PUT", &format!("/{INDEX}/_mapping"), &body)
                    .await;
                if ok(&reply) {
                    self.count("mapping_change");
                    self.fields.insert(format!("f{n}"));
                }
            }
            1 => {
                let reply = self
                    .call(via, "PUT", &format!("/{INDEX}/_alias/a{n}?timeout=5s"), "")
                    .await;
                if ok(&reply) {
                    self.count("alias_change");
                    self.aliases.insert(format!("a{n}"));
                }
            }
            2 => {
                let name = format!("x{n}");
                let reply = self
                    .call(via, "PUT", &format!("/{name}?wait_for_active_shards=0"), "")
                    .await;
                if ok(&reply) {
                    self.count("index_created");
                    self.indices.insert(name, true);
                }
            }
            _ => {
                let Some(name) = self
                    .indices
                    .iter()
                    .find_map(|(name, there)| there.then(|| name.clone()))
                else {
                    return;
                };
                let reply = self.call(via, "DELETE", &format!("/{name}"), "").await;
                if ok(&reply) {
                    self.count("index_deleted");
                    self.indices.insert(name, false);
                } else {
                    // Gone or not: neither is a finding.
                    self.indices.remove(&name);
                }
            }
        }
        self.note(format!("state change {pick} #{n}"));
    }

    async fn maintain(&mut self) {
        let via = self.any_running();
        let path = match self.rng.below(3) {
            0 => format!("/{INDEX}/_flush"),
            1 => format!("/{INDEX}/_refresh"),
            _ => format!("/{INDEX}/_forcemerge?max_num_segments=1"),
        };
        self.count("maintenance");
        self.note(format!("{path} via {}", self.members[via].name));
        let _ = self.call(via, "POST", &path, "").await;
    }

    /// The running node that the first running one holds to be the primary.
    fn primary(&self) -> Option<usize> {
        let node = self.members[*self.running().first()?].node.as_ref()?;
        let state = node.cluster_core()?.state();
        let primary = state.index_by_name(INDEX)?.allocation.primary.clone()?;
        self.running()
            .into_iter()
            .find(|at| self.members[*at].id.as_ref() == Some(&primary))
    }

    /// Writes until the primary counts `count` copies in sync.
    async fn copies_in_sync(&mut self, primary: usize, count: usize) -> bool {
        let deadline = tokio::time::Instant::now() + HEALED;
        while tokio::time::Instant::now() < deadline {
            let n = self.rng.below(IDS) as usize;
            self.write_to(primary, n, false).await;
            let node = self.members[primary].node.as_ref().expect("runs");
            let state = node.cluster_core().expect("clustered").state();
            if state
                .index_by_name(INDEX)
                .is_some_and(|meta| meta.allocation.in_sync.len() == count)
            {
                return true;
            }
        }
        false
    }

    /// While one replica merges, documents are deleted and flushed, and then one operation
    /// reaches it later than those after it: the merge carries committed deletes and others
    /// that cannot be committed yet. The replica then loses the power.
    async fn gap(&mut self, all_lose_power: bool) {
        let Some(primary) = self.primary() else {
            return;
        };
        if self.running().len() < 3 {
            return;
        }
        let victim = (primary + 1 + self.rng.below(2) as usize) % 3;
        let third = 3 - victim - primary;
        // To make the cut copy the one that takes over, the third copy falls out of sync first.
        if all_lose_power {
            let image = self.members[third].disk.cut_now();
            self.kill(third, image).await;
            if !self.copies_in_sync(primary, 2).await {
                self.note("the third copy stays in sync".to_owned());
                return;
            }
        }
        let first = self.rng.below(IDS) as usize;
        let other = |k: usize| (first + 1 + k) % IDS as usize;
        let flush = format!("/{INDEX}/_flush");
        // Two segments for the merge to work on.
        for k in 0..4 {
            self.write_to(primary, other(k), false).await;
        }
        let _ = self.call(primary, "POST", &flush, "").await;
        self.write_to(primary, other(4), false).await;
        let _ = self.call(primary, "POST", &flush, "").await;

        let disk = Arc::clone(&self.members[victim].disk);
        disk.segment.hold();
        let at = addr(self.members[primary].node.as_ref().expect("runs"));
        let path = format!("/{INDEX}/_forcemerge?max_num_segments=1");
        let merge = tokio::spawn(async move { send(at, "POST", &path, "").await });
        while !disk.segment.holds() && !merge.is_finished() {
            tokio::task::yield_now().await;
        }
        let merging = disk.segment.holds();
        self.write_to(primary, other(0), true).await;
        // Later commits and their checkpoints leave the delete behind what a replay repeats.
        for k in 5..7 {
            let _ = self.call(primary, "POST", &flush, "").await;
            self.write_to(primary, other(k), false).await;
        }
        let _ = self.call(primary, "POST", &flush, "").await;

        let (from, to) = (self.id(primary), self.id(victim));
        self.net.set(&from, &to, "replica.apply", Kind::HoldNext);
        let delete = self.rng.one_in(3);
        let (method, path, body, content) = self.request(first, delete);
        let mut held = tokio::spawn(async move { send(at, method, &path, &body).await });
        let early = tokio::select! {
            reply = &mut held => Some(reply),
            () = self.net.wait_held(&to, "replica.apply") => None,
        };
        if early.is_none() {
            self.write_to(primary, other(1), true).await;
        }
        disk.segment.release();
        let _ = merge.await;
        if merging && early.is_none() {
            self.count("merge_behind_a_gap");
            self.note(format!(
                "merge behind a gap on {} of {}",
                self.members[victim].name, self.members[primary].name
            ));
            let image = disk.cut_now();
            self.kill(victim, image).await;
            // Sometimes the primary goes with it: the third, which is behind, and the copy
            // that was cut come back, and the cut one has to take over with what its own disk
            // holds.
            if all_lose_power {
                self.count("cut_copy_takes_over");
                let image = self.members[primary].disk.cut_now();
                self.kill(primary, image).await;
                self.net.lift_all();
                for at in [victim, third] {
                    if let Err(err) = self.revive(at).await {
                        self.note(err);
                    }
                }
                let deadline = tokio::time::Instant::now() + HEALED;
                while self.primary() != Some(victim) && tokio::time::Instant::now() < deadline {
                    tokio::time::sleep(Duration::from_millis(100)).await;
                }
                let held = self.members[victim]
                    .node
                    .as_ref()
                    .and_then(QuorixNode::engine)
                    .and_then(|e| {
                        e.get_doc(INDEX, &format!("d{}", other(0)), true, false)
                            .ok()
                    })
                    .map(|doc| doc.is_some());
                self.note(format!(
                    "primary is the cut copy: {}; it holds the deleted d{}: {held:?}",
                    self.primary() == Some(victim),
                    other(0)
                ));
            }
        }
        self.net.lift_all();
        let reply = match early {
            Some(reply) => reply,
            None => held.await,
        };
        self.record(primary, first, content, &reply.ok().flatten());
    }

    async fn step(&mut self) -> Result<(), String> {
        // A replica stays killed until its step comes, and armed faults can take the other two
        // meanwhile. With every node down the only thing to do is to start them all, and what
        // was confirmed has to be there.
        if self.running().is_empty() {
            self.count("all_down");
            self.note("every node is down: start them and check".to_owned());
            self.heal().await?;
            self.verify().await?;
        }
        let down: Vec<usize> = (0..self.members.len())
            .filter(|at| self.members[*at].node.is_none())
            .collect();
        match self.rng.below(22) {
            0..=9 => self.write().await,
            10 | 11 => self.maintain().await,
            12 => self.change_state().await,
            // One node at a time is away, so that the others can go on.
            13 if down.is_empty() => {
                let at = self.any_running();
                let power = self.rng.one_in(2);
                let disk = &self.members[at].disk;
                let image = if power { disk.cut_now() } else { disk.image() };
                self.count(if power { "power_cut" } else { "kill" });
                self.note(format!("{} {}", self.members[at].name, power));
                self.kill(at, image).await;
            }
            14 | 15 => {
                if let Some(at) = down.first() {
                    self.note(format!("start {}", self.members[*at].name));
                    self.revive(*at).await?;
                }
            }
            16 => {
                let a = self.rng.below(3) as usize;
                let b = (a + 1 + self.rng.below(2) as usize) % 3;
                self.count("cut_link");
                self.note(format!("cut {} {}", NAMES[a], NAMES[b]));
                self.net.cut_both(&self.id(a), &self.id(b));
            }
            17 if down.is_empty() => {
                // Cut off for good, so that the others take over while it goes on taking
                // requests from its own clients.
                let at = self.any_running();
                let id = self.id(at);
                for other in (0..3).filter(|other| *other != at) {
                    self.net.cut_both(&id, &self.id(other));
                }
                self.count("isolated");
                self.note(format!("isolate {}", self.members[at].name));
                for _ in 0..3 {
                    self.write().await;
                }
            }
            18 => {
                let at = self.any_running();
                let n = 1 + self.rng.below(20);
                if self.rng.one_in(2) {
                    self.count("armed_power_cut");
                    self.members[at].disk.cut_in(n);
                } else {
                    self.count("armed_failed_sync");
                    self.members[at].disk.fail_in(n);
                }
                self.note(format!("fault at sync {n} of {}", self.members[at].name));
            }
            20 | 21 if down.is_empty() => {
                let all = self.rng.one_in(2);
                self.gap(all).await;
            }
            _ => {
                self.note("heal the links".to_owned());
                self.net.lift_all();
            }
        }
        self.start_the_ended_again().await?;
        // A node whose power went during the step.
        for at in self.running() {
            if let Some(image) = self.members[at].disk.take_after_cut() {
                self.count("power_cut");
                self.note(format!("{} lost power", self.members[at].name));
                self.kill(at, image).await;
            }
        }
        Ok(())
    }

    fn states(&self) -> String {
        self.running()
            .iter()
            .map(|at| {
                let node = self.members[*at].node.as_ref().expect("runs");
                let core = node.cluster_core().expect("clustered");
                let state = core.state();
                let allocation = state.index_by_name(INDEX).map(|m| m.allocation.clone());
                format!(
                    "{}: leader {:?}, {allocation:?}",
                    self.members[*at].name,
                    core.leader_id()
                )
            })
            .collect::<Vec<_>>()
            .join("; ")
    }

    /// Every node knows the process of every node, and its state has all three copies in sync.
    /// Health alone is green for a moment after a restart that the leader has not noticed.
    fn settled(&self) -> bool {
        self.running().len() == 3
            && self.running().iter().all(|via| {
                let node = self.members[*via].node.as_ref().expect("runs");
                let state = node.cluster_core().expect("clustered").state();
                formed(node, 3)
                    && state.index_by_name(INDEX).is_some_and(|meta| {
                        meta.allocation.in_sync.len() == 3 && meta.allocation.recovering.is_empty()
                    })
                    && self.running().iter().all(|at| {
                        let core = self.members[*at].node.as_ref().expect("runs");
                        let own = core.cluster_core().expect("clustered").describe();
                        state
                            .nodes
                            .get(&own.id)
                            .is_some_and(|known| known.process_id == own.process_id)
                    })
            })
    }

    /// A node whose process would have ended is started again, as its supervisor does.
    async fn start_the_ended_again(&mut self) -> Result<(), String> {
        for at in self.running() {
            // A node without power failed for that reason; the caller handles it.
            if self.members[at].disk.power_is_off() {
                continue;
            }
            let node = self.members[at].node.as_ref().expect("runs");
            let ended = tokio::time::timeout(Duration::ZERO, node.failed()).await;
            if let Ok(reason) = ended {
                self.count("ended_itself");
                self.note(format!("{} ended itself: {reason}", self.members[at].name));
                let image = self.members[at].disk.image();
                self.kill(at, image).await;
                self.revive(at).await?;
            }
        }
        Ok(())
    }

    async fn heal(&mut self) -> Result<(), String> {
        self.net.lift_all();
        for member in &self.members {
            member.disk.heal();
        }
        for at in 0..3 {
            if self.members[at].node.is_none() {
                self.revive(at).await?;
            }
        }
        let deadline = tokio::time::Instant::now() + HEALED;
        loop {
            self.start_the_ended_again().await?;
            let green = self.settled()
                && self
                    .call(0, "GET", &format!("/_cluster/health/{INDEX}"), "")
                    .await
                    .is_some_and(|(_, body)| body["status"] == "green");
            if green {
                return Ok(());
            }
            if tokio::time::Instant::now() > deadline {
                return Err(format!(
                    "the healed cluster does not get green: {}",
                    self.states()
                ));
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
    }

    async fn verify(&mut self) -> Result<(), String> {
        for at in 0..3 {
            match self
                .call(at, "POST", &format!("/{INDEX}/_refresh"), "")
                .await
            {
                Some((200, body)) if body["_shards"]["failed"] == 0 => {}
                other => return Err(format!("refresh refused: {other:?}")),
            }
        }
        let mut found = BTreeMap::new();
        for (n, doc) in self.docs.iter().enumerate() {
            let id = format!("d{n}");
            let copies: Vec<_> = self
                .members
                .iter()
                .map(|member| {
                    let engine = member.node.as_ref().and_then(QuorixNode::engine);
                    engine
                        .and_then(|e| e.get_doc(INDEX, &id, true, false).ok().flatten())
                        .map(|s| (s.version, s.seq_no, s.primary_term, s.source.to_vec()))
                })
                .collect();
            if copies.iter().any(|copy| *copy != copies[0]) {
                return Err(format!("the copies of {id} differ: {copies:?}"));
            }
            let seen = copies[0].as_ref().map(|(_, _, _, source)| {
                serde_json::from_slice::<Value>(source)
                    .ok()
                    .and_then(|v| v["v"].as_u64())
                    .unwrap_or(u64::MAX)
            });
            if !doc.allows(seen) {
                return Err(format!(
                    "{id} holds {seen:?}; confirmed {:?}, sent later {:?}",
                    doc.confirmed, doc.pending
                ));
            }
            if let Some(v) = seen {
                found.insert(id, v);
            }
        }
        for at in 0..3 {
            self.verify_search(at, &found).await?;
            self.verify_state(at)?;
        }
        Ok(())
    }

    async fn verify_search(
        &self,
        at: usize,
        expected: &BTreeMap<String, u64>,
    ) -> Result<(), String> {
        let path = format!("/{INDEX}/_search?preference=_only_local");
        let body = r#"{"size":100,"track_total_hits":true,"_source":["v"]}"#;
        let reply = self.call(at, "POST", &path, body).await;
        let Some((200, body)) = reply else {
            return Err(format!(
                "search refused on {}: {reply:?}; {}",
                NAMES[at],
                self.states()
            ));
        };
        let mut found = BTreeMap::new();
        for hit in body["hits"]["hits"].as_array().into_iter().flatten() {
            let id = hit["_id"].as_str().unwrap_or_default().to_owned();
            let v = hit["_source"]["v"].as_u64().unwrap_or(u64::MAX);
            if found.insert(id.clone(), v).is_some() {
                return Err(format!("{id} is there twice on {}", NAMES[at]));
            }
        }
        if found != *expected || body["hits"]["total"]["value"] != expected.len() {
            return Err(format!(
                "the search on {} finds {found:?} (total {}), the copies hold {expected:?}",
                NAMES[at], body["hits"]["total"]
            ));
        }
        Ok(())
    }

    fn verify_state(&self, at: usize) -> Result<(), String> {
        let node = self.members[at].node.as_ref().expect("runs");
        let state = node.cluster_core().expect("clustered").state();
        let meta = state
            .index_by_name(INDEX)
            .ok_or_else(|| format!("{} has no index", NAMES[at]))?;
        let mapping = format!("{:?}", meta.mapping);
        if let Some(lost) = self.fields.iter().find(|f| !mapping.contains(*f)) {
            return Err(format!("{} lost the field {lost}", NAMES[at]));
        }
        if let Some(lost) = self
            .aliases
            .iter()
            .find(|a| state.alias(a).is_none_or(|of| !of.contains_key(INDEX)))
        {
            return Err(format!("{} lost the alias {lost}", NAMES[at]));
        }
        for (name, there) in &self.indices {
            if state.index_by_name(name).is_some() != *there {
                return Err(format!(
                    "{}: the index {name} {}",
                    NAMES[at],
                    if *there { "is lost" } else { "came back" }
                ));
            }
        }
        Ok(())
    }

    async fn start(&mut self) -> Result<(), String> {
        for at in 0..3 {
            self.start_node(at).await?;
        }
        let body = r#"{"settings":{"number_of_shards":1,"number_of_replicas":2},
            "mappings":{"properties":{"v":{"type":"long"}}}}"#;
        self.heal_after_create(body).await
    }

    async fn run(&mut self, steps: u64) -> Result<(), String> {
        self.start().await?;
        for step in 0..steps {
            let started = tokio::time::Instant::now();
            self.step().await?;
            self.note(format!("step {step}: {:?}", started.elapsed()));
        }
        self.heal().await?;
        self.verify().await
    }

    async fn heal_after_create(&mut self, body: &str) -> Result<(), String> {
        let deadline = tokio::time::Instant::now() + HEALED;
        while !(0..3).all(|at| formed(self.members[at].node.as_ref().expect("runs"), 3)) {
            if tokio::time::Instant::now() > deadline {
                return Err("the cluster does not form".to_owned());
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        match self.call(0, "PUT", &format!("/{INDEX}"), body).await {
            Some((200, _)) => {}
            other => return Err(format!("create index: {other:?}")),
        }
        self.heal().await
    }

    async fn stop(&mut self) {
        self.net.lift_all();
        for member in &mut self.members {
            member.disk.heal();
        }
        for member in self.members.iter_mut().rev() {
            if let Some(node) = member.node.take() {
                let _ = node.shutdown_gracefully(STOP).await;
            }
        }
    }
}

fn simulation(seed: u64) -> Sim {
    let dir = TempDir::new("sim");
    let disks: Vec<_> = NAMES
        .iter()
        .enumerate()
        .map(|(at, name)| {
            let base = dir.0.join(name);
            std::fs::create_dir_all(&base).expect("node dir");
            let base = base.canonicalize().expect("node dir");
            Arc::new(Disk::new(base, seed ^ (at as u64 + 1), WAL_FILE_BYTES))
        })
        .collect();
    observe(Some(Arc::new(Disks(disks.clone()))));
    Sim {
        members: NAMES
            .iter()
            .zip(&disks)
            .map(|(name, disk)| Member {
                name,
                disk: Arc::clone(disk),
                ports: Ports::default(),
                id: None,
                node: None,
                left: None,
            })
            .collect(),
        dir,
        net: Net::new(),
        rng: Rng(seed),
        docs: vec![Doc::default(); IDS as usize],
        next_value: 0,
        fields: BTreeSet::new(),
        aliases: BTreeSet::new(),
        indices: BTreeMap::new(),
        next_name: 0,
        log: Vec::new(),
        counters: BTreeMap::new(),
    }
}

async fn run_seed(seed: u64, steps: u64) -> (Result<(), String>, BTreeMap<&'static str, u64>) {
    let mut sim = simulation(seed);
    let result = sim.run(steps).await;
    if std::env::var_os("CLUSTER_SIM_TRACE").is_some() {
        eprintln!(
            "CLUSTER_SIM trace of seed {seed}\n  {}",
            sim.log.join("\n  ")
        );
    }
    sim.stop().await;
    observe(None);
    let result = result.map_err(|err| format!("{err}\n  {}", sim.log.join("\n  ")));
    (result, sim.counters)
}

/// `None` when the node gave no answer.
/// With the commit of a flush held on the primary or on a replica, writes are taken by all
/// copies, and a copy that comes back meanwhile is recovered and holds the same in the end.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn copies_take_writes_and_recover_while_a_commit_is_held() {
    let mut sim = simulation(1);
    sim.start().await.unwrap();
    for n in 0..4 {
        sim.write_to(0, n, false).await;
    }
    for held_primary in [true, false] {
        let primary = sim.primary().expect("a primary");
        let [held, away] = {
            let mut replicas = (0..3).filter(|at| *at != primary);
            let first = replicas.next().expect("two replicas");
            let second = replicas.next().expect("two replicas");
            if held_primary {
                [primary, second]
            } else {
                [first, second]
            }
        };
        let image = sim.members[away].disk.image();
        sim.kill(away, image).await;
        assert!(
            sim.copies_in_sync(primary, 2).await,
            "the copy is not removed"
        );
        // Something for the flush to commit, and for the returning copy to catch up.
        sim.write_to(primary, 4, false).await;
        let disk = Arc::clone(&sim.members[held].disk);
        disk.commit.hold();
        let to: SocketAddr = addr(sim.members[held].node.as_ref().expect("runs"));
        let path = format!("/{INDEX}/_flush");
        let flush = tokio::spawn(async move { send(to, "POST", &path, "").await });
        while !disk.commit.holds() && !flush.is_finished() {
            tokio::task::yield_now().await;
        }
        assert!(disk.commit.holds(), "the flush wrote no commit");
        sim.revive(away).await.unwrap();
        for (n, delete) in [(5, false), (1, true), (2, false), (6, false)] {
            let (method, path, body, content) = sim.request(n, delete);
            let reply = sim.call(primary, method, &path, &body).await;
            // The second round deletes what the first one has deleted already.
            assert!(
                matches!(reply, Some((200 | 201, _))) || delete && matches!(reply, Some((404, _))),
                "{method} {path} during the held commit: {reply:?}"
            );
            sim.record(primary, n, content, &reply);
        }
        assert!(
            !disk.commit.ran_out(),
            "a write waited for the held commit (primary held: {held_primary})"
        );
        disk.commit.release();
        flush.await.unwrap();
        sim.heal().await.unwrap();
        sim.verify().await.unwrap();
    }
    sim.stop().await;
    observe(None);
}

async fn send(to: SocketAddr, method: &str, path: &str, body: &str) -> Option<(u16, Value)> {
    let reply = tokio::time::timeout(REQUEST, http_request(to, method, path, body))
        .await
        .ok()?
        .ok()?;
    Some((reply.status, reply.json().unwrap_or(Value::Null)))
}

fn setting(name: &str, default: u64) -> u64 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 6)]
async fn seeded_cluster() {
    let first = setting("CLUSTER_SIM_START", 0);
    let mut total = BTreeMap::new();
    let mut failures = Vec::new();
    for seed in first..first + setting("CLUSTER_SIM_SEEDS", 1) {
        let (result, counters) = run_seed(seed, setting("CLUSTER_SIM_STEPS", 25)).await;
        for (name, n) in counters {
            *total.entry(name).or_insert(0) += n;
        }
        eprintln!("CLUSTER_SIM seed {seed} done: {}", result.is_ok());
        if let Err(err) = result {
            eprintln!("CLUSTER_SIM seed {seed} failed: {err}");
            failures.push(seed);
            if failures.len() as u64 >= setting("CLUSTER_SIM_FAILURES", 1) {
                break;
            }
        }
    }
    assert!(failures.is_empty(), "failed seeds: {failures:?}");
    eprintln!("CLUSTER_SIM counters={total:?}");
}
