//! Writers and readers. Every document id belongs to one writer, which writes it one request
//! at a time, so the last acknowledged state of an id is well defined.

use std::net::SocketAddr;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

use serde_json::{Value, json};

use super::http::{self, Failure, Reply};
use super::ledger::{Kind, Ledger, Outcome, State};
use super::nodes::{NodeView, RUNNING};
use super::rng::Rng;

pub const INDEX: &str = "chaos";

struct Flight<'a>(&'a AtomicU64);

impl Drop for Flight<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

pub struct Load {
    pub ledger: Mutex<Ledger>,
    pub views: Vec<Arc<NodeView>>,
    pub stop: AtomicBool,
    /// Set while a check needs the writers to stand still.
    pub pause: AtomicBool,
    /// Writes that are on their way.
    pub in_flight: AtomicU64,
    pub ops: AtomicU64,
    pub hang_limit: Duration,
    pub hung: Mutex<Vec<String>>,
    pub reads: AtomicU64,
    pub read_errors: AtomicU64,
    pub pool: u64,
}

impl Load {
    pub fn ledger(&self) -> MutexGuard<'_, Ledger> {
        self.ledger.lock().unwrap_or_else(|p| p.into_inner())
    }

    fn pick(&self, rng: &mut Rng) -> &Arc<NodeView> {
        let running: Vec<&Arc<NodeView>> =
            self.views.iter().filter(|v| v.life() == RUNNING).collect();
        if running.is_empty() || rng.chance(8) {
            &self.views[rng.index(self.views.len())]
        } else {
            running[rng.index(running.len())]
        }
    }

    /// One request to `view` with the limit of the run, shorter for a node that is not
    /// running. A request that outlives the limit on an undisturbed node is noted as hung.
    fn send(
        &self,
        view: &NodeView,
        method: &str,
        path: &str,
        body: &str,
    ) -> Result<Reply, Failure> {
        let start = view.now_ms();
        let limit = if view.life() == RUNNING {
            self.hang_limit
        } else {
            Duration::from_secs(5)
        };
        let reply = http::request(view.http, method, path, body, limit);
        if matches!(reply, Err(Failure::TimedOut)) && !view.disturbed_since(start) {
            let mut hung = self.hung.lock().unwrap_or_else(|p| p.into_inner());
            if hung.len() < 40 {
                hung.push(format!(
                    "{method} {path} on {} had no answer in {}s",
                    view.name,
                    limit.as_secs()
                ));
            }
        }
        reply
    }
}

fn error_label(status: u16, item: &Value) -> String {
    let error = if item["error"].is_object() {
        &item["error"]
    } else {
        item
    };
    let kind = error["type"].as_str().unwrap_or("?");
    let reason = error["reason"].as_str().unwrap_or("");
    let reason: String = reason.chars().take(80).collect();
    format!("{status} {kind}: {reason}")
}

fn outcome_of_item(kind: Kind, status: u16, item: &Value) -> Outcome {
    let seq = item["_seq_no"].as_i64().filter(|s| *s >= 0);
    let term = item["_primary_term"].as_u64().filter(|t| *t >= 1);
    let version = item["_version"].as_u64().unwrap_or(0);
    match status {
        200 | 201 => match (seq, term) {
            (Some(seq_no), Some(term)) => Outcome::Acked {
                seq_no,
                term,
                version,
            },
            _ => Outcome::Bad(format!("status {status} without seq_no and term: {item}")),
        },
        404 if kind == Kind::Delete && seq.is_some() && term.is_some() => Outcome::Acked {
            seq_no: seq.unwrap_or(0),
            term: term.unwrap_or(0),
            version,
        },
        400..=499 => Outcome::NoEffect,
        _ => Outcome::Unknown { timed_out: false },
    }
}

struct Pending {
    id: String,
    kind: Kind,
    op: u64,
}

impl Pending {
    fn applied(&self) -> State {
        if self.kind == Kind::Delete {
            State::Absent
        } else {
            State::Present(self.op)
        }
    }
}

fn source(w: u64, op: u64, rng: &mut Rng) -> Value {
    let pad = "x".repeat(rng.range(0, 200) as usize);
    json!({"op": op, "w": w, "pad": pad})
}

fn pick_kind(rng: &mut Rng) -> Kind {
    match rng.below(100) {
        0..=39 => Kind::Index,
        40..=54 => Kind::Create,
        55..=79 => Kind::Update,
        _ => Kind::Delete,
    }
}

pub fn writer(load: &Load, seed: u64, w: u64) {
    let mut rng = Rng::derive(seed, 100 + w);
    while !load.stop.load(Ordering::SeqCst) {
        if load.pause.load(Ordering::SeqCst) {
            std::thread::sleep(Duration::from_millis(20));
            continue;
        }
        load.in_flight.fetch_add(1, Ordering::SeqCst);
        let _flight = Flight(&load.in_flight);
        let view = load.pick(&mut rng);
        let term_at_start = load.ledger().max_term();
        if rng.chance(15) {
            bulk(load, view, w, &mut rng, term_at_start);
        } else {
            let id = format!("w{w}-{}", rng.below(load.pool));
            let kind = pick_kind(&mut rng);
            let op = load.ops.fetch_add(1, Ordering::SeqCst);
            let p = Pending { id, kind, op };
            let (method, path, body) = single_request(&p, w, &mut rng);
            let reply = load.send(view, method, &path, &body);
            let reply_kind = reply.as_ref().map(|_| ()).map_err(|f| *f);
            let outcome = match reply {
                Ok(r) => {
                    let item = r.json().unwrap_or(Value::Null);
                    let outcome = outcome_of_item(kind, r.status, &item);
                    if r.status >= 400 {
                        load.ledger().count_error(error_label(r.status, &item));
                    }
                    outcome
                }
                Err(Failure::NotSent) => Outcome::NoEffect,
                Err(Failure::TimedOut) => Outcome::Unknown { timed_out: true },
                Err(Failure::Unknown) => Outcome::Unknown { timed_out: false },
            };
            if let Err(f) = &reply_kind {
                load.ledger().count_error(format!("client: {f:?}"));
            }
            load.ledger()
                .record(&p.id, p.kind, p.op, p.applied(), &outcome, term_at_start);
        }
        std::thread::sleep(Duration::from_millis(rng.range(2, 15)));
    }
}

/// Flushes, refreshes and merges on random nodes while faults come, so that a kill can land in
/// the middle of one. Failures are only counted: the nodes may be down.
pub fn maintenance(load: &Load, seed: u64) {
    let mut rng = Rng::derive(seed, 900);
    while !load.stop.load(Ordering::SeqCst) {
        let view = load.pick(&mut rng);
        let (path, label) = match rng.below(4) {
            0 => (format!("/{INDEX}/_flush"), "flush"),
            1 => (format!("/{INDEX}/_refresh"), "refresh"),
            2 => (
                format!("/{INDEX}/_forcemerge?max_num_segments=1"),
                "forcemerge",
            ),
            _ => (format!("/{INDEX}/_flush?force=true"), "forced flush"),
        };
        match load.send(view, "POST", &path, "") {
            Ok(r) if r.status >= 400 => {
                let item = r.json().unwrap_or(Value::Null);
                load.ledger()
                    .count_error(format!("{label}: {}", error_label(r.status, &item)));
            }
            Err(f) => load.ledger().count_error(format!("{label}: client {f:?}")),
            Ok(_) => {}
        }
        std::thread::sleep(Duration::from_millis(rng.range(300, 2500)));
    }
}

fn single_request(p: &Pending, w: u64, rng: &mut Rng) -> (&'static str, String, String) {
    let id = &p.id;
    match p.kind {
        Kind::Index => (
            "PUT",
            format!("/{INDEX}/_doc/{id}"),
            source(w, p.op, rng).to_string(),
        ),
        Kind::Create => (
            "PUT",
            format!("/{INDEX}/_create/{id}"),
            source(w, p.op, rng).to_string(),
        ),
        Kind::Update => (
            "POST",
            format!("/{INDEX}/_update/{id}"),
            json!({"doc": {"op": p.op}}).to_string(),
        ),
        Kind::Delete => ("DELETE", format!("/{INDEX}/_doc/{id}"), String::new()),
    }
}

fn bulk(load: &Load, view: &NodeView, w: u64, rng: &mut Rng, term_at_start: u64) {
    let count = rng.range(2, 6);
    let mut ids: Vec<u64> = Vec::new();
    while (ids.len() as u64) < count {
        let n = rng.below(load.pool);
        if !ids.contains(&n) {
            ids.push(n);
        }
    }
    let mut items = Vec::new();
    let mut body = String::new();
    for n in ids {
        let kind = pick_kind(rng);
        let op = load.ops.fetch_add(1, Ordering::SeqCst);
        let p = Pending {
            id: format!("w{w}-{n}"),
            kind,
            op,
        };
        let name = match kind {
            Kind::Index => "index",
            Kind::Create => "create",
            Kind::Update => "update",
            Kind::Delete => "delete",
        };
        body.push_str(&json!({ name: {"_id": p.id} }).to_string());
        body.push('\n');
        match kind {
            Kind::Index | Kind::Create => {
                body.push_str(&source(w, op, rng).to_string());
                body.push('\n');
            }
            Kind::Update => {
                body.push_str(&json!({"doc": {"op": op}}).to_string());
                body.push('\n');
            }
            Kind::Delete => {}
        }
        items.push(p);
    }
    let reply = load.send(view, "POST", &format!("/{INDEX}/_bulk"), &body);
    let parsed = match &reply {
        Ok(r) if r.status == 200 => r.json(),
        _ => None,
    };
    let results = parsed
        .as_ref()
        .and_then(|j| j["items"].as_array())
        .filter(|a| a.len() == items.len());
    let mut ledger = load.ledger();
    for (i, p) in items.iter().enumerate() {
        let outcome = if let Some(results) = results {
            let item = results[i]
                .as_object()
                .and_then(|o| o.values().next())
                .cloned()
                .unwrap_or(Value::Null);
            let status = item["status"]
                .as_u64()
                .and_then(|s| u16::try_from(s).ok())
                .unwrap_or(500);
            if status >= 400 {
                ledger.count_error(error_label(status, &item));
            }
            outcome_of_item(p.kind, status, &item)
        } else {
            match &reply {
                Err(Failure::NotSent) => Outcome::NoEffect,
                Err(Failure::TimedOut) => Outcome::Unknown { timed_out: true },
                Ok(r) if (400..500).contains(&r.status) => Outcome::NoEffect,
                _ => Outcome::Unknown { timed_out: false },
            }
        };
        ledger.record(&p.id, p.kind, p.op, p.applied(), &outcome, term_at_start);
    }
}

/// What one node holds for one id.
#[derive(Debug, PartialEq, Eq, Clone)]
pub struct Seen {
    pub state: State,
    pub seq_no: i64,
    pub term: u64,
    pub version: u64,
}

pub fn read_doc(addr: SocketAddr, id: &str, limit: Duration) -> Result<Seen, String> {
    let reply = http::request(addr, "GET", &format!("/{INDEX}/_doc/{id}"), "", limit)
        .map_err(|f| format!("{f:?}"))?;
    let json = reply
        .json()
        .ok_or_else(|| format!("status {}", reply.status))?;
    match reply.status {
        200 if json["found"] == true => Ok(Seen {
            state: State::Present(json["_source"]["op"].as_u64().unwrap_or(u64::MAX)),
            seq_no: json["_seq_no"].as_i64().unwrap_or(-1),
            term: json["_primary_term"].as_u64().unwrap_or(0),
            version: json["_version"].as_u64().unwrap_or(0),
        }),
        404 if json["found"] == false => Ok(Seen {
            state: State::Absent,
            seq_no: -1,
            term: 0,
            version: 0,
        }),
        status => Err(format!("status {status}: {}", reply.body)),
    }
}

pub fn reader(load: &Load, seed: u64, r: u64, writers: u64) {
    let mut rng = Rng::derive(seed, 500 + r);
    while !load.stop.load(Ordering::SeqCst) {
        let view = load.pick(&mut rng);
        let id = format!("w{}-{}", rng.below(writers), rng.below(load.pool));
        let high = load.ledger().high(&id);
        let reply = load.send(view, "GET", &format!("/{INDEX}/_doc/{id}"), "");
        load.reads.fetch_add(1, Ordering::SeqCst);
        match reply {
            Ok(r) if r.status == 200 => {
                let json = r.json().unwrap_or(Value::Null);
                let seq = json["_seq_no"].as_i64().unwrap_or(-1);
                let term = json["_primary_term"].as_u64().unwrap_or(0);
                if let Some(high) = high
                    && (term, seq) < high
                {
                    load.ledger().warn(format!(
                        "at {:.1}s stale read of [{id}] on {}: (term {term}, seq_no {seq}) below the acknowledged {high:?}",
                        view.now_ms() as f64 / 1000.0,
                        view.name
                    ));
                }
            }
            Ok(r) if r.status == 404 => {}
            _ => {
                load.read_errors.fetch_add(1, Ordering::SeqCst);
            }
        }
        std::thread::sleep(Duration::from_millis(rng.range(5, 30)));
    }
}
