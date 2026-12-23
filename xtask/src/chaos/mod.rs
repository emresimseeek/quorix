//! `cargo xtask cluster-chaos`: three real node processes, writers and readers, and a seeded
//! plan of kills, stops and freezes. At the end every acknowledged write must still be there
//! and the copies must be equal. Not part of the normal test round.

mod http;
mod ledger;
mod load;
mod nodes;
mod plan;
mod rng;
mod verify;

use std::fs::{self, File};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde_json::json;

use ledger::Ledger;
use load::{INDEX, Load};
use nodes::Cluster;
use plan::{Journal, wait_green};
use rng::Rng;

const USAGE: &str = "Usage: cargo xtask cluster-chaos [--minutes N] [--seed N] [--nodes N] [--binary PATH]\n\
    \x20      [--out DIR] [--base-port N] [--writers N] [--readers N] [--ids N] [--hang-limit SECS]";

struct Options {
    minutes: f64,
    seed: u64,
    nodes: usize,
    binary: PathBuf,
    out: Option<PathBuf>,
    base_port: u16,
    writers: u64,
    readers: u64,
    ids: u64,
    hang_limit: u64,
}

fn parse(args: Vec<String>) -> Result<Options, String> {
    let default_seed = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(1, |d| d.as_secs());
    let release = PathBuf::from("target/release/quorix");
    let mut o = Options {
        minutes: 3.0,
        seed: default_seed,
        nodes: 3,
        binary: if release.exists() {
            release
        } else {
            PathBuf::from("target/debug/quorix")
        },
        out: None,
        base_port: 27300,
        writers: 3,
        readers: 2,
        ids: 80,
        hang_limit: 100,
    };
    let mut it = args.into_iter();
    while let Some(flag) = it.next() {
        let mut value = || {
            it.next()
                .ok_or_else(|| format!("{flag} needs a value\n{USAGE}"))
        };
        let bad = |e: &dyn std::fmt::Display| format!("{flag}: {e}");
        match flag.as_str() {
            "--minutes" => o.minutes = value()?.parse().map_err(|e| bad(&e))?,
            "--seed" => o.seed = value()?.parse().map_err(|e| bad(&e))?,
            "--nodes" => o.nodes = value()?.parse().map_err(|e| bad(&e))?,
            "--binary" => o.binary = PathBuf::from(value()?),
            "--out" => o.out = Some(PathBuf::from(value()?)),
            "--base-port" => o.base_port = value()?.parse().map_err(|e| bad(&e))?,
            "--writers" => o.writers = value()?.parse().map_err(|e| bad(&e))?,
            "--readers" => o.readers = value()?.parse().map_err(|e| bad(&e))?,
            "--ids" => o.ids = value()?.parse().map_err(|e| bad(&e))?,
            "--hang-limit" => o.hang_limit = value()?.parse().map_err(|e| bad(&e))?,
            _ => return Err(format!("unknown option {flag}\n{USAGE}")),
        }
    }
    if !(1..=5).contains(&o.nodes) || o.writers == 0 || o.ids == 0 || o.minutes <= 0.0 {
        return Err(format!("nodes must be 1 to 5, the others above 0\n{USAGE}"));
    }
    if o.base_port < 27000 {
        return Err("ports below 27000 are not for this tool".to_owned());
    }
    Ok(o)
}

pub fn run(args: Vec<String>) -> Result<(), String> {
    let o = parse(args)?;
    if !o.binary.exists() {
        return Err(format!("no binary at {}", o.binary.display()));
    }
    let out = o
        .out
        .clone()
        .unwrap_or_else(|| PathBuf::from(format!("target/cluster-chaos/seed-{}", o.seed)));
    let _ = fs::remove_dir_all(&out);
    fs::create_dir_all(&out).map_err(|e| e.to_string())?;
    let data = std::env::temp_dir().join(format!("quorix-chaos-{}-{}", std::process::id(), o.seed));
    fs::create_dir_all(&data).map_err(|e| e.to_string())?;

    let started = Instant::now();
    let mut cluster = Cluster::new(o.nodes, o.base_port, &o.binary, &data, &out, started)?;
    let mut journal = Journal::new(started);
    println!("seed {}", o.seed);
    println!("node logs and the acknowledged writes: {}", out.display());
    let result = drive(&o, &out, started, &mut cluster, &mut journal);
    cluster.shutdown();
    cluster.remove_data();
    let _ = fs::remove_dir_all(&data);
    let _ = fs::write(out.join("journal.txt"), journal.lines.join("\n"));
    result
}

fn drive(
    o: &Options,
    out: &std::path::Path,
    started: Instant,
    cluster: &mut Cluster,
    journal: &mut Journal,
) -> Result<(), String> {
    let mut failures: Vec<String> = Vec::new();
    for i in 0..cluster.len() {
        cluster.start(i)?;
    }
    journal.note("nodes started");
    if !wait_green(cluster, Duration::from_secs(120)) {
        return Err("the cluster did not form within 120s".to_owned());
    }
    create_index(cluster, o.nodes)?;
    journal.note("index created");

    let acks = File::create(out.join("acknowledged.jsonl")).map_err(|e| e.to_string())?;
    let load = Arc::new(Load {
        ledger: Mutex::new(Ledger::new(acks)),
        views: cluster.views(),
        stop: AtomicBool::new(false),
        pause: AtomicBool::new(false),
        in_flight: AtomicU64::new(0),
        ops: AtomicU64::new(1),
        hang_limit: Duration::from_secs(o.hang_limit),
        hung: Mutex::new(Vec::new()),
        reads: AtomicU64::new(0),
        read_errors: AtomicU64::new(0),
        pool: o.ids,
    });
    let mut threads = Vec::new();
    for w in 0..o.writers {
        let l = Arc::clone(&load);
        let seed = o.seed;
        threads.push(std::thread::spawn(move || load::writer(&l, seed, w)));
    }
    {
        let l = Arc::clone(&load);
        let seed = o.seed;
        threads.push(std::thread::spawn(move || load::maintenance(&l, seed)));
    }
    for r in 0..o.readers {
        let l = Arc::clone(&load);
        let (seed, writers) = (o.seed, o.writers);
        threads.push(std::thread::spawn(move || {
            load::reader(&l, seed, r, writers)
        }));
    }

    let end = started + Duration::from_secs_f64(o.minutes * 60.0);
    let mut rng = Rng::derive(o.seed, 1);
    plan::run(cluster, &mut rng, journal, end, &mut failures, &load);

    journal.note("plan ended; writers stop, all nodes run");
    load.stop.store(true, Ordering::SeqCst);
    for t in threads {
        let _ = t.join();
    }
    cluster.watch();
    plan::heal(cluster, journal, &mut failures);
    let green = wait_green(cluster, Duration::from_secs(180));
    journal.note(if green {
        "green"
    } else {
        "no green within 180s"
    });
    if !green {
        failures.push("the cluster was not green within 180s with all nodes running".to_owned());
        dump(cluster, out);
    }
    cluster.watch();
    failures.extend(verify::check(cluster, &load));

    let ledger = load.ledger();
    println!(
        "writes acknowledged {}, unknown {}, reads {} (errors {}), ids {}",
        ledger.acked,
        ledger.unknown,
        load.reads.load(Ordering::SeqCst),
        load.read_errors.load(Ordering::SeqCst),
        ledger.ids().len()
    );
    for (what, count) in &ledger.errors {
        println!("answer {count:6} x {what}");
    }
    for w in &ledger.warnings {
        println!("warning: {w}");
    }
    if failures.is_empty() {
        println!("seed {}: all checks passed", o.seed);
        Ok(())
    } else {
        let _ = fs::write(out.join("failures.txt"), failures.join("\n"));
        for f in failures.iter().take(25) {
            println!("FAILED: {f}");
        }
        if failures.len() > 25 {
            println!(
                "... {} more in {}",
                failures.len() - 25,
                out.join("failures.txt").display()
            );
        }
        Err(format!(
            "seed {}: {} check(s) failed",
            o.seed,
            failures.len()
        ))
    }
}

fn create_index(cluster: &mut Cluster, nodes: usize) -> Result<(), String> {
    let body = json!({
        "settings": {"number_of_shards": 1, "number_of_replicas": nodes - 1},
        "mappings": {"properties": {"op": {"type": "long"}, "w": {"type": "long"}}}
    })
    .to_string();
    let end = Instant::now() + Duration::from_secs(120);
    while Instant::now() < end {
        for i in 0..cluster.len() {
            let r = http::request(
                cluster.addr(i),
                "PUT",
                &format!("/{INDEX}"),
                &body,
                Duration::from_secs(30),
            );
            if r.as_ref().is_ok_and(|r| r.status == 200) {
                if wait_green(cluster, Duration::from_secs(120)) {
                    return Ok(());
                }
                return Err("the new index did not turn green".to_owned());
            }
        }
        std::thread::sleep(Duration::from_secs(1));
    }
    Err("the index could not be created".to_owned())
}

/// Writes what every node reports about the cluster, for a run that did not settle.
fn dump(cluster: &Cluster, out: &std::path::Path) {
    let mut text = String::new();
    for i in 0..cluster.len() {
        for path in [
            "/_cluster/health",
            "/_cat/nodes?v",
            "/_cat/shards?v",
            "/_cat/recovery?v",
            "/_cluster/state",
        ] {
            let reply = http::request(cluster.addr(i), "GET", path, "", Duration::from_secs(10));
            let body = match reply {
                Ok(r) => format!("{} {}", r.status, r.body),
                Err(f) => format!("{f:?}"),
            };
            text.push_str(&format!("== {} {path}\n{body}\n", cluster.name(i)));
        }
    }
    let _ = fs::write(out.join("state-dump.txt"), text);
}
