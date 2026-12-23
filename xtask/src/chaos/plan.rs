//! The seeded plan of faults and the journal of what it did.

use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use super::http;
use super::load::{INDEX, Load};
use super::nodes::{Cluster, FROZEN, RUNNING};
use super::rng::Rng;
use super::verify;

pub struct Journal {
    start: Instant,
    pub lines: Vec<String>,
}

impl Journal {
    pub fn new(start: Instant) -> Self {
        Self {
            start,
            lines: Vec::new(),
        }
    }

    pub fn elapsed_secs(&self) -> u64 {
        self.start.elapsed().as_secs()
    }

    pub fn note(&mut self, text: &str) {
        let line = format!("[{:7.1}s] {text}", self.start.elapsed().as_secs_f64());
        println!("{line}");
        self.lines.push(line);
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Fault {
    Kill,
    Term,
    Freeze,
}

impl Fault {
    fn pick(rng: &mut Rng) -> Self {
        match rng.below(100) {
            0..=39 => Self::Kill,
            40..=69 => Self::Term,
            _ => Self::Freeze,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Kill => "SIGKILL",
            Self::Term => "SIGTERM",
            Self::Freeze => "SIGSTOP",
        }
    }
}

/// The index of the node that leads and the one that holds the primary, as a running node
/// reports them.
fn roles(cluster: &Cluster) -> (Option<usize>, Option<usize>) {
    let by_name = |name: &str| (0..cluster.len()).find(|i| cluster.name(*i) == name);
    for i in 0..cluster.len() {
        if cluster.life(i) != RUNNING {
            continue;
        }
        let limit = Duration::from_secs(3);
        let leader = http::request(
            cluster.addr(i),
            "GET",
            "/_cat/master?format=json",
            "",
            limit,
        )
        .ok()
        .and_then(|r| r.json())
        .and_then(|j| j[0]["node"].as_str().and_then(by_name));
        let primary = http::request(
            cluster.addr(i),
            "GET",
            &format!("/_cat/shards/{INDEX}?format=json"),
            "",
            limit,
        )
        .ok()
        .and_then(|r| r.json())
        .and_then(|j| {
            j.as_array()?
                .iter()
                .find(|s| s["prirep"] == "p")
                .and_then(|s| s["node"].as_str().and_then(by_name))
        });
        if leader.is_some() || primary.is_some() {
            return (leader, primary);
        }
    }
    (None, None)
}

fn choose_targets(
    cluster: &Cluster,
    rng: &mut Rng,
    journal: &mut Journal,
) -> (Vec<usize>, Option<usize>) {
    let n = cluster.len();
    let (leader, primary) = roles(cluster);
    let random = rng.index(n);
    let (label, mut targets) = match rng.below(100) {
        0..=24 => ("a node", vec![random]),
        25..=44 => ("the leader", vec![leader.unwrap_or(random)]),
        45..=64 => ("the primary", vec![primary.unwrap_or(random)]),
        65..=79 if n >= 2 => {
            let a = leader.unwrap_or(random);
            let b = primary.filter(|p| *p != a).unwrap_or((a + 1) % n);
            ("the leader and the primary", vec![a, b])
        }
        80..=92 if n >= 2 => {
            let a = random;
            ("two nodes", vec![a, (a + 1 + rng.index(n - 1)) % n])
        }
        _ => ("all nodes", (0..n).collect()),
    };
    targets.sort_unstable();
    targets.dedup();
    journal.note(&format!(
        "target: {label} (leader {}, primary {})",
        leader.map_or("?", |i| cluster.name(i)),
        primary.map_or("?", |i| cluster.name(i)),
    ));
    (targets, primary)
}

fn wait_with_watch(cluster: &mut Cluster, span: Duration) {
    let end = Instant::now() + span;
    while Instant::now() < end {
        cluster.watch();
        std::thread::sleep(Duration::from_millis(200));
    }
}

/// Starts every node that is down and resumes every frozen one.
pub fn heal(cluster: &mut Cluster, journal: &mut Journal, failures: &mut Vec<String>) {
    for i in 0..cluster.len() {
        if cluster.life(i) == FROZEN {
            journal.note(&format!("resume {}", cluster.name(i)));
            cluster.thaw(i);
        } else if cluster.life(i) != RUNNING {
            journal.note(&format!("start {}", cluster.name(i)));
            if let Err(e) = cluster.start(i) {
                failures.push(e);
            }
        }
    }
}

/// `true` when every running node reports green with all nodes in the cluster.
pub fn is_green(cluster: &Cluster) -> bool {
    let mut seen = 0;
    for i in 0..cluster.len() {
        if cluster.life(i) != RUNNING {
            return false;
        }
        let reply = http::request(
            cluster.addr(i),
            "GET",
            "/_cluster/health",
            "",
            Duration::from_secs(3),
        );
        let ok = reply.ok().and_then(|r| r.json()).is_some_and(|j| {
            j["status"] == "green" && j["number_of_nodes"].as_u64() == Some(cluster.len() as u64)
        });
        if !ok {
            return false;
        }
        seen += 1;
    }
    seen == cluster.len()
}

pub fn wait_green(cluster: &mut Cluster, limit: Duration) -> bool {
    let end = Instant::now() + limit;
    while Instant::now() < end {
        cluster.watch();
        if is_green(cluster) {
            return true;
        }
        std::thread::sleep(Duration::from_millis(500));
    }
    false
}

pub fn run(
    cluster: &mut Cluster,
    rng: &mut Rng,
    journal: &mut Journal,
    end: Instant,
    failures: &mut Vec<String>,
    load: &Load,
) {
    let mut round = 0;
    while Instant::now() < end {
        round += 1;
        cluster.watch();
        journal.note(&format!("round {round}"));
        let (targets, primary) = choose_targets(cluster, rng, journal);
        let mut faults = Vec::new();
        let mixed = rng.chance(25);
        let first = Fault::pick(rng);
        for t in &targets {
            let fault = if mixed { Fault::pick(rng) } else { first };
            faults.push((*t, fault));
            journal.note(&format!("{} {}", fault.name(), cluster.name(*t)));
            match fault {
                Fault::Kill => cluster.kill(*t),
                Fault::Term => {
                    if let Err(e) = cluster.term(*t, Duration::from_secs(60)) {
                        failures.push(e);
                    }
                }
                Fault::Freeze => cluster.freeze(*t),
            }
        }
        let frozen_primary = primary.filter(|p| faults.contains(&(*p, Fault::Freeze)));
        let freezes = faults.iter().any(|(_, f)| *f == Fault::Freeze);
        let long = rng.chance(if freezes { 35 } else { 10 });
        let dwell = if long {
            rng.range(32, 40)
        } else {
            rng.range(1, 18)
        };
        journal.note(&format!("hold the fault for {dwell}s"));
        wait_with_watch(cluster, Duration::from_secs(dwell));
        if frozen_primary.is_some()
            && (0..cluster.len())
                .filter(|i| cluster.life(*i) == RUNNING)
                .count()
                > cluster.len() / 2
        {
            // The frozen primary wakes up only after another copy took over.
            let end = Instant::now() + Duration::from_secs(60);
            let mut taken = false;
            while Instant::now() < end {
                cluster.watch();
                if roles(cluster).1.is_some_and(|p| Some(p) != frozen_primary) {
                    taken = true;
                    break;
                }
                std::thread::sleep(Duration::from_millis(300));
            }
            journal.note(if taken {
                "another primary took over"
            } else {
                "no other primary within 60s"
            });
            wait_with_watch(cluster, Duration::from_millis(rng.range(0, 2500)));
        }
        for (t, fault) in &faults {
            match fault {
                Fault::Freeze => {
                    journal.note(&format!("SIGCONT {}", cluster.name(*t)));
                    cluster.thaw(*t);
                }
                _ => {
                    journal.note(&format!("start {}", cluster.name(*t)));
                    if let Err(e) = cluster.start(*t) {
                        failures.push(e);
                    }
                }
            }
            if rng.chance(50) {
                wait_with_watch(cluster, Duration::from_millis(rng.range(100, 3000)));
            }
        }
        if rng.chance(20) {
            bounce(cluster, rng, journal, &faults, failures);
        }
        if rng.chance(40) {
            let ok = wait_green(cluster, Duration::from_secs(60));
            journal.note(if ok {
                "green again"
            } else {
                "not green after 60s"
            });
            if ok {
                probe(cluster, journal, failures, load);
            }
        } else {
            wait_with_watch(cluster, Duration::from_secs(rng.range(1, 12)));
        }
    }
}

/// Kills the nodes that were just started once more, while they recover or the cluster
/// promotes a copy, and starts them again.
fn bounce(
    cluster: &mut Cluster,
    rng: &mut Rng,
    journal: &mut Journal,
    faults: &[(usize, Fault)],
    failures: &mut Vec<String>,
) {
    wait_with_watch(cluster, Duration::from_millis(rng.range(200, 6000)));
    let mut hit = Vec::new();
    for (t, fault) in faults {
        if *fault != Fault::Freeze && cluster.life(*t) == RUNNING {
            journal.note(&format!(
                "bounce: SIGKILL {} during recovery",
                cluster.name(*t)
            ));
            cluster.kill(*t);
            hit.push(*t);
        }
    }
    wait_with_watch(cluster, Duration::from_secs(rng.range(0, 6)));
    for t in hit {
        journal.note(&format!("start {}", cluster.name(t)));
        if let Err(e) = cluster.start(t) {
            failures.push(e);
        }
    }
}

/// With the writers standing still, every copy must hold the same, allowed state of every id.
fn probe(cluster: &Cluster, journal: &mut Journal, failures: &mut Vec<String>, load: &Load) {
    load.pause.store(true, Ordering::SeqCst);
    let end = Instant::now() + Duration::from_secs(60);
    while load.in_flight.load(Ordering::SeqCst) > 0 && Instant::now() < end {
        std::thread::sleep(Duration::from_millis(50));
    }
    let mut problems = verify::compare_copies(cluster, load, Duration::from_secs(20)).0;
    if !problems.is_empty() {
        // One more look after a moment, to tell a delay from a difference that stays.
        std::thread::sleep(Duration::from_secs(5));
        problems = verify::compare_copies(cluster, load, Duration::from_secs(20)).0;
    }
    load.pause.store(false, Ordering::SeqCst);
    if problems.is_empty() {
        journal.note("probe: all copies equal");
    } else {
        journal.note(&format!("probe: {} problem(s)", problems.len()));
        failures.extend(
            problems
                .into_iter()
                .take(10)
                .map(|p| format!("probe at {}s: {p}", journal.elapsed_secs())),
        );
    }
}
