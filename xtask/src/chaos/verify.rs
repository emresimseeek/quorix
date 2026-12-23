//! The checks at the end of a run, with every node up and green.

use std::collections::BTreeSet;
use std::time::Duration;

use super::http;
use super::ledger::State;
use super::load::{INDEX, Load, Seen, read_doc};
use super::nodes::Cluster;

const READ_LIMIT: Duration = Duration::from_secs(30);

fn listing(cluster: &Cluster, i: usize) -> Result<BTreeSet<String>, String> {
    let reply = http::request(
        cluster.addr(i),
        "GET",
        &format!("/{INDEX}/_search?size=10000&_source=false&track_total_hits=true"),
        "",
        READ_LIMIT,
    )
    .map_err(|f| format!("{f:?}"))?;
    let json = reply
        .json()
        .ok_or_else(|| format!("status {}: {}", reply.status, reply.body))?;
    let hits = json["hits"]["hits"]
        .as_array()
        .ok_or_else(|| format!("status {}: {}", reply.status, reply.body))?;
    Ok(hits
        .iter()
        .filter_map(|h| h["_id"].as_str().map(str::to_owned))
        .collect())
}

/// Reads every written id on every node; the copies must be equal and each must be a state
/// that the acknowledged writes allow. Returns the failures and the ids that exist.
pub fn compare_copies(
    cluster: &Cluster,
    load: &Load,
    limit: Duration,
) -> (Vec<String>, BTreeSet<String>) {
    let mut failures = Vec::new();
    let n = cluster.len();
    let ids = load.ledger().ids();
    let mut present = BTreeSet::new();
    for id in &ids {
        let seen: Vec<Result<Seen, String>> = (0..n)
            .map(|i| read_doc(cluster.addr(i), id, limit))
            .collect();
        let mut good = Vec::new();
        for (i, s) in seen.iter().enumerate() {
            match s {
                Ok(s) => good.push((i, s)),
                Err(e) => failures.push(format!("[{id}] read on {} failed: {e}", cluster.name(i))),
            }
        }
        let Some((_, first)) = good.first() else {
            continue;
        };
        for (i, s) in &good {
            if s != first {
                failures.push(format!(
                    "[{id}] differs: {} holds {:?}, {} holds {:?}",
                    cluster.name(good[0].0),
                    first,
                    cluster.name(*i),
                    s
                ));
            }
        }
        let ledger = load.ledger();
        if !ledger.allows(id, first.state) {
            failures.push(format!(
                "[{id}] ends as {:?} (seq_no {}, term {}), which no acknowledged or later write explains: {}",
                first.state,
                first.seq_no,
                first.term,
                ledger.describe(id)
            ));
        }
        if first.state != State::Absent {
            present.insert(id.clone());
        }
    }
    (failures, present)
}

pub fn check(cluster: &Cluster, load: &Load) -> Vec<String> {
    let mut failures = Vec::new();
    let n = cluster.len();
    for i in 0..n {
        let r = http::request(
            cluster.addr(i),
            "POST",
            &format!("/{INDEX}/_refresh"),
            "",
            READ_LIMIT,
        );
        if !r.as_ref().is_ok_and(|r| r.status == 200) {
            let why = match &r {
                Ok(r) => format!(
                    "status {}: {}",
                    r.status,
                    r.body.chars().take(300).collect::<String>()
                ),
                Err(e) => format!("{e:?}"),
            };
            failures.push(format!("refresh on {} failed: {why}", cluster.name(i)));
        }
    }
    let ids = load.ledger().ids();
    let (mismatches, present) = compare_copies(cluster, load, READ_LIMIT);
    failures.extend(mismatches);
    let known: BTreeSet<String> = ids.into_iter().collect();
    for i in 0..n {
        match listing(cluster, i) {
            Ok(found) => {
                for id in found.difference(&known) {
                    failures.push(format!(
                        "[{id}] exists on {} and was never written",
                        cluster.name(i)
                    ));
                }
                if found != present {
                    let extra: Vec<_> = found.difference(&present).take(5).collect();
                    let missing: Vec<_> = present.difference(&found).take(5).collect();
                    failures.push(format!(
                        "search on {} lists {} documents, reads find {}; only in search {extra:?}, only in reads {missing:?}",
                        cluster.name(i),
                        found.len(),
                        present.len()
                    ));
                }
            }
            Err(e) => failures.push(format!("search on {} failed: {e}", cluster.name(i))),
        }
    }
    for i in 0..n {
        if let Ok(log) = std::fs::read_to_string(cluster.log_path(i)) {
            let panics = log.lines().filter(|l| l.contains("panicked at")).count();
            if panics > 0 {
                failures.push(format!("{} logged {panics} panic(s)", cluster.name(i)));
            }
        }
    }
    failures.extend(cluster.deaths.iter().cloned());
    failures.extend(
        load.hung
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .iter()
            .map(|h| format!("hung request: {h}")),
    );
    failures.extend(load.ledger().violations.iter().cloned());
    failures
}
