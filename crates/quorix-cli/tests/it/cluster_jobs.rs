//! Background jobs in a cluster: the jobs run on the cluster manager, the index they work on has
//! its only copy on another node. Each test waits for a state that the nodes show; the rounds of
//! the job runner are driven with a clock of their own.

use std::sync::Arc;

use quorix_http::job_runner::run_jobs_once;
use serde_json::{Value, json};

use super::cluster_support::{Cluster, wait_for};

pub(super) const MINUTE: u64 = 60_000;

pub(super) fn wall_ms() -> u64 {
    u64::try_from(
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("clock")
            .as_millis(),
    )
    .expect("fits")
}

/// Three nodes and an index with no replica whose only copy is not on the cluster manager.
pub(super) struct Setup {
    pub(super) cluster: Cluster,
    pub(super) manager: &'static str,
    pub(super) holder: &'static str,
    pub(super) index: String,
    /// `Authorization` header of the administrator when security is on.
    pub(super) auth: Option<String>,
}

pub(super) const ADMIN_PASSWORD: &str = "Adm1n-Secret-4711!";

/// The `Authorization` header of a user.
pub(super) fn basic(user: &str, password: &str) -> String {
    format!(
        "Basic {}",
        quorix_security::base64_encode(format!("{user}:{password}").as_bytes())
    )
}

async fn setup(label: &str) -> Setup {
    setup_with(label, false).await
}

/// Node a leads and holds no data, so the only copy of the index is on another node.
pub(super) async fn setup_with(label: &str, secure: bool) -> Setup {
    let cluster = Cluster::start_with(label, &["cluster_manager"], secure).await;
    let manager = leader_of(&cluster);
    assert_eq!(manager, "a");
    let auth = secure.then(|| basic("admin", ADMIN_PASSWORD));
    if secure {
        let engine = Arc::clone(cluster.node(manager).engine().expect("engine"));
        tokio::task::spawn_blocking(move || engine.bootstrap_initial_admin(ADMIN_PASSWORD))
            .await
            .expect("task")
            .expect("the administrator");
        for name in cluster.alive() {
            wait_for("the administrator on every node", || async {
                !cluster
                    .node(name)
                    .engine()
                    .expect("engine")
                    .has_no_internal_users()
            })
            .await;
        }
    }
    let index = "data0".to_owned();
    let setup = Setup {
        cluster,
        manager,
        holder: "b",
        index,
        auth,
    };
    let created = setup
        .ok(
            manager,
            "PUT",
            "/data0",
            json!({"settings": {"number_of_shards": 1, "number_of_replicas": 0}}),
        )
        .await;
    assert_eq!(created["acknowledged"], true, "{created}");
    let holder = setup.cluster.wait_in_sync("data0", 1).await;
    assert_ne!(holder, manager);
    Setup { holder, ..setup }
}

pub(super) fn leader_of(cluster: &Cluster) -> &'static str {
    let name = cluster.alive()[0];
    let core = cluster.node(name).cluster_core().expect("core");
    cluster.name_of(&core.leader_id().expect("a leader"))
}

impl Setup {
    /// One round of the job modules on the cluster manager, at the time `now_ms`.
    pub(super) async fn round(&self, now_ms: u64) {
        self.round_on(self.manager, now_ms).await;
    }

    pub(super) async fn round_on(&self, name: &str, now_ms: u64) {
        let engine = Arc::clone(self.cluster.node(name).engine().expect("engine"));
        tokio::task::spawn_blocking(move || run_jobs_once(&engine, now_ms))
            .await
            .expect("job round");
    }

    pub(super) async fn call(
        &self,
        via: &str,
        method: &str,
        path: &str,
        body: &Value,
    ) -> (u16, Value) {
        self.call_as(self.auth.as_deref(), via, method, path, body)
            .await
    }

    /// One request with the given `Authorization` header, if any, and extra headers.
    pub(super) async fn call_as(
        &self,
        auth: Option<&str>,
        via: &str,
        method: &str,
        path: &str,
        body: &Value,
    ) -> (u16, Value) {
        self.call_with(auth, &[], via, method, path, body).await
    }

    pub(super) async fn call_with(
        &self,
        auth: Option<&str>,
        extra: &[(&str, &str)],
        via: &str,
        method: &str,
        path: &str,
        body: &Value,
    ) -> (u16, Value) {
        let text = if body.is_null() {
            String::new()
        } else {
            body.to_string()
        };
        let mut headers: Vec<(&str, &str)> = extra.to_vec();
        if let Some(auth) = auth {
            headers.push(("Authorization", auth));
        }
        let reply = quorix_cli::http_request_with(
            super::cluster_support::addr(self.cluster.node(via)),
            method,
            path,
            &text,
            &headers,
        )
        .await
        .expect("http request");
        (reply.status, reply.json().unwrap_or(Value::Null))
    }

    pub(super) async fn ok(&self, via: &str, method: &str, path: &str, body: Value) -> Value {
        let (status, answer) = self.call(via, method, path, &body).await;
        assert!(
            (200..300).contains(&status),
            "{method} {path} -> {status}: {answer}"
        );
        answer
    }

    /// Writes documents into `index` through the node that is not the holder and refreshes it.
    pub(super) async fn fill(&self, index: &str, docs: &[Value]) {
        let via = self.manager;
        for (n, doc) in docs.iter().enumerate() {
            self.ok(via, "PUT", &format!("/{index}/_doc/{n}"), doc.clone())
                .await;
        }
        self.ok(via, "POST", &format!("/{index}/_refresh"), Value::Null)
            .await;
    }

    /// The answer of every running node to one request.
    pub(super) async fn everywhere(
        &self,
        method: &str,
        path: &str,
        body: &Value,
    ) -> Vec<(u16, Value)> {
        let mut out = Vec::new();
        for name in self.cluster.alive() {
            out.push(self.call(name, method, path, body).await);
        }
        out
    }

    /// Whether every running node answers `GET path` with `200` and the same body.
    pub(super) async fn same_everywhere(&self, path: &str) -> bool {
        let answers = self.everywhere("GET", path, &Value::Null).await;
        answers
            .iter()
            .all(|(status, body)| *status == 200 && *body == answers[0].1)
    }

    pub(super) async fn count_everywhere(&self, index: &str) -> Vec<u64> {
        let mut out = Vec::new();
        for (status, answer) in self
            .everywhere("GET", &format!("/{index}/_count"), &Value::Null)
            .await
        {
            out.push(if status == 200 {
                answer["count"].as_u64().unwrap_or(0)
            } else {
                0
            });
        }
        out
    }

    /// Runs rounds at growing times until `check` holds; the clock of the rounds is virtual. When
    /// the hang guard ends the wait, the answers to `diagnose` are printed.
    pub(super) async fn drive_until<F, Fut>(
        &self,
        what: &str,
        mut at: u64,
        step: u64,
        diagnose: &[&str],
        mut check: F,
    ) where
        F: FnMut() -> Fut,
        Fut: std::future::Future<Output = bool>,
    {
        let deadline = tokio::time::Instant::now() + super::cluster_support::WAIT;
        loop {
            self.round(at).await;
            at += step;
            if check().await {
                return;
            }
            if tokio::time::Instant::now() >= deadline {
                for path in diagnose {
                    for (status, answer) in self.everywhere("GET", path, &Value::Null).await {
                        eprintln!("{path} -> {status}: {answer}");
                    }
                }
                panic!("gave up waiting for: {what}");
            }
            tokio::time::sleep(std::time::Duration::from_millis(100)).await;
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_rollup_reads_and_writes_an_index_that_the_manager_does_not_hold() {
    let s = setup("job-rollup").await;
    s.fill(
        &s.index,
        &[
            json!({"ts": "2024-03-01T10:05:00Z", "host": "a", "v": 10}),
            json!({"ts": "2024-03-01T10:35:00Z", "host": "a", "v": 20}),
            json!({"ts": "2024-03-01T10:45:00Z", "host": "b", "v": 5}),
        ],
    )
    .await;
    // The source is also the target of another rollup job. Users can search it only as a rollup
    // index; the job has to read its documents as they are, on the other node too.
    s.ok(
        s.holder,
        "PUT",
        "/_plugins/_rollup/jobs/into_source",
        json!({"rollup": {
            "description": "d", "source_index": "elsewhere", "target_index": s.index,
            "schedule": {"interval": {"period": 1, "unit": "Minutes", "start_time": 1}},
            "enabled": false, "page_size": 100, "delay": 0, "continuous": false,
            "dimensions": [{"date_histogram": {"source_field": "at", "fixed_interval": "1h"}}],
            "metrics": []}}),
    )
    .await;
    s.ok(
        s.holder,
        "PUT",
        "/_plugins/_rollup/jobs/by_host",
        json!({"rollup": {
            "description": "d", "source_index": s.index, "target_index": "data_rollup",
            "schedule": {"interval": {"period": 1, "unit": "Minutes", "start_time": 1}},
            "enabled": true, "page_size": 100, "delay": "0s", "continuous": false,
            "dimensions": [
                {"date_histogram": {"source_field": "ts", "fixed_interval": "1h"}},
                {"terms": {"source_field": "host.keyword"}}],
            "metrics": [{"source_field": "v", "metrics": [{"sum": {}}]}]}}),
    )
    .await;
    s.drive_until(
        "the rollup target holds two buckets everywhere",
        wall_ms(),
        MINUTE,
        &["/_plugins/_rollup/jobs/by_host/_explain"],
        || async {
            s.count_everywhere("data_rollup").await == vec![2, 2, 2]
                && s.same_everywhere("/_plugins/_rollup/jobs/by_host/_explain")
                    .await
        },
    )
    .await;
    s.cluster.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_transform_reads_and_writes_an_index_that_the_manager_does_not_hold() {
    let s = setup("job-transform").await;
    s.fill(
        &s.index,
        &[
            json!({"host": "a", "v": 10}),
            json!({"host": "a", "v": 20}),
            json!({"host": "b", "v": 5}),
        ],
    )
    .await;
    s.ok(
        s.holder,
        "PUT",
        "/_plugins/_transform/per_host",
        json!({"transform": {
            "description": "d", "source_index": s.index, "target_index": "data_by_host",
            "schedule": {"interval": {"period": 1, "unit": "Minutes"}},
            "enabled": true, "continuous": false, "page_size": 100,
            "data_selection_query": {"match_all": {}},
            "groups": [{"terms": {"source_field": "host.keyword", "target_field": "host"}}],
            "aggregations": [{"sum": {"source_field": "v", "target_field": "total"}}]}}),
    )
    .await;
    s.drive_until(
        "the transform target holds two documents everywhere",
        wall_ms(),
        MINUTE,
        &["/_plugins/_transform/per_host/_explain"],
        || async {
            s.count_everywhere("data_by_host").await == vec![2, 2, 2]
                && s.same_everywhere("/_plugins/_transform/per_host/_explain")
                    .await
        },
    )
    .await;
    s.cluster.shutdown().await;
}

fn monitor(index: &str) -> Value {
    json!({
        "type": "monitor", "monitor_type": "query_level_monitor", "name": "m", "enabled": true,
        "schedule": {"period": {"interval": 1, "unit": "MINUTES"}},
        "inputs": [{"search": {"indices": [index], "query": {"size": 0, "query": {"match_all": {}}}}}],
        "triggers": [{"query_level_trigger": {
            "name": "has-docs", "severity": "1",
            "condition": {"script": {"source": "ctx.results[0].hits.total.value > 1", "lang": "painless"}},
            "actions": [],
        }}],
    })
}

/// Number of alerts in the state ACTIVE that each node shows.
async fn active_alerts(s: &Setup) -> Vec<usize> {
    s.everywhere("GET", "/_plugins/_alerting/monitors/alerts", &Value::Null)
        .await
        .into_iter()
        .map(|(_, answer)| {
            answer["alerts"].as_array().map_or(0, |list| {
                list.iter().filter(|a| a["state"] == "ACTIVE").count()
            })
        })
        .collect()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_monitor_searches_an_index_that_the_manager_does_not_hold() {
    let s = setup("job-monitor").await;
    s.fill(&s.index, &[json!({"n": 1}), json!({"n": 2})]).await;
    let created = s
        .ok(
            s.holder,
            "POST",
            "/_plugins/_alerting/monitors",
            monitor(&s.index),
        )
        .await;
    let enabled = created["monitor"]["enabled_time"]
        .as_u64()
        .expect("enabled_time");
    s.drive_until(
        "an alert on every node",
        enabled + MINUTE,
        MINUTE,
        &["/_plugins/_alerting/monitors/alerts"],
        || async {
            active_alerts(&s).await == vec![1, 1, 1]
                && s.same_everywhere("/_plugins/_alerting/monitors/alerts")
                    .await
        },
    )
    .await;
    s.cluster.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_detector_scores_an_index_that_the_manager_does_not_hold() {
    let s = setup("job-detector").await;
    let created = s
        .ok(
            s.holder,
            "POST",
            "/_plugins/_anomaly_detection/detectors",
            json!({
                "name": "bytes", "description": "", "time_field": "ts", "indices": [s.index],
                "feature_attributes": [{"feature_name": "total", "feature_enabled": true,
                    "aggregation_query": {"total_bytes": {"sum": {"field": "bytes"}}}}],
                "filter_query": {"match_all": {}},
                "detection_interval": {"period": {"interval": 1, "unit": "Minutes"}},
                "window_delay": {"period": {"interval": 0, "unit": "Minutes"}},
            }),
        )
        .await;
    let id = created["_id"].as_str().expect("id").to_owned();
    s.ok(
        s.holder,
        "POST",
        &format!("/_plugins/_anomaly_detection/detectors/{id}/_start"),
        json!({}),
    )
    .await;
    let started = wall_ms();
    s.fill(
        &s.index,
        &[
            json!({"ts": started, "bytes": 10}),
            json!({"ts": started, "bytes": 32}),
        ],
    )
    .await;
    let profile = format!("/_plugins/_anomaly_detection/detectors/{id}/_profile?_all=true");
    s.drive_until(
        "a result on every node",
        started + MINUTE,
        1000,
        &[profile.as_str()],
        || async {
            s.everywhere(
                "POST",
                "/.opendistro-anomaly-results/_refresh",
                &Value::Null,
            )
            .await;
            s.count_everywhere(".opendistro-anomaly-results").await == vec![1, 1, 1]
        },
    )
    .await;
    s.cluster.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_ism_policy_deletes_an_index_that_the_manager_does_not_hold() {
    let s = setup("job-ism").await;
    s.ok(
        s.holder,
        "PUT",
        "/_cluster/settings",
        json!({"persistent": {
            "plugins.index_state_management.job_interval": 1,
            "plugins.index_state_management.jitter": 0}}),
    )
    .await;
    s.ok(
        s.holder,
        "PUT",
        "/_plugins/_ism/policies/gone",
        json!({"policy": {"description": "d", "default_state": "hot", "states": [
            {"name": "hot", "actions": [{"delete": {}}], "transitions": []}]}}),
    )
    .await;
    let added = s
        .ok(
            s.holder,
            "POST",
            &format!("/_plugins/_ism/add/{}", s.index),
            json!({"policy_id": "gone"}),
        )
        .await;
    assert_eq!(added["updated_indices"], 1, "{added}");
    let path = format!("/{}", s.index);
    s.drive_until(
        "the index is gone everywhere",
        wall_ms(),
        MINUTE,
        &["/_plugins/_ism/explain"],
        || async {
            s.everywhere("HEAD", &path, &Value::Null)
                .await
                .iter()
                .all(|(status, _)| *status == 404)
        },
    )
    .await;
    s.cluster.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_snapshot_policy_snapshots_an_index_that_the_manager_does_not_hold() {
    let s = setup("job-sm").await;
    std::fs::create_dir_all(s.cluster.dir.0.join("repos")).expect("repo root");
    s.ok(
        s.holder,
        "PUT",
        "/_snapshot/r",
        json!({"type": "fs", "settings": {"location": "r1"}}),
    )
    .await;
    for name in s.cluster.alive() {
        wait_for("the repository on every node", || async {
            s.cluster
                .node(name)
                .engine()
                .is_some_and(|e| e.snapshot_engine().repositories().get("r").is_ok())
        })
        .await;
    }
    s.ok(
        s.holder,
        "POST",
        "/_plugins/_sm/policies/nightly",
        json!({"description": "d", "enabled": true,
            "creation": {"schedule": {"cron": {"expression": "* * * * *", "timezone": "UTC"}}},
            "snapshot_config": {"repository": "r", "indices": s.index}}),
    )
    .await;
    s.drive_until(
        "a snapshot is listed on every node",
        wall_ms(),
        MINUTE,
        &["/_plugins/_sm/policies/nightly/_explain"],
        || async {
            s.everywhere("GET", "/_snapshot/r/_all", &Value::Null)
                .await
                .iter()
                .all(|(status, answer)| {
                    *status == 200
                        && answer["snapshots"]
                            .as_array()
                            .is_some_and(|list| list.iter().any(|snap| snap["state"] == "SUCCESS"))
                })
        },
    )
    .await;
    s.cluster.shutdown().await;
}

/// Number of snapshots that the repository `r` lists on each node.
async fn snapshot_counts(s: &Setup) -> Vec<usize> {
    s.everywhere("GET", "/_snapshot/r/_all", &Value::Null)
        .await
        .into_iter()
        .map(|(status, answer)| {
            if status == 200 {
                answer["snapshots"].as_array().map_or(0, Vec::len)
            } else {
                usize::MAX
            }
        })
        .collect()
}

/// The time of the next run of the policy `nightly`, as every running node shows it.
async fn next_run(s: &Setup) -> Option<u64> {
    let mut seen = Vec::new();
    for (status, answer) in s
        .everywhere(
            "GET",
            "/_plugins/_sm/policies/nightly/_explain",
            &Value::Null,
        )
        .await
    {
        if status != 200 {
            return None;
        }
        seen.push(answer["policies"][0]["creation"]["trigger"]["time"].as_u64()?);
    }
    seen.iter().all(|time| *time == seen[0]).then(|| seen[0])
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_change_of_the_manager_loses_no_run_and_repeats_none() {
    let s = setup("job-manager-change").await;
    std::fs::create_dir_all(s.cluster.dir.0.join("repos")).expect("repo root");
    s.ok(
        s.holder,
        "PUT",
        "/_snapshot/r",
        json!({"type": "fs", "settings": {"location": "r1"}}),
    )
    .await;
    for name in s.cluster.alive() {
        wait_for("the repository on every node", || async {
            s.cluster
                .node(name)
                .engine()
                .is_some_and(|e| e.snapshot_engine().repositories().get("r").is_ok())
        })
        .await;
    }
    // Runs once a year: only the rounds of this test fire it.
    s.ok(
        s.holder,
        "POST",
        "/_plugins/_sm/policies/nightly",
        json!({"description": "d", "enabled": true,
            "creation": {"schedule": {"cron": {"expression": "0 0 1 1 *", "timezone": "UTC"}}},
            "snapshot_config": {"repository": "r", "indices": s.index}}),
    )
    .await;

    // The manager plans the first run; every node shows the same time.
    wait_for("the first run is planned on every node", || async {
        next_run(&s).await.is_some()
    })
    .await;
    let first = next_run(&s).await.expect("planned");
    s.round(first).await;
    wait_for(
        "one snapshot on every node and the next run planned",
        || async {
            snapshot_counts(&s).await == vec![1, 1, 1]
                && next_run(&s).await.is_some_and(|next| next > first)
        },
    )
    .await;
    let second = next_run(&s).await.expect("planned");

    // The manager leaves; the node that takes over knows what ran.
    let mut s = s;
    s.cluster.stop("a").await;
    wait_for("a new manager on both nodes", || async {
        ["b", "c"].iter().all(|name| {
            s.cluster
                .node(name)
                .cluster_core()
                .and_then(|core| core.leader_id())
                .is_some_and(|leader| leader != s.cluster.id("a"))
        })
    })
    .await;
    let leader = {
        let core = s.cluster.node("b").cluster_core().expect("core");
        s.cluster.name_of(&core.leader_id().expect("a leader"))
    };
    // The run that is done is not done again, whatever the new manager's clock says.
    s.round_on(leader, first).await;
    s.round_on(leader, second - 1).await;
    assert_eq!(snapshot_counts(&s).await, vec![1, 1]);
    // The next one is not lost.
    s.round_on(leader, second).await;
    wait_for("two snapshots on both nodes", || async {
        snapshot_counts(&s).await == vec![2, 2]
    })
    .await;
    s.cluster.shutdown().await;
}
