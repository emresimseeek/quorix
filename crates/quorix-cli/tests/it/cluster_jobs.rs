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
                        && answer["snapshots"].as_array().is_some_and(|list| {
                            list.iter().any(|snap| {
                                snap["state"] == "SUCCESS"
                                    && snap["metadata"]["sm_policy"] == "nightly"
                            })
                        })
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

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_manager_change_during_snapshot_creates_only_one_snapshot() {
    use std::time::Duration;
    struct BarrierSmHost {
        addr: std::net::SocketAddr,
        written: std::sync::mpsc::SyncSender<()>,
        release: std::sync::Mutex<std::sync::mpsc::Receiver<()>>,
    }
    impl quorix_plugins::SmHost for BarrierSmHost {
        fn create_snapshot(
            &self,
            repository: &str,
            name: &str,
            indices: &str,
            include_global_state: bool,
            metadata_json: Option<&str>,
        ) -> Result<(), String> {
            let mut body = json!({
                "indices": indices,
                "include_global_state": include_global_state,
            });
            if let Some(meta) =
                metadata_json.and_then(|raw| serde_json::from_str::<Value>(raw).ok())
            {
                body["metadata"] = meta;
            }
            let body = body.to_string();
            let addr = self.addr;
            let path = format!("/_snapshot/{repository}/{name}?wait_for_completion=true");
            let resp = std::thread::scope(|s| {
                s.spawn(|| {
                    tokio::runtime::Builder::new_current_thread()
                        .enable_all()
                        .build()
                        .map_err(|e| e.to_string())?
                        .block_on(quorix_cli::http_request_with(
                            addr,
                            "PUT",
                            &path,
                            &body,
                            &[],
                        ))
                        .map_err(|e| e.to_string())
                })
                .join()
                .map_err(|_| "snapshot request thread panicked".to_owned())?
            })?;
            if resp.status != 200 {
                return Err(format!("snapshot create failed with HTTP {}", resp.status));
            }
            let _ = self.written.send(());
            self.release
                .lock()
                .expect("lock")
                .recv_timeout(Duration::from_secs(30))
                .map_err(|_| "release barrier timed out".to_owned())?;
            Ok(())
        }
        fn list_snapshots(
            &self,
            _repository: &str,
        ) -> Result<Vec<quorix_plugins::SmSnapshotInfo>, String> {
            Ok(Vec::new())
        }
        fn delete_snapshots(&self, _repository: &str, _names: &[String]) -> Result<(), String> {
            Ok(())
        }
        fn zone_offset_ms(&self, _zone: &str, _epoch_ms: u64) -> Option<i64> {
            Some(0)
        }
    }

    let mut s = setup("job-sm-failover-claim").await;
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
            "creation": {"schedule": {"cron": {"expression": "0 0 1 1 *", "timezone": "UTC"}}},
            "snapshot_config": {"repository": "r", "indices": s.index}}),
    )
    .await;
    wait_for("the first run is planned on every node", || async {
        next_run(&s).await.is_some()
    })
    .await;
    let first = next_run(&s).await.expect("planned");

    // Start the snapshot on leader `a`, pause right after the repository wrote it, then kill `a`.
    let eng_a = Arc::clone(s.cluster.node("a").engine().expect("engine a"));
    let sm_a = quorix_http::ism_live_backend::ism_backend(&eng_a)
        .expect("ism backend")
        .sm_engine()
        .expect("sm engine");
    let addr_a = super::cluster_support::addr(s.cluster.node("a"));
    let (written_tx, written_rx) = std::sync::mpsc::sync_channel(1);
    let (release_tx, release_rx) = std::sync::mpsc::sync_channel(1);
    let host = BarrierSmHost {
        addr: addr_a,
        written: written_tx,
        release: std::sync::Mutex::new(release_rx),
    };
    let handle = tokio::task::spawn_blocking(move || {
        let gate = eng_a.plugin_registry().commit_gate("ism");
        let _ = sm_a.run_due_with_commit(first, &host, &gate);
    });
    tokio::task::spawn_blocking(move || {
        written_rx
            .recv_timeout(Duration::from_secs(30))
            .expect("snapshot was not written before timeout");
    })
    .await
    .expect("join");
    s.cluster.stop("a").await;
    let _ = release_tx.send(());
    tokio::time::timeout(Duration::from_secs(10), handle)
        .await
        .expect("old manager task did not stop before timeout")
        .expect("old manager task panicked");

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
    // Run the new manager 1s later so without pending_name it picks a new name and duplicates.
    s.round_on(leader, first + 1_000).await;
    assert_eq!(
        snapshot_counts(&s).await,
        vec![1, 1],
        "new manager must finish the claimed snapshot instead of creating a second one"
    );
    wait_for("trigger advanced past first run", || async {
        next_run(&s).await.is_some_and(|next| next > first)
    })
    .await;
    s.cluster.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_ism_policy_rolls_over_aliases_that_the_manager_does_not_hold() {
    let s = setup("job-ism-rollover").await;
    s.ok(
        s.manager,
        "PUT",
        "/_cluster/settings",
        json!({"persistent": {
            "plugins.index_state_management.job_interval": 1,
            "plugins.index_state_management.jitter": 0}}),
    )
    .await;
    s.ok(
        s.manager,
        "PUT",
        "/roll-000001",
        json!({
            "settings": {
                "number_of_shards": 1,
                "number_of_replicas": 0,
                "index.routing.allocation.include._name": s.holder,
                "plugins.index_state_management.rollover_alias": "roll"
            },
            "aliases": {"roll": {"is_write_index": true}}
        }),
    )
    .await;
    s.cluster.wait_in_sync("roll-000001", 1).await;
    s.fill("roll-000001", &[json!({"m": 1}), json!({"m": 2})])
        .await;

    s.ok(
        s.manager,
        "PUT",
        "/sroll-000001",
        json!({
            "settings": {
                "number_of_shards": 2,
                "number_of_replicas": 1,
                "plugins.index_state_management.rollover_alias": "sroll"
            },
            "aliases": {"sroll": {"is_write_index": true}}
        }),
    )
    .await;
    wait_for("sroll-000001 green", || async {
        let (st, health) = s
            .call(
                s.manager,
                "GET",
                "/_cluster/health/sroll-000001",
                &Value::Null,
            )
            .await;
        st == 200 && health["status"] == "green"
    })
    .await;
    s.fill("sroll-000001", &[json!({"m": 1}), json!({"m": 2})])
        .await;

    s.ok(
        s.manager,
        "PUT",
        "/_plugins/_ism/policies/roll_it",
        json!({"policy": {
            "description": "rollover",
            "default_state": "hot",
            "states": [{
                "name": "hot",
                "actions": [{"rollover": {"min_doc_count": 2}}],
                "transitions": []
            }]
        }}),
    )
    .await;
    for idx in ["roll-000001", "sroll-000001"] {
        let added = s
            .ok(
                s.holder,
                "POST",
                &format!("/_plugins/_ism/add/{idx}"),
                json!({"policy_id": "roll_it"}),
            )
            .await;
        assert_eq!(added["updated_indices"], 1, "{idx}: {added}");
    }
    s.drive_until(
        "both aliases rolled over everywhere",
        wall_ms(),
        MINUTE,
        &["/_plugins/_ism/explain", "/_alias/roll", "/_alias/sroll"],
        || async {
            let mut ok = true;
            for name in s.cluster.alive() {
                let (st1, _) = s.call(name, "HEAD", "/roll-000002", &Value::Null).await;
                let (st2, _) = s.call(name, "HEAD", "/sroll-000002", &Value::Null).await;
                ok &= st1 == 200 && st2 == 200;
            }
            ok
        },
    )
    .await;
    let roll_write = s.ok(s.manager, "GET", "/_alias/roll", Value::Null).await;
    assert_eq!(
        roll_write["roll-000002"]["aliases"]["roll"]["is_write_index"],
        true
    );
    let sroll_write = s.ok(s.manager, "GET", "/_alias/sroll", Value::Null).await;
    assert_eq!(
        sroll_write["sroll-000002"]["aliases"]["sroll"]["is_write_index"],
        true
    );
    s.cluster.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn every_node_gives_matching_answers_when_copies_live_elsewhere() {
    let s = setup("job-node-parity").await;
    let other = s
        .cluster
        .alive()
        .into_iter()
        .find(|n| *n != s.manager && *n != s.holder)
        .expect("non-holder data node");

    s.ok(
        s.manager,
        "PUT",
        "/single",
        json!({
            "settings": {
                "number_of_shards": 1,
                "number_of_replicas": 0,
                "index.routing.allocation.include._name": s.holder,
                "analysis": {
                    "analyzer": {
                        "custom_sw": {"type": "custom", "tokenizer": "standard", "filter": ["lowercase"]}
                    }
                }
            },
            "mappings": {
                "properties": {
                    "title": {"type": "text", "analyzer": "custom_sw"},
                    "suggest_f": {"type": "completion"},
                    "vec": {"type": "knn_vector", "dimension": 2}
                }
            }
        }),
    )
    .await;
    s.cluster.wait_in_sync("single", 1).await;
    s.fill(
        "single",
        &[
            json!({"title": "Hello Alpha", "suggest_f": {"input": ["alpha"]}, "vec": [1.0, 0.0]}),
            json!({"title": "Hello Beta", "suggest_f": {"input": ["beta"]}, "vec": [0.0, 1.0]}),
        ],
    )
    .await;

    s.ok(
        s.manager,
        "PUT",
        "/replicated",
        json!({
            "settings": {"number_of_shards": 1, "number_of_replicas": 1},
            "mappings": {"properties": {"title": {"type": "text"}}}
        }),
    )
    .await;
    s.cluster.wait_in_sync("replicated", 2).await;
    s.fill("replicated", &[json!({"title": "rep doc"})]).await;

    s.ok(
        s.manager,
        "PUT",
        "/_index_template/pds-tpl",
        json!({
            "index_patterns": ["pds*"],
            "data_stream": {},
            "template": {
                "settings": {
                    "number_of_shards": 1,
                    "number_of_replicas": 0,
                    "index.routing.allocation.include._name": s.holder
                }
            }
        }),
    )
    .await;
    s.ok(s.manager, "PUT", "/_data_stream/pds", Value::Null)
        .await;
    s.ok(
        s.manager,
        "POST",
        "/pds/_doc?refresh=true",
        json!({"@timestamp": "2026-01-01T00:00:00Z", "m": "one"}),
    )
    .await;
    // Empty data stream reports maximum_timestamp == 0.
    s.ok(s.manager, "PUT", "/_data_stream/pds_empty", Value::Null)
        .await;
    // Split 2s/1r data stream spreads primaries across holder and other, while manager holds none.
    s.ok(
        s.manager,
        "PUT",
        "/_index_template/pds-split-tpl",
        json!({
            "index_patterns": ["psplit*"],
            "data_stream": {},
            "template": {
                "settings": {"number_of_shards": 2, "number_of_replicas": 1}
            }
        }),
    )
    .await;
    s.ok(s.manager, "PUT", "/_data_stream/psplit", Value::Null)
        .await;
    for (id, ts) in [
        ("a", "2026-01-01T00:00:00Z"),
        ("b", "2026-01-05T12:00:00Z"),
        ("c", "2026-01-03T00:00:00Z"),
        ("d", "2026-01-02T00:00:00Z"),
    ] {
        s.ok(
            s.manager,
            "POST",
            &format!("/psplit/_doc?refresh=true&routing={id}"),
            json!({"@timestamp": ts, "m": id}),
        )
        .await;
    }
    // Roll pds over to gen 2 and write a newer timestamp into the new backing index.
    s.ok(s.manager, "POST", "/pds/_rollover", json!({})).await;
    s.ok(
        s.manager,
        "POST",
        "/pds/_doc?refresh=true",
        json!({"@timestamp": "2026-01-04T06:30:00Z", "m": "two"}),
    )
    .await;

    // Wait for every node to observe data0, single, replicated, and pds backing store.
    wait_for("all indices green", || async {
        let (st, h) = s
            .call(s.manager, "GET", "/_cluster/health", &Value::Null)
            .await;
        st == 200 && h["status"] == "green"
    })
    .await;

    // search_shards and analyze succeed on manager and excluded data node.
    for node in [s.manager, s.holder, other] {
        let (st, _) = s
            .call(node, "GET", "/single/_search_shards", &Value::Null)
            .await;
        assert_eq!(st, 200, "search_shards on {node}");
        let (st, _) = s
            .call(
                node,
                "POST",
                "/single/_analyze",
                &json!({"analyzer": "custom_sw", "text": "Hello WORLD"}),
            )
            .await;
        assert_eq!(st, 200, "analyze on {node}");
        let (st, _) = s
            .call(node, "GET", "/_plugins/_knn/warmup/single", &Value::Null)
            .await;
        assert_eq!(st, 200, "knn warmup on {node}");
        let (st, _) = s
            .call(
                node,
                "POST",
                "/_plugins/_knn/clear_cache/single",
                &Value::Null,
            )
            .await;
        assert_eq!(st, 200, "knn clear_cache on {node}");
        let (st, knn_stats) = s
            .call(node, "GET", "/_plugins/_knn/stats", &Value::Null)
            .await;
        assert_eq!(st, 200, "knn stats on {node}");
        assert_eq!(
            knn_stats["nodes"].as_object().map(serde_json::Map::len),
            Some(3),
            "knn stats nodes on {node}: {knn_stats}"
        );
    }

    // cat.count includes single (2) + replicated (1) + pds (2) + psplit (4) = 9 on every node.
    let counts = s
        .everywhere("GET", "/_cat/count?format=json", &Value::Null)
        .await;
    for (st, body) in &counts {
        assert_eq!(*st, 200, "{body}");
        assert_eq!(body[0]["count"], "9", "{body}");
    }

    // cat.segments returns both primary and replica rows on every node.
    for node in [s.manager, s.holder, other] {
        let (st, segs) = s
            .call(
                node,
                "GET",
                "/_cat/segments/replicated?format=json",
                &Value::Null,
            )
            .await;
        assert_eq!(st, 200, "{segs}");
        let mut roles: Vec<&str> = segs
            .as_array()
            .expect("array")
            .iter()
            .filter_map(|r| r["prirep"].as_str())
            .collect();
        roles.sort_unstable();
        assert_eq!(roles, vec!["p", "r"], "cat.segments on {node}: {segs}");
    }

    // Store sizes match and are non-zero across all nodes for cat.indices and data stream stats.
    let mut cat_sizes = Vec::new();
    let mut ds_sizes = Vec::new();
    let mut completion_sizes = Vec::new();
    let mut seg_counts = Vec::new();
    for node in [s.manager, s.holder, other] {
        let (st, ci) = s
            .call(
                node,
                "GET",
                "/_cat/indices/single?format=json&bytes=b",
                &Value::Null,
            )
            .await;
        assert_eq!(st, 200, "{ci}");
        let sz = ci[0]["store.size"]
            .as_str()
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(0);
        assert!(sz > 0, "cat.indices store.size on {node}: {ci}");
        cat_sizes.push(sz);

        let (st, ds) = s
            .call(node, "GET", "/_data_stream/pds/_stats", &Value::Null)
            .await;
        assert_eq!(st, 200, "{ds}");
        let dsz = ds["data_streams"][0]["store_size_bytes"]
            .as_u64()
            .unwrap_or(0);
        assert!(dsz > 0, "data stream stats on {node}: {ds}");
        assert_eq!(
            ds["data_streams"][0]["maximum_timestamp"].as_i64(),
            Some(1_767_508_200_000),
            "pds maximum_timestamp on {node}: {ds}"
        );
        ds_sizes.push(dsz);

        let (st, empty_ds) = s
            .call(node, "GET", "/_data_stream/pds_empty/_stats", &Value::Null)
            .await;
        assert_eq!(st, 200, "{empty_ds}");
        assert_eq!(
            empty_ds["data_streams"][0]["maximum_timestamp"].as_i64(),
            Some(0),
            "pds_empty maximum_timestamp on {node}: {empty_ds}"
        );

        let (st, split_ds) = s
            .call(node, "GET", "/_data_stream/psplit/_stats", &Value::Null)
            .await;
        assert_eq!(st, 200, "{split_ds}");
        assert_eq!(
            split_ds["data_streams"][0]["maximum_timestamp"].as_i64(),
            Some(1_767_614_400_000),
            "psplit maximum_timestamp on {node}: {split_ds}"
        );

        let (st, cs) = s.call(node, "GET", "/_cluster/stats", &Value::Null).await;
        assert_eq!(st, 200, "{cs}");
        completion_sizes.push(
            cs["indices"]["completion"]["size_in_bytes"]
                .as_u64()
                .unwrap_or(0),
        );
        seg_counts.push(cs["indices"]["segments"]["count"].as_u64().unwrap_or(0));
    }
    assert!(cat_sizes.windows(2).all(|w| w[0] == w[1]), "{cat_sizes:?}");
    assert!(ds_sizes.windows(2).all(|w| w[0] == w[1]), "{ds_sizes:?}");
    assert!(completion_sizes[0] > 0, "{completion_sizes:?}");
    assert!(
        completion_sizes.windows(2).all(|w| w[0] == w[1]),
        "{completion_sizes:?}"
    );
    assert!(seg_counts[0] > 0, "{seg_counts:?}");
    assert!(
        seg_counts.windows(2).all(|w| w[0] == w[1]),
        "{seg_counts:?}"
    );

    // sql.explain / ppl.explain report remote scan on both non-holder nodes (`manager` and `other`).
    for node in [s.manager, other] {
        let (st, sql_exp) = s
            .call(
                node,
                "POST",
                "/_plugins/_sql/_explain",
                &json!({"query": "SELECT count(*) FROM single"}),
            )
            .await;
        assert_eq!(st, 200, "{sql_exp}");
        assert_eq!(
            sql_exp["root"]["children"][0]["children"][0]["description"]["remote"], true,
            "sql.explain on {node}: {sql_exp}"
        );
    }

    // update_by_query and reindex succeed from excluded data node `other`.
    let (st, ubq) = s
        .call(
            other,
            "POST",
            "/single/_update_by_query?refresh=true",
            &json!({"script": {"source": "ctx._source.n = 1"}}),
        )
        .await;
    assert_eq!(st, 200, "ubq on {other}: {ubq}");
    assert_eq!(ubq["updated"], 2, "{ubq}");
    let (st, rx) = s
        .call(
            other,
            "POST",
            "/_reindex?refresh=true",
            &json!({"source": {"index": "single"}, "dest": {"index": "single_copy"}}),
        )
        .await;
    assert_eq!(st, 200, "reindex on {other}: {rx}");
    assert_eq!(rx["created"], 2, "{rx}");

    s.cluster.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn detector_result_search_works_from_manager() {
    let s = setup("job-ad-search").await;
    let created = s
        .ok(
            s.holder,
            "POST",
            "/_plugins/_anomaly_detection/detectors",
            json!({
                "name": "bytes-search", "description": "", "time_field": "ts", "indices": [s.index],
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

    let (st, body) = s
        .call(
            s.manager,
            "POST",
            "/_plugins/_anomaly_detection/detectors/results/_search",
            &json!({"query": {"match_phrase": {"detector_id": id}}}),
        )
        .await;
    assert_eq!(st, 200, "ad results search on manager: {body}");
    assert_eq!(body["hits"]["total"]["value"], 1, "{body}");

    s.cluster.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn monitor_uses_current_user_roles_and_attributes() {
    let s = setup_with("job-user-ctx", true).await;
    let admin = s.auth.as_deref();
    let alice_pw = "Al1ce-Pass-4711!";
    let alice = basic("alice", alice_pw);

    let put_ok = |via: &'static str, path: String, body: Value| {
        let s = &s;
        async move {
            let (st, val) = s.call_as(admin, via, "PUT", &path, &body).await;
            assert!((200..300).contains(&st), "PUT {path}: {st} {val}");
        }
    };
    // Create role without document filter so monitor creation is permitted; apply `${attr.dept}`
    // afterwards to verify attribute resolution during execution across nodes.
    put_ok(
        s.manager,
        "/_plugins/_security/api/roles/dept_reader".to_owned(),
        json!({
            "cluster_permissions": ["cluster:admin/opendistro/alerting/*"],
            "index_permissions": [{
                "index_patterns": ["data0"],
                "allowed_actions": ["indices:data/read/*"],
            }],
        }),
    )
    .await;
    put_ok(
        s.manager,
        "/_plugins/_security/api/rolesmapping/dept_reader".to_owned(),
        json!({"backend_roles": ["dept_grp"]}),
    )
    .await;
    put_ok(
        s.manager,
        "/_plugins/_security/api/internalusers/alice".to_owned(),
        json!({
            "password": alice_pw,
            "backend_roles": ["dept_grp"],
            "attributes": {"dept": "eng"},
        }),
    )
    .await;
    wait_for("alice replicated to holder", || async {
        let (st, _) = s
            .call_as(Some(&alice), s.holder, "GET", "/data0/_count", &Value::Null)
            .await;
        st == 200
    })
    .await;

    s.fill(
        &s.index,
        &[
            json!({"dept": "eng", "n": 1}),
            json!({"dept": "hr", "n": 2}),
        ],
    )
    .await;

    let (st, created) = s
        .call_as(
            Some(&alice),
            s.holder,
            "POST",
            "/_plugins/_alerting/monitors",
            &json!({
                "type": "monitor", "monitor_type": "query_level_monitor", "name": "dept-m", "enabled": true,
                "schedule": {"period": {"interval": 1, "unit": "MINUTES"}},
                "inputs": [{"search": {"indices": [s.index], "query": {"size": 0, "query": {"match_all": {}}}}}],
                "triggers": [{"query_level_trigger": {
                    "name": "sees-one", "severity": "1",
                    "condition": {"script": {"source": "ctx.results[0].hits.total.value == 1", "lang": "painless"}},
                    "actions": [],
                }}],
            }),
        )
        .await;
    assert!((200..300).contains(&st), "create monitor: {st} {created}");
    let monitor_id = created["_id"].as_str().expect("id").to_owned();
    let enabled = created["monitor"]["enabled_time"]
        .as_u64()
        .expect("enabled_time");

    // Apply attribute-based document filter to the role and wait for replication.
    put_ok(
        s.manager,
        "/_plugins/_security/api/roles/dept_reader".to_owned(),
        json!({
            "cluster_permissions": ["cluster:admin/opendistro/alerting/*"],
            "index_permissions": [{
                "index_patterns": ["data0"],
                "allowed_actions": ["indices:data/read/*"],
                "dls": "{\"term\":{\"dept\":\"${attr.dept}\"}}",
            }],
        }),
    )
    .await;
    wait_for("attribute filter replicated to holder", || async {
        let (st, val) = s
            .call_as(Some(&alice), s.holder, "GET", "/data0/_count", &Value::Null)
            .await;
        st == 200 && val["count"] == 1
    })
    .await;

    // Backend role grants access and attribute filter limits results to dept=eng (1 doc of 2).
    let mut at = enabled + MINUTE;
    s.round(at).await;
    wait_for("initial alert visible on manager", || async {
        let (_, alerts) = s
            .call_as(
                admin,
                s.manager,
                "GET",
                "/_plugins/_alerting/monitors/alerts",
                &Value::Null,
            )
            .await;
        alerts["alerts"]
            .as_array()
            .is_some_and(|list| list.iter().filter(|a| a["state"] == "ACTIVE").count() == 1)
    })
    .await;

    let count_alerts = || async {
        let (_, alerts) = s
            .call_as(
                admin,
                s.manager,
                "GET",
                "/_plugins/_alerting/monitors/alerts",
                &Value::Null,
            )
            .await;
        alerts["alerts"].as_array().map_or(0, |list| {
            list.iter().filter(|a| a["state"] == "ACTIVE").count()
        })
    };
    assert_eq!(count_alerts().await, 1);

    let (st, _) = s
        .call_as(
            admin,
            s.manager,
            "PUT",
            "/_plugins/_security/api/internalusers/alice",
            &json!({"password": alice_pw, "backend_roles": [], "attributes": {"dept": "eng"}}),
        )
        .await;
    assert_eq!(st, 200);
    wait_for("alice update on holder", || async {
        let (st, _) = s
            .call_as(Some(&alice), s.holder, "GET", "/data0/_count", &Value::Null)
            .await;
        st == 403
    })
    .await;

    at += MINUTE;
    s.round(at).await;
    let (_, explain) = s
        .call_as(
            admin,
            s.manager,
            "GET",
            "/_plugins/_alerting/monitors/alerts",
            &Value::Null,
        )
        .await;
    assert_eq!(count_alerts().await, 0, "{explain}");
    let alert_state = explain["alerts"][0]["state"].as_str().unwrap_or_default();
    let alert_err = explain["alerts"][0]["error_message"]
        .as_str()
        .unwrap_or_default();
    assert_eq!(alert_state, "ERROR", "{explain}");
    assert!(alert_err.contains("no permissions"), "{explain}");
    let (st, exec) = s
        .call_as(
            admin,
            s.manager,
            "POST",
            &format!("/_plugins/_alerting/monitors/{monitor_id}/_execute"),
            &json!({}),
        )
        .await;
    assert_eq!(st, 200, "{exec}");
    let err_text = exec["input_results"]["error"].to_string();
    assert!(
        err_text.contains("no permissions") || err_text.contains("security_exception"),
        "expected refusal after role update: {exec}"
    );

    // Deleting the user also refuses execution.
    let (st, _) = s
        .call_as(
            admin,
            s.manager,
            "DELETE",
            "/_plugins/_security/api/internalusers/alice",
            &Value::Null,
        )
        .await;
    assert_eq!(st, 200);
    wait_for("alice deleted on holder", || async {
        let (st, _) = s
            .call_as(Some(&alice), s.holder, "GET", "/data0/_count", &Value::Null)
            .await;
        st == 401
    })
    .await;
    let (st, exec_del) = s
        .call_as(
            admin,
            s.manager,
            "POST",
            &format!("/_plugins/_alerting/monitors/{monitor_id}/_execute"),
            &json!({}),
        )
        .await;
    assert_eq!(st, 200, "{exec_del}");
    let err_del = exec_del["input_results"]["error"].to_string();
    assert!(
        err_del.contains("no permissions") || err_del.contains("security_exception"),
        "expected refusal after user delete: {exec_del}"
    );

    s.cluster.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn stale_non_leader_plugin_write_cannot_overwrite_manager_transform_or_policy() {
    let s = setup("job-plugin-race").await;
    s.fill(
        &s.index,
        &[
            json!({"host": "a", "v": 10}),
            json!({"host": "a", "v": 20}),
            json!({"host": "b", "v": 5}),
        ],
    )
    .await;

    let transform_body = |target: &str| {
        json!({"transform": {
            "description": "d", "source_index": s.index, "target_index": target,
            "schedule": {"interval": {"period": 1, "unit": "Minutes"}},
            "enabled": true, "continuous": false, "page_size": 100,
            "data_selection_query": {"match_all": {}},
            "groups": [{"terms": {"source_field": "host.keyword", "target_field": "host"}}],
            "aggregations": [{"sum": {"source_field": "v", "target_field": "total"}}]}}
        )
    };

    // Create t1 through the follower (forwarded to the manager) and snapshot the pre-t2 state.
    s.ok(
        s.holder,
        "PUT",
        "/_plugins/_transform/t1",
        transform_body("data_by_host"),
    )
    .await;
    wait_for("t1 on holder", || async {
        s.same_everywhere("/_plugins/_transform/t1").await
    })
    .await;
    let stale_only_t1 = s
        .cluster
        .node(s.holder)
        .cluster_core()
        .expect("holder core")
        .state()
        .custom_value("plugin_state", "rollup")
        .expect("rollup state with t1")
        .to_owned();

    // Create t2 on the manager; concurrently stop t1 directly on the follower using the stale
    // pre-t2 snapshot (modeling a deposed leader whose in-flight job write hits the new leader).
    s.ok(
        s.manager,
        "PUT",
        "/_plugins/_transform/t2",
        transform_body("data_by_host_2"),
    )
    .await;
    wait_for("t2 on every node", || async {
        s.everywhere("GET", "/_plugins/_transform/t2", &Value::Null)
            .await
            .iter()
            .all(|(st, _)| *st == 200)
    })
    .await;

    let holder_engine = Arc::clone(s.cluster.node(s.holder).engine().expect("holder engine"));
    holder_engine
        .plugin_registry()
        .restore_plugin_state("rollup", &stale_only_t1)
        .expect("seed stale pre-t2 rollup state");
    let stop_req = quorix_plugins::PluginRequest {
        method: "POST".to_owned(),
        path: "/_plugins/_transform/t1/_stop".to_owned(),
        query: std::collections::BTreeMap::new(),
        headers: std::collections::BTreeMap::new(),
        body: Vec::new(),
        path_params: std::collections::BTreeMap::new(),
    };
    let stale_result = holder_engine
        .plugin_registry()
        .dispatch(stop_req, &quorix_common::SecurityContext::unrestricted())
        .await
        .expect("transform route matched");
    assert!(
        stale_result.is_err(),
        "non-leader must refuse stale plugin write instead of forwarding it: {stale_result:?}"
    );

    // Concurrent HTTP creation of t3 via follower while manager runs t1 must preserve both.
    let t3_body = transform_body("data_by_host_3");
    let (create_t3, ()) = tokio::join!(
        s.call(s.holder, "PUT", "/_plugins/_transform/t3", &t3_body),
        s.round(wall_ms())
    );
    assert!(
        (200..300).contains(&create_t3.0),
        "create t3 failed: {:?}",
        create_t3
    );

    s.drive_until(
        "t1 finished and t2/t3 preserved on every node",
        wall_ms() + MINUTE,
        MINUTE,
        &[
            "/_plugins/_transform/t1/_explain",
            "/_plugins/_transform/t2",
            "/_plugins/_transform/t3",
        ],
        || async {
            s.count_everywhere("data_by_host").await == vec![2, 2, 2]
                && s.same_everywhere("/_plugins/_transform/t1/_explain").await
                && s.same_everywhere("/_plugins/_transform/t2").await
                && s.same_everywhere("/_plugins/_transform/t3").await
        },
    )
    .await;

    s.cluster.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn peer_custom_state_deltas_are_refused_with_409() {
    use quorix_common::{ClusterStateDelta, MetadataStore};
    use quorix_raft::DeltaForwarder;

    let s = setup("peer-custom-409").await;
    let transform_body = json!({"transform": {
        "description": "d", "source_index": s.index, "target_index": "dst2",
        "schedule": {"interval": {"period": 1, "unit": "Minutes"}},
        "enabled": false, "continuous": false, "page_size": 100,
        "data_selection_query": {"match_all": {}},
        "groups": [{"terms": {"source_field": "host.keyword", "target_field": "host"}}],
        "aggregations": [{"sum": {"source_field": "v", "target_field": "total"}}]}}
    );
    s.ok(s.manager, "PUT", "/_plugins/_transform/t2", transform_body)
        .await;
    wait_for("t2 everywhere", || async {
        s.everywhere("GET", "/_plugins/_transform/t2", &Value::Null)
            .await
            .iter()
            .all(|(st, _)| *st == 200)
    })
    .await;

    let holder_core = s
        .cluster
        .node(s.holder)
        .cluster_core()
        .expect("holder core");
    let leader_core = s
        .cluster
        .node(s.manager)
        .cluster_core()
        .expect("manager core");
    let leader_raft_id = leader_core.raft_id;
    let leader_ctrl = leader_core.describe().control_addr;
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);

    for (kind, id) in [
        ("plugin_state", "rollup"),
        ("ml_state", "all"),
        ("security", "roles"),
        ("sql_settings", "settings"),
        ("query_datasource", "ds1"),
        ("snapshot_repository", "repo1"),
    ] {
        let put = holder_core
            .forwarder
            .forward(
                leader_raft_id,
                Some(&leader_ctrl),
                ClusterStateDelta::PutCustom {
                    kind: kind.to_owned(),
                    id: id.to_owned(),
                    value: "{}".to_owned(),
                },
                deadline,
            )
            .await;
        assert!(
            matches!(put, Err(quorix_common::QuorixError::VersionConflict { .. })),
            "put {kind}/{id} must return 409 VersionConflict, got {put:?}"
        );
        assert_eq!(
            put.unwrap_err().status_code(),
            409,
            "put {kind}/{id} must never map to 500"
        );
        let del = holder_core
            .forwarder
            .forward(
                leader_raft_id,
                Some(&leader_ctrl),
                ClusterStateDelta::DeleteCustom {
                    kind: kind.to_owned(),
                    id: id.to_owned(),
                },
                deadline,
            )
            .await;
        assert!(
            matches!(del, Err(quorix_common::QuorixError::VersionConflict { .. })),
            "delete {kind}/{id} must return 409 VersionConflict, got {del:?}"
        );
        assert_eq!(
            del.unwrap_err().status_code(),
            409,
            "delete {kind}/{id} must never map to 500"
        );
    }

    // Verify leader_fence commits cleanly without modifying the committed plugin document.
    let before_custom = leader_core
        .raft
        .current_state()
        .custom_value("plugin_state", "rollup")
        .map(str::to_owned);
    leader_core
        .raft
        .leader_fence()
        .await
        .expect("leader_fence succeeds");
    let after_custom = leader_core
        .raft
        .current_state()
        .custom_value("plugin_state", "rollup")
        .map(str::to_owned);
    assert_eq!(after_custom, before_custom);

    for (status, _) in s
        .everywhere("GET", "/_plugins/_transform/t2", &Value::Null)
        .await
    {
        assert_eq!(status, 200, "t2 must remain present on every node");
    }

    s.cluster.shutdown().await;
}
