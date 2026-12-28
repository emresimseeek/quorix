//! Runner of the ISM and snapshot management jobs with a controlled clock: nothing sleeps,
//! every round is run at a time the test chooses.

#![cfg(feature = "plugin-ism")]
#![deny(unsafe_code)]

use std::sync::Arc;
use std::sync::Mutex;
use std::time::Duration;

use quorix_common::{NodeId, QuorixClock, SimClock};
use quorix_plugins::scheduler::{InMemoryJobLockStore, JobLockStore};
use quorix_plugins::{
    InMemoryIsmCluster, IsmClusterBackend, IsmEngine, IsmRunSettings, JsonValue, SmEngine, SmHost,
    SmPolicy, SmSnapshotInfo, SnapshotState, cron_next_after_ms, parse_json, parse_policy_json,
};

const START: u64 = 1_700_000_000_000;
const MINUTE: u64 = 60_000;

fn settings() -> IsmRunSettings {
    IsmRunSettings {
        enabled: true,
        job_interval_ms: MINUTE,
        jitter: 0.0,
    }
}

fn ism_engine(policy_json: &str) -> (Arc<IsmEngine>, InMemoryIsmCluster) {
    let clock: Arc<dyn QuorixClock> = Arc::new(SimClock::new(START));
    let cluster = InMemoryIsmCluster::new(Arc::clone(&clock));
    assert!(cluster.create_index("idx"));
    let engine = Arc::new(IsmEngine::new(
        Arc::new(cluster.clone()) as Arc<dyn IsmClusterBackend>,
        Arc::new(InMemoryJobLockStore::new(Arc::clone(&clock))) as Arc<dyn JobLockStore>,
        NodeId::new("node-a").expect("node id"),
        clock,
    ));
    let policy = parse_policy_json(policy_json.as_bytes(), Some("p"), START).expect("policy");
    engine
        .put_policy("p", policy, None, None)
        .expect("put policy");
    let attached = engine.attach_policy(&["idx".to_owned()], "p");
    assert!(!attached.failures);
    engine.enable_native_runner();
    (engine, cluster)
}

fn round(engine: &IsmEngine, minutes: u64) -> usize {
    engine
        .run_due_at(
            START + minutes * MINUTE,
            &settings(),
            100,
            Duration::from_secs(5),
            &|| {},
        )
        .ran
}

fn entry(engine: &IsmEngine) -> JsonValue {
    let explained = engine.explain_json(Some("idx"));
    explained.get("idx").cloned().expect("managed index")
}

#[test]
fn a_job_initialises_first_and_then_runs_one_step_per_run() {
    let (engine, cluster) = ism_engine(
        r#"{"policy":{"description":"d","default_state":"hot","states":[
          {"name":"hot","actions":[{"read_only":{}}],
           "transitions":[{"state_name":"done"}]},
          {"name":"done","actions":[],"transitions":[]}]}}"#,
    );
    // The first round only plans the job.
    assert_eq!(round(&engine, 0), 0);
    assert_eq!(round(&engine, 1), 1);
    assert_eq!(
        entry(&engine)
            .get("info")
            .and_then(|i| i.get_str("message")),
        Some("Successfully initialized policy: p")
    );
    assert!(!cluster.index_state("idx").expect("index").read_only);

    // A run before the next interval does nothing.
    assert_eq!(round(&engine, 1), 0);

    assert_eq!(round(&engine, 2), 1);
    assert!(cluster.index_state("idx").expect("index").read_only);
    let action = entry(&engine).get("action").cloned().expect("action");
    assert_eq!(action.get_str("name"), Some("read_only"));

    // Next run is the transition step, the one after enters the new state.
    assert_eq!(round(&engine, 3), 1);
    assert_eq!(round(&engine, 4), 1);
    let state = entry(&engine).get("state").cloned().expect("state");
    assert_eq!(state.get_str("name"), Some("done"));
}

#[test]
fn a_failing_action_retries_with_its_backoff_and_then_fails_the_job() {
    // Without a rollover alias on the index the rollover action cannot succeed.
    let (engine, _cluster) = ism_engine(
        r#"{"policy":{"description":"d","default_state":"hot","states":[
          {"name":"hot","actions":[{"retry":{"count":2,"backoff":"constant","delay":"2m"},
                                    "rollover":{"min_doc_count":1}}],
           "transitions":[]}]}}"#,
    );
    round(&engine, 0);
    round(&engine, 1);
    let consumed = |engine: &IsmEngine| {
        entry(engine)
            .get("action")
            .and_then(|a| a.get_u64("consumed_retries"))
            .expect("action")
    };
    assert_eq!(round(&engine, 2), 1);
    assert_eq!(consumed(&engine), 1);
    // The delay of two minutes has not passed: the run does nothing.
    round(&engine, 3);
    assert_eq!(consumed(&engine), 1);
    round(&engine, 4);
    assert_eq!(consumed(&engine), 2);
    round(&engine, 5);
    assert_eq!(consumed(&engine), 2);
    round(&engine, 6);
    let failed = entry(&engine);
    assert_eq!(
        failed.get("action").and_then(|a| a.get_bool("failed")),
        Some(true)
    );
    assert_eq!(failed.get_bool("enabled"), Some(false));
    // A failed job is not run again.
    assert_eq!(round(&engine, 7), 0);
}

#[test]
fn a_restart_in_the_middle_of_a_snapshot_step_does_not_run_it_twice() {
    let (engine, cluster) = ism_engine(
        r#"{"policy":{"description":"d","default_state":"hot","states":[
          {"name":"hot","actions":[{"snapshot":{"repository":"repo","snapshot":"s"}}],
           "transitions":[]}]}}"#,
    );
    round(&engine, 0);
    round(&engine, 1);
    // What is on disk when the step starts.
    let disk = Mutex::new(String::new());
    engine.run_due_at(
        START + 2 * MINUTE,
        &settings(),
        100,
        Duration::from_secs(5),
        &|| *disk.lock().expect("disk") = engine.export_state(),
    );
    assert_eq!(
        cluster.index_state("idx").expect("index").snapshots.len(),
        1
    );

    // The node went down before the result was stored: the new process reads the old state.
    let clock: Arc<dyn QuorixClock> = Arc::new(SimClock::new(START));
    let restarted = Arc::new(IsmEngine::new(
        Arc::new(cluster.clone()) as Arc<dyn IsmClusterBackend>,
        Arc::new(InMemoryJobLockStore::new(Arc::clone(&clock))) as Arc<dyn JobLockStore>,
        NodeId::new("node-a").expect("node id"),
        clock,
    ));
    restarted.enable_native_runner();
    restarted
        .import_state(&disk.lock().expect("disk"))
        .expect("import");
    assert_eq!(round(&restarted, 3), 1);
    assert_eq!(
        cluster.index_state("idx").expect("index").snapshots.len(),
        1
    );
    let failed = entry(&restarted);
    assert_eq!(
        failed.get("info").and_then(|i| i.get_str("message")),
        Some("Previous action was not able to update IndexMetaData.")
    );
    assert_eq!(failed.get_bool("enabled"), Some(false));
}

#[test]
fn cron_times_follow_the_time_zone() {
    // Every full hour.
    assert_eq!(
        cron_next_after_ms("0 * * * *", START, &|_| 0).expect("cron"),
        Some(1_700_002_800_000)
    );
    // Local midnight three hours ahead of UTC.
    assert_eq!(
        cron_next_after_ms("0 0 * * *", START, &|_| 3 * 3_600_000).expect("cron"),
        Some(1_700_082_000_000)
    );
    assert!(cron_next_after_ms("not a cron", START, &|_| 0).is_err());
}

struct StubHost {
    now: Mutex<u64>,
    snapshots: Mutex<Vec<(String, u64)>>,
}

impl SmHost for StubHost {
    fn create_snapshot(
        &self,
        _repo: &str,
        name: &str,
        _idx: &str,
        _g: bool,
        _meta: Option<&str>,
    ) -> Result<(), String> {
        let now = *self.now.lock().expect("lock");
        self.snapshots
            .lock()
            .expect("lock")
            .push((name.to_owned(), now));
        Ok(())
    }

    fn list_snapshots(&self, _repo: &str) -> Result<Vec<SmSnapshotInfo>, String> {
        Ok(self
            .snapshots
            .lock()
            .expect("lock")
            .iter()
            .map(|(name, start)| SmSnapshotInfo {
                name: name.clone(),
                start_ms: *start,
                state: SnapshotState::Success,
                sm_policy: None,
            })
            .collect())
    }

    fn delete_snapshots(&self, _repo: &str, names: &[String]) -> Result<(), String> {
        self.snapshots
            .lock()
            .expect("lock")
            .retain(|(name, _)| !names.contains(name));
        Ok(())
    }

    fn zone_offset_ms(&self, _zone: &str, _epoch_ms: u64) -> Option<i64> {
        Some(0)
    }
}

#[test]
fn snapshot_management_creates_on_its_cron_and_keeps_only_max_count() {
    let clock: Arc<dyn QuorixClock> = Arc::new(SimClock::new(START));
    let engine = SmEngine::new(
        Arc::clone(&clock),
        Arc::new(InMemoryJobLockStore::new(Arc::clone(&clock))) as Arc<dyn JobLockStore>,
        NodeId::new("node-a").expect("node id"),
    );
    let body = br#"{"creation":{"schedule":{"cron":{"expression":"0 * * * *","timezone":"UTC"}}},
        "deletion":{"condition":{"max_count":2,"min_count":1}},
        "snapshot_config":{"repository":"repo","indices":"m-*"}}"#;
    engine
        .create_policy(SmPolicy::from_json("daily", body, START).expect("policy"))
        .expect("create");
    let host = StubHost {
        now: Mutex::new(START),
        snapshots: Mutex::new(Vec::new()),
    };
    // Plans the first run; nothing is due yet.
    assert_eq!(engine.run_due(START, &host).fired, 0);
    let first_hour = 1_700_002_800_000;
    for hour in 0..3 {
        let now = first_hour + hour * 3_600_000;
        *host.now.lock().expect("lock") = now;
        assert!(engine.run_due(now, &host).fired > 0);
    }
    let kept = host.snapshots.lock().expect("lock").clone();
    assert_eq!(kept.len(), 2, "{kept:?}");
    assert!(kept.iter().all(|(name, _)| name.starts_with("daily-")));
    // The oldest one went.
    assert!(kept.iter().all(|(_, start)| *start > first_hour));

    let explain = parse_json(&engine.explain_json("daily").expect("explain")).expect("json");
    let policies = explain
        .get("policies")
        .and_then(JsonValue::as_array)
        .expect("policies");
    assert_eq!(
        policies[0]
            .get("creation")
            .and_then(|c| c.get("latest_execution"))
            .and_then(|l| l.get_str("status")),
        Some("SUCCESS")
    );
}

#[test]
fn ism_policy_update_during_slow_action_is_not_overwritten() {
    use quorix_common::SecurityContext;
    use quorix_plugins::{
        IsmPluginRouter, PluginRegistry, PluginRequest, PluginRouter, RolloverCasConflict,
        RolloverOutcome,
    };
    use std::collections::BTreeMap;
    use std::sync::mpsc;

    struct GatedBackend {
        inner: InMemoryIsmCluster,
        entered: mpsc::Sender<()>,
        release: Mutex<mpsc::Receiver<()>>,
    }
    impl IsmClusterBackend for GatedBackend {
        fn metrics(&self, index: &str) -> Option<quorix_plugins::IndexMetrics> {
            self.inner.metrics(index)
        }
        fn rollover_with_cas(
            &self,
            alias_or_index: &str,
            expected_write_index_generation: u64,
        ) -> Result<RolloverOutcome, RolloverCasConflict> {
            self.inner
                .rollover_with_cas(alias_or_index, expected_write_index_generation)
        }
        fn send_notification(
            &self,
            _index: &str,
            _destination: &str,
            _message: &str,
        ) -> Result<(), String> {
            let _ = self.entered.send(());
            self.release
                .lock()
                .expect("release lock")
                .recv_timeout(Duration::from_secs(10))
                .expect("slow ISM action released");
            Ok(())
        }
    }

    let clock: Arc<dyn QuorixClock> = Arc::new(SimClock::new(START));
    let cluster = InMemoryIsmCluster::new(Arc::clone(&clock));
    assert!(cluster.create_index("idx"));
    let (entered_tx, entered_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    let backend = Arc::new(GatedBackend {
        inner: cluster,
        entered: entered_tx,
        release: Mutex::new(release_rx),
    });
    let engine = Arc::new(IsmEngine::new(
        backend,
        Arc::new(InMemoryJobLockStore::new(Arc::clone(&clock))) as Arc<dyn JobLockStore>,
        NodeId::new("node-a").expect("node id"),
        clock,
    ));
    let p1 = parse_policy_json(
        br#"{"policy":{"description":"v1","default_state":"hot","states":[
          {"name":"hot","actions":[{"notification":{"destination":"wh","message_template":"hi"}}],
           "transitions":[]}]}}"#,
        Some("p"),
        START,
    )
    .expect("p1");
    let created = engine.put_policy("p", p1, None, None).expect("put p1");
    assert!(!engine.attach_policy(&["idx".to_owned()], "p").failures);
    engine.enable_native_runner();

    let registry = Arc::new(PluginRegistry::new());
    registry.register(Arc::new(IsmPluginRouter::new(Arc::clone(&engine))) as Arc<dyn PluginRouter>);

    // Plan and initialise.
    round(&engine, 0);
    round(&engine, 1);

    let (e_bg, r_bg) = (Arc::clone(&engine), Arc::clone(&registry));
    let bg = std::thread::spawn(move || {
        let commit = r_bg.commit_gate("ism");
        e_bg.run_due_at_with_commit(
            START + 2 * MINUTE,
            &settings(),
            100,
            Duration::from_secs(5),
            &commit,
        );
    });

    entered_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("slow ISM action entered");

    // While the slow ISM action is executing, PUT of policy p must not block.
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("rt");
    let mut query = BTreeMap::new();
    query.insert("if_seq_no".to_owned(), created.policy.seq_no.to_string());
    query.insert(
        "if_primary_term".to_owned(),
        created.policy.primary_term.to_string(),
    );
    let body = br#"{"policy":{"description":"v2","default_state":"hot","states":[{"name":"hot","actions":[{"read_only":{}}],"transitions":[]}]}}"#;
    let put = rt
        .block_on(async {
            tokio::time::timeout(
                Duration::from_secs(5),
                registry.dispatch(
                    PluginRequest {
                        method: "PUT".to_owned(),
                        path: "/_plugins/_ism/policies/p".to_owned(),
                        query,
                        path_params: BTreeMap::new(),
                        body: body.to_vec(),
                        headers: BTreeMap::new(),
                    },
                    &SecurityContext::unrestricted(),
                ),
            )
            .await
        })
        .expect("PUT must not block during slow ISM action")
        .expect("route")
        .expect("ok");
    assert_eq!(put.status, 200, "{}", String::from_utf8_lossy(&put.body));

    let _ = release_tx.send(());
    bg.join().expect("join");

    assert_eq!(engine.get_policy("p").expect("p").description, "v2");
    let explained = entry(&engine);
    let msg = explained
        .get("info")
        .and_then(|i| i.get_str("message"))
        .unwrap_or("")
        .to_owned();
    assert!(
        !msg.contains("Successfully sent notification"),
        "stale run under policy v1 must not overwrite managed index after policy v2 update: {msg}"
    );
    assert!(
        !msg.contains("Previous action was not able to update IndexMetaData"),
        "stale run must not leave a stranded STARTING failure: {msg}"
    );
    let step_status = explained
        .get("step")
        .and_then(|s| s.get_str("status"))
        .unwrap_or("");
    assert_ne!(
        step_status, "starting",
        "step must not stay stranded in starting after rejected stale completion: {explained:?}"
    );
}

#[test]
fn sm_deletion_failure_backs_off_limits_to_three_and_survives_reload() {
    struct FailDeleteHost {
        snapshots: Mutex<Vec<(String, u64)>>,
        delete_calls: Mutex<usize>,
    }
    impl SmHost for FailDeleteHost {
        fn create_snapshot(
            &self,
            _r: &str,
            _n: &str,
            _i: &str,
            _g: bool,
            _m: Option<&str>,
        ) -> Result<(), String> {
            Ok(())
        }
        fn list_snapshots(&self, _r: &str) -> Result<Vec<SmSnapshotInfo>, String> {
            Ok(self
                .snapshots
                .lock()
                .expect("lock")
                .iter()
                .map(|(name, start)| SmSnapshotInfo {
                    name: name.clone(),
                    start_ms: *start,
                    state: SnapshotState::Success,
                    sm_policy: Some("pdel".to_owned()),
                })
                .collect())
        }
        fn delete_snapshots(&self, _r: &str, _names: &[String]) -> Result<(), String> {
            *self.delete_calls.lock().expect("lock") += 1;
            Err("simulated delete failure".to_owned())
        }
        fn zone_offset_ms(&self, _zone: &str, _epoch_ms: u64) -> Option<i64> {
            Some(0)
        }
    }

    let clock: Arc<dyn QuorixClock> = Arc::new(SimClock::new(START));
    let engine = SmEngine::new(
        Arc::clone(&clock),
        Arc::new(InMemoryJobLockStore::new(Arc::clone(&clock))) as Arc<dyn JobLockStore>,
        NodeId::new("node-a").expect("node id"),
    );
    let body = br#"{"creation":{"schedule":{"cron":{"expression":"0 0 1 1 *","timezone":"UTC"}}},
        "deletion":{"schedule":{"cron":{"expression":"0 * * * *","timezone":"UTC"}},
                    "condition":{"max_count":1,"min_count":1}},
        "snapshot_config":{"repository":"repo","indices":"m-*"}}"#;
    engine
        .create_policy(SmPolicy::from_json("pdel", body, START).expect("policy"))
        .expect("create");
    let host = FailDeleteHost {
        snapshots: Mutex::new(vec![
            ("pdel-1".to_owned(), START - 3 * 3_600_000),
            ("pdel-2".to_owned(), START - 2 * 3_600_000),
        ]),
        delete_calls: Mutex::new(0),
    };
    let first_hour = 1_700_002_800_000;
    // Plan initial triggers.
    assert_eq!(engine.run_due(START, &host).fired, 0);
    // Attempt 1 fails -> RETRYING with 60s backoff.
    assert_eq!(engine.run_due(first_hour, &host).fired, 1);
    assert_eq!(*host.delete_calls.lock().expect("lock"), 1);
    // 10s later: still in backoff, must not retry immediately.
    assert_eq!(engine.run_due(first_hour + 10_000, &host).fired, 0);
    assert_eq!(*host.delete_calls.lock().expect("lock"), 1);

    // Reload into a fresh engine: retry state and backoff must survive.
    let saved = engine.export_state();
    let restarted = SmEngine::new(
        Arc::clone(&clock),
        Arc::new(InMemoryJobLockStore::new(Arc::clone(&clock))) as Arc<dyn JobLockStore>,
        NodeId::new("node-b").expect("node id"),
    );
    restarted.import_state(&saved).expect("import");
    assert_eq!(restarted.run_due(first_hour + 20_000, &host).fired, 0);
    assert_eq!(*host.delete_calls.lock().expect("lock"), 1);

    // Attempts 2, 3, and 4 (3 retries after initial attempt -> exhausted = FAILED).
    for step in 1..=3 {
        let t = first_hour + step * 60_000;
        assert_eq!(restarted.run_due(t, &host).fired, 1);
    }
    assert_eq!(*host.delete_calls.lock().expect("lock"), 4);
    let explain = parse_json(&restarted.explain_json("pdel").expect("explain")).expect("json");
    let status = explain
        .get("policies")
        .and_then(JsonValue::as_array)
        .and_then(|arr| arr.first())
        .and_then(|p| p.get("deletion"))
        .and_then(|d| d.get("latest_execution"))
        .and_then(|l| l.get_str("status"));
    assert_eq!(status, Some("FAILED"), "{explain:?}");
    // Exhausted for this trigger; must not fire again before next hour.
    assert_eq!(restarted.run_due(first_hour + 10 * 60_000, &host).fired, 0);
    assert_eq!(*host.delete_calls.lock().expect("lock"), 4);
}

#[test]
fn sm_policy_stopped_during_creation_makes_no_deletion() {
    use std::sync::mpsc;

    struct PauseCreateHost {
        snapshots: Mutex<Vec<(String, u64)>>,
        entered: mpsc::Sender<()>,
        release: Mutex<mpsc::Receiver<()>>,
        delete_calls: Mutex<usize>,
    }
    impl SmHost for PauseCreateHost {
        fn create_snapshot(
            &self,
            _r: &str,
            name: &str,
            _i: &str,
            _g: bool,
            _m: Option<&str>,
        ) -> Result<(), String> {
            let _ = self.entered.send(());
            self.release
                .lock()
                .expect("lock")
                .recv_timeout(Duration::from_secs(5))
                .expect("create snapshot released");
            self.snapshots
                .lock()
                .expect("lock")
                .push((name.to_owned(), START));
            Ok(())
        }
        fn list_snapshots(&self, _r: &str) -> Result<Vec<SmSnapshotInfo>, String> {
            Ok(self
                .snapshots
                .lock()
                .expect("lock")
                .iter()
                .map(|(name, start)| SmSnapshotInfo {
                    name: name.clone(),
                    start_ms: *start,
                    state: SnapshotState::Success,
                    sm_policy: None,
                })
                .collect())
        }
        fn delete_snapshots(&self, _r: &str, names: &[String]) -> Result<(), String> {
            *self.delete_calls.lock().expect("lock") += 1;
            self.snapshots
                .lock()
                .expect("lock")
                .retain(|(n, _)| !names.contains(n));
            Ok(())
        }
        fn zone_offset_ms(&self, _zone: &str, _epoch_ms: u64) -> Option<i64> {
            Some(0)
        }
    }

    let clock: Arc<dyn QuorixClock> = Arc::new(SimClock::new(START));
    let engine = Arc::new(SmEngine::new(
        Arc::clone(&clock),
        Arc::new(InMemoryJobLockStore::new(Arc::clone(&clock))) as Arc<dyn JobLockStore>,
        NodeId::new("node-a").expect("node id"),
    ));
    let body = br#"{"creation":{"schedule":{"cron":{"expression":"0 * * * *","timezone":"UTC"}}},
        "deletion":{"schedule":{"cron":{"expression":"0 * * * *","timezone":"UTC"}},
                    "condition":{"max_count":1,"min_count":1}},
        "snapshot_config":{"repository":"repo","indices":"m-*"}}"#;
    engine
        .create_policy(SmPolicy::from_json("pstop", body, START).expect("policy"))
        .expect("create");
    let (entered_tx, entered_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    let host = Arc::new(PauseCreateHost {
        snapshots: Mutex::new(vec![
            ("pstop-old-1".to_owned(), START - 3 * 3_600_000),
            ("pstop-old-2".to_owned(), START - 2 * 3_600_000),
        ]),
        entered: entered_tx,
        release: Mutex::new(release_rx),
        delete_calls: Mutex::new(0),
    });
    let first_hour = 1_700_002_800_000;
    assert_eq!(engine.run_due(START, host.as_ref()).fired, 0);

    let (e_bg, h_bg) = (Arc::clone(&engine), Arc::clone(&host));
    let bg = std::thread::spawn(move || e_bg.run_due(first_hour, h_bg.as_ref()));
    entered_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("create entered");
    engine.stop_policy("pstop").expect("stop policy");
    let _ = release_tx.send(());
    let _ = bg.join().expect("join");
    assert_eq!(
        *host.delete_calls.lock().expect("lock"),
        0,
        "stopped policy must not run deletion after creation completes"
    );
}

#[test]
fn ism_rejected_claim_runs_no_action() {
    use quorix_common::QuorixError;
    use quorix_plugins::CommitGate;
    use std::sync::atomic::{AtomicBool, Ordering};

    struct RejectAfterInit(AtomicBool);
    impl CommitGate for RejectAfterInit {
        fn read_under_gate(&self, f: Box<dyn FnOnce() + '_>) -> Result<(), QuorixError> {
            f();
            Ok(())
        }
        fn commit(&self, f: Box<dyn FnOnce() -> bool + '_>) -> Result<bool, QuorixError> {
            if self.0.load(Ordering::SeqCst) {
                return Ok(false);
            }
            Ok(f())
        }
    }

    let (engine, cluster) = ism_engine(
        r#"{"policy":{"description":"d","default_state":"hot","states":[
          {"name":"hot","actions":[{"snapshot":{"repository":"repo","snapshot":"s"}}],
           "transitions":[]}]}}"#,
    );
    round(&engine, 0);
    round(&engine, 1);
    let gate = RejectAfterInit(AtomicBool::new(true));
    engine.run_due_at_with_commit(
        START + 2 * MINUTE,
        &settings(),
        100,
        Duration::from_secs(5),
        &gate,
    );
    assert_eq!(
        cluster.index_state("idx").expect("index").snapshots.len(),
        0,
        "rejected STARTING claim must not execute snapshot action"
    );
}

struct TimedBarrier {
    state: Mutex<(usize, usize)>,
    cv: std::sync::Condvar,
    parties: usize,
    timeout: Duration,
}

impl TimedBarrier {
    fn new(parties: usize) -> Self {
        Self {
            state: Mutex::new((0, 0)),
            cv: std::sync::Condvar::new(),
            parties,
            timeout: Duration::from_secs(5),
        }
    }

    fn wait(&self, label: &str) {
        let mut guard = self.state.lock().expect("barrier lock");
        let epoch = guard.1;
        guard.0 += 1;
        if guard.0 >= self.parties {
            guard.0 = 0;
            guard.1 = epoch.wrapping_add(1);
            self.cv.notify_all();
            return;
        }
        let deadline = std::time::Instant::now() + self.timeout;
        while guard.1 == epoch {
            let rem = deadline.saturating_duration_since(std::time::Instant::now());
            assert!(!rem.is_zero(), "timed barrier expired: {label}");
            let (next, res) = self.cv.wait_timeout(guard, rem).expect("barrier wait");
            guard = next;
            assert!(!res.timed_out(), "timed barrier expired: {label}");
        }
    }
}

#[test]
fn ism_two_runners_with_same_clone_run_one_action() {
    use quorix_common::QuorixError;
    use quorix_plugins::CommitGate;
    use std::sync::mpsc;

    struct PauseMetricsBackend {
        inner: InMemoryIsmCluster,
        barrier: TimedBarrier,
        armed: std::sync::atomic::AtomicBool,
        calls: Mutex<usize>,
    }
    impl IsmClusterBackend for PauseMetricsBackend {
        fn metrics(&self, index: &str) -> Option<quorix_plugins::IndexMetrics> {
            if self.armed.load(std::sync::atomic::Ordering::SeqCst) {
                let mut n = self.calls.lock().expect("lock");
                *n += 1;
                let sync = *n <= 2;
                drop(n);
                if sync {
                    self.barrier.wait("ism metrics");
                }
            }
            self.inner.metrics(index)
        }
        fn rollover_with_cas(
            &self,
            alias_or_index: &str,
            expected_write_index_generation: u64,
        ) -> Result<quorix_plugins::RolloverOutcome, quorix_plugins::RolloverCasConflict> {
            self.inner
                .rollover_with_cas(alias_or_index, expected_write_index_generation)
        }
        fn take_snapshot(&self, index: &str, repo: &str, name: &str) -> Result<(), String> {
            self.inner.take_snapshot(index, repo, name)
        }
    }

    struct MutexGate(Mutex<()>);
    impl CommitGate for MutexGate {
        fn read_under_gate(&self, f: Box<dyn FnOnce() + '_>) -> Result<(), QuorixError> {
            let _g = self.0.lock().expect("gate");
            f();
            Ok(())
        }
        fn commit(&self, f: Box<dyn FnOnce() -> bool + '_>) -> Result<bool, QuorixError> {
            let _g = self.0.lock().expect("gate");
            Ok(f())
        }
    }

    let clock: Arc<dyn QuorixClock> = Arc::new(SimClock::new(START));
    let cluster = InMemoryIsmCluster::new(Arc::clone(&clock));
    assert!(cluster.create_index("idx"));
    let backend = Arc::new(PauseMetricsBackend {
        inner: cluster.clone(),
        barrier: TimedBarrier::new(2),
        armed: std::sync::atomic::AtomicBool::new(false),
        calls: Mutex::new(0),
    });
    let backend_arm = Arc::clone(&backend);
    let engine = Arc::new(IsmEngine::new(
        backend,
        Arc::new(InMemoryJobLockStore::new(Arc::clone(&clock))) as Arc<dyn JobLockStore>,
        NodeId::new("node-a").expect("node id"),
        clock,
    ));
    let p = parse_policy_json(
        br#"{"policy":{"description":"d","default_state":"hot","states":[
          {"name":"hot","actions":[{"snapshot":{"repository":"repo","snapshot":"s"}}],
           "transitions":[]}]}}"#,
        Some("p"),
        START,
    )
    .expect("policy");
    engine.put_policy("p", p, None, None).expect("put");
    assert!(!engine.attach_policy(&["idx".to_owned()], "p").failures);
    engine.enable_native_runner();

    // Plan and initialise sequentially before racing two runners.
    let plan_gate = MutexGate(Mutex::new(()));
    engine.run_due_at_with_commit(START, &settings(), 100, Duration::from_secs(5), &plan_gate);
    engine.run_due_at_with_commit(
        START + MINUTE,
        &settings(),
        100,
        Duration::from_secs(5),
        &plan_gate,
    );
    // Arm the barrier so both racing threads clone the same initialized record before claiming.
    backend_arm
        .armed
        .store(true, std::sync::atomic::Ordering::SeqCst);
    let shared_gate = Arc::new(MutexGate(Mutex::new(())));
    let (done_tx, done_rx) = mpsc::channel();
    let mut handles = Vec::new();
    for _ in 0..2 {
        let (e, g, tx) = (
            Arc::clone(&engine),
            Arc::clone(&shared_gate),
            done_tx.clone(),
        );
        handles.push(std::thread::spawn(move || {
            let r = e.run_due_at_with_commit(
                START + 2 * MINUTE,
                &settings(),
                100,
                Duration::from_secs(5),
                g.as_ref(),
            );
            let _ = tx.send(r.ran);
        }));
    }
    drop(done_tx);
    for h in handles {
        h.join().expect("join");
    }
    let ran_total: usize = done_rx.iter().sum();
    assert_eq!(ran_total, 1, "only one runner may win the STARTING claim");
    assert_eq!(
        cluster.index_state("idx").expect("index").snapshots.len(),
        1,
        "two runners racing the same clone must run the snapshot action once"
    );
}

#[cfg(any(feature = "all-plugins", feature = "plugin-alerting"))]
#[test]
fn alerting_persist_error_after_send_repeats_and_never_loses() {
    use quorix_common::{QuorixError, SecurityContext};
    use quorix_plugins::{
        AlertingEngine, CommitGate, InMemoryAlertingBackend, InMemoryNotificationSink, Monitor,
        MonitorType, NotificationSink,
    };
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    struct FailAfterMutate {
        engine: Arc<AlertingEngine>,
        before: String,
        fail_persist: AtomicBool,
    }
    impl CommitGate for FailAfterMutate {
        fn read_under_gate(&self, f: Box<dyn FnOnce() + '_>) -> Result<(), QuorixError> {
            f();
            Ok(())
        }
        fn commit(&self, f: Box<dyn FnOnce() -> bool + '_>) -> Result<bool, QuorixError> {
            let mutated = f();
            if mutated && self.fail_persist.load(Ordering::SeqCst) {
                // Simulate registry reload after the state mutation failed to persist.
                self.engine.import_state(&self.before).expect("reload");
                return Err(QuorixError::Internal {
                    reason: "simulated persist failure".to_owned(),
                    caused_by: None,
                });
            }
            Ok(mutated)
        }
    }

    struct CountingSink(AtomicUsize);
    impl NotificationSink for CountingSink {
        fn send(&self, _payload: quorix_plugins::NotificationPayload) -> Result<(), String> {
            self.0.fetch_add(1, Ordering::SeqCst);
            Ok(())
        }
    }

    let clock: Arc<dyn QuorixClock> = Arc::new(SimClock::new(START));
    let backend = Arc::new(InMemoryAlertingBackend::new());
    backend.add_document(quorix_plugins::AlertDocument {
        index: "logs".to_owned(),
        id: "1".to_owned(),
        source: quorix_plugins::alerting::JsonValue::object(),
        tenant: "global".to_owned(),
        allowed_roles: Vec::new(),
    });
    let sink = Arc::new(CountingSink(AtomicUsize::new(0)));
    let _unused = InMemoryNotificationSink::new();
    let engine = Arc::new(AlertingEngine::new(
        backend,
        Arc::new(InMemoryJobLockStore::new(Arc::clone(&clock))) as Arc<dyn JobLockStore>,
        NodeId::new("node-a").expect("node id"),
        clock,
        sink.clone(),
    ));
    let mut m = Monitor::new(
        "m1",
        "m1",
        MonitorType::QueryLevel,
        &SecurityContext::unrestricted(),
    );
    m.indices = vec!["logs".to_owned()];
    m.triggers = vec![quorix_plugins::Trigger {
        id: "t1".to_owned(),
        name: "t1".to_owned(),
        severity: 1,
        condition: quorix_plugins::TriggerCondition::Threshold {
            metric: quorix_plugins::TriggerMetric::DocCount,
            operator: quorix_plugins::ComparisonOp::Gte,
            value: 1.0,
        },
        actions: vec![quorix_plugins::Action {
            id: "a1".to_owned(),
            name: "a1".to_owned(),
            destination_id: "d1".to_owned(),
            subject_template: "s".to_owned(),
            message_template: "m".to_owned(),
            throttle_enabled: false,
            throttle_value: 0,
            throttle_unit: "MINUTES".to_owned(),
        }],
        kind: quorix_plugins::TriggerKind::Query,
        raw: None,
        bucket: None,
    }];
    engine
        .put_monitor(None, m, None, None)
        .expect("put monitor");

    let before = engine.export_state();
    let failing_gate = FailAfterMutate {
        engine: Arc::clone(&engine),
        before: before.clone(),
        fail_persist: AtomicBool::new(true),
    };
    let slot = START + MINUTE;
    assert!(
        engine
            .run_scheduled_monitor_with_commit("m1", slot, &failing_gate)
            .is_none(),
        "persist error on phase (d) must fail the run"
    );
    assert_eq!(sink.0.load(Ordering::SeqCst), 1, "first run sent once");
    assert!(
        engine.list_monitor_alerts(Some("m1"), None).is_empty(),
        "failed phase (d) reload must not leave uncommitted alert state"
    );

    // Retry the same slot with a healthy gate: must repeat delivery and persist the alert.
    let ok_gate = FailAfterMutate {
        engine: Arc::clone(&engine),
        before,
        fail_persist: AtomicBool::new(false),
    };
    assert!(
        engine
            .run_scheduled_monitor_with_commit("m1", slot, &ok_gate)
            .is_some()
    );
    assert_eq!(
        sink.0.load(Ordering::SeqCst),
        2,
        "failed persist must repeat, never lose"
    );
    assert_eq!(engine.list_monitor_alerts(Some("m1"), None).len(), 1);
}

#[test]
fn ism_deleted_during_metrics_makes_no_delete_index() {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    struct DeleteTrapBackend {
        inner: InMemoryIsmCluster,
        armed: AtomicBool,
        entered: TimedBarrier,
        resume: TimedBarrier,
        deletes: AtomicUsize,
    }
    impl IsmClusterBackend for DeleteTrapBackend {
        fn metrics(&self, index: &str) -> Option<quorix_plugins::IndexMetrics> {
            if self.armed.load(Ordering::SeqCst) {
                self.entered.wait("ism delete entered");
                self.resume.wait("ism delete resume");
            }
            self.inner.metrics(index)
        }
        fn delete_index(&self, index: &str) -> Result<(), String> {
            self.deletes.fetch_add(1, Ordering::SeqCst);
            self.inner.delete_index(index)
        }
        fn rollover_with_cas(
            &self,
            alias_or_index: &str,
            expected_write_index_generation: u64,
        ) -> Result<quorix_plugins::RolloverOutcome, quorix_plugins::RolloverCasConflict> {
            self.inner
                .rollover_with_cas(alias_or_index, expected_write_index_generation)
        }
    }

    let clock: Arc<dyn QuorixClock> = Arc::new(SimClock::new(START));
    let cluster = InMemoryIsmCluster::new(Arc::clone(&clock));
    assert!(cluster.create_index("idx"));
    let backend = Arc::new(DeleteTrapBackend {
        inner: cluster,
        armed: AtomicBool::new(false),
        entered: TimedBarrier::new(2),
        resume: TimedBarrier::new(2),
        deletes: AtomicUsize::new(0),
    });
    let engine = Arc::new(IsmEngine::new(
        Arc::clone(&backend) as Arc<dyn IsmClusterBackend>,
        Arc::new(InMemoryJobLockStore::new(Arc::clone(&clock))) as Arc<dyn JobLockStore>,
        NodeId::new("node-a").expect("node id"),
        clock,
    ));
    let p = parse_policy_json(
        br#"{"policy":{"description":"d","default_state":"hot","states":[
          {"name":"hot","actions":[{"delete":{}}],"transitions":[]}]}}"#,
        Some("p"),
        START,
    )
    .expect("policy");
    engine.put_policy("p", p, None, None).expect("put");
    assert!(!engine.attach_policy(&["idx".to_owned()], "p").failures);
    engine.enable_native_runner();

    round(&engine, 0);
    round(&engine, 1);
    backend.armed.store(true, Ordering::SeqCst);

    let e_bg = Arc::clone(&engine);
    let bg = std::thread::spawn(move || round(&e_bg, 2));
    backend.entered.wait("ism delete entered");
    assert!(
        !engine
            .remove_policy_from_indices(&["idx".to_owned()])
            .failures
    );
    backend.resume.wait("ism delete resume");
    bg.join().expect("join");
    assert_eq!(
        backend.deletes.load(Ordering::SeqCst),
        0,
        "detached index must never be deleted after metrics() returns"
    );
}

#[cfg(any(feature = "all-plugins", feature = "plugin-alerting"))]
#[test]
fn alerting_second_monitor_commits_while_first_webhook_open() {
    use quorix_common::SecurityContext;
    use quorix_plugins::{
        AlertingEngine, InMemoryAlertingBackend, Monitor, MonitorType, NotificationPayload,
        NotificationSink,
    };

    struct BlockFirstSink {
        entered_a: TimedBarrier,
        release_a: TimedBarrier,
        payloads: Mutex<Vec<NotificationPayload>>,
    }
    impl NotificationSink for BlockFirstSink {
        fn send(&self, payload: NotificationPayload) -> Result<(), String> {
            let is_a = payload.monitor_id == "ma";
            self.payloads.lock().expect("lock").push(payload);
            if is_a {
                self.entered_a.wait("alerting ma entered");
                self.release_a.wait("alerting ma release");
            }
            Ok(())
        }
    }

    let clock: Arc<dyn QuorixClock> = Arc::new(SimClock::new(START));
    let backend = Arc::new(InMemoryAlertingBackend::new());
    backend.add_document(quorix_plugins::AlertDocument {
        index: "logs".to_owned(),
        id: "1".to_owned(),
        source: quorix_plugins::alerting::JsonValue::object(),
        tenant: "global".to_owned(),
        allowed_roles: Vec::new(),
    });
    let sink = Arc::new(BlockFirstSink {
        entered_a: TimedBarrier::new(2),
        release_a: TimedBarrier::new(2),
        payloads: Mutex::new(Vec::new()),
    });
    let engine = Arc::new(AlertingEngine::new(
        backend,
        Arc::new(InMemoryJobLockStore::new(Arc::clone(&clock))) as Arc<dyn JobLockStore>,
        NodeId::new("node-a").expect("node id"),
        clock,
        sink.clone(),
    ));
    let make_mon = |id: &str| {
        let mut m = Monitor::new(
            id,
            id,
            MonitorType::QueryLevel,
            &SecurityContext::unrestricted(),
        );
        m.indices = vec!["logs".to_owned()];
        m.triggers = vec![quorix_plugins::Trigger {
            id: "t1".to_owned(),
            name: "t1".to_owned(),
            severity: 1,
            condition: quorix_plugins::TriggerCondition::Threshold {
                metric: quorix_plugins::TriggerMetric::DocCount,
                operator: quorix_plugins::ComparisonOp::Gte,
                value: 1.0,
            },
            actions: vec![quorix_plugins::Action {
                id: "a1".to_owned(),
                name: "a1".to_owned(),
                destination_id: "d1".to_owned(),
                subject_template: "s".to_owned(),
                message_template: "m".to_owned(),
                throttle_enabled: true,
                throttle_value: 10,
                throttle_unit: "MINUTES".to_owned(),
            }],
            kind: quorix_plugins::TriggerKind::Query,
            raw: None,
            bucket: None,
        }];
        m
    };
    engine
        .put_monitor(None, make_mon("ma"), None, None)
        .expect("put ma");
    engine
        .put_monitor(None, make_mon("mb"), None, None)
        .expect("put mb");

    let e_a = Arc::clone(&engine);
    let ta = std::thread::spawn(move || e_a.run_scheduled_monitor("ma", START + MINUTE));
    sink.entered_a.wait("alerting ma entered");
    assert!(engine.run_scheduled_monitor("mb", START + MINUTE).is_some());
    sink.release_a.wait("alerting ma release");
    assert!(ta.join().expect("join").is_some());

    let alerts_a = engine.list_monitor_alerts(Some("ma"), None);
    let alerts_b = engine.list_monitor_alerts(Some("mb"), None);
    assert_eq!(alerts_a.len(), 1);
    assert_eq!(alerts_b.len(), 1);
    assert_ne!(alerts_a[0].id, alerts_b[0].id);
    assert_eq!(alerts_a[0].action_execution_results.len(), 1);
    assert_eq!(alerts_b[0].action_execution_results.len(), 1);
    assert!(alerts_a[0].action_execution_results[0].success);
    assert!(alerts_b[0].action_execution_results[0].success);
    let payloads = sink.payloads.lock().expect("lock");
    let pa = payloads.iter().find(|p| p.monitor_id == "ma").expect("pa");
    let pb = payloads.iter().find(|p| p.monitor_id == "mb").expect("pb");
    assert_eq!(pa.alert_id, alerts_a[0].id);
    assert_eq!(pb.alert_id, alerts_b[0].id);
    assert!(alerts_a[0].last_notification_time.is_some());
    assert!(alerts_b[0].last_notification_time.is_some());
}

#[cfg(any(feature = "all-plugins", feature = "plugin-alerting"))]
#[test]
fn alerting_route_classification_gates_put_named_search() {
    use quorix_plugins::{AlertingPluginRouter, PluginRequest, PluginRouter};
    use std::collections::BTreeMap;

    let router = AlertingPluginRouter::default();
    let req = |method: &str, path: &str| PluginRequest {
        method: method.to_owned(),
        path: path.to_owned(),
        query: BTreeMap::new(),
        path_params: BTreeMap::new(),
        body: Vec::new(),
        headers: BTreeMap::new(),
    };
    assert!(router.mutates_request(&req("PUT", "/_plugins/_alerting/monitors/_search")));
    assert!(!router.mutates_request(&req("POST", "/_plugins/_alerting/monitors/_search")));
    assert!(router.mutates_request(&req("PUT", "/_plugins/_alerting/monitors/unknown/_extra")));
}

#[cfg(any(feature = "all-plugins", feature = "plugin-alerting"))]
#[test]
fn alerting_concurrent_execute_and_scheduled_do_not_deadlock() {
    use quorix_common::SecurityContext;
    use quorix_plugins::{
        AlertingEngine, AlertingPluginRouter, InMemoryAlertingBackend, Monitor, MonitorType,
        NotificationPayload, NotificationSink, PluginRegistry, PluginRequest, PluginRouter,
    };
    use std::collections::BTreeMap;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::mpsc;

    struct OverlapSink {
        in_flight: AtomicUsize,
        max_overlap: AtomicUsize,
        deliveries: AtomicUsize,
        first_entered: Mutex<Option<mpsc::Sender<()>>>,
        release_first: Mutex<mpsc::Receiver<()>>,
    }
    impl NotificationSink for OverlapSink {
        fn send(&self, _payload: NotificationPayload) -> Result<(), String> {
            let cur = self.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
            self.max_overlap.fetch_max(cur, Ordering::SeqCst);
            let n = self.deliveries.fetch_add(1, Ordering::SeqCst) + 1;
            if n == 1 {
                if let Some(tx) = self.first_entered.lock().expect("lock").take() {
                    tx.send(()).expect("signal first entered");
                }
                self.release_first
                    .lock()
                    .expect("lock")
                    .recv_timeout(Duration::from_secs(5))
                    .expect("release first delivery");
            }
            self.in_flight.fetch_sub(1, Ordering::SeqCst);
            Ok(())
        }
    }

    let clock: Arc<dyn QuorixClock> = Arc::new(SimClock::new(START));
    let backend = Arc::new(InMemoryAlertingBackend::new());
    backend.add_document(quorix_plugins::AlertDocument {
        index: "logs".to_owned(),
        id: "1".to_owned(),
        source: quorix_plugins::alerting::JsonValue::object(),
        tenant: "global".to_owned(),
        allowed_roles: Vec::new(),
    });
    let (first_entered_tx, first_entered_rx) = mpsc::channel();
    let (release_first_tx, release_first_rx) = mpsc::channel();
    let sink = Arc::new(OverlapSink {
        in_flight: AtomicUsize::new(0),
        max_overlap: AtomicUsize::new(0),
        deliveries: AtomicUsize::new(0),
        first_entered: Mutex::new(Some(first_entered_tx)),
        release_first: Mutex::new(release_first_rx),
    });
    let engine = Arc::new(AlertingEngine::new(
        backend,
        Arc::new(InMemoryJobLockStore::new(Arc::clone(&clock))) as Arc<dyn JobLockStore>,
        NodeId::new("node-a").expect("node id"),
        clock,
        sink.clone(),
    ));
    let mut m = Monitor::new(
        "m1",
        "m1",
        MonitorType::QueryLevel,
        &SecurityContext::unrestricted(),
    );
    m.indices = vec!["logs".to_owned()];
    m.triggers = vec![quorix_plugins::Trigger {
        id: "t1".to_owned(),
        name: "t1".to_owned(),
        severity: 1,
        condition: quorix_plugins::TriggerCondition::Threshold {
            metric: quorix_plugins::TriggerMetric::DocCount,
            operator: quorix_plugins::ComparisonOp::Gte,
            value: 1.0,
        },
        actions: vec![quorix_plugins::Action {
            id: "a1".to_owned(),
            name: "a1".to_owned(),
            destination_id: "d1".to_owned(),
            subject_template: "s".to_owned(),
            message_template: "m".to_owned(),
            throttle_enabled: false,
            throttle_value: 0,
            throttle_unit: "MINUTES".to_owned(),
        }],
        kind: quorix_plugins::TriggerKind::Query,
        raw: None,
        bucket: None,
    }];
    engine
        .put_monitor(None, m, None, None)
        .expect("put monitor");
    let registry = Arc::new(PluginRegistry::new());
    registry.register(Arc::new(AlertingPluginRouter::new(Arc::clone(&engine))) as Arc<dyn PluginRouter>);

    let exec_req = || PluginRequest {
        method: "POST".to_owned(),
        path: "/_plugins/_alerting/monitors/m1/_execute".to_owned(),
        query: BTreeMap::new(),
        path_params: BTreeMap::new(),
        body: Vec::new(),
        headers: BTreeMap::new(),
    };
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .expect("rt");
    rt.block_on(async {
        let r1_reg = Arc::clone(&registry);
        let t1 = tokio::spawn(async move {
            tokio::time::timeout(
                Duration::from_secs(5),
                r1_reg.dispatch(exec_req(), &SecurityContext::unrestricted()),
            )
            .await
            .expect("first _execute timed out")
            .expect("route")
            .expect("ok")
        });
        first_entered_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("first delivery entered sink");

        // While the first delivery is held open, the scheduled runner must skip cleanly.
        let gate = registry.commit_gate("alerting");
        assert!(
            engine
                .run_scheduled_monitor_with_commit("m1", START + MINUTE, &gate)
                .is_none(),
            "scheduled run must not overlap with in-flight _execute"
        );

        let (r2_handle, r2_lock) = {
            let lock = engine.try_run_lock("m1", false).expect("run lock exists");
            let r2_reg = Arc::clone(&registry);
            let h = tokio::spawn(async move {
                tokio::time::timeout(
                    Duration::from_secs(5),
                    r2_reg.dispatch(exec_req(), &SecurityContext::unrestricted()),
                )
                .await
                .expect("second _execute timed out")
                .expect("route")
                .expect("ok")
            });
            (h, lock)
        };
        // Wait until t2 holds a reference to the run lock (1 test + 1 t1 + 1 t2), proving t2
        // actually met the held lock while t1 is paused inside OverlapSink::send.
        let wait_deadline = std::time::Instant::now() + Duration::from_secs(5);
        while Arc::strong_count(&r2_lock) < 3 {
            assert!(
                std::time::Instant::now() < wait_deadline,
                "second _execute never reached held run lock"
            );
            tokio::task::yield_now().await;
        }
        assert!(
            !r2_handle.is_finished(),
            "second _execute must block on the held run lock"
        );
        drop(r2_lock);
        release_first_tx.send(()).expect("release first delivery");

        let r1 = t1.await.expect("t1 join");
        let r2 = r2_handle.await.expect("t2 join");
        assert_eq!(r1.status, 200, "r1={}", r1.status);
        assert_eq!(
            r2.status, 409,
            "r2={} (same slot fence after lock wait)",
            r2.status
        );
    });
    assert_eq!(sink.deliveries.load(Ordering::SeqCst), 1);
    assert_eq!(
        sink.max_overlap.load(Ordering::SeqCst),
        1,
        "overlapping deliveries for the same monitor must never occur"
    );
}

#[test]
fn ism_exhausted_non_repeatable_action_fails_with_notification_not_crash() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct FailNotifyBackend {
        inner: InMemoryIsmCluster,
        error_notifications: AtomicUsize,
    }
    impl IsmClusterBackend for FailNotifyBackend {
        fn metrics(&self, index: &str) -> Option<quorix_plugins::IndexMetrics> {
            self.inner.metrics(index)
        }
        fn send_notification(
            &self,
            _index: &str,
            _destination: &str,
            message: &str,
        ) -> Result<(), String> {
            if message == "failed" {
                self.error_notifications.fetch_add(1, Ordering::SeqCst);
                return Ok(());
            }
            Err("webhook failed".to_owned())
        }
        fn rollover_with_cas(
            &self,
            alias_or_index: &str,
            expected_write_index_generation: u64,
        ) -> Result<quorix_plugins::RolloverOutcome, quorix_plugins::RolloverCasConflict> {
            self.inner
                .rollover_with_cas(alias_or_index, expected_write_index_generation)
        }
    }

    let clock: Arc<dyn QuorixClock> = Arc::new(SimClock::new(START));
    let cluster = InMemoryIsmCluster::new(Arc::clone(&clock));
    assert!(cluster.create_index("idx"));
    let backend = Arc::new(FailNotifyBackend {
        inner: cluster,
        error_notifications: AtomicUsize::new(0),
    });
    let engine = IsmEngine::new(
        Arc::clone(&backend) as Arc<dyn IsmClusterBackend>,
        Arc::new(InMemoryJobLockStore::new(Arc::clone(&clock))) as Arc<dyn JobLockStore>,
        NodeId::new("node-a").expect("node id"),
        clock,
    );
    let p = parse_policy_json(
        br#"{"policy":{"description":"fail","default_state":"hot",
          "error_notification":{"destination":{"custom_webhook":{"url":"https://err"}},"message_template":"failed"},
          "states":[{"name":"hot","actions":[{"retry":{"count":0,"delay":"1m"},
            "notification":{"destination":"wh","message_template":"hi"}}],"transitions":[]}]}}"#,
        Some("pf"),
        START,
    )
    .expect("policy");
    engine.put_policy("pf", p, None, None).expect("put");
    assert!(!engine.attach_policy(&["idx".to_owned()], "pf").failures);
    engine.enable_native_runner();

    round(&engine, 0);
    round(&engine, 1);
    round(&engine, 2);
    let msg = |e: &IsmEngine| {
        entry(e)
            .get("info")
            .and_then(|i| i.get_str("message"))
            .unwrap_or("")
            .to_owned()
    };
    let m1 = msg(&engine);
    assert!(
        !m1.contains("IndexMetaData"),
        "unexpected info after exhausted retry: {m1}"
    );
    assert_eq!(
        backend.error_notifications.load(Ordering::SeqCst),
        1,
        "error notification must be sent when non-repeatable action exhausts retries"
    );
    // Next round must not re-diagnose the failed job as a crash.
    round(&engine, 3);
    let m2 = msg(&engine);
    assert!(
        !m2.contains("IndexMetaData"),
        "next round must not misdiagnose exhausted failure as a crash: {m2}"
    );
}

#[cfg(any(feature = "all-plugins", feature = "plugin-alerting"))]
#[test]
fn alerting_newer_imported_state_survives_open_webhook() {
    use quorix_common::SecurityContext;
    use quorix_plugins::{
        AlertingEngine, AlertingPluginRouter, InMemoryAlertingBackend, Monitor, MonitorType,
        NotificationPayload, NotificationSink, PluginRegistry, PluginRequest, PluginRouter,
    };
    use std::collections::BTreeMap;
    use std::sync::mpsc;

    struct HoldSink {
        entered: Mutex<Option<mpsc::Sender<()>>>,
        release: Mutex<mpsc::Receiver<()>>,
    }
    impl NotificationSink for HoldSink {
        fn send(&self, _payload: NotificationPayload) -> Result<(), String> {
            if let Some(tx) = self.entered.lock().expect("lock").take() {
                tx.send(()).expect("entered");
            }
            self.release
                .lock()
                .expect("lock")
                .recv_timeout(Duration::from_secs(5))
                .expect("release");
            Ok(())
        }
    }

    let clock: Arc<dyn QuorixClock> = Arc::new(SimClock::new(START));
    let backend = Arc::new(InMemoryAlertingBackend::new());
    backend.add_document(quorix_plugins::AlertDocument {
        index: "logs".to_owned(),
        id: "1".to_owned(),
        source: quorix_plugins::alerting::JsonValue::object(),
        tenant: "global".to_owned(),
        allowed_roles: Vec::new(),
    });
    let (entered_tx, entered_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    let sink = Arc::new(HoldSink {
        entered: Mutex::new(Some(entered_tx)),
        release: Mutex::new(release_rx),
    });
    let engine = Arc::new(AlertingEngine::new(
        backend,
        Arc::new(InMemoryJobLockStore::new(Arc::clone(&clock))) as Arc<dyn JobLockStore>,
        NodeId::new("node-a").expect("node id"),
        clock,
        sink,
    ));
    let mut m = Monitor::new(
        "m-imp",
        "m-imp",
        MonitorType::QueryLevel,
        &SecurityContext::unrestricted(),
    );
    m.indices = vec!["logs".to_owned()];
    m.triggers = vec![quorix_plugins::Trigger {
        id: "t1".to_owned(),
        name: "t1".to_owned(),
        severity: 1,
        condition: quorix_plugins::TriggerCondition::Threshold {
            metric: quorix_plugins::TriggerMetric::DocCount,
            operator: quorix_plugins::ComparisonOp::Gte,
            value: 1.0,
        },
        actions: vec![quorix_plugins::Action {
            id: "a1".to_owned(),
            name: "a1".to_owned(),
            destination_id: "d1".to_owned(),
            subject_template: "s".to_owned(),
            message_template: "m".to_owned(),
            throttle_enabled: false,
            throttle_value: 0,
            throttle_unit: "MINUTES".to_owned(),
        }],
        kind: quorix_plugins::TriggerKind::Query,
        raw: None,
        bucket: None,
    }];
    engine.put_monitor(None, m, None, None).expect("put");
    // Normalize the monitor through export/import so only the concurrent run update differs later.
    let baseline_state = engine.export_state();
    engine.import_state(&baseline_state).expect("normalize");
    let registry = Arc::new(PluginRegistry::new());
    registry
        .register(Arc::new(AlertingPluginRouter::new(Arc::clone(&engine))) as Arc<dyn PluginRouter>);

    let r_bg = Arc::clone(&registry);
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("rt");
    let bg = std::thread::spawn(move || {
        rt.block_on(async move {
            tokio::time::timeout(
                Duration::from_secs(5),
                r_bg.dispatch(
                    PluginRequest {
                        method: "POST".to_owned(),
                        path: "/_plugins/_alerting/monitors/m-imp/_execute".to_owned(),
                        query: BTreeMap::new(),
                        path_params: BTreeMap::new(),
                        body: Vec::new(),
                        headers: BTreeMap::new(),
                    },
                    &SecurityContext::unrestricted(),
                ),
            )
            .await
            .expect("exec timeout")
            .expect("route")
            .expect("resp")
        })
    });
    entered_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("webhook entered");

    // Simulate a follower importing a newer committed run while the webhook was in flight.
    let mut newer: serde_json::Value =
        serde_json::from_str(&engine.export_state()).expect("export json");
    newer["runs"] = serde_json::json!([{
        "id": "m-imp",
        "last_slot_ms": START + 5 * MINUTE,
        "last_run_ms": START + 5 * MINUTE,
        "last_error": null,
        "checkpoints": {}
    }]);
    engine
        .import_state(&newer.to_string())
        .expect("import newer");

    release_tx.send(()).expect("release webhook");
    let resp = bg.join().expect("join");
    assert_eq!(
        resp.status, 409,
        "stale _execute plan must return 409 after newer run was imported"
    );
    let after: serde_json::Value =
        serde_json::from_str(&engine.export_state()).expect("export after");
    let run_entry = after["runs"]
        .as_array()
        .expect("runs array")
        .iter()
        .find(|r| r["id"].as_str() == Some("m-imp"))
        .expect("m-imp run entry");
    assert_eq!(
        run_entry["last_run_ms"].as_u64(),
        Some(START + 5 * MINUTE),
        "newer imported run must survive stale commit"
    );
}

#[cfg(any(feature = "all-plugins", feature = "plugin-alerting"))]
#[test]
fn alerting_pruned_completed_alert_does_not_reject_plan() {
    use quorix_common::SecurityContext;
    const MAX_ALERTS: usize = 5_000;
    use quorix_plugins::{
        AlertingEngine, InMemoryAlertingBackend, Monitor, MonitorType, NotificationPayload,
        NotificationSink,
    };
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::mpsc;

    struct HoldFirstMaSink {
        entered: Mutex<Option<mpsc::Sender<()>>>,
        release: Mutex<mpsc::Receiver<()>>,
        ma_deliveries: AtomicUsize,
    }
    impl NotificationSink for HoldFirstMaSink {
        fn send(&self, payload: NotificationPayload) -> Result<(), String> {
            if payload.monitor_id == "ma" {
                let n = self.ma_deliveries.fetch_add(1, Ordering::SeqCst);
                if n == 0 {
                    if let Some(tx) = self.entered.lock().expect("lock").take() {
                        tx.send(()).expect("entered");
                    }
                    self.release
                        .lock()
                        .expect("lock")
                        .recv_timeout(Duration::from_secs(5))
                        .expect("release");
                }
            }
            Ok(())
        }
    }

    let clock: Arc<dyn QuorixClock> = Arc::new(SimClock::new(START));
    let backend = Arc::new(InMemoryAlertingBackend::new());
    backend.add_document(quorix_plugins::AlertDocument {
        index: "logs".to_owned(),
        id: "1".to_owned(),
        source: quorix_plugins::alerting::JsonValue::object(),
        tenant: "global".to_owned(),
        allowed_roles: Vec::new(),
    });
    let (entered_tx, entered_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    let sink = Arc::new(HoldFirstMaSink {
        entered: Mutex::new(Some(entered_tx)),
        release: Mutex::new(release_rx),
        ma_deliveries: AtomicUsize::new(0),
    });
    let engine = Arc::new(AlertingEngine::new(
        backend,
        Arc::new(InMemoryJobLockStore::new(Arc::clone(&clock))) as Arc<dyn JobLockStore>,
        NodeId::new("node-a").expect("node id"),
        clock,
        sink.clone(),
    ));
    let make_mon = |id: &str| {
        let mut m = Monitor::new(
            id,
            id,
            MonitorType::QueryLevel,
            &SecurityContext::unrestricted(),
        );
        m.indices = vec!["logs".to_owned()];
        m.triggers = vec![quorix_plugins::Trigger {
            id: "t1".to_owned(),
            name: "t1".to_owned(),
            severity: 1,
            condition: quorix_plugins::TriggerCondition::Threshold {
                metric: quorix_plugins::TriggerMetric::DocCount,
                operator: quorix_plugins::ComparisonOp::Gte,
                value: 1.0,
            },
            actions: vec![quorix_plugins::Action {
                id: "a1".to_owned(),
                name: "a1".to_owned(),
                destination_id: "d1".to_owned(),
                subject_template: "s".to_owned(),
                message_template: "m".to_owned(),
                throttle_enabled: false,
                throttle_value: 0,
                throttle_unit: "MINUTES".to_owned(),
            }],
            kind: quorix_plugins::TriggerKind::Query,
            raw: None,
            bucket: None,
        }];
        m
    };
    engine
        .put_monitor(None, make_mon("ma"), None, None)
        .expect("put ma");
    engine
        .put_monitor(None, make_mon("mb"), None, None)
        .expect("put mb");

    // Fill history to MAX_ALERTS with an oldest Completed alert belonging to `ma`.
    let mut exported: serde_json::Value =
        serde_json::from_str(&engine.export_state()).expect("export");
    let mut alerts = Vec::with_capacity(MAX_ALERTS);
    alerts.push(serde_json::json!({
        "id": "ma-pruned-old",
        "monitor_id": "ma",
        "monitor_name": "ma",
        "trigger_id": "t1",
        "trigger_name": "t1",
        "state": "COMPLETED",
        "severity": 1,
        "start_time": START - 10 * MINUTE,
        "end_time": START - 9 * MINUTE,
        "action_execution_results": []
    }));
    for i in 1..MAX_ALERTS {
        alerts.push(serde_json::json!({
            "id": format!("other-{i}"),
            "monitor_id": "other",
            "monitor_name": "other",
            "trigger_id": "t1",
            "trigger_name": "t1",
            "state": "COMPLETED",
            "severity": 1,
            "start_time": START - 8 * MINUTE + i as u64,
            "end_time": START - 7 * MINUTE + i as u64,
            "action_execution_results": []
        }));
    }
    exported["alerts"] = serde_json::Value::Array(alerts);
    engine.import_state(&exported.to_string()).expect("import");

    let e_a = Arc::clone(&engine);
    let ta = std::thread::spawn(move || e_a.run_scheduled_monitor("ma", START + MINUTE));
    entered_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("ma webhook entered");

    // While ma's webhook is open, mb commits a new alert and prunes ma-pruned-old at MAX_ALERTS.
    assert!(engine.run_scheduled_monitor("mb", START + MINUTE).is_some());
    assert!(
        !engine
            .list_monitor_alerts(Some("ma"), None)
            .iter()
            .any(|a| a.id == "ma-pruned-old"),
        "mb commit should have pruned ma-pruned-old"
    );

    release_tx.send(()).expect("release ma webhook");
    assert!(
        ta.join().expect("join").is_some(),
        "ma plan must still commit after another monitor pruned a completed alert"
    );
    assert_eq!(sink.ma_deliveries.load(Ordering::SeqCst), 1);
    let ma_alerts = engine.list_monitor_alerts(Some("ma"), None);
    assert_eq!(ma_alerts.len(), 1, "pruned completed alert must stay gone");
    assert_ne!(ma_alerts[0].id, "ma-pruned-old");
    assert_eq!(ma_alerts[0].state, quorix_plugins::AlertState::Active);
}

#[test]
fn sm_retention_ignores_foreign_prefix_snapshots() {
    struct MetaHost {
        snapshots: Mutex<Vec<SmSnapshotInfo>>,
        created_meta: Mutex<Vec<Option<String>>>,
    }
    impl SmHost for MetaHost {
        fn create_snapshot(
            &self,
            _repo: &str,
            name: &str,
            _idx: &str,
            _g: bool,
            meta: Option<&str>,
        ) -> Result<(), String> {
            self.created_meta
                .lock()
                .expect("lock")
                .push(meta.map(str::to_owned));
            let sm_policy = meta.and_then(|raw| {
                serde_json::from_str::<serde_json::Value>(raw)
                    .ok()
                    .and_then(|v| v.get("sm_policy")?.as_str().map(str::to_owned))
            });
            self.snapshots.lock().expect("lock").push(SmSnapshotInfo {
                name: name.to_owned(),
                start_ms: START,
                state: SnapshotState::Success,
                sm_policy,
            });
            Ok(())
        }
        fn list_snapshots(&self, _repo: &str) -> Result<Vec<SmSnapshotInfo>, String> {
            Ok(self.snapshots.lock().expect("lock").clone())
        }
        fn delete_snapshots(&self, _repo: &str, names: &[String]) -> Result<(), String> {
            self.snapshots
                .lock()
                .expect("lock")
                .retain(|s| !names.contains(&s.name));
            Ok(())
        }
        fn zone_offset_ms(&self, _zone: &str, _epoch_ms: u64) -> Option<i64> {
            Some(0)
        }
    }

    let clock: Arc<dyn QuorixClock> = Arc::new(SimClock::new(START));
    let engine = SmEngine::new(
        Arc::clone(&clock),
        Arc::new(InMemoryJobLockStore::new(Arc::clone(&clock))) as Arc<dyn JobLockStore>,
        NodeId::new("node-a").expect("node id"),
    );
    let body = br#"{"creation":{"schedule":{"cron":{"expression":"0 0 1 1 *","timezone":"UTC"}}},
        "deletion":{"schedule":{"cron":{"expression":"0 * * * *","timezone":"UTC"}},
                    "condition":{"max_count":1,"min_count":1}},
        "snapshot_config":{"repository":"repo","indices":"m-*"}}"#;
    engine
        .create_policy(SmPolicy::from_json("daily", body, START).expect("daily"))
        .expect("create daily");
    engine
        .create_policy(SmPolicy::from_json("daily-prod", body, START).expect("daily-prod"))
        .expect("create daily-prod");
    // Record a non-matching legacy snapshot in daily's stored history.
    let mut exported: serde_json::Value =
        serde_json::from_str(&engine.export_state()).expect("export");
    for item in exported["policies"].as_array_mut().expect("policies") {
        if item["name"] == "daily" {
            item["history"] = serde_json::json!([["legacy-in-history", START - 7 * 3_600_000]]);
        }
    }
    engine
        .import_state(&exported.to_string())
        .expect("reimport");

    let snap = |name: &str, start_ms: u64, sm_policy: Option<&str>| SmSnapshotInfo {
        name: name.to_owned(),
        start_ms,
        state: SnapshotState::Success,
        sm_policy: sm_policy.map(str::to_owned),
    };
    let host = MetaHost {
        snapshots: Mutex::new(vec![
            snap("legacy-in-history", START - 7 * 3_600_000, None),
            snap("daily-before-upgrade", START - 6 * 3_600_000, None),
            snap(
                "daily-2026-12-28t00:00:00-old00001",
                START - 5 * 3_600_000,
                None,
            ),
            snap(
                "daily-2026-12-28t01:00:00-short",
                START - 4 * 3_600_000,
                None,
            ),
            snap(
                "daily-2026-12-28t02:00:00-old00002",
                START - 3 * 3_600_000,
                None,
            ),
            snap(
                "daily-prod-2026-12-28t03:00:00-abcdefgh",
                START - 2 * 3_600_000,
                None,
            ),
            // Foreign metadata overrides matching snapshot name.
            snap(
                "daily-2026-12-28t04:00:00-foreign1",
                START - 3_600_000,
                Some("other"),
            ),
        ]),
        created_meta: Mutex::new(Vec::new()),
    };
    let first_hour = 1_700_002_800_000;
    assert_eq!(engine.run_due(START, &host).fired, 0);
    assert!(engine.run_due(first_hour, &host).fired >= 1);

    let kept: Vec<String> = host
        .snapshots
        .lock()
        .expect("lock")
        .iter()
        .map(|s| s.name.clone())
        .collect();
    assert!(kept.iter().any(|n| n == "daily-before-upgrade"), "{kept:?}");
    assert!(
        kept.iter().any(|n| n == "daily-2026-12-28t01:00:00-short"),
        "{kept:?}"
    );
    assert!(
        kept.iter()
            .any(|n| n == "daily-prod-2026-12-28t03:00:00-abcdefgh"),
        "{kept:?}"
    );
    assert!(
        kept.iter()
            .any(|n| n == "daily-2026-12-28t04:00:00-foreign1"),
        "{kept:?}"
    );
    assert!(
        kept.iter()
            .any(|n| n == "daily-2026-12-28t02:00:00-old00002"),
        "min_count=1 with newer foreign snapshot must keep our last snapshot: {kept:?}"
    );
    assert!(
        !kept.iter().any(|n| n == "legacy-in-history"),
        "older snapshot listed in policy history must be pruned: {kept:?}"
    );
    assert!(
        !kept
            .iter()
            .any(|n| n == "daily-2026-12-28t00:00:00-old00001"),
        "older legacy snapshot strictly matching date_format+suffix must be pruned: {kept:?}"
    );

    // Policy creation metadata preserves user keys while overriding sm_policy,
    // and survives export_state / import_state.
    let meta_body =
        br#"{"creation":{"schedule":{"cron":{"expression":"0 * * * *","timezone":"UTC"}}},
        "snapshot_config":{"repository":"repo","indices":"m-*","date_format":"yyyy-MM-dd",
            "metadata":{"env":"prod","sm_policy":"spoofed"}}}"#;
    engine
        .create_policy(SmPolicy::from_json("meta", meta_body, START).expect("meta"))
        .expect("create meta");
    let reloaded = SmEngine::new(
        Arc::clone(&clock),
        Arc::new(InMemoryJobLockStore::new(Arc::clone(&clock))) as Arc<dyn JobLockStore>,
        NodeId::new("node-b").expect("node id"),
    );
    reloaded
        .import_state(&engine.export_state())
        .expect("import meta");
    host.created_meta.lock().expect("lock").clear();
    assert_eq!(reloaded.run_due(START, &host).fired, 0);
    assert_eq!(reloaded.run_due(first_hour, &host).fired, 1);
    let raw_meta = host
        .created_meta
        .lock()
        .expect("lock")
        .pop()
        .flatten()
        .expect("metadata passed");
    let parsed_meta: serde_json::Value = serde_json::from_str(&raw_meta).expect("meta json");
    assert_eq!(parsed_meta["env"], "prod");
    assert_eq!(parsed_meta["sm_policy"], "meta");
}

#[test]
fn sm_pending_name_recovery_time_limit_and_partial_delete() {
    struct MockHost {
        snaps: Mutex<Vec<SmSnapshotInfo>>,
        created: Mutex<Vec<String>>,
        deleted: Mutex<Vec<String>>,
        list_err: Mutex<Option<String>>,
        fail_delete_removing: Mutex<Option<Vec<String>>>,
    }
    impl SmHost for MockHost {
        fn create_snapshot(
            &self,
            _r: &str,
            n: &str,
            _i: &str,
            _g: bool,
            _m: Option<&str>,
        ) -> Result<(), String> {
            self.created.lock().expect("lock").push(n.to_owned());
            self.snaps.lock().expect("lock").push(SmSnapshotInfo {
                name: n.to_owned(),
                start_ms: START,
                state: SnapshotState::Success,
                sm_policy: Some("ps".to_owned()),
            });
            Ok(())
        }
        fn get_snapshot(&self, _r: &str, name: &str) -> Result<Option<SmSnapshotInfo>, String> {
            Ok(self
                .snaps
                .lock()
                .expect("lock")
                .iter()
                .find(|s| s.name == name)
                .cloned())
        }
        fn list_snapshots(&self, _r: &str) -> Result<Vec<SmSnapshotInfo>, String> {
            if let Some(err) = self.list_err.lock().expect("lock").clone() {
                return Err(err);
            }
            Ok(self.snaps.lock().expect("lock").clone())
        }
        fn delete_snapshots(&self, _r: &str, names: &[String]) -> Result<(), String> {
            self.deleted
                .lock()
                .expect("lock")
                .extend(names.iter().cloned());
            if let Some(rem) = self.fail_delete_removing.lock().expect("lock").take() {
                self.snaps
                    .lock()
                    .expect("lock")
                    .retain(|s| !rem.contains(&s.name));
                return Err("partial delete failure".to_owned());
            }
            self.snaps
                .lock()
                .expect("lock")
                .retain(|s| !names.contains(&s.name));
            Ok(())
        }
        fn zone_offset_ms(&self, _z: &str, _t: u64) -> Option<i64> {
            Some(0)
        }
    }

    let snap =
        |name: &str, start_ms: u64, state: SnapshotState, owner: Option<&str>| SmSnapshotInfo {
            name: name.to_owned(),
            start_ms,
            state,
            sm_policy: owner.map(str::to_owned),
        };
    let clock: Arc<dyn QuorixClock> = Arc::new(SimClock::new(START));
    let engine = SmEngine::new(
        Arc::clone(&clock),
        Arc::new(InMemoryJobLockStore::new(Arc::clone(&clock))) as Arc<dyn JobLockStore>,
        NodeId::new("node-a").expect("node id"),
    );
    let body = br#"{"creation":{"time_limit":"5m","schedule":{"cron":{"expression":"0 0 1 1 *","timezone":"UTC"}}},
        "deletion":{"schedule":{"cron":{"expression":"0 * * * *","timezone":"UTC"}},
                    "condition":{"max_count":1,"min_count":1}},
        "snapshot_config":{"repository":"repo","indices":"m-*"}}"#;
    engine
        .create_policy(SmPolicy::from_json("ps", body, START).expect("policy"))
        .expect("create");

    // 1) 1.1.1 state without pending_name loads; idle export omits pending_name.
    let exported = engine.export_state();
    assert!(!exported.contains("\"pending_name\""));
    let mut base: serde_json::Value = serde_json::from_str(&exported).unwrap();
    let trigger = 1_700_006_400_000u64;
    base["policies"][0]["rt"]["creation"]["trigger_ms"] = serde_json::json!(trigger);
    base["policies"][0]["rt"]["deletion"]["trigger_ms"] = serde_json::json!(trigger);

    // 2) Targeted lookup adopts Partial even when list_snapshots fails on corrupt foreign manifest.
    let mut s = base.clone();
    s["policies"][0]["rt"]["creation"]["pending_name"] = serde_json::json!("ps-part");
    engine.import_state(&s.to_string()).unwrap();
    let host = MockHost {
        snaps: Mutex::new(vec![snap(
            "ps-part",
            trigger,
            SnapshotState::InProgress,
            Some("ps"),
        )]),
        created: Mutex::new(Vec::new()),
        deleted: Mutex::new(Vec::new()),
        list_err: Mutex::new(Some("corrupt foreign manifest".to_owned())),
        fail_delete_removing: Mutex::new(None),
    };
    engine.run_due(trigger + MINUTE, &host);
    assert!(host.created.lock().expect("lock").is_empty());
    host.snaps.lock().expect("lock")[0].state = SnapshotState::Partial;
    engine.run_due(trigger + 2 * MINUTE, &host);
    assert!(host.created.lock().expect("lock").is_empty());
    let done: serde_json::Value = serde_json::from_str(&engine.export_state()).unwrap();
    assert_eq!(
        done["policies"][0]["rt"]["creation"]["latest"]["status"],
        "PARTIAL"
    );
    assert!(
        done["policies"][0]["rt"]["creation"]
            .get("pending_name")
            .is_none()
    );

    // 3) Failed manifest is terminal for the trigger: no second snapshot name is created.
    let mut s = base.clone();
    s["policies"][0]["rt"]["creation"]["pending_name"] = serde_json::json!("ps-failed");
    engine.import_state(&s.to_string()).unwrap();
    *host.snaps.lock().expect("lock") = vec![snap(
        "ps-failed",
        trigger,
        SnapshotState::Failed,
        Some("ps"),
    )];
    engine.run_due(trigger + MINUTE, &host);
    assert!(host.created.lock().expect("lock").is_empty());
    let failed: serde_json::Value = serde_json::from_str(&engine.export_state()).unwrap();
    assert_eq!(
        failed["policies"][0]["rt"]["creation"]["latest"]["status"],
        "FAILED"
    );
    assert!(
        failed["policies"][0]["rt"]["creation"]
            .get("pending_name")
            .is_none()
    );
    assert!(
        failed["policies"][0]["rt"]["creation"]["trigger_ms"]
            .as_u64()
            .unwrap()
            > trigger
    );

    // 4) Foreign sm_policy on claimed name is rejected, not adopted.
    let mut s = base.clone();
    s["policies"][0]["rt"]["creation"]["pending_name"] = serde_json::json!("ps-stolen");
    engine.import_state(&s.to_string()).unwrap();
    *host.snaps.lock().expect("lock") = vec![snap(
        "ps-stolen",
        trigger,
        SnapshotState::Success,
        Some("other"),
    )];
    engine.run_due(trigger, &host);
    let rej: serde_json::Value = serde_json::from_str(&engine.export_state()).unwrap();
    assert_eq!(
        rej["policies"][0]["rt"]["creation"]["latest"]["status"],
        "FAILED"
    );
    assert!(rej["policies"][0]["history"].as_array().unwrap().is_empty());

    // 5) Missing claimed name retries with the EXACT same name.
    let mut s = base.clone();
    s["policies"][0]["rt"]["creation"]["pending_name"] = serde_json::json!("ps-retry");
    engine.import_state(&s.to_string()).unwrap();
    host.snaps.lock().expect("lock").clear();
    engine.run_due(trigger, &host);
    assert_eq!(*host.created.lock().expect("lock"), vec!["ps-retry"]);

    // 6) InProgress exceeds creation.time_limit -> TIME_LIMIT_EXCEEDED and clears pending_name.
    let mut s = base.clone();
    s["policies"][0]["rt"]["creation"]["pending_name"] = serde_json::json!("ps-slow");
    engine.import_state(&s.to_string()).unwrap();
    *host.snaps.lock().expect("lock") = vec![snap(
        "ps-slow",
        trigger,
        SnapshotState::InProgress,
        Some("ps"),
    )];
    engine.run_due(trigger + 6 * MINUTE, &host);
    let to: serde_json::Value = serde_json::from_str(&engine.export_state()).unwrap();
    assert_eq!(
        to["policies"][0]["rt"]["creation"]["latest"]["status"],
        "TIME_LIMIT_EXCEEDED"
    );
    assert!(
        to["policies"][0]["rt"]["creation"]
            .get("pending_name")
            .is_none()
    );

    // 7) Without creation.time_limit, default 24h upper bound prevents standing still forever.
    let no_limit =
        br#"{"creation":{"schedule":{"cron":{"expression":"0 0 1 1 *","timezone":"UTC"}}},
        "snapshot_config":{"repository":"repo","indices":"m-*"}}"#;
    engine
        .create_policy(SmPolicy::from_json("pn", no_limit, START).expect("pn"))
        .expect("create pn");
    let mut ns: serde_json::Value = serde_json::from_str(&engine.export_state()).unwrap();
    for p in ns["policies"].as_array_mut().unwrap() {
        if p["name"] == "pn" {
            p["rt"]["creation"]["trigger_ms"] = serde_json::json!(trigger);
            p["rt"]["creation"]["pending_name"] = serde_json::json!("pn-stuck");
        }
    }
    engine.import_state(&ns.to_string()).unwrap();
    *host.snaps.lock().expect("lock") = vec![snap(
        "pn-stuck",
        trigger,
        SnapshotState::InProgress,
        Some("pn"),
    )];
    engine.run_due(trigger + 23 * 3_600_000, &host);
    let wait23: serde_json::Value = serde_json::from_str(&engine.export_state()).unwrap();
    let pn23 = wait23["policies"]
        .as_array()
        .unwrap()
        .iter()
        .find(|p| p["name"] == "pn")
        .unwrap();
    assert_eq!(pn23["rt"]["creation"]["pending_name"], "pn-stuck");
    engine.run_due(trigger + 24 * 3_600_000, &host);
    let stop24: serde_json::Value = serde_json::from_str(&engine.export_state()).unwrap();
    let pn24 = stop24["policies"]
        .as_array()
        .unwrap()
        .iter()
        .find(|p| p["name"] == "pn")
        .unwrap();
    assert_eq!(
        pn24["rt"]["creation"]["latest"]["status"],
        "TIME_LIMIT_EXCEEDED"
    );
    assert!(pn24["rt"]["creation"].get("pending_name").is_none());

    // 8) Policy update clears pending_name and schedules strictly after the change.
    let mut s = base.clone();
    s["policies"][0]["rt"]["creation"]["pending_name"] = serde_json::json!("ps-drop");
    engine.import_state(&s.to_string()).unwrap();
    let cur = engine.get_policy("ps").unwrap();
    engine
        .put_policy_checked(cur.clone(), cur.seq_no, cur.primary_term)
        .unwrap();
    host.created.lock().expect("lock").clear();
    let after_upd = trigger + 10_000;
    engine.run_due(after_upd, &host);
    assert!(host.created.lock().expect("lock").is_empty());
    let fresh: serde_json::Value = serde_json::from_str(&engine.export_state()).unwrap();
    assert!(
        fresh["policies"][0]["rt"]["creation"]
            .get("pending_name")
            .is_none()
    );
    assert!(
        fresh["policies"][0]["rt"]["creation"]["trigger_ms"]
            .as_u64()
            .unwrap()
            > after_upd
    );

    // 9) Deletion has no claim; partial failure relists, prunes history, and counts confirmed deletes.
    let mut s = base;
    s["policies"][0]["history"] = serde_json::json!([
        ["ps-a", trigger - 30_000],
        ["ps-b", trigger - 20_000],
        ["ps-c", trigger - 10_000]
    ]);
    s["policies"][0]["rt"]["creation"]["trigger_ms"] = serde_json::json!(trigger + 86_400_000);
    engine.import_state(&s.to_string()).unwrap();
    *host.list_err.lock().expect("lock") = None;
    *host.snaps.lock().expect("lock") = vec![
        snap("ps-a", trigger - 30_000, SnapshotState::Success, Some("ps")),
        snap("ps-b", trigger - 20_000, SnapshotState::Success, Some("ps")),
        snap("ps-c", trigger - 10_000, SnapshotState::Success, Some("ps")),
    ];
    *host.fail_delete_removing.lock().expect("lock") = Some(vec!["ps-a".to_owned()]);
    engine.run_due(trigger, &host);
    let del_after: serde_json::Value = serde_json::from_str(&engine.export_state()).unwrap();
    assert_eq!(del_after["policies"][0]["deleted_count"], 1);
    assert_eq!(
        del_after["policies"][0]["history"]
            .as_array()
            .unwrap()
            .len(),
        2
    );
    assert!(
        del_after["policies"][0]["rt"]["deletion"]
            .get("pending_name")
            .is_none()
    );
}
