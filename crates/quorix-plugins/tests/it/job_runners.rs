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
    SmPolicy, SmSnapshotInfo, cron_next_after_ms, parse_json, parse_policy_json,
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
    fn create_snapshot(&self, _repo: &str, name: &str, _idx: &str, _g: bool) -> Result<(), String> {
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
                in_progress: false,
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
