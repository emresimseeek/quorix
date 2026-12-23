//! The user who attaches or owns a policy is the user whose rights the actions of the job run
//! with: the backend sees that user while an action runs, and nobody else.

#![cfg(feature = "plugin-ism")]
#![deny(unsafe_code)]

use std::collections::BTreeSet;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use quorix_common::{NodeId, Principal, QuorixClock, SecurityContext, SimClock, Tenant};
use quorix_plugins::scheduler::{InMemoryJobLockStore, JobLockStore};
use quorix_plugins::{
    ChangePolicyRequest, InMemoryIsmCluster, IndexMetrics, IsmClusterBackend, IsmEngine,
    IsmRunSettings, JobUser, RolloverCasConflict, RolloverOutcome, acting_user, parse_policy_json,
};

const START: u64 = 1_700_000_000_000;
const MINUTE: u64 = 60_000;

/// An in-memory cluster that remembers who acted on an index and refuses some users some indices.
struct Gate {
    inner: InMemoryIsmCluster,
    denied: BTreeSet<String>,
    seen: Mutex<Vec<String>>,
}

impl Gate {
    fn key(user: &str, index: &str) -> String {
        format!("{user}:{index}")
    }

    fn seen(&self) -> Vec<String> {
        self.seen.lock().expect("seen").clone()
    }
}

impl IsmClusterBackend for Gate {
    fn metrics(&self, index: &str) -> Option<IndexMetrics> {
        self.inner.metrics(index)
    }

    fn rollover_with_cas(
        &self,
        alias_or_index: &str,
        expected: u64,
    ) -> Result<RolloverOutcome, RolloverCasConflict> {
        self.inner.rollover_with_cas(alias_or_index, expected)
    }

    fn list_indices(&self) -> Vec<String> {
        self.inner.list_indices()
    }

    fn set_read_only(&self, index: &str, read_only: bool) -> Result<(), String> {
        let who = acting_user().map_or_else(|| "-".to_owned(), |user| user.name.clone());
        self.seen.lock().expect("seen").push(Self::key(&who, index));
        self.inner.set_read_only(index, read_only)
    }

    fn may_manage(&self, sec: &SecurityContext, index: &str) -> bool {
        !self
            .denied
            .contains(&Self::key(&sec.principal.username, index))
    }

    fn user_may_manage(&self, user: &JobUser, index: &str) -> bool {
        !self.denied.contains(&Self::key(&user.name, index))
    }
}

fn user(name: &str) -> SecurityContext {
    SecurityContext::new(Principal::new(name), Tenant::Global, 0)
}

fn engine_with(denied: &[&str], indices: &[&str]) -> (Arc<IsmEngine>, Arc<Gate>) {
    let clock: Arc<dyn QuorixClock> = Arc::new(SimClock::new(START));
    let inner = InMemoryIsmCluster::new(Arc::clone(&clock));
    for index in indices {
        assert!(inner.create_index(index));
    }
    let gate = Arc::new(Gate {
        inner,
        denied: denied.iter().map(|key| (*key).to_owned()).collect(),
        seen: Mutex::new(Vec::new()),
    });
    let engine = Arc::new(IsmEngine::new(
        Arc::clone(&gate) as Arc<dyn IsmClusterBackend>,
        Arc::new(InMemoryJobLockStore::new(Arc::clone(&clock))) as Arc<dyn JobLockStore>,
        NodeId::new("node-a").expect("node id"),
        clock,
    ));
    engine.enable_native_runner();
    (engine, gate)
}

fn read_only_policy(templates: &str) -> quorix_plugins::IsmPolicy {
    let body = format!(
        r#"{{"policy":{{"description":"d","default_state":"hot","states":[
          {{"name":"hot","actions":[{{"read_only":{{}}}}],"transitions":[]}}],
          "ism_template":{templates}}}}}"#
    );
    parse_policy_json(body.as_bytes(), Some("p"), START).expect("policy")
}

fn run_rounds(engine: &IsmEngine, first: u64, last: u64) {
    let settings = IsmRunSettings {
        enabled: true,
        job_interval_ms: MINUTE,
        jitter: 0.0,
    };
    for minute in first..=last {
        engine.run_due_at(
            START + minute * MINUTE,
            &settings,
            100,
            Duration::from_secs(5),
            &|| {},
        );
    }
}

#[test]
fn the_actions_of_a_job_run_as_the_user_who_attached_the_policy() {
    let (engine, gate) = engine_with(&[], &["idx"]);
    engine
        .put_policy("p", read_only_policy("[]"), None, None)
        .expect("put policy");
    let result = engine.attach_policy_as(&["idx".to_owned()], "p", Some(&user("ann")));
    assert_eq!(result.updated_indices, 1);
    run_rounds(&engine, 0, 3);
    assert_eq!(gate.seen(), vec!["ann:idx".to_owned()]);
}

#[test]
fn a_definition_without_a_user_runs_without_one() {
    let (engine, gate) = engine_with(&[], &["idx"]);
    engine
        .put_policy("p", read_only_policy("[]"), None, None)
        .expect("put policy");
    let result = engine.attach_policy(&["idx".to_owned()], "p");
    assert_eq!(result.updated_indices, 1);
    run_rounds(&engine, 0, 3);
    assert_eq!(gate.seen(), vec!["-:idx".to_owned()]);
}

#[test]
fn change_policy_hands_the_job_to_the_user_who_asks() {
    let (engine, gate) = engine_with(&[], &["idx"]);
    engine
        .put_policy("p", read_only_policy("[]"), None, None)
        .expect("put policy");
    let _ = engine.attach_policy_as(&["idx".to_owned()], "p", Some(&user("ann")));
    let request = ChangePolicyRequest {
        policy_id: "p".to_owned(),
        state: None,
        include: Vec::new(),
        immediate: false,
    };
    let changed = engine.change_policy_as(&["idx".to_owned()], &request, Some(&user("bob")));
    assert_eq!(changed.updated_indices, 1);
    run_rounds(&engine, 0, 3);
    assert_eq!(gate.seen(), vec!["bob:idx".to_owned()]);
}

#[test]
fn a_requester_attaches_only_the_indices_he_may_manage() {
    let (engine, _gate) = engine_with(&["ann:secret"], &["open", "secret"]);
    engine
        .put_policy("p", read_only_policy("[]"), None, None)
        .expect("put policy");
    let result = engine.attach_policy_as(
        &["open".to_owned(), "secret".to_owned()],
        "p",
        Some(&user("ann")),
    );
    assert_eq!(result.updated_indices, 1);
    assert!(!result.failures);
    assert_eq!(engine.managed_index_count(), 1);
}

#[test]
fn a_template_skips_a_policy_whose_user_may_not_manage_the_index() {
    let (engine, gate) = engine_with(&["ann:auto-secret"], &[]);
    let templates = r#"[{"index_patterns":["auto-*"],"priority":1}]"#;
    engine
        .put_policy_as(
            "p",
            read_only_policy(templates),
            None,
            None,
            JobUser::of(&user("ann")),
        )
        .expect("put policy");
    // The indices appear after the policy was written.
    assert!(gate.inner.create_index("auto-open"));
    assert!(gate.inner.create_index("auto-secret"));
    run_rounds(&engine, 0, 3);
    assert_eq!(engine.managed_index_count(), 1);
    assert_eq!(gate.seen(), vec!["ann:auto-open".to_owned()]);
}

#[test]
fn the_user_survives_a_restart() {
    let (engine, _gate) = engine_with(&[], &["idx"]);
    engine
        .put_policy_as(
            "p",
            read_only_policy("[]"),
            None,
            None,
            JobUser::of(&user("ann")),
        )
        .expect("put policy");
    let _ = engine.attach_policy_as(&["idx".to_owned()], "p", Some(&user("bob")));
    let saved = engine.export_state();

    let (restarted, gate) = engine_with(&[], &["idx"]);
    restarted.import_state(&saved).expect("import");
    run_rounds(&restarted, 0, 3);
    assert_eq!(gate.seen(), vec!["bob:idx".to_owned()]);
}
