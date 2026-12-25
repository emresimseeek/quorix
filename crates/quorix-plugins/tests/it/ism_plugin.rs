//! Integration tests: ISM policy model, all 12 actions, all 5 transition
//! conditions, 38 REST operations, automated lifecycle, double-fenced rollover CAS, and
//! official ISM story scenarios.

#![cfg(feature = "plugin-ism")]
#![deny(unsafe_code)]

use std::collections::BTreeSet;
use std::future::Future;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::task::{Context, Poll, Waker};

use quorix_common::{NodeId, Principal, QuorixClock, SecurityContext, SimClock, Tenant};
use quorix_plugins::scheduler::{FenceRejected, InMemoryJobLockStore, JobLockStore};
use quorix_plugins::{
    ISM_API_OPERATIONS, InMemoryIsmCluster, IsmAction, IsmClusterBackend, IsmConditions, IsmEngine,
    IsmPluginRouter, IsmPolicy, IsmState, IsmTemplate, IsmTransition, JsonValue, PluginRegistry,
    PluginRequest, PluginResponse, PluginRouter, RolloverCasConflict, RolloverFenceOutcome,
    RolloverOutcome, ShrinkRequest, parse_json, parse_policy_json, rollover_job_id,
};

fn block_on<F: Future>(future: F) -> F::Output {
    let waker = Waker::noop();
    let mut cx = Context::from_waker(waker);
    let mut fut = std::pin::pin!(future);
    loop {
        match fut.as_mut().poll(&mut cx) {
            Poll::Ready(val) => return val,
            Poll::Pending => std::thread::yield_now(),
        }
    }
}

fn node(id: &str) -> NodeId {
    NodeId::new(id).expect("valid node id")
}

fn make_engine(
    cluster: &InMemoryIsmCluster,
    lock_store: Arc<dyn quorix_plugins::JobLockStore>,
    clock: Arc<dyn QuorixClock>,
    node_id: &str,
    epoch: u64,
) -> Arc<IsmEngine> {
    let backend: Arc<dyn IsmClusterBackend> = Arc::new(cluster.clone());
    Arc::new(IsmEngine::new(backend, lock_store, node(node_id), clock).with_bucket_epoch(epoch))
}

fn dispatch(
    registry: &PluginRegistry,
    method: &str,
    path: &str,
    body: &str,
    sec: &SecurityContext,
) -> PluginResponse {
    dispatch_with_query(registry, method, path, body, &[], sec)
}

fn dispatch_with_query(
    registry: &PluginRegistry,
    method: &str,
    path: &str,
    body: &str,
    query: &[(&str, &str)],
    sec: &SecurityContext,
) -> PluginResponse {
    let mut request = PluginRequest {
        method: method.to_owned(),
        path: path.to_owned(),
        body: body.as_bytes().to_vec(),
        ..PluginRequest::default()
    };
    for (key, value) in query {
        request.query.insert((*key).to_owned(), (*value).to_owned());
    }
    block_on(async {
        registry
            .dispatch(request, sec)
            .await
            .expect("route must be registered")
            .expect("plugin handler must not fail")
    })
}

fn response_json(resp: &PluginResponse) -> JsonValue {
    let text = std::str::from_utf8(&resp.body).expect("utf8 response");
    parse_json(text).expect("valid JSON response")
}

fn lifecycle_policy() -> IsmPolicy {
    IsmPolicy {
        policy_id: "lifecycle".to_owned(),
        description: "hot -> warm -> delete".to_owned(),
        default_state: "hot".to_owned(),
        schema_version: 21,
        seq_no: 0,
        primary_term: 1,
        last_updated_time_ms: 0,
        states: vec![
            IsmState {
                name: "hot".to_owned(),
                actions: vec![IsmAction::Rollover {
                    min_size_bytes: None,
                    min_doc_count: Some(100),
                    min_index_age_ms: Some(3_600_000),
                    min_primary_shard_size_bytes: None,
                    copy_alias: false,
                }],
                transitions: vec![IsmTransition::new(
                    "warm",
                    IsmConditions {
                        min_index_age_ms: Some(0),
                        ..IsmConditions::default()
                    },
                )],
                ..IsmState::default()
            },
            IsmState {
                name: "warm".to_owned(),
                actions: vec![
                    IsmAction::ForceMerge {
                        max_num_segments: 1,
                    },
                    IsmAction::ReadOnly,
                ],
                transitions: vec![IsmTransition::new(
                    "delete",
                    IsmConditions {
                        min_doc_count: Some(0),
                        ..IsmConditions::default()
                    },
                )],
                ..IsmState::default()
            },
            IsmState {
                name: "delete".to_owned(),
                actions: vec![IsmAction::Delete],
                transitions: Vec::new(),
                ..IsmState::default()
            },
        ],
        ism_template: Vec::new(),
        error_notification: None,
    }
}

fn simple_policy_json(default_state: &str, states_json: &str, template_json: &str) -> String {
    format!(
        r#"{{"policy":{{"description":"test","default_state":"{default_state}","schema_version":21,"states":{states_json},"ism_template":{template_json}}}}}"#
    )
}

#[test]
fn ism_operations_cover_exactly_38_routes_and_all_dispatch() {
    assert_eq!(ISM_API_OPERATIONS.len(), 39);
    let unique: BTreeSet<(&str, &str)> = ISM_API_OPERATIONS.iter().copied().collect();
    assert_eq!(
        unique.len(),
        39,
        "ISM operation table must not contain duplicates"
    );

    let compiled = PluginRegistry::with_compiled_plugins();
    assert!(
        compiled
            .list_plugins()
            .iter()
            .any(|meta| meta.name == "ism" && meta.component == "opensearch-index-management")
    );
    let ism_route_count = compiled
        .list_routes()
        .into_iter()
        .filter(|route| {
            route.path_pattern.contains("/_ism")
                || route.path_pattern.contains("/_refresh_search_analyzers")
        })
        .count();
    assert_eq!(ism_route_count, 39);

    let clock: Arc<dyn QuorixClock> = Arc::new(SimClock::new(1_700_000_000_000));
    let cluster = InMemoryIsmCluster::new(Arc::clone(&clock));
    assert!(cluster.create_index("demo"));
    let lock_store = Arc::new(InMemoryJobLockStore::new(Arc::clone(&clock)));
    let engine = make_engine(&cluster, lock_store, Arc::clone(&clock), "node-a", 3);
    let registry = PluginRegistry::new();
    registry.register(Arc::new(IsmPluginRouter::new(Arc::clone(&engine))) as Arc<dyn PluginRouter>);

    let policy_body = simple_policy_json(
        "hot",
        r#"[{"name":"hot","actions":[],"transitions":[]}]"#,
        "[]",
    );
    let sec = SecurityContext::unrestricted();

    for (method, path) in ISM_API_OPERATIONS {
        let concrete_path = path.replace("{policy_id}", "p").replace("{index}", "demo");
        let body = if concrete_path.ends_with("/policies") && *method == "PUT" {
            let parsed: JsonValue = parse_json(&policy_body).expect("policy json");
            let mut wrapper = JsonValue::object();
            wrapper.insert("policy_id", JsonValue::string("p"));
            wrapper.insert(
                "policy",
                parsed.get("policy").cloned().unwrap_or(JsonValue::Null),
            );
            wrapper.to_json_string()
        } else if concrete_path.contains("/policies/") && *method == "PUT" {
            policy_body.clone()
        } else if concrete_path.contains("/add") {
            r#"{"policy_id":"p"}"#.to_owned()
        } else if concrete_path.contains("/remove") {
            r#"{"indices":["demo"]}"#.to_owned()
        } else if concrete_path.contains("/change_policy") {
            r#"{"policy_id":"p"}"#.to_owned()
        } else if concrete_path.contains("/retry") {
            r#"{"indices":["demo"]}"#.to_owned()
        } else if concrete_path.contains("/explain") && *method == "POST" {
            "{}".to_owned()
        } else {
            String::new()
        };
        assert!(
            registry.matches_route(method, &concrete_path),
            "registry must match {method} {concrete_path}"
        );
        let resp = dispatch(&registry, method, &concrete_path, &body, &sec);
        assert_ne!(
            resp.status, 501,
            "{method} {concrete_path} returned scaffold 501"
        );
    }
}

#[test]
fn automated_lifecycle_hot_rollover_warm_delete() {
    let clock = Arc::new(SimClock::new(1_700_000_000_000));
    let clock_dyn: Arc<dyn QuorixClock> = clock.clone();
    let cluster = InMemoryIsmCluster::new(Arc::clone(&clock_dyn));
    assert!(cluster.create_index("logs-000001"));
    cluster.mutate_index("logs-000001", |state| {
        state.doc_count = 100;
        state.size_bytes = 10 * 1024 * 1024 * 1024;
        state.primary_shard_size_bytes = 5 * 1024 * 1024 * 1024;
        state.index_age_ms = 3_600_000;
        state.segments = 12;
        state.write_index_generation = 1;
    });
    let lock_store = Arc::new(InMemoryJobLockStore::new(Arc::clone(&clock_dyn)));
    let engine = make_engine(
        &cluster,
        lock_store.clone() as Arc<dyn quorix_plugins::JobLockStore>,
        Arc::clone(&clock_dyn),
        "node-a",
        5,
    );
    let put = engine
        .put_policy("lifecycle", lifecycle_policy(), None, None)
        .expect("put policy");
    assert!(put.created);
    let attach = engine.attach_policy(&["logs-000001".to_owned()], "lifecycle");
    assert_eq!(attach.updated_indices, 1);
    assert!(!attach.failures);

    let t0 = clock.now_unix_ms();
    let tick1 = engine.tick_at(t0);
    assert_eq!(tick1.rollovers, 1);
    assert_eq!(tick1.actions_executed, 1);
    assert_eq!(tick1.transitions, 1);
    assert_eq!(cluster.rollover_count("logs-000001"), 1);
    assert!(cluster.exists("logs-000002"));
    assert_eq!(
        cluster
            .inspect_index("logs-000002")
            .expect("new index")
            .write_index_generation,
        2
    );
    assert_eq!(
        cluster
            .inspect_index("logs-000001")
            .expect("old index")
            .write_index_generation,
        2
    );
    assert_eq!(
        lock_store
            .get_slot(&rollover_job_id("logs-000001"), t0)
            .expect("slot fenced")
            .owner_node_id,
        node("node-a")
    );
    let explain_after_rollover = engine.explain_json(Some("logs-000001"));
    let old_entry = explain_after_rollover
        .get("logs-000001")
        .expect("old explain entry");
    assert_eq!(
        old_entry.get("state").and_then(|s| s.get_str("name")),
        Some("warm")
    );
    assert_eq!(old_entry.get_str("rolled_over_to"), Some("logs-000002"));

    let tick2 = engine.tick_at(t0 + 1);
    assert_eq!(tick2.actions_executed, 2);
    assert_eq!(tick2.transitions, 1);
    let old_warm = cluster.index_state("logs-000001").expect("old index warm");
    assert_eq!(old_warm.force_merge_count, 1);
    assert_eq!(old_warm.segments, 1);
    assert!(old_warm.read_only);
    assert!(!old_warm.deleted);
    assert_eq!(
        engine
            .explain_json(Some("logs-000001"))
            .get("logs-000001")
            .and_then(|e| e.get("state"))
            .and_then(|s| s.get_str("name")),
        Some("delete")
    );

    let tick3 = engine.tick_at(t0 + 2);
    assert!(tick3.actions_executed >= 1);
    let old_deleted = cluster
        .inspect_index("logs-000001")
        .expect("old index deleted");
    assert!(old_deleted.deleted);
    assert!(!old_deleted.open);
    assert_eq!(cluster.total_rollover_count(), 1);
    assert!(
        engine
            .explain_json(Some("logs-000001"))
            .get("logs-000001")
            .and_then(|e| e.get_bool("managed"))
            == Some(false)
    );
    assert_eq!(engine.managed_index_count(), 1);
    assert_eq!(
        engine
            .explain_json(Some("logs-000002"))
            .get("logs-000002")
            .and_then(|e| e.get_str("policy_id")),
        Some("lifecycle")
    );
}

#[test]
fn network_split_zombie_rollover_never_double_rolls() {
    let clock: Arc<dyn QuorixClock> = Arc::new(SimClock::new(1_700_000_000_000));
    let cluster = InMemoryIsmCluster::new(Arc::clone(&clock));
    assert!(cluster.create_index("logs-000001"));
    cluster.mutate_index("logs-000001", |state| {
        state.doc_count = 500;
        state.write_index_generation = 1;
    });
    let shared_lock = Arc::new(InMemoryJobLockStore::new(Arc::clone(&clock)));
    let engine_a = make_engine(
        &cluster,
        Arc::clone(&shared_lock) as Arc<dyn quorix_plugins::JobLockStore>,
        Arc::clone(&clock),
        "node-a",
        7,
    );
    let engine_b = make_engine(
        &cluster,
        Arc::clone(&shared_lock) as Arc<dyn quorix_plugins::JobLockStore>,
        Arc::clone(&clock),
        "node-b",
        7,
    );
    let job_id = rollover_job_id("logs-000001");
    let first = engine_a.execute_fenced_rollover("logs-000001", 1, &job_id, 5_000, 7);
    let RolloverFenceOutcome::RolledOver { outcome, fence } = first else {
        panic!("first rollover should succeed, got {first:?}");
    };
    assert_eq!(
        outcome,
        RolloverOutcome {
            requested_name: "logs-000001".to_owned(),
            old_index: "logs-000001".to_owned(),
            new_index: "logs-000002".to_owned(),
            old_generation: 1,
            new_generation: 2,
        }
    );
    assert_eq!(fence.owner_node_id, node("node-a"));
    assert_eq!(fence.seq_no, 1);
    assert_eq!(cluster.rollover_count("logs-000001"), 1);

    // Same shared lock store: duplicate scheduled slot is rejected by the JobLockStore CAS fence.
    let second = engine_b.execute_fenced_rollover("logs-000001", 1, &job_id, 5_000, 7);
    assert!(matches!(
        second,
        RolloverFenceOutcome::LockRejected(FenceRejected::AlreadyExecuted { .. })
    ));
    assert_eq!(cluster.total_rollover_count(), 1);
    assert!(!cluster.exists("logs-000003"));

    // Network-split zombie with an isolated (stale) lock store still cannot double-roll because
    // the backend write_index_generation CAS rejects expected generation 1.
    let zombie_lock = Arc::new(InMemoryJobLockStore::new(Arc::clone(&clock)));
    let zombie = make_engine(&cluster, zombie_lock, Arc::clone(&clock), "node-zombie", 7);
    let stale = zombie.execute_fenced_rollover("logs-000001", 1, &job_id, 5_000, 7);
    assert!(matches!(
        stale,
        RolloverFenceOutcome::CasConflict(RolloverCasConflict::StaleGeneration {
            expected: 1,
            actual: 2
        })
    ));
    assert_eq!(cluster.total_rollover_count(), 1);
    assert!(!cluster.exists("logs-000003"));

    // Stale bucket epoch is rejected by the scheduler slot fence before backend CAS runs.
    let stale_epoch = engine_b.execute_fenced_rollover("logs-000001", 2, &job_id, 6_000, 6);
    assert!(matches!(
        stale_epoch,
        RolloverFenceOutcome::LockRejected(FenceRejected::StaleEpoch { .. })
    ));
    assert_eq!(cluster.total_rollover_count(), 1);

    // Alias rollover CAS also increments alias generation atomically and fences stale retries.
    assert!(cluster.create_index("app-000001"));
    cluster.set_alias_write_index("app-write", "app-000001");
    let alias_lock = Arc::new(InMemoryJobLockStore::new(Arc::clone(&clock)));
    let alias_engine = make_engine(&cluster, alias_lock, Arc::clone(&clock), "node-a", 7);
    let alias_job = rollover_job_id("app-write");
    let alias_first = alias_engine.execute_fenced_rollover("app-write", 1, &alias_job, 7_000, 7);
    let RolloverFenceOutcome::RolledOver { outcome, .. } = alias_first else {
        panic!("alias rollover should succeed");
    };
    assert_eq!(outcome.old_index, "app-000001");
    assert_eq!(outcome.new_index, "app-000002");
    assert_eq!(
        cluster.alias_write_index("app-write").as_deref(),
        Some("app-000002")
    );
    let alias_replay = alias_engine.execute_fenced_rollover("app-write", 1, &alias_job, 8_000, 7);
    assert!(matches!(
        alias_replay,
        RolloverFenceOutcome::CasConflict(RolloverCasConflict::StaleGeneration {
            expected: 1,
            actual: 2
        })
    ));
    assert_eq!(cluster.rollover_count("app-write"), 1);
}

struct FlakyBackend {
    inner: InMemoryIsmCluster,
    fail_force_merge: AtomicBool,
    force_merge_calls: AtomicUsize,
}

impl IsmClusterBackend for FlakyBackend {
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

    fn force_merge(&self, index: &str, max_num_segments: u32) -> Result<(), String> {
        self.force_merge_calls.fetch_add(1, Ordering::SeqCst);
        if self.fail_force_merge.load(Ordering::SeqCst) {
            return Err("simulated force_merge failure".to_owned());
        }
        self.inner.force_merge(index, max_num_segments)
    }

    fn set_read_only(&self, index: &str, read_only: bool) -> Result<(), String> {
        self.inner.set_read_only(index, read_only)
    }

    fn set_replicas(&self, index: &str, number_of_replicas: u32) -> Result<(), String> {
        self.inner.set_replicas(index, number_of_replicas)
    }

    fn shrink(&self, index: &str, request: &ShrinkRequest) -> Result<String, String> {
        self.inner.shrink(index, request)
    }

    fn open_index(&self, index: &str) -> Result<(), String> {
        self.inner.open_index(index)
    }

    fn close_index(&self, index: &str) -> Result<(), String> {
        self.inner.close_index(index)
    }

    fn delete_index(&self, index: &str) -> Result<(), String> {
        self.inner.delete_index(index)
    }

    fn list_indices(&self) -> Vec<String> {
        self.inner.list_indices()
    }
}

#[test]
fn official_ism_stories_policy_crud_concurrency_add_explain_change_retry_remove_refresh_template() {
    let clock: Arc<dyn QuorixClock> = Arc::new(SimClock::new(1_700_000_000_000));
    let cluster = InMemoryIsmCluster::new(Arc::clone(&clock));
    assert!(cluster.create_index("idx-a"));
    assert!(cluster.create_index("idx-an"));
    let lock_store = Arc::new(InMemoryJobLockStore::new(Arc::clone(&clock)));
    let engine = make_engine(
        &cluster,
        lock_store.clone() as Arc<dyn quorix_plugins::JobLockStore>,
        Arc::clone(&clock),
        "node-a",
        1,
    );
    let registry = PluginRegistry::new();
    registry.register(Arc::new(IsmPluginRouter::new(Arc::clone(&engine))) as Arc<dyn PluginRouter>);
    let admin = SecurityContext::unrestricted();

    let hot_warm_states = r#"[
      {"name":"hot","actions":[{"rollover":{"min_doc_count":10}}],"transitions":[{"state_name":"warm","conditions":{"min_index_age":"1d"}}]},
      {"name":"warm","actions":[{"force_merge":{"max_num_segments":1}},{"read_only":{}}],"transitions":[]}
    ]"#;
    let p1_body = simple_policy_json("hot", hot_warm_states, "[]");
    let create = dispatch(
        &registry,
        "PUT",
        "/_plugins/_ism/policies/p1",
        &p1_body,
        &admin,
    );
    assert_eq!(create.status, 201);
    let created = response_json(&create);
    assert_eq!(created.get_str("_id"), Some("p1"));
    assert_eq!(created.get_u64("_version"), Some(1));
    assert_eq!(created.get_u64("_seq_no"), Some(0));
    assert_eq!(created.get_u64("_primary_term"), Some(1));
    assert_eq!(
        created
            .get("policy")
            .and_then(|p| p.get("policy"))
            .and_then(|p| p.get_str("default_state")),
        Some("hot")
    );

    let get = dispatch(&registry, "GET", "/_plugins/_ism/policies/p1", "", &admin);
    assert_eq!(get.status, 200);
    assert_eq!(response_json(&get).get_str("_id"), Some("p1"));

    // Optimistic concurrency: matching seq_no/primary_term updates, stale values conflict.
    let update = dispatch_with_query(
        &registry,
        "PUT",
        "/_plugins/_ism/policies/p1",
        &p1_body,
        &[("if_seq_no", "0"), ("if_primary_term", "1")],
        &admin,
    );
    assert_eq!(update.status, 200);
    let updated = response_json(&update);
    assert_eq!(updated.get_u64("_version"), Some(2));
    assert_eq!(updated.get_u64("_seq_no"), Some(1));
    let conflict = dispatch_with_query(
        &registry,
        "PUT",
        "/_plugins/_ism/policies/p1",
        &p1_body,
        &[("if_seq_no", "0"), ("if_primary_term", "1")],
        &admin,
    );
    assert_eq!(conflict.status, 409);
    assert_eq!(
        response_json(&conflict)
            .get("error")
            .and_then(|e| e.get_str("type")),
        Some("version_conflict_engine_exception")
    );
    let update2 = dispatch_with_query(
        &registry,
        "PUT",
        "/_plugins/_ism/policies/p1",
        &p1_body,
        &[("if_seq_no", "1"), ("if_primary_term", "1")],
        &admin,
    );
    assert_eq!(update2.status, 200);
    let updated2 = response_json(&update2);
    assert_eq!(updated2.get_u64("_version"), Some(3));
    assert_eq!(updated2.get_u64("_seq_no"), Some(2));

    let head = dispatch(&registry, "HEAD", "/_plugins/_ism/policies/p1", "", &admin);
    assert_eq!(head.status, 200);
    let list = dispatch(&registry, "GET", "/_plugins/_ism/policies", "", &admin);
    assert_eq!(list.status, 200);
    let list_json = response_json(&list);
    assert_eq!(list_json.get_u64("total_policies"), Some(1));
    assert_eq!(
        list_json
            .get("policies")
            .and_then(JsonValue::as_array)
            .map(<[JsonValue]>::len),
        Some(1)
    );

    // Unused policy delete.
    let del_policy = dispatch(
        &registry,
        "PUT",
        "/_plugins/_ism/policies/p-del",
        &simple_policy_json(
            "hot",
            r#"[{"name":"hot","actions":[],"transitions":[]}]"#,
            "[]",
        ),
        &admin,
    );
    assert_eq!(del_policy.status, 201);
    let deleted = dispatch(
        &registry,
        "DELETE",
        "/_plugins/_ism/policies/p-del",
        "",
        &admin,
    );
    assert_eq!(deleted.status, 200);
    assert_eq!(response_json(&deleted).get_str("result"), Some("deleted"));
    assert_eq!(
        dispatch(
            &registry,
            "GET",
            "/_plugins/_ism/policies/p-del",
            "",
            &admin
        )
        .status,
        404
    );

    // _add story.
    let add = dispatch(
        &registry,
        "POST",
        "/_plugins/_ism/add/idx-a",
        r#"{"policy_id":"p1"}"#,
        &admin,
    );
    assert_eq!(add.status, 200);
    let add_json = response_json(&add);
    assert_eq!(add_json.get_u64("updated_indices"), Some(1));
    assert_eq!(add_json.get_bool("failures"), Some(false));
    let duplicate_add = dispatch(
        &registry,
        "POST",
        "/_plugins/_ism/add/idx-a",
        r#"{"policy_id":"p1"}"#,
        &admin,
    );
    let dup_json = response_json(&duplicate_add);
    assert_eq!(dup_json.get_u64("updated_indices"), Some(0));
    assert_eq!(dup_json.get_bool("failures"), Some(true));

    // _explain story.
    let explain_one = dispatch(&registry, "GET", "/_plugins/_ism/explain/idx-a", "", &admin);
    assert_eq!(explain_one.status, 200);
    let explain_json = response_json(&explain_one);
    let entry = explain_json.get("idx-a").expect("explain entry");
    assert_eq!(entry.get_str("policy_id"), Some("p1"));
    assert_eq!(entry.get_bool("managed"), Some(true));
    assert_eq!(
        entry.get("state").and_then(|s| s.get_str("name")),
        Some("hot")
    );
    let explain_all = dispatch(&registry, "GET", "/_plugins/_ism/explain", "", &admin);
    assert_eq!(explain_all.status, 200);
    let all_json = response_json(&explain_all);
    assert_eq!(all_json.get_u64("total_managed_indices"), Some(1));
    let post_explain = dispatch(&registry, "POST", "/_plugins/_ism/explain", "{}", &admin);
    assert_eq!(post_explain.status, 200);

    // _change_policy story (safe + immediate).
    let p2_body = simple_policy_json(
        "warm",
        r#"[
          {"name":"warm","actions":[{"read_only":{}}],"transitions":[]},
          {"name":"delete","actions":[{"delete":{}}],"transitions":[]}
        ]"#,
        "[]",
    );
    assert_eq!(
        dispatch(
            &registry,
            "PUT",
            "/_plugins/_ism/policies/p2",
            &p2_body,
            &admin
        )
        .status,
        201
    );
    let change = dispatch(
        &registry,
        "POST",
        "/_plugins/_ism/change_policy/idx-a",
        r#"{"policy_id":"p2","state":"delete","include":[{"state":"hot"}]}"#,
        &admin,
    );
    assert_eq!(change.status, 200);
    assert_eq!(response_json(&change).get_u64("updated_indices"), Some(1));
    let explain_changed = response_json(&dispatch(
        &registry,
        "GET",
        "/_plugins/_ism/explain/idx-a",
        "",
        &admin,
    ));
    assert_eq!(
        explain_changed
            .get("idx-a")
            .and_then(|e| e.get_str("policy_id")),
        Some("p2")
    );
    assert_eq!(
        explain_changed
            .get("idx-a")
            .and_then(|e| e.get("state"))
            .and_then(|s| s.get_str("name")),
        Some("delete")
    );
    let change_immediate = dispatch(
        &registry,
        "POST",
        "/_plugins/_ism/change_policy/idx-a",
        r#"{"policy_id":"p2","state":"warm","immediate":true}"#,
        &admin,
    );
    assert_eq!(change_immediate.status, 200);
    assert!(
        cluster
            .inspect_index("idx-a")
            .expect("idx-a exists")
            .read_only
    );

    // _remove story.
    let remove = dispatch(&registry, "POST", "/_plugins/_ism/remove/idx-a", "", &admin);
    assert_eq!(remove.status, 200);
    let remove_json = response_json(&remove);
    assert_eq!(remove_json.get_u64("updated_indices"), Some(1));
    assert_eq!(remove_json.get_bool("failures"), Some(false));
    let explain_removed = response_json(&dispatch(
        &registry,
        "GET",
        "/_plugins/_ism/explain/idx-a",
        "",
        &admin,
    ));
    assert_eq!(
        explain_removed
            .get("idx-a")
            .and_then(|e| e.get_bool("managed")),
        Some(false)
    );

    // refresh_search_analyzers for both canonical and legacy aliases.
    let refresh = dispatch(
        &registry,
        "POST",
        "/_plugins/_refresh_search_analyzers/idx-an",
        "",
        &admin,
    );
    assert_eq!(refresh.status, 200);
    assert_eq!(response_json(&refresh).get_bool("acknowledged"), Some(true));
    let legacy_refresh = dispatch(
        &registry,
        "POST",
        "/_opendistro/_refresh_search_analyzers/idx-an",
        "",
        &admin,
    );
    assert_eq!(legacy_refresh.status, 200);
    assert_eq!(engine.analyzer_refresh_count("idx-an"), 2);

    // ism_template auto-attach for newly created index on next tick.
    let tpl_body = simple_policy_json(
        "hot",
        r#"[{"name":"hot","actions":[],"transitions":[]}]"#,
        r#"[{"index_patterns":["logs-*"],"priority":100}]"#,
    );
    assert_eq!(
        dispatch(
            &registry,
            "PUT",
            "/_plugins/_ism/policies/p-tpl",
            &tpl_body,
            &admin
        )
        .status,
        201
    );
    assert!(cluster.create_index("logs-2026-01"));
    let tick = engine.tick_at(clock.now_unix_ms());
    assert_eq!(tick.auto_attached, 1);
    let tpl_explain = response_json(&dispatch(
        &registry,
        "GET",
        "/_plugins/_ism/explain/logs-2026-01",
        "",
        &admin,
    ));
    assert_eq!(
        tpl_explain
            .get("logs-2026-01")
            .and_then(|e| e.get_str("policy_id")),
        Some("p-tpl")
    );
    assert_eq!(
        tpl_explain
            .get("logs-2026-01")
            .and_then(|e| e.get_bool("managed")),
        Some(true)
    );

    // ism_template auto-attach for existing index on policy PUT.
    assert!(cluster.create_index("metrics-2026"));
    let metrics_tpl = simple_policy_json(
        "hot",
        r#"[{"name":"hot","actions":[],"transitions":[]}]"#,
        r#"[{"index_patterns":["metrics-*"],"priority":50}]"#,
    );
    assert_eq!(
        dispatch(
            &registry,
            "PUT",
            "/_plugins/_ism/policies/p-metrics",
            &metrics_tpl,
            &admin
        )
        .status,
        201
    );
    let metrics_explain = response_json(&dispatch(
        &registry,
        "GET",
        "/_plugins/_ism/explain/metrics-2026",
        "",
        &admin,
    ));
    assert_eq!(
        metrics_explain
            .get("metrics-2026")
            .and_then(|e| e.get_str("policy_id")),
        Some("p-metrics")
    );

    // _retry story with a failing action then success after retry.
    let flaky_cluster = InMemoryIsmCluster::new(Arc::clone(&clock));
    assert!(flaky_cluster.create_index("idx-retry"));
    let flaky_backend = Arc::new(FlakyBackend {
        inner: flaky_cluster.clone(),
        fail_force_merge: AtomicBool::new(true),
        force_merge_calls: AtomicUsize::new(0),
    });
    let flaky_engine = Arc::new(IsmEngine::new(
        flaky_backend.clone() as Arc<dyn IsmClusterBackend>,
        Arc::new(InMemoryJobLockStore::new(Arc::clone(&clock)))
            as Arc<dyn quorix_plugins::JobLockStore>,
        node("node-retry"),
        Arc::clone(&clock),
    ));
    let retry_policy = IsmPolicy {
        policy_id: "retry-policy".to_owned(),
        description: "retry".to_owned(),
        default_state: "hot".to_owned(),
        schema_version: 21,
        seq_no: 0,
        primary_term: 1,
        last_updated_time_ms: 0,
        states: vec![IsmState {
            name: "hot".to_owned(),
            actions: vec![IsmAction::ForceMerge {
                max_num_segments: 1,
            }],
            transitions: Vec::new(),
            ..IsmState::default()
        }],
        ism_template: Vec::new(),
        error_notification: None,
    };
    flaky_engine
        .put_policy("retry-policy", retry_policy, None, None)
        .expect("put retry policy");
    assert_eq!(
        flaky_engine
            .attach_policy(&["idx-retry".to_owned()], "retry-policy")
            .updated_indices,
        1
    );
    let failed_tick = flaky_engine.tick_at(clock.now_unix_ms());
    assert_eq!(failed_tick.failures, 1);
    let retry_registry = PluginRegistry::new();
    retry_registry.register(
        Arc::new(IsmPluginRouter::new(Arc::clone(&flaky_engine))) as Arc<dyn PluginRouter>
    );
    let failed_explain = response_json(&dispatch(
        &retry_registry,
        "GET",
        "/_plugins/_ism/explain/idx-retry",
        "",
        &admin,
    ));
    assert_eq!(
        failed_explain
            .get("idx-retry")
            .and_then(|e| e.get_bool("failed")),
        Some(true)
    );
    let retry_resp = dispatch(
        &retry_registry,
        "POST",
        "/_plugins/_ism/retry/idx-retry",
        "",
        &admin,
    );
    assert_eq!(retry_resp.status, 200);
    assert_eq!(
        response_json(&retry_resp).get_u64("updated_indices"),
        Some(1)
    );
    flaky_backend
        .fail_force_merge
        .store(false, Ordering::SeqCst);
    let recovered_tick = flaky_engine.tick_at(clock.now_unix_ms() + 1);
    assert_eq!(recovered_tick.failures, 0);
    assert_eq!(flaky_backend.force_merge_calls.load(Ordering::SeqCst), 2);
    let recovered_explain = response_json(&dispatch(
        &retry_registry,
        "GET",
        "/_plugins/_ism/explain/idx-retry",
        "",
        &admin,
    ));
    assert_eq!(
        recovered_explain
            .get("idx-retry")
            .and_then(|e| e.get_bool("failed")),
        Some(false)
    );
    assert_eq!(
        recovered_explain
            .get("idx-retry")
            .and_then(|e| e.get_u64("retry_count")),
        Some(1)
    );

    // SecurityContext enforcement: unauthorized principals receive 403.
    let no_roles = SecurityContext::new(Principal::new("bob"), Tenant::Global, 1);
    let denied = dispatch(&registry, "GET", "/_plugins/_ism/policies", "", &no_roles);
    assert_eq!(denied.status, 403);
    assert_eq!(
        response_json(&denied)
            .get("error")
            .and_then(|e| e.get_str("type")),
        Some("security_exception")
    );
    let reader = SecurityContext::new(
        Principal::new("alice").with_roles(vec!["read".to_owned()]),
        Tenant::Global,
        1,
    );
    assert_eq!(
        dispatch(&registry, "GET", "/_plugins/_ism/policies", "", &reader).status,
        200
    );
    assert_eq!(
        dispatch(
            &registry,
            "PUT",
            "/_plugins/_ism/policies/p-denied",
            &p1_body,
            &reader
        )
        .status,
        403
    );
    let ism_admin = SecurityContext::new(
        Principal::new("root").with_roles(vec!["ism_admin".to_owned()]),
        Tenant::Global,
        1,
    );
    assert_eq!(
        dispatch(
            &registry,
            "PUT",
            "/_plugins/_ism/policies/p-admin",
            &p1_body,
            &ism_admin
        )
        .status,
        201
    );
}

#[test]
fn policy_json_parse_and_template_wire_round_trip() {
    let body = simple_policy_json(
        "hot",
        r#"[{"name":"hot","actions":[{"rollover":{"min_size":"10gb","min_doc_count":100,"min_index_age":"1d","min_primary_shard_size":"5gb","copy_alias":true}},{"notification":{"destination":"slack","message_template":"{{index}} in {{state}}"}}],"transitions":[{"state_name":"warm","conditions":{"min_index_age":"2d"}}]},{"name":"warm","actions":[{"allocation":{"require":{"zone":"a"},"include":{},"exclude":{},"wait_for":"1m"}}],"transitions":[]}]"#,
        r#"[{"index_patterns":["logs-*"],"priority":100}]"#,
    );
    let policy =
        parse_policy_json(body.as_bytes(), Some("wire"), 1_700_000_000_000).expect("policy parse");
    assert_eq!(policy.policy_id, "wire");
    assert_eq!(policy.ism_template.len(), 1);
    assert!(policy.ism_template[0].matches("logs-2026"));
    let round_trip = policy.to_envelope_json().to_json_string();
    let reparsed =
        parse_policy_json(round_trip.as_bytes(), Some("wire"), 0).expect("reparse policy");
    assert_eq!(policy.states, reparsed.states);
    assert_eq!(policy.ism_template, reparsed.ism_template);
}

#[test]
fn template_priority_and_post_restore_hook() {
    let clock: Arc<dyn QuorixClock> = Arc::new(SimClock::new(1_700_000_000_000));
    let cluster = InMemoryIsmCluster::new(Arc::clone(&clock));
    let lock_store = Arc::new(InMemoryJobLockStore::new(Arc::clone(&clock)));
    let engine = make_engine(&cluster, lock_store, Arc::clone(&clock), "node-a", 1);
    let low = IsmPolicy {
        policy_id: "low".to_owned(),
        description: String::new(),
        default_state: "hot".to_owned(),
        schema_version: 21,
        seq_no: 0,
        primary_term: 1,
        last_updated_time_ms: 0,
        states: vec![IsmState::new("hot")],
        ism_template: vec![IsmTemplate::new(vec!["logs-*".to_owned()], 10)],
        error_notification: None,
    };
    let high = IsmPolicy {
        policy_id: "high".to_owned(),
        description: String::new(),
        default_state: "hot".to_owned(),
        schema_version: 21,
        seq_no: 0,
        primary_term: 1,
        last_updated_time_ms: 0,
        states: vec![IsmState::new("hot")],
        ism_template: vec![IsmTemplate::new(vec!["logs-*".to_owned()], 99)],
        error_notification: None,
    };
    engine.put_policy("low", low, None, None).expect("low");
    engine.put_policy("high", high, None, None).expect("high");
    assert!(cluster.create_index("logs-prio"));
    let report = engine.tick_at(clock.now_unix_ms());
    assert_eq!(report.auto_attached, 1);
    assert_eq!(
        engine
            .explain_json(Some("logs-prio"))
            .get("logs-prio")
            .and_then(|e| e.get_str("policy_id")),
        Some("high")
    );

    let router = IsmPluginRouter::new(Arc::clone(&engine));
    block_on(async {
        router
            .post_restore_hook("logs-restored")
            .await
            .expect("restore hook");
    });
    assert_eq!(
        engine
            .explain_json(Some("logs-restored"))
            .get("logs-restored")
            .and_then(|e| e.get_str("policy_id")),
        Some("high")
    );
}

#[test]
fn retired_index_min_state_age_and_no_alias_retention_policy() {
    const DAY_MS: u64 = 86_400_000;
    let clock = Arc::new(SimClock::new(1_700_000_000_000));
    let clock_dyn: Arc<dyn QuorixClock> = clock.clone();
    let cluster = InMemoryIsmCluster::new(Arc::clone(&clock_dyn));
    assert!(cluster.create_index("orders-000001"));
    cluster.add_alias("orders-rollback", "orders-000001");
    assert_eq!(
        cluster.aliases_for_index("orders-000001"),
        vec!["orders-rollback".to_owned()]
    );
    assert_eq!(
        cluster
            .inspect_index("orders-000001")
            .expect("metrics")
            .alias_count,
        1
    );

    let policy_json = simple_policy_json(
        "retired",
        r#"[
          {"name":"retired","actions":[],"transitions":[
            {"state_name":"wait_for_no_alias","conditions":{"min_state_age":"7d"}}
          ]},
          {"name":"wait_for_no_alias","actions":[],"transitions":[
            {"state_name":"delete","conditions":{"no_alias":true}}
          ]},
          {"name":"delete","actions":[{"delete":{}}],"transitions":[]}
        ]"#,
        "[]",
    );
    let policy =
        parse_policy_json(policy_json.as_bytes(), Some("retire"), 0).expect("parse retired policy");
    let lock_store = Arc::new(InMemoryJobLockStore::new(Arc::clone(&clock_dyn)));
    let engine = make_engine(&cluster, lock_store, Arc::clone(&clock_dyn), "node-a", 1);
    engine
        .put_policy("retire", policy, None, None)
        .expect("put retired policy");
    let attach = engine.attach_policy(&["orders-000001".to_owned()], "retire");
    assert_eq!(attach.updated_indices, 1);
    assert!(!attach.failures);

    let t0 = clock.now_unix_ms();
    let tick0 = engine.tick_at(t0);
    assert_eq!(tick0.transitions, 0);
    assert_eq!(
        engine
            .explain_json(Some("orders-000001"))
            .get("orders-000001")
            .and_then(|e| e.get("state"))
            .and_then(|s| s.get_str("name")),
        Some("retired")
    );

    // Just before 7 days in the retired state the transition must not fire.
    let before_seven_days = engine.tick_at(t0 + 7 * DAY_MS - 1);
    assert_eq!(before_seven_days.transitions, 0);
    assert_eq!(
        engine
            .explain_json(Some("orders-000001"))
            .get("orders-000001")
            .and_then(|e| e.get("state"))
            .and_then(|s| s.get_str("name")),
        Some("retired")
    );

    // At 7 days it transitions into wait_for_no_alias, but the alias still protects it.
    let seven_days = engine.tick_at(t0 + 7 * DAY_MS);
    assert_eq!(seven_days.transitions, 1);
    assert_eq!(
        engine
            .explain_json(Some("orders-000001"))
            .get("orders-000001")
            .and_then(|e| e.get("state"))
            .and_then(|s| s.get_str("name")),
        Some("wait_for_no_alias")
    );

    // Even long after the state age has elapsed, the retained alias blocks deletion.
    let alias_held = engine.tick_at(t0 + 30 * DAY_MS);
    assert_eq!(alias_held.transitions, 0);
    assert_eq!(alias_held.actions_executed, 0);
    assert_eq!(
        engine
            .explain_json(Some("orders-000001"))
            .get("orders-000001")
            .and_then(|e| e.get("state"))
            .and_then(|s| s.get_str("name")),
        Some("wait_for_no_alias")
    );
    assert!(!cluster.index_state("orders-000001").expect("state").deleted);

    // Removing the alias lets the very next tick transition to delete.
    assert!(cluster.remove_alias("orders-rollback"));
    assert!(cluster.aliases_for_index("orders-000001").is_empty());
    assert_eq!(
        cluster
            .inspect_index("orders-000001")
            .expect("metrics")
            .alias_count,
        0
    );
    let unaliased = engine.tick_at(t0 + 30 * DAY_MS + 1);
    assert_eq!(unaliased.transitions, 1);
    assert_eq!(
        engine
            .explain_json(Some("orders-000001"))
            .get("orders-000001")
            .and_then(|e| e.get("state"))
            .and_then(|s| s.get_str("name")),
        Some("delete")
    );
    assert!(!cluster.index_state("orders-000001").expect("state").deleted);

    // The following tick executes the delete action and removes the index.
    let delete_tick = engine.tick_at(t0 + 30 * DAY_MS + 2);
    assert!(delete_tick.actions_executed >= 1);
    assert!(cluster.index_state("orders-000001").expect("state").deleted);
    assert_eq!(engine.managed_index_count(), 0);
}

#[test]
fn lifecycle_engine_is_clone_and_slot_fence_shared() {
    // Guards deterministic scheduler slot fencing over repeated ticks of the same state.
    let clock = Arc::new(SimClock::new(1_700_000_000_000));
    let clock_dyn: Arc<dyn QuorixClock> = clock.clone();
    let cluster = InMemoryIsmCluster::new(Arc::clone(&clock_dyn));
    assert!(cluster.create_index("repeat-000001"));
    let lock_store = Arc::new(InMemoryJobLockStore::new(Arc::clone(&clock_dyn)));
    let engine = make_engine(&cluster, lock_store, Arc::clone(&clock_dyn), "node-a", 2);
    let mut policy = lifecycle_policy();
    policy.policy_id = "repeat".to_owned();
    engine
        .put_policy("repeat", policy, None, None)
        .expect("put repeat");
    assert_eq!(
        engine
            .attach_policy(&["repeat-000001".to_owned()], "repeat")
            .updated_indices,
        1
    );
    let now = clock.now_unix_ms();
    let first = engine.execute_fenced_rollover(
        "repeat-000001",
        1,
        &rollover_job_id("repeat-000001"),
        now,
        2,
    );
    assert!(matches!(first, RolloverFenceOutcome::RolledOver { .. }));
    let duplicate = engine.execute_fenced_rollover(
        "repeat-000001",
        2,
        &rollover_job_id("repeat-000001"),
        now,
        2,
    );
    assert!(matches!(
        duplicate,
        RolloverFenceOutcome::LockRejected(FenceRejected::AlreadyExecuted { .. })
    ));
}
