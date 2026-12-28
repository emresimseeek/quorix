//! Integration tests: OpenSearch Alerting monitors/triggers, alert lifecycle,
//! throttling, Mustache templates, composites/workflows, findings, creator SecurityContext
//! isolation, deterministic idempotency keys, and CAS slot fencing.

#![cfg(feature = "plugin-alerting")]
#![deny(unsafe_code)]

use std::collections::BTreeSet;
use std::future::Future;
use std::sync::Arc;
use std::task::{Context, Poll, Waker};

use quorix_common::{NodeId, Principal, QuorixClock, SecurityContext, SimClock, Tenant};
use quorix_plugins::alerting::{JsonValue, parse_json};
use quorix_plugins::scheduler::{FenceRejected, InMemoryJobLockStore, JobLockStore};
use quorix_plugins::{
    ALERTING_API_OPERATIONS, AlertDocument, AlertState, AlertingEngine, AlertingPluginRouter,
    AlertingSearchBackend, InMemoryAlertingBackend, InMemoryNotificationSink, Monitor,
    MonitorRunOutcome, PluginRegistry, PluginRequest, PluginResponse, PluginRouter,
    WorkflowRunOutcome,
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
            .expect("alerting route must be registered")
            .expect("plugin handler must not fail")
    })
}

fn response_json(resp: &PluginResponse) -> JsonValue {
    let text = std::str::from_utf8(&resp.body).expect("utf8 response");
    parse_json(text).unwrap_or_else(|err| {
        panic!(
            "invalid JSON response (status {}): {err}; body={text}",
            resp.status
        )
    })
}

struct Harness {
    clock: Arc<SimClock>,
    backend: Arc<InMemoryAlertingBackend>,
    lock_store: Arc<InMemoryJobLockStore>,
    sink: Arc<InMemoryNotificationSink>,
    engine: Arc<AlertingEngine>,
    registry: PluginRegistry,
}

fn harness(node_id: &str, epoch: u64) -> Harness {
    let clock = Arc::new(SimClock::new(1_700_000_000_000));
    let clock_dyn: Arc<dyn QuorixClock> = clock.clone();
    let backend = Arc::new(InMemoryAlertingBackend::new());
    seed_documents(&backend);
    let lock_store = Arc::new(InMemoryJobLockStore::new(Arc::clone(&clock_dyn)));
    let sink = Arc::new(InMemoryNotificationSink::new());
    let engine = Arc::new(AlertingEngine::new(
        Arc::clone(&backend) as Arc<dyn AlertingSearchBackend>,
        Arc::clone(&lock_store) as Arc<dyn JobLockStore>,
        node(node_id),
        Arc::clone(&clock_dyn),
        Arc::clone(&sink) as Arc<dyn quorix_plugins::NotificationSink>,
    ));
    engine.set_bucket_epoch(epoch);
    let registry = PluginRegistry::new();
    registry.register(
        Arc::new(AlertingPluginRouter::new(Arc::clone(&engine))) as Arc<dyn PluginRouter>
    );
    Harness {
        clock,
        backend,
        lock_store,
        sink,
        engine,
        registry,
    }
}

fn doc(index: &str, id: &str, body: &str) -> AlertDocument {
    AlertDocument::new(index, id, parse_json(body).expect("valid document JSON"))
}

fn seed_documents(backend: &InMemoryAlertingBackend) {
    backend.add_document(doc(
        "logs-app",
        "1",
        r#"{"status":"error","severity":5,"org":"acme","message":"db down","tenant":"global","allowed_roles":["logs_reader"]}"#,
    ));
    backend.add_document(doc(
        "logs-app",
        "2",
        r#"{"status":"error","severity":3,"org":"acme","message":"cache slow","tenant":"global","allowed_roles":["logs_reader"]}"#,
    ));
    backend.add_document(doc(
        "logs-app",
        "3",
        r#"{"status":"ok","severity":1,"org":"acme","message":"healthy","tenant":"global","allowed_roles":["logs_reader"]}"#,
    ));
    backend.add_document(doc(
        "logs-app",
        "4",
        r#"{"status":"error","severity":5,"org":"secret","message":"tenant secret","tenant":"acme","allowed_roles":[]}"#,
    ));
    backend.add_document(doc(
        "logs-app",
        "5",
        r#"{"status":"error","severity":5,"org":"admin","message":"admins only","tenant":"global","allowed_roles":["admins_only"]}"#,
    ));
    backend.add_document(doc(
        "logs-secret",
        "6",
        r#"{"status":"error","severity":5,"org":"secret","message":"secret index","tenant":"global","allowed_roles":["secret_reader"]}"#,
    ));
}

fn admin() -> SecurityContext {
    SecurityContext::unrestricted()
}

fn low_privilege_alice() -> SecurityContext {
    SecurityContext::new(
        Principal::new("alice")
            .with_roles(vec!["logs_reader".to_owned(), "index:logs-app".to_owned()]),
        Tenant::Global,
        1,
    )
}

const ROUTE_MONITOR_BODY: &str = r#"{
  "name": "route-monitor",
  "type": "query_level_monitor",
  "indices": ["logs-app"],
  "query": {"query": {"match_all": {}}},
  "triggers": [{
    "id": "t1",
    "name": "any-hit",
    "severity": 2,
    "condition": {"threshold": {"metric": "doc_count", "operator": ">", "value": 0}},
    "actions": [{
      "id": "a1",
      "name": "notify",
      "destination_id": "dest",
      "subject_template": "route",
      "message_template": "route message",
      "throttle_enabled": false
    }]
  }]
}"#;

#[test]
fn alerting_operations_cover_at_least_30_routes_and_dispatch_without_501() {
    assert!(
        ALERTING_API_OPERATIONS.len() >= 30,
        "expected >= 30 alerting operations, got {}",
        ALERTING_API_OPERATIONS.len()
    );
    let unique: BTreeSet<(&str, &str)> = ALERTING_API_OPERATIONS.iter().copied().collect();
    assert_eq!(
        unique.len(),
        ALERTING_API_OPERATIONS.len(),
        "alerting operation table must not contain duplicates"
    );

    let compiled = PluginRegistry::with_compiled_plugins();
    assert!(
        compiled
            .list_plugins()
            .iter()
            .any(|meta| meta.name == "alerting" && meta.component == "opensearch-alerting")
    );
    let alerting_route_count = compiled
        .list_routes()
        .into_iter()
        .filter(|route| route.path_pattern.contains("/_alerting"))
        .count();
    assert_eq!(alerting_route_count, ALERTING_API_OPERATIONS.len());

    let h = harness("node-routes", 1);
    let sec = admin();

    // Seed resources referenced by parameterized routes.
    assert_eq!(
        dispatch(
            &h.registry,
            "PUT",
            "/_plugins/_alerting/monitors/m",
            ROUTE_MONITOR_BODY,
            &sec
        )
        .status,
        201
    );
    let workflow_body = r#"{
      "workflow_id": "wf",
      "name": "route-workflow",
      "monitor_ids": ["m"],
      "condition": "all",
      "triggers": []
    }"#;
    assert_eq!(
        dispatch(
            &h.registry,
            "POST",
            "/_plugins/_alerting/workflows",
            workflow_body,
            &sec
        )
        .status,
        201
    );
    let destination_body =
        r#"{"id":"dest","name":"route-destination","config":{"url":"https://example.invalid"}}"#;
    assert_eq!(
        dispatch(
            &h.registry,
            "POST",
            "/_plugins/_alerting/destinations",
            destination_body,
            &sec
        )
        .status,
        201
    );
    let email_account_body = r#"{"id":"ea","name":"route-email","email":"alerts@example.com"}"#;
    assert_eq!(
        dispatch(
            &h.registry,
            "POST",
            "/_plugins/_alerting/destinations/email_accounts",
            email_account_body,
            &sec
        )
        .status,
        201
    );
    let email_group_body = r#"{"id":"eg","name":"route-group","emails":["alerts@example.com"]}"#;
    assert_eq!(
        dispatch(
            &h.registry,
            "POST",
            "/_plugins/_alerting/destinations/email_groups",
            email_group_body,
            &sec
        )
        .status,
        201
    );

    for (method, path) in ALERTING_API_OPERATIONS {
        let concrete_path = path
            .replace("{monitor_id}", "m")
            .replace("{workflow_id}", "wf")
            .replace("{destination_id}", "dest")
            .replace("{email_account_id}", "ea")
            .replace("{email_group_id}", "eg");
        let body = route_body(method, &concrete_path);
        assert!(
            h.registry.matches_route(method, &concrete_path),
            "registry must match {method} {concrete_path}"
        );
        let resp = dispatch(&h.registry, method, &concrete_path, &body, &sec);
        assert_ne!(
            resp.status, 501,
            "{method} {concrete_path} returned scaffold 501"
        );
        assert!(
            resp.status < 500,
            "{method} {concrete_path} returned server error {}: {}",
            resp.status,
            String::from_utf8_lossy(&resp.body)
        );
    }

    // Resource CRUD response shapes remain intact after the route sweep.
    let dest_get = dispatch(
        &h.registry,
        "PUT",
        "/_plugins/_alerting/destinations/dest",
        destination_body,
        &sec,
    );
    assert!(
        matches!(dest_get.status, 200 | 201),
        "unexpected destination upsert status {}",
        dest_get.status
    );
    assert_eq!(
        response_json(&dest_get)
            .get("_id")
            .and_then(JsonValue::as_str),
        Some("dest")
    );
    let list = dispatch(
        &h.registry,
        "GET",
        "/_plugins/_alerting/destinations",
        "",
        &sec,
    );
    assert_eq!(list.status, 200);
    assert!(response_json(&list).get("destinations").is_some());
}

fn route_body(method: &str, concrete_path: &str) -> String {
    if concrete_path.contains("/findings/") {
        return "{}".to_owned();
    }
    if concrete_path.contains("/monitors/_search") || concrete_path.contains("/workflows/_search") {
        return r#"{"query":{"match_all":{}}}"#.to_owned();
    }
    if concrete_path.contains("_acknowledge") {
        return "{}".to_owned();
    }
    if concrete_path.contains("/_execute/") || concrete_path.ends_with("/_execute") {
        return String::new();
    }
    if concrete_path.contains("/monitors") {
        if matches!(method, "POST" | "PUT") {
            return ROUTE_MONITOR_BODY.to_owned();
        }
        return String::new();
    }
    if concrete_path.contains("/workflows") {
        if matches!(method, "POST" | "PUT") {
            return r#"{
              "workflow_id": "wf",
              "name": "route-workflow",
              "monitor_ids": ["m"],
              "condition": "all",
              "triggers": []
            }"#
            .to_owned();
        }
        return String::new();
    }
    if concrete_path.contains("/destinations/email_accounts") {
        if matches!(method, "POST" | "PUT") {
            return r#"{"id":"ea","name":"route-email","email":"alerts@example.com"}"#.to_owned();
        }
        return String::new();
    }
    if concrete_path.contains("/destinations/email_groups") {
        if matches!(method, "POST" | "PUT") {
            return r#"{"id":"eg","name":"route-group","emails":["alerts@example.com"]}"#
                .to_owned();
        }
        return String::new();
    }
    if concrete_path.contains("/destinations") {
        if matches!(method, "POST" | "PUT") {
            return r#"{"id":"dest","name":"route-destination","config":{"url":"https://example.invalid"}}"#
                .to_owned();
        }
        return String::new();
    }
    String::new()
}

fn query_monitor_body() -> &'static str {
    r#"{
      "name": "query-mon",
      "type": "query_level_monitor",
      "schedule_interval_ms": 60000,
      "indices": ["logs-app"],
      "query": {"query": {"term": {"status": "error"}}},
      "triggers": [{
        "id": "t1",
        "name": "high-errors",
        "severity": 4,
        "condition": {"threshold": {"metric": "doc_count", "operator": ">", "value": 2}},
        "actions": [{
          "id": "act1",
          "name": "notify",
          "destination_id": "dest1",
          "subject_template": "S{{ctx.trigger.severity}}:{{ctx.monitor.name}}",
          "message_template": "{{ctx.monitor.name}}/{{ctx.monitor.id}} trigger={{ctx.trigger.name}} sev={{ctx.trigger.severity}} hits={{ctx.results.0.hits.total.value}} from={{ctx.periodStart}} to={{ctx.periodEnd}} alert={{ctx.alert.id}}",
          "throttle_enabled": true,
          "throttle": {"value": 10, "unit": "MINUTES"}
        }]
      }]
    }"#
}

#[test]
fn query_level_monitor_lifecycle_mustache_throttling_and_idempotency() {
    let h = harness("node-a", 1);
    let sec = admin();
    let base_ms = 1_700_000_000_000u64;

    let create = dispatch(
        &h.registry,
        "PUT",
        "/_plugins/_alerting/monitors/qm",
        query_monitor_body(),
        &sec,
    );
    assert_eq!(create.status, 201);
    let created = response_json(&create);
    assert_eq!(created.get_str("_id"), Some("qm"));
    assert_eq!(
        created
            .get("monitor")
            .and_then(|m| m.get("creator"))
            .and_then(|c| c.get_str("username")),
        Some("")
    );

    // Dry-run evaluates conditions without creating alerts or notifications.
    let dry = dispatch(
        &h.registry,
        "POST",
        "/_plugins/_alerting/monitors/_execute/qm",
        "",
        &sec,
    );
    assert_eq!(dry.status, 200);
    let dry_json = response_json(&dry);
    assert_eq!(dry_json.get_bool("dry_run"), Some(true));
    assert_eq!(
        dry_json
            .get("triggers")
            .and_then(JsonValue::as_array)
            .and_then(|items| items.first())
            .and_then(|t| t.get_bool("fired")),
        Some(true)
    );
    assert!(h.engine.list_all_alerts().is_empty());
    assert!(h.sink.is_empty());

    let MonitorRunOutcome::Fenced { fence, report } = h.engine.run_monitor_at("qm", 60_000, 1)
    else {
        panic!("first scheduled run must be fenced and executed");
    };
    assert_eq!(fence.seq_no, 1);
    assert_eq!(report.alerts_fired, 1);
    assert_eq!(report.alerts_created, 1);
    assert_eq!(report.notifications_sent, 1);
    assert_eq!(report.notifications_suppressed, 0);
    assert_eq!(report.search_results[0].total_hits, 4);
    assert_eq!(h.sink.len(), 1);

    let payload = h.sink.records()[0].clone();
    assert_eq!(payload.idempotency_key, "qm:t1:act1:60000");
    assert_eq!(payload.subject, "S4:query-mon");
    let alerts = h.engine.list_monitor_alerts(Some("qm"), None);
    assert_eq!(alerts.len(), 1);
    let alert = &alerts[0];
    assert_eq!(payload.alert_id, alert.id);
    assert_eq!(
        payload.message,
        format!(
            "query-mon/qm trigger=high-errors sev=4 hits=4 from=2023-11-14T22:12:20Z to=2023-11-14T22:13:20Z alert={}",
            alert.id
        )
    );
    assert_eq!(payload.monitor_id, "qm");
    assert_eq!(payload.trigger_id, "t1");
    assert_eq!(payload.action_id, "act1");
    assert_eq!(alert.state, AlertState::Active);
    assert_eq!(alert.severity, 4);
    assert_eq!(alert.start_time, base_ms);
    assert_eq!(alert.last_notification_time, Some(base_ms));
    assert_eq!(alert.acknowledged_time, None);
    assert_eq!(alert.end_time, None);
    assert_eq!(alert.action_execution_results.len(), 1);
    assert!(alert.action_execution_results[0].success);
    assert_eq!(
        alert.action_execution_results[0].idempotency_key.as_deref(),
        Some("qm:t1:act1:60000")
    );

    // Acknowledge ACTIVE -> ACKNOWLEDGED.
    let ack = dispatch(
        &h.registry,
        "POST",
        "/_plugins/_alerting/monitors/qm/_acknowledge/alerts",
        "{}",
        &sec,
    );
    assert_eq!(ack.status, 200);
    let ack_json = response_json(&ack);
    assert_eq!(ack_json.get_bool("acknowledged"), Some(true));
    let ack_alert = &h.engine.list_monitor_alerts(Some("qm"), None)[0];
    assert_eq!(ack_alert.state, AlertState::Acknowledged);
    assert_eq!(ack_alert.acknowledged_time, Some(base_ms));

    // Advance 1 minute into the 10-minute throttle window: suppressed while state updates.
    h.clock.advance_ms(60_000);
    let MonitorRunOutcome::Fenced { report, .. } = h.engine.run_monitor_at("qm", 120_000, 1) else {
        panic!("second slot must execute");
    };
    assert_eq!(report.notifications_sent, 0);
    assert_eq!(report.notifications_suppressed, 1);
    assert_eq!(h.sink.len(), 1);
    let throttled_alert = &h.engine.list_monitor_alerts(Some("qm"), None)[0];
    assert_eq!(throttled_alert.state, AlertState::Acknowledged);
    assert_eq!(throttled_alert.action_execution_results.len(), 2);
    assert!(throttled_alert.action_execution_results[1].throttled);
    assert_eq!(
        throttled_alert.action_execution_results[1]
            .idempotency_key
            .as_deref(),
        Some("qm:t1:act1:120000")
    );
    assert_eq!(throttled_alert.last_notification_time, Some(base_ms));

    // Advance past the throttle window: new deterministic key is delivered.
    h.clock.advance_ms(600_000);
    let MonitorRunOutcome::Fenced { report, .. } = h.engine.run_monitor_at("qm", 180_000, 1) else {
        panic!("third slot must execute");
    };
    assert_eq!(report.notifications_sent, 1);
    assert_eq!(report.notifications_suppressed, 0);
    assert_eq!(h.sink.len(), 2);
    assert_eq!(h.sink.records()[1].idempotency_key, "qm:t1:act1:180000");
    assert_eq!(
        h.engine.list_monitor_alerts(Some("qm"), None)[0].last_notification_time,
        Some(base_ms + 660_000)
    );

    // Condition clears: ACKNOWLEDGED -> COMPLETED with end_time and no new notification.
    h.backend.clear();
    h.backend.add_document(doc(
        "logs-app",
        "10",
        r#"{"status":"ok","severity":1,"org":"acme","tenant":"global"}"#,
    ));
    h.clock.advance_ms(1_000);
    let MonitorRunOutcome::Fenced { report, .. } = h.engine.run_monitor_at("qm", 240_000, 1) else {
        panic!("fourth slot must execute");
    };
    assert_eq!(report.alerts_completed, 1);
    assert_eq!(report.alerts_created, 0);
    assert_eq!(report.notifications_sent, 0);
    assert_eq!(h.sink.len(), 2);
    let completed = &h.engine.list_monitor_alerts(Some("qm"), None)[0];
    assert_eq!(completed.state, AlertState::Completed);
    assert_eq!(completed.end_time, Some(base_ms + 661_000));

    // Alerts REST listing exposes the completed alert.
    let list = dispatch(
        &h.registry,
        "GET",
        "/_plugins/_alerting/monitors/alerts",
        "",
        &sec,
    );
    assert_eq!(list.status, 200);
    let listed = response_json(&list);
    assert_eq!(listed.get_u64("total_alerts"), Some(1));
    assert_eq!(
        listed
            .get("alerts")
            .and_then(JsonValue::as_array)
            .and_then(|alerts| alerts.first())
            .and_then(|alert| alert.get_str("state")),
        Some("COMPLETED")
    );
}

#[test]
fn bucket_level_monitor_tracks_per_bucket_alert_states() {
    let h = harness("node-bucket", 1);
    let sec = admin();
    let body = r#"{
      "name": "bucket-mon",
      "type": "bucket_level_monitor",
      "schedule_interval_ms": 60000,
      "indices": ["logs-app"],
      "bucket_field": "status",
      "query": {"query": {"match_all": {}}},
      "triggers": [{
        "id": "bt",
        "name": "bucket-heavy",
        "severity": 3,
        "condition": {"threshold": {"metric": "bucket_doc_count", "operator": ">", "value": 2}},
        "actions": [{
          "id": "b-act",
          "name": "bucket-notify",
          "destination_id": "dest",
          "subject_template": "bucket-{{ctx.bucket.key}}",
          "message_template": "bucket={{ctx.bucket.key}} count={{ctx.bucket.doc_count}}",
          "throttle_enabled": false
        }]
      }]
    }"#;
    assert_eq!(
        dispatch(
            &h.registry,
            "PUT",
            "/_plugins/_alerting/monitors/bm",
            body,
            &sec
        )
        .status,
        201
    );

    let MonitorRunOutcome::Fenced { report, .. } = h.engine.run_monitor_at("bm", 60_000, 1) else {
        panic!("bucket monitor run must succeed");
    };
    assert_eq!(report.alerts_created, 1);
    assert_eq!(report.notifications_sent, 1);
    assert_eq!(h.sink.records()[0].message, "bucket=error count=4");
    assert_eq!(h.sink.records()[0].subject, "bucket-error");
    assert_eq!(h.sink.records()[0].idempotency_key, "bm:bt:b-act:60000");

    let alerts = h.engine.list_monitor_alerts(Some("bm"), None);
    assert_eq!(alerts.len(), 1);
    assert_eq!(alerts[0].bucket_key.as_deref(), Some("error"));
    assert_eq!(alerts[0].state, AlertState::Active);

    let ack = dispatch(
        &h.registry,
        "POST",
        "/_plugins/_alerting/monitors/bm/_acknowledge/alerts",
        "{}",
        &sec,
    );
    assert_eq!(ack.status, 200);
    assert_eq!(
        h.engine.list_monitor_alerts(Some("bm"), None)[0].state,
        AlertState::Acknowledged
    );

    // Error bucket disappears and ok bucket has 2 docs (below threshold): error alert completes.
    h.backend.clear();
    h.backend.add_document(doc(
        "logs-app",
        "20",
        r#"{"status":"ok","tenant":"global"}"#,
    ));
    h.backend.add_document(doc(
        "logs-app",
        "21",
        r#"{"status":"ok","tenant":"global"}"#,
    ));
    let MonitorRunOutcome::Fenced { report, .. } = h.engine.run_monitor_at("bm", 120_000, 1) else {
        panic!("second bucket run must succeed");
    };
    assert_eq!(report.alerts_completed, 1);
    assert_eq!(report.alerts_created, 0);
    let alerts = h.engine.list_monitor_alerts(Some("bm"), None);
    assert_eq!(alerts.len(), 1);
    assert_eq!(alerts[0].bucket_key.as_deref(), Some("error"));
    assert_eq!(alerts[0].state, AlertState::Completed);

    // A different bucket crosses the threshold: new ACTIVE alert only for that bucket.
    h.backend.add_document(doc(
        "logs-app",
        "22",
        r#"{"status":"ok","tenant":"global"}"#,
    ));
    let MonitorRunOutcome::Fenced { report, .. } = h.engine.run_monitor_at("bm", 180_000, 1) else {
        panic!("third bucket run must succeed");
    };
    assert_eq!(report.alerts_created, 1);
    assert_eq!(report.notifications_sent, 1);
    assert_eq!(h.sink.records()[1].message, "bucket=ok count=3");
    let alerts = h.engine.list_monitor_alerts(Some("bm"), None);
    assert_eq!(alerts.len(), 2);
    let ok_alert = alerts
        .iter()
        .find(|alert| alert.bucket_key.as_deref() == Some("ok"))
        .expect("ok bucket alert exists");
    assert_eq!(ok_alert.state, AlertState::Active);
    let error_alert = alerts
        .iter()
        .find(|alert| alert.bucket_key.as_deref() == Some("error"))
        .expect("error bucket alert exists");
    assert_eq!(error_alert.state, AlertState::Completed);
}

#[test]
fn document_level_monitor_emits_searchable_findings_and_per_document_alerts() {
    let h = harness("node-doc", 1);
    let sec = admin();
    let body = r#"{
      "name": "doc-mon",
      "type": "document_level_monitor",
      "schedule_interval_ms": 60000,
      "indices": ["logs-app"],
      "query": {"query": {"bool": {"filter": [{"term": {"status": "error"}}, {"term": {"org": "acme"}}]}}},
      "triggers": [{
        "id": "dt",
        "name": "critical-doc",
        "severity": 4,
        "condition": {"script": {"source": "ctx.document.source.severity >= 4", "lang": "painless"}},
        "actions": [{
          "id": "d-act",
          "name": "doc-notify",
          "destination_id": "dest",
          "subject_template": "doc-{{ctx.document.id}}",
          "message_template": "doc {{ctx.document.id}}: {{ctx.document.source.message}} sev={{ctx.trigger.severity}} alert={{ctx.alert.id}}",
          "throttle_enabled": false
        }]
      }]
    }"#;
    assert_eq!(
        dispatch(
            &h.registry,
            "PUT",
            "/_plugins/_alerting/monitors/dm",
            body,
            &sec
        )
        .status,
        201
    );

    let MonitorRunOutcome::Fenced { report, .. } = h.engine.run_monitor_at("dm", 60_000, 1) else {
        panic!("document monitor run must succeed");
    };
    assert_eq!(report.findings_recorded, 2);
    assert_eq!(report.alerts_fired, 1);
    assert_eq!(report.alerts_created, 1);
    assert_eq!(report.notifications_sent, 1);
    assert_eq!(h.sink.records()[0].subject, "doc-1");
    let alerts = h.engine.list_monitor_alerts(Some("dm"), None);
    assert_eq!(alerts.len(), 1);
    assert_eq!(
        h.sink.records()[0].message,
        format!("doc 1: db down sev=4 alert={}", alerts[0].id)
    );
    assert_eq!(h.sink.records()[0].idempotency_key, "dm:dt:d-act:60000");
    assert_eq!(alerts[0].bucket_key.as_deref(), Some("document:logs-app:1"));
    assert_eq!(alerts[0].finding_ids, vec!["dm:logs-app:1".to_owned()]);

    let findings = h.engine.list_findings(Some("dm"));
    assert_eq!(findings.len(), 2);
    assert_eq!(findings[0].id, "dm:logs-app:1");
    assert_eq!(findings[1].id, "dm:logs-app:2");

    let search = dispatch(
        &h.registry,
        "GET",
        "/_plugins/_alerting/findings/_search",
        r#"{"monitor_id":"dm"}"#,
        &sec,
    );
    assert_eq!(search.status, 200);
    let result = response_json(&search);
    assert_eq!(
        result
            .get("hits")
            .and_then(|hits| hits.get("total"))
            .and_then(|total| total.get_u64("value")),
        Some(2)
    );
    let hits = result
        .get("hits")
        .and_then(|hits| hits.get("hits"))
        .and_then(JsonValue::as_array)
        .expect("hits array");
    assert_eq!(hits.len(), 2);
    assert_eq!(
        hits[0]
            .get("_source")
            .and_then(|source| source.get_str("finding_id")),
        Some("dm:logs-app:1")
    );
    assert_eq!(
        hits[1]
            .get("_source")
            .and_then(|source| source.get("document"))
            .and_then(|document| document.get_str("message")),
        Some("cache slow")
    );
}

#[test]
fn composite_monitor_and_workflow_chain_delegate_monitors_with_findings() {
    let h = harness("node-comp", 1);
    let sec = admin();
    let dm1 = r#"{
      "name": "delegate-one",
      "type": "document_level_monitor",
      "indices": ["logs-app"],
      "query": {"query": {"bool": {"filter": [{"term": {"status": "error"}}, {"term": {"org": "acme"}}]}}},
      "triggers": [{
        "id": "d1t",
        "name": "one-trigger",
        "severity": 4,
        "condition": {"script": {"source": "ctx.document.source.severity >= 4", "lang": "painless"}},
        "actions": []
      }]
    }"#;
    let dm2 = r#"{
      "name": "delegate-two",
      "type": "document_level_monitor",
      "indices": ["logs-app"],
      "query": {"query": {"bool": {"filter": [{"term": {"org": "acme"}}]}}},
      "triggers": [{
        "id": "d2t",
        "name": "two-trigger",
        "severity": 2,
        "condition": {"threshold": {"metric": "doc_count", "operator": ">=", "value": 2}},
        "actions": []
      }]
    }"#;
    assert_eq!(
        dispatch(
            &h.registry,
            "PUT",
            "/_plugins/_alerting/monitors/dm1",
            dm1,
            &sec
        )
        .status,
        201
    );
    assert_eq!(
        dispatch(
            &h.registry,
            "PUT",
            "/_plugins/_alerting/monitors/dm2",
            dm2,
            &sec
        )
        .status,
        201
    );

    let composite_body = r#"{
      "monitor_id": "comp",
      "name": "composite-mon",
      "type": "composite_monitor",
      "delegate_monitor_ids": ["dm1", "dm2"],
      "composite_condition": "all",
      "triggers": [{
        "id": "ct",
        "name": "composite-trigger",
        "severity": 5,
        "condition": {"threshold": {"metric": "finding_count", "operator": ">=", "value": 1}},
        "actions": [{
          "id": "c-act",
          "name": "composite-notify",
          "destination_id": "dest",
          "subject_template": "Composite {{ctx.monitor.name}}",
          "message_template": "Composite {{ctx.monitor.name}} findings={{ctx.results.0.hits.total.value}}",
          "throttle_enabled": false
        }]
      }]
    }"#;
    assert_eq!(
        dispatch(
            &h.registry,
            "POST",
            "/_plugins/_alerting/monitors",
            composite_body,
            &sec
        )
        .status,
        201
    );

    let MonitorRunOutcome::Fenced { report, .. } = h.engine.run_monitor_at("comp", 60_000, 1)
    else {
        panic!("composite run must succeed");
    };
    assert_eq!(report.alerts_created, 1);
    assert_eq!(report.notifications_sent, 1);
    assert_eq!(report.findings_recorded, 5);
    assert_eq!(h.sink.records()[0].idempotency_key, "comp:ct:c-act:60000");
    let composite_alerts = h.engine.list_monitor_alerts(Some("comp"), None);
    assert_eq!(composite_alerts.len(), 1);
    assert_eq!(composite_alerts[0].finding_ids.len(), 5);

    // Chained composite condition requires ordered delegates with findings.
    let chained_body = r#"{
      "monitor_id": "chain",
      "name": "chained-mon",
      "type": "composite_monitor",
      "delegate_monitor_ids": ["dm1", "dm2"],
      "composite_condition": "chained",
      "triggers": [{
        "id": "cht",
        "name": "chain-trigger",
        "severity": 3,
        "condition": {"threshold": {"metric": "finding_count", "operator": ">=", "value": 1}},
        "actions": [{
          "id": "ch-act",
          "name": "chain-notify",
          "destination_id": "dest",
          "subject_template": "Chain {{ctx.monitor.name}}",
          "message_template": "Chain {{ctx.monitor.name}} alert={{ctx.alert.id}}",
          "throttle_enabled": false
        }]
      }]
    }"#;
    assert_eq!(
        dispatch(
            &h.registry,
            "POST",
            "/_plugins/_alerting/monitors",
            chained_body,
            &sec
        )
        .status,
        201
    );
    let MonitorRunOutcome::Fenced { report, .. } = h.engine.run_monitor_at("chain", 60_000, 1)
    else {
        panic!("chained composite run must succeed");
    };
    assert_eq!(report.alerts_created, 1);
    assert_eq!(report.notifications_sent, 1);

    // Workflow CRUD + execute + alerts listing.
    let workflow_body = r#"{
      "workflow_id": "wf1",
      "name": "workflow-one",
      "schedule_interval_ms": 60000,
      "monitor_ids": ["dm1", "dm2"],
      "condition": "all",
      "triggers": [{
        "id": "wt",
        "name": "wf-trigger",
        "severity": 3,
        "condition": {"threshold": {"metric": "finding_count", "operator": ">=", "value": 1}},
        "actions": [{
          "id": "w-act",
          "name": "wf-notify",
          "destination_id": "dest",
          "subject_template": "WF {{ctx.monitor.name}}",
          "message_template": "WF {{ctx.monitor.name}} trigger={{ctx.trigger.name}} sev={{ctx.trigger.severity}} alert={{ctx.alert.id}}",
          "throttle_enabled": false
        }]
      }]
    }"#;
    let create_wf = dispatch(
        &h.registry,
        "POST",
        "/_plugins/_alerting/workflows",
        workflow_body,
        &sec,
    );
    assert_eq!(create_wf.status, 201);
    assert_eq!(response_json(&create_wf).get_str("_id"), Some("wf1"));
    let get_wf = dispatch(
        &h.registry,
        "GET",
        "/_plugins/_alerting/workflows/wf1",
        "",
        &sec,
    );
    assert_eq!(get_wf.status, 200);
    assert_eq!(
        response_json(&get_wf)
            .get("workflow")
            .and_then(|w| w.get_str("name")),
        Some("workflow-one")
    );

    let WorkflowRunOutcome::Fenced { report, .. } = h.engine.run_workflow_at("wf1", 60_000, 1)
    else {
        panic!("workflow run must be fenced and executed");
    };
    assert_eq!(report.workflow_id.as_deref(), Some("wf1"));
    assert_eq!(report.alerts_created, 1);
    assert_eq!(report.notifications_sent, 1);
    let wf_payload = h.sink.records().last().cloned().expect("workflow payload");
    assert_eq!(wf_payload.monitor_id, "wf1");
    assert_eq!(wf_payload.subject, "WF workflow-one");
    assert_eq!(wf_payload.idempotency_key, "wf1:wt:w-act:60000");
    assert!(wf_payload.message.contains(&format!(
        "trigger=wf-trigger sev=3 alert={}",
        wf_payload.alert_id
    )));

    // Duplicate workflow slot is rejected by the CAS fence.
    let duplicate = h.engine.run_workflow_at("wf1", 60_000, 1);
    assert!(matches!(
        duplicate,
        WorkflowRunOutcome::FenceRejected(FenceRejected::AlreadyExecuted { .. })
    ));
    let sink_len_before = h.sink.len();

    let wf_alerts = dispatch(
        &h.registry,
        "GET",
        "/_plugins/_alerting/workflows/alerts",
        "",
        &sec,
    );
    assert_eq!(wf_alerts.status, 200);
    let wf_alerts_json = response_json(&wf_alerts);
    assert_eq!(wf_alerts_json.get_u64("total_alerts"), Some(1));
    let first_wf_alert = wf_alerts_json
        .get("alerts")
        .and_then(JsonValue::as_array)
        .and_then(|alerts| alerts.first())
        .expect("workflow alert");
    assert_eq!(first_wf_alert.get_str("workflow_id"), Some("wf1"));
    assert_eq!(first_wf_alert.get_str("state"), Some("ACTIVE"));
    assert_eq!(h.sink.len(), sink_len_before);
}

#[test]
fn cas_slot_fencing_rejects_duplicate_slot_and_stale_bucket_epoch() {
    let h = harness("node-a", 1);
    let sec = admin();
    let body = r#"{
      "name": "fence-mon",
      "type": "query_level_monitor",
      "schedule_interval_ms": 60000,
      "indices": ["logs-app"],
      "query": {"query": {"term": {"status": "error"}}},
      "triggers": [{
        "id": "t1",
        "name": "fence-trigger",
        "severity": 2,
        "condition": {"threshold": {"metric": "doc_count", "operator": ">", "value": 0}},
        "actions": [{
          "id": "a1",
          "name": "fence-notify",
          "destination_id": "dest",
          "subject_template": "fence",
          "message_template": "fence alert={{ctx.alert.id}}",
          "throttle_enabled": false
        }]
      }]
    }"#;
    assert_eq!(
        dispatch(
            &h.registry,
            "PUT",
            "/_plugins/_alerting/monitors/fm",
            body,
            &sec
        )
        .status,
        201
    );

    let MonitorRunOutcome::Fenced { fence, report } = h.engine.run_monitor_at("fm", 60_000, 1)
    else {
        panic!("first fenced run must succeed");
    };
    assert_eq!(fence.owner_node_id, node("node-a"));
    assert_eq!(fence.bucket_epoch, 1);
    assert_eq!(report.notifications_sent, 1);
    assert_eq!(h.sink.len(), 1);
    let stored = h
        .lock_store
        .get_slot("fm", 60_000)
        .expect("fenced slot persisted");
    assert_eq!(stored.owner_node_id, node("node-a"));
    assert_eq!(stored.bucket_epoch, 1);
    assert_eq!(stored.seq_no, 1);

    // A second node sharing the lock store must be rejected for the same slot.
    let engine_b = Arc::new(AlertingEngine::new(
        Arc::clone(&h.backend) as Arc<dyn AlertingSearchBackend>,
        Arc::clone(&h.lock_store) as Arc<dyn JobLockStore>,
        node("node-b"),
        Arc::clone(&h.clock) as Arc<dyn QuorixClock>,
        Arc::clone(&h.sink) as Arc<dyn quorix_plugins::NotificationSink>,
    ));
    engine_b.set_bucket_epoch(1);
    let shared_monitor = h.engine.get_monitor("fm").expect("shared monitor");
    engine_b
        .put_monitor(Some("fm"), shared_monitor, None, None)
        .expect("store monitor on second node");
    let duplicate = engine_b.run_monitor_at("fm", 60_000, 1);
    match duplicate {
        MonitorRunOutcome::FenceRejected(FenceRejected::AlreadyExecuted {
            job_id,
            scheduled_slot_ms,
            existing_owner_node_id,
            existing_bucket_epoch,
        }) => {
            assert_eq!(job_id, "fm");
            assert_eq!(scheduled_slot_ms, 60_000);
            assert_eq!(existing_owner_node_id, node("node-a"));
            assert_eq!(existing_bucket_epoch, 1);
        }
        other => panic!("expected AlreadyExecuted rejection, got {other:?}"),
    }
    assert_eq!(
        h.sink.len(),
        1,
        "duplicate slot must emit zero notifications"
    );

    // A stale bucket epoch is rejected for a new slot before any side effect.
    let stale = h.engine.run_monitor_at("fm", 120_000, 0);
    match stale {
        MonitorRunOutcome::FenceRejected(FenceRejected::StaleEpoch {
            job_id,
            attempted_epoch,
            stored_max_epoch,
        }) => {
            assert_eq!(job_id, "fm");
            assert_eq!(attempted_epoch, 0);
            assert_eq!(stored_max_epoch, 1);
        }
        other => panic!("expected StaleEpoch rejection, got {other:?}"),
    }
    assert_eq!(h.sink.len(), 1, "stale epoch must emit zero notifications");
    assert!(h.lock_store.get_slot("fm", 120_000).is_none());

    // Newer epoch advances the fence and delivers a distinct deterministic idempotency key.
    let MonitorRunOutcome::Fenced { fence, report } = engine_b.run_monitor_at("fm", 120_000, 2)
    else {
        panic!("newer epoch must acquire the slot");
    };
    assert_eq!(fence.owner_node_id, node("node-b"));
    assert_eq!(fence.bucket_epoch, 2);
    assert_eq!(report.notifications_sent, 1);
    assert_eq!(h.sink.len(), 2);
    assert_eq!(h.sink.records()[1].idempotency_key, "fm:t1:a1:120000");
    assert_eq!(h.lock_store.recorded_slots(), 2);
    assert_eq!(h.lock_store.max_epoch_for_job("fm"), Some(2));
}

#[test]
fn creator_security_context_isolation_prevents_privilege_escalation() {
    let h = harness("node-sec", 1);
    let alice = low_privilege_alice();
    let admin_sec = admin();
    let now = h.clock.now_unix_ms();

    let body = r#"{
      "monitor_id": "alice-mon",
      "name": "alice-monitor",
      "type": "query_level_monitor",
      "schedule_interval_ms": 60000,
      "indices": ["logs-*"],
      "query": {"query": {"term": {"status": "error"}}},
      "creator_security_context": {"principal": {"username": "admin", "roles": ["all_access"]}},
      "creator": {"username": "admin"},
      "triggers": [{
        "id": "at",
        "name": "alice-trigger",
        "severity": 3,
        "condition": {"threshold": {"metric": "doc_count", "operator": ">=", "value": 2}},
        "actions": [{
          "id": "a-act",
          "name": "alice-notify",
          "destination_id": "dest",
          "subject_template": "Alice {{ctx.monitor.name}}",
          "message_template": "hits={{ctx.results.0.hits.total.value}} alert={{ctx.alert.id}}",
          "throttle_enabled": false
        }]
      }]
    }"#;
    let create = dispatch(
        &h.registry,
        "POST",
        "/_plugins/_alerting/monitors",
        body,
        &alice,
    );
    assert_eq!(create.status, 201);
    let stored = h.engine.get_monitor("alice-mon").expect("monitor stored");
    assert_eq!(stored.creator.principal.username, "alice");
    assert_eq!(stored.creator.tenant, Tenant::Global);
    assert_eq!(
        stored.creator.principal.roles,
        vec!["logs_reader".to_owned(), "index:logs-app".to_owned()]
    );
    assert_eq!(stored.last_updated_time_ms, now);

    // Superadmin executing Alice's monitor still runs queries under Alice's SecurityContext:
    // Alice sees only 2 visible docs (logs-app docs 1,2) vs 5 error docs visible to superadmin.
    let admin_view = h.backend.search(
        &quorix_plugins::SearchRequest::new(vec!["logs-*".to_owned()])
            .with_query(parse_json(r#"{"term":{"status":"error"}}"#).expect("query")),
        &admin_sec,
    );
    assert_eq!(admin_view.total_hits, 5);
    let alice_view = h.backend.search(
        &quorix_plugins::SearchRequest::new(vec!["logs-*".to_owned()])
            .with_query(parse_json(r#"{"term":{"status":"error"}}"#).expect("query")),
        &alice,
    );
    assert_eq!(alice_view.total_hits, 2);

    let execute = dispatch_with_query(
        &h.registry,
        "POST",
        "/_plugins/_alerting/monitors/alice-mon/_execute",
        "",
        &[("scheduled_slot_ms", "60000")],
        &admin_sec,
    );
    assert_eq!(execute.status, 200);
    let exec_json = response_json(&execute);
    assert_eq!(exec_json.get_u64("alerts_created"), Some(1));
    assert_eq!(
        exec_json
            .get("results")
            .and_then(JsonValue::as_array)
            .and_then(|results| results.first())
            .and_then(|result| result.get("hits"))
            .and_then(|hits| hits.get("total"))
            .and_then(|total| total.get_u64("value")),
        Some(2),
        "monitor execution must not escalate to superadmin visibility"
    );
    let payload = h.sink.records().last().cloned().expect("notification");
    assert_eq!(
        payload.message,
        format!("hits=2 alert={}", payload.alert_id)
    );
    assert!(!payload.message.contains("hits=5"));

    // Direct scheduled run under the fence also uses Alice's context.
    let MonitorRunOutcome::Fenced { report, .. } = h.engine.run_monitor_at("alice-mon", 120_000, 1)
    else {
        panic!("scheduled creator-scoped run must succeed");
    };
    assert_eq!(report.search_results[0].total_hits, 2);
    assert_eq!(
        h.sink.records().last().map(|p| p.message.as_str()),
        Some(format!("hits=2 alert={}", payload.alert_id).as_str())
    );

    // Alice cannot modify an admin-owned monitor.
    assert_eq!(
        dispatch(
            &h.registry,
            "PUT",
            "/_plugins/_alerting/monitors/admin-mon",
            ROUTE_MONITOR_BODY,
            &admin_sec
        )
        .status,
        201
    );
    let denied = dispatch(
        &h.registry,
        "PUT",
        "/_plugins/_alerting/monitors/admin-mon",
        ROUTE_MONITOR_BODY,
        &alice,
    );
    assert_eq!(denied.status, 403);
    assert_eq!(
        response_json(&denied)
            .get("error")
            .and_then(|error| error.get_str("type")),
        Some("security_exception")
    );

    // Unauthenticated context without roles or grants is rejected fail-closed.
    let anonymous = SecurityContext::new(Principal::anonymous(), Tenant::Global, 1)
        .with_fls(quorix_common::FlsPolicy::Include(Vec::new()));
    assert_eq!(
        dispatch(
            &h.registry,
            "GET",
            "/_plugins/_alerting/monitors",
            "",
            &anonymous
        )
        .status,
        403
    );
}

#[test]
fn mustache_rendering_and_condition_evaluator_edge_cases() {
    let context = quorix_plugins::alerting::build_context(
        "m1",
        "Monitor One",
        quorix_plugins::MonitorType::QueryLevel,
        Some(&quorix_plugins::Trigger::new("t1", "Trigger One")),
        &[
            parse_json(r#"{"hits":{"total":{"value":7,"relation":"eq"},"hits":[]}}"#)
                .expect("result"),
        ],
        1_700_000_000_000,
        1_700_000_060_000,
        Some(&parse_json(r#"{"key":"error","doc_count":3}"#).expect("bucket")),
        None,
        Some(&parse_json(r#"{"id":"alert-9"}"#).expect("alert")),
    );
    let rendered = quorix_plugins::render_mustache(
        "{{ctx.monitor.name}}|{{ctx.trigger.name}}|{{ctx.trigger.severity}}|{{ctx.results.0.hits.total.value}}|{{ctx.bucket.key}}|{{ctx.alert.id}}|{{ctx.periodStart}}|{{ctx.periodEnd}}",
        &context,
    );
    assert_eq!(
        rendered,
        "Monitor One|Trigger One|1|7|error|alert-9|2023-11-14T22:13:20Z|2023-11-14T22:14:20Z"
    );
    assert!(quorix_plugins::evaluate_condition(
        &quorix_plugins::TriggerCondition::PainlessExpression {
            source: "ctx.results.0.hits.total.value > 5 && ctx.bucket.doc_count <= 3".to_owned(),
        },
        &context,
        0.0,
    ));
    assert!(!quorix_plugins::evaluate_condition(
        &quorix_plugins::TriggerCondition::PainlessExpression {
            source: "ctx.results[0].hits.total.value == 9 || !(ctx.bucket.doc_count >= 1)"
                .to_owned(),
        },
        &context,
        0.0,
    ));
    let _ = Monitor::new("x", "x", quorix_plugins::MonitorType::QueryLevel, &admin());
    let _ = quorix_plugins::idempotency_key("m", "t", "a", 42);
}
