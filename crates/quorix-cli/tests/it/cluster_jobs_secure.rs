//! Background jobs in a cluster with security on: a job acts with the roles of the user who
//! created it, or as the node itself when it has no user, and nobody else can take that
//! identity.

use serde_json::{Value, json};

use super::cluster_jobs::{MINUTE, Setup, basic, setup_with, wall_ms};
use super::cluster_support::wait_for;

fn rollup_body(source: &str, target: &str, enabled: bool) -> Value {
    json!({"rollup": {
        "description": "d", "source_index": source, "target_index": target,
        "schedule": {"interval": {"period": 1, "unit": "Minutes", "start_time": 1}},
        "enabled": enabled, "page_size": 100, "delay": "0s", "continuous": false,
        "dimensions": [
            {"date_histogram": {"source_field": "ts", "fixed_interval": "1h"}},
            {"terms": {"source_field": "host.keyword"}}],
        "metrics": [{"source_field": "v", "metrics": [{"sum": {}}]}]}})
}

async fn rollup_status(s: &Setup, id: &str) -> Option<String> {
    let path = format!("/_plugins/_rollup/jobs/{id}/_explain");
    let (_, answer) = s.call("c", "GET", &path, &Value::Null).await;
    answer[id]["rollup_metadata"]["status"]
        .as_str()
        .map(str::to_owned)
}

/// Name of the role of `user`; the plugins look at the names of the roles of a user who writes.
fn role_of(user: &str) -> String {
    format!("{user}_rollup_write_alerting")
}

/// Gives the role of `user` the work on the indices that match `pattern`.
async fn set_role(s: &Setup, user: &str, pattern: &str) {
    s.ok(
        s.holder,
        "PUT",
        &format!("/_plugins/_security/api/roles/{}", role_of(user)),
        json!({
            "cluster_permissions": [
                "cluster:admin/opendistro/rollup/*",
                "cluster:admin/opendistro/alerting/*"],
            "index_permissions": [{
                "index_patterns": [pattern],
                "allowed_actions": ["indices_all"]}]}),
    )
    .await;
}

/// A user who may use the plugins and work on the indices that match `pattern`.
async fn make_user(s: &Setup, name: &str, password: &str, pattern: &str) {
    let role = role_of(name);
    set_role(s, name, pattern).await;
    s.ok(
        s.holder,
        "PUT",
        &format!("/_plugins/_security/api/internalusers/{name}"),
        json!({"password": password}),
    )
    .await;
    s.ok(
        s.holder,
        "PUT",
        &format!("/_plugins/_security/api/rolesmapping/{role}"),
        json!({"users": [name]}),
    )
    .await;
    let auth = basic(name, password);
    for node in s.cluster.alive() {
        wait_for("the user on every node", || async {
            s.call_as(
                Some(&auth),
                node,
                "GET",
                "/_plugins/_security/whoami",
                &Value::Null,
            )
            .await
            .0 == 200
        })
        .await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_job_reads_and_writes_no_more_than_its_creator_may() {
    let s = setup_with("job-secure-users", true).await;
    s.fill(
        &s.index,
        &[
            json!({"ts": "2024-03-01T10:05:00Z", "host": "a", "v": 10}),
            json!({"ts": "2024-03-01T10:35:00Z", "host": "a", "v": 20}),
            json!({"ts": "2024-03-01T10:45:00Z", "host": "b", "v": 5}),
        ],
    )
    .await;
    make_user(&s, "roller", "Roll3r-pass-1!", "data*").await;
    make_user(&s, "snoop", "Sn00p-pass-1!", "data*").await;
    let roller = basic("roller", "Roll3r-pass-1!");
    let snoop = basic("snoop", "Sn00p-pass-1!");

    for (user, id, target) in [
        (&roller, "by_roller", "data_roll"),
        (&snoop, "by_snoop", "data_snoop"),
    ] {
        let (status, answer) = s
            .call_as(
                Some(user),
                s.holder,
                "PUT",
                &format!("/_plugins/_rollup/jobs/{id}"),
                &rollup_body(&s.index, target, false),
            )
            .await;
        assert!((200..300).contains(&status), "{status}: {answer}");
    }
    // The monitors search the same index.
    let monitor = |name: &str| {
        json!({
            "type": "monitor", "monitor_type": "query_level_monitor", "name": name,
            "enabled": true,
            "schedule": {"period": {"interval": 1, "unit": "MINUTES"}},
            "inputs": [{"search": {"indices": [s.index], "query": {"size": 0, "query": {"match_all": {}}}}}],
            "triggers": [{"query_level_trigger": {
                "name": "t", "severity": "1",
                "condition": {"script": {"source": "ctx.results[0].hits.total.value > 1", "lang": "painless"}},
                "actions": []}}]})
    };
    let mut enabled = 0;
    for (user, name) in [(&roller, "roller-monitor"), (&snoop, "snoop-monitor")] {
        let (status, answer) = s
            .call_as(
                Some(user),
                s.holder,
                "POST",
                "/_plugins/_alerting/monitors",
                &monitor(name),
            )
            .await;
        assert_eq!(status, 201, "{answer}");
        enabled = answer["monitor"]["enabled_time"].as_u64().expect("enabled");
    }

    // The right to read is taken from one of the two users after the jobs exist; the rollups are
    // created stopped so that no run can come first.
    set_role(&s, "snoop", "other*").await;
    for node in s.cluster.alive() {
        wait_for("the change of the role on every node", || async {
            let path = format!("/{}/_search", s.index);
            s.call_as(Some(&snoop), node, "GET", &path, &Value::Null)
                .await
                .0
                == 403
        })
        .await;
    }
    // Only now may the rollups run, so that no run happens before the right is taken.
    for id in ["by_roller", "by_snoop"] {
        s.ok(
            s.holder,
            "POST",
            &format!("/_plugins/_rollup/jobs/{id}/_start"),
            Value::Null,
        )
        .await;
    }
    let rollup_state = |id: &str| format!("/_plugins/_rollup/jobs/{id}/_explain");
    let alerts = "/_plugins/_alerting/monitors/alerts";
    s.drive_until(
        "the allowed jobs ran and the refused ones failed",
        enabled.max(wall_ms()) + MINUTE,
        MINUTE,
        &[
            &rollup_state("by_roller"),
            &rollup_state("by_snoop"),
            alerts,
        ],
        || async {
            let (_, list) = s.call("c", "GET", alerts, &Value::Null).await;
            let state_of = |monitor: &str| {
                list["alerts"].as_array().and_then(|all| {
                    all.iter()
                        .find(|alert| alert["monitor_name"] == monitor)
                        .map(|alert| alert["state"].as_str().unwrap_or_default().to_owned())
                })
            };
            rollup_status(&s, "by_roller").await.as_deref() == Some("finished")
                && rollup_status(&s, "by_snoop").await.as_deref() == Some("failed")
                && state_of("roller-monitor").as_deref() == Some("ACTIVE")
                && state_of("snoop-monitor").as_deref() == Some("ERROR")
        },
    )
    .await;

    // What the creator may do was done; what it may not do left no trace.
    // A node learns of the new index with the next cluster state, which may come after the end
    // of the job.
    wait_for("the rollup on every node", || async {
        s.count_everywhere("data_roll").await == vec![2, 2, 2]
    })
    .await;
    let (status, _) = s.call("c", "HEAD", "/data_snoop", &Value::Null).await;
    assert_eq!(status, 404);
    let (_, state) = s
        .call("c", "GET", &rollup_state("by_snoop"), &Value::Null)
        .await;
    let reason = state["by_snoop"]["rollup_metadata"]["failure_reason"]
        .as_str()
        .unwrap_or_default();
    assert!(reason.contains("no permissions"), "{reason}");
    s.cluster.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn jobs_without_a_user_act_as_the_node_itself() {
    let s = setup_with("job-secure-node", true).await;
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

    // The index management policy removes the index.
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
async fn nobody_can_send_a_request_with_the_identity_of_a_node() {
    let s = setup_with("job-secure-forged", true).await;
    s.fill(&s.index, &[json!({"v": 1})]).await;
    make_user(&s, "snoop", "Sn00p-pass-1!", "other*").await;
    let snoop = basic("snoop", "Sn00p-pass-1!");
    let user = quorix_security::base64_encode(
        json!({"u": "admin", "r": ["all_access"], "b": []})
            .to_string()
            .as_bytes(),
    );
    let real_secret = s
        .cluster
        .node(s.manager)
        .cluster_core()
        .expect("core")
        .local_http
        .get()
        .expect("loopback client")
        .secret()
        .to_owned();
    let search = format!("/{}/_search", s.index);

    // An anonymous request that carries the header, with a guessed value or with the real one,
    // is refused on the node that holds the data and on the node that forwards it.
    for value in ["1", "guess", real_secret.as_str()] {
        for node in s.cluster.alive() {
            let headers = [
                ("x-quorix-node-identity", value),
                ("x-quorix-node-user", user.as_str()),
            ];
            let (status, answer) = s
                .call_with(None, &headers, node, "GET", &search, &Value::Null)
                .await;
            assert_eq!(status, 401, "{node} {value}: {answer}");
        }
    }
    // A user who may not read the index does not gain the right with the header, on any node
    // (the request is forwarded to the node that holds the index).
    for node in s.cluster.alive() {
        let headers = [
            ("x-quorix-node-identity", real_secret.as_str()),
            ("x-quorix-node-user", user.as_str()),
        ];
        let (status, answer) = s
            .call_with(Some(&snoop), &headers, node, "GET", &search, &Value::Null)
            .await;
        assert_eq!(status, 403, "{node}: {answer}");
    }
    // Without the header the same user is refused the same way, and the administrator reads.
    let (status, _) = s
        .call_as(Some(&snoop), "a", "GET", &search, &Value::Null)
        .await;
    assert_eq!(status, 403);
    let (status, answer) = s.call("a", "GET", &search, &Value::Null).await;
    assert_eq!(status, 200, "{answer}");
    assert_eq!(answer["hits"]["total"]["value"], 1);
    s.cluster.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn password_change_waits_for_held_follower_and_rejects_old_password_everywhere() {
    use crate::cluster_support::Kind;
    use quorix_cli::http_request_with;

    let s = setup_with("sec-ack-wait", true).await;
    make_user(&s, "alice", "Old!Pass#1", "data*").await;
    let old_auth = basic("alice", "Old!Pass#1");
    let new_auth = basic("alice", "New!Pass#2");
    let admin_auth = basic("admin", super::cluster_jobs::ADMIN_PASSWORD);

    // Warm the Basic-auth cache on every node before changing the password.
    for node in s.cluster.alive() {
        let (status, answer) = s
            .call_as(
                Some(&old_auth),
                node,
                "GET",
                "/_plugins/_security/whoami",
                &Value::Null,
            )
            .await;
        assert_eq!(status, 200, "warm {node}: {answer}");
    }

    let leader = s
        .cluster
        .alive()
        .into_iter()
        .find(|n| {
            let core = s.cluster.node(n).cluster_core().expect("core");
            core.leader_id().as_ref() == Some(&core.node_id)
        })
        .expect("leader");
    let others: Vec<&'static str> = s
        .cluster
        .alive()
        .into_iter()
        .filter(|n| *n != leader)
        .collect();
    let lagged = others[0];
    let other = others[1];
    let leader_id = s.cluster.id(leader);
    let lagged_id = s.cluster.id(lagged);

    // The leader learns what the follower applied from two answers: to the wait itself and to
    // its pings. Both have to be held, or a ping tells of the change before the wait does.
    for method in ["cluster.ping", "cluster.applied_wait"] {
        s.cluster
            .net
            .set(&leader_id, &lagged_id, method, Kind::Hold);
    }
    // A call that reached the follower before the rule is not held, and its answer may tell of
    // the change below. Once nobody waits for the follower, no such answer counts.
    crate::cluster_support::wait_for("no open wait for the follower", || async {
        let core = s.cluster.node(leader).cluster_core().expect("core");
        core.applied_waiters(&lagged_id) == 0
    })
    .await;
    let other_addr = s.cluster.node(other).local_addr();
    let body = json!({"password": "New!Pass#2"}).to_string();
    let auth_hdr = admin_auth.clone();
    let pending = tokio::spawn(async move {
        let headers = [("authorization", auth_hdr.as_str())];
        http_request_with(
            other_addr,
            "PUT",
            "/_plugins/_security/api/internalusers/alice?timeout=30s",
            &body,
            &headers,
        )
        .await
        .expect("http reply")
    });
    s.cluster
        .net
        .wait_held(&lagged_id, "cluster.applied_wait")
        .await;
    assert!(
        !pending.is_finished(),
        "password change answered while follower apply wait was still held"
    );

    s.cluster.net.lift_all();
    let reply = pending.await.expect("join pending password change");
    assert_eq!(reply.status, 200, "{}", reply.body);

    // Every node has already applied the change: old password fails with 401 and new succeeds.
    for node in s.cluster.alive() {
        let (st_old, ans_old) = s
            .call_as(
                Some(&old_auth),
                node,
                "GET",
                "/_plugins/_security/whoami",
                &Value::Null,
            )
            .await;
        assert_eq!(st_old, 401, "old password on {node}: {ans_old}");
        let (st_new, ans_new) = s
            .call_as(
                Some(&new_auth),
                node,
                "GET",
                "/_plugins/_security/whoami",
                &Value::Null,
            )
            .await;
        assert_eq!(st_new, 200, "new password on {node}: {ans_new}");
    }

    // When a follower does not receive/apply before timeout, answer 500 like OpenSearch Security 3.10.1.
    s.cluster
        .net
        .set(&leader_id, &lagged_id, "cluster.raft", Kind::Hold);
    let headers = [("authorization", admin_auth.as_str())];
    let timed_out = http_request_with(
        other_addr,
        "DELETE",
        "/_plugins/_security/api/cache?timeout=200ms",
        "",
        &headers,
    )
    .await
    .expect("http reply");
    s.cluster.net.lift_all();
    assert_eq!(timed_out.status, 500, "{}", timed_out.body);

    s.cluster.shutdown().await;
}
