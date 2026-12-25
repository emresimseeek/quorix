//! Authorization checks for cross-node `_reindex`, `_update_by_query`, `_delete_by_query`,
//! and `_msearch` requests.

use std::collections::BTreeSet;

use serde_json::{Value, json};

use super::cluster_jobs::{Setup, basic, setup_with};
use super::cluster_support::{addr, wait_for};

const SOURCES: [&str; 3] = ["auth-s1", "auth-s2", "auth-s3"];
const ALL_SOURCES: &str = "auth-s1,auth-s2,auth-s3";
const DEST: &str = "auth-dst";

async fn create_user(
    s: &Setup,
    name: &str,
    password: &str,
    cluster_perms: &[&str],
    index_perms: Value,
) -> String {
    let role = format!("{name}_role");
    s.ok(
        s.holder,
        "PUT",
        &format!("/_plugins/_security/api/roles/{role}"),
        json!({
            "cluster_permissions": cluster_perms,
            "index_permissions": index_perms,
        }),
    )
    .await;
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
    auth
}

async fn send_msearch(s: &Setup, via: &str, auth: &str, path: &str, body: &str) -> (u16, Value) {
    let reply = quorix_cli::http_request_with(
        addr(s.cluster.node(via)),
        "POST",
        path,
        body,
        &[("Authorization", auth)],
    )
    .await
    .expect("http request");
    (reply.status, reply.json().unwrap_or(Value::Null))
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn cross_node_by_query_and_msearch_enforce_source_and_target_rights() {
    let s = setup_with("by-query-auth", true).await;
    let mut holders = BTreeSet::new();
    for (i, index) in SOURCES.iter().enumerate() {
        s.ok(
            s.manager,
            "PUT",
            &format!("/{index}"),
            json!({"settings": {"number_of_shards": 1, "number_of_replicas": 0}}),
        )
        .await;
        let holder = s.cluster.wait_in_sync(index, 1).await;
        holders.insert(holder);
        s.fill(index, &[json!({"n": i})]).await;
    }
    assert!(
        holders.len() >= 2,
        "expected source indices on multiple data nodes, got {holders:?}"
    );
    s.ok(
        s.manager,
        "PUT",
        &format!("/{DEST}"),
        json!({"settings": {"number_of_shards": 1, "number_of_replicas": 0}}),
    )
    .await;
    s.cluster.wait_in_sync(DEST, 1).await;

    // May write to destination only; has no rights on source indices.
    let no_source = create_user(
        &s,
        "no_source",
        "NoS0urce-pass-1!",
        &["indices:data/write/reindex", "indices:data/read/msearch"],
        json!([{
            "index_patterns": [DEST],
            "allowed_actions": ["indices_all"]
        }]),
    )
    .await;

    // May search source indices only; has no write/delete/update rights and no msearch cluster right.
    let no_target = create_user(
        &s,
        "no_target",
        "NoTarg3t-pass-1!",
        &["indices:data/write/reindex"],
        json!([{
            "index_patterns": SOURCES,
            "allowed_actions": ["indices:data/read/search"]
        }]),
    )
    .await;

    // Wait until role mappings and index permissions are active on every node.
    for node in s.cluster.alive() {
        wait_for("no_source role on every node", || async {
            s.call_as(
                Some(&no_source),
                node,
                "GET",
                &format!("/{DEST}/_search"),
                &Value::Null,
            )
            .await
            .0 == 200
        })
        .await;
        wait_for("no_target role on every node", || async {
            s.call_as(
                Some(&no_target),
                node,
                "GET",
                &format!("/{}/_search", SOURCES[0]),
                &Value::Null,
            )
            .await
            .0 == 200
        })
        .await;
    }

    let reindex_body = json!({
        "source": {"index": ALL_SOURCES},
        "dest": {"index": DEST}
    });
    let delete_body = json!({"query": {"match_all": {}}});
    let update_body = json!({
        "query": {"match_all": {}},
        "script": {"source": "ctx._source.n = 99"}
    });
    let delete_path = format!("/{ALL_SOURCES}/_delete_by_query");
    let update_path = format!("/{ALL_SOURCES}/_update_by_query");
    let delete_async_path = format!("/{ALL_SOURCES}/_delete_by_query?wait_for_completion=false");
    let update_async_path = format!("/{ALL_SOURCES}/_update_by_query?wait_for_completion=false");

    // User without source rights is rejected before starting any task or reading documents.
    for (method, path, body) in [
        ("POST", "/_reindex", &reindex_body),
        ("POST", "/_reindex?wait_for_completion=false", &reindex_body),
        ("POST", delete_path.as_str(), &delete_body),
        ("POST", update_path.as_str(), &update_body),
    ] {
        let (status, answer) = s
            .call_as(Some(&no_source), s.manager, method, path, body)
            .await;
        assert_eq!(status, 403, "no_source {method} {path}: {answer}");
    }

    // User without target/write rights is rejected upfront even with wait_for_completion=false.
    for (method, path, body) in [
        ("POST", "/_reindex", &reindex_body),
        ("POST", "/_reindex?wait_for_completion=false", &reindex_body),
        ("POST", delete_async_path.as_str(), &delete_body),
        ("POST", update_async_path.as_str(), &update_body),
    ] {
        let (status, answer) = s
            .call_as(Some(&no_target), s.manager, method, path, body)
            .await;
        assert_eq!(status, 403, "no_target {method} {path}: {answer}");
    }

    // `_msearch` across nodes refuses callers without `indices:data/read/msearch` and callers
    // without read permission on the requested source indices.
    let msearch_body = SOURCES
        .iter()
        .map(|index| format!("{{\"index\":\"{index}\"}}\n{{\"query\":{{\"match_all\":{{}}}}}}\n"))
        .collect::<String>();
    let (status, answer) =
        send_msearch(&s, s.manager, &no_target, "/_msearch", &msearch_body).await;
    assert_eq!(status, 403, "no_target _msearch: {answer}");

    let (status, answer) =
        send_msearch(&s, s.manager, &no_source, "/_msearch", &msearch_body).await;
    assert!(
        status == 403
            || answer["responses"]
                .as_array()
                .is_some_and(|items| items.len() == SOURCES.len()
                    && items.iter().all(|item| item["status"] == 403)),
        "no_source _msearch: {status} {answer}"
    );

    // No documents were copied, altered, or deleted.
    assert_eq!(
        s.ok(s.manager, "GET", &format!("/{DEST}/_count"), Value::Null)
            .await["count"],
        0
    );
    for index in SOURCES {
        assert_eq!(
            s.ok(s.manager, "GET", &format!("/{index}/_count"), Value::Null)
                .await["count"],
            1
        );
    }
    s.cluster.shutdown().await;
}
