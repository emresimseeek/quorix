//! SQL and PPL queries over split indices and tables whose shard units live on different nodes.

use std::collections::BTreeSet;
use std::sync::Arc;

use quorix_cli::QuorixNode;
use quorix_common::SPLIT_INDICES_ENABLED;
use serde_json::{Value, json};

use super::cluster_jobs::{ADMIN_PASSWORD, basic};
use super::cluster_search::{ok, send};
use super::cluster_support::{Cluster, Ports, TempDir, config, stop, wait_for};

async fn bootstrap_secure_cluster(label: &str) -> (Cluster, String) {
    let cluster = Cluster::start_with(label, &["cluster_manager"], true).await;
    let engine = Arc::clone(cluster.node("a").engine().expect("engine"));
    tokio::task::spawn_blocking(move || engine.bootstrap_initial_admin(ADMIN_PASSWORD))
        .await
        .expect("task")
        .expect("admin");
    for name in cluster.alive() {
        wait_for("admin on every node", || async {
            !cluster
                .node(name)
                .engine()
                .expect("engine")
                .has_no_internal_users()
        })
        .await;
    }
    (cluster, basic("admin", ADMIN_PASSWORD))
}

async fn wait_all_units_in_sync(cluster: &Cluster, index: &str, units: u32, copies: usize) {
    wait_for("all split units in sync", || async {
        cluster.alive().iter().all(|name| {
            let Some(core) = cluster.node(name).cluster_core() else {
                return false;
            };
            let state = core.state();
            let Some(meta) = state.index_by_name(index) else {
                return false;
            };
            (0..units).all(|unit| {
                meta.unit_allocation(unit).is_some_and(|alloc| {
                    alloc.primary.is_some()
                        && alloc.in_sync.len() == copies
                        && alloc.recovering.is_empty()
                })
            })
        })
    })
    .await;
}

async fn wait_user_ready(cluster: &Cluster, auth: &str) {
    for name in cluster.alive() {
        wait_for("user on every node", || async {
            send(
                cluster.node(name),
                Some(auth),
                "GET",
                "/_plugins/_security/whoami",
                "",
                &[],
            )
            .await
            .0 == 200
        })
        .await;
    }
}

async fn create_security_user(
    cluster: &Cluster,
    admin_auth: &str,
    user: &str,
    password: &str,
    role_name: &str,
    role_body: Value,
) -> String {
    ok(
        cluster.node("a"),
        Some(admin_auth),
        "PUT",
        &format!("/_plugins/_security/api/roles/{role_name}"),
        &role_body.to_string(),
    )
    .await;
    ok(
        cluster.node("a"),
        Some(admin_auth),
        "PUT",
        &format!("/_plugins/_security/api/internalusers/{user}"),
        &json!({ "password": password }).to_string(),
    )
    .await;
    ok(
        cluster.node("a"),
        Some(admin_auth),
        "PUT",
        &format!("/_plugins/_security/api/rolesmapping/{role_name}"),
        &json!({ "users": [user] }).to_string(),
    )
    .await;
    let auth = basic(user, password);
    wait_user_ready(cluster, &auth).await;
    auth
}

async fn seed_orders(node: &QuorixNode, auth: Option<&str>) {
    let mapping = json!({
        "settings": { "number_of_shards": 3, "number_of_replicas": 0 },
        "mappings": {
            "properties": {
                "k": { "type": "keyword" },
                "n": { "type": "long" },
                "price": { "type": "double" }
            }
        }
    });
    ok(node, auth, "PUT", "/orders", &mapping.to_string()).await;
    let mut bulk = String::new();
    for i in 0..36_i64 {
        let k = ["a", "b", "c"][(i as usize) % 3];
        bulk.push_str(&format!("{{\"index\":{{\"_id\":\"ord-{i}\"}}}}\n"));
        bulk.push_str(&format!(
            "{{\"k\":\"{k}\",\"n\":{i},\"price\":{}.5}}\n",
            i * 2
        ));
    }
    let done = ok(node, auth, "POST", "/orders/_bulk?refresh=true", &bulk).await;
    assert_eq!(done["errors"], false, "{done}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn split_index_sql_and_ppl_match_single_node_and_explain_remote() {
    if !SPLIT_INDICES_ENABLED {
        eprintln!(
            "skipping split_index_sql_and_ppl_match_single_node_and_explain_remote while SPLIT_INDICES_ENABLED is false"
        );
        return;
    }
    let dir = TempDir::new("sql-split-solo");
    let mut solo_cfg = config("s", &dir, Vec::new(), Ports::default());
    solo_cfg.initial_cluster_manager_nodes = vec!["s".to_owned()];
    let solo = QuorixNode::start(solo_cfg).await.expect("start solo");
    let cluster = Cluster::start("sql-split").await;
    wait_for("solo ready", || async {
        send(&solo, None, "GET", "/", "", &[]).await.0 == 200
    })
    .await;

    seed_orders(&solo, None).await;
    seed_orders(cluster.node("a"), None).await;
    wait_all_units_in_sync(&cluster, "orders", 3, 1).await;

    // Confirm the three shard units are spread across more than one node.
    let state = cluster.node("a").cluster_core().expect("core").state();
    let meta = state.index_by_name("orders").expect("orders");
    let holders: BTreeSet<_> = (0..3)
        .filter_map(|u| meta.unit_allocation(u)?.primary.clone())
        .collect();
    assert!(holders.len() > 1, "expected split units on several nodes");

    for query in [
        "SELECT k, n, price FROM orders ORDER BY n ASC",
        "SELECT k, COUNT(*), SUM(price), AVG(price), MIN(n), MAX(n) FROM orders GROUP BY k ORDER BY k ASC",
        "SELECT n FROM orders WHERE k = 'b' AND n >= 10 ORDER BY n ASC LIMIT 5",
    ] {
        let body = json!({ "query": query }).to_string();
        let expected = ok(&solo, None, "POST", "/_plugins/_sql", &body).await;
        let actual = ok(cluster.node("a"), None, "POST", "/_plugins/_sql", &body).await;
        assert_eq!(actual["datarows"], expected["datarows"], "query={query}");
        assert_eq!(actual["total"], expected["total"], "query={query}");
    }

    for ppl in [
        "source=orders | sort n | fields k, n",
        "source=orders | where n >= 10 | stats count() as c by k",
    ] {
        let body = json!({ "query": ppl }).to_string();
        let expected = ok(&solo, None, "POST", "/_plugins/_ppl", &body).await;
        let actual = ok(cluster.node("a"), None, "POST", "/_plugins/_ppl", &body).await;
        assert_eq!(actual["datarows"], expected["datarows"], "ppl={ppl}");
        assert_eq!(actual["total"], expected["total"], "ppl={ppl}");
    }

    let sql_explain = ok(
        cluster.node("a"),
        None,
        "POST",
        "/_plugins/_sql/_explain",
        &json!({ "query": "SELECT k FROM orders" }).to_string(),
    )
    .await;
    let sql_text = sql_explain.to_string();
    assert!(sql_text.contains("RemoteIndexScan"), "{sql_explain}");
    assert!(sql_text.contains("\"remote\":true"), "{sql_explain}");

    let ppl_explain = ok(
        cluster.node("a"),
        None,
        "POST",
        "/_plugins/_ppl/_explain",
        &json!({ "query": "source=orders | fields k" }).to_string(),
    )
    .await;
    let ppl_text = ppl_explain.to_string();
    assert!(ppl_text.contains("RemoteIndexScan"), "{ppl_explain}");
    assert!(ppl_text.contains("\"remote\":true"), "{ppl_explain}");

    cluster.shutdown().await;
    stop(solo).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn joins_and_multi_page_scan_over_two_nodes_have_no_duplicates_or_gaps() {
    let cluster = Cluster::start_with_roles("sql-join-page", &["cluster_manager"]).await;
    let coord = cluster.node("a");

    for index in ["left_t", "right_t"] {
        ok(
            coord,
            None,
            "PUT",
            &format!("/{index}"),
            &json!({
                "settings": { "number_of_shards": 1, "number_of_replicas": 0 },
                "mappings": { "properties": {
                    "id": { "type": "long" },
                    "tag": { "type": "keyword" },
                    "label": { "type": "keyword" }
                }}
            })
            .to_string(),
        )
        .await;
    }
    let mut left_bulk = String::new();
    let mut right_bulk = String::new();
    for i in 0..20_i64 {
        left_bulk.push_str(&format!("{{\"index\":{{\"_id\":\"l-{i}\"}}}}\n"));
        left_bulk.push_str(&format!("{{\"id\":{i},\"tag\":\"t-{}\"}}\n", i % 4));
        right_bulk.push_str(&format!("{{\"index\":{{\"_id\":\"r-{i}\"}}}}\n"));
        right_bulk.push_str(&format!("{{\"id\":{i},\"label\":\"lbl-{i}\"}}\n"));
    }
    ok(
        coord,
        None,
        "POST",
        "/left_t/_bulk?refresh=true",
        &left_bulk,
    )
    .await;
    ok(
        coord,
        None,
        "POST",
        "/right_t/_bulk?refresh=true",
        &right_bulk,
    )
    .await;
    cluster.wait_in_sync("left_t", 1).await;
    cluster.wait_in_sync("right_t", 1).await;

    let joined = ok(
        coord,
        None,
        "POST",
        "/_plugins/_sql",
        &json!({
            "query": "SELECT l.id, l.tag, r.label FROM left_t l JOIN right_t r ON l.id = r.id ORDER BY l.id ASC"
        })
        .to_string(),
    )
    .await;
    let rows = joined["datarows"].as_array().expect("datarows");
    assert_eq!(rows.len(), 20, "{joined}");
    assert_eq!(rows[0][0], 0);
    assert_eq!(rows[19][0], 19);

    let ppl_joined = ok(
        coord,
        None,
        "POST",
        "/_plugins/_ppl",
        &json!({
            "query": "source=left_t | join type=inner left=l right=r on l.id = r.id right_t | fields id, tag, label"
        })
        .to_string(),
    )
    .await;
    assert_eq!(ppl_joined["total"], 20, "{ppl_joined}");

    // Index >1024 rows into a single remote unit so paging crosses multiple Arrow IPC pages.
    ok(
        coord,
        None,
        "PUT",
        "/big_idx",
        &json!({
            "settings": { "number_of_shards": 1, "number_of_replicas": 0 },
            "mappings": { "properties": { "id": { "type": "long" } } }
        })
        .to_string(),
    )
    .await;
    let total_docs = 1205_i64;
    let mut big_bulk = String::new();
    for i in 0..total_docs {
        big_bulk.push_str(&format!("{{\"index\":{{\"_id\":\"b-{i}\"}}}}\n"));
        big_bulk.push_str(&format!("{{\"id\":{i}}}\n"));
    }
    let done = ok(
        coord,
        None,
        "POST",
        "/big_idx/_bulk?refresh=true",
        &big_bulk,
    )
    .await;
    assert_eq!(done["errors"], false, "{done}");
    cluster.wait_in_sync("big_idx", 1).await;

    let scanned = ok(
        coord,
        None,
        "POST",
        "/_plugins/_sql",
        &json!({ "query": "SELECT id FROM big_idx ORDER BY id ASC" }).to_string(),
    )
    .await;
    let ids: Vec<i64> = scanned["datarows"]
        .as_array()
        .expect("datarows")
        .iter()
        .map(|row| row[0].as_i64().expect("id"))
        .collect();
    let expected: Vec<i64> = (0..total_docs).collect();
    assert_eq!(ids, expected);

    cluster.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn dls_fls_and_permissions_are_enforced_on_remote_nodes() {
    let (cluster, admin_auth) = bootstrap_secure_cluster("sql-dls-fls").await;
    let coord = cluster.node("a");

    ok(
        coord,
        Some(&admin_auth),
        "PUT",
        "/sec_idx",
        &json!({
            "settings": { "number_of_shards": 1, "number_of_replicas": 0 },
            "mappings": { "properties": {
                "id": { "type": "long" },
                "tenant": { "type": "keyword" },
                "val": { "type": "keyword" },
                "secret": { "type": "keyword" }
            }}
        })
        .to_string(),
    )
    .await;
    let mut bulk = String::new();
    for (id, tenant, val, secret) in [
        (1, "alpha", "ok-1", "s-1"),
        (2, "beta", "hidden-row", "s-2"),
        (3, "alpha", "ok-3", "s-3"),
    ] {
        bulk.push_str(&format!("{{\"index\":{{\"_id\":\"d-{id}\"}}}}\n"));
        bulk.push_str(&format!(
            "{{\"id\":{id},\"tenant\":\"{tenant}\",\"val\":\"{val}\",\"secret\":\"{secret}\"}}\n"
        ));
    }
    ok(
        coord,
        Some(&admin_auth),
        "POST",
        "/sec_idx/_bulk?refresh=true",
        &bulk,
    )
    .await;
    cluster.wait_in_sync("sec_idx", 1).await;

    let reader_auth = create_security_user(
        &cluster,
        &admin_auth,
        "reader",
        "ReaderPass1!",
        "alpha_reader",
        json!({
            "cluster_permissions": ["cluster:admin/opensearch/ppl"],
            "index_permissions": [{
                "index_patterns": ["sec_idx"],
                "allowed_actions": ["indices:data/read/search"],
                "dls": "{\"term\":{\"tenant\":\"alpha\"}}",
                "fls": ["id", "tenant", "val"]
            }]
        }),
    )
    .await;
    let outsider_auth = create_security_user(
        &cluster,
        &admin_auth,
        "outsider",
        "OutsiderPass1!",
        "no_sec_idx",
        json!({
            "cluster_permissions": ["cluster:admin/opensearch/ppl"],
            "index_permissions": [{
                "index_patterns": ["other_idx"],
                "allowed_actions": ["indices:data/read/search"]
            }]
        }),
    )
    .await;

    let sql_res = ok(
        coord,
        Some(&reader_auth),
        "POST",
        "/_plugins/_sql",
        &json!({ "query": "SELECT * FROM sec_idx ORDER BY id ASC" }).to_string(),
    )
    .await;
    let text = sql_res.to_string();
    assert!(!text.contains("beta"), "DLS leaked beta row: {sql_res}");
    assert!(
        !text.contains("s-1") && !text.contains("s-3"),
        "FLS leaked secret: {sql_res}"
    );
    assert_eq!(sql_res["total"], 2, "{sql_res}");
    let mut columns: Vec<&str> = sql_res["schema"]
        .as_array()
        .expect("schema")
        .iter()
        .filter_map(|c| c["name"].as_str())
        .filter(|name| *name != "_score")
        .collect();
    columns.sort_unstable();
    assert_eq!(columns, ["id", "tenant", "val"], "{sql_res}");

    let ppl_res = ok(
        coord,
        Some(&reader_auth),
        "POST",
        "/_plugins/_ppl",
        &json!({ "query": "source=sec_idx | fields id, tenant, val" }).to_string(),
    )
    .await;
    assert_eq!(ppl_res["total"], 2, "{ppl_res}");
    assert!(!ppl_res.to_string().contains("beta"), "{ppl_res}");

    let (status, denied) = send(
        coord,
        Some(&outsider_auth),
        "POST",
        "/_plugins/_sql",
        &json!({ "query": "SELECT id FROM sec_idx" }).to_string(),
        &[],
    )
    .await;
    assert_eq!(status, 403, "{denied}");

    cluster.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn lost_node_fails_without_partial_answer_and_replica_serves_query() {
    let mut cluster = Cluster::start_with_roles("sql-node-loss", &["cluster_manager"]).await;
    cluster.create("a", "no_rep", 0).await;
    cluster.create("a", "with_rep", 1).await;
    for i in 0..5 {
        cluster
            .put(
                "a",
                "no_rep",
                &format!("n-{i}"),
                &format!(r#"{{"id":{i}}}"#),
            )
            .await;
        cluster
            .put(
                "a",
                "with_rep",
                &format!("r-{i}"),
                &format!(r#"{{"id":{i}}}"#),
            )
            .await;
    }
    let lost = cluster.wait_in_sync("no_rep", 1).await;
    cluster.wait_in_sync("with_rep", 2).await;
    ok(cluster.node("a"), None, "POST", "/_refresh", "").await;

    cluster.stop(lost).await;

    let (status, err) = send(
        cluster.node("a"),
        None,
        "POST",
        "/_plugins/_sql",
        &json!({ "query": "SELECT id FROM no_rep" }).to_string(),
        &[],
    )
    .await;
    assert!(
        !(200..300).contains(&status),
        "expected failure: {status} {err}"
    );

    let survived = ok(
        cluster.node("a"),
        None,
        "POST",
        "/_plugins/_sql",
        &json!({ "query": "SELECT id FROM with_rep ORDER BY id ASC" }).to_string(),
    )
    .await;
    assert_eq!(survived["total"], 5, "{survived}");

    cluster.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn cursor_pagination_works_over_remote_tables_and_stays_bound_to_user() {
    let (cluster, admin_auth) = bootstrap_secure_cluster("sql-cursor").await;
    let coord = cluster.node("a");

    ok(
        coord,
        Some(&admin_auth),
        "PUT",
        "/cur_idx",
        &json!({
            "settings": { "number_of_shards": 1, "number_of_replicas": 0 },
            "mappings": { "properties": { "id": { "type": "long" } } }
        })
        .to_string(),
    )
    .await;
    let mut bulk = String::new();
    for i in 0..5_i64 {
        bulk.push_str(&format!("{{\"index\":{{\"_id\":\"c-{i}\"}}}}\n"));
        bulk.push_str(&format!("{{\"id\":{i}}}\n"));
    }
    ok(
        coord,
        Some(&admin_auth),
        "POST",
        "/cur_idx/_bulk?refresh=true",
        &bulk,
    )
    .await;
    let holder = cluster.wait_in_sync("cur_idx", 1).await;
    let holder_prefix = format!("{}~", cluster.id(holder).as_str());

    let role = json!({
        "index_permissions": [{
            "index_patterns": ["cur_idx"],
            "allowed_actions": ["indices:data/read/search"]
        }]
    });
    let alice = create_security_user(
        &cluster,
        &admin_auth,
        "alice",
        "AlicePass1!",
        "cur_role",
        role.clone(),
    )
    .await;
    let bob = create_security_user(
        &cluster,
        &admin_auth,
        "bob",
        "BobPass1!",
        "cur_role_b",
        role,
    )
    .await;

    let page1 = ok(
        coord,
        Some(&alice),
        "POST",
        "/_plugins/_sql",
        &json!({
            "query": "SELECT id FROM cur_idx ORDER BY id ASC",
            "fetch_size": 2
        })
        .to_string(),
    )
    .await;
    let cursor = page1["cursor"].as_str().expect("cursor").to_owned();
    assert!(
        cursor.starts_with(&holder_prefix),
        "expected holder prefix {holder_prefix}: {cursor}"
    );

    // Foreign user cannot fetch or close Alice's cursor from another node.
    let (bob_status, _) = send(
        cluster.node("b"),
        Some(&bob),
        "POST",
        "/_plugins/_sql",
        &json!({ "cursor": cursor }).to_string(),
        &[],
    )
    .await;
    assert_eq!(bob_status, 400);
    let bob_close = ok(
        cluster.node("b"),
        Some(&bob),
        "POST",
        "/_plugins/_sql/close",
        &json!({ "cursor": cursor }).to_string(),
    )
    .await;
    assert_eq!(bob_close["succeeded"], false);

    let mut seen: Vec<i64> = page1["datarows"]
        .as_array()
        .expect("rows")
        .iter()
        .map(|r| r[0].as_i64().expect("id"))
        .collect();
    let mut next = Some(cursor);
    while let Some(tok) = next {
        let page = ok(
            cluster.node("b"),
            Some(&alice),
            "POST",
            "/_plugins/_sql",
            &json!({ "cursor": tok }).to_string(),
        )
        .await;
        for row in page["datarows"].as_array().expect("rows") {
            seen.push(row[0].as_i64().expect("id"));
        }
        next = page["cursor"].as_str().map(str::to_owned);
    }
    assert_eq!(seen, vec![0, 1, 2, 3, 4]);

    let opened = ok(
        coord,
        Some(&alice),
        "POST",
        "/_plugins/_sql",
        &json!({
            "query": "SELECT id FROM cur_idx ORDER BY id ASC",
            "fetch_size": 2
        })
        .to_string(),
    )
    .await;
    let close_tok = opened["cursor"].as_str().expect("cursor").to_owned();
    let closed = ok(
        cluster.node("b"),
        Some(&alice),
        "POST",
        "/_plugins/_sql/close",
        &json!({ "cursor": close_tok }).to_string(),
    )
    .await;
    assert_eq!(closed["succeeded"], true);

    cluster.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn masking_single_holder_agg_and_non_concrete_targets_match_solo() {
    let dir = TempDir::new("sql-parity-solo");
    let mut solo_cfg = config("s", &dir, Vec::new(), Ports::default());
    solo_cfg.initial_cluster_manager_nodes = vec!["s".to_owned()];
    let solo = QuorixNode::start(solo_cfg).await.expect("start solo");
    wait_for("solo ready", || async {
        send(&solo, None, "GET", "/", "", &[]).await.0 == 200
    })
    .await;

    let (cluster, admin_auth) = bootstrap_secure_cluster("sql-mask-parity").await;
    let coord = cluster.node("a");

    // Field masking over two data nodes (coordinator `a` holds no data; 3 shards split across b/c).
    if SPLIT_INDICES_ENABLED {
        ok(
            coord,
            Some(&admin_auth),
            "PUT",
            "/mask_idx",
            &json!({
                "settings": { "number_of_shards": 3, "number_of_replicas": 0 },
                "mappings": { "properties": {
                    "id": { "type": "long" },
                    "k": { "type": "keyword" },
                    "mail": { "type": "keyword" }
                }}
            })
            .to_string(),
        )
        .await;
        let mut mask_bulk = String::new();
        for i in 0..12_i64 {
            let mail = if i % 2 == 0 {
                "ada@example.org"
            } else {
                "bob@example.org"
            };
            mask_bulk.push_str(&format!("{{\"index\":{{\"_id\":\"m-{i}\"}}}}\n"));
            mask_bulk.push_str(&format!(
                "{{\"id\":{i},\"k\":\"k-{}\",\"mail\":\"{mail}\"}}\n",
                i % 3
            ));
        }
        ok(
            coord,
            Some(&admin_auth),
            "POST",
            "/mask_idx/_bulk?refresh=true",
            &mask_bulk,
        )
        .await;
        wait_all_units_in_sync(&cluster, "mask_idx", 3, 1).await;
        let mask_state = coord.cluster_core().expect("core").state();
        let mask_meta = mask_state.index_by_name("mask_idx").expect("mask_idx");
        let mask_holders: BTreeSet<_> = (0..3)
            .filter_map(|u| mask_meta.unit_allocation(u)?.primary.clone())
            .collect();
        assert!(mask_holders.len() > 1, "expected mask_idx across two nodes");

        let masked_auth = create_security_user(
            &cluster,
            &admin_auth,
            "masked_user",
            "MaskedPass1!",
            "masked_role",
            json!({
                "cluster_permissions": ["cluster:admin/opensearch/ppl"],
                "index_permissions": [{
                    "index_patterns": ["mask_idx"],
                    "allowed_actions": ["indices:data/read/search"],
                    "masked_fields": ["mail"]
                }]
            }),
        )
        .await;
        let masked_sql = ok(
            coord,
            Some(&masked_auth),
            "POST",
            "/_plugins/_sql",
            &json!({ "query": "SELECT id, mail FROM mask_idx ORDER BY id ASC" }).to_string(),
        )
        .await;
        let masked_text = masked_sql.to_string();
        assert!(!masked_text.contains("ada@example.org"), "{masked_sql}");
        assert!(!masked_text.contains("bob@example.org"), "{masked_sql}");
        assert_eq!(masked_sql["total"], 12, "{masked_sql}");
        let masked_ppl = ok(
            coord,
            Some(&masked_auth),
            "POST",
            "/_plugins/_ppl",
            &json!({ "query": "source=mask_idx | fields id, mail" }).to_string(),
        )
        .await;
        assert!(
            !masked_ppl.to_string().contains("ada@example.org"),
            "{masked_ppl}"
        );
        assert!(
            !masked_ppl.to_string().contains("bob@example.org"),
            "{masked_ppl}"
        );
    }

    // Single-holder aggregation forwarded to the node holding all shards.
    for (target, auth) in [(&solo, None), (coord, Some(admin_auth.as_str()))] {
        ok(
            target,
            auth,
            "PUT",
            "/agg_idx",
            &json!({
                "settings": { "number_of_shards": 1, "number_of_replicas": 0 },
                "mappings": { "properties": {
                    "k": { "type": "keyword" },
                    "n": { "type": "long" }
                }}
            })
            .to_string(),
        )
        .await;
        ok(
            target,
            auth,
            "POST",
            "/agg_idx/_bulk?refresh=true",
            "{\"index\":{\"_id\":\"a-1\"}}\n{\"k\":\"x\",\"n\":10}\n\
             {\"index\":{\"_id\":\"a-2\"}}\n{\"k\":\"y\",\"n\":20}\n\
             {\"index\":{\"_id\":\"a-3\"}}\n{\"k\":\"x\",\"n\":30}\n",
        )
        .await;
    }
    let agg_holder = cluster.wait_in_sync("agg_idx", 1).await;
    assert_ne!(agg_holder, "a");
    let agg_body = json!({
        "query": "SELECT k, COUNT(*), SUM(n), AVG(n) FROM agg_idx GROUP BY k ORDER BY k ASC"
    })
    .to_string();
    let expected_agg = ok(&solo, None, "POST", "/_plugins/_sql", &agg_body).await;
    let actual_agg = ok(
        coord,
        Some(&admin_auth),
        "POST",
        "/_plugins/_sql",
        &agg_body,
    )
    .await;
    assert_eq!(actual_agg["datarows"], expected_agg["datarows"]);
    assert_eq!(actual_agg["total"], expected_agg["total"]);

    // Parameterized SQL forwarded to the single node holding all shards.
    let param_body = json!({
        "query": "SELECT k, COUNT(*), SUM(n) FROM agg_idx WHERE k = ? GROUP BY k",
        "parameters": [{ "type": "string", "value": "x" }]
    })
    .to_string();
    let expected_param = ok(&solo, None, "POST", "/_plugins/_sql", &param_body).await;
    let actual_param = ok(
        coord,
        Some(&admin_auth),
        "POST",
        "/_plugins/_sql",
        &param_body,
    )
    .await;
    assert_eq!(actual_param["datarows"], expected_param["datarows"]);
    assert_eq!(actual_param["total"], 1, "{actual_param}");

    // Aliases (with filter), data streams, and wildcards in FROM / source= answer rows matching solo.
    for (target, auth) in [(&solo, None), (coord, Some(admin_auth.as_str()))] {
        ok(
            target,
            auth,
            "PUT",
            "/al_base",
            &json!({
                "settings": { "number_of_shards": 1, "number_of_replicas": 0 },
                "aliases": { "al_alias": { "filter": { "term": { "tag": "keep" } } } },
                "mappings": { "properties": {
                    "id": { "type": "long" },
                    "tag": { "type": "keyword" }
                }}
            })
            .to_string(),
        )
        .await;
        ok(
            target,
            auth,
            "POST",
            "/al_base/_bulk?refresh=true",
            "{\"index\":{\"_id\":\"al-1\"}}\n{\"id\":1,\"tag\":\"keep\"}\n\
             {\"index\":{\"_id\":\"al-2\"}}\n{\"id\":2,\"tag\":\"drop\"}\n",
        )
        .await;
        ok(
            target,
            auth,
            "PUT",
            "/_index_template/ds_tpl",
            &json!({
                "index_patterns": ["ds_logs*"],
                "data_stream": {},
                "template": {
                    "settings": { "number_of_shards": 1, "number_of_replicas": 0 },
                    "mappings": { "properties": { "@timestamp": { "type": "date" }, "id": { "type": "long" } } }
                }
            })
            .to_string(),
        )
        .await;
        ok(target, auth, "PUT", "/_data_stream/ds_logs", "").await;
        ok(
            target,
            auth,
            "POST",
            "/ds_logs/_bulk?refresh=true",
            "{\"create\":{}}\n{\"@timestamp\":\"2026-01-01T00:00:00Z\",\"id\":10}\n\
             {\"create\":{}}\n{\"@timestamp\":\"2026-01-02T00:00:00Z\",\"id\":11}\n",
        )
        .await;
        for (idx, doc_id) in [("wc_1", 100_i64), ("wc_2", 200_i64)] {
            ok(
                target,
                auth,
                "PUT",
                &format!("/{idx}"),
                &json!({
                    "settings": { "number_of_shards": 1, "number_of_replicas": 0 },
                    "mappings": { "properties": { "id": { "type": "long" } } }
                })
                .to_string(),
            )
            .await;
            ok(
                target,
                auth,
                "POST",
                &format!("/{idx}/_bulk?refresh=true"),
                &format!("{{\"index\":{{\"_id\":\"w-{doc_id}\"}}}}\n{{\"id\":{doc_id}}}\n"),
            )
            .await;
        }
        ok(
            target,
            auth,
            "POST",
            "/_aliases",
            &json!({
                "actions": [{ "add": { "index": "wc_2", "alias": "wc_secret_alias" } }]
            })
            .to_string(),
        )
        .await;
    }
    let ds_backing: Vec<String> = {
        let state = coord.cluster_core().expect("core").state();
        state
            .data_stream("ds_logs")
            .expect("ds_logs")
            .backing_indices
            .clone()
    };
    for idx in ["al_base", "wc_1", "wc_2"]
        .into_iter()
        .chain(ds_backing.iter().map(String::as_str))
    {
        cluster.wait_in_sync(idx, 1).await;
    }

    for (path, query, expected_total) in [
        (
            "/_plugins/_sql",
            "SELECT id FROM al_alias ORDER BY id ASC",
            1,
        ),
        (
            "/_plugins/_sql",
            "SELECT id FROM ds_logs ORDER BY id ASC",
            2,
        ),
        ("/_plugins/_sql", "SELECT id FROM wc_* ORDER BY id ASC", 2),
        ("/_plugins/_ppl", "source=al_alias | sort id | fields id", 1),
        ("/_plugins/_ppl", "source=ds_logs | sort id | fields id", 2),
        ("/_plugins/_ppl", "source=wc_* | sort id | fields id", 2),
    ] {
        let body = json!({ "query": query }).to_string();
        let (solo_status, solo_val) = send(&solo, None, "POST", path, &body, &[]).await;
        let (cluster_status, cluster_val) =
            send(coord, Some(&admin_auth), "POST", path, &body, &[]).await;
        assert_eq!(solo_status, 200, "{path} {query}: {solo_val}");
        assert_eq!(
            cluster_status, solo_status,
            "{path} {query}: {cluster_val} vs {solo_val}"
        );
        assert_eq!(cluster_val, solo_val, "{path} {query}");
        assert_eq!(
            cluster_val["total"], expected_total,
            "{path} {query}: {cluster_val}"
        );
    }

    // Rights: named forbidden index/alias/stream returns 403; wildcard omits forbidden indices.
    let limited_auth = create_security_user(
        &cluster,
        &admin_auth,
        "wc_reader",
        "WcReader1!",
        "wc_only_1",
        json!({
            "cluster_permissions": ["cluster:admin/opensearch/ppl"],
            "index_permissions": [{
                "index_patterns": ["wc_1"],
                "allowed_actions": ["indices:data/read/search"]
            }]
        }),
    )
    .await;
    for query in [
        "SELECT id FROM wc_2",
        "SELECT id FROM wc_secret_alias",
        "SELECT id FROM ds_logs",
    ] {
        let (status, body) = send(
            coord,
            Some(&limited_auth),
            "POST",
            "/_plugins/_sql",
            &json!({ "query": query }).to_string(),
            &[],
        )
        .await;
        assert_eq!(status, 403, "{query}: {body}");
    }
    let wc_sql_limited = ok(
        coord,
        Some(&limited_auth),
        "POST",
        "/_plugins/_sql",
        &json!({ "query": "SELECT id FROM wc_* ORDER BY id ASC" }).to_string(),
    )
    .await;
    assert_eq!(wc_sql_limited["total"], 1, "{wc_sql_limited}");
    assert_eq!(wc_sql_limited["datarows"], json!([[100]]));
    let wc_ppl_limited = ok(
        coord,
        Some(&limited_auth),
        "POST",
        "/_plugins/_ppl",
        &json!({ "query": "source=wc_* | fields id" }).to_string(),
    )
    .await;
    assert_eq!(wc_ppl_limited["total"], 1, "{wc_ppl_limited}");
    assert_eq!(wc_ppl_limited["datarows"], json!([[100]]));

    cluster.shutdown().await;
    stop(solo).await;
}
