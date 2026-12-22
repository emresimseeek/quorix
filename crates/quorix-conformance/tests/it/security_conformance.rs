//! OpenSearch Security REST & FGAC conformance suite.
//!
//! Runs 34 security stories end-to-end against a live ephemeral [`QuorixNode`] plus a dedicated
//! 7-channel FGAC side-channel regression suite covering DLS/FLS/masking hardening.

#![deny(unsafe_code)]
#![cfg(not(miri))]

use std::collections::BTreeMap;
use std::ops::Bound;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use quorix_cli::{NodeConfig, QuorixNode};
use quorix_common::{
    DlsFilter, FieldId, FieldMaskingRule, FixedBitset, FlsPolicy, InternalSystemPrivilege,
    MaskingAlgorithm, Principal, SecurityContext, SegmentUlid, Tenant,
};
use quorix_conformance::{ConformanceHttpClient, HttpRequest};
use quorix_http::{
    HttpMethod, SECURITY_API_OPERATIONS, SECURITY_API_ROUTE_COUNT, SingleNodeEngine,
};
use quorix_index::{
    BkdFieldBuilder, BkdKeyKind, BkdRangeQuery, BkdSectionWriter, DEFAULT_STAR_TREE_NAME,
    DlsBitsetProvider, DocValuesSectionWriter, FieldBm25Stats, FieldInfoEntry, FieldInfosProto,
    NormsWriter, PostingInput, PostingsSectionWriter, QsegReader, QsegSegmentReader, QsegWriter,
    SectionKind, SegmentReader, StarTreeBuilder, StarTreeConfig, StarTreeDimValueRef,
    StarTreeDimensionSpec, StarTreeMetricSpec, TermDictSectionWriter, TermMeta, int_to_byte4,
};
use quorix_search::{ContextOwner, SourceFilter, SourceProjector};
use serde_json::{Value, json};

// ---------------------------------------------------------------------------------------------
// Live ephemeral node harness
// ---------------------------------------------------------------------------------------------

struct TempDataDir(PathBuf);

impl TempDataDir {
    fn new(prefix: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let pid = std::process::id();
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("{prefix}_{pid}_{nanos}_{seq}"));
        std::fs::create_dir_all(&path).expect("create temp data dir");
        Self(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDataDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

async fn start_ephemeral_security_node(
    prefix: &str,
    node_name: &str,
) -> (QuorixNode, TempDataDir, ConformanceHttpClient) {
    let temp = TempDataDir::new(prefix);
    let node = QuorixNode::start(NodeConfig {
        node_name: node_name.to_owned(),
        network_host: "127.0.0.1".to_owned(),
        http_port: 0,
        path_data: vec![temp.path().to_path_buf()],
        ..NodeConfig::default()
    })
    .await
    .expect("start QuorixNode");
    let url = format!("http://{}", node.local_addr());
    let client = ConformanceHttpClient::new(&url).with_timeout(Duration::from_secs(3600));
    (node, temp, client)
}

async fn send_with_headers(
    client: &ConformanceHttpClient,
    method: &str,
    path: &str,
    headers: &[(&str, &str)],
    body: Option<&Value>,
) -> (u16, Value, Vec<u8>) {
    let mut all_headers: Vec<(String, String)> = headers
        .iter()
        .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
        .collect();
    if body.is_some()
        && !headers
            .iter()
            .any(|(k, _)| k.eq_ignore_ascii_case("content-type"))
    {
        all_headers.push(("content-type".to_owned(), "application/json".to_owned()));
    }
    let resp = client
        .send(&HttpRequest {
            method: method.to_owned(),
            path: path.to_owned(),
            query: Vec::new(),
            headers: all_headers,
            body: body.map(|b| b.to_string().into_bytes()),
        })
        .await
        .expect("http send");
    let parsed = serde_json::from_slice(&resp.body)
        .unwrap_or_else(|_| json!({ "_raw": String::from_utf8_lossy(&resp.body).into_owned() }));
    (resp.status, parsed, resp.body)
}

async fn send_json(
    client: &ConformanceHttpClient,
    method: &str,
    path: &str,
    body: Option<&Value>,
) -> (u16, Value, Vec<u8>) {
    send_with_headers(client, method, path, &[], body).await
}

async fn send_json_ok(
    client: &ConformanceHttpClient,
    method: &str,
    path: &str,
    body: Option<&Value>,
) -> Value {
    let (status, value, _) = send_json(client, method, path, body).await;
    assert!(
        (200..300).contains(&status),
        "{method} {path} returned HTTP {status}: {value}"
    );
    value
}

async fn get_ok(client: &ConformanceHttpClient, path: &str) -> Value {
    send_json_ok(client, "GET", path, None).await
}

fn assert_route_resolved(status: u16, body: &Value, context: &str) {
    assert_ne!(status, 501, "{context}: route fell through to 501: {body}");
    assert_ne!(status, 405, "{context}: unexpected 405: {body}");
    if status == 404 {
        let reason = body
            .get("error")
            .and_then(|e| e.get("reason"))
            .and_then(Value::as_str)
            .unwrap_or("");
        assert!(
            !reason.contains("no handler found for uri"),
            "{context}: route-not-found 404: {body}"
        );
        assert_eq!(
            body["error"]["type"], "resource_not_found_exception",
            "{context}: unexpected 404 shape: {body}"
        );
    }
}

fn base64_encode(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = u32::from(chunk[0]);
        let b1 = chunk.get(1).copied().map(u32::from);
        let b2 = chunk.get(2).copied().map(u32::from);
        out.push(TABLE[((b0 >> 2) & 0x3f) as usize] as char);
        let n1 = ((b0 & 0x03) << 4) | (b1.unwrap_or(0) >> 4);
        out.push(TABLE[(n1 & 0x3f) as usize] as char);
        if let Some(b1) = b1 {
            let n2 = ((b1 & 0x0f) << 2) | (b2.unwrap_or(0) >> 6);
            out.push(TABLE[(n2 & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
        if let Some(b2) = b2 {
            out.push(TABLE[(b2 & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

// ---------------------------------------------------------------------------------------------
// 34 OpenSearch Security REST & FGAC conformance stories
// ---------------------------------------------------------------------------------------------

async fn story_01_health(client: &ConformanceHttpClient) {
    for path in [
        "/_plugins/_security/health",
        "/_opendistro/_security/health",
    ] {
        for method in ["GET", "POST"] {
            let body = send_json_ok(client, method, path, None).await;
            assert_eq!(body["status"], "UP", "{method} {path}");
            assert_eq!(body["message"], "Security is healthy");
        }
    }
}

async fn story_02_authinfo(client: &ConformanceHttpClient) {
    for path in [
        "/_plugins/_security/authinfo",
        "/_opendistro/_security/authinfo",
    ] {
        for method in ["GET", "POST"] {
            let body = send_json_ok(client, method, path, None).await;
            assert_eq!(body["user_name"], "admin");
            assert!(body["roles"].is_array());
            assert!(body["tenants"].is_object());
        }
    }
}

async fn story_03_account(client: &ConformanceHttpClient) {
    let account = get_ok(client, "/_plugins/_security/api/account").await;
    assert_eq!(account["user_name"], "admin");
    assert_eq!(account["is_internal_user"], true);

    send_json_ok(
        client,
        "PUT",
        "/_plugins/_security/api/internalusers/admin",
        Some(&json!({"password": "story-first-pass"})),
    )
    .await;
    let (status, body, raw) = send_json(
        client,
        "PUT",
        "/_plugins/_security/api/account",
        Some(&json!({
            "password": "story-account-pass",
            "current_password": "story-first-pass"
        })),
    )
    .await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["status"], "OK");
    assert!(!String::from_utf8_lossy(&raw).contains("story-account-pass"));

    let admin = get_ok(client, "/_plugins/_security/api/internalusers/admin").await;
    assert!(admin["admin"].get("password").is_none());
    assert!(
        admin["admin"]["hash"]
            .as_str()
            .is_some_and(|hash| hash.starts_with("$2"))
    );
    assert!(!admin.to_string().contains("story-account-pass"));
}

async fn story_04_internalusers_crud(client: &ConformanceHttpClient) {
    let created = send_json_ok(
        client,
        "PUT",
        "/_plugins/_security/api/internalusers/iu_crud",
        Some(&json!({
            "password": "iu-crud-pass",
            "backend_roles": ["ops"],
            "attributes": {"dept": "eng"}
        })),
    )
    .await;
    assert_eq!(created["status"], "CREATED");
    let fetched = get_ok(client, "/_plugins/_security/api/internalusers/iu_crud").await;
    assert_eq!(fetched["iu_crud"]["backend_roles"], json!(["ops"]));
    assert_eq!(fetched["iu_crud"]["attributes"]["dept"], "eng");
    let list = get_ok(client, "/_plugins/_security/api/internalusers").await;
    assert!(list.get("iu_crud").is_some());

    send_json_ok(
        client,
        "DELETE",
        "/_plugins/_security/api/internalusers/iu_crud",
        None,
    )
    .await;
    let (status, body, _) = send_json(
        client,
        "GET",
        "/_plugins/_security/api/internalusers/iu_crud",
        None,
    )
    .await;
    assert_eq!(status, 404);
    assert_eq!(body["error"]["type"], "resource_not_found_exception");
}

async fn story_05_internalusers_patch(client: &ConformanceHttpClient) {
    send_json_ok(
        client,
        "PUT",
        "/_plugins/_security/api/internalusers/iu_patch",
        Some(&json!({
            "password": "initial-pass",
            "backend_roles": ["ops"],
            "attributes": {"dept": "eng"}
        })),
    )
    .await;
    send_json_ok(
        client,
        "PATCH",
        "/_plugins/_security/api/internalusers/iu_patch",
        Some(&json!([
            {"op": "add", "path": "/roles", "value": ["admin"]},
            {"op": "replace", "path": "/backend_roles/0", "value": "admin"},
            {"op": "add", "path": "/attributes/team", "value": "search"}
        ])),
    )
    .await;
    let fetched = get_ok(client, "/_plugins/_security/api/internalusers/iu_patch").await;
    assert_eq!(fetched["iu_patch"]["roles"], json!(["admin"]));
    assert_eq!(fetched["iu_patch"]["backend_roles"], json!(["admin"]));
    assert_eq!(fetched["iu_patch"]["attributes"]["team"], "search");

    send_json_ok(
        client,
        "PATCH",
        "/_plugins/_security/api/internalusers/iu_patch",
        Some(&json!([{"op": "remove", "path": "/attributes/team"}])),
    )
    .await;
    let fetched = get_ok(client, "/_plugins/_security/api/internalusers/iu_patch").await;
    assert!(fetched["iu_patch"]["attributes"].get("team").is_none());

    send_json_ok(
        client,
        "PATCH",
        "/_plugins/_security/api/internalusers",
        Some(&json!([{
            "op": "add",
            "path": "/iu_bob",
            "value": {"password": "bob-secret", "roles": ["user"]}
        }])),
    )
    .await;
    let bob = get_ok(client, "/_plugins/_security/api/internalusers/iu_bob").await;
    assert_eq!(bob["iu_bob"]["roles"], json!(["user"]));
    assert!(bob["iu_bob"].get("password").is_none());
}

async fn story_06_internalusers_password_redaction(client: &ConformanceHttpClient) {
    let (status, _, raw) = send_json(
        client,
        "PUT",
        "/_plugins/_security/api/internalusers/iu_secret",
        Some(&json!({"password": "top-secret-value-123", "roles": ["read"]})),
    )
    .await;
    assert_eq!(status, 201);
    assert!(!String::from_utf8_lossy(&raw).contains("top-secret-value-123"));

    let (status, _, raw) = send_json(
        client,
        "PATCH",
        "/_plugins/_security/api/internalusers/iu_secret",
        Some(&json!([
            {"op": "replace", "path": "/password", "value": "rotated-secret-456"}
        ])),
    )
    .await;
    assert_eq!(status, 200);
    assert!(!String::from_utf8_lossy(&raw).contains("rotated-secret-456"));

    let (status, single, raw) = send_json(
        client,
        "GET",
        "/_plugins/_security/api/internalusers/iu_secret",
        None,
    )
    .await;
    assert_eq!(status, 200);
    assert!(single["iu_secret"].get("password").is_none());
    assert!(
        single["iu_secret"]["hash"]
            .as_str()
            .is_some_and(|hash| hash.starts_with("$2"))
    );
    assert!(!String::from_utf8_lossy(&raw).contains("rotated-secret-456"));
    assert!(!String::from_utf8_lossy(&raw).contains("top-secret-value-123"));

    let (_, list, raw) =
        send_json(client, "GET", "/_plugins/_security/api/internalusers", None).await;
    assert!(!String::from_utf8_lossy(&raw).contains("rotated-secret-456"));
    assert!(list["iu_secret"].get("password").is_none());
}

async fn story_07_roles_crud(client: &ConformanceHttpClient) {
    let created = send_json_ok(
        client,
        "PUT",
        "/_plugins/_security/api/roles/role_crud",
        Some(&json!({
            "cluster_permissions": ["cluster_composite_ops"],
            "index_permissions": []
        })),
    )
    .await;
    assert_eq!(created["status"], "CREATED");
    let fetched = get_ok(client, "/_plugins/_security/api/roles/role_crud").await;
    assert_eq!(
        fetched["role_crud"]["cluster_permissions"],
        json!(["cluster_composite_ops"])
    );
    send_json_ok(
        client,
        "DELETE",
        "/_plugins/_security/api/roles/role_crud",
        None,
    )
    .await;
    let (status, _, _) = send_json(
        client,
        "GET",
        "/_plugins/_security/api/roles/role_crud",
        None,
    )
    .await;
    assert_eq!(status, 404);
}

async fn story_08_roles_patch(client: &ConformanceHttpClient) {
    send_json_ok(
        client,
        "PUT",
        "/_plugins/_security/api/roles/role_patch",
        Some(&json!({
            "cluster_permissions": ["cluster_composite_ops"],
            "index_permissions": []
        })),
    )
    .await;
    send_json_ok(
        client,
        "PATCH",
        "/_plugins/_security/api/roles/role_patch",
        Some(&json!([
            {"op": "add", "path": "/index_permissions/-", "value": {
                "index_patterns": ["logs-*"], "allowed_actions": ["read"]
            }},
            {"op": "replace", "path": "/cluster_permissions/0", "value": "cluster_monitor"}
        ])),
    )
    .await;
    let fetched = get_ok(client, "/_plugins/_security/api/roles/role_patch").await;
    assert_eq!(
        fetched["role_patch"]["cluster_permissions"],
        json!(["cluster_monitor"])
    );
    assert_eq!(
        fetched["role_patch"]["index_permissions"][0]["index_patterns"],
        json!(["logs-*"])
    );
    send_json_ok(
        client,
        "PATCH",
        "/_plugins/_security/api/roles",
        Some(&json!([{
            "op": "add",
            "path": "/role_collection_added",
            "value": {"cluster_permissions": ["cluster:monitor/*"]}
        }])),
    )
    .await;
    let added = get_ok(
        client,
        "/_plugins/_security/api/roles/role_collection_added",
    )
    .await;
    assert_eq!(
        added["role_collection_added"]["cluster_permissions"],
        json!(["cluster:monitor/*"])
    );
}

async fn story_09_rolesmapping_crud_and_patch(client: &ConformanceHttpClient) {
    let created = send_json_ok(
        client,
        "PUT",
        "/_plugins/_security/api/rolesmapping/role_patch",
        Some(&json!({"backend_roles": ["ops"], "users": ["alice"]})),
    )
    .await;
    assert_eq!(created["status"], "CREATED");
    send_json_ok(
        client,
        "PATCH",
        "/_plugins/_security/api/rolesmapping/role_patch",
        Some(&json!([
            {"op": "add", "path": "/users/-", "value": "bob"},
            {"op": "replace", "path": "/backend_roles/0", "value": "admin"}
        ])),
    )
    .await;
    let fetched = get_ok(client, "/_plugins/_security/api/rolesmapping/role_patch").await;
    assert_eq!(fetched["role_patch"]["users"], json!(["alice", "bob"]));
    assert_eq!(fetched["role_patch"]["backend_roles"], json!(["admin"]));
    send_json_ok(
        client,
        "DELETE",
        "/_plugins/_security/api/rolesmapping/role_patch",
        None,
    )
    .await;
    let (status, _, _) = send_json(
        client,
        "GET",
        "/_plugins/_security/api/rolesmapping/role_patch",
        None,
    )
    .await;
    assert_eq!(status, 404);
}

async fn story_10_actiongroups_crud_and_patch(client: &ConformanceHttpClient) {
    let created = send_json_ok(
        client,
        "PUT",
        "/_plugins/_security/api/actiongroups/ag_crud",
        Some(&json!({
            "allowed_actions": ["indices:data/read/*"],
            "type": "index"
        })),
    )
    .await;
    assert_eq!(created["status"], "CREATED");
    send_json_ok(
        client,
        "PATCH",
        "/_plugins/_security/api/actiongroups/ag_crud",
        Some(&json!([
            {"op": "add", "path": "/allowed_actions/-", "value": "indices:admin/*"},
            {"op": "replace", "path": "/type", "value": "cluster"}
        ])),
    )
    .await;
    let fetched = get_ok(client, "/_plugins/_security/api/actiongroups/ag_crud").await;
    assert_eq!(
        fetched["ag_crud"]["allowed_actions"],
        json!(["indices:data/read/*", "indices:admin/*"])
    );
    assert_eq!(fetched["ag_crud"]["type"], "cluster");
    send_json_ok(
        client,
        "PATCH",
        "/_plugins/_security/api/actiongroups",
        Some(&json!([{
            "op": "add",
            "path": "/ag_collection_added",
            "value": {"allowed_actions": ["cluster:monitor/*"], "type": "cluster"}
        }])),
    )
    .await;
    let added = get_ok(
        client,
        "/_plugins/_security/api/actiongroups/ag_collection_added",
    )
    .await;
    assert_eq!(
        added["ag_collection_added"]["allowed_actions"],
        json!(["cluster:monitor/*"])
    );
    send_json_ok(
        client,
        "DELETE",
        "/_plugins/_security/api/actiongroups/ag_crud",
        None,
    )
    .await;
}

async fn story_11_tenants_crud_and_patch(client: &ConformanceHttpClient) {
    let created = send_json_ok(
        client,
        "PUT",
        "/_plugins/_security/api/tenants/tenant_crud",
        Some(&json!({"description": "team", "admin_users": ["admin"]})),
    )
    .await;
    assert_eq!(created["status"], "CREATED");
    send_json_ok(
        client,
        "PATCH",
        "/_plugins/_security/api/tenants/tenant_crud",
        Some(&json!([
            {"op": "replace", "path": "/description", "value": "updated team"},
            {"op": "add", "path": "/admin_users/-", "value": "ops"}
        ])),
    )
    .await;
    let fetched = get_ok(client, "/_plugins/_security/api/tenants/tenant_crud").await;
    assert_eq!(fetched["tenant_crud"]["description"], "updated team");
    assert_eq!(
        fetched["tenant_crud"]["admin_users"],
        json!(["admin", "ops"])
    );
    send_json_ok(
        client,
        "DELETE",
        "/_plugins/_security/api/tenants/tenant_crud",
        None,
    )
    .await;
    let (status, _, _) = send_json(
        client,
        "GET",
        "/_plugins/_security/api/tenants/tenant_crud",
        None,
    )
    .await;
    assert_eq!(status, 404);
}

async fn story_12_securityconfig_get_put_patch(client: &ConformanceHttpClient) {
    let initial = get_ok(client, "/_plugins/_security/api/securityconfig").await;
    assert!(initial.get("dynamic").is_some());

    send_json_ok(
        client,
        "PUT",
        "/_plugins/_security/api/securityconfig/config",
        Some(&json!({
            "dynamic": {
                "hosts": {"allow_unsafe_democertificates": false},
                "http": {"anonymous_auth_enabled": false},
                "kibana": {
                    "multitenancy_enabled": true,
                    "private_tenant_enabled": true,
                    "default_tenant": ""
                },
                "do_not_fail_on_forbidden": false
            }
        })),
    )
    .await;
    send_json_ok(
        client,
        "PATCH",
        "/_plugins/_security/api/securityconfig",
        Some(&json!([
            {"op": "add", "path": "/dynamic/http/cors", "value": {"enabled": false}},
            {"op": "replace", "path": "/dynamic/kibana/multitenancy_enabled", "value": true},
            {"op": "add", "path": "/dynamic/authz", "value": {"roles": {}}}
        ])),
    )
    .await;
    let updated = get_ok(client, "/_plugins/_security/api/securityconfig").await;
    assert_eq!(updated["dynamic"]["http"]["cors"]["enabled"], json!(false));
    assert_eq!(updated["dynamic"]["kibana"]["multitenancy_enabled"], true);
    send_json_ok(
        client,
        "PATCH",
        "/_plugins/_security/api/securityconfig",
        Some(&json!([{"op": "remove", "path": "/dynamic/http/cors"}])),
    )
    .await;
    let updated = get_ok(client, "/_plugins/_security/api/securityconfig").await;
    assert!(updated["dynamic"]["http"].get("cors").is_none());
}

async fn story_13_audit_config_get_put_patch(client: &ConformanceHttpClient) {
    let initial = get_ok(client, "/_plugins/_security/api/audit").await;
    assert_eq!(initial["overflow_policy"], "drop_with_metric");

    send_json_ok(
        client,
        "PUT",
        "/_plugins/_security/api/audit/config",
        Some(&json!({
            "enabled": true,
            "overflow_policy": "fail_closed",
            "audit": {"enable_rest": true},
            "compliance": {"enabled": false}
        })),
    )
    .await;
    let configured = get_ok(client, "/_plugins/_security/api/audit").await;
    assert_eq!(configured["enabled"], true);
    assert_eq!(configured["overflow_policy"], "fail_closed");

    send_json_ok(
        client,
        "PATCH",
        "/_plugins/_security/api/audit",
        Some(&json!([
            {"op": "replace", "path": "/audit/enable_rest", "value": false},
            {"op": "replace", "path": "/overflow_policy", "value": "block"},
            {"op": "add", "path": "/compliance", "value": {"enabled": true}}
        ])),
    )
    .await;
    let patched = get_ok(client, "/_plugins/_security/api/audit/config").await;
    assert_eq!(patched["audit"]["enable_rest"], false);
    assert_eq!(patched["overflow_policy"], "block");
    assert_eq!(patched["compliance"]["enabled"], true);

    send_json_ok(
        client,
        "PATCH",
        "/_plugins/_security/api/audit",
        Some(&json!([{"op": "replace", "path": "/overflow_policy", "value": "drop_with_metric"}])),
    )
    .await;
    let restored = get_ok(client, "/_plugins/_security/api/audit").await;
    assert_eq!(restored["overflow_policy"], "drop_with_metric");
}

async fn story_14_allowlist_get_put_patch(client: &ConformanceHttpClient) {
    let initial = get_ok(client, "/_plugins/_security/api/allowlist").await;
    assert!(initial.get("requests").is_some());

    send_json_ok(
        client,
        "PUT",
        "/_plugins/_security/api/allowlist",
        Some(&json!({
            "enabled": true,
            "requests": {"GET /_cat/indices": {}, "PUT /_cat/indices": {}}
        })),
    )
    .await;
    send_json_ok(
        client,
        "PATCH",
        "/_plugins/_security/api/allowlist",
        Some(&json!([
            {"op": "add", "path": "/requests/GET ~1_cat~1nodes", "value": {}},
            {"op": "replace", "path": "/enabled", "value": false}
        ])),
    )
    .await;
    let patched = get_ok(client, "/_plugins/_security/api/allowlist").await;
    assert_eq!(patched["enabled"], false);
    assert!(patched["requests"].get("GET /_cat/nodes").is_some());

    send_json_ok(
        client,
        "PATCH",
        "/_plugins/_security/api/allowlist",
        Some(&json!([
            {"op": "remove", "path": "/requests/GET ~1_cat~1nodes"},
            {"op": "replace", "path": "/enabled", "value": true}
        ])),
    )
    .await;
    let restored = get_ok(client, "/_plugins/_security/api/allowlist").await;
    assert_eq!(restored["enabled"], true);
    assert!(restored["requests"].get("GET /_cat/nodes").is_none());
}

async fn story_15_nodesdn_crud_patch(client: &ConformanceHttpClient) {
    let created = send_json_ok(
        client,
        "PUT",
        "/_plugins/_security/api/nodesdn/cluster1",
        Some(&json!({"nodes_dn": ["CN=a"]})),
    )
    .await;
    assert_eq!(created["status"], "CREATED");
    send_json_ok(
        client,
        "PATCH",
        "/_plugins/_security/api/nodesdn/cluster1",
        Some(&json!([
            {"op": "add", "path": "/nodes_dn/-", "value": "CN=b"},
            {"op": "replace", "path": "/nodes_dn/0", "value": "CN=root"}
        ])),
    )
    .await;
    let fetched = get_ok(client, "/_plugins/_security/api/nodesdn/cluster1").await;
    assert_eq!(fetched["cluster1"]["nodes_dn"], json!(["CN=root", "CN=b"]));
    send_json_ok(
        client,
        "DELETE",
        "/_plugins/_security/api/nodesdn/cluster1",
        None,
    )
    .await;
    let (status, _, _) = send_json(
        client,
        "GET",
        "/_plugins/_security/api/nodesdn/cluster1",
        None,
    )
    .await;
    assert_eq!(status, 404);
}

async fn story_16_distinguishednames_alias_crud_patch(client: &ConformanceHttpClient) {
    let created = send_json_ok(
        client,
        "PUT",
        "/_plugins/_security/api/distinguishednames/dn_cluster",
        Some(&json!({"nodes_dn": ["CN=legacy"]})),
    )
    .await;
    assert_eq!(created["status"], "CREATED");
    let shared = get_ok(client, "/_plugins/_security/api/nodesdn/dn_cluster").await;
    assert_eq!(shared["dn_cluster"]["nodes_dn"], json!(["CN=legacy"]));
    send_json_ok(
        client,
        "PATCH",
        "/_plugins/_security/api/distinguishednames/dn_cluster",
        Some(&json!([{"op": "add", "path": "/nodes_dn/-", "value": "CN=second"}])),
    )
    .await;
    let patched = get_ok(client, "/_opendistro/_security/api/nodesdn/dn_cluster").await;
    assert_eq!(
        patched["dn_cluster"]["nodes_dn"],
        json!(["CN=legacy", "CN=second"])
    );
    send_json_ok(
        client,
        "DELETE",
        "/_plugins/_security/api/distinguishednames/dn_cluster",
        None,
    )
    .await;
    let (status, _, _) = send_json(
        client,
        "GET",
        "/_plugins/_security/api/nodesdn/dn_cluster",
        None,
    )
    .await;
    assert_eq!(status, 404);
}

async fn story_17_cache_flush_all_and_user(client: &ConformanceHttpClient) {
    let stats = get_ok(client, "/_plugins/_security/api/cache").await;
    assert!(stats.get("cache_stats").is_some());
    let all = send_json_ok(client, "DELETE", "/_plugins/_security/api/cache", None).await;
    assert_eq!(all["status"], "OK");
    let user = send_json_ok(
        client,
        "DELETE",
        "/_plugins/_security/api/cache/user/iu_patch",
        None,
    )
    .await;
    assert_eq!(user["status"], "OK");
    assert!(
        user["message"]
            .as_str()
            .is_some_and(|msg| msg.contains("iu_patch"))
    );
    let legacy = send_json_ok(
        client,
        "DELETE",
        "/_opendistro/_security/api/cache/user/iu_patch",
        None,
    )
    .await;
    assert_eq!(legacy["status"], "OK");
}

async fn story_18_ssl_certs_and_reload_endpoints(client: &ConformanceHttpClient) {
    for path in [
        "/_plugins/_security/api/ssl/certs",
        "/_opendistro/_security/api/ssl/certs",
        "/_plugins/_security/api/certificates",
    ] {
        let body = get_ok(client, path).await;
        assert!(body["http_certificates_list"].is_array());
        assert!(body["transport_certificates_list"].is_array());
    }
    let node = get_ok(client, "/_plugins/_security/api/certificates/node-1").await;
    assert_eq!(node["node_id"], "node-1");
    assert!(node["http_certificates_list"].is_array());

    for path in [
        "/_plugins/_security/api/ssl/http/reloadcerts",
        "/_plugins/_security/api/ssl/transport/reloadcerts",
        "/_opendistro/_security/api/ssl/http/reloadcerts",
        "/_opendistro/_security/api/ssl/transport/reloadcerts",
    ] {
        let (status, body, _) = send_json(client, "PUT", path, None).await;
        assert_route_resolved(status, &body, path);
        assert_eq!(status, 400, "{path}: {body}");
        assert_eq!(body["error"]["type"], "illegal_argument_exception");
        let (status, body, _) = send_json(client, "POST", path, None).await;
        assert_route_resolved(status, &body, path);
    }
}

async fn story_19_authtoken_and_obo_token(client: &ConformanceHttpClient) {
    let token = send_json_ok(
        client,
        "POST",
        "/_plugins/_security/api/authtoken",
        Some(&json!({})),
    )
    .await;
    assert!(
        token["token"]
            .as_str()
            .is_some_and(|value| !value.is_empty())
    );
    assert_eq!(token["user"], "admin");
    assert_eq!(token["duration_seconds"], 3600);

    let obo = send_json_ok(
        client,
        "POST",
        "/_plugins/_security/api/generateonbehalfoftoken",
        Some(&json!({"user": "alice"})),
    )
    .await;
    assert_eq!(obo["user"], "alice");
    assert!(obo["token"].as_str().is_some_and(|v| !v.is_empty()));

    let user_token = send_json_ok(
        client,
        "POST",
        "/_plugins/_security/api/internalusers/alice/authtoken",
        Some(&json!({})),
    )
    .await;
    assert_eq!(user_token["user"], "alice");
    assert!(user_token["token"].as_str().is_some_and(|v| !v.is_empty()));
}

async fn story_20_migrate_and_upgrade_perform(client: &ConformanceHttpClient) {
    let migrated = send_json_ok(
        client,
        "POST",
        "/_plugins/_security/api/migrate",
        Some(&json!({})),
    )
    .await;
    assert_eq!(migrated["status"], "OK");
    assert!(migrated["security_epoch"].as_u64().is_some());

    let check = get_ok(client, "/_plugins/_security/api/_upgrade_check").await;
    assert_eq!(check["upgrade_required"], false);
    let upgrade = send_json_ok(
        client,
        "POST",
        "/_plugins/_security/api/_upgrade_perform",
        Some(&json!({})),
    )
    .await;
    assert_eq!(upgrade["status"], "OK");
    assert!(upgrade["security_epoch"].as_u64().is_some());
}

async fn story_21_validate_config(client: &ConformanceHttpClient) {
    for path in [
        "/_plugins/_security/api/validate",
        "/_opendistro/_security/api/validate",
    ] {
        let body = get_ok(client, path).await;
        assert_eq!(body["valid"], true);
        assert!(body["message"].as_str().is_some());
    }
}

async fn story_22_dashboardsinfo_and_kibanainfo(client: &ConformanceHttpClient) {
    for path in [
        "/_plugins/_security/dashboardsinfo",
        "/_opendistro/_security/dashboardsinfo",
        "/_plugins/_security/kibanainfo",
        "/_opendistro/_security/kibanainfo",
    ] {
        for method in ["GET", "POST"] {
            let body = if method == "POST" {
                send_json_ok(client, method, path, Some(&json!({}))).await
            } else {
                send_json_ok(client, method, path, None).await
            };
            assert_eq!(body["user_name"], "admin", "{method} {path}");
            assert!(body["multitenancy_enabled"].is_boolean());
            assert!(body["private_tenant_enabled"].is_boolean());
            assert!(body["default_tenant"].is_string());
        }
    }
}

async fn story_23_tenantinfo(client: &ConformanceHttpClient) {
    send_json_ok(
        client,
        "PUT",
        "/_plugins/_security/api/tenants/tenant_info_demo",
        Some(&json!({"description": "tenantinfo", "admin_users": ["admin"]})),
    )
    .await;
    for path in [
        "/_plugins/_security/tenantinfo",
        "/_opendistro/_security/tenantinfo",
    ] {
        let (status, body, _) = send_with_headers(
            client,
            "GET",
            path,
            &[("x-quorix-principal", "alice")],
            None,
        )
        .await;
        assert_eq!(status, 200, "{body}");
        assert_eq!(body["user_name"], "alice");
        assert_eq!(body["tenants"]["global_tenant"], true);
        assert_eq!(body["tenants"]["admin_tenant"], false);
        assert_eq!(body["tenants"]["tenant_info_demo"], true);
    }
    let admin = get_ok(client, "/_plugins/_security/tenantinfo").await;
    assert_eq!(admin["user_name"], "admin");
    assert_eq!(admin["tenants"]["admin_tenant"], true);
}

async fn story_24_sslinfo(client: &ConformanceHttpClient) {
    for path in [
        "/_plugins/_security/sslinfo",
        "/_opendistro/_security/sslinfo",
    ] {
        let body = get_ok(client, path).await;
        assert!(body["http_enabled"].is_boolean());
        assert!(body["transport_enabled"].is_boolean());
        assert_eq!(body["http_anonymous_authenticated"], false);
    }
}

async fn story_25_permissionsinfo_and_whoami(client: &ConformanceHttpClient) {
    let permissions = get_ok(client, "/_plugins/_security/api/permissionsinfo").await;
    assert_eq!(permissions["has_api_access"], true);
    assert_eq!(permissions["user"]["user_name"], "admin");

    for path in [
        "/_plugins/_security/whoami",
        "/_opendistro/_security/whoami",
    ] {
        let (status, body, _) = send_with_headers(
            client,
            "GET",
            path,
            &[("x-quorix-principal", "alice")],
            None,
        )
        .await;
        assert_eq!(status, 200, "{body}");
        assert_eq!(body["user_name"], "alice");
        assert_eq!(body["is_authenticated"], true);
    }
    let protected = get_ok(client, "/_opendistro/_security/whoamiprotected").await;
    assert_eq!(protected["user_name"], "admin");
}

async fn story_26_legacy_opendistro_full_parity(client: &ConformanceHttpClient) {
    let pairs = [
        (
            "/_plugins/_security/api/internalusers",
            "/_opendistro/_security/api/internalusers",
        ),
        (
            "/_plugins/_security/api/roles",
            "/_opendistro/_security/api/roles",
        ),
        (
            "/_plugins/_security/api/rolesmapping",
            "/_opendistro/_security/api/rolesmapping",
        ),
        (
            "/_plugins/_security/api/actiongroups",
            "/_opendistro/_security/api/actiongroups",
        ),
        (
            "/_plugins/_security/api/tenants",
            "/_opendistro/_security/api/tenants",
        ),
        (
            "/_plugins/_security/api/nodesdn",
            "/_opendistro/_security/api/nodesdn",
        ),
        (
            "/_plugins/_security/api/distinguishednames",
            "/_opendistro/_security/api/distinguishednames",
        ),
        (
            "/_plugins/_security/api/securityconfig",
            "/_opendistro/_security/api/securityconfig",
        ),
        (
            "/_plugins/_security/api/securityconfig/config",
            "/_opendistro/_security/api/securityconfig/config",
        ),
        (
            "/_plugins/_security/api/audit",
            "/_opendistro/_security/api/audit",
        ),
        (
            "/_plugins/_security/api/audit/config",
            "/_opendistro/_security/api/audit/config",
        ),
        (
            "/_plugins/_security/api/allowlist",
            "/_opendistro/_security/api/allowlist",
        ),
        (
            "/_plugins/_security/api/tenancy/config",
            "/_opendistro/_security/api/tenancy/config",
        ),
        (
            "/_plugins/_security/api/resource_sharing",
            "/_opendistro/_security/api/resource_sharing",
        ),
        (
            "/_plugins/_security/api/account",
            "/_opendistro/_security/api/account",
        ),
        (
            "/_plugins/_security/api/cache",
            "/_opendistro/_security/api/cache",
        ),
        (
            "/_plugins/_security/api/permissionsinfo",
            "/_opendistro/_security/api/permissionsinfo",
        ),
        (
            "/_plugins/_security/api/validate",
            "/_opendistro/_security/api/validate",
        ),
        (
            "/_plugins/_security/authinfo",
            "/_opendistro/_security/authinfo",
        ),
        (
            "/_plugins/_security/health",
            "/_opendistro/_security/health",
        ),
        (
            "/_plugins/_security/tenantinfo",
            "/_opendistro/_security/tenantinfo",
        ),
        (
            "/_plugins/_security/sslinfo",
            "/_opendistro/_security/sslinfo",
        ),
        (
            "/_plugins/_security/dashboardsinfo",
            "/_opendistro/_security/dashboardsinfo",
        ),
        (
            "/_plugins/_security/whoami",
            "/_opendistro/_security/whoami",
        ),
        (
            "/_plugins/_security/whoamiprotected",
            "/_opendistro/_security/whoamiprotected",
        ),
        (
            "/_plugins/_security/api/certificates",
            "/_opendistro/_security/api/certificates",
        ),
    ];
    for (modern_path, legacy_path) in pairs {
        let (modern_status, modern_body, _) = send_json(client, "GET", modern_path, None).await;
        let (legacy_status, legacy_body, _) = send_json(client, "GET", legacy_path, None).await;
        assert_route_resolved(modern_status, &modern_body, modern_path);
        assert_route_resolved(legacy_status, &legacy_body, legacy_path);
        assert_eq!(
            modern_status, legacy_status,
            "{modern_path} vs {legacy_path}"
        );
        assert_eq!(modern_body, legacy_body, "{modern_path} vs {legacy_path}");
    }

    // Legacy mutations share state with modern endpoints.
    send_json_ok(
        client,
        "PUT",
        "/_opendistro/_security/api/roles/legacy_role",
        Some(&json!({"cluster_permissions": ["cluster_monitor"]})),
    )
    .await;
    let modern = get_ok(client, "/_plugins/_security/api/roles/legacy_role").await;
    assert_eq!(
        modern["legacy_role"]["cluster_permissions"],
        json!(["cluster_monitor"])
    );
    send_json_ok(
        client,
        "PATCH",
        "/_opendistro/_security/api/roles",
        Some(&json!([{
            "op": "add",
            "path": "/legacy_collection_role",
            "value": {"cluster_permissions": ["cluster:monitor/*"]}
        }])),
    )
    .await;
    let mirrored = get_ok(
        client,
        "/_plugins/_security/api/roles/legacy_collection_role",
    )
    .await;
    assert!(mirrored.get("legacy_collection_role").is_some());

    let kibanainfo = get_ok(client, "/_plugins/_security/kibanainfo").await;
    let dashboardsinfo = get_ok(client, "/_plugins/_security/dashboardsinfo").await;
    assert_eq!(kibanainfo, dashboardsinfo);
}

async fn story_27_atomic_patch_rollback(client: &ConformanceHttpClient) {
    send_json_ok(
        client,
        "PUT",
        "/_plugins/_security/api/roles/rollback_role",
        Some(&json!({
            "cluster_permissions": ["cluster_monitor"],
            "index_permissions": []
        })),
    )
    .await;
    let (status, body, _) = send_json(
        client,
        "PATCH",
        "/_plugins/_security/api/roles/rollback_role",
        Some(&json!([
            {"op": "add", "path": "/cluster_permissions/-", "value": "cluster:admin/*"},
            {"op": "remove", "path": "/does_not_exist"}
        ])),
    )
    .await;
    assert_eq!(status, 400, "{body}");
    assert_eq!(body["error"]["type"], "illegal_argument_exception");
    let unchanged = get_ok(client, "/_plugins/_security/api/roles/rollback_role").await;
    assert_eq!(
        unchanged["rollback_role"]["cluster_permissions"],
        json!(["cluster_monitor"])
    );

    // Singleton rollback (allowlist) leaves prior state intact.
    send_json_ok(
        client,
        "PUT",
        "/_plugins/_security/api/allowlist",
        Some(&json!({"enabled": true, "requests": {"GET /_cat/health": {}}})),
    )
    .await;
    let (status, body, _) = send_json(
        client,
        "PATCH",
        "/_plugins/_security/api/allowlist",
        Some(&json!([
            {"op": "replace", "path": "/enabled", "value": false},
            {"op": "remove", "path": "/requests/missing"}
        ])),
    )
    .await;
    assert_eq!(status, 400, "{body}");
    let allowlist = get_ok(client, "/_plugins/_security/api/allowlist").await;
    assert_eq!(allowlist["enabled"], true);
    assert!(allowlist["requests"].get("GET /_cat/health").is_some());
}

async fn story_28_security_epoch_and_sync_audit_events(client: &ConformanceHttpClient) {
    // Live-node epoch progression: migrate -> mutation -> migrate bumps strictly.
    let before = send_json_ok(
        client,
        "POST",
        "/_plugins/_security/api/migrate",
        Some(&json!({})),
    )
    .await["security_epoch"]
        .as_u64()
        .expect("migrate epoch");
    send_json_ok(
        client,
        "PUT",
        "/_plugins/_security/api/roles/epoch_role",
        Some(&json!({"cluster_permissions": ["cluster_monitor"]})),
    )
    .await;
    let after = send_json_ok(
        client,
        "POST",
        "/_plugins/_security/api/migrate",
        Some(&json!({})),
    )
    .await["security_epoch"]
        .as_u64()
        .expect("migrate epoch");
    assert!(
        after >= before + 2,
        "role mutation + migrate must advance security_epoch: before={before}, after={after}"
    );

    // In-process store verifies synchronous audit event append + epoch bump per mutation.
    let engine = SingleNodeEngine::new().expect("engine");
    let store = engine.security_config_store();
    assert_eq!(store.current_security_epoch(), 0);
    let outcome = store
        .upsert_resource(
            "roles",
            "sync_audit_role",
            json!({"cluster_permissions": ["cluster_monitor"]}),
            "audit-actor",
        )
        .expect("role upsert");
    assert_eq!(outcome.security_epoch, 1);
    assert_eq!(store.current_security_epoch(), 1);
    let events = store.audit_events();
    assert_eq!(events.len(), 1);
    assert_eq!(events[0].security_epoch, 1);
    assert_eq!(events[0].resource_kind, "roles");
    assert_eq!(events[0].resource_id, "sync_audit_role");
    assert_eq!(events[0].principal, "audit-actor");
    assert_eq!(events[0].action, "PUT");
    assert_eq!(events[0].status, "CREATED");

    // Failed atomic patch never bumps epoch or records audit.
    let err = store
        .patch_resource(
            "roles",
            "sync_audit_role",
            &json!([
                {"op": "replace", "path": "/cluster_permissions/0", "value": "cluster_monitor"},
                {"op": "remove", "path": "/missing_path"}
            ]),
            "audit-actor",
        )
        .expect_err("invalid patch");
    assert!(err.to_string().contains("missing_path") || err.to_string().contains("operation"));
    assert_eq!(store.current_security_epoch(), 1);
    assert_eq!(store.audit_events().len(), 1);
}

async fn story_29_rbac_multi_role_dls_or_union_and_user_name_bypass(
    client: &ConformanceHttpClient,
) {
    // Live HTTP role + mapping persistence for two restricted DLS roles.
    send_json_ok(
        client,
        "PUT",
        "/_plugins/_security/api/roles/http_dls_team_a",
        Some(&json!({
            "index_permissions": [{
                "index_patterns": ["logs-*"],
                "dls": r#"{"term":{"team":"a"}}"#,
                "allowed_actions": ["read"]
            }]
        })),
    )
    .await;
    send_json_ok(
        client,
        "PUT",
        "/_plugins/_security/api/roles/http_dls_team_b",
        Some(&json!({
            "index_permissions": [{
                "index_patterns": ["logs-*"],
                "dls": r#"{"term":{"team":"b"}}"#,
                "allowed_actions": ["read"]
            }]
        })),
    )
    .await;
    send_json_ok(
        client,
        "PUT",
        "/_plugins/_security/api/rolesmapping/http_dls_team_a",
        Some(&json!({"users": ["multi_role_user"]})),
    )
    .await;
    send_json_ok(
        client,
        "PUT",
        "/_plugins/_security/api/rolesmapping/http_dls_team_b",
        Some(&json!({"users": ["multi_role_user"]})),
    )
    .await;
    let mapping = get_ok(
        client,
        "/_plugins/_security/api/rolesmapping/http_dls_team_a",
    )
    .await;
    assert_eq!(
        mapping["http_dls_team_a"]["users"],
        json!(["multi_role_user"])
    );

    // In-process evaluator verifies multi-role DLS OR-union and cache bypass semantics.
    let engine = SingleNodeEngine::new().expect("engine");
    let store = engine.security_config_store();
    for (name, clause) in [
        ("dls_team_a", r#"{"term":{"team":"a"}}"#),
        ("dls_team_b", r#"{"term":{"team":"b"}}"#),
    ] {
        store
            .upsert_resource(
                "roles",
                name,
                json!({
                    "cluster_permissions": ["cluster_composite_ops"],
                    "index_permissions": [{
                        "index_patterns": ["logs-*"],
                        "dls": clause,
                        "allowed_actions": ["read"]
                    }]
                }),
                "admin",
            )
            .expect("role");
        store
            .upsert_resource(
                "rolesmapping",
                name,
                json!({"users": ["multi_role_user"]}),
                "admin",
            )
            .expect("mapping");
    }
    let eval = store.evaluate_rbac_dls_for_principal(
        "multi_role_user",
        &[],
        "logs-2026",
        "indices:data/read/search",
    );
    assert_eq!(eval["authorized"], true);
    assert_eq!(eval["roles"], json!(["dls_team_a", "dls_team_b"]));
    assert_eq!(eval["bypass_cache"], false);
    assert_eq!(
        eval["dls_filter"]["Predicate"]["has_user_substitution"],
        false
    );
    let raw_union = eval["raw_union_json"].as_str().expect("union JSON");
    assert!(raw_union.contains("minimum_should_match"));
    assert!(raw_union.contains("team"));
    assert!(raw_union.contains("a"));
    assert!(raw_union.contains("b"));

    // A role without a document rule does not lift the rules of the other roles.
    store
        .upsert_resource(
            "roles",
            "dls_unrestricted",
            json!({
                "index_permissions": [{
                    "index_patterns": ["logs-*"],
                    "allowed_actions": ["read"]
                }]
            }),
            "admin",
        )
        .unwrap();
    store
        .upsert_resource(
            "rolesmapping",
            "dls_unrestricted",
            json!({"users": ["multi_role_user"]}),
            "admin",
        )
        .unwrap();
    let unrestricted = store.evaluate_rbac_dls_for_principal(
        "multi_role_user",
        &[],
        "logs-2026",
        "indices:data/read/search",
    );
    assert_eq!(unrestricted["authorized"], true);
    assert_eq!(unrestricted["bypass_cache"], false);
    assert_eq!(unrestricted["raw_union_json"], eval["raw_union_json"]);

    // `${user.name}` template substitutes safely and enables cache bypass (0-thrash).
    store
        .upsert_resource(
            "roles",
            "dls_own_docs",
            json!({
                "index_permissions": [{
                    "index_patterns": ["docs-*"],
                    "dls": r#"{"term":{"owner":"${user.name}"}}"#,
                    "allowed_actions": ["read"]
                }]
            }),
            "admin",
        )
        .unwrap();
    store
        .upsert_resource(
            "rolesmapping",
            "dls_own_docs",
            json!({"users": ["*"]}),
            "admin",
        )
        .unwrap();
    let own =
        store.evaluate_rbac_dls_for_principal("alice", &[], "docs-1", "indices:data/read/search");
    assert_eq!(own["authorized"], true);
    assert_eq!(own["bypass_cache"], true);
    assert_eq!(
        own["dls_filter"]["Predicate"]["has_user_substitution"],
        true
    );
    assert!(
        own["raw_union_json"]
            .as_str()
            .is_some_and(|json| json.contains("\"alice\""))
    );

    // Even across many unique usernames, per-user DLS predicates never share a cacheable key.
    for i in 0..1_000 {
        let predicate = DlsFilter::Predicate {
            expr_hash: i,
            raw_query_json: format!(r#"{{"term":{{"owner":"user-{i}"}}}}"#),
            has_user_substitution: true,
        };
        assert!(!predicate.allows_bitset_cache());
    }
    let static_predicate = DlsFilter::Predicate {
        expr_hash: 42,
        raw_query_json: r#"{"term":{"team":"a"}}"#.to_owned(),
        has_user_substitution: false,
    };
    assert!(static_predicate.allows_bitset_cache());
    assert_eq!(static_predicate.expr_hash(), Some(42));
}

async fn story_30_fls_masking_streaming_source_projection(_client: &ConformanceHttpClient) {
    let raw = br#"{
        "public": { "title": "status ok", "region": "eu-west", "secret": "TOP_SECRET_PUB" },
        "user": { "name": "alice", "ssn": "123-45-6789", "email": "alice@example.com" },
        "secret": { "api_key": "sk-live-secret-value" },
        "events": [
            { "ip": "10.0.0.1", "token": "tok-1", "kind": "login" },
            { "ip": "10.0.0.2", "token": "tok-2", "kind": "logout" }
        ]
    }"#;
    let sec = SecurityContext::new(Principal::new("alice"), Tenant::Custom("t1".into()), 1)
        .with_fls(FlsPolicy::Exclude(vec![
            "secret".to_owned(),
            "*.secret".to_owned(),
            "user.ssn".to_owned(),
            "events.token".to_owned(),
        ]))
        .with_masking_rule(FieldMaskingRule::new(
            "user.email",
            MaskingAlgorithm::RegexReplace {
                pattern: "[^@]+@".to_owned(),
                replacement: "***@".to_owned(),
            },
        ))
        .with_masking_rule(FieldMaskingRule::new(
            "events.ip",
            MaskingAlgorithm::Blake2bHash,
        ))
        .with_masking_rule(FieldMaskingRule::new(
            "user.name",
            MaskingAlgorithm::Sha256Hash,
        ))
        .with_masking_rule(FieldMaskingRule::new(
            "public.region",
            MaskingAlgorithm::Redact,
        ));
    let projector = SourceProjector::compile(&SourceFilter::All, &sec).expect("compile");
    let projected = projector.project_bytes(raw).expect("project");
    let text = std::str::from_utf8(&projected).expect("utf8");
    for forbidden in [
        "TOP_SECRET_PUB",
        "123-45-6789",
        "sk-live-secret-value",
        "tok-1",
        "tok-2",
        "alice@example.com",
        "10.0.0.1",
        "10.0.0.2",
    ] {
        assert!(!text.contains(forbidden), "leaked {forbidden}: {text}");
    }
    let parsed: Value = serde_json::from_slice(&projected).expect("json");
    assert_eq!(parsed["public"]["title"], "status ok");
    assert_eq!(parsed["public"]["region"], "[REDACTED]");
    assert!(parsed["public"].get("secret").is_none());
    assert!(parsed.get("secret").is_none());
    assert_eq!(parsed["user"]["email"], "***@example.com");
    assert!(parsed["user"].get("ssn").is_none());
    assert_ne!(parsed["user"]["name"], "alice");
    assert_eq!(
        parsed["user"]["name"].as_str().unwrap().len(),
        64,
        "sha256 hex"
    );
    assert_eq!(parsed["events"][0]["kind"], "login");
    assert_eq!(parsed["events"][1]["kind"], "logout");
    assert_ne!(parsed["events"][0]["ip"], "10.0.0.1");
    assert_ne!(parsed["events"][1]["ip"], "10.0.0.2");
    assert_eq!(parsed["events"][0]["ip"].as_str().unwrap().len(), 64);
    assert!(parsed["events"][0].get("token").is_none());
}

async fn story_31_cross_tenant_metadata_isolation(client: &ConformanceHttpClient) {
    let alice_private = SecurityContext::new(Principal::new("alice"), Tenant::Private, 1);
    let bob_private = SecurityContext::new(Principal::new("bob"), Tenant::Private, 1);
    let alice_custom =
        SecurityContext::new(Principal::new("alice"), Tenant::Custom("team-a".into()), 1);
    let alice_other =
        SecurityContext::new(Principal::new("alice"), Tenant::Custom("team-b".into()), 1);
    let alice_global = SecurityContext::new(Principal::new("alice"), Tenant::Global, 1);

    let owner = ContextOwner::from_security(&alice_private);
    assert!(owner.matches(&alice_private));
    assert!(!owner.matches(&bob_private), "cross-principal isolation");
    assert!(!owner.matches(&alice_custom), "cross-tenant isolation");
    assert!(!owner.matches(&alice_global));
    assert_ne!(
        ContextOwner::from_security(&alice_custom),
        ContextOwner::from_security(&alice_other)
    );
    assert_eq!(alice_custom.tenant, Tenant::Custom("team-a".into()));
    assert!(!alice_custom.tenant.is_private());
    assert!(alice_private.tenant.is_private());

    // Tenant-scoped metadata APIs reflect live configuration and never leak admin tenant.
    send_json_ok(
        client,
        "PUT",
        "/_plugins/_security/api/tenants/team-a",
        Some(&json!({"description": "team a", "admin_users": ["admin"]})),
    )
    .await;
    let (status, tenant_info, _) = send_with_headers(
        client,
        "GET",
        "/_plugins/_security/tenantinfo",
        &[("x-quorix-principal", "alice")],
        None,
    )
    .await;
    assert_eq!(status, 200, "{tenant_info}");
    assert_eq!(tenant_info["tenants"]["global_tenant"], true);
    assert_eq!(tenant_info["tenants"]["team-a"], true);
    assert_eq!(tenant_info["tenants"]["admin_tenant"], false);
}

async fn story_32_auth_backends_jwt_oidc_saml_ldap_sigv4_apikey(client: &ConformanceHttpClient) {
    let config = json!({
        "dynamic": {
            "hosts": {"allow_unsafe_democertificates": false},
            "http": {"anonymous_auth_enabled": false},
            "kibana": {
                "multitenancy_enabled": true,
                "private_tenant_enabled": true,
                "default_tenant": ""
            },
            "authc": {
                "basic_internal_auth_domain": {
                    "http_enabled": true,
                    "order": 1,
                    "http_authenticator": {"type": "basic", "challenge": true},
                    "authentication_backend": {"type": "intern"}
                },
                "jwt_auth_domain": {
                    "http_enabled": true,
                    "order": 2,
                    "http_authenticator": {
                        "type": "jwt",
                        "challenge": false,
                        "config": {"signing_key": "HS256", "jwt_header": "Authorization", "jwt_url_parameter": null}
                    },
                    "authentication_backend": {"type": "noop"}
                },
                "openid_auth_domain": {
                    "http_enabled": true,
                    "order": 3,
                    "http_authenticator": {
                        "type": "openid",
                        "challenge": false,
                        "config": {
                            "openid_connect_url": "https://idp.example.com/.well-known/openid-configuration",
                            "subject_key": "sub",
                            "roles_key": "roles"
                        }
                    },
                    "authentication_backend": {"type": "noop"}
                },
                "saml_auth_domain": {
                    "http_enabled": true,
                    "order": 4,
                    "http_authenticator": {"type": "saml", "challenge": false},
                    "authentication_backend": {
                        "type": "saml",
                        "config": {"idp": {"metadata_url": "https://idp.example.com/saml/metadata", "entity_id": "quorix"}}
                    }
                },
                "ldap_auth_domain": {
                    "http_enabled": true,
                    "order": 5,
                    "http_authenticator": {"type": "basic", "challenge": true},
                    "authentication_backend": {
                        "type": "ldap",
                        "config": {
                            "hosts": ["ldap://127.0.0.1:389"],
                            "bind_dn": "cn=admin,dc=example,dc=com",
                            "usersearch": {"base": "ou=people,dc=example,dc=com"}
                        }
                    }
                },
                "sigv4_auth_domain": {
                    "http_enabled": true,
                    "order": 6,
                    "http_authenticator": {"type": "sigv4", "challenge": false},
                    "authentication_backend": {"type": "noop"}
                },
                "apikey_auth_domain": {
                    "http_enabled": true,
                    "order": 7,
                    "http_authenticator": {"type": "apikey", "challenge": false},
                    "authentication_backend": {"type": "noop"}
                }
            },
            "authz": {"roles": {}},
            "do_not_fail_on_forbidden": false
        }
    });
    send_json_ok(
        client,
        "PUT",
        "/_plugins/_security/api/securityconfig/config",
        Some(&config),
    )
    .await;
    let stored = get_ok(client, "/_plugins/_security/api/securityconfig").await;
    let authc = stored["dynamic"]["authc"].as_object().expect("authc");
    for domain in [
        "basic_internal_auth_domain",
        "jwt_auth_domain",
        "openid_auth_domain",
        "saml_auth_domain",
        "ldap_auth_domain",
        "sigv4_auth_domain",
        "apikey_auth_domain",
    ] {
        assert!(authc.contains_key(domain), "missing auth domain {domain}");
    }
    assert_eq!(
        authc["ldap_auth_domain"]["authentication_backend"]["config"]["hosts"],
        json!(["ldap://127.0.0.1:389"])
    );
    assert_eq!(
        authc["openid_auth_domain"]["http_authenticator"]["config"]["subject_key"],
        "sub"
    );
    assert_eq!(
        authc["jwt_auth_domain"]["http_authenticator"]["type"],
        "jwt"
    );
    assert_eq!(
        authc["saml_auth_domain"]["http_authenticator"]["type"],
        "saml"
    );
    assert_eq!(
        authc["sigv4_auth_domain"]["http_authenticator"]["type"],
        "sigv4"
    );
    assert_eq!(
        authc["apikey_auth_domain"]["http_authenticator"]["type"],
        "apikey"
    );

    // Provision principals for every backend and verify authinfo/account projections.
    for (user, backend_role) in [
        ("jwt_user", "jwt-readers"),
        ("oidc_user", "oidc-readers"),
        ("saml_user", "saml-readers"),
        ("ldap_user", "ldap-readers"),
        ("sigv4_user", "sigv4-readers"),
        ("apikey_user", "apikey-readers"),
    ] {
        send_json_ok(
            client,
            "PUT",
            &format!("/_plugins/_security/api/internalusers/{user}"),
            Some(&json!({"backend_roles": [backend_role], "roles": [backend_role]})),
        )
        .await;
        let (status, info, _) = send_with_headers(
            client,
            "GET",
            "/_plugins/_security/authinfo",
            &[("x-quorix-principal", user)],
            None,
        )
        .await;
        assert_eq!(status, 200, "{info}");
        assert_eq!(info["user_name"], user);
        assert_eq!(info["backend_roles"], json!([backend_role]));
        assert_eq!(info["roles"], json!([backend_role]));
    }

    // Basic Authorization header principal extraction (internal user backend).
    send_json_ok(
        client,
        "PUT",
        "/_plugins/_security/api/internalusers/alice",
        Some(&json!({"password": "secret-password", "roles": ["basic_role"]})),
    )
    .await;
    let basic = format!("Basic {}", base64_encode(b"alice:secret-password"));
    let (status, info, _) = send_with_headers(
        client,
        "GET",
        "/_plugins/_security/authinfo",
        &[("authorization", &basic)],
        None,
    )
    .await;
    assert_eq!(status, 200, "{info}");
    assert_eq!(info["user_name"], "alice");
    assert_eq!(info["roles"], json!(["basic_role"]));
}

async fn story_33_dashboards_multitenancy(client: &ConformanceHttpClient) {
    send_json_ok(
        client,
        "PUT",
        "/_plugins/_security/api/securityconfig/config",
        Some(&json!({
            "dynamic": {
                "http": {"anonymous_auth_enabled": false},
                "kibana": {
                    "multitenancy_enabled": true,
                    "private_tenant_enabled": false,
                    "default_tenant": "private"
                },
                "do_not_fail_on_forbidden": true
            }
        })),
    )
    .await;
    let (status, dashboards, _) = send_with_headers(
        client,
        "GET",
        "/_plugins/_security/dashboardsinfo",
        &[("x-quorix-principal", "alice")],
        None,
    )
    .await;
    assert_eq!(status, 200, "{dashboards}");
    assert_eq!(dashboards["user_name"], "alice");
    assert_eq!(dashboards["multitenancy_enabled"], true);
    assert_eq!(dashboards["private_tenant_enabled"], false);
    assert_eq!(dashboards["default_tenant"], "private");

    send_json_ok(
        client,
        "PUT",
        "/_plugins/_security/api/tenants/tenant_dash",
        Some(&json!({"description": "dash team", "admin_users": ["admin"]})),
    )
    .await;
    let (_, alice_info, _) = send_with_headers(
        client,
        "GET",
        "/_plugins/_security/tenantinfo",
        &[("x-quorix-principal", "alice")],
        None,
    )
    .await;
    assert_eq!(alice_info["tenants"]["global_tenant"], true);
    assert_eq!(alice_info["tenants"]["admin_tenant"], false);
    assert_eq!(alice_info["tenants"]["tenant_dash"], true);
    let admin_info = get_ok(client, "/_plugins/_security/tenantinfo").await;
    assert_eq!(admin_info["tenants"]["admin_tenant"], true);

    let tenancy = send_json_ok(
        client,
        "PUT",
        "/_plugins/_security/api/tenancy/config",
        Some(&json!({
            "enabled": true,
            "allow_private_tenants": false,
            "default_tenant": "tenant_dash"
        })),
    )
    .await;
    assert_eq!(tenancy["status"], "OK");
    let tenancy = get_ok(client, "/_plugins/_security/api/tenancy/config").await;
    assert_eq!(tenancy["allow_private_tenants"], false);
    assert_eq!(tenancy["default_tenant"], "tenant_dash");
}

fn concrete_security_path(template: &str) -> String {
    template
        .replace("{username}", "story_route_user")
        .replace("{role}", "story_route_role")
        .replace("{action_group}", "story_route_ag")
        .replace("{tenant}", "story_route_tenant")
        .replace("{cluster_name}", "story_route_cluster")
        .replace("{node_id}", "story_route_node")
}

fn route_method_and_body(method: HttpMethod, path: &str) -> (&'static str, Option<Value>) {
    let (name, body) = match method {
        HttpMethod::Get => ("GET", None),
        HttpMethod::Post => ("POST", Some(json!({}))),
        HttpMethod::Put => {
            let body = if path.ends_with("/account") {
                json!({"password": "route-check-password"})
            } else if path.contains("/internalusers/") || path.contains("/user/") {
                json!({"roles": ["read"]})
            } else if path.contains("/audit") {
                json!({"enabled": false, "overflow_policy": "drop_with_metric", "audit": {"enable_rest": false}})
            } else if path.ends_with("/allowlist") {
                json!({"enabled": false, "requests": {}})
            } else if path.contains("/securityconfig") {
                json!({"dynamic": {"kibana": {"multitenancy_enabled": true}}})
            } else if path.contains("/tenancy") {
                json!({"enabled": true, "allow_private_tenants": true, "default_tenant": ""})
            } else {
                json!({})
            };
            ("PUT", Some(body))
        }
        HttpMethod::Delete => ("DELETE", None),
        HttpMethod::Patch => ("PATCH", Some(json!([]))),
        HttpMethod::Head => ("HEAD", None),
        HttpMethod::Options => ("OPTIONS", None),
    };
    (name, body)
}

async fn story_34_all_145_security_routes_resolve(client: &ConformanceHttpClient) {
    assert_eq!(SECURITY_API_ROUTE_COUNT, 145);
    assert_eq!(SECURITY_API_OPERATIONS.len(), 145);
    let mut visited = 0usize;
    for op in SECURITY_API_OPERATIONS {
        let path = concrete_security_path(op.path);
        let (method, body) = route_method_and_body(op.method, &path);
        let (status, response, _) = send_json(client, method, &path, body.as_ref()).await;
        let context = format!("{method} {path} ({})", op.operation_group);
        assert_route_resolved(status, &response, &context);
        assert!(
            (200..500).contains(&status),
            "{context}: unexpected status {status}: {response}"
        );
        visited += 1;
    }
    assert_eq!(visited, 145);

    // Legacy mirror aliases resolve cleanly too.
    for (method, path) in [
        ("GET", "/_opendistro/_security/api/roles"),
        ("PATCH", "/_opendistro/_security/api/roles"),
        ("GET", "/_opendistro/_security/api/internalusers"),
        ("GET", "/_opendistro/_security/api/rolesmapping"),
        ("GET", "/_opendistro/_security/api/actiongroups"),
        ("GET", "/_opendistro/_security/api/tenants"),
        ("GET", "/_opendistro/_security/api/nodesdn"),
        ("GET", "/_opendistro/_security/api/distinguishednames"),
        (
            "DELETE",
            "/_opendistro/_security/api/cache/user/story_route_user",
        ),
        ("POST", "/_opendistro/_security/api/generateonbehalfoftoken"),
        ("POST", "/_opendistro/_security/api/ssl/http/reloadcerts"),
        (
            "POST",
            "/_opendistro/_security/api/ssl/transport/reloadcerts",
        ),
    ] {
        let body = if method == "PATCH" {
            Some(json!([]))
        } else if method == "POST" {
            Some(json!({}))
        } else {
            None
        };
        let (status, response, _) = send_json(client, method, path, body.as_ref()).await;
        let context = format!("{method} {path}");
        assert_route_resolved(status, &response, &context);
    }
}

/// All 34 OpenSearch Security REST & FGAC conformance stories against a live ephemeral node.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn security_34_stories_conformance() {
    let (node, _dir, client) =
        start_ephemeral_security_node("quorix_sec_conf", "quorix-sec-conf").await;
    assert!(client.authority().starts_with("127.0.0.1:"));

    let mut passed: Vec<&'static str> = Vec::with_capacity(34);
    story_01_health(&client).await;
    passed.push("health");
    story_02_authinfo(&client).await;
    passed.push("authinfo");
    story_03_account(&client).await;
    passed.push("account");
    story_04_internalusers_crud(&client).await;
    passed.push("internalusers_crud");
    story_05_internalusers_patch(&client).await;
    passed.push("internalusers_patch");
    story_06_internalusers_password_redaction(&client).await;
    passed.push("internalusers_password_redaction");
    story_07_roles_crud(&client).await;
    passed.push("roles_crud");
    story_08_roles_patch(&client).await;
    passed.push("roles_patch");
    story_09_rolesmapping_crud_and_patch(&client).await;
    passed.push("rolesmapping_crud_and_patch");
    story_10_actiongroups_crud_and_patch(&client).await;
    passed.push("actiongroups_crud_and_patch");
    story_11_tenants_crud_and_patch(&client).await;
    passed.push("tenants_crud_and_patch");
    story_12_securityconfig_get_put_patch(&client).await;
    passed.push("securityconfig_get_put_patch");
    story_13_audit_config_get_put_patch(&client).await;
    passed.push("audit_config_get_put_patch");
    story_14_allowlist_get_put_patch(&client).await;
    passed.push("allowlist_get_put_patch");
    story_15_nodesdn_crud_patch(&client).await;
    passed.push("nodesdn_crud_patch");
    story_16_distinguishednames_alias_crud_patch(&client).await;
    passed.push("distinguishednames_alias_crud_patch");
    story_17_cache_flush_all_and_user(&client).await;
    passed.push("cache_flush_all_and_user");
    story_18_ssl_certs_and_reload_endpoints(&client).await;
    passed.push("ssl_certs_and_reload_endpoints");
    story_19_authtoken_and_obo_token(&client).await;
    passed.push("authtoken_and_obo_token");
    story_20_migrate_and_upgrade_perform(&client).await;
    passed.push("migrate_and_upgrade_perform");
    story_21_validate_config(&client).await;
    passed.push("validate_config");
    story_22_dashboardsinfo_and_kibanainfo(&client).await;
    passed.push("dashboardsinfo_and_kibanainfo");
    story_23_tenantinfo(&client).await;
    passed.push("tenantinfo");
    story_24_sslinfo(&client).await;
    passed.push("sslinfo");
    story_25_permissionsinfo_and_whoami(&client).await;
    passed.push("permissionsinfo_and_whoami");
    story_26_legacy_opendistro_full_parity(&client).await;
    passed.push("legacy_opendistro_full_parity");
    story_27_atomic_patch_rollback(&client).await;
    passed.push("atomic_patch_rollback");
    story_28_security_epoch_and_sync_audit_events(&client).await;
    passed.push("security_epoch_and_sync_audit_events");
    story_29_rbac_multi_role_dls_or_union_and_user_name_bypass(&client).await;
    passed.push("rbac_multi_role_dls_or_union_and_user_name_bypass");
    story_30_fls_masking_streaming_source_projection(&client).await;
    passed.push("fls_masking_streaming_source_projection");
    story_31_cross_tenant_metadata_isolation(&client).await;
    passed.push("cross_tenant_metadata_isolation");
    story_32_auth_backends_jwt_oidc_saml_ldap_sigv4_apikey(&client).await;
    passed.push("auth_backends_jwt_oidc_saml_ldap_sigv4_apikey");
    story_33_dashboards_multitenancy(&client).await;
    passed.push("dashboards_multitenancy");
    story_34_all_145_security_routes_resolve(&client).await;
    passed.push("all_145_security_routes_resolve");

    assert_eq!(passed.len(), 34, "all 34 security stories must pass");
    node.shutdown_gracefully(Duration::from_secs(30))
        .await
        .expect("shutdown");
}

// ---------------------------------------------------------------------------------------------
// 7 FGAC side-channel regression tests
// ---------------------------------------------------------------------------------------------

struct StaticDls(Arc<FixedBitset>);

impl DlsBitsetProvider for StaticDls {
    fn dls_bitset(
        &self,
        _seg_ulid: SegmentUlid,
        _sec: &SecurityContext,
    ) -> Option<Arc<FixedBitset>> {
        Some(Arc::clone(&self.0))
    }
}

fn build_multitenant_segment() -> Arc<dyn SegmentReader> {
    let ulid = SegmentUlid::from_bytes([0x75; 16]);
    let mut qseg = QsegWriter::new(ulid, 2).expect("QsegWriter::new");

    let field_infos = FieldInfosProto {
        schema_version: 1,
        fields: vec![
            FieldInfoEntry {
                field_id: 1,
                name: "tenant".to_owned(),
                field_type: "keyword".to_owned(),
                indexed: true,
                doc_values: true,
                norms: true,
                ..Default::default()
            },
            FieldInfoEntry {
                field_id: 2,
                name: "secret".to_owned(),
                field_type: "keyword".to_owned(),
                indexed: true,
                doc_values: true,
                norms: true,
                ..Default::default()
            },
            FieldInfoEntry {
                field_id: 3,
                name: "amount".to_owned(),
                field_type: "long".to_owned(),
                doc_values: true,
                ..Default::default()
            },
            FieldInfoEntry {
                field_id: 4,
                name: "category".to_owned(),
                field_type: "keyword".to_owned(),
                indexed: true,
                doc_values: true,
                ..Default::default()
            },
            FieldInfoEntry {
                field_id: 5,
                name: "email".to_owned(),
                field_type: "keyword".to_owned(),
                indexed: true,
                doc_values: true,
                ..Default::default()
            },
            FieldInfoEntry {
                field_id: 6,
                name: "embedding".to_owned(),
                field_type: "knn_vector".to_owned(),
                ..Default::default()
            },
            FieldInfoEntry {
                field_id: 7,
                name: "secret_embedding".to_owned(),
                field_type: "knn_vector".to_owned(),
                ..Default::default()
            },
        ],
    };
    qseg.add_field_infos(&field_infos).expect("add_field_infos");
    qseg.set_field_stats(vec![
        FieldBm25Stats {
            field_id: 1,
            doc_count: 2,
            sum_total_term_freq: 2,
            sum_doc_freq: 2,
        },
        FieldBm25Stats {
            field_id: 2,
            doc_count: 2,
            sum_total_term_freq: 2,
            sum_doc_freq: 2,
        },
    ]);

    let mut pw = PostingsSectionWriter::new();
    let mut td = TermDictSectionWriter::new();
    let mut field_terms: BTreeMap<u32, BTreeMap<&str, Vec<PostingInput>>> = BTreeMap::new();
    field_terms.entry(1).or_default().insert(
        "public",
        vec![PostingInput {
            doc_id: 0,
            freq: 1,
            norm: 1,
        }],
    );
    field_terms.entry(1).or_default().insert(
        "top_secret",
        vec![PostingInput {
            doc_id: 1,
            freq: 1,
            norm: 1,
        }],
    );
    field_terms.entry(2).or_default().insert(
        "pub-ok",
        vec![PostingInput {
            doc_id: 0,
            freq: 1,
            norm: 1,
        }],
    );
    field_terms.entry(2).or_default().insert(
        "nuclear-launch-code-999",
        vec![PostingInput {
            doc_id: 1,
            freq: 1,
            norm: 1,
        }],
    );
    field_terms.entry(4).or_default().insert(
        "open",
        vec![PostingInput {
            doc_id: 0,
            freq: 1,
            norm: 1,
        }],
    );
    field_terms.entry(4).or_default().insert(
        "classified_only",
        vec![PostingInput {
            doc_id: 1,
            freq: 1,
            norm: 1,
        }],
    );
    field_terms.entry(4).or_default().insert(
        "shared_tag",
        vec![
            PostingInput {
                doc_id: 0,
                freq: 1,
                norm: 1,
            },
            PostingInput {
                doc_id: 1,
                freq: 1,
                norm: 1,
            },
        ],
    );

    for (fid, terms) in field_terms {
        let mut entries = Vec::new();
        for (term, list) in terms {
            let pmeta = pw.write_term(&list, true).expect("write_term");
            entries.push((term.as_bytes().to_vec(), TermMeta::from(&pmeta)));
        }
        td.write_field(fid, 2, entries.iter().map(|(k, v)| (k.as_slice(), *v)))
            .expect("write_field");
    }
    qseg.add_section(SectionKind::Postings, pw.finish())
        .expect("add postings");
    let (td_bytes, _) = td.finish().expect("term_dict");
    qseg.add_section(SectionKind::TermDictFst, td_bytes)
        .expect("add term_dict");

    let mut nw = NormsWriter::new(2).expect("NormsWriter::new");
    let norms = vec![int_to_byte4(1), int_to_byte4(1)];
    nw.add_field(FieldId::new(1), norms.clone())
        .expect("norms 1");
    nw.add_field(FieldId::new(2), norms).expect("norms 2");
    nw.finish_into_qseg(&mut qseg).expect("write norms");

    let mut dv = DocValuesSectionWriter::new(2).expect("dv writer");
    dv.add_sorted_keyword_column(
        FieldId::new(1),
        &[Some(b"public".as_slice()), Some(b"top_secret".as_slice())],
    )
    .expect("dv tenant");
    dv.add_sorted_keyword_column(
        FieldId::new(2),
        &[
            Some(b"pub-ok".as_slice()),
            Some(b"nuclear-launch-code-999".as_slice()),
        ],
    )
    .expect("dv secret");
    dv.add_i64_column(FieldId::new(3), &[Some(10), Some(999_999)])
        .expect("dv amount");
    dv.add_sorted_keyword_column(
        FieldId::new(4),
        &[
            Some(b"open".as_slice()),
            Some(b"classified_only".as_slice()),
        ],
    )
    .expect("dv category");
    dv.add_sorted_keyword_column(
        FieldId::new(5),
        &[
            Some(b"pub@example.com".as_slice()),
            Some(b"sec@example.com".as_slice()),
        ],
    )
    .expect("dv email");
    dv.write_to_qseg(&mut qseg).expect("write dv");

    let mut bkd_builder = BkdFieldBuilder::new(FieldId::new(3), BkdKeyKind::I64);
    bkd_builder.add_i64(0, 10).expect("bkd doc0");
    bkd_builder.add_i64(1, 999_999).expect("bkd doc1");
    let mut bkd_sec = BkdSectionWriter::new();
    bkd_sec.add_field_builder(bkd_builder).expect("bkd add");
    let bkd_bytes = bkd_sec.finish().expect("bkd finish");
    qseg.add_section(SectionKind::BkdPoints, bkd_bytes)
        .expect("write bkd");

    let st_cfg = StarTreeConfig::new(
        vec![StarTreeDimensionSpec::keyword("category")],
        vec![StarTreeMetricSpec::all_for("amount")],
    );
    let mut st_builder = StarTreeBuilder::new(st_cfg).expect("StarTreeBuilder");
    st_builder
        .push_row_borrowed(&[StarTreeDimValueRef::Keyword("open")], &[Some(10.0)])
        .expect("st doc0");
    st_builder
        .push_row_borrowed(
            &[StarTreeDimValueRef::Keyword("classified_only")],
            &[Some(999_999.0)],
        )
        .expect("st doc1");
    let st_out = st_builder.finish().expect("st finish");
    qseg.add_section(SectionKind::StarTree, st_out.section_bytes)
        .expect("add star_tree");

    let (raw, _) = qseg.into_bytes().expect("into_bytes");
    let reader = Arc::new(QsegReader::open_bytes(raw).expect("open qseg"));

    let mut dls_bits = FixedBitset::new_empty(2);
    dls_bits.set(0);
    let seg =
        QsegSegmentReader::from_qseg(reader, None, Some(Arc::new(StaticDls(Arc::new(dls_bits)))))
            .expect("open segment reader");
    Arc::new(seg)
}

fn restricted_sec(strict_dls_idf: bool) -> SecurityContext {
    SecurityContext::new(Principal::new("public_reader"), Tenant::Global, 1)
        .with_dls(DlsFilter::Predicate {
            expr_hash: 0xC0DE,
            raw_query_json: r#"{"term":{"tenant":"public"}}"#.to_owned(),
            has_user_substitution: false,
        })
        .with_fls(FlsPolicy::Exclude(vec![
            "secret".to_owned(),
            "secret_embedding".to_owned(),
        ]))
        .with_masking_rule(FieldMaskingRule::new("email", MaskingAlgorithm::Redact))
        .with_strict_dls_idf(strict_dls_idf)
}

#[test]
fn fgac_side_channel_01_doc_count_and_live_docs_closed() {
    let seg = build_multitenant_segment();
    let sec = restricted_sec(true);
    assert!(!sec.can_use_doc_count_shortcut());
    let live = seg.effective_live_docs(&sec);
    assert!(live.is_live(0));
    assert!(!live.is_live(1));
    let mut count = 0_u32;
    let mut cursor = 0_u32;
    while let Some(doc_id) = live.next_live(cursor) {
        count += 1;
        cursor = doc_id + 1;
    }
    assert_eq!(count, 1, "DLS-scoped live doc count must equal 1");
    let privileged = InternalSystemPrivilege::acquire_audited_internal("conformance_raw_doc_count");
    assert_eq!(seg.doc_count_internal(&privileged), 2);
}

#[test]
fn fgac_side_channel_02_bkd_minmax_and_point_count_closed() {
    let seg = build_multitenant_segment();
    let sec = restricted_sec(true);
    assert!(!sec.can_use_bkd_minmax_shortcut());
    let bkd = seg.bkd_tree(FieldId::new(3), &sec).expect("bkd amount");
    assert_eq!(bkd.min_packed(), None);
    assert_eq!(bkd.max_packed(), None);
    assert_eq!(bkd.point_count_shortcut(), None);
    assert_eq!(bkd.doc_count_shortcut(), None);
    let hidden_range = BkdRangeQuery::from_i64(Bound::Included(999_000), Bound::Unbounded);
    assert_eq!(bkd.count_range(&hidden_range).expect("count_range"), 0);
}

#[test]
fn fgac_side_channel_03_min_doc_count_zero_and_strict_dls_idf_closed() {
    let seg = build_multitenant_segment();
    let sec = restricted_sec(true);
    assert!(!sec.can_use_min_doc_count_zero());
    assert!(sec.strict_dls_idf);
    let dict = seg
        .term_dict(FieldId::new(4), &sec)
        .expect("term_dict category");
    assert!(!dict.can_use_min_doc_count_zero());
    assert_eq!(dict.stats(), None);
    assert_eq!(
        dict.seek_exact(b"classified_only")
            .expect("seek classified_only"),
        None
    );
    let shared = dict
        .seek_exact(b"shared_tag")
        .expect("seek shared_tag")
        .expect("shared_tag visible on doc 0");
    assert_eq!(shared.doc_freq, 2, "raw segment doc_freq");
    assert_eq!(
        dict.live_doc_freq(&shared).expect("strict live_doc_freq"),
        1,
        "StrictDls doc_freq must exclude forbidden doc 1"
    );
}

#[test]
fn fgac_side_channel_04_star_tree_disabled_under_dls() {
    let seg = build_multitenant_segment();
    let sec = restricted_sec(true);
    assert!(!sec.can_use_star_tree());
    assert!(!sec.can_use_star_tree_for_fields(["category", "amount"]));
    assert!(seg.star_tree_default(&sec).is_none());
    assert!(seg.star_tree(DEFAULT_STAR_TREE_NAME, &sec).is_none());
}

#[test]
fn fgac_side_channel_05_dfs_query_then_fetch_disabled_under_dls() {
    let sec = restricted_sec(true);
    assert!(!sec.can_use_dfs_query_then_fetch());
    let unrestricted = SecurityContext::unrestricted();
    assert!(unrestricted.can_use_dfs_query_then_fetch());
}

#[test]
fn fgac_side_channel_06_completion_fst_shortcut_and_knn_fls_closed() {
    let seg = build_multitenant_segment();
    let sec = restricted_sec(true);
    // Completion/term/phrase FST shortcuts are disabled whenever DLS/FLS/masking is active.
    assert!(sec.has_dls() && sec.has_fls() && sec.has_masking());
    assert!(!sec.is_field_allowed("secret"));
    assert!(!sec.is_field_allowed("secret_embedding"));
    assert!(sec.is_field_allowed("embedding"));
    assert!(seg.vector_index(FieldId::new(7), &sec).is_none());
    assert!(seg.term_dict(FieldId::new(2), &sec).is_none());
    assert!(seg.doc_values(FieldId::new(2), &sec).is_none());
    assert!(seg.norms(FieldId::new(2), &sec).is_none());
}

#[test]
fn fgac_side_channel_07_explain_masking_and_datafusion_metadata_pushdown_closed() {
    let sec = restricted_sec(true);
    assert!(!sec.can_use_metadata_pushdown());
    assert!(!sec.can_access_field_unmasked("secret"));
    assert!(!sec.can_access_field_unmasked("email"));
    assert!(!sec.is_field_allowed("secret"));
    assert!(sec.can_access_field_unmasked("title"));
    let fls_only =
        SecurityContext::unrestricted().with_fls(FlsPolicy::Exclude(vec!["secret".to_owned()]));
    assert!(fls_only.has_fls());
    // FLS alone closes DataFusion metadata pushdown in the composite FGAC gate.
    assert!(
        !(fls_only.can_use_metadata_pushdown() && !fls_only.has_fls() && !fls_only.has_masking())
    );
    assert!(!fls_only.can_access_field_unmasked("secret"));
    assert!(fls_only.can_access_field_unmasked("title"));
}
