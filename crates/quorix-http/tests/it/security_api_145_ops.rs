//! End-to-end acceptance tests: all 145 security REST operations, RFC 6902 JSON
//! PATCH (including atomic rollback), `security_epoch` + synchronous audit events, and legacy
//! `/_opendistro/_security/*` mirrors.

#![deny(unsafe_code)]
#![cfg(not(miri))]

use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::pin::pin;
use std::sync::Arc;
use std::time::Duration;

use hyper::body::{Body, Bytes, Incoming};
use hyper::header::CONTENT_TYPE;
use hyper::{Method, Request, StatusCode};
use hyper_util::rt::TokioIo;
use quorix_common::{BreakerLimits, CircuitBreakerRegistry};
use quorix_http::{
    FullBytesBody, HttpServerConfig, OPENAPI_ROUTES, PriorityDfaRouter, QuorixHttpServer,
    SECURITY_API_OPERATIONS, SECURITY_API_ROUTE_COUNT, ServerHandle, SingleNodeEngine,
    UnifiedHttpHandler,
};
use quorix_security::{SecurityAuditEvent, SecurityConfigStore, verify_password};
use serde_json::{Value, json};
use tokio::net::TcpStream;

async fn read_response_bytes(body: Incoming) -> Bytes {
    let mut out = Vec::new();
    let mut body = pin!(body);
    while let Some(frame_res) = std::future::poll_fn(|cx| body.as_mut().poll_frame(cx)).await {
        let frame = frame_res.expect("response body frame");
        if let Ok(chunk) = frame.into_data() {
            out.extend_from_slice(&chunk);
        }
    }
    Bytes::from(out)
}

fn breakers() -> CircuitBreakerRegistry {
    let limit = 256 * 1024 * 1024;
    CircuitBreakerRegistry::with_batch_size(
        BreakerLimits {
            parent: limit,
            request: limit,
            in_flight_requests: limit,
            fielddata: limit,
            knn: limit,
            script: limit,
        },
        0,
    )
}

struct Reply {
    status: StatusCode,
    raw: Bytes,
    json: Value,
}

impl Reply {
    fn reason(&self) -> &str {
        self.json
            .get("error")
            .and_then(|error| error.get("reason"))
            .and_then(Value::as_str)
            .unwrap_or("")
    }

    fn assert_route_resolved(&self, context: &str) {
        assert_ne!(
            self.status,
            StatusCode::NOT_IMPLEMENTED,
            "{context}: route fell through to 501: {}",
            self.json
        );
        assert_ne!(
            self.status,
            StatusCode::METHOD_NOT_ALLOWED,
            "{context}: unexpected 405: {}",
            self.json
        );
        if self.status == StatusCode::NOT_FOUND {
            assert!(
                !self.reason().contains("no handler found for uri"),
                "{context}: route-not-found 404: {}",
                self.json
            );
        }
        assert!(
            self.status != StatusCode::NOT_FOUND
                || self.json["error"]["type"] == "resource_not_found_exception"
                || (self.json["status"] == "NOT_FOUND"
                    && self.json["message"]
                        .as_str()
                        .is_some_and(|text| text.ends_with("' not found."))),
            "{context}: unexpected 404 shape: {}",
            self.json
        );
    }
}

struct Node {
    addr: SocketAddr,
    handle: Option<ServerHandle>,
    store: Arc<SecurityConfigStore>,
}

impl Node {
    async fn start() -> Self {
        let engine = SingleNodeEngine::new().expect("engine");
        let store = Arc::clone(engine.security_config_store());
        let config = HttpServerConfig::default()
            .with_bind_addr(SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0))
            .with_header_read_timeout(Duration::from_secs(5));
        let info = config.handshake.clone();
        let server = QuorixHttpServer::bind(config, breakers())
            .await
            .expect("bind");
        let addr = server.local_addr();
        let handler = Arc::new(UnifiedHttpHandler::new(Arc::clone(&engine), info));
        assert!(Arc::ptr_eq(
            handler.security_config_store(),
            engine.security_config_store()
        ));
        let handle = server.start(handler);
        Self {
            addr,
            handle: Some(handle),
            store,
        }
    }

    async fn send(&self, method: Method, uri: &str, body: &str) -> Reply {
        let stream = TcpStream::connect(self.addr).await.expect("connect");
        let (mut sender, conn) = hyper::client::conn::http1::handshake(TokioIo::new(stream))
            .await
            .expect("http1 handshake");
        tokio::spawn(async move {
            let _ = conn.await;
        });
        let mut builder = Request::builder()
            .method(method)
            .uri(uri)
            .header("host", format!("127.0.0.1:{}", self.addr.port()));
        if !body.is_empty() {
            builder = builder.header(CONTENT_TYPE, "application/json");
        }
        let req = builder
            .body(FullBytesBody::new(Bytes::from(body.to_owned())))
            .expect("build request");
        let resp = sender.send_request(req).await.expect("send request");
        let status = resp.status();
        let raw = read_response_bytes(resp.into_body()).await;
        let json: Value = serde_json::from_slice(&raw)
            .unwrap_or_else(|_| Value::String(String::from_utf8_lossy(&raw).into_owned()));
        Reply { status, raw, json }
    }

    async fn get(&self, uri: &str) -> Reply {
        self.send(Method::GET, uri, "").await
    }

    async fn put(&self, uri: &str, body: Value) -> Reply {
        self.send(Method::PUT, uri, &body.to_string()).await
    }

    async fn post(&self, uri: &str, body: &str) -> Reply {
        self.send(Method::POST, uri, body).await
    }

    async fn patch(&self, uri: &str, body: Value) -> Reply {
        self.send(Method::PATCH, uri, &body.to_string()).await
    }

    async fn delete(&self, uri: &str) -> Reply {
        self.send(Method::DELETE, uri, "").await
    }

    async fn shutdown(mut self) {
        if let Some(handle) = self.handle.take() {
            handle.shutdown_and_wait().await.expect("shutdown");
        }
    }
}

fn expect_mutation(
    store: &SecurityConfigStore,
    before_epoch: u64,
    before_events: usize,
    action: &str,
    resource_kind: &str,
    resource_id: &str,
) -> SecurityAuditEvent {
    assert_eq!(
        store.current_security_epoch(),
        before_epoch + 1,
        "mutation must bump security_epoch exactly once"
    );
    let events = store.audit_events();
    assert_eq!(events.len(), before_events + 1, "synchronous audit event");
    let event = events.last().expect("audit event").clone();
    assert_eq!(event.security_epoch, before_epoch + 1);
    assert_eq!(event.action, action);
    assert_eq!(event.resource_kind, resource_kind);
    assert_eq!(event.resource_id, resource_id);
    assert!(!event.principal.is_empty());
    assert!(!event.status.is_empty());
    event
}

fn expect_no_mutation(store: &SecurityConfigStore, epoch: u64, events: usize, context: &str) {
    assert_eq!(
        store.current_security_epoch(),
        epoch,
        "{context}: epoch changed"
    );
    assert_eq!(
        store.audit_events().len(),
        events,
        "{context}: audit changed"
    );
}

#[tokio::test]
async fn internalusers_crud_patch_hashing_and_atomic_rollback() {
    let node = Node::start().await;
    let store = Arc::clone(&node.store);
    let epoch = store.current_security_epoch();
    let events = store.audit_events().len();

    let reply = node
        .put(
            "/_plugins/_security/api/internalusers/alice",
            json!({
                "password": "s3cret-password",
                "backend_roles": ["ops"],
                "attributes": {"dept": "eng"}
            }),
        )
        .await;
    assert_eq!(reply.status, StatusCode::CREATED, "{}", reply.json);
    expect_mutation(&store, epoch, events, "PUT", "internalusers", "alice");

    let reply = node
        .get("/_plugins/_security/api/internalusers/alice")
        .await;
    assert_eq!(reply.status, StatusCode::OK);
    let alice = &reply.json["alice"];
    assert!(alice.get("password").is_none());
    assert!(!reply.raw.windows(15).any(|w| w == b"s3cret-password"));
    assert_eq!(alice["hash"], "");
    let stored = store.get_raw("internalusers");
    let hash = stored["alice"]["hash"].as_str().expect("bcrypt hash");
    assert!(hash.starts_with("$2"));
    assert!(verify_password("s3cret-password", hash).expect("verify bcrypt"));

    let reply = node.get("/_plugins/_security/api/internalusers").await;
    assert_eq!(reply.status, StatusCode::OK);
    assert!(reply.json["alice"].get("password").is_none());
    assert!(!String::from_utf8_lossy(&reply.raw).contains("s3cret-password"));

    // RFC 6902 add + replace.
    let epoch = store.current_security_epoch();
    let events = store.audit_events().len();
    let reply = node
        .patch(
            "/_plugins/_security/api/internalusers/alice",
            json!([
                {"op": "add", "path": "/roles", "value": ["admin"]},
                {"op": "replace", "path": "/backend_roles/0", "value": "admin"},
                {"op": "add", "path": "/attributes/team", "value": "search"}
            ]),
        )
        .await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.json);
    expect_mutation(&store, epoch, events, "PATCH", "internalusers", "alice");
    let reply = node
        .get("/_plugins/_security/api/internalusers/alice")
        .await;
    assert_eq!(reply.json["alice"]["roles"], json!(["admin"]));
    assert_eq!(reply.json["alice"]["backend_roles"], json!(["admin"]));
    assert_eq!(reply.json["alice"]["attributes"]["team"], json!("search"));

    // RFC 6902 remove.
    let epoch = store.current_security_epoch();
    let events = store.audit_events().len();
    let reply = node
        .patch(
            "/_plugins/_security/api/internalusers/alice",
            json!([{"op": "remove", "path": "/attributes/team"}]),
        )
        .await;
    assert_eq!(reply.status, StatusCode::OK);
    expect_mutation(&store, epoch, events, "PATCH", "internalusers", "alice");
    let reply = node
        .get("/_plugins/_security/api/internalusers/alice")
        .await;
    assert!(reply.json["alice"]["attributes"].get("team").is_none());

    // Atomic rollback on a bad patch operation.
    let epoch = store.current_security_epoch();
    let events = store.audit_events().len();
    let reply = node
        .patch(
            "/_plugins/_security/api/internalusers/alice",
            json!([
                {"op": "replace", "path": "/backend_roles/0", "value": "mutated"},
                {"op": "remove", "path": "/does_not_exist"}
            ]),
        )
        .await;
    assert_eq!(reply.status, StatusCode::BAD_REQUEST, "{}", reply.json);
    expect_no_mutation(&store, epoch, events, "bad patch");
    let reply = node
        .get("/_plugins/_security/api/internalusers/alice")
        .await;
    assert_eq!(reply.json["alice"]["backend_roles"], json!(["admin"]));

    // Password supplied through PATCH is hashed and never returned in plaintext.
    let epoch = store.current_security_epoch();
    let events = store.audit_events().len();
    let reply = node
        .patch(
            "/_plugins/_security/api/internalusers/alice",
            json!([{"op": "replace", "path": "/password", "value": "rotated-secret"}]),
        )
        .await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.json);
    expect_mutation(&store, epoch, events, "PATCH", "internalusers", "alice");
    let reply = node
        .get("/_plugins/_security/api/internalusers/alice")
        .await;
    assert!(reply.json["alice"].get("password").is_none());
    assert!(!String::from_utf8_lossy(&reply.raw).contains("rotated-secret"));
    assert_eq!(reply.json["alice"]["hash"], "");
    let stored = store.get_raw("internalusers");
    let hash = stored["alice"]["hash"].as_str().expect("hash");
    assert!(verify_password("rotated-secret", hash).expect("verify rotated"));
    assert!(!verify_password("s3cret-password", hash).expect("old password rejected"));

    // Collection-level PATCH adding a new user with a plaintext password.
    let epoch = store.current_security_epoch();
    let events = store.audit_events().len();
    let reply = node
        .patch(
            "/_plugins/_security/api/internalusers",
            json!([{
                "op": "add",
                "path": "/bob",
                "value": {"password": "bob-secret", "roles": ["user"]}
            }]),
        )
        .await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.json);
    expect_mutation(&store, epoch, events, "PATCH", "internalusers", "*");
    let reply = node.get("/_plugins/_security/api/internalusers/bob").await;
    assert_eq!(reply.status, StatusCode::OK);
    assert!(reply.json["bob"].get("password").is_none());
    assert!(!String::from_utf8_lossy(&reply.raw).contains("bob-secret"));
    assert_eq!(reply.json["bob"]["hash"], "");
    let stored = store.get_raw("internalusers");
    let hash = stored["bob"]["hash"].as_str().expect("hash");
    assert!(verify_password("bob-secret", hash).expect("verify bob"));

    // DELETE bumps epoch + audit and subsequent GET is a resource 404.
    let epoch = store.current_security_epoch();
    let events = store.audit_events().len();
    let reply = node
        .delete("/_plugins/_security/api/internalusers/alice")
        .await;
    assert_eq!(reply.status, StatusCode::OK);
    expect_mutation(&store, epoch, events, "DELETE", "internalusers", "alice");
    let reply = node
        .get("/_plugins/_security/api/internalusers/alice")
        .await;
    assert_eq!(reply.status, StatusCode::NOT_FOUND);
    assert_eq!(reply.json["error"]["type"], "resource_not_found_exception");

    node.shutdown().await;
}

#[tokio::test]
async fn collection_resources_crud_patch_and_atomic_rollback() {
    let node = Node::start().await;
    let store = Arc::clone(&node.store);

    struct Case {
        kind: &'static str,
        collection_path: &'static str,
        id: &'static str,
        initial: Value,
        patch: Value,
        expected: Value,
    }

    let cases = vec![
        Case {
            kind: "roles",
            collection_path: "/_plugins/_security/api/roles",
            id: "role1",
            initial: json!({
                "cluster_permissions": ["cluster_composite_ops"],
                "index_permissions": []
            }),
            patch: json!([
                {"op": "add", "path": "/index_permissions/-", "value": {"index_patterns": ["logs-*"], "allowed_actions": ["read"]}},
                {"op": "replace", "path": "/cluster_permissions/0", "value": "cluster_monitor"}
            ]),
            expected: json!({
                "cluster_permissions": ["cluster_monitor"],
                "index_permissions": [{"index_patterns": ["logs-*"], "allowed_actions": ["read"]}]
            }),
        },
        Case {
            kind: "rolesmapping",
            collection_path: "/_plugins/_security/api/rolesmapping",
            id: "role1",
            initial: json!({"backend_roles": ["ops"], "users": ["alice"]}),
            patch: json!([
                {"op": "add", "path": "/users/-", "value": "bob"},
                {"op": "replace", "path": "/backend_roles/0", "value": "admin"}
            ]),
            expected: json!({"backend_roles": ["admin"], "users": ["alice", "bob"]}),
        },
        Case {
            kind: "actiongroups",
            collection_path: "/_plugins/_security/api/actiongroups",
            id: "ag1",
            initial: json!({
                "allowed_actions": ["indices:data/read/*"],
                "type": "index"
            }),
            patch: json!([
                {"op": "add", "path": "/allowed_actions/-", "value": "indices:admin/*"},
                {"op": "replace", "path": "/type", "value": "cluster"}
            ]),
            expected: json!({
                "allowed_actions": ["indices:data/read/*", "indices:admin/*"],
                "type": "cluster"
            }),
        },
        Case {
            kind: "tenants",
            collection_path: "/_plugins/_security/api/tenants",
            id: "tenant1",
            initial: json!({"description": "team", "admin_users": ["admin"]}),
            patch: json!([
                {"op": "replace", "path": "/description", "value": "updated team"},
                {"op": "add", "path": "/admin_users/-", "value": "ops"}
            ]),
            expected: json!({"description": "updated team", "admin_users": ["admin", "ops"]}),
        },
        Case {
            kind: "nodesdn",
            collection_path: "/_plugins/_security/api/nodesdn",
            id: "cluster1",
            initial: json!({"nodes_dn": ["CN=a"]}),
            patch: json!([
                {"op": "add", "path": "/nodes_dn/-", "value": "CN=b"},
                {"op": "replace", "path": "/nodes_dn/0", "value": "CN=root"}
            ]),
            expected: json!({"nodes_dn": ["CN=root", "CN=b"]}),
        },
    ];

    for case in cases {
        let resource_path = format!("{}/{}", case.collection_path, case.id);
        let epoch = store.current_security_epoch();
        let events = store.audit_events().len();
        let reply = node.put(&resource_path, case.initial.clone()).await;
        assert_eq!(
            reply.status,
            StatusCode::CREATED,
            "{} create failed: {}",
            case.kind,
            reply.json
        );
        expect_mutation(&store, epoch, events, "PUT", case.kind, case.id);

        let reply = node.get(&resource_path).await;
        assert_eq!(reply.status, StatusCode::OK);
        assert_eq!(reply.json[case.id], case.initial, "{}", case.kind);

        let epoch = store.current_security_epoch();
        let events = store.audit_events().len();
        let reply = node.patch(&resource_path, case.patch.clone()).await;
        assert_eq!(
            reply.status,
            StatusCode::OK,
            "{} patch failed: {}",
            case.kind,
            reply.json
        );
        expect_mutation(&store, epoch, events, "PATCH", case.kind, case.id);

        let reply = node.get(&resource_path).await;
        assert_eq!(reply.json[case.id], case.expected, "{}", case.kind);
        for (key, expected_value) in case.expected.as_object().expect("expected object") {
            assert_eq!(&reply.json[case.id][key], expected_value, "{}", case.kind);
        }

        // Invalid patch rolls back atomically and does not bump epoch or audit.
        let epoch = store.current_security_epoch();
        let events = store.audit_events().len();
        let bad_patch = json!([
            {"op": "replace", "path": "/nonexistent_field_ok", "value": 1},
        ]);
        let bad_patch = if case.kind == "tenants" {
            json!([
                {"op": "replace", "path": "/description", "value": "rolled-back"},
                {"op": "remove", "path": "/missing"}
            ])
        } else {
            bad_patch
        };
        let reply = node.patch(&resource_path, bad_patch).await;
        assert_eq!(
            reply.status,
            StatusCode::BAD_REQUEST,
            "{} bad patch: {}",
            case.kind,
            reply.json
        );
        expect_no_mutation(&store, epoch, events, case.kind);
        let reply = node.get(&resource_path).await;
        assert_eq!(reply.json[case.id], case.expected, "{} rollback", case.kind);

        // Resource-level remove op on an existing collection key.
        if case.kind == "roles" {
            let epoch = store.current_security_epoch();
            let events = store.audit_events().len();
            let reply = node
                .patch(
                    &resource_path,
                    json!([{"op": "remove", "path": "/index_permissions/0"}]),
                )
                .await;
            assert_eq!(reply.status, StatusCode::OK, "{}", reply.json);
            expect_mutation(&store, epoch, events, "PATCH", "roles", "role1");
            let reply = node.get(&resource_path).await;
            assert_eq!(reply.json["role1"]["index_permissions"], json!([]));

            // Collection-level PATCH.
            let epoch = store.current_security_epoch();
            let events = store.audit_events().len();
            let reply = node
                .patch(
                    case.collection_path,
                    json!([{
                        "op": "add",
                        "path": "/role2",
                        "value": {"cluster_permissions": ["cluster:monitor/*"]}
                    }]),
                )
                .await;
            assert_eq!(reply.status, StatusCode::OK, "{}", reply.json);
            expect_mutation(&store, epoch, events, "PATCH", "roles", "*");
            let reply = node.get("/_plugins/_security/api/roles").await;
            assert_eq!(
                reply.json["role2"]["cluster_permissions"],
                json!(["cluster:monitor/*"])
            );

            // Legacy collection mirror.
            let reply = node.get("/_opendistro/_security/api/roles").await;
            assert_eq!(reply.status, StatusCode::OK);
            assert_eq!(
                reply.json["role2"]["cluster_permissions"],
                json!(["cluster:monitor/*"])
            );
        }

        let epoch = store.current_security_epoch();
        let events = store.audit_events().len();
        let reply = node.delete(&resource_path).await;
        assert_eq!(reply.status, StatusCode::OK, "{}", reply.json);
        expect_mutation(&store, epoch, events, "DELETE", case.kind, case.id);
        let reply = node.get(&resource_path).await;
        assert_eq!(reply.status, StatusCode::NOT_FOUND);
        assert_eq!(reply.json["error"]["type"], "resource_not_found_exception");
    }

    node.shutdown().await;
}

#[tokio::test]
async fn singleton_configs_patch_and_atomic_rollback() {
    let node = Node::start().await;
    let store = Arc::clone(&node.store);

    // securityconfig
    let reply = node.get("/_plugins/_security/api/securityconfig").await;
    assert_eq!(reply.status, StatusCode::OK);
    assert!(reply.json.get("dynamic").is_some());

    let epoch = store.current_security_epoch();
    let events = store.audit_events().len();
    let reply = node
        .put(
            "/_plugins/_security/api/securityconfig/config",
            json!({
                "dynamic": {
                    "kibana": {
                        "multitenancy_enabled": false,
                        "private_tenant_enabled": true,
                        "default_tenant": ""
                    }
                }
            }),
        )
        .await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.json);
    expect_mutation(&store, epoch, events, "PUT", "securityconfig", "*");

    let epoch = store.current_security_epoch();
    let events = store.audit_events().len();
    let reply = node
        .patch(
            "/_plugins/_security/api/securityconfig",
            json!([
                {"op": "add", "path": "/dynamic/http", "value": {"anonymous_auth_enabled": true}},
                {"op": "replace", "path": "/dynamic/kibana/multitenancy_enabled", "value": true},
                {"op": "add", "path": "/dynamic/authz", "value": {"roles": {}}}
            ]),
        )
        .await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.json);
    expect_mutation(&store, epoch, events, "PATCH", "securityconfig", "*");
    let reply = node.get("/_plugins/_security/api/securityconfig").await;
    assert_eq!(
        reply.json["dynamic"]["kibana"]["multitenancy_enabled"],
        true
    );
    assert_eq!(
        reply.json["dynamic"]["http"]["anonymous_auth_enabled"],
        true
    );

    let epoch = store.current_security_epoch();
    let events = store.audit_events().len();
    let reply = node
        .patch(
            "/_plugins/_security/api/securityconfig",
            json!([
                {"op": "replace", "path": "/dynamic/kibana/multitenancy_enabled", "value": false},
                {"op": "remove", "path": "/dynamic/nope"}
            ]),
        )
        .await;
    assert_eq!(reply.status, StatusCode::BAD_REQUEST);
    expect_no_mutation(&store, epoch, events, "securityconfig bad patch");
    let reply = node.get("/_plugins/_security/api/securityconfig").await;
    assert_eq!(
        reply.json["dynamic"]["kibana"]["multitenancy_enabled"],
        true
    );

    let epoch = store.current_security_epoch();
    let events = store.audit_events().len();
    let reply = node
        .patch(
            "/_plugins/_security/api/securityconfig",
            json!([{"op": "remove", "path": "/dynamic/http"}]),
        )
        .await;
    assert_eq!(reply.status, StatusCode::OK);
    expect_mutation(&store, epoch, events, "PATCH", "securityconfig", "*");
    let reply = node.get("/_plugins/_security/api/securityconfig").await;
    assert!(reply.json["dynamic"].get("http").is_none());

    // audit
    let epoch = store.current_security_epoch();
    let events = store.audit_events().len();
    let reply = node
        .put(
            "/_plugins/_security/api/audit/config",
            json!({"enabled": true, "audit": {"enable_rest": true}}),
        )
        .await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.json);
    expect_mutation(&store, epoch, events, "PUT", "audit", "*");

    let epoch = store.current_security_epoch();
    let events = store.audit_events().len();
    let reply = node
        .patch(
            "/_plugins/_security/api/audit",
            json!([
                {"op": "replace", "path": "/audit/enable_rest", "value": false},
                {"op": "add", "path": "/compliance", "value": {"enabled": true}}
            ]),
        )
        .await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.json);
    expect_mutation(&store, epoch, events, "PATCH", "audit", "*");
    let reply = node.get("/_plugins/_security/api/audit").await;
    assert_eq!(reply.json["audit"]["enable_rest"], false);
    assert_eq!(reply.json["compliance"]["enabled"], true);

    let epoch = store.current_security_epoch();
    let events = store.audit_events().len();
    let reply = node
        .patch(
            "/_plugins/_security/api/audit",
            json!([
                {"op": "replace", "path": "/enabled", "value": false},
                {"op": "remove", "path": "/not_here"}
            ]),
        )
        .await;
    assert_eq!(reply.status, StatusCode::BAD_REQUEST);
    expect_no_mutation(&store, epoch, events, "audit bad patch");
    let reply = node.get("/_plugins/_security/api/audit").await;
    assert_eq!(reply.json["enabled"], true);

    // allowlist
    let epoch = store.current_security_epoch();
    let events = store.audit_events().len();
    let reply = node
        .put(
            "/_plugins/_security/api/allowlist",
            json!({"enabled": true, "requests": {"GET /_cat/indices": {}}}),
        )
        .await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.json);
    expect_mutation(&store, epoch, events, "PUT", "allowlist", "*");

    let epoch = store.current_security_epoch();
    let events = store.audit_events().len();
    let reply = node
        .patch(
            "/_plugins/_security/api/allowlist",
            json!([
                {"op": "add", "path": "/requests/PUT ~1_cat~1indices", "value": {}},
                {"op": "replace", "path": "/enabled", "value": false}
            ]),
        )
        .await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.json);
    expect_mutation(&store, epoch, events, "PATCH", "allowlist", "*");
    let reply = node.get("/_plugins/_security/api/allowlist").await;
    assert_eq!(reply.json["enabled"], false);
    assert!(reply.json["requests"].get("PUT /_cat/indices").is_some());

    let epoch = store.current_security_epoch();
    let events = store.audit_events().len();
    let reply = node
        .patch(
            "/_plugins/_security/api/allowlist",
            json!([
                {"op": "remove", "path": "/requests/GET ~1_cat~1indices"},
                {"op": "remove", "path": "/requests/PUT ~1_cat~1indices"},
                {"op": "remove", "path": "/requests/missing"}
            ]),
        )
        .await;
    assert_eq!(reply.status, StatusCode::BAD_REQUEST);
    expect_no_mutation(&store, epoch, events, "allowlist bad patch");
    let reply = node.get("/_plugins/_security/api/allowlist").await;
    assert!(reply.json["requests"].get("GET /_cat/indices").is_some());
    assert!(reply.json["requests"].get("PUT /_cat/indices").is_some());

    let epoch = store.current_security_epoch();
    let events = store.audit_events().len();
    let reply = node
        .patch(
            "/_plugins/_security/api/allowlist",
            json!([{"op": "remove", "path": "/requests/GET ~1_cat~1indices"}]),
        )
        .await;
    assert_eq!(reply.status, StatusCode::OK);
    expect_mutation(&store, epoch, events, "PATCH", "allowlist", "*");
    let reply = node.get("/_plugins/_security/api/allowlist").await;
    assert!(reply.json["requests"].get("GET /_cat/indices").is_none());

    node.shutdown().await;
}

#[tokio::test]
async fn legacy_opendistro_aliases_return_identical_results() {
    let node = Node::start().await;
    let store = Arc::clone(&node.store);

    // Mutations through modern and legacy prefixes share identical state.
    let reply = node
        .put(
            "/_plugins/_security/api/roles/roleA",
            json!({"cluster_permissions": ["cluster_composite_ops"]}),
        )
        .await;
    assert_eq!(reply.status, StatusCode::CREATED);
    let reply = node
        .put(
            "/_opendistro/_security/api/roles/roleB",
            json!({"cluster_permissions": ["cluster_monitor"]}),
        )
        .await;
    assert_eq!(reply.status, StatusCode::CREATED);

    let modern = node.get("/_plugins/_security/api/roles").await;
    let legacy = node.get("/_opendistro/_security/api/roles").await;
    assert_eq!(modern.status, legacy.status);
    assert_eq!(modern.json, legacy.json);
    assert!(legacy.json.get("roleA").is_some());
    assert!(legacy.json.get("roleB").is_some());

    let modern = node.get("/_plugins/_security/api/roles/roleA").await;
    let legacy = node.get("/_opendistro/_security/api/roles/roleA").await;
    assert_eq!(modern.status, legacy.status);
    assert_eq!(modern.json, legacy.json);

    // Legacy PATCH collection + resource mirrors.
    let epoch = store.current_security_epoch();
    let events = store.audit_events().len();
    let reply = node
        .patch(
            "/_opendistro/_security/api/roles",
            json!([{
                "op": "add",
                "path": "/roleC",
                "value": {"cluster_permissions": ["cluster:monitor/*"]}
            }]),
        )
        .await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.json);
    expect_mutation(&store, epoch, events, "PATCH", "roles", "*");

    let epoch = store.current_security_epoch();
    let events = store.audit_events().len();
    let reply = node
        .patch(
            "/_opendistro/_security/api/roles/roleC",
            json!([{"op": "add", "path": "/cluster_permissions/-", "value": "cluster:admin/*"}]),
        )
        .await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.json);
    expect_mutation(&store, epoch, events, "PATCH", "roles", "roleC");
    let reply = node.get("/_plugins/_security/api/roles/roleC").await;
    assert_eq!(
        reply.json["roleC"]["cluster_permissions"],
        json!(["cluster:monitor/*", "cluster:admin/*"])
    );

    // All collection mirrors (including legacy-only collection endpoints) return identical data.
    for (modern_path, legacy_path) in [
        (
            "/_plugins/_security/api/internalusers",
            "/_opendistro/_security/api/internalusers",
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
            "/_plugins/_security/api/audit",
            "/_opendistro/_security/api/audit",
        ),
        (
            "/_plugins/_security/api/audit/config",
            "/_opendistro/_security/api/audit/config",
        ),
        (
            "/_plugins/_security/api/securityconfig/config",
            "/_opendistro/_security/api/securityconfig/config",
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
            "/_plugins/_security/api/resource_sharing",
            "/_opendistro/_security/api/resource_sharing",
        ),
        (
            "/_plugins/_security/api/certificates",
            "/_opendistro/_security/api/certificates",
        ),
    ] {
        let modern = node.get(modern_path).await;
        let legacy = node.get(legacy_path).await;
        modern.assert_route_resolved(modern_path);
        legacy.assert_route_resolved(legacy_path);
        assert_eq!(
            modern.status, legacy.status,
            "status mismatch {modern_path} vs {legacy_path}"
        );
        assert_eq!(
            modern.json, legacy.json,
            "body mismatch {modern_path} vs {legacy_path}"
        );
    }

    // Legacy kibanainfo ↔ modern dashboardsinfo, plus modern kibanainfo alias.
    let modern = node.get("/_plugins/_security/dashboardsinfo").await;
    let legacy = node.get("/_opendistro/_security/dashboardsinfo").await;
    let kibanainfo = node.get("/_opendistro/_security/kibanainfo").await;
    let modern_kibanainfo = node.get("/_plugins/_security/kibanainfo").await;
    assert_eq!(modern.status, StatusCode::OK);
    assert_eq!(modern.json, legacy.json);
    assert_eq!(modern.json, kibanainfo.json);
    assert_eq!(modern.json, modern_kibanainfo.json);

    // Legacy audit/config GET/PATCH/PUT aliases.
    let reply = node
        .put(
            "/_opendistro/_security/api/audit",
            json!({"enabled": true, "audit": {"enable_rest": true}}),
        )
        .await;
    assert_eq!(reply.status, StatusCode::OK);
    let modern = node.get("/_plugins/_security/api/audit/config").await;
    assert_eq!(modern.status, StatusCode::OK);
    assert_eq!(modern.json["enabled"], true);
    let reply = node
        .patch(
            "/_opendistro/_security/api/audit/config",
            json!([{"op": "replace", "path": "/enabled", "value": false}]),
        )
        .await;
    assert_eq!(reply.status, StatusCode::OK);
    let legacy = node.get("/_opendistro/_security/api/audit").await;
    assert_eq!(legacy.json["enabled"], false);

    // Legacy securityconfig/config GET/PATCH aliases.
    let reply = node
        .put(
            "/_opendistro/_security/api/securityconfig",
            json!({"dynamic": {"kibana": {"multitenancy_enabled": true}}}),
        )
        .await;
    assert_eq!(reply.status, StatusCode::OK);
    let reply = node
        .patch(
            "/_opendistro/_security/api/securityconfig/config",
            json!([{"op": "add", "path": "/dynamic/http", "value": {"anonymous_auth_enabled": false}}]),
        )
        .await;
    assert_eq!(reply.status, StatusCode::OK);
    let modern = node.get("/_plugins/_security/api/securityconfig").await;
    assert!(modern.json["dynamic"].get("http").is_some());

    // Legacy distinguishednames mirrors share storage with nodesdn.
    let reply = node
        .put(
            "/_opendistro/_security/api/distinguishednames/cluster1",
            json!({"nodes_dn": ["CN=legacy"]}),
        )
        .await;
    assert_eq!(reply.status, StatusCode::CREATED);
    let reply = node.get("/_plugins/_security/api/nodesdn/cluster1").await;
    assert_eq!(reply.status, StatusCode::OK);
    assert_eq!(reply.json["cluster1"]["nodes_dn"], json!(["CN=legacy"]));
    let reply = node
        .patch(
            "/_plugins/_security/api/distinguishednames/cluster1",
            json!([{"op": "add", "path": "/nodes_dn/-", "value": "CN=second"}]),
        )
        .await;
    assert_eq!(reply.status, StatusCode::OK);
    let legacy = node
        .get("/_opendistro/_security/api/nodesdn/cluster1")
        .await;
    assert_eq!(
        legacy.json["cluster1"]["nodes_dn"],
        json!(["CN=legacy", "CN=second"])
    );

    // Per-user cache flush legacy alias.
    let epoch = store.current_security_epoch();
    let events = store.audit_events().len();
    let reply = node
        .delete("/_opendistro/_security/api/cache/user/alice")
        .await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.json);
    expect_mutation(&store, epoch, events, "DELETE", "cache", "alice");

    // Legacy SSL reload POST resolves (400 when no TLS callback configured, never route-not-found).
    let reply = node
        .send(
            Method::POST,
            "/_opendistro/_security/api/ssl/http/reloadcerts",
            "",
        )
        .await;
    reply.assert_route_resolved("legacy ssl reload POST");
    assert_eq!(reply.status, StatusCode::BAD_REQUEST);

    node.shutdown().await;
}

#[tokio::test]
async fn misc_security_endpoints_and_mutations() {
    let node = Node::start().await;
    let store = Arc::clone(&node.store);

    for path in [
        "/_plugins/_security/health",
        "/_opendistro/_security/health",
    ] {
        let reply = node.get(path).await;
        assert_eq!(reply.status, StatusCode::OK);
        assert_eq!(reply.json["status"], "UP");
        let reply = node.post(path, "").await;
        assert_eq!(reply.status, StatusCode::OK);
        assert_eq!(reply.json["status"], "UP");
    }

    for path in [
        "/_plugins/_security/authinfo",
        "/_opendistro/_security/authinfo",
    ] {
        let reply = node.get(path).await;
        assert_eq!(reply.status, StatusCode::OK);
        assert_eq!(reply.json["user_name"], "admin");
        let reply = node.post(path, "").await;
        assert_eq!(reply.status, StatusCode::OK);
        assert_eq!(reply.json["user_name"], "admin");
    }

    let reply = node.get("/_plugins/_security/api/account").await;
    assert_eq!(reply.status, StatusCode::OK);
    assert_eq!(reply.json["user_name"], "admin");
    let reply = node
        .put(
            "/_plugins/_security/api/internalusers/admin",
            json!({"password": "first-account-pass"}),
        )
        .await;
    assert!(reply.status.is_success(), "{}", reply.json);
    for body in [
        json!({"password": "account-pass"}),
        json!({"password": "account-pass", "current_password": "wrong"}),
    ] {
        let reply = node.put("/_plugins/_security/api/account", body).await;
        assert_eq!(reply.status, StatusCode::BAD_REQUEST, "{}", reply.json);
    }
    let epoch = store.current_security_epoch();
    let events = store.audit_events().len();
    let reply = node
        .put(
            "/_plugins/_security/api/account",
            json!({"password": "account-pass", "current_password": "first-account-pass"}),
        )
        .await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.json);
    assert_eq!(store.current_security_epoch(), epoch + 1);
    assert_eq!(store.audit_events().len(), events + 1);
    let reply = node
        .get("/_plugins/_security/api/internalusers/admin")
        .await;
    assert_eq!(reply.status, StatusCode::OK);
    assert!(reply.json["admin"].get("password").is_none());
    assert!(!String::from_utf8_lossy(&reply.raw).contains("account-pass"));

    let reply = node.get("/_plugins/_security/api/cache").await;
    assert_eq!(reply.status, StatusCode::OK);
    assert!(reply.json.get("cache_stats").is_some());
    for bad in [Method::POST, Method::PUT] {
        let reply = node
            .send(bad.clone(), "/_plugins/_security/api/cache", "")
            .await;
        assert_eq!(reply.status, StatusCode::NOT_IMPLEMENTED, "{bad}");
    }
    let epoch = store.current_security_epoch();
    let events = store.audit_events().len();
    let reply = node.delete("/_plugins/_security/api/cache").await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.json);
    expect_mutation(&store, epoch, events, "DELETE", "cache", "*");

    let epoch = store.current_security_epoch();
    let events = store.audit_events().len();
    let reply = node
        .delete("/_plugins/_security/api/cache/user/alice")
        .await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.json);
    expect_mutation(&store, epoch, events, "DELETE", "cache", "alice");

    let epoch = store.current_security_epoch();
    let events = store.audit_events().len();
    let reply = node.post("/_plugins/_security/api/authtoken", "{}").await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.json);
    assert_eq!(reply.json["status"], "OK");
    assert!(reply.json.get("token").is_none());
    assert_eq!(store.current_security_epoch(), epoch);
    assert_eq!(store.audit_events().len(), events);

    // On-behalf-of tokens are off until the configuration switches them on.
    let reply = node
        .post(
            "/_plugins/_security/api/generateonbehalfoftoken",
            r#"{"description":"x"}"#,
        )
        .await;
    assert_eq!(reply.status, StatusCode::BAD_REQUEST);
    assert!(
        reply
            .json
            .as_str()
            .is_some_and(|text| text.contains("has been disabled"))
    );

    let reply = node
        .post(
            "/_plugins/_security/api/internalusers/alice/authtoken",
            "{}",
        )
        .await;
    assert_eq!(reply.status, StatusCode::NOT_FOUND, "{}", reply.json);
    assert_eq!(reply.json["message"], "user 'alice' not found.");

    // A user that is no service account gets no token.
    let reply = node
        .put(
            "/_plugins/_security/api/internalusers/alice",
            json!({"password": "Str0ng!Passw0rd"}),
        )
        .await;
    assert_eq!(reply.status, StatusCode::CREATED, "{}", reply.json);
    let reply = node
        .post(
            "/_plugins/_security/api/internalusers/alice/authtoken",
            "{}",
        )
        .await;
    assert_eq!(reply.status, StatusCode::BAD_REQUEST, "{}", reply.json);

    let epoch = store.current_security_epoch();
    let events = store.audit_events().len();
    let reply = node.post("/_plugins/_security/api/migrate", "{}").await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.json);
    expect_mutation(&store, epoch, events, "POST", "migrate", "*");

    let reply = node.get("/_plugins/_security/api/validate").await;
    assert_eq!(reply.status, StatusCode::OK);
    assert_eq!(reply.json["valid"], true);

    for path in [
        "/_plugins/_security/dashboardsinfo",
        "/_opendistro/_security/dashboardsinfo",
        "/_plugins/_security/kibanainfo",
        "/_opendistro/_security/kibanainfo",
    ] {
        let reply = node.get(path).await;
        assert_eq!(reply.status, StatusCode::OK);
        assert_eq!(reply.json["user_name"], "admin");
        let reply = node.post(path, "{}").await;
        assert_eq!(reply.status, StatusCode::OK);
        assert_eq!(reply.json["user_name"], "admin");
    }

    for path in [
        "/_plugins/_security/tenantinfo",
        "/_opendistro/_security/tenantinfo",
    ] {
        let reply = node.get(path).await;
        assert_eq!(reply.status, StatusCode::OK);
        assert_eq!(reply.json["user_name"], "admin");
        let reply = node.post(path, "").await;
        assert_eq!(reply.status, StatusCode::OK);
        assert_eq!(reply.json["user_name"], "admin");
    }

    for path in [
        "/_plugins/_security/sslinfo",
        "/_opendistro/_security/sslinfo",
    ] {
        let reply = node.get(path).await;
        assert_eq!(reply.status, StatusCode::OK);
        assert!(reply.json.get("http_enabled").is_some());
    }

    for path in [
        "/_plugins/_security/whoami",
        "/_opendistro/_security/whoami",
    ] {
        let reply = node.get(path).await;
        assert_eq!(reply.status, StatusCode::OK);
        assert_eq!(reply.json["user_name"], "admin");
        let reply = node.post(path, "{}").await;
        assert_eq!(reply.status, StatusCode::OK);
        assert_eq!(reply.json["user_name"], "admin");
    }
    let reply = node.get("/_opendistro/_security/whoamiprotected").await;
    assert_eq!(reply.status, StatusCode::OK);
    assert_eq!(reply.json["user_name"], "admin");

    let reply = node.get("/_plugins/_security/api/permissionsinfo").await;
    assert_eq!(reply.status, StatusCode::OK);
    assert_eq!(reply.json["has_api_access"], true);

    let reply = node.get("/_plugins/_security/api/_upgrade_check").await;
    assert_eq!(reply.status, StatusCode::OK);
    assert_eq!(reply.json["upgrade_required"], false);

    let epoch = store.current_security_epoch();
    let events = store.audit_events().len();
    let reply = node
        .post("/_plugins/_security/api/_upgrade_perform", "{}")
        .await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.json);
    expect_mutation(&store, epoch, events, "POST", "migrate", "upgrade");

    let reply = node.get("/_plugins/_security/api/certificates").await;
    assert_eq!(reply.status, StatusCode::OK);
    assert!(reply.json["http_certificates_list"].is_array());
    let reply = node.get("/_plugins/_security/api/certificates/node1").await;
    assert_eq!(reply.status, StatusCode::OK);
    assert_eq!(reply.json["node_id"], "node1");

    let reply = node.get("/_plugins/_security/api/ssl/certs").await;
    assert_eq!(reply.status, StatusCode::OK);
    assert!(reply.json["http_certificates_list"].is_array());

    let reply = node.get("/_plugins/_security/api/resource_sharing").await;
    assert_eq!(reply.status, StatusCode::OK);
    let epoch = store.current_security_epoch();
    let events = store.audit_events().len();
    let reply = node
        .put(
            "/_plugins/_security/api/resource_sharing",
            json!({"enabled": true, "sharing": {}}),
        )
        .await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.json);
    expect_mutation(&store, epoch, events, "PUT", "resource_sharing", "*");
    let reply = node
        .patch(
            "/_plugins/_security/api/resource_sharing",
            json!([{"op": "replace", "path": "/enabled", "value": false}]),
        )
        .await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.json);
    let reply = node.get("/_plugins/_security/api/resource_sharing").await;
    assert_eq!(reply.json["enabled"], false);

    node.shutdown().await;
}

fn concrete_path(template: &str) -> String {
    template
        .replace("{username}", "alice")
        .replace("{role}", "role1")
        .replace("{action_group}", "ag1")
        .replace("{tenant}", "tenant1")
        .replace("{cluster_name}", "cluster1")
        .replace("{node_id}", "node1")
}

fn body_for_operation(method: Method, path: &str) -> &'static str {
    match method {
        Method::PATCH => "[]",
        Method::PUT => {
            if path.ends_with("/account") {
                r#"{"password":"route-check"}"#
            } else if path.contains("/internalusers/") || path.contains("/user/") {
                r#"{"roles":["read"]}"#
            } else if path.contains("/audit") {
                r#"{"enabled":false,"audit":{"enable_rest":false}}"#
            } else if path.ends_with("/allowlist") {
                r#"{"enabled":false,"requests":{}}"#
            } else {
                "{}"
            }
        }
        Method::POST => "{}",
        _ => "",
    }
}

fn http_method(op: quorix_http::HttpMethod) -> Method {
    match op {
        quorix_http::HttpMethod::Get => Method::GET,
        quorix_http::HttpMethod::Post => Method::POST,
        quorix_http::HttpMethod::Put => Method::PUT,
        quorix_http::HttpMethod::Delete => Method::DELETE,
        quorix_http::HttpMethod::Patch => Method::PATCH,
        quorix_http::HttpMethod::Head => Method::HEAD,
        quorix_http::HttpMethod::Options => Method::OPTIONS,
    }
}

#[tokio::test]
async fn all_145_declared_security_routes_resolve_cleanly() {
    assert_eq!(SECURITY_API_ROUTE_COUNT, 145);
    assert_eq!(SECURITY_API_OPERATIONS.len(), 145);
    let openapi_security: Vec<_> = OPENAPI_ROUTES
        .iter()
        .filter(|route| route.namespace == "security")
        .map(|route| (route.method, route.path_template))
        .collect();
    assert_eq!(openapi_security.len(), 145);

    let router = PriorityDfaRouter::new();
    for op in SECURITY_API_OPERATIONS {
        let path = concrete_path(op.path);
        let matched = router
            .match_route(op.method, &path)
            .unwrap_or_else(|err| panic!("router failed for {} {}: {err}", op.method, path));
        assert_eq!(matched.route.namespace, "security");
    }

    let node = Node::start().await;
    let mut visited = 0usize;
    for op in SECURITY_API_OPERATIONS {
        let path = concrete_path(op.path);
        let method = http_method(op.method);
        let body = body_for_operation(method.clone(), &path);
        let reply = node.send(method.clone(), &path, body).await;
        let context = format!("{} {} ({})", method, path, op.operation_group);
        if op.operation_group == "security.cache" && matches!(method, Method::POST | Method::PUT) {
            assert_eq!(reply.status, StatusCode::NOT_IMPLEMENTED, "{context}");
            assert_eq!(
                reply.json["message"],
                format!("Method {} not supported for this action.", method.as_str()),
                "{context}: {}",
                reply.json
            );
        } else {
            reply.assert_route_resolved(&context);
            assert!(
                reply.status.is_success() || reply.status.is_client_error(),
                "{context}: unexpected server error {}: {}",
                reply.status,
                reply.json
            );
        }
        visited += 1;
    }
    assert_eq!(visited, 145);

    // Extra legacy mirror routes not present in the pinned OpenAPI table must also resolve.
    let extra_routes: &[(Method, &str, &str)] = &[
        (Method::GET, "/_opendistro/_security/api/roles", ""),
        (Method::PATCH, "/_opendistro/_security/api/roles", "[]"),
        (Method::GET, "/_opendistro/_security/api/internalusers", ""),
        (
            Method::PATCH,
            "/_opendistro/_security/api/internalusers",
            "[]",
        ),
        (Method::GET, "/_opendistro/_security/api/rolesmapping", ""),
        (
            Method::PATCH,
            "/_opendistro/_security/api/rolesmapping",
            "[]",
        ),
        (Method::GET, "/_opendistro/_security/api/actiongroups", ""),
        (
            Method::PATCH,
            "/_opendistro/_security/api/actiongroups",
            "[]",
        ),
        (Method::GET, "/_opendistro/_security/api/tenants", ""),
        (Method::PATCH, "/_opendistro/_security/api/tenants", "[]"),
        (Method::GET, "/_opendistro/_security/api/nodesdn", ""),
        (Method::PATCH, "/_opendistro/_security/api/nodesdn", "[]"),
        (
            Method::GET,
            "/_plugins/_security/api/distinguishednames",
            "",
        ),
        (
            Method::PATCH,
            "/_plugins/_security/api/distinguishednames",
            "[]",
        ),
        (
            Method::GET,
            "/_plugins/_security/api/distinguishednames/cluster1",
            "",
        ),
        (
            Method::PUT,
            "/_plugins/_security/api/distinguishednames/cluster1",
            r#"{"nodes_dn":["CN=x"]}"#,
        ),
        (
            Method::PATCH,
            "/_plugins/_security/api/distinguishednames/cluster1",
            "[]",
        ),
        (
            Method::DELETE,
            "/_plugins/_security/api/distinguishednames/cluster1",
            "",
        ),
        (
            Method::GET,
            "/_opendistro/_security/api/distinguishednames",
            "",
        ),
        (Method::PATCH, "/_opendistro/_security/api/audit", "[]"),
        (
            Method::PUT,
            "/_opendistro/_security/api/audit",
            r#"{"enabled":false}"#,
        ),
        (Method::GET, "/_opendistro/_security/api/audit/config", ""),
        (
            Method::PATCH,
            "/_opendistro/_security/api/audit/config",
            "[]",
        ),
        (Method::GET, "/_opendistro/_security/api/securityconfig", ""),
        (
            Method::PATCH,
            "/_opendistro/_security/api/securityconfig",
            "[]",
        ),
        (
            Method::PUT,
            "/_opendistro/_security/api/securityconfig",
            "{}",
        ),
        (
            Method::GET,
            "/_opendistro/_security/api/securityconfig/config",
            "",
        ),
        (
            Method::PATCH,
            "/_opendistro/_security/api/securityconfig/config",
            "[]",
        ),
        (
            Method::GET,
            "/_opendistro/_security/api/resource_sharing",
            "",
        ),
        (
            Method::PUT,
            "/_opendistro/_security/api/resource_sharing",
            "{}",
        ),
        (
            Method::PATCH,
            "/_opendistro/_security/api/resource_sharing",
            "[]",
        ),
        (
            Method::DELETE,
            "/_plugins/_security/api/cache/user/alice",
            "",
        ),
        (
            Method::DELETE,
            "/_opendistro/_security/api/cache/user/alice",
            "",
        ),
        (Method::GET, "/_opendistro/_security/dashboardsinfo", ""),
        (Method::POST, "/_opendistro/_security/dashboardsinfo", "{}"),
        (Method::GET, "/_plugins/_security/kibanainfo", ""),
        (Method::POST, "/_plugins/_security/kibanainfo", "{}"),
        (Method::GET, "/_opendistro/_security/whoami", ""),
        (Method::POST, "/_opendistro/_security/whoami", "{}"),
        (Method::GET, "/_opendistro/_security/whoamiprotected", ""),
        (Method::GET, "/_opendistro/_security/api/certificates", ""),
        (
            Method::GET,
            "/_opendistro/_security/api/certificates/node1",
            "",
        ),
        (
            Method::POST,
            "/_opendistro/_security/api/generateonbehalfoftoken",
            "{}",
        ),
        (Method::GET, "/_opendistro/_security/api/_upgrade_check", ""),
        (
            Method::POST,
            "/_opendistro/_security/api/_upgrade_perform",
            "{}",
        ),
        (
            Method::POST,
            "/_opendistro/_security/api/ssl/http/reloadcerts",
            "",
        ),
        (
            Method::POST,
            "/_opendistro/_security/api/ssl/transport/reloadcerts",
            "",
        ),
    ];
    for (method, path, body) in extra_routes {
        let reply = node.send(method.clone(), path, body).await;
        let context = format!("{} {}", method, path);
        reply.assert_route_resolved(&context);
        assert!(
            reply.status != StatusCode::NOT_IMPLEMENTED
                && reply.status != StatusCode::METHOD_NOT_ALLOWED,
            "{context}: {:?} {}",
            reply.status,
            reply.json
        );
    }

    node.shutdown().await;
}
