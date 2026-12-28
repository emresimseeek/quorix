//! ISM jobs run with the rights of the user who attached the policy.

#![deny(unsafe_code)]
#![cfg(not(miri))]

use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::sync::Arc;

use quorix_common::{BreakerLimits, CircuitBreakerRegistry};
use quorix_http::{
    HttpSecurityMode, HttpServerConfig, NodeHandshakeInfo, QuorixHttpServer, SingleNodeEngine,
    UnifiedHttpHandler, job_runner::run_jobs_once,
};
use quorix_security::base64_encode;
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

fn breakers() -> CircuitBreakerRegistry {
    let limit = 64 * 1024 * 1024;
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

async fn call(
    addr: SocketAddr,
    user: &str,
    method: &str,
    target: &str,
    body: &str,
) -> (u16, Value) {
    let auth = format!(
        "Basic {}",
        base64_encode(format!("{user}:{user}-pass").as_bytes())
    );
    let mut stream = TcpStream::connect(addr).await.expect("connect");
    let req = format!(
        "{method} {target} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\
         Authorization: {auth}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    );
    stream.write_all(req.as_bytes()).await.expect("write");
    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).await.expect("read");
    let split = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .expect("separator");
    let head = String::from_utf8_lossy(&raw[..split]).into_owned();
    let status = head
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .expect("status");
    (
        status,
        serde_json::from_slice(&raw[split + 4..]).unwrap_or(Value::Null),
    )
}

fn user_role(delete: bool) -> Value {
    let mut actions = vec![
        "indices:data/*",
        "indices:admin/get",
        "indices:admin/settings/update",
        "indices:admin/opensearch/ism/managedindex",
    ];
    if delete {
        actions.push("indices:admin/delete");
    }
    json!({
        "cluster_permissions": ["cluster:admin/opendistro/ism/*"],
        "index_permissions": [{"index_patterns": ["*"], "allowed_actions": actions}],
    })
}

fn delete_policy() -> String {
    json!({"policy": {
        "description": "delete",
        "default_state": "gone",
        "states": [{"name": "gone", "actions": [{"delete": {}}], "transitions": []}],
    }})
    .to_string()
}

#[tokio::test]
async fn policy_of_a_user_without_delete_right_cannot_delete_an_index() {
    let engine = SingleNodeEngine::new().expect("engine");
    let store = Arc::clone(engine.security_config_store());
    let user = |name: &str, password: &str, role: &str| {
        store
            .upsert_resource(
                "internalusers",
                name,
                json!({"password": password, "roles": [role], "backend_roles": [role]}),
                "system",
            )
            .expect("user");
    };
    user("admin", "admin-pass", "all_access");
    user("alice", "alice-pass", "ism_admin");
    user("bob", "bob-pass", "manage_ism");
    for (role, delete) in [("ism_admin", false), ("manage_ism", true)] {
        store
            .upsert_resource("roles", role, user_role(delete), "system")
            .expect("role");
    }
    let handler = Arc::new(UnifiedHttpHandler::new(
        Arc::clone(&engine),
        NodeHandshakeInfo::default(),
    ));
    let server = QuorixHttpServer::bind(
        HttpServerConfig::default()
            .with_bind_addr(SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0))
            .with_security_mode(HttpSecurityMode::Enforced),
        breakers(),
    )
    .await
    .expect("bind")
    .with_security_store(Arc::clone(&store))
    .with_observability_engine(Arc::clone(&engine))
    .expect("bind breakers");
    let addr = server.local_addr();
    let handle = server.start(handler);

    for index in ["idx_alice", "idx_bob"] {
        let (status, body) = call(addr, "admin", "PUT", &format!("/{index}"), "{}").await;
        assert!(status < 300, "{body}");
    }
    for who in ["alice", "bob"] {
        let (status, body) = call(
            addr,
            who,
            "PUT",
            &format!("/_plugins/_ism/policies/p_{who}"),
            &delete_policy(),
        )
        .await;
        assert!(status < 300, "{who} policy: {status} {body}");
        let (status, body) = call(
            addr,
            who,
            "POST",
            &format!("/_plugins/_ism/add/idx_{who}"),
            &json!({"policy_id": format!("p_{who}")}).to_string(),
        )
        .await;
        assert_eq!(status, 200, "{body}");
        assert_eq!(body["updated_indices"], 1, "{body}");
    }

    // Simulated hours: every round is a full job pass, no real waiting.
    let base: u64 = 1_900_000_000_000;
    for round in 1..=12u64 {
        run_jobs_once(&engine, base + round * 3_600_000);
    }

    let (bob_status, _) = call(addr, "admin", "HEAD", "/idx_bob", "").await;
    assert_eq!(bob_status, 404, "bob may delete his index");
    let (alice_status, _) = call(addr, "admin", "HEAD", "/idx_alice", "").await;
    assert_eq!(alice_status, 200, "alice has no delete right");

    // Alice cannot hand herself an index she may not manage: add skips it silently.
    store
        .upsert_resource(
            "roles",
            "ism_admin",
            json!({
                "cluster_permissions": ["cluster:admin/opendistro/ism/*"],
                "index_permissions": [{"index_patterns": ["idx_alice"],
                    "allowed_actions": ["indices:admin/opensearch/ism/managedindex", "indices:admin/get"]}],
            }),
            "system",
        )
        .expect("narrow role");
    let (status, _) = call(addr, "admin", "PUT", "/other_idx", "{}").await;
    assert!(status < 300);
    let (status, body) = call(
        addr,
        "alice",
        "POST",
        "/_plugins/_ism/add/other_idx",
        &json!({"policy_id": "p_alice"}).to_string(),
    )
    .await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["updated_indices"], 0, "{body}");

    handle.shutdown_and_wait().await.expect("shutdown");
}
