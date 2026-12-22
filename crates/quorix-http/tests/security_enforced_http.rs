//! Integration tests for global HTTP authentication/RBAC enforcement (`HttpSecurityMode::Enforced`).

#![deny(unsafe_code)]
#![cfg(not(miri))]

use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::sync::Arc;

use quorix_common::{BreakerLimits, CircuitBreakerRegistry};
use quorix_http::{
    HttpSecurityMode, HttpServerConfig, NodeHandshakeInfo, QuorixHttpServer, SingleNodeEngine,
    UnifiedHttpHandler,
};
use quorix_security::{SecurityConfigStore, base64_encode};
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

fn test_breakers() -> CircuitBreakerRegistry {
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

fn basic(user: &str, pass: &str) -> String {
    format!(
        "Basic {}",
        base64_encode(format!("{user}:{pass}").as_bytes())
    )
}

async fn send_http(
    addr: SocketAddr,
    method: &str,
    target: &str,
    headers: &[(&str, &str)],
    body: &[u8],
) -> (u16, String, Vec<u8>) {
    let mut stream = TcpStream::connect(addr).await.expect("connect server");
    let mut req = format!("{method} {target} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n");
    for (key, value) in headers {
        req.push_str(&format!("{key}: {value}\r\n"));
    }
    if !body.is_empty() || method == "POST" || method == "PUT" {
        req.push_str(&format!("Content-Length: {}\r\n", body.len()));
    }
    req.push_str("\r\n");
    stream.write_all(req.as_bytes()).await.expect("write head");
    if !body.is_empty() {
        stream.write_all(body).await.expect("write body");
    }
    stream.flush().await.expect("flush");

    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).await.expect("read response");
    let split = raw
        .windows(4)
        .position(|window| window == b"\r\n\r\n")
        .expect("http header separator");
    let head = String::from_utf8_lossy(&raw[..split]).into_owned();
    let status: u16 = head
        .lines()
        .next()
        .expect("status line")
        .split_whitespace()
        .nth(1)
        .expect("status code")
        .parse()
        .expect("numeric status");
    let body = raw[split + 4..].to_vec();
    (status, head, body)
}

fn header_value<'a>(head: &'a str, name: &str) -> Option<&'a str> {
    head.lines().skip(1).find_map(|line| {
        let (key, value) = line.split_once(':')?;
        key.trim().eq_ignore_ascii_case(name).then(|| value.trim())
    })
}

fn seed_user(store: &SecurityConfigStore, user: &str, password: &str, roles: &[&str]) {
    store
        .upsert_resource(
            "internalusers",
            user,
            json!({
                "password": password,
                "roles": roles,
                "backend_roles": roles,
            }),
            "system",
        )
        .expect("seed internal user");
}

#[tokio::test]
async fn enforced_security_requires_verified_basic_credentials_and_admin_rbac() {
    let engine = Arc::new(SingleNodeEngine::new().expect("engine"));
    let store = Arc::clone(engine.security_config_store());
    seed_user(&store, "admin", "admin-pass", &["admin"]);
    seed_user(&store, "alice", "alice-pass", &["read_user"]);

    let handshake = NodeHandshakeInfo::default();
    let handler = Arc::new(UnifiedHttpHandler::new(
        Arc::clone(&engine),
        handshake.clone(),
    ));
    let server = QuorixHttpServer::bind(
        HttpServerConfig::default()
            .with_bind_addr(SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0))
            .with_security_mode(HttpSecurityMode::Enforced),
        test_breakers(),
    )
    .await
    .expect("bind")
    .with_security_store(Arc::clone(&store))
    .with_observability_engine(Arc::clone(&engine))
    .with_bearer_token(
        "static-bearer-token",
        "token-admin",
        vec!["admin".to_owned()],
    )
    .with_api_key(
        "key-id",
        "key-secret",
        "key-admin",
        vec!["admin".to_owned()],
    );
    let addr = server.local_addr();
    let handle = server.start(handler);

    // Unauthenticated requests to every protected surface return 401 + Basic challenge.
    for (method, target) in [
        ("POST", "/_search"),
        ("GET", "/_plugins/_security/api/internalusers"),
        ("GET", "/_quorix/debug/pprof/heap"),
        ("POST", "/_plugins/_security/api/ssl/http/reloadcerts"),
    ] {
        let (status, head, body) = send_http(
            addr,
            method,
            target,
            &[],
            if method == "POST" { b"{}" } else { b"" },
        )
        .await;
        assert_eq!(
            status,
            401,
            "{method} {target}: {}",
            String::from_utf8_lossy(&body)
        );
        assert_eq!(
            header_value(&head, "www-authenticate"),
            Some(r#"Basic realm="Quorix""#)
        );
    }

    // Client-supplied identity header is never trusted.
    let (status, _, _) = send_http(
        addr,
        "POST",
        "/_search",
        &[
            ("Content-Type", "application/json"),
            ("x-quorix-principal", "admin"),
        ],
        br#"{"query":{"match_all":{}}}"#,
    )
    .await;
    assert_eq!(status, 401);

    // Wrong Basic password returns 401.
    let wrong = basic("admin", "not-the-password");
    let (status, _, _) = send_http(
        addr,
        "POST",
        "/_search",
        &[
            ("Authorization", &wrong),
            ("Content-Type", "application/json"),
        ],
        br#"{"query":{"match_all":{}}}"#,
    )
    .await;
    assert_eq!(status, 401);

    // Non-admin user is forbidden on admin endpoints.
    let alice = basic("alice", "alice-pass");
    let (status, _, _) = send_http(
        addr,
        "GET",
        "/_plugins/_security/api/internalusers",
        &[("Authorization", &alice)],
        b"",
    )
    .await;
    assert_eq!(status, 403);
    let (status, _, _) = send_http(
        addr,
        "POST",
        "/_plugins/_security/api/ssl/http/reloadcerts",
        &[("Authorization", &alice)],
        b"",
    )
    .await;
    assert_eq!(status, 403);

    // Valid admin Basic credentials succeed on admin endpoints and normal search/index paths.
    let admin = basic("admin", "admin-pass");
    let (status, _, _) = send_http(
        addr,
        "GET",
        "/_plugins/_security/api/internalusers",
        &[("Authorization", &admin)],
        b"",
    )
    .await;
    assert_eq!(status, 200);

    let (status, _, body) = send_http(
        addr,
        "PUT",
        "/secure-auth/_doc/1?refresh=true",
        &[
            ("Authorization", &admin),
            ("Content-Type", "application/json"),
        ],
        br#"{"title":"authenticated doc"}"#,
    )
    .await;
    assert!(
        status == 200 || status == 201,
        "index failed: {status} {}",
        String::from_utf8_lossy(&body)
    );

    let (status, _, body) = send_http(
        addr,
        "POST",
        "/secure-auth/_search",
        &[
            ("Authorization", &admin),
            ("Content-Type", "application/json"),
        ],
        br#"{"query":{"match_all":{}}}"#,
    )
    .await;
    assert_eq!(status, 200, "{}", String::from_utf8_lossy(&body));
    let parsed: Value = serde_json::from_slice(&body).expect("search json");
    assert_eq!(parsed["hits"]["total"]["value"], 1);

    // Even with a forged principal header, the verified principal is used.
    let (status, _, body) = send_http(
        addr,
        "GET",
        "/_plugins/_security/whoami",
        &[("Authorization", &alice), ("x-quorix-principal", "admin")],
        b"",
    )
    .await;
    assert_eq!(status, 200, "{}", String::from_utf8_lossy(&body));
    let parsed: Value = serde_json::from_slice(&body).expect("whoami json");
    assert_eq!(parsed["user_name"], "alice");

    // Static bearer token and API key credentials authenticate successfully.
    let (status, _, _) = send_http(
        addr,
        "GET",
        "/_plugins/_security/whoami",
        &[("Authorization", "Bearer static-bearer-token")],
        b"",
    )
    .await;
    assert_eq!(status, 200);
    let api_key_header = format!("ApiKey {}", base64_encode(b"key-id:key-secret"));
    let (status, _, _) = send_http(
        addr,
        "GET",
        "/_plugins/_security/whoami",
        &[("Authorization", &api_key_header)],
        b"",
    )
    .await;
    assert_eq!(status, 200);

    let (status, _, _) = send_http(
        addr,
        "GET",
        "/_plugins/_security/whoami",
        &[("Authorization", "Bearer bogus-token")],
        b"",
    )
    .await;
    assert_eq!(status, 401);

    handle.shutdown_and_wait().await.expect("shutdown");
}
