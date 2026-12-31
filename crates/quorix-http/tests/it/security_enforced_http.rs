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
    seed_user(&store, "admin", "admin-pass", &["all_access"]);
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
    .expect("bind breakers")
    .with_bearer_token(
        "static-bearer-token",
        "token-admin",
        vec!["all_access".to_owned()],
    )
    .with_api_key(
        "key-id",
        "key-secret",
        "key-admin",
        vec!["all_access".to_owned()],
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

/// Server with enforced security that sends requests as one of its users.
struct SecuredServer {
    addr: SocketAddr,
    handle: quorix_http::ServerHandle,
    store: Arc<SecurityConfigStore>,
}

impl SecuredServer {
    async fn start() -> Self {
        let engine = SingleNodeEngine::new().expect("engine");
        let store = Arc::clone(engine.security_config_store());
        seed_user(&store, "admin", "admin-pass", &["all_access"]);
        let handler = Arc::new(UnifiedHttpHandler::new(
            Arc::clone(&engine),
            NodeHandshakeInfo::default(),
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
        .with_observability_engine(engine)
        .expect("bind breakers");
        let addr = server.local_addr();
        Self {
            addr,
            handle: server.start(handler),
            store,
        }
    }

    /// Creates `user` (password `<user>-pass`) with a role of the same name.
    fn add_user(&self, user: &str, role: Value) {
        self.store
            .upsert_resource("roles", user, role, "system")
            .expect("seed role");
        seed_user(&self.store, user, &format!("{user}-pass"), &[user]);
    }

    async fn call(&self, user: &str, method: &str, target: &str, body: &str) -> (u16, Value) {
        let auth = basic(user, &format!("{user}-pass"));
        let headers = [
            ("Authorization", auth.as_str()),
            ("Content-Type", "application/json"),
        ];
        let (status, _, body) =
            send_http(self.addr, method, target, &headers, body.as_bytes()).await;
        (status, serde_json::from_slice(&body).unwrap_or(Value::Null))
    }

    async fn admin(&self, method: &str, target: &str, body: &str) {
        let (status, answer) = self.call("admin", method, target, body).await;
        assert!(status < 300, "{method} {target}: {status} {answer}");
    }

    /// Two indices with documents of two departments.
    async fn seed_documents(&self) {
        for index in ["staff", "other"] {
            self.admin(
                "PUT",
                &format!("/{index}"),
                r#"{"mappings":{"properties":{"name":{"type":"keyword"},"dept":{"type":"keyword"},
                    "salary":{"type":"long"},"mail":{"type":"keyword"}}}}"#,
            )
            .await;
            for (id, name, dept, salary) in [(1, "ada", "eng", 10), (2, "bob", "ops", 20)] {
                self.admin(
                    "PUT",
                    &format!("/{index}/_doc/{id}?refresh=true"),
                    &json!({"name": name, "dept": dept, "salary": salary,
                            "mail": format!("{name}@example.org")})
                    .to_string(),
                )
                .await;
            }
        }
    }

    async fn stop(self) {
        self.handle.shutdown_and_wait().await.expect("shutdown");
    }
}

fn reader_of(index: &str) -> Value {
    json!({
        "cluster_permissions": ["cluster_composite_ops"],
        "index_permissions": [{
            "index_patterns": [index],
            "allowed_actions": ["read"],
        }],
    })
}

#[tokio::test]
async fn a_resize_names_only_aliases_the_user_may_use() {
    let server = SecuredServer::start().await;
    server
        .admin(
            "PUT",
            "/mine",
            r#"{"settings":{"index.blocks.write":true}}"#,
        )
        .await;
    let actions = |allowed: &[&str]| {
        json!({"cluster_permissions": ["cluster_composite_ops"],
            "index_permissions": [{"index_patterns": ["mine*"], "allowed_actions": allowed}]})
    };
    server.add_user(
        "maker",
        actions(&["indices:admin/create", "indices:admin/resize"]),
    );
    server.add_user("owner", actions(&["indices_all"]));

    let clone = |user: &'static str, target: &'static str, alias: &'static str| {
        let body = format!(r#"{{"aliases":{{"{alias}":{{}}}}}}"#);
        let server = &server;
        async move {
            let path = format!("/mine/_clone/{target}");
            server.call(user, "PUT", &path, &body).await
        }
    };
    // Without the right to manage aliases, and under a name that no role of the user covers.
    for (user, target, alias) in [("maker", "mine_1", "mine_a"), ("owner", "mine_2", "others")] {
        let (status, answer) = clone(user, target, alias).await;
        assert_eq!(status, 403, "{user} {alias}: {answer}");
        let (status, _) = server.call("admin", "GET", &format!("/{target}"), "").await;
        assert_eq!(status, 404, "{target}");
    }
    let (status, answer) = clone("owner", "mine_3", "mine_b").await;
    assert_eq!(status, 200, "{answer}");

    server.stop().await;
}

#[tokio::test]
async fn roles_limit_which_indices_a_user_reads_and_writes() {
    let server = SecuredServer::start().await;
    server.seed_documents().await;
    server.add_user("reader", reader_of("staff"));
    server.add_user("nobody", json!({"cluster_permissions": []}));

    // Reading works on the index of the role only.
    let (status, answer) = server.call("reader", "GET", "/staff/_doc/1", "").await;
    assert_eq!(status, 200, "{answer}");
    let (status, answer) = server.call("reader", "POST", "/staff/_search", "{}").await;
    assert_eq!(status, 200, "{answer}");
    assert_eq!(answer["hits"]["total"]["value"], 2);
    for (method, target) in [
        ("GET", "/other/_doc/1"),
        ("GET", "/other/_source/1"),
        ("POST", "/other/_search"),
        ("POST", "/staff,other/_search"),
        ("POST", "/_search"),
        ("POST", "/*/_count"),
        ("GET", "/other/_mapping"),
        ("GET", "/other"),
        ("GET", "/_cat/indices"),
        ("GET", "/_cluster/settings"),
        ("GET", "/_plugins/_security/api/roles"),
    ] {
        let (status, answer) = server.call("reader", method, target, "").await;
        assert_eq!(status, 403, "{method} {target}: {answer}");
        assert_eq!(answer["error"]["type"], "security_exception", "{target}");
    }

    // Nothing is written or removed without a permission.
    for (method, target, body) in [
        ("PUT", "/staff/_doc/9", r#"{"name":"eve"}"#),
        ("POST", "/staff/_update/1", r#"{"doc":{"name":"eve"}}"#),
        ("DELETE", "/staff/_doc/1", ""),
        ("DELETE", "/staff", ""),
        ("PUT", "/fresh", "{}"),
        (
            "PUT",
            "/staff/_mapping",
            r#"{"properties":{"x":{"type":"long"}}}"#,
        ),
        (
            "PUT",
            "/staff/_settings",
            r#"{"index":{"blocks.write":true}}"#,
        ),
        (
            "POST",
            "/staff/_delete_by_query",
            r#"{"query":{"match_all":{}}}"#,
        ),
        (
            "POST",
            "/_reindex",
            r#"{"source":{"index":"other"},"dest":{"index":"copy"}}"#,
        ),
        (
            "POST",
            "/_aliases",
            r#"{"actions":[{"add":{"index":"other","alias":"staff"}}]}"#,
        ),
    ] {
        let (status, answer) = server.call("reader", method, target, body).await;
        assert_eq!(status, 403, "{method} {target}: {answer}");
    }
    let (status, _) = server.call("nobody", "GET", "/staff/_doc/1", "").await;
    assert_eq!(status, 403);
    let (_, answer) = server.call("admin", "GET", "/staff/_count", "").await;
    assert_eq!(answer["count"], 2);

    server.stop().await;
}

#[tokio::test]
async fn bulk_mget_and_msearch_check_every_item() {
    let server = SecuredServer::start().await;
    server.seed_documents().await;
    server.add_user(
        "writer",
        json!({
            "cluster_permissions": ["cluster_composite_ops"],
            "index_permissions": [{
                "index_patterns": ["staff"],
                "allowed_actions": ["crud"],
            }],
        }),
    );

    let bulk = concat!(
        "{\"index\":{\"_index\":\"staff\",\"_id\":\"3\"}}\n{\"name\":\"cyd\"}\n",
        "{\"index\":{\"_index\":\"other\",\"_id\":\"3\"}}\n{\"name\":\"cyd\"}\n",
        "{\"delete\":{\"_index\":\"other\",\"_id\":\"1\"}}\n",
        "{\"index\":{\"_index\":\"fresh\",\"_id\":\"1\"}}\n{\"name\":\"cyd\"}\n",
    );
    let (status, answer) = server
        .call("writer", "POST", "/_bulk?refresh=true", bulk)
        .await;
    assert_eq!(status, 200, "{answer}");
    assert_eq!(answer["errors"], true);
    assert_eq!(answer["items"][0]["index"]["status"], 201, "{answer}");
    for (item, action) in [(1, "index"), (2, "delete"), (3, "index")] {
        let item = &answer["items"][item][action];
        assert_eq!(item["status"], 403, "{answer}");
        assert_eq!(item["error"]["type"], "security_exception");
    }
    let (_, answer) = server.call("admin", "GET", "/other/_count", "").await;
    assert_eq!(answer["count"], 2);
    let (status, _) = server.call("admin", "GET", "/fresh/_count", "").await;
    assert_eq!(status, 404);

    let mget = r#"{"docs":[{"_index":"staff","_id":"1"},{"_index":"other","_id":"1"}]}"#;
    let (status, answer) = server.call("writer", "POST", "/_mget", mget).await;
    assert_eq!(status, 200, "{answer}");
    assert_eq!(answer["docs"][0]["found"], true);
    assert_eq!(answer["docs"][1]["error"]["type"], "security_exception");
    assert!(answer["docs"][1].get("_source").is_none());

    let msearch = "{\"index\":\"staff\"}\n{}\n{\"index\":\"other\"}\n{}\n";
    let (status, answer) = server.call("writer", "POST", "/_msearch", msearch).await;
    assert_eq!(status, 200, "{answer}");
    assert_eq!(answer["responses"][0]["hits"]["total"]["value"], 3);
    assert_eq!(
        answer["responses"][1]["error"]["type"],
        "security_exception"
    );

    server.stop().await;
}

#[tokio::test]
async fn document_field_and_masking_rules_apply_to_every_read() {
    let server = SecuredServer::start().await;
    server.seed_documents().await;
    server.add_user(
        "limited",
        json!({
            "cluster_permissions": ["cluster_composite_ops"],
            "index_permissions": [
                {
                    "index_patterns": ["staff"],
                    "dls": r#"{"term":{"dept":"eng"}}"#,
                    "fls": ["~salary"],
                    "masked_fields": ["mail"],
                    "allowed_actions": ["crud"],
                },
                {"index_patterns": ["other"], "allowed_actions": ["read"]},
            ],
        }),
    );
    let user = "limited";

    // Documents that the rule hides are not found, visible ones lack the hidden fields.
    let (status, answer) = server.call(user, "GET", "/staff/_doc/2", "").await;
    assert_eq!(status, 404, "{answer}");
    let (status, answer) = server.call(user, "GET", "/staff/_doc/1", "").await;
    assert_eq!(status, 200, "{answer}");
    assert_eq!(answer["_source"]["name"], "ada");
    assert!(answer["_source"].get("salary").is_none(), "{answer}");
    assert_ne!(answer["_source"]["mail"], "ada@example.org");

    // Each index of a search follows its own rules.
    let search = r#"{
        "sort": ["_index", "name"],
        "aggs": {
            "names": {"terms": {"field": "name"}},
            "mails": {"terms": {"field": "mail"}},
            "salary": {"sum": {"field": "salary"}}
        }
    }"#;
    let (status, answer) = server
        .call(user, "POST", "/staff,other/_search", search)
        .await;
    assert_eq!(status, 200, "{answer}");
    assert_eq!(answer["hits"]["total"]["value"], 3, "{answer}");
    let hits = answer["hits"]["hits"].as_array().expect("hits");
    for hit in hits {
        let limited = hit["_index"] == "staff";
        assert_eq!(hit["_source"].get("salary").is_none(), limited, "{hit}");
        assert_eq!(
            hit["_source"]["mail"].as_str().expect("mail").contains('@'),
            !limited,
            "{hit}"
        );
    }
    assert_eq!(answer["aggregations"]["salary"]["value"], 30.0, "{answer}");
    let (_, answer) = server.call(user, "POST", "/staff/_search", search).await;
    assert_eq!(answer["hits"]["total"]["value"], 1, "{answer}");
    assert_eq!(answer["aggregations"]["salary"]["value"], 0.0, "{answer}");
    assert!(
        !answer["aggregations"].to_string().contains("example.org"),
        "{answer}"
    );
    assert!(!answer["aggregations"].to_string().contains("bob"));

    // A query on a hidden field finds nothing, a count sees only visible documents.
    let hidden = r#"{"query":{"range":{"salary":{"gte":1}}}}"#;
    let (_, answer) = server.call(user, "POST", "/staff/_count", hidden).await;
    assert_eq!(answer["count"], 0, "{answer}");
    let (_, answer) = server.call(user, "GET", "/staff/_count", "").await;
    assert_eq!(answer["count"], 1, "{answer}");

    let (_, answer) = server
        .call(user, "GET", "/_cat/count/staff?format=json", "")
        .await;
    assert_eq!(answer[0]["count"], "1", "{answer}");

    // Neither the real value of a masked field nor its order can be found with queries.
    for query in [
        r#"{"query":{"term":{"mail":"ada@example.org"}}}"#,
        r#"{"query":{"prefix":{"mail":"ada"}}}"#,
        r#"{"query":{"wildcard":{"mail":"*@example.org"}}}"#,
        r#"{"query":{"range":{"mail":{"gte":"a"}}}}"#,
    ] {
        let (status, answer) = server.call(user, "POST", "/staff/_count", query).await;
        assert_eq!(status, 200, "{answer}");
        assert_eq!(answer["count"], 0, "{query}: {answer}");
    }

    // The next pages of a scroll follow the rules as well.
    let (status, answer) = server
        .call(user, "POST", "/staff/_search?scroll=12h", r#"{"size":1}"#)
        .await;
    assert_eq!(status, 200, "{answer}");
    assert_eq!(answer["hits"]["total"]["value"], 1);
    let next = json!({"scroll": "12h", "scroll_id": answer["_scroll_id"]}).to_string();
    let (status, answer) = server.call(user, "POST", "/_search/scroll", &next).await;
    assert_eq!(status, 200, "{answer}");
    assert_eq!(answer["hits"]["hits"], json!([]), "{answer}");

    // Copies hold no more than the user sees.
    server.add_user(
        "copier",
        json!({
            "cluster_permissions": ["*"],
            "index_permissions": [
                {
                    "index_patterns": ["staff"],
                    "dls": r#"{"term":{"dept":"eng"}}"#,
                    "allowed_actions": ["read"],
                },
                {"index_patterns": ["copy"], "allowed_actions": ["*"]},
            ],
        }),
    );
    let (status, answer) = server
        .call(
            "copier",
            "POST",
            "/_reindex?refresh=true",
            r#"{"source":{"index":"staff"},"dest":{"index":"copy"}}"#,
        )
        .await;
    assert_eq!(status, 200, "{answer}");
    let (_, answer) = server.call("admin", "GET", "/copy/_count", "").await;
    assert_eq!(answer["count"], 1, "{answer}");

    // Hidden fields do not show up in the mapping; an update would lose them.
    let (_, answer) = server
        .call(user, "GET", "/staff/_field_caps?fields=*", "")
        .await;
    assert!(answer["fields"].get("salary").is_none(), "{answer}");
    let (status, answer) = server
        .call(
            user,
            "POST",
            "/staff/_update/1",
            r#"{"doc":{"name":"eve"}}"#,
        )
        .await;
    assert_eq!(status, 403, "{answer}");

    server.stop().await;
}

/// Term vectors and suggesters count only the words that the user may see.
#[tokio::test]
async fn term_vectors_and_suggesters_follow_the_rules_of_a_user() {
    let server = SecuredServer::start().await;
    server.seed_documents().await;
    server
        .admin(
            "PUT",
            "/notes",
            r#"{"mappings":{"properties":{
                "text":{"type":"text"},"dept":{"type":"keyword"},"mail":{"type":"keyword"},
                "secret":{"type":"text","copy_to":"all","fields":{"raw":{"type":"keyword"}}},
                "all":{"type":"text","store":true}}}}"#,
        )
        .await;
    for (id, text, dept) in [(1, "open word", "eng"), (2, "open hidden word", "ops")] {
        let body = json!({"text": text, "dept": dept, "secret": "classified",
                          "mail": "ada@example.org"});
        server
            .admin(
                "PUT",
                &format!("/notes/_doc/{id}?refresh=true"),
                &body.to_string(),
            )
            .await;
    }
    server.add_user(
        "limited",
        json!({
            "cluster_permissions": ["cluster_composite_ops"],
            "index_permissions": [{
                "index_patterns": ["notes"],
                "dls": r#"{"term":{"dept":"eng"}}"#,
                "fls": ["~secret"],
                "masked_fields": ["mail"],
                "allowed_actions": ["read"],
            }],
        }),
    );
    let user = "limited";
    let all = r#"{"fields":["*"],"term_statistics":true}"#;

    let (status, answer) = server
        .call(user, "POST", "/notes/_termvectors/2", all)
        .await;
    assert_eq!(status, 200, "{answer}");
    assert_eq!(answer["found"], false, "{answer}");

    let (status, answer) = server
        .call(user, "POST", "/notes/_termvectors/1", all)
        .await;
    assert_eq!(status, 200, "{answer}");
    let text = answer.to_string();
    assert!(!text.contains("classified"), "{answer}");
    assert!(!text.contains("example.org"), "{answer}");
    let field = &answer["term_vectors"]["text"];
    assert_eq!(field["terms"]["open"]["doc_freq"], 1, "{answer}");
    assert_eq!(
        field["field_statistics"],
        json!({"sum_doc_freq": 2, "doc_count": 1, "sum_ttf": 2})
    );

    // A document of the request cannot ask how often a word is used in hidden documents or fields.
    let probe = r#"{"doc":{"text":"hidden","secret":"classified"},"fields":["*"],
                    "term_statistics":true}"#;
    let (status, answer) = server
        .call(user, "POST", "/notes/_termvectors", probe)
        .await;
    assert_eq!(status, 200, "{answer}");
    assert_eq!(
        answer["term_vectors"]["text"]["terms"]["hidden"]["doc_freq"], 0,
        "{answer}"
    );
    assert!(!answer.to_string().contains("classified"), "{answer}");

    // Masked text fields must not have their mask placeholder copied into `copy_to` statistics.
    server.add_user(
        "masked_tv",
        json!({
            "cluster_permissions": ["cluster_composite_ops"],
            "index_permissions": [{
                "index_patterns": ["notes"],
                "masked_fields": ["secret::redact"],
                "allowed_actions": ["read"],
            }],
        }),
    );
    let (status, answer) = server
        .call(
            "masked_tv",
            "POST",
            "/notes/_termvectors/1",
            r#"{"fields":["all"],"term_statistics":true,"field_statistics":true}"#,
        )
        .await;
    assert_eq!(status, 200, "{answer}");
    let all_terms = &answer["term_vectors"]["all"]["terms"];
    assert!(
        all_terms.get("redacted").is_none(),
        "mask placeholder shows up in copy_to term_vectors statistics: {answer}"
    );
    assert!(!answer.to_string().contains("classified"), "{answer}");

    // The index of the body needs the same right as the one of the address.
    let (status, answer) = server
        .call(
            user,
            "POST",
            "/notes/_termvectors/1",
            r#"{"_index":"staff","fields":["name"]}"#,
        )
        .await;
    assert_eq!(status, 403, "{answer}");
    let (_, answer) = server
        .call(
            user,
            "POST",
            "/notes/_mtermvectors",
            r#"{"docs":[{"_index":"staff","_id":"1","fields":["name"]}]}"#,
        )
        .await;
    assert!(!answer.to_string().contains("ada"), "{answer}");

    // The suggesters answer as if the hidden documents were not there, scores included.
    let mapping =
        r#"{"mappings":{"properties":{"text":{"type":"text"},"dept":{"type":"keyword"}}}}"#;
    let seen = ["open word order", "open window", "word order"];
    let hidden = [
        "open open open words",
        "opal wordy border border",
        "opan word",
    ];
    for index in ["mixed", "visible"] {
        server.admin("PUT", &format!("/{index}"), mapping).await;
        for (id, text) in seen.iter().chain(&hidden).enumerate() {
            let dept = if id < seen.len() { "eng" } else { "ops" };
            if index == "visible" && dept == "ops" {
                continue;
            }
            let body = json!({"text": text, "dept": dept}).to_string();
            server
                .admin("PUT", &format!("/{index}/_doc/{id}"), &body)
                .await;
        }
        server
            .admin("POST", &format!("/{index}/_refresh"), "")
            .await;
    }
    server.add_user(
        "partial",
        json!({
            "index_permissions": [{
                "index_patterns": ["mixed"],
                "dls": r#"{"term":{"dept":"eng"}}"#,
                "allowed_actions": ["read"],
            }],
        }),
    );
    for smoothing in [
        r#"{"stupid_backoff":{}}"#,
        r#"{"laplace":{}}"#,
        r#"{"linear":{"trigram_lambda":0.4,"bigram_lambda":0.3,"unigram_lambda":0.3}}"#,
    ] {
        let ask = format!(
            r#"{{"size":0,"suggest":{{"text":"opan wird ordar",
                "p":{{"phrase":{{"field":"text","confidence":0,"max_errors":3,"size":10,
                    "smoothing":{smoothing},"direct_generator":[
                        {{"field":"text","suggest_mode":"always","min_word_length":1}}]}}}},
                "t":{{"term":{{"field":"text","suggest_mode":"always"}}}}}}}}"#
        );
        let (status, limited) = server.call("partial", "POST", "/mixed/_search", &ask).await;
        assert_eq!(status, 200, "{limited}");
        let (_, expected) = server.call("admin", "POST", "/visible/_search", &ask).await;
        assert_ne!(expected["suggest"]["p"][0]["options"], json!([]));
        assert_eq!(limited["suggest"], expected["suggest"], "{smoothing}");
        let (_, everything) = server.call("admin", "POST", "/mixed/_search", &ask).await;
        assert_ne!(everything["suggest"], expected["suggest"], "{smoothing}");
    }

    server.stop().await;
}

#[tokio::test]
async fn forbidden_indices_can_be_skipped() {
    let server = SecuredServer::start().await;
    server.seed_documents().await;
    server.add_user("reader", reader_of("staff"));
    let (status, _) = server.call("reader", "POST", "/_search", "{}").await;
    assert_eq!(status, 403);

    server
        .store
        .upsert_resource(
            "securityconfig",
            "config",
            json!({"dynamic": {"do_not_fail_on_forbidden": true}}),
            "system",
        )
        .expect("security config");
    let (status, answer) = server.call("reader", "POST", "/_search", "{}").await;
    assert_eq!(status, 200, "{answer}");
    assert_eq!(answer["hits"]["total"]["value"], 2, "{answer}");
    let (status, _) = server.call("reader", "POST", "/other/_search", "{}").await;
    assert_eq!(status, 403);

    // Lists of all indices hold the permitted ones.
    let mut role = reader_of("staff");
    role["index_permissions"][0]["allowed_actions"] = json!(["read", "indices_monitor"]);
    server.add_user("lister", role);
    let (status, answer) = server.call("lister", "GET", "/_settings", "").await;
    assert_eq!(status, 200, "{answer}");
    assert!(answer.get("staff").is_some(), "{answer}");
    assert!(answer.get("other").is_none(), "{answer}");

    server.stop().await;
}

#[tokio::test]
async fn names_in_the_path_that_are_no_indices_do_not_replace_the_check() {
    let server = SecuredServer::start().await;
    server.seed_documents().await;
    server.add_user(
        "owner",
        json!({
            "cluster_permissions": ["cluster_monitor"],
            "index_permissions": [{"index_patterns": ["mine*"], "allowed_actions": ["*"]}],
        }),
    );
    let user = "owner";
    let (status, answer) = server.call(user, "PUT", "/mine", "{}").await;
    assert_eq!(status, 200, "{answer}");

    // An alias cannot open indices of others.
    for (target, body, expected) in [
        ("/_alias/mine-a", "", 400),
        ("/_alias/mine-a", r#"{"index":"staff"}"#, 403),
        ("/mine/_alias/mine-a", r#"{"index":"staff"}"#, 403),
        ("/staff/_alias/mine-a", "", 403),
        ("/mine/_alias/staff-a", "", 403),
        ("/_alias/mine-a", r#"{"index":"mine"}"#, 200),
    ] {
        let (status, answer) = server.call(user, "PUT", target, body).await;
        assert_eq!(status, expected, "{target} {body}: {answer}");
    }
    let (_, answer) = server.call("admin", "GET", "/_alias/mine-a", "").await;
    assert_eq!(
        answer
            .as_object()
            .expect("indices")
            .keys()
            .collect::<Vec<_>>(),
        ["mine"]
    );

    // The name of a setting is not an index.
    for target in ["/_settings/index.*", "/staff/_settings/index.*"] {
        let (status, answer) = server.call(user, "GET", target, "").await;
        assert_eq!(status, 403, "{target}: {answer}");
    }
    let (status, answer) = server
        .call(user, "GET", "/mine/_settings/index.*", "")
        .await;
    assert_eq!(status, 200, "{answer}");

    // The cluster state names all indices, but shows only the fields of readable ones.
    let (status, answer) = server
        .call(user, "GET", "/_cluster/state/metadata", "")
        .await;
    assert_eq!(status, 200, "{answer}");
    assert!(!answer.to_string().contains("salary"), "{answer}");
    let (status, answer) = server
        .call(user, "GET", "/_plugins/_security/api/ssl/certs", "")
        .await;
    assert_eq!(status, 403, "{answer}");

    server.stop().await;
}

#[tokio::test]
async fn sql_cursor_is_bound_to_its_owner() {
    let engine = Arc::new(SingleNodeEngine::new().expect("engine"));
    let store = Arc::clone(engine.security_config_store());
    seed_user(&store, "alice", "alice-pass", &["all_access"]);
    seed_user(&store, "bob", "bob-pass", &["all_access"]);
    engine
        .create_index("rows", br#"{"settings":{"number_of_replicas":0}}"#)
        .expect("create");
    for id in ["1", "2", "3"] {
        engine
            .index_doc_canonical_by_name(
                "rows",
                Some(id),
                format!(r#"{{"n":{id}}}"#).as_bytes(),
                &quorix_http::WriteOptions {
                    refresh: quorix_http::RefreshPolicy::Immediate,
                    ..quorix_http::WriteOptions::default()
                },
            )
            .expect("index");
    }

    let handler = Arc::new(UnifiedHttpHandler::new(
        Arc::clone(&engine),
        NodeHandshakeInfo::default(),
    ));
    let server = QuorixHttpServer::bind(
        HttpServerConfig::default()
            .with_bind_addr(SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0))
            .with_security_mode(HttpSecurityMode::Enforced),
        test_breakers(),
    )
    .await
    .expect("bind")
    .with_security_store(store);
    let addr = server.local_addr();
    let handle = server.start(handler);
    let alice = basic("alice", "alice-pass");
    let bob = basic("bob", "bob-pass");
    let ct = ("Content-Type", "application/json");

    let (status, _, bytes) = send_http(
        addr,
        "POST",
        "/_plugins/_sql",
        &[("Authorization", &alice), ct],
        br#"{"query":"SELECT n FROM rows ORDER BY n","fetch_size":1}"#,
    )
    .await;
    assert_eq!(status, 200, "{}", String::from_utf8_lossy(&bytes));
    let first: Value = serde_json::from_slice(&bytes).expect("json");
    let cursor = first["cursor"].as_str().expect("cursor").to_owned();
    assert!(cursor.starts_with("n:quorix-cursor-"));
    assert_eq!(cursor.len(), "n:quorix-cursor-".len() + 32);

    // Bob receives the same answer as for an unknown cursor, without advancing or closing it.
    let fetch_body = json!({ "cursor": cursor }).to_string();
    let (bob_status, _, bob_bytes) = send_http(
        addr,
        "POST",
        "/_plugins/_sql",
        &[("Authorization", &bob), ct],
        fetch_body.as_bytes(),
    )
    .await;
    let (miss_status, _, miss_bytes) = send_http(
        addr,
        "POST",
        "/_plugins/_sql",
        &[("Authorization", &bob), ct],
        br#"{"cursor":"n:quorix-cursor-00000000000000000000000000000000"}"#,
    )
    .await;
    assert_eq!(bob_status, miss_status);
    assert_eq!(bob_status, 400);
    let bob_json: Value = serde_json::from_slice(&bob_bytes).expect("bob json");
    let miss_json: Value = serde_json::from_slice(&miss_bytes).expect("miss json");
    assert_eq!(bob_json["error"]["type"], miss_json["error"]["type"]);
    assert!(
        bob_json["error"]["reason"]
            .as_str()
            .unwrap_or_default()
            .contains("not found or already closed")
    );

    let (bob_close_status, _, bob_close_bytes) = send_http(
        addr,
        "POST",
        "/_plugins/_sql/close",
        &[("Authorization", &bob), ct],
        fetch_body.as_bytes(),
    )
    .await;
    assert_eq!(bob_close_status, 200);
    assert_eq!(
        serde_json::from_slice::<Value>(&bob_close_bytes).expect("close json")["succeeded"],
        false
    );

    // Alice still reads page 2 and can close her cursor.
    let (alice_status, _, alice_bytes) = send_http(
        addr,
        "POST",
        "/_plugins/_sql",
        &[("Authorization", &alice), ct],
        fetch_body.as_bytes(),
    )
    .await;
    assert_eq!(
        alice_status,
        200,
        "{}",
        String::from_utf8_lossy(&alice_bytes)
    );
    let page2: Value = serde_json::from_slice(&alice_bytes).expect("page2");
    assert_eq!(page2["datarows"], json!([[2]]));
    let (close_status, _, close_bytes) = send_http(
        addr,
        "POST",
        "/_plugins/_sql/close",
        &[("Authorization", &alice), ct],
        fetch_body.as_bytes(),
    )
    .await;
    assert_eq!(close_status, 200);
    assert_eq!(
        serde_json::from_slice::<Value>(&close_bytes).expect("close json")["succeeded"],
        true
    );

    handle.shutdown_and_wait().await.expect("shutdown");
}
