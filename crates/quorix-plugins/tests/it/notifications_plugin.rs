//! Integration tests: Notifications channels (Webhook, Slack, Teams, Chime, Email,
//! SNS with SigV4), envelope-encrypted secret redaction, SSRF protection, bounded retry & DLQ,
//! and all 10 OpenSearch 3.10.1 REST operations.

#![cfg(feature = "plugin-alerting")]
#![deny(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::future::Future;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll, Waker};
use std::thread;
use std::time::Duration;

use quorix_common::{Principal, QuorixError, SecurityContext, SystemClock, Tenant};
use quorix_ml::{AeadAlgorithm, MockKmsProvider};
use quorix_plugins::{
    DeliveryOutcome, DispatcherConfig, IDEMPOTENCY_HEADER, NOTIFICATIONS_API_OPERATIONS,
    NotificationConfigStore, NotificationDispatcher, NotificationMessage,
    NotificationsPluginRouter, NotificationsSsrfPolicy, PluginRegistry, PluginRequest,
    PluginResponse, REDACTED_VALUE,
};

fn block_on<F: Future>(future: F) -> F::Output {
    let waker = Waker::noop();
    let mut cx = Context::from_waker(waker);
    let mut fut = std::pin::pin!(future);
    loop {
        match fut.as_mut().poll(&mut cx) {
            Poll::Ready(val) => return val,
            Poll::Pending => thread::yield_now(),
        }
    }
}

fn dispatch(
    registry: &PluginRegistry,
    method: &str,
    path: &str,
    body: &str,
    query: &[(&str, &str)],
    sec: &SecurityContext,
) -> PluginResponse {
    let mut req = PluginRequest {
        method: method.to_owned(),
        path: path.to_owned(),
        body: body.as_bytes().to_vec(),
        ..PluginRequest::default()
    };
    for (k, v) in query {
        req.query.insert((*k).to_owned(), (*v).to_owned());
    }
    block_on(async {
        registry
            .dispatch(req, sec)
            .await
            .unwrap_or_else(|| panic!("no route matched {method} {path}"))
            .expect("plugin handler returned Err")
    })
}

fn admin_sec() -> SecurityContext {
    SecurityContext::new(
        Principal::new("admin-user").with_roles(vec![
            "notifications_admin".to_owned(),
            "all_access".to_owned(),
        ]),
        Tenant::Global,
        1,
    )
}

fn reader_sec() -> SecurityContext {
    SecurityContext::new(
        Principal::new("reader-user").with_roles(vec!["notifications_read".to_owned()]),
        Tenant::Global,
        1,
    )
}

fn unauthorized_sec() -> SecurityContext {
    SecurityContext::new(
        Principal::new("nobody").with_roles(vec!["guest".to_owned()]),
        Tenant::Global,
        1,
    )
}

fn body_str(resp: &PluginResponse) -> String {
    String::from_utf8(resp.body.clone()).expect("UTF-8 response")
}

#[derive(Debug, Clone)]
struct CapturedHttpRequest {
    method: String,
    path: String,
    headers: BTreeMap<String, String>,
    body: String,
}

fn spawn_mock_http_server<F>(
    max_requests: usize,
    responder: F,
) -> (String, Arc<Mutex<Vec<CapturedHttpRequest>>>)
where
    F: Fn(usize, &CapturedHttpRequest) -> (u16, String) + Send + 'static,
{
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock HTTP");
    let addr = listener.local_addr().expect("local addr");
    let captured = Arc::new(Mutex::new(Vec::new()));
    let cap_clone = Arc::clone(&captured);

    thread::spawn(move || {
        for idx in 0..max_requests {
            let Ok((mut stream, _)) = listener.accept() else {
                break;
            };
            let _ = stream.set_read_timeout(Some(Duration::from_secs(86_400)));
            let mut reader = BufReader::new(stream.try_clone().expect("clone stream"));

            let mut request_line = String::new();
            if reader.read_line(&mut request_line).unwrap_or(0) == 0 {
                continue;
            }
            let mut parts = request_line.split_whitespace();
            let method = parts.next().unwrap_or_default().to_owned();
            let path = parts.next().unwrap_or_default().to_owned();

            let mut headers = BTreeMap::new();
            let mut content_length = 0usize;
            loop {
                let mut line = String::new();
                if reader.read_line(&mut line).unwrap_or(0) == 0 {
                    break;
                }
                let trimmed = line.trim_end_matches(['\r', '\n']);
                if trimmed.is_empty() {
                    break;
                }
                if let Some((k, v)) = trimmed.split_once(':') {
                    let key = k.trim().to_ascii_lowercase();
                    let val = v.trim().to_owned();
                    if key == "content-length" {
                        content_length = val.parse().unwrap_or(0);
                    }
                    headers.insert(key, val);
                }
            }

            let mut body_bytes = vec![0u8; content_length];
            if content_length > 0 {
                let _ = reader.read_exact(&mut body_bytes);
            }
            let req = CapturedHttpRequest {
                method,
                path,
                headers,
                body: String::from_utf8_lossy(&body_bytes).into_owned(),
            };
            let (status, resp_body) = responder(idx, &req);
            cap_clone.lock().expect("lock").push(req);

            let reason = match status {
                200 => "OK",
                500 => "Internal Server Error",
                503 => "Service Unavailable",
                _ => "Status",
            };
            let response = format!(
                "HTTP/1.1 {status} {reason}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp_body}",
                resp_body.len()
            );
            let _ = stream.write_all(response.as_bytes());
            let _ = stream.flush();
        }
    });

    (format!("http://127.0.0.1:{}", addr.port()), captured)
}

fn spawn_mock_smtp_server() -> (u16, Arc<Mutex<Vec<String>>>) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock SMTP");
    let port = listener.local_addr().expect("local addr").port();
    let transcript = Arc::new(Mutex::new(Vec::new()));
    let tr_clone = Arc::clone(&transcript);

    thread::spawn(move || {
        let Ok((stream, _)) = listener.accept() else {
            return;
        };
        let _ = stream.set_read_timeout(Some(Duration::from_secs(86_400)));
        let mut writer = stream.try_clone().expect("clone");
        let mut reader = BufReader::new(stream);
        let _ = writer.write_all(b"220 mock.quorix.local ESMTP\r\n");
        let _ = writer.flush();

        let mut in_data = false;
        loop {
            let mut line = String::new();
            if reader.read_line(&mut line).unwrap_or(0) == 0 {
                break;
            }
            let trimmed = line.trim_end_matches(['\r', '\n']);
            tr_clone.lock().expect("lock").push(trimmed.to_owned());

            if in_data {
                if trimmed == "." {
                    in_data = false;
                    let _ = writer.write_all(b"250 OK queued\r\n");
                    let _ = writer.flush();
                }
                continue;
            }

            let upper = trimmed.to_ascii_uppercase();
            let reply = if upper.starts_with("EHLO") || upper.starts_with("HELO") {
                "250-mock.quorix.local\r\n250 OK\r\n"
            } else if upper.starts_with("MAIL FROM:") || upper.starts_with("RCPT TO:") {
                "250 OK\r\n"
            } else if upper == "DATA" {
                in_data = true;
                "354 End data with <CR><LF>.<CR><LF>\r\n"
            } else if upper == "QUIT" {
                let _ = writer.write_all(b"221 Bye\r\n");
                let _ = writer.flush();
                break;
            } else {
                "250 OK\r\n"
            };
            let _ = writer.write_all(reply.as_bytes());
            let _ = writer.flush();
        }
    });

    (port, transcript)
}

fn test_registry_with_store(
    ssrf: NotificationsSsrfPolicy,
    disp_cfg: DispatcherConfig,
) -> (
    PluginRegistry,
    Arc<NotificationConfigStore>,
    Arc<NotificationDispatcher>,
) {
    let kms = Arc::new(
        MockKmsProvider::new("notify-test-kek-v1", AeadAlgorithm::Aes256Gcm).expect("kms"),
    );
    let store = Arc::new(NotificationConfigStore::new(
        kms,
        ssrf,
        Arc::new(SystemClock::new()),
    ));
    let dispatcher = Arc::new(NotificationDispatcher::new(Arc::clone(&store), disp_cfg));
    let registry = PluginRegistry::new();
    registry.register(Arc::new(NotificationsPluginRouter::new(
        Arc::clone(&store),
        Arc::clone(&dispatcher),
    )));
    (registry, store, dispatcher)
}

#[test]
fn all_10_routes_registered_and_dispatched_via_registry() {
    assert_eq!(NOTIFICATIONS_API_OPERATIONS.len(), 10);

    let default_reg = PluginRegistry::with_compiled_plugins();
    let registered: BTreeSet<(String, String)> = default_reg
        .list_routes()
        .into_iter()
        .filter(|r| r.path_pattern.starts_with("/_plugins/_notifications"))
        .map(|r| (r.method, r.path_pattern))
        .collect();
    assert_eq!(registered.len(), 10);
    for (method, path) in NOTIFICATIONS_API_OPERATIONS {
        assert!(
            registered.contains(&((*method).to_owned(), (*path).to_owned())),
            "missing route {method} {path}"
        );
    }

    let (base_url, _) = spawn_mock_http_server(2, |_, _| (200, "{}".to_owned()));
    let (registry, _, _) = test_registry_with_store(
        NotificationsSsrfPolicy::for_tests(),
        DispatcherConfig::default(),
    );
    let admin = admin_sec();
    let reader = reader_sec();
    let denied = unauthorized_sec();

    let create_payload = format!(
        r#"{{"config_id":"wh-1","config":{{"name":"Ops Webhook","config_type":"webhook","webhook":{{"url":"{base_url}/hook","method":"POST","auth_token":"super-secret-token"}}}}}}"#
    );

    // Unauthorized caller rejected with 403.
    assert_eq!(
        dispatch(
            &registry,
            "GET",
            "/_plugins/_notifications/configs",
            "",
            &[],
            &denied
        )
        .status,
        403
    );
    assert_eq!(
        dispatch(
            &registry,
            "POST",
            "/_plugins/_notifications/configs",
            &create_payload,
            &[],
            &reader
        )
        .status,
        403
    );

    // 1. POST /_plugins/_notifications/configs
    let r = dispatch(
        &registry,
        "POST",
        "/_plugins/_notifications/configs",
        &create_payload,
        &[],
        &admin,
    );
    assert_eq!(r.status, 200);
    assert!(body_str(&r).contains("wh-1"));

    // 2. GET /_plugins/_notifications/configs (reader allowed, secret redacted)
    let r = dispatch(
        &registry,
        "GET",
        "/_plugins/_notifications/configs",
        "",
        &[],
        &reader,
    );
    assert_eq!(r.status, 200);
    let txt = body_str(&r);
    assert!(txt.contains("wh-1"));
    assert!(txt.contains(REDACTED_VALUE));
    assert!(!txt.contains("super-secret-token"));

    // 3. GET /_plugins/_notifications/configs/{config_id}
    let r = dispatch(
        &registry,
        "GET",
        "/_plugins/_notifications/configs/wh-1",
        "",
        &[],
        &reader,
    );
    assert_eq!(r.status, 200);
    assert!(!body_str(&r).contains("super-secret-token"));

    // 4. PUT /_plugins/_notifications/configs/{config_id}
    let update_payload = format!(
        r#"{{"config":{{"name":"Ops Webhook v2","config_type":"webhook","webhook":{{"url":"{base_url}/hook2","method":"PUT"}}}}}}"#
    );
    let r = dispatch(
        &registry,
        "PUT",
        "/_plugins/_notifications/configs/wh-1",
        &update_payload,
        &[],
        &admin,
    );
    assert_eq!(r.status, 200);

    // 5. GET /_plugins/_notifications/channels
    let r = dispatch(
        &registry,
        "GET",
        "/_plugins/_notifications/channels",
        "",
        &[],
        &reader,
    );
    assert_eq!(r.status, 200);
    assert!(body_str(&r).contains("Ops Webhook v2"));

    // 6. GET /_plugins/_notifications/features
    let r = dispatch(
        &registry,
        "GET",
        "/_plugins/_notifications/features",
        "",
        &[],
        &reader,
    );
    assert_eq!(r.status, 200);
    assert!(body_str(&r).contains("slack"));
    assert!(body_str(&r).contains("sns"));

    // 7. GET /_plugins/_notifications/feature/test/{config_id}
    let r = dispatch(
        &registry,
        "GET",
        "/_plugins/_notifications/feature/test/wh-1",
        "",
        &[],
        &admin,
    );
    assert_eq!(r.status, 200);

    // 8. POST /_plugins/_notifications/feature/test/{config_id}
    let r = dispatch(
        &registry,
        "POST",
        "/_plugins/_notifications/feature/test/wh-1",
        r#"{"title":"Alert","message":"Disk high"}"#,
        &[],
        &admin,
    );
    assert_eq!(r.status, 200);

    // 9. DELETE /_plugins/_notifications/configs/{config_id}
    let r = dispatch(
        &registry,
        "DELETE",
        "/_plugins/_notifications/configs/wh-1",
        "",
        &[],
        &admin,
    );
    assert_eq!(r.status, 200);

    // 10. DELETE /_plugins/_notifications/configs?config_id_list=...
    let _ = dispatch(
        &registry,
        "POST",
        "/_plugins/_notifications/configs",
        &create_payload,
        &[],
        &admin,
    );
    let r = dispatch(
        &registry,
        "DELETE",
        "/_plugins/_notifications/configs",
        "",
        &[("config_id_list", "wh-1,missing-id")],
        &admin,
    );
    assert_eq!(r.status, 200);
    let del_txt = body_str(&r);
    assert!(del_txt.contains("\"wh-1\":\"OK\""));
    assert!(del_txt.contains("\"missing-id\":\"NOT_FOUND\""));
}

#[test]
fn mock_http_delivery_webhook_slack_teams_chime_sns_and_sigv4() {
    let (base_url, captured) = spawn_mock_http_server(5, |_, _| (200, r#"{"ok":true}"#.to_owned()));
    let (registry, store, _) = test_registry_with_store(
        NotificationsSsrfPolicy::for_tests(),
        DispatcherConfig::default(),
    );
    let admin = admin_sec();

    let configs = [
        (
            "wh-sig",
            format!(
                r#"{{"config_id":"wh-sig","config":{{"name":"WH","config_type":"webhook","webhook":{{"url":"{base_url}/wh","method":"POST","header_params":{{"X-Custom":"quorix","X-Api-Key":"api-secret"}},"auth_token":"wh-secret-tok"}}}}}}"#
            ),
        ),
        (
            "slack-1",
            format!(
                r#"{{"config_id":"slack-1","config":{{"name":"Slack","config_type":"slack","slack":{{"url":"{base_url}/slack"}}}}}}"#
            ),
        ),
        (
            "teams-1",
            format!(
                r#"{{"config_id":"teams-1","config":{{"name":"Teams","config_type":"microsoft_teams","microsoft_teams":{{"url":"{base_url}/teams"}}}}}}"#
            ),
        ),
        (
            "chime-1",
            format!(
                r#"{{"config_id":"chime-1","config":{{"name":"Chime","config_type":"chime","chime":{{"url":"{base_url}/chime"}}}}}}"#
            ),
        ),
        (
            "sns-1",
            format!(
                r#"{{"config_id":"sns-1","config":{{"name":"SNS","config_type":"sns","sns":{{"topic_arn":"arn:aws:sns:us-east-1:123456789012:alerts","region":"us-east-1","role_arn":"arn:aws:iam::123456789012:role/sns","endpoint_url":"{base_url}/sns","access_key_id":"AKIAEXAMPLE","secret_key":"aws-super-secret"}}}}}}"#
            ),
        ),
    ];

    for (id, payload) in &configs {
        let r = dispatch(
            &registry,
            "POST",
            "/_plugins/_notifications/configs",
            payload,
            &[],
            &admin,
        );
        assert_eq!(r.status, 200, "create {id} failed: {}", body_str(&r));

        let dbg = format!("{:?}", store.get(id).expect("stored"));
        assert!(!dbg.contains("wh-secret-tok"));
        assert!(!dbg.contains("aws-super-secret"));

        let get_r = dispatch(
            &registry,
            "GET",
            &format!("/_plugins/_notifications/configs/{id}"),
            "",
            &[],
            &admin,
        );
        let get_txt = body_str(&get_r);
        assert!(!get_txt.contains("wh-secret-tok"));
        assert!(!get_txt.contains("aws-super-secret"));
        assert!(!get_txt.contains("api-secret"));

        let test_r = dispatch(
            &registry,
            "POST",
            &format!("/_plugins/_notifications/feature/test/{id}"),
            r#"{"title":"CPU High","message":"Node 1 at 98%"}"#,
            &[],
            &admin,
        );
        assert_eq!(
            test_r.status,
            200,
            "test {id} failed: {}",
            body_str(&test_r)
        );
    }

    let reqs = captured.lock().expect("lock");
    assert_eq!(reqs.len(), 5);
    let idemp_hdr = IDEMPOTENCY_HEADER.to_ascii_lowercase();
    for req in reqs.iter() {
        assert!(
            req.headers.contains_key(&idemp_hdr),
            "missing idempotency header on {}",
            req.path
        );
    }

    // Webhook auth token & custom headers
    assert_eq!(reqs[0].method, "POST");
    assert_eq!(
        reqs[0].headers.get("authorization").map(String::as_str),
        Some("Bearer wh-secret-tok")
    );
    assert_eq!(
        reqs[0].headers.get("x-custom").map(String::as_str),
        Some("quorix")
    );

    // SNS SigV4 + MessageDeduplicationId
    let sns_req = &reqs[4];
    let auth = sns_req
        .headers
        .get("authorization")
        .expect("SigV4 Authorization");
    assert!(auth.starts_with("AWS4-HMAC-SHA256 "));
    assert!(sns_req.headers.contains_key("x-amz-date"));
    assert!(sns_req.headers.contains_key("x-amz-content-sha256"));
    assert!(sns_req.body.contains("MessageDeduplicationId"));
}

#[test]
fn mock_smtp_delivery_and_credential_redaction() {
    let (port, transcript) = spawn_mock_smtp_server();
    let (registry, store, _) = test_registry_with_store(
        NotificationsSsrfPolicy::for_tests(),
        DispatcherConfig::default(),
    );
    let admin = admin_sec();

    let smtp_acc = format!(
        r#"{{"config_id":"smtp-1","config":{{"name":"Relay","config_type":"smtp_account","smtp_account":{{"host":"127.0.0.1","port":{port},"method":"none","from_address":"alerts@quorix.io","username":"mailer","password":"smtp-top-secret"}}}}}}"#
    );
    assert_eq!(
        dispatch(
            &registry,
            "POST",
            "/_plugins/_notifications/configs",
            &smtp_acc,
            &[],
            &admin
        )
        .status,
        200
    );

    let grp = r#"{"config_id":"grp-1","config":{"name":"OnCall","config_type":"email_group","email_group":{"email_group_id_list":["oncall@quorix.io"]}}}"#;
    assert_eq!(
        dispatch(
            &registry,
            "POST",
            "/_plugins/_notifications/configs",
            grp,
            &[],
            &admin
        )
        .status,
        200
    );

    let email_cfg = r#"{"config_id":"mail-1","config":{"name":"Email Alerts","config_type":"email","email":{"email_account_id":"smtp-1","email_group_id_list":["grp-1"],"recipient_list":["ops@quorix.io"]}}}"#;
    assert_eq!(
        dispatch(
            &registry,
            "POST",
            "/_plugins/_notifications/configs",
            email_cfg,
            &[],
            &admin
        )
        .status,
        200
    );

    // Ensure password is encrypted & redacted on GET and Debug.
    let get_txt = body_str(&dispatch(
        &registry,
        "GET",
        "/_plugins/_notifications/configs/smtp-1",
        "",
        &[],
        &admin,
    ));
    assert!(!get_txt.contains("smtp-top-secret"));
    assert!(get_txt.contains(REDACTED_VALUE));
    assert!(!format!("{:?}", store.get("smtp-1").expect("smtp-1")).contains("smtp-top-secret"));

    let test_r = dispatch(
        &registry,
        "POST",
        "/_plugins/_notifications/feature/test/mail-1",
        r#"{"title":"SMTP Test","message":"Hello from Quorix"}"#,
        &[],
        &admin,
    );
    assert_eq!(
        test_r.status,
        200,
        "smtp test failed: {}",
        body_str(&test_r)
    );

    let lines = transcript.lock().expect("lock");
    assert!(lines.iter().any(|l| l.starts_with("EHLO")));
    assert!(lines.iter().any(|l| l == "MAIL FROM:<alerts@quorix.io>"));
    assert!(lines.iter().any(|l| l == "RCPT TO:<ops@quorix.io>"));
    assert!(lines.iter().any(|l| l == "RCPT TO:<oncall@quorix.io>"));
    assert!(lines.iter().any(|l| l == "DATA"));
    assert!(
        lines
            .iter()
            .any(|l| l.starts_with(&format!("{IDEMPOTENCY_HEADER}: ")))
    );
    assert!(lines.iter().any(|l| l == "QUIT"));
}

#[test]
fn ssrf_blocks_private_loopback_metadata_and_ipv6_by_default() {
    let (registry, _, _) = test_registry_with_store(
        NotificationsSsrfPolicy::strict(),
        DispatcherConfig::default(),
    );
    let admin = admin_sec();

    let blocked_urls = [
        "http://127.0.0.1:8080/hook",
        "http://169.254.169.254/latest/meta-data/",
        "http://10.0.0.1/hook",
        "http://172.16.0.1/hook",
        "http://192.168.1.1/hook",
        "http://0.0.0.1/hook",
        "http://[::1]:8080/hook",
        "http://[fc00::1]/hook",
        "http://[fe80::1]/hook",
        "http://localhost:9200/hook",
    ];
    for (idx, url) in blocked_urls.iter().enumerate() {
        let payload = format!(
            r#"{{"config_id":"ssrf-{idx}","config":{{"name":"Blocked","config_type":"webhook","webhook":{{"url":"{url}"}}}}}}"#
        );
        let r = dispatch(
            &registry,
            "POST",
            "/_plugins/_notifications/configs",
            &payload,
            &[],
            &admin,
        );
        assert_eq!(
            r.status,
            403,
            "expected SSRF 403 for {url}, got {}: {}",
            r.status,
            body_str(&r)
        );
    }

    // SMTP host SSRF checks
    for (idx, host) in ["127.0.0.1", "10.0.0.1", "::1", "localhost"]
        .iter()
        .enumerate()
    {
        let payload = format!(
            r#"{{"config_id":"smtp-ssrf-{idx}","config":{{"name":"Blocked SMTP","config_type":"smtp_account","smtp_account":{{"host":"{host}","port":25,"method":"none","from_address":"a@b.com"}}}}}}"#
        );
        let r = dispatch(
            &registry,
            "POST",
            "/_plugins/_notifications/configs",
            &payload,
            &[],
            &admin,
        );
        assert_eq!(r.status, 403, "expected SMTP SSRF 403 for {host}");
    }
}

#[test]
fn retry_transient_503_persistent_500_dlq_and_non_blocking_enqueue() {
    // 1. Transient 503 x2 -> 200 on attempt 3
    let (retry_url, retry_reqs) = spawn_mock_http_server(3, |idx, _| {
        if idx < 2 {
            (503, "temporary".to_owned())
        } else {
            (200, "ok".to_owned())
        }
    });
    // 2. Persistent 500 -> DLQ
    let (fail_url, _) = spawn_mock_http_server(5, |_, _| (500, "down".to_owned()));
    // 3. Slow webhook -> non-blocking enqueue
    let (gate_tx, gate_rx) = std::sync::mpsc::channel::<()>();
    let gate_rx = Mutex::new(gate_rx);
    let (slow_url, _) = spawn_mock_http_server(2, move |_, _| {
        // Blocks until the sender is dropped at the end of the test.
        let _ = gate_rx.lock().expect("gate").recv();
        (200, "slow".to_owned())
    });

    let disp_cfg = DispatcherConfig {
        max_queue_depth: 2,
        max_retries: 2,
        base_backoff_ms: 5,
        max_backoff_ms: 20,
        attempt_timeout_ms: 86_400_000,
        max_dlq_entries: 16,
    };
    let (registry, _, dispatcher) =
        test_registry_with_store(NotificationsSsrfPolicy::for_tests(), disp_cfg);
    let admin = admin_sec();

    for (id, url) in [
        ("retry-wh", &retry_url),
        ("fail-wh", &fail_url),
        ("slow-wh", &slow_url),
    ] {
        let payload = format!(
            r#"{{"config_id":"{id}","config":{{"name":"{id}","config_type":"webhook","webhook":{{"url":"{url}/h"}}}}}}"#
        );
        assert_eq!(
            dispatch(
                &registry,
                "POST",
                "/_plugins/_notifications/configs",
                &payload,
                &[],
                &admin
            )
            .status,
            200
        );
    }

    let retry_out = dispatcher.deliver_now("retry-wh", &NotificationMessage::new("T", "M"));
    match retry_out {
        DeliveryOutcome::Delivered {
            status_code,
            attempts,
            idempotency_key,
        } => {
            assert_eq!(status_code, 200);
            assert_eq!(attempts, 3);
            let reqs = retry_reqs.lock().expect("lock");
            assert_eq!(reqs.len(), 3);
            let hdr = IDEMPOTENCY_HEADER.to_ascii_lowercase();
            assert!(
                reqs.iter()
                    .all(|r| r.headers.get(&hdr) == Some(&idempotency_key))
            );
        }
        other => panic!("expected Delivered after retries, got {other:?}"),
    }

    let fail_out = dispatcher.deliver_now("fail-wh", &NotificationMessage::new("F", "M"));
    match fail_out {
        DeliveryOutcome::DeadLettered(entry) => {
            assert_eq!(entry.config_id, "fail-wh");
            assert_eq!(entry.attempts, 3);
            assert!(entry.last_error.contains("500"));
        }
        other => panic!("expected DeadLettered, got {other:?}"),
    }
    assert_eq!(dispatcher.dlq_count(), 1);
    assert_eq!(dispatcher.dead_letters().len(), 1);

    // Non-blocking enqueue returns even when the webhook is stalled.
    dispatcher
        .enqueue("slow-wh", NotificationMessage::new("S1", "M"))
        .expect("first enqueue");

    // Filling bounded queue fails fast with CircuitBreaking instead of blocking.
    let mut got_full = false;
    for i in 0..10 {
        match dispatcher.enqueue("slow-wh", NotificationMessage::new(format!("S{i}"), "M")) {
            Ok(_) => {}
            Err(QuorixError::CircuitBreaking { .. }) => {
                got_full = true;
                break;
            }
            Err(other) => panic!("unexpected enqueue error: {other:?}"),
        }
    }
    assert!(got_full, "expected bounded queue to reject when full");
    drop(gate_tx);
}
