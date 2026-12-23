//! Notification deliveries over https and secure SMTP against a local TLS server with a test
//! certificate authority.

#![cfg(feature = "plugin-alerting")]
#![cfg(not(miri))]

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::sync::{Arc, Mutex};
use std::thread;

use quorix_common::SystemClock;
use quorix_common::outbound_tls::test_support::{
    ServerConnection, ServerIdentity, StreamOwned, TestPki, TestTlsServer,
};
use quorix_common::outbound_tls::{OutboundTls, VerificationMode};
use quorix_ml::{AeadAlgorithm, MockKmsProvider};
use quorix_plugins::notifications::parse_json;
use quorix_plugins::{
    DeliveryOutcome, DispatcherConfig, NotificationConfigStore, NotificationDispatcher,
    NotificationMessage, NotificationsSsrfPolicy,
};

const OK: &[u8] = b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";

fn dispatcher(pki: &TestPki, configs: &[&str]) -> NotificationDispatcher {
    let kms =
        Arc::new(MockKmsProvider::new("https-test-kek-v1", AeadAlgorithm::Aes256Gcm).expect("kms"));
    let tls = OutboundTls::from_pem(pki.ca_pem.as_bytes(), VerificationMode::Full).expect("tls");
    let store = Arc::new(
        NotificationConfigStore::new(
            kms,
            NotificationsSsrfPolicy::for_tests(),
            Arc::new(SystemClock::new()),
        )
        .with_tls(tls),
    );
    for config in configs {
        store
            .create_from_json(&parse_json(config).expect("json"))
            .expect("create config");
    }
    NotificationDispatcher::new(
        store,
        DispatcherConfig {
            max_retries: 0,
            ..DispatcherConfig::default()
        },
    )
}

fn webhook(port: u16) -> String {
    format!(
        r#"{{"config_id":"wh","config":{{"name":"W","config_type":"webhook","webhook":{{"url":"https://127.0.0.1:{port}/hook","method":"POST"}}}}}}"#
    )
}

fn deliver(disp: &NotificationDispatcher, id: &str) -> DeliveryOutcome {
    disp.deliver_now(id, &NotificationMessage::new("title", "body"))
}

fn http_server(identity: &ServerIdentity) -> (TestTlsServer, Arc<Mutex<Vec<String>>>) {
    let seen = Arc::new(Mutex::new(Vec::new()));
    (
        TestTlsServer::spawn_http(identity, OK, Arc::clone(&seen)),
        seen,
    )
}

#[test]
fn webhook_is_delivered_over_https_to_a_trusted_server() {
    let pki = TestPki::new();
    let (server, seen) = http_server(&pki.issue(&["127.0.0.1"], false));
    let disp = dispatcher(&pki, &[&webhook(server.addr.port())]);
    let outcome = deliver(&disp, "wh");
    assert!(
        matches!(
            outcome,
            DeliveryOutcome::Delivered {
                status_code: 200,
                ..
            }
        ),
        "{outcome:?}"
    );
    let requests = seen.lock().expect("lock");
    let request = requests.first().expect("request seen");
    assert!(request.starts_with("POST /hook HTTP/1.1"), "{request}");
    assert!(request.contains("\"title\":\"title\""), "{request}");
}

fn refused(issue: impl FnOnce(&TestPki) -> ServerIdentity, client_trusts_server: bool) -> String {
    let pki = TestPki::new();
    let (server, seen) = http_server(&issue(&pki));
    let other = TestPki::new();
    let trusted = if client_trusts_server { &pki } else { &other };
    let disp = dispatcher(trusted, &[&webhook(server.addr.port())]);
    let DeliveryOutcome::DeadLettered(entry) = deliver(&disp, "wh") else {
        panic!("delivery must be refused");
    };
    assert_eq!(entry.attempts, 1, "a certificate failure is not retried");
    assert!(
        seen.lock().expect("lock").is_empty(),
        "no request may reach the server"
    );
    entry.last_error
}

#[test]
fn unknown_authority_is_refused() {
    let error = refused(|pki| pki.issue(&["127.0.0.1"], false), false);
    assert!(error.contains("UnknownIssuer"), "{error}");
}

#[test]
fn wrong_host_name_is_refused() {
    let error = refused(|pki| pki.issue(&["hooks.example"], false), true);
    assert!(error.contains("not valid for name"), "{error}");
}

#[test]
fn expired_certificate_is_refused() {
    let error = refused(|pki| pki.issue(&["127.0.0.1"], true), true);
    assert!(error.contains("certificate expired"), "{error}");
}

/// Answers one SMTP transaction; `greeting` is false after a STARTTLS upgrade.
fn smtp_script<S: Read + Write>(stream: S, greeting: bool, seen: &Mutex<Vec<String>>) {
    let mut reader = BufReader::new(stream);
    if greeting {
        let _ = reader.get_mut().write_all(b"220 test ready\r\n");
    }
    let mut in_data = false;
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line).unwrap_or(0) == 0 {
            return;
        }
        seen.lock().expect("lock").push(line.clone());
        let reply: &[u8] = if in_data {
            if line == ".\r\n" {
                in_data = false;
                b"250 queued\r\n"
            } else {
                continue;
            }
        } else if line.starts_with("DATA") {
            in_data = true;
            b"354 go\r\n"
        } else if line.starts_with("QUIT") {
            let _ = reader.get_mut().write_all(b"221 bye\r\n");
            return;
        } else {
            b"250 ok\r\n"
        };
        let _ = reader.get_mut().write_all(reply);
    }
}

fn smtp_config(port: u16, method: &str) -> [String; 2] {
    [
        format!(
            r#"{{"config_id":"acc","config":{{"name":"A","config_type":"smtp_account","smtp_account":{{"host":"127.0.0.1","port":{port},"method":"{method}","from_address":"a@quorix.io"}}}}}}"#
        ),
        r#"{"config_id":"mail","config":{"name":"M","config_type":"email","email":{"email_account_id":"acc","email_group_id_list":[],"recipient_list":["ops@quorix.io"]}}}"#.to_owned(),
    ]
}

#[test]
fn smtp_over_implicit_tls_is_delivered() {
    let pki = TestPki::new();
    let seen = Arc::new(Mutex::new(Vec::new()));
    let transcript = Arc::clone(&seen);
    let server = TestTlsServer::spawn(&pki.issue(&["127.0.0.1"], false), move |stream| {
        smtp_script(stream, true, &transcript);
    });
    let [acc, mail] = smtp_config(server.addr.port(), "ssl");
    let disp = dispatcher(&pki, &[&acc, &mail]);
    let outcome = deliver(&disp, "mail");
    assert!(
        matches!(outcome, DeliveryOutcome::Delivered { .. }),
        "{outcome:?}"
    );
    assert!(
        seen.lock()
            .expect("lock")
            .iter()
            .any(|l| l.starts_with("RCPT TO:<ops@quorix.io>"))
    );
}

#[test]
fn smtp_starttls_upgrades_before_the_message() {
    let pki = TestPki::new();
    let config = pki.issue(&["127.0.0.1"], false).server_config();
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let port = listener.local_addr().expect("addr").port();
    let seen = Arc::new(Mutex::new(Vec::new()));
    let transcript = Arc::clone(&seen);
    let handle = thread::spawn(move || {
        let (mut tcp, _) = listener.accept().expect("accept");
        tcp.write_all(b"220 test ready\r\n").expect("greeting");
        let mut reader = BufReader::new(tcp.try_clone().expect("clone"));
        let mut line = String::new();
        reader.read_line(&mut line).expect("ehlo");
        tcp.write_all(b"250-test\r\n250 STARTTLS\r\n")
            .expect("ehlo reply");
        line.clear();
        reader.read_line(&mut line).expect("starttls");
        assert!(line.starts_with("STARTTLS"), "{line}");
        tcp.write_all(b"220 go ahead\r\n").expect("starttls reply");
        let mut conn = ServerConnection::new(config).expect("server connection");
        while conn.is_handshaking() {
            conn.complete_io(&mut tcp).expect("handshake");
        }
        smtp_script(StreamOwned::new(conn, tcp), false, &transcript);
    });
    let [acc, mail] = smtp_config(port, "start_tls");
    let disp = dispatcher(&pki, &[&acc, &mail]);
    let outcome = deliver(&disp, "mail");
    assert!(
        matches!(outcome, DeliveryOutcome::Delivered { .. }),
        "{outcome:?}"
    );
    handle.join().expect("server thread");
    assert!(
        seen.lock()
            .expect("lock")
            .iter()
            .any(|l| l.starts_with("MAIL FROM:<a@quorix.io>"))
    );
}

#[test]
fn private_hosts_need_to_be_named_and_the_deny_list_wins() {
    let strict = NotificationsSsrfPolicy::with_lists(&[], &[]);
    assert!(strict.validate_url("https://10.1.2.3/hook").is_err());
    assert!(strict.validate_url("https://localhost/hook").is_err());

    let named = NotificationsSsrfPolicy::with_lists(
        &["hooks.corp.internal".to_owned(), "10.1.2.3".to_owned()],
        &[],
    );
    assert!(
        named
            .validate_url("https://hooks.corp.internal/hook")
            .is_ok()
    );
    assert!(named.validate_url("https://10.1.2.3/hook").is_ok());
    assert!(named.validate_url("https://10.1.2.4/hook").is_err());
    let private: std::net::IpAddr = "10.9.9.9".parse().expect("ip");
    assert!(
        named
            .validate_resolved("hooks.corp.internal", private)
            .is_ok()
    );
    assert!(
        named
            .validate_resolved("other.corp.internal", private)
            .is_err()
    );

    let denied = NotificationsSsrfPolicy::with_lists(
        &["10.1.2.3".to_owned()],
        &["10.1.0.0/16".to_owned(), "blocked.example".to_owned()],
    );
    let err = denied
        .validate_url("https://10.1.2.3/hook")
        .expect_err("denied block");
    assert!(err.to_string().contains("host_deny_list"), "{err}");
    assert!(denied.validate_url("https://blocked.example/hook").is_err());
    // Unlike the private blocks, the deny list does not touch public addresses by default.
    assert!(denied.validate_url("https://93.184.216.34/hook").is_ok());
    // Named hosts still cannot reach the metadata address, and the deny list sees mapped forms.
    let metadata: std::net::IpAddr = "169.254.169.254".parse().expect("ip");
    assert!(
        named
            .validate_resolved("hooks.corp.internal", metadata)
            .is_err()
    );
    let mapped: std::net::IpAddr = "::ffff:10.1.2.9".parse().expect("ip");
    assert!(denied.validate_resolved("x.example", mapped).is_err());
}
