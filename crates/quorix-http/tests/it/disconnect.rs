//! What a client that leaves takes with it: a search is cancelled, every other request is carried
//! out to the end.

use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::sync::Arc;
use std::time::Duration;

use hyper::body::Bytes;
use hyper::{Method, Request, StatusCode};
use hyper_util::rt::{TokioExecutor, TokioIo};
use quorix_common::{BoxFuture, BreakerLimits, CircuitBreakerRegistry};
use quorix_http::{
    FullBytesBody, HttpHandler, HttpRequestContext, HttpServerConfig, NodeHandshakeInfo,
    QuorixHttpServer, ServerHandle, SingleNodeEngine, UnifiedHttpHandler, json_response,
};
use quorix_security::{ClientAuthMode, HotReloadCertResolver, HttpTlsConfig};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio::sync::{Semaphore, watch};
use tokio_rustls::TlsConnector;
use tokio_rustls::rustls::pki_types::ServerName;

use crate::http_tls_and_reload::{build_client_config, make_ca, sign_leaf};

/// A hang fails the test; nothing here measures how fast the server is.
const STUCK: Duration = Duration::from_secs(60);

/// How many requests the handler saw start, finish, and be dropped before they finished.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct Seen {
    started: usize,
    finished: usize,
    dropped: usize,
}

/// A handler whose requests wait until the test releases them.
struct Gate {
    seen: watch::Sender<Seen>,
    release: Semaphore,
}

struct Running<'a> {
    gate: &'a Gate,
    finished: bool,
}

impl Drop for Running<'_> {
    fn drop(&mut self) {
        let finished = self.finished;
        self.gate.seen.send_modify(|s| {
            if finished {
                s.finished += 1;
            } else {
                s.dropped += 1;
            }
        });
    }
}

impl Gate {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            seen: watch::Sender::new(Seen::default()),
            release: Semaphore::new(0),
        })
    }

    async fn until(&self, what: impl Fn(&Seen) -> bool) -> Seen {
        let mut seen = self.seen.subscribe();
        *tokio::time::timeout(STUCK, seen.wait_for(|s| what(s)))
            .await
            .unwrap_or_else(|_| panic!("stuck at {:?}", *self.seen.borrow()))
            .expect("gate")
    }

    fn seen(&self) -> Seen {
        *self.seen.borrow()
    }
}

impl HttpHandler for Gate {
    fn handle(&self, _ctx: HttpRequestContext) -> BoxFuture<'_, hyper::Response<FullBytesBody>> {
        Box::pin(async move {
            let mut running = Running {
                gate: self,
                finished: false,
            };
            self.seen.send_modify(|s| s.started += 1);
            self.release.acquire().await.expect("open gate").forget();
            running.finished = true;
            json_response(StatusCode::OK, "{}")
        })
    }
}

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

fn config() -> HttpServerConfig {
    HttpServerConfig::default().with_bind_addr(SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0))
}

async fn serve(config: HttpServerConfig, handler: Arc<Gate>) -> ServerHandle {
    QuorixHttpServer::bind(config, breakers())
        .await
        .expect("bind")
        .start(handler)
}

fn raw(path: &str) -> String {
    format!(
        "POST {path} HTTP/1.1\r\nhost: x\r\ncontent-type: application/json\r\ncontent-length: 3\r\n\r\n{{}}\n"
    )
}

async fn send_raw(addr: SocketAddr, path: &str) -> TcpStream {
    let mut stream = TcpStream::connect(addr).await.expect("connect");
    stream.write_all(raw(path).as_bytes()).await.expect("write");
    stream
}

/// The ways a client can leave with a request in flight.
#[derive(Debug, Clone, Copy)]
enum Leaves {
    Closes,
    Resets,
    CancelsAnHttp2Stream,
    LosesAnHttp2Connection,
}

/// Sends `path`, waits until the handler runs it, and leaves.
async fn send_and_leave(gate: &Gate, addr: SocketAddr, path: &str, how: Leaves) {
    let before = gate.seen().started;
    let request = || {
        Request::builder()
            .method(Method::POST)
            .uri(format!("http://localhost{path}"))
            .header("content-type", "application/json")
            .body(FullBytesBody::new(Bytes::from_static(b"{}\n")))
            .expect("request")
    };
    match how {
        Leaves::Closes | Leaves::Resets => {
            let stream = send_raw(addr, path).await;
            gate.until(|s| s.started > before).await;
            if matches!(how, Leaves::Resets) {
                stream.set_zero_linger().expect("linger");
            }
            drop(stream);
        }
        Leaves::CancelsAnHttp2Stream | Leaves::LosesAnHttp2Connection => {
            let stream = TcpStream::connect(addr).await.expect("connect");
            let (mut sender, connection) =
                hyper::client::conn::http2::handshake(TokioExecutor::new(), TokioIo::new(stream))
                    .await
                    .expect("handshake");
            let connection = tokio::spawn(connection);
            let answer = tokio::spawn(sender.send_request(request()));
            gate.until(|s| s.started > before).await;
            if matches!(how, Leaves::CancelsAnHttp2Stream) {
                // Dropping the wait for the answer resets the stream; the connection stays.
                answer.abort();
                let _ = answer.await;
                // Keeps the connection open long enough for the reset to be sent.
                tokio::spawn(async move {
                    let _sender = sender;
                    let _ = connection.await;
                });
            } else {
                connection.abort();
                answer.abort();
            }
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_search_ends_with_its_client_and_a_write_does_not() {
    for how in [
        Leaves::Closes,
        Leaves::Resets,
        Leaves::CancelsAnHttp2Stream,
        Leaves::LosesAnHttp2Connection,
    ] {
        let gate = Gate::new();
        let server = serve(config(), Arc::clone(&gate)).await;
        let addr = server.local_addr();

        send_and_leave(&gate, addr, "/_bulk", how).await;
        // The server sees this client leave after it saw the first one leave.
        send_and_leave(&gate, addr, "/items/_search", how).await;
        let seen = gate.until(|s| s.dropped > 0).await;
        assert_eq!((seen.dropped, seen.finished), (1, 0), "{how:?}");

        gate.release.add_permits(1);
        let seen = gate.until(|s| s.finished > 0 || s.dropped > 1).await;
        assert_eq!((seen.dropped, seen.finished), (1, 1), "{how:?}");
        server.shutdown_and_wait().await.expect("shutdown");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn over_tls_too() {
    let ca = make_ca("disconnect-ca");
    let leaf = sign_leaf(&ca, "node.quorix.local");
    let dir = std::env::temp_dir().join(format!("quorix-disconnect-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let (cert, key) = (dir.join("http.pem"), dir.join("http-key.pem"));
    std::fs::write(&cert, &leaf.cert_pem).expect("cert");
    std::fs::write(&key, &leaf.key_pem).expect("key");
    let resolver = Arc::new(HotReloadCertResolver::from_files(&cert, &key).expect("resolver"));
    let tls = HttpTlsConfig {
        enabled: true,
        pemcert_filepath: Some(cert),
        pemkey_filepath: Some(key),
        pemtrustedcas_filepath: None,
        clientauth_mode: ClientAuthMode::None,
        admin_dn: Vec::new(),
    };
    let gate = Gate::new();
    let server = QuorixHttpServer::bind(config(), breakers())
        .await
        .expect("bind")
        .with_tls(&tls, resolver, None)
        .expect("tls");
    let addr = server.local_addr();
    let server = server.start(Arc::clone(&gate) as Arc<dyn HttpHandler>);

    let connector = TlsConnector::from(Arc::new(build_client_config(&ca.pem, None)));
    for (n, path) in ["/_bulk", "/_search"].into_iter().enumerate() {
        let tcp = TcpStream::connect(addr).await.expect("connect");
        let mut stream = connector
            .connect(ServerName::try_from("localhost").expect("name"), tcp)
            .await
            .expect("tls handshake");
        stream.write_all(raw(path).as_bytes()).await.expect("write");
        stream.flush().await.expect("flush");
        gate.until(|s| s.started > n).await;
        drop(stream);
    }
    gate.until(|s| s.dropped == 1).await;
    gate.release.add_permits(1);
    let seen = gate.until(|s| s.finished > 0 || s.dropped > 1).await;
    assert_eq!((seen.dropped, seen.finished), (1, 1));
    server.shutdown_and_wait().await.expect("shutdown");
    let _ = std::fs::remove_dir_all(dir);
}

/// As in OpenSearch, a client that closes its side of the connection gets no answer. A write it
/// sent is still done.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_half_closed_connection_gets_no_answer() {
    let gate = Gate::new();
    let server = serve(config(), Arc::clone(&gate)).await;
    for path in ["/_bulk", "/_search"] {
        let before = gate.seen().started;
        let mut stream = send_raw(server.local_addr(), path).await;
        gate.until(|s| s.started > before).await;
        stream.shutdown().await.expect("half close");
        let mut answer = Vec::new();
        tokio::time::timeout(STUCK, stream.read_to_end(&mut answer))
            .await
            .expect("closed")
            .expect("read");
        assert_eq!(answer, b"", "{path}");
    }
    gate.until(|s| s.dropped == 1).await;
    gate.release.add_permits(1);
    let seen = gate.until(|s| s.finished > 0 || s.dropped > 1).await;
    assert_eq!((seen.dropped, seen.finished), (1, 1));
    server.shutdown_and_wait().await.expect("shutdown");
}

/// A request whose client has gone still counts: as a connection against the limit, and for a
/// graceful shutdown.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_request_left_behind_keeps_its_place_and_holds_up_shutdown() {
    let gate = Gate::new();
    let server = serve(
        config().with_max_concurrent_connections(1),
        Arc::clone(&gate),
    )
    .await;
    send_and_leave(&gate, server.local_addr(), "/_bulk", Leaves::Closes).await;

    // The only connection is still taken.
    let second = send_raw(server.local_addr(), "/_bulk").await;
    assert!(
        tokio::time::timeout(Duration::from_millis(200), gate.until(|s| s.started > 1))
            .await
            .is_err(),
        "a second request ran beside the one left behind"
    );
    gate.release.add_permits(1);
    gate.until(|s| s.started > 1).await;

    send_and_leave_second(&gate, second).await;
    let shutdown = server.shutdown_handle();
    shutdown.shutdown();
    let mut stopped = tokio::spawn(server.shutdown_and_wait());
    assert!(
        tokio::time::timeout(Duration::from_millis(200), &mut stopped)
            .await
            .is_err(),
        "shutdown did not wait for the request left behind"
    );
    gate.release.add_permits(1);
    tokio::time::timeout(STUCK, stopped)
        .await
        .expect("stops")
        .expect("task")
        .expect("shutdown");
    let seen = gate.seen();
    assert_eq!((seen.started, seen.finished, seen.dropped), (2, 2, 0));
}

async fn send_and_leave_second(gate: &Gate, stream: TcpStream) {
    gate.until(|s| s.started > 1).await;
    drop(stream);
}

/// The whole way, with a search that would run longer than this test waits: after its client has
/// gone it leaves the task list.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_abandoned_search_leaves_the_task_list() {
    let handler = Arc::new(UnifiedHttpHandler::new(
        SingleNodeEngine::new().expect("engine"),
        NodeHandshakeInfo::default(),
    ));
    let server = QuorixHttpServer::bind(config(), breakers())
        .await
        .expect("bind")
        .start(handler);
    let addr = server.local_addr();

    let mut bulk = String::new();
    for n in 0..10_000 {
        bulk.push_str(&format!(
            "{{\"index\":{{\"_id\":\"{n}\"}}}}\n{{\"n\":{n}}}\n"
        ));
    }
    let (status, body) = call(addr, Method::POST, "/items/_bulk?refresh=true", bulk).await;
    assert!(
        status.is_success() && body.contains("\"errors\":false"),
        "{body}"
    );

    let search = r#"{"track_total_hits":true,"query":{"bool":{"filter":{"script":{"script":"long s = 1; for (int i = 0; i < 999999; i++) { s = (s * 31 + i) % 1000003 } return s >= 0"}}}}}"#;
    let mut stream = TcpStream::connect(addr).await.expect("connect");
    let request = format!(
        "POST /items/_search HTTP/1.1\r\nhost: x\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\r\n{search}",
        search.len()
    );
    stream.write_all(request.as_bytes()).await.expect("write");
    until_listed(addr, true).await;
    drop(stream);
    until_listed(addr, false).await;
    server.shutdown_and_wait().await.expect("shutdown");
}

async fn until_listed(addr: SocketAddr, listed: bool) {
    let wait = async {
        loop {
            let (_, body) = call(
                addr,
                Method::GET,
                "/_tasks?actions=indices:data/read/search",
                String::new(),
            )
            .await;
            if body.contains("indices:data/read/search") == listed {
                break;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    };
    tokio::time::timeout(STUCK, wait).await.unwrap_or_else(|_| {
        panic!(
            "the search is still {}",
            if listed { "missing" } else { "listed" }
        )
    });
}

async fn call(addr: SocketAddr, method: Method, path: &str, body: String) -> (StatusCode, String) {
    let stream = TcpStream::connect(addr).await.expect("connect");
    let (mut sender, connection) = hyper::client::conn::http1::handshake(TokioIo::new(stream))
        .await
        .expect("handshake");
    tokio::spawn(connection);
    let request = Request::builder()
        .method(method)
        .uri(path)
        .header("host", "x")
        .header("content-type", "application/json")
        .body(FullBytesBody::new(Bytes::from(body)))
        .expect("request");
    let (parts, answer) = sender
        .send_request(request)
        .await
        .expect("answer")
        .into_parts();
    let bytes =
        quorix_http::read_bounded_body(&parts.headers, answer, 16 * 1024 * 1024, &breakers())
            .await
            .expect("body")
            .0;
    (parts.status, String::from_utf8_lossy(&bytes).into_owned())
}
