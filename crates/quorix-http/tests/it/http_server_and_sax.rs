//! Integration tests for `QuorixHttpServer` (HTTP/1.1 + HTTP/2 `h2c`),
//! streaming bounded / circuit-broken body reading, and `sonic-rs` SAX
//! last-key-wins deduplication.

#![deny(unsafe_code)]

use std::convert::Infallible;
use std::fmt::Write as _;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::pin::{Pin, pin};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::task::{Context, Poll};
use std::time::Duration;

use hyper::body::{Body, Bytes, Frame, Incoming};
use hyper::header::{ALLOW, CONTENT_LENGTH, CONTENT_TYPE, HeaderValue};
use hyper::{Method, Request, Response, StatusCode, Version};
use hyper_util::rt::{TokioExecutor, TokioIo};
use quorix_common::{
    BoxFuture, BreakerKind, BreakerLimits, CircuitBreakerRegistry, OpenSearchErrorEnvelope,
};
use quorix_http::{
    ArenaValue, BulkOp, DocArenaPool, FullBytesBody, HttpHandler, HttpRequestContext,
    HttpServerConfig, QuorixHttpServer, SOURCE_CODEC_RAW_UTF8, ServerHandle, SourceCodecPath,
    json_response, parse_bulk_ndjson_stream, parse_document_dedup,
};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio::sync::{Notify, mpsc};

/// Streaming request body fed from a bounded `mpsc` channel to verify early drop/backpressure.
struct ChannelBody {
    rx: mpsc::Receiver<Bytes>,
}

impl Body for ChannelBody {
    type Data = Bytes;
    type Error = Infallible;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Self::Data>, Self::Error>>> {
        self.rx
            .poll_recv(cx)
            .map(|opt| opt.map(|chunk| Ok(Frame::data(chunk))))
    }
}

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

fn loopback_config(max_content_length: u64) -> HttpServerConfig {
    HttpServerConfig::default()
        .with_bind_addr(SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0))
        .with_max_content_length(max_content_length)
        .with_header_read_timeout(Duration::from_secs(5))
}

fn test_breakers_exact(parent: u64, in_flight: u64) -> CircuitBreakerRegistry {
    CircuitBreakerRegistry::with_batch_size(
        BreakerLimits {
            parent,
            request: parent,
            in_flight_requests: in_flight,
            fielddata: parent,
            knn: parent,
            script: parent,
        },
        0,
    )
}

struct EchoRouteHandler {
    last_reserved: AtomicU64,
    slow_notify: Option<Arc<Notify>>,
    slow_started: Option<Arc<Notify>>,
}

impl EchoRouteHandler {
    fn new() -> Self {
        Self {
            last_reserved: AtomicU64::new(0),
            slow_notify: None,
            slow_started: None,
        }
    }
}

impl HttpHandler for EchoRouteHandler {
    fn handle(&self, ctx: HttpRequestContext) -> BoxFuture<'_, Response<FullBytesBody>> {
        self.last_reserved
            .store(ctx.reserved_bytes(), Ordering::Release);
        Box::pin(async move {
            if let (Some(started), Some(release)) = (&self.slow_started, &self.slow_notify)
                && ctx.uri.path() == "/_cluster/health"
            {
                started.notify_one();
                release.notified().await;
            }

            let params_json: serde_json::Map<String, serde_json::Value> = ctx
                .matched
                .params
                .iter()
                .map(|p| {
                    (
                        p.name.to_owned(),
                        serde_json::Value::String(p.value.clone()),
                    )
                })
                .collect();

            let version_str = match ctx.version {
                Version::HTTP_11 => "HTTP/1.1",
                Version::HTTP_2 => "HTTP/2.0",
                other => {
                    return json_response(StatusCode::OK, format!(r#"{{"version":"{other:?}"}}"#));
                }
            };

            let mut extra = serde_json::Map::new();
            extra.insert(
                "template".to_owned(),
                serde_json::Value::String(ctx.matched.route.path_template.to_owned()),
            );
            extra.insert(
                "version".to_owned(),
                serde_json::Value::String(version_str.to_owned()),
            );
            extra.insert("params".to_owned(), serde_json::Value::Object(params_json));
            extra.insert(
                "body_len".to_owned(),
                serde_json::Value::from(ctx.body.len() as u64),
            );
            extra.insert(
                "reserved_bytes".to_owned(),
                serde_json::Value::from(ctx.reserved_bytes()),
            );

            if ctx.matched.route.path_template == "/_bulk" && !ctx.body.is_empty() {
                let mut pool = DocArenaPool::new();
                match parse_bulk_ndjson_stream(&ctx.body, &mut pool, |_meta, _doc| Ok(())) {
                    Ok(stats) => {
                        extra.insert(
                            "bulk_docs".to_owned(),
                            serde_json::Value::from(stats.docs_total),
                        );
                        extra.insert(
                            "bulk_overrides".to_owned(),
                            serde_json::Value::from(stats.duplicate_key_overrides),
                        );
                    }
                    Err(err) => return quorix_http::error_response(&err),
                }
            }

            let payload = serde_json::to_vec(&serde_json::Value::Object(extra)).expect("serialize");
            json_response(StatusCode::OK, payload)
        })
    }
}

#[tokio::test]
async fn request_targets_without_a_leading_slash_are_served() {
    // The Java low-level client sends them; the second request reuses the connection.
    let handler = Arc::new(EchoRouteHandler {
        last_reserved: AtomicU64::new(0),
        slow_notify: None,
        slow_started: None,
    });
    let server = start_server(
        1024 * 1024,
        test_breakers_exact(64 * 1024 * 1024, 16 * 1024 * 1024),
        handler,
    )
    .await;
    let mut stream = TcpStream::connect(server.local_addr())
        .await
        .expect("connect");
    stream
        .write_all(
            b"GET _cluster/health HTTP/1.1\r\nHost: a\r\n\r\n\
              GET _cluster/health HTTP/1.1\r\nHost: a\r\nConnection: close\r\n\r\n",
        )
        .await
        .expect("write requests");
    let mut raw = Vec::new();
    tokio::time::timeout(Duration::from_secs(30), stream.read_to_end(&mut raw))
        .await
        .expect("answers within 30s")
        .expect("read answers");
    let text = String::from_utf8_lossy(&raw);
    assert_eq!(text.matches("HTTP/1.1 200").count(), 2, "{text:?}");
    server.shutdown_and_wait().await.expect("shutdown");
}

async fn start_server(
    max_content_length: u64,
    breakers: CircuitBreakerRegistry,
    handler: Arc<EchoRouteHandler>,
) -> ServerHandle {
    let server = QuorixHttpServer::bind(loopback_config(max_content_length), breakers)
        .await
        .expect("bind server");
    server.start(handler)
}

async fn send_h1<B>(addr: SocketAddr, req: Request<B>) -> (StatusCode, hyper::HeaderMap, Bytes)
where
    B: Body<Data = Bytes> + Send + 'static,
    B::Error: Into<Box<dyn std::error::Error + Send + Sync>>,
{
    let stream = TcpStream::connect(addr).await.expect("connect h1");
    let (mut sender, conn) = hyper::client::conn::http1::handshake(TokioIo::new(stream))
        .await
        .expect("h1 handshake");
    let conn_task = tokio::spawn(async move {
        let _ = conn.await;
    });
    let resp = sender.send_request(req).await.expect("h1 response");
    let status = resp.status();
    let headers = resp.headers().clone();
    let body = read_response_bytes(resp.into_body()).await;
    drop(sender);
    let _ = conn_task.await;
    (status, headers, body)
}

async fn send_h2<B>(
    addr: SocketAddr,
    req: Request<B>,
) -> (StatusCode, hyper::HeaderMap, Version, Bytes)
where
    B: Body<Data = Bytes> + Send + Unpin + 'static,
    B::Error: Into<Box<dyn std::error::Error + Send + Sync>>,
{
    let stream = TcpStream::connect(addr).await.expect("connect h2");
    let (mut sender, conn) =
        hyper::client::conn::http2::handshake(TokioExecutor::new(), TokioIo::new(stream))
            .await
            .expect("h2 handshake");
    let conn_task = tokio::spawn(async move {
        let _ = conn.await;
    });
    let resp = sender.send_request(req).await.expect("h2 response");
    let status = resp.status();
    let headers = resp.headers().clone();
    let version = resp.version();
    let body = read_response_bytes(resp.into_body()).await;
    drop(sender);
    let _ = conn_task.await;
    (status, headers, version, body)
}

/// Sends `total_chunks` chunks and then keeps the body open, so the server must answer before
/// the body ends. Callers pass just enough chunks to exceed the limit under test.
async fn send_h1_chunked_early_reject(
    addr: SocketAddr,
    path: &str,
    chunk_byte: u8,
    chunk_size: usize,
    total_chunks: usize,
) -> (StatusCode, Bytes, usize) {
    let stream = TcpStream::connect(addr).await.expect("connect raw h1");
    let (mut reader, mut writer) = stream.into_split();
    let chunks_sent = Arc::new(AtomicUsize::new(0));
    let sent_clone = Arc::clone(&chunks_sent);
    let stop = Arc::new(Notify::new());
    let stop_clone = Arc::clone(&stop);
    let req_head =
        format!("POST {path} HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n\r\n");
    let chunk_frame = {
        let mut frame = format!("{chunk_size:x}\r\n").into_bytes();
        frame.resize(frame.len() + chunk_size, chunk_byte);
        frame.extend_from_slice(b"\r\n");
        frame
    };

    let writer_task = tokio::spawn(async move {
        if writer.write_all(req_head.as_bytes()).await.is_err() {
            return;
        }
        let _ = writer.flush().await;
        for _ in 0..total_chunks {
            tokio::select! {
                () = stop_clone.notified() => return,
                res = writer.write_all(&chunk_frame) => {
                    if res.is_err() {
                        return;
                    }
                    if writer.flush().await.is_err() {
                        return;
                    }
                    sent_clone.fetch_add(1, Ordering::Relaxed);
                }
            }
        }
        // The body is never terminated: a response can only come from an early rejection.
        stop_clone.notified().await;
    });

    let mut raw = Vec::new();
    let mut tmp = [0u8; 4096];
    let header_end = loop {
        let n = reader.read(&mut tmp).await.expect("read h1 response");
        assert!(n > 0, "unexpected EOF before HTTP/1.1 response headers");
        raw.extend_from_slice(&tmp[..n]);
        if let Some(pos) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
            break pos;
        }
    };

    let header_text = std::str::from_utf8(&raw[..header_end]).expect("utf8 headers");
    let mut lines = header_text.split("\r\n");
    let status_line = lines.next().expect("status line");
    let status_code: u16 = status_line
        .split_whitespace()
        .nth(1)
        .expect("status code token")
        .parse()
        .expect("numeric status code");
    let content_length = lines.find_map(|line| {
        let (k, v) = line.split_once(':')?;
        k.eq_ignore_ascii_case("content-length")
            .then(|| v.trim().parse::<usize>().expect("content-length"))
    });
    let body_start = header_end + 4;
    if let Some(expected_len) = content_length {
        while raw.len() < body_start + expected_len {
            let n = reader.read(&mut tmp).await.expect("read h1 body");
            assert!(n > 0, "unexpected EOF before full response body");
            raw.extend_from_slice(&tmp[..n]);
        }
        stop.notify_one();
        let _ = writer_task.await;
        return (
            StatusCode::from_u16(status_code).expect("valid status"),
            Bytes::copy_from_slice(&raw[body_start..body_start + expected_len]),
            chunks_sent.load(Ordering::Relaxed),
        );
    }

    while let Ok(n) = reader.read(&mut tmp).await {
        if n == 0 {
            break;
        }
        raw.extend_from_slice(&tmp[..n]);
    }
    stop.notify_one();
    let _ = writer_task.await;
    (
        StatusCode::from_u16(status_code).expect("valid status"),
        Bytes::copy_from_slice(&raw[body_start..]),
        chunks_sent.load(Ordering::Relaxed),
    )
}

async fn send_h1_content_length_early_reject(
    addr: SocketAddr,
    path: &str,
    chunk_byte: u8,
    chunk_size: usize,
    total_len: usize,
) -> (StatusCode, Bytes, usize) {
    let stream = TcpStream::connect(addr).await.expect("connect raw h1");
    let (mut reader, mut writer) = stream.into_split();
    let chunks_sent = Arc::new(AtomicUsize::new(0));
    let sent_clone = Arc::clone(&chunks_sent);
    let stop = Arc::new(Notify::new());
    let stop_clone = Arc::clone(&stop);
    let req_head = format!(
        "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/x-ndjson\r\nContent-Length: {total_len}\r\n\r\n"
    );
    let chunk = vec![chunk_byte; chunk_size];

    let writer_task = tokio::spawn(async move {
        if writer.write_all(req_head.as_bytes()).await.is_err() {
            return;
        }
        let _ = writer.flush().await;
        let mut written = 0usize;
        while written < total_len {
            let len = chunk_size.min(total_len - written);
            tokio::select! {
                () = stop_clone.notified() => break,
                res = writer.write_all(&chunk[..len]) => {
                    if res.is_err() {
                        break;
                    }
                    if writer.flush().await.is_err() {
                        break;
                    }
                    written += len;
                    sent_clone.fetch_add(1, Ordering::Relaxed);
                }
            }
        }
    });

    let mut raw = Vec::new();
    let mut tmp = [0u8; 4096];
    let header_end = loop {
        let n = reader.read(&mut tmp).await.expect("read h1 response");
        assert!(n > 0, "unexpected EOF before HTTP/1.1 response headers");
        raw.extend_from_slice(&tmp[..n]);
        if let Some(pos) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
            break pos;
        }
    };
    let header_text = std::str::from_utf8(&raw[..header_end]).expect("utf8 headers");
    let mut lines = header_text.split("\r\n");
    let status_line = lines.next().expect("status line");
    let status_code: u16 = status_line
        .split_whitespace()
        .nth(1)
        .expect("status code token")
        .parse()
        .expect("numeric status code");
    let content_length = lines.find_map(|line| {
        let (k, v) = line.split_once(':')?;
        k.eq_ignore_ascii_case("content-length")
            .then(|| v.trim().parse::<usize>().expect("content-length"))
    });
    let body_start = header_end + 4;
    if let Some(expected_len) = content_length {
        while raw.len() < body_start + expected_len {
            let n = reader.read(&mut tmp).await.expect("read h1 body");
            assert!(n > 0, "unexpected EOF before full response body");
            raw.extend_from_slice(&tmp[..n]);
        }
        stop.notify_one();
        let _ = writer_task.await;
        return (
            StatusCode::from_u16(status_code).expect("valid status"),
            Bytes::copy_from_slice(&raw[body_start..body_start + expected_len]),
            chunks_sent.load(Ordering::Relaxed),
        );
    }
    raw.truncate(body_start);
    stop.notify_one();
    let _ = writer_task.await;
    (
        StatusCode::from_u16(status_code).expect("valid status"),
        Bytes::new(),
        chunks_sent.load(Ordering::Relaxed),
    )
}

// ---------------------------------------------------------------------------
// 1. SAX last-key-wins deduplication, lossless numbers, and 0x01 fast-path
// ---------------------------------------------------------------------------

#[test]
fn sax_dedup_last_key_wins_nested_escaped_arrays_wide_and_raw_numbers() {
    let mut pool = DocArenaPool::new();

    // Root duplicate keys with type change.
    let root_dup = br#"{"a":"first","b":10,"a":123,"a":true}"#;
    let doc = parse_document_dedup(root_dup, &mut pool).expect("root dup");
    assert_eq!(doc.root.len(), 2);
    assert_eq!(doc.root.get("a"), Some(&ArenaValue::Bool(true)));
    assert_eq!(
        doc.root
            .get("b")
            .and_then(ArenaValue::as_number)
            .and_then(|n| n.as_u64()),
        Some(10)
    );
    assert_eq!(
        doc.codec_path,
        SourceCodecPath::ReencodeRequired {
            duplicate_overrides: 2
        }
    );
    drop(doc);

    // Nested duplicate key + duplicate object key replaces without merging.
    let nested_dup =
        br#"{"geo":{"a":1,"keep":true},"geo":{"city":"old","city":"Seattle"},"arr":[{"k":1,"k":2}]}"#;
    let doc = parse_document_dedup(nested_dup, &mut pool).expect("nested dup");
    assert_eq!(doc.root.len(), 2);
    let geo = doc
        .root
        .get("geo")
        .and_then(ArenaValue::as_object)
        .expect("geo");
    assert_eq!(geo.len(), 1);
    assert!(
        geo.get("a").is_none(),
        "must NOT merge overwritten nested object"
    );
    assert!(
        geo.get("keep").is_none(),
        "must NOT merge overwritten nested object"
    );
    assert_eq!(
        geo.get("city").and_then(ArenaValue::as_str),
        Some("Seattle")
    );
    let arr = doc
        .root
        .get("arr")
        .and_then(ArenaValue::as_array)
        .expect("arr");
    let first = arr[0].as_object().expect("first object");
    assert_eq!(
        first
            .get("k")
            .and_then(ArenaValue::as_number)
            .and_then(|n| n.as_u64()),
        Some(2)
    );
    assert_eq!(
        doc.codec_path,
        SourceCodecPath::ReencodeRequired {
            duplicate_overrides: 3
        }
    );
    drop(doc);

    // Escaped key collides with unescaped key.
    let escaped = br#"{"st\u0061tus":200,"status":404}"#;
    let doc = parse_document_dedup(escaped, &mut pool).expect("escaped key");
    assert_eq!(doc.root.len(), 1);
    assert_eq!(
        doc.root
            .get("status")
            .and_then(ArenaValue::as_number)
            .and_then(|n| n.as_u64()),
        Some(404)
    );
    assert_eq!(doc.duplicate_overrides, 1);
    drop(doc);

    // Wide object (> 16 fields) upgrades to HashTable cleanly and overwrites early/mid/late keys.
    let mut wide = String::from("{");
    for i in 0..48 {
        if i > 0 {
            wide.push(',');
        }
        let _ = write!(wide, "\"f_{i:02}\":{i}");
    }
    wide.push_str(",\"f_00\":900,\"f_23\":923,\"f_47\":947}");
    let doc = parse_document_dedup(wide.as_bytes(), &mut pool).expect("wide object");
    assert_eq!(doc.root.len(), 48);
    assert_eq!(doc.duplicate_overrides, 3);
    assert_eq!(
        doc.root
            .get("f_00")
            .and_then(ArenaValue::as_number)
            .and_then(|n| n.as_u64()),
        Some(900)
    );
    assert_eq!(
        doc.root
            .get("f_23")
            .and_then(ArenaValue::as_number)
            .and_then(|n| n.as_u64()),
        Some(923)
    );
    assert_eq!(
        doc.root
            .get("f_47")
            .and_then(ArenaValue::as_number)
            .and_then(|n| n.as_u64()),
        Some(947)
    );
    drop(doc);

    // Reusing the same pool for a clean document with lossless numbers yields zero-reencode 0x01.
    let clean_raw = br#"  {"u":18446744073709551615,"i":-9223372036854775808,"max_i":9223372036854775807,"p":12.34567890123456789012345}  "#;
    let doc = parse_document_dedup(clean_raw, &mut pool).expect("clean lossless doc");
    assert_eq!(doc.duplicate_overrides, 0);
    assert_eq!(doc.source_range, 2..clean_raw.len() - 2);
    match doc.codec_path {
        SourceCodecPath::RawUtf8ZeroReencode { codec, bytes } => {
            assert_eq!(codec, SOURCE_CODEC_RAW_UTF8);
            assert_eq!(codec, 0x01);
            assert_eq!(bytes, &clean_raw[doc.source_range.clone()]);
            assert!(std::ptr::eq(bytes, &clean_raw[doc.source_range.clone()]));
        }
        other => panic!("expected RawUtf8ZeroReencode, got {other:?}"),
    }
    let u = doc
        .root
        .get("u")
        .and_then(ArenaValue::as_number)
        .expect("u");
    assert_eq!(u.as_raw_str(), "18446744073709551615");
    assert_eq!(u.as_u64(), Some(u64::MAX));
    assert_eq!(
        u.to_raw_number().expect("RawNumber").as_str(),
        "18446744073709551615"
    );

    let i = doc
        .root
        .get("i")
        .and_then(ArenaValue::as_number)
        .expect("i");
    assert_eq!(i.as_raw_str(), "-9223372036854775808");
    assert_eq!(i.as_i64(), Some(i64::MIN));

    let max_i = doc
        .root
        .get("max_i")
        .and_then(ArenaValue::as_number)
        .expect("max_i");
    assert_eq!(max_i.as_i64(), Some(i64::MAX));

    let p = doc
        .root
        .get("p")
        .and_then(ArenaValue::as_number)
        .expect("p");
    assert_eq!(p.as_raw_str(), "12.34567890123456789012345");
    assert_eq!(
        p.to_raw_number().expect("RawNumber").as_str(),
        "12.34567890123456789012345"
    );
    drop(doc);

    // Verify NDJSON bulk streaming yields exact ops and codec paths.
    let bulk = concat!(
        "{\"index\":{\"_index\":\"logs\",\"_id\":\"1\"}}\n",
        "{\"msg\":\"clean\"}\n",
        "{\"delete\":{\"_index\":\"logs\",\"_id\":\"2\"}}\n",
        "{\"create\":{\"_index\":\"logs\",\"_id\":\"3\"}}\n",
        "{\"x\":1,\"x\":2}\n"
    )
    .as_bytes();
    let mut ops = Vec::new();
    let stats = parse_bulk_ndjson_stream(bulk, &mut pool, |meta, doc| {
        ops.push((meta.op, doc.is_some()));
        Ok(())
    })
    .expect("bulk stream");
    assert_eq!(
        ops,
        vec![
            (BulkOp::Index, true),
            (BulkOp::Delete, false),
            (BulkOp::Create, true)
        ]
    );
    assert_eq!(stats.docs_raw_source_eligible, 1);
    assert_eq!(stats.docs_with_duplicates, 1);
    assert_eq!(stats.duplicate_key_overrides, 1);
}

// ---------------------------------------------------------------------------
// 2. Real loopback TCP HTTP/1.1 + HTTP/2 (h2c) dispatch & graceful shutdown
// ---------------------------------------------------------------------------

#[tokio::test]
async fn http1_and_http2_h2c_route_dispatch_on_same_socket() {
    let breakers = test_breakers_exact(1024 * 1024, 1024 * 1024);
    let handler = Arc::new(EchoRouteHandler::new());
    let server = start_server(1024 * 1024, breakers.clone(), Arc::clone(&handler)).await;
    let addr = server.local_addr();

    // HTTP/1.1 GET /
    let (status, headers, body) = send_h1(
        addr,
        Request::builder()
            .method(Method::GET)
            .uri("/")
            .header("host", "localhost")
            .body(FullBytesBody::empty())
            .expect("req"),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        headers.get(CONTENT_TYPE).and_then(|v| v.to_str().ok()),
        Some("application/json; charset=UTF-8")
    );
    let json: serde_json::Value = serde_json::from_slice(&body).expect("json");
    assert_eq!(json["template"], "/");
    assert_eq!(json["version"], "HTTP/1.1");
    assert_eq!(breakers.estimated_bytes(BreakerKind::InFlightRequests), 0);
    assert_eq!(breakers.estimated_bytes(BreakerKind::Parent), 0);

    // HTTP/1.1 PUT with percent-encoded '%2F' doc ID
    let put_body = br#"{"hello":"world"}"#;
    let (status, _, body) = send_h1(
        addr,
        Request::builder()
            .method(Method::PUT)
            .uri("/logs-2026/_doc/folder%2Fdoc1")
            .header("host", "localhost")
            .header(CONTENT_LENGTH, put_body.len())
            .header(CONTENT_TYPE, HeaderValue::from_static("application/json"))
            .body(FullBytesBody::from_static(put_body))
            .expect("req"),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let json: serde_json::Value = serde_json::from_slice(&body).expect("json");
    assert_eq!(json["template"], "/{index}/_doc/{id}");
    assert_eq!(json["params"]["index"], "logs-2026");
    assert_eq!(json["params"]["id"], "folder/doc1");
    assert_eq!(json["reserved_bytes"], put_body.len() as u64);
    assert_eq!(breakers.estimated_bytes(BreakerKind::InFlightRequests), 0);

    // HTTP/1.1 405 with Allow header
    let (status, headers, body) = send_h1(
        addr,
        Request::builder()
            .method(Method::DELETE)
            .uri("/_search")
            .header("host", "localhost")
            .body(FullBytesBody::empty())
            .expect("req"),
    )
    .await;
    assert_eq!(status, StatusCode::METHOD_NOT_ALLOWED);
    let allow = headers
        .get(ALLOW)
        .and_then(|v| v.to_str().ok())
        .expect("Allow header");
    assert!(
        allow.contains("GET") && allow.contains("POST"),
        "Allow={allow}"
    );
    let err_json: serde_json::Value = serde_json::from_slice(&body).expect("405 json");
    assert_eq!(err_json["status"], 405);
    let err_msg = err_json["error"].as_str().expect("error string");
    assert!(
        err_msg.contains("Incorrect HTTP method")
            && err_msg.contains("/_search")
            && err_msg.contains("DELETE"),
        "error={err_msg}"
    );

    // HTTP/1.1 400 (OpenSearch 3.10.1 treats unrecognized `_`-prefixed root path as invalid index name)
    let (status, _, body) = send_h1(
        addr,
        Request::builder()
            .method(Method::GET)
            .uri("/_does_not_exist")
            .header("host", "localhost")
            .body(FullBytesBody::empty())
            .expect("req"),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let env: OpenSearchErrorEnvelope = serde_json::from_slice(&body).expect("envelope");
    assert_eq!(env.status, 400);
    assert_eq!(env.error.error_type, "invalid_index_name_exception");

    // HTTP/2 (h2c prior knowledge) POST /_bulk on the exact same socket
    let bulk_payload = concat!(
        "{\"index\":{\"_index\":\"logs\",\"_id\":\"1\"}}\n",
        "{\"k\":\"v1\",\"k\":\"v2\"}\n"
    )
    .as_bytes();
    let (status, _, h2_ver, body) = send_h2(
        addr,
        Request::builder()
            .method(Method::POST)
            .uri("/_bulk")
            .header(CONTENT_LENGTH, bulk_payload.len())
            .header(
                CONTENT_TYPE,
                HeaderValue::from_static("application/x-ndjson"),
            )
            .body(FullBytesBody::from_static(bulk_payload))
            .expect("h2 req"),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(h2_ver, Version::HTTP_2);
    let json: serde_json::Value = serde_json::from_slice(&body).expect("json");
    assert_eq!(json["template"], "/_bulk");
    assert_eq!(json["version"], "HTTP/2.0");
    assert_eq!(json["bulk_docs"], 1);
    assert_eq!(json["bulk_overrides"], 1);
    assert_eq!(json["reserved_bytes"], bulk_payload.len() as u64);

    // HTTP/2 POST /{index}/_search
    let (status, _, h2_ver, body) = send_h2(
        addr,
        Request::builder()
            .method(Method::POST)
            .uri("/logs-2026/_search")
            .header(CONTENT_TYPE, HeaderValue::from_static("application/json"))
            .body(FullBytesBody::from_static(br#"{"query":{"match_all":{}}}"#))
            .expect("h2 req"),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(h2_ver, Version::HTTP_2);
    let json: serde_json::Value = serde_json::from_slice(&body).expect("json");
    assert_eq!(json["template"], "/{index}/_search");
    assert_eq!(json["params"]["index"], "logs-2026");

    server.shutdown_and_wait().await.expect("clean shutdown");
    assert_eq!(breakers.estimated_bytes(BreakerKind::InFlightRequests), 0);
    assert_eq!(breakers.estimated_bytes(BreakerKind::Parent), 0);
}

#[tokio::test]
async fn graceful_shutdown_drains_in_flight_request() {
    let breakers = test_breakers_exact(1024 * 1024, 1024 * 1024);
    let started = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    let handler = Arc::new(EchoRouteHandler {
        last_reserved: AtomicU64::new(0),
        slow_notify: Some(Arc::clone(&release)),
        slow_started: Some(Arc::clone(&started)),
    });
    let server = start_server(1024 * 1024, breakers.clone(), handler).await;
    let addr = server.local_addr();
    let shutdown = server.shutdown_handle();

    let client_task = tokio::spawn(async move {
        send_h1(
            addr,
            Request::builder()
                .method(Method::GET)
                .uri("/_cluster/health")
                .header("host", "localhost")
                .body(FullBytesBody::empty())
                .expect("req"),
        )
        .await
    });

    started.notified().await;
    shutdown.shutdown();

    // Release the in-flight handler after shutdown has been signaled; it must still complete.
    release.notify_one();
    let (status, _, _) = client_task.await.expect("client task");
    assert_eq!(status, StatusCode::OK);

    server.shutdown_and_wait().await.expect("shutdown wait");
    assert_eq!(breakers.estimated_bytes(BreakerKind::InFlightRequests), 0);
}

// ---------------------------------------------------------------------------
// 3. Oversized payload (413) via Content-Length and streaming without buffering
// ---------------------------------------------------------------------------

#[tokio::test]
async fn oversized_content_length_and_streaming_body_return_413_early() {
    let limit = 16 * 1024u64;
    let breakers = test_breakers_exact(16 * 1024 * 1024, 16 * 1024 * 1024);
    let handler = Arc::new(EchoRouteHandler::new());
    let server = start_server(limit, breakers.clone(), handler).await;
    let addr = server.local_addr();

    // 3a. HTTP/1.1 Content-Length > max_content_length rejects immediately with 413
    // without polling or sending a single body byte.
    let (tx, rx) = mpsc::channel(1);
    let (status, _, body) = send_h1(
        addr,
        Request::builder()
            .method(Method::POST)
            .uri("/_bulk")
            .header("host", "localhost")
            .header(CONTENT_LENGTH, 8 * 1024 * 1024)
            .body(ChannelBody { rx })
            .expect("req"),
    )
    .await;
    assert!(
        tx.is_closed(),
        "client request stream must be closed after 413 rejection"
    );
    assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE);
    let env: OpenSearchErrorEnvelope = serde_json::from_slice(&body).expect("413 envelope");
    assert_eq!(env.status, 413);
    assert_eq!(env.error.error_type, "too_long_frame_exception");
    assert_eq!(breakers.estimated_bytes(BreakerKind::InFlightRequests), 0);
    assert_eq!(breakers.estimated_bytes(BreakerKind::Parent), 0);

    // 3b. HTTP/1.1 chunked streaming body exceeding limit stops early with 413.
    let (status, body, h1_sent) =
        send_h1_chunked_early_reject(addr, "/_bulk", b'b', 32 * 1024, 2).await;
    assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE);
    let env: OpenSearchErrorEnvelope = serde_json::from_slice(&body).expect("413 envelope");
    assert_eq!(env.status, 413);
    assert_eq!(env.error.error_type, "too_long_frame_exception");
    let _ = h1_sent;
    assert_eq!(breakers.estimated_bytes(BreakerKind::InFlightRequests), 0);
    assert_eq!(breakers.estimated_bytes(BreakerKind::Parent), 0);

    // 3c. HTTP/2 streaming body exceeding limit stops early with 413 (no Connection header).
    let (tx, rx) = mpsc::channel(1);
    // Just enough chunks to exceed the limit, then the body stays open: the answer can only
    // come from an early rejection.
    let h2_producer = tokio::spawn(async move {
        for _ in 0..2 {
            if tx.send(Bytes::from(vec![b'c'; 32 * 1024])).await.is_err() {
                return;
            }
        }
        tx.closed().await;
    });
    let (status, headers, h2_ver, body) = send_h2(
        addr,
        Request::builder()
            .method(Method::POST)
            .uri("/_bulk")
            .body(ChannelBody { rx })
            .expect("req"),
    )
    .await;
    let _ = h2_producer.await;
    assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE);
    assert_eq!(h2_ver, Version::HTTP_2);
    assert!(
        headers.get(hyper::header::CONNECTION).is_none(),
        "RFC 9113 forbids Connection header on HTTP/2 responses"
    );
    let env: OpenSearchErrorEnvelope = serde_json::from_slice(&body).expect("413 envelope");
    assert_eq!(env.status, 413);
    assert_eq!(env.error.error_type, "too_long_frame_exception");

    server.shutdown_and_wait().await.expect("clean shutdown");
    assert_eq!(breakers.estimated_bytes(BreakerKind::InFlightRequests), 0);
    assert_eq!(breakers.estimated_bytes(BreakerKind::Parent), 0);
}

// ---------------------------------------------------------------------------
// 4. CircuitBreakerRegistry in_flight_requests and parent trips (429)
// ---------------------------------------------------------------------------

/// A client may shut down its write side right after sending a complete request and keep
/// waiting for the answer. The server must still deliver the response instead of dropping the
/// connection when it sees the end of the request stream.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn response_is_delivered_after_client_half_closes_its_write_side() {
    let started = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    let handler = Arc::new(EchoRouteHandler {
        last_reserved: AtomicU64::new(0),
        slow_notify: Some(Arc::clone(&release)),
        slow_started: Some(Arc::clone(&started)),
    });
    let server = start_server(
        10 * 1024 * 1024,
        test_breakers_exact(64 * 1024 * 1024, 16 * 1024 * 1024),
        handler,
    )
    .await;
    let addr = server.local_addr();

    let mut stream = TcpStream::connect(addr).await.expect("connect");
    stream
        .write_all(b"GET /_cluster/health HTTP/1.1\r\nHost: localhost\r\n\r\n")
        .await
        .expect("write request");
    stream.shutdown().await.expect("half close");
    tokio::time::timeout(Duration::from_secs(30), started.notified())
        .await
        .expect("handler started");
    release.notify_one();

    let mut raw = Vec::new();
    tokio::time::timeout(Duration::from_secs(30), stream.read_to_end(&mut raw))
        .await
        .expect("response within 30s")
        .expect("read response");
    let text = String::from_utf8_lossy(&raw);
    assert!(
        text.starts_with("HTTP/1.1 200"),
        "response lost after client half-close: {text:?}"
    );
    server.shutdown_and_wait().await.expect("shutdown");
}

#[tokio::test]
async fn circuit_breaker_in_flight_and_parent_trips_return_429_and_leak_zero() {
    // 4a. in_flight_requests trip (both Content-Length pre-check and incremental streaming).
    let breakers = test_breakers_exact(1024 * 1024, 16 * 1024);
    let handler = Arc::new(EchoRouteHandler::new());
    let server = start_server(10 * 1024 * 1024, breakers.clone(), handler).await;
    let addr = server.local_addr();

    // Declared Content-Length is NOT pre-reserved: breaker bytes are accounted incrementally
    // as body chunks arrive, tripping on the third 8 KiB chunk (total 24 KiB > 16 KiB limit).
    let (status, body, _sent) =
        send_h1_content_length_early_reject(addr, "/_bulk", b'x', 8 * 1024, 64 * 1024).await;
    assert_eq!(status, StatusCode::TOO_MANY_REQUESTS);
    let env: OpenSearchErrorEnvelope = serde_json::from_slice(&body).expect("429 envelope");
    assert_eq!(env.status, 429);
    assert_eq!(env.error.error_type, "circuit_breaking_exception");
    assert!(
        env.error.bytes_wanted.unwrap_or(0) > 16 * 1024,
        "bytes_wanted={:?}",
        env.error.bytes_wanted
    );
    assert_eq!(env.error.bytes_limit, Some(16 * 1024));
    assert_eq!(env.error.durability.as_deref(), Some("TRANSIENT"));
    assert_eq!(breakers.estimated_bytes(BreakerKind::InFlightRequests), 0);
    assert_eq!(breakers.estimated_bytes(BreakerKind::Parent), 0);

    // Chunked HTTP/1.1 streaming trip releases prior chunk reservation immediately.
    let (status, body, stream_sent) =
        send_h1_chunked_early_reject(addr, "/_bulk", b'y', 8 * 1024, 4).await;
    assert_eq!(status, StatusCode::TOO_MANY_REQUESTS);
    let env: OpenSearchErrorEnvelope = serde_json::from_slice(&body).expect("429 envelope");
    assert_eq!(env.status, 429);
    assert_eq!(env.error.error_type, "circuit_breaking_exception");
    assert_eq!(env.error.bytes_limit, Some(16 * 1024));
    assert!(env.error.bytes_wanted.unwrap_or(0) > 16 * 1024);
    assert_eq!(env.error.durability.as_deref(), Some("TRANSIENT"));
    let _ = stream_sent;
    assert_eq!(breakers.estimated_bytes(BreakerKind::InFlightRequests), 0);
    assert_eq!(breakers.estimated_bytes(BreakerKind::Parent), 0);

    // HTTP/2 streaming trip returns 429 without Connection header and leaks zero bytes.
    let (tx, rx) = mpsc::channel(1);
    let h2_producer = tokio::spawn(async move {
        for _ in 0..4 {
            if tx.send(Bytes::from(vec![b'z'; 8 * 1024])).await.is_err() {
                return;
            }
        }
        tx.closed().await;
    });
    let (status, headers, h2_ver, body) = send_h2(
        addr,
        Request::builder()
            .method(Method::POST)
            .uri("/_bulk")
            .body(ChannelBody { rx })
            .expect("req"),
    )
    .await;
    let _ = h2_producer.await;
    assert_eq!(status, StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(h2_ver, Version::HTTP_2);
    assert!(headers.get(hyper::header::CONNECTION).is_none());
    let env: OpenSearchErrorEnvelope = serde_json::from_slice(&body).expect("429 envelope");
    assert_eq!(env.status, 429);
    assert_eq!(env.error.error_type, "circuit_breaking_exception");
    assert_eq!(env.error.durability.as_deref(), Some("TRANSIENT"));
    assert_eq!(breakers.estimated_bytes(BreakerKind::InFlightRequests), 0);
    assert_eq!(breakers.estimated_bytes(BreakerKind::Parent), 0);

    // Aborted client connection mid-stream releases incremental reservation.
    let (tx, rx) = mpsc::channel(4);
    let abort_breakers = breakers.clone();
    let abort_client = tokio::spawn(async move {
        let stream = TcpStream::connect(addr).await.expect("connect abort");
        let (mut sender, conn) = hyper::client::conn::http1::handshake(TokioIo::new(stream))
            .await
            .expect("handshake");
        let conn_task = tokio::spawn(async move {
            let _ = conn.await;
        });
        let req = Request::builder()
            .method(Method::POST)
            .uri("/_bulk")
            .header("host", "localhost")
            .body(ChannelBody { rx })
            .expect("req");
        let _fut = tokio::spawn(async move {
            let _ = sender.send_request(req).await;
        });
        let _ = tx.send(Bytes::from(vec![b'q'; 4096])).await;
        // Abort only once the server holds the reservation for the first chunk.
        tokio::time::timeout(Duration::from_secs(60), async {
            while abort_breakers.estimated_bytes(BreakerKind::InFlightRequests) == 0 {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .expect("server must reserve the first chunk");
        conn_task.abort();
        drop(tx);
    });
    abort_client.await.expect("abort client");
    tokio::time::timeout(Duration::from_secs(60), async {
        while breakers.estimated_bytes(BreakerKind::InFlightRequests) > 0
            || breakers.estimated_bytes(BreakerKind::Parent) > 0
        {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("aborted request reservation must release to 0");

    server.shutdown_and_wait().await.expect("clean shutdown");

    // 4b. Parent breaker trip while plenty of in_flight_requests headroom remains.
    let parent_breakers = test_breakers_exact(32 * 1024, 64 * 1024);
    let held_request = parent_breakers
        .reserve(BreakerKind::Request, 24 * 1024)
        .expect("reserve request");
    let parent_server = start_server(
        10 * 1024 * 1024,
        parent_breakers.clone(),
        Arc::new(EchoRouteHandler::new()),
    )
    .await;
    let paddr = parent_server.local_addr();

    // Content-Length 16 KiB fits in_flight_requests (64 KiB) but incremental 8 KiB chunks push
    // parent to 40 KiB > 32 KiB on the second chunk.
    let (status, body, _) =
        send_h1_content_length_early_reject(paddr, "/_bulk", b'p', 8 * 1024, 16 * 1024).await;
    assert_eq!(status, StatusCode::TOO_MANY_REQUESTS);
    let env: OpenSearchErrorEnvelope = serde_json::from_slice(&body).expect("parent 429");
    assert_eq!(env.status, 429);
    assert_eq!(env.error.error_type, "circuit_breaking_exception");
    assert!(
        env.error.reason.contains("[parent]"),
        "reason={}",
        env.error.reason
    );
    assert_eq!(env.error.bytes_wanted, Some(40 * 1024));
    assert_eq!(env.error.bytes_limit, Some(32 * 1024));
    assert_eq!(env.error.durability.as_deref(), Some("TRANSIENT"));
    assert_eq!(
        parent_breakers.estimated_bytes(BreakerKind::InFlightRequests),
        0
    );
    assert_eq!(
        parent_breakers.estimated_bytes(BreakerKind::Parent),
        24 * 1024
    );

    // Chunked streaming trip against parent breaker also rolls back in_flight_requests cleanly.
    let (status, body, parent_sent) =
        send_h1_chunked_early_reject(paddr, "/_bulk", b'p', 4 * 1024, 4).await;
    assert_eq!(status, StatusCode::TOO_MANY_REQUESTS);
    let _ = parent_sent;
    let env: OpenSearchErrorEnvelope = serde_json::from_slice(&body).expect("parent chunked 429");
    assert!(
        env.error.reason.contains("[parent]"),
        "reason={}",
        env.error.reason
    );
    assert_eq!(env.error.durability.as_deref(), Some("TRANSIENT"));
    assert_eq!(
        parent_breakers.estimated_bytes(BreakerKind::InFlightRequests),
        0
    );
    assert_eq!(
        parent_breakers.estimated_bytes(BreakerKind::Parent),
        24 * 1024
    );

    parent_server
        .shutdown_and_wait()
        .await
        .expect("parent shutdown");
    drop(held_request);
    assert_eq!(
        parent_breakers.estimated_bytes(BreakerKind::InFlightRequests),
        0
    );
    assert_eq!(parent_breakers.estimated_bytes(BreakerKind::Parent), 0);
}

#[tokio::test]
async fn default_batched_breaker_releases_to_zero_after_flush() {
    let breakers = CircuitBreakerRegistry::from_limits(BreakerLimits {
        parent: 1024 * 1024,
        request: 512 * 1024,
        in_flight_requests: 512 * 1024,
        fielddata: 512 * 1024,
        knn: 512 * 1024,
        script: 512 * 1024,
    });
    let server = start_server(
        1024 * 1024,
        breakers.clone(),
        Arc::new(EchoRouteHandler::new()),
    )
    .await;
    let addr = server.local_addr();

    let payload = br#"{"query":{"match_all":{}}}"#;
    let (status, _, _) = send_h1(
        addr,
        Request::builder()
            .method(Method::POST)
            .uri("/logs/_search")
            .header("host", "localhost")
            .header(CONTENT_LENGTH, payload.len())
            .header(CONTENT_TYPE, HeaderValue::from_static("application/json"))
            .body(FullBytesBody::from_static(payload))
            .expect("req"),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    server.shutdown_and_wait().await.expect("shutdown");
    breakers.flush_all_cached_credits();
    assert_eq!(breakers.estimated_bytes(BreakerKind::InFlightRequests), 0);
    assert_eq!(breakers.estimated_bytes(BreakerKind::Parent), 0);
}
#[tokio::test]
async fn slow_body_read_times_out_with_408() {
    let config = loopback_config(1024 * 1024).with_body_read_timeout(Duration::from_millis(100));
    let server = QuorixHttpServer::bind(config, test_breakers_exact(1024 * 1024, 1024 * 1024))
        .await
        .expect("bind server");
    let handle = server.start(Arc::new(EchoRouteHandler::new()));
    let addr = handle.local_addr();

    let mut stream = TcpStream::connect(addr).await.expect("connect raw");
    let head = "POST /_bulk HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/x-ndjson\r\nContent-Length: 100\r\n\r\n";
    stream.write_all(head.as_bytes()).await.expect("write head");
    stream.flush().await.expect("flush");

    let mut raw = Vec::new();
    tokio::time::timeout(Duration::from_secs(30), stream.read_to_end(&mut raw))
        .await
        .expect("server must enforce body timeout")
        .expect("read 408 response");
    let text = String::from_utf8_lossy(&raw);
    assert!(
        text.starts_with("HTTP/1.1 408"),
        "expected 408 Request Timeout, got: {text}"
    );
    assert!(text.contains("request_timeout_exception"), "{text}");

    handle.shutdown_and_wait().await.expect("shutdown");
}
