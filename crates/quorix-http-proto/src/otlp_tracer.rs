//! W3C `traceparent` <-> 25-byte Trace TLV conversion and non-blocking OTLP/HTTP JSON trace
//! exporter.
//!
//! Matches the exact 25-byte W3C Trace Context TLV wire layout used by `quorix-transport`
//! (`trace_id[16] + span_id[8] + trace_flags[1]`) without introducing a crate dependency cycle.

use std::fmt::Write as _;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use hyper::header::{HeaderMap, HeaderValue};
use quorix_common::{QuorixError, QuorixResult};
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio::sync::{mpsc, oneshot};

/// Exact byte length of the W3C Trace Context TLV (`16 + 8 + 1`).
pub const W3C_TRACE_TLV_LEN: usize = 25;

/// HTTP header name for W3C Trace Context propagation.
pub const TRACEPARENT_HEADER: &str = "traceparent";

/// Default bounded span queue capacity for non-blocking hot-path recording.
pub const DEFAULT_OTLP_QUEUE_CAPACITY: usize = 4096;

/// Default batch size flushed per OTLP/HTTP `POST /v1/traces` request.
pub const DEFAULT_OTLP_BATCH_SIZE: usize = 64;

/// Default flush interval for the background OTLP batch exporter.
pub const DEFAULT_OTLP_FLUSH_INTERVAL: Duration = Duration::from_millis(200);

static ID_COUNTER: AtomicU64 = AtomicU64::new(1);

/// W3C Trace Context matching `quorix-transport`'s exact 25-byte TLV layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct W3cTraceTlv {
    /// 16-byte trace identifier.
    pub trace_id: [u8; 16],
    /// 8-byte span identifier.
    pub span_id: [u8; 8],
    /// W3C trace flags (bit 0 = `sampled`).
    pub trace_flags: u8,
}

impl W3cTraceTlv {
    /// Creates a new trace context TLV.
    #[must_use]
    pub const fn new(trace_id: [u8; 16], span_id: [u8; 8], trace_flags: u8) -> Self {
        Self {
            trace_id,
            span_id,
            trace_flags,
        }
    }

    /// Generates a fresh sampled root trace context.
    #[must_use]
    pub fn generate_root() -> Self {
        Self {
            trace_id: generate_trace_id(),
            span_id: generate_span_id(),
            trace_flags: 0x01,
        }
    }

    /// Derives a child context preserving `trace_id` and `trace_flags` with a fresh `span_id`.
    #[must_use]
    pub fn child(&self) -> Self {
        Self {
            trace_id: self.trace_id,
            span_id: generate_span_id(),
            trace_flags: self.trace_flags,
        }
    }

    /// Returns `true` when the W3C `sampled` bit (`0x01`) is set.
    #[must_use]
    pub const fn is_sampled(&self) -> bool {
        self.trace_flags & 0x01 != 0
    }

    /// Validates non-zero `trace_id` and `span_id` invariants.
    pub fn validate(&self) -> QuorixResult<()> {
        if self.trace_id == [0u8; 16] {
            return Err(QuorixError::Parsing {
                reason: "malformed W3C trace TLV: trace_id is all zero".to_owned(),
                line: None,
                col: None,
                caused_by: None,
            });
        }
        if self.span_id == [0u8; 8] {
            return Err(QuorixError::Parsing {
                reason: "malformed W3C trace TLV: span_id is all zero".to_owned(),
                line: None,
                col: None,
                caused_by: None,
            });
        }
        Ok(())
    }

    /// Encodes into the exact 25-byte TLV layout (`trace_id[16] + span_id[8] + trace_flags[1]`).
    #[must_use]
    pub fn to_tlv_bytes(&self) -> [u8; W3C_TRACE_TLV_LEN] {
        let mut out = [0u8; W3C_TRACE_TLV_LEN];
        out[..16].copy_from_slice(&self.trace_id);
        out[16..24].copy_from_slice(&self.span_id);
        out[24] = self.trace_flags;
        out
    }

    /// Decodes and validates a 25-byte W3C Trace TLV slice.
    pub fn from_tlv_bytes(bytes: &[u8]) -> QuorixResult<Self> {
        if bytes.len() < W3C_TRACE_TLV_LEN {
            return Err(QuorixError::Parsing {
                reason: format!(
                    "truncated W3C trace TLV: expected {W3C_TRACE_TLV_LEN} bytes, got {}",
                    bytes.len()
                ),
                line: None,
                col: None,
                caused_by: None,
            });
        }
        let mut trace_id = [0u8; 16];
        trace_id.copy_from_slice(&bytes[..16]);
        let mut span_id = [0u8; 8];
        span_id.copy_from_slice(&bytes[16..24]);
        let tlv = Self {
            trace_id,
            span_id,
            trace_flags: bytes[24],
        };
        tlv.validate()?;
        Ok(tlv)
    }

    /// Parses a W3C `traceparent` header value (`00-<32hex>-<16hex>-<2hex>`).
    #[must_use]
    pub fn parse_traceparent(raw: &str) -> Option<Self> {
        let trimmed = raw.trim();
        let mut parts = trimmed.split('-');
        let version = parts.next()?;
        let trace_hex = parts.next()?;
        let span_hex = parts.next()?;
        let flags_hex = parts.next()?;
        if parts.next().is_some() {
            return None;
        }
        if version != "00" || trace_hex.len() != 32 || span_hex.len() != 16 || flags_hex.len() != 2
        {
            return None;
        }
        let mut trace_id = [0u8; 16];
        decode_hex_lower_or_upper(trace_hex, &mut trace_id)?;
        let mut span_id = [0u8; 8];
        decode_hex_lower_or_upper(span_hex, &mut span_id)?;
        let mut flags = [0u8; 1];
        decode_hex_lower_or_upper(flags_hex, &mut flags)?;
        let tlv = Self {
            trace_id,
            span_id,
            trace_flags: flags[0],
        };
        tlv.validate().ok()?;
        Some(tlv)
    }

    /// Formats this trace context as a canonical lowercase W3C `traceparent` header value.
    #[must_use]
    pub fn to_traceparent(&self) -> String {
        format!(
            "00-{}-{}-{:02x}",
            encode_hex(&self.trace_id),
            encode_hex(&self.span_id),
            self.trace_flags
        )
    }
}

/// Extracts a valid [`W3cTraceTlv`] from HTTP request headers, if present.
#[must_use]
pub fn extract_traceparent(headers: &HeaderMap) -> Option<W3cTraceTlv> {
    headers
        .get(TRACEPARENT_HEADER)
        .and_then(|v| v.to_str().ok())
        .and_then(W3cTraceTlv::parse_traceparent)
}

/// Attaches a W3C `traceparent` header to an outgoing HTTP header map.
pub fn inject_traceparent(headers: &mut HeaderMap, trace: &W3cTraceTlv) {
    if let Ok(val) = HeaderValue::from_str(&trace.to_traceparent()) {
        headers.insert(
            hyper::header::HeaderName::from_static(TRACEPARENT_HEADER),
            val,
        );
    }
}

/// Generates a non-zero 128-bit trace ID using timestamp entropy and a monotonic counter.
#[must_use]
pub fn generate_trace_id() -> [u8; 16] {
    let nanos = current_time_unix_nano();
    let seq = ID_COUNTER.fetch_add(1, Ordering::Relaxed);
    let hi = splitmix64(nanos ^ seq.rotate_left(17) ^ 0x517c_c1b7_2722_0a95);
    let lo = splitmix64(seq ^ nanos.rotate_right(13) ^ 0x9e37_79b9_7f4a_7c15);
    let mut out = [0u8; 16];
    out[..8].copy_from_slice(&hi.to_be_bytes());
    out[8..].copy_from_slice(&lo.to_be_bytes());
    if out == [0u8; 16] {
        out[15] = 1;
    }
    out
}

/// Generates a non-zero 64-bit span ID using timestamp entropy and a monotonic counter.
#[must_use]
pub fn generate_span_id() -> [u8; 8] {
    let nanos = current_time_unix_nano();
    let seq = ID_COUNTER.fetch_add(1, Ordering::Relaxed);
    let mut v = splitmix64(seq ^ nanos.rotate_left(23) ^ 0xbf58_476d_1ce4_e5b9);
    if v == 0 {
        v = 1;
    }
    v.to_be_bytes()
}

/// Returns the current Unix epoch timestamp in nanoseconds.
#[must_use]
pub fn current_time_unix_nano() -> u64 {
    let dur = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    u64::try_from(dur.as_nanos()).unwrap_or(u64::MAX)
}

const fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Encodes arbitrary bytes as lowercase hexadecimal.
#[must_use]
pub fn encode_hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        let _ = write!(out, "{b:02x}");
    }
    out
}

fn decode_hex_lower_or_upper(input: &str, out: &mut [u8]) -> Option<()> {
    if input.len() != out.len() * 2 {
        return None;
    }
    let bytes = input.as_bytes();
    for (idx, dst) in out.iter_mut().enumerate() {
        let hi = hex_nibble(bytes[idx * 2])?;
        let lo = hex_nibble(bytes[idx * 2 + 1])?;
        *dst = (hi << 4) | lo;
    }
    Some(())
}

const fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

/// Structured OpenTelemetry span ready for OTLP/HTTP JSON export.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OtlpSpan {
    /// 128-bit W3C trace identifier.
    pub trace_id: [u8; 16],
    /// 64-bit span identifier.
    pub span_id: [u8; 8],
    /// Optional 64-bit parent span identifier.
    pub parent_span_id: Option<[u8; 8]>,
    /// Span operation name (e.g. `"HTTP GET /_search"`).
    pub name: String,
    /// OpenTelemetry SpanKind (`1` = INTERNAL, `2` = SERVER, `3` = CLIENT).
    pub kind: u8,
    /// Span start timestamp in Unix epoch nanoseconds.
    pub start_time_unix_nano: u64,
    /// Span end timestamp in Unix epoch nanoseconds.
    pub end_time_unix_nano: u64,
    /// String key/value attributes attached to the span.
    pub attributes: Vec<(String, String)>,
    /// OpenTelemetry StatusCode (`0` = UNSET, `1` = OK, `2` = ERROR).
    pub status_code: u8,
    /// Optional error/status message.
    pub status_message: Option<String>,
}

/// Encodes a batch of [`OtlpSpan`]s into the exact OpenTelemetry OTLP/HTTP JSON schema
/// (`resourceSpans -> scopeSpans -> spans`).
#[must_use]
pub fn encode_otlp_traces_json(service_name: &str, spans: &[OtlpSpan]) -> Vec<u8> {
    let encoded_spans: Vec<Value> = spans
        .iter()
        .map(|s| {
            let attrs: Vec<Value> = s
                .attributes
                .iter()
                .map(|(k, v)| {
                    json!({
                        "key": k,
                        "value": { "stringValue": v }
                    })
                })
                .collect();
            let mut status = json!({ "code": s.status_code });
            if let Some(msg) = &s.status_message
                && let Some(obj) = status.as_object_mut()
            {
                obj.insert("message".to_owned(), Value::String(msg.clone()));
            }
            let mut span_obj = json!({
                "traceId": encode_hex(&s.trace_id),
                "spanId": encode_hex(&s.span_id),
                "name": s.name,
                "kind": s.kind,
                "startTimeUnixNano": s.start_time_unix_nano.to_string(),
                "endTimeUnixNano": s.end_time_unix_nano.to_string(),
                "attributes": attrs,
                "status": status,
            });
            if let Some(parent) = s.parent_span_id
                && let Some(obj) = span_obj.as_object_mut()
            {
                obj.insert(
                    "parentSpanId".to_owned(),
                    Value::String(encode_hex(&parent)),
                );
            }
            span_obj
        })
        .collect();

    let payload = json!({
        "resourceSpans": [{
            "resource": {
                "attributes": [
                    {
                        "key": "service.name",
                        "value": { "stringValue": service_name }
                    }
                ]
            },
            "scopeSpans": [{
                "scope": {
                    "name": "quorix-http",
                    "version": env!("CARGO_PKG_VERSION")
                },
                "spans": encoded_spans
            }]
        }]
    });
    serde_json::to_vec(&payload).unwrap_or_default()
}

/// Parsed HTTP target endpoint for OTLP/HTTP trace export (`http://host:port/v1/traces`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OtlpEndpoint {
    /// Hostname or IP literal.
    pub host: String,
    /// TCP port number.
    pub port: u16,
    /// HTTP request path (defaults to `/v1/traces`).
    pub path: String,
}

impl OtlpEndpoint {
    /// Parses an `http://host:port[/path]` endpoint string.
    pub fn parse(raw: &str) -> QuorixResult<Self> {
        let trimmed = raw.trim();
        let rest = trimmed
            .strip_prefix("http://")
            .ok_or_else(|| QuorixError::IllegalArgument {
                reason: format!(
                    "unsupported OTLP endpoint scheme in [{trimmed}]; expected http://host:port[/v1/traces]"
                ),
            })?;
        let (host_port, path) = match rest.find('/') {
            Some(idx) => {
                let p = &rest[idx..];
                let normalized = if p == "/" || p.is_empty() {
                    "/v1/traces".to_owned()
                } else {
                    p.to_owned()
                };
                (&rest[..idx], normalized)
            }
            None => (rest, "/v1/traces".to_owned()),
        };
        let (host, port_str) =
            host_port
                .rsplit_once(':')
                .ok_or_else(|| QuorixError::IllegalArgument {
                    reason: format!("OTLP endpoint [{trimmed}] must include an explicit :port"),
                })?;
        let host_clean = host.trim_start_matches('[').trim_end_matches(']');
        if host_clean.is_empty() {
            return Err(QuorixError::IllegalArgument {
                reason: format!("OTLP endpoint [{trimmed}] has an empty host"),
            });
        }
        let port: u16 = port_str.parse().map_err(|_| QuorixError::IllegalArgument {
            reason: format!("invalid port [{port_str}] in OTLP endpoint [{trimmed}]"),
        })?;
        Ok(Self {
            host: host_clean.to_owned(),
            port,
            path,
        })
    }

    fn host_header(&self) -> String {
        if self.host.contains(':') {
            format!("[{}]:{}", self.host, self.port)
        } else {
            format!("{}:{}", self.host, self.port)
        }
    }
}

enum TracerMsg {
    Span(OtlpSpan),
    Flush(oneshot::Sender<()>),
}

/// Non-blocking bounded-batch OTLP/HTTP JSON trace exporter.
#[derive(Debug, Clone)]
pub struct OtlpTracer {
    tx: Option<mpsc::Sender<TracerMsg>>,
    stats: Arc<OtlpTracerStats>,
}

/// Export telemetry counters for [`OtlpTracer`].
#[derive(Debug, Default)]
pub struct OtlpTracerStats {
    /// Total spans accepted into the bounded queue.
    pub recorded_spans: AtomicU64,
    /// Total spans dropped because the queue was full.
    pub dropped_spans: AtomicU64,
    /// Total spans successfully delivered to the OTLP collector.
    pub exported_spans: AtomicU64,
    /// Total failed HTTP export attempts.
    pub export_failures: AtomicU64,
}

impl OtlpTracer {
    /// Creates a no-op tracer with zero background tasks or allocations.
    #[must_use]
    pub fn noop() -> Self {
        Self {
            tx: None,
            stats: Arc::new(OtlpTracerStats::default()),
        }
    }

    /// Starts a background OTLP/HTTP JSON batch exporter targeting `endpoint_url`.
    pub fn start(endpoint_url: &str, service_name: impl Into<String>) -> QuorixResult<Self> {
        let endpoint = OtlpEndpoint::parse(endpoint_url)?;
        let service_name = service_name.into();
        let (tx, rx) = mpsc::channel(DEFAULT_OTLP_QUEUE_CAPACITY);
        let stats = Arc::new(OtlpTracerStats::default());
        let bg_stats = Arc::clone(&stats);
        tokio::spawn(run_exporter_loop(
            endpoint,
            service_name,
            rx,
            bg_stats,
            DEFAULT_OTLP_BATCH_SIZE,
            DEFAULT_OTLP_FLUSH_INTERVAL,
        ));
        Ok(Self {
            tx: Some(tx),
            stats,
        })
    }

    /// Returns `true` when an OTLP export backend is configured.
    #[must_use]
    pub const fn is_enabled(&self) -> bool {
        self.tx.is_some()
    }

    /// Records a span without blocking the caller; drops silently if the queue is full.
    pub fn record_span(&self, span: OtlpSpan) {
        let Some(tx) = &self.tx else {
            return;
        };
        match tx.try_send(TracerMsg::Span(span)) {
            Ok(()) => {
                self.stats.recorded_spans.fetch_add(1, Ordering::Relaxed);
            }
            Err(_) => {
                self.stats.dropped_spans.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    /// Flushes all currently queued spans to the OTLP collector.
    pub async fn flush(&self) {
        let Some(tx) = &self.tx else {
            return;
        };
        let (done_tx, done_rx) = oneshot::channel();
        if tx.send(TracerMsg::Flush(done_tx)).await.is_ok() {
            let _ = done_rx.await;
        }
    }

    /// Returns live export statistics.
    #[must_use]
    pub const fn stats(&self) -> &Arc<OtlpTracerStats> {
        &self.stats
    }
}

async fn run_exporter_loop(
    endpoint: OtlpEndpoint,
    service_name: String,
    mut rx: mpsc::Receiver<TracerMsg>,
    stats: Arc<OtlpTracerStats>,
    max_batch: usize,
    flush_interval: Duration,
) {
    let mut batch: Vec<OtlpSpan> = Vec::with_capacity(max_batch);
    let mut ticker = tokio::time::interval(flush_interval);
    ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

    loop {
        tokio::select! {
            maybe_msg = rx.recv() => {
                match maybe_msg {
                    Some(TracerMsg::Span(span)) => {
                        batch.push(span);
                        if batch.len() >= max_batch {
                            flush_batch(&endpoint, &service_name, &mut batch, &stats).await;
                        }
                    }
                    Some(TracerMsg::Flush(ack)) => {
                        while let Ok(msg) = rx.try_recv() {
                            if let TracerMsg::Span(span) = msg {
                                batch.push(span);
                            }
                        }
                        if !batch.is_empty() {
                            flush_batch(&endpoint, &service_name, &mut batch, &stats).await;
                        }
                        let _ = ack.send(());
                    }
                    None => {
                        if !batch.is_empty() {
                            flush_batch(&endpoint, &service_name, &mut batch, &stats).await;
                        }
                        break;
                    }
                }
            }
            _ = ticker.tick() => {
                if !batch.is_empty() {
                    flush_batch(&endpoint, &service_name, &mut batch, &stats).await;
                }
            }
        }
    }
}

async fn flush_batch(
    endpoint: &OtlpEndpoint,
    service_name: &str,
    batch: &mut Vec<OtlpSpan>,
    stats: &OtlpTracerStats,
) {
    let count = batch.len() as u64;
    let body = encode_otlp_traces_json(service_name, batch);
    batch.clear();

    match post_otlp_http(endpoint, &body).await {
        Ok(()) => {
            stats.exported_spans.fetch_add(count, Ordering::Relaxed);
        }
        Err(_) => {
            stats.export_failures.fetch_add(1, Ordering::Relaxed);
        }
    }
}

async fn post_otlp_http(endpoint: &OtlpEndpoint, body: &[u8]) -> Result<(), ()> {
    let addr = format!("{}:{}", endpoint.host, endpoint.port);
    let mut stream = tokio::time::timeout(Duration::from_secs(2), TcpStream::connect(&addr))
        .await
        .map_err(|_| ())?
        .map_err(|_| ())?;
    let req_head = format!(
        "POST {} HTTP/1.1\r\nHost: {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        endpoint.path,
        endpoint.host_header(),
        body.len()
    );
    stream
        .write_all(req_head.as_bytes())
        .await
        .map_err(|_| ())?;
    stream.write_all(body).await.map_err(|_| ())?;
    stream.flush().await.map_err(|_| ())?;

    let mut resp_buf = [0u8; 256];
    let n = tokio::time::timeout(Duration::from_secs(2), stream.read(&mut resp_buf))
        .await
        .map_err(|_| ())?
        .map_err(|_| ())?;
    if n == 0 {
        return Err(());
    }
    let head = std::str::from_utf8(&resp_buf[..n]).unwrap_or("");
    let status_line = head.lines().next().unwrap_or("");
    if status_line.contains(" 200 ")
        || status_line.contains(" 202 ")
        || status_line.contains(" 204 ")
        || status_line.ends_with(" 200")
        || status_line.ends_with(" 202")
        || status_line.ends_with(" 204")
    {
        Ok(())
    } else {
        Err(())
    }
}
