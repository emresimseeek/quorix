//! Safe raw `hyper` 1.x HTTP/1.1 + HTTP/2 server with `PriorityDfaRouter` dispatch,
//! streaming bounded body reading, and `CircuitBreakerRegistry` admission control.

use std::convert::Infallible;
use std::error::Error;
use std::fmt;
use std::future::poll_fn;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::pin::{Pin, pin};
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::Duration;

use hyper::body::{Body, Bytes, Frame, Incoming, SizeHint};
use hyper::header::{
    ACCEPT_ENCODING, ALLOW, CONNECTION, CONTENT_ENCODING, CONTENT_LENGTH, CONTENT_TYPE, HeaderName,
    HeaderValue, ORIGIN,
};
use hyper::service::service_fn;
use hyper::{HeaderMap, Method, Request, Response, StatusCode, Uri, Version};
use hyper_util::rt::{TokioExecutor, TokioIo, TokioTimer};
use hyper_util::server::conn::auto;

use crate::request_target::SlashTarget;
use quorix_common::{
    BoxFuture, BreakerKind, CircuitBreakerRegistry, MemoryReservation, OpenSearchErrorBody,
    OpenSearchErrorEnvelope, QuorixError, QuorixResult, RootCause, SecurityContext,
};
use serde::Serialize;
use tokio::net::TcpListener;
use tokio::sync::{Semaphore, watch};
use tokio::task::{JoinHandle, JoinSet};

use crate::compression::{
    ContentEncoding, append_vary_header, compress_response_body, decompress_request_body,
    negotiate_response_encoding, parse_content_encoding,
};
use crate::filter_path::{FilterPath, format_json_pretty};
use crate::handshake::{
    NodeHandshakeInfo, QUORIX_CRATE_VERSION, QUORIX_VERSION_HEADER, RootInfoHandler,
};
use crate::params::{
    CorsConfig, GlobalQueryParams, SupportedContentType, X_OPAQUE_ID_HEADER, resolve_request_body,
};
use crate::router::{HttpMethod, MethodMask, PriorityDfaRouter, RouteDef, RouteError, RouteMatch};
use crate::xcontent::{
    XContentType, decode_stream_to_ndjson, decode_to_json, encode_from_json, has_accept_header,
    negotiate_response_content_type,
};

/// Default maximum HTTP request body size (`100 MiB`, matching OpenSearch `http.max_content_length`).
pub const DEFAULT_MAX_CONTENT_LENGTH: u64 = 100 * 1024 * 1024;

/// Default maximum number of concurrent active TCP connections.
pub const DEFAULT_MAX_CONCURRENT_CONNECTIONS: usize = 4096;

/// Default timeout for reading HTTP/1.1 request headers.
pub const DEFAULT_HEADER_READ_TIMEOUT: Duration = Duration::from_secs(30);

/// Default bounded timeout for reading the complete HTTP request body.
pub const DEFAULT_BODY_READ_TIMEOUT: Duration = Duration::from_secs(30);

/// Default bounded timeout for TLS handshake completion on accepted connections.
pub const DEFAULT_TLS_HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(10);

/// HTTP header stamped with the coordinator-verified `security_epoch` when
/// [`quorix_security::CoordinatorFreshnessGuard`] is enabled.
pub const QUORIX_SECURITY_EPOCH_HEADER: &str = "x-quorix-security-epoch";

const JSON_CONTENT_TYPE: &str = "application/json; charset=UTF-8";
const INITIAL_MULTI_FRAME_CAPACITY_CAP: usize = 64 * 1024;

/// Configuration for [`QuorixHttpServer`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HttpServerConfig {
    /// Local TCP socket address to bind (e.g., `127.0.0.1:9200` or `127.0.0.1:0`).
    pub bind_addr: SocketAddr,
    /// Hard maximum HTTP request body size in bytes (default `100 MiB`).
    pub max_content_length: u64,
    /// Maximum number of concurrent active connections accepted by the listener.
    pub max_concurrent_connections: usize,
    /// Timeout applied when reading HTTP/1.1 request headers.
    pub header_read_timeout: Duration,
    /// Bounded timeout applied when reading the full HTTP request body.
    pub body_read_timeout: Duration,
    /// Bounded timeout applied to TLS handshakes on accepted connections.
    pub tls_handshake_timeout: Duration,
    /// Global HTTP authentication/RBAC enforcement mode (default [`HttpSecurityMode::Disabled`]).
    pub security_mode: crate::security_gate::HttpSecurityMode,
    /// OpenSearch 3.10.1 (`Lucene 10.6.0`) root handshake metadata served on `GET /`.
    pub handshake: NodeHandshakeInfo,
    /// Server version emitted in the `X-Quorix-Version` header on every response.
    pub quorix_version: String,
    /// CORS configuration governing `OPTIONS` preflight and regular response headers.
    pub cors: CorsConfig,
}

impl Default for HttpServerConfig {
    fn default() -> Self {
        Self {
            bind_addr: SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 9200),
            max_content_length: DEFAULT_MAX_CONTENT_LENGTH,
            max_concurrent_connections: DEFAULT_MAX_CONCURRENT_CONNECTIONS,
            header_read_timeout: DEFAULT_HEADER_READ_TIMEOUT,
            body_read_timeout: DEFAULT_BODY_READ_TIMEOUT,
            tls_handshake_timeout: DEFAULT_TLS_HANDSHAKE_TIMEOUT,
            security_mode: crate::security_gate::HttpSecurityMode::Disabled,
            handshake: NodeHandshakeInfo::default(),
            quorix_version: QUORIX_CRATE_VERSION.to_owned(),
            cors: CorsConfig::disabled(),
        }
    }
}

impl HttpServerConfig {
    /// Overrides the bind socket address.
    #[must_use]
    pub const fn with_bind_addr(mut self, bind_addr: SocketAddr) -> Self {
        self.bind_addr = bind_addr;
        self
    }

    /// Overrides the maximum accepted request body size in bytes.
    #[must_use]
    pub const fn with_max_content_length(mut self, max_content_length: u64) -> Self {
        self.max_content_length = max_content_length;
        self
    }

    /// Overrides the maximum number of concurrent connections.
    #[must_use]
    pub const fn with_max_concurrent_connections(
        mut self,
        max_concurrent_connections: usize,
    ) -> Self {
        self.max_concurrent_connections = max_concurrent_connections;
        self
    }

    /// Overrides the HTTP/1.1 header read timeout.
    #[must_use]
    pub const fn with_header_read_timeout(mut self, header_read_timeout: Duration) -> Self {
        self.header_read_timeout = header_read_timeout;
        self
    }

    /// Overrides the bounded HTTP request body read timeout.
    #[must_use]
    pub const fn with_body_read_timeout(mut self, body_read_timeout: Duration) -> Self {
        self.body_read_timeout = body_read_timeout;
        self
    }

    /// Overrides the bounded TLS handshake timeout.
    #[must_use]
    pub const fn with_tls_handshake_timeout(mut self, tls_handshake_timeout: Duration) -> Self {
        self.tls_handshake_timeout = tls_handshake_timeout;
        self
    }

    /// Overrides the global HTTP authentication/RBAC enforcement mode.
    #[must_use]
    pub const fn with_security_mode(
        mut self,
        security_mode: crate::security_gate::HttpSecurityMode,
    ) -> Self {
        self.security_mode = security_mode;
        self
    }

    /// Overrides the root handshake metadata returned by `GET /`.
    #[must_use]
    pub fn with_handshake(mut self, handshake: NodeHandshakeInfo) -> Self {
        self.handshake = handshake;
        self
    }

    /// Overrides the version string emitted in `X-Quorix-Version`.
    #[must_use]
    pub fn with_quorix_version(mut self, quorix_version: impl Into<String>) -> Self {
        self.quorix_version = quorix_version.into();
        self
    }

    /// Overrides the server CORS policy.
    #[must_use]
    pub fn with_cors(mut self, cors: CorsConfig) -> Self {
        self.cors = cors;
        self
    }
}

/// Safe single-buffer [`Body`] implementation over [`Bytes`] (zero `http-body-util`).
#[derive(Debug, Clone, Default)]
pub struct FullBytesBody {
    bytes: Option<Bytes>,
}

impl FullBytesBody {
    /// Creates an empty response body.
    #[must_use]
    pub const fn empty() -> Self {
        Self { bytes: None }
    }

    /// Wraps `bytes` in a single-frame body.
    #[must_use]
    pub fn new(bytes: impl Into<Bytes>) -> Self {
        let data = bytes.into();
        if data.is_empty() {
            Self::empty()
        } else {
            Self { bytes: Some(data) }
        }
    }

    /// Wraps a static byte slice without copying.
    #[must_use]
    pub const fn from_static(slice: &'static [u8]) -> Self {
        if slice.is_empty() {
            Self { bytes: None }
        } else {
            Self {
                bytes: Some(Bytes::from_static(slice)),
            }
        }
    }

    /// Returns the buffered bytes still queued to be emitted by this body.
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        self.bytes.as_deref().unwrap_or(&[])
    }

    /// Consumes this body and returns its underlying [`Bytes`] buffer.
    #[must_use]
    pub fn into_bytes(self) -> Bytes {
        self.bytes.unwrap_or_default()
    }
}

impl Body for FullBytesBody {
    type Data = Bytes;
    type Error = Infallible;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        _cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Self::Data>, Self::Error>>> {
        Poll::Ready(self.bytes.take().map(|data| Ok(Frame::data(data))))
    }

    fn is_end_stream(&self) -> bool {
        self.bytes.is_none()
    }

    fn size_hint(&self) -> SizeHint {
        let len = self.bytes.as_ref().map_or(0, Bytes::len) as u64;
        SizeHint::with_exact(len)
    }
}

impl From<Bytes> for FullBytesBody {
    fn from(value: Bytes) -> Self {
        Self::new(value)
    }
}

impl From<Vec<u8>> for FullBytesBody {
    fn from(value: Vec<u8>) -> Self {
        Self::new(value)
    }
}

impl From<String> for FullBytesBody {
    fn from(value: String) -> Self {
        Self::new(value)
    }
}

impl From<&'static str> for FullBytesBody {
    fn from(value: &'static str) -> Self {
        Self::from_static(value.as_bytes())
    }
}

impl From<&'static [u8]> for FullBytesBody {
    fn from(value: &'static [u8]) -> Self {
        Self::from_static(value)
    }
}

/// Owned path parameter captured from a matched [`RouteDef`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OwnedPathParam {
    /// Parameter name from the OpenAPI path template.
    pub name: &'static str,
    /// Decoded parameter value.
    pub value: String,
}

/// Owned route resolution metadata attached to [`HttpRequestContext`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MatchedRoute {
    /// Matched static OpenAPI route definition.
    pub route: &'static RouteDef,
    /// Extracted path parameters in template order.
    pub params: Vec<OwnedPathParam>,
    /// Allowed HTTP methods on the matched path template.
    pub allowed_methods: MethodMask,
    /// `true` when dispatched as a CORS `OPTIONS` preflight request.
    pub is_cors_preflight: bool,
    /// `true` when dispatched via implicit `HEAD` fallback to a `GET` route.
    pub is_implicit_head: bool,
}

impl MatchedRoute {
    /// Copies borrowed route match metadata into an owned `'static` struct.
    #[must_use]
    pub fn from_route_match(matched: RouteMatch<'_>) -> Self {
        let params = matched
            .params
            .iter()
            .map(|p| OwnedPathParam {
                name: p.name,
                value: p.value.as_ref().to_owned(),
            })
            .collect();
        Self {
            route: matched.route,
            params,
            allowed_methods: matched.allowed_methods,
            is_cors_preflight: matched.is_cors_preflight,
            is_implicit_head: matched.is_implicit_head,
        }
    }

    /// Looks up a captured path parameter value by template name.
    #[must_use]
    pub fn param(&self, name: &str) -> Option<&str> {
        self.params
            .iter()
            .find(|p| p.name == name)
            .map(|p| p.value.as_str())
    }
}

/// Fully routed, bounded, decompressed, and circuit-breaker-accounted HTTP request passed to [`HttpHandler`].
#[derive(Debug)]
pub struct HttpRequestContext {
    /// HTTP request method.
    pub method: Method,
    /// Request target URI.
    pub uri: Uri,
    /// Negotiated HTTP protocol version (`HTTP/1.1` or `HTTP/2`).
    pub version: Version,
    /// Request headers.
    pub headers: HeaderMap,
    /// Owned route metadata resolved by [`PriorityDfaRouter`].
    pub matched: MatchedRoute,
    /// Parsed global OpenSearch query parameters and `X-Opaque-Id`.
    pub query: GlobalQueryParams,
    /// Decompressed HTTP request payload bytes.
    pub body: Bytes,
    /// Effective request payload bytes (decompressed HTTP body or `?source=` parameter value).
    pub effective_body: Bytes,
    /// Negotiated inbound `Content-Encoding` used when decoding the HTTP request body.
    pub content_encoding: ContentEncoding,
    /// Validated media type when `effective_body` is non-empty (or `?source=` was supplied).
    pub content_type: Option<SupportedContentType>,
    /// Verified `security_epoch` stamped by [`quorix_security::CoordinatorFreshnessGuard`] when
    /// coordinator freshness enforcement is enabled.
    pub security_epoch: Option<u64>,
    /// Authenticated request-scoped [`SecurityContext`] (unrestricted when security is disabled).
    pub security_context: SecurityContext,
    /// Active global HTTP security enforcement mode for this request.
    pub security_mode: crate::security_gate::HttpSecurityMode,
    /// RAII reservation held against [`BreakerKind::InFlightRequests`] (and [`BreakerKind::Parent`])
    /// until request handling completes and this context is dropped.
    _in_flight_reservation: Option<MemoryReservation>,
}

impl HttpRequestContext {
    /// A body-less `GET` of the node to itself, as `security_context` may do it; the route is the
    /// one that a request from outside would match.
    pub(crate) fn internal_get(
        target: &str,
        security_context: SecurityContext,
    ) -> Result<Self, String> {
        let uri: Uri = target
            .parse()
            .map_err(|_| "invalid request path".to_owned())?;
        let path = uri.path().to_owned();
        let matched = crate::cluster_extra_handler::match_priority_route(HttpMethod::Get, &path)
            .map_or_else(
                || {
                    PriorityDfaRouter::new()
                        .match_route(HttpMethod::Get, &path)
                        .map(MatchedRoute::from_route_match)
                        .map_err(|_| format!("no API at [{path}]"))
                },
                Ok,
            )?;
        let headers = HeaderMap::new();
        let query =
            GlobalQueryParams::parse(uri.query(), &headers).map_err(|err| err.to_string())?;
        let security_mode = if security_context.access.is_some() {
            crate::security_gate::HttpSecurityMode::Enforced
        } else {
            crate::security_gate::HttpSecurityMode::Disabled
        };
        Ok(Self {
            method: Method::GET,
            uri,
            version: Version::HTTP_11,
            headers,
            matched,
            query,
            body: Bytes::new(),
            effective_body: Bytes::new(),
            content_encoding: ContentEncoding::Identity,
            content_type: None,
            security_epoch: None,
            security_context,
            security_mode,
            _in_flight_reservation: None,
        })
    }

    /// Returns the number of bytes currently held by this request's in-flight breaker guard.
    #[must_use]
    pub fn reserved_bytes(&self) -> u64 {
        self._in_flight_reservation
            .as_ref()
            .map_or(0, MemoryReservation::bytes)
    }

    /// Returns the coordinator-verified `security_epoch` stamped on this request, if any.
    #[must_use]
    pub const fn security_epoch(&self) -> Option<u64> {
        self.security_epoch
    }

    /// Returns the authenticated request-scoped [`SecurityContext`].
    #[must_use]
    pub const fn security_context(&self) -> &SecurityContext {
        &self.security_context
    }

    /// Returns the active global HTTP security enforcement mode.
    #[must_use]
    pub const fn security_mode(&self) -> crate::security_gate::HttpSecurityMode {
        self.security_mode
    }
}

/// Application handler invoked for every routed HTTP request.
pub trait HttpHandler: Send + Sync + 'static {
    /// Attaches the live HTTP security state to this handler when the server starts.
    fn bind_http_security(&self, _state: Arc<crate::security_gate::HttpSecurityState>) {}

    /// Processes a routed request and returns an HTTP response.
    fn handle(&self, ctx: HttpRequestContext) -> BoxFuture<'_, Response<FullBytesBody>>;
}

impl<H: HttpHandler + ?Sized> HttpHandler for Arc<H> {
    fn bind_http_security(&self, state: Arc<crate::security_gate::HttpSecurityState>) {
        (**self).bind_http_security(state);
    }

    fn handle(&self, ctx: HttpRequestContext) -> BoxFuture<'_, Response<FullBytesBody>> {
        (**self).handle(ctx)
    }
}

/// Error returned by [`read_bounded_body`] when a request body violates framing, size, or
/// circuit-breaker invariants.
#[derive(Debug)]
pub enum BodyReadError {
    /// Body exceeded `max_content_length` (either via `Content-Length` or streaming frames).
    PayloadTooLarge { wanted: u64, limit: u64 },
    /// Body tripped [`BreakerKind::InFlightRequests`] or [`BreakerKind::Parent`].
    CircuitBreaking(QuorixError),
    /// Malformed or conflicting `Content-Length` header.
    InvalidContentLength(String),
    /// Underlying transport error while polling body frames.
    StreamError(String),
}

impl BodyReadError {
    /// Converts this body-read failure into an OpenSearch-compatible HTTP error response.
    #[must_use]
    pub fn into_response(self) -> Response<FullBytesBody> {
        match self {
            Self::PayloadTooLarge { wanted, limit } => payload_too_large_response(wanted, limit),
            Self::CircuitBreaking(err) => error_response(&err),
            Self::InvalidContentLength(reason) => {
                error_response(&QuorixError::IllegalArgument { reason })
            }
            Self::StreamError(reason) => error_response(&QuorixError::IllegalArgument { reason }),
        }
    }
}

impl fmt::Display for BodyReadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::PayloadTooLarge { wanted, limit } => {
                write!(
                    f,
                    "request body ({wanted} bytes) exceeds limit ({limit} bytes)"
                )
            }
            Self::CircuitBreaking(err) => write!(f, "{err}"),
            Self::InvalidContentLength(reason) => write!(f, "invalid Content-Length: {reason}"),
            Self::StreamError(reason) => write!(f, "error reading request body: {reason}"),
        }
    }
}

impl Error for BodyReadError {}

/// Builds an HTTP response with `Content-Type: application/json; charset=UTF-8`.
#[must_use]
pub fn json_response(status: StatusCode, body: impl Into<Bytes>) -> Response<FullBytesBody> {
    let mut response = Response::new(FullBytesBody::new(body));
    *response.status_mut() = status;
    response
        .headers_mut()
        .insert(CONTENT_TYPE, HeaderValue::from_static(JSON_CONTENT_TYPE));
    response
}

#[derive(Serialize)]
struct ErrorBodyWithTrace<'a> {
    #[serde(flatten)]
    body: &'a OpenSearchErrorBody,
    stack_trace: String,
}

#[derive(Serialize)]
struct ErrorEnvelopeWithTrace<'a> {
    error: ErrorBodyWithTrace<'a>,
    status: u16,
}

fn format_error_trace(envelope: &OpenSearchErrorEnvelope, method: &Method, path: &str) -> String {
    use std::fmt::Write as _;

    let mut trace = String::new();
    let _ = writeln!(
        trace,
        "{}: {} (status={}, method={method}, path={path})",
        envelope.error.error_type, envelope.error.reason, envelope.status
    );
    let mut current = envelope.error.caused_by.as_deref();
    while let Some(cause) = current {
        let _ = writeln!(trace, "Caused by: {}: {}", cause.error_type, cause.reason);
        current = cause.caused_by.as_deref();
    }
    trace
}

fn serialize_error_envelope_with_options(
    envelope: &OpenSearchErrorEnvelope,
    pretty: bool,
    error_trace: bool,
    method: &Method,
    path: &str,
) -> Vec<u8> {
    let raw = if error_trace {
        let traced = ErrorEnvelopeWithTrace {
            error: ErrorBodyWithTrace {
                body: &envelope.error,
                stack_trace: format_error_trace(envelope, method, path),
            },
            status: envelope.status,
        };
        serde_json::to_vec(&traced)
    } else {
        envelope.to_json_vec()
    };

    let bytes = raw.unwrap_or_else(|_| {
        br#"{"error":{"root_cause":[{"type":"internal_server_error","reason":"failed to serialize error envelope"}],"type":"internal_server_error","reason":"failed to serialize error envelope"},"status":500}"#.to_vec()
    });

    if pretty {
        format_json_pretty(&bytes).unwrap_or(bytes)
    } else {
        bytes
    }
}

fn inject_error_trace(body_bytes: &[u8], method: &Method, path: &str) -> Option<Vec<u8>> {
    let envelope: OpenSearchErrorEnvelope = serde_json::from_slice(body_bytes).ok()?;
    let traced = ErrorEnvelopeWithTrace {
        error: ErrorBodyWithTrace {
            body: &envelope.error,
            stack_trace: format_error_trace(&envelope, method, path),
        },
        status: envelope.status,
    };
    serde_json::to_vec(&traced).ok()
}

/// Serializes an [`OpenSearchErrorEnvelope`] into an HTTP JSON response matching its status code.
#[must_use]
pub fn error_envelope_response(envelope: &OpenSearchErrorEnvelope) -> Response<FullBytesBody> {
    error_envelope_response_with_options(envelope, false, false)
}

/// Serializes an [`OpenSearchErrorEnvelope`] with optional `pretty` formatting and `error_trace`.
#[must_use]
pub fn error_envelope_response_with_options(
    envelope: &OpenSearchErrorEnvelope,
    pretty: bool,
    error_trace: bool,
) -> Response<FullBytesBody> {
    let status = StatusCode::from_u16(envelope.status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
    let bytes =
        serialize_error_envelope_with_options(envelope, pretty, error_trace, &Method::GET, "/");
    json_response(status, bytes)
}

/// Converts a [`QuorixError`] into an OpenSearch-compatible HTTP JSON error response.
#[must_use]
pub fn error_response(err: &QuorixError) -> Response<FullBytesBody> {
    error_envelope_response(&err_to_http_envelope(err))
}

/// Converts a [`QuorixError`] into an OpenSearch error response with optional `pretty` and `error_trace`.
#[must_use]
pub fn error_response_with_options(
    err: &QuorixError,
    pretty: bool,
    error_trace: bool,
) -> Response<FullBytesBody> {
    error_envelope_response_with_options(&err_to_http_envelope(err), pretty, error_trace)
}

fn strip_markers_in_caused_by(cause: &mut quorix_common::CausedBy) {
    retype_parser_cause(&mut cause.error_type, &mut cause.reason);
    if let Some(inner) = cause.caused_by.as_deref_mut() {
        strip_markers_in_caused_by(inner);
    }
}

pub(crate) fn strip_envelope_markers(envelope: &mut OpenSearchErrorEnvelope) {
    retype_parser_cause(&mut envelope.error.error_type, &mut envelope.error.reason);
    // The value of a document fails with the types that its field mapper raised.
    let is_field_value = envelope.error.error_type == "mapper_parsing_exception"
        && envelope.error.reason.starts_with("failed to parse field [");
    if let Some(inner) = envelope.error.caused_by.as_deref_mut()
        && !is_field_value
    {
        strip_markers_in_caused_by(inner);
    }
    for rc in &mut envelope.error.root_cause {
        retype_parser_cause(&mut rc.error_type, &mut rc.reason);
    }
    if let Some(shards) = envelope.error.failed_shards.as_mut() {
        for shard in shards {
            retype_parser_cause(&mut shard.reason.error_type, &mut shard.reason.reason);
            if let Some(inner) = shard.reason.caused_by.as_deref_mut() {
                strip_markers_in_caused_by(inner);
            }
        }
    }
}

/// Converts a [`QuorixError`] into its OpenSearch JSON error envelope.
pub fn err_to_http_envelope(err: &QuorixError) -> OpenSearchErrorEnvelope {
    let mut envelope = err_to_http_envelope_inner(err);
    strip_envelope_markers(&mut envelope);
    envelope
}

fn is_agg_xcontent_error(reason: &str) -> bool {
    reason.starts_with("expected non-negative integer for [")
        || reason.starts_with("[histogram.interval] must be")
        || reason.starts_with("invalid [fixed_interval]")
        || reason.starts_with("invalid [calendar_interval]")
        || reason.starts_with("[date_histogram] cannot specify both [")
        || reason.starts_with("[auto_date_histogram.buckets] must be")
        || reason.starts_with("[percents] value [")
        || reason == "[percents] must not be empty"
        || reason.starts_with("[compression] must be")
        || reason.starts_with("[precisionThreshold] must be")
        || reason.starts_with("[window] must be a positive, non-zero integer.")
        || reason.starts_with("[window] value must be a positive, non-zero integer.")
        || reason.starts_with("geotile_grid [precision] must be")
        || reason.starts_with("geohash_grid [precision] must be")
        || reason.starts_with("invalid [collect_mode] value [")
        || reason.starts_with("invalid [multi_terms.collect_mode] value [")
        || reason.starts_with("invalid order direction")
        || reason.starts_with("Missing required field [values]")
        || reason.starts_with("invalid [_script] sort type [")
}

/// Gives a failure that a request parser raised inside a shard the exception type of that parser.
fn retype_parser_cause(error_type: &mut String, reason: &mut String) {
    if let Some(stripped) = reason.strip_prefix(crate::sax::parser::XCONTENT_PARSE_PREFIX) {
        "x_content_parse_exception".clone_into(error_type);
        *reason = stripped.to_owned();
    } else if let Some(stripped) = reason.strip_prefix("__input_coercion: ") {
        "input_coercion_exception".clone_into(error_type);
        *reason = stripped.to_owned();
    } else if let Some(stripped) = reason.strip_prefix("__number_format: ") {
        "number_format_exception".clone_into(error_type);
        *reason = stripped.to_owned();
    } else if let Some(stripped) = reason.strip_prefix("__json_parse: ") {
        "json_parse_exception".clone_into(error_type);
        *reason = stripped.to_owned();
    } else if let Some(stripped) = reason.strip_prefix("__unexpected_eof: ") {
        "unexpected_end_of_input_exception".clone_into(error_type);
        *reason = stripped.to_owned();
    } else if error_type != "illegal_argument_exception"
        && (reason == "geo context must be an object or string"
            || reason.starts_with("unsupported symbol ["))
    {
        "parse_exception".clone_into(error_type);
    }
}

fn err_to_http_envelope_inner(err: &QuorixError) -> OpenSearchErrorEnvelope {
    if let Some(envelope) = crate::core_handler::too_many_buckets_envelope(err) {
        return envelope;
    }
    let mut envelope = err.to_envelope();
    if let Some(root) = crate::term_vectors::root_of_failure(err) {
        for cause in &mut envelope.error.root_cause {
            cause.error_type.clone_from(&root.error_type);
            cause.reason.clone_from(&root.reason);
            cause.index.clone_from(&root.index);
            cause.index_uuid.clone_from(&root.index_uuid);
        }
        return envelope;
    }
    if let QuorixError::ClusterBlock { reason, .. } = err
        && reason.contains(crate::indices_ops::FLOOD_STAGE_BLOCK_MARKER)
    {
        envelope.status = StatusCode::TOO_MANY_REQUESTS.as_u16();
    }
    // OpenSearch 3.10.1 uses `aliases_not_found_exception` for missing alias lookups.
    if let QuorixError::ResourceNotFound { resource_type, .. } = err
        && matches!(resource_type.as_str(), "alias" | "aliases")
    {
        retype_envelope(&mut envelope, "aliases_not_found_exception");
    }
    if let QuorixError::ResourceAlreadyExists { reason, .. } = err
        && let Some(stripped) = reason.strip_prefix("__invalid_alias_name__: ")
    {
        retype_envelope(&mut envelope, "invalid_alias_name_exception");
        envelope.error.reason = stripped.to_owned();
        envelope.error.resource_type = None;
        envelope.error.resource_id = None;
        let keep_index = stripped.contains("an index exists");
        if !keep_index {
            envelope.error.index = None;
        }
        for rc in &mut envelope.error.root_cause {
            rc.reason = stripped.to_owned();
            rc.resource_type = None;
            rc.resource_id = None;
            if !keep_index {
                rc.index = None;
            }
        }
        return envelope;
    }
    if let QuorixError::ResourceNotFound { reason, .. } = err
        && (reason.contains("__index_template_missing__")
            || reason.contains("index_template_missing_exception"))
    {
        retype_envelope(&mut envelope, "index_template_missing_exception");
        if let QuorixError::ResourceNotFound {
            reason,
            resource_id,
            ..
        } = err
            && reason.contains("__index_template_missing__")
        {
            let text = format!("index_template [{resource_id}] missing");
            envelope.error.reason.clone_from(&text);
            envelope.error.resource_type = None;
            envelope.error.resource_id = None;
            for rc in &mut envelope.error.root_cause {
                rc.reason.clone_from(&text);
                rc.resource_type = None;
                rc.resource_id = None;
            }
        }
    }
    if let QuorixError::ResourceNotFound { reason, .. } = err
        && (reason.contains("No search context found")
            || reason.contains("Search context [")
            || reason.contains("search context"))
    {
        for rc in &mut envelope.error.root_cause {
            rc.error_type = "search_context_missing_exception".to_owned();
        }
        for rc in &mut envelope.error.root_cause {
            rc.resource_type = None;
            rc.resource_id = None;
        }
        let missing =
            quorix_common::CausedBy::new("search_context_missing_exception", reason.clone());
        envelope.error.resource_type = None;
        envelope.error.resource_id = None;
        envelope.error.error_type = "search_phase_execution_exception".to_owned();
        envelope.error.reason = quorix_common::ALL_SHARDS_FAILED.to_owned();
        envelope.error.phase = Some("query".to_owned());
        envelope.error.grouped = Some(true);
        // The context is gone, and with it the names of its shards.
        envelope.error.failed_shards = Some(vec![quorix_common::FailedShard {
            shard: -1,
            index: None,
            node: None,
            reason: missing.clone(),
        }]);
        envelope.error.caused_by = Some(Box::new(missing));
    }
    if let QuorixError::IllegalArgument { reason } = err
        && reason.starts_with("index_template [")
        && reason.contains("] invalid, cause [")
    {
        retype_envelope(&mut envelope, "invalid_index_template_exception");
        return envelope;
    }
    if let QuorixError::IllegalArgument { reason } = err
        && reason.starts_with("Validation Failed: 1: this action would add [")
    {
        retype_envelope(&mut envelope, "validation_exception");
        return envelope;
    }
    if let QuorixError::IllegalArgument { reason } = err {
        if reason.starts_with("unknown setting [")
            || reason.starts_with("Failed to parse float setting [")
            || reason.starts_with("final index setting [")
            || ((reason.starts_with("transient setting [")
                || reason.starts_with("persistent setting ["))
                && (reason.ends_with("], not recognized")
                    || reason.ends_with("], not dynamically updateable")))
        {
            retype_envelope(&mut envelope, "settings_exception");
        } else if reason.starts_with("alias action requires")
            || reason.starts_with("alias action [add] requires")
            || reason.starts_with("unsupported alias action")
        {
            retype_envelope(&mut envelope, "x_content_parse_exception");
        }
    }
    if let QuorixError::Parsing { reason, .. } = err {
        if reason.starts_with("[bool] adjust_pure_negative doesn't support values of type: ") {
            retype_envelope(&mut envelope, "x_content_parse_exception");
            return envelope;
        }
        if matches!(
            reason.as_str(),
            "request body is required" | "request body or source parameter is required"
        ) {
            retype_envelope(&mut envelope, "parse_exception");
            return envelope;
        }
        if reason.starts_with("failed to parse [percentage] significance heuristic.") {
            retype_envelope(&mut envelope, "parse_exception");
            return envelope;
        }
        if reason == "the required field option [field] is missing" {
            retype_envelope(&mut envelope, "parse_exception");
            return envelope;
        }
        if reason.starts_with("failed to parse More Like This item. ") {
            retype_envelope(&mut envelope, "parse_exception");
            return envelope;
        }
        if reason == "empty String" || reason.starts_with("For input string:") {
            retype_envelope(&mut envelope, "number_format_exception");
            return envelope;
        }
        if reason.starts_with("Numeric value (") || reason.starts_with("Current token (") {
            retype_envelope(&mut envelope, "input_coercion_exception");
            return envelope;
        }
        if reason.starts_with("invalid boost [")
            || reason.as_str() == "[script_score] query requires [script]"
        {
            retype_envelope(&mut envelope, "illegal_argument_exception");
            return envelope;
        }
        if reason.starts_with("[bool] query does not support parameter [")
            || reason.starts_with("[field_sort] ")
            || reason.starts_with("[_score] unknown field [")
            || reason.starts_with("[slice] ")
            || reason.starts_with("[collapse] ")
            || reason.starts_with("[inner_hits] ")
            || (reason.starts_with('[')
                // The builder of `sltr` turns the failures of its fields into parsing exceptions.
                && !reason.starts_with("[sltr] ")
                && reason.contains("] failed to parse field ["))
            || reason.contains("doesn't support values of type:")
            || reason.starts_with("[reindex] unknown field [")
            || is_agg_xcontent_error(reason)
        {
            retype_envelope(&mut envelope, "x_content_parse_exception");
            return envelope;
        }
        for (prefix, new_type) in [
            (
                crate::sax::parser::XCONTENT_PARSE_PREFIX,
                "x_content_parse_exception",
            ),
            ("__input_coercion: ", "input_coercion_exception"),
            ("__number_format: ", "number_format_exception"),
            ("__json_parse: ", "json_parse_exception"),
            ("__unexpected_eof: ", "unexpected_end_of_input_exception"),
        ] {
            if let Some(stripped) = reason.strip_prefix(prefix) {
                retype_envelope(&mut envelope, new_type);
                envelope.error.reason = stripped.to_owned();
                for rc in &mut envelope.error.root_cause {
                    if let Some(rc_stripped) = rc.reason.strip_prefix(prefix) {
                        rc.reason = rc_stripped.to_owned();
                    } else {
                        rc.reason = stripped.to_owned();
                    }
                }
                return envelope;
            }
        }
        if reason == "JSON document root must be an object" {
            return envelope;
        }
        if reason.contains("failed to parse JSON")
            || reason.contains("malformed JSON")
            || reason.contains("JSON parse")
            || reason.starts_with("Parse error")
        {
            retype_envelope(&mut envelope, "x_content_parse_exception");
        }
    }
    envelope
}

fn retype_envelope(envelope: &mut OpenSearchErrorEnvelope, new_type: &str) {
    envelope.error.error_type = new_type.to_owned();
    for rc in &mut envelope.error.root_cause {
        rc.error_type = new_type.to_owned();
    }
}

/// Builds an HTTP `408 Request Timeout` response for bounded body-read timeouts.
#[must_use]
pub fn request_timeout_response(timeout: Duration) -> Response<FullBytesBody> {
    let reason = format!(
        "HTTP request body read timed out after {} ms",
        timeout.as_millis()
    );
    let root_cause = RootCause::new("request_timeout_exception", reason);
    let envelope = OpenSearchErrorEnvelope {
        error: OpenSearchErrorBody::from_root_cause(root_cause, None),
        status: StatusCode::REQUEST_TIMEOUT.as_u16(),
    };
    error_envelope_response(&envelope)
}

/// Builds an HTTP `413 Payload Too Large` response using the OpenSearch error envelope format.
#[must_use]
pub fn payload_too_large_response(wanted: u64, limit: u64) -> Response<FullBytesBody> {
    let reason = format!(
        "HTTP request body of at least [{wanted}] bytes exceeds configured max_content_length of [{limit}] bytes"
    );
    let root_cause = RootCause::new("too_long_frame_exception", reason);
    let envelope = OpenSearchErrorEnvelope {
        error: OpenSearchErrorBody::from_root_cause(root_cause, None),
        status: StatusCode::PAYLOAD_TOO_LARGE.as_u16(),
    };
    error_envelope_response(&envelope)
}

fn route_error_response(err: RouteError, method: &Method, uri: &Uri) -> Response<FullBytesBody> {
    match err {
        RouteError::NotFound => {
            let path = uri.path();
            let first = path.trim_matches('/');
            if first.starts_with('_') && !first.contains('/') {
                // OpenSearch reads one unknown `_` segment as an index and refuses its name; longer
                // paths have no handler.
                error_response(&QuorixError::InvalidIndexName {
                    index: first.to_owned(),
                    reason: format!("Invalid index name [{first}], must not start with '_'."),
                })
            } else {
                let reason = format!("no handler found for uri [{path}] and method [{method}]");
                // OpenSearch's RestController renders unmatched routes as `400` with a plain
                // `{"error":"no handler found ..."}` body.
                let body = serde_json::to_vec(&serde_json::json!({ "error": reason }))
                    .unwrap_or_else(|_| b"{\"error\":\"\"}".to_vec());
                json_response(StatusCode::BAD_REQUEST, Bytes::from(body))
            }
        }
        RouteError::MethodNotAllowed { allowed } => {
            let reason = format!(
                "Incorrect HTTP method for uri [{}] and method [{method}], allowed: [{allowed}]",
                uri.path()
            );
            // OpenSearch's RestController renders method mismatches as a plain
            // `{"error":"Incorrect HTTP method ...","status":405}` string-error body.
            let body = serde_json::to_vec(
                &serde_json::json!({ "error": reason, "status": StatusCode::METHOD_NOT_ALLOWED.as_u16() }),
            )
            .unwrap_or_else(|_| b"{\"error\":\"\",\"status\":405}".to_vec());
            let mut resp = json_response(StatusCode::METHOD_NOT_ALLOWED, Bytes::from(body));
            if let Ok(allow_val) = HeaderValue::from_str(&allowed.to_string()) {
                resp.headers_mut().insert(ALLOW, allow_val);
            }
            resp
        }
        RouteError::InvalidPercentEncoding | RouteError::InvalidUtf8 => {
            error_response(&QuorixError::IllegalArgument {
                reason: err.to_string(),
            })
        }
    }
}

fn parse_content_length(headers: &HeaderMap) -> Result<Option<u64>, BodyReadError> {
    let mut parsed: Option<u64> = None;
    for raw in headers.get_all(CONTENT_LENGTH) {
        let s = raw
            .to_str()
            .map_err(|_| BodyReadError::InvalidContentLength("non-ASCII header value".to_owned()))?
            .trim_ascii();
        if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) {
            return Err(BodyReadError::InvalidContentLength(format!(
                "invalid integer value [{s}]"
            )));
        }
        let val = s.parse::<u64>().map_err(|_| {
            BodyReadError::InvalidContentLength(format!("integer value out of range [{s}]"))
        })?;
        match parsed {
            None => parsed = Some(val),
            Some(prev) if prev == val => {}
            Some(prev) => {
                return Err(BodyReadError::InvalidContentLength(format!(
                    "conflicting Content-Length headers [{prev}] vs [{val}]"
                )));
            }
        }
    }
    Ok(parsed)
}

/// Reads an HTTP request body while strictly enforcing `max_content_length` and
/// [`BreakerKind::InFlightRequests`] (+ [`BreakerKind::Parent`]) before buffering bytes.
///
/// 1. Validates `Content-Length` before polling any frame; immediately rejects with `413` if
///    `Content-Length > max_content_length` or `429 circuit_breaking_exception` if the upfront
///    reservation trips, without draining the stream.
/// 2. For chunked or HTTP/2 streaming bodies (or frames exceeding `Content-Length`), enforces
///    both `max_content_length` and incremental breaker growth **before** appending each chunk,
///    dropping the stream and releasing prior reservations immediately on violation.
pub async fn read_bounded_body<B>(
    headers: &HeaderMap,
    incoming: B,
    max_content_length: u64,
    breakers: &CircuitBreakerRegistry,
) -> Result<(Bytes, Option<MemoryReservation>), BodyReadError>
where
    B: Body<Data = Bytes>,
    B::Error: fmt::Display,
{
    let declared_len = parse_content_length(headers)?;

    if let Some(cl) = declared_len
        && cl > max_content_length
    {
        drop(incoming);
        return Err(BodyReadError::PayloadTooLarge {
            wanted: cl,
            limit: max_content_length,
        });
    }

    // Never reserve the untrusted declared `Content-Length` upfront: breaker bytes are
    // accounted incrementally only as body chunks actually arrive.
    let mut reservation: Option<MemoryReservation> = None;

    let mut incoming = pin!(incoming);
    let mut received: u64 = 0;
    let mut first_chunk: Option<Bytes> = None;
    let mut buffer: Option<Vec<u8>> = None;

    while let Some(frame_res) = poll_fn(|cx| incoming.as_mut().poll_frame(cx)).await {
        let frame = frame_res.map_err(|err| BodyReadError::StreamError(err.to_string()))?;
        let Ok(chunk) = frame.into_data() else {
            continue;
        };
        if chunk.is_empty() {
            continue;
        }

        let new_total = received.saturating_add(chunk.len() as u64);
        if new_total > max_content_length {
            return Err(BodyReadError::PayloadTooLarge {
                wanted: new_total,
                limit: max_content_length,
            });
        }

        let reserved = reservation.as_ref().map_or(0, MemoryReservation::bytes);
        if new_total > reserved {
            let extra = new_total - reserved;
            match &mut reservation {
                Some(guard) => guard.grow(extra).map_err(BodyReadError::CircuitBreaking)?,
                None => {
                    let guard = breakers
                        .reserve(BreakerKind::InFlightRequests, extra)
                        .map_err(BodyReadError::CircuitBreaking)?;
                    reservation = Some(guard);
                }
            }
        }

        if let Some(buf) = &mut buffer {
            buf.extend_from_slice(&chunk);
        } else if let Some(first) = first_chunk.take() {
            let hint = declared_len
                .unwrap_or(0)
                .min(INITIAL_MULTI_FRAME_CAPACITY_CAP as u64) as usize;
            let initial_cap = first.len().saturating_add(chunk.len()).max(hint);
            let mut buf = Vec::with_capacity(initial_cap);
            buf.extend_from_slice(&first);
            buf.extend_from_slice(&chunk);
            buffer = Some(buf);
        } else {
            first_chunk = Some(chunk);
        }

        received = new_total;
    }

    if let Some(guard) = &mut reservation {
        let held = guard.bytes();
        if held > received {
            guard.shrink(held - received);
        }
        if received == 0 {
            reservation = None;
        }
    }

    let body = if let Some(buf) = buffer {
        Bytes::from(buf)
    } else {
        first_chunk.unwrap_or_default()
    };

    Ok((body, reservation))
}

/// Cloneable trigger used to initiate graceful shutdown of [`QuorixHttpServer`].
#[derive(Debug, Clone)]
pub struct ShutdownHandle {
    tx: Arc<watch::Sender<bool>>,
}

impl Default for ShutdownHandle {
    fn default() -> Self {
        Self::new()
    }
}

impl ShutdownHandle {
    /// Creates a new shutdown trigger in the running (`false`) state.
    #[must_use]
    pub fn new() -> Self {
        let (tx, _rx) = watch::channel(false);
        Self { tx: Arc::new(tx) }
    }

    /// Signals the server to stop accepting new connections and drain active requests.
    pub fn shutdown(&self) {
        self.tx.send_replace(true);
    }

    /// Returns `true` once [`Self::shutdown`] has been invoked.
    #[must_use]
    pub fn is_shutting_down(&self) -> bool {
        *self.tx.borrow()
    }

    fn subscribe(&self) -> watch::Receiver<bool> {
        self.tx.subscribe()
    }
}

/// Handle returned by [`QuorixHttpServer::start`] for controlling a background server task.
pub struct ServerHandle {
    local_addr: SocketAddr,
    shutdown: ShutdownHandle,
    join_handle: JoinHandle<QuorixResult<()>>,
}

impl ServerHandle {
    /// Returns the actual bound local socket address.
    #[must_use]
    pub const fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    /// Returns a clone of the server's [`ShutdownHandle`].
    #[must_use]
    pub fn shutdown_handle(&self) -> ShutdownHandle {
        self.shutdown.clone()
    }

    /// Triggers graceful shutdown and waits for active connections to drain.
    pub async fn shutdown_and_wait(self) -> QuorixResult<()> {
        self.shutdown.shutdown();
        self.join_handle
            .await
            .map_err(|err| QuorixError::Internal {
                reason: format!("HTTP server task panicked or was cancelled: {err}"),
                caused_by: None,
            })?
    }
}

const READY_FALSE: u8 = 0;
const READY_TRUE: u8 = 1;
const READY_STOPPED: u8 = 2;

/// One-way lock-free readiness state backing unauthenticated `GET /_quorix/ready`.
///
/// Once [`Self::stop`] is called during shutdown, [`Self::set_ready`] can never flip the flag
/// back to ready, regardless of task scheduling order.
#[derive(Debug)]
pub struct ReadinessFlag(std::sync::atomic::AtomicU8);

impl ReadinessFlag {
    /// Creates a readiness flag initialized to `ready`.
    #[must_use]
    pub const fn new(ready: bool) -> Self {
        Self(std::sync::atomic::AtomicU8::new(if ready {
            READY_TRUE
        } else {
            READY_FALSE
        }))
    }

    /// Returns `true` only when ready and not stopped.
    #[must_use]
    pub fn is_ready(&self) -> bool {
        self.0.load(std::sync::atomic::Ordering::Acquire) == READY_TRUE
    }

    /// Updates readiness unless shutdown has already stopped this flag.
    pub fn set_ready(&self, ready: bool) {
        let next = if ready { READY_TRUE } else { READY_FALSE };
        let _ = self.0.try_update(
            std::sync::atomic::Ordering::AcqRel,
            std::sync::atomic::Ordering::Acquire,
            |cur| (cur != READY_STOPPED).then_some(next),
        );
    }

    /// Permanently marks this node unready for shutdown.
    pub fn stop(&self) {
        self.0
            .store(READY_STOPPED, std::sync::atomic::Ordering::Release);
    }

    /// Returns `true` once [`Self::stop`] has been called.
    #[must_use]
    pub fn is_stopped(&self) -> bool {
        self.0.load(std::sync::atomic::Ordering::Acquire) == READY_STOPPED
    }
}

/// Internal bundle of observability telemetry, tracing, and profiling state.
#[derive(Clone)]
struct ObservabilityState {
    metrics: Arc<crate::metrics_handler::HttpMetrics>,
    tracer: Arc<crate::otlp_tracer::OtlpTracer>,
    profiler: Arc<crate::pprof_handler::CooperativeProfiler>,
    security: crate::metrics_handler::ObservabilitySecurityPolicy,
    engine: Option<Arc<crate::engine::SingleNodeEngine>>,
    ready: Arc<ReadinessFlag>,
}

impl Default for ObservabilityState {
    fn default() -> Self {
        Self {
            metrics: Arc::new(crate::metrics_handler::HttpMetrics::new()),
            tracer: Arc::new(crate::otlp_tracer::OtlpTracer::noop()),
            profiler: Arc::new(crate::pprof_handler::CooperativeProfiler::new()),
            security: crate::metrics_handler::ObservabilitySecurityPolicy::Disabled,
            engine: None,
            ready: Arc::new(ReadinessFlag::new(true)),
        }
    }
}

/// Dual HTTP/1.1 + HTTP/2 (`h2c`) server backed by `hyper_util::server::conn::auto::Builder`,
/// [`PriorityDfaRouter`], and [`CircuitBreakerRegistry`].
pub struct QuorixHttpServer {
    config: HttpServerConfig,
    listener: TcpListener,
    local_addr: SocketAddr,
    router: PriorityDfaRouter,
    breakers: CircuitBreakerRegistry,
    tls_acceptor: Option<tokio_rustls::TlsAcceptor>,
    ssl_state: Arc<crate::tls_handler::SecuritySslState>,
    security: crate::security_gate::HttpSecurityState,
    security_freshness_guard: Option<Arc<quorix_security::CoordinatorFreshnessGuard>>,
    observability: ObservabilityState,
}

impl QuorixHttpServer {
    /// Binds a TCP listener using `config` and attaches `breakers` for admission control.
    pub async fn bind(
        config: HttpServerConfig,
        breakers: CircuitBreakerRegistry,
    ) -> QuorixResult<Self> {
        let listener = TcpListener::bind(config.bind_addr).await?;
        let local_addr = listener.local_addr()?;
        let mut security = crate::security_gate::HttpSecurityState::disabled();
        security.set_mode(config.security_mode);
        Ok(Self {
            config,
            listener,
            local_addr,
            router: PriorityDfaRouter::new(),
            breakers,
            tls_acceptor: None,
            ssl_state: Arc::new(crate::tls_handler::SecuritySslState::new()),
            security,
            security_freshness_guard: None,
            observability: ObservabilityState::default(),
        })
    }

    /// Replaces the shared [`crate::metrics_handler::HttpMetrics`] registry.
    #[must_use]
    pub fn with_metrics(mut self, metrics: Arc<crate::metrics_handler::HttpMetrics>) -> Self {
        self.observability.metrics = metrics;
        self
    }

    /// Attaches a non-blocking [`crate::otlp_tracer::OtlpTracer`] for distributed trace export.
    #[must_use]
    pub fn with_otlp_tracer(mut self, tracer: Arc<crate::otlp_tracer::OtlpTracer>) -> Self {
        self.observability.tracer = tracer;
        self
    }

    /// Replaces the shared [`crate::pprof_handler::CooperativeProfiler`].
    #[must_use]
    pub fn with_profiler(
        mut self,
        profiler: Arc<crate::pprof_handler::CooperativeProfiler>,
    ) -> Self {
        self.observability.profiler = profiler;
        self
    }

    /// Sets the RBAC policy governing `/_prometheus/metrics` and `/_quorix/debug/pprof/*`.
    #[must_use]
    pub fn with_observability_security(
        mut self,
        security: crate::metrics_handler::ObservabilitySecurityPolicy,
    ) -> Self {
        self.observability.security = security;
        self
    }

    /// Attaches the lock-free readiness flag backing unauthenticated `GET /_quorix/ready`.
    #[must_use]
    pub fn with_readiness_flag(mut self, ready: Arc<ReadinessFlag>) -> Self {
        self.observability.ready = ready;
        self
    }

    /// Attaches a [`crate::engine::SingleNodeEngine`] for live index/node metrics and heap reports.
    pub fn with_observability_engine(
        mut self,
        engine: Arc<crate::engine::SingleNodeEngine>,
    ) -> QuorixResult<Self> {
        // Share the server's breaker registry with the engine so aggregation execution accounts
        // against the same request memory breaker as HTTP admission and body reservations.
        engine.try_set_breakers(self.breakers.clone())?;
        // Default the security credential store to the engine's shared SecurityConfigStore when
        // callers did not attach an explicit store.
        self.security
            .ensure_store(Arc::clone(engine.security_config_store()));
        self.observability.engine = Some(engine);
        Ok(self)
    }

    /// Returns the shared [`crate::metrics_handler::HttpMetrics`] registry.
    #[must_use]
    pub const fn metrics(&self) -> &Arc<crate::metrics_handler::HttpMetrics> {
        &self.observability.metrics
    }

    /// Returns the attached [`crate::otlp_tracer::OtlpTracer`].
    #[must_use]
    pub const fn otlp_tracer(&self) -> &Arc<crate::otlp_tracer::OtlpTracer> {
        &self.observability.tracer
    }

    /// Returns the shared [`crate::pprof_handler::CooperativeProfiler`].
    #[must_use]
    pub const fn profiler(&self) -> &Arc<crate::pprof_handler::CooperativeProfiler> {
        &self.observability.profiler
    }

    /// Enables TLS 1.3 HTTPS termination backed by `resolver` and wires it into
    /// `/_plugins/_security/api/ssl/*`.
    pub fn with_tls(
        mut self,
        tls_config: &quorix_security::HttpTlsConfig,
        resolver: Arc<quorix_security::HotReloadCertResolver>,
        trusted_ca_pem: Option<&[u8]>,
    ) -> QuorixResult<Self> {
        let rustls_cfg = match trusted_ca_pem {
            Some(ca) => {
                tls_config.build_server_config_with_ca_pem(Arc::clone(&resolver), Some(ca))?
            }
            None => tls_config.build_server_config(Arc::clone(&resolver))?,
        };
        self.tls_acceptor = Some(tokio_rustls::TlsAcceptor::from(Arc::new(rustls_cfg)));
        self.ssl_state =
            Arc::new(crate::tls_handler::SecuritySslState::new().with_http_resolver(resolver));
        Ok(self)
    }

    /// Replaces the [`crate::tls_handler::SecuritySslState`] backing `/_plugins/_security/api/ssl/*`.
    #[must_use]
    pub fn with_ssl_state(mut self, ssl_state: Arc<crate::tls_handler::SecuritySslState>) -> Self {
        self.ssl_state = ssl_state;
        self
    }

    /// Sets the global HTTP authentication/RBAC enforcement mode.
    #[must_use]
    pub fn with_security_mode(mut self, mode: crate::security_gate::HttpSecurityMode) -> Self {
        self.security.set_mode(mode);
        self.config.security_mode = mode;
        self
    }

    /// Attaches the [`quorix_security::SecurityConfigStore`] used for Basic credential verification
    /// when security is enforced.
    #[must_use]
    pub fn with_security_store(mut self, store: Arc<quorix_security::SecurityConfigStore>) -> Self {
        store.set_cluster_name(&self.config.handshake.cluster_name);
        self.security.set_store(store);
        self
    }

    /// Makes the listener accept calls of background jobs of this node: a request whose
    /// `x-quorix-node-identity` header carries `secret` acts as the node itself.
    #[must_use]
    pub fn with_node_identity_secret(mut self, secret: &str) -> Self {
        self.security.set_node_identity_secret(secret);
        self
    }

    /// Replaces the complete HTTP authentication/RBAC state.
    #[must_use]
    pub fn with_security_state(
        mut self,
        security: crate::security_gate::HttpSecurityState,
    ) -> Self {
        self.config.security_mode = security.mode();
        self.security = security;
        self
    }

    /// Registers a static bearer token accepted in enforced security mode.
    #[must_use]
    pub fn with_bearer_token(
        mut self,
        token: impl AsRef<str>,
        username: impl Into<String>,
        roles: Vec<String>,
    ) -> Self {
        self.security.add_bearer_token(token, username, roles);
        self
    }

    /// Registers a static API key accepted in enforced security mode.
    #[must_use]
    pub fn with_api_key(
        mut self,
        id: impl Into<String>,
        secret: &str,
        username: impl Into<String>,
        roles: Vec<String>,
    ) -> Self {
        self.security.add_api_key(id, secret, username, roles);
        self
    }

    /// Enables fail-closed coordinator `last_leader_contact_ms` enforcement and `security_epoch`
    /// stamping on every incoming request before dispatch.
    #[must_use]
    pub fn with_security_freshness_guard(
        mut self,
        guard: Arc<quorix_security::CoordinatorFreshnessGuard>,
    ) -> Self {
        self.security_freshness_guard = Some(guard);
        self
    }

    /// Returns the optional [`quorix_security::CoordinatorFreshnessGuard`] attached to this
    /// server.
    #[must_use]
    pub const fn security_freshness_guard(
        &self,
    ) -> Option<&Arc<quorix_security::CoordinatorFreshnessGuard>> {
        self.security_freshness_guard.as_ref()
    }

    /// Returns the bound local socket address.
    #[must_use]
    pub const fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    /// Returns the server configuration.
    #[must_use]
    pub const fn config(&self) -> &HttpServerConfig {
        &self.config
    }

    /// Returns the attached circuit breaker registry.
    #[must_use]
    pub const fn breakers(&self) -> &CircuitBreakerRegistry {
        &self.breakers
    }

    /// Returns the static OpenAPI priority DFA router.
    #[must_use]
    pub const fn router(&self) -> PriorityDfaRouter {
        self.router
    }

    /// Spawns the server using the built-in OpenSearch 3.10.1 [`RootInfoHandler`] serving
    /// `GET /` and `HEAD /` from `self.config.handshake`.
    #[must_use]
    pub fn start_default(self) -> ServerHandle {
        let handler = Arc::new(RootInfoHandler::new(self.config.handshake.clone()));
        self.start(handler)
    }

    /// Spawns the server on the current Tokio runtime and returns a [`ServerHandle`].
    #[must_use]
    pub fn start<H: HttpHandler + ?Sized>(self, handler: Arc<H>) -> ServerHandle {
        let local_addr = self.local_addr;
        let shutdown = ShutdownHandle::new();
        let handle_shutdown = shutdown.clone();
        let join_handle =
            tokio::spawn(async move { self.serve_with_shutdown(handler, handle_shutdown).await });
        ServerHandle {
            local_addr,
            shutdown,
            join_handle,
        }
    }

    /// Runs the accept loop until `shutdown` fires, then closes the listener and gracefully
    /// drains all active HTTP/1.1 and HTTP/2 connections.
    pub async fn serve_with_shutdown<H: HttpHandler + ?Sized>(
        self,
        handler: Arc<H>,
        shutdown: ShutdownHandle,
    ) -> QuorixResult<()> {
        let max_conns = self.config.max_concurrent_connections.max(1);
        let semaphore = Arc::new(Semaphore::new(max_conns));
        let config = Arc::new(self.config);
        let router = self.router;
        let breakers = self.breakers;
        let tls_acceptor = self.tls_acceptor;
        let ssl_state = self.ssl_state;
        let tls_handshake_timeout = config.tls_handshake_timeout;
        let security = self.security;
        handler.bind_http_security(Arc::new(security.clone()));
        let security_freshness_guard = self.security_freshness_guard;
        let observability = self.observability;

        let mut builder = auto::Builder::new(TokioExecutor::new());
        builder
            .http1()
            .timer(TokioTimer::new())
            // A client that closes its side of the connection is gone, as in OpenSearch: hyper
            // drops the request in flight, which cancels a search. Every other request runs in a
            // task of its own and goes on.
            .half_close(false)
            .header_read_timeout(config.header_read_timeout);
        let builder = Arc::new(builder);

        let mut accept_shutdown = shutdown.subscribe();
        let mut join_set: JoinSet<()> = JoinSet::new();

        loop {
            while join_set.try_join_next().is_some() {}

            let permit = tokio::select! {
                _ = accept_shutdown.wait_for(|&stopped| stopped) => break,
                res = Arc::clone(&semaphore).acquire_owned() => match res {
                    Ok(permit) => permit,
                    Err(_) => break,
                },
            };

            let (stream, client_ip) = tokio::select! {
                _ = accept_shutdown.wait_for(|&stopped| stopped) => break,
                res = self.listener.accept() => match res {
                    Ok((stream, peer)) => (stream, peer.ip().to_canonical()),
                    Err(_) => continue,
                },
            };

            let _ = stream.set_nodelay(true);

            let conn_builder = Arc::clone(&builder);
            let conn_handler = Arc::clone(&handler);
            let conn_breakers = breakers.clone();
            let conn_config = Arc::clone(&config);
            let conn_tls = tls_acceptor.clone();
            let conn_ssl_state = Arc::clone(&ssl_state);
            let conn_security = security.clone();
            let conn_freshness_guard = security_freshness_guard.clone();
            let conn_observability = observability.clone();
            let mut conn_shutdown = shutdown.subscribe();

            join_set.spawn(async move {
                // Both are held until the last request of this connection has ended, so that a
                // client that leaves does not make room for more work.
                let _permit = permit;
                let _open = crate::node_measure::OpenConnection::open();
                // Each request holds a sender; `idle` ends when all of them are gone.
                let (running, mut idle) = tokio::sync::mpsc::channel::<Infallible>(1);
                let service = service_fn(move |req: Request<Incoming>| {
                    let running = running.clone();
                    let req_handler = Arc::clone(&conn_handler);
                    let req_breakers = conn_breakers.clone();
                    let req_config = Arc::clone(&conn_config);
                    let req_ssl_state = Arc::clone(&conn_ssl_state);
                    let req_security = conn_security.clone();
                    let req_freshness_guard = conn_freshness_guard.clone();
                    let req_observability = conn_observability.clone();
                    async move {
                        let tied = ends_with_connection(req.method(), req.uri().path());
                        let answer = handle_request(
                            req,
                            client_ip,
                            router,
                            req_config,
                            req_breakers,
                            req_handler,
                            req_ssl_state,
                            req_security,
                            req_freshness_guard,
                            req_observability,
                        );
                        let answer = async move {
                            let _running = running;
                            answer.await
                        };
                        let resp = if tied {
                            answer.await
                        } else {
                            detached(answer).await
                        };
                        Ok::<Response<FullBytesBody>, Infallible>(resp)
                    }
                });

                if let Some(acceptor) = conn_tls {
                    let Ok(Ok(tls_stream)) = tokio::time::timeout(
                        tls_handshake_timeout,
                        acceptor.accept(stream),
                    )
                    .await
                    else {
                        return;
                    };
                    let conn = conn_builder
                        .serve_connection(TokioIo::new(SlashTarget::new(tls_stream)), service);
                    let mut conn = pin!(conn);

                    tokio::select! {
                        _ = conn.as_mut() => {}
                        () = async { let _ = conn_shutdown.wait_for(|&stopped| stopped).await; } => {
                            conn.as_mut().graceful_shutdown();
                            let _ = conn.as_mut().await;
                        }
                    }
                } else {
                    let conn = conn_builder
                        .serve_connection(TokioIo::new(SlashTarget::new(stream)), service);
                    let mut conn = pin!(conn);

                    tokio::select! {
                        _ = conn.as_mut() => {}
                        () = async { let _ = conn_shutdown.wait_for(|&stopped| stopped).await; } => {
                            conn.as_mut().graceful_shutdown();
                            let _ = conn.as_mut().await;
                        }
                    }
                }
                // The connection has ended; requests that do not end with it may still run.
                let _ = idle.recv().await;
            });
        }

        drop(self.listener);
        while join_set.join_next().await.is_some() {}
        Ok(())
    }
}

/// Whether a request is cancelled when its client goes: the ones OpenSearch cancels too, which
/// only read (`RestCancellableNodeClient`: search, multi search, PPL and the ML model search).
/// Everything else is carried out to the end.
fn ends_with_connection(method: &Method, path: &str) -> bool {
    if !matches!(*method, Method::GET | Method::POST) {
        return false;
    }
    let segments: Vec<&str> = path.split('/').filter(|s| !s.is_empty()).collect();
    match segments.as_slice() {
        ["_search" | "_msearch"] => true,
        [index, "_search" | "_msearch"] => !index.starts_with('_') || *index == "_all",
        ["_plugins" | "_opendistro", "_ppl"]
        | ["_plugins" | "_opendistro", "_ppl", "_explain"]
        | ["_plugins", "_ml", "models", "_search"] => true,
        _ => false,
    }
}

/// Runs `answer` in a task of its own: dropping the returned future, as hyper does when a
/// connection or stream ends, leaves the task running.
async fn detached(
    answer: impl std::future::Future<Output = Response<FullBytesBody>> + Send + 'static,
) -> Response<FullBytesBody> {
    match tokio::spawn(answer).await {
        Ok(response) => response,
        Err(err) => match err.try_into_panic() {
            Ok(panic) => std::panic::resume_unwind(panic),
            // The runtime is shutting down.
            Err(_) => probe_response(StatusCode::SERVICE_UNAVAILABLE),
        },
    }
}

struct ResponseMeta<'a> {
    config: &'a HttpServerConfig,
    method: &'a Method,
    path: &'a str,
    is_head: bool,
    origin: Option<&'a str>,
    opaque_id: Option<&'a HeaderValue>,
    has_accept: bool,
    has_accept_encoding: bool,
    response_encoding: ContentEncoding,
    response_content_type: XContentType,
    pretty: bool,
    error_trace: bool,
    filter: Option<&'a FilterPath>,
    total_as_int: bool,
}

fn attach_common_headers(
    headers: &mut HeaderMap,
    config: &HttpServerConfig,
    origin: Option<&str>,
    opaque_id: Option<&HeaderValue>,
) {
    let version_val = HeaderValue::from_str(&config.quorix_version)
        .unwrap_or_else(|_| HeaderValue::from_static(QUORIX_CRATE_VERSION));
    headers.insert(HeaderName::from_static(QUORIX_VERSION_HEADER), version_val);

    if let Some(opaque) = opaque_id {
        headers.insert(HeaderName::from_static(X_OPAQUE_ID_HEADER), opaque.clone());
    }

    config.cors.apply_response_headers(origin, headers);
}

fn is_json_content_type(headers: &HeaderMap) -> bool {
    headers
        .get(CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|ct| {
            ct.split(';')
                .next()
                .unwrap_or(ct)
                .trim_ascii()
                .eq_ignore_ascii_case("application/json")
        })
}

fn finalize_response(
    mut response: Response<FullBytesBody>,
    meta: &ResponseMeta<'_>,
) -> Response<FullBytesBody> {
    attach_common_headers(
        response.headers_mut(),
        meta.config,
        meta.origin,
        meta.opaque_id,
    );

    if meta.is_head {
        if meta.has_accept_encoding {
            append_vary_header(response.headers_mut(), "Accept-Encoding");
        }
        *response.body_mut() = FullBytesBody::empty();
        return response;
    }

    let status = response.status();
    let (mut parts, body) = response.into_parts();
    let mut bytes = body.into_bytes();

    if !bytes.is_empty() && is_json_content_type(&parts.headers) {
        if meta.error_trace
            && (status.is_client_error() || status.is_server_error())
            && let Some(traced) = inject_error_trace(&bytes, meta.method, meta.path)
        {
            bytes = Bytes::from(traced);
            parts.headers.remove(CONTENT_LENGTH);
        }

        if meta.total_as_int
            && status.is_success()
            && let Some(rewritten) = crate::total_hits::rewrite_total_hits(&bytes)
        {
            bytes = Bytes::from(rewritten);
            parts.headers.remove(CONTENT_LENGTH);
        }

        if meta.filter.is_some()
            || (meta.pretty && meta.response_content_type == XContentType::Json)
        {
            let pretty = meta.pretty && meta.response_content_type == XContentType::Json;
            let transformed = match meta.filter {
                Some(filter) => filter.filter_json(&bytes, pretty),
                None => format_json_pretty(&bytes),
            };
            if let Ok(updated) = transformed {
                bytes = Bytes::from(updated);
                parts.headers.remove(CONTENT_LENGTH);
            }
        }

        if meta.response_content_type != XContentType::Json {
            match encode_from_json(meta.response_content_type, &bytes) {
                Ok(encoded) => {
                    bytes = Bytes::from(encoded);
                    parts
                        .headers
                        .insert(CONTENT_TYPE, meta.response_content_type.header_value());
                    parts.headers.remove(CONTENT_LENGTH);
                    if meta.has_accept {
                        append_vary_header(&mut parts.headers, "Accept");
                    }
                }
                Err(err) => {
                    let mut err_resp = error_response(&err);
                    attach_common_headers(
                        err_resp.headers_mut(),
                        meta.config,
                        meta.origin,
                        meta.opaque_id,
                    );
                    return err_resp;
                }
            }
        } else if meta.has_accept {
            append_vary_header(&mut parts.headers, "Accept");
        }
    }

    if !bytes.is_empty() && !parts.headers.contains_key(CONTENT_ENCODING) {
        if meta.response_encoding != ContentEncoding::Identity {
            match compress_response_body(meta.response_encoding, &bytes) {
                Ok(compressed) => {
                    bytes = Bytes::from(compressed);
                    parts
                        .headers
                        .insert(CONTENT_ENCODING, meta.response_encoding.header_value());
                    parts.headers.remove(CONTENT_LENGTH);
                    append_vary_header(&mut parts.headers, "Accept-Encoding");
                }
                Err(err) => {
                    let mut err_resp = err.into_response();
                    attach_common_headers(
                        err_resp.headers_mut(),
                        meta.config,
                        meta.origin,
                        meta.opaque_id,
                    );
                    return err_resp;
                }
            }
        } else if meta.has_accept_encoding {
            append_vary_header(&mut parts.headers, "Accept-Encoding");
        }
    }

    Response::from_parts(parts, FullBytesBody::new(bytes))
}

#[allow(clippy::too_many_arguments)]
async fn handle_request<H: HttpHandler + ?Sized>(
    req: Request<Incoming>,
    client_ip: std::net::IpAddr,
    router: PriorityDfaRouter,
    config: Arc<HttpServerConfig>,
    breakers: CircuitBreakerRegistry,
    handler: Arc<H>,
    ssl_state: Arc<crate::tls_handler::SecuritySslState>,
    security: crate::security_gate::HttpSecurityState,
    security_freshness_guard: Option<Arc<quorix_security::CoordinatorFreshnessGuard>>,
    observability: ObservabilityState,
) -> Response<FullBytesBody> {
    // Unauthenticated constant-work probe endpoints: no locks, allocations, auth, or metadata.
    if matches!(*req.method(), Method::GET | Method::HEAD) {
        match req.uri().path() {
            "/_quorix/live" => {
                return maybe_close_http1(probe_response(StatusCode::OK), req.version());
            }
            "/_quorix/ready" => {
                let status = if observability.ready.is_ready() {
                    StatusCode::OK
                } else {
                    StatusCode::SERVICE_UNAVAILABLE
                };
                return maybe_close_http1(probe_response(status), req.version());
            }
            _ => {}
        }
    }

    let req_start = std::time::Instant::now();
    let req_start_unix_ns = crate::otlp_tracer::current_time_unix_nano();
    let (parts, incoming) = req.into_parts();
    let incoming_trace = crate::otlp_tracer::extract_traceparent(&parts.headers);
    let server_trace = incoming_trace.map(|t| t.child()).or_else(|| {
        if observability.tracer.is_enabled() {
            Some(crate::otlp_tracer::W3cTraceTlv::generate_root())
        } else {
            None
        }
    });
    let version = parts.version;
    let is_head = parts.method == Method::HEAD;
    let origin = parts
        .headers
        .get(ORIGIN)
        .and_then(|v| v.to_str().ok())
        .map(str::to_owned);
    let opaque_id = parts.headers.get(X_OPAQUE_ID_HEADER).cloned();
    let has_accept = has_accept_header(&parts.headers);
    let has_accept_encoding = parts.headers.contains_key(ACCEPT_ENCODING);
    let response_encoding = negotiate_response_encoding(&parts.headers);
    let path = parts.uri.path().to_owned();

    let params = match GlobalQueryParams::parse(parts.uri.query(), &parts.headers) {
        Ok(parsed) => parsed,
        Err(err) => {
            let meta = ResponseMeta {
                config: &config,
                method: &parts.method,
                path: &path,
                is_head,
                origin: origin.as_deref(),
                opaque_id: opaque_id.as_ref(),
                has_accept,
                has_accept_encoding,
                response_encoding,
                response_content_type: XContentType::Json,
                pretty: false,
                error_trace: false,
                filter: None,
                total_as_int: false,
            };
            return maybe_close_http1(finalize_response(error_response(&err), &meta), version);
        }
    };

    let compiled_filter = match params.filter_path.as_deref() {
        Some(patterns) => match FilterPath::parse(patterns) {
            Ok(filter) => Some(filter),
            Err(err) => {
                let meta = ResponseMeta {
                    config: &config,
                    method: &parts.method,
                    path: &path,
                    is_head,
                    origin: origin.as_deref(),
                    opaque_id: opaque_id.as_ref(),
                    has_accept,
                    has_accept_encoding,
                    response_encoding,
                    response_content_type: XContentType::Json,
                    pretty: params.pretty,
                    error_trace: params.error_trace,
                    filter: None,
                    total_as_int: false,
                };
                return maybe_close_http1(finalize_response(error_response(&err), &meta), version);
            }
        },
        None => None,
    };

    let is_tabular_text_override = (path == "/_cat"
        || path.starts_with("/_cat/")
        || path == "/_list"
        || path.starts_with("/_list/"))
        && params.format.as_deref().is_some_and(|f| {
            let t = f.trim_ascii();
            t.eq_ignore_ascii_case("text") || t.eq_ignore_ascii_case("txt")
        });
    let is_sql_ppl_format_override = matches!(
        path.as_str(),
        "/_plugins/_sql" | "/_opendistro/_sql" | "/_plugins/_ppl" | "/_opendistro/_ppl"
    ) && params.format.as_deref().is_some_and(|f| {
        let t = f.trim_ascii();
        t.eq_ignore_ascii_case("jdbc")
            || t.eq_ignore_ascii_case("json")
            || t.eq_ignore_ascii_case("csv")
            || t.eq_ignore_ascii_case("raw")
            || t.eq_ignore_ascii_case("yaml")
            || t.eq_ignore_ascii_case("yml")
    });
    let is_observability_format_override = matches!(
        path.as_str(),
        "/_prometheus/metrics" | "/_quorix/debug/pprof/profile" | "/_quorix/debug/pprof/heap"
    );
    let initial_response_ct = if is_tabular_text_override
        || is_sql_ppl_format_override
        || is_observability_format_override
    {
        XContentType::Json
    } else {
        match negotiate_response_content_type(params.format.as_deref(), &parts.headers, None) {
            Ok(ct) => ct,
            Err(err) => {
                let meta = ResponseMeta {
                    config: &config,
                    method: &parts.method,
                    path: &path,
                    is_head,
                    origin: origin.as_deref(),
                    opaque_id: opaque_id.as_ref(),
                    has_accept,
                    has_accept_encoding,
                    response_encoding,
                    response_content_type: XContentType::Json,
                    pretty: params.pretty,
                    error_trace: params.error_trace,
                    filter: compiled_filter.as_ref(),
                    total_as_int: false,
                };
                return maybe_close_http1(finalize_response(error_response(&err), &meta), version);
            }
        }
    };

    let mut meta = ResponseMeta {
        config: &config,
        method: &parts.method,
        path: &path,
        is_head,
        origin: origin.as_deref(),
        opaque_id: opaque_id.as_ref(),
        has_accept,
        has_accept_encoding,
        response_encoding,
        response_content_type: initial_response_ct,
        pretty: params.pretty,
        error_trace: params.error_trace,
        filter: compiled_filter.as_ref(),
        total_as_int: params
            .extra
            .get("rest_total_hits_as_int")
            .is_some_and(|v| v == "true")
            && crate::total_hits::path_renders_hits(&path),
    };

    let Some(http_method) = HttpMethod::from_bytes(parts.method.as_str().as_bytes()) else {
        let reason = format!(
            "Unsupported HTTP method [{}] for uri [{}]",
            parts.method,
            parts.uri.path()
        );
        let envelope = OpenSearchErrorEnvelope {
            error: OpenSearchErrorBody::from_root_cause(
                RootCause::new("method_not_allowed_exception", reason),
                None,
            ),
            status: StatusCode::METHOD_NOT_ALLOWED.as_u16(),
        };
        return maybe_close_http1(
            finalize_response(error_envelope_response(&envelope), &meta),
            version,
        );
    };

    // An empty index list leaves `//` at the front of the path; it reads as `/`.
    let route_path: std::borrow::Cow<'_, str> = if parts.uri.path().starts_with("//") {
        std::borrow::Cow::Owned(format!("/{}", parts.uri.path().trim_start_matches('/')))
    } else {
        std::borrow::Cow::Borrowed(parts.uri.path())
    };
    let priority = crate::cluster_extra_handler::match_priority_route(http_method, &route_path);
    let matched = match priority.map(Ok).unwrap_or_else(|| {
        router
            .match_route(http_method, &route_path)
            .map(MatchedRoute::from_route_match)
    }) {
        Ok(m) => m,
        Err(err) => {
            if let Some(extra) =
                crate::knn_handler::match_knn_extra_route(http_method, parts.uri.path())
            {
                extra
            } else if let Some(extra) =
                crate::tls_handler::match_security_ssl_extra_route(http_method, parts.uri.path())
            {
                extra
            } else if let Some(extra) = crate::security_api_handler::match_security_api_extra_route(
                http_method,
                parts.uri.path(),
            ) {
                extra
            } else if let Some(extra) = crate::cluster_extra_handler::match_cluster_extra_route(
                http_method,
                parts.uri.path(),
            ) {
                extra
            } else if let Some(extra) =
                crate::sql_ppl_handler::match_sql_ppl_extra_route(http_method, parts.uri.path())
            {
                extra
            } else if let Some(extra) =
                crate::metrics_handler::match_prometheus_route(http_method, parts.uri.path())
            {
                extra
            } else if let Some(extra) =
                crate::pprof_handler::match_pprof_route(http_method, parts.uri.path())
            {
                extra
            } else if let Some(extra) =
                crate::admin_handler::match_plugin_extra_route(parts.uri.path())
            {
                extra
            } else {
                return maybe_close_http1(
                    finalize_response(route_error_response(err, &parts.method, &parts.uri), &meta),
                    version,
                );
            }
        }
    };

    if config.cors.enabled
        && parts.method == Method::OPTIONS
        && let Some(origin_str) = origin.as_deref()
    {
        let resp = match config.cors.preflight_response(origin_str, &parts.headers) {
            Ok(resp) => resp,
            Err(err) => error_response(&err),
        };
        return finalize_response(resp, &meta);
    }

    // Global fail-closed authentication/RBAC gate before reading bodies or dispatching handlers.
    let node_identity = security.node_identity_verified(&parts.headers);
    let gate = if node_identity {
        security.node_context(&parts.headers, matched.route.operation_group)
    } else {
        security
            .authenticate_and_authorize(&parts.headers, matched.route.operation_group, client_ip)
            .await
    };
    let security_context = match gate {
        Ok(context) => context,
        Err(resp) => {
            return maybe_close_http1(finalize_response(resp, &meta), version);
        }
    };
    let security_mode = security.mode();

    let mut matched = matched;
    if let Err(err) = crate::index_date_math::resolve_route(&mut matched) {
        return maybe_close_http1(finalize_response(error_response(&err), &meta), version);
    }

    if !node_identity
        && !params.extra.is_empty()
        && let Err(err) = crate::query_params::validate(
            matched.route.id,
            &path,
            matched.route.param_names,
            &params.extra,
        )
    {
        return maybe_close_http1(finalize_response(error_response(&err), &meta), version);
    }

    // Fail-closed coordinator staleness check before reading bodies or dispatching handlers.
    let verified_security_epoch = if let Some(guard) = security_freshness_guard.as_deref() {
        match guard.verify_fresh() {
            Ok(stamped) => Some(stamped.security_epoch),
            Err(err) => {
                let envelope = err.to_error_envelope();
                return maybe_close_http1(
                    finalize_response(error_envelope_response(&envelope), &meta),
                    version,
                );
            }
        }
    } else {
        None
    };

    let content_encoding = match parse_content_encoding(&parts.headers) {
        Ok(enc) => enc,
        Err(err) => {
            return maybe_close_http1(finalize_response(err.into_response(), &meta), version);
        }
    };

    let (wire_body, wire_reservation) = match tokio::time::timeout(
        config.body_read_timeout,
        read_bounded_body(
            &parts.headers,
            incoming,
            config.max_content_length,
            &breakers,
        ),
    )
    .await
    {
        Ok(Ok(pair)) => pair,
        Ok(Err(err)) => {
            return maybe_close_http1(finalize_response(err.into_response(), &meta), version);
        }
        Err(_) => {
            return maybe_close_http1(
                finalize_response(request_timeout_response(config.body_read_timeout), &meta),
                version,
            );
        }
    };

    let (decompressed_body, reservation) = match decompress_request_body(
        content_encoding,
        wire_body,
        config.max_content_length,
        &breakers,
        wire_reservation,
    ) {
        Ok(pair) => pair,
        Err(err) => {
            return maybe_close_http1(finalize_response(err.into_response(), &meta), version);
        }
    };

    let resolved = match resolve_request_body(
        &params,
        &parts.headers,
        &decompressed_body,
        reservation,
        config.max_content_length,
        &breakers,
    ) {
        Ok(resolved) => resolved,
        Err(err) => {
            return maybe_close_http1(finalize_response(err.into_response(), &meta), version);
        }
    };

    // Update response Content-Type negotiation to mirror request Content-Type when Accept is absent/*/*.
    if !is_sql_ppl_format_override
        && !is_observability_format_override
        && let Ok(negotiated_ct) = negotiate_response_content_type(
            params.format.as_deref(),
            &parts.headers,
            resolved.content_type,
        )
    {
        meta.response_content_type = negotiated_ct;
    }

    // Transcode CBOR/Smile/YAML request payloads into canonical UTF-8 JSON (or NDJSON for
    // multi-item endpoints) before invoking the handler.
    let effective_body = if !resolved.effective_body.is_empty() {
        let decode_fmt = match resolved.content_type {
            Some(SupportedContentType::Cbor) => Some(XContentType::Cbor),
            Some(SupportedContentType::Smile) => Some(XContentType::Smile),
            Some(SupportedContentType::Yaml) => Some(XContentType::Yaml),
            _ => None,
        };
        if let Some(fmt) = decode_fmt {
            let is_stream_op = matches!(
                matched.route.operation_group,
                "bulk" | "bulk_stream" | "msearch"
            );
            let decoded = if is_stream_op {
                decode_stream_to_ndjson(fmt, &resolved.effective_body)
            } else {
                decode_to_json(fmt, &resolved.effective_body)
            };
            match decoded {
                Ok(json_bytes) => Bytes::from(json_bytes),
                Err(err) => {
                    return maybe_close_http1(
                        finalize_response(error_response(&err), &meta),
                        version,
                    );
                }
            }
        } else {
            resolved.effective_body
        }
    } else {
        resolved.effective_body
    };

    let operation_group = matched.route.operation_group;
    let method_for_metrics = parts.method.clone();
    let path_for_metrics = path.clone();

    // Scope `ctx` strictly so `_in_flight_reservation` drops BEFORE response bytes are finalized.
    let mut response = {
        let mut headers = parts.headers;
        // The identity of a node is never taken from the wire: the headers are removed, and put
        // back (with a mark instead of the secret) only on a request that carried the secret.
        let user_of_node = headers.remove(crate::cluster_service::NODE_USER_HEADER);
        headers.remove(crate::cluster_service::NODE_IDENTITY_HEADER);
        if node_identity {
            headers.insert(
                crate::cluster_service::NODE_IDENTITY_HEADER,
                HeaderValue::from_static("1"),
            );
            if let Some(user) = user_of_node {
                headers.insert(crate::cluster_service::NODE_USER_HEADER, user);
            }
        }
        let node_call = security.node_call_verified(&headers);
        if !node_identity && !node_call {
            headers.remove(crate::cluster_service::GENERATED_ID_HEADER);
            headers.remove(crate::cluster_service::GENERATED_IDS_HEADER);
            headers.remove(crate::cluster_service::PIPELINE_DONE_HEADER);
            headers.remove(crate::cluster_service::RESIZE_COPY_HEADER);
            headers.remove(crate::remote_search::FILTERS_HEADER);
            headers.remove(crate::sql_remote::SQL_STEP_HEADER);
        }
        if security_mode == crate::security_gate::HttpSecurityMode::Enforced {
            // Never trust client-supplied identity headers in enforced security mode.
            for name in [
                "x-quorix-principal",
                "x-quorix-user",
                "x-quorix-roles",
                "x-quorix-backend-roles",
            ] {
                headers.remove(name);
            }
        }
        let ctx = HttpRequestContext {
            method: parts.method.clone(),
            uri: parts.uri,
            version,
            headers,
            matched,
            query: params,
            body: decompressed_body,
            effective_body,
            content_encoding,
            content_type: resolved.content_type,
            security_epoch: verified_security_epoch,
            security_context,
            security_mode,
            _in_flight_reservation: resolved.reservation,
        };
        if observability.profiler.is_active() {
            let stack = format!("quorix_http::handle_request;{operation_group}");
            observability.profiler.record_sample(&stack);
        }
        if operation_group == "observability.prometheus_metrics" {
            crate::metrics_handler::handle_prometheus_metrics(
                &ctx.headers,
                &observability.security,
                &config.handshake.cluster_name,
                &config.handshake.name,
                &breakers,
                &observability.metrics,
                observability.engine.as_ref(),
            )
        } else if operation_group == "observability.pprof_profile" {
            crate::pprof_handler::handle_pprof_profile(
                &ctx.headers,
                &ctx.query.extra,
                ctx.query.format.as_deref(),
                &observability.security,
                &observability.profiler,
            )
            .await
        } else if operation_group == "observability.pprof_heap" {
            crate::pprof_handler::handle_pprof_heap(
                &ctx.headers,
                &ctx.query.extra,
                ctx.query.format.as_deref(),
                &observability.security,
                &breakers,
                &observability.metrics,
                observability.engine.as_ref(),
            )
        } else if let Some(ssl_resp) =
            crate::tls_handler::handle_security_ssl_route(&ctx, &ssl_state)
        {
            ssl_resp
        } else {
            handler.handle(ctx).await
        }
    };

    let elapsed = req_start.elapsed();
    observability
        .metrics
        .record_http_request(&method_for_metrics, response.status());
    if matches!(operation_group, "search" | "msearch" | "count") {
        observability.metrics.record_search(elapsed);
    }

    if let Some(trace) = server_trace {
        crate::otlp_tracer::inject_traceparent(response.headers_mut(), &trace);
        if observability.tracer.is_enabled() {
            let end_unix_ns = crate::otlp_tracer::current_time_unix_nano().max(req_start_unix_ns);
            let status_code = if response.status().is_server_error() {
                2
            } else {
                1
            };
            let child_trace = trace.child();
            let mid_unix_ns =
                req_start_unix_ns.saturating_add(end_unix_ns.saturating_sub(req_start_unix_ns) / 2);
            observability
                .tracer
                .record_span(crate::otlp_tracer::OtlpSpan {
                    trace_id: child_trace.trace_id,
                    span_id: child_trace.span_id,
                    parent_span_id: Some(trace.span_id),
                    name: format!("quorix.handler.{operation_group}"),
                    kind: 1,
                    start_time_unix_nano: req_start_unix_ns,
                    end_time_unix_nano: mid_unix_ns.max(req_start_unix_ns),
                    attributes: vec![
                        (
                            "quorix.operation_group".to_owned(),
                            operation_group.to_owned(),
                        ),
                        ("http.target".to_owned(), path_for_metrics.clone()),
                    ],
                    status_code,
                    status_message: None,
                });
            observability
                .tracer
                .record_span(crate::otlp_tracer::OtlpSpan {
                    trace_id: trace.trace_id,
                    span_id: trace.span_id,
                    parent_span_id: incoming_trace.map(|t| t.span_id),
                    name: format!("HTTP {method_for_metrics} {path_for_metrics}"),
                    kind: 2,
                    start_time_unix_nano: req_start_unix_ns,
                    end_time_unix_nano: end_unix_ns,
                    attributes: vec![
                        (
                            "http.method".to_owned(),
                            method_for_metrics.as_str().to_owned(),
                        ),
                        ("http.target".to_owned(), path_for_metrics),
                        (
                            "http.status_code".to_owned(),
                            response.status().as_u16().to_string(),
                        ),
                    ],
                    status_code,
                    status_message: None,
                });
        }
    }

    if let Some(epoch) = verified_security_epoch
        && let Ok(val) = HeaderValue::from_str(&epoch.to_string())
    {
        response
            .headers_mut()
            .insert(HeaderName::from_static(QUORIX_SECURITY_EPOCH_HEADER), val);
    }

    finalize_response(response, &meta)
}

/// Marks early-rejection HTTP/1.x responses with `Connection: close` so hyper does not attempt
/// to keep alive a socket with an unread request body. Never sets `Connection` on HTTP/2
/// (prohibited by RFC 9113 §8.2.2).
fn probe_response(status: StatusCode) -> Response<FullBytesBody> {
    let mut resp = Response::new(FullBytesBody::empty());
    *resp.status_mut() = status;
    resp
}

fn maybe_close_http1(
    mut response: Response<FullBytesBody>,
    version: Version,
) -> Response<FullBytesBody> {
    if version != Version::HTTP_2 {
        response
            .headers_mut()
            .insert(CONNECTION, HeaderValue::from_static("close"));
    }
    response
}

#[cfg(test)]
pub(crate) fn test_request_context(
    method: Method,
    uri: &str,
    matched: MatchedRoute,
) -> HttpRequestContext {
    HttpRequestContext {
        method,
        uri: uri.parse().expect("valid test URI"),
        version: Version::HTTP_11,
        headers: HeaderMap::new(),
        matched,
        query: GlobalQueryParams::default(),
        body: Bytes::new(),
        effective_body: Bytes::new(),
        content_encoding: ContentEncoding::Identity,
        content_type: None,
        security_epoch: None,
        security_context: SecurityContext::unrestricted(),
        security_mode: crate::security_gate::HttpSecurityMode::Disabled,
        _in_flight_reservation: None,
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use quorix_common::BreakerLimits;
    use tokio::sync::mpsc;

    use super::*;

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

    fn test_breakers(parent: u64, in_flight: u64) -> CircuitBreakerRegistry {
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

    #[cfg(not(miri))] // Miri has no kqueue/epoll or OS sockets
    #[tokio::test]
    async fn content_length_over_limit_rejects_without_polling_frames() {
        let breakers = test_breakers(1024 * 1024, 1024 * 1024);
        let (tx, rx) = mpsc::channel(4);
        let pulled = Arc::new(AtomicUsize::new(0));
        let pulled_clone = Arc::clone(&pulled);

        struct CountingBody {
            rx: mpsc::Receiver<Bytes>,
            pulled: Arc<AtomicUsize>,
        }
        impl Body for CountingBody {
            type Data = Bytes;
            type Error = Infallible;
            fn poll_frame(
                mut self: Pin<&mut Self>,
                cx: &mut Context<'_>,
            ) -> Poll<Option<Result<Frame<Self::Data>, Self::Error>>> {
                self.pulled.fetch_add(1, Ordering::Relaxed);
                self.rx
                    .poll_recv(cx)
                    .map(|opt| opt.map(|chunk| Ok(Frame::data(chunk))))
            }
        }

        let mut headers = HeaderMap::new();
        headers.insert(CONTENT_LENGTH, HeaderValue::from_static("5000"));
        let err = read_bounded_body(
            &headers,
            CountingBody {
                rx,
                pulled: pulled_clone,
            },
            1024,
            &breakers,
        )
        .await
        .expect_err("must reject oversized Content-Length");

        assert!(matches!(
            err,
            BodyReadError::PayloadTooLarge {
                wanted: 5000,
                limit: 1024
            }
        ));
        assert_eq!(pulled.load(Ordering::Relaxed), 0);
        assert!(tx.is_closed(), "incoming body must be dropped immediately");
        assert_eq!(breakers.estimated_bytes(BreakerKind::InFlightRequests), 0);
        assert_eq!(breakers.estimated_bytes(BreakerKind::Parent), 0);
    }

    #[cfg(not(miri))] // Miri has no kqueue/epoll or OS sockets
    #[tokio::test]
    async fn declared_content_length_is_not_pre_reserved_against_breaker() {
        // Breaker limit is far below the untrusted declared Content-Length. Old behavior reserved
        // the declared length upfront and rejected immediately with 429; new behavior only
        // accounts decoded bytes incrementally as chunks arrive.
        let breakers = test_breakers(64, 64);
        let (tx, rx) = mpsc::channel(4);
        let sender = tokio::spawn(async move {
            tx.send(Bytes::from_static(b"12345678"))
                .await
                .expect("send chunk");
            // Drop sender to EOF after 8 bytes.
        });
        let mut headers = HeaderMap::new();
        headers.insert(CONTENT_LENGTH, HeaderValue::from_static("1000"));
        let (body, reservation) =
            read_bounded_body(&headers, ChannelBody { rx }, 10_000, &breakers)
                .await
                .expect("must not pre-reserve untrusted Content-Length");
        sender.await.expect("sender");
        assert_eq!(&body[..], b"12345678");
        assert_eq!(breakers.estimated_bytes(BreakerKind::InFlightRequests), 8);
        assert_eq!(breakers.estimated_bytes(BreakerKind::Parent), 8);
        drop(reservation);
        assert_eq!(breakers.estimated_bytes(BreakerKind::InFlightRequests), 0);
        assert_eq!(breakers.estimated_bytes(BreakerKind::Parent), 0);
    }

    #[cfg(not(miri))] // Miri has no kqueue/epoll or OS sockets
    #[tokio::test]
    async fn streaming_body_stops_at_first_overflowing_chunk() {
        let breakers = test_breakers(1024 * 1024, 1024 * 1024);
        let (tx, rx) = mpsc::channel(1);
        let sent = Arc::new(AtomicUsize::new(0));
        let sent_clone = Arc::clone(&sent);

        let producer = tokio::spawn(async move {
            for _ in 0..100 {
                if tx.send(Bytes::from(vec![b'x'; 512])).await.is_err() {
                    break;
                }
                sent_clone.fetch_add(1, Ordering::Relaxed);
            }
        });

        let headers = HeaderMap::new();
        let err = read_bounded_body(&headers, ChannelBody { rx }, 1024, &breakers)
            .await
            .expect_err("must reject overflowing stream");
        producer.await.expect("producer join");

        assert!(matches!(
            err,
            BodyReadError::PayloadTooLarge {
                wanted: 1536,
                limit: 1024
            }
        ));
        assert!(
            sent.load(Ordering::Relaxed) <= 5,
            "stream kept sending too many chunks: {}",
            sent.load(Ordering::Relaxed)
        );
        assert_eq!(breakers.estimated_bytes(BreakerKind::InFlightRequests), 0);
        assert_eq!(breakers.estimated_bytes(BreakerKind::Parent), 0);
    }

    #[cfg(not(miri))] // Miri has no kqueue/epoll or OS sockets
    #[tokio::test]
    async fn invalid_and_conflicting_content_length_rejected() {
        let breakers = test_breakers(1024, 1024);
        let mut headers = HeaderMap::new();
        headers.append(CONTENT_LENGTH, HeaderValue::from_static("10"));
        headers.append(CONTENT_LENGTH, HeaderValue::from_static("20"));
        let err = read_bounded_body(&headers, FullBytesBody::empty(), 1024, &breakers)
            .await
            .expect_err("conflicting Content-Length must fail");
        assert!(matches!(err, BodyReadError::InvalidContentLength(_)));

        let mut bad = HeaderMap::new();
        bad.insert(CONTENT_LENGTH, HeaderValue::from_static("+10"));
        let err = read_bounded_body(&bad, FullBytesBody::empty(), 1024, &breakers)
            .await
            .expect_err("signed Content-Length must fail");
        assert!(matches!(err, BodyReadError::InvalidContentLength(_)));
    }

    #[cfg(not(miri))]
    #[tokio::test]
    async fn probes_bypass_auth_and_return_empty_bodies() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let ready = Arc::new(ReadinessFlag::new(false));
        let cfg = HttpServerConfig::default()
            .with_bind_addr("127.0.0.1:0".parse().expect("addr"))
            .with_security_mode(crate::security_gate::HttpSecurityMode::Enforced);
        let server = QuorixHttpServer::bind(cfg, test_breakers(1024 * 1024, 1024 * 1024))
            .await
            .expect("bind")
            .with_readiness_flag(Arc::clone(&ready));
        let addr = server.local_addr();
        let handle = server.start_default();

        async fn send(addr: SocketAddr, req: &str) -> String {
            let mut stream = tokio::net::TcpStream::connect(addr).await.expect("connect");
            stream.write_all(req.as_bytes()).await.expect("write");
            let mut buf = Vec::new();
            stream.read_to_end(&mut buf).await.expect("read");
            String::from_utf8(buf).expect("utf8")
        }

        let live = send(
            addr,
            "GET /_quorix/live HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n",
        )
        .await;
        let (live_head, live_body) = live.split_once("\r\n\r\n").expect("split");
        assert!(live_head.starts_with("HTTP/1.1 200"), "{live_head}");
        assert!(live_body.is_empty(), "live body must be empty: {live_body}");
        assert!(!live_head.to_ascii_lowercase().contains("www-authenticate"));

        let not_ready = send(
            addr,
            "GET /_quorix/ready HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n",
        )
        .await;
        let (nr_head, nr_body) = not_ready.split_once("\r\n\r\n").expect("split");
        assert!(nr_head.starts_with("HTTP/1.1 503"), "{nr_head}");
        assert!(nr_body.is_empty(), "ready body must be empty: {nr_body}");

        ready.set_ready(true);
        let ok = send(
            addr,
            "GET /_quorix/ready HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n",
        )
        .await;
        let (ok_head, ok_body) = ok.split_once("\r\n\r\n").expect("split");
        assert!(ok_head.starts_with("HTTP/1.1 200"), "{ok_head}");
        assert!(ok_body.is_empty(), "ready body must be empty: {ok_body}");

        let head_ready = send(
            addr,
            "HEAD /_quorix/ready HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n",
        )
        .await;
        assert!(head_ready.starts_with("HTTP/1.1 200"), "{head_ready}");

        // Once stopped for shutdown, late set_ready(true) must never re-open readiness.
        ready.stop();
        ready.set_ready(true);
        assert!(ready.is_stopped());
        let stopped = send(
            addr,
            "GET /_quorix/ready HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n",
        )
        .await;
        assert!(stopped.starts_with("HTTP/1.1 503"), "{stopped}");

        let post_ready = send(
            addr,
            "POST /_quorix/ready HTTP/1.1\r\nHost: x\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
        )
        .await;
        assert!(
            !post_ready.starts_with("HTTP/1.1 200"),
            "POST must not bypass auth: {post_ready}"
        );

        let root = send(
            addr,
            "GET / HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n",
        )
        .await;
        assert!(
            root.starts_with("HTTP/1.1 401"),
            "root must still require auth: {root}"
        );

        handle.shutdown_and_wait().await.expect("shutdown");
    }
}
