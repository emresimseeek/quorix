//! Shared HTTP wire types (`FullBytesBody`, `MatchedRoute`, `OwnedPathParam`) and JSON/error
//! response builders used below the `QuorixHttpServer` accept loop.

use std::convert::Infallible;
use std::pin::Pin;
use std::task::{Context, Poll};
use std::time::Duration;

use hyper::body::{Body, Bytes, Frame, SizeHint};
use hyper::header::{CONTENT_TYPE, HeaderValue};
use hyper::{Method, Response, StatusCode};
use quorix_common::{OpenSearchErrorBody, OpenSearchErrorEnvelope, QuorixError, RootCause};
use quorix_http_codec::filter_path::format_json_pretty;
use quorix_http_router::router::{MethodMask, RouteDef, RouteMatch};
use serde::Serialize;

pub const QUORIX_SECURITY_EPOCH_HEADER: &str = "x-quorix-security-epoch";

pub const JSON_CONTENT_TYPE: &str = "application/json; charset=UTF-8";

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

pub fn format_error_trace(
    envelope: &OpenSearchErrorEnvelope,
    method: &Method,
    path: &str,
) -> String {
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

pub fn serialize_error_envelope_with_options(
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

pub fn inject_error_trace(body_bytes: &[u8], method: &Method, path: &str) -> Option<Vec<u8>> {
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

/// Converts a [`QuorixError`] directly via [`QuorixError::to_envelope`] without
/// handler-specific exception retyping.
#[must_use]
pub fn basic_error_response(err: &QuorixError) -> Response<FullBytesBody> {
    error_envelope_response(&err.to_envelope())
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
