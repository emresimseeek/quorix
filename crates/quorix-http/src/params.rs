//! Global OpenSearch query parameters, strict `GET`-body / `?source=` / `Content-Type`
//! contract enforcement, `X-Opaque-Id`, and CORS configuration.

use std::collections::BTreeMap;
use std::error::Error;
use std::fmt;

use hyper::body::Bytes;
use hyper::header::{
    ACCESS_CONTROL_ALLOW_CREDENTIALS, ACCESS_CONTROL_ALLOW_HEADERS, ACCESS_CONTROL_ALLOW_METHODS,
    ACCESS_CONTROL_ALLOW_ORIGIN, ACCESS_CONTROL_MAX_AGE, ACCESS_CONTROL_REQUEST_HEADERS,
    CONTENT_TYPE, HeaderValue,
};
use hyper::{HeaderMap, Response, StatusCode};
use quorix_common::{
    BreakerKind, CircuitBreakerRegistry, MemoryReservation, QuorixError, QuorixResult,
};

use crate::compression::append_vary_header;
use crate::server::{FullBytesBody, error_response, payload_too_large_response};

/// Canonical header echoed verbatim on both success and error responses.
pub const X_OPAQUE_ID_HEADER: &str = "x-opaque-id";

/// Default CORS `Access-Control-Allow-Methods` value.
pub const DEFAULT_CORS_ALLOW_METHODS: &str = "OPTIONS, HEAD, GET, POST, PUT, DELETE, PATCH";

/// Default CORS `Access-Control-Allow-Headers` value.
pub const DEFAULT_CORS_ALLOW_HEADERS: &str =
    "X-Requested-With, Content-Type, Content-Length, Authorization, X-Opaque-Id";

/// Default CORS preflight cache lifetime in seconds (20 days).
pub const DEFAULT_CORS_MAX_AGE_SECS: u64 = 1_728_000;

/// Supported request payload media types.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SupportedContentType {
    /// `application/json`
    Json,
    /// `application/x-ndjson` or `application/ndjson`
    Ndjson,
    /// `application/cbor`
    Cbor,
    /// `application/smile`
    Smile,
    /// `application/yaml` / `application/x-yaml` / `text/yaml`
    Yaml,
}

impl SupportedContentType {
    /// Canonical media type string for this variant.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Json => "application/json",
            Self::Ndjson => "application/x-ndjson",
            Self::Cbor => "application/cbor",
            Self::Smile => "application/smile",
            Self::Yaml => "application/yaml",
        }
    }
}

impl fmt::Display for SupportedContentType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Percent-decodes an `application/x-www-form-urlencoded` query key or value
/// (`+` -> `' '`, `%XX` -> raw byte, strict UTF-8 validation).
pub fn percent_decode_query_component(raw: &str) -> QuorixResult<String> {
    let bytes = raw.as_bytes();
    if !bytes.contains(&b'%') && !bytes.contains(&b'+') {
        return Ok(raw.to_owned());
    }

    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'+' => {
                out.push(b' ');
                i += 1;
            }
            b'%' => {
                let hi = *bytes
                    .get(i + 1)
                    .and_then(|b| hex_digit(*b).map(|_| b))
                    .ok_or_else(|| QuorixError::IllegalArgument {
                        reason: format!("invalid percent-encoding in query parameter [{raw}]"),
                    })?;
                let lo = *bytes
                    .get(i + 2)
                    .and_then(|b| hex_digit(*b).map(|_| b))
                    .ok_or_else(|| QuorixError::IllegalArgument {
                        reason: format!("invalid percent-encoding in query parameter [{raw}]"),
                    })?;
                let decoded = (hex_digit(hi).unwrap_or(0) << 4) | hex_digit(lo).unwrap_or(0);
                out.push(decoded);
                i += 3;
            }
            b => {
                out.push(b);
                i += 1;
            }
        }
    }

    String::from_utf8(out).map_err(|_| QuorixError::IllegalArgument {
        reason: format!("query parameter [{raw}] is not valid UTF-8 after decoding"),
    })
}

#[inline]
const fn hex_digit(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

/// Parsed global OpenSearch REST query parameters and `X-Opaque-Id` header.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GlobalQueryParams {
    /// Pretty-print JSON responses (`?pretty` or `?pretty=true`).
    pub pretty: bool,
    /// Return human-readable statistical fields (`default: true`).
    pub human: bool,
    /// Optional `filter_path` include/exclude patterns.
    pub filter_path: Option<Vec<String>>,
    /// Include diagnostic stack trace on error responses (`?error_trace` or `?error_trace=true`).
    pub error_trace: bool,
    /// Optional response format hint (`?format=json`, etc.).
    pub format: Option<String>,
    /// Optional inline request body passed via `?source=...`.
    pub source: Option<String>,
    /// Media type accompanying `?source=` (`?source_content_type=...`).
    pub source_content_type: Option<String>,
    /// Verbatim `X-Opaque-Id` request header echoed on responses.
    pub opaque_id: Option<String>,
    /// Remaining endpoint-specific query parameters.
    pub extra: BTreeMap<String, String>,
}

impl Default for GlobalQueryParams {
    fn default() -> Self {
        Self {
            pretty: false,
            human: true,
            filter_path: None,
            error_trace: false,
            format: None,
            source: None,
            source_content_type: None,
            opaque_id: None,
            extra: BTreeMap::new(),
        }
    }
}

impl GlobalQueryParams {
    /// Parses global parameters from an optional URI query string and request headers.
    pub fn parse(query: Option<&str>, headers: &HeaderMap) -> QuorixResult<Self> {
        let mut params = Self::default();
        if let Some(raw_opaque) = headers.get(X_OPAQUE_ID_HEADER)
            && let Ok(val) = raw_opaque.to_str()
        {
            params.opaque_id = Some(val.to_owned());
        }

        let Some(query_str) = query else {
            return Ok(params);
        };

        let mut filter_patterns: Vec<String> = Vec::new();
        for pair in query_str.split('&') {
            if pair.is_empty() {
                continue;
            }
            let (raw_key, raw_val) = match pair.split_once('=') {
                Some((k, v)) => (k, Some(v)),
                None => (pair, None),
            };
            let key = percent_decode_query_component(raw_key)?;
            let val = match raw_val {
                Some(v) => Some(percent_decode_query_component(v)?),
                None => None,
            };

            match key.as_str() {
                "pretty" => params.pretty = parse_bool_flag("pretty", val.as_deref())?,
                "human" => params.human = parse_bool_flag("human", val.as_deref())?,
                "error_trace" => {
                    params.error_trace = parse_bool_flag("error_trace", val.as_deref())?;
                }
                "filter_path" => {
                    if let Some(raw_patterns) = val {
                        for item in raw_patterns.split(',') {
                            if !item.is_empty() {
                                filter_patterns.push(item.to_owned());
                            }
                        }
                    }
                }
                "format" => params.format = Some(val.unwrap_or_default()),
                "source" => params.source = Some(val.unwrap_or_default()),
                "source_content_type" => params.source_content_type = Some(val.unwrap_or_default()),
                _ => {
                    params.extra.insert(key, val.unwrap_or_default());
                }
            }
        }

        if !filter_patterns.is_empty() {
            params.filter_path = Some(filter_patterns);
        }

        Ok(params)
    }

    /// Parses global parameters from a raw query string (without headers).
    pub fn parse_query_string(query: &str) -> QuorixResult<Self> {
        Self::parse(Some(query), &HeaderMap::new())
    }

    /// Looks up a non-global endpoint-specific query parameter by decoded key name.
    #[must_use]
    pub fn extra_param(&self, key: &str) -> Option<&str> {
        self.extra.get(key).map(String::as_str)
    }
}

fn parse_bool_flag(name: &str, value: Option<&str>) -> QuorixResult<bool> {
    match value {
        None | Some("") | Some("true") => Ok(true),
        Some("false") => Ok(false),
        Some(other) => Err(QuorixError::IllegalArgument {
            reason: format!(
                "Failed to parse value [{other}] as only [true] or [false] are allowed for parameter [{name}]"
            ),
        }),
    }
}

/// Validates a raw media type string (ignoring optional `; charset=...` parameters).
pub fn parse_supported_content_type(raw: &str) -> QuorixResult<SupportedContentType> {
    let essence = raw.split(';').next().unwrap_or(raw).trim_ascii();
    if essence.eq_ignore_ascii_case("application/json") {
        Ok(SupportedContentType::Json)
    } else if essence.eq_ignore_ascii_case("application/x-ndjson")
        || essence.eq_ignore_ascii_case("application/ndjson")
    {
        Ok(SupportedContentType::Ndjson)
    } else if essence.eq_ignore_ascii_case("application/cbor") {
        Ok(SupportedContentType::Cbor)
    } else if essence.eq_ignore_ascii_case("application/smile") {
        Ok(SupportedContentType::Smile)
    } else if essence.eq_ignore_ascii_case("application/yaml")
        || essence.eq_ignore_ascii_case("application/x-yaml")
        || essence.eq_ignore_ascii_case("text/yaml")
    {
        Ok(SupportedContentType::Yaml)
    } else {
        Err(QuorixError::NotAcceptable {
            reason: format!("Content-Type header [{raw}] is not supported"),
        })
    }
}

/// Validates the HTTP `Content-Type` header for requests carrying a non-empty body.
pub fn validate_http_content_type(headers: &HeaderMap) -> QuorixResult<SupportedContentType> {
    let mut parsed: Option<SupportedContentType> = None;
    let mut count = 0usize;
    for raw in headers.get_all(CONTENT_TYPE) {
        count += 1;
        let s = raw.to_str().map_err(|_| QuorixError::NotAcceptable {
            reason: "Content-Type header is not valid ASCII".to_owned(),
        })?;
        let ct = parse_supported_content_type(s)?;
        match parsed {
            None => parsed = Some(ct),
            Some(prev) if prev == ct => {}
            Some(_) => {
                return Err(QuorixError::NotAcceptable {
                    reason: format!("conflicting Content-Type header [{s}]"),
                });
            }
        }
    }

    if count == 0 {
        return Err(QuorixError::NotAcceptable {
            reason: "Content-Type header [null] is not supported".to_owned(),
        });
    }

    parsed.ok_or_else(|| QuorixError::NotAcceptable {
        reason: "Content-Type header [null] is not supported".to_owned(),
    })
}

/// Outcome of resolving `effective_body` under the HTTP body / `?source=` rules.
#[derive(Debug)]
pub struct ResolvedRequestBody {
    /// Effective payload bytes (either decompressed HTTP body or `?source=` payload).
    pub effective_body: Bytes,
    /// Validated media type when `effective_body` is non-empty (or `?source=` was supplied).
    pub content_type: Option<SupportedContentType>,
    /// Active breaker reservation accounting `effective_body` bytes.
    pub reservation: Option<MemoryReservation>,
}

/// Error returned by [`resolve_request_body`].
#[derive(Debug)]
pub enum BodyResolutionError {
    /// OpenSearch domain error (`400`, `406`, `429`).
    Quorix(QuorixError),
    /// `?source=` payload exceeded `max_content_length` (`413`).
    PayloadTooLarge { wanted: u64, limit: u64 },
}

impl BodyResolutionError {
    /// Converts this resolution failure into an OpenSearch-compatible HTTP error response.
    #[must_use]
    pub fn into_response(self) -> Response<FullBytesBody> {
        match self {
            Self::Quorix(err) => error_response(&err),
            Self::PayloadTooLarge { wanted, limit } => payload_too_large_response(wanted, limit),
        }
    }
}

impl From<QuorixError> for BodyResolutionError {
    fn from(err: QuorixError) -> Self {
        Self::Quorix(err)
    }
}

impl fmt::Display for BodyResolutionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Quorix(err) => write!(f, "{err}"),
            Self::PayloadTooLarge { wanted, limit } => write!(
                f,
                "source query parameter ({wanted} bytes) exceeds limit ({limit} bytes)"
            ),
        }
    }
}

impl Error for BodyResolutionError {}

/// Enforces rules combining HTTP body and `?source=` / `source_content_type`:
/// - `GET` requests with non-empty bodies are allowed.
/// - Simultaneous `?source=` and non-empty HTTP body -> `400 illegal_argument_exception`.
/// - `?source=` without `source_content_type` -> `406 not_acceptable_exception`.
/// - Non-empty body or `?source=` with missing/unsupported media type -> `406 not_acceptable_exception`.
pub fn resolve_request_body(
    params: &GlobalQueryParams,
    headers: &HeaderMap,
    http_body: &Bytes,
    existing_reservation: Option<MemoryReservation>,
    max_content_length: u64,
    breakers: &CircuitBreakerRegistry,
) -> Result<ResolvedRequestBody, BodyResolutionError> {
    if params.source.is_some() && !http_body.is_empty() {
        return Err(QuorixError::IllegalArgument {
            reason: "request cannot contain both [source] query parameter and HTTP request body"
                .to_owned(),
        }
        .into());
    }

    if let Some(source) = &params.source {
        let raw_ct = params
            .source_content_type
            .as_deref()
            .filter(|s| !s.trim_ascii().is_empty())
            .ok_or_else(|| QuorixError::NotAcceptable {
                reason: "When specifying the [source] query parameter, the [source_content_type] parameter must also be specified".to_owned(),
            })?;
        let ct = parse_supported_content_type(raw_ct)?;
        let len = source.len() as u64;
        if len > max_content_length {
            return Err(BodyResolutionError::PayloadTooLarge {
                wanted: len,
                limit: max_content_length,
            });
        }
        let reservation = if len > 0 {
            Some(breakers.reserve(BreakerKind::InFlightRequests, len)?)
        } else {
            None
        };
        drop(existing_reservation);
        return Ok(ResolvedRequestBody {
            effective_body: Bytes::from(source.as_bytes().to_vec()),
            content_type: Some(ct),
            reservation,
        });
    }

    if !http_body.is_empty() {
        let ct = validate_http_content_type(headers)?;
        return Ok(ResolvedRequestBody {
            effective_body: http_body.clone(),
            content_type: Some(ct),
            reservation: existing_reservation,
        });
    }

    Ok(ResolvedRequestBody {
        effective_body: Bytes::new(),
        content_type: None,
        reservation: existing_reservation,
    })
}

/// Configurable CORS policy for `OPTIONS` preflight and regular cross-origin responses.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CorsConfig {
    /// Whether CORS headers and preflight responses are enabled (default `false`).
    pub enabled: bool,
    /// Allowed origin values (`["*"]` permits any origin).
    pub allow_origin: Vec<String>,
    /// Value emitted for `Access-Control-Allow-Methods`.
    pub allow_methods: String,
    /// Value emitted for `Access-Control-Allow-Headers` (`"*"` echoes request headers).
    pub allow_headers: String,
    /// Preflight cache duration in seconds (`Access-Control-Max-Age`).
    pub max_age_secs: u64,
    /// Whether `Access-Control-Allow-Credentials: true` is emitted.
    pub allow_credentials: bool,
}

impl Default for CorsConfig {
    fn default() -> Self {
        Self::disabled()
    }
}

impl CorsConfig {
    /// Returns a disabled CORS configuration (secure default).
    #[must_use]
    pub fn disabled() -> Self {
        Self {
            enabled: false,
            allow_origin: vec!["*".to_owned()],
            allow_methods: DEFAULT_CORS_ALLOW_METHODS.to_owned(),
            allow_headers: DEFAULT_CORS_ALLOW_HEADERS.to_owned(),
            max_age_secs: DEFAULT_CORS_MAX_AGE_SECS,
            allow_credentials: false,
        }
    }

    /// Returns a permissive CORS configuration allowing any origin without credentials.
    #[must_use]
    pub fn permissive() -> Self {
        Self::disabled().with_enabled(true)
    }

    /// Returns an enabled CORS configuration allowing only the specified exact origins.
    #[must_use]
    pub fn with_origins(origins: Vec<String>) -> Self {
        Self::disabled()
            .with_enabled(true)
            .with_allow_origin(origins)
    }

    /// Enables or disables CORS handling.
    #[must_use]
    pub const fn with_enabled(mut self, enabled: bool) -> Self {
        self.enabled = enabled;
        self
    }

    /// Replaces the allowed origin list.
    #[must_use]
    pub fn with_allow_origin(mut self, origins: Vec<String>) -> Self {
        self.allow_origin = origins;
        self
    }

    /// Replaces `Access-Control-Allow-Methods`.
    #[must_use]
    pub fn with_allow_methods(mut self, allow_methods: impl Into<String>) -> Self {
        self.allow_methods = allow_methods.into();
        self
    }

    /// Replaces `Access-Control-Allow-Headers`.
    #[must_use]
    pub fn with_allow_headers(mut self, allow_headers: impl Into<String>) -> Self {
        self.allow_headers = allow_headers.into();
        self
    }

    /// Replaces `Access-Control-Max-Age` in seconds.
    #[must_use]
    pub const fn with_max_age_secs(mut self, max_age_secs: u64) -> Self {
        self.max_age_secs = max_age_secs;
        self
    }

    /// Configures `Access-Control-Allow-Credentials`.
    #[must_use]
    pub const fn with_allow_credentials(mut self, allow_credentials: bool) -> Self {
        self.allow_credentials = allow_credentials;
        self
    }

    /// Resolves the `Access-Control-Allow-Origin` header value and whether `Vary: Origin` is required.
    #[must_use]
    pub fn resolve_allow_origin(&self, origin: &str) -> Option<(HeaderValue, bool)> {
        if self.allow_origin.iter().any(|allowed| allowed == "*") {
            if self.allow_credentials {
                return HeaderValue::from_str(origin).ok().map(|v| (v, true));
            }
            return Some((HeaderValue::from_static("*"), false));
        }

        if self.allow_origin.iter().any(|allowed| allowed == origin) {
            return HeaderValue::from_str(origin).ok().map(|v| (v, true));
        }

        None
    }

    /// Builds an `OPTIONS` CORS preflight response (`200 OK`) or rejects disallowed origins (`403`).
    pub fn preflight_response(
        &self,
        origin: &str,
        req_headers: &HeaderMap,
    ) -> QuorixResult<Response<FullBytesBody>> {
        let Some((allow_origin_val, vary_origin)) = self.resolve_allow_origin(origin) else {
            return Err(QuorixError::Forbidden {
                reason: format!("CORS origin [{origin}] is not allowed"),
            });
        };

        let mut resp = Response::new(FullBytesBody::empty());
        *resp.status_mut() = StatusCode::OK;
        let headers = resp.headers_mut();
        headers.insert(ACCESS_CONTROL_ALLOW_ORIGIN, allow_origin_val);

        if let Ok(methods_val) = HeaderValue::from_str(&self.allow_methods) {
            headers.insert(ACCESS_CONTROL_ALLOW_METHODS, methods_val);
        }

        let allow_headers_str = if self.allow_headers == "*" {
            req_headers
                .get(ACCESS_CONTROL_REQUEST_HEADERS)
                .and_then(|v| v.to_str().ok())
                .unwrap_or("*")
        } else {
            &self.allow_headers
        };
        if let Ok(headers_val) = HeaderValue::from_str(allow_headers_str) {
            headers.insert(ACCESS_CONTROL_ALLOW_HEADERS, headers_val);
        }

        if let Ok(max_age_val) = HeaderValue::from_str(&self.max_age_secs.to_string()) {
            headers.insert(ACCESS_CONTROL_MAX_AGE, max_age_val);
        }

        if self.allow_credentials {
            headers.insert(
                ACCESS_CONTROL_ALLOW_CREDENTIALS,
                HeaderValue::from_static("true"),
            );
        }

        if vary_origin {
            append_vary_header(headers, "Origin");
        }

        Ok(resp)
    }

    /// Applies regular CORS headers to a non-preflight response when `self.enabled` is true.
    pub fn apply_response_headers(&self, origin: Option<&str>, headers: &mut HeaderMap) {
        if !self.enabled {
            return;
        }
        let Some(origin) = origin else {
            return;
        };
        if headers.contains_key(ACCESS_CONTROL_ALLOW_ORIGIN) {
            return;
        }
        if let Some((allow_origin_val, vary_origin)) = self.resolve_allow_origin(origin) {
            headers.insert(ACCESS_CONTROL_ALLOW_ORIGIN, allow_origin_val);
            if self.allow_credentials {
                headers.insert(
                    ACCESS_CONTROL_ALLOW_CREDENTIALS,
                    HeaderValue::from_static("true"),
                );
            }
            if vary_origin {
                append_vary_header(headers, "Origin");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use hyper::header::ORIGIN;
    use quorix_common::BreakerLimits;

    use super::*;

    fn test_breakers() -> CircuitBreakerRegistry {
        CircuitBreakerRegistry::with_batch_size(
            BreakerLimits {
                parent: 1024 * 1024,
                request: 1024 * 1024,
                in_flight_requests: 1024 * 1024,
                fielddata: 1024 * 1024,
                knn: 1024 * 1024,
                script: 1024 * 1024,
            },
            0,
        )
    }

    #[test]
    fn query_parsing_handles_flags_percent_encoding_opaque_id_and_extra() {
        let mut headers = HeaderMap::new();
        headers.insert(X_OPAQUE_ID_HEADER, HeaderValue::from_static("trace-id-42"));

        let params = GlobalQueryParams::parse(
            Some("pretty&human=false&error_trace=true&filter_path=hits.hits._id%2C-hits.hits._source&source=%7B%22q%22%3A%22hello+world%22%7D&source_content_type=application%2Fjson&size=5&q=caf%C3%A9"),
            &headers,
        )
        .expect("parse query");

        assert!(params.pretty);
        assert!(!params.human);
        assert!(params.error_trace);
        assert_eq!(
            params.filter_path.as_deref(),
            Some(&["hits.hits._id".to_owned(), "-hits.hits._source".to_owned()][..])
        );
        assert_eq!(params.source.as_deref(), Some(r#"{"q":"hello world"}"#));
        assert_eq!(
            params.source_content_type.as_deref(),
            Some("application/json")
        );
        assert_eq!(params.opaque_id.as_deref(), Some("trace-id-42"));
        assert_eq!(params.extra_param("size"), Some("5"));
        assert_eq!(params.extra_param("q"), Some("café"));

        let defaults = GlobalQueryParams::default();
        assert!(!defaults.pretty);
        assert!(defaults.human);
        assert!(!defaults.error_trace);

        assert!(GlobalQueryParams::parse_query_string("pretty=maybe").is_err());
        assert!(GlobalQueryParams::parse_query_string("bad=%ZZ").is_err());
        assert!(GlobalQueryParams::parse_query_string("bad=%FF").is_err());
    }

    #[test]
    fn source_and_content_type_contract_enforcement() {
        let breakers = test_breakers();
        let json_body = Bytes::from_static(br#"{"query":{"match_all":{}}}"#);

        // Missing Content-Type on non-empty body -> 406.
        let err = resolve_request_body(
            &GlobalQueryParams::default(),
            &HeaderMap::new(),
            &json_body,
            None,
            4096,
            &breakers,
        )
        .unwrap_err();
        assert_eq!(err.into_response().status(), StatusCode::NOT_ACCEPTABLE);

        // Unsupported Content-Type -> 406.
        let mut text_headers = HeaderMap::new();
        text_headers.insert(CONTENT_TYPE, HeaderValue::from_static("text/plain"));
        let err = resolve_request_body(
            &GlobalQueryParams::default(),
            &text_headers,
            &json_body,
            None,
            4096,
            &breakers,
        )
        .unwrap_err();
        assert_eq!(err.into_response().status(), StatusCode::NOT_ACCEPTABLE);

        // Supported types with charset parameter -> accepted.
        for (raw, expected) in [
            ("application/json", SupportedContentType::Json),
            (
                "application/json; charset=UTF-8",
                SupportedContentType::Json,
            ),
            ("application/x-ndjson", SupportedContentType::Ndjson),
            (
                "application/ndjson; charset=utf-8",
                SupportedContentType::Ndjson,
            ),
        ] {
            let mut h = HeaderMap::new();
            h.insert(CONTENT_TYPE, HeaderValue::from_str(raw).unwrap());
            let resolved = resolve_request_body(
                &GlobalQueryParams::default(),
                &h,
                &json_body,
                None,
                4096,
                &breakers,
            )
            .expect("accepted content type");
            assert_eq!(resolved.content_type, Some(expected));
            assert_eq!(resolved.effective_body, json_body);
        }

        // ?source= + non-empty body -> 400.
        let both = GlobalQueryParams::parse_query_string(
            "source=%7B%7D&source_content_type=application%2Fjson",
        )
        .unwrap();
        let mut json_h = HeaderMap::new();
        json_h.insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
        let err =
            resolve_request_body(&both, &json_h, &json_body, None, 4096, &breakers).unwrap_err();
        assert_eq!(err.into_response().status(), StatusCode::BAD_REQUEST);

        // ?source= without source_content_type -> 406.
        let missing_sct = GlobalQueryParams::parse_query_string("source=%7B%7D").unwrap();
        let err = resolve_request_body(
            &missing_sct,
            &HeaderMap::new(),
            &Bytes::new(),
            None,
            4096,
            &breakers,
        )
        .unwrap_err();
        assert_eq!(err.into_response().status(), StatusCode::NOT_ACCEPTABLE);

        // ?source= with source_content_type=application/json -> accepted.
        let resolved = resolve_request_body(
            &both,
            &HeaderMap::new(),
            &Bytes::new(),
            None,
            4096,
            &breakers,
        )
        .expect("source accepted");
        assert_eq!(resolved.effective_body.as_ref(), b"{}");
        assert_eq!(resolved.content_type, Some(SupportedContentType::Json));
        drop(resolved);
        assert_eq!(breakers.estimated_bytes(BreakerKind::InFlightRequests), 0);
    }

    #[test]
    fn cors_preflight_and_regular_headers() {
        let cors = CorsConfig::with_origins(vec!["https://app.example.com".to_owned()])
            .with_allow_credentials(true);

        let ok_resp = cors
            .preflight_response("https://app.example.com", &HeaderMap::new())
            .expect("allowed origin");
        assert_eq!(ok_resp.status(), StatusCode::OK);
        assert_eq!(
            ok_resp
                .headers()
                .get(ACCESS_CONTROL_ALLOW_ORIGIN)
                .and_then(|v| v.to_str().ok()),
            Some("https://app.example.com")
        );
        assert_eq!(
            ok_resp
                .headers()
                .get(ACCESS_CONTROL_ALLOW_CREDENTIALS)
                .and_then(|v| v.to_str().ok()),
            Some("true")
        );
        assert!(
            ok_resp
                .headers()
                .get(ACCESS_CONTROL_ALLOW_METHODS)
                .is_some()
        );
        assert!(
            ok_resp
                .headers()
                .get(ACCESS_CONTROL_ALLOW_HEADERS)
                .is_some()
        );
        assert!(ok_resp.headers().get(ACCESS_CONTROL_MAX_AGE).is_some());

        let denied = cors
            .preflight_response("https://evil.example.com", &HeaderMap::new())
            .unwrap_err();
        assert_eq!(denied.status_code(), 403);

        let mut req_headers = HeaderMap::new();
        req_headers.insert(ORIGIN, HeaderValue::from_static("https://app.example.com"));
        let mut resp_headers = HeaderMap::new();
        cors.apply_response_headers(
            req_headers.get(ORIGIN).and_then(|v| v.to_str().ok()),
            &mut resp_headers,
        );
        assert_eq!(
            resp_headers
                .get(ACCESS_CONTROL_ALLOW_ORIGIN)
                .and_then(|v| v.to_str().ok()),
            Some("https://app.example.com")
        );
    }
}
