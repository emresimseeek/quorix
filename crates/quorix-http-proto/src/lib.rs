//! HTTP wire types, response builders, compression, query-parameter parsing, tracing, and
//! host/request-phase telemetry primitives.

#![deny(unsafe_code)]

pub mod compression;
pub mod host_stats;
pub mod node_measure;
pub mod operation_permits;
pub mod otlp_tracer;
pub mod params;
pub mod request_phases;
pub mod request_target;
pub mod total_hits;
pub mod wire;

pub use compression::{
    CompressionError, ContentEncoding, append_vary_header, compress_response_body,
    decompress_request_body, negotiate_response_encoding, negotiate_response_encoding_str,
    parse_content_encoding,
};
pub use otlp_tracer::{
    OtlpEndpoint, OtlpSpan, OtlpTracer, OtlpTracerStats, TRACEPARENT_HEADER, W3C_TRACE_TLV_LEN,
    W3cTraceTlv, encode_otlp_traces_json, extract_traceparent, generate_span_id, generate_trace_id,
    inject_traceparent,
};
pub use params::{
    BodyResolutionError, CorsConfig, DEFAULT_CORS_ALLOW_HEADERS, DEFAULT_CORS_ALLOW_METHODS,
    DEFAULT_CORS_MAX_AGE_SECS, GlobalQueryParams, ResolvedRequestBody, SupportedContentType,
    X_OPAQUE_ID_HEADER, parse_supported_content_type, percent_decode_query_component,
    resolve_request_body, validate_http_content_type,
};
pub use wire::{
    FullBytesBody, JSON_CONTENT_TYPE, MatchedRoute, OwnedPathParam, QUORIX_SECURITY_EPOCH_HEADER,
    basic_error_response, error_envelope_response, error_envelope_response_with_options,
    json_response, payload_too_large_response, request_timeout_response,
};

/// Canonical crate identifier for diagnostics and workspace checks.
pub const CRATE_NAME: &str = "quorix-http-proto";

/// Direct internal DAG dependencies enforced by `cargo xtask check-dag`.
pub const UPSTREAM_CRATES: &[&str] = &[
    quorix_common::CRATE_NAME,
    quorix_http_router::CRATE_NAME,
    quorix_http_codec::CRATE_NAME,
];
