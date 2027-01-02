//! Raw hyper 1.x HTTP server, Priority OpenAPI DFA router, sonic-rs SAX, and response encoders.

#![deny(unsafe_code)]

pub use hyper::body::Bytes;
pub use hyper::header::{HeaderValue, LOCATION};
pub use hyper::{Method, Response, StatusCode};

mod access;
mod active_shards;
pub mod admin_handler;
pub mod admin_task;
mod agg_formats;
pub mod aggs_over_nodes;
mod alerting_jobs;
mod alias_api;
mod allocation;
mod analysis_flat;
mod async_search;
pub use async_search::submit_with as submit_async_search;
pub mod cross_cursor;
mod reindex_remote;
pub mod remote_clusters;
pub mod remote_search;
pub use quorix_http_proto::request_phases;
pub mod semantic;
pub use reindex_remote::set_reindex_remote_allowlist;
pub use remote_clusters::RemoteClusterCredentials;

/// Checks index and cluster permissions for `ctx` against `engine`.
pub fn authorize_request(
    engine: &SingleNodeEngine,
    ctx: &mut HttpRequestContext,
) -> quorix_common::QuorixResult<()> {
    access::authorize(engine, ctx)
}

/// Checks `SEARCH` permission on `expression` for `sec`, returning the narrowed expression when
/// `do_not_fail_on_forbidden` skips forbidden indices.
pub fn authorize_search_target(
    engine: &SingleNodeEngine,
    sec: &quorix_common::SecurityContext,
    expression: Option<&str>,
) -> quorix_common::QuorixResult<Option<String>> {
    access::authorize_search_target(engine, sec, expression)
}
pub mod by_query;
mod cat_cluster;
#[cfg(test)]
pub(crate) use quorix_http_cat::cat_columns;
pub use quorix_http_cat::cat_list;
pub mod cat_list_handler;
mod cat_stats;
pub mod cluster_alloc_handler;
pub mod cluster_extra_handler;
mod cluster_health;
#[cfg(any(feature = "all-plugins", feature = "plugin-alerting"))]
mod cluster_metrics;
mod cluster_report;
pub mod cluster_service;
pub mod cluster_settings;
mod cluster_stats;
mod cluster_view;
pub use quorix_http_codec::content_type;
pub use quorix_http_proto::compression;
pub mod convert_shards;
pub mod core_extra_handler;
pub mod core_handler;
pub mod data_stream_handler;
mod derived_overlay;
pub mod detector_jobs;
#[cfg(all(test, any(feature = "all-plugins", feature = "plugin-ad")))]
mod detector_v2_tests;
mod doc_checks;
mod doc_reads;
mod docvalue_wildcards;
mod durable_state;
mod keep_alive_limit;
mod search_after_dates;
mod tasks_index;
pub use durable_state::{CLUSTER_SETTINGS_TRANSIENT_ID, KIND_CLUSTER_SETTINGS};
#[cfg(all(
    any(feature = "all-plugins", feature = "plugin-ism"),
    any(feature = "all-plugins", feature = "plugin-rollups")
))]
pub(crate) mod bucket_jobs;
mod can_match;
pub mod engine;
pub mod engine_hooks;
pub mod engine_state;
mod engine_wire;
mod exists_expand;
mod extra_routes;
mod fetch_fields;
mod field_defaults;
mod field_query_checks;
pub(crate) mod field_rules;
pub use quorix_http_codec::filter_path;
mod flat_object_aggs;
pub mod handshake;
mod highlight_hits;
pub(crate) use quorix_http_proto::host_stats;
mod hot_threads;
mod index_date_math;

/// Resolves index date math expressions such as `<logs-{now/d{yyyy.MM.dd|+01:00}}>`.
pub fn resolve_index_date_math(text: &str) -> quorix_common::QuorixResult<String> {
    index_date_math::resolve_text(text)
}
mod index_expr;
mod index_settings;
pub mod indices_ops;
pub mod indices_ops_handler;
pub mod ingest;
pub mod ingest_handler;
mod ingest_update;
pub mod ingestion_handler;
mod inner_hits;
mod inner_hits_check;
#[cfg(any(feature = "all-plugins", feature = "plugin-ism"))]
pub(crate) mod ism_jobs;
#[cfg(any(feature = "all-plugins", feature = "plugin-ism"))]
pub mod ism_live_backend;
#[cfg(any(feature = "all-plugins", feature = "plugin-ism"))]
pub(crate) mod ism_runner;
pub(crate) mod job_access;
pub mod job_runner;
#[cfg(any(feature = "all-plugins", feature = "plugin-ism"))]
pub(crate) mod job_user;
mod join_field;
pub mod json_out;
pub mod knn_handler;
mod ltr_sltr;
mod mapping_boost;
mod mapping_limits;
pub mod metrics_handler;
pub mod ml_handler;
pub mod ml_runtime;
pub mod ml_state;
pub mod mustache;
mod nested_split;
pub mod neural_handler;
mod node_aggregations;
mod node_fanout;
pub(crate) use quorix_http_proto::node_measure;
mod node_modules;
mod nodes_report;
pub(crate) use quorix_http_proto::operation_permits;
pub use quorix_http_proto::otlp_tracer;
pub use quorix_http_proto::params;
mod percolate_body;
pub(crate) mod pipeline_source;
mod plugin_index_settings;
pub mod pprof_handler;
mod profile;
mod query_param_errors;
pub(crate) use quorix_http_router::query_params;
mod range_strict;
pub mod rank_eval;
pub mod recovery;
mod reduce_phases;
pub mod remote_store_handler;
pub mod remote_write;
pub mod replication;
pub(crate) use quorix_http_proto::request_target;
mod rollover_info;
#[cfg(all(
    any(feature = "all-plugins", feature = "plugin-ism"),
    any(feature = "all-plugins", feature = "plugin-rollups")
))]
pub(crate) mod rollup_runner;
mod rollup_search;
#[cfg(all(
    any(feature = "all-plugins", feature = "plugin-ism"),
    any(feature = "all-plugins", feature = "plugin-rollups")
))]
mod rollup_time;
pub use quorix_http_router::router;
mod routing_ops;
pub use quorix_http_codec::sax;
pub mod script_context_api;
pub mod scripts_handler;
pub mod search_dsl;
mod search_limits;
mod search_phase;
pub mod search_pipeline_handler;
pub mod search_template;
pub mod security_api_handler;
pub mod security_gate;
mod security_token_handler;
pub mod segment_sink;
pub mod semantic_highlight;
pub mod server;
mod setting_values;
#[cfg(any(feature = "all-plugins", feature = "plugin-ism"))]
pub(crate) mod sm_runner;
pub mod snapshot_backend;
pub mod snapshot_handler;
mod snapshot_node;
mod sort_unmapped;
pub mod sql_ppl_handler;
pub mod sql_remote;
mod state_follow;
mod stats_counters;
mod stats_model;
mod stored_hit_fields;
mod suggest_parse;
mod tasks_api;
mod template_checks;
pub mod templates_handler;
pub mod term_vectors;
mod terms_lookup_body;
mod terms_lookup_fetch;
pub use terms_lookup_fetch::{decode_terms_bitmap, extract_terms_json};
pub mod tls_handler;
mod top_hits_support;
pub(crate) use quorix_http_proto::total_hits;
#[cfg(all(
    any(feature = "all-plugins", feature = "plugin-ism"),
    any(feature = "all-plugins", feature = "plugin-rollups")
))]
pub(crate) mod transform_runner;
mod user_scope;
mod validate_query;
mod voting_exclusions;
pub use quorix_http_codec::xcontent;

pub use admin_handler::{
    AdminHttpHandler, CORE_IMPLEMENTED_GROUPS, EXTENDED_IMPLEMENTED_GROUPS, UnifiedHttpHandler,
};
pub use cluster_extra_handler::{
    ClusterAdminState, DecommissionAwarenessStatus, match_cluster_extra_route,
};
pub use compression::{
    CompressionError, ContentEncoding, append_vary_header, compress_response_body,
    decompress_request_body, negotiate_response_encoding, negotiate_response_encoding_str,
    parse_content_encoding,
};
pub use core_handler::{CoreHttpHandler, NotImplementedHandler};
pub use engine::{
    BOOL_MAX_CLAUSE_COUNT_SETTING, ClusterSettings, CommitOutcome, DEFAULT_BOOL_MAX_CLAUSE_COUNT,
    DEFAULT_INDEXING_BUFFER_BYTES, DEFAULT_MAX_BUCKETS, DataStreamStats, DocSnapshot,
    EngineCountResult, EngineMetadataStore, EngineSearchResult, IndexStats, IndexSummary,
    MAX_BUCKETS_SETTING, NO_SEQ_NO_COVERAGE, NodePersistence, NodeStats, RefreshPolicy,
    RolloverOutcome, ShardWalBatch, SingleNodeEngine, SyncMetadataStore, UpdateRequest,
    WalBatchEntry, WalOp, WalOpKind, WriteActivity, WriteOptions, WriteOutcome, WriteResult,
    validate_index_name,
};
pub use filter_path::{FilterPath, filter_json_response, format_json_pretty};
pub use handshake::{
    LUCENE_COMPAT_VERSION, MINIMUM_INDEX_COMPATIBILITY_VERSION, MINIMUM_WIRE_COMPATIBILITY_VERSION,
    NodeHandshakeInfo, NotImplementedFallback, OPENSEARCH_BUILD_TYPE, OPENSEARCH_COMPAT_VERSION,
    OPENSEARCH_DISTRIBUTION, OPENSEARCH_TAGLINE, OpenSearchVersionInfo, QUORIX_CRATE_VERSION,
    QUORIX_VERSION_HEADER, RootInfoHandler,
};
#[cfg(any(feature = "all-plugins", feature = "plugin-ism"))]
pub use ism_live_backend::{SingleNodeIsmBackend, SingleNodeIsmClock};
pub use metrics_handler::{
    HttpMetrics, OPENMETRICS_CONTENT_TYPE, ObservabilityAccess, ObservabilitySecurityPolicy,
    PROMETHEUS_CONTENT_TYPE, QUORIX_ROLES_HEADER, handle_prometheus_metrics,
    match_prometheus_route, negotiate_openmetrics, read_process_rss_bytes,
    render_prometheus_metrics,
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
pub use pprof_handler::{
    CooperativeProfiler, ProfileFormat, handle_pprof_heap, handle_pprof_profile, match_pprof_route,
    render_folded_stacks, render_svg_flamegraph,
};
#[cfg(any(feature = "all-plugins", feature = "plugin-ad"))]
pub use quorix_plugins::AD_API_OPERATIONS;
#[cfg(any(feature = "all-plugins", feature = "plugin-alerting"))]
pub use quorix_plugins::ALERTING_API_OPERATIONS;
pub use recovery::{
    CommitPin, MAX_RECOVERY_BUFFER_BYTES, MAX_RECOVERY_READ_BYTES, RecoveredIndexData,
    RecoveryFile, RecoverySource, RecoveryStore, RecoveryTarget,
};
pub use replication::{
    Checkpoints, CopyFailure, OpBatch, OpKind, ReplicaCheckpoints, ReplicatedOp, ReplicationHook,
    ShardAck, WritePermit,
};
pub use router::{
    CORE_ROUTE_COUNT, HttpMethod, MAX_PATH_DEPTH, MAX_PATH_PARAMS, MethodMask, NAMESPACE_COUNT,
    OPENAPI_ROUTES, OPENAPI_SPEC_SHA256, OPERATION_COUNT, PathParam, PathParams, PriorityDfaRouter,
    RouteDef, RouteError, RouteMatch, UNIQUE_PATH_COUNT,
};
pub use routing_ops::{
    SearchPreference, only_nodes_error, parse_preference_checked, preference_hash, resolve_node_ids,
};
pub use sax::{
    ArenaNumber, ArenaValue, BulkActionMeta, BulkOp, BulkStreamStats, DedupField, DedupObject,
    DocArenaPool, MAX_JSON_DEPTH, ParsedDocument, SMALL_OBJECT_LINEAR_LIMIT, SOURCE_CODEC_RAW_UTF8,
    SourceCodecPath, parse_bulk_ndjson_stream, parse_document_dedup,
};
pub use security_api_handler::{
    SECURITY_API_OPERATIONS, SECURITY_API_ROUTE_COUNT, SecurityApiHandler, SecurityApiOperation,
    dispatch_security_api, handle_security_api, match_security_api_extra_route,
};
pub use security_gate::{
    HttpSecurityMode, HttpSecurityState, WWW_AUTHENTICATE_BASIC, authorize_operation,
    is_cluster_admin,
};
pub use segment_sink::SegmentFileStore;
pub use server::{
    BodyReadError, DEFAULT_BODY_READ_TIMEOUT, DEFAULT_HEADER_READ_TIMEOUT,
    DEFAULT_MAX_CONCURRENT_CONNECTIONS, DEFAULT_MAX_CONTENT_LENGTH, DEFAULT_TLS_HANDSHAKE_TIMEOUT,
    FullBytesBody, HttpHandler, HttpRequestContext, HttpServerConfig, MatchedRoute, OwnedPathParam,
    QUORIX_SECURITY_EPOCH_HEADER, QuorixHttpServer, ReadinessFlag, ServerHandle, ShutdownHandle,
    error_envelope_response, error_envelope_response_with_options, error_response,
    error_response_with_options, json_response, payload_too_large_response, read_bounded_body,
    request_timeout_response,
};
pub use sql_ppl_handler::{SQL_PPL_QUERY_ROUTE_COUNT, match_sql_ppl_extra_route};
pub use tls_handler::{
    SecuritySslState, TransportCertInfoCallback, TransportReloadCallback,
    handle_security_ssl_route, match_security_ssl_extra_route,
};
pub use xcontent::{
    MAX_XCONTENT_DEPTH, MAX_XCONTENT_OUTPUT_BYTES, XContentType, decode_stream_to_ndjson,
    decode_to_json, encode_from_json, fuzz_smile_decoder, negotiate_response_content_type,
    parse_accept_header, parse_format_param,
};

/// Canonical crate identifier for diagnostics and workspace checks.
pub const CRATE_NAME: &str = "quorix-http";

/// Direct internal DAG dependencies enforced by `cargo xtask check-dag`.
pub const UPSTREAM_CRATES: &[&str] = &[
    quorix_common::CRATE_NAME,
    quorix_analysis::CRATE_NAME,
    quorix_index::CRATE_NAME,
    quorix_query::CRATE_NAME,
    quorix_agg::CRATE_NAME,
    quorix_search::CRATE_NAME,
    quorix_cluster::CRATE_NAME,
    quorix_security::CRATE_NAME,
    quorix_plugins::CRATE_NAME,
];
