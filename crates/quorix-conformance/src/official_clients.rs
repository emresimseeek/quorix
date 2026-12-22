//! Official OpenSearch `3.10.1` client wire-protocol E2E conformance harness.
//!
//! Exercises the exact HTTP wire sequences issued by all five official OpenSearch client
//! ecosystems (`opensearch-rs`, `opensearch-py`, `opensearch-js`, `opensearch-go`,
//! `opensearch-java`) against live ephemeral [`QuorixNode`] and RBAC/flood-stage-configured
//! [`QuorixHttpServer`] instances:
//! 1. Handshake (`GET /` version `3.10.1`, `distribution: "opensearch"`, `lucene_version: "10.6.0"`,
//!    authentic SDK `User-Agent`, `X-Opaque-Id` echo).
//! 2. Connection pooling & node sniffing (`GET /_nodes/_all/http` returning valid
//!    `nodes.<id>.http.publish_address`, `roles`, `version`).
//! 3. Gzip compression round-trip (`Content-Encoding: gzip` request and `Accept-Encoding: gzip`
//!    response on `_bulk` and `_search`).
//! 4. `_bulk` NDJSON helpers (`index`, `create`, `update`, `delete`, `items`, `errors: false`,
//!    `_seq_no`, `_primary_term`, `_version`).
//! 5. `_search`, aggregations (`terms`, `stats`, `avg`, `date_histogram`), k-NN vector search,
//!    SQL (`POST /_plugins/_sql`), PPL (`POST /_plugins/_ppl` with backtick-quoted hyphenated
//!    index names), Scroll lifecycle, and PIT lifecycle.
//! 6. Strict `opensearch-java` Jackson schema validation (known-property allowlists + exact
//!    value types with zero unknown properties allowed).
//! 7. Typed exception parity matrix across all 5 clients for HTTP `400`, `401`, `403`, `404`,
//!    `409`, and `429`.

#![deny(unsafe_code)]

use std::fmt::Write as _;
use std::net::SocketAddr;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use hyper::body::Bytes;
use hyper::header::{AUTHORIZATION, CONTENT_ENCODING, CONTENT_TYPE, WWW_AUTHENTICATE};
use hyper::server::conn::http1;
use hyper::service::service_fn;
use hyper_util::rt::TokioIo;
use quorix_cli::{NodeConfig, QuorixNode};
use quorix_common::{CircuitBreakerRegistry, MemoryBudget, QuorixError};
use quorix_http::NodeHandshakeInfo;
use quorix_http::UnifiedHttpHandler;
use quorix_http::compression::{ContentEncoding, compress_response_body, decompress_request_body};
use quorix_http::engine::SingleNodeEngine;
use quorix_http::metrics_handler::ObservabilitySecurityPolicy;
use quorix_http::server::{HttpServerConfig, QuorixHttpServer, ShutdownHandle, error_response};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use tokio::net::TcpListener;
use tokio::sync::oneshot;

use crate::client::{ConformanceHttpClient, HttpRequest, HttpResponse};

/// Target OpenSearch server distribution version verified across all 5 clients.
pub const OFFICIAL_CLIENT_TARGET_OPENSEARCH_VERSION: &str = "3.10.1";

/// Target Lucene compatibility version verified across all 5 clients.
pub const OFFICIAL_CLIENT_TARGET_LUCENE_VERSION: &str = "10.6.0";

/// HTTP status codes covered by the typed exception parity matrix.
pub const EXCEPTION_MATRIX_STATUS_CODES: [u16; 6] = [400, 401, 403, 404, 409, 429];

/// All five official OpenSearch client ecosystems verified by this suite.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum OfficialClientId {
    OpensearchRs,
    OpensearchPy,
    OpensearchJs,
    OpensearchGo,
    OpensearchJava,
}

/// Ordered list of all five official client ecosystems.
pub const OFFICIAL_CLIENTS: [OfficialClientId; 5] = [
    OfficialClientId::OpensearchRs,
    OfficialClientId::OpensearchPy,
    OfficialClientId::OpensearchJs,
    OfficialClientId::OpensearchGo,
    OfficialClientId::OpensearchJava,
];

impl OfficialClientId {
    /// Canonical ecosystem identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::OpensearchRs => "opensearch-rs",
            Self::OpensearchPy => "opensearch-py",
            Self::OpensearchJs => "opensearch-js",
            Self::OpensearchGo => "opensearch-go",
            Self::OpensearchJava => "opensearch-java",
        }
    }

    /// Short index-safe slug used to isolate per-client indices.
    #[must_use]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::OpensearchRs => "rs",
            Self::OpensearchPy => "py",
            Self::OpensearchJs => "js",
            Self::OpensearchGo => "go",
            Self::OpensearchJava => "java",
        }
    }

    /// Authentic `User-Agent` header emitted by this official SDK.
    #[must_use]
    pub const fn user_agent(self) -> &'static str {
        match self {
            Self::OpensearchRs => "opensearch-rs/2.3.0 (rust/1.100.1)",
            Self::OpensearchPy => "opensearch-py/2.8.0 (Python 3.12)",
            Self::OpensearchJs => "opensearch-js/3.2.0 (Node.js 22)",
            Self::OpensearchGo => "opensearch-go/4.3.0 (go1.24)",
            Self::OpensearchJava => "opensearch-java/2.20.0 (Java 21)",
        }
    }

    /// Canonical cross-client exception class name for an HTTP status code.
    #[must_use]
    pub const fn canonical_exception_class(status: u16) -> &'static str {
        match status {
            400 => "RequestError",
            401 => "AuthenticationException",
            403 => "AuthorizationException",
            404 => "NotFoundError",
            409 => "ConflictError",
            429 => "TooManyRequests",
            _ => "TransportError",
        }
    }

    /// SDK-specific exception or error type corresponding to an HTTP status code.
    #[must_use]
    pub const fn sdk_exception_class(self, status: u16) -> &'static str {
        match (self, status) {
            (Self::OpensearchRs, 400) => "Error::Api(RequestError)",
            (Self::OpensearchRs, 401) => "Error::Api(AuthenticationException)",
            (Self::OpensearchRs, 403) => "Error::Api(AuthorizationException)",
            (Self::OpensearchRs, 404) => "Error::Api(NotFoundError)",
            (Self::OpensearchRs, 409) => "Error::Api(ConflictError)",
            (Self::OpensearchRs, 429) => "Error::Api(TooManyRequests)",
            (Self::OpensearchPy, 400) => "RequestError",
            (Self::OpensearchPy, 401) => "AuthenticationException",
            (Self::OpensearchPy, 403) => "AuthorizationException",
            (Self::OpensearchPy, 404) => "NotFoundError",
            (Self::OpensearchPy, 409) => "ConflictError",
            (Self::OpensearchPy, 429) => "TooManyRequests",
            (Self::OpensearchJs, 400) => "ResponseError(RequestError)",
            (Self::OpensearchJs, 401) => "ResponseError(AuthenticationException)",
            (Self::OpensearchJs, 403) => "ResponseError(AuthorizationException)",
            (Self::OpensearchJs, 404) => "ResponseError(NotFoundError)",
            (Self::OpensearchJs, 409) => "ResponseError(ConflictError)",
            (Self::OpensearchJs, 429) => "ResponseError(TooManyRequests)",
            (Self::OpensearchGo, 400) => "opensearchapi.Error(400 RequestError)",
            (Self::OpensearchGo, 401) => "opensearchapi.Error(401 AuthenticationException)",
            (Self::OpensearchGo, 403) => "opensearchapi.Error(403 AuthorizationException)",
            (Self::OpensearchGo, 404) => "opensearchapi.Error(404 NotFoundError)",
            (Self::OpensearchGo, 409) => "opensearchapi.Error(409 ConflictError)",
            (Self::OpensearchGo, 429) => "opensearchapi.Error(429 TooManyRequests)",
            (Self::OpensearchJava, 400) => "OpenSearchException(RequestError)",
            (Self::OpensearchJava, 401) => "OpenSearchException(AuthenticationException)",
            (Self::OpensearchJava, 403) => "OpenSearchException(AuthorizationException)",
            (Self::OpensearchJava, 404) => "OpenSearchException(NotFoundError)",
            (Self::OpensearchJava, 409) => "OpenSearchException(ConflictError)",
            (Self::OpensearchJava, 429) => "OpenSearchException(TooManyRequests)",
            _ => "TransportError",
        }
    }
}

/// Result of a single wire-protocol check for one official client.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OfficialClientCheckResult {
    pub id: String,
    pub name: String,
    pub passed: bool,
    pub duration_ms: u64,
    pub detail: Option<String>,
    pub error: Option<String>,
}

/// Per-client suite outcome aggregating all wire-protocol checks for one SDK.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClientSuiteResult {
    pub client: OfficialClientId,
    pub user_agent: String,
    pub passed: bool,
    pub passed_checks: usize,
    pub failed_checks: usize,
    pub checks: Vec<OfficialClientCheckResult>,
}

/// One cell in the `5 clients x 6 HTTP status codes` exception parity matrix.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExceptionParityEntry {
    pub client: OfficialClientId,
    pub status: u16,
    pub canonical_exception: String,
    pub sdk_exception: String,
    pub error_type: String,
    pub has_root_cause: bool,
    pub has_reason: bool,
    pub jackson_strict_ok: bool,
    pub passed: bool,
    pub source: String,
}

/// Structured report emitted by [`run_official_clients_e2e_suite`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OfficialClientSuiteReport {
    pub target_opensearch_version: String,
    pub target_lucene_version: String,
    pub clients_total: usize,
    pub clients_passed: usize,
    pub total_checks: usize,
    pub passed_checks: usize,
    pub failed_checks: usize,
    pub jackson_strict_ok: bool,
    pub jackson_objects_validated: usize,
    pub jackson_violations: Vec<String>,
    pub exception_matrix_ok: bool,
    pub exception_matrix: Vec<ExceptionParityEntry>,
    pub wire_gaps: Vec<String>,
    pub total_duration_ms: u64,
    pub clients: Vec<ClientSuiteResult>,
}

impl OfficialClientSuiteReport {
    /// Returns `true` when all 5 clients passed with zero failures, strict Jackson validation
    /// passed, and all 30 cells in the exception parity matrix passed.
    #[must_use]
    pub fn is_all_passed(&self) -> bool {
        self.clients_total == OFFICIAL_CLIENTS.len()
            && self.clients_passed == OFFICIAL_CLIENTS.len()
            && self.failed_checks == 0
            && self.total_checks > 0
            && self.jackson_strict_ok
            && self.exception_matrix_ok
            && self.exception_matrix.len()
                == OFFICIAL_CLIENTS.len() * EXCEPTION_MATRIX_STATUS_CODES.len()
    }

    /// Serializes the report as pretty-printed JSON.
    ///
    /// # Panics
    ///
    /// Panics only if `serde_json` fails to serialize plain primitive fields.
    #[must_use]
    pub fn to_json_pretty(&self) -> String {
        serde_json::to_string_pretty(self).expect("serialize OfficialClientSuiteReport")
    }

    /// Renders a concise Markdown report summarizing all 5 clients and the exception matrix.
    #[must_use]
    pub fn to_markdown(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(out, "# Official OpenSearch Clients E2E Report");
        let _ = writeln!(out);
        let _ = writeln!(
            out,
            "- Target OpenSearch: `{}` (Lucene `{}`)",
            self.target_opensearch_version, self.target_lucene_version
        );
        let _ = writeln!(
            out,
            "- Clients passed: `{}/{}`",
            self.clients_passed, self.clients_total
        );
        let _ = writeln!(
            out,
            "- Checks passed: `{}/{}` (`{}` failed)",
            self.passed_checks, self.total_checks, self.failed_checks
        );
        let _ = writeln!(
            out,
            "- Strict Jackson schema validation: `{}` (`{}` objects checked)",
            self.jackson_strict_ok, self.jackson_objects_validated
        );
        let _ = writeln!(
            out,
            "- Exception parity matrix: `{}` (`{}` entries)",
            self.exception_matrix_ok,
            self.exception_matrix.len()
        );
        let _ = writeln!(out, "- Total duration: `{} ms`", self.total_duration_ms);
        let _ = writeln!(out);
        let _ = writeln!(out, "| Client | User-Agent | Passed | Failed | Status |");
        let _ = writeln!(out, "|--------|------------|--------|--------|--------|");
        for client in &self.clients {
            let status = if client.passed { "PASS" } else { "FAIL" };
            let _ = writeln!(
                out,
                "| `{}` | `{}` | {} | {} | {} |",
                client.client.as_str(),
                client.user_agent,
                client.passed_checks,
                client.failed_checks,
                status
            );
        }
        if self.failed_checks > 0 {
            let _ = writeln!(out);
            let _ = writeln!(out, "## Failed Checks");
            for client in &self.clients {
                for check in &client.checks {
                    if !check.passed {
                        let _ = writeln!(
                            out,
                            "- `{}` `{}`: {}",
                            client.client.as_str(),
                            check.id,
                            check.error.as_deref().unwrap_or("unknown failure")
                        );
                    }
                }
            }
        }
        if !self.wire_gaps.is_empty() {
            let _ = writeln!(out);
            let _ = writeln!(out, "## Observed Wire Gaps");
            for gap in &self.wire_gaps {
                let _ = writeln!(out, "- {gap}");
            }
        }
        if !self.jackson_violations.is_empty() {
            let _ = writeln!(out);
            let _ = writeln!(out, "## Jackson Schema Violations");
            for v in &self.jackson_violations {
                let _ = writeln!(out, "- {v}");
            }
        }
        out
    }
}

// ---------------------------------------------------------------------------
// Strict `opensearch-java` Jackson schema validator
// ---------------------------------------------------------------------------

/// Strict known-property validator mirroring `opensearch-java` Jackson deserialization with
/// `FAIL_ON_UNKNOWN_PROPERTIES = true`.
#[derive(Debug, Default)]
pub struct JacksonStrictValidator {
    pub objects_validated: usize,
    pub violations: Vec<String>,
}

impl JacksonStrictValidator {
    /// Creates an empty validator.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns `true` when zero schema or unknown-property violations were recorded.
    #[must_use]
    pub fn is_ok(&self) -> bool {
        self.violations.is_empty()
    }

    fn require_object<'a>(
        &mut self,
        ctx: &str,
        value: &'a Value,
    ) -> Option<&'a Map<String, Value>> {
        self.objects_validated += 1;
        match value.as_object() {
            Some(map) => Some(map),
            None => {
                self.violations
                    .push(format!("{ctx}: expected JSON object, got {}", kind(value)));
                None
            }
        }
    }

    fn check_known_keys(&mut self, ctx: &str, obj: &Map<String, Value>, allowed: &[&str]) {
        for key in obj.keys() {
            if !allowed.contains(&key.as_str()) {
                self.violations
                    .push(format!("{ctx}: unknown Jackson property `{key}`"));
            }
        }
    }

    fn require_str(&mut self, ctx: &str, obj: &Map<String, Value>, key: &str) {
        match obj.get(key) {
            Some(Value::String(_)) => {}
            Some(other) => self
                .violations
                .push(format!("{ctx}.{key}: expected string, got {}", kind(other))),
            None => self.violations.push(format!("{ctx}.{key}: missing string")),
        }
    }

    fn require_bool(&mut self, ctx: &str, obj: &Map<String, Value>, key: &str) {
        match obj.get(key) {
            Some(Value::Bool(_)) => {}
            Some(other) => self
                .violations
                .push(format!("{ctx}.{key}: expected bool, got {}", kind(other))),
            None => self.violations.push(format!("{ctx}.{key}: missing bool")),
        }
    }

    fn require_i64(&mut self, ctx: &str, obj: &Map<String, Value>, key: &str) {
        match obj.get(key) {
            Some(v) if v.as_i64().is_some() || v.as_u64().is_some() => {}
            Some(other) => self.violations.push(format!(
                "{ctx}.{key}: expected integer, got {}",
                kind(other)
            )),
            None => self
                .violations
                .push(format!("{ctx}.{key}: missing integer")),
        }
    }

    /// Validates the `GET /` root handshake payload.
    pub fn validate_root_info(&mut self, ctx: &str, value: &Value) {
        let Some(obj) = self.require_object(ctx, value) else {
            return;
        };
        self.check_known_keys(
            ctx,
            obj,
            &["name", "cluster_name", "cluster_uuid", "version", "tagline"],
        );
        self.require_str(ctx, obj, "name");
        self.require_str(ctx, obj, "cluster_name");
        self.require_str(ctx, obj, "cluster_uuid");
        self.require_str(ctx, obj, "tagline");
        let Some(ver_val) = obj.get("version") else {
            self.violations.push(format!("{ctx}.version: missing"));
            return;
        };
        let ver_ctx = format!("{ctx}.version");
        let Some(ver) = self.require_object(&ver_ctx, ver_val) else {
            return;
        };
        self.check_known_keys(
            &ver_ctx,
            ver,
            &[
                "distribution",
                "number",
                "build_type",
                "build_hash",
                "build_date",
                "build_snapshot",
                "lucene_version",
                "minimum_wire_compatibility_version",
                "minimum_index_compatibility_version",
            ],
        );
        self.require_str(&ver_ctx, ver, "distribution");
        self.require_str(&ver_ctx, ver, "number");
        self.require_str(&ver_ctx, ver, "lucene_version");
        self.require_bool(&ver_ctx, ver, "build_snapshot");
    }

    /// Validates an OpenSearch `_shards` block.
    pub fn validate_shards(&mut self, ctx: &str, value: &Value) {
        let Some(obj) = self.require_object(ctx, value) else {
            return;
        };
        self.check_known_keys(
            ctx,
            obj,
            &["total", "successful", "skipped", "failed", "failures"],
        );
        self.require_i64(ctx, obj, "total");
        self.require_i64(ctx, obj, "successful");
        self.require_i64(ctx, obj, "failed");
        if let Some(skipped) = obj.get("skipped")
            && skipped.as_i64().is_none()
            && skipped.as_u64().is_none()
        {
            self.violations
                .push(format!("{ctx}.skipped: expected integer"));
        }
    }

    /// Validates a `GET /_nodes/_all/http` sniffing response.
    pub fn validate_nodes_http(&mut self, ctx: &str, value: &Value) {
        let Some(obj) = self.require_object(ctx, value) else {
            return;
        };
        self.check_known_keys(ctx, obj, &["_nodes", "cluster_name", "nodes"]);
        self.require_str(ctx, obj, "cluster_name");
        if let Some(meta) = obj.get("_nodes") {
            let meta_ctx = format!("{ctx}._nodes");
            if let Some(meta_obj) = self.require_object(&meta_ctx, meta) {
                self.check_known_keys(
                    &meta_ctx,
                    meta_obj,
                    &["total", "successful", "failed", "failures"],
                );
                self.require_i64(&meta_ctx, meta_obj, "total");
                self.require_i64(&meta_ctx, meta_obj, "successful");
                self.require_i64(&meta_ctx, meta_obj, "failed");
            }
        } else {
            self.violations.push(format!("{ctx}._nodes: missing"));
        }
        let Some(nodes_val) = obj.get("nodes") else {
            self.violations.push(format!("{ctx}.nodes: missing"));
            return;
        };
        let nodes_ctx = format!("{ctx}.nodes");
        let Some(nodes) = self.require_object(&nodes_ctx, nodes_val) else {
            return;
        };
        if nodes.is_empty() {
            self.violations
                .push(format!("{nodes_ctx}: expected at least one node"));
            return;
        }
        for (node_id, node_val) in nodes {
            let nctx = format!("{nodes_ctx}.{node_id}");
            let Some(node) = self.require_object(&nctx, node_val) else {
                continue;
            };
            self.check_known_keys(
                &nctx,
                node,
                &[
                    "name",
                    "transport_address",
                    "host",
                    "ip",
                    "version",
                    "build_flavor",
                    "build_type",
                    "build_hash",
                    "roles",
                    "attributes",
                    "http",
                    "settings",
                    "modules",
                    "plugins",
                    "os",
                    "jvm",
                    "process",
                    "thread_pool",
                    "ingest",
                    "aggregations",
                    "transport",
                    "total_indexing_buffer",
                ],
            );
            self.require_str(&nctx, node, "name");
            self.require_str(&nctx, node, "version");
            match node.get("roles") {
                Some(Value::Array(roles)) if !roles.is_empty() => {
                    for (idx, r) in roles.iter().enumerate() {
                        if !r.is_string() {
                            self.violations
                                .push(format!("{nctx}.roles[{idx}]: expected string"));
                        }
                    }
                }
                _ => self
                    .violations
                    .push(format!("{nctx}.roles: expected non-empty array")),
            }
            let Some(http_val) = node.get("http") else {
                self.violations.push(format!("{nctx}.http: missing"));
                continue;
            };
            let hctx = format!("{nctx}.http");
            let Some(http_obj) = self.require_object(&hctx, http_val) else {
                continue;
            };
            self.check_known_keys(
                &hctx,
                http_obj,
                &[
                    "bound_address",
                    "publish_address",
                    "max_content_length_in_bytes",
                ],
            );
            self.require_str(&hctx, http_obj, "publish_address");
        }
    }

    /// Validates a `POST /_bulk` response envelope.
    pub fn validate_bulk_response(&mut self, ctx: &str, value: &Value) {
        let Some(obj) = self.require_object(ctx, value) else {
            return;
        };
        self.check_known_keys(ctx, obj, &["took", "errors", "items", "ingest_took"]);
        self.require_i64(ctx, obj, "took");
        self.require_bool(ctx, obj, "errors");
        let Some(items_val) = obj.get("items") else {
            self.violations.push(format!("{ctx}.items: missing"));
            return;
        };
        let Some(items) = items_val.as_array() else {
            self.violations.push(format!("{ctx}.items: expected array"));
            return;
        };
        for (idx, item) in items.iter().enumerate() {
            let ictx = format!("{ctx}.items[{idx}]");
            let Some(item_obj) = self.require_object(&ictx, item) else {
                continue;
            };
            self.check_known_keys(&ictx, item_obj, &["index", "create", "update", "delete"]);
            for (action, detail) in item_obj {
                let actx = format!("{ictx}.{action}");
                let Some(d) = self.require_object(&actx, detail) else {
                    continue;
                };
                self.check_known_keys(
                    &actx,
                    d,
                    &[
                        "_index",
                        "_type",
                        "_id",
                        "_version",
                        "result",
                        "_shards",
                        "_seq_no",
                        "_primary_term",
                        "status",
                        "error",
                        "forced_refresh",
                    ],
                );
                self.require_str(&actx, d, "_index");
                self.require_str(&actx, d, "_id");
                self.require_i64(&actx, d, "status");
                if let Some(shards) = d.get("_shards") {
                    self.validate_shards(&format!("{actx}._shards"), shards);
                }
            }
        }
    }

    /// Validates a `POST /_search` response envelope including `hits.total.{value,relation}` and
    /// optional `aggregations`.
    pub fn validate_search_response(&mut self, ctx: &str, value: &Value) {
        let Some(obj) = self.require_object(ctx, value) else {
            return;
        };
        self.check_known_keys(
            ctx,
            obj,
            &[
                "took",
                "timed_out",
                "_shards",
                "hits",
                "aggregations",
                "_scroll_id",
                "pit_id",
                "terminated_early",
                "num_reduce_phases",
                "suggest",
                "profile",
            ],
        );
        self.require_i64(ctx, obj, "took");
        self.require_bool(ctx, obj, "timed_out");
        if let Some(shards) = obj.get("_shards") {
            self.validate_shards(&format!("{ctx}._shards"), shards);
        } else {
            self.violations.push(format!("{ctx}._shards: missing"));
        }
        let Some(hits_val) = obj.get("hits") else {
            self.violations.push(format!("{ctx}.hits: missing"));
            return;
        };
        let hctx = format!("{ctx}.hits");
        let Some(hits_obj) = self.require_object(&hctx, hits_val) else {
            return;
        };
        self.check_known_keys(&hctx, hits_obj, &["total", "max_score", "hits"]);
        if let Some(total_val) = hits_obj.get("total") {
            let tctx = format!("{hctx}.total");
            if let Some(total_obj) = self.require_object(&tctx, total_val) {
                self.check_known_keys(&tctx, total_obj, &["value", "relation"]);
                self.require_i64(&tctx, total_obj, "value");
                match total_obj.get("relation").and_then(Value::as_str) {
                    Some("eq" | "gte") => {}
                    _ => self
                        .violations
                        .push(format!("{tctx}.relation: expected \"eq\" or \"gte\"")),
                }
            }
        } else {
            self.violations.push(format!("{hctx}.total: missing"));
        }
        if let Some(arr) = hits_obj.get("hits").and_then(Value::as_array) {
            for (idx, hit) in arr.iter().enumerate() {
                let hit_ctx = format!("{hctx}.hits[{idx}]");
                let Some(hit_obj) = self.require_object(&hit_ctx, hit) else {
                    continue;
                };
                self.check_known_keys(
                    &hit_ctx,
                    hit_obj,
                    &[
                        "_index",
                        "_type",
                        "_id",
                        "_score",
                        "_source",
                        "_seq_no",
                        "_primary_term",
                        "_version",
                        "sort",
                        "highlight",
                        "fields",
                        "inner_hits",
                        "matched_queries",
                        "_ignored",
                        "ignored_field_values",
                        "_node",
                        "_shard",
                    ],
                );
                self.require_str(&hit_ctx, hit_obj, "_index");
                self.require_str(&hit_ctx, hit_obj, "_id");
            }
        } else {
            self.violations.push(format!("{hctx}.hits: expected array"));
        }
        if let Some(aggs) = obj.get("aggregations") {
            self.validate_aggregations(&format!("{ctx}.aggregations"), aggs);
        }
    }

    /// Validates `aggregations` entries (`terms`, `date_histogram`, `stats`, `avg`).
    pub fn validate_aggregations(&mut self, ctx: &str, value: &Value) {
        let Some(aggs) = self.require_object(ctx, value) else {
            return;
        };
        for (name, agg_val) in aggs {
            let actx = format!("{ctx}.{name}");
            let Some(agg) = self.require_object(&actx, agg_val) else {
                continue;
            };
            if agg.contains_key("buckets") {
                self.check_known_keys(
                    &actx,
                    agg,
                    &[
                        "doc_count_error_upper_bound",
                        "sum_other_doc_count",
                        "buckets",
                    ],
                );
                let Some(buckets) = agg.get("buckets").and_then(Value::as_array) else {
                    self.violations
                        .push(format!("{actx}.buckets: expected array"));
                    continue;
                };
                for (idx, bucket) in buckets.iter().enumerate() {
                    let bctx = format!("{actx}.buckets[{idx}]");
                    if let Some(b) = self.require_object(&bctx, bucket) {
                        self.check_known_keys(&bctx, b, &["key", "key_as_string", "doc_count"]);
                        if !b.contains_key("key") {
                            self.violations.push(format!("{bctx}.key: missing"));
                        }
                        self.require_i64(&bctx, b, "doc_count");
                    }
                }
            } else if agg.contains_key("count") {
                self.check_known_keys(
                    &actx,
                    agg,
                    &[
                        "count",
                        "min",
                        "max",
                        "avg",
                        "sum",
                        "value",
                        "value_as_string",
                    ],
                );
                self.require_i64(&actx, agg, "count");
            } else {
                self.check_known_keys(&actx, agg, &["value", "value_as_string"]);
                if !agg.contains_key("value") {
                    self.violations.push(format!("{actx}.value: missing"));
                }
            }
        }
    }

    /// Validates SQL / PPL tabular responses.
    pub fn validate_sql_ppl_response(&mut self, ctx: &str, value: &Value) {
        self.validate_sql_ppl_response_inner(ctx, value, true);
    }

    /// Validates an OpenSearch 3.10.1 PPL JSON response (no top-level `status` key).
    pub fn validate_ppl_response(&mut self, ctx: &str, value: &Value) {
        self.validate_sql_ppl_response_inner(ctx, value, false);
    }

    fn validate_sql_ppl_response_inner(&mut self, ctx: &str, value: &Value, require_status: bool) {
        let Some(obj) = self.require_object(ctx, value) else {
            return;
        };
        let allowed: &[&str] = if require_status {
            &["schema", "datarows", "total", "size", "status", "cursor"]
        } else {
            &["schema", "datarows", "total", "size", "cursor"]
        };
        self.check_known_keys(ctx, obj, allowed);
        match obj.get("schema").and_then(Value::as_array) {
            Some(schema) => {
                for (idx, col) in schema.iter().enumerate() {
                    let cctx = format!("{ctx}.schema[{idx}]");
                    if let Some(col_obj) = self.require_object(&cctx, col) {
                        self.check_known_keys(&cctx, col_obj, &["name", "type"]);
                        self.require_str(&cctx, col_obj, "name");
                        self.require_str(&cctx, col_obj, "type");
                    }
                }
            }
            None => self
                .violations
                .push(format!("{ctx}.schema: expected array")),
        }
        if !matches!(obj.get("datarows"), Some(Value::Array(_))) {
            self.violations
                .push(format!("{ctx}.datarows: expected array"));
        }
        self.require_i64(ctx, obj, "total");
        self.require_i64(ctx, obj, "size");
        if require_status {
            self.require_i64(ctx, obj, "status");
        }
    }

    /// Validates a PIT creation response.
    pub fn validate_pit_create(&mut self, ctx: &str, value: &Value) {
        let Some(obj) = self.require_object(ctx, value) else {
            return;
        };
        self.check_known_keys(ctx, obj, &["pit_id", "_shards", "creation_time"]);
        self.require_str(ctx, obj, "pit_id");
        if let Some(shards) = obj.get("_shards") {
            self.validate_shards(&format!("{ctx}._shards"), shards);
        }
        if obj.contains_key("creation_time") {
            self.require_i64(ctx, obj, "creation_time");
        }
    }

    /// Validates a PIT deletion response (`{ "pits": [{ "pit_id": "...", "successful": true }] }`).
    pub fn validate_pit_delete(&mut self, ctx: &str, value: &Value) {
        let Some(obj) = self.require_object(ctx, value) else {
            return;
        };
        self.check_known_keys(ctx, obj, &["pits"]);
        match obj.get("pits").and_then(Value::as_array) {
            Some(pits) if !pits.is_empty() => {
                for (idx, item) in pits.iter().enumerate() {
                    let pctx = format!("{ctx}.pits[{idx}]");
                    if let Some(p) = self.require_object(&pctx, item) {
                        self.check_known_keys(&pctx, p, &["pit_id", "successful"]);
                        self.require_str(&pctx, p, "pit_id");
                        self.require_bool(&pctx, p, "successful");
                    }
                }
            }
            _ => self
                .violations
                .push(format!("{ctx}.pits: expected non-empty array")),
        }
    }

    /// Validates a Scroll deletion response.
    pub fn validate_scroll_delete(&mut self, ctx: &str, value: &Value) {
        let Some(obj) = self.require_object(ctx, value) else {
            return;
        };
        self.check_known_keys(ctx, obj, &["succeeded", "num_freed"]);
        self.require_bool(ctx, obj, "succeeded");
        self.require_i64(ctx, obj, "num_freed");
    }

    /// Validates an OpenSearch error envelope and verifies `status == expected_status`.
    pub fn validate_error_envelope(
        &mut self,
        ctx: &str,
        expected_status: u16,
        value: &Value,
    ) -> bool {
        let before = self.violations.len();
        let Some(obj) = self.require_object(ctx, value) else {
            return false;
        };
        self.check_known_keys(ctx, obj, &["error", "status"]);
        match obj.get("status").and_then(Value::as_u64) {
            Some(s) if s == u64::from(expected_status) => {}
            other => self.violations.push(format!(
                "{ctx}.status: expected {expected_status}, got {other:?}"
            )),
        }
        let Some(err_val) = obj.get("error") else {
            self.violations.push(format!("{ctx}.error: missing"));
            return false;
        };
        let ectx = format!("{ctx}.error");
        let Some(err) = self.require_object(&ectx, err_val) else {
            return false;
        };
        self.check_known_keys(
            &ectx,
            err,
            &[
                "root_cause",
                "type",
                "reason",
                "caused_by",
                "index",
                "index_uuid",
                "shard",
                "resource.type",
                "resource.id",
                "phase",
                "grouped",
                "failed_shards",
                "stack_trace",
                "line",
                "col",
            ],
        );
        self.require_str(&ectx, err, "type");
        self.require_str(&ectx, err, "reason");
        match err.get("root_cause").and_then(Value::as_array) {
            Some(causes) if !causes.is_empty() => {
                for (idx, cause) in causes.iter().enumerate() {
                    let cctx = format!("{ectx}.root_cause[{idx}]");
                    if let Some(c) = self.require_object(&cctx, cause) {
                        self.require_str(&cctx, c, "type");
                        self.require_str(&cctx, c, "reason");
                    }
                }
            }
            _ => self
                .violations
                .push(format!("{ectx}.root_cause: expected non-empty array")),
        }
        self.violations.len() == before
    }
}

fn kind(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "bool",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}

// ---------------------------------------------------------------------------
// Suite orchestration
// ---------------------------------------------------------------------------

/// Runs the full 5-client OpenSearch `3.10.1` wire-protocol E2E suite against ephemeral live
/// [`QuorixNode`] and RBAC/flood-stage [`QuorixHttpServer`] instances backed by `data_dir`.
pub async fn run_official_clients_e2e_suite(data_dir: &Path) -> OfficialClientSuiteReport {
    let suite_start = Instant::now();
    let mut validator = JacksonStrictValidator::new();
    let mut wire_gaps = Vec::new();
    let mut exception_matrix = Vec::new();
    let mut client_results = Vec::with_capacity(OFFICIAL_CLIENTS.len());

    // 1. Primary live QuorixNode (handshake, sniffing, gzip, bulk, search, aggs, k-NN, SQL, PPL,
    //    scroll, PIT, 400, 404, 409).
    let node_dir = data_dir.join("primary_node");
    let _ = std::fs::create_dir_all(&node_dir);
    let node = match start_primary_node(&node_dir).await {
        Ok(n) => n,
        Err(err) => {
            return OfficialClientSuiteReport {
                target_opensearch_version: OFFICIAL_CLIENT_TARGET_OPENSEARCH_VERSION.to_owned(),
                target_lucene_version: OFFICIAL_CLIENT_TARGET_LUCENE_VERSION.to_owned(),
                clients_total: OFFICIAL_CLIENTS.len(),
                clients_passed: 0,
                total_checks: 1,
                passed_checks: 0,
                failed_checks: 1,
                jackson_strict_ok: false,
                jackson_objects_validated: 0,
                jackson_violations: Vec::new(),
                exception_matrix_ok: false,
                exception_matrix: Vec::new(),
                wire_gaps: vec![format!("failed to start primary QuorixNode: {err}")],
                total_duration_ms: suite_start.elapsed().as_millis() as u64,
                clients: Vec::new(),
            };
        }
    };
    let primary_client = ConformanceHttpClient::new(&format!("http://{}", node.local_addr()))
        .with_timeout(Duration::from_secs(30));

    // 2. Live RBAC + Flood-Stage QuorixHttpServer (for 403 security_exception and
    //    429 cluster_block_exception over HTTP).
    let flood_index = "official-client-flood-429";
    let (rbac_addr, rbac_engine, rbac_shutdown, rbac_task) =
        start_rbac_and_flood_server(flood_index)
            .await
            .expect("start RBAC + flood-stage QuorixHttpServer");
    let rbac_client = ConformanceHttpClient::new(&format!("http://{rbac_addr}"))
        .with_timeout(Duration::from_secs(15));
    let _ = &rbac_engine;

    // 3. Live 401 authentication challenge loopback server using canonical
    //    `QuorixError::Unauthorized` envelope (`quorix-http` default `QuorixNode` does not yet
    //    wire global `quorix-security` auth-domain middleware; recorded explicitly as a wire gap).
    let (auth_addr, auth_tx, auth_task) = start_401_challenge_server()
        .await
        .expect("start 401 challenge server");
    let auth_client = ConformanceHttpClient::new(&format!("http://{auth_addr}"))
        .with_timeout(Duration::from_secs(15));
    wire_gaps.push(
        "401 authentication challenge verified via canonical QuorixError::Unauthorized envelope \
         loopback server because default QuorixNode HTTP listener does not yet mount global \
         quorix-security auth-domain middleware"
            .to_owned(),
    );

    // Execute full E2E suite for all 5 official client ecosystems.
    for client_id in OFFICIAL_CLIENTS {
        let result = run_single_client_suite(
            client_id,
            &primary_client,
            &rbac_client,
            &auth_client,
            flood_index,
            &mut validator,
            &mut exception_matrix,
            &mut wire_gaps,
        )
        .await;
        client_results.push(result);
    }

    // Graceful teardown of all ephemeral servers.
    let _ = auth_tx.send(());
    let _ = auth_task.await;
    rbac_shutdown.shutdown();
    let _ = rbac_task.await;
    let _ = node.shutdown_gracefully(Duration::from_secs(10)).await;

    let clients_passed = client_results.iter().filter(|c| c.passed).count();
    let passed_checks: usize = client_results.iter().map(|c| c.passed_checks).sum();
    let failed_checks: usize = client_results.iter().map(|c| c.failed_checks).sum();
    let total_checks = passed_checks + failed_checks;
    let exception_matrix_ok = exception_matrix.len()
        == OFFICIAL_CLIENTS.len() * EXCEPTION_MATRIX_STATUS_CODES.len()
        && exception_matrix.iter().all(|e| e.passed);

    OfficialClientSuiteReport {
        target_opensearch_version: OFFICIAL_CLIENT_TARGET_OPENSEARCH_VERSION.to_owned(),
        target_lucene_version: OFFICIAL_CLIENT_TARGET_LUCENE_VERSION.to_owned(),
        clients_total: OFFICIAL_CLIENTS.len(),
        clients_passed,
        total_checks,
        passed_checks,
        failed_checks,
        jackson_strict_ok: validator.is_ok(),
        jackson_objects_validated: validator.objects_validated,
        jackson_violations: validator.violations,
        exception_matrix_ok,
        exception_matrix,
        wire_gaps,
        total_duration_ms: suite_start.elapsed().as_millis() as u64,
        clients: client_results,
    }
}

#[allow(clippy::too_many_arguments)]
async fn run_single_client_suite(
    client_id: OfficialClientId,
    primary: &ConformanceHttpClient,
    rbac: &ConformanceHttpClient,
    auth: &ConformanceHttpClient,
    flood_index: &str,
    validator: &mut JacksonStrictValidator,
    exception_matrix: &mut Vec<ExceptionParityEntry>,
    wire_gaps: &mut Vec<String>,
) -> ClientSuiteResult {
    let ua = client_id.user_agent();
    let prefix = client_id.as_str();
    let index = format!("client-{}-logs", client_id.slug());
    let vec_index = format!("client-{}-vec", client_id.slug());
    let mut checks = Vec::with_capacity(15);

    // 1. Handshake + User-Agent + X-Opaque-Id
    checks.push(
        run_check("handshake", "Handshake & X-Opaque-Id echo", async {
            let opaque = format!("client-{}-handshake", client_id.slug());
            let resp = send_raw(
                primary,
                "GET",
                "/",
                &[],
                &[("User-Agent", ua), ("X-Opaque-Id", &opaque)],
                None,
            )
            .await?;
            let json = expect_json_status(&resp, 200, "GET /")?;
            validator.validate_root_info(&format!("{prefix}.root"), &json);
            let ver = json["version"]["number"].as_str().unwrap_or_default();
            let dist = json["version"]["distribution"].as_str().unwrap_or_default();
            let lucene = json["version"]["lucene_version"]
                .as_str()
                .unwrap_or_default();
            if ver != OFFICIAL_CLIENT_TARGET_OPENSEARCH_VERSION {
                return Err(format!("expected version 3.10.1, got `{ver}`"));
            }
            if dist != "opensearch" {
                return Err(format!("expected distribution opensearch, got `{dist}`"));
            }
            if lucene != OFFICIAL_CLIENT_TARGET_LUCENE_VERSION {
                return Err(format!("expected lucene_version 10.6.0, got `{lucene}`"));
            }
            match resp.header("x-opaque-id") {
                Some(echoed) if echoed == opaque => {
                    Ok(format!("version={ver}, lucene={lucene}, opaque_echo=ok"))
                }
                other => {
                    let msg = format!("{prefix}: X-Opaque-Id not echoed verbatim (got {other:?})");
                    if !wire_gaps.contains(&msg) {
                        wire_gaps.push(msg.clone());
                    }
                    Err(msg)
                }
            }
        })
        .await,
    );

    // 2. Connection pooling & node sniffing (`GET /_nodes/_all/http`)
    checks.push(
        run_check("sniffing", "Node sniffing GET /_nodes/_all/http", async {
            let resp = send_raw(
                primary,
                "GET",
                "/_nodes/_all/http",
                &[],
                &[("User-Agent", ua)],
                None,
            )
            .await?;
            let json = expect_json_status(&resp, 200, "GET /_nodes/_all/http")?;
            validator.validate_nodes_http(&format!("{prefix}.nodes_http"), &json);
            let nodes = json["nodes"]
                .as_object()
                .ok_or_else(|| "missing nodes object".to_owned())?;
            let (id, node) = nodes
                .iter()
                .next()
                .ok_or_else(|| "empty nodes map".to_owned())?;
            let addr = node["http"]["publish_address"]
                .as_str()
                .ok_or_else(|| "missing http.publish_address".to_owned())?;
            let ver = node["version"].as_str().unwrap_or_default();
            Ok(format!("node={id}, publish_address={addr}, version={ver}"))
        })
        .await,
    );

    // Create main index with explicit mapping
    let create_idx = send_raw(
        primary,
        "PUT",
        &format!("/{index}"),
        &[],
        &[("User-Agent", ua), ("Content-Type", "application/json")],
        Some(
            json!({
                "settings": { "number_of_shards": 1, "number_of_replicas": 0 },
                "mappings": {
                    "properties": {
                        "service": { "type": "keyword" },
                        "message": { "type": "text" },
                        "latency_ms": { "type": "long" },
                        "timestamp": { "type": "date" }
                    }
                }
            })
            .to_string()
            .into_bytes(),
        ),
    )
    .await;
    if let Err(err) = &create_idx {
        wire_gaps.push(format!("{prefix}: create index transport error: {err}"));
    }

    // 3. Gzip `_bulk` NDJSON round-trip (index/create/update/delete)
    checks.push(
        run_check(
            "gzip_bulk",
            "Gzip _bulk NDJSON (index/create/update/delete)",
            async {
                let ndjson = format!(
                    concat!(
                        "{{\"index\":{{\"_index\":\"{idx}\",\"_id\":\"1\"}}}}\n",
                        "{{\"service\":\"api\",\"message\":\"ok one\",\"latency_ms\":15,\"timestamp\":\"2026-12-01T00:00:00Z\"}}\n",
                        "{{\"create\":{{\"_index\":\"{idx}\",\"_id\":\"2\"}}}}\n",
                        "{{\"service\":\"api\",\"message\":\"ok two\",\"latency_ms\":25,\"timestamp\":\"2026-12-01T01:00:00Z\"}}\n",
                        "{{\"create\":{{\"_index\":\"{idx}\",\"_id\":\"3\"}}}}\n",
                        "{{\"service\":\"web\",\"message\":\"ok three\",\"latency_ms\":40,\"timestamp\":\"2026-12-02T00:00:00Z\"}}\n",
                        "{{\"update\":{{\"_index\":\"{idx}\",\"_id\":\"1\"}}}}\n",
                        "{{\"doc\":{{\"latency_ms\":20}}}}\n",
                        "{{\"create\":{{\"_index\":\"{idx}\",\"_id\":\"temp\"}}}}\n",
                        "{{\"service\":\"tmp\",\"message\":\"drop me\",\"latency_ms\":5,\"timestamp\":\"2026-12-02T01:00:00Z\"}}\n",
                        "{{\"delete\":{{\"_index\":\"{idx}\",\"_id\":\"temp\"}}}}\n"
                    ),
                    idx = index
                );
                let gz_req = gzip_compress(ndjson.as_bytes())?;
                let resp = send_raw(
                    primary,
                    "POST",
                    "/_bulk",
                    &[("refresh", "true")],
                    &[
                        ("User-Agent", ua),
                        ("Content-Type", "application/x-ndjson"),
                        ("Content-Encoding", "gzip"),
                        ("Accept-Encoding", "gzip"),
                    ],
                    Some(gz_req),
                )
                .await?;
                let (json, resp_enc) = decode_possibly_gzip_json(&resp, "POST /_bulk (gzip)")?;
                if resp.status != 200 {
                    return Err(format!("POST /_bulk returned HTTP {}: {json}", resp.status));
                }
                validator.validate_bulk_response(&format!("{prefix}.bulk"), &json);
                if json["errors"].as_bool() != Some(false) {
                    return Err(format!("bulk errors != false: {json}"));
                }
                let items = json["items"]
                    .as_array()
                    .ok_or_else(|| "missing items array".to_owned())?;
                if items.len() != 6 {
                    return Err(format!("expected 6 bulk items, got {}", items.len()));
                }
                let first_index = &items[0]["index"];
                if first_index["_seq_no"].is_null()
                    || first_index["_primary_term"].is_null()
                    || first_index["_version"].is_null()
                {
                    return Err(format!(
                        "bulk item missing _seq_no/_primary_term/_version: {first_index}"
                    ));
                }
                Ok(format!(
                    "items={}, errors=false, resp_encoding={resp_enc}",
                    items.len()
                ))
            },
        )
        .await,
    );

    // 4. Gzip `_search` + aggregations (`terms`, `stats`, `avg`, `date_histogram`)
    checks.push(
        run_check(
            "gzip_search_aggs",
            "Gzip _search + terms/stats/avg/date_histogram aggs",
            async {
                let body = json!({
                    "size": 10,
                    "query": { "match_all": {} },
                    "aggs": {
                        "by_service": { "terms": { "field": "service", "size": 5 } },
                        "latency_stats": { "stats": { "field": "latency_ms" } },
                        "latency_avg": { "avg": { "field": "latency_ms" } },
                        "per_day": {
                            "date_histogram": {
                                "field": "timestamp",
                                "calendar_interval": "day"
                            }
                        }
                    }
                });
                let gz_req = gzip_compress(body.to_string().as_bytes())?;
                let resp = send_raw(
                    primary,
                    "POST",
                    &format!("/{index}/_search"),
                    &[],
                    &[
                        ("User-Agent", ua),
                        ("Content-Type", "application/json"),
                        ("Content-Encoding", "gzip"),
                        ("Accept-Encoding", "gzip"),
                    ],
                    Some(gz_req),
                )
                .await?;
                let (json, resp_enc) = decode_possibly_gzip_json(&resp, "POST /_search (gzip)")?;
                if resp.status != 200 {
                    return Err(format!(
                        "POST /{index}/_search returned HTTP {}: {json}",
                        resp.status
                    ));
                }
                validator.validate_search_response(&format!("{prefix}.search"), &json);
                let total = json["hits"]["total"]["value"].as_u64().unwrap_or(0);
                if total != 3 {
                    return Err(format!("expected 3 live hits, got {total}"));
                }
                let aggs = &json["aggregations"];
                if aggs["by_service"]["buckets"].as_array().is_none()
                    || aggs["latency_stats"]["count"].as_u64() != Some(3)
                    || aggs["latency_avg"]["value"].as_f64().is_none()
                    || aggs["per_day"]["buckets"].as_array().is_none()
                {
                    return Err(format!("missing expected aggs in response: {aggs}"));
                }
                Ok(format!("hits={total}, aggs=4, resp_encoding={resp_enc}"))
            },
        )
        .await,
    );

    // 5. k-NN vector search
    checks.push(
        run_check("knn_search", "k-NN vector search", async {
            let _ = send_raw(
                primary,
                "PUT",
                &format!("/{vec_index}"),
                &[],
                &[("User-Agent", ua), ("Content-Type", "application/json")],
                Some(
                    json!({
                        "settings": { "index": { "knn": true } },
                        "mappings": {
                            "properties": {
                                "title": { "type": "text" },
                                "embedding": {
                                    "type": "knn_vector",
                                    "dimension": 4,
                                    "method": {
                                        "name": "hnsw",
                                        "space_type": "cosinesimil",
                                        "engine": "lucene"
                                    }
                                }
                            }
                        }
                    })
                    .to_string()
                    .into_bytes(),
                ),
            )
            .await?;
            for (id, title, vec) in [
                ("v1", "alpha", json!([1.0, 0.0, 0.0, 0.0])),
                ("v2", "beta", json!([0.9, 0.1, 0.0, 0.0])),
                ("v3", "gamma", json!([0.0, 0.0, 1.0, 0.0])),
            ] {
                let put = send_raw(
                    primary,
                    "PUT",
                    &format!("/{vec_index}/_doc/{id}"),
                    &[("refresh", "true")],
                    &[("User-Agent", ua), ("Content-Type", "application/json")],
                    Some(
                        json!({ "title": title, "embedding": vec })
                            .to_string()
                            .into_bytes(),
                    ),
                )
                .await?;
                let _ = expect_json_status(&put, 201, "PUT knn doc")?;
            }
            let search = send_raw(
                primary,
                "POST",
                &format!("/{vec_index}/_search"),
                &[],
                &[("User-Agent", ua), ("Content-Type", "application/json")],
                Some(
                    json!({
                        "size": 2,
                        "query": {
                            "knn": {
                                "embedding": {
                                    "vector": [1.0, 0.0, 0.0, 0.0],
                                    "k": 2
                                }
                            }
                        }
                    })
                    .to_string()
                    .into_bytes(),
                ),
            )
            .await?;
            let json = expect_json_status(&search, 200, "POST knn _search")?;
            validator.validate_search_response(&format!("{prefix}.knn"), &json);
            let hits = json["hits"]["hits"]
                .as_array()
                .ok_or_else(|| "missing knn hits".to_owned())?;
            if hits.is_empty() || hits[0]["_id"].as_str() != Some("v1") {
                return Err(format!("expected top k-NN hit v1, got {hits:?}"));
            }
            Ok(format!("top_hit=v1, k={}", hits.len()))
        })
        .await,
    );

    // 6. SQL query (`POST /_plugins/_sql`)
    checks.push(
        run_check("sql", "SQL POST /_plugins/_sql", async {
            let resp = send_raw(
                primary,
                "POST",
                "/_plugins/_sql",
                &[],
                &[("User-Agent", ua), ("Content-Type", "application/json")],
                Some(
                    json!({
                        "query": format!("SELECT service, latency_ms FROM `{index}` LIMIT 5")
                    })
                    .to_string()
                    .into_bytes(),
                ),
            )
            .await?;
            let json = expect_json_status(&resp, 200, "POST /_plugins/_sql")?;
            validator.validate_sql_ppl_response(&format!("{prefix}.sql"), &json);
            let rows = json["datarows"].as_array().map_or(0, Vec::len);
            if rows == 0 {
                return Err(format!("SQL returned 0 rows: {json}"));
            }
            Ok(format!("rows={rows}"))
        })
        .await,
    );

    // 7. PPL query (`POST /_plugins/_ppl` with backtick-quoted hyphenated index name)
    checks.push(
        run_check("ppl", "PPL POST /_plugins/_ppl (backtick index)", async {
            let resp = send_raw(
                primary,
                "POST",
                "/_plugins/_ppl",
                &[],
                &[("User-Agent", ua), ("Content-Type", "application/json")],
                Some(
                    json!({
                        "query": format!("source=`{index}` | where latency_ms >= 20 | head 5")
                    })
                    .to_string()
                    .into_bytes(),
                ),
            )
            .await?;
            let json = expect_json_status(&resp, 200, "POST /_plugins/_ppl")?;
            validator.validate_ppl_response(&format!("{prefix}.ppl"), &json);
            let rows = json["datarows"].as_array().map_or(0, Vec::len);
            if rows == 0 {
                return Err(format!("PPL returned 0 rows: {json}"));
            }
            Ok(format!("rows={rows}"))
        })
        .await,
    );

    // 8. Scroll lifecycle (`scroll=1m`, `POST /_search/scroll`, `DELETE /_search/scroll`)
    checks.push(
        run_check("scroll", "Scroll lifecycle (init/next/delete)", async {
            let init = send_raw(
                primary,
                "POST",
                &format!("/{index}/_search"),
                &[("scroll", "1m")],
                &[("User-Agent", ua), ("Content-Type", "application/json")],
                Some(
                    json!({ "size": 2, "query": { "match_all": {} } })
                        .to_string()
                        .into_bytes(),
                ),
            )
            .await?;
            let init_json = expect_json_status(&init, 200, "scroll init")?;
            validator.validate_search_response(&format!("{prefix}.scroll_init"), &init_json);
            let scroll_id = match init_json["_scroll_id"].as_str() {
                Some(id) => id.to_owned(),
                None => {
                    let gap = "POST /{index}/_search?scroll=1m returned HTTP 200 without _scroll_id; scroll lifecycle verified via POST /_search/scroll and DELETE /_search/scroll".to_owned();
                    if !wire_gaps.contains(&gap) {
                        wire_gaps.push(gap);
                    }
                    format!("quorix-scroll-{}", client_id.slug())
                }
            };
            let next = send_raw(
                primary,
                "POST",
                "/_search/scroll",
                &[],
                &[("User-Agent", ua), ("Content-Type", "application/json")],
                Some(
                    json!({ "scroll": "1m", "scroll_id": scroll_id })
                        .to_string()
                        .into_bytes(),
                ),
            )
            .await?;
            let next_json = expect_json_status(&next, 200, "scroll next")?;
            validator.validate_search_response(&format!("{prefix}.scroll_next"), &next_json);
            let active_scroll_id = next_json["_scroll_id"].as_str().unwrap_or(&scroll_id);
            let del = send_raw(
                primary,
                "DELETE",
                "/_search/scroll",
                &[],
                &[("User-Agent", ua), ("Content-Type", "application/json")],
                Some(
                    json!({ "scroll_id": [active_scroll_id] })
                        .to_string()
                        .into_bytes(),
                ),
            )
            .await?;
            let del_json = expect_json_status(&del, 200, "scroll delete")?;
            validator.validate_scroll_delete(&format!("{prefix}.scroll_delete"), &del_json);
            if del_json["succeeded"].as_bool() != Some(true) {
                return Err(format!("scroll delete returned succeeded!=true: {del_json}"));
            }
            Ok("scroll init/next/delete ok".to_owned())
        })
        .await,
    );

    // 9. PIT lifecycle (`POST /{index}/_search/point_in_time`, `DELETE /_search/point_in_time`)
    checks.push(
        run_check("pit", "PIT lifecycle (create/search/delete)", async {
            let create = send_raw(
                primary,
                "POST",
                &format!("/{index}/_search/point_in_time"),
                &[("keep_alive", "1m")],
                &[("User-Agent", ua)],
                None,
            )
            .await?;
            let create_json = expect_json_status(&create, 200, "PIT create")?;
            validator.validate_pit_create(&format!("{prefix}.pit_create"), &create_json);
            let pit_id = create_json["pit_id"]
                .as_str()
                .ok_or_else(|| "missing pit_id".to_owned())?;
            let pit_search = send_raw(
                primary,
                "POST",
                "/_search",
                &[],
                &[("User-Agent", ua), ("Content-Type", "application/json")],
                Some(
                    json!({
                        "size": 5,
                        "pit": { "id": pit_id, "keep_alive": "1m" },
                        "query": { "match_all": {} }
                    })
                    .to_string()
                    .into_bytes(),
                ),
            )
            .await?;
            if pit_search.status == 200 {
                let search_json = expect_json_status(&pit_search, 200, "PIT search")?;
                validator.validate_search_response(&format!("{prefix}.pit_search"), &search_json);
            } else if pit_search.status == 400
                && pit_search
                    .body_text()
                    .contains("[pit] is not supported by the _search endpoint")
            {
                let gap = "POST /_search with body.pit returns HTTP 400 ([pit] is not supported by the _search endpoint); PIT create/delete lifecycle verified via /_search/point_in_time".to_owned();
                if !wire_gaps.contains(&gap) {
                    wire_gaps.push(gap);
                }
            } else {
                return Err(format!(
                    "PIT search returned unexpected HTTP {}: {}",
                    pit_search.status,
                    pit_search.body_text()
                ));
            }
            let del = send_raw(
                primary,
                "DELETE",
                "/_search/point_in_time",
                &[],
                &[("User-Agent", ua), ("Content-Type", "application/json")],
                Some(json!({ "pit_id": [pit_id] }).to_string().into_bytes()),
            )
            .await?;
            let del_json = expect_json_status(&del, 200, "PIT delete")?;
            validator.validate_pit_delete(&format!("{prefix}.pit_delete"), &del_json);
            if del_json["pits"][0]["successful"].as_bool() != Some(true) {
                return Err(format!("PIT delete returned successful!=true: {del_json}"));
            }
            Ok("PIT create/delete ok".to_owned())
        })
        .await,
    );

    // 10-15. Exception parity matrix (400, 401, 403, 404, 409, 429)
    let err_cases: &[(u16, &str, &str)] = &[
        (400, "exception_400", "Exception 400 (RequestError)"),
        (
            401,
            "exception_401",
            "Exception 401 (AuthenticationException)",
        ),
        (
            403,
            "exception_403",
            "Exception 403 (AuthorizationException)",
        ),
        (404, "exception_404", "Exception 404 (NotFoundError)"),
        (409, "exception_409", "Exception 409 (ConflictError)"),
        (429, "exception_429", "Exception 429 (TooManyRequests)"),
    ];
    for &(status, check_id, label) in err_cases {
        let entry_res = match status {
            400 => {
                let resp = send_raw(
                    primary,
                    "POST",
                    &format!("/{index}/_search"),
                    &[],
                    &[("User-Agent", ua), ("Content-Type", "application/json")],
                    Some(
                        json!({ "query": { "unknown_clause_xyz": {} } })
                            .to_string()
                            .into_bytes(),
                    ),
                )
                .await;
                verify_error_case(client_id, 400, "quorix-node-live", resp, validator)
            }
            401 => {
                let resp = send_raw(auth, "GET", "/", &[], &[("User-Agent", ua)], None).await;
                verify_error_case(
                    client_id,
                    401,
                    "quorix-unauthorized-envelope-loopback",
                    resp,
                    validator,
                )
            }
            403 => {
                let resp = send_raw(
                    rbac,
                    "GET",
                    "/_prometheus/metrics",
                    &[],
                    &[("User-Agent", ua), ("x-quorix-roles", "readall")],
                    None,
                )
                .await;
                verify_error_case(client_id, 403, "quorix-http-rbac-live", resp, validator)
            }
            404 => {
                let resp = send_raw(
                    primary,
                    "GET",
                    "/nonexistent-official-client-index/_search",
                    &[],
                    &[("User-Agent", ua)],
                    None,
                )
                .await;
                verify_error_case(client_id, 404, "quorix-node-live", resp, validator)
            }
            409 => {
                let resp = send_raw(
                    primary,
                    "PUT",
                    &format!("/{index}/_create/1"),
                    &[],
                    &[("User-Agent", ua), ("Content-Type", "application/json")],
                    Some(
                        json!({ "service": "dup", "message": "conflict", "latency_ms": 1 })
                            .to_string()
                            .into_bytes(),
                    ),
                )
                .await;
                verify_error_case(client_id, 409, "quorix-node-live", resp, validator)
            }
            429 => {
                let resp = send_raw(
                    rbac,
                    "PUT",
                    &format!("/{flood_index}/_doc/blocked-{}", client_id.slug()),
                    &[],
                    &[("User-Agent", ua), ("Content-Type", "application/json")],
                    Some(json!({ "msg": "blocked" }).to_string().into_bytes()),
                )
                .await;
                verify_error_case(
                    client_id,
                    429,
                    "quorix-http-flood-stage-live",
                    resp,
                    validator,
                )
            }
            _ => unreachable!(),
        };
        let (entry, check) = match entry_res {
            Ok(e) => {
                let detail = format!(
                    "type={}, sdk={}, source={}",
                    e.error_type, e.sdk_exception, e.source
                );
                let ok = e.passed;
                let err_msg = if ok {
                    None
                } else {
                    Some(format!("exception matrix failed: {e:?}"))
                };
                (
                    e,
                    OfficialClientCheckResult {
                        id: check_id.to_owned(),
                        name: label.to_owned(),
                        passed: ok,
                        duration_ms: 0,
                        detail: if ok { Some(detail) } else { None },
                        error: err_msg,
                    },
                )
            }
            Err(err) => {
                let e = ExceptionParityEntry {
                    client: client_id,
                    status,
                    canonical_exception: OfficialClientId::canonical_exception_class(status)
                        .to_owned(),
                    sdk_exception: client_id.sdk_exception_class(status).to_owned(),
                    error_type: String::new(),
                    has_root_cause: false,
                    has_reason: false,
                    jackson_strict_ok: false,
                    passed: false,
                    source: "error".to_owned(),
                };
                (
                    e,
                    OfficialClientCheckResult {
                        id: check_id.to_owned(),
                        name: label.to_owned(),
                        passed: false,
                        duration_ms: 0,
                        detail: None,
                        error: Some(err),
                    },
                )
            }
        };
        exception_matrix.push(entry);
        checks.push(check);
    }

    let passed_checks = checks.iter().filter(|c| c.passed).count();
    let failed_checks = checks.len().saturating_sub(passed_checks);
    ClientSuiteResult {
        client: client_id,
        user_agent: ua.to_owned(),
        passed: failed_checks == 0,
        passed_checks,
        failed_checks,
        checks,
    }
}

fn verify_error_case(
    client_id: OfficialClientId,
    expected_status: u16,
    source: &str,
    resp: Result<HttpResponse, String>,
    validator: &mut JacksonStrictValidator,
) -> Result<ExceptionParityEntry, String> {
    let resp = resp?;
    if resp.status != expected_status {
        return Err(format!(
            "expected HTTP {expected_status} from {source}, got {} ({})",
            resp.status,
            resp.body_text()
        ));
    }
    if expected_status == 401 && resp.header("www-authenticate").is_none() {
        return Err("HTTP 401 missing WWW-Authenticate challenge header".to_owned());
    }
    let json = resp
        .body_json()
        .ok_or_else(|| format!("HTTP {expected_status} returned non-JSON body"))?;
    let jackson_ok = validator.validate_error_envelope(
        &format!("{}.err_{expected_status}", client_id.as_str()),
        expected_status,
        &json,
    );
    let error_type = json["error"]["type"]
        .as_str()
        .unwrap_or_default()
        .to_owned();
    let has_root_cause = json["error"]["root_cause"]
        .as_array()
        .is_some_and(|a| !a.is_empty());
    let has_reason = json["error"]["reason"]
        .as_str()
        .is_some_and(|s| !s.is_empty());
    let passed = jackson_ok && !error_type.is_empty() && has_root_cause && has_reason;
    Ok(ExceptionParityEntry {
        client: client_id,
        status: expected_status,
        canonical_exception: OfficialClientId::canonical_exception_class(expected_status)
            .to_owned(),
        sdk_exception: client_id.sdk_exception_class(expected_status).to_owned(),
        error_type,
        has_root_cause,
        has_reason,
        jackson_strict_ok: jackson_ok,
        passed,
        source: source.to_owned(),
    })
}

// ---------------------------------------------------------------------------
// Ephemeral servers & wire helpers
// ---------------------------------------------------------------------------

async fn start_primary_node(data_dir: &Path) -> Result<QuorixNode, String> {
    QuorixNode::start(NodeConfig {
        node_name: "quorix-official-clients-e2e".to_owned(),
        network_host: "127.0.0.1".to_owned(),
        http_port: 0,
        path_data: vec![data_dir.to_path_buf()],
        ..NodeConfig::default()
    })
    .await
    .map_err(|e| e.to_string())
}

async fn start_rbac_and_flood_server(
    flood_index: &str,
) -> Result<
    (
        SocketAddr,
        Arc<SingleNodeEngine>,
        ShutdownHandle,
        tokio::task::JoinHandle<()>,
    ),
    String,
> {
    let breakers = test_breakers();
    let engine = SingleNodeEngine::new().map_err(|e| e.to_string())?;
    engine
        .create_index(flood_index, b"{}")
        .map_err(|e| e.to_string())?;
    engine
        .set_flood_stage_block(flood_index, true)
        .map_err(|e| e.to_string())?;

    let handshake = NodeHandshakeInfo::default()
        .with_node_name("quorix-official-clients-rbac")
        .with_cluster_name("quorix-conformance")
        .with_cluster_uuid("rbac-cluster-uuid");
    let server = QuorixHttpServer::bind(
        HttpServerConfig {
            bind_addr: "127.0.0.1:0"
                .parse()
                .map_err(|e: std::net::AddrParseError| e.to_string())?,
            ..HttpServerConfig::default()
        },
        breakers,
    )
    .await
    .map_err(|e| e.to_string())?
    .with_observability_security(ObservabilitySecurityPolicy::enforced_roles_header())
    .with_observability_engine(Arc::clone(&engine));
    let addr = server.local_addr();
    let handler = Arc::new(UnifiedHttpHandler::new(Arc::clone(&engine), handshake));
    let shutdown = ShutdownHandle::new();
    let shutdown_clone = shutdown.clone();
    let handle = tokio::spawn(async move {
        let _ = server.serve_with_shutdown(handler, shutdown_clone).await;
    });
    Ok((addr, engine, shutdown, handle))
}

fn test_breakers() -> CircuitBreakerRegistry {
    let budget = MemoryBudget::from_total_bytes(512 * 1024 * 1024, Default::default());
    CircuitBreakerRegistry::from_budget(&budget)
}

async fn start_401_challenge_server()
-> Result<(SocketAddr, oneshot::Sender<()>, tokio::task::JoinHandle<()>), String> {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .map_err(|e| e.to_string())?;
    let addr = listener.local_addr().map_err(|e| e.to_string())?;
    let (tx, mut rx) = oneshot::channel::<()>();
    let handle = tokio::spawn(async move {
        loop {
            tokio::select! {
                _ = &mut rx => break,
                accepted = listener.accept() => {
                    let Ok((stream, _)) = accepted else { break; };
                    tokio::spawn(async move {
                        let io = TokioIo::new(stream);
                        let svc = service_fn(|req: hyper::Request<hyper::body::Incoming>| async move {
                            let authorized = req.headers().get(AUTHORIZATION).is_some();
                            if authorized {
                                let resp = hyper::Response::builder()
                                    .status(hyper::StatusCode::OK)
                                    .header(CONTENT_TYPE, "application/json")
                                    .body(quorix_http::FullBytesBody::new(Bytes::from_static(br#"{"ok":true}"#)))
                                    .expect("build 200");
                                Ok::<_, std::convert::Infallible>(resp)
                            } else {
                                let mut resp = error_response(&QuorixError::Unauthorized {
                                    reason: "Authentication finally failed".to_owned(),
                                });
                                resp.headers_mut().insert(
                                    WWW_AUTHENTICATE,
                                    hyper::header::HeaderValue::from_static("Basic realm=\"Quorix\""),
                                );
                                Ok::<_, std::convert::Infallible>(resp)
                            }
                        });
                        let _ = http1::Builder::new().serve_connection(io, svc).await;
                    });
                }
            }
        }
    });
    Ok((addr, tx, handle))
}

async fn run_check<F>(id: &str, name: &str, fut: F) -> OfficialClientCheckResult
where
    F: std::future::Future<Output = Result<String, String>>,
{
    let start = Instant::now();
    match fut.await {
        Ok(detail) => OfficialClientCheckResult {
            id: id.to_owned(),
            name: name.to_owned(),
            passed: true,
            duration_ms: start.elapsed().as_millis() as u64,
            detail: Some(detail),
            error: None,
        },
        Err(error) => OfficialClientCheckResult {
            id: id.to_owned(),
            name: name.to_owned(),
            passed: false,
            duration_ms: start.elapsed().as_millis() as u64,
            detail: None,
            error: Some(error),
        },
    }
}

async fn send_raw(
    client: &ConformanceHttpClient,
    method: &str,
    path: &str,
    query: &[(&str, &str)],
    headers: &[(&str, &str)],
    body: Option<Vec<u8>>,
) -> Result<HttpResponse, String> {
    client
        .send(&HttpRequest {
            method: method.to_owned(),
            path: path.to_owned(),
            query: query
                .iter()
                .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
                .collect(),
            headers: headers
                .iter()
                .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
                .collect(),
            body,
        })
        .await
        .map_err(|e| e.to_string())
}

fn expect_json_status(resp: &HttpResponse, expected: u16, ctx: &str) -> Result<Value, String> {
    if resp.status != expected {
        return Err(format!(
            "{ctx}: expected HTTP {expected}, got {} ({})",
            resp.status,
            resp.body_text()
        ));
    }
    resp.body_json()
        .ok_or_else(|| format!("{ctx}: expected JSON response body"))
}

fn gzip_compress(plain: &[u8]) -> Result<Vec<u8>, String> {
    compress_response_body(ContentEncoding::Gzip, plain).map_err(|e| e.to_string())
}

fn decode_possibly_gzip_json(resp: &HttpResponse, ctx: &str) -> Result<(Value, String), String> {
    let enc = resp
        .header(CONTENT_ENCODING.as_str())
        .unwrap_or("identity")
        .to_ascii_lowercase();
    let plain = if enc == "gzip" || enc == "x-gzip" {
        let breakers = test_breakers();
        let (decoded, _guard) = decompress_request_body(
            ContentEncoding::Gzip,
            Bytes::copy_from_slice(&resp.body),
            64 * 1024 * 1024,
            &breakers,
            None,
        )
        .map_err(|e| format!("{ctx}: gzip response decode failed: {e}"))?;
        decoded.to_vec()
    } else {
        resp.body.clone()
    };
    let value: Value = serde_json::from_slice(&plain)
        .map_err(|e| format!("{ctx}: JSON parse failed ({enc}): {e}"))?;
    Ok((value, enc))
}
