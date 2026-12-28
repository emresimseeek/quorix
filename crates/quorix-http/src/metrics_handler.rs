//! Prometheus / OpenMetrics exporter (`GET /_prometheus/metrics`).
//!
//! Exports live telemetry from [`SingleNodeEngine`], [`CircuitBreakerRegistry`],
//! [`HttpMetrics`], and optional plugin/cluster gauges in standard Prometheus text
//! exposition format (`0.0.4`) or OpenMetrics (`1.0.0`) when negotiated via `Accept`.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use hyper::header::{ACCEPT, AUTHORIZATION, CONTENT_TYPE, HeaderMap, HeaderValue};
use hyper::{Method, Response, StatusCode};
use quorix_common::{
    BreakerKind, CircuitBreakerRegistry, OpenSearchErrorBody, OpenSearchErrorEnvelope, RootCause,
};

use crate::engine::SingleNodeEngine;
use crate::router::{HttpMethod, MethodMask, RouteDef};
use crate::server::{FullBytesBody, MatchedRoute, error_envelope_response};

/// Standard Prometheus text exposition media type (`0.0.4`).
pub const PROMETHEUS_CONTENT_TYPE: &str = "text/plain; version=0.0.4; charset=utf-8";

/// OpenMetrics text exposition media type (`1.0.0`).
pub const OPENMETRICS_CONTENT_TYPE: &str =
    "application/openmetrics-text; version=1.0.0; charset=utf-8";

/// Default HTTP histogram bucket upper bounds (seconds) for search query latency.
pub const SEARCH_LATENCY_BUCKETS_SECS: &[f64] = &[
    0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0,
];

/// Route header used when callers present pre-authenticated role claims (e.g. from an auth proxy
/// or integration test harness).
pub const QUORIX_ROLES_HEADER: &str = "x-quorix-roles";

static PROMETHEUS_METRICS_ROUTE: RouteDef = RouteDef {
    id: 9600,
    method: HttpMethod::Get,
    path_template: "/_prometheus/metrics",
    namespace: "observability",
    operation_id: "observability.prometheus_metrics",
    operation_group: "observability.prometheus_metrics",
    tier: 5,
    param_names: &[],
};

/// Returns the static [`MatchedRoute`] for `GET /_prometheus/metrics` (and `HEAD`).
#[must_use]
pub fn match_prometheus_route(method: HttpMethod, path: &str) -> Option<MatchedRoute> {
    if path == "/_prometheus/metrics" && matches!(method, HttpMethod::Get | HttpMethod::Head) {
        return Some(MatchedRoute {
            route: &PROMETHEUS_METRICS_ROUTE,
            params: Vec::new(),
            allowed_methods: MethodMask::from_bits(
                MethodMask::GET.bits() | MethodMask::HEAD.bits(),
            ),
            is_implicit_head: method == HttpMethod::Head,
            is_cors_preflight: false,
        });
    }
    None
}

/// Required RBAC permission tier for observability endpoints.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ObservabilityAccess {
    /// Metrics scraping (`cluster_monitor`, `admin`, `all_access`, `cluster:monitor/prometheus`).
    Monitor,
    /// CPU/heap profiling (`admin`, `all_access`, `cluster:admin/quorix/debug/pprof`).
    AdminPprof,
}

/// Role-based access control policy governing `/_prometheus/metrics` and `/_quorix/debug/pprof/*`.
///
/// Defaults to [`Self::Disabled`] (open access in dev / unsecured mode). When configured as
/// [`Self::Enforced`], unauthenticated or insufficiently privileged requests are rejected with
/// `403 security_exception`.
#[derive(Clone, Default)]
pub enum ObservabilitySecurityPolicy {
    /// Dev / unsecured mode: observability endpoints are open.
    #[default]
    Disabled,
    /// RBAC enforced: validates credentials via optional `users` (`username:password -> roles`)
    /// or `x-quorix-roles` header against required roles.
    Enforced {
        /// Optional static Basic-Auth user-to-roles mapping for standalone enforcement.
        basic_users: BTreeMap<String, (String, Vec<String>)>,
        /// Whether to trust the `x-quorix-roles` header (e.g. from an upstream auth layer).
        trust_roles_header: bool,
    },
}

impl std::fmt::Debug for ObservabilitySecurityPolicy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Disabled => f.write_str("Disabled"),
            Self::Enforced {
                basic_users,
                trust_roles_header,
            } => f
                .debug_struct("Enforced")
                .field("basic_user_count", &basic_users.len())
                .field("trust_roles_header", trust_roles_header)
                .finish(),
        }
    }
}

impl ObservabilitySecurityPolicy {
    /// Creates an enforced RBAC policy trusting `x-quorix-roles` claims.
    #[must_use]
    pub fn enforced_roles_header() -> Self {
        Self::Enforced {
            basic_users: BTreeMap::new(),
            trust_roles_header: true,
        }
    }

    /// Creates an enforced RBAC policy backed by a Basic-Auth `(user, password, roles)` table.
    #[must_use]
    pub fn enforced_basic_users(
        users: impl IntoIterator<Item = (String, String, Vec<String>)>,
    ) -> Self {
        let mut basic_users = BTreeMap::new();
        for (user, pass, roles) in users {
            basic_users.insert(user, (pass, roles));
        }
        Self::Enforced {
            basic_users,
            trust_roles_header: false,
        }
    }

    /// Checks whether `headers` satisfy `required` access.
    /// Returns `Ok(())` if allowed, or `Err(Response)` containing `403 security_exception`.
    pub fn authorize(
        &self,
        headers: &HeaderMap,
        required: ObservabilityAccess,
    ) -> Result<(), Response<FullBytesBody>> {
        let (basic_users, trust_roles_header) = match self {
            Self::Disabled => return Ok(()),
            Self::Enforced {
                basic_users,
                trust_roles_header,
            } => (basic_users, *trust_roles_header),
        };

        let mut roles: Vec<String> = Vec::new();
        if trust_roles_header
            && let Some(raw) = headers
                .get(QUORIX_ROLES_HEADER)
                .and_then(|v| v.to_str().ok())
        {
            for role in raw.split(',') {
                let r = role.trim();
                if !r.is_empty() {
                    roles.push(r.to_ascii_lowercase());
                }
            }
        }

        if let Some(auth) = headers.get(AUTHORIZATION).and_then(|v| v.to_str().ok())
            && let Some(encoded) = auth
                .strip_prefix("Basic ")
                .or_else(|| auth.strip_prefix("basic "))
            && let Some(decoded) = decode_base64_utf8(encoded.trim())
            && let Some((user, pass)) = decoded.split_once(':')
            && let Some((expected_pass, user_roles)) = basic_users.get(user)
            && constant_time_eq(pass.as_bytes(), expected_pass.as_bytes())
        {
            for r in user_roles {
                roles.push(r.to_ascii_lowercase());
            }
        }

        let allowed = match required {
            ObservabilityAccess::Monitor => roles.iter().any(|r| {
                matches!(
                    r.as_str(),
                    "cluster_monitor" | "admin" | "all_access" | "cluster:monitor/prometheus"
                )
            }),
            ObservabilityAccess::AdminPprof => roles.iter().any(|r| {
                matches!(
                    r.as_str(),
                    "admin" | "all_access" | "cluster:admin/quorix/debug/pprof"
                )
            }),
        };

        if allowed {
            Ok(())
        } else {
            let permission = match required {
                ObservabilityAccess::Monitor => "cluster:monitor/prometheus",
                ObservabilityAccess::AdminPprof => "cluster:admin/quorix/debug/pprof",
            };
            let envelope = OpenSearchErrorEnvelope {
                error: OpenSearchErrorBody::from_root_cause(
                    RootCause::new(
                        "security_exception",
                        format!(
                            "no permissions for [{permission}] and User does not have required role"
                        ),
                    ),
                    None,
                ),
                status: StatusCode::FORBIDDEN.as_u16(),
            };
            Err(error_envelope_response(&envelope))
        }
    }
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

fn decode_base64_utf8(input: &str) -> Option<String> {
    let mut out = Vec::with_capacity(input.len() * 3 / 4);
    let mut buf = 0u32;
    let mut bits = 0u8;
    for b in input.bytes() {
        let val = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            b'=' => break,
            b' ' | b'\t' | b'\r' | b'\n' => continue,
            _ => return None,
        };
        buf = (buf << 6) | u32::from(val);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((buf >> bits) as u8);
            buf &= (1u32 << bits) - 1;
        }
    }
    String::from_utf8(out).ok()
}

/// Callback returning the active leaf certificate `notAfter` Unix timestamp in seconds.
pub type CertExpiryProvider = Arc<dyn Fn() -> i64 + Send + Sync>;

/// Shared lock-free / low-contention HTTP and subsystem telemetry counters.
pub struct HttpMetrics {
    requests_by_method_status: Mutex<BTreeMap<(String, u16), u64>>,
    cert_expiry_providers: Mutex<BTreeMap<&'static str, CertExpiryProvider>>,
    search_queries_total: AtomicU64,
    search_latency_buckets: [AtomicU64; 13], // 12 finite buckets + +Inf
    search_latency_sum_nanos: AtomicU64,
    search_latency_count: AtomicU64,
    bulk_docs_indexed_total: AtomicU64,
    storage_io_ops_total: AtomicU64,
    dwpt_flushes_total: AtomicU64,
    merges_total: AtomicU64,
    raft_term: AtomicU64,
    raft_commit_lag: AtomicU64,
    quic_plane_bytes_total: [AtomicU64; 3],
    knn_cache_hits_total: AtomicU64,
    knn_cache_bytes: AtomicU64,
    scheduler_buckets_owned: AtomicU64,
}

impl Default for HttpMetrics {
    fn default() -> Self {
        Self::new()
    }
}

impl HttpMetrics {
    /// Creates a new zero-initialized [`HttpMetrics`] registry.
    #[must_use]
    pub fn new() -> Self {
        Self {
            requests_by_method_status: Mutex::new(BTreeMap::new()),
            cert_expiry_providers: Mutex::new(BTreeMap::new()),
            search_queries_total: AtomicU64::new(0),
            search_latency_buckets: std::array::from_fn(|_| AtomicU64::new(0)),
            search_latency_sum_nanos: AtomicU64::new(0),
            search_latency_count: AtomicU64::new(0),
            bulk_docs_indexed_total: AtomicU64::new(0),
            storage_io_ops_total: AtomicU64::new(0),
            dwpt_flushes_total: AtomicU64::new(0),
            merges_total: AtomicU64::new(0),
            raft_term: AtomicU64::new(0),
            raft_commit_lag: AtomicU64::new(0),
            quic_plane_bytes_total: [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)],
            knn_cache_hits_total: AtomicU64::new(0),
            knn_cache_bytes: AtomicU64::new(0),
            scheduler_buckets_owned: AtomicU64::new(0),
        }
    }

    /// Records a completed HTTP request for `(method, status)`.
    pub fn record_http_request(&self, method: &Method, status: StatusCode) {
        let mut guard = self
            .requests_by_method_status
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let key = (method.as_str().to_owned(), status.as_u16());
        *guard.entry(key).or_insert(0) += 1;
    }

    /// Records a search query execution and its elapsed latency.
    pub fn record_search(&self, elapsed: Duration) {
        self.search_queries_total.fetch_add(1, Ordering::Relaxed);
        let secs = elapsed.as_secs_f64();
        let nanos = u64::try_from(elapsed.as_nanos()).unwrap_or(u64::MAX);
        self.search_latency_sum_nanos
            .fetch_add(nanos, Ordering::Relaxed);
        self.search_latency_count.fetch_add(1, Ordering::Relaxed);
        for (idx, &bound) in SEARCH_LATENCY_BUCKETS_SECS.iter().enumerate() {
            if secs <= bound {
                self.search_latency_buckets[idx].fetch_add(1, Ordering::Relaxed);
            }
        }
        // Always increment +Inf bucket.
        self.search_latency_buckets[12].fetch_add(1, Ordering::Relaxed);
    }

    /// Adds `count` to `quorix_bulk_docs_indexed_total`.
    pub fn add_bulk_docs_indexed(&self, count: u64) {
        self.bulk_docs_indexed_total
            .fetch_add(count, Ordering::Relaxed);
    }

    /// Adds `ops` to `quorix_storage_io_ops_total`.
    pub fn add_storage_io_ops(&self, ops: u64) {
        self.storage_io_ops_total.fetch_add(ops, Ordering::Relaxed);
    }

    /// Adds `count` to `quorix_dwpt_flushes_total`.
    pub fn add_dwpt_flushes(&self, count: u64) {
        self.dwpt_flushes_total.fetch_add(count, Ordering::Relaxed);
    }

    /// Adds `count` to `quorix_merges_total`.
    pub fn add_merges(&self, count: u64) {
        self.merges_total.fetch_add(count, Ordering::Relaxed);
    }

    /// Sets the current Raft term gauge.
    pub fn set_raft_term(&self, term: u64) {
        self.raft_term.store(term, Ordering::Relaxed);
    }

    /// Sets the current Raft commit lag gauge.
    pub fn set_raft_commit_lag(&self, lag: u64) {
        self.raft_commit_lag.store(lag, Ordering::Relaxed);
    }

    /// Adds transferred bytes for QUIC plane `0`, `1`, or `2`.
    pub fn add_quic_plane_bytes(&self, plane: usize, bytes: u64) {
        if let Some(counter) = self.quic_plane_bytes_total.get(plane) {
            counter.fetch_add(bytes, Ordering::Relaxed);
        }
    }

    /// Adds `hits` to `quorix_knn_cache_hits_total`.
    pub fn add_knn_cache_hits(&self, hits: u64) {
        self.knn_cache_hits_total.fetch_add(hits, Ordering::Relaxed);
    }

    /// Sets `quorix_knn_cache_bytes`.
    pub fn set_knn_cache_bytes(&self, bytes: u64) {
        self.knn_cache_bytes.store(bytes, Ordering::Relaxed);
    }

    /// Sets `quorix_scheduler_buckets_owned`.
    pub fn set_scheduler_buckets_owned(&self, buckets: u64) {
        self.scheduler_buckets_owned
            .store(buckets, Ordering::Relaxed);
    }

    /// Returns the total k-NN cache bytes currently recorded.
    #[must_use]
    pub fn knn_cache_bytes(&self) -> u64 {
        self.knn_cache_bytes.load(Ordering::Relaxed)
    }

    /// Registers a leaf certificate expiry timestamp provider for `listener` (`"http"` or `"transport"`).
    pub fn register_cert_expiry(&self, listener: &'static str, provider: CertExpiryProvider) {
        let mut guard = self
            .cert_expiry_providers
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        guard.insert(listener, provider);
    }

    /// Returns the total recorded HTTP requests across all methods and statuses.
    #[must_use]
    pub fn total_http_requests(&self) -> u64 {
        let guard = self
            .requests_by_method_status
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        guard.values().copied().sum()
    }
}

/// Reads process resident memory in bytes safely (zero `unsafe`).
///
/// On Linux reads `/proc/self/statm`. On platforms without `/proc` (e.g. macOS), falls back to
/// `fallback_bytes` derived from live circuit breaker + store usage.
#[must_use]
pub fn read_process_rss_bytes(fallback_bytes: u64) -> u64 {
    #[cfg(target_os = "linux")]
    {
        if let Ok(statm) = std::fs::read_to_string("/proc/self/statm")
            && let Some(rss_pages_str) = statm.split_whitespace().nth(1)
            && let Ok(rss_pages) = rss_pages_str.parse::<u64>()
        {
            return rss_pages.saturating_mul(4096);
        }
    }
    fallback_bytes
}

fn escape_label_value(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            _ => out.push(ch),
        }
    }
    out
}

fn breaker_label(kind: BreakerKind) -> &'static str {
    match kind {
        BreakerKind::Parent => "parent",
        BreakerKind::Request => "request",
        BreakerKind::InFlightRequests => "in_flight_requests",
        BreakerKind::Fielddata => "fielddata",
        BreakerKind::Knn => "knn",
        BreakerKind::Script => "script",
    }
}

/// Negotiates Prometheus (`0.0.4`) vs OpenMetrics (`1.0.0`) from the request `Accept` header.
#[must_use]
pub fn negotiate_openmetrics(headers: &HeaderMap) -> bool {
    headers
        .get(ACCEPT)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|accept| accept.contains("application/openmetrics-text"))
}

/// Renders all Prometheus / OpenMetrics metric families into a UTF-8 exposition body.
#[must_use]
pub fn render_prometheus_metrics(
    cluster_name: &str,
    node_name: &str,
    breakers: &CircuitBreakerRegistry,
    metrics: &HttpMetrics,
    engine: Option<&Arc<SingleNodeEngine>>,
    openmetrics: bool,
) -> String {
    let cluster = escape_label_value(cluster_name);
    let node = escape_label_value(node_name);
    let mut out = String::with_capacity(4096);

    // Collect engine stats snapshot once.
    let mut engine_indices_count = 0u64;
    let mut engine_store_bytes = 0u64;
    let mut engine_search_total = 0u64;
    let mut engine_indexing_total = 0u64;
    let mut engine_flushes_total = 0u64;
    let mut per_index_docs: Vec<(String, u64)> = Vec::new();
    let mut plugin_count = 0u64;

    if let Some(eng) = engine {
        let summaries = eng.list_indices();
        engine_indices_count = summaries.len() as u64;
        for summary in summaries {
            if let Ok(stats) = eng.index_stats(&summary.name) {
                engine_store_bytes = engine_store_bytes.saturating_add(stats.store_size_bytes);
                engine_search_total = engine_search_total.saturating_add(stats.search_query_total);
                engine_indexing_total =
                    engine_indexing_total.saturating_add(stats.indexing_index_total);
                engine_flushes_total = engine_flushes_total.saturating_add(stats.flush_total);
                per_index_docs.push((summary.name, stats.docs_count));
            } else {
                per_index_docs.push((summary.name, summary.docs_count));
            }
        }
        plugin_count = eng.plugin_registry().plugin_count() as u64;
    }

    // --- Memory & Circuit Breakers ---
    let _ = writeln!(
        out,
        "# HELP quorix_circuit_breaker_used_bytes Current estimated memory used by each circuit breaker."
    );
    let _ = writeln!(out, "# TYPE quorix_circuit_breaker_used_bytes gauge");
    for kind in BreakerKind::ALL {
        let used = breakers.estimated_bytes(kind);
        let _ = writeln!(
            out,
            "quorix_circuit_breaker_used_bytes{{cluster=\"{cluster}\",node=\"{node}\",breaker=\"{}\"}} {used}",
            breaker_label(kind)
        );
    }

    let _ = writeln!(
        out,
        "# HELP quorix_circuit_breaker_limit_bytes Configured memory limit for each circuit breaker."
    );
    let _ = writeln!(out, "# TYPE quorix_circuit_breaker_limit_bytes gauge");
    for kind in BreakerKind::ALL {
        let limit = breakers.limit_bytes(kind);
        let _ = writeln!(
            out,
            "quorix_circuit_breaker_limit_bytes{{cluster=\"{cluster}\",node=\"{node}\",breaker=\"{}\"}} {limit}",
            breaker_label(kind)
        );
    }

    let _ = writeln!(
        out,
        "# HELP quorix_circuit_breaker_tripped_total Total number of times each circuit breaker tripped."
    );
    let _ = writeln!(out, "# TYPE quorix_circuit_breaker_tripped_total counter");
    for kind in BreakerKind::ALL {
        let tripped = breakers.tripped_count(kind);
        let _ = writeln!(
            out,
            "quorix_circuit_breaker_tripped_total{{cluster=\"{cluster}\",node=\"{node}\",breaker=\"{}\"}} {tripped}",
            breaker_label(kind)
        );
    }

    let rss_fallback = breakers
        .estimated_bytes(BreakerKind::Parent)
        .saturating_add(engine_store_bytes);
    let rss_bytes = read_process_rss_bytes(rss_fallback);
    let _ = writeln!(
        out,
        "# HELP quorix_process_resident_memory_bytes Resident memory size in bytes."
    );
    let _ = writeln!(out, "# TYPE quorix_process_resident_memory_bytes gauge");
    let _ = writeln!(
        out,
        "quorix_process_resident_memory_bytes{{cluster=\"{cluster}\",node=\"{node}\"}} {rss_bytes}"
    );

    // --- HTTP & Search QPS / Latency ---
    let _ = writeln!(
        out,
        "# HELP quorix_http_requests_total Total HTTP requests handled by method and status code."
    );
    let _ = writeln!(out, "# TYPE quorix_http_requests_total counter");
    {
        let guard = metrics
            .requests_by_method_status
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        for ((method, status), count) in guard.iter() {
            let m = escape_label_value(method);
            let _ = writeln!(
                out,
                "quorix_http_requests_total{{cluster=\"{cluster}\",node=\"{node}\",method=\"{m}\",status=\"{status}\"}} {count}"
            );
        }
    }

    let http_search_total = metrics.search_queries_total.load(Ordering::Relaxed);
    let total_searches = http_search_total.max(engine_search_total);
    let _ = writeln!(
        out,
        "# HELP quorix_search_queries_total Total search queries executed."
    );
    let _ = writeln!(out, "# TYPE quorix_search_queries_total counter");
    let _ = writeln!(
        out,
        "quorix_search_queries_total{{cluster=\"{cluster}\",node=\"{node}\"}} {total_searches}"
    );

    let _ = writeln!(
        out,
        "# HELP quorix_search_latency_seconds Histogram of search query latencies in seconds."
    );
    let _ = writeln!(out, "# TYPE quorix_search_latency_seconds histogram");
    for (idx, &bound) in SEARCH_LATENCY_BUCKETS_SECS.iter().enumerate() {
        let count = metrics.search_latency_buckets[idx].load(Ordering::Relaxed);
        let _ = writeln!(
            out,
            "quorix_search_latency_seconds_bucket{{cluster=\"{cluster}\",node=\"{node}\",le=\"{bound}\"}} {count}"
        );
    }
    let inf_count = metrics.search_latency_buckets[12].load(Ordering::Relaxed);
    let _ = writeln!(
        out,
        "quorix_search_latency_seconds_bucket{{cluster=\"{cluster}\",node=\"{node}\",le=\"+Inf\"}} {inf_count}"
    );
    let sum_secs = metrics.search_latency_sum_nanos.load(Ordering::Relaxed) as f64 / 1e9;
    let hist_count = metrics.search_latency_count.load(Ordering::Relaxed);
    let _ = writeln!(
        out,
        "quorix_search_latency_seconds_sum{{cluster=\"{cluster}\",node=\"{node}\"}} {sum_secs:.6}"
    );
    let _ = writeln!(
        out,
        "quorix_search_latency_seconds_count{{cluster=\"{cluster}\",node=\"{node}\"}} {hist_count}"
    );

    let bulk_docs = metrics
        .bulk_docs_indexed_total
        .load(Ordering::Relaxed)
        .max(engine_indexing_total);
    let _ = writeln!(
        out,
        "# HELP quorix_bulk_docs_indexed_total Total documents indexed via bulk and write paths."
    );
    let _ = writeln!(out, "# TYPE quorix_bulk_docs_indexed_total counter");
    let _ = writeln!(
        out,
        "quorix_bulk_docs_indexed_total{{cluster=\"{cluster}\",node=\"{node}\"}} {bulk_docs}"
    );

    let _ = writeln!(
        out,
        "# HELP quorix_indices_count Total number of live indices on this node."
    );
    let _ = writeln!(out, "# TYPE quorix_indices_count gauge");
    let _ = writeln!(
        out,
        "quorix_indices_count{{cluster=\"{cluster}\",node=\"{node}\"}} {engine_indices_count}"
    );

    let _ = writeln!(
        out,
        "# HELP quorix_indices_docs_count Number of live documents per index."
    );
    let _ = writeln!(out, "# TYPE quorix_indices_docs_count gauge");
    for (index_name, docs) in &per_index_docs {
        let idx = escape_label_value(index_name);
        let _ = writeln!(
            out,
            "quorix_indices_docs_count{{cluster=\"{cluster}\",node=\"{node}\",index=\"{idx}\"}} {docs}"
        );
    }

    // --- Storage / Reactor / Merge / Raft / QUIC / k-NN / Scheduler ---
    let storage_ops = metrics.storage_io_ops_total.load(Ordering::Relaxed);
    let _ = writeln!(
        out,
        "# HELP quorix_storage_io_ops_total Total storage I/O operations executed."
    );
    let _ = writeln!(out, "# TYPE quorix_storage_io_ops_total counter");
    let _ = writeln!(
        out,
        "quorix_storage_io_ops_total{{cluster=\"{cluster}\",node=\"{node}\"}} {storage_ops}"
    );

    let flushes = metrics
        .dwpt_flushes_total
        .load(Ordering::Relaxed)
        .max(engine_flushes_total);
    let _ = writeln!(
        out,
        "# HELP quorix_dwpt_flushes_total Total DWPT segment flushes."
    );
    let _ = writeln!(out, "# TYPE quorix_dwpt_flushes_total counter");
    let _ = writeln!(
        out,
        "quorix_dwpt_flushes_total{{cluster=\"{cluster}\",node=\"{node}\"}} {flushes}"
    );

    let merges = metrics.merges_total.load(Ordering::Relaxed);
    let _ = writeln!(
        out,
        "# HELP quorix_merges_total Total segment merges completed."
    );
    let _ = writeln!(out, "# TYPE quorix_merges_total counter");
    let _ = writeln!(
        out,
        "quorix_merges_total{{cluster=\"{cluster}\",node=\"{node}\"}} {merges}"
    );

    let raft_term = metrics.raft_term.load(Ordering::Relaxed);
    let _ = writeln!(out, "# HELP quorix_raft_term Current Raft consensus term.");
    let _ = writeln!(out, "# TYPE quorix_raft_term gauge");
    let _ = writeln!(
        out,
        "quorix_raft_term{{cluster=\"{cluster}\",node=\"{node}\"}} {raft_term}"
    );

    let raft_lag = metrics.raft_commit_lag.load(Ordering::Relaxed);
    let _ = writeln!(
        out,
        "# HELP quorix_raft_commit_lag Current Raft commit log lag in entries."
    );
    let _ = writeln!(out, "# TYPE quorix_raft_commit_lag gauge");
    let _ = writeln!(
        out,
        "quorix_raft_commit_lag{{cluster=\"{cluster}\",node=\"{node}\"}} {raft_lag}"
    );

    let _ = writeln!(
        out,
        "# HELP quorix_quic_plane_bytes_total Total bytes transferred per QUIC transport plane."
    );
    let _ = writeln!(out, "# TYPE quorix_quic_plane_bytes_total counter");
    for (plane, counter) in metrics.quic_plane_bytes_total.iter().enumerate() {
        let bytes = counter.load(Ordering::Relaxed);
        let _ = writeln!(
            out,
            "quorix_quic_plane_bytes_total{{cluster=\"{cluster}\",node=\"{node}\",plane=\"{plane}\"}} {bytes}"
        );
    }

    let knn_hits = metrics.knn_cache_hits_total.load(Ordering::Relaxed);
    let _ = writeln!(
        out,
        "# HELP quorix_knn_cache_hits_total Total k-NN vector cache hits."
    );
    let _ = writeln!(out, "# TYPE quorix_knn_cache_hits_total counter");
    let _ = writeln!(
        out,
        "quorix_knn_cache_hits_total{{cluster=\"{cluster}\",node=\"{node}\"}} {knn_hits}"
    );

    let knn_bytes = metrics
        .knn_cache_bytes
        .load(Ordering::Relaxed)
        .max(breakers.estimated_bytes(BreakerKind::Knn));
    let _ = writeln!(
        out,
        "# HELP quorix_knn_cache_bytes Current k-NN cache memory usage in bytes."
    );
    let _ = writeln!(out, "# TYPE quorix_knn_cache_bytes gauge");
    let _ = writeln!(
        out,
        "quorix_knn_cache_bytes{{cluster=\"{cluster}\",node=\"{node}\"}} {knn_bytes}"
    );

    let scheduler_buckets = metrics.scheduler_buckets_owned.load(Ordering::Relaxed);
    let _ = writeln!(
        out,
        "# HELP quorix_scheduler_buckets_owned Number of scheduler virtual buckets owned by this node."
    );
    let _ = writeln!(out, "# TYPE quorix_scheduler_buckets_owned gauge");
    let _ = writeln!(
        out,
        "quorix_scheduler_buckets_owned{{cluster=\"{cluster}\",node=\"{node}\"}} {scheduler_buckets}"
    );

    let _ = writeln!(
        out,
        "# HELP quorix_plugins_registered_count Number of registered plugins on this node."
    );
    let _ = writeln!(out, "# TYPE quorix_plugins_registered_count gauge");
    let _ = writeln!(
        out,
        "quorix_plugins_registered_count{{cluster=\"{cluster}\",node=\"{node}\"}} {plugin_count}"
    );

    let expiry_entries: Vec<(&'static str, i64)> = {
        let guard = metrics
            .cert_expiry_providers
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let now_secs = i64::try_from(
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs(),
        )
        .unwrap_or(i64::MAX);
        guard
            .iter()
            .map(|(&listener, provider)| (listener, provider().saturating_sub(now_secs)))
            .collect()
    };
    if !expiry_entries.is_empty() {
        let _ = writeln!(
            out,
            "# HELP quorix_tls_cert_expiry_seconds Seconds until the active TLS leaf certificate expires."
        );
        let _ = writeln!(out, "# TYPE quorix_tls_cert_expiry_seconds gauge");
        for (listener, remaining_secs) in expiry_entries {
            let _ = writeln!(
                out,
                "quorix_tls_cert_expiry_seconds{{cluster=\"{cluster}\",node=\"{node}\",listener=\"{listener}\"}} {remaining_secs}"
            );
        }
    }

    if let Some(eng) = engine {
        let failures = eng.security_config_apply_failures();
        let _ = writeln!(
            out,
            "# HELP quorix_security_config_apply_failures_total Total failures applying replicated security documents."
        );
        let _ = writeln!(
            out,
            "# TYPE quorix_security_config_apply_failures_total counter"
        );
        let _ = writeln!(
            out,
            "quorix_security_config_apply_failures_total{{cluster=\"{cluster}\",node=\"{node}\"}} {failures}"
        );
    }

    if openmetrics {
        let _ = writeln!(out, "# EOF");
    }
    out
}

/// Handles `GET /_prometheus/metrics` with RBAC enforcement and Prometheus/OpenMetrics negotiation.
#[must_use]
pub fn handle_prometheus_metrics(
    headers: &HeaderMap,
    security: &ObservabilitySecurityPolicy,
    cluster_name: &str,
    node_name: &str,
    breakers: &CircuitBreakerRegistry,
    metrics: &HttpMetrics,
    engine: Option<&Arc<SingleNodeEngine>>,
) -> Response<FullBytesBody> {
    if let Err(resp) = security.authorize(headers, ObservabilityAccess::Monitor) {
        return resp;
    }
    let openmetrics = negotiate_openmetrics(headers);
    let body = render_prometheus_metrics(
        cluster_name,
        node_name,
        breakers,
        metrics,
        engine,
        openmetrics,
    );
    let ct = if openmetrics {
        OPENMETRICS_CONTENT_TYPE
    } else {
        PROMETHEUS_CONTENT_TYPE
    };
    let mut response = Response::new(FullBytesBody::new(body));
    *response.status_mut() = StatusCode::OK;
    response
        .headers_mut()
        .insert(CONTENT_TYPE, HeaderValue::from_static(ct));
    response
}
