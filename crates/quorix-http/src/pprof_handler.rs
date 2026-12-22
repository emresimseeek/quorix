//! RBAC-protected live CPU & heap profiling endpoints.
//!
//! - `GET /_quorix/debug/pprof/profile?seconds=<1..=60>&format=svg|json|folded`
//! - `GET /_quorix/debug/pprof/heap?format=json|text`
//!
//! Uses a 100% safe, signal-free cooperative phase profiler (zero `SIGPROF` conflicts with
//! `wasmtime` `signals_based_traps`). When no profile window is active, sampling reduces to a
//! single `AtomicBool::load(Ordering::Relaxed)` check.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use hyper::header::{CONTENT_TYPE, HeaderMap, HeaderValue};
use hyper::{Response, StatusCode};
use quorix_common::{BreakerKind, CircuitBreakerRegistry, QuorixError};
use serde_json::json;

use crate::engine::SingleNodeEngine;
use crate::metrics_handler::{
    HttpMetrics, ObservabilityAccess, ObservabilitySecurityPolicy, read_process_rss_bytes,
};
use crate::router::{HttpMethod, MethodMask, RouteDef};
use crate::server::{FullBytesBody, MatchedRoute, error_response};

/// Default profiling window in seconds.
pub const DEFAULT_PROFILE_SECONDS: u64 = 10;

/// Maximum profiling window in seconds.
pub const MAX_PROFILE_SECONDS: u64 = 60;

/// SVG flamegraph media type.
pub const SVG_CONTENT_TYPE: &str = "image/svg+xml; charset=utf-8";

/// Folded stacks / pprof text media type.
pub const TEXT_CONTENT_TYPE: &str = "text/plain; charset=utf-8";

/// JSON media type.
pub const JSON_CONTENT_TYPE: &str = "application/json; charset=UTF-8";

static PPROF_PROFILE_ROUTE: RouteDef = RouteDef {
    id: 9601,
    method: HttpMethod::Get,
    path_template: "/_quorix/debug/pprof/profile",
    namespace: "observability",
    operation_id: "observability.pprof_profile",
    operation_group: "observability.pprof_profile",
    tier: 5,
    param_names: &[],
};

static PPROF_HEAP_ROUTE: RouteDef = RouteDef {
    id: 9602,
    method: HttpMethod::Get,
    path_template: "/_quorix/debug/pprof/heap",
    namespace: "observability",
    operation_id: "observability.pprof_heap",
    operation_group: "observability.pprof_heap",
    tier: 5,
    param_names: &[],
};

/// Returns the static [`MatchedRoute`] for `/_quorix/debug/pprof/{profile,heap}`.
#[must_use]
pub fn match_pprof_route(method: HttpMethod, path: &str) -> Option<MatchedRoute> {
    if !matches!(method, HttpMethod::Get | HttpMethod::Head) {
        return None;
    }
    let route = match path {
        "/_quorix/debug/pprof/profile" => &PPROF_PROFILE_ROUTE,
        "/_quorix/debug/pprof/heap" => &PPROF_HEAP_ROUTE,
        _ => return None,
    };
    Some(MatchedRoute {
        route,
        params: Vec::new(),
        allowed_methods: MethodMask::from_bits(MethodMask::GET.bits() | MethodMask::HEAD.bits()),
        is_implicit_head: method == HttpMethod::Head,
        is_cors_preflight: false,
    })
}

/// Output format for `/_quorix/debug/pprof/profile`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ProfileFormat {
    /// Standalone SVG flamegraph (`image/svg+xml`).
    #[default]
    Svg,
    /// Structured JSON report (`application/json`).
    Json,
    /// Brendan Gregg folded stacks (`text/plain`).
    Folded,
}

impl ProfileFormat {
    /// Parses the `?format=` query parameter.
    pub fn parse(raw: Option<&str>) -> Result<Self, QuorixError> {
        match raw.map(str::trim) {
            None | Some("") | Some("svg") => Ok(Self::Svg),
            Some("json") => Ok(Self::Json),
            Some("folded") => Ok(Self::Folded),
            Some(other) => Err(QuorixError::IllegalArgument {
                reason: format!(
                    "unsupported pprof format [{other}]; expected one of [svg, json, folded]"
                ),
            }),
        }
    }
}

/// Signal-free cooperative phase profiler for CPU / execution-phase flamegraphs.
pub struct CooperativeProfiler {
    active_sessions: AtomicU64,
    active: AtomicBool,
    samples: Mutex<BTreeMap<String, u64>>,
    total_samples: AtomicU64,
}

impl Default for CooperativeProfiler {
    fn default() -> Self {
        Self::new()
    }
}

impl CooperativeProfiler {
    /// Creates a new idle profiler.
    #[must_use]
    pub fn new() -> Self {
        Self {
            active_sessions: AtomicU64::new(0),
            active: AtomicBool::new(false),
            samples: Mutex::new(BTreeMap::new()),
            total_samples: AtomicU64::new(0),
        }
    }

    /// Returns `true` when at least one profiling capture window is currently active.
    #[inline]
    #[must_use]
    pub fn is_active(&self) -> bool {
        self.active.load(Ordering::Relaxed)
    }

    /// Records a single execution-phase stack sample (no-op unless profiling is active).
    #[inline]
    pub fn record_sample(&self, stack: &str) {
        if !self.is_active() {
            return;
        }
        self.record_sample_force(stack);
    }

    fn record_sample_force(&self, stack: &str) {
        let mut guard = self.samples.lock().unwrap_or_else(|e| e.into_inner());
        *guard.entry(stack.to_owned()).or_insert(0) += 1;
        self.total_samples.fetch_add(1, Ordering::Relaxed);
    }

    fn begin_session(&self) -> ProfileSessionGuard<'_> {
        let prev = self.active_sessions.fetch_add(1, Ordering::SeqCst);
        if prev == 0 {
            let mut guard = self.samples.lock().unwrap_or_else(|e| e.into_inner());
            guard.clear();
            self.total_samples.store(0, Ordering::Relaxed);
            self.active.store(true, Ordering::Release);
        }
        ProfileSessionGuard { profiler: self }
    }

    fn snapshot_samples(&self) -> BTreeMap<String, u64> {
        self.samples
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Captures cooperative phase samples over `duration` and returns `(total_samples, stacks)`.
    pub async fn capture(&self, duration: Duration) -> (u64, BTreeMap<String, u64>) {
        let _guard = self.begin_session();
        // Record the profiler entry sample so even an idle node produces a valid flamegraph.
        self.record_sample_force("quorix_http::pprof::capture;runtime::idle");
        tokio::time::sleep(duration).await;
        let stacks = self.snapshot_samples();
        let total = stacks.values().copied().sum();
        (total, stacks)
    }
}

struct ProfileSessionGuard<'a> {
    profiler: &'a CooperativeProfiler,
}

impl Drop for ProfileSessionGuard<'_> {
    fn drop(&mut self) {
        if self.profiler.active_sessions.fetch_sub(1, Ordering::SeqCst) == 1 {
            self.profiler.active.store(false, Ordering::Release);
        }
    }
}

/// Renders folded stacks into the standard Brendan Gregg `frame1;frame2 count\n` format.
#[must_use]
pub fn render_folded_stacks(stacks: &BTreeMap<String, u64>) -> String {
    let mut out = String::new();
    for (stack, count) in stacks {
        let _ = writeln!(out, "{stack} {count}");
    }
    out
}

/// Renders folded stacks as a valid standalone SVG flamegraph (`image/svg+xml`).
#[must_use]
pub fn render_svg_flamegraph(
    title: &str,
    duration_ms: u64,
    stacks: &BTreeMap<String, u64>,
) -> String {
    const WIDTH: f64 = 1200.0;
    const MARGIN: f64 = 10.0;
    const ROW_HEIGHT: f64 = 18.0;
    const HEADER_HEIGHT: f64 = 48.0;

    let total: u64 = stacks.values().copied().sum::<u64>().max(1);
    let max_depth = stacks
        .keys()
        .map(|s| s.split(';').count())
        .max()
        .unwrap_or(1)
        .max(1);

    let height = HEADER_HEIGHT + ((max_depth + 1) as f64) * ROW_HEIGHT + 24.0;
    let usable_width = WIDTH - MARGIN * 2.0;

    // Build flamegraph rectangles bottom-up by merging contiguous identical prefixes.
    #[derive(Clone)]
    struct FrameSpan {
        depth: usize,
        name: String,
        x_start: u64,
        width: u64,
    }

    let mut spans: Vec<FrameSpan> = Vec::new();
    let mut current_x = 0u64;
    let mut active_by_depth: Vec<(String, u64, u64)> = Vec::new(); // (name, x_start, width)

    for (stack, &count) in stacks {
        if count == 0 {
            continue;
        }
        let frames: Vec<&str> = stack.split(';').collect();
        let mut common = 0usize;
        while common < frames.len()
            && common < active_by_depth.len()
            && active_by_depth[common].0 == frames[common]
        {
            active_by_depth[common].2 += count;
            common += 1;
        }
        while active_by_depth.len() > common {
            let depth = active_by_depth.len() - 1;
            let (name, x_start, width) = active_by_depth.pop().expect("non-empty");
            spans.push(FrameSpan {
                depth,
                name,
                x_start,
                width,
            });
        }
        for (offset, frame) in frames[common..].iter().enumerate() {
            let _ = offset;
            active_by_depth.push(((*frame).to_owned(), current_x, count));
        }
        current_x += count;
    }
    while let Some((name, x_start, width)) = active_by_depth.pop() {
        let depth = active_by_depth.len();
        spans.push(FrameSpan {
            depth,
            name,
            x_start,
            width,
        });
    }

    let mut svg = String::with_capacity(2048 + spans.len() * 192);
    let _ = writeln!(
        svg,
        r#"<?xml version="1.0" encoding="UTF-8" standalone="no"?>"#
    );
    let _ = writeln!(
        svg,
        r#"<svg xmlns="http://www.w3.org/2000/svg" version="1.1" width="{WIDTH:.0}" height="{height:.0}" viewBox="0 0 {WIDTH:.0} {height:.0}">"#
    );
    let _ = writeln!(
        svg,
        r##"<rect x="0" y="0" width="{WIDTH:.0}" height="{height:.0}" fill="#faf8f5"/>"##
    );
    let escaped_title = escape_xml(title);
    let _ = writeln!(
        svg,
        r##"<text x="{:.0}" y="26" font-family="Verdana, sans-serif" font-size="16" font-weight="bold" fill="#222222">{escaped_title} ({duration_ms}ms, {total} samples)</text>"##,
        WIDTH / 2.0
    );

    let baseline_y = height - 20.0;
    // Root "all" bar.
    let _ = writeln!(
        svg,
        r##"<g><title>all ({total} samples, 100.0%)</title><rect x="{MARGIN:.1}" y="{:.1}" width="{usable_width:.1}" height="{:.1}" rx="2" fill="rgb(230,120,60)"/><text x="{:.1}" y="{:.1}" font-family="monospace" font-size="11" fill="#111111">all</text></g>"##,
        baseline_y - ROW_HEIGHT,
        ROW_HEIGHT - 1.0,
        MARGIN + 4.0,
        baseline_y - 5.0
    );

    for span in spans {
        let w = (span.width as f64 / total as f64) * usable_width;
        if w < 1.0 {
            continue;
        }
        let x = MARGIN + (span.x_start as f64 / total as f64) * usable_width;
        let y = baseline_y - ((span.depth + 2) as f64) * ROW_HEIGHT;
        let pct = (span.width as f64 / total as f64) * 100.0;
        let (r, g, b) = frame_color(&span.name);
        let esc_name = escape_xml(&span.name);
        let _ = write!(
            svg,
            r#"<g><title>{esc_name} ({} samples, {pct:.1}%)</title><rect x="{x:.1}" y="{y:.1}" width="{w:.1}" height="{:.1}" rx="2" fill="rgb({r},{g},{b})"/>"#,
            span.width,
            ROW_HEIGHT - 1.0
        );
        if w >= 36.0 {
            let max_chars = ((w - 6.0) / 6.8) as usize;
            let label = truncate_str(&span.name, max_chars);
            let esc_label = escape_xml(&label);
            let _ = write!(
                svg,
                r##"<text x="{:.1}" y="{:.1}" font-family="monospace" font-size="11" fill="#111111">{esc_label}</text>"##,
                x + 3.0,
                y + 12.5
            );
        }
        let _ = writeln!(svg, "</g>");
    }

    let _ = writeln!(svg, "</svg>");
    svg
}

fn frame_color(name: &str) -> (u8, u8, u8) {
    let mut hash: u32 = 2_166_136_261;
    for b in name.bytes() {
        hash ^= u32::from(b);
        hash = hash.wrapping_mul(16_777_619);
    }
    let r = 205 + (hash % 50) as u8;
    let g = 80 + ((hash >> 8) % 130) as u8;
    let b = 40 + ((hash >> 16) % 50) as u8;
    (r, g, b)
}

fn truncate_str(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        return s.to_owned();
    }
    if max_chars <= 2 {
        return s.chars().take(max_chars).collect();
    }
    let mut out: String = s.chars().take(max_chars - 2).collect();
    out.push_str("..");
    out
}

fn escape_xml(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            _ => out.push(ch),
        }
    }
    out
}

fn parse_profile_window(query: &BTreeMap<String, String>) -> Result<Duration, QuorixError> {
    if let Some(ms_raw) = query.get("ms") {
        let ms: u64 = ms_raw.parse().map_err(|_| QuorixError::IllegalArgument {
            reason: format!("invalid [ms] profiling duration [{ms_raw}]"),
        })?;
        if !(10..=MAX_PROFILE_SECONDS * 1000).contains(&ms) {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "profiling [ms] must be within 10..={}, got {ms}",
                    MAX_PROFILE_SECONDS * 1000
                ),
            });
        }
        return Ok(Duration::from_millis(ms));
    }
    let secs = match query.get("seconds") {
        None => DEFAULT_PROFILE_SECONDS,
        Some(raw) => raw
            .parse::<u64>()
            .map_err(|_| QuorixError::IllegalArgument {
                reason: format!("invalid [seconds] profiling duration [{raw}]"),
            })?,
    };
    if !(1..=MAX_PROFILE_SECONDS).contains(&secs) {
        return Err(QuorixError::IllegalArgument {
            reason: format!(
                "profiling [seconds] must be within 1..={MAX_PROFILE_SECONDS}, got {secs}"
            ),
        });
    }
    Ok(Duration::from_secs(secs))
}

/// Handles `GET /_quorix/debug/pprof/profile`.
pub async fn handle_pprof_profile(
    headers: &HeaderMap,
    query: &BTreeMap<String, String>,
    format_param: Option<&str>,
    security: &ObservabilitySecurityPolicy,
    profiler: &Arc<CooperativeProfiler>,
) -> Response<FullBytesBody> {
    if let Err(resp) = security.authorize(headers, ObservabilityAccess::AdminPprof) {
        return resp;
    }
    let duration = match parse_profile_window(query) {
        Ok(d) => d,
        Err(err) => return error_response(&err),
    };
    let raw_format = format_param.or_else(|| query.get("format").map(String::as_str));
    let format = match ProfileFormat::parse(raw_format) {
        Ok(f) => f,
        Err(err) => return error_response(&err),
    };

    let duration_ms = u64::try_from(duration.as_millis()).unwrap_or(u64::MAX);
    let (total_samples, stacks) = profiler.capture(duration).await;

    let (content_type, body) = match format {
        ProfileFormat::Svg => (
            SVG_CONTENT_TYPE,
            render_svg_flamegraph("Quorix CPU Flamegraph", duration_ms, &stacks),
        ),
        ProfileFormat::Folded => (TEXT_CONTENT_TYPE, render_folded_stacks(&stacks)),
        ProfileFormat::Json => {
            let payload = json!({
                "profiler": "quorix-cooperative-phase",
                "duration_ms": duration_ms,
                "total_samples": total_samples,
                "stacks": stacks,
            });
            (JSON_CONTENT_TYPE, payload.to_string())
        }
    };

    let mut resp = Response::new(FullBytesBody::new(body));
    *resp.status_mut() = StatusCode::OK;
    resp.headers_mut()
        .insert(CONTENT_TYPE, HeaderValue::from_static(content_type));
    resp
}

/// Handles `GET /_quorix/debug/pprof/heap`.
#[must_use]
pub fn handle_pprof_heap(
    headers: &HeaderMap,
    query: &BTreeMap<String, String>,
    format_param: Option<&str>,
    security: &ObservabilitySecurityPolicy,
    breakers: &CircuitBreakerRegistry,
    metrics: &HttpMetrics,
    engine: Option<&Arc<SingleNodeEngine>>,
) -> Response<FullBytesBody> {
    if let Err(resp) = security.authorize(headers, ObservabilityAccess::AdminPprof) {
        return resp;
    }

    let mut indices_count = 0u64;
    let mut docs_count = 0u64;
    let mut store_size_bytes = 0u64;
    if let Some(eng) = engine {
        let stats = eng.node_stats();
        indices_count = stats.indices_count;
        docs_count = stats.docs_count;
        store_size_bytes = stats.store_size_bytes;
    }

    let mut pools = BTreeMap::new();
    for kind in BreakerKind::ALL {
        let label = match kind {
            BreakerKind::Parent => "parent",
            BreakerKind::Request => "request",
            BreakerKind::InFlightRequests => "in_flight_requests",
            BreakerKind::Fielddata => "fielddata",
            BreakerKind::Knn => "knn",
            BreakerKind::Script => "script",
        };
        pools.insert(
            label,
            json!({
                "used_bytes": breakers.estimated_bytes(kind),
                "limit_bytes": breakers.limit_bytes(kind),
                "tripped_count": breakers.tripped_count(kind),
            }),
        );
    }

    let fallback_rss = breakers
        .estimated_bytes(BreakerKind::Parent)
        .saturating_add(store_size_bytes);
    let rss_bytes = read_process_rss_bytes(fallback_rss);
    let knn_cache_bytes = metrics
        .knn_cache_bytes()
        .max(breakers.estimated_bytes(BreakerKind::Knn));

    let format = format_param
        .or_else(|| query.get("format").map(String::as_str))
        .unwrap_or("json");
    let (content_type, body) = if format.eq_ignore_ascii_case("text") {
        let mut text = String::new();
        let _ = writeln!(text, "heap profile: quorix memory breakdown");
        let _ = writeln!(text, "process_resident_memory_bytes: {rss_bytes}");
        let _ = writeln!(text, "indices_count: {indices_count}");
        let _ = writeln!(text, "docs_count: {docs_count}");
        let _ = writeln!(text, "store_size_bytes: {store_size_bytes}");
        let _ = writeln!(text, "knn_cache_bytes: {knn_cache_bytes}");
        for kind in BreakerKind::ALL {
            let _ = writeln!(
                text,
                "breaker {:?}: used={} limit={} tripped={}",
                kind,
                breakers.estimated_bytes(kind),
                breakers.limit_bytes(kind),
                breakers.tripped_count(kind)
            );
        }
        (TEXT_CONTENT_TYPE, text)
    } else {
        let payload = json!({
            "process_resident_memory_bytes": rss_bytes,
            "indices_count": indices_count,
            "docs_count": docs_count,
            "store_size_bytes": store_size_bytes,
            "knn_cache_bytes": knn_cache_bytes,
            "circuit_breakers": pools,
        });
        (JSON_CONTENT_TYPE, payload.to_string())
    };

    let mut resp = Response::new(FullBytesBody::new(body));
    *resp.status_mut() = StatusCode::OK;
    resp.headers_mut()
        .insert(CONTENT_TYPE, HeaderValue::from_static(content_type));
    resp
}
