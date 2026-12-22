//! Live & compile-time route inventory audit across all 36 OpenAPI 3.10.1
//! namespaces (`815` operations) plus the 2 extra plugin namespaces (**Alerting** and
//! **Anomaly Detection**), producing a structured [`ParityMatrix`] for release gating.

#![deny(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::net::SocketAddr;
use std::pin::pin;
use std::time::Duration;

use hyper::body::{Body, Bytes, Incoming};
use hyper::header::{CONTENT_TYPE, HeaderValue, ORIGIN};
use hyper::{Method, Request, StatusCode};
use hyper_util::rt::TokioIo;
use quorix_http::{
    AD_API_OPERATIONS, ALERTING_API_OPERATIONS, FullBytesBody, HttpMethod, OPENAPI_ROUTES,
    OPENAPI_SPEC_SHA256, OPERATION_COUNT, PriorityDfaRouter, RouteDef,
};
use serde::{Deserialize, Serialize};
use tokio::net::TcpStream;

/// Number of OpenAPI namespaces in `OPENAPI_ROUTES`.
pub const OPENAPI_NAMESPACE_COUNT: usize = 36;

/// Number of extra non-OpenAPI plugin namespaces (`alerting`, `anomaly_detection`).
pub const EXTRA_NAMESPACE_COUNT: usize = 2;

/// Total audited namespaces (`36 + 2 = 38`).
pub const TOTAL_AUDITED_NAMESPACES: usize = OPENAPI_NAMESPACE_COUNT + EXTRA_NAMESPACE_COUNT;

/// Audit outcome for a single dispatched route probe.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RouteProbeResult {
    pub id: u16,
    pub method: String,
    pub path_template: String,
    pub concrete_path: String,
    pub namespace: String,
    pub operation_id: String,
    pub operation_group: String,
    pub status_code: u16,
    pub error_type: Option<String>,
    pub is_501: bool,
    pub is_405: bool,
    pub is_unrouted_404: bool,
    pub is_extra_namespace: bool,
}

/// Per-namespace coverage row in [`ParityMatrix`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NamespaceParityRow {
    pub namespace: String,
    pub total: usize,
    pub implemented: usize,
    pub unimplemented_501: usize,
    pub method_not_allowed_405: usize,
    pub unrouted_404: usize,
    pub coverage_pct: f64,
    pub is_extra_namespace: bool,
}

/// Structured parity matrix consumable by release gates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ParityMatrix {
    pub spec_sha256: String,
    pub openapi_namespaces: usize,
    pub extra_namespaces: usize,
    pub total_namespaces: usize,
    pub total_openapi: usize,
    pub implemented_openapi: usize,
    pub unimplemented_501: usize,
    pub alerting_routes: usize,
    pub ad_routes: usize,
    pub total_extra_routes: usize,
    pub total_audited_routes: usize,
    pub patch_count: usize,
    pub head_count: usize,
    pub options_checked: usize,
    pub options_failures: usize,
    pub dfa_conflicts: usize,
    pub method_not_allowed_405: usize,
    pub unrouted_404: usize,
    pub coverage_pct: f64,
    pub rows: Vec<NamespaceParityRow>,
}

impl ParityMatrix {
    /// Serializes the parity matrix as pretty JSON.
    #[must_use]
    pub fn to_json_string(&self) -> String {
        serde_json::to_string_pretty(self).unwrap_or_else(|_| "{}".to_owned())
    }

    /// Renders a concise Markdown parity matrix table.
    #[must_use]
    pub fn to_markdown(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(out, "# Route Inventory & Parity Matrix");
        let _ = writeln!(out);
        let _ = writeln!(out, "- **Spec SHA-256:** `{}`", self.spec_sha256);
        let _ = writeln!(
            out,
            "- **Namespaces:** `{}` (`{}` OpenAPI + `{}` extra: Alerting, Anomaly Detection)",
            self.total_namespaces, self.openapi_namespaces, self.extra_namespaces
        );
        let _ = writeln!(
            out,
            "- **OpenAPI Routes:** `{}/{}` (`{}` returning 501)",
            self.implemented_openapi, self.total_openapi, self.unimplemented_501
        );
        let _ = writeln!(
            out,
            "- **Extra Plugin Routes:** Alerting `{}`, Anomaly Detection `{}`",
            self.alerting_routes, self.ad_routes
        );
        let _ = writeln!(
            out,
            "- **Overall Coverage:** `{:.1}%` | **DFA Conflicts:** `{}` | **405s:** `{}` | **Unrouted 404s:** `{}`",
            self.coverage_pct, self.dfa_conflicts, self.method_not_allowed_405, self.unrouted_404
        );
        let _ = writeln!(
            out,
            "- **Methods Verified:** PATCH `{}`, HEAD `{}`, OPTIONS `{}` (`{}` failures)",
            self.patch_count, self.head_count, self.options_checked, self.options_failures
        );
        let _ = writeln!(out);
        let _ = writeln!(
            out,
            "| Namespace | Source | Total | Implemented | 501s | 405s | Coverage |"
        );
        let _ = writeln!(out, "| :--- | :--- | ---: | ---: | ---: | ---: | ---: |");
        for row in &self.rows {
            let src = if row.is_extra_namespace {
                "Extra"
            } else {
                "OpenAPI"
            };
            let _ = writeln!(
                out,
                "| `{}` | {} | {} | {} | {} | {} | {:.1}% |",
                row.namespace,
                src,
                row.total,
                row.implemented,
                row.unimplemented_501,
                row.method_not_allowed_405,
                row.coverage_pct
            );
        }
        out
    }
}

/// Complete audit bundle produced by [`RouteInventoryAudit::run_live`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RouteInventoryAudit {
    pub matrix: ParityMatrix,
    pub probes: Vec<RouteProbeResult>,
    pub dfa_conflict_details: Vec<String>,
    pub options_failure_details: Vec<String>,
}

impl RouteInventoryAudit {
    /// Returns every probe that returned `501 Not Implemented`.
    #[must_use]
    pub fn unimplemented_probes(&self) -> Vec<&RouteProbeResult> {
        self.probes.iter().filter(|p| p.is_501).collect()
    }

    /// Returns every probe that returned `405 Method Not Allowed`.
    #[must_use]
    pub fn method_not_allowed_probes(&self) -> Vec<&RouteProbeResult> {
        self.probes.iter().filter(|p| p.is_405).collect()
    }

    /// Returns every probe that hit an unrouted `no handler found` 404.
    #[must_use]
    pub fn unrouted_404_probes(&self) -> Vec<&RouteProbeResult> {
        self.probes.iter().filter(|p| p.is_unrouted_404).collect()
    }

    /// Executes the full live route inventory audit against a running server at `addr`.
    pub async fn run_live(addr: SocketAddr) -> Self {
        let router = PriorityDfaRouter::new();
        let dfa_conflict_details = check_dfa_conflicts(&router);

        let mut probes = Vec::with_capacity(
            OPENAPI_ROUTES.len() + ALERTING_API_OPERATIONS.len() + AD_API_OPERATIONS.len(),
        );
        let mut options_paths = BTreeSet::new();
        let mut patch_count = 0usize;
        let mut head_count = 0usize;

        // 1. Probe all 815 OpenAPI routes.
        for route in OPENAPI_ROUTES {
            match route.method {
                HttpMethod::Patch => patch_count += 1,
                HttpMethod::Head => head_count += 1,
                _ => {}
            }
            let concrete_path = instantiate_path(route.path_template);
            options_paths.insert(concrete_path.clone());
            let probe = probe_one(
                addr,
                route.id,
                route.method.as_str(),
                route.path_template,
                &concrete_path,
                route.namespace,
                route.operation_id,
                route.operation_group,
                false,
            )
            .await;
            probes.push(probe);
        }

        // 2. Probe all Alerting routes.
        for (idx, (method, template)) in ALERTING_API_OPERATIONS.iter().enumerate() {
            let concrete_path = instantiate_path(template);
            let probe = probe_one(
                addr,
                10_000 + u16::try_from(idx).unwrap_or(0),
                method,
                template,
                &concrete_path,
                "alerting",
                &format!("alerting.{idx}"),
                "alerting",
                true,
            )
            .await;
            probes.push(probe);
        }

        // 3. Probe all Anomaly Detection routes.
        for (idx, (method, template)) in AD_API_OPERATIONS.iter().enumerate() {
            let concrete_path = instantiate_path(template);
            let probe = probe_one(
                addr,
                20_000 + u16::try_from(idx).unwrap_or(0),
                method,
                template,
                &concrete_path,
                "anomaly_detection",
                &format!("ad.{idx}"),
                "anomaly_detection",
                true,
            )
            .await;
            probes.push(probe);
        }

        // 4. Verify CORS OPTIONS preflight handling on representative paths (all PATCH/HEAD targets
        //    plus root and plugin endpoints).
        let mut options_sample: Vec<String> = Vec::new();
        let mut seen_opt = BTreeSet::new();
        for p in [
            "/",
            "/test-idx",
            "/_tasks",
            "/_cluster/settings",
            "/_plugins/_security/api/roles/test-role",
            "/_plugins/_ism/policies/test-policy",
            "/_plugins/_alerting/monitors",
            "/_plugins/_anomaly_detection/detectors",
        ] {
            if seen_opt.insert(p.to_owned()) {
                options_sample.push(p.to_owned());
            }
        }
        for route in OPENAPI_ROUTES {
            if matches!(route.method, HttpMethod::Patch | HttpMethod::Head) {
                let concrete = instantiate_path(route.path_template);
                if seen_opt.insert(concrete.clone()) {
                    options_sample.push(concrete);
                }
            }
        }

        let mut options_failure_details = Vec::new();
        for path in &options_sample {
            match send_http_probe(addr, "OPTIONS", path, None, Some("http://localhost:5601")).await
            {
                Ok((status, _)) => {
                    if status == StatusCode::NOT_IMPLEMENTED.as_u16()
                        || status == StatusCode::METHOD_NOT_ALLOWED.as_u16()
                    {
                        options_failure_details.push(format!("OPTIONS {path} -> HTTP {status}"));
                    }
                }
                Err(err) => {
                    options_failure_details.push(format!("OPTIONS {path} -> error: {err}"));
                }
            }
        }

        let matrix = build_parity_matrix(
            &probes,
            patch_count,
            head_count,
            options_sample.len(),
            options_failure_details.len(),
            dfa_conflict_details.len(),
        );

        Self {
            matrix,
            probes,
            dfa_conflict_details,
            options_failure_details,
        }
    }
}

/// Checks every `OPENAPI_ROUTES` entry for exact DFA resolution conflicts.
#[must_use]
pub fn check_dfa_conflicts(router: &PriorityDfaRouter) -> Vec<String> {
    let mut conflicts = Vec::new();
    let mut seen_keys: BTreeMap<(u8, String), &'static RouteDef> = BTreeMap::new();

    for route in OPENAPI_ROUTES {
        let key = (route.method as u8, route.path_template.to_owned());
        if let Some(prev) = seen_keys.insert(key, route) {
            conflicts.push(format!(
                "duplicate route template {} {}: {} vs {}",
                route.method.as_str(),
                route.path_template,
                prev.operation_id,
                route.operation_id
            ));
        }

        let concrete = instantiate_path(route.path_template);
        match router.match_route(route.method, &concrete) {
            Ok(matched) => {
                if matched.route.id != route.id {
                    conflicts.push(format!(
                        "DFA conflict for {} {} ({}): matched id={} ({}) instead of id={} ({})",
                        route.method.as_str(),
                        route.path_template,
                        concrete,
                        matched.route.id,
                        matched.route.operation_id,
                        route.id,
                        route.operation_id
                    ));
                }
            }
            Err(err) => {
                conflicts.push(format!(
                    "DFA failed to match {} {} ({}): {err}",
                    route.method.as_str(),
                    route.path_template,
                    concrete
                ));
            }
        }
    }
    conflicts
}

/// Instantiates an OpenAPI or plugin path template with deterministic concrete segment values.
#[must_use]
pub fn instantiate_path(template: &str) -> String {
    let mut out = String::with_capacity(template.len() + 16);
    let mut in_param = false;
    let mut param_name = String::new();
    for ch in template.chars() {
        match ch {
            '{' => {
                in_param = true;
                param_name.clear();
            }
            '}' => {
                in_param = false;
                out.push_str(sample_param_value(&param_name));
            }
            c if in_param => param_name.push(c),
            c => out.push(c),
        }
    }
    out
}

fn sample_param_value(name: &str) -> &'static str {
    match name {
        "index" | "target" | "name" | "data_stream" | "dest" => "test-idx",
        "node_id" => "_local",
        "task_id" => "quorix-node-1:1",
        "metric" | "metrics" => "docs",
        "index_metric" => "docs",
        "fields" | "field" => "title",
        "lang" => "painless",
        "id" | "doc_id" => "doc-1",
        "repository" | "repo" => "test-repo",
        "snapshot" => "test-snap",
        "policy_id" => "test-policy",
        "monitor_id" => "test-monitor",
        "workflow_id" => "test-workflow",
        "detector_id" => "test-detector",
        "destination_id" => "test-dest",
        "email_account_id" => "test-acct",
        "email_group_id" => "test-group",
        "channel_id" | "config_id" => "test-config",
        "model_id" | "model_group_id" => "test-model",
        "connector_id" => "test-connector",
        "pipeline" | "pipeline_id" => "test-pipeline",
        "query_id" | "query_group_id" | "application_id" => "test-qid",
        "awareness_attribute_name" => "zone",
        "awareness_attribute_value" => "us-east-1a",
        "attribute" => "zone",
        "action" | "context" => "search",
        "thread_pool_patterns" => "search",
        "role" | "rolename" => "test-role",
        "username" | "user" => "test-user",
        "tenant" | "tenant_id" => "test-tenant",
        "actiongroup" | "action_group" => "test-ag",
        "resource" => "roles",
        "type" | "types" | "validation_type" | "suggest_type" => "model",
        "store" | "store_name" => "test-store",
        "featureset" | "feature_set" => "test-fs",
        "index_name" => "test-idx",
        "rule_id" | "finding_id" | "log_type" => "test-rule",
        "object_id" => "test-obj",
        "datasource_name" => "test-ds",
        "result_index" => "test-results",
        "uuid" => "00000000-0000-0000-0000-000000000001",
        "allocation_id" => "alloc-1",
        _ => "test-val",
    }
}

#[allow(clippy::too_many_arguments)]
async fn probe_one(
    addr: SocketAddr,
    id: u16,
    method: &str,
    path_template: &str,
    concrete_path: &str,
    namespace: &str,
    operation_id: &str,
    operation_group: &str,
    is_extra_namespace: bool,
) -> RouteProbeResult {
    let body = if matches!(method, "POST" | "PUT" | "PATCH") {
        Some("{}")
    } else {
        None
    };

    let (status_code, raw_body) = send_http_probe(addr, method, concrete_path, body, None)
        .await
        .unwrap_or_default();

    let (error_type, error_reason) = parse_error_fields(&raw_body);
    let is_501 = status_code == StatusCode::NOT_IMPLEMENTED.as_u16()
        || error_type.as_deref() == Some("not_implemented_exception");
    let is_405 = status_code == StatusCode::METHOD_NOT_ALLOWED.as_u16();
    let is_unrouted_404 = status_code == StatusCode::NOT_FOUND.as_u16()
        && error_reason
            .as_deref()
            .is_some_and(|r| r.starts_with("no handler found for uri"));

    RouteProbeResult {
        id,
        method: method.to_owned(),
        path_template: path_template.to_owned(),
        concrete_path: concrete_path.to_owned(),
        namespace: namespace.to_owned(),
        operation_id: operation_id.to_owned(),
        operation_group: operation_group.to_owned(),
        status_code,
        error_type,
        is_501,
        is_405,
        is_unrouted_404,
        is_extra_namespace,
    }
}

fn parse_error_fields(body: &[u8]) -> (Option<String>, Option<String>) {
    if body.is_empty() {
        return (None, None);
    }
    let Ok(val) = serde_json::from_slice::<serde_json::Value>(body) else {
        return (None, None);
    };
    let err_type = val
        .get("error")
        .and_then(|e| e.get("type"))
        .and_then(serde_json::Value::as_str)
        .map(str::to_owned);
    let err_reason = val
        .get("error")
        .and_then(|e| e.get("reason"))
        .and_then(serde_json::Value::as_str)
        .map(str::to_owned);
    (err_type, err_reason)
}

async fn send_http_probe(
    addr: SocketAddr,
    method: &str,
    path: &str,
    body: Option<&str>,
    origin: Option<&str>,
) -> Result<(u16, Vec<u8>), String> {
    let stream = tokio::time::timeout(Duration::from_secs(5), TcpStream::connect(addr))
        .await
        .map_err(|_| "connect timeout".to_owned())?
        .map_err(|e| format!("connect: {e}"))?;
    let io = TokioIo::new(stream);
    let (mut sender, conn) = hyper::client::conn::http1::handshake(io)
        .await
        .map_err(|e| format!("handshake: {e}"))?;
    tokio::spawn(async move {
        let _ = conn.await;
    });

    let hyper_method = Method::from_bytes(method.as_bytes()).map_err(|e| e.to_string())?;
    let mut builder = Request::builder()
        .method(hyper_method)
        .uri(path)
        .header("host", format!("127.0.0.1:{}", addr.port()));
    if let Some(orig) = origin {
        builder = builder.header(
            ORIGIN,
            HeaderValue::from_str(orig).map_err(|e| e.to_string())?,
        );
    }
    let bytes = match body {
        Some(s) => {
            builder = builder.header(CONTENT_TYPE, HeaderValue::from_static("application/json"));
            Bytes::copy_from_slice(s.as_bytes())
        }
        None => Bytes::new(),
    };
    let req = builder
        .body(FullBytesBody::new(bytes))
        .map_err(|e| e.to_string())?;
    let resp = tokio::time::timeout(Duration::from_secs(5), sender.send_request(req))
        .await
        .map_err(|_| "request timeout".to_owned())?
        .map_err(|e| format!("send: {e}"))?;
    let status = resp.status().as_u16();
    let raw = read_response_bytes(resp.into_body()).await;
    Ok((status, raw))
}

async fn read_response_bytes(body: Incoming) -> Vec<u8> {
    let mut out = Vec::new();
    let mut body = pin!(body);
    while let Some(frame_res) = std::future::poll_fn(|cx| body.as_mut().poll_frame(cx)).await {
        let Ok(frame) = frame_res else {
            break;
        };
        if let Ok(chunk) = frame.into_data() {
            out.extend_from_slice(&chunk);
        }
    }
    out
}

fn build_parity_matrix(
    probes: &[RouteProbeResult],
    patch_count: usize,
    head_count: usize,
    options_checked: usize,
    options_failures: usize,
    dfa_conflicts: usize,
) -> ParityMatrix {
    let mut by_ns: BTreeMap<String, (usize, usize, usize, usize, usize, bool)> = BTreeMap::new();
    let mut total_openapi = 0usize;
    let mut unimplemented_501 = 0usize;
    let mut alerting_routes = 0usize;
    let mut ad_routes = 0usize;
    let mut method_not_allowed_405 = 0usize;
    let mut unrouted_404 = 0usize;

    for probe in probes {
        if probe.is_extra_namespace {
            if probe.namespace == "alerting" {
                alerting_routes += 1;
            } else if probe.namespace == "anomaly_detection" {
                ad_routes += 1;
            }
        } else {
            total_openapi += 1;
        }
        if probe.is_501 {
            unimplemented_501 += 1;
        }
        if probe.is_405 {
            method_not_allowed_405 += 1;
        }
        if probe.is_unrouted_404 {
            unrouted_404 += 1;
        }

        let entry = by_ns.entry(probe.namespace.clone()).or_insert((
            0,
            0,
            0,
            0,
            0,
            probe.is_extra_namespace,
        ));
        entry.0 += 1;
        if !probe.is_501 && !probe.is_unrouted_404 && !probe.is_405 {
            entry.1 += 1;
        }
        if probe.is_501 {
            entry.2 += 1;
        }
        if probe.is_405 {
            entry.3 += 1;
        }
        if probe.is_unrouted_404 {
            entry.4 += 1;
        }
    }

    let mut rows = Vec::with_capacity(by_ns.len());
    let mut openapi_namespaces = 0usize;
    let mut extra_namespaces = 0usize;
    let mut implemented_openapi = 0usize;

    for (namespace, (total, implemented, n501, n405, n404, is_extra)) in by_ns {
        if is_extra {
            extra_namespaces += 1;
        } else {
            openapi_namespaces += 1;
            implemented_openapi += implemented;
        }
        let coverage_pct = if total == 0 {
            100.0
        } else {
            (implemented as f64 / total as f64) * 100.0
        };
        rows.push(NamespaceParityRow {
            namespace,
            total,
            implemented,
            unimplemented_501: n501,
            method_not_allowed_405: n405,
            unrouted_404: n404,
            coverage_pct,
            is_extra_namespace: is_extra,
        });
    }

    let total_extra_routes = alerting_routes + ad_routes;
    let total_audited_routes = total_openapi + total_extra_routes;
    let total_implemented = rows.iter().map(|r| r.implemented).sum::<usize>();
    let coverage_pct = if total_audited_routes == 0 {
        100.0
    } else {
        (total_implemented as f64 / total_audited_routes as f64) * 100.0
    };

    debug_assert_eq!(total_openapi, OPERATION_COUNT);

    ParityMatrix {
        spec_sha256: OPENAPI_SPEC_SHA256.to_owned(),
        openapi_namespaces,
        extra_namespaces,
        total_namespaces: openapi_namespaces + extra_namespaces,
        total_openapi,
        implemented_openapi,
        unimplemented_501,
        alerting_routes,
        ad_routes,
        total_extra_routes,
        total_audited_routes,
        patch_count,
        head_count,
        options_checked,
        options_failures,
        dfa_conflicts,
        method_not_allowed_405,
        unrouted_404,
        coverage_pct,
        rows,
    }
}
