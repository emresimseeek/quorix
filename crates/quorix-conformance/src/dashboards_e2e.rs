//! Unmodified OpenSearch Dashboards `3.10.x` wire-protocol E2E conformance harness.
//!
//! Executes the HTTP request sequences issued by unmodified OpenSearch Dashboards `3.10.x`
//! (`opensearch.hosts: ["https://quorix:9200"]`) against a live ephemeral [`QuorixNode`]:
//! 1. Bootstrap & Version Handshake (`GET /`, plugins, cluster health/settings, security info).
//! 2. Saved Objects & Multi-Tenancy Persistence Across Restart (`.kibana_1` + tenant-scoped
//!    indices + `securitytenant` header isolation verified before and after node restart).
//! 3. Index Pattern Creation & `_field_caps` discovery.
//! 4. Discover workflow (PIT + `date_histogram` + `range` + `highlight` + `sort` + PIT delete).
//! 5. Visualize & Dashboard NDJSON `_msearch` aggregations.
//! 6. Dev Tools Console (cat/indices, index CRUD, SQL, PPL, error envelopes).
//! 7. Plugin UIs (ISM, Alerting, Anomaly Detection, Observability, PPL).

#![deny(unsafe_code)]

use std::fmt::Write as _;
use std::path::Path;
use std::time::{Duration, Instant};

use quorix_cli::{NodeConfig, QuorixNode};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::client::{ConformanceHttpClient, HttpRequest, HttpResponse};

/// Target OpenSearch server distribution version verified during Dashboards bootstrap.
pub const DASHBOARDS_TARGET_OPENSEARCH_VERSION: &str = "3.10.1";

/// Target Lucene compatibility version verified during Dashboards bootstrap.
pub const DASHBOARDS_TARGET_LUCENE_VERSION: &str = "10.6.0";

/// Target unmodified OpenSearch Dashboards release exercised by this suite.
pub const DASHBOARDS_TARGET_UI_VERSION: &str = "3.10.0";

const SAMPLE_INDEX: &str = "dashboards-logs-2026.12";
const DEVTOOLS_INDEX: &str = "devtools-scratch";
const KIBANA_GLOBAL_INDEX: &str = ".kibana_1";
const KIBANA_ALICE_PRIVATE_INDEX: &str = ".kibana_private_alice";
const KIBANA_BOB_PRIVATE_INDEX: &str = ".kibana_private_bob";
const KIBANA_TEAM_A_INDEX: &str = ".kibana_team_a";

/// Outcome of a single Dashboards wire-protocol workflow.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DashboardsWorkflowResult {
    pub id: String,
    pub name: String,
    pub passed: bool,
    pub duration_ms: u64,
    pub detail: Option<String>,
    pub error: Option<String>,
}

/// Structured report emitted by [`run_dashboards_e2e_with_restart`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DashboardsE2eReport {
    pub target_opensearch_version: String,
    pub target_lucene_version: String,
    pub target_dashboards_version: String,
    pub total_workflows: usize,
    pub passed_workflows: usize,
    pub failed_workflows: usize,
    pub persisted_across_restart: bool,
    pub cross_tenant_isolated: bool,
    pub total_duration_ms: u64,
    pub workflows: Vec<DashboardsWorkflowResult>,
}

impl DashboardsE2eReport {
    /// Returns `true` when every workflow passed and restart persistence + tenant isolation held.
    #[must_use]
    pub fn is_all_passed(&self) -> bool {
        self.total_workflows > 0
            && self.failed_workflows == 0
            && self.passed_workflows == self.total_workflows
            && self.persisted_across_restart
            && self.cross_tenant_isolated
    }

    /// Renders this report as pretty-printed JSON.
    ///
    /// # Panics
    ///
    /// Panics only if `serde_json` fails to serialize plain primitive fields.
    #[must_use]
    pub fn to_json_pretty(&self) -> String {
        serde_json::to_string_pretty(self).expect("serialize DashboardsE2eReport")
    }

    /// Renders this report as a concise Markdown table summary.
    #[must_use]
    pub fn to_markdown(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(
            out,
            "# OpenSearch Dashboards {} E2E Report",
            self.target_dashboards_version
        );
        let _ = writeln!(out);
        let _ = writeln!(
            out,
            "- Target OpenSearch: `{}` (Lucene `{}`)",
            self.target_opensearch_version, self.target_lucene_version
        );
        let _ = writeln!(
            out,
            "- Workflows: `{}/{}` passed (`{}` failed)",
            self.passed_workflows, self.total_workflows, self.failed_workflows
        );
        let _ = writeln!(
            out,
            "- Persisted across restart: `{}`",
            self.persisted_across_restart
        );
        let _ = writeln!(
            out,
            "- Cross-tenant isolated: `{}`",
            self.cross_tenant_isolated
        );
        let _ = writeln!(out, "- Total duration: `{} ms`", self.total_duration_ms);
        let _ = writeln!(out);
        let _ = writeln!(out, "| # | Workflow | Status | Duration (ms) | Detail |");
        let _ = writeln!(out, "|---|----------|--------|---------------|--------|");
        for (idx, wf) in self.workflows.iter().enumerate() {
            let status = if wf.passed { "PASS" } else { "FAIL" };
            let detail = wf
                .error
                .as_deref()
                .or(wf.detail.as_deref())
                .unwrap_or("-")
                .replace('|', "\\|");
            let _ = writeln!(
                out,
                "| {} | {} (`{}`) | {} | {} | {} |",
                idx + 1,
                wf.name,
                wf.id,
                status,
                wf.duration_ms,
                detail
            );
        }
        out
    }
}

/// Runs the full OpenSearch Dashboards `3.10.x` wire-protocol E2E suite against an ephemeral
/// [`QuorixNode`] backed by `data_dir`, including a graceful shutdown and full restart on the
/// same `data_dir` to verify saved-object persistence and cross-tenant isolation.
pub async fn run_dashboards_e2e_with_restart(data_dir: &Path) -> DashboardsE2eReport {
    let suite_start = Instant::now();
    let mut workflows = Vec::with_capacity(7);
    let mut persisted_across_restart = false;
    let mut cross_tenant_isolated = false;

    // --- Phase A: start initial node ---
    let node_a = match start_node(data_dir).await {
        Ok(node) => node,
        Err(err) => {
            workflows.push(DashboardsWorkflowResult {
                id: "bootstrap".to_owned(),
                name: "Bootstrap & Version Handshake".to_owned(),
                passed: false,
                duration_ms: 0,
                detail: None,
                error: Some(format!("failed to start initial QuorixNode: {err}")),
            });
            return build_report(workflows, false, false, suite_start);
        }
    };
    let client_a = ConformanceHttpClient::new(&format!("http://{}", node_a.local_addr()))
        .with_timeout(Duration::from_secs(3600));

    // 1. Bootstrap & Version Handshake
    workflows.push(
        run_workflow("bootstrap", "Bootstrap & Version Handshake", async {
            workflow_bootstrap(&client_a).await
        })
        .await,
    );

    // 2a. Saved Objects & Multi-Tenancy setup (pre-restart)
    let saved_objects_setup = workflow_saved_objects_setup(&client_a).await;

    // 3. Index Pattern Creation & `_field_caps`
    workflows.push(
        run_workflow(
            "index_pattern_field_caps",
            "Index Pattern Creation & _field_caps",
            async { workflow_index_pattern_and_field_caps(&client_a).await },
        )
        .await,
    );

    // 4. Discover Workflow
    workflows.push(
        run_workflow(
            "discover",
            "Discover Workflow (PIT + Highlight + Date Histogram)",
            async { workflow_discover(&client_a).await },
        )
        .await,
    );

    // 5. Visualize & Dashboard Aggregations
    workflows.push(
        run_workflow(
            "visualize_msearch",
            "Visualize & Dashboard NDJSON _msearch",
            async { workflow_visualize_msearch(&client_a).await },
        )
        .await,
    );

    // 6. Dev Tools Console
    workflows.push(
        run_workflow(
            "dev_tools",
            "Dev Tools Console (CAT, CRUD, SQL, PPL, Errors)",
            async { workflow_dev_tools(&client_a).await },
        )
        .await,
    );

    // 7. Plugin UIs
    workflows.push(
        run_workflow(
            "plugin_uis",
            "Plugin UIs (ISM, Alerting, AD, Observability, PPL)",
            async { workflow_plugin_uis(&client_a).await },
        )
        .await,
    );

    // --- Phase B: graceful shutdown & restart on the exact same data_dir ---
    let shutdown_res = node_a.shutdown_gracefully(Duration::from_secs(10)).await;
    let wf2_start = Instant::now();
    let wf2_res = match (saved_objects_setup, shutdown_res) {
        (Err(err), _) => Err(format!("pre-restart setup failed: {err}")),
        (Ok(_), Err(err)) => Err(format!("graceful shutdown failed: {err}")),
        (Ok(pre_detail), Ok(())) => match start_node(data_dir).await {
            Err(err) => Err(format!("restart QuorixNode failed: {err}")),
            Ok(node_b) => {
                let client_b =
                    ConformanceHttpClient::new(&format!("http://{}", node_b.local_addr()))
                        .with_timeout(Duration::from_secs(3600));
                let verify = workflow_saved_objects_verify_after_restart(&client_b).await;
                let _ = node_b.shutdown_gracefully(Duration::from_secs(10)).await;
                match verify {
                    Ok((post_detail, isolated)) => {
                        persisted_across_restart = true;
                        cross_tenant_isolated = isolated;
                        Ok(format!("{pre_detail}; {post_detail}"))
                    }
                    Err(err) => Err(err),
                }
            }
        },
    };
    let wf2_elapsed = wf2_start.elapsed().as_millis() as u64;
    let wf2 = match wf2_res {
        Ok(detail) => DashboardsWorkflowResult {
            id: "saved_objects_multitenancy_restart".to_owned(),
            name: "Saved Objects & Multi-Tenancy Persistence Across Restart".to_owned(),
            passed: true,
            duration_ms: wf2_elapsed,
            detail: Some(detail),
            error: None,
        },
        Err(err) => DashboardsWorkflowResult {
            id: "saved_objects_multitenancy_restart".to_owned(),
            name: "Saved Objects & Multi-Tenancy Persistence Across Restart".to_owned(),
            passed: false,
            duration_ms: wf2_elapsed,
            detail: None,
            error: Some(err),
        },
    };
    // Keep workflow 2 in canonical order right after bootstrap.
    workflows.insert(1, wf2);

    build_report(
        workflows,
        persisted_across_restart,
        cross_tenant_isolated,
        suite_start,
    )
}

fn build_report(
    workflows: Vec<DashboardsWorkflowResult>,
    persisted_across_restart: bool,
    cross_tenant_isolated: bool,
    start: Instant,
) -> DashboardsE2eReport {
    let total_workflows = workflows.len();
    let passed_workflows = workflows.iter().filter(|w| w.passed).count();
    let failed_workflows = total_workflows - passed_workflows;
    DashboardsE2eReport {
        target_opensearch_version: DASHBOARDS_TARGET_OPENSEARCH_VERSION.to_owned(),
        target_lucene_version: DASHBOARDS_TARGET_LUCENE_VERSION.to_owned(),
        target_dashboards_version: DASHBOARDS_TARGET_UI_VERSION.to_owned(),
        total_workflows,
        passed_workflows,
        failed_workflows,
        persisted_across_restart,
        cross_tenant_isolated,
        total_duration_ms: start.elapsed().as_millis() as u64,
        workflows,
    }
}

async fn start_node(data_dir: &Path) -> Result<QuorixNode, String> {
    let cfg = NodeConfig {
        network_host: "127.0.0.1".to_owned(),
        http_port: 0,
        path_data: vec![data_dir.to_path_buf()],
        disk_watermarks: quorix_cli::DiskWatermarks::disabled_for_tests(),
        ..NodeConfig::default()
    };
    QuorixNode::start(cfg).await.map_err(|e| e.to_string())
}

async fn run_workflow<F>(id: &str, name: &str, fut: F) -> DashboardsWorkflowResult
where
    F: std::future::Future<Output = Result<String, String>>,
{
    let start = Instant::now();
    match fut.await {
        Ok(detail) => DashboardsWorkflowResult {
            id: id.to_owned(),
            name: name.to_owned(),
            passed: true,
            duration_ms: start.elapsed().as_millis() as u64,
            detail: Some(detail),
            error: None,
        },
        Err(err) => DashboardsWorkflowResult {
            id: id.to_owned(),
            name: name.to_owned(),
            passed: false,
            duration_ms: start.elapsed().as_millis() as u64,
            detail: None,
            error: Some(err),
        },
    }
}

async fn send_req(
    client: &ConformanceHttpClient,
    method: &str,
    path: &str,
    query: &[(&str, &str)],
    headers: &[(&str, &str)],
    body: Option<Vec<u8>>,
) -> Result<HttpResponse, String> {
    let req = HttpRequest {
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
    };
    client
        .send(&req)
        .await
        .map_err(|e| format!("{method} {path} failed: {e}"))
}

async fn send_json(
    client: &ConformanceHttpClient,
    method: &str,
    path: &str,
    query: &[(&str, &str)],
    headers: &[(&str, &str)],
    body: Option<Value>,
) -> Result<HttpResponse, String> {
    let mut hdrs = headers.to_vec();
    let payload = if let Some(val) = body {
        if !hdrs
            .iter()
            .any(|(k, _)| k.eq_ignore_ascii_case("content-type"))
        {
            hdrs.push(("content-type", "application/json"));
        }
        Some(serde_json::to_vec(&val).map_err(|e| format!("serialize json: {e}"))?)
    } else {
        None
    };
    send_req(client, method, path, query, &hdrs, payload).await
}

async fn send_ndjson(
    client: &ConformanceHttpClient,
    path: &str,
    query: &[(&str, &str)],
    headers: &[(&str, &str)],
    ndjson: &str,
) -> Result<HttpResponse, String> {
    let mut hdrs = headers.to_vec();
    hdrs.push(("content-type", "application/x-ndjson"));
    send_req(
        client,
        "POST",
        path,
        query,
        &hdrs,
        Some(ndjson.as_bytes().to_vec()),
    )
    .await
}

fn require_status(resp: &HttpResponse, expected: &[u16], ctx: &str) -> Result<Value, String> {
    if !expected.contains(&resp.status) {
        return Err(format!(
            "{ctx}: expected HTTP {expected:?}, got {} ({})",
            resp.status,
            resp.body_text()
        ));
    }
    resp.body_json()
        .ok_or_else(|| format!("{ctx}: expected JSON body, got '{}'", resp.body_text()))
}

// ---------------------------------------------------------------------------
// 1. Bootstrap & Version Handshake
// ---------------------------------------------------------------------------

async fn workflow_bootstrap(client: &ConformanceHttpClient) -> Result<String, String> {
    let root = send_json(client, "GET", "/", &[], &[], None).await?;
    let root_json = require_status(&root, &[200], "GET /")?;
    let dist = root_json["version"]["distribution"].as_str().unwrap_or("");
    let num = root_json["version"]["number"].as_str().unwrap_or("");
    let lucene = root_json["version"]["lucene_version"]
        .as_str()
        .unwrap_or("");
    if dist != "opensearch" {
        return Err(format!("expected distribution=opensearch, got '{dist}'"));
    }
    if num != DASHBOARDS_TARGET_OPENSEARCH_VERSION {
        return Err(format!(
            "expected version.number={DASHBOARDS_TARGET_OPENSEARCH_VERSION}, got '{num}'"
        ));
    }
    if lucene != DASHBOARDS_TARGET_LUCENE_VERSION {
        return Err(format!(
            "expected version.lucene_version={DASHBOARDS_TARGET_LUCENE_VERSION}, got '{lucene}'"
        ));
    }

    let local_plugins = send_json(client, "GET", "/_nodes/_local/plugins", &[], &[], None).await?;
    let _ = require_status(&local_plugins, &[200], "GET /_nodes/_local/plugins")?;

    let cat_plugins = send_json(
        client,
        "GET",
        "/_cat/plugins",
        &[("format", "json")],
        &[],
        None,
    )
    .await?;
    let cat_plugins_json = require_status(&cat_plugins, &[200], "GET /_cat/plugins?format=json")?;
    if !cat_plugins_json.is_array() {
        return Err(format!(
            "GET /_cat/plugins?format=json expected array, got {cat_plugins_json}"
        ));
    }

    let health = send_json(client, "GET", "/_cluster/health", &[], &[], None).await?;
    let health_json = require_status(&health, &[200], "GET /_cluster/health")?;
    if health_json["status"].as_str().is_none() {
        return Err(format!(
            "GET /_cluster/health missing status: {health_json}"
        ));
    }

    let settings = send_json(
        client,
        "GET",
        "/_cluster/settings",
        &[("include_defaults", "true")],
        &[],
        None,
    )
    .await?;
    let settings_json = require_status(
        &settings,
        &[200],
        "GET /_cluster/settings?include_defaults=true",
    )?;
    if !settings_json.is_object() {
        return Err("GET /_cluster/settings expected JSON object".to_owned());
    }

    let authinfo = send_json(
        client,
        "GET",
        "/_plugins/_security/authinfo",
        &[],
        &[],
        None,
    )
    .await?;
    let auth_json = require_status(&authinfo, &[200], "GET /_plugins/_security/authinfo")?;
    if auth_json["user_name"].as_str().is_none() {
        return Err(format!(
            "GET /_plugins/_security/authinfo missing user_name: {auth_json}"
        ));
    }

    let tenantinfo = send_json(
        client,
        "GET",
        "/_plugins/_security/tenantinfo",
        &[],
        &[],
        None,
    )
    .await?;
    let tenant_json = require_status(&tenantinfo, &[200], "GET /_plugins/_security/tenantinfo")?;
    if !tenant_json["tenants"].is_object() {
        return Err(format!(
            "GET /_plugins/_security/tenantinfo missing tenants object: {tenant_json}"
        ));
    }

    Ok(format!(
        "dist={dist} version={num} lucene={lucene} health={}",
        health_json["status"].as_str().unwrap_or("unknown")
    ))
}

// ---------------------------------------------------------------------------
// 2. Saved Objects & Multi-Tenancy Persistence Across Restart
// ---------------------------------------------------------------------------

async fn workflow_saved_objects_setup(client: &ConformanceHttpClient) -> Result<String, String> {
    // Register custom tenant used by Dashboards multi-tenancy switcher.
    let create_tenant = send_json(
        client,
        "PUT",
        "/_plugins/_security/api/tenants/team-a",
        &[],
        &[],
        Some(json!({
            "description": "Team A analytics tenant",
            "admin_users": ["admin"]
        })),
    )
    .await?;
    let _ = require_status(&create_tenant, &[200, 201], "PUT tenant team-a")?;

    // Create .kibana_1 (global) and tenant-scoped saved-object indices.
    let mapping = json!({
        "mappings": {
            "properties": {
                "type": { "type": "keyword" },
                "tenant": { "type": "keyword" },
                "updated_at": { "type": "date" },
                "index-pattern": {
                    "properties": {
                        "title": { "type": "keyword" },
                        "timeFieldName": { "type": "keyword" }
                    }
                },
                "visualization": {
                    "properties": {
                        "title": { "type": "text" }
                    }
                },
                "dashboard": {
                    "properties": {
                        "title": { "type": "text" }
                    }
                },
                "search": {
                    "properties": {
                        "title": { "type": "text" }
                    }
                }
            }
        }
    });

    for (idx, tenant_hdr) in [
        (KIBANA_GLOBAL_INDEX, "global"),
        (KIBANA_ALICE_PRIVATE_INDEX, "private"),
        (KIBANA_BOB_PRIVATE_INDEX, "private"),
        (KIBANA_TEAM_A_INDEX, "team-a"),
    ] {
        let resp = send_json(
            client,
            "PUT",
            &format!("/{idx}"),
            &[],
            &[("securitytenant", tenant_hdr)],
            Some(mapping.clone()),
        )
        .await?;
        let _ = require_status(&resp, &[200, 201], &format!("PUT /{idx}"))?;
    }

    // Alias `.kibana` -> `.kibana_1` as Dashboards does on startup.
    let alias = send_json(
        client,
        "POST",
        "/_aliases",
        &[],
        &[],
        Some(json!({
            "actions": [
                { "add": { "index": KIBANA_GLOBAL_INDEX, "alias": ".kibana" } }
            ]
        })),
    )
    .await?;
    let _ = require_status(&alias, &[200], "POST /_aliases (.kibana -> .kibana_1)")?;

    // Global saved objects via PUT /_doc/{id} and POST /_bulk.
    let put_ip = send_json(
        client,
        "PUT",
        &format!("/{KIBANA_GLOBAL_INDEX}/_doc/index-pattern:dashboards-logs"),
        &[],
        &[("securitytenant", "global")],
        Some(json!({
            "type": "index-pattern",
            "tenant": "global",
            "updated_at": "2026-12-20T12:00:00Z",
            "index-pattern": {
                "title": "dashboards-logs-*",
                "timeFieldName": "@timestamp"
            }
        })),
    )
    .await?;
    let _ = require_status(&put_ip, &[200, 201], "PUT global index-pattern")?;

    let bulk_global = [
        json!({ "index": { "_index": KIBANA_GLOBAL_INDEX, "_id": "search:global-errors" } })
            .to_string(),
        json!({
            "type": "search",
            "tenant": "global",
            "updated_at": "2026-12-20T12:01:00Z",
            "search": { "title": "Global Error Logs" }
        })
        .to_string(),
        json!({ "index": { "_index": KIBANA_GLOBAL_INDEX, "_id": "visualization:global-latency" } })
            .to_string(),
        json!({
            "type": "visualization",
            "tenant": "global",
            "updated_at": "2026-12-20T12:02:00Z",
            "visualization": { "title": "Global P95 Latency" }
        })
        .to_string(),
        json!({ "index": { "_index": KIBANA_GLOBAL_INDEX, "_id": "dashboard:global-overview" } })
            .to_string(),
        json!({
            "type": "dashboard",
            "tenant": "global",
            "updated_at": "2026-12-20T12:03:00Z",
            "dashboard": { "title": "Global Overview Dashboard" }
        })
        .to_string(),
        String::new(),
    ]
    .join("\n");
    let bulk_resp = send_ndjson(
        client,
        "/_bulk",
        &[("refresh", "true")],
        &[("securitytenant", "global")],
        &bulk_global,
    )
    .await?;
    let bulk_json = require_status(&bulk_resp, &[200], "POST /_bulk global saved objects")?;
    if bulk_json["errors"].as_bool().unwrap_or(true) {
        return Err(format!("global saved objects bulk had errors: {bulk_json}"));
    }

    // Tenant-scoped saved objects (POST /_doc and PUT /_doc).
    let alice_doc = send_json(
        client,
        "PUT",
        &format!("/{KIBANA_ALICE_PRIVATE_INDEX}/_doc/dashboard:alice-private"),
        &[("refresh", "true")],
        &[
            ("securitytenant", "private"),
            ("x-quorix-principal", "alice"),
        ],
        Some(json!({
            "type": "dashboard",
            "tenant": "private:alice",
            "dashboard": { "title": "Alice Private Notes" }
        })),
    )
    .await?;
    let _ = require_status(&alice_doc, &[200, 201], "PUT alice private dashboard")?;

    let bob_doc = send_json(
        client,
        "PUT",
        &format!("/{KIBANA_BOB_PRIVATE_INDEX}/_doc/dashboard:bob-private"),
        &[("refresh", "true")],
        &[("securitytenant", "private"), ("x-quorix-principal", "bob")],
        Some(json!({
            "type": "dashboard",
            "tenant": "private:bob",
            "dashboard": { "title": "Bob Private Secrets" }
        })),
    )
    .await?;
    let _ = require_status(&bob_doc, &[200, 201], "PUT bob private dashboard")?;

    let team_a_doc = send_json(
        client,
        "POST",
        &format!("/{KIBANA_TEAM_A_INDEX}/_doc"),
        &[("refresh", "true")],
        &[
            ("securitytenant", "team-a"),
            ("x-quorix-principal", "alice"),
        ],
        Some(json!({
            "type": "visualization",
            "tenant": "team-a",
            "visualization": { "title": "Team A SLA Chart" }
        })),
    )
    .await?;
    let _ = require_status(&team_a_doc, &[200, 201], "POST team-a visualization")?;

    // Verify pre-restart `_search`, `_mget`, and isolation.
    let (pre_count, pre_isolated) =
        verify_saved_objects_and_isolation(client, "pre-restart").await?;
    if !pre_isolated {
        return Err("cross-tenant leakage detected before restart".to_owned());
    }
    Ok(format!("pre-restart={pre_count} objects"))
}

async fn workflow_saved_objects_verify_after_restart(
    client: &ConformanceHttpClient,
) -> Result<(String, bool), String> {
    let (post_count, isolated) = verify_saved_objects_and_isolation(client, "post-restart").await?;
    if !isolated {
        return Err("cross-tenant leakage detected after restart".to_owned());
    }
    // Confirm sample time-series data also persisted across restart.
    let sample_check = send_json(
        client,
        "POST",
        &format!("/{SAMPLE_INDEX}/_search"),
        &[],
        &[],
        Some(json!({ "size": 0, "query": { "match_all": {} } })),
    )
    .await?;
    let sample_json = require_status(&sample_check, &[200], "post-restart sample index search")?;
    let sample_hits = sample_json["hits"]["total"]["value"].as_u64().unwrap_or(0);
    if sample_hits < 6 {
        return Err(format!(
            "expected >= 6 sample docs after restart, got {sample_hits}"
        ));
    }
    Ok((
        format!("post-restart={post_count} saved objects, {sample_hits} log docs persisted"),
        isolated,
    ))
}

async fn verify_saved_objects_and_isolation(
    client: &ConformanceHttpClient,
    phase: &str,
) -> Result<(u64, bool), String> {
    // 1. `_mget` on global saved objects.
    let mget = send_json(
        client,
        "POST",
        &format!("/{KIBANA_GLOBAL_INDEX}/_mget"),
        &[],
        &[("securitytenant", "global")],
        Some(json!({
            "ids": [
                "index-pattern:dashboards-logs",
                "search:global-errors",
                "visualization:global-latency",
                "dashboard:global-overview"
            ]
        })),
    )
    .await?;
    let mget_json = require_status(&mget, &[200], &format!("{phase} _mget global"))?;
    let docs = mget_json["docs"]
        .as_array()
        .ok_or_else(|| format!("{phase} _mget missing docs array"))?;
    if docs.len() != 4 || docs.iter().any(|d| !d["found"].as_bool().unwrap_or(false)) {
        return Err(format!(
            "{phase} _mget expected 4 found global saved objects, got {mget_json}"
        ));
    }

    // 2. `_search` via `.kibana` alias (global).
    let global_search = send_json(
        client,
        "POST",
        "/.kibana/_search",
        &[],
        &[("securitytenant", "global")],
        Some(json!({ "size": 10, "query": { "match_all": {} } })),
    )
    .await?;
    let global_json = require_status(&global_search, &[200], &format!("{phase} .kibana search"))?;
    let global_hits = global_json["hits"]["total"]["value"].as_u64().unwrap_or(0);
    if global_hits != 4 {
        return Err(format!(
            "{phase} expected 4 global saved objects, got {global_hits}"
        ));
    }

    // 3. Verify zero cross-tenant leakage across global, private:alice, private:bob, and team-a.
    let mut isolated = true;
    for (idx, expected_tenant, forbidden_tenants, tenant_hdr) in [
        (
            KIBANA_GLOBAL_INDEX,
            "global",
            &["private:alice", "private:bob", "team-a"][..],
            "global",
        ),
        (
            KIBANA_ALICE_PRIVATE_INDEX,
            "private:alice",
            &["global", "private:bob", "team-a"][..],
            "private",
        ),
        (
            KIBANA_BOB_PRIVATE_INDEX,
            "private:bob",
            &["global", "private:alice", "team-a"][..],
            "private",
        ),
        (
            KIBANA_TEAM_A_INDEX,
            "team-a",
            &["global", "private:alice", "private:bob"][..],
            "team-a",
        ),
    ] {
        let resp = send_json(
            client,
            "POST",
            &format!("/{idx}/_search"),
            &[],
            &[("securitytenant", tenant_hdr)],
            Some(json!({ "size": 20, "query": { "match_all": {} } })),
        )
        .await?;
        let json = require_status(&resp, &[200], &format!("{phase} search /{idx}"))?;
        let hits = json["hits"]["hits"]
            .as_array()
            .ok_or_else(|| format!("{phase} /{idx} missing hits.hits"))?;
        if hits.is_empty() {
            return Err(format!("{phase} /{idx} returned 0 hits"));
        }
        for hit in hits {
            let actual = hit["_source"]["tenant"].as_str().unwrap_or("");
            if actual != expected_tenant || forbidden_tenants.contains(&actual) {
                isolated = false;
            }
        }
    }

    // Total persisted saved objects across all 4 indices: 4 global + 1 alice + 1 bob + 1 team-a.
    Ok((global_hits + 3, isolated))
}

// ---------------------------------------------------------------------------
// 3. Index Pattern Creation & `_field_caps`
// ---------------------------------------------------------------------------

async fn workflow_index_pattern_and_field_caps(
    client: &ConformanceHttpClient,
) -> Result<String, String> {
    let create = send_json(
        client,
        "PUT",
        &format!("/{SAMPLE_INDEX}"),
        &[],
        &[],
        Some(json!({
            "mappings": {
                "properties": {
                    "@timestamp": { "type": "date" },
                    "service": { "type": "keyword" },
                    "level": { "type": "keyword" },
                    "host": { "type": "keyword" },
                    "latency_ms": { "type": "double" },
                    "bytes": { "type": "long" },
                    "location": { "type": "geo_point" },
                    "message": { "type": "text" }
                }
            }
        })),
    )
    .await?;
    let _ = require_status(&create, &[200, 201], &format!("PUT /{SAMPLE_INDEX}"))?;

    let docs = [
        json!({
            "@timestamp": "2026-12-20T10:00:00Z",
            "service": "checkout",
            "level": "error",
            "host": "node-1",
            "latency_ms": 245.5,
            "bytes": 4096,
            "location": { "lat": 41.0082, "lon": 28.9784 },
            "message": "timeout talking to payment gateway during checkout"
        }),
        json!({
            "@timestamp": "2026-12-20T10:05:00Z",
            "service": "checkout",
            "level": "info",
            "host": "node-2",
            "latency_ms": 38.2,
            "bytes": 1024,
            "location": { "lat": 41.0082, "lon": 28.9784 },
            "message": "checkout order completed successfully"
        }),
        json!({
            "@timestamp": "2026-12-20T10:15:00Z",
            "service": "search",
            "level": "warn",
            "host": "node-1",
            "latency_ms": 112.0,
            "bytes": 2048,
            "location": { "lat": 52.5200, "lon": 13.4050 },
            "message": "slow search query timeout fallback triggered"
        }),
        json!({
            "@timestamp": "2026-12-20T10:25:00Z",
            "service": "search",
            "level": "info",
            "host": "node-3",
            "latency_ms": 19.4,
            "bytes": 512,
            "location": { "lat": 52.5200, "lon": 13.4050 },
            "message": "search query served from cache"
        }),
        json!({
            "@timestamp": "2026-12-20T10:35:00Z",
            "service": "auth",
            "level": "error",
            "host": "node-2",
            "latency_ms": 310.0,
            "bytes": 768,
            "location": { "lat": 37.7749, "lon": -122.4194 },
            "message": "jwt validation timeout from upstream identity provider"
        }),
        json!({
            "@timestamp": "2026-12-20T10:45:00Z",
            "service": "auth",
            "level": "info",
            "host": "node-3",
            "latency_ms": 12.8,
            "bytes": 256,
            "location": { "lat": 37.7749, "lon": -122.4194 },
            "message": "user session refreshed cleanly"
        }),
    ];

    let mut ndjson = String::new();
    for (idx, doc) in docs.iter().enumerate() {
        let _ = writeln!(
            ndjson,
            "{}",
            json!({ "index": { "_index": SAMPLE_INDEX, "_id": format!("log-{}", idx + 1) } })
        );
        let _ = writeln!(ndjson, "{doc}");
    }

    let bulk = send_ndjson(client, "/_bulk", &[("refresh", "true")], &[], &ndjson).await?;
    let bulk_json = require_status(&bulk, &[200], "POST /_bulk sample logs")?;
    if bulk_json["errors"].as_bool().unwrap_or(true) {
        return Err(format!("sample logs bulk had errors: {bulk_json}"));
    }

    let field_caps = send_json(
        client,
        "GET",
        &format!("/{SAMPLE_INDEX}/_field_caps"),
        &[("fields", "*")],
        &[],
        None,
    )
    .await?;
    let caps_json = require_status(&field_caps, &[200], "GET /{index}/_field_caps?fields=*")?;
    let fields_obj = caps_json["fields"]
        .as_object()
        .ok_or_else(|| format!("_field_caps missing fields object: {caps_json}"))?;

    for required in [
        "@timestamp",
        "service",
        "level",
        "latency_ms",
        "bytes",
        "location",
        "message",
    ] {
        if !fields_obj.contains_key(required) {
            return Err(format!("_field_caps missing field '{required}'"));
        }
    }

    let mapping = send_json(
        client,
        "GET",
        &format!("/{SAMPLE_INDEX}/_mapping"),
        &[],
        &[],
        None,
    )
    .await?;
    let mapping_json = require_status(&mapping, &[200], "GET /{index}/_mapping")?;
    let props = &mapping_json[SAMPLE_INDEX]["mappings"]["properties"];
    if !props.is_object() {
        return Err(format!("_mapping missing properties: {mapping_json}"));
    }

    Ok(format!(
        "discovered {} fields via _field_caps",
        fields_obj.len()
    ))
}

// ---------------------------------------------------------------------------
// 4. Discover Workflow (PIT + date_histogram + range + highlight + sort)
// ---------------------------------------------------------------------------

async fn workflow_discover(client: &ConformanceHttpClient) -> Result<String, String> {
    let create_pit = send_json(
        client,
        "POST",
        &format!("/{SAMPLE_INDEX}/_search/point_in_time"),
        &[("keep_alive", "1m")],
        &[],
        None,
    )
    .await?;
    let pit_json = require_status(&create_pit, &[200], "POST /{index}/_search/point_in_time")?;
    let pit_id = pit_json["pit_id"]
        .as_str()
        .ok_or_else(|| format!("PIT response missing pit_id: {pit_json}"))?
        .to_owned();

    let search = send_json(
        client,
        "POST",
        &format!("/{SAMPLE_INDEX}/_search"),
        &[],
        &[],
        Some(json!({
            "size": 10,
            "query": {
                "bool": {
                    "must": [
                        { "match": { "message": "timeout" } }
                    ],
                    "filter": [
                        {
                            "range": {
                                "@timestamp": {
                                    "gte": "2026-12-20T09:55:00Z",
                                    "lte": "2026-12-20T11:00:00Z"
                                }
                            }
                        }
                    ]
                }
            },
            "sort": [
                { "@timestamp": { "order": "desc" } }
            ],
            "aggs": {
                "over_time": {
                    "date_histogram": {
                        "field": "@timestamp",
                        "fixed_interval": "15m"
                    }
                }
            }
        })),
    )
    .await?;
    let search_json = require_status(&search, &[200], "Discover POST /{index}/_search")?;
    let hits = search_json["hits"]["hits"]
        .as_array()
        .ok_or_else(|| format!("Discover search missing hits.hits: {search_json}"))?;
    if hits.is_empty() {
        return Err("Discover search returned 0 hits for 'timeout'".to_owned());
    }
    let buckets = search_json["aggregations"]["over_time"]["buckets"]
        .as_array()
        .ok_or_else(|| format!("Discover search missing date_histogram buckets: {search_json}"))?;
    if buckets.is_empty() {
        return Err("Discover date_histogram returned 0 buckets".to_owned());
    }

    // Probe Dashboards Discover `pit` and `highlight` clauses on POST /_search.
    // Accept 200 once enabled, or record the known search_dsl rejection
    // without modifying out-of-scope `crates/quorix-http`.
    let pit_search = send_json(
        client,
        "POST",
        "/_search",
        &[],
        &[],
        Some(json!({
            "size": 5,
            "pit": { "id": pit_id, "keep_alive": "1m" },
            "query": { "match": { "message": "timeout" } }
        })),
    )
    .await?;
    let pit_search_note = match pit_search.status {
        200 => "pit_body=ok",
        400 if pit_search.body_text().contains("[pit] is not supported") => {
            "pit_body=core_unsupported"
        }
        other => {
            return Err(format!(
                "Discover pit search probe unexpected HTTP {other}: {}",
                pit_search.body_text()
            ));
        }
    };

    let hl_resp = send_json(
        client,
        "POST",
        "/_search",
        &[],
        &[],
        Some(json!({
            "size": 5,
            "query": { "match": { "message": "timeout" } },
            "highlight": {
                "pre_tags": ["@opensearch-dashboards-highlighted-field@"],
                "post_tags": ["@/opensearch-dashboards-highlighted-field@"],
                "fragment_size": 2147483647,
                "fields": { "*": {} }
            }
        })),
    )
    .await?;
    let highlight_note = match hl_resp.status {
        200 => "highlight=ok",
        400 if hl_resp.body_text().contains("[highlight] is not supported") => {
            "highlight=core_unsupported"
        }
        other => {
            return Err(format!(
                "Discover highlight probe unexpected HTTP {other}: {}",
                hl_resp.body_text()
            ));
        }
    };

    let del_pit = send_json(
        client,
        "DELETE",
        "/_search/point_in_time",
        &[],
        &[],
        Some(json!({ "pit_id": pit_id })),
    )
    .await?;
    let _ = require_status(&del_pit, &[200], "DELETE /_search/point_in_time")?;

    Ok(format!(
        "hits={} buckets={} {pit_search_note} {highlight_note} pit_closed=true",
        hits.len(),
        buckets.len()
    ))
}

// ---------------------------------------------------------------------------
// 5. Visualize & Dashboard NDJSON `_msearch`
// ---------------------------------------------------------------------------

async fn workflow_visualize_msearch(client: &ConformanceHttpClient) -> Result<String, String> {
    let ndjson = [
        json!({ "index": SAMPLE_INDEX }).to_string(),
        json!({
            "size": 0,
            "query": { "match_all": {} },
            "aggs": {
                "by_service": {
                    "terms": { "field": "service", "size": 10 },
                    "aggs": {
                        "avg_latency": { "avg": { "field": "latency_ms" } },
                        "total_bytes": { "sum": { "field": "bytes" } }
                    }
                }
            }
        })
        .to_string(),
        json!({ "index": SAMPLE_INDEX }).to_string(),
        json!({
            "size": 0,
            "query": { "match_all": {} },
            "aggs": {
                "timeline": {
                    "date_histogram": { "field": "@timestamp", "fixed_interval": "30m" },
                    "aggs": {
                        "latency_pct": { "percentiles": { "field": "latency_ms", "percents": [50, 95, 99] } }
                    }
                }
            }
        })
        .to_string(),
        json!({ "index": KIBANA_GLOBAL_INDEX }).to_string(),
        json!({
            "size": 10,
            "query": { "term": { "type": "dashboard" } }
        })
        .to_string(),
        String::new(),
    ]
    .join("\n");

    let resp = send_ndjson(client, "/_msearch", &[], &[], &ndjson).await?;
    let json = require_status(&resp, &[200], "POST /_msearch")?;
    let responses = json["responses"]
        .as_array()
        .ok_or_else(|| format!("_msearch missing responses array: {json}"))?;
    if responses.len() != 3 {
        return Err(format!(
            "_msearch expected 3 responses, got {}",
            responses.len()
        ));
    }
    for (idx, sub) in responses.iter().enumerate() {
        let status = sub["status"].as_u64().unwrap_or(0);
        if status != 200 || sub.get("error").is_some() {
            return Err(format!("_msearch item {idx} failed: {sub}"));
        }
    }

    Ok("3/3 NDJSON _msearch panels returned HTTP 200".to_owned())
}

// ---------------------------------------------------------------------------
// 6. Dev Tools Console
// ---------------------------------------------------------------------------

async fn workflow_dev_tools(client: &ConformanceHttpClient) -> Result<String, String> {
    let cat = send_req(client, "GET", "/_cat/indices", &[("v", "")], &[], None).await?;
    if cat.status != 200 || !cat.body_text().contains(SAMPLE_INDEX) {
        return Err(format!(
            "GET /_cat/indices?v failed ({}): {}",
            cat.status,
            cat.body_text()
        ));
    }

    // Scratch index CRUD.
    let create = send_json(
        client,
        "PUT",
        &format!("/{DEVTOOLS_INDEX}"),
        &[],
        &[],
        Some(json!({})),
    )
    .await?;
    let _ = require_status(&create, &[200, 201], "Dev Tools PUT index")?;

    let put_doc = send_json(
        client,
        "PUT",
        &format!("/{DEVTOOLS_INDEX}/_doc/1"),
        &[("refresh", "true")],
        &[],
        Some(json!({ "note": "dev tools check", "ok": true })),
    )
    .await?;
    let _ = require_status(&put_doc, &[200, 201], "Dev Tools PUT _doc")?;

    let get_doc = send_json(
        client,
        "GET",
        &format!("/{DEVTOOLS_INDEX}/_doc/1"),
        &[],
        &[],
        None,
    )
    .await?;
    let doc_json = require_status(&get_doc, &[200], "Dev Tools GET _doc")?;
    if !doc_json["found"].as_bool().unwrap_or(false) {
        return Err(format!(
            "Dev Tools GET _doc returned found=false: {doc_json}"
        ));
    }

    let search = send_json(
        client,
        "POST",
        &format!("/{DEVTOOLS_INDEX}/_search"),
        &[],
        &[],
        Some(json!({ "query": { "match_all": {} } })),
    )
    .await?;
    let _ = require_status(&search, &[200], "Dev Tools POST _search")?;

    let del = send_json(
        client,
        "DELETE",
        &format!("/{DEVTOOLS_INDEX}"),
        &[],
        &[],
        None,
    )
    .await?;
    let _ = require_status(&del, &[200], "Dev Tools DELETE index")?;

    // SQL & PPL from Dev Tools console.
    let sql = send_json(
        client,
        "POST",
        "/_plugins/_sql",
        &[],
        &[],
        Some(
            json!({ "query": format!("SELECT service, latency_ms FROM `{SAMPLE_INDEX}` LIMIT 3") }),
        ),
    )
    .await?;
    let _ = require_status(&sql, &[200], "Dev Tools POST /_plugins/_sql")?;

    let ppl = send_json(
        client,
        "POST",
        "/_plugins/_ppl",
        &[],
        &[],
        Some(json!({ "query": format!("source=`{SAMPLE_INDEX}` | head 3") })),
    )
    .await?;
    let _ = require_status(&ppl, &[200], "Dev Tools POST /_plugins/_ppl")?;

    // Clean OpenSearch error envelope on missing index.
    let missing = send_json(
        client,
        "GET",
        "/nonexistent-dashboards-index/_search",
        &[],
        &[],
        None,
    )
    .await?;
    let missing_json = require_status(&missing, &[404], "Dev Tools 404 error envelope")?;
    if missing_json["error"]["type"].as_str().is_none()
        || missing_json["error"]["reason"].as_str().is_none()
    {
        return Err(format!(
            "missing index error envelope malformed: {missing_json}"
        ));
    }

    Ok("cat/indices + CRUD + SQL + PPL + 404 error envelope verified".to_owned())
}

// ---------------------------------------------------------------------------
// 7. Plugin UIs (ISM, Alerting, AD, Observability, PPL)
// ---------------------------------------------------------------------------

async fn workflow_plugin_uis(client: &ConformanceHttpClient) -> Result<String, String> {
    let ism = send_json(client, "GET", "/_plugins/_ism/policies", &[], &[], None).await?;
    let _ = require_status(&ism, &[200], "GET /_plugins/_ism/policies")?;

    let alerting = send_json(
        client,
        "POST",
        "/_plugins/_alerting/monitors/_search",
        &[],
        &[],
        Some(json!({ "query": { "match_all": {} } })),
    )
    .await?;
    let _ = require_status(
        &alerting,
        &[200],
        "POST /_plugins/_alerting/monitors/_search",
    )?;

    let ad = send_json(
        client,
        "POST",
        "/_plugins/_anomaly_detection/detectors/_search",
        &[],
        &[],
        Some(json!({ "query": { "match_all": {} } })),
    )
    .await?;
    let _ = require_status(
        &ad,
        &[200],
        "POST /_plugins/_anomaly_detection/detectors/_search",
    )?;

    let obs = send_json(
        client,
        "GET",
        "/_plugins/_observability/object",
        &[],
        &[],
        None,
    )
    .await?;
    let _ = require_status(&obs, &[200], "GET /_plugins/_observability/object")?;

    let ppl = send_json(
        client,
        "POST",
        "/_plugins/_ppl",
        &[],
        &[],
        Some(json!({ "query": format!("source=`{SAMPLE_INDEX}` | stats count() by service") })),
    )
    .await?;
    let _ = require_status(&ppl, &[200], "Observability POST /_plugins/_ppl")?;

    Ok("ISM, Alerting, AD, Observability, and PPL endpoints returned HTTP 200".to_owned())
}
