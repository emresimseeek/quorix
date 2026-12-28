//! All OpenSearch 3.10.1 Alerting REST operations exposed through [`PluginRouter`].

#![deny(unsafe_code)]

use std::sync::Arc;

use quorix_common::{BoxFuture, OpenSearchErrorEnvelope, QuorixError, SecurityContext};

use super::engine::{
    AlertState, AlertingEngine, MonitorPutResult, ResourceKind, ResourcePutResult,
};
use super::json::JsonValue;
use super::monitor::{Monitor, Workflow, parse_json_body};
use crate::router::{
    CommitGate, DirectCommit, OPENSEARCH_COMPAT_VERSION, PluginKind, PluginMetadata, PluginRequest,
    PluginResponse, PluginRoute, PluginRouter,
};

/// Exact `(METHOD, PATH)` table of all OpenSearch 3.10.1 Alerting endpoints, including
/// monitors, workflows, findings, alerts, destinations/email allowlists, and legacy
/// `/_opendistro/_alerting/*` aliases.
pub const ALERTING_API_OPERATIONS: &[(&str, &str)] = &[
    // Monitors
    ("POST", "/_plugins/_alerting/monitors"),
    ("PUT", "/_plugins/_alerting/monitors"),
    ("GET", "/_plugins/_alerting/monitors"),
    ("HEAD", "/_plugins/_alerting/monitors"),
    ("DELETE", "/_plugins/_alerting/monitors"),
    ("POST", "/_plugins/_alerting/monitors/{monitor_id}"),
    ("PUT", "/_plugins/_alerting/monitors/{monitor_id}"),
    ("GET", "/_plugins/_alerting/monitors/{monitor_id}"),
    ("HEAD", "/_plugins/_alerting/monitors/{monitor_id}"),
    ("DELETE", "/_plugins/_alerting/monitors/{monitor_id}"),
    ("GET", "/_plugins/_alerting/monitors/_search"),
    ("POST", "/_plugins/_alerting/monitors/_search"),
    ("POST", "/_plugins/_alerting/monitors/_execute/{monitor_id}"),
    ("POST", "/_plugins/_alerting/monitors/{monitor_id}/_execute"),
    (
        "POST",
        "/_plugins/_alerting/monitors/{monitor_id}/_acknowledge/alerts",
    ),
    ("GET", "/_plugins/_alerting/monitors/alerts"),
    // Findings
    ("GET", "/_plugins/_alerting/findings/_search"),
    ("POST", "/_plugins/_alerting/findings/_search"),
    // Workflows
    ("POST", "/_plugins/_alerting/workflows"),
    ("PUT", "/_plugins/_alerting/workflows"),
    ("GET", "/_plugins/_alerting/workflows"),
    ("HEAD", "/_plugins/_alerting/workflows"),
    ("DELETE", "/_plugins/_alerting/workflows"),
    ("POST", "/_plugins/_alerting/workflows/{workflow_id}"),
    ("PUT", "/_plugins/_alerting/workflows/{workflow_id}"),
    ("GET", "/_plugins/_alerting/workflows/{workflow_id}"),
    ("HEAD", "/_plugins/_alerting/workflows/{workflow_id}"),
    ("DELETE", "/_plugins/_alerting/workflows/{workflow_id}"),
    ("GET", "/_plugins/_alerting/workflows/_search"),
    ("POST", "/_plugins/_alerting/workflows/_search"),
    (
        "POST",
        "/_plugins/_alerting/workflows/_execute/{workflow_id}",
    ),
    (
        "POST",
        "/_plugins/_alerting/workflows/{workflow_id}/_execute",
    ),
    (
        "POST",
        "/_plugins/_alerting/workflows/{workflow_id}/_acknowledge/alerts",
    ),
    ("GET", "/_plugins/_alerting/workflows/alerts"),
    // Destinations
    ("GET", "/_plugins/_alerting/destinations"),
    ("POST", "/_plugins/_alerting/destinations"),
    ("PUT", "/_plugins/_alerting/destinations"),
    ("HEAD", "/_plugins/_alerting/destinations"),
    ("DELETE", "/_plugins/_alerting/destinations"),
    ("GET", "/_plugins/_alerting/destinations/{destination_id}"),
    ("POST", "/_plugins/_alerting/destinations/{destination_id}"),
    ("PUT", "/_plugins/_alerting/destinations/{destination_id}"),
    (
        "DELETE",
        "/_plugins/_alerting/destinations/{destination_id}",
    ),
    ("HEAD", "/_plugins/_alerting/destinations/{destination_id}"),
    ("GET", "/_plugins/_alerting/destinations/email_accounts"),
    ("POST", "/_plugins/_alerting/destinations/email_accounts"),
    ("PUT", "/_plugins/_alerting/destinations/email_accounts"),
    ("HEAD", "/_plugins/_alerting/destinations/email_accounts"),
    (
        "GET",
        "/_plugins/_alerting/destinations/email_accounts/{email_account_id}",
    ),
    (
        "PUT",
        "/_plugins/_alerting/destinations/email_accounts/{email_account_id}",
    ),
    (
        "DELETE",
        "/_plugins/_alerting/destinations/email_accounts/{email_account_id}",
    ),
    ("GET", "/_plugins/_alerting/destinations/email_groups"),
    ("POST", "/_plugins/_alerting/destinations/email_groups"),
    ("PUT", "/_plugins/_alerting/destinations/email_groups"),
    ("HEAD", "/_plugins/_alerting/destinations/email_groups"),
    (
        "GET",
        "/_plugins/_alerting/destinations/email_groups/{email_group_id}",
    ),
    (
        "PUT",
        "/_plugins/_alerting/destinations/email_groups/{email_group_id}",
    ),
    (
        "DELETE",
        "/_plugins/_alerting/destinations/email_groups/{email_group_id}",
    ),
    // Legacy OpenDistro aliases
    ("POST", "/_opendistro/_alerting/monitors"),
    ("PUT", "/_opendistro/_alerting/monitors"),
    ("GET", "/_opendistro/_alerting/monitors"),
    ("GET", "/_opendistro/_alerting/monitors/{monitor_id}"),
    ("PUT", "/_opendistro/_alerting/monitors/{monitor_id}"),
    ("DELETE", "/_opendistro/_alerting/monitors/{monitor_id}"),
    ("GET", "/_opendistro/_alerting/monitors/_search"),
    ("POST", "/_opendistro/_alerting/monitors/_search"),
    (
        "POST",
        "/_opendistro/_alerting/monitors/_execute/{monitor_id}",
    ),
    (
        "POST",
        "/_opendistro/_alerting/monitors/{monitor_id}/_execute",
    ),
    (
        "POST",
        "/_opendistro/_alerting/monitors/{monitor_id}/_acknowledge/alerts",
    ),
    ("GET", "/_opendistro/_alerting/monitors/alerts"),
    ("POST", "/_opendistro/_alerting/workflows"),
    ("PUT", "/_opendistro/_alerting/workflows/{workflow_id}"),
    ("GET", "/_opendistro/_alerting/workflows/{workflow_id}"),
    ("DELETE", "/_opendistro/_alerting/workflows/{workflow_id}"),
    (
        "POST",
        "/_opendistro/_alerting/workflows/{workflow_id}/_execute",
    ),
    (
        "POST",
        "/_opendistro/_alerting/workflows/{workflow_id}/_acknowledge/alerts",
    ),
    ("GET", "/_opendistro/_alerting/workflows/alerts"),
    ("GET", "/_opendistro/_alerting/findings/_search"),
    ("GET", "/_opendistro/_alerting/destinations"),
    ("POST", "/_opendistro/_alerting/destinations"),
    (
        "PUT",
        "/_opendistro/_alerting/destinations/{destination_id}",
    ),
    (
        "GET",
        "/_opendistro/_alerting/destinations/{destination_id}",
    ),
    (
        "DELETE",
        "/_opendistro/_alerting/destinations/{destination_id}",
    ),
    ("GET", "/_opendistro/_alerting/destinations/email_accounts"),
    ("POST", "/_opendistro/_alerting/destinations/email_accounts"),
    ("GET", "/_opendistro/_alerting/destinations/email_groups"),
    ("POST", "/_opendistro/_alerting/destinations/email_groups"),
];

fn operation_id(method: &str, path: &str) -> String {
    let mut normalized = String::with_capacity(path.len());
    for ch in path.chars() {
        match ch {
            '{' | '}' => {}
            '/' => normalized.push('.'),
            other => normalized.push(other),
        }
    }
    let trimmed = normalized.trim_matches('.');
    format!("alerting.{}.{}", method.to_ascii_lowercase(), trimmed)
}

/// Compiled-in Alerting [`PluginRouter`] implementation.
pub struct AlertingPluginRouter {
    engine: Arc<AlertingEngine>,
    commit: std::sync::OnceLock<Arc<dyn CommitGate>>,
}

impl std::fmt::Debug for AlertingPluginRouter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AlertingPluginRouter")
            .field("routes", &ALERTING_API_OPERATIONS.len())
            .field("engine", &self.engine)
            .finish()
    }
}

impl Default for AlertingPluginRouter {
    fn default() -> Self {
        Self::new(AlertingEngine::in_memory_default())
    }
}

impl AlertingPluginRouter {
    /// Creates an alerting router backed by `engine`.
    #[must_use]
    pub fn new(engine: Arc<AlertingEngine>) -> Self {
        Self {
            engine,
            commit: std::sync::OnceLock::new(),
        }
    }

    /// Installs the [`CommitGate`] used by ungated `_execute` handlers.
    pub fn set_commit_gate(&self, gate: Arc<dyn CommitGate>) {
        let _ = self.commit.set(gate);
    }

    /// Returns the underlying alerting engine.
    #[must_use]
    pub fn engine(&self) -> Arc<AlertingEngine> {
        Arc::clone(&self.engine)
    }
}

impl PluginRouter for AlertingPluginRouter {
    fn metadata(&self) -> PluginMetadata {
        PluginMetadata {
            name: "alerting".to_owned(),
            component: "opensearch-alerting".to_owned(),
            version: OPENSEARCH_COMPAT_VERSION.to_owned(),
            description: "OpenSearch Alerting plugin".to_owned(),
            kind: PluginKind::CompiledIn,
            feature_flag: Some("plugin-alerting".to_owned()),
            namespaces: vec![
                "/_plugins/_alerting".to_owned(),
                "/_opendistro/_alerting".to_owned(),
            ],
            classname: "org.opensearch.alerting.AlertingPlugin".to_owned(),
            extended_plugins: Vec::new(),
            has_native_controller: false,
        }
    }

    fn routes(&self) -> Vec<PluginRoute> {
        ALERTING_API_OPERATIONS
            .iter()
            .map(|(method, path)| PluginRoute::new(*method, *path, operation_id(method, path)))
            .collect()
    }

    fn mutates_request(&self, req: &PluginRequest) -> bool {
        let method = req.method.to_ascii_uppercase();
        if matches!(method.as_str(), "GET" | "HEAD" | "OPTIONS") {
            return false;
        }
        !matches!(
            parse_operation(&method, &req.path, &req.path_params),
            Ok(AlertingOp::SearchMonitors
                | AlertingOp::SearchFindings
                | AlertingOp::SearchWorkflows
                | AlertingOp::DryRunMonitor(_)
                | AlertingOp::ExecuteInline
                | AlertingOp::ExecuteMonitor(_)
                | AlertingOp::DryRunWorkflow(_)
                | AlertingOp::ExecuteWorkflow(_))
        )
    }

    fn handle<'a>(
        &'a self,
        req: PluginRequest,
        sec: &'a SecurityContext,
    ) -> BoxFuture<'a, Result<PluginResponse, QuorixError>> {
        Box::pin(async move {
            let method = req.method.to_ascii_uppercase();
            if method == "POST"
                && let Ok(op) = parse_operation(&method, &req.path, &req.path_params)
                && matches!(
                    op,
                    AlertingOp::ExecuteMonitor(_) | AlertingOp::ExecuteWorkflow(_)
                )
            {
                if let Err(reason) = authorize(sec) {
                    return Ok(error_response(403, "security_exception", &reason));
                }
                let (id, workflow) = match &op {
                    AlertingOp::ExecuteMonitor(id) => (id.clone(), false),
                    AlertingOp::ExecuteWorkflow(id) => (id.clone(), true),
                    _ => unreachable!(),
                };
                let Some(lock) = self.engine.try_run_lock(&id, workflow) else {
                    let kind = if workflow { "workflow" } else { "monitor" };
                    return Ok(error_response(
                        404,
                        "resource_not_found_exception",
                        &format!("{kind} [{id}] not found"),
                    ));
                };
                // Move the owned guard into the blocking closure so cancelling the HTTP future
                // never releases the lock while execution is still in flight.
                let run_guard = Arc::clone(&lock).lock_owned().await;
                let engine = Arc::clone(&self.engine);
                let gate = self.commit.get().cloned();
                let sec = sec.clone();
                let work = move || {
                    let resp = execute_live(&engine, &id, workflow, &req, &sec, gate.as_deref());
                    drop(run_guard);
                    engine.release_run_lock(&id, workflow, lock);
                    resp
                };
                let resp =
                    match tokio::runtime::Handle::try_current() {
                        Ok(handle) => handle.spawn_blocking(work).await.map_err(|err| {
                            QuorixError::Internal {
                                reason: format!("alerting execute task failed: {err}"),
                                caused_by: None,
                            }
                        })?,
                        Err(_) => work(),
                    };
                return Ok(resp);
            }
            Ok(self.dispatch_request(req, sec))
        })
    }

    fn export_state(&self) -> Option<String> {
        Some(self.engine.export_state())
    }

    fn import_state(&self, state: &str) -> Result<(), QuorixError> {
        self.engine
            .import_state(state)
            .map_err(|reason| QuorixError::IllegalArgument { reason })
    }

    fn post_restore_hook<'a>(
        &'a self,
        index_name: &'a str,
    ) -> BoxFuture<'a, Result<(), QuorixError>> {
        let _ = self.engine.post_restore_reactivate(index_name);
        Box::pin(async { Ok(()) })
    }
}

#[derive(Debug, Clone)]
enum AlertingOp {
    ListMonitors,
    HeadMonitors,
    DeleteAllMonitors,
    PutMonitor(Option<String>),
    GetMonitor(String),
    HeadMonitor(String),
    DeleteMonitor(String),
    SearchMonitors,
    DryRunMonitor(String),
    ExecuteInline,
    ExecuteMonitor(String),
    AcknowledgeMonitorAlerts(String),
    ListMonitorAlerts,
    SearchFindings,
    ListWorkflows,
    HeadWorkflows,
    DeleteAllWorkflows,
    PutWorkflow(Option<String>),
    GetWorkflow(String),
    HeadWorkflow(String),
    DeleteWorkflow(String),
    SearchWorkflows,
    DryRunWorkflow(String),
    ExecuteWorkflow(String),
    AcknowledgeWorkflowAlerts(String),
    ListWorkflowAlerts,
    ListResources(ResourceKind),
    HeadResources(ResourceKind),
    DeleteAllResources(ResourceKind),
    PutResource(ResourceKind, Option<String>),
    GetResource(ResourceKind, String),
    HeadResource(ResourceKind, String),
    DeleteResource(ResourceKind, String),
}

impl AlertingPluginRouter {
    fn dispatch_request(&self, req: PluginRequest, sec: &SecurityContext) -> PluginResponse {
        let method = req.method.to_ascii_uppercase();
        if let Err(reason) = authorize(sec) {
            return error_response(403, "security_exception", &reason);
        }
        let path = req.path.trim_end_matches('/').to_owned();
        let op = match parse_operation(&method, &path, &req.path_params) {
            Ok(op) => op,
            Err(response) => return response,
        };
        match op {
            AlertingOp::ListMonitors => self.handle_list_monitors(),
            AlertingOp::HeadMonitors => {
                if self.engine.list_monitors().is_empty() {
                    PluginResponse::json(404, Vec::new())
                } else {
                    PluginResponse::json(200, Vec::new())
                }
            }
            AlertingOp::DeleteAllMonitors => {
                if let Err(reason) = require_admin(sec) {
                    return error_response(403, "security_exception", &reason);
                }
                let deleted = self.engine.delete_all_monitors();
                let mut obj = JsonValue::object();
                obj.insert("acknowledged", JsonValue::Bool(true));
                obj.insert("deleted", JsonValue::u64(deleted as u64));
                json_response(200, &obj)
            }
            AlertingOp::PutMonitor(id) => self.handle_put_monitor(id.as_deref(), &req, sec),
            AlertingOp::GetMonitor(id) => self.handle_get_monitor(&id),
            AlertingOp::HeadMonitor(id) => {
                if self.engine.get_monitor(&id).is_some() {
                    PluginResponse::json(200, Vec::new())
                } else {
                    PluginResponse::json(404, Vec::new())
                }
            }
            AlertingOp::DeleteMonitor(id) => self.handle_delete_monitor(&id, &req, sec),
            AlertingOp::SearchMonitors => self.handle_search_monitors(&req),
            AlertingOp::DryRunMonitor(id) => self.handle_dry_run_monitor(&id, &req, sec),
            AlertingOp::ExecuteInline => self.handle_execute_inline(&req, sec),
            AlertingOp::ExecuteMonitor(id) => execute_live(
                &self.engine,
                &id,
                false,
                &req,
                sec,
                self.commit.get().map(Arc::as_ref),
            ),
            AlertingOp::AcknowledgeMonitorAlerts(id) => {
                self.handle_acknowledge_alerts(Some(&id), None, &req)
            }
            AlertingOp::ListMonitorAlerts => self.handle_list_monitor_alerts(&req),
            AlertingOp::SearchFindings => self.handle_search_findings(&req),
            AlertingOp::ListWorkflows => self.handle_list_workflows(),
            AlertingOp::HeadWorkflows => {
                if self.engine.list_workflows().is_empty() {
                    PluginResponse::json(404, Vec::new())
                } else {
                    PluginResponse::json(200, Vec::new())
                }
            }
            AlertingOp::DeleteAllWorkflows => {
                if let Err(reason) = require_admin(sec) {
                    return error_response(403, "security_exception", &reason);
                }
                let deleted = self.engine.delete_all_workflows();
                let mut obj = JsonValue::object();
                obj.insert("acknowledged", JsonValue::Bool(true));
                obj.insert("deleted", JsonValue::u64(deleted as u64));
                json_response(200, &obj)
            }
            AlertingOp::PutWorkflow(id) => self.handle_put_workflow(id.as_deref(), &req, sec),
            AlertingOp::GetWorkflow(id) => self.handle_get_workflow(&id),
            AlertingOp::HeadWorkflow(id) => {
                if self.engine.get_workflow(&id).is_some() {
                    PluginResponse::json(200, Vec::new())
                } else {
                    PluginResponse::json(404, Vec::new())
                }
            }
            AlertingOp::DeleteWorkflow(id) => self.handle_delete_workflow(&id, &req, sec),
            AlertingOp::SearchWorkflows => self.handle_search_workflows(&req),
            AlertingOp::DryRunWorkflow(id) => self.handle_dry_run_workflow(&id),
            AlertingOp::ExecuteWorkflow(id) => execute_live(
                &self.engine,
                &id,
                true,
                &req,
                sec,
                self.commit.get().map(Arc::as_ref),
            ),
            AlertingOp::AcknowledgeWorkflowAlerts(id) => {
                self.handle_acknowledge_alerts(None, Some(&id), &req)
            }
            AlertingOp::ListWorkflowAlerts => self.handle_list_workflow_alerts(&req),
            AlertingOp::ListResources(kind) => self.handle_list_resources(kind),
            AlertingOp::HeadResources(kind) => {
                if self.engine.list_resources(kind).is_empty() {
                    PluginResponse::json(404, Vec::new())
                } else {
                    PluginResponse::json(200, Vec::new())
                }
            }
            AlertingOp::DeleteAllResources(kind) => {
                if let Err(reason) = require_admin(sec) {
                    return error_response(403, "security_exception", &reason);
                }
                let mut deleted = 0usize;
                for resource in self.engine.list_resources(kind) {
                    if self
                        .engine
                        .delete_resource(kind, &resource.id, None, None)
                        .is_ok()
                    {
                        deleted += 1;
                    }
                }
                let mut obj = JsonValue::object();
                obj.insert("acknowledged", JsonValue::Bool(true));
                obj.insert("deleted", JsonValue::u64(deleted as u64));
                json_response(200, &obj)
            }
            AlertingOp::PutResource(kind, id) => {
                self.handle_put_resource(kind, id.as_deref(), &req)
            }
            AlertingOp::GetResource(kind, id) => self.handle_get_resource(kind, &id),
            AlertingOp::HeadResource(kind, id) => {
                if self.engine.get_resource(kind, &id).is_some() {
                    PluginResponse::json(200, Vec::new())
                } else {
                    PluginResponse::json(404, Vec::new())
                }
            }
            AlertingOp::DeleteResource(kind, id) => self.handle_delete_resource(kind, &id, &req),
        }
    }

    fn handle_put_monitor(
        &self,
        id_hint: Option<&str>,
        req: &PluginRequest,
        sec: &SecurityContext,
    ) -> PluginResponse {
        let body = match parse_json_body(&req.body) {
            Ok(value) => value,
            Err(reason) => return error_response(400, "parsing_exception", &reason),
        };
        let now = self.engine.clock_now_ms();
        let monitor = match Monitor::from_request(id_hint, &body, sec, now) {
            Ok(monitor) => monitor,
            Err(reason) => return error_response(400, "parsing_exception", &reason),
        };
        let existing_id = id_hint.map(str::to_owned).or_else(|| {
            if monitor.id.trim().is_empty() {
                None
            } else {
                Some(monitor.id.clone())
            }
        });
        if let Some(existing_id) = &existing_id
            && let Some(existing) = self.engine.get_monitor(existing_id)
            && let Err(reason) = ensure_owner(sec, &existing.creator.principal.username)
        {
            return error_response(403, "security_exception", &reason);
        }
        let if_seq_no = match optional_query_u64(req, "if_seq_no") {
            Ok(value) => value,
            Err(reason) => return error_response(400, "illegal_argument_exception", &reason),
        };
        let if_primary_term = match optional_query_u64(req, "if_primary_term") {
            Ok(value) => value,
            Err(reason) => return error_response(400, "illegal_argument_exception", &reason),
        };
        match self
            .engine
            .put_monitor(id_hint, monitor, if_seq_no, if_primary_term)
        {
            Ok(result) => monitor_put_response(result),
            Err(err) => quorix_error(&err),
        }
    }

    fn handle_get_monitor(&self, id: &str) -> PluginResponse {
        match self.engine.get_monitor(id) {
            Some(monitor) => {
                let mut body = JsonValue::object();
                body.insert("_id", JsonValue::string(&monitor.id));
                body.insert("_version", JsonValue::u64(monitor.seq_no + 1));
                body.insert("_seq_no", JsonValue::u64(monitor.seq_no));
                body.insert("_primary_term", JsonValue::u64(monitor.primary_term));
                if monitor.real.is_none() {
                    body.insert("_source", monitor.to_json());
                }
                body.insert("monitor", monitor.to_json());
                json_response(200, &body)
            }
            None => error_response(
                404,
                "resource_not_found_exception",
                &format!("monitor [{id}] not found"),
            ),
        }
    }

    fn handle_delete_monitor(
        &self,
        id: &str,
        req: &PluginRequest,
        sec: &SecurityContext,
    ) -> PluginResponse {
        let Some(existing) = self.engine.get_monitor(id) else {
            return error_response(
                404,
                "resource_not_found_exception",
                &format!("monitor [{id}] not found"),
            );
        };
        if let Err(reason) = ensure_owner(sec, &existing.creator.principal.username) {
            return error_response(403, "security_exception", &reason);
        }
        let if_seq_no = match optional_query_u64(req, "if_seq_no") {
            Ok(value) => value,
            Err(reason) => return error_response(400, "illegal_argument_exception", &reason),
        };
        let if_primary_term = match optional_query_u64(req, "if_primary_term") {
            Ok(value) => value,
            Err(reason) => return error_response(400, "illegal_argument_exception", &reason),
        };
        match self.engine.delete_monitor(id, if_seq_no, if_primary_term) {
            Ok(monitor) => {
                let mut body = JsonValue::object();
                body.insert("_id", JsonValue::string(&monitor.id));
                body.insert("_version", JsonValue::u64(monitor.seq_no + 1));
                body.insert("_seq_no", JsonValue::u64(monitor.seq_no));
                body.insert("_primary_term", JsonValue::u64(monitor.primary_term));
                body.insert("result", JsonValue::string("deleted"));
                json_response(200, &body)
            }
            Err(err) => quorix_error(&err),
        }
    }

    fn handle_list_monitors(&self) -> PluginResponse {
        let monitors = self.engine.list_monitors();
        let mut body = JsonValue::object();
        body.insert(
            "monitors",
            JsonValue::Array(monitors.iter().map(Monitor::to_json).collect()),
        );
        body.insert("total_monitors", JsonValue::u64(monitors.len() as u64));
        json_response(200, &body)
    }

    fn handle_search_monitors(&self, req: &PluginRequest) -> PluginResponse {
        let body = match parse_json_body(&req.body) {
            Ok(value) => value,
            Err(reason) => return error_response(400, "parsing_exception", &reason),
        };
        let monitors = self.engine.search_monitors(&body);
        let hits: Vec<JsonValue> = monitors
            .iter()
            .map(|monitor| {
                let source = if monitor.real.is_some() {
                    monitor.to_json()
                } else {
                    let mut source = JsonValue::object();
                    source.insert("type", JsonValue::string(monitor.monitor_type.as_str()));
                    source.insert("name", JsonValue::string(&monitor.name));
                    source.insert("monitor", monitor.to_json());
                    source
                };
                let mut hit = JsonValue::object();
                hit.insert("_index", JsonValue::string(".opendistro-alerting-config"));
                hit.insert("_id", JsonValue::string(&monitor.id));
                hit.insert("_version", JsonValue::u64(monitor.seq_no + 1));
                hit.insert("_seq_no", JsonValue::u64(monitor.seq_no));
                hit.insert("_primary_term", JsonValue::u64(monitor.primary_term));
                hit.insert("_score", JsonValue::Number(1.0));
                hit.insert("_source", source);
                hit
            })
            .collect();
        json_response(200, &hits_response(hits))
    }

    fn handle_dry_run_monitor(
        &self,
        id: &str,
        req: &PluginRequest,
        sec: &SecurityContext,
    ) -> PluginResponse {
        if let Some(report) = self.engine.dry_run_monitor(id) {
            return json_response(200, &report.to_json());
        }
        if !req.body.is_empty() {
            let body = match parse_json_body(&req.body) {
                Ok(value) => value,
                Err(reason) => return error_response(400, "parsing_exception", &reason),
            };
            let now = self.engine.clock_now_ms();
            match Monitor::from_request(Some(id), &body, sec, now) {
                Ok(monitor) => {
                    let report = self.engine.dry_run_monitor_definition(&monitor);
                    return json_response(200, &report.to_json());
                }
                Err(reason) => return error_response(400, "parsing_exception", &reason),
            }
        }
        error_response(
            404,
            "resource_not_found_exception",
            &format!("monitor [{id}] not found"),
        )
    }

    /// `POST /monitors/_execute`: runs the monitor in the body once without storing it.
    fn handle_execute_inline(&self, req: &PluginRequest, sec: &SecurityContext) -> PluginResponse {
        let body = match parse_json_body(&req.body) {
            Ok(value) => value,
            Err(reason) => return error_response(400, "parsing_exception", &reason),
        };
        if body
            .as_object()
            .is_none_or(|members| !members.contains_key("name"))
        {
            return alerting_error("Monitor name is null");
        }
        let now = self.engine.clock_now_ms();
        let monitor = match Monitor::from_request(None, &body, sec, now) {
            Ok(monitor) => monitor,
            Err(reason) => return error_response(400, "parsing_exception", &reason),
        };
        json_response(200, &self.engine.dry_run_inline_json(&monitor))
    }

    fn handle_acknowledge_alerts(
        &self,
        monitor_id: Option<&str>,
        workflow_id: Option<&str>,
        req: &PluginRequest,
    ) -> PluginResponse {
        let body = match parse_json_body(&req.body) {
            Ok(value) => value,
            Err(reason) => return error_response(400, "parsing_exception", &reason),
        };
        let alert_ids = parse_alert_ids(&body);
        let known = self.engine.list_all_alerts();
        let acknowledged =
            self.engine
                .acknowledge_alerts(monitor_id, workflow_id, alert_ids.as_deref());
        let mut obj = JsonValue::object();
        let requested = alert_ids.clone().unwrap_or_default();
        let ids = |alerts: &[super::engine::Alert]| -> JsonValue {
            JsonValue::Array(
                alerts
                    .iter()
                    .map(|alert| JsonValue::string(&alert.id))
                    .collect(),
            )
        };
        obj.insert("success", ids(&acknowledged));
        let failed: Vec<JsonValue> = requested
            .iter()
            .filter(|id| {
                known.iter().any(|alert| &alert.id == *id)
                    && !acknowledged.iter().any(|alert| &alert.id == *id)
            })
            .map(JsonValue::string)
            .collect();
        let missing: Vec<JsonValue> = requested
            .iter()
            .filter(|id| !known.iter().any(|alert| &alert.id == *id))
            .map(JsonValue::string)
            .collect();
        obj.insert("failed", JsonValue::Array(failed));
        if !missing.is_empty() {
            obj.insert("missing", JsonValue::Array(missing));
        }
        obj.insert("acknowledged", JsonValue::Bool(true));
        obj.insert(
            "alerts",
            JsonValue::Array(
                acknowledged
                    .iter()
                    .map(super::engine::Alert::to_json)
                    .collect(),
            ),
        );
        obj.insert("total", JsonValue::u64(acknowledged.len() as u64));
        json_response(200, &obj)
    }

    fn handle_list_monitor_alerts(&self, req: &PluginRequest) -> PluginResponse {
        let monitor_id = req.query.get("monitor_id").map(String::as_str);
        let state = match req
            .query
            .get("state")
            .filter(|raw| !raw.eq_ignore_ascii_case("ALL"))
        {
            Some(raw) => match AlertState::parse(raw) {
                Some(state) => Some(state),
                None => {
                    return error_response(
                        400,
                        "illegal_argument_exception",
                        &format!("unknown alert state [{raw}]"),
                    );
                }
            },
            None => None,
        };
        let alerts = self.engine.list_monitor_alerts(monitor_id, state);
        alerts_response(&alerts, req)
    }

    fn handle_list_workflow_alerts(&self, req: &PluginRequest) -> PluginResponse {
        let workflow_id = req.query.get("workflow_id").map(String::as_str);
        let state = match req
            .query
            .get("state")
            .filter(|raw| !raw.eq_ignore_ascii_case("ALL"))
        {
            Some(raw) => match AlertState::parse(raw) {
                Some(state) => Some(state),
                None => {
                    return error_response(
                        400,
                        "illegal_argument_exception",
                        &format!("unknown alert state [{raw}]"),
                    );
                }
            },
            None => None,
        };
        let alerts = self.engine.list_workflow_alerts(workflow_id, state);
        alerts_response(&alerts, req)
    }

    fn handle_search_findings(&self, req: &PluginRequest) -> PluginResponse {
        let body = match parse_json_body(&req.body) {
            Ok(value) => value,
            Err(reason) => return error_response(400, "parsing_exception", &reason),
        };
        let monitor_id = body
            .get_str("monitor_id")
            .or_else(|| req.query.get("monitor_id").map(String::as_str))
            .or_else(|| {
                body.get("query")
                    .and_then(|q| q.get("term"))
                    .and_then(|t| t.get_str("monitor_id"))
            });
        if req.body.is_empty() {
            let monitor_id = req
                .query
                .get("monitorId")
                .map(String::as_str)
                .or(monitor_id);
            let finding_id = req.query.get("findingId").map(String::as_str);
            let mut findings = self.engine.list_findings(monitor_id);
            findings.retain(|finding| finding_id.is_none_or(|id| finding.id == id));
            let total = findings.len();
            let start = req
                .query
                .get("startIndex")
                .and_then(|value| value.parse::<usize>().ok())
                .unwrap_or(0);
            let size = req
                .query
                .get("size")
                .and_then(|value| value.parse::<usize>().ok())
                .unwrap_or(20)
                .min(10_000);
            let items: Vec<JsonValue> = findings
                .iter()
                .rev()
                .skip(start)
                .take(size)
                .map(|finding| finding.to_real_json())
                .collect();
            let mut body = JsonValue::object();
            body.insert("total_findings", JsonValue::u64(total as u64));
            body.insert("findings", JsonValue::Array(items));
            return json_response(200, &body);
        }
        let findings = self.engine.list_findings(monitor_id);
        let hits: Vec<JsonValue> = findings
            .iter()
            .map(|finding| {
                let mut hit = JsonValue::object();
                hit.insert("_index", JsonValue::string(".opendistro-alerting-findings"));
                hit.insert("_id", JsonValue::string(&finding.id));
                hit.insert("_score", JsonValue::Number(1.0));
                hit.insert("_source", finding.to_json());
                hit
            })
            .collect();
        json_response(200, &hits_response(hits))
    }

    fn handle_put_workflow(
        &self,
        id_hint: Option<&str>,
        req: &PluginRequest,
        sec: &SecurityContext,
    ) -> PluginResponse {
        let body = match parse_json_body(&req.body) {
            Ok(value) => value,
            Err(reason) => return error_response(400, "parsing_exception", &reason),
        };
        let now = self.engine.clock_now_ms();
        let workflow = match Workflow::from_request(id_hint, &body, sec, now) {
            Ok(workflow) => workflow,
            Err(reason) => return error_response(400, "parsing_exception", &reason),
        };
        if let Some(existing_id) = id_hint
            && let Some(existing) = self.engine.get_workflow(existing_id)
            && let Err(reason) = ensure_owner(sec, &existing.creator.principal.username)
        {
            return error_response(403, "security_exception", &reason);
        }
        let if_seq_no = match optional_query_u64(req, "if_seq_no") {
            Ok(value) => value,
            Err(reason) => return error_response(400, "illegal_argument_exception", &reason),
        };
        let if_primary_term = match optional_query_u64(req, "if_primary_term") {
            Ok(value) => value,
            Err(reason) => return error_response(400, "illegal_argument_exception", &reason),
        };
        match self
            .engine
            .put_workflow(id_hint, workflow, if_seq_no, if_primary_term)
        {
            Ok(result) => {
                let status = if result.created { 201 } else { 200 };
                let mut obj = JsonValue::object();
                obj.insert("_id", JsonValue::string(&result.workflow.id));
                obj.insert("_version", JsonValue::u64(result.workflow.seq_no + 1));
                obj.insert("_seq_no", JsonValue::u64(result.workflow.seq_no));
                obj.insert(
                    "_primary_term",
                    JsonValue::u64(result.workflow.primary_term),
                );
                obj.insert("workflow", result.workflow.to_json());
                json_response(status, &obj)
            }
            Err(err) => quorix_error(&err),
        }
    }

    fn handle_get_workflow(&self, id: &str) -> PluginResponse {
        match self.engine.get_workflow(id) {
            Some(workflow) => {
                let mut body = JsonValue::object();
                body.insert("_id", JsonValue::string(&workflow.id));
                body.insert("_version", JsonValue::u64(workflow.seq_no + 1));
                body.insert("_seq_no", JsonValue::u64(workflow.seq_no));
                body.insert("_primary_term", JsonValue::u64(workflow.primary_term));
                body.insert("_source", workflow.to_json());
                body.insert("workflow", workflow.to_json());
                json_response(200, &body)
            }
            None => error_response(
                404,
                "resource_not_found_exception",
                &format!("workflow [{id}] not found"),
            ),
        }
    }

    fn handle_delete_workflow(
        &self,
        id: &str,
        req: &PluginRequest,
        sec: &SecurityContext,
    ) -> PluginResponse {
        let Some(existing) = self.engine.get_workflow(id) else {
            return error_response(
                404,
                "resource_not_found_exception",
                &format!("workflow [{id}] not found"),
            );
        };
        if let Err(reason) = ensure_owner(sec, &existing.creator.principal.username) {
            return error_response(403, "security_exception", &reason);
        }
        let if_seq_no = match optional_query_u64(req, "if_seq_no") {
            Ok(value) => value,
            Err(reason) => return error_response(400, "illegal_argument_exception", &reason),
        };
        let if_primary_term = match optional_query_u64(req, "if_primary_term") {
            Ok(value) => value,
            Err(reason) => return error_response(400, "illegal_argument_exception", &reason),
        };
        match self.engine.delete_workflow(id, if_seq_no, if_primary_term) {
            Ok(workflow) => {
                let mut body = JsonValue::object();
                body.insert("_id", JsonValue::string(&workflow.id));
                body.insert("_version", JsonValue::u64(workflow.seq_no + 1));
                body.insert("_seq_no", JsonValue::u64(workflow.seq_no));
                body.insert("_primary_term", JsonValue::u64(workflow.primary_term));
                body.insert("result", JsonValue::string("deleted"));
                json_response(200, &body)
            }
            Err(err) => quorix_error(&err),
        }
    }

    fn handle_list_workflows(&self) -> PluginResponse {
        let workflows = self.engine.list_workflows();
        let mut body = JsonValue::object();
        body.insert(
            "workflows",
            JsonValue::Array(workflows.iter().map(Workflow::to_json).collect()),
        );
        body.insert("total_workflows", JsonValue::u64(workflows.len() as u64));
        json_response(200, &body)
    }

    fn handle_search_workflows(&self, req: &PluginRequest) -> PluginResponse {
        let body = match parse_json_body(&req.body) {
            Ok(value) => value,
            Err(reason) => return error_response(400, "parsing_exception", &reason),
        };
        let workflows = self.engine.search_workflows(&body);
        let hits: Vec<JsonValue> = workflows
            .iter()
            .map(|workflow| {
                let mut source = JsonValue::object();
                source.insert("name", JsonValue::string(&workflow.name));
                source.insert("workflow", workflow.to_json());
                let mut hit = JsonValue::object();
                hit.insert("_index", JsonValue::string(".opendistro-alerting-config"));
                hit.insert("_id", JsonValue::string(&workflow.id));
                hit.insert("_score", JsonValue::Number(1.0));
                hit.insert("_source", source);
                hit
            })
            .collect();
        json_response(200, &hits_response(hits))
    }

    fn handle_dry_run_workflow(&self, id: &str) -> PluginResponse {
        match self.engine.dry_run_workflow(id) {
            Some(report) => json_response(200, &report.to_json()),
            None => error_response(
                404,
                "resource_not_found_exception",
                &format!("workflow [{id}] not found"),
            ),
        }
    }

    fn handle_put_resource(
        &self,
        kind: ResourceKind,
        id_hint: Option<&str>,
        req: &PluginRequest,
    ) -> PluginResponse {
        let body = match parse_json_body(&req.body) {
            Ok(value) => value,
            Err(reason) => return error_response(400, "parsing_exception", &reason),
        };
        if body.as_object().is_none() {
            return error_response(
                400,
                "parsing_exception",
                "resource payload must be a JSON object",
            );
        }
        let if_seq_no = match optional_query_u64(req, "if_seq_no") {
            Ok(value) => value,
            Err(reason) => return error_response(400, "illegal_argument_exception", &reason),
        };
        let if_primary_term = match optional_query_u64(req, "if_primary_term") {
            Ok(value) => value,
            Err(reason) => return error_response(400, "illegal_argument_exception", &reason),
        };
        match self
            .engine
            .put_resource(kind, id_hint, body, if_seq_no, if_primary_term)
        {
            Ok(result) => resource_put_response(kind, result),
            Err(err) => quorix_error(&err),
        }
    }

    fn handle_get_resource(&self, kind: ResourceKind, id: &str) -> PluginResponse {
        match self.engine.get_resource(kind, id) {
            Some(resource) => json_response(200, &resource.to_envelope_json(kind.body_key())),
            None => error_response(
                404,
                "resource_not_found_exception",
                &format!("{} [{id}] not found", kind.body_key()),
            ),
        }
    }

    fn handle_delete_resource(
        &self,
        kind: ResourceKind,
        id: &str,
        req: &PluginRequest,
    ) -> PluginResponse {
        let if_seq_no = match optional_query_u64(req, "if_seq_no") {
            Ok(value) => value,
            Err(reason) => return error_response(400, "illegal_argument_exception", &reason),
        };
        let if_primary_term = match optional_query_u64(req, "if_primary_term") {
            Ok(value) => value,
            Err(reason) => return error_response(400, "illegal_argument_exception", &reason),
        };
        match self
            .engine
            .delete_resource(kind, id, if_seq_no, if_primary_term)
        {
            Ok(resource) => {
                let mut body = JsonValue::object();
                body.insert("_id", JsonValue::string(&resource.id));
                body.insert("result", JsonValue::string("deleted"));
                json_response(200, &body)
            }
            Err(err) => quorix_error(&err),
        }
    }

    fn handle_list_resources(&self, kind: ResourceKind) -> PluginResponse {
        let resources = self.engine.list_resources(kind);
        let key = match kind {
            ResourceKind::Destination => "destinations",
            ResourceKind::EmailAccount => "email_accounts",
            ResourceKind::EmailGroup => "email_groups",
        };
        let mut body = JsonValue::object();
        body.insert(
            key,
            JsonValue::Array(
                resources
                    .iter()
                    .map(|resource| resource.to_envelope_json(kind.body_key()))
                    .collect(),
            ),
        );
        body.insert("total", JsonValue::u64(resources.len() as u64));
        json_response(200, &body)
    }
}

fn monitor_put_response(result: MonitorPutResult) -> PluginResponse {
    let status = if result.created { 201 } else { 200 };
    let monitor = &result.monitor;
    let mut body = JsonValue::object();
    body.insert("_id", JsonValue::string(&monitor.id));
    body.insert("_version", JsonValue::u64(monitor.seq_no + 1));
    body.insert("_seq_no", JsonValue::u64(monitor.seq_no));
    body.insert("_primary_term", JsonValue::u64(monitor.primary_term));
    body.insert("monitor", monitor.to_json());
    if monitor.real.is_none() {
        body.insert("_source", monitor.to_json());
    }
    json_response(status, &body)
}

fn resource_put_response(kind: ResourceKind, result: ResourcePutResult) -> PluginResponse {
    let status = if result.created { 201 } else { 200 };
    json_response(status, &result.resource.to_envelope_json(kind.body_key()))
}

fn alerts_response(alerts: &[super::engine::Alert], req: &PluginRequest) -> PluginResponse {
    let mut selected: Vec<&super::engine::Alert> = alerts.iter().collect();
    let param = |names: &[&str]| names.iter().find_map(|name| req.query.get(*name));
    if let Some(ids) = param(&["monitorIds"]) {
        let wanted: Vec<&str> = ids.split(',').collect();
        selected.retain(|alert| wanted.contains(&alert.monitor_id.as_str()));
    }
    if let Some(id) = param(&["monitorId"]) {
        selected.retain(|alert| &alert.monitor_id == id);
    }
    if let Some(state) = param(&["alertState"])
        && !state.eq_ignore_ascii_case("ALL")
        && let Some(state) = AlertState::parse(state)
    {
        selected.retain(|alert| alert.state == state);
    }
    if let Some(level) = param(&["severityLevel"])
        && level != "ALL"
        && let Ok(level) = level.parse::<u8>()
    {
        selected.retain(|alert| alert.severity == level);
    }
    if let Some(text) = param(&["searchString"]).filter(|text| !text.is_empty()) {
        let needle = text.to_ascii_lowercase();
        selected.retain(|alert| {
            alert.monitor_name.to_ascii_lowercase().contains(&needle)
                || alert.trigger_name.to_ascii_lowercase().contains(&needle)
        });
    }
    let descending = param(&["sortOrder"]).is_some_and(|order| order.eq_ignore_ascii_case("desc"));
    match param(&["sortString"]).map(String::as_str) {
        Some("start_time") => selected.sort_by_key(|alert| alert.start_time),
        Some("severity") => selected.sort_by_key(|alert| alert.severity),
        _ => selected.sort_by(|a, b| {
            a.monitor_name
                .cmp(&b.monitor_name)
                .then(a.start_time.cmp(&b.start_time))
        }),
    }
    if descending {
        selected.reverse();
    }
    let total = selected.len();
    let start = param(&["startIndex"])
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(0);
    let size = param(&["size"])
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(20)
        .min(10_000);
    let page: Vec<JsonValue> = selected
        .into_iter()
        .skip(start)
        .take(size)
        .map(|alert| {
            if alert.real {
                alert.to_real_json()
            } else {
                alert.to_json()
            }
        })
        .collect();
    let mut body = JsonValue::object();
    body.insert("alerts", JsonValue::Array(page));
    body.insert("totalAlerts", JsonValue::u64(total as u64));
    body.insert("total_alerts", JsonValue::u64(total as u64));
    json_response(200, &body)
}

fn hits_response(hits: Vec<JsonValue>) -> JsonValue {
    let mut total = JsonValue::object();
    total.insert("value", JsonValue::u64(hits.len() as u64));
    total.insert("relation", JsonValue::string("eq"));
    let mut hits_obj = JsonValue::object();
    hits_obj.insert("total", total);
    hits_obj.insert("hits", JsonValue::Array(hits));
    let mut root = JsonValue::object();
    root.insert("hits", hits_obj);
    root
}

fn parse_alert_ids(body: &JsonValue) -> Option<Vec<String>> {
    for key in ["alerts", "alert_ids", "alertIds"] {
        if let Some(items) = body.get(key)
            && let Some(array) = items.as_array()
        {
            let mut ids = Vec::new();
            for item in array {
                if let Some(id) = item.as_str() {
                    ids.push(id.to_owned());
                } else if let Some(id) = item.get_str("id") {
                    ids.push(id.to_owned());
                }
            }
            return Some(ids);
        }
    }
    None
}

fn optional_query_u64(req: &PluginRequest, key: &str) -> Result<Option<u64>, String> {
    match req.query.get(key) {
        None => Ok(None),
        Some(value) => value
            .parse::<u64>()
            .map(Some)
            .map_err(|_| format!("query parameter [{key}] must be a non-negative integer")),
    }
}

fn authorize(sec: &SecurityContext) -> Result<(), String> {
    if sec.is_unrestricted()
        && sec.principal.username.is_empty()
        && sec.principal.roles.is_empty()
        && sec.principal.backend_roles.is_empty()
    {
        return Ok(());
    }
    if !sec.principal.username.trim().is_empty()
        || !sec.principal.roles.is_empty()
        || !sec.principal.backend_roles.is_empty()
    {
        return Ok(());
    }
    Err(format!(
        "principal [{}] is not authorized for alerting operations",
        sec.principal.username
    ))
}

fn is_admin(sec: &SecurityContext) -> bool {
    if sec.is_unrestricted()
        && sec.principal.username.is_empty()
        && sec.principal.roles.is_empty()
        && sec.principal.backend_roles.is_empty()
    {
        return true;
    }
    let admin_roles = [
        "all_access",
        "admin",
        "security_manager",
        "alerting_admin",
        "manage_alerting",
        "cluster_manager",
        "alerting_full_access",
    ];
    sec.principal
        .roles
        .iter()
        .chain(sec.principal.backend_roles.iter())
        .any(|role| admin_roles.contains(&role.to_ascii_lowercase().as_str()))
}

fn require_admin(sec: &SecurityContext) -> Result<(), String> {
    if is_admin(sec) {
        Ok(())
    } else {
        Err(format!(
            "principal [{}] requires alerting admin privileges for this operation",
            sec.principal.username
        ))
    }
}

fn ensure_owner(sec: &SecurityContext, owner_username: &str) -> Result<(), String> {
    if is_admin(sec) || sec.principal.username == owner_username {
        Ok(())
    } else {
        Err(format!(
            "principal [{}] is not authorized to modify resource owned by [{}]",
            sec.principal.username, owner_username
        ))
    }
}

fn execute_live(
    engine: &AlertingEngine,
    id: &str,
    workflow: bool,
    req: &PluginRequest,
    sec: &SecurityContext,
    gate: Option<&dyn CommitGate>,
) -> PluginResponse {
    let kind = if workflow { "workflow" } else { "monitor" };
    let Some((owner, is_real)) = (if workflow {
        engine
            .get_workflow(id)
            .map(|w| (w.creator.principal.username, false))
    } else {
        engine
            .get_monitor(id)
            .map(|m| (m.creator.principal.username, m.real.is_some()))
    }) else {
        return error_response(
            404,
            "resource_not_found_exception",
            &format!("{kind} [{id}] not found"),
        );
    };
    if let Err(reason) = ensure_owner(sec, &owner) {
        return error_response(403, "security_exception", &reason);
    }
    let mut slot = match optional_query_u64(req, "scheduled_slot_ms") {
        Ok(value) => value,
        Err(reason) => return error_response(400, "illegal_argument_exception", &reason),
    };
    if is_real {
        if req.query.get("dryrun").is_some_and(|v| v == "true")
            && let Some(report) = engine.dry_run_real_json(id)
        {
            return json_response(200, &report);
        }
        slot.get_or_insert_with(|| engine.clock_now_ms());
    }
    let commit: &dyn CommitGate = gate.unwrap_or(&DirectCommit);
    match engine.execute_live_slot(id, workflow, slot, commit) {
        Ok(Ok((_, report))) => json_response(200, &report.to_json()),
        Ok(Err(r)) => error_response(409, "version_conflict_engine_exception", &r.to_string()),
        Err(crate::alerting::engine::AlertingRunError::NotFound(m)) => error_response(
            404,
            "resource_not_found_exception",
            &format!("{kind} [{m}] not found"),
        ),
        Err(crate::alerting::engine::AlertingRunError::Conflict(r)) => {
            error_response(409, "version_conflict_engine_exception", &r)
        }
        Err(crate::alerting::engine::AlertingRunError::Unavailable(r)) => {
            error_response(503, "service_unavailable_exception", &r)
        }
    }
}

fn parse_operation(
    method: &str,
    path: &str,
    path_params: &std::collections::BTreeMap<String, String>,
) -> Result<AlertingOp, PluginResponse> {
    let suffix = path
        .strip_prefix("/_plugins/_alerting")
        .or_else(|| path.strip_prefix("/_opendistro/_alerting"))
        .ok_or_else(|| {
            error_response(404, "resource_not_found_exception", "unknown alerting path")
        })?;
    let segments: Vec<&str> = suffix
        .trim_matches('/')
        .split('/')
        .filter(|segment| !segment.is_empty())
        .collect();
    let param = |name: &str, fallback_idx: usize| -> String {
        path_params
            .get(name)
            .cloned()
            .or_else(|| segments.get(fallback_idx).map(|s| (*s).to_owned()))
            .unwrap_or_default()
    };
    let destination = |id: String| {
        if id.trim().is_empty() {
            return Err(error_response(
                400,
                "illegal_argument_exception",
                "destination identifier must not be empty",
            ));
        }
        Ok(id)
    };
    let op = match (method, segments.as_slice()) {
        // Monitors
        ("GET", ["monitors"]) => AlertingOp::ListMonitors,
        ("HEAD", ["monitors"]) => AlertingOp::HeadMonitors,
        ("POST" | "PUT", ["monitors"]) => AlertingOp::PutMonitor(None),
        ("DELETE", ["monitors"]) => AlertingOp::DeleteAllMonitors,
        ("GET" | "POST", ["monitors", "_search"]) => AlertingOp::SearchMonitors,
        ("GET", ["monitors", "alerts"]) => AlertingOp::ListMonitorAlerts,
        ("POST", ["monitors", "_execute"]) => AlertingOp::ExecuteInline,
        ("POST", ["monitors", "_execute", _]) => AlertingOp::DryRunMonitor(param("monitor_id", 2)),
        ("POST", ["monitors", _, "_execute"]) => AlertingOp::ExecuteMonitor(param("monitor_id", 1)),
        ("POST", ["monitors", _, "_acknowledge", "alerts"]) => {
            AlertingOp::AcknowledgeMonitorAlerts(param("monitor_id", 1))
        }
        ("GET", ["monitors", _]) => AlertingOp::GetMonitor(param("monitor_id", 1)),
        ("HEAD", ["monitors", _]) => AlertingOp::HeadMonitor(param("monitor_id", 1)),
        ("DELETE", ["monitors", _]) => AlertingOp::DeleteMonitor(param("monitor_id", 1)),
        ("POST" | "PUT", ["monitors", _]) => AlertingOp::PutMonitor(Some(param("monitor_id", 1))),
        // Findings
        ("GET" | "POST", ["findings", "_search"]) => AlertingOp::SearchFindings,
        // Workflows
        ("GET", ["workflows"]) => AlertingOp::ListWorkflows,
        ("HEAD", ["workflows"]) => AlertingOp::HeadWorkflows,
        ("POST" | "PUT", ["workflows"]) => AlertingOp::PutWorkflow(None),
        ("DELETE", ["workflows"]) => AlertingOp::DeleteAllWorkflows,
        ("GET" | "POST", ["workflows", "_search"]) => AlertingOp::SearchWorkflows,
        ("GET", ["workflows", "alerts"]) => AlertingOp::ListWorkflowAlerts,
        ("POST", ["workflows", "_execute", _]) => {
            AlertingOp::DryRunWorkflow(param("workflow_id", 2))
        }
        ("POST", ["workflows", _, "_execute"]) => {
            AlertingOp::ExecuteWorkflow(param("workflow_id", 1))
        }
        ("POST", ["workflows", _, "_acknowledge", "alerts"]) => {
            AlertingOp::AcknowledgeWorkflowAlerts(param("workflow_id", 1))
        }
        ("GET", ["workflows", _]) => AlertingOp::GetWorkflow(param("workflow_id", 1)),
        ("HEAD", ["workflows", _]) => AlertingOp::HeadWorkflow(param("workflow_id", 1)),
        ("DELETE", ["workflows", _]) => AlertingOp::DeleteWorkflow(param("workflow_id", 1)),
        ("POST" | "PUT", ["workflows", _]) => {
            AlertingOp::PutWorkflow(Some(param("workflow_id", 1)))
        }
        // Destinations and email allowlists
        ("GET", ["destinations"]) => AlertingOp::ListResources(ResourceKind::Destination),
        ("HEAD", ["destinations"]) => AlertingOp::HeadResources(ResourceKind::Destination),
        ("POST" | "PUT", ["destinations"]) => {
            AlertingOp::PutResource(ResourceKind::Destination, None)
        }
        ("DELETE", ["destinations"]) => AlertingOp::DeleteAllResources(ResourceKind::Destination),
        ("GET", ["destinations", "email_accounts"]) => {
            AlertingOp::ListResources(ResourceKind::EmailAccount)
        }
        ("HEAD", ["destinations", "email_accounts"]) => {
            AlertingOp::HeadResources(ResourceKind::EmailAccount)
        }
        ("POST" | "PUT", ["destinations", "email_accounts"]) => {
            AlertingOp::PutResource(ResourceKind::EmailAccount, None)
        }
        ("GET", ["destinations", "email_accounts", _]) => {
            AlertingOp::GetResource(ResourceKind::EmailAccount, param("email_account_id", 2))
        }
        ("PUT", ["destinations", "email_accounts", _]) => AlertingOp::PutResource(
            ResourceKind::EmailAccount,
            Some(param("email_account_id", 2)),
        ),
        ("DELETE", ["destinations", "email_accounts", _]) => {
            AlertingOp::DeleteResource(ResourceKind::EmailAccount, param("email_account_id", 2))
        }
        ("GET", ["destinations", "email_groups"]) => {
            AlertingOp::ListResources(ResourceKind::EmailGroup)
        }
        ("HEAD", ["destinations", "email_groups"]) => {
            AlertingOp::HeadResources(ResourceKind::EmailGroup)
        }
        ("POST" | "PUT", ["destinations", "email_groups"]) => {
            AlertingOp::PutResource(ResourceKind::EmailGroup, None)
        }
        ("GET", ["destinations", "email_groups", _]) => {
            AlertingOp::GetResource(ResourceKind::EmailGroup, param("email_group_id", 2))
        }
        ("PUT", ["destinations", "email_groups", _]) => {
            AlertingOp::PutResource(ResourceKind::EmailGroup, Some(param("email_group_id", 2)))
        }
        ("DELETE", ["destinations", "email_groups", _]) => {
            AlertingOp::DeleteResource(ResourceKind::EmailGroup, param("email_group_id", 2))
        }
        ("GET", ["destinations", _]) => AlertingOp::GetResource(
            ResourceKind::Destination,
            destination(param("destination_id", 1))?,
        ),
        ("POST" | "PUT", ["destinations", _]) => AlertingOp::PutResource(
            ResourceKind::Destination,
            Some(destination(param("destination_id", 1))?),
        ),
        ("HEAD", ["destinations", _]) => AlertingOp::HeadResource(
            ResourceKind::Destination,
            destination(param("destination_id", 1))?,
        ),
        ("DELETE", ["destinations", _]) => AlertingOp::DeleteResource(
            ResourceKind::Destination,
            destination(param("destination_id", 1))?,
        ),
        _ => {
            return Err(error_response(
                404,
                "resource_not_found_exception",
                &format!("unsupported alerting operation {method} {path}"),
            ));
        }
    };
    Ok(op)
}

/// The error of the alerting plugin for a monitor that cannot be parsed.
fn alerting_error(reason: &str) -> PluginResponse {
    let mut cause = JsonValue::object();
    cause.insert("type", JsonValue::string("alerting_exception"));
    cause.insert("reason", JsonValue::string(reason));
    let mut caused_by = JsonValue::object();
    caused_by.insert("type", JsonValue::string("exception"));
    caused_by.insert(
        "reason",
        JsonValue::string(format!("java.lang.IllegalArgumentException: {reason}")),
    );
    let mut error = JsonValue::object();
    error.insert("root_cause", JsonValue::Array(vec![cause]));
    error.insert("type", JsonValue::string("alerting_exception"));
    error.insert("reason", JsonValue::string(reason));
    error.insert("caused_by", caused_by);
    let mut body = JsonValue::object();
    body.insert("error", error);
    body.insert("status", JsonValue::u64(400));
    json_response(400, &body)
}

fn json_response(status: u16, value: &JsonValue) -> PluginResponse {
    PluginResponse::json(status, value.to_json_string().into_bytes())
}

fn error_response(status: u16, kind: &str, reason: &str) -> PluginResponse {
    let mut root_cause_item = JsonValue::object();
    root_cause_item.insert("type", JsonValue::string(kind));
    root_cause_item.insert("reason", JsonValue::string(reason));
    let mut error = JsonValue::object();
    error.insert("root_cause", JsonValue::Array(vec![root_cause_item]));
    error.insert("type", JsonValue::string(kind));
    error.insert("reason", JsonValue::string(reason));
    let mut body = JsonValue::object();
    body.insert("error", error);
    body.insert("status", JsonValue::u64(u64::from(status)));
    json_response(status, &body)
}

fn quorix_error(err: &QuorixError) -> PluginResponse {
    let envelope = OpenSearchErrorEnvelope::from(err);
    match envelope.to_json_string() {
        Ok(body) => PluginResponse::json(envelope.status, body.into_bytes()),
        Err(_) => error_response(envelope.status, err.error_type(), &format!("{err}")),
    }
}
