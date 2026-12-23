//! All 12 OpenSearch 3.10.1 Rollup REST operations and all 8 Transform REST operations exposed
//! through `PluginRouter`, with RBAC and optimistic concurrency enforcement.

#![deny(unsafe_code)]

use std::collections::BTreeMap;
use std::sync::Arc;

use quorix_common::{
    BoxFuture, NodeId, OpenSearchErrorEnvelope, QuorixClock, QuorixError, SecurityContext,
    SystemClock,
};

use super::backend::{InMemoryDataBackend, is_admin};
use super::json::JsonValue;
use super::rollup::{RollupEngine, RollupJob, parse_rollup_json_body};
use super::transform::{TransformEngine, TransformJob, parse_transform_json_body};
use crate::router::{
    OPENSEARCH_COMPAT_VERSION, PluginKind, PluginMetadata, PluginRequest, PluginResponse,
    PluginRoute, PluginRouter,
};
use crate::scheduler::{InMemoryJobLockStore, JobLockStore};

/// Exact `(METHOD, PATH)` table of the OpenSearch 3.10.1 Rollup endpoints, including
/// canonical `/_plugins/_rollup/*` routes and legacy `/_opendistro/_rollup/*` aliases.
pub const ROLLUP_API_OPERATIONS: &[(&str, &str)] = &[
    ("GET", "/_plugins/_rollup/jobs"),
    ("GET", "/_opendistro/_rollup/jobs"),
    ("GET", "/_plugins/_rollup/jobs/{id}"),
    ("PUT", "/_plugins/_rollup/jobs/{id}"),
    ("DELETE", "/_plugins/_rollup/jobs/{id}"),
    ("GET", "/_plugins/_rollup/jobs/{id}/_explain"),
    ("POST", "/_plugins/_rollup/jobs/{id}/_start"),
    ("POST", "/_plugins/_rollup/jobs/{id}/_stop"),
    ("GET", "/_opendistro/_rollup/jobs/{id}"),
    ("PUT", "/_opendistro/_rollup/jobs/{id}"),
    ("DELETE", "/_opendistro/_rollup/jobs/{id}"),
    ("GET", "/_opendistro/_rollup/jobs/{id}/_explain"),
    ("POST", "/_opendistro/_rollup/jobs/{id}/_start"),
    ("POST", "/_opendistro/_rollup/jobs/{id}/_stop"),
];

/// Exact `(METHOD, PATH)` table of all 8 OpenSearch 3.10.1 Transform endpoints.
pub const TRANSFORM_API_OPERATIONS: &[(&str, &str)] = &[
    ("GET", "/_plugins/_transform"),
    ("POST", "/_plugins/_transform/_preview"),
    ("GET", "/_plugins/_transform/{id}"),
    ("PUT", "/_plugins/_transform/{id}"),
    ("DELETE", "/_plugins/_transform/{id}"),
    ("GET", "/_plugins/_transform/{id}/_explain"),
    ("POST", "/_plugins/_transform/{id}/_start"),
    ("POST", "/_plugins/_transform/{id}/_stop"),
];

fn operation_id(prefix: &str, method: &str, path: &str) -> String {
    let mut normalized = String::with_capacity(path.len());
    for ch in path.chars() {
        match ch {
            '{' | '}' => {}
            '/' => normalized.push('.'),
            other => normalized.push(other),
        }
    }
    let trimmed = normalized.trim_matches('.');
    format!("{prefix}.{}.{trimmed}", method.to_ascii_lowercase())
}

/// Compiled-in rollup and continuous transform [`PluginRouter`] implementation.
pub struct RollupsTransformsPluginRouter {
    rollup_engine: Arc<RollupEngine>,
    transform_engine: Arc<TransformEngine>,
}

impl std::fmt::Debug for RollupsTransformsPluginRouter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RollupsTransformsPluginRouter")
            .field("rollup_routes", &ROLLUP_API_OPERATIONS.len())
            .field("transform_routes", &TRANSFORM_API_OPERATIONS.len())
            .field("rollup_engine", &self.rollup_engine)
            .field("transform_engine", &self.transform_engine)
            .finish()
    }
}

impl Default for RollupsTransformsPluginRouter {
    fn default() -> Self {
        Self::in_memory_default()
    }
}

impl RollupsTransformsPluginRouter {
    /// Creates a router backed by explicit rollup and transform engines.
    #[must_use]
    pub fn new(rollup_engine: Arc<RollupEngine>, transform_engine: Arc<TransformEngine>) -> Self {
        Self {
            rollup_engine,
            transform_engine,
        }
    }

    /// Creates an in-memory router with engines sharing one backend and lock store.
    #[must_use]
    pub fn in_memory_default() -> Self {
        let clock: Arc<dyn QuorixClock> = Arc::new(SystemClock::new());
        let backend = Arc::new(InMemoryDataBackend::new());
        let lock_store: Arc<dyn JobLockStore> =
            Arc::new(InMemoryJobLockStore::new(Arc::clone(&clock)));
        let node_id = NodeId::new("local-node").expect("static node id is valid");
        let rollup_engine = Arc::new(RollupEngine::new(
            Arc::clone(&backend),
            Arc::clone(&lock_store),
            node_id.clone(),
            Arc::clone(&clock),
        ));
        let transform_engine = Arc::new(TransformEngine::new(backend, lock_store, node_id, clock));
        Self::new(rollup_engine, transform_engine)
    }

    /// Creates a router with explicit shared backend, lock store, clock, and node id.
    #[must_use]
    pub fn with_shared_backend(
        backend: Arc<InMemoryDataBackend>,
        lock_store: Arc<dyn JobLockStore>,
        node_id: NodeId,
        clock: Arc<dyn QuorixClock>,
    ) -> Self {
        let rollup_engine = Arc::new(RollupEngine::new(
            Arc::clone(&backend),
            Arc::clone(&lock_store),
            node_id.clone(),
            Arc::clone(&clock),
        ));
        let transform_engine = Arc::new(TransformEngine::new(backend, lock_store, node_id, clock));
        Self::new(rollup_engine, transform_engine)
    }

    /// Returns the rollup engine.
    #[must_use]
    pub fn rollup_engine(&self) -> Arc<RollupEngine> {
        Arc::clone(&self.rollup_engine)
    }

    /// Returns the transform engine.
    #[must_use]
    pub fn transform_engine(&self) -> Arc<TransformEngine> {
        Arc::clone(&self.transform_engine)
    }

    /// Returns the shared backend.
    #[must_use]
    pub fn backend(&self) -> Arc<InMemoryDataBackend> {
        self.rollup_engine.backend()
    }
}

impl PluginRouter for RollupsTransformsPluginRouter {
    fn metadata(&self) -> PluginMetadata {
        PluginMetadata {
            name: "rollup".to_owned(),
            component: "opensearch-rollup".to_owned(),
            version: OPENSEARCH_COMPAT_VERSION.to_owned(),
            description: "OpenSearch index rollup and continuous transform plugin".to_owned(),
            kind: PluginKind::CompiledIn,
            feature_flag: Some("plugin-rollups".to_owned()),
            namespaces: vec![
                "/_plugins/_rollup".to_owned(),
                "/_plugins/_transform".to_owned(),
            ],
            classname: "org.opensearch.indexmanagement.rollup.RollupPlugin".to_owned(),
            extended_plugins: Vec::new(),
            has_native_controller: false,
        }
    }

    fn export_state(&self) -> Option<String> {
        let mut root = JsonValue::object();
        root.insert("rollups", self.rollup_engine.export_state_json());
        root.insert("transforms", self.transform_engine.export_state_json());
        Some(root.to_json_string())
    }

    fn import_state(&self, state: &str) -> Result<(), QuorixError> {
        let bad = |reason: String| QuorixError::IllegalArgument { reason };
        let root = super::json::parse_json(state).map_err(bad)?;
        let part = |key: &str| root.get(key).ok_or_else(|| bad(format!("missing [{key}]")));
        let (rollups, transforms) = (part("rollups")?, part("transforms")?);
        self.rollup_engine.import_state_json(rollups).map_err(bad)?;
        self.transform_engine
            .import_state_json(transforms)
            .map_err(bad)
    }

    fn routes(&self) -> Vec<PluginRoute> {
        let mut routes =
            Vec::with_capacity(ROLLUP_API_OPERATIONS.len() + TRANSFORM_API_OPERATIONS.len());
        for (method, path) in ROLLUP_API_OPERATIONS {
            routes.push(PluginRoute::new(
                *method,
                *path,
                operation_id("rollup", method, path),
            ));
        }
        for (method, path) in TRANSFORM_API_OPERATIONS {
            routes.push(PluginRoute::new(
                *method,
                *path,
                operation_id("transform", method, path),
            ));
        }
        routes
    }

    fn handle<'a>(
        &'a self,
        req: PluginRequest,
        sec: &'a SecurityContext,
    ) -> BoxFuture<'a, Result<PluginResponse, QuorixError>> {
        Box::pin(async move { Ok(self.dispatch_request(req, sec)) })
    }
}

#[allow(clippy::enum_variant_names)]
enum RollupOp {
    ListJobs,
    GetJob(String),
    PutJob(String),
    DeleteJob(String),
    ExplainJob(String),
    StartJob(String),
    StopJob(String),
}

enum TransformOp {
    ListTransforms,
    Preview,
    GetTransform(String),
    PutTransform(String),
    DeleteTransform(String),
    ExplainTransform(String),
    StartTransform(String),
    StopTransform(String),
}

impl RollupsTransformsPluginRouter {
    fn dispatch_request(&self, req: PluginRequest, sec: &SecurityContext) -> PluginResponse {
        let method = req.method.to_ascii_uppercase();
        let path = req.path.trim_end_matches('/').to_owned();
        let is_rollup =
            path.starts_with("/_plugins/_rollup") || path.starts_with("/_opendistro/_rollup");
        let is_transform = path.starts_with("/_plugins/_transform");
        if !is_rollup && !is_transform {
            return error_response(
                404,
                "resource_not_found_exception",
                "unknown rollup/transform path",
            );
        }
        let read_only = matches!(method.as_str(), "GET" | "HEAD")
            || (is_transform && method == "POST" && path == "/_plugins/_transform/_preview");
        if let Err(reason) = authorize(sec, read_only) {
            return error_response(403, "security_exception", &reason);
        }
        if is_rollup {
            let op = match parse_rollup_operation(&method, &path, &req.path_params) {
                Ok(op) => op,
                Err(response) => return response,
            };
            match op {
                RollupOp::ListJobs => self.handle_list_rollups(&req),
                RollupOp::PutJob(id) => self.handle_put_rollup(&id, &req, sec),
                RollupOp::GetJob(id) => self.handle_get_rollup(&id),
                RollupOp::DeleteJob(id) => self.handle_delete_rollup(&id, &req, sec),
                RollupOp::ExplainJob(id) => self.handle_explain_rollup(&id),
                RollupOp::StartJob(id) => self.handle_start_rollup(&id, sec),
                RollupOp::StopJob(id) => self.handle_stop_rollup(&id, sec),
            }
        } else {
            let op = match parse_transform_operation(&method, &path, &req.path_params) {
                Ok(op) => op,
                Err(response) => return response,
            };
            match op {
                TransformOp::ListTransforms => self.handle_list_transforms(&req),
                TransformOp::Preview => self.handle_preview_transform(&req, sec),
                TransformOp::PutTransform(id) => self.handle_put_transform(&id, &req, sec),
                TransformOp::GetTransform(id) => self.handle_get_transform(&id),
                TransformOp::DeleteTransform(id) => self.handle_delete_transform(&id, &req, sec),
                TransformOp::ExplainTransform(id) => self.handle_explain_transform(&id),
                TransformOp::StartTransform(id) => self.handle_start_transform(&id, sec),
                TransformOp::StopTransform(id) => self.handle_stop_transform(&id, sec),
            }
        }
    }

    fn handle_put_rollup(
        &self,
        id: &str,
        req: &PluginRequest,
        sec: &SecurityContext,
    ) -> PluginResponse {
        if let Some(existing) = self.rollup_engine.get_job(id)
            && let Err(reason) =
                ensure_owner(sec, &existing.creator.principal.username, "rollup job", id)
        {
            return error_response(403, "security_exception", &reason);
        }
        let body = match parse_rollup_json_body(&req.body) {
            Ok(value) => value,
            Err(reason) => return error_response(400, "parsing_exception", &reason),
        };
        let if_seq_no = match optional_query_u64(req, "if_seq_no") {
            Ok(value) => value,
            Err(reason) => return error_response(400, "illegal_argument_exception", &reason),
        };
        let if_primary_term = match optional_query_u64(req, "if_primary_term") {
            Ok(value) => value,
            Err(reason) => return error_response(400, "illegal_argument_exception", &reason),
        };
        let now = self.rollup_engine.clock_now_ms();
        let job = match RollupJob::from_json_with_id(&body, Some(id), sec, now) {
            Ok(job) => job,
            Err(reason) => return error_response(400, "illegal_argument_exception", &reason),
        };
        match self
            .rollup_engine
            .put_job(Some(id), job, if_seq_no, if_primary_term)
        {
            Ok(result) => {
                let status = if result.created { 201 } else { 200 };
                json_response(status, &result.job.to_envelope_json())
            }
            Err(err) => quorix_error(&err),
        }
    }

    fn handle_list_rollups(&self, req: &PluginRequest) -> PluginResponse {
        let mut jobs = self.rollup_engine.list_jobs();
        let page = ListPage::of(req, "rollup.rollup_id.keyword");
        jobs.retain(|job| page.matches(&job.id));
        jobs.sort_by(|a, b| {
            let key = |job: &RollupJob| match page.sort_field.as_str() {
                "rollup.source_index.keyword" => job.source_index.clone(),
                "rollup.target_index.keyword" => job.target_index.clone(),
                "rollup.description.keyword" => job.description.clone(),
                "rollup.last_updated_time" => format!("{:020}", job.last_updated_time_ms),
                _ => job.id.clone(),
            };
            page.order(key(a).cmp(&key(b)))
        });
        let total = jobs.len() as u64;
        let entries = page
            .slice(&jobs)
            .iter()
            .map(RollupJob::to_list_entry_json)
            .collect();
        let mut body = JsonValue::object();
        body.insert("total_rollups", JsonValue::u64(total));
        body.insert("rollups", JsonValue::Array(entries));
        json_response(200, &body)
    }

    fn handle_get_rollup(&self, id: &str) -> PluginResponse {
        match self.rollup_engine.get_job(id) {
            Some(job) => json_response(200, &job.to_envelope_json()),
            None => error_response(404, "status_exception", "Rollup not found"),
        }
    }

    fn handle_delete_rollup(
        &self,
        id: &str,
        req: &PluginRequest,
        sec: &SecurityContext,
    ) -> PluginResponse {
        let Some(existing) = self.rollup_engine.get_job(id) else {
            return error_response(404, "status_exception", "Rollup not found");
        };
        if let Err(reason) =
            ensure_owner(sec, &existing.creator.principal.username, "rollup job", id)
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
            .rollup_engine
            .delete_job(id, if_seq_no, if_primary_term)
        {
            Ok(job) => json_response(200, &deleted_body(&job.id, job.seq_no, job.primary_term)),
            Err(err) => quorix_error(&err),
        }
    }

    fn handle_explain_rollup(&self, id: &str) -> PluginResponse {
        match self.rollup_engine.explain_json(id) {
            Some(value) => json_response(200, &value),
            None => error_response(404, "status_exception", "Rollup not found"),
        }
    }

    fn handle_start_rollup(&self, id: &str, sec: &SecurityContext) -> PluginResponse {
        let Some(existing) = self.rollup_engine.get_job(id) else {
            return error_response(404, "status_exception", "Rollup not found");
        };
        if let Err(reason) =
            ensure_owner(sec, &existing.creator.principal.username, "rollup job", id)
        {
            return error_response(403, "security_exception", &reason);
        }
        match self.rollup_engine.start_job(id) {
            Ok(_) => {
                let mut body = JsonValue::object();
                body.insert("acknowledged", JsonValue::Bool(true));
                json_response(200, &body)
            }
            Err(err) => quorix_error(&err),
        }
    }

    fn handle_stop_rollup(&self, id: &str, sec: &SecurityContext) -> PluginResponse {
        let Some(existing) = self.rollup_engine.get_job(id) else {
            return error_response(404, "status_exception", "Rollup not found");
        };
        if let Err(reason) =
            ensure_owner(sec, &existing.creator.principal.username, "rollup job", id)
        {
            return error_response(403, "security_exception", &reason);
        }
        match self.rollup_engine.stop_job(id) {
            Ok(_) => {
                let mut body = JsonValue::object();
                body.insert("acknowledged", JsonValue::Bool(true));
                json_response(200, &body)
            }
            Err(err) => quorix_error(&err),
        }
    }

    fn handle_list_transforms(&self, req: &PluginRequest) -> PluginResponse {
        let mut jobs = self.transform_engine.list_jobs();
        let page = ListPage::of(req, "transform.transform_id.keyword");
        jobs.retain(|job| page.matches(&job.id));
        jobs.sort_by(|a, b| {
            let key = |job: &TransformJob| match page.sort_field.as_str() {
                "transform.source_index.keyword" => job.source_index.clone(),
                "transform.target_index.keyword" => job.target_index.clone(),
                "transform.description.keyword" => job.description.clone(),
                "transform.updated_at" => format!("{:020}", job.last_updated_time_ms),
                _ => job.id.clone(),
            };
            page.order(key(a).cmp(&key(b)))
        });
        let total = jobs.len() as u64;
        let entries = page
            .slice(&jobs)
            .iter()
            .map(TransformJob::to_list_entry_json)
            .collect();
        let mut body = JsonValue::object();
        body.insert("total_transforms", JsonValue::u64(total));
        body.insert("transforms", JsonValue::Array(entries));
        json_response(200, &body)
    }

    fn handle_preview_transform(
        &self,
        req: &PluginRequest,
        sec: &SecurityContext,
    ) -> PluginResponse {
        let body = match parse_transform_json_body(&req.body) {
            Ok(value) => value,
            Err(reason) => return error_response(400, "parsing_exception", &reason),
        };
        let now = self.transform_engine.clock_now_ms();
        let job = match TransformJob::from_json_with_id(&body, Some("_preview"), sec, now) {
            Ok(job) => job,
            Err(reason) => return error_response(400, "parsing_exception", &reason),
        };
        match self.transform_engine.preview(&job) {
            Ok(preview) => {
                let docs = JsonValue::Array(preview);
                let total = docs.as_array().map_or(0, <[JsonValue]>::len) as u64;
                let mut out = JsonValue::object();
                out.insert("preview", docs.clone());
                out.insert("documents", docs);
                out.insert("total", JsonValue::u64(total));
                json_response(200, &out)
            }
            Err(reason) => error_response(400, "illegal_argument_exception", &reason),
        }
    }

    fn handle_put_transform(
        &self,
        id: &str,
        req: &PluginRequest,
        sec: &SecurityContext,
    ) -> PluginResponse {
        if let Some(existing) = self.transform_engine.get_job(id)
            && let Err(reason) =
                ensure_owner(sec, &existing.creator.principal.username, "transform", id)
        {
            return error_response(403, "security_exception", &reason);
        }
        let body = match parse_transform_json_body(&req.body) {
            Ok(value) => value,
            Err(reason) => return error_response(400, "parsing_exception", &reason),
        };
        let if_seq_no = match optional_query_u64(req, "if_seq_no") {
            Ok(value) => value,
            Err(reason) => return error_response(400, "illegal_argument_exception", &reason),
        };
        let if_primary_term = match optional_query_u64(req, "if_primary_term") {
            Ok(value) => value,
            Err(reason) => return error_response(400, "illegal_argument_exception", &reason),
        };
        let now = self.transform_engine.clock_now_ms();
        let job = match TransformJob::from_json_with_id(&body, Some(id), sec, now) {
            Ok(job) => job,
            Err(reason) => return error_response(400, "illegal_argument_exception", &reason),
        };
        match self
            .transform_engine
            .put_job(Some(id), job, if_seq_no, if_primary_term)
        {
            Ok(result) => {
                let status = if result.created { 201 } else { 200 };
                json_response(status, &result.job.to_envelope_json())
            }
            Err(err) => quorix_error(&err),
        }
    }

    fn handle_get_transform(&self, id: &str) -> PluginResponse {
        match self.transform_engine.get_job(id) {
            Some(job) => json_response(200, &job.to_envelope_json()),
            None => error_response(404, "status_exception", "Transform not found"),
        }
    }

    fn handle_delete_transform(
        &self,
        id: &str,
        req: &PluginRequest,
        sec: &SecurityContext,
    ) -> PluginResponse {
        let Some(existing) = self.transform_engine.get_job(id) else {
            return error_response(404, "status_exception", "Transform not found");
        };
        if let Err(reason) =
            ensure_owner(sec, &existing.creator.principal.username, "transform", id)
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
            .transform_engine
            .delete_job(id, if_seq_no, if_primary_term)
        {
            Ok(job) => {
                let mut item = JsonValue::object();
                item.insert(
                    "delete",
                    deleted_body(&job.id, job.seq_no, job.primary_term),
                );
                if let JsonValue::Object(map) = &mut item
                    && let Some(inner) = map.get_mut("delete")
                {
                    inner.insert("status", JsonValue::u64(200));
                }
                let mut body = JsonValue::object();
                body.insert("took", JsonValue::u64(1));
                body.insert("errors", JsonValue::Bool(false));
                body.insert("items", JsonValue::Array(vec![item]));
                json_response(200, &body)
            }
            Err(err) => quorix_error(&err),
        }
    }

    fn handle_explain_transform(&self, id: &str) -> PluginResponse {
        match self.transform_engine.explain_json(id) {
            Some(value) => json_response(200, &value),
            None => error_response(404, "status_exception", "Transform not found"),
        }
    }

    fn handle_start_transform(&self, id: &str, sec: &SecurityContext) -> PluginResponse {
        let Some(existing) = self.transform_engine.get_job(id) else {
            return error_response(404, "status_exception", "Transform not found");
        };
        if let Err(reason) =
            ensure_owner(sec, &existing.creator.principal.username, "transform", id)
        {
            return error_response(403, "security_exception", &reason);
        }
        match self.transform_engine.start_job(id) {
            Ok(_) => {
                let mut body = JsonValue::object();
                body.insert("acknowledged", JsonValue::Bool(true));
                json_response(200, &body)
            }
            Err(err) => quorix_error(&err),
        }
    }

    fn handle_stop_transform(&self, id: &str, sec: &SecurityContext) -> PluginResponse {
        let Some(existing) = self.transform_engine.get_job(id) else {
            return error_response(404, "status_exception", "Transform not found");
        };
        if let Err(reason) =
            ensure_owner(sec, &existing.creator.principal.username, "transform", id)
        {
            return error_response(403, "security_exception", &reason);
        }
        match self.transform_engine.stop_job(id) {
            Ok(_) => {
                let mut body = JsonValue::object();
                body.insert("acknowledged", JsonValue::Bool(true));
                json_response(200, &body)
            }
            Err(err) => quorix_error(&err),
        }
    }
}

fn parse_rollup_operation(
    method: &str,
    path: &str,
    path_params: &BTreeMap<String, String>,
) -> Result<RollupOp, PluginResponse> {
    let suffix = path
        .strip_prefix("/_plugins/_rollup")
        .or_else(|| path.strip_prefix("/_opendistro/_rollup"))
        .ok_or_else(|| {
            error_response(404, "resource_not_found_exception", "unknown rollup path")
        })?;
    let segments: Vec<&str> = suffix
        .trim_matches('/')
        .split('/')
        .filter(|segment| !segment.is_empty())
        .collect();
    if method == "GET" && segments.as_slice() == ["jobs"] {
        return Ok(RollupOp::ListJobs);
    }
    let id = path_params
        .get("id")
        .cloned()
        .or_else(|| segments.get(1).map(|s| (*s).to_owned()))
        .unwrap_or_default();
    if id.trim().is_empty() {
        return Err(error_response(
            400,
            "illegal_argument_exception",
            "rollup job id must not be empty",
        ));
    }
    match (method, segments.as_slice()) {
        ("GET", ["jobs", _]) => Ok(RollupOp::GetJob(id)),
        ("PUT", ["jobs", _]) => Ok(RollupOp::PutJob(id)),
        ("DELETE", ["jobs", _]) => Ok(RollupOp::DeleteJob(id)),
        ("GET", ["jobs", _, "_explain"]) => Ok(RollupOp::ExplainJob(id)),
        ("POST", ["jobs", _, "_start"]) => Ok(RollupOp::StartJob(id)),
        ("POST", ["jobs", _, "_stop"]) => Ok(RollupOp::StopJob(id)),
        _ => Err(error_response(
            404,
            "resource_not_found_exception",
            &format!("unsupported rollup operation {method} {path}"),
        )),
    }
}

fn parse_transform_operation(
    method: &str,
    path: &str,
    path_params: &BTreeMap<String, String>,
) -> Result<TransformOp, PluginResponse> {
    let suffix = path.strip_prefix("/_plugins/_transform").ok_or_else(|| {
        error_response(
            404,
            "resource_not_found_exception",
            "unknown transform path",
        )
    })?;
    let segments: Vec<&str> = suffix
        .trim_matches('/')
        .split('/')
        .filter(|segment| !segment.is_empty())
        .collect();
    let id = path_params
        .get("id")
        .cloned()
        .or_else(|| segments.first().map(|s| (*s).to_owned()))
        .unwrap_or_default();
    if matches!(
        (method, segments.as_slice()),
        ("GET", []) | ("POST", ["_preview"])
    ) {
        return Ok(if method == "GET" {
            TransformOp::ListTransforms
        } else {
            TransformOp::Preview
        });
    }
    if id.trim().is_empty() {
        return Err(error_response(
            400,
            "illegal_argument_exception",
            "transform id must not be empty",
        ));
    }
    match (method, segments.as_slice()) {
        ("GET", [_]) => Ok(TransformOp::GetTransform(id)),
        ("PUT", [_]) => Ok(TransformOp::PutTransform(id)),
        ("DELETE", [_]) => Ok(TransformOp::DeleteTransform(id)),
        ("GET", [_, "_explain"]) => Ok(TransformOp::ExplainTransform(id)),
        ("POST", [_, "_start"]) => Ok(TransformOp::StartTransform(id)),
        ("POST", [_, "_stop"]) => Ok(TransformOp::StopTransform(id)),
        _ => Err(error_response(
            404,
            "resource_not_found_exception",
            &format!("unsupported transform operation {method} {path}"),
        )),
    }
}

/// Paging, search and sort parameters of the list endpoints.
struct ListPage {
    from: usize,
    size: usize,
    search: String,
    sort_field: String,
    descending: bool,
}

impl ListPage {
    fn of(req: &PluginRequest, default_sort: &str) -> Self {
        let number = |key: &str, default: usize| {
            req.query
                .get(key)
                .and_then(|value| value.parse::<usize>().ok())
                .unwrap_or(default)
        };
        Self {
            from: number("from", 0),
            size: number("size", 20).min(10_000),
            search: req.query.get("search").cloned().unwrap_or_default(),
            sort_field: req
                .query
                .get("sortField")
                .cloned()
                .unwrap_or_else(|| default_sort.to_owned()),
            descending: req
                .query
                .get("sortDirection")
                .is_some_and(|dir| dir.eq_ignore_ascii_case("desc")),
        }
    }

    fn matches(&self, id: &str) -> bool {
        self.search.is_empty() || id.contains(&self.search)
    }

    fn order(&self, ordering: std::cmp::Ordering) -> std::cmp::Ordering {
        if self.descending {
            ordering.reverse()
        } else {
            ordering
        }
    }

    fn slice<'a, T>(&self, items: &'a [T]) -> &'a [T] {
        let start = self.from.min(items.len());
        let end = start.saturating_add(self.size).min(items.len());
        &items[start..end]
    }
}

/// The answer to deleting a job: the delete of its document in the config index.
fn deleted_body(id: &str, seq_no: u64, primary_term: u64) -> JsonValue {
    let mut shards = JsonValue::object();
    shards.insert("total", JsonValue::u64(2));
    shards.insert("successful", JsonValue::u64(1));
    shards.insert("failed", JsonValue::u64(0));
    let mut body = JsonValue::object();
    body.insert("_index", JsonValue::string(".opendistro-ism-config"));
    body.insert("_id", JsonValue::string(id));
    body.insert("_version", JsonValue::u64(seq_no.saturating_add(2)));
    body.insert("result", JsonValue::string("deleted"));
    body.insert("forced_refresh", JsonValue::Bool(true));
    body.insert("_shards", shards);
    body.insert("_seq_no", JsonValue::u64(seq_no.saturating_add(1)));
    body.insert("_primary_term", JsonValue::u64(primary_term));
    body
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

fn authorize(sec: &SecurityContext, read_only: bool) -> Result<(), String> {
    if is_admin(sec) {
        return Ok(());
    }
    let identified = !sec.principal.username.trim().is_empty()
        || !sec.principal.roles.is_empty()
        || !sec.principal.backend_roles.is_empty();
    if !identified {
        return Err(format!(
            "principal [{}] is not authorized for rollup/transform operations",
            sec.principal.username
        ));
    }
    if read_only {
        return Ok(());
    }
    let roles: Vec<String> = sec
        .principal
        .roles
        .iter()
        .chain(sec.principal.backend_roles.iter())
        .map(|role| role.to_ascii_lowercase())
        .collect();
    let can_write = roles.iter().any(|role| {
        role.contains("write")
            || role.contains("rollup")
            || role.contains("transform")
            || role.contains("manage")
            || role == "index_management"
            || role == "all_access"
    });
    if can_write {
        Ok(())
    } else {
        Err(format!(
            "principal [{}] is not authorized for rollup/transform write operations with roles {:?}",
            sec.principal.username, roles
        ))
    }
}

fn ensure_owner(
    sec: &SecurityContext,
    creator_username: &str,
    kind: &str,
    id: &str,
) -> Result<(), String> {
    if is_admin(sec) || sec.principal.username == creator_username {
        Ok(())
    } else {
        Err(format!(
            "principal [{}] is not authorized to modify {kind} [{id}] owned by [{creator_username}]",
            sec.principal.username
        ))
    }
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
