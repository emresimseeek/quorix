//! All 38 OpenSearch 3.10.1 ISM REST operations exposed through `PluginRouter`.

#![deny(unsafe_code)]

use std::sync::Arc;

use quorix_common::{BoxFuture, OpenSearchErrorEnvelope, QuorixError, SecurityContext};

use super::engine::{
    ChangePolicyRequest, IncludeStateFilter, IsmEngine, parse_json_body, parse_policy_json,
};
use super::json::{JsonValue, parse_json};
use super::policy::IsmPolicy;
use crate::job_user::JobUser;
use crate::router::{
    OPENSEARCH_COMPAT_VERSION, PluginKind, PluginMetadata, PluginRequest, PluginResponse,
    PluginRoute, PluginRouter,
};
use crate::snapshot::{SM_API_OPERATIONS, SmEngine};

/// Exact `(METHOD, PATH)` table of all 38 OpenSearch 3.10.1 ISM endpoints, including
/// `/_plugins/_ism/*` canonical routes, `_refresh_search_analyzers`, and legacy
/// `/_opendistro/_ism/*` aliases.
pub const ISM_API_OPERATIONS: &[(&str, &str)] = &[
    ("GET", "/_plugins/_ism/policies"),
    ("PUT", "/_plugins/_ism/policies"),
    ("GET", "/_plugins/_ism/policies/{policy_id}"),
    ("PUT", "/_plugins/_ism/policies/{policy_id}"),
    ("DELETE", "/_plugins/_ism/policies/{policy_id}"),
    ("HEAD", "/_plugins/_ism/policies/{policy_id}"),
    ("POST", "/_plugins/_ism/add"),
    ("POST", "/_plugins/_ism/add/{index}"),
    ("POST", "/_plugins/_ism/remove"),
    ("POST", "/_plugins/_ism/remove/{index}"),
    ("POST", "/_plugins/_ism/change_policy"),
    ("POST", "/_plugins/_ism/change_policy/{index}"),
    ("GET", "/_plugins/_ism/explain"),
    ("POST", "/_plugins/_ism/explain"),
    ("GET", "/_plugins/_ism/explain/{index}"),
    ("POST", "/_plugins/_ism/explain/{index}"),
    ("POST", "/_plugins/_ism/retry"),
    ("POST", "/_plugins/_ism/retry/{index}"),
    ("POST", "/_plugins/_refresh_search_analyzers/{index}"),
    ("GET", "/_opendistro/_ism/policies"),
    ("PUT", "/_opendistro/_ism/policies"),
    ("GET", "/_opendistro/_ism/policies/{policy_id}"),
    ("PUT", "/_opendistro/_ism/policies/{policy_id}"),
    ("DELETE", "/_opendistro/_ism/policies/{policy_id}"),
    ("HEAD", "/_opendistro/_ism/policies/{policy_id}"),
    ("POST", "/_opendistro/_ism/add"),
    ("POST", "/_opendistro/_ism/add/{index}"),
    ("POST", "/_opendistro/_ism/remove"),
    ("POST", "/_opendistro/_ism/remove/{index}"),
    ("POST", "/_opendistro/_ism/change_policy"),
    ("POST", "/_opendistro/_ism/change_policy/{index}"),
    ("GET", "/_opendistro/_ism/explain"),
    ("POST", "/_opendistro/_ism/explain"),
    ("GET", "/_opendistro/_ism/explain/{index}"),
    ("POST", "/_opendistro/_ism/explain/{index}"),
    ("POST", "/_opendistro/_ism/retry"),
    ("POST", "/_opendistro/_ism/retry/{index}"),
    ("POST", "/_opendistro/_refresh_search_analyzers/{index}"),
];

/// Action that the permission of a user to manage an index with a policy is checked with.
pub const MANAGED_INDEX_ACTION: &str = "indices:admin/opensearch/ism/managedindex";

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
    format!("ism.{}.{}", method.to_ascii_lowercase(), trimmed)
}

/// Compiled-in ISM + Snapshot Management (SM) [`PluginRouter`] implementation.
pub struct IsmPluginRouter {
    engine: Arc<IsmEngine>,
    sm_engine: Arc<SmEngine>,
}

impl std::fmt::Debug for IsmPluginRouter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("IsmPluginRouter")
            .field(
                "routes",
                &(ISM_API_OPERATIONS.len() + SM_API_OPERATIONS.len()),
            )
            .field("engine", &self.engine)
            .field("sm_engine", &self.sm_engine)
            .finish()
    }
}

impl Default for IsmPluginRouter {
    fn default() -> Self {
        Self::new(IsmEngine::in_memory_default())
    }
}

impl IsmPluginRouter {
    /// Creates an ISM router backed by `engine` and a default [`SmEngine`].
    #[must_use]
    pub fn new(engine: Arc<IsmEngine>) -> Self {
        Self {
            engine,
            sm_engine: Arc::new(SmEngine::default()),
        }
    }

    /// Creates an ISM router backed by explicit ISM and SM engines.
    #[must_use]
    pub fn with_sm_engine(engine: Arc<IsmEngine>, sm_engine: Arc<SmEngine>) -> Self {
        Self { engine, sm_engine }
    }

    /// Returns the underlying ISM engine.
    #[must_use]
    pub fn engine(&self) -> Arc<IsmEngine> {
        Arc::clone(&self.engine)
    }

    /// Returns the underlying Snapshot Management engine.
    #[must_use]
    pub fn sm_engine(&self) -> Arc<SmEngine> {
        Arc::clone(&self.sm_engine)
    }
}

impl PluginRouter for IsmPluginRouter {
    fn metadata(&self) -> PluginMetadata {
        PluginMetadata {
            name: "ism".to_owned(),
            component: "opensearch-index-management".to_owned(),
            version: OPENSEARCH_COMPAT_VERSION.to_owned(),
            description: "OpenSearch Index State Management plugin".to_owned(),
            kind: PluginKind::CompiledIn,
            feature_flag: Some("plugin-ism".to_owned()),
            namespaces: vec!["/_plugins/_ism".to_owned(), "/_plugins/_sm".to_owned()],
            classname: "org.opensearch.indexmanagement.IndexManagementPlugin".to_owned(),
            extended_plugins: Vec::new(),
            has_native_controller: false,
        }
    }

    fn export_state(&self) -> Option<String> {
        let mut root = parse_json(&self.engine.export_state()).ok()?;
        root.insert("sm", JsonValue::string(self.sm_engine.export_state()));
        Some(root.to_json_string())
    }

    fn import_state(&self, state: &str) -> Result<(), QuorixError> {
        self.engine
            .import_state(state)
            .map_err(|reason| QuorixError::IllegalArgument { reason })?;
        if let Some(sm) = parse_json(state)
            .ok()
            .and_then(|v| v.get_str("sm").map(str::to_owned))
        {
            self.sm_engine
                .import_state(&sm)
                .map_err(|reason| QuorixError::IllegalArgument { reason })?;
        }
        Ok(())
    }

    fn routes(&self) -> Vec<PluginRoute> {
        let mut routes: Vec<PluginRoute> = ISM_API_OPERATIONS
            .iter()
            .map(|(method, path)| PluginRoute::new(*method, *path, operation_id(method, path)))
            .collect();
        routes.extend(
            SM_API_OPERATIONS
                .iter()
                .map(|(method, path)| PluginRoute::new(*method, *path, operation_id(method, path))),
        );
        routes
    }

    fn handle<'a>(
        &'a self,
        req: PluginRequest,
        sec: &'a SecurityContext,
    ) -> BoxFuture<'a, Result<PluginResponse, QuorixError>> {
        Box::pin(async move { Ok(self.dispatch_request(req, sec)) })
    }

    fn post_restore_hook<'a>(
        &'a self,
        index_name: &'a str,
    ) -> BoxFuture<'a, Result<(), QuorixError>> {
        self.engine.post_restore_auto_attach(index_name);
        Box::pin(async { Ok(()) })
    }
}

impl IsmPluginRouter {
    fn dispatch_request(&self, req: PluginRequest, sec: &SecurityContext) -> PluginResponse {
        let method = req.method.to_ascii_uppercase();
        let path = req.path.trim_end_matches('/').to_owned();
        let read_only = matches!(method.as_str(), "GET" | "HEAD") || path.contains("/explain");
        if let Err(reason) = authorize(sec, read_only) {
            return error_response(403, "security_exception", &reason);
        }
        if path.starts_with("/_plugins/_sm/") {
            return self.sm_engine.handle_request_as(&req, JobUser::of(sec));
        }
        let op = match parse_operation(&method, &path, &req.path_params) {
            Ok(op) => op,
            Err(response) => return response,
        };
        match op {
            IsmOp::ListPolicies => self.handle_list_policies(),
            IsmOp::PutPolicyNoId => self.handle_put_policy(None, &req, sec),
            IsmOp::GetPolicy(id) => self.handle_get_policy(&id),
            IsmOp::PutPolicy(id) => self.handle_put_policy(Some(&id), &req, sec),
            IsmOp::DeletePolicy(id) => self.handle_delete_policy(&id, &req),
            IsmOp::ExistsPolicy(id) => {
                if self.engine.get_policy(&id).is_some() {
                    PluginResponse::json(200, Vec::new())
                } else {
                    PluginResponse::json(404, Vec::new())
                }
            }
            IsmOp::Add(index) => self.handle_add(index, &req, sec),
            IsmOp::Remove(index) => self.handle_remove(index, &req),
            IsmOp::ChangePolicy(index) => self.handle_change_policy(index, &req, sec),
            IsmOp::Explain(index) => self.handle_explain(index),
            IsmOp::Retry(index) => self.handle_retry(index, &req, sec),
            IsmOp::RefreshAnalyzers(index) => self.handle_refresh_analyzers(&index),
        }
    }

    fn handle_list_policies(&self) -> PluginResponse {
        let policies = self.engine.list_policies();
        let mut body = JsonValue::object();
        body.insert(
            "policies",
            JsonValue::Array(policies.iter().map(IsmPolicy::to_envelope_json).collect()),
        );
        body.insert("total_policies", JsonValue::u64(policies.len() as u64));
        json_response(200, &body)
    }

    fn handle_put_policy(
        &self,
        path_id: Option<&str>,
        req: &PluginRequest,
        sec: &SecurityContext,
    ) -> PluginResponse {
        let parsed_body = match parse_json_body(&req.body) {
            Ok(value) => value,
            Err(reason) => return error_response(400, "parsing_exception", &reason),
        };
        let body_id = parsed_body.get_str("policy_id").or_else(|| {
            parsed_body
                .get("policy")
                .and_then(|inner| inner.get_str("policy_id"))
        });
        let policy_id = path_id
            .map(str::to_owned)
            .or_else(|| req.query.get("policy_id").cloned())
            .or_else(|| body_id.map(str::to_owned));
        let Some(policy_id) = policy_id.filter(|id| !id.trim().is_empty()) else {
            return error_response(
                400,
                "illegal_argument_exception",
                "policy_id is required for this endpoint",
            );
        };
        let if_seq_no = match optional_query_u64(req, "if_seq_no") {
            Ok(value) => value,
            Err(reason) => return error_response(400, "illegal_argument_exception", &reason),
        };
        let if_primary_term = match optional_query_u64(req, "if_primary_term") {
            Ok(value) => value,
            Err(reason) => return error_response(400, "illegal_argument_exception", &reason),
        };
        let now_ms = self.engine.clock_now_ms();
        let policy = match parse_policy_json(&req.body, Some(&policy_id), now_ms) {
            Ok(policy) => policy,
            Err(reason) => return error_response(400, "parsing_exception", &reason),
        };
        match self.engine.put_policy_as(
            &policy_id,
            policy,
            if_seq_no,
            if_primary_term,
            JobUser::of(sec),
        ) {
            Ok(result) => {
                let status = if result.created { 201 } else { 200 };
                json_response(status, &result.policy.to_envelope_json())
            }
            Err(QuorixError::ResourceNotFound { .. }) => error_response(
                404,
                "status_exception",
                &format!("Policy {policy_id} is not found"),
            ),
            Err(err) => quorix_error(&err),
        }
    }

    fn handle_get_policy(&self, policy_id: &str) -> PluginResponse {
        match self.engine.get_policy(policy_id) {
            Some(policy) => json_response(200, &policy.to_envelope_json()),
            None => error_response(404, "status_exception", "Policy not found"),
        }
    }

    fn handle_delete_policy(&self, policy_id: &str, req: &PluginRequest) -> PluginResponse {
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
            .delete_policy(policy_id, if_seq_no, if_primary_term)
        {
            Ok(policy) => {
                let mut body = JsonValue::object();
                body.insert("_id", JsonValue::string(&policy.policy_id));
                body.insert("_version", JsonValue::u64(policy.seq_no + 1));
                body.insert("_seq_no", JsonValue::u64(policy.seq_no));
                body.insert("_primary_term", JsonValue::u64(policy.primary_term));
                body.insert("result", JsonValue::string("deleted"));
                json_response(200, &body)
            }
            Err(QuorixError::ResourceNotFound { .. }) => error_response(
                404,
                "status_exception",
                &format!("Policy {policy_id} is not found"),
            ),
            Err(err) => quorix_error(&err),
        }
    }

    fn handle_add(
        &self,
        path_index: Option<String>,
        req: &PluginRequest,
        sec: &SecurityContext,
    ) -> PluginResponse {
        let body = match parse_json_body(&req.body) {
            Ok(value) => value,
            Err(reason) => return error_response(400, "parsing_exception", &reason),
        };
        let Some(policy_id) = body.get_str("policy_id").map(str::to_owned) else {
            return error_response(
                400,
                "illegal_argument_exception",
                "policy_id is required in request body",
            );
        };
        let indices = match indices_from_request(path_index, &body) {
            Ok(indices) => indices,
            Err(reason) => return error_response(400, "illegal_argument_exception", &reason),
        };
        let result = self
            .engine
            .attach_policy_as(&indices, &policy_id, Some(sec));
        json_response(200, &result.to_json())
    }

    fn handle_remove(&self, path_index: Option<String>, req: &PluginRequest) -> PluginResponse {
        let body = match parse_json_body(&req.body) {
            Ok(value) => value,
            Err(reason) => return error_response(400, "parsing_exception", &reason),
        };
        let indices = match indices_from_request(path_index, &body) {
            Ok(indices) => indices,
            Err(reason) => return error_response(400, "illegal_argument_exception", &reason),
        };
        let result = self.engine.remove_policy_from_indices(&indices);
        json_response(200, &result.to_json())
    }

    fn handle_change_policy(
        &self,
        path_index: Option<String>,
        req: &PluginRequest,
        sec: &SecurityContext,
    ) -> PluginResponse {
        let body = match parse_json_body(&req.body) {
            Ok(value) => value,
            Err(reason) => return error_response(400, "parsing_exception", &reason),
        };
        let Some(policy_id) = body.get_str("policy_id").map(str::to_owned) else {
            return error_response(
                400,
                "illegal_argument_exception",
                "policy_id is required in request body",
            );
        };
        let indices = match indices_from_request(path_index, &body) {
            Ok(indices) => indices,
            Err(reason) => return error_response(400, "illegal_argument_exception", &reason),
        };
        if let Some(denied) = self.denied_index(sec, &indices) {
            return denied;
        }
        let mut include = Vec::new();
        if let Some(items) = body.get("include") {
            let Some(array) = items.as_array() else {
                return error_response(
                    400,
                    "illegal_argument_exception",
                    "include must be an array",
                );
            };
            for item in array {
                if let Some(state_name) = item.as_str() {
                    include.push(IncludeStateFilter {
                        state: Some(state_name.to_owned()),
                        policy_id: None,
                    });
                } else if item.as_object().is_some() {
                    include.push(IncludeStateFilter {
                        state: item.get_str("state").map(str::to_owned),
                        policy_id: item.get_str("policy_id").map(str::to_owned),
                    });
                } else {
                    return error_response(
                        400,
                        "illegal_argument_exception",
                        "include entries must be strings or objects",
                    );
                }
            }
        }
        let immediate = body.get_bool("immediate").unwrap_or(false)
            || req
                .query
                .get("immediate")
                .is_some_and(|value| value.eq_ignore_ascii_case("true"))
            || body
                .get_str("mode")
                .is_some_and(|mode| mode.eq_ignore_ascii_case("immediate"));
        let request = ChangePolicyRequest {
            policy_id,
            state: body.get_str("state").map(str::to_owned),
            include,
            immediate,
        };
        let result = self.engine.change_policy_as(&indices, &request, Some(sec));
        json_response(200, &result.to_json())
    }

    /// The answer for a requester who may not manage one of `indices`, as OpenSearch gives it.
    fn denied_index(&self, sec: &SecurityContext, indices: &[String]) -> Option<PluginResponse> {
        let backend = self.engine.backend();
        indices
            .iter()
            .any(|index| !backend.may_manage(sec, index))
            .then(|| {
                error_response(
                    403,
                    "security_exception",
                    &format!(
                        "User doesn't have required index permissions on one or more requested indices: no permissions for [{}] and User [name={}, backend_roles=[{}], requestedTenant=null]",
                        MANAGED_INDEX_ACTION,
                        sec.principal.username,
                        sec.principal.backend_roles.join(", ")
                    ),
                )
            })
    }

    fn handle_explain(&self, index: Option<String>) -> PluginResponse {
        let body = self.engine.explain_json(index.as_deref());
        json_response(200, &body)
    }

    fn handle_retry(
        &self,
        path_index: Option<String>,
        req: &PluginRequest,
        sec: &SecurityContext,
    ) -> PluginResponse {
        let body = match parse_json_body(&req.body) {
            Ok(value) => value,
            Err(reason) => return error_response(400, "parsing_exception", &reason),
        };
        let indices = match indices_from_request(path_index, &body) {
            Ok(indices) => indices,
            Err(reason) => return error_response(400, "illegal_argument_exception", &reason),
        };
        if let Some(denied) = self.denied_index(sec, &indices) {
            return denied;
        }
        let result = self.engine.retry_indices(&indices);
        json_response(200, &result.to_json())
    }

    fn handle_refresh_analyzers(&self, index: &str) -> PluginResponse {
        let indices = vec![index.to_owned()];
        let result = self.engine.refresh_search_analyzers(&indices);
        let total = result.updated_indices + result.failed_indices.len();
        let mut shards = JsonValue::object();
        shards.insert("total", JsonValue::u64(total as u64));
        shards.insert("successful", JsonValue::u64(result.updated_indices as u64));
        shards.insert("failed", JsonValue::u64(result.failed_indices.len() as u64));
        let mut body = JsonValue::object();
        body.insert(
            "acknowledged",
            JsonValue::Bool(result.failed_indices.is_empty()),
        );
        body.insert("_shards", shards);
        json_response(200, &body)
    }
}

enum IsmOp {
    ListPolicies,
    PutPolicyNoId,
    GetPolicy(String),
    PutPolicy(String),
    DeletePolicy(String),
    ExistsPolicy(String),
    Add(Option<String>),
    Remove(Option<String>),
    ChangePolicy(Option<String>),
    Explain(Option<String>),
    Retry(Option<String>),
    RefreshAnalyzers(String),
}

fn parse_operation(
    method: &str,
    path: &str,
    path_params: &std::collections::BTreeMap<String, String>,
) -> Result<IsmOp, PluginResponse> {
    if let Some(index) = path.strip_prefix("/_plugins/_refresh_search_analyzers/") {
        return Ok(IsmOp::RefreshAnalyzers(index.to_owned()));
    }
    if let Some(index) = path.strip_prefix("/_opendistro/_refresh_search_analyzers/") {
        return Ok(IsmOp::RefreshAnalyzers(index.to_owned()));
    }
    let suffix = path
        .strip_prefix("/_plugins/_ism")
        .or_else(|| path.strip_prefix("/_opendistro/_ism"))
        .ok_or_else(|| error_response(404, "resource_not_found_exception", "unknown ISM path"))?;
    let segments: Vec<&str> = suffix
        .trim_matches('/')
        .split('/')
        .filter(|segment| !segment.is_empty())
        .collect();
    let param = |name: &str, fallback_idx: usize| -> Option<String> {
        path_params
            .get(name)
            .cloned()
            .or_else(|| segments.get(fallback_idx).map(|s| (*s).to_owned()))
    };
    let op = match (method, segments.as_slice()) {
        ("GET", ["policies"]) => IsmOp::ListPolicies,
        ("PUT", ["policies"]) => IsmOp::PutPolicyNoId,
        ("GET", ["policies", _]) => IsmOp::GetPolicy(param("policy_id", 1).unwrap_or_default()),
        ("PUT", ["policies", _]) => IsmOp::PutPolicy(param("policy_id", 1).unwrap_or_default()),
        ("DELETE", ["policies", _]) => {
            IsmOp::DeletePolicy(param("policy_id", 1).unwrap_or_default())
        }
        ("HEAD", ["policies", _]) => IsmOp::ExistsPolicy(param("policy_id", 1).unwrap_or_default()),
        ("POST", ["add"]) => IsmOp::Add(None),
        ("POST", ["add", _]) => IsmOp::Add(Some(param("index", 1).unwrap_or_default())),
        ("POST", ["remove"]) => IsmOp::Remove(None),
        ("POST", ["remove", _]) => IsmOp::Remove(Some(param("index", 1).unwrap_or_default())),
        ("POST", ["change_policy"]) => IsmOp::ChangePolicy(None),
        ("POST", ["change_policy", _]) => {
            IsmOp::ChangePolicy(Some(param("index", 1).unwrap_or_default()))
        }
        ("GET" | "POST", ["explain"]) => IsmOp::Explain(None),
        ("GET" | "POST", ["explain", _]) => {
            IsmOp::Explain(Some(param("index", 1).unwrap_or_default()))
        }
        ("POST", ["retry"]) => IsmOp::Retry(None),
        ("POST", ["retry", _]) => IsmOp::Retry(Some(param("index", 1).unwrap_or_default())),
        _ => {
            return Err(error_response(
                404,
                "resource_not_found_exception",
                &format!("unsupported ISM operation {method} {path}"),
            ));
        }
    };
    Ok(op)
}

fn indices_from_request(
    path_index: Option<String>,
    body: &JsonValue,
) -> Result<Vec<String>, String> {
    if let Some(index) = path_index {
        if index.is_empty() {
            return Err("index path parameter must not be empty".to_owned());
        }
        return Ok(vec![index]);
    }
    let Some(items) = body.get("indices") else {
        return Err(
            "indices array is required when no index path parameter is supplied".to_owned(),
        );
    };
    let Some(array) = items.as_array() else {
        return Err("indices must be an array of strings".to_owned());
    };
    let mut indices = Vec::with_capacity(array.len());
    for item in array {
        let text = item
            .as_str()
            .ok_or_else(|| "indices entries must be strings".to_owned())?;
        indices.push(text.to_owned());
    }
    if indices.is_empty() {
        return Err("indices array must not be empty".to_owned());
    }
    Ok(indices)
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
    if sec.principal.username.is_empty()
        && sec.principal.roles.is_empty()
        && sec.principal.backend_roles.is_empty()
        && sec.is_unrestricted()
    {
        return Ok(());
    }
    let mut roles: Vec<String> = sec
        .principal
        .roles
        .iter()
        .chain(sec.principal.backend_roles.iter())
        .map(|role| role.to_ascii_lowercase())
        .collect();
    if roles.is_empty() && sec.is_unrestricted() && sec.principal.username.is_empty() {
        return Ok(());
    }
    let admin = [
        "all_access",
        "admin",
        "security_manager",
        "ism_admin",
        "manage_ism",
        "cluster_manager",
    ];
    if roles.iter().any(|role| admin.contains(&role.as_str())) {
        return Ok(());
    }
    if read_only {
        let readers = ["read", "viewer", "ism_read", "readonly", "read_only"];
        if roles.iter().any(|role| readers.contains(&role.as_str())) {
            return Ok(());
        }
    }
    roles.sort();
    Err(format!(
        "principal [{}] is not authorized for ISM operations with roles {:?}",
        sec.principal.username, roles
    ))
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_policy_returns_status_exception() {
        let router = IsmPluginRouter::default();
        let sec = SecurityContext::unrestricted();
        let get = router.dispatch_request(
            PluginRequest {
                method: "GET".to_owned(),
                path: "/_plugins/_ism/policies/missing".to_owned(),
                query: Default::default(),
                path_params: Default::default(),
                headers: Default::default(),
                body: Vec::new(),
            },
            &sec,
        );
        assert_eq!(get.status, 404);
        let body = String::from_utf8(get.body).expect("utf8");
        assert!(body.contains("\"status_exception\""), "{body}");
        assert!(body.contains("\"Policy not found\""), "{body}");

        let del = router.dispatch_request(
            PluginRequest {
                method: "DELETE".to_owned(),
                path: "/_plugins/_ism/policies/missing".to_owned(),
                query: Default::default(),
                path_params: Default::default(),
                headers: Default::default(),
                body: Vec::new(),
            },
            &sec,
        );
        assert_eq!(del.status, 404);
        let body = String::from_utf8(del.body).expect("utf8");
        assert!(body.contains("\"status_exception\""), "{body}");
        assert!(body.contains("\"Policy missing is not found\""), "{body}");
    }
}
