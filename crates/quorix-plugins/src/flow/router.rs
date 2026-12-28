//! All 12 OpenSearch 3.10.1 Flow Framework REST operations exposed through `PluginRouter`.

#![deny(unsafe_code)]

use std::collections::BTreeMap;
use std::sync::Arc;

use quorix_common::{BoxFuture, QuorixError, SecurityContext};

use super::dag::WorkflowTemplate;
use super::engine::{AllowDeleteFilter, FlowEngine, StoredWorkflow, WorkflowState};
use super::json::{FlowJson, parse_json_body};
use super::steps::{FLOW_WORKFLOW_STEPS, FlowError, authorize_flow};
use crate::router::{
    OPENSEARCH_COMPAT_VERSION, PluginKind, PluginMetadata, PluginRequest, PluginResponse,
    PluginRoute, PluginRouter,
};

const WORKFLOW_SEARCH_INDEX: &str = ".plugins-flow-framework-templates";
const STATE_SEARCH_INDEX: &str = ".plugins-flow-framework-state";

/// Exact `(METHOD, PATH)` table of all 12 OpenSearch 3.10.1 Flow Framework endpoints.
pub const FLOW_FRAMEWORK_API_OPERATIONS: &[(&str, &str)] = &[
    ("POST", "/_plugins/_flow_framework/workflow"),
    ("GET", "/_plugins/_flow_framework/workflow/_search"),
    ("POST", "/_plugins/_flow_framework/workflow/_search"),
    ("GET", "/_plugins/_flow_framework/workflow/_steps"),
    ("GET", "/_plugins/_flow_framework/workflow/state/_search"),
    ("POST", "/_plugins/_flow_framework/workflow/state/_search"),
    ("GET", "/_plugins/_flow_framework/workflow/{workflow_id}"),
    ("PUT", "/_plugins/_flow_framework/workflow/{workflow_id}"),
    ("DELETE", "/_plugins/_flow_framework/workflow/{workflow_id}"),
    (
        "POST",
        "/_plugins/_flow_framework/workflow/{workflow_id}/_deprovision",
    ),
    (
        "POST",
        "/_plugins/_flow_framework/workflow/{workflow_id}/_provision",
    ),
    (
        "GET",
        "/_plugins/_flow_framework/workflow/{workflow_id}/_status",
    ),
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
    format!(
        "flow.{}.{}",
        method.to_ascii_lowercase(),
        normalized.trim_matches('.')
    )
}

/// Compiled-in Flow Framework [`PluginRouter`] implementation.
pub struct FlowFrameworkPluginRouter {
    engine: Arc<FlowEngine>,
}

impl std::fmt::Debug for FlowFrameworkPluginRouter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FlowFrameworkPluginRouter")
            .field("routes", &FLOW_FRAMEWORK_API_OPERATIONS.len())
            .field("engine", &self.engine)
            .finish()
    }
}

impl Default for FlowFrameworkPluginRouter {
    fn default() -> Self {
        Self::in_memory_default()
    }
}

impl FlowFrameworkPluginRouter {
    /// Creates a router backed by `engine`.
    #[must_use]
    pub fn new(engine: Arc<FlowEngine>) -> Self {
        Self { engine }
    }

    /// Creates an in-memory Flow Framework router with the built-in step backend.
    #[must_use]
    pub fn in_memory_default() -> Self {
        Self::new(Arc::new(FlowEngine::in_memory_default()))
    }

    /// Returns the underlying [`FlowEngine`].
    #[must_use]
    pub fn engine(&self) -> Arc<FlowEngine> {
        Arc::clone(&self.engine)
    }
}

impl PluginRouter for FlowFrameworkPluginRouter {
    fn metadata(&self) -> PluginMetadata {
        PluginMetadata {
            name: "flow-framework".to_owned(),
            component: "opensearch-flow-framework".to_owned(),
            version: OPENSEARCH_COMPAT_VERSION.to_owned(),
            description: "OpenSearch Flow Framework plugin".to_owned(),
            kind: PluginKind::CompiledIn,
            feature_flag: Some("plugin-flow".to_owned()),
            namespaces: vec!["/_plugins/_flow_framework".to_owned()],
            classname: "org.opensearch.flowframework.FlowFrameworkPlugin".to_owned(),
            extended_plugins: Vec::new(),
            has_native_controller: false,
        }
    }

    fn routes(&self) -> Vec<PluginRoute> {
        FLOW_FRAMEWORK_API_OPERATIONS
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
            parse_operation(&method, &req.path),
            Ok(FlowOp::SearchWorkflows | FlowOp::SearchState)
        )
    }

    fn handle<'a>(
        &'a self,
        req: PluginRequest,
        sec: &'a SecurityContext,
    ) -> BoxFuture<'a, Result<PluginResponse, QuorixError>> {
        Box::pin(async move { Ok(self.dispatch_request(req, sec).await) })
    }
}

enum FlowOp {
    CreateWorkflow,
    SearchWorkflows,
    GetSteps,
    SearchState,
    GetWorkflow(String),
    UpdateWorkflow(String),
    DeleteWorkflow(String),
    Provision(String),
    Deprovision(String),
    Status(String),
}

impl FlowOp {
    const fn is_read_only(&self) -> bool {
        matches!(
            self,
            Self::SearchWorkflows
                | Self::GetSteps
                | Self::SearchState
                | Self::GetWorkflow(_)
                | Self::Status(_)
        )
    }
}

impl FlowFrameworkPluginRouter {
    async fn dispatch_request(&self, req: PluginRequest, sec: &SecurityContext) -> PluginResponse {
        let method = req.method.to_ascii_uppercase();
        let path = req.path.trim_end_matches('/').to_owned();
        let op = match parse_operation(&method, &path) {
            Ok(op) => op,
            Err(resp) => return resp,
        };
        if let Err(reason) = authorize_flow(sec, op.is_read_only()) {
            return error_response(403, "security_exception", &reason);
        }
        match op {
            FlowOp::CreateWorkflow => self.handle_create_workflow(req, sec).await,
            FlowOp::SearchWorkflows => self.search_workflows(&req),
            FlowOp::GetSteps => self.handle_get_steps(),
            FlowOp::SearchState => self.search_states(&req),
            FlowOp::GetWorkflow(id) => self.handle_get_workflow(&id),
            FlowOp::UpdateWorkflow(id) => self.handle_update_workflow(&id, &req, sec),
            FlowOp::DeleteWorkflow(id) => self.handle_delete_workflow(&id, &req, sec),
            FlowOp::Provision(id) => self.handle_provision(&id, sec).await,
            FlowOp::Deprovision(id) => self.handle_deprovision(&id, &req, sec).await,
            FlowOp::Status(id) => self.handle_status(&id),
        }
    }

    async fn handle_create_workflow(
        &self,
        req: PluginRequest,
        sec: &SecurityContext,
    ) -> PluginResponse {
        let provision = match query_bool(&req, "provision") {
            Ok(value) => value,
            Err(err) => return flow_error_response(err),
        };
        let body = match parse_json_body(&req.body) {
            Ok(value) => value,
            Err(err) => return error_response(400, "parsing_exception", &err),
        };
        let template = match WorkflowTemplate::from_json(&body) {
            Ok(template) => template,
            Err(err) => return error_response(400, "illegal_argument_exception", &err),
        };
        let stored = match self.engine.create_workflow(template, sec) {
            Ok(stored) => stored,
            Err(err) => return flow_error_response(err),
        };
        if provision {
            match self
                .engine
                .provision_workflow(&stored.workflow_id, sec)
                .await
            {
                Ok(state) => {
                    let mut resp = BTreeMap::new();
                    resp.insert(
                        "workflow_id".to_owned(),
                        FlowJson::string(&stored.workflow_id),
                    );
                    resp.insert("result".to_owned(), FlowJson::string("created"));
                    resp.insert("provisioned".to_owned(), FlowJson::Bool(true));
                    if let FlowJson::Object(state_obj) = state.to_json() {
                        for (key, value) in state_obj {
                            resp.insert(key, value);
                        }
                    }
                    json_response(201, &FlowJson::Object(resp))
                }
                Err(err) => flow_error_response(err),
            }
        } else {
            let mut resp = BTreeMap::new();
            resp.insert(
                "workflow_id".to_owned(),
                FlowJson::string(&stored.workflow_id),
            );
            resp.insert("result".to_owned(), FlowJson::string("created"));
            json_response(201, &FlowJson::Object(resp))
        }
    }

    fn handle_get_workflow(&self, workflow_id: &str) -> PluginResponse {
        match self.engine.get_workflow(workflow_id) {
            Some(workflow) => json_response(200, &workflow.to_json()),
            None => error_response(
                404,
                "resource_not_found_exception",
                &format!("workflow [{workflow_id}] not found"),
            ),
        }
    }

    fn handle_update_workflow(
        &self,
        workflow_id: &str,
        req: &PluginRequest,
        sec: &SecurityContext,
    ) -> PluginResponse {
        let body = match parse_json_body(&req.body) {
            Ok(value) => value,
            Err(err) => return error_response(400, "parsing_exception", &err),
        };
        let template = match WorkflowTemplate::from_json(&body) {
            Ok(template) => template,
            Err(err) => return error_response(400, "illegal_argument_exception", &err),
        };
        match self.engine.update_workflow(workflow_id, template, sec) {
            Ok(stored) => {
                let mut resp = BTreeMap::new();
                resp.insert(
                    "workflow_id".to_owned(),
                    FlowJson::string(&stored.workflow_id),
                );
                resp.insert("result".to_owned(), FlowJson::string("updated"));
                json_response(200, &FlowJson::Object(resp))
            }
            Err(err) => flow_error_response(err),
        }
    }

    fn handle_delete_workflow(
        &self,
        workflow_id: &str,
        req: &PluginRequest,
        sec: &SecurityContext,
    ) -> PluginResponse {
        let clear_status = match query_bool(req, "clear_status") {
            Ok(value) => value,
            Err(err) => return flow_error_response(err),
        };
        match self.engine.delete_workflow(workflow_id, clear_status, sec) {
            Ok(()) => {
                let mut resp = BTreeMap::new();
                resp.insert("workflow_id".to_owned(), FlowJson::string(workflow_id));
                resp.insert("result".to_owned(), FlowJson::string("deleted"));
                if clear_status {
                    resp.insert("cleared_status".to_owned(), FlowJson::Bool(true));
                }
                json_response(200, &FlowJson::Object(resp))
            }
            Err(err) => flow_error_response(err),
        }
    }

    fn handle_get_steps(&self) -> PluginResponse {
        let mut steps = BTreeMap::new();
        for descriptor in FLOW_WORKFLOW_STEPS {
            let mut entry = BTreeMap::new();
            entry.insert("name".to_owned(), FlowJson::string(descriptor.name));
            entry.insert(
                "description".to_owned(),
                FlowJson::string(descriptor.description),
            );
            entry.insert(
                "inputs".to_owned(),
                FlowJson::Array(
                    descriptor
                        .inputs
                        .iter()
                        .map(|input| FlowJson::string(*input))
                        .collect(),
                ),
            );
            if let Some(deprovision_step) = descriptor.deprovision_step {
                entry.insert(
                    "deprovision_step".to_owned(),
                    FlowJson::string(deprovision_step),
                );
            }
            steps.insert(descriptor.name.to_owned(), FlowJson::Object(entry));
        }
        let mut resp = BTreeMap::new();
        resp.insert("workflow_steps".to_owned(), FlowJson::Object(steps));
        json_response(200, &FlowJson::Object(resp))
    }

    fn handle_status(&self, workflow_id: &str) -> PluginResponse {
        match self.engine.get_state(workflow_id) {
            Some(state) => json_response(200, &state.to_json()),
            None => error_response(
                404,
                "resource_not_found_exception",
                &format!("workflow state [{workflow_id}] not found"),
            ),
        }
    }

    async fn handle_provision(&self, workflow_id: &str, sec: &SecurityContext) -> PluginResponse {
        match self.engine.provision_workflow(workflow_id, sec).await {
            Ok(state) => json_response(200, &state.to_json()),
            Err(err) => flow_error_response(err),
        }
    }

    async fn handle_deprovision(
        &self,
        workflow_id: &str,
        req: &PluginRequest,
        sec: &SecurityContext,
    ) -> PluginResponse {
        let body = match parse_json_body(&req.body) {
            Ok(value) => value,
            Err(err) => return error_response(400, "parsing_exception", &err),
        };
        let filter = if let Some(value) = body.get("allow_delete") {
            match AllowDeleteFilter::from_json(value) {
                Ok(filter) => filter,
                Err(err) => return flow_error_response(err),
            }
        } else {
            match AllowDeleteFilter::parse(req.query.get("allow_delete").map(String::as_str)) {
                Ok(filter) => filter,
                Err(err) => return flow_error_response(err),
            }
        };
        match self
            .engine
            .deprovision_workflow(workflow_id, filter, sec)
            .await
        {
            Ok(state) => json_response(200, &state.to_json()),
            Err(err) => flow_error_response(err),
        }
    }

    fn search_workflows(&self, req: &PluginRequest) -> PluginResponse {
        let docs: Vec<(String, FlowJson)> = self
            .engine
            .list_workflows()
            .into_iter()
            .map(|workflow: StoredWorkflow| {
                let id = workflow.workflow_id.clone();
                (id, workflow.to_json())
            })
            .collect();
        search_collection(req, WORKFLOW_SEARCH_INDEX, docs)
    }

    fn search_states(&self, req: &PluginRequest) -> PluginResponse {
        let docs: Vec<(String, FlowJson)> = self
            .engine
            .list_states()
            .into_iter()
            .map(|state: WorkflowState| {
                let id = state.workflow_id.clone();
                (id, state.to_json())
            })
            .collect();
        search_collection(req, STATE_SEARCH_INDEX, docs)
    }
}

fn parse_operation(method: &str, path: &str) -> Result<FlowOp, PluginResponse> {
    let segments: Vec<&str> = path.trim_matches('/').split('/').collect();
    match (method, segments.as_slice()) {
        ("POST", ["_plugins", "_flow_framework", "workflow"]) => Ok(FlowOp::CreateWorkflow),
        ("GET", ["_plugins", "_flow_framework", "workflow", "_steps"]) => Ok(FlowOp::GetSteps),
        ("GET" | "POST", ["_plugins", "_flow_framework", "workflow", "_search"]) => {
            Ok(FlowOp::SearchWorkflows)
        }
        (
            "GET" | "POST",
            [
                "_plugins",
                "_flow_framework",
                "workflow",
                "state",
                "_search",
            ],
        ) => Ok(FlowOp::SearchState),
        ("GET", ["_plugins", "_flow_framework", "workflow", workflow_id])
            if !workflow_id.is_empty() =>
        {
            Ok(FlowOp::GetWorkflow((*workflow_id).to_owned()))
        }
        ("PUT", ["_plugins", "_flow_framework", "workflow", workflow_id])
            if !workflow_id.is_empty() =>
        {
            Ok(FlowOp::UpdateWorkflow((*workflow_id).to_owned()))
        }
        ("DELETE", ["_plugins", "_flow_framework", "workflow", workflow_id])
            if !workflow_id.is_empty() =>
        {
            Ok(FlowOp::DeleteWorkflow((*workflow_id).to_owned()))
        }
        (
            "POST",
            [
                "_plugins",
                "_flow_framework",
                "workflow",
                workflow_id,
                "_provision",
            ],
        ) if !workflow_id.is_empty() => Ok(FlowOp::Provision((*workflow_id).to_owned())),
        (
            "POST",
            [
                "_plugins",
                "_flow_framework",
                "workflow",
                workflow_id,
                "_deprovision",
            ],
        ) if !workflow_id.is_empty() => Ok(FlowOp::Deprovision((*workflow_id).to_owned())),
        (
            "GET",
            [
                "_plugins",
                "_flow_framework",
                "workflow",
                workflow_id,
                "_status",
            ],
        ) if !workflow_id.is_empty() => Ok(FlowOp::Status((*workflow_id).to_owned())),
        _ => Err(error_response(
            404,
            "resource_not_found_exception",
            &format!("unsupported Flow Framework endpoint: {method} {path}"),
        )),
    }
}

fn query_bool(req: &PluginRequest, key: &str) -> Result<bool, FlowError> {
    match req.query.get(key) {
        None => Ok(false),
        Some(value) => match value.trim().to_ascii_lowercase().as_str() {
            "true" | "1" | "" => Ok(true),
            "false" | "0" => Ok(false),
            other => Err(FlowError::IllegalArgument(format!(
                "query parameter [{key}] must be a boolean, got '{other}'"
            ))),
        },
    }
}

fn search_collection(
    req: &PluginRequest,
    index: &str,
    docs: Vec<(String, FlowJson)>,
) -> PluginResponse {
    let body = match parse_json_body(&req.body) {
        Ok(value) => value,
        Err(err) => return error_response(400, "parsing_exception", &err),
    };
    let from = match paging_param(req, &body, "from", 0) {
        Ok(value) => value,
        Err(err) => return error_response(400, "illegal_argument_exception", &err),
    };
    let size = match paging_param(req, &body, "size", 10) {
        Ok(value) => value,
        Err(err) => return error_response(400, "illegal_argument_exception", &err),
    };
    let query = body.get("query").cloned().or_else(|| {
        let obj = body.as_object()?;
        if obj.keys().any(|key| {
            matches!(
                key.as_str(),
                "match_all" | "match_none" | "term" | "match" | "bool" | "ids"
            )
        }) {
            Some(body.clone())
        } else {
            None
        }
    });
    let q_lower = req
        .query
        .get("q")
        .map(|value| value.to_ascii_lowercase())
        .filter(|value| !value.is_empty());
    let filters: Vec<(String, String)> = req
        .query
        .iter()
        .filter(|(key, _)| {
            matches!(
                key.as_str(),
                "name" | "description" | "use_case" | "state" | "workflow_id"
            )
        })
        .map(|(key, value)| (key.clone(), value.clone()))
        .collect();

    let matched: Vec<(String, FlowJson)> = docs
        .into_iter()
        .filter(|(id, source)| {
            if let Some(query) = query.as_ref()
                && !matches_query(source, query)
            {
                return false;
            }
            if let Some(q) = q_lower.as_ref() {
                let haystack = source.to_json_string().to_ascii_lowercase();
                if !haystack.contains(q.as_str()) {
                    return false;
                }
            }
            for (field, expected) in &filters {
                let actual = if field == "workflow_id" {
                    Some(id.clone())
                } else {
                    field_value(source, field)
                };
                if !actual
                    .as_deref()
                    .is_some_and(|value| value.eq_ignore_ascii_case(expected))
                {
                    return false;
                }
            }
            true
        })
        .collect();

    let total = matched.len();
    let hits: Vec<FlowJson> = matched
        .into_iter()
        .skip(from)
        .take(size)
        .map(|(id, source)| {
            let mut hit = BTreeMap::new();
            hit.insert("_index".to_owned(), FlowJson::string(index));
            hit.insert("_id".to_owned(), FlowJson::string(id));
            hit.insert("_score".to_owned(), FlowJson::Number(1.0));
            hit.insert("_source".to_owned(), source);
            FlowJson::Object(hit)
        })
        .collect();

    let mut total_obj = BTreeMap::new();
    total_obj.insert("value".to_owned(), FlowJson::u64(total as u64));
    total_obj.insert("relation".to_owned(), FlowJson::string("eq"));
    let mut shards = BTreeMap::new();
    shards.insert("total".to_owned(), FlowJson::u64(1));
    shards.insert("successful".to_owned(), FlowJson::u64(1));
    shards.insert("skipped".to_owned(), FlowJson::u64(0));
    shards.insert("failed".to_owned(), FlowJson::u64(0));
    let mut hits_obj = BTreeMap::new();
    hits_obj.insert("total".to_owned(), FlowJson::Object(total_obj));
    hits_obj.insert(
        "max_score".to_owned(),
        FlowJson::Number(if hits.is_empty() { 0.0 } else { 1.0 }),
    );
    hits_obj.insert("hits".to_owned(), FlowJson::Array(hits));
    let mut resp = BTreeMap::new();
    resp.insert("took".to_owned(), FlowJson::u64(1));
    resp.insert("timed_out".to_owned(), FlowJson::Bool(false));
    resp.insert("_shards".to_owned(), FlowJson::Object(shards));
    resp.insert("hits".to_owned(), FlowJson::Object(hits_obj));
    json_response(200, &FlowJson::Object(resp))
}

fn paging_param(
    req: &PluginRequest,
    body: &FlowJson,
    key: &str,
    default: usize,
) -> Result<usize, String> {
    if let Some(raw) = req.query.get(key) {
        return parse_usize_str(raw, key);
    }
    if let Some(value) = body.get(key) {
        if let Some(n) = value.as_u64() {
            return usize::try_from(n).map_err(|_| format!("'{key}' is out of range"));
        }
        if let Some(s) = value.as_str() {
            return parse_usize_str(s, key);
        }
        return Err(format!("'{key}' must be a non-negative integer"));
    }
    Ok(default)
}

fn parse_usize_str(raw: &str, key: &str) -> Result<usize, String> {
    raw.trim()
        .parse::<usize>()
        .map_err(|_| format!("'{key}' must be a non-negative integer, got '{raw}'"))
}

fn scalar_to_string(value: &FlowJson) -> Option<String> {
    match value {
        FlowJson::String(s) => Some(s.clone()),
        FlowJson::Bool(b) => Some(if *b { "true" } else { "false" }.to_owned()),
        FlowJson::Number(n) if n.is_finite() && n.fract() == 0.0 => Some(format!("{}", *n as i64)),
        FlowJson::Number(n) if n.is_finite() => Some(format!("{n}")),
        _ => None,
    }
}

fn field_value(source: &FlowJson, field: &str) -> Option<String> {
    if matches!(field, "_id" | "id") && source.get("workflow_id").is_some() {
        return source.get("workflow_id").and_then(scalar_to_string);
    }
    source.get(field).and_then(scalar_to_string)
}

fn expected_scalar(value: &FlowJson) -> Option<String> {
    if let FlowJson::Object(map) = value
        && let Some(inner) = map.get("value").or_else(|| map.get("query"))
    {
        return scalar_to_string(inner);
    }
    scalar_to_string(value)
}

fn matches_query(source: &FlowJson, query: &FlowJson) -> bool {
    let Some(obj) = query.as_object() else {
        return true;
    };
    if obj.is_empty() {
        return true;
    }
    let mut recognized = false;
    for (key, clause) in obj {
        match key.as_str() {
            "match_all" => {
                recognized = true;
            }
            "match_none" => {
                return false;
            }
            "term" => {
                recognized = true;
                if !matches_term(source, clause) {
                    return false;
                }
            }
            "match" => {
                recognized = true;
                if !matches_match(source, clause) {
                    return false;
                }
            }
            "bool" => {
                recognized = true;
                if !matches_bool(source, clause) {
                    return false;
                }
            }
            "ids" => {
                recognized = true;
                if !matches_ids(source, clause) {
                    return false;
                }
            }
            _ => {}
        }
    }
    if recognized {
        return true;
    }
    // Bare `{field: value}` query shorthand.
    obj.iter()
        .all(|(field, expected)| matches_field_equals(source, field, expected))
}

fn matches_term(source: &FlowJson, clause: &FlowJson) -> bool {
    let Some(obj) = clause.as_object() else {
        return true;
    };
    obj.iter().all(|(field, expected)| {
        let Some(expected) = expected_scalar(expected) else {
            return false;
        };
        field_value(source, field).is_some_and(|actual| actual == expected)
    })
}

fn matches_field_equals(source: &FlowJson, field: &str, expected: &FlowJson) -> bool {
    let Some(expected) = expected_scalar(expected) else {
        return false;
    };
    field_value(source, field).is_some_and(|actual| actual == expected)
}

fn matches_match(source: &FlowJson, clause: &FlowJson) -> bool {
    let Some(obj) = clause.as_object() else {
        return true;
    };
    obj.iter().all(|(field, expected)| {
        let Some(expected) = expected_scalar(expected) else {
            return false;
        };
        let needle = expected.to_ascii_lowercase();
        field_value(source, field)
            .is_some_and(|actual| actual.to_ascii_lowercase().contains(needle.as_str()))
    })
}

fn matches_ids(source: &FlowJson, clause: &FlowJson) -> bool {
    let values = clause.get("values").and_then(FlowJson::as_array);
    let Some(values) = values else {
        return true;
    };
    let workflow_id = source.get("workflow_id").and_then(FlowJson::as_str);
    workflow_id.is_some_and(|id| {
        values
            .iter()
            .filter_map(FlowJson::as_str)
            .any(|candidate| candidate == id)
    })
}

fn clause_list(value: &FlowJson) -> Vec<&FlowJson> {
    match value {
        FlowJson::Array(items) => items.iter().collect(),
        FlowJson::Null => Vec::new(),
        other => vec![other],
    }
}

fn matches_bool(source: &FlowJson, clause: &FlowJson) -> bool {
    let Some(obj) = clause.as_object() else {
        return true;
    };
    for (kind, value) in obj {
        match kind.as_str() {
            "must" | "filter" => {
                if !clause_list(value)
                    .into_iter()
                    .all(|sub| matches_query(source, sub))
                {
                    return false;
                }
            }
            "should" => {
                let list = clause_list(value);
                if !list.is_empty() && !list.into_iter().any(|sub| matches_query(source, sub)) {
                    return false;
                }
            }
            "must_not"
                if clause_list(value)
                    .into_iter()
                    .any(|sub| matches_query(source, sub)) =>
            {
                return false;
            }
            _ => {}
        }
    }
    true
}

fn json_response(status: u16, body: &FlowJson) -> PluginResponse {
    PluginResponse::json(status, body.to_json_bytes())
}

fn error_response(status: u16, error_type: &str, reason: &str) -> PluginResponse {
    let mut root = BTreeMap::new();
    root.insert("type".to_owned(), FlowJson::string(error_type));
    root.insert("reason".to_owned(), FlowJson::string(reason));
    let mut err = BTreeMap::new();
    err.insert(
        "root_cause".to_owned(),
        FlowJson::Array(vec![FlowJson::Object(root)]),
    );
    err.insert("type".to_owned(), FlowJson::string(error_type));
    err.insert("reason".to_owned(), FlowJson::string(reason));
    let mut env = BTreeMap::new();
    env.insert("error".to_owned(), FlowJson::Object(err));
    env.insert("status".to_owned(), FlowJson::u64(u64::from(status)));
    json_response(status, &FlowJson::Object(env))
}

fn flow_error_response(err: FlowError) -> PluginResponse {
    error_response(err.status_code(), err.error_type(), err.reason())
}
