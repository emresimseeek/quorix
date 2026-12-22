//! Built-in Flow Framework provisioning/deprovisioning steps, authorization helpers, and a
//! thread-safe in-memory [`FlowStepBackend`] for self-contained execution and tests.

#![deny(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::sync::Mutex;

use quorix_common::{BoxFuture, SecurityContext};

use super::json::FlowJson;

/// Error type returned by Flow Framework engines and step backends.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FlowError {
    /// Invalid workflow template, DAG, or request parameter (`400 illegal_argument_exception`).
    IllegalArgument(String),
    /// Missing workflow, state, or tracked resource (`404 resource_not_found_exception`).
    NotFound(String),
    /// Caller lacks Flow Framework authorization (`403 security_exception`).
    Forbidden(String),
    /// A provisioning/deprovisioning step failed (`500 flow_framework_exception`).
    StepFailed(String),
    /// Step type is not registered in the built-in step catalog (`400`).
    UnsupportedStep(String),
}

impl FlowError {
    /// HTTP status code for this error.
    #[must_use]
    pub const fn status_code(&self) -> u16 {
        match self {
            Self::IllegalArgument(_) | Self::UnsupportedStep(_) => 400,
            Self::Forbidden(_) => 403,
            Self::NotFound(_) => 404,
            Self::StepFailed(_) => 500,
        }
    }

    /// OpenSearch-compatible error type string.
    #[must_use]
    pub const fn error_type(&self) -> &'static str {
        match self {
            Self::IllegalArgument(_) | Self::UnsupportedStep(_) => "illegal_argument_exception",
            Self::NotFound(_) => "resource_not_found_exception",
            Self::Forbidden(_) => "security_exception",
            Self::StepFailed(_) => "flow_framework_exception",
        }
    }

    /// Human-readable error reason.
    #[must_use]
    pub fn reason(&self) -> &str {
        match self {
            Self::IllegalArgument(reason)
            | Self::NotFound(reason)
            | Self::Forbidden(reason)
            | Self::StepFailed(reason)
            | Self::UnsupportedStep(reason) => reason,
        }
    }
}

impl fmt::Display for FlowError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.error_type(), self.reason())
    }
}

impl std::error::Error for FlowError {}

/// Descriptor for one built-in Flow Framework step in the `_steps` catalog.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WorkflowStepDescriptor {
    /// Step type name (for example `create_connector`).
    pub name: &'static str,
    /// Human-readable description.
    pub description: &'static str,
    /// Well-known user input keys.
    pub inputs: &'static [&'static str],
    /// Corresponding deprovisioning step name, if any.
    pub deprovision_step: Option<&'static str>,
}

/// Catalog of all built-in Flow Framework steps exposed by `GET .../workflow/_steps`.
pub const FLOW_WORKFLOW_STEPS: &[WorkflowStepDescriptor] = &[
    WorkflowStepDescriptor {
        name: "create_connector",
        description: "Creates a remote ML connector",
        inputs: &["name", "description", "version", "protocol", "parameters"],
        deprovision_step: Some("delete_connector"),
    },
    WorkflowStepDescriptor {
        name: "delete_connector",
        description: "Deletes a remote ML connector",
        inputs: &["connector_id"],
        deprovision_step: None,
    },
    WorkflowStepDescriptor {
        name: "register_remote_model",
        description: "Registers a remote model backed by a connector",
        inputs: &["name", "function_name", "connector_id"],
        deprovision_step: Some("delete_model"),
    },
    WorkflowStepDescriptor {
        name: "delete_model",
        description: "Deletes a registered remote model",
        inputs: &["model_id"],
        deprovision_step: None,
    },
    WorkflowStepDescriptor {
        name: "deploy_model",
        description: "Deploys a remote model to cluster nodes",
        inputs: &["model_id", "deployment_id"],
        deprovision_step: Some("undeploy_model"),
    },
    WorkflowStepDescriptor {
        name: "undeploy_model",
        description: "Undeploys a deployed remote model",
        inputs: &["model_id", "deployment_id"],
        deprovision_step: None,
    },
    WorkflowStepDescriptor {
        name: "create_ingest_pipeline",
        description: "Creates an ingest pipeline with ML processors",
        inputs: &["name", "model_id", "pipeline_id"],
        deprovision_step: Some("delete_ingest_pipeline"),
    },
    WorkflowStepDescriptor {
        name: "delete_ingest_pipeline",
        description: "Deletes an ingest pipeline",
        inputs: &["pipeline_id"],
        deprovision_step: None,
    },
    WorkflowStepDescriptor {
        name: "create_search_pipeline",
        description: "Creates a search pipeline for hybrid/neural search",
        inputs: &["name", "model_id", "search_pipeline_id"],
        deprovision_step: Some("delete_search_pipeline"),
    },
    WorkflowStepDescriptor {
        name: "delete_search_pipeline",
        description: "Deletes a search pipeline",
        inputs: &["pipeline_id"],
        deprovision_step: None,
    },
    WorkflowStepDescriptor {
        name: "create_index",
        description: "Creates the target vector/search index",
        inputs: &["index_name", "ingest_pipeline_id", "search_pipeline_id"],
        deprovision_step: Some("delete_index"),
    },
    WorkflowStepDescriptor {
        name: "delete_index",
        description: "Deletes a provisioned index",
        inputs: &["index_name"],
        deprovision_step: None,
    },
    WorkflowStepDescriptor {
        name: "register_agent",
        description: "Registers an agent for conversational or flow agents",
        inputs: &["name", "agent_id"],
        deprovision_step: Some("delete_agent"),
    },
    WorkflowStepDescriptor {
        name: "delete_agent",
        description: "Deletes a registered agent",
        inputs: &["agent_id"],
        deprovision_step: None,
    },
    WorkflowStepDescriptor {
        name: "create_index_template",
        description: "Creates an index template",
        inputs: &["index_template_name", "name"],
        deprovision_step: Some("delete_index_template"),
    },
    WorkflowStepDescriptor {
        name: "delete_index_template",
        description: "Deletes an index template",
        inputs: &["index_template_name"],
        deprovision_step: None,
    },
    WorkflowStepDescriptor {
        name: "noop",
        description: "No-op step that produces a deterministic output without creating a resource",
        inputs: &["resource_id"],
        deprovision_step: Some("noop"),
    },
];

/// Returns `true` when `step_type` is a provisioning step handled by the engine.
#[must_use]
pub fn is_create_step_type(step_type: &str) -> bool {
    matches!(
        step_type,
        "create_index"
            | "create_connector"
            | "register_remote_model"
            | "deploy_model"
            | "create_ingest_pipeline"
            | "create_search_pipeline"
            | "register_agent"
            | "create_index_template"
            | "noop"
    )
}

/// Returns `true` when `step_type` is a deprovisioning step.
#[must_use]
pub fn is_delete_step_type(step_type: &str) -> bool {
    matches!(
        step_type,
        "delete_index"
            | "delete_connector"
            | "delete_model"
            | "undeploy_model"
            | "delete_ingest_pipeline"
            | "delete_search_pipeline"
            | "delete_agent"
            | "delete_index_template"
            | "noop"
    )
}

/// Returns `true` when `step_type` is any registered built-in step.
#[must_use]
pub fn is_known_step_type(step_type: &str) -> bool {
    is_create_step_type(step_type) || is_delete_step_type(step_type)
}

/// Maps a provisioning step type to its deprovisioning counterpart.
#[must_use]
pub fn deprovision_step_for_create(step_type: &str) -> Option<&'static str> {
    match step_type {
        "create_index" => Some("delete_index"),
        "create_connector" => Some("delete_connector"),
        "register_remote_model" => Some("delete_model"),
        "deploy_model" => Some("undeploy_model"),
        "create_ingest_pipeline" => Some("delete_ingest_pipeline"),
        "create_search_pipeline" => Some("delete_search_pipeline"),
        "register_agent" => Some("delete_agent"),
        "create_index_template" => Some("delete_index_template"),
        "noop" => Some("noop"),
        _ => None,
    }
}

const FLOW_ADMIN_ROLES: &[&str] = &[
    "all_access",
    "admin",
    "security_manager",
    "flow_framework_admin",
    "flow_framework_full_access",
    "manage_flow_framework",
    "cluster_manager",
    "plugins_admin",
];

const FLOW_WRITE_ROLES: &[&str] = &[
    "flow_framework_write_access",
    "flow_framework_user",
    "write",
    "flow_framework_provision",
    "flow_framework_developer",
];

const FLOW_READ_ROLES: &[&str] = &[
    "read",
    "viewer",
    "flow_framework_read_access",
    "readonly",
    "read_only",
    "flow_framework_viewer",
];

fn principal_roles(sec: &SecurityContext) -> Vec<String> {
    sec.principal
        .roles
        .iter()
        .chain(sec.principal.backend_roles.iter())
        .map(|role| role.to_ascii_lowercase())
        .collect()
}

fn is_identified(sec: &SecurityContext) -> bool {
    !sec.principal.username.trim().is_empty()
        || !sec.principal.roles.is_empty()
        || !sec.principal.backend_roles.is_empty()
}

/// Returns `true` when `sec` is an unrestricted anonymous or Flow Framework administrator.
#[must_use]
pub fn is_flow_admin(sec: &SecurityContext) -> bool {
    if sec.is_unrestricted()
        && sec.principal.username.is_empty()
        && sec.principal.roles.is_empty()
        && sec.principal.backend_roles.is_empty()
    {
        return true;
    }
    let roles = principal_roles(sec);
    roles
        .iter()
        .any(|role| FLOW_ADMIN_ROLES.contains(&role.as_str()))
}

/// Returns `true` when `sec` may run mutation/provisioning/deprovisioning operations.
#[must_use]
pub fn is_flow_writer(sec: &SecurityContext) -> bool {
    if is_flow_admin(sec) {
        return true;
    }
    if !is_identified(sec) {
        return false;
    }
    let roles = principal_roles(sec);
    roles.iter().any(|role| {
        FLOW_WRITE_ROLES.contains(&role.as_str())
            || (role.contains("flow_framework")
                && (role.contains("write") || role.contains("manage")))
    })
}

/// Returns `true` when `sec` may perform read-only/search operations.
#[must_use]
pub fn is_flow_reader(sec: &SecurityContext) -> bool {
    if is_flow_writer(sec) {
        return true;
    }
    if !is_identified(sec) {
        return false;
    }
    let roles = principal_roles(sec);
    roles
        .iter()
        .any(|role| FLOW_READ_ROLES.contains(&role.as_str()) || role.contains("flow_framework"))
}

/// Authorizes a Flow Framework operation for `sec`.
pub fn authorize_flow(sec: &SecurityContext, read_only: bool) -> Result<(), String> {
    if is_flow_writer(sec) || (read_only && is_flow_reader(sec)) {
        return Ok(());
    }
    Err(format!(
        "principal [{}] is not authorized for Flow Framework {} operations",
        sec.principal.username,
        if read_only { "read" } else { "write" }
    ))
}

/// Enforces Flow Framework write permission on an async step execution's captured caller context.
pub fn require_flow_write(sec: &SecurityContext) -> Result<(), FlowError> {
    if is_flow_writer(sec) {
        Ok(())
    } else {
        Err(FlowError::Forbidden(format!(
            "principal [{}] is not authorized to execute Flow Framework provisioning/deprovisioning steps",
            sec.principal.username
        )))
    }
}

/// Execution context passed to every [`FlowStepBackend`] call with the captured caller identity.
#[derive(Debug, Clone, PartialEq)]
pub struct StepContext {
    /// Owning workflow id.
    pub workflow_id: String,
    /// Workflow node id that produced (or is deleting) the resource.
    pub step_id: String,
    /// Original workflow step type / name (e.g. `create_connector`).
    pub step_type: String,
    /// Resource id targeted by a deprovisioning step.
    pub target_resource_id: Option<String>,
    /// Resolved inputs including outputs injected from `previous_node_inputs`.
    pub inputs: BTreeMap<String, FlowJson>,
    /// Captured caller security context enforced on every step execution.
    pub sec: SecurityContext,
}

impl StepContext {
    /// Looks up a string input value.
    #[must_use]
    pub fn input_str(&self, key: &str) -> Option<&str> {
        self.inputs.get(key).and_then(FlowJson::as_str)
    }
}

/// Output of a single provisioning step, including deterministic resource tracking metadata.
#[derive(Debug, Clone, PartialEq)]
pub struct StepOutput {
    /// Created resource identifier.
    pub resource_id: String,
    /// Resource type (e.g. `connector`, `model`, `index`).
    pub resource_type: String,
    /// Deprovisioning step used to delete this resource.
    pub deprovision_step: String,
    /// Named outputs injected into downstream nodes via `previous_node_inputs`.
    pub outputs: BTreeMap<String, FlowJson>,
    /// Whether this step created a tracked resource.
    pub track_resource: bool,
}

/// Resource tracked in `WorkflowState::resources_created`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResourceCreated {
    /// Workflow node id that created the resource.
    pub workflow_step_id: String,
    /// Workflow step type / name that created the resource.
    pub workflow_step_name: String,
    /// Created resource identifier.
    pub resource_id: String,
    /// Created resource type.
    pub resource_type: String,
}

impl ResourceCreated {
    /// Serializes this record into Flow Framework state JSON.
    #[must_use]
    pub fn to_json(&self) -> FlowJson {
        let mut obj = BTreeMap::new();
        obj.insert(
            "workflow_step_id".to_owned(),
            FlowJson::string(&self.workflow_step_id),
        );
        obj.insert(
            "workflow_step_name".to_owned(),
            FlowJson::string(&self.workflow_step_name),
        );
        obj.insert(
            "resource_id".to_owned(),
            FlowJson::string(&self.resource_id),
        );
        obj.insert(
            "resource_type".to_owned(),
            FlowJson::string(&self.resource_type),
        );
        FlowJson::Object(obj)
    }
}

/// Resource stored by [`InMemoryFlowBackend`].
#[derive(Debug, Clone, PartialEq)]
pub struct StoredFlowResource {
    /// Owning workflow id.
    pub workflow_id: String,
    /// Node id that created the resource.
    pub workflow_step_id: String,
    /// Step type that created the resource.
    pub workflow_step_name: String,
    /// Resource identifier.
    pub resource_id: String,
    /// Resource type.
    pub resource_type: String,
    /// Deprovisioning step.
    pub deprovision_step: String,
    /// Resolved inputs (including upstream outputs) used to create the resource.
    pub inputs: BTreeMap<String, FlowJson>,
    /// Outputs exposed to downstream workflow nodes.
    pub outputs: BTreeMap<String, FlowJson>,
}

/// Deletion log entry recorded by [`InMemoryFlowBackend`] in exact reverse-dependency order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeletedFlowResource {
    /// Owning workflow id.
    pub workflow_id: String,
    /// Node id that originally created the resource.
    pub workflow_step_id: String,
    /// Step type that originally created the resource.
    pub workflow_step_name: String,
    /// Deleted resource identifier.
    pub resource_id: String,
    /// Deleted resource type.
    pub resource_type: String,
    /// Deprovisioning step that performed the deletion.
    pub delete_step: String,
}

/// Object-safe backend trait implementing all built-in Flow Framework provisioning steps.
///
/// Every call receives the captured caller [`SecurityContext`] inside [`StepContext`] so
/// backends can independently reject privileged operations performed without authorization.
pub trait FlowStepBackend: Send + Sync {
    /// Runs the `create_index` step.
    fn create_index(&self, ctx: StepContext) -> BoxFuture<'_, Result<StepOutput, FlowError>> {
        unsupported_step("create_index", ctx)
    }
    /// Runs the `delete_index` step.
    fn delete_index(&self, ctx: StepContext) -> BoxFuture<'_, Result<(), FlowError>> {
        unsupported_delete("delete_index", ctx)
    }
    /// Runs the `create_connector` step.
    fn create_connector(&self, ctx: StepContext) -> BoxFuture<'_, Result<StepOutput, FlowError>> {
        unsupported_step("create_connector", ctx)
    }
    /// Runs the `delete_connector` step.
    fn delete_connector(&self, ctx: StepContext) -> BoxFuture<'_, Result<(), FlowError>> {
        unsupported_delete("delete_connector", ctx)
    }
    /// Runs the `register_remote_model` step.
    fn register_remote_model(
        &self,
        ctx: StepContext,
    ) -> BoxFuture<'_, Result<StepOutput, FlowError>> {
        unsupported_step("register_remote_model", ctx)
    }
    /// Runs the `delete_model` step.
    fn delete_model(&self, ctx: StepContext) -> BoxFuture<'_, Result<(), FlowError>> {
        unsupported_delete("delete_model", ctx)
    }
    /// Runs the `deploy_model` step.
    fn deploy_model(&self, ctx: StepContext) -> BoxFuture<'_, Result<StepOutput, FlowError>> {
        unsupported_step("deploy_model", ctx)
    }
    /// Runs the `undeploy_model` step.
    fn undeploy_model(&self, ctx: StepContext) -> BoxFuture<'_, Result<(), FlowError>> {
        unsupported_delete("undeploy_model", ctx)
    }
    /// Runs the `create_ingest_pipeline` step.
    fn create_ingest_pipeline(
        &self,
        ctx: StepContext,
    ) -> BoxFuture<'_, Result<StepOutput, FlowError>> {
        unsupported_step("create_ingest_pipeline", ctx)
    }
    /// Runs the `delete_ingest_pipeline` step.
    fn delete_ingest_pipeline(&self, ctx: StepContext) -> BoxFuture<'_, Result<(), FlowError>> {
        unsupported_delete("delete_ingest_pipeline", ctx)
    }
    /// Runs the `create_search_pipeline` step.
    fn create_search_pipeline(
        &self,
        ctx: StepContext,
    ) -> BoxFuture<'_, Result<StepOutput, FlowError>> {
        unsupported_step("create_search_pipeline", ctx)
    }
    /// Runs the `delete_search_pipeline` step.
    fn delete_search_pipeline(&self, ctx: StepContext) -> BoxFuture<'_, Result<(), FlowError>> {
        unsupported_delete("delete_search_pipeline", ctx)
    }
    /// Runs the `register_agent` step.
    fn register_agent(&self, ctx: StepContext) -> BoxFuture<'_, Result<StepOutput, FlowError>> {
        unsupported_step("register_agent", ctx)
    }
    /// Runs the `delete_agent` step.
    fn delete_agent(&self, ctx: StepContext) -> BoxFuture<'_, Result<(), FlowError>> {
        unsupported_delete("delete_agent", ctx)
    }
    /// Runs the `create_index_template` step.
    fn create_index_template(
        &self,
        ctx: StepContext,
    ) -> BoxFuture<'_, Result<StepOutput, FlowError>> {
        unsupported_step("create_index_template", ctx)
    }
    /// Runs the `delete_index_template` step.
    fn delete_index_template(&self, ctx: StepContext) -> BoxFuture<'_, Result<(), FlowError>> {
        unsupported_delete("delete_index_template", ctx)
    }
    /// Runs the `noop` step.
    fn noop(&self, ctx: StepContext) -> BoxFuture<'_, Result<StepOutput, FlowError>> {
        unsupported_step("noop", ctx)
    }
    /// Runs the `noop` deprovisioning step.
    fn delete_noop(&self, ctx: StepContext) -> BoxFuture<'_, Result<(), FlowError>> {
        unsupported_delete("noop", ctx)
    }
}

fn unsupported_step<'a>(
    step: &'static str,
    _ctx: StepContext,
) -> BoxFuture<'a, Result<StepOutput, FlowError>> {
    Box::pin(async move {
        Err(FlowError::UnsupportedStep(format!(
            "unsupported step '{step}'"
        )))
    })
}

fn unsupported_delete<'a>(
    step: &'static str,
    _ctx: StepContext,
) -> BoxFuture<'a, Result<(), FlowError>> {
    Box::pin(async move {
        Err(FlowError::UnsupportedStep(format!(
            "unsupported step '{step}'"
        )))
    })
}

#[derive(Debug, Default)]
struct InMemoryFlowState {
    resources: BTreeMap<String, StoredFlowResource>,
    deletion_log: Vec<DeletedFlowResource>,
    active_steps: usize,
    max_active_steps: usize,
    fail_create_steps: BTreeSet<String>,
    fail_delete_steps: BTreeSet<String>,
}

/// Thread-safe in-memory [`FlowStepBackend`] tracking created/deleted resources and enforcing
/// the captured caller [`SecurityContext`] on every operation.
#[derive(Debug, Default)]
pub struct InMemoryFlowBackend {
    inner: Mutex<InMemoryFlowState>,
}

impl InMemoryFlowBackend {
    /// Creates an empty in-memory backend.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn state(&self) -> std::sync::MutexGuard<'_, InMemoryFlowState> {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Returns all currently live resources ordered by `(resource_type, resource_id)`.
    #[must_use]
    pub fn resources(&self) -> Vec<StoredFlowResource> {
        self.state().resources.values().cloned().collect()
    }

    /// Returns a stored resource by type and id.
    #[must_use]
    pub fn resource(&self, resource_type: &str, resource_id: &str) -> Option<StoredFlowResource> {
        self.state()
            .resources
            .get(&resource_key(resource_type, resource_id))
            .cloned()
    }

    /// Returns `true` when the resource currently exists.
    #[must_use]
    pub fn has_resource(&self, resource_type: &str, resource_id: &str) -> bool {
        self.state()
            .resources
            .contains_key(&resource_key(resource_type, resource_id))
    }

    /// Number of currently live resources.
    #[must_use]
    pub fn resource_count(&self) -> usize {
        self.state().resources.len()
    }

    /// Deletion log in exact execution order (reverse dependency order for deprovision).
    #[must_use]
    pub fn deletion_log(&self) -> Vec<DeletedFlowResource> {
        self.state().deletion_log.clone()
    }

    /// Highest number of provisioning steps observed executing concurrently.
    #[must_use]
    pub fn max_parallel_steps(&self) -> usize {
        self.state().max_active_steps
    }

    /// Arms/disarms an injected creation failure for `step_type` (used to test rollback).
    pub fn fail_on_create_step(&self, step_type: &str, fail: bool) {
        let mut st = self.state();
        if fail {
            st.fail_create_steps.insert(step_type.to_owned());
        } else {
            st.fail_create_steps.remove(step_type);
        }
    }

    /// Alias for [`Self::fail_on_create_step`].
    pub fn fail_on_step(&self, step_type: &str, fail: bool) {
        self.fail_on_create_step(step_type, fail);
    }

    /// Arms/disarms an injected deletion failure for `delete_step` (used to test partial deprovision).
    pub fn fail_on_delete_step(&self, delete_step: &str, fail: bool) {
        let mut st = self.state();
        if fail {
            st.fail_delete_steps.insert(delete_step.to_owned());
        } else {
            st.fail_delete_steps.remove(delete_step);
        }
    }

    fn enter_active(&self) {
        let mut st = self.state();
        st.active_steps += 1;
        if st.active_steps > st.max_active_steps {
            st.max_active_steps = st.active_steps;
        }
    }

    fn exit_active(&self) {
        let mut st = self.state();
        st.active_steps = st.active_steps.saturating_sub(1);
    }

    async fn run_create(
        &self,
        ctx: StepContext,
        step_type: &'static str,
    ) -> Result<StepOutput, FlowError> {
        require_flow_write(&ctx.sec)?;
        let (output, stored) = build_create_output(&ctx, step_type)?;
        self.enter_active();
        yield_once().await;
        let result = {
            let mut st = self.state();
            if st.fail_create_steps.contains(step_type) {
                Err(FlowError::StepFailed(format!(
                    "injected provisioning failure at step '{step_type}'"
                )))
            } else {
                if output.track_resource
                    && let Some(resource) = stored
                {
                    st.resources.insert(
                        resource_key(&resource.resource_type, &resource.resource_id),
                        resource,
                    );
                }
                Ok(output)
            }
        };
        self.exit_active();
        result
    }

    async fn run_delete(
        &self,
        ctx: StepContext,
        expected_type: &'static str,
    ) -> Result<(), FlowError> {
        require_flow_write(&ctx.sec)?;
        let resource_id = ctx
            .target_resource_id
            .clone()
            .or_else(|| ctx.input_str("resource_id").map(ToOwned::to_owned))
            .ok_or_else(|| {
                FlowError::IllegalArgument(format!(
                    "deprovision step for '{}' requires a resource_id",
                    ctx.step_type
                ))
            })?;
        let delete_step = deprovision_step_for_create(&ctx.step_type).unwrap_or("delete");
        let mut st = self.state();
        if st.fail_delete_steps.contains(delete_step) {
            return Err(FlowError::StepFailed(format!(
                "injected deprovision failure at step '{delete_step}'"
            )));
        }
        let key = resource_key(expected_type, &resource_id);
        let Some(removed) = st.resources.remove(&key) else {
            return Err(FlowError::NotFound(format!(
                "{expected_type} resource '{resource_id}' not found"
            )));
        };
        st.deletion_log.push(DeletedFlowResource {
            workflow_id: ctx.workflow_id,
            workflow_step_id: ctx.step_id,
            workflow_step_name: ctx.step_type,
            resource_id: removed.resource_id,
            resource_type: removed.resource_type,
            delete_step: delete_step.to_owned(),
        });
        Ok(())
    }
}

impl FlowStepBackend for InMemoryFlowBackend {
    fn create_index(&self, ctx: StepContext) -> BoxFuture<'_, Result<StepOutput, FlowError>> {
        Box::pin(async move { self.run_create(ctx, "create_index").await })
    }

    fn delete_index(&self, ctx: StepContext) -> BoxFuture<'_, Result<(), FlowError>> {
        Box::pin(async move { self.run_delete(ctx, "index").await })
    }

    fn create_connector(&self, ctx: StepContext) -> BoxFuture<'_, Result<StepOutput, FlowError>> {
        Box::pin(async move { self.run_create(ctx, "create_connector").await })
    }

    fn delete_connector(&self, ctx: StepContext) -> BoxFuture<'_, Result<(), FlowError>> {
        Box::pin(async move { self.run_delete(ctx, "connector").await })
    }

    fn register_remote_model(
        &self,
        ctx: StepContext,
    ) -> BoxFuture<'_, Result<StepOutput, FlowError>> {
        Box::pin(async move { self.run_create(ctx, "register_remote_model").await })
    }

    fn delete_model(&self, ctx: StepContext) -> BoxFuture<'_, Result<(), FlowError>> {
        Box::pin(async move { self.run_delete(ctx, "model").await })
    }

    fn deploy_model(&self, ctx: StepContext) -> BoxFuture<'_, Result<StepOutput, FlowError>> {
        Box::pin(async move { self.run_create(ctx, "deploy_model").await })
    }

    fn undeploy_model(&self, ctx: StepContext) -> BoxFuture<'_, Result<(), FlowError>> {
        Box::pin(async move { self.run_delete(ctx, "deployed_model").await })
    }

    fn create_ingest_pipeline(
        &self,
        ctx: StepContext,
    ) -> BoxFuture<'_, Result<StepOutput, FlowError>> {
        Box::pin(async move { self.run_create(ctx, "create_ingest_pipeline").await })
    }

    fn delete_ingest_pipeline(&self, ctx: StepContext) -> BoxFuture<'_, Result<(), FlowError>> {
        Box::pin(async move { self.run_delete(ctx, "ingest_pipeline").await })
    }

    fn create_search_pipeline(
        &self,
        ctx: StepContext,
    ) -> BoxFuture<'_, Result<StepOutput, FlowError>> {
        Box::pin(async move { self.run_create(ctx, "create_search_pipeline").await })
    }

    fn delete_search_pipeline(&self, ctx: StepContext) -> BoxFuture<'_, Result<(), FlowError>> {
        Box::pin(async move { self.run_delete(ctx, "search_pipeline").await })
    }

    fn register_agent(&self, ctx: StepContext) -> BoxFuture<'_, Result<StepOutput, FlowError>> {
        Box::pin(async move { self.run_create(ctx, "register_agent").await })
    }

    fn delete_agent(&self, ctx: StepContext) -> BoxFuture<'_, Result<(), FlowError>> {
        Box::pin(async move { self.run_delete(ctx, "agent").await })
    }

    fn create_index_template(
        &self,
        ctx: StepContext,
    ) -> BoxFuture<'_, Result<StepOutput, FlowError>> {
        Box::pin(async move { self.run_create(ctx, "create_index_template").await })
    }

    fn delete_index_template(&self, ctx: StepContext) -> BoxFuture<'_, Result<(), FlowError>> {
        Box::pin(async move { self.run_delete(ctx, "index_template").await })
    }

    fn noop(&self, ctx: StepContext) -> BoxFuture<'_, Result<StepOutput, FlowError>> {
        Box::pin(async move {
            require_flow_write(&ctx.sec)?;
            self.enter_active();
            yield_once().await;
            self.exit_active();
            build_create_output(&ctx, "noop").map(|(output, _)| output)
        })
    }

    fn delete_noop(&self, ctx: StepContext) -> BoxFuture<'_, Result<(), FlowError>> {
        Box::pin(async move {
            require_flow_write(&ctx.sec)?;
            Ok(())
        })
    }
}

fn resource_key(resource_type: &str, resource_id: &str) -> String {
    format!("{resource_type}:{resource_id}")
}

async fn yield_once() {
    let mut yielded = false;
    std::future::poll_fn(|cx| {
        if yielded {
            std::task::Poll::Ready(())
        } else {
            yielded = true;
            cx.waker().wake_by_ref();
            std::task::Poll::Pending
        }
    })
    .await;
}

fn build_create_output(
    ctx: &StepContext,
    step_type: &'static str,
) -> Result<(StepOutput, Option<StoredFlowResource>), FlowError> {
    let inputs = &ctx.inputs;
    let mut outputs: BTreeMap<String, FlowJson> = BTreeMap::new();
    let (resource_id, resource_type, deprovision_step, track_resource) = match step_type {
        "create_connector" => {
            let name = input_str(inputs, "name").unwrap_or_else(|| "connector".to_owned());
            let id =
                input_str(inputs, "connector_id").unwrap_or_else(|| format!("connector-{name}"));
            outputs.insert("connector_id".to_owned(), FlowJson::string(&id));
            outputs.insert("name".to_owned(), FlowJson::string(name));
            (id, "connector", "delete_connector", true)
        }
        "register_remote_model" => {
            let name = input_str(inputs, "name").unwrap_or_else(|| "model".to_owned());
            let id = input_str(inputs, "model_id").unwrap_or_else(|| format!("model-{name}"));
            outputs.insert("model_id".to_owned(), FlowJson::string(&id));
            outputs.insert("name".to_owned(), FlowJson::string(name));
            copy_input(inputs, &mut outputs, "connector_id");
            (id, "model", "delete_model", true)
        }
        "deploy_model" => {
            let model_id = input_str(inputs, "model_id").unwrap_or_else(|| "model".to_owned());
            let id = input_str(inputs, "deployment_id")
                .unwrap_or_else(|| format!("deployment-{model_id}"));
            outputs.insert("model_id".to_owned(), FlowJson::string(&model_id));
            outputs.insert("deployment_id".to_owned(), FlowJson::string(&id));
            outputs.insert("deployed_model_id".to_owned(), FlowJson::string(&id));
            copy_input(inputs, &mut outputs, "connector_id");
            (id, "deployed_model", "undeploy_model", true)
        }
        "create_ingest_pipeline" => {
            let name = input_str(inputs, "name").unwrap_or_else(|| "pipeline".to_owned());
            let id = input_str(inputs, "pipeline_id")
                .or_else(|| input_str(inputs, "ingest_pipeline_id"))
                .unwrap_or_else(|| format!("ingest-pipeline-{name}"));
            outputs.insert("pipeline_id".to_owned(), FlowJson::string(&id));
            outputs.insert("ingest_pipeline_id".to_owned(), FlowJson::string(&id));
            outputs.insert("name".to_owned(), FlowJson::string(name));
            copy_input(inputs, &mut outputs, "model_id");
            copy_input(inputs, &mut outputs, "connector_id");
            (id, "ingest_pipeline", "delete_ingest_pipeline", true)
        }
        "create_search_pipeline" => {
            let name = input_str(inputs, "name").unwrap_or_else(|| "pipeline".to_owned());
            let id = input_str(inputs, "search_pipeline_id")
                .or_else(|| input_str(inputs, "pipeline_id"))
                .unwrap_or_else(|| format!("search-pipeline-{name}"));
            outputs.insert("pipeline_id".to_owned(), FlowJson::string(&id));
            outputs.insert("search_pipeline_id".to_owned(), FlowJson::string(&id));
            outputs.insert("name".to_owned(), FlowJson::string(name));
            copy_input(inputs, &mut outputs, "model_id");
            copy_input(inputs, &mut outputs, "connector_id");
            (id, "search_pipeline", "delete_search_pipeline", true)
        }
        "create_index" => {
            let index_name = input_str(inputs, "index_name")
                .or_else(|| input_str(inputs, "name"))
                .unwrap_or_else(|| "index".to_owned());
            outputs.insert("index_name".to_owned(), FlowJson::string(&index_name));
            outputs.insert("name".to_owned(), FlowJson::string(&index_name));
            copy_input(inputs, &mut outputs, "model_id");
            copy_input(inputs, &mut outputs, "ingest_pipeline_id");
            copy_input(inputs, &mut outputs, "search_pipeline_id");
            (index_name, "index", "delete_index", true)
        }
        "register_agent" => {
            let name = input_str(inputs, "name").unwrap_or_else(|| "agent".to_owned());
            let id = input_str(inputs, "agent_id").unwrap_or_else(|| format!("agent-{name}"));
            outputs.insert("agent_id".to_owned(), FlowJson::string(&id));
            outputs.insert("name".to_owned(), FlowJson::string(name));
            (id, "agent", "delete_agent", true)
        }
        "create_index_template" => {
            let name = input_str(inputs, "name").unwrap_or_else(|| "index-template".to_owned());
            let id = input_str(inputs, "index_template_name")
                .unwrap_or_else(|| format!("index-template-{name}"));
            outputs.insert("index_template_name".to_owned(), FlowJson::string(&id));
            outputs.insert("name".to_owned(), FlowJson::string(name));
            (id, "index_template", "delete_index_template", true)
        }
        "noop" => {
            let id =
                input_str(inputs, "resource_id").unwrap_or_else(|| format!("noop-{}", ctx.step_id));
            (id, "noop", "noop", false)
        }
        other => {
            return Err(FlowError::UnsupportedStep(format!(
                "unsupported provisioning step '{other}'"
            )));
        }
    };
    outputs.insert("resource_id".to_owned(), FlowJson::string(&resource_id));
    outputs.insert("id".to_owned(), FlowJson::string(&resource_id));
    let output = StepOutput {
        resource_id: resource_id.clone(),
        resource_type: resource_type.to_owned(),
        deprovision_step: deprovision_step.to_owned(),
        outputs,
        track_resource,
    };
    let stored = track_resource.then(|| StoredFlowResource {
        workflow_id: ctx.workflow_id.clone(),
        workflow_step_id: ctx.step_id.clone(),
        workflow_step_name: step_type.to_owned(),
        resource_id,
        resource_type: resource_type.to_owned(),
        deprovision_step: deprovision_step.to_owned(),
        inputs: ctx.inputs.clone(),
        outputs: output.outputs.clone(),
    });
    Ok((output, stored))
}

fn input_str(inputs: &BTreeMap<String, FlowJson>, key: &str) -> Option<String> {
    inputs
        .get(key)
        .and_then(FlowJson::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
}

fn copy_input(
    inputs: &BTreeMap<String, FlowJson>,
    outputs: &mut BTreeMap<String, FlowJson>,
    key: &str,
) {
    if let Some(value) = inputs.get(key) {
        outputs.insert(key.to_owned(), value.clone());
    }
}
