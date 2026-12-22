//! Flow Framework workflow engine: template store, DAG wave executor with parallel wave
//! fan-out, caller `SecurityContext` enforcement, state tracking, rollback, and reverse-
//! topological deprovisioning.

#![deny(unsafe_code)]

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};

use quorix_common::{BoxFuture, SecurityContext};

use super::dag::{WorkflowNode, WorkflowTemplate};
use super::json::FlowJson;
use super::steps::{
    FlowError, FlowStepBackend, InMemoryFlowBackend, ResourceCreated, StepContext, StepOutput,
    deprovision_step_for_create, is_create_step_type, require_flow_write,
};

/// Lifecycle state of a Flow Framework workflow's provisioning.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum ProvisioningState {
    /// Not provisioned (initial or after successful deprovision).
    #[default]
    NotStarted,
    /// Provisioning waves are currently executing.
    Provisioning,
    /// All provisioning steps completed successfully.
    Completed,
    /// Provisioning or deprovisioning failed (with rollback where applicable).
    Failed,
    /// Deprovisioning is currently executing.
    Deprovisioning,
}

impl ProvisioningState {
    /// OpenSearch-compatible uppercase state string.
    #[must_use]
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::NotStarted => "NOT_STARTED",
            Self::Provisioning => "PROVISIONING",
            Self::Completed => "COMPLETED",
            Self::Failed => "FAILED",
            Self::Deprovisioning => "DEPROVISIONING",
        }
    }

    /// Parses an OpenSearch state string.
    #[must_use]
    pub fn parse(value: &str) -> Option<Self> {
        match value.trim().to_ascii_uppercase().as_str() {
            "NOT_STARTED" => Some(Self::NotStarted),
            "PROVISIONING" => Some(Self::Provisioning),
            "COMPLETED" => Some(Self::Completed),
            "FAILED" => Some(Self::Failed),
            "DEPROVISIONING" => Some(Self::Deprovisioning),
            _ => None,
        }
    }
}

/// Persisted provisioning state of a workflow template instance.
#[derive(Debug, Clone, PartialEq)]
pub struct WorkflowState {
    /// Workflow identifier.
    pub workflow_id: String,
    /// Current provisioning lifecycle state.
    pub state: ProvisioningState,
    /// Resources created in topological execution order.
    pub resources_created: Vec<ResourceCreated>,
    /// Optional failure diagnostic.
    pub error: Option<String>,
}

impl WorkflowState {
    /// Creates a fresh `NOT_STARTED` state for `workflow_id`.
    #[must_use]
    pub fn not_started(workflow_id: impl Into<String>) -> Self {
        Self {
            workflow_id: workflow_id.into(),
            state: ProvisioningState::NotStarted,
            resources_created: Vec::new(),
            error: None,
        }
    }

    /// Serializes this state into the Flow Framework status response shape.
    #[must_use]
    pub fn to_json(&self) -> FlowJson {
        let mut obj = BTreeMap::new();
        obj.insert(
            "workflow_id".to_owned(),
            FlowJson::string(&self.workflow_id),
        );
        obj.insert("state".to_owned(), FlowJson::string(self.state.as_str()));
        let progress = match self.state {
            ProvisioningState::Completed => 100.0,
            ProvisioningState::Provisioning => 50.0,
            ProvisioningState::Deprovisioning => 50.0,
            ProvisioningState::NotStarted | ProvisioningState::Failed => 0.0,
        };
        obj.insert(
            "provisioning_progress".to_owned(),
            FlowJson::Number(progress),
        );
        obj.insert(
            "resources_created".to_owned(),
            FlowJson::Array(
                self.resources_created
                    .iter()
                    .map(ResourceCreated::to_json)
                    .collect(),
            ),
        );
        obj.insert(
            "error".to_owned(),
            FlowJson::string(self.error.clone().unwrap_or_default()),
        );
        FlowJson::Object(obj)
    }
}

/// Stored workflow template instance with creator metadata.
#[derive(Debug, Clone, PartialEq)]
pub struct StoredWorkflow {
    /// Server-generated workflow identifier.
    pub workflow_id: String,
    /// Parsed workflow template.
    pub template: WorkflowTemplate,
    /// Creator principal username (empty for anonymous admin).
    pub created_by: String,
    /// Monotonic creation sequence for deterministic ordering.
    pub created_seq: u64,
}

impl StoredWorkflow {
    /// Serializes this workflow as a Flow Framework REST document.
    #[must_use]
    pub fn to_json(&self) -> FlowJson {
        let mut obj = BTreeMap::new();
        if let FlowJson::Object(template_obj) = self.template.to_json() {
            for (key, value) in template_obj {
                obj.insert(key, value);
            }
        }
        obj.insert(
            "workflow_id".to_owned(),
            FlowJson::string(&self.workflow_id),
        );
        obj.insert("_id".to_owned(), FlowJson::string(&self.workflow_id));
        FlowJson::Object(obj)
    }
}

/// Filter controlling which tracked resources `_deprovision` is allowed to delete.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum AllowDeleteFilter {
    /// Delete every tracked resource (OpenSearch `allow_delete=all`).
    #[default]
    All,
    /// Delete all resources provisioned by this workflow (`provisioned_only`).
    ProvisionedOnly,
    /// Delete only resources whose `resource_type` matches one of the listed types.
    Types(Vec<String>),
}

impl AllowDeleteFilter {
    /// Parses an `allow_delete` query/body string.
    pub fn parse(value: Option<&str>) -> Result<Self, FlowError> {
        let Some(raw) = value.map(str::trim).filter(|s| !s.is_empty()) else {
            return Ok(Self::All);
        };
        let lower = raw.to_ascii_lowercase();
        match lower.as_str() {
            "all" | "true" | "provisioned_only" | "provisioned-only" | "provisionedonly"
            | "provisioned" => Ok(Self::All),
            "none" | "false" | "empty" => Ok(Self::Types(Vec::new())),
            _ => {
                let tokens: Vec<String> = raw
                    .split(',')
                    .filter_map(|part| {
                        let trimmed = part.trim();
                        if trimmed.is_empty() {
                            return None;
                        }
                        let lower = trimmed.to_ascii_lowercase();
                        Some(
                            lower
                                .strip_prefix("resource_type:")
                                .or_else(|| lower.strip_prefix("type:"))
                                .unwrap_or(lower.as_str())
                                .to_owned(),
                        )
                    })
                    .collect();
                if tokens.is_empty() {
                    return Err(FlowError::IllegalArgument(
                        "allow_delete filter must not be empty".to_owned(),
                    ));
                }
                Ok(Self::Types(tokens))
            }
        }
    }

    /// Parses an `allow_delete` JSON field (string, boolean, or string array).
    pub fn from_json(value: &FlowJson) -> Result<Self, FlowError> {
        match value {
            FlowJson::Null => Ok(Self::All),
            FlowJson::Bool(true) => Ok(Self::All),
            FlowJson::Bool(false) => Ok(Self::Types(Vec::new())),
            FlowJson::String(s) => Self::parse(Some(s.as_str())),
            FlowJson::Array(items) => {
                let mut types = Vec::with_capacity(items.len());
                for item in items {
                    let s = item.as_str().ok_or_else(|| {
                        FlowError::IllegalArgument(
                            "allow_delete array must contain strings".to_owned(),
                        )
                    })?;
                    types.push(s.trim().to_ascii_lowercase());
                }
                Ok(Self::Types(types))
            }
            _ => Err(FlowError::IllegalArgument(
                "allow_delete must be a string, boolean, or string array".to_owned(),
            )),
        }
    }

    /// Returns `true` when `resource_type` is allowed to be deleted.
    #[must_use]
    pub fn allows(&self, resource_type: &str) -> bool {
        match self {
            Self::All | Self::ProvisionedOnly => true,
            Self::Types(types) => {
                let lower = resource_type.to_ascii_lowercase();
                types.iter().any(|t| t == "*" || t == "all" || t == &lower)
            }
        }
    }
}

/// Flow Framework engine orchestrating template storage and DAG provisioning/deprovisioning.
pub struct FlowEngine {
    backend: Arc<dyn FlowStepBackend>,
    templates: RwLock<BTreeMap<String, StoredWorkflow>>,
    states: RwLock<BTreeMap<String, WorkflowState>>,
    next_id: AtomicU64,
}

impl std::fmt::Debug for FlowEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FlowEngine")
            .field("workflows", &self.workflow_count())
            .field("states", &self.state_count())
            .finish()
    }
}

impl Default for FlowEngine {
    fn default() -> Self {
        Self::in_memory_default()
    }
}

impl FlowEngine {
    /// Creates an engine backed by `backend`.
    #[must_use]
    pub fn new(backend: Arc<dyn FlowStepBackend>) -> Self {
        Self {
            backend,
            templates: RwLock::new(BTreeMap::new()),
            states: RwLock::new(BTreeMap::new()),
            next_id: AtomicU64::new(0),
        }
    }

    /// Creates an engine with a fresh in-memory step backend.
    #[must_use]
    pub fn in_memory_default() -> Self {
        Self::new(Arc::new(InMemoryFlowBackend::new()))
    }

    /// Returns the underlying step backend.
    #[must_use]
    pub fn backend(&self) -> Arc<dyn FlowStepBackend> {
        Arc::clone(&self.backend)
    }

    /// Number of stored workflow templates.
    #[must_use]
    pub fn workflow_count(&self) -> usize {
        self.templates
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }

    /// Number of stored workflow states.
    #[must_use]
    pub fn state_count(&self) -> usize {
        self.states
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }

    /// Validates and stores a new workflow template, returning its generated metadata.
    pub fn create_workflow(
        &self,
        template: WorkflowTemplate,
        sec: &SecurityContext,
    ) -> Result<StoredWorkflow, FlowError> {
        require_flow_write(sec)?;
        template.validate().map_err(FlowError::IllegalArgument)?;
        let seq = self.next_id.fetch_add(1, Ordering::SeqCst) + 1;
        let workflow_id = format!("flow-{seq:08}");
        let stored = StoredWorkflow {
            workflow_id: workflow_id.clone(),
            template,
            created_by: sec.principal.username.clone(),
            created_seq: seq,
        };
        {
            let mut templates = self
                .templates
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            templates.insert(workflow_id.clone(), stored.clone());
        }
        {
            let mut states = self
                .states
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            states.insert(workflow_id.clone(), WorkflowState::not_started(workflow_id));
        }
        Ok(stored)
    }

    /// Returns a stored workflow template.
    #[must_use]
    pub fn get_workflow(&self, workflow_id: &str) -> Option<StoredWorkflow> {
        self.templates
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(workflow_id)
            .cloned()
    }

    /// Returns all stored workflows in deterministic creation order.
    #[must_use]
    pub fn list_workflows(&self) -> Vec<StoredWorkflow> {
        let mut workflows: Vec<StoredWorkflow> = self
            .templates
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .values()
            .cloned()
            .collect();
        workflows.sort_by_key(|workflow| workflow.created_seq);
        workflows
    }

    /// Validates and updates an existing workflow template.
    pub fn update_workflow(
        &self,
        workflow_id: &str,
        template: WorkflowTemplate,
        sec: &SecurityContext,
    ) -> Result<StoredWorkflow, FlowError> {
        require_flow_write(sec)?;
        template.validate().map_err(FlowError::IllegalArgument)?;
        let mut templates = self
            .templates
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let existing = templates
            .get_mut(workflow_id)
            .ok_or_else(|| FlowError::NotFound(format!("workflow [{workflow_id}] not found")))?;
        if matches!(
            self.states
                .read()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .get(workflow_id)
                .map(|state| state.state),
            Some(ProvisioningState::Provisioning | ProvisioningState::Deprovisioning)
        ) {
            return Err(FlowError::IllegalArgument(format!(
                "workflow [{workflow_id}] cannot be updated while provisioning/deprovisioning"
            )));
        }
        existing.template = template;
        Ok(existing.clone())
    }

    /// Deletes a workflow template, optionally clearing its stored state.
    pub fn delete_workflow(
        &self,
        workflow_id: &str,
        clear_status: bool,
        sec: &SecurityContext,
    ) -> Result<(), FlowError> {
        require_flow_write(sec)?;
        {
            let mut templates = self
                .templates
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if templates.remove(workflow_id).is_none() {
                return Err(FlowError::NotFound(format!(
                    "workflow [{workflow_id}] not found"
                )));
            }
        }
        if clear_status {
            let mut states = self
                .states
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            states.remove(workflow_id);
        }
        Ok(())
    }

    /// Returns the stored provisioning state for `workflow_id`.
    #[must_use]
    pub fn get_state(&self, workflow_id: &str) -> Option<WorkflowState> {
        self.states
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(workflow_id)
            .cloned()
    }

    /// Returns all stored workflow states ordered by workflow id.
    #[must_use]
    pub fn list_states(&self) -> Vec<WorkflowState> {
        self.states
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .values()
            .cloned()
            .collect()
    }

    fn store_state(&self, state: WorkflowState) {
        let mut states = self
            .states
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        states.insert(state.workflow_id.clone(), state);
    }

    /// Executes the `provision` workflow DAG wave-by-wave.
    ///
    /// Independent nodes within each topological wave execute concurrently. Outputs are passed
    /// downstream through `previous_node_inputs`. Every step receives a captured clone of the
    /// caller's [`SecurityContext`]. On partial failure all created resources are rolled back in
    /// reverse creation order and the workflow transitions to [`ProvisioningState::Failed`].
    pub async fn provision_workflow(
        &self,
        workflow_id: &str,
        sec: &SecurityContext,
    ) -> Result<WorkflowState, FlowError> {
        require_flow_write(sec)?;
        let stored = self
            .get_workflow(workflow_id)
            .ok_or_else(|| FlowError::NotFound(format!("workflow [{workflow_id}] not found")))?;
        let graph = stored
            .template
            .workflow("provision")
            .cloned()
            .ok_or_else(|| {
                FlowError::IllegalArgument(format!(
                    "workflow [{workflow_id}] has no 'provision' workflow"
                ))
            })?;
        let waves = graph
            .topological_waves()
            .map_err(FlowError::IllegalArgument)?;
        for node in &graph.nodes {
            if !is_create_step_type(&node.r#type) {
                return Err(FlowError::UnsupportedStep(format!(
                    "workflow [{workflow_id}] node '{}' references unsupported provisioning step '{}'",
                    node.id, node.r#type
                )));
            }
        }
        {
            let mut states = self
                .states
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let state = states
                .entry(workflow_id.to_owned())
                .or_insert_with(|| WorkflowState::not_started(workflow_id));
            match state.state {
                ProvisioningState::Provisioning | ProvisioningState::Deprovisioning => {
                    return Err(FlowError::IllegalArgument(format!(
                        "workflow [{workflow_id}] is already {}",
                        state.state.as_str().to_ascii_lowercase()
                    )));
                }
                ProvisioningState::Completed => return Ok(state.clone()),
                ProvisioningState::NotStarted | ProvisioningState::Failed => {
                    *state = WorkflowState {
                        workflow_id: workflow_id.to_owned(),
                        state: ProvisioningState::Provisioning,
                        resources_created: Vec::new(),
                        error: None,
                    };
                }
            }
        }

        let node_map: BTreeMap<&str, &WorkflowNode> = graph
            .nodes
            .iter()
            .map(|node| (node.id.as_str(), node))
            .collect();
        let caller = sec.clone();
        let mut node_outputs: BTreeMap<String, StepOutput> = BTreeMap::new();
        let mut created: Vec<(ResourceCreated, String)> = Vec::new();
        let mut failure: Option<FlowError> = None;

        'waves: for wave in &waves {
            let mut wave_steps: Vec<(String, StepContext)> = Vec::with_capacity(wave.len());
            for node_id in wave {
                let Some(node) = node_map.get(node_id.as_str()).copied() else {
                    failure = Some(FlowError::IllegalArgument(format!(
                        "workflow node [{node_id}] not found"
                    )));
                    break 'waves;
                };
                let mut inputs = node.user_inputs.clone();
                for (prev_id, input_key) in &node.previous_node_inputs {
                    let Some(prev_output) = node_outputs.get(prev_id) else {
                        failure = Some(FlowError::IllegalArgument(format!(
                            "node '{}' requires output from previous node '{}' which has not executed",
                            node.id, prev_id
                        )));
                        break 'waves;
                    };
                    let value = prev_output
                        .outputs
                        .get(input_key)
                        .cloned()
                        .unwrap_or_else(|| FlowJson::string(&prev_output.resource_id));
                    inputs.insert(input_key.clone(), value);
                }
                let ctx = StepContext {
                    workflow_id: workflow_id.to_owned(),
                    step_id: node.id.clone(),
                    step_type: node.r#type.clone(),
                    target_resource_id: None,
                    inputs,
                    sec: caller.clone(),
                };
                if let Err(err) = require_flow_write(&ctx.sec) {
                    failure = Some(err);
                    break 'waves;
                }
                wave_steps.push((node.id.clone(), ctx));
            }
            if wave_steps.is_empty() {
                continue;
            }

            let wave_node_ids: Vec<String> = wave_steps
                .iter()
                .map(|(node_id, _)| node_id.clone())
                .collect();
            let pending: Vec<BoxFuture<'_, Result<StepOutput, FlowError>>> = wave_steps
                .into_iter()
                .map(|(_, ctx)| create_step_future(&self.backend, ctx))
                .collect();
            let results = join_all(pending).await;

            let mut wave_failure: Option<(String, FlowError)> = None;
            for (node_id, result) in wave_node_ids.into_iter().zip(results) {
                match result {
                    Ok(output) => {
                        if output.track_resource {
                            let Some(node) = node_map.get(node_id.as_str()).copied() else {
                                continue;
                            };
                            created.push((
                                ResourceCreated {
                                    workflow_step_id: node.id.clone(),
                                    workflow_step_name: node.r#type.clone(),
                                    resource_id: output.resource_id.clone(),
                                    resource_type: output.resource_type.clone(),
                                },
                                output.deprovision_step.clone(),
                            ));
                        }
                        node_outputs.insert(node_id, output);
                    }
                    Err(err) => {
                        if wave_failure.is_none() {
                            wave_failure = Some((node_id, err));
                        }
                    }
                }
            }
            if let Some((node_id, err)) = wave_failure {
                failure = Some(match err {
                    FlowError::Forbidden(reason) => FlowError::Forbidden(reason),
                    other => FlowError::StepFailed(format!(
                        "workflow step [{node_id}] failed: {}",
                        other.reason()
                    )),
                });
                break 'waves;
            }
        }

        if let Some(err) = failure {
            let (remaining, rollback_errors) = self
                .rollback_resources(workflow_id, &created, &caller)
                .await;
            let mut message = err.reason().to_owned();
            if !rollback_errors.is_empty() {
                message.push_str("; rollback errors: ");
                message.push_str(&rollback_errors.join("; "));
            }
            let failed_state = WorkflowState {
                workflow_id: workflow_id.to_owned(),
                state: ProvisioningState::Failed,
                resources_created: remaining,
                error: Some(message.clone()),
            };
            self.store_state(failed_state);
            return Err(match err {
                FlowError::Forbidden(reason) => FlowError::Forbidden(reason),
                _ => FlowError::StepFailed(message),
            });
        }

        let resources_created: Vec<ResourceCreated> =
            created.into_iter().map(|(record, _)| record).collect();
        let completed = WorkflowState {
            workflow_id: workflow_id.to_owned(),
            state: ProvisioningState::Completed,
            resources_created,
            error: None,
        };
        self.store_state(completed.clone());
        Ok(completed)
    }

    /// Deprovisions tracked resources in reverse dependency order with optional
    /// [`AllowDeleteFilter`].
    ///
    /// Caller [`SecurityContext`] is captured and enforced on every deletion step. A partial
    /// deletion failure transitions the workflow to [`ProvisioningState::Failed`] while retaining
    /// remaining resources for a subsequent retry.
    pub async fn deprovision_workflow(
        &self,
        workflow_id: &str,
        filter: AllowDeleteFilter,
        sec: &SecurityContext,
    ) -> Result<WorkflowState, FlowError> {
        require_flow_write(sec)?;
        let Some(mut current) = self.get_state(workflow_id) else {
            if self.get_workflow(workflow_id).is_none() {
                return Err(FlowError::NotFound(format!(
                    "workflow [{workflow_id}] not found"
                )));
            }
            return Ok(WorkflowState::not_started(workflow_id));
        };
        match current.state {
            ProvisioningState::Provisioning | ProvisioningState::Deprovisioning => {
                return Err(FlowError::IllegalArgument(format!(
                    "workflow [{workflow_id}] is already {}",
                    current.state.as_str().to_ascii_lowercase()
                )));
            }
            ProvisioningState::NotStarted
            | ProvisioningState::Completed
            | ProvisioningState::Failed => {}
        }

        let caller = sec.clone();
        current.state = ProvisioningState::Deprovisioning;
        current.error = None;
        self.store_state(current.clone());

        let mut remaining = current.resources_created;
        let to_delete: Vec<ResourceCreated> = remaining
            .iter()
            .rev()
            .filter(|record| filter.allows(&record.resource_type))
            .cloned()
            .collect();
        let mut failure_reason: Option<String> = None;

        for record in to_delete {
            let Some(deprovision_step) = deprovision_step_for_create(&record.workflow_step_name)
            else {
                failure_reason = Some(format!(
                    "workflow step [{}] has no deprovision mapping for '{}'",
                    record.workflow_step_id, record.workflow_step_name
                ));
                break;
            };
            let mut inputs = BTreeMap::new();
            inputs.insert(
                "resource_id".to_owned(),
                FlowJson::string(&record.resource_id),
            );
            inputs.insert(
                "resource_type".to_owned(),
                FlowJson::string(&record.resource_type),
            );
            let ctx = StepContext {
                workflow_id: workflow_id.to_owned(),
                step_id: record.workflow_step_id.clone(),
                step_type: record.workflow_step_name.clone(),
                target_resource_id: Some(record.resource_id.clone()),
                inputs,
                sec: caller.clone(),
            };
            if let Err(err) = require_flow_write(&ctx.sec) {
                failure_reason = Some(err.reason().to_owned());
                break;
            }
            match delete_step_future(&self.backend, deprovision_step, ctx).await {
                Ok(()) => {
                    if let Some(pos) = remaining.iter().position(|item| item == &record) {
                        remaining.remove(pos);
                    }
                }
                Err(err) => {
                    failure_reason = Some(format!(
                        "workflow step [{}] deprovision failed: {}",
                        record.workflow_step_id,
                        err.reason()
                    ));
                    break;
                }
            }
        }

        if let Some(reason) = failure_reason {
            let failed_state = WorkflowState {
                workflow_id: workflow_id.to_owned(),
                state: ProvisioningState::Failed,
                resources_created: remaining,
                error: Some(reason.clone()),
            };
            self.store_state(failed_state);
            return Err(FlowError::StepFailed(reason));
        }

        let final_state = WorkflowState {
            workflow_id: workflow_id.to_owned(),
            state: ProvisioningState::NotStarted,
            resources_created: remaining,
            error: None,
        };
        self.store_state(final_state.clone());
        Ok(final_state)
    }

    async fn rollback_resources(
        &self,
        workflow_id: &str,
        created: &[(ResourceCreated, String)],
        sec: &SecurityContext,
    ) -> (Vec<ResourceCreated>, Vec<String>) {
        let mut remaining = Vec::new();
        let mut errors = Vec::new();
        for (record, deprovision_step) in created.iter().rev() {
            let mut inputs = BTreeMap::new();
            inputs.insert(
                "resource_id".to_owned(),
                FlowJson::string(&record.resource_id),
            );
            inputs.insert(
                "resource_type".to_owned(),
                FlowJson::string(&record.resource_type),
            );
            let ctx = StepContext {
                workflow_id: workflow_id.to_owned(),
                step_id: record.workflow_step_id.clone(),
                step_type: record.workflow_step_name.clone(),
                target_resource_id: Some(record.resource_id.clone()),
                inputs,
                sec: sec.clone(),
            };
            if let Err(err) = require_flow_write(&ctx.sec) {
                errors.push(format!("{} ({})", err.reason(), record.resource_id));
                remaining.push(record.clone());
                continue;
            }
            match delete_step_by_name(&self.backend, deprovision_step, ctx).await {
                Ok(()) => {}
                Err(err) => {
                    errors.push(format!("{} ({})", err.reason(), record.resource_id));
                    remaining.push(record.clone());
                }
            }
        }
        remaining.reverse();
        (remaining, errors)
    }
}

fn create_step_future<'a>(
    backend: &'a Arc<dyn FlowStepBackend>,
    ctx: StepContext,
) -> BoxFuture<'a, Result<StepOutput, FlowError>> {
    let step_type = ctx.step_type.clone();
    match step_type.as_str() {
        "create_index" => backend.create_index(ctx),
        "create_connector" => backend.create_connector(ctx),
        "register_remote_model" => backend.register_remote_model(ctx),
        "deploy_model" => backend.deploy_model(ctx),
        "create_ingest_pipeline" => backend.create_ingest_pipeline(ctx),
        "create_search_pipeline" => backend.create_search_pipeline(ctx),
        "register_agent" => backend.register_agent(ctx),
        "create_index_template" => backend.create_index_template(ctx),
        "noop" => backend.noop(ctx),
        other => {
            let message = format!("unsupported provisioning step '{other}'");
            Box::pin(async move { Err(FlowError::UnsupportedStep(message)) })
        }
    }
}

fn delete_step_future<'a>(
    backend: &'a Arc<dyn FlowStepBackend>,
    deprovision_step: &'static str,
    ctx: StepContext,
) -> BoxFuture<'a, Result<(), FlowError>> {
    match deprovision_step {
        "delete_index" => backend.delete_index(ctx),
        "delete_connector" => backend.delete_connector(ctx),
        "delete_model" => backend.delete_model(ctx),
        "undeploy_model" => backend.undeploy_model(ctx),
        "delete_ingest_pipeline" => backend.delete_ingest_pipeline(ctx),
        "delete_search_pipeline" => backend.delete_search_pipeline(ctx),
        "delete_agent" => backend.delete_agent(ctx),
        "delete_index_template" => backend.delete_index_template(ctx),
        "noop" => backend.delete_noop(ctx),
        other => Box::pin(async move {
            Err(FlowError::UnsupportedStep(format!(
                "unsupported deprovision step '{other}'"
            )))
        }),
    }
}

async fn delete_step_by_name(
    backend: &Arc<dyn FlowStepBackend>,
    deprovision_step: &str,
    ctx: StepContext,
) -> Result<(), FlowError> {
    let step = match deprovision_step {
        "delete_index" => "delete_index",
        "delete_connector" => "delete_connector",
        "delete_model" => "delete_model",
        "undeploy_model" => "undeploy_model",
        "delete_ingest_pipeline" => "delete_ingest_pipeline",
        "delete_search_pipeline" => "delete_search_pipeline",
        "delete_agent" => "delete_agent",
        "delete_index_template" => "delete_index_template",
        "noop" => "noop",
        other => {
            return Err(FlowError::UnsupportedStep(format!(
                "unsupported deprovision step '{other}'"
            )));
        }
    };
    delete_step_future(backend, step, ctx).await
}

async fn join_all<T>(mut futures: Vec<BoxFuture<'_, T>>) -> Vec<T> {
    let mut results: Vec<Option<T>> = futures.iter().map(|_| None).collect();
    std::future::poll_fn(|cx| {
        let mut all_done = true;
        for (idx, future) in futures.iter_mut().enumerate() {
            if results[idx].is_none() {
                match future.as_mut().poll(cx) {
                    std::task::Poll::Ready(value) => results[idx] = Some(value),
                    std::task::Poll::Pending => all_done = false,
                }
            }
        }
        if all_done {
            std::task::Poll::Ready(())
        } else {
            std::task::Poll::Pending
        }
    })
    .await;
    results
        .into_iter()
        .map(|value| value.expect("all joined futures completed"))
        .collect()
}
