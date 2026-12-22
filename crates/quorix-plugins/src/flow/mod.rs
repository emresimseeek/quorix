//! OpenSearch 3.10.1 Flow Framework plugin: topological DAG workflow templates, parallel
//! wave-by-wave provisioning, reverse-topological deprovisioning, caller `SecurityContext`
//! enforcement, and all 12 REST operations.

#![deny(unsafe_code)]

pub mod dag;
pub mod engine;
pub mod json;
pub mod router;
pub mod steps;

pub use dag::{WorkflowEdge, WorkflowGraph, WorkflowNode, WorkflowTemplate};
pub use engine::{AllowDeleteFilter, FlowEngine, ProvisioningState, StoredWorkflow, WorkflowState};
pub use json::{FlowJson, parse_json, parse_json_body};
pub use router::{FLOW_FRAMEWORK_API_OPERATIONS, FlowFrameworkPluginRouter};
pub use steps::{
    DeletedFlowResource, FLOW_WORKFLOW_STEPS, FlowError, FlowStepBackend, InMemoryFlowBackend,
    ResourceCreated, StepContext, StepOutput, StoredFlowResource, WorkflowStepDescriptor,
    authorize_flow, deprovision_step_for_create, is_create_step_type, is_delete_step_type,
    is_flow_admin, is_flow_reader, is_flow_writer, is_known_step_type, require_flow_write,
};
