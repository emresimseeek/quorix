//! Full ML Commons service state engine, RBAC enforcement, and `ml`-role node routing.
//!
//! Provides thread-safe in-memory stores for OpenSearch 3.10.1 `_plugins/_ml` resources:
//! model groups, models, chunks, connectors (with strict credential redaction via
//! [`ConnectorView`]), controllers (rate limiters), async tasks, tools, agents,
//! conversational memories/messages/traces, memory containers, agentic memories, and config.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`) with zero new external dependencies.

#![deny(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};
use std::time::{SystemTime, UNIX_EPOCH};

use quorix_common::{QuorixError, QuorixResult, SecurityContext};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::connector::Connector;

/// Prefix for all ML Commons cluster action permissions.
pub const ML_ACTION_PREFIX: &str = "cluster:admin/opensearch/ml/";

/// Default superadmin role name accepted alongside `SecurityContext::is_unrestricted()`.
const SUPERADMIN_ROLES: &[&str] = &["all_access", "superadmin", "ml_full_access"];

fn now_millis() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64)
}

fn next_id(counter: &AtomicU64, prefix: &str) -> String {
    let seq = counter.fetch_add(1, Ordering::Relaxed) + 1;
    format!("{prefix}-{seq:06}")
}

fn is_superadmin(ctx: &SecurityContext) -> bool {
    if ctx.principal.username.is_empty() && ctx.principal.roles.is_empty() && ctx.is_unrestricted()
    {
        return true;
    }
    ctx.principal
        .roles
        .iter()
        .any(|r| SUPERADMIN_ROLES.contains(&r.as_str()))
}

fn has_ml_action_permission(ctx: &SecurityContext, action: &str) -> bool {
    if is_superadmin(ctx) {
        return true;
    }
    let full = format!("{ML_ACTION_PREFIX}{action}");
    let read_only = action.ends_with("/read")
        || action.ends_with("/search")
        || action.ends_with("/get")
        || action == "stats/read"
        || action == "profile/read";

    ctx.principal.roles.iter().any(|r| {
        r == "*"
            || r == "ml_admin"
            || r == &full
            || (r == "ml_read_access" && read_only)
            || (r == "ml_predict_access" && (read_only || action.starts_with("predict")))
    })
}

fn check_action(ctx: &SecurityContext, action: &str) -> QuorixResult<()> {
    if has_ml_action_permission(ctx, action) {
        Ok(())
    } else {
        Err(QuorixError::Forbidden {
            reason: format!(
                "no permissions for [{ML_ACTION_PREFIX}{action}] and User [name={}]",
                ctx.principal.username
            ),
        })
    }
}

/// Access control mode for an ML model group.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ModelGroupAccessMode {
    /// Accessible to any authenticated principal with ML action permissions.
    #[default]
    Public,
    /// Accessible only to the owning principal (or superadmin).
    Private,
    /// Accessible to principals sharing at least one `backend_role` (or owner / superadmin).
    Restricted,
}

impl ModelGroupAccessMode {
    /// Parses an OpenSearch access mode string (`public`, `private`, `restricted`).
    pub fn parse_str(value: &str) -> QuorixResult<Self> {
        match value.to_ascii_lowercase().as_str() {
            "public" => Ok(Self::Public),
            "private" => Ok(Self::Private),
            "restricted" => Ok(Self::Restricted),
            other => Err(QuorixError::IllegalArgument {
                reason: format!(
                    "Invalid model group access mode [{other}]; expected public, private, or restricted"
                ),
            }),
        }
    }
}

/// Model group metadata record with RBAC access controls.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelGroupRecord {
    /// Unique model group identifier.
    pub model_group_id: String,
    /// Human-readable group name.
    pub name: String,
    /// Optional description.
    pub description: String,
    /// RBAC access mode (`public`, `private`, `restricted`).
    pub access: ModelGroupAccessMode,
    /// Backend roles allowed when `access == Restricted`.
    pub backend_roles: Vec<String>,
    /// Owner username recorded at creation time.
    pub owner: String,
    /// Latest registered model version in this group.
    pub latest_version: u64,
    /// Creation timestamp in epoch milliseconds.
    pub created_time: u64,
    /// Last update timestamp in epoch milliseconds.
    pub last_updated_time: u64,
}

impl ModelGroupRecord {
    /// Returns `true` when `ctx` is authorized to access this model group.
    #[must_use]
    pub fn is_accessible_by(&self, ctx: &SecurityContext) -> bool {
        if is_superadmin(ctx) {
            return true;
        }
        match self.access {
            ModelGroupAccessMode::Public => true,
            ModelGroupAccessMode::Private => {
                !ctx.principal.username.is_empty() && ctx.principal.username == self.owner
            }
            ModelGroupAccessMode::Restricted => {
                if !ctx.principal.username.is_empty() && ctx.principal.username == self.owner {
                    return true;
                }
                self.backend_roles
                    .iter()
                    .any(|role| ctx.principal.backend_roles.contains(role))
            }
        }
    }
}

/// Deployment lifecycle state of a registered model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum ModelState {
    /// Registered metadata only.
    Registered,
    /// Currently deploying to ML nodes.
    Deploying,
    /// Deployed and ready for inference.
    Deployed,
    /// Deployed on a subset of requested nodes.
    PartiallyDeployed,
    /// Explicitly undeployed.
    Undeployed,
    /// Deployment failed.
    DeployFailed,
}

/// Registered ML model metadata record.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelRecord {
    /// Unique model identifier.
    pub model_id: String,
    /// Human-readable model name.
    pub name: String,
    /// Owning model group identifier (if any).
    pub model_group_id: Option<String>,
    /// Semantic/integer version within the model group.
    pub model_version: String,
    /// Algorithm name (e.g., `TEXT_EMBEDDING`, `REMOTE`, `KMEANS`, `LOCAL_SAMPLE_CALCULATOR`).
    pub algorithm: String,
    /// Current model lifecycle state.
    pub model_state: ModelState,
    /// Optional description.
    pub description: String,
    /// Optional connector ID for remote models.
    pub connector_id: Option<String>,
    /// Model format (e.g., `TORCH_SCRIPT`, `ONNX`, `CANDLE`, `REMOTE`).
    pub model_format: Option<String>,
    /// Number of uploaded chunks.
    pub total_chunks: usize,
    /// Nodes where the model is currently deployed.
    pub deployed_nodes: Vec<String>,
    /// Raw model config JSON payload.
    pub model_config: Value,
    /// Creation timestamp in epoch milliseconds.
    pub created_time: u64,
    /// Last update timestamp in epoch milliseconds.
    pub last_updated_time: u64,
    /// Inference request count served by this model.
    pub predict_count: u64,
}

/// Rate limiter configuration for a single model controller.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RateLimiterConfig {
    /// Maximum requests allowed per period.
    pub limit: u64,
    /// Period unit (`MILLISECONDS`, `SECONDS`, `MINUTES`, `HOURS`).
    pub unit: String,
    /// Token bucket refill timestamp in epoch ms (internal tracking).
    #[serde(default)]
    pub window_start_ms: u64,
    /// Requests consumed in the current window (internal tracking).
    #[serde(default)]
    pub used_in_window: u64,
}

impl RateLimiterConfig {
    fn window_duration_ms(&self) -> u64 {
        match self.unit.to_ascii_uppercase().as_str() {
            "MILLISECONDS" | "MILLISECOND" | "MS" => 1,
            "MINUTES" | "MINUTE" | "M" => 60_000,
            "HOURS" | "HOUR" | "H" => 3_600_000,
            _ => 1_000,
        }
    }

    /// Consumes one token if available; returns `false` when rate-limited.
    pub fn try_acquire(&mut self, now_ms: u64) -> bool {
        if self.limit == 0 {
            return true;
        }
        let duration = self.window_duration_ms();
        if self.window_start_ms == 0 || now_ms.saturating_sub(self.window_start_ms) >= duration {
            self.window_start_ms = now_ms;
            self.used_in_window = 0;
        }
        if self.used_in_window >= self.limit {
            return false;
        }
        self.used_in_window += 1;
        true
    }
}

/// Per-model controller holding user and ML-level rate limiters.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelController {
    /// Target model identifier.
    pub model_id: String,
    /// Per-user rate limiters keyed by username (or `"default"`).
    pub user_rate_limiter: BTreeMap<String, RateLimiterConfig>,
    /// Global ML rate limiter for the model.
    pub ml_rate_limiter: Option<RateLimiterConfig>,
    /// Creation timestamp in epoch milliseconds.
    pub created_time: u64,
    /// Last update timestamp in epoch milliseconds.
    pub last_updated_time: u64,
}

/// Async ML task lifecycle state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum MlTaskState {
    /// Task created and queued.
    Created,
    /// Task actively executing.
    Running,
    /// Task completed successfully.
    Completed,
    /// Task failed with an error.
    Failed,
    /// Task cancelled before completion.
    Cancelled,
}

/// Asynchronous ML task tracking record.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MlTaskRecord {
    /// Unique task identifier.
    pub task_id: String,
    /// Optional model identifier associated with the task.
    pub model_id: Option<String>,
    /// Task type (e.g., `REGISTER_MODEL`, `DEPLOY_MODEL`, `BATCH_PREDICTION`, `TRAIN`).
    pub task_type: String,
    /// Function/algorithm name.
    pub function_name: String,
    /// Current lifecycle state.
    pub state: MlTaskState,
    /// Progress indicator (0..=100).
    pub progress: f64,
    /// Optional error message when `state == Failed`.
    pub error: Option<String>,
    /// Optional output payload.
    pub response: Option<Value>,
    /// Creation timestamp in epoch milliseconds.
    pub create_time: u64,
    /// Last update timestamp in epoch milliseconds.
    pub last_update_time: u64,
}

/// Supported ML Commons agent types.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum AgentType {
    /// Sequential tool execution flow agent.
    #[default]
    Flow,
    /// Conversational agent backed by an LLM and memory.
    Conversational,
    /// Combined conversational and flow agent.
    ConversationalFlow,
}

impl AgentType {
    /// Parses an agent type string.
    pub fn parse_str(value: &str) -> QuorixResult<Self> {
        match value.to_ascii_lowercase().as_str() {
            "flow" => Ok(Self::Flow),
            "conversational" => Ok(Self::Conversational),
            "conversational_flow" => Ok(Self::ConversationalFlow),
            other => Err(QuorixError::IllegalArgument {
                reason: format!(
                    "Invalid agent type [{other}]; expected flow, conversational, or conversational_flow"
                ),
            }),
        }
    }
}

/// Tool definition attached to an agent.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentToolSpec {
    /// Tool type name (e.g., `SearchIndexTool`, `ListIndexTool`, `MLModelTool`).
    #[serde(rename = "type")]
    pub tool_type: String,
    /// Optional tool name override.
    pub name: Option<String>,
    /// Optional tool description.
    pub description: Option<String>,
    /// Arbitrary tool parameters.
    #[serde(default)]
    pub parameters: Value,
}

/// Registered agent record.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentRecord {
    /// Unique agent identifier.
    pub agent_id: String,
    /// Human-readable agent name.
    pub name: String,
    /// Agent execution mode.
    #[serde(rename = "type")]
    pub agent_type: AgentType,
    /// Optional description.
    pub description: String,
    /// Ordered list of tools executed by the agent.
    pub tools: Vec<AgentToolSpec>,
    /// Optional memory configuration.
    pub memory: Option<Value>,
    /// Optional app type metadata.
    pub app_type: Option<String>,
    /// Creation timestamp in epoch milliseconds.
    pub created_time: u64,
    /// Last update timestamp in epoch milliseconds.
    pub last_updated_time: u64,
}

/// Conversational memory record.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryRecord {
    /// Unique memory (conversation) identifier.
    pub memory_id: String,
    /// Human-readable conversation name.
    pub name: String,
    /// Owner username.
    pub user: String,
    /// Creation timestamp in epoch milliseconds.
    pub create_time: u64,
    /// Last update timestamp in epoch milliseconds.
    pub updated_time: u64,
}

/// Individual message within a conversational memory.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MessageRecord {
    /// Unique message identifier.
    pub message_id: String,
    /// Parent memory identifier.
    pub memory_id: String,
    /// User prompt / input text.
    pub input: String,
    /// Assistant / prompt template prefix.
    pub prompt_template: Option<String>,
    /// Model or agent response text.
    pub response: String,
    /// Origin identifier (e.g. agent name).
    pub origin: String,
    /// Additional metadata JSON.
    pub additional_info: Value,
    /// Creation timestamp in epoch milliseconds.
    pub create_time: u64,
    /// Last update timestamp in epoch milliseconds.
    pub updated_time: u64,
}

/// Execution trace attached to a message.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TraceRecord {
    /// Unique trace identifier.
    pub trace_id: String,
    /// Parent message identifier.
    pub message_id: String,
    /// Step number (1-indexed).
    pub trace_number: u64,
    /// Origin tool or agent name.
    pub origin: String,
    /// Tool input payload.
    pub input: String,
    /// Tool output payload.
    pub response: String,
    /// Creation timestamp in epoch milliseconds.
    pub create_time: u64,
}

/// Memory container record (OpenSearch 3.x agentic memory API).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryContainerRecord {
    /// Unique memory container identifier.
    pub memory_container_id: String,
    /// Human-readable container name.
    pub name: String,
    /// Optional description.
    pub description: String,
    /// Arbitrary container configuration JSON.
    pub configuration: Value,
    /// Creation timestamp in epoch milliseconds.
    pub created_time: u64,
    /// Last update timestamp in epoch milliseconds.
    pub last_updated_time: u64,
}

/// Agentic memory entry stored inside a container.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgenticMemoryEntry {
    /// Unique entry identifier.
    pub id: String,
    /// Parent container identifier.
    pub memory_container_id: String,
    /// Memory type (`sessions`, `working`, `long-term`, `history`).
    pub memory_type: String,
    /// Arbitrary payload JSON.
    pub data: Value,
    /// Creation timestamp in epoch milliseconds.
    pub created_time: u64,
    /// Last update timestamp in epoch milliseconds.
    pub last_updated_time: u64,
}

/// Built-in ML Commons tool metadata.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolDescriptor {
    /// Tool name.
    pub name: String,
    /// Tool type identifier.
    #[serde(rename = "type")]
    pub tool_type: String,
    /// Human-readable description.
    pub description: String,
    /// Input schema summary.
    pub attributes: Value,
}

/// Load balancing strategy for selecting a target `ml`-role node.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LoadBalanceStrategy {
    /// Cycle evenly across eligible `ml`-role nodes.
    #[default]
    RoundRobin,
    /// Pick the eligible `ml`-role node with the fewest active inflight requests.
    LeastInflight,
}

/// Cluster node descriptor tracked by [`MlNodeRouter`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MlNodeInfo {
    /// Unique node identifier.
    pub node_id: String,
    /// Human-readable node name.
    pub node_name: String,
    /// Whether this node has the `ml` role enabled.
    pub is_ml_role: bool,
    /// Whether this node is currently healthy and routable.
    pub healthy: bool,
    /// Active inflight prediction requests on this node.
    pub inflight_requests: u64,
    /// Total prediction requests completed on this node.
    pub completed_requests: u64,
}

/// Dispatch hook for forwarding `_predict` requests from a coordinator node to a target
/// `ml`-role node over Plane 1 QUIC transport (or an in-process mock in tests).
pub trait MlTransportDispatch: Send + Sync {
    /// Forwards a prediction request for `model_id` to `target_node_id`.
    fn forward_predict(
        &self,
        target_node_id: &str,
        model_id: &str,
        payload: &Value,
    ) -> QuorixResult<Value>;
}

/// In-process multi-node transport implementation for deterministic tests and single-node fallback.
#[derive(Debug, Default)]
pub struct InProcessMlTransport {
    routes_recorded: RwLock<Vec<(String, String)>>,
}

impl InProcessMlTransport {
    /// Creates an empty in-process transport dispatcher.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns a snapshot of `(target_node_id, model_id)` dispatches recorded so far.
    #[must_use]
    pub fn recorded_dispatches(&self) -> Vec<(String, String)> {
        self.routes_recorded
            .read()
            .map(|g| g.clone())
            .unwrap_or_default()
    }
}

impl MlTransportDispatch for InProcessMlTransport {
    fn forward_predict(
        &self,
        target_node_id: &str,
        model_id: &str,
        payload: &Value,
    ) -> QuorixResult<Value> {
        if let Ok(mut guard) = self.routes_recorded.write() {
            guard.push((target_node_id.to_owned(), model_id.to_owned()));
        }
        Ok(json!({
            "model_id": model_id,
            "served_by_node": target_node_id,
            "inference_results": [{
                "output": [{
                    "name": "sentence_embedding",
                    "data_type": "FLOAT32",
                    "shape": [4],
                    "data": [0.25, 0.5, 0.75, 1.0]
                }]
            }],
            "echo_input": payload
        }))
    }
}

/// Routing and deployment state tracker for `ml`-role nodes.
#[derive(Debug)]
pub struct MlNodeRouter {
    local_node_id: String,
    strategy: RwLock<LoadBalanceStrategy>,
    rr_cursor: AtomicU64,
    nodes: RwLock<BTreeMap<String, MlNodeInfo>>,
    model_assignments: RwLock<BTreeMap<String, BTreeSet<String>>>,
}

impl MlNodeRouter {
    /// Creates a new router with `local_node_id` registered as a healthy `ml`-role node.
    #[must_use]
    pub fn new(local_node_id: impl Into<String>) -> Self {
        let local_id = local_node_id.into();
        let mut nodes = BTreeMap::new();
        nodes.insert(
            local_id.clone(),
            MlNodeInfo {
                node_id: local_id.clone(),
                node_name: local_id.clone(),
                is_ml_role: true,
                healthy: true,
                inflight_requests: 0,
                completed_requests: 0,
            },
        );
        Self {
            local_node_id: local_id,
            strategy: RwLock::new(LoadBalanceStrategy::RoundRobin),
            rr_cursor: AtomicU64::new(0),
            nodes: RwLock::new(nodes),
            model_assignments: RwLock::new(BTreeMap::new()),
        }
    }

    /// Sets the active load-balancing strategy.
    pub fn set_strategy(&self, strategy: LoadBalanceStrategy) {
        if let Ok(mut guard) = self.strategy.write() {
            *guard = strategy;
        }
    }

    /// Registers or updates a cluster node descriptor.
    pub fn register_node(&self, info: MlNodeInfo) {
        if let Ok(mut guard) = self.nodes.write() {
            guard.insert(info.node_id.clone(), info);
        }
    }

    /// Lists all registered nodes.
    #[must_use]
    pub fn list_nodes(&self) -> Vec<MlNodeInfo> {
        self.nodes
            .read()
            .map(|g| g.values().cloned().collect())
            .unwrap_or_default()
    }

    /// Lists healthy nodes carrying the `ml` role.
    #[must_use]
    pub fn eligible_ml_nodes(&self) -> Vec<String> {
        self.nodes
            .read()
            .map(|g| {
                g.values()
                    .filter(|n| n.is_ml_role && n.healthy)
                    .map(|n| n.node_id.clone())
                    .collect()
            })
            .unwrap_or_default()
    }

    /// Assigns `model_id` to the requested healthy `ml`-role nodes (or all eligible ones if empty).
    pub fn assign_model(&self, model_id: &str, requested_nodes: &[String]) -> Vec<String> {
        let eligible = self.eligible_ml_nodes();
        let chosen: Vec<String> = if requested_nodes.is_empty() {
            eligible
        } else {
            requested_nodes
                .iter()
                .filter(|id| eligible.contains(id))
                .cloned()
                .collect()
        };
        if let Ok(mut map) = self.model_assignments.write() {
            map.insert(model_id.to_owned(), chosen.iter().cloned().collect());
        }
        chosen
    }

    /// Removes all node assignments for `model_id`.
    pub fn unassign_model(&self, model_id: &str, node_ids: &[String]) -> Vec<String> {
        let mut removed = Vec::new();
        if let Ok(mut map) = self.model_assignments.write()
            && let Some(set) = map.get_mut(model_id)
        {
            if node_ids.is_empty() {
                removed.extend(set.iter().cloned());
                set.clear();
            } else {
                for id in node_ids {
                    if set.remove(id) {
                        removed.push(id.clone());
                    }
                }
            }
            if set.is_empty() {
                map.remove(model_id);
            }
        }
        removed
    }

    /// Selects a healthy `ml`-role node hosting `model_id` using the configured strategy.
    pub fn select_node_for_model(&self, model_id: &str) -> QuorixResult<String> {
        let assigned: Vec<String> = self
            .model_assignments
            .read()
            .map(|m| {
                m.get(model_id)
                    .map(|s| s.iter().cloned().collect())
                    .unwrap_or_default()
            })
            .unwrap_or_default();

        let nodes_guard = self.nodes.read().map_err(|_| QuorixError::Internal {
            reason: "ML node router lock poisoned".to_owned(),
            caused_by: None,
        })?;

        let candidates: Vec<&MlNodeInfo> = assigned
            .iter()
            .filter_map(|id| nodes_guard.get(id))
            .filter(|n| n.is_ml_role && n.healthy)
            .collect();

        if candidates.is_empty() {
            return Err(QuorixError::ResourceNotFound {
                resource_type: "deployed_model".to_owned(),
                resource_id: model_id.to_owned(),
                reason: format!("Model [{model_id}] is not deployed on any healthy ml-role node"),
            });
        }

        let strategy = self
            .strategy
            .read()
            .map(|g| *g)
            .unwrap_or(LoadBalanceStrategy::RoundRobin);

        let selected = match strategy {
            LoadBalanceStrategy::RoundRobin => {
                let idx = self.rr_cursor.fetch_add(1, Ordering::Relaxed) as usize;
                candidates[idx % candidates.len()]
            }
            LoadBalanceStrategy::LeastInflight => candidates
                .iter()
                .copied()
                .min_by_key(|n| (n.inflight_requests, n.completed_requests))
                .unwrap_or(candidates[0]),
        };

        Ok(selected.node_id.clone())
    }

    /// Increments inflight counter for `node_id`.
    pub fn begin_request(&self, node_id: &str) {
        if let Ok(mut guard) = self.nodes.write()
            && let Some(node) = guard.get_mut(node_id)
        {
            node.inflight_requests += 1;
        }
    }

    /// Decrements inflight counter and increments completed counter for `node_id`.
    pub fn finish_request(&self, node_id: &str) {
        if let Ok(mut guard) = self.nodes.write()
            && let Some(node) = guard.get_mut(node_id)
        {
            node.inflight_requests = node.inflight_requests.saturating_sub(1);
            node.completed_requests += 1;
        }
    }

    /// Returns the local node ID associated with this router.
    #[must_use]
    pub fn local_node_id(&self) -> &str {
        &self.local_node_id
    }
}

/// Type alias emphasizing cluster-wide ML routing semantics.
pub type MlClusterRouting = MlNodeRouter;

/// Stored connector entry holding the full [`Connector`] internally and redacting secrets on read.
#[derive(Debug, Clone)]
struct StoredConnector {
    connector_id: String,
    inner: Connector,
    created_time: u64,
    last_updated_time: u64,
}

impl StoredConnector {
    fn to_redacted_value(&self) -> Value {
        let view = self.inner.to_view();
        let mut obj = serde_json::to_value(view).unwrap_or_else(|_| json!({}));
        if let Some(map) = obj.as_object_mut() {
            map.insert("connector_id".to_owned(), json!(self.connector_id));
            map.insert("created_time".to_owned(), json!(self.created_time));
            map.insert(
                "last_updated_time".to_owned(),
                json!(self.last_updated_time),
            );
        }
        obj
    }
}

/// Thread-safe ML Commons service backing all `_plugins/_ml` operations.
pub struct MlService {
    id_seq: AtomicU64,
    model_groups: RwLock<BTreeMap<String, ModelGroupRecord>>,
    models: RwLock<BTreeMap<String, ModelRecord>>,
    model_chunks: RwLock<BTreeMap<String, BTreeMap<u32, Vec<u8>>>>,
    connectors: RwLock<BTreeMap<String, StoredConnector>>,
    controllers: RwLock<BTreeMap<String, ModelController>>,
    tasks: RwLock<BTreeMap<String, MlTaskRecord>>,
    agents: RwLock<BTreeMap<String, AgentRecord>>,
    memories: RwLock<BTreeMap<String, MemoryRecord>>,
    messages: RwLock<BTreeMap<String, MessageRecord>>,
    traces: RwLock<BTreeMap<String, Vec<TraceRecord>>>,
    memory_containers: RwLock<BTreeMap<String, MemoryContainerRecord>>,
    agentic_memories: RwLock<BTreeMap<String, AgenticMemoryEntry>>,
    configs: RwLock<BTreeMap<String, Value>>,
    tools: Vec<ToolDescriptor>,
    router: Arc<MlNodeRouter>,
    transport: RwLock<Arc<dyn MlTransportDispatch>>,
}

impl std::fmt::Debug for MlService {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MlService")
            .field("local_node_id", &self.router.local_node_id())
            .finish_non_exhaustive()
    }
}

impl Default for MlService {
    fn default() -> Self {
        Self::new("node-local")
    }
}

impl MlService {
    /// Creates a new [`MlService`] rooted at `local_node_id`.
    #[must_use]
    pub fn new(local_node_id: impl Into<String>) -> Self {
        Self {
            id_seq: AtomicU64::new(0),
            model_groups: RwLock::new(BTreeMap::new()),
            models: RwLock::new(BTreeMap::new()),
            model_chunks: RwLock::new(BTreeMap::new()),
            connectors: RwLock::new(BTreeMap::new()),
            controllers: RwLock::new(BTreeMap::new()),
            tasks: RwLock::new(BTreeMap::new()),
            agents: RwLock::new(BTreeMap::new()),
            memories: RwLock::new(BTreeMap::new()),
            messages: RwLock::new(BTreeMap::new()),
            traces: RwLock::new(BTreeMap::new()),
            memory_containers: RwLock::new(BTreeMap::new()),
            agentic_memories: RwLock::new(BTreeMap::new()),
            configs: RwLock::new(BTreeMap::new()),
            tools: default_tools(),
            router: Arc::new(MlNodeRouter::new(local_node_id)),
            transport: RwLock::new(Arc::new(InProcessMlTransport::new())),
        }
    }

    /// Returns the cluster node router used for deployment tracking and `_predict` forwarding.
    #[must_use]
    pub fn router(&self) -> &Arc<MlNodeRouter> {
        &self.router
    }

    /// Installs a custom [`MlTransportDispatch`] implementation (e.g. Plane 1 QUIC forwarding).
    pub fn set_transport(&self, transport: Arc<dyn MlTransportDispatch>) {
        if let Ok(mut guard) = self.transport.write() {
            *guard = transport;
        }
    }

    // -------------------------------------------------------------------------
    // Model Groups
    // -------------------------------------------------------------------------

    /// Registers a new model group with RBAC access controls.
    pub fn register_model_group(
        &self,
        ctx: &SecurityContext,
        name: impl Into<String>,
        description: impl Into<String>,
        access: ModelGroupAccessMode,
        backend_roles: Vec<String>,
    ) -> QuorixResult<ModelGroupRecord> {
        check_action(ctx, "model_groups/register")?;
        let now = now_millis();
        let record = ModelGroupRecord {
            model_group_id: next_id(&self.id_seq, "mg"),
            name: name.into(),
            description: description.into(),
            access,
            backend_roles,
            owner: ctx.principal.username.clone(),
            latest_version: 0,
            created_time: now,
            last_updated_time: now,
        };
        let mut guard = self
            .model_groups
            .write()
            .map_err(|_| QuorixError::Internal {
                reason: "model_groups lock poisoned".to_owned(),
                caused_by: None,
            })?;
        guard.insert(record.model_group_id.clone(), record.clone());
        Ok(record)
    }

    /// Retrieves a model group enforcing RBAC visibility.
    pub fn get_model_group(
        &self,
        ctx: &SecurityContext,
        model_group_id: &str,
    ) -> QuorixResult<ModelGroupRecord> {
        check_action(ctx, "model_groups/read")?;
        let guard = self
            .model_groups
            .read()
            .map_err(|_| QuorixError::Internal {
                reason: "model_groups lock poisoned".to_owned(),
                caused_by: None,
            })?;
        let group = guard
            .get(model_group_id)
            .ok_or_else(|| QuorixError::ResourceNotFound {
                resource_type: "model_group".to_owned(),
                resource_id: model_group_id.to_owned(),
                reason: format!("Model group [{model_group_id}] not found"),
            })?;
        if !group.is_accessible_by(ctx) {
            return Err(QuorixError::Forbidden {
                reason: format!(
                    "User [name={}] does not have access to model group [{model_group_id}]",
                    ctx.principal.username
                ),
            });
        }
        Ok(group.clone())
    }

    /// Updates mutable fields of a model group.
    pub fn update_model_group(
        &self,
        ctx: &SecurityContext,
        model_group_id: &str,
        name: Option<String>,
        description: Option<String>,
        access: Option<ModelGroupAccessMode>,
        backend_roles: Option<Vec<String>>,
    ) -> QuorixResult<ModelGroupRecord> {
        check_action(ctx, "model_groups/update")?;
        let mut guard = self
            .model_groups
            .write()
            .map_err(|_| QuorixError::Internal {
                reason: "model_groups lock poisoned".to_owned(),
                caused_by: None,
            })?;
        let group = guard
            .get_mut(model_group_id)
            .ok_or_else(|| QuorixError::ResourceNotFound {
                resource_type: "model_group".to_owned(),
                resource_id: model_group_id.to_owned(),
                reason: format!("Model group [{model_group_id}] not found"),
            })?;
        if !group.is_accessible_by(ctx) {
            return Err(QuorixError::Forbidden {
                reason: format!(
                    "User [name={}] cannot update model group [{model_group_id}]",
                    ctx.principal.username
                ),
            });
        }
        if let Some(n) = name {
            group.name = n;
        }
        if let Some(d) = description {
            group.description = d;
        }
        if let Some(a) = access {
            group.access = a;
        }
        if let Some(br) = backend_roles {
            group.backend_roles = br;
        }
        group.last_updated_time = now_millis();
        Ok(group.clone())
    }

    /// Searches visible model groups filtered by optional substring match on name/description.
    pub fn search_model_groups(
        &self,
        ctx: &SecurityContext,
        name_filter: Option<&str>,
    ) -> QuorixResult<Vec<ModelGroupRecord>> {
        check_action(ctx, "model_groups/search")?;
        let guard = self
            .model_groups
            .read()
            .map_err(|_| QuorixError::Internal {
                reason: "model_groups lock poisoned".to_owned(),
                caused_by: None,
            })?;
        Ok(guard
            .values()
            .filter(|g| g.is_accessible_by(ctx))
            .filter(|g| {
                name_filter
                    .map(|q| g.name.contains(q) || g.description.contains(q))
                    .unwrap_or(true)
            })
            .cloned()
            .collect())
    }

    /// Deletes a model group if authorized.
    pub fn delete_model_group(
        &self,
        ctx: &SecurityContext,
        model_group_id: &str,
    ) -> QuorixResult<()> {
        check_action(ctx, "model_groups/delete")?;
        let mut guard = self
            .model_groups
            .write()
            .map_err(|_| QuorixError::Internal {
                reason: "model_groups lock poisoned".to_owned(),
                caused_by: None,
            })?;
        let existing = guard
            .get(model_group_id)
            .ok_or_else(|| QuorixError::ResourceNotFound {
                resource_type: "model_group".to_owned(),
                resource_id: model_group_id.to_owned(),
                reason: format!("Model group [{model_group_id}] not found"),
            })?;
        if !existing.is_accessible_by(ctx) {
            return Err(QuorixError::Forbidden {
                reason: format!(
                    "User [name={}] cannot delete model group [{model_group_id}]",
                    ctx.principal.username
                ),
            });
        }
        guard.remove(model_group_id);
        Ok(())
    }

    // -------------------------------------------------------------------------
    // Connectors (with strict credential redaction)
    // -------------------------------------------------------------------------

    /// Creates a new remote connector and returns its redacted JSON view.
    pub fn create_connector(
        &self,
        ctx: &SecurityContext,
        connector: Connector,
    ) -> QuorixResult<Value> {
        check_action(ctx, "connectors/create")?;
        let now = now_millis();
        let connector_id = next_id(&self.id_seq, "conn");
        let entry = StoredConnector {
            connector_id: connector_id.clone(),
            inner: connector,
            created_time: now,
            last_updated_time: now,
        };
        let redacted = entry.to_redacted_value();
        let mut guard = self.connectors.write().map_err(|_| QuorixError::Internal {
            reason: "connectors lock poisoned".to_owned(),
            caused_by: None,
        })?;
        guard.insert(connector_id.clone(), entry);
        Ok(json!({ "connector_id": connector_id, "connector": redacted }))
    }

    /// Gets a connector strictly redacting credentials via [`ConnectorView`].
    pub fn get_connector(&self, ctx: &SecurityContext, connector_id: &str) -> QuorixResult<Value> {
        check_action(ctx, "connectors/read")?;
        let guard = self.connectors.read().map_err(|_| QuorixError::Internal {
            reason: "connectors lock poisoned".to_owned(),
            caused_by: None,
        })?;
        let entry = guard
            .get(connector_id)
            .ok_or_else(|| QuorixError::ResourceNotFound {
                resource_type: "connector".to_owned(),
                resource_id: connector_id.to_owned(),
                reason: format!("Connector [{connector_id}] not found"),
            })?;
        Ok(entry.to_redacted_value())
    }

    /// Updates a connector description/parameters/credentials and returns redacted metadata.
    pub fn update_connector(
        &self,
        ctx: &SecurityContext,
        connector_id: &str,
        updated: Connector,
    ) -> QuorixResult<Value> {
        check_action(ctx, "connectors/update")?;
        let mut guard = self.connectors.write().map_err(|_| QuorixError::Internal {
            reason: "connectors lock poisoned".to_owned(),
            caused_by: None,
        })?;
        let entry = guard
            .get_mut(connector_id)
            .ok_or_else(|| QuorixError::ResourceNotFound {
                resource_type: "connector".to_owned(),
                resource_id: connector_id.to_owned(),
                reason: format!("Connector [{connector_id}] not found"),
            })?;
        entry.inner = updated;
        entry.last_updated_time = now_millis();
        Ok(json!({ "connector_id": connector_id, "result": "updated" }))
    }

    /// Searches all connectors returning strictly redacted views.
    pub fn search_connectors(&self, ctx: &SecurityContext) -> QuorixResult<Vec<Value>> {
        check_action(ctx, "connectors/search")?;
        let guard = self.connectors.read().map_err(|_| QuorixError::Internal {
            reason: "connectors lock poisoned".to_owned(),
            caused_by: None,
        })?;
        Ok(guard
            .values()
            .map(StoredConnector::to_redacted_value)
            .collect())
    }

    /// Deletes a connector.
    pub fn delete_connector(&self, ctx: &SecurityContext, connector_id: &str) -> QuorixResult<()> {
        check_action(ctx, "connectors/delete")?;
        let mut guard = self.connectors.write().map_err(|_| QuorixError::Internal {
            reason: "connectors lock poisoned".to_owned(),
            caused_by: None,
        })?;
        guard
            .remove(connector_id)
            .ok_or_else(|| QuorixError::ResourceNotFound {
                resource_type: "connector".to_owned(),
                resource_id: connector_id.to_owned(),
                reason: format!("Connector [{connector_id}] not found"),
            })?;
        Ok(())
    }

    // -------------------------------------------------------------------------
    // Models, Chunks, Deploy, Undeploy, Predict
    // -------------------------------------------------------------------------

    /// Registers a model and records a completed task.
    #[allow(clippy::too_many_arguments)]
    pub fn register_model(
        &self,
        ctx: &SecurityContext,
        name: impl Into<String>,
        model_group_id: Option<String>,
        algorithm: impl Into<String>,
        description: impl Into<String>,
        connector_id: Option<String>,
        model_format: Option<String>,
        model_config: Value,
    ) -> QuorixResult<(ModelRecord, MlTaskRecord)> {
        check_action(ctx, "models/register")?;
        let version = if let Some(ref mg_id) = model_group_id {
            let mut mg_guard = self
                .model_groups
                .write()
                .map_err(|_| QuorixError::Internal {
                    reason: "model_groups lock poisoned".to_owned(),
                    caused_by: None,
                })?;
            let group = mg_guard
                .get_mut(mg_id)
                .ok_or_else(|| QuorixError::ResourceNotFound {
                    resource_type: "model_group".to_owned(),
                    resource_id: mg_id.clone(),
                    reason: format!("Model group [{mg_id}] not found"),
                })?;
            if !group.is_accessible_by(ctx) {
                return Err(QuorixError::Forbidden {
                    reason: format!(
                        "User [name={}] cannot register model in group [{mg_id}]",
                        ctx.principal.username
                    ),
                });
            }
            group.latest_version += 1;
            group.last_updated_time = now_millis();
            group.latest_version.to_string()
        } else {
            "1".to_owned()
        };

        let now = now_millis();
        let algo = algorithm.into();
        let model = ModelRecord {
            model_id: next_id(&self.id_seq, "model"),
            name: name.into(),
            model_group_id,
            model_version: version,
            algorithm: algo.clone(),
            model_state: ModelState::Registered,
            description: description.into(),
            connector_id,
            model_format,
            total_chunks: 0,
            deployed_nodes: Vec::new(),
            model_config,
            created_time: now,
            last_updated_time: now,
            predict_count: 0,
        };

        let task = self.record_task(
            Some(model.model_id.clone()),
            "REGISTER_MODEL",
            &algo,
            MlTaskState::Completed,
            Some(json!({ "model_id": model.model_id })),
        );

        let mut guard = self.models.write().map_err(|_| QuorixError::Internal {
            reason: "models lock poisoned".to_owned(),
            caused_by: None,
        })?;
        guard.insert(model.model_id.clone(), model.clone());
        Ok((model, task))
    }

    /// Uploads a binary chunk for a registered model.
    pub fn upload_chunk(
        &self,
        ctx: &SecurityContext,
        model_id: &str,
        chunk_number: u32,
        bytes: Vec<u8>,
    ) -> QuorixResult<usize> {
        check_action(ctx, "models/upload_chunk")?;
        let mut models = self.models.write().map_err(|_| QuorixError::Internal {
            reason: "models lock poisoned".to_owned(),
            caused_by: None,
        })?;
        let model = models
            .get_mut(model_id)
            .ok_or_else(|| QuorixError::ResourceNotFound {
                resource_type: "model".to_owned(),
                resource_id: model_id.to_owned(),
                reason: format!("Model [{model_id}] not found"),
            })?;
        let mut chunks = self
            .model_chunks
            .write()
            .map_err(|_| QuorixError::Internal {
                reason: "model_chunks lock poisoned".to_owned(),
                caused_by: None,
            })?;
        let entry = chunks.entry(model_id.to_owned()).or_default();
        entry.insert(chunk_number, bytes);
        model.total_chunks = entry.len();
        model.last_updated_time = now_millis();
        Ok(model.total_chunks)
    }

    /// Deploys a model onto eligible healthy `ml`-role nodes.
    pub fn deploy_model(
        &self,
        ctx: &SecurityContext,
        model_id: &str,
        requested_nodes: &[String],
    ) -> QuorixResult<(ModelRecord, MlTaskRecord)> {
        check_action(ctx, "models/deploy")?;
        let assigned = self.router.assign_model(model_id, requested_nodes);
        if assigned.is_empty() {
            return Err(QuorixError::IllegalArgument {
                reason: "No healthy ml-role nodes available for deployment".to_owned(),
            });
        }
        let mut guard = self.models.write().map_err(|_| QuorixError::Internal {
            reason: "models lock poisoned".to_owned(),
            caused_by: None,
        })?;
        let model = guard
            .get_mut(model_id)
            .ok_or_else(|| QuorixError::ResourceNotFound {
                resource_type: "model".to_owned(),
                resource_id: model_id.to_owned(),
                reason: format!("Model [{model_id}] not found"),
            })?;
        model.deployed_nodes = assigned.clone();
        model.model_state = if !requested_nodes.is_empty() && assigned.len() < requested_nodes.len()
        {
            ModelState::PartiallyDeployed
        } else {
            ModelState::Deployed
        };
        model.last_updated_time = now_millis();
        let snapshot = model.clone();
        drop(guard);

        let task = self.record_task(
            Some(model_id.to_owned()),
            "DEPLOY_MODEL",
            &snapshot.algorithm,
            MlTaskState::Completed,
            Some(json!({ "model_id": model_id, "nodes": assigned })),
        );
        Ok((snapshot, task))
    }

    /// Undeploys a model from all or selected nodes.
    pub fn undeploy_model(
        &self,
        ctx: &SecurityContext,
        model_id: &str,
        node_ids: &[String],
    ) -> QuorixResult<Vec<String>> {
        check_action(ctx, "models/undeploy")?;
        let removed = self.router.unassign_model(model_id, node_ids);
        let mut guard = self.models.write().map_err(|_| QuorixError::Internal {
            reason: "models lock poisoned".to_owned(),
            caused_by: None,
        })?;
        let model = guard
            .get_mut(model_id)
            .ok_or_else(|| QuorixError::ResourceNotFound {
                resource_type: "model".to_owned(),
                resource_id: model_id.to_owned(),
                reason: format!("Model [{model_id}] not found"),
            })?;
        if node_ids.is_empty() {
            model.deployed_nodes.clear();
        } else {
            model.deployed_nodes.retain(|n| !node_ids.contains(n));
        }
        model.model_state = if model.deployed_nodes.is_empty() {
            ModelState::Undeployed
        } else {
            ModelState::PartiallyDeployed
        };
        model.last_updated_time = now_millis();
        Ok(removed)
    }

    /// Fetches a model enforcing RBAC access on its owning model group.
    pub fn get_model(&self, ctx: &SecurityContext, model_id: &str) -> QuorixResult<ModelRecord> {
        check_action(ctx, "models/read")?;
        let guard = self.models.read().map_err(|_| QuorixError::Internal {
            reason: "models lock poisoned".to_owned(),
            caused_by: None,
        })?;
        let model = guard
            .get(model_id)
            .ok_or_else(|| QuorixError::ResourceNotFound {
                resource_type: "model".to_owned(),
                resource_id: model_id.to_owned(),
                reason: format!("Model [{model_id}] not found"),
            })?;
        if let Some(ref mg_id) = model.model_group_id {
            let _ = self.get_model_group(ctx, mg_id)?;
        }
        Ok(model.clone())
    }

    /// Searches models visible to `ctx`.
    pub fn search_models(&self, ctx: &SecurityContext) -> QuorixResult<Vec<ModelRecord>> {
        check_action(ctx, "models/search")?;
        let guard = self.models.read().map_err(|_| QuorixError::Internal {
            reason: "models lock poisoned".to_owned(),
            caused_by: None,
        })?;
        let mut out = Vec::new();
        for model in guard.values() {
            let allowed = match model.model_group_id {
                Some(ref mg_id) => self.get_model_group(ctx, mg_id).is_ok(),
                None => true,
            };
            if allowed {
                out.push(model.clone());
            }
        }
        Ok(out)
    }

    /// Deletes a model and its uploaded chunks.
    pub fn delete_model(&self, ctx: &SecurityContext, model_id: &str) -> QuorixResult<()> {
        check_action(ctx, "models/delete")?;
        let _ = self.router.unassign_model(model_id, &[]);
        let mut guard = self.models.write().map_err(|_| QuorixError::Internal {
            reason: "models lock poisoned".to_owned(),
            caused_by: None,
        })?;
        guard
            .remove(model_id)
            .ok_or_else(|| QuorixError::ResourceNotFound {
                resource_type: "model".to_owned(),
                resource_id: model_id.to_owned(),
                reason: format!("Model [{model_id}] not found"),
            })?;
        if let Ok(mut chunks) = self.model_chunks.write() {
            chunks.remove(model_id);
        }
        Ok(())
    }

    /// Executes a prediction request, enforcing RBAC, controller rate limits, and routing to a
    /// healthy `ml`-role node hosting `model_id`.
    pub fn predict_model(
        &self,
        ctx: &SecurityContext,
        model_id: &str,
        payload: &Value,
    ) -> QuorixResult<Value> {
        check_action(ctx, "predict")?;
        let model = self.get_model(ctx, model_id)?;
        if !matches!(
            model.model_state,
            ModelState::Deployed | ModelState::PartiallyDeployed
        ) {
            return Err(QuorixError::IllegalArgument {
                reason: format!("Model [{model_id}] is not deployed"),
            });
        }

        // Enforce per-model controller rate limiters if configured.
        {
            let now = now_millis();
            let mut ctrls = self
                .controllers
                .write()
                .map_err(|_| QuorixError::Internal {
                    reason: "controllers lock poisoned".to_owned(),
                    caused_by: None,
                })?;
            if let Some(ctrl) = ctrls.get_mut(model_id) {
                if let Some(ref mut ml_rl) = ctrl.ml_rate_limiter
                    && !ml_rl.try_acquire(now)
                {
                    return Err(QuorixError::IllegalArgument {
                        reason: format!("Rate limit exceeded for model [{model_id}]"),
                    });
                }
                let user_key = if ctx.principal.username.is_empty() {
                    "default"
                } else {
                    ctx.principal.username.as_str()
                };
                if let Some(user_rl) = ctrl.user_rate_limiter.get_mut(user_key)
                    && !user_rl.try_acquire(now)
                {
                    return Err(QuorixError::IllegalArgument {
                        reason: format!(
                            "User rate limit exceeded for user [{user_key}] on model [{model_id}]"
                        ),
                    });
                }
            }
        }

        let target_node = self.router.select_node_for_model(model_id)?;
        self.router.begin_request(&target_node);
        let transport =
            self.transport
                .read()
                .map(|g| Arc::clone(&g))
                .map_err(|_| QuorixError::Internal {
                    reason: "transport lock poisoned".to_owned(),
                    caused_by: None,
                })?;
        let result = transport.forward_predict(&target_node, model_id, payload);
        self.router.finish_request(&target_node);

        if let Ok(mut guard) = self.models.write()
            && let Some(m) = guard.get_mut(model_id)
        {
            m.predict_count += 1;
        }
        result
    }

    // -------------------------------------------------------------------------
    // Controllers
    // -------------------------------------------------------------------------

    /// Creates or replaces a model controller.
    pub fn upsert_controller(
        &self,
        ctx: &SecurityContext,
        model_id: &str,
        user_rate_limiter: BTreeMap<String, RateLimiterConfig>,
        ml_rate_limiter: Option<RateLimiterConfig>,
    ) -> QuorixResult<ModelController> {
        check_action(ctx, "controllers/create")?;
        let _ = self.get_model(ctx, model_id)?;
        let now = now_millis();
        let ctrl = ModelController {
            model_id: model_id.to_owned(),
            user_rate_limiter,
            ml_rate_limiter,
            created_time: now,
            last_updated_time: now,
        };
        let mut guard = self
            .controllers
            .write()
            .map_err(|_| QuorixError::Internal {
                reason: "controllers lock poisoned".to_owned(),
                caused_by: None,
            })?;
        guard.insert(model_id.to_owned(), ctrl.clone());
        Ok(ctrl)
    }

    /// Retrieves a model controller.
    pub fn get_controller(
        &self,
        ctx: &SecurityContext,
        model_id: &str,
    ) -> QuorixResult<ModelController> {
        check_action(ctx, "controllers/read")?;
        let guard = self.controllers.read().map_err(|_| QuorixError::Internal {
            reason: "controllers lock poisoned".to_owned(),
            caused_by: None,
        })?;
        guard
            .get(model_id)
            .cloned()
            .ok_or_else(|| QuorixError::ResourceNotFound {
                resource_type: "controller".to_owned(),
                resource_id: model_id.to_owned(),
                reason: format!("Controller for model [{model_id}] not found"),
            })
    }

    /// Deletes a model controller.
    pub fn delete_controller(&self, ctx: &SecurityContext, model_id: &str) -> QuorixResult<()> {
        check_action(ctx, "controllers/delete")?;
        let mut guard = self
            .controllers
            .write()
            .map_err(|_| QuorixError::Internal {
                reason: "controllers lock poisoned".to_owned(),
                caused_by: None,
            })?;
        guard
            .remove(model_id)
            .ok_or_else(|| QuorixError::ResourceNotFound {
                resource_type: "controller".to_owned(),
                resource_id: model_id.to_owned(),
                reason: format!("Controller for model [{model_id}] not found"),
            })?;
        Ok(())
    }

    // -------------------------------------------------------------------------
    // Tasks
    // -------------------------------------------------------------------------

    /// Records a task entry in the service task store.
    pub fn record_task(
        &self,
        model_id: Option<String>,
        task_type: &str,
        function_name: &str,
        state: MlTaskState,
        response: Option<Value>,
    ) -> MlTaskRecord {
        let now = now_millis();
        let task = MlTaskRecord {
            task_id: next_id(&self.id_seq, "task"),
            model_id,
            task_type: task_type.to_owned(),
            function_name: function_name.to_owned(),
            state,
            progress: if state == MlTaskState::Completed {
                100.0
            } else {
                0.0
            },
            error: None,
            response,
            create_time: now,
            last_update_time: now,
        };
        if let Ok(mut guard) = self.tasks.write() {
            guard.insert(task.task_id.clone(), task.clone());
        }
        task
    }

    /// Retrieves a task by ID.
    pub fn get_task(&self, ctx: &SecurityContext, task_id: &str) -> QuorixResult<MlTaskRecord> {
        check_action(ctx, "tasks/read")?;
        let guard = self.tasks.read().map_err(|_| QuorixError::Internal {
            reason: "tasks lock poisoned".to_owned(),
            caused_by: None,
        })?;
        guard
            .get(task_id)
            .cloned()
            .ok_or_else(|| QuorixError::ResourceNotFound {
                resource_type: "task".to_owned(),
                resource_id: task_id.to_owned(),
                reason: format!("Task [{task_id}] not found"),
            })
    }

    /// Searches all tracked tasks.
    pub fn search_tasks(&self, ctx: &SecurityContext) -> QuorixResult<Vec<MlTaskRecord>> {
        check_action(ctx, "tasks/search")?;
        let guard = self.tasks.read().map_err(|_| QuorixError::Internal {
            reason: "tasks lock poisoned".to_owned(),
            caused_by: None,
        })?;
        Ok(guard.values().cloned().collect())
    }

    /// Deletes a task by ID.
    pub fn delete_task(&self, ctx: &SecurityContext, task_id: &str) -> QuorixResult<()> {
        check_action(ctx, "tasks/delete")?;
        let mut guard = self.tasks.write().map_err(|_| QuorixError::Internal {
            reason: "tasks lock poisoned".to_owned(),
            caused_by: None,
        })?;
        guard
            .remove(task_id)
            .ok_or_else(|| QuorixError::ResourceNotFound {
                resource_type: "task".to_owned(),
                resource_id: task_id.to_owned(),
                reason: format!("Task [{task_id}] not found"),
            })?;
        Ok(())
    }

    // -------------------------------------------------------------------------
    // Tools & Agents
    // -------------------------------------------------------------------------

    /// Lists all registered built-in tools.
    #[must_use]
    pub fn list_tools(&self) -> &[ToolDescriptor] {
        &self.tools
    }

    /// Registers an agent (`flow`, `conversational`, `conversational_flow`).
    #[allow(clippy::too_many_arguments)]
    pub fn register_agent(
        &self,
        ctx: &SecurityContext,
        name: impl Into<String>,
        agent_type: AgentType,
        description: impl Into<String>,
        tools: Vec<AgentToolSpec>,
        memory: Option<Value>,
        app_type: Option<String>,
    ) -> QuorixResult<AgentRecord> {
        check_action(ctx, "agents/register")?;
        let now = now_millis();
        let record = AgentRecord {
            agent_id: next_id(&self.id_seq, "agent"),
            name: name.into(),
            agent_type,
            description: description.into(),
            tools,
            memory,
            app_type,
            created_time: now,
            last_updated_time: now,
        };
        let mut guard = self.agents.write().map_err(|_| QuorixError::Internal {
            reason: "agents lock poisoned".to_owned(),
            caused_by: None,
        })?;
        guard.insert(record.agent_id.clone(), record.clone());
        Ok(record)
    }

    /// Executes an agent's tool chain deterministically and records memory trace if requested.
    pub fn execute_agent(
        &self,
        ctx: &SecurityContext,
        agent_id: &str,
        parameters: &Value,
        memory_id: Option<&str>,
    ) -> QuorixResult<Value> {
        check_action(ctx, "agents/execute")?;
        let agent = {
            let guard = self.agents.read().map_err(|_| QuorixError::Internal {
                reason: "agents lock poisoned".to_owned(),
                caused_by: None,
            })?;
            guard
                .get(agent_id)
                .cloned()
                .ok_or_else(|| QuorixError::ResourceNotFound {
                    resource_type: "agent".to_owned(),
                    resource_id: agent_id.to_owned(),
                    reason: format!("Agent [{agent_id}] not found"),
                })?
        };

        let mut steps = Vec::with_capacity(agent.tools.len());
        let mut last_output = String::new();
        for (idx, tool) in agent.tools.iter().enumerate() {
            let tool_name = tool.name.as_deref().unwrap_or(&tool.tool_type);
            let output = format!("executed:{tool_name}:step={}", idx + 1);
            last_output.clone_from(&output);
            steps.push(json!({
                "name": tool_name,
                "type": tool.tool_type,
                "dataAsMap": {
                    "response": output
                }
            }));
        }

        let target_memory_id = memory_id.map(str::to_owned).unwrap_or_else(|| {
            self.create_memory_internal("agent-session", &ctx.principal.username)
                .memory_id
        });

        let input_str = parameters
            .get("question")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_owned();
        let message = self.create_message_internal(
            &target_memory_id,
            &input_str,
            &last_output,
            &agent.name,
            parameters.clone(),
        );

        let mut trace_list = Vec::with_capacity(steps.len());
        for (idx, tool) in agent.tools.iter().enumerate() {
            let tool_name = tool.name.as_deref().unwrap_or(&tool.tool_type);
            trace_list.push(TraceRecord {
                trace_id: next_id(&self.id_seq, "trace"),
                message_id: message.message_id.clone(),
                trace_number: (idx + 1) as u64,
                origin: tool_name.to_owned(),
                input: input_str.clone(),
                response: format!("executed:{tool_name}:step={}", idx + 1),
                create_time: now_millis(),
            });
        }
        if let Ok(mut traces) = self.traces.write() {
            traces.insert(message.message_id.clone(), trace_list);
        }

        Ok(json!({
            "inference_results": [{
                "output": steps
            }],
            "memory_id": target_memory_id,
            "message_id": message.message_id
        }))
    }

    // -------------------------------------------------------------------------
    // Memory / Messages / Traces / Memory Containers
    // -------------------------------------------------------------------------

    fn create_memory_internal(&self, name: &str, user: &str) -> MemoryRecord {
        let now = now_millis();
        let rec = MemoryRecord {
            memory_id: next_id(&self.id_seq, "mem"),
            name: name.to_owned(),
            user: user.to_owned(),
            create_time: now,
            updated_time: now,
        };
        if let Ok(mut guard) = self.memories.write() {
            guard.insert(rec.memory_id.clone(), rec.clone());
        }
        rec
    }

    fn create_message_internal(
        &self,
        memory_id: &str,
        input: &str,
        response: &str,
        origin: &str,
        additional_info: Value,
    ) -> MessageRecord {
        let now = now_millis();
        let msg = MessageRecord {
            message_id: next_id(&self.id_seq, "msg"),
            memory_id: memory_id.to_owned(),
            input: input.to_owned(),
            prompt_template: None,
            response: response.to_owned(),
            origin: origin.to_owned(),
            additional_info,
            create_time: now,
            updated_time: now,
        };
        if let Ok(mut guard) = self.messages.write() {
            guard.insert(msg.message_id.clone(), msg.clone());
        }
        msg
    }

    /// Creates a conversation memory.
    pub fn create_memory(&self, ctx: &SecurityContext, name: &str) -> QuorixResult<MemoryRecord> {
        check_action(ctx, "memory/create")?;
        Ok(self.create_memory_internal(name, &ctx.principal.username))
    }

    /// Lists traces attached to a message.
    pub fn get_message_traces(
        &self,
        ctx: &SecurityContext,
        message_id: &str,
    ) -> QuorixResult<Vec<TraceRecord>> {
        check_action(ctx, "memory/read")?;
        let guard = self.traces.read().map_err(|_| QuorixError::Internal {
            reason: "traces lock poisoned".to_owned(),
            caused_by: None,
        })?;
        Ok(guard.get(message_id).cloned().unwrap_or_default())
    }

    /// Creates a memory container (OpenSearch 3.x agentic memory API).
    pub fn create_memory_container(
        &self,
        ctx: &SecurityContext,
        name: &str,
        description: &str,
        configuration: Value,
    ) -> QuorixResult<MemoryContainerRecord> {
        check_action(ctx, "memory_containers/create")?;
        let now = now_millis();
        let rec = MemoryContainerRecord {
            memory_container_id: next_id(&self.id_seq, "mc"),
            name: name.to_owned(),
            description: description.to_owned(),
            configuration,
            created_time: now,
            last_updated_time: now,
        };
        let mut guard = self
            .memory_containers
            .write()
            .map_err(|_| QuorixError::Internal {
                reason: "memory_containers lock poisoned".to_owned(),
                caused_by: None,
            })?;
        guard.insert(rec.memory_container_id.clone(), rec.clone());
        Ok(rec)
    }

    /// Adds an agentic memory entry inside a memory container.
    pub fn add_agentic_memory(
        &self,
        ctx: &SecurityContext,
        memory_container_id: &str,
        memory_type: &str,
        data: Value,
    ) -> QuorixResult<AgenticMemoryEntry> {
        check_action(ctx, "memory_containers/write")?;
        let now = now_millis();
        let entry = AgenticMemoryEntry {
            id: next_id(&self.id_seq, "am"),
            memory_container_id: memory_container_id.to_owned(),
            memory_type: memory_type.to_owned(),
            data,
            created_time: now,
            last_updated_time: now,
        };
        let mut guard = self
            .agentic_memories
            .write()
            .map_err(|_| QuorixError::Internal {
                reason: "agentic_memories lock poisoned".to_owned(),
                caused_by: None,
            })?;
        guard.insert(entry.id.clone(), entry.clone());
        Ok(entry)
    }

    // -------------------------------------------------------------------------
    // Config / Stats
    // -------------------------------------------------------------------------

    /// Stores a configuration entry under `config_id`.
    pub fn set_config(
        &self,
        ctx: &SecurityContext,
        config_id: &str,
        value: Value,
    ) -> QuorixResult<()> {
        check_action(ctx, "config/write")?;
        let mut guard = self.configs.write().map_err(|_| QuorixError::Internal {
            reason: "configs lock poisoned".to_owned(),
            caused_by: None,
        })?;
        guard.insert(config_id.to_owned(), value);
        Ok(())
    }

    /// Fetches a configuration entry under `config_id`.
    pub fn get_config(&self, ctx: &SecurityContext, config_id: &str) -> QuorixResult<Value> {
        check_action(ctx, "config/read")?;
        let guard = self.configs.read().map_err(|_| QuorixError::Internal {
            reason: "configs lock poisoned".to_owned(),
            caused_by: None,
        })?;
        guard
            .get(config_id)
            .cloned()
            .ok_or_else(|| QuorixError::ResourceNotFound {
                resource_type: "config".to_owned(),
                resource_id: config_id.to_owned(),
                reason: format!("ML config [{config_id}] not found"),
            })
    }

    /// Returns a summary JSON snapshot of ML Commons stats across tracked nodes.
    #[must_use]
    pub fn stats_snapshot(&self) -> Value {
        let model_count = self.models.read().map(|g| g.len()).unwrap_or(0);
        let group_count = self.model_groups.read().map(|g| g.len()).unwrap_or(0);
        let connector_count = self.connectors.read().map(|g| g.len()).unwrap_or(0);
        let task_count = self.tasks.read().map(|g| g.len()).unwrap_or(0);
        let agent_count = self.agents.read().map(|g| g.len()).unwrap_or(0);
        let deployed_count = self
            .models
            .read()
            .map(|g| {
                g.values()
                    .filter(|m| {
                        matches!(
                            m.model_state,
                            ModelState::Deployed | ModelState::PartiallyDeployed
                        )
                    })
                    .count()
            })
            .unwrap_or(0);
        let mut nodes_obj = serde_json::Map::new();
        for node in self.router.list_nodes() {
            nodes_obj.insert(
                node.node_id.clone(),
                json!({
                    "ml_model_count": model_count,
                    "ml_deployed_model_count": deployed_count,
                    "ml_connector_count": connector_count,
                    "ml_task_count": task_count,
                    "ml_agent_count": agent_count,
                    "ml_node_completed_requests": node.completed_requests,
                    "ml_node_inflight_requests": node.inflight_requests
                }),
            );
        }
        json!({
            "ml_model_group_count": group_count,
            "ml_model_count": model_count,
            "ml_connector_count": connector_count,
            "ml_task_count": task_count,
            "ml_agent_count": agent_count,
            "nodes": nodes_obj
        })
    }
}

fn default_tools() -> Vec<ToolDescriptor> {
    vec![
        ToolDescriptor {
            name: "ListIndexTool".to_owned(),
            tool_type: "ListIndexTool".to_owned(),
            description: "Lists indices available in the Quorix cluster".to_owned(),
            attributes: json!({ "input_schema": { "type": "object" } }),
        },
        ToolDescriptor {
            name: "IndexMappingTool".to_owned(),
            tool_type: "IndexMappingTool".to_owned(),
            description: "Inspects field mappings for a target index".to_owned(),
            attributes: json!({ "input_schema": { "type": "object", "properties": { "index": { "type": "string" } } } }),
        },
        ToolDescriptor {
            name: "SearchIndexTool".to_owned(),
            tool_type: "SearchIndexTool".to_owned(),
            description: "Executes search queries against a target index".to_owned(),
            attributes: json!({ "input_schema": { "type": "object", "properties": { "index": { "type": "string" }, "query": { "type": "object" } } } }),
        },
        ToolDescriptor {
            name: "MLModelTool".to_owned(),
            tool_type: "MLModelTool".to_owned(),
            description: "Invokes a deployed ML model for prediction".to_owned(),
            attributes: json!({ "input_schema": { "type": "object", "properties": { "model_id": { "type": "string" } } } }),
        },
        ToolDescriptor {
            name: "AgentTool".to_owned(),
            tool_type: "AgentTool".to_owned(),
            description: "Delegates execution to another registered agent".to_owned(),
            attributes: json!({ "input_schema": { "type": "object", "properties": { "agent_id": { "type": "string" } } } }),
        },
    ]
}
