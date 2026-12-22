//! Node-local in-memory `_tasks` registry, `_cancel` propagation, and `SecurityContext`
//! filtering (OpenSearch 3.10.1 `tasks` 4 ops parity).
//!
//! Tasks are strictly ephemeral node-local memory records (never persisted to OpenRaft or WAL).
//! Every task is tagged with `(principal_username, tenant, target_indices)` captured from
//! [`SecurityContext`].
//!
//! ## Visibility & Authorization Rules
//!
//! - **Admin callers** (principals holding the `"admin"` or `"all_access"` role) may inspect and
//!   cancel tasks across all principals and tenants.
//! - **Non-admin callers** may ONLY inspect and cancel tasks where BOTH
//!   `task.owner.principal_username == caller.principal.username` AND
//!   `task.owner.tenant == caller.tenant`.
//! - `list_tasks` (`GET /_tasks`) silently omits unauthorized tasks so neither their existence
//!   nor their `?detailed` `description` strings leak across principals or tenants.
//! - `get_task` (`GET /_tasks/{task_id}`) and `cancel_task` (`POST /_tasks/{task_id}/_cancel`)
//!   return [`QuorixError::Forbidden`] when the caller is not authorized to access the task.
//! - `cancel_tasks` (`POST /_tasks/_cancel`) silently skips unauthorized tasks while cancelling
//!   matching authorized tasks and their descendants.
//!
//! ## Cancellation Propagation (`< 50 us`)
//!
//! Every cancellable task owns a [`CancellationToken`]. Calling [`TaskRegistry::cancel_task`] or
//! [`TaskRegistry::cancel_tasks`] immediately invokes [`CancellationToken::cancel`] (a single
//! lock-free `AtomicBool` release store) on the target task and cascades to all descendant tasks
//! linked via `parent_task_id`. When a [`TaskGuard`] is dropped on completion, error, or abort,
//! it immediately deregisters the task and drops any attached [`MemoryReservation`].

use std::collections::{BTreeMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Instant;

use hashbrown::HashMap;
use quorix_common::{
    CancellationToken, MemoryReservation, QuorixError, QuorixResult, SecurityContext, Tenant,
    wildcard_match,
};
use serde::{Deserialize, Serialize};

use crate::snapshot_registry::{ClockFn, system_now_ms};

/// OpenSearch task type for transport/distributed actions.
pub const TASK_TYPE_TRANSPORT: &str = "transport";

/// OpenSearch task type for direct/local actions.
pub const TASK_TYPE_DIRECT: &str = "direct";

/// Canonical OpenSearch action name for search requests.
pub const ACTION_SEARCH: &str = "indices:data/read/search";

/// Canonical OpenSearch action name for bulk write requests.
pub const ACTION_BULK: &str = "indices:data/write/bulk";

/// Role name granting cross-principal and cross-tenant task visibility and cancellation.
pub const ADMIN_ROLE: &str = "admin";

/// OpenSearch Security super-admin role granting cross-principal and cross-tenant access.
pub const ALL_ACCESS_ROLE: &str = "all_access";

/// Formats a node-qualified task identifier as `"{node}:{id}"`.
#[must_use]
pub fn format_task_id(node: &str, id: u64) -> String {
    format!("{node}:{id}")
}

/// Parses a `"{node}:{id}"` task identifier into `(node, numeric_id)`.
pub fn parse_task_id(raw: &str) -> QuorixResult<(&str, u64)> {
    let trimmed = raw.trim();
    let Some((node, id_str)) = trimmed.rsplit_once(':') else {
        return Err(QuorixError::IllegalArgument {
            reason: format!("invalid task id [{raw}]: expected \"node_id:task_id\""),
        });
    };
    if node.is_empty() {
        return Err(QuorixError::IllegalArgument {
            reason: format!("invalid task id [{raw}]: node id must not be empty"),
        });
    }
    let id = id_str
        .parse::<u64>()
        .map_err(|_| QuorixError::IllegalArgument {
            reason: format!("invalid task id [{raw}]: task id must be an unsigned integer"),
        })?;
    Ok((node, id))
}

/// Returns `true` if `sec` carries an administrative role allowed to inspect/cancel all tasks.
#[must_use]
pub fn is_task_admin(sec: &SecurityContext) -> bool {
    sec.principal
        .roles
        .iter()
        .any(|r| r == ADMIN_ROLE || r == ALL_ACCESS_ROLE)
}

/// Security owner and target index tag attached to every registered task.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TaskOwner {
    /// Authenticated username (empty string for anonymous contexts).
    pub principal_username: String,
    /// Multi-tenancy scope.
    pub tenant: Tenant,
    /// Target index names touched by the task.
    pub target_indices: Vec<String>,
}

impl TaskOwner {
    /// Captures principal and tenant from `sec` together with `target_indices`.
    #[must_use]
    pub fn from_security(sec: &SecurityContext, target_indices: Vec<String>) -> Self {
        Self {
            principal_username: sec.principal.username.clone(),
            tenant: sec.tenant.clone(),
            target_indices,
        }
    }

    /// Returns `true` if `sec` is authorized to view this task (and its `?detailed` description).
    #[must_use]
    pub fn can_view(&self, sec: &SecurityContext) -> bool {
        is_task_admin(sec)
            || (self.principal_username == sec.principal.username && self.tenant == sec.tenant)
    }

    /// Returns `true` if `sec` is authorized to cancel this task.
    #[must_use]
    pub fn can_cancel(&self, sec: &SecurityContext) -> bool {
        self.can_view(sec)
    }
}

/// Grouping mode for `GET /_tasks?group_by=...`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TaskGroupBy {
    /// Group tasks under their executing node (`"nodes"` — OpenSearch default).
    #[default]
    Nodes,
    /// Nest child tasks beneath their parent task (`"parents"`).
    Parents,
    /// Return a flat map keyed by `"{node}:{id}"` (`"none"`).
    None,
}

/// Retry counters embedded in [`TaskStatus`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct TaskRetries {
    /// Bulk retry count.
    pub bulk: u64,
    /// Search retry count.
    pub search: u64,
}

/// Typed progress/status payload attached to long-running tasks (zero DOM allocation).
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct TaskStatus {
    /// Total items expected to be processed.
    pub total: u64,
    /// Documents updated so far.
    pub updated: u64,
    /// Documents created so far.
    pub created: u64,
    /// Documents deleted so far.
    pub deleted: u64,
    /// Batches processed so far.
    pub batches: u64,
    /// Version conflicts encountered so far.
    pub version_conflicts: u64,
    /// No-op updates encountered so far.
    pub noops: u64,
    /// Bulk and search retry counts.
    pub retries: TaskRetries,
    /// Total time spent throttled in milliseconds.
    pub throttled_millis: u64,
    /// Configured throttle rate (`-1.0` for unlimited).
    pub requests_per_second: f32,
    /// Remaining throttle sleep in milliseconds.
    pub throttled_until_millis: u64,
    /// Optional human-readable progress summary.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
}

/// OpenSearch 3.10.1 `TaskInfo` JSON DTO.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TaskInfo {
    /// Node identifier running this task.
    pub node: String,
    /// Node-local monotonic numeric task id.
    pub id: u64,
    /// Task type (`"transport"` or `"direct"`).
    #[serde(rename = "type")]
    pub task_type: String,
    /// OpenSearch action name (e.g. `"indices:data/read/search"`).
    pub action: String,
    /// Detailed human-readable task description (only populated when `?detailed=true`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    /// Start timestamp in Unix epoch milliseconds.
    pub start_time_in_millis: u64,
    /// Elapsed runtime in nanoseconds.
    pub running_time_in_nanos: u64,
    /// Whether this task supports cooperative cancellation.
    pub cancellable: bool,
    /// Whether cancellation has been requested for this task.
    pub cancelled: bool,
    /// Optional parent task identifier (`"{node}:{id}"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_task_id: Option<String>,
    /// Request/context headers attached to the task.
    #[serde(default)]
    pub headers: BTreeMap<String, String>,
    /// Optional typed progress payload for long-running tasks.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub status: Option<TaskStatus>,
    /// Child tasks nested here when `group_by = "parents"`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub children: Vec<TaskInfo>,
}

impl TaskInfo {
    /// Returns the canonical `"{node}:{id}"` identifier for this task.
    #[must_use]
    pub fn task_id(&self) -> String {
        format_task_id(&self.node, self.id)
    }
}

/// Per-node grouping container used in `ListTasksResponse` and `CancelTasksResponse`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NodeTasksInfo {
    /// Human-readable node name.
    pub name: String,
    /// Node roles (e.g. `["data", "ingest", "cluster_manager"]`).
    #[serde(default)]
    pub roles: Vec<String>,
    /// Active (or cancelled) tasks keyed by `"{node}:{id}"`.
    pub tasks: BTreeMap<String, TaskInfo>,
}

/// Node-level failure entry inside [`CancelTasksResponse`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TaskNodeFailure {
    /// Node identifier that failed during cancellation.
    pub node_id: String,
    /// Failure description.
    pub reason: String,
}

/// Filter parameters for `GET /_tasks` (`list_tasks`).
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct ListTasksRequest {
    /// Optional list of node ids or wildcard patterns.
    #[serde(default)]
    pub nodes: Vec<String>,
    /// Optional list of action names or wildcard patterns (e.g. `"indices:data/read/*"`).
    #[serde(default)]
    pub actions: Vec<String>,
    /// Optional parent task id (`"{node}:{id}"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_task_id: Option<String>,
    /// When `true`, include task `description` for authorized tasks.
    #[serde(default)]
    pub detailed: bool,
    /// Grouping strategy for the response (`nodes`, `parents`, or `none`).
    #[serde(default)]
    pub group_by: TaskGroupBy,
}

/// Response returned by `GET /_tasks` (`list_tasks`).
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct ListTasksResponse {
    /// Tasks grouped by node (populated when `group_by = "nodes"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nodes: Option<BTreeMap<String, NodeTasksInfo>>,
    /// Flat or parent-nested task map (populated when `group_by = "none"` or `"parents"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tasks: Option<BTreeMap<String, TaskInfo>>,
}

/// Response returned by `GET /_tasks/{task_id}` (`get_task`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GetTaskResponse {
    /// Whether the task has finished executing.
    pub completed: bool,
    /// Task snapshot metadata.
    pub task: TaskInfo,
    /// Optional error message if the task failed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// Filter parameters for `POST /_tasks/_cancel` (`cancel_tasks`).
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct CancelTasksRequest {
    /// Optional list of node ids or wildcard patterns.
    #[serde(default)]
    pub nodes: Vec<String>,
    /// Optional list of action names or wildcard patterns.
    #[serde(default)]
    pub actions: Vec<String>,
    /// Optional parent task id (`"{node}:{id}"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_task_id: Option<String>,
}

/// Response returned by `POST /_tasks/_cancel` and `POST /_tasks/{task_id}/_cancel`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct CancelTasksResponse {
    /// Cancelled tasks grouped by node.
    pub nodes: BTreeMap<String, NodeTasksInfo>,
    /// Any node-level failures encountered during cancellation (empty for node-local ops).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub node_failures: Vec<TaskNodeFailure>,
}

impl CancelTasksResponse {
    /// Returns the total number of tasks cancelled across all nodes in this response.
    #[must_use]
    pub fn cancelled_count(&self) -> usize {
        self.nodes.values().map(|n| n.tasks.len()).sum()
    }
}

/// Registration specification for a new node-local task.
#[derive(Debug, Clone)]
pub struct TaskSpec {
    /// OpenSearch action name (e.g., [`ACTION_SEARCH`], [`ACTION_BULK`]).
    pub action: String,
    /// Task type ([`TASK_TYPE_TRANSPORT`] or [`TASK_TYPE_DIRECT`]).
    pub task_type: String,
    /// Detailed description returned only when `?detailed=true` to authorized callers.
    pub description: String,
    /// Whether this task may be cancelled via `_cancel`.
    pub cancellable: bool,
    /// Optional parent task id (`"{node}:{id}"`).
    pub parent_task_id: Option<String>,
    /// Optional task headers.
    pub headers: BTreeMap<String, String>,
    /// Optional initial typed status payload.
    pub status: Option<TaskStatus>,
    /// Target index names for `SecurityContext` tagging.
    pub target_indices: Vec<String>,
    /// Optional pre-existing cancellation token to link with this task.
    pub cancel_token: Option<CancellationToken>,
}

impl TaskSpec {
    /// Creates a cancellable direct task specification for `action`.
    #[must_use]
    pub fn new(action: impl Into<String>) -> Self {
        Self {
            action: action.into(),
            task_type: TASK_TYPE_DIRECT.to_owned(),
            description: String::new(),
            cancellable: true,
            parent_task_id: None,
            headers: BTreeMap::new(),
            status: None,
            target_indices: Vec::new(),
            cancel_token: None,
        }
    }

    /// Sets the task type (`"transport"` or `"direct"`).
    #[must_use]
    pub fn with_type(mut self, task_type: impl Into<String>) -> Self {
        self.task_type = task_type.into();
        self
    }

    /// Sets the detailed description (gated by `?detailed=true` and `SecurityContext`).
    #[must_use]
    pub fn with_description(mut self, description: impl Into<String>) -> Self {
        self.description = description.into();
        self
    }

    /// Sets whether the task is cancellable.
    #[must_use]
    pub const fn with_cancellable(mut self, cancellable: bool) -> Self {
        self.cancellable = cancellable;
        self
    }

    /// Sets the parent task id (`"{node}:{id}"`).
    #[must_use]
    pub fn with_parent_task_id(mut self, parent_task_id: Option<String>) -> Self {
        self.parent_task_id = parent_task_id;
        self
    }

    /// Inserts a single header entry.
    #[must_use]
    pub fn with_header(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.headers.insert(key.into(), value.into());
        self
    }

    /// Sets the initial typed status payload.
    #[must_use]
    pub fn with_status(mut self, status: TaskStatus) -> Self {
        self.status = Some(status);
        self
    }

    /// Sets the target indices associated with this task.
    #[must_use]
    pub fn with_target_indices(mut self, target_indices: Vec<String>) -> Self {
        self.target_indices = target_indices;
        self
    }

    /// Links an external [`CancellationToken`] so either caller cancellation or `_cancel` aborts.
    #[must_use]
    pub fn with_cancel_token(mut self, token: CancellationToken) -> Self {
        self.cancel_token = Some(token);
        self
    }
}

struct TaskEntry {
    id: u64,
    task_id: String,
    task_type: String,
    action: String,
    description: String,
    start_time_in_millis: u64,
    start_instant: Option<Instant>,
    cancellable: bool,
    cancelled: bool,
    parent_task_id: Option<String>,
    headers: BTreeMap<String, String>,
    status: Option<TaskStatus>,
    owner: TaskOwner,
    cancel_token: CancellationToken,
}

impl TaskEntry {
    fn to_task_info(&self, node_id: &str, detailed: bool) -> TaskInfo {
        let running_time_in_nanos = match self.start_instant {
            Some(start) => start.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64,
            None => 0,
        };
        let cancelled = self.cancelled || self.cancel_token.is_cancelled();
        TaskInfo {
            node: node_id.to_owned(),
            id: self.id,
            task_type: self.task_type.clone(),
            action: self.action.clone(),
            description: detailed.then(|| self.description.clone()),
            start_time_in_millis: self.start_time_in_millis,
            running_time_in_nanos,
            cancellable: self.cancellable,
            cancelled,
            parent_task_id: self.parent_task_id.clone(),
            headers: self.headers.clone(),
            status: self.status.clone(),
            children: Vec::new(),
        }
    }
}

/// RAII handle that automatically deregisters its task and drops any attached
/// [`MemoryReservation`] on completion, error, or unwind.
pub struct TaskGuard {
    registry: Arc<TaskRegistry>,
    task_id: String,
    numeric_id: u64,
    cancel_token: CancellationToken,
    memory_reservation: Option<MemoryReservation>,
}

impl TaskGuard {
    /// Returns the canonical `"{node}:{id}"` identifier of this task.
    #[must_use]
    pub fn task_id(&self) -> &str {
        &self.task_id
    }

    /// Returns the node-local monotonic numeric task id.
    #[must_use]
    pub const fn id(&self) -> u64 {
        self.numeric_id
    }

    /// Returns the cooperative [`CancellationToken`] bound to this task.
    #[must_use]
    pub fn token(&self) -> &CancellationToken {
        &self.cancel_token
    }

    /// Attaches a circuit-breaker [`MemoryReservation`] released immediately when this guard drops.
    pub fn attach_memory_reservation(&mut self, reservation: MemoryReservation) {
        self.memory_reservation = Some(reservation);
    }

    /// Updates the live [`TaskStatus`] payload of this task while it is running.
    pub fn update_status(&self, status: TaskStatus) {
        self.registry.update_status(&self.task_id, status);
    }

    /// Updates the description of this task while it is running.
    pub fn update_description(&self, description: impl Into<String>) {
        self.registry
            .update_description(&self.task_id, description.into());
    }

    /// Explicitly finishes and deregisters the task (identical to dropping the guard).
    pub fn finish(self) {
        drop(self);
    }
}

impl Drop for TaskGuard {
    fn drop(&mut self) {
        // Release circuit-breaker memory immediately before/alongside task deregistration.
        let _ = self.memory_reservation.take();
        self.registry.remove_task(&self.task_id);
    }
}

impl std::fmt::Debug for TaskGuard {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TaskGuard")
            .field("task_id", &self.task_id)
            .field("cancelled", &self.cancel_token.is_cancelled())
            .field("has_memory_reservation", &self.memory_reservation.is_some())
            .finish()
    }
}

/// Thread-safe, node-local in-memory registry of active tasks.
pub struct TaskRegistry {
    node_id: String,
    node_name: String,
    node_roles: Vec<String>,
    clock: ClockFn,
    next_id: AtomicU64,
    tasks: Mutex<HashMap<String, TaskEntry>>,
}

impl std::fmt::Debug for TaskRegistry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let count = self.tasks.lock().map(|g| g.len()).unwrap_or(0);
        f.debug_struct("TaskRegistry")
            .field("node_id", &self.node_id)
            .field("node_name", &self.node_name)
            .field("active_tasks", &count)
            .finish()
    }
}

impl TaskRegistry {
    /// Creates a new node-local task registry using the system wall clock.
    #[must_use]
    pub fn new(
        node_id: impl Into<String>,
        node_name: impl Into<String>,
        roles: Vec<String>,
    ) -> Self {
        Self::with_clock(node_id, node_name, roles, Arc::new(system_now_ms))
    }

    /// Creates a new node-local task registry with an injectable millisecond clock.
    #[must_use]
    pub fn with_clock(
        node_id: impl Into<String>,
        node_name: impl Into<String>,
        roles: Vec<String>,
        clock: ClockFn,
    ) -> Self {
        Self {
            node_id: node_id.into(),
            node_name: node_name.into(),
            node_roles: roles,
            clock,
            next_id: AtomicU64::new(1),
            tasks: Mutex::new(HashMap::new()),
        }
    }

    /// Returns this registry's node id.
    #[must_use]
    pub fn node_id(&self) -> &str {
        &self.node_id
    }

    /// Returns this registry's human-readable node name.
    #[must_use]
    pub fn node_name(&self) -> &str {
        &self.node_name
    }

    /// Returns the number of currently active tasks (ignoring visibility filters).
    #[must_use]
    pub fn active_count(&self) -> usize {
        self.tasks.lock().map(|g| g.len()).unwrap_or(0)
    }

    /// Registers a new active task tagged with `(principal_username, tenant, target_indices)` from
    /// `sec`, returning an RAII [`TaskGuard`] that deregisters the task on drop.
    #[must_use]
    pub fn register(self: &Arc<Self>, spec: TaskSpec, sec: &SecurityContext) -> TaskGuard {
        let numeric_id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let task_id = format_task_id(&self.node_id, numeric_id);
        let start_time_in_millis = (self.clock)();
        let start_instant = current_monotonic_instant();
        let cancel_token = spec.cancel_token.unwrap_or_default();
        let owner = TaskOwner::from_security(sec, spec.target_indices);

        let mut cancelled = cancel_token.is_cancelled();
        if let Ok(mut map) = self.tasks.lock() {
            // If parent is already cancelled, propagate immediately so no child escapes cancel.
            if let Some(ref parent_id) = spec.parent_task_id
                && let Some(parent) = map.get(parent_id)
                && (parent.cancelled || parent.cancel_token.is_cancelled())
            {
                cancel_token.cancel();
                cancelled = true;
            }

            map.insert(
                task_id.clone(),
                TaskEntry {
                    id: numeric_id,
                    task_id: task_id.clone(),
                    task_type: spec.task_type,
                    action: spec.action,
                    description: spec.description,
                    start_time_in_millis,
                    start_instant,
                    cancellable: spec.cancellable,
                    cancelled,
                    parent_task_id: spec.parent_task_id,
                    headers: spec.headers,
                    status: spec.status,
                    owner,
                    cancel_token: cancel_token.clone(),
                },
            );
        }

        TaskGuard {
            registry: Arc::clone(self),
            task_id,
            numeric_id,
            cancel_token,
            memory_reservation: None,
        }
    }

    /// Implements `GET /_tasks` with wildcard filtering, `group_by`, and strict
    /// `SecurityContext` isolation (zero cross-tenant / cross-principal `?detailed` leakage).
    pub fn list_tasks(
        &self,
        req: &ListTasksRequest,
        sec: &SecurityContext,
    ) -> QuorixResult<ListTasksResponse> {
        if !matches_node_filter(&self.node_id, &req.nodes) {
            return Ok(empty_list_response(req.group_by));
        }

        let map = self.lock_tasks()?;
        let mut visible: Vec<TaskInfo> = map
            .values()
            .filter(|entry| entry.owner.can_view(sec))
            .filter(|entry| matches_action_filter(&entry.action, &req.actions))
            .filter(|entry| match req.parent_task_id.as_deref() {
                Some(pid) => entry.parent_task_id.as_deref() == Some(pid),
                None => true,
            })
            .map(|entry| entry.to_task_info(&self.node_id, req.detailed))
            .collect();
        drop(map);

        visible.sort_by_key(|t| t.id);

        match req.group_by {
            TaskGroupBy::Nodes => {
                let mut tasks_map = BTreeMap::new();
                for info in visible {
                    tasks_map.insert(info.task_id(), info);
                }
                let mut nodes = BTreeMap::new();
                if !tasks_map.is_empty() {
                    nodes.insert(
                        self.node_id.clone(),
                        NodeTasksInfo {
                            name: self.node_name.clone(),
                            roles: self.node_roles.clone(),
                            tasks: tasks_map,
                        },
                    );
                }
                Ok(ListTasksResponse {
                    nodes: Some(nodes),
                    tasks: None,
                })
            }
            TaskGroupBy::None => {
                let mut tasks_map = BTreeMap::new();
                for info in visible {
                    tasks_map.insert(info.task_id(), info);
                }
                Ok(ListTasksResponse {
                    nodes: None,
                    tasks: Some(tasks_map),
                })
            }
            TaskGroupBy::Parents => {
                let grouped = group_by_parents(visible);
                Ok(ListTasksResponse {
                    nodes: None,
                    tasks: Some(grouped),
                })
            }
        }
    }

    /// Implements `GET /_tasks/{task_id}` honoring `SecurityContext` visibility.
    pub fn get_task(
        &self,
        task_id: &str,
        detailed: bool,
        sec: &SecurityContext,
    ) -> QuorixResult<GetTaskResponse> {
        let (node, _id) = parse_task_id(task_id)?;
        let map = self.lock_tasks()?;
        if node != self.node_id {
            return Err(QuorixError::ResourceNotFound {
                resource_type: "task".to_owned(),
                resource_id: task_id.to_owned(),
                reason: format!("task [{task_id}] wasn't found"),
            });
        }
        let Some(entry) = map.get(task_id) else {
            return Err(QuorixError::ResourceNotFound {
                resource_type: "task".to_owned(),
                resource_id: task_id.to_owned(),
                reason: format!("task [{task_id}] wasn't found"),
            });
        };
        if !entry.owner.can_view(sec) {
            return Err(QuorixError::Forbidden {
                reason: format!(
                    "principal [{}] in tenant [{:?}] is not authorized to view task [{task_id}]",
                    sec.principal.username, sec.tenant
                ),
            });
        }
        Ok(GetTaskResponse {
            completed: false,
            task: entry.to_task_info(&self.node_id, detailed),
            error: None,
        })
    }

    /// Implements `POST /_tasks/{task_id}/_cancel`, triggering [`CancellationToken::cancel`]
    /// immediately and cascading to all descendant tasks sharing `parent_task_id`.
    pub fn cancel_task(
        &self,
        task_id: &str,
        sec: &SecurityContext,
    ) -> QuorixResult<CancelTasksResponse> {
        let (node, _id) = parse_task_id(task_id)?;
        let mut map = self.lock_tasks()?;
        if node != self.node_id {
            return Err(QuorixError::ResourceNotFound {
                resource_type: "task".to_owned(),
                resource_id: task_id.to_owned(),
                reason: format!("task [{task_id}] wasn't found"),
            });
        }
        let Some(entry) = map.get(task_id) else {
            return Err(QuorixError::ResourceNotFound {
                resource_type: "task".to_owned(),
                resource_id: task_id.to_owned(),
                reason: format!("task [{task_id}] wasn't found"),
            });
        };
        if !entry.owner.can_cancel(sec) {
            return Err(QuorixError::Forbidden {
                reason: format!(
                    "principal [{}] in tenant [{:?}] is not authorized to cancel task [{task_id}]",
                    sec.principal.username, sec.tenant
                ),
            });
        }
        if !entry.cancellable {
            return Err(QuorixError::IllegalArgument {
                reason: format!("Task [{task_id}] is not cancellable"),
            });
        }

        let cancelled_infos =
            cancel_with_descendants(&mut map, &[task_id.to_owned()], &self.node_id, sec);
        Ok(build_cancel_response(
            &self.node_id,
            &self.node_name,
            &self.node_roles,
            cancelled_infos,
        ))
    }

    /// Implements `POST /_tasks/_cancel`, cancelling all authorized cancellable tasks matching
    /// `req` (`nodes`, `actions`, `parent_task_id`) and cascading to their descendants.
    pub fn cancel_tasks(
        &self,
        req: &CancelTasksRequest,
        sec: &SecurityContext,
    ) -> QuorixResult<CancelTasksResponse> {
        if !matches_node_filter(&self.node_id, &req.nodes) {
            return Ok(CancelTasksResponse::default());
        }

        let mut map = self.lock_tasks()?;
        let seed_ids: Vec<String> = map
            .values()
            .filter(|entry| entry.cancellable)
            .filter(|entry| entry.owner.can_cancel(sec))
            .filter(|entry| matches_action_filter(&entry.action, &req.actions))
            .filter(|entry| match req.parent_task_id.as_deref() {
                Some(pid) => entry.parent_task_id.as_deref() == Some(pid),
                None => true,
            })
            .map(|entry| entry.task_id.clone())
            .collect();

        let cancelled_infos = cancel_with_descendants(&mut map, &seed_ids, &self.node_id, sec);
        Ok(build_cancel_response(
            &self.node_id,
            &self.node_name,
            &self.node_roles,
            cancelled_infos,
        ))
    }

    fn update_status(&self, task_id: &str, status: TaskStatus) {
        if let Ok(mut map) = self.tasks.lock()
            && let Some(entry) = map.get_mut(task_id)
        {
            entry.status = Some(status);
        }
    }

    fn update_description(&self, task_id: &str, description: String) {
        if let Ok(mut map) = self.tasks.lock()
            && let Some(entry) = map.get_mut(task_id)
        {
            entry.description = description;
        }
    }

    fn remove_task(&self, task_id: &str) {
        if let Ok(mut map) = self.tasks.lock() {
            map.remove(task_id);
        }
    }

    fn lock_tasks(&self) -> QuorixResult<MutexGuard<'_, HashMap<String, TaskEntry>>> {
        self.tasks.lock().map_err(|_| QuorixError::Internal {
            reason: "TaskRegistry mutex poisoned".to_owned(),
            caused_by: None,
        })
    }
}

fn cancel_with_descendants(
    map: &mut HashMap<String, TaskEntry>,
    seed_ids: &[String],
    node_id: &str,
    sec: &SecurityContext,
) -> Vec<TaskInfo> {
    // Build parent -> children adjacency snapshot only when needed for cascade.
    let mut children_by_parent: HashMap<String, Vec<String>> = HashMap::new();
    for entry in map.values() {
        if let Some(ref pid) = entry.parent_task_id {
            children_by_parent
                .entry(pid.clone())
                .or_default()
                .push(entry.task_id.clone());
        }
    }

    let mut queue: VecDeque<String> = seed_ids.iter().cloned().collect();
    let mut visited: HashSet<String> = seed_ids.iter().cloned().collect();
    let mut cancelled_infos: Vec<TaskInfo> = Vec::new();

    while let Some(tid) = queue.pop_front() {
        if let Some(entry) = map.get_mut(&tid)
            && entry.cancellable
            && entry.owner.can_cancel(sec)
        {
            entry.cancelled = true;
            entry.cancel_token.cancel();
            cancelled_infos.push(entry.to_task_info(node_id, true));
        }

        if let Some(children) = children_by_parent.get(&tid) {
            for child_id in children {
                if visited.insert(child_id.clone()) {
                    queue.push_back(child_id.clone());
                }
            }
        }
    }

    cancelled_infos.sort_by_key(|t| t.id);
    cancelled_infos
}

fn build_cancel_response(
    node_id: &str,
    node_name: &str,
    node_roles: &[String],
    cancelled_infos: Vec<TaskInfo>,
) -> CancelTasksResponse {
    let mut nodes = BTreeMap::new();
    if !cancelled_infos.is_empty() {
        let mut tasks_map = BTreeMap::new();
        for info in cancelled_infos {
            tasks_map.insert(info.task_id(), info);
        }
        nodes.insert(
            node_id.to_owned(),
            NodeTasksInfo {
                name: node_name.to_owned(),
                roles: node_roles.to_vec(),
                tasks: tasks_map,
            },
        );
    }
    CancelTasksResponse {
        nodes,
        node_failures: Vec::new(),
    }
}

fn group_by_parents(visible: Vec<TaskInfo>) -> BTreeMap<String, TaskInfo> {
    let visible_ids: HashSet<String> = visible.iter().map(TaskInfo::task_id).collect();
    let mut by_id: BTreeMap<String, TaskInfo> = BTreeMap::new();
    let mut child_order: Vec<(String, String)> = Vec::new();

    for info in visible {
        let tid = info.task_id();
        if let Some(ref pid) = info.parent_task_id
            && visible_ids.contains(pid)
            && pid != &tid
        {
            child_order.push((pid.clone(), tid.clone()));
        }
        by_id.insert(tid, info);
    }

    // Attach deepest children first so multi-level hierarchies nest cleanly.
    let mut children_map: BTreeMap<String, Vec<TaskInfo>> = BTreeMap::new();
    let mut child_ids: HashSet<String> = HashSet::new();
    for (pid, cid) in &child_order {
        child_ids.insert(cid.clone());
        if let Some(child) = by_id.get(cid).cloned() {
            children_map.entry(pid.clone()).or_default().push(child);
        }
    }

    // Build nested trees iteratively via recursive helper on owned map.
    fn attach_children(node: &mut TaskInfo, children_map: &BTreeMap<String, Vec<TaskInfo>>) {
        let tid = node.task_id();
        if let Some(children) = children_map.get(&tid) {
            let mut nested = children.clone();
            for child in &mut nested {
                attach_children(child, children_map);
            }
            node.children = nested;
        }
    }

    let mut roots = BTreeMap::new();
    for (tid, mut info) in by_id {
        if !child_ids.contains(&tid) {
            attach_children(&mut info, &children_map);
            roots.insert(tid, info);
        }
    }
    roots
}

fn empty_list_response(group_by: TaskGroupBy) -> ListTasksResponse {
    match group_by {
        TaskGroupBy::Nodes => ListTasksResponse {
            nodes: Some(BTreeMap::new()),
            tasks: None,
        },
        TaskGroupBy::Parents | TaskGroupBy::None => ListTasksResponse {
            nodes: None,
            tasks: Some(BTreeMap::new()),
        },
    }
}

fn matches_node_filter(node_id: &str, patterns: &[String]) -> bool {
    if patterns.is_empty() {
        return true;
    }
    patterns
        .iter()
        .any(|p| p == "_local" || p == "_all" || wildcard_match(p, node_id))
}

fn matches_action_filter(action: &str, patterns: &[String]) -> bool {
    if patterns.is_empty() {
        return true;
    }
    patterns.iter().any(|p| wildcard_match(p, action))
}

#[inline]
fn current_monotonic_instant() -> Option<Instant> {
    #[cfg(miri)]
    {
        None
    }
    #[cfg(not(miri))]
    {
        Some(Instant::now())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use quorix_common::Principal;

    fn fixed_clock(ms: u64) -> ClockFn {
        Arc::new(move || ms)
    }

    fn user_sec(name: &str, tenant: Tenant, roles: Vec<&str>) -> SecurityContext {
        SecurityContext::new(
            Principal::new(name).with_roles(roles.into_iter().map(str::to_owned).collect()),
            tenant,
            1,
        )
    }

    #[test]
    fn task_id_format_and_parse() {
        assert_eq!(format_task_id("node-1", 42), "node-1:42");
        assert_eq!(parse_task_id("node-1:42").unwrap(), ("node-1", 42));
        assert!(parse_task_id("no-colon").is_err());
        assert!(parse_task_id(":42").is_err());
        assert!(parse_task_id("node-1:abc").is_err());
    }

    #[test]
    fn raii_drop_deregisters_and_preserves_monotonic_ids() {
        let reg = Arc::new(TaskRegistry::with_clock(
            "n1",
            "node-one",
            vec!["data".to_owned()],
            fixed_clock(1_700_000_000_000),
        ));
        let sec = user_sec("alice", Tenant::Global, vec![]);
        assert_eq!(reg.active_count(), 0);

        let g1 = reg.register(TaskSpec::new(ACTION_SEARCH).with_description("q1"), &sec);
        assert_eq!(g1.task_id(), "n1:1");
        assert_eq!(reg.active_count(), 1);
        drop(g1);
        assert_eq!(reg.active_count(), 0);

        let g2 = reg.register(TaskSpec::new(ACTION_BULK), &sec);
        assert_eq!(g2.task_id(), "n1:2");
        assert_eq!(reg.active_count(), 1);
        g2.finish();
        assert_eq!(reg.active_count(), 0);
    }

    #[test]
    fn detailed_description_gated_by_flag_and_security_context() {
        let reg = Arc::new(TaskRegistry::with_clock(
            "n1",
            "node-one",
            vec!["data".to_owned()],
            fixed_clock(1_000),
        ));
        let alice = user_sec("alice", Tenant::Custom("t1".to_owned()), vec![]);
        let bob = user_sec("bob", Tenant::Custom("t1".to_owned()), vec![]);
        let admin = user_sec("root", Tenant::Global, vec!["admin"]);

        let _g = reg.register(
            TaskSpec::new(ACTION_SEARCH)
                .with_description("secret query password=123")
                .with_target_indices(vec!["logs".to_owned()]),
            &alice,
        );

        let brief = reg
            .list_tasks(
                &ListTasksRequest {
                    detailed: false,
                    group_by: TaskGroupBy::None,
                    ..Default::default()
                },
                &alice,
            )
            .unwrap();
        let t = brief.tasks.unwrap();
        assert_eq!(t["n1:1"].description, None);

        let detailed_bob = reg
            .list_tasks(
                &ListTasksRequest {
                    detailed: true,
                    group_by: TaskGroupBy::None,
                    ..Default::default()
                },
                &bob,
            )
            .unwrap();
        assert!(detailed_bob.tasks.unwrap().is_empty());

        let detailed_admin = reg
            .list_tasks(
                &ListTasksRequest {
                    detailed: true,
                    group_by: TaskGroupBy::None,
                    ..Default::default()
                },
                &admin,
            )
            .unwrap();
        assert_eq!(
            detailed_admin.tasks.unwrap()["n1:1"].description.as_deref(),
            Some("secret query password=123")
        );
    }

    #[test]
    fn parent_cancel_cascades_to_grandchild_and_late_child() {
        let reg = Arc::new(TaskRegistry::with_clock(
            "n1",
            "node-one",
            vec!["data".to_owned()],
            fixed_clock(2_000),
        ));
        let sec = user_sec("alice", Tenant::Global, vec![]);
        let root = reg.register(TaskSpec::new(ACTION_SEARCH), &sec);
        let child = reg.register(
            TaskSpec::new("indices:data/read/search[phase/query]")
                .with_parent_task_id(Some(root.task_id().to_owned())),
            &sec,
        );
        let grandchild = reg.register(
            TaskSpec::new("indices:data/read/search[phase/fetch/id]")
                .with_parent_task_id(Some(child.task_id().to_owned())),
            &sec,
        );

        let res = reg.cancel_task(root.task_id(), &sec).unwrap();
        assert_eq!(res.cancelled_count(), 3);
        assert!(root.token().is_cancelled());
        assert!(child.token().is_cancelled());
        assert!(grandchild.token().is_cancelled());

        // Child registered after parent is already cancelled immediately receives cancellation.
        let late_child = reg.register(
            TaskSpec::new("indices:data/read/search[late]")
                .with_parent_task_id(Some(root.task_id().to_owned())),
            &sec,
        );
        assert!(late_child.token().is_cancelled());
    }
}
