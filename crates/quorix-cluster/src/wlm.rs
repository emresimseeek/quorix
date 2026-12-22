//! Workload Management (WLM): query groups, resiliency modes, and the runtime admission
//! controller for OpenSearch 3.x WLM operations.
//!
//! Strictly 100% safe Rust.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use quorix_common::{QuorixError, QuorixResult};
use serde::{Deserialize, Serialize};

fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
}

/// WLM resiliency mode governing how a query group's resource limits are enforced.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum ResiliencyMode {
    /// Admit requests even when limits are exceeded (soft tracking only).
    #[default]
    Soft,
    /// Immediately reject requests that would exceed CPU/memory limits (`429`).
    Enforced,
    /// Admit all requests while recording/observing limit violations.
    Monitor,
}

impl ResiliencyMode {
    /// Returns the lowercase OpenSearch wire value.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Soft => "soft",
            Self::Enforced => "enforced",
            Self::Monitor => "monitor",
        }
    }

    /// Parses a resiliency mode from its wire representation.
    pub fn parse(raw: &str) -> QuorixResult<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "soft" => Ok(Self::Soft),
            "enforced" => Ok(Self::Enforced),
            "monitor" => Ok(Self::Monitor),
            other => Err(QuorixError::IllegalArgument {
                reason: format!(
                    "invalid resiliency_mode [{other}]; expected one of [soft, enforced, monitor]"
                ),
            }),
        }
    }
}

/// CPU/memory thresholds for a query group.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Default)]
pub struct ResourceLimits {
    /// CPU threshold (fraction of node capacity, e.g. `0.4`).
    #[serde(default)]
    pub cpu: Option<f64>,
    /// Memory threshold (fraction of node capacity, e.g. `0.2`).
    #[serde(default)]
    pub memory: Option<f64>,
}

impl ResourceLimits {
    /// Creates a resource limit pair.
    #[must_use]
    pub const fn new(cpu: Option<f64>, memory: Option<f64>) -> Self {
        Self { cpu, memory }
    }

    fn validate(&self) -> QuorixResult<()> {
        for (name, value) in [("cpu", self.cpu), ("memory", self.memory)] {
            if let Some(v) = value
                && (!v.is_finite() || v < 0.0)
            {
                return Err(QuorixError::IllegalArgument {
                    reason: format!("resource_limits.{name} must be a finite non-negative number"),
                });
            }
        }
        Ok(())
    }
}

/// A WLM query group definition.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QueryGroup {
    /// Query group identifier (`_id` in OpenSearch responses).
    #[serde(rename = "_id")]
    pub _id: String,
    /// Query group name.
    pub name: String,
    /// Resiliency mode.
    pub resiliency_mode: ResiliencyMode,
    /// CPU/memory resource limits.
    #[serde(default)]
    pub resource_limits: ResourceLimits,
    /// Last update timestamp in Unix epoch milliseconds.
    #[serde(default)]
    pub updated_at: u64,
}

impl QueryGroup {
    /// Creates a query group whose `_id` matches its name.
    #[must_use]
    pub fn new(
        name: impl Into<String>,
        resiliency_mode: ResiliencyMode,
        resource_limits: ResourceLimits,
    ) -> Self {
        let name = name.into();
        Self {
            _id: name.clone(),
            name,
            resiliency_mode,
            resource_limits,
            updated_at: now_unix_ms(),
        }
    }

    fn validate(&self) -> QuorixResult<()> {
        if self.name.trim().is_empty() {
            return Err(QuorixError::IllegalArgument {
                reason: "[name] must not be empty".to_owned(),
            });
        }
        if self._id.trim().is_empty() {
            return Err(QuorixError::IllegalArgument {
                reason: "[_id] must not be empty".to_owned(),
            });
        }
        self.resource_limits.validate()
    }
}

/// Active CPU/memory usage snapshot for a query group.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct WlmUsage {
    /// Currently admitted CPU usage.
    pub cpu: f64,
    /// Currently admitted memory usage.
    pub memory: f64,
}

/// Per-query-group statistics tracked by the admission controller.
#[derive(Debug, Clone, PartialEq)]
pub struct QueryGroupStats {
    /// Query group identifier (`_id`).
    pub query_group_id: String,
    /// Query group name.
    pub name: String,
    /// Total requests that completed (guards dropped without cancellation).
    pub total_completions: u64,
    /// Total requests rejected due to quota enforcement.
    pub total_rejections: u64,
    /// Total requests that were cancelled before completion.
    pub total_cancellations: u64,
    /// Current admitted CPU/memory usage.
    pub current_usage: WlmUsage,
}

/// Node-level WLM statistics payload.
#[derive(Debug, Clone, PartialEq)]
pub struct WlmNodeStats {
    /// Node identifier the statistics belong to.
    pub node_id: String,
    /// Per-query-group statistics sorted by query group name.
    pub query_groups: Vec<QueryGroupStats>,
}

/// Coarse rejection reason returned by [`WlmManager::admit_query`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WlmRejection {
    /// Admission would exceed the query group's enforced CPU or memory threshold.
    QuotaExceeded,
    /// The referenced query group does not exist.
    QueryGroupNotFound,
}

impl WlmRejection {
    /// HTTP status emitted for this rejection.
    #[must_use]
    pub const fn status_code(self) -> u16 {
        match self {
            Self::QuotaExceeded => 429,
            Self::QueryGroupNotFound => 404,
        }
    }

    /// OpenSearch error type emitted for this rejection.
    #[must_use]
    pub const fn error_type(self) -> &'static str {
        match self {
            Self::QuotaExceeded => "circuit_breaking_exception",
            Self::QueryGroupNotFound => "resource_not_found_exception",
        }
    }
}

/// Detailed rejection including the failing query group and diagnostic message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WlmRejectionDetail {
    /// Coarse rejection category.
    pub rejection: WlmRejection,
    /// Query group involved in the rejection.
    pub group_name: String,
    /// Human-readable OpenSearch-style reason.
    pub reason: String,
}

impl WlmRejectionDetail {
    fn quota_exceeded(
        group: &str,
        resource: &str,
        current: f64,
        requested: f64,
        limit: f64,
    ) -> Self {
        Self {
            rejection: WlmRejection::QuotaExceeded,
            group_name: group.to_owned(),
            reason: format!(
                "query group [{group}] {resource} quota exceeded: current usage [{current}] + requested [{requested}] exceeds limit [{limit}]"
            ),
        }
    }

    /// Converts this rejection into a `429 circuit_breaking_exception` (or `404` for unknown
    /// query groups) suitable for HTTP error responses.
    #[must_use]
    pub fn into_quorix_error(self) -> QuorixError {
        match self.rejection {
            WlmRejection::QuotaExceeded => QuorixError::CircuitBreaking {
                reason: self.reason,
                bytes_wanted: 0,
                bytes_limit: 0,
                durability: Some("TRANSIENT".to_owned()),
            },
            WlmRejection::QueryGroupNotFound => QuorixError::ResourceNotFound {
                resource_type: "query_group".to_owned(),
                resource_id: self.group_name,
                reason: self.reason,
            },
        }
    }
}

#[derive(Debug)]
struct GroupRuntime {
    group: QueryGroup,
    active_cpu: f64,
    active_memory: f64,
    total_completions: u64,
    total_rejections: u64,
    total_cancellations: u64,
}

impl GroupRuntime {
    fn new(group: QueryGroup) -> Self {
        Self {
            group,
            active_cpu: 0.0,
            active_memory: 0.0,
            total_completions: 0,
            total_rejections: 0,
            total_cancellations: 0,
        }
    }

    fn stats(&self) -> QueryGroupStats {
        QueryGroupStats {
            query_group_id: self.group._id.clone(),
            name: self.group.name.clone(),
            total_completions: self.total_completions,
            total_rejections: self.total_rejections,
            total_cancellations: self.total_cancellations,
            current_usage: WlmUsage {
                cpu: self.active_cpu,
                memory: self.active_memory,
            },
        }
    }
}

#[derive(Debug, Default)]
struct WlmState {
    groups: BTreeMap<String, GroupRuntime>,
}

/// RAII admission guard tracking active CPU/memory usage for one query group.
///
/// Dropping the guard releases its estimated usage and increments `total_completions`.
/// Calling [`WlmQueryGuard::cancel`] releases usage and increments `total_cancellations` instead.
#[derive(Debug)]
#[must_use = "dropping the guard immediately releases its reserved quota"]
pub struct WlmQueryGuard {
    state: Arc<Mutex<WlmState>>,
    group_name: String,
    cpu: f64,
    memory: f64,
    cancelled: bool,
}

impl WlmQueryGuard {
    /// Returns the query group name this guard was admitted under.
    #[must_use]
    pub fn group_name(&self) -> &str {
        &self.group_name
    }

    /// Returns the estimated CPU reservation held by this guard.
    #[must_use]
    pub const fn estimated_cpu(&self) -> f64 {
        self.cpu
    }

    /// Returns the estimated memory reservation held by this guard.
    #[must_use]
    pub const fn estimated_memory(&self) -> f64 {
        self.memory
    }

    /// Marks the guarded query as cancelled and releases its reservation.
    pub fn cancel(mut self) {
        self.cancelled = true;
    }
}

impl Drop for WlmQueryGuard {
    fn drop(&mut self) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(rt) = state.groups.get_mut(&self.group_name) {
            rt.active_cpu = (rt.active_cpu - self.cpu).max(0.0);
            rt.active_memory = (rt.active_memory - self.memory).max(0.0);
            if self.cancelled {
                rt.total_cancellations += 1;
            } else {
                rt.total_completions += 1;
            }
        }
    }
}

/// Thread-safe Workload Management manager implementing query group CRUD and runtime admission
/// control.
#[derive(Debug, Default)]
pub struct WlmManager {
    state: Arc<Mutex<WlmState>>,
}

impl WlmManager {
    /// Creates an empty WLM manager.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, WlmState> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Creates a new query group (`PUT /_wlm/query_group`).
    pub fn create_query_group(&self, mut group: QueryGroup) -> QuorixResult<QueryGroup> {
        group.validate()?;
        if group._id.trim().is_empty() {
            group._id = group.name.clone();
        }
        if group.updated_at == 0 {
            group.updated_at = now_unix_ms();
        }
        let mut state = self.lock();
        if state.groups.contains_key(&group.name) {
            return Err(QuorixError::ResourceAlreadyExists {
                resource_type: "query_group".to_owned(),
                resource_id: group.name.clone(),
                index_uuid: None,
                reason: format!("query group [{}] already exists", group.name),
            });
        }
        let created = group.clone();
        state
            .groups
            .insert(group.name.clone(), GroupRuntime::new(group));
        Ok(created)
    }

    /// Convenience wrapper creating a query group from raw name/mode/limits.
    pub fn create_query_group_from_spec(
        &self,
        name: &str,
        resiliency_mode: ResiliencyMode,
        resource_limits: ResourceLimits,
    ) -> QuorixResult<QueryGroup> {
        self.create_query_group(QueryGroup::new(name, resiliency_mode, resource_limits))
    }

    /// Returns a query group by name (`GET /_wlm/query_group/{name}`).
    pub fn get_query_group(&self, name: &str) -> QuorixResult<QueryGroup> {
        let state = self.lock();
        state
            .groups
            .get(name)
            .map(|rt| rt.group.clone())
            .ok_or_else(|| QuorixError::ResourceNotFound {
                resource_type: "query_group".to_owned(),
                resource_id: name.to_owned(),
                reason: format!("query group [{name}] not found"),
            })
    }

    /// Lists all query groups sorted by name (`GET /_wlm/query_group`).
    #[must_use]
    pub fn list_query_groups(&self) -> Vec<QueryGroup> {
        let state = self.lock();
        state.groups.values().map(|rt| rt.group.clone()).collect()
    }

    /// Updates `resiliency_mode` and/or `resource_limits` for an existing query group
    /// (`PUT /_wlm/query_group/{name}`).
    pub fn update_query_group(
        &self,
        name: &str,
        resiliency_mode: Option<ResiliencyMode>,
        resource_limits: Option<ResourceLimits>,
    ) -> QuorixResult<QueryGroup> {
        if let Some(limits) = resource_limits {
            limits.validate()?;
        }
        let mut state = self.lock();
        let rt = state
            .groups
            .get_mut(name)
            .ok_or_else(|| QuorixError::ResourceNotFound {
                resource_type: "query_group".to_owned(),
                resource_id: name.to_owned(),
                reason: format!("query group [{name}] not found"),
            })?;
        if let Some(mode) = resiliency_mode {
            rt.group.resiliency_mode = mode;
        }
        if let Some(limits) = resource_limits {
            rt.group.resource_limits = limits;
        }
        rt.group.updated_at = now_unix_ms();
        Ok(rt.group.clone())
    }

    /// Deletes a query group (`DELETE /_wlm/query_group/{name}`).
    pub fn delete_query_group(&self, name: &str) -> QuorixResult<QueryGroup> {
        let mut state = self.lock();
        state
            .groups
            .remove(name)
            .map(|rt| rt.group)
            .ok_or_else(|| QuorixError::ResourceNotFound {
                resource_type: "query_group".to_owned(),
                resource_id: name.to_owned(),
                reason: format!("query group [{name}] not found"),
            })
    }

    /// Attempts to admit a query request into `group_name` with estimated CPU/memory usage.
    ///
    /// In [`ResiliencyMode::Enforced`] mode any request that would push active CPU or memory
    /// usage above the group's configured threshold is rejected immediately. Other query groups
    /// are tracked independently and never starved by one saturated group.
    pub fn admit_query(
        &self,
        group_name: &str,
        estimated_cpu: f64,
        estimated_memory: f64,
    ) -> Result<WlmQueryGuard, WlmRejection> {
        self.admit_query_detailed(group_name, estimated_cpu, estimated_memory)
            .map_err(|detail| detail.rejection)
    }

    /// Detailed variant of [`Self::admit_query`] returning the rejection reason text.
    pub fn admit_query_detailed(
        &self,
        group_name: &str,
        estimated_cpu: f64,
        estimated_memory: f64,
    ) -> Result<WlmQueryGuard, WlmRejectionDetail> {
        let cpu = sanitize_estimate(estimated_cpu);
        let memory = sanitize_estimate(estimated_memory);
        let mut state = self.lock();
        let Some(rt) = state.groups.get_mut(group_name) else {
            return Err(WlmRejectionDetail {
                rejection: WlmRejection::QueryGroupNotFound,
                group_name: group_name.to_owned(),
                reason: format!("query group [{group_name}] not found"),
            });
        };

        if rt.group.resiliency_mode == ResiliencyMode::Enforced {
            if let Some(limit) = rt.group.resource_limits.cpu
                && rt.active_cpu + cpu > limit + 1e-12
            {
                rt.total_rejections += 1;
                return Err(WlmRejectionDetail::quota_exceeded(
                    group_name,
                    "cpu",
                    rt.active_cpu,
                    cpu,
                    limit,
                ));
            }
            if let Some(limit) = rt.group.resource_limits.memory
                && rt.active_memory + memory > limit + 1e-12
            {
                rt.total_rejections += 1;
                return Err(WlmRejectionDetail::quota_exceeded(
                    group_name,
                    "memory",
                    rt.active_memory,
                    memory,
                    limit,
                ));
            }
        }

        rt.active_cpu += cpu;
        rt.active_memory += memory;
        Ok(WlmQueryGuard {
            state: Arc::clone(&self.state),
            group_name: group_name.to_owned(),
            cpu,
            memory,
            cancelled: false,
        })
    }

    /// Returns per-query-group statistics (`GET /_wlm/stats`).
    #[must_use]
    pub fn stats(&self) -> Vec<QueryGroupStats> {
        let state = self.lock();
        state.groups.values().map(GroupRuntime::stats).collect()
    }

    /// Alias for [`Self::stats`].
    #[must_use]
    pub fn all_stats(&self) -> Vec<QueryGroupStats> {
        self.stats()
    }

    /// Returns statistics for one query group.
    #[must_use]
    pub fn query_group_stats(&self, name: &str) -> Option<QueryGroupStats> {
        let state = self.lock();
        state.groups.get(name).map(GroupRuntime::stats)
    }

    /// Returns the active usage for one query group.
    #[must_use]
    pub fn query_group_usage(&self, name: &str) -> Option<WlmUsage> {
        self.query_group_stats(name)
            .map(|stats| stats.current_usage)
    }

    /// Returns node-scoped statistics for `GET /_wlm/{node_id}/stats`.
    #[must_use]
    pub fn node_stats(&self, node_id: &str) -> WlmNodeStats {
        WlmNodeStats {
            node_id: node_id.to_owned(),
            query_groups: self.stats(),
        }
    }
}

fn sanitize_estimate(value: f64) -> f64 {
    if value.is_finite() && value > 0.0 {
        value
    } else {
        0.0
    }
}
