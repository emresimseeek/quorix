//! Snapshot Management (SM) engine covering all 8 `/_plugins/_sm/policies*` REST operations
//! with CAS-fenced automated creation and retention deletion.
//!
//! Uses [`JobLockStore::try_acquire_slot`] so split-brain nodes presenting stale epochs or
//! racing on the same `(job_id, slot_ms)` can never create duplicate scheduled snapshots.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`).

#![deny(unsafe_code)]

use std::collections::BTreeMap;
use std::fmt;
use std::sync::{Arc, RwLock};

use quorix_common::{NodeId, QuorixClock, SystemClock};

use crate::router::{PluginRequest, PluginResponse};
use crate::scheduler::{FenceRejected, InMemoryJobLockStore, JobLockStore};
use crate::snapshot::engine::{
    CreateSnapshotRequest, SnapshotClusterBackend, SnapshotEngine, SnapshotError,
};
use crate::snapshot::json::{SnapJson, escape_json, parse_duration_ms, parse_snap_json};

/// Exact 8 OpenSearch Snapshot Management (`sm`) REST operations matching `routes_table.rs`.
pub const SM_API_OPERATIONS: &[(&str, &str)] = &[
    ("GET", "/_plugins/_sm/policies"),
    ("GET", "/_plugins/_sm/policies/{policy_name}"),
    ("POST", "/_plugins/_sm/policies/{policy_name}"),
    ("PUT", "/_plugins/_sm/policies/{policy_name}"),
    ("DELETE", "/_plugins/_sm/policies/{policy_name}"),
    ("GET", "/_plugins/_sm/policies/{policy_name}/_explain"),
    ("POST", "/_plugins/_sm/policies/{policy_name}/_start"),
    ("POST", "/_plugins/_sm/policies/{policy_name}/_stop"),
];

/// Returns the deterministic scheduler job id used for SM creation CAS fencing.
#[must_use]
pub fn sm_job_id(policy_name: &str) -> String {
    format!("sm-create:{policy_name}")
}

/// Retention deletion rules attached to an [`SmPolicy`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct SmDeletionPolicy {
    /// Maximum age in milliseconds before a snapshot becomes eligible for deletion.
    pub max_age_ms: Option<u64>,
    /// Maximum number of snapshots retained (oldest beyond this are deleted).
    pub max_count: Option<usize>,
    /// Minimum number of snapshots always preserved regardless of `max_age` or `max_count`.
    pub min_count: Option<usize>,
}

/// Snapshot Management policy definition.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SmPolicy {
    /// Policy name / ID.
    pub name: String,
    /// Human-readable description.
    pub description: String,
    /// Target repository name.
    pub repository: String,
    /// Prefix for generated snapshot names.
    pub snapshot_prefix: String,
    /// Index patterns included in created snapshots.
    pub indices: Vec<String>,
    /// Whether the policy is currently enabled/running.
    pub enabled: bool,
    /// Minimum interval between scheduled snapshot creations in milliseconds (default 1h).
    pub interval_ms: u64,
    /// Retention deletion policy.
    pub deletion: SmDeletionPolicy,
    /// Monotonic sequence number for optimistic concurrency.
    pub seq_no: u64,
    /// Primary term for optimistic concurrency.
    pub primary_term: u64,
    /// Last modification timestamp in Unix epoch ms.
    pub last_updated_time_ms: u64,
}

impl SmPolicy {
    /// Parses an SM policy definition from an OpenSearch REST JSON body.
    ///
    /// # Errors
    ///
    /// Returns a validation error message if required fields are missing or invalid.
    pub fn from_json(name: &str, body: &[u8], now_ms: u64) -> Result<Self, String> {
        if name.trim().is_empty() {
            return Err("policy_name must not be empty".to_owned());
        }
        let val = parse_snap_json(body)?;
        let description = val
            .get("description")
            .and_then(SnapJson::as_str)
            .unwrap_or_default()
            .to_owned();
        let enabled = val
            .get("enabled")
            .and_then(SnapJson::as_bool)
            .unwrap_or(true);
        let snap_cfg = val.get("snapshot_config");
        let repository = snap_cfg
            .and_then(|c| c.get("repository"))
            .and_then(SnapJson::as_str)
            .ok_or_else(|| "snapshot_config.repository is required".to_owned())?
            .to_owned();
        let snapshot_prefix = snap_cfg
            .and_then(|c| c.get("date_format_prefix"))
            .and_then(SnapJson::as_str)
            .unwrap_or(name)
            .to_owned();
        let indices = match snap_cfg.and_then(|c| c.get("indices")) {
            Some(SnapJson::String(s)) => s
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
                .collect(),
            Some(SnapJson::Array(arr)) => arr
                .iter()
                .filter_map(SnapJson::as_str)
                .map(str::to_owned)
                .collect(),
            _ => Vec::new(),
        };

        let interval_ms = val
            .get("creation")
            .and_then(|c| c.get("schedule"))
            .and_then(|s| s.get("interval").or_else(|| s.get("every")))
            .and_then(SnapJson::as_str)
            .and_then(parse_duration_ms)
            .unwrap_or(3_600_000);

        let del_cond = val.get("deletion").and_then(|d| d.get("condition"));
        let max_age_ms = del_cond
            .and_then(|c| c.get("max_age"))
            .and_then(SnapJson::as_str)
            .and_then(parse_duration_ms);
        let max_count = del_cond
            .and_then(|c| c.get("max_count"))
            .and_then(SnapJson::as_u64)
            .map(|n| n as usize);
        let min_count = del_cond
            .and_then(|c| c.get("min_count"))
            .and_then(SnapJson::as_u64)
            .map(|n| n as usize);

        Ok(Self {
            name: name.to_owned(),
            description,
            repository,
            snapshot_prefix,
            indices,
            enabled,
            interval_ms: interval_ms.max(1),
            deletion: SmDeletionPolicy {
                max_age_ms,
                max_count,
                min_count,
            },
            seq_no: 0,
            primary_term: 1,
            last_updated_time_ms: now_ms,
        })
    }

    /// Serializes this policy into the OpenSearch `GET /_plugins/_sm/policies/{name}` shape.
    #[must_use]
    pub fn to_json(&self) -> String {
        let mut out = String::new();
        out.push_str("{\"_id\":\"");
        out.push_str(&escape_json(&self.name));
        out.push_str("\",\"_seq_no\":");
        out.push_str(&self.seq_no.to_string());
        out.push_str(",\"_primary_term\":");
        out.push_str(&self.primary_term.to_string());
        out.push_str(",\"sm_policy\":{\"name\":\"");
        out.push_str(&escape_json(&self.name));
        out.push_str("\",\"description\":\"");
        out.push_str(&escape_json(&self.description));
        out.push_str("\",\"enabled\":");
        out.push_str(if self.enabled { "true" } else { "false" });
        out.push_str(",\"last_updated_time\":");
        out.push_str(&self.last_updated_time_ms.to_string());
        out.push_str(",\"snapshot_config\":{\"repository\":\"");
        out.push_str(&escape_json(&self.repository));
        out.push_str("\",\"date_format_prefix\":\"");
        out.push_str(&escape_json(&self.snapshot_prefix));
        out.push_str("\",\"indices\":[");
        for (i, idx) in self.indices.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push('"');
            out.push_str(&escape_json(idx));
            out.push('"');
        }
        out.push_str("]},\"creation\":{\"interval_ms\":");
        out.push_str(&self.interval_ms.to_string());
        out.push_str("},\"deletion\":{\"condition\":{");
        let mut first = true;
        if let Some(max_age) = self.deletion.max_age_ms {
            out.push_str("\"max_age_ms\":");
            out.push_str(&max_age.to_string());
            first = false;
        }
        if let Some(max_count) = self.deletion.max_count {
            if !first {
                out.push(',');
            }
            out.push_str("\"max_count\":");
            out.push_str(&max_count.to_string());
            first = false;
        }
        if let Some(min_count) = self.deletion.min_count {
            if !first {
                out.push(',');
            }
            out.push_str("\"min_count\":");
            out.push_str(&min_count.to_string());
        }
        out.push_str("}}}}");
        out
    }
}

/// Explain metadata returned by `GET /_plugins/_sm/policies/{policy_name}/_explain`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SmExplainEntry {
    /// Policy name.
    pub name: String,
    /// Whether the policy is currently enabled.
    pub enabled: bool,
    /// Creation workflow state (`CREATED`, `STOPPED`, `FAILED`).
    pub creation_status: String,
    /// Deletion workflow state (`IDLE`, `DELETED`, `STOPPED`).
    pub deletion_status: String,
    /// Name of the most recently created snapshot, if any.
    pub latest_snapshot: Option<String>,
    /// Total snapshots created by this policy.
    pub created_count: usize,
    /// Total snapshots deleted by this policy's retention rules.
    pub deleted_count: usize,
    /// Number of CAS slot rejections (split-brain duplicates prevented).
    pub fence_rejections: usize,
}

impl SmExplainEntry {
    /// Serializes this explain entry into OpenSearch JSON format.
    #[must_use]
    pub fn to_json(&self) -> String {
        let mut out = String::new();
        out.push_str("{\"policies\":[{\"name\":\"");
        out.push_str(&escape_json(&self.name));
        out.push_str("\",\"enabled\":");
        out.push_str(if self.enabled { "true" } else { "false" });
        out.push_str(",\"creation\":{\"current_state\":\"");
        out.push_str(&escape_json(&self.creation_status));
        out.push_str("\",\"latest_execution\":{\"status\":\"");
        out.push_str(&escape_json(&self.creation_status));
        out.push_str("\",\"created_count\":");
        out.push_str(&self.created_count.to_string());
        if let Some(latest) = &self.latest_snapshot {
            out.push_str(",\"snapshot\":\"");
            out.push_str(&escape_json(latest));
            out.push('"');
        }
        out.push_str("}},\"deletion\":{\"current_state\":\"");
        out.push_str(&escape_json(&self.deletion_status));
        out.push_str("\",\"deleted_count\":");
        out.push_str(&self.deleted_count.to_string());
        out.push_str("},\"fence_rejections\":");
        out.push_str(&self.fence_rejections.to_string());
        out.push_str("}]}");
        out
    }
}

/// Summary returned by [`SmEngine::tick_policy`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct SmTickReport {
    /// Name of the snapshot created during this tick, if any.
    pub created_snapshot: Option<String>,
    /// Names of snapshots deleted by retention during this tick.
    pub deleted_snapshots: Vec<String>,
    /// Whether the tick was fenced out by [`JobLockStore::try_acquire_slot`].
    pub fenced_out: bool,
}

struct ManagedSmRecord {
    policy: SmPolicy,
    /// Ordered `(snapshot_name, created_at_ms)` created by this policy.
    history: Vec<(String, u64)>,
    deleted_count: usize,
    fence_rejections: usize,
    last_creation_status: String,
    last_deletion_status: String,
}

/// Errors returned by [`SmEngine`] operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SmError {
    /// Policy not found (`404`).
    NotFound(String),
    /// Policy already exists (`409`).
    AlreadyExists(String),
    /// Invalid policy payload (`400`).
    Invalid(String),
    /// Underlying snapshot engine error.
    Snapshot(SnapshotError),
}

impl SmError {
    /// Maps this error to an HTTP status code.
    #[must_use]
    pub const fn status_code(&self) -> u16 {
        match self {
            Self::NotFound(_) => 404,
            Self::AlreadyExists(_) => 409,
            Self::Invalid(_) => 400,
            Self::Snapshot(e) => e.status_code(),
        }
    }

    /// Maps this error to an OpenSearch error type string.
    #[must_use]
    pub const fn error_type(&self) -> &'static str {
        match self {
            Self::NotFound(_) => "resource_not_found_exception",
            Self::AlreadyExists(_) => "resource_already_exists_exception",
            Self::Invalid(_) => "illegal_argument_exception",
            Self::Snapshot(e) => e.error_type(),
        }
    }
}

impl fmt::Display for SmError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotFound(name) => write!(f, "Snapshot management policy [{name}] not found"),
            Self::AlreadyExists(name) => {
                write!(f, "Snapshot management policy [{name}] already exists")
            }
            Self::Invalid(msg) => f.write_str(msg),
            Self::Snapshot(e) => fmt::Display::fmt(e, f),
        }
    }
}

impl std::error::Error for SmError {}

impl From<SnapshotError> for SmError {
    fn from(err: SnapshotError) -> Self {
        Self::Snapshot(err)
    }
}

/// Thread-safe Snapshot Management engine coordinating automated snapshots and retention
/// with CAS-fenced job locks.
pub struct SmEngine {
    clock: Arc<dyn QuorixClock>,
    lock_store: Arc<dyn JobLockStore>,
    node_id: NodeId,
    policies: RwLock<BTreeMap<String, ManagedSmRecord>>,
}

impl fmt::Debug for SmEngine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let count = self
            .policies
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len();
        f.debug_struct("SmEngine")
            .field("node_id", &self.node_id)
            .field("policies", &count)
            .finish()
    }
}

impl Default for SmEngine {
    fn default() -> Self {
        let clock: Arc<dyn QuorixClock> = Arc::new(SystemClock::new());
        let locks: Arc<dyn JobLockStore> = Arc::new(InMemoryJobLockStore::new(Arc::clone(&clock)));
        let node_id =
            NodeId::new("quorix-node-1").unwrap_or_else(|_| unreachable!("static valid node id"));
        Self::new(clock, locks, node_id)
    }
}

impl SmEngine {
    /// Creates a new [`SmEngine`].
    #[must_use]
    pub fn new(
        clock: Arc<dyn QuorixClock>,
        lock_store: Arc<dyn JobLockStore>,
        node_id: NodeId,
    ) -> Self {
        Self {
            clock,
            lock_store,
            node_id,
            policies: RwLock::new(BTreeMap::new()),
        }
    }

    /// Creates a new SM policy (`POST /_plugins/_sm/policies/{policy_name}`).
    ///
    /// # Errors
    ///
    /// Returns [`SmError::AlreadyExists`] if a policy with the same name exists.
    pub fn create_policy(&self, policy: SmPolicy) -> Result<SmPolicy, SmError> {
        let mut guard = self
            .policies
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard.contains_key(&policy.name) {
            return Err(SmError::AlreadyExists(policy.name));
        }
        let status = if policy.enabled { "IDLE" } else { "STOPPED" };
        let stored = policy.clone();
        guard.insert(
            policy.name.clone(),
            ManagedSmRecord {
                policy,
                history: Vec::new(),
                deleted_count: 0,
                fence_rejections: 0,
                last_creation_status: status.to_owned(),
                last_deletion_status: status.to_owned(),
            },
        );
        Ok(stored)
    }

    /// Updates an existing SM policy (`PUT /_plugins/_sm/policies/{policy_name}`), or creates it
    /// if absent.
    pub fn put_policy(&self, mut policy: SmPolicy) -> SmPolicy {
        let mut guard = self
            .policies
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let status = if policy.enabled { "IDLE" } else { "STOPPED" };
        if let Some(existing) = guard.get_mut(&policy.name) {
            policy.seq_no = existing.policy.seq_no.saturating_add(1);
            policy.primary_term = existing.policy.primary_term;
            existing.policy = policy.clone();
            existing.last_creation_status = status.to_owned();
            existing.last_deletion_status = status.to_owned();
            return policy;
        }
        let stored = policy.clone();
        guard.insert(
            policy.name.clone(),
            ManagedSmRecord {
                policy,
                history: Vec::new(),
                deleted_count: 0,
                fence_rejections: 0,
                last_creation_status: status.to_owned(),
                last_deletion_status: status.to_owned(),
            },
        );
        stored
    }

    /// Retrieves a single policy by name.
    ///
    /// # Errors
    ///
    /// Returns [`SmError::NotFound`] if not present.
    pub fn get_policy(&self, name: &str) -> Result<SmPolicy, SmError> {
        self.policies
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(name)
            .map(|r| r.policy.clone())
            .ok_or_else(|| SmError::NotFound(name.to_owned()))
    }

    /// Lists all registered SM policies sorted by name.
    #[must_use]
    pub fn list_policies(&self) -> Vec<SmPolicy> {
        self.policies
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .values()
            .map(|r| r.policy.clone())
            .collect()
    }

    /// Deletes a policy by name.
    ///
    /// # Errors
    ///
    /// Returns [`SmError::NotFound`] if not present.
    pub fn delete_policy(&self, name: &str) -> Result<(), SmError> {
        self.policies
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(name)
            .map(|_| ())
            .ok_or_else(|| SmError::NotFound(name.to_owned()))
    }

    /// Enables a policy (`POST /_plugins/_sm/policies/{policy_name}/_start`).
    ///
    /// # Errors
    ///
    /// Returns [`SmError::NotFound`] if not present.
    pub fn start_policy(&self, name: &str) -> Result<SmPolicy, SmError> {
        let mut guard = self
            .policies
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let rec = guard
            .get_mut(name)
            .ok_or_else(|| SmError::NotFound(name.to_owned()))?;
        rec.policy.enabled = true;
        rec.policy.seq_no = rec.policy.seq_no.saturating_add(1);
        rec.policy.last_updated_time_ms = self.clock.now_unix_ms();
        rec.last_creation_status = "IDLE".to_owned();
        rec.last_deletion_status = "IDLE".to_owned();
        Ok(rec.policy.clone())
    }

    /// Stops a policy (`POST /_plugins/_sm/policies/{policy_name}/_stop`).
    ///
    /// # Errors
    ///
    /// Returns [`SmError::NotFound`] if not present.
    pub fn stop_policy(&self, name: &str) -> Result<SmPolicy, SmError> {
        let mut guard = self
            .policies
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let rec = guard
            .get_mut(name)
            .ok_or_else(|| SmError::NotFound(name.to_owned()))?;
        rec.policy.enabled = false;
        rec.policy.seq_no = rec.policy.seq_no.saturating_add(1);
        rec.policy.last_updated_time_ms = self.clock.now_unix_ms();
        rec.last_creation_status = "STOPPED".to_owned();
        rec.last_deletion_status = "STOPPED".to_owned();
        Ok(rec.policy.clone())
    }

    /// Returns explain diagnostics for a policy (`GET /_plugins/_sm/policies/{policy_name}/_explain`).
    ///
    /// # Errors
    ///
    /// Returns [`SmError::NotFound`] if not present.
    pub fn explain_policy(&self, name: &str) -> Result<SmExplainEntry, SmError> {
        let guard = self
            .policies
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let rec = guard
            .get(name)
            .ok_or_else(|| SmError::NotFound(name.to_owned()))?;
        Ok(SmExplainEntry {
            name: rec.policy.name.clone(),
            enabled: rec.policy.enabled,
            creation_status: rec.last_creation_status.clone(),
            deletion_status: rec.last_deletion_status.clone(),
            latest_snapshot: rec.history.last().map(|(s, _)| s.clone()),
            created_count: rec.history.len(),
            deleted_count: rec.deleted_count,
            fence_rejections: rec.fence_rejections,
        })
    }

    /// Executes one CAS-fenced scheduled tick for `policy_name` at `(slot_ms, bucket_epoch)`.
    ///
    /// - Skips silently if the policy is stopped (`enabled == false`).
    /// - Acquires `JobLockStore::try_acquire_slot` before any snapshot creation so split-brain
    ///   nodes cannot create duplicate snapshots.
    /// - Applies retention deletion (`max_age_ms`, `max_count`, `min_count`).
    ///
    /// # Errors
    ///
    /// Returns [`SmError`] if the policy does not exist or snapshot creation/deletion fails.
    pub async fn tick_policy(
        &self,
        policy_name: &str,
        slot_ms: u64,
        bucket_epoch: u64,
        snapshot_engine: &SnapshotEngine,
        backend: &dyn SnapshotClusterBackend,
    ) -> Result<SmTickReport, SmError> {
        let policy = self.get_policy(policy_name)?;
        if !policy.enabled {
            return Ok(SmTickReport::default());
        }

        let job_id = sm_job_id(policy_name);
        if let Err(FenceRejected::AlreadyExecuted { .. } | FenceRejected::StaleEpoch { .. }) = self
            .lock_store
            .try_acquire_slot(&job_id, slot_ms, &self.node_id, bucket_epoch)
        {
            if let Some(rec) = self
                .policies
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .get_mut(policy_name)
            {
                rec.fence_rejections += 1;
            }
            return Ok(SmTickReport {
                fenced_out: true,
                ..SmTickReport::default()
            });
        }

        let snap_name = format!("{}-{slot_ms}", policy.snapshot_prefix);
        let req = CreateSnapshotRequest {
            indices: policy.indices.clone(),
            include_global_state: true,
            wait_for_completion: true,
            metadata_json: None,
            ignore_unavailable: false,
            partial: false,
        };
        snapshot_engine
            .create_snapshot(&policy.repository, &snap_name, &req, backend)
            .await?;

        let now_ms = self.clock.now_unix_ms();
        let to_delete = {
            let mut guard = self
                .policies
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let Some(rec) = guard.get_mut(policy_name) else {
                return Ok(SmTickReport {
                    created_snapshot: Some(snap_name),
                    ..SmTickReport::default()
                });
            };
            rec.history.push((snap_name.clone(), now_ms));
            rec.last_creation_status = "CREATED".to_owned();

            // Retention evaluation respecting min_count floor.
            let min_keep = rec.policy.deletion.min_count.unwrap_or(0);
            let mut victims = Vec::new();
            let mut remaining = rec.history.len();

            if let Some(max_age) = rec.policy.deletion.max_age_ms {
                let mut i = 0;
                while i < rec.history.len() && remaining > min_keep {
                    let age = now_ms.saturating_sub(rec.history[i].1);
                    if age > max_age {
                        let (victim, _) = rec.history.remove(i);
                        victims.push(victim);
                        remaining -= 1;
                    } else {
                        i += 1;
                    }
                }
            }
            if let Some(max_count) = rec.policy.deletion.max_count {
                let target_cap = max_count.max(min_keep);
                while rec.history.len() > target_cap {
                    let (victim, _) = rec.history.remove(0);
                    victims.push(victim);
                }
            }
            if !victims.is_empty() {
                rec.deleted_count += victims.len();
                rec.last_deletion_status = "DELETED".to_owned();
            }
            victims
        };

        for victim in &to_delete {
            let _ = snapshot_engine
                .delete_snapshot(&policy.repository, victim)
                .await;
        }

        Ok(SmTickReport {
            created_snapshot: Some(snap_name),
            deleted_snapshots: to_delete,
            fenced_out: false,
        })
    }

    /// Dispatches an HTTP-agnostic `/_plugins/_sm/*` request.
    #[must_use]
    pub fn handle_request(&self, req: &PluginRequest) -> PluginResponse {
        let method = req.method.to_ascii_uppercase();
        let path = req.path.trim_end_matches('/');
        let now = self.clock.now_unix_ms();

        if path == "/_plugins/_sm/policies" && method == "GET" {
            let policies = self.list_policies();
            let mut out = String::from("{\"policies\":[");
            for (i, p) in policies.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push_str(&p.to_json());
            }
            out.push_str("],\"total_policies\":");
            out.push_str(&policies.len().to_string());
            out.push('}');
            return PluginResponse::json(200, out.into_bytes());
        }

        if let Some(rest) = path.strip_prefix("/_plugins/_sm/policies/") {
            if let Some(name) = rest.strip_suffix("/_explain") {
                if method == "GET" {
                    return match self.explain_policy(name) {
                        Ok(exp) => PluginResponse::json(200, exp.to_json().into_bytes()),
                        Err(e) => sm_error_response(&e),
                    };
                }
            } else if let Some(name) = rest.strip_suffix("/_start") {
                if method == "POST" {
                    return match self.start_policy(name) {
                        Ok(p) => {
                            let body = format!(
                                "{{\"message\":\"Started policy {} successfully.\"}}",
                                escape_json(&p.name)
                            );
                            PluginResponse::json(200, body.into_bytes())
                        }
                        Err(e) => sm_error_response(&e),
                    };
                }
            } else if let Some(name) = rest.strip_suffix("/_stop") {
                if method == "POST" {
                    return match self.stop_policy(name) {
                        Ok(p) => {
                            let body = format!(
                                "{{\"message\":\"Stopped policy {} successfully.\"}}",
                                escape_json(&p.name)
                            );
                            PluginResponse::json(200, body.into_bytes())
                        }
                        Err(e) => sm_error_response(&e),
                    };
                }
            } else if !rest.contains('/') {
                let name = rest;
                return match method.as_str() {
                    "GET" => match self.get_policy(name) {
                        Ok(p) => PluginResponse::json(200, p.to_json().into_bytes()),
                        Err(e) => sm_error_response(&e),
                    },
                    "POST" => match SmPolicy::from_json(name, &req.body, now) {
                        Ok(policy) => match self.create_policy(policy) {
                            Ok(created) => {
                                PluginResponse::json(201, created.to_json().into_bytes())
                            }
                            Err(e) => sm_error_response(&e),
                        },
                        Err(msg) => sm_error_response(&SmError::Invalid(msg)),
                    },
                    "PUT" => match SmPolicy::from_json(name, &req.body, now) {
                        Ok(policy) => {
                            let updated = self.put_policy(policy);
                            PluginResponse::json(200, updated.to_json().into_bytes())
                        }
                        Err(msg) => sm_error_response(&SmError::Invalid(msg)),
                    },
                    "DELETE" => match self.delete_policy(name) {
                        Ok(()) => {
                            let body = format!(
                                "{{\"_id\":\"{}\",\"result\":\"deleted\"}}",
                                escape_json(name)
                            );
                            PluginResponse::json(200, body.into_bytes())
                        }
                        Err(e) => sm_error_response(&e),
                    },
                    _ => sm_error_response(&SmError::Invalid(format!(
                        "unsupported method {method} for {path}"
                    ))),
                };
            }
        }

        sm_error_response(&SmError::NotFound(path.to_owned()))
    }
}

fn sm_error_response(err: &SmError) -> PluginResponse {
    let status = err.status_code();
    let ty = err.error_type();
    let reason = escape_json(&err.to_string());
    let body = format!(
        "{{\"error\":{{\"root_cause\":[{{\"type\":\"{ty}\",\"reason\":\"{reason}\"}}],\"type\":\"{ty}\",\"reason\":\"{reason}\"}},\"status\":{status}}}"
    );
    PluginResponse::json(status, body.into_bytes())
}
