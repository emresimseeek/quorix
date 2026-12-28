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

mod run;
pub use run::{SmHost, SmRunReport, SmSnapshotInfo, format_java_date};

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

/// When a creation or deletion workflow fires.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct SmSchedule {
    /// Cron expression and its time zone.
    pub cron: Option<(String, String)>,
    /// Fixed interval in milliseconds.
    pub interval_ms: Option<u64>,
    /// Start of the interval grid in Unix epoch milliseconds.
    pub start_ms: u64,
}

impl SmSchedule {
    fn parse(value: Option<&SnapJson>, now_ms: u64) -> Result<Option<Self>, String> {
        let Some(value) = value else {
            return Ok(None);
        };
        if let Some(cron) = value.get("cron") {
            let expression = cron
                .get("expression")
                .and_then(SnapJson::as_str)
                .ok_or_else(|| "cron.expression is required".to_owned())?;
            crate::ism::cron_next_after_ms(expression, 0, &|_| 0)?;
            let zone = cron
                .get("timezone")
                .and_then(SnapJson::as_str)
                .unwrap_or("UTC");
            return Ok(Some(Self {
                cron: Some((expression.to_owned(), zone.to_owned())),
                interval_ms: None,
                start_ms: now_ms,
            }));
        }
        let interval = value.get("interval").or_else(|| value.get("every"));
        let Some(interval) = interval else {
            return Ok(None);
        };
        let (period_ms, start_ms) = if let Some(text) = interval.as_str() {
            (
                parse_duration_ms(text).ok_or_else(|| format!("invalid interval [{text}]"))?,
                now_ms,
            )
        } else {
            let period = interval
                .get("period")
                .and_then(SnapJson::as_u64)
                .ok_or_else(|| "interval.period is required".to_owned())?;
            let unit = interval
                .get("unit")
                .and_then(SnapJson::as_str)
                .unwrap_or("Minutes");
            let unit_ms: u64 = match unit.to_ascii_lowercase().as_str() {
                "seconds" => 1_000,
                "minutes" => 60_000,
                "hours" => 3_600_000,
                "days" => 86_400_000,
                other => return Err(format!("unknown interval unit [{other}]")),
            };
            (
                period.saturating_mul(unit_ms),
                interval
                    .get("start_time")
                    .and_then(SnapJson::as_u64)
                    .unwrap_or(now_ms),
            )
        };
        if period_ms == 0 {
            return Err("interval.period must be positive".to_owned());
        }
        Ok(Some(Self {
            cron: None,
            interval_ms: Some(period_ms),
            start_ms,
        }))
    }

    fn render(&self) -> String {
        if let Some((expression, zone)) = &self.cron {
            return format!(
                "{{\"cron\":{{\"expression\":\"{}\",\"timezone\":\"{}\"}}}}",
                escape_json(expression),
                escape_json(zone)
            );
        }
        let ms = self.interval_ms.unwrap_or(3_600_000);
        let (period, unit) = if ms.is_multiple_of(86_400_000) {
            (ms / 86_400_000, "Days")
        } else if ms.is_multiple_of(3_600_000) {
            (ms / 3_600_000, "Hours")
        } else if ms.is_multiple_of(60_000) {
            (ms / 60_000, "Minutes")
        } else {
            (ms / 1_000, "Seconds")
        };
        format!(
            "{{\"interval\":{{\"start_time\":{},\"period\":{period},\"unit\":\"{unit}\"}}}}",
            self.start_ms
        )
    }

    /// First fire time after `after_ms`.
    #[must_use]
    pub fn next_after(&self, after_ms: u64, offset_ms: &dyn Fn(u64) -> i64) -> Option<u64> {
        if let Some((expression, _)) = &self.cron {
            return crate::ism::cron_next_after_ms(expression, after_ms, offset_ms)
                .ok()
                .flatten();
        }
        let interval = self.interval_ms?.max(1);
        if after_ms < self.start_ms {
            return Some(self.start_ms);
        }
        Some(self.start_ms + ((after_ms - self.start_ms) / interval + 1) * interval)
    }
}

/// Parts of an SM policy beyond what the first model kept.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct SmExtra {
    /// When creation fires; `None` means `interval_ms` of the policy.
    pub creation: Option<SmSchedule>,
    /// When deletion fires; `None` means as creation.
    pub deletion: Option<SmSchedule>,
    /// Whether the policy has a `deletion` section.
    pub has_deletion: bool,
    /// Optional `creation.time_limit` string (e.g. `"1h"`).
    pub creation_time_limit: Option<String>,
    /// Optional `deletion.time_limit` string (e.g. `"1h"`).
    pub deletion_time_limit: Option<String>,
    /// Java date pattern of the snapshot name.
    pub date_format: Option<String>,
    /// Time zone of the date in the snapshot name.
    pub date_format_timezone: Option<String>,
    /// Time the policy was last enabled.
    pub enabled_time_ms: u64,
    /// Index patterns as given.
    pub indices_raw: String,
    /// `snapshot_config.include_global_state` (default `true`).
    pub include_global_state: Option<bool>,
    /// `snapshot_config.metadata` object, as JSON text.
    pub metadata_json: Option<String>,
    /// The user who created or last changed the policy; the workflows run with their rights.
    pub user: Option<crate::job_user::JobUser>,
}

/// Snapshot Management policy definition.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SmPolicy {
    /// Schedules and naming of the policy.
    pub extra: SmExtra,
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

        let creation_schedule =
            SmSchedule::parse(val.get("creation").and_then(|c| c.get("schedule")), now_ms)?;
        let interval_ms = creation_schedule
            .as_ref()
            .and_then(|s| s.interval_ms)
            .unwrap_or(3_600_000);
        let deletion_schedule =
            SmSchedule::parse(val.get("deletion").and_then(|c| c.get("schedule")), now_ms)?;
        let metadata_json = match serde_json::from_slice::<serde_json::Value>(body) {
            Ok(serde_json::Value::Object(root)) => {
                match root.get("snapshot_config").and_then(|c| c.get("metadata")) {
                    Some(m @ serde_json::Value::Object(_)) => Some(m.to_string()),
                    Some(serde_json::Value::Null) | None => None,
                    Some(_) => {
                        return Err("snapshot_config.metadata must be an object".to_owned());
                    }
                }
            }
            _ => None,
        };
        let extra = SmExtra {
            creation: creation_schedule,
            deletion: deletion_schedule,
            has_deletion: val.get("deletion").is_some(),
            creation_time_limit: val
                .get("creation")
                .and_then(|c| c.get("time_limit"))
                .and_then(SnapJson::as_str)
                .map(str::to_owned),
            deletion_time_limit: val
                .get("deletion")
                .and_then(|d| d.get("time_limit"))
                .and_then(SnapJson::as_str)
                .map(str::to_owned),
            date_format: snap_cfg
                .and_then(|c| c.get("date_format"))
                .and_then(SnapJson::as_str)
                .map(str::to_owned),
            date_format_timezone: snap_cfg
                .and_then(|c| c.get("date_format_timezone"))
                .and_then(SnapJson::as_str)
                .map(str::to_owned),
            enabled_time_ms: if enabled { now_ms } else { 0 },
            indices_raw: match snap_cfg.and_then(|c| c.get("indices")) {
                Some(SnapJson::String(s)) => s.clone(),
                Some(SnapJson::Array(arr)) => arr
                    .iter()
                    .filter_map(SnapJson::as_str)
                    .collect::<Vec<_>>()
                    .join(","),
                _ => String::new(),
            },
            include_global_state: snap_cfg
                .and_then(|c| c.get("include_global_state"))
                .and_then(SnapJson::as_bool),
            metadata_json,
            user: None,
        };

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
            extra,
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
        self.render_envelope(true)
    }

    /// Serializes this policy into the OpenSearch `GET /_plugins/_sm/policies` list entry shape
    /// (without `_version`).
    #[must_use]
    pub fn to_list_json(&self) -> String {
        self.render_envelope(false)
    }

    fn render_envelope(&self, include_version: bool) -> String {
        let creation = self.extra.creation.clone().unwrap_or(SmSchedule {
            cron: None,
            interval_ms: Some(self.interval_ms),
            start_ms: self.last_updated_time_ms,
        });
        let mut out = String::new();
        out.push_str(&format!(
            "{{\"_id\":\"{}-sm-policy\",",
            escape_json(&self.name)
        ));
        if include_version {
            out.push_str(&format!("\"_version\":{},", self.seq_no.saturating_add(1)));
        }
        out.push_str(&format!(
            "\"_seq_no\":{},\"_primary_term\":{},\"sm_policy\":{{",
            self.seq_no, self.primary_term
        ));
        out.push_str(&format!(
            "\"name\":\"{}\",\"description\":\"{}\",\"schema_version\":31,",
            escape_json(&self.name),
            escape_json(&self.description)
        ));
        out.push_str(&format!(
            "\"creation\":{{\"schedule\":{}",
            creation.render()
        ));
        if let Some(limit) = &self.extra.creation_time_limit {
            out.push_str(&format!(",\"time_limit\":\"{}\"", escape_json(limit)));
        }
        out.push_str("},");
        if self.extra.has_deletion {
            let deletion = self.extra.deletion.clone().unwrap_or(creation);
            out.push_str(&format!(
                "\"deletion\":{{\"schedule\":{}",
                deletion.render()
            ));
            out.push_str(",\"condition\":{");
            let mut parts = Vec::new();
            if let Some(max_age) = self.deletion.max_age_ms {
                parts.push(format!(
                    "\"max_age\":\"{}\"",
                    crate::ism::format_duration_ms(max_age)
                ));
            }
            if let Some(max_count) = self.deletion.max_count {
                parts.push(format!("\"max_count\":{max_count}"));
            }
            parts.push(format!(
                "\"min_count\":{}",
                self.deletion.min_count.unwrap_or(1)
            ));
            out.push_str(&parts.join(","));
            out.push('}');
            if let Some(limit) = &self.extra.deletion_time_limit {
                out.push_str(&format!(",\"time_limit\":\"{}\"", escape_json(limit)));
            }
            out.push_str("},");
        }
        out.push_str("\"snapshot_config\":{");
        if let Some(format) = &self.extra.date_format {
            out.push_str(&format!("\"date_format\":\"{}\",", escape_json(format)));
        }
        if let Some(zone) = &self.extra.date_format_timezone {
            out.push_str(&format!(
                "\"date_format_timezone\":\"{}\",",
                escape_json(zone)
            ));
        }
        out.push_str(&format!(
            "\"indices\":\"{}\",\"repository\":\"{}\"",
            escape_json(&self.extra.indices_raw),
            escape_json(&self.repository)
        ));
        if let Some(flag) = self.extra.include_global_state {
            out.push_str(&format!(",\"include_global_state\":{flag}"));
        }
        if let Some(meta) = &self.extra.metadata_json {
            out.push_str(&format!(",\"metadata\":{meta}"));
        }
        out.push_str("},");
        out.push_str(&format!(
            "\"schedule\":{{\"interval\":{{\"start_time\":{},\"period\":1,\"unit\":\"Minutes\"}}}},\"enabled\":{},\"last_updated_time\":{}",
            self.last_updated_time_ms, self.enabled, self.last_updated_time_ms
        ));
        if self.enabled && self.extra.enabled_time_ms > 0 {
            out.push_str(&format!(",\"enabled_time\":{}", self.extra.enabled_time_ms));
        } else {
            out.push_str(",\"enabled_time\":null");
        }
        out.push_str("}}");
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
    rt: run::SmRuntime,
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
    /// Request validation failure (`400 action_request_validation_exception`).
    Validation(String),
    /// Sequence number / primary term conflict (`409 version_conflict_engine_exception`).
    VersionConflict {
        /// Document ID (`{name}-sm-policy`).
        id: String,
        /// Required sequence number from the request.
        req_seq_no: u64,
        /// Required primary term from the request.
        req_primary_term: u64,
        /// Current stored sequence number.
        cur_seq_no: u64,
        /// Current stored primary term.
        cur_primary_term: u64,
    },
    /// Underlying snapshot engine error.
    Snapshot(SnapshotError),
}

impl SmError {
    /// Maps this error to an HTTP status code.
    #[must_use]
    pub const fn status_code(&self) -> u16 {
        match self {
            Self::NotFound(_) => 404,
            Self::AlreadyExists(_) | Self::VersionConflict { .. } => 409,
            Self::Invalid(_) | Self::Validation(_) => 400,
            Self::Snapshot(e) => e.status_code(),
        }
    }

    /// Maps this error to an OpenSearch error type string.
    #[must_use]
    pub const fn error_type(&self) -> &'static str {
        match self {
            Self::NotFound(_) => "status_exception",
            Self::AlreadyExists(_) => "resource_already_exists_exception",
            Self::Invalid(_) => "illegal_argument_exception",
            Self::Validation(_) => "action_request_validation_exception",
            Self::VersionConflict { .. } => "version_conflict_engine_exception",
            Self::Snapshot(e) => e.error_type(),
        }
    }
}

impl fmt::Display for SmError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotFound(_) => f.write_str("Snapshot management policy not found"),
            Self::AlreadyExists(name) => {
                write!(f, "Snapshot management policy [{name}] already exists")
            }
            Self::Invalid(msg) | Self::Validation(msg) => f.write_str(msg),
            Self::VersionConflict {
                id,
                req_seq_no,
                req_primary_term,
                cur_seq_no,
                cur_primary_term,
            } => write!(
                f,
                "[{id}]: version conflict, required seqNo [{req_seq_no}], primary term [{req_primary_term}]. current document has seqNo [{cur_seq_no}] and primary term [{cur_primary_term}]"
            ),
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
    unreadable_policies: RwLock<BTreeMap<String, (serde_json::Value, String)>>,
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
            unreadable_policies: RwLock::new(BTreeMap::new()),
        }
    }

    /// Creates a new SM policy (`POST /_plugins/_sm/policies/{policy_name}`).
    ///
    /// # Errors
    ///
    /// Returns [`SmError::AlreadyExists`] if a policy with the same name exists.
    pub fn create_policy(&self, policy: SmPolicy) -> Result<SmPolicy, SmError> {
        if let Some(err) = self
            .unreadable_policies
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&policy.name)
            .map(|(_, e)| e.clone())
        {
            return Err(SmError::Invalid(format!(
                "snapshot management policy [{}] exists but cannot be read by this version: {err}; delete it first",
                policy.name
            )));
        }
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
                rt: run::SmRuntime::default(),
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
            existing.rt = run::SmRuntime::default();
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
                rt: run::SmRuntime::default(),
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
        if let Some((_, err)) = self
            .unreadable_policies
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(name)
        {
            return Err(SmError::Invalid(format!(
                "snapshot management policy [{name}] cannot be read by this version: {err}"
            )));
        }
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

    /// Deletes a policy by name, returning its last state.
    ///
    /// # Errors
    ///
    /// Returns [`SmError::NotFound`] if not present.
    pub fn delete_policy(&self, name: &str) -> Result<SmPolicy, SmError> {
        self.policies
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(name)
            .map(|rec| rec.policy)
            .ok_or_else(|| SmError::NotFound(name.to_owned()))
    }

    /// Updates an existing SM policy with optimistic concurrency verification.
    ///
    /// # Errors
    ///
    /// Returns [`SmError::NotFound`] or [`SmError::VersionConflict`].
    pub fn put_policy_checked(
        &self,
        mut policy: SmPolicy,
        if_seq_no: u64,
        if_primary_term: u64,
    ) -> Result<SmPolicy, SmError> {
        let mut guard = self
            .policies
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(existing) = guard.get_mut(&policy.name) else {
            return Err(SmError::NotFound(policy.name));
        };
        if existing.policy.seq_no != if_seq_no || existing.policy.primary_term != if_primary_term {
            return Err(SmError::VersionConflict {
                id: format!("{}-sm-policy", policy.name),
                req_seq_no: if_seq_no,
                req_primary_term: if_primary_term,
                cur_seq_no: existing.policy.seq_no,
                cur_primary_term: existing.policy.primary_term,
            });
        }
        let status = if policy.enabled { "IDLE" } else { "STOPPED" };
        policy.seq_no = existing.policy.seq_no.saturating_add(1);
        policy.primary_term = existing.policy.primary_term;
        existing.policy = policy.clone();
        existing.last_creation_status = status.to_owned();
        existing.last_deletion_status = status.to_owned();
        existing.rt = run::SmRuntime::default();
        Ok(policy)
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
        rec.policy.extra.enabled_time_ms = rec.policy.last_updated_time_ms;
        rec.rt = run::SmRuntime::default();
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
            metadata_json: Some(run::snapshot_metadata(&policy)),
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
        self.handle_request_as(req, None)
    }

    /// Like [`Self::handle_request`]; a policy that the request writes keeps `user`.
    #[must_use]
    pub fn handle_request_as(
        &self,
        req: &PluginRequest,
        user: Option<crate::job_user::JobUser>,
    ) -> PluginResponse {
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
                out.push_str(&p.to_list_json());
            }
            out.push_str("],\"total_policies\":");
            out.push_str(&policies.len().to_string());
            out.push('}');
            return PluginResponse::json(200, out.into_bytes());
        }

        if let Some(rest) = path.strip_prefix("/_plugins/_sm/policies/") {
            if let Some(name) = rest.strip_suffix("/_explain") {
                if method == "GET" {
                    return match self.explain_json(name) {
                        Ok(body) => PluginResponse::json(200, body.into_bytes()),
                        Err(e) => sm_error_response(&e),
                    };
                }
            } else if let Some(name) = rest.strip_suffix("/_start") {
                if method == "POST" {
                    return match self.start_policy(name) {
                        Ok(_) => PluginResponse::json(200, br#"{"acknowledged":true}"#.to_vec()),
                        Err(e) => sm_error_response(&e),
                    };
                }
            } else if let Some(name) = rest.strip_suffix("/_stop") {
                if method == "POST" {
                    return match self.stop_policy(name) {
                        Ok(_) => PluginResponse::json(200, br#"{"acknowledged":true}"#.to_vec()),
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
                        Ok(mut policy) => match self.create_policy({
                            policy.extra.user = user;
                            policy
                        }) {
                            Ok(created) => {
                                PluginResponse::json(201, created.to_json().into_bytes())
                            }
                            Err(e) => sm_error_response(&e),
                        },
                        Err(msg) => sm_error_response(&SmError::Invalid(msg)),
                    },
                    "PUT" => {
                        let seq = req
                            .query
                            .get("if_seq_no")
                            .and_then(|v| v.parse::<u64>().ok());
                        let term = req
                            .query
                            .get("if_primary_term")
                            .and_then(|v| v.parse::<u64>().ok());
                        let (Some(if_seq_no), Some(if_primary_term)) = (seq, term) else {
                            return sm_error_response(&SmError::Validation(
                                "Validation Failed: 1: Sequence number and primary term must be provided when updating a snapshot management policy;".to_owned(),
                            ));
                        };
                        match SmPolicy::from_json(name, &req.body, now) {
                            Ok(mut policy) => {
                                policy.extra.user = user;
                                match self.put_policy_checked(policy, if_seq_no, if_primary_term) {
                                    Ok(updated) => {
                                        PluginResponse::json(200, updated.to_json().into_bytes())
                                    }
                                    Err(e) => sm_error_response(&e),
                                }
                            }
                            Err(msg) => sm_error_response(&SmError::Invalid(msg)),
                        }
                    }
                    "DELETE" => match self.delete_policy(name) {
                        Ok(policy) => {
                            let body = format!(
                                "{{\"_index\":\".opendistro-ism-config\",\"_id\":\"{}-sm-policy\",\"_version\":{},\"result\":\"deleted\",\"forced_refresh\":true,\"_shards\":{{\"total\":2,\"successful\":1,\"failed\":0}},\"_seq_no\":{},\"_primary_term\":{}}}",
                                escape_json(&policy.name),
                                policy.seq_no.saturating_add(2),
                                policy.seq_no.saturating_add(1),
                                policy.primary_term
                            );
                            PluginResponse::json(200, body.into_bytes())
                        }
                        Err(SmError::NotFound(_))
                            if self
                                .unreadable_policies
                                .write()
                                .unwrap_or_else(std::sync::PoisonError::into_inner)
                                .remove(name)
                                .is_some() =>
                        {
                            let body = format!(
                                "{{\"_index\":\".opendistro-ism-config\",\"_id\":\"{}-sm-policy\",\"result\":\"deleted\",\"forced_refresh\":true}}",
                                escape_json(name),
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
    let body = if matches!(err, SmError::VersionConflict { .. }) {
        format!(
            "{{\"error\":{{\"root_cause\":[{{\"type\":\"{ty}\",\"reason\":\"{reason}\",\"index\":\".opendistro-ism-config\",\"shard\":\"0\",\"index_uuid\":\"_na_\"}}],\"type\":\"{ty}\",\"reason\":\"{reason}\",\"index\":\".opendistro-ism-config\",\"shard\":\"0\",\"index_uuid\":\"_na_\"}},\"status\":{status}}}"
        )
    } else {
        format!(
            "{{\"error\":{{\"root_cause\":[{{\"type\":\"{ty}\",\"reason\":\"{reason}\"}}],\"type\":\"{ty}\",\"reason\":\"{reason}\"}},\"status\":{status}}}"
        )
    };
    PluginResponse::json(status, body.into_bytes())
}
