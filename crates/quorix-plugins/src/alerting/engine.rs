//! Alerting execution engine: CAS-fenced monitor/workflow scheduling, creator-context query
//! execution, alert lifecycle state machine, throttling, idempotent notifications, findings,
//! and CRUD stores.

#![deny(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use quorix_common::{NodeId, QuorixClock, QuorixError, QuorixResult, SystemClock};

use super::backend::{AlertingSearchBackend, InMemoryAlertingBackend, SearchRequest, SearchResult};
use super::json::JsonValue;
use super::monitor::{
    CompositeCondition, Monitor, MonitorType, Trigger, TriggerCondition, TriggerMetric, Workflow,
    build_context, evaluate_condition, render_mustache,
};
use super::real::{DocQuery, TriggerKind};
use crate::scheduler::{FenceRejected, InMemoryJobLockStore, JobLockStore, SlotFenceGuard};

mod real_eval;
mod state;

pub use real_eval::{AlertingScriptHooks, RunInfo, ScheduleEntry};

/// Alert lifecycle state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AlertState {
    /// Trigger condition currently true and alert is active.
    Active,
    /// Alert acknowledged by an operator but condition may still be true.
    Acknowledged,
    /// Condition is no longer true; alert is closed.
    Completed,
    /// Monitor execution failed while alert was open.
    Error,
    /// Alert deleted/removed.
    Deleted,
}

impl AlertState {
    /// Returns the wire name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Active => "ACTIVE",
            Self::Acknowledged => "ACKNOWLEDGED",
            Self::Completed => "COMPLETED",
            Self::Error => "ERROR",
            Self::Deleted => "DELETED",
        }
    }

    /// Parses an alert state name.
    #[must_use]
    pub fn parse(value: &str) -> Option<Self> {
        match value.trim().to_ascii_uppercase().as_str() {
            "ACTIVE" => Some(Self::Active),
            "ACKNOWLEDGED" => Some(Self::Acknowledged),
            "COMPLETED" => Some(Self::Completed),
            "ERROR" => Some(Self::Error),
            "DELETED" => Some(Self::Deleted),
            _ => None,
        }
    }
}

/// Finding emitted by a document-level monitor.
#[derive(Debug, Clone, PartialEq)]
pub struct Finding {
    /// Deterministic finding identifier `monitor_id:index:doc_id`.
    pub id: String,
    /// Owning monitor identifier.
    pub monitor_id: String,
    /// Owning monitor name.
    pub monitor_name: String,
    /// Concrete index containing the document.
    pub index: String,
    /// Document identifier.
    pub doc_id: String,
    /// Document source.
    pub document: JsonValue,
    /// Finding timestamp in Unix epoch milliseconds.
    pub timestamp_ms: u64,
    /// Queries of a document-level monitor that the document matched.
    pub queries: Vec<DocQuery>,
}

impl Finding {
    /// Serializes this finding into JSON.
    #[must_use]
    pub fn to_json(&self) -> JsonValue {
        let mut obj = JsonValue::object();
        obj.insert("id", JsonValue::string(&self.id));
        obj.insert("finding_id", JsonValue::string(&self.id));
        obj.insert("monitor_id", JsonValue::string(&self.monitor_id));
        obj.insert("monitor_name", JsonValue::string(&self.monitor_name));
        obj.insert("index", JsonValue::string(&self.index));
        obj.insert("doc_id", JsonValue::string(&self.doc_id));
        obj.insert("document", self.document.clone());
        obj.insert("timestamp", JsonValue::u64(self.timestamp_ms));
        obj
    }
}

/// Result of one notification action execution attempt.
#[derive(Debug, Clone, PartialEq)]
pub struct ActionExecutionResult {
    /// Action identifier.
    pub action_id: String,
    /// Action name.
    pub action_name: String,
    /// Destination identifier.
    pub destination_id: String,
    /// Deterministic idempotency key.
    pub idempotency_key: Option<String>,
    /// Whether throttling suppressed this attempt.
    pub throttled: bool,
    /// Whether the notification sink accepted the payload.
    pub success: bool,
    /// Delivery error when the sink failed.
    pub error: Option<String>,
    /// Attempt timestamp in Unix epoch milliseconds.
    pub executed_at_ms: u64,
    /// How often the action was throttled since it ran last.
    pub throttled_count: u64,
}

impl ActionExecutionResult {
    /// Serializes this action execution result into JSON.
    #[must_use]
    pub fn to_json(&self) -> JsonValue {
        let mut obj = JsonValue::object();
        obj.insert("action_id", JsonValue::string(&self.action_id));
        obj.insert("action_name", JsonValue::string(&self.action_name));
        obj.insert("destination_id", JsonValue::string(&self.destination_id));
        if let Some(key) = &self.idempotency_key {
            obj.insert("idempotency_key", JsonValue::string(key));
        } else {
            obj.insert("idempotency_key", JsonValue::Null);
        }
        obj.insert("throttled", JsonValue::Bool(self.throttled));
        obj.insert("success", JsonValue::Bool(self.success));
        match &self.error {
            Some(error) => obj.insert("error", JsonValue::string(error)),
            None => obj.insert("error", JsonValue::Null),
        }
        obj.insert("executed_at_ms", JsonValue::u64(self.executed_at_ms));
        obj
    }
}

/// Alert record with full lifecycle timestamps and action results.
#[derive(Debug, Clone, PartialEq)]
pub struct Alert {
    /// Unique alert identifier.
    pub id: String,
    /// Owning monitor identifier.
    pub monitor_id: String,
    /// Owning monitor name.
    pub monitor_name: String,
    /// Owning workflow identifier for workflow alerts.
    pub workflow_id: Option<String>,
    /// Owning workflow name for workflow alerts.
    pub workflow_name: Option<String>,
    /// Trigger identifier.
    pub trigger_id: String,
    /// Trigger name.
    pub trigger_name: String,
    /// Bucket key for bucket/document-level alerts.
    pub bucket_key: Option<String>,
    /// Current lifecycle state.
    pub state: AlertState,
    /// Severity (`1..=5`).
    pub severity: u8,
    /// Start timestamp in Unix epoch milliseconds.
    pub start_time: u64,
    /// Last notification timestamp in Unix epoch milliseconds.
    pub last_notification_time: Option<u64>,
    /// Acknowledgement timestamp in Unix epoch milliseconds.
    pub acknowledged_time: Option<u64>,
    /// Completion timestamp in Unix epoch milliseconds.
    pub end_time: Option<u64>,
    /// Error reason when state is [`AlertState::Error`].
    pub error: Option<String>,
    /// Action execution attempts.
    pub action_execution_results: Vec<ActionExecutionResult>,
    /// Creator username snapshot.
    pub creator_username: Option<String>,
    /// Related finding identifiers.
    pub finding_ids: Vec<String>,
    /// Whether the alert belongs to a trigger written in the format of OpenSearch.
    pub real: bool,
    /// Version of the monitor when the alert was created.
    pub monitor_version: u64,
    /// Identifiers of the documents that caused the alert.
    pub related_doc_ids: Vec<String>,
    /// The bucket that caused a bucket-level alert, as OpenSearch shows it.
    pub agg_content: Option<JsonValue>,
}

impl Alert {
    /// Serializes this alert into JSON.
    #[must_use]
    pub fn to_json(&self) -> JsonValue {
        let mut obj = JsonValue::object();
        obj.insert("id", JsonValue::string(&self.id));
        obj.insert("monitor_id", JsonValue::string(&self.monitor_id));
        obj.insert("monitor_name", JsonValue::string(&self.monitor_name));
        if let Some(workflow_id) = &self.workflow_id {
            obj.insert("workflow_id", JsonValue::string(workflow_id));
        }
        if let Some(workflow_name) = &self.workflow_name {
            obj.insert("workflow_name", JsonValue::string(workflow_name));
        }
        obj.insert("trigger_id", JsonValue::string(&self.trigger_id));
        obj.insert("trigger_name", JsonValue::string(&self.trigger_name));
        if let Some(bucket_key) = &self.bucket_key {
            obj.insert("bucket_key", JsonValue::string(bucket_key));
        } else {
            obj.insert("bucket_key", JsonValue::Null);
        }
        obj.insert("state", JsonValue::string(self.state.as_str()));
        obj.insert("severity", JsonValue::u64(u64::from(self.severity)));
        obj.insert("start_time", JsonValue::u64(self.start_time));
        obj.insert(
            "last_notification_time",
            option_u64_to_json(self.last_notification_time),
        );
        obj.insert(
            "acknowledged_time",
            option_u64_to_json(self.acknowledged_time),
        );
        obj.insert("end_time", option_u64_to_json(self.end_time));
        match &self.error {
            Some(error) => obj.insert("error", JsonValue::string(error)),
            None => obj.insert("error", JsonValue::Null),
        }
        obj.insert(
            "action_execution_results",
            JsonValue::Array(
                self.action_execution_results
                    .iter()
                    .map(ActionExecutionResult::to_json)
                    .collect(),
            ),
        );
        if let Some(creator) = &self.creator_username {
            obj.insert("creator", JsonValue::string(creator));
        }
        obj.insert(
            "finding_ids",
            JsonValue::Array(self.finding_ids.iter().map(JsonValue::string).collect()),
        );
        obj
    }
}

fn option_u64_to_json(value: Option<u64>) -> JsonValue {
    value.map_or(JsonValue::Null, JsonValue::u64)
}

/// Outgoing notification payload delivered to a [`NotificationSink`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NotificationPayload {
    /// Deterministic idempotency key `monitor_id:trigger_id:action_id:scheduled_slot_ms`.
    pub idempotency_key: String,
    /// Monitor or workflow identifier.
    pub monitor_id: String,
    /// Trigger identifier.
    pub trigger_id: String,
    /// Action identifier.
    pub action_id: String,
    /// Destination identifier.
    pub destination_id: String,
    /// Scheduled slot timestamp in Unix epoch milliseconds.
    pub scheduled_slot_ms: u64,
    /// Alert identifier.
    pub alert_id: String,
    /// Alert severity.
    pub severity: u8,
    /// Rendered Mustache subject.
    pub subject: String,
    /// Rendered Mustache message body.
    pub message: String,
    /// Send timestamp in Unix epoch milliseconds.
    pub sent_at_ms: u64,
}

/// Object-safe notification sink trait; downstream channels deduplicate by `idempotency_key`.
pub trait NotificationSink: Send + Sync {
    /// Delivers `payload`.
    ///
    /// # Errors
    ///
    /// Returns a delivery error string when the channel rejects the payload.
    fn send(&self, payload: NotificationPayload) -> Result<(), String>;
}

/// In-memory notification sink recording every outgoing payload for tests and diagnostics.
#[derive(Debug, Default)]
pub struct InMemoryNotificationSink {
    records: Mutex<Vec<NotificationPayload>>,
}

impl InMemoryNotificationSink {
    /// Creates an empty sink.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns a snapshot of delivered payloads.
    #[must_use]
    pub fn records(&self) -> Vec<NotificationPayload> {
        self.records
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    /// Returns the number of delivered payloads.
    #[must_use]
    pub fn len(&self) -> usize {
        self.records
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }

    /// Returns true when no payload has been delivered.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Clears recorded payloads.
    pub fn clear(&self) {
        self.records
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
    }
}

impl NotificationSink for InMemoryNotificationSink {
    fn send(&self, payload: NotificationPayload) -> Result<(), String> {
        self.records
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(payload);
        Ok(())
    }
}

/// Canonical deterministic idempotency key for an outgoing notification.
#[must_use]
pub fn idempotency_key(
    monitor_id: &str,
    trigger_id: &str,
    action_id: &str,
    scheduled_slot_ms: u64,
) -> String {
    format!("{monitor_id}:{trigger_id}:{action_id}:{scheduled_slot_ms}")
}

/// Result of a monitor/workflow upsert.
#[derive(Debug, Clone, PartialEq)]
pub struct MonitorPutResult {
    /// Stored monitor.
    pub monitor: Monitor,
    /// Whether the monitor was newly created.
    pub created: bool,
}

/// Result of a workflow upsert.
#[derive(Debug, Clone, PartialEq)]
pub struct WorkflowPutResult {
    /// Stored workflow.
    pub workflow: Workflow,
    /// Whether the workflow was newly created.
    pub created: bool,
}

/// Kind of generic alerting configuration resource.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ResourceKind {
    /// Notification destination.
    Destination,
    /// Email account allowlist entry.
    EmailAccount,
    /// Email group allowlist entry.
    EmailGroup,
}

impl ResourceKind {
    const fn id_prefix(self) -> &'static str {
        match self {
            Self::Destination => "destination",
            Self::EmailAccount => "email-account",
            Self::EmailGroup => "email-group",
        }
    }

    /// Returns the JSON body key for this resource kind.
    #[must_use]
    pub const fn body_key(self) -> &'static str {
        match self {
            Self::Destination => "destination",
            Self::EmailAccount => "email_account",
            Self::EmailGroup => "email_group",
        }
    }
}

/// Stored destination or email allowlist resource.
#[derive(Debug, Clone, PartialEq)]
pub struct StoredResource {
    /// Resource identifier.
    pub id: String,
    /// Resource JSON payload.
    pub body: JsonValue,
    /// Optimistic concurrency sequence number.
    pub seq_no: u64,
    /// Optimistic concurrency primary term.
    pub primary_term: u64,
    /// Last update timestamp in Unix epoch milliseconds.
    pub last_updated_time_ms: u64,
}

impl StoredResource {
    /// Serializes this resource into an OpenSearch envelope including the body under `body_key`.
    #[must_use]
    pub fn to_envelope_json(&self, body_key: &str) -> JsonValue {
        let mut obj = JsonValue::object();
        obj.insert("_id", JsonValue::string(&self.id));
        obj.insert("_version", JsonValue::u64(self.seq_no + 1));
        obj.insert("_seq_no", JsonValue::u64(self.seq_no));
        obj.insert("_primary_term", JsonValue::u64(self.primary_term));
        obj.insert(body_key, self.body.clone());
        obj
    }
}

/// Result of a resource upsert.
#[derive(Debug, Clone, PartialEq)]
pub struct ResourcePutResult {
    /// Stored resource.
    pub resource: StoredResource,
    /// Whether the resource was newly created.
    pub created: bool,
}

/// Trigger evaluation preview included in dry-run responses.
#[derive(Debug, Clone, PartialEq)]
pub struct TriggerPreview {
    /// Trigger identifier.
    pub trigger_id: String,
    /// Trigger name.
    pub trigger_name: String,
    /// Trigger severity.
    pub severity: u8,
    /// Whether the condition matched.
    pub fired: bool,
    /// Bucket key when evaluating per bucket.
    pub bucket_key: Option<String>,
    /// Finding identifiers associated with the fire.
    pub finding_ids: Vec<String>,
}

impl TriggerPreview {
    fn to_json(&self) -> JsonValue {
        let mut obj = JsonValue::object();
        obj.insert("trigger_id", JsonValue::string(&self.trigger_id));
        obj.insert("trigger_name", JsonValue::string(&self.trigger_name));
        obj.insert("severity", JsonValue::u64(u64::from(self.severity)));
        obj.insert("fired", JsonValue::Bool(self.fired));
        obj.insert(
            "bucket_key",
            self.bucket_key
                .as_ref()
                .map_or(JsonValue::Null, JsonValue::string),
        );
        obj.insert(
            "finding_ids",
            JsonValue::Array(self.finding_ids.iter().map(JsonValue::string).collect()),
        );
        obj
    }
}

/// Dry-run evaluation result without persisting alerts/findings or sending notifications.
#[derive(Debug, Clone, PartialEq)]
pub struct DryRunReport {
    /// Monitor identifier.
    pub monitor_id: String,
    /// Always true for dry-run responses.
    pub dry_run: bool,
    /// Search results produced by the monitor.
    pub search_results: Vec<SearchResult>,
    /// Trigger evaluation previews.
    pub triggers: Vec<TriggerPreview>,
    /// Findings preview.
    pub findings: Vec<Finding>,
    /// Evaluation error when present.
    pub error: Option<String>,
}

impl DryRunReport {
    /// Serializes this dry-run report into JSON.
    #[must_use]
    pub fn to_json(&self) -> JsonValue {
        let mut obj = JsonValue::object();
        obj.insert("monitor_id", JsonValue::string(&self.monitor_id));
        obj.insert("dry_run", JsonValue::Bool(self.dry_run));
        obj.insert(
            "results",
            JsonValue::Array(
                self.search_results
                    .iter()
                    .map(SearchResult::to_json)
                    .collect(),
            ),
        );
        obj.insert(
            "triggers",
            JsonValue::Array(self.triggers.iter().map(TriggerPreview::to_json).collect()),
        );
        obj.insert(
            "findings",
            JsonValue::Array(self.findings.iter().map(Finding::to_json).collect()),
        );
        match &self.error {
            Some(error) => obj.insert("error", JsonValue::string(error)),
            None => obj.insert("error", JsonValue::Null),
        }
        obj
    }
}

/// Summary of one fenced monitor or workflow run.
#[derive(Debug, Clone, PartialEq)]
pub struct MonitorRunReport {
    /// Monitor or workflow identifier.
    pub monitor_id: String,
    /// Workflow identifier when executing a workflow.
    pub workflow_id: Option<String>,
    /// Scheduled slot timestamp in Unix epoch milliseconds.
    pub scheduled_slot_ms: u64,
    /// Whether evaluation completed.
    pub executed: bool,
    /// Number of trigger fires processed.
    pub alerts_fired: usize,
    /// Number of alerts newly created.
    pub alerts_created: usize,
    /// Number of alerts completed.
    pub alerts_completed: usize,
    /// Number of alerts transitioned to error.
    pub alerts_error: usize,
    /// Number of findings recorded/updated.
    pub findings_recorded: usize,
    /// Number of notifications delivered to the sink.
    pub notifications_sent: usize,
    /// Number of notifications suppressed by throttle windows.
    pub notifications_suppressed: usize,
    /// Search results produced during the run.
    pub search_results: Vec<SearchResult>,
    /// Evaluation error when present.
    pub error: Option<String>,
    /// Responses of the inputs of a monitor in the format of OpenSearch.
    pub raw_results: Vec<JsonValue>,
    /// What each trigger came to.
    pub outcomes: Vec<TriggerOutcome>,
    /// Name of the monitor or workflow.
    pub monitor_name: String,
    /// Start of the period the run looked at.
    pub period_start_ms: u64,
    /// End of the period the run looked at.
    pub period_end_ms: u64,
    /// Whether the monitor was written in the format of OpenSearch.
    pub real: bool,
    /// What each action came to in this run.
    pub action_runs: Vec<ActionRun>,
}

/// What one action came to in a run.
#[derive(Debug, Clone, PartialEq)]
pub struct ActionRun {
    /// Trigger the action belongs to.
    pub trigger_id: String,
    /// Action identifier.
    pub action_id: String,
    /// Action name.
    pub action_name: String,
    /// Rendered subject and message when the action was sent.
    pub output: Option<(String, String)>,
    /// Whether throttling suppressed the action.
    pub throttled: bool,
    /// Time of the attempt in Unix epoch milliseconds.
    pub executed_at_ms: u64,
    /// Why the action failed.
    pub error: Option<String>,
}

impl MonitorRunReport {
    /// Serializes this report into JSON.
    #[must_use]
    pub fn to_json(&self) -> JsonValue {
        if self.real {
            return self.to_real_json();
        }
        let mut obj = JsonValue::object();
        obj.insert("monitor_id", JsonValue::string(&self.monitor_id));
        if let Some(workflow_id) = &self.workflow_id {
            obj.insert("workflow_id", JsonValue::string(workflow_id));
        }
        obj.insert("scheduled_slot_ms", JsonValue::u64(self.scheduled_slot_ms));
        obj.insert("executed", JsonValue::Bool(self.executed));
        obj.insert("alerts_fired", JsonValue::u64(self.alerts_fired as u64));
        obj.insert("alerts_created", JsonValue::u64(self.alerts_created as u64));
        obj.insert(
            "alerts_completed",
            JsonValue::u64(self.alerts_completed as u64),
        );
        obj.insert("alerts_error", JsonValue::u64(self.alerts_error as u64));
        obj.insert(
            "findings_recorded",
            JsonValue::u64(self.findings_recorded as u64),
        );
        obj.insert(
            "notifications_sent",
            JsonValue::u64(self.notifications_sent as u64),
        );
        obj.insert(
            "notifications_suppressed",
            JsonValue::u64(self.notifications_suppressed as u64),
        );
        obj.insert(
            "results",
            JsonValue::Array(
                self.search_results
                    .iter()
                    .map(SearchResult::to_json)
                    .collect(),
            ),
        );
        match &self.error {
            Some(error) => obj.insert("error", JsonValue::string(error)),
            None => obj.insert("error", JsonValue::Null),
        }
        obj
    }
}

/// Outcome of a CAS-fenced monitor run.
#[derive(Debug, Clone, PartialEq)]
#[allow(clippy::large_enum_variant)]
pub enum MonitorRunOutcome {
    /// Slot fence acquired and the monitor ran exactly once.
    Fenced {
        /// Acquired slot fence guard.
        fence: SlotFenceGuard,
        /// Run report.
        report: MonitorRunReport,
    },
    /// Slot fence rejected the run before side effects.
    FenceRejected(FenceRejected),
    /// Monitor identifier was not found.
    NotFound(String),
}

impl MonitorRunOutcome {
    /// Returns the run report when executed.
    #[must_use]
    pub fn report(&self) -> Option<&MonitorRunReport> {
        match self {
            Self::Fenced { report, .. } => Some(report),
            Self::FenceRejected(_) | Self::NotFound(_) => None,
        }
    }
}

/// Outcome of a CAS-fenced workflow run.
#[derive(Debug, Clone, PartialEq)]
#[allow(clippy::large_enum_variant)]
pub enum WorkflowRunOutcome {
    /// Slot fence acquired and the workflow ran exactly once.
    Fenced {
        /// Acquired slot fence guard.
        fence: SlotFenceGuard,
        /// Run report.
        report: MonitorRunReport,
    },
    /// Slot fence rejected the run before side effects.
    FenceRejected(FenceRejected),
    /// Workflow identifier was not found.
    NotFound(String),
}

impl WorkflowRunOutcome {
    /// Returns the run report when executed.
    #[must_use]
    pub fn report(&self) -> Option<&MonitorRunReport> {
        match self {
            Self::Fenced { report, .. } => Some(report),
            Self::FenceRejected(_) | Self::NotFound(_) => None,
        }
    }
}

#[derive(Debug, Clone)]
struct TriggerFire {
    trigger: Trigger,
    bucket_key: Option<String>,
    finding_ids: Vec<String>,
    bucket: Option<JsonValue>,
    document: Option<JsonValue>,
    related_doc_ids: Vec<String>,
}

#[derive(Debug, Clone, Default)]
struct Evaluation {
    search_results: Vec<SearchResult>,
    fires: Vec<TriggerFire>,
    findings: Vec<Finding>,
    error: Option<String>,
    period_start_ms: u64,
    period_end_ms: u64,
    raw_results: Vec<JsonValue>,
    outcomes: Vec<TriggerOutcome>,
    checkpoints: Option<BTreeMap<String, u64>>,
}

/// What one trigger came to in one run.
#[derive(Debug, Clone, PartialEq)]
pub struct TriggerOutcome {
    /// Trigger identifier.
    pub id: String,
    /// Trigger name.
    pub name: String,
    /// Whether the condition held.
    pub triggered: bool,
    /// Keys of the buckets, or documents, that triggered.
    pub keys: Vec<String>,
    /// Reason the condition could not be evaluated.
    pub error: Option<String>,
    /// The buckets that triggered, for a bucket-level trigger.
    pub agg: Option<AggOutcome>,
    /// Whether the trigger belongs to a document-level monitor.
    pub document_level: bool,
}

/// The buckets that a bucket-level trigger selected.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct AggOutcome {
    /// Path of the buckets in the aggregations.
    pub parent_bucket_path: String,
    /// Positions of the selected buckets.
    pub indices: Vec<usize>,
    /// Key and content of each selected bucket.
    pub contents: Vec<(String, JsonValue)>,
}

struct NotificationJob {
    alert_id: String,
    action_id: String,
    action_name: String,
    destination_id: String,
    payload: NotificationPayload,
}

struct CommitTarget<'a> {
    id: &'a str,
    name: &'a str,
    monitor_type: MonitorType,
    workflow_id: Option<&'a str>,
    workflow_name: Option<&'a str>,
    creator_username: Option<&'a str>,
    version: u64,
    keep_unfired: bool,
    real: bool,
    runs_key: &'a str,
}

/// Error returned when a monitor or workflow run cannot complete.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AlertingRunError {
    /// Monitor or workflow does not exist.
    NotFound(String),
    /// Definition or slot changed before commit.
    Conflict(String),
    /// Leadership or persistence failed.
    Unavailable(String),
}

enum AlertingSnapshot {
    Monitor(Monitor, BTreeMap<String, Option<Monitor>>),
    Workflow(Workflow, BTreeMap<String, Option<Monitor>>),
}

#[derive(Default)]
struct AlertingState {
    monitors: BTreeMap<String, Monitor>,
    workflows: BTreeMap<String, Workflow>,
    destinations: BTreeMap<String, StoredResource>,
    email_accounts: BTreeMap<String, StoredResource>,
    email_groups: BTreeMap<String, StoredResource>,
    alerts: Vec<Alert>,
    findings: Vec<Finding>,
    action_last_notification: BTreeMap<(String, String), u64>,
    runs: BTreeMap<String, RunInfo>,
    next_id: u64,
}

impl AlertingState {
    fn collect_delegates(&self, ids: &[String], out: &mut BTreeMap<String, Option<Monitor>>) {
        for id in ids {
            if out.contains_key(id) {
                continue;
            }
            let mon = self.monitors.get(id).cloned();
            let nested = mon.as_ref().map(|m| m.delegate_monitor_ids.clone());
            out.insert(id.clone(), mon);
            if let Some(nested_ids) = nested {
                self.collect_delegates(&nested_ids, out);
            }
        }
    }

    fn matches_snapshot(&self, snap: &AlertingSnapshot, require_enabled: bool) -> bool {
        let (root_ok, delegates) = match snap {
            AlertingSnapshot::Monitor(m, d) => (
                self.monitors.get(&m.id) == Some(m) && (!require_enabled || m.enabled),
                d,
            ),
            AlertingSnapshot::Workflow(w, d) => (
                self.workflows.get(&w.id) == Some(w) && (!require_enabled || w.enabled),
                d,
            ),
        };
        root_ok
            && delegates
                .iter()
                .all(|(id, expected)| self.monitors.get(id) == expected.as_ref())
    }

    fn resources(&self, kind: ResourceKind) -> &BTreeMap<String, StoredResource> {
        match kind {
            ResourceKind::Destination => &self.destinations,
            ResourceKind::EmailAccount => &self.email_accounts,
            ResourceKind::EmailGroup => &self.email_groups,
        }
    }

    fn resources_mut(&mut self, kind: ResourceKind) -> &mut BTreeMap<String, StoredResource> {
        match kind {
            ResourceKind::Destination => &mut self.destinations,
            ResourceKind::EmailAccount => &mut self.email_accounts,
            ResourceKind::EmailGroup => &mut self.email_groups,
        }
    }

    fn allocate_id(&mut self, prefix: &str) -> String {
        self.next_id = self.next_id.saturating_add(1);
        format!("{prefix}-{:06}", self.next_id)
    }
}

type RunLockMap = BTreeMap<(bool, String), Arc<tokio::sync::Mutex<()>>>;

/// Alerting execution engine coordinating monitors, workflows, alerts, findings, and sinks.
pub struct AlertingEngine {
    backend: Arc<dyn AlertingSearchBackend>,
    lock_store: Arc<dyn JobLockStore>,
    node_id: NodeId,
    clock: Arc<dyn QuorixClock>,
    sink: Arc<dyn NotificationSink>,
    bucket_epoch: AtomicU64,
    hooks: std::sync::RwLock<Option<Arc<dyn AlertingScriptHooks>>>,
    run_locks: Mutex<RunLockMap>,
    state: Mutex<AlertingState>,
}

impl std::fmt::Debug for AlertingEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let state = self.lock_state();
        f.debug_struct("AlertingEngine")
            .field("node_id", &self.node_id)
            .field("monitors", &state.monitors.len())
            .field("workflows", &state.workflows.len())
            .field("alerts", &state.alerts.len())
            .field("findings", &state.findings.len())
            .finish()
    }
}

impl AlertingEngine {
    /// Creates an alerting engine wired to the supplied backend, lock store, node id, clock, sink.
    #[must_use]
    pub fn new(
        backend: Arc<dyn AlertingSearchBackend>,
        lock_store: Arc<dyn JobLockStore>,
        node_id: NodeId,
        clock: Arc<dyn QuorixClock>,
        sink: Arc<dyn NotificationSink>,
    ) -> Self {
        Self {
            backend,
            lock_store,
            node_id,
            clock,
            sink,
            bucket_epoch: AtomicU64::new(0),
            hooks: std::sync::RwLock::new(None),
            run_locks: Mutex::new(BTreeMap::new()),
            state: Mutex::new(AlertingState::default()),
        }
    }

    /// Acquires the per-monitor/workflow execution lock only if the record exists.
    /// Always acquire this before the plugin writer gate, never after.
    pub fn try_run_lock(&self, key: &str, workflow: bool) -> Option<Arc<tokio::sync::Mutex<()>>> {
        let s = self.lock_state();
        let exists = if workflow {
            s.workflows.contains_key(key)
        } else {
            s.monitors.contains_key(key)
        };
        drop(s);
        if !exists {
            return None;
        }
        let mut locks = self
            .run_locks
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        Some(Arc::clone(
            locks.entry((workflow, key.to_owned())).or_default(),
        ))
    }

    /// Removes `key`'s run lock entry when no other task holds a reference to it.
    pub fn release_run_lock(&self, key: &str, workflow: bool, lock: Arc<tokio::sync::Mutex<()>>) {
        let map_key = (workflow, key.to_owned());
        let mut locks = self
            .run_locks
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        drop(lock);
        if locks
            .get(&map_key)
            .is_some_and(|e| Arc::strong_count(e) == 1)
        {
            locks.remove(&map_key);
        }
    }

    /// Creates an in-memory engine suitable for compiled-in defaults and tests.
    #[must_use]
    pub fn in_memory_default() -> Arc<Self> {
        let clock: Arc<dyn QuorixClock> = Arc::new(SystemClock::new());
        let backend = Arc::new(InMemoryAlertingBackend::new());
        let lock_store = Arc::new(InMemoryJobLockStore::new(Arc::clone(&clock)));
        let sink = Arc::new(InMemoryNotificationSink::new());
        let node_id = NodeId::new("local-node").expect("static node id is valid");
        Arc::new(Self::new(backend, lock_store, node_id, clock, sink))
    }

    /// Creates an in-memory engine with explicit backend, lock store, clock, sink, node, epoch.
    #[must_use]
    pub fn in_memory_with(
        backend: Arc<InMemoryAlertingBackend>,
        lock_store: Arc<InMemoryJobLockStore>,
        node_id: NodeId,
        clock: Arc<dyn QuorixClock>,
        sink: Arc<InMemoryNotificationSink>,
        bucket_epoch: u64,
    ) -> Arc<Self> {
        let engine = Self::new(
            backend as Arc<dyn AlertingSearchBackend>,
            lock_store as Arc<dyn JobLockStore>,
            node_id,
            clock,
            sink as Arc<dyn NotificationSink>,
        );
        engine.set_bucket_epoch(bucket_epoch);
        Arc::new(engine)
    }

    /// Returns the engine clock.
    #[must_use]
    pub fn clock(&self) -> Arc<dyn QuorixClock> {
        Arc::clone(&self.clock)
    }

    /// Returns the search backend.
    #[must_use]
    pub fn backend(&self) -> Arc<dyn AlertingSearchBackend> {
        Arc::clone(&self.backend)
    }

    /// Returns the job lock store.
    #[must_use]
    pub fn lock_store(&self) -> Arc<dyn JobLockStore> {
        Arc::clone(&self.lock_store)
    }

    /// Returns the notification sink.
    #[must_use]
    pub fn sink(&self) -> Arc<dyn NotificationSink> {
        Arc::clone(&self.sink)
    }

    /// Returns the local node id.
    #[must_use]
    pub fn node_id(&self) -> &NodeId {
        &self.node_id
    }

    /// Returns the current clock timestamp in Unix epoch milliseconds.
    #[must_use]
    pub fn clock_now_ms(&self) -> u64 {
        self.clock.now_unix_ms()
    }

    /// Sets the bucket epoch used by scheduled/live runs.
    pub fn set_bucket_epoch(&self, bucket_epoch: u64) {
        self.bucket_epoch.store(bucket_epoch, Ordering::SeqCst);
    }

    /// Returns the configured bucket epoch.
    #[must_use]
    pub fn bucket_epoch(&self) -> u64 {
        self.bucket_epoch.load(Ordering::SeqCst)
    }

    fn lock_state(&self) -> MutexGuard<'_, AlertingState> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Creates or updates a monitor with optional optimistic concurrency checks.
    ///
    /// # Errors
    ///
    /// Returns [`QuorixError::IllegalArgument`] for invalid input or
    /// [`QuorixError::VersionConflict`] when `if_seq_no`/`if_primary_term` mismatch.
    pub fn put_monitor(
        &self,
        id_hint: Option<&str>,
        mut monitor: Monitor,
        if_seq_no: Option<u64>,
        if_primary_term: Option<u64>,
    ) -> QuorixResult<MonitorPutResult> {
        let mut state = self.lock_state();
        let now = self.clock.now_unix_ms();
        let id = match id_hint.map(str::trim).filter(|id| !id.is_empty()) {
            Some(id) => id.to_owned(),
            None if !monitor.id.trim().is_empty() => monitor.id.clone(),
            None if monitor.real.is_some() => {
                state.next_id = state.next_id.saturating_add(1);
                super::real::generated_id(&format!(
                    "monitor:{}:{now}:{}",
                    monitor.name, state.next_id
                ))
            }
            None => state.allocate_id("monitor"),
        };
        monitor.id = id.clone();
        monitor.last_updated_time_ms = now;
        monitor
            .validate()
            .map_err(|reason| QuorixError::IllegalArgument { reason })?;
        let existing = state.monitors.get(&id).cloned();
        let created = existing.is_none();
        match &existing {
            Some(existing) => {
                check_concurrency(
                    "alerting-monitor-config",
                    &id,
                    existing.seq_no,
                    existing.primary_term,
                    if_seq_no,
                    if_primary_term,
                )?;
                monitor.seq_no = existing.seq_no.saturating_add(1);
                monitor.primary_term = existing.primary_term.max(1);
                if existing.enabled
                    && monitor.enabled
                    && let (Some(new), Some(old)) = (monitor.real.as_mut(), existing.real.as_ref())
                {
                    new.enabled_time_ms = old.enabled_time_ms;
                }
            }
            None => {
                monitor.seq_no = 0;
                monitor.primary_term = 1;
            }
        }
        state.monitors.insert(id, monitor.clone());
        Ok(MonitorPutResult { monitor, created })
    }

    /// Returns a stored monitor by id.
    #[must_use]
    pub fn get_monitor(&self, id: &str) -> Option<Monitor> {
        self.lock_state().monitors.get(id).cloned()
    }

    /// Returns all monitors sorted by id.
    #[must_use]
    pub fn list_monitors(&self) -> Vec<Monitor> {
        self.lock_state().monitors.values().cloned().collect()
    }

    /// Deletes a monitor with optional optimistic concurrency checks.
    ///
    /// # Errors
    ///
    /// Returns [`QuorixError::ResourceNotFound`] when absent or [`QuorixError::VersionConflict`].
    pub fn delete_monitor(
        &self,
        id: &str,
        if_seq_no: Option<u64>,
        if_primary_term: Option<u64>,
    ) -> QuorixResult<Monitor> {
        let mut state = self.lock_state();
        let Some(existing) = state.monitors.get(id).cloned() else {
            return Err(QuorixError::ResourceNotFound {
                resource_type: "monitor".to_owned(),
                resource_id: id.to_owned(),
                reason: format!("monitor [{id}] not found"),
            });
        };
        check_concurrency(
            "alerting-monitor-config",
            id,
            existing.seq_no,
            existing.primary_term,
            if_seq_no,
            if_primary_term,
        )?;
        state.monitors.remove(id);
        state.runs.remove(id);
        for alert in &mut state.alerts {
            if alert.monitor_id == id && alert.workflow_id.is_none() {
                alert.state = AlertState::Deleted;
            }
        }
        Ok(existing)
    }

    /// Deletes every monitor and returns the number removed.
    pub fn delete_all_monitors(&self) -> usize {
        let mut state = self.lock_state();
        let count = state.monitors.len();
        state.monitors.clear();
        let state = &mut *state;
        state.runs.retain(|id, _| state.workflows.contains_key(id));
        count
    }

    /// Searches monitors by name/id/type text query.
    #[must_use]
    pub fn search_monitors(&self, query: &JsonValue) -> Vec<Monitor> {
        let needle = extract_search_text(query);
        let state = self.lock_state();
        state
            .monitors
            .values()
            .filter(|monitor| {
                needle.as_deref().is_none_or(|text| {
                    monitor.name.to_ascii_lowercase().contains(text)
                        || monitor.id.to_ascii_lowercase().contains(text)
                        || monitor
                            .monitor_type
                            .as_str()
                            .contains(&text.to_ascii_lowercase())
                })
            })
            .cloned()
            .collect()
    }

    /// Creates or updates a workflow with optional optimistic concurrency checks.
    ///
    /// # Errors
    ///
    /// Returns [`QuorixError::IllegalArgument`] or [`QuorixError::VersionConflict`].
    pub fn put_workflow(
        &self,
        id_hint: Option<&str>,
        mut workflow: Workflow,
        if_seq_no: Option<u64>,
        if_primary_term: Option<u64>,
    ) -> QuorixResult<WorkflowPutResult> {
        let mut state = self.lock_state();
        let now = self.clock.now_unix_ms();
        let id = match id_hint.map(str::trim).filter(|id| !id.is_empty()) {
            Some(id) => id.to_owned(),
            None if !workflow.id.trim().is_empty() => workflow.id.clone(),
            None if workflow.real_body.is_some() => {
                state.next_id = state.next_id.saturating_add(1);
                super::real::generated_id(&format!(
                    "workflow:{}:{now}:{}",
                    workflow.name, state.next_id
                ))
            }
            None => state.allocate_id("workflow"),
        };
        workflow.id = id.clone();
        workflow.last_updated_time_ms = now;
        workflow
            .validate()
            .map_err(|reason| QuorixError::IllegalArgument { reason })?;
        let existing = state.workflows.get(&id).cloned();
        let created = existing.is_none();
        match &existing {
            Some(existing) => {
                check_concurrency(
                    "alerting-workflow-config",
                    &id,
                    existing.seq_no,
                    existing.primary_term,
                    if_seq_no,
                    if_primary_term,
                )?;
                workflow.seq_no = existing.seq_no.saturating_add(1);
                workflow.primary_term = existing.primary_term.max(1);
                if existing.enabled && workflow.enabled {
                    workflow.enabled_time_ms = existing.enabled_time_ms;
                }
            }
            None if workflow.real_body.is_some() => {
                workflow.seq_no = 0;
                workflow.primary_term = 1;
                workflow.enabled_time_ms = now;
            }
            None => {
                workflow.seq_no = 0;
                workflow.primary_term = 1;
            }
        }
        state.workflows.insert(id, workflow.clone());
        Ok(WorkflowPutResult { workflow, created })
    }

    /// Returns a workflow by id.
    #[must_use]
    pub fn get_workflow(&self, id: &str) -> Option<Workflow> {
        self.lock_state().workflows.get(id).cloned()
    }

    /// Returns all workflows sorted by id.
    #[must_use]
    pub fn list_workflows(&self) -> Vec<Workflow> {
        self.lock_state().workflows.values().cloned().collect()
    }

    /// Deletes a workflow.
    ///
    /// # Errors
    ///
    /// Returns [`QuorixError::ResourceNotFound`] or [`QuorixError::VersionConflict`].
    pub fn delete_workflow(
        &self,
        id: &str,
        if_seq_no: Option<u64>,
        if_primary_term: Option<u64>,
    ) -> QuorixResult<Workflow> {
        let mut state = self.lock_state();
        let Some(existing) = state.workflows.get(id).cloned() else {
            return Err(QuorixError::ResourceNotFound {
                resource_type: "workflow".to_owned(),
                resource_id: id.to_owned(),
                reason: format!("workflow [{id}] not found"),
            });
        };
        check_concurrency(
            "alerting-workflow-config",
            id,
            existing.seq_no,
            existing.primary_term,
            if_seq_no,
            if_primary_term,
        )?;
        state.workflows.remove(id);
        state.runs.remove(id);
        for alert in &mut state.alerts {
            if alert.workflow_id.as_deref() == Some(id) {
                alert.state = AlertState::Deleted;
            }
        }
        Ok(existing)
    }

    /// Deletes every workflow and returns the number removed.
    pub fn delete_all_workflows(&self) -> usize {
        let mut state = self.lock_state();
        let count = state.workflows.len();
        state.workflows.clear();
        let state = &mut *state;
        state.runs.retain(|id, _| state.monitors.contains_key(id));
        count
    }

    /// Searches workflows by name/id/condition text query.
    #[must_use]
    pub fn search_workflows(&self, query: &JsonValue) -> Vec<Workflow> {
        let needle = extract_search_text(query);
        let state = self.lock_state();
        state
            .workflows
            .values()
            .filter(|workflow| {
                needle.as_deref().is_none_or(|text| {
                    workflow.name.to_ascii_lowercase().contains(text)
                        || workflow.id.to_ascii_lowercase().contains(text)
                        || workflow.condition.as_str().contains(text)
                })
            })
            .cloned()
            .collect()
    }

    /// Creates or updates a destination/email resource.
    ///
    /// # Errors
    ///
    /// Returns [`QuorixError::IllegalArgument`] or [`QuorixError::VersionConflict`].
    pub fn put_resource(
        &self,
        kind: ResourceKind,
        id_hint: Option<&str>,
        body: JsonValue,
        if_seq_no: Option<u64>,
        if_primary_term: Option<u64>,
    ) -> QuorixResult<ResourcePutResult> {
        let mut state = self.lock_state();
        let now = self.clock.now_unix_ms();
        let body_id = body
            .get_str("id")
            .or_else(|| body.get_str("destination_id"))
            .or_else(|| body.get_str("email_account_id"))
            .or_else(|| body.get_str("email_group_id"))
            .or_else(|| body.get_str("name"));
        let id = match id_hint.map(str::trim).filter(|id| !id.is_empty()) {
            Some(id) => id.to_owned(),
            None => match body_id.map(str::trim).filter(|id| !id.is_empty()) {
                Some(id) => id.to_owned(),
                None => state.allocate_id(kind.id_prefix()),
            },
        };
        if let Some(existing) = state.resources(kind).get(&id).cloned() {
            check_concurrency(
                "alerting-config",
                &id,
                existing.seq_no,
                existing.primary_term,
                if_seq_no,
                if_primary_term,
            )?;
        }
        let existing = state.resources(kind).get(&id).cloned();
        let created = existing.is_none();
        let (seq_no, primary_term) = match existing {
            Some(existing) => (
                existing.seq_no.saturating_add(1),
                existing.primary_term.max(1),
            ),
            None => (0, 1),
        };
        let resource = StoredResource {
            id: id.clone(),
            body,
            seq_no,
            primary_term,
            last_updated_time_ms: now,
        };
        state.resources_mut(kind).insert(id, resource.clone());
        Ok(ResourcePutResult { resource, created })
    }

    /// Returns a stored resource.
    #[must_use]
    pub fn get_resource(&self, kind: ResourceKind, id: &str) -> Option<StoredResource> {
        self.lock_state().resources(kind).get(id).cloned()
    }

    /// Returns all resources of `kind` sorted by id.
    #[must_use]
    pub fn list_resources(&self, kind: ResourceKind) -> Vec<StoredResource> {
        self.lock_state()
            .resources(kind)
            .values()
            .cloned()
            .collect()
    }

    /// Deletes a stored resource.
    ///
    /// # Errors
    ///
    /// Returns [`QuorixError::ResourceNotFound`] or [`QuorixError::VersionConflict`].
    pub fn delete_resource(
        &self,
        kind: ResourceKind,
        id: &str,
        if_seq_no: Option<u64>,
        if_primary_term: Option<u64>,
    ) -> QuorixResult<StoredResource> {
        let mut state = self.lock_state();
        let Some(existing) = state.resources(kind).get(id).cloned() else {
            return Err(QuorixError::ResourceNotFound {
                resource_type: kind.body_key().to_owned(),
                resource_id: id.to_owned(),
                reason: format!("{} [{id}] not found", kind.body_key()),
            });
        };
        check_concurrency(
            "alerting-config",
            id,
            existing.seq_no,
            existing.primary_term,
            if_seq_no,
            if_primary_term,
        )?;
        state.resources_mut(kind).remove(id);
        Ok(existing)
    }

    /// Returns all findings, optionally filtered by `monitor_id`.
    #[must_use]
    pub fn list_findings(&self, monitor_id: Option<&str>) -> Vec<Finding> {
        let state = self.lock_state();
        state
            .findings
            .iter()
            .filter(|finding| monitor_id.is_none_or(|id| finding.monitor_id == id))
            .cloned()
            .collect()
    }

    /// Returns alerts visible to monitor alerts listing.
    #[must_use]
    pub fn list_monitor_alerts(
        &self,
        monitor_id: Option<&str>,
        state_filter: Option<AlertState>,
    ) -> Vec<Alert> {
        let state = self.lock_state();
        state
            .alerts
            .iter()
            .filter(|alert| {
                (alert.workflow_id.is_none() || alert.real)
                    && monitor_id.is_none_or(|id| alert.monitor_id == id)
                    && state_filter.is_none_or(|filter| alert.state == filter)
            })
            .cloned()
            .collect()
    }

    /// Returns alerts visible to workflow alerts listing.
    #[must_use]
    pub fn list_workflow_alerts(
        &self,
        workflow_id: Option<&str>,
        state_filter: Option<AlertState>,
    ) -> Vec<Alert> {
        let state = self.lock_state();
        state
            .alerts
            .iter()
            .filter(|alert| {
                alert.workflow_id.is_some()
                    && workflow_id.is_none_or(|id| alert.workflow_id.as_deref() == Some(id))
                    && state_filter.is_none_or(|filter| alert.state == filter)
            })
            .cloned()
            .collect()
    }

    /// Returns all alerts.
    #[must_use]
    pub fn list_all_alerts(&self) -> Vec<Alert> {
        self.lock_state().alerts.clone()
    }

    /// Acknowledges matching active alerts, transitioning `ACTIVE -> ACKNOWLEDGED`.
    pub fn acknowledge_alerts(
        &self,
        monitor_id: Option<&str>,
        workflow_id: Option<&str>,
        alert_ids: Option<&[String]>,
    ) -> Vec<Alert> {
        let now = self.clock.now_unix_ms();
        let mut state = self.lock_state();
        let mut acknowledged = Vec::new();
        for alert in &mut state.alerts {
            let matches_target = match (monitor_id, workflow_id) {
                (Some(monitor_id), Some(workflow_id)) => {
                    alert.monitor_id == monitor_id
                        && alert.workflow_id.as_deref() == Some(workflow_id)
                }
                (Some(monitor_id), None) => {
                    alert.monitor_id == monitor_id && alert.workflow_id.is_none()
                }
                (None, Some(workflow_id)) => alert.workflow_id.as_deref() == Some(workflow_id),
                (None, None) => true,
            };
            if !matches_target {
                continue;
            }
            if let Some(ids) = alert_ids
                && !ids.is_empty()
                && !ids.iter().any(|id| id == &alert.id)
            {
                continue;
            }
            if matches!(alert.state, AlertState::Active | AlertState::Error) {
                alert.state = AlertState::Acknowledged;
                alert.acknowledged_time = Some(now);
                alert.error = None;
                acknowledged.push(alert.clone());
            }
        }
        acknowledged
    }

    /// Evaluates a monitor without mutating alerts/findings or sending notifications.
    #[must_use]
    pub fn dry_run_monitor(&self, monitor_id: &str) -> Option<DryRunReport> {
        let monitor = self.get_monitor(monitor_id)?;
        let now = self.clock.now_unix_ms();
        let eval = self.evaluate_monitor(&monitor, now, 0);
        Some(dry_run_report(monitor_id, &monitor.triggers, eval))
    }

    /// Evaluates a stored monitor body (for ad hoc dry-run requests).
    #[must_use]
    pub fn dry_run_monitor_definition(&self, monitor: &Monitor) -> DryRunReport {
        let now = self.clock.now_unix_ms();
        let eval = self.evaluate_monitor(monitor, now, 0);
        dry_run_report(&monitor.id, &monitor.triggers, eval)
    }

    /// Evaluates a workflow without mutating alerts/findings or sending notifications.
    #[must_use]
    pub fn dry_run_workflow(&self, workflow_id: &str) -> Option<DryRunReport> {
        let workflow = self.get_workflow(workflow_id)?;
        let now = self.clock.now_unix_ms();
        let eval = self.evaluate_workflow(&workflow, now);
        Some(dry_run_report(workflow_id, &workflow.triggers, eval))
    }

    /// Runs a monitor at an explicit scheduled slot, acquiring the mandatory CAS slot fence first.
    ///
    /// No query evaluation, alert mutation, or notification delivery occurs when the fence is
    /// rejected.
    #[must_use]
    pub fn run_monitor_at(
        &self,
        monitor_id: &str,
        scheduled_slot_ms: u64,
        bucket_epoch: u64,
    ) -> MonitorRunOutcome {
        if self.get_monitor(monitor_id).is_none() {
            return MonitorRunOutcome::NotFound(monitor_id.to_owned());
        }
        let fence = match self.lock_store.try_acquire_slot(
            monitor_id,
            scheduled_slot_ms,
            &self.node_id,
            bucket_epoch,
        ) {
            Ok(fence) => fence,
            Err(rejected) => return MonitorRunOutcome::FenceRejected(rejected),
        };
        match self.run_target(
            monitor_id,
            false,
            scheduled_slot_ms,
            false,
            false,
            &crate::router::DirectCommit,
        ) {
            Ok(report) => MonitorRunOutcome::Fenced { fence, report },
            Err(_) => MonitorRunOutcome::NotFound(monitor_id.to_owned()),
        }
    }

    /// Runs a monitor using the current clock-derived interval slot and configured bucket epoch.
    #[must_use]
    pub fn run_monitor_due(&self, monitor_id: &str) -> MonitorRunOutcome {
        let Some(monitor) = self.get_monitor(monitor_id) else {
            return MonitorRunOutcome::NotFound(monitor_id.to_owned());
        };
        let now = self.clock.now_unix_ms();
        let slot_ms = interval_slot(now, monitor.schedule_interval_ms);
        self.run_monitor_at(monitor_id, slot_ms, self.bucket_epoch())
    }

    /// Executes a monitor live, optionally with an explicit `scheduled_slot_ms`.
    #[must_use]
    pub fn execute_monitor_live(
        &self,
        monitor_id: &str,
        scheduled_slot_ms: Option<u64>,
    ) -> MonitorRunOutcome {
        let Some(monitor) = self.get_monitor(monitor_id) else {
            return MonitorRunOutcome::NotFound(monitor_id.to_owned());
        };
        let now = self.clock.now_unix_ms();
        let slot_ms =
            scheduled_slot_ms.unwrap_or_else(|| interval_slot(now, monitor.schedule_interval_ms));
        self.run_monitor_at(monitor_id, slot_ms, self.bucket_epoch())
    }

    /// Runs a workflow at an explicit scheduled slot behind the mandatory CAS slot fence.
    #[must_use]
    pub fn run_workflow_at(
        &self,
        workflow_id: &str,
        scheduled_slot_ms: u64,
        bucket_epoch: u64,
    ) -> WorkflowRunOutcome {
        let Some(workflow) = self.get_workflow(workflow_id) else {
            return WorkflowRunOutcome::NotFound(workflow_id.to_owned());
        };
        let fence = match self.lock_store.try_acquire_slot(
            &workflow.id,
            scheduled_slot_ms,
            &self.node_id,
            bucket_epoch,
        ) {
            Ok(fence) => fence,
            Err(rejected) => return WorkflowRunOutcome::FenceRejected(rejected),
        };
        match self.run_target(
            workflow_id,
            true,
            scheduled_slot_ms,
            false,
            false,
            &crate::router::DirectCommit,
        ) {
            Ok(report) => WorkflowRunOutcome::Fenced { fence, report },
            Err(_) => WorkflowRunOutcome::NotFound(workflow_id.to_owned()),
        }
    }

    /// Runs a workflow due at the current clock-derived interval slot.
    #[must_use]
    pub fn run_workflow_due(&self, workflow_id: &str) -> WorkflowRunOutcome {
        let Some(workflow) = self.get_workflow(workflow_id) else {
            return WorkflowRunOutcome::NotFound(workflow_id.to_owned());
        };
        let now = self.clock.now_unix_ms();
        let slot_ms = interval_slot(now, workflow.schedule_interval_ms);
        self.run_workflow_at(workflow_id, slot_ms, self.bucket_epoch())
    }

    /// Executes a workflow live, optionally with an explicit `scheduled_slot_ms`.
    #[must_use]
    pub fn execute_workflow_live(
        &self,
        workflow_id: &str,
        scheduled_slot_ms: Option<u64>,
    ) -> WorkflowRunOutcome {
        let Some(workflow) = self.get_workflow(workflow_id) else {
            return WorkflowRunOutcome::NotFound(workflow_id.to_owned());
        };
        let now = self.clock.now_unix_ms();
        let slot_ms =
            scheduled_slot_ms.unwrap_or_else(|| interval_slot(now, workflow.schedule_interval_ms));
        self.run_workflow_at(workflow_id, slot_ms, self.bucket_epoch())
    }

    fn evaluate_monitor(&self, monitor: &Monitor, now_ms: u64, depth: usize) -> Evaluation {
        let period_end_ms = now_ms;
        let period_start_ms = now_ms.saturating_sub(monitor.schedule_interval_ms);
        if depth > 8 {
            return Evaluation {
                search_results: Vec::new(),
                fires: Vec::new(),
                findings: Vec::new(),
                error: Some("composite monitor recursion depth exceeded".to_owned()),
                period_start_ms,
                period_end_ms,
                ..Default::default()
            };
        }
        if monitor.real.is_some() && monitor.monitor_type != MonitorType::Composite {
            return self.evaluate_real(monitor, now_ms);
        }
        if monitor.monitor_type == MonitorType::Composite {
            return self.evaluate_delegates_and_triggers(
                &monitor.delegate_monitor_ids,
                monitor.composite_condition,
                &monitor.triggers,
                &monitor.id,
                &monitor.name,
                period_start_ms,
                period_end_ms,
                depth,
            );
        }
        let request = SearchRequest {
            indices: monitor.indices.clone(),
            query: monitor.query.clone(),
            size: 100,
            bucket_field: if monitor.monitor_type == MonitorType::BucketLevel {
                monitor.bucket_field.clone()
            } else {
                None
            },
        };
        let result = self.backend.search(&request, &monitor.creator);
        if let Some(error) = result.error.clone() {
            return Evaluation {
                search_results: vec![result],
                fires: Vec::new(),
                findings: Vec::new(),
                error: Some(error),
                period_start_ms,
                period_end_ms,
                ..Default::default()
            };
        }
        let result_json = result.to_json();
        let result_jsons = vec![result_json];
        let mut fires = Vec::new();
        let mut findings = Vec::new();
        match monitor.monitor_type {
            MonitorType::QueryLevel => {
                for trigger in &monitor.triggers {
                    let context = build_context(
                        &monitor.id,
                        &monitor.name,
                        monitor.monitor_type,
                        Some(trigger),
                        &result_jsons,
                        period_start_ms,
                        period_end_ms,
                        None,
                        None,
                        None,
                    );
                    let metric = trigger_metric_value(&trigger.condition, result.total_hits, 0, 0);
                    if evaluate_condition(&trigger.condition, &context, metric) {
                        fires.push(TriggerFire {
                            trigger: trigger.clone(),
                            bucket_key: None,
                            finding_ids: Vec::new(),
                            bucket: None,
                            document: None,
                            related_doc_ids: Vec::new(),
                        });
                    }
                }
            }
            MonitorType::BucketLevel => {
                for bucket in &result.buckets {
                    let bucket_json = bucket.to_json();
                    for trigger in &monitor.triggers {
                        let context = build_context(
                            &monitor.id,
                            &monitor.name,
                            monitor.monitor_type,
                            Some(trigger),
                            &result_jsons,
                            period_start_ms,
                            period_end_ms,
                            Some(&bucket_json),
                            None,
                            None,
                        );
                        let metric = trigger_metric_value(
                            &trigger.condition,
                            result.total_hits,
                            bucket.doc_count,
                            0,
                        );
                        if evaluate_condition(&trigger.condition, &context, metric) {
                            fires.push(TriggerFire {
                                trigger: trigger.clone(),
                                bucket_key: Some(bucket.key.clone()),
                                finding_ids: Vec::new(),
                                bucket: Some(bucket_json.clone()),
                                document: None,
                                related_doc_ids: Vec::new(),
                            });
                        }
                    }
                }
            }
            MonitorType::DocumentLevel => {
                for hit in &result.hits {
                    let finding = Finding {
                        id: format!("{}:{}:{}", monitor.id, hit.index, hit.id),
                        monitor_id: monitor.id.clone(),
                        monitor_name: monitor.name.clone(),
                        index: hit.index.clone(),
                        doc_id: hit.id.clone(),
                        document: hit.source.clone(),
                        timestamp_ms: now_ms,
                        queries: Vec::new(),
                    };
                    findings.push(finding.clone());
                    let mut document = JsonValue::object();
                    document.insert("index", JsonValue::string(&hit.index));
                    document.insert("id", JsonValue::string(&hit.id));
                    document.insert("source", hit.source.clone());
                    for trigger in &monitor.triggers {
                        let context = build_context(
                            &monitor.id,
                            &monitor.name,
                            monitor.monitor_type,
                            Some(trigger),
                            &result_jsons,
                            period_start_ms,
                            period_end_ms,
                            None,
                            Some(&document),
                            None,
                        );
                        let metric =
                            trigger_metric_value(&trigger.condition, result.total_hits, 1, 1);
                        if evaluate_condition(&trigger.condition, &context, metric) {
                            fires.push(TriggerFire {
                                trigger: trigger.clone(),
                                bucket_key: Some(format!("document:{}:{}", hit.index, hit.id)),
                                finding_ids: vec![finding.id.clone()],
                                bucket: None,
                                document: Some(document.clone()),
                                related_doc_ids: vec![hit.id.clone()],
                            });
                        }
                    }
                }
            }
            MonitorType::Composite => unreachable!("composite handled above"),
        }
        Evaluation {
            search_results: vec![result],
            fires,
            findings,
            error: None,
            period_start_ms,
            period_end_ms,
            ..Default::default()
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn evaluate_delegates_and_triggers(
        &self,
        delegate_monitor_ids: &[String],
        condition: CompositeCondition,
        triggers: &[Trigger],
        id: &str,
        name: &str,
        period_start_ms: u64,
        period_end_ms: u64,
        depth: usize,
    ) -> Evaluation {
        if delegate_monitor_ids.is_empty() {
            return Evaluation {
                search_results: Vec::new(),
                fires: Vec::new(),
                findings: Vec::new(),
                error: Some("composite entity requires delegate monitors".to_owned()),
                period_start_ms,
                period_end_ms,
                ..Default::default()
            };
        }
        let delegates: Vec<Option<Monitor>> = {
            let state = self.lock_state();
            delegate_monitor_ids
                .iter()
                .map(|delegate_id| state.monitors.get(delegate_id).cloned())
                .collect()
        };
        let mut search_results = Vec::new();
        let mut findings = Vec::new();
        let mut raw_results = Vec::new();
        let mut fired_ids = BTreeSet::new();
        let mut fired_flags = Vec::with_capacity(delegates.len());
        for (delegate_id, delegate) in delegate_monitor_ids.iter().zip(delegates) {
            let Some(delegate) = delegate else {
                return Evaluation {
                    search_results,
                    fires: Vec::new(),
                    findings,
                    error: Some(format!("delegate monitor [{delegate_id}] not found")),
                    period_start_ms,
                    period_end_ms,
                    ..Default::default()
                };
            };
            let eval = self.evaluate_monitor(&delegate, period_end_ms, depth + 1);
            if let Some(error) = eval.error {
                return Evaluation {
                    search_results,
                    fires: Vec::new(),
                    findings,
                    error: Some(error),
                    period_start_ms,
                    period_end_ms,
                    ..Default::default()
                };
            }
            fired_flags.push(!eval.fires.is_empty());
            if !eval.fires.is_empty() {
                fired_ids.insert(delegate_id.clone());
            }
            search_results.extend(eval.search_results);
            raw_results.extend(eval.raw_results);
            findings.extend(eval.findings);
        }
        let condition_met = match condition {
            CompositeCondition::Any => fired_flags.iter().any(|fired| *fired),
            CompositeCondition::All => !fired_flags.is_empty() && fired_flags.iter().all(|f| *f),
            CompositeCondition::Chained => {
                !fired_flags.is_empty()
                    && fired_flags.iter().all(|fired| *fired)
                    && !findings.is_empty()
            }
        };
        let result_jsons: Vec<JsonValue> =
            search_results.iter().map(SearchResult::to_json).collect();
        let total_hits: u64 = search_results.iter().map(|result| result.total_hits).sum();
        let findings_count = findings.len() as u64;
        let finding_ids: Vec<String> = findings.iter().map(|finding| finding.id.clone()).collect();
        let mut fires = Vec::new();
        let mut outcomes = Vec::new();
        {
            for trigger in triggers {
                if trigger.kind == TriggerKind::Chained {
                    let source = match &trigger.condition {
                        TriggerCondition::PainlessExpression { source } => source.as_str(),
                        TriggerCondition::Threshold { .. } => "",
                    };
                    let selected =
                        |key: &str, value: &str| key == "id" && fired_ids.contains(value);
                    let selector = super::real::eval_selector(source, "monitor", &selected);
                    outcomes.push(TriggerOutcome {
                        id: trigger.id.clone(),
                        name: trigger.name.clone(),
                        triggered: matches!(selector, Ok(true)),
                        keys: Vec::new(),
                        error: selector.as_ref().err().cloned(),
                        agg: None,
                        document_level: false,
                    });
                    match selector {
                        Ok(true) => fires.push(TriggerFire {
                            trigger: trigger.clone(),
                            bucket_key: None,
                            finding_ids: finding_ids.clone(),
                            bucket: None,
                            document: None,
                            related_doc_ids: Vec::new(),
                        }),
                        Ok(false) => {}
                        Err(error) => {
                            return Evaluation {
                                search_results,
                                raw_results,
                                findings,
                                error: Some(format!("trigger [{}]: {error}", trigger.name)),
                                period_start_ms,
                                period_end_ms,
                                ..Default::default()
                            };
                        }
                    }
                    continue;
                }
                if !condition_met {
                    continue;
                }
                let context = build_context(
                    id,
                    name,
                    MonitorType::Composite,
                    Some(trigger),
                    &result_jsons,
                    period_start_ms,
                    period_end_ms,
                    None,
                    None,
                    None,
                );
                let metric = trigger_metric_value(
                    &trigger.condition,
                    total_hits,
                    findings_count,
                    findings_count,
                );
                if evaluate_condition(&trigger.condition, &context, metric) {
                    fires.push(TriggerFire {
                        trigger: trigger.clone(),
                        bucket_key: None,
                        finding_ids: finding_ids.clone(),
                        bucket: None,
                        document: None,
                        related_doc_ids: Vec::new(),
                    });
                }
            }
        }
        Evaluation {
            search_results,
            fires,
            findings,
            error: None,
            period_start_ms,
            period_end_ms,
            raw_results,
            outcomes,
            ..Default::default()
        }
    }

    fn evaluate_workflow(&self, workflow: &Workflow, now_ms: u64) -> Evaluation {
        let period_end_ms = now_ms;
        let period_start_ms = now_ms.saturating_sub(workflow.schedule_interval_ms);
        self.evaluate_delegates_and_triggers(
            &workflow.monitor_ids,
            workflow.condition,
            &workflow.triggers,
            &workflow.id,
            &workflow.name,
            period_start_ms,
            period_end_ms,
            0,
        )
    }

    fn deliver_notifications(
        &self,
        jobs: Vec<NotificationJob>,
        now_ms: u64,
        report: &mut MonitorRunReport,
    ) -> Vec<(String, ActionExecutionResult)> {
        let mut outcomes = Vec::with_capacity(jobs.len());
        for job in jobs {
            let outcome = self.sink.send(job.payload.clone());
            report.action_runs.push(ActionRun {
                trigger_id: job.payload.trigger_id.clone(),
                action_id: job.action_id.clone(),
                action_name: job.action_name.clone(),
                output: outcome
                    .is_ok()
                    .then(|| (job.payload.subject.clone(), job.payload.message.clone())),
                throttled: false,
                executed_at_ms: now_ms,
                error: outcome.as_ref().err().cloned(),
            });
            let error = outcome.err();
            if error.is_none() {
                report.notifications_sent += 1;
            }
            outcomes.push((
                job.alert_id,
                ActionExecutionResult {
                    action_id: job.action_id,
                    action_name: job.action_name,
                    destination_id: job.destination_id,
                    idempotency_key: Some(job.payload.idempotency_key),
                    throttled: false,
                    success: error.is_none(),
                    error,
                    executed_at_ms: now_ms,
                    throttled_count: 0,
                },
            ));
        }
        outcomes
    }

    fn apply_notification_outcomes_locked(
        state: &mut AlertingState,
        outcomes: Vec<(String, ActionExecutionResult)>,
        clear_throttle_at: Option<u64>,
    ) {
        for (alert_id, result) in outcomes {
            if let Some(sent_at) = clear_throttle_at
                && !result.success
                && result.error.is_some()
            {
                let key = (alert_id.clone(), result.action_id.clone());
                if state.action_last_notification.get(&key) == Some(&sent_at) {
                    state.action_last_notification.remove(&key);
                }
            }
            if let Some(alert) = state
                .alerts
                .iter_mut()
                .find(|alert| alert.id == alert_id && alert.state != AlertState::Deleted)
            {
                alert.record_result(result);
            }
        }
    }

    fn apply_evaluation_locked(
        &self,
        state: &mut AlertingState,
        target: &CommitTarget<'_>,
        triggers: &[Trigger],
        eval: Evaluation,
        scheduled_slot_ms: u64,
        now_ms: u64,
    ) -> (MonitorRunReport, Vec<NotificationJob>) {
        let hooks = self.hooks();
        let result_jsons: Vec<JsonValue> = if eval.raw_results.is_empty() {
            eval.search_results
                .iter()
                .map(SearchResult::to_json)
                .collect()
        } else {
            eval.raw_results.clone()
        };
        let mut report = MonitorRunReport {
            monitor_id: target.id.to_owned(),
            workflow_id: target.workflow_id.map(str::to_owned),
            scheduled_slot_ms,
            executed: eval.error.is_none(),
            alerts_fired: 0,
            alerts_created: 0,
            alerts_completed: 0,
            alerts_error: 0,
            findings_recorded: 0,
            notifications_sent: 0,
            notifications_suppressed: 0,
            search_results: eval.search_results.clone(),
            error: eval.error.clone(),
            raw_results: eval.raw_results.clone(),
            outcomes: eval.outcomes.clone(),
            monitor_name: target.name.to_owned(),
            period_start_ms: eval.period_start_ms,
            period_end_ms: eval.period_end_ms,
            real: target.real,
            action_runs: Vec::new(),
        };

        if let Some(error) = &eval.error {
            let run = state.runs.entry(target.runs_key.to_owned()).or_default();
            run.last_run_ms = now_ms;
            run.last_error = Some(error.clone());
            for alert in &mut state.alerts {
                if alert_target_matches(alert, target)
                    && matches!(alert.state, AlertState::Active | AlertState::Acknowledged)
                {
                    alert.state = AlertState::Error;
                    alert.error = Some(error.clone());
                    report.alerts_error += 1;
                }
            }
            for trigger in triggers.iter().filter(|trigger| trigger.raw.is_some()) {
                let known = state.alerts.iter().any(|alert| {
                    alert_target_matches(alert, target)
                        && alert.trigger_id == trigger.id
                        && alert.state == AlertState::Error
                });
                if known {
                    continue;
                }
                let id = quorix_common::IndexUuid::generate(&mut quorix_common::OsRng::new())
                    .to_string();
                state.alerts.push(Alert {
                    id,
                    monitor_id: target.id.to_owned(),
                    monitor_name: target.name.to_owned(),
                    workflow_id: target.workflow_id.map(str::to_owned),
                    workflow_name: target.workflow_name.map(str::to_owned),
                    trigger_id: trigger.id.clone(),
                    trigger_name: trigger.name.clone(),
                    bucket_key: None,
                    state: AlertState::Error,
                    severity: trigger.severity,
                    start_time: now_ms,
                    last_notification_time: None,
                    acknowledged_time: None,
                    end_time: None,
                    error: Some(error.clone()),
                    action_execution_results: Vec::new(),
                    creator_username: target.creator_username.map(str::to_owned),
                    finding_ids: Vec::new(),
                    real: true,
                    monitor_version: target.version,
                    related_doc_ids: Vec::new(),
                    agg_content: None,
                });
                report.alerts_error += 1;
            }
            return (report, Vec::new());
        }

        for finding in &eval.findings {
            if let Some(existing) = state
                .findings
                .iter_mut()
                .find(|existing| existing.id == finding.id)
            {
                *existing = finding.clone();
            } else {
                state.findings.push(finding.clone());
            }
        }
        report.findings_recorded = eval.findings.len();
        let run = state.runs.entry(target.runs_key.to_owned()).or_default();
        run.last_run_ms = now_ms;
        run.last_error = None;
        if let Some(checkpoints) = &eval.checkpoints {
            run.checkpoints.clone_from(checkpoints);
        }

        let fired_keys: BTreeSet<(String, Option<String>)> = eval
            .fires
            .iter()
            .map(|fire| (fire.trigger.id.clone(), fire.bucket_key.clone()))
            .collect();
        let mut notification_jobs = Vec::new();
        for alert in &mut state.alerts {
            if alert_target_matches(alert, target)
                && (alert.state == AlertState::Error
                    || (!target.keep_unfired
                        && matches!(alert.state, AlertState::Active | AlertState::Acknowledged)))
            {
                let key = (alert.trigger_id.clone(), alert.bucket_key.clone());
                if alert.state == AlertState::Error || !fired_keys.contains(&key) {
                    alert.state = AlertState::Completed;
                    alert.end_time = Some(now_ms);
                    report.alerts_completed += 1;
                }
            }
        }
        for fire in &eval.fires {
            let trigger = &fire.trigger;
            if !triggers.iter().any(|candidate| candidate.id == trigger.id) {
                continue;
            }
            let created_marker = report.alerts_created;
            let existing_index = state.alerts.iter().position(|alert| {
                alert_target_matches(alert, target)
                    && alert.trigger_id == trigger.id
                    && alert.bucket_key == fire.bucket_key
                    && matches!(alert.state, AlertState::Active | AlertState::Acknowledged)
            });
            let alert_index = match existing_index {
                Some(index) => {
                    let alert = &mut state.alerts[index];
                    alert.severity = trigger.severity;
                    alert.monitor_name = target.name.to_owned();
                    alert.trigger_name = trigger.name.clone();
                    alert.error = None;
                    for finding_id in &fire.finding_ids {
                        if !alert.finding_ids.contains(finding_id) {
                            alert.finding_ids.push(finding_id.clone());
                        }
                    }
                    index
                }
                None => {
                    let alert_id =
                        quorix_common::IndexUuid::generate(&mut quorix_common::OsRng::new())
                            .to_string();
                    let alert = Alert {
                        id: alert_id,
                        monitor_id: target.id.to_owned(),
                        monitor_name: target.name.to_owned(),
                        workflow_id: target.workflow_id.map(str::to_owned),
                        workflow_name: target.workflow_name.map(str::to_owned),
                        trigger_id: trigger.id.clone(),
                        trigger_name: trigger.name.clone(),
                        bucket_key: fire.bucket_key.clone(),
                        state: AlertState::Active,
                        severity: trigger.severity,
                        start_time: now_ms,
                        last_notification_time: None,
                        acknowledged_time: None,
                        end_time: None,
                        error: None,
                        action_execution_results: Vec::new(),
                        creator_username: target.creator_username.map(str::to_owned),
                        finding_ids: fire.finding_ids.clone(),
                        real: trigger.raw.is_some(),
                        monitor_version: target.version,
                        related_doc_ids: fire.related_doc_ids.clone(),
                        agg_content: (trigger.raw.is_some() && fire.bucket.is_some())
                            .then(|| real_eval::agg_content(trigger, fire.bucket.as_ref())),
                    };
                    state.alerts.push(alert);
                    report.alerts_created += 1;
                    state.alerts.len() - 1
                }
            };
            report.alerts_fired += 1;
            let created_before = created_marker;
            let alert_id = state.alerts[alert_index].id.clone();
            let alert_json = if trigger.raw.is_some() {
                state.alerts[alert_index].to_real_json()
            } else {
                state.alerts[alert_index].to_json()
            };
            let mut context = build_context(
                target.id,
                target.name,
                target.monitor_type,
                Some(trigger),
                &result_jsons,
                eval.period_start_ms,
                eval.period_end_ms,
                fire.bucket.as_ref(),
                fire.document.as_ref(),
                Some(&alert_json),
            );
            if trigger.raw.is_some() {
                real_eval::extend_context(
                    &mut context,
                    &alert_json,
                    report.alerts_created > created_before,
                );
            }
            let silenced = trigger.raw.is_some()
                && state.alerts[alert_index].state == AlertState::Acknowledged;
            for action in &trigger.actions {
                if silenced {
                    break;
                }
                let key = idempotency_key(target.id, &trigger.id, &action.id, scheduled_slot_ms);
                let window = action.throttle_window_ms();
                let last = state
                    .action_last_notification
                    .get(&(alert_id.clone(), action.id.clone()))
                    .copied();
                let throttled = action.throttle_enabled
                    && window > 0
                    && last.is_some_and(|last_ms| now_ms.saturating_sub(last_ms) < window);
                if throttled {
                    report.notifications_suppressed += 1;
                    report.action_runs.push(ActionRun {
                        trigger_id: trigger.id.clone(),
                        action_id: action.id.clone(),
                        action_name: action.name.clone(),
                        output: None,
                        throttled: true,
                        executed_at_ms: now_ms,
                        error: None,
                    });
                    state.alerts[alert_index].record_result(ActionExecutionResult {
                        action_id: action.id.clone(),
                        action_name: action.name.clone(),
                        destination_id: action.destination_id.clone(),
                        idempotency_key: Some(key),
                        throttled: true,
                        success: false,
                        error: None,
                        executed_at_ms: now_ms,
                        throttled_count: 1,
                    });
                } else {
                    let render = |template: &str| match &hooks {
                        Some(hooks) if trigger.raw.is_some() => hooks
                            .render(template, &context)
                            .unwrap_or_else(|reason| format!("[template error: {reason}]")),
                        _ => render_mustache(template, &context),
                    };
                    let subject = render(&action.subject_template);
                    let message = render(&action.message_template);
                    state
                        .action_last_notification
                        .insert((alert_id.clone(), action.id.clone()), now_ms);
                    state.alerts[alert_index].last_notification_time = Some(now_ms);
                    notification_jobs.push(NotificationJob {
                        alert_id: alert_id.clone(),
                        action_id: action.id.clone(),
                        action_name: action.name.clone(),
                        destination_id: action.destination_id.clone(),
                        payload: NotificationPayload {
                            idempotency_key: key,
                            monitor_id: target.id.to_owned(),
                            trigger_id: trigger.id.clone(),
                            action_id: action.id.clone(),
                            destination_id: action.destination_id.clone(),
                            scheduled_slot_ms,
                            alert_id: alert_id.clone(),
                            severity: trigger.severity,
                            subject,
                            message,
                            sent_at_ms: now_ms,
                        },
                    });
                }
            }
        }
        (report, notification_jobs)
    }

    /// Post-restore hook invoked after snapshot restore.
    ///
    /// When `.opendistro-alerting-config` (or an alerting config index) is restored, all stored
    /// monitors are marked enabled and their `last_update_time_ms` is refreshed so they resume
    /// scheduling cleanly. Returns the number of reactivated monitors.
    pub fn post_restore_reactivate(&self, index_name: &str) -> usize {
        if index_name != ".opendistro-alerting-config"
            && !index_name.starts_with(".opendistro-alerting-")
        {
            return 0;
        }
        let now_ms = self.clock.now_unix_ms();
        let mut state = self.lock_state();
        let mut count = 0usize;
        for monitor in state.monitors.values_mut() {
            monitor.enabled = true;
            monitor.last_updated_time_ms = now_ms;
            count += 1;
        }
        count
    }
}

fn dry_run_report(monitor_id: &str, triggers: &[Trigger], eval: Evaluation) -> DryRunReport {
    let mut previews = Vec::new();
    for trigger in triggers {
        let matching: Vec<&TriggerFire> = eval
            .fires
            .iter()
            .filter(|fire| fire.trigger.id == trigger.id)
            .collect();
        if matching.is_empty() {
            previews.push(TriggerPreview {
                trigger_id: trigger.id.clone(),
                trigger_name: trigger.name.clone(),
                severity: trigger.severity,
                fired: false,
                bucket_key: None,
                finding_ids: Vec::new(),
            });
        } else {
            for fire in matching {
                previews.push(TriggerPreview {
                    trigger_id: trigger.id.clone(),
                    trigger_name: trigger.name.clone(),
                    severity: trigger.severity,
                    fired: true,
                    bucket_key: fire.bucket_key.clone(),
                    finding_ids: fire.finding_ids.clone(),
                });
            }
        }
    }
    DryRunReport {
        monitor_id: monitor_id.to_owned(),
        dry_run: true,
        search_results: eval.search_results,
        triggers: previews,
        findings: eval.findings,
        error: eval.error,
    }
}

fn trigger_metric_value(
    condition: &TriggerCondition,
    total_hits: u64,
    bucket_doc_count: u64,
    findings_count: u64,
) -> f64 {
    match condition {
        TriggerCondition::Threshold { metric, .. } => match metric {
            TriggerMetric::DocCount => total_hits as f64,
            TriggerMetric::BucketDocCount => bucket_doc_count as f64,
            TriggerMetric::DocumentCount => {
                if bucket_doc_count > 0 {
                    bucket_doc_count as f64
                } else {
                    total_hits as f64
                }
            }
            TriggerMetric::FindingCount => findings_count as f64,
        },
        TriggerCondition::PainlessExpression { .. } => total_hits as f64,
    }
}

fn alert_target_matches(alert: &Alert, target: &CommitTarget<'_>) -> bool {
    if let Some(workflow_id) = target.workflow_id {
        alert.workflow_id.as_deref() == Some(workflow_id) && alert.monitor_id == target.id
    } else {
        alert.workflow_id.is_none() && alert.monitor_id == target.id
    }
}

fn check_concurrency(
    index: &str,
    id: &str,
    current_seq_no: u64,
    current_primary_term: u64,
    if_seq_no: Option<u64>,
    if_primary_term: Option<u64>,
) -> QuorixResult<()> {
    if let Some(seq) = if_seq_no
        && seq != current_seq_no
    {
        return Err(QuorixError::VersionConflict {
            index: index.to_owned(),
            index_uuid: None,
            shard: None,
            reason: format!(
                "resource [{id}]: version conflict, required seqNo [{seq}], current seqNo [{current_seq_no}]"
            ),
        });
    }
    if let Some(term) = if_primary_term
        && term != current_primary_term
    {
        return Err(QuorixError::VersionConflict {
            index: index.to_owned(),
            index_uuid: None,
            shard: None,
            reason: format!(
                "resource [{id}]: version conflict, required primary term [{term}], current primary term [{current_primary_term}]"
            ),
        });
    }
    Ok(())
}

fn interval_slot(now_ms: u64, interval_ms: u64) -> u64 {
    now_ms
        .checked_div(interval_ms)
        .map_or(now_ms, |quotient| quotient * interval_ms)
}

fn extract_search_text(query: &JsonValue) -> Option<String> {
    if let Some(monitor_id) = query.get_str("monitor_id") {
        return Some(monitor_id.to_ascii_lowercase());
    }
    if let Some(name) = query.get_str("name") {
        return Some(name.to_ascii_lowercase());
    }
    let inner = query.get("query").unwrap_or(query);
    if let Some(text) = inner.get("query_string").and_then(|q| q.get_str("query")) {
        return Some(text.to_ascii_lowercase());
    }
    if let Some(qs) = inner.get_str("query_string") {
        return Some(qs.to_ascii_lowercase());
    }
    if let Some(match_all) = inner.get("match_all") {
        let _ = match_all;
        return None;
    }
    if let Some(matched) = inner.get("match")
        && let Some(map) = matched.as_object()
    {
        for (field, value) in map {
            if (field == "name" || field == "monitor.name")
                && let Some(text) = value.as_str()
            {
                return Some(text.to_ascii_lowercase());
            }
        }
    }
    None
}
