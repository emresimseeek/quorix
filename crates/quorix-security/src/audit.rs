//! Security audit log pipeline, durable sinks, overflow policies, and 503 fail-closed handling.
//!
//! Non-admin audit events flow through a bounded asynchronous queue drained by a dedicated
//! background dispatcher. When the queue is full because the sink is stalled, the configured
//! [`AuditOverflowPolicy`] governs caller behavior:
//!
//! * [`AuditOverflowPolicy::DropWithMetric`] — drop immediately and increment
//!   `dropped_overflow_events`.
//! * [`AuditOverflowPolicy::Block`] — wait for capacity up to `block_timeout_ms` before returning
//!   [`AuditError::BlockedTimeout`].
//! * [`AuditOverflowPolicy::FailClosed`] — immediately reject with
//!   [`AuditError::FailClosedOverflow`] (`503 security_exception`).
//!
//! Administrative security configuration mutations (`roles`, `rolesmapping`, `internalusers`,
//! `actiongroups`, `tenants`, `securityconfig`, `audit`, `allowlist`, `nodesdn`) never enter the
//! async queue: [`AuditLogger::log_admin_mutation_sync`] writes directly to the primary sink
//! before returning and propagates sink errors fail-closed.

use std::collections::VecDeque;
use std::fmt;
use std::fs::{File, OpenOptions};
use std::future::Future;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::str::FromStr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::task::{Context, Poll, Waker};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use quorix_common::{
    BoxFuture, OpenSearchErrorBody, OpenSearchErrorEnvelope, QuorixError, RootCause,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::config_store::SecurityAuditEvent;

/// Default bounded audit queue capacity (`4096` events).
pub const DEFAULT_AUDIT_QUEUE_CAPACITY: usize = 4096;

/// Default timeout for [`AuditOverflowPolicy::Block`] (`5_000 ms`).
pub const DEFAULT_AUDIT_BLOCK_TIMEOUT_MS: u64 = 5_000;

/// OpenSearch error type emitted when audit logging fails closed.
pub const AUDIT_SECURITY_EXCEPTION_TYPE: &str = "security_exception";

/// HTTP status code emitted when audit logging fails closed.
pub const AUDIT_FAIL_CLOSED_STATUS: u16 = 503;

/// Canonical list of security configuration resource kinds that require synchronous audit
/// durability before a mutation is acknowledged.
pub const ADMIN_MUTATION_RESOURCE_KINDS: &[&str] = &[
    "roles",
    "rolesmapping",
    "internalusers",
    "actiongroups",
    "tenants",
    "securityconfig",
    "audit",
    "allowlist",
    "nodesdn",
];

/// Policy applied when the bounded non-admin audit queue is full.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AuditOverflowPolicy {
    /// Drop the excess event immediately and increment `dropped_overflow_events`.
    #[default]
    DropWithMetric,
    /// Wait for queue capacity up to `block_timeout_ms`, then return
    /// [`AuditError::BlockedTimeout`].
    Block,
    /// Reject the request immediately with [`AuditError::FailClosedOverflow`] (`503
    /// security_exception`).
    FailClosed,
}

impl AuditOverflowPolicy {
    /// Returns the canonical configuration string (`drop_with_metric`, `block`, `fail_closed`).
    #[must_use]
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::DropWithMetric => "drop_with_metric",
            Self::Block => "block",
            Self::FailClosed => "fail_closed",
        }
    }

    /// Parses an `audit.overflow_policy` configuration value.
    pub fn parse(value: &str) -> Result<Self, AuditError> {
        match value.trim().to_ascii_lowercase().as_str() {
            "drop_with_metric" | "dropwithmetric" => Ok(Self::DropWithMetric),
            "block" => Ok(Self::Block),
            "fail_closed" | "failclosed" => Ok(Self::FailClosed),
            other => Err(AuditError::InvalidConfig(format!(
                "unknown audit.overflow_policy [{other}]"
            ))),
        }
    }

    /// Extracts `overflow_policy` from an audit configuration JSON document (`audit.overflow_policy`
    /// or top-level `overflow_policy`), defaulting to [`Self::DropWithMetric`].
    pub fn from_audit_config(config: &Value) -> Result<Self, AuditError> {
        let audit = config.get("audit").unwrap_or(config);
        let raw = audit
            .get("overflow_policy")
            .or_else(|| config.get("overflow_policy"))
            .and_then(Value::as_str);
        match raw {
            Some(value) => Self::parse(value),
            None => Ok(Self::default()),
        }
    }
}

impl FromStr for AuditOverflowPolicy {
    type Err = AuditError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s)
    }
}

impl fmt::Display for AuditOverflowPolicy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// OpenSearch-compatible audit event category.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum AuditCategory {
    /// Successful authentication event.
    Authenticated,
    /// Failed authentication attempt.
    FailedLogin,
    /// Authenticated principal lacked required privileges.
    MissingPrivileges,
    /// Authorized request with granted privileges.
    GrantedPrivileges,
    /// Malformed security headers or transport metadata.
    BadHeaders,
    /// TLS/SSL handshake or certificate exception.
    SslException,
    /// Index read/write lifecycle event.
    IndexEvent,
    /// Administrative security configuration mutation.
    AdminConfigChange,
    /// Compliance audit of document reads.
    ComplianceDocRead,
    /// Compliance audit of document writes.
    ComplianceDocWrite,
}

impl AuditCategory {
    /// Returns the canonical uppercase wire name.
    #[must_use]
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Authenticated => "AUTHENTICATED",
            Self::FailedLogin => "FAILED_LOGIN",
            Self::MissingPrivileges => "MISSING_PRIVILEGES",
            Self::GrantedPrivileges => "GRANTED_PRIVILEGES",
            Self::BadHeaders => "BAD_HEADERS",
            Self::SslException => "SSL_EXCEPTION",
            Self::IndexEvent => "INDEX_EVENT",
            Self::AdminConfigChange => "ADMIN_CONFIG_CHANGE",
            Self::ComplianceDocRead => "COMPLIANCE_DOC_READ",
            Self::ComplianceDocWrite => "COMPLIANCE_DOC_WRITE",
        }
    }
}

/// Sink configuration descriptor (`audit.type`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum AuditSinkKind {
    /// Internal Quorix/OpenSearch audit index writer.
    InternalOpenSearch {
        /// Target audit index pattern (e.g. `"security-auditlog-*"`).
        index_pattern: String,
    },
    /// External OpenSearch cluster bulk endpoint.
    ExternalOpenSearch {
        /// One or more external cluster endpoints.
        endpoints: Vec<String>,
    },
    /// HTTP webhook sink.
    Webhook {
        /// Destination webhook URL.
        url: String,
    },
    /// Append-only JSONL file log.
    FileLog {
        /// Destination file path.
        path: String,
    },
}

/// Error returned by [`AuditLogger`], [`AuditSink`] implementations, and overflow policy handling.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AuditError {
    /// [`AuditOverflowPolicy::Block`] timed out waiting for queue capacity.
    BlockedTimeout,
    /// [`AuditOverflowPolicy::FailClosed`] rejected an event because the queue is full.
    FailClosedOverflow,
    /// Primary or secondary sink write failed.
    Sink(String),
    /// Invalid audit logger configuration.
    InvalidConfig(String),
}

impl AuditError {
    /// Returns the HTTP status code for this error.
    #[must_use]
    pub const fn status_code(&self) -> u16 {
        match self {
            Self::BlockedTimeout | Self::FailClosedOverflow | Self::Sink(_) => {
                AUDIT_FAIL_CLOSED_STATUS
            }
            Self::InvalidConfig(_) => 400,
        }
    }

    /// Returns the canonical OpenSearch `error.type` string for this error.
    #[must_use]
    pub const fn error_type(&self) -> &'static str {
        match self {
            Self::BlockedTimeout | Self::FailClosedOverflow | Self::Sink(_) => {
                AUDIT_SECURITY_EXCEPTION_TYPE
            }
            Self::InvalidConfig(_) => "illegal_argument_exception",
        }
    }

    /// Converts this error into an OpenSearch-compatible error envelope (`503 security_exception`
    /// for fail-closed audit failures).
    #[must_use]
    pub fn to_error_envelope(&self) -> OpenSearchErrorEnvelope {
        OpenSearchErrorEnvelope {
            error: OpenSearchErrorBody::from_root_cause(
                RootCause::new(self.error_type(), self.to_string()),
                None,
            ),
            status: self.status_code(),
        }
    }

    /// Maps this error to a [`QuorixError`], preserving `503` for fail-closed paths.
    #[must_use]
    pub fn to_quorix_error(&self) -> QuorixError {
        if self.status_code() == 400 {
            QuorixError::IllegalArgument {
                reason: self.to_string(),
            }
        } else {
            QuorixError::ServiceUnavailable {
                reason: self.to_string(),
            }
        }
    }
}

impl fmt::Display for AuditError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BlockedTimeout => {
                f.write_str("audit queue blocked timeout: sink did not drain in time")
            }
            Self::FailClosedOverflow => {
                f.write_str("audit queue overflow: request rejected fail-closed")
            }
            Self::Sink(reason) => write!(f, "audit sink write failed: {reason}"),
            Self::InvalidConfig(reason) => write!(f, "invalid audit configuration: {reason}"),
        }
    }
}

impl std::error::Error for AuditError {}

impl From<AuditError> for QuorixError {
    fn from(value: AuditError) -> Self {
        value.to_quorix_error()
    }
}

/// Structured audit record persisted through [`AuditSink`] implementations.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AuditRecord {
    /// Unix epoch timestamp in milliseconds.
    pub timestamp_ms: u64,
    /// Monotonically increasing `security_epoch` observed when recorded.
    pub security_epoch: u64,
    /// Authenticated principal that triggered the event.
    pub principal: String,
    /// Audit event category.
    pub category: AuditCategory,
    /// Operation/action (`PUT`, `PATCH`, `DELETE`, `GET`, ...).
    pub action: String,
    /// Resource kind (e.g. `"roles"`, `"internalusers"`, `"index"`).
    pub resource_kind: String,
    /// Resource identifier (`"*"` for collection/singleton operations).
    pub resource_id: String,
    /// Outcome status (`"OK"`, `"CREATED"`, `"DENIED"`, ...).
    pub status: String,
}

impl AuditRecord {
    /// Creates an audit record stamped with the current wall-clock timestamp.
    #[must_use]
    pub fn new(
        category: AuditCategory,
        principal: impl Into<String>,
        action: impl Into<String>,
        resource_kind: impl Into<String>,
        resource_id: impl Into<String>,
    ) -> Self {
        Self {
            timestamp_ms: now_epoch_millis(),
            security_epoch: 0,
            principal: principal.into(),
            category,
            action: action.into(),
            resource_kind: resource_kind.into(),
            resource_id: resource_id.into(),
            status: "OK".to_owned(),
        }
    }

    /// Sets the `security_epoch`.
    #[must_use]
    pub const fn with_security_epoch(mut self, security_epoch: u64) -> Self {
        self.security_epoch = security_epoch;
        self
    }

    /// Sets the outcome status.
    #[must_use]
    pub fn with_status(mut self, status: impl Into<String>) -> Self {
        self.status = status.into();
        self
    }

    /// Sets the timestamp in Unix epoch milliseconds.
    #[must_use]
    pub const fn with_timestamp_ms(mut self, timestamp_ms: u64) -> Self {
        self.timestamp_ms = timestamp_ms;
        self
    }

    /// Returns `true` when this record targets an administrative security configuration resource
    /// that requires synchronous durable persistence before acknowledging the mutation.
    #[must_use]
    pub fn is_admin_mutation(&self) -> bool {
        let kind = self.resource_kind.trim();
        let canonical = if kind == "distinguishednames" {
            "nodesdn"
        } else {
            kind
        };
        ADMIN_MUTATION_RESOURCE_KINDS.contains(&canonical)
    }
}

impl From<&AuditRecord> for AuditRecord {
    fn from(value: &AuditRecord) -> Self {
        value.clone()
    }
}

impl From<SecurityAuditEvent> for AuditRecord {
    fn from(event: SecurityAuditEvent) -> Self {
        let category = if event.resource_kind == "authtoken" {
            AuditCategory::Authenticated
        } else {
            AuditCategory::AdminConfigChange
        };
        Self {
            timestamp_ms: event.timestamp_ms,
            security_epoch: event.security_epoch,
            principal: event.principal,
            category,
            action: event.action,
            resource_kind: event.resource_kind,
            resource_id: event.resource_id,
            status: event.status,
        }
    }
}

impl From<&SecurityAuditEvent> for AuditRecord {
    fn from(event: &SecurityAuditEvent) -> Self {
        event.clone().into()
    }
}

impl From<&AuditRecord> for SecurityAuditEvent {
    fn from(record: &AuditRecord) -> Self {
        Self {
            timestamp_ms: record.timestamp_ms,
            security_epoch: record.security_epoch,
            principal: record.principal.clone(),
            action: record.action.clone(),
            resource_kind: record.resource_kind.clone(),
            resource_id: record.resource_id.clone(),
            status: record.status.clone(),
        }
    }
}

/// Point-in-time snapshot of [`AuditLogger`] telemetry counters.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AuditStats {
    /// Total events successfully persisted to the primary sink (sync + async).
    pub total_logged: u64,
    /// Admin mutations synchronously persisted directly to the primary sink.
    pub sync_admin_persisted: u64,
    /// Non-admin events dropped due to [`AuditOverflowPolicy::DropWithMetric`].
    pub dropped_overflow_events: u64,
    /// Requests rejected fail-closed due to [`AuditOverflowPolicy::FailClosed`].
    pub fail_closed_rejections: u64,
    /// Sink write failures observed across sync and async paths.
    pub sink_errors: u64,
    /// Current number of non-admin events waiting in the bounded queue.
    pub queue_depth: u64,
}

#[derive(Debug, Default)]
struct AuditCounters {
    total_logged: AtomicU64,
    sync_admin_persisted: AtomicU64,
    dropped_overflow_events: AtomicU64,
    fail_closed_rejections: AtomicU64,
    sink_errors: AtomicU64,
}

/// Result of accepting a non-admin audit event into [`AuditLogger`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AuditLogOutcome {
    /// Event was accepted into the bounded async queue for background persistence.
    Queued,
    /// Admin mutation was persisted synchronously before returning.
    PersistedSync,
    /// Event was dropped immediately due to [`AuditOverflowPolicy::DropWithMetric`].
    DroppedOverflow,
}

/// Pluggable audit event sink.
pub trait AuditSink: Send + Sync {
    /// Returns the sink configuration descriptor.
    fn sink_kind(&self) -> AuditSinkKind {
        AuditSinkKind::InternalOpenSearch {
            index_pattern: "security-auditlog-*".to_owned(),
        }
    }

    /// Durably writes one audit event (synchronous admin path and background dispatcher path).
    fn write_event(&self, event: &AuditRecord) -> Result<(), AuditError>;

    /// Flushes any sink-internal buffers. Default is a no-op.
    fn flush(&self) -> Result<(), AuditError> {
        Ok(())
    }

    /// Async wrapper around [`Self::write_event`] for `BoxFuture` call sites.
    fn write_event_async<'a>(
        &'a self,
        event: &'a AuditRecord,
    ) -> BoxFuture<'a, Result<(), AuditError>> {
        Box::pin(async move { self.write_event(event) })
    }
}

/// Callback invoked by [`InternalIndexAuditSink`] to write into an audit index.
pub type InternalIndexWriter = Arc<dyn Fn(&AuditRecord) -> Result<(), AuditError> + Send + Sync>;

/// In-memory/callback audit sink writing to an internal audit index.
pub struct InternalIndexAuditSink {
    index_pattern: String,
    writer: Option<InternalIndexWriter>,
    events: Mutex<Vec<AuditRecord>>,
}

impl fmt::Debug for InternalIndexAuditSink {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("InternalIndexAuditSink")
            .field("index_pattern", &self.index_pattern)
            .field("has_writer", &self.writer.is_some())
            .field("events", &self.events().len())
            .finish()
    }
}

impl InternalIndexAuditSink {
    /// Creates an in-memory audit sink retaining records in a buffer for inspection/tests.
    #[must_use]
    pub fn new(index_pattern: impl Into<String>) -> Self {
        Self {
            index_pattern: index_pattern.into(),
            writer: None,
            events: Mutex::new(Vec::new()),
        }
    }

    /// Creates a sink that forwards each record to `writer` before buffering it.
    #[must_use]
    pub fn with_writer(index_pattern: impl Into<String>, writer: InternalIndexWriter) -> Self {
        Self {
            index_pattern: index_pattern.into(),
            writer: Some(writer),
            events: Mutex::new(Vec::new()),
        }
    }

    /// Returns the configured audit index pattern.
    #[must_use]
    pub fn index_pattern(&self) -> &str {
        &self.index_pattern
    }

    /// Returns a snapshot of buffered audit events.
    #[must_use]
    pub fn events(&self) -> Vec<AuditRecord> {
        self.events
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Returns the number of buffered events.
    #[must_use]
    pub fn len(&self) -> usize {
        self.events.lock().unwrap_or_else(|e| e.into_inner()).len()
    }

    /// Returns `true` when no events are buffered.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl AuditSink for InternalIndexAuditSink {
    fn sink_kind(&self) -> AuditSinkKind {
        AuditSinkKind::InternalOpenSearch {
            index_pattern: self.index_pattern.clone(),
        }
    }

    fn write_event(&self, event: &AuditRecord) -> Result<(), AuditError> {
        if let Some(writer) = &self.writer {
            writer(event)?;
        }
        self.events
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(event.clone());
        Ok(())
    }
}

/// Append-only JSONL file audit sink with `sync_data` durability for admin mutations.
#[derive(Debug, Clone)]
pub struct FileAuditSink {
    path: PathBuf,
}

impl FileAuditSink {
    /// Creates a file audit sink targeting `path` (parent directories are created on write).
    #[must_use]
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self { path: path.into() }
    }

    /// Returns the destination file path.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Reads and parses all JSONL records currently persisted in the file.
    pub fn read_events(&self) -> Result<Vec<AuditRecord>, AuditError> {
        let raw = std::fs::read_to_string(&self.path)
            .map_err(|err| AuditError::Sink(format!("read {}: {err}", self.path.display())))?;
        let mut out = Vec::new();
        for line in raw.lines().filter(|line| !line.trim().is_empty()) {
            let record: AuditRecord = serde_json::from_str(line)
                .map_err(|err| AuditError::Sink(format!("parse audit JSONL: {err}")))?;
            out.push(record);
        }
        Ok(out)
    }

    fn open_for_append(&self) -> Result<File, AuditError> {
        if let Some(parent) = self.path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).map_err(|err| {
                AuditError::Sink(format!("create dir {}: {err}", parent.display()))
            })?;
        }
        OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.path)
            .map_err(|err| AuditError::Sink(format!("open {}: {err}", self.path.display())))
    }
}

impl AuditSink for FileAuditSink {
    fn sink_kind(&self) -> AuditSinkKind {
        AuditSinkKind::FileLog {
            path: self.path.display().to_string(),
        }
    }

    fn write_event(&self, event: &AuditRecord) -> Result<(), AuditError> {
        let mut line = serde_json::to_string(event)
            .map_err(|err| AuditError::Sink(format!("serialize audit record: {err}")))?;
        line.push('\n');
        let mut file = self.open_for_append()?;
        file.write_all(line.as_bytes())
            .map_err(|err| AuditError::Sink(format!("write {}: {err}", self.path.display())))?;
        if event.is_admin_mutation() {
            quorix_common::durability::sync_data(&file).map_err(|err| {
                AuditError::Sink(format!("sync_data {}: {err}", self.path.display()))
            })?;
        } else {
            file.flush()
                .map_err(|err| AuditError::Sink(format!("flush {}: {err}", self.path.display())))?;
        }
        Ok(())
    }

    fn flush(&self) -> Result<(), AuditError> {
        if self.path.exists() {
            let file = OpenOptions::new()
                .write(true)
                .open(&self.path)
                .map_err(|err| AuditError::Sink(format!("open {}: {err}", self.path.display())))?;
            quorix_common::durability::sync_data(&file).map_err(|err| {
                AuditError::Sink(format!("sync_data {}: {err}", self.path.display()))
            })?;
        }
        Ok(())
    }
}

/// Callback invoked by [`WebhookAuditSink`] to deliver one record to a webhook.
pub type WebhookSender = Arc<dyn Fn(&AuditRecord) -> Result<(), AuditError> + Send + Sync>;

/// Pluggable HTTP webhook audit sink.
pub struct WebhookAuditSink {
    url: String,
    sender: WebhookSender,
}

impl fmt::Debug for WebhookAuditSink {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WebhookAuditSink")
            .field("url", &self.url)
            .finish_non_exhaustive()
    }
}

impl WebhookAuditSink {
    /// Creates a webhook sink with a pluggable HTTP sender callback.
    #[must_use]
    pub fn new(
        url: impl Into<String>,
        sender: impl Fn(&AuditRecord) -> Result<(), AuditError> + Send + Sync + 'static,
    ) -> Self {
        Self {
            url: url.into(),
            sender: Arc::new(sender),
        }
    }

    /// Creates a webhook sink from an existing `Arc` sender callback.
    #[must_use]
    pub fn with_sender(url: impl Into<String>, sender: WebhookSender) -> Self {
        Self {
            url: url.into(),
            sender,
        }
    }

    /// Returns the configured webhook URL.
    #[must_use]
    pub fn url(&self) -> &str {
        &self.url
    }
}

impl AuditSink for WebhookAuditSink {
    fn sink_kind(&self) -> AuditSinkKind {
        AuditSinkKind::Webhook {
            url: self.url.clone(),
        }
    }

    fn write_event(&self, event: &AuditRecord) -> Result<(), AuditError> {
        (self.sender)(event)
    }
}

/// Callback invoked by [`ExternalOpenSearchAuditSink`] to ship a bulk batch to external clusters.
pub type ExternalBulkSender =
    Arc<dyn Fn(&[String], &[AuditRecord]) -> Result<(), AuditError> + Send + Sync>;

/// Pluggable external OpenSearch bulk audit sink.
pub struct ExternalOpenSearchAuditSink {
    endpoints: Vec<String>,
    sender: ExternalBulkSender,
}

impl fmt::Debug for ExternalOpenSearchAuditSink {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ExternalOpenSearchAuditSink")
            .field("endpoints", &self.endpoints)
            .finish_non_exhaustive()
    }
}

impl ExternalOpenSearchAuditSink {
    /// Creates an external OpenSearch audit sink with a pluggable bulk sender callback.
    #[must_use]
    pub fn new(
        endpoints: Vec<String>,
        sender: impl Fn(&[String], &[AuditRecord]) -> Result<(), AuditError> + Send + Sync + 'static,
    ) -> Self {
        Self {
            endpoints,
            sender: Arc::new(sender),
        }
    }

    /// Creates an external OpenSearch audit sink from an existing `Arc` bulk sender callback.
    #[must_use]
    pub fn with_sender(endpoints: Vec<String>, sender: ExternalBulkSender) -> Self {
        Self { endpoints, sender }
    }

    /// Returns the configured external cluster endpoints.
    #[must_use]
    pub fn endpoints(&self) -> &[String] {
        &self.endpoints
    }

    /// Ships a batch of audit records through the bulk sender callback.
    pub fn send_bulk(&self, events: &[AuditRecord]) -> Result<(), AuditError> {
        (self.sender)(&self.endpoints, events)
    }
}

impl AuditSink for ExternalOpenSearchAuditSink {
    fn sink_kind(&self) -> AuditSinkKind {
        AuditSinkKind::ExternalOpenSearch {
            endpoints: self.endpoints.clone(),
        }
    }

    fn write_event(&self, event: &AuditRecord) -> Result<(), AuditError> {
        self.send_bulk(std::slice::from_ref(event))
    }
}

/// Configuration for [`AuditLogger`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AuditLoggerConfig {
    /// Maximum queued non-admin events before the overflow policy engages.
    pub queue_capacity: usize,
    /// Policy applied when the queue is full.
    pub overflow_policy: AuditOverflowPolicy,
    /// Timeout for [`AuditOverflowPolicy::Block`] in milliseconds.
    pub block_timeout_ms: u64,
}

impl Default for AuditLoggerConfig {
    fn default() -> Self {
        Self {
            queue_capacity: DEFAULT_AUDIT_QUEUE_CAPACITY,
            overflow_policy: AuditOverflowPolicy::default(),
            block_timeout_ms: DEFAULT_AUDIT_BLOCK_TIMEOUT_MS,
        }
    }
}

impl AuditLoggerConfig {
    /// Overrides `queue_capacity`.
    #[must_use]
    pub const fn with_queue_capacity(mut self, queue_capacity: usize) -> Self {
        self.queue_capacity = queue_capacity;
        self
    }

    /// Overrides `overflow_policy`.
    #[must_use]
    pub const fn with_overflow_policy(mut self, overflow_policy: AuditOverflowPolicy) -> Self {
        self.overflow_policy = overflow_policy;
        self
    }

    /// Overrides `block_timeout_ms`.
    #[must_use]
    pub const fn with_block_timeout_ms(mut self, block_timeout_ms: u64) -> Self {
        self.block_timeout_ms = block_timeout_ms;
        self
    }

    /// Builds a configuration from an audit JSON config document, reading
    /// `audit.overflow_policy`, optional `queue_capacity`, and optional `block_timeout_ms`.
    pub fn from_audit_config(config: &Value) -> Result<Self, AuditError> {
        let mut out = Self::default();
        let audit = config.get("audit").unwrap_or(config);
        out.overflow_policy = AuditOverflowPolicy::from_audit_config(config)?;
        if let Some(capacity) = audit
            .get("queue_capacity")
            .or_else(|| config.get("queue_capacity"))
            .and_then(Value::as_u64)
        {
            let capacity = usize::try_from(capacity).map_err(|_| {
                AuditError::InvalidConfig("audit.queue_capacity out of range".to_owned())
            })?;
            if capacity == 0 {
                return Err(AuditError::InvalidConfig(
                    "audit.queue_capacity must be >= 1".to_owned(),
                ));
            }
            out.queue_capacity = capacity;
        }
        if let Some(timeout) = audit
            .get("block_timeout_ms")
            .or_else(|| config.get("block_timeout_ms"))
            .and_then(Value::as_u64)
        {
            out.block_timeout_ms = timeout;
        }
        Ok(out)
    }
}

struct QueueInner {
    events: VecDeque<AuditRecord>,
    in_flight: usize,
    closed: bool,
    capacity_waiters: Vec<Waker>,
    flush_waiters: Vec<Waker>,
}

struct QueueShared {
    capacity: usize,
    inner: Mutex<QueueInner>,
    cv: Condvar,
}

impl QueueShared {
    fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.max(1),
            inner: Mutex::new(QueueInner {
                events: VecDeque::new(),
                in_flight: 0,
                closed: false,
                capacity_waiters: Vec::new(),
                flush_waiters: Vec::new(),
            }),
            cv: Condvar::new(),
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, QueueInner> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn depth(&self) -> usize {
        self.lock().events.len()
    }
}

/// Bounded audit queue with background dispatcher and synchronous admin durability.
pub struct AuditLogger {
    config: AuditLoggerConfig,
    primary_sink: Arc<dyn AuditSink>,
    queue: Arc<QueueShared>,
    counters: Arc<AuditCounters>,
}

impl fmt::Debug for AuditLogger {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AuditLogger")
            .field("config", &self.config)
            .field("stats", &self.stats())
            .finish_non_exhaustive()
    }
}

impl AuditLogger {
    /// Creates an audit logger with default capacity (`4096`) and overflow policy using
    /// `primary_sink`.
    #[must_use]
    pub fn new(primary_sink: Arc<dyn AuditSink>) -> Self {
        Self::with_config(primary_sink, AuditLoggerConfig::default())
    }

    /// Creates an audit logger with explicit configuration and starts the background dispatcher.
    #[must_use]
    pub fn with_config(primary_sink: Arc<dyn AuditSink>, config: AuditLoggerConfig) -> Self {
        if config.queue_capacity == 0 {
            panic!("audit queue capacity must be >= 1");
        }
        let queue = Arc::new(QueueShared::new(config.queue_capacity));
        let counters = Arc::new(AuditCounters::default());
        spawn_dispatcher(
            Arc::clone(&queue),
            Arc::clone(&primary_sink),
            Arc::clone(&counters),
        );
        Self {
            config,
            primary_sink,
            queue,
            counters,
        }
    }

    /// Returns the active logger configuration.
    #[must_use]
    pub const fn config(&self) -> &AuditLoggerConfig {
        &self.config
    }

    /// Returns the active overflow policy.
    #[must_use]
    pub const fn overflow_policy(&self) -> AuditOverflowPolicy {
        self.config.overflow_policy
    }

    /// Returns the primary durable sink.
    #[must_use]
    pub fn primary_sink(&self) -> &Arc<dyn AuditSink> {
        &self.primary_sink
    }

    /// Captures a point-in-time telemetry snapshot.
    #[must_use]
    pub fn stats(&self) -> AuditStats {
        AuditStats {
            total_logged: self.counters.total_logged.load(Ordering::Relaxed),
            sync_admin_persisted: self.counters.sync_admin_persisted.load(Ordering::Relaxed),
            dropped_overflow_events: self
                .counters
                .dropped_overflow_events
                .load(Ordering::Relaxed),
            fail_closed_rejections: self.counters.fail_closed_rejections.load(Ordering::Relaxed),
            sink_errors: self.counters.sink_errors.load(Ordering::Relaxed),
            queue_depth: self.queue.depth() as u64,
        }
    }

    /// Alias for [`Self::stats`].
    #[must_use]
    pub fn stats_snapshot(&self) -> AuditStats {
        self.stats()
    }

    /// Returns the number of non-admin events dropped under [`AuditOverflowPolicy::DropWithMetric`].
    #[must_use]
    pub fn dropped_overflow_events(&self) -> u64 {
        self.counters
            .dropped_overflow_events
            .load(Ordering::Relaxed)
    }

    /// Synchronously persists an administrative mutation directly to the primary sink.
    ///
    /// The sink write (and `sync_data` for `FileAuditSink`) completes before this function returns
    /// `Ok(())`. Any sink failure is propagated as [`AuditError::Sink`] and maps to
    /// `503 security_exception`.
    pub fn log_admin_mutation_sync(
        &self,
        record: impl Into<AuditRecord>,
    ) -> Result<(), AuditError> {
        let record = record.into();
        match self.primary_sink.write_event(&record) {
            Ok(()) => {
                self.counters.total_logged.fetch_add(1, Ordering::Relaxed);
                self.counters
                    .sync_admin_persisted
                    .fetch_add(1, Ordering::Relaxed);
                Ok(())
            }
            Err(err) => {
                self.counters.sink_errors.fetch_add(1, Ordering::Relaxed);
                Err(err)
            }
        }
    }

    /// Asynchronously logs an audit record.
    ///
    /// Admin mutations ([`AuditRecord::is_admin_mutation`]) bypass the queue and persist
    /// synchronously to the primary sink. Non-admin events enter the bounded queue and honor the
    /// configured [`AuditOverflowPolicy`].
    pub async fn log_event(
        &self,
        record: impl Into<AuditRecord>,
    ) -> Result<AuditLogOutcome, AuditError> {
        let record = record.into();
        if record.is_admin_mutation() {
            self.log_admin_mutation_sync(&record)?;
            return Ok(AuditLogOutcome::PersistedSync);
        }
        let start = Instant::now();
        let timeout = Duration::from_millis(self.config.block_timeout_ms);
        loop {
            if self.try_push(&record) {
                return Ok(AuditLogOutcome::Queued);
            }
            match self.config.overflow_policy {
                AuditOverflowPolicy::DropWithMetric => {
                    self.counters
                        .dropped_overflow_events
                        .fetch_add(1, Ordering::Relaxed);
                    return Ok(AuditLogOutcome::DroppedOverflow);
                }
                AuditOverflowPolicy::FailClosed => {
                    self.counters
                        .fail_closed_rejections
                        .fetch_add(1, Ordering::Relaxed);
                    return Err(AuditError::FailClosedOverflow);
                }
                AuditOverflowPolicy::Block => {
                    let elapsed = start.elapsed();
                    if elapsed >= timeout {
                        return Err(AuditError::BlockedTimeout);
                    }
                    let deadline = Instant::now() + (timeout - elapsed);
                    let outcome =
                        WaitCapacityOrTimeout::new(Arc::clone(&self.queue), deadline).await;
                    if outcome == WaitOutcome::TimedOut && !self.has_capacity() {
                        return Err(AuditError::BlockedTimeout);
                    }
                }
            }
        }
    }

    /// Synchronous variant of [`Self::log_event`] for sync call sites (e.g. config mutations).
    ///
    /// `Block` uses a condition-variable wait bounded by `block_timeout_ms`.
    pub fn log_event_sync(
        &self,
        record: impl Into<AuditRecord>,
    ) -> Result<AuditLogOutcome, AuditError> {
        let record = record.into();
        if record.is_admin_mutation() {
            self.log_admin_mutation_sync(&record)?;
            return Ok(AuditLogOutcome::PersistedSync);
        }
        if self.try_push(&record) {
            return Ok(AuditLogOutcome::Queued);
        }
        match self.config.overflow_policy {
            AuditOverflowPolicy::DropWithMetric => {
                self.counters
                    .dropped_overflow_events
                    .fetch_add(1, Ordering::Relaxed);
                Ok(AuditLogOutcome::DroppedOverflow)
            }
            AuditOverflowPolicy::FailClosed => {
                self.counters
                    .fail_closed_rejections
                    .fetch_add(1, Ordering::Relaxed);
                Err(AuditError::FailClosedOverflow)
            }
            AuditOverflowPolicy::Block => {
                let deadline = Instant::now() + Duration::from_millis(self.config.block_timeout_ms);
                let mut guard = self.queue.lock();
                loop {
                    if guard.events.len() < self.queue.capacity {
                        guard.events.push_back(record);
                        drop(guard);
                        self.queue.cv.notify_all();
                        return Ok(AuditLogOutcome::Queued);
                    }
                    let now = Instant::now();
                    if now >= deadline {
                        return Err(AuditError::BlockedTimeout);
                    }
                    let remaining = deadline.saturating_duration_since(now);
                    let (next, wait_result) = self
                        .queue
                        .cv
                        .wait_timeout(guard, remaining)
                        .unwrap_or_else(|e| e.into_inner());
                    guard = next;
                    if wait_result.timed_out() && guard.events.len() >= self.queue.capacity {
                        return Err(AuditError::BlockedTimeout);
                    }
                }
            }
        }
    }

    /// Flushes the background dispatcher until every queued non-admin event has been written.
    pub async fn flush(&self) -> Result<(), AuditError> {
        FlushWaiter {
            queue: Arc::clone(&self.queue),
        }
        .await;
        self.primary_sink.flush()
    }

    /// Synchronous variant of [`Self::flush`].
    pub fn flush_sync(&self) -> Result<(), AuditError> {
        let mut guard = self.queue.lock();
        while !(guard.events.is_empty() && guard.in_flight == 0) && !guard.closed {
            guard = self.queue.cv.wait(guard).unwrap_or_else(|e| e.into_inner());
        }
        drop(guard);
        self.primary_sink.flush()
    }

    /// Alias for [`Self::flush_sync`] for synchronous call sites.
    pub fn flush_blocking(&self) -> Result<(), AuditError> {
        self.flush_sync()
    }

    fn has_capacity(&self) -> bool {
        let inner = self.queue.lock();
        inner.events.len() < self.queue.capacity || inner.closed
    }

    fn try_push(&self, record: &AuditRecord) -> bool {
        let mut inner = self.queue.lock();
        if inner.events.len() < self.queue.capacity {
            inner.events.push_back(record.clone());
            drop(inner);
            self.queue.cv.notify_all();
            true
        } else {
            false
        }
    }
}

impl Drop for AuditLogger {
    fn drop(&mut self) {
        let (capacity_waiters, flush_waiters) = {
            let mut inner = self.queue.lock();
            inner.closed = true;
            (
                std::mem::take(&mut inner.capacity_waiters),
                std::mem::take(&mut inner.flush_waiters),
            )
        };
        self.queue.cv.notify_all();
        for waker in capacity_waiters.into_iter().chain(flush_waiters) {
            waker.wake();
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WaitOutcome {
    Capacity,
    TimedOut,
}

struct CapacityWaiter {
    queue: Arc<QueueShared>,
}

impl Future for CapacityWaiter {
    type Output = ();

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<()> {
        let mut inner = self.queue.lock();
        if inner.events.len() < self.queue.capacity || inner.closed {
            Poll::Ready(())
        } else {
            inner.capacity_waiters.push(cx.waker().clone());
            Poll::Pending
        }
    }
}

struct TimerState {
    done: bool,
    waker: Option<Waker>,
}

struct TimerFuture {
    shared: Arc<Mutex<TimerState>>,
}

impl TimerFuture {
    fn new(deadline: Instant) -> Self {
        let shared = Arc::new(Mutex::new(TimerState {
            done: false,
            waker: None,
        }));
        let thread_shared = Arc::clone(&shared);
        let delay = deadline.saturating_duration_since(Instant::now());
        let spawned = std::thread::Builder::new()
            .name("quorix-audit-block-timer".to_owned())
            .spawn(move || {
                if !delay.is_zero() {
                    std::thread::sleep(delay);
                }
                let waker = {
                    let mut state = thread_shared.lock().unwrap_or_else(|e| e.into_inner());
                    state.done = true;
                    state.waker.take()
                };
                if let Some(waker) = waker {
                    waker.wake();
                }
            });
        if spawned.is_err() {
            let mut state = shared.lock().unwrap_or_else(|e| e.into_inner());
            state.done = true;
        }
        Self { shared }
    }
}

impl Future for TimerFuture {
    type Output = ();

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<()> {
        let mut state = self.shared.lock().unwrap_or_else(|e| e.into_inner());
        if state.done {
            Poll::Ready(())
        } else {
            state.waker = Some(cx.waker().clone());
            Poll::Pending
        }
    }
}

struct WaitCapacityOrTimeout {
    waiter: CapacityWaiter,
    timer: TimerFuture,
}

impl WaitCapacityOrTimeout {
    fn new(queue: Arc<QueueShared>, deadline: Instant) -> Self {
        Self {
            waiter: CapacityWaiter { queue },
            timer: TimerFuture::new(deadline),
        }
    }
}

impl Future for WaitCapacityOrTimeout {
    type Output = WaitOutcome;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<WaitOutcome> {
        let this = self.get_mut();
        if Pin::new(&mut this.waiter).poll(cx).is_ready() {
            return Poll::Ready(WaitOutcome::Capacity);
        }
        if Pin::new(&mut this.timer).poll(cx).is_ready() {
            return Poll::Ready(WaitOutcome::TimedOut);
        }
        Poll::Pending
    }
}

struct FlushWaiter {
    queue: Arc<QueueShared>,
}

impl Future for FlushWaiter {
    type Output = ();

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<()> {
        let mut inner = self.queue.lock();
        if (inner.events.is_empty() && inner.in_flight == 0) || inner.closed {
            Poll::Ready(())
        } else {
            inner.flush_waiters.push(cx.waker().clone());
            Poll::Pending
        }
    }
}

fn spawn_dispatcher(
    queue: Arc<QueueShared>,
    sink: Arc<dyn AuditSink>,
    counters: Arc<AuditCounters>,
) {
    let _ = std::thread::Builder::new()
        .name("quorix-audit-dispatcher".to_owned())
        .spawn(move || dispatch_loop(&queue, sink.as_ref(), &counters));
}

fn dispatch_loop(queue: &QueueShared, sink: &dyn AuditSink, counters: &AuditCounters) {
    loop {
        let record = {
            let mut inner = queue.lock();
            loop {
                if let Some(record) = inner.events.pop_front() {
                    inner.in_flight += 1;
                    let waiters = std::mem::take(&mut inner.capacity_waiters);
                    drop(inner);
                    queue.cv.notify_all();
                    for waker in waiters {
                        waker.wake();
                    }
                    break record;
                }
                if inner.closed {
                    let flush_waiters = std::mem::take(&mut inner.flush_waiters);
                    drop(inner);
                    queue.cv.notify_all();
                    for waker in flush_waiters {
                        waker.wake();
                    }
                    return;
                }
                inner = queue.cv.wait(inner).unwrap_or_else(|e| e.into_inner());
            }
        };

        match sink.write_event(&record) {
            Ok(()) => {
                counters.total_logged.fetch_add(1, Ordering::Relaxed);
            }
            Err(_) => {
                counters.sink_errors.fetch_add(1, Ordering::Relaxed);
            }
        }

        let flush_waiters = {
            let mut inner = queue.lock();
            inner.in_flight = inner.in_flight.saturating_sub(1);
            if inner.events.is_empty() && inner.in_flight == 0 {
                std::mem::take(&mut inner.flush_waiters)
            } else {
                Vec::new()
            }
        };
        queue.cv.notify_all();
        for waker in flush_waiters {
            waker.wake();
        }
    }
}

fn now_epoch_millis() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overflow_policy_parses_config_strings() {
        assert_eq!(
            AuditOverflowPolicy::parse("drop_with_metric").unwrap(),
            AuditOverflowPolicy::DropWithMetric
        );
        assert_eq!(
            AuditOverflowPolicy::parse("block").unwrap(),
            AuditOverflowPolicy::Block
        );
        assert_eq!(
            AuditOverflowPolicy::parse("fail_closed").unwrap(),
            AuditOverflowPolicy::FailClosed
        );
        assert!(AuditOverflowPolicy::parse("bogus").is_err());
        let cfg = serde_json::json!({"audit": {"overflow_policy": "fail_closed"}});
        assert_eq!(
            AuditOverflowPolicy::from_audit_config(&cfg).unwrap(),
            AuditOverflowPolicy::FailClosed
        );
        assert_eq!(AuditOverflowPolicy::FailClosed.as_str(), "fail_closed");
        assert_eq!(
            serde_json::to_string(&AuditOverflowPolicy::DropWithMetric).unwrap(),
            "\"drop_with_metric\""
        );
    }

    #[test]
    fn admin_mutation_classification_and_record_roundtrip() {
        for kind in ADMIN_MUTATION_RESOURCE_KINDS {
            let record =
                AuditRecord::new(AuditCategory::AdminConfigChange, "admin", "PUT", *kind, "*");
            assert!(record.is_admin_mutation(), "{kind} must be admin");
        }
        let dns = AuditRecord::new(
            AuditCategory::AdminConfigChange,
            "admin",
            "PUT",
            "distinguishednames",
            "cluster1",
        );
        assert!(dns.is_admin_mutation());
        for kind in ["cache", "authtoken", "migrate", "index"] {
            let record = AuditRecord::new(AuditCategory::IndexEvent, "admin", "POST", kind, "*");
            assert!(!record.is_admin_mutation(), "{kind} must not be admin");
        }
        let event = SecurityAuditEvent {
            timestamp_ms: 42,
            security_epoch: 7,
            principal: "alice".to_owned(),
            action: "PUT".to_owned(),
            resource_kind: "roles".to_owned(),
            resource_id: "admin".to_owned(),
            status: "CREATED".to_owned(),
        };
        let record = AuditRecord::from(&event);
        assert_eq!(record.security_epoch, 7);
        assert_eq!(record.category, AuditCategory::AdminConfigChange);
        assert!(record.is_admin_mutation());
        assert_eq!(SecurityAuditEvent::from(&record), event);
    }
}
