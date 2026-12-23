//! OpenSearch Alerting plugin: monitors, triggers, alert lifecycle, throttling, Mustache message
//! templates, composites/workflows, destinations/email allowlists, findings, and all REST ops.

#![deny(unsafe_code)]

pub mod backend;
pub mod engine;
pub mod json;
pub mod monitor;
pub mod real;
pub mod router;

pub use backend::{
    AlertDocument, AlertingSearchBackend, BucketEntry, DocLevelRun, DocMatch,
    InMemoryAlertingBackend, SearchHit, SearchRequest, SearchResult, glob_matches, query_matches,
};
pub use engine::{
    ActionExecutionResult, ActionRun, AggOutcome, Alert, AlertState, AlertingEngine,
    AlertingScriptHooks, DryRunReport, Finding, InMemoryNotificationSink, MonitorPutResult,
    MonitorRunOutcome, MonitorRunReport, NotificationPayload, NotificationSink, ResourceKind,
    ResourcePutResult, RunInfo, ScheduleEntry, StoredResource, TriggerOutcome, TriggerPreview,
    WorkflowPutResult, WorkflowRunOutcome, idempotency_key,
};
pub use json::{JsonValue, parse_json};
pub use monitor::{
    Action, ComparisonOp, CompositeCondition, DEFAULT_SCHEDULE_INTERVAL_MS, Monitor, MonitorType,
    Trigger, TriggerCondition, TriggerMetric, Workflow, build_context, evaluate_condition,
    format_epoch_ms_iso8601, lookup_path, match_all_query, parse_json_body, render_mustache,
    trigger_to_json,
};
pub use real::{BucketSpec, DocQuery, MonitorInput, RealMonitor, Schedule, TriggerKind};
pub use router::{ALERTING_API_OPERATIONS, AlertingPluginRouter};
