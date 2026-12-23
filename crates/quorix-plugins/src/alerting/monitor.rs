//! Alerting monitor, trigger, action, workflow data model plus Mustache rendering and a
//! deterministic Painless-style condition evaluator.

#![deny(unsafe_code)]

use std::collections::BTreeMap;

use quorix_common::SecurityContext;

use super::json::{JsonValue, parse_json};
use super::real::{
    BucketSpec, RealMonitor, Schedule, TriggerKind, parse_monitor, parse_trigger, render_monitor,
};

/// Default schedule interval used when a monitor omits an explicit schedule.
pub const DEFAULT_SCHEDULE_INTERVAL_MS: u64 = 60_000;

/// Monitor execution strategy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MonitorType {
    /// Runs a query and evaluates triggers on the aggregate hit count.
    QueryLevel,
    /// Runs a query grouped by a bucket field and evaluates triggers per bucket.
    BucketLevel,
    /// Runs a query and emits a [`Finding`](super::engine::Finding) for every matching document.
    DocumentLevel,
    /// Chains delegate monitors with an AND/OR/chained condition.
    Composite,
}

impl MonitorType {
    /// Returns the wire name used in monitor JSON.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::QueryLevel => "query_level_monitor",
            Self::BucketLevel => "bucket_level_monitor",
            Self::DocumentLevel => "doc_level_monitor",
            Self::Composite => "composite_monitor",
        }
    }

    /// Parses a monitor type wire name.
    #[must_use]
    pub fn parse(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "query_level_monitor" | "cluster_metrics_monitor" | "query_level" | "query" => {
                Some(Self::QueryLevel)
            }
            "bucket_level_monitor" | "bucket_level" | "bucket" => Some(Self::BucketLevel),
            "doc_level_monitor" | "document_level_monitor" | "document_level" | "document" => {
                Some(Self::DocumentLevel)
            }
            "composite_monitor" | "composite" | "workflow" => Some(Self::Composite),
            _ => None,
        }
    }
}

/// Delegate aggregation mode for composite monitors and workflows.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CompositeCondition {
    /// Every delegate monitor must fire.
    All,
    /// At least one delegate monitor must fire.
    Any,
    /// Every delegate must fire in order and produce chained findings.
    Chained,
}

impl CompositeCondition {
    /// Returns the wire name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::All => "all",
            Self::Any => "any",
            Self::Chained => "chained",
        }
    }

    /// Parses a composite condition.
    #[must_use]
    pub fn parse(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "all" | "and" => Some(Self::All),
            "any" | "or" => Some(Self::Any),
            "chained" | "chain" => Some(Self::Chained),
            _ => None,
        }
    }
}

/// Metric compared by a structured trigger threshold.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TriggerMetric {
    /// Total hits returned by the monitor query.
    DocCount,
    /// Document count of the current bucket.
    BucketDocCount,
    /// Findings emitted for the current document.
    DocumentCount,
    /// Total findings produced by a monitor or delegate chain.
    FindingCount,
}

impl TriggerMetric {
    /// Returns the wire name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::DocCount => "doc_count",
            Self::BucketDocCount => "bucket_doc_count",
            Self::DocumentCount => "document_count",
            Self::FindingCount => "finding_count",
        }
    }

    /// Parses a metric name.
    #[must_use]
    pub fn parse(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "doc_count" | "hits" | "hits.total" | "hits.total.value" => Some(Self::DocCount),
            "bucket_doc_count" | "bucket.doc_count" | "bucket_count" => Some(Self::BucketDocCount),
            "document_count" | "document.doc_count" => Some(Self::DocumentCount),
            "finding_count" | "findings" | "findings.count" => Some(Self::FindingCount),
            _ => None,
        }
    }
}

/// Structured comparison operator.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ComparisonOp {
    /// Greater than.
    Gt,
    /// Greater than or equal.
    Gte,
    /// Less than.
    Lt,
    /// Less than or equal.
    Lte,
    /// Equal.
    Eq,
    /// Not equal.
    Ne,
}

impl ComparisonOp {
    /// Parses a comparison operator.
    #[must_use]
    pub fn parse(value: &str) -> Option<Self> {
        match value.trim() {
            ">" | "gt" => Some(Self::Gt),
            ">=" | "gte" => Some(Self::Gte),
            "<" | "lt" => Some(Self::Lt),
            "<=" | "lte" => Some(Self::Lte),
            "==" | "=" | "eq" => Some(Self::Eq),
            "!=" | "ne" => Some(Self::Ne),
            _ => None,
        }
    }

    /// Evaluates this operator against `left` and `right`.
    #[must_use]
    pub fn apply(self, left: f64, right: f64) -> bool {
        match self {
            Self::Gt => left > right,
            Self::Gte => left >= right,
            Self::Lt => left < right,
            Self::Lte => left <= right,
            Self::Eq => (left - right).abs() < f64::EPSILON,
            Self::Ne => (left - right).abs() >= f64::EPSILON,
        }
    }
}

/// Trigger predicate evaluated for a monitor run.
#[derive(Debug, Clone, PartialEq)]
pub enum TriggerCondition {
    /// Structured threshold against one of the supported metrics.
    Threshold {
        /// Metric compared.
        metric: TriggerMetric,
        /// Comparison operator.
        operator: ComparisonOp,
        /// Threshold value.
        value: f64,
    },
    /// Painless-style expression evaluated by the deterministic expression engine.
    PainlessExpression {
        /// Expression source, e.g. `ctx.results.0.hits.total.value > 10`.
        source: String,
    },
}

/// Notification action attached to a trigger.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Action {
    /// Stable action identifier.
    pub id: String,
    /// Human-readable action name.
    pub name: String,
    /// Destination identifier used for notification routing.
    pub destination_id: String,
    /// Mustache subject template.
    pub subject_template: String,
    /// Mustache message template.
    pub message_template: String,
    /// Whether throttling is enabled for this action.
    pub throttle_enabled: bool,
    /// Throttle window value (paired with `throttle_unit`).
    pub throttle_value: u64,
    /// Throttle unit (`SECONDS`, `MINUTES`, `HOURS`, `DAYS`).
    pub throttle_unit: String,
}

impl Action {
    /// Returns the throttle window in milliseconds (`0` when throttling is disabled).
    #[must_use]
    pub fn throttle_window_ms(&self) -> u64 {
        if !self.throttle_enabled || self.throttle_value == 0 {
            return 0;
        }
        let multiplier = match self.throttle_unit.trim().to_ascii_uppercase().as_str() {
            "MILLISECOND" | "MILLISECONDS" | "MS" => 1,
            "SECOND" | "SECONDS" | "S" => 1_000,
            "MINUTE" | "MINUTES" | "MIN" | "M" => 60_000,
            "HOUR" | "HOURS" | "H" => 3_600_000,
            "DAY" | "DAYS" | "D" => 86_400_000,
            _ => 60_000,
        };
        self.throttle_value.saturating_mul(multiplier)
    }
}

/// Trigger binding a condition to one or more notification actions.
#[derive(Debug, Clone, PartialEq)]
pub struct Trigger {
    /// Stable trigger identifier.
    pub id: String,
    /// Human-readable trigger name.
    pub name: String,
    /// Alert severity (`1..=5`).
    pub severity: u8,
    /// Trigger predicate.
    pub condition: TriggerCondition,
    /// Actions fired when the predicate matches.
    pub actions: Vec<Action>,
    /// Kind of the trigger.
    pub kind: TriggerKind,
    /// Condition of a bucket-level trigger.
    pub bucket: Option<BucketSpec>,
    /// Stored document of a trigger in the format of OpenSearch.
    pub raw: Option<JsonValue>,
}

impl Trigger {
    /// Creates a trigger with the default DocCount threshold `> 0`.
    #[must_use]
    pub fn new(id: impl Into<String>, name: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            name: name.into(),
            severity: 1,
            condition: TriggerCondition::Threshold {
                metric: TriggerMetric::DocCount,
                operator: ComparisonOp::Gt,
                value: 0.0,
            },
            actions: Vec::new(),
            kind: TriggerKind::Query,
            bucket: None,
            raw: None,
        }
    }
}

/// Alerting monitor definition stored in the system index.
#[derive(Debug, Clone, PartialEq)]
pub struct Monitor {
    /// Stable monitor identifier.
    pub id: String,
    /// Human-readable monitor name.
    pub name: String,
    /// Monitor execution strategy.
    pub monitor_type: MonitorType,
    /// Whether scheduled execution is enabled.
    pub enabled: bool,
    /// Schedule interval in milliseconds.
    pub schedule_interval_ms: u64,
    /// When the monitor runs.
    pub schedule: Schedule,
    /// The monitor document in the format of OpenSearch, when it was written in that format.
    pub real: Option<RealMonitor>,
    /// Index patterns searched by the monitor.
    pub indices: Vec<String>,
    /// Query DSL request body (`match_all` when omitted).
    pub query: JsonValue,
    /// Field used to group buckets for bucket-level monitors.
    pub bucket_field: Option<String>,
    /// Triggers evaluated for this monitor.
    pub triggers: Vec<Trigger>,
    /// Delegate monitor identifiers for composite monitors.
    pub delegate_monitor_ids: Vec<String>,
    /// Composite delegate aggregation condition.
    pub composite_condition: CompositeCondition,
    /// Immutable creator security context snapshot.
    pub creator: SecurityContext,
    /// Optimistic concurrency sequence number.
    pub seq_no: u64,
    /// Optimistic concurrency primary term.
    pub primary_term: u64,
    /// Last update timestamp in Unix epoch milliseconds.
    pub last_updated_time_ms: u64,
}

impl Monitor {
    /// Creates an empty monitor with default metadata.
    #[must_use]
    pub fn new(
        id: impl Into<String>,
        name: impl Into<String>,
        monitor_type: MonitorType,
        creator: &SecurityContext,
    ) -> Self {
        Self {
            id: id.into(),
            name: name.into(),
            monitor_type,
            enabled: true,
            schedule_interval_ms: DEFAULT_SCHEDULE_INTERVAL_MS,
            schedule: Schedule::Period {
                interval: 1,
                unit: "MINUTES".to_owned(),
            },
            real: None,
            indices: vec!["*".to_owned()],
            query: match_all_query(),
            bucket_field: None,
            triggers: Vec::new(),
            delegate_monitor_ids: Vec::new(),
            composite_condition: CompositeCondition::All,
            creator: creator.clone(),
            seq_no: 0,
            primary_term: 1,
            last_updated_time_ms: 0,
        }
    }

    /// Validates structural invariants.
    ///
    /// # Errors
    ///
    /// Returns a human-readable validation error.
    pub fn validate(&self) -> Result<(), String> {
        if self.id.trim().is_empty() {
            return Err("monitor id must not be empty".to_owned());
        }
        if self.name.trim().is_empty() {
            return Err("monitor name must not be empty".to_owned());
        }
        if self.schedule_interval_ms == 0 {
            return Err("schedule_interval_ms must be greater than zero".to_owned());
        }
        if self.monitor_type == MonitorType::BucketLevel
            && self.bucket_field.is_none()
            && self.real.is_none()
        {
            return Err("bucket_level monitors require a bucket_field".to_owned());
        }
        if self.monitor_type == MonitorType::Composite
            && self.delegate_monitor_ids.is_empty()
            && self.real.is_none()
        {
            return Err("composite monitors require at least one delegate monitor id".to_owned());
        }
        for trigger in &self.triggers {
            if trigger.id.trim().is_empty() {
                return Err("trigger id must not be empty".to_owned());
            }
            if !(1..=5).contains(&trigger.severity) {
                return Err(format!(
                    "trigger [{}] severity {} must be within 1..=5",
                    trigger.id, trigger.severity
                ));
            }
        }
        Ok(())
    }

    /// Parses a monitor from a request JSON body, forcing the creator context to `creator`.
    ///
    /// # Errors
    ///
    /// Returns a human-readable parse error for malformed monitor payloads.
    pub fn from_request(
        id_hint: Option<&str>,
        body: &JsonValue,
        creator: &SecurityContext,
        now_ms: u64,
    ) -> Result<Self, String> {
        let source = body.get("monitor").unwrap_or(body);
        if source.as_object().is_none() {
            return Err("monitor payload must be a JSON object".to_owned());
        }
        let id = id_hint
            .map(str::to_owned)
            .or_else(|| source.get_str("monitor_id").map(str::to_owned))
            .or_else(|| source.get_str("id").map(str::to_owned))
            .unwrap_or_default();
        let name = source
            .get_str("name")
            .map(str::to_owned)
            .unwrap_or_else(|| id.clone());

        let monitor_type_text = source
            .get_str("monitor_type")
            .or_else(|| source.get_str("type"));
        let delegate_ids = parse_string_array(source.get("delegate_monitor_ids"))
            .or_else(|| parse_string_array(source.get("monitor_ids")))
            .unwrap_or_default();
        let monitor_type = match monitor_type_text {
            Some(text) => MonitorType::parse(text)
                .ok_or_else(|| format!("unsupported monitor type `{text}`"))?,
            None if !delegate_ids.is_empty() => MonitorType::Composite,
            None => MonitorType::QueryLevel,
        };

        if source.get("inputs").and_then(JsonValue::as_array).is_some() {
            let seed = format!("{id}:{name}:{now_ms}");
            let parsed = parse_monitor(source, monitor_type, &seed, now_ms, None)?;
            let monitor = Self {
                id,
                name,
                monitor_type,
                enabled: parsed.enabled,
                schedule_interval_ms: parsed.schedule.interval_ms(),
                schedule: parsed.schedule,
                real: Some(parsed.real),
                indices: parsed.indices,
                query: parsed.query,
                bucket_field: None,
                triggers: parsed.triggers,
                delegate_monitor_ids: Vec::new(),
                composite_condition: CompositeCondition::All,
                creator: creator.clone(),
                seq_no: 0,
                primary_term: 1,
                last_updated_time_ms: now_ms,
            };
            return Ok(monitor);
        }
        let enabled = source.get_bool("enabled").unwrap_or(true);
        let schedule_interval_ms = parse_schedule_interval_ms(source)?;
        let indices = parse_monitor_indices(source)?;
        let query = parse_monitor_query(source);
        let bucket_field = source
            .get_str("bucket_field")
            .or_else(|| {
                source
                    .get("bucket")
                    .and_then(|bucket| bucket.get_str("field"))
            })
            .map(str::to_owned);
        let composite_condition = source
            .get_str("composite_condition")
            .and_then(CompositeCondition::parse)
            .unwrap_or(CompositeCondition::All);
        let triggers = parse_triggers(source.get("triggers"))?;

        // Ignore any caller-supplied creator/security fields: the router binds the authenticated
        // SecurityContext snapshot to prevent privilege escalation.
        let _ = source.get("creator_security_context");

        let monitor = Self {
            id,
            name,
            monitor_type,
            enabled,
            schedule_interval_ms,
            schedule: Schedule::Period {
                interval: schedule_interval_ms,
                unit: "MILLISECONDS".to_owned(),
            },
            real: None,
            indices,
            query,
            bucket_field,
            triggers,
            delegate_monitor_ids: delegate_ids,
            composite_condition,
            creator: creator.clone(),
            seq_no: 0,
            primary_term: 1,
            last_updated_time_ms: now_ms,
        };
        monitor.validate()?;
        Ok(monitor)
    }

    /// Serializes this monitor into an OpenSearch-compatible JSON view.
    #[must_use]
    pub fn to_json(&self) -> JsonValue {
        if let Some(real) = &self.real {
            return render_monitor(
                real,
                &self.schedule,
                self.enabled,
                self.last_updated_time_ms,
                &self.creator.principal.username,
                &self.creator.principal.roles,
            );
        }
        let mut obj = JsonValue::object();
        obj.insert("id", JsonValue::string(&self.id));
        obj.insert("name", JsonValue::string(&self.name));
        obj.insert(
            "monitor_type",
            JsonValue::string(self.monitor_type.as_str()),
        );
        obj.insert("type", JsonValue::string(self.monitor_type.as_str()));
        obj.insert("enabled", JsonValue::Bool(self.enabled));
        obj.insert(
            "schedule_interval_ms",
            JsonValue::u64(self.schedule_interval_ms),
        );
        obj.insert(
            "indices",
            JsonValue::Array(self.indices.iter().map(JsonValue::string).collect()),
        );
        obj.insert("query", self.query.clone());
        if let Some(field) = &self.bucket_field {
            obj.insert("bucket_field", JsonValue::string(field));
        }
        obj.insert(
            "triggers",
            JsonValue::Array(self.triggers.iter().map(trigger_to_json).collect()),
        );
        if !self.delegate_monitor_ids.is_empty() {
            obj.insert(
                "delegate_monitor_ids",
                JsonValue::Array(
                    self.delegate_monitor_ids
                        .iter()
                        .map(JsonValue::string)
                        .collect(),
                ),
            );
            obj.insert(
                "composite_condition",
                JsonValue::string(self.composite_condition.as_str()),
            );
        }
        obj.insert("seq_no", JsonValue::u64(self.seq_no));
        obj.insert("primary_term", JsonValue::u64(self.primary_term));
        obj.insert(
            "last_updated_time_ms",
            JsonValue::u64(self.last_updated_time_ms),
        );
        let mut creator = JsonValue::object();
        creator.insert(
            "username",
            JsonValue::string(&self.creator.principal.username),
        );
        creator.insert("tenant", JsonValue::string(tenant_wire_name(&self.creator)));
        obj.insert("creator", creator);
        obj
    }
}

fn tenant_wire_name(sec: &SecurityContext) -> String {
    match &sec.tenant {
        quorix_common::Tenant::Global => "global".to_owned(),
        quorix_common::Tenant::Private => format!("private:{}", sec.principal.username),
        quorix_common::Tenant::Custom(name) => name.clone(),
    }
}

/// Alerting workflow definition chaining delegate monitors with its own triggers.
#[derive(Debug, Clone, PartialEq)]
pub struct Workflow {
    /// Stable workflow identifier.
    pub id: String,
    /// Human-readable workflow name.
    pub name: String,
    /// Whether scheduled execution is enabled.
    pub enabled: bool,
    /// Schedule interval in milliseconds.
    pub schedule_interval_ms: u64,
    /// When the workflow runs.
    pub schedule: Schedule,
    /// The workflow document in the format of OpenSearch, when it was written in that format.
    pub real_body: Option<JsonValue>,
    /// Moment the workflow was enabled.
    pub enabled_time_ms: u64,
    /// Delegate monitor identifiers.
    pub monitor_ids: Vec<String>,
    /// Delegate aggregation condition.
    pub condition: CompositeCondition,
    /// Workflow-level triggers.
    pub triggers: Vec<Trigger>,
    /// Immutable creator security context snapshot.
    pub creator: SecurityContext,
    /// Optimistic concurrency sequence number.
    pub seq_no: u64,
    /// Optimistic concurrency primary term.
    pub primary_term: u64,
    /// Last update timestamp in Unix epoch milliseconds.
    pub last_updated_time_ms: u64,
}

impl Workflow {
    /// Creates a workflow with default metadata.
    #[must_use]
    pub fn new(id: impl Into<String>, name: impl Into<String>, creator: &SecurityContext) -> Self {
        Self {
            id: id.into(),
            name: name.into(),
            enabled: true,
            schedule_interval_ms: DEFAULT_SCHEDULE_INTERVAL_MS,
            schedule: Schedule::Period {
                interval: 1,
                unit: "MINUTES".to_owned(),
            },
            real_body: None,
            enabled_time_ms: 0,
            monitor_ids: Vec::new(),
            condition: CompositeCondition::All,
            triggers: Vec::new(),
            creator: creator.clone(),
            seq_no: 0,
            primary_term: 1,
            last_updated_time_ms: 0,
        }
    }

    /// Validates structural invariants.
    ///
    /// # Errors
    ///
    /// Returns a human-readable validation error.
    pub fn validate(&self) -> Result<(), String> {
        if self.id.trim().is_empty() {
            return Err("workflow id must not be empty".to_owned());
        }
        if self.name.trim().is_empty() {
            return Err("workflow name must not be empty".to_owned());
        }
        if self.schedule_interval_ms == 0 {
            return Err("schedule_interval_ms must be greater than zero".to_owned());
        }
        if self.monitor_ids.is_empty() {
            return Err("workflow must reference at least one monitor".to_owned());
        }
        for trigger in &self.triggers {
            if trigger.id.trim().is_empty() {
                return Err("workflow trigger id must not be empty".to_owned());
            }
            if !(1..=5).contains(&trigger.severity) {
                return Err(format!(
                    "workflow trigger [{}] severity {} must be within 1..=5",
                    trigger.id, trigger.severity
                ));
            }
        }
        Ok(())
    }

    /// Parses a workflow from request JSON, forcing creator context to `creator`.
    ///
    /// # Errors
    ///
    /// Returns a human-readable parse error.
    pub fn from_request(
        id_hint: Option<&str>,
        body: &JsonValue,
        creator: &SecurityContext,
        now_ms: u64,
    ) -> Result<Self, String> {
        let source = body.get("workflow").unwrap_or(body);
        if source.as_object().is_none() {
            return Err("workflow payload must be a JSON object".to_owned());
        }
        let id = id_hint
            .map(str::to_owned)
            .or_else(|| source.get_str("workflow_id").map(str::to_owned))
            .or_else(|| source.get_str("id").map(str::to_owned))
            .unwrap_or_default();
        let name = source
            .get_str("name")
            .map(str::to_owned)
            .unwrap_or_else(|| id.clone());
        if source.get("inputs").and_then(JsonValue::as_array).is_some() {
            return Self::from_real_request(id, name, source, creator, now_ms);
        }
        let enabled = source.get_bool("enabled").unwrap_or(true);
        let schedule_interval_ms = parse_schedule_interval_ms(source)?;
        let monitor_ids = parse_string_array(source.get("monitor_ids"))
            .or_else(|| parse_string_array(source.get("delegate_monitor_ids")))
            .unwrap_or_default();
        let condition = source
            .get_str("condition")
            .and_then(CompositeCondition::parse)
            .or_else(|| {
                source
                    .get_str("composite_condition")
                    .and_then(CompositeCondition::parse)
            })
            .unwrap_or(CompositeCondition::All);
        let triggers = parse_triggers(source.get("triggers"))?;
        let workflow = Self {
            id,
            name,
            enabled,
            schedule_interval_ms,
            schedule: Schedule::Period {
                interval: schedule_interval_ms,
                unit: "MILLISECONDS".to_owned(),
            },
            real_body: None,
            enabled_time_ms: 0,
            monitor_ids,
            condition,
            triggers,
            creator: creator.clone(),
            seq_no: 0,
            primary_term: 1,
            last_updated_time_ms: now_ms,
        };
        workflow.validate()?;
        Ok(workflow)
    }

    fn from_real_request(
        id: String,
        name: String,
        source: &JsonValue,
        creator: &SecurityContext,
        now_ms: u64,
    ) -> Result<Self, String> {
        let schedule = Schedule::parse(
            source
                .get("schedule")
                .ok_or_else(|| "schedule is required".to_owned())?,
        )?;
        let delegates = source
            .get("inputs")
            .and_then(JsonValue::as_array)
            .and_then(|inputs| inputs.first())
            .and_then(|input| input.get("composite_input"))
            .and_then(|input| input.get("sequence"))
            .and_then(|sequence| sequence.get("delegates"))
            .and_then(JsonValue::as_array)
            .ok_or_else(|| "a workflow needs composite_input.sequence.delegates".to_owned())?;
        let mut ordered: Vec<(u64, String)> = Vec::new();
        for (position, delegate) in delegates.iter().enumerate() {
            let monitor_id = delegate
                .get_str("monitor_id")
                .ok_or_else(|| "a delegate needs monitor_id".to_owned())?;
            let order = delegate.get_u64("order").unwrap_or(position as u64 + 1);
            ordered.push((order, monitor_id.to_owned()));
        }
        ordered.sort();
        let seed = format!("{id}:{name}:{now_ms}");
        let mut triggers = Vec::new();
        let mut documents = Vec::new();
        for (position, item) in source
            .get("triggers")
            .and_then(JsonValue::as_array)
            .unwrap_or(&[])
            .iter()
            .enumerate()
        {
            let (trigger, document) =
                parse_trigger(item, &seed, position, &[TriggerKind::Chained])?;
            triggers.push(trigger);
            documents.push(document);
        }
        let enabled = source.get_bool("enabled").unwrap_or(true);
        let mut body = source.clone();
        body.insert("type", JsonValue::string("workflow"));
        body.insert("schema_version", JsonValue::u64(0));
        body.insert("enabled", JsonValue::Bool(enabled));
        body.insert("triggers", JsonValue::Array(documents));
        let workflow = Self {
            id,
            name,
            enabled,
            schedule_interval_ms: schedule.interval_ms(),
            schedule,
            real_body: Some(body),
            enabled_time_ms: now_ms,
            monitor_ids: ordered.into_iter().map(|(_, id)| id).collect(),
            condition: CompositeCondition::Chained,
            triggers,
            creator: creator.clone(),
            seq_no: 0,
            primary_term: 1,
            last_updated_time_ms: now_ms,
        };
        Ok(workflow)
    }

    /// Serializes this workflow into JSON.
    #[must_use]
    pub fn to_json(&self) -> JsonValue {
        if let Some(body) = &self.real_body {
            let mut body = body.clone();
            body.insert("schedule", self.schedule.to_json());
            body.insert("enabled", JsonValue::Bool(self.enabled));
            body.insert(
                "enabled_time",
                if self.enabled {
                    JsonValue::u64(self.enabled_time_ms)
                } else {
                    JsonValue::Null
                },
            );
            body.insert(
                "last_update_time",
                JsonValue::u64(self.last_updated_time_ms),
            );
            body.insert("owner", JsonValue::string("alerting"));
            if body.get("audit_delegate_monitor_alerts").is_none() {
                body.insert("audit_delegate_monitor_alerts", JsonValue::Bool(true));
            }
            return body;
        }
        let mut obj = JsonValue::object();
        obj.insert("id", JsonValue::string(&self.id));
        obj.insert("name", JsonValue::string(&self.name));
        obj.insert("enabled", JsonValue::Bool(self.enabled));
        obj.insert(
            "schedule_interval_ms",
            JsonValue::u64(self.schedule_interval_ms),
        );
        obj.insert(
            "monitor_ids",
            JsonValue::Array(self.monitor_ids.iter().map(JsonValue::string).collect()),
        );
        obj.insert("condition", JsonValue::string(self.condition.as_str()));
        obj.insert(
            "triggers",
            JsonValue::Array(self.triggers.iter().map(trigger_to_json).collect()),
        );
        obj.insert("seq_no", JsonValue::u64(self.seq_no));
        obj.insert("primary_term", JsonValue::u64(self.primary_term));
        obj.insert(
            "last_updated_time_ms",
            JsonValue::u64(self.last_updated_time_ms),
        );
        obj
    }
}

/// Serializes a trigger to JSON.
#[must_use]
pub fn trigger_to_json(trigger: &Trigger) -> JsonValue {
    let mut obj = JsonValue::object();
    obj.insert("id", JsonValue::string(&trigger.id));
    obj.insert("name", JsonValue::string(&trigger.name));
    obj.insert("severity", JsonValue::u64(u64::from(trigger.severity)));
    let mut condition = JsonValue::object();
    match &trigger.condition {
        TriggerCondition::Threshold {
            metric,
            operator,
            value,
        } => {
            let mut threshold = JsonValue::object();
            threshold.insert("metric", JsonValue::string(metric.as_str()));
            threshold.insert(
                "operator",
                JsonValue::string(match operator {
                    ComparisonOp::Gt => ">",
                    ComparisonOp::Gte => ">=",
                    ComparisonOp::Lt => "<",
                    ComparisonOp::Lte => "<=",
                    ComparisonOp::Eq => "==",
                    ComparisonOp::Ne => "!=",
                }),
            );
            threshold.insert("value", JsonValue::Number(*value));
            condition.insert("threshold", threshold);
        }
        TriggerCondition::PainlessExpression { source } => {
            let mut script = JsonValue::object();
            script.insert("source", JsonValue::string(source));
            script.insert("lang", JsonValue::string("painless"));
            condition.insert("script", script);
        }
    }
    obj.insert("condition", condition);
    obj.insert(
        "actions",
        JsonValue::Array(trigger.actions.iter().map(action_to_json).collect()),
    );
    obj
}

fn action_to_json(action: &Action) -> JsonValue {
    let mut obj = JsonValue::object();
    obj.insert("id", JsonValue::string(&action.id));
    obj.insert("name", JsonValue::string(&action.name));
    obj.insert("destination_id", JsonValue::string(&action.destination_id));
    let mut subject = JsonValue::object();
    subject.insert("source", JsonValue::string(&action.subject_template));
    subject.insert("lang", JsonValue::string("mustache"));
    obj.insert("subject_template", subject);
    let mut message = JsonValue::object();
    message.insert("source", JsonValue::string(&action.message_template));
    message.insert("lang", JsonValue::string("mustache"));
    obj.insert("message_template", message);
    obj.insert("throttle_enabled", JsonValue::Bool(action.throttle_enabled));
    let mut throttle = JsonValue::object();
    throttle.insert("value", JsonValue::u64(action.throttle_value));
    throttle.insert("unit", JsonValue::string(&action.throttle_unit));
    obj.insert("throttle", throttle);
    obj
}

/// Returns a default `match_all` query DSL object.
#[must_use]
pub fn match_all_query() -> JsonValue {
    let mut inner = JsonValue::object();
    inner.insert("match_all", JsonValue::object());
    let mut outer = JsonValue::object();
    outer.insert("query", inner);
    outer
}

/// Parses an empty or UTF-8 JSON request body (empty body -> `{}`).
///
/// # Errors
///
/// Returns a human-readable parse error.
pub fn parse_json_body(body: &[u8]) -> Result<JsonValue, String> {
    if body.is_empty() {
        return Ok(JsonValue::object());
    }
    let text = std::str::from_utf8(body).map_err(|_| "body must be valid UTF-8".to_owned())?;
    if text.trim().is_empty() {
        return Ok(JsonValue::object());
    }
    parse_json(text)
}

fn parse_schedule_interval_ms(source: &JsonValue) -> Result<u64, String> {
    if let Some(ms) = source.get_u64("schedule_interval_ms") {
        if ms == 0 {
            return Err("schedule_interval_ms must be greater than zero".to_owned());
        }
        return Ok(ms);
    }
    let Some(schedule) = source.get("schedule") else {
        return Ok(DEFAULT_SCHEDULE_INTERVAL_MS);
    };
    if let Some(ms) = schedule.get_u64("interval_ms") {
        if ms == 0 {
            return Err("schedule.interval_ms must be greater than zero".to_owned());
        }
        return Ok(ms);
    }
    if let (Some(value), Some(unit)) = (
        schedule.get("period").and_then(|p| p.get_u64("interval")),
        schedule.get("period").and_then(|p| p.get_str("unit")),
    ) {
        let multiplier = match unit.trim().to_ascii_uppercase().as_str() {
            "MILLISECOND" | "MILLISECONDS" => 1,
            "SECOND" | "SECONDS" => 1_000,
            "MINUTE" | "MINUTES" => 60_000,
            "HOUR" | "HOURS" => 3_600_000,
            "DAY" | "DAYS" => 86_400_000,
            other => return Err(format!("unsupported schedule unit `{other}`")),
        };
        if value == 0 {
            return Err("schedule period interval must be greater than zero".to_owned());
        }
        return Ok(value.saturating_mul(multiplier));
    }
    Ok(DEFAULT_SCHEDULE_INTERVAL_MS)
}

fn parse_string_array(value: Option<&JsonValue>) -> Option<Vec<String>> {
    let array = value?.as_array()?;
    let mut out = Vec::with_capacity(array.len());
    for item in array {
        if let Some(text) = item.as_str() {
            out.push(text.to_owned());
        }
    }
    Some(out)
}

fn parse_monitor_indices(source: &JsonValue) -> Result<Vec<String>, String> {
    if let Some(indices) = parse_string_array(source.get("indices")) {
        if indices.is_empty() {
            return Err("monitor indices must not be empty".to_owned());
        }
        return Ok(indices);
    }
    if let Some(target) = parse_string_array(source.get("target_indices")) {
        if target.is_empty() {
            return Err("monitor target_indices must not be empty".to_owned());
        }
        return Ok(target);
    }
    if let Some(inputs) = source.get("inputs").and_then(JsonValue::as_array)
        && let Some(first) = inputs.first()
        && let Some(search) = first.get("search")
        && let Some(indices) = parse_string_array(search.get("indices"))
    {
        return Ok(indices);
    }
    Ok(vec!["*".to_owned()])
}

fn parse_monitor_query(source: &JsonValue) -> JsonValue {
    if let Some(query) = source.get("query") {
        if let Some(inner) = query.get("query") {
            return query.clone_with_inner(inner);
        }
        if query.as_object().is_some() {
            return query.clone();
        }
    }
    if let Some(inputs) = source.get("inputs").and_then(JsonValue::as_array)
        && let Some(first) = inputs.first()
        && let Some(search) = first.get("search")
        && let Some(query) = search.get("query")
    {
        if let Some(inner) = query.get("query") {
            return query.clone_with_inner(inner);
        }
        return query.clone();
    }
    match_all_query()
}

trait CloneWithInner {
    fn clone_with_inner(&self, inner: &JsonValue) -> JsonValue;
}

impl CloneWithInner for JsonValue {
    fn clone_with_inner(&self, inner: &JsonValue) -> JsonValue {
        let mut outer = JsonValue::object();
        outer.insert("query", inner.clone());
        outer
    }
}

fn parse_triggers(value: Option<&JsonValue>) -> Result<Vec<Trigger>, String> {
    let Some(items) = value.and_then(JsonValue::as_array) else {
        return Ok(Vec::new());
    };
    let mut triggers = Vec::with_capacity(items.len());
    for (index, item) in items.iter().enumerate() {
        let id = item
            .get_str("id")
            .map(str::to_owned)
            .unwrap_or_else(|| format!("trigger-{}", index + 1));
        let name = item
            .get_str("name")
            .map(str::to_owned)
            .unwrap_or_else(|| id.clone());
        let severity = item.get_u64("severity").unwrap_or(1) as u8;
        let condition = parse_trigger_condition(item)?;
        let actions = parse_actions(item.get("actions"))?;
        triggers.push(Trigger {
            id,
            name,
            severity,
            condition,
            actions,
            kind: TriggerKind::Query,
            bucket: None,
            raw: None,
        });
    }
    Ok(triggers)
}

fn parse_trigger_condition(item: &JsonValue) -> Result<TriggerCondition, String> {
    if let Some(condition) = item.get("condition") {
        if let Some(script) = condition.get("script") {
            let source = script
                .get_str("source")
                .or_else(|| script.as_str())
                .or_else(|| condition.get_str("source"))
                .ok_or_else(|| "trigger script condition requires source".to_owned())?;
            return Ok(TriggerCondition::PainlessExpression {
                source: source.to_owned(),
            });
        }
        if let Some(threshold) = condition.get("threshold") {
            return parse_threshold(threshold);
        }
        if let Some(source) = condition.as_str() {
            return Ok(TriggerCondition::PainlessExpression {
                source: source.to_owned(),
            });
        }
        if let Some(source) = condition.get_str("source") {
            return Ok(TriggerCondition::PainlessExpression {
                source: source.to_owned(),
            });
        }
        if let Some(metric) = threshold_like_metric(condition) {
            return parse_threshold(condition).map_err(|_| {
                format!("invalid threshold condition for metric {}", metric.as_str())
            });
        }
    }
    if let Some(script) = item.get("script") {
        let source = script
            .get_str("source")
            .or_else(|| script.as_str())
            .ok_or_else(|| "trigger script requires source".to_owned())?;
        return Ok(TriggerCondition::PainlessExpression {
            source: source.to_owned(),
        });
    }
    Ok(TriggerCondition::Threshold {
        metric: TriggerMetric::DocCount,
        operator: ComparisonOp::Gt,
        value: 0.0,
    })
}

fn threshold_like_metric(value: &JsonValue) -> Option<TriggerMetric> {
    if value.get("threshold").is_some() {
        return None;
    }
    let metric = value
        .get_str("metric")
        .or_else(|| value.get_str("value_source"))?;
    TriggerMetric::parse(metric)
}

fn parse_threshold(value: &JsonValue) -> Result<TriggerCondition, String> {
    let metric_name = value.get_str("metric").unwrap_or("doc_count");
    let metric = TriggerMetric::parse(metric_name)
        .ok_or_else(|| format!("unsupported threshold metric `{metric_name}`"))?;
    let operator_name = value.get_str("operator").unwrap_or(">");
    let operator = ComparisonOp::parse(operator_name)
        .ok_or_else(|| format!("unsupported threshold operator `{operator_name}`"))?;
    let threshold = value
        .get("value")
        .and_then(JsonValue::as_f64)
        .ok_or_else(|| "threshold condition requires a numeric value".to_owned())?;
    Ok(TriggerCondition::Threshold {
        metric,
        operator,
        value: threshold,
    })
}

fn parse_actions(value: Option<&JsonValue>) -> Result<Vec<Action>, String> {
    let Some(items) = value.and_then(JsonValue::as_array) else {
        return Ok(Vec::new());
    };
    let mut actions = Vec::with_capacity(items.len());
    for (index, item) in items.iter().enumerate() {
        let id = item
            .get_str("id")
            .map(str::to_owned)
            .unwrap_or_else(|| format!("action-{}", index + 1));
        let name = item
            .get_str("name")
            .map(str::to_owned)
            .unwrap_or_else(|| id.clone());
        let destination_id = item
            .get_str("destination_id")
            .map(str::to_owned)
            .unwrap_or_else(|| "default".to_owned());
        let subject_template = parse_template_field(item.get("subject_template"))
            .unwrap_or_else(|| "Alert: {{ctx.monitor.name}}".to_owned());
        let message_template =
            parse_template_field(item.get("message_template")).unwrap_or_else(|| {
                "Monitor {{ctx.monitor.name}} trigger {{ctx.trigger.name}} fired".to_owned()
            });
        let throttle_enabled = item.get_bool("throttle_enabled").unwrap_or(false);
        let (throttle_value, throttle_unit) = parse_throttle(item);
        actions.push(Action {
            id,
            name,
            destination_id,
            subject_template,
            message_template,
            throttle_enabled,
            throttle_value,
            throttle_unit,
        });
    }
    Ok(actions)
}

fn parse_template_field(value: Option<&JsonValue>) -> Option<String> {
    let value = value?;
    if let Some(text) = value.as_str() {
        return Some(text.to_owned());
    }
    value.get_str("source").map(str::to_owned)
}

fn parse_throttle(item: &JsonValue) -> (u64, String) {
    if let Some(throttle) = item.get("throttle") {
        let value = item
            .get_u64("throttle_value")
            .or_else(|| throttle.get_u64("value"))
            .unwrap_or(0);
        let unit = item
            .get_str("throttle_unit")
            .or_else(|| throttle.get_str("unit"))
            .unwrap_or("MINUTES");
        return (value, unit.to_owned());
    }
    let value = item.get_u64("throttle_value").unwrap_or(0);
    let unit = item.get_str("throttle_unit").unwrap_or("MINUTES");
    (value, unit.to_owned())
}

/// Evaluates a trigger condition against `context` and a resolved `metric_value`.
#[must_use]
pub fn evaluate_condition(
    condition: &TriggerCondition,
    context: &JsonValue,
    metric_value: f64,
) -> bool {
    match condition {
        TriggerCondition::Threshold {
            operator, value, ..
        } => operator.apply(metric_value, *value),
        TriggerCondition::PainlessExpression { source } => {
            match evaluate_expression(source, context) {
                Some(Value::Bool(flag)) => flag,
                Some(Value::Num(number)) => number != 0.0,
                Some(Value::Str(text)) => !text.is_empty(),
                Some(Value::Null) | None => false,
            }
        }
    }
}

/// Renders a Mustache template with `{{path.to.value}}` lookups into `context`.
#[must_use]
pub fn render_mustache(template: &str, context: &JsonValue) -> String {
    let mut out = String::with_capacity(template.len());
    let mut rest = template;
    while let Some(start) = rest.find("{{") {
        out.push_str(&rest[..start]);
        let after_open = &rest[start + 2..];
        let Some(end) = after_open.find("}}") else {
            out.push_str(&rest[start..]);
            rest = "";
            break;
        };
        let token = after_open[..end].trim();
        let path = token
            .strip_prefix('{')
            .and_then(|inner| inner.strip_suffix('}'))
            .unwrap_or(token)
            .trim();
        if let Some(value) = lookup_path(context, path) {
            out.push_str(&value_to_plain_string(value));
        }
        rest = &after_open[end + 2..];
    }
    out.push_str(rest);
    out
}

/// Formats Unix epoch milliseconds as an RFC 3339 UTC timestamp.
#[must_use]
pub fn format_epoch_ms_iso8601(ms: u64) -> String {
    let total_seconds = ms / 1_000;
    let millis = ms % 1_000;
    let days = (total_seconds / 86_400) as i64;
    let rem = total_seconds % 86_400;
    let (year, month, day) = civil_from_days(days);
    let hour = rem / 3_600;
    let minute = (rem % 3_600) / 60;
    let second = rem % 60;
    if millis == 0 {
        format!("{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}Z")
    } else {
        format!("{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}.{millis:03}Z")
    }
}

fn civil_from_days(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let year = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let month = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (year + i64::from(month <= 2), month, day)
}

fn value_to_plain_string(value: &JsonValue) -> String {
    match value {
        JsonValue::Null => String::new(),
        JsonValue::Bool(flag) => flag.to_string(),
        JsonValue::Number(number) => {
            if number.is_finite() && number.fract() == 0.0 && number.abs() < 9_007_199_254_740_992.0
            {
                format!("{}", *number as i64)
            } else {
                format!("{number}")
            }
        }
        JsonValue::String(text) => text.clone(),
        JsonValue::Array(_) | JsonValue::Object(_) => value.to_json_string(),
    }
}

/// Looks up a dot/bracket path in a JSON value (`ctx.results.0.hits.total.value`).
#[must_use]
pub fn lookup_path<'a>(root: &'a JsonValue, path: &str) -> Option<&'a JsonValue> {
    let mut current = root;
    for segment in path.split('.') {
        if segment.is_empty() {
            continue;
        }
        if let JsonValue::Array(items) = current
            && let Ok(index) = segment.parse::<usize>()
        {
            current = items.get(index)?;
            continue;
        }
        let mut cursor = segment;
        loop {
            if let Some(bracket) = cursor.find('[') {
                let name = &cursor[..bracket];
                if !name.is_empty() {
                    current = current.get(name)?;
                }
                let close = cursor[bracket..].find(']')? + bracket;
                let index_text = &cursor[bracket + 1..close];
                let index = index_text.parse::<usize>().ok()?;
                current = current.as_array()?.get(index)?;
                cursor = &cursor[close + 1..];
                if cursor.is_empty() {
                    break;
                }
            } else {
                if !cursor.is_empty() {
                    current = current.get(cursor)?;
                }
                break;
            }
        }
    }
    Some(current)
}

#[derive(Debug, Clone, PartialEq)]
enum Value {
    Num(f64),
    Bool(bool),
    Str(String),
    Null,
}

impl Value {
    fn truthy(&self) -> bool {
        match self {
            Self::Num(number) => *number != 0.0,
            Self::Bool(flag) => *flag,
            Self::Str(text) => !text.is_empty(),
            Self::Null => false,
        }
    }

    fn as_num(&self) -> Option<f64> {
        match self {
            Self::Num(number) => Some(*number),
            Self::Bool(flag) => Some(if *flag { 1.0 } else { 0.0 }),
            Self::Str(text) => text.parse::<f64>().ok(),
            Self::Null => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
enum Token {
    Path(String),
    Num(f64),
    Str(String),
    Bool(bool),
    Null,
    Op(String),
    LParen,
    RParen,
}

fn tokenize(source: &str) -> Option<Vec<Token>> {
    let bytes = source.as_bytes();
    let mut pos = 0usize;
    let mut tokens = Vec::new();
    while pos < bytes.len() {
        let b = bytes[pos];
        if b.is_ascii_whitespace() {
            pos += 1;
            continue;
        }
        match b {
            b'(' => {
                tokens.push(Token::LParen);
                pos += 1;
            }
            b')' => {
                tokens.push(Token::RParen);
                pos += 1;
            }
            b'"' | b'\'' => {
                let quote = b;
                pos += 1;
                let mut text = String::new();
                while pos < bytes.len() && bytes[pos] != quote {
                    if bytes[pos] == b'\\' && pos + 1 < bytes.len() {
                        pos += 1;
                    }
                    text.push(bytes[pos] as char);
                    pos += 1;
                }
                if pos >= bytes.len() {
                    return None;
                }
                pos += 1;
                tokens.push(Token::Str(text));
            }
            b'0'..=b'9' => {
                let start = pos;
                while pos < bytes.len() && (bytes[pos].is_ascii_digit() || bytes[pos] == b'.') {
                    pos += 1;
                }
                let number = source[start..pos].parse::<f64>().ok()?;
                tokens.push(Token::Num(number));
            }
            b'-' if pos + 1 < bytes.len() && bytes[pos + 1].is_ascii_digit() => {
                let start = pos;
                pos += 1;
                while pos < bytes.len() && (bytes[pos].is_ascii_digit() || bytes[pos] == b'.') {
                    pos += 1;
                }
                let number = source[start..pos].parse::<f64>().ok()?;
                tokens.push(Token::Num(number));
            }
            b'&' | b'|' | b'=' | b'!' | b'>' | b'<' => {
                let two = if pos + 1 < bytes.len() {
                    &source[pos..pos + 2]
                } else {
                    ""
                };
                if matches!(two, "&&" | "||" | "==" | "!=" | ">=" | "<=") {
                    tokens.push(Token::Op(two.to_owned()));
                    pos += 2;
                } else {
                    tokens.push(Token::Op((b as char).to_string()));
                    pos += 1;
                }
            }
            b if b.is_ascii_alphabetic() || b == b'_' || b == b'$' => {
                let start = pos;
                while pos < bytes.len() {
                    let c = bytes[pos];
                    if c.is_ascii_alphanumeric() || matches!(c, b'_' | b'$' | b'.' | b'[' | b']') {
                        pos += 1;
                    } else {
                        break;
                    }
                }
                let word = &source[start..pos];
                match word {
                    "true" => tokens.push(Token::Bool(true)),
                    "false" => tokens.push(Token::Bool(false)),
                    "null" => tokens.push(Token::Null),
                    "and" => tokens.push(Token::Op("&&".to_owned())),
                    "or" => tokens.push(Token::Op("||".to_owned())),
                    "not" => tokens.push(Token::Op("!".to_owned())),
                    _ => tokens.push(Token::Path(word.to_owned())),
                }
            }
            _ => return None,
        }
    }
    Some(tokens)
}

struct ExpressionParser<'a> {
    tokens: Vec<Token>,
    pos: usize,
    context: &'a JsonValue,
}

impl<'a> ExpressionParser<'a> {
    fn new(source: &str, context: &'a JsonValue) -> Option<Self> {
        let tokens = tokenize(source)?;
        if tokens.is_empty() {
            return None;
        }
        Some(Self {
            tokens,
            pos: 0,
            context,
        })
    }

    fn peek(&self) -> Option<&Token> {
        self.tokens.get(self.pos)
    }

    fn parse_or(&mut self) -> Option<Value> {
        let mut left = self.parse_and()?;
        while matches!(self.peek(), Some(Token::Op(op)) if op == "||") {
            self.pos += 1;
            let right = self.parse_and()?;
            left = Value::Bool(left.truthy() || right.truthy());
        }
        Some(left)
    }

    fn parse_and(&mut self) -> Option<Value> {
        let mut left = self.parse_comparison()?;
        while matches!(self.peek(), Some(Token::Op(op)) if op == "&&") {
            self.pos += 1;
            let right = self.parse_comparison()?;
            left = Value::Bool(left.truthy() && right.truthy());
        }
        Some(left)
    }

    fn parse_comparison(&mut self) -> Option<Value> {
        let left = self.parse_unary()?;
        let Some(Token::Op(op)) = self.peek().cloned() else {
            return Some(left);
        };
        if !matches!(op.as_str(), ">" | ">=" | "<" | "<=" | "==" | "!=") {
            return Some(left);
        }
        self.pos += 1;
        let right = self.parse_unary()?;
        let result = match (left.as_num(), right.as_num()) {
            (Some(a), Some(b)) => match op.as_str() {
                ">" => a > b,
                ">=" => a >= b,
                "<" => a < b,
                "<=" => a <= b,
                "==" => (a - b).abs() < f64::EPSILON,
                "!=" => (a - b).abs() >= f64::EPSILON,
                _ => false,
            },
            _ => false,
        };
        Some(Value::Bool(result))
    }

    fn parse_unary(&mut self) -> Option<Value> {
        if matches!(self.peek(), Some(Token::Op(op)) if op == "!") {
            self.pos += 1;
            let inner = self.parse_unary()?;
            return Some(Value::Bool(!inner.truthy()));
        }
        self.parse_primary()
    }

    fn parse_primary(&mut self) -> Option<Value> {
        let token = self.peek()?.clone();
        self.pos += 1;
        match token {
            Token::Num(number) => Some(Value::Num(number)),
            Token::Str(text) => Some(Value::Str(text)),
            Token::Bool(flag) => Some(Value::Bool(flag)),
            Token::Null => Some(Value::Null),
            Token::LParen => {
                let value = self.parse_or()?;
                if !matches!(self.peek(), Some(Token::RParen)) {
                    return None;
                }
                self.pos += 1;
                Some(value)
            }
            Token::Path(path) => {
                let value = lookup_path(self.context, &path)?;
                Some(match value {
                    JsonValue::Number(number) => Value::Num(*number),
                    JsonValue::Bool(flag) => Value::Bool(*flag),
                    JsonValue::String(text) => Value::Str(text.clone()),
                    JsonValue::Null => Value::Null,
                    JsonValue::Array(_) | JsonValue::Object(_) => {
                        Value::Str(value.to_json_string())
                    }
                })
            }
            Token::Op(_) | Token::RParen => None,
        }
    }
}

fn evaluate_expression(source: &str, context: &JsonValue) -> Option<Value> {
    let mut parser = ExpressionParser::new(source, context)?;
    let value = parser.parse_or()?;
    if parser.pos != parser.tokens.len() {
        return None;
    }
    Some(value)
}

/// Builds a deterministic context object for Mustache rendering and condition evaluation.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn build_context(
    monitor_id: &str,
    monitor_name: &str,
    monitor_type: MonitorType,
    trigger: Option<&Trigger>,
    results: &[JsonValue],
    period_start_ms: u64,
    period_end_ms: u64,
    bucket: Option<&JsonValue>,
    document: Option<&JsonValue>,
    alert: Option<&JsonValue>,
) -> JsonValue {
    let mut ctx = JsonValue::object();
    let mut monitor = JsonValue::object();
    monitor.insert("id", JsonValue::string(monitor_id));
    monitor.insert("name", JsonValue::string(monitor_name));
    monitor.insert("type", JsonValue::string(monitor_type.as_str()));
    ctx.insert("monitor", monitor);
    if let Some(trigger) = trigger {
        let mut trigger_obj = JsonValue::object();
        trigger_obj.insert("id", JsonValue::string(&trigger.id));
        trigger_obj.insert("name", JsonValue::string(&trigger.name));
        // OpenSearch keeps the severity of a trigger as text.
        if trigger.raw.is_some() {
            trigger_obj.insert("severity", JsonValue::string(trigger.severity.to_string()));
        } else {
            trigger_obj.insert("severity", JsonValue::u64(u64::from(trigger.severity)));
        }
        ctx.insert("trigger", trigger_obj);
    }
    ctx.insert("results", JsonValue::Array(results.to_vec()));
    ctx.insert(
        "periodStart",
        JsonValue::string(format_epoch_ms_iso8601(period_start_ms)),
    );
    ctx.insert(
        "periodEnd",
        JsonValue::string(format_epoch_ms_iso8601(period_end_ms)),
    );
    ctx.insert("periodStartMs", JsonValue::u64(period_start_ms));
    ctx.insert("periodEndMs", JsonValue::u64(period_end_ms));
    if let Some(bucket) = bucket {
        ctx.insert("bucket", bucket.clone());
    }
    if let Some(document) = document {
        ctx.insert("document", document.clone());
    }
    if let Some(alert) = alert {
        ctx.insert("alert", alert.clone());
    }
    let mut root = JsonValue::object();
    root.insert("ctx", ctx);
    root
}

/// Convenience helper for building a `BTreeMap` from JSON object pairs.
#[must_use]
pub fn json_object(pairs: impl IntoIterator<Item = (String, JsonValue)>) -> JsonValue {
    let map: BTreeMap<String, JsonValue> = pairs.into_iter().collect();
    JsonValue::Object(map)
}
