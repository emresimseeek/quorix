//! OpenSearch Rollups engine: job model, incremental date_histogram/terms/histogram rollup
//! execution with deterministic checkpointing and CAS slot fencing, plus transparent rollup
//! search query rewriting and exact in-memory evaluation.

#![deny(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use quorix_common::{NodeId, QuorixClock, QuorixError, QuorixResult, SecurityContext, SystemClock};

use super::backend::{
    DataDocument, InMemoryDataBackend, field_as_f64, field_value, is_admin, parse_timestamp_ms,
    plain_key, query_matches,
};
use super::json::{JsonValue, parse_json};
use crate::scheduler::{FenceRejected, InMemoryJobLockStore, JobLockStore};

mod state;

/// Default rollup page size.
pub const DEFAULT_ROLLUP_PAGE_SIZE: usize = 1000;
/// Default rollup schedule interval (1 minute).
pub const DEFAULT_ROLLUP_SCHEDULE_INTERVAL_MS: u64 = 60_000;

/// Deterministic 64-bit FNV-1a hash used for entity/group document identifiers.
#[must_use]
pub fn stable_hash64(input: &str) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for byte in input.as_bytes() {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

/// Parses duration strings (`ms`, `s`, `m`, `h`, `d`, `w`), numeric millisecond values, and
/// simple cron expressions into milliseconds.
#[must_use]
pub fn parse_interval_ms_value(value: &JsonValue) -> Option<u64> {
    match value {
        JsonValue::Number(number) if number.is_finite() && *number > 0.0 => Some(*number as u64),
        JsonValue::String(text) => parse_interval_ms(text),
        JsonValue::Object(_) => {
            if let Some(interval) = value.get("interval") {
                let period = interval.get_u64("period").filter(|p| *p > 0)?;
                let unit_ms: u64 = match interval.get_str("unit")?.to_ascii_lowercase().as_str() {
                    "milliseconds" => 1,
                    "seconds" => 1_000,
                    "minutes" => 60_000,
                    "hours" => 3_600_000,
                    "days" => 86_400_000,
                    _ => return None,
                };
                return Some(period.saturating_mul(unit_ms));
            }
            let cron = value.get("cron")?;
            parse_interval_ms(cron.get_str("expression")?)
        }
        _ => None,
    }
}

/// The schedule as a job shows it: the object that was sent, or the plain string.
pub(crate) fn schedule_json(text: &str) -> JsonValue {
    if text.starts_with('{')
        && let Ok(parsed) = parse_json(text)
    {
        return parsed;
    }
    JsonValue::string(text)
}

/// The cron expression and time zone of a schedule, when it is a cron schedule: the object
/// `{"cron":{"expression":..,"timezone":..}}` or a plain five or six field expression.
#[must_use]
pub fn cron_of_schedule(schedule: &str) -> Option<(String, String)> {
    let trimmed = schedule.trim();
    if trimmed.starts_with('{') {
        let parsed = parse_json(trimmed).ok()?;
        let cron = parsed.get("cron")?;
        let expression = cron.get_str("expression")?.to_owned();
        let zone = cron.get_str("timezone").unwrap_or("UTC").to_owned();
        return Some((expression, zone));
    }
    let fields = trimmed.split_whitespace().count();
    (fields == 5 || fields == 6).then(|| (trimmed.to_owned(), "UTC".to_owned()))
}

/// Parses a duration/cron string into milliseconds.
#[must_use]
pub fn parse_interval_ms(text: &str) -> Option<u64> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Ok(number) = trimmed.parse::<u64>() {
        return (number > 0).then_some(number);
    }
    let lower = trimmed.to_ascii_lowercase();
    // Cron expressions such as `*/5 * * * *` or `* * * * *`.
    let fields: Vec<&str> = lower.split_whitespace().collect();
    if fields.len() >= 5 && fields[1] == "*" && fields[2] == "*" && fields[3] == "*" {
        if fields[0] == "*" {
            return Some(60_000);
        }
        if let Some(step) = fields[0].strip_prefix("*/")
            && let Ok(minutes) = step.parse::<u64>()
            && minutes > 0
        {
            return Some(minutes * 60_000);
        }
        if let Ok(minutes) = fields[0].parse::<u64>() {
            return Some(minutes.max(1) * 60_000);
        }
        return Some(60_000);
    }
    for (suffix, multiplier) in [
        ("ms", 1u64),
        ("s", 1_000),
        ("m", 60_000),
        ("h", 3_600_000),
        ("d", 86_400_000),
        ("w", 604_800_000),
    ] {
        if let Some(number) = lower.strip_suffix(suffix) {
            let parsed = number.trim().parse::<u64>().ok()?;
            return (parsed > 0).then_some(parsed.saturating_mul(multiplier));
        }
    }
    // Calendar interval names.
    calendar_interval_ms(&lower)
}

fn calendar_interval_ms(name: &str) -> Option<u64> {
    match name.trim().to_ascii_lowercase().as_str() {
        "minute" | "minutes" | "1m" => Some(60_000),
        "hour" | "hours" | "1h" => Some(3_600_000),
        "day" | "days" | "1d" => Some(86_400_000),
        "week" | "weeks" | "1w" => Some(604_800_000),
        "month" | "months" | "1M" => Some(30 * 86_400_000),
        "quarter" | "quarters" | "1q" => Some(90 * 86_400_000),
        "year" | "years" | "1y" => Some(365 * 86_400_000),
        _ => None,
    }
}

pub(crate) fn interval_slot(now_ms: u64, interval_ms: u64) -> u64 {
    if interval_ms == 0 {
        return now_ms;
    }
    (now_ms / interval_ms) * interval_ms
}

/// One rollup grouping dimension.
#[derive(Debug, Clone, PartialEq)]
pub enum RollupDimension {
    /// Fixed/calendar date histogram over a timestamp field.
    DateHistogram {
        /// Source timestamp field.
        source_field: String,
        /// Target summary timestamp field.
        target_field: String,
        /// Interval in milliseconds.
        fixed_interval_ms: u64,
        /// Optional calendar interval name (e.g. `"hour"`).
        calendar_interval: Option<String>,
        /// Optional timezone string.
        timezone: Option<String>,
    },
    /// Terms bucket dimension.
    Terms {
        /// Source terms field.
        source_field: String,
        /// Target summary terms field.
        target_field: String,
    },
    /// Numeric histogram dimension.
    Histogram {
        /// Source numeric field.
        source_field: String,
        /// Target summary numeric field.
        target_field: String,
        /// Bucket interval (`> 0`).
        interval: f64,
    },
}

impl RollupDimension {
    /// Source field consumed by this dimension.
    #[must_use]
    pub fn source_field(&self) -> &str {
        match self {
            Self::DateHistogram { source_field, .. }
            | Self::Terms { source_field, .. }
            | Self::Histogram { source_field, .. } => source_field,
        }
    }

    /// Target summary field emitted by this dimension.
    #[must_use]
    pub fn target_field(&self) -> &str {
        match self {
            Self::DateHistogram { target_field, .. }
            | Self::Terms { target_field, .. }
            | Self::Histogram { target_field, .. } => target_field,
        }
    }

    fn to_json(&self) -> JsonValue {
        let mut inner = JsonValue::object();
        match self {
            Self::DateHistogram {
                source_field,
                target_field,
                fixed_interval_ms,
                calendar_interval,
                timezone,
            } => {
                inner.insert("source_field", JsonValue::string(source_field));
                inner.insert("target_field", JsonValue::string(target_field));
                inner.insert("fixed_interval_ms", JsonValue::u64(*fixed_interval_ms));
                inner.insert(
                    "calendar_interval",
                    calendar_interval
                        .as_ref()
                        .map_or(JsonValue::Null, JsonValue::string),
                );
                inner.insert(
                    "timezone",
                    timezone.as_ref().map_or(JsonValue::Null, JsonValue::string),
                );
                let mut outer = JsonValue::object();
                outer.insert("date_histogram", inner);
                outer
            }
            Self::Terms {
                source_field,
                target_field,
            } => {
                inner.insert("source_field", JsonValue::string(source_field));
                inner.insert("target_field", JsonValue::string(target_field));
                let mut outer = JsonValue::object();
                outer.insert("terms", inner);
                outer
            }
            Self::Histogram {
                source_field,
                target_field,
                interval,
            } => {
                inner.insert("source_field", JsonValue::string(source_field));
                inner.insert("target_field", JsonValue::string(target_field));
                inner.insert("interval", JsonValue::Number(*interval));
                let mut outer = JsonValue::object();
                outer.insert("histogram", inner);
                outer
            }
        }
    }
}

/// Supported rollup metric aggregation kinds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RollupMetricKind {
    /// Arithmetic mean.
    Avg,
    /// Sum.
    Sum,
    /// Minimum.
    Min,
    /// Maximum.
    Max,
    /// Count of present values.
    ValueCount,
}

impl RollupMetricKind {
    /// Lowercase wire name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Avg => "avg",
            Self::Sum => "sum",
            Self::Min => "min",
            Self::Max => "max",
            Self::ValueCount => "value_count",
        }
    }

    fn parse(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "avg" | "average" => Some(Self::Avg),
            "sum" => Some(Self::Sum),
            "min" => Some(Self::Min),
            "max" => Some(Self::Max),
            "value_count" | "valuecount" | "count" => Some(Self::ValueCount),
            _ => None,
        }
    }
}

/// One rollup metric definition.
#[derive(Debug, Clone, PartialEq)]
pub struct RollupMetric {
    /// Source numeric field.
    pub source_field: String,
    /// Target summary field.
    pub target_field: String,
    /// Metric aggregation kind.
    pub kind: RollupMetricKind,
}

impl RollupMetric {
    /// Creates a metric definition.
    #[must_use]
    pub fn new(
        source_field: impl Into<String>,
        target_field: impl Into<String>,
        kind: RollupMetricKind,
    ) -> Self {
        Self {
            source_field: source_field.into(),
            target_field: target_field.into(),
            kind,
        }
    }

    fn to_json(&self) -> JsonValue {
        let mut obj = JsonValue::object();
        obj.insert("source_field", JsonValue::string(&self.source_field));
        obj.insert("target_field", JsonValue::string(&self.target_field));
        obj.insert("type", JsonValue::string(self.kind.as_str()));
        obj
    }
}

/// Rollup job definition and runtime metadata.
#[derive(Debug, Clone, PartialEq)]
pub struct RollupJob {
    /// Stable job identifier.
    pub id: String,
    /// Whether the job is enabled for scheduling.
    pub enabled: bool,
    /// Schedule string (cron or duration).
    pub schedule: String,
    /// Parsed schedule interval in milliseconds.
    pub schedule_interval_ms: u64,
    /// Source index or pattern.
    pub source_index: String,
    /// Target rollup summary index.
    pub target_index: String,
    /// Maximum source documents processed per page.
    pub page_size: usize,
    /// Processing delay in milliseconds.
    pub delay: u64,
    /// Whether the rollup runs continuously.
    pub continuous: bool,
    /// Grouping dimensions.
    pub dimensions: Vec<RollupDimension>,
    /// Metric aggregations.
    pub metrics: Vec<RollupMetric>,
    /// Creator security context snapshot enforced on every execution.
    pub creator: SecurityContext,
    /// Optimistic concurrency sequence number.
    pub seq_no: u64,
    /// Optimistic concurrency primary term.
    pub primary_term: u64,
    /// Whether the job has been started through `_start`.
    pub started: bool,
    /// Last configuration update timestamp.
    pub last_updated_time_ms: u64,
}

impl RollupJob {
    /// Creates a rollup job with defaults and anonymous unrestricted creator.
    #[must_use]
    pub fn new(
        id: impl Into<String>,
        source_index: impl Into<String>,
        target_index: impl Into<String>,
    ) -> Self {
        Self {
            id: id.into(),
            enabled: true,
            schedule: "*/1 * * * *".to_owned(),
            schedule_interval_ms: DEFAULT_ROLLUP_SCHEDULE_INTERVAL_MS,
            source_index: source_index.into(),
            target_index: target_index.into(),
            page_size: DEFAULT_ROLLUP_PAGE_SIZE,
            delay: 0,
            continuous: false,
            dimensions: Vec::new(),
            metrics: Vec::new(),
            creator: SecurityContext::unrestricted(),
            seq_no: 0,
            primary_term: 1,
            started: true,
            last_updated_time_ms: 0,
        }
    }

    /// Validates required fields and invariants.
    ///
    /// # Errors
    ///
    /// Returns a validation message when a field is missing or invalid.
    pub fn validate(&self) -> Result<(), String> {
        if self.id.trim().is_empty() {
            return Err("rollup job id is required".to_owned());
        }
        if self.source_index.trim().is_empty() {
            return Err("rollup source_index is required".to_owned());
        }
        if self.target_index.trim().is_empty() {
            return Err("rollup target_index is required".to_owned());
        }
        if self.page_size == 0 {
            return Err("rollup page_size must be greater than zero".to_owned());
        }
        if self.schedule_interval_ms == 0 {
            return Err("rollup schedule interval must be greater than zero".to_owned());
        }
        if self.dimensions.is_empty() {
            return Err("rollup job requires at least one dimension".to_owned());
        }
        for dimension in &self.dimensions {
            if dimension.source_field().trim().is_empty() {
                return Err("rollup dimension source_field is required".to_owned());
            }
            if dimension.target_field().trim().is_empty() {
                return Err("rollup dimension target_field is required".to_owned());
            }
            if let RollupDimension::DateHistogram {
                fixed_interval_ms, ..
            } = dimension
                && *fixed_interval_ms == 0
            {
                return Err("rollup date_histogram interval must be greater than zero".to_owned());
            }
            if let RollupDimension::Histogram { interval, .. } = dimension
                && (!interval.is_finite() || *interval <= 0.0)
            {
                return Err("rollup histogram interval must be greater than zero".to_owned());
            }
        }
        for metric in &self.metrics {
            if metric.source_field.trim().is_empty() {
                return Err("rollup metric source_field is required".to_owned());
            }
            if metric.target_field.trim().is_empty() {
                return Err("rollup metric target_field is required".to_owned());
            }
        }
        Ok(())
    }

    /// Parses a rollup job from OpenSearch rollup JSON (with or without `job`/`rollup` wrapper).
    ///
    /// # Errors
    ///
    /// Returns a parse/validation error string.
    pub fn from_json_with_id(
        value: &JsonValue,
        id_hint: Option<&str>,
        creator: &SecurityContext,
        now_ms: u64,
    ) -> Result<Self, String> {
        let obj = value
            .get("job")
            .or_else(|| value.get("rollup"))
            .unwrap_or(value);
        if obj.as_object().is_none() {
            return Err("rollup job payload must be a JSON object".to_owned());
        }
        let id = id_hint
            .map(str::to_owned)
            .or_else(|| obj.get_str("id").map(str::to_owned))
            .or_else(|| value.get_str("_id").map(str::to_owned))
            .unwrap_or_default();
        let source_index = obj
            .get_str("source_index")
            .or_else(|| obj.get_str("source_index_name"))
            .or_else(|| obj.get_str("index"))
            .ok_or_else(|| "rollup source_index is required".to_owned())?
            .to_owned();
        let target_index = obj
            .get_str("target_index")
            .or_else(|| obj.get_str("target_index_name"))
            .ok_or_else(|| "rollup target_index is required".to_owned())?
            .to_owned();
        let enabled = obj.get_bool("enabled").unwrap_or(true);
        let continuous = obj.get_bool("continuous").unwrap_or(false);
        let schedule = match obj.get("schedule") {
            Some(JsonValue::String(text)) => text.clone(),
            Some(other) => plain_key(other),
            None => "*/1 * * * *".to_owned(),
        };
        let schedule_interval_ms = obj
            .get("schedule_interval_ms")
            .and_then(parse_interval_ms_value)
            .or_else(|| obj.get("schedule").and_then(parse_interval_ms_value))
            .or_else(|| parse_interval_ms(&schedule))
            .ok_or_else(|| format!("invalid rollup schedule `{schedule}`"))?;
        let page_size = obj
            .get_u64("page_size")
            .map(|v| v as usize)
            .unwrap_or(DEFAULT_ROLLUP_PAGE_SIZE);
        let delay = match obj.get("delay") {
            Some(value) => parse_interval_ms_value(value).unwrap_or(0),
            None => 0,
        };
        let dimensions_json = obj
            .get("dimensions")
            .and_then(JsonValue::as_array)
            .ok_or_else(|| "rollup dimensions must be an array".to_owned())?;
        let mut dimensions = Vec::with_capacity(dimensions_json.len());
        for item in dimensions_json {
            dimensions.push(parse_dimension(item)?);
        }
        let mut metrics = Vec::new();
        if let Some(metrics_json) = obj.get("metrics") {
            let Some(array) = metrics_json.as_array() else {
                return Err("rollup metrics must be an array".to_owned());
            };
            for item in array {
                parse_metric_entry(item, &mut metrics)?;
            }
        }
        let job = Self {
            id,
            enabled,
            schedule,
            schedule_interval_ms,
            source_index,
            target_index,
            page_size,
            delay,
            continuous,
            dimensions,
            metrics,
            creator: creator.clone(),
            seq_no: 0,
            primary_term: 1,
            started: obj.get_bool("started").unwrap_or(enabled),
            last_updated_time_ms: now_ms,
        };
        job.validate()?;
        Ok(job)
    }

    /// Serializes the rollup job configuration (without envelope metadata).
    #[must_use]
    pub fn to_config_json(&self) -> JsonValue {
        let mut obj = JsonValue::object();
        obj.insert("enabled", JsonValue::Bool(self.enabled));
        obj.insert("schedule", schedule_json(&self.schedule));
        obj.insert(
            "schedule_interval_ms",
            JsonValue::u64(self.schedule_interval_ms),
        );
        obj.insert("source_index", JsonValue::string(&self.source_index));
        obj.insert("target_index", JsonValue::string(&self.target_index));
        obj.insert("page_size", JsonValue::u64(self.page_size as u64));
        obj.insert("delay", JsonValue::u64(self.delay));
        obj.insert("continuous", JsonValue::Bool(self.continuous));
        obj.insert(
            "dimensions",
            JsonValue::Array(
                self.dimensions
                    .iter()
                    .map(RollupDimension::to_json)
                    .collect(),
            ),
        );
        obj.insert(
            "metrics",
            JsonValue::Array(self.metrics.iter().map(RollupMetric::to_json).collect()),
        );
        obj
    }

    /// Serializes the full OpenSearch `GET rollup` envelope.
    #[must_use]
    pub fn to_envelope_json(&self) -> JsonValue {
        let mut obj = JsonValue::object();
        obj.insert("_id", JsonValue::string(&self.id));
        obj.insert("_version", JsonValue::u64(self.seq_no.saturating_add(1)));
        obj.insert("_seq_no", JsonValue::u64(self.seq_no));
        obj.insert("_primary_term", JsonValue::u64(self.primary_term));
        obj.insert("rollup", self.to_config_json());
        obj
    }

    fn date_dimension(&self) -> Option<&RollupDimension> {
        self.dimensions
            .iter()
            .find(|d| matches!(d, RollupDimension::DateHistogram { .. }))
    }

    fn metric_source_fields(&self) -> BTreeSet<String> {
        self.metrics
            .iter()
            .map(|m| m.source_field.clone())
            .collect()
    }
}

fn parse_dimension(item: &JsonValue) -> Result<RollupDimension, String> {
    let obj = item
        .as_object()
        .ok_or_else(|| "rollup dimension entry must be an object".to_owned())?;
    if let Some(dh) = obj.get("date_histogram") {
        let inner = dh
            .as_object()
            .ok_or_else(|| "date_histogram dimension must be an object".to_owned())?;
        let source_field = inner
            .get("source_field")
            .and_then(JsonValue::as_str)
            .or_else(|| inner.get("field").and_then(JsonValue::as_str))
            .ok_or_else(|| "date_histogram source_field is required".to_owned())?
            .to_owned();
        let target_field = inner
            .get("target_field")
            .and_then(JsonValue::as_str)
            .map(str::to_owned)
            .unwrap_or_else(|| source_field.clone());
        let calendar_interval = inner
            .get("calendar_interval")
            .and_then(JsonValue::as_str)
            .map(str::to_owned);
        let fixed_interval_ms = inner
            .get("fixed_interval_ms")
            .and_then(parse_interval_ms_value)
            .or_else(|| {
                inner
                    .get("fixed_interval")
                    .and_then(parse_interval_ms_value)
            })
            .or_else(|| inner.get("interval").and_then(parse_interval_ms_value))
            .or_else(|| calendar_interval.as_deref().and_then(parse_interval_ms))
            .ok_or_else(|| {
                "date_histogram fixed_interval or calendar_interval is required".to_owned()
            })?;
        let timezone = inner
            .get("timezone")
            .and_then(JsonValue::as_str)
            .map(str::to_owned);
        return Ok(RollupDimension::DateHistogram {
            source_field,
            target_field,
            fixed_interval_ms,
            calendar_interval,
            timezone,
        });
    }
    if let Some(terms) = obj.get("terms") {
        let inner = terms
            .as_object()
            .ok_or_else(|| "terms dimension must be an object".to_owned())?;
        let source_field = inner
            .get("source_field")
            .and_then(JsonValue::as_str)
            .or_else(|| inner.get("field").and_then(JsonValue::as_str))
            .ok_or_else(|| "terms source_field is required".to_owned())?
            .to_owned();
        let target_field = inner
            .get("target_field")
            .and_then(JsonValue::as_str)
            .map(str::to_owned)
            .unwrap_or_else(|| source_field.clone());
        return Ok(RollupDimension::Terms {
            source_field,
            target_field,
        });
    }
    if let Some(hist) = obj.get("histogram") {
        let inner = hist
            .as_object()
            .ok_or_else(|| "histogram dimension must be an object".to_owned())?;
        let source_field = inner
            .get("source_field")
            .and_then(JsonValue::as_str)
            .or_else(|| inner.get("field").and_then(JsonValue::as_str))
            .ok_or_else(|| "histogram source_field is required".to_owned())?
            .to_owned();
        let target_field = inner
            .get("target_field")
            .and_then(JsonValue::as_str)
            .map(str::to_owned)
            .unwrap_or_else(|| source_field.clone());
        let interval = inner
            .get("interval")
            .and_then(JsonValue::as_f64)
            .ok_or_else(|| "histogram interval is required".to_owned())?;
        return Ok(RollupDimension::Histogram {
            source_field,
            target_field,
            interval,
        });
    }
    Err("dimension must be one of date_histogram, terms, or histogram".to_owned())
}

fn parse_metric_entry(item: &JsonValue, out: &mut Vec<RollupMetric>) -> Result<(), String> {
    let obj = item
        .as_object()
        .ok_or_else(|| "rollup metric entry must be an object".to_owned())?;
    let source_field = obj
        .get("source_field")
        .and_then(JsonValue::as_str)
        .or_else(|| obj.get("field").and_then(JsonValue::as_str))
        .ok_or_else(|| "rollup metric source_field is required".to_owned())?
        .to_owned();
    let explicit_target = obj
        .get("target_field")
        .and_then(JsonValue::as_str)
        .map(str::to_owned);
    let mut kinds: Vec<RollupMetricKind> = Vec::new();
    if let Some(kind) = obj.get("type").and_then(JsonValue::as_str) {
        kinds.push(
            RollupMetricKind::parse(kind)
                .ok_or_else(|| format!("unsupported rollup metric type `{kind}`"))?,
        );
    } else if let Some(metrics) = obj.get("metrics") {
        match metrics {
            JsonValue::Array(entries) => {
                for entry in entries {
                    if let Some(name) = entry.as_str() {
                        kinds.push(
                            RollupMetricKind::parse(name)
                                .ok_or_else(|| format!("unsupported rollup metric `{name}`"))?,
                        );
                    } else if let Some(map) = entry.as_object() {
                        for key in map.keys() {
                            if let Some(kind) = RollupMetricKind::parse(key) {
                                kinds.push(kind);
                            }
                        }
                    }
                }
            }
            JsonValue::String(name) => kinds.push(
                RollupMetricKind::parse(name)
                    .ok_or_else(|| format!("unsupported rollup metric `{name}`"))?,
            ),
            _ => return Err("rollup metric `metrics` must be an array".to_owned()),
        }
    } else {
        for key in obj.keys() {
            if let Some(kind) = RollupMetricKind::parse(key) {
                kinds.push(kind);
            }
        }
    }
    if kinds.is_empty() {
        return Err(format!(
            "rollup metric for source_field [{source_field}] must declare at least one metric type"
        ));
    }
    let multiple = kinds.len() > 1;
    for kind in kinds {
        let target_field = match (&explicit_target, multiple) {
            (Some(target), true) => format!("{target}_{}", kind.as_str()),
            (Some(target), false) => target.clone(),
            (None, _) => format!("{source_field}_{}", kind.as_str()),
        };
        out.push(RollupMetric {
            source_field: source_field.clone(),
            target_field,
            kind,
        });
    }
    Ok(())
}

/// Result of a rollup job upsert.
#[derive(Debug, Clone, PartialEq)]
pub struct RollupPutResult {
    /// Stored job.
    pub job: RollupJob,
    /// Whether the job was newly created.
    pub created: bool,
}

/// Deterministic rollup execution checkpoint.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct RollupCheckpoint {
    /// Last processed source document timestamp in Unix epoch milliseconds.
    pub last_processed_timestamp_ms: Option<u64>,
    /// Last processed source document identifier.
    pub last_doc_id: Option<String>,
    /// Composite checkpoint key (`timestamp:doc_id` or `doc_id`).
    pub last_composite_key: Option<String>,
    /// Watermark timestamp used for the last execution.
    pub watermark_ms: u64,
    /// Cumulative source documents processed.
    pub docs_processed: u64,
    /// Cumulative summary buckets written/updated.
    pub buckets_written: u64,
    /// Cumulative execution count.
    pub executions: u64,
    /// Last execution timestamp.
    pub last_run_ms: u64,
    /// Whether a one-time job has processed everything it was to process.
    pub finished: bool,
    /// Why the last run failed; cleared by the next successful run.
    pub failure_reason: Option<String>,
}

impl RollupCheckpoint {
    /// Serializes the checkpoint to JSON.
    #[must_use]
    pub fn to_json(&self) -> JsonValue {
        let mut obj = JsonValue::object();
        obj.insert(
            "last_processed_timestamp_ms",
            self.last_processed_timestamp_ms
                .map_or(JsonValue::Null, JsonValue::u64),
        );
        obj.insert(
            "last_doc_id",
            self.last_doc_id
                .as_ref()
                .map_or(JsonValue::Null, JsonValue::string),
        );
        obj.insert(
            "last_composite_key",
            self.last_composite_key
                .as_ref()
                .map_or(JsonValue::Null, JsonValue::string),
        );
        obj.insert("watermark_ms", JsonValue::u64(self.watermark_ms));
        obj.insert("docs_processed", JsonValue::u64(self.docs_processed));
        obj.insert("buckets_written", JsonValue::u64(self.buckets_written));
        obj.insert("executions", JsonValue::u64(self.executions));
        obj.insert("last_run_ms", JsonValue::u64(self.last_run_ms));
        obj.insert("finished", JsonValue::Bool(self.finished));
        obj.insert(
            "failure_reason",
            self.failure_reason
                .as_ref()
                .map_or(JsonValue::Null, JsonValue::string),
        );
        obj
    }

    /// Parses a checkpoint from JSON.
    #[must_use]
    pub fn from_json(value: &JsonValue) -> Self {
        Self {
            finished: value.get_bool("finished").unwrap_or(false),
            failure_reason: value.get_str("failure_reason").map(str::to_owned),
            last_processed_timestamp_ms: value.get_u64("last_processed_timestamp_ms"),
            last_doc_id: value.get_str("last_doc_id").map(str::to_owned),
            last_composite_key: value.get_str("last_composite_key").map(str::to_owned),
            watermark_ms: value.get_u64("watermark_ms").unwrap_or(0),
            docs_processed: value.get_u64("docs_processed").unwrap_or(0),
            buckets_written: value.get_u64("buckets_written").unwrap_or(0),
            executions: value.get_u64("executions").unwrap_or(0),
            last_run_ms: value.get_u64("last_run_ms").unwrap_or(0),
        }
    }
}

/// Report produced by one rollup execution.
#[derive(Debug, Clone, PartialEq)]
pub struct RollupExecutionReport {
    /// Rollup job identifier.
    pub job_id: String,
    /// Scheduled slot timestamp.
    pub scheduled_slot_ms: u64,
    /// Number of new source documents processed.
    pub processed_docs: u64,
    /// Number of summary buckets written/updated.
    pub buckets_written: u64,
    /// Number of target documents inserted (vs updated).
    pub docs_inserted: u64,
    /// Updated checkpoint after execution.
    pub checkpoint: RollupCheckpoint,
    /// CAS fence sequence number.
    pub fence_seq_no: Option<u64>,
}

impl RollupExecutionReport {
    /// Serializes the execution report to JSON.
    #[must_use]
    pub fn to_json(&self) -> JsonValue {
        let mut obj = JsonValue::object();
        obj.insert("job_id", JsonValue::string(&self.job_id));
        obj.insert("scheduled_slot_ms", JsonValue::u64(self.scheduled_slot_ms));
        obj.insert("processed_docs", JsonValue::u64(self.processed_docs));
        obj.insert("buckets_written", JsonValue::u64(self.buckets_written));
        obj.insert("docs_inserted", JsonValue::u64(self.docs_inserted));
        obj.insert("checkpoint", self.checkpoint.to_json());
        obj.insert(
            "fence_seq_no",
            self.fence_seq_no.map_or(JsonValue::Null, JsonValue::u64),
        );
        obj
    }
}

/// Outcome of a fenced rollup job execution attempt.
#[derive(Debug, Clone, PartialEq)]
#[allow(clippy::large_enum_variant)]
pub enum RollupRunOutcome {
    /// Execution fenced and completed.
    Executed(RollupExecutionReport),
    /// CAS slot fence rejected the attempt before side effects.
    FenceRejected(FenceRejected),
    /// Job not found.
    NotFound(String),
    /// Job is disabled.
    Disabled(String),
}

#[derive(Debug, Clone, Default)]
struct MetricStats {
    count: u64,
    sum: f64,
    min: Option<f64>,
    max: Option<f64>,
}

impl MetricStats {
    fn observe(&mut self, value: f64) {
        if !value.is_finite() {
            return;
        }
        self.count += 1;
        self.sum += value;
        self.min = Some(self.min.map_or(value, |current| current.min(value)));
        self.max = Some(self.max.map_or(value, |current| current.max(value)));
    }

    fn merge(&mut self, other: &Self) {
        self.count = self.count.saturating_add(other.count);
        self.sum += other.sum;
        if let Some(min) = other.min {
            self.min = Some(self.min.map_or(min, |current| current.min(min)));
        }
        if let Some(max) = other.max {
            self.max = Some(self.max.map_or(max, |current| current.max(max)));
        }
    }

    fn avg(&self) -> Option<f64> {
        (self.count > 0).then(|| self.sum / self.count as f64)
    }
}

#[derive(Debug, Clone, Default)]
struct BucketAccumulator {
    doc_count: u64,
    stats: BTreeMap<String, MetricStats>,
}

struct GroupBucket {
    canonical: String,
    fields: BTreeMap<String, JsonValue>,
    acc: BucketAccumulator,
}

#[derive(Debug, Default)]
struct RollupState {
    jobs: BTreeMap<String, RollupJob>,
    checkpoints: BTreeMap<String, RollupCheckpoint>,
}

/// Rollup engine managing job CRUD, fenced incremental execution, and rollup query rewriting.
pub struct RollupEngine {
    backend: Arc<InMemoryDataBackend>,
    lock_store: Arc<dyn JobLockStore>,
    node_id: NodeId,
    clock: Arc<dyn QuorixClock>,
    bucket_epoch: AtomicU64,
    state: Mutex<RollupState>,
}

impl std::fmt::Debug for RollupEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let state = self.lock_state();
        f.debug_struct("RollupEngine")
            .field("node_id", &self.node_id)
            .field("jobs", &state.jobs.len())
            .finish()
    }
}

impl RollupEngine {
    /// Creates a rollup engine wired to backend, lock store, node id, and clock.
    #[must_use]
    pub fn new(
        backend: Arc<InMemoryDataBackend>,
        lock_store: Arc<dyn JobLockStore>,
        node_id: NodeId,
        clock: Arc<dyn QuorixClock>,
    ) -> Self {
        Self {
            backend,
            lock_store,
            node_id,
            clock,
            bucket_epoch: AtomicU64::new(0),
            state: Mutex::new(RollupState::default()),
        }
    }

    /// Creates an in-memory engine suitable for compiled-in defaults.
    #[must_use]
    pub fn in_memory_default() -> Arc<Self> {
        let clock: Arc<dyn QuorixClock> = Arc::new(SystemClock::new());
        let backend = Arc::new(InMemoryDataBackend::new());
        let lock_store = Arc::new(InMemoryJobLockStore::new(Arc::clone(&clock)));
        let node_id = NodeId::new("local-node").expect("static node id is valid");
        Arc::new(Self::new(backend, lock_store, node_id, clock))
    }

    /// Creates an in-memory engine with explicit backend, lock store, node, clock, epoch.
    #[must_use]
    pub fn in_memory_with(
        backend: Arc<InMemoryDataBackend>,
        lock_store: Arc<InMemoryJobLockStore>,
        node_id: NodeId,
        clock: Arc<dyn QuorixClock>,
        bucket_epoch: u64,
    ) -> Arc<Self> {
        let engine = Self::new(backend, lock_store as Arc<dyn JobLockStore>, node_id, clock);
        engine.set_bucket_epoch(bucket_epoch);
        Arc::new(engine)
    }

    /// Returns the shared backend.
    #[must_use]
    pub fn backend(&self) -> Arc<InMemoryDataBackend> {
        Arc::clone(&self.backend)
    }

    /// Returns the job lock store.
    #[must_use]
    pub fn lock_store(&self) -> Arc<dyn JobLockStore> {
        Arc::clone(&self.lock_store)
    }

    /// Returns the engine clock.
    #[must_use]
    pub fn clock(&self) -> Arc<dyn QuorixClock> {
        Arc::clone(&self.clock)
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

    /// Sets the bucket epoch used for scheduled executions.
    pub fn set_bucket_epoch(&self, bucket_epoch: u64) {
        self.bucket_epoch.store(bucket_epoch, Ordering::SeqCst);
    }

    /// Returns the configured bucket epoch.
    #[must_use]
    pub fn bucket_epoch(&self) -> u64 {
        self.bucket_epoch.load(Ordering::SeqCst)
    }

    fn lock_state(&self) -> MutexGuard<'_, RollupState> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Creates or updates a rollup job with optional optimistic concurrency checks.
    ///
    /// # Errors
    ///
    /// Returns [`QuorixError::IllegalArgument`] for invalid input or
    /// [`QuorixError::VersionConflict`] when `if_seq_no`/`if_primary_term` mismatch.
    pub fn put_job(
        &self,
        id_hint: Option<&str>,
        mut job: RollupJob,
        if_seq_no: Option<u64>,
        if_primary_term: Option<u64>,
    ) -> QuorixResult<RollupPutResult> {
        let mut state = self.lock_state();
        let now = self.clock.now_unix_ms();
        let id = match id_hint.map(str::trim).filter(|id| !id.is_empty()) {
            Some(id) => id.to_owned(),
            None if !job.id.trim().is_empty() => job.id.clone(),
            None => {
                return Err(QuorixError::IllegalArgument {
                    reason: "rollup job id is required".to_owned(),
                });
            }
        };
        job.id = id.clone();
        job.last_updated_time_ms = now;
        job.validate()
            .map_err(|reason| QuorixError::IllegalArgument { reason })?;
        let existing = state.jobs.get(&id).cloned();
        let created = existing.is_none();
        match &existing {
            Some(existing) => {
                check_concurrency(
                    "rollup-job-config",
                    &id,
                    existing.seq_no,
                    existing.primary_term,
                    if_seq_no,
                    if_primary_term,
                )?;
                job.seq_no = existing.seq_no.saturating_add(1);
                job.primary_term = existing.primary_term.max(1);
                job.started = existing.started;
                job.creator = existing.creator.clone();
            }
            None => {
                job.seq_no = 0;
                job.primary_term = 1;
            }
        }
        state.jobs.insert(id, job.clone());
        Ok(RollupPutResult { job, created })
    }

    /// Returns a stored rollup job.
    #[must_use]
    pub fn get_job(&self, job_id: &str) -> Option<RollupJob> {
        self.lock_state().jobs.get(job_id).cloned()
    }

    /// Returns all stored rollup jobs sorted by id.
    #[must_use]
    pub fn list_jobs(&self) -> Vec<RollupJob> {
        self.lock_state().jobs.values().cloned().collect()
    }

    /// Deletes a rollup job with optional optimistic concurrency checks.
    ///
    /// # Errors
    ///
    /// Returns [`QuorixError::ResourceNotFound`] or [`QuorixError::VersionConflict`].
    pub fn delete_job(
        &self,
        job_id: &str,
        if_seq_no: Option<u64>,
        if_primary_term: Option<u64>,
    ) -> QuorixResult<RollupJob> {
        let mut state = self.lock_state();
        let Some(existing) = state.jobs.get(job_id).cloned() else {
            return Err(QuorixError::ResourceNotFound {
                resource_type: "rollup-job".to_owned(),
                resource_id: job_id.to_owned(),
                reason: format!("rollup job [{job_id}] not found"),
            });
        };
        check_concurrency(
            "rollup-job-config",
            job_id,
            existing.seq_no,
            existing.primary_term,
            if_seq_no,
            if_primary_term,
        )?;
        state.jobs.remove(job_id);
        state.checkpoints.remove(job_id);
        self.backend
            .remove_checkpoint(&rollup_checkpoint_key(job_id));
        Ok(existing)
    }

    /// Marks a rollup job started.
    ///
    /// # Errors
    ///
    /// Returns [`QuorixError::ResourceNotFound`] when the job does not exist.
    pub fn start_job(&self, job_id: &str) -> QuorixResult<RollupJob> {
        let mut state = self.lock_state();
        let Some(job) = state.jobs.get_mut(job_id) else {
            return Err(QuorixError::ResourceNotFound {
                resource_type: "rollup-job".to_owned(),
                resource_id: job_id.to_owned(),
                reason: format!("rollup job [{job_id}] not found"),
            });
        };
        job.started = true;
        job.enabled = true;
        let started = job.clone();
        if let Some(mut checkpoint) = state.checkpoints.get(job_id).cloned()
            && checkpoint.finished
        {
            checkpoint.finished = false;
            self.save_checkpoint(&mut state, job_id, checkpoint);
        }
        Ok(started)
    }

    /// Records that a run of `job_id` failed, so it is tried again after its interval.
    pub fn record_failure(&self, job_id: &str, now_ms: u64, reason: &str) {
        let mut state = self.lock_state();
        let mut checkpoint = state.checkpoints.get(job_id).cloned().unwrap_or_default();
        checkpoint.last_run_ms = now_ms;
        checkpoint.executions = checkpoint.executions.saturating_add(1);
        checkpoint.failure_reason = Some(reason.to_owned());
        self.save_checkpoint(&mut state, job_id, checkpoint);
    }

    /// Records that a one-time rollup job has nothing left to process.
    pub fn mark_finished(&self, job_id: &str) {
        let mut state = self.lock_state();
        let mut checkpoint = state.checkpoints.get(job_id).cloned().unwrap_or_default();
        if checkpoint.finished {
            return;
        }
        checkpoint.finished = true;
        self.save_checkpoint(&mut state, job_id, checkpoint);
    }

    /// Marks a rollup job stopped.
    ///
    /// # Errors
    ///
    /// Returns [`QuorixError::ResourceNotFound`] when the job does not exist.
    pub fn stop_job(&self, job_id: &str) -> QuorixResult<RollupJob> {
        let mut state = self.lock_state();
        let Some(job) = state.jobs.get_mut(job_id) else {
            return Err(QuorixError::ResourceNotFound {
                resource_type: "rollup-job".to_owned(),
                resource_id: job_id.to_owned(),
                reason: format!("rollup job [{job_id}] not found"),
            });
        };
        job.started = false;
        Ok(job.clone())
    }

    /// Returns the persisted checkpoint for `job_id`.
    #[must_use]
    pub fn checkpoint_of(&self, job_id: &str) -> Option<RollupCheckpoint> {
        let mut state = self.lock_state();
        if let Some(value) = self.backend.get_checkpoint(&rollup_checkpoint_key(job_id)) {
            let persisted = RollupCheckpoint::from_json(&value);
            state
                .checkpoints
                .insert(job_id.to_owned(), persisted.clone());
            return Some(persisted);
        }
        state.checkpoints.get(job_id).cloned()
    }

    fn save_checkpoint(&self, state: &mut RollupState, job_id: &str, checkpoint: RollupCheckpoint) {
        self.backend
            .put_checkpoint(&rollup_checkpoint_key(job_id), checkpoint.to_json());
        state.checkpoints.insert(job_id.to_owned(), checkpoint);
    }

    /// Returns explain JSON for `job_id`.
    #[must_use]
    pub fn explain_json(&self, job_id: &str) -> Option<JsonValue> {
        let job = self.get_job(job_id)?;
        let checkpoint = self.checkpoint_of(job_id).unwrap_or_default();
        let status = if checkpoint.finished {
            "finished"
        } else if checkpoint.failure_reason.is_some() && job.started {
            "failed"
        } else if !job.enabled || !job.started {
            "stopped"
        } else if checkpoint.executions == 0 {
            "init"
        } else {
            "started"
        };
        let mut stats = JsonValue::object();
        stats.insert("pages_processed", JsonValue::u64(checkpoint.executions));
        stats.insert(
            "documents_processed",
            JsonValue::u64(checkpoint.docs_processed),
        );
        stats.insert(
            "rollups_indexed",
            JsonValue::u64(checkpoint.buckets_written),
        );
        stats.insert("index_time_in_millis", JsonValue::u64(0));
        stats.insert("search_time_in_millis", JsonValue::u64(0));
        let mut metadata = JsonValue::object();
        metadata.insert("rollup_id", JsonValue::string(&job.id));
        metadata.insert(
            "last_updated_time",
            JsonValue::u64(if checkpoint.last_run_ms > 0 {
                checkpoint.last_run_ms
            } else {
                job.last_updated_time_ms
            }),
        );
        metadata.insert("status", JsonValue::string(status));
        metadata.insert(
            "failure_reason",
            checkpoint
                .failure_reason
                .as_deref()
                .map_or(JsonValue::Null, JsonValue::string),
        );
        metadata.insert("stats", stats);
        let mut entry = JsonValue::object();
        entry.insert(
            "metadata_id",
            JsonValue::string(format!("{:016x}", stable_hash64(&job.id))),
        );
        entry.insert("rollup_metadata", metadata);
        let mut root = JsonValue::object();
        root.insert(job_id, entry);
        Some(root)
    }

    /// Attempts to execute a rollup job slot behind the mandatory CAS slot fence.
    #[must_use]
    pub fn run_job_at(
        &self,
        job_id: &str,
        scheduled_slot_ms: u64,
        bucket_epoch: u64,
    ) -> RollupRunOutcome {
        let Some(job) = self.get_job(job_id) else {
            return RollupRunOutcome::NotFound(job_id.to_owned());
        };
        if !job.enabled {
            return RollupRunOutcome::Disabled(job_id.to_owned());
        }
        let fence = match self.lock_store.try_acquire_slot(
            &job.id,
            scheduled_slot_ms,
            &self.node_id,
            bucket_epoch,
        ) {
            Ok(fence) => fence,
            Err(rejected) => return RollupRunOutcome::FenceRejected(rejected),
        };
        let report = self.execute_locked(&job, scheduled_slot_ms, Some(fence.seq_no));
        RollupRunOutcome::Executed(report)
    }

    /// Runs a rollup job using the current clock-derived schedule slot and bucket epoch.
    #[must_use]
    pub fn run_job_due(&self, job_id: &str) -> RollupRunOutcome {
        let Some(job) = self.get_job(job_id) else {
            return RollupRunOutcome::NotFound(job_id.to_owned());
        };
        let now = self.clock.now_unix_ms();
        let slot_ms = interval_slot(now, job.schedule_interval_ms);
        self.run_job_at(job_id, slot_ms, self.bucket_epoch())
    }

    /// Convenience execution returning a report or an error string.
    ///
    /// # Errors
    ///
    /// Returns an error string when the job is missing, disabled, or CAS fenced.
    pub fn execute_job(&self, job_id: &str) -> Result<RollupExecutionReport, String> {
        match self.run_job_due(job_id) {
            RollupRunOutcome::Executed(report) => Ok(report),
            RollupRunOutcome::FenceRejected(rejected) => Err(rejected.to_string()),
            RollupRunOutcome::NotFound(id) => Err(format!("rollup job [{id}] not found")),
            RollupRunOutcome::Disabled(id) => Err(format!("rollup job [{id}] is disabled")),
        }
    }

    /// Alias for [`Self::execute_job`].
    ///
    /// # Errors
    ///
    /// Returns an error string when the job is missing, disabled, or CAS fenced.
    pub fn run_job(&self, job_id: &str) -> Result<RollupExecutionReport, String> {
        self.execute_job(job_id)
    }

    /// Executes a rollup job at an explicit scheduled slot and bucket epoch.
    ///
    /// # Errors
    ///
    /// Returns an error string when the job is missing, disabled, or CAS fenced.
    pub fn execute_job_at(
        &self,
        job_id: &str,
        scheduled_slot_ms: u64,
        bucket_epoch: u64,
    ) -> Result<RollupExecutionReport, String> {
        match self.run_job_at(job_id, scheduled_slot_ms, bucket_epoch) {
            RollupRunOutcome::Executed(report) => Ok(report),
            RollupRunOutcome::FenceRejected(rejected) => Err(rejected.to_string()),
            RollupRunOutcome::NotFound(id) => Err(format!("rollup job [{id}] not found")),
            RollupRunOutcome::Disabled(id) => Err(format!("rollup job [{id}] is disabled")),
        }
    }

    fn execute_locked(
        &self,
        job: &RollupJob,
        scheduled_slot_ms: u64,
        fence_seq_no: Option<u64>,
    ) -> RollupExecutionReport {
        let now = self.clock.now_unix_ms();
        let watermark = now.saturating_sub(job.delay);
        let previous = self.checkpoint_of(&job.id).unwrap_or_default();
        let metric_fields = job.metric_source_fields();
        let visible = self
            .backend
            .visible_documents(&job.source_index, &job.creator);
        let date_dim = job.date_dimension();
        let cursor_ts = previous
            .last_processed_timestamp_ms
            .map(|ts| ts as i64)
            .unwrap_or(i64::MIN);
        let cursor_id = previous.last_doc_id.clone();

        struct PendingDoc {
            sort_ts: i64,
            id: String,
            source: JsonValue,
        }
        let mut pending: Vec<PendingDoc> = Vec::new();
        for doc in visible {
            if let Some(RollupDimension::DateHistogram { source_field, .. }) = date_dim {
                let Some(ts_value) = field_value(&doc.source, source_field) else {
                    continue;
                };
                let Some(ts) = parse_timestamp_ms(ts_value) else {
                    continue;
                };
                if ts > watermark as i64 {
                    continue;
                }
                if ts < cursor_ts {
                    continue;
                }
                if ts == cursor_ts
                    && cursor_id
                        .as_ref()
                        .is_some_and(|last_id| doc.id.as_str() <= last_id.as_str())
                {
                    continue;
                }
                pending.push(PendingDoc {
                    sort_ts: ts,
                    id: doc.id,
                    source: doc.source,
                });
            } else {
                if let Some(last_id) = &cursor_id
                    && doc.id.as_str() <= last_id.as_str()
                {
                    continue;
                }
                pending.push(PendingDoc {
                    sort_ts: 0,
                    id: doc.id,
                    source: doc.source,
                });
            }
        }
        pending.sort_by(|a, b| a.sort_ts.cmp(&b.sort_ts).then_with(|| a.id.cmp(&b.id)));

        // Apply page_size limit to source documents processed per execution.
        let page_size = job.page_size.max(1);
        if pending.len() > page_size {
            pending.truncate(page_size);
        }

        let mut groups: BTreeMap<String, GroupBucket> = BTreeMap::new();
        for doc in &pending {
            let Some((canonical, fields)) = compute_group_key(job, &doc.source) else {
                continue;
            };
            let bucket = groups
                .entry(canonical.clone())
                .or_insert_with(|| GroupBucket {
                    canonical,
                    fields,
                    acc: BucketAccumulator::default(),
                });
            bucket.acc.doc_count = bucket.acc.doc_count.saturating_add(1);
            for field in &metric_fields {
                if let Some(value) = field_as_f64(&doc.source, field) {
                    bucket
                        .acc
                        .stats
                        .entry(field.clone())
                        .or_default()
                        .observe(value);
                }
            }
        }

        let mut docs_inserted = 0u64;
        for bucket in groups.values() {
            let doc_id = format!("{:016x}", stable_hash64(&bucket.canonical));
            let existing = self
                .backend
                .document(&job.target_index, &doc_id)
                .map(|doc| doc.source);
            let mut merged = match existing.as_ref() {
                Some(source) => parse_existing_accumulator(source, &metric_fields),
                None => BucketAccumulator::default(),
            };
            merged.doc_count = merged.doc_count.saturating_add(bucket.acc.doc_count);
            for (field, stats) in &bucket.acc.stats {
                merged.stats.entry(field.clone()).or_default().merge(stats);
            }
            let summary = build_summary_source(job, &bucket.canonical, &bucket.fields, &merged);
            let inserted =
                self.backend
                    .upsert_document_as(&job.target_index, &doc_id, summary, &job.creator);
            if inserted {
                docs_inserted += 1;
            }
        }

        let mut checkpoint = previous;
        if let Some(last) = pending.last() {
            checkpoint.last_processed_timestamp_ms = if date_dim.is_some() {
                Some(last.sort_ts.max(0) as u64)
            } else {
                None
            };
            checkpoint.last_doc_id = Some(last.id.clone());
            checkpoint.last_composite_key = Some(if date_dim.is_some() {
                format!("{}:{}", last.sort_ts, last.id)
            } else {
                last.id.clone()
            });
        }
        checkpoint.watermark_ms = watermark;
        checkpoint.docs_processed = checkpoint
            .docs_processed
            .saturating_add(pending.len() as u64);
        checkpoint.buckets_written = checkpoint
            .buckets_written
            .saturating_add(groups.len() as u64);
        checkpoint.executions = checkpoint.executions.saturating_add(1);
        checkpoint.last_run_ms = now;
        checkpoint.failure_reason = None;
        {
            let mut state = self.lock_state();
            self.save_checkpoint(&mut state, &job.id, checkpoint.clone());
        }

        RollupExecutionReport {
            job_id: job.id.clone(),
            scheduled_slot_ms,
            processed_docs: pending.len() as u64,
            buckets_written: groups.len() as u64,
            docs_inserted,
            checkpoint,
            fence_seq_no,
        }
    }

    /// Rewrites an aggregation query targeting the rollup source index so it reads the
    /// pre-aggregated target summary documents with exact equivalence.
    ///
    /// # Errors
    ///
    /// Returns an error string when the job is unknown or the query references a field that is
    /// not covered by the rollup configuration.
    pub fn rewrite_query(&self, job_id: &str, query: &JsonValue) -> Result<JsonValue, String> {
        let job = self
            .get_job(job_id)
            .ok_or_else(|| format!("rollup job [{job_id}] not found"))?;
        rewrite_rollup_query(&job, query)
    }

    /// Executes a search aggregation query against source documents (reference path).
    ///
    /// # Errors
    ///
    /// Returns an error string when the job is missing or query evaluation fails.
    pub fn execute_source_search(
        &self,
        job_id: &str,
        query: &JsonValue,
        sec: &SecurityContext,
    ) -> Result<JsonValue, String> {
        let job = self
            .get_job(job_id)
            .ok_or_else(|| format!("rollup job [{job_id}] not found"))?;
        let effective_sec = if is_admin(sec) { &job.creator } else { sec };
        let docs = self
            .backend
            .visible_documents(&job.source_index, effective_sec);
        evaluate_search(&docs, query)
    }

    /// Rewrites `query` and executes it against the rollup target summary documents.
    ///
    /// # Errors
    ///
    /// Returns an error string when the job is missing, rewrite fails, or evaluation fails.
    pub fn execute_rollup_search(
        &self,
        job_id: &str,
        query: &JsonValue,
        sec: &SecurityContext,
    ) -> Result<JsonValue, String> {
        let job = self
            .get_job(job_id)
            .ok_or_else(|| format!("rollup job [{job_id}] not found"))?;
        let rewritten = rewrite_rollup_query(&job, query)?;
        let docs = self.backend.visible_documents(&job.target_index, sec);
        evaluate_search(&docs, &rewritten)
    }
}

fn rollup_checkpoint_key(job_id: &str) -> String {
    format!("rollup:checkpoint:{job_id}")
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

fn compute_group_key(
    job: &RollupJob,
    source: &JsonValue,
) -> Option<(String, BTreeMap<String, JsonValue>)> {
    let mut parts = Vec::with_capacity(job.dimensions.len());
    let mut fields = BTreeMap::new();
    for dimension in &job.dimensions {
        match dimension {
            RollupDimension::DateHistogram {
                source_field,
                target_field,
                fixed_interval_ms,
                ..
            } => {
                let value = field_value(source, source_field)?;
                let ts = parse_timestamp_ms(value)?;
                let interval = (*fixed_interval_ms).max(1) as i64;
                let bucket = ts.div_euclid(interval) * interval;
                fields.insert(target_field.clone(), JsonValue::i64(bucket));
                parts.push(format!("{target_field}={bucket}"));
            }
            RollupDimension::Terms {
                source_field,
                target_field,
            } => {
                let value = field_value(source, source_field)
                    .cloned()
                    .unwrap_or(JsonValue::Null);
                let key = plain_key(&value);
                fields.insert(target_field.clone(), value);
                parts.push(format!("{target_field}={key}"));
            }
            RollupDimension::Histogram {
                source_field,
                target_field,
                interval,
            } => {
                let value = field_as_f64(source, source_field);
                match value {
                    Some(number) => {
                        let bucket = (number / *interval).floor() * *interval;
                        fields.insert(target_field.clone(), JsonValue::Number(bucket));
                        parts.push(format!("{target_field}={bucket}"));
                    }
                    None => {
                        fields.insert(target_field.clone(), JsonValue::Null);
                        parts.push(format!("{target_field}=null"));
                    }
                }
            }
        }
    }
    Some((parts.join("|"), fields))
}

fn parse_existing_accumulator(
    source: &JsonValue,
    metric_fields: &BTreeSet<String>,
) -> BucketAccumulator {
    let mut acc = BucketAccumulator {
        doc_count: source.get_u64("doc_count").unwrap_or(0),
        stats: BTreeMap::new(),
    };
    let stats_obj = source.get("rollup_stats");
    for field in metric_fields {
        let mut stats = MetricStats::default();
        if let Some(entry) = stats_obj.and_then(|obj| obj.get(field)) {
            stats.count = entry.get_u64("count").unwrap_or(0);
            stats.sum = entry.get_f64("sum").unwrap_or(0.0);
            stats.min = entry.get_f64("min");
            stats.max = entry.get_f64("max");
        }
        acc.stats.insert(field.clone(), stats);
    }
    acc
}

fn build_summary_source(
    job: &RollupJob,
    canonical_key: &str,
    fields: &BTreeMap<String, JsonValue>,
    acc: &BucketAccumulator,
) -> JsonValue {
    let mut source = JsonValue::object();
    for (field, value) in fields {
        source.insert(field.clone(), value.clone());
    }
    source.insert("doc_count", JsonValue::u64(acc.doc_count));

    let mut stats_json = JsonValue::object();
    for field in job.metric_source_fields() {
        let stats = acc.stats.get(&field).cloned().unwrap_or_default();
        let mut entry = JsonValue::object();
        entry.insert("sum", JsonValue::Number(stats.sum));
        entry.insert("count", JsonValue::u64(stats.count));
        entry.insert("min", stats.min.map_or(JsonValue::Null, JsonValue::Number));
        entry.insert("max", stats.max.map_or(JsonValue::Null, JsonValue::Number));
        entry.insert(
            "avg",
            stats.avg().map_or(JsonValue::Null, JsonValue::Number),
        );
        stats_json.insert(field, entry);
    }
    source.insert("rollup_stats", stats_json);

    for metric in &job.metrics {
        let stats = acc
            .stats
            .get(&metric.source_field)
            .cloned()
            .unwrap_or_default();
        let value = match metric.kind {
            RollupMetricKind::Avg => stats.avg().map_or(JsonValue::Null, JsonValue::Number),
            RollupMetricKind::Sum => JsonValue::Number(stats.sum),
            RollupMetricKind::Min => stats.min.map_or(JsonValue::Null, JsonValue::Number),
            RollupMetricKind::Max => stats.max.map_or(JsonValue::Null, JsonValue::Number),
            RollupMetricKind::ValueCount => JsonValue::u64(stats.count),
        };
        source.insert(metric.target_field.clone(), value);
    }

    let mut meta = JsonValue::object();
    meta.insert("job_id", JsonValue::string(&job.id));
    meta.insert("source_index", JsonValue::string(&job.source_index));
    meta.insert("group_key", JsonValue::string(canonical_key));
    let mut dims = JsonValue::object();
    for (field, value) in fields {
        dims.insert(field.clone(), value.clone());
    }
    meta.insert("dimensions", dims);
    source.insert("_rollup", meta);
    source
}

/// Rewrites an incoming query targeting a rolled-up index into a query over the rollup summary
/// documents using exact weighted statistics from `rollup_stats`.
///
/// # Errors
///
/// Returns an error string when the query references fields not covered by the rollup job.
pub fn rewrite_rollup_query(job: &RollupJob, query: &JsonValue) -> Result<JsonValue, String> {
    let mut rewritten = match query.as_object() {
        Some(map) => {
            let mut out = JsonValue::object();
            for (key, value) in map {
                out.insert(key.clone(), value.clone());
            }
            out
        }
        None => return Err("rollup query must be a JSON object".to_owned()),
    };
    if rewritten.get("size").is_none() {
        rewritten.insert("size", JsonValue::u64(0));
    }
    if let Some(query_clause) = rewritten.get("query").cloned() {
        let mapped = rewrite_query_clause(job, &query_clause)?;
        rewritten.insert("query", mapped);
    }
    if let Some(aggs) = rewritten.get("aggs").cloned() {
        let mapped = rewrite_aggs(job, &aggs)?;
        rewritten.insert("aggs", mapped);
    }
    if let Some(aggs) = rewritten.get("aggregations").cloned() {
        let mapped = rewrite_aggs(job, &aggs)?;
        rewritten.insert("aggregations", mapped);
    }
    let mut meta = JsonValue::object();
    meta.insert("job_id", JsonValue::string(&job.id));
    meta.insert("source_index", JsonValue::string(&job.source_index));
    meta.insert("target_index", JsonValue::string(&job.target_index));
    rewritten.insert("_rollup", meta);
    Ok(rewritten)
}

fn dimension_for_source<'a>(job: &'a RollupJob, field: &str) -> Option<&'a RollupDimension> {
    job.dimensions
        .iter()
        .find(|dim| dim.source_field() == field || dim.target_field() == field)
}

fn dimension_target_field(job: &RollupJob, field: &str) -> Result<String, String> {
    if let Some(dim) = dimension_for_source(job, field) {
        return Ok(dim.target_field().to_owned());
    }
    Err(format!("field [{field}] is not a rollup dimension"))
}

fn metric_source_field(job: &RollupJob, field: &str) -> Result<String, String> {
    if field.starts_with("rollup_stats.") {
        let mut parts = field.split('.');
        let _ = parts.next();
        if let Some(source) = parts.next() {
            return Ok(source.to_owned());
        }
    }
    if job.metrics.iter().any(|m| m.source_field == field) {
        return Ok(field.to_owned());
    }
    if let Some(metric) = job.metrics.iter().find(|m| m.target_field == field) {
        return Ok(metric.source_field.clone());
    }
    Err(format!("field [{field}] is not a rollup metric"))
}

fn rewrite_aggs(job: &RollupJob, aggs: &JsonValue) -> Result<JsonValue, String> {
    let Some(map) = aggs.as_object() else {
        return Err("aggregations must be a JSON object".to_owned());
    };
    let mut out = JsonValue::object();
    for (name, spec) in map {
        out.insert(name.clone(), rewrite_agg_spec(job, spec)?);
    }
    Ok(out)
}

fn rewrite_agg_spec(job: &RollupJob, spec: &JsonValue) -> Result<JsonValue, String> {
    let Some(map) = spec.as_object() else {
        return Err("aggregation spec must be a JSON object".to_owned());
    };
    let sub_aggs = map.get("aggs").or_else(|| map.get("aggregations")).cloned();
    let agg_type = [
        "date_histogram",
        "terms",
        "histogram",
        "sum",
        "avg",
        "min",
        "max",
        "value_count",
        "cardinality",
        "weighted_avg",
        "scripted_metric",
    ]
    .into_iter()
    .find(|kind| map.contains_key(*kind))
    .ok_or_else(|| "aggregation spec is missing a supported aggregation type".to_owned())?;

    let mut out = JsonValue::object();
    match agg_type {
        "date_histogram" | "terms" | "histogram" => {
            let inner = map
                .get(agg_type)
                .and_then(JsonValue::as_object)
                .ok_or_else(|| format!("{agg_type} aggregation must be an object"))?;
            let mut inner_out = JsonValue::object();
            for (key, value) in inner {
                inner_out.insert(key.clone(), value.clone());
            }
            let field = inner
                .get("field")
                .and_then(JsonValue::as_str)
                .or_else(|| inner.get("source_field").and_then(JsonValue::as_str))
                .ok_or_else(|| format!("{agg_type} aggregation requires field"))?;
            let target = dimension_target_field(job, field)?;
            inner_out.insert("field", JsonValue::string(target));
            out.insert(agg_type, inner_out);
            // Preserve meta/order params if any.
            for (key, value) in map {
                if key != agg_type
                    && key != "aggs"
                    && key != "aggregations"
                    && out.get(key).is_none()
                {
                    out.insert(key.clone(), value.clone());
                }
            }
        }
        "sum" | "avg" | "min" | "max" | "value_count" => {
            let inner = map
                .get(agg_type)
                .and_then(JsonValue::as_object)
                .ok_or_else(|| format!("{agg_type} aggregation must be an object"))?;
            let field = inner
                .get("field")
                .and_then(JsonValue::as_str)
                .or_else(|| inner.get("source_field").and_then(JsonValue::as_str))
                .ok_or_else(|| format!("{agg_type} aggregation requires field"))?;
            let source_field = metric_source_field(job, field)?;
            match agg_type {
                "sum" => {
                    let mut inner_out = JsonValue::object();
                    inner_out.insert(
                        "field",
                        JsonValue::string(format!("rollup_stats.{source_field}.sum")),
                    );
                    out.insert("sum", inner_out);
                }
                "avg" => {
                    let mut value = JsonValue::object();
                    value.insert(
                        "field",
                        JsonValue::string(format!("rollup_stats.{source_field}.avg")),
                    );
                    let mut weight = JsonValue::object();
                    weight.insert(
                        "field",
                        JsonValue::string(format!("rollup_stats.{source_field}.count")),
                    );
                    let mut weighted = JsonValue::object();
                    weighted.insert("value", value);
                    weighted.insert("weight", weight);
                    out.insert("weighted_avg", weighted);
                }
                "min" => {
                    let mut inner_out = JsonValue::object();
                    inner_out.insert(
                        "field",
                        JsonValue::string(format!("rollup_stats.{source_field}.min")),
                    );
                    out.insert("min", inner_out);
                }
                "max" => {
                    let mut inner_out = JsonValue::object();
                    inner_out.insert(
                        "field",
                        JsonValue::string(format!("rollup_stats.{source_field}.max")),
                    );
                    out.insert("max", inner_out);
                }
                "value_count" => {
                    let mut inner_out = JsonValue::object();
                    inner_out.insert(
                        "field",
                        JsonValue::string(format!("rollup_stats.{source_field}.count")),
                    );
                    out.insert("sum", inner_out);
                }
                _ => {}
            }
        }
        other => {
            return Err(format!("unsupported rollup aggregation type `{other}`"));
        }
    }
    if let Some(sub) = sub_aggs {
        let mapped = rewrite_aggs(job, &sub)?;
        out.insert("aggs", mapped);
    }
    Ok(out)
}

fn rewrite_query_clause(job: &RollupJob, clause: &JsonValue) -> Result<JsonValue, String> {
    let Some(map) = clause.as_object() else {
        return Ok(clause.clone());
    };
    let mut out = JsonValue::object();
    for (key, value) in map {
        let mapped = match key.as_str() {
            "term" | "terms" | "range" | "exists" | "wildcard" | "match" => {
                rewrite_field_clause(job, key, value)?
            }
            "bool" => {
                if let Some(bool_map) = value.as_object() {
                    let mut bool_out = JsonValue::object();
                    for (clause_key, clause_value) in bool_map {
                        if matches!(
                            clause_key.as_str(),
                            "must" | "filter" | "should" | "must_not"
                        ) {
                            match clause_value {
                                JsonValue::Array(items) => {
                                    let mut mapped_items = Vec::with_capacity(items.len());
                                    for item in items {
                                        mapped_items.push(rewrite_query_clause(job, item)?);
                                    }
                                    bool_out
                                        .insert(clause_key.clone(), JsonValue::Array(mapped_items));
                                }
                                single => {
                                    bool_out.insert(
                                        clause_key.clone(),
                                        rewrite_query_clause(job, single)?,
                                    );
                                }
                            }
                        } else {
                            bool_out.insert(clause_key.clone(), clause_value.clone());
                        }
                    }
                    bool_out
                } else {
                    value.clone()
                }
            }
            _ => value.clone(),
        };
        out.insert(key.clone(), mapped);
    }
    Ok(out)
}

fn rewrite_field_clause(
    job: &RollupJob,
    clause: &str,
    value: &JsonValue,
) -> Result<JsonValue, String> {
    if clause == "exists" {
        let Some(field) = value.get_str("field") else {
            return Ok(value.clone());
        };
        let mut out = JsonValue::object();
        for (k, v) in value.as_object().into_iter().flatten() {
            out.insert(k.clone(), v.clone());
        }
        let target = dimension_target_field(job, field).unwrap_or_else(|_| field.to_owned());
        out.insert("field", JsonValue::string(target));
        return Ok(out);
    }
    let Some(map) = value.as_object() else {
        return Ok(value.clone());
    };
    let mut out = JsonValue::object();
    for (field, inner) in map {
        let mapped_field = match dimension_target_field(job, field) {
            Ok(target) => target,
            Err(_) => {
                if clause == "range" {
                    // Range filters on metrics are not supported exactly on summaries.
                    return Err(format!(
                        "range filter field [{field}] is not a rollup dimension"
                    ));
                }
                field.clone()
            }
        };
        out.insert(mapped_field, inner.clone());
    }
    Ok(out)
}

fn doc_weight(doc: &DataDocument) -> f64 {
    if doc.source.get("_rollup").is_some() {
        doc.source.get_u64("doc_count").unwrap_or(1) as f64
    } else {
        1.0
    }
}

fn evaluate_search(docs: &[DataDocument], query: &JsonValue) -> Result<JsonValue, String> {
    let filtered: Vec<&DataDocument> = docs
        .iter()
        .filter(|doc| match query.get("query") {
            Some(filter) => query_matches(filter, &doc.source),
            None => true,
        })
        .collect();
    let total = filtered.iter().map(|doc| doc_weight(doc)).sum::<f64>();
    let aggs = query.get("aggs").or_else(|| query.get("aggregations"));
    let mut aggregations = JsonValue::object();
    if let Some(aggs) = aggs {
        let Some(map) = aggs.as_object() else {
            return Err("aggregations must be an object".to_owned());
        };
        for (name, spec) in map {
            aggregations.insert(name.clone(), evaluate_agg(&filtered, spec)?);
        }
    }
    let mut total_obj = JsonValue::object();
    total_obj.insert("value", JsonValue::Number(total));
    total_obj.insert("relation", JsonValue::string("eq"));
    let mut hits_obj = JsonValue::object();
    hits_obj.insert("total", total_obj);
    hits_obj.insert("hits", JsonValue::Array(Vec::new()));
    let mut root = JsonValue::object();
    root.insert("hits", hits_obj);
    root.insert("aggregations", aggregations);
    Ok(root)
}

fn evaluate_agg(docs: &[&DataDocument], spec: &JsonValue) -> Result<JsonValue, String> {
    let Some(map) = spec.as_object() else {
        return Err("aggregation spec must be an object".to_owned());
    };
    let agg_type = [
        "date_histogram",
        "terms",
        "histogram",
        "sum",
        "avg",
        "min",
        "max",
        "value_count",
        "cardinality",
        "weighted_avg",
    ]
    .into_iter()
    .find(|kind| map.contains_key(*kind))
    .ok_or_else(|| "aggregation spec is missing a supported aggregation type".to_owned())?;
    let sub_aggs = map
        .get("aggs")
        .or_else(|| map.get("aggregations"))
        .and_then(JsonValue::as_object);
    match agg_type {
        "date_histogram" => {
            let params = map
                .get("date_histogram")
                .and_then(JsonValue::as_object)
                .ok_or_else(|| "date_histogram must be an object".to_owned())?;
            let field = params
                .get("field")
                .and_then(JsonValue::as_str)
                .or_else(|| params.get("source_field").and_then(JsonValue::as_str))
                .ok_or_else(|| "date_histogram field is required".to_owned())?;
            let interval_ms = params
                .get("fixed_interval")
                .and_then(parse_interval_ms_value)
                .or_else(|| {
                    params
                        .get("calendar_interval")
                        .and_then(parse_interval_ms_value)
                })
                .or_else(|| params.get("interval").and_then(parse_interval_ms_value))
                .ok_or_else(|| "date_histogram interval is required".to_owned())?
                .max(1);
            let mut buckets: BTreeMap<i64, Vec<&DataDocument>> = BTreeMap::new();
            for doc in docs {
                let Some(value) = field_value(&doc.source, field) else {
                    continue;
                };
                let Some(ts) = parse_timestamp_ms(value) else {
                    continue;
                };
                let interval = interval_ms as i64;
                let bucket = ts.div_euclid(interval) * interval;
                buckets.entry(bucket).or_default().push(doc);
            }
            let mut out_buckets = Vec::with_capacity(buckets.len());
            for (bucket, bucket_docs) in buckets {
                let mut obj = JsonValue::object();
                obj.insert("key", JsonValue::i64(bucket));
                obj.insert("doc_count", JsonValue::Number(weighted_count(&bucket_docs)));
                if let Some(sub) = sub_aggs {
                    for (name, sub_spec) in sub {
                        obj.insert(name.clone(), evaluate_agg(&bucket_docs, sub_spec)?);
                    }
                }
                out_buckets.push(obj);
            }
            let mut out = JsonValue::object();
            out.insert("buckets", JsonValue::Array(out_buckets));
            Ok(out)
        }
        "terms" => {
            let params = map
                .get("terms")
                .and_then(JsonValue::as_object)
                .ok_or_else(|| "terms must be an object".to_owned())?;
            let field = params
                .get("field")
                .and_then(JsonValue::as_str)
                .or_else(|| params.get("source_field").and_then(JsonValue::as_str))
                .ok_or_else(|| "terms field is required".to_owned())?;
            let size = params
                .get("size")
                .and_then(JsonValue::as_u64)
                .map(|v| v as usize)
                .unwrap_or(10);
            let mut groups: BTreeMap<String, (JsonValue, Vec<&DataDocument>)> = BTreeMap::new();
            for doc in docs {
                let value = field_value(&doc.source, field)
                    .cloned()
                    .unwrap_or(JsonValue::Null);
                let key = plain_key(&value);
                groups
                    .entry(key)
                    .or_insert_with(|| (value, Vec::new()))
                    .1
                    .push(doc);
            }
            let mut entries: Vec<(String, JsonValue, Vec<&DataDocument>)> = groups
                .into_iter()
                .map(|(key, (value, docs))| (key, value, docs))
                .collect();
            entries.sort_by(|a, b| {
                let count_a = weighted_count(&a.2);
                let count_b = weighted_count(&b.2);
                count_b
                    .partial_cmp(&count_a)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| a.0.cmp(&b.0))
            });
            let mut out_buckets = Vec::new();
            for (_, key_value, bucket_docs) in entries.into_iter().take(size) {
                let mut obj = JsonValue::object();
                obj.insert("key", key_value);
                obj.insert("doc_count", JsonValue::Number(weighted_count(&bucket_docs)));
                if let Some(sub) = sub_aggs {
                    for (name, sub_spec) in sub {
                        obj.insert(name.clone(), evaluate_agg(&bucket_docs, sub_spec)?);
                    }
                }
                out_buckets.push(obj);
            }
            let mut out = JsonValue::object();
            out.insert("buckets", JsonValue::Array(out_buckets));
            Ok(out)
        }
        "histogram" => {
            let params = map
                .get("histogram")
                .and_then(JsonValue::as_object)
                .ok_or_else(|| "histogram must be an object".to_owned())?;
            let field = params
                .get("field")
                .and_then(JsonValue::as_str)
                .or_else(|| params.get("source_field").and_then(JsonValue::as_str))
                .ok_or_else(|| "histogram field is required".to_owned())?;
            let interval = params
                .get("interval")
                .and_then(JsonValue::as_f64)
                .filter(|v| *v > 0.0)
                .ok_or_else(|| "histogram interval must be > 0".to_owned())?;
            let mut buckets: BTreeMap<i64, Vec<&DataDocument>> = BTreeMap::new();
            for doc in docs {
                if let Some(value) = field_as_f64(&doc.source, field) {
                    let idx = (value / interval).floor() as i64;
                    buckets.entry(idx).or_default().push(doc);
                }
            }
            let mut out_buckets = Vec::new();
            for (idx, bucket_docs) in buckets {
                let mut obj = JsonValue::object();
                obj.insert("key", JsonValue::Number(idx as f64 * interval));
                obj.insert("doc_count", JsonValue::Number(weighted_count(&bucket_docs)));
                if let Some(sub) = sub_aggs {
                    for (name, sub_spec) in sub {
                        obj.insert(name.clone(), evaluate_agg(&bucket_docs, sub_spec)?);
                    }
                }
                out_buckets.push(obj);
            }
            let mut out = JsonValue::object();
            out.insert("buckets", JsonValue::Array(out_buckets));
            Ok(out)
        }
        "sum" => {
            let params = map
                .get("sum")
                .and_then(JsonValue::as_object)
                .ok_or_else(|| "sum must be an object".to_owned())?;
            let field = params
                .get("field")
                .and_then(JsonValue::as_str)
                .or_else(|| params.get("source_field").and_then(JsonValue::as_str))
                .ok_or_else(|| "sum field is required".to_owned())?;
            let sum: f64 = docs
                .iter()
                .filter_map(|doc| field_as_f64(&doc.source, field))
                .sum();
            let mut out = JsonValue::object();
            out.insert("value", JsonValue::Number(sum));
            Ok(out)
        }
        "avg" => {
            let params = map
                .get("avg")
                .and_then(JsonValue::as_object)
                .ok_or_else(|| "avg must be an object".to_owned())?;
            let field = params
                .get("field")
                .and_then(JsonValue::as_str)
                .or_else(|| params.get("source_field").and_then(JsonValue::as_str))
                .ok_or_else(|| "avg field is required".to_owned())?;
            let mut sum = 0.0;
            let mut count = 0u64;
            for doc in docs {
                if let Some(value) = field_as_f64(&doc.source, field) {
                    sum += value;
                    count += 1;
                }
            }
            let mut out = JsonValue::object();
            out.insert(
                "value",
                if count > 0 {
                    JsonValue::Number(sum / count as f64)
                } else {
                    JsonValue::Null
                },
            );
            Ok(out)
        }
        "weighted_avg" => {
            let params = map
                .get("weighted_avg")
                .and_then(JsonValue::as_object)
                .ok_or_else(|| "weighted_avg must be an object".to_owned())?;
            let value_field = nested_field(params.get("value"))
                .ok_or_else(|| "weighted_avg value field is required".to_owned())?;
            let weight_field = nested_field(params.get("weight"))
                .ok_or_else(|| "weighted_avg weight field is required".to_owned())?;
            let mut weighted_sum = 0.0;
            let mut weight_sum = 0.0;
            for doc in docs {
                let Some(value) = field_as_f64(&doc.source, value_field) else {
                    continue;
                };
                let Some(weight) = field_as_f64(&doc.source, weight_field) else {
                    continue;
                };
                weighted_sum += value * weight;
                weight_sum += weight;
            }
            let mut out = JsonValue::object();
            out.insert(
                "value",
                if weight_sum != 0.0 {
                    JsonValue::Number(weighted_sum / weight_sum)
                } else {
                    JsonValue::Null
                },
            );
            Ok(out)
        }
        "min" | "max" => {
            let params = map
                .get(agg_type)
                .and_then(JsonValue::as_object)
                .ok_or_else(|| format!("{agg_type} must be an object"))?;
            let field = params
                .get("field")
                .and_then(JsonValue::as_str)
                .or_else(|| params.get("source_field").and_then(JsonValue::as_str))
                .ok_or_else(|| format!("{agg_type} field is required"))?;
            let mut value: Option<f64> = None;
            for doc in docs {
                if let Some(number) = field_as_f64(&doc.source, field) {
                    value = Some(match value {
                        None => number,
                        Some(current) if agg_type == "min" => current.min(number),
                        Some(current) => current.max(number),
                    });
                }
            }
            let mut out = JsonValue::object();
            out.insert("value", value.map_or(JsonValue::Null, JsonValue::Number));
            Ok(out)
        }
        "value_count" => {
            let params = map
                .get("value_count")
                .and_then(JsonValue::as_object)
                .ok_or_else(|| "value_count must be an object".to_owned())?;
            let field = params
                .get("field")
                .and_then(JsonValue::as_str)
                .or_else(|| params.get("source_field").and_then(JsonValue::as_str))
                .ok_or_else(|| "value_count field is required".to_owned())?;
            let mut count = 0u64;
            for doc in docs {
                if field_value(&doc.source, field).is_some_and(|v| !matches!(v, JsonValue::Null)) {
                    count += 1;
                }
            }
            let mut out = JsonValue::object();
            out.insert("value", JsonValue::Number(count as f64));
            Ok(out)
        }
        "cardinality" => {
            let params = map
                .get("cardinality")
                .and_then(JsonValue::as_object)
                .ok_or_else(|| "cardinality must be an object".to_owned())?;
            let field = params
                .get("field")
                .and_then(JsonValue::as_str)
                .or_else(|| params.get("source_field").and_then(JsonValue::as_str))
                .ok_or_else(|| "cardinality field is required".to_owned())?;
            let mut distinct = BTreeSet::new();
            for doc in docs {
                if let Some(value) = field_value(&doc.source, field)
                    && !matches!(value, JsonValue::Null)
                {
                    distinct.insert(plain_key(value));
                }
            }
            let mut out = JsonValue::object();
            out.insert("value", JsonValue::u64(distinct.len() as u64));
            Ok(out)
        }
        other => Err(format!("unsupported aggregation `{other}`")),
    }
}

fn nested_field(value: Option<&JsonValue>) -> Option<&str> {
    let value = value?;
    value.get_str("field").or_else(|| value.as_str())
}

fn weighted_count(docs: &[&DataDocument]) -> f64 {
    docs.iter().map(|doc| doc_weight(doc)).sum()
}

/// Parses a rollup job JSON body from raw request bytes.
///
/// # Errors
///
/// Returns a parse error string for invalid UTF-8 or JSON.
pub fn parse_rollup_json_body(body: &[u8]) -> Result<JsonValue, String> {
    if body.is_empty() {
        return Ok(JsonValue::object());
    }
    let text = std::str::from_utf8(body).map_err(|_| "body must be valid UTF-8".to_owned())?;
    if text.trim().is_empty() {
        return Ok(JsonValue::object());
    }
    parse_json(text)
}
