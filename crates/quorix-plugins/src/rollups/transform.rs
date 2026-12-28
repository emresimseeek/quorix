//! OpenSearch Continuous Transforms engine: job model, paginated composite bucket execution
//! with deterministic `after_key` checkpoints, deterministic entity document IDs, `_preview`
//! dry-runs, and creator `SecurityContext` enforcement.

#![deny(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use quorix_common::{NodeId, QuorixClock, QuorixError, QuorixResult, SecurityContext, SystemClock};

use super::backend::{
    InMemoryDataBackend, field_as_f64, field_value, parse_timestamp_ms, plain_key, query_matches,
};
use super::json::{JsonValue, parse_json};
use super::rollup::{
    DEFAULT_ROLLUP_SCHEDULE_INTERVAL_MS, interval_slot, parse_interval_ms, parse_interval_ms_value,
    stable_hash64,
};
use crate::scheduler::{FenceRejected, InMemoryJobLockStore, JobLockStore};

mod state;

/// Default transform page size.
pub const DEFAULT_TRANSFORM_PAGE_SIZE: usize = 1000;

/// One transform grouping dimension.
#[derive(Debug, Clone, PartialEq)]
pub enum TransformGroup {
    /// Terms grouping.
    Terms {
        /// Source field.
        source_field: String,
        /// Target entity field.
        target_field: String,
    },
    /// Date histogram grouping.
    DateHistogram {
        /// Source timestamp field.
        source_field: String,
        /// Target entity field.
        target_field: String,
        /// Interval in milliseconds.
        fixed_interval_ms: u64,
        /// The fixed interval as it was written (e.g. `"1h"`).
        fixed_interval: Option<String>,
        /// Optional calendar interval name.
        calendar_interval: Option<String>,
        /// Optional timezone.
        timezone: Option<String>,
        /// Optional date format of the bucket keys.
        format: Option<String>,
    },
    /// Numeric histogram grouping.
    Histogram {
        /// Source numeric field.
        source_field: String,
        /// Target entity field.
        target_field: String,
        /// Bucket interval.
        interval: f64,
    },
}

impl TransformGroup {
    /// Source field consumed by this group.
    #[must_use]
    pub fn source_field(&self) -> &str {
        match self {
            Self::Terms { source_field, .. }
            | Self::DateHistogram { source_field, .. }
            | Self::Histogram { source_field, .. } => source_field,
        }
    }

    /// Target entity field emitted by this group.
    #[must_use]
    pub fn target_field(&self) -> &str {
        match self {
            Self::Terms { target_field, .. }
            | Self::DateHistogram { target_field, .. }
            | Self::Histogram { target_field, .. } => target_field,
        }
    }

    fn to_json(&self) -> JsonValue {
        let mut inner = JsonValue::object();
        let mut outer = JsonValue::object();
        match self {
            Self::Terms {
                source_field,
                target_field,
            } => {
                inner.insert("source_field", JsonValue::string(source_field));
                inner.insert("target_field", JsonValue::string(target_field));
                outer.insert("terms", inner);
            }
            Self::DateHistogram {
                source_field,
                target_field,
                fixed_interval_ms,
                fixed_interval,
                calendar_interval,
                timezone,
                format,
            } => {
                match (calendar_interval, fixed_interval) {
                    (Some(calendar), _) => {
                        inner.insert("calendar_interval", JsonValue::string(calendar));
                    }
                    (None, Some(fixed)) => inner.insert("fixed_interval", JsonValue::string(fixed)),
                    (None, None) => inner.insert(
                        "fixed_interval",
                        JsonValue::string(format!("{fixed_interval_ms}ms")),
                    ),
                }
                inner.insert("source_field", JsonValue::string(source_field));
                inner.insert("target_field", JsonValue::string(target_field));
                inner.insert(
                    "timezone",
                    JsonValue::string(timezone.as_deref().unwrap_or("UTC")),
                );
                inner.insert(
                    "format",
                    format.as_ref().map_or(JsonValue::Null, JsonValue::string),
                );
                outer.insert("date_histogram", inner);
            }
            Self::Histogram {
                source_field,
                target_field,
                interval,
            } => {
                inner.insert("source_field", JsonValue::string(source_field));
                inner.insert("target_field", JsonValue::string(target_field));
                inner.insert("interval", JsonValue::Number(*interval));
                outer.insert("histogram", inner);
            }
        }
        outer
    }
}

/// One transform aggregation definition.
#[derive(Debug, Clone, PartialEq)]
pub enum TransformAggregation {
    /// Sum aggregation.
    Sum {
        /// Source numeric field.
        source_field: String,
        /// Target aggregation field.
        target_field: String,
    },
    /// Average aggregation.
    Avg {
        /// Source numeric field.
        source_field: String,
        /// Target aggregation field.
        target_field: String,
    },
    /// Minimum aggregation.
    Min {
        /// Source numeric field.
        source_field: String,
        /// Target aggregation field.
        target_field: String,
    },
    /// Maximum aggregation.
    Max {
        /// Source numeric field.
        source_field: String,
        /// Target aggregation field.
        target_field: String,
    },
    /// Value count aggregation.
    ValueCount {
        /// Source field.
        source_field: String,
        /// Target aggregation field.
        target_field: String,
    },
    /// Cardinality (distinct count) aggregation.
    Cardinality {
        /// Source field.
        source_field: String,
        /// Target aggregation field.
        target_field: String,
    },
    /// Painless-style arithmetic scripted metric summed per bucket.
    ScriptedMetric {
        /// Painless-style expression.
        expression: String,
        /// Optional source field hint.
        source_field: Option<String>,
        /// Target aggregation field.
        target_field: String,
    },
}

impl TransformAggregation {
    /// Wire kind name.
    #[must_use]
    pub fn kind(&self) -> &'static str {
        match self {
            Self::Sum { .. } => "sum",
            Self::Avg { .. } => "avg",
            Self::Min { .. } => "min",
            Self::Max { .. } => "max",
            Self::ValueCount { .. } => "value_count",
            Self::Cardinality { .. } => "cardinality",
            Self::ScriptedMetric { .. } => "scripted_metric",
        }
    }

    /// The aggregation as OpenSearch shows it inside the map of named aggregations.
    fn to_named_json(&self) -> JsonValue {
        let full = self.to_json();
        let mut out = JsonValue::object();
        for (kind, spec) in full.as_object().into_iter().flatten() {
            let shown = match (kind.as_str(), spec.get_str("source_field")) {
                ("scripted_metric", _) | (_, None) => spec.clone(),
                (_, Some(field)) => {
                    let mut inner = JsonValue::object();
                    inner.insert("field", JsonValue::string(field));
                    inner
                }
            };
            out.insert(kind.clone(), shown);
        }
        out
    }

    /// Target aggregation field name.
    #[must_use]
    pub fn target_field(&self) -> &str {
        match self {
            Self::Sum { target_field, .. }
            | Self::Avg { target_field, .. }
            | Self::Min { target_field, .. }
            | Self::Max { target_field, .. }
            | Self::ValueCount { target_field, .. }
            | Self::Cardinality { target_field, .. }
            | Self::ScriptedMetric { target_field, .. } => target_field,
        }
    }

    fn to_json(&self) -> JsonValue {
        let mut inner = JsonValue::object();
        let mut outer = JsonValue::object();
        match self {
            Self::Sum {
                source_field,
                target_field,
            } => {
                inner.insert("source_field", JsonValue::string(source_field));
                inner.insert("target_field", JsonValue::string(target_field));
                outer.insert("sum", inner);
            }
            Self::Avg {
                source_field,
                target_field,
            } => {
                inner.insert("source_field", JsonValue::string(source_field));
                inner.insert("target_field", JsonValue::string(target_field));
                outer.insert("avg", inner);
            }
            Self::Min {
                source_field,
                target_field,
            } => {
                inner.insert("source_field", JsonValue::string(source_field));
                inner.insert("target_field", JsonValue::string(target_field));
                outer.insert("min", inner);
            }
            Self::Max {
                source_field,
                target_field,
            } => {
                inner.insert("source_field", JsonValue::string(source_field));
                inner.insert("target_field", JsonValue::string(target_field));
                outer.insert("max", inner);
            }
            Self::ValueCount {
                source_field,
                target_field,
            } => {
                inner.insert("source_field", JsonValue::string(source_field));
                inner.insert("target_field", JsonValue::string(target_field));
                outer.insert("value_count", inner);
            }
            Self::Cardinality {
                source_field,
                target_field,
            } => {
                inner.insert("source_field", JsonValue::string(source_field));
                inner.insert("target_field", JsonValue::string(target_field));
                outer.insert("cardinality", inner);
            }
            Self::ScriptedMetric {
                expression,
                source_field,
                target_field,
            } => {
                inner.insert("expression", JsonValue::string(expression));
                if let Some(source_field) = source_field {
                    inner.insert("source_field", JsonValue::string(source_field));
                }
                inner.insert("target_field", JsonValue::string(target_field));
                outer.insert("scripted_metric", inner);
            }
        }
        outer
    }
}

/// Continuous transform job definition and runtime metadata.
#[derive(Debug, Clone, PartialEq)]
pub struct TransformJob {
    /// Stable transform identifier.
    pub id: String,
    /// Whether the transform is enabled.
    pub enabled: bool,
    /// Whether the transform runs continuously.
    pub continuous: bool,
    /// Schedule string (cron or duration).
    pub schedule: String,
    /// Parsed schedule interval in milliseconds.
    pub schedule_interval_ms: u64,
    /// Source index or pattern.
    pub source_index: String,
    /// Target entity index.
    pub target_index: String,
    /// Composite page size (buckets per page).
    pub page_size: usize,
    /// Data selection query DSL.
    pub data_selection_query: JsonValue,
    /// Grouping dimensions.
    pub groups: Vec<TransformGroup>,
    /// Aggregations.
    pub aggregations: Vec<TransformAggregation>,
    /// Creator security context snapshot enforced on every execution.
    pub creator: SecurityContext,
    /// Optimistic concurrency sequence number.
    pub seq_no: u64,
    /// Optimistic concurrency primary term.
    pub primary_term: u64,
    /// Whether the transform has been started.
    pub started: bool,
    /// Last configuration update timestamp.
    pub last_updated_time_ms: u64,
    /// Free text of the transform.
    pub description: String,
    /// When the transform was enabled, in epoch milliseconds.
    pub enabled_at_ms: Option<u64>,
    /// Identifier of the metadata document that the first run created.
    pub metadata_id: Option<String>,
    /// The aggregations as the request wrote them; the runner computes exactly these.
    pub aggregations_raw: JsonValue,
}

impl TransformJob {
    /// Creates a transform job with defaults.
    #[must_use]
    pub fn new(
        id: impl Into<String>,
        source_index: impl Into<String>,
        target_index: impl Into<String>,
    ) -> Self {
        let mut match_all = JsonValue::object();
        match_all.insert("match_all", JsonValue::object());
        Self {
            id: id.into(),
            enabled: true,
            continuous: false,
            schedule: "*/1 * * * *".to_owned(),
            schedule_interval_ms: DEFAULT_ROLLUP_SCHEDULE_INTERVAL_MS,
            source_index: source_index.into(),
            target_index: target_index.into(),
            page_size: DEFAULT_TRANSFORM_PAGE_SIZE,
            data_selection_query: match_all,
            groups: Vec::new(),
            aggregations: Vec::new(),
            creator: SecurityContext::unrestricted(),
            seq_no: 0,
            primary_term: 1,
            started: true,
            last_updated_time_ms: 0,
            description: String::new(),
            enabled_at_ms: None,
            metadata_id: None,
            aggregations_raw: JsonValue::Null,
        }
    }

    /// Validates transform configuration invariants.
    ///
    /// # Errors
    ///
    /// Returns a validation message when a field is missing or invalid.
    pub fn validate(&self) -> Result<(), String> {
        if self.id.trim().is_empty() {
            return Err("transform id is required".to_owned());
        }
        if self.source_index.trim().is_empty() {
            return Err("transform source_index is required".to_owned());
        }
        if self.target_index.trim().is_empty() {
            return Err("transform target_index is required".to_owned());
        }
        if self.page_size == 0 {
            return Err("transform page_size must be greater than zero".to_owned());
        }
        if self.schedule_interval_ms == 0 {
            return Err("transform schedule interval must be greater than zero".to_owned());
        }
        for group in &self.groups {
            if group.source_field().trim().is_empty() {
                return Err("transform group source_field is required".to_owned());
            }
            if group.target_field().trim().is_empty() {
                return Err("transform group target_field is required".to_owned());
            }
            if let TransformGroup::DateHistogram {
                fixed_interval_ms, ..
            } = group
                && *fixed_interval_ms == 0
            {
                return Err(
                    "transform date_histogram interval must be greater than zero".to_owned(),
                );
            }
            if let TransformGroup::Histogram { interval, .. } = group
                && (!interval.is_finite() || *interval <= 0.0)
            {
                return Err("transform histogram interval must be greater than zero".to_owned());
            }
        }
        for agg in &self.aggregations {
            if agg.target_field().trim().is_empty() {
                return Err("transform aggregation target_field is required".to_owned());
            }
            match agg {
                TransformAggregation::ScriptedMetric { expression, .. } => {
                    parse_script_expression(expression)?;
                }
                TransformAggregation::Sum { source_field, .. }
                | TransformAggregation::Avg { source_field, .. }
                | TransformAggregation::Min { source_field, .. }
                | TransformAggregation::Max { source_field, .. }
                | TransformAggregation::ValueCount { source_field, .. }
                | TransformAggregation::Cardinality { source_field, .. } => {
                    if source_field.trim().is_empty() {
                        return Err("transform aggregation source_field is required".to_owned());
                    }
                }
            }
        }
        Ok(())
    }

    /// Parses a transform job from OpenSearch transform JSON (with or without `transform` wrapper).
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
        let obj = value.get("transform").unwrap_or(value);
        if obj.as_object().is_none() {
            return Err("transform payload must be a JSON object".to_owned());
        }
        let id = id_hint
            .map(str::to_owned)
            .or_else(|| obj.get_str("transform_id").map(str::to_owned))
            .or_else(|| obj.get_str("id").map(str::to_owned))
            .or_else(|| value.get_str("_id").map(str::to_owned))
            .unwrap_or_default();
        let source_index = obj
            .get_str("source_index")
            .or_else(|| obj.get_str("source_index_name"))
            .or_else(|| obj.get_str("index"))
            .ok_or_else(|| "Source index is null".to_owned())?
            .to_owned();
        let target_index = obj
            .get_str("target_index")
            .or_else(|| obj.get_str("target_index_name"))
            .ok_or_else(|| "Target index is null".to_owned())?
            .to_owned();
        let description = obj
            .get_str("description")
            .ok_or_else(|| "Transform description is null".to_owned())?
            .to_owned();
        let enabled = obj.get_bool("enabled").unwrap_or(true);
        let continuous = obj.get_bool("continuous").unwrap_or(false);
        let schedule = match obj.get("schedule") {
            Some(JsonValue::String(text)) => text.clone(),
            Some(JsonValue::Null) | None => return Err("Transform schedule is null".to_owned()),
            Some(other) => plain_key(other),
        };
        let schedule_interval_ms = obj
            .get("schedule_interval_ms")
            .and_then(parse_interval_ms_value)
            .or_else(|| obj.get("schedule").and_then(parse_interval_ms_value))
            .or_else(|| parse_interval_ms(&schedule))
            .ok_or_else(|| format!("invalid transform schedule `{schedule}`"))?;
        let page_size = obj
            .get_u64("page_size")
            .map(|v| v as usize)
            .unwrap_or(DEFAULT_TRANSFORM_PAGE_SIZE);
        let data_selection_query = obj
            .get("data_selection_query")
            .or_else(|| obj.get("query"))
            .cloned()
            .unwrap_or_else(|| {
                let mut q = JsonValue::object();
                q.insert("match_all", JsonValue::object());
                q
            });
        let mut groups = Vec::new();
        if let Some(groups_json) = obj.get("groups").or_else(|| obj.get("dimensions")) {
            let Some(array) = groups_json.as_array() else {
                return Err("transform groups must be an array".to_owned());
            };
            for item in array {
                groups.push(parse_transform_group(item)?);
            }
        }
        let mut aggregations = Vec::new();
        if let Some(aggs_json) = obj.get("aggregations") {
            if let Some(named) = aggs_json.as_object() {
                for (idx, (name, item)) in named.iter().enumerate() {
                    match parse_named_aggregation(name, item, idx) {
                        Ok(parsed) => aggregations.push(parsed),
                        // Aggregations that the runner computes itself need no model here.
                        Err(_) if item.get("percentiles").is_some() => {}
                        Err(reason) => return Err(reason),
                    }
                }
            } else if let Some(array) = aggs_json.as_array() {
                for (idx, item) in array.iter().enumerate() {
                    aggregations.push(parse_transform_aggregation(item, idx)?);
                }
            } else {
                return Err("transform aggregations must be an object".to_owned());
            }
        }
        let job = Self {
            id,
            enabled,
            continuous,
            schedule,
            schedule_interval_ms,
            source_index,
            target_index,
            page_size,
            data_selection_query,
            groups,
            aggregations,
            creator: creator.clone(),
            seq_no: 0,
            primary_term: 1,
            started: obj.get_bool("started").unwrap_or(enabled),
            last_updated_time_ms: now_ms,
            description,
            enabled_at_ms: obj.get_u64("enabled_at"),
            metadata_id: obj.get_str("metadata_id").map(str::to_owned),
            aggregations_raw: obj
                .get("aggregations")
                .filter(|raw| raw.as_object().is_some())
                .cloned()
                .unwrap_or(JsonValue::Null),
        };
        job.validate()?;
        Ok(job)
    }

    /// Serializes the transform configuration without envelope metadata, as the plugin shows it.
    #[must_use]
    pub fn to_config_json(&self) -> JsonValue {
        let mut obj = JsonValue::object();
        obj.insert("transform_id", JsonValue::string(&self.id));
        obj.insert(
            "schema_version",
            JsonValue::u64(super::layout::SCHEMA_VERSION),
        );
        obj.insert(
            "schedule",
            super::rollup::schedule_body(&self.schedule, self.last_updated_time_ms, false),
        );
        obj.insert(
            "metadata_id",
            self.metadata_id
                .as_ref()
                .map_or(JsonValue::Null, JsonValue::string),
        );
        obj.insert("updated_at", JsonValue::u64(self.last_updated_time_ms));
        obj.insert("enabled", JsonValue::Bool(self.enabled));
        obj.insert(
            "enabled_at",
            self.enabled_at_ms.map_or(JsonValue::Null, JsonValue::u64),
        );
        obj.insert("description", JsonValue::string(&self.description));
        obj.insert("source_index", JsonValue::string(&self.source_index));
        obj.insert("data_selection_query", self.shown_query());
        obj.insert("target_index", JsonValue::string(&self.target_index));
        obj.insert("page_size", JsonValue::u64(self.page_size as u64));
        obj.insert(
            "groups",
            JsonValue::Array(self.groups.iter().map(TransformGroup::to_json).collect()),
        );
        let aggregations = if self.aggregations_raw.as_object().is_some() {
            self.aggregations_raw.clone()
        } else {
            let mut named = JsonValue::object();
            for aggregation in &self.aggregations {
                named.insert(
                    aggregation.target_field().to_owned(),
                    aggregation.to_named_json(),
                );
            }
            named
        };
        obj.insert("aggregations", aggregations);
        obj.insert("continuous", JsonValue::Bool(self.continuous));
        obj
    }

    /// The data selection query the way the plugin prints a parsed query.
    fn shown_query(&self) -> JsonValue {
        let mut query = self.data_selection_query.clone();
        if let JsonValue::Object(map) = &mut query
            && let Some(JsonValue::Object(inner)) = map.get_mut("match_all")
        {
            if inner.is_empty() {
                inner.insert("boost".to_owned(), JsonValue::Float(1.0));
            } else if let Some(boost @ JsonValue::Number(_)) = inner.get_mut("boost")
                && let Some(value) = boost.as_f64()
            {
                *boost = JsonValue::Float(value);
            }
        }
        query
    }

    /// The entry of the list of transforms: no version.
    #[must_use]
    pub fn to_list_entry_json(&self) -> JsonValue {
        let mut obj = JsonValue::object();
        obj.insert("_id", JsonValue::string(&self.id));
        obj.insert("_seq_no", JsonValue::u64(self.seq_no));
        obj.insert("_primary_term", JsonValue::u64(self.primary_term));
        obj.insert("transform", self.to_config_json());
        obj
    }

    /// Serializes the full OpenSearch `GET transform` envelope.
    #[must_use]
    pub fn to_envelope_json(&self) -> JsonValue {
        let mut obj = JsonValue::object();
        obj.insert("_id", JsonValue::string(&self.id));
        obj.insert("_version", JsonValue::u64(self.seq_no.saturating_add(1)));
        obj.insert("_seq_no", JsonValue::u64(self.seq_no));
        obj.insert("_primary_term", JsonValue::u64(self.primary_term));
        obj.insert("transform", self.to_config_json());
        obj
    }
}

fn parse_transform_group(item: &JsonValue) -> Result<TransformGroup, String> {
    let Some(obj) = item.as_object() else {
        return Err("transform group entry must be an object".to_owned());
    };
    if let Some(terms) = obj.get("terms") {
        let inner = terms
            .as_object()
            .ok_or_else(|| "terms group must be an object".to_owned())?;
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
        return Ok(TransformGroup::Terms {
            source_field,
            target_field,
        });
    }
    if let Some(dh) = obj.get("date_histogram") {
        let inner = dh
            .as_object()
            .ok_or_else(|| "date_histogram group must be an object".to_owned())?;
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
        let fixed_interval = inner
            .get("fixed_interval")
            .and_then(JsonValue::as_str)
            .map(str::to_owned);
        if calendar_interval.is_none() && fixed_interval.is_none() {
            return Err("Must specify a fixed or calendar interval".to_owned());
        }
        if calendar_interval.is_some() && fixed_interval.is_some() {
            return Err("Can only specify a fixed or calendar interval".to_owned());
        }
        let fixed_interval_ms = match calendar_interval.as_deref() {
            Some(calendar) => super::layout::calendar_estimate_ms(calendar)
                .ok_or_else(|| format!("invalid calendar interval [{calendar}]"))?,
            None => fixed_interval
                .as_deref()
                .and_then(parse_interval_ms)
                .ok_or_else(|| "date_histogram fixed_interval is invalid".to_owned())?,
        };
        let timezone = inner
            .get("timezone")
            .and_then(JsonValue::as_str)
            .map(str::to_owned);
        let format = inner
            .get("format")
            .and_then(JsonValue::as_str)
            .map(str::to_owned);
        return Ok(TransformGroup::DateHistogram {
            source_field,
            target_field,
            fixed_interval_ms,
            fixed_interval,
            calendar_interval,
            timezone,
            format,
        });
    }
    if let Some(hist) = obj.get("histogram") {
        let inner = hist
            .as_object()
            .ok_or_else(|| "histogram group must be an object".to_owned())?;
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
        return Ok(TransformGroup::Histogram {
            source_field,
            target_field,
            interval,
        });
    }
    Err("transform group must be one of terms, date_histogram, or histogram".to_owned())
}

/// One aggregation in the form of OpenSearch: `{"name": {"sum": {"field": "v"}}}`; the name is
/// the field of the result.
fn parse_named_aggregation(
    name: &str,
    item: &JsonValue,
    index: usize,
) -> Result<TransformAggregation, String> {
    let mut entry = JsonValue::object();
    if let Some(map) = item.as_object() {
        for (kind, spec) in map {
            let mut spec = spec.clone();
            if matches!(spec, JsonValue::Object(_))
                && (kind != "scripted_metric" || spec.get("target_field").is_none())
            {
                spec.insert("target_field", JsonValue::string(name));
            }
            entry.insert(kind.clone(), spec);
        }
    }
    parse_transform_aggregation(&entry, index)
}

fn parse_transform_aggregation(
    item: &JsonValue,
    index: usize,
) -> Result<TransformAggregation, String> {
    let Some(obj) = item.as_object() else {
        return Err("transform aggregation entry must be an object".to_owned());
    };
    let (kind, spec) = obj
        .iter()
        .find(|(key, _)| {
            matches!(
                key.to_ascii_lowercase().as_str(),
                "sum" | "avg" | "min" | "max" | "value_count" | "cardinality" | "scripted_metric"
            )
        })
        .ok_or_else(|| "unsupported transform aggregation".to_owned())?;
    let kind = kind.to_ascii_lowercase();
    if kind == "scripted_metric" {
        let (expression, source_field, target_field) = match spec {
            JsonValue::String(expression) => (
                expression.clone(),
                None,
                format!("scripted_metric_{}", index + 1),
            ),
            JsonValue::Object(map) => {
                let expression = map
                    .get("expression")
                    .and_then(JsonValue::as_str)
                    .or_else(|| map.get("script").and_then(JsonValue::as_str))
                    .or_else(|| map.get("source").and_then(JsonValue::as_str))
                    .ok_or_else(|| "scripted_metric expression is required".to_owned())?
                    .to_owned();
                let source_field = map
                    .get("source_field")
                    .and_then(JsonValue::as_str)
                    .map(str::to_owned);
                let target_field = map
                    .get("target_field")
                    .and_then(JsonValue::as_str)
                    .map(str::to_owned)
                    .unwrap_or_else(|| format!("scripted_metric_{}", index + 1));
                (expression, source_field, target_field)
            }
            _ => return Err("scripted_metric must be an object or string".to_owned()),
        };
        return Ok(TransformAggregation::ScriptedMetric {
            expression,
            source_field,
            target_field,
        });
    }
    let inner = spec
        .as_object()
        .ok_or_else(|| format!("{kind} aggregation must be an object"))?;
    let source_field = inner
        .get("source_field")
        .and_then(JsonValue::as_str)
        .or_else(|| inner.get("field").and_then(JsonValue::as_str))
        .ok_or_else(|| format!("{kind} aggregation source_field is required"))?
        .to_owned();
    let target_field = inner
        .get("target_field")
        .and_then(JsonValue::as_str)
        .map(str::to_owned)
        .unwrap_or_else(|| format!("{source_field}_{kind}"));
    Ok(match kind.as_str() {
        "sum" => TransformAggregation::Sum {
            source_field,
            target_field,
        },
        "avg" => TransformAggregation::Avg {
            source_field,
            target_field,
        },
        "min" => TransformAggregation::Min {
            source_field,
            target_field,
        },
        "max" => TransformAggregation::Max {
            source_field,
            target_field,
        },
        "value_count" => TransformAggregation::ValueCount {
            source_field,
            target_field,
        },
        "cardinality" => TransformAggregation::Cardinality {
            source_field,
            target_field,
        },
        _ => return Err(format!("unsupported transform aggregation `{kind}`")),
    })
}

/// Deterministic paginated transform checkpoint persisted across engine restarts.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct TransformCheckpoint {
    /// Transform identifier.
    pub transform_id: String,
    /// Composite `after_key` cursor map (group target field -> value).
    pub after_key: Option<JsonValue>,
    /// Canonical composite `after_key` used for deterministic resume ordering.
    pub after_key_key: Option<String>,
    /// Number of pages processed across all runs.
    pub pages_completed: u64,
    /// Number of entity buckets upserted across all runs.
    pub buckets_processed: u64,
    /// Whether the current composite scan reached the end.
    pub completed: bool,
    /// Last run timestamp in Unix epoch milliseconds.
    pub last_run_ms: u64,
    /// Last processed bucket canonical key.
    pub last_bucket_key: Option<String>,
    /// Number of source documents observed in the last scan.
    pub source_docs_seen: u64,
    /// Number of completed full cycles.
    pub cycles_completed: u64,
    /// Why the last run failed; cleared by the next successful run.
    pub failure_reason: Option<String>,
    /// Highest sequence number of each source index that a continuous transform has processed,
    /// as a JSON object.
    pub seq_marks: Option<JsonValue>,
    /// Sequence numbers up to which the pass under way reads, as a JSON object.
    pub seq_limits: Option<JsonValue>,
}

impl TransformCheckpoint {
    /// Serializes the checkpoint to JSON.
    #[must_use]
    pub fn to_json(&self) -> JsonValue {
        let mut obj = JsonValue::object();
        obj.insert("transform_id", JsonValue::string(&self.transform_id));
        obj.insert(
            "after_key",
            self.after_key.clone().unwrap_or(JsonValue::Null),
        );
        obj.insert(
            "after_key_key",
            self.after_key_key
                .as_ref()
                .map_or(JsonValue::Null, JsonValue::string),
        );
        obj.insert("pages_completed", JsonValue::u64(self.pages_completed));
        obj.insert("buckets_processed", JsonValue::u64(self.buckets_processed));
        obj.insert("completed", JsonValue::Bool(self.completed));
        obj.insert("last_run_ms", JsonValue::u64(self.last_run_ms));
        obj.insert(
            "last_bucket_key",
            self.last_bucket_key
                .as_ref()
                .map_or(JsonValue::Null, JsonValue::string),
        );
        obj.insert("source_docs_seen", JsonValue::u64(self.source_docs_seen));
        obj.insert("cycles_completed", JsonValue::u64(self.cycles_completed));
        obj.insert(
            "failure_reason",
            self.failure_reason
                .as_ref()
                .map_or(JsonValue::Null, JsonValue::string),
        );
        obj.insert(
            "seq_marks",
            self.seq_marks.clone().unwrap_or(JsonValue::Null),
        );
        obj.insert(
            "seq_limits",
            self.seq_limits.clone().unwrap_or(JsonValue::Null),
        );
        obj
    }

    /// Parses a checkpoint from JSON.
    #[must_use]
    pub fn from_json(value: &JsonValue) -> Self {
        Self {
            transform_id: value.get_str("transform_id").unwrap_or_default().to_owned(),
            after_key: value
                .get("after_key")
                .filter(|v| !matches!(v, JsonValue::Null))
                .cloned(),
            after_key_key: value.get_str("after_key_key").map(str::to_owned),
            pages_completed: value.get_u64("pages_completed").unwrap_or(0),
            buckets_processed: value.get_u64("buckets_processed").unwrap_or(0),
            completed: value.get_bool("completed").unwrap_or(false),
            last_run_ms: value.get_u64("last_run_ms").unwrap_or(0),
            last_bucket_key: value.get_str("last_bucket_key").map(str::to_owned),
            source_docs_seen: value.get_u64("source_docs_seen").unwrap_or(0),
            cycles_completed: value.get_u64("cycles_completed").unwrap_or(0),
            failure_reason: value.get_str("failure_reason").map(str::to_owned),
            seq_marks: value
                .get("seq_marks")
                .filter(|v| !matches!(v, JsonValue::Null))
                .cloned(),
            seq_limits: value
                .get("seq_limits")
                .filter(|v| !matches!(v, JsonValue::Null))
                .cloned(),
        }
    }
}

/// Report produced by one transform composite page.
#[derive(Debug, Clone, PartialEq)]
pub struct TransformPageReport {
    /// Transform identifier.
    pub transform_id: String,
    /// Scheduled slot timestamp.
    pub scheduled_slot_ms: u64,
    /// Number of buckets in this page.
    pub buckets_in_page: usize,
    /// Number of target documents inserted.
    pub documents_inserted: usize,
    /// Number of target documents updated in place.
    pub documents_updated: usize,
    /// Deterministic entity document IDs written.
    pub document_ids: Vec<String>,
    /// Updated checkpoint after this page.
    pub checkpoint: TransformCheckpoint,
    /// CAS fence sequence number.
    pub fence_seq_no: Option<u64>,
}

impl TransformPageReport {
    /// Serializes the page report to JSON.
    #[must_use]
    pub fn to_json(&self) -> JsonValue {
        let mut obj = JsonValue::object();
        obj.insert("transform_id", JsonValue::string(&self.transform_id));
        obj.insert("scheduled_slot_ms", JsonValue::u64(self.scheduled_slot_ms));
        obj.insert(
            "buckets_in_page",
            JsonValue::u64(self.buckets_in_page as u64),
        );
        obj.insert(
            "documents_inserted",
            JsonValue::u64(self.documents_inserted as u64),
        );
        obj.insert(
            "documents_updated",
            JsonValue::u64(self.documents_updated as u64),
        );
        obj.insert(
            "document_ids",
            JsonValue::Array(self.document_ids.iter().map(JsonValue::string).collect()),
        );
        obj.insert("checkpoint", self.checkpoint.to_json());
        obj.insert(
            "fence_seq_no",
            self.fence_seq_no.map_or(JsonValue::Null, JsonValue::u64),
        );
        obj
    }
}

/// Report produced by a full fenced transform run (draining all pages).
#[derive(Debug, Clone, PartialEq)]
pub struct TransformRunReport {
    /// Transform identifier.
    pub transform_id: String,
    /// Scheduled slot timestamp.
    pub scheduled_slot_ms: u64,
    /// Number of composite pages processed.
    pub pages: u64,
    /// Number of buckets upserted.
    pub buckets_processed: u64,
    /// Number of target documents inserted.
    pub documents_inserted: u64,
    /// Number of target documents updated in place.
    pub documents_updated: u64,
    /// Updated checkpoint.
    pub checkpoint: TransformCheckpoint,
    /// CAS fence sequence number.
    pub fence_seq_no: Option<u64>,
}

impl TransformRunReport {
    /// Serializes the run report to JSON.
    #[must_use]
    pub fn to_json(&self) -> JsonValue {
        let mut obj = JsonValue::object();
        obj.insert("transform_id", JsonValue::string(&self.transform_id));
        obj.insert("scheduled_slot_ms", JsonValue::u64(self.scheduled_slot_ms));
        obj.insert("pages", JsonValue::u64(self.pages));
        obj.insert("buckets_processed", JsonValue::u64(self.buckets_processed));
        obj.insert(
            "documents_inserted",
            JsonValue::u64(self.documents_inserted),
        );
        obj.insert("documents_updated", JsonValue::u64(self.documents_updated));
        obj.insert("checkpoint", self.checkpoint.to_json());
        obj.insert(
            "fence_seq_no",
            self.fence_seq_no.map_or(JsonValue::Null, JsonValue::u64),
        );
        obj
    }
}

/// Outcome of a fenced transform page execution attempt.
#[derive(Debug, Clone, PartialEq)]
#[allow(clippy::large_enum_variant)]
pub enum TransformPageOutcome {
    /// Page fenced and completed.
    Executed(TransformPageReport),
    /// CAS fence rejected before side effects.
    FenceRejected(FenceRejected),
    /// Transform not found.
    NotFound(String),
    /// Transform disabled.
    Disabled(String),
}

/// Outcome of a fenced full transform run.
#[derive(Debug, Clone, PartialEq)]
#[allow(clippy::large_enum_variant)]
pub enum TransformRunOutcome {
    /// Run fenced and completed.
    Executed(TransformRunReport),
    /// CAS fence rejected before side effects.
    FenceRejected(FenceRejected),
    /// Transform not found.
    NotFound(String),
    /// Transform disabled.
    Disabled(String),
}

/// Result of a transform job upsert.
#[derive(Debug, Clone, PartialEq)]
pub struct TransformPutResult {
    /// Stored transform.
    pub job: TransformJob,
    /// Whether the transform was newly created.
    pub created: bool,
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

    fn avg(&self) -> Option<f64> {
        (self.count > 0).then(|| self.sum / self.count as f64)
    }
}

#[derive(Debug, Clone)]
enum AggState {
    Stats(MetricStats),
    Distinct(BTreeSet<String>),
    ScriptSum(f64),
}

#[derive(Debug, Clone)]
struct TransformBucket {
    canonical: String,
    fields: BTreeMap<String, JsonValue>,
    doc_count: u64,
    agg_states: Vec<AggState>,
}

impl TransformBucket {
    fn new(
        canonical: String,
        fields: BTreeMap<String, JsonValue>,
        aggregations: &[TransformAggregation],
    ) -> Self {
        let agg_states = aggregations
            .iter()
            .map(|agg| match agg {
                TransformAggregation::Cardinality { .. } => AggState::Distinct(BTreeSet::new()),
                TransformAggregation::ScriptedMetric { .. } => AggState::ScriptSum(0.0),
                _ => AggState::Stats(MetricStats::default()),
            })
            .collect();
        Self {
            canonical,
            fields,
            doc_count: 0,
            agg_states,
        }
    }

    fn finalize_aggregations(
        &self,
        aggregations: &[TransformAggregation],
    ) -> BTreeMap<String, JsonValue> {
        let mut out = BTreeMap::new();
        for (agg, state) in aggregations.iter().zip(self.agg_states.iter()) {
            let value = match (agg, state) {
                (TransformAggregation::Sum { .. }, AggState::Stats(stats)) => {
                    JsonValue::Number(stats.sum)
                }
                (TransformAggregation::Avg { .. }, AggState::Stats(stats)) => {
                    stats.avg().map_or(JsonValue::Null, JsonValue::Number)
                }
                (TransformAggregation::Min { .. }, AggState::Stats(stats)) => {
                    stats.min.map_or(JsonValue::Null, JsonValue::Number)
                }
                (TransformAggregation::Max { .. }, AggState::Stats(stats)) => {
                    stats.max.map_or(JsonValue::Null, JsonValue::Number)
                }
                (TransformAggregation::ValueCount { .. }, AggState::Stats(stats)) => {
                    JsonValue::u64(stats.count)
                }
                (TransformAggregation::Cardinality { .. }, AggState::Distinct(values)) => {
                    JsonValue::u64(values.len() as u64)
                }
                (TransformAggregation::ScriptedMetric { .. }, AggState::ScriptSum(sum)) => {
                    JsonValue::Number(*sum)
                }
                _ => JsonValue::Null,
            };
            out.insert(agg.target_field().to_owned(), value);
        }
        out
    }

    fn entity_source(&self, job: &TransformJob, _now_ms: u64) -> JsonValue {
        let aggs = self.finalize_aggregations(&job.aggregations);
        let mut source = JsonValue::object();
        for (field, value) in &self.fields {
            source.insert(field.clone(), value.clone());
        }
        for (field, value) in &aggs {
            source.insert(field.clone(), value.clone());
        }
        source.insert("_doc_count", JsonValue::u64(self.doc_count));
        let mut meta = JsonValue::object();
        meta.insert("_id", JsonValue::string(&job.id));
        meta.insert("_doc_count", JsonValue::u64(self.doc_count));
        source.insert("transform", meta);
        source
    }
}

#[derive(Debug, Default)]
struct TransformState {
    jobs: BTreeMap<String, TransformJob>,
    checkpoints: BTreeMap<String, TransformCheckpoint>,
    job_generations: BTreeMap<String, u64>,
    next_generation: u64,
}

/// Continuous transform engine managing CRUD, preview, fenced paginated execution, and checkpoints.
pub struct TransformEngine {
    backend: Arc<InMemoryDataBackend>,
    lock_store: Arc<dyn JobLockStore>,
    node_id: NodeId,
    clock: Arc<dyn QuorixClock>,
    bucket_epoch: AtomicU64,
    state: Mutex<TransformState>,
}

impl std::fmt::Debug for TransformEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let state = self.lock_state();
        f.debug_struct("TransformEngine")
            .field("node_id", &self.node_id)
            .field("jobs", &state.jobs.len())
            .finish()
    }
}

impl TransformEngine {
    /// Creates a transform engine wired to backend, lock store, node id, and clock.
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
            state: Mutex::new(TransformState::default()),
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

    fn lock_state(&self) -> MutexGuard<'_, TransformState> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Creates or updates a transform job with optional optimistic concurrency checks.
    ///
    /// # Errors
    ///
    /// Returns [`QuorixError::IllegalArgument`] for invalid input or
    /// [`QuorixError::VersionConflict`] when `if_seq_no`/`if_primary_term` mismatch.
    pub fn put_job(
        &self,
        id_hint: Option<&str>,
        mut job: TransformJob,
        if_seq_no: Option<u64>,
        if_primary_term: Option<u64>,
    ) -> QuorixResult<TransformPutResult> {
        let mut state = self.lock_state();
        let now = self.clock.now_unix_ms();
        let id = match id_hint.map(str::trim).filter(|id| !id.is_empty()) {
            Some(id) => id.to_owned(),
            None if !job.id.trim().is_empty() => job.id.clone(),
            None => {
                return Err(QuorixError::IllegalArgument {
                    reason: "transform id is required".to_owned(),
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
                    "transform-config",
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
                job.metadata_id.clone_from(&existing.metadata_id);
                job.enabled_at_ms = match (job.enabled, existing.enabled_at_ms) {
                    (true, Some(time)) => Some(time),
                    (true, None) => Some(now),
                    (false, _) => None,
                };
            }
            None => {
                job.seq_no = 0;
                job.primary_term = 1;
                job.metadata_id = None;
                job.enabled_at_ms = job.enabled.then_some(now);
            }
        }
        if created {
            state.next_generation = state.next_generation.wrapping_add(1).max(1);
            let next_gen = state.next_generation;
            state.job_generations.insert(id.clone(), next_gen);
        }
        state.jobs.insert(id, job.clone());
        Ok(TransformPutResult { job, created })
    }

    /// Returns the in-memory generation assigned when `transform_id` was created or replaced.
    #[must_use]
    pub fn job_generation(&self, transform_id: &str) -> Option<u64> {
        self.lock_state().job_generations.get(transform_id).copied()
    }

    /// Returns a stored transform job.
    #[must_use]
    pub fn get_job(&self, transform_id: &str) -> Option<TransformJob> {
        self.lock_state().jobs.get(transform_id).cloned()
    }

    /// Returns all stored transform jobs sorted by id.
    #[must_use]
    pub fn list_jobs(&self) -> Vec<TransformJob> {
        self.lock_state().jobs.values().cloned().collect()
    }

    /// Returns all stored transform jobs paired with their generation and checkpoint from a
    /// single lock acquisition.
    #[must_use]
    pub fn list_job_snapshots(&self) -> Vec<(TransformJob, Option<u64>, TransformCheckpoint)> {
        let state = self.lock_state();
        state
            .jobs
            .values()
            .map(|job| {
                let generation = state.job_generations.get(&job.id).copied();
                let checkpoint = state.checkpoints.get(&job.id).cloned().unwrap_or_default();
                (job.clone(), generation, checkpoint)
            })
            .collect()
    }

    /// Deletes a transform job with optional optimistic concurrency checks.
    ///
    /// # Errors
    ///
    /// Returns [`QuorixError::ResourceNotFound`] or [`QuorixError::VersionConflict`].
    pub fn delete_job(
        &self,
        transform_id: &str,
        if_seq_no: Option<u64>,
        if_primary_term: Option<u64>,
    ) -> QuorixResult<TransformJob> {
        let mut state = self.lock_state();
        let Some(existing) = state.jobs.get(transform_id).cloned() else {
            return Err(QuorixError::ResourceNotFound {
                resource_type: "transform".to_owned(),
                resource_id: transform_id.to_owned(),
                reason: format!("transform [{transform_id}] not found"),
            });
        };
        check_concurrency(
            "transform-config",
            transform_id,
            existing.seq_no,
            existing.primary_term,
            if_seq_no,
            if_primary_term,
        )?;
        state.jobs.remove(transform_id);
        state.checkpoints.remove(transform_id);
        state.job_generations.remove(transform_id);
        self.backend
            .remove_checkpoint(&transform_checkpoint_key(transform_id));
        Ok(existing)
    }

    /// Marks a transform started.
    ///
    /// # Errors
    ///
    /// Returns [`QuorixError::ResourceNotFound`] when the transform does not exist.
    pub fn start_job(&self, transform_id: &str) -> QuorixResult<TransformJob> {
        let mut state = self.lock_state();
        let Some(job) = state.jobs.get_mut(transform_id) else {
            return Err(QuorixError::ResourceNotFound {
                resource_type: "transform".to_owned(),
                resource_id: transform_id.to_owned(),
                reason: format!("transform [{transform_id}] not found"),
            });
        };
        job.started = true;
        if !job.enabled {
            job.enabled = true;
            job.enabled_at_ms = Some(self.clock.now_unix_ms());
            job.seq_no = job.seq_no.saturating_add(1);
        }
        Ok(job.clone())
    }

    /// Remembers the identifier of the metadata document of a transform.
    pub fn set_metadata_id(&self, transform_id: &str, metadata_id: &str) {
        if let Some(job) = self.lock_state().jobs.get_mut(transform_id)
            && job.metadata_id.is_none()
        {
            job.metadata_id = Some(metadata_id.to_owned());
            job.seq_no = job.seq_no.saturating_add(1);
        }
    }

    /// Stores the checkpoint of a transform that a runner advanced.
    pub fn store_checkpoint(&self, transform_id: &str, mut checkpoint: TransformCheckpoint) {
        checkpoint.transform_id = transform_id.to_owned();
        let mut state = self.lock_state();
        self.save_checkpoint(&mut state, transform_id, checkpoint);
    }

    /// Turns a one-time transform off after it processed everything.
    pub fn mark_finished(&self, transform_id: &str) {
        if let Some(job) = self.lock_state().jobs.get_mut(transform_id)
            && job.enabled
        {
            job.enabled = false;
            job.enabled_at_ms = None;
            job.seq_no = job.seq_no.saturating_add(1);
        }
    }

    /// Marks a transform stopped.
    ///
    /// # Errors
    ///
    /// Returns [`QuorixError::ResourceNotFound`] when the transform does not exist.
    pub fn stop_job(&self, transform_id: &str) -> QuorixResult<TransformJob> {
        let mut state = self.lock_state();
        let Some(job) = state.jobs.get_mut(transform_id) else {
            return Err(QuorixError::ResourceNotFound {
                resource_type: "transform".to_owned(),
                resource_id: transform_id.to_owned(),
                reason: format!("transform [{transform_id}] not found"),
            });
        };
        job.started = false;
        Ok(job.clone())
    }

    /// Returns the persisted checkpoint for `transform_id`.
    #[must_use]
    pub fn checkpoint_of(&self, transform_id: &str) -> Option<TransformCheckpoint> {
        let mut state = self.lock_state();
        if let Some(value) = self
            .backend
            .get_checkpoint(&transform_checkpoint_key(transform_id))
        {
            let persisted = TransformCheckpoint::from_json(&value);
            state
                .checkpoints
                .insert(transform_id.to_owned(), persisted.clone());
            return Some(persisted);
        }
        state.checkpoints.get(transform_id).cloned()
    }

    /// Records that a run of `transform_id` failed, so it is tried again after its interval.
    pub fn record_failure(&self, transform_id: &str, now_ms: u64, reason: &str) {
        let mut state = self.lock_state();
        let mut checkpoint = state
            .checkpoints
            .get(transform_id)
            .cloned()
            .unwrap_or_default();
        checkpoint.transform_id = transform_id.to_owned();
        checkpoint.last_run_ms = now_ms;
        checkpoint.failure_reason = Some(reason.to_owned());
        self.save_checkpoint(&mut state, transform_id, checkpoint);
    }

    /// Persists a checkpoint externally (useful for restart/recovery tests).
    pub fn import_checkpoint(&self, checkpoint: TransformCheckpoint) {
        let mut state = self.lock_state();
        self.save_checkpoint(&mut state, &checkpoint.transform_id.clone(), checkpoint);
    }

    /// Exports a checkpoint if present.
    #[must_use]
    pub fn export_checkpoint(&self, transform_id: &str) -> Option<TransformCheckpoint> {
        self.checkpoint_of(transform_id)
    }

    fn save_checkpoint(
        &self,
        state: &mut TransformState,
        transform_id: &str,
        checkpoint: TransformCheckpoint,
    ) {
        self.backend.put_checkpoint(
            &transform_checkpoint_key(transform_id),
            checkpoint.to_json(),
        );
        state
            .checkpoints
            .insert(transform_id.to_owned(), checkpoint);
    }

    /// Returns explain JSON for `transform_id`.
    #[must_use]
    pub fn explain_json(&self, transform_id: &str) -> Option<JsonValue> {
        let job = self.get_job(transform_id)?;
        let checkpoint = self.checkpoint_of(transform_id).unwrap_or_default();
        let status = if !job.continuous && checkpoint.cycles_completed > 0 {
            "finished"
        } else if checkpoint.failure_reason.is_some() && job.started {
            "failed"
        } else if !job.enabled || !job.started {
            "stopped"
        } else if checkpoint.cycles_completed == 0 {
            "init"
        } else {
            "started"
        };
        let mut stats = JsonValue::object();
        stats.insert(
            "pages_processed",
            JsonValue::u64(checkpoint.pages_completed),
        );
        stats.insert(
            "documents_processed",
            JsonValue::u64(checkpoint.source_docs_seen),
        );
        stats.insert(
            "documents_indexed",
            JsonValue::u64(checkpoint.buckets_processed),
        );
        stats.insert("index_time_in_millis", JsonValue::u64(0));
        stats.insert("search_time_in_millis", JsonValue::u64(0));
        let mut metadata = JsonValue::object();
        metadata.insert("transform_id", JsonValue::string(&job.id));
        metadata.insert(
            "last_updated_at",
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
        let metadata_id = job
            .metadata_id
            .clone()
            .or_else(|| (checkpoint.cycles_completed > 0).then(|| format!("{}#metadata", job.id)));
        match &metadata_id {
            Some(id) => {
                entry.insert("metadata_id", JsonValue::string(id));
                entry.insert("transform_metadata", metadata);
            }
            None => {
                entry.insert("metadata_id", JsonValue::Null);
                entry.insert("transform_metadata", JsonValue::Null);
            }
        }
        let mut root = JsonValue::object();
        root.insert(transform_id, entry);
        Some(root)
    }

    /// Computes all composite buckets for `job` under the job creator's `SecurityContext`.
    fn compute_buckets(&self, job: &TransformJob) -> (Vec<TransformBucket>, u64) {
        let docs = self
            .backend
            .visible_documents(&job.source_index, &job.creator);
        let selection = job
            .data_selection_query
            .get("query")
            .unwrap_or(&job.data_selection_query);
        let mut buckets: BTreeMap<String, TransformBucket> = BTreeMap::new();
        let mut source_docs_seen = 0u64;
        for doc in &docs {
            if !query_matches(selection, &doc.source) {
                continue;
            }
            source_docs_seen += 1;
            let Some((canonical, fields)) = compute_transform_group_key(job, &doc.source) else {
                continue;
            };
            let bucket = buckets
                .entry(canonical.clone())
                .or_insert_with(|| TransformBucket::new(canonical, fields, &job.aggregations));
            bucket.doc_count = bucket.doc_count.saturating_add(1);
            for (agg, state) in job.aggregations.iter().zip(bucket.agg_states.iter_mut()) {
                match (agg, state) {
                    (
                        TransformAggregation::Sum { source_field, .. }
                        | TransformAggregation::Avg { source_field, .. }
                        | TransformAggregation::Min { source_field, .. }
                        | TransformAggregation::Max { source_field, .. },
                        AggState::Stats(stats),
                    ) => {
                        if let Some(value) = field_as_f64(&doc.source, source_field) {
                            stats.observe(value);
                        }
                    }
                    (
                        TransformAggregation::ValueCount { source_field, .. },
                        AggState::Stats(stats),
                    ) => {
                        if field_value(&doc.source, source_field)
                            .is_some_and(|v| !matches!(v, JsonValue::Null))
                        {
                            stats.observe(1.0);
                        }
                    }
                    (
                        TransformAggregation::Cardinality { source_field, .. },
                        AggState::Distinct(values),
                    ) => {
                        if let Some(value) = field_value(&doc.source, source_field)
                            && !matches!(value, JsonValue::Null)
                        {
                            values.insert(plain_key(value));
                        }
                    }
                    (
                        TransformAggregation::ScriptedMetric { expression, .. },
                        AggState::ScriptSum(sum),
                    ) => {
                        if let Some(value) = evaluate_script_expression(expression, &doc.source) {
                            *sum += value;
                        }
                    }
                    _ => {}
                }
            }
        }
        let mut sorted: Vec<TransformBucket> = buckets.into_values().collect();
        sorted.sort_by(|a, b| a.canonical.cmp(&b.canonical));
        (sorted, source_docs_seen)
    }

    /// Dry-run preview returning preview documents without writing to `target_index`.
    ///
    /// # Errors
    ///
    /// Returns an error string when job configuration is invalid.
    pub fn preview(&self, job: &TransformJob) -> Result<Vec<JsonValue>, String> {
        job.validate()?;
        let now = self.clock.now_unix_ms();
        let (buckets, _) = self.compute_buckets(job);
        let mut preview = Vec::with_capacity(buckets.len());
        for bucket in &buckets {
            let id = entity_document_id(&bucket.canonical);
            let source = bucket.entity_source(job, now);
            let mut item = JsonValue::object();
            item.insert("_id", JsonValue::string(&id));
            item.insert("_source", source.clone());
            if let Some(map) = source.as_object() {
                for (key, value) in map {
                    item.insert(key.clone(), value.clone());
                }
            }
            preview.push(item);
        }
        Ok(preview)
    }

    /// Attempts to execute one composite page behind the mandatory CAS slot fence.
    #[must_use]
    pub fn run_page_at(
        &self,
        transform_id: &str,
        scheduled_slot_ms: u64,
        bucket_epoch: u64,
    ) -> TransformPageOutcome {
        let Some(job) = self.get_job(transform_id) else {
            return TransformPageOutcome::NotFound(transform_id.to_owned());
        };
        if !job.enabled {
            return TransformPageOutcome::Disabled(transform_id.to_owned());
        }
        let fence = match self.lock_store.try_acquire_slot(
            &job.id,
            scheduled_slot_ms,
            &self.node_id,
            bucket_epoch,
        ) {
            Ok(fence) => fence,
            Err(rejected) => return TransformPageOutcome::FenceRejected(rejected),
        };
        let report = self.execute_page_locked(&job, scheduled_slot_ms, Some(fence.seq_no));
        TransformPageOutcome::Executed(report)
    }

    /// Executes the next composite page using a deterministic per-page schedule slot.
    ///
    /// # Errors
    ///
    /// Returns an error string when the transform is missing, disabled, or CAS fenced.
    pub fn execute_page(&self, transform_id: &str) -> Result<TransformPageReport, String> {
        let job = self
            .get_job(transform_id)
            .ok_or_else(|| format!("transform [{transform_id}] not found"))?;
        let now = self.clock.now_unix_ms();
        let base_slot = interval_slot(now, job.schedule_interval_ms);
        let pages = self
            .checkpoint_of(transform_id)
            .map_or(0, |c| c.pages_completed);
        let slot = base_slot.saturating_add(pages);
        match self.run_page_at(transform_id, slot, self.bucket_epoch()) {
            TransformPageOutcome::Executed(report) => Ok(report),
            TransformPageOutcome::FenceRejected(rejected) => Err(rejected.to_string()),
            TransformPageOutcome::NotFound(id) => Err(format!("transform [{id}] not found")),
            TransformPageOutcome::Disabled(id) => Err(format!("transform [{id}] is disabled")),
        }
    }

    fn execute_page_locked(
        &self,
        job: &TransformJob,
        scheduled_slot_ms: u64,
        fence_seq_no: Option<u64>,
    ) -> TransformPageReport {
        let now = self.clock.now_unix_ms();
        let previous = self.checkpoint_of(&job.id).unwrap_or_default();
        let (buckets, source_docs_seen) = self.compute_buckets(job);
        let cursor = if previous.completed {
            None
        } else {
            previous.after_key_key.clone()
        };
        let start = match &cursor {
            Some(key) => buckets
                .iter()
                .position(|bucket| bucket.canonical.as_str() > key.as_str())
                .unwrap_or(buckets.len()),
            None => 0,
        };
        let page_size = job.page_size.max(1);
        let end = (start + page_size).min(buckets.len());
        let page_slice = if start < end {
            &buckets[start..end]
        } else {
            &[]
        };
        let mut document_ids = Vec::with_capacity(page_slice.len());
        let mut inserted = 0usize;
        let mut updated = 0usize;
        for bucket in page_slice {
            let id = entity_document_id(&bucket.canonical);
            let source = bucket.entity_source(job, now);
            let was_inserted =
                self.backend
                    .upsert_document_as(&job.target_index, &id, source, &job.creator);
            if was_inserted {
                inserted += 1;
            } else {
                updated += 1;
            }
            document_ids.push(id);
        }
        let mut checkpoint = previous;
        checkpoint.transform_id = job.id.clone();
        checkpoint.pages_completed = checkpoint.pages_completed.saturating_add(1);
        checkpoint.buckets_processed = checkpoint
            .buckets_processed
            .saturating_add(page_slice.len() as u64);
        checkpoint.last_run_ms = now;
        checkpoint.failure_reason = None;
        checkpoint.source_docs_seen = source_docs_seen;
        let has_more = end < buckets.len();
        if let Some(last) = page_slice.last() {
            checkpoint.last_bucket_key = Some(last.canonical.clone());
            if has_more {
                checkpoint.completed = false;
                checkpoint.after_key_key = Some(last.canonical.clone());
                let mut key_map = JsonValue::object();
                for (field, value) in &last.fields {
                    key_map.insert(field.clone(), value.clone());
                }
                checkpoint.after_key = Some(key_map);
            } else {
                checkpoint.completed = true;
                checkpoint.after_key = None;
                checkpoint.after_key_key = None;
                checkpoint.cycles_completed = checkpoint.cycles_completed.saturating_add(1);
            }
        } else {
            checkpoint.completed = true;
            checkpoint.after_key = None;
            checkpoint.after_key_key = None;
        }
        {
            let mut state = self.lock_state();
            self.save_checkpoint(&mut state, &job.id, checkpoint.clone());
        }
        TransformPageReport {
            transform_id: job.id.clone(),
            scheduled_slot_ms,
            buckets_in_page: page_slice.len(),
            documents_inserted: inserted,
            documents_updated: updated,
            document_ids,
            checkpoint,
            fence_seq_no,
        }
    }

    /// Runs a transform at the current due slot, draining all composite pages behind one fence.
    #[must_use]
    pub fn run_due(&self, transform_id: &str) -> TransformRunOutcome {
        let Some(job) = self.get_job(transform_id) else {
            return TransformRunOutcome::NotFound(transform_id.to_owned());
        };
        if !job.enabled {
            return TransformRunOutcome::Disabled(transform_id.to_owned());
        }
        let now = self.clock.now_unix_ms();
        let slot_ms = interval_slot(now, job.schedule_interval_ms);
        let fence = match self.lock_store.try_acquire_slot(
            &job.id,
            slot_ms,
            &self.node_id,
            self.bucket_epoch(),
        ) {
            Ok(fence) => fence,
            Err(rejected) => return TransformRunOutcome::FenceRejected(rejected),
        };
        let mut pages = 0u64;
        let mut buckets_processed = 0u64;
        let mut documents_inserted = 0u64;
        let mut documents_updated = 0u64;
        let mut checkpoint = self.checkpoint_of(transform_id).unwrap_or_default();
        for _ in 0..10_000 {
            let page = self.execute_page_locked(&job, slot_ms, Some(fence.seq_no));
            pages += 1;
            buckets_processed += page.buckets_in_page as u64;
            documents_inserted += page.documents_inserted as u64;
            documents_updated += page.documents_updated as u64;
            checkpoint = page.checkpoint;
            if checkpoint.completed {
                break;
            }
        }
        TransformRunOutcome::Executed(TransformRunReport {
            transform_id: job.id.clone(),
            scheduled_slot_ms: slot_ms,
            pages,
            buckets_processed,
            documents_inserted,
            documents_updated,
            checkpoint,
            fence_seq_no: Some(fence.seq_no),
        })
    }

    /// Convenience full transform run returning a report or an error string.
    ///
    /// # Errors
    ///
    /// Returns an error string when the transform is missing, disabled, or CAS fenced.
    pub fn execute(&self, transform_id: &str) -> Result<TransformRunReport, String> {
        match self.run_due(transform_id) {
            TransformRunOutcome::Executed(report) => Ok(report),
            TransformRunOutcome::FenceRejected(rejected) => Err(rejected.to_string()),
            TransformRunOutcome::NotFound(id) => Err(format!("transform [{id}] not found")),
            TransformRunOutcome::Disabled(id) => Err(format!("transform [{id}] is disabled")),
        }
    }

    /// Alias for [`Self::execute`].
    ///
    /// # Errors
    ///
    /// Returns an error string when the transform is missing, disabled, or CAS fenced.
    pub fn run_transform(&self, transform_id: &str) -> Result<TransformRunReport, String> {
        self.execute(transform_id)
    }
}

fn transform_checkpoint_key(transform_id: &str) -> String {
    format!("transform:checkpoint:{transform_id}")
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

fn entity_document_id(group_key: &str) -> String {
    format!("{:016x}", stable_hash64(group_key))
}

fn compute_transform_group_key(
    job: &TransformJob,
    source: &JsonValue,
) -> Option<(String, BTreeMap<String, JsonValue>)> {
    if job.groups.is_empty() {
        let fields: BTreeMap<String, JsonValue> = BTreeMap::new();
        return Some(("global".to_owned(), fields));
    }
    let mut parts = Vec::with_capacity(job.groups.len());
    let mut fields = BTreeMap::new();
    for group in &job.groups {
        match group {
            TransformGroup::Terms {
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
            TransformGroup::DateHistogram {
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
            TransformGroup::Histogram {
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

// ---------------------------------------------------------------------------
// Minimal Painless-style arithmetic expression evaluator for scripted_metric
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
enum ScriptToken {
    Number(f64),
    Ident(String),
    Str(String),
    Plus,
    Minus,
    Star,
    Slash,
    LParen,
    RParen,
    LBracket,
    RBracket,
    Dot,
    Comma,
}

fn tokenize_script(input: &str) -> Result<Vec<ScriptToken>, String> {
    let bytes = input.as_bytes();
    let mut tokens = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() {
        let ch = bytes[i] as char;
        if ch.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        match ch {
            '+' => {
                tokens.push(ScriptToken::Plus);
                i += 1;
            }
            '-' => {
                tokens.push(ScriptToken::Minus);
                i += 1;
            }
            '*' => {
                tokens.push(ScriptToken::Star);
                i += 1;
            }
            '/' => {
                tokens.push(ScriptToken::Slash);
                i += 1;
            }
            '(' => {
                tokens.push(ScriptToken::LParen);
                i += 1;
            }
            ')' => {
                tokens.push(ScriptToken::RParen);
                i += 1;
            }
            '[' => {
                tokens.push(ScriptToken::LBracket);
                i += 1;
            }
            ']' => {
                tokens.push(ScriptToken::RBracket);
                i += 1;
            }
            '.' => {
                tokens.push(ScriptToken::Dot);
                i += 1;
            }
            ',' => {
                tokens.push(ScriptToken::Comma);
                i += 1;
            }
            '\'' | '"' => {
                let quote = bytes[i];
                i += 1;
                let mut out = String::new();
                let mut closed = false;
                while i < bytes.len() {
                    let byte = bytes[i];
                    if byte == b'\\' && i + 1 < bytes.len() {
                        out.push(bytes[i + 1] as char);
                        i += 2;
                    } else if byte == quote {
                        i += 1;
                        closed = true;
                        break;
                    } else {
                        let rest = std::str::from_utf8(&bytes[i..])
                            .map_err(|_| "invalid UTF-8 in script string".to_owned())?;
                        let c = rest
                            .chars()
                            .next()
                            .ok_or_else(|| "unterminated string".to_owned())?;
                        out.push(c);
                        i += c.len_utf8();
                    }
                }
                if !closed {
                    return Err("unterminated string literal in script".to_owned());
                }
                tokens.push(ScriptToken::Str(out));
            }
            '0'..='9' => {
                let start = i;
                let mut seen_dot = false;
                while i < bytes.len() {
                    let c = bytes[i] as char;
                    if c.is_ascii_digit() {
                        i += 1;
                    } else if c == '.' && !seen_dot {
                        seen_dot = true;
                        i += 1;
                    } else {
                        break;
                    }
                }
                let text = std::str::from_utf8(&bytes[start..i])
                    .map_err(|_| "invalid number in script".to_owned())?;
                let number = text
                    .parse::<f64>()
                    .map_err(|_| format!("invalid number `{text}` in script"))?;
                tokens.push(ScriptToken::Number(number));
            }
            c if c.is_ascii_alphabetic() || c == '_' => {
                let start = i;
                while i < bytes.len() {
                    let c = bytes[i] as char;
                    if c.is_ascii_alphanumeric() || c == '_' {
                        i += 1;
                    } else {
                        break;
                    }
                }
                let ident = std::str::from_utf8(&bytes[start..i])
                    .map_err(|_| "invalid identifier in script".to_owned())?;
                tokens.push(ScriptToken::Ident(ident.to_owned()));
            }
            other => {
                return Err(format!("unexpected character `{other}` in script"));
            }
        }
    }
    Ok(tokens)
}

#[derive(Debug, Clone)]
enum ScriptExpr {
    Number(f64),
    Field(String),
    Neg(Box<ScriptExpr>),
    Binary(Box<ScriptExpr>, char, Box<ScriptExpr>),
}

struct ScriptParser {
    tokens: Vec<ScriptToken>,
    pos: usize,
}

impl ScriptParser {
    fn new(tokens: Vec<ScriptToken>) -> Self {
        Self { tokens, pos: 0 }
    }

    fn peek(&self) -> Option<&ScriptToken> {
        self.tokens.get(self.pos)
    }

    fn next(&mut self) -> Option<ScriptToken> {
        let token = self.tokens.get(self.pos).cloned();
        if token.is_some() {
            self.pos += 1;
        }
        token
    }

    fn parse(&mut self) -> Result<ScriptExpr, String> {
        let expr = self.parse_additive()?;
        if self.pos != self.tokens.len() {
            return Err("unexpected trailing tokens in script".to_owned());
        }
        Ok(expr)
    }

    fn parse_additive(&mut self) -> Result<ScriptExpr, String> {
        let mut left = self.parse_multiplicative()?;
        loop {
            let op = match self.peek() {
                Some(ScriptToken::Plus) => '+',
                Some(ScriptToken::Minus) => '-',
                _ => break,
            };
            self.next();
            let right = self.parse_multiplicative()?;
            left = ScriptExpr::Binary(Box::new(left), op, Box::new(right));
        }
        Ok(left)
    }

    fn parse_multiplicative(&mut self) -> Result<ScriptExpr, String> {
        let mut left = self.parse_unary()?;
        loop {
            let op = match self.peek() {
                Some(ScriptToken::Star) => '*',
                Some(ScriptToken::Slash) => '/',
                _ => break,
            };
            self.next();
            let right = self.parse_unary()?;
            left = ScriptExpr::Binary(Box::new(left), op, Box::new(right));
        }
        Ok(left)
    }

    fn parse_unary(&mut self) -> Result<ScriptExpr, String> {
        match self.peek() {
            Some(ScriptToken::Minus) => {
                self.next();
                Ok(ScriptExpr::Neg(Box::new(self.parse_unary()?)))
            }
            Some(ScriptToken::Plus) => {
                self.next();
                self.parse_unary()
            }
            _ => self.parse_primary(),
        }
    }

    fn parse_primary(&mut self) -> Result<ScriptExpr, String> {
        match self.next() {
            Some(ScriptToken::Number(number)) => Ok(ScriptExpr::Number(number)),
            Some(ScriptToken::LParen) => {
                let expr = self.parse_additive()?;
                match self.next() {
                    Some(ScriptToken::RParen) => Ok(expr),
                    _ => Err("missing closing parenthesis in script".to_owned()),
                }
            }
            Some(ScriptToken::Str(text)) => Ok(ScriptExpr::Field(text)),
            Some(ScriptToken::Ident(name)) => {
                if name == "doc" {
                    return self.parse_doc_access();
                }
                if name == "params" {
                    // Consume `params.<name>` and treat as a numeric field fallback of 0.0.
                    if matches!(self.peek(), Some(ScriptToken::Dot)) {
                        self.next();
                        let _ = self.next();
                    }
                    return Ok(ScriptExpr::Number(0.0));
                }
                Ok(ScriptExpr::Field(name))
            }
            Some(other) => Err(format!("unexpected token `{other:?}` in script")),
            None => Err("unexpected end of script".to_owned()),
        }
    }

    fn parse_doc_access(&mut self) -> Result<ScriptExpr, String> {
        if matches!(self.peek(), Some(ScriptToken::LBracket)) {
            self.next();
            let field = match self.next() {
                Some(ScriptToken::Str(name)) => name,
                _ => return Err("doc[...] requires a string field name".to_owned()),
            };
            match self.next() {
                Some(ScriptToken::RBracket) => {}
                _ => return Err("missing closing bracket in doc access".to_owned()),
            }
            // Consume optional `.value` or `.field`.
            if matches!(self.peek(), Some(ScriptToken::Dot)) {
                self.next();
                let _ = self.next();
            }
            return Ok(ScriptExpr::Field(field));
        }
        if matches!(self.peek(), Some(ScriptToken::Dot)) {
            self.next();
            let field = match self.next() {
                Some(ScriptToken::Ident(name)) => name,
                _ => return Err("doc. requires a field name".to_owned()),
            };
            if matches!(self.peek(), Some(ScriptToken::Dot)) {
                self.next();
                let _ = self.next();
            }
            return Ok(ScriptExpr::Field(field));
        }
        Err("doc must be followed by [...] or .field".to_owned())
    }
}

fn parse_script_expression(expression: &str) -> Result<ScriptExpr, String> {
    if expression.trim().is_empty() {
        return Err("scripted_metric expression cannot be empty".to_owned());
    }
    let tokens = tokenize_script(expression)?;
    let mut parser = ScriptParser::new(tokens);
    parser.parse()
}

fn evaluate_script_expr(expr: &ScriptExpr, source: &JsonValue) -> Option<f64> {
    match expr {
        ScriptExpr::Number(number) => Some(*number),
        ScriptExpr::Field(field) => field_as_f64(source, field),
        ScriptExpr::Neg(inner) => evaluate_script_expr(inner, source).map(|v| -v),
        ScriptExpr::Binary(left, op, right) => {
            let a = evaluate_script_expr(left, source)?;
            let b = evaluate_script_expr(right, source)?;
            let value = match op {
                '+' => a + b,
                '-' => a - b,
                '*' => a * b,
                '/' => {
                    if b == 0.0 {
                        return None;
                    }
                    a / b
                }
                _ => return None,
            };
            value.is_finite().then_some(value)
        }
    }
}

fn evaluate_script_expression(expression: &str, source: &JsonValue) -> Option<f64> {
    let expr = parse_script_expression(expression).ok()?;
    evaluate_script_expr(&expr, source)
}

/// Parses a transform JSON request body.
///
/// # Errors
///
/// Returns a parse error string for invalid UTF-8 or JSON.
pub fn parse_transform_json_body(body: &[u8]) -> Result<JsonValue, String> {
    if body.is_empty() {
        return Ok(JsonValue::object());
    }
    let text = std::str::from_utf8(body).map_err(|_| "body must be valid UTF-8".to_owned())?;
    if text.trim().is_empty() {
        return Ok(JsonValue::object());
    }
    parse_json(text)
}
