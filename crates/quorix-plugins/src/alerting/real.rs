//! Monitors and workflows in the document format of OpenSearch: schedules, inputs, the four kinds
//! of triggers and the selector expressions of document-level and chained triggers.

#![deny(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};

use super::json::JsonValue;
use super::monitor::{Action, MonitorType, Trigger, TriggerCondition};

/// When a monitor or workflow runs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Schedule {
    /// Every `interval` units, counted from the time the job was enabled.
    Period {
        /// Number of units between two runs.
        interval: u64,
        /// Unit as written in the request (`MINUTES`, `HOURS`, `DAYS`).
        unit: String,
    },
    /// A five field cron expression in a time zone.
    Cron {
        /// The expression.
        expression: String,
        /// IANA name of the time zone.
        timezone: String,
    },
}

impl Schedule {
    /// Length of one period; a cron schedule counts as one minute.
    #[must_use]
    pub fn interval_ms(&self) -> u64 {
        match self {
            Self::Period { interval, unit } => {
                interval.saturating_mul(unit_ms(unit).unwrap_or(60_000))
            }
            Self::Cron { .. } => 60_000,
        }
    }

    /// The `schedule` object of a monitor document.
    #[must_use]
    pub fn to_json(&self) -> JsonValue {
        let mut obj = JsonValue::object();
        match self {
            Self::Period { interval, unit } => {
                let mut period = JsonValue::object();
                period.insert("interval", JsonValue::u64(*interval));
                period.insert("unit", JsonValue::string(unit));
                obj.insert("period", period);
            }
            Self::Cron {
                expression,
                timezone,
            } => {
                let mut cron = JsonValue::object();
                cron.insert("expression", JsonValue::string(expression));
                cron.insert("timezone", JsonValue::string(timezone));
                obj.insert("cron", cron);
            }
        }
        obj
    }

    /// Reads the `schedule` object of a request.
    ///
    /// # Errors
    ///
    /// Returns a message when the object is neither a valid period nor a valid cron schedule.
    pub fn parse(value: &JsonValue) -> Result<Self, String> {
        if let Some(period) = value.get("period") {
            let interval = period
                .get_u64("interval")
                .filter(|interval| *interval > 0)
                .ok_or_else(|| "schedule.period.interval must be a positive integer".to_owned())?;
            let unit = period
                .get_str("unit")
                .ok_or_else(|| "schedule.period.unit is required".to_owned())?;
            if !matches!(
                unit.to_ascii_uppercase().as_str(),
                "MINUTES" | "HOURS" | "DAYS"
            ) {
                return Err(format!(
                    "schedule.period.unit [{unit}] is not one of MINUTES, HOURS, DAYS"
                ));
            }
            return Ok(Self::Period {
                interval,
                unit: unit.to_owned(),
            });
        }
        if let Some(cron) = value.get("cron") {
            let expression = cron
                .get_str("expression")
                .ok_or_else(|| "schedule.cron.expression is required".to_owned())?;
            if expression.split_whitespace().count() != 5 {
                return Err(format!(
                    "schedule.cron.expression [{expression}] must have five fields"
                ));
            }
            let timezone = cron.get_str("timezone").unwrap_or("UTC");
            return Ok(Self::Cron {
                expression: expression.to_owned(),
                timezone: timezone.to_owned(),
            });
        }
        Err("schedule must contain period or cron".to_owned())
    }
}

/// Milliseconds in one schedule unit.
#[must_use]
pub fn unit_ms(unit: &str) -> Option<u64> {
    match unit.trim().to_ascii_uppercase().as_str() {
        "MILLISECOND" | "MILLISECONDS" => Some(1),
        "SECOND" | "SECONDS" => Some(1_000),
        "MINUTE" | "MINUTES" => Some(60_000),
        "HOUR" | "HOURS" => Some(3_600_000),
        "DAY" | "DAYS" => Some(86_400_000),
        _ => None,
    }
}

/// Kind of a trigger, named by the wrapper object of the trigger.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TriggerKind {
    /// `query_level_trigger`, also the kind of a trigger in the older format.
    #[default]
    Query,
    /// `bucket_level_trigger`.
    Bucket,
    /// `document_level_trigger`.
    Document,
    /// `chained_alert_trigger` of a workflow.
    Chained,
}

impl TriggerKind {
    /// Key of the wrapper object.
    #[must_use]
    pub const fn wrapper(self) -> &'static str {
        match self {
            Self::Query => "query_level_trigger",
            Self::Bucket => "bucket_level_trigger",
            Self::Document => "document_level_trigger",
            Self::Chained => "chained_alert_trigger",
        }
    }

    fn from_wrapper(name: &str) -> Option<Self> {
        [Self::Query, Self::Bucket, Self::Document, Self::Chained]
            .into_iter()
            .find(|kind| kind.wrapper() == name)
    }
}

/// Condition of a bucket-level trigger.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BucketSpec {
    /// Path of the aggregation whose buckets are selected, below `aggregations`.
    pub parent_bucket_path: String,
    /// Names of the script parameters and the bucket values they read.
    pub buckets_path: BTreeMap<String, String>,
    /// Script that decides per bucket.
    pub script: String,
}

/// One query of a document-level monitor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DocQuery {
    /// Query identifier.
    pub id: String,
    /// Query name.
    pub name: String,
    /// Query in the Lucene query string syntax.
    pub query: String,
    /// Tags that the trigger conditions select on.
    pub tags: Vec<String>,
}

/// What a monitor reads.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum MonitorInput {
    /// A search of the indices of the monitor.
    #[default]
    Search,
    /// Queries run over the documents that were written since the last run.
    DocLevel {
        /// The queries.
        queries: Vec<DocQuery>,
    },
    /// The response of a cluster API.
    ClusterMetrics {
        /// Name of the API, for example `CLUSTER_HEALTH`.
        api_type: String,
        /// Path with the `path_params` filled in.
        path: String,
        /// Parameters appended to the path of the API.
        path_params: String,
    },
}

/// What the monitor keeps of its document in the format of OpenSearch.
#[derive(Debug, Clone, PartialEq)]
pub struct RealMonitor {
    /// What the monitor reads.
    pub input: MonitorInput,
    /// Moment the monitor was enabled; periods are counted from it.
    pub enabled_time_ms: u64,
    /// The document as it is returned, apart from the fields that change on every write.
    pub body: JsonValue,
}

/// Result of reading a monitor document.
pub(crate) struct ParsedMonitor {
    pub schedule: Schedule,
    pub enabled: bool,
    pub indices: Vec<String>,
    pub query: JsonValue,
    pub triggers: Vec<Trigger>,
    pub real: RealMonitor,
}

fn string_list(value: Option<&JsonValue>) -> Vec<String> {
    value
        .and_then(JsonValue::as_array)
        .map(|items| {
            items
                .iter()
                .filter_map(JsonValue::as_str)
                .map(str::to_owned)
                .collect()
        })
        .unwrap_or_default()
}

/// Twenty characters from the alphabet of OpenSearch document ids, derived from `seed`.
#[must_use]
pub fn generated_id(seed: &str) -> String {
    const ALPHABET: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
    let mut state: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in seed.bytes() {
        state ^= u64::from(byte);
        state = state.wrapping_mul(0x0100_0000_01b3);
    }
    let mut out = String::with_capacity(20);
    for _ in 0..20 {
        state ^= state >> 30;
        state = state.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        state ^= state >> 27;
        state = state.wrapping_mul(0x94d0_49bb_1331_11eb);
        state ^= state >> 31;
        out.push(char::from(ALPHABET[(state & 63) as usize]));
    }
    out
}

fn parse_severity(value: Option<&JsonValue>) -> Result<u8, String> {
    let number = match value {
        Some(JsonValue::String(text)) => text.trim().parse::<u64>().ok(),
        Some(other) => other.as_u64(),
        None => None,
    };
    match number {
        Some(severity @ 1..=5) => Ok(severity as u8),
        _ => Err("trigger severity must be one of 1, 2, 3, 4, 5".to_owned()),
    }
}

fn script_source(condition: &JsonValue) -> Option<String> {
    condition
        .get("script")
        .and_then(|script| script.get_str("source").or_else(|| script.as_str()))
        .map(str::to_owned)
}

fn parse_action(item: &JsonValue, seed: &str, index: usize) -> Result<(Action, JsonValue), String> {
    if item.as_object().is_none() {
        return Err("action must be an object".to_owned());
    }
    let name = item
        .get_str("name")
        .ok_or_else(|| "action name is required".to_owned())?
        .to_owned();
    let destination_id = item
        .get_str("destination_id")
        .ok_or_else(|| "action destination_id is required".to_owned())?
        .to_owned();
    let id = item.get_str("id").filter(|id| !id.is_empty()).map_or_else(
        || generated_id(&format!("{seed}:action:{index}")),
        str::to_owned,
    );
    let template = |key: &str| {
        item.get(key)
            .and_then(|value| value.get_str("source").or_else(|| value.as_str()))
            .map(str::to_owned)
    };
    let message_template = template("message_template")
        .ok_or_else(|| "action message_template is required".to_owned())?;
    let subject_template = template("subject_template").unwrap_or_default();
    let throttle_enabled = item.get_bool("throttle_enabled").unwrap_or(false);
    let (throttle_value, throttle_unit) =
        item.get("throttle").map_or((0, "MINUTES".to_owned()), |t| {
            (
                t.get_u64("value").unwrap_or(0),
                t.get_str("unit").unwrap_or("MINUTES").to_owned(),
            )
        });
    if throttle_enabled && (throttle_value == 0 || unit_ms(&throttle_unit).is_none()) {
        return Err("action throttle needs a positive value and a unit".to_owned());
    }
    let mut raw = item.clone();
    raw.insert("id", JsonValue::string(&id));
    if raw.get("throttle_enabled").is_none() {
        raw.insert("throttle_enabled", JsonValue::Bool(false));
    }
    Ok((
        Action {
            id,
            name,
            destination_id,
            subject_template,
            message_template,
            throttle_enabled,
            throttle_value,
            throttle_unit,
        },
        raw,
    ))
}

/// Reads one element of `triggers`; returns the trigger and the document that is stored for it.
pub(crate) fn parse_trigger(
    item: &JsonValue,
    monitor_seed: &str,
    index: usize,
    allowed: &[TriggerKind],
) -> Result<(Trigger, JsonValue), String> {
    let object = item
        .as_object()
        .ok_or_else(|| "trigger must be an object".to_owned())?;
    let (wrapper, inner) = object
        .iter()
        .find(|(key, _)| TriggerKind::from_wrapper(key).is_some())
        .ok_or_else(|| {
            "trigger must be one of query_level_trigger, bucket_level_trigger, document_level_trigger, chained_alert_trigger".to_owned()
        })?;
    let kind = TriggerKind::from_wrapper(wrapper).unwrap_or_default();
    if !allowed.contains(&kind) {
        return Err(format!("trigger [{wrapper}] does not fit the monitor type"));
    }
    let name = inner
        .get_str("name")
        .filter(|name| !name.trim().is_empty())
        .ok_or_else(|| "trigger name is required".to_owned())?
        .to_owned();
    let severity = parse_severity(inner.get("severity"))?;
    let seed = format!("{monitor_seed}:trigger:{index}:{name}");
    let id = inner
        .get_str("id")
        .filter(|id| !id.is_empty())
        .map_or_else(|| generated_id(&seed), str::to_owned);
    let condition_json = inner
        .get("condition")
        .ok_or_else(|| "trigger condition is required".to_owned())?;
    let mut bucket = None;
    let source = match kind {
        TriggerKind::Bucket => {
            let parent = condition_json
                .get_str("parent_bucket_path")
                .ok_or_else(|| "bucket-level trigger needs parent_bucket_path".to_owned())?;
            let script = script_source(condition_json)
                .ok_or_else(|| "bucket-level trigger needs a script".to_owned())?;
            let buckets_path = condition_json
                .get("buckets_path")
                .and_then(JsonValue::as_object)
                .map(|map| {
                    map.iter()
                        .filter_map(|(key, value)| Some((key.clone(), value.as_str()?.to_owned())))
                        .collect()
                })
                .unwrap_or_default();
            bucket = Some(BucketSpec {
                parent_bucket_path: parent.to_owned(),
                buckets_path,
                script: script.clone(),
            });
            script
        }
        _ => script_source(condition_json)
            .ok_or_else(|| "trigger condition needs a script".to_owned())?,
    };
    let mut actions = Vec::new();
    let mut raw_actions = Vec::new();
    for (position, action) in inner
        .get("actions")
        .and_then(JsonValue::as_array)
        .unwrap_or(&[])
        .iter()
        .enumerate()
    {
        let (action, raw) = parse_action(action, &seed, position)?;
        actions.push(action);
        raw_actions.push(raw);
    }
    let mut stored = inner.clone();
    stored.insert("id", JsonValue::string(&id));
    stored.insert("actions", JsonValue::Array(raw_actions));
    let mut document = JsonValue::object();
    document.insert(wrapper.clone(), stored.clone());
    Ok((
        Trigger {
            id,
            name,
            severity,
            condition: TriggerCondition::PainlessExpression { source },
            actions,
            kind,
            bucket,
            raw: Some(document.clone()),
        },
        document,
    ))
}

/// Reads a monitor document that has `inputs`.
pub(crate) fn parse_monitor(
    source: &JsonValue,
    monitor_type: MonitorType,
    seed: &str,
    now_ms: u64,
    previous_enabled_time: Option<u64>,
) -> Result<ParsedMonitor, String> {
    let schedule = Schedule::parse(
        source
            .get("schedule")
            .ok_or_else(|| "schedule is required".to_owned())?,
    )?;
    let inputs = source
        .get("inputs")
        .and_then(JsonValue::as_array)
        .ok_or_else(|| "inputs is required".to_owned())?;
    let [input] = inputs else {
        return Err("a monitor needs exactly one input".to_owned());
    };
    let mut indices = Vec::new();
    let mut query = super::monitor::match_all_query();
    let parsed_input = if let Some(search) = input.get("search") {
        indices = string_list(search.get("indices"));
        if indices.is_empty() {
            return Err("a search input needs at least one index".to_owned());
        }
        query = search
            .get("query")
            .cloned()
            .ok_or_else(|| "a search input needs a query".to_owned())?;
        MonitorInput::Search
    } else if let Some(doc) = input.get("doc_level_input") {
        indices = string_list(doc.get("indices"));
        if indices.is_empty() {
            return Err("a document-level input needs at least one index".to_owned());
        }
        let mut queries = Vec::new();
        for (position, query) in doc
            .get("queries")
            .and_then(JsonValue::as_array)
            .unwrap_or(&[])
            .iter()
            .enumerate()
        {
            let text = query
                .get_str("query")
                .ok_or_else(|| "a document-level query needs a query string".to_owned())?;
            let name = query
                .get_str("name")
                .map_or_else(|| format!("query-{position}"), str::to_owned);
            queries.push(DocQuery {
                id: query.get_str("id").map_or_else(
                    || generated_id(&format!("{seed}:query:{position}")),
                    str::to_owned,
                ),
                name,
                query: text.to_owned(),
                tags: string_list(query.get("tags")),
            });
        }
        if queries.is_empty() {
            return Err("a document-level input needs at least one query".to_owned());
        }
        MonitorInput::DocLevel { queries }
    } else if let Some(uri) = input.get("uri") {
        let api_type = uri
            .get_str("api_type")
            .ok_or_else(|| "a uri input needs api_type".to_owned())?
            .to_ascii_uppercase();
        let (default_path, path_params_required) = cluster_api_path(&api_type)
            .ok_or_else(|| format!("unsupported cluster metrics api_type [{api_type}]"))?;
        let path_params = uri.get_str("path_params").unwrap_or("").to_owned();
        if path_params_required && path_params.is_empty() {
            return Err(format!("api_type [{api_type}] needs path_params"));
        }
        let path = uri
            .get_str("path")
            .map_or_else(|| default_path.to_owned(), str::to_owned);
        MonitorInput::ClusterMetrics {
            api_type,
            path,
            path_params,
        }
    } else {
        return Err("input must be search, doc_level_input or uri".to_owned());
    };
    let allowed: &[TriggerKind] = match monitor_type {
        MonitorType::QueryLevel => &[TriggerKind::Query],
        MonitorType::BucketLevel => &[TriggerKind::Bucket],
        MonitorType::DocumentLevel => &[TriggerKind::Document],
        MonitorType::Composite => &[TriggerKind::Chained],
    };
    match (&parsed_input, monitor_type) {
        (MonitorInput::DocLevel { .. }, MonitorType::DocumentLevel)
        | (MonitorInput::Search, MonitorType::QueryLevel | MonitorType::BucketLevel)
        | (MonitorInput::ClusterMetrics { .. }, MonitorType::QueryLevel) => {}
        _ => return Err("the input does not fit the monitor type".to_owned()),
    }
    let mut triggers = Vec::new();
    let mut documents = Vec::new();
    let mut seen = BTreeSet::new();
    for (position, item) in source
        .get("triggers")
        .and_then(JsonValue::as_array)
        .unwrap_or(&[])
        .iter()
        .enumerate()
    {
        let (trigger, document) = parse_trigger(item, seed, position, allowed)?;
        if !seen.insert(trigger.id.clone()) {
            return Err(format!("duplicate trigger id [{}]", trigger.id));
        }
        triggers.push(trigger);
        documents.push(document);
    }
    let enabled = source.get_bool("enabled").unwrap_or(true);
    let enabled_time_ms = previous_enabled_time.unwrap_or(now_ms);
    let mut body = source.clone();
    body.insert("type", JsonValue::string("monitor"));
    body.insert("schema_version", JsonValue::u64(0));
    body.insert("enabled", JsonValue::Bool(enabled));
    body.insert("triggers", JsonValue::Array(documents));
    if let MonitorInput::DocLevel { queries } = &parsed_input {
        let rendered: Vec<JsonValue> = queries
            .iter()
            .map(|query| {
                let mut obj = JsonValue::object();
                obj.insert("id", JsonValue::string(&query.id));
                obj.insert("name", JsonValue::string(&query.name));
                obj.insert("query", JsonValue::string(&query.query));
                obj.insert(
                    "tags",
                    JsonValue::Array(query.tags.iter().map(JsonValue::string).collect()),
                );
                obj
            })
            .collect();
        let mut doc = input
            .get("doc_level_input")
            .cloned()
            .unwrap_or_else(JsonValue::object);
        doc.insert("queries", JsonValue::Array(rendered));
        let mut wrapped = JsonValue::object();
        wrapped.insert("doc_level_input", doc);
        body.insert("inputs", JsonValue::Array(vec![wrapped]));
    }
    Ok(ParsedMonitor {
        schedule,
        enabled,
        indices,
        query,
        triggers,
        real: RealMonitor {
            input: parsed_input,
            enabled_time_ms,
            body,
        },
    })
}

/// Default path of a cluster API and whether it needs `path_params`.
fn cluster_api_path(api_type: &str) -> Option<(&'static str, bool)> {
    Some(match api_type {
        "CLUSTER_HEALTH" => ("_cluster/health", false),
        "CLUSTER_STATS" => ("_cluster/stats", false),
        "CLUSTER_SETTINGS" => ("_cluster/settings", false),
        "NODES_STATS" => ("_nodes/stats", false),
        "CAT_INDICES" => ("_cat/indices", false),
        "CAT_PENDING_TASKS" => ("_cat/pending_tasks", false),
        "CAT_RECOVERY" => ("_cat/recovery", false),
        "CAT_SHARDS" => ("_cat/shards", false),
        "CAT_SNAPSHOTS" => ("_cat/snapshots", true),
        "CAT_TASKS" => ("_cat/tasks", false),
        _ => return None,
    })
}

/// Name of the monitor document that the router returns for a monitor in the new format.
#[must_use]
pub fn render_monitor(
    real: &RealMonitor,
    schedule: &Schedule,
    enabled: bool,
    last_update_ms: u64,
    username: &str,
    roles: &[String],
) -> JsonValue {
    let mut body = real.body.clone();
    body.insert("schedule", schedule.to_json());
    body.insert("enabled", JsonValue::Bool(enabled));
    if enabled {
        body.insert("enabled_time", JsonValue::u64(real.enabled_time_ms));
    } else {
        body.insert("enabled_time", JsonValue::Null);
    }
    body.insert("last_update_time", JsonValue::u64(last_update_ms));
    if !username.is_empty() {
        let mut user = JsonValue::object();
        user.insert("name", JsonValue::string(username));
        user.insert("backend_roles", JsonValue::Array(Vec::new()));
        user.insert(
            "roles",
            JsonValue::Array(roles.iter().map(JsonValue::string).collect()),
        );
        user.insert("custom_attribute_names", JsonValue::Array(Vec::new()));
        user.insert("user_requested_tenant", JsonValue::Null);
        body.insert("user", user);
    }
    let mut sources = JsonValue::object();
    for (key, value) in [
        ("query_index", ".opensearch-alerting-queries"),
        (
            "findings_index",
            ".opensearch-alerting-finding-history-write",
        ),
        ("alerts_index", ".opendistro-alerting-alerts"),
        (
            "alerts_history_index",
            ".opendistro-alerting-alert-history-write",
        ),
    ] {
        sources.insert(key, JsonValue::string(value));
    }
    sources.insert("findings_enabled", JsonValue::Bool(false));
    if body.get("data_sources").is_none() {
        body.insert("data_sources", sources);
    }
    body
}

/// Evaluates `head[key=value] && ...` selector expressions such as `query[tag=sev1]` of a
/// document-level trigger or `monitor[id=a]` of a chained trigger.
///
/// # Errors
///
/// Returns a message when the expression is not well formed.
pub fn eval_selector(
    source: &str,
    head: &str,
    selected: &dyn Fn(&str, &str) -> bool,
) -> Result<bool, String> {
    let mut parser = SelectorParser {
        chars: source.chars().collect(),
        pos: 0,
        head,
        selected,
    };
    let value = parser.or()?;
    parser.skip_ws();
    if parser.pos != parser.chars.len() {
        return Err(format!("unexpected input in [{source}]"));
    }
    Ok(value)
}

struct SelectorParser<'a> {
    chars: Vec<char>,
    pos: usize,
    head: &'a str,
    selected: &'a dyn Fn(&str, &str) -> bool,
}

impl SelectorParser<'_> {
    fn skip_ws(&mut self) {
        while self.chars.get(self.pos).is_some_and(|c| c.is_whitespace()) {
            self.pos += 1;
        }
    }

    fn eat(&mut self, text: &str) -> bool {
        self.skip_ws();
        let wanted: Vec<char> = text.chars().collect();
        if self.chars[self.pos..].starts_with(&wanted) {
            self.pos += wanted.len();
            true
        } else {
            false
        }
    }

    fn or(&mut self) -> Result<bool, String> {
        let mut value = self.and()?;
        while self.eat("||") {
            let right = self.and()?;
            value = value || right;
        }
        Ok(value)
    }

    fn and(&mut self) -> Result<bool, String> {
        let mut value = self.unary()?;
        while self.eat("&&") {
            let right = self.unary()?;
            value = value && right;
        }
        Ok(value)
    }

    fn unary(&mut self) -> Result<bool, String> {
        if self.eat("!") {
            return Ok(!self.unary()?);
        }
        if self.eat("(") {
            let value = self.or()?;
            if !self.eat(")") {
                return Err("missing closing parenthesis".to_owned());
            }
            return Ok(value);
        }
        if !self.eat(self.head) || !self.eat("[") {
            return Err(format!("expected {}[key=value]", self.head));
        }
        let start = self.pos;
        while self.chars.get(self.pos).is_some_and(|c| *c != ']') {
            self.pos += 1;
        }
        let inner: String = self.chars[start..self.pos].iter().collect();
        if !self.eat("]") {
            return Err("missing closing bracket".to_owned());
        }
        let (key, value) = inner
            .split_once('=')
            .ok_or_else(|| format!("selector [{inner}] needs key=value"))?;
        Ok((self.selected)(key.trim(), value.trim()))
    }
}
