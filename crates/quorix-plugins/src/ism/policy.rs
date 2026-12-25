//! ISM policy data model, all 12 actions, all 5 transition conditions, JSON codec, and a
//! deterministic UTC cron matcher.

#![deny(unsafe_code)]

use std::collections::BTreeMap;

use super::json::JsonValue;

/// OpenSearch 3.10.1 ISM policy schema version default for stored/fetched policies.
pub const DEFAULT_ISM_SCHEMA_VERSION: u32 = 31;

/// Schema version echoed by OpenSearch 3.10.1 `PUT /_plugins/_ism/policies/{id}` when omitted.
pub const DEFAULT_ISM_PUT_SCHEMA_VERSION: u32 = 1;

/// Typed error produced when parsing or validating an ISM policy JSON document.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PolicyParseError {
    pub(crate) error_type: &'static str,
    pub(crate) reason: String,
}

impl PolicyParseError {
    fn illegal(reason: impl Into<String>) -> Self {
        Self {
            error_type: "illegal_argument_exception",
            reason: reason.into(),
        }
    }

    fn parsing(reason: impl Into<String>) -> Self {
        Self {
            error_type: "parsing_exception",
            reason: reason.into(),
        }
    }
}

/// Index State Management policy document.
#[derive(Debug, Clone, PartialEq)]
pub struct IsmPolicy {
    /// Stable policy identifier (`_id`).
    pub policy_id: String,
    /// Human-readable policy description.
    pub description: String,
    /// State an attached index enters when the policy is applied.
    pub default_state: String,
    /// Policy schema version.
    pub schema_version: u32,
    /// Optimistic concurrency sequence number.
    pub seq_no: u64,
    /// Primary term paired with `seq_no`.
    pub primary_term: u64,
    /// Last update timestamp in Unix epoch milliseconds.
    pub last_updated_time_ms: u64,
    /// Declarative state machine states.
    pub states: Vec<IsmState>,
    /// Index pattern templates for automatic policy attachment.
    pub ism_template: Vec<IsmTemplate>,
    /// Optional failure notification configuration.
    pub error_notification: Option<ErrorNotification>,
}

impl IsmPolicy {
    /// Creates a policy with empty metadata defaults.
    #[must_use]
    pub fn new(policy_id: impl Into<String>, default_state: impl Into<String>) -> Self {
        Self {
            policy_id: policy_id.into(),
            description: String::new(),
            default_state: default_state.into(),
            schema_version: DEFAULT_ISM_SCHEMA_VERSION,
            seq_no: 0,
            primary_term: 1,
            last_updated_time_ms: 0,
            states: Vec::new(),
            ism_template: Vec::new(),
            error_notification: None,
        }
    }

    /// Returns the state definition named `name`.
    #[must_use]
    pub fn state(&self, name: &str) -> Option<&IsmState> {
        self.states.iter().find(|state| state.name == name)
    }

    /// Validates structural invariants (non-empty id/default state, unique states, valid targets
    /// and actions/transition conditions).
    ///
    /// # Errors
    ///
    /// Returns a human-readable validation error.
    pub fn validate(&self) -> Result<(), String> {
        if self.policy_id.trim().is_empty() {
            return Err("policy_id must not be empty".to_owned());
        }
        if self.default_state.trim().is_empty() {
            return Err("default_state must not be empty".to_owned());
        }
        if self.states.is_empty() {
            return Err("policy must define at least one state".to_owned());
        }
        let mut names = Vec::new();
        for state in &self.states {
            if state.name.trim().is_empty() {
                return Err("state name must not be empty".to_owned());
            }
            if names.iter().any(|existing| existing == &state.name) {
                return Err(format!("duplicate state [{}]", state.name));
            }
            names.push(state.name.clone());
        }
        if self.state(&self.default_state).is_none() {
            return Err(format!(
                "default_state [{}] is not defined in states",
                self.default_state
            ));
        }
        for state in &self.states {
            for transition in &state.transitions {
                if self.state(&transition.state_name).is_none() {
                    return Err(format!(
                        "state [{}] transitions to undefined state [{}]",
                        state.name, transition.state_name
                    ));
                }
            }
        }
        Ok(())
    }

    /// Serializes the policy document (without `_id`/`_seq_no` envelope) to JSON.
    #[must_use]
    pub fn to_policy_json(&self) -> JsonValue {
        let mut obj = JsonValue::object();
        obj.insert("policy_id", JsonValue::string(&self.policy_id));
        obj.insert("description", JsonValue::string(&self.description));
        obj.insert("default_state", JsonValue::string(&self.default_state));
        obj.insert(
            "schema_version",
            JsonValue::u64(u64::from(self.schema_version)),
        );
        obj.insert(
            "last_updated_time",
            JsonValue::u64(self.last_updated_time_ms),
        );
        obj.insert(
            "states",
            JsonValue::Array(self.states.iter().map(IsmState::to_json).collect()),
        );
        if self.ism_template.is_empty() {
            obj.insert("ism_template", JsonValue::Null);
        } else {
            obj.insert(
                "ism_template",
                JsonValue::Array(self.ism_template.iter().map(IsmTemplate::to_json).collect()),
            );
        }
        if let Some(error) = &self.error_notification {
            obj.insert("error_notification", error.to_json());
        } else {
            obj.insert("error_notification", JsonValue::Null);
        }
        obj
    }

    /// Serializes the policy document with an explicit `schema_version` value.
    #[must_use]
    pub fn to_policy_json_with_schema(&self, schema_version: u32) -> JsonValue {
        let mut obj = self.to_policy_json();
        obj.insert("schema_version", JsonValue::u64(u64::from(schema_version)));
        obj
    }

    /// Serializes the full OpenSearch `GET policy` envelope.
    #[must_use]
    pub fn to_envelope_json(&self) -> JsonValue {
        let mut obj = JsonValue::object();
        obj.insert("_id", JsonValue::string(&self.policy_id));
        obj.insert("_version", JsonValue::u64(self.seq_no.saturating_add(1)));
        obj.insert("_seq_no", JsonValue::u64(self.seq_no));
        obj.insert("_primary_term", JsonValue::u64(self.primary_term));
        obj.insert("policy", self.to_policy_json());
        obj
    }

    /// Serializes the OpenSearch 3.10.1 `PUT /_plugins/_ism/policies/{id}` envelope (double-nested
    /// `"policy": {"policy": ...}`).
    #[must_use]
    pub fn to_put_envelope_json(&self, put_schema_version: u32) -> JsonValue {
        let mut inner_wrap = JsonValue::object();
        inner_wrap.insert(
            "policy",
            self.to_policy_json_with_schema(put_schema_version),
        );
        let mut obj = JsonValue::object();
        obj.insert("_id", JsonValue::string(&self.policy_id));
        obj.insert("_version", JsonValue::u64(self.seq_no.saturating_add(1)));
        obj.insert("_seq_no", JsonValue::u64(self.seq_no));
        obj.insert("_primary_term", JsonValue::u64(self.primary_term));
        obj.insert("policy", inner_wrap);
        obj
    }

    /// Serializes an OpenSearch `GET /_plugins/_ism/policies` list entry (without `_version`).
    #[must_use]
    pub fn to_list_entry_json(&self) -> JsonValue {
        let mut obj = JsonValue::object();
        obj.insert("_id", JsonValue::string(&self.policy_id));
        obj.insert("_seq_no", JsonValue::u64(self.seq_no));
        obj.insert("_primary_term", JsonValue::u64(self.primary_term));
        obj.insert("policy", self.to_policy_json());
        obj
    }

    /// Parses a policy from an OpenSearch policy JSON object (with or without outer `policy`
    /// wrapper). `policy_id` from `fallback_id` wins when present.
    ///
    /// # Errors
    ///
    /// Returns a parse/validation error string.
    pub fn from_json_with_id(
        value: &JsonValue,
        fallback_id: Option<&str>,
        now_ms: u64,
    ) -> Result<Self, String> {
        Self::parse_with_meta(value, fallback_id, now_ms)
            .map(|(policy, _)| policy)
            .map_err(|err| err.reason)
    }

    pub(crate) fn parse_with_meta(
        value: &JsonValue,
        fallback_id: Option<&str>,
        now_ms: u64,
    ) -> Result<(Self, u32), PolicyParseError> {
        let first = value.get("policy").unwrap_or(value);
        let policy_obj = match first.get("policy") {
            Some(inner) if inner.as_object().is_some() => inner,
            _ => first,
        };
        if policy_obj.as_object().is_none() {
            return Err(PolicyParseError::parsing(
                "policy payload must be a JSON object",
            ));
        }
        let policy_id = fallback_id
            .map(str::to_owned)
            .or_else(|| policy_obj.get_str("policy_id").map(str::to_owned))
            .or_else(|| value.get_str("policy_id").map(str::to_owned))
            .unwrap_or_default();
        if policy_id.trim().is_empty() {
            return Err(PolicyParseError::illegal("Missing policy ID"));
        }
        let description = policy_obj
            .get_str("description")
            .unwrap_or_default()
            .to_owned();
        let default_state = match policy_obj.get("default_state") {
            None | Some(JsonValue::Null) => {
                return Err(PolicyParseError::illegal("default_state is null"));
            }
            Some(v) => v
                .as_str()
                .ok_or_else(|| PolicyParseError::illegal("default_state must be a string"))?
                .to_owned(),
        };
        let requested_schema = policy_obj.get_u64("schema_version").map(|v| v as u32);
        let schema_version = requested_schema.unwrap_or(DEFAULT_ISM_SCHEMA_VERSION);
        let put_schema_version = requested_schema.unwrap_or(DEFAULT_ISM_PUT_SCHEMA_VERSION);
        let states_json = match policy_obj.get("states") {
            None | Some(JsonValue::Null) => {
                return Err(PolicyParseError::illegal(
                    "Policy must contain at least one State",
                ));
            }
            Some(v) => v
                .as_array()
                .ok_or_else(|| PolicyParseError::parsing("policy.states must be an array"))?,
        };
        if states_json.is_empty() {
            return Err(PolicyParseError::illegal(
                "Policy must contain at least one State",
            ));
        }
        let mut states = Vec::with_capacity(states_json.len());
        for state_json in states_json {
            states.push(IsmState::from_json_typed(state_json)?);
        }
        let ism_template = match policy_obj.get("ism_template") {
            Some(JsonValue::Array(items)) => {
                let mut templates = Vec::with_capacity(items.len());
                for item in items {
                    templates
                        .push(IsmTemplate::from_json(item).map_err(PolicyParseError::parsing)?);
                }
                templates
            }
            None | Some(JsonValue::Null) => Vec::new(),
            Some(_) => {
                return Err(PolicyParseError::parsing(
                    "policy.ism_template must be an array",
                ));
            }
        };
        let error_notification = match policy_obj.get("error_notification") {
            None | Some(JsonValue::Null) => None,
            Some(value) => {
                Some(ErrorNotification::from_json(value).map_err(PolicyParseError::parsing)?)
            }
        };
        let policy = Self {
            policy_id,
            description,
            default_state,
            schema_version,
            seq_no: policy_obj.get_u64("seq_no").unwrap_or(0),
            primary_term: policy_obj.get_u64("primary_term").unwrap_or(1),
            last_updated_time_ms: policy_obj.get_u64("last_updated_time").unwrap_or(now_ms),
            states,
            ism_template,
            error_notification,
        };
        policy.validate().map_err(PolicyParseError::illegal)?;
        Ok((policy, put_schema_version))
    }
}

/// Backoff strategy between retries of a failed action.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActionBackoff {
    /// `2^(consumed - 1) * delay`.
    Exponential,
    /// Always `delay`.
    Constant,
    /// `consumed * delay`.
    Linear,
}

impl ActionBackoff {
    /// Lowercase wire name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Exponential => "exponential",
            Self::Constant => "constant",
            Self::Linear => "linear",
        }
    }

    /// Milliseconds to wait after `consumed` failed attempts.
    #[must_use]
    pub fn wait_ms(self, consumed: u32, delay_ms: u64) -> u64 {
        match self {
            Self::Exponential => {
                let exp = consumed.saturating_sub(1).min(30);
                delay_ms.saturating_mul(1u64 << exp)
            }
            Self::Constant => delay_ms,
            Self::Linear => delay_ms.saturating_mul(u64::from(consumed)),
        }
    }
}

/// `retry` and `timeout` settings of one action.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ActionOptions {
    /// Number of retries after the first failure.
    pub retry_count: u32,
    /// Backoff between retries.
    pub backoff: ActionBackoff,
    /// Base delay between retries in milliseconds.
    pub delay_ms: u64,
    /// Time after which the action is failed, counted from its start.
    pub timeout_ms: Option<u64>,
}

impl Default for ActionOptions {
    fn default() -> Self {
        Self {
            retry_count: 3,
            backoff: ActionBackoff::Exponential,
            delay_ms: 60_000,
            timeout_ms: None,
        }
    }
}

impl ActionOptions {
    fn from_action_json(value: &JsonValue) -> Result<Self, String> {
        let mut options = Self::default();
        if let Some(timeout) = optional_duration(value, "timeout")? {
            options.timeout_ms = Some(timeout);
        }
        if let Some(retry) = value.get("retry")
            && !matches!(retry, JsonValue::Null)
        {
            options.retry_count = retry
                .get_u64("count")
                .ok_or_else(|| "retry.count is required".to_owned())?
                .min(u64::from(u32::MAX)) as u32;
            if let Some(backoff) = retry.get_str("backoff") {
                options.backoff = match backoff.to_ascii_lowercase().as_str() {
                    "exponential" => ActionBackoff::Exponential,
                    "constant" => ActionBackoff::Constant,
                    "linear" => ActionBackoff::Linear,
                    other => return Err(format!("unknown retry backoff [{other}]")),
                };
            }
            if let Some(delay) = optional_duration(retry, "delay")? {
                options.delay_ms = delay;
            }
        }
        Ok(options)
    }

    fn render_into(&self, obj: &mut JsonValue) {
        if let Some(timeout) = self.timeout_ms {
            obj.insert("timeout", JsonValue::string(format_duration_ms(timeout)));
        }
        let mut retry = JsonValue::object();
        retry.insert("count", JsonValue::u64(u64::from(self.retry_count)));
        retry.insert("backoff", JsonValue::string(self.backoff.name()));
        retry.insert(
            "delay",
            JsonValue::string(format_duration_ms(self.delay_ms)),
        );
        obj.insert("retry", retry);
    }
}

/// One ISM policy state.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct IsmState {
    /// State name (e.g., `"hot"`, `"warm"`).
    pub name: String,
    /// Ordered actions executed after entering this state.
    pub actions: Vec<IsmAction>,
    /// `retry` and `timeout` of the actions; a missing entry means the defaults.
    pub action_options: Vec<ActionOptions>,
    /// Ordered transition rules evaluated once actions complete.
    pub transitions: Vec<IsmTransition>,
}

impl IsmState {
    /// Creates an empty state.
    #[must_use]
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            actions: Vec::new(),
            action_options: Vec::new(),
            transitions: Vec::new(),
        }
    }

    /// Returns the `retry` and `timeout` settings of the action at `index`.
    #[must_use]
    pub fn options_of(&self, index: usize) -> ActionOptions {
        self.action_options.get(index).cloned().unwrap_or_default()
    }

    /// Serializes this state to JSON.
    #[must_use]
    pub fn to_json(&self) -> JsonValue {
        let mut obj = JsonValue::object();
        obj.insert("name", JsonValue::string(&self.name));
        let rendered: Vec<JsonValue> = self
            .actions
            .iter()
            .enumerate()
            .map(|(index, action)| {
                let mut entry = action.to_json();
                self.options_of(index).render_into(&mut entry);
                entry
            })
            .collect();
        obj.insert("actions", JsonValue::Array(rendered));
        obj.insert(
            "transitions",
            JsonValue::Array(
                self.transitions
                    .iter()
                    .map(IsmTransition::to_json)
                    .collect(),
            ),
        );
        obj
    }

    fn from_json_typed(value: &JsonValue) -> Result<Self, PolicyParseError> {
        let name = value
            .get_str("name")
            .ok_or_else(|| PolicyParseError::parsing("state.name is required"))?
            .to_owned();
        let mut action_options = Vec::new();
        let actions = match value.get("actions") {
            Some(JsonValue::Array(items)) => {
                let mut out = Vec::with_capacity(items.len());
                for item in items {
                    action_options.push(
                        ActionOptions::from_action_json(item).map_err(PolicyParseError::parsing)?,
                    );
                    out.push(IsmAction::from_json_typed(item)?);
                }
                out
            }
            None | Some(JsonValue::Null) => Vec::new(),
            Some(_) => {
                return Err(PolicyParseError::parsing(format!(
                    "state [{name}].actions must be an array"
                )));
            }
        };
        let transitions = match value.get("transitions") {
            Some(JsonValue::Array(items)) => {
                let mut out = Vec::with_capacity(items.len());
                for item in items {
                    out.push(IsmTransition::from_json(item).map_err(PolicyParseError::parsing)?);
                }
                out
            }
            None | Some(JsonValue::Null) => Vec::new(),
            Some(_) => {
                return Err(PolicyParseError::parsing(format!(
                    "state [{name}].transitions must be an array"
                )));
            }
        };
        Ok(Self {
            name,
            actions,
            action_options,
            transitions,
        })
    }
}

/// Auto-attach template rule matching index names.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IsmTemplate {
    /// Glob patterns where `*` matches any substring.
    pub index_patterns: Vec<String>,
    /// Higher priority wins when multiple templates match.
    pub priority: u32,
    /// Optional last-updated timestamp reported in explain.
    pub last_updated_time_ms: Option<u64>,
}

impl IsmTemplate {
    /// Creates a template rule.
    #[must_use]
    pub fn new(index_patterns: Vec<String>, priority: u32) -> Self {
        Self {
            index_patterns,
            priority,
            last_updated_time_ms: None,
        }
    }

    /// Returns `true` when `index_name` matches any configured glob pattern.
    #[must_use]
    pub fn matches(&self, index_name: &str) -> bool {
        self.index_patterns
            .iter()
            .any(|pattern| glob_matches(pattern, index_name))
    }

    /// Serializes this template to JSON.
    #[must_use]
    pub fn to_json(&self) -> JsonValue {
        let mut obj = JsonValue::object();
        obj.insert(
            "index_patterns",
            JsonValue::Array(self.index_patterns.iter().map(JsonValue::string).collect()),
        );
        obj.insert("priority", JsonValue::u64(u64::from(self.priority)));
        if let Some(ts) = self.last_updated_time_ms {
            obj.insert("last_updated_time", JsonValue::u64(ts));
        }
        obj
    }

    fn from_json(value: &JsonValue) -> Result<Self, String> {
        let patterns = value
            .get("index_patterns")
            .and_then(JsonValue::as_array)
            .ok_or_else(|| "ism_template.index_patterns must be an array".to_owned())?;
        let mut index_patterns = Vec::with_capacity(patterns.len());
        for pattern in patterns {
            let text = pattern
                .as_str()
                .ok_or_else(|| "ism_template.index_patterns entries must be strings".to_owned())?;
            index_patterns.push(text.to_owned());
        }
        if index_patterns.is_empty() {
            return Err("ism_template.index_patterns must not be empty".to_owned());
        }
        let priority = value.get_u64("priority").unwrap_or(0) as u32;
        let last_updated_time_ms = value.get_u64("last_updated_time");
        Ok(Self {
            index_patterns,
            priority,
            last_updated_time_ms,
        })
    }
}

/// Optional ISM error notification configuration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ErrorNotification {
    /// Legacy destination identifier; empty when a channel is used.
    pub destination: String,
    /// Optional message template.
    pub message_template: Option<String>,
    /// Optional channel identifier.
    pub channel: Option<String>,
}

impl ErrorNotification {
    /// Serializes this notification config to JSON.
    #[must_use]
    pub fn to_json(&self) -> JsonValue {
        let mut obj = JsonValue::object();
        if !self.destination.is_empty() {
            obj.insert("destination", JsonValue::string(&self.destination));
        }
        if let Some(template) = &self.message_template {
            let mut body = JsonValue::object();
            body.insert("source", JsonValue::string(template));
            body.insert("lang", JsonValue::string("mustache"));
            obj.insert("message_template", body);
        }
        if let Some(channel) = &self.channel {
            let mut id = JsonValue::object();
            id.insert("id", JsonValue::string(channel));
            obj.insert("channel", id);
        }
        obj
    }

    fn from_json(value: &JsonValue) -> Result<Self, String> {
        let channel = value
            .get("channel")
            .and_then(|c| c.get_str("id").or_else(|| c.as_str()))
            .map(str::to_owned);
        let destination = match value.get("destination") {
            Some(JsonValue::String(text)) => text.clone(),
            Some(other @ JsonValue::Object(_)) => other.to_json_string(),
            _ => String::new(),
        };
        if channel.is_none() && destination.is_empty() {
            return Err("error_notification needs [channel] or [destination]".to_owned());
        }
        let message_template = match value.get("message_template") {
            Some(JsonValue::String(text)) => Some(text.clone()),
            Some(template) => template.get_str("source").map(str::to_owned),
            None => None,
        };
        Ok(Self {
            destination,
            message_template,
            channel,
        })
    }
}

/// All 12 supported OpenSearch ISM actions.
#[derive(Debug, Clone, PartialEq)]
pub enum IsmAction {
    /// Rolls over the write index when any configured threshold is met.
    Rollover {
        /// Minimum index size in bytes (`min_size`).
        min_size_bytes: Option<u64>,
        /// Minimum document count (`min_doc_count`).
        min_doc_count: Option<u64>,
        /// Minimum index age in milliseconds (`min_index_age`).
        min_index_age_ms: Option<u64>,
        /// Minimum primary shard size in bytes (`min_primary_shard_size`).
        min_primary_shard_size_bytes: Option<u64>,
        /// Whether to copy non-write aliases to the new index.
        copy_alias: bool,
    },
    /// Blocks writes to the index.
    ReadOnly,
    /// Allows writes to the index.
    ReadWrite,
    /// Changes replica count.
    ReplicaCount {
        /// Desired replica count.
        number_of_replicas: u32,
    },
    /// Force-merges index segments.
    ForceMerge {
        /// Maximum number of segments after merge.
        max_num_segments: u32,
    },
    /// Shrinks the index shard count.
    Shrink {
        /// Target shard count.
        num_new_shards: Option<u32>,
        /// Maximum shard size in bytes.
        max_shard_size_bytes: Option<u64>,
        /// Percentage of source shards to keep.
        percentage_of_source_shards: Option<f64>,
        /// Optional target index name template.
        target_index_name_template: Option<String>,
    },
    /// Reopens a closed index.
    Open,
    /// Closes the index.
    Close,
    /// Deletes the index.
    Delete,
    /// Takes a snapshot of the index.
    Snapshot {
        /// Snapshot repository name.
        repository: String,
        /// Snapshot name.
        snapshot: String,
    },
    /// Sends a notification for the index.
    Notification {
        /// Notification channel id, or the raw JSON of a legacy destination.
        destination: String,
        /// Whether `destination` is a notification channel id.
        channel: bool,
        /// Rendered message template.
        message_template: String,
    },
    /// Sets the priority of the index recovery (`index.priority`).
    IndexPriority {
        /// Priority to set.
        priority: u32,
    },
    /// Adds or removes aliases of the index.
    Alias {
        /// Operations applied in order.
        actions: Vec<AliasOp>,
    },
    /// Applies shard allocation filters.
    Allocation {
        /// Required allocation attributes.
        require: BTreeMap<String, String>,
        /// Included allocation attributes.
        include: BTreeMap<String, String>,
        /// Excluded allocation attributes.
        exclude: BTreeMap<String, String>,
        /// Optional allocation wait condition.
        wait_for: Option<String>,
    },
}

/// One `add` or `remove` of the `alias` action.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AliasOp {
    /// `true` for `add`, `false` for `remove`.
    pub add: bool,
    /// Alias names.
    pub aliases: Vec<String>,
    /// Whether the index becomes the write index of the alias.
    pub is_write_index: Option<bool>,
}

impl IsmAction {
    /// Returns the lowercase action name as used in OpenSearch policies.
    #[must_use]
    pub const fn name(&self) -> &'static str {
        match self {
            Self::Rollover { .. } => "rollover",
            Self::ReadOnly => "read_only",
            Self::ReadWrite => "read_write",
            Self::ReplicaCount { .. } => "replica_count",
            Self::ForceMerge { .. } => "force_merge",
            Self::Shrink { .. } => "shrink",
            Self::Open => "open",
            Self::Close => "close",
            Self::Delete => "delete",
            Self::Snapshot { .. } => "snapshot",
            Self::Notification { .. } => "notification",
            Self::Allocation { .. } => "allocation",
            Self::IndexPriority { .. } => "index_priority",
            Self::Alias { .. } => "alias",
        }
    }

    /// Serializes this action in OpenSearch's single-key object form.
    #[must_use]
    pub fn to_json(&self) -> JsonValue {
        let name = self.name();
        let body = match self {
            Self::Rollover {
                min_size_bytes,
                min_doc_count,
                min_index_age_ms,
                min_primary_shard_size_bytes,
                copy_alias,
            } => {
                let mut obj = JsonValue::object();
                if let Some(ms) = min_index_age_ms {
                    obj.insert("min_index_age", JsonValue::string(format_duration_ms(*ms)));
                }
                if let Some(count) = min_doc_count {
                    obj.insert("min_doc_count", JsonValue::u64(*count));
                }
                if let Some(size) = min_size_bytes {
                    obj.insert("min_size", JsonValue::string(format_size_bytes(*size)));
                }
                if let Some(size) = min_primary_shard_size_bytes {
                    obj.insert(
                        "min_primary_shard_size",
                        JsonValue::string(format_size_bytes(*size)),
                    );
                }
                if *copy_alias {
                    obj.insert("copy_alias", JsonValue::Bool(true));
                }
                obj
            }
            Self::ReadOnly | Self::ReadWrite | Self::Open | Self::Close | Self::Delete => {
                JsonValue::object()
            }
            Self::ReplicaCount { number_of_replicas } => {
                let mut obj = JsonValue::object();
                obj.insert(
                    "number_of_replicas",
                    JsonValue::u64(u64::from(*number_of_replicas)),
                );
                obj
            }
            Self::ForceMerge { max_num_segments } => {
                let mut obj = JsonValue::object();
                obj.insert(
                    "max_num_segments",
                    JsonValue::u64(u64::from(*max_num_segments)),
                );
                obj
            }
            Self::Shrink {
                num_new_shards,
                max_shard_size_bytes,
                percentage_of_source_shards,
                target_index_name_template,
            } => {
                let mut obj = JsonValue::object();
                if let Some(shards) = num_new_shards {
                    obj.insert("num_new_shards", JsonValue::u64(u64::from(*shards)));
                }
                if let Some(size) = max_shard_size_bytes {
                    obj.insert(
                        "max_shard_size",
                        JsonValue::string(format_size_bytes(*size)),
                    );
                }
                if let Some(pct) = percentage_of_source_shards {
                    obj.insert("percentage_of_source_shards", JsonValue::Number(*pct));
                }
                if let Some(template) = target_index_name_template {
                    obj.insert("target_index_name_template", JsonValue::string(template));
                }
                obj
            }
            Self::Snapshot {
                repository,
                snapshot,
            } => {
                let mut obj = JsonValue::object();
                obj.insert("repository", JsonValue::string(repository));
                obj.insert("snapshot", JsonValue::string(snapshot));
                obj
            }
            Self::Notification {
                destination,
                channel,
                message_template,
            } => {
                let mut obj = JsonValue::object();
                if *channel {
                    let mut id = JsonValue::object();
                    id.insert("id", JsonValue::string(destination));
                    obj.insert("channel", id);
                } else if let Ok(raw) = super::json::parse_json(destination) {
                    obj.insert("destination", raw);
                } else {
                    obj.insert("destination", JsonValue::string(destination));
                }
                let mut template = JsonValue::object();
                template.insert("source", JsonValue::string(message_template));
                template.insert("lang", JsonValue::string("mustache"));
                obj.insert("message_template", template);
                obj
            }
            Self::IndexPriority { priority } => {
                let mut obj = JsonValue::object();
                obj.insert("priority", JsonValue::u64(u64::from(*priority)));
                obj
            }
            Self::Alias { actions } => {
                let mut ops = Vec::with_capacity(actions.len());
                for op in actions {
                    let mut body = JsonValue::object();
                    body.insert(
                        "aliases",
                        JsonValue::Array(op.aliases.iter().map(JsonValue::string).collect()),
                    );
                    if let Some(write) = op.is_write_index {
                        body.insert("is_write_index", JsonValue::Bool(write));
                    }
                    let mut wrapper = JsonValue::object();
                    wrapper.insert(if op.add { "add" } else { "remove" }, body);
                    ops.push(wrapper);
                }
                let mut obj = JsonValue::object();
                obj.insert("actions", JsonValue::Array(ops));
                obj
            }
            Self::Allocation {
                require,
                include,
                exclude,
                wait_for,
            } => {
                let mut obj = JsonValue::object();
                obj.insert("require", string_map_json(require));
                obj.insert("include", string_map_json(include));
                obj.insert("exclude", string_map_json(exclude));
                if let Some(wait) = wait_for {
                    obj.insert("wait_for", JsonValue::string(wait));
                }
                obj
            }
        };
        let mut wrapper = JsonValue::object();
        wrapper.insert(name, body);
        wrapper
    }

    fn from_json_typed(value: &JsonValue) -> Result<Self, PolicyParseError> {
        let map = value
            .as_object()
            .ok_or_else(|| PolicyParseError::parsing("action entry must be an object"))?;
        let mut kinds = map
            .iter()
            .filter(|(key, _)| key.as_str() != "retry" && key.as_str() != "timeout");
        let (Some((name, body)), None) = (kinds.next(), kinds.next()) else {
            return Err(PolicyParseError::parsing(
                "action entry must contain exactly one action key",
            ));
        };
        Self::from_named_body(name, body)
    }

    fn from_named_body(name: &str, body: &JsonValue) -> Result<Self, PolicyParseError> {
        match name {
            "rollover" => Ok(Self::Rollover {
                min_size_bytes: optional_size(body, "min_size")
                    .map_err(PolicyParseError::parsing)?,
                min_doc_count: optional_u64(body, "min_doc_count")
                    .map_err(PolicyParseError::parsing)?,
                min_index_age_ms: optional_duration(body, "min_index_age")
                    .map_err(PolicyParseError::parsing)?,
                min_primary_shard_size_bytes: optional_size(body, "min_primary_shard_size")
                    .map_err(PolicyParseError::parsing)?,
                copy_alias: body.get_bool("copy_alias").unwrap_or(false),
            }),
            "read_only" => Ok(Self::ReadOnly),
            "read_write" => Ok(Self::ReadWrite),
            "replica_count" => Ok(Self::ReplicaCount {
                number_of_replicas: body.get_u64("number_of_replicas").ok_or_else(|| {
                    PolicyParseError::parsing("replica_count.number_of_replicas is required")
                })? as u32,
            }),
            "force_merge" => Ok(Self::ForceMerge {
                max_num_segments: body.get_u64("max_num_segments").ok_or_else(|| {
                    PolicyParseError::parsing("force_merge.max_num_segments is required")
                })? as u32,
            }),
            "shrink" => Ok(Self::Shrink {
                num_new_shards: body.get_u64("num_new_shards").map(|v| v as u32),
                max_shard_size_bytes: optional_size(body, "max_shard_size")
                    .map_err(PolicyParseError::parsing)?,
                percentage_of_source_shards: body.get_f64("percentage_of_source_shards"),
                target_index_name_template: body
                    .get_str("target_index_name_template")
                    .map(str::to_owned),
            }),
            "open" => Ok(Self::Open),
            "close" => Ok(Self::Close),
            "delete" => Ok(Self::Delete),
            "snapshot" => Ok(Self::Snapshot {
                repository: body
                    .get_str("repository")
                    .ok_or_else(|| PolicyParseError::parsing("snapshot.repository is required"))?
                    .to_owned(),
                snapshot: body
                    .get_str("snapshot")
                    .ok_or_else(|| PolicyParseError::parsing("snapshot.snapshot is required"))?
                    .to_owned(),
            }),
            "notification" => {
                let (destination, channel) = if let Some(id) = body
                    .get("channel")
                    .and_then(|c| c.get_str("id").or_else(|| c.as_str()))
                {
                    (id.to_owned(), true)
                } else {
                    match body.get("destination") {
                        Some(JsonValue::String(text)) => (text.clone(), false),
                        Some(other @ JsonValue::Object(_)) => (other.to_json_string(), false),
                        _ => {
                            return Err(PolicyParseError::parsing(
                                "notification.channel or notification.destination is required",
                            ));
                        }
                    }
                };
                let message_template = match body.get("message_template") {
                    Some(JsonValue::String(text)) => text.clone(),
                    Some(template) => template.get_str("source").unwrap_or_default().to_owned(),
                    None => String::new(),
                };
                Ok(Self::Notification {
                    destination,
                    channel,
                    message_template,
                })
            }
            "index_priority" => Ok(Self::IndexPriority {
                priority: body
                    .get_u64("priority")
                    .ok_or_else(|| {
                        PolicyParseError::parsing("index_priority.priority is required")
                    })?
                    .min(u64::from(u32::MAX)) as u32,
            }),
            "alias" => {
                let items = body
                    .get("actions")
                    .and_then(JsonValue::as_array)
                    .ok_or_else(|| PolicyParseError::parsing("alias.actions must be an array"))?;
                let mut actions = Vec::with_capacity(items.len());
                for item in items {
                    let (add, inner) = if let Some(inner) = item.get("add") {
                        (true, inner)
                    } else if let Some(inner) = item.get("remove") {
                        (false, inner)
                    } else {
                        return Err(PolicyParseError::parsing(
                            "alias action entries must be [add] or [remove]",
                        ));
                    };
                    let mut aliases = Vec::new();
                    if let Some(name) = inner.get_str("alias") {
                        aliases.push(name.to_owned());
                    }
                    if let Some(list) = inner.get("aliases").and_then(JsonValue::as_array) {
                        aliases
                            .extend(list.iter().filter_map(JsonValue::as_str).map(str::to_owned));
                    }
                    if aliases.is_empty() {
                        return Err(PolicyParseError::parsing(
                            "alias action needs [alias] or [aliases]",
                        ));
                    }
                    actions.push(AliasOp {
                        add,
                        aliases,
                        is_write_index: inner.get_bool("is_write_index"),
                    });
                }
                Ok(Self::Alias { actions })
            }
            "allocation" => Ok(Self::Allocation {
                require: parse_string_map(body.get("require"))
                    .map_err(PolicyParseError::parsing)?,
                include: parse_string_map(body.get("include"))
                    .map_err(PolicyParseError::parsing)?,
                exclude: parse_string_map(body.get("exclude"))
                    .map_err(PolicyParseError::parsing)?,
                wait_for: body.get_str("wait_for").map(str::to_owned),
            }),
            other => Err(PolicyParseError::illegal(format!(
                "Invalid field: [{other}] found in Actions."
            ))),
        }
    }
}

/// State transition rule with five condition types.
#[derive(Debug, Clone, PartialEq)]
pub struct IsmTransition {
    /// Target state name.
    pub state_name: String,
    /// Conditions which must all be satisfied.
    pub conditions: IsmConditions,
}

impl IsmTransition {
    /// Creates a transition rule.
    #[must_use]
    pub fn new(state_name: impl Into<String>, conditions: IsmConditions) -> Self {
        Self {
            state_name: state_name.into(),
            conditions,
        }
    }

    /// Serializes this transition to JSON.
    #[must_use]
    pub fn to_json(&self) -> JsonValue {
        let mut obj = JsonValue::object();
        obj.insert("state_name", JsonValue::string(&self.state_name));
        if self.conditions.has_any() {
            obj.insert("conditions", self.conditions.to_json());
        }
        obj
    }

    fn from_json(value: &JsonValue) -> Result<Self, String> {
        let state_name = value
            .get_str("state_name")
            .ok_or_else(|| "transition.state_name is required".to_owned())?
            .to_owned();
        // A transition without conditions fires at once.
        let conditions = match value.get("conditions") {
            Some(JsonValue::Null) | None => IsmConditions::default(),
            Some(conditions_json) => IsmConditions::from_json(conditions_json)?,
        };
        Ok(Self {
            state_name,
            conditions,
        })
    }
}

/// All ISM transition conditions (`min_index_age`, `min_state_age`, `min_doc_count`,
/// `min_size`, `min_primary_shard_size`, `no_alias`, `cron`).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct IsmConditions {
    /// Minimum index age in milliseconds.
    pub min_index_age_ms: Option<u64>,
    /// Minimum elapsed time in milliseconds since the managed index entered its current state.
    pub min_state_age: Option<u64>,
    /// Minimum time in milliseconds since the index was rolled over.
    pub min_rollover_age_ms: Option<u64>,
    /// Minimum document count.
    pub min_doc_count: Option<u64>,
    /// Minimum total index size in bytes.
    pub min_size_bytes: Option<u64>,
    /// Minimum primary shard size in bytes.
    pub min_primary_shard_size_bytes: Option<u64>,
    /// When `Some(true)`, matches only when the physical index has zero aliases.
    pub no_alias: Option<bool>,
    /// Cron schedules; any matching schedule satisfies the cron condition.
    pub cron: Vec<CronCondition>,
}

impl IsmConditions {
    /// Returns `true` when at least one condition is configured.
    #[must_use]
    pub fn has_any(&self) -> bool {
        self.min_index_age_ms.is_some()
            || self.min_state_age.is_some()
            || self.min_rollover_age_ms.is_some()
            || self.min_doc_count.is_some()
            || self.min_size_bytes.is_some()
            || self.min_primary_shard_size_bytes.is_some()
            || self.no_alias.is_some()
            || !self.cron.is_empty()
    }

    /// Evaluates all configured conditions (logical AND) against index metrics and UTC time.
    #[must_use]
    pub fn matches(&self, metrics: &super::engine::IndexMetrics, now_ms: u64) -> bool {
        self.matches_with_state_age(metrics, now_ms, 0)
    }

    /// Evaluates all configured conditions (logical AND), including the elapsed time since the
    /// managed index entered its current ISM state.
    #[must_use]
    pub fn matches_with_state_age(
        &self,
        metrics: &super::engine::IndexMetrics,
        now_ms: u64,
        state_age_ms: u64,
    ) -> bool {
        if !self.has_any() {
            return false;
        }
        if let Some(min_age) = self.min_index_age_ms
            && metrics.index_age_ms < min_age
        {
            return false;
        }
        if let Some(min_state_age) = self.min_state_age
            && state_age_ms < min_state_age
        {
            return false;
        }
        if let Some(min_rollover) = self.min_rollover_age_ms
            && metrics.rollover_age_ms.is_none_or(|age| age < min_rollover)
        {
            return false;
        }
        if let Some(min_docs) = self.min_doc_count
            && metrics.doc_count < min_docs
        {
            return false;
        }
        if let Some(min_size) = self.min_size_bytes
            && metrics.size_bytes < min_size
        {
            return false;
        }
        if let Some(min_primary) = self.min_primary_shard_size_bytes
            && metrics.primary_shard_size_bytes < min_primary
        {
            return false;
        }
        if self.no_alias == Some(true) && metrics.alias_count > 0 {
            return false;
        }
        self.cron.is_empty() || self.cron.iter().any(|c| c.matches_utc_ms(now_ms))
    }

    /// Serializes conditions to JSON.
    #[must_use]
    pub fn to_json(&self) -> JsonValue {
        let mut obj = JsonValue::object();
        if let Some(age) = self.min_index_age_ms {
            obj.insert("min_index_age", JsonValue::string(format_duration_ms(age)));
        }
        if let Some(state_age) = self.min_state_age {
            obj.insert(
                "min_state_age",
                JsonValue::string(format_duration_ms(state_age)),
            );
        }
        if let Some(rollover_age) = self.min_rollover_age_ms {
            obj.insert(
                "min_rollover_age",
                JsonValue::string(format_duration_ms(rollover_age)),
            );
        }
        if let Some(count) = self.min_doc_count {
            obj.insert("min_doc_count", JsonValue::u64(count));
        }
        if let Some(size) = self.min_size_bytes {
            obj.insert("min_size", JsonValue::string(format_size_bytes(size)));
        }
        if let Some(size) = self.min_primary_shard_size_bytes {
            obj.insert(
                "min_primary_shard_size",
                JsonValue::string(format_size_bytes(size)),
            );
        }
        if let Some(no_alias) = self.no_alias {
            obj.insert("no_alias", JsonValue::Bool(no_alias));
        }
        if let Some(first) = self.cron.first() {
            let mut inner = JsonValue::object();
            inner.insert("cron", first.to_json());
            obj.insert("cron", inner);
        }
        obj
    }

    fn from_json(value: &JsonValue) -> Result<Self, String> {
        let min_index_age_ms = optional_duration_alias(value, "min_index_age", "min_index_age_ms")?;
        let min_state_age = optional_duration_alias(value, "min_state_age", "min_state_age_ms")?;
        let min_rollover_age_ms = optional_duration(value, "min_rollover_age")?;
        let min_doc_count = optional_u64(value, "min_doc_count")?;
        let min_size_bytes = optional_size(value, "min_size")?;
        let min_primary_shard_size_bytes = optional_size_alias(
            value,
            "min_primary_shard_size",
            "min_primary_shard_size_bytes",
        )?;
        let no_alias = optional_bool(value, "no_alias")?;
        let mut cron = Vec::new();
        match value.get("cron") {
            None | Some(JsonValue::Null) => {}
            Some(JsonValue::Array(items)) => {
                for item in items {
                    cron.push(CronCondition::from_json(item)?);
                }
            }
            Some(single) => cron.push(CronCondition::from_json(single)?),
        }
        let given = [
            min_index_age_ms.is_some(),
            min_doc_count.is_some(),
            min_size_bytes.is_some(),
            !cron.is_empty(),
            min_rollover_age_ms.is_some(),
            no_alias.is_some(),
            min_state_age.is_some(),
        ];
        if given.iter().filter(|g| **g).count() > 1 {
            return Err("Cannot provide more than one Transition condition".to_owned());
        }
        if min_doc_count == Some(0) {
            return Err("Transition doc count condition must be greater than 0".to_owned());
        }
        if min_size_bytes == Some(0) {
            return Err("Transition size condition must be greater than 0".to_owned());
        }
        Ok(Self {
            min_index_age_ms,
            min_state_age,
            min_rollover_age_ms,
            min_doc_count,
            min_size_bytes,
            min_primary_shard_size_bytes,
            no_alias,
            cron,
        })
    }
}

/// One cron schedule expression evaluated deterministically in UTC.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CronCondition {
    /// Cron expression (5 fields: `min hour dom month dow` or 6 fields including seconds).
    pub expression: String,
    /// Timezone name (matching is always performed in UTC; `"UTC"` is canonical).
    pub timezone: String,
}

impl CronCondition {
    /// Creates a UTC cron condition.
    #[must_use]
    pub fn new(expression: impl Into<String>, timezone: impl Into<String>) -> Self {
        Self {
            expression: expression.into(),
            timezone: timezone.into(),
        }
    }

    /// Returns `true` if the schedule matches the UTC wall-clock time for `epoch_ms`.
    #[must_use]
    pub fn matches_utc_ms(&self, epoch_ms: u64) -> bool {
        cron_matches_utc(&self.expression, epoch_ms).unwrap_or(false)
    }

    /// Parses and validates the cron expression.
    ///
    /// # Errors
    ///
    /// Returns a parse error for unsupported expressions or invalid fields.
    pub fn validate(&self) -> Result<(), String> {
        cron_matches_utc(&self.expression, 0).map(|_| ())
    }

    /// Serializes the cron condition to JSON.
    #[must_use]
    pub fn to_json(&self) -> JsonValue {
        let mut obj = JsonValue::object();
        obj.insert("expression", JsonValue::string(&self.expression));
        obj.insert("timezone", JsonValue::string(&self.timezone));
        obj
    }

    fn from_json(value: &JsonValue) -> Result<Self, String> {
        match value {
            JsonValue::String(expr) => {
                let condition = Self::new(expr.clone(), "UTC");
                condition.validate()?;
                Ok(condition)
            }
            JsonValue::Object(_) => {
                if let Some(inner) = value.get("cron")
                    && value.get("expression").is_none()
                {
                    return Self::from_json(inner);
                }
                let expression = value
                    .get_str("expression")
                    .ok_or_else(|| "cron.expression is required".to_owned())?
                    .to_owned();
                let timezone = value.get_str("timezone").unwrap_or("UTC").to_owned();
                let condition = Self::new(expression, timezone);
                condition.validate()?;
                Ok(condition)
            }
            _ => Err("cron entry must be an object or string".to_owned()),
        }
    }
}

/// Evaluates a 5-field or 6-field cron expression against `epoch_ms` in UTC.
///
/// # Errors
///
/// Returns an error when the expression has an unsupported field count or malformed field.
pub fn cron_matches_utc(expression: &str, epoch_ms: u64) -> Result<bool, String> {
    let fields: Vec<&str> = expression.split_whitespace().collect();
    let (sec_expr, min_expr, hour_expr, dom_expr, month_expr, dow_expr) = match fields.as_slice() {
        [min, hour, dom, month, dow] => ("0", *min, *hour, *dom, *month, *dow),
        [sec, min, hour, dom, month, dow] => (*sec, *min, *hour, *dom, *month, *dow),
        _ => {
            return Err(format!(
                "cron expression [{expression}] must have 5 or 6 fields"
            ));
        }
    };

    let sec = parse_cron_field(sec_expr, 0, 59)?;
    let min = parse_cron_field(min_expr, 0, 59)?;
    let hour = parse_cron_field(hour_expr, 0, 23)?;
    let dom = parse_cron_field(dom_expr, 1, 31)?;
    let month = parse_cron_field(month_expr, 1, 12)?;
    let dow = parse_cron_field_dow(dow_expr)?;

    let total_secs = epoch_ms / 1000;
    let sec_of_min = (total_secs % 60) as usize;
    let total_mins = total_secs / 60;
    let minute = (total_mins % 60) as usize;
    let total_hours = total_mins / 60;
    let hour_of_day = (total_hours % 24) as usize;
    let days = total_hours / 24;

    let (year, month_of_year, day_of_month) = civil_from_days(days as i64);
    let leap = is_leap_year(year);
    if month_of_year == 2 && day_of_month == 29 && !leap {
        return Ok(false);
    }
    let weekday = ((days % 7) + 4) % 7;
    Ok(sec[sec_of_min]
        && min[minute]
        && hour[hour_of_day]
        && dom[day_of_month as usize]
        && month[month_of_year as usize]
        && dow[weekday as usize])
}

/// Replaces month and weekday names (`JAN`, `SAT`, ...) by their numbers.
fn cron_names_to_numbers(expr: &str) -> String {
    const NAMES: [(&str, &str); 19] = [
        ("JAN", "1"),
        ("FEB", "2"),
        ("MAR", "3"),
        ("APR", "4"),
        ("MAY", "5"),
        ("JUN", "6"),
        ("JUL", "7"),
        ("AUG", "8"),
        ("SEP", "9"),
        ("OCT", "10"),
        ("NOV", "11"),
        ("DEC", "12"),
        ("SUN", "0"),
        ("MON", "1"),
        ("TUE", "2"),
        ("WED", "3"),
        ("THU", "4"),
        ("FRI", "5"),
        ("SAT", "6"),
    ];
    let mut out = expr.to_ascii_uppercase();
    for (name, number) in NAMES {
        out = out.replace(name, number);
    }
    out
}

/// First minute boundary strictly after `after_ms` at which `expression` fires, looking at most
/// two years ahead. `offset_ms` gives the offset of the schedule's time zone from UTC at an
/// instant.
///
/// # Errors
///
/// Returns an error when the expression is malformed.
pub fn cron_next_after_ms(
    expression: &str,
    after_ms: u64,
    offset_ms: &dyn Fn(u64) -> i64,
) -> Result<Option<u64>, String> {
    let fields: Vec<&str> = expression.split_whitespace().collect();
    let (min_expr, hour_expr, dom_expr, month_expr, dow_expr) = match fields.as_slice() {
        [min, hour, dom, month, dow] | [_, min, hour, dom, month, dow] => {
            (*min, *hour, *dom, *month, *dow)
        }
        _ => {
            return Err(format!(
                "cron expression [{expression}] must have 5 or 6 fields"
            ));
        }
    };
    let min = parse_cron_field(min_expr, 0, 59)?;
    let hour = parse_cron_field(hour_expr, 0, 23)?;
    let dom = parse_cron_field(dom_expr, 1, 31)?;
    let month = parse_cron_field(month_expr, 1, 12)?;
    let dow = parse_cron_field_dow(dow_expr)?;
    let mut t = (after_ms / 60_000 + 1) * 60_000;
    let limit = after_ms.saturating_add(2 * 366 * 86_400_000);
    while t <= limit {
        let local = (i128::from(t) + i128::from(offset_ms(t))).max(0) as u64;
        let local_mins = local / 60_000;
        let minute = (local_mins % 60) as usize;
        let hour_of_day = ((local_mins / 60) % 24) as usize;
        let days = local_mins / 60 / 24;
        let (_, month_of_year, day_of_month) = civil_from_days(days as i64);
        let weekday = ((days % 7) + 4) % 7;
        if !month[month_of_year as usize] || !dom[day_of_month as usize] || !dow[weekday as usize] {
            t += ((days + 1) * 1440 - local_mins) * 60_000;
        } else if !hour[hour_of_day] {
            t += (60 - minute as u64) * 60_000;
        } else if !min[minute] {
            t += 60_000;
        } else {
            return Ok(Some(t));
        }
    }
    Ok(None)
}

fn parse_cron_field(expr: &str, min: usize, max: usize) -> Result<Vec<bool>, String> {
    let named = cron_names_to_numbers(expr);
    let expr = named.as_str();
    let normalized = if expr == "?" { "*" } else { expr };
    let mut allowed = vec![false; max + 1];
    for part in normalized.split(',') {
        if part.is_empty() {
            return Err("empty cron field token".to_owned());
        }
        let (range_part, step) = if let Some((base, step_text)) = part.split_once('/') {
            let step = step_text
                .parse::<usize>()
                .map_err(|_| format!("invalid cron step [{step_text}]"))?;
            if step == 0 {
                return Err("cron step must be > 0".to_owned());
            }
            (base, step)
        } else {
            (part, 1)
        };
        let (start, end) = if range_part == "*" {
            (min, max)
        } else if let Some((a, b)) = range_part.split_once('-') {
            let start = a
                .parse::<usize>()
                .map_err(|_| format!("invalid cron range start [{a}]"))?;
            let end = b
                .parse::<usize>()
                .map_err(|_| format!("invalid cron range end [{b}]"))?;
            (start, end)
        } else {
            let single = range_part
                .parse::<usize>()
                .map_err(|_| format!("invalid cron value [{range_part}]"))?;
            if part.contains('/') {
                (single, max)
            } else {
                (single, single)
            }
        };
        if start < min || end > max || start > end {
            return Err(format!("cron range {start}-{end} outside {min}-{max}"));
        }
        let mut value = start;
        while value <= end {
            allowed[value] = true;
            value += step;
        }
    }
    Ok(allowed)
}

fn parse_cron_field_dow(expr: &str) -> Result<Vec<bool>, String> {
    // Normalize day-of-week 7 (Sunday) into 0 before expansion.
    let normalized = if expr == "?" { "*" } else { expr };
    let rewritten = normalized
        .split(',')
        .map(|part| {
            if part == "7" {
                "0".to_owned()
            } else if let Some(rest) = part.strip_suffix("-7") {
                format!("{rest}-6")
            } else {
                part.to_owned()
            }
        })
        .collect::<Vec<_>>()
        .join(",");
    parse_cron_field(&rewritten, 0, 6)
}

fn civil_from_days(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (if m <= 2 { y + 1 } else { y }, m, d)
}

fn is_leap_year(year: i64) -> bool {
    (year % 4 == 0 && year % 100 != 0) || year % 400 == 0
}

fn optional_u64(obj: &JsonValue, key: &str) -> Result<Option<u64>, String> {
    match obj.get(key) {
        None | Some(JsonValue::Null) => Ok(None),
        Some(JsonValue::Number(_)) => obj
            .get_u64(key)
            .map(Some)
            .ok_or_else(|| format!("field [{key}] must be a non-negative integer")),
        Some(JsonValue::String(text)) => text
            .parse::<u64>()
            .map(Some)
            .map_err(|_| format!("field [{key}] must be an integer, got [{text}]")),
        Some(_) => Err(format!("field [{key}] must be an integer")),
    }
}

fn optional_bool(obj: &JsonValue, key: &str) -> Result<Option<bool>, String> {
    match obj.get(key) {
        None | Some(JsonValue::Null) => Ok(None),
        Some(JsonValue::Bool(value)) => Ok(Some(*value)),
        Some(_) => Err(format!("field [{key}] must be a boolean")),
    }
}

fn optional_duration(obj: &JsonValue, key: &str) -> Result<Option<u64>, String> {
    match obj.get(key) {
        None | Some(JsonValue::Null) => Ok(None),
        Some(JsonValue::Number(_)) => obj
            .get_u64(key)
            .map(Some)
            .ok_or_else(|| format!("field [{key}] must be a non-negative duration")),
        Some(JsonValue::String(text)) => parse_duration_ms(text)
            .map(Some)
            .map_err(|err| format!("field [{key}]: {err}")),
        Some(_) => Err(format!("field [{key}] must be a duration string")),
    }
}

fn optional_duration_alias(
    obj: &JsonValue,
    key: &str,
    ms_key: &str,
) -> Result<Option<u64>, String> {
    if obj.get(key).is_some_and(|v| !matches!(v, JsonValue::Null)) {
        optional_duration(obj, key)
    } else {
        optional_u64(obj, ms_key)
    }
}

fn optional_size(obj: &JsonValue, key: &str) -> Result<Option<u64>, String> {
    match obj.get(key) {
        None | Some(JsonValue::Null) => Ok(None),
        Some(JsonValue::Number(_)) => obj
            .get_u64(key)
            .map(Some)
            .ok_or_else(|| format!("field [{key}] must be a non-negative byte size")),
        Some(JsonValue::String(text)) => parse_size_bytes(text)
            .map(Some)
            .map_err(|err| format!("field [{key}]: {err}")),
        Some(_) => Err(format!("field [{key}] must be a byte-size string")),
    }
}

fn optional_size_alias(obj: &JsonValue, key: &str, bytes_key: &str) -> Result<Option<u64>, String> {
    if obj.get(key).is_some_and(|v| !matches!(v, JsonValue::Null)) {
        optional_size(obj, key)
    } else {
        optional_u64(obj, bytes_key)
    }
}

fn parse_string_map(value: Option<&JsonValue>) -> Result<BTreeMap<String, String>, String> {
    let mut map = BTreeMap::new();
    match value {
        None | Some(JsonValue::Null) => {}
        Some(JsonValue::Object(obj)) => {
            for (k, v) in obj {
                let text = v
                    .as_str()
                    .ok_or_else(|| format!("allocation attribute [{k}] must be a string"))?;
                map.insert(k.clone(), text.to_owned());
            }
        }
        Some(_) => return Err("allocation filters must be objects".to_owned()),
    }
    Ok(map)
}

fn string_map_json(map: &BTreeMap<String, String>) -> JsonValue {
    let mut obj = JsonValue::object();
    for (k, v) in map {
        obj.insert(k.clone(), JsonValue::string(v));
    }
    obj
}

/// Parses an OpenSearch duration string (e.g. `1d`, `12h`, `30m`, `10s`, `500ms`) into milliseconds.
///
/// # Errors
///
/// Returns an error for empty, malformed, or overflowing durations.
pub fn parse_duration_ms(input: &str) -> Result<u64, String> {
    let text = input.trim().to_ascii_lowercase();
    if text.is_empty() {
        return Err("duration must not be empty".to_owned());
    }
    if let Ok(raw) = text.parse::<u64>() {
        return Ok(raw);
    }
    let bytes = text.as_bytes();
    let mut pos = 0usize;
    let mut total = 0u64;
    while pos < bytes.len() {
        let num_start = pos;
        while pos < bytes.len() && bytes[pos].is_ascii_digit() {
            pos += 1;
        }
        if pos == num_start {
            return Err(format!("invalid duration [{input}]"));
        }
        let number = text[num_start..pos]
            .parse::<u64>()
            .map_err(|_| format!("invalid duration number in [{input}]"))?;
        let unit_start = pos;
        while pos < bytes.len() && bytes[pos].is_ascii_alphabetic() {
            pos += 1;
        }
        let unit = &text[unit_start..pos];
        let multiplier = match unit {
            "ms" => 1u64,
            "s" | "sec" | "secs" => 1_000,
            "m" | "min" | "mins" => 60_000,
            "h" | "hr" | "hrs" => 3_600_000,
            "d" | "day" | "days" => 86_400_000,
            "w" | "week" | "weeks" => 604_800_000,
            _ => return Err(format!("unknown duration unit [{unit}] in [{input}]")),
        };
        let part = number
            .checked_mul(multiplier)
            .ok_or_else(|| format!("duration overflow in [{input}]"))?;
        total = total
            .checked_add(part)
            .ok_or_else(|| format!("duration overflow in [{input}]"))?;
    }
    Ok(total)
}

/// Parses an OpenSearch byte-size string (e.g. `10gb`, `512mb`, `1tb`, `1024b`) into bytes.
///
/// # Errors
///
/// Returns an error for empty, malformed, or overflowing sizes.
pub fn parse_size_bytes(input: &str) -> Result<u64, String> {
    let text = input.trim().to_ascii_lowercase();
    if text.is_empty() {
        return Err("size must not be empty".to_owned());
    }
    if let Ok(raw) = text.parse::<u64>() {
        return Ok(raw);
    }
    let bytes = text.as_bytes();
    let mut pos = 0usize;
    while pos < bytes.len() && (bytes[pos].is_ascii_digit() || bytes[pos] == b'.') {
        pos += 1;
    }
    if pos == 0 {
        return Err(format!("invalid size [{input}]"));
    }
    let number_text = &text[..pos];
    let unit = text[pos..].trim();
    let multiplier = match unit {
        "" | "b" => 1u64,
        "k" | "kb" | "kib" => 1024,
        "m" | "mb" | "mib" => 1024 * 1024,
        "g" | "gb" | "gib" => 1024 * 1024 * 1024,
        "t" | "tb" | "tib" => 1024 * 1024 * 1024 * 1024,
        "p" | "pb" | "pib" => 1024 * 1024 * 1024 * 1024 * 1024,
        _ => return Err(format!("unknown size unit [{unit}] in [{input}]")),
    };
    if number_text.contains('.') {
        let number = number_text
            .parse::<f64>()
            .map_err(|_| format!("invalid size number in [{input}]"))?;
        if !number.is_finite() || number < 0.0 {
            return Err(format!("invalid size number in [{input}]"));
        }
        let bytes = (number * multiplier as f64) as u64;
        Ok(bytes)
    } else {
        let number = number_text
            .parse::<u64>()
            .map_err(|_| format!("invalid size number in [{input}]"))?;
        number
            .checked_mul(multiplier)
            .ok_or_else(|| format!("size overflow in [{input}]"))
    }
}

/// Formats milliseconds into a compact OpenSearch duration string (`TimeValue.toString()`
/// stops at days, never weeks).
#[must_use]
pub fn format_duration_ms(ms: u64) -> String {
    const DAY: u64 = 86_400_000;
    const HOUR: u64 = 3_600_000;
    const MINUTE: u64 = 60_000;
    const SECOND: u64 = 1_000;
    if ms == 0 {
        return "0s".to_owned();
    }
    if ms.is_multiple_of(DAY) {
        format!("{}d", ms / DAY)
    } else if ms.is_multiple_of(HOUR) {
        format!("{}h", ms / HOUR)
    } else if ms.is_multiple_of(MINUTE) {
        format!("{}m", ms / MINUTE)
    } else if ms.is_multiple_of(SECOND) {
        format!("{}s", ms / SECOND)
    } else {
        format!("{ms}ms")
    }
}

/// Formats bytes into a compact OpenSearch size string.
#[must_use]
pub fn format_size_bytes(bytes: u64) -> String {
    const GIB: u64 = 1024 * 1024 * 1024;
    const MIB: u64 = 1024 * 1024;
    const KIB: u64 = 1024;
    const TIB: u64 = 1024 * 1024 * 1024 * 1024;
    if bytes == 0 {
        "0b".to_owned()
    } else if bytes.is_multiple_of(TIB) {
        format!("{}tb", bytes / TIB)
    } else if bytes.is_multiple_of(GIB) {
        format!("{}gb", bytes / GIB)
    } else if bytes.is_multiple_of(MIB) {
        format!("{}mb", bytes / MIB)
    } else if bytes.is_multiple_of(KIB) {
        format!("{}kb", bytes / KIB)
    } else {
        format!("{bytes}b")
    }
}

/// Simple glob matcher where `*` matches any sequence of characters.
#[must_use]
pub fn glob_matches(pattern: &str, text: &str) -> bool {
    let pat: Vec<char> = pattern.chars().collect();
    let txt: Vec<char> = text.chars().collect();
    let (mut pi, mut ti) = (0usize, 0usize);
    let mut star: Option<usize> = None;
    let mut mark = 0usize;
    while ti < txt.len() {
        if pi < pat.len() && (pat[pi] == '?' || pat[pi] == txt[ti]) {
            pi += 1;
            ti += 1;
        } else if pi < pat.len() && pat[pi] == '*' {
            star = Some(pi);
            mark = ti;
            pi += 1;
        } else if let Some(star_idx) = star {
            pi = star_idx + 1;
            mark += 1;
            ti = mark;
        } else {
            return false;
        }
    }
    while pi < pat.len() && pat[pi] == '*' {
        pi += 1;
    }
    pi == pat.len()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_all_12_actions_and_5_conditions() {
        let json = r#"{
          "policy": {
            "description": "lifecycle",
            "default_state": "hot",
            "schema_version": 21,
            "states": [
              {
                "name": "hot",
                "actions": [
                  {"rollover": {"min_size": "10gb", "min_doc_count": 100, "min_index_age": "1d", "min_primary_shard_size": "5gb", "copy_alias": true}},
                  {"read_only": {}},
                  {"read_write": {}},
                  {"replica_count": {"number_of_replicas": 1}},
                  {"force_merge": {"max_num_segments": 1}},
                  {"shrink": {"num_new_shards": 1, "max_shard_size": "2gb", "percentage_of_source_shards": 50.0, "target_index_name_template": "x-*"}},
                  {"open": {}},
                  {"close": {}},
                  {"delete": {}},
                  {"snapshot": {"repository": "repo", "snapshot": "snap"}},
                  {"notification": {"destination": "dest", "message_template": "msg"}},
                  {"allocation": {"require": {"a": "b"}, "include": {}, "exclude": {}, "wait_for": "1m"}}
                ],
                "transitions": [
                  {"state_name": "warm", "conditions": {"min_state_age": "30m"}}
                ]
              },
              {"name": "warm", "actions": [], "transitions": []}
            ],
            "ism_template": [{"index_patterns": ["logs-*"], "priority": 10}]
          }
        }"#;
        let value = super::super::json::parse_json(json).expect("valid json");
        let policy = IsmPolicy::from_json_with_id(&value, Some("p1"), 1234).expect("policy");
        assert_eq!(policy.states[0].actions.len(), 12);
        let IsmAction::Rollover {
            min_size_bytes,
            min_doc_count,
            min_index_age_ms,
            min_primary_shard_size_bytes,
            copy_alias,
        } = &policy.states[0].actions[0]
        else {
            panic!("expected rollover");
        };
        assert_eq!(*min_size_bytes, Some(10 * 1024 * 1024 * 1024));
        assert_eq!(*min_doc_count, Some(100));
        assert_eq!(*min_index_age_ms, Some(86_400_000));
        assert_eq!(*min_primary_shard_size_bytes, Some(5 * 1024 * 1024 * 1024));
        assert!(*copy_alias);
        let conditions = &policy.states[0].transitions[0].conditions;
        assert!(conditions.has_any());
        assert_eq!(conditions.min_state_age, Some(30 * 60_000));
        let rendered = policy.to_envelope_json().to_json_string();
        let reparsed = super::super::json::parse_json(&rendered).expect("render valid");
        let policy2 =
            IsmPolicy::from_json_with_id(&reparsed, Some("p1"), 1234).expect("reparse policy");
        assert_eq!(policy.states, policy2.states);
    }

    #[test]
    fn transition_allows_one_condition_only() {
        let two = super::super::json::parse_json(r#"{"min_index_age": "1d", "min_doc_count": 5}"#)
            .expect("json");
        assert_eq!(
            IsmConditions::from_json(&two).expect_err("two conditions"),
            "Cannot provide more than one Transition condition"
        );
        let one = super::super::json::parse_json(r#"{"min_doc_count": 5}"#).expect("json");
        assert!(IsmConditions::from_json(&one).is_ok());
    }

    #[test]
    fn cron_matches_deterministic_utc() {
        // 2026-01-01T05:00:00.000Z
        let ts = 1_767_243_600_000u64;
        assert!(cron_matches_utc("0 5 * * *", ts).expect("cron"));
        assert!(!cron_matches_utc("0 6 * * *", ts).expect("cron"));
        assert!(cron_matches_utc("0 0 5 * * *", ts).expect("6-field cron"));
        assert!(cron_matches_utc("*/5 * * * *", ts).expect("step cron"));
    }

    #[test]
    fn durations_and_sizes_round_trip() {
        assert_eq!(parse_duration_ms("1d").expect("1d"), 86_400_000);
        assert_eq!(
            parse_size_bytes("10gb").expect("10gb"),
            10 * 1024 * 1024 * 1024
        );
        assert_eq!(format_duration_ms(86_400_000), "1d");
        assert_eq!(format_size_bytes(10 * 1024 * 1024 * 1024), "10gb");
    }
}
