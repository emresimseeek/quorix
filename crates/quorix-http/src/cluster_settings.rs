//! Cluster settings of OpenSearch: which keys exist, which of them can be changed on a running
//! cluster, how their values are checked, how an update is applied and what the node reads.

use std::collections::BTreeMap;

use quorix_common::{ClusterState, QuorixError, QuorixResult};

use crate::async_search::parse_time_value;
use crate::cat_list::glob_match;
use crate::engine::{ClusterSettings, SingleNodeEngine};

mod table;

/// Prefix of the keys that settings, which cannot be read any more, are kept under.
const ARCHIVED_PREFIX: &str = "archived.";

/// Keys of plugins that are not part of the settings of the core. They are accepted as dynamic
/// settings of any value.
const PLUGIN_PREFIXES: &[&str] = &["knn.", "plugins.", "opendistro."];

pub(crate) const DESTRUCTIVE_REQUIRES_NAME: &str = "action.destructive_requires_name";
pub(crate) const AUTO_CREATE_INDEX: &str = "action.auto_create_index";
pub(crate) const ALLOW_EXPENSIVE_QUERIES: &str = "search.allow_expensive_queries";
pub(crate) const DEFAULT_SEARCH_TIMEOUT: &str = "search.default_search_timeout";
pub(crate) const MAX_OPEN_SCROLL_CONTEXT: &str = "search.max_open_scroll_context";
pub(crate) const MAX_SHARDS_PER_NODE: &str = "cluster.max_shards_per_node";
const DEFAULT_REPLICAS: &str = "cluster.default_number_of_replicas";
const MAX_SHARDS_PER_CLUSTER: &str = "cluster.routing.allocation.total_shards_limit";
const MAX_REMOTE_SHARDS_PER_NODE: &str = "cluster.max_remote_capable_shards_per_node";
const MAX_REMOTE_SHARDS_PER_CLUSTER: &str =
    "cluster.routing.allocation.total_remote_capable_shards_limit";
const IGNORE_DOT_INDEXES: &str = "cluster.ignore_dot_indexes";

/// The kind of value a setting holds.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Kind {
    Bool,
    Int(i64, i64),
    Long(i64, i64),
    Float(f64, f64),
    Double(f64, f64),
    /// A time value that must not be below the given one.
    Time(&'static str),
    TimeAny,
    Bytes,
    /// Bytes or a percentage of the memory.
    Memory,
    Str,
    List,
    /// Every key below the prefix.
    Group,
    /// A key with a wildcard for the part that varies.
    Affix,
    /// Anything, or a value that is checked by its key.
    Any,
}

/// A cluster setting of OpenSearch.
#[derive(Debug)]
pub(crate) struct Spec {
    pub key: &'static str,
    pub kind: Kind,
    pub dynamic: bool,
    pub default: Option<&'static str>,
}

/// What a key stands for.
#[derive(Clone, Copy)]
enum Known {
    Core(&'static Spec),
    Plugin,
}

impl Known {
    fn dynamic(self) -> bool {
        match self {
            Self::Core(spec) => spec.dynamic,
            Self::Plugin => true,
        }
    }
}

fn pattern_matches(pattern: &str, key: &str) -> bool {
    let Some((head, tail)) = pattern.split_once('*') else {
        return false;
    };
    if key.len() <= head.len() + tail.len() || !key.starts_with(head) || !key.ends_with(tail) {
        return false;
    }
    let middle = &key[head.len()..key.len() - tail.len()];
    tail.is_empty() || head.is_empty() || !middle.contains('.')
}

fn lookup(key: &str) -> Option<Known> {
    let specs = table::SPECS;
    if let Ok(at) = specs.binary_search_by(|spec| spec.key.cmp(key)) {
        return Some(Known::Core(&specs[at]));
    }
    let family = specs.iter().find(|spec| match spec.kind {
        Kind::Group => key.len() > spec.key.len() && key.starts_with(spec.key),
        Kind::Affix => pattern_matches(spec.key, key),
        _ => false,
    });
    if let Some(spec) = family {
        return Some(Known::Core(spec));
    }
    PLUGIN_PREFIXES
        .iter()
        .any(|prefix| key.starts_with(prefix))
        .then_some(Known::Plugin)
}

fn spec(key: &str) -> Option<&'static Spec> {
    match lookup(key) {
        Some(Known::Core(spec)) => Some(spec),
        _ => None,
    }
}

fn illegal(reason: String) -> QuorixError {
    QuorixError::IllegalArgument { reason }
}

/// How `Double#toString` writes a number.
fn java_double(value: f64) -> String {
    if value == f64::from_bits(1) {
        return "4.9E-324".to_owned();
    }
    java_shortest(value, &format!("{value:e}"), &format!("{value}"))
}

/// How `Float#toString` writes a number.
fn java_float(value: f32) -> String {
    if value == f32::from_bits(1) {
        return "1.4E-45".to_owned();
    }
    java_shortest(f64::from(value), &format!("{value:e}"), &format!("{value}"))
}

fn java_shortest(value: f64, scientific: &str, plain: &str) -> String {
    let magnitude = value.abs();
    if magnitude == 0.0 || (1e-3..1e7).contains(&magnitude) {
        return if plain.contains('.') {
            plain.to_owned()
        } else {
            format!("{plain}.0")
        };
    }
    let (mantissa, exponent) = scientific.split_once('e').unwrap_or((scientific, "0"));
    let mantissa = if mantissa.contains('.') {
        mantissa.to_owned()
    } else {
        format!("{mantissa}.0")
    };
    format!("{mantissa}E{exponent}")
}

/// A value as the request carried it.
enum Given {
    Text(String),
    List(Vec<String>),
}

fn given(raw: &str) -> Given {
    use serde_json::Value;
    let text = |value: &Value| match value {
        Value::String(s) => s.clone(),
        other => other.to_string(),
    };
    match serde_json::from_str::<Value>(raw) {
        Ok(Value::Array(items)) => Given::List(items.iter().map(text).collect()),
        Ok(value) => Given::Text(text(&value)),
        Err(_) => Given::Text(raw.to_owned()),
    }
}

impl Given {
    /// The text a setting of one value reads: a list is joined like `Settings#get` does.
    fn joined(&self) -> String {
        match self {
            Self::Text(text) => text.clone(),
            Self::List(items) => items.join(","),
        }
    }

    fn canonical(&self) -> String {
        match self {
            Self::Text(text) => serde_json::Value::String(text.clone()).to_string(),
            Self::List(items) => serde_json::to_string(items).unwrap_or_else(|_| "[]".to_owned()),
        }
    }
}

fn parse_failure(key: &str, text: &str) -> QuorixError {
    illegal(format!(
        "Failed to parse value [{text}] for setting [{key}]"
    ))
}

fn bounded<T: PartialOrd + std::fmt::Display>(
    key: &str,
    text: &str,
    value: T,
    min: T,
    max: T,
    show: impl Fn(&T) -> String,
) -> QuorixResult<()> {
    if value < min {
        return Err(illegal(format!(
            "Failed to parse value [{text}] for setting [{key}] must be >= {}",
            show(&min)
        )));
    }
    if value > max {
        return Err(illegal(format!(
            "Failed to parse value [{text}] for setting [{key}] must be <= {}",
            show(&max)
        )));
    }
    Ok(())
}

/// `ByteSizeValue#parseBytesSizeValue`.
fn check_bytes(key: &str, text: &str) -> QuorixResult<()> {
    let lower = text.to_lowercase();
    let lower = lower.trim();
    const UNITS: [&str; 11] = ["k", "kb", "m", "mb", "g", "gb", "t", "tb", "p", "pb", "b"];
    for suffix in UNITS {
        if !lower.ends_with(suffix) {
            continue;
        }
        let number = lower[..lower.len() - suffix.len()].trim();
        if suffix == "b" {
            return number
                .parse::<i64>()
                .map(|_| ())
                .map_err(|_| parse_failure(key, text));
        }
        if number.parse::<i64>().is_ok() {
            return Ok(());
        }
        return Err(if number.parse::<f64>().is_ok() {
            illegal(format!(
                "Failed to parse bytes value [{text}]. Fractional bytes values have been \
                 deprecated since Legacy 6.2. Use non-fractional bytes values instead: found for \
                 setting [{key}]"
            ))
        } else {
            illegal(format!("failed to parse [{text}]"))
        });
    }
    if lower == "-1" || lower == "0" {
        return Ok(());
    }
    Err(illegal(format!(
        "failed to parse setting [{key}] with value [{text}] as a size in bytes: unit is missing \
         or unrecognized"
    )))
}

/// `MemorySizeValue#parseBytesSizeValueOrHeapRatio`.
fn check_memory(key: &str, text: &str) -> QuorixResult<()> {
    let Some(percent) = text.strip_suffix('%') else {
        return check_bytes(key, text);
    };
    match percent.parse::<f64>() {
        Ok(value) if (0.0..=100.0).contains(&value) => Ok(()),
        Ok(_) => Err(illegal(format!(
            "percentage should be in [0-100], got [{percent}]"
        ))),
        Err(_) => Err(illegal(format!("failed to parse [{percent}] as a double"))),
    }
}

fn check_time(key: &str, text: &str, min: Option<&str>) -> QuorixResult<()> {
    let value = parse_time_value(text, key)?;
    if let Some(min) = min
        && let Ok(floor) = parse_time_value(min, key)
        && value.millis() < floor.millis()
    {
        return Err(illegal(format!(
            "failed to parse value [{text}] for setting [{key}], must be >= [{min}]"
        )));
    }
    Ok(())
}

/// One entry of `action.auto_create_index`: the pattern and whether it allows the creation.
type AutoCreateRule = (String, bool);

/// The value of `action.auto_create_index`.
pub(crate) enum AutoCreate {
    Enabled(bool),
    Patterns(Vec<AutoCreateRule>),
}

/// Validates a raw `action.auto_create_index` setting value (`true`, `false`, or pattern list).
pub fn parse_auto_create_value(value: &str) -> QuorixResult<()> {
    parse_auto_create(value).map(|_| ())
}

/// Parsed `action.auto_create_index` policy from the current cluster state and node default.
pub struct AutoCreatePolicy {
    raw: String,
    parsed: AutoCreate,
}

#[derive(serde::Deserialize)]
struct AutoCreateField {
    #[serde(rename = "action.auto_create_index")]
    value: Option<String>,
}

fn auto_create_in_custom(state: &ClusterState, id: &str) -> QuorixResult<Option<String>> {
    let Some(raw) = state.custom_value(crate::durable_state::KIND_CLUSTER_SETTINGS, id) else {
        return Ok(None);
    };
    let field: AutoCreateField =
        serde_json::from_str(raw).map_err(|err| QuorixError::StorageCorruption {
            reason: format!("replicated cluster settings [{id}] is corrupt: {err}"),
            caused_by: None,
        })?;
    Ok(field.value.map(|v| given(&v).joined()))
}

impl AutoCreatePolicy {
    /// Parses a single `action.auto_create_index` value.
    pub fn parse(value: impl Into<String>) -> QuorixResult<Self> {
        let raw = value.into();
        let parsed = parse_auto_create(&raw)?;
        Ok(Self { raw, parsed })
    }

    /// Reads `action.auto_create_index` directly from `state` (`transient` > `persistent` >
    /// `node_default` > `"true"`), touching no other setting.
    pub fn from_state(state: &ClusterState, node_default: Option<&str>) -> QuorixResult<Self> {
        let value = match auto_create_in_custom(
            state,
            crate::durable_state::CLUSTER_SETTINGS_TRANSIENT_ID,
        )? {
            Some(v) => v,
            None => match auto_create_in_custom(
                state,
                crate::durable_state::CLUSTER_SETTINGS_PERSISTENT_ID,
            )? {
                Some(v) => v,
                None => node_default.unwrap_or("true").to_owned(),
            },
        };
        Self::parse(value)
    }

    /// Matches OpenSearch `AutoCreateIndex#needToCheck`: `false` only when auto-creation is
    /// globally disabled (`action.auto_create_index: false`).
    #[must_use]
    pub const fn need_to_check(&self) -> bool {
        !matches!(self.parsed, AutoCreate::Enabled(false))
    }

    /// `AutoCreateIndex#shouldAutoCreate` for an index that does not exist.
    pub fn check(&self, index: &str) -> QuorixResult<()> {
        let refuse = |why: String| QuorixError::ResourceNotFound {
            resource_type: "index_or_alias".to_owned(),
            resource_id: index.to_owned(),
            reason: format!("no such index [{index}] and {why}"),
        };
        match &self.parsed {
            AutoCreate::Enabled(true) => Ok(()),
            AutoCreate::Enabled(false) => Err(refuse(format!("[{AUTO_CREATE_INDEX}] is [false]"))),
            AutoCreate::Patterns(rules) if rules.is_empty() => Ok(()),
            AutoCreate::Patterns(rules) => {
                for (pattern, allow) in rules {
                    if !glob_match(pattern, index) {
                        continue;
                    }
                    if *allow {
                        return Ok(());
                    }
                    return Err(refuse(format!(
                        "[{AUTO_CREATE_INDEX}] contains [-{pattern}] which forbids automatic \
                         creation of the index"
                    )));
                }
                Err(refuse(format!(
                    "[{AUTO_CREATE_INDEX}] ([{}]) doesn't match",
                    self.raw
                )))
            }
        }
    }
}

/// `AutoCreateIndex.AutoCreate`.
pub(crate) fn parse_auto_create(value: &str) -> QuorixResult<AutoCreate> {
    match value {
        "true" => return Ok(AutoCreate::Enabled(true)),
        "false" => return Ok(AutoCreate::Enabled(false)),
        _ => {}
    }
    let mut pieces: Vec<&str> = value.split(',').collect();
    if value.is_empty() {
        pieces.clear();
    }
    let mut rules = Vec::new();
    for piece in pieces {
        let pattern = piece.trim();
        if pattern.is_empty() {
            return Err(illegal(format!(
                "Can't parse [{value}] for setting [action.auto_create_index] must be either \
                 [true, false, or a comma separated list of index patterns]"
            )));
        }
        let rule = match pattern.as_bytes()[0] {
            sign @ (b'-' | b'+') => {
                if pattern.len() == 1 {
                    return Err(illegal(format!(
                        "Can't parse [{value}] for setting [action.auto_create_index] must \
                         contain an index name after [{}]",
                        char::from(sign)
                    )));
                }
                (pattern[1..].to_owned(), sign == b'+')
            }
            _ => (pattern.to_owned(), true),
        };
        rules.push(rule);
    }
    Ok(AutoCreate::Patterns(rules))
}

fn check_enum(label: &str, allowed: &[&str], text: &str) -> QuorixResult<()> {
    let upper = text.to_uppercase();
    if allowed.iter().any(|name| name.eq_ignore_ascii_case(&upper)) {
        return Ok(());
    }
    Err(illegal(format!("Illegal {label}.enable value [{upper}]")))
}

/// Checks the value of the settings that are not plain numbers, flags or times.
fn check_by_key(key: &str, text: &str) -> QuorixResult<()> {
    match key {
        AUTO_CREATE_INDEX => parse_auto_create(text).map(|_| ()),
        "cluster.routing.allocation.enable" => check_enum(
            "allocation",
            &["none", "new_primaries", "primaries", "all"],
            text,
        ),
        "cluster.routing.rebalance.enable" => {
            check_enum("rebalance", &["none", "primaries", "replicas", "all"], text)
        }
        quorix_common::DISK_WATERMARK_LOW
        | quorix_common::DISK_WATERMARK_HIGH
        | quorix_common::DISK_WATERMARK_FLOOD_STAGE => {
            quorix_common::DiskWatermarkValue::parse(key, text)
                .map(|_| ())
                .map_err(illegal)
        }
        "search_backpressure.mode" => match text.trim() {
            "disabled" | "monitor_only" | "enforced" => Ok(()),
            other => Err(illegal(format!("Invalid SearchBackpressureMode: {other}"))),
        },
        "script.max_compilations_rate" => {
            quorix_search::quorix_painless::ScriptCompilationRateSetting::parse(text)
                .map(|_| ())
                .map_err(illegal)
        }
        "knn.memory.circuit_breaker.enabled" | "knn.cache.item.expiry.enabled" => text
            .trim()
            .parse::<bool>()
            .map(|_| ())
            .map_err(|_| illegal(format!("failed to parse [{text}] as boolean for [{key}]"))),
        "knn.memory.circuit_breaker.limit" => quorix_index::parse_knn_memory_limit(
            text.trim(),
            quorix_common::detect_memory_limit_bytes(),
        )
        .map(|_| ()),
        "knn.algo_param.index_thread_qty" => match text.trim().parse::<u32>() {
            Ok(1..=32) => Ok(()),
            Ok(_) => Err(illegal(format!(
                "Failed to parse value [{text}] for setting [{key}]: Value must be between 1 and 32"
            ))),
            Err(_) => Err(illegal(format!(
                "failed to parse [{text}] as integer for [{key}]"
            ))),
        },
        other if other.starts_with("cluster.remote.") => {
            crate::remote_clusters::validate_cluster_setting(other, text)
        }
        _ => Ok(()),
    }
}

/// Checks `text` as a value of `key` the way the setting of OpenSearch parses it.
fn check_value(key: &str, kind: Kind, text: &str) -> QuorixResult<()> {
    match kind {
        Kind::Bool => {
            if text != "true" && text != "false" {
                return Err(illegal(format!(
                    "Failed to parse value [{text}] as only [true] or [false] are allowed."
                )));
            }
            Ok(())
        }
        Kind::Int(min, max) => {
            let value = text
                .parse::<i64>()
                .ok()
                .filter(|v| i32::try_from(*v).is_ok())
                .ok_or_else(|| parse_failure(key, text))?;
            bounded(key, text, value, min, max, i64::to_string)
        }
        Kind::Long(min, max) => {
            let value = text.parse::<i64>().map_err(|_| parse_failure(key, text))?;
            bounded(key, text, value, min, max, i64::to_string)
        }
        Kind::Float(min, max) => {
            let value = text
                .trim()
                .parse::<f32>()
                .map_err(|_| parse_failure(key, text))?;
            bounded(key, text, value, min as f32, max as f32, |v| java_float(*v))
        }
        Kind::Double(min, max) => {
            let value = text
                .trim()
                .parse::<f64>()
                .map_err(|_| parse_failure(key, text))?;
            if key.starts_with("search_backpressure.")
                && (key.ends_with(".cancellation_rate") || key.ends_with(".cancellation_ratio"))
                && value <= 0.0
            {
                return Err(illegal(format!("{key} must be > 0")));
            }
            bounded(key, text, value, min, max, |v| java_double(*v))
        }
        Kind::Time(min) => check_time(key, text, Some(min)),
        Kind::TimeAny => check_time(key, text, None),
        Kind::Bytes => check_bytes(key, text),
        Kind::Memory => check_memory(key, text),
        Kind::Str | Kind::List | Kind::Group | Kind::Affix | Kind::Any => check_by_key(key, text),
    }
}

/// Validates one value of a setting update and returns it as it is kept.
fn validated(key: &str, known: Known, raw: &str) -> QuorixResult<String> {
    if key.starts_with("plugins.ml_commons.") {
        crate::ml_runtime::validate_ml_cluster_setting(key, raw)?;
        return Ok(given(raw).canonical());
    }
    let value = given(raw);
    let kind = match known {
        Known::Core(spec) => spec.kind,
        Known::Plugin => Kind::Any,
    };
    match (&value, kind) {
        (Given::List(items), Kind::List | Kind::Any | Kind::Affix | Kind::Group | Kind::Str) => {
            for item in items {
                check_by_key(key, item)?;
            }
        }
        (Given::List(items), _) => {
            return Err(parse_failure(key, &format!("[{}]", items.join(", "))));
        }
        (Given::Text(text), kind) => check_value(key, kind, text)?,
    }
    Ok(value.canonical())
}

fn valid_delete(key: &str) -> bool {
    match lookup(key) {
        Some(known) => known.dynamic(),
        None => key.starts_with(ARCHIVED_PREFIX),
    }
}

/// `AbstractScopedSettings#updateSettings` for the dynamic settings: the values that are set
/// and the keys that are removed by `updates`, applied to a copy of `current`.
fn merge(
    scope: &str,
    current: &BTreeMap<String, String>,
    updates: &[(String, Option<String>)],
    changes: &mut BTreeMap<String, String>,
) -> QuorixResult<BTreeMap<String, String>> {
    let mut ordered: BTreeMap<&str, Option<&str>> = BTreeMap::new();
    for (key, value) in updates {
        ordered.insert(key.as_str(), value.as_deref());
    }
    let mut target = current.clone();
    let mut removals: Vec<&str> = Vec::new();
    let mut sets: Vec<(&str, String)> = Vec::new();
    for (key, value) in ordered {
        match value {
            None if valid_delete(key) || key.ends_with('*') => removals.push(key),
            None => {
                return Err(match lookup(key) {
                    None => not_recognized(scope, key),
                    Some(_) => not_updateable(scope, key),
                });
            }
            Some(raw) => {
                if crate::remote_clusters::is_forbidden_cluster_setting(key) {
                    return Err(illegal(format!(
                        "remote cluster setting [{key}] cannot be set through cluster settings; configure it in the node configuration file or environment"
                    )));
                }
                let Some(known) = lookup(key) else {
                    return Err(not_recognized(scope, key));
                };
                if !known.dynamic() {
                    return Err(not_updateable(scope, key));
                }
                sets.push((key, validated(key, known, raw)?));
            }
        }
    }
    for pattern in removals {
        target.retain(|key, _| !(glob_match(pattern, key) && valid_delete(key)));
    }
    for (key, value) in sets {
        changes.insert(key.to_owned(), value.clone());
        target.insert(key.to_owned(), value);
    }
    Ok(target)
}

fn not_recognized(scope: &str, key: &str) -> QuorixError {
    illegal(format!("{scope} setting [{key}], not recognized"))
}

fn not_updateable(scope: &str, key: &str) -> QuorixError {
    illegal(format!(
        "{scope} setting [{key}], not dynamically updateable"
    ))
}

/// The value of `key` in the settings, `transient` over `persistent`, as text.
pub(crate) fn stored_text(settings: &ClusterSettings, key: &str) -> Option<String> {
    let raw = settings
        .transient
        .get(key)
        .or_else(|| settings.persistent.get(key))?;
    Some(given(raw).joined())
}

/// The effective value of `key`: what is set, else the default of OpenSearch.
fn effective_text(settings: &ClusterSettings, key: &str) -> Option<String> {
    stored_text(settings, key).or_else(|| spec(key)?.default.map(str::to_owned))
}

fn effective_i64(settings: &ClusterSettings, key: &str) -> Option<i64> {
    effective_text(settings, key)?.parse().ok()
}

/// The pairs of limits of which the cluster wide one must not be below the one per node.
const SHARD_LIMIT_PAIRS: [(&str, &str); 2] = [
    (MAX_SHARDS_PER_CLUSTER, MAX_SHARDS_PER_NODE),
    (MAX_REMOTE_SHARDS_PER_CLUSTER, MAX_REMOTE_SHARDS_PER_NODE),
];

fn check_shard_limits(scope: &BTreeMap<String, String>) -> QuorixResult<()> {
    let settings = ClusterSettings {
        persistent: scope.clone(),
        transient: BTreeMap::new(),
    };
    for (cluster, node) in SHARD_LIMIT_PAIRS {
        if !scope.contains_key(cluster) && !scope.contains_key(node) {
            continue;
        }
        let (Some(per_cluster), Some(per_node)) = (
            effective_i64(&settings, cluster),
            effective_i64(&settings, node),
        ) else {
            continue;
        };
        if per_cluster != -1 && per_cluster < per_node {
            return Err(illegal(format!(
                "MaxShardPerCluster {per_cluster} should be greater than or equal to \
                 MaxShardPerNode {per_node}"
            )));
        }
    }
    Ok(())
}

/// Validates the merged (transient over persistent, defaulting unset keys) disk watermarks
/// whenever any watermark key is touched by `persistent` or `transient` updates (including
/// setting a key to `null`).
fn check_merged_watermarks(
    node: Option<&[String; 3]>,
    merged: &ClusterSettings,
    persistent: &[(String, Option<String>)],
    transient: &[(String, Option<String>)],
) -> QuorixResult<()> {
    let wm_keys = [
        quorix_common::DISK_WATERMARK_LOW,
        quorix_common::DISK_WATERMARK_HIGH,
        quorix_common::DISK_WATERMARK_FLOOD_STAGE,
    ];
    let touched = persistent
        .iter()
        .chain(transient.iter())
        .any(|(k, _)| wm_keys.contains(&k.as_str()));
    if !touched {
        return Ok(());
    }
    let low = stored_text(merged, quorix_common::DISK_WATERMARK_LOW)
        .or_else(|| node.map(|n| n[0].clone()))
        .unwrap_or_else(|| quorix_common::DEFAULT_DISK_WATERMARK_LOW.to_owned());
    let high = stored_text(merged, quorix_common::DISK_WATERMARK_HIGH)
        .or_else(|| node.map(|n| n[1].clone()))
        .unwrap_or_else(|| quorix_common::DEFAULT_DISK_WATERMARK_HIGH.to_owned());
    let flood = stored_text(merged, quorix_common::DISK_WATERMARK_FLOOD_STAGE)
        .or_else(|| node.map(|n| n[2].clone()))
        .unwrap_or_else(|| quorix_common::DEFAULT_DISK_WATERMARK_FLOOD_STAGE.to_owned());
    quorix_common::DiskWatermarks::parse(&low, &high, &flood).map_err(illegal)?;
    Ok(())
}

/// What a settings update changed.
pub struct SettingsUpdate {
    /// The settings after the update.
    pub settings: ClusterSettings,
    /// The persistent settings the request set.
    pub persistent: BTreeMap<String, String>,
    /// The transient settings the request set.
    pub transient: BTreeMap<String, String>,
}

/// The settings with the defaults of OpenSearch that are not set, as `key -> JSON value`.
pub(crate) fn defaults(
    settings: &ClusterSettings,
    cluster_name: &str,
    node_attributes: &BTreeMap<String, String>,
    node_auto_create: Option<&str>,
    node_watermarks: Option<&[String; 3]>,
) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    for (name, value) in node_attributes {
        out.insert(
            format!("node.attr.{name}"),
            serde_json::Value::String(value.clone()).to_string(),
        );
    }
    for spec in table::SPECS {
        if matches!(spec.kind, Kind::Group | Kind::Affix) {
            continue;
        }
        if settings.persistent.contains_key(spec.key) || settings.transient.contains_key(spec.key) {
            continue;
        }
        let watermark = [
            quorix_common::DISK_WATERMARK_LOW,
            quorix_common::DISK_WATERMARK_HIGH,
            quorix_common::DISK_WATERMARK_FLOOD_STAGE,
        ]
        .iter()
        .position(|key| *key == spec.key)
        .and_then(|i| node_watermarks.map(|n| n[i].as_str()));
        let default = if spec.key == AUTO_CREATE_INDEX {
            node_auto_create.or(spec.default)
        } else {
            watermark.or(spec.default)
        };
        let Some(default) = default else {
            continue;
        };
        let value = match spec.kind {
            Kind::List if default.is_empty() => "[]".to_owned(),
            _ => serde_json::Value::String(default.to_owned()).to_string(),
        };
        out.insert(spec.key.to_owned(), value);
    }
    if !settings.persistent.contains_key("cluster.name")
        && !settings.transient.contains_key("cluster.name")
    {
        out.insert(
            "cluster.name".to_owned(),
            serde_json::Value::String(cluster_name.to_owned()).to_string(),
        );
    }
    out
}

/// One setting as `_cluster/settings/_describe` lists it.
pub(crate) struct Described {
    pub key: String,
    pub dynamic: bool,
    pub default: Option<&'static str>,
}

/// The registered settings that `selectors` (a comma separated list of keys or `prefix.*`)
/// name. Keys that no setting has are left out; any other wildcard is refused.
pub(crate) fn describe(selectors: &str) -> QuorixResult<Vec<Described>> {
    let mut out: BTreeMap<String, Described> = BTreeMap::new();
    for raw in selectors.split(',') {
        let selector = raw.trim();
        if selector.is_empty() {
            continue;
        }
        if let Some(prefix) = selector.strip_suffix('*') {
            if prefix.is_empty() || !prefix.ends_with('.') || prefix.contains(['*', '?']) {
                return Err(QuorixError::IllegalArgument {
                    reason: format!(
                        "wildcard [{selector}] is not supported; only a trailing '.*' prefix is allowed"
                    ),
                });
            }
            for spec in table::SPECS {
                if spec.key.starts_with(prefix) && !spec.key.contains('*') {
                    out.insert(
                        spec.key.to_owned(),
                        Described {
                            key: spec.key.to_owned(),
                            dynamic: spec.dynamic,
                            default: spec.default,
                        },
                    );
                }
            }
        } else if selector.contains(['*', '?']) {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "wildcard [{selector}] is not supported; only a trailing '.*' prefix is allowed"
                ),
            });
        } else if let Some(Known::Core(spec)) = lookup(selector) {
            out.insert(
                selector.to_owned(),
                Described {
                    key: selector.to_owned(),
                    dynamic: spec.dynamic,
                    default: spec.default,
                },
            );
        }
    }
    Ok(out.into_values().collect())
}

/// The persistent settings of a stored document as this version reads them: entries that are
/// unknown or invalid are kept under the `archived.` prefix, where a request can remove them.
/// Every node gets the same result, so an update may start from it.
pub(crate) fn archive_unreadable(stored: BTreeMap<String, String>) -> BTreeMap<String, String> {
    stored
        .into_iter()
        .map(|(key, raw)| {
            if key.starts_with(ARCHIVED_PREFIX) {
                let value = given(&raw).canonical();
                return (key, value);
            }
            match lookup(&key).map(|known| validated(&key, known, &raw)) {
                Some(Ok(value)) => (key, value),
                _ => (format!("{ARCHIVED_PREFIX}{key}"), given(&raw).canonical()),
            }
        })
        .collect()
}

impl SingleNodeEngine {
    /// Sets or removes the transient `cluster.blocks.create_index` for the disk check of a node
    /// without a cluster.
    pub fn set_create_index_block(&self, value: Option<&str>) -> QuorixResult<()> {
        let change = (
            quorix_common::CLUSTER_CREATE_INDEX_BLOCK.to_owned(),
            value.map(str::to_owned),
        );
        self.apply_cluster_settings(&[], &[change]).map(|_| ())
    }

    /// Validates and applies a settings update: transient settings first, then persistent ones,
    /// all or nothing.
    pub(crate) fn apply_cluster_settings(
        &self,
        persistent: &[(String, Option<String>)],
        transient: &[(String, Option<String>)],
    ) -> QuorixResult<ClusterSettings> {
        self.update_cluster_settings_with_changes(persistent, transient)
            .map(|update| update.settings)
    }

    pub(crate) fn update_cluster_settings_with_changes(
        &self,
        persistent: &[(String, Option<String>)],
        transient: &[(String, Option<String>)],
    ) -> QuorixResult<SettingsUpdate> {
        // One writer at a time; readers and the state follower never take this lock, so it may be
        // held while the change travels through the cluster.
        let _serial = self
            .follow
            .settings_writer
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        // Shards that are placed under the old settings stay placed.
        let _ = self.placement();
        let state = self.store.current_state();
        let (base_persistent, base_transient) = crate::state_follow::settings_in_state(&state)?;
        let mut transient_changes = BTreeMap::new();
        let mut persistent_changes = BTreeMap::new();
        let next = ClusterSettings {
            transient: merge(
                "transient",
                &base_transient,
                transient,
                &mut transient_changes,
            )?,
            persistent: merge(
                "persistent",
                &base_persistent,
                persistent,
                &mut persistent_changes,
            )?,
        };
        check_shard_limits(&next.persistent)?;
        check_shard_limits(&next.transient)?;
        check_merged_watermarks(
            self.node_disk_watermarks.get(),
            &next,
            persistent,
            transient,
        )?;
        let mut next_settings = next;
        if state.placement_version >= quorix_common::INDEX_BALANCE_PLACEMENT_VERSION {
            let diff_ops = |base: &BTreeMap<String, String>,
                            changes: &BTreeMap<String, String>,
                            target: &BTreeMap<String, String>| {
                let mut ops: Vec<(String, Option<String>)> = Vec::new();
                for k in base.keys() {
                    if !target.contains_key(k) {
                        ops.push((k.clone(), None));
                    }
                }
                for (k, v) in changes {
                    ops.push((k.clone(), Some(v.clone())));
                }
                ops
            };
            let p_ops = diff_ops(
                &base_persistent,
                &persistent_changes,
                &next_settings.persistent,
            );
            let t_ops = diff_ops(
                &base_transient,
                &transient_changes,
                &next_settings.transient,
            );
            if !p_ops.is_empty() || !t_ops.is_empty() {
                self.store.apply_delta_sync(
                    quorix_common::ClusterStateDelta::UpdateClusterSettings {
                        persistent: p_ops,
                        transient: t_ops,
                    },
                )?;
                let committed = self.store.current_state();
                let (cp, ct) = crate::state_follow::settings_in_state(&committed)?;
                next_settings = ClusterSettings {
                    persistent: cp,
                    transient: ct,
                };
            }
        } else {
            use crate::durable_state::{
                CLUSTER_SETTINGS_PERSISTENT_ID, CLUSTER_SETTINGS_TRANSIENT_ID,
                KIND_CLUSTER_SETTINGS, cluster_settings_to_json,
            };
            if next_settings.persistent != base_persistent {
                self.persist_custom(
                    KIND_CLUSTER_SETTINGS,
                    CLUSTER_SETTINGS_PERSISTENT_ID,
                    cluster_settings_to_json(&next_settings.persistent),
                )?;
            }
            if next_settings.transient != base_transient {
                if next_settings.transient.is_empty() {
                    self.remove_custom(KIND_CLUSTER_SETTINGS, CLUSTER_SETTINGS_TRANSIENT_ID)?;
                } else {
                    self.persist_custom(
                        KIND_CLUSTER_SETTINGS,
                        CLUSTER_SETTINGS_TRANSIENT_ID,
                        cluster_settings_to_json(&next_settings.transient),
                    )?;
                }
            }
        }
        Ok(SettingsUpdate {
            settings: next_settings,
            persistent: persistent_changes,
            transient: transient_changes,
        })
    }

    /// Makes the settings of the cluster state the settings of this node.
    pub(crate) fn install_cluster_settings(
        &self,
        persistent: BTreeMap<String, String>,
        transient: BTreeMap<String, String>,
    ) {
        let mut guard = self
            .cluster_settings
            .write()
            .unwrap_or_else(|p| p.into_inner());
        let next = ClusterSettings {
            persistent,
            transient,
        };
        if *guard == next {
            return;
        }
        let before = std::mem::replace(&mut *guard, next);
        let snapshot = guard.clone();
        drop(guard);
        self.apply_runtime_settings(&before, &snapshot);
    }

    /// Hands the settings that live in other components over to them. Only the settings whose
    /// value changed are written.
    fn apply_runtime_settings(&self, before: &ClusterSettings, after: &ClusterSettings) {
        let changed = |key: &str| effective_text(before, key) != effective_text(after, key);
        let flag = |key: &str, default: bool| {
            effective_text(after, key)
                .and_then(|text| text.trim().parse::<bool>().ok())
                .unwrap_or(default)
        };
        let total_mem = quorix_common::detect_memory_limit_bytes();
        let enabled_key = "knn.memory.circuit_breaker.enabled";
        let limit_key = "knn.memory.circuit_breaker.limit";
        let expiry_key = "knn.cache.item.expiry.enabled";
        let threads_key = "knn.algo_param.index_thread_qty";
        let enabled = changed(enabled_key).then(|| flag(enabled_key, true));
        let expiry = changed(expiry_key).then(|| flag(expiry_key, false));
        let limit = changed(limit_key).then(|| {
            effective_text(after, limit_key)
                .and_then(|text| quorix_index::parse_knn_memory_limit(text.trim(), total_mem).ok())
                .unwrap_or_else(|| {
                    quorix_common::MemoryBudget::from_total_bytes(
                        total_mem,
                        quorix_common::MemoryProfile::Balanced,
                    )
                    .knn_bytes
                })
        });
        let threads = changed(threads_key).then(|| {
            effective_text(after, threads_key)
                .and_then(|text| text.trim().parse::<u32>().ok())
                .unwrap_or_else(quorix_index::default_knn_index_thread_qty)
        });
        if enabled.is_some() || limit.is_some() || expiry.is_some() || threads.is_some() {
            self.knn_cache
                .update_config(enabled, limit, expiry, threads);
        }
        let rate_key = "script.max_compilations_rate";
        if changed(rate_key) {
            let setting = effective_text(after, rate_key)
                .and_then(|text| {
                    quorix_search::quorix_painless::ScriptCompilationRateSetting::parse(&text).ok()
                })
                .unwrap_or_default();
            self.script_cache.set_rate_limit_setting(setting);
        }
        if changed(MAX_OPEN_SCROLL_CONTEXT)
            && let Some(limit) = effective_i64(after, MAX_OPEN_SCROLL_CONTEXT)
        {
            self.search_contexts
                .set_max_open_scroll_contexts(usize::try_from(limit).unwrap_or(0));
        }
        let remote_changed = before
            .persistent
            .iter()
            .filter(|(k, _)| k.starts_with("cluster.remote."))
            .ne(after
                .persistent
                .iter()
                .filter(|(k, _)| k.starts_with("cluster.remote.")))
            || before
                .transient
                .iter()
                .filter(|(k, _)| k.starts_with("cluster.remote."))
                .ne(after
                    .transient
                    .iter()
                    .filter(|(k, _)| k.starts_with("cluster.remote.")));
        if remote_changed {
            crate::remote_clusters::sync_from_settings(
                &self.remote_clusters,
                &self.remote_cluster_runtime,
                after,
            );
        }
        if crate::ml_runtime::ml_settings_changed(before, after) {
            self.ml_runtime.sync_from_cluster_settings(after);
        }
    }

    /// The effective text of the setting `key`: transient, else persistent, else the default.
    pub(crate) fn cluster_setting(&self, key: &str) -> Option<String> {
        let settings = self
            .cluster_settings
            .read()
            .unwrap_or_else(|p| p.into_inner());
        effective_text(&settings, key)
    }

    pub(crate) fn cluster_flag(&self, key: &str) -> bool {
        self.cluster_setting(key).as_deref() == Some("true")
    }

    /// A time setting in milliseconds; negative for `-1`.
    pub(crate) fn cluster_time_ms(&self, key: &str) -> Option<i64> {
        let text = self.cluster_setting(key)?;
        parse_time_value(&text, key)
            .ok()
            .map(|value| value.millis())
    }

    /// `DestructiveOperations#failDestructive` for the comma separated names of a request.
    pub(crate) fn fail_destructive(&self, expression: &str) -> QuorixResult<()> {
        if !self.cluster_flag(DESTRUCTIVE_REQUIRES_NAME) {
            return Ok(());
        }
        let wildcard = expression
            .split(',')
            .filter(|name| !name.is_empty())
            .any(|name| name == "_all" || name.contains('*'));
        if wildcard || expression.is_empty() {
            return Err(illegal(
                "Wildcard expressions or all indices are not allowed".to_owned(),
            ));
        }
        Ok(())
    }

    /// `AutoCreateIndex#shouldAutoCreate` for an index that does not exist, read from the
    /// latest committed cluster state.
    pub(crate) fn check_auto_create(&self, index: &str) -> QuorixResult<()> {
        self.check_auto_create_in_state(&self.store.current_state(), index)
    }

    /// Reads the effective `action.auto_create_index` policy from `state` and this node's default.
    pub fn auto_create_policy(&self, state: &ClusterState) -> QuorixResult<AutoCreatePolicy> {
        let node_default = self
            .node_auto_create_index
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .clone();
        AutoCreatePolicy::from_state(state, node_default.as_deref())
    }

    /// `AutoCreateIndex#shouldAutoCreate` evaluated against `state` and this node's default.
    pub fn check_auto_create_in_state(
        &self,
        state: &ClusterState,
        index: &str,
    ) -> QuorixResult<()> {
        self.auto_create_policy(state)?.check(index)
    }

    /// Replicas of a new index that names no number: `cluster.default_number_of_replicas`.
    pub(crate) fn default_replicas(&self) -> u32 {
        let settings = self
            .cluster_settings
            .read()
            .unwrap_or_else(|p| p.into_inner());
        effective_i64(&settings, DEFAULT_REPLICAS)
            .and_then(|n| u32::try_from(n).ok())
            .unwrap_or(1)
    }

    /// `ShardLimitValidator#checkShardLimit` for `new_shards` shards that would be opened. The
    /// node is the only data node.
    pub(crate) fn check_shard_limit(&self, names: &[&str], new_shards: u64) -> QuorixResult<()> {
        let (per_node, per_cluster, ignore_dot) = {
            let settings = self
                .cluster_settings
                .read()
                .unwrap_or_else(|p| p.into_inner());
            (
                effective_i64(&settings, MAX_SHARDS_PER_NODE).unwrap_or(1000),
                effective_i64(&settings, MAX_SHARDS_PER_CLUSTER).unwrap_or(-1),
                effective_text(&settings, IGNORE_DOT_INDEXES).as_deref() == Some("true"),
            )
        };
        if ignore_dot
            && names
                .iter()
                .all(|name| name.starts_with('.') && !name.starts_with(".ds-"))
        {
            return Ok(());
        }
        let state = self.metadata_store().current_state();
        let open: u64 = state
            .indices
            .iter()
            .filter(|(_, meta)| !crate::indices_ops::is_index_closed(meta))
            .map(|(_, meta)| {
                u64::from(meta.settings.number_of_shards)
                    * (1 + u64::from(meta.settings.number_of_replicas))
            })
            .sum();
        let computed = per_node.min(i64::from(i32::MAX));
        let allowed = if per_cluster == -1 {
            computed
        } else {
            per_cluster.min(computed)
        };
        let allowed = u64::try_from(allowed).unwrap_or(0);
        if open + new_shards > allowed {
            return Err(QuorixError::IndexRuleViolation {
                reason: format!(
                    "Validation Failed: 1: this action would add [{new_shards}] total LOCAL_ONLY \
                     shards, but this cluster currently has [{open}]/[{allowed}] maximum \
                     LOCAL_ONLY shards open;"
                ),
            });
        }
        Ok(())
    }

    /// What `field` is in the first of the `targets` that maps it.
    pub(crate) fn field_kind_sec(
        &self,
        targets: &[String],
        field: &str,
        sec: &quorix_common::SecurityContext,
    ) -> crate::search_limits::FieldKind {
        use crate::search_limits::FieldKind;
        for index in targets {
            let Ok(meta) = self.index_metadata_from_state(index) else {
                continue;
            };
            let rules = crate::field_rules::FieldRules::for_index(self, sec, index);
            let visible = rules.visible_mapping(&meta.mapping);
            if visible.as_mapping().get_field_path(field).is_some() {
                return self.field_kind(std::slice::from_ref(index), field);
            }
        }
        FieldKind::Other
    }

    pub(crate) fn field_kind(
        &self,
        targets: &[String],
        field: &str,
    ) -> crate::search_limits::FieldKind {
        use crate::search_limits::FieldKind;
        use quorix_common::FieldType;
        for index in targets {
            let Ok(meta) = self.index_metadata_from_state(index) else {
                continue;
            };
            let Some(mapping) = meta.mapping.get_field_path(field) else {
                continue;
            };
            return match mapping.field_type {
                FieldType::Text | FieldType::MatchOnlyText | FieldType::SearchAsYouType => {
                    let prefixes =
                        quorix_index::field_params(mapping)
                            .index_prefixes
                            .and_then(|p| {
                                Some((
                                    usize::try_from(p.min_chars).ok()?,
                                    usize::try_from(p.max_chars).ok()?,
                                ))
                            });
                    FieldKind::Text(prefixes)
                }
                FieldType::Keyword => FieldKind::Keyword,
                FieldType::Wildcard => FieldKind::Wildcard,
                FieldType::FlatObject => FieldKind::FlatObject,
                _ => FieldKind::Other,
            };
        }
        FieldKind::Other
    }

    /// Whether `search.allow_expensive_queries` lets expensive queries run.
    pub(crate) fn allow_expensive_queries(&self) -> bool {
        self.cluster_setting(ALLOW_EXPENSIVE_QUERIES).as_deref() != Some("false")
    }

    /// `search.default_search_timeout`; `None` for no timeout.
    pub(crate) fn default_search_timeout(&self) -> Option<std::time::Duration> {
        let millis = self.cluster_time_ms(DEFAULT_SEARCH_TIMEOUT)?;
        u64::try_from(millis)
            .ok()
            .map(std::time::Duration::from_millis)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn set(items: &[(&str, &str)]) -> Vec<(String, Option<String>)> {
        items
            .iter()
            .map(|(k, v)| ((*k).to_owned(), Some((*v).to_owned())))
            .collect()
    }

    fn reason(result: QuorixResult<()>) -> String {
        match result {
            Err(QuorixError::IllegalArgument { reason }) => reason,
            other => panic!("expected an illegal argument, got {other:?}"),
        }
    }

    #[test]
    fn table_is_sorted_without_duplicates() {
        for pair in table::SPECS.windows(2) {
            assert!(
                pair[0].key < pair[1].key,
                "{} / {}",
                pair[0].key,
                pair[1].key
            );
        }
    }

    #[test]
    fn keys_resolve_to_settings_families_and_plugins() {
        assert!(matches!(lookup("cluster.max_shards_per_node"), Some(Known::Core(s)) if s.dynamic));
        assert!(matches!(lookup("cluster.name"), Some(Known::Core(s)) if !s.dynamic));
        assert!(matches!(
            lookup("cluster.remote.east.seeds"),
            Some(Known::Core(_))
        ));
        assert!(matches!(
            lookup("cluster.routing.allocation.require._name"),
            Some(Known::Core(_))
        ));
        assert!(matches!(
            lookup("knn.cache.item.expiry.enabled"),
            Some(Known::Plugin)
        ));
        assert!(lookup("cluster.max_shards_per_nod").is_none());
        assert!(lookup("cluster.remote.seeds").is_none());
    }

    #[test]
    fn values_fail_with_the_messages_of_the_setting_classes() {
        let int = Kind::Int(1, i64::from(i32::MAX));
        assert_eq!(
            reason(check_value("k", int, "0")),
            "Failed to parse value [0] for setting [k] must be >= 1"
        );
        assert_eq!(
            reason(check_value("k", int, "x")),
            "Failed to parse value [x] for setting [k]"
        );
        assert_eq!(
            reason(check_value("k", Kind::Double(5e-324, f64::MAX), "0")),
            "Failed to parse value [0] for setting [k] must be >= 4.9E-324"
        );
        assert_eq!(
            reason(check_value("k", Kind::Time("0ms"), "-1")),
            "failed to parse value [-1] for setting [k], must be >= [0ms]"
        );
        assert_eq!(
            reason(check_value("k", Kind::Bytes, "12")),
            "failed to parse setting [k] with value [12] as a size in bytes: unit is missing or unrecognized"
        );
        assert_eq!(
            reason(check_value("k", Kind::Memory, "101%")),
            "percentage should be in [0-100], got [101]"
        );
        assert!(check_value("k", Kind::Time("0ms"), "5s").is_ok());
        assert!(check_value("k", Kind::Memory, "30%").is_ok());
        assert!(check_value("k", Kind::Bytes, "-1").is_ok());
    }

    #[test]
    fn auto_create_value_is_a_flag_or_a_list_of_patterns() {
        assert!(matches!(
            parse_auto_create("false"),
            Ok(AutoCreate::Enabled(false))
        ));
        assert!(
            matches!(parse_auto_create(""), Ok(AutoCreate::Patterns(rules)) if rules.is_empty())
        );
        match parse_auto_create("+a*, -b*,c") {
            Ok(AutoCreate::Patterns(rules)) => assert_eq!(
                rules,
                vec![
                    ("a*".to_owned(), true),
                    ("b*".to_owned(), false),
                    ("c".to_owned(), true)
                ]
            ),
            _ => panic!("patterns expected"),
        }
        assert_eq!(
            reason(parse_auto_create("a,-").map(|_| ())),
            "Can't parse [a,-] for setting [action.auto_create_index] must contain an index name after [-]"
        );
    }

    #[test]
    fn transient_wins_and_resets_fall_back_to_the_default() {
        let engine = SingleNodeEngine::new().expect("engine");
        assert_eq!(engine.default_search_timeout(), None);
        engine
            .try_update_cluster_settings(
                &set(&[(DEFAULT_SEARCH_TIMEOUT, "5s")]),
                &set(&[(DEFAULT_SEARCH_TIMEOUT, "250ms")]),
            )
            .expect("update");
        assert_eq!(
            engine.default_search_timeout(),
            Some(std::time::Duration::from_millis(250))
        );
        engine
            .try_update_cluster_settings(&[], &[(DEFAULT_SEARCH_TIMEOUT.to_owned(), None)])
            .expect("reset transient");
        assert_eq!(
            engine.default_search_timeout(),
            Some(std::time::Duration::from_secs(5))
        );
        engine
            .try_update_cluster_settings(&[(DEFAULT_SEARCH_TIMEOUT.to_owned(), None)], &[])
            .expect("reset persistent");
        assert_eq!(engine.default_search_timeout(), None);
        assert!(engine.allow_expensive_queries());
    }

    #[test]
    fn replayed_settings_that_cannot_be_read_are_archived() {
        let engine = SingleNodeEngine::new().expect("engine");
        let stored = BTreeMap::from([
            ("search.max_buckets".to_owned(), "\"1234\"".to_owned()),
            ("gone.setting".to_owned(), "\"x\"".to_owned()),
            ("cluster.max_shards_per_node".to_owned(), "0".to_owned()),
        ]);
        engine
            .persist_custom(
                crate::durable_state::KIND_CLUSTER_SETTINGS,
                crate::durable_state::CLUSTER_SETTINGS_PERSISTENT_ID,
                crate::durable_state::cluster_settings_to_json(&stored),
            )
            .expect("stored");
        let settings = engine.cluster_settings();
        let keys: Vec<&str> = settings.persistent.keys().map(String::as_str).collect();
        assert_eq!(
            keys,
            [
                "archived.cluster.max_shards_per_node",
                "archived.gone.setting",
                "search.max_buckets"
            ]
        );
        engine
            .try_update_cluster_settings(&[("archived.*".to_owned(), None)], &[])
            .expect("archived keys can be removed");
        assert_eq!(engine.cluster_settings().persistent.len(), 1);
    }
}
