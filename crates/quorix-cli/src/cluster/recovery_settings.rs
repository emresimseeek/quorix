//! The dynamic cluster settings that steer recoveries, read from the settings the engine holds.

use std::collections::BTreeMap;

use quorix_http::ClusterSettings;
use quorix_index::parse_byte_size;

use super::recovery::RecoverySettings;

/// `cluster.routing.allocation.enable`.
pub const KEY_ALLOCATION_ENABLE: &str = "cluster.routing.allocation.enable";
/// `cluster.routing.allocation.node_concurrent_recoveries`.
pub const KEY_CONCURRENT_RECOVERIES: &str = "cluster.routing.allocation.node_concurrent_recoveries";
/// `indices.recovery.max_bytes_per_sec`.
pub const KEY_MAX_BYTES_PER_SEC: &str = "indices.recovery.max_bytes_per_sec";

/// Most recoveries a node may run at the same time whatever the setting says.
const MAX_CONCURRENT_RECOVERIES: usize = 64;

/// What `cluster.routing.allocation.enable` allows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AllocationEnable {
    /// Every kind of allocation (the default).
    All,
    /// Primaries only.
    Primaries,
    /// Primaries of new indices only.
    NewPrimaries,
    /// Nothing.
    None,
}

impl AllocationEnable {
    /// Parses the value; an unknown one counts as the default, as the setting is validated when
    /// it is put.
    #[must_use]
    pub fn parse(text: &str) -> Self {
        match text.trim().to_ascii_lowercase().as_str() {
            "primaries" => Self::Primaries,
            "new_primaries" => Self::NewPrimaries,
            "none" => Self::None,
            _ => Self::All,
        }
    }

    /// Whether a copy that is no primary may be recovered. Recoveries that run are not stopped.
    #[must_use]
    pub const fn allows_replica_recovery(self) -> bool {
        matches!(self, Self::All)
    }
}

/// The settings of one moment.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LiveSettings {
    /// Whether new recoveries of copies may start.
    pub enable: AllocationEnable,
    /// Recoveries at the same time on this node.
    pub concurrent: usize,
    /// Bytes per second for all recoveries of this node, `None` for no limit.
    pub bytes_per_sec: Option<u64>,
}

/// The text of a stored setting value: values are kept as JSON literals.
fn literal_text(raw: &str) -> String {
    match serde_json::from_str::<serde_json::Value>(raw) {
        Ok(serde_json::Value::String(text)) => text,
        Ok(serde_json::Value::Number(number)) => number.to_string(),
        Ok(serde_json::Value::Bool(flag)) => flag.to_string(),
        _ => raw.trim().to_owned(),
    }
}

fn stored(settings: &ClusterSettings, key: &str) -> Option<String> {
    lookup(&settings.transient, key)
        .or_else(|| lookup(&settings.persistent, key))
        .map(literal_text)
}

fn lookup<'a>(map: &'a BTreeMap<String, String>, key: &str) -> Option<&'a str> {
    map.get(key).map(String::as_str)
}

/// `0` and `-1` mean no limit; anything else is a size such as `40mb`. An unreadable value
/// keeps the default.
fn parse_rate(text: &str, default: Option<u64>) -> Option<u64> {
    let text = text.trim();
    if text == "-1" || text == "0" {
        return None;
    }
    parse_byte_size(text).map_or(default, |bytes| (bytes > 0).then_some(bytes))
}

impl LiveSettings {
    /// The effective settings: transient, else persistent, else the defaults of `base`.
    #[must_use]
    pub fn of(settings: &ClusterSettings, base: &RecoverySettings) -> Self {
        let enable = stored(settings, KEY_ALLOCATION_ENABLE)
            .map_or(AllocationEnable::All, |text| AllocationEnable::parse(&text));
        let concurrent = stored(settings, KEY_CONCURRENT_RECOVERIES)
            .and_then(|text| text.trim().parse::<usize>().ok())
            .filter(|count| *count > 0)
            .unwrap_or(base.node_concurrent_recoveries)
            .clamp(1, MAX_CONCURRENT_RECOVERIES);
        let bytes_per_sec = stored(settings, KEY_MAX_BYTES_PER_SEC)
            .map_or(base.max_bytes_per_sec, |text| {
                parse_rate(&text, base.max_bytes_per_sec)
            });
        Self {
            enable,
            concurrent,
            bytes_per_sec,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn settings(persistent: &[(&str, &str)], transient: &[(&str, &str)]) -> ClusterSettings {
        let map = |pairs: &[(&str, &str)]| {
            pairs
                .iter()
                .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
                .collect()
        };
        ClusterSettings {
            persistent: map(persistent),
            transient: map(transient),
        }
    }

    #[test]
    fn nothing_set_gives_the_defaults() {
        let live = LiveSettings::of(&ClusterSettings::default(), &RecoverySettings::default());
        assert_eq!(live.enable, AllocationEnable::All);
        assert_eq!(live.concurrent, 2);
        assert_eq!(live.bytes_per_sec, Some(40 * 1024 * 1024));
    }

    #[test]
    fn transient_wins_over_persistent() {
        let given = settings(
            &[(KEY_ALLOCATION_ENABLE, "\"primaries\"")],
            &[(KEY_ALLOCATION_ENABLE, "\"none\"")],
        );
        let live = LiveSettings::of(&given, &RecoverySettings::default());
        assert_eq!(live.enable, AllocationEnable::None);
        assert!(!live.enable.allows_replica_recovery());
    }

    #[test]
    fn only_all_lets_a_replica_recover() {
        assert!(AllocationEnable::parse("all").allows_replica_recovery());
        assert!(!AllocationEnable::parse("primaries").allows_replica_recovery());
        assert!(!AllocationEnable::parse("new_primaries").allows_replica_recovery());
        assert!(!AllocationEnable::parse("none").allows_replica_recovery());
    }

    #[test]
    fn the_rate_may_be_given_as_a_size_a_number_or_off() {
        let rate = |value: &str| {
            LiveSettings::of(
                &settings(&[(KEY_MAX_BYTES_PER_SEC, value)], &[]),
                &RecoverySettings::default(),
            )
            .bytes_per_sec
        };
        assert_eq!(rate("\"100mb\""), Some(100 * 1024 * 1024));
        assert_eq!(rate("\"-1\""), None);
        assert_eq!(rate("\"0\""), None);
        assert_eq!(rate("0"), None);
        assert_eq!(rate("\"nonsense\""), Some(40 * 1024 * 1024));
    }

    #[test]
    fn the_number_of_recoveries_is_at_least_one_and_bounded() {
        let count = |value: &str| {
            LiveSettings::of(
                &settings(&[(KEY_CONCURRENT_RECOVERIES, value)], &[]),
                &RecoverySettings::default(),
            )
            .concurrent
        };
        assert_eq!(count("\"4\""), 4);
        assert_eq!(count("4"), 4);
        assert_eq!(count("\"0\""), 2);
        assert_eq!(count("\"abc\""), 2);
        assert_eq!(count("100000"), MAX_CONCURRENT_RECOVERIES);
    }
}
