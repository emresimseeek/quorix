//! Allocation rules of OpenSearch that do not depend on where copies are: the `enable`
//! switches, the `require`, `include` and `exclude` node filters, the per node limits and
//! `auto_expand_replicas`.
//!
//! The planner of the cluster state and the ledger of a lone node use the same functions, so
//! both read a setting the same way.

#![deny(unsafe_code)]

use std::collections::BTreeMap;

use super::cluster::ClusterNode;
use super::state::ClusterState;
use super::templates::wildcard_match;

/// `cluster.routing.allocation.enable`.
pub const CLUSTER_ENABLE: &str = "cluster.routing.allocation.enable";
/// `index.routing.allocation.enable`.
pub const INDEX_ENABLE: &str = "index.routing.allocation.enable";
/// `cluster.routing.allocation.total_shards_per_node`.
pub const CLUSTER_PER_NODE: &str = "cluster.routing.allocation.total_shards_per_node";
/// `cluster.routing.allocation.total_primary_shards_per_node`.
pub const CLUSTER_PRIMARIES_PER_NODE: &str =
    "cluster.routing.allocation.total_primary_shards_per_node";
/// `index.routing.allocation.total_shards_per_node`.
pub const INDEX_PER_NODE: &str = "index.routing.allocation.total_shards_per_node";
/// `index.routing.allocation.total_primary_shards_per_node`.
pub const INDEX_PRIMARIES_PER_NODE: &str = "index.routing.allocation.total_primary_shards_per_node";
/// `index.auto_expand_replicas`.
pub const AUTO_EXPAND: &str = "index.auto_expand_replicas";
/// `cluster.routing.rebalance.enable`.
pub const CLUSTER_REBALANCE_ENABLE: &str = "cluster.routing.rebalance.enable";
/// `index.routing.rebalance.enable`.
pub const INDEX_REBALANCE_ENABLE: &str = "index.routing.rebalance.enable";
/// `cluster.routing.allocation.allow_rebalance`.
pub const ALLOW_REBALANCE: &str = "cluster.routing.allocation.allow_rebalance";
/// `cluster.routing.allocation.cluster_concurrent_rebalance`.
pub const CONCURRENT_REBALANCE: &str = "cluster.routing.allocation.cluster_concurrent_rebalance";
/// `cluster.routing.allocation.balance.shard`.
pub const BALANCE_SHARD: &str = "cluster.routing.allocation.balance.shard";
/// `cluster.routing.allocation.balance.index`.
pub const BALANCE_INDEX: &str = "cluster.routing.allocation.balance.index";
/// `cluster.routing.allocation.balance.threshold`.
pub const BALANCE_THRESHOLD: &str = "cluster.routing.allocation.balance.threshold";
/// `cluster.routing.allocation.balance.prefer_primary`.
pub const BALANCE_PREFER_PRIMARY: &str = "cluster.routing.allocation.balance.prefer_primary";

/// Value of `cluster.routing.allocation.enable` and its index counterpart.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Enable {
    /// Everything may be allocated.
    All,
    /// Only primaries.
    Primaries,
    /// Only primaries of new indices.
    NewPrimaries,
    /// Nothing.
    None,
}

/// Reads an `enable` value; an unknown text counts as `all`.
#[must_use]
pub fn parse_enable(text: &str) -> Enable {
    match text.trim().to_ascii_lowercase().as_str() {
        "none" => Enable::None,
        "primaries" => Enable::Primaries,
        "new_primaries" => Enable::NewPrimaries,
        _ => Enable::All,
    }
}

/// Value of `cluster.routing.rebalance.enable` and its index counterpart.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RebalanceEnable {
    /// Every copy may move.
    All,
    /// Only copies that hold the primary.
    Primaries,
    /// Only copies that hold replicas.
    Replicas,
    /// Nothing moves.
    None,
}

/// Reads a rebalance `enable` value; an unknown text counts as `all`.
#[must_use]
pub fn parse_rebalance_enable(text: &str) -> RebalanceEnable {
    match text.trim().to_ascii_lowercase().as_str() {
        "none" => RebalanceEnable::None,
        "primaries" => RebalanceEnable::Primaries,
        "replicas" => RebalanceEnable::Replicas,
        _ => RebalanceEnable::All,
    }
}

impl RebalanceEnable {
    /// Whether a copy that holds the primary (`primary`) or a replica may move.
    #[must_use]
    pub fn allows(self, primary: bool) -> bool {
        match self {
            Self::All => true,
            Self::Primaries => primary,
            Self::Replicas => !primary,
            Self::None => false,
        }
    }
}

/// Value of `cluster.routing.allocation.allow_rebalance`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AllowRebalance {
    /// Always.
    Always,
    /// When every primary is active.
    IndicesPrimariesActive,
    /// When every copy is active.
    IndicesAllActive,
}

/// Reads `allow_rebalance`; an unknown text counts as the default.
#[must_use]
pub fn parse_allow_rebalance(text: &str) -> AllowRebalance {
    match text.trim().to_ascii_lowercase().as_str() {
        "always" => AllowRebalance::Always,
        "indices_primaries_active" | "indicesprimariesactive" => {
            AllowRebalance::IndicesPrimariesActive
        }
        _ => AllowRebalance::IndicesAllActive,
    }
}

/// A setting of the index: created with the `index.` prefix, updated without it.
#[must_use]
pub fn lookup<'a>(extra: &'a BTreeMap<String, String>, key: &str) -> Option<&'a String> {
    extra
        .get(key)
        .or_else(|| extra.get(key.strip_prefix("index.").unwrap_or(key)))
}

/// `attribute -> values` of one family of filters; the `_tier` filters belong to other deciders.
pub type Filters = BTreeMap<String, Vec<String>>;

/// Reads the filters whose key starts with `prefix`.
pub fn read_filters(prefix: &str, entries: impl Iterator<Item = (String, String)>) -> Filters {
    let mut out = Filters::new();
    for (key, value) in entries {
        let Some(attribute) = key.strip_prefix(prefix) else {
            continue;
        };
        if attribute.starts_with("_tier") {
            continue;
        }
        let values: Vec<String> = value
            .split(',')
            .map(str::trim)
            .filter(|v| !v.is_empty())
            .map(str::to_owned)
            .collect();
        if !values.is_empty() {
            out.insert(attribute.to_owned(), values);
        }
    }
    out
}

/// The host part of an `host:port` address.
#[must_use]
pub fn host_of(addr: &str) -> &str {
    let host = addr.rsplit_once(':').map_or(addr, |(host, _)| host);
    let host = host.trim_start_matches('[').trim_end_matches(']');
    if host.is_empty() { "127.0.0.1" } else { host }
}

/// What the filters can see of a node.
#[derive(Debug, Clone)]
pub struct NodeFacts {
    /// Node id.
    pub id: String,
    /// Node name.
    pub name: String,
    /// Host of the node.
    pub host: String,
    /// Address of the node.
    pub ip: String,
    /// Attributes of the node.
    pub attributes: BTreeMap<String, String>,
}

impl NodeFacts {
    /// The facts of a cluster node.
    #[must_use]
    pub fn of(node: &ClusterNode) -> Self {
        let host = host_of(&node.http_addr).to_owned();
        Self {
            id: node.id.as_str().to_owned(),
            name: node.name.clone(),
            ip: host.clone(),
            host,
            attributes: node.attributes.clone(),
        }
    }
}

/// `DiscoveryNodeFilters#match`: `and` for the `require` filters, otherwise a match of any value
/// of any attribute is enough.
#[must_use]
pub fn node_matches(filters: &Filters, and: bool, node: &NodeFacts) -> bool {
    for (attribute, values) in filters {
        let text_matches = |candidates: &[&str]| -> Vec<bool> {
            values
                .iter()
                .map(|v| candidates.iter().any(|c| wildcard_match(v, c)))
                .collect()
        };
        let verdicts: Vec<bool> = match attribute.as_str() {
            "_ip" | "_host_ip" | "_publish_ip" => {
                let any = text_matches(&[&node.ip]).into_iter().any(|m| m);
                if and {
                    if any {
                        continue;
                    }
                    return false;
                }
                if any {
                    return true;
                }
                continue;
            }
            "_host" => text_matches(&[&node.host]),
            "_id" => values.iter().map(|v| *v == node.id).collect(),
            "_name" | "name" => text_matches(&[&node.name]),
            other => {
                let Some(actual) = node.attributes.get(other) else {
                    if and {
                        return false;
                    }
                    continue;
                };
                text_matches(&[actual])
            }
        };
        if and {
            if verdicts.iter().any(|m| !m) {
                return false;
            }
        } else if verdicts.iter().any(|m| *m) {
            return true;
        }
    }
    and
}

/// `attribute:"v1 OR v2",...` as `DiscoveryNodeFilters` prints its filters.
#[must_use]
pub fn filters_text(filters: &Filters, and: bool) -> String {
    let joiner = if and { " AND " } else { " OR " };
    filters
        .iter()
        .map(|(attribute, values)| format!("{attribute}:\"{}\"", values.join(joiner)))
        .collect::<Vec<_>>()
        .join(",")
}

/// A cluster setting as the text it reads: a list is joined with commas.
fn joined(raw: &str) -> String {
    use serde_json::Value;
    let text = |value: &Value| match value {
        Value::String(s) => s.clone(),
        other => other.to_string(),
    };
    match serde_json::from_str::<Value>(raw) {
        Ok(Value::Array(items)) => items.iter().map(text).collect::<Vec<_>>().join(","),
        Ok(value) => text(&value),
        Err(_) => raw.to_owned(),
    }
}

/// The routing settings of the cluster (`cluster.routing.*`), `transient` over `persistent`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AllocationSettings {
    values: BTreeMap<String, String>,
}

const ROUTING_PREFIX: &str = "cluster.routing.";

impl AllocationSettings {
    /// Reads the routing settings out of the stored settings maps.
    #[must_use]
    pub fn from_maps(
        persistent: &BTreeMap<String, String>,
        transient: &BTreeMap<String, String>,
    ) -> Self {
        let mut values = BTreeMap::new();
        for map in [persistent, transient] {
            for (key, raw) in map {
                if key.starts_with(ROUTING_PREFIX) {
                    values.insert(key.clone(), joined(raw));
                }
            }
        }
        Self { values }
    }

    /// Reads the routing settings out of the settings documents of the cluster state.
    #[must_use]
    pub fn from_state(state: &ClusterState) -> Self {
        let parse = |id: &str| -> BTreeMap<String, String> {
            state
                .custom_value("cluster_settings", id)
                .and_then(|raw| serde_json::from_str(raw).ok())
                .unwrap_or_default()
        };
        Self::from_maps(&parse("persistent"), &parse("transient"))
    }

    /// The value of a key, as text.
    #[must_use]
    pub fn get(&self, key: &str) -> Option<&str> {
        self.values.get(key).map(String::as_str)
    }

    /// The integer of a key, `-1` when it is missing or not a number.
    #[must_use]
    pub fn int(&self, key: &str) -> i64 {
        int_setting(self.get(key))
    }

    /// The non-negative finite float of a key, `None` when missing or invalid.
    #[must_use]
    pub fn float(&self, key: &str) -> Option<f64> {
        let value = self.get(key)?.trim().parse::<f64>().ok()?;
        (value.is_finite() && value >= 0.0).then_some(value)
    }

    /// The boolean of a key, `None` when missing or invalid.
    #[must_use]
    pub fn bool(&self, key: &str) -> Option<bool> {
        match self.get(key)?.trim().to_ascii_lowercase().as_str() {
            "true" => Some(true),
            "false" => Some(false),
            _ => None,
        }
    }

    fn entries(&self, prefix: &str) -> impl Iterator<Item = (String, String)> + '_ {
        let prefix = prefix.to_owned();
        self.values
            .iter()
            .filter(move |(key, _)| key.starts_with(&prefix))
            .map(|(key, value)| (key.clone(), value.clone()))
    }
}

/// An integer setting, `-1` when it is missing or not a number.
#[must_use]
pub fn int_setting(text: Option<&str>) -> i64 {
    text.and_then(|t| t.trim().parse::<i64>().ok())
        .unwrap_or(-1)
}

/// The `require`, `include` and `exclude` filters of one scope.
#[derive(Debug, Clone, Default)]
pub struct FilterSet {
    scope: &'static str,
    require: Filters,
    include: Filters,
    exclude: Filters,
}

impl FilterSet {
    /// The filters of the cluster.
    #[must_use]
    pub fn of_cluster(settings: &AllocationSettings) -> Self {
        let read = |family: &str| {
            let key = format!("cluster.routing.allocation.{family}.");
            read_filters(&key, settings.entries(&key))
        };
        Self {
            scope: "cluster",
            require: read("require"),
            include: read("include"),
            exclude: read("exclude"),
        }
    }

    /// The filters of one index, from its settings.
    #[must_use]
    pub fn of_index(extra: &BTreeMap<String, String>) -> Self {
        let read = |family: &str| {
            let prefix = format!("index.routing.allocation.{family}.");
            let bare = format!("routing.allocation.{family}.");
            let mut found = BTreeMap::new();
            for (key, value) in extra {
                if key.starts_with(&prefix) {
                    found.insert(key.clone(), value.clone());
                } else if key.starts_with(&bare) {
                    found.insert(format!("index.{key}"), value.clone());
                }
            }
            read_filters(&prefix, found.into_iter())
        };
        Self {
            scope: "index",
            require: read("require"),
            include: read("include"),
            exclude: read("exclude"),
        }
    }

    /// Whether no filter is set.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.require.is_empty() && self.include.is_empty() && self.exclude.is_empty()
    }

    /// Why the filters refuse `node`, in the words of the filter decider.
    #[must_use]
    pub fn refusal(&self, node: &NodeFacts) -> Option<String> {
        let scope = self.scope;
        for (and, family, filters) in [
            (true, "require", &self.require),
            (false, "include", &self.include),
            (false, "exclude", &self.exclude),
        ] {
            if filters.is_empty() {
                continue;
            }
            let matched = node_matches(filters, and, node);
            let text = filters_text(filters, and);
            let key = format!("{scope}.routing.allocation.{family}");
            if family == "exclude" {
                if matched {
                    return Some(format!(
                        "node matches {scope} setting [{key}] filters [{text}]"
                    ));
                }
            } else if !matched {
                // The decider words the include filter of the cluster without "match".
                let verb = if scope == "cluster" && family == "include" {
                    "node does not"
                } else {
                    "node does not match"
                };
                return Some(format!("{verb} {scope} setting [{key}] filters [{text}]"));
            }
        }
        None
    }

    /// Whether the filters let `node` hold a copy.
    #[must_use]
    pub fn allows(&self, node: &NodeFacts) -> bool {
        self.refusal(node).is_none()
    }
}

/// Why the allocation filters refuse `node`: the filters of the index first, then the ones of the
/// cluster.
#[must_use]
pub fn filter_refusal(
    index_extra: &BTreeMap<String, String>,
    cluster: &AllocationSettings,
    node: &NodeFacts,
) -> Option<String> {
    FilterSet::of_index(index_extra)
        .refusal(node)
        .or_else(|| FilterSet::of_cluster(cluster).refusal(node))
}

/// The number of replicas `index.auto_expand_replicas` asks for when `matching` data nodes may
/// hold a copy; `None` when the setting is off or leaves the count alone.
#[must_use]
pub fn auto_expand_replicas(extra: &BTreeMap<String, String>, matching: usize) -> Option<u32> {
    let raw = lookup(extra, AUTO_EXPAND)?.trim();
    let (min, max) = raw.split_once('-')?;
    let min: i64 = min.trim().parse().ok()?;
    let max: i64 = if max.trim() == "all" {
        i64::from(i32::MAX)
    } else {
        max.trim().parse().ok()?
    };
    let matching = i64::try_from(matching).unwrap_or(i64::MAX);
    let ceiling = max.min(matching - 1);
    let mut replicas = matching - 1;
    if replicas < min {
        replicas = min;
    } else if replicas > ceiling {
        replicas = ceiling;
    }
    if replicas >= min && replicas <= ceiling {
        u32::try_from(replicas).ok()
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn node() -> NodeFacts {
        NodeFacts {
            id: "id-1".to_owned(),
            name: "node-a".to_owned(),
            host: "10.0.0.1".to_owned(),
            ip: "10.0.0.1".to_owned(),
            attributes: BTreeMap::from([("rack".to_owned(), "r1".to_owned())]),
        }
    }

    fn filters(items: &[(&str, &str)]) -> Filters {
        read_filters(
            "p.",
            items
                .iter()
                .map(|(k, v)| (format!("p.{k}"), (*v).to_owned())),
        )
    }

    #[test]
    fn require_needs_every_value_and_attribute() {
        let me = node();
        assert!(node_matches(&filters(&[("_name", "node-*")]), true, &me));
        assert!(!node_matches(&filters(&[("_name", "other")]), true, &me));
        assert!(!node_matches(&filters(&[("rack", "r2")]), true, &me));
        assert!(!node_matches(&filters(&[("zone", "z1")]), true, &me));
        assert!(!node_matches(
            &filters(&[("_name", "node-a,node-b")]),
            true,
            &me
        ));
    }

    #[test]
    fn include_and_exclude_need_one_value() {
        let me = node();
        assert!(node_matches(&filters(&[("_name", "x,node-a")]), false, &me));
        assert!(!node_matches(&filters(&[("rack", "r2")]), false, &me));
        assert!(node_matches(&filters(&[("_ip", "10.0.*")]), false, &me));
        assert!(!node_matches(&filters(&[("_id", "id-2")]), false, &me));
    }

    #[test]
    fn a_refusing_filter_is_worded_like_the_filter_decider() {
        let me = node();
        let extra = |k: &str, v: &str| BTreeMap::from([(k.to_owned(), v.to_owned())]);
        let cluster = AllocationSettings::default();
        assert_eq!(
            filter_refusal(
                &extra("index.routing.allocation.require._name", "other"),
                &cluster,
                &me
            )
            .as_deref(),
            Some(
                "node does not match index setting [index.routing.allocation.require] filters [_name:\"other\"]"
            )
        );
        // An update keeps the key without the prefix; it counts the same.
        assert_eq!(
            filter_refusal(
                &extra("routing.allocation.exclude._name", "node-a,x"),
                &cluster,
                &me
            )
            .as_deref(),
            Some(
                "node matches index setting [index.routing.allocation.exclude] filters [_name:\"node-a OR x\"]"
            )
        );
        assert!(
            filter_refusal(
                &extra("index.routing.allocation.require._name", "node-a"),
                &cluster,
                &me
            )
            .is_none()
        );
        let from_cluster = AllocationSettings::from_maps(
            &BTreeMap::from([(
                "cluster.routing.allocation.exclude._name".to_owned(),
                "[\"node-a\",\"b\"]".to_owned(),
            )]),
            &BTreeMap::new(),
        );
        assert!(filter_refusal(&BTreeMap::new(), &from_cluster, &me).is_some());
    }

    #[test]
    fn a_setting_is_found_with_and_without_the_prefix() {
        let extra = BTreeMap::from([("routing.allocation.enable".to_owned(), "none".to_owned())]);
        assert_eq!(
            lookup(&extra, INDEX_ENABLE).map(String::as_str),
            Some("none")
        );
        let extra = BTreeMap::from([(INDEX_ENABLE.to_owned(), "all".to_owned())]);
        assert_eq!(
            lookup(&extra, INDEX_ENABLE).map(String::as_str),
            Some("all")
        );
    }

    #[test]
    fn transient_settings_win_over_persistent_ones() {
        let persistent = BTreeMap::from([(CLUSTER_ENABLE.to_owned(), "none".to_owned())]);
        let transient = BTreeMap::from([(CLUSTER_ENABLE.to_owned(), "primaries".to_owned())]);
        let settings = AllocationSettings::from_maps(&persistent, &transient);
        assert_eq!(settings.get(CLUSTER_ENABLE), Some("primaries"));
        assert_eq!(settings.int(CONCURRENT_REBALANCE), -1);
    }

    #[test]
    fn auto_expand_follows_the_matching_data_nodes() {
        let extra = |v: &str| BTreeMap::from([(AUTO_EXPAND.to_owned(), v.to_owned())]);
        assert_eq!(auto_expand_replicas(&extra("0-1"), 1), Some(0));
        assert_eq!(auto_expand_replicas(&extra("0-all"), 1), Some(0));
        assert_eq!(auto_expand_replicas(&extra("1-all"), 1), None);
        assert_eq!(auto_expand_replicas(&extra("1-all"), 2), Some(1));
        assert_eq!(auto_expand_replicas(&extra("0-all"), 4), Some(3));
        assert_eq!(auto_expand_replicas(&extra("0-2"), 4), Some(2));
        assert_eq!(auto_expand_replicas(&extra("false"), 1), None);
        assert_eq!(auto_expand_replicas(&BTreeMap::new(), 1), None);
        assert_eq!(auto_expand_replicas(&extra("0-all"), 0), None);
    }
}
