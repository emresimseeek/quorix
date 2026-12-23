//! Which primaries the node can hold, decided by the allocation settings of OpenSearch: the
//! `enable` switches, the `require`, `include` and `exclude` filters, the limits of shards per
//! node and `auto_expand_replicas`.
//!
//! The node is the only data node, so a shard is either on it or unassigned. A shard that was
//! allocated stays where it is when a setting changes later, as it does in OpenSearch when no
//! other node could take it; only shards that are not yet allocated follow the settings.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::{Arc, Mutex, RwLock};

use quorix_common::{
    ClusterNode, ClusterState, IndexMetadata, IndexUuid, QuorixError, QuorixResult, wildcard_match,
};

use crate::cluster_settings::stored_text;
use crate::engine::{ClusterSettings, SingleNodeEngine};

const CLUSTER_ENABLE: &str = "cluster.routing.allocation.enable";
const INDEX_ENABLE: &str = "index.routing.allocation.enable";
const CLUSTER_PER_NODE: &str = "cluster.routing.allocation.total_shards_per_node";
const CLUSTER_PRIMARIES_PER_NODE: &str = "cluster.routing.allocation.total_primary_shards_per_node";
const INDEX_PER_NODE: &str = "index.routing.allocation.total_shards_per_node";
const INDEX_PRIMARIES_PER_NODE: &str = "index.routing.allocation.total_primary_shards_per_node";
const AUTO_EXPAND: &str = "index.auto_expand_replicas";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Enable {
    All,
    Primaries,
    NewPrimaries,
    None,
}

fn parse_enable(text: &str) -> Enable {
    match text.trim().to_ascii_lowercase().as_str() {
        "none" => Enable::None,
        "primaries" => Enable::Primaries,
        "new_primaries" => Enable::NewPrimaries,
        _ => Enable::All,
    }
}

/// `attribute -> values` of one family of filters; the `_tier` filters belong to other deciders.
type Filters = BTreeMap<String, Vec<String>>;

fn read_filters(prefix: &str, entries: impl Iterator<Item = (String, String)>) -> Filters {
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

/// What the filters can see of a node.
struct NodeFacts {
    id: String,
    name: String,
    host: String,
    ip: String,
    attributes: BTreeMap<String, String>,
}

impl NodeFacts {
    fn of(node: &ClusterNode) -> Self {
        let host = crate::cluster_view::host_of(&node.http_addr).to_owned();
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
fn node_matches(filters: &Filters, and: bool, node: &NodeFacts) -> bool {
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

fn filters_allow(
    index_extra: &BTreeMap<String, String>,
    cluster: &ClusterSettings,
    node: &NodeFacts,
) -> bool {
    let cluster_entries = |family: &str| -> Vec<(String, String)> {
        let prefix = format!("cluster.routing.allocation.{family}.");
        let keys: std::collections::BTreeSet<&String> = cluster
            .persistent
            .keys()
            .chain(cluster.transient.keys())
            .filter(|key| key.starts_with(&prefix))
            .collect();
        keys.into_iter()
            .filter_map(|key| Some((key.clone(), stored_text(cluster, key)?)))
            .collect()
    };
    let index_entries = |family: &str| -> Vec<(String, String)> {
        let prefix = format!("index.routing.allocation.{family}.");
        index_extra
            .iter()
            .filter(|(key, _)| key.starts_with(&prefix))
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect()
    };
    for (and, family) in [(true, "require"), (false, "include"), (false, "exclude")] {
        for (entries, prefix) in [
            (
                cluster_entries(family),
                format!("cluster.routing.allocation.{family}."),
            ),
            (
                index_entries(family),
                format!("index.routing.allocation.{family}."),
            ),
        ] {
            let filters = read_filters(&prefix, entries.into_iter());
            if filters.is_empty() {
                continue;
            }
            let matched = node_matches(&filters, and, node);
            let excluded = family == "exclude";
            if (excluded && matched) || (!excluded && !matched) {
                return false;
            }
        }
    }
    true
}

fn int_setting(text: Option<String>) -> i64 {
    text.and_then(|t| t.trim().parse::<i64>().ok())
        .unwrap_or(-1)
}

/// The number of replicas `index.auto_expand_replicas` asks for on a cluster whose only data
/// node is `node_allowed`; `None` when the setting is off or leaves the count alone.
pub(crate) fn auto_expand_replicas(
    extra: &BTreeMap<String, String>,
    node_allowed: bool,
) -> Option<u32> {
    let raw = extra.get(AUTO_EXPAND)?.trim();
    let (min, max) = raw.split_once('-')?;
    let min: i64 = min.trim().parse().ok()?;
    let max: i64 = if max.trim() == "all" {
        i64::from(i32::MAX)
    } else {
        max.trim().parse().ok()?
    };
    let matching = i64::from(node_allowed);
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

/// Primaries of every index that are allocated to the node.
#[derive(Debug, Default)]
pub(crate) struct Placement {
    version: u64,
    active: HashMap<IndexUuid, Vec<bool>>,
}

impl Placement {
    /// Whether the primary of `shard` is allocated; shards that are not known count as allocated.
    pub(crate) fn primary_active(&self, uuid: IndexUuid, shard: u32) -> bool {
        self.active
            .get(&uuid)
            .and_then(|shards| shards.get(shard as usize))
            .copied()
            .unwrap_or(true)
    }

    /// The shards of an index that are not allocated, or `None` when every one is.
    pub(crate) fn inactive_shards(&self, uuid: IndexUuid) -> Vec<u32> {
        self.active.get(&uuid).map_or_else(Vec::new, |shards| {
            shards
                .iter()
                .enumerate()
                .filter(|(_, active)| !**active)
                .map(|(id, _)| id as u32)
                .collect()
        })
    }

    /// Whether no primary of the index is allocated.
    pub(crate) fn none_active(&self, uuid: IndexUuid) -> bool {
        self.active
            .get(&uuid)
            .is_some_and(|shards| !shards.is_empty() && shards.iter().all(|active| !active))
    }
}

/// Memory of the shards that were allocated, and the answer for the latest state.
#[derive(Debug, Default)]
pub(crate) struct Ledger {
    started_ms: u64,
    current: RwLock<Arc<Placement>>,
    inner: Mutex<Inner>,
}

#[derive(Debug, Default)]
struct Inner {
    /// Indices in the order in which they were first seen, with the primaries that were placed.
    order: Vec<IndexUuid>,
    placed: HashMap<IndexUuid, Vec<bool>>,
    /// Indices that existed when the node started: their primaries come from an existing store.
    restored: HashSet<IndexUuid>,
}

impl Ledger {
    pub(crate) fn new() -> Self {
        Self {
            started_ms: crate::stats_counters::now_epoch_ms(),
            current: RwLock::new(Arc::new(Placement::default())),
            inner: Mutex::new(Inner::default()),
        }
    }
}

fn index_enable(meta: &IndexMetadata) -> Option<Enable> {
    meta.settings
        .extra
        .get(INDEX_ENABLE)
        .map(|v| parse_enable(v))
}

impl Inner {
    fn reconcile(
        &mut self,
        state: &ClusterState,
        cluster: &ClusterSettings,
        node: &NodeFacts,
        started_ms: u64,
    ) -> HashMap<IndexUuid, Vec<bool>> {
        let alive: HashSet<IndexUuid> = state.indices.iter().map(|(uuid, _)| *uuid).collect();
        self.order.retain(|uuid| alive.contains(uuid));
        self.placed.retain(|uuid, _| alive.contains(uuid));
        let mut fresh: Vec<&Arc<IndexMetadata>> = state
            .indices
            .iter()
            .filter(|(uuid, _)| !self.order.contains(uuid))
            .map(|(_, meta)| meta)
            .collect();
        fresh.sort_by(|a, b| a.name.cmp(&b.name));
        for meta in fresh {
            self.order.push(meta.uuid);
            let created: u64 = meta
                .settings
                .extra
                .get("index.creation_date")
                .and_then(|v| v.parse().ok())
                .unwrap_or(0);
            if created < started_ms {
                self.restored.insert(meta.uuid);
            }
            self.placed.insert(
                meta.uuid,
                vec![false; meta.settings.number_of_shards as usize],
            );
        }

        let cluster_enable =
            parse_enable(&stored_text(cluster, CLUSTER_ENABLE).unwrap_or_default());
        let cluster_total = int_setting(stored_text(cluster, CLUSTER_PER_NODE));
        let cluster_primaries = int_setting(stored_text(cluster, CLUSTER_PRIMARIES_PER_NODE));
        let mut on_node: i64 = self
            .placed
            .values()
            .map(|shards| shards.iter().filter(|p| **p).count() as i64)
            .sum();
        for uuid in self.order.clone() {
            let Some(meta) = state.index_by_uuid(&uuid) else {
                continue;
            };
            let extra = &meta.settings.extra;
            let enable = index_enable(meta).unwrap_or(cluster_enable);
            let existing_store = self.restored.contains(&uuid);
            let index_total = int_setting(extra.get(INDEX_PER_NODE).cloned());
            let index_primaries = int_setting(extra.get(INDEX_PRIMARIES_PER_NODE).cloned());
            let filter_ok = filters_allow(extra, cluster, node);
            let Some(placed) = self.placed.get_mut(&uuid) else {
                continue;
            };
            placed.resize(meta.settings.number_of_shards as usize, false);
            let mut on_index = placed.iter().filter(|p| **p).count() as i64;
            for slot in placed.iter_mut() {
                if *slot {
                    continue;
                }
                let enabled = match enable {
                    Enable::All | Enable::Primaries => true,
                    Enable::NewPrimaries => !existing_store,
                    Enable::None => false,
                };
                let within_limits = (cluster_total <= 0 || on_node < cluster_total)
                    && (cluster_primaries <= 0 || on_node < cluster_primaries)
                    && (index_total <= 0 || on_index < index_total)
                    && (index_primaries <= 0 || on_index < index_primaries);
                if enabled && filter_ok && within_limits {
                    *slot = true;
                    on_node += 1;
                    on_index += 1;
                }
            }
        }
        self.placed.clone()
    }
}

impl SingleNodeEngine {
    /// Where the primaries are for the current state, worked out again when the state changed.
    pub(crate) fn placement(&self) -> Arc<Placement> {
        let state = self.store.current_state();
        {
            let current = self
                .allocation
                .current
                .read()
                .unwrap_or_else(|p| p.into_inner());
            if current.version == state.state_version && state.state_version != 0 {
                return Arc::clone(&current);
            }
        }
        let mut inner = self
            .allocation
            .inner
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let state = self.store.current_state();
        {
            let current = self
                .allocation
                .current
                .read()
                .unwrap_or_else(|p| p.into_inner());
            if current.version == state.state_version && state.state_version != 0 {
                return Arc::clone(&current);
            }
        }
        let cluster = crate::state_follow::settings_in_state(&state)
            .map(|(persistent, transient)| ClusterSettings {
                persistent,
                transient,
            })
            .unwrap_or_default();
        let node = NodeFacts::of(&self.local_node());
        let active = inner.reconcile(&state, &cluster, &node, self.allocation.started_ms);
        let next = Arc::new(Placement {
            version: state.state_version,
            active,
        });
        *self
            .allocation
            .current
            .write()
            .unwrap_or_else(|p| p.into_inner()) = Arc::clone(&next);
        next
    }

    /// Whether the node may hold a copy of an index with these settings; used for
    /// `auto_expand_replicas`.
    pub(crate) fn node_passes_filters(&self, extra: &BTreeMap<String, String>) -> bool {
        let state = self.store.current_state();
        let cluster = crate::state_follow::settings_in_state(&state)
            .map(|(persistent, transient)| ClusterSettings {
                persistent,
                transient,
            })
            .unwrap_or_default();
        filters_allow(extra, &cluster, &NodeFacts::of(&self.local_node()))
    }

    /// Refuses a read of an index none of whose primaries is allocated, as the search of
    /// OpenSearch does when every shard has no copy.
    pub(crate) fn check_primaries_for_read(&self, meta: &IndexMetadata) -> QuorixResult<()> {
        if self.placement().none_active(meta.uuid) {
            return Err(QuorixError::search_phase(
                "query",
                "all shards failed",
                Vec::new(),
            ));
        }
        Ok(())
    }

    /// Refuses a write to an index none of whose primaries is allocated.
    pub(crate) fn check_primaries_for_write(&self, meta: &IndexMetadata) -> QuorixResult<()> {
        let placement = self.placement();
        if placement.none_active(meta.uuid) {
            let shard = placement
                .inactive_shards(meta.uuid)
                .first()
                .copied()
                .unwrap_or(0);
            return Err(QuorixError::UnavailableShards {
                index: meta.name.clone(),
                index_uuid: None,
                shard: Some(quorix_common::ShardId::new(shard)),
                reason: format!(
                    "[{}][{shard}] primary shard is not active Timeout: [1m]",
                    meta.name
                ),
            });
        }
        Ok(())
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
    fn auto_expand_follows_the_matching_data_nodes() {
        let extra = |v: &str| BTreeMap::from([(AUTO_EXPAND.to_owned(), v.to_owned())]);
        assert_eq!(auto_expand_replicas(&extra("0-1"), true), Some(0));
        assert_eq!(auto_expand_replicas(&extra("0-all"), true), Some(0));
        assert_eq!(auto_expand_replicas(&extra("1-all"), true), Some(1));
        assert_eq!(auto_expand_replicas(&extra("false"), true), None);
        assert_eq!(auto_expand_replicas(&BTreeMap::new(), true), None);
    }
}
