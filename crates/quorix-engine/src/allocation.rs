//! Which primaries the node can hold, decided by the allocation settings of OpenSearch: the
//! `enable` switches, the `require`, `include` and `exclude` filters, the limits of shards per
//! node and `auto_expand_replicas`.
//!
//! The node is the only data node, so a shard is either on it or unassigned. A shard that was
//! allocated stays where it is when a setting changes later, as it does in OpenSearch when no
//! other node could take it; only shards that are not yet allocated follow the settings.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::{Arc, Mutex, RwLock};

use quorix_common::metadata::allocation_rules::{
    AllocationSettings, CLUSTER_ENABLE, CLUSTER_PER_NODE, CLUSTER_PRIMARIES_PER_NODE, Enable,
    INDEX_ENABLE, INDEX_PER_NODE, INDEX_PRIMARIES_PER_NODE, NodeFacts, filter_refusal, int_setting,
    lookup, parse_enable,
};
use quorix_common::{
    ClusterNode, ClusterState, IndexMetadata, IndexUuid, QuorixError, QuorixResult,
};

use crate::engine::{ClusterSettings, SingleNodeEngine};

fn allocation_settings(cluster: &ClusterSettings) -> AllocationSettings {
    AllocationSettings::from_maps(&cluster.persistent, &cluster.transient)
}

/// The number of replicas `index.auto_expand_replicas` asks for on a cluster whose only data
/// node is `node_allowed`; `None` when the setting is off or leaves the count alone.
pub(crate) fn auto_expand_replicas(
    extra: &BTreeMap<String, String>,
    node_allowed: bool,
) -> Option<u32> {
    quorix_common::metadata::allocation_rules::auto_expand_replicas(
        extra,
        usize::from(node_allowed),
    )
}

/// Primaries of every index that are allocated to the node.
#[derive(Debug, Default)]
pub struct Placement {
    version: u64,
    active: Arc<HashMap<IndexUuid, Vec<bool>>>,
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

    /// Primaries allocated to the node in all, and of the index `uuid`.
    pub(crate) fn counts(&self, uuid: IndexUuid) -> (usize, usize) {
        let all = self
            .active
            .values()
            .map(|shards| shards.iter().filter(|a| **a).count())
            .sum();
        let index = self
            .active
            .get(&uuid)
            .map_or(0, |shards| shards.iter().filter(|a| **a).count());
        (all, index)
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
    seen: HashSet<IndexUuid>,
    /// The answer of the latest run; shared while nothing was placed or removed.
    snapshot: Arc<HashMap<IndexUuid, Vec<bool>>>,
    placed: HashMap<IndexUuid, Vec<bool>>,
    /// Indices that existed when the node started: their primaries come from an existing store.
    restored: HashSet<IndexUuid>,
}

impl Ledger {
    /// Whether the index existed before this node started, so that its primaries come from a
    /// store that exists.
    pub(crate) fn was_restored(&self, uuid: IndexUuid) -> bool {
        self.inner
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .restored
            .contains(&uuid)
    }

    pub fn new() -> Self {
        Self {
            started_ms: crate::stats_counters::now_epoch_ms(),
            current: RwLock::new(Arc::new(Placement::default())),
            inner: Mutex::new(Inner::default()),
        }
    }
}

fn index_enable(meta: &IndexMetadata) -> Option<Enable> {
    lookup(&meta.settings.extra, INDEX_ENABLE).map(|v| parse_enable(v))
}

impl Inner {
    fn reconcile(
        &mut self,
        state: &ClusterState,
        cluster: &AllocationSettings,
        node: &NodeFacts,
        started_ms: u64,
    ) -> Arc<HashMap<IndexUuid, Vec<bool>>> {
        let alive: HashSet<IndexUuid> = state.indices.iter().map(|(uuid, _)| *uuid).collect();
        self.order.retain(|uuid| alive.contains(uuid));
        self.seen.retain(|uuid| alive.contains(uuid));
        self.placed.retain(|uuid, _| alive.contains(uuid));
        let mut fresh: Vec<&Arc<IndexMetadata>> = state
            .indices
            .iter()
            .filter(|(uuid, _)| !self.seen.contains(uuid))
            .map(|(_, meta)| meta)
            .collect();
        // Oldest first, so that every node orders the indices alike, whenever it first sees them.
        let created_of = |meta: &IndexMetadata| -> u64 {
            meta.settings
                .extra
                .get("index.creation_date")
                .and_then(|v| v.parse().ok())
                .unwrap_or(0)
        };
        fresh.sort_by(|a, b| {
            created_of(a)
                .cmp(&created_of(b))
                .then_with(|| a.name.cmp(&b.name))
        });
        for meta in fresh {
            self.order.push(meta.uuid);
            self.seen.insert(meta.uuid);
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

        let cluster_enable = cluster
            .get(CLUSTER_ENABLE)
            .map_or(Enable::All, parse_enable);
        let cluster_total = cluster.int(CLUSTER_PER_NODE);
        let cluster_primaries = cluster.int(CLUSTER_PRIMARIES_PER_NODE);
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
            let index_total = int_setting(lookup(extra, INDEX_PER_NODE).map(String::as_str));
            let index_primaries =
                int_setting(lookup(extra, INDEX_PRIMARIES_PER_NODE).map(String::as_str));
            let Some(placed) = self.placed.get_mut(&uuid) else {
                continue;
            };
            placed.resize(meta.settings.number_of_shards as usize, false);
            // An index that is placed whole needs no further look.
            if placed.iter().all(|p| *p) {
                continue;
            }
            let filter_ok = filter_refusal(extra, cluster, node).is_none();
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
        if self.placed != *self.snapshot {
            self.snapshot = Arc::new(self.placed.clone());
        }
        Arc::clone(&self.snapshot)
    }
}

/// The wait of a write that found its primary unallocated, in the words of the request: the
/// `timeout` it carried, and the longer text of an update.
pub fn with_request_timeout(err: QuorixError, timeout: Option<&str>, update: bool) -> QuorixError {
    const DEFAULT: &str = " Timeout: [1m]";
    let QuorixError::UnavailableShards {
        index,
        index_uuid,
        shard,
        reason,
    } = err
    else {
        return err;
    };
    let Some(head) = reason.strip_suffix(DEFAULT) else {
        return QuorixError::UnavailableShards {
            index,
            index_uuid,
            shard,
            reason,
        };
    };
    let wait = timeout
        .and_then(|raw| crate::async_search_store::parse_timeout(raw).ok().flatten())
        .map_or_else(
            || "1m".to_owned(),
            |d| crate::async_search_store::time_text(d.as_nanos() as f64),
        );
    let reason = if update {
        format!(
            "{head} [1] shardIt, [0] active : Timeout waiting for [{wait}], request: indices:data/write/update"
        )
    } else {
        format!("{head} Timeout: [{wait}]")
    };
    QuorixError::UnavailableShards {
        index,
        index_uuid,
        shard,
        reason,
    }
}

impl Ledger {
    /// Has the placement worked out again although the cluster state did not change.
    pub(crate) fn forget(&self) {
        *self.current.write().unwrap_or_else(|p| p.into_inner()) = Arc::default();
    }
}

impl SingleNodeEngine {
    /// Where the primaries are for the current state, worked out again when the state changed.
    pub fn placement(&self) -> Arc<Placement> {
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
        if self.cluster().is_clustered() && !state.nodes.is_empty() {
            let mut active = HashMap::with_capacity(state.indices.len());
            for (uuid, meta) in state.indices.iter() {
                let count = meta.settings.number_of_shards.max(1) as usize;
                let shards = if meta.is_split() {
                    (0..count)
                        .map(|unit| {
                            meta.unit_allocation(unit as u32).is_some_and(|a| {
                                a.primary.is_some()
                                    || (a.in_sync.is_empty()
                                        && a.recovering.is_empty()
                                        && state.data_order.is_empty())
                            })
                        })
                        .collect()
                } else {
                    let has_primary = meta.allocation.primary.is_some()
                        || (meta.allocation.in_sync.is_empty()
                            && meta.allocation.recovering.is_empty()
                            && state.data_order.is_empty());
                    vec![has_primary; count]
                };
                active.insert(*uuid, shards);
            }
            let next = Arc::new(Placement {
                version: state.state_version,
                active: Arc::new(active),
            });
            *self
                .allocation
                .current
                .write()
                .unwrap_or_else(|p| p.into_inner()) = Arc::clone(&next);
            return next;
        }
        let cluster =
            crate::state_follow::settings_in_state(&state, |m| self.archive_cluster_settings(m))
                .map(|(persistent, transient)| ClusterSettings {
                    persistent,
                    transient,
                })
                .unwrap_or_default();
        let node = NodeFacts::of(&self.local_node());
        let mut active = inner.reconcile(
            &state,
            &allocation_settings(&cluster),
            &node,
            self.allocation.started_ms,
        );
        self.leave_failed_shards_out(&state, &mut active);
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

    /// A shard that could not be opened is not active. The shards of an index that was not
    /// split into units share their files, so all of them fail together.
    fn leave_failed_shards_out(
        &self,
        state: &ClusterState,
        active: &mut Arc<HashMap<IndexUuid, Vec<bool>>>,
    ) {
        for (uuid, meta) in state.indices.iter() {
            let failed = self.failed_shards_of(*uuid);
            if failed.is_empty() {
                continue;
            }
            let count = meta.settings.number_of_shards.max(1) as usize;
            let shards = Arc::make_mut(active)
                .entry(*uuid)
                .or_insert_with(|| vec![true; count]);
            if meta.is_split() {
                for (unit, _) in failed {
                    if let Some(shard) = shards.get_mut(unit as usize) {
                        *shard = false;
                    }
                }
            } else {
                shards.fill(false);
            }
        }
    }

    /// Whether the node may hold a copy of an index with these settings; used for
    /// `auto_expand_replicas`.
    pub(crate) fn node_passes_filters(&self, extra: &BTreeMap<String, String>) -> bool {
        let state = self.store.current_state();
        let cluster =
            crate::state_follow::settings_in_state(&state, |m| self.archive_cluster_settings(m))
                .map(|(persistent, transient)| ClusterSettings {
                    persistent,
                    transient,
                })
                .unwrap_or_default();
        filter_refusal(
            extra,
            &allocation_settings(&cluster),
            &NodeFacts::of(&self.local_node()),
        )
        .is_none()
    }

    /// What the allocation deciders say against placing a copy of `meta` on `node`, as pairs of
    /// decider name and explanation, for `_cluster/allocation/explain`.
    pub fn allocation_refusals(
        &self,
        meta: &IndexMetadata,
        node: &ClusterNode,
        primary: bool,
    ) -> Vec<(&'static str, String)> {
        let state = self.store.current_state();
        let cluster =
            crate::state_follow::settings_in_state(&state, |m| self.archive_cluster_settings(m))
                .map(|(persistent, transient)| ClusterSettings {
                    persistent,
                    transient,
                })
                .unwrap_or_default();
        let facts = NodeFacts::of(node);
        let extra = &meta.settings.extra;
        let mut out = Vec::new();
        let routing = allocation_settings(&cluster);
        let cluster_enable = routing
            .get(CLUSTER_ENABLE)
            .map_or(Enable::All, parse_enable);
        let (enable, from_index) = match index_enable(meta) {
            Some(value) => (value, true),
            None => (cluster_enable, false),
        };
        let setting = |value: &str| {
            if from_index {
                format!("index setting [{INDEX_ENABLE}={value}]")
            } else {
                format!("cluster setting [{CLUSTER_ENABLE}={value}]")
            }
        };
        match enable {
            Enable::None => out.push((
                "enable",
                format!("no allocations are allowed due to {}", setting("none")),
            )),
            Enable::NewPrimaries => {
                let restored = self.allocation.was_restored(meta.uuid);
                if !primary || restored {
                    out.push((
                        "enable",
                        format!(
                            "non-new primary allocations are forbidden due to {}",
                            setting("new_primaries")
                        ),
                    ));
                }
            }
            Enable::Primaries if !primary => out.push((
                "enable",
                format!(
                    "replica allocations are forbidden due to {}",
                    setting("primaries")
                ),
            )),
            _ => {}
        }
        if let Some(text) = filter_refusal(extra, &routing, &facts) {
            out.push(("filter", text));
        }
        let placement = self.placement();
        let (on_node, on_index) = placement.counts(meta.uuid);
        let cluster_total = routing.int(CLUSTER_PER_NODE);
        let cluster_primaries = routing.int(CLUSTER_PRIMARIES_PER_NODE);
        let index_total = int_setting(lookup(extra, INDEX_PER_NODE).map(String::as_str));
        let index_primaries =
            int_setting(lookup(extra, INDEX_PRIMARIES_PER_NODE).map(String::as_str));
        let (n, i) = (on_node as i64, on_index as i64);
        let text = if cluster_total > 0 && n >= cluster_total {
            Some(format!(
                "too many shards [{n}] allocated to this node, cluster setting [{CLUSTER_PER_NODE}={cluster_total}]"
            ))
        } else if primary && cluster_primaries > 0 && n >= cluster_primaries {
            Some(format!(
                "too many primary shards [{n}] allocated to this node, cluster setting [{CLUSTER_PRIMARIES_PER_NODE}={cluster_primaries}]"
            ))
        } else if index_total > 0 && i >= index_total {
            Some(format!(
                "too many shards [{i}] allocated to this node for index [{}], index setting [{INDEX_PER_NODE}={index_total}]",
                meta.name
            ))
        } else if primary && index_primaries > 0 && i >= index_primaries {
            Some(format!(
                "too many primary shards [{i}] allocated to this node for index [{}], index setting [{INDEX_PRIMARIES_PER_NODE}={index_primaries}]",
                meta.name
            ))
        } else {
            None
        };
        if let Some(text) = text {
            out.push(("shards_limit", text));
        }
        out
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

    #[test]
    fn a_wait_that_ran_out_names_the_timeout_of_the_request() {
        let unavailable = || QuorixError::UnavailableShards {
            index: "i".to_owned(),
            index_uuid: None,
            shard: None,
            reason: "[i][0] primary shard is not active Timeout: [1m]".to_owned(),
        };
        let reason = |err: QuorixError| match err {
            QuorixError::UnavailableShards { reason, .. } => reason,
            other => panic!("{other:?}"),
        };
        assert_eq!(
            reason(with_request_timeout(unavailable(), Some("2s"), false)),
            "[i][0] primary shard is not active Timeout: [2s]"
        );
        assert_eq!(
            reason(with_request_timeout(unavailable(), Some("1s"), true)),
            "[i][0] primary shard is not active [1] shardIt, [0] active : Timeout waiting for [1s], request: indices:data/write/update"
        );
        assert_eq!(
            reason(with_request_timeout(unavailable(), None, false)),
            "[i][0] primary shard is not active Timeout: [1m]"
        );
    }

    #[test]
    fn auto_expand_follows_the_matching_data_nodes() {
        use quorix_common::metadata::allocation_rules::AUTO_EXPAND;
        let extra = |v: &str| BTreeMap::from([(AUTO_EXPAND.to_owned(), v.to_owned())]);
        assert_eq!(auto_expand_replicas(&extra("0-1"), true), Some(0));
        assert_eq!(auto_expand_replicas(&extra("0-all"), true), Some(0));
        // One data node allows no replica, less than the minimum: the count stays as it is.
        assert_eq!(auto_expand_replicas(&extra("1-all"), true), None);
        assert_eq!(auto_expand_replicas(&extra("false"), true), None);
        assert_eq!(auto_expand_replicas(&BTreeMap::new(), true), None);
    }

    #[test]
    fn clustered_placement_follows_cluster_state_not_local_filters() {
        use crate::cluster_service::{ClusterService, NodeHttpRequest, NodeHttpResponse};
        use crate::engine::{
            DEFAULT_INDEXING_BUFFER_BYTES, EngineMetadataStore, SyncMetadataStore, fresh_uuid,
        };
        use quorix_common::{
            ApplyOutcome, BoxFuture, ClusterStateDelta, IndexMapping, IndexSettings, MetadataStore,
            NodeId, ThreadPoolRegistry,
        };

        struct MemStore(Mutex<Arc<ClusterState>>);
        impl MetadataStore for MemStore {
            fn current_state(&self) -> Arc<ClusterState> {
                Arc::clone(&self.0.lock().unwrap_or_else(|p| p.into_inner()))
            }
            fn last_leader_contact_ms(&self) -> u64 {
                0
            }
            fn wait_for_security_epoch(
                &self,
                _epoch: u64,
                _timeout: std::time::Duration,
            ) -> BoxFuture<'_, QuorixResult<()>> {
                Box::pin(std::future::ready(Ok(())))
            }
            fn apply_delta(
                &self,
                delta: ClusterStateDelta,
            ) -> BoxFuture<'_, QuorixResult<ApplyOutcome>> {
                Box::pin(std::future::ready(self.apply_delta_sync(delta)))
            }
        }
        impl SyncMetadataStore for MemStore {
            fn apply_delta_sync(&self, delta: ClusterStateDelta) -> QuorixResult<ApplyOutcome> {
                let mut g = self.0.lock().unwrap_or_else(|p| p.into_inner());
                let applied = g.apply_delta_pure(delta)?;
                *g = Arc::new(applied.next_state);
                Ok(applied.outcome)
            }
        }
        struct StubCluster(NodeId);
        impl ClusterService for StubCluster {
            fn local_node_id(&self) -> NodeId {
                self.0.clone()
            }
            fn cluster_manager(&self) -> Option<NodeId> {
                Some(self.0.clone())
            }
            fn is_clustered(&self) -> bool {
                true
            }
            fn node_http(
                &self,
                _node: &NodeId,
                _request: NodeHttpRequest,
            ) -> BoxFuture<'_, QuorixResult<NodeHttpResponse>> {
                Box::pin(std::future::ready(Err(QuorixError::ServiceUnavailable {
                    reason: "unused".to_owned(),
                })))
            }
        }

        let mk = |id: &NodeId, raft_id: u64, roles: &[&str]| ClusterNode {
            id: id.clone(),
            raft_id,
            name: id.as_str().to_owned(),
            control_addr: "127.0.0.1:1".to_owned(),
            data_addr: "127.0.0.1:2".to_owned(),
            http_addr: "127.0.0.1:3".to_owned(),
            roles: roles.iter().map(|r| (*r).to_owned()).collect(),
            version: "1.0.7".to_owned(),
            attributes: BTreeMap::new(),
            present: true,
            placement_version: quorix_common::HISTORY_PLACEMENT_VERSION,
            process_id: id.as_str().to_owned(),
        };
        let n1: NodeId = "n1".parse().expect("id");
        let n2: NodeId = "n2".parse().expect("id");
        let raw = Arc::new(MemStore(Mutex::new(Arc::new(ClusterState::empty(
            fresh_uuid(),
            "alloc-test",
        )))));
        let store = EngineMetadataStore::from_sync(raw as Arc<dyn SyncMetadataStore>);
        store
            .apply_delta_sync(ClusterStateDelta::NodeJoined {
                node: mk(&n1, 1, &["cluster_manager"]),
            })
            .expect("join n1");
        store
            .apply_delta_sync(ClusterStateDelta::NodeJoined {
                node: mk(&n2, 2, &["data", "ingest"]),
            })
            .expect("join n2");
        let pools = Arc::new(ThreadPoolRegistry::with_default_for_cores(2).expect("pools"));
        let engine = SingleNodeEngine::with_engine_store_and_persistence(
            Arc::clone(&store),
            pools,
            DEFAULT_INDEXING_BUFFER_BYTES,
            None,
        )
        .expect("engine");
        engine.set_cluster(Arc::new(StubCluster(n1.clone())));

        let placed_uuid = fresh_uuid();
        store
            .apply_delta_sync(ClusterStateDelta::CreateIndex {
                uuid: placed_uuid,
                name: "on_n2".to_owned(),
                settings: IndexSettings {
                    number_of_shards: 1,
                    number_of_replicas: 0,
                    extra: BTreeMap::from([(
                        "index.routing.allocation.include._name".to_owned(),
                        "n2".to_owned(),
                    )]),
                    ..IndexSettings::default()
                },
                mapping: IndexMapping::default(),
                shards: Vec::new(),
                primary_terms: Vec::new(),
            })
            .expect("create placed");
        let unplaced_uuid = fresh_uuid();
        store
            .apply_delta_sync(ClusterStateDelta::CreateIndex {
                uuid: unplaced_uuid,
                name: "nowhere".to_owned(),
                settings: IndexSettings {
                    number_of_shards: 1,
                    number_of_replicas: 0,
                    extra: BTreeMap::from([(
                        "index.routing.allocation.include._name".to_owned(),
                        "missing".to_owned(),
                    )]),
                    ..IndexSettings::default()
                },
                mapping: IndexMapping::default(),
                shards: Vec::new(),
                primary_terms: Vec::new(),
            })
            .expect("create unplaced");
        store
            .apply_delta_sync(ClusterStateDelta::NodeLeft {
                node_id: n2.clone(),
            })
            .expect("n2 left");
        let placed_after_leave = store
            .current_state()
            .index_by_uuid(&placed_uuid)
            .expect("meta")
            .clone();
        assert!(placed_after_leave.allocation.primary.is_none());
        let placement_after_leave = engine.placement();
        assert!(placement_after_leave.none_active(placed_uuid));

        store
            .apply_delta_sync(ClusterStateDelta::NodeJoined {
                node: mk(&n2, 2, &["data", "ingest"]),
            })
            .expect("n2 rejoined");
        let placement = engine.placement();
        assert!(!placement.none_active(placed_uuid));
        // When `n2` is gone, `unplaced_uuid` also has no primary even though `data_order` is empty
        // only when no data node exists — test that a primaryless index with `data_order` non-empty
        // reports `none_active == true`.
        let _ = unplaced_uuid;
        store
            .apply_delta_sync(ClusterStateDelta::NodeLeft {
                node_id: n2.clone(),
            })
            .expect("n2 left again");
        let mut s_with_order = (*store.current_state()).clone();
        s_with_order.data_order = Arc::new(vec![n2]);
        let unplaced_meta = s_with_order
            .index_by_uuid(&unplaced_uuid)
            .expect("unplaced meta")
            .clone();
        let mut cleared = (*unplaced_meta).clone();
        cleared.allocation.primary = None;
        cleared.allocation.in_sync.clear();
        cleared.allocation.recovering.clear();
        Arc::make_mut(&mut s_with_order.indices).insert(unplaced_uuid, Arc::new(cleared));
        let store2 =
            EngineMetadataStore::from_sync(Arc::new(MemStore(Mutex::new(Arc::new(s_with_order))))
                as Arc<dyn SyncMetadataStore>);
        let pools2 = Arc::new(ThreadPoolRegistry::with_default_for_cores(2).expect("pools2"));
        let engine2 = SingleNodeEngine::with_engine_store_and_persistence(
            store2,
            pools2,
            DEFAULT_INDEXING_BUFFER_BYTES,
            None,
        )
        .expect("engine2");
        engine2.set_cluster(Arc::new(StubCluster(n1)));
        assert!(engine2.placement().none_active(unplaced_uuid));
    }
}
