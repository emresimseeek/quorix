//! Rows and JSON of the reporting endpoints, built from [`ClusterView`]: per copy sizes,
//! `_cat` tables of shards, indices, nodes, allocation and recovery, and the routing part of
//! `_cluster/state`.

use std::collections::BTreeMap;
use std::sync::Arc;

use hyper::HeaderMap;
use hyper::body::Bytes;
use quorix_common::{ClusterNode, NodeId, QuorixError, QuorixResult, ShardRouting, ShardState};
use serde::Deserialize;

use crate::cat_list::{
    COLS_CAT_ALLOCATION, COLS_CAT_INDICES, COLS_CAT_NODES, COLS_CAT_RECOVERY, COLS_CAT_SHARDS,
    row_of,
};
use crate::cluster_health::{Status, write_percent};
use crate::cluster_service::NODE_CALL_HEADER;
use crate::cluster_view::{ClusterView, IndexView, host_of, role_letters};
use crate::engine::SingleNodeEngine;
use crate::host_stats::{disk_usage, file_descriptors, load_average, process_rss, total_memory};
use crate::json_out::{write_bool, write_json_str, write_key, write_u64};
use crate::node_fanout::{FANOUT_TIMEOUT, get_from_nodes};
use crate::routing_ops::{SearchPreference, only_nodes_error, preference_hash, resolve_node_ids};

/// Documents and bytes of one copy.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct CopySize {
    pub docs: u64,
    pub deleted: u64,
    pub store: u64,
}

/// Sizes of the copies of some indices, as far as the nodes holding them answered.
#[derive(Debug, Default)]
pub(crate) struct CopySizes {
    sizes: BTreeMap<(String, NodeId), CopySize>,
    unit_sizes: BTreeMap<(String, u32, NodeId), CopySize>,
    /// Nodes that did not answer, with the reason.
    pub failures: Vec<(NodeId, String)>,
}

impl CopySizes {
    pub(crate) fn get(&self, index: &str, node: &NodeId) -> Option<CopySize> {
        self.sizes.get(&(index.to_owned(), node.clone())).copied()
    }

    pub(crate) fn get_shard(&self, index: &str, shard: u32, node: &NodeId) -> Option<CopySize> {
        self.unit_sizes
            .get(&(index.to_owned(), shard, node.clone()))
            .copied()
            .or_else(|| self.get(index, node))
    }

    /// Size of the primary copies of `index` (each shard shows the same numbers for a whole index;
    /// for a split index sums each shard's primary copy).
    pub(crate) fn primary(&self, index: &IndexView) -> CopySize {
        if !index.is_split() {
            return index
                .allocation
                .primary
                .as_ref()
                .and_then(|node| self.get(&index.name, node))
                .unwrap_or_default();
        }
        let mut sum = CopySize::default();
        for (unit, alloc) in index.unit_allocations() {
            if let Some(node) = &alloc.primary
                && let Some(size) = self.get_shard(&index.name, unit, node)
            {
                sum.docs += size.docs;
                sum.deleted += size.deleted;
                sum.store += size.store;
            }
        }
        sum
    }

    /// Sum over every copy of `index` that answered.
    pub(crate) fn total(&self, index: &str) -> CopySize {
        let mut sum = CopySize::default();
        for ((name, _), size) in &self.sizes {
            if name == index {
                sum.docs += size.docs;
                sum.deleted += size.deleted;
                sum.store += size.store;
            }
        }
        for ((name, _, _), size) in &self.unit_sizes {
            if name == index {
                sum.docs += size.docs;
                sum.deleted += size.deleted;
                sum.store += size.store;
            }
        }
        sum
    }

    /// Bytes stored on one node over all indices that were asked for.
    pub(crate) fn store_on(&self, node: &NodeId) -> u64 {
        let whole: u64 = self
            .sizes
            .iter()
            .filter(|((_, n), _)| n == node)
            .map(|(_, size)| size.store)
            .sum();
        let split: u64 = self
            .unit_sizes
            .iter()
            .filter(|((_, _, n), _)| n == node)
            .map(|(_, size)| size.store)
            .sum();
        whole.saturating_add(split)
    }
}

#[derive(Deserialize)]
struct SizeRow {
    index: String,
    #[serde(rename = "docs.count")]
    docs: Option<String>,
    #[serde(rename = "docs.deleted")]
    deleted: Option<String>,
    #[serde(rename = "store.size")]
    store: Option<String>,
}

/// Asks every other node that holds a copy of any index in `names` for `/{route}/{indices}{query}`
/// and returns the bodies. A request that another node sent asks nobody, so it cannot go in a
/// circle.
pub(crate) async fn get_from_other_holders(
    engine: &Arc<SingleNodeEngine>,
    names: &[String],
    route: &str,
    query: &str,
    headers: &HeaderMap,
) -> QuorixResult<Vec<Bytes>> {
    let is_node_call = engine
        .cluster()
        .is_node_call(headers.get(NODE_CALL_HEADER).and_then(|v| v.to_str().ok()));
    if names.is_empty() || is_node_call {
        return Ok(Vec::new());
    }
    let view = ClusterView::of(engine);
    let mut owners: BTreeMap<NodeId, Vec<String>> = BTreeMap::new();
    for name in names {
        if let Some(index) = view.index(name) {
            let encoded = percent_encode(name);
            let mut add = |node: &NodeId| {
                if *node == view.local.id {
                    return;
                }
                let list = owners.entry(node.clone()).or_default();
                if !list.contains(&encoded) {
                    list.push(encoded.clone());
                }
            };
            for (_, alloc) in index.unit_allocations() {
                if let Some(primary) = &alloc.primary {
                    add(primary);
                }
                for node in &alloc.in_sync {
                    add(node);
                }
            }
        }
    }
    let cluster = engine.cluster();
    let mut bodies = Vec::with_capacity(owners.len());
    for (owner, names) in owners {
        let Some(node) = view.node(&owner) else {
            continue;
        };
        let path = format!("/{route}/{}{query}", names.join(","));
        let nodes = [Arc::clone(node)];
        for reply in get_from_nodes(&cluster, &nodes, &path, headers, FANOUT_TIMEOUT).await {
            let body = reply
                .body
                .map_err(|reason| QuorixError::ServiceUnavailable { reason })?;
            bodies.push(body);
        }
    }
    Ok(bodies)
}

pub(crate) fn percent_encode(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for byte in raw.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.') {
            out.push(char::from(byte));
        } else {
            out.push_str(&format!("%{byte:02X}"));
        }
    }
    out
}

/// Sizes of the copies of `names` held by this node. Indices this node has no copy of are left out.
pub(crate) fn local_sizes(engine: &SingleNodeEngine, names: &[String]) -> Vec<(String, CopySize)> {
    names
        .iter()
        .filter_map(|name| {
            let stats = engine.index_stats(name).ok()?;
            Some((
                name.clone(),
                CopySize {
                    docs: stats.docs_count,
                    deleted: stats.docs_deleted,
                    store: stats.store_size_bytes,
                },
            ))
        })
        .collect()
}

/// Sizes of the shard units of split indices held by this node.
pub(crate) fn local_unit_sizes(
    engine: &SingleNodeEngine,
    names: &[String],
) -> Vec<(String, u32, CopySize)> {
    let mut out = Vec::new();
    for name in names {
        let Ok(units) = engine.unit_copy_sizes(name) else {
            continue;
        };
        for (unit, docs, deleted, store) in units {
            out.push((
                name.clone(),
                unit,
                CopySize {
                    docs,
                    deleted,
                    store,
                },
            ));
        }
    }
    out
}

/// Reads the sizes of the copies of `indices` from the nodes that hold them. This node reads its
/// own values directly; a lone node asks nobody.
pub(crate) async fn gather_copy_sizes(
    engine: &Arc<SingleNodeEngine>,
    view: &ClusterView,
    indices: &[&IndexView],
    headers: &HeaderMap,
) -> CopySizes {
    let mut result = CopySizes::default();
    if indices.is_empty() {
        return result;
    }
    let cluster = engine.cluster();
    let local = view.local.id.clone();
    let mut remote_whole: Vec<Arc<ClusterNode>> = Vec::new();
    let mut remote_split: Vec<Arc<ClusterNode>> = Vec::new();
    let mut local_whole: Vec<String> = Vec::new();
    let mut local_split: Vec<String> = Vec::new();
    let mut whole_names: Vec<String> = Vec::new();
    let mut split_names: Vec<String> = Vec::new();
    for index in indices {
        let is_split = index.is_split();
        if is_split {
            split_names.push(percent_encode(&index.name));
        } else {
            whole_names.push(percent_encode(&index.name));
        }
        for node in index.copy_nodes() {
            if node == local {
                let target = if is_split {
                    &mut local_split
                } else {
                    &mut local_whole
                };
                if !target.iter().any(|n| n == &index.name) {
                    target.push(index.name.clone());
                }
            } else if cluster.is_clustered()
                && let Some(n) = view.node(&node)
            {
                let target = if is_split {
                    &mut remote_split
                } else {
                    &mut remote_whole
                };
                if !target.iter().any(|r| r.id == node) {
                    target.push(Arc::clone(n));
                }
            }
        }
    }
    if !local_whole.is_empty() {
        let engine = Arc::clone(engine);
        let names = local_whole;
        let found = tokio::task::spawn_blocking(move || local_sizes(&engine, &names))
            .await
            .unwrap_or_default();
        for (name, size) in found {
            result.sizes.insert((name, local.clone()), size);
        }
    }
    if !local_split.is_empty() {
        let engine = Arc::clone(engine);
        let names = local_split;
        let found = tokio::task::spawn_blocking(move || local_unit_sizes(&engine, &names))
            .await
            .unwrap_or_default();
        for (name, unit, size) in found {
            result.unit_sizes.insert((name, unit, local.clone()), size);
        }
    }
    if !remote_whole.is_empty() && !whole_names.is_empty() {
        for chunk in name_chunks(&whole_names, MAX_URL_NAMES_BYTES) {
            let path = format!(
                "/_cat/indices/{chunk}?format=json&bytes=b&h=index,docs.count,docs.deleted,store.size"
            );
            for reply in
                get_from_nodes(&cluster, &remote_whole, &path, headers, FANOUT_TIMEOUT).await
            {
                let rows: Result<Vec<SizeRow>, String> = reply
                    .body
                    .and_then(|body| serde_json::from_slice(&body).map_err(|err| err.to_string()));
                match rows {
                    Ok(rows) => {
                        let number = |text: Option<String>| {
                            text.and_then(|t| t.parse::<u64>().ok()).unwrap_or(0)
                        };
                        for row in rows {
                            let size = CopySize {
                                docs: number(row.docs),
                                deleted: number(row.deleted),
                                store: number(row.store),
                            };
                            result
                                .sizes
                                .insert((row.index, reply.node.id.clone()), size);
                        }
                    }
                    Err(reason) => result.failures.push((reply.node.id.clone(), reason)),
                }
            }
        }
    }
    if !remote_split.is_empty() && !split_names.is_empty() {
        for chunk in name_chunks(&split_names, MAX_URL_NAMES_BYTES) {
            let path = format!("/{chunk}/_stats/docs,store?level=shards&ignore_unavailable=true");
            for reply in
                get_from_nodes(&cluster, &remote_split, &path, headers, FANOUT_TIMEOUT).await
            {
                let parsed: Result<serde_json::Value, String> = reply
                    .body
                    .and_then(|body| serde_json::from_slice(&body).map_err(|err| err.to_string()));
                match parsed {
                    Ok(value) => {
                        if let Some(indices_obj) = value.get("indices").and_then(|v| v.as_object())
                        {
                            for (index_name, entry) in indices_obj {
                                let Some(shards_obj) =
                                    entry.get("shards").and_then(|v| v.as_object())
                                else {
                                    continue;
                                };
                                for (shard_key, copies) in shards_obj {
                                    let Ok(unit) = shard_key.parse::<u32>() else {
                                        continue;
                                    };
                                    let Some(copies) = copies.as_array() else {
                                        continue;
                                    };
                                    for copy in copies {
                                        let node_id = copy
                                            .pointer("/routing/node")
                                            .and_then(|v| v.as_str())
                                            .and_then(|s| NodeId::new(s).ok())
                                            .unwrap_or_else(|| reply.node.id.clone());
                                        if node_id != reply.node.id {
                                            continue;
                                        }
                                        let size = CopySize {
                                            docs: copy
                                                .pointer("/docs/count")
                                                .and_then(|v| v.as_u64())
                                                .unwrap_or(0),
                                            deleted: copy
                                                .pointer("/docs/deleted")
                                                .and_then(|v| v.as_u64())
                                                .unwrap_or(0),
                                            store: copy
                                                .pointer("/store/size_in_bytes")
                                                .and_then(|v| v.as_u64())
                                                .unwrap_or(0),
                                        };
                                        result
                                            .unit_sizes
                                            .insert((index_name.clone(), unit, node_id), size);
                                    }
                                }
                            }
                        }
                    }
                    Err(reason) => result.failures.push((reply.node.id.clone(), reason)),
                }
            }
        }
    }
    result
}

const MAX_URL_NAMES_BYTES: usize = 2048;

/// Groups encoded index names into comma-separated path segments within `max_bytes`.
fn name_chunks(names: &[String], max_bytes: usize) -> Vec<String> {
    let mut chunks = Vec::new();
    let mut current = String::new();
    for name in names {
        if !current.is_empty() && current.len() + 1 + name.len() > max_bytes {
            chunks.push(std::mem::take(&mut current));
        }
        if !current.is_empty() {
            current.push(',');
        }
        current.push_str(name);
    }
    if !current.is_empty() {
        chunks.push(current);
    }
    chunks
}

// ----- _cat rows ----------------------------------------------------------------------------

/// Milliseconds since the epoch.
pub(crate) fn now_millis() -> u64 {
    #[cfg(miri)]
    {
        1_700_000_000_000
    }
    #[cfg(not(miri))]
    {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
    }
}

/// Index uuid as OpenSearch prints it: 22 characters of URL-safe base64 without padding.
pub(crate) fn uuid_base64(uuid: &quorix_common::IndexUuid) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
    let hex: Vec<u8> = uuid
        .to_hyphenated_string()
        .bytes()
        .filter(|b| *b != b'-')
        .collect();
    let digit = |b: u8| char::from(b).to_digit(16).unwrap_or(0) as u8;
    let bytes: Vec<u8> = hex
        .chunks(2)
        .map(|pair| digit(pair[0]) << 4 | pair.get(1).copied().map_or(0, digit))
        .collect();
    let mut out = String::with_capacity(22);
    for chunk in bytes.chunks(3) {
        let n = chunk
            .iter()
            .enumerate()
            .fold(0u32, |acc, (i, b)| acc | (u32::from(*b) << (16 - 8 * i)));
        let sextets = chunk.len() + 1;
        for i in 0..sextets {
            out.push(char::from(ALPHABET[((n >> (18 - 6 * i)) & 0x3F) as usize]));
        }
    }
    out
}

/// The node a copy is moving to, when `routing` is the old copy of a move.
fn relocation_target(index: &IndexView, routing: &ShardRouting) -> Option<NodeId> {
    let from = routing.node_id.as_ref()?;
    if routing.state != ShardState::Relocating {
        return None;
    }
    index
        .unit_allocation(routing.shard_id.as_u32())
        .moves()
        .into_iter()
        .find(|(old, _)| *old == from)
        .map(|(_, new)| new.clone())
}

/// The `node` column of `_cat/shards`: a copy that moves reads `from -> ip id to`.
fn node_cell(
    view: &ClusterView,
    index: &IndexView,
    routing: &ShardRouting,
    node: Option<&Arc<ClusterNode>>,
) -> String {
    let name = node.map_or_else(String::new, |n| n.name.clone());
    match relocation_target(index, routing).and_then(|id| view.node(&id).cloned()) {
        Some(target) => format!(
            "{name} -> {} {} {}",
            host_of(&target.data_addr),
            target.id.as_str(),
            target.name
        ),
        None => name,
    }
}

/// `_cat/shards`: one row per copy; copies without a node are `UNASSIGNED`.
pub(crate) fn shard_rows(
    view: &ClusterView,
    indices: &[&IndexView],
    sizes: &CopySizes,
    unit: impl Fn(u64) -> String,
) -> Vec<Vec<String>> {
    let mut rows = Vec::new();
    for index in indices {
        for routing in &index.routing {
            let node = routing.node_id.as_ref().and_then(|id| view.node(id));
            let size = match (&routing.node_id, routing.state) {
                (Some(id), ShardState::Started | ShardState::Relocating) => {
                    sizes.get_shard(&index.name, routing.shard_id.as_u32(), id)
                }
                _ => None,
            };
            let mut cells = vec![
                ("index", index.name.clone()),
                ("shard", routing.shard_id.as_u32().to_string()),
                ("prirep", if routing.primary { "p" } else { "r" }.to_owned()),
                ("state", routing.state.as_str().to_owned()),
                (
                    "ip",
                    node.map_or_else(String::new, |n| host_of(&n.data_addr).to_owned()),
                ),
                (
                    "id",
                    node.map_or_else(String::new, |n| n.id.as_str().to_owned()),
                ),
                ("node", node_cell(view, index, routing, node)),
                ("sync_id", String::new()),
            ];
            if let Some(size) = size {
                cells.push(("docs", size.docs.to_string()));
                cells.push(("store", unit(size.store)));
            }
            if routing.node_id.is_none() {
                let alloc = index.unit_allocation(routing.shard_id.as_u32());
                let reason = if routing.primary && index.failed.contains(&routing.shard_id.as_u32())
                {
                    "ALLOCATION_FAILED"
                } else if routing.primary || alloc.in_sync.is_empty() {
                    "INDEX_CREATED"
                } else {
                    "NODE_LEFT"
                };
                cells.push(("unassigned.reason", reason.to_owned()));
            }
            rows.push(row_of(COLS_CAT_SHARDS, cells));
        }
    }
    rows
}

/// `_cat/indices`: health, state, counts and sizes. `docs.count` and `pri.store.size` follow the
/// primaries, `store.size` all copies.
pub(crate) fn index_rows(
    indices: &[&IndexView],
    sizes: &CopySizes,
    health: &BTreeMap<String, Status>,
    closed: &std::collections::BTreeSet<String>,
    unit: impl Fn(u64) -> String,
) -> Vec<Vec<String>> {
    indices
        .iter()
        .map(|index| {
            let primary = sizes.primary(index);
            let total = sizes.total(&index.name);
            if closed.contains(&index.name) {
                return row_of(
                    COLS_CAT_INDICES,
                    vec![
                        ("health", "green".to_owned()),
                        ("status", "close".to_owned()),
                        ("index", index.name.clone()),
                        ("uuid", uuid_base64(&index.uuid)),
                        ("pri", index.number_of_shards.to_string()),
                        ("rep", index.number_of_replicas.to_string()),
                    ],
                );
            }
            let mut cells = vec![
                (
                    "health",
                    health
                        .get(&index.name)
                        .copied()
                        .unwrap_or(Status::Red)
                        .as_str()
                        .to_owned(),
                ),
                ("status", "open".to_owned()),
                ("index", index.name.clone()),
                ("uuid", uuid_base64(&index.uuid)),
                ("pri", index.number_of_shards.to_string()),
                ("rep", index.number_of_replicas.to_string()),
            ];
            // An index with no copy on any node has no statistics to show.
            if index.routing.iter().any(|r| r.node_id.is_some()) {
                cells.extend([
                    ("docs.count", primary.docs.to_string()),
                    ("docs.deleted", primary.deleted.to_string()),
                    ("store.size", unit(total.store)),
                    ("pri.store.size", unit(primary.store)),
                    ("dataset.size", unit(total.store)),
                ]);
            }
            cells.push(("creation.date", String::new()));
            row_of(COLS_CAT_INDICES, cells)
        })
        .collect()
}

/// `_cat/nodes`: one row per node. Numbers of the machine and process are those of this node;
/// `unit` formats sizes.
pub(crate) fn node_rows(
    view: &ClusterView,
    nodes: &[Arc<ClusterNode>],
    full_id: bool,
    unit: impl Fn(u64) -> String,
) -> Vec<Vec<String>> {
    let disk = disk_usage();
    let rss = process_rss();
    let memory = total_memory();
    let (fd_open, fd_max) = file_descriptors();
    let (l1, l5, l15) = load_average();
    let percent = |part: u64, whole: u64| part.saturating_mul(100).checked_div(whole).unwrap_or(0);
    nodes
        .iter()
        .map(|node| {
            let id = node.id.as_str();
            let short: String = id.chars().take(4).collect();
            let manager = match &view.manager {
                None => "x",
                Some(m) if *m == node.id => "*",
                Some(_) => "-",
            };
            let port = node.data_addr.rsplit(':').next().unwrap_or("");
            let port = if port.is_empty() { "-" } else { port };
            let http = if node.http_addr.is_empty() {
                format!("{}:9200", host_of(&node.data_addr))
            } else {
                node.http_addr.clone()
            };
            row_of(
                COLS_CAT_NODES,
                vec![
                    ("id", if full_id { id.to_owned() } else { short }),
                    ("ip", host_of(&node.data_addr).to_owned()),
                    ("port", port.to_owned()),
                    ("http_address", http),
                    ("version", node.version.clone()),
                    ("heap.current", unit(rss)),
                    ("heap.percent", percent(rss, memory).to_string()),
                    ("heap.max", unit(memory)),
                    ("ram.current", unit(rss)),
                    ("ram.percent", percent(rss, memory).to_string()),
                    ("ram.max", unit(memory)),
                    ("file_desc.current", fd_open.to_string()),
                    ("file_desc.percent", percent(fd_open, fd_max).to_string()),
                    ("file_desc.max", fd_max.to_string()),
                    ("cpu", "0".to_owned()),
                    ("load_1m", format!("{l1:.2}")),
                    ("load_5m", format!("{l5:.2}")),
                    ("load_15m", format!("{l15:.2}")),
                    ("node.role", role_letters(node)),
                    ("node.roles", node.roles.join(",")),
                    ("cluster_manager", manager.to_owned()),
                    ("master", manager.to_owned()),
                    ("name", node.name.clone()),
                    ("disk.avail", unit(disk.available)),
                    ("disk.total", unit(disk.total)),
                    ("disk.used", unit(disk.used())),
                    ("disk.used_percent", disk.used_percent()),
                ],
            )
        })
        .collect()
}

/// Collects live disk totals for each selected node: reads this node's cached volumes directly
/// and asks every other selected node for `/_nodes/_local/stats/fs`. Unknown or unreachable nodes
/// are omitted from the map (never substituted with another node's disk).
pub(crate) async fn gather_node_disks(
    engine: &Arc<SingleNodeEngine>,
    view: &ClusterView,
    nodes: &[Arc<ClusterNode>],
    headers: &HeaderMap,
) -> BTreeMap<NodeId, crate::host_stats::DiskUsage> {
    let mut out = BTreeMap::new();
    let cluster = engine.cluster();
    let mut remote = Vec::new();
    for node in nodes {
        if node.id == view.local.id {
            let local_vols = cluster.local_disk_volumes().or_else(|| {
                (!cluster.is_clustered()).then(|| {
                    let d = disk_usage();
                    vec![quorix_common::VolumeDiskSpace {
                        device_id: 0,
                        total_bytes: d.total,
                        available_bytes: d.available,
                    }]
                })
            });
            if let Some(vols) = local_vols.filter(|v| !v.is_empty()) {
                out.insert(
                    node.id.clone(),
                    crate::host_stats::DiskUsage {
                        total: vols
                            .iter()
                            .fold(0u64, |acc, v| acc.saturating_add(v.total_bytes)),
                        available: vols
                            .iter()
                            .fold(0u64, |acc, v| acc.saturating_add(v.available_bytes)),
                    },
                );
            }
        } else {
            remote.push(Arc::clone(node));
        }
    }
    if !remote.is_empty() && cluster.is_clustered() {
        let replies = get_from_nodes(
            &cluster,
            &remote,
            "/_nodes/_local/stats/fs",
            headers,
            FANOUT_TIMEOUT,
        )
        .await;
        for reply in replies {
            let Ok(body) = reply.body else { continue };
            let Ok(doc) = serde_json::from_slice::<serde_json::Value>(&body) else {
                continue;
            };
            let Some(total_obj) = doc
                .get("nodes")
                .and_then(|n| n.get(reply.node.id.as_str()))
                .and_then(|n| n.get("fs"))
                .and_then(|f| f.get("total"))
            else {
                continue;
            };
            let (Some(total), Some(available)) = (
                total_obj
                    .get("total_in_bytes")
                    .and_then(serde_json::Value::as_u64),
                total_obj
                    .get("available_in_bytes")
                    .and_then(serde_json::Value::as_u64),
            ) else {
                continue;
            };
            out.insert(
                reply.node.id.clone(),
                crate::host_stats::DiskUsage { total, available },
            );
        }
    }
    out
}

/// `_cat/allocation`: copies and bytes per node, then the copies that have no node.
pub(crate) fn allocation_rows(
    view: &ClusterView,
    nodes: &[Arc<ClusterNode>],
    sizes: &CopySizes,
    disks: &BTreeMap<NodeId, crate::host_stats::DiskUsage>,
    unit: impl Fn(u64) -> String,
    include_unassigned: bool,
) -> Vec<Vec<String>> {
    let mut rows: Vec<Vec<String>> = Vec::new();
    for node in nodes {
        let disk = disks.get(&node.id).copied();
        // A copy that is moving here counts for its new node already.
        let copies: usize = view
            .indices()
            .iter()
            .map(|index| {
                let held = index
                    .routing
                    .iter()
                    .filter(|routing| routing.node_id.as_ref() == Some(&node.id))
                    .count();
                let arriving: usize = index
                    .unit_allocations()
                    .map(|(unit, alloc)| {
                        let count = alloc
                            .moves()
                            .iter()
                            .filter(|(_, to)| **to == node.id)
                            .count();
                        let weight = if index.is_split() {
                            1
                        } else {
                            let _ = unit;
                            index.number_of_shards as usize
                        };
                        count * weight
                    })
                    .sum();
                held + arriving
            })
            .sum();
        let mut fields = vec![
            ("shards", copies.to_string()),
            ("disk.indices", unit(sizes.store_on(&node.id))),
            ("host", host_of(&node.data_addr).to_owned()),
            ("ip", host_of(&node.data_addr).to_owned()),
            ("node", node.name.clone()),
        ];
        if let Some(d) = disk {
            let used = d.used();
            let percent = used.saturating_mul(100).checked_div(d.total).unwrap_or(0);
            fields.push(("disk.used", unit(used)));
            fields.push(("disk.avail", unit(d.available)));
            fields.push(("disk.total", unit(d.total)));
            fields.push(("disk.percent", percent.to_string()));
        }
        rows.push(row_of(COLS_CAT_ALLOCATION, fields));
    }
    if include_unassigned {
        let unassigned = view
            .indices()
            .iter()
            .flat_map(|index| index.routing.iter())
            .filter(|routing| routing.node_id.is_none())
            .count();
        if unassigned > 0 {
            rows.push(row_of(
                COLS_CAT_ALLOCATION,
                vec![
                    ("shards", unassigned.to_string()),
                    ("node", "UNASSIGNED".to_owned()),
                ],
            ));
        }
    }
    rows
}

/// The node a copy was fetched from: the one the state remembers, or the primary for a replica.
pub(crate) fn copy_source<'a>(
    view: &'a ClusterView,
    index: &IndexView,
    routing: &ShardRouting,
) -> Option<&'a Arc<ClusterNode>> {
    let target = routing.node_id.as_ref()?;
    let alloc = index.unit_allocation(routing.shard_id.as_u32());
    let source = match alloc.copied_from.get(target) {
        Some(source) => Some(source),
        None => alloc.primary.as_ref().filter(|_| !routing.primary),
    };
    source.and_then(|id| view.node(id))
}

/// `_cat/recovery`: one row per assigned copy.
pub(crate) fn recovery_rows(
    view: &ClusterView,
    indices: &[&IndexView],
    sizes: &CopySizes,
    active_only: bool,
    closed: &std::collections::BTreeSet<String>,
    unit: impl Fn(u64) -> String,
    time: &str,
) -> Vec<Vec<String>> {
    let mut rows = Vec::new();
    for index in indices {
        for routing in &index.routing {
            let Some(target) = routing.node_id.as_ref().and_then(|id| view.node(id)) else {
                continue;
            };
            let done = routing.state == ShardState::Started;
            if active_only && done {
                continue;
            }
            let (kind, source_host, source_node) = match copy_source(view, index, routing) {
                Some(source) => (
                    "peer",
                    host_of(&source.data_addr).to_owned(),
                    source.name.clone(),
                ),
                None if closed.contains(&index.name) => {
                    ("existing_store", "n/a".to_owned(), "n/a".to_owned())
                }
                None => ("empty_store", "n/a".to_owned(), "n/a".to_owned()),
            };
            // A new primary starts from nothing: no files or bytes are copied.
            let empty = kind == "empty_store";
            let bytes = unit(if empty {
                0
            } else {
                sizes
                    .get_shard(&index.name, routing.shard_id.as_u32(), &target.id)
                    .map_or(0, |s| s.store)
            });
            let percent = if done && !empty { "100.0%" } else { "0.0%" };
            let started = creation_millis(view, index);
            rows.push(row_of(
                COLS_CAT_RECOVERY,
                vec![
                    ("index", index.name.clone()),
                    ("shard", routing.shard_id.as_u32().to_string()),
                    ("time", time.to_owned()),
                    ("type", kind.to_owned()),
                    ("stage", if done { "done" } else { "index" }.to_owned()),
                    ("source_host", source_host),
                    ("source_node", source_node),
                    ("target_host", host_of(&target.data_addr).to_owned()),
                    ("target_node", target.name.clone()),
                    ("repository", "n/a".to_owned()),
                    ("snapshot", "n/a".to_owned()),
                    ("files", "0".to_owned()),
                    ("files_recovered", "0".to_owned()),
                    ("files_percent", percent.to_owned()),
                    ("start_time", crate::cluster_alloc_handler::iso_utc(started)),
                    ("start_time_millis", started.to_string()),
                    ("stop_time", crate::cluster_alloc_handler::iso_utc(started)),
                    ("stop_time_millis", started.to_string()),
                    ("files_total", "0".to_owned()),
                    ("bytes", bytes.clone()),
                    (
                        "bytes_recovered",
                        if done { bytes.clone() } else { unit(0) },
                    ),
                    ("bytes_percent", percent.to_owned()),
                    ("bytes_total", bytes),
                    ("translog_ops", "0".to_owned()),
                    ("translog_ops_recovered", "0".to_owned()),
                    ("translog_ops_percent", "100.0%".to_owned()),
                ],
            ));
        }
    }
    rows
}

// ----- _cluster/state -----------------------------------------------------------------------

/// Time the index was created, in milliseconds since the epoch; the start of its first recovery.
pub(crate) fn creation_millis(view: &ClusterView, index: &IndexView) -> u64 {
    view.state
        .index_by_uuid(&index.uuid)
        .and_then(|meta| meta.settings.extra.get("index.creation_date"))
        .and_then(|v| v.parse().ok())
        .unwrap_or(0)
}

/// Identifier of one copy, stable while the copy stays on its node within the same history.
pub(crate) fn allocation_id(index: &IndexView, shard: u32, node: &NodeId) -> String {
    let history = index.unit_allocation(shard).history_id;
    if history > 0 {
        format!(
            "{}-{shard}-{node}-{history}",
            index.uuid.to_hyphenated_string()
        )
    } else {
        format!("{}-{shard}-{node}", index.uuid.to_hyphenated_string())
    }
}

fn write_routing_entry(out: &mut Vec<u8>, index: &IndexView, routing: &ShardRouting) {
    out.extend_from_slice(b"{\"state\":");
    write_json_str(out, routing.state.as_str());
    out.extend_from_slice(b",\"primary\":");
    write_bool(out, routing.primary);
    out.extend_from_slice(b",\"searchOnly\":false,\"node\":");
    match &routing.node_id {
        Some(node) => write_json_str(out, node.as_str()),
        None => out.extend_from_slice(b"null"),
    }
    out.extend_from_slice(b",\"relocating_node\":");
    match relocation_target(index, routing) {
        Some(target) => write_json_str(out, target.as_str()),
        None => out.extend_from_slice(b"null"),
    }
    out.extend_from_slice(b",\"shard\":");
    write_u64(out, u64::from(routing.shard_id.as_u32()));
    out.extend_from_slice(b",\"index\":");
    write_json_str(out, &index.name);
    if routing.state == ShardState::Initializing {
        let alloc = index.unit_allocation(routing.shard_id.as_u32());
        let src = if routing.primary && alloc.empty_primary {
            "EMPTY_STORE"
        } else if routing.primary && alloc.history_id > 0 {
            "EXISTING_STORE"
        } else {
            "PEER"
        };
        out.extend_from_slice(b",\"recovery_source\":{\"type\":");
        write_json_str(out, src);
        out.push(b'}');
    }
    match &routing.node_id {
        Some(node) => {
            out.extend_from_slice(b",\"allocation_id\":{\"id\":");
            write_json_str(out, &allocation_id(index, routing.shard_id.as_u32(), node));
            out.push(b'}');
        }
        None => {
            let reason = if routing.primary && index.failed.contains(&routing.shard_id.as_u32()) {
                "ALLOCATION_FAILED"
            } else if index
                .unit_allocation(routing.shard_id.as_u32())
                .in_sync
                .is_empty()
            {
                "INDEX_CREATED"
            } else {
                "NODE_LEFT"
            };
            out.extend_from_slice(b",\"unassigned_info\":{\"reason\":");
            write_json_str(out, reason);
            out.extend_from_slice(
                b",\"at\":\"1970-01-01T00:00:00.000Z\",\"delayed\":false,\"allocation_status\":\"no_attempt\"}",
            );
        }
    }
    out.push(b'}');
}

/// `"routing_table":{...}` of the selected indices.
pub(crate) fn write_routing_table(out: &mut Vec<u8>, indices: &[&IndexView]) {
    out.extend_from_slice(b"\"routing_table\":{\"indices\":{");
    for (i, index) in indices.iter().enumerate() {
        if i > 0 {
            out.push(b',');
        }
        write_key(out, &index.name);
        out.extend_from_slice(b"{\"shards\":{");
        let mut first_shard = true;
        let mut at = 0;
        while at < index.routing.len() {
            let shard = index.routing[at].shard_id;
            let end = index.routing[at..]
                .iter()
                .position(|r| r.shard_id != shard)
                .map_or(index.routing.len(), |len| at + len);
            if !first_shard {
                out.push(b',');
            }
            first_shard = false;
            write_key(out, &shard.as_u32().to_string());
            out.push(b'[');
            for (j, routing) in index.routing[at..end].iter().enumerate() {
                if j > 0 {
                    out.push(b',');
                }
                write_routing_entry(out, index, routing);
            }
            out.push(b']');
            at = end;
        }
        out.extend_from_slice(b"}}");
    }
    out.extend_from_slice(b"}}");
}

/// `"routing_nodes":{...}`: unassigned copies, then the copies of every node.
pub(crate) fn write_routing_nodes(out: &mut Vec<u8>, view: &ClusterView, indices: &[&IndexView]) {
    out.extend_from_slice(b"\"routing_nodes\":{\"unassigned\":[");
    let mut first = true;
    for index in indices {
        for routing in index.routing.iter().filter(|r| r.node_id.is_none()) {
            if !first {
                out.push(b',');
            }
            first = false;
            write_routing_entry(out, index, routing);
        }
    }
    out.extend_from_slice(b"],\"nodes\":{");
    for (n, node) in view.nodes().iter().enumerate() {
        if n > 0 {
            out.push(b',');
        }
        write_key(out, node.id.as_str());
        out.push(b'[');
        let mut first = true;
        for index in indices {
            for routing in index
                .routing
                .iter()
                .filter(|r| r.node_id.as_ref() == Some(&node.id))
            {
                if !first {
                    out.push(b',');
                }
                first = false;
                write_routing_entry(out, index, routing);
            }
        }
        out.push(b']');
    }
    out.extend_from_slice(b"}}");
}

/// `"in_sync_allocations"` and `"primary_terms"` of one index inside `metadata`.
pub(crate) fn write_term_and_sync(out: &mut Vec<u8>, index: &IndexView) {
    out.extend_from_slice(b",\"primary_terms\":{");
    for shard in 0..index.number_of_shards {
        if shard > 0 {
            out.push(b',');
        }
        write_key(out, &shard.to_string());
        write_u64(out, index.unit_allocation(shard).primary_term);
    }
    out.extend_from_slice(b"},\"in_sync_allocations\":{");
    for shard in 0..index.number_of_shards {
        if shard > 0 {
            out.push(b',');
        }
        write_key(out, &shard.to_string());
        out.push(b'[');
        for (j, node) in index.unit_allocation(shard).in_sync.iter().enumerate() {
            if j > 0 {
                out.push(b',');
            }
            write_json_str(out, &allocation_id(index, shard, node));
        }
        out.push(b']');
    }
    out.push(b'}');
}

/// `"nodes":{...}` of `_cluster/state`.
pub(crate) fn write_state_nodes(out: &mut Vec<u8>, view: &ClusterView) {
    out.extend_from_slice(b"\"nodes\":{");
    for (i, node) in view.nodes().iter().enumerate() {
        if i > 0 {
            out.push(b',');
        }
        write_key(out, node.id.as_str());
        out.extend_from_slice(b"{\"name\":");
        write_json_str(out, &node.name);
        out.extend_from_slice(b",\"ephemeral_id\":");
        write_json_str(out, node.id.as_str());
        out.extend_from_slice(b",\"transport_address\":");
        write_json_str(out, &node.data_addr);
        out.extend_from_slice(b",\"attributes\":{");
        for (j, (key, value)) in node.attributes.iter().enumerate() {
            if j > 0 {
                out.push(b',');
            }
            write_key(out, key);
            write_json_str(out, value);
        }
        out.extend_from_slice(b"}}");
    }
    out.push(b'}');
}

/// Filters and orders a shard's started/relocating copies according to `preference`.
fn select_search_shard_copies<'a>(
    view: &ClusterView,
    index: &str,
    shard: u32,
    candidates: Vec<&'a ShardRouting>,
    preference: &SearchPreference,
) -> QuorixResult<Vec<&'a ShardRouting>> {
    let has_primary = candidates.iter().any(|r| r.primary);
    let picked: Vec<&'a ShardRouting> = match preference {
        SearchPreference::Default => candidates,
        SearchPreference::Local => {
            let (mut local, rest): (Vec<_>, Vec<_>) = candidates
                .into_iter()
                .partition(|r| r.node_id.as_ref() == Some(&view.local.id));
            local.extend(rest);
            local
        }
        SearchPreference::OnlyLocal => candidates
            .into_iter()
            .filter(|r| r.node_id.as_ref() == Some(&view.local.id))
            .collect(),
        SearchPreference::Primary => candidates.into_iter().filter(|r| r.primary).collect(),
        SearchPreference::PrimaryFirst => {
            let (mut primary, rest): (Vec<_>, Vec<_>) =
                candidates.into_iter().partition(|r| r.primary);
            primary.extend(rest);
            primary
        }
        SearchPreference::Replica => {
            if !has_primary {
                Vec::new()
            } else {
                candidates.into_iter().filter(|r| !r.primary).collect()
            }
        }
        SearchPreference::ReplicaFirst => {
            if !has_primary {
                Vec::new()
            } else {
                let (mut replicas, primary): (Vec<_>, Vec<_>) =
                    candidates.into_iter().partition(|r| !r.primary);
                replicas.extend(primary);
                replicas
            }
        }
        SearchPreference::SearchReplica => Vec::new(),
        SearchPreference::OnlyNodes(selectors) => {
            let matched = resolve_node_ids(
                view.nodes().iter().map(Arc::as_ref),
                Some(&view.local.id),
                view.manager.as_ref(),
                selectors,
            );
            let filtered: Vec<_> = candidates
                .into_iter()
                .filter(|r| r.node_id.as_ref().is_some_and(|id| matched.contains(id)))
                .collect();
            if filtered.is_empty() {
                return Err(QuorixError::IllegalArgument {
                    reason: only_nodes_error(selectors, index, shard),
                });
            }
            filtered
        }
        SearchPreference::PreferNodes(selectors) => {
            let matched = resolve_node_ids(
                view.nodes().iter().map(Arc::as_ref),
                Some(&view.local.id),
                view.manager.as_ref(),
                selectors,
            );
            let (mut preferred, rest): (Vec<_>, Vec<_>) = candidates
                .into_iter()
                .partition(|r| r.node_id.as_ref().is_some_and(|id| matched.contains(id)));
            preferred.extend(rest);
            preferred
        }
        SearchPreference::Custom(text) => {
            let mut list = candidates;
            list.sort_by_key(|r| {
                let node_id = r.node_id.as_ref();
                let hash = node_id.map_or(u64::MAX, |n| preference_hash(text, index, shard, n));
                (hash, node_id.map_or("", NodeId::as_str))
            });
            list
        }
    };
    Ok(picked)
}

/// Body of `_search_shards`: for every shard the matching started copies, and the nodes they are
/// on.
pub(crate) fn write_search_shards(
    out: &mut Vec<u8>,
    view: &ClusterView,
    indices: &[&IndexView],
    selected: &std::collections::BTreeMap<String, std::collections::BTreeSet<u32>>,
    aliases: &std::collections::BTreeMap<String, serde_json::Value>,
    preference: &SearchPreference,
) -> QuorixResult<()> {
    let mut used: Vec<&NodeId> = Vec::new();
    let mut shards = Vec::new();
    shards.push(b'[');
    let mut first_group = true;
    for index in indices {
        let mut at = 0;
        while at < index.routing.len() {
            let shard = index.routing[at].shard_id;
            let end = index.routing[at..]
                .iter()
                .position(|r| r.shard_id != shard)
                .map_or(index.routing.len(), |len| at + len);
            if selected
                .get(&index.name)
                .is_some_and(|shards| !shards.contains(&shard.as_u32()))
            {
                at = end;
                continue;
            }
            let candidates: Vec<&ShardRouting> = index.routing[at..end]
                .iter()
                .filter(|r| matches!(r.state, ShardState::Started | ShardState::Relocating))
                .collect();
            let chosen = select_search_shard_copies(
                view,
                &index.name,
                shard.as_u32(),
                candidates,
                preference,
            )?;
            if !first_group {
                shards.push(b',');
            }
            first_group = false;
            shards.push(b'[');
            let mut first = true;
            for routing in chosen {
                if !first {
                    shards.push(b',');
                }
                first = false;
                if let Some(node) = &routing.node_id
                    && !used.contains(&node)
                {
                    used.push(node);
                }
                write_routing_entry(&mut shards, index, routing);
            }
            shards.push(b']');
            at = end;
        }
    }
    shards.push(b']');
    out.extend_from_slice(b"{\"nodes\":{");
    let mut first = true;
    for node in view.nodes().iter().filter(|n| used.contains(&&n.id)) {
        if !first {
            out.push(b',');
        }
        first = false;
        write_key(out, node.id.as_str());
        out.extend_from_slice(b"{\"name\":");
        write_json_str(out, &node.name);
        out.extend_from_slice(b",\"ephemeral_id\":");
        write_json_str(out, node.id.as_str());
        out.extend_from_slice(b",\"transport_address\":");
        write_json_str(out, &node.data_addr);
        out.extend_from_slice(b",\"attributes\":{");
        for (j, (key, value)) in node.attributes.iter().enumerate() {
            if j > 0 {
                out.push(b',');
            }
            write_key(out, key);
            write_json_str(out, value);
        }
        out.extend_from_slice(b"}}");
    }
    out.extend_from_slice(b"},\"indices\":{");
    for (i, index) in indices.iter().enumerate() {
        if i > 0 {
            out.push(b',');
        }
        write_key(out, &index.name);
        match aliases.get(&index.name) {
            Some(body) => out.extend_from_slice(body.to_string().as_bytes()),
            None => out.extend_from_slice(b"{}"),
        }
    }
    out.extend_from_slice(b"},\"shards\":");
    out.extend_from_slice(&shards);
    out.push(b'}');
    Ok(())
}

/// Id, description and levels of a block.
type Block = (&'static str, &'static str, &'static str);

/// Blocks an index can carry: name of the setting, id, description and levels.
const INDEX_BLOCKS: [(&str, &str, &str, &str); 5] = [
    (
        "read_only",
        "5",
        "index read-only (api)",
        "\"write\",\"metadata_write\"",
    ),
    ("read", "7", "index read (api)", "\"read\""),
    ("write", "8", "index write (api)", "\"write\""),
    (
        "metadata",
        "9",
        "index metadata (api)",
        "\"metadata_read\",\"metadata_write\"",
    ),
    (
        "read_only_allow_delete",
        "12",
        "disk usage exceeded flood-stage watermark, index has read-only-allow-delete block",
        "\"write\",\"metadata_write\"",
    ),
];

/// `"blocks":{...}`: the missing manager and the blocks of all indices, whatever index the
/// request names.
pub(crate) fn write_blocks(out: &mut Vec<u8>, view: &ClusterView) {
    out.extend_from_slice(b"\"blocks\":{");
    let no_manager = view.manager_node().is_none();
    if no_manager {
        out.extend_from_slice(b"\"global\":{\"2\":{\"description\":\"no cluster-manager\",\"retryable\":true,\"levels\":[\"metadata_write\"]}}");
    }
    let mut blocked: Vec<(&str, Vec<Block>)> = Vec::new();
    for (name, uuid) in view.state.indices_by_name.iter() {
        let Some(meta) = view.state.index_by_uuid(uuid) else {
            continue;
        };
        let mut blocks = Vec::new();
        if crate::indices_ops::is_index_closed(meta) {
            blocks.push(("4", "index closed", "\"read\",\"write\""));
        }
        for (setting, id, description, levels) in INDEX_BLOCKS {
            if crate::indices_ops::has_index_block(meta, setting) {
                blocks.push((id, description, levels));
            }
        }
        if !blocks.is_empty() {
            blocked.push((name.as_ref(), blocks));
        }
    }
    blocked.sort_unstable_by_key(|(name, _)| *name);
    for (i, (name, blocks)) in blocked.iter().enumerate() {
        if i == 0 {
            if no_manager {
                out.push(b',');
            }
            out.extend_from_slice(b"\"indices\":{");
        } else {
            out.push(b',');
        }
        write_key(out, name);
        out.push(b'{');
        for (j, (id, description, levels)) in blocks.iter().enumerate() {
            if j > 0 {
                out.push(b',');
            }
            write_key(out, id);
            out.extend_from_slice(b"{\"description\":");
            write_json_str(out, description);
            out.extend_from_slice(b",\"retryable\":false,\"levels\":[");
            out.extend_from_slice(levels.as_bytes());
            out.extend_from_slice(b"]}");
        }
        out.push(b'}');
    }
    if !blocked.is_empty() {
        out.push(b'}');
    }
    out.push(b'}');
}

/// Percent of copies that are active, as text of `_cat/health`.
pub(crate) fn percent_text(value: f64) -> String {
    let mut out = Vec::new();
    write_percent(&mut out, value);
    format!("{}%", String::from_utf8_lossy(&out))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use quorix_common::{ClusterNode, ClusterState, IndexUuid, NodeId};

    use super::*;
    use crate::cluster_view::tests::{create, data_roles, join, node};

    fn two_node_view() -> ClusterView {
        let mut state = Arc::new(ClusterState::empty(IndexUuid::from_bytes([1; 16]), "test"));
        state = join(&state, node("n1", "first", &data_roles(), 1));
        state = join(&state, node("n2", "second", &data_roles(), 2));
        state = create(&state, "logs", 1);
        let local: Arc<ClusterNode> = Arc::clone(state.node(&NodeId::new("n1").unwrap()).unwrap());
        ClusterView::from_parts(state, Arc::clone(&local), Some(local.id.clone()))
    }

    #[test]
    fn shard_rows_show_primary_and_replica_on_their_nodes() {
        let view = two_node_view();
        let indices = view.select(None);
        let mut sizes = CopySizes::default();
        sizes.sizes.insert(
            ("logs".to_owned(), NodeId::new("n1").unwrap()),
            CopySize {
                docs: 3,
                deleted: 0,
                store: 10,
            },
        );
        let rows = shard_rows(&view, &indices, &sizes, |b| b.to_string());
        assert_eq!(rows.len(), 4);
        let primary = rows.iter().find(|r| r[1] == "0" && r[2] == "p").unwrap();
        assert_eq!(primary[3], "STARTED");
        assert_eq!(primary[4], "3");
        assert_eq!(primary[8], "first");
        let replica = rows.iter().find(|r| r[1] == "0" && r[2] == "r").unwrap();
        assert_eq!(replica[3], "INITIALIZING");
        assert_eq!(replica[8], "second");
        assert_eq!(replica[4], "");
    }

    #[test]
    fn routing_table_lists_every_copy_and_unassigned_ones_have_no_node() {
        let state = Arc::new(ClusterState::empty(IndexUuid::from_bytes([1; 16]), "test"));
        let state = join(&state, node("n1", "first", &data_roles(), 1));
        let state = create(&state, "logs", 1);
        let local = Arc::clone(state.node(&NodeId::new("n1").unwrap()).unwrap());
        let view = ClusterView::from_parts(state, Arc::clone(&local), Some(local.id.clone()));
        let indices = view.select(None);
        let mut out = Vec::new();
        out.push(b'{');
        write_routing_table(&mut out, &indices);
        out.push(b'}');
        let json: serde_json::Value = serde_json::from_slice(&out).unwrap();
        let shard0 = &json["routing_table"]["indices"]["logs"]["shards"]["0"];
        assert_eq!(shard0.as_array().unwrap().len(), 2);
        assert_eq!(shard0[0]["primary"], true);
        assert_eq!(shard0[1]["state"], "UNASSIGNED");
        assert!(shard0[1]["node"].is_null());
        let mut out = Vec::new();
        out.push(b'{');
        write_routing_nodes(&mut out, &view, &indices);
        out.push(b'}');
        let json: serde_json::Value = serde_json::from_slice(&out).unwrap();
        assert_eq!(
            json["routing_nodes"]["unassigned"]
                .as_array()
                .unwrap()
                .len(),
            2
        );
        assert_eq!(
            json["routing_nodes"]["nodes"]["n1"]
                .as_array()
                .unwrap()
                .len(),
            2
        );
    }

    #[test]
    fn allocation_rows_end_with_the_unassigned_copies() {
        let view = two_node_view();
        let sizes = CopySizes::default();
        let rows = allocation_rows(
            &view,
            view.nodes(),
            &sizes,
            &BTreeMap::new(),
            |b| b.to_string(),
            true,
        );
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0][0], "2");
        let manager = COLS_CAT_NODES
            .iter()
            .position(|c| c.name == "cluster_manager")
            .unwrap();
        let nodes = node_rows(&view, view.nodes(), false, |b| b.to_string());
        assert_eq!(nodes[0][manager], "*");
        assert_eq!(nodes[1][manager], "-");
    }

    #[test]
    fn name_chunks_splits_index_lists_within_byte_limit() {
        let names = vec![
            "idx-0001".to_owned(),
            "idx-0002".to_owned(),
            "idx-0003".to_owned(),
            "idx-0004".to_owned(),
        ];
        assert_eq!(
            name_chunks(&names, 17),
            vec!["idx-0001,idx-0002", "idx-0003,idx-0004"]
        );
        assert_eq!(name_chunks(&names, 4), names);
        assert!(name_chunks(&[], 16).is_empty());
    }
}
