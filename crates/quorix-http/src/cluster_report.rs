//! Rows and JSON of the reporting endpoints, built from [`ClusterView`]: per copy sizes,
//! `_cat` tables of shards, indices, nodes, allocation and recovery, and the routing part of
//! `_cluster/state`.

use std::collections::BTreeMap;
use std::sync::Arc;

use hyper::HeaderMap;
use quorix_common::{ClusterNode, NodeId, ShardRouting, ShardState};
use serde::Deserialize;

use crate::cluster_health::{Status, write_percent};
use crate::cluster_view::{ClusterView, IndexView, host_of, role_letters};
use crate::engine::SingleNodeEngine;
use crate::json_out::{write_bool, write_json_str, write_key, write_u64};
use crate::node_fanout::{FANOUT_TIMEOUT, get_from_nodes};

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
    /// Nodes that did not answer, with the reason.
    pub failures: Vec<(NodeId, String)>,
}

impl CopySizes {
    pub(crate) fn get(&self, index: &str, node: &NodeId) -> Option<CopySize> {
        self.sizes.get(&(index.to_owned(), node.clone())).copied()
    }

    /// Size of the primary copies of `index` (each shard shows the same numbers because a copy
    /// holds the whole index).
    pub(crate) fn primary(&self, index: &IndexView) -> CopySize {
        index
            .allocation
            .primary
            .as_ref()
            .and_then(|node| self.get(&index.name, node))
            .unwrap_or_default()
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
        sum
    }

    /// Bytes stored on one node over all indices that were asked for.
    pub(crate) fn store_on(&self, node: &NodeId) -> u64 {
        self.sizes
            .iter()
            .filter(|((_, n), _)| n == node)
            .map(|(_, size)| size.store)
            .sum()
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

fn percent_encode(raw: &str) -> String {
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
    let mut remote: Vec<Arc<ClusterNode>> = Vec::new();
    let mut local_names: Vec<String> = Vec::new();
    for index in indices {
        for node in index.copy_nodes() {
            if node == local {
                local_names.push(index.name.clone());
            } else if cluster.is_clustered()
                && let Some(n) = view.node(&node)
                && !remote.iter().any(|r| r.id == node)
            {
                remote.push(Arc::clone(n));
            }
        }
    }
    if !local_names.is_empty() {
        let engine = Arc::clone(engine);
        let names = local_names;
        let found = tokio::task::spawn_blocking(move || local_sizes(&engine, &names))
            .await
            .unwrap_or_default();
        for (name, size) in found {
            result.sizes.insert((name, local.clone()), size);
        }
    }
    if remote.is_empty() {
        return result;
    }
    let names: Vec<String> = indices.iter().map(|i| percent_encode(&i.name)).collect();
    let path = format!(
        "/_cat/indices/{}?format=json&bytes=b&h=index,docs.count,docs.deleted,store.size",
        names.join(",")
    );
    for reply in get_from_nodes(&cluster, &remote, &path, headers, FANOUT_TIMEOUT).await {
        let rows: Result<Vec<SizeRow>, String> = reply
            .body
            .and_then(|body| serde_json::from_slice(&body).map_err(|err| err.to_string()));
        match rows {
            Ok(rows) => {
                let number =
                    |text: Option<String>| text.and_then(|t| t.parse::<u64>().ok()).unwrap_or(0);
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
    result
}

// ----- _cat rows ----------------------------------------------------------------------------

fn bytes_text(value: u64, unit: impl Fn(u64) -> String) -> String {
    unit(value)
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
            let (docs, store) = match (&routing.node_id, routing.state) {
                (Some(id), ShardState::Started | ShardState::Relocating) => sizes
                    .get(&index.name, id)
                    .map_or((String::new(), String::new()), |s| {
                        (s.docs.to_string(), bytes_text(s.store, &unit))
                    }),
                _ => (String::new(), String::new()),
            };
            rows.push(vec![
                index.name.clone(),
                routing.shard_id.as_u32().to_string(),
                if routing.primary { "p" } else { "r" }.to_owned(),
                routing.state.as_str().to_owned(),
                docs,
                store,
                node.map_or_else(String::new, |n| host_of(&n.data_addr).to_owned()),
                node.map_or_else(String::new, |n| n.name.clone()),
            ]);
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
    unit: impl Fn(u64) -> String,
) -> Vec<Vec<String>> {
    indices
        .iter()
        .map(|index| {
            let primary = sizes.primary(index);
            let total = sizes.total(&index.name);
            vec![
                health
                    .get(&index.name)
                    .copied()
                    .unwrap_or(Status::Red)
                    .as_str()
                    .to_owned(),
                "open".to_owned(),
                index.name.clone(),
                index.uuid.to_hyphenated_string(),
                index.number_of_shards.to_string(),
                index.number_of_replicas.to_string(),
                primary.docs.to_string(),
                primary.deleted.to_string(),
                unit(total.store),
                unit(primary.store),
            ]
        })
        .collect()
}

/// `_cat/nodes`: one row per node.
pub(crate) fn node_rows(view: &ClusterView, nodes: &[Arc<ClusterNode>]) -> Vec<Vec<String>> {
    nodes
        .iter()
        .map(|node| {
            vec![
                host_of(&node.data_addr).to_owned(),
                "0".to_owned(),
                "0".to_owned(),
                "0".to_owned(),
                "0.00".to_owned(),
                "0.00".to_owned(),
                "0.00".to_owned(),
                role_letters(node),
                match &view.manager {
                    None => "x",
                    Some(id) if *id == node.id => "*",
                    Some(_) => "-",
                }
                .to_owned(),
                node.name.clone(),
            ]
        })
        .collect()
}

/// `_cat/allocation`: copies and bytes per node, then the copies that have no node.
pub(crate) fn allocation_rows(
    view: &ClusterView,
    nodes: &[Arc<ClusterNode>],
    sizes: &CopySizes,
    unit: impl Fn(u64) -> String,
    include_unassigned: bool,
) -> Vec<Vec<String>> {
    let mut rows: Vec<Vec<String>> = Vec::new();
    for node in nodes {
        let copies = view
            .indices()
            .iter()
            .flat_map(|index| index.routing.iter())
            .filter(|routing| routing.node_id.as_ref() == Some(&node.id))
            .count();
        let used = unit(sizes.store_on(&node.id));
        rows.push(vec![
            copies.to_string(),
            used.clone(),
            used,
            unit(0),
            unit(0),
            "0".to_owned(),
            host_of(&node.data_addr).to_owned(),
            host_of(&node.data_addr).to_owned(),
            node.name.clone(),
        ]);
    }
    if include_unassigned {
        let unassigned = view
            .indices()
            .iter()
            .flat_map(|index| index.routing.iter())
            .filter(|routing| routing.node_id.is_none())
            .count();
        if unassigned > 0 {
            rows.push(vec![
                unassigned.to_string(),
                String::new(),
                String::new(),
                String::new(),
                String::new(),
                String::new(),
                String::new(),
                String::new(),
                "UNASSIGNED".to_owned(),
            ]);
        }
    }
    rows
}

/// `_cat/recovery`: one row per assigned copy.
pub(crate) fn recovery_rows(
    view: &ClusterView,
    indices: &[&IndexView],
    sizes: &CopySizes,
    active_only: bool,
    unit: impl Fn(u64) -> String,
    time: &str,
) -> Vec<Vec<String>> {
    let mut rows = Vec::new();
    for index in indices {
        let primary_node = index
            .allocation
            .primary
            .as_ref()
            .and_then(|id| view.node(id));
        for routing in &index.routing {
            let Some(target) = routing.node_id.as_ref().and_then(|id| view.node(id)) else {
                continue;
            };
            let done = routing.state == ShardState::Started;
            if active_only && done {
                continue;
            }
            let bytes = unit(sizes.get(&index.name, &target.id).map_or(0, |s| s.store));
            let (kind, source_host, source_node) = match (routing.primary, primary_node) {
                (false, Some(source)) => (
                    "peer",
                    host_of(&source.data_addr).to_owned(),
                    source.name.clone(),
                ),
                _ => ("existing_store", "n/a".to_owned(), "n/a".to_owned()),
            };
            let percent = if done { "100.0%" } else { "0.0%" };
            rows.push(vec![
                index.name.clone(),
                routing.shard_id.as_u32().to_string(),
                time.to_owned(),
                kind.to_owned(),
                if done { "done" } else { "index" }.to_owned(),
                source_host,
                source_node,
                host_of(&target.data_addr).to_owned(),
                target.name.clone(),
                "n/a".to_owned(),
                "n/a".to_owned(),
                "0".to_owned(),
                "0".to_owned(),
                "100.0%".to_owned(),
                "0".to_owned(),
                bytes.clone(),
                if done { bytes.clone() } else { unit(0) },
                percent.to_owned(),
                bytes,
                "0".to_owned(),
                "0".to_owned(),
                "100.0%".to_owned(),
            ]);
        }
    }
    rows
}

// ----- _cluster/state -----------------------------------------------------------------------

/// Identifier of one copy, stable while the copy stays on its node.
pub(crate) fn allocation_id(index: &IndexView, shard: u32, node: &NodeId) -> String {
    format!("{}-{shard}-{node}", index.uuid.to_hyphenated_string())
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
    out.extend_from_slice(b",\"relocating_node\":null,\"shard\":");
    write_u64(out, u64::from(routing.shard_id.as_u32()));
    out.extend_from_slice(b",\"index\":");
    write_json_str(out, &index.name);
    if routing.state == ShardState::Initializing {
        out.extend_from_slice(b",\"recovery_source\":{\"type\":\"PEER\"}");
    }
    match &routing.node_id {
        Some(node) => {
            out.extend_from_slice(b",\"allocation_id\":{\"id\":");
            write_json_str(out, &allocation_id(index, routing.shard_id.as_u32(), node));
            out.push(b'}');
        }
        None => {
            let reason = if index.allocation.in_sync.is_empty() {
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
        write_u64(out, index.allocation.primary_term);
    }
    out.extend_from_slice(b"},\"in_sync_allocations\":{");
    for shard in 0..index.number_of_shards {
        if shard > 0 {
            out.push(b',');
        }
        write_key(out, &shard.to_string());
        out.push(b'[');
        for (j, node) in index.allocation.in_sync.iter().enumerate() {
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

/// Body of `_search_shards`: for every shard the started copies, and the nodes they are on.
pub(crate) fn write_search_shards(
    out: &mut Vec<u8>,
    view: &ClusterView,
    indices: &[&IndexView],
    keep: &dyn Fn(&IndexView, u32) -> bool,
) {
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
            if !keep(index, shard.into()) {
                at = end;
                continue;
            }
            if !first_group {
                shards.push(b',');
            }
            first_group = false;
            shards.push(b'[');
            let mut first = true;
            for routing in index.routing[at..end]
                .iter()
                .filter(|r| matches!(r.state, ShardState::Started | ShardState::Relocating))
            {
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
        out.extend_from_slice(b"{}");
    }
    out.extend_from_slice(b"},\"shards\":");
    out.extend_from_slice(&shards);
    out.push(b'}');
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
        assert_eq!(primary[7], "first");
        let replica = rows.iter().find(|r| r[1] == "0" && r[2] == "r").unwrap();
        assert_eq!(replica[3], "INITIALIZING");
        assert_eq!(replica[7], "second");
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
        let rows = allocation_rows(&view, view.nodes(), &sizes, |b| b.to_string(), true);
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0][0], "2");
        assert_eq!(node_rows(&view, view.nodes())[0][8], "*");
    }
}
