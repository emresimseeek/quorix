//! OpenSearch-compatible Murmur3 shard routing and coordinator request forwarding.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`) and zero hot-path JSON DOM allocations.

#![deny(unsafe_code)]

use std::collections::BTreeMap;

use quorix_common::{
    ClusterState, IndexMetadata, NodeId, QuorixError, QuorixResult, ShardId, ShardState,
    calculate_partitioned_shard_id, calculate_shard_id,
};
use serde::{Deserialize, Serialize};

/// Index setting key for OpenSearch `index.routing_partition_size`.
pub const ROUTING_PARTITION_SIZE_SETTING: &str = "index.routing_partition_size";

/// Computes the target [`ShardId`] for a routing key using OpenSearch Murmur3 UTF-16LE hashing.
///
/// When `routing_partition_size` is `Some(p)` with `p > 1`, the partitioned formula is applied
/// with `routing_key` as both the routing value and fallback identifier; use
/// [`compute_doc_shard_id`] when a distinct document `_id` is available.
pub fn compute_shard_id(
    routing_key: &str,
    num_shards: u32,
    routing_partition_size: Option<u32>,
) -> QuorixResult<ShardId> {
    match routing_partition_size {
        None | Some(1) => calculate_shard_id(routing_key, num_shards, 1),
        Some(partition_size) => {
            calculate_partitioned_shard_id(routing_key, routing_key, partition_size, num_shards, 1)
        }
    }
}

/// Computes the OpenSearch target [`ShardId`] for a document write or lookup.
///
/// Matches OpenSearch 3.10.1 routing semantics:
/// - The effective routing key is `routing.unwrap_or(doc_id)`.
/// - When `routing_partition_size > 1`, `hash(effective_routing) + floorMod(hash(doc_id), p)`
///   constrains documents for the same routing key to `p` contiguous shards.
pub fn compute_doc_shard_id(
    doc_id: &str,
    routing: Option<&str>,
    num_shards: u32,
    routing_partition_size: Option<u32>,
) -> QuorixResult<ShardId> {
    let effective_routing = routing.unwrap_or(doc_id);
    match routing_partition_size {
        None | Some(1) => calculate_shard_id(effective_routing, num_shards, 1),
        Some(partition_size) => {
            calculate_partitioned_shard_id(doc_id, effective_routing, partition_size, num_shards, 1)
        }
    }
}

/// Computes the target [`ShardId`] using full [`IndexMetadata`] routing settings
/// (`routing_num_shards`, `routing_factor`, and optional `index.routing_partition_size`).
pub fn compute_index_doc_shard_id(
    metadata: &IndexMetadata,
    doc_id: &str,
    routing: Option<&str>,
) -> QuorixResult<ShardId> {
    let effective_routing = routing.unwrap_or(doc_id);
    let routing_num_shards = metadata.settings.routing_num_shards;
    let routing_factor = metadata.settings.routing_factor;
    let partition_size = metadata
        .settings
        .extra
        .get(ROUTING_PARTITION_SIZE_SETTING)
        .and_then(|v| v.parse::<u32>().ok());

    match partition_size {
        None | Some(1) => calculate_shard_id(effective_routing, routing_num_shards, routing_factor),
        Some(p) => calculate_partitioned_shard_id(
            doc_id,
            effective_routing,
            p,
            routing_num_shards,
            routing_factor,
        ),
    }
}

/// Single `_bulk` write item routed to a target primary shard on Plane 2.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BulkRouteItem {
    /// Target index name.
    pub index: String,
    /// Document `_id`.
    pub id: String,
    /// Optional explicit `_routing` value.
    pub routing: Option<String>,
    /// Raw encoded item payload (zero JSON DOM allocation).
    pub payload: Vec<u8>,
}

/// Batched `_bulk` items grouped for a single target `(node_id, shard_id, index)` primary copy.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BulkNodeBatch {
    /// Target primary node ID.
    pub node_id: NodeId,
    /// Target primary shard ID.
    pub shard_id: ShardId,
    /// Target index name.
    pub index: String,
    /// Ordered items assigned to this primary shard.
    pub items: Vec<BulkRouteItem>,
}

/// Single `_mget` item routed to a started shard copy on Plane 1.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MgetRouteItem {
    /// Target index name.
    pub index: String,
    /// Document `_id`.
    pub id: String,
    /// Optional explicit `_routing` value.
    pub routing: Option<String>,
}

/// Batched `_mget` items grouped for a single ARS-selected `(node_id, shard_id, index)` copy.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MgetShardBatch {
    /// Selected node ID hosting a started shard copy.
    pub node_id: NodeId,
    /// Target shard ID.
    pub shard_id: ShardId,
    /// Target index name.
    pub index: String,
    /// Ordered items assigned to this shard copy.
    pub items: Vec<MgetRouteItem>,
}

/// Single `_msearch` sub-request awaiting shard fan-out.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MsearchSubRequest {
    /// Target index name.
    pub index: String,
    /// Optional explicit `_routing` value restricting fan-out to a single shard.
    pub routing: Option<String>,
    /// Raw encoded search request bytes (zero JSON DOM allocation).
    pub body: Vec<u8>,
}

/// Planned fan-out target list for a single `_msearch` sub-request.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MsearchSubRoute {
    /// Original zero-based position in the `_msearch` request array.
    pub request_index: usize,
    /// Target index name.
    pub index: String,
    /// Selected `(shard_id, node_id)` targets in ascending shard order.
    pub targets: Vec<(ShardId, NodeId)>,
    /// Raw encoded search request bytes forwarded to each target shard.
    pub body: Vec<u8>,
}

/// Stateless coordinator router resolving target shards and batching forwarded requests.
#[derive(Debug, Default, Clone, Copy)]
pub struct CoordinatorRouter;

impl CoordinatorRouter {
    /// Creates a new [`CoordinatorRouter`].
    #[must_use]
    pub const fn new() -> Self {
        Self
    }

    /// Resolves the [`NodeId`] hosting the started primary copy for `(index, shard_id)`.
    pub fn resolve_primary(
        state: &ClusterState,
        index: &str,
        shard_id: ShardId,
    ) -> QuorixResult<NodeId> {
        let meta = lookup_index(state, index)?;
        for routing in meta.shards.iter() {
            if routing.shard_id == shard_id
                && routing.primary
                && routing.state == ShardState::Started
                && let Some(node_id) = routing.node_id.clone()
            {
                return Ok(node_id);
            }
        }
        Err(QuorixError::UnavailableShards {
            index: index.to_owned(),
            index_uuid: None,
            shard: Some(shard_id),
            reason: "primary shard is not STARTED or has no assigned node".to_owned(),
        })
    }

    /// Resolves all [`NodeId`]s hosting a `STARTED` copy (primary or replica) for
    /// `(index, shard_id)`.
    pub fn resolve_started_copies(
        state: &ClusterState,
        index: &str,
        shard_id: ShardId,
    ) -> QuorixResult<Vec<NodeId>> {
        let meta = lookup_index(state, index)?;
        let mut nodes = Vec::new();
        for routing in meta.shards.iter() {
            if routing.shard_id == shard_id
                && routing.state == ShardState::Started
                && let Some(node_id) = routing.node_id.clone()
            {
                nodes.push(node_id);
            }
        }
        if nodes.is_empty() {
            return Err(QuorixError::UnavailableShards {
                index: index.to_owned(),
                index_uuid: None,
                shard: Some(shard_id),
                reason: "no STARTED shard copy available".to_owned(),
            });
        }
        Ok(nodes)
    }

    /// Resolves every shard of `index` to its list of `STARTED` candidate [`NodeId`]s.
    pub fn resolve_index_shards(
        state: &ClusterState,
        index: &str,
    ) -> QuorixResult<BTreeMap<ShardId, Vec<NodeId>>> {
        let meta = lookup_index(state, index)?;
        let mut shards: BTreeMap<ShardId, Vec<NodeId>> = BTreeMap::new();
        for routing in meta.shards.iter() {
            if routing.state == ShardState::Started
                && let Some(node_id) = routing.node_id.clone()
            {
                shards.entry(routing.shard_id).or_default().push(node_id);
            }
        }
        if shards.is_empty() {
            return Err(QuorixError::UnavailableShards {
                index: index.to_owned(),
                index_uuid: None,
                shard: None,
                reason: "index has no STARTED shards".to_owned(),
            });
        }
        Ok(shards)
    }

    /// Resolves the target primary `(ShardId, NodeId)` for a `_doc` write.
    pub fn route_doc_write(
        state: &ClusterState,
        index: &str,
        doc_id: &str,
        routing: Option<&str>,
    ) -> QuorixResult<(ShardId, NodeId)> {
        let meta = lookup_index(state, index)?;
        let shard_id = compute_index_doc_shard_id(meta, doc_id, routing)?;
        let primary_node = Self::resolve_primary(state, index, shard_id)?;
        Ok((shard_id, primary_node))
    }

    /// Batches `_bulk` write items by target primary `(node_id, shard_id, index)` for Plane 2
    /// forwarding.
    pub fn batch_bulk_by_primary(
        state: &ClusterState,
        items: Vec<BulkRouteItem>,
    ) -> QuorixResult<Vec<BulkNodeBatch>> {
        let mut grouped: BTreeMap<(NodeId, ShardId, String), Vec<BulkRouteItem>> = BTreeMap::new();
        for item in items {
            let (shard_id, primary_node) =
                Self::route_doc_write(state, &item.index, &item.id, item.routing.as_deref())?;
            grouped
                .entry((primary_node, shard_id, item.index.clone()))
                .or_default()
                .push(item);
        }
        Ok(grouped
            .into_iter()
            .map(|((node_id, shard_id, index), items)| BulkNodeBatch {
                node_id,
                shard_id,
                index,
                items,
            })
            .collect())
    }

    /// Batches `_mget` read items by `(node_id, shard_id, index)` using `select_node` (typically
    /// backed by ARS) to pick one started copy per shard.
    pub fn batch_mget_by_shard<F>(
        state: &ClusterState,
        items: Vec<MgetRouteItem>,
        mut select_node: F,
    ) -> QuorixResult<Vec<MgetShardBatch>>
    where
        F: FnMut(&[NodeId]) -> QuorixResult<NodeId>,
    {
        let mut selected_for_shard: BTreeMap<(String, ShardId), NodeId> = BTreeMap::new();
        let mut grouped: BTreeMap<(NodeId, ShardId, String), Vec<MgetRouteItem>> = BTreeMap::new();

        for item in items {
            let meta = lookup_index(state, &item.index)?;
            let shard_id = compute_index_doc_shard_id(meta, &item.id, item.routing.as_deref())?;
            let key = (item.index.clone(), shard_id);
            let node_id = if let Some(cached) = selected_for_shard.get(&key) {
                cached.clone()
            } else {
                let candidates = Self::resolve_started_copies(state, &item.index, shard_id)?;
                let chosen = select_node(&candidates)?;
                selected_for_shard.insert(key, chosen.clone());
                chosen
            };
            grouped
                .entry((node_id, shard_id, item.index.clone()))
                .or_default()
                .push(item);
        }

        Ok(grouped
            .into_iter()
            .map(|((node_id, shard_id, index), items)| MgetShardBatch {
                node_id,
                shard_id,
                index,
                items,
            })
            .collect())
    }

    /// Plans fan-out targets for `_msearch` sub-requests, selecting one healthy copy per target
    /// shard via `select_node`.
    pub fn plan_msearch<F>(
        state: &ClusterState,
        requests: Vec<MsearchSubRequest>,
        mut select_node: F,
    ) -> QuorixResult<Vec<MsearchSubRoute>>
    where
        F: FnMut(&[NodeId]) -> QuorixResult<NodeId>,
    {
        let mut routes = Vec::with_capacity(requests.len());
        for (request_index, req) in requests.into_iter().enumerate() {
            let mut targets = Vec::new();
            if let Some(routing_key) = req.routing.as_deref() {
                let meta = lookup_index(state, &req.index)?;
                let shard_id = compute_index_doc_shard_id(meta, routing_key, Some(routing_key))?;
                let candidates = Self::resolve_started_copies(state, &req.index, shard_id)?;
                let chosen = select_node(&candidates)?;
                targets.push((shard_id, chosen));
            } else {
                let shards = Self::resolve_index_shards(state, &req.index)?;
                for (shard_id, candidates) in shards {
                    let chosen = select_node(&candidates)?;
                    targets.push((shard_id, chosen));
                }
            }
            routes.push(MsearchSubRoute {
                request_index,
                index: req.index,
                targets,
                body: req.body,
            });
        }
        Ok(routes)
    }
}

fn lookup_index<'a>(state: &'a ClusterState, index: &str) -> QuorixResult<&'a IndexMetadata> {
    state
        .index_by_name(index)
        .map(std::convert::AsRef::as_ref)
        .ok_or_else(|| QuorixError::IndexNotFound {
            index: index.to_owned(),
            index_uuid: None,
        })
}
