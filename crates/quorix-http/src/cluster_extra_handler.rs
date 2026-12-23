//! HTTP handlers for the remaining `cluster`, `nodes`, `replication` (CCR), `wlm`, and
//! `_remote/info` (CCS) endpoints.
//!
//! All request bodies are parsed through the zero-DOM `parse_document_dedup` SAX parser and all
//! responses are streamed via `json_out` writers without allocating a JSON DOM.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::RwLock;

use hyper::body::Bytes;
use hyper::header::{CONTENT_TYPE, HeaderValue};
use hyper::{Response, StatusCode};
use quorix_cluster::{
    FollowerReplication, QueryGroup, QueryGroupStats, ResiliencyMode, ResourceLimits, WlmNodeStats,
};
use quorix_common::{NodeId, QuorixError, QuorixResult, wildcard_match};
use serde::{Deserialize, Serialize};

use crate::engine::SingleNodeEngine;
use crate::handshake::NodeHandshakeInfo;
use crate::json_out::{write_bool, write_f64, write_i64, write_json_str, write_key, write_u64};
use crate::router::{HttpMethod, MethodMask, RouteDef};
use crate::sax::{ArenaNumber, ArenaValue, DedupObject, DocArenaPool, parse_document_dedup};
use crate::server::{
    FullBytesBody, HttpRequestContext, MatchedRoute, OwnedPathParam, json_response,
};

type Resp = Response<FullBytesBody>;

const DEFAULT_NODE_ID: &str = "quorix-node-1";
const DEFAULT_NODE_IP: &str = "127.0.0.1";
const DEFAULT_TRANSPORT_ADDR: &str = "127.0.0.1:9300";
const TEXT_PLAIN_CONTENT_TYPE: &str = "text/plain; charset=UTF-8";

// ---------------------------------------------------------------------------------------------
// Extra routes (WLM stats, which are not part of the pinned OpenAPI route table)
// ---------------------------------------------------------------------------------------------

const WLM_STATS_ROUTE: RouteDef = RouteDef {
    id: u16::MAX - 1,
    method: HttpMethod::Get,
    path_template: "/_wlm/stats",
    namespace: "wlm",
    operation_id: "wlm.stats.0",
    operation_group: "wlm.stats",
    tier: 4,
    param_names: &[],
};

const WLM_NODE_STATS_ROUTE: RouteDef = RouteDef {
    id: u16::MAX,
    method: HttpMethod::Get,
    path_template: "/_wlm/{node_id}/stats",
    namespace: "wlm",
    operation_id: "wlm.stats.1",
    operation_group: "wlm.stats",
    tier: 4,
    param_names: &["node_id"],
};

/// Matches `GET /_wlm/stats` and `GET /_wlm/{node_id}/stats` as fallback routes after the
/// static OpenAPI DFA fails to resolve the path.
#[must_use]
pub fn match_cluster_extra_route(method: HttpMethod, path: &str) -> Option<MatchedRoute> {
    if method != HttpMethod::Get {
        return None;
    }
    if path == "/_wlm/stats" {
        return Some(MatchedRoute {
            route: &WLM_STATS_ROUTE,
            params: Vec::new(),
            allowed_methods: MethodMask::GET,
            is_cors_preflight: false,
            is_implicit_head: false,
        });
    }
    let rest = path.strip_prefix("/_wlm/")?;
    let node_id = rest.strip_suffix("/stats")?;
    if node_id.is_empty() || node_id.contains('/') || node_id == "query_group" {
        return None;
    }
    Some(MatchedRoute {
        route: &WLM_NODE_STATS_ROUTE,
        params: vec![OwnedPathParam {
            name: "node_id",
            value: node_id.to_owned(),
        }],
        allowed_methods: MethodMask::GET,
        is_cors_preflight: false,
        is_implicit_head: false,
    })
}

// ---------------------------------------------------------------------------------------------
// Cluster admin auxiliary state (voting exclusions, decommission awareness, weighted routing)
// ---------------------------------------------------------------------------------------------

/// One voting configuration exclusion entry.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VotingConfigExclusion {
    /// Excluded node id, when supplied.
    pub node_id: Option<String>,
    /// Excluded node name, when supplied.
    pub node_name: Option<String>,
}

/// Result of a decommission awareness status query.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecommissionAwarenessStatus {
    /// Awareness attribute name.
    pub attribute_name: String,
    /// Decommissioned values for this attribute.
    pub decommissioned_values: Vec<String>,
    /// `"COMPLETED"` when values are decommissioned, otherwise `"NOT_STARTED"`.
    pub status: &'static str,
}

/// Thread-safe auxiliary cluster admin state shared by the HTTP handlers.
#[derive(Debug, Default)]
pub struct ClusterAdminState {
    voting_exclusions: RwLock<Vec<VotingConfigExclusion>>,
    decommission: RwLock<BTreeMap<String, BTreeSet<String>>>,
    weighted_routing: RwLock<BTreeMap<String, BTreeMap<String, f64>>>,
}

impl ClusterAdminState {
    /// Creates empty auxiliary cluster admin state.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds voting configuration exclusions from node ids and/or node names.
    pub fn add_voting_exclusions(
        &self,
        node_ids: &[String],
        node_names: &[String],
    ) -> QuorixResult<()> {
        if node_ids.is_empty() && node_names.is_empty() {
            return Err(QuorixError::IllegalArgument {
                reason: "must specify at least one of [node_ids] or [node_names]".to_owned(),
            });
        }
        let mut guard = self
            .voting_exclusions
            .write()
            .unwrap_or_else(|e| e.into_inner());
        let mut push_unique = |entry: VotingConfigExclusion| {
            if !guard.contains(&entry) {
                guard.push(entry);
            }
        };
        for node_id in node_ids {
            let node_id = node_id.trim();
            if !node_id.is_empty() {
                push_unique(VotingConfigExclusion {
                    node_id: Some(node_id.to_owned()),
                    node_name: None,
                });
            }
        }
        for node_name in node_names {
            let node_name = node_name.trim();
            if !node_name.is_empty() {
                push_unique(VotingConfigExclusion {
                    node_id: None,
                    node_name: Some(node_name.to_owned()),
                });
            }
        }
        Ok(())
    }

    /// Returns all current voting configuration exclusions.
    #[must_use]
    pub fn voting_config_exclusions(&self) -> Vec<VotingConfigExclusion> {
        self.voting_exclusions
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Clears voting configuration exclusions, returning how many were removed.
    pub fn clear_voting_config_exclusions(&self) -> usize {
        let mut guard = self
            .voting_exclusions
            .write()
            .unwrap_or_else(|e| e.into_inner());
        let count = guard.len();
        guard.clear();
        count
    }

    /// Marks an awareness attribute value as decommissioned.
    pub fn decommission_awareness_attribute(
        &self,
        attribute: &str,
        value: &str,
    ) -> QuorixResult<()> {
        if attribute.trim().is_empty() || value.trim().is_empty() {
            return Err(QuorixError::IllegalArgument {
                reason:
                    "[awareness_attribute_name] and [awareness_attribute_value] must not be empty"
                        .to_owned(),
            });
        }
        let mut guard = self.decommission.write().unwrap_or_else(|e| e.into_inner());
        guard
            .entry(attribute.to_owned())
            .or_default()
            .insert(value.to_owned());
        Ok(())
    }

    /// Returns decommission awareness status for `attribute`.
    #[must_use]
    pub fn decommission_status(&self, attribute: &str) -> DecommissionAwarenessStatus {
        let guard = self.decommission.read().unwrap_or_else(|e| e.into_inner());
        let values: Vec<String> = guard
            .get(attribute)
            .map(|set| set.iter().cloned().collect())
            .unwrap_or_default();
        let status = if values.is_empty() {
            "NOT_STARTED"
        } else {
            "COMPLETED"
        };
        DecommissionAwarenessStatus {
            attribute_name: attribute.to_owned(),
            decommissioned_values: values,
            status,
        }
    }

    /// Clears decommission awareness state for one attribute (or all when `None`).
    pub fn clear_decommission_awareness(&self, attribute: Option<&str>) -> usize {
        let mut guard = self.decommission.write().unwrap_or_else(|e| e.into_inner());
        if let Some(attr) = attribute {
            return guard.remove(attr).map_or(0, |set| set.len());
        }
        let count = guard.len();
        guard.clear();
        count
    }

    /// Stores weighted routing weights for an awareness attribute.
    pub fn set_weighted_routing(&self, attribute: &str, weights: BTreeMap<String, f64>) {
        let mut guard = self
            .weighted_routing
            .write()
            .unwrap_or_else(|e| e.into_inner());
        guard.insert(attribute.to_owned(), weights);
    }

    /// Returns weighted routing weights for an awareness attribute.
    #[must_use]
    pub fn weighted_routing(&self, attribute: &str) -> BTreeMap<String, f64> {
        self.weighted_routing
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(attribute)
            .cloned()
            .unwrap_or_default()
    }

    /// Clears weighted routing weights for one attribute or all attributes.
    pub fn clear_weighted_routing(&self, attribute: Option<&str>) -> usize {
        let mut guard = self
            .weighted_routing
            .write()
            .unwrap_or_else(|e| e.into_inner());
        if let Some(attr) = attribute {
            return usize::from(guard.remove(attr).is_some());
        }
        let count = guard.len();
        guard.clear();
        count
    }
}

// ---------------------------------------------------------------------------------------------
// Dispatch
// ---------------------------------------------------------------------------------------------

/// Dispatches all `cluster.*`, `nodes.*`, `replication.*`, `wlm.*`, and `cluster.remote_info`
/// operation groups handled by this module.
pub(crate) fn dispatch_cluster_extra(
    engine: &SingleNodeEngine,
    info: &NodeHandshakeInfo,
    ctx: &HttpRequestContext,
) -> Option<QuorixResult<Resp>> {
    match ctx.matched.route.operation_group {
        "cluster.state" => Some(op_cluster_state(engine, info, ctx)),
        "cluster.pending_tasks" => Some(op_pending_tasks(info)),
        "cluster.post_voting_config_exclusions" => {
            Some(op_post_voting_config_exclusions(engine, ctx))
        }
        "cluster.delete_voting_config_exclusions" => {
            Some(op_delete_voting_config_exclusions(engine, info))
        }
        "cluster.put_decommission_awareness" => Some(op_put_decommission_awareness(engine, ctx)),
        "cluster.get_decommission_awareness" => Some(op_get_decommission_awareness(engine, ctx)),
        "cluster.delete_decommission_awareness" => {
            Some(op_delete_decommission_awareness(engine, info))
        }
        "cluster.get_weighted_routing" => Some(op_get_weighted_routing(engine, ctx)),
        "cluster.put_weighted_routing" => Some(op_put_weighted_routing(engine, ctx)),
        "cluster.delete_weighted_routing" => Some(op_delete_weighted_routing(engine, info)),
        "cluster.remote_info" => Some(op_remote_info(engine)),
        "nodes.hot_threads" => Some(op_hot_threads(info, ctx)),
        "nodes.usage" => Some(op_nodes_usage(engine, info, ctx)),
        "nodes.reload_secure_settings" => Some(op_reload_secure_settings(info, ctx)),
        // CCR: all 11 OpenSearch replication operations.
        "replication.create_replication_rule" => Some(op_create_autofollow(engine, ctx)),
        "replication.delete_replication_rule" => Some(op_delete_autofollow(engine, ctx)),
        "replication.autofollow_stats" => Some(op_autofollow_stats(engine, info)),
        "replication.start" => Some(op_start_follower(engine, ctx)),
        "replication.pause" => Some(op_pause_follower(engine, ctx)),
        "replication.resume" => Some(op_resume_follower(engine, ctx)),
        "replication.stop" => Some(op_stop_follower(engine, ctx)),
        "replication.update_settings" => Some(op_update_follower(engine, ctx)),
        "replication.status" => Some(op_follower_status(engine, ctx)),
        "replication.leader_stats" => Some(op_leader_stats(engine, info)),
        "replication.follower_stats" => Some(op_follower_stats(engine, info)),
        // WLM: 5 query group ops + stats.
        "wlm.create_query_group" => Some(op_create_query_group(engine, ctx)),
        "wlm.get_query_group" => Some(op_get_query_group(engine, ctx)),
        "wlm.update_query_group" => Some(op_update_query_group(engine, ctx)),
        "wlm.delete_query_group" => Some(op_delete_query_group(engine, ctx)),
        "wlm.stats" => Some(op_wlm_stats(engine, info, ctx)),
        _ => None,
    }
}

// ---------------------------------------------------------------------------------------------
// Shared helpers
// ---------------------------------------------------------------------------------------------

fn ok_json(status: StatusCode, body: Vec<u8>) -> Resp {
    json_response(status, Bytes::from(body))
}

fn ack_json() -> Resp {
    ok_json(StatusCode::OK, br#"{"acknowledged":true}"#.to_vec())
}

fn text_plain(body: String) -> Resp {
    let mut resp = Response::new(FullBytesBody::new(Bytes::from(body)));
    *resp.status_mut() = StatusCode::OK;
    resp.headers_mut().insert(
        CONTENT_TYPE,
        HeaderValue::from_static(TEXT_PLAIN_CONTENT_TYPE),
    );
    resp
}

fn required_path_param<'a>(ctx: &'a HttpRequestContext, name: &str) -> QuorixResult<&'a str> {
    ctx.matched
        .param(name)
        .filter(|value| !value.is_empty())
        .ok_or_else(|| QuorixError::IllegalArgument {
            reason: format!("missing required path parameter [{name}]"),
        })
}

fn arena_string<'a>(obj: &'a DedupObject<'a>, key: &str) -> Option<&'a str> {
    match obj.get(key) {
        Some(ArenaValue::Str(s)) => Some(*s),
        _ => None,
    }
}

fn arena_bool(obj: &DedupObject<'_>, key: &str) -> Option<bool> {
    match obj.get(key) {
        Some(ArenaValue::Bool(b)) => Some(*b),
        _ => None,
    }
}

fn arena_u64(obj: &DedupObject<'_>, key: &str) -> Option<u64> {
    match obj.get(key) {
        Some(ArenaValue::Number(n)) => n.as_u64(),
        _ => None,
    }
}

fn arena_number_to_string(number: ArenaNumber<'_>) -> String {
    number.as_raw_str().to_owned()
}

fn now_epoch_millis() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
}

fn write_string_map(out: &mut Vec<u8>, map: &BTreeMap<String, String>) {
    out.push(b'{');
    for (i, (key, value)) in map.iter().enumerate() {
        if i > 0 {
            out.push(b',');
        }
        write_key(out, key);
        write_json_str(out, value);
    }
    out.push(b'}');
}

fn node_matches_filter(info: &NodeHandshakeInfo, filter: Option<&str>) -> bool {
    let Some(raw) = filter else {
        return true;
    };
    let raw = raw.trim();
    if raw.is_empty() || raw == "_all" || raw == "_local" || raw == "*" {
        return true;
    }
    raw.split(',').map(str::trim).any(|part| {
        part == "_all"
            || part == "_local"
            || part == DEFAULT_NODE_ID
            || part == info.name
            || wildcard_match(part, DEFAULT_NODE_ID)
            || wildcard_match(part, &info.name)
    })
}

// ---------------------------------------------------------------------------------------------
// Cluster endpoints
// ---------------------------------------------------------------------------------------------

fn op_cluster_state(
    engine: &SingleNodeEngine,
    info: &NodeHandshakeInfo,
    ctx: &HttpRequestContext,
) -> QuorixResult<Resp> {
    let metrics_raw = ctx.matched.param("metric").unwrap_or("_all");
    let metrics: Vec<&str> = metrics_raw
        .split(',')
        .map(str::trim)
        .filter(|m| !m.is_empty())
        .collect();
    let want = |name: &str| metrics.contains(&"_all") || metrics.contains(&name);

    let index_filter = ctx.matched.param("index");
    let filter_parts: Vec<&str> = index_filter
        .map(|raw| {
            raw.split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .collect()
        })
        .unwrap_or_default();
    let index_selected = |name: &str| {
        filter_parts.is_empty()
            || filter_parts.iter().any(|pattern| {
                *pattern == "_all" || *pattern == name || wildcard_match(pattern, name)
            })
    };

    let state = engine.store.current_state();
    let node_id = NodeId::new(DEFAULT_NODE_ID).expect("static node id");
    let node_id_str = node_id.as_str();
    let mut selected_indices: Vec<(String, std::sync::Arc<quorix_common::IndexMetadata>)> =
        Vec::new();
    for (name, uuid) in state.indices_by_name.iter() {
        if index_selected(name)
            && let Some(meta) = state.index_by_uuid(uuid)
        {
            selected_indices.push((name.to_owned(), std::sync::Arc::clone(meta)));
        }
    }
    selected_indices.sort_by(|a, b| a.0.cmp(&b.0));

    let mut out = Vec::with_capacity(2048);
    out.push(b'{');
    write_key(&mut out, "cluster_name");
    write_json_str(&mut out, &info.cluster_name);
    out.extend_from_slice(b",\"cluster_uuid\":");
    write_json_str(&mut out, &info.cluster_uuid);
    out.extend_from_slice(b",\"version\":");
    write_u64(&mut out, state.state_version);
    out.extend_from_slice(b",\"state_uuid\":");
    write_json_str(&mut out, &info.cluster_uuid);

    for key in ["master_node", "cluster_manager_node"] {
        if want(key) {
            out.push(b',');
            write_key(&mut out, key);
            write_json_str(&mut out, node_id_str);
        }
    }
    if want("nodes") {
        out.extend_from_slice(b",\"nodes\":{");
        write_key(&mut out, node_id_str);
        out.extend_from_slice(b"{\"name\":");
        write_json_str(&mut out, &info.name);
        out.extend_from_slice(b",\"ephemeral_id\":");
        write_json_str(&mut out, &info.cluster_uuid);
        out.extend_from_slice(b",\"transport_address\":");
        write_json_str(&mut out, DEFAULT_TRANSPORT_ADDR);
        out.extend_from_slice(b",\"attributes\":{}}");
        out.push(b'}');
    }
    if want("metadata") {
        out.extend_from_slice(b",\"metadata\":{\"cluster_uuid\":");
        write_json_str(&mut out, &info.cluster_uuid);
        out.extend_from_slice(b",\"templates\":{},\"indices\":{");
        for (i, (name, meta)) in selected_indices.iter().enumerate() {
            if i > 0 {
                out.push(b',');
            }
            write_key(&mut out, name);
            out.extend_from_slice(
                b"{\"version\":1,\"state\":\"open\",\"settings\":{\"index\":{\"number_of_shards\":",
            );
            write_u64(&mut out, u64::from(meta.settings.number_of_shards));
            out.extend_from_slice(b",\"number_of_replicas\":");
            write_u64(&mut out, u64::from(meta.settings.number_of_replicas));
            out.extend_from_slice(b",\"uuid\":");
            write_json_str(&mut out, &meta.uuid.to_string());
            out.extend_from_slice(b"}},\"mappings\":");
            let sec = &ctx.security_context;
            if engine.may_search(sec, name) {
                let mapping = engine.visible_mapping(sec, meta);
                let mapping_json = quorix_index::render_mapping_json(&mapping)?;
                out.extend_from_slice(mapping_json.as_bytes());
            } else {
                out.extend_from_slice(b"{}");
            }
            out.extend_from_slice(b",\"aliases\":[]}");
        }
        out.extend_from_slice(b"}}");
    }
    if want("routing_table") {
        out.extend_from_slice(b",\"routing_table\":{\"indices\":{");
        for (i, (name, meta)) in selected_indices.iter().enumerate() {
            if i > 0 {
                out.push(b',');
            }
            write_key(&mut out, name);
            out.extend_from_slice(b"{\"shards\":{");
            let shard_count = meta.settings.number_of_shards.max(1);
            for shard in 0..shard_count {
                if shard > 0 {
                    out.push(b',');
                }
                write_key(&mut out, &shard.to_string());
                out.push(b'[');
                write_routing_shard_entry(&mut out, name, shard, node_id_str);
                out.push(b']');
            }
            out.extend_from_slice(b"}}");
        }
        out.extend_from_slice(b"}}");
    }
    if want("routing_nodes") {
        out.extend_from_slice(b",\"routing_nodes\":{\"unassigned\":[],\"nodes\":{");
        write_key(&mut out, node_id_str);
        out.push(b'[');
        let mut first = true;
        for (name, meta) in &selected_indices {
            let shard_count = meta.settings.number_of_shards.max(1);
            for shard in 0..shard_count {
                if !first {
                    out.push(b',');
                }
                first = false;
                write_routing_shard_entry(&mut out, name, shard, node_id_str);
            }
        }
        out.extend_from_slice(b"]}}");
    }
    if want("blocks") {
        out.extend_from_slice(b",\"blocks\":{\"indices\":{");
        for (i, (name, meta)) in selected_indices.iter().enumerate() {
            if i > 0 {
                out.push(b',');
            }
            write_key(&mut out, name);
            out.extend_from_slice(b"{\"0\":{}}");
            let _ = meta;
        }
        out.extend_from_slice(b"}}");
    }
    out.push(b'}');
    Ok(ok_json(StatusCode::OK, out))
}

fn write_routing_shard_entry(out: &mut Vec<u8>, index: &str, shard: u32, node_id: &str) {
    out.extend_from_slice(b"{\"state\":\"STARTED\",\"primary\":true,\"node\":");
    write_json_str(out, node_id);
    out.extend_from_slice(b",\"relocating_node\":null,\"shard\":");
    write_u64(out, u64::from(shard));
    out.extend_from_slice(b",\"index\":");
    write_json_str(out, index);
    out.extend_from_slice(b",\"allocation_id\":{\"id\":");
    write_json_str(out, &format!("{index}-{shard}"));
    out.extend_from_slice(b"}}");
}

fn op_pending_tasks(info: &NodeHandshakeInfo) -> QuorixResult<Resp> {
    let mut out = Vec::with_capacity(96);
    out.push(b'{');
    write_key(&mut out, "cluster_name");
    write_json_str(&mut out, &info.cluster_name);
    out.extend_from_slice(b",\"tasks\":[]}");
    Ok(ok_json(StatusCode::OK, out))
}

fn op_post_voting_config_exclusions(
    engine: &SingleNodeEngine,
    ctx: &HttpRequestContext,
) -> QuorixResult<Resp> {
    let split = |key: &str| -> Vec<String> {
        ctx.query
            .extra
            .get(key)
            .map(|raw| {
                raw.split(',')
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_owned)
                    .collect()
            })
            .unwrap_or_default()
    };
    let node_ids = split("node_ids");
    let node_names = split("node_names");
    engine
        .cluster_admin()
        .add_voting_exclusions(&node_ids, &node_names)?;
    Ok(ack_json())
}

fn op_delete_voting_config_exclusions(
    engine: &SingleNodeEngine,
    info: &NodeHandshakeInfo,
) -> QuorixResult<Resp> {
    engine.cluster_admin().clear_voting_config_exclusions();
    let _ = info;
    Ok(ack_json())
}

fn op_put_decommission_awareness(
    engine: &SingleNodeEngine,
    ctx: &HttpRequestContext,
) -> QuorixResult<Resp> {
    let attribute = required_path_param(ctx, "awareness_attribute_name")?;
    let value = required_path_param(ctx, "awareness_attribute_value")?;
    engine
        .cluster_admin()
        .decommission_awareness_attribute(attribute, value)?;
    Ok(ack_json())
}

fn op_get_decommission_awareness(
    engine: &SingleNodeEngine,
    ctx: &HttpRequestContext,
) -> QuorixResult<Resp> {
    let attribute = required_path_param(ctx, "awareness_attribute_name")?;
    let status = engine.cluster_admin().decommission_status(attribute);
    let mut out = Vec::with_capacity(256);
    out.push(b'{');
    write_key(&mut out, "status");
    write_json_str(&mut out, status.status);
    out.extend_from_slice(b",\"awareness_attribute_name\":");
    write_json_str(&mut out, &status.attribute_name);
    out.extend_from_slice(b",\"decommissioned_awareness_attributes\":{");
    write_key(&mut out, &status.attribute_name);
    out.push(b'[');
    for (i, value) in status.decommissioned_values.iter().enumerate() {
        if i > 0 {
            out.push(b',');
        }
        write_json_str(&mut out, value);
    }
    out.extend_from_slice(b"]}}");
    Ok(ok_json(StatusCode::OK, out))
}

fn op_delete_decommission_awareness(
    engine: &SingleNodeEngine,
    _info: &NodeHandshakeInfo,
) -> QuorixResult<Resp> {
    engine.cluster_admin().clear_decommission_awareness(None);
    Ok(ack_json())
}

fn op_get_weighted_routing(
    engine: &SingleNodeEngine,
    ctx: &HttpRequestContext,
) -> QuorixResult<Resp> {
    let attribute = required_path_param(ctx, "attribute")?;
    let weights = engine.cluster_admin().weighted_routing(attribute);
    let mut out = Vec::with_capacity(128);
    out.push(b'{');
    write_key(&mut out, attribute);
    out.extend_from_slice(b"{\"weights\":{");
    for (i, (node, weight)) in weights.iter().enumerate() {
        if i > 0 {
            out.push(b',');
        }
        write_key(&mut out, node);
        write_f64(&mut out, *weight);
    }
    out.extend_from_slice(b"}}}");
    Ok(ok_json(StatusCode::OK, out))
}

fn op_put_weighted_routing(
    engine: &SingleNodeEngine,
    ctx: &HttpRequestContext,
) -> QuorixResult<Resp> {
    let attribute = required_path_param(ctx, "attribute")?;
    let trimmed = ctx.effective_body.trim_ascii();
    let mut weights = BTreeMap::new();
    if !trimmed.is_empty() {
        let mut pool = DocArenaPool::new();
        let doc = parse_document_dedup(trimmed, &mut pool)?;
        if let Some(ArenaValue::Object(inner)) = doc.root.get("weights") {
            collect_weight_map(inner, &mut weights)?;
        } else {
            collect_weight_map(&doc.root, &mut weights)?;
        }
    }
    engine
        .cluster_admin()
        .set_weighted_routing(attribute, weights);
    let mut out = Vec::with_capacity(128);
    out.extend_from_slice(b"{\"acknowledged\":true,");
    write_key(&mut out, attribute);
    out.extend_from_slice(b"{\"weights\":{");
    for (i, (node, weight)) in engine
        .cluster_admin()
        .weighted_routing(attribute)
        .iter()
        .enumerate()
    {
        if i > 0 {
            out.push(b',');
        }
        write_key(&mut out, node);
        write_f64(&mut out, *weight);
    }
    out.extend_from_slice(b"}}}");
    Ok(ok_json(StatusCode::OK, out))
}

fn collect_weight_map(obj: &DedupObject<'_>, out: &mut BTreeMap<String, f64>) -> QuorixResult<()> {
    for field in obj.iter() {
        if field.key == "weights" {
            if let ArenaValue::Object(inner) = &field.value {
                collect_weight_map(inner, out)?;
            }
            continue;
        }
        match &field.value {
            ArenaValue::Number(n) => {
                let value = n.as_f64().ok_or_else(|| QuorixError::IllegalArgument {
                    reason: format!("weight for [{}] must be numeric", field.key),
                })?;
                out.insert(field.key.to_owned(), value);
            }
            _ => {
                return Err(QuorixError::IllegalArgument {
                    reason: format!("weight for [{}] must be numeric", field.key),
                });
            }
        }
    }
    Ok(())
}

fn op_delete_weighted_routing(
    engine: &SingleNodeEngine,
    _info: &NodeHandshakeInfo,
) -> QuorixResult<Resp> {
    engine.cluster_admin().clear_weighted_routing(None);
    Ok(ack_json())
}

fn op_remote_info(engine: &SingleNodeEngine) -> QuorixResult<Resp> {
    let remotes = engine.remote_clusters().list();
    let mut out = Vec::with_capacity(256);
    out.push(b'{');
    for (i, remote) in remotes.iter().enumerate() {
        if i > 0 {
            out.push(b',');
        }
        write_key(&mut out, &remote.alias);
        out.extend_from_slice(b"{\"seeds\":[");
        for (j, seed) in remote.seeds.iter().enumerate() {
            if j > 0 {
                out.push(b',');
            }
            write_json_str(&mut out, seed);
        }
        out.extend_from_slice(b"],\"http_addresses\":[");
        for (j, seed) in remote.seeds.iter().enumerate() {
            if j > 0 {
                out.push(b',');
            }
            write_json_str(&mut out, seed);
        }
        out.extend_from_slice(b"],\"connected\":true,\"mode\":");
        write_json_str(&mut out, &remote.mode);
        out.extend_from_slice(b",\"skip_unavailable\":");
        write_bool(&mut out, remote.skip_unavailable);
        out.extend_from_slice(b",\"cluster_name\":");
        write_json_str(&mut out, &remote.alias);
        out.extend_from_slice(b",\"num_nodes_connected\":");
        write_u64(&mut out, remote.seeds.len() as u64);
        out.extend_from_slice(b",\"max_connections_per_cluster\":6,\"initial_connect_timeout\":\"30s\",\"use_single_seed\":true}");
    }
    out.push(b'}');
    Ok(ok_json(StatusCode::OK, out))
}

// ---------------------------------------------------------------------------------------------
// Nodes endpoints
// ---------------------------------------------------------------------------------------------

fn op_hot_threads(info: &NodeHandshakeInfo, ctx: &HttpRequestContext) -> QuorixResult<Resp> {
    let node_filter = ctx
        .matched
        .param("node_id")
        .or_else(|| ctx.matched.param("node_id_or_metric"));
    let matched = node_matches_filter(info, node_filter);
    let mut text = String::new();
    if matched {
        use std::fmt::Write as _;
        let _ = writeln!(text, "::: {{{}}}{{{DEFAULT_NODE_ID}}}", info.name);
        let _ = writeln!(
            text,
            "   Hot threads at {}, interval=500ms, busiestThreads=3, ignoreIdleThreads=true:",
            hot_threads_timestamp()
        );
        let _ = writeln!(
            text,
            "   0.0% (0s out of 500ms) cpu usage by thread 'quorix-runtime'"
        );
        let _ = writeln!(text, "     unique snapshot");
        let _ = writeln!(
            text,
            "   0.0% (0s out of 500ms) cpu usage by thread 'tokio-runtime-worker'"
        );
        let _ = writeln!(text, "     unique snapshot");
    }
    Ok(text_plain(text))
}

fn hot_threads_timestamp() -> String {
    let millis = now_epoch_millis();
    format!("{millis}ms-since-epoch")
}

fn op_nodes_usage(
    engine: &SingleNodeEngine,
    info: &NodeHandshakeInfo,
    ctx: &HttpRequestContext,
) -> QuorixResult<Resp> {
    let node_filter = ctx.matched.param("node_id");
    let metrics_raw = ctx.matched.param("metric").unwrap_or("_all");
    let metrics: Vec<&str> = metrics_raw
        .split(',')
        .map(str::trim)
        .filter(|m| !m.is_empty())
        .collect();
    let want = |name: &str| metrics.contains(&"_all") || metrics.contains(&name);
    let matched = node_matches_filter(info, node_filter);
    let total = u64::from(matched);
    let stats = engine.node_stats();

    let mut out = Vec::with_capacity(512);
    out.extend_from_slice(b"{\"_nodes\":{\"total\":");
    write_u64(&mut out, total);
    out.extend_from_slice(b",\"successful\":");
    write_u64(&mut out, total);
    out.extend_from_slice(b",\"failed\":0},\"cluster_name\":");
    write_json_str(&mut out, &info.cluster_name);
    out.extend_from_slice(b",\"nodes\":{");
    if matched {
        write_key(&mut out, DEFAULT_NODE_ID);
        out.extend_from_slice(b"{\"timestamp\":");
        write_u64(&mut out, now_epoch_millis());
        out.extend_from_slice(b",\"name\":");
        write_json_str(&mut out, &info.name);
        out.extend_from_slice(b",\"transport_address\":");
        write_json_str(&mut out, DEFAULT_TRANSPORT_ADDR);
        out.extend_from_slice(b",\"host\":");
        write_json_str(&mut out, DEFAULT_NODE_IP);
        out.extend_from_slice(b",\"ip\":");
        write_json_str(&mut out, DEFAULT_NODE_IP);
        out.extend_from_slice(b",\"roles\":[\"cluster_manager\",\"data\",\"ingest\"]");
        if want("rest_actions") {
            out.extend_from_slice(b",\"rest_usage\":{\"timestamp\":");
            write_u64(&mut out, now_epoch_millis());
            out.extend_from_slice(b",\"total\":");
            write_u64(
                &mut out,
                stats.search_query_total + stats.indexing_index_total,
            );
            out.extend_from_slice(b",\"successful\":");
            write_u64(
                &mut out,
                stats.search_query_total + stats.indexing_index_total,
            );
            out.extend_from_slice(b",\"failed\":0,\"rest_actions\":{}}");
        }
        if want("indices") || want("aggregations") {
            out.extend_from_slice(b",\"indices\":{\"usage\":{\"index_sizes\":{\"docs\":");
            write_u64(&mut out, stats.docs_count);
            out.extend_from_slice(b"},\"indexing\":{\"index_total\":");
            write_u64(&mut out, stats.indexing_index_total);
            out.extend_from_slice(b"},\"search\":{\"query_total\":");
            write_u64(&mut out, stats.search_query_total);
            out.extend_from_slice(b"}},\"stats\":{\"timestamp\":");
            write_u64(&mut out, now_epoch_millis());
            out.extend_from_slice(b",\"docs\":{\"count\":");
            write_u64(&mut out, stats.docs_count);
            out.extend_from_slice(b"},\"store\":{\"size_in_bytes\":");
            write_u64(&mut out, stats.store_size_bytes);
            out.extend_from_slice(b"}}}");
        }
        if want("aggregations") {
            out.extend_from_slice(b",\"aggregations\":{}");
        }
        out.push(b'}');
    }
    out.extend_from_slice(b"}}");
    Ok(ok_json(StatusCode::OK, out))
}

fn op_reload_secure_settings(
    info: &NodeHandshakeInfo,
    ctx: &HttpRequestContext,
) -> QuorixResult<Resp> {
    let trimmed = ctx.effective_body.trim_ascii();
    if !trimmed.is_empty() {
        let mut pool = DocArenaPool::new();
        let _doc = parse_document_dedup(trimmed, &mut pool)?;
    }
    let node_filter = ctx.matched.param("node_id");
    let matched = node_matches_filter(info, node_filter);
    let total = u64::from(matched);
    let mut out = Vec::with_capacity(128);
    out.extend_from_slice(b"{\"_nodes\":{\"total\":");
    write_u64(&mut out, total);
    out.extend_from_slice(b",\"successful\":");
    write_u64(&mut out, total);
    out.extend_from_slice(b",\"failed\":0},\"cluster_name\":");
    write_json_str(&mut out, &info.cluster_name);
    out.extend_from_slice(b",\"node_results\":{}}");
    Ok(ok_json(StatusCode::OK, out))
}

// ---------------------------------------------------------------------------------------------
// CCR handlers
// ---------------------------------------------------------------------------------------------

fn op_create_autofollow(engine: &SingleNodeEngine, ctx: &HttpRequestContext) -> QuorixResult<Resp> {
    let trimmed = ctx.effective_body.trim_ascii();
    if trimmed.is_empty() {
        return Err(QuorixError::IllegalArgument {
            reason: "request body with [leader_alias] and [pattern] is required".to_owned(),
        });
    }
    let mut pool = DocArenaPool::new();
    let doc = parse_document_dedup(trimmed, &mut pool)?;
    let leader_alias = arena_string(&doc.root, "leader_alias")
        .or_else(|| arena_string(&doc.root, "leader_cluster"))
        .ok_or_else(|| QuorixError::IllegalArgument {
            reason: "[leader_alias] is required".to_owned(),
        })?;
    let pattern = arena_string(&doc.root, "pattern")
        .or_else(|| arena_string(&doc.root, "follow_index_pattern"))
        .ok_or_else(|| QuorixError::IllegalArgument {
            reason: "[pattern] is required".to_owned(),
        })?;
    let name = arena_string(&doc.root, "name");
    let rule = engine
        .ccr()
        .create_autofollow_pattern(leader_alias, pattern, name)?;
    let mut out = Vec::with_capacity(160);
    out.extend_from_slice(b"{\"acknowledged\":true,\"_id\":");
    write_json_str(&mut out, &rule.key());
    out.extend_from_slice(b",\"leader_alias\":");
    write_json_str(&mut out, &rule.leader_alias);
    out.extend_from_slice(b",\"pattern\":");
    write_json_str(&mut out, &rule.pattern);
    out.push(b'}');
    Ok(ok_json(StatusCode::OK, out))
}

fn op_delete_autofollow(engine: &SingleNodeEngine, ctx: &HttpRequestContext) -> QuorixResult<Resp> {
    let trimmed = ctx.effective_body.trim_ascii();
    let mut name: Option<String> = None;
    let mut leader_alias: Option<String> = None;
    let mut pattern: Option<String> = None;
    if !trimmed.is_empty() {
        let mut pool = DocArenaPool::new();
        let doc = parse_document_dedup(trimmed, &mut pool)?;
        name = arena_string(&doc.root, "name").map(str::to_owned);
        leader_alias = arena_string(&doc.root, "leader_alias").map(str::to_owned);
        pattern = arena_string(&doc.root, "pattern").map(str::to_owned);
    }
    if name.is_none() {
        name = ctx.query.extra.get("name").cloned();
    }
    if leader_alias.is_none() {
        leader_alias = ctx.query.extra.get("leader_alias").cloned();
    }
    if pattern.is_none() {
        pattern = ctx.query.extra.get("pattern").cloned();
    }

    if let Some(rule_name) = name {
        engine.ccr().delete_autofollow(&rule_name)?;
    } else if let (Some(alias), Some(pattern)) = (leader_alias, pattern) {
        engine.ccr().delete_autofollow_pattern(&alias, &pattern)?;
    } else {
        return Err(QuorixError::IllegalArgument {
            reason: "must specify [name] or both [leader_alias] and [pattern]".to_owned(),
        });
    }
    Ok(ack_json())
}

fn write_nodes_footer(out: &mut Vec<u8>, info: &NodeHandshakeInfo) {
    out.extend_from_slice(
        b"\"_nodes\":{\"total\":1,\"successful\":1,\"failed\":0},\"cluster_name\":",
    );
    write_json_str(out, &info.cluster_name);
}

fn op_autofollow_stats(engine: &SingleNodeEngine, info: &NodeHandshakeInfo) -> QuorixResult<Resp> {
    let stats = engine.ccr().autofollow_stats();
    let mut out = Vec::with_capacity(256);
    out.push(b'{');
    write_nodes_footer(&mut out, info);
    out.extend_from_slice(b",\"autofollow_stats\":[");
    for (i, item) in stats.iter().enumerate() {
        if i > 0 {
            out.push(b',');
        }
        out.push(b'{');
        write_key(&mut out, "autofollow_name");
        write_json_str(&mut out, &item.autofollow_name);
        out.extend_from_slice(b",\"leader_alias\":");
        write_json_str(&mut out, &item.leader_alias);
        out.extend_from_slice(b",\"pattern\":");
        write_json_str(&mut out, &item.pattern);
        out.extend_from_slice(b",\"num_success_start_replication\":");
        write_u64(&mut out, item.num_success_start_replication);
        out.extend_from_slice(b",\"num_failed_start_replication\":");
        write_u64(&mut out, item.num_failed_start_replication);
        out.extend_from_slice(b",\"num_failed_leader_calls\":");
        write_u64(&mut out, item.num_failed_leader_calls);
        out.extend_from_slice(b",\"failed_indices\":[]}");
    }
    out.extend_from_slice(b"]}");
    Ok(ok_json(StatusCode::OK, out))
}

fn op_start_follower(engine: &SingleNodeEngine, ctx: &HttpRequestContext) -> QuorixResult<Resp> {
    let index = required_path_param(ctx, "index")?;
    let trimmed = ctx.effective_body.trim_ascii();
    if trimmed.is_empty() {
        return Err(QuorixError::IllegalArgument {
            reason: "request body with [leader_alias] and [leader_index] is required".to_owned(),
        });
    }
    let mut pool = DocArenaPool::new();
    let doc = parse_document_dedup(trimmed, &mut pool)?;
    let leader_alias = arena_string(&doc.root, "leader_alias")
        .or_else(|| arena_string(&doc.root, "leader_cluster"))
        .ok_or_else(|| QuorixError::IllegalArgument {
            reason: "[leader_alias] is required".to_owned(),
        })?;
    let leader_index =
        arena_string(&doc.root, "leader_index").ok_or_else(|| QuorixError::IllegalArgument {
            reason: "[leader_index] is required".to_owned(),
        })?;
    let follower = engine
        .ccr()
        .start_follower(index, leader_alias, leader_index)?;
    let mut out = Vec::with_capacity(160);
    out.extend_from_slice(b"{\"acknowledged\":true,\"follower_index\":");
    write_json_str(&mut out, &follower.index);
    out.extend_from_slice(b",\"status\":");
    write_json_str(&mut out, follower.state.as_str());
    out.push(b'}');
    Ok(ok_json(StatusCode::OK, out))
}

fn write_ack_with_status(index: &str, follower: &FollowerReplication) -> Resp {
    let mut out = Vec::with_capacity(160);
    out.extend_from_slice(b"{\"acknowledged\":true,\"follower_index\":");
    write_json_str(&mut out, index);
    out.extend_from_slice(b",\"status\":");
    write_json_str(&mut out, follower.state.as_str());
    out.push(b'}');
    ok_json(StatusCode::OK, out)
}

fn op_pause_follower(engine: &SingleNodeEngine, ctx: &HttpRequestContext) -> QuorixResult<Resp> {
    let index = required_path_param(ctx, "index")?;
    let follower = engine.ccr().pause_follower(index)?;
    Ok(write_ack_with_status(index, &follower))
}

fn op_resume_follower(engine: &SingleNodeEngine, ctx: &HttpRequestContext) -> QuorixResult<Resp> {
    let index = required_path_param(ctx, "index")?;
    let follower = engine.ccr().resume_follower(index)?;
    Ok(write_ack_with_status(index, &follower))
}

fn op_stop_follower(engine: &SingleNodeEngine, ctx: &HttpRequestContext) -> QuorixResult<Resp> {
    let index = required_path_param(ctx, "index")?;
    let follower = engine.ccr().stop_follower(index)?;
    Ok(write_ack_with_status(index, &follower))
}

fn op_update_follower(engine: &SingleNodeEngine, ctx: &HttpRequestContext) -> QuorixResult<Resp> {
    let index = required_path_param(ctx, "index")?;
    let trimmed = ctx.effective_body.trim_ascii();
    let mut settings = BTreeMap::new();
    if !trimmed.is_empty() {
        let mut pool = DocArenaPool::new();
        let doc = parse_document_dedup(trimmed, &mut pool)?;
        if let Some(ArenaValue::Object(inner)) = doc.root.get("settings") {
            collect_string_settings(inner, &mut settings);
        } else {
            collect_string_settings(&doc.root, &mut settings);
        }
    }
    let follower = engine.ccr().update_follower(index, settings)?;
    Ok(write_ack_with_status(index, &follower))
}

fn collect_string_settings(obj: &DedupObject<'_>, out: &mut BTreeMap<String, String>) {
    for field in obj.iter() {
        let value = match &field.value {
            ArenaValue::Str(s) => (*s).to_owned(),
            ArenaValue::Number(n) => arena_number_to_string(*n),
            ArenaValue::Bool(b) => if *b { "true" } else { "false" }.to_owned(),
            ArenaValue::Null => continue,
            ArenaValue::Object(_) | ArenaValue::Array(_) => continue,
        };
        out.insert(field.key.to_owned(), value);
    }
}

fn op_follower_status(engine: &SingleNodeEngine, ctx: &HttpRequestContext) -> QuorixResult<Resp> {
    let index = required_path_param(ctx, "index")?;
    let follower = engine.ccr().status(index)?;
    let mut out = Vec::with_capacity(384);
    out.extend_from_slice(b"{\"_id\":");
    write_json_str(&mut out, &format!("replication:{}", follower.index));
    out.extend_from_slice(b",\"status\":");
    write_json_str(&mut out, follower.state.as_str());
    out.extend_from_slice(b",\"follower_index\":");
    write_json_str(&mut out, &follower.index);
    out.extend_from_slice(b",\"leader_alias\":");
    write_json_str(&mut out, &follower.leader_alias);
    out.extend_from_slice(b",\"leader_index\":");
    write_json_str(&mut out, &follower.leader_index);
    out.extend_from_slice(b",\"updated_at\":");
    write_u64(&mut out, follower.updated_at_ms);
    out.extend_from_slice(b",\"settings\":");
    write_string_map(&mut out, &follower.settings);
    out.extend_from_slice(b",\"syncing_details\":{\"last_synced_global_checkpoint\":");
    write_u64(&mut out, follower.last_synced_global_checkpoint);
    out.extend_from_slice(b",\"operations_read\":");
    write_u64(&mut out, follower.operations_read);
    out.extend_from_slice(b",\"operations_written\":");
    write_u64(&mut out, follower.operations_written);
    out.extend_from_slice(b",\"num_paused_times\":");
    write_u64(&mut out, follower.num_paused_times);
    out.extend_from_slice(b"}}");
    Ok(ok_json(StatusCode::OK, out))
}

fn op_leader_stats(engine: &SingleNodeEngine, info: &NodeHandshakeInfo) -> QuorixResult<Resp> {
    let stats = engine.ccr().leader_stats();
    let mut out = Vec::with_capacity(256);
    out.push(b'{');
    write_nodes_footer(&mut out, info);
    out.extend_from_slice(b",\"leader_stats\":[");
    for (i, item) in stats.iter().enumerate() {
        if i > 0 {
            out.push(b',');
        }
        out.push(b'{');
        write_key(&mut out, "leader_index");
        write_json_str(&mut out, &item.leader_index);
        out.extend_from_slice(b",\"num_replicated_indices\":");
        write_u64(&mut out, item.num_replicated_indices);
        out.extend_from_slice(b",\"operations_read\":");
        write_u64(&mut out, item.operations_read);
        out.extend_from_slice(b",\"operations_written\":");
        write_u64(&mut out, item.operations_written);
        out.push(b'}');
    }
    out.extend_from_slice(b"]}");
    Ok(ok_json(StatusCode::OK, out))
}

fn op_follower_stats(engine: &SingleNodeEngine, info: &NodeHandshakeInfo) -> QuorixResult<Resp> {
    let stats = engine.ccr().follower_stats();
    let mut out = Vec::with_capacity(256);
    out.push(b'{');
    write_nodes_footer(&mut out, info);
    out.extend_from_slice(b",\"follower_stats\":[");
    for (i, item) in stats.iter().enumerate() {
        if i > 0 {
            out.push(b',');
        }
        out.push(b'{');
        write_key(&mut out, "follower_index");
        write_json_str(&mut out, &item.follower_index);
        out.extend_from_slice(b",\"follower_index_uuid\":");
        write_json_str(&mut out, &item.follower_index_uuid);
        out.extend_from_slice(b",\"leader_alias\":");
        write_json_str(&mut out, &item.leader_alias);
        out.extend_from_slice(b",\"leader_index\":");
        write_json_str(&mut out, &item.leader_index);
        out.extend_from_slice(b",\"status\":");
        write_json_str(&mut out, &item.status);
        out.extend_from_slice(b",\"total_paused_time_in_millis\":");
        write_u64(&mut out, item.total_paused_time_in_millis);
        out.extend_from_slice(b",\"total_read_time_in_millis\":");
        write_u64(&mut out, item.total_read_time_in_millis);
        out.extend_from_slice(b",\"total_write_time_in_millis\":");
        write_u64(&mut out, item.total_write_time_in_millis);
        out.extend_from_slice(b",\"num_paused_times\":");
        write_u64(&mut out, item.num_paused_times);
        out.extend_from_slice(b",\"operations_read\":");
        write_u64(&mut out, item.operations_read);
        out.extend_from_slice(b",\"operations_written\":");
        write_u64(&mut out, item.operations_written);
        out.push(b'}');
    }
    out.extend_from_slice(b"]}");
    Ok(ok_json(StatusCode::OK, out))
}

// ---------------------------------------------------------------------------------------------
// WLM handlers
// ---------------------------------------------------------------------------------------------

fn parse_resource_limits(
    obj: &DedupObject<'_>,
    base: ResourceLimits,
) -> QuorixResult<ResourceLimits> {
    let Some(value) = obj.get("resource_limits") else {
        return Ok(base);
    };
    match value {
        ArenaValue::Null => Ok(ResourceLimits::default()),
        ArenaValue::Object(limits) => {
            let cpu = match limits.get("cpu") {
                Some(ArenaValue::Number(n)) => {
                    Some(n.as_f64().ok_or_else(|| QuorixError::IllegalArgument {
                        reason: "resource_limits.cpu must be a finite number".to_owned(),
                    })?)
                }
                Some(ArenaValue::Null) | None => base.cpu,
                _ => {
                    return Err(QuorixError::IllegalArgument {
                        reason: "resource_limits.cpu must be a number".to_owned(),
                    });
                }
            };
            let memory = match limits.get("memory") {
                Some(ArenaValue::Number(n)) => {
                    Some(n.as_f64().ok_or_else(|| QuorixError::IllegalArgument {
                        reason: "resource_limits.memory must be a finite number".to_owned(),
                    })?)
                }
                Some(ArenaValue::Null) | None => base.memory,
                _ => {
                    return Err(QuorixError::IllegalArgument {
                        reason: "resource_limits.memory must be a number".to_owned(),
                    });
                }
            };
            Ok(ResourceLimits { cpu, memory })
        }
        _ => Err(QuorixError::IllegalArgument {
            reason: "resource_limits must be an object".to_owned(),
        }),
    }
}

fn parse_resiliency_mode(obj: &DedupObject<'_>) -> QuorixResult<Option<ResiliencyMode>> {
    match obj.get("resiliency_mode") {
        None | Some(ArenaValue::Null) => Ok(None),
        Some(ArenaValue::Str(raw)) => Ok(Some(ResiliencyMode::parse(raw)?)),
        _ => Err(QuorixError::IllegalArgument {
            reason: "resiliency_mode must be a string".to_owned(),
        }),
    }
}

fn write_query_group(out: &mut Vec<u8>, group: &QueryGroup) {
    out.push(b'{');
    write_key(out, "_id");
    write_json_str(out, &group._id);
    out.extend_from_slice(b",\"name\":");
    write_json_str(out, &group.name);
    out.extend_from_slice(b",\"resiliency_mode\":");
    write_json_str(out, group.resiliency_mode.as_str());
    out.extend_from_slice(b",\"resource_limits\":{\"cpu\":");
    match group.resource_limits.cpu {
        Some(cpu) => write_f64(out, cpu),
        None => out.extend_from_slice(b"null"),
    }
    out.extend_from_slice(b",\"memory\":");
    match group.resource_limits.memory {
        Some(memory) => write_f64(out, memory),
        None => out.extend_from_slice(b"null"),
    }
    out.extend_from_slice(b"},\"updated_at\":");
    write_u64(out, group.updated_at);
    out.push(b'}');
}

fn op_create_query_group(
    engine: &SingleNodeEngine,
    ctx: &HttpRequestContext,
) -> QuorixResult<Resp> {
    let trimmed = ctx.effective_body.trim_ascii();
    if trimmed.is_empty() {
        return Err(QuorixError::IllegalArgument {
            reason: "request body with query group definition is required".to_owned(),
        });
    }
    let mut pool = DocArenaPool::new();
    let doc = parse_document_dedup(trimmed, &mut pool)?;
    let name = arena_string(&doc.root, "name")
        .or_else(|| arena_string(&doc.root, "_id"))
        .ok_or_else(|| QuorixError::IllegalArgument {
            reason: "[name] is required".to_owned(),
        })?
        .to_owned();
    let resiliency_mode = parse_resiliency_mode(&doc.root)?.unwrap_or_default();
    let limits = parse_resource_limits(&doc.root, ResourceLimits::default())?;
    let updated_at = arena_u64(&doc.root, "updated_at").unwrap_or_else(now_epoch_millis);
    let group = QueryGroup {
        _id: arena_string(&doc.root, "_id").map_or_else(|| name.clone(), str::to_owned),
        name,
        resiliency_mode,
        resource_limits: limits,
        updated_at,
    };
    let created = engine.wlm().create_query_group(group)?;
    let mut out = Vec::with_capacity(192);
    out.extend_from_slice(b"{\"acknowledged\":true,\"_id\":");
    write_json_str(&mut out, &created._id);
    out.extend_from_slice(b",\"name\":");
    write_json_str(&mut out, &created.name);
    out.extend_from_slice(b",\"resiliency_mode\":");
    write_json_str(&mut out, created.resiliency_mode.as_str());
    out.extend_from_slice(b",\"resource_limits\":{\"cpu\":");
    match created.resource_limits.cpu {
        Some(cpu) => write_f64(&mut out, cpu),
        None => out.extend_from_slice(b"null"),
    }
    out.extend_from_slice(b",\"memory\":");
    match created.resource_limits.memory {
        Some(memory) => write_f64(&mut out, memory),
        None => out.extend_from_slice(b"null"),
    }
    out.extend_from_slice(b"},\"updated_at\":");
    write_u64(&mut out, created.updated_at);
    out.push(b'}');
    Ok(ok_json(StatusCode::OK, out))
}

fn op_get_query_group(engine: &SingleNodeEngine, ctx: &HttpRequestContext) -> QuorixResult<Resp> {
    if let Some(name) = ctx.matched.param("name") {
        let group = engine.wlm().get_query_group(name)?;
        let mut out = Vec::with_capacity(192);
        write_query_group(&mut out, &group);
        return Ok(ok_json(StatusCode::OK, out));
    }
    let groups = engine.wlm().list_query_groups();
    let mut out = Vec::with_capacity(groups.len() * 160 + 32);
    out.extend_from_slice(b"{\"query_groups\":[");
    for (i, group) in groups.iter().enumerate() {
        if i > 0 {
            out.push(b',');
        }
        write_query_group(&mut out, group);
    }
    out.extend_from_slice(b"]}");
    Ok(ok_json(StatusCode::OK, out))
}

fn op_update_query_group(
    engine: &SingleNodeEngine,
    ctx: &HttpRequestContext,
) -> QuorixResult<Resp> {
    let name = required_path_param(ctx, "name")?.to_owned();
    let trimmed = ctx.effective_body.trim_ascii();
    let (mut mode, mut limits) = (None, None);
    if !trimmed.is_empty() {
        let mut pool = DocArenaPool::new();
        let doc = parse_document_dedup(trimmed, &mut pool)?;
        mode = parse_resiliency_mode(&doc.root)?;
        if doc.root.get("resource_limits").is_some() {
            limits = Some(parse_resource_limits(&doc.root, ResourceLimits::default())?);
        }
    }
    let updated = engine.wlm().update_query_group(&name, mode, limits)?;
    let mut out = Vec::with_capacity(192);
    write_query_group(&mut out, &updated);
    Ok(ok_json(StatusCode::OK, out))
}

fn op_delete_query_group(
    engine: &SingleNodeEngine,
    ctx: &HttpRequestContext,
) -> QuorixResult<Resp> {
    let name = required_path_param(ctx, "name")?;
    engine.wlm().delete_query_group(name)?;
    Ok(ack_json())
}

fn write_query_group_stats(out: &mut Vec<u8>, stats: &QueryGroupStats) {
    out.push(b'{');
    write_key(out, "query_group_id");
    write_json_str(out, &stats.query_group_id);
    out.extend_from_slice(b",\"name\":");
    write_json_str(out, &stats.name);
    out.extend_from_slice(b",\"total_completions\":");
    write_u64(out, stats.total_completions);
    out.extend_from_slice(b",\"total_rejections\":");
    write_u64(out, stats.total_rejections);
    out.extend_from_slice(b",\"total_cancellations\":");
    write_u64(out, stats.total_cancellations);
    out.extend_from_slice(b",\"current_usage\":{\"cpu\":");
    write_f64(out, stats.current_usage.cpu);
    out.extend_from_slice(b",\"memory\":");
    write_f64(out, stats.current_usage.memory);
    out.push(b'}');
    out.push(b'}');
}

fn op_wlm_stats(
    engine: &SingleNodeEngine,
    info: &NodeHandshakeInfo,
    ctx: &HttpRequestContext,
) -> QuorixResult<Resp> {
    let node_id = ctx.matched.param("node_id").unwrap_or(DEFAULT_NODE_ID);
    let stats: WlmNodeStats = engine.wlm().node_stats(node_id);
    let mut out = Vec::with_capacity(256);
    out.extend_from_slice(
        b"{\"_nodes\":{\"total\":1,\"successful\":1,\"failed\":0},\"cluster_name\":",
    );
    write_json_str(&mut out, &info.cluster_name);
    out.extend_from_slice(b",\"wlm_stats\":[{\"node_id\":");
    write_json_str(&mut out, &stats.node_id);
    out.extend_from_slice(b",\"query_groups\":[");
    for (i, group) in stats.query_groups.iter().enumerate() {
        if i > 0 {
            out.push(b',');
        }
        write_query_group_stats(&mut out, group);
    }
    out.extend_from_slice(b"]}]}");
    Ok(ok_json(StatusCode::OK, out))
}

// Silence unused-import warnings for helpers retained for parity with neighboring modules.
const _: fn(&mut Vec<u8>, i64) = write_i64;
const _: fn(&DedupObject<'_>, &str) -> Option<bool> = arena_bool;
