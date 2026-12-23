//! HTTP handlers for the remaining `cluster`, `nodes`, `replication` (CCR), `wlm`, and
//! `_remote/info` (CCS) endpoints.
//!
//! All request bodies are parsed through the zero-DOM `parse_document_dedup` SAX parser and all
//! responses are streamed via `json_out` writers without allocating a JSON DOM.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, RwLock};

use hyper::body::Bytes;
use hyper::{Response, StatusCode};
use quorix_cluster::{
    FollowerReplication, QueryGroup, QueryGroupStats, ResiliencyMode, ResourceLimits, WlmNodeStats,
};
use quorix_common::{QuorixError, QuorixResult};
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

const WLM_LIST_ROUTE: RouteDef = RouteDef {
    id: u16::MAX - 2,
    method: HttpMethod::Get,
    path_template: "/_list/wlm_stats",
    namespace: "wlm",
    operation_id: "wlm.list_stats.0",
    operation_group: "wlm.list_stats",
    tier: 4,
    param_names: &[],
};

const DESCRIBE_SETTINGS_ROUTE: RouteDef = RouteDef {
    id: u16::MAX - 3,
    method: HttpMethod::Get,
    path_template: "/_cluster/settings/_describe",
    namespace: "cluster",
    operation_id: "cluster.describe_settings.0",
    operation_group: "cluster.describe_settings",
    tier: 4,
    param_names: &[],
};

/// Routes the pinned OpenAPI table has no entry for and that its wildcard paths would swallow:
/// they are tried before the table.
#[must_use]
pub fn match_priority_route(method: HttpMethod, path: &str) -> Option<MatchedRoute> {
    if method != HttpMethod::Get {
        return None;
    }
    let route = match path {
        "/_list/wlm_stats" => &WLM_LIST_ROUTE,
        "/_cluster/settings/_describe" => &DESCRIBE_SETTINGS_ROUTE,
        _ => return None,
    };
    Some(MatchedRoute {
        route,
        params: Vec::new(),
        allowed_methods: MethodMask::GET,
        is_cors_preflight: false,
        is_implicit_head: false,
    })
}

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
        "nodes.reload_secure_settings" => Some(op_reload_secure_settings(engine, info, ctx)),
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
        "wlm.list_stats" => Some(op_wlm_list_stats(engine, ctx)),
        "cluster.describe_settings" => Some(op_describe_settings(ctx)),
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
    let view = crate::cluster_view::ClusterView::of(engine);
    let chosen: Option<std::collections::BTreeSet<String>> = match index_filter {
        Some(expr) if !expr.trim().is_empty() => {
            let opts = crate::index_expr::options_of(
                ctx,
                quorix_index::IndicesOptions {
                    ignore_unavailable: true,
                    ..quorix_index::IndicesOptions::strict_expand_open()
                },
            )?;
            Some(
                quorix_index::resolve_indices_with(&view.state, Some(expr), &opts)?
                    .into_iter()
                    .collect(),
            )
        }
        _ => None,
    };
    let index_selected = |name: &str| chosen.as_ref().is_none_or(|set| set.contains(name));

    let state = Arc::clone(&view.state);
    let mut selected_indices: Vec<(String, std::sync::Arc<quorix_common::IndexMetadata>)> =
        Vec::new();
    for (name, uuid) in state.indices_by_name.iter() {
        if index_selected(name.as_str())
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
    let uuid = view.cluster_uuid(&info.cluster_uuid);
    out.extend_from_slice(b",\"cluster_uuid\":");
    write_json_str(&mut out, &uuid);
    out.extend_from_slice(b",\"version\":");
    write_u64(&mut out, state.state_version);
    out.extend_from_slice(b",\"state_uuid\":");
    write_json_str(&mut out, &uuid);

    let manager_json = |out: &mut Vec<u8>| match view.manager_node() {
        Some(node) => write_json_str(out, node.id.as_str()),
        None => out.extend_from_slice(b"null"),
    };
    if want("master_node") {
        out.extend_from_slice(b",\"master_node\":");
        manager_json(&mut out);
    }
    if want("cluster_manager_node") {
        out.extend_from_slice(b",\"cluster_manager_node\":");
        manager_json(&mut out);
    }
    if want("blocks") {
        out.push(b',');
        crate::cluster_report::write_blocks(&mut out, &view);
    }
    if want("nodes") {
        out.push(b',');
        crate::cluster_report::write_state_nodes(&mut out, &view);
    }
    if want("metadata") {
        out.extend_from_slice(b",\"metadata\":{\"cluster_uuid\":");
        write_json_str(&mut out, &uuid);
        out.extend_from_slice(b",\"cluster_coordination\":{\"term\":1,\"last_committed_config\":[],\"last_accepted_config\":[],\"voting_config_exclusions\":[");
        for (i, entry) in engine
            .cluster_admin()
            .voting_config_exclusions()
            .iter()
            .enumerate()
        {
            if i > 0 {
                out.push(b',');
            }
            out.extend_from_slice(b"{\"node_id\":");
            write_json_str(&mut out, entry.node_id.as_deref().unwrap_or("_absent_"));
            out.extend_from_slice(b",\"node_name\":");
            write_json_str(&mut out, entry.node_name.as_deref().unwrap_or("_absent_"));
            out.push(b'}');
        }
        out.extend_from_slice(b"]},\"templates\":{},\"indices\":{");
        for (i, (name, meta)) in selected_indices.iter().enumerate() {
            if i > 0 {
                out.push(b',');
            }
            write_key(&mut out, name);
            out.extend_from_slice(
                b"{\"version\":1,\"mapping_version\":1,\"settings_version\":1,\"aliases_version\":1,\"routing_num_shards\":",
            );
            write_u64(&mut out, u64::from(routing_num_shards(&meta.settings)));
            out.extend_from_slice(b",\"state\":");
            let closed = crate::indices_ops::is_index_closed(meta);
            write_json_str(&mut out, if closed { "close" } else { "open" });
            out.extend_from_slice(b",\"settings\":");
            crate::admin_handler::write_settings_map(
                &mut out,
                &crate::admin_handler::index_settings_to_dotted(meta),
                false,
            );
            out.extend_from_slice(b",\"mappings\":");
            let sec = &ctx.security_context;
            if engine.may_search(sec, name) {
                let mapping = engine.visible_mapping(sec, meta);
                let mapping_json = quorix_index::render_mapping_json(&mapping)?;
                // OpenSearch keeps the mapping below its type name `_doc`.
                if mapping_json == "{}" {
                    out.extend_from_slice(b"{}");
                } else {
                    out.extend_from_slice(b"{\"_doc\":");
                    out.extend_from_slice(mapping_json.as_bytes());
                    out.push(b'}');
                }
            } else {
                out.extend_from_slice(b"{}");
            }
            out.extend_from_slice(b",\"aliases\":[");
            for (n, alias) in state.aliases_for_index(name).keys().enumerate() {
                if n > 0 {
                    out.push(b',');
                }
                write_json_str(&mut out, alias);
            }
            out.push(b']');
            if let Some(index) = view.index(name) {
                crate::cluster_report::write_term_and_sync(&mut out, index);
            }
            out.push(b'}');
        }
        out.extend_from_slice(b"}}");
    }
    let selected_views: Vec<&crate::cluster_view::IndexView> = selected_indices
        .iter()
        .filter_map(|(name, _)| view.index(name))
        .collect();
    if want("routing_table") {
        out.push(b',');
        crate::cluster_report::write_routing_table(&mut out, &selected_views);
    }
    if want("routing_nodes") {
        out.push(b',');
        crate::cluster_report::write_routing_nodes(&mut out, &view, &selected_views);
    }
    out.push(b'}');
    Ok(ok_json(StatusCode::OK, out))
}

/// The routing slots OpenSearch reports for an index: the configured
/// `index.number_of_routing_shards`, else the default that leaves room to split up to 1024 shards.
fn routing_num_shards(settings: &quorix_common::IndexSettings) -> u32 {
    if let Some(configured) = settings
        .extra
        .get("index.number_of_routing_shards")
        .and_then(|raw| raw.parse::<u32>().ok())
    {
        return configured;
    }
    let shards = settings.number_of_shards.max(1);
    let log2_shards = 32 - (shards - 1).leading_zeros();
    shards.saturating_mul(1u32 << 10u32.saturating_sub(log2_shards).max(1))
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
    let mut node_names = split("node_names");
    node_names.extend(split("node_name"));
    let given = [!node_ids.is_empty(), !node_names.is_empty()];
    let singular = ctx.query.extra.contains_key("node_name");
    let plural = ctx.query.extra.contains_key("node_names");
    if given.iter().filter(|g| **g).count() != 1 || (singular && plural) {
        return Err(QuorixError::IllegalArgument {
            reason: "Please set node identifiers correctly. One and only one of [node_name], [node_names] and [node_ids] has to be set".to_owned(),
        });
    }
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

fn op_reload_secure_settings(
    engine: &SingleNodeEngine,
    info: &NodeHandshakeInfo,
    ctx: &HttpRequestContext,
) -> QuorixResult<Resp> {
    let trimmed = ctx.effective_body.trim_ascii();
    // The keystore of a node has no password: a non-empty one cannot open it.
    let mut wrong_password = false;
    if !trimmed.is_empty() {
        let mut pool = DocArenaPool::new();
        let doc = parse_document_dedup(trimmed, &mut pool)?;
        wrong_password =
            arena_string(&doc.root, "secure_settings_password").is_some_and(|p| !p.is_empty());
    }
    let node_filter = ctx.matched.param("node_id");
    let nodes = crate::cluster_view::ClusterView::of(engine).resolve_nodes(node_filter);
    let total = nodes.len() as u64;
    let mut out = Vec::with_capacity(128);
    out.extend_from_slice(b"{\"_nodes\":{\"total\":");
    write_u64(&mut out, total);
    out.extend_from_slice(b",\"successful\":");
    write_u64(&mut out, total);
    out.extend_from_slice(b",\"failed\":0},\"cluster_name\":");
    write_json_str(&mut out, &info.cluster_name);
    out.extend_from_slice(b",\"nodes\":{");
    for (i, node) in nodes.iter().enumerate() {
        if i > 0 {
            out.push(b',');
        }
        write_key(&mut out, node.id.as_str());
        out.extend_from_slice(b"{\"name\":");
        write_json_str(&mut out, &node.name);
        if wrong_password {
            out.extend_from_slice(
                b",\"reload_exception\":{\"type\":\"security_exception\",\"reason\":\"Provided keystore password was incorrect\",\"caused_by\":{\"type\":\"i_o_exception\",\"reason\":\"javax.crypto.AEADBadTagException: Tag mismatch\",\"caused_by\":{\"type\":\"a_e_a_d_bad_tag_exception\",\"reason\":\"Tag mismatch\"}}}",
            );
        }
        out.push(b'}');
    }
    out.extend_from_slice(b"}}");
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
    let local = engine.local_node();
    let node_id = ctx.matched.param("node_id").unwrap_or(local.id.as_str());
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

/// `GET /_cluster/settings/_describe?settings=a,b.*`.
fn op_describe_settings(ctx: &HttpRequestContext) -> QuorixResult<Resp> {
    let Some(selectors) = ctx
        .query
        .extra
        .get("settings")
        .filter(|s| !s.trim().is_empty())
    else {
        return Err(QuorixError::IllegalArgument {
            reason: "the [settings] parameter is required".to_owned(),
        });
    };
    let described = crate::cluster_settings::describe(selectors)?;
    let mut out = Vec::with_capacity(256);
    out.extend_from_slice(b"{\"settings\":{");
    for (i, item) in described.iter().enumerate() {
        if i > 0 {
            out.push(b',');
        }
        write_key(&mut out, &item.key);
        out.extend_from_slice(b"{\"dynamic\":");
        write_bool(&mut out, item.dynamic);
        if let Some(default) = item.default {
            out.extend_from_slice(b",\"default\":");
            write_json_str(&mut out, default);
        }
        out.push(b'}');
    }
    out.extend_from_slice(b"}}");
    Ok(ok_json(StatusCode::OK, out))
}

const WLM_LIST_HEADERS: [&str; 9] = [
    "NODE_ID",
    "WORKLOAD_GROUP_ID",
    "TOTAL_COMPLETIONS",
    "TOTAL_REJECTIONS",
    "TOTAL_CANCELLATIONS",
    "TOTAL_THROTTLED",
    "TOTAL_WOULD_THROTTLE",
    "CPU_USAGE",
    "MEMORY_USAGE",
];
const WLM_LIST_MAX_SIZE: usize = 100;
const WLM_LIST_DEFAULT_SIZE: usize = 10;

/// `GET /_list/wlm_stats`: one row per workload group, paged.
fn op_wlm_list_stats(engine: &SingleNodeEngine, ctx: &HttpRequestContext) -> QuorixResult<Resp> {
    let params = &ctx.query.extra;
    let sort = params.get("sort").map_or("node_id", String::as_str);
    if !matches!(sort, "node_id" | "workload_group") {
        return Err(QuorixError::IllegalArgument {
            reason: "Invalid value for 'sort'. Allowed: 'node_id', 'workload_group'".to_owned(),
        });
    }
    let descending = match params.get("order").map_or("asc", String::as_str) {
        "asc" => false,
        "desc" => true,
        _ => {
            return Err(QuorixError::IllegalArgument {
                reason: "Invalid value for 'order'. Allowed: 'asc', 'desc'".to_owned(),
            });
        }
    };
    let size = match params.get("size") {
        None => WLM_LIST_DEFAULT_SIZE,
        Some(raw) => match raw.trim().parse::<usize>() {
            Ok(n) if (1..=WLM_LIST_MAX_SIZE).contains(&n) => n,
            _ => {
                return Err(QuorixError::IllegalArgument {
                    reason: "Invalid value for 'size'. Allowed range: 1 to 100".to_owned(),
                });
            }
        },
    };
    let offset = match params.get("next_token").filter(|t| !t.is_empty()) {
        None => 0,
        Some(token) => match token
            .strip_prefix("wlm-")
            .and_then(|n| n.parse::<usize>().ok())
        {
            Some(n) => n,
            None => {
                let body = br#"{"error":"Pagination state has changed (e.g., new workload groups added or removed). Please restart pagination from the beginning by omitting the 'next_token' parameter.","details":"Invalid pagination token format"}"#;
                return Ok(ok_json(StatusCode::BAD_REQUEST, body.to_vec()));
            }
        },
    };
    let local = engine.local_node();
    let stats: WlmNodeStats = engine.wlm().node_stats(local.id.as_str());
    let mut rows: Vec<[String; 9]> = vec![[
        stats.node_id.clone(),
        "DEFAULT_WORKLOAD_GROUP".to_owned(),
        "0".to_owned(),
        "0".to_owned(),
        "0".to_owned(),
        "0".to_owned(),
        "0".to_owned(),
        "0.0".to_owned(),
        "0.0".to_owned(),
    ]];
    for group in &stats.query_groups {
        rows.push([
            stats.node_id.clone(),
            group.query_group_id.clone(),
            group.total_completions.to_string(),
            group.total_rejections.to_string(),
            group.total_cancellations.to_string(),
            "0".to_owned(),
            "0".to_owned(),
            format!("{:?}", group.current_usage.cpu),
            format!("{:?}", group.current_usage.memory),
        ]);
    }
    let key = if sort == "node_id" { 0 } else { 1 };
    rows.sort_by(|a, b| a[key].cmp(&b[key]).then_with(|| a[1].cmp(&b[1])));
    if descending {
        rows.reverse();
    }
    let end = (offset + size).min(rows.len());
    let page = rows.get(offset.min(end)..end).unwrap_or_default();
    let mut lines: Vec<[String; 9]> = Vec::new();
    if params.get("v").is_some_and(|v| v.is_empty() || v == "true") {
        lines.push(WLM_LIST_HEADERS.map(str::to_owned));
    }
    lines.extend(page.iter().cloned());
    let next = (end < rows.len()).then(|| format!("wlm-{end}"));
    if next.is_none() {
        let mut footer: [String; 9] = std::array::from_fn(|_| "-".to_owned());
        footer[0] = "No more pages available".to_owned();
        lines.push(footer);
    }
    let widths: Vec<usize> = (0..9)
        .map(|c| {
            lines
                .iter()
                .map(|l| l[c].chars().count())
                .max()
                .unwrap_or(0)
        })
        .collect();
    let mut text = String::new();
    for line in &lines {
        for (c, cell) in line.iter().enumerate() {
            if c > 0 {
                text.push_str(" | ");
            }
            text.push_str(cell);
            if c < 8 {
                text.extend(std::iter::repeat_n(' ', widths[c] - cell.chars().count()));
            }
        }
        text.push('\n');
    }
    if let Some(token) = next {
        text.push_str(&format!("next_token: {token}\n"));
    }
    let mut resp = ok_json(StatusCode::OK, text.into_bytes());
    resp.headers_mut().insert(
        hyper::header::CONTENT_TYPE,
        hyper::header::HeaderValue::from_static("text/plain; charset=UTF-8"),
    );
    Ok(resp)
}

// Silence unused-import warnings for helpers retained for parity with neighboring modules.
const _: fn(&mut Vec<u8>, i64) = write_i64;
const _: fn(&DedupObject<'_>, &str) -> Option<bool> = arena_bool;
