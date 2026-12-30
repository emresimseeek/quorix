//! Scrolls and points in time over indices on different nodes. Every node keeps its own
//! context, and the id that the client gets names all of them, so that any node can read the
//! next page and a node that is gone costs only its own shards. A context answers only to the
//! user who opened it, which each node checks with the credentials of the request.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Duration;

use quorix_common::{NodeId, QuorixError};
use quorix_http::cluster_service::NodeHttpRequest;
use quorix_http::core_handler::{Plan, Rendered, plan};
pub(super) use quorix_http::cross_cursor::is_cross;
use quorix_http::cross_cursor::{CrossId, MIN_NODE_LIMIT, MIN_REMOTE_LIMIT, NodeContext};
use quorix_http::remote_search::{
    FILTERS_HEADER, QueryReply, QueryStep, ScrollStep, UNITS_HEADER, encode_index_filters, merge,
};
use quorix_http::{FullBytesBody, HttpRequestContext, Response, error_response};
use serde_json::{Map, Value, json};
use tokio::time::Instant;

use super::cursor_ids::{IdKind, split};
use super::http_parts::{node_request, percent_encode, to_response};
use super::placement::{
    ReadChoice, SearchPreference, any_split, assign_unit_parts, copies_for_all_units, copies_of,
    only_nodes_error, parse_preference_checked, pick_read_node, read_node, selector_predicate,
    unit_targets_for,
};
use super::split::{Part, assign_parts, call_all, json_response, raw_json_response};
use super::steps::{
    Answered, Failed, Lost, Queried, Search, compute_shard_bases, compute_slice_shards, error_body,
    fill, shard_count_of, sort_answered_deterministically, speaks_steps, step_request,
};
use super::{ForwardingHandler, READ_WAIT, call_node_http, is_present};

const SCROLL_PATH: &str = "/_search/scroll";
const PIT_PATH: &str = "/_search/point_in_time";
/// Internal header marking a scroll/clear-scroll call forwarded to the remote-scroll buffer owner.
pub(super) const REMOTE_SCROLL_OWNER_HEADER: &str = "x-quorix-remote-scroll-owner";
/// Internal header marking a PIT search/delete call forwarded to the remote-PIT record owner.
pub(super) const REMOTE_PIT_OWNER_HEADER: &str = "x-quorix-remote-pit-owner";

fn with_internal_header(mut req: NodeHttpRequest, name: &str) -> NodeHttpRequest {
    req.headers.retain(|(k, _)| !k.eq_ignore_ascii_case(name));
    req.headers.push((name.to_owned(), "1".to_owned()));
    req
}

fn failed_value_to_error(status: u16, value: &Value, fallback: &str) -> QuorixError {
    let error_type = value
        .pointer("/error/type")
        .and_then(Value::as_str)
        .unwrap_or("search_phase_execution_exception")
        .to_owned();
    let reason = value
        .pointer("/error/reason")
        .and_then(Value::as_str)
        .unwrap_or(fallback)
        .to_owned();
    QuorixError::Typed {
        status,
        error_type,
        reason,
        caused_by: None,
    }
}

fn with_remote_scroll_owner_header(req: NodeHttpRequest) -> NodeHttpRequest {
    with_internal_header(req, REMOTE_SCROLL_OWNER_HEADER)
}

fn with_remote_pit_owner_header(req: NodeHttpRequest) -> NodeHttpRequest {
    with_internal_header(req, REMOTE_PIT_OWNER_HEADER)
}

fn missing_context(id: &str) -> Response<FullBytesBody> {
    error_response(&QuorixError::ResourceNotFound {
        resource_type: "search_context".to_owned(),
        resource_id: id.to_owned(),
        reason: format!("No search context found for id [{id}]"),
    })
}

fn failed((status, value): Failed) -> Response<FullBytesBody> {
    json_response(status, &value)
}

/// The keys of a search that the merge of its pages reads.
const MERGE_KEYS: [&str; 4] = ["sort", "size", "seq_no_primary_term", "version"];

fn scroll_plan_params(saved: &BTreeMap<String, String>) -> BTreeMap<String, String> {
    let mut params = saved.clone();
    params.insert("search_pipeline".to_owned(), "_none".to_owned());
    params
}

/// The `_scroll_id` of a scroll whose first page `answered` gave.
#[allow(clippy::too_many_arguments)]
pub(super) fn scroll_id(
    search: &Search,
    plan: &Plan,
    names: &[String],
    answered: &[Answered],
    lost: &[Lost],
    missing: &[(String, u32)],
    unassigned: u64,
    shard_bases: &BTreeMap<String, u32>,
    slice_shards: &BTreeMap<String, Vec<u32>>,
) -> String {
    let raw: Value = serde_json::from_slice(&search.body).unwrap_or_default();
    let mut body = Map::new();
    for key in ["sort", "_source", "seq_no_primary_term", "version"] {
        if let Some(value) = raw.get(key) {
            body.insert(key.to_owned(), value.clone());
        }
    }
    body.insert("size".to_owned(), json!(plan.merge.size));
    let mut failed: Vec<String> = Vec::new();
    let mut failed_units: Vec<(String, u32)> = Vec::new();
    for (name, shard) in missing {
        if *shard == 0 && !answered.iter().any(|a| a.part.units.contains_key(name)) {
            failed.push(name.clone());
        } else {
            failed_units.push((name.clone(), *shard));
        }
    }
    for entry in lost {
        if entry.part.units.is_empty() {
            failed.extend(entry.part.indices.clone());
        } else {
            for name in &entry.part.indices {
                match entry.part.units.get(name) {
                    Some(list) => {
                        for &shard in list {
                            failed_units.push((name.clone(), shard));
                        }
                    }
                    None => failed.push(name.clone()),
                }
            }
        }
    }
    let mut parts = Vec::new();
    for answer in answered {
        match &answer.reply.scroll {
            Some(context) => {
                let counts: Value =
                    serde_json::from_str(answer.reply.shards.get()).unwrap_or_default();
                parts.push(NodeContext {
                    n: answer.part.node.as_str().to_owned(),
                    c: context.clone(),
                    i: answer.part.indices.clone(),
                    s: counts["total"].as_u64().unwrap_or(0),
                    u: answer.part.units.clone(),
                });
            }
            None => {
                if answer.part.units.is_empty() {
                    failed.extend(answer.part.indices.clone());
                } else {
                    for name in &answer.part.indices {
                        match answer.part.units.get(name) {
                            Some(list) => {
                                for &shard in list {
                                    failed_units.push((name.clone(), shard));
                                }
                            }
                            None => failed.push(name.clone()),
                        }
                    }
                }
            }
        }
    }
    CrossId {
        p: parts,
        o: names.to_vec(),
        l: failed,
        lu: failed_units,
        u: unassigned,
        sb: shard_bases.clone(),
        sl: slice_shards.clone(),
        b: Value::Object(body).to_string(),
        q: {
            let mut params: BTreeMap<String, String> = search
                .params
                .iter()
                .filter(|(key, _)| {
                    MERGE_KEYS.contains(&key.as_str()) || *key == "allow_partial_search_results"
                })
                .map(|(key, value)| (key.clone(), value.clone()))
                .collect();
            params.insert("search_pipeline".to_owned(), "_none".to_owned());
            params
        },
        ..CrossId::default()
    }
    .encode()
}

impl ForwardingHandler {
    fn decode_id(&self, id: &str) -> Option<CrossId> {
        let max_nodes = self.core.state().nodes.len().max(MIN_NODE_LIMIT);
        let max_remotes = self
            .engine
            .remote_clusters()
            .list()
            .len()
            .max(MIN_REMOTE_LIMIT);
        CrossId::decode_with_remotes(id, max_nodes, max_remotes)
    }

    /// Opens a point in time that targets at least one remote cluster.
    pub(super) async fn create_pit_with_remotes(
        &self,
        ctx: HttpRequestContext,
        expr: Option<String>,
    ) -> Response<FullBytesBody> {
        let params = ctx.query.extra.clone();
        let ignore = params
            .get("ignore_unavailable")
            .is_some_and(|v| v != "false");
        let allow = params.get("allow_no_indices").is_none_or(|v| v != "false");
        let split = match quorix_http::remote_clusters::split_targets(
            self.engine.remote_clusters(),
            expr.as_deref(),
            ignore,
            allow,
        ) {
            Ok(split) => split,
            Err(err) => return error_response(&err),
        };
        let base = node_request(&ctx, Self::call_timeout(Instant::now() + READ_WAIT));
        let runner_local = Arc::new(ForwardingHandler {
            inner: Arc::clone(&self.inner),
            core: Arc::clone(&self.core),
            engine: Arc::clone(&self.engine),
            rotate: std::sync::atomic::AtomicUsize::new(0),
            ids: quorix_index::FlakeIdGenerator::system(),
        });
        let base_local = base.clone();
        let runner_clear = Arc::clone(&runner_local);
        let base_clear = base.clone();
        let local_clear: quorix_http::remote_clusters::LocalClearFn = Arc::new(move |local_id| {
            let runner = Arc::clone(&runner_clear);
            let base = base_clear.clone();
            Box::pin(async move {
                let _ = runner.delete_local_pit_id_result(&base, &local_id).await;
            })
        });
        let me_str = self.me().as_str().to_owned();
        let result = quorix_http::remote_clusters::execute_create_pit_with_options(
            &self.engine,
            &split,
            &ctx.effective_body,
            &params,
            &ctx.security_context,
            self.core.has_cluster().then_some(me_str.as_str()),
            move |local_expr, _body, fwd_params| async move {
                runner_local
                    .create_local_pit(&base_local, local_expr, &fwd_params)
                    .await
            },
            Some(local_clear),
        )
        .await;
        match result {
            Ok(bytes) => raw_json_response(200, bytes),
            Err(err) => error_response(&err),
        }
    }

    async fn create_local_pit(
        &self,
        base: &NodeHttpRequest,
        local_expr: Option<String>,
        fwd_params: &BTreeMap<String, String>,
    ) -> quorix_common::QuorixResult<Vec<u8>> {
        let query = fwd_params
            .iter()
            .map(|(k, v)| format!("{}={}", percent_encode(k), percent_encode(v)))
            .collect::<Vec<_>>()
            .join("&");
        if let Some(resp) = self
            .create_pit_across_with_base(base, local_expr.as_deref(), fwd_params, &query)
            .await
        {
            let status = resp.status().as_u16();
            let bytes = resp.into_body().into_bytes();
            if (200..300).contains(&status) {
                return Ok(bytes.to_vec());
            }
            let parsed: Value = serde_json::from_slice(&bytes).unwrap_or_else(|_| json!({}));
            return Err(failed_value_to_error(
                status,
                &parsed,
                "failed to create point in time",
            ));
        }
        let pit_preference =
            parse_preference_checked(fwd_params.get("preference").map(String::as_str))
                .map(|(_, p)| p);
        let pit_local_fresh = match &pit_preference {
            Ok(pref) => {
                crate::cluster::write_gate::local_fresh_for(
                    &self.core,
                    pref,
                    Instant::now() + READ_WAIT,
                )
                .await
            }
            Err(_) => false,
        };
        let target_node = {
            let state = self.core.state();
            let copies = copies_of(&state, local_expr.as_deref());
            if copies.is_empty() {
                self.me().clone()
            } else {
                let preference = pit_preference?;
                let order: Vec<String> = copies.iter().map(|c| c.name.clone()).collect();
                let (targets, _) = unit_targets_for(&state, &order, &BTreeMap::new());
                let local_fresh = pit_local_fresh;
                let manager = self.core.leader_id();
                let rotate = self.rotate.fetch_add(1, Ordering::Relaxed);
                match pick_read_node(
                    &state,
                    self.me(),
                    manager.as_ref(),
                    &targets,
                    rotate,
                    &preference,
                    local_fresh,
                    |n| is_present(&state, n),
                    &[],
                ) {
                    ReadChoice::One(node) => node,
                    ReadChoice::Spread if preference == SearchPreference::Default => {
                        self.me().clone()
                    }
                    ReadChoice::Spread => {
                        return Err(quorix_common::QuorixError::NoShardAvailable {
                            reason: "no node holds an in-sync copy".to_owned(),
                        });
                    }
                    ReadChoice::Failed(status, kind, reason) => {
                        let (_, value) = error_body(status, kind, &reason);
                        return Err(failed_value_to_error(status, &value, &reason));
                    }
                }
            }
        };
        let names = local_expr
            .unwrap_or_default()
            .split(',')
            .filter(|s| !s.is_empty())
            .map(percent_encode)
            .collect::<Vec<_>>()
            .join(",");
        let mut req = base.clone();
        req.method = "POST".to_owned();
        req.path = if query.is_empty() {
            format!("/{names}/_search/point_in_time")
        } else {
            format!("/{names}/_search/point_in_time?{query}")
        };
        req.body = Vec::new().into();
        let answer = call_node_http(&self.core, &target_node, req)
            .await
            .map_err(|err| crate::cluster::wire::call_error(&err))?;
        if (200..300).contains(&answer.status) {
            if let Ok(text) = std::str::from_utf8(&answer.body)
                && let Some(prefixed) =
                    super::cursor_ids::prefix_answer(text, IdKind::Pit, &target_node)
            {
                return Ok(prefixed.into_bytes());
            }
            Ok(answer.body.to_vec())
        } else {
            let parsed: Value = serde_json::from_slice(&answer.body).unwrap_or_else(|_| json!({}));
            Err(failed_value_to_error(
                answer.status,
                &parsed,
                "failed to create point in time",
            ))
        }
    }

    /// Clears a local single-node or cross-node scroll ID via HTTP forwarding.
    pub(super) async fn clear_local_scroll_id(&self, base: &NodeHttpRequest, local_id: &str) {
        let _ = self.clear_local_scroll_id_result(base, local_id).await;
    }

    async fn clear_local_scroll_id_result(
        &self,
        base: &NodeHttpRequest,
        local_id: &str,
    ) -> (bool, u64, bool) {
        if is_cross(local_id) {
            let resp = self
                .close_with_base(base, IdKind::Scroll, &[local_id.to_owned()], false)
                .await;
            let status = resp.status().as_u16();
            let body = resp.into_body().into_bytes();
            let val: Value = serde_json::from_slice(&body).unwrap_or_default();
            let ok = val
                .get("succeeded")
                .and_then(Value::as_bool)
                .unwrap_or(status == 200 || status == 404);
            let freed = val.get("num_freed").and_then(Value::as_u64).unwrap_or(0);
            return (ok, freed, status == 404);
        }
        let (node, raw_id) = match split(local_id)
            .and_then(|(node_name, rest)| NodeId::new(node_name).ok().map(|n| (n, rest)))
        {
            Some((node, rest)) => {
                if node != *self.me() && !is_present(&self.core.state(), &node) {
                    return (true, 0, true);
                }
                (node, rest)
            }
            None => (self.me().clone(), local_id),
        };
        let req = delete_request(base, SCROLL_PATH, "scroll_id", &[raw_id]);
        let answer = call_node_http(&self.core, &node, req).await;
        match answer {
            Ok(answer) => {
                let val: Value = serde_json::from_slice(&answer.body).unwrap_or_default();
                let ok = val
                    .get("succeeded")
                    .and_then(Value::as_bool)
                    .unwrap_or(answer.status == 200 || answer.status == 404);
                let freed = val.get("num_freed").and_then(Value::as_u64).unwrap_or(0);
                let miss = answer.status == 404;
                (ok, freed, miss)
            }
            Err(_) => (false, 0, false),
        }
    }

    async fn delete_local_pit_id_result(&self, base: &NodeHttpRequest, local_id: &str) -> bool {
        if is_cross(local_id) {
            let resp = self
                .close_with_base(base, IdKind::Pit, &[local_id.to_owned()], false)
                .await;
            let status = resp.status().as_u16();
            if status == 404 {
                return true;
            }
            let body = resp.into_body().into_bytes();
            let val: Value = serde_json::from_slice(&body).unwrap_or_default();
            return status == 200
                && val["pits"].as_array().is_some_and(|list| {
                    list.iter()
                        .all(|p| p["successful"].as_bool() != Some(false))
                });
        }
        let (node, raw_id) = match split(local_id)
            .and_then(|(node_name, rest)| NodeId::new(node_name).ok().map(|n| (n, rest)))
        {
            Some((node, rest)) => {
                if node != *self.me() && !is_present(&self.core.state(), &node) {
                    return true;
                }
                (node, rest)
            }
            None => (self.me().clone(), local_id),
        };
        let req = delete_request(base, PIT_PATH, "pit_id", &[raw_id]);
        match call_node_http(&self.core, &node, req).await {
            Ok(answer) if answer.status == 200 => {
                let val: Value = serde_json::from_slice(&answer.body).unwrap_or_default();
                val["pits"]
                    .as_array()
                    .and_then(|list| list.first())
                    .and_then(|p| p["successful"].as_bool())
                    .unwrap_or(true)
            }
            Ok(answer) if answer.status == 404 => true,
            _ => false,
        }
    }

    async fn run_local_scroll_page(
        &self,
        base: &NodeHttpRequest,
        local_id: &str,
        keep_alive: Option<String>,
        sec: Option<&quorix_common::SecurityContext>,
    ) -> quorix_common::QuorixResult<Vec<u8>> {
        if is_cross(local_id) {
            return self
                .scroll_page_with_base(base, local_id, keep_alive, sec)
                .await
                .map_err(|(status, val)| {
                    failed_value_to_error(status, &val, "local scroll failed")
                });
        }
        let (node, raw_id, prefixed_node) = match split(local_id)
            .and_then(|(node_name, rest)| NodeId::new(node_name).ok().map(|n| (n, rest)))
        {
            Some((node, rest)) => {
                if node != *self.me() && !is_present(&self.core.state(), &node) {
                    return Err(QuorixError::ResourceNotFound {
                        resource_type: "search_context".to_owned(),
                        resource_id: local_id.to_owned(),
                        reason: format!("No search context found for id [{local_id}]"),
                    });
                }
                (node.clone(), rest, Some(node))
            }
            None => (self.me().clone(), local_id, None),
        };
        let mut payload = json!({ "scroll_id": raw_id });
        if let Some(ka) = keep_alive {
            payload["scroll"] = json!(ka);
        }
        let mut req = base.clone();
        req.method = "POST".to_owned();
        req.path = SCROLL_PATH.to_owned();
        req.headers.retain(|(name, _)| {
            !["content-type", "content-length", "content-encoding"]
                .iter()
                .any(|dropped| name.eq_ignore_ascii_case(dropped))
        });
        req.headers
            .push(("content-type".to_owned(), "application/json".to_owned()));
        req.body = payload.to_string().into_bytes().into();
        let answer = call_node_http(&self.core, &node, req)
            .await
            .map_err(|err| crate::cluster::wire::call_error(&err))?;
        if (200..300).contains(&answer.status) {
            if let Some(prefix_node) = prefixed_node
                && let Ok(text) = std::str::from_utf8(&answer.body)
                && let Some(prefixed) =
                    super::cursor_ids::prefix_answer(text, IdKind::Scroll, &prefix_node)
            {
                return Ok(prefixed.into_bytes());
            }
            Ok(answer.body.to_vec())
        } else {
            let val: Value = serde_json::from_slice(&answer.body).unwrap_or_default();
            Err(failed_value_to_error(
                answer.status,
                &val,
                "local scroll failed",
            ))
        }
    }

    async fn run_local_pit_page(
        &self,
        base: &NodeHttpRequest,
        body: Vec<u8>,
        params: BTreeMap<String, String>,
        sec: Option<&quorix_common::SecurityContext>,
    ) -> quorix_common::QuorixResult<Vec<u8>> {
        let mut parsed: Option<Value> = serde_json::from_slice(&body).ok();
        let local_pit_id = parsed
            .as_ref()
            .and_then(|v| v.pointer("/pit/id"))
            .and_then(Value::as_str)
            .map(str::to_owned);
        if let Some(ref pit_id) = local_pit_id
            && is_cross(pit_id)
        {
            let cursor = self
                .decode_id(pit_id)
                .ok_or_else(|| QuorixError::ResourceNotFound {
                    resource_type: "search_context".to_owned(),
                    resource_id: pit_id.clone(),
                    reason: format!("No search context found for id [{pit_id}]"),
                })?;
            let mut val = parsed.unwrap_or_else(|| json!({}));
            return self
                .pit_page_with_base(base, pit_id, &cursor, &mut val, &params, true, sec)
                .await
                .map(|rendered| rendered.response())
                .map_err(|(status, value)| {
                    failed_value_to_error(status, &value, "local pit search failed")
                });
        }
        let (node, rewritten_body, restore_id) = match local_pit_id
            .as_deref()
            .and_then(split)
            .and_then(|(node_name, rest)| NodeId::new(node_name).ok().map(|n| (n, rest.to_owned())))
        {
            Some((node, rest)) => {
                if node != *self.me() && !is_present(&self.core.state(), &node) {
                    let id = local_pit_id.unwrap_or_default();
                    return Err(QuorixError::ResourceNotFound {
                        resource_type: "search_context".to_owned(),
                        resource_id: id.clone(),
                        reason: format!("No search context found for id [{id}]"),
                    });
                }
                if let Some(Value::Object(map)) = parsed.as_mut()
                    && let Some(Value::Object(pit)) = map.get_mut("pit")
                {
                    pit.insert("id".to_owned(), json!(rest));
                }
                let updated = parsed
                    .as_ref()
                    .and_then(|v| serde_json::to_vec(v).ok())
                    .unwrap_or(body);
                (node, updated, local_pit_id)
            }
            None => (self.me().clone(), body, None),
        };
        let query = params
            .iter()
            .map(|(k, v)| format!("{}={}", percent_encode(k), percent_encode(v)))
            .collect::<Vec<_>>()
            .join("&");
        let mut req = base.clone();
        req.method = "POST".to_owned();
        req.path = if query.is_empty() {
            "/_search".to_owned()
        } else {
            format!("/_search?{query}")
        };
        req.headers.retain(|(name, _)| {
            !["content-type", "content-length", "content-encoding"]
                .iter()
                .any(|dropped| name.eq_ignore_ascii_case(dropped))
        });
        req.headers
            .push(("content-type".to_owned(), "application/json".to_owned()));
        req.body = rewritten_body.into();
        let answer = call_node_http(&self.core, &node, req)
            .await
            .map_err(|err| crate::cluster::wire::call_error(&err))?;
        if (200..300).contains(&answer.status) {
            if let Some(full_id) = restore_id
                && let Ok(mut val) = serde_json::from_slice::<Value>(&answer.body)
                && let Some(obj) = val.as_object_mut()
            {
                obj.insert("pit_id".to_owned(), json!(full_id));
                return serde_json::to_vec(&val).map_err(|err| QuorixError::Internal {
                    reason: format!("failed to serialize local pit response: {err}"),
                    caused_by: None,
                });
            }
            Ok(answer.body.to_vec())
        } else {
            let val: Value = serde_json::from_slice(&answer.body).unwrap_or_default();
            Err(failed_value_to_error(
                answer.status,
                &val,
                "local pit search failed",
            ))
        }
    }

    async fn close_remote_ids(
        &self,
        ctx: &HttpRequestContext,
        kind: IdKind,
        ids: &[String],
    ) -> Response<FullBytesBody> {
        self.close_remote_ids_inner(ctx, kind, ids, true).await
    }

    async fn close_remote_ids_inner(
        &self,
        ctx: &HttpRequestContext,
        kind: IdKind,
        ids: &[String],
        may_forward: bool,
    ) -> Response<FullBytesBody> {
        let base = node_request(ctx, Self::call_timeout(Instant::now() + READ_WAIT));
        let mut entries_pit = Vec::new();
        let mut succeeded = true;
        let mut freed = 0u64;
        let mut missing = false;
        for id in ids {
            let Some(cursor) = self.decode_id(id) else {
                if kind == IdKind::Pit {
                    entries_pit.push(json!({ "pit_id": id, "successful": true }));
                } else {
                    missing = true;
                }
                continue;
            };
            if cursor.has_remote() {
                if kind == IdKind::Pit {
                    let owner = may_forward
                        .then_some(cursor.cn.as_deref())
                        .flatten()
                        .and_then(|name| NodeId::new(name).ok())
                        .filter(|node| node != self.me() && is_present(&self.core.state(), node));
                    if let Some(node) = owner {
                        let req = with_remote_pit_owner_header(delete_request(
                            &base,
                            PIT_PATH,
                            "pit_id",
                            &[id.as_str()],
                        ));
                        match call_node_http(&self.core, &node, req).await {
                            Ok(answer) => {
                                if answer.status != 200 && answer.status != 404 {
                                    return to_response(answer, None);
                                }
                                let val: Value =
                                    serde_json::from_slice(&answer.body).unwrap_or_default();
                                let ok = val["pits"]
                                    .as_array()
                                    .and_then(|list| list.first())
                                    .and_then(|p| p["successful"].as_bool())
                                    .unwrap_or(false);
                                entries_pit.push(json!({ "pit_id": id, "successful": ok }));
                                continue;
                            }
                            Err(_) => {
                                entries_pit.push(json!({ "pit_id": id, "successful": false }));
                                continue;
                            }
                        }
                    }
                    let res = quorix_http::remote_clusters::delete_remote_pit_with_local(
                        &self.engine,
                        id,
                        &cursor,
                        &ctx.security_context,
                        |local_id| {
                            let base = base.clone();
                            async move { self.delete_local_pit_id_result(&base, &local_id).await }
                        },
                    )
                    .await;
                    match res {
                        Ok(ok) => entries_pit.push(json!({ "pit_id": id, "successful": ok })),
                        Err(err) => return error_response(&err),
                    }
                } else {
                    // Forward to the coordinator node holding the scroll buffer if alive.
                    let owner = may_forward
                        .then_some(cursor.cn.as_deref())
                        .flatten()
                        .and_then(|name| NodeId::new(name).ok())
                        .filter(|node| node != self.me() && is_present(&self.core.state(), node));
                    if let Some(node) = owner {
                        let req = with_remote_scroll_owner_header(delete_request(
                            &base,
                            SCROLL_PATH,
                            "scroll_id",
                            &[id.as_str()],
                        ));
                        if let Ok(answer) = call_node_http(&self.core, &node, req).await {
                            if answer.status != 200 && answer.status != 404 {
                                return to_response(answer, None);
                            }
                            let val: Value =
                                serde_json::from_slice(&answer.body).unwrap_or_default();
                            succeeded &= val
                                .get("succeeded")
                                .and_then(Value::as_bool)
                                .unwrap_or(answer.status == 200 || answer.status == 404);
                            freed = freed.saturating_add(
                                val.get("num_freed").and_then(Value::as_u64).unwrap_or(0),
                            );
                            missing |= answer.status == 404;
                            continue;
                        }
                    }
                    let res = quorix_http::remote_clusters::clear_remote_scroll_with_local(
                        &self.engine,
                        id,
                        &cursor,
                        &ctx.security_context,
                        |local_id| {
                            let base = base.clone();
                            async move { self.clear_local_scroll_id_result(&base, &local_id).await }
                        },
                    )
                    .await;
                    match res {
                        Ok((ok, n, miss)) => {
                            succeeded &= ok;
                            freed = freed.saturating_add(n);
                            missing |= miss;
                        }
                        Err(err) => return error_response(&err),
                    }
                }
            } else if kind == IdKind::Pit {
                let ok = self.delete_local_pit_id_result(&base, id).await;
                entries_pit.push(json!({ "pit_id": id, "successful": ok }));
            } else {
                let (ok, n, miss) = self.clear_local_scroll_id_result(&base, id).await;
                succeeded &= ok;
                freed = freed.saturating_add(n);
                missing |= miss;
            }
        }
        if kind == IdKind::Pit {
            json_response(200, &json!({ "pits": entries_pit }))
        } else {
            let status = if freed == 0 && missing { 404 } else { 200 };
            json_response(
                status,
                &json!({ "succeeded": succeeded, "num_freed": freed }),
            )
        }
    }

    fn extract_scroll_ids(ctx: &HttpRequestContext) -> Vec<String> {
        let path_id = ctx
            .matched
            .param("scroll_id")
            .or_else(|| ctx.matched.param("id"))
            .map(str::to_owned);
        let query_id = path_id
            .is_none()
            .then(|| ctx.query.extra.get("scroll_id").cloned())
            .flatten();
        let mut ids = Vec::new();
        if let Some(url) = path_id.as_ref().or(query_id.as_ref()) {
            ids.extend(url.split(',').filter(|s| !s.is_empty()).map(str::to_owned));
        }
        if let Ok(text) = std::str::from_utf8(&ctx.body) {
            ids.extend(super::cursor_ids::request_ids(text, IdKind::Scroll));
        }
        ids
    }

    /// Runs a forwarded remote-scroll continuation directly on the node holding `cb`.
    pub(super) async fn handle_forwarded_remote_scroll(
        &self,
        mut ctx: HttpRequestContext,
    ) -> Response<FullBytesBody> {
        if let Err(denied) = quorix_http::authorize_request(&self.engine, &mut ctx) {
            return error_response(&denied);
        }
        let ids = Self::extract_scroll_ids(&ctx);
        if let Some(id) = ids.iter().find(|id| is_cross(id))
            && let Some(cursor) = self.decode_id(id)
            && cursor.has_remote()
        {
            return self
                .remote_scroll_page_inner(&ctx, id, &cursor, false)
                .await;
        }
        self.inner.handle(ctx).await
    }

    /// Runs a forwarded remote-scroll clear directly on the node holding `cb`.
    pub(super) async fn handle_forwarded_remote_scroll_clear(
        &self,
        mut ctx: HttpRequestContext,
    ) -> Response<FullBytesBody> {
        if let Err(denied) = quorix_http::authorize_request(&self.engine, &mut ctx) {
            return error_response(&denied);
        }
        let ids = Self::extract_scroll_ids(&ctx);
        if ids
            .iter()
            .any(|id| is_cross(id) && self.decode_id(id).is_some_and(|cursor| cursor.has_remote()))
        {
            return self
                .close_remote_ids_inner(&ctx, IdKind::Scroll, &ids, false)
                .await;
        }
        self.inner.handle(ctx).await
    }

    /// Runs a forwarded remote-PIT search directly on the node holding `cb`.
    pub(super) async fn handle_forwarded_remote_pit_search(
        &self,
        mut ctx: HttpRequestContext,
    ) -> Response<FullBytesBody> {
        if let Err(denied) = quorix_http::authorize_request(&self.engine, &mut ctx) {
            return error_response(&denied);
        }
        let expr = ctx.matched.param("index").map(str::to_owned);
        if let Some(resp) = self.pit_search_inner(&ctx, expr.as_deref(), false).await {
            return resp;
        }
        self.inner.handle(ctx).await
    }

    /// Runs a forwarded remote-PIT delete directly on the node holding `cb`.
    pub(super) async fn handle_forwarded_remote_pit_delete(
        &self,
        mut ctx: HttpRequestContext,
    ) -> Response<FullBytesBody> {
        if let Err(denied) = quorix_http::authorize_request(&self.engine, &mut ctx) {
            return error_response(&denied);
        }
        let ids = std::str::from_utf8(&ctx.body)
            .map(|text| super::cursor_ids::request_ids(text, IdKind::Pit))
            .unwrap_or_default();
        if ids
            .iter()
            .any(|id| is_cross(id) && self.decode_id(id).is_some_and(|cursor| cursor.has_remote()))
        {
            return self
                .close_remote_ids_inner(&ctx, IdKind::Pit, &ids, false)
                .await;
        }
        self.inner.handle(ctx).await
    }

    /// Answers a cursor request whose ids name contexts on several nodes. `None` for any other.
    pub(super) async fn cursor_across(
        &self,
        ctx: &HttpRequestContext,
        kind: IdKind,
        ids: &[String],
    ) -> Option<Response<FullBytesBody>> {
        if !self.core.has_cluster() || !matches!(kind, IdKind::Scroll | IdKind::Pit) {
            return None;
        }
        let closes = ctx.method.as_str() == "DELETE";
        let every = ids.iter().any(|id| id == "_all") || ctx.uri.path().ends_with("/_all");
        if closes {
            // Closing here and again on the node of the cursor would report nothing as freed.
            if !every && !ids.iter().any(|id| is_cross(id)) {
                return None;
            }
            if !every
                && ids.iter().any(|id| {
                    is_cross(id) && self.decode_id(id).is_some_and(|cursor| cursor.has_remote())
                })
            {
                return Some(self.close_remote_ids(ctx, kind, ids).await);
            }
            return Some(self.close(ctx, kind, ids, every).await);
        }
        let id = ids.iter().find(|id| is_cross(id))?;
        if let Some(cursor) = self.decode_id(id)
            && cursor.has_remote()
        {
            return Some(self.remote_scroll_page(ctx, id, &cursor).await);
        }
        Some(self.scroll_page(ctx, id).await)
    }

    async fn remote_scroll_page(
        &self,
        ctx: &HttpRequestContext,
        id: &str,
        cursor: &CrossId,
    ) -> Response<FullBytesBody> {
        self.remote_scroll_page_inner(ctx, id, cursor, true).await
    }

    async fn remote_scroll_page_inner(
        &self,
        ctx: &HttpRequestContext,
        id: &str,
        cursor: &CrossId,
        may_forward: bool,
    ) -> Response<FullBytesBody> {
        let base = node_request(ctx, Self::call_timeout(Instant::now() + READ_WAIT));
        let owner = may_forward
            .then_some(cursor.cn.as_deref())
            .flatten()
            .and_then(|name| NodeId::new(name).ok())
            .filter(|node| node != self.me() && is_present(&self.core.state(), node));
        if let Some(node) = owner {
            let fwd = with_remote_scroll_owner_header(base);
            return match call_node_http(&self.core, &node, fwd).await {
                Ok(answer) => to_response(answer, None),
                Err(err) => error_response(&crate::cluster::wire::call_error(&err)),
            };
        }
        let body: Value = serde_json::from_slice(&ctx.body).unwrap_or_default();
        let keep_alive = body["scroll"]
            .as_str()
            .map(str::to_owned)
            .or_else(|| ctx.query.extra.get("scroll").cloned());
        let runner_clear = Arc::new(ForwardingHandler {
            inner: Arc::clone(&self.inner),
            core: Arc::clone(&self.core),
            engine: Arc::clone(&self.engine),
            rotate: std::sync::atomic::AtomicUsize::new(0),
            ids: quorix_index::FlakeIdGenerator::system(),
        });
        let base_clear = base.clone();
        let local_clear: quorix_http::remote_clusters::LocalClearFn = Arc::new(move |local_id| {
            let runner = Arc::clone(&runner_clear);
            let base = base_clear.clone();
            Box::pin(async move {
                runner.clear_local_scroll_id(&base, &local_id).await;
            })
        });
        match quorix_http::remote_clusters::execute_scroll_page_with_local(
            &self.engine,
            id,
            cursor,
            keep_alive.as_deref(),
            &ctx.security_context,
            |local_id, ka| {
                let base = base.clone();
                let sec = ctx.security_context.clone();
                async move {
                    self.run_local_scroll_page(&base, &local_id, ka, Some(&sec))
                        .await
                }
            },
            Some(local_clear),
        )
        .await
        {
            Ok(bytes) => raw_json_response(200, bytes),
            Err(err) => error_response(&err),
        }
    }

    /// The next page of a scroll: one step on every node that has a context, one merge, one
    /// fetch.
    async fn scroll_page(&self, ctx: &HttpRequestContext, id: &str) -> Response<FullBytesBody> {
        let body: Value = serde_json::from_slice(&ctx.body).unwrap_or_default();
        let keep_alive = body["scroll"]
            .as_str()
            .map(str::to_owned)
            .or_else(|| ctx.query.extra.get("scroll").cloned());
        let base = node_request(ctx, Self::call_timeout(Instant::now() + READ_WAIT));
        match self
            .scroll_page_with_base(&base, id, keep_alive, Some(&ctx.security_context))
            .await
        {
            Ok(bytes) => raw_json_response(200, bytes),
            Err(error) => failed(error),
        }
    }

    /// Reads the next page of a cross-node scroll using `base` for node calls and caller auth.
    pub(super) async fn scroll_page_with_base(
        &self,
        base: &NodeHttpRequest,
        id: &str,
        keep_alive: Option<String>,
        sec: Option<&quorix_common::SecurityContext>,
    ) -> Result<Vec<u8>, Failed> {
        let started = Instant::now();
        let missing = || {
            error_body(
                404,
                "search_context_missing_exception",
                &format!("No search context found for id [{id}]"),
            )
        };
        let cursor = self.decode_id(id).ok_or_else(missing)?;
        let params = scroll_plan_params(&cursor.q);
        let expr = (!cursor.o.is_empty()).then(|| cursor.o.join(","));
        let mut plan = plan(
            &self.engine,
            expr.as_deref(),
            &cursor.o,
            cursor.b.as_bytes(),
            &params,
        )
        .ok_or_else(missing)?;
        plan.count_every_hit();
        let deadline = started + READ_WAIT;
        let mut base = base.clone();
        base.timeout = Self::call_timeout(deadline);
        let search = Search {
            expr: Some(cursor.o.join(",")),
            params,
            body: Vec::new(),
        };
        let mut parts = Vec::new();
        let mut requests = Vec::new();
        {
            let state = self.core.state();
            for context in &cursor.p {
                let node = NodeId::new(&context.n).map_err(|_| missing())?;
                if !self.asks(&state, &node) {
                    continue;
                }
                let step = ScrollStep {
                    id: context.c.clone(),
                    keep_alive: keep_alive.clone(),
                };
                let request = step_request(
                    &base,
                    &search,
                    self.me(),
                    "scroll",
                    serde_json::to_vec(&step).unwrap_or_default(),
                    Self::call_timeout(deadline),
                );
                parts.push(Part::new(
                    node.clone(),
                    context.i.clone(),
                    context.u.clone(),
                    &BTreeMap::new(),
                ));
                requests.push((node, request));
            }
        }
        let (answered, _, refused) = self.gather(parts, requests).await;
        // A 404 is the node saying that the context is not there.
        if let Some((status, value)) = refused
            && status != 404
        {
            self.release(&base, &search, &answered, deadline).await;
            if keep_alive.is_none() {
                self.close_on_nodes(&base, SCROLL_PATH, "scroll_id", contexts_of(&cursor))
                    .await;
            }
            return Err((status, value));
        }
        // Whatever kept a node from answering, its context is lost to this page.
        let lost = cursor
            .p
            .iter()
            .filter(|context| {
                // Two nodes can give their contexts the same id.
                !answered.iter().any(|a| {
                    a.part.node.as_str() == context.n
                        && a.reply.scroll.as_deref() == Some(context.c.as_str())
                })
            })
            .filter_map(lost_context)
            .collect();
        let mut missing_units: Vec<(String, u32)> =
            cursor.l.iter().map(|n| (n.clone(), 0)).collect();
        missing_units.extend(cursor.lu.iter().cloned());
        let queried = Queried {
            answered,
            lost,
            missing: missing_units,
        };
        let mut out = match self
            .counted(&base, &search, &plan, &queried, 404, deadline)
            .await
        {
            Ok(out) => out,
            Err(error) => {
                if keep_alive.is_none() {
                    self.close_on_nodes(&base, SCROLL_PATH, "scroll_id", contexts_of(&cursor))
                        .await;
                }
                return Err(error);
            }
        };
        out.shards_total = out.shards_total.saturating_add(cursor.u);
        out.shards_unavailable = cursor.u;
        out.scroll_id = keep_alive.is_some().then(|| id.to_owned());
        let rendered = match self
            .fetched(
                &base,
                &search,
                &plan,
                &cursor.o,
                queried.answered,
                out,
                started,
                sec,
            )
            .await
        {
            Ok(rendered) => rendered,
            Err(error) => {
                if keep_alive.is_none() {
                    self.close_on_nodes(&base, SCROLL_PATH, "scroll_id", contexts_of(&cursor))
                        .await;
                }
                return Err(error);
            }
        };
        // Without a new time the contexts end with this page.
        if keep_alive.is_none() {
            self.close_on_nodes(&base, SCROLL_PATH, "scroll_id", contexts_of(&cursor))
                .await;
        }
        Ok(rendered.response())
    }

    /// Closes a cross-node scroll id on every node that holds part of it.
    pub(super) async fn clear_scroll_with_base(&self, base: &NodeHttpRequest, id: &str) {
        let Some(cursor) = self.decode_id(id) else {
            return;
        };
        self.close_on_nodes(base, SCROLL_PATH, "scroll_id", contexts_of(&cursor))
            .await;
    }

    /// Whether `node` can be asked for a step.
    fn asks(&self, state: &quorix_common::ClusterState, node: &NodeId) -> bool {
        node == self.me() || is_present(state, node) && speaks_steps(state, node)
    }

    /// The merge and the fetch of a page whose query steps are counted in `out`.
    #[allow(clippy::too_many_arguments)]
    async fn fetched(
        &self,
        base: &NodeHttpRequest,
        search: &Search,
        plan: &Plan,
        order: &[String],
        answered: Vec<Answered>,
        out: Rendered,
        started: Instant,
        sec: Option<&quorix_common::SecurityContext>,
    ) -> Result<Rendered, Failed> {
        self.fetched_with_groups(base, search, plan, order, answered, out, started, sec)
            .await
            .map(|(out, _)| out)
    }

    #[allow(clippy::too_many_arguments)]
    async fn fetched_with_groups(
        &self,
        base: &NodeHttpRequest,
        search: &Search,
        plan: &Plan,
        order: &[String],
        mut answered: Vec<Answered>,
        mut out: Rendered,
        started: Instant,
        sec: Option<&quorix_common::SecurityContext>,
    ) -> Result<(Rendered, Vec<Value>), Failed> {
        let deadline = started + READ_WAIT;
        sort_answered_deterministically(&mut answered, order);
        self.reduced(
            base,
            search,
            plan,
            order,
            &mut answered,
            &mut out,
            deadline,
            sec,
        )
        .await?;
        if let Some(suggest_req) = &plan.suggest {
            match super::steps::merge_suggest(suggest_req, plan.typed_keys, &mut answered) {
                Ok(json) => out.suggest = json,
                Err(error) => {
                    self.release(base, search, &answered, deadline).await;
                    return Err(error);
                }
            }
        }
        let replies: Vec<&QueryReply> = answered.iter().map(|a| &a.reply).collect();
        let (merged, scores) = match &plan.hybrid {
            Some(spec) => match quorix_http::remote_search::merge_hybrid(spec, order, &replies) {
                Ok(fused) => (fused.merged, Some(fused.scores)),
                Err(err) => {
                    self.release(base, search, &answered, deadline).await;
                    return Err(error_body(
                        err.status_code(),
                        err.error_type(),
                        &err.to_string(),
                    ));
                }
            },
            None => (merge(&plan.merge, order, &replies), None),
        };
        let (hits, groups) = self
            .fetch_steps(
                base,
                search,
                plan,
                &answered,
                &merged,
                scores.as_deref(),
                &mut out,
                deadline,
            )
            .await?;
        out.hits = hits;
        fill(&mut out, plan, &merged);
        quorix_http::core_handler::apply_response_pipeline(&self.engine, plan, &mut out, sec)
            .map_err(|err| {
                error_body(err.status_code(), err.error_type(), &err.formatted_reason())
            })?;
        out.took = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
        Ok((out, groups))
    }

    /// Opens a point in time over indices that no single node holds. `None` when one does.
    pub(super) async fn create_pit_across(
        &self,
        ctx: &HttpRequestContext,
        expr: Option<&str>,
    ) -> Option<Response<FullBytesBody>> {
        let base = node_request(ctx, Self::call_timeout(Instant::now() + READ_WAIT));
        let query = ctx.uri.query().unwrap_or("");
        self.create_pit_across_with_base(&base, expr, &ctx.query.extra, query)
            .await
    }

    async fn create_pit_across_with_base(
        &self,
        base: &NodeHttpRequest,
        expr: Option<&str>,
        params: &BTreeMap<String, String>,
        query: &str,
    ) -> Option<Response<FullBytesBody>> {
        if !self.core.has_cluster() {
            return None;
        }
        let (_, preference) =
            match parse_preference_checked(params.get("preference").map(String::as_str)) {
                Ok(parsed) => parsed,
                Err(err) => return Some(error_response(&err)),
            };
        let local_fresh = crate::cluster::write_gate::local_fresh_for(
            &self.core,
            &preference,
            Instant::now() + READ_WAIT,
        )
        .await;
        let manager = self.core.leader_id();
        let rotate = self.rotate.fetch_add(1, Ordering::Relaxed);
        let (parts, missing_whole, missing_units, order, shard_bases, has_filters) = {
            let state = self.core.state();
            let copies = copies_of(&state, expr);
            if copies.is_empty() {
                return None;
            }
            if preference == SearchPreference::OnlyLocal && !local_fresh {
                let (status, value) = error_body(
                    503,
                    "no_shard_available_action_exception",
                    "no local shard available: node has not caught up or its raft lease has expired",
                );
                return Some(json_response(status, &value));
            }
            let has_split = any_split(&state, &copies);
            let check_copies = if has_split {
                copies_for_all_units(&state, &copies)
            } else {
                copies.clone()
            };
            if preference == SearchPreference::Default
                && read_node(
                    self.me(),
                    &check_copies,
                    &state.data_order,
                    0,
                    |n| is_present(&state, n),
                    &[],
                )
                .is_some()
            {
                return None;
            }
            let order: Vec<String> = copies.iter().map(|c| c.name.clone()).collect();
            let mut resolved = match self.engine.resolve_search_targets(expr, true, true) {
                Ok(r) => r,
                Err(_) => return None,
            };
            if let Err(err) = self
                .engine
                .restrict_search_routing(&mut resolved, expr, params)
            {
                let (status, value) =
                    error_body(err.status_code(), err.error_type(), &err.to_string());
                return Some(json_response(status, &value));
            }
            let (parts, missing_whole, missing_units) = if has_split
                || preference != SearchPreference::Default
            {
                let (unit_targets, _) = unit_targets_for(&state, &order, &resolved.index_shards);
                let match_node = selector_predicate(&state, self.me(), manager.as_ref());
                let (unit_parts, missing) = assign_unit_parts(
                    &unit_targets,
                    &resolved.index_filters,
                    self.me(),
                    &state.data_order,
                    rotate,
                    &preference,
                    |n| {
                        if n == self.me() && preference != SearchPreference::Default {
                            local_fresh
                        } else {
                            self.asks(&state, n)
                        }
                    },
                    &match_node,
                );
                if let SearchPreference::OnlyNodes(selectors) = &preference
                    && !missing.is_empty()
                {
                    let (status, value) = error_body(
                        400,
                        "illegal_argument_exception",
                        &only_nodes_error(selectors, &missing[0].0, missing[0].1),
                    );
                    return Some(json_response(status, &value));
                }
                let mut whole = Vec::new();
                let mut split_missing = Vec::new();
                for (name, shard) in missing {
                    if state.index_by_name(&name).is_some_and(|m| m.is_split()) {
                        split_missing.push((name, shard));
                    } else {
                        whole.push(name);
                    }
                }
                (
                    unit_parts.into_iter().map(Part::from_unit_part).collect(),
                    whole,
                    split_missing,
                )
            } else {
                let (parts, missing) = assign_parts(
                    &copies,
                    &resolved.index_filters,
                    self.me(),
                    &state.data_order,
                    |n| self.asks(&state, n),
                );
                (parts, missing, Vec::new())
            };
            if parts.is_empty() && (!missing_whole.is_empty() || !missing_units.is_empty()) {
                let (status, value) = error_body(
                    503,
                    "no_shard_available_action_exception",
                    "no node holds an in-sync copy",
                );
                return Some(json_response(status, &value));
            }
            let has_filters = !resolved.index_filters.is_empty();
            let old_peer = has_filters
                && parts.iter().any(|part| {
                    &part.node != self.me()
                        && !part.filters().is_empty()
                        && !speaks_steps(&state, &part.node)
                });
            if let Err((status, value)) = pit_filters_allowed(old_peer) {
                return Some(json_response(status, &value));
            }
            let shard_bases = compute_shard_bases(&state, &order, true);
            (
                parts,
                missing_whole,
                missing_units,
                order,
                shard_bases,
                has_filters,
            )
        };
        let allow_partial = params
            .get("allow_partial_pit_creation")
            .is_none_or(|v| v != "false");
        let mut requests = Vec::with_capacity(parts.len());
        for part in &parts {
            let names: Vec<String> = part.indices.iter().map(|n| percent_encode(n)).collect();
            let mut request = base.clone();
            request.path = if query.is_empty() {
                format!("/{}/_search/point_in_time", names.join(","))
            } else {
                format!("/{}/_search/point_in_time?{query}", names.join(","))
            };
            request.headers.retain(|(k, _)| {
                !k.eq_ignore_ascii_case(UNITS_HEADER) && !k.eq_ignore_ascii_case(FILTERS_HEADER)
            });
            if has_filters {
                let encoded = match encode_index_filters(part.filters()) {
                    Ok(v) => v,
                    Err(err) => {
                        let (status, value) =
                            error_body(err.status_code(), err.error_type(), &err.to_string());
                        return Some(json_response(status, &value));
                    }
                };
                request.headers.push((FILTERS_HEADER.to_owned(), encoded));
            }
            if !part.units.is_empty()
                && let Ok(encoded) = serde_json::to_string(&part.units)
            {
                request.headers.push((UNITS_HEADER.to_owned(), encoded));
            }
            requests.push((part.node.clone(), request));
        }
        let results = call_all(&self.core, requests).await;
        let mut cursor = CrossId {
            o: order,
            l: missing_whole,
            lu: missing_units,
            sb: shard_bases,
            ..CrossId::default()
        };
        let mut successful = 0;
        let mut created = u64::MAX;
        let mut refused = None;
        let mut error = None;
        for (part, result) in parts.into_iter().zip(results) {
            let reply: Option<Value> = match result {
                Ok(answer) if answer.status == 200 => serde_json::from_slice(&answer.body).ok(),
                Ok(answer) => {
                    if answer.status < 500 && answer.status != 429 {
                        refused.get_or_insert(answer);
                    } else {
                        error.get_or_insert(answer);
                    }
                    None
                }
                Err(_) => None,
            };
            let context = reply.as_ref().and_then(|reply| {
                let id = reply["pit_id"].as_str()?;
                Some(split(id).map_or(id, |(_, rest)| rest).to_owned())
            });
            match (context, reply) {
                (Some(context), Some(reply)) => {
                    let shards = reply["_shards"]["total"].as_u64().unwrap_or(0);
                    successful += reply["_shards"]["successful"].as_u64().unwrap_or(0);
                    created = created.min(reply["creation_time"].as_u64().unwrap_or(u64::MAX));
                    cursor.p.push(NodeContext {
                        n: part.node.as_str().to_owned(),
                        c: context,
                        i: part.indices,
                        s: shards,
                        u: part.units,
                    });
                }
                _ => {
                    if part.units.is_empty() {
                        cursor.l.extend(part.indices);
                    } else {
                        for name in part.indices {
                            match part.units.get(&name) {
                                Some(list) => {
                                    for &shard in list {
                                        cursor.lu.push((name.clone(), shard));
                                    }
                                }
                                None => cursor.l.push(name),
                            }
                        }
                    }
                }
            }
        }
        let partial = !cursor.l.is_empty() || !cursor.lu.is_empty();
        if refused.is_some() || cursor.p.is_empty() || partial && !allow_partial {
            let held = contexts_of(&cursor);
            self.close_on_nodes(base, PIT_PATH, "pit_id", held).await;
            return Some(match refused.or(error) {
                Some(answer) => to_response(answer, None),
                None => {
                    let (status, value) = error_body(
                        503,
                        "search_phase_execution_exception",
                        "Partial shards failure",
                    );
                    json_response(status, &value)
                }
            });
        }
        let failed = (cursor.l.len() + cursor.lu.len()) as u64;
        let total = cursor.p.iter().map(|p| p.s).sum::<u64>() + failed;
        Some(json_response(
            200,
            &json!({
                "pit_id": cursor.encode(),
                "_shards": {"total": total, "successful": successful, "skipped": 0,
                    "failed": failed},
                "creation_time": created,
            }),
        ))
    }

    /// A search with a point in time over several nodes or clusters. `None` for any other search.
    pub(super) async fn pit_search(
        &self,
        ctx: &HttpRequestContext,
        expr: Option<&str>,
    ) -> Option<Response<FullBytesBody>> {
        self.pit_search_inner(ctx, expr, true).await
    }

    async fn pit_search_inner(
        &self,
        ctx: &HttpRequestContext,
        expr: Option<&str>,
        may_forward: bool,
    ) -> Option<Response<FullBytesBody>> {
        if !ctx.body.windows(5).any(|w| w == b"\"pit\"") {
            return None;
        }
        let mut body: Value = serde_json::from_slice(&ctx.body).ok()?;
        let id = body["pit"]["id"]
            .as_str()
            .filter(|id| is_cross(id))?
            .to_owned();
        if ctx.query.extra.contains_key("preference") {
            return Some(error_response(&QuorixError::ActionRequestValidation {
                reason: "Validation Failed: 1: [preference] cannot be used with point in time;"
                    .to_owned(),
            }));
        }
        let Some(cursor) = self.decode_id(&id) else {
            return if expr.is_some() {
                None
            } else {
                Some(missing_context(&id))
            };
        };
        let base = node_request(ctx, Self::call_timeout(Instant::now() + READ_WAIT));
        if cursor.has_remote() {
            let owner = may_forward
                .then_some(cursor.cn.as_deref())
                .flatten()
                .and_then(|name| NodeId::new(name).ok())
                .filter(|node| node != self.me() && is_present(&self.core.state(), node));
            if let Some(node) = owner {
                let fwd = with_remote_pit_owner_header(base);
                return Some(match call_node_http(&self.core, &node, fwd).await {
                    Ok(answer) => to_response(answer, None),
                    Err(err) => error_response(&crate::cluster::wire::call_error(&err)),
                });
            }
            let runner = Arc::new(ForwardingHandler {
                inner: Arc::clone(&self.inner),
                core: Arc::clone(&self.core),
                engine: Arc::clone(&self.engine),
                rotate: std::sync::atomic::AtomicUsize::new(0),
                ids: quorix_index::FlakeIdGenerator::system(),
            });
            let base_fn = base.clone();
            let sec_fn = ctx.security_context.clone();
            let result = quorix_http::remote_clusters::execute_pit_search_with_local(
                &self.engine,
                &id,
                &cursor,
                expr,
                &ctx.body,
                &ctx.query.extra,
                &ctx.security_context,
                None,
                move |fwd_body, fwd_params| {
                    let runner = Arc::clone(&runner);
                    let base = base_fn.clone();
                    let sec = sec_fn.clone();
                    async move {
                        runner
                            .run_local_pit_page(&base, fwd_body, fwd_params, Some(&sec))
                            .await
                    }
                },
            )
            .await;
            return Some(match result {
                Ok(bytes) => raw_json_response(200, bytes),
                Err(err) => error_response(&err),
            });
        }
        // With indices in the path the request is wrong, which the engine says.
        if expr.is_some() {
            return None;
        }
        Some(
            match self
                .pit_page_with_base(
                    &base,
                    &id,
                    &cursor,
                    &mut body,
                    &ctx.query.extra,
                    true,
                    Some(&ctx.security_context),
                )
                .await
            {
                Ok(rendered) => raw_json_response(200, rendered.response()),
                Err(error) => failed(error),
            },
        )
    }

    /// Runs a cross-node point-in-time search using `base` for node calls and caller auth.
    pub(super) async fn pit_page_for_msearch(
        &self,
        base: &NodeHttpRequest,
        id: &str,
        body: &mut Value,
        params: &BTreeMap<String, String>,
        sec: Option<&quorix_common::SecurityContext>,
    ) -> Result<Rendered, Failed> {
        let Some(cursor) = self.decode_id(id) else {
            return Err(error_body(
                404,
                "search_context_missing_exception",
                &format!("No search context found for id [{id}]"),
            ));
        };
        if params.contains_key("preference") {
            return Err(error_body(
                400,
                "action_request_validation_exception",
                "Validation Failed: 1: [preference] cannot be used with point in time;",
            ));
        }
        self.pit_page_with_base(base, id, &cursor, body, params, true, sec)
            .await
    }

    /// Runs a cross-cluster point-in-time search inside `_msearch` if `id` names remote contexts.
    pub(super) async fn pit_page_remote_for_msearch(
        &self,
        base: &NodeHttpRequest,
        id: &str,
        body: &Value,
        params: &BTreeMap<String, String>,
        sec: &quorix_common::SecurityContext,
    ) -> Option<quorix_common::QuorixResult<Vec<u8>>> {
        let cursor = self.decode_id(id).filter(CrossId::has_remote)?;
        let owner = cursor
            .cn
            .as_deref()
            .and_then(|name| NodeId::new(name).ok())
            .filter(|node| node != self.me() && is_present(&self.core.state(), node));
        if let Some(node) = owner {
            let query = params
                .iter()
                .map(|(k, v)| format!("{}={}", percent_encode(k), percent_encode(v)))
                .collect::<Vec<_>>()
                .join("&");
            let mut req = base.clone();
            req.method = "POST".to_owned();
            req.path = if query.is_empty() {
                "/_search".to_owned()
            } else {
                format!("/_search?{query}")
            };
            req.headers.retain(|(name, _)| {
                !["content-type", "content-length", "content-encoding"]
                    .iter()
                    .any(|dropped| name.eq_ignore_ascii_case(dropped))
            });
            req.headers
                .push(("content-type".to_owned(), "application/json".to_owned()));
            req.body = serde_json::to_vec(body).unwrap_or_default().into();
            let fwd = with_remote_pit_owner_header(req);
            return Some(match call_node_http(&self.core, &node, fwd).await {
                Ok(answer) if (200..300).contains(&answer.status) => {
                    match serde_json::from_slice::<Value>(&answer.body) {
                        Ok(mut val) => {
                            if let Some(obj) = val.as_object_mut() {
                                obj.insert("status".to_owned(), json!(200));
                            }
                            serde_json::to_vec(&val).map_err(|err| QuorixError::Internal {
                                reason: format!("failed to serialize msearch pit response: {err}"),
                                caused_by: None,
                            })
                        }
                        Err(_) => Ok(answer.body.to_vec()),
                    }
                }
                Ok(answer) => {
                    let val: Value = serde_json::from_slice(&answer.body).unwrap_or_default();
                    Err(failed_value_to_error(
                        answer.status,
                        &val,
                        "msearch pit search failed",
                    ))
                }
                Err(err) => Err(crate::cluster::wire::call_error(&err)),
            });
        }
        let runner = Arc::new(ForwardingHandler {
            inner: Arc::clone(&self.inner),
            core: Arc::clone(&self.core),
            engine: Arc::clone(&self.engine),
            rotate: std::sync::atomic::AtomicUsize::new(0),
            ids: quorix_index::FlakeIdGenerator::system(),
        });
        let base_fn = base.clone();
        let sec_fn = sec.clone();
        let raw = serde_json::to_vec(body).unwrap_or_default();
        Some(
            quorix_http::remote_clusters::execute_pit_search_with_local(
                &self.engine,
                id,
                &cursor,
                None,
                &raw,
                params,
                sec,
                Some(200),
                move |fwd_body, fwd_params| {
                    let runner = Arc::clone(&runner);
                    let base = base_fn.clone();
                    let sec = sec_fn.clone();
                    async move {
                        runner
                            .run_local_pit_page(&base, fwd_body, fwd_params, Some(&sec))
                            .await
                    }
                },
            )
            .await,
        )
    }

    #[allow(clippy::too_many_arguments)]
    async fn pit_page_with_base(
        &self,
        base: &NodeHttpRequest,
        id: &str,
        cursor: &CrossId,
        body: &mut Value,
        params: &BTreeMap<String, String>,
        allow_expand: bool,
        sec: Option<&quorix_common::SecurityContext>,
    ) -> Result<Rendered, Failed> {
        let started = Instant::now();
        let refused = |reason: &str| error_body(400, "illegal_argument_exception", reason);
        let pit = body["pit"].clone();
        if let Some(map) = body.as_object_mut() {
            map.remove("pit");
        }
        let bytes = serde_json::to_vec(body).unwrap_or_default();
        let plan = plan(&self.engine, None, &cursor.o, &bytes, params)
            .filter(|plan| allow_expand || plan.inner.is_empty())
            .ok_or_else(|| {
                refused(
                    "this search with a point in time cannot be used over indices that live on \
                     different nodes",
                )
            })?;
        if let Some(error) = &plan.refusal {
            return Err(error.clone());
        }
        let deadline = step_deadline(started, plan.timeout);
        let mut base = base.clone();
        base.timeout = Self::call_timeout(deadline);
        let raw_bytes = plan.step_body.as_deref().unwrap_or(&bytes);
        let resolved_bytes = self
            .resolve_doc_refs(&base, &cursor.o, raw_bytes, deadline, sec)
            .await?;
        let step_body: Value = match &resolved_bytes {
            Some(updated) => serde_json::from_slice(updated).unwrap_or_else(|_| body.clone()),
            None => match &plan.step_body {
                Some(updated) => serde_json::from_slice(updated).unwrap_or_else(|_| body.clone()),
                None => body.clone(),
            },
        };
        let search = Search {
            expr: None,
            params: params.clone(),
            body: Vec::new(),
        };
        let mut parts = Vec::new();
        let mut pit_by_node: BTreeMap<String, String> = BTreeMap::new();
        let slice_shards = if !cursor.sl.is_empty() {
            cursor.sl.clone()
        } else if step_body.get("slice").is_some() {
            let state = self.core.state();
            let mut held_shards: BTreeMap<String, BTreeSet<u32>> = BTreeMap::new();
            for ctx in &cursor.p {
                for (name, list) in &ctx.u {
                    held_shards
                        .entry(name.clone())
                        .or_default()
                        .extend(list.iter().copied());
                }
            }
            compute_slice_shards(&state, &cursor.o, &held_shards, true)
        } else {
            BTreeMap::new()
        };
        let shard_bases = if !cursor.sb.is_empty() {
            cursor.sb.clone()
        } else {
            let state = self.core.state();
            compute_shard_bases(&state, &cursor.o, true)
        };
        {
            let state = self.core.state();
            for context in &cursor.p {
                let node = NodeId::new(&context.n)
                    .map_err(|_| error_body(404, "search_context_missing_exception", id))?;
                if !self.asks(&state, &node) {
                    continue;
                }
                pit_by_node.insert(context.n.clone(), context.c.clone());
                parts.push(Part::new(
                    node,
                    context.i.clone(),
                    context.u.clone(),
                    &BTreeMap::new(),
                ));
            }
        }
        let mut missing_units: Vec<(String, u32)> =
            cursor.l.iter().map(|n| (n.clone(), 0)).collect();
        missing_units.extend(cursor.lu.iter().cloned());
        let empty_filters = BTreeMap::new();
        let (active_parts, dfs_lost, dfs_missing, global_stats) = if plan.dfs {
            let body_text = step_body.to_string();
            let empty_shards = BTreeMap::new();
            self.dfs_steps(
                &base,
                &search,
                &plan,
                &body_text,
                &cursor.o,
                &[],
                &empty_shards,
                &empty_filters,
                parts,
                missing_units,
                Some((&pit, &pit_by_node)),
                deadline,
            )
            .await?
        } else {
            (parts, Vec::new(), missing_units, None)
        };
        let (req_total, own_totals) = {
            let state = self.core.state();
            let live: u64 = cursor
                .p
                .iter()
                .map(|c| u64::from(shard_count_of(&state, &c.i, &c.u)))
                .sum();
            let lost_whole = u64::from(shard_count_of(&state, &cursor.l, &BTreeMap::new()));
            let lost_units = cursor.lu.len() as u64;
            let total = u32::try_from(live.saturating_add(lost_whole).saturating_add(lost_units))
                .unwrap_or(u32::MAX);
            let own: Vec<u32> = active_parts
                .iter()
                .map(|part| shard_count_of(&state, &part.indices, &part.units))
                .collect();
            (total, own)
        };
        let mut requests = Vec::new();
        for (part, own_total) in active_parts.iter().zip(own_totals) {
            let Some(pit_id) = pit_by_node.get(part.node.as_str()) else {
                continue;
            };
            let mut own = step_body.clone();
            own["pit"] = pit.clone();
            own["pit"]["id"] = json!(pit_id);
            let step = QueryStep {
                body: own.to_string(),
                indices: part.indices.clone(),
                several: cursor.o.len() > 1,
                named_scores: plan.named_scores,
                now: plan.now,
                global_stats: global_stats.clone(),
                hybrid_fetch_depth: plan.hybrid.as_ref().map(|h| h.fetch_depth),
                units: part.units.clone(),
                shard_bases: shard_bases.clone(),
                slice_shards: slice_shards.clone(),
                total_shards: (req_total != own_total).then_some(req_total),
                index_filters: None,
            };
            let request = step_request(
                &base,
                &search,
                self.me(),
                "query",
                serde_json::to_vec(&step).unwrap_or_default(),
                Self::call_timeout(deadline),
            );
            requests.push((part.node.clone(), request));
        }
        let (answered, _, refusal) = self.gather(active_parts, requests).await;
        if let Some((status, value)) = refusal
            && status != 404
        {
            self.release(&base, &search, &answered, deadline).await;
            return Err((status, value));
        }
        // A node has one context in the id of a point in time.
        let mut lost: Vec<Lost> = cursor
            .p
            .iter()
            .filter(|context| {
                !answered.iter().any(|a| a.part.node.as_str() == context.n)
                    && !dfs_lost.iter().any(|l| l.part.node.as_str() == context.n)
            })
            .filter_map(lost_context)
            .collect();
        lost.extend(dfs_lost);
        let queried = Queried {
            answered,
            lost,
            missing: dfs_missing,
        };
        let mut out = self
            .counted(&base, &search, &plan, &queried, 404, deadline)
            .await?;
        out.pit_id = Some(id.to_owned());
        let (mut out, groups) = self
            .fetched_with_groups(
                &base,
                &search,
                &plan,
                &cursor.o,
                queried.answered,
                out,
                started,
                sec,
            )
            .await?;
        if !plan.inner.is_empty() {
            let group_params: BTreeMap<String, String> = params
                .iter()
                .filter(|(key, _)| {
                    matches!(
                        key.as_str(),
                        "ignore_unavailable"
                            | "allow_no_indices"
                            | "expand_wildcards"
                            | "routing"
                            | "preference"
                            | "allow_partial_search_results"
                    )
                })
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect();
            for (hit, value) in out.hits.iter_mut().zip(&groups) {
                let mut members = Vec::with_capacity(plan.inner.len());
                for inner in &plan.inner {
                    let inner_bytes = plan.inner_body(inner, value);
                    let mut inner_body: Value =
                        serde_json::from_slice(&inner_bytes).unwrap_or_else(|_| json!({}));
                    inner_body["pit"] = pit.clone();
                    let found = Box::pin(self.pit_page_with_base(
                        &base,
                        id,
                        cursor,
                        &mut inner_body,
                        &group_params,
                        false,
                        sec,
                    ))
                    .await?;
                    members.push(format!(
                        "{}:{{\"hits\":{}}}",
                        json!(inner.name),
                        String::from_utf8_lossy(&found.hits_object())
                    ));
                }
                super::steps::merge_collapse_inner_hits(hit, &members)?;
            }
            out.took = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
        }
        Ok(out)
    }

    /// Frees the contexts that the ids name, on every node that has one. A node that is gone
    /// has nothing left to free.
    async fn close(
        &self,
        ctx: &HttpRequestContext,
        kind: IdKind,
        ids: &[String],
        every: bool,
    ) -> Response<FullBytesBody> {
        let base = node_request(ctx, Self::call_timeout(Instant::now() + READ_WAIT));
        self.close_with_base(&base, kind, ids, every).await
    }

    async fn close_with_base(
        &self,
        base: &NodeHttpRequest,
        kind: IdKind,
        ids: &[String],
        every: bool,
    ) -> Response<FullBytesBody> {
        let (path, key) = match kind {
            IdKind::Pit => (PIT_PATH, "pit_id"),
            _ => (SCROLL_PATH, "scroll_id"),
        };
        // The ids of each node, with the id of the client that each one belongs to.
        let mut by_node: BTreeMap<NodeId, Vec<(String, String)>> = BTreeMap::new();
        let mut requests = Vec::new();
        {
            let state = self.core.state();
            if every {
                for node in state.nodes.keys().filter(|n| self.asks(&state, n)) {
                    let mut request = base.clone();
                    request.path = format!("{path}/_all");
                    request.body = Vec::new().into();
                    requests.push((node.clone(), request));
                }
            } else {
                for id in ids {
                    let held: Vec<(String, String)> = match self.decode_id(id) {
                        Some(cursor) if is_cross(id) => {
                            cursor.p.into_iter().map(|p| (p.n, p.c)).collect()
                        }
                        // A damaged id names nothing to free.
                        _ if is_cross(id) => Vec::new(),
                        _ => match split(id) {
                            Some((node, rest)) => vec![(node.to_owned(), rest.to_owned())],
                            None => vec![(self.me().as_str().to_owned(), id.clone())],
                        },
                    };
                    for (node, context) in held {
                        if let Ok(node) = NodeId::new(&node)
                            && (node == *self.me() || is_present(&state, &node))
                        {
                            by_node.entry(node).or_default().push((context, id.clone()));
                        }
                    }
                }
                for (node, held) in &by_node {
                    let contexts: Vec<&str> = held.iter().map(|(c, _)| c.as_str()).collect();
                    requests.push((node.clone(), delete_request(base, path, key, &contexts)));
                }
            }
        }
        let nodes: Vec<NodeId> = requests.iter().map(|(node, _)| node.clone()).collect();
        let results = call_all(&self.core, requests).await;
        let mut answers: Vec<(NodeId, Value)> = Vec::new();
        let mut missing = false;
        for (node, result) in nodes.into_iter().zip(results) {
            let Ok(answer) = result else {
                continue;
            };
            // 404 says that there was nothing to free.
            if answer.status != 200 && answer.status != 404 {
                return to_response(answer, None);
            }
            missing |= answer.status == 404;
            answers.push((
                node,
                serde_json::from_slice(&answer.body).unwrap_or_default(),
            ));
        }
        match kind {
            IdKind::Pit => {
                let entries = answers
                    .iter()
                    .flat_map(|(node, answer)| {
                        let held = by_node.get(node);
                        answer["pits"]
                            .as_array()
                            .into_iter()
                            .flatten()
                            .map(move |p| {
                                let context = p["pit_id"].as_str().unwrap_or_default();
                                let client = held
                                    .and_then(|h| h.iter().find(|(c, _)| c == context))
                                    .map_or(context, |(_, id)| id.as_str());
                                (client, p["successful"].as_bool().unwrap_or(false))
                            })
                    })
                    // Contexts that are gone need no closing.
                    .fold(
                        ids.iter()
                            .filter(|_| !every)
                            .map(|id| (id.as_str(), true))
                            .collect::<Vec<(&str, bool)>>(),
                        |mut all, (id, ok)| {
                            match all.iter_mut().find(|(have, _)| *have == id) {
                                Some(entry) => entry.1 &= ok,
                                None => all.push((id, ok)),
                            }
                            all
                        },
                    );
                let pits: Vec<Value> = entries
                    .into_iter()
                    .map(|(id, ok)| json!({"pit_id": id, "successful": ok}))
                    .collect();
                json_response(200, &json!({ "pits": pits }))
            }
            _ => {
                let freed: u64 = answers
                    .iter()
                    .filter_map(|(_, a)| a["num_freed"].as_u64())
                    .sum();
                let succeeded = answers
                    .iter()
                    .all(|(_, a)| a["succeeded"].as_bool().unwrap_or(false));
                let status = if freed == 0 && missing { 404 } else { 200 };
                json_response(status, &json!({"succeeded": succeeded, "num_freed": freed}))
            }
        }
    }

    /// Frees contexts that nobody will read, by node. A node that does not hear it frees them
    /// when their time is over.
    pub(super) async fn close_on_nodes(
        &self,
        base: &NodeHttpRequest,
        path: &str,
        key: &str,
        held: Vec<(NodeId, String)>,
    ) {
        let requests = held
            .iter()
            .map(|(node, context)| {
                let request = delete_request(base, path, key, &[context.as_str()]);
                (node.clone(), request)
            })
            .collect();
        drop(call_all(&self.core, requests).await);
    }
}

fn delete_request(
    base: &NodeHttpRequest,
    path: &str,
    key: &str,
    contexts: &[&str],
) -> NodeHttpRequest {
    let mut request = base.clone();
    "DELETE".clone_into(&mut request.method);
    path.clone_into(&mut request.path);
    request.headers.retain(|(name, _)| {
        !["content-type", "content-length", "content-encoding"]
            .iter()
            .any(|dropped| name.eq_ignore_ascii_case(dropped))
    });
    request
        .headers
        .push(("content-type".to_owned(), "application/json".to_owned()));
    let mut body = Map::new();
    body.insert(key.to_owned(), json!(contexts));
    request.body = Value::Object(body).to_string().into_bytes().into();
    request
}

fn contexts_of(cursor: &CrossId) -> Vec<(NodeId, String)> {
    cursor
        .p
        .iter()
        .filter_map(|p| Some((NodeId::new(&p.n).ok()?, p.c.clone())))
        .collect()
}

/// Refuses a point-in-time part carrying alias filters when its target node runs an older version.
fn pit_filters_allowed(filtered_on_older_peer: bool) -> Result<(), Failed> {
    if filtered_on_older_peer {
        Err(error_body(
            400,
            "illegal_argument_exception",
            "a filtered alias cannot be used over indices on nodes running an older version",
        ))
    } else {
        Ok(())
    }
}

/// Computes the deadline of a cross-node point-in-time search, matching step search grace rules.
fn step_deadline(started: Instant, requested: Option<Duration>) -> Instant {
    started
        + requested.map_or(READ_WAIT, |limit| {
            limit.saturating_add(Duration::from_secs(1)).min(READ_WAIT)
        })
}

/// The failed shards of a context that did not answer.
fn lost_context(context: &NodeContext) -> Option<Lost> {
    Some(Lost {
        part: Part::new(
            NodeId::new(&context.n).ok()?,
            context.i.clone(),
            context.u.clone(),
            &BTreeMap::new(),
        ),
        kind: "search_context_missing_exception".to_owned(),
        reason: format!("No search context found for id [{}]", context.c),
        shards: context.s,
        no_local_units: Vec::new(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_id_over_nodes_reads_back_and_other_ids_do_not() {
        let id = CrossId {
            p: vec![NodeContext {
                n: "node-1".to_owned(),
                c: "AQE_-9".to_owned(),
                i: vec!["logs".to_owned(), "\u{e9}t\u{e9}".to_owned()],
                s: 3,
                u: BTreeMap::new(),
            }],
            o: vec!["logs".to_owned()],
            l: vec!["gone".to_owned()],
            u: 2,
            ..CrossId::default()
        };
        let text = id.encode();
        assert!(is_cross(&text));
        assert_eq!(CrossId::decode(&text, 1), Some(id));
        // Ids of one node, as earlier versions wrote them.
        for other in ["AQFTAAAAAAAAAAB", "m.x~AQFTAAAA", "n1~AQFTAAAA"] {
            assert!(!is_cross(other), "{other}");
        }
        for damaged in ["m.", "m.A", "m.!!!!", "m.AAAA", &text[..text.len() - 3]] {
            assert_eq!(CrossId::decode(damaged, 1), None, "{damaged}");
        }
    }

    #[test]
    fn an_id_written_by_hand_cannot_ask_for_more_than_the_cluster_holds() {
        let context = |node: &str, shards| NodeContext {
            n: node.to_owned(),
            c: "c".to_owned(),
            i: Vec::new(),
            s: shards,
            u: BTreeMap::new(),
        };
        let id = |p, u| {
            CrossId {
                p,
                u,
                ..CrossId::default()
            }
            .encode()
        };
        let two = vec![context("a", 1), context("b", 1)];
        assert!(CrossId::decode(&id(two.clone(), 0), 2).is_some());
        for refused in [
            id(two.clone(), u64::MAX),
            id(vec![context("a", u64::MAX)], 0),
            id(vec![context("a", 1), context("a", 1)], 0),
            id(vec![context("a", 1), context("b", 1), context("c", 1)], 0),
        ] {
            assert_eq!(CrossId::decode(&refused, 2), None, "{refused}");
        }
    }

    #[test]
    fn pit_across_nodes_refuses_filtered_aliases_only_on_older_peers() {
        assert_eq!(pit_filters_allowed(false), Ok(()));
        let (status, body) = pit_filters_allowed(true).expect_err("older peer refused");
        assert_eq!(status, 400);
        assert_eq!(body["error"]["type"], "illegal_argument_exception");
    }

    #[test]
    fn pit_page_deadline_honors_plan_timeout_up_to_read_wait() {
        let started = Instant::now();
        assert_eq!(
            step_deadline(started, None).duration_since(started),
            READ_WAIT
        );
        assert_eq!(
            step_deadline(started, Some(Duration::from_secs(5))).duration_since(started),
            Duration::from_secs(6)
        );
        assert_eq!(
            step_deadline(started, Some(Duration::from_secs(600))).duration_since(started),
            READ_WAIT
        );
        assert_eq!(
            step_deadline(started, Some(Duration::MAX)).duration_since(started),
            READ_WAIT
        );
    }

    #[test]
    fn cross_id_preserves_three_split_units_and_shard_bases() {
        let id = CrossId {
            p: vec![
                NodeContext {
                    n: "n1".to_owned(),
                    c: "c1".to_owned(),
                    i: vec!["events".to_owned()],
                    s: 1,
                    u: BTreeMap::from([("events".to_owned(), vec![0])]),
                },
                NodeContext {
                    n: "n2".to_owned(),
                    c: "c2".to_owned(),
                    i: vec!["events".to_owned()],
                    s: 1,
                    u: BTreeMap::from([("events".to_owned(), vec![1])]),
                },
                NodeContext {
                    n: "n3".to_owned(),
                    c: "c3".to_owned(),
                    i: vec!["events".to_owned()],
                    s: 1,
                    u: BTreeMap::from([("events".to_owned(), vec![2])]),
                },
            ],
            o: vec!["events".to_owned()],
            l: Vec::new(),
            lu: Vec::new(),
            u: 0,
            sb: BTreeMap::from([("events".to_owned(), 0)]),
            sl: BTreeMap::from([("events".to_owned(), vec![0, 1, 2])]),
            b: String::new(),
            q: BTreeMap::new(),
            ..CrossId::default()
        };
        let encoded = id.encode();
        assert!(is_cross(&encoded));
        assert_eq!(CrossId::decode(&encoded, 3), Some(id));
    }

    #[test]
    fn scroll_plan_params_disables_default_search_pipeline() {
        let saved = BTreeMap::from([(
            "allow_partial_search_results".to_owned(),
            "false".to_owned(),
        )]);
        let params = scroll_plan_params(&saved);
        assert_eq!(
            params.get("search_pipeline").map(String::as_str),
            Some("_none")
        );
        assert_eq!(
            params
                .get("allow_partial_search_results")
                .map(String::as_str),
            Some("false")
        );
    }
}
