//! Scrolls and points in time over indices on different nodes. Every node keeps its own
//! context, and the id that the client gets names all of them, so that any node can read the
//! next page and a node that is gone costs only its own shards. A context answers only to the
//! user who opened it, which each node checks with the credentials of the request.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::Ordering;
use std::time::Duration;

use quorix_common::{NodeId, QuorixError};
use quorix_http::cluster_service::NodeHttpRequest;
use quorix_http::core_handler::{Plan, Rendered, plan};
use quorix_http::remote_search::{
    FILTERS_HEADER, QueryReply, QueryStep, ScrollStep, UNITS_HEADER, encode_index_filters, merge,
};
use quorix_http::{FullBytesBody, HttpRequestContext, Response, error_response};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use tokio::time::Instant;

use super::cursor_ids::{IdKind, split};
use super::http_parts::{node_request, percent_encode, to_response};
use super::placement::{
    SearchPreference, any_split, assign_unit_parts, copies_for_all_units, copies_of,
    node_matches_selectors, parse_preference, read_node, unit_targets_for,
};
use super::split::{Part, assign_parts, call_all, json_response, raw_json_response};
use super::steps::{
    Answered, Failed, Lost, Queried, Search, compute_shard_bases, compute_slice_shards, error_body,
    fill, shard_count_of, sort_answered_deterministically, speaks_steps, step_request,
};
use super::{ForwardingHandler, READ_WAIT, is_present};

const SCROLL_PATH: &str = "/_search/scroll";
const PIT_PATH: &str = "/_search/point_in_time";

/// Most shards that one number of an id may count, so that their sum cannot overflow.
const MAX_SHARDS: u64 = u32::MAX as u64;

/// Contexts that an id may name in a small cluster: nodes leave the state when they are gone,
/// and the ids made before must still be answered.
const MIN_NODE_LIMIT: usize = 64;

/// Begins an id that names contexts on several nodes. The ids of one node have no `.`.
const PREFIX: &str = "m.";

/// The context of one node.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
struct NodeContext {
    /// The node.
    n: String,
    /// The id it made.
    c: String,
    /// The indices it answers for.
    i: Vec<String>,
    /// Their shards.
    s: u64,
    /// Specific physical units held for split indices (empty for whole indices).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    u: BTreeMap<String, Vec<u32>>,
}

/// What an id over several nodes says.
#[derive(Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
struct CrossId {
    p: Vec<NodeContext>,
    /// Every index of the search, in the order that breaks ties.
    o: Vec<String>,
    /// Indices that had failed when the search started.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    l: Vec<String>,
    /// Split units `(index, shard)` that had failed when the search started.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    lu: Vec<(String, u32)>,
    /// Shards of indices none of whose primaries was allocated.
    #[serde(default)]
    u: u64,
    /// Base `_shard_doc` ordinal per index so pages share identical `_shard_doc` values.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    sb: BTreeMap<String, u32>,
    /// Full searched shard list per split index when `slice` is active.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    sl: BTreeMap<String, Vec<u32>>,
    /// What the merge of a scroll page needs of the body.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    b: String,
    /// What it needs of the parameters.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    q: BTreeMap<String, String>,
}

const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";

impl CrossId {
    fn encode(&self) -> String {
        let bytes = serde_json::to_vec(self).unwrap_or_default();
        let mut out = PREFIX.to_owned();
        for chunk in bytes.chunks(3) {
            let mut word = [0u8; 4];
            word[1..=chunk.len()].copy_from_slice(chunk);
            let word = u32::from_be_bytes(word);
            for at in 0..=chunk.len() {
                let six = (word >> (18 - 6 * at)) & 63;
                out.push(char::from(TABLE[six as usize]));
            }
        }
        out
    }

    /// `None` for anything that is not such an id. A client can write one by hand, so it may
    /// name each node only once, and no more than `max_nodes` of them: every entry costs a call.
    fn decode(id: &str, max_nodes: usize) -> Option<Self> {
        let text = id.strip_prefix(PREFIX)?.as_bytes();
        let mut bytes = Vec::with_capacity(text.len() / 4 * 3 + 2);
        for chunk in text.chunks(4) {
            if chunk.len() == 1 {
                return None;
            }
            let mut word = 0u32;
            for (at, &c) in chunk.iter().enumerate() {
                let six = TABLE.iter().position(|&t| t == c)?;
                word |= u32::try_from(six).ok()? << (18 - 6 * at);
            }
            bytes.extend_from_slice(&word.to_be_bytes()[1..chunk.len()]);
        }
        let cursor: Self = serde_json::from_slice(&bytes).ok()?;
        let mut named = std::collections::BTreeSet::new();
        let sound = cursor.p.len() <= max_nodes
            && cursor.u <= MAX_SHARDS
            && cursor
                .p
                .iter()
                .all(|p| p.s <= MAX_SHARDS && named.insert(p.n.as_str()));
        sound.then_some(cursor)
    }
}

/// Whether `id` claims to name contexts on several nodes. A node may be called `m.x`, so an id
/// with a node prefix is not one.
pub(super) fn is_cross(id: &str) -> bool {
    id.starts_with(PREFIX) && split(id).is_none()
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
    }
    .encode()
}

impl ForwardingHandler {
    fn decode_id(&self, id: &str) -> Option<CrossId> {
        CrossId::decode(id, self.core.state().nodes.len().max(MIN_NODE_LIMIT))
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
            return Some(self.close(ctx, kind, ids, every).await);
        }
        let id = ids.iter().find(|id| is_cross(id))?;
        Some(self.scroll_page(ctx, id).await)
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
        match self.scroll_page_with_base(&base, id, keep_alive).await {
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
        let mut plan = plan(&self.engine, None, &cursor.o, cursor.b.as_bytes(), &params)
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
    ) -> Result<Rendered, Failed> {
        self.fetched_with_groups(base, search, plan, order, answered, out, started)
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
    ) -> Result<(Rendered, Vec<Value>), Failed> {
        let deadline = started + READ_WAIT;
        sort_answered_deterministically(&mut answered, order);
        self.reduced(base, search, plan, order, &mut answered, &mut out, deadline)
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
        quorix_http::core_handler::apply_response_pipeline(&self.engine, plan, &mut out)
            .map_err(|err| error_body(err.status_code(), err.error_type(), &err.to_string()))?;
        fill(&mut out, plan, &merged);
        out.took = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
        Ok((out, groups))
    }

    /// Opens a point in time over indices that no single node holds. `None` when one does.
    pub(super) async fn create_pit_across(
        &self,
        ctx: &HttpRequestContext,
        expr: Option<&str>,
    ) -> Option<Response<FullBytesBody>> {
        if !self.core.has_cluster() {
            return None;
        }
        let (_, preference) =
            parse_preference(ctx.query.extra.get("preference").map(String::as_str));
        let rotate = self.rotate.fetch_add(1, Ordering::Relaxed);
        let (parts, missing_whole, missing_units, order, shard_bases, has_filters) = {
            let state = self.core.state();
            let copies = copies_of(&state, expr);
            if copies.is_empty() {
                return None;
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
            if let Err(err) =
                self.engine
                    .restrict_search_routing(&mut resolved, expr, &ctx.query.extra)
            {
                let (status, value) =
                    error_body(err.status_code(), err.error_type(), &err.to_string());
                return Some(json_response(status, &value));
            }
            let (parts, missing_whole, missing_units) = if has_split
                || preference != SearchPreference::Default
            {
                let (unit_targets, _) = unit_targets_for(&state, &order, &resolved.index_shards);
                let (unit_parts, missing) = assign_unit_parts(
                    &unit_targets,
                    &resolved.index_filters,
                    self.me(),
                    &state.data_order,
                    rotate,
                    &preference,
                    |n| self.asks(&state, n),
                    |n, sel| {
                        state
                            .node(n)
                            .is_some_and(|node| node_matches_selectors(node, sel))
                    },
                );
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
        let allow_partial = ctx
            .query
            .extra
            .get("allow_partial_pit_creation")
            .is_none_or(|v| v != "false");
        let base = node_request(ctx, Self::call_timeout(Instant::now() + READ_WAIT));
        let query = ctx.uri.query().unwrap_or("");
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
            self.close_on_nodes(&base, PIT_PATH, "pit_id", held).await;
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

    /// A search with a point in time over several nodes. `None` for any other search.
    pub(super) async fn pit_search(
        &self,
        ctx: &HttpRequestContext,
        expr: Option<&str>,
    ) -> Option<Response<FullBytesBody>> {
        // With indices in the path the request is wrong, which the engine says.
        if expr.is_some() || !ctx.body.windows(5).any(|w| w == b"\"pit\"") {
            return None;
        }
        let mut body: Value = serde_json::from_slice(&ctx.body).ok()?;
        let id = body["pit"]["id"]
            .as_str()
            .filter(|id| is_cross(id))?
            .to_owned();
        let Some(cursor) = self.decode_id(&id) else {
            return Some(missing_context(&id));
        };
        let base = node_request(ctx, Self::call_timeout(Instant::now() + READ_WAIT));
        Some(
            match self
                .pit_page_with_base(&base, &id, &cursor, &mut body, &ctx.query.extra, true)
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
    ) -> Result<Rendered, Failed> {
        let Some(cursor) = self.decode_id(id) else {
            return Err(error_body(
                404,
                "search_context_missing_exception",
                &format!("No search context found for id [{id}]"),
            ));
        };
        self.pit_page_with_base(base, id, &cursor, body, params, true)
            .await
    }

    async fn pit_page_with_base(
        &self,
        base: &NodeHttpRequest,
        id: &str,
        cursor: &CrossId,
        body: &mut Value,
        params: &BTreeMap<String, String>,
        allow_expand: bool,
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
            .resolve_doc_refs(&base, &cursor.o, raw_bytes, deadline)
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
        let (path, key) = match kind {
            IdKind::Pit => (PIT_PATH, "pit_id"),
            _ => (SCROLL_PATH, "scroll_id"),
        };
        // The ids of each node, with the id of the client that each one belongs to.
        let mut by_node: BTreeMap<NodeId, Vec<(String, String)>> = BTreeMap::new();
        let mut requests = Vec::new();
        let base = node_request(ctx, Self::call_timeout(Instant::now() + READ_WAIT));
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
                    requests.push((node.clone(), delete_request(&base, path, key, &contexts)));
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
