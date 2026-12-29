//! Cross-node backend for `_delete_by_query`, `_update_by_query`, and `_reindex`.
//!
//! Reads run as a scroll search (single-node or stepped across nodes) with
//! `allow_partial_search_results=false`, `seq_no_primary_term=true`, and `version=true`.
//! Writes go through the bulk forwarder so every action lands on its target primary with the
//! caller's credentials and optimistic concurrency (`if_seq_no` / `if_primary_term`).

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::AtomicUsize;
use std::time::Duration;

use quorix_common::{BoxFuture, NodeId, QuorixError, QuorixResult, SecurityContext};
use quorix_http::by_query::{ClusterByQuery, ClusterPage, Kind, SourceDoc};
use quorix_http::cluster_service::{NODE_USER_HEADER, NodeHttpRequest, RESIZE_COPY_HEADER};
use quorix_http::remote_search::{FILTERS_HEADER, PEER_HEADER, STEP_HEADER, UNITS_HEADER};
use quorix_http::{Bytes, FullBytesBody, HttpRequestContext, Response, error_response};
use quorix_index::FlakeIdGenerator;
use serde::Deserialize;
use serde_json::value::RawValue;
use serde_json::{Value, json};
use tokio::time::Instant;

use super::cursor_ids::{prefix, split};
use super::http_parts::{node_request, percent_encode, to_response};
use super::placement::{
    copies_for_all_units, is_split_target, read_node, started_copy_holders_for_state,
};
use super::split::call_all;
use super::steps::{Failed, Search};
use super::{ForwardingHandler, READ_WAIT, WRITE_TIMEOUT, bulk, call_node_http, is_present};

fn clean_headers(base: &NodeHttpRequest, content_type: Option<&str>) -> Vec<(String, String)> {
    let mut headers: Vec<(String, String)> = base
        .headers
        .iter()
        .filter(|(name, _)| {
            ![
                "content-type",
                "content-length",
                "content-encoding",
                "accept",
                "accept-encoding",
                STEP_HEADER,
                PEER_HEADER,
                UNITS_HEADER,
                FILTERS_HEADER,
            ]
            .iter()
            .any(|dropped| name.eq_ignore_ascii_case(dropped))
        })
        .cloned()
        .collect();
    if let Some(ct) = content_type {
        headers.push(("content-type".to_owned(), ct.to_owned()));
    }
    headers
}

fn failed_to_error((status, value): Failed) -> QuorixError {
    let err = value.get("error");
    let error_type = err
        .and_then(|e| e.get("type"))
        .and_then(Value::as_str)
        .unwrap_or("search_phase_execution_exception")
        .to_owned();
    let reason = err
        .and_then(|e| e.get("reason"))
        .and_then(Value::as_str)
        .unwrap_or("cluster by-query step failed")
        .to_owned();
    QuorixError::Typed {
        status,
        error_type,
        reason,
        caused_by: None,
    }
}

fn parse_error_bytes(status: u16, body: &[u8]) -> QuorixError {
    match serde_json::from_slice::<Value>(body) {
        Ok(value) => failed_to_error((status, value)),
        Err(_) => {
            let (error_type, reason) = super::error_of(&String::from_utf8_lossy(body));
            QuorixError::Typed {
                status,
                error_type,
                reason,
                caused_by: None,
            }
        }
    }
}

#[derive(Deserialize)]
struct RawScrollId<'a> {
    #[serde(rename = "_scroll_id")]
    scroll_id: Option<&'a str>,
}

#[derive(Deserialize)]
struct RawPage<'a> {
    #[serde(rename = "_scroll_id")]
    scroll_id: Option<&'a str>,
    #[serde(default)]
    timed_out: bool,
    #[serde(rename = "_shards", borrow)]
    shards: Option<RawShards<'a>>,
    #[serde(borrow)]
    hits: Option<RawHits<'a>>,
}

#[derive(Deserialize)]
struct RawShards<'a> {
    #[serde(default)]
    failed: u64,
    #[serde(default, borrow)]
    failures: Vec<&'a RawValue>,
}

#[derive(Deserialize)]
struct RawHits<'a> {
    total: Option<RawTotal>,
    #[serde(default, borrow)]
    hits: Vec<RawHit<'a>>,
}

#[derive(Deserialize)]
struct RawTotal {
    value: u64,
}

#[derive(Deserialize)]
struct RawHit<'a> {
    #[serde(rename = "_index")]
    index: Option<&'a str>,
    #[serde(rename = "_id")]
    id: Option<&'a str>,
    #[serde(rename = "_routing")]
    routing: Option<&'a str>,
    #[serde(rename = "_version")]
    version: Option<u64>,
    #[serde(rename = "_seq_no")]
    seq_no: Option<i64>,
    #[serde(rename = "_primary_term")]
    primary_term: Option<u64>,
    #[serde(rename = "_source", borrow)]
    source: Option<&'a RawValue>,
}

/// Keeps raw `_source` bytes intact (decimals, >u64 integers, `1.0` vs `1`, `1e400`, key order
/// and duplicate keys). Strips literal `\r`/`\n` outside JSON strings only if present so the
/// line stays valid NDJSON.
fn raw_source_bytes(raw: &RawValue) -> Vec<u8> {
    let text = raw.get();
    if !text.as_bytes().iter().any(|b| matches!(b, b'\n' | b'\r')) {
        return text.as_bytes().to_vec();
    }
    let mut out = Vec::with_capacity(text.len());
    let mut in_str = false;
    let mut esc = false;
    for &b in text.as_bytes() {
        if in_str {
            out.push(b);
            if esc {
                esc = false;
            } else if b == b'\\' {
                esc = true;
            } else if b == b'"' {
                in_str = false;
            }
            continue;
        }
        if matches!(b, b'\n' | b'\r') {
            continue;
        }
        if b == b'"' {
            in_str = true;
        }
        out.push(b);
    }
    out
}

fn prefix_scroll_id(raw: &str, node_prefix: Option<&NodeId>) -> String {
    match node_prefix {
        Some(node) if !super::cross_cursor::is_cross(raw) && split(raw).is_none() => {
            prefix(node, raw)
        }
        _ => raw.to_owned(),
    }
}

fn extract_scroll_id(bytes: &[u8], node_prefix: Option<&NodeId>) -> Option<String> {
    let page: RawScrollId<'_> = serde_json::from_slice(bytes).ok()?;
    page.scroll_id.map(|raw| prefix_scroll_id(raw, node_prefix))
}

fn parse_cluster_page(bytes: &[u8], node_prefix: Option<&NodeId>) -> QuorixResult<ClusterPage> {
    let page: RawPage<'_> = serde_json::from_slice(bytes).map_err(|_| QuorixError::Internal {
        reason: "by-query search response could not be read".to_owned(),
        caused_by: None,
    })?;
    if let Some(shards) = &page.shards
        && (shards.failed > 0 || !shards.failures.is_empty())
    {
        let reason = shards
            .failures
            .first()
            .and_then(|raw| serde_json::from_str::<Value>(raw.get()).ok())
            .and_then(|f| {
                f.get("reason")
                    .and_then(|r| r.get("reason"))
                    .and_then(Value::as_str)
                    .map(str::to_owned)
            })
            .unwrap_or_else(|| "one or more shards failed during by-query scroll".to_owned());
        return Err(QuorixError::Typed {
            status: 503,
            error_type: "search_phase_execution_exception".to_owned(),
            reason: format!("partial shard failure ({} failed): {reason}", shards.failed),
            caused_by: None,
        });
    }
    let scroll_id = page.scroll_id.map(|raw| prefix_scroll_id(raw, node_prefix));
    let hits = page.hits.ok_or_else(|| QuorixError::Internal {
        reason: "by-query search response is missing [hits]".to_owned(),
        caused_by: None,
    })?;
    let total = hits
        .total
        .ok_or_else(|| QuorixError::Internal {
            reason: "by-query search response is missing [hits.total]".to_owned(),
            caused_by: None,
        })?
        .value;
    let mut docs = Vec::with_capacity(hits.hits.len());
    for hit in hits.hits {
        let index = hit
            .index
            .filter(|s| !s.is_empty())
            .ok_or_else(|| QuorixError::Internal {
                reason: "by-query search hit is missing [_index]".to_owned(),
                caused_by: None,
            })?
            .to_owned();
        let id = hit
            .id
            .filter(|s| !s.is_empty())
            .ok_or_else(|| QuorixError::Internal {
                reason: "by-query search hit is missing [_id]".to_owned(),
                caused_by: None,
            })?
            .to_owned();
        docs.push(SourceDoc {
            index,
            id,
            source: hit.source.map(raw_source_bytes),
            routing: hit.routing.map(str::to_owned),
            version: hit.version,
            seq_no: hit.seq_no,
            primary_term: hit.primary_term,
        });
    }
    Ok(ClusterPage {
        scroll_id,
        docs,
        total,
        timed_out: page.timed_out,
    })
}

fn encode_query(params: &BTreeMap<String, String>) -> String {
    params
        .iter()
        .map(|(k, v)| format!("{}={}", percent_encode(k), percent_encode(v)))
        .collect::<Vec<_>>()
        .join("&")
}

struct NodeByQuery {
    runner: ForwardingHandler,
    base: NodeHttpRequest,
    sec: SecurityContext,
    resize_copy_target: Option<quorix_common::IndexUuid>,
}

fn resize_internal_base(base: &NodeHttpRequest) -> NodeHttpRequest {
    let headers = base
        .headers
        .iter()
        .filter(|(name, _)| {
            !name.eq_ignore_ascii_case("authorization")
                && !name.eq_ignore_ascii_case(NODE_USER_HEADER)
        })
        .cloned()
        .collect();
    NodeHttpRequest {
        method: base.method.clone(),
        path: base.path.clone(),
        headers,
        body: base.body.clone(),
        timeout: base.timeout,
        node_identity: true,
    }
}

fn choose_scroll_node(
    me: &NodeId,
    state: &quorix_common::ClusterState,
    copies: &[super::placement::IndexCopies],
    local_fresh: bool,
    present: impl Fn(&NodeId) -> bool,
) -> Option<NodeId> {
    let unit_copies = copies_for_all_units(state, copies);
    let excluded: &[NodeId] = if local_fresh {
        &[]
    } else {
        std::slice::from_ref(me)
    };
    read_node(me, &unit_copies, &state.data_order, 0, present, excluded)
}

impl NodeByQuery {
    fn local_fresh(&self) -> bool {
        let lease = Duration::from_millis(
            self.runner
                .core
                .settings
                .raft_timing
                .election_timeout_max_ms,
        );
        self.runner.core.is_caught_up()
            && crate::cluster::write_gate::check_lease(&self.runner.core, lease).is_ok()
    }
}

impl ClusterByQuery for NodeByQuery {
    fn can_write_local(&self, indices: &[&str]) -> bool {
        if self.resize_copy_target.is_some() || indices.is_empty() {
            return false;
        }
        let me = self.runner.me();
        let state = self.runner.core.state();
        let present = |n: &NodeId| is_present(&state, n);
        for &name in indices {
            let Some(Ok(concrete)) = super::placement::write_index_ref(&state, name) else {
                return false;
            };
            let Some(meta) = state.index_by_name(concrete) else {
                return false;
            };
            if meta.is_split() {
                let all_local = meta.unit_allocations().all(|(unit, _)| {
                    matches!(
                        super::placement::write_target_unit(&state, name, unit, present),
                        super::placement::UnitWriteTarget::Primary { node, .. } if &node == me
                    )
                });
                if !all_local {
                    return false;
                }
            } else if !matches!(
                super::placement::write_target(&state, name, present),
                super::placement::WriteTarget::Primary { node, .. } if &node == me
            ) {
                return false;
            }
        }
        true
    }

    fn wait_local_primaries(&self, timeout: Duration) -> BoxFuture<'_, ()> {
        let core = Arc::clone(&self.runner.core);
        Box::pin(async move {
            core.wait_primaries_applied(Instant::now() + timeout).await;
        })
    }

    fn can_read_local(&self, targets: &quorix_index::ResolvedTarget) -> bool {
        if targets.indices.is_empty() {
            return false;
        }
        let me = self.runner.me().clone();
        let local_fresh = self.local_fresh();
        if !local_fresh {
            return false;
        }
        let state = self.runner.core.state();
        let copies: Vec<super::placement::IndexCopies> = targets
            .indices
            .iter()
            .filter_map(|name| state.index_by_name(name))
            .map(|meta| super::placement::IndexCopies {
                name: meta.name.clone(),
                primary: meta.allocation.primary.clone(),
                in_sync: meta.allocation.in_sync.clone(),
                recovering: meta.allocation.recovering.clone(),
            })
            .collect();
        if copies.len() != targets.indices.len() {
            return false;
        }
        choose_scroll_node(&me, &state, &copies, local_fresh, |n| is_present(&state, n)).as_ref()
            == Some(&me)
    }

    fn scroll_first(
        &self,
        expr: &str,
        targets: &quorix_index::ResolvedTarget,
        mut params: BTreeMap<String, String>,
        body: Vec<u8>,
    ) -> BoxFuture<'_, QuorixResult<ClusterPage>> {
        let expr = expr.to_owned();
        let targets = targets.clone();
        params.remove("size");
        Box::pin(async move {
            if targets.indices.is_empty() {
                return Ok(ClusterPage {
                    scroll_id: None,
                    docs: Vec::new(),
                    total: 0,
                    timed_out: false,
                });
            }
            let me = self.runner.me().clone();
            let local_fresh = self.local_fresh();
            let (single, copies, send_filters_header) = {
                let state = self.runner.core.state();
                let copies: Vec<super::placement::IndexCopies> = targets
                    .indices
                    .iter()
                    .filter_map(|name| state.index_by_name(name))
                    .map(|meta| super::placement::IndexCopies {
                        name: meta.name.clone(),
                        primary: meta.allocation.primary.clone(),
                        in_sync: meta.allocation.in_sync.clone(),
                        recovering: meta.allocation.recovering.clone(),
                    })
                    .collect();
                let node = choose_scroll_node(&me, &state, &copies, local_fresh, |n| {
                    is_present(&state, n)
                });
                let send_filters_header = node
                    .as_ref()
                    .is_some_and(|n| super::steps::speaks_steps(&state, n));
                (node, copies, send_filters_header)
            };
            match single {
                Some(node) => {
                    let query = encode_query(&params);
                    let names: Vec<String> = expr.split(',').map(percent_encode).collect();
                    let mut path = format!("/{}/_search", names.join(","));
                    if !query.is_empty() {
                        path.push('?');
                        path.push_str(&query);
                    }
                    let mut headers = clean_headers(&self.base, Some("application/json"));
                    if send_filters_header {
                        let scoped = super::placement::filters_for_indices(
                            &targets.indices,
                            &targets.index_filters,
                        );
                        headers.push((
                            FILTERS_HEADER.to_owned(),
                            quorix_http::remote_search::encode_index_filters(&scoped)?,
                        ));
                    }
                    let req = NodeHttpRequest {
                        method: "POST".to_owned(),
                        path,
                        headers,
                        node_identity: self.base.node_identity,
                        body: body.into(),
                        timeout: READ_WAIT.max(Duration::from_secs(10)),
                    };
                    match call_node_http(&self.runner.core, &node, req).await {
                        Ok(answer) if (200..300).contains(&answer.status) => {
                            let parsed = parse_cluster_page(&answer.body, Some(&node));
                            if parsed.is_err()
                                && let Some(id) = extract_scroll_id(&answer.body, Some(&node))
                            {
                                self.scroll_clear(id).await;
                            }
                            parsed
                        }
                        Ok(answer) => Err(parse_error_bytes(answer.status, &answer.body)),
                        Err(err) => Err(super::call_error(&err)),
                    }
                }
                None => {
                    let search = Search {
                        expr: Some(expr),
                        params,
                        body,
                    };
                    match self
                        .runner
                        .search_in_steps_resolved(
                            &self.base,
                            &search,
                            &copies,
                            &targets,
                            Some(&self.sec),
                        )
                        .await
                    {
                        Some(Ok(rendered)) => {
                            let bytes = rendered.response();
                            let parsed = parse_cluster_page(&bytes, None);
                            if parsed.is_err()
                                && let Some(id) = extract_scroll_id(&bytes, None)
                            {
                                self.scroll_clear(id).await;
                            }
                            parsed
                        }
                        Some(Err(err)) => Err(failed_to_error(err)),
                        None => Err(QuorixError::IllegalArgument {
                            reason: "by-query scroll cannot run across these nodes".to_owned(),
                        }),
                    }
                }
            }
        })
    }

    fn scroll_next(
        &self,
        scroll_id: String,
        keep_alive: String,
    ) -> BoxFuture<'_, QuorixResult<ClusterPage>> {
        Box::pin(async move {
            if super::cross_cursor::is_cross(&scroll_id) {
                let bytes = self
                    .runner
                    .scroll_page_with_base(
                        &self.base,
                        &scroll_id,
                        Some(keep_alive),
                        Some(&self.sec),
                    )
                    .await
                    .map_err(failed_to_error)?;
                return parse_cluster_page(&bytes, None);
            }
            let (node, raw_id) = match split(&scroll_id) {
                Some((n, rest)) => (
                    NodeId::new(n).map_err(|_| QuorixError::ResourceNotFound {
                        resource_type: "scroll".to_owned(),
                        resource_id: scroll_id.clone(),
                        reason: format!("No search context found for id [{scroll_id}]"),
                    })?,
                    rest.to_owned(),
                ),
                None => (self.runner.me().clone(), scroll_id.clone()),
            };
            let req = NodeHttpRequest {
                method: "POST".to_owned(),
                path: "/_search/scroll".to_owned(),
                headers: clean_headers(&self.base, Some("application/json")),
                node_identity: self.base.node_identity,
                body: serde_json::to_vec(&json!({"scroll": keep_alive, "scroll_id": raw_id}))
                    .unwrap_or_default()
                    .into(),
                timeout: READ_WAIT.max(Duration::from_secs(10)),
            };
            match call_node_http(&self.runner.core, &node, req).await {
                Ok(answer) if (200..300).contains(&answer.status) => {
                    parse_cluster_page(&answer.body, Some(&node))
                }
                Ok(answer) => Err(parse_error_bytes(answer.status, &answer.body)),
                Err(err) => Err(super::call_error(&err)),
            }
        })
    }

    fn scroll_clear(&self, scroll_id: String) -> BoxFuture<'_, ()> {
        Box::pin(async move {
            if super::cross_cursor::is_cross(&scroll_id) {
                self.runner
                    .clear_scroll_with_base(&self.base, &scroll_id)
                    .await;
                return;
            }
            let (node, raw_id) = match split(&scroll_id) {
                Some((n, rest)) => match NodeId::new(n) {
                    Ok(id) => (id, rest.to_owned()),
                    Err(_) => return,
                },
                None => (self.runner.me().clone(), scroll_id),
            };
            let req = NodeHttpRequest {
                method: "DELETE".to_owned(),
                path: "/_search/scroll".to_owned(),
                headers: clean_headers(&self.base, Some("application/json")),
                node_identity: self.base.node_identity,
                body: serde_json::to_vec(&json!({"scroll_id": [raw_id]}))
                    .unwrap_or_default()
                    .into(),
                timeout: READ_WAIT.max(Duration::from_secs(5)),
            };
            let _ = call_node_http(&self.runner.core, &node, req).await;
        })
    }

    fn bulk(
        &self,
        params: BTreeMap<String, String>,
        ndjson: Vec<u8>,
    ) -> BoxFuture<'_, QuorixResult<String>> {
        Box::pin(async move {
            let raw_body = Bytes::from(ndjson);
            let text = std::str::from_utf8(&raw_body).map_err(|_| QuorixError::Internal {
                reason: "bulk batch was not valid UTF-8".to_owned(),
                caused_by: None,
            })?;
            let actions = bulk::parse_actions(text, None).ok_or_else(|| QuorixError::Internal {
                reason: "bulk batch could not be parsed".to_owned(),
                caused_by: None,
            })?;
            if actions.is_empty() {
                return Ok(r#"{"took":0,"errors":false,"items":[]}"#.to_owned());
            }
            let deadline = Instant::now() + WRITE_TIMEOUT;
            let (denied, any_split) = {
                let state = self.runner.core.state();
                let denied: Vec<Option<QuorixError>> = if self.sec.access.is_some() {
                    actions
                        .iter()
                        .map(|a| {
                            let name = a.index.as_deref()?;
                            super::placement::check_bulk_item_rights(&state, &self.sec, name, a.op)
                                .err()
                        })
                        .collect()
                } else {
                    vec![None; actions.len()]
                };
                let any_split = actions.iter().any(|a| {
                    a.index
                        .as_deref()
                        .is_some_and(|name| is_split_target(&state, name))
                });
                (denied, any_split)
            };
            let any_denied = denied.iter().any(Option::is_some);
            let query_require_alias =
                params.get("require_alias").map(String::as_str) == Some("true");
            let query_pipeline = params.get("pipeline").map(String::as_str);
            let mut any_missing_with_pipeline = false;
            let mut creates: Vec<&str> = Vec::new();
            {
                let state = self.runner.core.state();
                let mut pipe_cache: BTreeMap<(&str, Option<String>), bool> = BTreeMap::new();
                for (a, err) in actions.iter().zip(&denied) {
                    if err.is_some() {
                        continue;
                    }
                    let Some(name) = a.index.as_deref() else {
                        continue;
                    };
                    let line = text.get(a.line.clone()).unwrap_or("");
                    if matches!(a.op, "index" | "create") {
                        let is_missing = super::placement::write_index_ref(&state, name).is_none();
                        let line_pipeline = bulk::action_meta_value(line, a.op, "pipeline");
                        let eff_pipeline = line_pipeline.as_deref().or(query_pipeline);
                        let has_pipe = if is_missing {
                            *pipe_cache
                                .entry((name, eff_pipeline.map(str::to_owned)))
                                .or_insert_with(|| {
                                    let (init, fin) = self
                                        .runner
                                        .engine
                                        .resolve_ingest_pipelines(name, eff_pipeline);
                                    init.is_some() || fin.is_some()
                                })
                        } else {
                            false
                        };
                        if has_pipe {
                            any_missing_with_pipeline = true;
                            continue;
                        }
                        let req_alias = bulk::action_bool_value(line, a.op, "require_alias")
                            .unwrap_or(query_require_alias);
                        if !req_alias && is_missing {
                            creates.push(name);
                        }
                    } else if bulk::action_is_external_delete(line, a.op)
                        && super::placement::write_index_ref(&state, name).is_none()
                    {
                        creates.push(name);
                    }
                }
            }
            creates.sort_unstable();
            creates.dedup();
            let mut create_failures: BTreeMap<String, (u16, String)> = BTreeMap::new();
            for name in creates {
                if let Some(resp) = self
                    .runner
                    .ensure_index_with_base(&self.base, name, deadline)
                    .await
                {
                    let (parts, body) = resp.into_parts();
                    let err_json =
                        super::error_json_of(&String::from_utf8_lossy(&body.into_bytes()));
                    create_failures.insert(name.to_owned(), (parts.status.as_u16(), err_json));
                }
            }
            let query = encode_query(&params);
            let query_opt = (!query.is_empty()).then_some(query.as_str());
            let mut bulk_base = self.base.clone();
            bulk_base.method = "POST".to_owned();
            bulk_base.path = if query.is_empty() {
                "/_bulk".to_owned()
            } else {
                format!("/_bulk?{query}")
            };
            bulk_base.headers = clean_headers(&self.base, Some("application/x-ndjson"));
            if let Some(target_uuid) = self.resize_copy_target {
                bulk_base
                    .headers
                    .push((RESIZE_COPY_HEADER.to_owned(), target_uuid.to_string()));
            }
            bulk_base.body = Default::default();
            let answer = if any_split
                || any_denied
                || any_missing_with_pipeline
                || !create_failures.is_empty()
            {
                self.runner
                    .bulk_split_sharded_with_base(
                        &bulk_base,
                        query_opt,
                        &self.sec,
                        &raw_body,
                        text,
                        &actions,
                        denied,
                        &create_failures,
                        deadline,
                    )
                    .await
            } else {
                self.runner
                    .bulk_split_with_base(&bulk_base, query_opt, text, &actions, deadline)
                    .await
            };
            if !(200..300).contains(&answer.status) {
                return Err(parse_error_bytes(answer.status, &answer.body));
            }
            String::from_utf8(answer.body.to_vec()).map_err(|_| QuorixError::Internal {
                reason: "bulk answer was not valid UTF-8".to_owned(),
                caused_by: None,
            })
        })
    }

    fn refresh(&self, indices: Vec<String>) -> BoxFuture<'_, QuorixResult<()>> {
        Box::pin(async move {
            if indices.is_empty() {
                return Ok(());
            }
            let expr = indices.join(",");
            let holders = {
                let state = self.runner.core.state();
                let all: Vec<NodeId> = state.nodes.keys().cloned().collect();
                started_copy_holders_for_state(&state, Some(&expr), &all, |n| is_present(&state, n))
            };
            let names: Vec<String> = indices.iter().map(|n| percent_encode(n)).collect();
            let path = format!("/{}/_refresh", names.join(","));
            let mut requests = Vec::with_capacity(holders.len());
            for node in holders {
                let req = NodeHttpRequest {
                    method: "POST".to_owned(),
                    path: path.clone(),
                    headers: clean_headers(&self.base, None),
                    node_identity: self.base.node_identity,
                    body: Default::default(),
                    timeout: READ_WAIT.max(Duration::from_secs(10)),
                };
                requests.push((node, req));
            }
            let results = call_all(&self.runner.core, requests).await;
            for result in results {
                match result {
                    Ok(answer) if (200..300).contains(&answer.status) => {}
                    Ok(answer) => return Err(parse_error_bytes(answer.status, &answer.body)),
                    Err(err) => return Err(super::call_error(&err)),
                }
            }
            Ok(())
        })
    }
}

impl ForwardingHandler {
    pub(super) async fn by_query_across(
        &self,
        ctx: &mut HttpRequestContext,
        kind: Kind,
    ) -> Response<FullBytesBody> {
        if let Err(denied) = quorix_http::authorize_request(&self.engine, ctx) {
            return error_response(&denied);
        }
        let base = node_request(ctx, Self::call_timeout(Instant::now() + READ_WAIT));
        let runner = ForwardingHandler {
            inner: Arc::clone(&self.inner),
            core: Arc::clone(&self.core),
            engine: Arc::clone(&self.engine),
            rotate: AtomicUsize::new(0),
            ids: FlakeIdGenerator::system(),
        };
        let ops: Arc<dyn ClusterByQuery> = Arc::new(NodeByQuery {
            runner,
            base,
            sec: ctx.security_context.clone(),
            resize_copy_target: None,
        });
        match quorix_http::by_query::handle_with_cluster(&self.engine, ctx, kind, ops).await {
            Ok((status, value)) => to_response(
                quorix_http::cluster_service::NodeHttpResponse {
                    status: status.as_u16(),
                    headers: vec![(
                        "content-type".to_owned(),
                        "application/json; charset=UTF-8".to_owned(),
                    )],
                    body: serde_json::to_vec(&value).unwrap_or_default().into(),
                },
                None,
            ),
            Err(err) => error_response(&err),
        }
    }

    /// Copies all live documents from `source` to `target` across the cluster using scroll reads
    /// and sharded bulk writes, preserving `_id`, `_routing`, and raw `_source`.
    #[allow(clippy::too_many_arguments)]
    pub(super) async fn copy_index_for_resize(
        &self,
        ctx: &HttpRequestContext,
        source: &str,
        source_uuid: quorix_common::IndexUuid,
        target: &str,
        target_uuid: quorix_common::IndexUuid,
        status_guard: Option<&Arc<quorix_search::TaskGuard>>,
    ) -> QuorixResult<()> {
        if self.core.state().index_by_name(source).map(|m| m.uuid) != Some(source_uuid) {
            return Err(QuorixError::IllegalState {
                reason: format!(
                    "resize source [{source}] was replaced or deleted before copy started (expected uuid [{source_uuid}])"
                ),
            });
        }
        let base = resize_internal_base(&node_request(
            ctx,
            Self::call_timeout(Instant::now() + READ_WAIT),
        ));
        let runner = ForwardingHandler {
            inner: Arc::clone(&self.inner),
            core: Arc::clone(&self.core),
            engine: Arc::clone(&self.engine),
            rotate: AtomicUsize::new(0),
            ids: FlakeIdGenerator::system(),
        };
        let ops = NodeByQuery {
            runner,
            base,
            sec: SecurityContext::unrestricted(),
            resize_copy_target: Some(target_uuid),
        };
        ops.refresh(vec![source.to_owned()]).await?;
        let mut params = BTreeMap::new();
        params.insert("scroll".to_owned(), "5m".to_owned());
        params.insert(
            "allow_partial_search_results".to_owned(),
            "false".to_owned(),
        );
        let body = serde_json::to_vec(&json!({
            "size": 500,
            "query": { "match_all": {} },
            "_source": true,
            "sort": ["_doc"],
        }))
        .unwrap_or_default();
        let source_targets = quorix_index::ResolvedTarget {
            indices: vec![source.to_owned()],
            ..quorix_index::ResolvedTarget::default()
        };
        let mut page = ops
            .scroll_first(source, &source_targets, params, body)
            .await?;
        if self.core.state().index_by_name(source).map(|m| m.uuid) != Some(source_uuid) {
            if let Some(sid) = page.scroll_id.take() {
                ops.scroll_clear(sid).await;
            }
            return Err(QuorixError::IllegalState {
                reason: format!(
                    "resize source [{source}] was replaced or deleted while opening scroll (expected uuid [{source_uuid}])"
                ),
            });
        }
        let mut scroll_id = page.scroll_id.take();
        let total_docs = page.total;
        let mut copied_docs: u64 = 0;
        let mut batches_done: u64 = 0;
        let update_status = |stage: &str, created: u64, batches: u64| {
            if let Some(guard) = status_guard {
                guard.update_status(quorix_search::TaskStatus {
                    total: total_docs,
                    created,
                    batches,
                    requests_per_second: -1.0,
                    message: Some(stage.to_owned()),
                    ..quorix_search::TaskStatus::default()
                });
            }
        };
        update_status("copy", 0, 0);
        let result: QuorixResult<()> = async {
            loop {
                if page.docs.is_empty() {
                    break;
                }
                let batch_len = page.docs.len() as u64;
                let ndjson = build_resize_bulk_ndjson(source, target, &page.docs)?;
                if !ndjson.is_empty() {
                    let bulk_reply = ops.bulk(BTreeMap::new(), ndjson).await?;
                    let parsed: Value =
                        serde_json::from_str(&bulk_reply).map_err(|err| QuorixError::Internal {
                            reason: format!("resize bulk reply was not JSON: {err}"),
                            caused_by: None,
                        })?;
                    if parsed.get("errors").and_then(Value::as_bool) == Some(true) {
                        let reason = parsed
                            .get("items")
                            .and_then(Value::as_array)
                            .and_then(|items| {
                                items.iter().find_map(|item| {
                                    let entry = item.get("index")?;
                                    if entry.get("status").and_then(Value::as_u64).unwrap_or(200)
                                        >= 300
                                    {
                                        entry
                                            .pointer("/error/reason")
                                            .and_then(Value::as_str)
                                            .map(str::to_owned)
                                    } else {
                                        None
                                    }
                                })
                            })
                            .unwrap_or_else(|| "one or more documents failed to copy".to_owned());
                        return Err(QuorixError::IllegalState {
                            reason: format!(
                                "failed to copy documents from [{source}] to [{target}]: {reason}"
                            ),
                        });
                    }
                    copied_docs = copied_docs.saturating_add(batch_len);
                    batches_done = batches_done.saturating_add(1);
                    update_status("copy", copied_docs, batches_done);
                }
                let Some(ref sid) = scroll_id else {
                    break;
                };
                page = ops.scroll_next(sid.clone(), "5m".to_owned()).await?;
                if let Some(next_id) = page.scroll_id.take() {
                    scroll_id = Some(next_id);
                }
            }
            update_status("refresh", copied_docs, batches_done);
            ops.refresh(vec![target.to_owned()]).await
        }
        .await;
        if let Some(sid) = scroll_id {
            ops.scroll_clear(sid).await;
        }
        result
    }
}

fn build_resize_bulk_ndjson(
    source: &str,
    target: &str,
    docs: &[SourceDoc],
) -> QuorixResult<Vec<u8>> {
    let mut ndjson = Vec::with_capacity(docs.len() * 128);
    for doc in docs {
        let Some(src) = doc.source.as_deref() else {
            return Err(QuorixError::IllegalState {
                reason: format!(
                    "cannot resize [{source}] to [{target}]: document [{}] has no _source",
                    doc.id
                ),
            });
        };
        let mut action = serde_json::Map::with_capacity(3);
        action.insert("_index".to_owned(), Value::String(target.to_owned()));
        action.insert("_id".to_owned(), Value::String(doc.id.clone()));
        if let Some(routing) = &doc.routing {
            action.insert("routing".to_owned(), Value::String(routing.clone()));
        }
        let line = json!({ "index": action });
        ndjson.extend_from_slice(line.to_string().as_bytes());
        ndjson.push(b'\n');
        ndjson.extend_from_slice(src);
        ndjson.push(b'\n');
    }
    Ok(ndjson)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_cluster_page_reads_versions_and_rejects_partial_failures() {
        let ok = serde_json::to_vec(&json!({
            "_scroll_id": "raw-1",
            "_shards": {"total": 2, "successful": 2, "failed": 0},
            "hits": {
                "total": {"value": 1, "relation": "eq"},
                "hits": [{
                    "_index": "idx-a",
                    "_id": "42",
                    "_version": 3,
                    "_seq_no": 7,
                    "_primary_term": 2,
                    "_routing": "r1",
                    "_source": {"k": "v"}
                }]
            }
        }))
        .unwrap();
        let node = NodeId::new("n1").unwrap();
        let page = parse_cluster_page(&ok, Some(&node)).unwrap();
        assert_eq!(page.scroll_id.as_deref(), Some("n1~raw-1"));
        assert_eq!(page.total, 1);
        assert_eq!(page.docs.len(), 1);
        let d = &page.docs[0];
        assert_eq!((d.index.as_str(), d.id.as_str()), ("idx-a", "42"));
        assert_eq!(
            (d.version, d.seq_no, d.primary_term),
            (Some(3), Some(7), Some(2))
        );
        assert_eq!(d.routing.as_deref(), Some("r1"));
        assert!(d.source.is_some());

        let partial = serde_json::to_vec(&json!({
            "_shards": {
                "total": 2,
                "successful": 1,
                "failed": 1,
                "failures": [{"reason": {"reason": "node down"}}]
            },
            "hits": {"total": {"value": 1}, "hits": []}
        }))
        .unwrap();
        let err = parse_cluster_page(&partial, None).expect_err("must reject failed shard");
        assert_eq!(err.status_code(), 503);

        let exact_source =
            br#"{"a":1.0,"b":12345678901234567890123,"c":0.1234567890123456789,"b2":1e400}"#;
        let raw_page = format!(
            r#"{{"_scroll_id":"s1","_shards":{{"total":1,"successful":1,"failed":0}},"hits":{{"total":{{"value":1,"relation":"eq"}},"hits":[{{"_index":"idx-a","_id":"1","_source":{}}}]}}}}"#,
            std::str::from_utf8(exact_source).unwrap()
        );
        let exact = parse_cluster_page(raw_page.as_bytes(), None).expect("raw page");
        assert_eq!(
            exact.docs[0].source.as_deref(),
            Some(exact_source.as_slice())
        );
        assert_eq!(
            extract_scroll_id(raw_page.as_bytes(), None).as_deref(),
            Some("s1")
        );

        let no_id = br#"{"_shards":{"failed":0},"hits":{"total":{"value":1},"hits":[{"_index":"idx-a","_source":{}}]}}"#;
        assert!(parse_cluster_page(no_id, None).is_err());
        let no_index = br#"{"_shards":{"failed":0},"hits":{"total":{"value":1},"hits":[{"_id":"1","_source":{}}]}}"#;
        assert!(parse_cluster_page(no_index, None).is_err());
        let no_total = br#"{"_shards":{"failed":0},"hits":{"hits":[{"_index":"idx-a","_id":"1","_source":{}}]}}"#;
        assert!(parse_cluster_page(no_total, None).is_err());
        let no_source = br#"{"_shards":{"failed":0},"hits":{"total":{"value":1},"hits":[{"_index":"idx-a","_id":"1"}]}}"#;
        let ns =
            parse_cluster_page(no_source, None).expect("delete path reads missing source as None");
        assert!(ns.docs[0].source.is_none());
        assert!(!ns.timed_out);

        let timed_out =
            br#"{"timed_out":true,"_shards":{"failed":0},"hits":{"total":{"value":5},"hits":[]}}"#;
        let to = parse_cluster_page(timed_out, None).expect("timed_out page");
        assert!(to.timed_out);
    }

    #[test]
    fn choose_scroll_node_skips_stale_local_coordinator() {
        use quorix_common::{
            ClusterState, ClusterStateDelta, IndexAllocation, IndexMapping, IndexSettings,
            IndexUuid,
        };

        let n1 = NodeId::new("n1").unwrap();
        let n2 = NodeId::new("n2").unwrap();
        let mut state = ClusterState::empty(IndexUuid::from_bytes([1; 16]), "test");
        state.data_order = Arc::new(vec![n1.clone(), n2.clone()]);
        let copies = [super::super::placement::IndexCopies {
            name: "idx-a".to_owned(),
            primary: Some(n2.clone()),
            in_sync: vec![n1.clone(), n2.clone()],
            recovering: Vec::new(),
        }];
        assert_eq!(
            choose_scroll_node(&n1, &state, &copies, true, |_| true),
            Some(n1.clone())
        );
        assert_eq!(
            choose_scroll_node(&n1, &state, &copies, false, |_| true),
            Some(n2.clone())
        );
        let only_n1 = [super::super::placement::IndexCopies {
            name: "idx-a".to_owned(),
            primary: Some(n1.clone()),
            in_sync: vec![n1.clone()],
            recovering: Vec::new(),
        }];
        assert_eq!(
            choose_scroll_node(&n1, &state, &only_n1, false, |_| true),
            None
        );

        let uuid = IndexUuid::from_bytes([7; 16]);
        state = state
            .apply_delta_pure(ClusterStateDelta::CreateIndex {
                name: "events".to_owned(),
                uuid,
                settings: IndexSettings::new(2, 0),
                mapping: IndexMapping::default(),
                shards: Vec::new(),
                primary_terms: Vec::new(),
            })
            .unwrap()
            .next_state;
        let mut meta = (**state.index_by_uuid(&uuid).unwrap()).clone();
        meta.allocation = IndexAllocation {
            primary_term: 1,
            primary: Some(n2.clone()),
            in_sync: vec![n1.clone(), n2.clone()],
            recovering: Vec::new(),
            ..IndexAllocation::default()
        };
        meta.shard_allocations = vec![IndexAllocation {
            primary_term: 1,
            primary: Some(n2.clone()),
            in_sync: vec![n2.clone()],
            recovering: Vec::new(),
            ..IndexAllocation::default()
        }];
        Arc::make_mut(&mut state.indices).insert(uuid, Arc::new(meta));
        let split_copies = super::super::placement::copies_of(&state, Some("events"));
        assert_eq!(
            choose_scroll_node(&n1, &state, &split_copies, true, |_| true),
            Some(n2)
        );
    }

    #[test]
    fn build_resize_bulk_ndjson_refuses_missing_source() {
        let doc = SourceDoc {
            index: "src".to_owned(),
            id: "1".to_owned(),
            source: None,
            routing: None,
            version: None,
            seq_no: None,
            primary_term: None,
        };
        let err = build_resize_bulk_ndjson("src", "dst", &[doc])
            .expect_err("missing _source must fail instead of dropping document");
        assert!(err.to_string().contains("no _source"), "{err}");
    }

    #[test]
    fn resize_internal_base_uses_node_identity_without_user_headers() {
        let base = NodeHttpRequest {
            method: "POST".to_owned(),
            path: "/src/_split/dst".to_owned(),
            headers: vec![
                ("Authorization".to_owned(), "Basic secret".to_owned()),
                (NODE_USER_HEADER.to_owned(), "abc".to_owned()),
                ("x-custom".to_owned(), "keep".to_owned()),
            ],
            body: Bytes::new(),
            timeout: Duration::from_secs(5),
            node_identity: false,
        };
        let internal = resize_internal_base(&base);
        assert!(internal.node_identity);
        assert_eq!(
            internal.headers,
            vec![("x-custom".to_owned(), "keep".to_owned())]
        );
    }
}
