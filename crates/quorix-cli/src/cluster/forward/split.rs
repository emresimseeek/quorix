//! Requests over indices that no single node holds completely: the request is cut by node,
//! the nodes answer at the same time and the answers are put together in the order of the
//! request. A part that fails gives the error of its own items only.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use quorix_common::{ClusterState, NodeId};
use quorix_http::cluster_service::{NodeHttpRequest, NodeHttpResponse};
use quorix_http::{FullBytesBody, HttpRequestContext, Response};
use quorix_transport::NodeCallError;
use serde_json::{Value, json};
use tokio::task::JoinSet;
use tokio::time::Instant;

use super::http_parts::{node_request, percent_encode, to_response};
use super::merge::{avg_as_stats, merge_count, merge_field_caps, merge_search};
use super::placement::{IndexCopies, copies_of, has_alias_filter, read_node};
use super::{ForwardingHandler, READ_WAIT, call_node_http, error_of, is_present};
use crate::cluster::core::ClusterCore;

/// Most searches of one `_msearch` that run over several nodes at the same time.
const MAX_CONCURRENT_SEARCHES: usize = 10;

/// The requests that are cut by index.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Search,
    Count,
    FieldCaps,
}

impl Kind {
    fn suffix(self) -> &'static str {
        match self {
            Kind::Search => "_search",
            Kind::Count => "_count",
            Kind::FieldCaps => "_field_caps",
        }
    }
}

/// Indices that one node answers for.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Part {
    node: NodeId,
    indices: Vec<String>,
}

fn serves(node: &NodeId, index: &IndexCopies) -> bool {
    index.is_unplaced() || index.in_sync.contains(node)
}

/// Gives every index to a node that holds an in-sync copy of it, with as few nodes as the
/// greedy choice finds; `me` goes first. The second value names the indices that no usable
/// node serves.
fn assign_parts(
    copies: &[IndexCopies],
    me: &NodeId,
    order: &[NodeId],
    usable: impl Fn(&NodeId) -> bool,
) -> (Vec<Part>, Vec<String>) {
    let mut candidates: Vec<NodeId> = vec![me.clone()];
    candidates.extend(order.iter().filter(|n| *n != me).cloned());
    for index in copies {
        for node in &index.in_sync {
            if !candidates.contains(node) {
                candidates.push(node.clone());
            }
        }
    }
    let mut remaining: Vec<&IndexCopies> = copies.iter().collect();
    let mut parts = Vec::new();
    while !remaining.is_empty() {
        let mut best: Option<(usize, &NodeId)> = None;
        for node in candidates.iter().filter(|n| *n == me || usable(n)) {
            let count = remaining.iter().filter(|c| serves(node, c)).count();
            if count > best.map_or(0, |(n, _)| n) {
                best = Some((count, node));
            }
        }
        let Some((_, node)) = best else {
            break;
        };
        let (take, keep): (Vec<_>, Vec<_>) = remaining.into_iter().partition(|c| serves(node, c));
        parts.push(Part {
            node: node.clone(),
            indices: take.iter().map(|c| c.name.clone()).collect(),
        });
        remaining = keep;
    }
    (parts, remaining.iter().map(|c| c.name.clone()).collect())
}

/// `query` without the parameters named in `drop`.
fn without_params(query: &str, drop: &[&str]) -> String {
    query
        .split('&')
        .filter(|pair| !pair.is_empty())
        .filter(|pair| !drop.contains(&pair.split_once('=').map_or(*pair, |(k, _)| k)))
        .collect::<Vec<_>>()
        .join("&")
}

fn json_headers(base: &NodeHttpRequest, content_type: &str) -> Vec<(String, String)> {
    let mut headers: Vec<(String, String)> = base
        .headers
        .iter()
        .filter(|(k, _)| {
            !matches!(
                k.to_ascii_lowercase().as_str(),
                "content-type" | "content-length"
            )
        })
        .cloned()
        .collect();
    headers.push(("content-type".to_owned(), content_type.to_owned()));
    headers
}

/// Extracts `took` and the raw JSON byte slice of each item in top-level `"responses"` without
/// re-serializing through `serde_json::Value`, keeping keyed bucket order intact.
fn extract_msearch_responses(body: &[u8]) -> Option<(u64, Vec<&[u8]>)> {
    fn skip_ws(b: &[u8], mut i: usize) -> usize {
        while i < b.len() && b[i].is_ascii_whitespace() {
            i += 1;
        }
        i
    }
    fn skip_string(b: &[u8], mut i: usize) -> Option<usize> {
        if b.get(i) != Some(&b'"') {
            return None;
        }
        i += 1;
        while i < b.len() {
            match b[i] {
                b'\\' => i += 2,
                b'"' => return Some(i + 1),
                _ => i += 1,
            }
        }
        None
    }
    fn skip_value(b: &[u8], mut i: usize) -> Option<usize> {
        i = skip_ws(b, i);
        let first = *b.get(i)?;
        match first {
            b'"' => skip_string(b, i),
            b'{' | b'[' => {
                let mut depth = 1usize;
                i += 1;
                while i < b.len() && depth > 0 {
                    match b[i] {
                        b'"' => i = skip_string(b, i)?,
                        b'{' | b'[' => {
                            depth += 1;
                            i += 1;
                        }
                        b'}' | b']' => {
                            depth -= 1;
                            i += 1;
                        }
                        _ => i += 1,
                    }
                }
                (depth == 0).then_some(i)
            }
            _ => {
                while i < b.len()
                    && !matches!(b[i], b',' | b'}' | b']')
                    && !b[i].is_ascii_whitespace()
                {
                    i += 1;
                }
                Some(i)
            }
        }
    }

    let mut i = skip_ws(body, 0);
    if body.get(i) != Some(&b'{') {
        return None;
    }
    i += 1;
    let mut took = 0u64;
    let mut responses: Option<Vec<&[u8]>> = None;
    loop {
        i = skip_ws(body, i);
        if body.get(i) == Some(&b'}') {
            break;
        }
        let key_start = i + 1;
        let key_end = skip_string(body, i)?;
        let key = &body[key_start..key_end - 1];
        i = skip_ws(body, key_end);
        if body.get(i) != Some(&b':') {
            return None;
        }
        i = skip_ws(body, i + 1);
        match key {
            b"took" => {
                let end = skip_value(body, i)?;
                took = std::str::from_utf8(&body[i..end])
                    .ok()
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(0);
                i = end;
            }
            b"responses" if body.get(i) == Some(&b'[') => {
                let mut items = Vec::new();
                i += 1;
                loop {
                    i = skip_ws(body, i);
                    if body.get(i) == Some(&b']') {
                        i += 1;
                        break;
                    }
                    let start = i;
                    let end = skip_value(body, i)?;
                    items.push(&body[start..end]);
                    i = skip_ws(body, end);
                    match body.get(i) {
                        Some(b',') => i += 1,
                        Some(b']') => {
                            i += 1;
                            break;
                        }
                        _ => return None,
                    }
                }
                responses = Some(items);
            }
            _ => {
                i = skip_value(body, i)?;
            }
        }
        i = skip_ws(body, i);
        match body.get(i) {
            Some(b',') => i += 1,
            Some(b'}') => break,
            _ => return None,
        }
    }
    Some((took, responses?))
}

fn error_item(status: u16, kind: &str, reason: &str) -> Value {
    json!({"error": {"type": kind, "reason": reason}, "status": status})
}

fn raw_json_response(status: u16, body: Vec<u8>) -> Response<FullBytesBody> {
    to_response(
        NodeHttpResponse {
            status,
            headers: vec![(
                "content-type".to_owned(),
                "application/json; charset=UTF-8".to_owned(),
            )],
            body: body.into(),
        },
        None,
    )
}

fn json_response(status: u16, body: &Value) -> Response<FullBytesBody> {
    raw_json_response(status, serde_json::to_vec(body).unwrap_or_default())
}

fn failure_of(err: &NodeCallError) -> (String, String) {
    (err.error_type.clone(), err.reason.clone())
}

/// Calls every request at the same time; the answers come in the order of the requests.
async fn call_all(
    core: &Arc<ClusterCore>,
    requests: Vec<(NodeId, NodeHttpRequest)>,
) -> Vec<Result<NodeHttpResponse, NodeCallError>> {
    let mut set = JoinSet::new();
    let count = requests.len();
    for (slot, (node, request)) in requests.into_iter().enumerate() {
        let core = Arc::clone(core);
        set.spawn(async move { (slot, call_node_http(&core, &node, request).await) });
    }
    let mut out: Vec<Option<Result<NodeHttpResponse, NodeCallError>>> =
        (0..count).map(|_| None).collect();
    while let Some(joined) = set.join_next().await {
        if let Ok((slot, result)) = joined {
            out[slot] = Some(result);
        }
    }
    out.into_iter()
        .map(|r| {
            r.unwrap_or_else(|| {
                Err(NodeCallError::new(
                    500,
                    "task_cancelled_exception",
                    "the call to the node was aborted",
                    true,
                ))
            })
        })
        .collect()
}

/// What a search over several nodes came to: the merged JSON answer (with keyed bucket order
/// kept), or the status and body of an error.
type Merged = Result<(Value, super::merge::BucketOrder), (u16, Value)>;

fn refuse(reason: &str) -> (u16, Value) {
    (
        400,
        json!({"error": {"root_cause": [{"type": "illegal_argument_exception", "reason": reason}],
            "type": "illegal_argument_exception", "reason": reason}, "status": 400}),
    )
}

/// Request parts that cannot be put together from the answers of several nodes.
fn unsupported(kind: Kind, body: &Value, query: &str) -> Option<String> {
    if kind != Kind::Search {
        return None;
    }
    for key in ["collapse", "rescore", "suggest", "profile", "pit"] {
        if body.get(key).is_some() {
            return Some(format!(
                "[{key}] cannot be used over indices that live on different nodes"
            ));
        }
    }
    query
        .split('&')
        .any(|pair| pair.starts_with("scroll="))
        .then(|| "[scroll] cannot be used over indices that live on different nodes".to_owned())
}

/// Runs a search, count or field caps request over the indices of `copies`, each on a node that
/// holds it, and merges the answers.
async fn run_across(
    core: &Arc<ClusterCore>,
    kind: Kind,
    base: &NodeHttpRequest,
    query: &str,
    body: &Value,
    copies: &[IndexCopies],
) -> Merged {
    if let Some(reason) = unsupported(kind, body, query) {
        return Err(refuse(&reason));
    }
    let me = core.node_id.clone();
    let (parts, missing) = {
        let state = core.state();
        assign_parts(copies, &me, &state.data_order, |n| is_present(&state, n))
    };
    if parts.is_empty() {
        return Err((
            503,
            json!({"error": {"type": "search_phase_execution_exception",
                "reason": "all shards failed: no node holds a copy of the indices"}, "status": 503}),
        ));
    }
    let window = super::merge::window_of(query, body);
    let mut node_body = body.clone();
    let mut node_query = query.to_owned();
    if kind == Kind::Search {
        node_query = without_params(query, &["from", "size"]);
        if let Some(object) = node_body.as_object_mut() {
            object.remove("from");
            object.insert(
                "size".to_owned(),
                json!(window.from.saturating_add(window.size)),
            );
            for key in ["aggs", "aggregations"] {
                if let Some(spec) = object.get_mut(key) {
                    avg_as_stats(spec);
                }
            }
        }
    }
    let has_body = kind != Kind::Count || body.as_object().is_some_and(|o| !o.is_empty());
    let mut requests = Vec::with_capacity(parts.len());
    for part in &parts {
        let names: Vec<String> = part.indices.iter().map(|n| percent_encode(n)).collect();
        let mut path = format!("/{}/{}", names.join(","), kind.suffix());
        if !node_query.is_empty() {
            path.push('?');
            path.push_str(&node_query);
        }
        let mut request = base.clone();
        request.method = if has_body { "POST" } else { "GET" }.to_owned();
        request.path = path;
        request.headers = json_headers(base, "application/json");
        request.body = if has_body {
            serde_json::to_vec(&node_body).unwrap_or_default().into()
        } else {
            Default::default()
        };
        requests.push((part.node.clone(), request));
    }
    let results = call_all(core, requests).await;
    let mut answers: Vec<Value> = Vec::new();
    let mut failures: Vec<Value> = Vec::new();
    let mut failed_shards = 0u64;
    let mut failed_answer: Option<(u16, Value)> = None;
    let mut fail = |indices: &[String], node: &NodeId, kind: &str, reason: &str| {
        for index in indices {
            failed_shards += 1;
            failures.push(json!({"shard": 0, "index": index, "node": node.as_str(),
                "reason": {"type": kind, "reason": reason}}));
        }
    };
    for (part, result) in parts.iter().zip(results) {
        match result {
            Ok(answer) if (200..300).contains(&answer.status) => {
                match serde_json::from_slice::<Value>(&answer.body) {
                    Ok(value) => answers.push(value),
                    Err(_) => fail(
                        &part.indices,
                        &part.node,
                        "illegal_state_exception",
                        "the answer of the node could not be read",
                    ),
                }
            }
            Ok(answer) => {
                // The request itself is wrong: every node says so.
                let value = serde_json::from_slice(&answer.body).unwrap_or_else(|_| {
                    let (t, r) = error_of(&String::from_utf8_lossy(&answer.body));
                    error_item(answer.status, &t, &r)
                });
                failed_answer.get_or_insert((answer.status, value));
            }
            Err(err) => {
                let (t, r) = failure_of(&err);
                fail(&part.indices, &part.node, &t, &r);
            }
        }
    }
    for index in &missing {
        failed_shards += 1;
        failures.push(json!({"shard": 0, "index": index, "node": null,
            "reason": {"type": "no_shard_available_action_exception",
                "reason": "no node holds an in-sync copy"}}));
    }
    if answers.is_empty() {
        return Err(failed_answer.unwrap_or_else(|| {
            (
                503,
                json!({"error": {"type": "search_phase_execution_exception",
                    "reason": "all shards failed"}, "status": 503}),
            )
        }));
    }
    if let Some(answer) = failed_answer {
        return Err(answer);
    }
    match kind {
        Kind::Search => merge_search(&answers, body, query, &failures, failed_shards)
            .map_err(|reason| refuse(&reason)),
        Kind::Count => Ok((
            merge_count(&answers, &failures, failed_shards),
            super::merge::BucketOrder::default(),
        )),
        Kind::FieldCaps => Ok((
            merge_field_caps(&answers),
            super::merge::BucketOrder::default(),
        )),
    }
}

/// What serves a read of some indices.
enum Serving {
    /// One node holds them all (or nothing is known about them).
    One(NodeId),
    /// No node holds them all.
    Nobody(Vec<IndexCopies>),
}

fn index_names(value: &Value) -> Vec<String> {
    match value {
        Value::String(text) => text
            .split(',')
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .collect(),
        Value::Array(list) => list.iter().flat_map(index_names).collect(),
        _ => Vec::new(),
    }
}

impl ForwardingHandler {
    fn serving(&self, state: &ClusterState, expr: Option<&str>) -> Serving {
        let copies = copies_of(state, expr);
        if copies.is_empty() {
            return Serving::One(self.me().clone());
        }
        let rotate = self.rotate.fetch_add(1, Ordering::Relaxed);
        match read_node(
            self.me(),
            &copies,
            &state.data_order,
            rotate,
            |n| is_present(state, n),
            &[],
        ) {
            Some(node) => Serving::One(node),
            None => Serving::Nobody(copies),
        }
    }

    /// Answers `_search`, `_count`, `_field_caps`, `_mget` and `_msearch` that need more than
    /// one node. `None` when one node can answer, which then runs the request as before.
    pub(super) async fn read_split(
        &self,
        ctx: &HttpRequestContext,
        expr: Option<&str>,
    ) -> Option<Response<FullBytesBody>> {
        if !self.core.has_cluster() {
            return None;
        }
        match ctx.matched.route.operation_group {
            "search" => self.across(ctx, Kind::Search, expr).await,
            "count" => self.across(ctx, Kind::Count, expr).await,
            "field_caps" => self.across(ctx, Kind::FieldCaps, expr).await,
            "mget" => self.mget_split(ctx).await,
            "msearch" => self.msearch_split(ctx).await,
            _ => None,
        }
    }

    async fn across(
        &self,
        ctx: &HttpRequestContext,
        kind: Kind,
        expr: Option<&str>,
    ) -> Option<Response<FullBytesBody>> {
        let copies = {
            let state = self.core.state();
            match self.serving(&state, expr) {
                Serving::One(_) => return None,
                Serving::Nobody(copies) => {
                    // The parts go by index name, which would drop the filter of an alias.
                    if kind != Kind::FieldCaps && has_alias_filter(&state, expr) {
                        let (status, value) = refuse(
                            "a filtered alias cannot be used over indices that live on different nodes",
                        );
                        return Some(json_response(status, &value));
                    }
                    copies
                }
            }
        };
        let body: Value = if ctx.body.trim_ascii().is_empty() {
            json!({})
        } else {
            serde_json::from_slice(&ctx.body).ok()?
        };
        let query = ctx.uri.query().unwrap_or("").to_owned();
        let base = node_request(ctx, Self::call_timeout(Instant::now() + READ_WAIT));
        Some(
            match run_across(&self.core, kind, &base, &query, &body, &copies).await {
                Ok((value, order)) => raw_json_response(200, order.to_json_bytes(&value)),
                Err((status, value)) => json_response(status, &value),
            },
        )
    }

    async fn mget_split(&self, ctx: &HttpRequestContext) -> Option<Response<FullBytesBody>> {
        let body: Value = serde_json::from_slice(&ctx.body).ok()?;
        let docs = body.get("docs")?.as_array()?.clone();
        let path_index = ctx.matched.param("index").map(str::to_owned);
        // The node of every document; documents of one index go to one node.
        let mut targets: Vec<(NodeId, String)> = Vec::with_capacity(docs.len());
        {
            let state = self.core.state();
            let mut chosen: BTreeMap<String, NodeId> = BTreeMap::new();
            for doc in &docs {
                let index = doc
                    .get("_index")
                    .and_then(Value::as_str)
                    .map(str::to_owned)
                    .or_else(|| path_index.clone())
                    .unwrap_or_default();
                let node = match chosen.get(&index) {
                    Some(node) => node.clone(),
                    None => {
                        let node = match self
                            .serving(&state, Some(index.as_str()).filter(|i| !i.is_empty()))
                        {
                            Serving::One(node) => node,
                            Serving::Nobody(_) => self.me().clone(),
                        };
                        chosen.insert(index.clone(), node.clone());
                        node
                    }
                };
                targets.push((node, index));
            }
        }
        if targets.iter().all(|(n, _)| n == self.me()) {
            return None;
        }
        let base = node_request(ctx, Self::call_timeout(Instant::now() + READ_WAIT));
        let mut groups: BTreeMap<NodeId, Vec<usize>> = BTreeMap::new();
        for (position, (node, _)) in targets.iter().enumerate() {
            groups.entry(node.clone()).or_default().push(position);
        }
        let mut requests = Vec::new();
        for (node, positions) in &groups {
            let subset: Vec<&Value> = positions.iter().map(|p| &docs[*p]).collect();
            let mut request = base.clone();
            request.method = "POST".to_owned();
            request.headers = json_headers(&base, "application/json");
            request.body = serde_json::to_vec(&json!({"docs": subset}))
                .unwrap_or_default()
                .into();
            requests.push((node.clone(), request));
        }
        let results = call_all(&self.core, requests).await;
        let mut items: Vec<Option<Value>> = vec![None; docs.len()];
        for ((_, positions), result) in groups.iter().zip(results) {
            let answered: Option<Vec<Value>> = match &result {
                Ok(answer) if (200..300).contains(&answer.status) => {
                    serde_json::from_slice::<Value>(&answer.body)
                        .ok()
                        .and_then(|v| v.get("docs").and_then(Value::as_array).cloned())
                        .filter(|list| list.len() == positions.len())
                }
                _ => None,
            };
            let (kind, reason) = match &result {
                Ok(answer) => error_of(&String::from_utf8_lossy(&answer.body)),
                Err(err) => failure_of(err),
            };
            for (slot, position) in positions.iter().enumerate() {
                items[*position] = Some(match &answered {
                    Some(list) => list[slot].clone(),
                    None => json!({
                        "_index": targets[*position].1,
                        "_id": docs[*position].get("_id").cloned().unwrap_or(Value::Null),
                        "error": {"type": kind, "reason": reason},
                    }),
                });
            }
        }
        let list: Vec<Value> = items.into_iter().flatten().collect();
        Some(json_response(200, &json!({"docs": list})))
    }

    async fn msearch_split(&self, ctx: &HttpRequestContext) -> Option<Response<FullBytesBody>> {
        let text = std::str::from_utf8(&ctx.body).ok()?;
        let lines: Vec<&str> = text.lines().collect();
        let mut pairs: Vec<(&str, &str)> = Vec::new();
        let mut at = 0;
        while at < lines.len() {
            if lines[at].trim().is_empty() && at + 1 >= lines.len() {
                break;
            }
            pairs.push((lines[at], *lines.get(at + 1)?));
            at += 2;
        }
        if pairs.is_empty() {
            return None;
        }
        let path_index = ctx.matched.param("index").map(str::to_owned);
        enum Route {
            Node(NodeId),
            Across(Vec<IndexCopies>, Value),
        }
        let mut routes: Vec<Route> = Vec::with_capacity(pairs.len());
        {
            let state = self.core.state();
            for (header, body) in &pairs {
                let header: Value = if header.trim().is_empty() {
                    json!({})
                } else {
                    serde_json::from_str(header).ok()?
                };
                let names = match header.get("index") {
                    Some(value) => index_names(value),
                    None => path_index
                        .iter()
                        .flat_map(|p| index_names(&json!(p)))
                        .collect(),
                };
                let expr = (!names.is_empty()).then(|| names.join(","));
                routes.push(match self.serving(&state, expr.as_deref()) {
                    Serving::One(node) => Route::Node(node),
                    Serving::Nobody(copies) => Route::Across(
                        copies,
                        if body.trim().is_empty() {
                            json!({})
                        } else {
                            serde_json::from_str(body).ok()?
                        },
                    ),
                });
            }
        }
        if routes
            .iter()
            .all(|r| matches!(r, Route::Node(n) if n == self.me()))
        {
            return None;
        }
        let base = node_request(ctx, Self::call_timeout(Instant::now() + READ_WAIT));
        let mut groups: BTreeMap<NodeId, Vec<usize>> = BTreeMap::new();
        for (position, route) in routes.iter().enumerate() {
            if let Route::Node(node) = route {
                groups.entry(node.clone()).or_default().push(position);
            }
        }
        let mut requests = Vec::new();
        for (node, positions) in &groups {
            let mut body = String::new();
            for p in positions {
                body.push_str(pairs[*p].0);
                body.push('\n');
                body.push_str(pairs[*p].1);
                body.push('\n');
            }
            let mut request = base.clone();
            request.method = "POST".to_owned();
            request.headers = json_headers(&base, "application/x-ndjson");
            request.body = body.into_bytes().into();
            requests.push((node.clone(), request));
        }
        // Only the parameters that shape the answer go on to the searches over several nodes;
        // at most `MAX_CONCURRENT_SEARCHES` of them run at the same time.
        let answer_query = ctx
            .uri
            .query()
            .unwrap_or("")
            .split('&')
            .filter(|pair| {
                matches!(
                    pair.split_once('=').map_or(*pair, |(k, _)| k),
                    "rest_total_hits_as_int" | "typed_keys"
                )
            })
            .collect::<Vec<_>>()
            .join("&");
        let permits = Arc::new(tokio::sync::Semaphore::new(MAX_CONCURRENT_SEARCHES));
        let mut cross = JoinSet::new();
        for (position, route) in routes.iter().enumerate() {
            if let Route::Across(copies, body) = route {
                let (core, base) = (Arc::clone(&self.core), base.clone());
                let (copies, body) = (copies.clone(), body.clone());
                let (permits, query) = (Arc::clone(&permits), answer_query.clone());
                cross.spawn(async move {
                    let _permit = permits.acquire_owned().await;
                    let merged =
                        run_across(&core, Kind::Search, &base, &query, &body, &copies).await;
                    (position, merged)
                });
            }
        }
        let results = call_all(&self.core, requests).await;
        let mut items: Vec<Option<Vec<u8>>> = vec![None; pairs.len()];
        let mut took = 0u64;
        for ((_, positions), result) in groups.iter().zip(results) {
            let answered: Option<Vec<&[u8]>> = match &result {
                Ok(answer) if (200..300).contains(&answer.status) => {
                    extract_msearch_responses(&answer.body)
                        .map(|(t, list)| {
                            took = took.max(t);
                            list
                        })
                        .filter(|list| list.len() == positions.len())
                }
                _ => None,
            };
            let (kind, reason) = match &result {
                Ok(answer) => error_of(&String::from_utf8_lossy(&answer.body)),
                Err(err) => failure_of(err),
            };
            for (slot, position) in positions.iter().enumerate() {
                let bytes = match &answered {
                    Some(list) => list[slot].to_vec(),
                    None => {
                        serde_json::to_vec(&error_item(503, &kind, &reason)).unwrap_or_default()
                    }
                };
                items[*position] = Some(bytes);
            }
        }
        while let Some(joined) = cross.join_next().await {
            let Ok((position, merged)) = joined else {
                continue;
            };
            items[position] = Some(match merged {
                Ok((mut value, order)) => {
                    took = took.max(value.get("took").and_then(Value::as_u64).unwrap_or(0));
                    if let Some(object) = value.as_object_mut() {
                        object.insert("status".to_owned(), json!(200));
                    }
                    order.to_json_bytes(&value)
                }
                Err((status, value)) => {
                    let error = value.get("error").cloned().unwrap_or_else(|| json!({}));
                    serde_json::to_vec(&json!({"error": error, "status": status}))
                        .unwrap_or_default()
                }
            });
        }
        let mut out = format!("{{\"took\":{took},\"responses\":[").into_bytes();
        let mut first = true;
        for item in items.into_iter().flatten() {
            if !first {
                out.push(b',');
            }
            first = false;
            out.extend_from_slice(&item);
        }
        out.extend_from_slice(b"]}");
        Some(raw_json_response(200, out))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn n(name: &str) -> NodeId {
        NodeId::new(name).expect("node id")
    }

    fn copies(name: &str, in_sync: &[&str]) -> IndexCopies {
        IndexCopies {
            name: name.to_owned(),
            primary: in_sync.first().map(|s| n(s)),
            in_sync: in_sync.iter().map(|s| n(s)).collect(),
            recovering: Vec::new(),
        }
    }

    #[test]
    fn every_index_goes_to_a_node_that_holds_it() {
        let indices = [
            copies("a", &["n1"]),
            copies("b", &["n2", "n3"]),
            copies("c", &["n3"]),
        ];
        let order = [n("n1"), n("n2"), n("n3")];
        let (parts, missing) = assign_parts(&indices, &n("n1"), &order, |_| true);
        assert!(missing.is_empty());
        let mut seen: Vec<&str> = parts
            .iter()
            .flat_map(|p| p.indices.iter().map(String::as_str))
            .collect();
        seen.sort_unstable();
        assert_eq!(seen, ["a", "b", "c"]);
        // n3 holds both b and c, so it takes them first; n1 keeps a.
        assert_eq!(parts[0].node, n("n3"));
        assert_eq!(parts.len(), 2);
    }

    #[test]
    fn an_index_without_a_usable_node_is_reported() {
        let indices = [copies("a", &["n1"]), copies("b", &["n2"])];
        let order = [n("n1"), n("n2")];
        let (parts, missing) = assign_parts(&indices, &n("n1"), &order, |node| *node != n("n2"));
        assert_eq!(parts.len(), 1);
        assert_eq!(missing, ["b"]);
    }

    #[test]
    fn parameters_are_dropped_by_name() {
        assert_eq!(
            without_params("size=5&from=2&q=x", &["from", "size"]),
            "q=x"
        );
        assert_eq!(without_params("", &["from"]), "");
    }

    #[test]
    fn msearch_single_node_responses_keep_raw_key_order() {
        let raw = br#"{"took":7,"responses":[{"aggregations":{"h":{"buckets":{"4.0":{"doc_count":1},"2.0":{"doc_count":3},"0.0":{"doc_count":2}}}},"status":200},{"hits":{"total":{"value":0}}}]}"#;
        let (took, items) = extract_msearch_responses(raw).expect("parsed");
        assert_eq!(took, 7);
        assert_eq!(items.len(), 2);
        let first = std::str::from_utf8(items[0]).expect("utf8");
        let p4 = first.find("\"4.0\"").expect("4.0");
        let p2 = first.find("\"2.0\"").expect("2.0");
        let p0 = first.find("\"0.0\"").expect("0.0");
        assert!(p4 < p2 && p2 < p0, "order lost in {first}");
    }
}
