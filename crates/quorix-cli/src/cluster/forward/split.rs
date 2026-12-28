//! Requests over indices that no single node holds completely: the request is cut by node,
//! the nodes answer at the same time and the answers are put together in the order of the
//! request. A part that fails gives the error of its own items only.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Duration;

use quorix_common::{ClusterState, NodeId};
use quorix_http::cluster_service::{NodeHttpRequest, NodeHttpResponse};
use quorix_http::{FullBytesBody, HttpRequestContext, Response, error_response};
use quorix_transport::NodeCallError;
use serde_json::{Value, json};
use tokio::task::JoinSet;
use tokio::time::Instant;

use super::http_parts::{node_request, percent_encode, to_response};
use super::merge::{avg_as_stats, merge_count, merge_field_caps, merge_search};
use super::placement::{
    IndexCopies, ReadChoice, SearchPreference, UnitTarget, copies_of, filters_for_indices,
    has_alias_filter, only_nodes_error, parse_preference_checked, pick_read_node,
    selector_predicate, unit_copies_of, unit_targets_for,
};
use super::steps::Search;
use super::{ForwardingHandler, READ_WAIT, call_node_http, error_of, is_present};
use crate::cluster::core::ClusterCore;
use crate::cluster::wire::{MAX_HTTP_ANSWER, call_error};

/// Most searches of one `_msearch` that run over several nodes at the same time.
const MAX_CONCURRENT_SEARCHES: usize = 10;

/// The requests that are cut by index.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Search,
    Count,
    FieldCaps,
    ValidateQuery,
}

impl Kind {
    fn suffix(self) -> &'static str {
        match self {
            Kind::Search => "_search",
            Kind::Count => "_count",
            Kind::FieldCaps => "_field_caps",
            Kind::ValidateQuery => "_validate/query",
        }
    }
}

/// Indices (and optional physical shard units for split indices) that one node answers for,
/// together with their per-index alias/routing filters. `filters` is private so no caller can
/// construct a `Part` without supplying filters.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Part {
    pub(super) node: NodeId,
    pub(super) indices: Vec<String>,
    /// Selected units per split index (empty for whole indices).
    pub(super) units: BTreeMap<String, Vec<u32>>,
    /// Per-index alias/routing filters scoped to `indices`.
    filters: BTreeMap<String, Vec<String>>,
}

impl Part {
    pub(super) fn new(
        node: NodeId,
        indices: Vec<String>,
        units: BTreeMap<String, Vec<u32>>,
        index_filters: &BTreeMap<String, Vec<String>>,
    ) -> Self {
        let filters = filters_for_indices(&indices, index_filters);
        Self {
            node,
            indices,
            units,
            filters,
        }
    }

    pub(super) fn from_unit_part(part: super::placement::UnitPart) -> Self {
        Self {
            node: part.node,
            indices: part.indices,
            units: part.units,
            filters: part.filters,
        }
    }

    pub(super) fn filters(&self) -> &BTreeMap<String, Vec<String>> {
        &self.filters
    }

    pub(super) fn unit_count(&self) -> u64 {
        self.indices
            .iter()
            .map(|name| match self.units.get(name) {
                Some(list) => list.len() as u64,
                None => 1,
            })
            .sum()
    }
}

fn serves(node: &NodeId, index: &IndexCopies) -> bool {
    index.is_unplaced() || index.in_sync.contains(node)
}

/// Gives every index to a node that holds an in-sync copy of it, with as few nodes as the
/// greedy choice finds; `me` goes first. The second value names the indices that no usable
/// node serves.
pub(super) fn assign_parts(
    copies: &[IndexCopies],
    index_filters: &BTreeMap<String, Vec<String>>,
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
        for node in candidates.iter().filter(|n| usable(n)) {
            let count = remaining.iter().filter(|c| serves(node, c)).count();
            if count > best.map_or(0, |(n, _)| n) {
                best = Some((count, node));
            }
        }
        let Some((_, node)) = best else {
            break;
        };
        let (take, keep): (Vec<_>, Vec<_>) = remaining.into_iter().partition(|c| serves(node, c));
        let indices: Vec<String> = take.iter().map(|c| c.name.clone()).collect();
        parts.push(Part::new(
            node.clone(),
            indices,
            BTreeMap::new(),
            index_filters,
        ));
        remaining = keep;
    }
    (parts, remaining.iter().map(|c| c.name.clone()).collect())
}

/// `query` without the parameters named in `drop`.
pub(super) fn without_params(query: &str, drop: &[&str]) -> String {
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

/// Drops headers that no node reads from an asynchronous search, so that they are not held in
/// memory until it finishes. All others stay: which ones carry credentials depends on the
/// configured authentication, and a node that misses one would see another user or none.
fn drop_unused_headers(headers: &mut Vec<(String, String)>) {
    headers.retain(|(name, _)| {
        !["cookie", "user-agent", "referer", "origin"]
            .iter()
            .any(|unused| name.eq_ignore_ascii_case(unused))
    });
}

/// The parameters that the header line of an `_msearch` item carries.
fn header_params(header: &Value) -> BTreeMap<String, String> {
    [
        "ignore_unavailable",
        "allow_no_indices",
        "expand_wildcards",
        "routing",
        "preference",
        "allow_partial_search_results",
        "search_type",
        "request_cache",
        "ccs_minimize_roundtrips",
    ]
    .into_iter()
    .filter_map(|key| {
        let text = match header.get(key)? {
            Value::String(text) => text.clone(),
            other => other.to_string(),
        };
        Some((key.to_owned(), text))
    })
    .collect()
}

/// Merges outer `_msearch` URL parameters with per-item header parameters; header wins.
fn msearch_item_params(
    outer: &BTreeMap<String, String>,
    header: &Value,
) -> BTreeMap<String, String> {
    let mut merged = outer.clone();
    merged.remove("max_concurrent_searches");
    merged.extend(header_params(header));
    merged
}

/// Merges `_validate/query` responses from multiple nodes into a deterministic combined response.
fn merge_validate_query(answers: &[Value], order: &[String], failed_shards: u64) -> Value {
    let mut total = failed_shards;
    let mut successful = 0u64;
    let mut failed = failed_shards;
    let mut valid = failed_shards == 0;
    let mut first_error: Option<Value> = None;
    let mut explanations: Vec<Value> = Vec::new();
    for answer in answers {
        if let Some(shards) = answer.get("_shards") {
            total = total.saturating_add(shards.get("total").and_then(Value::as_u64).unwrap_or(0));
            successful = successful.saturating_add(
                shards
                    .get("successful")
                    .and_then(Value::as_u64)
                    .unwrap_or(0),
            );
            failed =
                failed.saturating_add(shards.get("failed").and_then(Value::as_u64).unwrap_or(0));
        }
        if answer.get("valid").and_then(Value::as_bool) != Some(true) {
            valid = false;
        }
        if first_error.is_none()
            && let Some(err) = answer.get("error")
        {
            first_error = Some(err.clone());
        }
        if let Some(list) = answer.get("explanations").and_then(Value::as_array) {
            explanations.extend(list.iter().cloned());
        }
    }
    explanations.sort_by_key(|exp| {
        let idx = exp
            .get("index")
            .and_then(Value::as_str)
            .and_then(|name| order.iter().position(|n| n == name))
            .unwrap_or(usize::MAX);
        let shard = exp.get("shard").and_then(Value::as_u64).unwrap_or(0);
        (idx, shard)
    });
    let mut out = serde_json::Map::new();
    if valid || !explanations.is_empty() || failed_shards > 0 || total > 0 {
        out.insert(
            "_shards".to_owned(),
            json!({"total": total, "successful": successful, "failed": failed}),
        );
    }
    out.insert("valid".to_owned(), Value::Bool(valid));
    if let Some(err) = first_error {
        out.insert("error".to_owned(), err);
    }
    if !explanations.is_empty() {
        out.insert("explanations".to_owned(), Value::Array(explanations));
    }
    Value::Object(out)
}

/// Extracts `took` and the raw JSON byte slice of each item in top-level `"responses"` without
/// re-serializing through `serde_json::Value`, keeping keyed bucket order intact.
fn extract_msearch_responses(body: &[u8]) -> Option<(u64, Vec<&[u8]>)> {
    #[derive(serde::Deserialize)]
    struct MsearchReply<'a> {
        #[serde(default)]
        took: u64,
        #[serde(borrow)]
        responses: Vec<&'a serde_json::value::RawValue>,
    }

    let reply: MsearchReply<'_> = serde_json::from_slice(body).ok()?;
    Some((
        reply.took,
        reply
            .responses
            .into_iter()
            .map(|item| item.get().as_bytes())
            .collect(),
    ))
}

fn error_item(status: u16, kind: &str, reason: &str) -> Value {
    json!({"error": {"type": kind, "reason": reason}, "status": status})
}

pub(super) fn raw_json_response(status: u16, body: Vec<u8>) -> Response<FullBytesBody> {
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

pub(super) fn json_response(status: u16, body: &Value) -> Response<FullBytesBody> {
    raw_json_response(status, serde_json::to_vec(body).unwrap_or_default())
}

fn failed_to_error((status, value): (u16, Value)) -> quorix_common::QuorixError {
    let error = value.get("error");
    let error_type = error
        .and_then(|e| e.get("type"))
        .and_then(Value::as_str)
        .unwrap_or("search_phase_execution_exception")
        .to_owned();
    let reason = error
        .and_then(|e| e.get("reason"))
        .and_then(Value::as_str)
        .unwrap_or("search failed")
        .to_owned();
    if error_type == "index_closed_exception"
        && let Some(index) = error.and_then(|e| e.get("index")).and_then(Value::as_str)
    {
        return quorix_common::QuorixError::IndexClosed {
            index: index.to_owned(),
            index_uuid: error
                .and_then(|e| e.get("index_uuid"))
                .and_then(Value::as_str)
                .unwrap_or("_na_")
                .to_owned(),
        };
    }
    quorix_common::QuorixError::Typed {
        status,
        error_type,
        reason,
        caused_by: None,
    }
}

fn failure_of(err: &NodeCallError) -> (String, String) {
    (err.error_type.clone(), err.reason.clone())
}

/// Adds `len` to `used` when the total stays within `limit`.
fn track_answer_bytes(used: &mut usize, len: usize, limit: usize) -> bool {
    match used.checked_add(len) {
        Some(total) if total <= limit => {
            *used = total;
            true
        }
        _ => false,
    }
}

/// Calls every request at the same time; the answers come in the order of the requests.
pub(super) async fn call_all(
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
    let mut used = 0usize;
    while let Some(joined) = set.join_next().await {
        if let Ok((slot, result)) = joined {
            out[slot] = Some(match result {
                Ok(answer)
                    if !track_answer_bytes(&mut used, answer.body.len(), MAX_HTTP_ANSWER) =>
                {
                    Err(NodeCallError::new(
                        503,
                        "circuit_breaking_exception",
                        "the combined answers of the nodes exceed the memory limit",
                        true,
                    ))
                }
                other => other,
            });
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

/// Refuses a fallback part carrying alias filters when its target node runs an older version.
fn fallback_filters_allowed(filtered_on_older_peer: bool) -> Result<(), (u16, Value)> {
    if filtered_on_older_peer {
        Err(refuse(
            "a filtered alias cannot be used over indices on nodes running an older version",
        ))
    } else {
        Ok(())
    }
}

/// Refuses an `_msearch` fallback to `run_across` when a search pipeline would run once per node.
fn msearch_fallback_pipeline(
    params: &BTreeMap<String, String>,
    body: &Value,
    default_pipeline: Option<&str>,
) -> Result<(), (u16, Value)> {
    let requested = params
        .get("search_pipeline")
        .map(String::as_str)
        .or_else(|| body.get("search_pipeline").and_then(Value::as_str))
        .or(default_pipeline);
    if requested.is_some_and(|id| !id.is_empty() && id != "_none") {
        return Err(refuse(
            "a search pipeline cannot be used in _msearch when the search cannot run in steps across nodes",
        ));
    }
    Ok(())
}

/// Time left before `deadline`, or `None` once it has been reached.
fn remaining_budget(deadline: Instant, now: Instant) -> Option<Duration> {
    deadline
        .checked_duration_since(now)
        .filter(|d| !d.is_zero())
}

fn msearch_deadline_error() -> (u16, Value) {
    (
        503,
        error_item(
            503,
            "search_phase_execution_exception",
            "msearch deadline exceeded",
        ),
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

fn resolve_filters_for(
    engine: &quorix_http::SingleNodeEngine,
    expr: Option<&str>,
    params: &BTreeMap<String, String>,
) -> Result<BTreeMap<String, Vec<String>>, (u16, Value)> {
    let ignore = params
        .get("ignore_unavailable")
        .is_some_and(|v| v != "false");
    let allow = params.get("allow_no_indices").is_none_or(|v| v != "false");
    let mut resolved = engine
        .resolve_search_targets(expr, ignore, allow)
        .map_err(|err| {
            super::steps::error_body(err.status_code(), err.error_type(), &err.to_string())
        })?;
    engine
        .restrict_search_routing(&mut resolved, expr, params)
        .map_err(|err| {
            super::steps::error_body(err.status_code(), err.error_type(), &err.to_string())
        })?;
    Ok(resolved.index_filters)
}

fn resolve_field_caps_filters(
    state: &ClusterState,
    expr: Option<&str>,
) -> BTreeMap<String, Vec<String>> {
    quorix_index::resolve_targets(
        state,
        expr,
        quorix_index::TargetOptions {
            ignore_unavailable: false,
            allow_no_indices: true,
        },
    )
    .map(|r| r.index_filters)
    .unwrap_or_default()
}

/// Runs a search, count, field caps or validate query request over `parts`, attaching
/// `x-quorix-search-units` for split unit parts and `x-quorix-index-filters` when alias/routing
/// filters are active, and merges the answers.
#[allow(clippy::too_many_arguments)]
async fn run_across_parts(
    core: &Arc<ClusterCore>,
    kind: Kind,
    base: &NodeHttpRequest,
    query: &str,
    body: &Value,
    order: &[String],
    parts: Vec<Part>,
    missing: Vec<(String, u32)>,
    has_filters: bool,
) -> Merged {
    if let Some(reason) = unsupported(kind, body, query) {
        return Err(refuse(&reason));
    }
    if parts.is_empty() {
        return Err((
            503,
            json!({"error": {"type": "search_phase_execution_exception",
                "reason": "all shards failed: no node holds a copy of the indices"}, "status": 503}),
        ));
    }
    if has_filters {
        let state = core.state();
        let old_peer = parts.iter().any(|part| {
            !part.filters().is_empty() && !super::steps::speaks_steps(&state, &part.node)
        });
        fallback_filters_allowed(old_peer)?;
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
    let has_body = !matches!(kind, Kind::Count | Kind::ValidateQuery)
        || body.as_object().is_some_and(|o| !o.is_empty());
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
        request.headers.retain(|(k, _)| {
            !k.eq_ignore_ascii_case(quorix_http::remote_search::UNITS_HEADER)
                && !k.eq_ignore_ascii_case(quorix_http::remote_search::FILTERS_HEADER)
        });
        if has_filters {
            let encoded = quorix_http::remote_search::encode_index_filters(part.filters())
                .map_err(|err| {
                    super::steps::error_body(err.status_code(), err.error_type(), &err.to_string())
                })?;
            request.headers.push((
                quorix_http::remote_search::FILTERS_HEADER.to_owned(),
                encoded,
            ));
        }
        if !part.units.is_empty()
            && let Ok(encoded) = serde_json::to_string(&part.units)
        {
            request
                .headers
                .push((quorix_http::remote_search::UNITS_HEADER.to_owned(), encoded));
        }
        request.body = if has_body {
            serde_json::to_vec(&node_body).unwrap_or_default().into()
        } else {
            Default::default()
        };
        requests.push((part.node.clone(), request));
    }
    let results = call_all(core, requests).await;
    let mut answers: Vec<Value> = Vec::new();
    let mut answer_units: Vec<BTreeMap<String, Vec<u32>>> = Vec::new();
    let mut failures: Vec<Value> = Vec::new();
    let mut failed_shards = 0u64;
    let mut failed_answer: Option<(u16, Value)> = None;
    let mut fail_part = |part: &Part, kind: &str, reason: &str| {
        for index in &part.indices {
            match part.units.get(index) {
                Some(list) => {
                    for &shard in list {
                        failed_shards += 1;
                        failures.push(json!({"shard": shard, "index": index,
                            "node": part.node.as_str(),
                            "reason": {"type": kind, "reason": reason}}));
                    }
                }
                None => {
                    failed_shards += 1;
                    failures.push(json!({"shard": 0, "index": index,
                        "node": part.node.as_str(),
                        "reason": {"type": kind, "reason": reason}}));
                }
            }
        }
    };
    for (part, result) in parts.iter().zip(results) {
        match result {
            Ok(answer) if (200..300).contains(&answer.status) => {
                match serde_json::from_slice::<Value>(&answer.body) {
                    Ok(value) => {
                        answers.push(value);
                        answer_units.push(part.units.clone());
                    }
                    Err(_) => fail_part(
                        part,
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
                fail_part(part, &t, &r);
            }
        }
    }
    for (index, shard) in &missing {
        failed_shards += 1;
        failures.push(json!({"shard": shard, "index": index, "node": null,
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
        Kind::Search => merge_search(
            &answers,
            &answer_units,
            order,
            body,
            query,
            &failures,
            failed_shards,
        )
        .map_err(|reason| refuse(&reason)),
        Kind::Count => Ok((
            merge_count(&answers, &failures, failed_shards),
            super::merge::BucketOrder::default(),
        )),
        Kind::FieldCaps => Ok((
            merge_field_caps(&answers),
            super::merge::BucketOrder::default(),
        )),
        Kind::ValidateQuery => Ok((
            merge_validate_query(&answers, order, failed_shards),
            super::merge::BucketOrder::default(),
        )),
    }
}

/// Runs a search, count or field caps request over the indices of `copies`, each on a node that
/// holds it, and merges the answers.
#[allow(clippy::too_many_arguments)]
async fn run_across(
    core: &Arc<ClusterCore>,
    kind: Kind,
    base: &NodeHttpRequest,
    query: &str,
    body: &Value,
    copies: &[IndexCopies],
    index_filters: &BTreeMap<String, Vec<String>>,
    params: &BTreeMap<String, String>,
    rotate: usize,
) -> Merged {
    let (_, preference) = parse_preference_checked(params.get("preference").map(String::as_str))
        .map_err(|err| {
            super::steps::error_body(err.status_code(), err.error_type(), &err.formatted_reason())
        })?;
    let me = core.node_id.clone();
    let local_fresh =
        crate::cluster::write_gate::local_fresh_for(core, &preference, Instant::now() + READ_WAIT)
            .await;
    let manager = core.leader_id();
    let order: Vec<String> = copies.iter().map(|c| c.name.clone()).collect();
    let (parts, missing_units) = if preference == SearchPreference::Default {
        let state = core.state();
        let (parts, missing) = assign_parts(copies, index_filters, &me, &state.data_order, |n| {
            if n == &me {
                local_fresh
            } else {
                is_present(&state, n)
            }
        });
        let (parts, missing) = if !missing.is_empty() && is_present(&state, &me) {
            assign_parts(copies, index_filters, &me, &state.data_order, |n| {
                is_present(&state, n)
            })
        } else {
            (parts, missing)
        };
        (parts, missing.into_iter().map(|name| (name, 0)).collect())
    } else {
        let state = core.state();
        let (targets, _) = unit_targets_for(&state, &order, &BTreeMap::new());
        let match_node = selector_predicate(&state, &me, manager.as_ref());
        let (unit_parts, missing) = super::placement::assign_unit_parts(
            &targets,
            index_filters,
            &me,
            &state.data_order,
            rotate,
            &preference,
            |n| {
                if n == &me {
                    local_fresh
                } else {
                    is_present(&state, n)
                }
            },
            &match_node,
        );
        let (unit_parts, missing) = if !missing.is_empty()
            && !matches!(
                preference,
                SearchPreference::OnlyLocal | SearchPreference::SearchReplica
            )
            && is_present(&state, &me)
        {
            super::placement::assign_unit_parts(
                &targets,
                index_filters,
                &me,
                &state.data_order,
                rotate,
                &preference,
                |n| is_present(&state, n),
                &match_node,
            )
        } else {
            (unit_parts, missing)
        };
        if let SearchPreference::OnlyNodes(selectors) = &preference
            && !missing.is_empty()
        {
            return Err(super::steps::error_body(
                400,
                "illegal_argument_exception",
                &only_nodes_error(selectors, &missing[0].0, missing[0].1),
            ));
        }
        (
            unit_parts.into_iter().map(Part::from_unit_part).collect(),
            missing,
        )
    };
    run_across_parts(
        core,
        kind,
        base,
        query,
        body,
        &order,
        parts,
        missing_units,
        !index_filters.is_empty(),
    )
    .await
}

/// What serves a read of some indices under a request's `preference`.
enum Serving {
    /// One node holds an eligible copy of every target.
    One(NodeId),
    /// No single node holds every target.
    Nobody(Vec<IndexCopies>),
    /// Preference is invalid or no eligible copy satisfies it.
    Failed(u16, String, String),
}

/// Merges per-node `_mtermvectors` replies for `"ids"` queries: first `found: true` wins,
/// otherwise the first item with `"error"`, otherwise the first `found: false` reply.
fn merge_mtermvectors_ids(lists: Vec<Vec<Value>>, id_count: usize) -> Vec<Value> {
    let mut merged = Vec::with_capacity(id_count);
    for slot in 0..id_count {
        let mut found = None;
        let mut first_err = None;
        let mut first_miss = None;
        for list in &lists {
            let entry = &list[slot];
            if entry.get("found").and_then(Value::as_bool) == Some(true) {
                found = Some(entry.clone());
                break;
            }
            if entry.get("error").is_some() && first_err.is_none() {
                first_err = Some(entry.clone());
            }
            if first_miss.is_none() {
                first_miss = Some(entry.clone());
            }
        }
        merged.push(found.or(first_err).or(first_miss).unwrap_or(Value::Null));
    }
    merged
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
    fn local_fresh(&self) -> bool {
        let lease = Duration::from_millis(self.core.settings.raft_timing.election_timeout_max_ms);
        self.core.is_caught_up()
            && crate::cluster::write_gate::check_lease(&self.core, lease).is_ok()
    }

    async fn resolve_local_fresh(&self, params: &BTreeMap<String, String>) -> bool {
        match parse_preference_checked(params.get("preference").map(String::as_str)) {
            Ok((_, preference)) => {
                crate::cluster::write_gate::local_fresh_for(
                    &self.core,
                    &preference,
                    Instant::now() + READ_WAIT,
                )
                .await
            }
            Err(_) => self.local_fresh(),
        }
    }

    fn serving_with_fresh(
        &self,
        state: &ClusterState,
        expr: Option<&str>,
        params: &BTreeMap<String, String>,
        local_fresh: bool,
    ) -> Serving {
        let (selected_shards, preference) =
            match parse_preference_checked(params.get("preference").map(String::as_str)) {
                Ok(parsed) => parsed,
                Err(err) => {
                    return Serving::Failed(
                        err.status_code(),
                        err.error_type().to_owned(),
                        err.formatted_reason().into_owned(),
                    );
                }
            };
        let copies = copies_of(state, expr);
        if copies.is_empty() {
            return Serving::One(self.me().clone());
        }
        let order: Vec<String> = copies.iter().map(|c| c.name.clone()).collect();
        let selected_map: BTreeMap<String, BTreeSet<u32>> = match selected_shards {
            Some(ref shards) => order
                .iter()
                .map(|name| (name.clone(), shards.clone()))
                .collect(),
            None => BTreeMap::new(),
        };
        let (targets, _) = unit_targets_for(state, &order, &selected_map);
        let rotate = self.rotate.fetch_add(1, Ordering::Relaxed);
        let manager = self.core.leader_id();
        match pick_read_node(
            state,
            self.me(),
            manager.as_ref(),
            &targets,
            rotate,
            &preference,
            local_fresh,
            |n| is_present(state, n),
            &[],
        ) {
            ReadChoice::One(node) => Serving::One(node),
            ReadChoice::Spread => Serving::Nobody(copies),
            ReadChoice::Failed(status, kind, reason) => {
                Serving::Failed(status, kind.to_owned(), reason)
            }
        }
    }

    /// Runs `_search`, `_count`, or `_field_caps` that includes remote cluster targets.
    /// Authorizes the full expression first, keeps remote-only or local-owned requests on this
    /// node, and otherwise fetches the local indices via cluster forwarding side by side with
    /// remote HTTP(S) calls.
    pub(super) async fn read_with_remotes(
        &self,
        mut ctx: HttpRequestContext,
        expr: Option<String>,
    ) -> Response<FullBytesBody> {
        if let Err(denied) = quorix_http::authorize_request(&self.engine, &mut ctx) {
            return quorix_http::error_response(&denied);
        }
        let group = ctx.matched.route.operation_group;
        if group == "create_pit" {
            return self.create_pit_with_remotes(ctx, expr).await;
        }
        let kind = match group {
            "search" => Kind::Search,
            "count" => Kind::Count,
            "field_caps" => Kind::FieldCaps,
            _ => return self.run_local(ctx, None).await,
        };
        let params = ctx.query.extra.clone();
        let parse_flag = |key: &str, default: bool| -> quorix_common::QuorixResult<bool> {
            match params.get(key).map(String::as_str) {
                None => Ok(default),
                Some("" | "true") => Ok(true),
                Some("false") => Ok(false),
                Some(other) => Err(quorix_common::QuorixError::IllegalArgument {
                    reason: format!(
                        "Failed to parse value [{other}] as only [true] or [false] are allowed for parameter [{key}]"
                    ),
                }),
            }
        };
        let (ignore, allow) = match (
            parse_flag("ignore_unavailable", false),
            parse_flag("allow_no_indices", true),
        ) {
            (Ok(ignore), Ok(allow)) => (ignore, allow),
            (Err(err), _) | (_, Err(err)) => return quorix_http::error_response(&err),
        };
        let split = match quorix_http::remote_clusters::split_targets(
            self.engine.remote_clusters(),
            expr.as_deref(),
            ignore,
            allow,
        ) {
            Ok(split) => split,
            Err(err) => return quorix_http::error_response(&err),
        };
        let has_scroll = kind == Kind::Search && params.contains_key("scroll");
        let local_stays_here = if !split.has_local {
            true
        } else {
            let local_fresh = self.resolve_local_fresh(&params).await;
            let state = self.core.state();
            match self.serving_with_fresh(&state, split.local_expr.as_deref(), &params, local_fresh)
            {
                Serving::One(ref n) => n == self.me(),
                Serving::Nobody(_) => false,
                Serving::Failed(status, kind, reason) => {
                    let (_, value) = super::steps::error_body(status, &kind, &reason);
                    return json_response(status, &value);
                }
            }
        };
        if split.remotes.is_empty() || (!has_scroll && local_stays_here) {
            return self.run_local(ctx, None).await;
        }
        let base = node_request(&ctx, Self::call_timeout(Instant::now() + READ_WAIT));
        let runner = Arc::new(ForwardingHandler {
            inner: Arc::clone(&self.inner),
            core: Arc::clone(&self.core),
            engine: Arc::clone(&self.engine),
            rotate: std::sync::atomic::AtomicUsize::new(0),
            ids: quorix_index::FlakeIdGenerator::system(),
        });
        let sec = ctx.security_context.clone();
        let body = ctx.effective_body.to_vec();
        let engine = Arc::clone(&self.engine);
        let sec_search = sec.clone();
        let sec_count = sec.clone();
        let sec_caps = sec.clone();
        let result = match kind {
            Kind::Search => {
                let runner_fn = Arc::clone(&runner);
                let base_fn = base.clone();
                let runner_clear = Arc::clone(&runner);
                let base_clear = base.clone();
                let local_clear: quorix_http::remote_clusters::LocalClearFn =
                    Arc::new(move |local_id| {
                        let runner = Arc::clone(&runner_clear);
                        let base = base_clear.clone();
                        Box::pin(async move {
                            runner.clear_local_scroll_id(&base, &local_id).await;
                        })
                    });
                let me_str = self.me().as_str().to_owned();
                quorix_http::remote_clusters::execute_search_with_options(
                    &engine,
                    &split,
                    expr.as_deref(),
                    &body,
                    &params,
                    &sec,
                    None,
                    self.core.has_cluster().then_some(me_str.as_str()),
                    move |local_expr, fwd_body, fwd_params| {
                        let runner = Arc::clone(&runner_fn);
                        let base = base_fn.clone();
                        let sec = sec_search.clone();
                        async move {
                            call_local_kind(
                                &runner,
                                kind,
                                &base,
                                local_expr,
                                fwd_body,
                                fwd_params,
                                Some(&sec),
                            )
                            .await
                        }
                    },
                    Some(local_clear),
                )
                .await
            }
            Kind::Count => {
                quorix_http::remote_clusters::execute_count_with_local(
                    &engine,
                    &split,
                    &body,
                    &params,
                    &sec,
                    move |local_expr, fwd_body, fwd_params| {
                        let runner = Arc::clone(&runner);
                        let base = base.clone();
                        let sec = sec_count.clone();
                        async move {
                            call_local_kind(
                                &runner,
                                kind,
                                &base,
                                local_expr,
                                fwd_body,
                                fwd_params,
                                Some(&sec),
                            )
                            .await
                        }
                    },
                )
                .await
            }
            Kind::FieldCaps => {
                quorix_http::remote_clusters::execute_field_caps_with_local(
                    &engine,
                    &split,
                    &body,
                    &params,
                    &sec,
                    move |local_expr, fwd_body, fwd_params| {
                        let runner = Arc::clone(&runner);
                        let base = base.clone();
                        let sec = sec_caps.clone();
                        async move {
                            call_local_kind(
                                &runner,
                                kind,
                                &base,
                                local_expr,
                                fwd_body,
                                fwd_params,
                                Some(&sec),
                            )
                            .await
                        }
                    },
                )
                .await
            }
            Kind::ValidateQuery => {
                unreachable!("validate_query is not dispatched to remote clusters")
            }
        };
        match result {
            Ok(bytes) => raw_json_response(200, bytes),
            Err(err) => quorix_http::error_response(&err),
        }
    }

    /// Answers `_search`, `_count`, `_field_caps`, `_mget` and `_msearch` that need more than
    /// one node. `None` when one node can answer, which then runs the request as before.
    pub(super) async fn read_split(
        &self,
        ctx: &mut HttpRequestContext,
        expr: Option<&str>,
    ) -> Option<Response<FullBytesBody>> {
        if !self.core.has_cluster() {
            return None;
        }
        match ctx.matched.route.operation_group {
            "search" => self.across(ctx, Kind::Search, expr).await,
            "count" => self.across(ctx, Kind::Count, expr).await,
            "field_caps" => self.across(ctx, Kind::FieldCaps, expr).await,
            "indices.validate_query" => self.across(ctx, Kind::ValidateQuery, expr).await,
            "mget" => self.mget_split(ctx).await,
            "mtermvectors" => self.mtermvectors_split(ctx, expr).await,
            "msearch" => self.msearch_split(ctx).await,
            "search_template" => self.search_template_split(ctx, expr).await,
            "msearch_template" => self.msearch_template_split(ctx, expr).await,
            "rank_eval" => self.rank_eval_split(ctx, expr).await,
            "asynchronous_search.search" => self.async_search_split(ctx, expr).await,
            _ => None,
        }
    }

    async fn async_search_split(
        &self,
        ctx: &HttpRequestContext,
        expr: Option<&str>,
    ) -> Option<Response<FullBytesBody>> {
        let target = expr
            .map(str::to_owned)
            .or_else(|| ctx.query.extra.get("index").cloned());
        let copies = {
            let local_fresh = self.resolve_local_fresh(&ctx.query.extra).await;
            let state = self.core.state();
            match self.serving_with_fresh(&state, target.as_deref(), &ctx.query.extra, local_fresh)
            {
                Serving::One(_) => return None,
                Serving::Nobody(copies) => copies,
                Serving::Failed(status, kind, reason) => {
                    let (_, value) = super::steps::error_body(status, &kind, &reason);
                    return Some(json_response(status, &value));
                }
            }
        };
        let mut base = node_request(ctx, Self::call_timeout(Instant::now() + READ_WAIT));
        drop_unused_headers(&mut base.headers);
        let runner = Arc::new(ForwardingHandler {
            inner: Arc::clone(&self.inner),
            core: Arc::clone(&self.core),
            engine: Arc::clone(&self.engine),
            rotate: std::sync::atomic::AtomicUsize::new(0),
            ids: quorix_index::FlakeIdGenerator::system(),
        });
        let result = quorix_http::submit_async_search(
            &self.engine,
            ctx,
            move |expr, body, mut params, sec| {
                Box::pin(async move {
                    params
                        .entry("batched_reduce_size".to_owned())
                        .or_insert_with(|| "5".to_owned());
                    let search = Search {
                        expr,
                        params,
                        body: body.to_vec(),
                    };
                    if let Some(found) = runner
                        .search_in_steps(&base, &search, &copies, Some(&sec))
                        .await
                    {
                        return found
                            .map(|rendered| rendered.response())
                            .map_err(failed_to_error);
                    }
                    if super::placement::any_split(&runner.core.state(), &copies) {
                        return Err(quorix_common::QuorixError::IllegalArgument {
                            reason: "this asynchronous search cannot be used over a split index \
                                     whose shards live on different nodes"
                                .to_owned(),
                        });
                    }
                    let index_filters =
                        resolve_filters_for(&runner.engine, search.expr.as_deref(), &search.params)
                            .map_err(failed_to_error)?;
                    let parsed: Value = if search.body.trim_ascii().is_empty() {
                        json!({})
                    } else {
                        serde_json::from_slice(&search.body).map_err(|err| {
                            quorix_common::QuorixError::IllegalArgument {
                                reason: err.to_string(),
                            }
                        })?
                    };
                    let query = search
                        .params
                        .iter()
                        .map(|(k, v)| format!("{}={}", percent_encode(k), percent_encode(v)))
                        .collect::<Vec<_>>()
                        .join("&");
                    let rotate = runner.rotate.fetch_add(1, Ordering::Relaxed);
                    run_across(
                        &runner.core,
                        Kind::Search,
                        &base,
                        &query,
                        &parsed,
                        &copies,
                        &index_filters,
                        &search.params,
                        rotate,
                    )
                    .await
                    .map(|(value, order)| order.to_json_bytes(&value))
                    .map_err(failed_to_error)
                })
            },
        )
        .await;
        Some(match result {
            Ok(response) => super::http_parts::prefix_local(
                response,
                super::cursor_ids::IdKind::Async,
                self.me(),
            ),
            Err(err) => quorix_http::error_response(&err),
        })
    }

    async fn across(
        &self,
        ctx: &HttpRequestContext,
        kind: Kind,
        expr: Option<&str>,
    ) -> Option<Response<FullBytesBody>> {
        if kind == Kind::Search
            && let Some(response) = self.pit_search(ctx, expr).await
        {
            return Some(response);
        }
        let (_, preference) =
            match parse_preference_checked(ctx.query.extra.get("preference").map(String::as_str)) {
                Ok(parsed) => parsed,
                Err(err) => return Some(error_response(&err)),
            };
        let local_fresh = crate::cluster::write_gate::local_fresh_for(
            &self.core,
            &preference,
            Instant::now() + READ_WAIT,
        )
        .await;
        let (copies, filtered, has_split) = {
            let state = self.core.state();
            match self.serving_with_fresh(&state, expr, &ctx.query.extra, local_fresh) {
                Serving::One(_) => return None,
                Serving::Nobody(copies) => (
                    copies.clone(),
                    has_alias_filter(&state, expr),
                    super::placement::any_split(&state, &copies),
                ),
                Serving::Failed(status, kind, reason) => {
                    let (_, value) = super::steps::error_body(status, &kind, &reason);
                    return Some(json_response(status, &value));
                }
            }
        };
        let base = node_request(ctx, Self::call_timeout(Instant::now() + READ_WAIT));
        // A count needs the steps for a filtered alias, a split index, or a non-default preference.
        if kind == Kind::Search
            || (kind == Kind::Count
                && (filtered || has_split || preference != SearchPreference::Default))
        {
            let search = Search {
                expr: expr.map(str::to_owned),
                params: ctx.query.extra.clone(),
                body: ctx.effective_body.to_vec(),
            };
            let answer = match kind {
                Kind::Count => {
                    self.count_in_steps(&base, search, &copies, Some(&ctx.security_context))
                        .await
                }
                _ => self
                    .search_in_steps(&base, &search, &copies, Some(&ctx.security_context))
                    .await
                    .map(|found| found.map(|found| found.response())),
            };
            match answer {
                Some(Ok(body)) => return Some(raw_json_response(200, body)),
                Some(Err((status, value))) => return Some(json_response(status, &value)),
                None => {}
            }
        }
        let index_filters = if matches!(kind, Kind::FieldCaps) {
            resolve_field_caps_filters(&self.core.state(), expr)
        } else if matches!(kind, Kind::ValidateQuery) {
            BTreeMap::new()
        } else {
            match resolve_filters_for(&self.engine, expr, &ctx.query.extra) {
                Ok(filters) => filters,
                Err((status, value)) => return Some(json_response(status, &value)),
            }
        };
        let body: Value = if ctx.body.trim_ascii().is_empty() {
            json!({})
        } else {
            serde_json::from_slice(&ctx.body).ok()?
        };
        let query = ctx.uri.query().unwrap_or("").to_owned();
        if kind == Kind::FieldCaps && has_split && body.get("index_filter").is_some() {
            let order: Vec<String> = copies.iter().map(|c| c.name.clone()).collect();
            let rotate = self.rotate.fetch_add(1, Ordering::Relaxed);
            let (parts, missing) = {
                let state = self.core.state();
                let (targets, _) =
                    super::placement::unit_targets_for(&state, &order, &BTreeMap::new());
                let manager = self.core.leader_id();
                let match_node = selector_predicate(&state, self.me(), manager.as_ref());
                super::placement::assign_unit_parts(
                    &targets,
                    &index_filters,
                    self.me(),
                    &state.data_order,
                    rotate,
                    &preference,
                    |n| {
                        if n == self.me() {
                            local_fresh
                        } else {
                            is_present(&state, n)
                        }
                    },
                    &match_node,
                )
            };
            let parts = parts.into_iter().map(Part::from_unit_part).collect();
            return Some(
                match run_across_parts(
                    &self.core,
                    kind,
                    &base,
                    &query,
                    &body,
                    &order,
                    parts,
                    missing,
                    !index_filters.is_empty(),
                )
                .await
                {
                    Ok((value, order)) => raw_json_response(200, order.to_json_bytes(&value)),
                    Err((status, value)) => json_response(status, &value),
                },
            );
        }
        if kind == Kind::ValidateQuery && has_split {
            let order: Vec<String> = copies.iter().map(|c| c.name.clone()).collect();
            let all_shards = query_flag(&query, "all_shards");
            let rotate = self.rotate.fetch_add(1, Ordering::Relaxed);
            let manager = self.core.leader_id();
            let (parts, missing) = {
                let state = self.core.state();
                validate_query_parts(
                    &state,
                    self.me(),
                    manager.as_ref(),
                    rotate,
                    &order,
                    all_shards,
                    &preference,
                    local_fresh,
                )
            };
            if let SearchPreference::OnlyNodes(selectors) = &preference
                && !missing.is_empty()
            {
                let (status, value) = super::steps::error_body(
                    400,
                    "illegal_argument_exception",
                    &only_nodes_error(selectors, &missing[0].0, missing[0].1),
                );
                return Some(json_response(status, &value));
            }
            return Some(
                match run_across_parts(
                    &self.core, kind, &base, &query, &body, &order, parts, missing, false,
                )
                .await
                {
                    Ok((value, order)) => raw_json_response(200, order.to_json_bytes(&value)),
                    Err((status, value)) => json_response(status, &value),
                },
            );
        }
        let copies = if has_split && kind == Kind::FieldCaps {
            let state = self.core.state();
            any_unit_copies(&state, &copies)
        } else {
            copies
        };
        let rotate = self.rotate.fetch_add(1, Ordering::Relaxed);
        Some(
            match run_across(
                &self.core,
                kind,
                &base,
                &query,
                &body,
                &copies,
                &index_filters,
                &ctx.query.extra,
                rotate,
            )
            .await
            {
                Ok((value, order)) => raw_json_response(200, order.to_json_bytes(&value)),
                Err((status, value)) => json_response(status, &value),
            },
        )
    }

    fn with_status(mut bytes: Vec<u8>, status: u16) -> Vec<u8> {
        if bytes.len() > 2 && bytes.last() == Some(&b'}') {
            bytes.pop();
            bytes.extend_from_slice(format!(",\"status\":{status}}}").as_bytes());
        }
        bytes
    }

    async fn search_template_split(
        &self,
        ctx: &HttpRequestContext,
        expr: Option<&str>,
    ) -> Option<Response<FullBytesBody>> {
        let (copies, has_split) = {
            let local_fresh = self.resolve_local_fresh(&ctx.query.extra).await;
            let state = self.core.state();
            match self.serving_with_fresh(&state, expr, &ctx.query.extra, local_fresh) {
                Serving::One(_) => return None,
                Serving::Nobody(copies) => {
                    let split = super::placement::any_split(&state, &copies);
                    (copies, split)
                }
                Serving::Failed(status, kind, reason) => {
                    let (_, value) = super::steps::error_body(status, &kind, &reason);
                    return Some(json_response(status, &value));
                }
            }
        };
        let prepared = match quorix_http::search_template::prepare_search_template(
            &self.engine,
            &ctx.effective_body,
            &ctx.query.extra,
        ) {
            Ok(Ok(rendered)) => rendered,
            Ok(Err(resp)) => return Some(resp),
            Err(err) => return Some(error_response(&err)),
        };
        let base = node_request(ctx, Self::call_timeout(Instant::now() + READ_WAIT));
        let search = Search {
            expr: expr.map(str::to_owned),
            params: prepared.params,
            body: prepared.body.into_bytes(),
        };
        if let Some(found) = self
            .search_in_steps(&base, &search, &copies, Some(&ctx.security_context))
            .await
        {
            return Some(match found {
                Ok(rendered) => raw_json_response(200, Self::with_status(rendered.response(), 200)),
                Err((status, value)) => json_response(status, &value),
            });
        }
        if has_split {
            let (status, value) = refuse(
                "[search_template] could not run this query over a split index whose shards live \
                 on different nodes",
            );
            return Some(json_response(status, &value));
        }
        let index_filters =
            match resolve_filters_for(&self.engine, search.expr.as_deref(), &search.params) {
                Ok(filters) => filters,
                Err((status, value)) => return Some(json_response(status, &value)),
            };
        let body: Value = serde_json::from_slice(&search.body).unwrap_or_else(|_| json!({}));
        let query = search
            .params
            .iter()
            .map(|(k, v)| format!("{}={}", percent_encode(k), percent_encode(v)))
            .collect::<Vec<_>>()
            .join("&");
        let rotate = self.rotate.fetch_add(1, Ordering::Relaxed);
        Some(
            match run_across(
                &self.core,
                Kind::Search,
                &base,
                &query,
                &body,
                &copies,
                &index_filters,
                &search.params,
                rotate,
            )
            .await
            {
                Ok((value, order)) => {
                    raw_json_response(200, Self::with_status(order.to_json_bytes(&value), 200))
                }
                Err((status, value)) => json_response(status, &value),
            },
        )
    }

    async fn msearch_template_split(
        &self,
        ctx: &HttpRequestContext,
        expr: Option<&str>,
    ) -> Option<Response<FullBytesBody>> {
        let mut needs_split = false;
        let local_fresh = self.resolve_local_fresh(&ctx.query.extra).await;
        {
            let state = self.core.state();
            if let Some(path_expr) = expr {
                match self.serving_with_fresh(
                    &state,
                    Some(path_expr),
                    &ctx.query.extra,
                    local_fresh,
                ) {
                    Serving::One(ref n) if n == self.me() => {}
                    _ => needs_split = true,
                }
            }
            if !needs_split
                && let Ok(items) = quorix_http::search_dsl::parse_msearch_items(&ctx.effective_body)
            {
                for item in items {
                    let target = item.index.as_deref().or(expr);
                    match self.serving_with_fresh(&state, target, &ctx.query.extra, local_fresh) {
                        Serving::One(ref n) if n == self.me() => {}
                        _ => {
                            needs_split = true;
                            break;
                        }
                    }
                }
            }
        }
        if !needs_split {
            return None;
        }
        let started = Instant::now();
        let items = match quorix_http::search_template::prepare_msearch_template(
            &self.engine,
            expr,
            &ctx.effective_body,
            &ctx.query.extra,
        ) {
            Ok(items) => items,
            Err(err) => return Some(error_response(&err)),
        };
        let deadline = started + READ_WAIT;
        let base = node_request(ctx, Self::call_timeout(deadline));
        let mut responses = Vec::with_capacity(items.len());
        let mut took = 0u64;
        for item in items {
            match item {
                quorix_http::search_template::RenderedMsearchItem::Error(bytes) => {
                    responses.push(bytes);
                }
                quorix_http::search_template::RenderedMsearchItem::Search {
                    expr,
                    params,
                    body,
                } => {
                    let allowed_expr = match quorix_http::authorize_search_target(
                        &self.engine,
                        &ctx.security_context,
                        expr.as_deref(),
                    ) {
                        Ok(allowed) => allowed,
                        Err(err) => {
                            let env = quorix_http::server::err_to_http_envelope(&err);
                            let entry = json!({"error": env.error, "status": env.status});
                            responses.push(serde_json::to_vec(&entry).unwrap_or_default());
                            continue;
                        }
                    };
                    let mut step_base = base.clone();
                    step_base.timeout = Self::call_timeout(deadline);
                    let res = call_local_kind(
                        self,
                        Kind::Search,
                        &step_base,
                        allowed_expr,
                        body.into_bytes(),
                        params,
                        Some(&ctx.security_context),
                    )
                    .await;
                    match res {
                        Ok(mut bytes) => {
                            if let Ok(v) = serde_json::from_slice::<Value>(&bytes) {
                                took = took.max(v.get("took").and_then(Value::as_u64).unwrap_or(0));
                            }
                            if bytes.pop() == Some(b'}') {
                                bytes.extend_from_slice(b",\"status\":200}");
                            }
                            responses.push(bytes);
                        }
                        Err(err) => {
                            let env = quorix_http::server::err_to_http_envelope(&err);
                            let entry = json!({"error": env.error, "status": env.status});
                            responses.push(serde_json::to_vec(&entry).unwrap_or_default());
                        }
                    }
                }
            }
        }
        took = took.max(u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX));
        let mut out = format!("{{\"took\":{took},\"responses\":[").into_bytes();
        for (idx, resp) in responses.iter().enumerate() {
            if idx > 0 {
                out.push(b',');
            }
            out.extend_from_slice(resp);
        }
        out.extend_from_slice(b"]}");
        Some(raw_json_response(200, out))
    }

    async fn rank_eval_split(
        &self,
        ctx: &HttpRequestContext,
        expr: Option<&str>,
    ) -> Option<Response<FullBytesBody>> {
        {
            let local_fresh = self.resolve_local_fresh(&ctx.query.extra).await;
            let state = self.core.state();
            match self.serving_with_fresh(&state, expr, &ctx.query.extra, local_fresh) {
                Serving::One(_) => return None,
                Serving::Nobody(_) => {}
                Serving::Failed(status, kind, reason) => {
                    let (_, value) = super::steps::error_body(status, &kind, &reason);
                    return Some(json_response(status, &value));
                }
            }
        }
        let prepared = match quorix_http::rank_eval::prepare_rank_eval(
            &self.engine,
            &ctx.effective_body,
            &ctx.query.extra,
        ) {
            Ok(Ok(prepared)) => prepared,
            Ok(Err(resp)) => return Some(resp),
            Err(err) => return Some(error_response(&err)),
        };
        let deadline = Instant::now() + READ_WAIT;
        let base = node_request(ctx, Self::call_timeout(deadline));
        let mut details: Vec<(String, Value)> = Vec::new();
        let mut failures: Vec<(String, Value)> = Vec::new();
        for item in &prepared.items {
            match item {
                quorix_http::rank_eval::RankEvalItem::Failure { id, value } => {
                    failures.push((id.clone(), value.clone()));
                }
                quorix_http::rank_eval::RankEvalItem::Search {
                    id,
                    slot,
                    body,
                    params,
                } => {
                    let mut step_base = base.clone();
                    step_base.timeout = Self::call_timeout(deadline);
                    match call_local_kind(
                        self,
                        Kind::Search,
                        &step_base,
                        expr.map(str::to_owned),
                        body.clone(),
                        params.clone(),
                        Some(&ctx.security_context),
                    )
                    .await
                    {
                        Ok(reply) => {
                            let detail = prepared.evaluate_response(*slot, &reply);
                            details.retain(|(have, _)| have != id);
                            details.push((id.clone(), detail));
                        }
                        Err(err) => {
                            failures.push((
                                id.clone(),
                                quorix_http::rank_eval::PreparedRankEval::error_entry(err),
                            ));
                        }
                    }
                }
            }
        }
        Some(match prepared.finish(details, failures) {
            Ok(bytes) => raw_json_response(200, bytes),
            Err(err) => error_response(&err),
        })
    }

    async fn mtermvectors_split(
        &self,
        ctx: &HttpRequestContext,
        expr: Option<&str>,
    ) -> Option<Response<FullBytesBody>> {
        let body: Value = serde_json::from_slice(&ctx.body).ok()?;
        if body.get("docs").is_some() {
            return self.mget_split(ctx).await;
        }
        let ids = body.get("ids")?.as_array()?;
        let id_count = ids.len();
        let expr = expr?;
        let routing = ctx.query.extra.get("routing").map(String::as_str);
        let (selected_shards, preference) =
            match parse_preference_checked(ctx.query.extra.get("preference").map(String::as_str)) {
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
        let (has_split, split_groups, missing_units, whole_parts, whole_missing) = {
            let state = self.core.state();
            let copies = copies_of(&state, Some(expr));
            if copies.is_empty() {
                return None;
            }
            let has_split = super::placement::any_split(&state, &copies);
            if !has_split && preference == SearchPreference::Default {
                let empty = BTreeMap::new();
                let (parts, missing) =
                    assign_parts(&copies, &empty, self.me(), &state.data_order, |n| {
                        is_present(&state, n)
                    });
                (false, BTreeMap::new(), Vec::new(), parts, missing)
            } else {
                let rotate = self.rotate.fetch_add(1, Ordering::Relaxed);
                let mut groups: BTreeMap<(NodeId, String), Vec<(usize, Value)>> = BTreeMap::new();
                let mut missing = Vec::new();
                let mut failed_err = None;
                for copy in &copies {
                    let Some(meta) = state.index_by_name(&copy.name) else {
                        continue;
                    };
                    if meta.is_split() {
                        for (slot, id_val) in ids.iter().enumerate() {
                            let id = id_val.as_str().unwrap_or("");
                            if let Some(shards) = &selected_shards
                                && !shards.contains(&meta.shard_math().doc_shard(id, routing))
                            {
                                missing.push(format!(
                                    "{}[{}]",
                                    meta.name,
                                    meta.unit_of(id, routing)
                                ));
                                continue;
                            }
                            let unit = meta.unit_of(id, routing);
                            let unit_alloc = unit_copies_of(meta, unit);
                            let unplaced = meta.unit_allocation(unit).is_some_and(|a| {
                                a.primary.is_none()
                                    && a.in_sync.is_empty()
                                    && a.recovering.is_empty()
                            });
                            let target = UnitTarget {
                                index: meta.name.clone(),
                                shard: unit,
                                split: true,
                                primary: unit_alloc.primary,
                                in_sync: unit_alloc.in_sync,
                                unplaced,
                            };
                            match pick_read_node(
                                &state,
                                self.me(),
                                manager.as_ref(),
                                std::slice::from_ref(&target),
                                rotate,
                                &preference,
                                local_fresh,
                                |n| is_present(&state, n),
                                &[],
                            ) {
                                ReadChoice::One(node) => {
                                    groups
                                        .entry((node, meta.name.clone()))
                                        .or_default()
                                        .push((slot, id_val.clone()));
                                }
                                ReadChoice::Failed(status, kind, reason) if status == 400 => {
                                    failed_err = Some((status, kind, reason));
                                    break;
                                }
                                ReadChoice::Failed(_, _, _) | ReadChoice::Spread => {
                                    missing.push(format!("{}[{unit}]", meta.name));
                                }
                            }
                        }
                    } else {
                        let target = UnitTarget {
                            index: copy.name.clone(),
                            shard: 0,
                            split: false,
                            primary: copy.primary.clone(),
                            in_sync: copy.in_sync.clone(),
                            unplaced: copy.is_unplaced(),
                        };
                        match pick_read_node(
                            &state,
                            self.me(),
                            manager.as_ref(),
                            std::slice::from_ref(&target),
                            rotate,
                            &preference,
                            local_fresh,
                            |n| is_present(&state, n),
                            &[],
                        ) {
                            ReadChoice::One(node) => {
                                let entries = groups.entry((node, meta.name.clone())).or_default();
                                for (slot, id_val) in ids.iter().enumerate() {
                                    entries.push((slot, id_val.clone()));
                                }
                            }
                            ReadChoice::Failed(status, kind, reason) if status == 400 => {
                                failed_err = Some((status, kind, reason));
                                break;
                            }
                            ReadChoice::Failed(_, _, _) | ReadChoice::Spread => {
                                missing.push(meta.name.clone());
                            }
                        }
                    }
                    if failed_err.is_some() {
                        break;
                    }
                }
                if let Some((status, kind, reason)) = failed_err {
                    let (_, value) = super::steps::error_body(status, kind, &reason);
                    return Some(json_response(status, &value));
                }
                (true, groups, missing, Vec::new(), Vec::new())
            }
        };
        if has_split {
            if missing_units.is_empty() && split_groups.keys().all(|(n, _)| n == self.me()) {
                return None;
            }
            if !missing_units.is_empty() {
                let (status, value) = super::steps::error_body(
                    503,
                    "no_shard_available_action_exception",
                    &format!(
                        "no node holds an in-sync copy of [{}]",
                        missing_units.join(", ")
                    ),
                );
                return Some(json_response(status, &value));
            }
            let base = node_request(ctx, Self::call_timeout(Instant::now() + READ_WAIT));
            let query = ctx.uri.query().unwrap_or("");
            let mut requests = Vec::with_capacity(split_groups.len());
            let mut slots_per_req: Vec<Vec<usize>> = Vec::with_capacity(split_groups.len());
            for ((node, index), entries) in split_groups {
                let mut req_body = body.clone();
                let mut subset_ids = Vec::with_capacity(entries.len());
                let mut slots = Vec::with_capacity(entries.len());
                for (slot, id_val) in entries {
                    slots.push(slot);
                    subset_ids.push(id_val);
                }
                if let Some(map) = req_body.as_object_mut() {
                    map.insert("ids".to_owned(), Value::Array(subset_ids));
                }
                let mut request = base.clone();
                request.method = "POST".to_owned();
                request.path = if query.is_empty() {
                    format!("/{}/_mtermvectors", percent_encode(&index))
                } else {
                    format!("/{}/_mtermvectors?{query}", percent_encode(&index))
                };
                request.headers = json_headers(&base, "application/json");
                request.body = serde_json::to_vec(&req_body).unwrap_or_default().into();
                requests.push((node, request));
                slots_per_req.push(slots);
            }
            let results = call_all(&self.core, requests).await;
            let mut lists: Vec<Vec<Value>> = Vec::new();
            let mut per_slot: Vec<Vec<Value>> = vec![Vec::new(); id_count];
            for (slots, result) in slots_per_req.into_iter().zip(results) {
                match result {
                    Ok(answer) if (200..300).contains(&answer.status) => {
                        let parsed: Value = serde_json::from_slice(&answer.body).ok()?;
                        let docs = parsed.get("docs")?.as_array()?.clone();
                        if docs.len() != slots.len() {
                            return None;
                        }
                        for (slot, doc) in slots.into_iter().zip(docs) {
                            per_slot[slot].push(doc);
                        }
                    }
                    Ok(answer) => {
                        return Some(super::http_parts::to_response(answer, None));
                    }
                    Err(err) => {
                        let (kind, reason) = failure_of(&err);
                        let (status, value) = super::steps::error_body(503, &kind, &reason);
                        return Some(json_response(status, &value));
                    }
                }
            }
            let max_depth = per_slot.iter().map(Vec::len).max().unwrap_or(0);
            for d in 0..max_depth {
                let mut row = Vec::with_capacity(id_count);
                for slot_entries in &per_slot {
                    row.push(
                        slot_entries
                            .get(d)
                            .cloned()
                            .unwrap_or_else(|| json!({"found": false})),
                    );
                }
                lists.push(row);
            }
            return Some(json_response(
                200,
                &json!({"docs": merge_mtermvectors_ids(lists, id_count)}),
            ));
        }
        let (parts, missing) = (whole_parts, whole_missing);
        if parts.is_empty() {
            return None;
        }
        if missing.is_empty() && parts.len() == 1 && parts[0].node == *self.me() {
            return None;
        }
        if !missing.is_empty() {
            let (status, value) = super::steps::error_body(
                503,
                "no_shard_available_action_exception",
                &format!("no node holds an in-sync copy of [{}]", missing.join(", ")),
            );
            return Some(json_response(status, &value));
        }
        let base = node_request(ctx, Self::call_timeout(Instant::now() + READ_WAIT));
        let query = ctx.uri.query().unwrap_or("");
        let mut requests = Vec::with_capacity(parts.len());
        for part in &parts {
            let names: Vec<String> = part
                .indices
                .iter()
                .map(|n| super::http_parts::percent_encode(n))
                .collect();
            let mut request = base.clone();
            request.method = "POST".to_owned();
            request.path = if query.is_empty() {
                format!("/{}/_mtermvectors", names.join(","))
            } else {
                format!("/{}/_mtermvectors?{query}", names.join(","))
            };
            request.headers = json_headers(&base, "application/json");
            request.body = ctx.body.clone();
            requests.push((part.node.clone(), request));
        }
        let results = call_all(&self.core, requests).await;
        let mut lists: Vec<Vec<Value>> = Vec::with_capacity(results.len());
        for result in results {
            match result {
                Ok(answer) if (200..300).contains(&answer.status) => {
                    let parsed: Value = serde_json::from_slice(&answer.body).ok()?;
                    let docs = parsed.get("docs")?.as_array()?.clone();
                    if docs.len() != id_count {
                        return None;
                    }
                    lists.push(docs);
                }
                Ok(answer) => {
                    return Some(super::http_parts::to_response(answer, None));
                }
                Err(err) => {
                    let (kind, reason) = failure_of(&err);
                    let (status, value) = super::steps::error_body(503, &kind, &reason);
                    return Some(json_response(status, &value));
                }
            }
        }
        Some(json_response(
            200,
            &json!({"docs": merge_mtermvectors_ids(lists, id_count)}),
        ))
    }

    async fn mget_split(&self, ctx: &HttpRequestContext) -> Option<Response<FullBytesBody>> {
        if let Err(denied) = ctx.security_context.check_cluster("indices:data/read/mget") {
            return Some(error_response(&denied));
        }
        let (selected_shards, preference) =
            match parse_preference_checked(ctx.query.extra.get("preference").map(String::as_str)) {
                Ok(parsed) => parsed,
                Err(err) => return Some(error_response(&err)),
            };
        let body: Value = serde_json::from_slice(&ctx.body).ok()?;
        let path_index = ctx.matched.param("index").map(str::to_owned);
        let default_routing = ctx.query.extra.get("routing").map(String::as_str);
        let docs: Vec<Value> = if let Some(arr) = body.get("docs").and_then(Value::as_array) {
            arr.clone()
        } else if let Some(ids) = body.get("ids").and_then(Value::as_array)
            && let Some(ref idx) = path_index
        {
            let state = self.core.state();
            if preference == SearchPreference::Default
                && selected_shards.is_none()
                && !state.index_by_name(idx).is_some_and(|m| m.is_split())
            {
                return None;
            }
            ids.iter()
                .map(|id| {
                    let mut obj = serde_json::Map::new();
                    obj.insert("_index".to_owned(), Value::String(idx.clone()));
                    obj.insert("_id".to_owned(), id.clone());
                    if let Some(r) = default_routing {
                        obj.insert("routing".to_owned(), Value::String(r.to_owned()));
                    }
                    Value::Object(obj)
                })
                .collect()
        } else {
            return None;
        };
        // The node of every document; whole indices share one node, split indices route per unit.
        let mut targets: Vec<(NodeId, String)> = Vec::with_capacity(docs.len());
        let mut errors: BTreeMap<usize, Value> = BTreeMap::new();
        let local_fresh = crate::cluster::write_gate::local_fresh_for(
            &self.core,
            &preference,
            Instant::now() + READ_WAIT,
        )
        .await;
        let manager = self.core.leader_id();
        {
            let state = self.core.state();
            let mut chosen: BTreeMap<String, Result<NodeId, (u16, String, String)>> =
                BTreeMap::new();
            let rotate = self.rotate.fetch_add(1, Ordering::Relaxed);
            for (pos, doc) in docs.iter().enumerate() {
                let index = doc
                    .get("_index")
                    .and_then(Value::as_str)
                    .map(str::to_owned)
                    .or_else(|| path_index.clone())
                    .unwrap_or_default();
                let id = doc.get("_id").and_then(Value::as_str).unwrap_or("");
                let routing = doc
                    .get("routing")
                    .or_else(|| doc.get("_routing"))
                    .and_then(Value::as_str)
                    .or(default_routing);
                if let Some(shards) = &selected_shards
                    && let Some(meta) = (!index.is_empty())
                        .then(|| state.index_by_name(&index))
                        .flatten()
                    && !shards.contains(&meta.shard_math().doc_shard(id, routing))
                {
                    errors.insert(
                        pos,
                        json!({
                            "_index": index,
                            "_id": doc.get("_id").cloned().unwrap_or(Value::Null),
                            "error": {
                                "type": "no_shard_available_action_exception",
                                "reason": "no node holds an in-sync copy",
                            },
                        }),
                    );
                    targets.push((self.me().clone(), index));
                    continue;
                }
                let split_meta = (!index.is_empty())
                    .then(|| state.index_by_name(&index))
                    .flatten()
                    .filter(|meta| meta.is_split());
                if let Some(meta) = split_meta {
                    if let Err(err) = super::placement::check_mget_item_rights(
                        &state,
                        &ctx.security_context,
                        &index,
                    ) {
                        errors.insert(
                            pos,
                            json!({
                                "_index": index,
                                "_id": doc.get("_id").cloned().unwrap_or(Value::Null),
                                "error": {"type": err.error_type(), "reason": err.to_string()},
                            }),
                        );
                        targets.push((self.me().clone(), index));
                        continue;
                    }
                    if let Err(err) = super::repeat::check_split_read_routing(meta, id, routing) {
                        errors.insert(
                            pos,
                            json!({
                                "_index": index,
                                "_id": doc.get("_id").cloned().unwrap_or(Value::Null),
                                "error": {"type": err.error_type(), "reason": err.to_string()},
                            }),
                        );
                        targets.push((self.me().clone(), index));
                        continue;
                    }
                    let unit = meta.unit_of(id, routing);
                    let unit_alloc = unit_copies_of(meta, unit);
                    let unplaced = meta.unit_allocation(unit).is_some_and(|a| {
                        a.primary.is_none() && a.in_sync.is_empty() && a.recovering.is_empty()
                    });
                    let target = UnitTarget {
                        index: meta.name.clone(),
                        shard: unit,
                        split: true,
                        primary: unit_alloc.primary,
                        in_sync: unit_alloc.in_sync,
                        unplaced,
                    };
                    let picked = pick_read_node(
                        &state,
                        self.me(),
                        manager.as_ref(),
                        std::slice::from_ref(&target),
                        rotate,
                        &preference,
                        local_fresh,
                        |n| is_present(&state, n),
                        &[],
                    );
                    match picked {
                        ReadChoice::One(node) => targets.push((node, index)),
                        ReadChoice::Spread if preference == SearchPreference::Default => {
                            targets.push((self.me().clone(), index));
                        }
                        ReadChoice::Spread => {
                            errors.insert(
                                pos,
                                json!({
                                    "_index": index,
                                    "_id": doc.get("_id").cloned().unwrap_or(Value::Null),
                                    "error": {
                                        "type": "no_shard_available_action_exception",
                                        "reason": "no node holds an in-sync copy",
                                    },
                                }),
                            );
                            targets.push((self.me().clone(), index));
                        }
                        ReadChoice::Failed(_, kind, reason) => {
                            errors.insert(
                                pos,
                                json!({
                                    "_index": index,
                                    "_id": doc.get("_id").cloned().unwrap_or(Value::Null),
                                    "error": {"type": kind, "reason": reason},
                                }),
                            );
                            targets.push((self.me().clone(), index));
                        }
                    }
                    continue;
                }
                let node_res = match chosen.get(&index) {
                    Some(res) => res.clone(),
                    None => {
                        let res = match self.serving_with_fresh(
                            &state,
                            Some(index.as_str()).filter(|i| !i.is_empty()),
                            &ctx.query.extra,
                            local_fresh,
                        ) {
                            Serving::One(node) => Ok(node),
                            Serving::Nobody(_) if preference == SearchPreference::Default => {
                                Ok(self.me().clone())
                            }
                            Serving::Nobody(_) => Err((
                                503,
                                "no_shard_available_action_exception".to_owned(),
                                "no node holds an in-sync copy".to_owned(),
                            )),
                            Serving::Failed(status, kind, reason) => Err((status, kind, reason)),
                        };
                        chosen.insert(index.clone(), res.clone());
                        res
                    }
                };
                match node_res {
                    Ok(node) => targets.push((node, index)),
                    Err((_, kind, reason)) => {
                        errors.insert(
                            pos,
                            json!({
                                "_index": index,
                                "_id": doc.get("_id").cloned().unwrap_or(Value::Null),
                                "error": {"type": kind, "reason": reason},
                            }),
                        );
                        targets.push((self.me().clone(), index));
                    }
                }
            }
        }
        if errors.is_empty() && targets.iter().all(|(n, _)| n == self.me()) {
            return None;
        }
        let base = node_request(ctx, Self::call_timeout(Instant::now() + READ_WAIT));
        let mut groups: BTreeMap<NodeId, Vec<usize>> = BTreeMap::new();
        for (position, (node, _)) in targets.iter().enumerate() {
            if !errors.contains_key(&position) {
                groups.entry(node.clone()).or_default().push(position);
            }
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
        for (pos, err_item) in errors {
            items[pos] = Some(err_item);
        }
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

    async fn msearch_split(&self, ctx: &mut HttpRequestContext) -> Option<Response<FullBytesBody>> {
        if let Err(denied) = quorix_http::authorize_request(&self.engine, ctx) {
            return Some(quorix_http::error_response(&denied));
        }
        // This node reports what is wrong with a request that cannot be read.
        quorix_http::search_dsl::parse_msearch_items(&ctx.body).ok()?;
        let text = std::str::from_utf8(&ctx.body).ok()?;
        let mut lines = text.strip_prefix('\n').unwrap_or(text).lines();
        let mut pairs: Vec<(&str, &str)> = Vec::new();
        while let (Some(header), Some(body)) = (lines.next(), lines.next()) {
            // An empty first line would be skipped by the node that reads the pair.
            let header = if header.trim().is_empty() {
                "{}"
            } else {
                header
            };
            pairs.push((header, body));
        }
        if pairs.is_empty() {
            return None;
        }
        let path_index = ctx.matched.param("index").map(str::to_owned);
        enum Route {
            Node(NodeId),
            Pit(String, Value, BTreeMap<String, String>),
            Across(Vec<IndexCopies>, Value, Box<Search>),
            Remote(
                quorix_http::remote_clusters::SplitTargets,
                BTreeMap<String, String>,
                Vec<u8>,
            ),
            Error(u16, String, String),
        }
        let mut routes: Vec<Route> = Vec::with_capacity(pairs.len());
        let mut only_local_fresh: Option<bool> = None;
        for (header, body) in &pairs {
            let header: Value = serde_json::from_str(header).ok()?;
            let params = msearch_item_params(&ctx.query.extra, &header);
            if matches!(
                parse_preference_checked(params.get("preference").map(String::as_str)),
                Ok((_, SearchPreference::OnlyLocal))
            ) && only_local_fresh.is_none()
            {
                let lease =
                    Duration::from_millis(self.core.settings.raft_timing.election_timeout_max_ms);
                only_local_fresh = Some(
                    crate::cluster::write_gate::wait_local_fresh(
                        &self.core,
                        lease,
                        Instant::now() + READ_WAIT,
                    )
                    .await,
                );
            }
            let _ = body;
        }
        {
            let state = self.core.state();
            let item_local_fresh = only_local_fresh.unwrap_or_else(|| self.local_fresh());
            for (header, body) in &pairs {
                let header: Value = serde_json::from_str(header).ok()?;
                let body_val = if body.trim().is_empty() {
                    json!({})
                } else {
                    serde_json::from_str(body).ok()?
                };
                let params = msearch_item_params(&ctx.query.extra, &header);
                if let Some(pit_id) = body_val
                    .get("pit")
                    .and_then(|p| p.get("id"))
                    .and_then(Value::as_str)
                {
                    if params.contains_key("preference") {
                        routes.push(Route::Error(
                            400,
                            "action_request_validation_exception".to_owned(),
                            "Validation Failed: 1: [preference] cannot be used with point in time;"
                                .to_owned(),
                        ));
                        continue;
                    }
                    if super::cross_cursor::is_cross(pit_id) {
                        routes.push(Route::Pit(pit_id.to_owned(), body_val, params));
                        continue;
                    }
                    if let Some((node_name, _)) = super::cursor_ids::split(pit_id)
                        && let Ok(node) = NodeId::new(node_name)
                    {
                        routes.push(Route::Node(node));
                        continue;
                    }
                }
                let names = match header.get("index").or_else(|| header.get("indices")) {
                    Some(value) => index_names(value),
                    None => path_index
                        .iter()
                        .flat_map(|p| index_names(&json!(p)))
                        .collect(),
                };
                let expr = (!names.is_empty()).then(|| names.join(","));
                if quorix_http::remote_clusters::has_remote_target(expr.as_deref()) {
                    let mut merged_params = ctx.query.extra.clone();
                    for (k, v) in header_params(&header) {
                        merged_params.insert(k, v);
                    }
                    let ignore = matches!(
                        merged_params.get("ignore_unavailable").map(String::as_str),
                        Some("" | "true")
                    );
                    let allow = !matches!(
                        merged_params.get("allow_no_indices").map(String::as_str),
                        Some("false")
                    );
                    let Ok(split) = quorix_http::remote_clusters::split_targets(
                        self.engine.remote_clusters(),
                        expr.as_deref(),
                        ignore,
                        allow,
                    ) else {
                        routes.push(Route::Node(self.me().clone()));
                        continue;
                    };
                    if !split.has_local {
                        routes.push(Route::Node(self.me().clone()));
                        continue;
                    }
                    match self.serving_with_fresh(
                        &state,
                        split.local_expr.as_deref(),
                        &merged_params,
                        item_local_fresh,
                    ) {
                        Serving::One(ref n) if n == self.me() => {
                            routes.push(Route::Node(self.me().clone()));
                        }
                        Serving::Failed(status, kind, reason) => {
                            routes.push(Route::Error(status, kind, reason));
                        }
                        _ => {
                            routes.push(Route::Remote(
                                split,
                                merged_params,
                                body.as_bytes().to_vec(),
                            ));
                        }
                    }
                    continue;
                }
                routes.push(
                    match self.serving_with_fresh(
                        &state,
                        expr.as_deref(),
                        &params,
                        item_local_fresh,
                    ) {
                        Serving::One(node) => Route::Node(node),
                        Serving::Nobody(copies) => Route::Across(
                            copies,
                            body_val,
                            Box::new(Search {
                                expr,
                                params,
                                body: body.as_bytes().to_vec(),
                            }),
                        ),
                        Serving::Failed(status, kind, reason) => Route::Error(status, kind, reason),
                    },
                );
            }
        }
        if routes
            .iter()
            .all(|r| matches!(r, Route::Node(n) if n == self.me()))
        {
            return None;
        }
        let deadline = Instant::now() + READ_WAIT;
        let base = node_request(ctx, Self::call_timeout(deadline));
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
        let mut stepped = Vec::new();
        let mut remote_jobs = JoinSet::new();
        for (position, route) in routes.iter().enumerate() {
            match route {
                Route::Pit(pit_id, body, params) => {
                    if remaining_budget(deadline, Instant::now()).is_none() {
                        stepped.push((position, Err(msearch_deadline_error())));
                        continue;
                    }
                    let mut step_base = base.clone();
                    step_base.timeout = Self::call_timeout(deadline);
                    let mut own_body = body.clone();
                    if let Some(res) = self
                        .pit_page_remote_for_msearch(
                            &step_base,
                            pit_id,
                            &own_body,
                            params,
                            &ctx.security_context,
                        )
                        .await
                    {
                        remote_jobs.spawn(async move { (position, res) });
                        continue;
                    }
                    let found = self
                        .pit_page_for_msearch(
                            &step_base,
                            pit_id,
                            &mut own_body,
                            params,
                            Some(&ctx.security_context),
                        )
                        .await;
                    stepped.push((position, found));
                }
                Route::Across(copies, body, search) => {
                    if remaining_budget(deadline, Instant::now()).is_none() {
                        stepped.push((position, Err(msearch_deadline_error())));
                        continue;
                    }
                    // In two steps where the search can; these run one after the other.
                    let mut step_base = base.clone();
                    step_base.timeout = Self::call_timeout(deadline);
                    if let Some(found) = self
                        .search_in_steps(&step_base, search, copies, Some(&ctx.security_context))
                        .await
                    {
                        stepped.push((position, found));
                        continue;
                    }
                    let index_filters = match resolve_filters_for(
                        &self.engine,
                        search.expr.as_deref(),
                        &search.params,
                    ) {
                        Ok(filters) => filters,
                        Err(err) => {
                            stepped.push((position, Err(err)));
                            continue;
                        }
                    };
                    // The fallback runs whole searches on every node, which would run a pipeline
                    // once per node instead of once for the request.
                    let names: Vec<String> = copies.iter().map(|c| c.name.clone()).collect();
                    let default_pipeline = self.engine.resolve_default_search_pipeline(&names);
                    if let Err(err) =
                        msearch_fallback_pipeline(&search.params, body, default_pipeline.as_deref())
                    {
                        stepped.push((position, Err(err)));
                        continue;
                    }
                    let (core, mut base) = (Arc::clone(&self.core), base.clone());
                    let (copies, body) = (copies.clone(), body.clone());
                    let (permits, query) = (Arc::clone(&permits), answer_query.clone());
                    let search_params = search.params.clone();
                    let rotate = self.rotate.fetch_add(1, Ordering::Relaxed);
                    cross.spawn(async move {
                        let _permit = permits.acquire_owned().await;
                        if remaining_budget(deadline, Instant::now()).is_none() {
                            return (position, Err(msearch_deadline_error()));
                        }
                        base.timeout = Self::call_timeout(deadline);
                        let merged = run_across(
                            &core,
                            Kind::Search,
                            &base,
                            &query,
                            &body,
                            &copies,
                            &index_filters,
                            &search_params,
                            rotate,
                        )
                        .await;
                        (position, merged)
                    });
                }
                Route::Remote(split, merged_params, body) => {
                    let runner = Arc::new(ForwardingHandler {
                        inner: Arc::clone(&self.inner),
                        core: Arc::clone(&self.core),
                        engine: Arc::clone(&self.engine),
                        rotate: std::sync::atomic::AtomicUsize::new(0),
                        ids: quorix_index::FlakeIdGenerator::system(),
                    });
                    let engine = Arc::clone(&self.engine);
                    let base = base.clone();
                    let permits = Arc::clone(&permits);
                    let split = split.clone();
                    let merged_params = merged_params.clone();
                    let body = body.clone();
                    let sec = ctx.security_context.clone();
                    let sec_local = sec.clone();
                    remote_jobs.spawn(async move {
                        let _permit = permits.acquire_owned().await;
                        let res = quorix_http::remote_clusters::execute_search_with_local(
                            &engine,
                            &split,
                            &body,
                            &merged_params,
                            &sec,
                            Some(200),
                            move |local_expr, fwd_body, fwd_params| {
                                let runner = Arc::clone(&runner);
                                let base = base.clone();
                                let sec = sec_local.clone();
                                async move {
                                    call_local_kind(
                                        &runner,
                                        Kind::Search,
                                        &base,
                                        local_expr,
                                        fwd_body,
                                        fwd_params,
                                        Some(&sec),
                                    )
                                    .await
                                }
                            },
                        )
                        .await;
                        (position, res)
                    });
                }
                Route::Error(status, kind, reason) => {
                    stepped.push((
                        position,
                        Err(super::steps::error_body(*status, kind, reason)),
                    ));
                }
                Route::Node(_) => {}
            }
        }
        let results = if remaining_budget(deadline, Instant::now()).is_none() {
            (0..requests.len())
                .map(|_| {
                    Err(NodeCallError::new(
                        503,
                        "search_phase_execution_exception",
                        "msearch deadline exceeded",
                        true,
                    ))
                })
                .collect()
        } else {
            for (_, request) in &mut requests {
                request.timeout = Self::call_timeout(deadline);
            }
            call_all(&self.core, requests).await
        };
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
        for (position, found) in stepped {
            items[position] = Some(match found {
                Ok(found) => {
                    took = took.max(found.took);
                    let mut item = found.response();
                    if item.pop() == Some(b'}') {
                        item.extend_from_slice(b",\"status\":200}");
                    }
                    item
                }
                Err((status, value)) => {
                    let error = value.get("error").cloned().unwrap_or_else(|| json!({}));
                    serde_json::to_vec(&json!({"error": error, "status": status}))
                        .unwrap_or_default()
                }
            });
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
        while let Some(joined) = remote_jobs.join_next().await {
            let Ok((position, res)) = joined else {
                continue;
            };
            items[position] = Some(match res {
                Ok(bytes) => {
                    if let Ok(value) = serde_json::from_slice::<Value>(&bytes) {
                        took = took.max(value.get("took").and_then(Value::as_u64).unwrap_or(0));
                    }
                    bytes
                }
                Err(err) => quorix_http::error_response(&err)
                    .into_body()
                    .into_bytes()
                    .to_vec(),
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

async fn call_local_kind(
    runner: &ForwardingHandler,
    kind: Kind,
    base: &NodeHttpRequest,
    local_expr: Option<String>,
    fwd_body: Vec<u8>,
    fwd_params: BTreeMap<String, String>,
    sec: Option<&quorix_common::SecurityContext>,
) -> quorix_common::QuorixResult<Vec<u8>> {
    let query = fwd_params
        .iter()
        .map(|(k, v)| format!("{}={}", percent_encode(k), percent_encode(v)))
        .collect::<Vec<_>>()
        .join("&");
    let target = {
        let local_fresh = runner.resolve_local_fresh(&fwd_params).await;
        let state = runner.core.state();
        runner.serving_with_fresh(&state, local_expr.as_deref(), &fwd_params, local_fresh)
    };
    match target {
        Serving::Failed(status, kind, reason) => Err(failed_to_error(super::steps::error_body(
            status, &kind, &reason,
        ))),
        Serving::One(node) => {
            let mut path = match &local_expr {
                Some(expr) => format!("/{}/{}", percent_encode(expr), kind.suffix()),
                None => format!("/{}", kind.suffix()),
            };
            if !query.is_empty() {
                path.push('?');
                path.push_str(&query);
            }
            let has_body = kind != Kind::Count || !fwd_body.trim_ascii().is_empty();
            let mut request = base.clone();
            request.method = if has_body { "POST" } else { "GET" }.to_owned();
            request.path = path;
            request.headers = json_headers(base, "application/json");
            request.body = if has_body {
                fwd_body.into()
            } else {
                Default::default()
            };
            let answer = call_node_http(&runner.core, &node, request)
                .await
                .map_err(|err| call_error(&err))?;
            if (200..300).contains(&answer.status) {
                if kind == Kind::Search
                    && fwd_params.contains_key("scroll")
                    && let Ok(text) = std::str::from_utf8(&answer.body)
                    && let Some(prefixed) = super::cursor_ids::prefix_answer(
                        text,
                        super::cursor_ids::IdKind::Scroll,
                        &node,
                    )
                {
                    return Ok(prefixed.into_bytes());
                }
                Ok(answer.body.to_vec())
            } else {
                let value: Value = serde_json::from_slice(&answer.body).unwrap_or_else(|_| {
                    let (t, r) = error_of(&String::from_utf8_lossy(&answer.body));
                    error_item(answer.status, &t, &r)
                });
                Err(failed_to_error((answer.status, value)))
            }
        }
        Serving::Nobody(copies) => {
            if kind == Kind::Search {
                let search = Search {
                    expr: local_expr.clone(),
                    params: fwd_params.clone(),
                    body: fwd_body.clone(),
                };
                if let Some(found) = runner.search_in_steps(base, &search, &copies, sec).await {
                    return found
                        .map(|rendered| rendered.response())
                        .map_err(failed_to_error);
                }
            }
            let parse_body = |bytes: &[u8]| -> quorix_common::QuorixResult<Value> {
                if bytes.trim_ascii().is_empty() {
                    Ok(json!({}))
                } else {
                    serde_json::from_slice(bytes).map_err(|err| {
                        quorix_common::QuorixError::IllegalArgument {
                            reason: err.to_string(),
                        }
                    })
                }
            };
            let parsed: Value = if kind == Kind::Count
                && (has_alias_filter(&runner.core.state(), local_expr.as_deref())
                    || super::placement::any_split(&runner.core.state(), &copies)
                    || fwd_params.contains_key("preference"))
            {
                let parsed = parse_body(&fwd_body)?;
                let search = Search {
                    expr: local_expr.clone(),
                    params: fwd_params.clone(),
                    body: fwd_body,
                };
                if let Some(found) = runner.count_in_steps(base, search, &copies, sec).await {
                    return found.map_err(failed_to_error);
                }
                parsed
            } else {
                parse_body(&fwd_body)?
            };
            let index_filters = if kind == Kind::FieldCaps {
                resolve_field_caps_filters(&runner.core.state(), local_expr.as_deref())
            } else if kind == Kind::ValidateQuery {
                BTreeMap::new()
            } else {
                resolve_filters_for(&runner.engine, local_expr.as_deref(), &fwd_params)
                    .map_err(failed_to_error)?
            };
            if kind == Kind::FieldCaps
                && super::placement::any_split(&runner.core.state(), &copies)
                && parsed.get("index_filter").is_some()
            {
                let (_, preference) =
                    parse_preference_checked(fwd_params.get("preference").map(String::as_str))
                        .map_err(|err| {
                            failed_to_error(super::steps::error_body(
                                err.status_code(),
                                err.error_type(),
                                &err.formatted_reason(),
                            ))
                        })?;
                let order: Vec<String> = copies.iter().map(|c| c.name.clone()).collect();
                let rotate = runner.rotate.fetch_add(1, Ordering::Relaxed);
                let local_fresh = crate::cluster::write_gate::local_fresh_for(
                    &runner.core,
                    &preference,
                    Instant::now() + READ_WAIT,
                )
                .await;
                let (parts, missing) = {
                    let state = runner.core.state();
                    let (targets, _) =
                        super::placement::unit_targets_for(&state, &order, &BTreeMap::new());
                    let manager = runner.core.leader_id();
                    let match_node = selector_predicate(&state, runner.me(), manager.as_ref());
                    super::placement::assign_unit_parts(
                        &targets,
                        &index_filters,
                        runner.me(),
                        &state.data_order,
                        rotate,
                        &preference,
                        |n| {
                            if n == runner.me() {
                                local_fresh
                            } else {
                                is_present(&state, n)
                            }
                        },
                        &match_node,
                    )
                };
                if let SearchPreference::OnlyNodes(selectors) = &preference
                    && !missing.is_empty()
                {
                    return Err(failed_to_error(super::steps::error_body(
                        400,
                        "illegal_argument_exception",
                        &only_nodes_error(selectors, &missing[0].0, missing[0].1),
                    )));
                }
                let parts = parts.into_iter().map(Part::from_unit_part).collect();
                return run_across_parts(
                    &runner.core,
                    kind,
                    base,
                    &query,
                    &parsed,
                    &order,
                    parts,
                    missing,
                    !index_filters.is_empty(),
                )
                .await
                .map(|(value, order)| order.to_json_bytes(&value))
                .map_err(failed_to_error);
            }
            if kind == Kind::ValidateQuery
                && super::placement::any_split(&runner.core.state(), &copies)
            {
                let (_, preference) =
                    parse_preference_checked(fwd_params.get("preference").map(String::as_str))
                        .map_err(|err| {
                            failed_to_error(super::steps::error_body(
                                err.status_code(),
                                err.error_type(),
                                &err.formatted_reason(),
                            ))
                        })?;
                let order: Vec<String> = copies.iter().map(|c| c.name.clone()).collect();
                let all_shards = query_flag(&query, "all_shards");
                let rotate = runner.rotate.fetch_add(1, Ordering::Relaxed);
                let manager = runner.core.leader_id();
                let local_fresh = crate::cluster::write_gate::local_fresh_for(
                    &runner.core,
                    &preference,
                    Instant::now() + READ_WAIT,
                )
                .await;
                let (parts, missing) = {
                    let state = runner.core.state();
                    validate_query_parts(
                        &state,
                        runner.me(),
                        manager.as_ref(),
                        rotate,
                        &order,
                        all_shards,
                        &preference,
                        local_fresh,
                    )
                };
                if let SearchPreference::OnlyNodes(selectors) = &preference
                    && !missing.is_empty()
                {
                    return Err(failed_to_error(super::steps::error_body(
                        400,
                        "illegal_argument_exception",
                        &only_nodes_error(selectors, &missing[0].0, missing[0].1),
                    )));
                }
                return run_across_parts(
                    &runner.core,
                    kind,
                    base,
                    &query,
                    &parsed,
                    &order,
                    parts,
                    missing,
                    false,
                )
                .await
                .map(|(value, order)| order.to_json_bytes(&value))
                .map_err(failed_to_error);
            }
            let rotate = runner.rotate.fetch_add(1, Ordering::Relaxed);
            run_across(
                &runner.core,
                kind,
                base,
                &query,
                &parsed,
                &copies,
                &index_filters,
                &fwd_params,
                rotate,
            )
            .await
            .map(|(value, order)| order.to_json_bytes(&value))
            .map_err(failed_to_error)
        }
    }
}

fn query_flag(query: &str, name: &str) -> bool {
    query.split('&').any(|pair| {
        let (k, v) = pair.split_once('=').unwrap_or((pair, "true"));
        k == name && (v.is_empty() || v.eq_ignore_ascii_case("true") || v == "1")
    })
}

#[allow(clippy::too_many_arguments)]
fn validate_query_parts(
    state: &ClusterState,
    me: &NodeId,
    manager: Option<&NodeId>,
    rotate: usize,
    order: &[String],
    all_shards: bool,
    preference: &SearchPreference,
    local_fresh: bool,
) -> (Vec<Part>, Vec<(String, u32)>) {
    let (all_targets, _) = super::placement::unit_targets_for(state, order, &BTreeMap::new());
    let match_node = selector_predicate(state, me, manager);
    let usable = |n: &NodeId| {
        if n == me {
            local_fresh
        } else {
            is_present(state, n)
        }
    };
    let targets = if all_shards {
        all_targets
    } else {
        let mut chosen = Vec::with_capacity(order.len());
        for name in order {
            let group: Vec<_> = all_targets
                .iter()
                .filter(|t| t.index == *name)
                .cloned()
                .collect();
            let pick = if *preference == SearchPreference::Default {
                group
                    .iter()
                    .find(|t| is_present(state, me) && t.serves_in_sync(me))
                    .or_else(|| {
                        group
                            .iter()
                            .find(|t| t.in_sync.iter().any(|n| is_present(state, n)))
                    })
                    .or_else(|| group.first())
                    .cloned()
            } else {
                let empty = BTreeMap::new();
                group
                    .iter()
                    .find(|t| {
                        let (parts, missing) = super::placement::assign_unit_parts(
                            std::slice::from_ref(*t),
                            &empty,
                            me,
                            &state.data_order,
                            rotate,
                            preference,
                            usable,
                            &match_node,
                        );
                        !parts.is_empty() && missing.is_empty()
                    })
                    .or_else(|| group.first())
                    .cloned()
            };
            if let Some(target) = pick {
                chosen.push(target);
            }
        }
        chosen
    };
    let empty = BTreeMap::new();
    let (parts, missing) = super::placement::assign_unit_parts(
        &targets,
        &empty,
        me,
        &state.data_order,
        rotate,
        preference,
        usable,
        &match_node,
    );
    (
        parts.into_iter().map(Part::from_unit_part).collect(),
        missing,
    )
}

fn any_unit_copies(state: &ClusterState, copies: &[IndexCopies]) -> Vec<IndexCopies> {
    copies
        .iter()
        .map(|entry| {
            let Some(meta) = state.index_by_name(&entry.name).filter(|m| m.is_split()) else {
                return entry.clone();
            };
            let mut in_sync = Vec::new();
            for (_, alloc) in meta.unit_allocations() {
                for node in &alloc.in_sync {
                    if !in_sync.contains(node) {
                        in_sync.push(node.clone());
                    }
                }
            }
            IndexCopies {
                name: entry.name.clone(),
                primary: entry.primary.clone(),
                in_sync,
                recovering: Vec::new(),
            }
        })
        .collect()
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
        let filters = BTreeMap::from([
            ("a".to_owned(), vec![r#"{"term":{"k":"k1"}}"#.to_owned()]),
            ("c".to_owned(), vec![r#"{"term":{"k":"k2"}}"#.to_owned()]),
        ]);
        let (parts, missing) = assign_parts(&indices, &filters, &n("n1"), &order, |_| true);
        assert!(missing.is_empty());
        let mut seen: Vec<&str> = parts
            .iter()
            .flat_map(|p| p.indices.iter().map(String::as_str))
            .collect();
        seen.sort_unstable();
        assert_eq!(seen, ["a", "b", "c"]);
        // n3 holds both b and c, so it takes them first; n1 keeps a.
        assert_eq!(parts[0].node, n("n3"));
        assert_eq!(
            parts[0].filters(),
            &BTreeMap::from([("c".to_owned(), vec![r#"{"term":{"k":"k2"}}"#.to_owned()])])
        );
        assert_eq!(
            parts[1].filters(),
            &BTreeMap::from([("a".to_owned(), vec![r#"{"term":{"k":"k1"}}"#.to_owned()])])
        );
        assert_eq!(parts.len(), 2);
    }

    #[test]
    fn an_index_without_a_usable_node_is_reported() {
        let indices = [copies("a", &["n1"]), copies("b", &["n2"])];
        let order = [n("n1"), n("n2")];
        let empty = BTreeMap::new();
        let (parts, missing) =
            assign_parts(&indices, &empty, &n("n1"), &order, |node| *node != n("n2"));
        assert_eq!(parts.len(), 1);
        assert_eq!(missing, ["b"]);
    }

    #[test]
    fn local_node_is_skipped_when_not_usable() {
        let indices = [copies("a", &["n1", "n2"])];
        let order = [n("n1"), n("n2")];
        let empty = BTreeMap::new();
        let (parts, missing) =
            assign_parts(&indices, &empty, &n("n1"), &order, |node| *node != n("n1"));
        assert!(missing.is_empty());
        assert_eq!(parts.len(), 1);
        assert_eq!(parts[0].node, n("n2"));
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

    #[test]
    fn msearch_raw_value_handles_escaped_quotes_and_nested_arrays() {
        let raw = br#"{"responses":[{"note":"a \"quoted\" [1,2] } value","grid":[[1,{"z":1,"a":2}],[3,4]],"buckets":{"b":1,"a":2}}]}"#;
        let (took, items) = extract_msearch_responses(raw).expect("parsed");
        assert_eq!(took, 0);
        assert_eq!(items.len(), 1);
        let text = std::str::from_utf8(items[0]).expect("utf8");
        assert!(
            text.contains(r#"\"quoted\""#),
            "escaped quotes lost: {text}"
        );
        let buckets = &text[text.find("\"buckets\"").unwrap()..];
        assert!(buckets.find("\"b\":1").unwrap() < buckets.find("\"a\":2").unwrap());
        let grid = &text[text.find("\"grid\"").unwrap()..];
        assert!(grid.find("\"z\":1").unwrap() < grid.find("\"a\":2").unwrap());
    }

    #[test]
    fn msearch_item_params_keep_outer_params_and_let_header_override() {
        let outer = BTreeMap::from([
            ("typed_keys".to_owned(), "true".to_owned()),
            ("rest_total_hits_as_int".to_owned(), "true".to_owned()),
            ("search_type".to_owned(), "query_then_fetch".to_owned()),
            ("max_concurrent_searches".to_owned(), "4".to_owned()),
        ]);
        let header = json!({"search_type": "dfs_query_then_fetch", "routing": "r1"});
        let merged = msearch_item_params(&outer, &header);
        assert_eq!(merged.get("typed_keys").map(String::as_str), Some("true"));
        assert_eq!(
            merged.get("rest_total_hits_as_int").map(String::as_str),
            Some("true")
        );
        assert_eq!(
            merged.get("search_type").map(String::as_str),
            Some("dfs_query_then_fetch")
        );
        assert_eq!(merged.get("routing").map(String::as_str), Some("r1"));
        assert!(!merged.contains_key("max_concurrent_searches"));
    }

    #[test]
    fn merge_validate_query_is_order_independent() {
        let order = vec!["a".to_owned(), "b".to_owned()];
        let ans_a = json!({
            "_shards": {"total": 1, "successful": 1, "failed": 0},
            "valid": true,
            "explanations": [{"index": "a", "shard": 0, "valid": true, "explanation": "ok-a"}],
        });
        let ans_b = json!({
            "_shards": {"total": 1, "successful": 1, "failed": 0},
            "valid": false,
            "error": "bad on b",
            "explanations": [{"index": "b", "shard": 0, "valid": false, "explanation": "err-b"}],
        });
        let ab = merge_validate_query(&[ans_a.clone(), ans_b.clone()], &order, 0);
        let ba = merge_validate_query(&[ans_b, ans_a], &order, 0);
        assert_eq!(ab, ba);
        assert_eq!(ab["_shards"]["total"], 2);
        assert_eq!(ab["_shards"]["successful"], 2);
        assert_eq!(ab["valid"], false);
        assert_eq!(ab["error"], "bad on b");
        assert_eq!(ab["explanations"][0]["index"], "a");
        assert_eq!(ab["explanations"][1]["index"], "b");
    }

    #[test]
    fn merge_mtermvectors_ids_prefers_found_then_error_then_miss() {
        let n1 = vec![
            json!({"_index": "a", "_id": "1", "found": false}),
            json!({"_index": "a", "_id": "2", "found": false}),
            json!({"_index": "a", "_id": "3", "found": false}),
        ];
        let n2 = vec![
            json!({"_index": "b", "_id": "1", "found": true, "term_vectors": {}}),
            json!({"_index": "b", "_id": "2", "error": {"type": "x", "reason": "boom"}}),
            json!({"_index": "b", "_id": "3", "found": false}),
        ];
        let merged = merge_mtermvectors_ids(vec![n1, n2], 3);
        assert_eq!(merged[0]["_index"], "b");
        assert_eq!(merged[0]["found"], true);
        assert_eq!(merged[1]["error"]["reason"], "boom");
        assert_eq!(merged[2]["found"], false);
    }

    #[test]
    fn async_search_keeps_every_header_that_can_carry_credentials() {
        let mut headers: Vec<(String, String)> = [
            "Authorization",
            "x-saml-response",
            "x-proxy-user",
            "securitytenant",
            "Cookie",
            "User-Agent",
        ]
        .iter()
        .map(|name| ((*name).to_owned(), "value".to_owned()))
        .collect();
        drop_unused_headers(&mut headers);
        let kept: Vec<&str> = headers.iter().map(|(name, _)| name.as_str()).collect();
        assert_eq!(
            kept,
            [
                "Authorization",
                "x-saml-response",
                "x-proxy-user",
                "securitytenant",
            ]
        );
    }

    #[test]
    fn fallback_refuses_filtered_aliases_only_on_older_peers() {
        assert_eq!(fallback_filters_allowed(false), Ok(()));
        let (status, body) = fallback_filters_allowed(true).expect_err("older peer refused");
        assert_eq!(status, 400);
        assert_eq!(body["error"]["type"], "illegal_argument_exception");
    }

    #[test]
    fn msearch_remaining_budget_stops_at_deadline() {
        let now = Instant::now();
        let deadline = now + Duration::from_secs(5);
        assert_eq!(
            remaining_budget(deadline, now),
            Some(Duration::from_secs(5))
        );
        assert_eq!(remaining_budget(deadline, deadline), None);
        assert_eq!(
            remaining_budget(deadline, deadline + Duration::from_secs(1)),
            None
        );
    }

    #[test]
    fn call_all_byte_cap_checks_limit_and_overflow() {
        let mut used = 0;
        assert!(track_answer_bytes(&mut used, 6, 10));
        assert_eq!(used, 6);
        assert!(track_answer_bytes(&mut used, 4, 10));
        assert_eq!(used, 10);
        assert!(!track_answer_bytes(&mut used, 1, 10));
        assert_eq!(used, 10);
        let mut near_max = usize::MAX - 2;
        assert!(!track_answer_bytes(&mut near_max, 3, usize::MAX));
        assert_eq!(near_max, usize::MAX - 2);
    }

    #[test]
    fn msearch_fallback_refuses_active_search_pipelines() {
        let empty = BTreeMap::new();
        assert_eq!(msearch_fallback_pipeline(&empty, &json!({}), None), Ok(()));
        assert_eq!(
            msearch_fallback_pipeline(&empty, &json!({}), Some("_none")),
            Ok(())
        );
        assert_eq!(
            msearch_fallback_pipeline(&empty, &json!({"search_pipeline": "_none"}), Some("def")),
            Ok(())
        );
        let with_param = BTreeMap::from([("search_pipeline".to_owned(), "p1".to_owned())]);
        assert_eq!(
            msearch_fallback_pipeline(&with_param, &json!({}), None).map_err(|(s, _)| s),
            Err(400)
        );
        assert_eq!(
            msearch_fallback_pipeline(&empty, &json!({"search_pipeline": "p2"}), None)
                .map_err(|(s, _)| s),
            Err(400)
        );
        assert_eq!(
            msearch_fallback_pipeline(&empty, &json!({}), Some("def")).map_err(|(s, _)| s),
            Err(400)
        );
    }
}
