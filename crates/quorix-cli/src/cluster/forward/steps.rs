//! A search over several nodes in two steps: every node runs the query step over its own
//! indices, the hits are merged here and only those that won are fetched. What the steps do and
//! how answers are merged is in `quorix_http::remote_search`; here are the calls.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::time::Duration;

use quorix_common::{ClusterState, NodeId};
use quorix_http::aggs_over_nodes::{self, AggsPlan, AggsReply};
use quorix_http::cluster_service::{NodeHttpRequest, NodeHttpResponse};
use quorix_http::core_handler::{Plan, Rendered, plan};
use quorix_http::remote_search::{
    DfsNeeds, DfsReply, DfsStep, FetchReply, FetchStep, Merged, PEER_HEADER, QueryReply, QueryStep,
    STEP_HEADER, merge,
};
use quorix_http::request_phases::{Phase, PhaseMillis, Running};
use quorix_search::quorix_query::GlobalDfsStats;
use serde_json::{Value, json};
use tokio::time::Instant;

use super::http_parts::percent_encode;
use super::placement::IndexCopies;
use super::split::{Part, assign_parts, call_all, without_params};
use super::{ForwardingHandler, READ_WAIT, is_present};

/// Parameters that shape the answer of a node, which has to stay a step answer.
const PRESENTATION_PARAMS: [&str; 8] = [
    "filter_path",
    "pretty",
    "human",
    "format",
    "rest_total_hits_as_int",
    "typed_keys",
    "source",
    "source_content_type",
];

/// Parameters of a search that also hold for the search of a collapsed group.
const GROUP_PARAMS: [&str; 6] = [
    "ignore_unavailable",
    "allow_no_indices",
    "expand_wildcards",
    "routing",
    "preference",
    "allow_partial_search_results",
];

/// The status and body of an error answer.
pub(super) type Failed = (u16, Value);

/// One search as the steps need it.
#[derive(Clone)]
pub(super) struct Search {
    /// The index expression.
    pub(super) expr: Option<String>,
    /// URL parameters.
    pub(super) params: BTreeMap<String, String>,
    /// The body.
    pub(super) body: Vec<u8>,
}

/// A DFS step that answered.
struct DfsAnswered {
    part: Part,
    reply: DfsReply,
}

/// A query step that answered.
pub(super) struct Answered {
    pub(super) part: Part,
    pub(super) reply: QueryReply,
}

/// The indices of a part that did not answer.
pub(super) struct Lost {
    pub(super) part: Part,
    pub(super) kind: String,
    pub(super) reason: String,
    /// Shards that the answer counts as failed for it.
    pub(super) shards: u64,
}

impl Lost {
    fn new(part: Part, kind: String, reason: String) -> Self {
        let shards = part.indices.len() as u64;
        Self {
            part,
            kind,
            reason,
            shards,
        }
    }
}

/// What the query steps of a search came to, before the winners are fetched.
pub(super) struct Queried {
    pub(super) answered: Vec<Answered>,
    pub(super) lost: Vec<Lost>,
    /// Indices that no usable node serves.
    pub(super) missing: Vec<String>,
}

pub(super) fn error_body(status: u16, kind: &str, reason: &str) -> Failed {
    (
        status,
        json!({"error": {"root_cause": [{"type": kind, "reason": reason}], "type": kind,
            "reason": reason}, "status": status}),
    )
}

pub(super) fn failure_entry(index: &str, node: Option<&NodeId>, kind: &str, reason: &str) -> Value {
    json!({"shard": 0, "index": index, "node": node.map(NodeId::as_str),
        "reason": {"type": kind, "reason": reason}})
}

/// Whether `node` runs this version, the only one that is asked for steps: the messages may
/// change with any version.
pub(super) fn speaks_steps(state: &ClusterState, node: &NodeId) -> bool {
    state
        .node(node)
        .is_some_and(|n| n.version == env!("CARGO_PKG_VERSION"))
}

/// The request of one step for `node`.
pub(super) fn step_request(
    base: &NodeHttpRequest,
    search: &Search,
    me: &NodeId,
    step: &str,
    body: Vec<u8>,
    timeout: Duration,
) -> NodeHttpRequest {
    let mut query: Vec<String> = Vec::with_capacity(search.params.len() + 1);
    for (key, value) in &search.params {
        if key == "search_pipeline" {
            continue;
        }
        query.push(format!("{}={}", percent_encode(key), percent_encode(value)));
    }
    // The coordinating node executes the search pipeline once for the whole request.
    query.push("search_pipeline=_none".to_owned());
    let query = without_params(&query.join("&"), &PRESENTATION_PARAMS);
    let mut path = match &search.expr {
        Some(expr) => {
            let names: Vec<String> = expr.split(',').map(percent_encode).collect();
            format!("/{}/_search", names.join(","))
        }
        None => "/_search".to_owned(),
    };
    if !query.is_empty() {
        path.push('?');
        path.push_str(&query);
    }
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
            ]
            .iter()
            .any(|dropped| name.eq_ignore_ascii_case(dropped))
        })
        .cloned()
        .collect();
    headers.push(("content-type".to_owned(), "application/json".to_owned()));
    headers.push((STEP_HEADER.to_owned(), step.to_owned()));
    // For a step on this node; the call to another node sets its own.
    headers.push((PEER_HEADER.to_owned(), me.as_str().to_owned()));
    NodeHttpRequest {
        method: "POST".to_owned(),
        path,
        headers,
        node_identity: base.node_identity,
        body: body.into(),
        timeout,
    }
}

impl ForwardingHandler {
    /// Runs `search` over the indices of `copies` in two steps. `None` when it has to be run
    /// the other way, by merging whole answers.
    pub(super) async fn search_in_steps(
        &self,
        base: &NodeHttpRequest,
        search: &Search,
        copies: &[IndexCopies],
    ) -> Option<Result<Rendered, Failed>> {
        let param = |name: &str, default: bool| match search.params.get(name) {
            Some(value) => value != "false",
            None => default,
        };
        let targets = self
            .engine
            .resolve_search_targets(
                search.expr.as_deref(),
                param("ignore_unavailable", false),
                param("allow_no_indices", true),
            )
            .ok()?;
        let unassigned = u64::from(targets.unassigned_shards);
        let names = targets.indices;
        let plan = plan(
            &self.engine,
            search.expr.as_deref(),
            &names,
            &search.body,
            &search.params,
        )?;
        if let Some(reason) = &plan.refusal {
            return Some(Err(error_body(400, "illegal_argument_exception", reason)));
        }
        let copies: Vec<IndexCopies> = names
            .iter()
            .filter_map(|name| copies.iter().find(|c| c.name == *name).cloned())
            .collect();
        if copies.len() != names.len() {
            return None;
        }
        let running = self.engine.request_stats().begin(None);
        let mut found =
            Box::pin(self.run_steps(base, search, &plan, &names, &copies, unassigned, false)).await;
        if let Some(Ok(found)) = &mut found {
            found.shards_total += unassigned;
            found.shards_unavailable = unassigned;
            running.finish();
        }
        found
    }

    /// `_count` as a search without hits, which keeps the filter of an alias.
    pub(super) async fn count_in_steps(
        &self,
        base: &NodeHttpRequest,
        mut search: Search,
        copies: &[IndexCopies],
    ) -> Option<Result<Vec<u8>, Failed>> {
        let mut body = if search.body.trim_ascii().is_empty() {
            serde_json::Map::new()
        } else {
            serde_json::from_slice(&search.body).ok()?
        };
        // Only what a count takes; another key is refused where it is run.
        if body.keys().any(|key| key != "query") {
            return None;
        }
        body.insert("size".to_owned(), json!(0));
        body.insert("track_total_hits".to_owned(), json!(true));
        if let Some(score) = search.params.remove("min_score") {
            body.insert("min_score".to_owned(), json!(score.parse::<f32>().ok()?));
        }
        search.body = serde_json::to_vec(&body).ok()?;
        let found = match self.search_in_steps(base, &search, copies).await? {
            Ok(found) => found,
            Err(error) => return Some(Err(error)),
        };
        let mut answer = json!({
            "count": found.total.map_or(0, |total| total.value),
            "_shards": {"total": found.shards_total,
                "successful": found.shards_successful(),
                "skipped": found.shards_skipped, "failed": found.shards_failed},
        });
        if !found.failures.is_empty() {
            answer["_shards"]["failures"] = Value::Array(found.failures);
        }
        Some(
            serde_json::to_vec(&answer)
                .map_err(|_| error_body(500, "exception", "the count could not be written")),
        )
    }

    #[allow(clippy::too_many_arguments)]
    async fn run_steps(
        &self,
        base: &NodeHttpRequest,
        search: &Search,
        plan: &Plan,
        names: &[String],
        copies: &[IndexCopies],
        unassigned: u64,
        // A search for the hits of a group belongs to the expand phase of its search.
        nested: bool,
    ) -> Option<Result<Rendered, Failed>> {
        let started = Instant::now();
        let stats = self.engine.request_stats();
        let phase = |phase: Phase| (!nested).then(|| stats.begin(Some(phase)));
        let mut spent: PhaseMillis = [0; 6];
        // The whole way has one deadline; a node has its own share of the grace to say so.
        let deadline = started
            + plan.timeout.map_or(READ_WAIT, |limit| {
                limit.saturating_add(Duration::from_secs(1)).min(READ_WAIT)
            });
        let me = self.me().clone();
        let lease = Duration::from_millis(self.core.settings.raft_timing.election_timeout_max_ms);
        let local_fresh = self.core.is_caught_up()
            && crate::cluster::write_gate::check_lease(&self.core, lease).is_ok();
        let (parts, missing) = {
            let state = self.core.state();
            let (parts, missing) = assign_parts(copies, &me, &state.data_order, |n| {
                if *n == me {
                    local_fresh
                } else {
                    is_present(&state, n)
                }
            });
            let (parts, missing) = if !missing.is_empty() && is_present(&state, &me) {
                assign_parts(copies, &me, &state.data_order, |n| is_present(&state, n))
            } else {
                (parts, missing)
            };
            if parts.iter().any(|p| !speaks_steps(&state, &p.node)) {
                return None;
            }
            (parts, missing)
        };
        let raw_body = match &plan.step_body {
            Some(bytes) => bytes.as_slice(),
            None => search.body.as_slice(),
        };
        let rewritten_search;
        let search = if plan.step_body.is_some()
            && (search.params.contains_key("size")
                || (plan.pipeline.is_some()
                    && search.params.keys().any(|k| {
                        matches!(
                            k.as_str(),
                            "search_pipeline"
                                | "from"
                                | "track_total_hits"
                                | "explain"
                                | "track_scores"
                                | "terminate_after"
                                | "version"
                                | "seq_no_primary_term"
                                | "timeout"
                                | "profile"
                        )
                    }))) {
            let mut updated = search.clone();
            updated.params.remove("size");
            if plan.pipeline.is_some() {
                for key in [
                    "search_pipeline",
                    "from",
                    "track_total_hits",
                    "explain",
                    "track_scores",
                    "terminate_after",
                    "version",
                    "seq_no_primary_term",
                    "timeout",
                    "profile",
                ] {
                    updated.params.remove(key);
                }
            }
            rewritten_search = updated;
            &rewritten_search
        } else {
            search
        };
        let resolved_body = match self.resolve_doc_refs(base, names, raw_body, deadline).await {
            Ok(resolved) => resolved,
            Err(error) => return Some(Err(error)),
        };
        let body = String::from_utf8(resolved_body.unwrap_or_else(|| raw_body.to_vec())).ok()?;

        let querying = phase(Phase::Query);
        let (parts, dfs_lost, dfs_missing, global_stats) = if plan.dfs {
            match self
                .dfs_steps(
                    base, search, plan, &body, names, copies, parts, missing, None, deadline,
                )
                .await
            {
                Ok(done) => done,
                Err(error) => return Some(Err(error)),
            }
        } else {
            (parts, Vec::new(), missing, None)
        };
        let (mut answered, mut lost, refused) = self
            .query_steps(
                base,
                search,
                plan,
                &body,
                names,
                parts,
                global_stats.as_ref(),
                deadline,
            )
            .await;
        // Another copy in sync gets one try.
        if !lost.is_empty() {
            let failed: Vec<NodeId> = lost.iter().map(|l| l.part.node.clone()).collect();
            let wanted: Vec<IndexCopies> = copies
                .iter()
                .filter(|c| lost.iter().any(|l| l.part.indices.contains(&c.name)))
                .cloned()
                .collect();
            // The id of a scroll names one context of a node.
            let taken: Vec<NodeId> = if search.params.contains_key("scroll") {
                answered.iter().map(|a| a.part.node.clone()).collect()
            } else {
                Vec::new()
            };
            let (again, _) = {
                let state = self.core.state();
                assign_parts(&wanted, &me, &state.data_order, |n| {
                    !failed.contains(n) && is_present(&state, n) && speaks_steps(&state, n)
                })
            };
            let again: Vec<Part> = again
                .into_iter()
                .filter(|p| !taken.contains(&p.node))
                .collect();
            let retried: Vec<String> = again.iter().flat_map(|p| p.indices.clone()).collect();
            for part in &mut lost {
                part.part.indices.retain(|name| !retried.contains(name));
            }
            lost.retain(|l| !l.part.indices.is_empty());
            let (more, also_lost, also_refused) = self
                .query_steps(
                    base,
                    search,
                    plan,
                    &body,
                    names,
                    again,
                    global_stats.as_ref(),
                    deadline,
                )
                .await;
            answered.extend(more);
            lost.extend(also_lost);
            if let Some(error) = also_refused {
                self.release(base, search, &answered, deadline).await;
                self.close_scrolls(base, &answered).await;
                return Some(Err(error));
            }
        }
        if let Some(error) = refused {
            self.release(base, search, &answered, deadline).await;
            self.close_scrolls(base, &answered).await;
            return Some(Err(error));
        }

        lost.extend(dfs_lost);
        let queried = Queried {
            answered,
            lost,
            missing: dfs_missing,
        };
        // Nodes that answered found the request wrong for their indices.
        let status = if queried.lost.is_empty() && queried.missing.is_empty() {
            400
        } else {
            503
        };
        let mut out = match self
            .counted(base, search, plan, &queried, status, deadline)
            .await
        {
            Ok(out) => out,
            Err(error) => {
                self.close_scrolls(base, &queried.answered).await;
                return Some(Err(error));
            }
        };
        spent[Phase::Query as usize] = querying.map_or(0, Running::finish);
        let Queried {
            mut answered,
            lost,
            missing,
        } = queried;
        if !nested && search.params.contains_key("scroll") {
            out.scroll_id = Some(super::cross_cursor::scroll_id(
                search, plan, names, &answered, &lost, &missing, unassigned,
            ));
        }

        let replies: Vec<&QueryReply> = answered.iter().map(|a| &a.reply).collect();
        let (merged, scores) = match &plan.hybrid {
            Some(spec) => match quorix_http::remote_search::merge_hybrid(spec, names, &replies) {
                Ok(fused) => (fused.merged, Some(fused.scores)),
                Err(err) => {
                    self.release(base, search, &answered, deadline).await;
                    self.close_scrolls(base, &answered).await;
                    return Some(Err(error_body(
                        err.status_code(),
                        err.error_type(),
                        &err.to_string(),
                    )));
                }
            },
            None => (merge(&plan.merge, names, &replies), None),
        };
        if let Err(error) = self
            .reduced(base, search, plan, names, &mut answered, &mut out, deadline)
            .await
        {
            self.close_scrolls(base, &answered).await;
            return Some(Err(error));
        }
        if let Some(suggest_req) = &plan.suggest {
            match merge_suggest(suggest_req, plan.typed_keys, &mut answered) {
                Ok(json) => out.suggest = json,
                Err(error) => {
                    self.release(base, search, &answered, deadline).await;
                    self.close_scrolls(base, &answered).await;
                    return Some(Err(error));
                }
            }
        }
        let fetching = phase(Phase::Fetch);
        let (hits, groups) = match self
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
            .await
        {
            Ok(found) => found,
            Err(error) => {
                self.close_scrolls(base, &answered).await;
                return Some(Err(error));
            }
        };
        spent[Phase::Fetch as usize] = fetching.map_or(0, Running::finish);
        out.hits = hits;
        if let Err(err) =
            quorix_http::core_handler::apply_response_pipeline(&self.engine, plan, &mut out)
        {
            self.close_scrolls(base, &answered).await;
            return Some(Err(error_body(
                err.status_code(),
                err.error_type(),
                &err.to_string(),
            )));
        }
        if !plan.inner.is_empty() {
            let expanding = phase(Phase::Expand);
            if let Err(error) = self
                .expand(base, search, plan, names, copies, &groups, &mut out.hits)
                .await
            {
                self.close_scrolls(base, &answered).await;
                return Some(Err(error));
            }
            spent[Phase::Expand as usize] = expanding.map_or(0, Running::finish);
        }
        out.phase_took = plan.phase_took.then_some(spent);
        fill(&mut out, plan, &merged);
        let profile: Vec<Value> = answered
            .iter_mut()
            .filter_map(|a| a.reply.profile.take())
            .flatten()
            .collect();
        out.profile = (!profile.is_empty()).then_some(profile);
        out.took = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
        Some(Ok(out))
    }

    /// Puts the aggregations of the query steps into `out`. The contexts of a search that
    /// fails here are freed.
    #[allow(clippy::too_many_arguments)]
    pub(super) async fn reduced(
        &self,
        base: &NodeHttpRequest,
        search: &Search,
        plan: &Plan,
        names: &[String],
        answered: &mut [Answered],
        out: &mut Rendered,
        deadline: Instant,
    ) -> Result<(), Failed> {
        let Some(aggs) = &plan.aggs else {
            return Ok(());
        };
        let replies = answered.iter_mut().filter_map(|a| a.reply.aggs.take());
        // Indices that failed have no say, not even with the types of their fields.
        let failed = |name: &String| {
            let mut entries = out.failures.iter();
            entries.any(|entry| entry["index"].as_str() == Some(name))
        };
        let kept: Vec<String> = names.iter().filter(|n| !failed(n)).cloned().collect();
        match self.reduce_aggs(aggs, &kept, replies.collect()).await {
            Ok(json) => {
                let mut aggregations = Some(json);
                plan.repair_rollup(&mut aggregations);
                out.aggregations = aggregations;
                Ok(())
            }
            Err(error) => {
                self.release(base, search, answered, deadline).await;
                Err(error)
            }
        }
    }

    /// Frees the scroll contexts of a first page that failed.
    async fn close_scrolls(&self, base: &NodeHttpRequest, answered: &[Answered]) {
        let held = answered
            .iter()
            .filter_map(|a| Some((a.part.node.clone(), a.reply.scroll.clone()?)))
            .collect();
        self.close_on_nodes(base, "/_search/scroll", "scroll_id", held)
            .await;
    }

    /// The shard counts of the query steps, or the error when too many of them failed. The
    /// contexts of a failed search are freed.
    pub(super) async fn counted(
        &self,
        base: &NodeHttpRequest,
        search: &Search,
        plan: &Plan,
        queried: &Queried,
        failed_status: u16,
        deadline: Instant,
    ) -> Result<Rendered, Failed> {
        let Queried {
            answered,
            lost,
            missing,
        } = queried;
        let mut out = Rendered {
            batched_reduce_size: plan.batched_reduce_size,
            ..Rendered::default()
        };
        for lost in lost {
            // Both numbers can come from the id that a client sent.
            out.shards_total = out.shards_total.saturating_add(lost.shards);
            out.shards_failed = out.shards_failed.saturating_add(lost.shards);
            for index in &lost.part.indices {
                out.failures.push(failure_entry(
                    index,
                    Some(&lost.part.node),
                    &lost.kind,
                    &lost.reason,
                ));
            }
        }
        for index in missing {
            out.shards_total = out.shards_total.saturating_add(1);
            out.shards_failed = out.shards_failed.saturating_add(1);
            out.failures.push(failure_entry(
                index,
                None,
                "no_shard_available_action_exception",
                "no node holds an in-sync copy",
            ));
        }
        for answer in answered {
            let counts: Value = serde_json::from_str(answer.reply.shards.get()).unwrap_or_default();
            let count = |key: &str| counts.get(key).and_then(Value::as_u64).unwrap_or(0);
            out.shards_total = out.shards_total.saturating_add(count("total"));
            out.shards_skipped = out.shards_skipped.saturating_add(count("skipped"));
            out.shards_failed = out.shards_failed.saturating_add(count("failed"));
            if let Some(list) = counts.get("failures").and_then(Value::as_array) {
                out.failures.extend(list.iter().cloned());
            }
        }
        let reason = if out.shards_total > 0 && out.shards_failed >= out.shards_total {
            "all shards failed"
        } else if !plan.allow_partial && out.shards_failed > 0 {
            "Partial shards failure"
        } else {
            return Ok(out);
        };
        self.release(base, search, answered, deadline).await;
        let status = if reason == "Partial shards failure" && failed_status == 400 {
            503
        } else {
            failed_status
        };
        Err(all_failed(status, reason, &out.failures))
    }

    /// Reduces the aggregations of the nodes, away from the threads that serve connections.
    async fn reduce_aggs(
        &self,
        plan: &AggsPlan,
        names: &[String],
        replies: Vec<AggsReply>,
    ) -> Result<String, Failed> {
        let engine = Arc::clone(&self.engine);
        let (plan, names) = (plan.clone(), names.to_vec());
        let work = move || aggs_over_nodes::reduce(&engine, &plan, &names, replies);
        tokio::task::spawn_blocking(work).await.unwrap_or_else(|_| {
            let reason = "the aggregations could not be reduced";
            Err(error_body(500, "exception", reason))
        })
    }

    /// Collects and merges cluster-wide DFS statistics across `parts` before the query step.
    /// Runs a single follow-up fill round only when nodes discovered different fields or terms.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub(super) async fn dfs_steps(
        &self,
        base: &NodeHttpRequest,
        search: &Search,
        plan: &Plan,
        body: &str,
        names: &[String],
        copies: &[IndexCopies],
        parts: Vec<Part>,
        missing: Vec<String>,
        per_node_pit: Option<(&Value, &BTreeMap<String, String>)>,
        deadline: Instant,
    ) -> Result<(Vec<Part>, Vec<Lost>, Vec<String>, Option<GlobalDfsStats>), Failed> {
        let me = self.me().clone();
        let (mut answered, mut lost, refused) = self
            .gather_dfs(
                base,
                search,
                body,
                plan.now,
                parts,
                None,
                per_node_pit,
                deadline,
            )
            .await;
        if !lost.is_empty() && per_node_pit.is_none() {
            let failed: Vec<NodeId> = lost.iter().map(|l| l.part.node.clone()).collect();
            let wanted: Vec<IndexCopies> = copies
                .iter()
                .filter(|c| lost.iter().any(|l| l.part.indices.contains(&c.name)))
                .cloned()
                .collect();
            let (again, _) = {
                let state = self.core.state();
                assign_parts(&wanted, &me, &state.data_order, |n| {
                    !failed.contains(n) && is_present(&state, n) && speaks_steps(&state, n)
                })
            };
            let retried: Vec<String> = again.iter().flat_map(|p| p.indices.clone()).collect();
            for part in &mut lost {
                part.part.indices.retain(|name| !retried.contains(name));
            }
            lost.retain(|l| !l.part.indices.is_empty());
            let (more, also_lost, also_refused) = self
                .gather_dfs(
                    base,
                    search,
                    body,
                    plan.now,
                    again,
                    None,
                    per_node_pit,
                    deadline,
                )
                .await;
            answered.extend(more);
            lost.extend(also_lost);
            if let Some(error) = also_refused {
                return Err(error);
            }
        }
        if let Some(error) = refused {
            return Err(error);
        }
        if answered.is_empty() || (!plan.allow_partial && (!lost.is_empty() || !missing.is_empty()))
        {
            let mut failures = Vec::new();
            for l in &lost {
                for index in &l.part.indices {
                    failures.push(failure_entry(index, Some(&l.part.node), &l.kind, &l.reason));
                }
            }
            for index in &missing {
                failures.push(failure_entry(
                    index,
                    None,
                    "no_shard_available_action_exception",
                    "no node holds an in-sync copy",
                ));
            }
            let reason = if answered.is_empty() {
                "all shards failed"
            } else {
                "Partial shards failure"
            };
            return Err(all_failed(503, reason, &failures));
        }
        // Order by the request's index order so similarity fallback matches a single node
        // regardless of which node replied first.
        answered.sort_by_key(|a| {
            a.part
                .indices
                .iter()
                .filter_map(|name| names.iter().position(|n| n == name))
                .min()
                .unwrap_or(usize::MAX)
        });
        let mut global = GlobalDfsStats::default();
        let mut all_fields = BTreeSet::new();
        let mut all_terms = BTreeSet::new();
        for answer in &answered {
            global.merge_node(&answer.reply.stats);
            all_fields.extend(answer.reply.needs.fields.iter().cloned());
            all_terms.extend(answer.reply.needs.terms.iter().cloned());
        }
        let mut fill_parts = Vec::new();
        let mut fill_requests = Vec::new();
        for answer in &answered {
            let have_fields: BTreeSet<&str> = answer
                .reply
                .needs
                .fields
                .iter()
                .map(String::as_str)
                .collect();
            let have_terms: BTreeSet<(&str, &[u8])> = answer
                .reply
                .needs
                .terms
                .iter()
                .map(|(f, t)| (f.as_str(), t.as_slice()))
                .collect();
            let missing_fields: Vec<String> = all_fields
                .iter()
                .filter(|f| !have_fields.contains(f.as_str()))
                .cloned()
                .collect();
            let missing_terms: Vec<(String, Vec<u8>)> = all_terms
                .iter()
                .filter(|(f, t)| !have_terms.contains(&(f.as_str(), t.as_slice())))
                .cloned()
                .collect();
            if missing_fields.is_empty() && missing_terms.is_empty() {
                continue;
            }
            let step = DfsStep {
                body: body_with_pit(body, &answer.part.node, per_node_pit),
                indices: answer.part.indices.clone(),
                now: plan.now,
                fill: Some(DfsNeeds {
                    fields: missing_fields,
                    terms: missing_terms,
                }),
            };
            let request = step_request(
                base,
                search,
                self.me(),
                "dfs",
                serde_json::to_vec(&step).unwrap_or_default(),
                Self::call_timeout(deadline),
            );
            fill_parts.push(answer.part.clone());
            fill_requests.push((answer.part.node.clone(), request));
        }
        if !fill_requests.is_empty() {
            let results = call_all(&self.core, fill_requests).await;
            for (part, result) in fill_parts.into_iter().zip(results) {
                match result {
                    Ok(answer) if answer.status == 200 => {
                        match serde_json::from_slice::<DfsReply>(&answer.body) {
                            Ok(reply) => global.merge_stats_only(&reply.stats),
                            Err(_) if !plan.allow_partial => {
                                let failures: Vec<Value> = part
                                    .indices
                                    .iter()
                                    .map(|index| {
                                        failure_entry(
                                            index,
                                            Some(&part.node),
                                            "illegal_state_exception",
                                            "the answer of the node could not be read",
                                        )
                                    })
                                    .collect();
                                return Err(all_failed(503, "Partial shards failure", &failures));
                            }
                            Err(_) => {}
                        }
                    }
                    Ok(answer)
                        if (answer.status == 503 || answer.status == 429)
                            && !has_too_many_buckets(&answer) =>
                    {
                        if !plan.allow_partial {
                            let (kind, reason) = error_of_answer(&answer);
                            let failures: Vec<Value> = part
                                .indices
                                .iter()
                                .map(|index| failure_entry(index, Some(&part.node), &kind, &reason))
                                .collect();
                            return Err(all_failed(503, "Partial shards failure", &failures));
                        }
                    }
                    Ok(answer) => {
                        let value = serde_json::from_slice(&answer.body).unwrap_or_else(|_| {
                            let (kind, reason) = error_of_answer(&answer);
                            error_body(answer.status, &kind, &reason).1
                        });
                        return Err((answer.status, value));
                    }
                    Err(err) if !plan.allow_partial => {
                        let failures: Vec<Value> = part
                            .indices
                            .iter()
                            .map(|index| {
                                failure_entry(index, Some(&part.node), &err.error_type, &err.reason)
                            })
                            .collect();
                        return Err(all_failed(503, "Partial shards failure", &failures));
                    }
                    Err(_) => {}
                }
            }
        }
        let surviving: Vec<Part> = answered.into_iter().map(|a| a.part).collect();
        Ok((surviving, lost, missing, Some(global)))
    }

    #[allow(clippy::too_many_arguments)]
    async fn gather_dfs(
        &self,
        base: &NodeHttpRequest,
        search: &Search,
        body: &str,
        now: i64,
        parts: Vec<Part>,
        fill: Option<DfsNeeds>,
        per_node_pit: Option<(&Value, &BTreeMap<String, String>)>,
        deadline: Instant,
    ) -> (Vec<DfsAnswered>, Vec<Lost>, Option<Failed>) {
        let requests: Vec<(NodeId, NodeHttpRequest)> = parts
            .iter()
            .map(|part| {
                let step = DfsStep {
                    body: body_with_pit(body, &part.node, per_node_pit),
                    indices: part.indices.clone(),
                    now,
                    fill: fill.clone(),
                };
                let request = step_request(
                    base,
                    search,
                    self.me(),
                    "dfs",
                    serde_json::to_vec(&step).unwrap_or_default(),
                    Self::call_timeout(deadline),
                );
                (part.node.clone(), request)
            })
            .collect();
        let results = call_all(&self.core, requests).await;
        let mut answered = Vec::new();
        let mut lost = Vec::new();
        let mut refused = None;
        for (part, result) in parts.into_iter().zip(results) {
            match result {
                Ok(answer) if answer.status == 200 => {
                    match serde_json::from_slice::<DfsReply>(&answer.body) {
                        Ok(reply) => answered.push(DfsAnswered { part, reply }),
                        Err(_) => lost.push(Lost::new(
                            part,
                            "illegal_state_exception".to_owned(),
                            "the answer of the node could not be read".to_owned(),
                        )),
                    }
                }
                Ok(answer)
                    if (answer.status == 503 || answer.status == 429)
                        && !has_too_many_buckets(&answer) =>
                {
                    let (kind, reason) = error_of_answer(&answer);
                    lost.push(Lost::new(part, kind, reason));
                }
                Ok(answer) => {
                    refused.get_or_insert_with(|| {
                        let value = serde_json::from_slice(&answer.body).unwrap_or_else(|_| {
                            let (kind, reason) = error_of_answer(&answer);
                            error_body(answer.status, &kind, &reason).1
                        });
                        (answer.status, value)
                    });
                }
                Err(err) => lost.push(Lost::new(part, err.error_type.clone(), err.reason.clone())),
            }
        }
        (answered, lost, refused)
    }

    /// The query step on every part at once. The third value is the first answer that refuses
    /// the request itself.
    #[allow(clippy::too_many_arguments)]
    async fn query_steps(
        &self,
        base: &NodeHttpRequest,
        search: &Search,
        plan: &Plan,
        body: &str,
        names: &[String],
        parts: Vec<Part>,
        global_stats: Option<&GlobalDfsStats>,
        deadline: Instant,
    ) -> (Vec<Answered>, Vec<Lost>, Option<Failed>) {
        let requests: Vec<(NodeId, NodeHttpRequest)> = parts
            .iter()
            .map(|part| {
                let step = QueryStep {
                    body: body.to_owned(),
                    indices: part.indices.clone(),
                    several: names.len() > 1,
                    named_scores: plan.named_scores,
                    now: plan.now,
                    global_stats: global_stats.cloned(),
                    hybrid_fetch_depth: plan.hybrid.as_ref().map(|h| h.fetch_depth),
                };
                let request = step_request(
                    base,
                    search,
                    self.me(),
                    "query",
                    serde_json::to_vec(&step).unwrap_or_default(),
                    Self::call_timeout(deadline),
                );
                (part.node.clone(), request)
            })
            .collect();
        self.gather(parts, requests).await
    }

    /// Sends the query step of every part and sorts the answers. The third value is the first
    /// one that refuses the request itself.
    pub(super) async fn gather(
        &self,
        parts: Vec<Part>,
        requests: Vec<(NodeId, NodeHttpRequest)>,
    ) -> (Vec<Answered>, Vec<Lost>, Option<Failed>) {
        let results = call_all(&self.core, requests).await;
        let mut answered = Vec::new();
        let mut lost = Vec::new();
        let mut refused = None;
        for (part, result) in parts.into_iter().zip(results) {
            match result {
                Ok(answer) if answer.status == 200 => match QueryReply::read(&answer.body) {
                    Ok(reply) => answered.push(Answered { part, reply }),
                    Err(_) => lost.push(Lost::new(
                        part,
                        "illegal_state_exception".to_owned(),
                        "the answer of the node could not be read".to_owned(),
                    )),
                },
                // The node cannot serve now; another copy may.
                Ok(answer)
                    if (answer.status == 503 || answer.status == 429)
                        && !has_too_many_buckets(&answer) =>
                {
                    let (kind, reason) = error_of_answer(&answer);
                    lost.push(Lost::new(part, kind, reason));
                }
                Ok(answer) => {
                    refused.get_or_insert_with(|| {
                        let value = serde_json::from_slice(&answer.body).unwrap_or_else(|_| {
                            let (kind, reason) = error_of_answer(&answer);
                            error_body(answer.status, &kind, &reason).1
                        });
                        (answer.status, value)
                    });
                }
                Err(err) => lost.push(Lost::new(part, err.error_type.clone(), err.reason.clone())),
            }
        }
        (answered, lost, refused)
    }

    /// Frees the contexts of query steps whose hits are not wanted.
    pub(super) async fn release(
        &self,
        base: &NodeHttpRequest,
        search: &Search,
        answered: &[Answered],
        deadline: Instant,
    ) {
        let requests: Vec<(NodeId, NodeHttpRequest)> = answered
            .iter()
            .filter_map(|answer| {
                let step = FetchStep {
                    context: answer.reply.context.clone()?,
                    hits: Vec::new(),
                    scores: Vec::new(),
                };
                let request = step_request(
                    base,
                    search,
                    self.me(),
                    "fetch",
                    serde_json::to_vec(&step).unwrap_or_default(),
                    Self::call_timeout(deadline),
                );
                Some((answer.part.node.clone(), request))
            })
            .collect();
        // A node that does not hear it frees the context when its time is over.
        drop(call_all(&self.core, requests).await);
    }

    /// Fetches the winners, one call per node, and returns them in page order with the value of
    /// their collapse field.
    #[allow(clippy::too_many_arguments)]
    pub(super) async fn fetch_steps(
        &self,
        base: &NodeHttpRequest,
        search: &Search,
        plan: &Plan,
        answered: &[Answered],
        merged: &Merged,
        fused_scores: Option<&[u32]>,
        out: &mut Rendered,
        deadline: Instant,
    ) -> Result<(Vec<String>, Vec<Value>), Failed> {
        let mut asked: Vec<Vec<u32>> = vec![Vec::new(); answered.len()];
        let mut asked_scores: Vec<Vec<u32>> = vec![Vec::new(); answered.len()];
        for (pos, winner) in merged.page.iter().enumerate() {
            asked[winner.part].push(winner.hit);
            if let Some(scores) = fused_scores
                && let Some(&bits) = scores.get(pos)
            {
                asked_scores[winner.part].push(bits);
            }
        }
        let mut parts = Vec::new();
        let mut requests = Vec::new();
        for (part, answer) in answered.iter().enumerate() {
            let Some(context) = answer.reply.context.clone() else {
                continue;
            };
            let step = FetchStep {
                context,
                hits: asked[part].clone(),
                scores: asked_scores[part].clone(),
            };
            let request = step_request(
                base,
                search,
                self.me(),
                "fetch",
                serde_json::to_vec(&step).unwrap_or_default(),
                Self::call_timeout(deadline),
            );
            parts.push(part);
            requests.push((answer.part.node.clone(), request));
        }
        let results = call_all(&self.core, requests).await;
        let mut fetched: Vec<Option<std::vec::IntoIter<(String, Value)>>> =
            answered.iter().map(|_| None).collect();
        for (part, result) in parts.into_iter().zip(results) {
            let wanted = asked[part].len();
            if wanted == 0 {
                continue;
            }
            let reply = match result {
                Ok(answer) if answer.status == 200 => {
                    serde_json::from_slice::<FetchReply>(&answer.body)
                        .ok()
                        .filter(|reply| reply.hits.len() == wanted)
                        .ok_or_else(|| {
                            (
                                "illegal_state_exception".to_owned(),
                                "the answer of the node could not be read".to_owned(),
                            )
                        })
                }
                Ok(answer) => Err(error_of_answer(&answer)),
                Err(err) => Err((err.error_type, err.reason)),
            };
            match reply {
                Ok(reply) => {
                    let mut groups = reply.groups.into_iter();
                    fetched[part] = Some(
                        reply
                            .hits
                            .into_iter()
                            .map(|hit| {
                                (
                                    String::from(Box::<str>::from(hit)),
                                    groups.next().unwrap_or(Value::Null),
                                )
                            })
                            .collect::<Vec<_>>()
                            .into_iter(),
                    );
                }
                Err((kind, reason)) => {
                    let lost = &answered[part].part;
                    for index in &lost.indices {
                        out.shards_failed = out.shards_failed.saturating_add(1);
                        out.failures
                            .push(failure_entry(index, Some(&lost.node), &kind, &reason));
                    }
                }
            }
        }
        if !plan.allow_partial && out.shards_failed > 0 {
            return Err(all_failed(503, "Partial shards failure", &out.failures));
        }
        if out.shards_total > 0 && out.shards_failed >= out.shards_total {
            return Err(all_failed(503, "all shards failed", &out.failures));
        }
        let mut hits = Vec::with_capacity(merged.page.len());
        let mut groups = Vec::with_capacity(merged.page.len());
        for winner in &merged.page {
            if let Some((hit, group)) = fetched[winner.part].as_mut().and_then(Iterator::next) {
                hits.push(hit);
                groups.push(group);
            }
        }
        Ok((hits, groups))
    }

    /// Fills the `inner_hits` of collapsed groups: one search over all nodes for each.
    #[allow(clippy::too_many_arguments)]
    async fn expand(
        &self,
        base: &NodeHttpRequest,
        search: &Search,
        plan: &Plan,
        names: &[String],
        copies: &[IndexCopies],
        groups: &[Value],
        hits: &mut [String],
    ) -> Result<(), Failed> {
        let params: BTreeMap<String, String> = search
            .params
            .iter()
            .filter(|(key, _)| GROUP_PARAMS.contains(&key.as_str()))
            .map(|(key, value)| (key.clone(), value.clone()))
            .collect();
        for (hit, value) in hits.iter_mut().zip(groups) {
            let mut members = Vec::with_capacity(plan.inner.len());
            for inner in &plan.inner {
                let search = Search {
                    expr: search.expr.clone(),
                    params: params.clone(),
                    body: plan.inner_body(inner, value),
                };
                let unsupported = || {
                    error_body(
                        400,
                        "illegal_argument_exception",
                        "these [inner_hits] cannot be used over indices that live on different \
                         nodes",
                    )
                };
                let mut group = quorix_http::core_handler::plan(
                    &self.engine,
                    search.expr.as_deref(),
                    names,
                    &search.body,
                    &search.params,
                )
                .ok_or_else(unsupported)?;
                group.now = plan.now;
                let found = Box::pin(self.run_steps(base, &search, &group, names, copies, 0, true))
                    .await
                    .ok_or_else(unsupported)??;
                members.push(format!(
                    "{}:{{\"hits\":{}}}",
                    json!(inner.name),
                    String::from_utf8_lossy(&found.hits_object())
                ));
            }
            if let Err(err) = merge_collapse_inner_hits(hit, &members) {
                return Err(err);
            }
        }
        Ok(())
    }
}

fn body_with_pit(
    body: &str,
    node: &NodeId,
    per_node_pit: Option<(&Value, &BTreeMap<String, String>)>,
) -> String {
    let Some((pit, by_node)) = per_node_pit else {
        return body.to_owned();
    };
    let Some(pit_id) = by_node.get(node.as_str()) else {
        return body.to_owned();
    };
    let Ok(mut value) = serde_json::from_str::<Value>(body) else {
        return body.to_owned();
    };
    if let Value::Object(map) = &mut value {
        let mut own_pit = pit.clone();
        own_pit["id"] = json!(pit_id);
        map.insert("pit".to_owned(), own_pit);
    }
    value.to_string()
}

/// Attaches collapse `inner_hits` members to `hit`, merging into an existing top-level
/// `"inner_hits"` object without re-serializing `_source` or other raw fields.
fn merge_collapse_inner_hits(hit: &mut String, members: &[String]) -> Result<(), Failed> {
    if members.is_empty() {
        return Ok(());
    }
    if hit.contains("\"inner_hits\"") {
        let mut top: BTreeMap<String, Box<serde_json::value::RawValue>> = serde_json::from_str(hit)
            .map_err(|_| {
                error_body(500, "exception", "could not parse hit for inner_hits merge")
            })?;
        if let Some(existing_raw) = top.remove("inner_hits") {
            let mut merged: BTreeMap<String, Box<serde_json::value::RawValue>> =
                serde_json::from_str(existing_raw.get()).map_err(|_| {
                    error_body(500, "exception", "could not parse hit for inner_hits merge")
                })?;
            let extra: BTreeMap<String, Box<serde_json::value::RawValue>> =
                serde_json::from_str(&format!("{{{}}}", members.join(","))).map_err(|_| {
                    error_body(500, "exception", "could not parse collapse inner_hits")
                })?;
            merged.extend(extra);
            let mut out = String::with_capacity(hit.len() + 64);
            out.push('{');
            let mut first = true;
            for (key, value) in &top {
                if !first {
                    out.push(',');
                }
                first = false;
                out.push_str(&json!(key).to_string());
                out.push(':');
                out.push_str(value.get());
            }
            if !first {
                out.push(',');
            }
            out.push_str("\"inner_hits\":{");
            for (i, (key, value)) in merged.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push_str(&json!(key).to_string());
                out.push(':');
                out.push_str(value.get());
            }
            out.push_str("}}");
            *hit = out;
            return Ok(());
        }
    }
    if hit.pop() == Some('}') {
        hit.push_str(",\"inner_hits\":{");
        hit.push_str(&members.join(","));
        hit.push_str("}}");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merge_collapse_inner_hits_merges_with_query_inner_hits() {
        let mut hit = r#"{"_id":"1","inner_hits":{"nested_items":{"hits":{"total":{"value":1}}}}}"#
            .to_owned();
        let members = vec![r#""top_group":{"hits":{"total":{"value":2}}}"#.to_owned()];
        merge_collapse_inner_hits(&mut hit, &members).expect("merge ok");
        let parsed: Value = serde_json::from_str(&hit).expect("valid json");
        assert_eq!(
            parsed["inner_hits"]["nested_items"]["hits"]["total"]["value"],
            1
        );
        assert_eq!(
            parsed["inner_hits"]["top_group"]["hits"]["total"]["value"],
            2
        );
        assert_eq!(hit.matches("\"inner_hits\"").count(), 1);

        let mut spaced =
            r#"{"_id":"2","_source":{"big":1e400},"inner_hits" : {"q":{"hits":{"total":{"value":1}}}}}"#
                .to_owned();
        merge_collapse_inner_hits(&mut spaced, &members).expect("spaced merge ok");
        assert!(spaced.contains("1e400"), "{spaced}");
        assert!(spaced.contains("\"q\":"), "{spaced}");
        assert!(spaced.contains("\"top_group\":"), "{spaced}");
        assert_eq!(spaced.matches("\"inner_hits\"").count(), 1);

        let mut in_source =
            r#"{"_id":"3","_source":{"note":"x \"inner_hits\": y","n":1.0}}"#.to_owned();
        merge_collapse_inner_hits(&mut in_source, &members).expect("in-source append ok");
        assert!(in_source.contains(r#""n":1.0"#), "{in_source}");
        assert!(
            in_source.contains(r#","inner_hits":{"top_group":"#),
            "{in_source}"
        );
    }

    #[test]
    fn body_with_pit_sets_node_pit_id() {
        let pit = json!({"id": "m.cross", "keep_alive": "1m"});
        let by_node = BTreeMap::from([("n1".to_owned(), "node-pit-1".to_owned())]);
        let node = NodeId::new("n1").expect("id");
        let updated = body_with_pit(
            r#"{"query":{"match_all":{}}}"#,
            &node,
            Some((&pit, &by_node)),
        );
        let parsed: Value = serde_json::from_str(&updated).expect("valid json");
        assert_eq!(parsed["pit"]["id"], "node-pit-1");
        assert_eq!(parsed["pit"]["keep_alive"], "1m");
    }
}

/// Whether the aggregations of the request need more buckets than they may, on any copy.
fn has_too_many_buckets(answer: &NodeHttpResponse) -> bool {
    String::from_utf8_lossy(&answer.body).contains("\"too_many_buckets_exception\"")
}

/// The type and reason of an error answer of a node.
fn error_of_answer(answer: &NodeHttpResponse) -> (String, String) {
    super::error_of(&String::from_utf8_lossy(&answer.body))
}

fn all_failed(status: u16, reason: &str, failures: &[Value]) -> Failed {
    let kind = "search_phase_execution_exception";
    let causes: Vec<&Value> = failures.iter().filter_map(|f| f.get("reason")).collect();
    (
        status,
        json!({"error": {"root_cause": causes, "type": kind, "reason": reason, "phase": "query",
            "grouped": true, "failed_shards": failures}, "status": status}),
    )
}

/// Merges suggestions returned by the query steps of all nodes.
pub(super) fn merge_suggest(
    request: &quorix_search::SuggestRequest,
    typed_keys: bool,
    answered: &mut [Answered],
) -> Result<Option<String>, Failed> {
    let mut responses = Vec::new();
    let mut sources = BTreeMap::new();
    for answer in answered {
        if let Some(part) = answer.reply.suggest.take() {
            sources.extend(part.sources);
            responses.push(quorix_search::SuggestResponse {
                suggest: part.suggest,
                shard_failures: Vec::new(),
                phrase_cutoffs: part.cutoffs,
            });
        }
    }
    if responses.is_empty() {
        return Ok(None);
    }
    let merged = quorix_search::merge_suggest_responses(request, responses);
    let json =
        quorix_http::SingleNodeEngine::render_suggest_json(request, &merged, typed_keys, &sources)
            .map_err(|err| error_body(err.status_code(), err.error_type(), &err.to_string()))?;
    Ok(Some(json))
}

/// What the merge says of the whole result.
pub(super) fn fill(out: &mut Rendered, plan: &Plan, merged: &Merged) {
    out.total = (!plan.omit_total).then_some(merged.total);
    out.max_score = merged.max_score;
    out.timed_out |= merged.timed_out;
    // The collection of hits stops when only aggregations are asked for and there are hits.
    out.terminated_early = merged.terminated_early
        || (merged.total.value > 0 && plan.aggs.as_ref().is_some_and(AggsPlan::no_hits));
}
