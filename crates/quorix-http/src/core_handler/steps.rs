//! The search handler's side of a search over several nodes: what a data node does in the query
//! and the fetch step, which requests can go this way, and how the answer is written.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

use hyper::HeaderMap;
use quorix_common::{QuorixError, QuorixResult, SecurityContext};
use quorix_query::{TotalHits, moment};
use quorix_search::{Candidate, ScrollCursorState, SearchRequest, SortValue};
use serde_json::value::RawValue;
use serde_json::{Map, Value, json};

use super::{
    ScrollState, SearchPage, SearchRun, allow_partial_results, extract_named_queries, hit_request,
    keep_result, param_bool, run_search_as, typed_keys_requested,
};
use crate::aggs_over_nodes::{self, AggsPlan};
use crate::engine::{PartialRun, QueryContext, SearchScope, SingleNodeEngine};
use crate::remote_search::{
    ContextOwner, DfsNeeds, DfsReply, DfsStep, FetchReply, FetchStep, HybridMergeSpec, MergeSpec,
    PEER_HEADER, QueryReply, QueryStep, STEP_HEADER, ScrollStep, decode,
};
use crate::search_dsl::{ParsedSearch, parse_search_request_with_limit};

/// What the query step keeps on a data node until its fetch step.
pub(crate) struct HeldSearch {
    /// The indices that answered.
    scope: SearchScope,
    /// What the hits are read from; it holds the segments.
    fetch_scope: Arc<SearchScope>,
    context: QueryContext,
    candidates: Vec<Candidate>,
    parsed: ParsedSearch,
    request: SearchRequest,
    named_queries: Vec<(String, quorix_query::Query)>,
    named_scores: bool,
    sec: SecurityContext,
    /// The scroll context that the fetched hits move forward, with the position of every
    /// candidate.
    scroll: Option<(String, Vec<Vec<SortValue>>)>,
    now: i64,
}

/// What a scroll over several nodes keeps on each of them for its later pages.
pub(super) struct StepScroll {
    total_is_lower: bool,
    several: bool,
    /// `now` of the first page, which the later ones keep.
    now: i64,
}

/// The step that a request of another node asks for.
pub(super) struct Step {
    kind: Kind,
    peer: String,
}

#[derive(Clone, Copy)]
enum Kind {
    Dfs,
    Query,
    Scroll,
    Fetch,
}

/// A DFS or query step that is being run.
pub(super) enum Asked<'a> {
    Query {
        message: &'a QueryStep,
        peer: &'a str,
    },
    Dfs {
        message: &'a DfsStep,
    },
}

impl<'a> Asked<'a> {
    pub(super) fn indices(&self) -> &[String] {
        match self {
            Self::Query { message, .. } => &message.indices,
            Self::Dfs { message } => &message.indices,
        }
    }

    pub(super) fn units(&self) -> &BTreeMap<String, Vec<u32>> {
        match self {
            Self::Query { message, .. } => &message.units,
            Self::Dfs { message } => &message.units,
        }
    }

    pub(super) fn shard_bases(&self) -> Option<&BTreeMap<String, u32>> {
        match self {
            Self::Query { message, .. } if !message.shard_bases.is_empty() => {
                Some(&message.shard_bases)
            }
            _ => None,
        }
    }

    pub(super) fn slice_shards(&self) -> Option<&BTreeMap<String, Vec<u32>>> {
        match self {
            Self::Query { message, .. } if !message.slice_shards.is_empty() => {
                Some(&message.slice_shards)
            }
            _ => None,
        }
    }

    pub(super) fn index_filters(&self) -> Option<&BTreeMap<String, Vec<String>>> {
        match self {
            Self::Query { message, .. } => message.index_filters.as_ref(),
            Self::Dfs { message } => message.index_filters.as_ref(),
        }
    }
}

/// A search of this node, checked and ready for its query phase.
pub(super) struct Prepared<'a> {
    pub(super) engine: &'a SingleNodeEngine,
    /// The scope before the limits of the user, which every page of a scroll applies again.
    pub(super) open_scope: &'a Arc<SearchScope>,
    /// The `scroll` parameter.
    pub(super) scroll: Option<&'a str>,
    pub(super) scope: &'a SearchScope,
    pub(super) parsed: &'a ParsedSearch,
    pub(super) request: &'a SearchRequest,
    pub(super) body: &'a [u8],
    pub(super) sec: &'a SecurityContext,
    pub(super) allow_partial: bool,
    pub(super) total_shards: u32,
    pub(super) pre_filter_shard_size: Option<u32>,
}

impl Step {
    /// The step named by the headers. The cluster side removes them from every request that does
    /// not come from a node.
    pub(super) fn of(engine: &SingleNodeEngine, headers: &HeaderMap) -> Option<Self> {
        if !engine.search_steps_enabled() {
            return None;
        }
        let text = |name: &str| headers.get(name).and_then(|v| v.to_str().ok());
        let kind = match text(STEP_HEADER)? {
            "dfs" => Kind::Dfs,
            "query" => Kind::Query,
            "scroll" => Kind::Scroll,
            "fetch" => Kind::Fetch,
            _ => return None,
        };
        Some(Self {
            kind,
            peer: text(PEER_HEADER).unwrap_or_default().to_owned(),
        })
    }

    pub(super) fn run(
        &self,
        engine: &SingleNodeEngine,
        expr: Option<&str>,
        payload: &[u8],
        params: &BTreeMap<String, String>,
        sec: &SecurityContext,
        out: &mut Vec<u8>,
    ) -> QuorixResult<()> {
        crate::ml_handler::with_ml_caller_security(sec, || match self.kind {
            Kind::Dfs => {
                let message: DfsStep = decode(payload)?;
                let asked = Asked::Dfs { message: &message };
                moment::at(Some(message.now), || {
                    run_search_as(
                        engine,
                        expr,
                        message.body.as_bytes(),
                        params,
                        sec,
                        out,
                        None,
                        Some(&asked),
                    )
                })
            }
            Kind::Query => {
                let message: QueryStep = decode(payload)?;
                let asked = Asked::Query {
                    message: &message,
                    peer: &self.peer,
                };
                moment::at(Some(message.now), || {
                    run_search_as(
                        engine,
                        expr,
                        message.body.as_bytes(),
                        params,
                        sec,
                        out,
                        None,
                        Some(&asked),
                    )
                })
            }
            Kind::Scroll => scroll_page(engine, &decode(payload)?, &self.peer, sec, out),
            Kind::Fetch => fetch(engine, &decode(payload)?, &self.peer, sec, out),
        })
    }
}

fn internal(reason: impl std::fmt::Display) -> QuorixError {
    QuorixError::Internal {
        reason: reason.to_string(),
        caused_by: None,
    }
}

/// The `_shards` object of `failures` out of `total` shards.
fn shards_object(
    total: u32,
    skipped: u32,
    failures: &[quorix_common::ShardSearchFailure],
) -> QuorixResult<Box<RawValue>> {
    let mut bytes = b"{".to_vec();
    crate::search_dsl::write_shards(&mut bytes, total, skipped, failures);
    bytes.push(b'}');
    let mut object: BTreeMap<String, Box<RawValue>> =
        serde_json::from_slice(&bytes).map_err(internal)?;
    object
        .remove("_shards")
        .ok_or_else(|| internal("no shard counts"))
}

fn skip_query_step(
    suggest_only: bool,
    has_scroll: bool,
    has_aggs: bool,
    size: usize,
    has_post_filter: bool,
) -> bool {
    suggest_only || (!has_scroll && has_aggs && size == 0 && !has_post_filter)
}

pub(super) fn dfs(
    message: &DfsStep,
    prepared: &Prepared<'_>,
    mut failures: Vec<quorix_common::ShardSearchFailure>,
    out: &mut Vec<u8>,
) -> QuorixResult<()> {
    let &Prepared {
        engine,
        scope,
        parsed,
        request,
        sec,
        allow_partial,
        total_shards,
        ..
    } = prepared;
    let mut reply = DfsReply {
        stats: quorix_query::GlobalDfsStats::default(),
        needs: DfsNeeds::default(),
        shards: shards_object(total_shards, 0, &failures)?,
    };
    if !scope.indices.is_empty() {
        let run = engine.run_partial(scope, allow_partial, |scope| match &message.fill {
            Some(fill) => Ok((engine.dfs_fill_step(scope, fill, sec)?, DfsNeeds::default())),
            None => engine.dfs_step(scope, request, parsed.post_filter.as_ref(), sec),
        });
        let PartialRun {
            value: (stats, needs),
            failures: more,
            ..
        } = match run {
            Err(err @ QuorixError::SearchPhase { .. })
                if allow_partial && (400..500).contains(&err.status_code()) =>
            {
                if let QuorixError::SearchPhase { failures: own, .. } = err {
                    failures.extend(own);
                }
                reply.shards = shards_object(total_shards, 0, &failures)?;
                return serde_json::to_writer(out, &reply).map_err(internal);
            }
            run => run?,
        };
        failures.extend(more);
        reply.stats = stats;
        reply.needs = needs;
        reply.shards = shards_object(total_shards, 0, &failures)?;
    }
    serde_json::to_writer(out, &reply).map_err(internal)
}

pub(super) fn query(
    message: &QueryStep,
    peer: &str,
    prepared: &Prepared<'_>,
    mut failures: Vec<quorix_common::ShardSearchFailure>,
    out: &mut Vec<u8>,
) -> QuorixResult<()> {
    let &Prepared {
        engine,
        open_scope,
        scroll,
        scope,
        parsed,
        request,
        body,
        sec,
        allow_partial,
        total_shards,
        pre_filter_shard_size,
    } = prepared;
    let can_match = crate::can_match::filter_scope(
        engine,
        scope,
        &crate::can_match::CanMatchInput {
            query: &request.query,
            aggs: parsed.aggs.as_ref(),
            has_suggest: parsed.suggest.is_some(),
            pre_filter_shard_size,
            total_shards: message.total_shards.unwrap_or(total_shards),
            dfs: request.dfs_statistics,
            sort: &request.sort,
            search_after: request.search_after.as_deref(),
            omit_total: parsed.omit_total,
        },
        sec,
    );
    let skipped = can_match.skipped;
    let restricted_open;
    let restricted_exec;
    let (open_scope, scope): (&Arc<SearchScope>, &SearchScope) =
        if let Some(kept_units) = &can_match.kept_units {
            restricted_open = Arc::new(open_scope.restrict_units(kept_units));
            restricted_exec = scope.restrict_units(kept_units);
            (&restricted_open, &restricted_exec)
        } else if can_match.kept.len() == scope.indices.len() {
            (open_scope, scope)
        } else {
            restricted_open = Arc::new(open_scope.restrict(&can_match.kept));
            restricted_exec = scope.restrict(&can_match.kept);
            (&restricted_open, &restricted_exec)
        };
    let named_queries = if body.windows(7).any(|w| w == b"\"_name\"") {
        extract_named_queries(body)
    } else {
        Vec::new()
    };
    let named_scores = message.named_scores;
    let global_stats = message.global_stats.clone().map(Arc::new);
    let mut reply = QueryReply {
        context: None,
        scroll: None,
        hits: Vec::new(),
        total: 0,
        total_is_lower: false,
        max_score: None,
        timed_out: false,
        terminated_early: false,
        shards: shards_object(total_shards, skipped, &failures)?,
        profile: None,
        aggs: None,
        suggest: None,
        hybrid_subqueries: None,
    };
    let aggs = parsed.aggs.as_ref().filter(|tree| !tree.is_empty());
    if !scope.indices.is_empty() {
        let run = engine.run_partial(scope, allow_partial, |scope| {
            if message.hybrid_fetch_depth.is_none() && parsed.suggest_only {
                let suggest = parsed
                    .suggest
                    .as_ref()
                    .map(|suggest| engine.suggest_step(scope, suggest, &request.source_filter, sec))
                    .transpose()?;
                return Ok((None, None, suggest));
            }
            // Without hits and a filter for them, the aggregations count the matches; a scroll
            // still needs the query step so its context is opened.
            let cancel = crate::engine::current_search_cancel(request.timeout);
            let owned_scope;
            let mut step_request = request.clone();
            step_request.global_stats = global_stats.clone();
            let eff_scope = if !step_request.derived.is_empty() {
                owned_scope =
                    engine.with_derived_overlays(Arc::new(scope.clone()), &step_request.derived);
                step_request.derived.clear();
                &owned_scope
            } else {
                scope
            };
            let prepared = engine.prepare_search(
                eff_scope,
                &step_request,
                parsed.post_filter.as_ref(),
                sec,
                cancel,
            )?;
            let found = if message.hybrid_fetch_depth.is_none()
                && skip_query_step(
                    parsed.suggest_only,
                    scroll.is_some(),
                    aggs.is_some(),
                    request.size,
                    parsed.post_filter.is_some(),
                ) {
                None
            } else {
                let capped_scope: SearchScope;
                let (terminated_early, query_scope) = if message.hybrid_fetch_depth.is_none()
                    && let Some(limit) = parsed.terminate_after.filter(|&limit| limit > 0)
                {
                    let cap = usize::try_from(limit).unwrap_or(usize::MAX);
                    if let Some(capped) =
                        engine.cap_scope_to_first_n_per_unit(eff_scope, &prepared, cap, sec)?
                    {
                        capped_scope = capped;
                        (true, &capped_scope)
                    } else {
                        (false, eff_scope)
                    }
                } else {
                    (false, eff_scope)
                };
                let query_out = engine.query_step(
                    query_scope,
                    &step_request,
                    &prepared,
                    sec,
                    message.several,
                    scroll.is_some(),
                    message.hybrid_fetch_depth,
                )?;
                Some((terminated_early, query_out))
            };
            let aggs = aggs
                .map(|tree| engine.partial_aggs(eff_scope, &step_request, tree, sec, &prepared))
                .transpose()?;
            let suggest = parsed
                .suggest
                .as_ref()
                .map(|suggest| engine.suggest_step(scope, suggest, &request.source_filter, sec))
                .transpose()?;
            Ok((found, aggs, suggest))
        });
        let PartialRun {
            value: (mut found, partial, suggest_out),
            scope: kept,
            failures: more,
            ..
        } = match run {
            // The indices of other nodes may still answer the request.
            Err(err @ QuorixError::SearchPhase { .. })
                if allow_partial && (400..500).contains(&err.status_code()) =>
            {
                if let QuorixError::SearchPhase { failures: own, .. } = err {
                    failures.extend(own);
                }
                reply.shards = shards_object(total_shards, skipped, &failures)?;
                return reply.write(out).map_err(internal);
            }
            run => run?,
        };
        failures.extend(more);
        if let Some((suggest, suggest_failures)) = suggest_out {
            failures.extend(suggest_failures);
            reply.suggest = Some(suggest);
        }
        reply.shards = shards_object(total_shards, skipped, &failures)?;
        let run = SearchRun {
            engine,
            scope: &kept,
            parsed,
            named_queries: &named_queries,
            named_scores,
            sec,
            allow_partial,
        };
        if let (Some(partial), Some(tree)) = (partial, aggs) {
            reply.total = partial.total;
            let inner_hits = quorix_query::joining::query_has_inner_hits(&request.query);
            reply.aggs = Some(aggs_over_nodes::reply(
                partial,
                tree,
                inner_hits,
                |spec, keys| run.top_hits_extras(request, spec, keys),
            )?);
        }
        if let Some((terminated_early, found)) = &mut found {
            let TotalHits { value, relation } = found.total_hits;
            reply.total = value;
            reply.total_is_lower = relation == quorix_query::TotalHitsRelation::Gte;
            reply.max_score = found.max_score.map(f32::to_bits);
            reply.timed_out = found.timed_out;
            reply.terminated_early = *terminated_early;
            reply.hits = std::mem::take(&mut found.hits);
            reply.hybrid_subqueries = found.hybrid_subqueries.take();
        } else if let Some(tree) = aggs
            && !parsed.suggest_only
            && request.size == 0
            && parsed.post_filter.is_none()
            && parsed.terminate_after.is_none_or(|n| n == 0)
            && !kept.snapshot.segments.is_empty()
            && !engine.scope_has_nested_fields(&kept)
            && !aggs_skip_early_termination(tree)
            && query_supports_early_termination(&request.query)
        {
            reply.terminated_early = true;
        }
        if parsed.profile {
            reply.profile = Some(profile(&run, request, body)?);
        }
        if let Some(keep_alive) = scroll
            && let Some((_, found)) = &found
        {
            let registered = Arc::new(AtomicBool::new(false));
            let state = ScrollState {
                scope: Arc::clone(open_scope),
                parsed: ParsedSearch {
                    aggs: None,
                    suggest: None,
                    ..parsed.clone()
                },
                named_queries: named_queries.clone(),
                named_scores,
                max_score: found.max_score,
                suggest_json: None,
                shards_total: total_shards,
                shards_unavailable: 0,
                failures: failures.clone(),
                created: Instant::now(),
                registered: Arc::clone(&registered),
                step: Some(StepScroll {
                    total_is_lower: reply.total_is_lower,
                    several: message.several,
                    now: message.now,
                }),
            };
            let cursor = ScrollCursorState {
                request: request.clone(),
                last_sort_values: None,
                exhausted: false,
                total_hits: Some(found.total_hits),
                attachment: Some(Arc::new(state)),
            };
            reply.scroll = Some(engine.register_scroll(open_scope, keep_alive, cursor, sec)?);
            registered.store(true, std::sync::atomic::Ordering::Release);
        }
        if let Some((_, found)) = found.filter(|(_, found)| !found.candidates.is_empty()) {
            // The groups are expanded by the node that asked, over all nodes.
            let mut held_parsed = parsed.clone();
            if let Some(collapse) = &mut held_parsed.collapse {
                collapse.inner_hits.clear();
            }
            let held = HeldSearch {
                scope: kept,
                fetch_scope: found.scope,
                context: found.context,
                candidates: found.candidates,
                parsed: held_parsed,
                request: request.clone(),
                named_queries,
                named_scores,
                sec: sec.clone(),
                scroll: reply.scroll.clone().map(|id| (id, found.positions)),
                now: message.now,
            };
            let opened = node_steps(engine).open(
                ContextOwner {
                    user: &sec.principal.username,
                    tenant: &sec.tenant,
                    security_epoch: sec.security_epoch,
                    node: peer,
                },
                engine.search_step_keep_alive(),
                Instant::now(),
                Box::new(held),
            );
            reply.context = Some(match opened {
                Ok(id) => id,
                Err(err) => {
                    if let Some(scroll_id) = reply.scroll.take() {
                        let _ = engine.clear_scroll_ids(&[scroll_id], sec);
                    }
                    return Err(err);
                }
            });
        }
    }
    reply.write(out).map_err(internal)
}

/// The query step of a later page: the hits after those that were already fetched.
fn scroll_page(
    engine: &SingleNodeEngine,
    message: &ScrollStep,
    peer: &str,
    sec: &SecurityContext,
    out: &mut Vec<u8>,
) -> QuorixResult<()> {
    if let Some(keep_alive) = &message.keep_alive {
        crate::keep_alive_limit::check_scroll_keep_alive(engine, keep_alive)?;
    }
    let cursor = engine
        .search_contexts()
        .checkout_scroll_and_refresh(&message.id, message.keep_alive.as_deref(), sec)?
        .cursor;
    let missing = || QuorixError::ResourceNotFound {
        resource_type: "scroll".to_owned(),
        resource_id: message.id.clone(),
        reason: format!("No search context found for id [{}]", message.id),
    };
    let state = cursor
        .attachment
        .and_then(|a| a.downcast::<ScrollState>().ok())
        .ok_or_else(missing)?;
    let step = state.step.as_ref().ok_or_else(missing)?;
    let mut request = cursor.request;
    request.search_after = cursor.last_sort_values;
    if cursor.total_hits.is_some() {
        request.track_total_hits = quorix_query::TrackTotalHits::Count(0);
    }
    let (scope, sec) = engine.scope_for_user(Arc::clone(&state.scope), sec)?;
    let PartialRun {
        value: found,
        failures: more,
        ..
    } = moment::at(Some(step.now), || {
        engine.run_partial(&scope, true, |scope| {
            let cancel = crate::engine::current_search_cancel(request.timeout);
            let owned_scope;
            let mut step_request = request.clone();
            let eff_scope = if !step_request.derived.is_empty() {
                owned_scope =
                    engine.with_derived_overlays(Arc::new(scope.clone()), &step_request.derived);
                step_request.derived.clear();
                &owned_scope
            } else {
                scope
            };
            let prepared = engine.prepare_search(
                eff_scope,
                &step_request,
                state.parsed.post_filter.as_ref(),
                &sec,
                cancel,
            )?;
            engine.query_step(
                eff_scope,
                &step_request,
                &prepared,
                &sec,
                step.several,
                true,
                None,
            )
        })
    })?;
    let mut failures = state.failures.clone();
    failures.extend(more);
    let mut reply = QueryReply {
        context: None,
        scroll: Some(message.id.clone()),
        aggs: None,
        hits: found.hits,
        total: cursor.total_hits.map_or(0, |total| total.value),
        total_is_lower: step.total_is_lower,
        max_score: state.max_score.map(f32::to_bits),
        timed_out: found.timed_out,
        terminated_early: false,
        shards: shards_object(state.shards_total, 0, &failures)?,
        profile: None,
        suggest: None,
        hybrid_subqueries: None,
    };
    if !found.candidates.is_empty() {
        let held = HeldSearch {
            scope: (*scope).clone(),
            fetch_scope: found.scope,
            context: found.context,
            candidates: found.candidates,
            parsed: state.parsed.clone(),
            request,
            named_queries: state.named_queries.clone(),
            named_scores: state.named_scores,
            sec,
            scroll: Some((message.id.clone(), found.positions)),
            now: step.now,
        };
        let user = held.sec.principal.username.clone();
        let tenant = held.sec.tenant.clone();
        let security_epoch = held.sec.security_epoch;
        reply.context = Some(node_steps(engine).open(
            ContextOwner {
                user: &user,
                tenant: &tenant,
                security_epoch,
                node: peer,
            },
            engine.search_step_keep_alive(),
            Instant::now(),
            Box::new(held),
        )?);
    }
    reply.write(out).map_err(internal)
}

/// The profile entries of the shards of this node.
fn profile(run: &SearchRun<'_>, request: &SearchRequest, body: &[u8]) -> QuorixResult<Vec<Value>> {
    let SearchPage { result, scope, .. } = run.execute(request, None, false, keep_result)?;
    let run_hits = |scope: &SearchScope,
                    variant: &ParsedSearch,
                    variant_request: &SearchRequest,
                    named: bool| {
        let probe = SearchRun {
            scope,
            parsed: variant,
            named_queries: if named { run.named_queries } else { &[] },
            ..*run
        };
        probe
            .execute(variant_request, None, false, keep_result)
            .map(|_| ())
    };
    let mut built = crate::profile::build(&crate::profile::ProfileInput {
        engine: run.engine,
        scope: &scope,
        sec: run.sec,
        body,
        request,
        parsed: run.parsed,
        result: &result,
        run_hits: &run_hits,
    });
    Ok(match built.get_mut("shards").map(Value::take) {
        Some(Value::Array(shards)) => shards,
        _ => Vec::new(),
    })
}

fn fetch(
    engine: &SingleNodeEngine,
    message: &FetchStep,
    peer: &str,
    sec: &SecurityContext,
    out: &mut Vec<u8>,
) -> QuorixResult<()> {
    let held = node_steps(engine).take(
        &message.context,
        ContextOwner {
            user: &sec.principal.username,
            tenant: &sec.tenant,
            security_epoch: sec.security_epoch,
            node: peer,
        },
        Instant::now(),
    )?;
    moment::at(Some(held.now), || fetch_held(engine, message, &held, out))
}

fn fetch_held(
    engine: &SingleNodeEngine,
    message: &FetchStep,
    held: &HeldSearch,
    out: &mut Vec<u8>,
) -> QuorixResult<()> {
    let unknown = || QuorixError::IllegalArgument {
        reason: "a fetch names a hit that the query did not find".to_owned(),
    };
    if message.hits.len() > held.candidates.len() {
        return Err(unknown());
    }
    let mut reply = FetchReply {
        hits: Vec::with_capacity(message.hits.len()),
        groups: Vec::new(),
    };
    if !message.hits.is_empty() {
        let page = message
            .hits
            .iter()
            .map(|&at| {
                held.candidates
                    .get(at as usize)
                    .cloned()
                    .ok_or_else(unknown)
            })
            .collect::<QuorixResult<Vec<_>>>()?;
        let run = SearchRun {
            engine,
            scope: &held.scope,
            parsed: &held.parsed,
            named_queries: &held.named_queries,
            named_scores: held.named_scores,
            sec: &held.sec,
            allow_partial: false,
        };
        let mut result = engine
            .fetch_step(&held.fetch_scope, &held.context, page, &held.sec)
            .map_err(|err| run.fetch_failed(err))?;
        for hit in &mut result.response.hits {
            hit.sort.truncate(held.request.sort.len());
        }
        if !message.scores.is_empty() && message.scores.len() == result.response.hits.len() {
            for (hit, &bits) in result.response.hits.iter_mut().zip(&message.scores) {
                let score = f32::from_bits(bits);
                hit.score = (!score.is_nan()).then_some(score);
                for (spec, value) in held.request.sort.iter().zip(&mut hit.sort) {
                    if matches!(spec.field, quorix_search::SortField::Score) {
                        *value = SortValue::Score(score);
                    }
                }
            }
        }
        run.decorate(&held.request, &mut result, keep_result)?;
        for (at, hit) in result.response.hits.iter().enumerate() {
            let mut bytes = Vec::with_capacity(256);
            crate::search_dsl::write_hit(&mut bytes, &result, at);
            let text = String::from_utf8(bytes).map_err(internal)?;
            reply
                .hits
                .push(RawValue::from_string(text).map_err(internal)?);
            if let Some(collapse) = &held.parsed.collapse {
                reply.groups.push(
                    hit.fields
                        .get(&collapse.field)
                        .and_then(|values| values.first())
                        .and_then(|v| serde_json::to_value(v).ok())
                        .unwrap_or(Value::Null),
                );
            }
        }
    }
    // The next page continues after the last hit that won here. The winners of a node are
    // the first of its candidates, in order.
    if let (Some((id, positions)), Some(&last)) = (&held.scroll, message.hits.iter().max())
        && let Some(position) = positions.get(last as usize)
    {
        engine
            .search_contexts()
            .update_scroll_cursor(id, Some(position.clone()), false);
    }
    serde_json::to_writer(out, &reply).map_err(internal)
}

/// One search that fills the `inner_hits` of the groups of a collapsed search.
/// One search that fills the `inner_hits` of the groups of a collapsed search.
#[derive(Debug, Clone)]
pub struct InnerSearch {
    /// Its name in the answer.
    pub name: String,
    pub(crate) body: Map<String, Value>,
}

/// How a search over several nodes runs.
#[derive(Debug, Clone)]
pub struct Plan {
    /// How the query steps are merged.
    pub merge: MergeSpec,
    /// Whether missing shards give a partial result.
    pub allow_partial: bool,
    /// `hits.total` is left out.
    pub omit_total: bool,
    /// The deadline of the request.
    pub timeout: Option<Duration>,
    /// Shard results that one reduce phase takes.
    pub batched_reduce_size: usize,
    /// `phase_took`: the answer tells the time of the phases.
    pub phase_took: bool,
    /// `include_named_queries_score`.
    pub named_scores: bool,
    /// Collect global DFS statistics before the query step (`search_type=dfs_query_then_fetch`).
    pub dfs: bool,
    /// When set, the search is a `hybrid` query whose sub-queries are normalized and fused on the
    /// coordinating node.
    pub hybrid: Option<HybridMergeSpec>,
    /// Active search pipeline run once on the coordinating node.
    pub pipeline: Option<Arc<quorix_search::SearchPipelineDefinition>>,
    /// Request context passed to response processors of `pipeline`.
    pub pipeline_request: Option<SearchRequest>,
    /// Semantic highlighting plan executed once on the coordinating node after response
    /// processors and after DLS/FLS source filtering.
    pub semantic_highlight: Option<Arc<crate::semantic_highlight::SemanticHighlightPlan>>,
    /// Telemetry gathered during request/phase-results processors when `verbose_pipeline` or
    /// `profile` is requested.
    pub telemetry: Option<quorix_search::PipelineExecutionTelemetry>,
    /// Rewritten request body sent to data nodes when request processors or rollup rewrites
    /// changed the body.
    pub step_body: Option<Vec<u8>>,
    /// When set, the search targets rollup indices and its aggregations must be repaired once
    /// reduced.
    rollup: Option<Arc<crate::rollup_search::Prepared>>,
    /// Searches that expand the groups of a collapsed search.
    pub inner: Vec<InnerSearch>,
    /// The aggregations.
    pub aggs: Option<AggsPlan>,
    /// The suggestions.
    pub suggest: Option<quorix_search::SuggestRequest>,
    /// `typed_keys` for rendering suggestions.
    pub typed_keys: bool,
    /// Why no node has to be asked: the request failed validation or cannot run over several nodes.
    pub refusal: Option<(u16, Value)>,
    /// The moment that `now` stands for in the whole search.
    pub now: i64,
    field: Option<String>,
    query: Option<Value>,
    post_filter: Option<Value>,
}

impl Plan {
    /// Counts every match, as a scroll does.
    pub fn count_every_hit(&mut self) {
        self.merge.track_total_hits = quorix_query::TrackTotalHits::Accurate;
    }

    /// Repairs rollup aggregation output after cross-node reduction.
    pub fn repair_rollup(&self, aggregations: &mut Option<String>) {
        if let Some(rollup) = &self.rollup {
            crate::rollup_search::finish(rollup, aggregations);
        }
    }

    /// The body of the search for the group `value` of the collapse field.
    #[must_use]
    pub fn inner_body(&self, inner: &InnerSearch, value: &Value) -> Vec<u8> {
        let field = self.field.as_deref().unwrap_or_default();
        let body = build_collapse_inner_body(
            field,
            self.query.as_ref(),
            self.post_filter.as_ref(),
            &inner.body,
            value,
        );
        serde_json::to_vec(&body).unwrap_or_default()
    }

    /// Returns `true` when this search requests `collapse` with `inner_hits`.
    pub fn has_collapse_inner_hits(&self) -> bool {
        self.field.is_some() && !self.inner.is_empty()
    }

    /// Returns `true` when the collapse field (or its alias target) carries a masking rule on any
    /// index in `names`.
    pub fn collapse_field_is_masked(
        &self,
        engine: &SingleNodeEngine,
        names: &[String],
        sec: Option<&quorix_common::SecurityContext>,
    ) -> bool {
        let Some(sec) = sec else {
            return false;
        };
        let Some(field) = self.field.as_deref() else {
            return false;
        };
        names.iter().any(|name| {
            let rules = crate::field_rules::FieldRules::for_index(engine, sec, name);
            if !rules.has_masking() && !rules.has_fls() {
                return false;
            }
            let target = engine
                .index_metadata_from_state(name)
                .ok()
                .and_then(|meta| {
                    meta.mapping
                        .get_field_path(field)
                        .and_then(|f| f.alias_path.clone())
                });
            let concrete = target.as_deref().unwrap_or(field);
            !rules.is_field_and_target_unmasked(field, concrete)
        })
    }
}

/// Builds the search request body for expanding one collapsed group value (`null` matches docs
/// missing the collapse field).
#[must_use]
pub(crate) fn build_collapse_inner_body(
    field: &str,
    outer_query: Option<&Value>,
    post_filter: Option<&Value>,
    inner_spec: &Map<String, Value>,
    value: &Value,
) -> Value {
    let in_group = if value.is_null() {
        json!({"bool": {"must_not": [{"exists": {"field": field}}]}})
    } else {
        json!({"match": {field: value}})
    };
    // Without a query the hits of a group have no score.
    let query = match outer_query {
        Some(query) => json!({"bool": {"must": [query], "filter": [in_group]}}),
        None => json!({"bool": {"filter": [{"match_all": {}}, in_group]}}),
    };
    let mut body = inner_spec.clone();
    body.insert("query".to_owned(), query);
    body.insert("search_pipeline".to_owned(), json!("_none"));
    if let Some(filter) = post_filter {
        body.insert("post_filter".to_owned(), filter.clone());
    }
    Value::Object(body)
}

/// How the search `body` over `indices` runs in two steps; `None` for a request that needs the
/// merge of whole answers. Errors of the request are left to the nodes, which report them.
#[must_use]
pub fn plan(
    engine: &SingleNodeEngine,
    expr: Option<&str>,
    indices: &[String],
    body: &[u8],
    params: &BTreeMap<String, String>,
) -> Option<Plan> {
    let now = moment::now_millis();
    moment::at(Some(now), || {
        plan_at(engine, expr, indices, body, params, now)
    })
}

#[derive(Debug)]
struct ZeroRanker;

impl quorix_query::sltr::Ranker for ZeroRanker {
    fn score(&self, _features: &[f32]) -> f32 {
        0.0
    }
}

/// Syntax-only resolver for coordinator step planning: accepts `sltr` syntax without touching
/// any LTR store. Each data node re-parses and authorizes the query against the caller's
/// `SecurityContext`.
struct SyntaxOnlySltrResolver;

impl quorix_query::sltr::SltrResolver for SyntaxOnlySltrResolver {
    fn resolve(
        &self,
        _request: &quorix_query::sltr::SltrRequest,
    ) -> QuorixResult<quorix_query::sltr::SltrModel> {
        Ok(quorix_query::sltr::SltrModel {
            features: Vec::new(),
            ranker: Arc::new(ZeroRanker),
        })
    }
}

fn write_script_fields(raw_map: &mut Map<String, Value>, request: &SearchRequest) {
    raw_map.insert("from".to_owned(), json!(request.from));
    raw_map.insert("size".to_owned(), json!(request.size));
    if request.explain {
        raw_map.insert("explain".to_owned(), json!(true));
    } else {
        raw_map.remove("explain");
    }
    if request.track_scores {
        raw_map.insert("track_scores".to_owned(), json!(true));
    } else {
        raw_map.remove("track_scores");
    }
    raw_map.insert(
        "track_total_hits".to_owned(),
        match request.track_total_hits {
            quorix_query::TrackTotalHits::Accurate => json!(true),
            quorix_query::TrackTotalHits::Count(n) => json!(n),
        },
    );
    match request.min_score {
        Some(score) => {
            raw_map.insert("min_score".to_owned(), json!(score));
        }
        None => {
            raw_map.remove("min_score");
        }
    }
    match request.timeout {
        Some(timeout) => {
            raw_map.insert(
                "timeout".to_owned(),
                json!(format!("{}ms", timeout.as_millis())),
            );
        }
        None => {
            raw_map.remove("timeout");
        }
    }
    for key in [
        "version",
        "seq_no_primary_term",
        "terminate_after",
        "profile",
    ] {
        match request.pipeline_source.extras.get(key) {
            Some(quorix_query::ScriptValue::Bool(b)) => {
                raw_map.insert(key.to_owned(), json!(b));
            }
            Some(quorix_query::ScriptValue::Int(n)) => {
                raw_map.insert(key.to_owned(), json!(n));
            }
            Some(quorix_query::ScriptValue::Float(f)) => {
                raw_map.insert(key.to_owned(), json!(f));
            }
            Some(quorix_query::ScriptValue::String(s)) => {
                raw_map.insert(key.to_owned(), json!(s));
            }
            _ => {
                raw_map.remove(key);
            }
        }
    }
}

fn plan_at(
    engine: &SingleNodeEngine,
    expr: Option<&str>,
    indices: &[String],
    body: &[u8],
    params: &BTreeMap<String, String>,
    now: i64,
) -> Option<Plan> {
    let search_path = expr.map_or_else(|| "/_search".to_owned(), |e| format!("/{e}/_search"));
    if let Err(err) = crate::query_params::check_search_params(&search_path, params) {
        return Some(error_plan(&err, now));
    }
    let ignore = param_bool(params, "ignore_unavailable", false).ok()?;
    let allow = param_bool(params, "allow_no_indices", true).ok()?;
    let initial_scripts = crate::search_dsl::rewrite_stored_scripts(engine, body).ok()?;
    let joined_indices = (expr.is_none() && !indices.is_empty()).then(|| indices.join(","));
    let rollup_expr = expr.or(joined_indices.as_deref());
    let rollup = crate::rollup_search::prepare(
        engine,
        rollup_expr,
        initial_scripts.as_deref().unwrap_or(body),
        params,
        ignore,
        allow,
    )
    .ok()?;
    let has_rollup = rollup.body.is_some();
    let effective_body = rollup
        .body
        .as_deref()
        .or(initial_scripts.as_deref())
        .unwrap_or(body);
    let raw: Value = if effective_body.trim_ascii().is_empty() {
        json!({})
    } else {
        serde_json::from_slice(effective_body).ok()?
    };
    let raw = raw.as_object()?;
    let mut raw_map = raw.clone();
    // OpenSearch rejects `pit` when the path also names indices.
    if raw_map.contains_key("pit") && expr.is_some() {
        return Some(status_refusal_plan(
            400,
            "action_request_validation_exception",
            "Validation Failed: 1: [indices] cannot be used with point in time;",
            now,
        ));
    }
    let percolate_stub = if effective_body.windows(11).any(|w| w == b"\"percolate\"") {
        let mut stubbed = Value::Object(raw.clone());
        stub_percolate_clauses(&mut stubbed)
            .then(|| serde_json::to_vec(&stubbed).ok())
            .flatten()
    } else {
        None
    };
    let parse_body = percolate_stub.as_deref().unwrap_or(effective_body);
    let mut parsed =
        match quorix_query::sltr::scoped(Some(Arc::new(SyntaxOnlySltrResolver)), || {
            parse_search_request_with_limit(parse_body, params, engine.bool_max_clause_count())
        }) {
            Ok(parsed) => parsed,
            Err(err) => return Some(error_plan(&err, now)),
        };
    let mut request = hit_request(&parsed);
    let active_pipeline =
        match super::active_search_pipeline(engine, parsed.search_pipeline.as_deref(), indices) {
            Ok(pipeline) => pipeline,
            Err(err) => return Some(error_plan(&err, now)),
        };
    let want_telemetry = parsed.verbose_pipeline || parsed.profile;
    let mut telemetry = active_pipeline
        .as_ref()
        .filter(|_| want_telemetry)
        .map(|p| quorix_search::PipelineExecutionTelemetry::new(&p.id));
    let mut step_body = has_rollup.then(|| effective_body.to_vec());
    if let Some(ref pipeline) = active_pipeline {
        if !pipeline.request_processors.is_empty() {
            crate::pipeline_source::export(&parsed, &mut request);
            pipeline
                .execute_request_processors(&mut request, telemetry.as_mut())
                .ok()?;
            crate::pipeline_source::import(&mut parsed, &request);
            let mut has_script = false;
            for proc in &pipeline.request_processors {
                match proc {
                    quorix_search::RequestProcessor::FilterQuery { filter_json, .. } => {
                        let filter_val: Value = serde_json::from_str(filter_json).ok()?;
                        let wrapped = match raw_map.remove("query") {
                            Some(existing) => {
                                json!({"bool": {"must": [existing], "filter": [filter_val]}})
                            }
                            None => json!({"bool": {"filter": [filter_val]}}),
                        };
                        raw_map.insert("query".to_owned(), wrapped);
                    }
                    quorix_search::RequestProcessor::Sort {
                        sort_json,
                        override_existing,
                        ..
                    } => {
                        if *override_existing || !raw_map.contains_key("sort") {
                            let sort_val: Value = serde_json::from_str(sort_json).ok()?;
                            raw_map.insert("sort".to_owned(), sort_val);
                        }
                    }
                    quorix_search::RequestProcessor::Oversample { .. }
                    | quorix_search::RequestProcessor::SetSize { .. } => {
                        raw_map.insert("size".to_owned(), json!(request.size));
                    }
                    quorix_search::RequestProcessor::Script { .. } => {
                        has_script = true;
                    }
                }
            }
            if has_script {
                write_script_fields(&mut raw_map, &request);
            }
            raw_map.remove("search_pipeline");
            step_body = Some(serde_json::to_vec(&Value::Object(raw_map)).ok()?);
        }
        pipeline
            .execute_phase_results_processors(&mut request, telemetry.as_mut())
            .ok()?;
        for proc in &pipeline.phase_results_processors {
            match proc {
                quorix_search::PhaseResultsProcessor::NormalizationProcessor { .. } => {
                    engine.neural_stats().record_normalization_processor();
                }
                quorix_search::PhaseResultsProcessor::ScoreRankerProcessor { .. } => {
                    engine.neural_stats().record_score_ranker_processor();
                }
            }
        }
    }
    let hybrid = match quorix_search::unwrap_hybrid_query(&request.query) {
        Some((hybrid, _)) => {
            hybrid.validate().ok()?;
            let fusion = request.hybrid_fusion.clone().unwrap_or_default();
            let mut fetch_depth = hybrid.pagination_depth.unwrap_or(request.size).max(1);
            if let quorix_query::HybridFusionConfig::Rrf(ref rrf) = fusion
                && let Some(ws) = rrf.window_size
            {
                fetch_depth = fetch_depth.max(ws);
            }
            Some(HybridMergeSpec {
                from: request.from,
                size: request.size,
                num_queries: hybrid.queries.len(),
                fetch_depth,
                fusion,
                boost: hybrid.boost,
                min_score: request.min_score,
                sort: request.sort.clone(),
                track_scores: request.track_scores,
                track_total_hits: if params.contains_key("scroll") {
                    quorix_query::TrackTotalHits::Accurate
                } else {
                    request.track_total_hits
                },
                terminate_after: parsed.terminate_after,
            })
        }
        None if quorix_query::contains_hybrid(&request.query) => return None,
        None => None,
    };
    crate::sort_unmapped::normalize_missing(
        engine,
        indices,
        &mut request.sort,
        &quorix_common::SecurityContext::unrestricted(),
    );
    let (field, inner) = match &parsed.collapse {
        Some(collapse) => match inner_searches(raw) {
            Some(inner) => (Some(collapse.field.clone()), inner),
            None => {
                return Some(status_refusal_plan(
                    400,
                    "parsing_exception",
                    "Failed to parse [inner_hits] for [collapse]: each entry must be an object with a [name]",
                    now,
                ));
            }
        },
        None => (None, Vec::new()),
    };
    let batched_reduce_size = params
        .get("batched_reduce_size")
        .and_then(|v| v.parse().ok())
        .unwrap_or(crate::reduce_phases::DEFAULT_BATCH);
    let has_aggs = parsed.aggs.as_ref().is_some_and(|tree| !tree.is_empty());
    let dfs = request.dfs_statistics
        && hybrid.is_none()
        && !(parsed.suggest_only
            || (has_aggs && request.size == 0 && parsed.post_filter.is_none()));
    let aggs = parsed
        .aggs
        .filter(|tree| !tree.is_empty())
        .map(|tree| AggsPlan {
            tree,
            inner_hits: quorix_query::joining::query_has_inner_hits(&request.query),
            typed_keys: typed_keys_requested(params),
            no_hits: request.size == 0,
            batched_reduce_size,
            now,
        });
    let semantic_highlight = crate::semantic_highlight::resolve_plan(
        parsed.highlight.as_ref(),
        &request.query,
        parsed.semantic_highlighting_batch,
    )
    .map(Arc::new);
    Some(Plan {
        refusal: aggs
            .as_ref()
            .and_then(AggsPlan::refusal)
            .map(illegal_refusal),
        aggs,
        suggest: parsed.suggest,
        typed_keys: typed_keys_requested(params),
        now,
        merge: MergeSpec {
            from: request.from,
            size: request.size,
            sort: request.sort.clone(),
            rescored: !request.rescore.is_empty(),
            // A scroll always counts every match.
            track_total_hits: if params.contains_key("scroll") {
                quorix_query::TrackTotalHits::Accurate
            } else {
                request.track_total_hits
            },
            terminate_after: parsed.terminate_after,
        },
        allow_partial: allow_partial_results(engine, params).ok()?,
        omit_total: parsed.omit_total,
        timeout: request.timeout,
        batched_reduce_size,
        phase_took: match params.get("phase_took") {
            Some(_) => param_bool(params, "phase_took", false).ok()?,
            None => engine.default_phase_took(),
        },
        named_scores: params
            .get("include_named_queries_score")
            .is_some_and(|v| v.eq_ignore_ascii_case("true")),
        dfs,
        hybrid,
        pipeline_request: active_pipeline.as_ref().map(|_| request.clone()),
        pipeline: active_pipeline,
        semantic_highlight,
        telemetry,
        step_body,
        rollup: has_rollup.then(|| Arc::new(rollup)),
        inner,
        field,
        query: raw.get("query").cloned(),
        post_filter: raw.get("post_filter").cloned(),
    })
}

/// Aggregations that keep OpenSearch from emitting `terminated_early: true` on `size: 0` searches.
pub(super) fn aggs_skip_early_termination(tree: &quorix_agg::AggTree) -> bool {
    tree.iter().any(|(_, spec)| {
        matches!(
            spec.kind,
            quorix_agg::AggKind::Sampler(_)
                | quorix_agg::AggKind::DiversifiedSampler(_)
                | quorix_agg::AggKind::Parent(_)
                | quorix_agg::AggKind::GeohexGrid(_)
        ) || aggs_skip_early_termination(&spec.sub_aggs)
    })
}

/// Queries whose hit count terminates early on OpenSearch 3.10.1 (`Weight.count()`).
pub(super) fn query_supports_early_termination(query: &quorix_query::Query) -> bool {
    use quorix_query::Query;
    match query {
        Query::MatchAll(_) | Query::Term(_) | Query::Match(_) | Query::Exists(_) => true,
        Query::ConstantScore(cs) => query_supports_early_termination(&cs.filter),
        Query::Bool(b) => {
            b.should.is_empty()
                && b.must_not.is_empty()
                && (!b.must.is_empty() || !b.filter.is_empty())
                && b.must.iter().all(query_supports_early_termination)
                && b.filter.iter().all(query_supports_early_termination)
        }
        _ => false,
    }
}

/// Replaces `{"percolate": {"field": ...}}` clauses with `{"match_all": {}}` for coordinator-side
/// plan parsing only; data nodes still receive the original query body.
fn stub_percolate_clauses(value: &mut Value) -> bool {
    let mut changed = false;
    match value {
        Value::Array(items) => {
            for item in items {
                changed |= stub_percolate_clauses(item);
            }
        }
        Value::Object(map) => {
            if matches!(
                map.get("percolate"),
                Some(Value::Object(spec)) if spec.get("field").is_some_and(Value::is_string)
            ) {
                map.remove("percolate");
                map.insert("match_all".to_owned(), json!({}));
                return true;
            }
            for child in map.values_mut() {
                changed |= stub_percolate_clauses(child);
            }
        }
        _ => {}
    }
    changed
}

fn illegal_refusal(reason: String) -> (u16, Value) {
    (
        400,
        json!({
            "error": {
                "root_cause": [{"type": "illegal_argument_exception", "reason": reason}],
                "type": "illegal_argument_exception",
                "reason": reason,
            },
            "status": 400
        }),
    )
}

fn error_plan(err: &QuorixError, now: i64) -> Plan {
    let envelope = crate::server::err_to_http_envelope(err);
    let body = serde_json::to_value(&envelope).unwrap_or_default();
    refusal_plan_with((envelope.status, body), now)
}

fn status_refusal_plan(status: u16, kind: &str, reason: &str, now: i64) -> Plan {
    refusal_plan_with(
        (
            status,
            json!({
                "error": {
                    "root_cause": [{"type": kind, "reason": reason}],
                    "type": kind,
                    "reason": reason,
                },
                "status": status
            }),
        ),
        now,
    )
}

/// Minimal plan carrying only a request-level refusal so the coordinator answers without
/// calling data nodes.
#[cfg(test)]
fn refusal_plan(reason: String, now: i64) -> Plan {
    refusal_plan_with(illegal_refusal(reason), now)
}

type NodeStepsTable = Arc<crate::engine_state::Contexts<Box<HeldSearch>>>;

static NODE_STEPS: std::sync::LazyLock<
    std::sync::Mutex<std::collections::HashMap<u64, NodeStepsTable>>,
> = std::sync::LazyLock::new(|| std::sync::Mutex::new(std::collections::HashMap::new()));

pub(crate) fn node_steps(engine: &SingleNodeEngine) -> NodeStepsTable {
    NODE_STEPS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .entry(engine.instance_id())
        .or_default()
        .clone()
}

pub(crate) fn sweep_node_steps(engine_id: u64, now: Instant) {
    let table = NODE_STEPS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&engine_id)
        .cloned();
    if let Some(table) = table {
        table.sweep(now);
    }
}

pub(crate) fn release_node_steps(engine_id: u64) {
    NODE_STEPS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&engine_id);
}

fn refusal_plan_with(error: (u16, Value), now: i64) -> Plan {
    Plan {
        merge: MergeSpec {
            from: 0,
            size: 0,
            sort: Vec::new(),
            rescored: false,
            track_total_hits: quorix_query::TrackTotalHits::DEFAULT,
            terminate_after: None,
        },
        allow_partial: true,
        omit_total: false,
        timeout: None,
        batched_reduce_size: crate::reduce_phases::DEFAULT_BATCH,
        phase_took: false,
        named_scores: false,
        dfs: false,
        hybrid: None,
        pipeline: None,
        pipeline_request: None,
        semantic_highlight: None,
        telemetry: None,
        step_body: None,
        rollup: None,
        inner: Vec::new(),
        aggs: None,
        suggest: None,
        typed_keys: false,
        refusal: Some(error),
        now,
        field: None,
        query: None,
        post_filter: None,
    }
}

/// The `inner_hits` of the `collapse` of a body, as search bodies.
pub(crate) fn inner_searches(raw: &Map<String, Value>) -> Option<Vec<InnerSearch>> {
    let listed = match raw.get("collapse").and_then(|c| c.get("inner_hits")) {
        None => return Some(Vec::new()),
        Some(Value::Array(list)) => list.clone(),
        Some(one) => vec![one.clone()],
    };
    listed
        .into_iter()
        .map(|entry| {
            let Value::Object(mut body) = entry else {
                return None;
            };
            let name = body.remove("name")?.as_str()?.to_owned();
            if let Some(derived) = raw.get("derived") {
                body.insert("derived".to_owned(), derived.clone());
            }
            Some(InnerSearch { name, body })
        })
        .collect()
}

/// The answer of a search over several nodes.
#[derive(Debug, Default)]
pub struct Rendered {
    /// `pit_id` of a search with a point in time.
    pub pit_id: Option<String>,
    /// `_scroll_id` of a scroll.
    pub scroll_id: Option<String>,
    /// Milliseconds.
    pub took: u64,
    /// Some node reached the deadline.
    pub timed_out: bool,
    /// Time of the phases, when the request asks for it.
    pub phase_took: Option<crate::request_phases::PhaseMillis>,
    /// `terminate_after` result: `Some(true)`/`Some(false)` when reported, `None` when omitted.
    pub terminated_early: Option<bool>,
    /// Shard results that one reduce phase takes.
    pub batched_reduce_size: usize,
    /// Shards searched.
    pub shards_total: u64,
    /// Shards skipped.
    pub shards_skipped: u64,
    /// Shards that failed.
    pub shards_failed: u64,
    /// Shards without an allocated copy, which are counted in `shards_total` only.
    pub shards_unavailable: u64,
    /// Entries of `_shards.failures`.
    pub failures: Vec<Value>,
    /// Matches; `None` leaves the total out.
    pub total: Option<TotalHits>,
    /// Best score.
    pub max_score: Option<f32>,
    /// The hits as they are written.
    pub hits: Vec<String>,
    /// The `aggregations` object.
    pub aggregations: Option<String>,
    /// The `suggest` object.
    pub suggest: Option<String>,
    /// The entries of `profile.shards`.
    pub profile: Option<Vec<Value>>,
    /// The `ext` object (search pipeline telemetry, RAG answer, or request extensions).
    pub ext: Option<String>,
}

impl Rendered {
    /// The `hits` object.
    fn write_hits(&self, out: &mut Vec<u8>) {
        crate::search_dsl::write_hits_head(
            out,
            self.total,
            self.max_score,
            u32::try_from(self.shards_total).unwrap_or(u32::MAX),
        );
        for (at, hit) in self.hits.iter().enumerate() {
            if at > 0 {
                out.push(b',');
            }
            out.extend_from_slice(hit.as_bytes());
        }
        out.extend_from_slice(b"]}");
    }

    /// Shards that ran.
    #[must_use]
    pub fn shards_successful(&self) -> u64 {
        self.shards_total
            .saturating_sub(self.shards_failed)
            .saturating_sub(self.shards_unavailable)
    }

    /// The `hits` object alone, for the `inner_hits` of a group.
    #[must_use]
    pub fn hits_object(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(256);
        self.write_hits(&mut out);
        out
    }

    /// The whole search response.
    #[must_use]
    pub fn response(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(1024);
        let phases = crate::reduce_phases::phases(
            usize::try_from(self.shards_total).unwrap_or(usize::MAX),
            self.batched_reduce_size,
        );
        let mut text = "{".to_owned();
        if let Some(id) = &self.pit_id {
            text.push_str(&format!("\"pit_id\":{},", json!(id)));
        }
        if let Some(id) = &self.scroll_id {
            text.push_str(&format!("\"_scroll_id\":{},", json!(id)));
        }
        text.push_str(&format!("\"took\":{}", self.took));
        if let Some(spent) = &self.phase_took {
            text.push(',');
            text.push_str(&crate::request_phases::phase_took(spent));
        }
        text.push_str(&format!(",\"timed_out\":{}", self.timed_out));
        if let Some(terminated_early) = self.terminated_early {
            text.push_str(&format!(",\"terminated_early\":{terminated_early}"));
        }
        if phases != 1 {
            text.push_str(&format!(",\"num_reduce_phases\":{phases}"));
        }
        text.push_str(&format!(
            ",\"_shards\":{{\"total\":{},\"successful\":{},\"skipped\":{},\"failed\":{}",
            self.shards_total,
            self.shards_successful(),
            self.shards_skipped,
            self.shards_failed
        ));
        if !self.failures.is_empty() {
            text.push_str(&format!(
                ",\"failures\":{}",
                Value::Array(self.failures.clone())
            ));
        }
        text.push_str("},\"hits\":");
        out.extend_from_slice(text.as_bytes());
        self.write_hits(&mut out);
        if let Some(aggregations) = &self.aggregations {
            out.extend_from_slice(b",\"aggregations\":");
            out.extend_from_slice(aggregations.as_bytes());
        }
        if let Some(suggest) = &self.suggest {
            out.extend_from_slice(b",\"suggest\":");
            out.extend_from_slice(suggest.as_bytes());
        }
        if let Some(shards) = &self.profile {
            out.extend_from_slice(b",\"profile\":");
            out.extend_from_slice(json!({ "shards": shards }).to_string().as_bytes());
        }
        if let Some(ext) = &self.ext {
            out.extend_from_slice(b",\"ext\":");
            out.extend_from_slice(ext.as_bytes());
        }
        out.push(b'}');
        out
    }
}

/// Runs the active search pipeline's `response_processors` once on the coordinating node and
/// attaches pipeline telemetry / RAG output to `out.ext`.
pub fn apply_response_pipeline(
    engine: &SingleNodeEngine,
    plan: &Plan,
    out: &mut Rendered,
    sec: Option<&SecurityContext>,
) -> QuorixResult<()> {
    let mut telemetry = plan.telemetry.clone();
    let mut rag_answer = None;
    if let Some(pipeline) = &plan.pipeline
        && !pipeline.response_processors.is_empty()
    {
        let caller = crate::ml_handler::resolve_ml_caller_security(engine, sec)?;
        let mut originals: Vec<Map<String, Value>> = Vec::with_capacity(out.hits.len());
        let mut docs: Vec<quorix_search::SearchHitDocument> = Vec::with_capacity(out.hits.len());
        for (pos, raw_hit) in out.hits.iter().enumerate() {
            let Value::Object(map) = serde_json::from_str::<Value>(raw_hit).map_err(internal)?
            else {
                return Err(internal("a fetched hit is not a JSON object"));
            };
            let index = map
                .get("_index")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned();
            let id = map
                .get("_id")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned();
            let score = map.get("_score").and_then(Value::as_f64).map(|v| v as f32);
            let source = match map.get("_source") {
                Some(src) => Some(hyper::body::Bytes::from(
                    serde_json::to_vec(src).map_err(internal)?,
                )),
                None => None,
            };
            docs.push(quorix_search::SearchHitDocument {
                index,
                id,
                score,
                segment_index: pos,
                doc_id: u32::try_from(pos).unwrap_or(u32::MAX),
                source,
                full_source: None,
                sort: Vec::new(),
                fields: BTreeMap::new(),
                explanation: None,
            });
            originals.push(map);
        }
        let mut response = quorix_search::SearchResponse {
            took_ms: out.took,
            timed_out: out.timed_out,
            total_hits: out.total.unwrap_or(TotalHits {
                value: 0,
                relation: quorix_query::TotalHitsRelation::Eq,
            }),
            max_score: out.max_score,
            hits: docs,
            rag_answer: None,
        };
        let neural = engine.neural_provider();
        crate::ml_handler::with_optional_ml_caller_security(caller, || {
            pipeline.execute_response_processors_with_neural(
                &mut response,
                plan.pipeline_request.as_ref(),
                neural.as_deref(),
                telemetry.as_mut(),
            )
        })?;
        let mut updated = Vec::with_capacity(response.hits.len());
        for doc in response.hits {
            let mut map = originals[doc.segment_index].clone();
            match doc.score {
                Some(s) if s.is_finite() => {
                    map.insert("_score".to_owned(), json!(s));
                }
                _ => {
                    map.insert("_score".to_owned(), Value::Null);
                }
            }
            match doc.source {
                Some(bytes) => {
                    let src: Value = serde_json::from_slice(&bytes).map_err(internal)?;
                    map.insert("_source".to_owned(), src);
                }
                None => {
                    map.remove("_source");
                }
            }
            updated.push(serde_json::to_string(&Value::Object(map)).map_err(internal)?);
        }
        out.hits = updated;
        out.max_score = response.max_score;
        rag_answer = response.rag_answer;
    }
    if let Some(ref sem) = plan.semantic_highlight {
        crate::semantic_highlight::apply_to_rendered(engine, sem, &mut out.hits, sec)?;
    }
    if telemetry.is_some() || rag_answer.is_some() {
        let mut ext = Vec::with_capacity(128);
        ext.push(b'{');
        let mut need_comma = false;
        if let Some(ref tel) = telemetry {
            let mut inner = Vec::new();
            crate::search_pipeline_handler::write_pipeline_telemetry(&mut inner, tel);
            if inner.len() >= 2 && inner[0] == b'{' && inner[inner.len() - 1] == b'}' {
                ext.extend_from_slice(&inner[1..inner.len() - 1]);
                need_comma = true;
            }
        }
        if let Some(ref answer) = rag_answer {
            if need_comma {
                ext.push(b',');
            }
            ext.extend_from_slice(b"\"retrieval_augmented_generation\":{\"answer\":");
            ext.extend_from_slice(json!(answer).to_string().as_bytes());
            ext.push(b'}');
        }
        ext.push(b'}');
        out.ext = Some(String::from_utf8(ext).map_err(internal)?);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn size_zero_agg_search_with_scroll_keeps_the_query_step() {
        assert!(skip_query_step(false, false, true, 0, false));
        assert!(!skip_query_step(false, true, true, 0, false));
        assert!(!skip_query_step(false, false, true, 0, true));
        assert!(!skip_query_step(false, false, true, 1, false));
        assert!(skip_query_step(true, true, false, 0, false));
    }

    #[test]
    fn syntax_only_sltr_resolver_parses_sltr_without_store() {
        let body = br#"{"query":{"sltr":{"params":{"keywords":"q"},"model":"m1"}}}"#;
        let parsed = quorix_query::sltr::scoped(Some(Arc::new(SyntaxOnlySltrResolver)), || {
            parse_search_request_with_limit(body, &BTreeMap::new(), 1024)
        });
        assert!(parsed.is_ok());
    }

    #[test]
    fn write_script_fields_updates_and_clears_modified_keys() {
        let mut raw_map: Map<String, Value> = serde_json::from_value(json!({
            "size": 10,
            "explain": true,
            "track_scores": true,
            "min_score": 1.5,
            "terminate_after": 5,
            "version": true
        }))
        .expect("map");
        let mut req = SearchRequest::new(
            "idx",
            quorix_query::Query::MatchAll(quorix_query::MatchAllQuery::default()),
        );
        req.from = 3;
        req.size = 20;
        req.explain = false;
        req.track_scores = false;
        req.min_score = None;
        req.track_total_hits = quorix_query::TrackTotalHits::Accurate;
        req.pipeline_source
            .extras
            .insert("profile".to_owned(), quorix_query::ScriptValue::Bool(true));
        write_script_fields(&mut raw_map, &req);
        assert_eq!(raw_map.get("from"), Some(&json!(3)));
        assert_eq!(raw_map.get("size"), Some(&json!(20)));
        assert!(!raw_map.contains_key("explain"));
        assert!(!raw_map.contains_key("track_scores"));
        assert!(!raw_map.contains_key("min_score"));
        assert!(!raw_map.contains_key("terminate_after"));
        assert!(!raw_map.contains_key("version"));
        assert_eq!(raw_map.get("track_total_hits"), Some(&json!(true)));
        assert_eq!(raw_map.get("profile"), Some(&json!(true)));
    }

    #[test]
    fn inner_body_disables_default_search_pipeline() {
        let mut plan = refusal_plan("unused".to_owned(), 0);
        plan.field = Some("group".to_owned());
        let inner = InnerSearch {
            name: "top".to_owned(),
            body: Map::new(),
        };
        let bytes = plan.inner_body(&inner, &json!("a"));
        let parsed: Value = serde_json::from_slice(&bytes).expect("json");
        assert_eq!(parsed.get("search_pipeline"), Some(&json!("_none")));
    }

    #[test]
    fn stub_percolate_clauses_replaces_clause_without_touching_document() {
        let mut body = json!({
            "query": {
                "percolate": {
                    "field": "pq",
                    "document": {"nested": {"percolate": {"field": "inner"}}}
                }
            }
        });
        assert!(stub_percolate_clauses(&mut body));
        assert_eq!(body["query"], json!({"match_all": {}}));
    }

    #[test]
    fn aggs_skip_early_termination_detects_nested_sampler_and_parent() {
        let parse = |raw: &str| quorix_agg::parse_aggs(raw).expect("parse aggs");
        assert!(!aggs_skip_early_termination(&parse(
            r#"{"k":{"terms":{"field":"k"}}}"#
        )));
        assert!(aggs_skip_early_termination(&parse(
            r#"{"s":{"sampler":{"shard_size":10}}}"#
        )));
        assert!(aggs_skip_early_termination(&parse(
            r#"{"d":{"diversified_sampler":{"shard_size":10,"field":"k"}}}"#
        )));
        assert!(aggs_skip_early_termination(&parse(
            r#"{"f":{"filter":{"match_all":{}},"aggs":{"p":{"parent":{"type":"parent"}}}}}"#
        )));
        assert!(aggs_skip_early_termination(&parse(
            r#"{"h":{"geohex_grid":{"field":"loc","precision":3}}}"#
        )));
    }

    #[test]
    fn query_supports_early_termination_matches_opensearch() {
        let parse = |raw: &str| quorix_query::parse_query_dsl(raw).expect("parse query");
        assert!(query_supports_early_termination(&parse(
            r#"{"match_all":{}}"#
        )));
        assert!(query_supports_early_termination(&parse(
            r#"{"term":{"k":"k1"}}"#
        )));
        assert!(query_supports_early_termination(&parse(
            r#"{"match":{"t":"red"}}"#
        )));
        assert!(query_supports_early_termination(&parse(
            r#"{"exists":{"field":"k"}}"#
        )));
        assert!(query_supports_early_termination(&parse(
            r#"{"constant_score":{"filter":{"term":{"k":"k1"}}}}"#
        )));
        assert!(query_supports_early_termination(&parse(
            r#"{"bool":{"filter":[{"term":{"k":"k1"}}]}}"#
        )));
        assert!(!query_supports_early_termination(&parse(
            r#"{"range":{"n":{"lt":40}}}"#
        )));
        assert!(!query_supports_early_termination(&parse(
            r#"{"bool":{"filter":[{"range":{"n":{"lt":40}}}]}}"#
        )));
        assert!(!query_supports_early_termination(&parse(
            r#"{"terms":{"k":["k1","k2"]}}"#
        )));
        assert!(!query_supports_early_termination(&parse(
            r#"{"prefix":{"k":"k"}}"#
        )));
        assert!(!query_supports_early_termination(&parse(
            r#"{"match_none":{}}"#
        )));
    }
}
