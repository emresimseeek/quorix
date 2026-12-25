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
    ContextOwner, FetchReply, FetchStep, MergeSpec, PEER_HEADER, QueryReply, QueryStep,
    STEP_HEADER, ScrollStep, decode,
};
use crate::search_dsl::{
    ParsedSearch, parse_search_request_with_limit, rewrite_stored_scripts_in_body,
};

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
    Query,
    Scroll,
    Fetch,
}

/// A query step that is being run.
pub(super) struct Asked<'a> {
    pub(super) message: &'a QueryStep,
    peer: &'a str,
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
        match self.kind {
            Kind::Query => {}
            Kind::Scroll => return scroll_page(engine, &decode(payload)?, &self.peer, sec, out),
            Kind::Fetch => return fetch(engine, &decode(payload)?, &self.peer, sec, out),
        }
        let message: QueryStep = decode(payload)?;
        let asked = Asked {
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
    failures: &[quorix_common::ShardSearchFailure],
) -> QuorixResult<Box<RawValue>> {
    let mut bytes = b"{".to_vec();
    crate::search_dsl::write_shards(&mut bytes, total, 0, failures);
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

pub(super) fn query(
    asked: &Asked<'_>,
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
    } = prepared;
    let named_queries = if body.windows(7).any(|w| w == b"\"_name\"") {
        extract_named_queries(body)
    } else {
        Vec::new()
    };
    let named_scores = asked.message.named_scores;
    let mut reply = QueryReply {
        context: None,
        scroll: None,
        hits: Vec::new(),
        total: 0,
        total_is_lower: false,
        max_score: None,
        timed_out: false,
        shards: shards_object(total_shards, &failures)?,
        profile: None,
        aggs: None,
        suggest: None,
    };
    let aggs = parsed.aggs.as_ref().filter(|tree| !tree.is_empty());
    if !scope.indices.is_empty() {
        let run = engine.run_partial(scope, allow_partial, |scope| {
            // Without hits and a filter for them, the aggregations count the matches; a scroll
            // still needs the query step so its context is opened.
            let found = if skip_query_step(
                parsed.suggest_only,
                scroll.is_some(),
                aggs.is_some(),
                request.size,
                parsed.post_filter.is_some(),
            ) {
                None
            } else {
                Some(engine.query_step(
                    scope,
                    request,
                    parsed.post_filter.as_ref(),
                    sec,
                    asked.message.several,
                    scroll.is_some(),
                )?)
            };
            let aggs = aggs
                .map(|tree| engine.partial_aggs(scope, request, tree, sec))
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
                reply.shards = shards_object(total_shards, &failures)?;
                return reply.write(out).map_err(internal);
            }
            run => run?,
        };
        failures.extend(more);
        if let Some((suggest, suggest_failures)) = suggest_out {
            failures.extend(suggest_failures);
            reply.suggest = Some(suggest);
        }
        reply.shards = shards_object(total_shards, &failures)?;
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
        if let Some(found) = &mut found {
            let TotalHits { value, relation } = found.total_hits;
            reply.total = value;
            reply.total_is_lower = relation == quorix_query::TotalHitsRelation::Gte;
            reply.max_score = found.max_score.map(f32::to_bits);
            reply.timed_out = found.timed_out;
            reply.hits = std::mem::take(&mut found.hits);
        }
        if parsed.profile {
            reply.profile = Some(profile(&run, request, body)?);
        }
        if let Some(keep_alive) = scroll
            && let Some(found) = &found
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
                    several: asked.message.several,
                    now: asked.message.now,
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
        if let Some(found) = found.filter(|found| !found.candidates.is_empty()) {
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
                now: asked.message.now,
            };
            let opened = engine.node_steps.open(
                ContextOwner {
                    user: &sec.principal.username,
                    tenant: &sec.tenant,
                    security_epoch: sec.security_epoch,
                    node: asked.peer,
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
    let (scope, sec) = engine.scope_for_user(Arc::clone(&state.scope), sec)?;
    let PartialRun {
        value: found,
        failures: more,
        ..
    } = moment::at(Some(step.now), || {
        engine.run_partial(&scope, true, |scope| {
            engine.query_step(
                scope,
                &request,
                state.parsed.post_filter.as_ref(),
                &sec,
                step.several,
                true,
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
        shards: shards_object(state.shards_total, &failures)?,
        profile: None,
        suggest: None,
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
        reply.context = Some(engine.node_steps.open(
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
    let held = engine.node_steps.take(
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
#[derive(Debug, Clone)]
pub struct InnerSearch {
    /// Its name in the answer.
    pub name: String,
    body: Map<String, Value>,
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
    /// Searches that expand the groups of a collapsed search.
    pub inner: Vec<InnerSearch>,
    /// The aggregations.
    pub aggs: Option<AggsPlan>,
    /// The suggestions.
    pub suggest: Option<quorix_search::SuggestRequest>,
    /// `typed_keys` for rendering suggestions.
    pub typed_keys: bool,
    /// Why no node has to be asked: the request cannot be answered over several nodes.
    pub refusal: Option<String>,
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

    /// The body of the search for the group `value` of the collapse field.
    #[must_use]
    pub fn inner_body(&self, inner: &InnerSearch, value: &Value) -> Vec<u8> {
        let field = self.field.clone().unwrap_or_default();
        let in_group = if value.is_null() {
            json!({"bool": {"must_not": [{"exists": {"field": field}}]}})
        } else {
            json!({"match": {field: value}})
        };
        // Without a query the hits of a group have no score.
        let query = match &self.query {
            Some(query) => json!({"bool": {"must": [query], "filter": [in_group]}}),
            None => json!({"bool": {"filter": [{"match_all": {}}, in_group]}}),
        };
        let mut body = inner.body.clone();
        body.insert("query".to_owned(), query);
        if let Some(filter) = &self.post_filter {
            body.insert("post_filter".to_owned(), filter.clone());
        }
        serde_json::to_vec(&Value::Object(body)).unwrap_or_default()
    }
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

fn plan_at(
    engine: &SingleNodeEngine,
    expr: Option<&str>,
    indices: &[String],
    body: &[u8],
    params: &BTreeMap<String, String>,
    now: i64,
) -> Option<Plan> {
    if !crate::query_params::known_in_search(params) {
        return None;
    }
    // `rest_total_hits_as_int` has rules that the other way applies.
    if params.contains_key("rest_total_hits_as_int")
        && body.windows(18).any(|w| w == b"\"track_total_hits\"")
    {
        return None;
    }
    let raw: Value = if body.trim_ascii().is_empty() {
        json!({})
    } else {
        serde_json::from_slice(body).ok()?
    };
    let raw = raw.as_object()?;
    let outside = ["pit", "ext", "percolate"];
    if outside.iter().any(|key| raw.contains_key(*key))
        || body.windows(11).any(|w| w == b"\"percolate\"")
        || body.windows(8).any(|w| w == b"\"hybrid\"")
    {
        return None;
    }
    let scripts = rewrite_stored_scripts_in_body(body, &|id| {
        engine
            .get_stored_script(id)
            .map(|record| (record.lang, record.source))
    })
    .ok()?;
    let parsed = parse_search_request_with_limit(
        scripts.as_deref().unwrap_or(body),
        params,
        engine.bool_max_clause_count(),
    )
    .ok()?;
    let mut request = hit_request(&parsed);
    if parsed.search_pipeline.is_some()
        || request.pit.is_some()
        || request.dfs_statistics
        || (parsed.terminate_after.is_some() && !request.sort.is_empty())
        || engine
            .resolve_default_search_pipeline(indices)
            .is_some_and(|id| id != "_none")
    {
        return None;
    }
    let ignore = param_bool(params, "ignore_unavailable", false).ok()?;
    let allow = param_bool(params, "allow_no_indices", true).ok()?;
    let rollup = crate::rollup_search::prepare(engine, expr, body, params, ignore, allow).ok()?;
    if rollup.body.is_some() {
        return None;
    }
    crate::sort_unmapped::normalize_missing(engine, indices, &mut request.sort);
    let (field, inner) = match &parsed.collapse {
        Some(collapse) => {
            if !collapse.inner_hits.is_empty()
                && quorix_query::joining::query_has_inner_hits(&request.query)
            {
                return None;
            }
            (Some(collapse.field.clone()), inner_searches(raw)?)
        }
        None => (None, Vec::new()),
    };
    let batched_reduce_size = params
        .get("batched_reduce_size")
        .and_then(|v| v.parse().ok())
        .unwrap_or(crate::reduce_phases::DEFAULT_BATCH);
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
    Some(Plan {
        refusal: aggs.as_ref().and_then(AggsPlan::refusal),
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
        inner,
        field,
        query: raw.get("query").cloned(),
        post_filter: raw.get("post_filter").cloned(),
    })
}

/// The `inner_hits` of the `collapse` of a body, as search bodies.
fn inner_searches(raw: &Map<String, Value>) -> Option<Vec<InnerSearch>> {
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
    /// `terminate_after` cut the result.
    pub terminated_early: bool,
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
        if self.terminated_early {
            text.push_str(",\"terminated_early\":true");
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
        out.push(b'}');
        out
    }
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
}
