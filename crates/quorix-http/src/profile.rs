//! The `profile` section of a search response, in the structure of OpenSearch: per shard the
//! query tree with Lucene type names, `rewrite_time` and the collectors, the aggregators with
//! their breakdown and debug values, and the fetch phases with their sub-phases.
//!
//! Nothing here runs unless the request asks for `profile: true`; the normal search path takes no
//! timer and has no extra branch. The numbers come from measuring the real work afterwards, on
//! the index the entry describes:
//!
//! * a query node is run alone as a count; its time and the documents it matched are measured.
//!   Quorix does not split a clause into weight, scorer and iteration, so the whole time of the
//!   run is reported under `next_doc` and the other timers stay `0`.
//! * an aggregator is run alone (with its ancestors) over the query, and once over no documents.
//!   The run over no documents is the setup of the aggregator (`build_leaf_collector`); what the
//!   documents add is `collect`. Counts and debug values are read from the result of the run.
//! * the cost of a fetch sub-phase is the difference between a search with only this phase
//!   switched on and the same search with every phase off.
//!
//! A step that ran but is faster than the clock can tell is reported as `1` ns, never as `0`.

use std::collections::{BTreeMap, BTreeSet};
use std::time::Instant;

use quorix_common::{QuorixResult, SecurityContext};
use quorix_query::{Query, TrackTotalHits};
use quorix_search::{SearchRequest, SourceFilter, SourceProjector};
use serde_json::{Map, Value, json};

use crate::engine::{EngineSearchResult, SearchScope, SingleNodeEngine};
use crate::search_dsl::ParsedSearch;

/// Most query nodes measured for one shard entry.
const MAX_QUERY_NODES: usize = 64;
/// Most aggregators measured for one shard entry.
const MAX_AGG_NODES: usize = 64;
/// Deepest query tree that is walked.
const MAX_QUERY_DEPTH: usize = 24;

/// Runs the hit phases of a search over a scope: the fetch work of the request, without
/// returning the page. The flag says whether the named queries of the request are evaluated.
pub(crate) type RunHits<'a> =
    &'a dyn Fn(&SearchScope, &ParsedSearch, &SearchRequest, bool) -> QuorixResult<()>;

/// What the profile of one search is built from.
pub(crate) struct ProfileInput<'a> {
    pub engine: &'a SingleNodeEngine,
    pub scope: &'a SearchScope,
    pub sec: &'a SecurityContext,
    /// Body of the request as it was searched.
    pub body: &'a [u8],
    pub request: &'a SearchRequest,
    pub parsed: &'a ParsedSearch,
    pub result: &'a EngineSearchResult,
    pub run_hits: RunHits<'a>,
}

fn nanos(started: Instant) -> u64 {
    u64::try_from(started.elapsed().as_nanos())
        .unwrap_or(u64::MAX)
        .max(1)
}

/// The `profile` object: one entry per index of the scope.
pub(crate) fn build(input: &ProfileInput<'_>) -> Value {
    let body: Value = serde_json::from_slice(input.body).unwrap_or(Value::Null);
    let node = input.engine.local_node();
    let mut shards = Vec::with_capacity(input.scope.indices.len());
    for (position, index) in input.scope.indices.iter().enumerate() {
        let sub = input.scope.restrict(&[position]);
        let entry = shard_entry(input, &sub, index, &body);
        let mut shard = Map::new();
        shard.insert(
            "id".to_owned(),
            Value::String(format!("[{}][{index}][0]", node.id.as_str())),
        );
        shard.insert("inbound_network_time_in_millis".to_owned(), json!(0));
        shard.insert("outbound_network_time_in_millis".to_owned(), json!(0));
        shard.insert("searches".to_owned(), json!([entry.search]));
        shard.insert("aggregations".to_owned(), Value::Array(entry.aggregations));
        shard.insert("fetch".to_owned(), Value::Array(entry.fetch));
        shards.push(Value::Object(shard));
    }
    json!({ "shards": shards })
}

struct ShardEntry {
    search: Value,
    aggregations: Vec<Value>,
    fetch: Vec<Value>,
}

fn shard_entry(
    input: &ProfileInput<'_>,
    sub: &SearchScope,
    index: &str,
    body: &Value,
) -> ShardEntry {
    let agg_nodes = body
        .get("aggs")
        .or_else(|| body.get("aggregations"))
        .map(|aggs| parse_agg_nodes(aggs, 0))
        .unwrap_or_default();
    let sliced = agg_nodes.iter().any(|node| node.kind != "global");
    let local = LocalResult::of(input.result, index);

    // Query tree and its measurements.
    let started = Instant::now();
    let rewritten = sub
        .snapshot
        .shards
        .first()
        .and_then(|shard| {
            let rules = crate::field_rules::FieldRules::for_scope_index(sub, input.sec, index);
            crate::engine::rewrite_query_for_index_with_rules(
                &input.request.query,
                &shard.unscoped_mapping.load(),
                Some(rules.as_security_context()),
            )
            .ok()
        })
        .is_some();
    let rewrite_time = if rewritten { nanos(started) } else { 1 };
    let query_json = body.get("query").cloned();
    let (query_tree, root_count) = query_section(input, sub, index, query_json.as_ref(), sliced);

    // Aggregators.
    let mut budget = MAX_AGG_NODES;
    let agg_runs = measure_aggs(input, sub, index, &agg_nodes, &mut budget);
    let aggregations: Vec<Value> = agg_runs.iter().map(|run| run.profile.clone()).collect();

    // Fetch.
    let fetch = fetch_section(input, sub, index, body, &local, &agg_runs);

    // Collectors.
    let top_time = if input.request.size > 0 {
        probe_hits(input, sub, &stripped(input), false)
    } else {
        root_count.nanos
    };
    let agg_time: u64 = agg_runs.iter().map(|run| run.own_total).sum();
    let collectors = collector_section(
        input,
        top_time,
        root_count.nanos,
        agg_time,
        &agg_nodes,
        sliced,
    );

    let search = json!({
        "query": [query_tree],
        "rewrite_time": rewrite_time,
        "collector": collectors,
    });
    ShardEntry {
        search,
        aggregations,
        fetch,
    }
}

/// The hits of the result that belong to one index, in a result of their own.
struct LocalResult {
    segments: BTreeSet<usize>,
    sources: Vec<hyper::body::Bytes>,
    hits: usize,
    inner_hits: BTreeMap<String, usize>,
}

impl LocalResult {
    fn of(result: &EngineSearchResult, index: &str) -> Self {
        let mut local = Self {
            segments: BTreeSet::new(),
            sources: Vec::new(),
            hits: 0,
            inner_hits: BTreeMap::new(),
        };
        for (position, hit) in result.response.hits.iter().enumerate() {
            if result.hit_indices.get(position).map(String::as_str) != Some(index) {
                continue;
            }
            local.hits += 1;
            local.segments.insert(hit.segment_index);
            if let Some(source) = &hit.source {
                local.sources.push(source.clone());
            }
            if let Some(Some(extras)) = result.hit_extras.get(position)
                && let Some(Value::Object(inner)) = extras.get("inner_hits")
            {
                for (name, value) in inner {
                    let count = unraw(value)
                        .pointer("/hits/hits")
                        .and_then(Value::as_array)
                        .map_or(0, Vec::len);
                    *local.inner_hits.entry(name.clone()).or_default() += count;
                }
            }
        }
        local
    }
}

/// `value` with the raw JSON texts that hit extras carry parsed in place.
fn unraw(value: &Value) -> Value {
    match value {
        Value::Object(map) => match map.get(crate::search_dsl::RAW_JSON_KEY) {
            Some(Value::String(text)) => serde_json::from_str(text).unwrap_or(Value::Null),
            _ => Value::Object(map.iter().map(|(k, v)| (k.clone(), unraw(v))).collect()),
        },
        other => other.clone(),
    }
}

/// The hits of `result` that belong to `index`, as a result of their own.
fn index_result(result: &EngineSearchResult, index: &str) -> EngineSearchResult {
    let mut copy = result.clone();
    let keep: Vec<bool> = (0..result.response.hits.len())
        .map(|i| result.hit_indices.get(i).map(String::as_str) == Some(index))
        .collect();
    let pick = |i: usize| keep.get(i).copied().unwrap_or(false);
    let mut position = 0;
    copy.response.hits.retain(|_| {
        position += 1;
        pick(position - 1)
    });
    copy.hit_indices.retain(|name| name == index);
    copy.hit_extras = vec![None; copy.response.hits.len()];
    copy
}

// ---------------------------------------------------------------------------------------------
// Query tree
// ---------------------------------------------------------------------------------------------

struct QueryNode {
    kind: String,
    description: String,
    /// The node as Query DSL, to run it alone.
    dsl: Option<Value>,
    children: Vec<QueryNode>,
}

struct Measure {
    nanos: u64,
    matched: u64,
}

fn count_request(base: &SearchRequest, query: Query) -> SearchRequest {
    let mut request = base.clone();
    request.query = query;
    request.size = 0;
    request.from = 0;
    request.sort.clear();
    request.search_after = None;
    request.track_total_hits = TrackTotalHits::Accurate;
    request.track_scores = false;
    request.explain = false;
    request.rescore.clear();
    request.collapse = None;
    request.source_filter = SourceFilter::None;
    request.stored_fields = None;
    request.docvalue_fields.clear();
    request.script_fields.clear();
    request.fields.clear();
    request.pit = None;
    request
}

fn run_count(input: &ProfileInput<'_>, sub: &SearchScope, query: Query) -> Measure {
    let request = count_request(input.request, query);
    let started = Instant::now();
    let result = input
        .engine
        .search_scope_with_aggs(sub, &request, None, None, None, input.sec, false);
    Measure {
        nanos: nanos(started),
        matched: result.map_or(0, |r| r.response.total_hits.value),
    }
}

fn query_section(
    input: &ProfileInput<'_>,
    sub: &SearchScope,
    index: &str,
    query: Option<&Value>,
    sliced: bool,
) -> (Value, Measure) {
    let scores = needs_scores(input.request);
    let mut budget = MAX_QUERY_NODES;
    let ctx = DescribeCtx {
        engine: input.engine,
        index,
        sec: input.sec,
    };
    let root = match query
        .and_then(Value::as_object)
        .and_then(|o| o.iter().next())
    {
        Some((key, body)) => describe(&ctx, key, body, 0, &mut budget, !scores),
        None => leaf("MatchAllDocsQuery", "*:*", Some(json!({"match_all": {}}))),
    };
    let root = approximate_root(root, query.and_then(Value::as_object));
    let root_measure = run_count(input, sub, input.request.query.clone());
    let mut budget = MAX_QUERY_NODES;
    let root_json = if scores || root.kind == "ConstantScoreQuery" {
        render(input, sub, &root, Some(&root_measure), sliced, &mut budget)
    } else {
        // Without scores OpenSearch wraps the query: the wrapper and the query run together.
        let wrapper = QueryNode {
            kind: "ConstantScoreQuery".to_owned(),
            description: format!("ConstantScore({})", root.description),
            dsl: None,
            children: vec![root],
        };
        render(
            input,
            sub,
            &wrapper,
            Some(&root_measure),
            sliced,
            &mut budget,
        )
    };
    (root_json, root_measure)
}

/// A match-all or numeric range query at the top of the request is wrapped by OpenSearch into
/// an approximating query.
fn approximate_root(root: QueryNode, query: Option<&Map<String, Value>>) -> QueryNode {
    let key = query.and_then(|q| q.keys().next()).map(String::as_str);
    let approximation = match key {
        Some("match_all") | None => Some("*:*".to_owned()),
        Some("range") if root.kind == "IndexOrDocValuesQuery" => root
            .description
            .strip_prefix("IndexOrDocValuesQuery(indexQuery=")
            .and_then(|rest| rest.split_once(", dvQuery="))
            .map(|(index, _)| index.to_owned()),
        _ => None,
    };
    let Some(approximation) = approximation else {
        return root;
    };
    QueryNode {
        kind: "ApproximateScoreQuery".to_owned(),
        description: format!(
            "ApproximateScoreQuery(originalQuery={}, approximationQuery=Approximate({approximation}))",
            root.description
        ),
        dsl: root.dsl,
        children: Vec::new(),
    }
}

fn needs_scores(request: &SearchRequest) -> bool {
    let sorted_by_score = request.sort.is_empty()
        || request
            .sort
            .iter()
            .any(|spec| spec.field == quorix_search::SortField::Score);
    (request.size > 0 && (sorted_by_score || request.track_scores)) || !request.rescore.is_empty()
}

fn render(
    input: &ProfileInput<'_>,
    sub: &SearchScope,
    node: &QueryNode,
    known: Option<&Measure>,
    sliced: bool,
    budget: &mut usize,
) -> Value {
    let measured = match known {
        Some(m) => Measure {
            nanos: m.nanos,
            matched: m.matched,
        },
        None => match node.dsl.as_ref().and_then(parse_query) {
            Some(query) => run_count(input, sub, query),
            None => Measure {
                nanos: 1,
                matched: 0,
            },
        },
    };
    let mut timers: Vec<(&str, u64, u64)> = QUERY_TIMERS.iter().map(|name| (*name, 0, 0)).collect();
    if let Some(slot) = timers.iter_mut().find(|slot| slot.0 == "next_doc") {
        slot.1 = measured.nanos;
        slot.2 = measured.matched;
    }
    let mut out = Map::new();
    out.insert("type".to_owned(), json!(node.kind));
    out.insert("description".to_owned(), json!(node.description));
    out.insert("time_in_nanos".to_owned(), json!(measured.nanos));
    if sliced {
        add_slice_times(&mut out, measured.nanos);
    }
    out.insert("breakdown".to_owned(), breakdown(&timers, sliced));
    let mut children = Vec::new();
    for child in &node.children {
        if *budget == 0 {
            break;
        }
        *budget -= 1;
        children.push(render(input, sub, child, None, sliced, budget));
    }
    if !children.is_empty() {
        out.insert("children".to_owned(), Value::Array(children));
    }
    Value::Object(out)
}

fn parse_query(dsl: &Value) -> Option<Query> {
    quorix_query::parse_query_dsl(&dsl.to_string()).ok()
}

const QUERY_TIMERS: [&str; 9] = [
    "advance",
    "build_scorer",
    "compute_max_score",
    "create_weight",
    "match",
    "next_doc",
    "score",
    "set_min_competitive_score",
    "shallow_advance",
];

fn add_slice_times(out: &mut Map<String, Value>, time: u64) {
    out.insert("max_slice_time_in_nanos".to_owned(), json!(time));
    out.insert("min_slice_time_in_nanos".to_owned(), json!(time));
    out.insert("avg_slice_time_in_nanos".to_owned(), json!(time));
}

const SINGLE_RUN_TIMERS: [&str; 4] = [
    "build_aggregation",
    "initialize",
    "post_collection",
    "reduce",
];

/// A breakdown of `(timer, nanos, count)`; with `sliced` the average, minimum and maximum over
/// the slices follow every entry (the search runs as one slice).
fn breakdown(timers: &[(&str, u64, u64)], sliced: bool) -> Value {
    let mut map = Map::new();
    for (name, time, count) in timers {
        map.insert((*name).to_owned(), json!(time));
        map.insert(format!("{name}_count"), json!(count));
        // OpenSearch keeps no per-slice numbers for the weight, and none for the counts of
        // the aggregator steps that run once per request.
        if sliced && *name != "create_weight" {
            let counted = !SINGLE_RUN_TIMERS.contains(name);
            for prefix in ["avg", "max", "min"] {
                map.insert(format!("{prefix}_{name}"), json!(time));
                if counted {
                    map.insert(format!("{prefix}_{name}_count"), json!(count));
                }
            }
        }
    }
    Value::Object(map)
}

struct DescribeCtx<'a> {
    engine: &'a SingleNodeEngine,
    index: &'a str,
    sec: &'a quorix_common::SecurityContext,
}

impl DescribeCtx<'_> {
    fn numeric(&self, field: &str) -> bool {
        self.field_type(field).is_some_and(|ty| {
            matches!(
                ty.as_str(),
                "byte"
                    | "short"
                    | "integer"
                    | "long"
                    | "unsigned_long"
                    | "half_float"
                    | "float"
                    | "double"
                    | "scaled_float"
                    | "date"
                    | "date_nanos"
                    | "boolean"
            )
        })
    }

    fn keyword(&self, field: &str) -> bool {
        self.field_type(field)
            .is_some_and(|ty| matches!(ty.as_str(), "keyword" | "constant_keyword" | "wildcard"))
    }

    fn field_type(&self, field: &str) -> Option<quorix_common::FieldType> {
        self.engine.field_or_flat_leaf_type_for_targets_sec(
            &[self.index.to_owned()],
            field,
            self.sec,
        )
    }
}

const MULTI_TERM: &str = "MultiTermQueryConstantScoreBlendedWrapper";

fn index_or_doc_values(field: &str, range: &str) -> String {
    format!("IndexOrDocValuesQuery(indexQuery={field}:{range}, dvQuery={field}:{range})")
}

/// The inclusive range Lucene prints for a numeric field: exclusive bounds step by one and an
/// open end is the smallest or largest value of the type.
fn numeric_range(ty: &str, low: Option<(&str, bool)>, high: Option<(&str, bool)>) -> String {
    let (min, max) = match ty {
        "byte" | "short" | "integer" => (i64::from(i32::MIN), i64::from(i32::MAX)),
        _ => (i64::MIN, i64::MAX),
    };
    let integral = matches!(
        ty,
        "byte" | "short" | "integer" | "long" | "date" | "date_nanos"
    );
    let side = |bound: Option<(&str, bool)>, open: i64, step: i64| match bound {
        None => open.to_string(),
        Some((text, exclusive)) => match (integral, text.parse::<i64>()) {
            (true, Ok(number)) if exclusive => number.saturating_add(step).to_string(),
            _ => text.to_owned(),
        },
    };
    format!("[{} TO {}]", side(low, min, 1), side(high, max, -1))
}

fn leaf(kind: &str, description: &str, dsl: Option<Value>) -> QueryNode {
    QueryNode {
        kind: kind.to_owned(),
        description: description.to_owned(),
        dsl,
        children: Vec::new(),
    }
}

fn scalar(value: &Value) -> String {
    match value {
        Value::String(s) => s.clone(),
        Value::Null => "null".to_owned(),
        Value::Object(map) => ["value", "query", "term"]
            .iter()
            .find_map(|key| map.get(*key))
            .map(scalar)
            .unwrap_or_default(),
        other => other.to_string(),
    }
}

fn camel(key: &str) -> String {
    key.split('_')
        .map(|word| {
            let mut chars = word.chars();
            chars.next().map_or_else(String::new, |first| {
                first.to_uppercase().collect::<String>() + chars.as_str()
            })
        })
        .collect()
}

fn text_tokens(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|token| !token.is_empty())
        .map(str::to_lowercase)
        .collect()
}

fn clause_nodes(value: Option<&Value>) -> Vec<(&String, &Value)> {
    fn first(value: &Value) -> Option<(&String, &Value)> {
        value.as_object().and_then(|map| map.iter().next())
    }
    match value {
        Some(Value::Array(items)) => items.iter().filter_map(first).collect(),
        Some(single @ Value::Object(_)) => first(single).into_iter().collect(),
        _ => Vec::new(),
    }
}

fn describe(
    ctx: &DescribeCtx<'_>,
    key: &str,
    body: &Value,
    depth: usize,
    budget: &mut usize,
    filter_context: bool,
) -> QueryNode {
    let dsl = Some(json!({ key: body }));
    let field_entry = body.as_object().and_then(|map| {
        map.iter()
            .find(|(name, _)| !matches!(name.as_str(), "boost" | "_name"))
    });
    let field = field_entry.map(|(name, _)| name.as_str()).unwrap_or("");
    let value = field_entry
        .map(|(_, value)| scalar(value))
        .unwrap_or_default();
    match key {
        "match_all" => leaf("MatchAllDocsQuery", "*:*", dsl),
        "match_none" => leaf("MatchNoDocsQuery", "MatchNoDocsQuery(\"\")", dsl),
        "term" => {
            if ctx.numeric(field) {
                leaf(
                    "IndexOrDocValuesQuery",
                    &index_or_doc_values(field, &format!("[{value} TO {value}]")),
                    dsl,
                )
            } else {
                leaf("TermQuery", &format!("{field}:{value}"), dsl)
            }
        }
        "terms" => {
            let values: Vec<String> = field_entry
                .and_then(|(_, v)| v.as_array())
                .map(|items| items.iter().map(scalar).collect())
                .unwrap_or_default();
            if ctx.numeric(field) {
                leaf(
                    "IndexOrDocValuesQuery",
                    &format!(
                        "IndexOrDocValuesQuery(indexQuery={field}:{{{}}}, dvQuery={field}: [{}])",
                        values.join(" "),
                        values.join(", ")
                    ),
                    dsl,
                )
            } else {
                leaf(
                    "TermInSetQuery",
                    &format!("{field}:({})", values.join(" ")),
                    dsl,
                )
            }
        }
        "ids" => {
            let values: Vec<String> = body
                .get("values")
                .and_then(Value::as_array)
                .map(|items| items.iter().map(scalar).collect())
                .unwrap_or_default();
            leaf(
                "TermInSetQuery",
                &format!("_id:({})", values.join(" ")),
                dsl,
            )
        }
        "exists" => {
            let name = body.get("field").map(scalar).unwrap_or_default();
            leaf(
                "FieldExistsQuery",
                &format!("FieldExistsQuery [field={name}]"),
                dsl,
            )
        }
        "prefix" => leaf(MULTI_TERM, &format!("{field}:{value}*"), dsl),
        "wildcard" => leaf(MULTI_TERM, &format!("{field}:{value}"), dsl),
        "regexp" => leaf(MULTI_TERM, &format!("{field}:/{value}/"), dsl),
        "fuzzy" => {
            let edits = match value.chars().count() {
                0..=2 => 0,
                3..=5 => 1,
                _ => 2,
            };
            if edits == 0 {
                leaf("TermQuery", &format!("{field}:{value}"), dsl)
            } else {
                leaf("FuzzyQuery", &format!("{field}:{value}~{edits}"), dsl)
            }
        }
        "range" => {
            let params = field_entry.and_then(|(_, v)| v.as_object());
            let bound = |names: [&str; 2]| {
                names
                    .iter()
                    .find_map(|name| params.and_then(|p| p.get(*name)))
                    .map(scalar)
            };
            let low = bound(["gte", "gt"]);
            let high = bound(["lte", "lt"]);
            let exclusive_low = params.is_some_and(|p| p.contains_key("gt"));
            let exclusive_high = params.is_some_and(|p| p.contains_key("lt"));
            if ctx.numeric(field) {
                let range = numeric_range(
                    ctx.field_type(field)
                        .as_ref()
                        .map_or("long", |t| t.as_str()),
                    low.as_deref().map(|v| (v, exclusive_low)),
                    high.as_deref().map(|v| (v, exclusive_high)),
                );
                leaf(
                    "IndexOrDocValuesQuery",
                    &index_or_doc_values(field, &range),
                    dsl,
                )
            } else {
                let range = format!(
                    "{}{} TO {}{}",
                    if exclusive_low { '{' } else { '[' },
                    low.as_deref().unwrap_or("*"),
                    high.as_deref().unwrap_or("*"),
                    if exclusive_high { '}' } else { ']' },
                );
                leaf("TermRangeQuery", &format!("{field}:{range}"), dsl)
            }
        }
        "match_phrase" => {
            let tokens = text_tokens(&value).join(" ");
            leaf("PhraseQuery", &format!("{field}:\"{tokens}\""), dsl)
        }
        "match" => describe_match(
            ctx,
            field,
            field_entry.map(|(_, v)| v),
            &value,
            dsl,
            filter_context,
        ),
        "bool" => describe_bool(ctx, body, dsl, depth, budget, filter_context),
        "constant_score" => {
            let children = clause_nodes(body.get("filter"))
                .into_iter()
                .filter_map(|(k, v)| child(ctx, k, v, depth, budget, true))
                .collect::<Vec<_>>();
            let inner = children
                .first()
                .map(|c| c.description.clone())
                .unwrap_or_default();
            QueryNode {
                kind: "ConstantScoreQuery".to_owned(),
                description: format!("ConstantScore({inner})"),
                dsl,
                children,
            }
        }
        "dis_max" => {
            let children: Vec<QueryNode> = clause_nodes(body.get("queries"))
                .into_iter()
                .filter_map(|(k, v)| child(ctx, k, v, depth, budget, filter_context))
                .collect();
            let tie = body
                .get("tie_breaker")
                .and_then(Value::as_f64)
                .unwrap_or(0.0);
            let joined: Vec<&str> = children.iter().map(|c| c.description.as_str()).collect();
            QueryNode {
                kind: "DisjunctionMaxQuery".to_owned(),
                description: format!("({})~{tie:?}", joined.join(" | ")),
                dsl,
                children,
            }
        }
        "function_score" => {
            let children: Vec<QueryNode> = clause_nodes(body.get("query"))
                .into_iter()
                .filter_map(|(k, v)| child(ctx, k, v, depth, budget, filter_context))
                .collect();
            let inner = children
                .first()
                .map_or_else(|| "*:*".to_owned(), |c| c.description.clone());
            QueryNode {
                kind: "FunctionScoreQuery".to_owned(),
                description: format!("function score ({inner},functions:[])"),
                dsl,
                children,
            }
        }
        "nested" => {
            let children: Vec<QueryNode> = clause_nodes(body.get("query"))
                .into_iter()
                .filter_map(|(k, v)| child(ctx, k, v, depth, budget, filter_context))
                .collect();
            let inner = children
                .first()
                .map(|c| c.description.clone())
                .unwrap_or_default();
            QueryNode {
                kind: "ToParentBlockJoinQuery".to_owned(),
                description: format!("ToParentBlockJoinQuery ({inner})"),
                dsl,
                children,
            }
        }
        "span_field_masking" | "field_masking_span" => {
            let children: Vec<QueryNode> = clause_nodes(body.get("query"))
                .into_iter()
                .filter_map(|(k, v)| child(ctx, k, v, depth, budget, filter_context))
                .collect();
            let inner = children
                .first()
                .map(|c| c.description.clone())
                .unwrap_or_default();
            let target = body.get("field").map(scalar).unwrap_or_default();
            QueryNode {
                kind: "FieldMaskingSpanQuery".to_owned(),
                description: format!("mask({inner}) as {target}"),
                dsl,
                children,
            }
        }
        "span_term" => {
            let term = field_entry
                .and_then(|(_, v)| {
                    v.as_object()
                        .and_then(|o| o.get("value").or_else(|| o.get("term")))
                        .or(Some(v))
                })
                .map(scalar)
                .unwrap_or_default();
            leaf("SpanTermQuery", &format!("{field}:{term}"), dsl)
        }
        other => {
            let mut text = body.to_string();
            text.truncate(text.char_indices().nth(120).map_or(text.len(), |(i, _)| i));
            leaf(
                &format!("{}Query", camel(other)),
                &format!("{other}:{text}"),
                dsl,
            )
        }
    }
}

fn child(
    ctx: &DescribeCtx<'_>,
    key: &str,
    body: &Value,
    depth: usize,
    budget: &mut usize,
    filter_context: bool,
) -> Option<QueryNode> {
    if depth >= MAX_QUERY_DEPTH || *budget == 0 {
        return None;
    }
    *budget -= 1;
    Some(describe(ctx, key, body, depth + 1, budget, filter_context))
}

fn describe_match(
    ctx: &DescribeCtx<'_>,
    field: &str,
    params: Option<&Value>,
    text: &str,
    dsl: Option<Value>,
    filter_context: bool,
) -> QueryNode {
    let tokens = if ctx.keyword(field) {
        vec![text.to_owned()]
    } else {
        text_tokens(text)
    };
    let term = |token: &str| {
        let dsl = Some(json!({"term": {field: token}}));
        if ctx.numeric(field) {
            leaf(
                "IndexOrDocValuesQuery",
                &index_or_doc_values(field, &format!("[{token} TO {token}]")),
                dsl,
            )
        } else {
            leaf("TermQuery", &format!("{field}:{token}"), dsl)
        }
    };
    match tokens.as_slice() {
        [] => leaf("MatchNoDocsQuery", "MatchNoDocsQuery(\"\")", dsl),
        [only] => {
            let mut node = term(only);
            node.dsl = dsl;
            node
        }
        many => {
            let and = params
                .and_then(|p| p.get("operator"))
                .and_then(Value::as_str)
                .is_some_and(|op| op.eq_ignore_ascii_case("and"));
            let minimum = params
                .and_then(|p| p.get("minimum_should_match"))
                .and_then(|m| {
                    m.as_u64()
                        .or_else(|| m.as_str().and_then(|s| s.parse().ok()))
                });
            let nodes: Vec<QueryNode> = many.iter().map(|t| term(t)).collect();
            let prefix = match (and, filter_context) {
                (true, true) => "#",
                (true, false) => "+",
                _ => "",
            };
            let joined: Vec<String> = nodes
                .iter()
                .map(|n| format!("{prefix}{}", n.description))
                .collect();
            let description = match minimum {
                Some(m) if !and => format!("({})~{m}", joined.join(" ")),
                _ => joined.join(" "),
            };
            QueryNode {
                kind: "BooleanQuery".to_owned(),
                description,
                dsl,
                children: nodes,
            }
        }
    }
}

fn describe_bool(
    ctx: &DescribeCtx<'_>,
    body: &Value,
    dsl: Option<Value>,
    depth: usize,
    budget: &mut usize,
    filter_context: bool,
) -> QueryNode {
    let mut children = Vec::new();
    let mut parts = Vec::new();
    let required =
        !clause_nodes(body.get("must")).is_empty() || !clause_nodes(body.get("filter")).is_empty();
    let optional_only_scores = body
        .get("minimum_should_match")
        .and_then(Value::as_u64)
        .is_none_or(|m| m == 0);
    for (clause, prefix) in [
        ("must", "+"),
        ("must_not", "-"),
        ("should", ""),
        ("filter", "#"),
    ] {
        let prefix = if filter_context && clause == "must" {
            "#"
        } else {
            prefix
        };
        let inner_filter = filter_context || clause == "filter" || clause == "must_not";
        // Without scores the optional clauses next to required ones cannot change the result.
        if filter_context && clause == "should" && required && optional_only_scores {
            continue;
        }
        for (key, value) in clause_nodes(body.get(clause)) {
            if let Some(node) = child(ctx, key, value, depth, budget, inner_filter) {
                let text = if node.kind == "BooleanQuery" && !node.description.starts_with('(') {
                    format!("({})", node.description)
                } else {
                    node.description.clone()
                };
                parts.push(format!("{prefix}{text}"));
                children.push(node);
            }
        }
    }
    let minimum = body.get("minimum_should_match").and_then(|m| {
        m.as_u64()
            .or_else(|| m.as_str().and_then(|s| s.parse().ok()))
    });
    let description = match minimum {
        Some(m) if m > 0 => format!("({})~{m}", parts.join(" ")),
        _ => parts.join(" "),
    };
    QueryNode {
        kind: "BooleanQuery".to_owned(),
        description,
        dsl,
        children,
    }
}

// ---------------------------------------------------------------------------------------------
// Collectors
// ---------------------------------------------------------------------------------------------

fn collector(name: &str, reason: &str, time: u64, sliced: bool, children: Vec<Value>) -> Value {
    let mut out = Map::new();
    out.insert("name".to_owned(), json!(name));
    out.insert("reason".to_owned(), json!(reason));
    out.insert("time_in_nanos".to_owned(), json!(time));
    if sliced {
        out.insert("reduce_time_in_nanos".to_owned(), json!(0));
        add_slice_times(&mut out, time);
        out.insert("slice_count".to_owned(), json!(1));
    }
    if !children.is_empty() {
        out.insert("children".to_owned(), Value::Array(children));
    }
    Value::Object(out)
}

fn collector_section(
    input: &ProfileInput<'_>,
    top_time: u64,
    count_time: u64,
    agg_time: u64,
    aggs: &[AggNode],
    sliced: bool,
) -> Vec<Value> {
    let request = input.request;
    let mut base = if request.size == 0 {
        let name = if sliced {
            "EarlyTerminatingCollectorManager"
        } else {
            "EarlyTerminatingCollector"
        };
        collector(name, "search_count", count_time, sliced, Vec::new())
    } else {
        let score_sorted = request.sort.is_empty()
            || request
                .sort
                .iter()
                .all(|spec| spec.field == quorix_search::SortField::Score);
        let name = match (sliced, score_sorted) {
            (true, _) => "SimpleTopDocsCollectorManager",
            (false, true) => "TopScoreDocCollector",
            (false, false) => "SimpleFieldCollector",
        };
        collector(name, "search_top_hits", top_time, sliced, Vec::new())
    };
    if input.parsed.post_filter.is_some() {
        let name = if sliced {
            "FilteredCollectorManager"
        } else {
            "FilteredCollector"
        };
        let time = base["time_in_nanos"].as_u64().unwrap_or(1);
        base = collector(name, "search_post_filter", time, sliced, vec![base]);
    }
    if request.min_score.is_some() {
        let time = base["time_in_nanos"].as_u64().unwrap_or(1);
        base = collector(
            "MinimumScoreCollector",
            "search_min_score",
            time,
            false,
            vec![base],
        );
    }
    let names: Vec<&str> = aggs
        .iter()
        .filter(|node| node.kind != "global")
        .map(|node| node.name.as_str())
        .collect();
    if names.is_empty() {
        return vec![base];
    }
    let base_time = base["time_in_nanos"].as_u64().unwrap_or(1);
    let aggregation = collector(
        &format!("NonGlobalAggCollectorManager: [[{}]]", names.join(", ")),
        "aggregation",
        agg_time.max(1),
        true,
        Vec::new(),
    );
    vec![collector(
        "QueryCollectorManager",
        "search_multi",
        base_time + agg_time.max(1),
        true,
        vec![base, aggregation],
    )]
}

// ---------------------------------------------------------------------------------------------
// Aggregations
// ---------------------------------------------------------------------------------------------

struct AggNode {
    name: String,
    kind: String,
    params: Value,
    children: Vec<AggNode>,
}

const PIPELINE_AGGS: &[&str] = &[
    "avg_bucket",
    "sum_bucket",
    "min_bucket",
    "max_bucket",
    "stats_bucket",
    "extended_stats_bucket",
    "percentiles_bucket",
    "bucket_script",
    "bucket_selector",
    "bucket_sort",
    "cumulative_sum",
    "cumulative_cardinality",
    "derivative",
    "serial_diff",
    "moving_avg",
    "moving_fn",
    "normalize",
];

fn parse_agg_nodes(aggs: &Value, depth: usize) -> Vec<AggNode> {
    let Some(map) = aggs.as_object() else {
        return Vec::new();
    };
    if depth > quorix_agg::MAX_AGG_DEPTH {
        return Vec::new();
    }
    let mut out = Vec::new();
    for (name, spec) in map {
        let Some(spec) = spec.as_object() else {
            continue;
        };
        let Some((kind, params)) = spec
            .iter()
            .find(|(key, _)| !matches!(key.as_str(), "aggs" | "aggregations" | "meta"))
        else {
            continue;
        };
        if PIPELINE_AGGS.contains(&kind.as_str()) {
            continue;
        }
        let children = spec
            .get("aggs")
            .or_else(|| spec.get("aggregations"))
            .map(|sub| parse_agg_nodes(sub, depth + 1))
            .unwrap_or_default();
        out.push(AggNode {
            name: name.clone(),
            kind: kind.clone(),
            params: params.clone(),
            children,
        });
    }
    out.sort_by(|a, b| a.name.cmp(&b.name));
    out
}

struct AggProfile {
    profile: Value,
    /// Own time of the aggregator and of all below it.
    own_total: u64,
    /// `top_hits` aggregators found at or below this one: name and returned hits.
    top_hits: Vec<(String, Vec<hyper::body::Bytes>, u64)>,
}

fn chain_json(path: &[&AggNode]) -> Value {
    let mut inner: Option<(String, Value)> = None;
    for node in path.iter().rev() {
        let mut map = Map::new();
        map.insert(node.kind.clone(), node.params.clone());
        if let Some((name, value)) = inner.take() {
            map.insert("aggs".to_owned(), json!({ name: value }));
        }
        inner = Some((node.name.clone(), Value::Object(map)));
    }
    inner.map_or(Value::Null, |(name, value)| json!({ name: value }))
}

struct AggRun {
    nanos: u64,
    matched: u64,
    json: Option<Value>,
}

fn run_aggs(input: &ProfileInput<'_>, sub: &SearchScope, path: &[&AggNode], empty: bool) -> AggRun {
    let failed = AggRun {
        nanos: 1,
        matched: 0,
        json: None,
    };
    let Ok(tree) = quorix_agg::parse_aggs(&chain_json(path).to_string()) else {
        return failed;
    };
    let query = if empty {
        match quorix_query::parse_query_dsl("{\"match_none\":{}}") {
            Ok(query) => query,
            Err(_) => return failed,
        }
    } else {
        input.request.query.clone()
    };
    let request = count_request(input.request, query);
    let started = Instant::now();
    let result = input.engine.search_scope_with_aggs(
        sub,
        &request,
        Some(&tree),
        None,
        None,
        input.sec,
        false,
    );
    let nanos = nanos(started);
    match result {
        Ok(result) => AggRun {
            nanos,
            matched: result.response.total_hits.value,
            json: result
                .aggregations_json
                .as_deref()
                .and_then(|text| serde_json::from_str(text).ok()),
        },
        Err(_) => failed,
    }
}

/// The result nodes of the aggregator at `names` inside the aggregations object `root`.
fn instances<'a>(root: &'a Value, names: &[&str]) -> Vec<&'a Value> {
    let Some((first, rest)) = names.split_first() else {
        return Vec::new();
    };
    let mut current: Vec<&Value> = root.get(*first).into_iter().collect();
    for name in rest {
        let mut next = Vec::new();
        for node in &current {
            for bucket in buckets_of(node) {
                if let Some(found) = bucket.get(*name) {
                    next.push(found);
                }
            }
        }
        current = next;
    }
    current
}

fn buckets_of(node: &Value) -> Vec<&Value> {
    match node.get("buckets") {
        Some(Value::Array(items)) => items.iter().collect(),
        Some(Value::Object(map)) => map.values().collect(),
        _ => vec![node],
    }
}

fn doc_total(nodes: &[&Value]) -> u64 {
    nodes
        .iter()
        .flat_map(|node| buckets_of(node))
        .filter_map(|bucket| bucket.get("doc_count").and_then(Value::as_u64))
        .sum()
}

fn bucket_total(nodes: &[&Value]) -> u64 {
    nodes
        .iter()
        .filter(|node| node.get("buckets").is_some())
        .flat_map(|node| buckets_of(node))
        .filter(|bucket| bucket.get("doc_count").and_then(Value::as_u64).unwrap_or(0) > 0)
        .count() as u64
}

fn measure_aggs(
    input: &ProfileInput<'_>,
    sub: &SearchScope,
    index: &str,
    nodes: &[AggNode],
    budget: &mut usize,
) -> Vec<AggProfile> {
    let mut out = Vec::new();
    if nodes.is_empty() {
        return out;
    }
    // What the search costs without any aggregator, over the query and over no documents; an
    // aggregator is charged only for what it adds.
    let base_full = run_count(input, sub, input.request.query.clone()).nanos;
    let base_empty = quorix_query::parse_query_dsl("{\"match_none\":{}}")
        .map_or(1, |query| run_count(input, sub, query).nanos);
    for node in nodes {
        if *budget == 0 {
            break;
        }
        let mut path = vec![node];
        out.push(measure_agg(
            input, sub, index, &mut path, base_full, base_empty, budget,
        ));
    }
    out
}

fn numeric_type(ty: &str) -> bool {
    matches!(
        ty,
        "byte"
            | "short"
            | "integer"
            | "long"
            | "unsigned_long"
            | "half_float"
            | "float"
            | "double"
            | "scaled_float"
            | "date"
            | "date_nanos"
            | "boolean"
    )
}

fn class_name(node: &AggNode, field_type: Option<&str>) -> String {
    let numeric = field_type.is_some_and(numeric_type);
    let hint = node.params.get("execution_hint").and_then(Value::as_str);
    let name = match node.kind.as_str() {
        "avg" => "AvgAggregator",
        "sum" => "SumAggregator",
        "min" => "MinAggregator",
        "max" => "MaxAggregator",
        "value_count" => "ValueCountAggregator",
        "stats" => "StatsAggregator",
        "extended_stats" => "ExtendedStatsAggregator",
        "weighted_avg" => "WeightedAvgAggregator",
        "cardinality" => "CardinalityAggregator",
        "percentiles" if node.params.get("hdr").is_some() => "HDRPercentilesAggregator",
        "percentiles" => "TDigestPercentilesAggregator",
        "percentile_ranks" if node.params.get("hdr").is_some() => "HDRPercentileRanksAggregator",
        "percentile_ranks" => "TDigestPercentileRanksAggregator",
        "top_hits" => "TopHitsAggregator",
        "top_metrics" => "TopMetricsAggregator",
        "geo_bounds" => "GeoBoundsAggregator",
        "geo_centroid" => "GeoCentroidAggregator",
        "matrix_stats" => "MatrixStatsAggregator",
        "median_absolute_deviation" => "MedianAbsoluteDeviationAggregator",
        "scripted_metric" => "ScriptedMetricAggregator",
        "terms" if numeric => "NumericTermsAggregator",
        "terms" if hint == Some("map") => "MapStringTermsAggregator",
        "terms" => "GlobalOrdinalsStringTermsAggregator",
        "significant_terms" if numeric => "NumericTermsAggregator",
        "significant_terms" => "GlobalOrdinalsStringTermsAggregator",
        "rare_terms" if numeric => "LongRareTermsAggregator",
        "rare_terms" => "StringRareTermsAggregator",
        "multi_terms" => "MultiTermsAggregator",
        "histogram" => "NumericHistogramAggregator",
        "date_histogram" => "DateHistogramAggregator",
        "auto_date_histogram" => "AutoDateHistogramAggregator.FromSingle",
        "variable_width_histogram" => "VariableWidthHistogramAggregator",
        "range" | "date_range" | "geo_distance" => "RangeAggregator",
        "ip_range" => "BinaryRangeAggregator",
        "composite" => "CompositeAggregator",
        "filter" => "FilterAggregator",
        "filters" => "FiltersAggregator",
        "missing" => "MissingAggregator",
        "global" => "GlobalAggregator",
        "sampler" => "SamplerAggregator",
        "diversified_sampler" => "DiversifiedSamplerAggregator",
        "adjacency_matrix" => "AdjacencyMatrixAggregator",
        "geohash_grid" => "GeoHashGridAggregator",
        "geotile_grid" => "GeoTileGridAggregator",
        "geohex_grid" => "GeoHexGridAggregator",
        "nested" => "NestedAggregator",
        "reverse_nested" => "ReverseNestedAggregator",
        "children" => "ParentToChildrenAggregator",
        "parent" => "ChildrenToParentAggregator",
        other => return format!("{}Aggregator", camel(other)),
    };
    name.to_owned()
}

fn debug_values(
    node: &AggNode,
    field_type: Option<&str>,
    result: &[&Value],
    segments: u64,
    matched: u64,
    top_level: bool,
) -> Map<String, Value> {
    let mut debug = Map::new();
    let numeric = field_type.is_some_and(numeric_type);
    let buckets = bucket_total(result);
    let deferred = || -> Vec<String> {
        if node.params.get("collect_mode").and_then(Value::as_str) == Some("breadth_first") {
            node.children
                .iter()
                .map(|child| child.name.clone())
                .collect()
        } else {
            Vec::new()
        }
    };
    let rewrite_counters = |debug: &mut Map<String, Value>| {
        debug.insert("optimized_segments".to_owned(), json!(0));
        debug.insert("unoptimized_segments".to_owned(), json!(segments));
        debug.insert("leaf_visited".to_owned(), json!(0));
        debug.insert("inner_visited".to_owned(), json!(0));
    };
    match node.kind.as_str() {
        "terms" | "significant_terms" => {
            let size = node
                .params
                .get("size")
                .and_then(Value::as_u64)
                .unwrap_or(10);
            debug.insert("total_buckets".to_owned(), json!(buckets));
            let strategy = if node.kind == "significant_terms" || buckets > size {
                "priority_queue"
            } else {
                "select_all"
            };
            debug.insert("result_selection_strategy".to_owned(), json!(strategy));
            let deferred = deferred();
            if !deferred.is_empty() {
                debug.insert("deferred_aggregators".to_owned(), json!(deferred));
            }
            if numeric {
                let result_strategy = match field_type {
                    Some("unsigned_long") => "unsigned_long_terms",
                    Some("float" | "double" | "half_float" | "scaled_float") => "double_terms",
                    _ => "long_terms",
                };
                debug.insert("result_strategy".to_owned(), json!(result_strategy));
            } else {
                let result_strategy = if node.kind == "terms" {
                    "terms"
                } else {
                    "significant_terms"
                };
                debug.insert("result_strategy".to_owned(), json!(result_strategy));
                if node.params.get("execution_hint").and_then(Value::as_str) != Some("map") {
                    // Global ordinals are only left unmapped when one bucket is collected, no
                    // include/exclude rule applies and no sub-aggregator needs the mapping.
                    let filtered = node.params.get("include").is_some()
                        || node.params.get("exclude").is_some();
                    let by_aggregation =
                        node.params
                            .pointer("/order")
                            .is_some_and(|order| match order {
                                Value::Object(map) => map.keys().any(|k| !k.starts_with('_')),
                                Value::Array(items) => items.iter().any(|item| {
                                    item.as_object()
                                        .is_some_and(|m| m.keys().any(|k| !k.starts_with('_')))
                                }),
                                _ => false,
                            });
                    let deferred_children = node.params.get("collect_mode").and_then(Value::as_str)
                        == Some("breadth_first")
                        && !by_aggregation;
                    let dense =
                        top_level && !filtered && (node.children.is_empty() || deferred_children);
                    debug.insert(
                        "collection_strategy".to_owned(),
                        json!(if dense { "dense" } else { "remap" }),
                    );
                    debug.insert(
                        "has_filter".to_owned(),
                        json!(
                            node.params.get("include").is_some()
                                || node.params.get("exclude").is_some()
                        ),
                    );
                    debug.insert("segments_with_single_valued_ords".to_owned(), json!(0));
                    debug.insert("segments_with_multi_valued_ords".to_owned(), json!(0));
                }
            }
        }
        "histogram" => {
            debug.insert("total_buckets".to_owned(), json!(buckets));
        }
        "date_histogram" => {
            debug.insert("total_buckets".to_owned(), json!(buckets));
            rewrite_counters(&mut debug);
        }
        "auto_date_histogram" => {
            debug.insert("surviving_buckets".to_owned(), json!(buckets));
            debug.insert("skiplist_collectors_used".to_owned(), json!(0));
            rewrite_counters(&mut debug);
        }
        "range" | "date_range" | "composite" => rewrite_counters(&mut debug),
        "cardinality" => {
            let (empty, numeric_used, string_hashing) = if matched == 0 {
                (segments, 0, 0)
            } else if numeric {
                (0, segments, 0)
            } else {
                (0, 0, segments)
            };
            debug.insert("empty_collectors_used".to_owned(), json!(empty));
            debug.insert("numeric_collectors_used".to_owned(), json!(numeric_used));
            debug.insert("ordinals_collectors_used".to_owned(), json!(0));
            debug.insert("ordinals_collectors_overhead_too_high".to_owned(), json!(0));
            debug.insert(
                "string_hashing_collectors_used".to_owned(),
                json!(string_hashing),
            );
            debug.insert("hybrid_collectors_used".to_owned(), json!(0));
        }
        _ => {}
    }
    debug
}

fn agg_breakdown(
    initialize: u64,
    setup: u64,
    collect: u64,
    post: u64,
    build: u64,
    counts: [u64; 5],
) -> Value {
    let timers = [
        ("build_aggregation", build, counts[4]),
        ("build_leaf_collector", setup, counts[1]),
        ("collect", collect, counts[2]),
        ("initialize", initialize, counts[0]),
        ("post_collection", post, counts[3]),
        ("reduce", 0, 0),
    ];
    breakdown(&timers, true)
}

fn measure_agg(
    input: &ProfileInput<'_>,
    sub: &SearchScope,
    index: &str,
    path: &mut Vec<&AggNode>,
    parent_full: u64,
    parent_setup: u64,
    budget: &mut usize,
) -> AggProfile {
    *budget = budget.saturating_sub(1);
    let node = *path.last().expect("path holds the aggregator");
    let names: Vec<&str> = path.iter().map(|n| n.name.as_str()).collect();
    let field_type = node
        .params
        .get("field")
        .and_then(Value::as_str)
        .and_then(|field| {
            input.engine.field_or_flat_leaf_type_for_targets_sec(
                &[index.to_owned()],
                field,
                input.sec,
            )
        });
    let field_type = field_type.as_ref().map(|ty| ty.as_str());
    let segments = sub.snapshot.segments.len() as u64;

    // Preparing the aggregator: reading its specification.
    let started = Instant::now();
    let prepared = quorix_agg::parse_aggs(&chain_json(&[node]).to_string()).is_ok();
    let initialize = if prepared { nanos(started) } else { 1 };

    let empty = run_aggs(input, sub, path, true);
    let full = run_aggs(input, sub, path, false);

    let setup = empty.nanos.saturating_sub(parent_setup).max(1);
    let own = full.nanos.saturating_sub(parent_full).max(1);
    let collect = own.saturating_sub(setup).max(1);

    let (result, collected) = match &full.json {
        Some(json) => {
            let found = instances(json, &names);
            let collected = if path.len() == 1 {
                full.matched
            } else {
                doc_total(&instances(json, &names[..names.len() - 1]))
            };
            (found, collected)
        }
        None => (Vec::new(), 0),
    };

    // Building the result of this aggregator for the response, and the checks over it.
    let started = Instant::now();
    let _rendered: usize = result.iter().map(|node| node.to_string().len()).sum();
    let build = nanos(started);
    let started = Instant::now();
    let debug = debug_values(
        node,
        field_type,
        &result,
        segments,
        collected,
        path.len() == 1,
    );
    let post = nanos(started);

    let mut top_hits = Vec::new();
    if node.kind == "top_hits" {
        let mut sources = Vec::new();
        let mut hits = 0;
        for found in &result {
            if let Some(list) = found.pointer("/hits/hits").and_then(Value::as_array) {
                hits += list.len() as u64;
                for hit in list {
                    if let Some(source) = hit.get("_source") {
                        sources.push(hyper::body::Bytes::from(source.to_string()));
                    }
                }
            }
        }
        top_hits.push((node.name.clone(), sources, hits));
    }

    let mut children = Vec::new();
    let mut own_total = own;
    for child in &node.children {
        if *budget == 0 {
            break;
        }
        path.push(child);
        let measured = measure_agg(input, sub, index, path, full.nanos, empty.nanos, budget);
        path.pop();
        own_total += measured.own_total;
        top_hits.extend(measured.top_hits.iter().cloned());
        children.push(measured.profile);
    }

    let time = initialize + setup + collect + post + build;
    let mut out = Map::new();
    out.insert("type".to_owned(), json!(class_name(node, field_type)));
    out.insert("description".to_owned(), json!(node.name));
    out.insert("time_in_nanos".to_owned(), json!(time));
    add_slice_times(&mut out, time);
    out.insert(
        "breakdown".to_owned(),
        agg_breakdown(
            initialize,
            setup,
            collect,
            post,
            build,
            [1, segments.max(1), collected, 1, 1],
        ),
    );
    if !debug.is_empty() {
        out.insert("debug".to_owned(), Value::Object(debug));
    }
    if !children.is_empty() {
        out.insert("children".to_owned(), Value::Array(children));
    }
    AggProfile {
        profile: Value::Object(out),
        own_total,
        top_hits,
    }
}

// ---------------------------------------------------------------------------------------------
// Fetch
// ---------------------------------------------------------------------------------------------

/// The fetch sub-phases that run for a set of options, in the order OpenSearch runs them.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Phase {
    Explain,
    DocValues,
    ScriptFields,
    Source,
    Fields,
    Version,
    SeqNo,
    MatchedQueries,
    Highlight,
    Score,
}

impl Phase {
    const ALL: [Phase; 10] = [
        Phase::Explain,
        Phase::DocValues,
        Phase::ScriptFields,
        Phase::Source,
        Phase::Fields,
        Phase::Version,
        Phase::SeqNo,
        Phase::MatchedQueries,
        Phase::Highlight,
        Phase::Score,
    ];

    const fn name(self) -> &'static str {
        match self {
            Phase::Explain => "ExplainPhase",
            Phase::DocValues => "FetchDocValuesPhase",
            Phase::ScriptFields => "ScriptFieldsPhase",
            Phase::Source => "FetchSourcePhase",
            Phase::Fields => "FetchFieldsPhase",
            Phase::Version => "FetchVersionPhase",
            Phase::SeqNo => "SeqNoPrimaryTermPhase",
            Phase::MatchedQueries => "MatchedQueriesPhase",
            Phase::Highlight => "HighlightPhase",
            Phase::Score => "FetchScorePhase",
        }
    }
}

fn has_name(value: &Value) -> bool {
    match value {
        Value::Object(map) => map.contains_key("_name") || map.values().any(has_name),
        Value::Array(items) => items.iter().any(has_name),
        _ => false,
    }
}

fn request_phases(input: &ProfileInput<'_>, body: &Value) -> Vec<Phase> {
    let request = input.request;
    let parsed = input.parsed;
    let named = ["query", "post_filter", "rescore"]
        .iter()
        .any(|key| body.get(*key).is_some_and(has_name));
    Phase::ALL
        .into_iter()
        .filter(|phase| match phase {
            Phase::Explain => request.explain,
            Phase::DocValues => !request.docvalue_fields.is_empty(),
            Phase::ScriptFields => !request.script_fields.is_empty(),
            Phase::Source => !request.should_omit_source(),
            Phase::Fields => !parsed.fetch_fields.is_empty(),
            Phase::Version => parsed.version,
            Phase::SeqNo => parsed.seq_no_primary_term,
            Phase::MatchedQueries => named,
            Phase::Highlight => parsed.highlight.is_some(),
            Phase::Score => request.track_scores && !request.sort.is_empty(),
        })
        .collect()
}

/// The phases of a nested search (`inner_hits`, `top_hits`) from its options.
fn option_phases(options: &Value) -> Vec<Phase> {
    let on = |key: &str| {
        options
            .get(key)
            .is_some_and(|v| !matches!(v, Value::Bool(false) | Value::Null))
    };
    let non_empty = |key: &str| match options.get(key) {
        Some(Value::Array(items)) => !items.is_empty(),
        Some(Value::Object(map)) => !map.is_empty(),
        Some(Value::Null) | None => false,
        Some(_) => true,
    };
    Phase::ALL
        .into_iter()
        .filter(|phase| match phase {
            Phase::Explain => on("explain"),
            Phase::DocValues => non_empty("docvalue_fields"),
            Phase::ScriptFields => non_empty("script_fields"),
            Phase::Source => options.get("_source") != Some(&Value::Bool(false)),
            Phase::Fields => non_empty("fields"),
            Phase::Version => on("version"),
            Phase::SeqNo => on("seq_no_primary_term"),
            Phase::MatchedQueries => false,
            Phase::Highlight => non_empty("highlight"),
            Phase::Score => false,
        })
        .collect()
}

/// The request with every fetch option off; the hits themselves are still found.
fn stripped(input: &ProfileInput<'_>) -> (ParsedSearch, SearchRequest) {
    let mut request = input.request.clone();
    request.source_filter = SourceFilter::None;
    request.stored_fields = None;
    request.docvalue_fields.clear();
    request.script_fields.clear();
    request.fields.clear();
    request.explain = false;
    request.track_scores = false;
    request.collapse = None;
    request.pit = None;
    let mut parsed = input.parsed.clone();
    parsed.highlight = None;
    parsed.fetch_fields.clear();
    parsed.version = false;
    parsed.seq_no_primary_term = false;
    parsed.collapse = None;
    parsed.aggs = None;
    parsed.suggest = None;
    (parsed, request)
}

fn probe_hits(
    input: &ProfileInput<'_>,
    sub: &SearchScope,
    variant: &(ParsedSearch, SearchRequest),
    named: bool,
) -> u64 {
    let started = Instant::now();
    let _ = (input.run_hits)(sub, &variant.0, &variant.1, named);
    nanos(started)
}

fn with_phase(
    input: &ProfileInput<'_>,
    base: &(ParsedSearch, SearchRequest),
    phase: Phase,
) -> (ParsedSearch, SearchRequest, bool) {
    let (mut parsed, mut request) = (base.0.clone(), base.1.clone());
    let mut named = false;
    match phase {
        Phase::Explain => request.explain = true,
        Phase::DocValues => request
            .docvalue_fields
            .clone_from(&input.request.docvalue_fields),
        Phase::ScriptFields => request
            .script_fields
            .clone_from(&input.request.script_fields),
        Phase::Source => {
            request.source_filter = input.request.source_filter.clone();
            request
                .stored_fields
                .clone_from(&input.request.stored_fields);
        }
        Phase::Fields => parsed.fetch_fields.clone_from(&input.parsed.fetch_fields),
        Phase::Version => parsed.version = true,
        Phase::SeqNo => parsed.seq_no_primary_term = true,
        Phase::MatchedQueries => named = true,
        Phase::Highlight => {
            parsed.highlight.clone_from(&input.parsed.highlight);
            request.keep_full_source = input.request.keep_full_source;
        }
        Phase::Score => request.track_scores = true,
    }
    (parsed, request, named)
}

fn sub_phase(
    name: &str,
    process: u64,
    set_next_reader: u64,
    processed: u64,
    readers: u64,
) -> Value {
    let timers = [
        ("process", process, processed),
        ("set_next_reader", set_next_reader, readers),
    ];
    let time = process + set_next_reader;
    json!({
        "type": name,
        "description": name,
        "time_in_nanos": time,
        "breakdown": breakdown(&timers, false),
    })
}

struct FetchEntry<'a> {
    description: String,
    hits: u64,
    readers: u64,
    stored_fields: u64,
    source: Option<(u64, u64)>,
    visitor: u64,
    processors: u64,
    reader_time: u64,
    phases: Vec<(&'a str, u64, u64)>,
}

fn fetch_entry(entry: &FetchEntry<'_>) -> Value {
    let (load_source, load_source_count) = entry.source.unwrap_or((0, 0));
    let timers = [
        ("build_sub_phase_processors", entry.processors, 1),
        ("create_stored_fields_visitor", entry.visitor, 1),
        ("get_next_reader", entry.reader_time, entry.readers),
        ("load_source", load_source, load_source_count),
        ("load_stored_fields", entry.stored_fields, entry.hits),
    ];
    let children: Vec<Value> = entry
        .phases
        .iter()
        .map(|(name, process, set_next)| {
            sub_phase(name, *process, *set_next, entry.hits, entry.readers)
        })
        .collect();
    let own: u64 = timers.iter().map(|t| t.1).sum();
    let below: u64 = children
        .iter()
        .filter_map(|c| c["time_in_nanos"].as_u64())
        .sum();
    json!({
        "type": entry.description,
        "description": entry.description,
        "time_in_nanos": own + below,
        "breakdown": breakdown(&timers, false),
        "children": children,
    })
}

fn inner_hits_specs(query: &Value, out: &mut Vec<(String, Value)>, depth: usize) {
    if depth > 64 {
        return;
    }
    match query {
        Value::Object(map) => {
            for (key, value) in map {
                if matches!(key.as_str(), "nested" | "has_child" | "has_parent")
                    && let Some(options) = value.get("inner_hits")
                {
                    let default = match key.as_str() {
                        "nested" => value.get("path"),
                        "has_child" => value.get("type"),
                        _ => value.get("parent_type"),
                    }
                    .and_then(Value::as_str)
                    .unwrap_or("");
                    let name = options
                        .get("name")
                        .and_then(Value::as_str)
                        .unwrap_or(default)
                        .to_owned();
                    out.push((name, options.clone()));
                }
                inner_hits_specs(value, out, depth + 1);
            }
        }
        Value::Array(items) => items
            .iter()
            .for_each(|item| inner_hits_specs(item, out, depth + 1)),
        _ => {}
    }
}

fn parse_time(sources: &[hyper::body::Bytes]) -> u64 {
    let started = Instant::now();
    for source in sources {
        let _ = serde_json::from_slice::<Value>(source);
    }
    nanos(started)
}

fn fetch_section(
    input: &ProfileInput<'_>,
    sub: &SearchScope,
    index: &str,
    body: &Value,
    local: &LocalResult,
    agg_runs: &[AggProfile],
) -> Vec<Value> {
    let mut out = Vec::new();
    if local.hits == 0 {
        return out;
    }
    let hits = local.hits as u64;

    let started = Instant::now();
    let mut phases = request_phases(input, body);
    phases.retain(|phase| *phase != Phase::Source);
    if !local.sources.is_empty() {
        phases.push(Phase::Source);
        phases.sort();
    }
    let processors = nanos(started);
    let started = Instant::now();
    let _ = SourceProjector::compile(&input.request.source_filter, input.sec);
    let visitor = nanos(started);
    let started = Instant::now();
    let distinct: BTreeSet<usize> = local.segments.iter().copied().collect();
    let reader_time = nanos(started);
    let readers = (distinct.len() as u64).max(1);

    // Cost of the hits without any fetch option, and of every sub-phase on top of it.
    let base = stripped(input);
    let mut none = (base.0.clone(), base.1.clone());
    none.1.size = 0;
    let without_hits = probe_hits(input, sub, &none, false);
    let with_hits = probe_hits(input, sub, &base, false);

    let mut inner_specs = Vec::new();
    if let Some(query) = body.get("query") {
        inner_hits_specs(query, &mut inner_specs, 0);
    }
    let inner_total: u64 = if inner_specs.is_empty() {
        0
    } else {
        let mut copy = index_result(input.result, index);
        let started = Instant::now();
        let _ = crate::inner_hits::populate_inner_hits(
            input.engine,
            sub,
            &input.request.query,
            &mut copy,
            input.sec,
        );
        nanos(started)
    };
    let stored_fields = with_hits
        .saturating_sub(without_hits)
        .saturating_sub(inner_total)
        .max(1);

    let mut costs = Vec::new();
    for phase in &phases {
        let (parsed, request, named) = with_phase(input, &base, *phase);
        let time = probe_hits(input, sub, &(parsed, request), named);
        costs.push((phase.name(), time.saturating_sub(with_hits).max(1), 1));
    }
    let source = phases
        .contains(&Phase::Source)
        .then(|| (parse_time(&local.sources), local.sources.len() as u64));

    out.push(fetch_entry(&FetchEntry {
        description: "fetch".to_owned(),
        hits,
        readers,
        stored_fields,
        source,
        visitor,
        processors,
        reader_time,
        phases: costs,
    }));

    // Inner hits of the query.
    let inner_hit_total: usize = local.inner_hits.values().sum();
    for (name, options) in &inner_specs {
        let count = local.inner_hits.get(name).copied().unwrap_or(0);
        if count == 0 {
            continue;
        }
        let share = (inner_total as u128 * count as u128 / inner_hit_total.max(1) as u128) as u64;
        let nested = option_phases(options);
        out.push(secondary_entry(
            &format!("fetch_inner_hits[{name}]"),
            count as u64,
            share.max(1),
            &nested,
            &[],
        ));
    }

    // `top_hits` aggregators.
    let mut seen = BTreeSet::new();
    for run in agg_runs {
        for (name, sources, count) in &run.top_hits {
            if *count == 0 || !seen.insert(name.clone()) {
                continue;
            }
            let options = find_top_hits_options(body, name).unwrap_or(Value::Null);
            let nested = option_phases(&options);
            out.push(secondary_entry(
                &format!("fetch_top_hits_aggregation[{name}]"),
                *count,
                parse_time(sources),
                &nested,
                sources,
            ));
        }
    }
    out
}

fn find_top_hits_options(body: &Value, name: &str) -> Option<Value> {
    fn walk(aggs: &Value, name: &str, depth: usize) -> Option<Value> {
        if depth > 64 {
            return None;
        }
        for (key, spec) in aggs.as_object()? {
            if key == name
                && let Some(options) = spec.get("top_hits")
            {
                return Some(options.clone());
            }
            for sub in ["aggs", "aggregations"] {
                if let Some(found) = spec.get(sub).and_then(|s| walk(s, name, depth + 1)) {
                    return Some(found);
                }
            }
        }
        None
    }
    ["aggs", "aggregations"]
        .iter()
        .find_map(|key| body.get(*key).and_then(|aggs| walk(aggs, name, 0)))
}

/// Fetch entry of a nested search: the hits are loaded in one step, so the time of that step is
/// what `load_stored_fields` holds; the other timers are below the clock resolution.
fn secondary_entry(
    description: &str,
    hits: u64,
    time: u64,
    phases: &[Phase],
    sources: &[hyper::body::Bytes],
) -> Value {
    let source_time = if sources.is_empty() {
        1
    } else {
        parse_time(sources)
    };
    let costs: Vec<(&str, u64, u64)> = phases
        .iter()
        .map(|phase| {
            let process = if *phase == Phase::Source {
                source_time
            } else {
                1
            };
            (phase.name(), process, 1)
        })
        .collect();
    let has_source = phases.contains(&Phase::Source);
    fetch_entry(&FetchEntry {
        description: description.to_owned(),
        hits,
        readers: 1,
        stored_fields: time.max(1),
        source: has_source.then_some((source_time, hits)),
        visitor: 1,
        processors: 1,
        reader_time: 1,
        phases: costs,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numeric_ranges_follow_lucene() {
        assert_eq!(
            numeric_range("long", Some(("2", true)), None),
            "[3 TO 9223372036854775807]"
        );
        assert_eq!(
            numeric_range("integer", None, Some(("4", true))),
            "[-2147483648 TO 3]"
        );
    }

    #[test]
    fn weight_and_single_run_timers_have_no_slice_counts() {
        let map = breakdown(&[("create_weight", 1, 1), ("initialize", 2, 1)], true);
        assert!(map.get("avg_create_weight").is_none());
        assert_eq!(map["avg_initialize"], 2);
        assert!(map.get("avg_initialize_count").is_none());
    }

    #[test]
    fn camel_cases_dsl_names() {
        assert_eq!(camel("span_near"), "SpanNear");
        assert_eq!(camel("knn"), "Knn");
    }

    #[test]
    fn match_text_splits_into_lower_case_tokens() {
        assert_eq!(text_tokens("Hello, World-42"), ["hello", "world", "42"]);
    }

    #[test]
    fn breakdown_has_a_count_per_timer_and_slice_variants() {
        let map = breakdown(&[("next_doc", 7, 3)], true);
        assert_eq!(map["next_doc"], 7);
        assert_eq!(map["next_doc_count"], 3);
        assert_eq!(map["max_next_doc"], 7);
        assert_eq!(map["avg_next_doc_count"], 3);
        let plain = breakdown(&[("next_doc", 7, 3)], false);
        assert_eq!(plain.as_object().map(Map::len), Some(2));
    }

    #[test]
    fn aggregators_are_found_by_name_and_pipeline_aggregations_are_left_out() {
        let aggs = json!({
            "b": {"terms": {"field": "k"}, "aggs": {"m": {"max": {"field": "n"}}}},
            "a": {"avg": {"field": "n"}},
            "p": {"sum_bucket": {"buckets_path": "b>_count"}},
        });
        let nodes = parse_agg_nodes(&aggs, 0);
        let names: Vec<&str> = nodes.iter().map(|n| n.name.as_str()).collect();
        assert_eq!(names, ["a", "b"]);
        assert_eq!(nodes[1].children[0].name, "m");
    }

    #[test]
    fn chain_runs_one_aggregator_with_its_ancestors_only() {
        let aggs = json!({"b": {"terms": {"field": "k"}, "aggs": {
            "m": {"max": {"field": "n"}}, "x": {"min": {"field": "n"}}}}});
        let nodes = parse_agg_nodes(&aggs, 0);
        let chain = chain_json(&[&nodes[0], &nodes[0].children[0]]);
        assert_eq!(chain["b"]["aggs"]["m"]["max"]["field"], "n");
        assert!(chain["b"]["aggs"].get("x").is_none());
    }

    #[test]
    fn bucket_and_document_counts_are_read_from_the_result() {
        let result = json!({"h": {"buckets": [
            {"key": 0, "doc_count": 2}, {"key": 5, "doc_count": 0}, {"key": 10, "doc_count": 1}]}});
        let found = instances(&result, &["h"]);
        assert_eq!(bucket_total(&found), 2);
        assert_eq!(doc_total(&found), 3);
    }

    #[test]
    fn inner_hits_are_named_after_their_path_by_default() {
        let query = json!({"bool": {"should": [
            {"nested": {"path": "obj", "query": {"match_all": {}}, "inner_hits": {}}}]}});
        let mut specs = Vec::new();
        inner_hits_specs(&query, &mut specs, 0);
        assert_eq!(specs[0].0, "obj");
    }
}
