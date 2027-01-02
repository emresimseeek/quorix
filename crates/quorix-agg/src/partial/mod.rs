//! Partial results of aggregations, for a search whose documents lie on several nodes.
//!
//! [`execute_partial`] gives what the documents of one node know: buckets by key with their
//! counts, and the states of the metrics, nothing rounded or formatted. [`reduce`] merges such
//! parts in any grouping; the order of the parts only decides ties. [`finalize`] orders and cuts
//! the buckets, fills the empty ones and runs the pipeline aggregations, which gives the result
//! that one node with all documents gives.

mod finish;
mod state;
mod wire;

use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use quorix_common::{CircuitBreakerRegistry, QuorixError, QuorixResult, SecurityContext};
use quorix_index::{ColumnKind, SegmentReader};

use crate::ast::{
    AggKind, AggResult, AggSpec, AggTree, BucketKey, CompositeKeyValue, DateHistogramResult,
    DateRangeResult, FiltersInput, FiltersResult, GeoDistanceResult, HistogramResult,
    IpRangeResult, MetricAggSpec, MetricResult, RangeResult, SingleBucketResult,
    TermsOrderCriterion, TermsOrderDir, TermsOrderKey, TopHitEntry,
};
use crate::match_source::{MatchSource, SegmentMatches};
use crate::pipeline::strip_pipeline_sub_aggs;
use crate::term_filters::{is_mapped, sort_fields};
use crate::traits::{AggContext, AggMemoryTracker, too_many_buckets_error};

pub use finish::finalize;
pub(crate) use state::MetricState;

/// What the documents of one node, or of several after a [`reduce`], know about an aggregation
/// tree.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PartialAggs {
    columns: Columns,
    aggs: Parts,
}

/// The parts of the aggregations of one level, by name.
type Parts = BTreeMap<String, Part>;

/// What the fields of the aggregations are, by the place of the aggregation in the tree.
type Columns = BTreeMap<String, ColumnInfo>;

/// The partial result of one aggregation.
#[derive(Debug, Clone, PartialEq)]
enum Part {
    Metric(MetricState),
    Buckets(Buckets),
}

/// The buckets of one aggregation. Aggregations whose request names the buckets, such as
/// `filters`, have them all in the order of the request and without keys.
#[derive(Debug, Clone, PartialEq)]
struct Buckets {
    /// How many shards gave this aggregation.
    shards: u64,
    /// The most documents a bucket that some shard did not send may have; `None` when that is
    /// not known.
    error: Option<u64>,
    /// Documents in the buckets that the shards did not send.
    other: u64,
    /// What else the kind needs: sorted hashes of the terms that are not rare, the documents in
    /// the foreground and the background of significant terms, or the first and the last time of
    /// an `auto_date_histogram`.
    extra: Vec<u64>,
    list: Vec<Bucket>,
}

#[derive(Debug, Clone, PartialEq)]
struct Bucket {
    key: Key,
    doc_count: u64,
    /// The error bound of this bucket less the one of the aggregation: the shards that sent the
    /// bucket have counted it without an error. A significant term has its count in the
    /// background here.
    aside: i64,
    aggs: Parts,
}

/// The key of a bucket with its type.
#[derive(Debug, Clone, PartialEq)]
enum Key {
    /// The place in the list names the bucket.
    Place,
    Value(BucketKey),
    /// Several values, some of which may be missing.
    Many(Vec<Option<BucketKey>>),
}

/// What a field is, as far as merging and showing its values need it.
#[derive(Debug, Clone, PartialEq)]
struct ColumnInfo {
    kind: Option<ColumnKind>,
    type_name: String,
    date_format: Option<String>,
    /// The parts hold text and numbers under this name.
    mixed: bool,
}

fn kind_rank(kind: ColumnKind) -> u8 {
    match kind {
        ColumnKind::SortedKeyword => 0,
        ColumnKind::Boolean => 1,
        ColumnKind::DateMillis => 2,
        ColumnKind::NumericI64 => 3,
        ColumnKind::NumericU64 => 4,
        ColumnKind::NumericF64 => 5,
    }
}

impl ColumnInfo {
    fn merge(&mut self, other: Self) {
        self.mixed |= other.mixed;
        let own_date = self.kind == Some(ColumnKind::DateMillis);
        let their_date = other.kind == Some(ColumnKind::DateMillis);
        match (self.kind, other.kind) {
            (None, Some(_)) => {
                self.kind = other.kind;
                self.type_name = other.type_name;
            }
            (Some(own), Some(theirs)) if own != theirs => {
                let text = ColumnKind::SortedKeyword;
                self.mixed |= (own == text) != (theirs == text);
                // Total precedence order keeps the merged column independent of reply order.
                if kind_rank(theirs) > kind_rank(own) {
                    self.kind = Some(theirs);
                    self.type_name = other.type_name;
                }
            }
            (Some(_), Some(_)) if other.type_name < self.type_name => {
                self.type_name = other.type_name;
            }
            _ => {}
        }
        self.date_format = match (
            (own_date, self.date_format.take()),
            (their_date, other.date_format),
        ) {
            ((true, Some(a)), (false, _)) => Some(a),
            ((false, _), (true, Some(b))) => Some(b),
            ((_, Some(a)), (_, Some(b))) => Some(if b < a { b } else { a }),
            ((_, a), (_, b)) => a.or(b),
        };
    }
}

/// Collects the states behind the results of a run that gives a [`PartialAggs`].
#[derive(Default)]
pub(crate) struct PartialRun {
    columns: OnceLock<Columns>,
    states: Mutex<Vec<Option<MetricState>>>,
}

/// Marks the entry beside a result that tells where its state is. A name of an aggregation
/// cannot hold this character.
const STATE_MARK: char = ']';

impl PartialRun {
    /// Notes what the fields of `tree` are. The root of the tree comes first and tells it for
    /// all levels.
    pub(crate) fn note_columns(
        &self,
        tree: &AggTree,
        segments: &[Arc<dyn SegmentReader>],
        sec: &SecurityContext,
    ) -> QuorixResult<()> {
        if self.columns.get().is_none() {
            crate::key_format::check_formats(tree, segments, sec)?;
            let mut columns = Columns::new();
            collect_columns(tree, "", segments, sec, &mut columns);
            // Only the root gets here, before any other level runs.
            let _ = self.columns.set(columns);
        }
        Ok(())
    }

    /// Keeps the state behind the result `name` of a level.
    pub(crate) fn keep(
        &self,
        name: &str,
        state: MetricState,
        level: &mut BTreeMap<String, AggResult>,
    ) -> QuorixResult<()> {
        let mut states = self.states.lock().unwrap_or_else(PoisonError::into_inner);
        let value = states.len() as u64;
        states.push(Some(state));
        level.insert(
            format!("{STATE_MARK}{name}"),
            AggResult::Metric(MetricResult::ValueCount { value }),
        );
        Ok(())
    }
}

/// The place of value source `slot` of the aggregation at `path`.
fn column_name(path: &str, slot: u32) -> String {
    format!("{path}#{slot}")
}

/// Notes that a shard maps a field of a sort, or that one does not.
fn sort_name(path: &str, at: usize, mapped: bool) -> String {
    let what = if mapped { "sort" } else { "unmapped" };
    format!("{path}#{what}{at}")
}

fn child_path(path: &str, name: &str) -> String {
    if path.is_empty() {
        name.to_owned()
    } else {
        format!("{path}>{name}")
    }
}

/// How many value sources an aggregation may have.
fn slot_count(kind: &AggKind) -> u32 {
    match kind {
        AggKind::MultiTerms(s) => u32::try_from(s.terms.len()).unwrap_or(u32::MAX),
        AggKind::Composite(s) => u32::try_from(s.sources.len()).unwrap_or(u32::MAX),
        AggKind::Metric(MetricAggSpec::WeightedAvg(_)) => 2,
        _ => 1,
    }
}

fn collect_columns(
    tree: &AggTree,
    path: &str,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    out: &mut Columns,
) {
    for (name, spec) in tree.iter() {
        let path = child_path(path, name);
        for slot in 0..slot_count(&spec.kind) {
            let Some(field) = crate::value_source::slot_field(&spec.kind, slot) else {
                continue;
            };
            let found = segments.iter().filter_map(|segment| {
                let fid = segment.field_id_by_name(&field, sec)?;
                Some(ColumnInfo {
                    kind: segment.agg_doc_values(fid, sec).map(|dv| dv.column_kind()),
                    type_name: segment
                        .field_info(fid, sec)
                        .map_or_else(String::new, |info| info.field_type.clone()),
                    date_format: segment.date_format(fid, sec),
                    mixed: false,
                })
            });
            if let Some(info) = found.reduce(|mut all, next| {
                all.merge(next);
                all
            }) {
                out.insert(column_name(&path, slot), info);
            }
        }
        if !segments.is_empty() {
            for (at, sort) in sort_fields(&spec.kind).enumerate() {
                let mapped = sort.mapped || is_mapped(&sort.field, segments);
                let info = ColumnInfo {
                    kind: None,
                    type_name: String::new(),
                    date_format: None,
                    mixed: false,
                };
                out.insert(sort_name(&path, at, mapped), info);
            }
        }
        collect_columns(&spec.sub_aggs, &path, segments, sec, out);
    }
}

fn damaged(what: &str) -> QuorixError {
    QuorixError::Internal {
        reason: format!("a partial aggregation result is damaged: {what}"),
        caused_by: None,
    }
}

/// Whether every aggregation of `tree` can be merged from partial results; the error says which
/// one cannot.
pub fn supports_partial(tree: &AggTree) -> Result<(), String> {
    for (name, spec) in tree.iter() {
        if !is_supported(spec) {
            return Err(format!(
                "aggregation [{name}] cannot be merged from the partial results of several nodes"
            ));
        }
        supports_partial(&spec.sub_aggs)?;
    }
    Ok(())
}

/// Value scripts of a request become columns of the data node (`value_source`), so their buckets
/// carry sub-aggregations like those of a field. Only a script in the specification of `terms` or
/// `histogram` itself, which no request sets, runs in an executor without sub-aggregations.
fn is_supported(spec: &AggSpec) -> bool {
    match &spec.kind {
        // Its pipelines run on a level of their own.
        AggKind::Metric(MetricAggSpec::VariableWidthHistogram(_)) => spec
            .sub_aggs
            .iter()
            .all(|(_, sub)| !matches!(sub.kind, AggKind::Pipeline(_))),
        AggKind::Terms(s) => s.script.is_none() || spec.sub_aggs.is_empty(),
        AggKind::Histogram(s) => s.script.is_none() || spec.sub_aggs.is_empty(),
        _ => true,
    }
}

/// Number of buckets of an aggregation whose request names them all.
fn fixed_places(kind: &AggKind) -> Option<usize> {
    match kind {
        AggKind::Filter(_)
        | AggKind::Missing(_)
        | AggKind::Global(_)
        | AggKind::Sampler(_)
        | AggKind::DiversifiedSampler(_)
        | AggKind::Nested(_)
        | AggKind::ReverseNested(_)
        | AggKind::Children(_)
        | AggKind::Parent(_) => Some(1),
        AggKind::Filters(s) => Some(
            usize::from(s.other_bucket)
                + match &s.filters {
                    FiltersInput::Keyed(filters) => filters.len(),
                    FiltersInput::Anonymous(filters) => filters.len(),
                },
        ),
        AggKind::Range(s) => Some(s.ranges.len()),
        AggKind::DateRange(s) => Some(s.ranges.len()),
        AggKind::IpRange(s) => Some(s.ranges.len()),
        AggKind::GeoDistance(s) => Some(s.ranges.len()),
        _ => None,
    }
}

/// How many documents a shard must have of a term to send it.
fn shard_min_doc_count(min_doc_count: u64, shard_min_doc_count: Option<u64>) -> u64 {
    if min_doc_count == 0 {
        return 0;
    }
    shard_min_doc_count.unwrap_or(0).clamp(1, min_doc_count)
}

fn orders_by_key(order: &[TermsOrderCriterion]) -> bool {
    order
        .first()
        .is_some_and(|first| first.key == TermsOrderKey::Key)
}

/// How many buckets a shard sends when the request does not say it.
pub(crate) fn default_shard_size(size: usize) -> usize {
    size.saturating_mul(3) / 2 + 10
}

/// How many cells of a grid a shard sends; a negative `shard_size` is no limit.
fn shard_cells(size: usize, shard_size: Option<i64>) -> usize {
    shard_size
        .map_or_else(
            || default_shard_size(size),
            |n| usize::try_from(n).unwrap_or(usize::MAX),
        )
        .max(size)
}

/// The request as one shard answers it: what only all documents together can decide is left out.
fn shard_tree(tree: &AggTree) -> AggTree {
    let mut out = AggTree::new();
    for (name, spec) in tree.iter() {
        let mut spec = AggSpec {
            sub_aggs: shard_tree(&spec.sub_aggs),
            ..spec.clone()
        };
        match &mut spec.kind {
            AggKind::Filters(s) => {
                if let FiltersInput::Keyed(named) = &mut s.filters {
                    s.filters =
                        FiltersInput::Anonymous(std::mem::take(named).into_values().collect());
                }
            }
            AggKind::Terms(s) => {
                // Ordered by key, the best terms of a shard are among the best of all.
                if s.shard_size.is_some() || !orders_by_key(&s.order) {
                    s.size = s.effective_shard_size();
                }
                s.shard_size = Some(s.size);
                s.min_doc_count = shard_min_doc_count(s.min_doc_count, s.shard_min_doc_count);
                s.shard_min_doc_count = None;
            }
            AggKind::Histogram(s) => {
                s.min_doc_count = 1;
                s.extended_bounds = None;
                s.keyed = false;
                s.order = Vec::new();
            }
            AggKind::DateHistogram(s) => {
                s.min_doc_count = 1;
                s.extended_bounds = None;
                s.keyed = false;
                s.order = Vec::new();
            }
            AggKind::Range(s) => s.keyed = false,
            AggKind::DateRange(s) => s.keyed = false,
            AggKind::IpRange(s) => s.keyed = false,
            AggKind::GeoDistance(s) => s.keyed = false,
            AggKind::MultiTerms(s) => {
                if !orders_by_key(&s.order) {
                    s.size = s
                        .shard_size
                        .unwrap_or_else(|| default_shard_size(s.size))
                        .max(s.size);
                } else {
                    s.size = s.effective_shard_size();
                }
                s.shard_size = Some(s.size);
                s.min_doc_count = shard_min_doc_count(s.min_doc_count, s.shard_min_doc_count);
                s.shard_min_doc_count = Some(s.min_doc_count);
            }
            AggKind::SignificantTerms(s) => {
                s.size = significant_shard_size(s.size, s.shard_size);
                s.shard_size = Some(s.size);
                s.min_doc_count = s.shard_min_doc_count.unwrap_or(0).max(1);
            }
            AggKind::SignificantText(s) => {
                s.size = significant_shard_size(s.size, s.shard_size);
                s.shard_size = Some(s.size);
                s.min_doc_count = s.shard_min_doc_count.unwrap_or(0).max(1);
            }
            AggKind::GeohashGrid(s) => s.size = shard_cells(s.size, s.shard_size),
            AggKind::GeotileGrid(s) => s.size = shard_cells(s.size, s.shard_size),
            AggKind::GeohexGrid(s) => s.size = shard_cells(s.size, s.shard_size),
            AggKind::Metric(MetricAggSpec::TopHits(s)) => {
                s.size = s.size.saturating_add(s.from);
                s.from = 0;
            }
            _ => {}
        }
        out.insert(name.clone(), spec);
    }
    out
}

/// What the documents of `segments` know about `tree`. The arguments are those of
/// [`execute_aggs_per_index`](crate::execute_aggs_per_index); every index is one shard. Only
/// documents and fields that `sec` lets the caller see take part.
#[allow(clippy::too_many_arguments)]
pub fn execute_partial<S>(
    tree: &AggTree,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    breaker: Option<&CircuitBreakerRegistry>,
    cancel: Option<&quorix_common::CancellationToken>,
    owners: &[usize],
    index_names: &[String],
    matches: Option<&MatchSource>,
    score_for_doc: S,
) -> QuorixResult<PartialAggs>
where
    S: Fn(usize, u32) -> f32 + Sync,
{
    execute_partial_with_analyzers(
        tree,
        segments,
        sec,
        breaker,
        cancel,
        None,
        owners,
        index_names,
        matches,
        score_for_doc,
    )
}

/// [`execute_partial`] using an index analyzer registry for query-bearing aggregations.
#[allow(clippy::too_many_arguments)]
pub fn execute_partial_with_analyzers<S>(
    tree: &AggTree,
    segments: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    breaker: Option<&CircuitBreakerRegistry>,
    cancel: Option<&quorix_common::CancellationToken>,
    analyzers: Option<&quorix_query::AnalyzerRegistry>,
    owners: &[usize],
    index_names: &[String],
    matches: Option<&MatchSource>,
    score_for_doc: S,
) -> QuorixResult<PartialAggs>
where
    S: Fn(usize, u32) -> f32 + Sync,
{
    supports_partial(tree).map_err(|reason| QuorixError::UnsupportedOperation { reason })?;
    let shard = shard_tree(&strip_pipeline_sub_aggs(tree));
    let mut indices: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for segment in 0..segments.len() {
        let owner = owners.get(segment).copied().unwrap_or(0);
        indices.entry(owner).or_default().push(segment);
    }
    let mut parts = Vec::with_capacity(indices.len());
    for (owner, members) in indices {
        let own: Vec<Arc<dyn SegmentReader>> = members
            .iter()
            .map(|&at| Arc::clone(&segments[at]))
            .collect();
        let source = MatchSource::new(
            members
                .iter()
                .map(|&at| match matches {
                    None => SegmentMatches::all(),
                    Some(all) => all
                        .segment(at)
                        .cloned()
                        .unwrap_or_else(SegmentMatches::none),
                })
                .collect(),
        );
        let scores = |segment: usize, doc: u32| score_for_doc(members[segment], doc);
        let names: Vec<String> = index_names.get(owner).cloned().into_iter().collect();
        let run = PartialRun::default();
        let mut ctx = AggContext::new(breaker)
            .with_scores(&scores)
            .with_partial(&run);
        if let Some(cancel) = cancel {
            ctx = ctx.with_cancel(cancel);
        }
        if let Some(analyzers) = analyzers {
            ctx = ctx.with_analyzers(analyzers);
        }
        if !names.is_empty() {
            ctx = ctx.with_index_names(&names);
        }
        let mut results = crate::executor::execute_aggs_inner(
            &shard,
            &own,
            sec,
            ctx,
            Some(&source),
            source.fill_fn(),
        )?;
        let mut states = run
            .states
            .into_inner()
            .unwrap_or_else(PoisonError::into_inner);
        parts.push(PartialAggs {
            columns: run.columns.into_inner().unwrap_or_default(),
            aggs: into_parts(&shard, &mut results, &mut states)?,
        });
    }
    reduce(parts, tree, breaker)
}

/// Turns the results of a shard into its parts, with the states instead of the shown values.
fn into_parts(
    tree: &AggTree,
    results: &mut BTreeMap<String, AggResult>,
    states: &mut [Option<MetricState>],
) -> QuorixResult<Parts> {
    let mut out = Parts::new();
    for (name, spec) in tree.iter() {
        let state = match results.get(&format!("{STATE_MARK}{name}")) {
            Some(AggResult::Metric(MetricResult::ValueCount { value })) => usize::try_from(*value)
                .ok()
                .and_then(|at| states.get_mut(at))
                .and_then(Option::take),
            _ => None,
        };
        let Some(result) = results.remove(name) else {
            continue;
        };
        let part = match (state, result) {
            (Some(state), AggResult::Metric(_) | AggResult::ScriptedMetric(_)) => {
                Part::Metric(state)
            }
            (Some(MetricState::Hashes(extra)), result) => {
                Part::Buckets(into_buckets(spec, result, extra, states)?)
            }
            (None, result) => Part::Buckets(into_buckets(spec, result, Vec::new(), states)?),
            (Some(_), _) => return Err(damaged("a bucket aggregation has the state of a metric")),
        };
        out.insert(name.clone(), part);
    }
    Ok(out)
}

fn into_buckets(
    spec: &AggSpec,
    result: AggResult,
    mut extra: Vec<u64>,
    states: &mut [Option<MetricState>],
) -> QuorixResult<Buckets> {
    let mut list = Vec::new();
    let mut other = 0;
    let mut background = Vec::new();
    let mut add = |key: Key, doc_count: u64, mut aggs: BTreeMap<String, AggResult>| {
        list.push(Bucket {
            key,
            doc_count,
            aside: 0,
            aggs: into_parts(&spec.sub_aggs, &mut aggs, states)?,
        });
        Ok::<_, QuorixError>(())
    };
    match result {
        AggResult::Filter(b)
        | AggResult::Missing(b)
        | AggResult::Global(b)
        | AggResult::Sampler(b)
        | AggResult::DiversifiedSampler(b)
        | AggResult::Nested(b)
        | AggResult::ReverseNested(b)
        | AggResult::Children(b)
        | AggResult::Parent(b) => {
            let SingleBucketResult {
                doc_count,
                sub_aggs,
            } = *b;
            add(Key::Place, doc_count, sub_aggs)?;
        }
        AggResult::Filters(FiltersResult::Anonymous { buckets }) => {
            for b in buckets {
                add(Key::Place, b.doc_count, b.sub_aggs)?;
            }
        }
        AggResult::Terms(result) => {
            other = result.sum_other_doc_count;
            for b in result.buckets {
                add(Key::Value(b.key), b.doc_count, b.sub_aggs)?;
            }
        }
        AggResult::Histogram(HistogramResult::Unkeyed { buckets }) => {
            for b in buckets {
                add(Key::Value(BucketKey::Float(b.key)), b.doc_count, b.sub_aggs)?;
            }
        }
        AggResult::DateHistogram(DateHistogramResult::Unkeyed { buckets }) => {
            for b in buckets {
                add(
                    Key::Value(BucketKey::Integer(b.key)),
                    b.doc_count,
                    b.sub_aggs,
                )?;
            }
        }
        AggResult::Range(RangeResult::Unkeyed { buckets }) => {
            for b in buckets {
                add(Key::Place, b.doc_count, b.sub_aggs)?;
            }
        }
        AggResult::DateRange(DateRangeResult::Unkeyed { buckets }) => {
            for b in buckets {
                add(Key::Place, b.doc_count, b.sub_aggs)?;
            }
        }
        AggResult::IpRange(IpRangeResult::Unkeyed { buckets }) => {
            for b in buckets {
                add(Key::Place, b.doc_count, b.sub_aggs)?;
            }
        }
        AggResult::GeoDistance(GeoDistanceResult::Unkeyed { buckets }) => {
            for b in buckets {
                add(Key::Place, b.doc_count, b.sub_aggs)?;
            }
        }
        AggResult::MultiTerms(result) => {
            other = result.sum_other_doc_count;
            for b in result.buckets {
                let key = Key::Many(b.key.into_iter().map(Some).collect());
                add(key, b.doc_count, b.sub_aggs)?;
            }
        }
        AggResult::RareTerms(result) => {
            extra.sort_unstable();
            for b in result.buckets {
                add(Key::Value(b.key), b.doc_count, b.sub_aggs)?;
            }
        }
        AggResult::SignificantTerms(result) | AggResult::SignificantText(result) => {
            extra = vec![result.doc_count.unwrap_or(0), result.bg_count.unwrap_or(0)];
            for b in result.buckets {
                background.push(count_as_signed(b.bg_count));
                add(Key::Value(b.key), b.doc_count, b.sub_aggs)?;
            }
        }
        AggResult::AdjacencyMatrix(result) => {
            for b in result.buckets {
                add(Key::Value(b.key), b.doc_count, b.sub_aggs)?;
            }
        }
        AggResult::Composite(result) => {
            let AggKind::Composite(composite) = &spec.kind else {
                return Err(damaged("a result belongs to another aggregation"));
            };
            for mut b in result.buckets {
                let key = composite
                    .sources
                    .iter()
                    .map(|source| b.key.remove(&source.name).and_then(composite_key))
                    .collect();
                add(Key::Many(key), b.doc_count, b.sub_aggs)?;
            }
        }
        AggResult::GeohashGrid(result)
        | AggResult::GeotileGrid(result)
        | AggResult::GeohexGrid(result) => {
            for b in result.buckets {
                add(
                    Key::Value(BucketKey::String(b.key)),
                    b.doc_count,
                    b.sub_aggs,
                )?;
            }
        }
        AggResult::AutoDateHistogram(result) => {
            for b in result.buckets {
                add(
                    Key::Value(BucketKey::Integer(b.key)),
                    b.doc_count,
                    b.sub_aggs,
                )?;
            }
        }
        AggResult::Metric(MetricResult::VariableWidthHistogram(result)) => {
            for b in result.buckets {
                let key = [b.key, b.min, b.max].map(|v| Some(BucketKey::Float(v)));
                add(Key::Many(key.to_vec()), b.doc_count, b.sub_aggs)?;
            }
        }
        _ => {
            return Err(QuorixError::UnsupportedOperation {
                reason: "an aggregation has no partial result".to_owned(),
            });
        }
    }
    let error = match &spec.kind {
        AggKind::Terms(s) => terms_error(&list, s.size, &s.order),
        AggKind::MultiTerms(s) => terms_error(&list, s.size, &s.order),
        _ => Some(0),
    };
    for bucket in &mut list {
        bucket.aside = -count_as_signed(error.unwrap_or(0));
    }
    for (bucket, count) in list.iter_mut().zip(background) {
        bucket.aside = count;
    }
    Ok(Buckets {
        shards: 1,
        error,
        other,
        extra,
        list,
    })
}

fn composite_key(value: CompositeKeyValue) -> Option<BucketKey> {
    Some(match value {
        CompositeKeyValue::String(v) => BucketKey::String(v),
        CompositeKeyValue::Bool(v) => BucketKey::Bool(v),
        CompositeKeyValue::Integer(v) => BucketKey::Integer(v),
        CompositeKeyValue::Unsigned(v) => BucketKey::Unsigned(v),
        CompositeKeyValue::Float(v) => BucketKey::Float(v),
        CompositeKeyValue::Null => return None,
    })
}

/// Stands for a term that is not rare: the terms themselves would take too much room.
/// Equal numbers have the same hash whatever type the column of their index has.
pub(crate) fn term_hash(key: &BucketKey) -> u64 {
    let whole = match key {
        BucketKey::Unsigned(v) => i64::try_from(*v).ok(),
        // Above 2^53 a double no longer stands for one whole number.
        BucketKey::Float(v) if v.fract() == 0.0 && v.abs() <= 9_007_199_254_740_992.0 => {
            Some(*v as i64)
        }
        _ => None,
    };
    let key = whole.map_or_else(|| key.clone(), BucketKey::Integer);
    crate::cardinality::hash64(&wire::key_bytes(&Key::Value(key)))
}

fn significant_shard_size(size: usize, shard_size: Option<usize>) -> usize {
    shard_size
        .unwrap_or_else(|| crate::advanced_buckets::default_significant_shard_size(size))
        .max(size)
}

fn count_as_signed(count: u64) -> i64 {
    i64::try_from(count).unwrap_or(i64::MAX)
}

/// The most documents a term may have that a shard did not send: none when it sent all terms or
/// the first ones by key, those of its last term when it sent the most frequent ones, and any
/// number (`None`) in other orders.
fn terms_error(list: &[Bucket], shard_size: usize, order: &[TermsOrderCriterion]) -> Option<u64> {
    if list.len() < shard_size || orders_by_key(order) {
        return Some(0);
    }
    let by_count = order
        .first()
        .is_none_or(|first| first.key == TermsOrderKey::Count && first.dir == TermsOrderDir::Desc);
    by_count.then(|| list.iter().map(|b| b.doc_count).min().unwrap_or(0))
}

/// Merges partial results of the same request. Parts may be merged in any grouping; of equal
/// buckets and hits those of an earlier part come first.
pub fn reduce(
    parts: Vec<PartialAggs>,
    tree: &AggTree,
    breaker: Option<&CircuitBreakerRegistry>,
) -> QuorixResult<PartialAggs> {
    reduce_in_order(parts, tree, breaker, &[])
}

/// Like [`reduce`]; of equal hits those of an earlier index in `indices` come first, whichever
/// part they are in. Hits of indices that are not listed come last.
pub fn reduce_in_order(
    parts: Vec<PartialAggs>,
    tree: &AggTree,
    breaker: Option<&CircuitBreakerRegistry>,
    indices: &[String],
) -> QuorixResult<PartialAggs> {
    let mut tracker = AggMemoryTracker::new(breaker);
    let mut columns = Columns::new();
    let mut levels = Vec::with_capacity(parts.len());
    for part in parts {
        tracker.reserve(level_bytes(&part.aggs))?;
        for (name, info) in part.columns {
            match columns.get_mut(&name) {
                Some(own) => own.merge(info),
                None => {
                    columns.insert(name, info);
                }
            }
        }
        levels.push(part.aggs);
    }
    let merge = Merge {
        columns: &columns,
        max_buckets: AggContext::new(breaker).max_buckets(),
        places: indices
            .iter()
            .enumerate()
            .map(|(at, name)| (name.as_str(), at))
            .collect(),
    };
    let aggs = merge.level(tree, "", levels)?;
    Ok(PartialAggs { columns, aggs })
}

impl PartialAggs {
    /// Calls `visit` with every hit of the `top_hits` of `tree`, and with the place of its
    /// aggregation: the names from the root on, such as `by_tag>best`.
    pub fn visit_top_hits(&self, tree: &AggTree, visit: &mut dyn FnMut(&str, &TopHitEntry)) {
        fn level(
            parts: &Parts,
            tree: &AggTree,
            path: &str,
            visit: &mut dyn FnMut(&str, &TopHitEntry),
        ) {
            for (name, part) in parts {
                let Some(spec) = tree.get(name) else {
                    continue;
                };
                let path = child_path(path, name);
                match part {
                    Part::Metric(MetricState::Rows { rows, .. })
                        if matches!(spec.kind, AggKind::Metric(MetricAggSpec::TopHits(_))) =>
                    {
                        rows.iter().for_each(|row| visit(&path, &row.hit));
                    }
                    Part::Metric(_) => {}
                    Part::Buckets(buckets) => {
                        for bucket in &buckets.list {
                            level(&bucket.aggs, &spec.sub_aggs, &path, visit);
                        }
                    }
                }
            }
        }
        level(&self.aggs, tree, "", visit);
    }
}

/// Rough size of the parts of a level in memory.
fn level_bytes(level: &Parts) -> u64 {
    level
        .values()
        .map(|part| {
            let inner = match part {
                Part::Metric(state) => state.estimated_bytes(),
                Part::Buckets(buckets) => buckets
                    .list
                    .iter()
                    .map(|b| {
                        let text = |key: &BucketKey| match key {
                            BucketKey::String(text) => text.len(),
                            _ => 0,
                        };
                        let key = match &b.key {
                            Key::Place => 0,
                            Key::Value(key) => text(key),
                            Key::Many(keys) => keys
                                .iter()
                                .map(|key| 32 + key.as_ref().map_or(0, text))
                                .sum(),
                        };
                        (core::mem::size_of::<Bucket>() + key) as u64 + level_bytes(&b.aggs)
                    })
                    .fold(buckets.extra.len() as u64 * 8, u64::saturating_add),
            };
            inner.saturating_add(core::mem::size_of::<Part>() as u64)
        })
        .fold(0, u64::saturating_add)
}

struct Merge<'a> {
    columns: &'a Columns,
    max_buckets: u64,
    /// The place of every index in the request.
    places: HashMap<&'a str, usize>,
}

/// A bucket on its way: its number of documents, its `aside` and its levels to merge.
type Gathered = (Key, u64, i64, Vec<Parts>);

impl Merge<'_> {
    fn level(&self, tree: &AggTree, path: &str, levels: Vec<Parts>) -> QuorixResult<Parts> {
        let mut by_name: BTreeMap<String, Vec<Part>> = BTreeMap::new();
        for level in levels {
            for (name, part) in level {
                by_name.entry(name).or_default().push(part);
            }
        }
        by_name
            .into_iter()
            .map(|(name, parts)| {
                let spec = tree
                    .get(&name)
                    .ok_or_else(|| damaged("it has an aggregation that nobody asked for"))?;
                let part = self.agg(&name, spec, &child_path(path, &name), parts)?;
                Ok((name, part))
            })
            .collect()
    }

    fn agg(&self, name: &str, spec: &AggSpec, path: &str, parts: Vec<Part>) -> QuorixResult<Part> {
        if holds_a_state(&spec.kind) {
            let states = parts
                .into_iter()
                .map(|part| match part {
                    Part::Metric(state) => Ok(state),
                    Part::Buckets(_) => Err(damaged("a metric has buckets")),
                })
                .collect::<QuorixResult<Vec<_>>>()?;
            return MetricState::merge(&spec.kind, states, &self.places).map(Part::Metric);
        }
        let parts = parts
            .into_iter()
            .map(|part| match part {
                Part::Buckets(buckets) => Ok(buckets),
                Part::Metric(_) => Err(damaged("a bucket aggregation has the state of a metric")),
            })
            .collect::<QuorixResult<Vec<_>>>()?;
        let mut out = Buckets {
            shards: 0,
            error: Some(0),
            other: 0,
            extra: merged_extra(&spec.kind, &parts)?,
            list: Vec::new(),
        };
        let time_unit = match (&spec.kind, out.extra.as_slice()) {
            (AggKind::AutoDateHistogram(auto), &[lo, hi]) => {
                let zone = crate::histogram::resolve_time_zone(auto.time_zone.as_deref())?;
                let unit = crate::histogram::auto_unit(auto, lo as i64, hi as i64, &zone)?;
                Some((unit, zone))
            }
            _ => None,
        };
        let places = fixed_places(&spec.kind);
        let column = self.columns.get(&column_name(path, 0));
        if matches!(spec.kind, AggKind::Terms(_)) && column.is_some_and(|info| info.mixed) {
            return Err(two_types(name));
        }
        let kind = column.and_then(|info| info.kind);
        let mut gathered: Vec<Gathered> = Vec::new();
        let mut known: HashMap<Vec<u8>, usize> = HashMap::new();
        for part in parts {
            out.shards = out.shards.saturating_add(part.shards);
            out.other = out.other.saturating_add(part.other);
            out.error = out
                .error
                .zip(part.error)
                .map(|(own, theirs)| own.saturating_add(theirs));
            if places.is_some_and(|n| n != part.list.len()) {
                return Err(damaged("it has another number of buckets than the request"));
            }
            for (at, mut bucket) in part.list.into_iter().enumerate() {
                let slot = if places.is_some() {
                    bucket.key = Key::Place;
                    at
                } else {
                    unify_key(spec, kind, &mut bucket.key);
                    if let (Some((unit, zone)), Key::Value(BucketKey::Integer(key))) =
                        (&time_unit, &mut bucket.key)
                    {
                        *key = crate::histogram::auto_floor(*unit, *key, zone)?;
                    }
                    *known
                        .entry(wire::key_bytes(&bucket.key))
                        .or_insert(gathered.len())
                };
                match gathered.get_mut(slot) {
                    Some((_, doc_count, aside, levels)) => {
                        *doc_count = doc_count.saturating_add(bucket.doc_count);
                        *aside = aside.saturating_add(bucket.aside);
                        levels.push(bucket.aggs);
                    }
                    None => gathered.push((
                        bucket.key,
                        bucket.doc_count,
                        bucket.aside,
                        vec![bucket.aggs],
                    )),
                }
            }
        }
        if let AggKind::RareTerms(rare) = &spec.kind {
            let mut frequent = Vec::new();
            // An index without the field has hashed the `missing` value as the request wrote it.
            if let (Some(missing), Some(kind)) = (&rare.missing, kind)
                && let written = missing.to_bucket_key()
                && let Some(unified) = crate::terms::key_of_kind(&written, kind, Some(missing))
                && out.extra.binary_search(&term_hash(&written)).is_ok()
            {
                out.extra.push(term_hash(&unified));
                out.extra.sort_unstable();
                out.extra.dedup();
            }
            gathered.retain(|(key, doc_count, ..)| {
                let Key::Value(key) = key else {
                    return true;
                };
                let hash = term_hash(key);
                if out.extra.binary_search(&hash).is_ok() {
                    return false;
                }
                if *doc_count > rare.max_doc_count {
                    frequent.push(hash);
                    return false;
                }
                true
            });
            out.extra.append(&mut frequent);
            out.extra.sort_unstable();
        }
        // The other aggregations may still drop buckets at the end.
        if matches!(
            spec.kind,
            AggKind::Histogram(_)
                | AggKind::DateHistogram(_)
                | AggKind::AutoDateHistogram(_)
                | AggKind::AdjacencyMatrix(_)
                | AggKind::RareTerms(_)
        ) && gathered.len() as u64 > self.max_buckets
        {
            return Err(too_many_buckets_error(
                self.max_buckets,
                gathered.len() as u64,
            ));
        }
        out.list = gathered
            .into_iter()
            .map(|(key, doc_count, aside, levels)| {
                Ok(Bucket {
                    key,
                    doc_count,
                    aside,
                    aggs: self.level(&spec.sub_aggs, path, levels)?,
                })
            })
            .collect::<QuorixResult<_>>()?;
        Ok(Part::Buckets(out))
    }
}

/// Whether the part of the aggregation is a state and not a list of buckets.
fn holds_a_state(kind: &AggKind) -> bool {
    match kind {
        AggKind::Metric(metric) => !matches!(metric, MetricAggSpec::VariableWidthHistogram(_)),
        AggKind::ScriptedMetric(_) => true,
        _ => false,
    }
}

/// Merges the `extra` of the parts of an aggregation.
fn merged_extra(kind: &AggKind, parts: &[Buckets]) -> QuorixResult<Vec<u64>> {
    let wrong = || damaged("the numbers beside the buckets do not fit the aggregation");
    match kind {
        AggKind::RareTerms(_) => {
            let mut hashes: Vec<u64> = parts.iter().flat_map(|p| &p.extra).copied().collect();
            hashes.sort_unstable();
            hashes.dedup();
            Ok(hashes)
        }
        AggKind::SignificantTerms(_) | AggKind::SignificantText(_) => {
            let (mut foreground, mut background) = (0_u64, 0_u64);
            for part in parts {
                let &[own_foreground, own_background] = part.extra.as_slice() else {
                    return Err(wrong());
                };
                foreground = foreground.saturating_add(own_foreground);
                background = background.saturating_add(own_background);
            }
            Ok(vec![foreground, background])
        }
        AggKind::AutoDateHistogram(_) => {
            let mut times: Option<(i64, i64)> = None;
            for part in parts {
                match part.extra.as_slice() {
                    [] if part.list.is_empty() => {}
                    &[lo, hi] => {
                        let (lo, hi) = (lo as i64, hi as i64);
                        times = Some(times.map_or((lo, hi), |(a, b)| (a.min(lo), b.max(hi))));
                    }
                    _ => return Err(wrong()),
                }
            }
            Ok(times.map_or_else(Vec::new, |(lo, hi)| vec![lo as u64, hi as u64]))
        }
        _ => Ok(Vec::new()),
    }
}

fn two_types(name: &str) -> QuorixError {
    QuorixError::AggregationExecution {
        reason: format!(
            "Merging/Reducing the aggregations failed when computing the aggregation [{name}] because the field you gave in the aggregation query existed as two different types in two different indices"
        ),
    }
}

/// Gives a key the type that the merged column has. A node whose indices do not have the field,
/// or have it with a narrower type, sends keys of another type.
fn unify_key(spec: &AggSpec, kind: Option<ColumnKind>, key: &mut Key) {
    let missing = match &spec.kind {
        AggKind::Terms(terms) => terms.missing.as_ref(),
        AggKind::RareTerms(rare) => rare.missing.as_ref(),
        AggKind::SignificantTerms(_) => None,
        _ => return,
    };
    let (Key::Value(value), Some(kind)) = (key, kind) else {
        return;
    };
    if let Some(unified) = crate::terms::key_of_kind(value, kind, missing) {
        *value = unified;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Indices may map a number as `long`, `unsigned_long` or `double`.
    #[test]
    fn equal_numbers_have_one_hash_in_every_type() {
        let whole = term_hash(&BucketKey::Integer(7));
        assert_eq!(term_hash(&BucketKey::Unsigned(7)), whole);
        assert_eq!(term_hash(&BucketKey::Float(7.0)), whole);
        assert_ne!(term_hash(&BucketKey::Float(7.5)), whole);
        assert_ne!(term_hash(&BucketKey::Unsigned(u64::MAX)), whole);
        assert_eq!(
            term_hash(&BucketKey::Float(-0.0)),
            term_hash(&BucketKey::Integer(0))
        );
    }

    #[test]
    fn supports_partial_allows_the_scripts_of_requests() {
        let allowed = crate::parser::parse_aggs(
            r#"{
                "a": {"avg": {"script": {"source": "doc['x'].value * 2"}}},
                "s": {"sum": {"script": {"source": "doc['x'].value"}}},
                "mn": {"min": {"script": {"source": "doc['x'].value"}}},
                "mx": {"max": {"script": {"source": "doc['x'].value"}}},
                "vc": {"value_count": {"script": {"source": "doc['x'].value"}}},
                "st": {"stats": {"script": {"source": "doc['x'].value"}}},
                "c": {"cardinality": {"script": {"source": "doc['x'].value"}}},
                "t": {"terms": {"script": {"source": "doc['k'].value"}}},
                "h": {"histogram": {"script": {"source": "doc['x'].value"}, "interval": 10}},
                "ts": {"terms": {"script": {"source": "doc['k'].value"}}, "aggs": {"s": {"sum": {"field": "y"}}}},
                "hs": {"histogram": {"script": {"source": "doc['x'].value"}, "interval": 10}, "aggs": {"s": {"sum": {"field": "y"}}}}
            }"#,
        )
        .expect("parse allowed");
        assert_eq!(supports_partial(&allowed), Ok(()));
    }

    #[test]
    fn scripted_metric_states_merge_in_either_order() {
        let tree = crate::parser::parse_aggs(
            r#"{
                "a": {"avg": {"script": {"source": "doc['x'].value"}}},
                "s": {"sum": {"script": {"source": "doc['x'].value"}}},
                "mn": {"min": {"script": {"source": "doc['x'].value"}}},
                "mx": {"max": {"script": {"source": "doc['x'].value"}}},
                "vc": {"value_count": {"script": {"source": "doc['x'].value"}}},
                "st": {"stats": {"script": {"source": "doc['x'].value"}}},
                "c": {"cardinality": {"script": {"source": "doc['x'].value"}}}
            }"#,
        )
        .expect("parse");
        let places = HashMap::new();
        let cases = [
            (
                "a",
                MetricState::Numbers {
                    count: 2,
                    values: vec![10.0, 0.0],
                },
                MetricState::Numbers {
                    count: 3,
                    values: vec![20.0, 0.0],
                },
            ),
            (
                "s",
                MetricState::Numbers {
                    count: 0,
                    values: vec![10.0, 0.0],
                },
                MetricState::Numbers {
                    count: 0,
                    values: vec![20.0, 0.0],
                },
            ),
            (
                "mn",
                MetricState::Numbers {
                    count: 2,
                    values: vec![3.0],
                },
                MetricState::Numbers {
                    count: 1,
                    values: vec![1.0],
                },
            ),
            (
                "mx",
                MetricState::Numbers {
                    count: 2,
                    values: vec![7.0],
                },
                MetricState::Numbers {
                    count: 1,
                    values: vec![9.0],
                },
            ),
            (
                "vc",
                MetricState::Numbers {
                    count: 2,
                    values: Vec::new(),
                },
                MetricState::Numbers {
                    count: 3,
                    values: Vec::new(),
                },
            ),
            (
                "st",
                MetricState::Numbers {
                    count: 2,
                    values: vec![10.0, 0.0, 3.0, 7.0],
                },
                MetricState::Numbers {
                    count: 1,
                    values: vec![9.0, 0.0, 9.0, 9.0],
                },
            ),
        ];
        for (name, s1, s2) in cases {
            let spec = tree.aggs.get(name).expect("spec");
            let AggKind::Metric(metric) = &spec.kind else {
                panic!("expected metric");
            };
            let mut tracker = AggMemoryTracker::new(None);
            let ab = MetricState::merge(&spec.kind, vec![s1.clone(), s2.clone()], &places)
                .expect("merge ab")
                .finish(metric, None, &mut tracker)
                .expect("finish ab");
            let ba = MetricState::merge(&spec.kind, vec![s2, s1], &places)
                .expect("merge ba")
                .finish(metric, None, &mut tracker)
                .expect("finish ba");
            assert_eq!(ab, ba, "{name}");
        }

        let mut h1 = crate::cardinality::HllPlusPlus::new(3000);
        h1.insert_bytes(b"a");
        h1.insert_bytes(b"b");
        let mut h2 = crate::cardinality::HllPlusPlus::new(3000);
        h2.insert_bytes(b"b");
        h2.insert_bytes(b"c");
        let c_spec = tree.aggs.get("c").expect("c spec");
        let AggKind::Metric(c_metric) = &c_spec.kind else {
            panic!("expected metric");
        };
        let mut tracker = AggMemoryTracker::new(None);
        let c_ab = MetricState::merge(
            &c_spec.kind,
            vec![h1.clone().into_state(), h2.clone().into_state()],
            &places,
        )
        .expect("merge c ab")
        .finish(c_metric, None, &mut tracker)
        .expect("finish c ab");
        let c_ba = MetricState::merge(
            &c_spec.kind,
            vec![h2.into_state(), h1.into_state()],
            &places,
        )
        .expect("merge c ba")
        .finish(c_metric, None, &mut tracker)
        .expect("finish c ba");
        assert_eq!(c_ab, c_ba);
        assert_eq!(c_ab, MetricResult::Cardinality { value: 3 });
    }

    #[test]
    fn column_info_merge_does_not_depend_on_reply_order() {
        let info = |kind, type_name: &str, date_format: Option<&str>| ColumnInfo {
            kind: Some(kind),
            type_name: type_name.to_owned(),
            date_format: date_format.map(str::to_owned),
            mixed: false,
        };
        let pairs = [
            (
                info(ColumnKind::NumericI64, "long", None),
                info(ColumnKind::NumericU64, "unsigned_long", None),
            ),
            (
                info(ColumnKind::NumericI64, "long", None),
                info(ColumnKind::NumericF64, "double", None),
            ),
            (
                info(ColumnKind::NumericI64, "long", None),
                info(ColumnKind::DateMillis, "date", Some("yyyy/MM/dd")),
            ),
            (
                info(ColumnKind::SortedKeyword, "keyword", None),
                info(ColumnKind::NumericI64, "long", None),
            ),
            (
                info(ColumnKind::DateMillis, "date", Some("yyyy-MM-dd")),
                info(ColumnKind::DateMillis, "date", Some("epoch_millis")),
            ),
        ];
        for (a, b) in pairs {
            let mut ab = a.clone();
            ab.merge(b.clone());
            let mut ba = b;
            ba.merge(a);
            assert_eq!(ab, ba);
        }
    }
}
