//! Indices that cannot match a search are skipped before execution, decided from the minimum and
//! maximum of the fields per segment as OpenSearch decides it per shard in
//! `CanMatchPreFilterSearchPhase` and `SearchService.canMatch`.

use std::ops::Bound;

use quorix_agg::{AggKind, AggTree};
use quorix_common::{FieldMapping, FieldType, IndexMapping, QuorixResult, SecurityContext};
use quorix_index::{QsegSegmentReader, SegmentReader};
use quorix_query::{Query, RangeBound, RangeQuery, RangeValue};
use quorix_search::{SortField, SortMissing, SortOrder, SortSpec, SortValue};

use crate::engine::{SearchScope, SingleNodeEngine};

/// Pre-filter runs without the parameter once a search spans more shards than this.
const DEFAULT_PRE_FILTER_SHARD_SIZE: u32 = 128;

/// What a search asks of the pre-filter.
pub(crate) struct CanMatchInput<'a> {
    pub query: &'a Query,
    pub aggs: Option<&'a AggTree>,
    pub has_suggest: bool,
    pub pre_filter_shard_size: Option<u32>,
    pub total_shards: u32,
    /// `dfs_query_then_fetch` always visits every shard.
    pub dfs: bool,
    pub sort: &'a [SortSpec],
    pub search_after: Option<&'a [SortValue]>,
    /// `track_total_hits: false`.
    pub omit_total: bool,
}

/// Result of pre-filtering a search scope.
pub(crate) struct CanMatchPlan {
    /// Positions in the original scope that must be searched (always non-empty when the input
    /// scope is non-empty).
    pub kept: Vec<usize>,
    /// Kept shard-unit positions when the scope has unit groups and at least one unit was skipped.
    pub kept_units: Option<Vec<usize>>,
    /// Number of shards skipped because their index or unit cannot match.
    pub skipped: u32,
}

/// Aggregations that need every shard, such as `global` or `terms` with `min_doc_count: 0`,
/// checked recursively through sub-aggregations.
fn needs_all_shards(aggs: Option<&AggTree>) -> bool {
    let Some(tree) = aggs else {
        return false;
    };
    tree.aggs.values().any(|spec| {
        let self_needs = match &spec.kind {
            AggKind::Global(_) => true,
            AggKind::Terms(terms) => terms.min_doc_count == 0,
            _ => false,
        };
        self_needs || needs_all_shards(Some(&spec.sub_aggs))
    })
}

/// Whether the mapping contains any `nested` field.
fn mapping_has_nested(fields: &std::collections::BTreeMap<String, FieldMapping>) -> bool {
    fields
        .values()
        .any(|f| f.field_type == FieldType::Nested || mapping_has_nested(&f.sub_fields))
}

/// Whether the query contains a `nested` clause.
fn query_has_nested(query: &Query) -> bool {
    match query {
        Query::Nested(_) => true,
        Query::Bool(b) => b
            .must
            .iter()
            .chain(&b.filter)
            .chain(&b.should)
            .chain(&b.must_not)
            .any(query_has_nested),
        Query::ConstantScore(c) => query_has_nested(&c.filter),
        Query::DisMax(d) => d.queries.iter().any(query_has_nested),
        _ => false,
    }
}

/// Whether rules hide documents, fields or values of `index_name` from the user. The statistics
/// cover all documents, so skipping by them would tell something about the hidden ones.
fn hides_something(engine: &SingleNodeEngine, sec: &SecurityContext, index_name: &str) -> bool {
    !crate::field_rules::is_index_rules_free(engine, sec, index_name)
}

/// Whether the request can end early on a query that matches nothing.
fn can_rewrite_to_match_none(input: &CanMatchInput<'_>) -> bool {
    !input.query.is_match_all() && !input.has_suggest && !needs_all_shards(input.aggs)
}

/// Minimum and maximum of one field over the segments of an index.
enum Bounds {
    /// The statistics do not say, or the field is not a whole number or date.
    Unknown,
    /// No document holds a value.
    Empty,
    Span {
        min: i64,
        max: i64,
        /// Every document holds a value.
        complete: bool,
    },
}

/// Segments of one index, with and without the rules of the user.
struct IndexView<'a> {
    segments: Vec<&'a dyn SegmentReader>,
    readers: Vec<&'a QsegSegmentReader>,
    mapping: Option<&'a IndexMapping>,
    sec: &'a SecurityContext,
}

impl IndexView<'_> {
    /// Whether a segment without the field `name` holds no value of it. That is only sure for a
    /// mapped date: derived fields, subfields of a `flat_object` and metadata fields have values
    /// without being a field of the segment.
    fn absent_means_empty(&self, name: &str) -> bool {
        self.mapping
            .and_then(|mapping| mapping.get_field_path(name))
            .is_some_and(|f| matches!(f.field_type, FieldType::Date | FieldType::DateNanos))
    }

    /// `dates_only`: OpenSearch rewrites a range to match nothing from the statistics of date
    /// fields only; a sort reads them of every whole number.
    fn bounds(&self, field: &str, dates_only: bool) -> Bounds {
        let mut span: Option<(i64, i64)> = None;
        let mut complete = true;
        for (segment, reader) in self.segments.iter().zip(&self.readers) {
            let Some(fid) = segment.field_id_by_name(field, self.sec) else {
                if self.absent_means_empty(field) {
                    complete = false;
                    continue;
                }
                return Bounds::Unknown;
            };
            let whole = segment.field_info(fid, self.sec).is_some_and(|info| {
                if dates_only {
                    matches!(info.field_type.as_str(), "date" | "date_nanos")
                } else {
                    is_whole_number_or_date(&info.field_type)
                }
            });
            let Some(plain) = reader.field_id_by_name(field, self.sec) else {
                return Bounds::Unknown;
            };
            let Some(stat) = reader.field_min_max(plain) else {
                return Bounds::Unknown;
            };
            if !whole {
                return Bounds::Unknown;
            }
            complete &=
                stat.doc_count >= u64::from(segment.effective_live_docs(self.sec).max_doc());
            match (stat.min_i64, stat.max_i64) {
                (Some(lo), Some(hi)) => {
                    span = Some(span.map_or((lo, hi), |(a, b)| (a.min(lo), b.max(hi))));
                }
                _ if stat.doc_count == 0 => {}
                _ => return Bounds::Unknown,
            }
        }
        match span {
            Some((min, max)) => Bounds::Span { min, max, complete },
            None if self.segments.is_empty() || self.absent_means_empty(field) => Bounds::Empty,
            None => Bounds::Unknown,
        }
    }

    /// [`Self::disjoint`], and leaves over fields that the index does not map or without values.
    fn rewrites_to_nothing(&self, query: &Query) -> bool {
        let unmapped = |field: &str| {
            !field.starts_with('_')
                && self
                    .mapping
                    .is_some_and(|mapping| mapping.get_field_path(field).is_none())
        };
        match query {
            Query::Term(term) => unmapped(&term.field) || self.disjoint(query),
            Query::Terms(terms) => {
                terms.values.is_empty() || unmapped(&terms.field) || self.disjoint(query)
            }
            Query::Exists(exists) => unmapped(&exists.field) || self.disjoint(query),
            Query::Range(range) => unmapped(&range.field) || self.disjoint(query),
            Query::Ids(ids) => ids.values.is_empty(),
            Query::ConstantScore(constant) => self.rewrites_to_nothing(&constant.filter),
            Query::Bool(b) => {
                b.must
                    .iter()
                    .chain(&b.filter)
                    .any(|clause| self.rewrites_to_nothing(clause))
                    || b.must.is_empty()
                        && b.filter.is_empty()
                        && !b.should.is_empty()
                        && b.should.iter().all(|c| self.rewrites_to_nothing(c))
            }
            _ => self.disjoint(query),
        }
    }

    /// Whether the query matches nothing in this index.
    fn disjoint(&self, query: &Query) -> bool {
        match query {
            Query::MatchNone(_) => true,
            Query::Range(_) => self.leaf_disjoint(query),
            Query::Bool(bool_query) => {
                if bool_query
                    .must
                    .iter()
                    .chain(&bool_query.filter)
                    .any(|clause| self.disjoint(clause))
                {
                    return true;
                }
                bool_query.must.is_empty()
                    && bool_query.filter.is_empty()
                    && bool_query.minimum_should_match.is_none()
                    && !bool_query.should.is_empty()
                    && bool_query.should.iter().all(|clause| self.disjoint(clause))
            }
            Query::ConstantScore(constant) => self.disjoint(&constant.filter),
            Query::DisMax(dis_max) => {
                !dis_max.queries.is_empty() && dis_max.queries.iter().all(|q| self.disjoint(q))
            }
            _ => self.leaf_disjoint(query),
        }
    }

    fn leaf_disjoint(&self, query: &Query) -> bool {
        let is_range = matches!(query, Query::Range(_));
        if !is_range && quorix_query::constant_keyword_leaf_field(query).is_none() {
            return false;
        }
        match quorix_query::lower_leaf_for_pruning(query.clone(), &self.segments, self.sec) {
            Ok(Query::MatchNone(_)) => true,
            Ok(Query::Range(range)) => self.range_disjoint(&range),
            _ => false,
        }
    }

    fn range_disjoint(&self, range: &RangeQuery) -> bool {
        match self.bounds(&range.field, true) {
            Bounds::Unknown => false,
            Bounds::Empty => true,
            Bounds::Span {
                min: lo, max: hi, ..
            } => {
                let (Some(lower), Some(upper)) =
                    (whole_bound(&range.lower), whole_bound(&range.upper))
                else {
                    return false;
                };
                let below = match lower {
                    Bound::Included(v) => hi < v,
                    Bound::Excluded(v) => hi <= v,
                    Bound::Unbounded => false,
                };
                let above = match upper {
                    Bound::Included(v) => lo > v,
                    Bound::Excluded(v) => lo >= v,
                    Bound::Unbounded => false,
                };
                below || above
            }
        }
    }
}

fn is_whole_number_or_date(field_type: &str) -> bool {
    matches!(
        field_type,
        "long" | "integer" | "short" | "byte" | "date" | "date_nanos"
    )
}

/// A range bound as a whole number, `None` when it is anything else.
fn whole_bound(bound: &RangeBound) -> Option<Bound<i64>> {
    let value = |v: &RangeValue| match v {
        RangeValue::Int(n) | RangeValue::DateMillis(n) => Some(*n),
        _ => None,
    };
    match bound {
        RangeBound::Unbounded => Some(Bound::Unbounded),
        RangeBound::Included(v) => value(v).map(Bound::Included),
        RangeBound::Excluded(v) => value(v).map(Bound::Excluded),
    }
}

/// Whether the first value of `search_after` leaves the index no hit to return: OpenSearch skips
/// such a shard when the total is not tracked and no `missing` was asked for. Documents without
/// a value sort last, so every document must hold one.
fn after_cursor_excludes(view: &IndexView<'_>, input: &CanMatchInput<'_>) -> bool {
    let (Some(spec), Some([SortValue::I64(after), ..])) = (input.sort.first(), input.search_after)
    else {
        return false;
    };
    let SortField::Field(name) = &spec.field else {
        return false;
    };
    if !input.omit_total
        || spec.numeric_type.is_some()
        || spec.nested.is_some()
        || !matches!(spec.missing, SortMissing::Last)
    {
        return false;
    }
    match view.bounds(name, false) {
        Bounds::Span {
            min,
            max,
            complete: true,
        } => match spec.order {
            SortOrder::Desc => min > *after,
            SortOrder::Asc => max < *after,
        },
        _ => false,
    }
}

/// Whether OpenSearch would rewrite `query` to match nothing in `index`: ranges of dates outside
/// of the index, fields it does not map, `match_none`. Only asked when the query found nothing.
pub(crate) fn matches_nothing(
    engine: &SingleNodeEngine,
    index: &str,
    query: &Query,
    sec: &SecurityContext,
) -> QuorixResult<bool> {
    // The answer must not tell that hidden documents exist.
    if hides_something(engine, sec, index) {
        return Ok(true);
    }
    let scope = engine.open_targets(std::slice::from_ref(&index.to_owned()))?;
    let state = engine.store.current_state();
    let view = IndexView {
        segments: scope.snapshot.segments.iter().map(|s| s.as_ref()).collect(),
        readers: scope.snapshot.readers.iter().map(|r| r.as_ref()).collect(),
        mapping: state.index_by_name(index).map(|meta| &meta.mapping),
        sec,
    };
    Ok(view.rewrites_to_nothing(query))
}

/// Whether `query` cannot match any document in the already opened `scope` of `index`.
pub(crate) fn matches_nothing_in_scope(
    engine: &SingleNodeEngine,
    index: &str,
    scope: &SearchScope,
    query: &Query,
    sec: &SecurityContext,
) -> QuorixResult<bool> {
    // The answer must not tell that hidden documents exist.
    if hides_something(engine, sec, index) {
        return Ok(true);
    }
    let state = engine.store.current_state();
    let view = IndexView {
        segments: scope.snapshot.segments.iter().map(|s| s.as_ref()).collect(),
        readers: scope.snapshot.readers.iter().map(|r| r.as_ref()).collect(),
        mapping: state.index_by_name(index).map(|meta| &meta.mapping),
        sec,
    };
    Ok(view.rewrites_to_nothing(query))
}

/// Pre-filters `scope` to the indices that may match `input`, returning both the kept positions
/// and the number of skipped shards. At least one index is always kept so the search produces a
/// valid empty result when every index is disjoint.
pub(crate) fn filter_scope(
    engine: &SingleNodeEngine,
    scope: &SearchScope,
    input: &CanMatchInput<'_>,
    sec: &SecurityContext,
) -> CanMatchPlan {
    let all_kept = || CanMatchPlan {
        kept: (0..scope.indices.len()).collect(),
        kept_units: None,
        skipped: 0,
    };
    if scope.indices.is_empty() {
        return all_kept();
    }
    let primary_field_sort = input.sort.first().is_some_and(|spec| {
        matches!(
            spec.field,
            SortField::Field(_) | SortField::Doc | SortField::ShardDoc
        )
    });
    let rewritable = can_rewrite_to_match_none(input);
    if input.dfs
        || input.has_suggest
        || needs_all_shards(input.aggs)
        || !(rewritable || primary_field_sort)
        || !scope.request_derived.is_empty()
        || query_has_nested(input.query)
    {
        return all_kept();
    }
    let state = engine.store.current_state();
    let read_only = scope.indices.iter().any(|name| {
        state
            .index_by_name(name)
            .is_some_and(|meta| crate::indices_ops::check_write_allowed(meta).is_err())
    });
    let threshold = input
        .pre_filter_shard_size
        .unwrap_or(if read_only || primary_field_sort {
            1
        } else {
            DEFAULT_PRE_FILTER_SHARD_SIZE
        });
    if threshold >= input.total_shards {
        return all_kept();
    }
    if scope.has_unit_groups() {
        let group_count = scope.group_count();
        let mut kept_units = Vec::with_capacity(group_count);
        let mut skipped_units = Vec::new();
        for group in 0..group_count {
            let target = scope.group_target(group);
            let index_name = &scope.indices[target];
            if hides_something(engine, sec, index_name) {
                kept_units.push(group);
                continue;
            }
            let mapping = state.index_by_name(index_name).map(|meta| &meta.mapping);
            if mapping.is_some_and(|m| mapping_has_nested(&m.fields)) {
                kept_units.push(group);
                continue;
            }
            let range = scope.group_segment_range(group);
            let view = IndexView {
                segments: scope.snapshot.segments[range.clone()]
                    .iter()
                    .map(|s| s.as_ref())
                    .collect(),
                readers: scope.snapshot.readers[range]
                    .iter()
                    .map(|r| r.as_ref())
                    .collect(),
                mapping,
                sec,
            };
            let cannot_match =
                (rewritable && view.disjoint(input.query)) || after_cursor_excludes(&view, input);
            if cannot_match {
                skipped_units.push(group);
            } else {
                kept_units.push(group);
            }
        }
        if skipped_units.is_empty() {
            return all_kept();
        }
        if kept_units.is_empty()
            && let Some(first) = skipped_units.first().copied()
        {
            kept_units.push(first);
            skipped_units.remove(0);
        }
        let mut kept = Vec::new();
        for &group in &kept_units {
            let target = scope.group_target(group);
            if kept.last().copied() != Some(target) {
                kept.push(target);
            }
        }
        return CanMatchPlan {
            kept,
            kept_units: Some(kept_units),
            skipped: (skipped_units.len() as u32).min(input.total_shards.saturating_sub(1)),
        };
    }
    let mut kept = Vec::with_capacity(scope.indices.len());
    let mut skipped_positions = Vec::new();
    for position in 0..scope.indices.len() {
        let index_name = &scope.indices[position];
        if hides_something(engine, sec, index_name) {
            kept.push(position);
            continue;
        }
        let mapping = state.index_by_name(index_name).map(|meta| &meta.mapping);
        if mapping.is_some_and(|m| mapping_has_nested(&m.fields)) {
            kept.push(position);
            continue;
        }
        let range = scope.segment_range(position);
        let view = IndexView {
            segments: scope.snapshot.segments[range.clone()]
                .iter()
                .map(|s| s.as_ref())
                .collect(),
            readers: scope.snapshot.readers[range]
                .iter()
                .map(|r| r.as_ref())
                .collect(),
            mapping,
            sec,
        };
        let cannot_match =
            (rewritable && view.disjoint(input.query)) || after_cursor_excludes(&view, input);
        if cannot_match {
            skipped_positions.push(position);
        } else {
            kept.push(position);
        }
    }
    // One shard/index always runs to produce the empty result.
    if kept.is_empty()
        && let Some(first) = skipped_positions.first().copied()
    {
        kept.push(first);
        skipped_positions.remove(0);
    }
    let mut skipped = 0u32;
    for position in skipped_positions {
        let one = scope.restrict(&[position]);
        skipped = skipped.saturating_add(engine.shard_total_of(&one.resolved));
    }
    CanMatchPlan {
        kept,
        kept_units: None,
        skipped: skipped.min(input.total_shards.saturating_sub(1)),
    }
}
