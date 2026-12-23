//! Indices that cannot match a search are reported as skipped, decided from the minimum and
//! maximum of the fields per segment as OpenSearch decides it per shard before the query phase.
//! Execution is unchanged; only the `_shards.skipped` count is derived.

use std::ops::Bound;

use quorix_agg::{AggKind, AggTree};
use quorix_common::SecurityContext;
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

/// Aggregations that need every shard, such as a top-level `global` or `terms` with
/// `min_doc_count` 0.
fn needs_all_shards(aggs: Option<&AggTree>) -> bool {
    aggs.is_some_and(|tree| {
        tree.aggs.values().any(|spec| match &spec.kind {
            AggKind::Global(_) => true,
            AggKind::Terms(terms) => terms.min_doc_count == 0,
            _ => false,
        })
    })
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
    Span(i64, i64),
}

/// Segments of one index, with and without the rules of the user.
struct IndexView<'a> {
    segments: Vec<&'a dyn SegmentReader>,
    readers: Vec<&'a QsegSegmentReader>,
    sec: &'a SecurityContext,
}

impl IndexView<'_> {
    /// `dates_only`: OpenSearch rewrites a range to match nothing from the statistics of date
    /// fields only; a sort reads them of every whole number.
    fn bounds(&self, field: &str, dates_only: bool) -> Bounds {
        let mut span: Option<(i64, i64)> = None;
        for (segment, reader) in self.segments.iter().zip(&self.readers) {
            let Some(fid) = segment.field_id_by_name(field, self.sec) else {
                continue;
            };
            let whole = segment
                .field_info(fid, self.sec)
                .is_some_and(|info| {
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
            match (stat.min_i64, stat.max_i64) {
                (Some(lo), Some(hi)) => {
                    span = Some(span.map_or((lo, hi), |(a, b)| (a.min(lo), b.max(hi))));
                }
                _ if stat.doc_count == 0 => {}
                _ => return Bounds::Unknown,
            }
        }
        span.map_or(Bounds::Empty, |(lo, hi)| Bounds::Span(lo, hi))
    }

    /// Whether the query matches nothing in this index.
    fn disjoint(&self, query: &Query) -> bool {
        match query {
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
            Bounds::Span(lo, hi) => {
                let (Some(lower), Some(upper)) = (whole_bound(&range.lower), whole_bound(&range.upper))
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
/// such a shard when the total is not tracked and no `missing` was asked for.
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
        Bounds::Span(lo, hi) => match spec.order {
            SortOrder::Desc => lo > *after,
            SortOrder::Asc => hi < *after,
        },
        _ => false,
    }
}

/// Skipped shard count of a search over `scope`.
pub(crate) fn skipped_shards(
    engine: &SingleNodeEngine,
    scope: &SearchScope,
    input: &CanMatchInput<'_>,
    sec: &SecurityContext,
) -> u32 {
    let primary_field_sort = input.sort.first().is_some_and(|spec| {
        matches!(
            spec.field,
            SortField::Field(_) | SortField::Doc | SortField::ShardDoc
        )
    });
    let rewritable = can_rewrite_to_match_none(input);
    if input.dfs || !(rewritable || primary_field_sort) || !scope.request_derived.is_empty() {
        return 0;
    }
    let read_only = {
        let state = engine.store.current_state();
        scope.indices.iter().any(|name| {
            state
                .index_by_name(name)
                .is_some_and(|meta| crate::indices_ops::check_write_allowed(meta).is_err())
        })
    };
    let threshold = input.pre_filter_shard_size.unwrap_or(
        if read_only || primary_field_sort {
            1
        } else {
            DEFAULT_PRE_FILTER_SHARD_SIZE
        },
    );
    if threshold >= input.total_shards {
        return 0;
    }
    let mut skipped = 0u32;
    for position in 0..scope.indices.len() {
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
            sec,
        };
        let cannot_match = (rewritable && view.disjoint(input.query))
            || after_cursor_excludes(&view, input);
        if cannot_match {
            let one = scope.restrict(&[position]);
            skipped = skipped.saturating_add(engine.shard_total_of(&one.resolved));
        }
    }
    // One shard always runs to produce the empty result.
    skipped.min(input.total_shards.saturating_sub(1))
}
