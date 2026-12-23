//! Shards that cannot match a range query are reported as skipped.
//! Execution is unchanged; only the `_shards.skipped` count is derived.

use quorix_agg::{AggKind, AggTree};
use quorix_common::SecurityContext;
use quorix_query::Query;
use quorix_search::CountRequest;

use crate::engine::{SearchScope, SingleNodeEngine};

/// Pre-filter runs without the parameter once a search spans more shards than this.
const DEFAULT_PRE_FILTER_SHARD_SIZE: u32 = 128;

/// Whether the query is a range or requires one.
fn has_required_range(query: &Query) -> bool {
    match query {
        Query::Range(_) => true,
        Query::Bool(b) => b.must.iter().chain(&b.filter).any(has_required_range),
        _ => false,
    }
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

/// Skipped shard count of a search over `scope`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn skipped_shards(
    engine: &SingleNodeEngine,
    scope: &SearchScope,
    query: &Query,
    aggs: Option<&AggTree>,
    has_suggest: bool,
    pre_filter_shard_size: Option<u32>,
    total_shards: u32,
    sec: &SecurityContext,
) -> u32 {
    let threshold = pre_filter_shard_size.unwrap_or(DEFAULT_PRE_FILTER_SHARD_SIZE);
    if total_shards <= threshold
        || has_suggest
        || !has_required_range(query)
        || needs_all_shards(aggs)
    {
        return 0;
    }
    let mut skipped = 0u32;
    for (position, name) in scope.indices.iter().enumerate() {
        let one = scope.restrict(&[position]);
        let request = CountRequest::new(query.clone());
        let Ok(counted) = engine.count_scope(&one, &request, sec) else {
            continue;
        };
        if counted.response.count == 0 {
            skipped = skipped.saturating_add(engine.shard_total(std::slice::from_ref(name)));
        }
    }
    // One shard always runs to produce the empty result.
    skipped.min(total_shards.saturating_sub(1))
}
