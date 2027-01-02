//! Streaming K-Way Merge terms, date_histogram, HLL++, TDigest/HDR, SIMD metric aggregations,
//! and pipeline aggregations.

#![deny(unsafe_code)]

pub mod advanced_buckets;
pub mod ast;
mod batch_agg;
mod bucket_order;
pub mod cardinality;
pub mod composite;
pub mod date_formats;
pub mod decimal_format;
pub mod executor;
pub(crate) mod field_names;
mod fixed_local;
pub mod geo_buckets;
pub mod geo_matrix;
pub mod histogram;
pub mod joining;
pub(crate) mod key_format;
mod key_order;
pub mod match_source;
pub mod metrics;
pub(crate) mod parallel;
pub mod parser;
pub mod partial;
mod path_errors;
pub mod percentiles;
pub mod pipeline;
mod pipeline_validation;
pub mod range_agg;
mod range_values;
pub mod scripted;
mod sig_order;
pub mod star_tree;
mod tdigest;
mod term_filters;
pub mod terms;
pub mod top_hits;
pub mod traits;
pub(crate) mod value_source;
mod vwh;
pub mod wrapper_buckets;

pub use advanced_buckets::{
    compute_significance_score, execute_adjacency_matrix_agg, execute_multi_terms_agg,
    execute_rare_terms_agg, execute_significant_terms_agg, execute_significant_text_agg,
    execute_significant_text_agg_async,
};
pub use ast::{
    AdjacencyMatrixResult, AdjacencyMatrixSpec, AggKind, AggResult, AggSpec, AggTree, AsString,
    AutoDateHistogramResult, AutoDateHistogramSpec, Bounds, BucketKey, BucketSortSpec,
    CalendarInterval, CardinalitySpec, CompositeBucket, CompositeDateHistogramSourceSpec,
    CompositeGeotileGridSourceSpec, CompositeHistogramSourceSpec, CompositeKeyValue,
    CompositeMissingOrder, CompositeResult, CompositeSource, CompositeSourceOrder,
    CompositeSourceSpec, CompositeSpec, CompositeTermsSourceSpec, CumulativeSumSpec,
    DEFAULT_ADJACENCY_MATRIX_SEPARATOR, DEFAULT_AUTO_DATE_HISTOGRAM_BUCKETS,
    DEFAULT_CARDINALITY_PRECISION_THRESHOLD, DEFAULT_COMPOSITE_SIZE, DEFAULT_DENSE_BUCKET_LIMIT,
    DEFAULT_DIVERSIFIED_MAX_DOCS_PER_VALUE, DEFAULT_EXTENDED_STATS_BUCKET_SIGMA,
    DEFAULT_EXTENDED_STATS_SIGMA, DEFAULT_FILTERS_OTHER_BUCKET_KEY, DEFAULT_GEO_GRID_SIZE,
    DEFAULT_GEOHASH_GRID_PRECISION, DEFAULT_GEOHEX_GRID_PRECISION, DEFAULT_GEOTILE_GRID_PRECISION,
    DEFAULT_HDR_SIGNIFICANT_DIGITS, DEFAULT_MAD_COMPRESSION, DEFAULT_MOVING_FN_ALPHA,
    DEFAULT_MOVING_FN_BETA, DEFAULT_PERCENTILES, DEFAULT_RARE_TERMS_MAX_DOC_COUNT,
    DEFAULT_RARE_TERMS_PRECISION, DEFAULT_SAMPLER_SHARD_SIZE, DEFAULT_SERIAL_DIFF_LAG,
    DEFAULT_SIGNIFICANT_TERMS_MIN_DOC_COUNT, DEFAULT_TDIGEST_COMPRESSION,
    DEFAULT_TERMS_MIN_DOC_COUNT, DEFAULT_TERMS_SIZE, DEFAULT_TOP_HITS_SIZE,
    DEFAULT_TOP_METRICS_SIZE, DEFAULT_VARIABLE_WIDTH_HISTOGRAM_BUCKETS, DateBound,
    DateHistogramBucket, DateHistogramResult, DateHistogramSpec, DateRangeBucket, DateRangeEntry,
    DateRangeResult, DateRangeSpec, DerivativeSpec, DerivativeUnit, DiversifiedSamplerSpec,
    ExtendedStatsBucketSpec, ExtendedStatsResult, ExtendedStatsSpec, FieldMetricSpec, FilterSpec,
    FiltersInput, FiltersResult, FiltersSpec, FixedInterval, FixedIntervalUnit, GapPolicy,
    GeoBoundsBox, GeoBoundsResult, GeoBoundsSpec, GeoCentroidResult, GeoCentroidSpec,
    GeoDistanceBucket, GeoDistanceRangeEntry, GeoDistanceResult, GeoDistanceSpec, GeoGridBounds,
    GeoGridBucket, GeoGridResult, GeoPointValue, GeohashGridSpec, GeohexGridSpec, GeotileGridSpec,
    GlobalSpec, HistogramBucket, HistogramResult, HistogramSpec, IpRangeBucket, IpRangeEntry,
    IpRangeResult, IpRangeSpec, MAX_ADJACENCY_MATRIX_FILTERS, MAX_CARDINALITY_PRECISION_THRESHOLD,
    MAX_HDR_SIGNIFICANT_DIGITS, MAX_RARE_TERMS_MAX_DOC_COUNT, MIN_CARDINALITY_PRECISION_THRESHOLD,
    MIN_HDR_SIGNIFICANT_DIGITS, MatrixStatsFieldResult, MatrixStatsMode, MatrixStatsResult,
    MatrixStatsSpec, MedianAbsoluteDeviationSpec, MetricAggSpec, MetricResult, MissingSpec,
    MovingFnBuiltin, MovingFnSpec, MultiTermField, MultiTermsBucket, MultiTermsResult,
    MultiTermsSpec, NumericRangeEntry, PercentileBucket, PercentileMethod, PercentileRanksSpec,
    PercentilesBucketSpec, PercentilesResult, PercentilesSpec, PipelineAggSpec, PipelineResult,
    RangeBucket, RangeResult, RangeSpec, RareTermsResult, RareTermsSpec, RawJsonSource,
    ReverseNestedSpec, SamplerSpec, ScriptedMetricResult, SerialDiffSpec, SiblingPipelineSpec,
    SignificanceHeuristic, SignificantTermsBucket, SignificantTermsResult, SignificantTermsSpec,
    SignificantTextSpec, SingleBucketResult, StdDeviationBounds, TermsAggSpec, TermsBucket,
    TermsCollectMode, TermsFilter, TermsMissing, TermsOrderCriterion, TermsOrderDir, TermsOrderKey,
    TermsResult, TopHitEntry, TopHitsHitsBlock, TopHitsResult, TopHitsSourceSpec, TopHitsSpec,
    TopHitsTotal, TopMetricEntry, TopMetricsField, TopMetricsResult, TopMetricsSpec,
    TopSortMissing, TopSortOrder, TopSortSpec, TopValue, UNBOUNDED_ERROR,
    VariableWidthHistogramBucket, VariableWidthHistogramResult, VariableWidthHistogramSpec,
    WeightedAvgSpec, WeightedAvgTerm, format_optional_value, format_percentile_key,
};
pub use cardinality::{
    CardinalityAccumulator, HLL_MAX_PRECISION, HLL_MIN_PRECISION, HllPlusPlus, hash64,
    precision_for_threshold,
};
pub use composite::execute_composite_agg;
pub use date_formats::{check_date_formats, value_formats};
pub use executor::{
    execute_aggs, execute_aggs_async, execute_aggs_per_index,
    execute_aggs_per_index_with_analyzers, execute_aggs_reference,
    execute_aggs_reference_with_masks, execute_aggs_with_masks, execute_aggs_with_masks_and_scores,
    execute_aggs_with_masks_async, execute_aggs_with_matches, execute_aggs_with_matches_and_scores,
    execute_aggs_with_matches_and_scores_and_analyzers, execute_aggs_without_documents,
    format_aggregations_json, format_aggregations_json_with_meta, needs_index_names,
};
pub use field_names::AGGREGATION_TYPES;
pub use geo_buckets::{
    encode_geohash, encode_geohex, encode_geotile, execute_geo_distance_agg,
    execute_geohash_grid_agg, execute_geohex_grid_agg, execute_geotile_grid_agg,
};
pub use geo_matrix::{GeoBoundsAccumulator, GeoCentroidAccumulator, MatrixStatsAccumulator};
pub use histogram::{
    dense_bucket_timestamps_i64, execute_auto_date_histogram_agg, execute_date_histogram_agg,
    execute_histogram_agg, floor_calendar_ms, format_epoch_millis, next_calendar_ms,
    parse_date_bound_ms, parse_date_bound_ms_with_format, parse_date_math_ms,
    parse_date_math_ms_with_format, parse_offset_ms, resolve_time_zone,
};
pub use joining::{
    execute_children_agg, execute_nested_agg, execute_parent_agg, execute_reverse_nested_agg,
};
pub use key_order::{write_aggregations_in_order, write_in_order_of};
pub use match_source::{MatchCursor, MatchSource, SegmentMatches, WindowMatch};
pub use metrics::{
    AnyMetricAccumulator, AvgAccumulator, ExtendedStatsAccumulator, MaxAccumulator, MinAccumulator,
    StatsAccumulator, SumAccumulator, ValueCountAccumulator, WeightedAvgAccumulator, WelfordState,
    default_simd_arch, simd_min_max_f64, simd_min_max_f64_with_arch, simd_sum_f64,
    simd_sum_f64_with_arch, simd_sum_min_max_f64, simd_sum_min_max_f64_with_arch,
    simd_weighted_sum_f64, simd_weighted_sum_f64_with_arch,
};
pub use parser::{MAX_AGG_DEPTH, parse_aggs, parse_aggs_bytes};
pub use partial::{
    PartialAggs, execute_partial, execute_partial_with_analyzers, finalize, reduce,
    reduce_in_order, supports_partial,
};
pub use percentiles::{
    Centroid, HdrHistogram, PercentileRanksAccumulator, PercentileSketch, PercentilesAccumulator,
    TDigest, hdr_sub_bucket_bits,
};
pub use pipeline::{
    BucketsPath, BucketsPathSegment, execute_pipelines, has_non_pipeline_aggs, parse_buckets_path,
    resolve_and_execute_pipelines, strip_pipeline_sub_aggs,
};
pub use range_agg::{execute_date_range_agg, execute_ip_range_agg, execute_range_agg};
pub use scripted::{
    BucketScriptSpec, BucketSelectorSpec, ScriptedMetricSpec, eval_bucket_script_value,
    eval_bucket_selector_keep, eval_moving_fn_custom_script, execute_script_histogram_agg,
    execute_script_metric_agg, execute_script_terms_agg, execute_scripted_metric_agg,
};
pub use star_tree::{
    StarTreeExecutionStats, calendar_to_star_tree_granularity, execute_aggs_with_star_tree_stats,
};
pub use terms::{
    SortedTermStream, StreamingKWayMergeStats, execute_terms_agg, should_use_breadth_first,
    streaming_kway_merge_streams,
};
pub use top_hits::{ROUTING_COLUMN, TopHitsCollector, TopMetricsCollector, filter_source_json};
pub use traits::{
    AggContext, AggMemoryTracker, DeclaredFields, MetricAccumulator, ScoreSource,
    SegmentAggregator, ShardReduce, TOO_MANY_BUCKETS_MARKER, too_many_buckets_error,
};
pub use wrapper_buckets::{
    execute_diversified_sampler_agg, execute_filter_agg, execute_filters_agg, execute_global_agg,
    execute_missing_agg, execute_sampler_agg,
};

/// Canonical crate identifier for diagnostics and workspace checks.
pub const CRATE_NAME: &str = "quorix-agg";

/// Direct internal DAG dependencies enforced by `cargo xtask check-dag`.
pub const UPSTREAM_CRATES: &[&str] = &[
    quorix_common::CRATE_NAME,
    quorix_index::CRATE_NAME,
    quorix_query::CRATE_NAME,
    quorix_painless::CRATE_NAME,
];

#[cfg(test)]
mod tests {
    use super::CRATE_NAME;

    #[test]
    fn crate_name_matches_package() {
        assert_eq!(CRATE_NAME, "quorix-agg");
    }
}
