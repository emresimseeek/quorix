//! Query DSL AST, CBO planner, 1024-doc L1d BatchScorer, BMW, and Lucene 10 BM25.

#![deny(unsafe_code)]

pub mod automaton;
pub mod batch;
pub mod bm25;
pub mod bmw;
pub mod cbo;
mod count_mask;
pub mod derived;
pub mod dsl;
pub mod exec;
pub mod explain_parts;
pub mod expression_lang;
pub mod float_lit;
pub mod function_score;
pub mod geo;
pub mod graph_match;
pub mod highlight;
pub mod hybrid;
mod interval_source;
pub mod intervals;
pub mod join_scope;
pub mod joining;
pub mod knn_rewrite;
pub mod mapping_boost;
pub mod max_score;
pub mod moment;
pub mod multi_field;
mod multi_term;
pub mod neural;
pub mod neural_sparse;
pub mod parallel;
pub mod phrase;
mod phrase_positions;
pub mod query_string;
pub mod request_script;
pub mod scaled;
mod score_fold;
pub mod scorer;
mod script_direct;
pub mod script_exec;
mod slice;
pub mod sltr;
pub mod source_hydrate;
pub mod source_mutate;
pub mod span;
pub mod specialized;
pub mod suggest_tokens;
pub mod term_statistics;
pub mod terms_lookup;
mod text_normalize;
pub mod top_k;
mod typed_lower;
mod unsigned_lit;
pub use typed_lower::{
    constant_keyword_answer, constant_keyword_leaf_field, lower_leaf_for_pruning,
    reject_unfit_values,
};

pub use dsl::parser::QUERY_NAMES;
pub use quorix_analysis::AnalyzerRegistry;
pub use suggest_tokens::{
    ShingleShape, SuggestToken, analyze_suggest_tokens, analyzer_shingle_shape,
};

pub use automaton::{
    DEFAULT_FUZZY_AUTO_HIGH, DEFAULT_FUZZY_AUTO_LOW, DEFAULT_FUZZY_MAX_EXPANSIONS,
    DEFAULT_MAX_DETERMINIZED_STATES, Dfa, DfaState, EditBand, Fuzziness, FuzzyExpandedTerm,
    RegexpFlags, RewriteMode, bounded_edit_distance, compile_regexp, compile_wildcard,
    expand_fuzzy_terms, extract_wildcard_pattern_trigrams, fuzzy_term_boost,
};
pub use batch::{
    ActiveDocIds, Bm25NormLut, HOT_WORKING_SET_BYTES, HOT_WORKING_SET_MAX_BYTES, MICRO_BATCH_DOCS,
    MICRO_BATCH_WORDS, MicroBatchBuffers, MicroBatchScratch, NORM_LUT_LEN, ScoreBuffer,
    SelectionMask, default_simd_arch,
};
pub use bm25::{
    Bm25Params, Bm25Scorer, FieldSimilarity, NormStagingBuf, OMITTED_NORM_BYTE, STAGING_LANES,
    ShardFieldStats, TermBm25Stats, TfStagingBuf, compute_avgdl, compute_idf, score_oracle_f64,
    score_oracle_lucene10_f32,
};
pub use bmw::{
    BMW_MAX_TERMS, BmwDisjunctionScorer, BmwStats, TermBlockMaxIterator, execute_bmw_disjunction,
    execute_bmw_disjunction_cancellable,
};
pub use cbo::{
    EmptyCostStats, QueryCostStats, StaticQueryCostStats, estimate_cost, optimize_query,
};
pub use derived::{
    DerivedFieldEvaluator, build_prefilter_query, coerce_emitted_value,
    derived_param_to_script_param, derived_spec_to_script_spec, emitted_value_to_sort_f64,
    emitted_value_to_sort_string, emitted_values_match_query, query_target_field,
};
pub use dsl::{
    BoolQuery, BoostMode, BoostingQuery, CombinedFieldsQuery, CommonMinimumShouldMatch,
    CommonTermsQuery, ConstantScoreQuery, DEFAULT_MAX_EXPANSIONS, DecayFunction, DecayKind,
    DisMaxQuery, DistanceFeatureQuery, DistanceOrigin, ExistsQuery, FieldValueFactorFunction,
    FieldValueFactorModifier, FunctionScoreQuery, FuzzyOptions, FuzzyQuery, HYBRID_MAX_QUERIES,
    HYBRID_MIN_QUERIES, HasChildQuery, HasParentQuery, HybridQuery, IdsQuery, InnerHitsSpec,
    IntervalAllOfRule, IntervalAnyOfRule, IntervalFilter, IntervalFuzzyRule, IntervalMatchRule,
    IntervalPrefixRule, IntervalRegexpRule, IntervalRule, IntervalWildcardRule, IntervalsQuery,
    KnnExplainMeta, KnnMethodParameters, KnnQuery, KnnResolvedQuery, MAX_QUERY_DEPTH,
    MatchAllQuery, MatchBoolPrefixQuery, MatchNoneQuery, MatchOperator, MatchPhrasePrefixQuery,
    MatchPhraseQuery, MatchQuery, MinimumShouldMatch, MltDocRef, MoreLikeThisLike,
    MoreLikeThisQuery, MsmClause, MsmSimple, MultiMatchQuery, MultiMatchType, MultiValueMode,
    NestedQuery, NestedScoreMode, NeuralQuery, NeuralSparseMethodParams, NeuralSparseQuery,
    ParentIdQuery, PinnedDocRef, PinnedQuery, PrefixQuery, Query, QueryStringQuery,
    RandomScoreFunction, RangeBound, RangeQuery, RangeRelation, RangeValue, RankFeatureFunction,
    RankFeatureQuery, RankFeaturesQuery, RegexpQuery, ResolvedJoin, ScoreFunction,
    ScoreFunctionKind, ScoreMode, ScriptQuery, ScriptScoreQuery, SegmentKnnHits, ShardSelection,
    SimpleQueryStringFlags, SimpleQueryStringQuery, SliceLayout, SliceQuery, SpanContainingQuery,
    SpanFieldMaskingQuery, SpanFirstQuery, SpanMultiQuery, SpanNearQuery, SpanNotQuery,
    SpanOrQuery, SpanQuery, SpanTermQuery, SpanWithinQuery, TermQuery, TermValue, TermsLookupQuery,
    TermsQuery, TermsSetQuery, WildcardQuery, ZeroTermsQuery, contains_hybrid,
    parse_minimum_should_match, parse_query_dsl, parse_query_dsl_bytes,
};
pub use exec::{
    DisjunctionStrategy, GlobalDfsStats, GlobalFieldStats, GlobalTermEntry, GlobalTermKeyStats,
    PreparedShardPlan, QueryCacheStatsSnapshot, QueryExecOptions, QueryExecutionResult,
    QueryExecutionStats, ScorePruning, SearchHit, SegmentFilterCache, SegmentFilterMatch,
    ShardStatsView, TopKSearchOptions, TopKSearchResult, WindowGate,
    bind_segment_filter_cache_breakers, collect_dfs_needs, execute_query_filter_match,
    execute_query_on_segment, execute_query_on_shard, execute_query_to_bitset,
    execute_top_k_on_segment, execute_top_k_on_shard, normalize_range_for_segment,
    numeric_term_to_bkd_exact, query_can_match_segment, rewrite_multi_terms_on_shard,
    segment_filter_cache_stats, with_bool_max_clause_count,
};
pub use function_score::{
    ScoreModeAccum, apply_fvf_modifier, combine_boost_mode, eval_decay_score, random_score_hash,
};
pub use geo::{
    EARTH_MEAN_RADIUS_METERS, GeoBoundingBoxQuery, GeoDistanceQuery, GeoDistanceType,
    GeoDistanceUnit, GeoGridKind, GeoGridQuery, GeoPoint, GeoPolygonQuery, GeoShapeQuery,
    GeoValidationMethod, SpatialRelation, XyShapeQuery, decode_geohash_bbox, decode_geohex_bbox,
    decode_geotile_bbox, distance_bounding_boxes, encode_geohex, eval_geo_bounding_box_window,
    eval_geo_distance_window, eval_geo_grid_window, eval_geo_polygon_window, eval_geo_shape_window,
    eval_xy_shape_window, geo_distance_meters, haversine_meters, parse_distance_str,
    plane_distance_meters,
};
pub use highlight::{
    BoundaryScanner, DEFAULT_FRAGMENT_SIZE, DEFAULT_NO_MATCH_SIZE, DEFAULT_NUMBER_OF_FRAGMENTS,
    DEFAULT_POST_TAG, DEFAULT_PRE_TAG, ExtractedQueryTerms, HighlightContext, HighlightFieldConfig,
    HighlightOrder, HighlightRequest, HighlightResult, HighlightSpan, HighlightType,
    PASSAGE_BM25_B, PASSAGE_BM25_K1, PASSAGE_BM25_PIVOT, PreparedHighlightField,
    ResolvedHighlightConfig, STYLED_POST_TAGS, STYLED_PRE_TAGS, ScoredPassage,
    SemanticHighlightOptions, SemanticModelId, byte_to_utf16_offset, compute_boundaries,
    extract_query_terms, extract_spans_by_reanalysis, extract_spans_from_positions_offsets,
    highlight_document, highlight_document_values, highlight_field, highlight_field_prepared,
    highlight_field_prepared_joined, parse_highlight_request, parse_highlight_request_bytes,
    prepare_highlight_field, render_passage, sayt_root_analyzer, score_passage, select_passages,
    shingle_analyzer, snap_byte_ceil, snap_byte_floor, truncate_utf16_safe, utf16_len,
    utf16_offset_to_byte_ceil, utf16_offset_to_byte_floor, utf16_span_to_byte_range,
};
pub use hybrid::{
    BoundMode, CombinationTechnique, DEFAULT_LOWER_BOUND_SCORE, DEFAULT_RRF_RANK_CONSTANT,
    DEFAULT_UPPER_BOUND_SCORE, HYBRID_MIN_POSITIVE_SCORE, HYBRID_MIN_SCORE_F32, HybridDocHit,
    HybridFusionConfig, MAX_BOUND_SCORE, MAX_RRF_RANK_CONSTANT, MIN_BOUND_SCORE,
    MIN_RRF_RANK_CONSTANT, NormalizationTechnique, RrfParams, ScoreBound, WEIGHTS_SUM_DELTA,
    combine_scores, format_java_floats, fuse_subquery_hits, normalize_min_max_score,
    normalize_scores, rrf_score_for_rank, validate_rank_constant, validate_weights,
};
pub use intervals::{DEFAULT_INTERVAL_K1, score_interval_freq};
pub use join_scope::{contains_knn, contains_knn_or_resolved};
pub use joining::{
    InnerHitDef, InnerHitKind, JOIN_RELATION_SEPARATOR, JoinFieldValue, JoinInnerHits,
    JoinRelationMap, NESTED_PATH_FIELD, PreparedInnerHit, extract_inner_hit_defs, nested_offsets,
    nested_path_bitset, parse_join_field_value, query_has_inner_hits, validate_join_document,
    validate_routing_co_location,
};
pub use knn_rewrite::{
    KnnRewriteContext, knn_doc_score, rewrite_knn_if_needed, rewrite_knn_on_shard,
};
pub use max_score::{
    DisMaxField, MaxScoreBulkScorer, MaxScoreClause, MaxScoreDisMaxScorer, MaxScoreStats,
    execute_max_score_disjunction, execute_max_score_disjunction_cancellable,
    execute_max_score_dismax_cancellable,
};
pub use multi_field::{
    DEFAULT_COMMON_CUTOFF_FREQUENCY, ParsedFieldSpec, ResolvedField,
    combined_fields_score_oracle_f64, expand_fields, parse_field_boost_spec, wildcard_match,
};
pub use neural::{
    DEFAULT_NEURAL_K, DeterministicMockEmbeddingProvider, EmbeddingProvider, KnnVectorDocs,
    KnnVectorFieldInput, NeuralRewriteStats, encode_knn_vector_section, rewrite_neural_queries,
};
pub use neural_sparse::{
    NeuralSparseBmwScorer, NeuralSparseBmwStats, NeuralSparseEncoder, SparseTermBlockMaxIterator,
    eval_neural_sparse_window, execute_neural_sparse_bmw, execute_neural_sparse_on_segment,
    resolve_query_tokens,
};
pub use parallel::{
    PARALLEL_MAX_THREADS, PARALLEL_MIN_SEGMENT_DOCS, parallel_map_indices, parallel_worker_count,
};
pub use phrase::{
    PhraseToken, SloppyScratch, analyze_phrase_tokens, exact_phrase_freq, phrase_freq_in_doc,
    score_phrase_bm25, sloppy_phrase_freq, sloppy_phrase_freq_with,
};
pub use query_string::{
    MAX_QUERY_STRING_DEPTH, QueryStringParseOptions, SimpleQueryStringParseOptions,
    expand_query_string_fields, parse_query_string, parse_query_string_expr,
    parse_simple_query_string, parse_simple_query_string_flags,
    parse_simple_query_string_infallible, wildcard_match_field,
};
pub use request_script::{CompiledRequestScript, RequestScriptState};
pub use scorer::{
    BlockMaxIterator, BulkAccumScorer, NO_MORE_DOCS, align_window_base, valid_docs_in_window,
    valid_tail_mask, window_end,
};
pub use script_exec::{
    CompiledSearchScript, DEFAULT_SCRIPT_LANG, ScriptParam, ScriptSpec, ScriptValue,
    SegmentDocValuesBridge, column_kind_to_painless, cosine_similarity, dot_product,
    extract_doc_field_refs, l2_norm_diff, parse_script_spec_json, script_param_from_json,
};
pub use source_hydrate::{
    MASKED_FALLBACK_VALUE, MaskValueFn, REDACTED_VALUE, bind_params_source,
    hydrate_json_bytes_to_arena, hydrate_json_bytes_unrestricted, script_references_source,
    write_def_value_json, write_json_string,
};
pub use source_mutate::{
    ByQueryDoc, ByQueryMutation, CompiledIngestScript, CompiledSourceMutator, CtxOp,
    IngestParamDoc, IngestScriptDoc, IngestScriptResult, IngestScriptRuntime, SourceMutationInput,
    SourceMutationOutcome,
};
pub use span::{
    ContainingSpanIterator, FirstSpanIterator, NearSpanIterator, NotSpanIterator, OrSpanIterator,
    SPAN_MULTI_MAX_EXPANSIONS, Span, SpanIterator, TermSpanIterator, VecSpanIterator,
    WithinSpanIterator, accumulate_span_freq, containing_spans, drain_spans, first_spans,
    near_ordered, near_unordered, not_spans, or_spans, sort_spans, term_spans, within_spans,
};
pub use specialized::{
    default_feature_pivot, distance_feature_score, distance_feature_upper_bound,
    eval_rank_feature_function, execute_pinned_on_shard, feature_code_score, mlt_tf_idf,
    next_up_f32, parse_source_fields, pinned_rank_score, pinned_scores_above,
    rank_feature_bkd_upper_bound, rank_feature_score, rank_feature_upper_bound,
    resolve_rank_feature_function, rewrite_more_like_this,
};
pub use top_k::{
    SUM_BOUND_SLACK, TopKCollector, TopKHit, TopKResult, TopKThreshold, TotalHits,
    TotalHitsRelation, TrackTotalHits, competitive_upper_bound, competitive_upper_bound_for_terms,
    sum_bound_slack,
};

/// Canonical crate identifier for diagnostics and workspace checks.
pub const CRATE_NAME: &str = "quorix-query";

/// Direct internal DAG dependencies enforced by `cargo xtask check-dag`.
pub const UPSTREAM_CRATES: &[&str] = &[
    quorix_common::CRATE_NAME,
    quorix_analysis::CRATE_NAME,
    quorix_index::CRATE_NAME,
    quorix_vector::CRATE_NAME,
    quorix_painless::CRATE_NAME,
];

#[cfg(test)]
mod joining_once_tests;
