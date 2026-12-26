//! Single-shard search coordinator orchestrating query, agg, vector, and painless.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`, zero `unsafe` blocks) and zero hot-path
//! JSON DOM allocations.

#![deny(unsafe_code)]

pub use quorix_painless;
pub use quorix_query;

pub mod async_search;
pub mod by_query;
mod collapse;
pub mod coordinator;
pub mod derived;
pub mod explain;
pub mod lucene;
pub mod neural;
mod numeric_type;
pub mod percolator;
pub mod pipeline;
pub mod pipeline_script;
pub mod pit;
pub mod request;
mod rescore_explain;
pub mod response;
pub mod restricted;
pub mod scroll;
pub mod snapshot_registry;
pub mod sort;
pub mod source_filter;
pub mod suggest;
pub mod tasks;

pub use async_search::{
    AsyncFieldValue, AsyncScoreExplanation, AsyncSearchConfig, AsyncSearchDeleteResponse,
    AsyncSearchHit, AsyncSearchHits, AsyncSearchNodeStats, AsyncSearchPayload, AsyncSearchResponse,
    AsyncSearchService, AsyncSearchShardFailure, AsyncSearchShards, AsyncSearchStatsResponse,
    AsyncSearchStatusResponse, AsyncSearchStore, AsyncSearchSubmitRequest, AsyncSearchSweepResult,
    AsyncSearchTotalHits, AsyncSortValue, DEFAULT_ASYNC_KEEP_ALIVE_MS, DEFAULT_BATCHED_REDUCE_SIZE,
    DEFAULT_MAX_STORED_BYTES, DEFAULT_MAX_STORED_RESPONSES, DEFAULT_WAIT_FOR_COMPLETION_TIMEOUT_MS,
};
pub use by_query::{
    ACTION_DELETE_BY_QUERY, ACTION_REINDEX, ACTION_UPDATE_BY_QUERY, ByQueryExecutionResult,
    ByQueryFailure, ByQueryFailureCause, ByQueryIndexBackend, ByQueryResponse, ByQueryRetries,
    ByQueryScanBatch, ByQueryService, ByQuerySourceDoc, ByQueryWriteOp, ByQueryWriteOutcome,
    ConflictsPolicy, DEFAULT_MAX_AUTO_SLICES, DEFAULT_REMOTE_CONNECT_TIMEOUT_MS,
    DEFAULT_REMOTE_SOCKET_TIMEOUT_MS, DEFAULT_SCROLL_KEEP_ALIVE, DEFAULT_SCROLL_SIZE,
    DeleteByQueryRequest, DocTransformFn, HttpRemoteReindexClient, MAX_THROTTLE_WAIT_TIME, OpType,
    ParsedRemoteEndpoint, ReindexDest, ReindexRequest, ReindexSource, RemoteReindexClient,
    RemoteScrollPage, RemoteSourceConfig, RemoteWhitelist, RethrottleRegistry, RethrottleResponse,
    SliceExecutionSummary, SliceRef, SlicesSpec, TaskSubmittedResponse, ThrottleHandle,
    UNLIMITED_RPS, UpdateByQueryRequest, doc_in_slice, normalize_rps, plan_slices,
    resolve_slice_count, wait_cancelled,
};
pub use collapse::keep_first_per_value;
pub use coordinator::{
    Candidate, DocRef, HybridSubqueryHit, InnerDoc, LocalSearchCoordinator, QueryAnswer,
    QueryState, SearchGroup, collapse_group, fetch_inner_hits, rank_inner_docs, unscale_candidates,
    unwrap_hybrid_query,
};
pub use derived::{
    DerivedQueryResult, DerivedStatsAgg, agg_derived_histogram, agg_derived_stats,
    agg_derived_terms, eval_derived_for_doc, execute_derived_query_on_segment,
    extract_derived_fields, project_source_for_script, sort_docs_by_derived_field,
};
pub use explain::{explain_document, explain_hit};
pub use neural::{
    DEFAULT_FALLBACK_DIM, DEFAULT_NEURAL_SPARSE_ANALYZER, DeterministicNeuralProvider,
    NeuralEmbeddingAdapter, NeuralInferenceProvider, contains_pending_neural_sparse,
    model_unavailable_error, pending_neural_sparse_model_id, rewrite_neural_sparse_queries,
    rewrite_neural_sparse_queries_with_analyzers, validate_neural_sparse_conflicts,
};
pub use percolator::{
    PercolateMatch, PercolatedQuery, PercolatorDocument, PercolatorFieldType, PercolatorFieldValue,
    PercolatorIndex,
};
pub use pipeline::{
    PhaseResultsProcessor, PipelineExecutionTelemetry, PipelineStage, ProcessorCommon,
    ProcessorTelemetry, RequestProcessor, RerankKind, ResponseProcessor, SearchPipelineDefinition,
};
pub use pit::{
    CreatePitResponse, DeletePitEntry, DeletePitRequest, DeletePitResponse, ListAllPitsResponse,
    PitListEntry, create_pit, delete_all_pits, delete_pit, list_all_pits,
};
pub use request::{
    CountRequest, CountedSegments, DEFAULT_MAX_RESULT_WINDOW, DEFAULT_SEARCH_SIZE,
    DocValueFieldSpec, NestedSortSpec, PitReference, RescoreClause, RescoreMode, ScriptSortSpec,
    ScriptSortType, SearchRequest, SortField, SortMissing, SortMode, SortOrder, SortSpec,
    SourceFilter,
};
pub use response::{
    CountResponse, FieldValue, ScoreExplanation, SearchHitDocument, SearchResponse, SortValue,
};
pub use restricted::RestrictedSegment;
pub use scroll::{
    ClearScrollRequest, ClearScrollResponse, ScrollNextRequest, ScrollSearchResponse,
    clear_all_scrolls, clear_scroll,
};
pub use snapshot_registry::{
    ClockFn, ContextOwner, DEFAULT_MAX_OPEN_SCROLL_CONTEXTS, DEFAULT_MAX_PIT_CONTEXTS,
    HIGH_DISK_WATERMARK_RATIO, PinnedSnapshot, PitSnapshotMeta, ScrollCheckout, ScrollCursorState,
    SnapshotAttachment, SnapshotContextRegistry, SnapshotRegistryConfig, SweepResult,
    TtlSweeperHandle, WatermarkEvictionResult, parse_keep_alive, system_now_ms,
};
pub use sort::{
    SortCandidate, compare_candidates, compare_sort_value, effective_sort_specs,
    effective_sort_specs_with_shard_doc, extract_docvalue_fields, extract_window_sort_keys,
    is_after_cursor, is_fast_score_only_sort, sort_needs_score, validate_search_after,
};
pub use source_filter::{DEFAULT_MASKING_SALT, SourceProjector, project_source, set_masking_salt};
pub use suggest::{
    CategoryContextFilter, CollateOptions, CompletionEntry, CompletionFieldInfo,
    CompletionFieldLookup, CompletionFuzzy, CompletionIndex, CompletionLookupParams,
    CompletionRegistry, CompletionSuggestSpec, ContextFilterValue, ContextQueryItem,
    ContextQueryValue, DEFAULT_COMPLETION_SIZE, DEFAULT_GEO_PRECISION_KM, DEFAULT_PHRASE_SIZE,
    DEFAULT_TERM_SIZE, DirectGeneratorSpec, FUZZINESS_AUTO, GeoContextFilter, GeoPoint, LookupHit,
    PhraseSuggestSpec, RawContext, SmoothingModel, SpellDistance, SpellMode, SpellSort,
    SuggestClause, SuggestHighlight, SuggestMode, SuggestOption, SuggestRequest, SuggestResponse,
    SuggestResultEntry, SuggestSort, TermSuggestSpec, execute_phrase_suggest,
    execute_search_suggest, execute_suggest, execute_term_suggest, merge_suggest_responses,
    suggester_kind,
};
pub use tasks::{
    ACTION_BULK, ACTION_SEARCH, ADMIN_ROLE, ALL_ACCESS_ROLE, CancelTasksRequest,
    CancelTasksResponse, GetTaskResponse, ListTasksRequest, ListTasksResponse, NodeTasksInfo,
    TASK_TYPE_DIRECT, TASK_TYPE_TRANSPORT, TaskGroupBy, TaskGuard, TaskInfo, TaskNodeFailure,
    TaskOwner, TaskRegistry, TaskRetries, TaskSpec, TaskStatus, format_task_id, is_task_admin,
    parse_task_id,
};

/// Canonical crate identifier for diagnostics and workspace checks.
pub const CRATE_NAME: &str = "quorix-search";

/// Direct internal DAG dependencies enforced by `cargo xtask check-dag`.
pub const UPSTREAM_CRATES: &[&str] = &[
    quorix_common::CRATE_NAME,
    quorix_index::CRATE_NAME,
    quorix_query::CRATE_NAME,
    quorix_agg::CRATE_NAME,
    quorix_vector::CRATE_NAME,
    quorix_painless::CRATE_NAME,
];

#[cfg(test)]
mod tests {
    use super::CRATE_NAME;

    #[test]
    fn crate_name_matches_package() {
        assert_eq!(CRATE_NAME, "quorix-search");
    }
}
