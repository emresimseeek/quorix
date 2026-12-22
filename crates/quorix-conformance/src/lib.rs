//! Rust YAML conformance runner, OpenSearch 3.10.1 differential diff, and DST/chaos harness.

#![deny(unsafe_code)]

pub mod chaos_tier2;
pub mod classic;
pub mod client;
pub mod dashboards_e2e;
pub mod diff;
pub mod dst_soak;
pub mod failover_remote_dst;
pub mod inventory;
pub mod matcher;
pub mod official_clients;
pub mod osb;
pub mod osb_vector;
pub mod osb_workloads;
pub mod painless_bench;
pub mod raft_dst;
pub mod report;
pub mod rest_api_spec_414;
pub mod rolling_upgrade;
pub mod route_inventory;
pub mod runner;
pub mod scheduler_dst;
pub mod security_audit;
pub mod shippers_e2e;
pub mod spec_stories_329;
pub mod sql_ppl_bench;
pub mod story;
pub mod vector_bench;
pub mod yaml;

pub use chaos_tier2::{
    AcknowledgedWriteLedger, AcknowledgedWriteRecord, ChaosConfig, ChaosCycleAction,
    ChaosCycleStep, ChaosError, ChaosSimulationOutcome, ChaosVerificationReport, ChaosViolation,
    DEFAULT_CHAOS_CYCLES, DEFAULT_CHAOS_INDEX, DEFAULT_CHAOS_SEED, DEFAULT_CHAOS_TIMEOUT_MS,
    ForensicArtifactPaths, ForensicBundleCollector, ObservedDocState, StorageFileInventoryEntry,
    file_xxh3_128_hex, generate_chaos_schedule, generate_chaos_schedule_filtered, payload_xxh3_64,
    run_local_chaos_simulation, verify_acknowledged_writes, verify_acknowledged_writes_http,
};
pub use classic::{
    ClassicAction, ClassicSuite, ClassicTest, ClassicTestOutcome, build_classic_request,
    matches_catch, parse_classic_suite, run_classic_suite,
};
pub use client::{
    ConformanceHttpClient, DEFAULT_REQUEST_TIMEOUT, HttpClientError, HttpRequest, HttpResponse,
};
pub use dashboards_e2e::{
    DASHBOARDS_TARGET_LUCENE_VERSION, DASHBOARDS_TARGET_OPENSEARCH_VERSION,
    DASHBOARDS_TARGET_UI_VERSION, DashboardsE2eReport, DashboardsWorkflowResult,
    run_dashboards_e2e_with_restart,
};
pub use diff::suite::{
    CoreGoldenSuite, DEFAULT_EXTENDED_GOLDEN_INDEX, DEFAULT_GOLDEN_INDEX, ExtendedGoldenSuite,
};
pub use diff::{
    BM25_SCORE_TOLERANCE, DiffMaskConfig, DiffMismatch, DiffMode, DifferentialReport,
    DifferentialRunner, DifferentialScenario, DifferentialStep, DifferentialStepResult,
    JsonDiffOutput, ScoreComparison, diff_http_responses, diff_json_responses,
};
pub use dst_soak::{
    DEFAULT_RSS_MAX_GROWTH_BYTES, DEFAULT_RSS_WARMUP_SAMPLES, DEFAULT_TIER1_SOAK_BATCH_SIZE,
    DEFAULT_TIER1_SOAK_SEEDS, DEFAULT_TIER2_CYCLES_PER_HOUR,
    DEFAULT_TIER2_MAX_RSS_SLOPE_BYTES_PER_HOUR, DEFAULT_TIER2_MIN_RSS_SAMPLES,
    DEFAULT_TIER2_RSS_SAMPLE_INTERVAL_S, FULL_TIER1_SOAK_SEEDS, FailoverSoakStats,
    MAX_RECORDED_SOAK_FAILURES, PostSoakChecksumManifest, PostSoakVerificationReport,
    QUORIX_SOAK_BATCH_SIZE_ENV, QUORIX_SOAK_REPORT_JSON_ENV, QUORIX_SOAK_REPORT_MD_ENV,
    QUORIX_SOAK_SEEDS_ENV, QUORIX_SOAK_START_SEED_ENV, REGRESSION_SEEDS, RaftSoakStats, RssSample,
    RssSlopeReport, RssSteadyStateReport, SchedulerSoakStats, SoakFailure, SoakSubsystem,
    SoakViolationKind, TIER2_BURNIN_HOURS, Tier1SoakConfig, Tier1SoakReport, Tier2BurninSchedule,
    Tier2BurninSegment, Tier2SoakPlan, Tier2SoakPlanVerification, Tier2WorkloadAction,
    evaluate_rss_slope, evaluate_rss_steady_state, generate_72h_burnin_schedule,
    generate_tier2_soak_plan, run_tier1_soak, run_tier1_soak_for_seeds, sample_current_rss_bytes,
    verify_post_soak_data, verify_tier2_burnin_schedule, verify_tier2_soak_plan,
};
pub use failover_remote_dst::{
    DEFAULT_FAILOVER_DST_NODES, DEFAULT_FAILOVER_DST_SHARDS, DEFAULT_FAILOVER_DST_TICKS,
    FailoverDstBatchReport, FailoverDstConfig, FailoverDstFaultEvent, FailoverDstFaultKind,
    FailoverDstReport, SimDocVersion, run_failover_dst_seed, run_failover_dst_seeds,
};
pub use inventory::{
    INVENTORY_CORE_IMPLEMENTED_ROUTES, INVENTORY_CORE_ROUTES, INVENTORY_IMPLEMENTED_ROUTES,
    INVENTORY_MISSING_CORE_ROUTES, INVENTORY_NAMESPACE_COUNT, INVENTORY_SPEC_SHA256,
    INVENTORY_TOTAL_ROUTES, INVENTORY_UNIMPLEMENTED_ROUTES, INVENTORY_UNIQUE_PATHS,
    INVENTORY_UNUSED_IMPLEMENTED_GROUPS, NamespaceCoverage, RouteEntry, RouteInventoryReport,
    compute_default_inventory, compute_route_inventory, find_missing_core_routes,
};
pub use official_clients::{
    ClientSuiteResult, EXCEPTION_MATRIX_STATUS_CODES, ExceptionParityEntry, JacksonStrictValidator,
    OFFICIAL_CLIENT_TARGET_LUCENE_VERSION, OFFICIAL_CLIENT_TARGET_OPENSEARCH_VERSION,
    OFFICIAL_CLIENTS, OfficialClientCheckResult, OfficialClientId, OfficialClientSuiteReport,
    run_official_clients_e2e_suite,
};
pub use osb_vector::{
    DEFAULT_OSB_VECTOR_BATCH_SIZE, DEFAULT_OSB_VECTOR_BEAM_WIDTH, DEFAULT_OSB_VECTOR_CORPUS_SIZE,
    DEFAULT_OSB_VECTOR_DIM, DEFAULT_OSB_VECTOR_EF_SEARCH, DEFAULT_OSB_VECTOR_PREFETCH,
    DEFAULT_OSB_VECTOR_QUERY_COUNT, Os3101VectorBaseline, OsbVectorCampaignReport, OsbVectorConfig,
    OsbVectorKpiComparison, OsbVectorQueryMetrics, OsbVectorTrack, OsbVectorTrackReport,
    VECTOR_KPI_MAX_P99_RATIO, VECTOR_KPI_MAX_RSS_RATIO, VECTOR_KPI_MIN_QPS_SPEEDUP,
    VECTOR_KPI_MIN_RECALL_AT_10, default_os_3101_vector_baselines, evaluate_vector_kpi_comparison,
    run_all_osb_vector_workloads, run_osb_vector_track,
};
pub use osb_workloads::{
    Big5LogDoc, Big5Oracle, DEFAULT_OSB_QUERY_ITERATIONS, DEFAULT_OSB_WORKLOAD_BATCH_SIZE,
    DEFAULT_OSB_WORKLOAD_DOC_COUNT, KPI_MAX_P99_RATIO, KPI_MAX_RSS_RATIO, KPI_MIN_BULK_SPEEDUP,
    KPI_MIN_QPS_SPEEDUP, Os3101Baseline, OsbCampaignReport, OsbKpiComparison, OsbQueryStepMetrics,
    OsbTrack, OsbTrackReport, OsbWorkloadConfig, big5_bulk_ndjson, default_os_3101_baselines,
    directory_size_bytes, evaluate_kpi_comparison, generate_big5_logs, percentile_ms,
    run_all_osb_workloads, run_osb_track, sample_peak_rss_bytes,
};
pub use painless_bench::{
    DEFAULT_CI_FUZZ_ITERATIONS, DEFAULT_PAINLESS_SEED, FULL_FUZZ_ITERATIONS, FuzzDivergence,
    GeneratedScript, PainlessFuzzConfig, PainlessFuzzReport, ScriptBenchReport, SplitMix64,
    SyntheticDocValues, def_values_bit_equal, generate_fuzz_script, run_painless_differential_fuzz,
    run_script_score_benchmark, run_scripted_metric_benchmark, script_errors_match,
};
pub use raft_dst::{
    DstFaultEvent, DstFaultKind, QUORIX_DST_SEED_ENV, RaftDstBatchReport, RaftDstConfig,
    RaftDstReport, parse_seed_arg, run_raft_dst_seed, run_raft_dst_seeds,
};
pub use report::{
    ConformanceReport, OFFICIAL_CLASSIC_YAML_COUNT, OFFICIAL_STORY_YAML_COUNT,
    OFFICIAL_TOTAL_YAML_COUNT, SuiteFileResult, SuiteFormat, SuiteSummary, TestCaseResult,
    TestStatus,
};
pub use rest_api_spec_414::{
    QUORIX_OPENSEARCH_REST_SPEC_DIR_ENV, REST_API_SPEC_414_CATALOG, RestApiSpec414FileResult,
    RestApiSpec414Report, RestApiSpecFileEntry, SpecCategorySummary, SpecExecutionMode,
    SpecProbeKind, TARGET_OPENSEARCH_VERSION, run_bundled_rest_api_spec_414,
    run_external_rest_api_spec_dir, run_rest_api_spec_414,
};
pub use rolling_upgrade::{
    InfraValidationReport, QuarantineRecoveryReport, RollingUpgradeReport, RollingUpgradeStage,
    run_quarantine_recovery_verification, run_rolling_upgrade_verification,
    validate_infra_artifacts,
};
pub use route_inventory::{
    EXTRA_NAMESPACE_COUNT, NamespaceParityRow, OPENAPI_NAMESPACE_COUNT, ParityMatrix,
    RouteInventoryAudit, RouteProbeResult, TOTAL_AUDITED_NAMESPACES, check_dfa_conflicts,
    instantiate_path,
};
pub use runner::{ConformanceRunner, detect_suite_format};
pub use scheduler_dst::{
    DEFAULT_SCHEDULER_DST_ALERT_MONITORS, DEFAULT_SCHEDULER_DST_BUCKETS,
    DEFAULT_SCHEDULER_DST_INTERVAL_MS, DEFAULT_SCHEDULER_DST_ISM_POLICIES,
    DEFAULT_SCHEDULER_DST_LEASE_TTL_MS, DEFAULT_SCHEDULER_DST_MAX_CLOCK_SKEW_MS,
    DEFAULT_SCHEDULER_DST_NODES, DEFAULT_SCHEDULER_DST_SM_POLICIES, DEFAULT_SCHEDULER_DST_TICK_MS,
    DEFAULT_SCHEDULER_DST_TICKS, FencingMode, SCHEDULER_DST_INITIAL_UNIX_MS,
    SchedulerDstBatchReport, SchedulerDstConfig, SchedulerDstFaultEvent, SchedulerDstFaultKind,
    SchedulerDstSeedReport, SchedulerTurmoilWireReport, run_scheduler_dst_seed,
    run_scheduler_dst_seeds, run_scheduler_turmoil_wire,
};
pub use security_audit::{
    APPROVED_UNSAFE_ALLOWLIST, DEFAULT_SECURITY_FUZZ_ITERATIONS, DEFAULT_SECURITY_FUZZ_SEED,
    FUZZ_PAINLESS_FUEL_LIMIT, FUZZ_PAINLESS_MAX_CALL_DEPTH, FUZZ_TARGET_NAMES,
    FuzzTargetSmokeResult, SecurityFuzzSmokeReport, UnsafeAuditReport, audit_workspace_unsafe,
    run_security_fuzz_smoke_all,
};
pub use shippers_e2e::{
    SHIPPER_PIPELINES, SHIPPERS_TARGET_LUCENE_VERSION, SHIPPERS_TARGET_OPENSEARCH_VERSION,
    ShipperCheckResult, ShipperPipelineId, ShipperPipelineResult, ShippersE2eReport,
    run_shippers_e2e_suite,
};
pub use spec_stories_329::{
    Combined743Scorecard, QUORIX_OPENSEARCH_API_SPEC_DIR_ENV, SPEC_STORIES_329_CATALOG,
    SpecStories329Report, SpecStoryEntry, SpecStoryResult, StoryExecutionMode,
    StoryNamespaceSummary, StoryProbeKind, run_bundled_spec_stories_329,
    run_external_spec_stories_dir, run_spec_stories_329,
};
pub use sql_ppl_bench::{
    AnalyticsDataset, CI_SQL_PPL_BENCH_QUERIES, CI_SQL_PPL_BENCH_ROWS,
    DEFAULT_SQL_PPL_BENCH_QUERIES, DEFAULT_SQL_PPL_BENCH_ROWS, DEFAULT_SQL_PPL_BENCH_SEED,
    SQL_PPL_BENCH_QUERIES, SqlPplBenchConfig, SqlPplBenchEngine, SqlPplBenchQuery,
    SqlPplBenchReport, build_analytics_segment, generate_analytics_dataset,
    run_sql_ppl_aggregation_benchmark,
};
pub use story::{
    StoryChapter, StoryChapterOutcome, StorySuite, parse_story_suite, run_story_suite,
};
pub use vector_bench::{
    COHERE_1M_CORPUS_SIZE, COHERE_10M_CORPUS_SIZE, COHERE_DIM, DEFAULT_HNSW_M,
    DEFAULT_VAMANA_DEGREE, LatencySummary, MIN_RECALL_AT_10, ON_DISK_RAM_FAST_PATH_MAX_SELECTIVITY,
    QVEC_SECTOR_ALIGN_BYTES, RABITQ_RAM_BYTES_PER_768D_VEC, VectorBenchGate, VectorBenchMode,
    VectorBenchReport, VectorBenchmarkConfig, VectorDataset, build_knn_bulk_ndjson,
    compute_ground_truth_cosine, compute_recall_at_k, cosine_similarity, current_rss_bytes,
    estimate_in_memory_hnsw_bytes, estimate_on_disk_qvec_bytes, estimate_on_disk_rabitq_ram_bytes,
    generate_clustered_dataset, load_fbin_vectors, load_fvecs_vectors, load_or_generate_dataset,
    load_vectors_auto, run_http_knn_benchmark, run_sim_qvec_on_disk_probe,
};
pub use yaml::{
    MAX_ALIAS_EXPANSIONS, MAX_YAML_DEPTH, MAX_YAML_NODES, YamlError, YamlValue, parse_yaml,
    parse_yaml_documents,
};

/// Canonical crate identifier for diagnostics and workspace checks.
pub const CRATE_NAME: &str = "quorix-conformance";

/// Direct internal DAG dependencies enforced by `cargo xtask check-dag`.
pub const UPSTREAM_CRATES: &[&str] = &[
    quorix_common::CRATE_NAME,
    quorix_storage::CRATE_NAME,
    quorix_transport::CRATE_NAME,
    quorix_raft::CRATE_NAME,
    quorix_index::CRATE_NAME,
    quorix_search::CRATE_NAME,
    quorix_cluster::CRATE_NAME,
    quorix_http::CRATE_NAME,
    quorix_cli::CRATE_NAME,
];

#[cfg(test)]
mod tests {
    use super::CRATE_NAME;

    #[test]
    fn crate_name_matches_package() {
        assert_eq!(CRATE_NAME, "quorix-conformance");
    }
}
