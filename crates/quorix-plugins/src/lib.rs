//! PluginRouter trait, bucket job scheduler, ISM, alerting, RCF AD, snapshot, and wasmtime WIT host.

#![deny(unsafe_code)]

#[cfg(any(feature = "plugin-alerting", feature = "plugin-rollups"))]
mod creator_state;
pub mod job_user;
pub mod router;
pub mod scheduler;
pub mod snapshot;

#[cfg(feature = "plugin-ism")]
pub mod ism;

#[cfg(feature = "plugin-alerting")]
pub mod alerting;
#[cfg(feature = "plugin-alerting")]
pub mod notifications;

#[cfg(feature = "plugin-ad")]
pub mod ad;

#[cfg(feature = "plugin-ltr")]
pub mod ltr;

#[cfg(feature = "plugin-rollups")]
pub mod rollups;

#[cfg(feature = "plugin-relevance")]
pub mod relevance;

#[cfg(feature = "plugin-wasm")]
pub mod wasm;

#[cfg(feature = "plugin-flow")]
pub mod flow;

#[cfg(feature = "plugin-geo")]
pub mod geospatial;

#[cfg(feature = "plugin-obs")]
pub mod observability;

#[cfg(feature = "plugin-secana")]
pub mod security_analytics;

#[cfg(feature = "plugin-alerting")]
pub use alerting::{
    ALERTING_API_OPERATIONS, Action, ActionExecutionResult, Alert, AlertDocument, AlertState,
    AlertingEngine, AlertingPluginRouter, AlertingSearchBackend, BucketEntry, ComparisonOp,
    CompositeCondition, DryRunReport, Finding, InMemoryAlertingBackend, InMemoryNotificationSink,
    Monitor, MonitorPutResult, MonitorRunOutcome, MonitorRunReport, MonitorType,
    NotificationPayload, NotificationSink, ResourceKind, ResourcePutResult, SearchHit,
    SearchRequest, SearchResult, StoredResource, Trigger, TriggerCondition, TriggerMetric,
    TriggerPreview, Workflow, WorkflowPutResult, WorkflowRunOutcome, evaluate_condition,
    format_epoch_ms_iso8601, idempotency_key, render_mustache,
};
#[cfg(feature = "plugin-alerting")]
pub use alerting::{
    AlertingScriptHooks, BucketSpec, DocLevelRun, DocMatch, DocQuery, MonitorInput, RunInfo,
    Schedule, ScheduleEntry, TriggerKind, TriggerOutcome,
};

#[cfg(feature = "plugin-ism")]
pub use ism::MANAGED_INDEX_ACTION;
#[cfg(feature = "plugin-ism")]
pub use ism::{
    ActionBackoff, ActionOptions, AliasOp, AllocationSettings, BatchResult, ChangePolicyRequest,
    CronCondition, DEFAULT_ISM_SCHEMA_VERSION, FailedIndex, ISM_API_OPERATIONS, InMemoryIndexState,
    InMemoryIsmCluster, IncludeStateFilter, IndexMetrics, IsmAction, IsmClusterBackend,
    IsmConditions, IsmEngine, IsmPluginRouter, IsmPolicy, IsmRunReport, IsmRunSettings, IsmState,
    IsmTemplate, IsmTickReport, IsmTransition, JsonValue, NotificationRecord, PutPolicyResult,
    RolloverCasConflict, RolloverFenceOutcome, RolloverOutcome, ShrinkRequest, SnapshotRecord,
    cron_matches_utc, cron_next_after_ms, format_duration_ms, format_size_bytes, glob_matches,
    parse_duration_ms, parse_json, parse_json_body, parse_policy_json, parse_size_bytes,
    policy_ids, rollover_job_id,
};
pub use job_user::{ActingGuard, JobUser, act_as, acting_user};

#[cfg(feature = "plugin-alerting")]
pub use notifications::{
    ChimeConfig, DeadLetterEntry, DeliveryOutcome, DispatcherConfig, EmailConfig, EmailGroupConfig,
    IDEMPOTENCY_HEADER, MicrosoftTeamsConfig, NOTIFICATIONS_API_OPERATIONS, NotificationConfig,
    NotificationConfigBody, NotificationConfigStore, NotificationConfigType,
    NotificationDispatcher, NotificationMessage, NotificationsPluginRouter,
    NotificationsSsrfPolicy, NotifyJson, REDACTED_VALUE, SesAccountConfig, SlackConfig,
    SmtpAccountConfig, SmtpMethod, SnsConfig, WebhookConfig, WebhookMethod,
};

#[cfg(feature = "plugin-ad")]
pub use ad::{
    AD_API_OPERATIONS, AdCheckpointStore, AdEngine, AdJson, AdPluginRouter, AdResultStore, AdStats,
    AdTask, AnomalyDetector, AnomalyResult, AnomalyResultRecord, CHECKPOINT_MAGIC,
    CHECKPOINT_SCHEMA_VERSION, CHECKPOINT_VERSION, CHECKPOINT_WRITE_BATCH, CheckpointSaveOutcome,
    CheckpointWriteItem, DEFAULT_CHECKPOINT_INTERVAL_MS, DEFAULT_MAX_HOT_ENTITIES,
    DEFAULT_MAX_STORED_RESULTS, DEFAULT_MULTI_ENTITY_MEMORY_CAP_BYTES, DEFAULT_NUM_TREES,
    DEFAULT_SAMPLE_SIZE, DEFAULT_SHINGLE_SIZE, DetectionDateRange, DetectorRunStamp, DetectorType,
    EntityObservation, FeatureAttribute, HistoricalJobSnapshot, HistoricalWindow, ImputationMethod,
    LoadedCheckpoint, MAX_REALTIME_LAG_WINDOWS, MAX_REPLAY_WINDOWS, MultiEntityCache,
    PreparedEntity, RandomCutForest, RcfConfig, RctNode, RctTree, RealtimeJob, RealtimeJobSnapshot,
    SplitMix64, TaskState, config_fingerprint, detector_job_id, deterministic_checkpoint_id,
    hash_id_parts, parse_detector_json, replay_window_count, validate_detector,
};

#[cfg(feature = "plugin-ltr")]
pub use ltr::{
    CompiledDerivedExpr, CompiledFeatureSet, CompiledLtrEvaluator, DEFAULT_CACHE_CAPACITY,
    DEFAULT_STORE_NAME, FeatureDef, FeatureNorm, FeatureSetDef, LTR_API_OPERATIONS, LgbmDecision,
    LgbmNode, LgbmTree, LightGbmModel, LinearModel, LtrCacheStats, LtrEngine, LtrHit, LtrJson,
    LtrLogSpec, LtrModel, LtrPluginRouter, MAX_FEATURES, ModelObjective, ModelType, RankLibModel,
    RankLibNode, RankLibTree, RescoreRequest, RescoreScoreMode, SltrQuery, StoredModel,
    TemplateLanguage, XgbNode, XgboostModel, canonical_store_name, execute_sltr_rescore,
    parse_feature_normalizers, render_mustache_checked, store_index_name,
};

#[cfg(feature = "plugin-rollups")]
pub use rollups::{
    DataDocument, InMemoryDataBackend, ROLLUP_API_OPERATIONS, RollupCheckpoint, RollupDimension,
    RollupEngine, RollupExecutionReport, RollupJob, RollupMetric, RollupMetricKind,
    RollupPutResult, RollupRunOutcome, RollupsTransformsPluginRouter, TRANSFORM_API_OPERATIONS,
    TransformAggregation, TransformCheckpoint, TransformEngine, TransformGroup, TransformJob,
    TransformPageOutcome, TransformPageReport, TransformPutResult, TransformRunOutcome,
    TransformRunReport, cron_of_schedule, parse_interval_ms, parse_rollup_json_body,
    parse_transform_json_body, rewrite_rollup_query, stable_hash64,
};

#[cfg(feature = "plugin-relevance")]
pub use relevance::{
    CreateExperimentRequest, DEFAULT_EVAL_K, DEFAULT_RBO_P, DEFAULT_TOP_N, DEFAULT_WINDOW_MS,
    Experiment, ExperimentMetrics, ExperimentType, INSIGHTS_API_OPERATIONS, Judgment, JudgmentType,
    QueryMeasurements, QueryObservation, QuerySet, QuerySetEntry, RelJson, RelevancePluginRouter,
    RelevanceWorkbench, SEARCH_RELEVANCE_API_OPERATIONS, ScheduledExperiment, SearchConfiguration,
    TopQueriesTracker, TopQueryEntry, TopQueryMetricType, UBI_API_OPERATIONS, UBI_EVENTS_INDEX,
    UBI_QUERIES_INDEX, UbiInitResult, UbiQueryEvent, UbiStore, UbiStoreDescriptor, WorkbenchStats,
    jaccard_at_k, map_at_k, mrr_at_k, ndcg_at_k, precision_at_k, rbo_at_k, ubi_init_to_json,
    ubi_request_tag, ubi_response_ext,
};

#[cfg(feature = "plugin-flow")]
pub use flow::{
    AllowDeleteFilter, DeletedFlowResource, FLOW_FRAMEWORK_API_OPERATIONS, FLOW_WORKFLOW_STEPS,
    FlowEngine, FlowError, FlowFrameworkPluginRouter, FlowJson, FlowStepBackend,
    InMemoryFlowBackend, ProvisioningState, ResourceCreated, StepContext, StepOutput,
    StoredFlowResource, StoredWorkflow, WorkflowEdge, WorkflowGraph, WorkflowNode, WorkflowState,
    WorkflowStepDescriptor, WorkflowTemplate, authorize_flow, deprovision_step_for_create,
    is_create_step_type, is_delete_step_type, is_flow_admin, is_flow_reader, is_flow_writer,
    is_known_step_type, parse_json as parse_flow_json, parse_json_body as parse_flow_json_body,
    require_flow_write,
};

#[cfg(feature = "plugin-geo")]
pub use geospatial::{
    DatasourceState, GEOSPATIAL_API_OPERATIONS, GeoIpRecord, GeoJson, GeoJsonUploadRecord,
    GeoUploadStats, GeospatialEngine, GeospatialPluginRouter, Ip2GeoDatasource, Ip2GeoTable,
};

#[cfg(feature = "plugin-obs")]
pub use observability::{
    ListObjectsFilter, OBSERVABILITY_API_OPERATIONS, OBSERVABILITY_OBJECT_TYPES, ObsJson,
    ObservabilityEngine, ObservabilityObject, ObservabilityPluginRouter, ObservabilityStats,
    is_valid_object_type,
};

#[cfg(feature = "plugin-secana")]
pub use security_analytics::{
    FieldMatchOp, SECURITY_ANALYTICS_API_OPERATIONS, SecAnaJson, SecurityAlert,
    SecurityAnalyticsEngine, SecurityAnalyticsPluginRouter, SecurityFinding, SigmaFieldMatcher,
    SigmaRule,
};

pub use quorix_ml;
pub use quorix_sql_ppl;

pub use router::{
    CommitGate, DirectCommit, OFFICIAL_PLUGIN_COUNT, OPENSEARCH_COMPAT_VERSION, PluginKind,
    PluginMetadata, PluginRegistry, PluginRequest, PluginResponse, PluginRoute, PluginRouter,
    PluginStateSink, QUORIX_VERSION, RegistryCommit, current_thread_holds_any_gate,
};
pub use scheduler::{
    BucketCoordinator, BucketLeaseConfig, BucketLeaseState, BucketLeaseStore,
    BucketLeaseTransition, CrashFailoverError, DistributedJobScheduler, DrainAckError,
    DrainOutcome, FenceRejected, InFlightTracker, InMemoryBucketLeaseStore, InMemoryJobLockStore,
    JobExecutor, JobLockStore, JobSpec, RebalanceOutcome, SchedulerStats, ShutdownOutcome,
    SlotAttemptOutcome, SlotFenceGuard, SlotLockRecord, TickReport,
};
pub use snapshot::{
    CHUNK_BYTES, ChunkRef, CreateSnapshotRequest, InMemoryIndex, InMemorySnapshotCluster,
    RepositoryCleanupResult, RepositoryError, RepositoryRegistry, RepositoryType,
    RepositoryVerifyResult, RestoreNote, RestoreRequest, RestoreResult, RestoreSink,
    RestoredDataStream, RestoredIndexData, RestoredUnitData, SM_API_OPERATIONS,
    SNAPSHOT_API_OPERATIONS, ShardFile, SmDeletionPolicy, SmEngine, SmError, SmExplainEntry,
    SmExtra, SmHost, SmPolicy, SmRunReport, SmSchedule, SmSnapshotInfo, SmTickReport,
    SnapshotClusterBackend, SnapshotDataStream, SnapshotEngine, SnapshotError, SnapshotFailure,
    SnapshotFileRef, SnapshotIndexLayout, SnapshotIndexMeta, SnapshotIndexRecord, SnapshotManifest,
    SnapshotRepository, SnapshotShardSource, SnapshotState, SnapshotStats, SnapshotUnitRecord,
    UploadedIndex, VerifiedNode, format_java_date, restore_files, sm_job_id, upload_shard,
    xxh3_128_digest, xxh3_128_hex,
};
#[cfg(feature = "plugin-wasm")]
pub use wasm::{
    QUORIX_WIT_HOST_INTERFACE, WASM_HOST_API_OPERATIONS, WasmExecutionOutput, WasmExecutionRequest,
    WasmHost, WasmHostConfig, WasmHostError, WasmHostPluginRouter, WasmModuleSummary,
    validate_raw_wasm_payload,
};

/// Canonical crate identifier for diagnostics and workspace checks.
pub const CRATE_NAME: &str = "quorix-plugins";

/// Direct internal DAG dependencies enforced by `cargo xtask check-dag`.
pub const UPSTREAM_CRATES: &[&str] = &[
    quorix_common::CRATE_NAME,
    quorix_storage::CRATE_NAME,
    quorix_index::CRATE_NAME,
    quorix_search::CRATE_NAME,
    quorix_raft::CRATE_NAME,
    quorix_cluster::CRATE_NAME,
    quorix_security::CRATE_NAME,
    quorix_sql_ppl::CRATE_NAME,
    quorix_ml::CRATE_NAME,
];
