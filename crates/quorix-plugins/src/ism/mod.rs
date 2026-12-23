//! OpenSearch Index State Management (ISM) policy model, execution engine, and all 38 REST
//! operations.

#![deny(unsafe_code)]

pub mod engine;
pub mod json;
pub mod policy;
pub mod router;

pub use engine::{
    AllocationSettings, BatchResult, ChangePolicyRequest, FailedIndex, InMemoryIndexState,
    InMemoryIsmCluster, IncludeStateFilter, IndexMetrics, IsmClusterBackend, IsmEngine,
    IsmRunReport, IsmRunSettings, IsmTickReport, NotificationRecord, PutPolicyResult,
    RolloverCasConflict, RolloverFenceOutcome, RolloverOutcome, ShrinkRequest, SnapshotRecord,
    parse_json_body, parse_policy_json, policy_ids, rollover_job_id,
};
pub use json::{JsonValue, parse_json};
pub use policy::{
    ActionBackoff, ActionOptions, AliasOp, CronCondition, DEFAULT_ISM_SCHEMA_VERSION,
    ErrorNotification, IsmAction, IsmConditions, IsmPolicy, IsmState, IsmTemplate, IsmTransition,
    cron_matches_utc, cron_next_after_ms, format_duration_ms, format_size_bytes, glob_matches,
    parse_duration_ms, parse_size_bytes,
};
pub use router::{ISM_API_OPERATIONS, IsmPluginRouter, MANAGED_INDEX_ACTION};
