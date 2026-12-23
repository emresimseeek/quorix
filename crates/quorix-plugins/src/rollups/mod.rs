//! OpenSearch Rollups (12 REST ops) and Continuous Transforms (8 REST ops) plugin: job models,
//! incremental rollup/transform engines, deterministic checkpoints, transparent rollup query
//! rewriting, FGAC creator isolation, and REST routing.

#![deny(unsafe_code)]

pub mod backend;
pub mod json;
pub mod layout;
mod query_string;
pub mod rollup;
pub mod router;
pub mod search;
pub mod transform;

pub use backend::{
    DataDocument, InMemoryDataBackend, field_as_f64, field_value, glob_matches, is_admin,
    lookup_path, parse_timestamp_ms, plain_key, query_matches, tenant_wire_name, visible_to_sec,
};
pub use json::{JsonValue, parse_json};
pub use rollup::{
    DEFAULT_ROLLUP_PAGE_SIZE, DEFAULT_ROLLUP_SCHEDULE_INTERVAL_MS, RollupCheckpoint,
    RollupDimension, RollupEngine, RollupExecutionReport, RollupJob, RollupMetric,
    RollupMetricKind, RollupPutResult, RollupRunOutcome, cron_of_schedule, parse_interval_ms,
    parse_interval_ms_value, parse_rollup_json_body, rewrite_rollup_query, stable_hash64,
};
pub use router::{ROLLUP_API_OPERATIONS, RollupsTransformsPluginRouter, TRANSFORM_API_OPERATIONS};
pub use transform::{
    DEFAULT_TRANSFORM_PAGE_SIZE, TransformAggregation, TransformCheckpoint, TransformEngine,
    TransformGroup, TransformJob, TransformPageOutcome, TransformPageReport, TransformPutResult,
    TransformRunOutcome, TransformRunReport, parse_transform_json_body,
};
