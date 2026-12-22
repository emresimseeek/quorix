//! Search Relevance Evaluation Workbench (25 ops), User Behavior Insights (UBI, 1 op),
//! and Top-N Query Insights (1 op).

#![deny(unsafe_code)]

pub mod insights;
pub mod json;
pub mod router;
pub mod ubi;
pub mod workbench;

pub use insights::{
    DEFAULT_TOP_N, DEFAULT_WINDOW_MS, QueryMeasurements, QueryObservation, TopQueriesTracker,
    TopQueryEntry, TopQueryMetricType,
};
pub use json::{RelJson, escape_json_str, parse_json, parse_json_body};
pub use router::{
    INSIGHTS_API_OPERATIONS, RelevancePluginRouter, SEARCH_RELEVANCE_API_OPERATIONS,
    UBI_API_OPERATIONS,
};
pub use ubi::{
    UBI_EVENTS_INDEX, UBI_QUERIES_INDEX, UbiInitResult, UbiQueryEvent, UbiStore,
    UbiStoreDescriptor, ubi_init_to_json, ubi_request_tag, ubi_response_ext,
};
pub use workbench::{
    CreateExperimentRequest, DEFAULT_EVAL_K, DEFAULT_RBO_P, Experiment, ExperimentMetrics,
    ExperimentType, Judgment, JudgmentType, QuerySet, QuerySetEntry, RelevanceWorkbench,
    ScheduledExperiment, SearchConfiguration, WorkbenchStats, jaccard_at_k, map_at_k, mrr_at_k,
    ndcg_at_k, precision_at_k, rbo_at_k,
};
