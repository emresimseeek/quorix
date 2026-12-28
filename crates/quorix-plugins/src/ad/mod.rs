//! Pure-Rust Streaming Random Cut Forest (RCF) Anomaly Detection engine, bounded multi-entity
//! detector cache, and all 30 OpenSearch 3.10.1 Anomaly Detection REST operations.

#![deny(unsafe_code)]

pub mod detector;
pub mod json;
pub mod rcf;
pub mod router;

pub use detector::{
    AdEngine, AdResultStore, AdStats, AdTask, AnomalyDetector, AnomalyResultRecord,
    DEFAULT_MAX_HOT_ENTITIES, DEFAULT_MAX_STORED_RESULTS, DEFAULT_MULTI_ENTITY_MEMORY_CAP_BYTES,
    DetectionDateRange, DetectorRunStamp, DetectorType, EntityObservation, FeatureAttribute,
    HistoricalJobSnapshot, HistoricalWindow, MultiEntityCache, RealtimeJob, RealtimeJobSnapshot,
    TaskState, detector_job_id, parse_detector_json, validate_detector,
};
pub use json::{AdJson, parse_json, parse_json_body};
pub use rcf::{
    AnomalyResult, CHECKPOINT_MAGIC, CHECKPOINT_VERSION, DEFAULT_NUM_TREES, DEFAULT_SAMPLE_SIZE,
    DEFAULT_SHINGLE_SIZE, ImputationMethod, RandomCutForest, RcfConfig, RctNode, RctTree,
    SplitMix64,
};
pub use router::{AD_API_OPERATIONS, AdPluginRouter};
