//! Pure-Rust Streaming Random Cut Forest (RCF) Anomaly Detection engine, bounded multi-entity
//! detector cache, and all 30 OpenSearch 3.10.1 Anomaly Detection REST operations.

#![deny(unsafe_code)]

pub mod detector;
pub mod json;
pub mod rcf;
pub mod router;

pub use detector::{
    AdCheckpointStore, AdEngine, AdResultStore, AdStats, AdTask, AnomalyDetector,
    AnomalyResultRecord, BatchMeta, CHECKPOINT_SCHEMA_VERSION, CHECKPOINT_WRITE_BATCH,
    CheckpointSaveOutcome, CheckpointWriteItem, DEFAULT_CHECKPOINT_INTERVAL_MS,
    DEFAULT_MAX_HOT_ENTITIES, DEFAULT_MAX_STORED_RESULTS, DEFAULT_MULTI_ENTITY_MEMORY_CAP_BYTES,
    DetectionDateRange, DetectorRunStamp, DetectorType, EntityObservation, FeatureAttribute,
    HistoricalJobSnapshot, HistoricalWindow, LoadedCheckpoint, MAX_REALTIME_LAG_WINDOWS,
    MAX_REPLAY_WINDOWS, MultiEntityCache, OwnedBatch, PreparedEntity, RealtimeJob,
    RealtimeJobSnapshot, TaskState, config_fingerprint, detector_job_id,
    deterministic_checkpoint_id, hash_id_parts, parse_detector_json, replay_window_count,
    validate_detector,
};
pub use json::{AdJson, parse_json, parse_json_body};
pub use rcf::{
    AnomalyResult, CHECKPOINT_MAGIC, CHECKPOINT_VERSION, DEFAULT_NUM_TREES, DEFAULT_SAMPLE_SIZE,
    DEFAULT_SHINGLE_SIZE, ImputationMethod, RandomCutForest, RcfConfig, RctNode, RctTree,
    SplitMix64,
};
pub use router::{AD_API_OPERATIONS, AdPluginRouter};
