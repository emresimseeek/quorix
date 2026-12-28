//! Anomaly detector definitions, bounded multi-entity RCF cache, task lifecycle,
//! and virtual-bucket scheduler integration.

#![deny(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::atomic::AtomicU64;
use std::sync::{Arc, Mutex, RwLock};

use quorix_common::{
    BreakerKind, BreakerLimits, CircuitBreakerRegistry, MemoryReservation, QuorixClock,
    SecurityContext,
};

use super::json::AdJson;
use super::rcf::{AnomalyResult, ImputationMethod, RandomCutForest, RcfConfig};
use crate::scheduler::{DistributedJobScheduler, JobSpec};

mod state;

/// Default memory cap (`128 MiB`) for the multi-entity RCF cache.
pub const DEFAULT_MULTI_ENTITY_MEMORY_CAP_BYTES: usize = 128 * 1024 * 1024;
/// Default maximum number of hot entity models retained before LRU checkpoint eviction.
pub const DEFAULT_MAX_HOT_ENTITIES: usize = 16_384;
/// Default maximum stored anomaly result records retained in memory.
pub const DEFAULT_MAX_STORED_RESULTS: usize = 50_000;
/// Default checkpoint interval (`5 min`), write batch, schema version, and window caps.
pub const DEFAULT_CHECKPOINT_INTERVAL_MS: u64 = 5 * 60 * 1000;
pub const CHECKPOINT_WRITE_BATCH: usize = 25;
pub const CHECKPOINT_SCHEMA_VERSION: u32 = 1;
pub const MAX_REPLAY_WINDOWS: usize = 64;
pub const MAX_REALTIME_LAG_WINDOWS: u64 = 120;

/// Completed windows replayed for a cold or checkpoint-loaded model (`40` default, cap `64`).
#[must_use]
pub fn replay_window_count(detector: &AnomalyDetector) -> usize {
    let shingle = if detector.category_field.is_empty() {
        detector.shingle_size.clamp(1, 128)
    } else {
        detector.shingle_size.clamp(1, 8)
    };
    (32 + shingle).min(MAX_REPLAY_WINDOWS)
}

/// Deterministic 22-character URL-safe hash over separator-delimited byte slices.
#[must_use]
pub fn hash_id_parts(parts: &[&[u8]]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
    let (mut h1, mut h2) = (0xcbf2_9ce4_8422_2325u64, 0x8422_2325_cbf2_9ce4u64);
    for part in parts {
        for &b in *part {
            h1 = (h1 ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
            h2 = h2
                .rotate_left(7)
                .wrapping_add(u64::from(b))
                .wrapping_mul(0x9e37_79b9_7f4a_7c15);
        }
        h1 = (h1 ^ 0xff).wrapping_mul(0x0100_0000_01b3);
        h2 = h2
            .rotate_left(13)
            .wrapping_add(0xff)
            .wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }
    let mut bytes = [0u8; 16];
    bytes[..8].copy_from_slice(&h1.to_be_bytes());
    bytes[8..].copy_from_slice(&h2.to_be_bytes());
    let mut out = String::with_capacity(22);
    for chunk in bytes.chunks(3) {
        let n = chunk
            .iter()
            .enumerate()
            .fold(0u32, |a, (i, b)| a | (u32::from(*b) << (16 - 8 * i)));
        out.extend(
            (0..=chunk.len()).map(|i| char::from(ALPHABET[((n >> (18 - 6 * i)) & 63) as usize])),
        );
    }
    out
}

/// Deterministic checkpoint document ID scoped by detector, instance, stream, and entity.
#[must_use]
pub fn deterministic_checkpoint_id(
    detector_id: &str,
    instance_id: &str,
    stream_id: &str,
    entity_key: &str,
) -> String {
    hash_id_parts(&[
        detector_id.as_bytes(),
        instance_id.as_bytes(),
        stream_id.as_bytes(),
        entity_key.as_bytes(),
    ])
}

/// Deterministic fingerprint of model-affecting detector configuration fields.
#[must_use]
pub fn config_fingerprint(detector: &AnomalyDetector) -> String {
    let mut buf = format!(
        "{}|{}|{}|{}|{}|{}",
        detector.time_field,
        detector.indices.join("\x1f"),
        detector.category_field.join("\x1f"),
        detector.detection_interval_minutes,
        detector.window_delay_minutes,
        detector.shingle_size
    );
    buf.push('|');
    buf.push(char::from(b'0' + detector.imputation.to_tag()));
    for feat in detector.features.iter().filter(|f| f.feature_enabled) {
        buf.push('\x1e');
        buf.push_str(&feat.feature_id);
        buf.push(':');
        buf.push_str(&feat.field);
        if let Some(q) = &feat.aggregation_query {
            buf.push(':');
            buf.push_str(&q.to_json_string());
        }
    }
    if let Some(f) = &detector.filter_query {
        buf.push('\x1d');
        buf.push_str(&f.to_json_string());
    }
    hash_id_parts(&[buf.as_bytes()])
}

/// Lifecycle state for an Anomaly Detection task (OpenSearch 3.10.1 compatible).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TaskState {
    /// Task has been created and queued.
    Created,
    /// Task is actively executing.
    Running,
    /// Task finished normally.
    Finished,
    /// Task was explicitly stopped by a caller.
    Stopped,
    /// Task terminated with an error.
    Failed,
}

impl TaskState {
    /// Returns the OpenSearch-compatible uppercase state string.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Created => "CREATED",
            Self::Running => "RUNNING",
            Self::Finished => "FINISHED",
            Self::Stopped => "STOPPED",
            Self::Failed => "FAILED",
        }
    }
}

/// Detector execution mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DetectorType {
    /// Single-entity real-time streaming detector.
    RealTimeSingleEntity,
    /// High-cardinality multi-entity real-time detector (`category_field` set).
    RealTimeMultiEntity,
    /// Historical batch detector (`detection_date_range` set).
    HistoricalSingleEntity,
    /// Historical batch multi-entity detector.
    HistoricalMultiEntity,
}

impl DetectorType {
    /// OpenSearch-compatible detector type name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::RealTimeSingleEntity => "REALTIME_SINGLE_ENTITY",
            Self::RealTimeMultiEntity => "REALTIME_MULTI_ENTITY",
            Self::HistoricalSingleEntity => "HISTORICAL_SINGLE_ENTITY",
            Self::HistoricalMultiEntity => "HISTORICAL_MULTI_ENTITY",
        }
    }
}

/// Time range for historical batch anomaly detection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DetectionDateRange {
    /// Start timestamp in epoch milliseconds (inclusive).
    pub start_time_ms: u64,
    /// End timestamp in epoch milliseconds (exclusive).
    pub end_time_ms: u64,
}

impl DetectionDateRange {
    /// Serializes to OpenSearch JSON representation.
    #[must_use]
    pub fn to_json(self) -> AdJson {
        let mut obj = AdJson::object();
        obj.insert("start_time", AdJson::u64(self.start_time_ms));
        obj.insert("end_time", AdJson::u64(self.end_time_ms));
        obj
    }
}

/// Feature attribute definition inside an anomaly detector.
#[derive(Debug, Clone, PartialEq)]
pub struct FeatureAttribute {
    /// Unique feature identifier.
    pub feature_id: String,
    /// Display name of the feature.
    pub feature_name: String,
    /// Whether this feature is enabled for scoring.
    pub feature_enabled: bool,
    /// Aggregation field hint (e.g., `"cpu_pct"`).
    pub field: String,
    /// Aggregation that computes the feature value for one window, as written in the request.
    pub aggregation_query: Option<AdJson>,
}

impl FeatureAttribute {
    /// Serializes to OpenSearch JSON representation.
    #[must_use]
    pub fn to_json(&self) -> AdJson {
        let mut obj = AdJson::object();
        obj.insert("feature_id", AdJson::string(&self.feature_id));
        obj.insert("feature_name", AdJson::string(&self.feature_name));
        obj.insert("feature_enabled", AdJson::Bool(self.feature_enabled));
        obj.insert("field", AdJson::string(&self.field));
        if let Some(aggregation) = &self.aggregation_query {
            obj.insert("aggregation_query", aggregation.clone());
        }
        obj
    }
}

/// Anomaly detector configuration document.
#[derive(Debug, Clone, PartialEq)]
pub struct AnomalyDetector {
    /// Assigned detector ID.
    pub detector_id: String,
    /// Unique detector name.
    pub name: String,
    /// Human-readable description.
    pub description: String,
    /// Source indices scanned by this detector.
    pub indices: Vec<String>,
    /// Timestamp field name in source indices.
    pub time_field: String,
    /// Optional high-cardinality entity grouping field(s).
    pub category_field: Vec<String>,
    /// Configured features (ordered).
    pub features: Vec<FeatureAttribute>,
    /// Detection interval in minutes (`>= 1`).
    pub detection_interval_minutes: u64,
    /// Window delay in minutes.
    pub window_delay_minutes: u64,
    /// Shingle size (`1..=128`).
    pub shingle_size: usize,
    /// Imputation method for missing intervals.
    pub imputation: ImputationMethod,
    /// Optional custom result index name.
    pub result_index: Option<String>,
    /// Optional date range for historical batch runs.
    pub detection_date_range: Option<DetectionDateRange>,
    /// Last update timestamp in epoch milliseconds.
    pub last_update_time_ms: u64,
    /// Schema version.
    pub schema_version: u64,
    /// Optimistic concurrency sequence number.
    pub seq_no: u64,
    /// Optimistic concurrency primary term.
    pub primary_term: u64,
    /// Whether this detector is currently active (started).
    pub running: bool,
    /// Query that selects the documents of the source indices, as written in the request.
    pub filter_query: Option<AdJson>,
    /// Moment the detector was started last.
    pub enabled_time_ms: Option<u64>,
    /// User who created or last changed the detector; its jobs run with these permissions.
    pub creator: Option<SecurityContext>,
}

impl AnomalyDetector {
    /// Determines the effective [`DetectorType`].
    #[must_use]
    pub fn detector_type(&self) -> DetectorType {
        let multi = !self.category_field.is_empty();
        let hist = self.detection_date_range.is_some();
        match (hist, multi) {
            (false, false) => DetectorType::RealTimeSingleEntity,
            (false, true) => DetectorType::RealTimeMultiEntity,
            (true, false) => DetectorType::HistoricalSingleEntity,
            (true, true) => DetectorType::HistoricalMultiEntity,
        }
    }

    /// Number of enabled features (`>= 1`).
    #[must_use]
    pub fn enabled_feature_count(&self) -> usize {
        self.features
            .iter()
            .filter(|f| f.feature_enabled)
            .count()
            .max(1)
    }

    /// Builds an [`RcfConfig`] matching this detector's mode and feature count.
    #[must_use]
    pub fn rcf_config(&self) -> RcfConfig {
        let nf = self.enabled_feature_count();
        let mut cfg = if self.category_field.is_empty() {
            RcfConfig::single_entity(nf)
        } else {
            RcfConfig::multi_entity(nf)
        };
        if self.category_field.is_empty() {
            cfg.shingle_size = self.shingle_size.clamp(1, 128);
        } else {
            // Keep multi-entity detectors compact by default while respecting explicit small overrides.
            cfg.shingle_size = self.shingle_size.clamp(1, 8);
        }
        cfg.imputation = self.imputation;
        cfg
    }

    /// Serializes detector metadata as OpenSearch JSON.
    #[must_use]
    pub fn to_json(&self) -> AdJson {
        let mut obj = AdJson::object();
        obj.insert("name", AdJson::string(&self.name));
        obj.insert("description", AdJson::string(&self.description));
        obj.insert("time_field", AdJson::string(&self.time_field));
        obj.insert(
            "indices",
            AdJson::Array(self.indices.iter().map(AdJson::string).collect()),
        );
        if !self.category_field.is_empty() {
            obj.insert(
                "category_field",
                AdJson::Array(self.category_field.iter().map(AdJson::string).collect()),
            );
        }
        obj.insert(
            "feature_attributes",
            AdJson::Array(
                self.features
                    .iter()
                    .map(FeatureAttribute::to_json)
                    .collect(),
            ),
        );
        let mut interval_period = AdJson::object();
        interval_period.insert("interval", AdJson::u64(self.detection_interval_minutes));
        interval_period.insert("unit", AdJson::string("Minutes"));
        let mut interval = AdJson::object();
        interval.insert("period", interval_period);
        obj.insert("detection_interval", interval);
        let mut delay_period = AdJson::object();
        delay_period.insert("interval", AdJson::u64(self.window_delay_minutes));
        delay_period.insert("unit", AdJson::string("Minutes"));
        let mut delay = AdJson::object();
        delay.insert("period", delay_period);
        obj.insert("window_delay", delay);
        obj.insert("shingle_size", AdJson::u64(self.shingle_size as u64));
        obj.insert(
            "detector_type",
            AdJson::string(self.detector_type().as_str()),
        );
        obj.insert("schema_version", AdJson::u64(self.schema_version));
        obj.insert("last_update_time", AdJson::u64(self.last_update_time_ms));
        if let Some(ref ri) = self.result_index {
            obj.insert("result_index", AdJson::string(ri));
        }
        if let Some(range) = self.detection_date_range {
            obj.insert("detection_date_range", range.to_json());
        }
        if let Some(filter) = &self.filter_query {
            obj.insert("filter_query", filter.clone());
        }
        obj
    }

    /// Wraps detector metadata in the OpenSearch `_id`/`anomaly_detector` envelope.
    #[must_use]
    pub fn to_envelope_json(&self) -> AdJson {
        let mut obj = AdJson::object();
        obj.insert("_id", AdJson::string(&self.detector_id));
        obj.insert("_version", AdJson::u64(self.seq_no + 1));
        obj.insert("_seq_no", AdJson::u64(self.seq_no));
        obj.insert("_primary_term", AdJson::u64(self.primary_term));
        obj.insert("anomaly_detector", self.to_json());
        obj
    }
}

/// Execution task record for real-time or historical batch detectors.
#[derive(Debug, Clone, PartialEq)]
pub struct AdTask {
    /// Task identifier.
    pub task_id: String,
    /// Owning detector ID.
    pub detector_id: String,
    /// Current lifecycle state.
    pub state: TaskState,
    /// Task type string (e.g., `"REALTIME_HC_DETECTOR"`, `"HISTORICAL_SINGLE_ENTITY"`).
    pub task_type: String,
    /// Whether this is the latest task for the detector.
    pub is_latest: bool,
    /// Execution start time in epoch ms.
    pub execution_start_time_ms: u64,
    /// Execution end time in epoch ms (if completed/stopped/failed).
    pub execution_end_time_ms: Option<u64>,
    /// Optional historical date range.
    pub detection_date_range: Option<DetectionDateRange>,
    /// Number of anomaly result documents written by this task.
    pub results_written: u64,
    /// Start of the next window of a historical task that has not been scored yet.
    pub current_piece_ms: Option<u64>,
    /// Error message when `state == TaskState::Failed`.
    pub error: Option<String>,
}

impl AdTask {
    /// Serializes task metadata to OpenSearch JSON.
    #[must_use]
    pub fn to_json(&self) -> AdJson {
        let mut obj = AdJson::object();
        obj.insert("task_id", AdJson::string(&self.task_id));
        obj.insert("detector_id", AdJson::string(&self.detector_id));
        obj.insert("state", AdJson::string(self.state.as_str()));
        obj.insert("task_type", AdJson::string(&self.task_type));
        obj.insert("is_latest", AdJson::Bool(self.is_latest));
        obj.insert(
            "execution_start_time",
            AdJson::u64(self.execution_start_time_ms),
        );
        if let Some(end) = self.execution_end_time_ms {
            obj.insert("execution_end_time", AdJson::u64(end));
        }
        if let Some(range) = self.detection_date_range {
            obj.insert("detection_date_range", range.to_json());
        }
        obj.insert("results_written", AdJson::u64(self.results_written));
        if let Some(piece) = self.current_piece_ms {
            obj.insert("current_piece", AdJson::u64(piece));
        }
        if let Some(ref err) = self.error {
            obj.insert("error", AdJson::string(err));
        }
        obj
    }
}

/// Persisted anomaly result document returned by `results/_search` and `_topAnomalies`.
#[derive(Debug, Clone, PartialEq)]
pub struct AnomalyResultRecord {
    /// Detector ID that emitted this result.
    pub detector_id: String,
    /// Task ID associated with this run.
    pub task_id: Option<String>,
    /// Stream ID identifying this learning history (`task_id` for historical, random for RT).
    pub stream_id: String,
    /// Optional entity key (for multi-entity detectors, serialized for clients).
    pub entity: Option<String>,
    /// Unambiguous key used for deterministic result document IDs (not serialized).
    pub entity_key: Option<String>,
    /// Result index name.
    pub result_index: String,
    /// Window start timestamp in epoch ms.
    pub data_start_time_ms: u64,
    /// Window end timestamp in epoch ms.
    pub data_end_time_ms: u64,
    /// Raw RCF CoDisp anomaly score.
    pub anomaly_score: f64,
    /// Calibrated anomaly grade in `[0.0, 1.0]`.
    pub anomaly_grade: f64,
    /// Model confidence in `[0.0, 1.0]`.
    pub confidence: f64,
    /// Raw observed feature values.
    pub feature_values: Vec<f64>,
    /// Baseline expected values per feature.
    pub expected_values: Vec<f64>,
    /// Feature attribution weights.
    pub attribution: Vec<f64>,
    /// Immutable `(feature_id, feature_name)` captured when scoring.
    pub feature_meta: Vec<(String, String)>,
    /// Immutable category field names captured when scoring.
    pub category_fields: Vec<String>,
}

impl AnomalyResultRecord {
    /// Serializes to OpenSearch anomaly result document JSON.
    #[must_use]
    pub fn to_json(&self) -> AdJson {
        let mut obj = AdJson::object();
        obj.insert("detector_id", AdJson::string(&self.detector_id));
        if let Some(ref tid) = self.task_id {
            obj.insert("task_id", AdJson::string(tid));
        }
        if let Some(ref entity) = self.entity {
            let mut e = AdJson::object();
            e.insert("value", AdJson::string(entity));
            obj.insert("entity", AdJson::Array(vec![e]));
        }
        obj.insert("data_start_time", AdJson::u64(self.data_start_time_ms));
        obj.insert("data_end_time", AdJson::u64(self.data_end_time_ms));
        obj.insert("anomaly_score", AdJson::f64(self.anomaly_score));
        obj.insert("anomaly_grade", AdJson::f64(self.anomaly_grade));
        obj.insert("confidence", AdJson::f64(self.confidence));
        obj.insert(
            "feature_data",
            AdJson::Array(
                self.feature_values
                    .iter()
                    .copied()
                    .map(AdJson::f64)
                    .collect(),
            ),
        );
        obj.insert(
            "expected_values",
            AdJson::Array(
                self.expected_values
                    .iter()
                    .copied()
                    .map(AdJson::f64)
                    .collect(),
            ),
        );
        obj.insert(
            "attribution",
            AdJson::Array(self.attribution.iter().copied().map(AdJson::f64).collect()),
        );
        obj
    }
}

struct EntityEntry {
    forest: RandomCutForest,
    last_access_tick: u64,
    last_window_end_ms: Option<u64>,
    last_checkpoint_ms: Option<u64>,
    last_checkpoint_attempt_ms: Option<u64>,
    dirty: bool,
    tracked_bytes: usize,
    reservation: MemoryReservation,
}

/// Prepared model for one entity scored outside the engine lock.
pub struct PreparedEntity {
    /// Unambiguous entity cache key.
    pub entity_key: String,
    forest: RandomCutForest,
    last_window_end_ms: Option<u64>,
    last_checkpoint_ms: Option<u64>,
    last_checkpoint_attempt_ms: Option<u64>,
    dirty: bool,
    tracked_bytes: usize,
    reservation: MemoryReservation,
}

impl PreparedEntity {
    /// Cursor of the last window already folded into this model.
    #[must_use]
    pub const fn last_window_end_ms(&self) -> Option<u64> {
        self.last_window_end_ms
    }

    /// Folds one replay observation without emitting results, skipping windows `<= cursor`.
    pub fn learn_replay_window(
        &mut self,
        window_end_ms: u64,
        values: &[f64],
    ) -> Result<(), String> {
        if self
            .last_window_end_ms
            .is_some_and(|last| last >= window_end_ms)
        {
            return Ok(());
        }
        let _ = self.forest.process(values);
        let new_est = self.forest.estimated_bytes();
        if new_est > self.tracked_bytes {
            let delta = new_est - self.tracked_bytes;
            self.reservation
                .try_grow_no_reclaim(delta as u64)
                .map_err(|e| format!("circuit breaker refused replay growth: {e}"))?;
            self.tracked_bytes = new_est;
        }
        self.last_window_end_ms = Some(window_end_ms);
        Ok(())
    }

    fn process_scored(
        &mut self,
        window_end_ms: u64,
        values: &[f64],
    ) -> Result<AnomalyResult, String> {
        let res = self.forest.process(values);
        let new_est = self.forest.estimated_bytes();
        if new_est > self.tracked_bytes {
            let delta = new_est - self.tracked_bytes;
            self.reservation
                .try_grow_no_reclaim(delta as u64)
                .map_err(|e| format!("circuit breaker refused model growth: {e}"))?;
            self.tracked_bytes = new_est;
        }
        self.last_window_end_ms = Some(window_end_ms);
        self.dirty = true;
        Ok(res)
    }
}

/// Immutable detector/task snapshot carried through prepare -> score -> write -> commit.
#[derive(Debug, Clone)]
pub struct BatchMeta {
    /// Detector ID.
    pub detector_id: String,
    /// Instance ID of the detector stream.
    pub instance_id: String,
    /// Stream ID (`task_id` for historical, random for real-time).
    pub stream_id: String,
    /// Owning task ID.
    pub task_id: Option<String>,
    /// Whether this batch belongs to a historical analysis.
    pub is_historical: bool,
    /// Run stamp verified on commit.
    pub stamp: DetectorRunStamp,
    /// Target result index.
    pub result_index: String,
    /// Immutable `(feature_id, feature_name)` pairs.
    pub feature_meta: Vec<(String, String)>,
    /// Immutable category field names.
    pub category_fields: Vec<String>,
    /// Model configuration captured before scoring.
    pub rcf_config: RcfConfig,
    /// Model configuration fingerprint.
    pub config_fingerprint: String,
    /// Hot entities already refused by the breaker during preparation.
    pub refused_keys: BTreeSet<String>,
}

/// Self-contained scored batch ready to write and commit atomically.
pub struct OwnedBatch {
    /// Immutable metadata captured before scoring.
    pub meta: BatchMeta,
    /// Cursor before this batch (historical only).
    pub start_cursor: Option<u64>,
    /// End of the last window covered by this batch.
    pub next_window_end_ms: u64,
    /// End of the historical range (0 for real-time).
    pub end_time_ms: u64,
    /// Computed result records awaiting durable write.
    pub records: Vec<AnomalyResultRecord>,
    /// Updated entity models to install on commit.
    pub models: Vec<PreparedEntity>,
    /// Entities skipped due to breaker refusal or cache overflow.
    pub skipped: u64,
    /// Partial-search or breaker warning to keep on the owning task.
    pub error: Option<String>,
}

/// Reserves breaker budget before constructing or decoding an entity forest.
fn allocate_forest_reserved(
    breaker: &CircuitBreakerRegistry,
    config: &RcfConfig,
    checkpoint: Option<&[u8]>,
) -> Result<(RandomCutForest, usize, MemoryReservation), String> {
    let est = match checkpoint {
        Some(bytes) => {
            if bytes.len() > RandomCutForest::max_checkpoint_bytes(config) {
                return Err("checkpoint exceeds maximum byte size for detector config".to_owned());
            }
            bytes
                .len()
                .max(RandomCutForest::estimated_initial_bytes(config))
        }
        None => RandomCutForest::estimated_initial_bytes(config),
    };
    let mut reservation = breaker
        .reserve(BreakerKind::Request, est as u64)
        .map_err(|e| format!("circuit breaker refused model allocation: {e}"))?;
    let forest = match checkpoint {
        Some(bytes) => RandomCutForest::from_checkpoint_bytes_for_config(bytes, config)?,
        None => RandomCutForest::new(config.clone())?,
    };
    let actual = forest.estimated_bytes();
    if actual > est {
        reservation
            .try_grow_no_reclaim((actual - est) as u64)
            .map_err(|e| format!("circuit breaker refused model growth: {e}"))?;
    }
    Ok((forest, actual.max(est), reservation))
}

/// Bounded LRU multi-entity RCF model cache enforced by [`CircuitBreakerRegistry`].
pub struct MultiEntityCache {
    max_memory_bytes: usize,
    max_hot_entities: usize,
    breaker: Arc<CircuitBreakerRegistry>,
    entries: HashMap<String, EntityEntry>,
    total_tracked_bytes: usize,
    access_tick: u64,
    evictions: u64,
}

impl std::fmt::Debug for MultiEntityCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MultiEntityCache")
            .field("hot_entities", &self.entries.len())
            .field("total_tracked_bytes", &self.total_tracked_bytes)
            .field("max_memory_bytes", &self.max_memory_bytes)
            .field("evictions", &self.evictions)
            .finish()
    }
}

impl MultiEntityCache {
    /// Creates a new bounded multi-entity cache with `max_memory_bytes` cap.
    #[must_use]
    pub fn new(
        max_memory_bytes: usize,
        max_hot_entities: usize,
        breaker: Arc<CircuitBreakerRegistry>,
    ) -> Self {
        Self {
            max_memory_bytes,
            max_hot_entities,
            breaker,
            entries: HashMap::new(),
            total_tracked_bytes: 0,
            access_tick: 0,
            evictions: 0,
        }
    }

    /// Number of live in-memory entity forests.
    #[must_use]
    pub fn hot_entity_count(&self) -> usize {
        self.entries.len()
    }

    /// Observations that the most trained hot entity has taken in.
    #[must_use]
    pub fn max_observations(&self) -> u64 {
        self.entries
            .values()
            .map(|entry| entry.forest.observations())
            .max()
            .unwrap_or(0)
    }

    /// Current tracked RAM footprint of all hot entity forests in bytes.
    #[must_use]
    pub const fn tracked_bytes(&self) -> usize {
        self.total_tracked_bytes
    }

    /// Total number of LRU evictions performed.
    #[must_use]
    pub const fn evictions(&self) -> u64 {
        self.evictions
    }

    /// Maximum allowed hot memory bytes.
    #[must_use]
    pub const fn max_memory_bytes(&self) -> usize {
        self.max_memory_bytes
    }

    /// Processes an observation for `entity_key`, reserving breaker budget before allocation.
    pub fn process_entity(
        &mut self,
        entity_key: &str,
        config: &RcfConfig,
        values: &[f64],
    ) -> Result<AnomalyResult, String> {
        let pinned = BTreeSet::new();
        self.access_tick += 1;
        let tick = self.access_tick;
        if !self.entries.contains_key(entity_key) {
            let est = RandomCutForest::estimated_initial_bytes(config);
            self.ensure_capacity_pinned(est, &pinned, Some(entity_key));
            let (forest, tracked_bytes, reservation) =
                allocate_forest_reserved(&self.breaker, config, None).or_else(|e| {
                    if self.entries.is_empty() {
                        Err(e)
                    } else {
                        self.ensure_capacity_pinned(
                            self.max_memory_bytes,
                            &pinned,
                            Some(entity_key),
                        );
                        allocate_forest_reserved(&self.breaker, config, None)
                    }
                })?;
            if self.total_tracked_bytes.saturating_add(tracked_bytes) > self.max_memory_bytes {
                self.ensure_capacity_pinned(tracked_bytes, &pinned, Some(entity_key));
            }
            self.total_tracked_bytes += tracked_bytes;
            self.entries.insert(
                entity_key.to_owned(),
                EntityEntry {
                    forest,
                    last_access_tick: tick,
                    last_window_end_ms: None,
                    last_checkpoint_ms: None,
                    last_checkpoint_attempt_ms: None,
                    dirty: false,
                    tracked_bytes,
                    reservation,
                },
            );
        }
        let entry = self
            .entries
            .get_mut(entity_key)
            .ok_or_else(|| "entity missing after insert".to_owned())?;
        entry.last_access_tick = tick;
        let result = entry.forest.process(values);
        let new_est = entry.forest.estimated_bytes();
        if new_est > entry.tracked_bytes {
            let delta = new_est - entry.tracked_bytes;
            if entry.reservation.try_grow_no_reclaim(delta as u64).is_err() {
                if let Some(removed) = self.entries.remove(entity_key) {
                    self.total_tracked_bytes = self
                        .total_tracked_bytes
                        .saturating_sub(removed.tracked_bytes);
                    self.evictions += 1;
                }
                return Err("circuit breaker refused model growth".to_owned());
            }
            self.total_tracked_bytes += delta;
            entry.tracked_bytes = new_est;
        }
        entry.dirty = true;
        if self.total_tracked_bytes > self.max_memory_bytes {
            self.ensure_capacity_pinned(0, &pinned, Some(entity_key));
        }
        Ok(result)
    }

    fn insert_prepared_pinned_at(
        &mut self,
        prepared: PreparedEntity,
        pinned: &BTreeSet<String>,
        tick: u64,
    ) -> bool {
        if let Some(old) = self.entries.remove(&prepared.entity_key) {
            self.total_tracked_bytes = self.total_tracked_bytes.saturating_sub(old.tracked_bytes);
        }
        self.ensure_capacity_pinned(prepared.tracked_bytes, pinned, Some(&prepared.entity_key));
        let fits = self
            .total_tracked_bytes
            .saturating_add(prepared.tracked_bytes)
            <= self.max_memory_bytes
            && self.entries.len() < self.max_hot_entities;
        if !fits {
            return false;
        }
        self.total_tracked_bytes += prepared.tracked_bytes;
        self.entries.insert(
            prepared.entity_key,
            EntityEntry {
                forest: prepared.forest,
                last_access_tick: tick,
                last_window_end_ms: prepared.last_window_end_ms,
                last_checkpoint_ms: prepared.last_checkpoint_ms,
                last_checkpoint_attempt_ms: prepared.last_checkpoint_attempt_ms,
                dirty: prepared.dirty,
                tracked_bytes: prepared.tracked_bytes,
                reservation: prepared.reservation,
            },
        );
        true
    }

    fn ensure_capacity_pinned(
        &mut self,
        needed_bytes: usize,
        pinned: &BTreeSet<String>,
        exclude_key: Option<&str>,
    ) {
        while !self.entries.is_empty()
            && (self.total_tracked_bytes.saturating_add(needed_bytes) > self.max_memory_bytes
                || self.entries.len() >= self.max_hot_entities)
        {
            let victim = self
                .entries
                .iter()
                .filter(|(k, _)| exclude_key != Some(k.as_str()) && !pinned.contains(k.as_str()))
                .min_by_key(|(_, entry)| entry.last_access_tick)
                .map(|(k, _)| k.clone());
            let Some(victim_key) = victim else {
                break;
            };
            if let Some(removed) = self.entries.remove(&victim_key) {
                self.total_tracked_bytes = self
                    .total_tracked_bytes
                    .saturating_sub(removed.tracked_bytes);
                self.evictions += 1;
            }
        }
    }
}

struct DetectorState {
    detector: AnomalyDetector,
    cache: MultiEntityCache,
    /// Separate per-task caches for historical analyses keyed by `task_id` (`stream_id`).
    historical_caches: BTreeMap<String, MultiEntityCache>,
    /// Shared monotonic access clock across RT and historical caches for fair LRU eviction.
    shared_access_tick: u64,
    /// End of the last window the detector has seen; the next one starts there.
    last_window_end_ms: Option<u64>,
    last_checkpoint_time_ms: Option<u64>,
    last_checkpoint_error: Option<String>,
    /// Cumulative entities skipped in real-time windows due to breaker refusal or cache overflow.
    breaker_refused_count: u64,
}

impl DetectorState {
    fn total_tracked_bytes(&self) -> usize {
        self.cache.total_tracked_bytes
            + self
                .historical_caches
                .values()
                .map(|c| c.total_tracked_bytes)
                .sum::<usize>()
    }

    fn total_hot_entities(&self) -> usize {
        self.cache.entries.len()
            + self
                .historical_caches
                .values()
                .map(|c| c.entries.len())
                .sum::<usize>()
    }

    /// Evicts oldest unpinned entries across both RT and historical caches using the shared clock.
    fn enforce_shared_bound(
        &mut self,
        max_bytes: usize,
        max_entities: usize,
        pinned_task: Option<&str>,
        pinned: &BTreeSet<String>,
    ) {
        while self.total_tracked_bytes() > max_bytes || self.total_hot_entities() > max_entities {
            let mut oldest: Option<(u64, Option<String>, String)> = None;
            for (k, e) in &self.cache.entries {
                if pinned_task.is_none() && pinned.contains(k) {
                    continue;
                }
                if oldest.as_ref().is_none_or(|o| e.last_access_tick < o.0) {
                    oldest = Some((e.last_access_tick, None, k.clone()));
                }
            }
            for (tid, cache) in &self.historical_caches {
                for (k, e) in &cache.entries {
                    if pinned_task == Some(tid.as_str()) && pinned.contains(k) {
                        continue;
                    }
                    if oldest.as_ref().is_none_or(|o| e.last_access_tick < o.0) {
                        oldest = Some((e.last_access_tick, Some(tid.clone()), k.clone()));
                    }
                }
            }
            let Some((_, task_opt, key)) = oldest else {
                break;
            };
            let target = match task_opt {
                None => &mut self.cache,
                Some(ref tid) => match self.historical_caches.get_mut(tid) {
                    Some(c) => c,
                    None => break,
                },
            };
            if let Some(removed) = target.entries.remove(&key) {
                target.total_tracked_bytes = target
                    .total_tracked_bytes
                    .saturating_sub(removed.tracked_bytes);
                target.evictions += 1;
            }
        }
    }
}

/// Checkpoint loaded from `.opendistro-anomaly-checkpoints`.
#[derive(Debug, Clone)]
pub struct LoadedCheckpoint {
    /// Stored detector ID (validated against requested ID).
    pub detector_id: String,
    /// Stored detector instance ID (validated against requested ID).
    pub instance_id: String,
    /// Stored stream ID (validated against requested ID).
    pub stream_id: String,
    /// Stored entity key (validated against requested key).
    pub entity_key: String,
    /// Raw base64-encoded RCF payload (checked against `max_checkpoint_base64_len` before decode).
    pub model_b64: String,
    /// Last window end already folded into this entity model.
    pub last_window_end_ms: u64,
    /// Checkpoint document schema version.
    pub schema_version: u32,
    /// Model-affecting detector configuration fingerprint.
    pub config_fingerprint: String,
}

/// One checkpoint write request built from a dirty hot entity model.
/// Checkpoints use strict `version_type=external` with `version = last_window_end_ms.max(1)` so a
/// late flush from an old manager cannot overwrite a newer or equal cursor (first model stays);
/// changed configurations and new instances always rotate `stream_id`/`instance_id` and therefore
/// use a new document ID.
#[derive(Debug, Clone)]
pub struct CheckpointWriteItem {
    /// Deterministic document ID.
    pub doc_id: String,
    /// Detector ID.
    pub detector_id: String,
    /// Detector instance ID.
    pub instance_id: String,
    /// Stream ID.
    pub stream_id: String,
    /// Entity cache key.
    pub entity_key: String,
    /// Configuration fingerprint.
    pub config_fingerprint: String,
    /// Last window end folded into this model.
    pub last_window_end_ms: u64,
    /// Write timestamp in epoch ms.
    pub updated_time_ms: u64,
    /// Raw RCF binary bytes.
    pub model_bytes: Vec<u8>,
}

/// Result of attempting to write one checkpoint document.
#[derive(Debug, Clone)]
pub enum CheckpointSaveOutcome {
    /// Saved (last-writer-wins).
    Saved,
    /// Failed transiently or permanently (never blocks detection).
    Failed(String),
}

/// Durable best-effort store for entity RCF checkpoints.
pub trait AdCheckpointStore: Send + Sync {
    /// Reads checkpoints for `doc_ids` in matching order; any read error must return `Err`.
    fn mget(&self, doc_ids: &[String]) -> Result<Vec<Option<LoadedCheckpoint>>, String>;

    /// Writes `items` best-effort and returns one outcome per item in matching order.
    fn save_batch(&self, items: &[CheckpointWriteItem]) -> Vec<CheckpointSaveOutcome>;

    /// Like [`Self::save_batch`], bounding remote request waits to `deadline` when set.
    fn save_batch_until(
        &self,
        items: &[CheckpointWriteItem],
        _deadline: Option<std::time::Instant>,
    ) -> Vec<CheckpointSaveOutcome> {
        self.save_batch(items)
    }

    /// Best-effort deletion of all checkpoints belonging to `detector_id`.
    fn delete_for_detector(&self, _detector_id: &str) {}
}

/// Durable home of anomaly results, for example an index of the node.
pub trait AdResultStore: Send + Sync {
    /// Writes one result.
    fn store(&self, record: &AnomalyResultRecord);

    /// Writes a batch of results with `create_only` semantics; `409` counts as done.
    fn store_batch(&self, records: &[AnomalyResultRecord]) -> Result<(), String> {
        for record in records {
            self.store(record);
        }
        Ok(())
    }

    /// Runs `body` as a search over the result indices `expression` with the rights of `sec` and
    /// returns the answer of the node as JSON text; `None` when the store cannot search.
    fn search_raw(
        &self,
        _expression: &str,
        _body: &str,
        _sec: &SecurityContext,
    ) -> Option<Result<String, (u16, String)>> {
        None
    }
}

/// A real-time detector that the node has to run, with the end of its last window.
#[derive(Debug, Clone)]
pub struct RealtimeJob {
    /// The detector.
    pub detector: AnomalyDetector,
    /// End of the last window; `None` before the first run.
    pub last_window_end_ms: Option<u64>,
}

/// One entity observation extracted from a search aggregation bucket.
#[derive(Debug, Clone)]
pub struct EntityObservation {
    /// Unambiguous key used for the RCF model cache and deterministic result document IDs.
    pub key: String,
    /// Display value written to the result document's `entity` field (`None` for single-entity).
    pub display: Option<String>,
    /// Observed feature values for the window.
    pub values: Vec<f64>,
}

/// One historical window `(start_ms, end_ms, observations)`.
pub type HistoricalWindow = (u64, u64, Vec<EntityObservation>);

/// A real-time detector paired with its run stamp captured under a single lock.
#[derive(Debug, Clone)]
pub struct RealtimeJobSnapshot {
    /// The detector and its last window end.
    pub job: RealtimeJob,
    /// Identity and cursor snapshot captured atomically with `job`.
    pub stamp: DetectorRunStamp,
}

/// A historical task and detector paired with its run stamp captured under a single lock.
#[derive(Debug, Clone)]
pub struct HistoricalJobSnapshot {
    /// Running historical task.
    pub task: AdTask,
    /// Detector configuration.
    pub detector: AnomalyDetector,
    /// Identity and cursor snapshot captured atomically with `task` and `detector`.
    pub stamp: DetectorRunStamp,
}

/// In-memory identity and cursor snapshot of a detector observed when a job round starts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DetectorRunStamp {
    /// In-memory generation assigned when the detector was created or replaced.
    pub generation: u64,
    /// Optimistic concurrency sequence number.
    pub seq_no: u64,
    /// Optimistic concurrency primary term.
    pub primary_term: u64,
    /// Timestamp when the real-time detector was last started.
    pub enabled_time_ms: Option<u64>,
    /// Last configuration update timestamp.
    pub last_update_time_ms: u64,
    /// Latest task ID recorded for this detector.
    pub latest_task_id: Option<String>,
    /// End timestamp of the last recorded real-time window.
    pub last_window_end_ms: Option<u64>,
}

struct AdEngineInner {
    detectors: BTreeMap<String, DetectorState>,
    detector_generations: BTreeMap<String, u64>,
    detector_instances: BTreeMap<String, String>,
    detector_streams: BTreeMap<String, String>,
    /// Detectors whose `(instance_id, stream_id)` is confirmed persisted in plugin state.
    persisted_identities: BTreeSet<String>,
    next_generation: u64,
    tasks: BTreeMap<String, AdTask>,
    /// Historical tasks actively started on this process (never resumed after restart/takeover).
    active_historical: BTreeSet<String>,
    has_result_store: bool,
    results: Vec<AnomalyResultRecord>,
    total_anomalies_detected: u64,
    total_windows_processed: u64,
}

/// Thread-safe Anomaly Detection engine orchestrating detectors, RCF caches, tasks,
/// stored results, and virtual-bucket job scheduling.
pub struct AdEngine {
    inner: RwLock<AdEngineInner>,
    breaker: Arc<CircuitBreakerRegistry>,
    scheduler: Option<Arc<DistributedJobScheduler>>,
    next_id: AtomicU64,
    clock_ms: Mutex<u64>,
    real_clock: Option<Arc<dyn QuorixClock>>,
    result_store: RwLock<Option<Arc<dyn AdResultStore>>>,
    checkpoint_store: RwLock<Option<Arc<dyn AdCheckpointStore>>>,
    max_memory_bytes: usize,
    max_hot_entities: usize,
}

impl std::fmt::Debug for AdEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let count = self
            .inner
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .detectors
            .len();
        f.debug_struct("AdEngine")
            .field("detectors", &count)
            .field("max_memory_bytes", &self.max_memory_bytes)
            .finish()
    }
}

impl Default for AdEngine {
    fn default() -> Self {
        Self::new_in_memory()
    }
}

impl AdEngine {
    /// Creates an in-memory [`AdEngine`] with a `128 MiB` circuit-breaker budget.
    #[must_use]
    pub fn new_in_memory() -> Self {
        let limit = (DEFAULT_MULTI_ENTITY_MEMORY_CAP_BYTES * 2) as u64;
        let limits = BreakerLimits {
            parent: limit * 2,
            request: limit,
            in_flight_requests: limit,
            fielddata: limit,
            knn: limit,
            script: limit,
        };
        let breaker = Arc::new(CircuitBreakerRegistry::from_limits(limits));
        Self::with_dependencies(
            breaker,
            None,
            DEFAULT_MULTI_ENTITY_MEMORY_CAP_BYTES,
            DEFAULT_MAX_HOT_ENTITIES,
        )
    }

    /// Creates an [`AdEngine`] wired to a caller-supplied [`CircuitBreakerRegistry`]
    /// and optional [`DistributedJobScheduler`].
    #[must_use]
    pub fn with_dependencies(
        breaker: Arc<CircuitBreakerRegistry>,
        scheduler: Option<Arc<DistributedJobScheduler>>,
        max_memory_bytes: usize,
        max_hot_entities: usize,
    ) -> Self {
        Self {
            inner: RwLock::new(AdEngineInner {
                detectors: BTreeMap::new(),
                detector_generations: BTreeMap::new(),
                detector_instances: BTreeMap::new(),
                detector_streams: BTreeMap::new(),
                persisted_identities: BTreeSet::new(),
                next_generation: 0,
                tasks: BTreeMap::new(),
                active_historical: BTreeSet::new(),
                has_result_store: false,
                results: Vec::new(),
                total_anomalies_detected: 0,
                total_windows_processed: 0,
            }),
            breaker,
            scheduler,
            next_id: AtomicU64::new(1),
            clock_ms: Mutex::new(1_700_000_000_000),
            real_clock: None,
            result_store: RwLock::new(None),
            checkpoint_store: RwLock::new(None),
            max_memory_bytes,
            max_hot_entities,
        }
    }

    /// Makes the engine read the time from `clock` instead of counting up from a fixed start.
    #[must_use]
    pub fn with_clock(mut self, clock: Arc<dyn QuorixClock>) -> Self {
        self.real_clock = Some(clock);
        self
    }

    /// Installs the durable store of results.
    pub fn set_result_store(&self, store: Arc<dyn AdResultStore>) {
        self.inner
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .has_result_store = true;
        *self
            .result_store
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(store);
    }

    /// Returns the installed result store, if any.
    #[must_use]
    pub fn result_store(&self) -> Option<Arc<dyn AdResultStore>> {
        self.result_store
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    /// Installs the durable best-effort checkpoint store.
    pub fn set_checkpoint_store(&self, store: Arc<dyn AdCheckpointStore>) {
        *self
            .checkpoint_store
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(store);
    }

    /// Returns the installed checkpoint store, if any.
    #[must_use]
    pub fn checkpoint_store(&self) -> Option<Arc<dyn AdCheckpointStore>> {
        self.checkpoint_store
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    fn detector_stamp_locked(inner: &AdEngineInner, detector_id: &str) -> Option<DetectorRunStamp> {
        let state = inner.detectors.get(detector_id)?;
        let generation = inner
            .detector_generations
            .get(detector_id)
            .copied()
            .unwrap_or(0);
        let latest_task_id = inner
            .tasks
            .values()
            .find(|t| {
                t.detector_id == detector_id && t.is_latest && t.detection_date_range.is_none()
            })
            .map(|t| t.task_id.clone());
        Some(DetectorRunStamp {
            generation,
            seq_no: state.detector.seq_no,
            primary_term: state.detector.primary_term,
            enabled_time_ms: state.detector.enabled_time_ms,
            last_update_time_ms: state.detector.last_update_time_ms,
            latest_task_id,
            last_window_end_ms: state.last_window_end_ms,
        })
    }

    /// Running real-time detectors paired with their run stamp from a single lock acquisition.
    #[must_use]
    pub fn realtime_job_snapshots(&self) -> Vec<RealtimeJobSnapshot> {
        let inner = self
            .inner
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        inner
            .detectors
            .values()
            .filter(|state| state.detector.running && state.detector.detection_date_range.is_none())
            .filter_map(|state| {
                let stamp = Self::detector_stamp_locked(&inner, &state.detector.detector_id)?;
                Some(RealtimeJobSnapshot {
                    job: RealtimeJob {
                        detector: state.detector.clone(),
                        last_window_end_ms: state.last_window_end_ms,
                    },
                    stamp,
                })
            })
            .collect()
    }

    /// Running historical tasks paired with their detector and run stamp from a single lock
    /// acquisition.
    #[must_use]
    pub fn historical_job_snapshots(&self) -> Vec<HistoricalJobSnapshot> {
        let inner = self
            .inner
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        inner
            .tasks
            .values()
            .filter(|task| task.state == TaskState::Running && task.detection_date_range.is_some())
            .filter_map(|task| {
                let state = inner.detectors.get(&task.detector_id)?;
                let stamp = Self::detector_stamp_locked(&inner, &task.detector_id)?;
                Some(HistoricalJobSnapshot {
                    task: task.clone(),
                    detector: state.detector.clone(),
                    stamp,
                })
            })
            .collect()
    }

    /// Ends a task with `state` and, for a failure, the reason.
    pub fn finish_task(&self, task_id: &str, state: TaskState, error: Option<String>) {
        let now = self.now_ms();
        let mut inner = self
            .inner
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        Self::finish_task_locked(&mut inner, task_id, state, error, now);
    }

    /// Records a failure on the latest task of `detector_id` matching `is_historical`.
    pub fn note_task_error(&self, detector_id: &str, is_historical: bool, error: Option<String>) {
        for task in self
            .inner
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .tasks
            .values_mut()
        {
            if task.detector_id == detector_id
                && task.is_latest
                && task.detection_date_range.is_some() == is_historical
            {
                task.error.clone_from(&error);
            }
        }
    }

    /// Returns the shared circuit breaker registry.
    #[must_use]
    pub fn circuit_breaker(&self) -> Arc<CircuitBreakerRegistry> {
        Arc::clone(&self.breaker)
    }

    /// Returns the current engine clock in epoch milliseconds.
    #[must_use]
    pub fn now_ms(&self) -> u64 {
        if let Some(clock) = &self.real_clock {
            return clock.now_unix_ms();
        }
        let mut guard = self
            .clock_ms
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *guard += 1;
        *guard
    }

    /// Creates a new detector and returns its persisted metadata.
    pub fn create_detector(
        &self,
        mut detector: AnomalyDetector,
    ) -> Result<AnomalyDetector, String> {
        validate_detector(&detector)?;
        let now = self.now_ms();
        let mut inner = self
            .inner
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if inner
            .detectors
            .values()
            .any(|s| s.detector.name == detector.name)
        {
            return Err(format!(
                "Cannot create anomaly detector with name [{}] as it's already used by another detector",
                detector.name
            ));
        }
        let id = if detector.detector_id.is_empty() {
            random_id()
        } else {
            detector.detector_id.clone()
        };
        detector.detector_id = id.clone();
        detector.last_update_time_ms = now;
        detector.seq_no = 0;
        detector.primary_term = 1;
        detector.running = false;
        let cache = MultiEntityCache::new(
            self.max_memory_bytes,
            self.max_hot_entities,
            Arc::clone(&self.breaker),
        );
        inner.next_generation = inner.next_generation.wrapping_add(1).max(1);
        let generation = inner.next_generation;
        inner.detector_generations.insert(id.clone(), generation);
        inner.detector_instances.insert(id.clone(), random_id());
        inner.detector_streams.insert(id.clone(), random_id());
        inner.detectors.insert(
            id,
            DetectorState {
                detector: detector.clone(),
                cache,
                historical_caches: BTreeMap::new(),
                shared_access_tick: 0,
                last_window_end_ms: None,
                last_checkpoint_time_ms: None,
                last_checkpoint_error: None,
                breaker_refused_count: 0,
            },
        );
        Ok(detector)
    }

    /// Returns the in-memory generation assigned when `detector_id` was created or replaced.
    #[must_use]
    pub fn detector_generation(&self, detector_id: &str) -> Option<u64> {
        self.inner
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .detector_generations
            .get(detector_id)
            .copied()
    }

    /// Returns the generation, version metadata, latest task ID, and window cursor of
    /// `detector_id`.
    #[must_use]
    pub fn detector_run_stamp(&self, detector_id: &str) -> Option<DetectorRunStamp> {
        let inner = self
            .inner
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        Self::detector_stamp_locked(&inner, detector_id)
    }

    /// Fetches a detector by ID.
    #[must_use]
    pub fn get_detector(&self, detector_id: &str) -> Option<AnomalyDetector> {
        self.inner
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .detectors
            .get(detector_id)
            .map(|s| s.detector.clone())
    }

    /// Lists all registered detectors sorted by ID.
    #[must_use]
    pub fn list_detectors(&self) -> Vec<AnomalyDetector> {
        self.inner
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .detectors
            .values()
            .map(|s| s.detector.clone())
            .collect()
    }

    /// Updates an existing detector definition.
    pub fn update_detector(
        &self,
        detector_id: &str,
        mut updated: AnomalyDetector,
    ) -> Result<AnomalyDetector, String> {
        validate_detector(&updated)?;
        let now = self.now_ms();
        let mut inner = self
            .inner
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if inner
            .detectors
            .get(detector_id)
            .ok_or_else(|| format!("Can't find detector with id: {detector_id}"))?
            .detector
            .running
        {
            return Err(format!("Job is running: {detector_id}"));
        }
        if inner.tasks.values().any(|t| {
            t.detector_id == detector_id
                && t.detection_date_range.is_some()
                && t.state == TaskState::Running
        }) {
            return Err("Historical is running".to_owned());
        }
        let state = inner
            .detectors
            .get_mut(detector_id)
            .ok_or_else(|| format!("Can't find detector with id: {detector_id}"))?;
        updated.detector_id = detector_id.to_owned();
        updated.last_update_time_ms = now;
        updated.seq_no = state.detector.seq_no + 1;
        updated.primary_term = state.detector.primary_term;
        updated.running = state.detector.running;
        state.detector = updated.clone();
        state.cache = MultiEntityCache::new(
            self.max_memory_bytes,
            self.max_hot_entities,
            Arc::clone(&self.breaker),
        );
        state.last_window_end_ms = None;
        state.last_checkpoint_time_ms = None;
        state.last_checkpoint_error = None;
        inner
            .detector_streams
            .insert(detector_id.to_owned(), random_id());
        inner.persisted_identities.remove(detector_id);
        Ok(updated)
    }

    /// Deletes a detector and atomically drops all its tasks and active historical state.
    pub fn delete_detector(&self, detector_id: &str) -> Result<AnomalyDetector, String> {
        let mut inner = self
            .inner
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let removed = inner
            .detectors
            .remove(detector_id)
            .ok_or_else(|| format!("Can't find detector with id: {detector_id}"))?;
        inner.detector_generations.remove(detector_id);
        inner.detector_instances.remove(detector_id);
        inner.detector_streams.remove(detector_id);
        inner.persisted_identities.remove(detector_id);
        let task_ids: Vec<String> = inner
            .tasks
            .iter()
            .filter(|(_, t)| t.detector_id == detector_id)
            .map(|(id, _)| id.clone())
            .collect();
        for tid in task_ids {
            inner.active_historical.remove(&tid);
            inner.tasks.remove(&tid);
        }
        if let Some(ref sched) = self.scheduler {
            let mut disabled = JobSpec::new(
                detector_job_id(detector_id),
                "opensearch-anomaly-detection",
                removed.detector.detection_interval_minutes.max(1) * 60_000,
            );
            disabled.enabled = false;
            let _ = sched.register_job(disabled);
        }
        Ok(removed.detector)
    }

    /// Best-effort deletion of all stored checkpoints for `detector_id` (outside writer gate).
    pub fn delete_detector_checkpoints(&self, detector_id: &str) {
        if let Some(store) = self.checkpoint_store() {
            store.delete_for_detector(detector_id);
        }
    }

    /// Starts a real-time detector (registering it with the virtual-bucket scheduler if wired)
    /// or launches a historical batch task when `detection_date_range` is provided.
    pub fn start_detector(
        &self,
        detector_id: &str,
        date_range: Option<DetectionDateRange>,
    ) -> Result<AdTask, String> {
        let now = self.now_ms();
        let mut inner = self
            .inner
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let state = inner
            .detectors
            .get_mut(detector_id)
            .ok_or_else(|| format!("Can't find detector with id: {detector_id}"))?;

        let effective_range = date_range.or(state.detector.detection_date_range);
        let is_historical = effective_range.is_some();
        let task_id = random_id();
        let task_type = match (is_historical, !state.detector.category_field.is_empty()) {
            (false, false) => "REALTIME_SINGLE_ENTITY",
            (false, true) => "REALTIME_HC_DETECTOR",
            (true, false) => "HISTORICAL_SINGLE_ENTITY",
            (true, true) => "HISTORICAL_HC_DETECTOR",
        };
        let interval_ms = state.detector.detection_interval_minutes.max(1) * 60_000;
        // A historical analysis runs as a task; only a real-time start turns the detector on.
        if !is_historical {
            state.detector.running = true;
            state.detector.enabled_time_ms = Some(now);
            state.last_window_end_ms = None;
            state.last_checkpoint_time_ms = None;
            state.last_checkpoint_error = None;
            state.cache = MultiEntityCache::new(
                self.max_memory_bytes,
                self.max_hot_entities,
                Arc::clone(&self.breaker),
            );
            inner
                .detector_streams
                .insert(detector_id.to_owned(), random_id());
            inner.persisted_identities.remove(detector_id);
        }

        if !is_historical && let Some(ref sched) = self.scheduler {
            let _ = sched.register_job(JobSpec::new(
                detector_job_id(detector_id),
                "opensearch-anomaly-detection",
                interval_ms,
            ));
        }

        // Mark previous tasks of the same kind (RT vs historical) as not latest.
        for t in inner.tasks.values_mut() {
            if t.detector_id == detector_id && t.detection_date_range.is_some() == is_historical {
                t.is_latest = false;
            }
        }

        let task = AdTask {
            task_id: task_id.clone(),
            detector_id: detector_id.to_owned(),
            state: TaskState::Running,
            task_type: task_type.to_owned(),
            is_latest: true,
            execution_start_time_ms: now,
            execution_end_time_ms: None,
            detection_date_range: effective_range,
            results_written: 0,
            current_piece_ms: None,
            error: None,
        };
        if is_historical {
            inner.active_historical.insert(task_id.clone());
        }
        inner.tasks.insert(task_id, task.clone());
        Ok(task)
    }

    /// Stops a running detector and transitions its active tasks to [`TaskState::Stopped`].
    pub fn stop_detector(&self, detector_id: &str) -> Result<AnomalyDetector, String> {
        let now = self.now_ms();
        let mut inner = self
            .inner
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let state = inner
            .detectors
            .get_mut(detector_id)
            .ok_or_else(|| format!("Can't find detector with id: {detector_id}"))?;
        state.detector.running = false;
        let snapshot = state.detector.clone();
        if let Some(ref sched) = self.scheduler {
            let mut disabled = JobSpec::new(
                detector_job_id(detector_id),
                "opensearch-anomaly-detection",
                snapshot.detection_interval_minutes.max(1) * 60_000,
            );
            disabled.enabled = false;
            let _ = sched.register_job(disabled);
        }
        let mut stopped_ids = Vec::new();
        for task in inner.tasks.values_mut() {
            if task.detector_id == detector_id
                && matches!(task.state, TaskState::Created | TaskState::Running)
            {
                task.state = TaskState::Stopped;
                task.execution_end_time_ms = Some(now);
                stopped_ids.push(task.task_id.clone());
            }
        }
        for tid in stopped_ids {
            inner.active_historical.remove(&tid);
            if let Some(state) = inner.detectors.get_mut(detector_id) {
                state.historical_caches.remove(&tid);
            }
        }
        Ok(snapshot)
    }

    /// Flushes dirty checkpoints in at most `max_batches` batches up to `deadline`.
    pub fn flush_checkpoints(
        &self,
        detector_id: Option<&str>,
        max_batches: usize,
        deadline: std::time::Instant,
    ) {
        let Some(store) = self.checkpoint_store() else {
            return;
        };
        let now_ms = self.now_ms();
        for _ in 0..max_batches {
            if std::time::Instant::now() >= deadline {
                break;
            }
            let items = self.collect_due_checkpoints_until(
                detector_id,
                CHECKPOINT_WRITE_BATCH,
                0,
                now_ms,
                true,
                Some(deadline),
            );
            if items.is_empty() {
                break;
            }
            let outcomes = store.save_batch_until(&items, Some(deadline));
            self.apply_checkpoint_outcomes(&items, &outcomes, now_ms);
            if outcomes
                .iter()
                .all(|o| matches!(o, CheckpointSaveOutcome::Failed(_)))
            {
                break;
            }
        }
    }

    /// Largest detection interval in milliseconds across all known detectors.
    #[must_use]
    pub fn max_detection_interval_ms(&self) -> u64 {
        self.inner
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .detectors
            .values()
            .map(|s| s.detector.detection_interval_minutes.max(1) * 60_000)
            .max()
            .unwrap_or(0)
    }

    /// Writes `records` to the attached [`AdResultStore`], outside the engine lock.
    pub fn store_results(&self, records: &[AnomalyResultRecord]) {
        if let Some(store) = self.result_store() {
            for record in records {
                store.store(record);
            }
        }
    }

    /// Ends a task with `state` and, for a failure, the reason.
    fn finish_task_locked(
        inner: &mut AdEngineInner,
        task_id: &str,
        state: TaskState,
        error: Option<String>,
        now: u64,
    ) {
        let detector_id = match inner.tasks.get_mut(task_id) {
            Some(task) if task.state != TaskState::Running => return,
            Some(task) => {
                task.state = state;
                task.execution_end_time_ms = Some(now);
                task.error = error;
                task.detector_id.clone()
            }
            None => return,
        };
        inner.active_historical.remove(task_id);
        if let Some(state) = inner.detectors.get_mut(&detector_id) {
            state.historical_caches.remove(task_id);
        }
        let is_latest_for_detector = inner
            .tasks
            .get(task_id)
            .is_some_and(|task| task.detector_id == detector_id && task.is_latest);
        if state != TaskState::Running
            && is_latest_for_detector
            && let Some(detector) = inner.detectors.get_mut(&detector_id)
            && detector.detector.detection_date_range.is_some()
        {
            detector.detector.running = false;
        }
    }

    /// Returns a preview of anomaly scoring over synthetic or supplied samples without
    /// mutating persistent detector state.
    pub fn preview_detector(
        &self,
        config: &RcfConfig,
        samples: &[Vec<f64>],
    ) -> Result<Vec<AnomalyResult>, String> {
        let mut forest = RandomCutForest::new(config.clone())?;
        Ok(samples.iter().map(|v| forest.process(v)).collect())
    }

    /// Searches in-memory anomaly results, optionally filtered by `detector_id` and `result_index`.
    #[must_use]
    pub fn search_results(
        &self,
        detector_id: Option<&str>,
        result_index: Option<&str>,
        size: usize,
    ) -> Vec<AnomalyResultRecord> {
        let inner = self
            .inner
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        inner
            .results
            .iter()
            .rev()
            .filter(|r| detector_id.is_none_or(|id| r.detector_id == id))
            .filter(|r| result_index.is_none_or(|idx| r.result_index == idx))
            .take(size.max(1))
            .cloned()
            .collect()
    }

    /// The result as OpenSearch stores and returns it, using immutable metadata captured at scoring.
    #[must_use]
    pub fn result_document(&self, record: &AnomalyResultRecord) -> AdJson {
        let mut source = record.to_json();
        source.insert("schema_version", AdJson::u64(5));
        let executed = self.now_ms();
        source.insert("execution_start_time", AdJson::u64(executed));
        source.insert("execution_end_time", AdJson::u64(executed));
        let (feature_meta, category_fields) = if !record.feature_meta.is_empty() {
            (record.feature_meta.clone(), record.category_fields.clone())
        } else if let Some(detector) = self.get_detector(&record.detector_id) {
            (
                detector
                    .features
                    .iter()
                    .filter(|f| f.feature_enabled)
                    .map(|f| (f.feature_id.clone(), f.feature_name.clone()))
                    .collect(),
                detector.category_field,
            )
        } else {
            return source;
        };
        let named: Vec<AdJson> = feature_meta
            .iter()
            .zip(&record.feature_values)
            .map(|((fid, fname), value)| {
                let mut item = AdJson::object();
                item.insert("feature_id", AdJson::string(fid));
                item.insert("feature_name", AdJson::string(fname));
                item.insert("data", AdJson::f64(*value));
                item
            })
            .collect();
        source.insert("feature_data", AdJson::Array(named));
        if let Some(entity) = &record.entity {
            let parts = category_fields
                .iter()
                .zip(entity.split(','))
                .map(|(name, value)| {
                    let mut item = AdJson::object();
                    item.insert("name", AdJson::string(name));
                    item.insert("value", AdJson::string(value));
                    item
                })
                .collect();
            source.insert("entity", AdJson::Array(parts));
        }
        source
    }

    /// Returns top anomalies for `detector_id` sorted descending by `anomaly_grade`.
    #[must_use]
    pub fn top_anomalies(&self, detector_id: &str, size: usize) -> Vec<AnomalyResultRecord> {
        let inner = self
            .inner
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut matches: Vec<AnomalyResultRecord> = inner
            .results
            .iter()
            .filter(|r| r.detector_id == detector_id && r.anomaly_grade > 0.0)
            .cloned()
            .collect();
        matches.sort_by(|a, b| {
            b.anomaly_grade
                .partial_cmp(&a.anomaly_grade)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        matches.truncate(size.max(1));
        matches
    }

    fn stamp_matches_for(
        cur: &DetectorRunStamp,
        expected: &DetectorRunStamp,
        is_historical: bool,
    ) -> bool {
        if is_historical {
            // Historical batches validate instance, config, task, and historical cursor separately
            // so concurrent real-time commits cannot starve them.
            cur.generation == expected.generation
                && cur.seq_no == expected.seq_no
                && cur.primary_term == expected.primary_term
                && cur.last_update_time_ms == expected.last_update_time_ms
        } else {
            cur == expected
        }
    }

    /// Captures immutable metadata and clones hot models for `obs_keys` (with breaker reservation).
    /// Returns `(meta, hot_models, missing_keys, skipped_count)`.
    pub fn prepare_batch_models(
        &self,
        detector_id: &str,
        task_id: Option<&str>,
        is_historical: bool,
        stamp: &DetectorRunStamp,
        obs_keys: &[String],
    ) -> Option<(BatchMeta, Vec<PreparedEntity>, Vec<String>, u64)> {
        let inner = self
            .inner
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let state = inner.detectors.get(detector_id)?;
        let valid = if is_historical {
            task_id.is_some_and(|tid| {
                inner
                    .tasks
                    .get(tid)
                    .is_some_and(|t| t.detector_id == detector_id && t.state == TaskState::Running)
            })
        } else {
            state.detector.running
        };
        if !valid
            || !Self::detector_stamp_locked(&inner, detector_id)
                .is_some_and(|cur| Self::stamp_matches_for(&cur, stamp, is_historical))
        {
            return None;
        }
        let instance_id = inner
            .detector_instances
            .get(detector_id)
            .cloned()
            .unwrap_or_default();
        let stream_id = if is_historical {
            task_id.unwrap_or_default().to_owned()
        } else {
            inner
                .detector_streams
                .get(detector_id)
                .cloned()
                .unwrap_or_else(|| "rt".to_owned())
        };
        let cache = if is_historical {
            state.historical_caches.get(&stream_id)
        } else {
            Some(&state.cache)
        };
        let mut hot = Vec::new();
        let mut missing = Vec::new();
        let mut refused_keys = BTreeSet::new();
        for key in obs_keys {
            match cache.and_then(|c| c.entries.get(key)) {
                Some(entry) => {
                    let est = entry.tracked_bytes as u64;
                    if let Ok(reservation) = self.breaker.reserve(BreakerKind::Request, est) {
                        hot.push(PreparedEntity {
                            entity_key: key.clone(),
                            forest: entry.forest.clone(),
                            last_window_end_ms: entry.last_window_end_ms,
                            last_checkpoint_ms: entry.last_checkpoint_ms,
                            last_checkpoint_attempt_ms: entry.last_checkpoint_attempt_ms,
                            dirty: entry.dirty,
                            tracked_bytes: entry.tracked_bytes,
                            reservation,
                        });
                    } else {
                        refused_keys.insert(key.clone());
                    }
                }
                None => missing.push(key.clone()),
            }
        }
        let skipped = refused_keys.len() as u64;
        let meta = BatchMeta {
            detector_id: detector_id.to_owned(),
            instance_id,
            stream_id,
            task_id: task_id
                .map(str::to_owned)
                .or_else(|| stamp.latest_task_id.clone()),
            is_historical,
            stamp: stamp.clone(),
            result_index: state
                .detector
                .result_index
                .clone()
                .unwrap_or_else(|| ".opendistro-anomaly-results".to_owned()),
            feature_meta: state
                .detector
                .features
                .iter()
                .filter(|f| f.feature_enabled)
                .map(|f| (f.feature_id.clone(), f.feature_name.clone()))
                .collect(),
            category_fields: state.detector.category_field.clone(),
            rcf_config: state.detector.rcf_config(),
            config_fingerprint: config_fingerprint(&state.detector),
            refused_keys,
        };
        Some((meta, hot, missing, skipped))
    }

    /// Scores `windows` into `models` outside all locks, returning a self-contained [`OwnedBatch`].
    /// Refused entities are dropped immediately and never re-allocated later in the same batch.
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn score_owned_batch(
        &self,
        mut meta: BatchMeta,
        models: Vec<PreparedEntity>,
        start_cursor: Option<u64>,
        next_window_end_ms: u64,
        end_time_ms: u64,
        windows: &[HistoricalWindow],
        initial_skipped: u64,
        partial_error: Option<String>,
    ) -> OwnedBatch {
        let mut by_key: HashMap<String, PreparedEntity> = models
            .into_iter()
            .map(|m| (m.entity_key.clone(), m))
            .collect();
        let mut refused_keys = std::mem::take(&mut meta.refused_keys);
        let mut records = Vec::new();
        let mut skipped = initial_skipped;
        let mut first_error = partial_error.or_else(|| {
            (skipped > 0).then(|| format!("circuit breaker refused {skipped} entity model(s)"))
        });
        for (w_start, w_end, obs) in windows {
            for item in obs {
                if refused_keys.contains(&item.key) {
                    continue;
                }
                if meta.is_historical && !by_key.contains_key(&item.key) {
                    match allocate_forest_reserved(&self.breaker, &meta.rcf_config, None) {
                        Ok((forest, tracked_bytes, reservation)) => {
                            by_key.insert(
                                item.key.clone(),
                                PreparedEntity {
                                    entity_key: item.key.clone(),
                                    forest,
                                    last_window_end_ms: None,
                                    last_checkpoint_ms: None,
                                    last_checkpoint_attempt_ms: None,
                                    dirty: false,
                                    tracked_bytes,
                                    reservation,
                                },
                            );
                        }
                        Err(err) => {
                            refused_keys.insert(item.key.clone());
                            skipped += 1;
                            first_error.get_or_insert(err);
                            continue;
                        }
                    }
                }
                let Some(model) = by_key.get_mut(&item.key) else {
                    if initial_skipped == 0 {
                        refused_keys.insert(item.key.clone());
                        skipped += 1;
                        first_error.get_or_insert_with(|| {
                            "entity model unavailable (breaker or cache overflow)".to_owned()
                        });
                    }
                    continue;
                };
                if model.last_window_end_ms.is_some_and(|last| last >= *w_end) {
                    continue;
                }
                match model.process_scored(*w_end, &item.values) {
                    Ok(res) => records.push(AnomalyResultRecord {
                        detector_id: meta.detector_id.clone(),
                        task_id: meta.task_id.clone(),
                        stream_id: meta.stream_id.clone(),
                        entity: item.display.clone(),
                        entity_key: Some(item.key.clone()),
                        result_index: meta.result_index.clone(),
                        data_start_time_ms: *w_start,
                        data_end_time_ms: *w_end,
                        anomaly_score: res.anomaly_score,
                        anomaly_grade: res.anomaly_grade,
                        confidence: res.confidence,
                        feature_values: item.values.clone(),
                        expected_values: res.expected_values,
                        attribution: res.attribution,
                        feature_meta: meta.feature_meta.clone(),
                        category_fields: meta.category_fields.clone(),
                    }),
                    Err(err) => {
                        by_key.remove(&item.key);
                        refused_keys.insert(item.key.clone());
                        skipped += 1;
                        first_error.get_or_insert(err);
                    }
                }
            }
        }
        OwnedBatch {
            meta,
            start_cursor,
            next_window_end_ms,
            end_time_ms,
            records,
            models: by_key.into_values().collect(),
            skipped,
            error: first_error,
        }
    }

    /// Commits a scored batch iff detector, instance, stream, stamp, and task still match.
    /// Models are marked checkpoint-dirty only when `write_err` is `None`.
    pub fn commit_owned_batch(&self, batch: OwnedBatch, write_err: Option<String>) -> bool {
        let now = self.now_ms();
        let meta = &batch.meta;
        let mut inner = self
            .inner
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let id_ok = inner.detector_instances.get(&meta.detector_id) == Some(&meta.instance_id)
            && (meta.is_historical
                || inner.detector_streams.get(&meta.detector_id) == Some(&meta.stream_id))
            && inner
                .detectors
                .get(&meta.detector_id)
                .is_some_and(|s| meta.is_historical || s.detector.running)
            && Self::detector_stamp_locked(&inner, &meta.detector_id)
                .is_some_and(|cur| Self::stamp_matches_for(&cur, &meta.stamp, meta.is_historical));
        let task_ok = if meta.is_historical {
            meta.task_id.as_deref().is_some_and(|tid| {
                inner.tasks.get(tid).is_some_and(|t| {
                    t.detector_id == meta.detector_id
                        && t.state == TaskState::Running
                        && t.current_piece_ms == batch.start_cursor
                })
            })
        } else {
            true
        };
        if !id_ok || !task_ok {
            return false;
        }
        let wrote_ok = write_err.is_none();
        let err_text = write_err.or(batch.error);
        if meta.is_historical && !wrote_ok {
            if let Some(ref tid) = meta.task_id {
                Self::finish_task_locked(&mut inner, tid, TaskState::Failed, err_text, now);
            }
            return true;
        }
        let pinned: BTreeSet<String> = batch.models.iter().map(|m| m.entity_key.clone()).collect();
        let mut extra_skipped = 0u64;
        if let Some(state) = inner.detectors.get_mut(&meta.detector_id) {
            let (max_mem, max_hot) = (state.cache.max_memory_bytes, state.cache.max_hot_entities);
            let pinned_task = meta.is_historical.then_some(meta.stream_id.as_str());
            for mut model in batch.models {
                if !wrote_ok {
                    model.dirty = false;
                }
                state.shared_access_tick = state.shared_access_tick.saturating_add(1);
                let tick = state.shared_access_tick;
                let inserted = if meta.is_historical {
                    let brk = Arc::clone(&state.cache.breaker);
                    state
                        .historical_caches
                        .entry(meta.stream_id.clone())
                        .or_insert_with(|| MultiEntityCache::new(max_mem, max_hot, brk))
                        .insert_prepared_pinned_at(model, &pinned, tick)
                } else {
                    state.cache.insert_prepared_pinned_at(model, &pinned, tick)
                };
                if !inserted {
                    extra_skipped += 1;
                }
            }
            state.enforce_shared_bound(max_mem, max_hot, pinned_task, &pinned);
            if !meta.is_historical && batch.next_window_end_ms > 0 {
                state.last_window_end_ms = Some(batch.next_window_end_ms);
            }
            let total_skip = batch.skipped.saturating_add(extra_skipped);
            if total_skip > 0 {
                state.breaker_refused_count =
                    state.breaker_refused_count.saturating_add(total_skip);
            }
        }
        if wrote_ok {
            for rec in &batch.records {
                inner.total_windows_processed += 1;
                if rec.anomaly_grade > 0.0 {
                    inner.total_anomalies_detected += 1;
                }
                if inner.results.len() >= DEFAULT_MAX_STORED_RESULTS {
                    inner.results.remove(0);
                }
                inner.results.push(rec.clone());
            }
        }
        if let Some(ref tid) = meta.task_id {
            if let Some(task) = inner.tasks.get_mut(tid) {
                if wrote_ok {
                    task.results_written += batch.records.len() as u64;
                }
                if meta.is_historical {
                    if task.error.is_none() {
                        task.error = err_text;
                    }
                } else {
                    task.error = err_text;
                }
                if meta.is_historical && batch.next_window_end_ms < batch.end_time_ms {
                    task.current_piece_ms = Some(batch.next_window_end_ms);
                }
            }
            if meta.is_historical && batch.next_window_end_ms >= batch.end_time_ms {
                let kept_err = inner.tasks.get(tid).and_then(|t| t.error.clone());
                Self::finish_task_locked(&mut inner, tid, TaskState::Finished, kept_err, now);
            }
        }
        true
    }

    /// Fails a historical task through the commit gate (e.g. search error).
    pub fn fail_historical_if_matches(
        &self,
        detector_id: &str,
        task_id: &str,
        stamp: &DetectorRunStamp,
        start_cursor: Option<u64>,
        err: String,
    ) -> bool {
        let now = self.now_ms();
        let mut inner = self
            .inner
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let ok = inner.detector_generations.get(detector_id).copied() == Some(stamp.generation)
            && inner.tasks.get(task_id).is_some_and(|t| {
                t.detector_id == detector_id
                    && t.state == TaskState::Running
                    && t.current_piece_ms == start_cursor
            });
        if ok {
            Self::finish_task_locked(&mut inner, task_id, TaskState::Failed, Some(err), now);
        }
        ok
    }

    /// Records a checkpoint or identity-persistence error for `_profile`.
    pub fn record_checkpoint_error(&self, detector_id: &str, err: String) {
        if let Some(state) = self
            .inner
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .detectors
            .get_mut(detector_id)
        {
            state.last_checkpoint_error = Some(err);
        }
    }

    /// Fetches a task by ID using the acknowledged `results_written` counter.
    #[must_use]
    pub fn get_task(&self, task_id: &str) -> Option<AdTask> {
        self.inner
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .tasks
            .get(task_id)
            .cloned()
    }

    /// Assigns missing `(instance_id, stream_id)` for detectors migrated from older state.
    /// Returns `(detector_id, instance_id, stream_id)` tuples needing durable persistence.
    #[must_use]
    pub fn missing_persisted_identities(&self) -> Vec<(String, String, String)> {
        let mut inner = self
            .inner
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let ids: Vec<String> = inner.detectors.keys().cloned().collect();
        let mut missing = Vec::new();
        for id in ids {
            if !inner.detector_instances.contains_key(&id) {
                inner.detector_instances.insert(id.clone(), random_id());
                inner.persisted_identities.remove(&id);
            }
            if !inner.detector_streams.contains_key(&id) {
                inner.detector_streams.insert(id.clone(), random_id());
                inner.persisted_identities.remove(&id);
            }
            if !inner.persisted_identities.contains(&id)
                && let (Some(inst), Some(stream)) = (
                    inner.detector_instances.get(&id),
                    inner.detector_streams.get(&id),
                )
            {
                missing.push((id, inst.clone(), stream.clone()));
            }
        }
        missing
    }

    /// Marks tuples as durably persisted only if each detector's current `(instance_id, stream_id)`
    /// still matches the tuple that was persisted.
    pub fn mark_identities_persisted(&self, identities: &[(String, String, String)]) {
        let mut inner = self
            .inner
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for (id, inst, stream) in identities {
            if inner.detector_instances.get(id) == Some(inst)
                && inner.detector_streams.get(id) == Some(stream)
            {
                inner.persisted_identities.insert(id.clone());
            }
        }
    }

    /// Returns `(instance_id, current_stream_id)` for `detector_id`.
    #[must_use]
    pub fn detector_identity(&self, detector_id: &str) -> Option<(String, String)> {
        let inner = self
            .inner
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        Some((
            inner.detector_instances.get(detector_id)?.clone(),
            inner.detector_streams.get(detector_id)?.clone(),
        ))
    }

    /// Returns whether `detector_id` has its current `(instance_id, stream_id)` durably persisted.
    #[must_use]
    pub fn is_identity_persisted(&self, detector_id: &str) -> bool {
        self.inner
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .persisted_identities
            .contains(detector_id)
    }

    /// Returns `(last_checkpoint_time_ms, last_checkpoint_error, breaker_refused_count)` for `_profile`.
    #[must_use]
    pub fn detector_checkpoint_status(
        &self,
        detector_id: &str,
    ) -> (Option<u64>, Option<String>, u64) {
        self.inner
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .detectors
            .get(detector_id)
            .map_or((None, None, 0), |s| {
                (
                    s.last_checkpoint_time_ms,
                    s.last_checkpoint_error.clone(),
                    s.breaker_refused_count,
                )
            })
    }

    /// Rotates a lagging real-time detector to a fresh stream without flushing old models.
    pub fn reset_realtime_stream_on_lag(
        &self,
        detector_id: &str,
        stamp: &DetectorRunStamp,
    ) -> bool {
        let mut inner = self
            .inner
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let matches = inner
            .detectors
            .get(detector_id)
            .is_some_and(|s| s.detector.running)
            && Self::detector_stamp_locked(&inner, detector_id).as_ref() == Some(stamp);
        if !matches {
            return false;
        }
        if let Some(state) = inner.detectors.get_mut(detector_id) {
            state.cache = MultiEntityCache::new(
                self.max_memory_bytes,
                self.max_hot_entities,
                Arc::clone(&self.breaker),
            );
            state.last_window_end_ms = None;
            state.last_checkpoint_time_ms = None;
            state.last_checkpoint_error = None;
        }
        inner
            .detector_streams
            .insert(detector_id.to_owned(), random_id());
        inner.persisted_identities.remove(detector_id);
        true
    }

    /// Reserves breaker budget and decodes checkpoints one at a time outside locks.
    /// Corrupt, wrong-identity, wrong-schema, wrong-fingerprint, or oversized checkpoints count
    /// as missing (preserving `(seq_no, primary_term)` so they are overwritten).
    /// A breaker refusal skips only that entity and returns it in `refused`.
    #[allow(clippy::type_complexity, clippy::too_many_arguments)]
    pub fn prepare_entities_from_checkpoints<F>(
        &self,
        meta: &BatchMeta,
        loaded: Vec<(String, Option<LoadedCheckpoint>)>,
        decode_b64: F,
    ) -> (Vec<PreparedEntity>, Vec<(String, String)>, Vec<String>)
    where
        F: Fn(&str) -> Result<Vec<u8>, String>,
    {
        let config = &meta.rcf_config;
        let max_b64 = RandomCutForest::max_checkpoint_base64_len(config);
        let mut prepared = Vec::with_capacity(loaded.len());
        let mut bad = Vec::new();
        let mut refused = Vec::new();
        for (entity_key, maybe_cp) in loaded {
            let decoded_ok = match maybe_cp {
                None => None,
                Some(cp) => {
                    let id_ok = cp.detector_id == meta.detector_id
                        && cp.instance_id == meta.instance_id
                        && cp.stream_id == meta.stream_id
                        && cp.entity_key == entity_key;
                    if !id_ok {
                        bad.push((
                            entity_key.clone(),
                            "checkpoint identity mismatch".to_owned(),
                        ));
                        None
                    } else if cp.schema_version != CHECKPOINT_SCHEMA_VERSION {
                        bad.push((
                            entity_key.clone(),
                            format!("schema mismatch ({})", cp.schema_version),
                        ));
                        None
                    } else if cp.config_fingerprint != meta.config_fingerprint {
                        bad.push((entity_key.clone(), "config fingerprint mismatch".to_owned()));
                        None
                    } else if cp.model_b64.len() > max_b64 {
                        bad.push((entity_key.clone(), "checkpoint base64 too large".to_owned()));
                        None
                    } else {
                        match decode_b64(&cp.model_b64) {
                            Ok(bytes) => Some((bytes, cp.last_window_end_ms)),
                            Err(err) => {
                                bad.push((entity_key.clone(), err));
                                None
                            }
                        }
                    }
                }
            };
            let built = match decoded_ok {
                Some((bytes, end_ms)) => {
                    match allocate_forest_reserved(&self.breaker, config, Some(&bytes)) {
                        Ok((f, b, r)) => Some((f, b, r, Some(end_ms))),
                        Err(err) if err.starts_with("circuit breaker") => None,
                        Err(err) => {
                            bad.push((entity_key.clone(), err));
                            allocate_forest_reserved(&self.breaker, config, None)
                                .ok()
                                .map(|(f, b, r)| (f, b, r, None))
                        }
                    }
                }
                None => allocate_forest_reserved(&self.breaker, config, None)
                    .ok()
                    .map(|(f, b, r)| (f, b, r, None)),
            };
            let Some(built) = built else {
                refused.push(entity_key);
                continue;
            };
            prepared.push(PreparedEntity {
                entity_key,
                forest: built.0,
                tracked_bytes: built.1,
                reservation: built.2,
                last_window_end_ms: built.3,
                last_checkpoint_ms: None,
                last_checkpoint_attempt_ms: None,
                dirty: false,
            });
        }
        (prepared, bad, refused)
    }

    /// Collects up to `budget` dirty hot models (oldest saved first), clones under the read lock,
    /// and encodes outside the lock.
    #[must_use]
    pub fn collect_due_checkpoints(
        &self,
        detector_id: Option<&str>,
        budget: usize,
        interval_ms: u64,
        now_ms: u64,
        force: bool,
    ) -> Vec<CheckpointWriteItem> {
        self.collect_due_checkpoints_until(detector_id, budget, interval_ms, now_ms, force, None)
    }

    /// Picks up to `budget` dirty hot models by metadata first (oldest saved/attempted first),
    /// clones only those forests under the read lock, and encodes them outside the lock.
    #[must_use]
    pub fn collect_due_checkpoints_until(
        &self,
        detector_id: Option<&str>,
        budget: usize,
        interval_ms: u64,
        now_ms: u64,
        force: bool,
        deadline: Option<std::time::Instant>,
    ) -> Vec<CheckpointWriteItem> {
        let mut cloned = Vec::new();
        {
            let inner = self
                .inner
                .read()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let mut meta: Vec<(u64, &str, &str)> = Vec::new();
            for (id, state) in &inner.detectors {
                if detector_id.is_some_and(|target| target != id)
                    || !inner.persisted_identities.contains(id)
                    || state.detector.detection_date_range.is_some()
                    || !inner.detector_instances.contains_key(id)
                    || !inner.detector_streams.contains_key(id)
                {
                    continue;
                }
                for (entity_key, entry) in &state.cache.entries {
                    let due = entry.dirty
                        && entry.last_window_end_ms.is_some()
                        && (force
                            || entry
                                .last_checkpoint_ms
                                .is_none_or(|last| now_ms.saturating_sub(last) >= interval_ms));
                    if due {
                        let order = entry
                            .last_checkpoint_ms
                            .max(entry.last_checkpoint_attempt_ms)
                            .unwrap_or(0);
                        meta.push((order, id.as_str(), entity_key.as_str()));
                    }
                }
            }
            // Select only the top `budget` models by metadata before cloning any forest.
            meta.sort_by_key(|c| c.0);
            meta.truncate(budget);
            cloned.reserve(meta.len());
            for (_, id, entity_key) in meta {
                let (Some(state), Some(instance_id), Some(stream_id)) = (
                    inner.detectors.get(id),
                    inner.detector_instances.get(id),
                    inner.detector_streams.get(id),
                ) else {
                    continue;
                };
                let Some(entry) = state.cache.entries.get(entity_key) else {
                    continue;
                };
                let Some(last_window_end_ms) = entry.last_window_end_ms else {
                    continue;
                };
                let fp = config_fingerprint(&state.detector);
                let max_bytes = RandomCutForest::max_checkpoint_bytes(&state.detector.rcf_config());
                cloned.push((
                    id.to_owned(),
                    instance_id.clone(),
                    stream_id.clone(),
                    entity_key.to_owned(),
                    fp,
                    last_window_end_ms,
                    max_bytes,
                    entry.forest.clone(),
                ));
            }
        }
        let mut out = Vec::with_capacity(cloned.len());
        for (id, instance_id, stream_id, entity_key, fp, last_window_end_ms, max_bytes, forest) in
            cloned
        {
            if deadline.is_some_and(|d| std::time::Instant::now() >= d) {
                break;
            }
            let model_bytes = forest.to_checkpoint_bytes();
            if model_bytes.len() > max_bytes {
                continue;
            }
            out.push(CheckpointWriteItem {
                doc_id: deterministic_checkpoint_id(&id, &instance_id, &stream_id, &entity_key),
                detector_id: id,
                instance_id,
                stream_id,
                entity_key,
                config_fingerprint: fp,
                last_window_end_ms,
                updated_time_ms: now_ms,
                model_bytes,
            });
        }
        out
    }

    /// Applies best-effort checkpoint save outcomes.
    pub fn apply_checkpoint_outcomes(
        &self,
        items: &[CheckpointWriteItem],
        outcomes: &[CheckpointSaveOutcome],
        now_ms: u64,
    ) {
        let mut inner = self
            .inner
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for (item, outcome) in items.iter().zip(outcomes) {
            let same_stream = inner.detector_instances.get(&item.detector_id)
                == Some(&item.instance_id)
                && inner.detector_streams.get(&item.detector_id) == Some(&item.stream_id);
            if !same_stream {
                continue;
            }
            let Some(state) = inner.detectors.get_mut(&item.detector_id) else {
                continue;
            };
            match outcome {
                CheckpointSaveOutcome::Saved => {
                    state.last_checkpoint_time_ms = Some(now_ms);
                    state.last_checkpoint_error = None;
                    if let Some(entry) = state.cache.entries.get_mut(&item.entity_key) {
                        entry.last_checkpoint_ms = Some(now_ms);
                        if entry.last_window_end_ms == Some(item.last_window_end_ms) {
                            entry.dirty = false;
                        }
                    }
                }
                CheckpointSaveOutcome::Failed(err) => {
                    state.last_checkpoint_error = Some(err.clone());
                    // Push failing entities to the back of the save order to prevent starvation.
                    if let Some(entry) = state.cache.entries.get_mut(&item.entity_key) {
                        entry.last_checkpoint_attempt_ms = Some(now_ms);
                    }
                }
            }
        }
    }

    /// Lists all tasks sorted by ID.
    #[must_use]
    pub fn list_tasks(&self) -> Vec<AdTask> {
        self.inner
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .tasks
            .values()
            .cloned()
            .collect()
    }

    /// Deletes a task by ID.
    pub fn delete_task(&self, task_id: &str) -> Result<AdTask, String> {
        let mut inner = self
            .inner
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        inner.active_historical.remove(task_id);
        let removed = inner
            .tasks
            .remove(task_id)
            .ok_or_else(|| format!("Can't find task with id: {task_id}"))?;
        if let Some(state) = inner.detectors.get_mut(&removed.detector_id) {
            state.historical_caches.remove(task_id);
        }
        Ok(removed)
    }

    /// Snapshots runtime statistics for `/_plugins/_anomaly_detection/stats`.
    #[must_use]
    pub fn stats(&self) -> AdStats {
        let inner = self
            .inner
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let active_detectors = inner
            .detectors
            .values()
            .filter(|s| s.detector.running)
            .count();
        let mut hot_entities = 0usize;
        let mut tracked_memory_bytes = 0usize;
        let mut evictions = 0u64;
        for state in inner.detectors.values() {
            hot_entities += state.cache.hot_entity_count();
            tracked_memory_bytes += state.cache.tracked_bytes();
            evictions += state.cache.evictions();
        }
        AdStats {
            detector_count: inner.detectors.len(),
            active_detectors,
            task_count: inner.tasks.len(),
            result_count: inner.results.len(),
            total_windows_processed: inner.total_windows_processed,
            total_anomalies_detected: inner.total_anomalies_detected,
            hot_entities,
            checkpointed_entities: 0,
            tracked_memory_bytes,
            evictions,
        }
    }

    /// Model updates that the most trained entity of a detector has taken in.
    #[must_use]
    pub fn detector_total_updates(&self, detector_id: &str) -> Option<u64> {
        self.inner
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .detectors
            .get(detector_id)
            .map(|s| s.cache.max_observations())
    }

    /// Runs a search over result indices with the rights of the caller, when a store is wired.
    #[must_use]
    pub fn search_results_raw(
        &self,
        expression: &str,
        body: &str,
        sec: &SecurityContext,
    ) -> Option<Result<String, (u16, String)>> {
        self.result_store()?.search_raw(expression, body, sec)
    }

    /// Returns tracked RAM bytes for a single detector's multi-entity cache.
    #[must_use]
    pub fn detector_tracked_bytes(&self, detector_id: &str) -> Option<usize> {
        self.inner
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .detectors
            .get(detector_id)
            .map(|s| s.cache.tracked_bytes())
    }

    /// Post-restore hook invoked after snapshot restore.
    ///
    /// When `.opendistro-anomaly-detectors` is restored, all registered detectors are marked
    /// running so they resume real-time detection. Returns the number of reactivated detectors.
    pub fn post_restore_reactivate(&self, index_name: &str) -> usize {
        if index_name != ".opendistro-anomaly-detectors"
            && !index_name.starts_with(".opendistro-anomaly-")
        {
            return 0;
        }
        let now_ms = self.now_ms();
        let mut inner = self
            .inner
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut count = 0usize;
        for state in inner.detectors.values_mut() {
            state.detector.running = true;
            state.detector.last_update_time_ms = now_ms;
            count += 1;
        }
        count
    }
}

/// Aggregated statistics snapshot for Anomaly Detection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AdStats {
    /// Total detectors registered.
    pub detector_count: usize,
    /// Number of running detectors.
    pub active_detectors: usize,
    /// Total tasks stored.
    pub task_count: usize,
    /// Total anomaly result records stored.
    pub result_count: usize,
    /// Total observation windows processed.
    pub total_windows_processed: u64,
    /// Total anomalous windows flagged.
    pub total_anomalies_detected: u64,
    /// Total hot entity RCF models in RAM.
    pub hot_entities: usize,
    /// Total evicted/checkpointed entity RCF models.
    pub checkpointed_entities: usize,
    /// Total tracked heap footprint in bytes across all RCF caches.
    pub tracked_memory_bytes: usize,
    /// Total LRU evictions across all caches.
    pub evictions: u64,
}

impl AdStats {
    /// Serializes to OpenSearch stats JSON object.
    #[must_use]
    pub fn to_json(self) -> AdJson {
        let mut obj = AdJson::object();
        obj.insert("ad_detector_count", AdJson::u64(self.detector_count as u64));
        obj.insert(
            "ad_active_detector_count",
            AdJson::u64(self.active_detectors as u64),
        );
        obj.insert("ad_task_count", AdJson::u64(self.task_count as u64));
        obj.insert("ad_result_count", AdJson::u64(self.result_count as u64));
        obj.insert(
            "ad_total_windows_processed",
            AdJson::u64(self.total_windows_processed),
        );
        obj.insert(
            "ad_total_anomalies_detected",
            AdJson::u64(self.total_anomalies_detected),
        );
        obj.insert("ad_hot_entity_count", AdJson::u64(self.hot_entities as u64));
        obj.insert(
            "ad_checkpointed_entity_count",
            AdJson::u64(self.checkpointed_entities as u64),
        );
        obj.insert(
            "ad_tracked_memory_bytes",
            AdJson::u64(self.tracked_memory_bytes as u64),
        );
        obj.insert("ad_cache_evictions", AdJson::u64(self.evictions));
        obj
    }
}

/// Validates detector configuration invariants.
pub fn validate_detector(detector: &AnomalyDetector) -> Result<(), String> {
    if detector.name.trim().is_empty() {
        return Err("Detector name must not be empty".to_owned());
    }
    if detector.indices.is_empty() {
        return Err("Detector indices must contain at least one index".to_owned());
    }
    if detector.time_field.trim().is_empty() {
        return Err("Detector time_field must not be empty".to_owned());
    }
    if detector.detection_interval_minutes == 0 {
        return Err("detection_interval must be >= 1 minute".to_owned());
    }
    if detector.shingle_size == 0 || detector.shingle_size > 128 {
        return Err("shingle_size must be in 1..=128".to_owned());
    }
    if let Some(range) = detector.detection_date_range
        && range.end_time_ms <= range.start_time_ms
    {
        return Err("detection_date_range.end_time must be > start_time".to_owned());
    }
    Ok(())
}

/// A random identifier of 20 URL-safe characters, as OpenSearch makes for documents.
fn random_id() -> String {
    quorix_index::id_index::FlakeIdGenerator::system()
        .next_id()
        .to_base64_url_string()
}

/// Returns the deterministic virtual-bucket scheduler job ID for a detector.
#[must_use]
pub fn detector_job_id(detector_id: &str) -> String {
    format!("ad.detector.{detector_id}")
}

/// Parses an [`AnomalyDetector`] from an OpenSearch JSON payload.
pub fn parse_detector_json(
    value: &AdJson,
    default_id: Option<&str>,
) -> Result<AnomalyDetector, String> {
    let name = value
        .get_str("name")
        .ok_or_else(|| "missing required field 'name'".to_owned())?
        .to_owned();
    let description = value.get_str("description").unwrap_or("").to_owned();
    let time_field = value
        .get_str("time_field")
        .unwrap_or("@timestamp")
        .to_owned();
    let indices = value
        .get("indices")
        .and_then(AdJson::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(AdJson::as_str)
                .map(str::to_owned)
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    let category_field = value
        .get("category_field")
        .and_then(AdJson::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(AdJson::as_str)
                .map(str::to_owned)
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    let features = value
        .get("feature_attributes")
        .and_then(AdJson::as_array)
        .map(|arr| {
            arr.iter()
                .enumerate()
                .map(|(idx, f)| {
                    let fname = f.get_str("feature_name").unwrap_or("feature").to_owned();
                    let fid = f
                        .get_str("feature_id")
                        .map_or_else(|| format!("f-{idx}"), str::to_owned);
                    let enabled = f
                        .get("feature_enabled")
                        .and_then(AdJson::as_bool)
                        .unwrap_or(true);
                    let field = f.get_str("field").unwrap_or(&fname).to_owned();
                    FeatureAttribute {
                        feature_id: fid,
                        feature_name: fname,
                        feature_enabled: enabled,
                        field,
                        aggregation_query: f.get("aggregation_query").cloned(),
                    }
                })
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    let detection_interval_minutes = value
        .get("detection_interval")
        .and_then(|v| v.get("period"))
        .and_then(|v| v.get("interval"))
        .and_then(AdJson::as_u64)
        .unwrap_or(1);
    let window_delay_minutes = value
        .get("window_delay")
        .and_then(|v| v.get("period"))
        .and_then(|v| v.get("interval"))
        .and_then(AdJson::as_u64)
        .unwrap_or(1);
    let shingle_size = value
        .get("shingle_size")
        .and_then(AdJson::as_u64)
        .unwrap_or(8) as usize;
    let imputation = match value
        .get("imputation_option")
        .and_then(|v| v.get_str("method"))
        .unwrap_or("PREVIOUS")
    {
        "ZERO" | "zero" => ImputationMethod::Zero,
        "FIXED_VALUES" | "linear" => ImputationMethod::Linear,
        _ => ImputationMethod::ForwardFill,
    };
    let result_index = value.get_str("result_index").map(str::to_owned);
    let detection_date_range = value.get("detection_date_range").and_then(|r| {
        let start = r.get("start_time").and_then(AdJson::as_u64)?;
        let end = r.get("end_time").and_then(AdJson::as_u64)?;
        Some(DetectionDateRange {
            start_time_ms: start,
            end_time_ms: end,
        })
    });

    Ok(AnomalyDetector {
        detector_id: default_id.unwrap_or("").to_owned(),
        name,
        description,
        indices,
        time_field,
        category_field,
        features,
        detection_interval_minutes,
        window_delay_minutes,
        shingle_size,
        imputation,
        result_index,
        detection_date_range,
        last_update_time_ms: 0,
        schema_version: 1,
        seq_no: 0,
        primary_term: 1,
        running: false,
        filter_query: value.get("filter_query").cloned(),
        enabled_time_ms: None,
        creator: None,
    })
}
