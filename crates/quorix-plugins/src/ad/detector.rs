//! Anomaly detector definitions, bounded multi-entity RCF cache, task lifecycle,
//! and virtual-bucket scheduler integration.

#![deny(unsafe_code)]

use std::collections::{BTreeMap, HashMap};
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
    tracked_bytes: usize,
    _reservation: Option<MemoryReservation>,
}

/// Bounded LRU multi-entity RCF model cache enforced by [`CircuitBreakerRegistry`].
pub struct MultiEntityCache {
    max_memory_bytes: usize,
    max_hot_entities: usize,
    breaker: Arc<CircuitBreakerRegistry>,
    entries: HashMap<String, EntityEntry>,
    /// Compact binary checkpoints of evicted entities for seamless restart/rehydration.
    checkpoints: HashMap<String, Vec<u8>>,
    total_tracked_bytes: usize,
    access_tick: u64,
    evictions: u64,
}

impl std::fmt::Debug for MultiEntityCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MultiEntityCache")
            .field("hot_entities", &self.entries.len())
            .field("checkpoints", &self.checkpoints.len())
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
            checkpoints: HashMap::new(),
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

    /// Number of checkpointed (cold/evicted) entities.
    #[must_use]
    pub fn checkpoint_count(&self) -> usize {
        self.checkpoints.len()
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

    /// Processes an observation for `entity_key`, creating or rehydrating its RCF model
    /// and evicting LRU models if the memory budget or entity cap would be exceeded.
    pub fn process_entity(
        &mut self,
        entity_key: &str,
        config: &RcfConfig,
        values: &[f64],
    ) -> Result<AnomalyResult, String> {
        self.access_tick += 1;
        let tick = self.access_tick;

        if !self.entries.contains_key(entity_key) {
            let forest = if let Some(cp) = self.checkpoints.remove(entity_key) {
                RandomCutForest::from_checkpoint_bytes(&cp)?
            } else {
                RandomCutForest::new(config.clone())?
            };
            let est = forest.estimated_bytes();
            self.ensure_capacity(est);
            let reservation = self.breaker.reserve(BreakerKind::Request, est as u64).ok();
            self.total_tracked_bytes += est;
            self.entries.insert(
                entity_key.to_owned(),
                EntityEntry {
                    forest,
                    last_access_tick: tick,
                    tracked_bytes: est,
                    _reservation: reservation,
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
        let old_est = entry.tracked_bytes;
        if new_est > old_est {
            let delta = new_est - old_est;
            entry.tracked_bytes = new_est;
            self.total_tracked_bytes += delta;
        } else if old_est > new_est {
            let delta = old_est - new_est;
            entry.tracked_bytes = new_est;
            self.total_tracked_bytes = self.total_tracked_bytes.saturating_sub(delta);
        }

        // Enforce cap strictly after tree node growth.
        if self.total_tracked_bytes > self.max_memory_bytes {
            self.ensure_capacity_excluding(0, Some(entity_key));
        }

        Ok(result)
    }

    /// Serializes all hot entity models into binary checkpoints keyed by entity ID.
    #[must_use]
    pub fn checkpoint_all(&self) -> BTreeMap<String, Vec<u8>> {
        let mut out = BTreeMap::new();
        for (key, bytes) in &self.checkpoints {
            out.insert(key.clone(), bytes.clone());
        }
        for (key, entry) in &self.entries {
            out.insert(key.clone(), entry.forest.to_checkpoint_bytes());
        }
        out
    }

    /// Restores entity models from checkpoints into the cold checkpoint store (lazy rehydration).
    pub fn restore_checkpoints(&mut self, checkpoints: BTreeMap<String, Vec<u8>>) {
        self.entries.clear();
        self.total_tracked_bytes = 0;
        self.checkpoints = checkpoints.into_iter().collect();
    }

    /// Forces checkpointing and clearing of a single entity model.
    pub fn checkpoint_entity(&mut self, entity_key: &str) -> Option<Vec<u8>> {
        if let Some(entry) = self.entries.get(entity_key) {
            return Some(entry.forest.to_checkpoint_bytes());
        }
        self.checkpoints.get(entity_key).cloned()
    }

    fn ensure_capacity(&mut self, needed_bytes: usize) {
        self.ensure_capacity_excluding(needed_bytes, None);
    }

    fn ensure_capacity_excluding(&mut self, needed_bytes: usize, exclude_key: Option<&str>) {
        while !self.entries.is_empty()
            && (self.total_tracked_bytes.saturating_add(needed_bytes) > self.max_memory_bytes
                || self.entries.len() >= self.max_hot_entities)
        {
            let victim = self
                .entries
                .iter()
                .filter(|(k, _)| exclude_key != Some(k.as_str()))
                .min_by_key(|(_, entry)| entry.last_access_tick)
                .map(|(k, _)| k.clone());
            let Some(victim_key) = victim else {
                break;
            };
            if let Some(removed) = self.entries.remove(&victim_key) {
                self.total_tracked_bytes = self
                    .total_tracked_bytes
                    .saturating_sub(removed.tracked_bytes);
                self.checkpoints
                    .insert(victim_key, removed.forest.to_checkpoint_bytes());
                self.evictions += 1;
            }
        }
    }
}

struct DetectorState {
    detector: AnomalyDetector,
    cache: MultiEntityCache,
    /// End of the last window the detector has seen; the next one starts there.
    last_window_end_ms: Option<u64>,
}

/// Durable home of anomaly results, for example an index of the node.
pub trait AdResultStore: Send + Sync {
    /// Writes one result.
    fn store(&self, record: &AnomalyResultRecord);

    /// Reads results, newest first; `None` when the store cannot answer.
    fn search(
        &self,
        detector_id: Option<&str>,
        result_index: Option<&str>,
        size: usize,
    ) -> Option<Vec<AnomalyResultRecord>>;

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
    next_generation: u64,
    tasks: BTreeMap<String, AdTask>,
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
                next_generation: 0,
                tasks: BTreeMap::new(),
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
        *self
            .result_store
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(store);
    }

    fn result_store(&self) -> Option<Arc<dyn AdResultStore>> {
        self.result_store
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    /// Running real-time detectors and the end of their last window.
    #[must_use]
    pub fn realtime_jobs(&self) -> Vec<RealtimeJob> {
        self.inner
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .detectors
            .values()
            .filter(|state| state.detector.running && state.detector.detection_date_range.is_none())
            .map(|state| RealtimeJob {
                detector: state.detector.clone(),
                last_window_end_ms: state.last_window_end_ms,
            })
            .collect()
    }

    /// Running historical tasks with their detector.
    #[must_use]
    pub fn historical_jobs(&self) -> Vec<(AdTask, AnomalyDetector)> {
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
                Some((task.clone(), state.detector.clone()))
            })
            .collect()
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
            .find(|t| t.detector_id == detector_id && t.is_latest)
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

    /// Remembers that the detector has seen the data up to `end_ms`.
    pub fn record_window_end(&self, detector_id: &str, end_ms: u64) {
        if let Some(state) = self
            .inner
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .detectors
            .get_mut(detector_id)
        {
            state.last_window_end_ms = Some(end_ms);
        }
    }

    /// Remembers where a historical task goes on after a restart.
    pub fn set_task_progress(&self, task_id: &str, next_window_start_ms: u64) {
        if let Some(task) = self
            .inner
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .tasks
            .get_mut(task_id)
        {
            task.current_piece_ms = Some(next_window_start_ms);
        }
    }

    /// Ends a task with `state` and, for a failure, the reason.
    pub fn finish_task(&self, task_id: &str, state: TaskState, error: Option<String>) {
        let now = self.now_ms();
        let mut inner = self
            .inner
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let detector_id = match inner.tasks.get_mut(task_id) {
            // A task that was stopped meanwhile stays stopped.
            Some(task) if task.state != TaskState::Running => return,
            Some(task) => {
                task.state = state;
                task.execution_end_time_ms = Some(now);
                task.error = error;
                task.detector_id.clone()
            }
            None => return,
        };
        // Only stop a detector when this task is still its latest task; an old task from a
        // deleted detector must not stop a recreated detector sharing the same id.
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

    /// Records a failure of the latest task of a detector without stopping the detector.
    pub fn note_task_error(&self, detector_id: &str, error: Option<String>) {
        for task in self
            .inner
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .tasks
            .values_mut()
        {
            if task.detector_id == detector_id && task.is_latest {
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
        inner.detectors.insert(
            id,
            DetectorState {
                detector: detector.clone(),
                cache,
                last_window_end_ms: None,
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
        Ok(updated)
    }

    /// Deletes a detector and its associated jobs/state.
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
        // A historical analysis runs as a task; only a real-time start turns the detector on.
        if !is_historical {
            state.detector.running = true;
            state.detector.enabled_time_ms = Some(now);
            state.last_window_end_ms = None;
        }
        let interval_ms = state.detector.detection_interval_minutes.max(1) * 60_000;

        if !is_historical && let Some(ref sched) = self.scheduler {
            let _ = sched.register_job(JobSpec::new(
                detector_job_id(detector_id),
                "opensearch-anomaly-detection",
                interval_ms,
            ));
        }

        // Mark previous tasks for this detector as not latest.
        for t in inner.tasks.values_mut() {
            if t.detector_id == detector_id {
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
        for task in inner.tasks.values_mut() {
            if task.detector_id == detector_id
                && matches!(task.state, TaskState::Created | TaskState::Running)
            {
                task.state = TaskState::Stopped;
                task.execution_end_time_ms = Some(now);
            }
        }
        Ok(snapshot)
    }

    #[allow(clippy::too_many_arguments)]
    fn ingest_observation_locked(
        inner: &mut AdEngineInner,
        detector_id: &str,
        explicit_task_id: Option<&str>,
        entity_key: Option<&str>,
        entity: Option<&str>,
        data_start_time_ms: u64,
        data_end_time_ms: u64,
        values: &[f64],
    ) -> Result<AnomalyResultRecord, String> {
        let task_id = match explicit_task_id {
            Some(tid) => Some(tid.to_owned()),
            None => inner
                .tasks
                .values()
                .find(|t| t.detector_id == detector_id && t.is_latest)
                .map(|t| t.task_id.clone()),
        };
        let state = inner
            .detectors
            .get_mut(detector_id)
            .ok_or_else(|| format!("Can't find detector with id: {detector_id}"))?;
        let rcf_cfg = state.detector.rcf_config();
        let result_index = state
            .detector
            .result_index
            .clone()
            .unwrap_or_else(|| ".opendistro-anomaly-results".to_owned());
        let model_key = entity_key.or(entity).unwrap_or("__single_entity__");
        let res = state.cache.process_entity(model_key, &rcf_cfg, values)?;

        let record = AnomalyResultRecord {
            detector_id: detector_id.to_owned(),
            task_id: task_id.clone(),
            entity: entity.map(str::to_owned),
            entity_key: entity_key.map(str::to_owned),
            result_index,
            data_start_time_ms,
            data_end_time_ms,
            anomaly_score: res.anomaly_score,
            anomaly_grade: res.anomaly_grade,
            confidence: res.confidence,
            feature_values: values.to_vec(),
            expected_values: res.expected_values,
            attribution: res.attribution,
        };

        inner.total_windows_processed += 1;
        if res.is_anomaly {
            inner.total_anomalies_detected += 1;
        }
        if let Some(ref tid) = task_id
            && let Some(task) = inner.tasks.get_mut(tid)
        {
            task.results_written += 1;
        }
        if inner.results.len() >= DEFAULT_MAX_STORED_RESULTS {
            inner.results.remove(0);
        }
        inner.results.push(record.clone());
        Ok(record)
    }

    /// Writes `records` to the attached [`AdResultStore`], outside the engine lock.
    pub fn store_results(&self, records: &[AnomalyResultRecord]) {
        if let Some(store) = self.result_store() {
            for record in records {
                store.store(record);
            }
        }
    }

    /// Verifies `stamp` and applies a real-time window's observations, counters, task error, and
    /// cursor together under one lock acquisition. Returns `None` when the detector changed or
    /// stopped before the lock was acquired.
    pub fn apply_realtime_window_if_matches(
        &self,
        detector_id: &str,
        stamp: &DetectorRunStamp,
        start_ms: u64,
        end_ms: u64,
        observations: Result<&[EntityObservation], &str>,
    ) -> Option<Vec<AnomalyResultRecord>> {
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
            return None;
        }
        let mut records = Vec::new();
        let mut first_error = None;
        match observations {
            Ok(obs) => {
                for item in obs {
                    match Self::ingest_observation_locked(
                        &mut inner,
                        detector_id,
                        stamp.latest_task_id.as_deref(),
                        Some(item.key.as_str()),
                        item.display.as_deref(),
                        start_ms,
                        end_ms,
                        &item.values,
                    ) {
                        Ok(record) => records.push(record),
                        Err(err) => {
                            first_error.get_or_insert(err);
                        }
                    }
                }
            }
            Err(err) => {
                first_error = Some(err.to_owned());
            }
        }
        if let Some(state) = inner.detectors.get_mut(detector_id) {
            state.last_window_end_ms = Some(end_ms);
        }
        if let Some(ref tid) = stamp.latest_task_id {
            if let Some(task) = inner.tasks.get_mut(tid) {
                task.error.clone_from(&first_error);
            }
        } else {
            for task in inner.tasks.values_mut() {
                if task.detector_id == detector_id && task.is_latest {
                    task.error.clone_from(&first_error);
                }
            }
        }
        Some(records)
    }

    /// Verifies `stamp` (generation and detector version) and the historical task cursor, then
    /// applies collected windows and updates task progress/completion together under one lock
    /// acquisition, attributing all results and counters to `task_id`.
    #[allow(clippy::too_many_arguments)]
    pub fn apply_historical_windows_if_matches(
        &self,
        detector_id: &str,
        task_id: &str,
        stamp: &DetectorRunStamp,
        start_cursor: Option<u64>,
        next_cursor: u64,
        end_time_ms: u64,
        windows: &[HistoricalWindow],
        query_error: Option<String>,
    ) -> Option<Vec<AnomalyResultRecord>> {
        let now = self.now_ms();
        let mut inner = self
            .inner
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let detector_matches = inner.detector_generations.get(detector_id).copied()
            == Some(stamp.generation)
            && inner.detectors.get(detector_id).is_some_and(|s| {
                s.detector.seq_no == stamp.seq_no
                    && s.detector.primary_term == stamp.primary_term
                    && s.detector.last_update_time_ms == stamp.last_update_time_ms
            });
        let task_matches = inner.tasks.get(task_id).is_some_and(|current| {
            current.detector_id == detector_id
                && current.state == TaskState::Running
                && current.current_piece_ms == start_cursor
        });
        if !detector_matches || !task_matches {
            return None;
        }
        let mut records = Vec::new();
        let mut first_error = query_error;
        for (start_ms, end_ms, obs) in windows {
            if first_error.is_some() {
                break;
            }
            for item in obs {
                match Self::ingest_observation_locked(
                    &mut inner,
                    detector_id,
                    Some(task_id),
                    Some(item.key.as_str()),
                    item.display.as_deref(),
                    *start_ms,
                    *end_ms,
                    &item.values,
                ) {
                    Ok(record) => records.push(record),
                    Err(err) => {
                        first_error = Some(err);
                        break;
                    }
                }
            }
        }
        if let Some(error) = first_error {
            Self::finish_task_locked(&mut inner, task_id, TaskState::Failed, Some(error), now);
        } else if next_cursor >= end_time_ms {
            Self::finish_task_locked(&mut inner, task_id, TaskState::Finished, None, now);
        } else if let Some(task) = inner.tasks.get_mut(task_id) {
            task.current_piece_ms = Some(next_cursor);
        }
        Some(records)
    }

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

    fn ingest_window_for_task(
        &self,
        detector_id: &str,
        task_id: Option<&str>,
        entity: Option<&str>,
        data_start_time_ms: u64,
        data_end_time_ms: u64,
        values: &[f64],
    ) -> Result<AnomalyResultRecord, String> {
        let mut inner = self
            .inner
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let record = Self::ingest_observation_locked(
            &mut inner,
            detector_id,
            task_id,
            None,
            entity,
            data_start_time_ms,
            data_end_time_ms,
            values,
        )?;
        drop(inner);
        if let Some(store) = self.result_store() {
            store.store(&record);
        }
        Ok(record)
    }

    /// Ingests one observation window for a detector (optionally scoped to an `entity` key)
    /// and stores the resulting [`AnomalyResultRecord`].
    pub fn ingest_window(
        &self,
        detector_id: &str,
        entity: Option<&str>,
        data_start_time_ms: u64,
        data_end_time_ms: u64,
        values: &[f64],
    ) -> Result<AnomalyResultRecord, String> {
        self.ingest_window_for_task(
            detector_id,
            None,
            entity,
            data_start_time_ms,
            data_end_time_ms,
            values,
        )
    }

    /// Runs a historical batch analysis over `(timestamp_ms, entity, values)` points and marks
    /// the task [`TaskState::Finished`].
    pub fn run_historical_batch(
        &self,
        detector_id: &str,
        date_range: DetectionDateRange,
        series: &[(u64, Option<String>, Vec<f64>)],
    ) -> Result<AdTask, String> {
        let task = self.start_detector(detector_id, Some(date_range))?;
        for (ts, entity, vals) in series {
            if *ts >= date_range.start_time_ms && *ts < date_range.end_time_ms {
                let _ = self.ingest_window_for_task(
                    detector_id,
                    Some(&task.task_id),
                    entity.as_deref(),
                    *ts,
                    ts.saturating_add(60_000),
                    vals,
                )?;
            }
        }
        let end = self.now_ms();
        let mut inner = self
            .inner
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let updated = inner
            .tasks
            .get_mut(&task.task_id)
            .ok_or_else(|| "historical task vanished".to_owned())?;
        updated.state = TaskState::Finished;
        updated.execution_end_time_ms = Some(end);
        Ok(updated.clone())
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

    /// Searches stored anomaly results, optionally filtered by `detector_id` and `result_index`.
    #[must_use]
    pub fn search_results(
        &self,
        detector_id: Option<&str>,
        result_index: Option<&str>,
        size: usize,
    ) -> Vec<AnomalyResultRecord> {
        if let Some(store) = self.result_store()
            && let Some(found) = store.search(detector_id, result_index, size.max(1))
        {
            return found;
        }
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

    /// The result as OpenSearch stores and returns it: features and entities carry their names.
    #[must_use]
    pub fn result_document(&self, record: &AnomalyResultRecord) -> AdJson {
        let mut source = record.to_json();
        source.insert("schema_version", AdJson::u64(5));
        let executed = self.now_ms();
        source.insert("execution_start_time", AdJson::u64(executed));
        source.insert("execution_end_time", AdJson::u64(executed));
        let Some(detector) = self.get_detector(&record.detector_id) else {
            return source;
        };
        let named: Vec<AdJson> = detector
            .features
            .iter()
            .filter(|feature| feature.feature_enabled)
            .zip(&record.feature_values)
            .map(|(feature, value)| {
                let mut item = AdJson::object();
                item.insert("feature_id", AdJson::string(&feature.feature_id));
                item.insert("feature_name", AdJson::string(&feature.feature_name));
                item.insert("data", AdJson::f64(*value));
                item
            })
            .collect();
        source.insert("feature_data", AdJson::Array(named));
        if let Some(entity) = &record.entity {
            let parts = detector
                .category_field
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

    /// Fetches a task by ID.
    #[must_use]
    pub fn get_task(&self, task_id: &str) -> Option<AdTask> {
        self.inner
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .tasks
            .get(task_id)
            .cloned()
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
        self.inner
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .tasks
            .remove(task_id)
            .ok_or_else(|| format!("Can't find task with id: {task_id}"))
    }

    /// Snapshots runtime statistics for `/_plugins/_anomaly_detection/stats`.
    #[must_use]
    pub fn stats(&self) -> AdStats {
        let inner = self
            .inner
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut active_detectors = 0usize;
        let mut hot_entities = 0usize;
        let mut checkpointed_entities = 0usize;
        let mut tracked_memory_bytes = 0usize;
        let mut evictions = 0u64;
        for state in inner.detectors.values() {
            if state.detector.running {
                active_detectors += 1;
            }
            hot_entities += state.cache.hot_entity_count();
            checkpointed_entities += state.cache.checkpoint_count();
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
            checkpointed_entities,
            tracked_memory_bytes,
            evictions,
        }
    }

    /// Checkpoints all entity models for a detector.
    pub fn checkpoint_detector(
        &self,
        detector_id: &str,
    ) -> Result<BTreeMap<String, Vec<u8>>, String> {
        let inner = self
            .inner
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let state = inner
            .detectors
            .get(detector_id)
            .ok_or_else(|| format!("Can't find detector with id: {detector_id}"))?;
        Ok(state.cache.checkpoint_all())
    }

    /// Restores checkpointed entity models into a detector.
    pub fn restore_detector_checkpoints(
        &self,
        detector_id: &str,
        checkpoints: BTreeMap<String, Vec<u8>>,
    ) -> Result<(), String> {
        let mut inner = self
            .inner
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let state = inner
            .detectors
            .get_mut(detector_id)
            .ok_or_else(|| format!("Can't find detector with id: {detector_id}"))?;
        state.cache.restore_checkpoints(checkpoints);
        Ok(())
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
