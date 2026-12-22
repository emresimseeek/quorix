//! Top-N Query Insights tracker backing `GET /_insights/top_queries`.
//!
//! Uses a lock-light bounded rolling top-N store with atomic minimum-threshold fast-path
//! checks so recording non-top-N queries avoids acquiring the mutex once the window fills.

#![deny(unsafe_code)]

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use super::json::RelJson;
use super::ubi::now_epoch_ms;

/// Default number of top queries retained per metric (`latency`, `cpu`, `memory`).
pub const DEFAULT_TOP_N: usize = 10;

/// Default rolling window duration in milliseconds (5 minutes).
pub const DEFAULT_WINDOW_MS: u64 = 5 * 60 * 1000;

/// Metric dimension supported by `GET /_insights/top_queries?type=...`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum TopQueryMetricType {
    /// Total query execution latency (nanoseconds).
    #[default]
    Latency,
    /// Estimated CPU time consumed by query execution (nanoseconds).
    Cpu,
    /// Estimated peak memory allocated for query execution (bytes).
    Memory,
}

impl TopQueryMetricType {
    /// Parses `?type=latency|cpu|memory` (case-insensitive).
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "latency" => Ok(Self::Latency),
            "cpu" => Ok(Self::Cpu),
            "memory" => Ok(Self::Memory),
            other => Err(format!(
                "invalid top_queries type [{other}]; expected one of [latency, cpu, memory]"
            )),
        }
    }

    /// Returns the canonical OpenSearch metric name (`"latency"`, `"cpu"`, or `"memory"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Latency => "latency",
            Self::Cpu => "cpu",
            Self::Memory => "memory",
        }
    }
}

/// Measurements captured for a single search execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct QueryMeasurements {
    /// Wall-clock latency in nanoseconds.
    pub latency_ns: u64,
    /// Estimated CPU time in nanoseconds.
    pub cpu_ns: u64,
    /// Estimated memory footprint in bytes.
    pub memory_bytes: u64,
}

impl QueryMeasurements {
    /// Returns the numeric value for the requested `metric`.
    #[must_use]
    pub const fn value_for(self, metric: TopQueryMetricType) -> u64 {
        match metric {
            TopQueryMetricType::Latency => self.latency_ns,
            TopQueryMetricType::Cpu => self.cpu_ns,
            TopQueryMetricType::Memory => self.memory_bytes,
        }
    }
}

/// Input record submitted to [`TopQueriesTracker::record`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QueryObservation {
    /// Timestamp when the query finished (epoch milliseconds).
    pub timestamp_ms: u64,
    /// Target index names searched by the query.
    pub indices: Vec<String>,
    /// OpenSearch search type (`query_then_fetch`, etc.).
    pub search_type: String,
    /// Node ID executing the query.
    pub node_id: String,
    /// Total shards queried.
    pub total_shards: u64,
    /// Optional raw query JSON body (returned only when `verbose=true`).
    pub source: Option<String>,
    /// Measured latency, CPU, and memory values.
    pub measurements: QueryMeasurements,
}

/// Stored top-N query record returned by `GET /_insights/top_queries`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TopQueryEntry {
    /// Unique query record identifier.
    pub id: String,
    /// Epoch timestamp in milliseconds.
    pub timestamp_ms: u64,
    /// Indices targeted by the query.
    pub indices: Vec<String>,
    /// Search type string.
    pub search_type: String,
    /// Node identifier.
    pub node_id: String,
    /// Total shards queried.
    pub total_shards: u64,
    /// Grouping key (`"NONE"` by default).
    pub group_by: String,
    /// Optional raw query source (included when `verbose=true`).
    pub source: Option<String>,
    /// Recorded latency/cpu/memory measurements.
    pub measurements: QueryMeasurements,
}

impl TopQueryEntry {
    /// Serializes this entry into the OpenSearch 3.10.1 `top_queries` element schema.
    #[must_use]
    pub fn to_json(&self, verbose: bool) -> RelJson {
        let mut obj = RelJson::object();
        obj.insert("id", RelJson::string(&self.id));
        obj.insert("timestamp", RelJson::u64(self.timestamp_ms));
        obj.insert(
            "indices",
            RelJson::Array(self.indices.iter().map(RelJson::string).collect()),
        );
        obj.insert("search_type", RelJson::string(&self.search_type));
        obj.insert("node_id", RelJson::string(&self.node_id));
        obj.insert("total_shards", RelJson::u64(self.total_shards));
        obj.insert("group_by", RelJson::string(&self.group_by));

        let mut phase_map = RelJson::object();
        phase_map.insert(
            "query",
            RelJson::u64(self.measurements.latency_ns / 1_000_000),
        );
        obj.insert("phase_latency_map", phase_map);

        let mut measurements = RelJson::object();
        let mut lat = RelJson::object();
        lat.insert("number", RelJson::u64(self.measurements.latency_ns));
        lat.insert("count", RelJson::u64(1));
        lat.insert("aggregationType", RelJson::string("NONE"));
        measurements.insert("latency", lat);

        let mut cpu = RelJson::object();
        cpu.insert("number", RelJson::u64(self.measurements.cpu_ns));
        cpu.insert("count", RelJson::u64(1));
        cpu.insert("aggregationType", RelJson::string("NONE"));
        measurements.insert("cpu", cpu);

        let mut mem = RelJson::object();
        mem.insert("number", RelJson::u64(self.measurements.memory_bytes));
        mem.insert("count", RelJson::u64(1));
        mem.insert("aggregationType", RelJson::string("NONE"));
        measurements.insert("memory", mem);
        obj.insert("measurements", measurements);

        if verbose && let Some(ref src) = self.source {
            obj.insert("source", RelJson::string(src));
        }
        obj
    }
}

#[derive(Debug, Default)]
struct TrackerInner {
    latency: Vec<TopQueryEntry>,
    cpu: Vec<TopQueryEntry>,
    memory: Vec<TopQueryEntry>,
}

/// Lock-light bounded rolling top-N query tracker for latency, CPU, and memory.
#[derive(Debug)]
pub struct TopQueriesTracker {
    max_top_n: usize,
    window_ms: u64,
    next_id: AtomicU64,
    total_recorded: AtomicU64,
    // Fast-path admission thresholds (0 while the bucket has < max_top_n entries).
    min_latency_ns: AtomicU64,
    min_cpu_ns: AtomicU64,
    min_memory_bytes: AtomicU64,
    inner: Mutex<TrackerInner>,
}

impl Default for TopQueriesTracker {
    fn default() -> Self {
        Self::new(DEFAULT_TOP_N, DEFAULT_WINDOW_MS)
    }
}

impl TopQueriesTracker {
    /// Creates a new tracker retaining up to `max_top_n` queries per metric within `window_ms`.
    #[must_use]
    pub fn new(max_top_n: usize, window_ms: u64) -> Self {
        Self {
            max_top_n: max_top_n.max(1),
            window_ms: window_ms.max(1),
            next_id: AtomicU64::new(1),
            total_recorded: AtomicU64::new(0),
            min_latency_ns: AtomicU64::new(0),
            min_cpu_ns: AtomicU64::new(0),
            min_memory_bytes: AtomicU64::new(0),
            inner: Mutex::new(TrackerInner::default()),
        }
    }

    /// Returns the configured maximum top-N size per metric.
    #[must_use]
    pub const fn max_top_n(&self) -> usize {
        self.max_top_n
    }

    /// Returns the configured rolling window duration in milliseconds.
    #[must_use]
    pub const fn window_ms(&self) -> u64 {
        self.window_ms
    }

    /// Returns the total number of queries observed since tracker creation.
    #[must_use]
    pub fn total_recorded(&self) -> u64 {
        self.total_recorded.load(Ordering::Relaxed)
    }

    /// Records a search observation across latency, CPU, and memory top-N buckets.
    ///
    /// Uses relaxed atomic threshold comparisons so queries smaller than every current
    /// top-N entry avoid locking the mutex altogether.
    pub fn record(&self, obs: QueryObservation) {
        self.total_recorded.fetch_add(1, Ordering::Relaxed);
        let admit_lat = obs.measurements.latency_ns >= self.min_latency_ns.load(Ordering::Relaxed);
        let admit_cpu = obs.measurements.cpu_ns >= self.min_cpu_ns.load(Ordering::Relaxed);
        let admit_mem =
            obs.measurements.memory_bytes >= self.min_memory_bytes.load(Ordering::Relaxed);
        if !admit_lat && !admit_cpu && !admit_mem {
            return;
        }

        let id_num = self.next_id.fetch_add(1, Ordering::Relaxed);
        let entry = TopQueryEntry {
            id: format!("q-{id_num:08x}"),
            timestamp_ms: obs.timestamp_ms,
            indices: obs.indices,
            search_type: obs.search_type,
            node_id: obs.node_id,
            total_shards: obs.total_shards,
            group_by: "NONE".to_owned(),
            source: obs.source,
            measurements: obs.measurements,
        };

        let cutoff = obs.timestamp_ms.saturating_sub(self.window_ms);
        let mut inner = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);

        if admit_lat {
            let min = insert_and_trim(
                &mut inner.latency,
                entry.clone(),
                TopQueryMetricType::Latency,
                self.max_top_n,
                cutoff,
            );
            self.min_latency_ns.store(min, Ordering::Relaxed);
        }
        if admit_cpu {
            let min = insert_and_trim(
                &mut inner.cpu,
                entry.clone(),
                TopQueryMetricType::Cpu,
                self.max_top_n,
                cutoff,
            );
            self.min_cpu_ns.store(min, Ordering::Relaxed);
        }
        if admit_mem {
            let min = insert_and_trim(
                &mut inner.memory,
                entry,
                TopQueryMetricType::Memory,
                self.max_top_n,
                cutoff,
            );
            self.min_memory_bytes.store(min, Ordering::Relaxed);
        }
    }

    /// Queries the top-N entries for `metric` filtered by optional `[from_ms, to_ms]` bounds.
    #[must_use]
    pub fn top_queries(
        &self,
        metric: TopQueryMetricType,
        from_ms: Option<u64>,
        to_ms: Option<u64>,
    ) -> Vec<TopQueryEntry> {
        let now = now_epoch_ms();
        let default_cutoff = now.saturating_sub(self.window_ms);
        let mut inner = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);

        let bucket = match metric {
            TopQueryMetricType::Latency => &mut inner.latency,
            TopQueryMetricType::Cpu => &mut inner.cpu,
            TopQueryMetricType::Memory => &mut inner.memory,
        };

        // Only apply rolling-window eviction when no explicit historical `from_ms` is given.
        if from_ms.is_none() {
            bucket.retain(|e| e.timestamp_ms >= default_cutoff);
            let new_min = compute_threshold(bucket, metric, self.max_top_n);
            match metric {
                TopQueryMetricType::Latency => {
                    self.min_latency_ns.store(new_min, Ordering::Relaxed)
                }
                TopQueryMetricType::Cpu => self.min_cpu_ns.store(new_min, Ordering::Relaxed),
                TopQueryMetricType::Memory => {
                    self.min_memory_bytes.store(new_min, Ordering::Relaxed)
                }
            }
        }

        let mut results: Vec<TopQueryEntry> = bucket
            .iter()
            .filter(|e| {
                from_ms.is_none_or(|f| e.timestamp_ms >= f)
                    && to_ms.is_none_or(|t| e.timestamp_ms <= t)
            })
            .cloned()
            .collect();
        results.sort_by(|a, b| {
            b.measurements
                .value_for(metric)
                .cmp(&a.measurements.value_for(metric))
                .then_with(|| b.timestamp_ms.cmp(&a.timestamp_ms))
        });
        results.truncate(self.max_top_n);
        results
    }

    /// Serializes the OpenSearch 3.10.1 `{ "top_queries": [...] }` response JSON.
    #[must_use]
    pub fn top_queries_json(
        &self,
        metric: TopQueryMetricType,
        from_ms: Option<u64>,
        to_ms: Option<u64>,
        verbose: bool,
    ) -> RelJson {
        let entries = self.top_queries(metric, from_ms, to_ms);
        let mut resp = RelJson::object();
        resp.insert(
            "top_queries",
            RelJson::Array(entries.iter().map(|e| e.to_json(verbose)).collect()),
        );
        resp
    }
}

fn insert_and_trim(
    bucket: &mut Vec<TopQueryEntry>,
    entry: TopQueryEntry,
    metric: TopQueryMetricType,
    max_top_n: usize,
    cutoff_ms: u64,
) -> u64 {
    bucket.retain(|e| e.timestamp_ms >= cutoff_ms);
    bucket.push(entry);
    bucket.sort_by(|a, b| {
        b.measurements
            .value_for(metric)
            .cmp(&a.measurements.value_for(metric))
            .then_with(|| b.timestamp_ms.cmp(&a.timestamp_ms))
    });
    if bucket.len() > max_top_n {
        bucket.truncate(max_top_n);
    }
    compute_threshold(bucket, metric, max_top_n)
}

fn compute_threshold(
    bucket: &[TopQueryEntry],
    metric: TopQueryMetricType,
    max_top_n: usize,
) -> u64 {
    if bucket.len() < max_top_n {
        0
    } else {
        bucket
            .last()
            .map_or(0, |e| e.measurements.value_for(metric))
    }
}
