//! OpenSearch 3.10 pull-based ingestion engine.
//!
//! - Pluggable [`PullIngestionSource`] streams partitioned NDJSON/JSON records from
//!   [`QuorixObjectStore`] via [`ObjectStorePullSource`], preserving a monotonic
//!   `(object_key, line_offset)` [`ShardOffsetPointer`].
//! - [`ShardPullPoller`] checkpoints `(paused, object_key, record_offset, total_ingested,
//!   last_error, primary_term)` atomically as `pull_offset_<gen:016x>.qmeta`
//!   (`write` -> `fsync` -> `atomic_rename` -> `fsync_dir`) through [`StorageIo`], so a newly
//!   promoted primary resumes at the exact committed offset with zero duplicates.
//! - Enforces DWPT-buffer and disk-watermark backpressure, and honors `Drop` vs `Block`
//!   malformed-record error strategies.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`).

#![deny(unsafe_code)]

use std::collections::BTreeMap;
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, RwLock};

use quorix_common::{BoxFuture, QuorixError, QuorixResult};
use quorix_storage::{
    AlignedBufPool, ObjectStoreError, OpenFlags, PAGE_SIZE, QuorixObjectStore, RandomReadWrite,
    StorageIo, SyncMode,
};
use serde::{Deserialize, Serialize};
use xxhash_rust::xxh3::xxh3_128;

/// Canonical prefix for durable pull-offset checkpoint files.
pub const PULL_OFFSET_PREFIX: &str = "pull_offset_";
/// Canonical suffix for durable pull-offset checkpoint files.
pub const PULL_OFFSET_SUFFIX: &str = ".qmeta";
/// Maximum size of a single checkpoint file accepted during recovery.
pub const MAX_PULL_OFFSET_FILE_BYTES: usize = 8 * 1024 * 1024;
/// Default number of records fetched per poller batch.
pub const DEFAULT_POLL_BATCH_SIZE: usize = 100;
/// Default DWPT buffer high-water ratio before polling is throttled.
pub const DEFAULT_MAX_BUFFER_RATIO: f64 = 0.90;
/// Default disk usage high-water ratio before polling is throttled.
pub const DEFAULT_HIGH_WATERMARK_RATIO: f64 = 0.95;

const CHECKPOINT_MAGIC: [u8; 8] = *b"QPULL001";

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn store_error(context: &str, err: ObjectStoreError) -> QuorixError {
    QuorixError::Internal {
        reason: format!("{context}: {err}"),
        caused_by: None,
    }
}

/// OpenSearch 3.10 pull-ingestion source type setting.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum IngestionSourceType {
    /// Built-in object-store source (`S3`/`SimObjectStore`/local object store).
    #[default]
    ObjectStore,
    /// Custom pluggable source implementation identifier.
    Custom(String),
}

/// Pointer initialization/reset mode for a shard poller.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum PointerInitReset {
    /// Start at the earliest available record.
    #[default]
    Earliest,
    /// Start after the latest available record.
    Latest,
    /// Reset to an absolute global record offset.
    ResetByOffset(u64),
    /// Reset to the first object/record at or after a Unix epoch millisecond timestamp.
    ResetByTimestamp(u64),
}

/// Malformed-record handling policy for pull ingestion.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum IngestionErrorStrategy {
    /// Skip malformed records, increment `failed_docs`, and continue polling.
    #[default]
    Drop,
    /// Halt polling on the first malformed/failed record and surface the error.
    Block,
}

impl IngestionErrorStrategy {
    /// OpenSearch state response `error_policy` string (`DROP` / `BLOCK`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Drop => "DROP",
            Self::Block => "BLOCK",
        }
    }
}

/// Per-shard pull-ingestion configuration.
#[derive(Debug, Clone, PartialEq)]
pub struct PullIngestionConfig {
    /// Target index name.
    pub index_name: String,
    /// Target shard id.
    pub shard_id: u32,
    /// Configured source type.
    pub source_type: IngestionSourceType,
    /// Object-store key prefix (objects live under `<prefix>/shard_<id>/` or `<prefix>/`).
    pub prefix: String,
    /// Initial pointer reset policy.
    pub pointer_init_reset: PointerInitReset,
    /// Malformed/failed record policy.
    pub error_strategy: IngestionErrorStrategy,
    /// Maximum records fetched in one poller batch.
    pub poll_batch_size: usize,
    /// Pause polling when `dwpt_buffer_ratio >= max_buffer_ratio`.
    pub max_buffer_ratio: f64,
    /// Pause polling when `disk_usage_ratio >= high_watermark_ratio`.
    pub high_watermark_ratio: f64,
}

impl Default for PullIngestionConfig {
    fn default() -> Self {
        Self {
            index_name: String::new(),
            shard_id: 0,
            source_type: IngestionSourceType::ObjectStore,
            prefix: String::new(),
            pointer_init_reset: PointerInitReset::Earliest,
            error_strategy: IngestionErrorStrategy::Drop,
            poll_batch_size: DEFAULT_POLL_BATCH_SIZE,
            max_buffer_ratio: DEFAULT_MAX_BUFFER_RATIO,
            high_watermark_ratio: DEFAULT_HIGH_WATERMARK_RATIO,
        }
    }
}

impl PullIngestionConfig {
    /// Creates a configuration for `index_name` shard `shard_id` with default thresholds.
    #[must_use]
    pub fn new(index_name: impl Into<String>, shard_id: u32) -> Self {
        Self {
            index_name: index_name.into(),
            shard_id,
            ..Self::default()
        }
    }

    /// Overrides the object-store prefix.
    #[must_use]
    pub fn with_prefix(mut self, prefix: impl Into<String>) -> Self {
        self.prefix = prefix.into();
        self
    }

    /// Overrides the pointer initialization policy.
    #[must_use]
    pub const fn with_pointer_init_reset(mut self, reset: PointerInitReset) -> Self {
        self.pointer_init_reset = reset;
        self
    }

    /// Overrides the malformed-record error strategy.
    #[must_use]
    pub const fn with_error_strategy(mut self, strategy: IngestionErrorStrategy) -> Self {
        self.error_strategy = strategy;
        self
    }

    /// Overrides the poll batch size (clamped to at least 1).
    #[must_use]
    pub const fn with_poll_batch_size(mut self, batch_size: usize) -> Self {
        self.poll_batch_size = batch_size;
        self
    }

    /// Overrides the DWPT buffer backpressure threshold.
    #[must_use]
    pub const fn with_max_buffer_ratio(mut self, ratio: f64) -> Self {
        self.max_buffer_ratio = ratio;
        self
    }

    /// Overrides the disk usage watermark threshold.
    #[must_use]
    pub const fn with_high_watermark_ratio(mut self, ratio: f64) -> Self {
        self.high_watermark_ratio = ratio;
        self
    }
}

/// Monotonic `(object_key, line_offset)` shard ingestion pointer.
#[derive(Debug, Clone, Default, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct ShardOffsetPointer {
    /// Current object key (empty before the first object).
    pub object_key: String,
    /// Next unread zero-based line index within `object_key`.
    pub line_offset: u64,
}

impl ShardOffsetPointer {
    /// Creates a pointer at line `line_offset` of `object_key`.
    #[must_use]
    pub fn new(object_key: impl Into<String>, line_offset: u64) -> Self {
        Self {
            object_key: object_key.into(),
            line_offset,
        }
    }

    /// Returns `true` when this pointer has not been positioned on an object yet.
    #[must_use]
    pub fn is_uninitialized(&self) -> bool {
        self.object_key.is_empty()
    }
}

impl fmt::Display for ShardOffsetPointer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}@{}", self.object_key, self.line_offset)
    }
}

/// A single NDJSON line emitted by a [`PullIngestionSource`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceRecord {
    /// Object key the record was read from.
    pub object_key: String,
    /// Zero-based line index inside the object.
    pub line_offset: u64,
    /// Pointer that resumes immediately after this record.
    pub pointer_after: ShardOffsetPointer,
    /// Raw bytes of the NDJSON line (UTF-8 JSON document expected).
    pub payload: Vec<u8>,
}

/// Batch returned by [`PullIngestionSource::fetch_batch`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SourceBatch {
    /// Records in deterministic source order.
    pub records: Vec<SourceRecord>,
    /// Pointer to resume from after this batch.
    pub next_pointer: ShardOffsetPointer,
    /// `true` when no further records currently exist in the source.
    pub exhausted: bool,
}

/// Object-safe pull-ingestion source contract (`BoxFuture` compatible).
pub trait PullIngestionSource: Send + Sync + fmt::Debug + 'static {
    /// Resolves `reset` into a concrete starting [`ShardOffsetPointer`].
    fn resolve_pointer<'a>(
        &'a self,
        reset: &'a PointerInitReset,
    ) -> BoxFuture<'a, QuorixResult<ShardOffsetPointer>>;

    /// Fetches up to `max_records` records starting at `pointer`.
    fn fetch_batch<'a>(
        &'a self,
        pointer: &'a ShardOffsetPointer,
        max_records: usize,
    ) -> BoxFuture<'a, QuorixResult<SourceBatch>>;
}

/// Object-store backed partitioned NDJSON/JSON pull source.
#[derive(Debug)]
pub struct ObjectStorePullSource {
    store: Arc<dyn QuorixObjectStore>,
    index_name: String,
    shard_id: u32,
    prefix: String,
}

impl ObjectStorePullSource {
    /// Creates a source reading objects under `<prefix>/shard_<shard_id>/` or `<prefix>/`.
    #[must_use]
    pub fn new(
        store: Arc<dyn QuorixObjectStore>,
        index_name: impl Into<String>,
        shard_id: u32,
        prefix: impl Into<String>,
    ) -> Self {
        Self {
            store,
            index_name: index_name.into(),
            shard_id,
            prefix: prefix.into(),
        }
    }

    /// Creates a source from [`PullIngestionConfig`].
    #[must_use]
    pub fn from_config(store: Arc<dyn QuorixObjectStore>, config: &PullIngestionConfig) -> Self {
        Self::new(
            store,
            config.index_name.clone(),
            config.shard_id,
            config.prefix.clone(),
        )
    }

    /// Underlying object store handle.
    #[must_use]
    pub fn store(&self) -> &Arc<dyn QuorixObjectStore> {
        &self.store
    }

    /// Target index name.
    #[must_use]
    pub fn index_name(&self) -> &str {
        &self.index_name
    }

    /// Target shard id.
    #[must_use]
    pub const fn shard_id(&self) -> u32 {
        self.shard_id
    }

    /// Configured key prefix.
    #[must_use]
    pub fn prefix(&self) -> &str {
        &self.prefix
    }

    fn base_prefix(&self) -> String {
        self.prefix
            .trim_start_matches('/')
            .trim_end_matches('/')
            .to_owned()
    }

    fn shard_prefix(&self) -> String {
        let base = self.base_prefix();
        if base.is_empty() {
            format!("shard_{}", self.shard_id)
        } else {
            format!("{base}/shard_{}", self.shard_id)
        }
    }

    async fn list_sorted_objects(&self) -> QuorixResult<Vec<quorix_storage::ObjectMeta>> {
        let mut objects = self
            .store
            .list_prefix(&self.shard_prefix())
            .await
            .map_err(|err| store_error("pull ingestion list_prefix failed", err))?;
        if objects.is_empty() {
            let base = self.base_prefix();
            objects = self
                .store
                .list_prefix(&base)
                .await
                .map_err(|err| store_error("pull ingestion list_prefix failed", err))?;
        }
        objects.retain(|meta| !meta.path.ends_with('/'));
        objects.sort_by(|a, b| a.path.cmp(&b.path));
        Ok(objects)
    }

    async fn read_object_lines(&self, key: &str) -> QuorixResult<Vec<Vec<u8>>> {
        let (data, _) = self
            .store
            .get_bytes(key)
            .await
            .map_err(|err| store_error("pull ingestion get_bytes failed", err))?;
        Ok(split_ndjson_lines(&data))
    }
}

fn split_ndjson_lines(data: &[u8]) -> Vec<Vec<u8>> {
    if data.is_empty() {
        return Vec::new();
    }
    let mut lines: Vec<Vec<u8>> = data.split(|&b| b == b'\n').map(<[u8]>::to_vec).collect();
    if data.ends_with(b"\n") {
        lines.pop();
    }
    for line in &mut lines {
        if line.last() == Some(&b'\r') {
            line.pop();
        }
    }
    lines
}

impl PullIngestionSource for ObjectStorePullSource {
    fn resolve_pointer<'a>(
        &'a self,
        reset: &'a PointerInitReset,
    ) -> BoxFuture<'a, QuorixResult<ShardOffsetPointer>> {
        Box::pin(async move {
            let objects = self.list_sorted_objects().await?;
            let Some(first) = objects.first() else {
                return Ok(ShardOffsetPointer::default());
            };
            match reset {
                PointerInitReset::Earliest => Ok(ShardOffsetPointer::new(first.path.clone(), 0)),
                PointerInitReset::Latest => {
                    let last = objects.last().unwrap_or(first);
                    let lines = self.read_object_lines(&last.path).await?;
                    Ok(ShardOffsetPointer::new(
                        last.path.clone(),
                        lines.len() as u64,
                    ))
                }
                PointerInitReset::ResetByOffset(initial_offset) => {
                    let mut offset = *initial_offset;
                    for meta in &objects {
                        let lines = self.read_object_lines(&meta.path).await?;
                        let count = lines.len() as u64;
                        if offset < count {
                            return Ok(ShardOffsetPointer::new(meta.path.clone(), offset));
                        }
                        offset = offset.saturating_sub(count);
                    }
                    let last = objects.last().unwrap_or(first);
                    let lines = self.read_object_lines(&last.path).await?;
                    Ok(ShardOffsetPointer::new(
                        last.path.clone(),
                        lines.len() as u64,
                    ))
                }
                PointerInitReset::ResetByTimestamp(ts_ms) => {
                    if let Some(meta) = objects
                        .iter()
                        .find(|meta| meta.last_modified_unix_ms >= *ts_ms)
                    {
                        return Ok(ShardOffsetPointer::new(meta.path.clone(), 0));
                    }
                    let last = objects.last().unwrap_or(first);
                    let lines = self.read_object_lines(&last.path).await?;
                    Ok(ShardOffsetPointer::new(
                        last.path.clone(),
                        lines.len() as u64,
                    ))
                }
            }
        })
    }

    fn fetch_batch<'a>(
        &'a self,
        pointer: &'a ShardOffsetPointer,
        max_records: usize,
    ) -> BoxFuture<'a, QuorixResult<SourceBatch>> {
        Box::pin(async move {
            let objects = self.list_sorted_objects().await?;
            let max_records = max_records.max(1);
            if objects.is_empty() {
                return Ok(SourceBatch {
                    records: Vec::new(),
                    next_pointer: ShardOffsetPointer::default(),
                    exhausted: true,
                });
            }

            let start_index = if pointer.object_key.is_empty() {
                0
            } else if let Some(idx) = objects.iter().position(|m| m.path == pointer.object_key) {
                idx
            } else {
                // Pointer references an object no longer present: continue at the next greater key.
                match objects.iter().position(|m| m.path > pointer.object_key) {
                    Some(idx) => idx,
                    None => {
                        let last = objects.last().expect("non-empty objects");
                        let lines = self.read_object_lines(&last.path).await?;
                        return Ok(SourceBatch {
                            records: Vec::new(),
                            next_pointer: ShardOffsetPointer::new(
                                last.path.clone(),
                                lines.len() as u64,
                            ),
                            exhausted: true,
                        });
                    }
                }
            };

            let mut records = Vec::with_capacity(max_records.min(1024));
            let mut last_pointer = pointer.clone();

            for (offset_idx, meta) in objects.iter().enumerate().skip(start_index) {
                let lines = self.read_object_lines(&meta.path).await?;
                let mut line_idx = if offset_idx == start_index
                    && meta.path == pointer.object_key
                    && !pointer.is_uninitialized()
                {
                    pointer.line_offset.min(lines.len() as u64) as usize
                } else {
                    0
                };

                while line_idx < lines.len() {
                    let payload = lines[line_idx].clone();
                    let next_line = line_idx as u64 + 1;
                    let pointer_after = ShardOffsetPointer::new(meta.path.clone(), next_line);
                    last_pointer = pointer_after.clone();
                    line_idx += 1;
                    if payload.iter().all(u8::is_ascii_whitespace) {
                        continue;
                    }
                    records.push(SourceRecord {
                        object_key: meta.path.clone(),
                        line_offset: next_line - 1,
                        pointer_after,
                        payload,
                    });
                    if records.len() >= max_records {
                        return Ok(SourceBatch {
                            records,
                            next_pointer: last_pointer,
                            exhausted: false,
                        });
                    }
                }
            }

            // Reached end of all currently listed objects.
            let last = objects.last().expect("non-empty objects");
            let lines = self.read_object_lines(&last.path).await?;
            let end_pointer = ShardOffsetPointer::new(last.path.clone(), lines.len() as u64);
            let next_pointer = if end_pointer > last_pointer {
                end_pointer
            } else {
                last_pointer
            };
            Ok(SourceBatch {
                records,
                next_pointer,
                exhausted: true,
            })
        })
    }
}

/// Full-backpressure signal supplied by the indexing/disk subsystem each poll.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct BackpressureSignal {
    /// Current DWPT indexing buffer utilization ratio (`0.0..=1.0`).
    pub dwpt_buffer_ratio: f64,
    /// Current disk usage ratio (`0.0..=1.0`).
    pub disk_usage_ratio: f64,
}

impl BackpressureSignal {
    /// Creates a backpressure signal with the given ratios.
    #[must_use]
    pub const fn new(dwpt_buffer_ratio: f64, disk_usage_ratio: f64) -> Self {
        Self {
            dwpt_buffer_ratio,
            disk_usage_ratio,
        }
    }

    /// Returns `true` when either configured threshold is reached.
    #[must_use]
    pub fn is_backpressured(&self, max_buffer_ratio: f64, high_watermark_ratio: f64) -> bool {
        self.dwpt_buffer_ratio >= max_buffer_ratio || self.disk_usage_ratio >= high_watermark_ratio
    }
}

/// Object-safe sink receiving validated JSON documents from a poller.
pub trait PullIngestionSink: Send + Sync + fmt::Debug + 'static {
    /// Indexes a single validated JSON document payload from `index_name` shard `shard_id`.
    fn ingest_document<'a>(
        &'a self,
        index_name: &'a str,
        shard_id: u32,
        payload: &'a [u8],
    ) -> BoxFuture<'a, QuorixResult<()>>;
}

/// Poller lifecycle state surfaced by `_ingestion/_state`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum PollerState {
    /// Actively polling the configured source.
    Polling,
    /// Temporarily throttled by DWPT buffer or disk-watermark backpressure.
    PollingPausedByBackpressure,
    /// Explicitly paused via `_ingestion/_pause` (durable across failover).
    Paused,
    /// Explicitly stopped.
    Stopped,
    /// Halted after a `Block`-strategy failure.
    Failed,
}

impl PollerState {
    /// OpenSearch `poller_state` JSON string.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Polling => "POLLING",
            Self::PollingPausedByBackpressure => "POLLING_PAUSED_BY_BACKPRESSURE",
            Self::Paused => "PAUSED",
            Self::Stopped => "STOPPED",
            Self::Failed => "FAILED",
        }
    }
}

/// Snapshot of a shard poller state returned by `ShardPullPoller::state_snapshot` and the HTTP
/// `_ingestion/_state` API.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShardIngestionState {
    /// Shard id.
    pub shard_id: u32,
    /// Current poller state.
    pub poller_state: PollerState,
    /// Configured error policy.
    pub error_policy: IngestionErrorStrategy,
    /// `true` when explicitly paused.
    pub poller_paused: bool,
    /// Human-readable last poller error/message.
    pub poller_message: String,
    /// `true` when a `Block` error halted writes for this shard.
    pub write_block_enabled: bool,
    /// Pointer at the start of the last processed batch.
    pub batch_start_pointer: Option<ShardOffsetPointer>,
    /// Total documents successfully ingested.
    pub ingested_docs: u64,
    /// Total malformed/failed documents skipped or blocking.
    pub failed_docs: u64,
}

impl ShardIngestionState {
    fn paused_state(&mut self) {
        self.poller_state = PollerState::Paused;
        self.poller_paused = true;
    }

    fn resumed_state(&mut self) {
        self.poller_state = PollerState::Polling;
        self.poller_paused = false;
        self.poller_message.clear();
        self.write_block_enabled = false;
    }
}

/// Result of one poller step.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PollOutcome {
    /// One batch was fetched and processed.
    Polled {
        /// Documents handed to the sink successfully.
        docs_ingested: usize,
        /// Malformed/failed documents encountered in the batch.
        docs_failed: usize,
        /// Pointer to resume from next.
        next_pointer: ShardOffsetPointer,
        /// `true` when the source currently has no further records.
        at_end: bool,
    },
    /// Polling was throttled by DWPT/disk backpressure; no offset moved.
    Backpressured,
    /// Polling skipped because the poller is explicitly paused.
    Paused,
    /// Polling skipped because the poller is stopped.
    Stopped,
    /// Polling halted by a `Block` error strategy failure.
    Failed,
}

/// Durable per-shard checkpoint snapshot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PullCheckpoint {
    /// Durable checkpoint generation.
    pub generation: u64,
    /// Durable explicit paused flag.
    pub paused: bool,
    /// Whether `object_key`/`record_offset` hold a concrete pointer.
    pub has_pointer: bool,
    /// Current object key.
    pub object_key: String,
    /// Next unread line offset within `object_key`.
    pub record_offset: u64,
    /// Total documents successfully ingested.
    pub total_ingested: u64,
    /// Total failed documents.
    pub failed_docs: u64,
    /// Last error/message.
    pub last_error: String,
    /// Shard primary term at checkpoint time.
    pub primary_term: u64,
    /// Poller state at checkpoint time.
    pub poller_state: PollerState,
    /// Poller message at checkpoint time.
    pub poller_message: String,
    /// Write-block flag at checkpoint time.
    pub write_block_enabled: bool,
}

impl PullCheckpoint {
    /// Returns the concrete pointer when the checkpoint has one.
    #[must_use]
    pub fn pointer(&self) -> Option<ShardOffsetPointer> {
        self.has_pointer
            .then(|| ShardOffsetPointer::new(self.object_key.clone(), self.record_offset))
    }
}

struct PollerInner {
    poller_state: PollerState,
    paused: bool,
    write_block_enabled: bool,
    pointer: Option<ShardOffsetPointer>,
    batch_start_pointer: Option<ShardOffsetPointer>,
    total_ingested: u64,
    failed_docs: u64,
    last_error: String,
    poller_message: String,
    primary_term: u64,
}

impl PollerInner {
    fn new(primary_term: u64) -> Self {
        Self {
            poller_state: PollerState::Polling,
            paused: false,
            write_block_enabled: false,
            pointer: None,
            batch_start_pointer: None,
            total_ingested: 0,
            failed_docs: 0,
            last_error: String::new(),
            poller_message: String::new(),
            primary_term,
        }
    }
}

/// Durable per-shard pull poller with atomic offset checkpointing, backpressure throttling, and
/// Drop/Block error handling.
pub struct ShardPullPoller<S: StorageIo> {
    io: Arc<S>,
    buf_pool: Arc<AlignedBufPool>,
    shard_dir: PathBuf,
    config: PullIngestionConfig,
    source: Arc<dyn PullIngestionSource>,
    sink: Arc<dyn PullIngestionSink>,
    state: Mutex<PollerInner>,
    poll_lock: tokio::sync::Mutex<()>,
    checkpoint_lock: tokio::sync::Mutex<()>,
    last_checkpoint_gen: AtomicU64,
}

impl<S: StorageIo> fmt::Debug for ShardPullPoller<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ShardPullPoller")
            .field("index_name", &self.config.index_name)
            .field("shard_id", &self.config.shard_id)
            .field("shard_dir", &self.shard_dir)
            .finish()
    }
}

/// Formats a pull-offset checkpoint filename `pull_offset_<gen:016x>.qmeta`.
#[must_use]
pub fn pull_offset_filename(generation: u64) -> String {
    format!("{PULL_OFFSET_PREFIX}{generation:016x}{PULL_OFFSET_SUFFIX}")
}

fn parse_pull_offset_filename(name: &str) -> Option<u64> {
    let hex = name
        .strip_prefix(PULL_OFFSET_PREFIX)?
        .strip_suffix(PULL_OFFSET_SUFFIX)?;
    if hex.len() != 16 {
        return None;
    }
    u64::from_str_radix(hex, 16).ok()
}

impl<S: StorageIo> ShardPullPoller<S> {
    /// Creates a poller positioned by `config.pointer_init_reset` unless a durable checkpoint is
    /// loaded via [`Self::open`] or [`Self::load_checkpoint`].
    #[must_use]
    pub fn new(
        io: Arc<S>,
        shard_dir: PathBuf,
        config: PullIngestionConfig,
        source: Arc<dyn PullIngestionSource>,
        sink: Arc<dyn PullIngestionSink>,
    ) -> Self {
        Self {
            io,
            buf_pool: AlignedBufPool::with_capacity(4),
            shard_dir,
            config,
            source,
            sink,
            state: Mutex::new(PollerInner::new(0)),
            poll_lock: tokio::sync::Mutex::new(()),
            checkpoint_lock: tokio::sync::Mutex::new(()),
            last_checkpoint_gen: AtomicU64::new(0),
        }
    }

    /// Creates a poller and automatically resumes from the latest durable
    /// `pull_offset_<gen>.qmeta` checkpoint in `shard_dir`, preserving `paused`, pointer,
    /// counters, error state, and primary term across failover.
    pub async fn open(
        io: Arc<S>,
        shard_dir: PathBuf,
        config: PullIngestionConfig,
        source: Arc<dyn PullIngestionSource>,
        sink: Arc<dyn PullIngestionSink>,
    ) -> QuorixResult<Self> {
        let poller = Self::new(io, shard_dir, config, source, sink);
        poller.load_checkpoint().await?;
        Ok(poller)
    }

    /// Alias for [`Self::open`] for primary failover recovery call sites.
    pub async fn recover(
        io: Arc<S>,
        shard_dir: PathBuf,
        config: PullIngestionConfig,
        source: Arc<dyn PullIngestionSource>,
        sink: Arc<dyn PullIngestionSink>,
    ) -> QuorixResult<Self> {
        Self::open(io, shard_dir, config, source, sink).await
    }

    /// Overrides the internal aligned buffer pool.
    #[must_use]
    pub fn with_buf_pool(mut self, buf_pool: Arc<AlignedBufPool>) -> Self {
        self.buf_pool = buf_pool;
        self
    }

    /// Sets the shard primary term recorded in future checkpoints.
    #[must_use]
    pub fn with_primary_term(self, primary_term: u64) -> Self {
        self.set_primary_term(primary_term);
        self
    }

    /// Updates the shard primary term recorded in future checkpoints.
    pub fn set_primary_term(&self, primary_term: u64) {
        lock(&self.state).primary_term = primary_term;
    }

    /// Returns the poller configuration.
    #[must_use]
    pub fn config(&self) -> &PullIngestionConfig {
        &self.config
    }

    /// Returns the shard directory containing checkpoint files.
    #[must_use]
    pub fn shard_dir(&self) -> &Path {
        &self.shard_dir
    }

    /// Returns the configured shard id.
    #[must_use]
    pub const fn shard_id(&self) -> u32 {
        self.config.shard_id
    }

    /// Loads the latest durable checkpoint (if any) into this poller.
    pub async fn load_checkpoint(&self) -> QuorixResult<Option<PullCheckpoint>> {
        let Some(cp) = load_latest_checkpoint(self.io.as_ref(), &self.shard_dir).await? else {
            return Ok(None);
        };
        {
            let mut guard = lock(&self.state);
            guard.paused = cp.paused;
            guard.pointer = cp.pointer();
            guard.batch_start_pointer = cp.pointer();
            guard.total_ingested = cp.total_ingested;
            guard.failed_docs = cp.failed_docs;
            guard.last_error = cp.last_error.clone();
            guard.primary_term = cp.primary_term;
            guard.poller_state = if cp.paused {
                PollerState::Paused
            } else {
                cp.poller_state
            };
            guard.poller_message = cp.poller_message.clone();
            guard.write_block_enabled = cp.write_block_enabled;
        }
        self.last_checkpoint_gen
            .store(cp.generation, Ordering::SeqCst);
        Ok(Some(cp))
    }

    /// Returns the latest durable checkpoint read from storage, if any.
    pub async fn durable_checkpoint(&self) -> QuorixResult<Option<PullCheckpoint>> {
        load_latest_checkpoint(self.io.as_ref(), &self.shard_dir).await
    }

    /// Returns the latest durable checkpoint snapshot (blocking-friendly alias).
    pub async fn durable_pointer_snapshot(&self) -> QuorixResult<Option<PullCheckpoint>> {
        self.durable_checkpoint().await
    }

    /// Returns the current in-memory state snapshot.
    #[must_use]
    pub fn state_snapshot(&self) -> ShardIngestionState {
        let guard = lock(&self.state);
        ShardIngestionState {
            shard_id: self.config.shard_id,
            poller_state: guard.poller_state,
            error_policy: self.config.error_strategy,
            poller_paused: guard.paused,
            poller_message: guard.poller_message.clone(),
            write_block_enabled: guard.write_block_enabled,
            batch_start_pointer: guard.batch_start_pointer.clone(),
            ingested_docs: guard.total_ingested,
            failed_docs: guard.failed_docs,
        }
    }

    /// Returns the current pointer, if positioned.
    #[must_use]
    pub fn current_pointer(&self) -> Option<ShardOffsetPointer> {
        lock(&self.state).pointer.clone()
    }

    fn current_checkpoint(&self, generation: u64) -> PullCheckpoint {
        let guard = lock(&self.state);
        PullCheckpoint {
            generation,
            paused: guard.paused,
            has_pointer: guard.pointer.is_some(),
            object_key: guard
                .pointer
                .as_ref()
                .map(|p| p.object_key.clone())
                .unwrap_or_default(),
            record_offset: guard.pointer.as_ref().map_or(0, |p| p.line_offset),
            total_ingested: guard.total_ingested,
            failed_docs: guard.failed_docs,
            last_error: guard.last_error.clone(),
            primary_term: guard.primary_term,
            poller_state: guard.poller_state,
            poller_message: guard.poller_message.clone(),
            write_block_enabled: guard.write_block_enabled,
        }
    }

    async fn persist_checkpoint(&self) -> QuorixResult<PullCheckpoint> {
        let _guard = self.checkpoint_lock.lock().await;
        let next_gen = self
            .last_checkpoint_gen
            .load(Ordering::SeqCst)
            .checked_add(1)
            .ok_or_else(|| QuorixError::Internal {
                reason: "pull checkpoint generation overflow".to_owned(),
                caused_by: None,
            })?;
        let checkpoint = self.current_checkpoint(next_gen);
        let encoded = encode_pull_checkpoint(&checkpoint);
        let tmp_name = format!("{}tmp", pull_offset_filename(next_gen));
        let final_name = pull_offset_filename(next_gen);
        let tmp_path = self.shard_dir.join(&tmp_name);
        let final_path = self.shard_dir.join(&final_name);

        let write_result: QuorixResult<()> = async {
            let file = self
                .io
                .open_buffered(&tmp_path, OpenFlags::create_truncate())
                .await?;
            let mut buf = self
                .buf_pool
                .acquire(PAGE_SIZE.max(encoded.len().max(PAGE_SIZE)));
            let mut offset = 0usize;
            while offset < encoded.len() {
                let take = (encoded.len() - offset).min(buf.cap());
                buf.copy_from_slice(&encoded[offset..offset + take]);
                let (res, returned) = file.write_at(offset as u64, buf, SyncMode::None).await;
                buf = returned;
                let written = res?;
                if written == 0 {
                    return Err(QuorixError::Io {
                        reason: format!("zero-byte write to '{}'", tmp_path.display()),
                        caused_by: None,
                    });
                }
                offset += written;
            }
            file.fsync().await?;
            drop(file);
            self.io.atomic_rename(&tmp_path, &final_path).await?;
            self.io.fsync_dir(&self.shard_dir).await?;
            Ok(())
        }
        .await;

        if let Err(err) = write_result {
            let _ = self.io.remove_file(&tmp_path).await;
            return Err(err);
        }
        self.last_checkpoint_gen.store(next_gen, Ordering::SeqCst);
        Ok(checkpoint)
    }

    /// Pauses polling, marks `poller_paused = true`, and durably persists the pause state.
    pub async fn pause(&self) -> QuorixResult<()> {
        {
            let mut guard = lock(&self.state);
            guard.paused = true;
            guard.poller_state = PollerState::Paused;
            guard.poller_message.clear();
        }
        self.persist_checkpoint().await?;
        Ok(())
    }

    /// Resumes polling (optionally resetting the pointer) and clears any error/block state.
    pub async fn resume(&self, reset: Option<PointerInitReset>) -> QuorixResult<()> {
        let new_pointer = match reset {
            Some(mode) => Some(self.source.resolve_pointer(&mode).await?),
            None => None,
        };
        {
            let mut guard = lock(&self.state);
            if let Some(pointer) = new_pointer {
                guard.pointer = Some(pointer.clone());
                guard.batch_start_pointer = Some(pointer);
            }
            guard.paused = false;
            guard.poller_state = PollerState::Polling;
            guard.poller_message.clear();
            guard.last_error.clear();
            guard.write_block_enabled = false;
        }
        self.persist_checkpoint().await?;
        Ok(())
    }

    /// Explicitly stops polling and persists the stopped state.
    pub async fn stop(&self) -> QuorixResult<()> {
        {
            let mut guard = lock(&self.state);
            guard.paused = false;
            guard.poller_state = PollerState::Stopped;
        }
        self.persist_checkpoint().await?;
        Ok(())
    }

    fn record_block_failure(
        &self,
        message: String,
        committed_pointer: &ShardOffsetPointer,
        batch_docs: usize,
        batch_failed: usize,
    ) {
        let mut guard = lock(&self.state);
        guard.pointer = Some(committed_pointer.clone());
        guard.total_ingested = guard.total_ingested.saturating_add(batch_docs as u64);
        guard.failed_docs = guard.failed_docs.saturating_add(batch_failed as u64 + 1);
        guard.last_error = message.clone();
        guard.poller_message = message;
        guard.poller_state = PollerState::Failed;
        guard.write_block_enabled = true;
    }

    /// Fetches and processes one batch, honoring pause, stop, backpressure, and error policy.
    pub async fn poll_once(&self, backpressure: BackpressureSignal) -> QuorixResult<PollOutcome> {
        let _poll_guard = self.poll_lock.lock().await;
        {
            let mut guard = lock(&self.state);
            if guard.poller_state == PollerState::Stopped {
                return Ok(PollOutcome::Stopped);
            }
            if guard.paused {
                guard.poller_state = PollerState::Paused;
                return Ok(PollOutcome::Paused);
            }
            if guard.poller_state == PollerState::Failed {
                return Ok(PollOutcome::Failed);
            }
            if backpressure.is_backpressured(
                self.config.max_buffer_ratio,
                self.config.high_watermark_ratio,
            ) {
                guard.poller_state = PollerState::PollingPausedByBackpressure;
                return Ok(PollOutcome::Backpressured);
            }
            if guard.poller_state == PollerState::PollingPausedByBackpressure {
                guard.poller_state = PollerState::Polling;
            }
        }

        let pointer = {
            let existing = lock(&self.state).pointer.clone();
            match existing {
                Some(pointer) => pointer,
                None => {
                    let resolved = self
                        .source
                        .resolve_pointer(&self.config.pointer_init_reset)
                        .await?;
                    let mut guard = lock(&self.state);
                    guard.pointer = Some(resolved.clone());
                    guard.batch_start_pointer = Some(resolved.clone());
                    resolved
                }
            }
        };

        let batch = self
            .source
            .fetch_batch(&pointer, self.config.poll_batch_size.max(1))
            .await?;

        if batch.records.is_empty() {
            let next_pointer = if batch.next_pointer.is_uninitialized() {
                pointer.clone()
            } else {
                batch.next_pointer.clone()
            };
            {
                let mut guard = lock(&self.state);
                guard.pointer = Some(next_pointer.clone());
                guard.batch_start_pointer = Some(pointer);
                guard.poller_state = PollerState::Polling;
            }
            self.persist_checkpoint().await?;
            return Ok(PollOutcome::Polled {
                docs_ingested: 0,
                docs_failed: 0,
                next_pointer,
                at_end: batch.exhausted,
            });
        }

        {
            let mut guard = lock(&self.state);
            guard.batch_start_pointer = Some(pointer.clone());
        }

        let mut committed_pointer = pointer.clone();
        let mut docs_ingested = 0usize;
        let mut docs_failed = 0usize;

        for record in batch.records {
            let validation = validate_json_object(&record.payload);
            if let Err(reason) = validation {
                let message = format!(
                    "malformed record in {} line {}: {}",
                    record.object_key, record.line_offset, reason
                );
                if self.config.error_strategy == IngestionErrorStrategy::Block {
                    self.record_block_failure(
                        message,
                        &committed_pointer,
                        docs_ingested,
                        docs_failed,
                    );
                    self.persist_checkpoint().await?;
                    return Ok(PollOutcome::Failed);
                }
                docs_failed += 1;
                committed_pointer = record.pointer_after;
                continue;
            }
            match self
                .sink
                .ingest_document(
                    &self.config.index_name,
                    self.config.shard_id,
                    &record.payload,
                )
                .await
            {
                Ok(()) => {
                    docs_ingested += 1;
                    committed_pointer = record.pointer_after;
                }
                Err(err) => {
                    let message = format!(
                        "failed to index record in {} line {}: {}",
                        record.object_key, record.line_offset, err
                    );
                    if self.config.error_strategy == IngestionErrorStrategy::Block {
                        self.record_block_failure(
                            message,
                            &committed_pointer,
                            docs_ingested,
                            docs_failed,
                        );
                        self.persist_checkpoint().await?;
                        return Ok(PollOutcome::Failed);
                    }
                    docs_failed += 1;
                    committed_pointer = record.pointer_after;
                }
            }
        }

        let next_pointer = if batch.next_pointer > committed_pointer {
            batch.next_pointer.clone()
        } else {
            committed_pointer
        };
        {
            let mut guard = lock(&self.state);
            guard.pointer = Some(next_pointer.clone());
            guard.total_ingested = guard.total_ingested.saturating_add(docs_ingested as u64);
            guard.failed_docs = guard.failed_docs.saturating_add(docs_failed as u64);
            guard.poller_state = PollerState::Polling;
            guard.last_error.clear();
            guard.poller_message.clear();
        }
        self.persist_checkpoint().await?;
        Ok(PollOutcome::Polled {
            docs_ingested,
            docs_failed,
            next_pointer,
            at_end: batch.exhausted,
        })
    }

    /// Polls repeatedly until the source is exhausted, paused, stopped, failed, or backpressured.
    pub async fn poll_until_idle<F>(&self, mut backpressure: F) -> QuorixResult<Vec<PollOutcome>>
    where
        F: FnMut() -> BackpressureSignal,
    {
        let mut outcomes = Vec::new();
        loop {
            let outcome = self.poll_once(backpressure()).await?;
            let stop = match &outcome {
                PollOutcome::Polled {
                    at_end,
                    docs_ingested,
                    docs_failed,
                    ..
                } => *at_end && *docs_ingested == 0 && *docs_failed == 0,
                PollOutcome::Backpressured
                | PollOutcome::Paused
                | PollOutcome::Stopped
                | PollOutcome::Failed => true,
            };
            outcomes.push(outcome);
            if stop {
                break;
            }
        }
        Ok(outcomes)
    }
}

/// Object-safe per-shard controller used by [`PullIngestionIndex`] and the HTTP layer.
pub trait PullIngestionShard: Send + Sync + fmt::Debug {
    /// Returns this shard's configuration.
    fn config(&self) -> &PullIngestionConfig;
    /// Returns this shard's id.
    fn shard_id(&self) -> u32;
    /// Returns the current state snapshot.
    fn state_snapshot(&self) -> ShardIngestionState;
    /// Runs one poll step.
    fn poll_once<'a>(
        &'a self,
        backpressure: BackpressureSignal,
    ) -> BoxFuture<'a, QuorixResult<PollOutcome>>;
    /// Pauses this shard and persists durable state.
    fn pause<'a>(&'a self) -> BoxFuture<'a, QuorixResult<()>>;
    /// Resumes this shard with optional pointer reset.
    fn resume<'a>(&'a self, reset: Option<PointerInitReset>) -> BoxFuture<'a, QuorixResult<()>>;
    /// Stops this shard and persists durable state.
    fn stop<'a>(&'a self) -> BoxFuture<'a, QuorixResult<()>>;
    /// Reads the latest durable checkpoint snapshot.
    fn durable_checkpoint<'a>(&'a self) -> BoxFuture<'a, QuorixResult<Option<PullCheckpoint>>>;
}

impl<S: StorageIo> PullIngestionShard for ShardPullPoller<S> {
    fn config(&self) -> &PullIngestionConfig {
        &self.config
    }

    fn shard_id(&self) -> u32 {
        self.config.shard_id
    }

    fn state_snapshot(&self) -> ShardIngestionState {
        ShardPullPoller::state_snapshot(self)
    }

    fn poll_once<'a>(
        &'a self,
        backpressure: BackpressureSignal,
    ) -> BoxFuture<'a, QuorixResult<PollOutcome>> {
        Box::pin(async move { ShardPullPoller::poll_once(self, backpressure).await })
    }

    fn pause<'a>(&'a self) -> BoxFuture<'a, QuorixResult<()>> {
        Box::pin(async move { ShardPullPoller::pause(self).await })
    }

    fn resume<'a>(&'a self, reset: Option<PointerInitReset>) -> BoxFuture<'a, QuorixResult<()>> {
        Box::pin(async move { ShardPullPoller::resume(self, reset).await })
    }

    fn stop<'a>(&'a self) -> BoxFuture<'a, QuorixResult<()>> {
        Box::pin(async move { ShardPullPoller::stop(self).await })
    }

    fn durable_checkpoint<'a>(&'a self) -> BoxFuture<'a, QuorixResult<Option<PullCheckpoint>>> {
        Box::pin(async move { ShardPullPoller::durable_checkpoint(self).await })
    }
}

/// Multi-shard pull-ingestion controller for one index.
pub struct PullIngestionIndex {
    index_name: String,
    shards: RwLock<BTreeMap<u32, Arc<dyn PullIngestionShard>>>,
    dormant_shard: RwLock<ShardIngestionState>,
}

fn dormant_shard_state() -> ShardIngestionState {
    ShardIngestionState {
        shard_id: 0,
        poller_state: PollerState::Stopped,
        error_policy: IngestionErrorStrategy::Drop,
        poller_paused: false,
        poller_message: String::new(),
        write_block_enabled: false,
        batch_start_pointer: None,
        ingested_docs: 0,
        failed_docs: 0,
    }
}

impl fmt::Debug for PullIngestionIndex {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PullIngestionIndex")
            .field("index_name", &self.index_name)
            .field("shards", &self.shard_ids())
            .finish()
    }
}

impl PullIngestionIndex {
    /// Creates an empty index ingestion controller.
    #[must_use]
    pub fn new(index_name: impl Into<String>) -> Self {
        Self {
            index_name: index_name.into(),
            shards: RwLock::new(BTreeMap::new()),
            dormant_shard: RwLock::new(dormant_shard_state()),
        }
    }

    /// Index name.
    #[must_use]
    pub fn index_name(&self) -> &str {
        &self.index_name
    }

    /// Registers a concrete [`ShardPullPoller`].
    pub fn insert_shard<S: StorageIo>(&self, poller: Arc<ShardPullPoller<S>>) -> u32 {
        let shard_id = poller.config.shard_id;
        let handle: Arc<dyn PullIngestionShard> = poller;
        self.insert_shard_handle(handle);
        shard_id
    }

    /// Registers an object-safe shard handle.
    pub fn insert_shard_handle(&self, shard: Arc<dyn PullIngestionShard>) {
        let shard_id = shard.shard_id();
        self.shards
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(shard_id, shard);
    }

    /// Returns sorted shard ids.
    #[must_use]
    pub fn shard_ids(&self) -> Vec<u32> {
        self.shards
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .keys()
            .copied()
            .collect()
    }

    /// Returns sorted shard handles.
    #[must_use]
    pub fn shards(&self) -> Vec<Arc<dyn PullIngestionShard>> {
        self.shards
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .values()
            .cloned()
            .collect()
    }

    /// Returns a single shard handle.
    #[must_use]
    pub fn shard(&self, shard_id: u32) -> Option<Arc<dyn PullIngestionShard>> {
        self.shards
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&shard_id)
            .cloned()
    }

    /// Returns state snapshots for all shards in ascending shard-id order. When no pollers are
    /// registered, returns a dormant shard-0 state so `_ingestion/_state` remains schema-complete.
    #[must_use]
    pub fn state_snapshot(&self) -> Vec<ShardIngestionState> {
        let shards = self.shards();
        if shards.is_empty() {
            return vec![
                self.dormant_shard
                    .read()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .clone(),
            ];
        }
        shards.iter().map(|shard| shard.state_snapshot()).collect()
    }

    /// Pauses every shard poller, persisting durable paused state.
    pub async fn pause_all(&self) -> QuorixResult<Vec<ShardIngestionState>> {
        let shards = self.shards();
        if shards.is_empty() {
            let mut dormant = self
                .dormant_shard
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            dormant.paused_state();
            return Ok(vec![dormant.clone()]);
        }
        for shard in &shards {
            shard.pause().await?;
        }
        Ok(shards.iter().map(|shard| shard.state_snapshot()).collect())
    }

    /// Pauses every shard poller (alias for [`Self::pause_all`]).
    pub async fn pause(&self) -> QuorixResult<Vec<ShardIngestionState>> {
        self.pause_all().await
    }

    /// Resumes every shard poller with optional per-shard reset settings.
    pub async fn resume_all(
        &self,
        resets: &BTreeMap<u32, PointerInitReset>,
    ) -> QuorixResult<Vec<ShardIngestionState>> {
        let shards = self.shards();
        if shards.is_empty() {
            let mut dormant = self
                .dormant_shard
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            dormant.resumed_state();
            return Ok(vec![dormant.clone()]);
        }
        for shard in &shards {
            let reset = resets.get(&shard.shard_id()).copied();
            shard.resume(reset).await?;
        }
        Ok(shards.iter().map(|shard| shard.state_snapshot()).collect())
    }

    /// Resumes every shard poller with optional `(shard_id, reset)` requests.
    pub async fn resume(
        &self,
        resets: &BTreeMap<u32, PointerInitReset>,
    ) -> QuorixResult<Vec<ShardIngestionState>> {
        self.resume_all(resets).await
    }

    /// Runs one poll step on a specific shard.
    pub async fn poll_shard(
        &self,
        shard_id: u32,
        backpressure: BackpressureSignal,
    ) -> QuorixResult<PollOutcome> {
        let shard = self.shard(shard_id).ok_or_else(|| QuorixError::Internal {
            reason: format!(
                "pull ingestion shard [{shard_id}] is not registered for index [{}]",
                self.index_name
            ),
            caused_by: None,
        })?;
        shard.poll_once(backpressure).await
    }
}

/// Loads the highest-generation durable pull-offset checkpoint from `shard_dir`, if any.
pub async fn load_latest_checkpoint<S: StorageIo>(
    io: &S,
    shard_dir: &Path,
) -> QuorixResult<Option<PullCheckpoint>> {
    let entries = match io.read_dir(shard_dir).await {
        Ok(entries) => entries,
        Err(_) => return Ok(None),
    };
    let mut generations: Vec<(u64, PathBuf)> = entries
        .into_iter()
        .filter_map(|path| {
            let name = path.file_name()?.to_str()?;
            parse_pull_offset_filename(name).map(|generation| (generation, path))
        })
        .collect();
    generations.sort_by_key(|(generation, _)| std::cmp::Reverse(*generation));
    let Some((generation, path)) = generations.into_iter().next() else {
        return Ok(None);
    };
    let file = io.open_buffered(&path, OpenFlags::read_only()).await?;
    let len = file.len().await? as usize;
    if len > MAX_PULL_OFFSET_FILE_BYTES {
        return Err(QuorixError::Internal {
            reason: format!(
                "pull checkpoint '{}' exceeds maximum size ({len} > {MAX_PULL_OFFSET_FILE_BYTES})",
                path.display()
            ),
            caused_by: None,
        });
    }
    let mut out = vec![0u8; len];
    let mut buf = AlignedBufPool::with_capacity(0).acquire(PAGE_SIZE.max(len.max(PAGE_SIZE)));
    let mut offset = 0usize;
    while offset < len {
        let want = (len - offset).min(buf.cap());
        buf.clear();
        let (res, returned) = file.read_at(offset as u64, want, buf).await;
        buf = returned;
        let got = res?;
        if got == 0 {
            break;
        }
        out[offset..offset + got].copy_from_slice(&buf.as_slice()[..got]);
        offset += got;
    }
    out.truncate(offset);
    let mut checkpoint = decode_pull_checkpoint(&out).map_err(|reason| QuorixError::Internal {
        reason: format!("corrupt pull checkpoint '{}': {reason}", path.display()),
        caused_by: None,
    })?;
    checkpoint.generation = generation;
    Ok(Some(checkpoint))
}

fn encode_pull_checkpoint(cp: &PullCheckpoint) -> Vec<u8> {
    let mut out = Vec::with_capacity(
        64 + cp.object_key.len() + cp.last_error.len() + cp.poller_message.len(),
    );
    out.extend_from_slice(&CHECKPOINT_MAGIC);
    out.extend_from_slice(&cp.generation.to_le_bytes());
    out.extend_from_slice(&cp.primary_term.to_le_bytes());
    let state_code = match cp.poller_state {
        PollerState::Polling => 0u8,
        PollerState::PollingPausedByBackpressure => 1,
        PollerState::Paused => 2,
        PollerState::Stopped => 3,
        PollerState::Failed => 4,
    };
    let flags = (u8::from(cp.paused))
        | (u8::from(cp.has_pointer) << 1)
        | (u8::from(cp.write_block_enabled) << 2)
        | (state_code << 3);
    out.push(flags);
    write_len_bytes(&mut out, cp.object_key.as_bytes());
    out.extend_from_slice(&cp.record_offset.to_le_bytes());
    out.extend_from_slice(&cp.total_ingested.to_le_bytes());
    out.extend_from_slice(&cp.failed_docs.to_le_bytes());
    write_len_bytes(&mut out, cp.last_error.as_bytes());
    write_len_bytes(&mut out, cp.poller_message.as_bytes());
    let digest = xxh3_128(&out);
    out.extend_from_slice(&digest.to_le_bytes());
    out
}

fn write_len_bytes(out: &mut Vec<u8>, bytes: &[u8]) {
    let len = u32::try_from(bytes.len()).unwrap_or(u32::MAX);
    out.extend_from_slice(&len.to_le_bytes());
    out.extend_from_slice(&bytes[..len as usize]);
}

fn decode_pull_checkpoint(data: &[u8]) -> Result<PullCheckpoint, String> {
    const HEADER_LEN: usize = 8 + 8 + 8 + 1;
    if data.len() < HEADER_LEN + 16 {
        return Err("checkpoint file too short".to_owned());
    }
    let body_len = data.len() - 16;
    let stored = &data[body_len..];
    let expected = xxh3_128(&data[..body_len]);
    if stored != expected.to_le_bytes() {
        return Err("checkpoint checksum mismatch".to_owned());
    }
    if data[..8] != CHECKPOINT_MAGIC {
        return Err("checkpoint magic mismatch".to_owned());
    }
    let mut cursor = Reader {
        data: &data[8..body_len],
        pos: 0,
    };
    let generation = cursor.u64()?;
    let primary_term = cursor.u64()?;
    let flags = cursor.u8()?;
    let object_key = cursor.string()?;
    let record_offset = cursor.u64()?;
    let total_ingested = cursor.u64()?;
    let failed_docs = cursor.u64()?;
    let last_error = cursor.string()?;
    let poller_message = cursor.string()?;
    if cursor.pos != cursor.data.len() {
        return Err("trailing bytes in checkpoint".to_owned());
    }
    let poller_state = match (flags >> 3) & 0x07 {
        0 => PollerState::Polling,
        1 => PollerState::PollingPausedByBackpressure,
        2 => PollerState::Paused,
        3 => PollerState::Stopped,
        4 => PollerState::Failed,
        other => return Err(format!("invalid poller state code {other}")),
    };
    Ok(PullCheckpoint {
        generation,
        paused: flags & 1 != 0,
        has_pointer: flags & 2 != 0,
        object_key,
        record_offset,
        total_ingested,
        failed_docs,
        last_error,
        primary_term,
        poller_state,
        poller_message,
        write_block_enabled: flags & 4 != 0,
    })
}

struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn u8(&mut self) -> Result<u8, String> {
        let byte = *self.data.get(self.pos).ok_or("unexpected EOF")?;
        self.pos += 1;
        Ok(byte)
    }

    fn u32(&mut self) -> Result<u32, String> {
        let slice = self
            .data
            .get(self.pos..self.pos + 4)
            .ok_or("unexpected EOF")?;
        self.pos += 4;
        Ok(u32::from_le_bytes(
            slice.try_into().map_err(|_| "invalid u32")?,
        ))
    }

    fn u64(&mut self) -> Result<u64, String> {
        let slice = self
            .data
            .get(self.pos..self.pos + 8)
            .ok_or("unexpected EOF")?;
        self.pos += 8;
        Ok(u64::from_le_bytes(
            slice.try_into().map_err(|_| "invalid u64")?,
        ))
    }

    fn bytes(&mut self, len: usize) -> Result<&'a [u8], String> {
        let slice = self
            .data
            .get(self.pos..self.pos + len)
            .ok_or("unexpected EOF")?;
        self.pos += len;
        Ok(slice)
    }

    fn string(&mut self) -> Result<String, String> {
        let len = self.u32()? as usize;
        let bytes = self.bytes(len)?;
        String::from_utf8(bytes.to_vec()).map_err(|_| "invalid UTF-8 in checkpoint".to_owned())
    }
}

/// Zero-allocation syntactic validation for a single NDJSON document line.
///
/// Requires a valid UTF-8 JSON object (no trailing data) so malformed records are detected without
/// constructing a JSON DOM.
pub fn validate_json_object(payload: &[u8]) -> Result<(), String> {
    if std::str::from_utf8(payload).is_err() {
        return Err("payload is not valid UTF-8".to_owned());
    }
    let mut parser = JsonValidator {
        bytes: payload,
        pos: 0,
        depth: 0,
    };
    parser.skip_ws();
    if parser.peek() != Some(b'{') {
        return Err("document source must be a JSON object".to_owned());
    }
    parser.parse_value()?;
    parser.skip_ws();
    if parser.pos != parser.bytes.len() {
        return Err("trailing characters after JSON object".to_owned());
    }
    Ok(())
}

struct JsonValidator<'a> {
    bytes: &'a [u8],
    pos: usize,
    depth: usize,
}

impl JsonValidator<'_> {
    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn skip_ws(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t' | b'\r' | b'\n')) {
            self.pos += 1;
        }
    }

    fn parse_value(&mut self) -> Result<(), String> {
        self.skip_ws();
        match self.peek() {
            Some(b'{') => self.parse_object(),
            Some(b'[') => self.parse_array(),
            Some(b'"') => self.parse_string(),
            Some(b't') => self.parse_literal(b"true"),
            Some(b'f') => self.parse_literal(b"false"),
            Some(b'n') => self.parse_literal(b"null"),
            Some(b'-' | b'0'..=b'9') => self.parse_number(),
            Some(_) => Err("unexpected character".to_owned()),
            None => Err("unexpected end of JSON".to_owned()),
        }
    }

    fn parse_object(&mut self) -> Result<(), String> {
        self.depth += 1;
        if self.depth > 128 {
            return Err("JSON nesting exceeds maximum depth".to_owned());
        }
        self.pos += 1;
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            self.depth -= 1;
            return Ok(());
        }
        loop {
            self.skip_ws();
            if self.peek() != Some(b'"') {
                return Err("object key must be a string".to_owned());
            }
            self.parse_string()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err("expected ':' after object key".to_owned());
            }
            self.pos += 1;
            self.parse_value()?;
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b'}') => {
                    self.pos += 1;
                    self.depth -= 1;
                    return Ok(());
                }
                _ => return Err("expected ',' or '}' in object".to_owned()),
            }
        }
    }

    fn parse_array(&mut self) -> Result<(), String> {
        self.depth += 1;
        if self.depth > 128 {
            return Err("JSON nesting exceeds maximum depth".to_owned());
        }
        self.pos += 1;
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            self.depth -= 1;
            return Ok(());
        }
        loop {
            self.parse_value()?;
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b']') => {
                    self.pos += 1;
                    self.depth -= 1;
                    return Ok(());
                }
                _ => return Err("expected ',' or ']' in array".to_owned()),
            }
        }
    }

    fn parse_string(&mut self) -> Result<(), String> {
        self.pos += 1;
        while let Some(byte) = self.peek() {
            self.pos += 1;
            match byte {
                b'"' => return Ok(()),
                b'\\' => {
                    let esc = self.peek().ok_or("unterminated escape")?;
                    self.pos += 1;
                    if esc == b'u' {
                        let hex = self
                            .bytes
                            .get(self.pos..self.pos + 4)
                            .ok_or("truncated unicode escape")?;
                        if !hex.iter().all(u8::is_ascii_hexdigit) {
                            return Err("invalid unicode escape".to_owned());
                        }
                        self.pos += 4;
                    } else if !matches!(esc, b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't')
                    {
                        return Err("invalid string escape".to_owned());
                    }
                }
                0x00..=0x1F => return Err("unescaped control character in string".to_owned()),
                _ => {}
            }
        }
        Err("unterminated string".to_owned())
    }

    fn parse_literal(&mut self, literal: &[u8]) -> Result<(), String> {
        if self.bytes.get(self.pos..self.pos + literal.len()) == Some(literal) {
            self.pos += literal.len();
            Ok(())
        } else {
            Err("invalid literal".to_owned())
        }
    }

    fn parse_number(&mut self) -> Result<(), String> {
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        match self.peek() {
            Some(b'0') => {
                self.pos += 1;
            }
            Some(b'1'..=b'9') => {
                self.pos += 1;
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => return Err("invalid number".to_owned()),
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err("invalid fractional number".to_owned());
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err("invalid exponent".to_owned());
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checkpoint_round_trips_and_detects_corruption() {
        let cp = PullCheckpoint {
            generation: 7,
            paused: true,
            has_pointer: true,
            object_key: "prefix/shard_0/part-0.ndjson".to_owned(),
            record_offset: 42,
            total_ingested: 100,
            failed_docs: 3,
            last_error: "boom".to_owned(),
            primary_term: 5,
            poller_state: PollerState::Paused,
            poller_message: "paused".to_owned(),
            write_block_enabled: false,
        };
        let encoded = encode_pull_checkpoint(&cp);
        let decoded = decode_pull_checkpoint(&encoded).expect("decode");
        assert_eq!(decoded, cp);
        let mut corrupt = encoded.clone();
        corrupt[12] ^= 0xFF;
        assert!(decode_pull_checkpoint(&corrupt).is_err());
    }

    #[test]
    fn json_validator_accepts_objects_and_rejects_malformed_lines() {
        assert!(validate_json_object(br#"{"id":1,"nested":{"a":[true,null,"x"]}}"#).is_ok());
        assert!(validate_json_object(b"{not json").is_err());
        assert!(validate_json_object(b"[1,2,3]").is_err());
        assert!(validate_json_object(br#"{"a":1} trailing"#).is_err());
    }

    #[test]
    fn pointer_filename_round_trips() {
        let name = pull_offset_filename(0x2a);
        assert!(name.starts_with(PULL_OFFSET_PREFIX));
        assert_eq!(parse_pull_offset_filename(&name), Some(0x2a));
    }
}
