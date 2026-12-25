//! `DwptPool`, per-thread buffer checkout/checkin, 80% auto-flush controller, and NRT `refresh()`.

/// Longest `_id` OpenSearch accepts, in UTF-8 bytes.
const MAX_DOC_ID_BYTES: usize = 512;

use std::cell::Cell;
use std::path::Path;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};

use quorix_analysis::{Analyzer, AnalyzerRegistry};
use quorix_common::{
    FieldId, MemoryBudget, OsRng, PrimaryTerm, QuorixClock, QuorixError, QuorixResult, QuorixRng,
    SegmentUlid, SeqNo, ShardId, SystemClock,
};
use quorix_storage::{AlignedBufPool, StorageIo};

use crate::dwpt::buffer::{DwptBuffer, DwptDocument, TextFieldOptions};
use crate::dwpt::flush::{DwptFlushSink, FlushedSegmentInfo, QsegFlushSink};
use crate::dwpt::version_map::{
    ConcurrencyCheck, DEFAULT_VERSION_MAP_SHARDS, DeleteOpResult, DocOpType, IndexResultKind,
    LiveVersionMap, Presence,
};
use crate::id_index::{DEFAULT_DOC_LOCK_STRIPES, DocIdLockTable, FlakeId, FlakeIdGenerator};
use crate::qseg::MAX_QSEG_DOC_COUNT;

/// Default auto-flush threshold ratio (`80%` of `indexing_buffer_bytes`).
pub const DEFAULT_FLUSH_THRESHOLD_RATIO: f64 = 0.80;

/// Default upper bound on active per-thread DWPT buffers when not overridden.
pub const DEFAULT_MAX_ACTIVE_DWPTS: usize = 8;

/// Smallest DWPT buffer that a flush requested by the node budget alone may seal (`256 KiB`).
const NODE_FLUSH_MIN_BYTES: usize = 256 * 1024;

static NEXT_POOL_ID: AtomicU64 = AtomicU64::new(1);

/// Write-buffer memory shared by all [`DwptPool`]s of a node.
///
/// Every pool applies its own `indexing_buffer_bytes` ceiling; with many indices written at once
/// those ceilings add up. A pool that carries a node budget also reports its buffered bytes
/// (active plus flushing) here, and flushes its largest buffer while the node total is above the
/// flush threshold, so the buffers of all indices together stay near `limit`.
#[derive(Debug)]
pub struct NodeWriteBudget {
    limit: usize,
    flush_threshold: usize,
    buffered: AtomicUsize,
}

impl NodeWriteBudget {
    /// Creates a budget of `limit` bytes that asks writers to flush at
    /// [`DEFAULT_FLUSH_THRESHOLD_RATIO`] of it.
    #[must_use]
    pub fn new(limit: usize) -> Arc<Self> {
        Arc::new(Self {
            limit,
            flush_threshold: ((limit as f64) * DEFAULT_FLUSH_THRESHOLD_RATIO) as usize,
            buffered: AtomicUsize::new(0),
        })
    }

    /// Returns the total budget in bytes.
    #[must_use]
    pub const fn limit(&self) -> usize {
        self.limit
    }

    /// Returns the bytes currently buffered by all pools that share this budget.
    #[must_use]
    pub fn buffered(&self) -> usize {
        self.buffered.load(Ordering::Acquire)
    }

    fn over_flush_threshold(&self) -> bool {
        self.buffered() >= self.flush_threshold
    }

    fn adjust(&self, previous: usize, current: usize) {
        if current >= previous {
            self.buffered
                .fetch_add(current - previous, Ordering::AcqRel);
        } else {
            self.buffered
                .fetch_sub(previous - current, Ordering::AcqRel);
        }
    }
}

thread_local! {
    /// Cached `(pool_id, preferred_slot)` hint giving each writer thread lock-affinity to one DWPT.
    static THREAD_SLOT_HINT: Cell<(u64, usize)> = const { Cell::new((0, 0)) };
}

struct DynClock(Arc<dyn QuorixClock>);

impl QuorixClock for DynClock {
    fn now_unix_ms(&self) -> u64 {
        self.0.now_unix_ms()
    }

    fn now_unix_nanos(&self) -> u128 {
        self.0.now_unix_nanos()
    }

    fn monotonic_nanos(&self) -> u64 {
        self.0.monotonic_nanos()
    }
}

struct DynRng(Box<dyn QuorixRng + Send>);

impl QuorixRng for DynRng {
    fn next_u64(&mut self) -> u64 {
        self.0.next_u64()
    }

    fn next_u32(&mut self) -> u32 {
        self.0.next_u32()
    }

    fn fill_bytes(&mut self, dest: &mut [u8]) {
        self.0.fill_bytes(dest);
    }
}

/// Configuration parameters for a shard-local [`DwptPool`].
#[derive(Debug, Clone)]
pub struct DwptPoolConfig {
    /// Target index name included in OpenSearch error envelopes.
    pub index_name: String,
    /// Optional OpenSearch index UUID included in `409` error envelopes.
    pub index_uuid: Option<String>,
    /// Target shard identifier.
    pub shard_id: ShardId,
    /// Hard indexing buffer byte ceiling (typically wired from [`MemoryBudget::indexing_buffer_bytes`]).
    pub indexing_buffer_bytes: usize,
    /// Fraction of `indexing_buffer_bytes` triggering automatic flush of the largest DWPT (`0.80`).
    pub flush_threshold_ratio: f64,
    /// Maximum number of concurrent per-thread DWPT buffer slots.
    pub max_active_dwpts: usize,
    /// Maximum document count buffered in a single DWPT before forced flush (`<= i32::MAX`).
    pub max_docs_per_dwpt: u32,
    /// Number of cache-line-isolated `docIdLock` stripes (power of two in `1..=4096`).
    pub doc_lock_stripes: usize,
    /// Number of cache-line-isolated shards in [`LiveVersionMap`] (power of two in `1..=1024`).
    pub version_map_shards: usize,
    /// Whether analyzed `Text` fields buffer term positions and UTF-16 offsets.
    pub store_positions_offsets: bool,
    /// Schema version stamped into flushed `FIELD_INFOS` sections.
    pub schema_version: u32,
    /// Write-buffer budget shared with the other pools of the node, if any.
    pub node_budget: Option<Arc<NodeWriteBudget>>,
}

impl DwptPoolConfig {
    /// Creates a configuration with default settings (`80%` flush threshold, `2048` lock stripes).
    #[must_use]
    pub fn new(
        index_name: impl Into<String>,
        shard_id: ShardId,
        indexing_buffer_bytes: usize,
    ) -> Self {
        let max_active_dwpts = std::thread::available_parallelism()
            .map_or(DEFAULT_MAX_ACTIVE_DWPTS, |n| {
                n.get().clamp(1, DEFAULT_MAX_ACTIVE_DWPTS)
            });
        Self {
            index_name: index_name.into(),
            index_uuid: None,
            shard_id,
            indexing_buffer_bytes,
            flush_threshold_ratio: DEFAULT_FLUSH_THRESHOLD_RATIO,
            max_active_dwpts,
            max_docs_per_dwpt: MAX_QSEG_DOC_COUNT,
            doc_lock_stripes: DEFAULT_DOC_LOCK_STRIPES,
            version_map_shards: DEFAULT_VERSION_MAP_SHARDS,
            store_positions_offsets: true,
            schema_version: 1,
            node_budget: None,
        }
    }

    /// Derives `indexing_buffer_bytes` directly from a node [`MemoryBudget`].
    #[must_use]
    pub fn from_memory_budget(
        index_name: impl Into<String>,
        shard_id: ShardId,
        budget: &MemoryBudget,
    ) -> Self {
        let bytes = usize::try_from(budget.indexing_buffer_bytes).unwrap_or(usize::MAX);
        Self::new(index_name, shard_id, bytes)
    }

    /// Attaches an optional OpenSearch `index_uuid`.
    #[must_use]
    pub fn with_index_uuid(mut self, index_uuid: impl Into<String>) -> Self {
        self.index_uuid = Some(index_uuid.into());
        self
    }

    /// Overrides `flush_threshold_ratio` (must be finite and in `(0.0, 1.0]`).
    #[must_use]
    pub const fn with_flush_threshold_ratio(mut self, ratio: f64) -> Self {
        self.flush_threshold_ratio = ratio;
        self
    }

    /// Overrides `max_active_dwpts` (must be `>= 1`).
    #[must_use]
    pub const fn with_max_active_dwpts(mut self, max_active_dwpts: usize) -> Self {
        self.max_active_dwpts = max_active_dwpts;
        self
    }

    /// Overrides `max_docs_per_dwpt` (must be in `1..=i32::MAX`).
    #[must_use]
    pub const fn with_max_docs_per_dwpt(mut self, max_docs_per_dwpt: u32) -> Self {
        self.max_docs_per_dwpt = max_docs_per_dwpt;
        self
    }

    /// Overrides `doc_lock_stripes`.
    #[must_use]
    pub const fn with_doc_lock_stripes(mut self, doc_lock_stripes: usize) -> Self {
        self.doc_lock_stripes = doc_lock_stripes;
        self
    }

    /// Overrides `version_map_shards`.
    #[must_use]
    pub const fn with_version_map_shards(mut self, version_map_shards: usize) -> Self {
        self.version_map_shards = version_map_shards;
        self
    }

    /// Overrides whether analyzed `Text` fields retain term positions and UTF-16 offsets.
    #[must_use]
    pub const fn with_positions_offsets(mut self, enabled: bool) -> Self {
        self.store_positions_offsets = enabled;
        self
    }

    /// Makes the pool report its buffered bytes to `budget` and flush while the node total is
    /// above the budget's flush threshold.
    #[must_use]
    pub fn with_node_budget(mut self, budget: Arc<NodeWriteBudget>) -> Self {
        self.node_budget = Some(budget);
        self
    }

    /// Overrides the schema version stamped into `FIELD_INFOS`.
    #[must_use]
    pub const fn with_schema_version(mut self, schema_version: u32) -> Self {
        self.schema_version = schema_version;
        self
    }

    /// Computes the byte threshold triggering automatic flush of the largest DWPT.
    #[inline]
    #[must_use]
    pub fn flush_threshold_bytes(&self) -> usize {
        ((self.indexing_buffer_bytes as f64) * self.flush_threshold_ratio) as usize
    }

    /// Validates all configuration bounds before constructing a [`DwptPool`].
    pub fn validate(&self) -> QuorixResult<()> {
        if self.index_name.is_empty() {
            return Err(QuorixError::IllegalArgument {
                reason: "DwptPoolConfig index_name must not be empty".to_owned(),
            });
        }
        if self.indexing_buffer_bytes == 0 {
            return Err(QuorixError::IllegalArgument {
                reason: "DwptPoolConfig indexing_buffer_bytes must be > 0".to_owned(),
            });
        }
        if !self.flush_threshold_ratio.is_finite()
            || self.flush_threshold_ratio <= 0.0
            || self.flush_threshold_ratio > 1.0
        {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "DwptPoolConfig flush_threshold_ratio ({}) must be finite in (0.0, 1.0]",
                    self.flush_threshold_ratio
                ),
            });
        }
        if self.max_active_dwpts == 0 {
            return Err(QuorixError::IllegalArgument {
                reason: "DwptPoolConfig max_active_dwpts must be >= 1".to_owned(),
            });
        }
        if self.max_docs_per_dwpt == 0 || self.max_docs_per_dwpt > MAX_QSEG_DOC_COUNT {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "DwptPoolConfig max_docs_per_dwpt ({}) must be in 1..={MAX_QSEG_DOC_COUNT}",
                    self.max_docs_per_dwpt
                ),
            });
        }
        Ok(())
    }
}

/// Result returned by [`DwptPool::index_document`].
#[derive(Debug, Clone, PartialEq)]
pub struct IndexOpResult {
    /// Canonical string representation of the indexed document `_id`.
    pub id: String,
    /// Assigned shard sequence number.
    pub seq_no: SeqNo,
    /// Primary term active for the write.
    pub primary_term: PrimaryTerm,
    /// Resulting document version.
    pub version: u64,
    /// Whether the document was newly created or updated an existing live document.
    pub result: IndexResultKind,
    /// Metadata for the `.qseg` segment automatically flushed by this write, if triggered.
    pub auto_flushed: Option<FlushedSegmentInfo>,
    /// Total `.qseg` bytes of every segment flushed by this write; `auto_flushed` carries only
    /// the last of them when one write flushed several buffers.
    pub auto_flushed_bytes: u64,
    /// `true` when the operation came from another copy or the WAL and the document already
    /// had a newer sequence number: nothing was changed.
    pub stale: bool,
}

/// Sequence number and version that an operation of another copy or of the WAL brings along.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReplicatedStamp {
    /// Sequence number assigned by the primary.
    pub seq_no: SeqNo,
    /// Version assigned by the primary; `None` when the log did not keep it.
    pub version: Option<u64>,
}

/// Snapshot telemetry for a [`DwptPool`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DwptPoolStats {
    /// Total documents successfully indexed into DWPT buffers.
    pub docs_indexed: u64,
    /// Total deletes applied to `LiveVersionMap`.
    pub docs_deleted: u64,
    /// Writes that bypassed `docIdLock` and OCC lookups via `DocumentId::AutoGenerated`.
    pub auto_id_fast_path_ops: u64,
    /// Writes/deletes that acquired a striped `docIdLock` guard.
    pub doc_lock_acquisitions: u64,
    /// Automatic flushes triggered by the 80% threshold or `max_docs_per_dwpt`.
    pub auto_flushes: u64,
    /// Manual flushes triggered by `refresh()` or `refresh_to_storage()`.
    pub manual_refreshes: u64,
    /// Current tracked buffered bytes across active DWPTs and in-flight flushes.
    pub total_buffered_bytes: usize,
    /// Peak tracked buffered bytes observed since pool creation.
    pub peak_buffered_bytes: usize,
}

#[derive(Debug)]
enum DwptSlot {
    Idle(Box<DwptBuffer>),
    CheckedOut,
}

#[derive(Debug)]
struct PoolState {
    slots: Vec<DwptSlot>,
    next_slot_hint: usize,
    in_flight_flushes: usize,
    /// Per slot, while it is checked out: the highest sequence number below everything the
    /// holder can still put into the buffer (see [`DwptPool::unflushed_floor`]).
    checked_out_floors: Vec<i64>,
    /// Sequence number floors of the sealed buffers that are being flushed and of the deletes
    /// that are in progress.
    inflight_floors: Vec<i64>,
    /// Lowest floor of the sealed buffers whose flush failed (`i64::MAX` when none did). Their
    /// documents are gone from memory but acknowledged and only in the WAL, so the floor stays
    /// for the lifetime of the pool: no commit claims them as covered until a restart replays
    /// them.
    lost_flush_floor: i64,
    /// Set while a refresh establishes its cut: new checkouts and deletes wait on `pool_cv`
    /// until it is cleared (see [`DwptPool::refresh_with_cut`]).
    barrier: bool,
    /// Deletes between the start of their registration and the recording of their tombstone.
    running_ops: usize,
    /// Segments of the sealed buffers whose flush has not finished yet.
    in_flight_segments: Vec<SegmentUlid>,
    /// Buffers sealed since the last cut, as `(segment, seq_no floor)`. A refresh does not
    /// register these segments (see [`DwptPool::sealed_since_cut`]).
    sealed_since_cut: Vec<(SegmentUlid, i64)>,
}

impl PoolState {
    /// Forgets one in-flight floor equal to `floor`.
    fn release_floor(&mut self, floor: i64) {
        if let Some(pos) = self.inflight_floors.iter().position(|f| *f == floor) {
            self.inflight_floors.swap_remove(pos);
        }
    }

    /// Registers a buffer that was just sealed, under the lock that sealed it, so no observer
    /// sees its documents neither in a slot nor in flight.
    fn note_sealed(&mut self, segment: SegmentUlid, floor: i64) {
        self.inflight_floors.push(floor);
        self.in_flight_segments.push(segment);
        self.sealed_since_cut.push((segment, floor));
    }

    /// Ends the in-flight registration made by [`Self::note_sealed`].
    fn release_sealed(&mut self, segment: SegmentUlid, floor: i64) {
        self.release_floor(floor);
        if let Some(pos) = self.in_flight_segments.iter().position(|u| *u == segment) {
            self.in_flight_segments.swap_remove(pos);
        }
    }
}

/// Shard-level coordinator owning `docIdLock`, `FlakeIdGenerator`, `LiveVersionMap`, per-thread
/// [`DwptBuffer`] slots, and the 80% auto-flush controller.
pub struct DwptPool {
    pool_id: u64,
    config: DwptPoolConfig,
    flush_threshold_bytes: usize,
    clock: Arc<dyn QuorixClock>,
    ulid_rng: Mutex<DynRng>,
    flake_gen: FlakeIdGenerator<DynClock, DynRng>,
    doc_locks: DocIdLockTable,
    live_version_map: Arc<LiveVersionMap>,
    flush_sink: Arc<dyn DwptFlushSink>,
    default_analyzer_name: String,
    default_analyzer: Arc<Analyzer>,
    field_analyzers: Vec<(FieldId, String, Arc<Analyzer>)>,
    disabled_doc_values: Mutex<Vec<FieldId>>,
    text_options: Mutex<Vec<(FieldId, TextFieldOptions)>>,
    pool_state: Mutex<PoolState>,
    pool_cv: Condvar,
    active_buffered_bytes: AtomicUsize,
    flushing_bytes: AtomicUsize,
    /// `active + flushing` bytes this pool last reported to the node budget.
    node_reported_bytes: AtomicUsize,
    /// Write requests that are running (see [`DwptPool::begin_write`]).
    active_writes: AtomicUsize,
    peak_buffered_bytes: AtomicUsize,
    docs_indexed: AtomicU64,
    docs_deleted: AtomicU64,
    auto_id_fast_path_ops: AtomicU64,
    doc_lock_acquisitions: AtomicU64,
    /// Sequence numbers consumed by failed writes, waiting to be recorded as no-ops.
    burned_seq_nos: Mutex<Vec<SeqNo>>,
    auto_flushes: AtomicU64,
    manual_refreshes: AtomicU64,
}

impl std::fmt::Debug for DwptPool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DwptPool")
            .field("index_name", &self.config.index_name)
            .field("shard_id", &self.config.shard_id)
            .field("indexing_buffer_bytes", &self.config.indexing_buffer_bytes)
            .field("flush_threshold_bytes", &self.flush_threshold_bytes)
            .field("stats", &self.stats())
            .finish_non_exhaustive()
    }
}

impl DwptPool {
    /// Creates a production [`DwptPool`] backed by [`SystemClock`], [`OsRng`], and `flush_sink`.
    pub fn new(config: DwptPoolConfig, flush_sink: Arc<dyn DwptFlushSink>) -> QuorixResult<Self> {
        let clock: Arc<dyn QuorixClock> = Arc::new(SystemClock::new());
        let flake_rng: Box<dyn QuorixRng + Send> = Box::new(OsRng::new());
        let ulid_rng: Box<dyn QuorixRng + Send> = Box::new(OsRng::new());
        Self::with_clock_and_rng(config, flush_sink, clock, flake_rng, ulid_rng)
    }

    /// Creates a [`DwptPool`] with injected deterministic clock and RNG implementations (DST/Miri).
    pub fn with_clock_and_rng(
        config: DwptPoolConfig,
        flush_sink: Arc<dyn DwptFlushSink>,
        clock: Arc<dyn QuorixClock>,
        flake_rng: Box<dyn QuorixRng + Send>,
        ulid_rng: Box<dyn QuorixRng + Send>,
    ) -> QuorixResult<Self> {
        config.validate()?;

        let doc_locks = DocIdLockTable::with_stripes(config.doc_lock_stripes)?;
        let mut live_map = LiveVersionMap::with_shards(
            config.index_name.clone(),
            config.shard_id,
            config.version_map_shards,
        )?;
        if let Some(uuid) = &config.index_uuid {
            live_map = live_map.with_index_uuid(uuid.clone());
        }
        let live_version_map = Arc::new(live_map);

        let registry = AnalyzerRegistry::with_builtins();
        let default_analyzer = registry
            .get("standard")
            .expect("built-in standard analyzer must exist");
        let default_analyzer_name = "standard".to_owned();

        let mut ulid_rng_adapter = DynRng(ulid_rng);
        let mut slots = Vec::with_capacity(config.max_active_dwpts);
        for _ in 0..config.max_active_dwpts {
            let ulid = SegmentUlid::generate(&DynClock(Arc::clone(&clock)), &mut ulid_rng_adapter);
            let dwpt = DwptBuffer::with_analyzer(
                ulid,
                default_analyzer_name.clone(),
                Arc::clone(&default_analyzer),
            )
            .with_schema_version(config.schema_version)
            .with_positions_offsets(config.store_positions_offsets);
            slots.push(DwptSlot::Idle(Box::new(dwpt)));
        }

        let flush_threshold_bytes = config.flush_threshold_bytes();
        let flake_gen = FlakeIdGenerator::new(DynClock(Arc::clone(&clock)), DynRng(flake_rng));

        Ok(Self {
            pool_id: NEXT_POOL_ID.fetch_add(1, Ordering::Relaxed),
            config,
            flush_threshold_bytes,
            clock,
            ulid_rng: Mutex::new(ulid_rng_adapter),
            flake_gen,
            doc_locks,
            live_version_map,
            flush_sink,
            default_analyzer_name,
            default_analyzer,
            field_analyzers: Vec::new(),
            disabled_doc_values: Mutex::new(Vec::new()),
            text_options: Mutex::new(Vec::new()),
            pool_state: Mutex::new(PoolState {
                checked_out_floors: vec![i64::MAX; slots.len()],
                slots,
                next_slot_hint: 0,
                in_flight_flushes: 0,
                inflight_floors: Vec::new(),
                lost_flush_floor: i64::MAX,
                barrier: false,
                running_ops: 0,
                in_flight_segments: Vec::new(),
                sealed_since_cut: Vec::new(),
            }),
            pool_cv: Condvar::new(),
            active_buffered_bytes: AtomicUsize::new(0),
            flushing_bytes: AtomicUsize::new(0),
            node_reported_bytes: AtomicUsize::new(0),
            active_writes: AtomicUsize::new(0),
            peak_buffered_bytes: AtomicUsize::new(0),
            docs_indexed: AtomicU64::new(0),
            docs_deleted: AtomicU64::new(0),
            auto_id_fast_path_ops: AtomicU64::new(0),
            doc_lock_acquisitions: AtomicU64::new(0),
            burned_seq_nos: Mutex::new(Vec::new()),
            auto_flushes: AtomicU64::new(0),
            manual_refreshes: AtomicU64::new(0),
        })
    }

    /// Registers a default field analyzer override applied to newly created [`DwptBuffer`]s and
    /// all currently idle buffers.
    pub fn register_field_analyzer(
        &mut self,
        field_id: FieldId,
        analyzer_name: impl Into<String>,
        analyzer: Arc<Analyzer>,
    ) {
        let name = analyzer_name.into();
        if let Some(entry) = self
            .field_analyzers
            .iter_mut()
            .find(|(id, _, _)| *id == field_id)
        {
            entry.1.clone_from(&name);
            entry.2 = Arc::clone(&analyzer);
        } else {
            self.field_analyzers
                .push((field_id, name.clone(), Arc::clone(&analyzer)));
        }
        let mut state = self
            .pool_state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        for slot in &mut state.slots {
            if let DwptSlot::Idle(buf) = slot {
                buf.set_field_analyzer(field_id, name.clone(), Arc::clone(&analyzer));
            }
        }
    }

    /// Configures whether columnar doc values are built for `field_id` on newly created and
    /// currently idle [`DwptBuffer`]s.
    pub fn set_field_doc_values(&self, field_id: FieldId, enabled: bool) {
        {
            let mut disabled = self
                .disabled_doc_values
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if enabled {
                disabled.retain(|id| *id != field_id);
            } else if !disabled.contains(&field_id) {
                disabled.push(field_id);
            }
        }
        let mut state = self
            .pool_state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        for slot in &mut state.slots {
            if let DwptSlot::Idle(buf) = slot {
                buf.set_field_doc_values(field_id, enabled);
            }
        }
    }

    /// Configures the indexing options of the text field `field_id` on newly created and
    /// currently idle [`DwptBuffer`]s.
    pub fn set_field_text_options(&self, field_id: FieldId, options: &TextFieldOptions) {
        {
            let mut all = self
                .text_options
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            all.retain(|(id, _)| *id != field_id);
            if *options != TextFieldOptions::default() {
                all.push((field_id, options.clone()));
            }
        }
        let mut state = self
            .pool_state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        for slot in &mut state.slots {
            if let DwptSlot::Idle(buf) = slot {
                buf.set_field_text_options(field_id, options.clone());
            }
        }
    }

    /// Generates a unique [`FlakeId`] eligible for the lock-free Auto-ID fast-path.
    #[inline]
    pub fn next_auto_id(&self) -> FlakeId {
        self.flake_gen.next_id()
    }

    /// Borrows the pool configuration.
    #[inline]
    #[must_use]
    pub const fn config(&self) -> &DwptPoolConfig {
        &self.config
    }

    /// Returns the active auto-flush byte threshold (`indexing_buffer_bytes * flush_threshold_ratio`).
    #[inline]
    #[must_use]
    pub const fn flush_threshold_bytes(&self) -> usize {
        self.flush_threshold_bytes
    }

    /// Returns a shared handle to the shard's [`LiveVersionMap`].
    #[inline]
    #[must_use]
    pub fn live_version_map(&self) -> Arc<LiveVersionMap> {
        Arc::clone(&self.live_version_map)
    }

    /// Returns total currently tracked buffered bytes (active DWPTs + in-flight flushes).
    #[inline]
    #[must_use]
    pub fn total_buffered_bytes(&self) -> usize {
        self.active_buffered_bytes
            .load(Ordering::Acquire)
            .saturating_add(self.flushing_bytes.load(Ordering::Acquire))
    }

    /// Returns bytes currently held in active (non-flushing) DWPT buffers.
    #[inline]
    #[must_use]
    pub fn active_buffered_bytes(&self) -> usize {
        self.active_buffered_bytes.load(Ordering::Acquire)
    }

    /// Returns bytes currently belonging to sealed DWPTs whose flushes are in flight.
    #[inline]
    #[must_use]
    pub fn flushing_bytes(&self) -> usize {
        self.flushing_bytes.load(Ordering::Acquire)
    }

    #[inline]
    /// Smallest buffer a threshold flush may take. A flush that only the node budget asked for
    /// (this pool is below its own threshold) accepts smaller buffers, otherwise many lightly
    /// written indices could hold their buffers below the per-pool minimum and exceed the node
    /// budget together.
    fn flush_min_bytes(&self, active: usize) -> usize {
        let own = self.min_threshold_flush_bytes();
        if active >= self.flush_threshold_bytes {
            own
        } else {
            own.min(NODE_FLUSH_MIN_BYTES)
        }
    }

    fn min_threshold_flush_bytes(&self) -> usize {
        self.flush_threshold_bytes / (2 * self.config.max_active_dwpts.max(1))
    }

    /// Returns a point-in-time [`DwptPoolStats`] snapshot.
    #[must_use]
    pub fn stats(&self) -> DwptPoolStats {
        DwptPoolStats {
            docs_indexed: self.docs_indexed.load(Ordering::Acquire),
            docs_deleted: self.docs_deleted.load(Ordering::Acquire),
            auto_id_fast_path_ops: self.auto_id_fast_path_ops.load(Ordering::Acquire),
            doc_lock_acquisitions: self.doc_lock_acquisitions.load(Ordering::Acquire),
            auto_flushes: self.auto_flushes.load(Ordering::Acquire),
            manual_refreshes: self.manual_refreshes.load(Ordering::Acquire),
            total_buffered_bytes: self.total_buffered_bytes(),
            peak_buffered_bytes: self.peak_buffered_bytes.load(Ordering::Acquire),
        }
    }

    /// Returns the current `estimated_bytes()` of every idle DWPT slot (`0` for checked-out slots).
    #[must_use]
    pub fn active_dwpt_bytes(&self) -> Vec<usize> {
        let state = self
            .pool_state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        state
            .slots
            .iter()
            .map(|slot| match slot {
                DwptSlot::Idle(buf) => buf.estimated_bytes(),
                DwptSlot::CheckedOut => 0,
            })
            .collect()
    }

    /// Indexes `doc` through the lock-free per-thread DWPT write path, triggering automatic flush
    /// of the largest DWPT whenever `total_buffered_bytes >= flush_threshold_bytes`.
    pub fn index_document(&self, doc: &DwptDocument<'_>) -> QuorixResult<IndexOpResult> {
        self.index_document_internal::<fn(SeqNo, PrimaryTerm, u64) -> QuorixResult<()>>(
            doc,
            &[],
            None,
            None,
        )
    }

    /// Indexes contiguous nested child documents immediately followed by their parent `doc`.
    #[allow(clippy::type_complexity)]
    pub fn index_document_with_nested_children(
        &self,
        doc: &DwptDocument<'_>,
        nested_children: &[crate::dwpt::NestedChild<'_>],
    ) -> QuorixResult<IndexOpResult> {
        self.index_document_internal::<fn(SeqNo, PrimaryTerm, u64) -> QuorixResult<()>>(
            doc,
            nested_children,
            None,
            None,
        )
    }

    /// Indexes `doc` (and optional contiguous nested children) after invoking `pre_wal`.
    #[allow(clippy::type_complexity)]
    pub fn index_document_with_nested_children_and_pre_wal<F>(
        &self,
        doc: &DwptDocument<'_>,
        nested_children: &[crate::dwpt::NestedChild<'_>],
        pre_wal: F,
    ) -> QuorixResult<IndexOpResult>
    where
        F: FnOnce(SeqNo, PrimaryTerm, u64) -> QuorixResult<()>,
    {
        self.index_document_internal(doc, nested_children, None, Some(pre_wal))
    }

    /// Indexes `doc` after invoking `pre_wal(seq_no, primary_term, version)` **before** mutating
    /// the in-memory `LiveVersionMap` or DWPT buffer. The version is the one the write gets: it
    /// was validated under the `docIdLock` that stays held until the commit. A failed pre-commit
    /// hook leaves memory untouched.
    pub fn index_document_with_pre_wal<F>(
        &self,
        doc: &DwptDocument<'_>,
        pre_wal: F,
    ) -> QuorixResult<IndexOpResult>
    where
        F: FnOnce(SeqNo, PrimaryTerm, u64) -> QuorixResult<()>,
    {
        self.index_document_internal(doc, &[], None, Some(pre_wal))
    }

    /// Applies a document of another copy or of the WAL with exactly its sequence number (and
    /// version when known), without validating preconditions and without a new sequence number.
    pub fn apply_replicated_document(
        &self,
        doc: &DwptDocument<'_>,
        stamp: ReplicatedStamp,
    ) -> QuorixResult<IndexOpResult> {
        self.index_document_internal::<fn(SeqNo, PrimaryTerm, u64) -> QuorixResult<()>>(
            doc,
            &[],
            Some(stamp),
            None,
        )
    }

    /// [`Self::apply_replicated_document`] with contiguous nested child documents.
    #[allow(clippy::type_complexity)]
    pub fn apply_replicated_document_with_nested_children(
        &self,
        doc: &DwptDocument<'_>,
        nested_children: &[crate::dwpt::NestedChild<'_>],
        stamp: ReplicatedStamp,
    ) -> QuorixResult<IndexOpResult> {
        self.index_document_internal::<fn(SeqNo, PrimaryTerm, u64) -> QuorixResult<()>>(
            doc,
            nested_children,
            Some(stamp),
            None,
        )
    }

    /// Applies a delete of another copy or of the WAL under the `docIdLock` of the id.
    pub fn apply_replicated_delete(
        &self,
        id: &str,
        primary_term: PrimaryTerm,
        stamp: ReplicatedStamp,
        previous_version: u64,
        segment_location: Option<(SegmentUlid, u32)>,
    ) -> QuorixResult<Option<DeleteOpResult>> {
        let _lock = self.doc_locks.lock(id);
        self.doc_lock_acquisitions.fetch_add(1, Ordering::Relaxed);
        let _in_flight = self.begin_op();
        let applied = self.live_version_map.apply_replicated_delete(
            id,
            primary_term,
            stamp.seq_no,
            stamp.version,
            previous_version,
            segment_location,
        )?;
        if applied.is_some() {
            self.docs_deleted.fetch_add(1, Ordering::Relaxed);
        }
        Ok(applied)
    }

    /// Takes the sequence numbers that writes consumed without an operation (a failed WAL
    /// append or commit after the number was allocated). The caller records them as no-ops.
    pub fn take_burned_seq_nos(&self) -> Vec<SeqNo> {
        std::mem::take(
            &mut *self
                .burned_seq_nos
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner()),
        )
    }

    fn burn_seq_no(&self, seq_no: SeqNo) {
        self.burned_seq_nos
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .push(seq_no);
        self.live_version_map.mark_seq_no_completed(seq_no);
    }

    #[allow(clippy::type_complexity)]
    fn index_document_internal<F>(
        &self,
        doc: &DwptDocument<'_>,
        nested_children: &[crate::dwpt::NestedChild<'_>],
        forced: Option<ReplicatedStamp>,
        pre_wal: Option<F>,
    ) -> QuorixResult<IndexOpResult>
    where
        F: FnOnce(SeqNo, PrimaryTerm, u64) -> QuorixResult<()>,
    {
        if doc.op_type == DocOpType::Delete {
            return Err(QuorixError::IllegalArgument {
                reason: "DocOpType::Delete must be executed via DwptPool::delete_document"
                    .to_owned(),
            });
        }
        if doc.id.with_str(str::is_empty) {
            return Err(QuorixError::IllegalArgument {
                reason: "if _id is specified it must not be empty".to_owned(),
            });
        }
        let id_len = doc.id.with_str(str::len);
        if id_len > MAX_DOC_ID_BYTES {
            let id = doc.id.to_id_string();
            return Err(QuorixError::ActionRequestValidation {
                reason: format!(
                    "Validation Failed: 1: id [{id}] is too long, must be no longer than {MAX_DOC_ID_BYTES} bytes but was: {id_len};"
                ),
            });
        }

        let is_auto_fast_path = doc.id.is_auto_generated() && !doc.concurrency.has_precondition();
        let id_string = doc.id.to_id_string();

        // Under the `docIdLock` of an explicit id nobody else can introduce the id between this
        // validation and the commit below, so an id that was unknown now stays unknown and the
        // commit skips the lookup in the published segments.
        let mut presence = Presence::Unknown;
        let mut probed_version = 1;
        let _doc_lock = if is_auto_fast_path {
            None
        } else {
            let guard = self.doc_locks.lock(&id_string);
            self.doc_lock_acquisitions.fetch_add(1, Ordering::Relaxed);
            if forced.is_none() {
                let (version, _, probed) = self.live_version_map.validate_write_probe(
                    &id_string,
                    doc.op_type,
                    doc.concurrency,
                )?;
                presence = probed;
                probed_version = version;
            }
            Some(guard)
        };

        // Ensure backpressure bounds peak RAM strictly under `indexing_buffer_bytes`.
        let (pre_flushed, mut auto_flushed_bytes) = self.apply_backpressure_if_needed()?;

        let mut checkout = self.checkout_dwpt();
        let dwpt = checkout.buffer_mut();
        dwpt.validate_document(doc)?;

        let committed = if let Some(stamp) = forced {
            let committed = self.live_version_map.commit_replicated_write(
                &id_string,
                doc.primary_term,
                stamp.seq_no,
                stamp.version,
                presence,
            )?;
            let Some(committed) = committed else {
                self.live_version_map.mark_seq_no_completed(stamp.seq_no);
                return Ok(IndexOpResult {
                    id: id_string,
                    seq_no: stamp.seq_no,
                    primary_term: doc.primary_term,
                    version: stamp.version.unwrap_or(0),
                    result: IndexResultKind::Updated,
                    auto_flushed: pre_flushed,
                    auto_flushed_bytes,
                    stale: true,
                });
            };
            committed
        } else if let Some(pre_wal) = pre_wal {
            let seq_no = self.live_version_map.allocate_seq_no()?;
            let committed = pre_wal(seq_no, doc.primary_term, probed_version).and_then(|()| {
                if is_auto_fast_path {
                    self.live_version_map.commit_auto_generated_with_seq_no(
                        id_string.clone(),
                        doc.primary_term,
                        seq_no,
                    )
                } else {
                    self.live_version_map.commit_write_with_seq_no(
                        &id_string,
                        doc.op_type,
                        doc.concurrency,
                        doc.primary_term,
                        seq_no,
                        presence,
                    )
                }
            });
            match committed {
                Ok(committed) => {
                    debug_assert_eq!(committed.version, probed_version);
                    committed
                }
                Err(err) => {
                    // The number is consumed without an operation; completing it keeps the
                    // checkpoint from stalling behind a hole.
                    self.burn_seq_no(seq_no);
                    return Err(err);
                }
            }
        } else if is_auto_fast_path {
            self.auto_id_fast_path_ops.fetch_add(1, Ordering::Relaxed);
            self.live_version_map
                .commit_auto_generated(id_string.clone(), doc.primary_term)?
        } else {
            self.live_version_map.commit_write_hinted(
                &id_string,
                doc.op_type,
                doc.concurrency,
                doc.primary_term,
                presence,
            )?
        };

        let before_bytes = dwpt.estimated_bytes();
        let doc_res = if nested_children.is_empty() {
            dwpt.index_document(doc, committed.seq_no, committed.version)
        } else {
            dwpt.index_document_with_nested_children(
                doc,
                nested_children,
                committed.seq_no,
                committed.version,
            )
        };
        match doc_res {
            Ok(_doc_id) => {
                let after_bytes = dwpt.estimated_bytes();
                let delta = after_bytes.saturating_sub(before_bytes);
                let new_active = self
                    .active_buffered_bytes
                    .fetch_add(delta, Ordering::AcqRel)
                    + delta;
                let new_total =
                    new_active.saturating_add(self.flushing_bytes.load(Ordering::Acquire));
                self.peak_buffered_bytes
                    .fetch_max(new_total, Ordering::AcqRel);
                self.report_to_node_budget(new_total);
                self.docs_indexed.fetch_add(1, Ordering::Relaxed);
                self.live_version_map
                    .mark_seq_no_completed(committed.seq_no);
            }
            Err(err) => {
                // The number is consumed without an operation: completing it keeps the
                // checkpoint from stalling, and the caller records it as a no-op.
                if forced.is_some() {
                    self.live_version_map
                        .mark_seq_no_completed(committed.seq_no);
                } else {
                    self.burn_seq_no(committed.seq_no);
                }
                drop(checkout);
                drop(_doc_lock);
                return Err(err);
            }
        }

        let hit_doc_limit = dwpt.doc_count() >= self.config.max_docs_per_dwpt;
        let slot_idx = checkout.slot_idx();
        drop(checkout);
        drop(_doc_lock);

        let mut auto_flushed = pre_flushed;
        if hit_doc_limit && let Some(info) = self.flush_slot_if_non_empty(slot_idx)? {
            self.auto_flushes.fetch_add(1, Ordering::Relaxed);
            auto_flushed_bytes = auto_flushed_bytes.saturating_add(info.qseg_bytes_len);
            auto_flushed = Some(info);
        }

        while self.active_buffered_bytes.load(Ordering::Acquire) >= self.flush_threshold_bytes {
            match self.flush_largest_internal(true)? {
                Some(info) => {
                    auto_flushed_bytes = auto_flushed_bytes.saturating_add(info.qseg_bytes_len);
                    auto_flushed = Some(info);
                }
                None => break,
            }
        }

        Ok(IndexOpResult {
            id: id_string,
            seq_no: committed.seq_no,
            primary_term: committed.primary_term,
            version: committed.version,
            result: committed.result,
            auto_flushed,
            auto_flushed_bytes,
            stale: false,
        })
    }

    /// Executes a delete against `LiveVersionMap` under striped `docIdLock`.
    pub fn delete_document(
        &self,
        id: &str,
        primary_term: PrimaryTerm,
        concurrency: ConcurrencyCheck,
    ) -> QuorixResult<DeleteOpResult> {
        self.delete_document_internal::<fn(SeqNo, PrimaryTerm, u64) -> QuorixResult<()>>(
            id,
            primary_term,
            concurrency,
            None,
        )
        .map(|(res, _)| res)
    }

    /// Executes a delete after invoking `pre_wal(seq_no, primary_term, version)` before any
    /// in-memory version-map mutation when the delete allocates a sequence number.
    pub fn delete_document_with_pre_wal<F>(
        &self,
        id: &str,
        primary_term: PrimaryTerm,
        concurrency: ConcurrencyCheck,
        pre_wal: F,
    ) -> QuorixResult<DeleteOpResult>
    where
        F: FnOnce(SeqNo, PrimaryTerm, u64) -> QuorixResult<()>,
    {
        self.delete_document_internal(id, primary_term, concurrency, Some(pre_wal))
            .map(|(res, _)| res)
    }

    fn delete_document_internal<F>(
        &self,
        id: &str,
        primary_term: PrimaryTerm,
        concurrency: ConcurrencyCheck,
        pre_wal: Option<F>,
    ) -> QuorixResult<(DeleteOpResult, bool)>
    where
        F: FnOnce(SeqNo, PrimaryTerm, u64) -> QuorixResult<()>,
    {
        // Registered before the sequence number is allocated and kept until the tombstone is
        // recorded, so a commit cannot claim the delete as covered in between.
        //
        // The `docIdLock` comes first: a writer that holds it may wait at the refresh barrier,
        // which in turn waits for the deletes that are registered, so registering while
        // waiting for the lock could deadlock.
        let _lock = self.doc_locks.lock(id);
        self.doc_lock_acquisitions.fetch_add(1, Ordering::Relaxed);
        let _in_flight = self.begin_op();
        let res = if let Some(pre_wal) = pre_wal {
            if let Some(version) = self
                .live_version_map
                .delete_version_if_sequenced(id, concurrency)?
            {
                let seq_no = self.live_version_map.allocate_seq_no()?;
                let deleted = pre_wal(seq_no, primary_term, version).and_then(|()| {
                    self.live_version_map.delete_with_reserved_seq(
                        id,
                        primary_term,
                        concurrency,
                        Some(seq_no),
                    )
                });
                match deleted {
                    Ok(deleted) => deleted,
                    Err(err) => {
                        self.burn_seq_no(seq_no);
                        return Err(err);
                    }
                }
            } else {
                self.live_version_map.delete_with_reserved_seq(
                    id,
                    primary_term,
                    concurrency,
                    None,
                )?
            }
        } else {
            self.live_version_map
                .delete_with_reserved_seq(id, primary_term, concurrency, None)?
        };
        self.docs_deleted.fetch_add(1, Ordering::Relaxed);
        Ok((res, true))
    }

    /// Returns the highest sequence number `n` such that every operation up to `n` has left the
    /// write buffers: its document is in a segment that was flushed (the flush registers the
    /// segment before it stops counting as in flight), and no write or delete of it is still
    /// running. Operations above `n` may sit in a checked-out buffer, in an idle buffer or in a
    /// flush that has not finished, so a commit must not claim them as covered. `-1` means none.
    ///
    /// Read this before looking at which segments were flushed, never after: a flush that ends
    /// in between then still counts as in flight and merely lowers the result.
    pub fn unflushed_floor(&self) -> i64 {
        // Read first: a sequence number allocated later is above it and never claimed. A number
        // that is not completed (an operation of another copy that has not arrived yet) holds
        // the floor, because its operation will be logged and applied later.
        let mut floor = self
            .live_version_map
            .max_seq_no()
            .as_i64()
            .min(self.live_version_map.local_checkpoint().as_i64());
        let state = self
            .pool_state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        for (idx, slot) in state.slots.iter().enumerate() {
            match slot {
                DwptSlot::CheckedOut => floor = floor.min(state.checked_out_floors[idx]),
                DwptSlot::Idle(buf) => floor = floor.min(buf.seq_no_floor()),
            }
        }
        for in_flight in &state.inflight_floors {
            floor = floor.min(*in_flight);
        }
        floor.min(state.lost_flush_floor)
    }

    /// Returns the floor below the documents of a failed flush (see [`PoolState`]), or `None`
    /// when no flush of this pool failed. While it is set, acknowledged writes exist only in the
    /// WAL and the shard has to be restarted (or failed) to get them back into a segment.
    pub fn lost_flush_floor(&self) -> Option<i64> {
        let state = self
            .pool_state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        (state.lost_flush_floor != i64::MAX).then_some(state.lost_flush_floor)
    }

    /// [`Self::unflushed_floor`] that also stops below the oldest segment tombstone that no
    /// refresh applied yet. Everything up to the result is in flushed segments and its deletes
    /// and overwrites are registered, so only the live docs of published segments still have to
    /// absorb the pending tombstones.
    pub fn settled_seq_no(&self) -> i64 {
        // The pool is scanned first: a delete that finishes after the scan has recorded its
        // tombstone by the time the log is read, and one that is still running holds the floor.
        let unflushed = self.unflushed_floor();
        let pending = self.live_version_map.pending_tombstone_floor();
        unflushed.min(pending.saturating_sub(1))
    }

    /// Forgets the delete tombstones older than `gc_deletes_ms` that no unflushed document
    /// can still depend on. Safe to call while writes are buffered.
    pub fn prune_deleted(&self, gc_deletes_ms: u64) -> usize {
        let settled = self.unflushed_floor();
        self.live_version_map
            .prune_deleted_through(gc_deletes_ms, settled)
    }

    /// Deterministically seals and flushes the largest idle non-empty DWPT buffer.
    pub fn flush_largest(&self) -> QuorixResult<Option<FlushedSegmentInfo>> {
        self.flush_largest_internal(false)
    }

    /// Flushes all idle non-empty DWPT buffers through the configured [`DwptFlushSink`] to make
    /// buffered writes visible for NRT readers.
    pub fn refresh(&self) -> QuorixResult<Vec<FlushedSegmentInfo>> {
        self.refresh_with_cut().map(|(flushed, _)| flushed)
    }

    /// Segments sealed since the last cut, as `(segment, seq_no floor)`. Their documents
    /// belong to operations after that cut, so a refresh must not register them even when they
    /// are flushed already: they are registered by the next refresh. Read this after listing
    /// the flushed segments; a commit must not claim a sequence number above the lowest floor
    /// as covered while one of them is unregistered.
    #[must_use]
    pub fn sealed_since_cut(&self) -> Vec<(SegmentUlid, i64)> {
        self.pool_state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .sealed_since_cut
            .clone()
    }

    /// Whether any buffer holds a document, or a buffer is checked out or being flushed.
    #[must_use]
    pub fn has_unflushed_documents(&self) -> bool {
        let state = self
            .pool_state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        !state.in_flight_segments.is_empty()
            || state.slots.iter().any(|slot| match slot {
                DwptSlot::Idle(buf) => !buf.is_empty(),
                DwptSlot::CheckedOut => true,
            })
    }

    /// Establishes a point-in-time cut and flushes everything before it.
    ///
    /// The cut is a moment at which no write and no delete is running: every operation is
    /// either entirely before it or entirely after it. Returns the segments the refresh
    /// flushed and the NRT generation of the cut: tombstones of operations before the cut have
    /// a generation at or below it, later ones above it. When this returns, every operation
    /// before the cut is in a flushed segment whose documents are attached to the version map,
    /// including the buffers other threads sealed (auto flushes) before the cut.
    ///
    /// Buffers sealed after the cut are not part of this refresh (see
    /// [`Self::sealed_since_cut`]).
    pub fn refresh_with_cut(&self) -> QuorixResult<(Vec<FlushedSegmentInfo>, u64)> {
        let (to_flush, awaiting, generation) = self.cut();

        let flushed = if to_flush.len() > 1 && !cfg!(miri) {
            let results: Vec<QuorixResult<FlushedSegmentInfo>> = std::thread::scope(|scope| {
                let handles: Vec<_> = to_flush
                    .into_iter()
                    .map(|sealed| scope.spawn(move || self.execute_sealed_flush(sealed)))
                    .collect();
                handles
                    .into_iter()
                    .map(|h| {
                        h.join().unwrap_or_else(|_| {
                            Err(QuorixError::Internal {
                                reason: "parallel DWPT flush worker panicked".to_owned(),
                                caused_by: None,
                            })
                        })
                    })
                    .collect()
            });
            let mut out = Vec::with_capacity(results.len());
            let mut first_err: Option<QuorixError> = None;
            for res in results {
                match res {
                    Ok(info) => out.push(info),
                    Err(err) => {
                        if first_err.is_none() {
                            first_err = Some(err);
                        }
                    }
                }
            }
            if let Some(err) = first_err {
                return Err(err);
            }
            out
        } else {
            let mut out = Vec::with_capacity(to_flush.len());
            let mut iter = to_flush.into_iter();
            while let Some(sealed) = iter.next() {
                match self.execute_sealed_flush(sealed) {
                    Ok(info) => out.push(info),
                    Err(err) => {
                        for remaining in iter {
                            self.release_flush_accounting(
                                remaining.estimated_bytes(),
                                remaining.seq_no_floor(),
                                remaining.segment_ulid(),
                                true,
                            );
                        }
                        return Err(err);
                    }
                }
            }
            out
        };

        // The flushes other threads had in flight at the cut hold operations before it too.
        {
            let mut state = self
                .pool_state
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            while awaiting
                .iter()
                .any(|segment| state.in_flight_segments.contains(segment))
            {
                state = self
                    .pool_cv
                    .wait(state)
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
            }
        }
        // Every flush that started before the cut has attached its documents: a superseded
        // version of an operation up to the cut that is still recorded belongs to a buffer
        // that was dropped.
        self.live_version_map.purge_superseded_through(generation);

        self.manual_refreshes.fetch_add(1, Ordering::Relaxed);
        self.live_version_map.bump_nrt_generation();
        Ok((flushed, generation))
    }

    /// Waits for the writers to leave the buffers, seals every non-empty buffer and captures the
    /// NRT generation, all while new checkouts and deletes wait. Returns the sealed buffers, the
    /// segments whose flush was in flight already and the generation of the cut.
    ///
    /// The barrier lasts for the indexing time of one document: a checkout covers a single
    /// document and a running delete a single version-map update. It is released on every path.
    /// Callers must not hold a checkout, and the writers must not wait for anything the caller
    /// holds while they hold one.
    fn cut(&self) -> (Vec<DwptBuffer>, Vec<SegmentUlid>, u64) {
        {
            let mut state = self
                .pool_state
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            while state.barrier {
                state = self
                    .pool_cv
                    .wait(state)
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
            }
            state.barrier = true;
        }
        let _release = BarrierGuard { pool: self };
        let mut state = self
            .pool_state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        while state.running_ops > 0
            || state
                .slots
                .iter()
                .any(|slot| matches!(slot, DwptSlot::CheckedOut))
        {
            state = self
                .pool_cv
                .wait(state)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
        }
        let awaiting = state.in_flight_segments.clone();
        let mut sealed = Vec::new();
        while let Some((_idx, buf)) = self.take_largest_idle_non_empty(&mut state, None) {
            state.in_flight_flushes += 1;
            sealed.push(buf);
        }
        let generation = self.live_version_map.bump_nrt_generation();
        state.sealed_since_cut.clear();
        drop(state);
        (sealed, awaiting, generation)
    }

    /// Async NRT refresh writing every idle non-empty DWPT directly to disk via [`StorageIo`] and
    /// pooled 4KB-aligned [`AlignedBuf`](quorix_storage::AlignedBuf) chunks.
    pub async fn refresh_to_storage<S: StorageIo>(
        &self,
        io: &S,
        buf_pool: &Arc<AlignedBufPool>,
        dir: &Path,
    ) -> QuorixResult<Vec<FlushedSegmentInfo>> {
        let sink = QsegFlushSink::in_memory();
        let mut flushed = Vec::new();
        loop {
            let sealed = {
                let mut state = self
                    .pool_state
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                match self.take_largest_idle_non_empty(&mut state, None) {
                    Some((_idx, buf)) => {
                        state.in_flight_flushes += 1;
                        buf
                    }
                    None => break,
                }
            };
            let sealed_bytes = sealed.estimated_bytes();
            let guard = InFlightFlushGuard {
                pool: self,
                sealed_bytes,
                floor: sealed.seq_no_floor(),
                segment: sealed.segment_ulid(),
                completed: false,
            };
            let flushed_docs: Vec<(String, SeqNo, u32)> = sealed
                .primary_ids()
                .iter()
                .map(|(id, entry)| (id.clone(), entry.seq_no, entry.doc_id))
                .collect();
            let info = sink
                .flush_dwpt_to_storage(sealed, io, buf_pool, dir)
                .await?;
            self.live_version_map
                .attach_flushed_segment(info.segment_ulid, &flushed_docs);
            guard.finish();
            flushed.push(info);
        }
        self.manual_refreshes.fetch_add(1, Ordering::Relaxed);
        self.live_version_map.bump_nrt_generation();
        Ok(flushed)
    }

    /// Flushes buffers while the pool is over its limits. Returns the last flushed segment and the
    /// total `.qseg` bytes of all segments flushed here.
    fn apply_backpressure_if_needed(&self) -> QuorixResult<(Option<FlushedSegmentInfo>, u64)> {
        let mut last_flushed = None;
        let mut flushed_bytes = 0u64;
        loop {
            let active = self.active_buffered_bytes.load(Ordering::Acquire);
            let total = active.saturating_add(self.flushing_bytes.load(Ordering::Acquire));
            if active < self.flush_threshold_bytes
                && total < self.config.indexing_buffer_bytes
                && !self.node_wants_flush()
            {
                break;
            }
            let sealed = {
                let mut state = self
                    .pool_state
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                let active = self.active_buffered_bytes.load(Ordering::Acquire);
                let total = active.saturating_add(self.flushing_bytes.load(Ordering::Acquire));
                let over_threshold =
                    active >= self.flush_threshold_bytes || self.node_wants_flush();
                let over_hard_limit = total >= self.config.indexing_buffer_bytes;
                if !over_threshold && !over_hard_limit {
                    break;
                }
                if over_threshold
                    && let Some((_idx, buf)) = self
                        .take_largest_idle_non_empty(&mut state, Some(self.flush_min_bytes(active)))
                {
                    state.in_flight_flushes += 1;
                    Some(buf)
                } else if over_hard_limit && state.in_flight_flushes > 0 {
                    // Stall only when active + flushing reaches the hard indexing buffer limit.
                    let _state = self
                        .pool_cv
                        .wait(state)
                        .unwrap_or_else(|poisoned| poisoned.into_inner());
                    continue;
                } else if over_hard_limit
                    && let Some((_idx, buf)) = self.take_largest_idle_non_empty(&mut state, None)
                {
                    state.in_flight_flushes += 1;
                    Some(buf)
                } else {
                    None
                }
            };
            match sealed {
                Some(buf) => {
                    let info = self.execute_sealed_flush(buf)?;
                    self.auto_flushes.fetch_add(1, Ordering::Relaxed);
                    flushed_bytes = flushed_bytes.saturating_add(info.qseg_bytes_len);
                    last_flushed = Some(info);
                }
                None => break,
            }
        }
        Ok((last_flushed, flushed_bytes))
    }

    fn flush_largest_internal(
        &self,
        count_as_auto: bool,
    ) -> QuorixResult<Option<FlushedSegmentInfo>> {
        let min_bytes = count_as_auto.then(|| self.min_threshold_flush_bytes());
        let sealed = {
            let mut state = self
                .pool_state
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            // Re-check under the pool lock so concurrent writers crossing the threshold do not
            // cascade and flush buffers after another writer already lowered active bytes.
            if count_as_auto
                && self.active_buffered_bytes.load(Ordering::Acquire) < self.flush_threshold_bytes
            {
                return Ok(None);
            }
            match self.take_largest_idle_non_empty(&mut state, min_bytes) {
                Some((_idx, buf)) => {
                    state.in_flight_flushes += 1;
                    buf
                }
                None => return Ok(None),
            }
        };
        let info = self.execute_sealed_flush(sealed)?;
        if count_as_auto {
            self.auto_flushes.fetch_add(1, Ordering::Relaxed);
        }
        Ok(Some(info))
    }

    fn flush_slot_if_non_empty(&self, slot_idx: usize) -> QuorixResult<Option<FlushedSegmentInfo>> {
        let sealed = {
            let mut state = self
                .pool_state
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let should_take = matches!(
                state.slots.get(slot_idx),
                Some(DwptSlot::Idle(buf)) if !buf.is_empty()
            );
            if !should_take {
                return Ok(None);
            }
            let fresh = self.new_empty_dwpt();
            let prev =
                std::mem::replace(&mut state.slots[slot_idx], DwptSlot::Idle(Box::new(fresh)));
            let DwptSlot::Idle(buf) = prev else {
                return Ok(None);
            };
            self.move_active_to_flushing(buf.estimated_bytes());
            state.in_flight_flushes += 1;
            state.note_sealed(buf.segment_ulid(), buf.seq_no_floor());
            *buf
        };
        self.execute_sealed_flush(sealed).map(Some)
    }

    fn execute_sealed_flush(&self, sealed: DwptBuffer) -> QuorixResult<FlushedSegmentInfo> {
        let sealed_bytes = sealed.estimated_bytes();
        let guard = InFlightFlushGuard {
            pool: self,
            sealed_bytes,
            floor: sealed.seq_no_floor(),
            segment: sealed.segment_ulid(),
            completed: false,
        };
        let flushed_docs: Vec<(String, SeqNo, u32)> = sealed
            .primary_ids()
            .iter()
            .map(|(id, entry)| (id.clone(), entry.seq_no, entry.doc_id))
            .collect();
        let info = self.flush_sink.flush_dwpt(sealed)?;
        let flushed_docs = match &info.doc_remap {
            Some(remap) => flushed_docs
                .into_iter()
                .filter_map(|(id, seq_no, doc_id)| {
                    let doc_id = remap.get(doc_id as usize).copied().unwrap_or(doc_id);
                    (doc_id != crate::merge::DELETED_DOC_ID).then_some((id, seq_no, doc_id))
                })
                .collect(),
            None => flushed_docs,
        };
        self.live_version_map
            .attach_flushed_segment(info.segment_ulid, &flushed_docs);
        self.flush_sink.segment_attached(info.segment_ulid);
        guard.finish();
        Ok(info)
    }

    fn take_largest_idle_non_empty(
        &self,
        state: &mut PoolState,
        min_bytes_if_multiple: Option<usize>,
    ) -> Option<(usize, DwptBuffer)> {
        let mut best: Option<(usize, usize)> = None;
        let mut idle_non_empty_count = 0usize;
        let mut checked_out_count = 0usize;
        for (idx, slot) in state.slots.iter().enumerate() {
            match slot {
                DwptSlot::Idle(buf) if !buf.is_empty() => {
                    idle_non_empty_count += 1;
                    let bytes = buf.estimated_bytes();
                    let is_better = match best {
                        None => true,
                        Some((_, best_bytes)) => bytes > best_bytes,
                    };
                    if is_better {
                        best = Some((idx, bytes));
                    }
                }
                DwptSlot::CheckedOut => {
                    checked_out_count += 1;
                }
                DwptSlot::Idle(_) => {}
            }
        }
        let (target_idx, best_bytes) = best?;
        if let Some(min_bytes) = min_bytes_if_multiple
            && best_bytes < min_bytes
            && (idle_non_empty_count > 1 || checked_out_count > 0)
        {
            return None;
        }
        let fresh = self.new_empty_dwpt();
        let prev = std::mem::replace(
            &mut state.slots[target_idx],
            DwptSlot::Idle(Box::new(fresh)),
        );
        match prev {
            DwptSlot::Idle(buf) => {
                self.move_active_to_flushing(buf.estimated_bytes());
                // Registered under the same lock that sealed the buffer, so no observer sees
                // its documents neither in a slot nor in flight.
                state.note_sealed(buf.segment_ulid(), buf.seq_no_floor());
                Some((target_idx, *buf))
            }
            DwptSlot::CheckedOut => None,
        }
    }

    fn move_active_to_flushing(&self, sealed_bytes: usize) {
        // Add to flushing first so `active + flushing` never transiently under-counts.
        self.flushing_bytes
            .fetch_add(sealed_bytes, Ordering::AcqRel);
        let mut prev = self.active_buffered_bytes.load(Ordering::Acquire);
        loop {
            let next = prev.saturating_sub(sealed_bytes);
            match self.active_buffered_bytes.compare_exchange_weak(
                prev,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break,
                Err(observed) => prev = observed,
            }
        }
    }

    fn new_empty_dwpt(&self) -> DwptBuffer {
        let ulid = {
            let mut rng = self
                .ulid_rng
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            SegmentUlid::generate(&DynClock(Arc::clone(&self.clock)), &mut *rng)
        };
        let mut dwpt = DwptBuffer::with_analyzer(
            ulid,
            self.default_analyzer_name.clone(),
            Arc::clone(&self.default_analyzer),
        )
        .with_schema_version(self.config.schema_version)
        .with_positions_offsets(self.config.store_positions_offsets);
        for (field_id, name, analyzer) in &self.field_analyzers {
            dwpt.set_field_analyzer(*field_id, name.clone(), Arc::clone(analyzer));
        }
        {
            let disabled = self
                .disabled_doc_values
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            for &field_id in disabled.iter() {
                dwpt.set_field_doc_values(field_id, false);
            }
        }
        {
            let options = self
                .text_options
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            for (field_id, opts) in options.iter() {
                dwpt.set_field_text_options(*field_id, opts.clone());
            }
        }
        dwpt
    }

    /// Marks the start of a write request on this thread. A request that runs alone continues in
    /// the buffer that holds the most data, whichever thread serves it, so the documents of a
    /// client that writes one request after the other stay in order and in one segment.
    pub fn begin_write(&self) -> WriteScope<'_> {
        if self.active_writes.fetch_add(1, Ordering::AcqRel) == 0 {
            let state = self
                .pool_state
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let fullest = state
                .slots
                .iter()
                .enumerate()
                .filter_map(|(idx, slot)| match slot {
                    DwptSlot::Idle(buf) if !buf.is_empty() => Some((buf.estimated_bytes(), idx)),
                    _ => None,
                })
                .max_by_key(|&(bytes, idx)| (bytes, std::cmp::Reverse(idx)));
            drop(state);
            if let Some((_, idx)) = fullest {
                THREAD_SLOT_HINT.with(|cell| cell.set((self.pool_id, idx)));
            }
        }
        WriteScope { pool: self }
    }

    fn preferred_slot(&self, slot_count: usize) -> usize {
        let cached = THREAD_SLOT_HINT.with(|cell| cell.get());
        if cached.0 == self.pool_id {
            return cached.1 % slot_count;
        }
        let mut state = self
            .pool_state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let assigned = state.next_slot_hint % slot_count;
        state.next_slot_hint = state.next_slot_hint.wrapping_add(1);
        drop(state);
        THREAD_SLOT_HINT.with(|cell| cell.set((self.pool_id, assigned)));
        assigned
    }

    /// Floor of a buffer that was just checked out: its holder allocates every further sequence
    /// number after this point, so each is above the highest one allocated so far.
    ///
    /// Waits while a refresh establishes its cut, so a delete is either complete before the cut
    /// or starts after it. Call it only after the `docIdLock` of the id is held and before the
    /// sequence number is allocated.
    fn begin_op(&self) -> OpFloorGuard<'_> {
        let mut state = self
            .pool_state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        while state.barrier {
            state = self
                .pool_cv
                .wait(state)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
        }
        let floor = self.live_version_map.max_seq_no().as_i64();
        state.inflight_floors.push(floor);
        state.running_ops += 1;
        OpFloorGuard { pool: self, floor }
    }

    fn checkout_floor(&self, buf: &DwptBuffer) -> i64 {
        buf.seq_no_floor()
            .min(self.live_version_map.max_seq_no().as_i64())
    }

    fn checkout_dwpt(&self) -> CheckoutGuard<'_> {
        let preferred = self.preferred_slot(self.config.max_active_dwpts);
        let mut state = self
            .pool_state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());

        loop {
            if state.barrier {
                state = self
                    .pool_cv
                    .wait(state)
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                continue;
            }
            let len = state.slots.len();
            if matches!(state.slots[preferred], DwptSlot::Idle(_)) {
                let DwptSlot::Idle(buf) =
                    std::mem::replace(&mut state.slots[preferred], DwptSlot::CheckedOut)
                else {
                    unreachable!();
                };
                state.checked_out_floors[preferred] = self.checkout_floor(&buf);
                return CheckoutGuard {
                    pool: self,
                    slot_idx: preferred,
                    buffer: Some(*buf),
                };
            }

            for offset in 1..len {
                let idx = (preferred + offset) % len;
                if matches!(state.slots[idx], DwptSlot::Idle(_)) {
                    let DwptSlot::Idle(buf) =
                        std::mem::replace(&mut state.slots[idx], DwptSlot::CheckedOut)
                    else {
                        unreachable!();
                    };
                    state.checked_out_floors[idx] = self.checkout_floor(&buf);
                    // The thread keeps the slot it had to take: two writers that wanted the
                    // same slot stop alternating documents in one buffer, which would
                    // interleave unrelated documents inside a segment and lose the locality
                    // of the ingest order.
                    THREAD_SLOT_HINT.with(|cell| cell.set((self.pool_id, idx)));
                    return CheckoutGuard {
                        pool: self,
                        slot_idx: idx,
                        buffer: Some(*buf),
                    };
                }
            }

            state = self
                .pool_cv
                .wait(state)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
        }
    }

    /// Ends the accounting of one sealed buffer. `lost` is `true` when the buffer was dropped
    /// without a flushed segment: its floor then stays in the pool (see
    /// [`PoolState::lost_flush_floor`]).
    fn release_flush_accounting(
        &self,
        sealed_bytes: usize,
        floor: i64,
        segment: SegmentUlid,
        lost: bool,
    ) {
        let mut prev = self.flushing_bytes.load(Ordering::Acquire);
        loop {
            let next = prev.saturating_sub(sealed_bytes);
            match self.flushing_bytes.compare_exchange_weak(
                prev,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break,
                Err(observed) => prev = observed,
            }
        }
        self.report_to_node_budget(
            self.active_buffered_bytes
                .load(Ordering::Acquire)
                .saturating_add(self.flushing_bytes.load(Ordering::Acquire)),
        );
        let mut state = self
            .pool_state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        state.in_flight_flushes = state.in_flight_flushes.saturating_sub(1);
        state.release_sealed(segment, floor);
        if lost {
            state.lost_flush_floor = state.lost_flush_floor.min(floor);
        }
        self.pool_cv.notify_all();
    }

    /// Tells the node budget (if any) how many bytes this pool buffers now. The pool keeps what
    /// it reported last, so concurrent reports add up to the exact current total.
    fn report_to_node_budget(&self, total: usize) {
        if let Some(budget) = &self.config.node_budget {
            let previous = self.node_reported_bytes.swap(total, Ordering::AcqRel);
            budget.adjust(previous, total);
        }
    }

    /// Whether the node budget asks writers to flush and this pool holds enough bytes for a
    /// flush to matter. A pool below that size cannot lower the node total by a useful amount,
    /// so flushing it on every write while other pools hold the budget would only produce one
    /// tiny segment per write.
    fn node_wants_flush(&self) -> bool {
        self.config.node_budget.as_ref().is_some_and(|budget| {
            budget.over_flush_threshold()
                && self.active_buffered_bytes.load(Ordering::Acquire)
                    >= NODE_FLUSH_MIN_BYTES.min(budget.limit() / 16).max(1)
        })
    }
}

impl Drop for DwptPool {
    fn drop(&mut self) {
        self.report_to_node_budget(0);
    }
}

/// Lasts for one write request (see [`DwptPool::begin_write`]).
#[derive(Debug)]
pub struct WriteScope<'a> {
    pool: &'a DwptPool,
}

impl Drop for WriteScope<'_> {
    fn drop(&mut self) {
        self.pool.active_writes.fetch_sub(1, Ordering::AcqRel);
    }
}

struct CheckoutGuard<'a> {
    pool: &'a DwptPool,
    slot_idx: usize,
    buffer: Option<DwptBuffer>,
}

impl CheckoutGuard<'_> {
    #[inline]
    fn slot_idx(&self) -> usize {
        self.slot_idx
    }

    #[inline]
    fn buffer_mut(&mut self) -> &mut DwptBuffer {
        self.buffer.as_mut().expect("checked-out buffer present")
    }
}

impl Drop for CheckoutGuard<'_> {
    fn drop(&mut self) {
        if let Some(buf) = self.buffer.take() {
            let mut state = self
                .pool
                .pool_state
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            state.slots[self.slot_idx] = DwptSlot::Idle(Box::new(buf));
            self.pool.pool_cv.notify_all();
        }
    }
}

/// Keeps the floor of a running delete in the pool state (see [`DwptPool::unflushed_floor`]).
struct OpFloorGuard<'a> {
    pool: &'a DwptPool,
    floor: i64,
}

impl Drop for OpFloorGuard<'_> {
    fn drop(&mut self) {
        let mut state = self
            .pool
            .pool_state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        state.release_floor(self.floor);
        state.running_ops = state.running_ops.saturating_sub(1);
        self.pool.pool_cv.notify_all();
    }
}

/// Clears the refresh barrier when dropped, on every path out of [`DwptPool::cut`].
struct BarrierGuard<'a> {
    pool: &'a DwptPool,
}

impl Drop for BarrierGuard<'_> {
    fn drop(&mut self) {
        let mut state = self
            .pool
            .pool_state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        state.barrier = false;
        self.pool.pool_cv.notify_all();
    }
}

struct InFlightFlushGuard<'a> {
    pool: &'a DwptPool,
    sealed_bytes: usize,
    floor: i64,
    segment: SegmentUlid,
    completed: bool,
}

impl InFlightFlushGuard<'_> {
    fn finish(mut self) {
        self.completed = true;
        self.pool
            .release_flush_accounting(self.sealed_bytes, self.floor, self.segment, false);
    }
}

impl Drop for InFlightFlushGuard<'_> {
    fn drop(&mut self) {
        if !self.completed {
            // The buffer was consumed by a flush that did not complete.
            self.pool
                .release_flush_accounting(self.sealed_bytes, self.floor, self.segment, true);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dwpt::buffer::DwptFieldValue;
    use crate::id_index::DocumentId;
    use quorix_common::{MemoryProfile, SimClock, SimRng};

    fn test_pool(buffer_bytes: usize, max_dwpts: usize) -> (DwptPool, Arc<QsegFlushSink>) {
        let cfg = DwptPoolConfig::new("logs", ShardId::new(0), buffer_bytes)
            .with_max_active_dwpts(max_dwpts)
            .with_doc_lock_stripes(64)
            .with_version_map_shards(16);
        let sink = Arc::new(QsegFlushSink::in_memory());
        let clock: Arc<dyn QuorixClock> = Arc::new(SimClock::new(1_700_000_000_000));
        let pool = DwptPool::with_clock_and_rng(
            cfg,
            Arc::clone(&sink) as Arc<dyn DwptFlushSink>,
            clock,
            Box::new(SimRng::from_seed(11)),
            Box::new(SimRng::from_seed(22)),
        )
        .expect("pool");
        (pool, sink)
    }

    fn pool_with_budget(
        name: &str,
        budget: &Arc<NodeWriteBudget>,
        pool_bytes: usize,
    ) -> (DwptPool, Arc<QsegFlushSink>) {
        let cfg = DwptPoolConfig::new(name, ShardId::new(0), pool_bytes)
            .with_max_active_dwpts(1)
            .with_doc_lock_stripes(64)
            .with_version_map_shards(16)
            .with_node_budget(Arc::clone(budget));
        let sink = Arc::new(QsegFlushSink::in_memory());
        let clock: Arc<dyn QuorixClock> = Arc::new(SimClock::new(1_700_000_000_000));
        let pool = DwptPool::with_clock_and_rng(
            cfg,
            Arc::clone(&sink) as Arc<dyn DwptFlushSink>,
            clock,
            Box::new(SimRng::from_seed(11)),
            Box::new(SimRng::from_seed(22)),
        )
        .expect("pool");
        (pool, sink)
    }

    fn index_filler(pool: &DwptPool, id: &str, len: usize) {
        let payload = vec![b'a'; len];
        pool.index_document(&DwptDocument {
            id: DocumentId::user_provided(id.to_owned()).expect("id"),
            op_type: DocOpType::Index,
            concurrency: ConcurrencyCheck::None,
            primary_term: PrimaryTerm::INITIAL,
            fields: &[],
            raw_source: &payload,
        })
        .expect("index");
    }

    #[test]
    fn node_budget_sums_the_buffers_of_all_pools_and_releases_them_on_drop() {
        let budget = NodeWriteBudget::new(64 * 1024 * 1024);
        let (first, _sink_a) = pool_with_budget("a", &budget, 32 * 1024 * 1024);
        let (second, _sink_b) = pool_with_budget("b", &budget, 32 * 1024 * 1024);
        index_filler(&first, "a-1", 4096);
        index_filler(&second, "b-1", 8192);
        let expected = first.active_buffered_bytes()
            + first.flushing_bytes()
            + second.active_buffered_bytes()
            + second.flushing_bytes();
        assert!(expected > 0);
        assert_eq!(budget.buffered(), expected);

        let first_total = first.active_buffered_bytes() + first.flushing_bytes();
        drop(first);
        assert_eq!(budget.buffered(), expected - first_total);
        drop(second);
        assert_eq!(budget.buffered(), 0);
    }

    #[test]
    fn node_budget_over_threshold_flushes_the_writing_pool() {
        // Pool ceilings are far above the node budget, so only the node total can trigger a flush.
        let budget = NodeWriteBudget::new(64 * 1024);
        let (pool, _sink) = pool_with_budget("busy", &budget, 64 * 1024 * 1024);
        for i in 0..200 {
            index_filler(&pool, &format!("d-{i}"), 4096);
        }
        assert!(
            pool.stats().auto_flushes > 0,
            "the node budget must make the pool flush"
        );
        assert!(budget.buffered() < 4 * budget.limit());
    }

    #[test]
    fn config_wires_memory_budget_and_validates_bounds() {
        let budget = MemoryBudget::from_total_bytes(64 * 1024 * 1024, MemoryProfile::LogsIngest);
        let cfg = DwptPoolConfig::from_memory_budget("metrics", ShardId::new(2), &budget);
        assert_eq!(
            cfg.indexing_buffer_bytes as u64,
            budget.indexing_buffer_bytes
        );
        assert_eq!(
            cfg.flush_threshold_bytes(),
            ((budget.indexing_buffer_bytes as f64) * 0.80) as usize
        );
        cfg.validate().expect("valid config");

        assert!(
            DwptPoolConfig::new("", ShardId::new(0), 4096)
                .validate()
                .is_err()
        );
        assert!(
            DwptPoolConfig::new("x", ShardId::new(0), 0)
                .validate()
                .is_err()
        );
        assert!(
            DwptPoolConfig::new("x", ShardId::new(0), 4096)
                .with_flush_threshold_ratio(0.0)
                .validate()
                .is_err()
        );
        assert!(
            DwptPoolConfig::new("x", ShardId::new(0), 4096)
                .with_flush_threshold_ratio(1.01)
                .validate()
                .is_err()
        );
        assert!(
            DwptPoolConfig::new("x", ShardId::new(0), 4096)
                .with_max_active_dwpts(0)
                .validate()
                .is_err()
        );
        assert!(
            DwptPoolConfig::new("x", ShardId::new(0), 4096)
                .with_max_docs_per_dwpt(0)
                .validate()
                .is_err()
        );
    }

    #[test]
    fn auto_id_fast_path_skips_doc_lock_and_largest_dwpt_flushes_first() {
        let (pool, sink) = test_pool(1024 * 1024, 3);
        let auto_id = pool.next_auto_id();
        let doc_id = DocumentId::auto_generated(auto_id);
        let auto_str = doc_id.to_id_string();
        // Hold the exact stripe lock belonging to `auto_id` to prove zero lock acquisition.
        let held = pool.doc_locks.lock(&auto_str);
        let fields = [(FieldId::new(0), "msg", DwptFieldValue::Text("hello world"))];
        let res = pool
            .index_document(&DwptDocument {
                id: doc_id,
                op_type: DocOpType::Index,
                concurrency: ConcurrencyCheck::None,
                primary_term: PrimaryTerm::INITIAL,
                fields: &fields,
                raw_source: br#"{"msg":"hello world"}"#,
            })
            .expect("auto-id index succeeds without docIdLock");
        drop(held);

        assert_eq!(res.seq_no.as_i64(), 0);
        assert_eq!(res.result, IndexResultKind::Created);
        assert_eq!(pool.stats().auto_id_fast_path_ops, 1);
        assert_eq!(pool.stats().doc_lock_acquisitions, 0);

        // Manually populate slots 0, 1, 2 with distinct sizes and confirm slot 1 (largest) flushes first.
        let (largest_ulid, largest_bytes) = {
            let mut state = pool.pool_state.lock().expect("state");
            let sizes = [(0usize, 128usize), (1usize, 4096usize), (2usize, 512usize)];
            let mut added = 0usize;
            let mut target_ulid = SegmentUlid::from_bytes([0; 16]);
            let mut target_bytes = 0usize;
            for (slot_idx, payload_len) in sizes {
                let DwptSlot::Idle(buf) = &mut state.slots[slot_idx] else {
                    panic!("expected idle slot {slot_idx}");
                };
                let before = buf.estimated_bytes();
                let payload = vec![b'a'; payload_len];
                let d = DwptDocument {
                    id: DocumentId::user_provided(format!("slot-{slot_idx}")).expect("id"),
                    op_type: DocOpType::Index,
                    concurrency: ConcurrencyCheck::None,
                    primary_term: PrimaryTerm::INITIAL,
                    fields: &[],
                    raw_source: &payload,
                };
                buf.index_document(&d, SeqNo::new(10 + slot_idx as u64).expect("seq"), 1)
                    .expect("index into slot");
                let after = buf.estimated_bytes();
                added += after - before;
                if slot_idx == 1 {
                    target_ulid = buf.segment_ulid();
                    target_bytes = after;
                }
            }
            pool.active_buffered_bytes
                .fetch_add(added, Ordering::AcqRel);
            (target_ulid, target_bytes)
        };

        let flushed = pool
            .flush_largest()
            .expect("flush largest")
            .expect("non-empty");
        assert_eq!(flushed.segment_ulid, largest_ulid);
        assert_eq!(flushed.bytes_flushed, largest_bytes);
        assert_eq!(sink.flushed_count(), 1);

        let rest = pool.refresh().expect("refresh remaining");
        assert_eq!(rest.len(), 2);
        assert_eq!(pool.total_buffered_bytes(), 0);
        assert_eq!(pool.active_buffered_bytes(), 0);
        assert_eq!(pool.flushing_bytes(), 0);
        assert_eq!(sink.flushed_count(), 3);
    }

    #[test]
    fn auto_flush_largest_skips_when_active_drops_below_threshold() {
        let (pool, sink) = test_pool(64 * 1024, 2);
        let threshold = pool.flush_threshold_bytes();
        // Fill two slots: below threshold together, each above min_threshold_flush_bytes.
        let add_to_slot = |slot_idx: usize, id: &str, len: usize| {
            let mut state = pool.pool_state.lock().expect("state");
            let DwptSlot::Idle(buf) = &mut state.slots[slot_idx] else {
                panic!("expected idle slot {slot_idx}");
            };
            let before = buf.estimated_bytes();
            let payload = vec![b'x'; len];
            buf.index_document(
                &user_doc(id, &payload),
                SeqNo::new(slot_idx as u64).expect("seq"),
                1,
            )
            .expect("index into slot");
            let delta = buf.estimated_bytes() - before;
            pool.active_buffered_bytes
                .fetch_add(delta, Ordering::AcqRel);
        };

        add_to_slot(0, "a", 20 * 1024);
        add_to_slot(1, "b", 12 * 1024);
        assert!(pool.active_buffered_bytes() < threshold);
        assert!(
            pool.flush_largest_internal(true)
                .expect("auto flush below threshold")
                .is_none()
        );
        assert_eq!(sink.flushed_count(), 0);

        add_to_slot(0, "a2", 24 * 1024);
        assert!(pool.active_buffered_bytes() >= threshold);
        assert!(
            pool.flush_largest_internal(true)
                .expect("first auto flush above threshold")
                .is_some()
        );
        assert_eq!(sink.flushed_count(), 1);
        assert!(pool.active_buffered_bytes() < threshold);

        // Simulates a second writer that observed active >= threshold before the first flush.
        assert!(
            pool.flush_largest_internal(true)
                .expect("second auto flush after threshold cleared")
                .is_none()
        );
        assert_eq!(sink.flushed_count(), 1);
    }

    #[test]
    fn concurrent_writers_past_threshold_produce_bounded_segments() {
        let buffer_bytes = 64 * 1024;
        let max_dwpts = 4;
        let writers = 8usize;
        let docs_per_writer = 64usize;
        let payload_len = 1024usize;
        let (pool, sink) = test_pool(buffer_bytes, max_dwpts);
        let threshold = pool.flush_threshold_bytes();

        std::thread::scope(|scope| {
            for wid in 0..writers {
                let pool_ref = &pool;
                scope.spawn(move || {
                    let payload = vec![b'x'; payload_len];
                    for i in 0..docs_per_writer {
                        let doc_id = DocumentId::user_provided(format!("w-{wid}-{i}")).expect("id");
                        pool_ref
                            .index_document(&DwptDocument {
                                id: doc_id,
                                op_type: DocOpType::Index,
                                concurrency: ConcurrencyCheck::None,
                                primary_term: PrimaryTerm::INITIAL,
                                fields: &[],
                                raw_source: &payload,
                            })
                            .expect("index document");
                    }
                });
            }
        });

        let _ = pool.refresh().expect("final refresh");
        let total_docs_bytes = writers * docs_per_writer * payload_len;
        let max_expected_segments = 4 * (total_docs_bytes / threshold) + 8;
        let actual_segments = sink.flushed_count();

        assert_eq!(pool.active_buffered_bytes(), 0);
        assert_eq!(pool.flushing_bytes(), 0);
        assert_eq!(pool.total_buffered_bytes(), 0);
        assert!(
            actual_segments >= 1,
            "expected at least one flushed segment"
        );
        assert!(
            actual_segments <= max_expected_segments,
            "flush cascade detected: produced {actual_segments} segments (limit {max_expected_segments})"
        );
    }
    fn user_doc<'a>(id: &str, payload: &'a [u8]) -> DwptDocument<'a> {
        DwptDocument {
            id: DocumentId::user_provided(id.to_owned()).expect("id"),
            op_type: DocOpType::Index,
            concurrency: ConcurrencyCheck::None,
            primary_term: PrimaryTerm::INITIAL,
            fields: &[],
            raw_source: payload,
        }
    }

    #[test]
    fn settled_seq_no_stays_below_a_checked_out_buffer() {
        let (pool, sink) = test_pool(32 * 1024 * 1024, 2);
        index_filler(&pool, "a", 64);
        assert_eq!(
            pool.settled_seq_no(),
            -1,
            "an idle buffer is not flushed yet"
        );
        let mut observed = None;
        pool.index_document_with_pre_wal(&user_doc("b", b"{}"), |seq_no, _, _| {
            assert_eq!(seq_no.as_i64(), 1);
            // The buffer holding seq 0 is checked out by this very write, so nothing may be
            // claimed as flushed. A refresh cannot run here: its cut waits for every checkout.
            observed = Some(pool.settled_seq_no());
            Ok(())
        })
        .expect("index with pre-wal");
        assert_eq!(observed, Some(-1));
        assert_eq!(sink.flushed_count(), 0);

        assert_eq!(pool.refresh().expect("refresh").len(), 1);
        assert_eq!(pool.settled_seq_no(), 1);
    }

    #[test]
    fn settled_seq_no_holds_while_a_delete_is_running() {
        let (pool, _sink) = test_pool(32 * 1024 * 1024, 1);
        index_filler(&pool, "a", 64);
        pool.refresh().expect("refresh");
        let mut observed = None;
        pool.delete_document_with_pre_wal(
            "a",
            PrimaryTerm::INITIAL,
            ConcurrencyCheck::None,
            |seq_no, _, _| {
                assert_eq!(seq_no.as_i64(), 1);
                observed = Some(pool.settled_seq_no());
                Ok(())
            },
        )
        .expect("delete");
        assert_eq!(
            observed,
            Some(0),
            "the running delete (seq 1) is not settled"
        );
        // The delete hides a flushed document: its tombstone stays pending for the refresh.
        assert_eq!(pool.settled_seq_no(), 0);
    }

    #[test]
    fn a_lone_writer_fills_one_buffer_from_any_thread() {
        let (pool, _sink) = test_pool(32 * 1024 * 1024, 4);
        let write = |id: &str| {
            std::thread::scope(|scope| {
                scope
                    .spawn(|| {
                        let _scope = pool.begin_write();
                        index_filler(&pool, id, 16);
                        THREAD_SLOT_HINT.with(Cell::get).1
                    })
                    .join()
                    .expect("writer")
            })
        };
        let first = write("a");
        assert_eq!([write("b"), write("c")], [first, first]);
        // Next to another request a thread gets a buffer of its own.
        let _other = pool.begin_write();
        assert_ne!(write("d"), first);
    }

    #[test]
    fn a_writer_that_cannot_get_its_slot_keeps_the_one_it_took() {
        let (pool, _sink) = test_pool(32 * 1024 * 1024, 4);
        let held = pool.checkout_dwpt();
        let taken = held.slot_idx();
        let pool_id = pool.pool_id;
        // A second writer that prefers the held slot falls back to another one and keeps it,
        // so the two stop alternating documents in one buffer.
        let (first, second, hint) = std::thread::scope(|scope| {
            scope
                .spawn(|| {
                    THREAD_SLOT_HINT.with(|cell| cell.set((pool_id, taken)));
                    let first = pool.checkout_dwpt().slot_idx();
                    let second = pool.checkout_dwpt().slot_idx();
                    (first, second, THREAD_SLOT_HINT.with(Cell::get))
                })
                .join()
                .expect("writer")
        });
        assert_ne!(first, taken, "the held slot is not handed out twice");
        assert_eq!(second, first, "the writer keeps its fallback slot");
        assert_eq!(hint, (pool_id, first));
        drop(held);
    }

    struct FailingSink;

    impl DwptFlushSink for FailingSink {
        fn flush_dwpt(&self, _dwpt: DwptBuffer) -> QuorixResult<FlushedSegmentInfo> {
            Err(QuorixError::Internal {
                reason: "simulated flush failure".to_owned(),
                caused_by: None,
            })
        }
    }

    #[test]
    fn settled_seq_no_stays_below_documents_of_a_failed_flush() {
        let cfg = DwptPoolConfig::new("logs", ShardId::new(0), 32 * 1024 * 1024)
            .with_max_active_dwpts(1)
            .with_doc_lock_stripes(64)
            .with_version_map_shards(16);
        let clock: Arc<dyn QuorixClock> = Arc::new(SimClock::new(1_700_000_000_000));
        let pool = DwptPool::with_clock_and_rng(
            cfg,
            Arc::new(FailingSink) as Arc<dyn DwptFlushSink>,
            clock,
            Box::new(SimRng::from_seed(11)),
            Box::new(SimRng::from_seed(22)),
        )
        .expect("pool");
        index_filler(&pool, "a", 64);
        index_filler(&pool, "b", 64);
        assert_eq!(pool.lost_flush_floor(), None);
        assert!(pool.refresh().is_err(), "the sink fails");
        // The buffer with seq 0 and 1 is gone from memory but only in the WAL.
        assert_eq!(pool.lost_flush_floor(), Some(-1));
        assert_eq!(pool.settled_seq_no(), -1);
        index_filler(&pool, "c", 64);
        assert!(pool.refresh().is_err(), "the sink still fails");
        assert_eq!(
            pool.settled_seq_no(),
            -1,
            "later flushes do not lift the floor of the lost documents"
        );
    }

    #[test]
    fn failed_pre_wal_does_not_leave_a_hole_in_the_checkpoint() {
        let (pool, _sink) = test_pool(32 * 1024 * 1024, 1);
        let failed = pool.index_document_with_pre_wal(&user_doc("x", b"{}"), |_, _, _| {
            Err(QuorixError::Io {
                reason: "simulated WAL failure".to_owned(),
                caused_by: None,
            })
        });
        assert!(failed.is_err());
        assert_eq!(
            pool.take_burned_seq_nos(),
            vec![SeqNo::from_raw(0).unwrap()]
        );
        index_filler(&pool, "y", 16);
        assert_eq!(pool.live_version_map().local_checkpoint().as_i64(), 1);
    }

    #[test]
    fn node_budget_does_not_flush_a_tiny_buffer_while_other_pools_hold_the_budget() {
        let budget = NodeWriteBudget::new(16 * 1024 * 1024);
        let (big, _sink_big) = pool_with_budget("big", &budget, 64 * 1024 * 1024);
        let (small, _sink_small) = pool_with_budget("small", &budget, 64 * 1024 * 1024);
        index_filler(&big, "b-1", 14 * 1024 * 1024);
        assert!(budget.over_flush_threshold());
        for i in 0..8 {
            index_filler(&small, &format!("s-{i}"), 1024);
        }
        assert_eq!(
            small.stats().auto_flushes,
            0,
            "a flush of the small buffer cannot relieve the node budget"
        );
    }
}
