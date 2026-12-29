//! Shared ref-counted snapshot context registry for Point in Time (PIT) and Scroll APIs.
//!
//! Both PIT and Scroll contexts pin [`PinnedSnapshot`] (`Arc<Vec<Arc<dyn SegmentReader>>>`) inside
//! this registry. Dropping, expiring, or evicting a context immediately releases its `Arc`
//! reference so obsolete merged `.qseg` readers can be unpinned and reclaimed.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use hashbrown::HashMap;
use quorix_common::{QuorixError, QuorixResult, SecurityContext, Tenant};
use quorix_index::SegmentReader;
use quorix_query::TotalHits;

use crate::request::SearchRequest;
use crate::response::SortValue;

/// Default maximum concurrently open PIT contexts (`max_pit_contexts`).
pub const DEFAULT_MAX_PIT_CONTEXTS: usize = 500;

/// Default maximum concurrently open Scroll contexts (`max_open_scroll_context`).
pub const DEFAULT_MAX_OPEN_SCROLL_CONTEXTS: usize = 500;

/// Default disk usage ratio threshold triggering early eviction of PIT/Scroll contexts
/// (`cluster.routing.allocation.disk.watermark.high` = `90%`).
pub const HIGH_DISK_WATERMARK_RATIO: f64 = 0.90;

/// Shared ref-counted shard snapshot pinned by PIT and Scroll contexts.
pub type PinnedSnapshot = Arc<Vec<Arc<dyn SegmentReader>>>;

/// Injectable millisecond clock function for deterministic testing and Miri runs.
pub type ClockFn = Arc<dyn Fn() -> u64 + Send + Sync>;

/// Returns the current wall-clock timestamp in Unix epoch milliseconds.
#[must_use]
pub fn system_now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

/// Configuration limits for [`SnapshotContextRegistry`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SnapshotRegistryConfig {
    /// Maximum number of concurrently open PIT contexts.
    pub max_pit_contexts: usize,
    /// Maximum number of concurrently open Scroll contexts.
    pub max_open_scroll_contexts: usize,
    /// High disk watermark ratio (`0.0..=1.0`) at or above which contexts are evicted early.
    pub high_disk_watermark_ratio: f64,
}

impl Default for SnapshotRegistryConfig {
    fn default() -> Self {
        Self {
            max_pit_contexts: DEFAULT_MAX_PIT_CONTEXTS,
            max_open_scroll_contexts: DEFAULT_MAX_OPEN_SCROLL_CONTEXTS,
            high_disk_watermark_ratio: HIGH_DISK_WATERMARK_RATIO,
        }
    }
}

impl SnapshotRegistryConfig {
    /// Overrides `max_pit_contexts`.
    #[must_use]
    pub const fn with_max_pit_contexts(mut self, max: usize) -> Self {
        self.max_pit_contexts = max;
        self
    }

    /// Overrides `max_open_scroll_contexts`.
    #[must_use]
    pub const fn with_max_open_scroll_contexts(mut self, max: usize) -> Self {
        self.max_open_scroll_contexts = max;
        self
    }

    /// Overrides `high_disk_watermark_ratio`.
    #[must_use]
    pub const fn with_high_disk_watermark_ratio(mut self, ratio: f64) -> Self {
        self.high_disk_watermark_ratio = ratio;
        self
    }
}

/// Parses an OpenSearch `keep_alive` duration string (e.g., `"1m"`, `"30s"`, `"500ms"`, `"1h"`,
/// `"1d"`) into milliseconds.
pub fn parse_keep_alive(raw: &str) -> QuorixResult<u64> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(QuorixError::IllegalArgument {
            reason: "keep_alive duration must not be empty".to_owned(),
        });
    }

    let (num_str, multiplier_ms) = if let Some(prefix) = trimmed.strip_suffix("ms") {
        (prefix, 1_u64)
    } else if let Some(prefix) = trimmed.strip_suffix('s') {
        (prefix, 1_000_u64)
    } else if let Some(prefix) = trimmed.strip_suffix('m') {
        (prefix, 60_000_u64)
    } else if let Some(prefix) = trimmed.strip_suffix('h') {
        (prefix, 3_600_000_u64)
    } else if let Some(prefix) = trimmed.strip_suffix('d') {
        (prefix, 86_400_000_u64)
    } else {
        return Err(QuorixError::IllegalArgument {
            reason: format!(
                "invalid keep_alive duration [{raw}]: expected unit suffix ms, s, m, h, or d"
            ),
        });
    };

    if num_str.is_empty() || !num_str.bytes().all(|b| b.is_ascii_digit()) {
        return Err(QuorixError::IllegalArgument {
            reason: format!("invalid keep_alive duration [{raw}]: expected positive integer value"),
        });
    }

    let value: u64 = num_str.parse().map_err(|_| QuorixError::IllegalArgument {
        reason: format!("invalid keep_alive duration [{raw}]: numeric overflow"),
    })?;

    if value == 0 {
        return Err(QuorixError::IllegalArgument {
            reason: format!("invalid keep_alive duration [{raw}]: duration must be > 0"),
        });
    }

    value
        .checked_mul(multiplier_ms)
        .ok_or_else(|| QuorixError::IllegalArgument {
            reason: format!("invalid keep_alive duration [{raw}]: millisecond overflow"),
        })
}

/// Security owner binding for a pinned PIT or Scroll context.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ContextOwner {
    /// Authenticated username (empty string for anonymous contexts).
    pub principal_username: String,
    /// Multi-tenancy scope.
    pub tenant: Tenant,
}

impl ContextOwner {
    /// Captures the owner identity from a [`SecurityContext`].
    #[must_use]
    pub fn from_security(sec: &SecurityContext) -> Self {
        Self {
            principal_username: sec.principal.username.clone(),
            tenant: sec.tenant.clone(),
        }
    }

    /// Returns `true` when `sec` matches the principal and tenant that created this context.
    #[must_use]
    pub fn matches(&self, sec: &SecurityContext) -> bool {
        self.principal_username == sec.principal.username && self.tenant == sec.tenant
    }
}

/// Snapshot metadata returned for `GET /_search/point_in_time/_all`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PitSnapshotMeta {
    /// Opaque URL-safe PIT identifier.
    pub pit_id: String,
    /// Creation timestamp in Unix epoch milliseconds.
    pub creation_time_ms: u64,
    /// Configured `keep_alive` TTL duration in milliseconds.
    pub keep_alive_ms: u64,
}

/// Counts returned by [`SnapshotContextRegistry::sweep_expired`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SweepResult {
    /// Number of expired PIT contexts removed.
    pub evicted_pits: usize,
    /// Number of expired Scroll contexts removed.
    pub evicted_scrolls: usize,
    /// Number of pinned segment reader references released because their snapshot refcount hit 0.
    pub unpinned_segments: usize,
}

/// Counts returned by [`SnapshotContextRegistry::evict_on_high_disk_watermark`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct WatermarkEvictionResult {
    /// Whether `disk_usage_ratio >= high_disk_watermark_ratio` triggered eviction.
    pub triggered: bool,
    /// Number of PIT contexts evicted (expired + early-evicted).
    pub evicted_pits: usize,
    /// Number of Scroll contexts evicted (expired + early-evicted).
    pub evicted_scrolls: usize,
    /// Number of pinned segment reader references unpinned by this eviction pass.
    pub unpinned_segments: usize,
}

/// Persisted cursor state for an open Scroll context.
#[derive(Debug, Clone)]
pub struct ScrollCursorState {
    /// Base search request (with `_shard_doc` tie-breaker ensured).
    pub request: SearchRequest,
    /// Sort values of the last hit returned in the previous batch (`None` before first batch).
    pub last_sort_values: Option<Vec<SortValue>>,
    /// Whether the scroll cursor has already reached the end of the snapshot.
    pub exhausted: bool,
    /// Total hits computed on the initial batch and echoed on subsequent scroll pages.
    pub total_hits: Option<TotalHits>,
    /// Caller data needed to build the following pages.
    pub attachment: Option<SnapshotAttachment>,
}

/// Snapshot metadata returned when reading an active Scroll context.
#[derive(Clone)]
pub struct ScrollCheckout {
    /// Ref-counted pinned snapshot segments.
    pub segments: PinnedSnapshot,
    /// Cloned cursor state for executing the next batch without holding the registry lock.
    pub cursor: ScrollCursorState,
}

/// Caller data kept with a pinned snapshot and dropped with it.
pub type SnapshotAttachment = Arc<dyn std::any::Any + Send + Sync>;

struct PitEntry {
    attachment: Option<SnapshotAttachment>,
    /// Optional cross-cluster mixed-PIT metadata stored alongside the local snapshot so
    /// `GET/DELETE /_search/point_in_time/_all` reads and drains it under the same lock.
    mixed_pit: Option<SnapshotAttachment>,
    indices: Vec<String>,
    segments: PinnedSnapshot,
    owner: ContextOwner,
    creation_time_ms: u64,
    keep_alive_ms: u64,
    expires_at_ms: u64,
}

struct ScrollEntry {
    segments: PinnedSnapshot,
    owner: ContextOwner,
    creation_time_ms: u64,
    keep_alive_ms: u64,
    expires_at_ms: u64,
    cursor: ScrollCursorState,
}

struct RegistryInner {
    pits: HashMap<String, PitEntry>,
    scrolls: HashMap<String, ScrollEntry>,
    next_seq: u64,
}

/// Thread-safe registry owning all open ref-counted PIT and Scroll snapshots.
pub struct SnapshotContextRegistry {
    config: SnapshotRegistryConfig,
    /// Live limit of open scroll contexts (`search.max_open_scroll_context`).
    max_open_scrolls: AtomicUsize,
    clock: ClockFn,
    inner: Mutex<RegistryInner>,
}

impl std::fmt::Debug for SnapshotContextRegistry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (pits, scrolls) = self
            .inner
            .lock()
            .map(|g| (g.pits.len(), g.scrolls.len()))
            .unwrap_or((0, 0));
        f.debug_struct("SnapshotContextRegistry")
            .field("config", &self.config)
            .field("active_pits", &pits)
            .field("active_scrolls", &scrolls)
            .finish()
    }
}

impl SnapshotContextRegistry {
    /// Creates a new registry using the system wall clock.
    #[must_use]
    pub fn new(config: SnapshotRegistryConfig) -> Self {
        Self::with_clock(config, Arc::new(system_now_ms))
    }

    /// Creates a new registry using an injectable millisecond clock.
    #[must_use]
    pub fn with_clock(config: SnapshotRegistryConfig, clock: ClockFn) -> Self {
        Self {
            config,
            max_open_scrolls: AtomicUsize::new(config.max_open_scroll_contexts),
            clock,
            inner: Mutex::new(RegistryInner {
                pits: HashMap::new(),
                scrolls: HashMap::new(),
                next_seq: 1,
            }),
        }
    }

    /// Returns the configured limits and watermark thresholds.
    #[must_use]
    pub const fn config(&self) -> &SnapshotRegistryConfig {
        &self.config
    }

    /// Changes the number of scroll contexts that may be open at once.
    pub fn set_max_open_scroll_contexts(&self, max: usize) {
        self.max_open_scrolls.store(max, Ordering::Relaxed);
    }

    /// Returns the configured limit of open scroll contexts (`search.max_open_scroll_context`).
    #[must_use]
    pub fn max_open_scroll_contexts(&self) -> usize {
        self.max_open_scrolls.load(Ordering::Relaxed)
    }

    /// Returns the configured limit of open PIT contexts (`max_pit_contexts`).
    #[must_use]
    pub const fn max_pit_contexts(&self) -> usize {
        self.config.max_pit_contexts
    }

    /// Returns the current timestamp in milliseconds from the registry clock.
    #[must_use]
    pub fn now_ms(&self) -> u64 {
        (self.clock)()
    }

    /// Returns the number of currently registered PIT contexts (including un-swept expired ones).
    #[must_use]
    pub fn active_pit_count(&self) -> usize {
        self.lock_inner().map(|g| g.pits.len()).unwrap_or(0)
    }

    /// Returns the number of currently registered Scroll contexts (including un-swept expired ones).
    #[must_use]
    pub fn active_scroll_count(&self) -> usize {
        self.lock_inner().map(|g| g.scrolls.len()).unwrap_or(0)
    }

    /// Registers a new PIT snapshot, returning `(pit_id, creation_time_ms)`.
    ///
    /// Automatically sweeps expired contexts before enforcing `max_pit_contexts`.
    pub fn register_pit(
        &self,
        indices: Vec<String>,
        segments: PinnedSnapshot,
        keep_alive_ms: u64,
        sec: &SecurityContext,
    ) -> QuorixResult<(String, u64)> {
        let now = self.now_ms();
        let mut inner = self.lock_inner()?;
        sweep_inner_locked(&mut inner, now);

        if inner.pits.len() >= self.config.max_pit_contexts {
            return Err(QuorixError::CircuitBreaking {
                reason: format!(
                    "Trying to create too many point in time contexts. \
                     Must be less than or equal to: [{}]",
                    self.config.max_pit_contexts
                ),
                bytes_wanted: (inner.pits.len() + 1) as u64,
                bytes_limit: self.config.max_pit_contexts as u64,
                durability: Some("TRANSIENT".to_owned()),
            });
        }

        let seq = inner.next_seq;
        inner.next_seq = inner.next_seq.wrapping_add(1);
        let pit_id = encode_opaque_id(b'P', seq, now);
        let expires_at_ms = now.saturating_add(keep_alive_ms);

        inner.pits.insert(
            pit_id.clone(),
            PitEntry {
                attachment: None,
                mixed_pit: None,
                indices,
                segments,
                owner: ContextOwner::from_security(sec),
                creation_time_ms: now,
                keep_alive_ms,
                expires_at_ms,
            },
        );

        Ok((pit_id, now))
    }

    /// Resolves an active PIT snapshot, verifies caller principal/tenant ownership, and refreshes
    /// its `keep_alive` TTL (using `keep_alive_override` if provided, or the previous TTL).
    pub fn checkout_pit_and_refresh(
        &self,
        pit_id: &str,
        keep_alive_override: Option<&str>,
        sec: &SecurityContext,
    ) -> QuorixResult<(PinnedSnapshot, Vec<String>, u64)> {
        let override_ms = match keep_alive_override {
            Some(s) => Some(parse_keep_alive(s)?),
            None => None,
        };
        let now = self.now_ms();
        let mut inner = self.lock_inner()?;

        let Some(entry) = inner.pits.get_mut(pit_id) else {
            return Err(QuorixError::ResourceNotFound {
                resource_type: "pit".to_owned(),
                resource_id: pit_id.to_owned(),
                reason: format!("No search context found for id [{pit_id}]"),
            });
        };

        if entry.expires_at_ms <= now {
            inner.pits.remove(pit_id);
            return Err(QuorixError::ResourceNotFound {
                resource_type: "pit".to_owned(),
                resource_id: pit_id.to_owned(),
                reason: format!("Search context [{pit_id}] has expired"),
            });
        }

        if !entry.owner.matches(sec) {
            return Err(QuorixError::Forbidden {
                reason: format!(
                    "principal [{}] in tenant [{:?}] is not authorized to access PIT [{pit_id}]",
                    sec.principal.username, sec.tenant
                ),
            });
        }

        if let Some(ms) = override_ms {
            entry.keep_alive_ms = entry.keep_alive_ms.max(ms);
        }
        entry.expires_at_ms = now.saturating_add(entry.keep_alive_ms);

        Ok((
            Arc::clone(&entry.segments),
            entry.indices.clone(),
            entry.creation_time_ms,
        ))
    }

    /// Stores caller data with an open PIT context.
    pub fn attach_to_pit(&self, pit_id: &str, attachment: SnapshotAttachment) {
        if let Ok(mut inner) = self.lock_inner()
            && let Some(entry) = inner.pits.get_mut(pit_id)
        {
            entry.attachment = Some(attachment);
        }
    }

    /// Caller data stored with [`Self::attach_to_pit`]. Check the PIT out first: this does not
    /// verify its owner.
    #[must_use]
    pub fn pit_attachment(&self, pit_id: &str) -> Option<SnapshotAttachment> {
        self.lock_inner().ok()?.pits.get(pit_id)?.attachment.clone()
    }

    /// Removes a single PIT context if owned by `sec`. Returns `Ok(true)` if removed, `Ok(false)`
    /// if missing or already expired, and `Err(Forbidden)` if owned by another principal/tenant.
    pub fn remove_pit(&self, pit_id: &str, sec: &SecurityContext) -> QuorixResult<bool> {
        let mut inner = self.lock_inner()?;
        let Some(entry) = inner.pits.get(pit_id) else {
            return Ok(false);
        };
        if !entry.owner.matches(sec) {
            return Err(QuorixError::Forbidden {
                reason: format!(
                    "principal [{}] in tenant [{:?}] is not authorized to delete PIT [{pit_id}]",
                    sec.principal.username, sec.tenant
                ),
            });
        }
        let removed = inner.pits.remove(pit_id);
        Ok(removed.is_some())
    }

    /// Removes all PIT contexts and returns the metadata entries that were deleted.
    pub fn remove_all_pits(&self) -> Vec<String> {
        let Ok(mut inner) = self.lock_inner() else {
            return Vec::new();
        };
        inner.pits.drain().map(|(id, _)| id).collect()
    }

    /// Stores mixed cross-cluster PIT metadata alongside an open local PIT context.
    pub fn set_pit_mixed_state(&self, pit_id: &str, mixed: SnapshotAttachment) {
        if let Ok(mut inner) = self.lock_inner()
            && let Some(entry) = inner.pits.get_mut(pit_id)
        {
            entry.mixed_pit = Some(mixed);
        }
    }

    /// Removes all PIT contexts atomically with their mixed cross-cluster PIT metadata.
    pub fn remove_all_pits_with_attachments(&self) -> Vec<(String, Option<SnapshotAttachment>)> {
        let Ok(mut inner) = self.lock_inner() else {
            return Vec::new();
        };
        inner
            .pits
            .drain()
            .map(|(id, entry)| (id, entry.mixed_pit))
            .collect()
    }

    /// Lists metadata for all non-expired PIT contexts.
    #[must_use]
    pub fn list_pit_metadata(&self) -> Vec<PitSnapshotMeta> {
        self.list_pit_metadata_with_attachments()
            .into_iter()
            .map(|(meta, _)| meta)
            .collect()
    }

    /// Lists metadata and mixed cross-cluster PIT metadata for all non-expired PIT contexts
    /// under one lock.
    #[must_use]
    pub fn list_pit_metadata_with_attachments(
        &self,
    ) -> Vec<(PitSnapshotMeta, Option<SnapshotAttachment>)> {
        let now = self.now_ms();
        let Ok(mut inner) = self.lock_inner() else {
            return Vec::new();
        };
        sweep_inner_locked(&mut inner, now);
        let mut entries: Vec<(PitSnapshotMeta, Option<SnapshotAttachment>)> = inner
            .pits
            .iter()
            .map(|(pit_id, entry)| {
                (
                    PitSnapshotMeta {
                        pit_id: pit_id.clone(),
                        creation_time_ms: entry.creation_time_ms,
                        keep_alive_ms: entry.keep_alive_ms,
                    },
                    entry.mixed_pit.clone(),
                )
            })
            .collect();
        entries.sort_by(|(a, _), (b, _)| {
            a.creation_time_ms
                .cmp(&b.creation_time_ms)
                .then_with(|| a.pit_id.cmp(&b.pit_id))
        });
        entries
    }

    /// Registers a new Scroll context with an already-computed initial cursor state.
    pub fn register_scroll(
        &self,
        segments: PinnedSnapshot,
        keep_alive_ms: u64,
        cursor: ScrollCursorState,
        sec: &SecurityContext,
    ) -> QuorixResult<String> {
        let now = self.now_ms();
        let mut inner = self.lock_inner()?;
        sweep_inner_locked(&mut inner, now);

        let max_scrolls = self.max_open_scrolls.load(Ordering::Relaxed);
        if inner.scrolls.len() >= max_scrolls {
            return Err(QuorixError::RejectedExecution {
                reason: format!(
                    "Trying to create too many scroll contexts. Must be less than or equal to: \
                     [{max_scrolls}]. This limit can be set by changing the \
                     [search.max_open_scroll_context] setting."
                ),
            });
        }

        let seq = inner.next_seq;
        inner.next_seq = inner.next_seq.wrapping_add(1);
        let scroll_id = encode_opaque_id(b'S', seq, now);
        let expires_at_ms = now.saturating_add(keep_alive_ms);

        inner.scrolls.insert(
            scroll_id.clone(),
            ScrollEntry {
                segments,
                owner: ContextOwner::from_security(sec),
                creation_time_ms: now,
                keep_alive_ms,
                expires_at_ms,
                cursor,
            },
        );

        Ok(scroll_id)
    }

    /// Checks out an active Scroll context, verifies caller ownership, and refreshes its TTL.
    pub fn checkout_scroll_and_refresh(
        &self,
        scroll_id: &str,
        keep_alive_override: Option<&str>,
        sec: &SecurityContext,
    ) -> QuorixResult<ScrollCheckout> {
        let override_ms = match keep_alive_override {
            Some(s) => Some(parse_keep_alive(s)?),
            None => None,
        };
        let now = self.now_ms();
        let mut inner = self.lock_inner()?;

        let Some(entry) = inner.scrolls.get_mut(scroll_id) else {
            return Err(QuorixError::ResourceNotFound {
                resource_type: "scroll".to_owned(),
                resource_id: scroll_id.to_owned(),
                reason: format!("No search context found for id [{scroll_id}]"),
            });
        };

        if entry.expires_at_ms <= now {
            inner.scrolls.remove(scroll_id);
            return Err(QuorixError::ResourceNotFound {
                resource_type: "scroll".to_owned(),
                resource_id: scroll_id.to_owned(),
                reason: format!("Search context [{scroll_id}] has expired"),
            });
        }

        if !entry.owner.matches(sec) {
            return Err(QuorixError::Forbidden {
                reason: format!(
                    "principal [{}] in tenant [{:?}] is not authorized to access scroll [{scroll_id}]",
                    sec.principal.username, sec.tenant
                ),
            });
        }

        if let Some(ms) = override_ms {
            entry.keep_alive_ms = ms;
        }
        entry.expires_at_ms = now.saturating_add(entry.keep_alive_ms);

        Ok(ScrollCheckout {
            segments: Arc::clone(&entry.segments),
            cursor: entry.cursor.clone(),
        })
    }

    /// Advances the persisted cursor state of an open Scroll context after a batch completes.
    pub fn update_scroll_cursor(
        &self,
        scroll_id: &str,
        last_sort_values: Option<Vec<SortValue>>,
        exhausted: bool,
    ) {
        if let Ok(mut inner) = self.lock_inner()
            && let Some(entry) = inner.scrolls.get_mut(scroll_id)
        {
            entry.cursor.last_sort_values = last_sort_values;
            entry.cursor.exhausted = exhausted;
        }
    }

    /// Removes a single Scroll context if owned by `sec`.
    pub fn remove_scroll(&self, scroll_id: &str, sec: &SecurityContext) -> QuorixResult<bool> {
        let mut inner = self.lock_inner()?;
        let Some(entry) = inner.scrolls.get(scroll_id) else {
            return Ok(false);
        };
        if !entry.owner.matches(sec) {
            return Err(QuorixError::Forbidden {
                reason: format!(
                    "principal [{}] in tenant [{:?}] is not authorized to clear scroll [{scroll_id}]",
                    sec.principal.username, sec.tenant
                ),
            });
        }
        Ok(inner.scrolls.remove(scroll_id).is_some())
    }

    /// Removes all open Scroll contexts and returns the number freed.
    pub fn remove_all_scrolls(&self) -> usize {
        let Ok(mut inner) = self.lock_inner() else {
            return 0;
        };
        let count = inner.scrolls.len();
        inner.scrolls.clear();
        count
    }

    /// Deterministically evicts all PIT and Scroll contexts whose `expires_at_ms <= now_ms`.
    #[must_use]
    pub fn sweep_expired(&self, now_ms: u64) -> SweepResult {
        let Ok(mut inner) = self.lock_inner() else {
            return SweepResult::default();
        };
        sweep_inner_locked(&mut inner, now_ms)
    }

    /// Early eviction hook for high disk watermark protection.
    ///
    /// When `disk_usage_ratio >= high_disk_watermark_ratio` (default `0.90`), sweeps expired
    /// contexts and evicts remaining PIT and Scroll contexts in ascending order of
    /// `(expires_at_ms, creation_time_ms)` so pinned obsolete `.qseg` readers are immediately
    /// released.
    #[must_use]
    pub fn evict_on_high_disk_watermark(&self, disk_usage_ratio: f64) -> WatermarkEvictionResult {
        if !disk_usage_ratio.is_finite() || disk_usage_ratio < self.config.high_disk_watermark_ratio
        {
            return WatermarkEvictionResult::default();
        }

        let now = self.now_ms();
        let Ok(mut inner) = self.lock_inner() else {
            return WatermarkEvictionResult {
                triggered: true,
                ..WatermarkEvictionResult::default()
            };
        };

        let swept = sweep_inner_locked(&mut inner, now);
        let mut evicted_pits = swept.evicted_pits;
        let mut evicted_scrolls = swept.evicted_scrolls;
        let mut unpinned_segments = swept.unpinned_segments;

        // Gather remaining active contexts ordered by shortest remaining TTL, then oldest first.
        enum EvictKey {
            Pit(String),
            Scroll(String),
        }
        let mut candidates: Vec<(u64, u64, EvictKey)> =
            Vec::with_capacity(inner.pits.len() + inner.scrolls.len());
        for (id, entry) in &inner.pits {
            candidates.push((
                entry.expires_at_ms,
                entry.creation_time_ms,
                EvictKey::Pit(id.clone()),
            ));
        }
        for (id, entry) in &inner.scrolls {
            candidates.push((
                entry.expires_at_ms,
                entry.creation_time_ms,
                EvictKey::Scroll(id.clone()),
            ));
        }
        candidates.sort_by_key(|(exp, created, _)| (*exp, *created));

        for (_, _, key) in candidates {
            match key {
                EvictKey::Pit(id) => {
                    if let Some(entry) = inner.pits.remove(&id) {
                        evicted_pits += 1;
                        if Arc::strong_count(&entry.segments) == 1 {
                            unpinned_segments += entry.segments.len();
                        }
                    }
                }
                EvictKey::Scroll(id) => {
                    if let Some(entry) = inner.scrolls.remove(&id) {
                        evicted_scrolls += 1;
                        if Arc::strong_count(&entry.segments) == 1 {
                            unpinned_segments += entry.segments.len();
                        }
                    }
                }
            }
        }

        WatermarkEvictionResult {
            triggered: true,
            evicted_pits,
            evicted_scrolls,
            unpinned_segments,
        }
    }

    /// Spawns a background TTL sweeper thread that calls [`Self::sweep_expired`] every `interval`.
    ///
    /// Dropping the returned [`TtlSweeperHandle`] cleanly stops and joins the thread.
    #[must_use]
    pub fn spawn_ttl_sweeper(self: &Arc<Self>, interval: Duration) -> TtlSweeperHandle {
        let stop_signal = Arc::new((Mutex::new(false), Condvar::new()));
        let stopped = Arc::new(AtomicBool::new(false));
        let registry = Arc::clone(self);
        let thread_signal = Arc::clone(&stop_signal);
        let thread_stopped = Arc::clone(&stopped);

        let handle = thread::Builder::new()
            .name("quorix-ttl-sweeper".to_owned())
            .spawn(move || {
                let (lock, cvar) = &*thread_signal;
                let mut guard = match lock.lock() {
                    Ok(g) => g,
                    Err(poisoned) => poisoned.into_inner(),
                };
                while !*guard && !thread_stopped.load(Ordering::Acquire) {
                    let (next_guard, _timeout) = match cvar.wait_timeout(guard, interval) {
                        Ok(res) => res,
                        Err(poisoned) => poisoned.into_inner(),
                    };
                    guard = next_guard;
                    if *guard || thread_stopped.load(Ordering::Acquire) {
                        break;
                    }
                    let _ = registry.sweep_expired(registry.now_ms());
                }
            })
            .ok();

        TtlSweeperHandle {
            stop_signal,
            stopped,
            handle,
        }
    }

    fn lock_inner(&self) -> QuorixResult<std::sync::MutexGuard<'_, RegistryInner>> {
        self.inner.lock().map_err(|_| QuorixError::Internal {
            reason: "SnapshotContextRegistry mutex poisoned".to_owned(),
            caused_by: None,
        })
    }
}

fn sweep_inner_locked(inner: &mut RegistryInner, now_ms: u64) -> SweepResult {
    let mut result = SweepResult::default();

    let expired_pits: Vec<String> = inner
        .pits
        .iter()
        .filter(|(_, entry)| entry.expires_at_ms <= now_ms)
        .map(|(id, _)| id.clone())
        .collect();
    for id in expired_pits {
        if let Some(entry) = inner.pits.remove(&id) {
            result.evicted_pits += 1;
            if Arc::strong_count(&entry.segments) == 1 {
                result.unpinned_segments += entry.segments.len();
            }
        }
    }

    let expired_scrolls: Vec<String> = inner
        .scrolls
        .iter()
        .filter(|(_, entry)| entry.expires_at_ms <= now_ms)
        .map(|(id, _)| id.clone())
        .collect();
    for id in expired_scrolls {
        if let Some(entry) = inner.scrolls.remove(&id) {
            result.evicted_scrolls += 1;
            if Arc::strong_count(&entry.segments) == 1 {
                result.unpinned_segments += entry.segments.len();
            }
        }
    }

    result
}

/// Handle controlling a background TTL sweeper spawned by
/// [`SnapshotContextRegistry::spawn_ttl_sweeper`].
///
/// Automatically signals shutdown and joins the sweeper thread on [`Drop`].
pub struct TtlSweeperHandle {
    stop_signal: Arc<(Mutex<bool>, Condvar)>,
    stopped: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl TtlSweeperHandle {
    /// Stops the background sweeper thread and waits for it to terminate.
    pub fn shutdown(mut self) {
        self.stop_and_join();
    }

    fn stop_and_join(&mut self) {
        self.stopped.store(true, Ordering::Release);
        let (lock, cvar) = &*self.stop_signal;
        if let Ok(mut guard) = lock.lock() {
            *guard = true;
            cvar.notify_all();
        }
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for TtlSweeperHandle {
    fn drop(&mut self) {
        self.stop_and_join();
    }
}

/// Encodes a compact, opaque URL-safe base64 (RFC 4648 §5, unpadded) context identifier.
fn encode_opaque_id(kind_tag: u8, seq: u64, creation_time_ms: u64) -> String {
    let mut payload = [0_u8; 25];
    payload[0] = 1; // format version
    payload[1] = kind_tag;
    payload[2..10].copy_from_slice(&seq.to_le_bytes());
    payload[10..18].copy_from_slice(&creation_time_ms.to_le_bytes());
    // Lightweight mixing tag so opaque IDs are not trivial sequential strings.
    let mut mix = seq.wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(17)
        ^ creation_time_ms.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    mix ^= u64::from(kind_tag).wrapping_mul(0x94D0_49BB_1331_11EB);
    payload[18..25].copy_from_slice(&mix.to_le_bytes()[..7]);
    base64url_encode(&payload)
}

fn base64url_encode(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
    let mut out = String::with_capacity((input.len() * 4).div_ceil(3));
    let mut i = 0;
    while i < input.len() {
        let b0 = input[i];
        let b1 = if i + 1 < input.len() { input[i + 1] } else { 0 };
        let b2 = if i + 2 < input.len() { input[i + 2] } else { 0 };

        let n = (u32::from(b0) << 16) | (u32::from(b1) << 8) | u32::from(b2);
        out.push(TABLE[((n >> 18) & 0x3F) as usize] as char);
        out.push(TABLE[((n >> 12) & 0x3F) as usize] as char);
        if i + 1 < input.len() {
            out.push(TABLE[((n >> 6) & 0x3F) as usize] as char);
        }
        if i + 2 < input.len() {
            out.push(TABLE[(n & 0x3F) as usize] as char);
        }
        i += 3;
    }
    out
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicU64;

    use quorix_common::Principal;

    use super::*;

    fn test_clock(initial: u64) -> (Arc<AtomicU64>, ClockFn) {
        let now = Arc::new(AtomicU64::new(initial));
        let now_clone = Arc::clone(&now);
        let clock: ClockFn = Arc::new(move || now_clone.load(Ordering::Relaxed));
        (now, clock)
    }

    #[test]
    fn parse_keep_alive_supports_all_units() {
        assert_eq!(parse_keep_alive("500ms").unwrap(), 500);
        assert_eq!(parse_keep_alive("30s").unwrap(), 30_000);
        assert_eq!(parse_keep_alive("1m").unwrap(), 60_000);
        assert_eq!(parse_keep_alive("2h").unwrap(), 7_200_000);
        assert_eq!(parse_keep_alive("1d").unwrap(), 86_400_000);
        assert_eq!(parse_keep_alive("  5s  ").unwrap(), 5_000);

        assert!(parse_keep_alive("").is_err());
        assert!(parse_keep_alive("0s").is_err());
        assert!(parse_keep_alive("-5s").is_err());
        assert!(parse_keep_alive("10w").is_err());
        assert!(parse_keep_alive("10").is_err());
        assert!(parse_keep_alive("ms").is_err());
    }

    #[test]
    fn opaque_ids_are_url_safe_and_unique() {
        let id1 = encode_opaque_id(b'P', 1, 1_700_000_000_000);
        let id2 = encode_opaque_id(b'P', 2, 1_700_000_000_000);
        let id3 = encode_opaque_id(b'S', 1, 1_700_000_000_000);
        assert_ne!(id1, id2);
        assert_ne!(id1, id3);
        for id in [&id1, &id2, &id3] {
            assert!(!id.is_empty());
            assert!(
                id.bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
            );
        }
    }

    #[test]
    fn deterministic_ttl_expiry_and_limit_enforcement() {
        let (now, clock) = test_clock(1_000);
        let reg = SnapshotContextRegistry::with_clock(
            SnapshotRegistryConfig::default().with_max_pit_contexts(2),
            clock,
        );
        let sec = SecurityContext::unrestricted();
        let snap: PinnedSnapshot = Arc::new(Vec::new());

        let (id1, t1) = reg
            .register_pit(vec!["logs".into()], Arc::clone(&snap), 5_000, &sec)
            .unwrap();
        assert_eq!(t1, 1_000);
        let (_id2, _) = reg
            .register_pit(vec!["logs".into()], Arc::clone(&snap), 10_000, &sec)
            .unwrap();

        let err = reg
            .register_pit(vec!["logs".into()], Arc::clone(&snap), 5_000, &sec)
            .unwrap_err();
        assert_eq!(err.status_code(), 429);

        // Advance past id1 expiry only.
        now.store(6_000, Ordering::Relaxed);
        let swept = reg.sweep_expired(6_000);
        assert_eq!(swept.evicted_pits, 1);
        assert_eq!(reg.active_pit_count(), 1);
        assert!(reg.checkout_pit_and_refresh(&id1, None, &sec).is_err());

        // Slot is freed so a new PIT succeeds.
        assert!(
            reg.register_pit(vec!["logs".into()], Arc::clone(&snap), 5_000, &sec)
                .is_ok()
        );
    }

    #[test]
    fn cross_principal_and_cross_tenant_denied() {
        let (_now, clock) = test_clock(1_000);
        let reg = SnapshotContextRegistry::with_clock(SnapshotRegistryConfig::default(), clock);
        let alice = SecurityContext::new(Principal::new("alice"), Tenant::Private, 1);
        let bob = SecurityContext::new(Principal::new("bob"), Tenant::Private, 1);
        let alice_global = SecurityContext::new(Principal::new("alice"), Tenant::Global, 1);
        let snap: PinnedSnapshot = Arc::new(Vec::new());

        let (pit_id, _) = reg
            .register_pit(vec!["idx".into()], snap, 60_000, &alice)
            .unwrap();

        assert!(
            matches!(
                reg.checkout_pit_and_refresh(&pit_id, None, &bob),
                Err(QuorixError::Forbidden { .. })
            ),
            "different principal must be denied"
        );
        assert!(
            matches!(
                reg.checkout_pit_and_refresh(&pit_id, None, &alice_global),
                Err(QuorixError::Forbidden { .. })
            ),
            "different tenant must be denied"
        );
        assert!(
            matches!(
                reg.remove_pit(&pit_id, &bob),
                Err(QuorixError::Forbidden { .. })
            ),
            "different principal must not delete PIT"
        );
        assert!(reg.checkout_pit_and_refresh(&pit_id, None, &alice).is_ok());
    }

    #[test]
    fn watermark_eviction_triggers_only_at_or_above_threshold() {
        let (_now, clock) = test_clock(1_000);
        let reg = SnapshotContextRegistry::with_clock(SnapshotRegistryConfig::default(), clock);
        let sec = SecurityContext::unrestricted();
        let snap: PinnedSnapshot = Arc::new(Vec::new());

        let _ = reg
            .register_pit(vec!["idx".into()], Arc::clone(&snap), 60_000, &sec)
            .unwrap();
        let below = reg.evict_on_high_disk_watermark(0.89);
        assert!(!below.triggered);
        assert_eq!(reg.active_pit_count(), 1);

        let at = reg.evict_on_high_disk_watermark(0.90);
        assert!(at.triggered);
        assert_eq!(at.evicted_pits, 1);
        assert_eq!(reg.active_pit_count(), 0);
    }

    #[test]
    fn ttl_sweeper_shuts_down_cleanly() {
        let (now, clock) = test_clock(1_000);
        let reg = Arc::new(SnapshotContextRegistry::with_clock(
            SnapshotRegistryConfig::default(),
            clock,
        ));
        let handle = reg.spawn_ttl_sweeper(Duration::from_millis(50));
        now.store(2_000, Ordering::Relaxed);
        handle.shutdown();
    }
}
